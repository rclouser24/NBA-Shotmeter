"""Expected FG% (xFG%) for a jump shot.

    xFG = player's zone FG% (shrunk toward league)  x  contest factor  x  shot-type factor
    difficulty (1-10) = 5 - 20 x ln(contest x shot type x player^0.5 x spot^0.5): see difficulty()

- Player's zone FG%: the shooter's regular-season makes/attempts from the shot's zone
  (SHOT_ZONE_BASIC + AREA + RANGE), shrunk toward the league zone average:
  (makes + K * league_pct) / (attempts + K). K = xfg.zone_prior_attempts in config.yaml.
- Contest factor: league FG% with the closest defender in this bucket / league FG% at any
  defender distance, for the same shot distance (<10 / 10+ ft) and 2PT/3PT. Buckets are
  pooled so a tighter contest never raises the make chance (raw NBA splits aren't monotonic).
- Shot-type factor: for each ACTION_TYPE (pull-up, step-back, catch-and-shoot "Jump Shot", ...),
  makes / expected makes, where expected = each shot's player zone FG%. So it measures how the
  type changes the make chance from the same spot by the same player. Shrunk toward 1 by
  xfg.type_prior_makes expected makes. Built from the season shots of the players in the video
  (stats.nba.com refuses the league-wide shot chart).

All NBA data comes from stats.nba.com via nba_api, cached in data/cache/.
"""
import json
import logging
import math

import pandas as pd

from src.fetch_shots import call_with_retry, raw_to_df
from src.utils import CACHE_DIR

log = logging.getLogger(__name__)

# Closest-defender buckets, tightest first: (upper bound ft, stats.nba.com CloseDefDistRange, label)
DEF_BUCKETS = [
    (2.0, "0-2 Feet - Very Tight", "Very tight"),
    (4.0, "2-4 Feet - Tight", "Tight"),
    (6.0, "4-6 Feet - Open", "Open"),
    (float("inf"), "6+ Feet - Wide Open", "Wide open"),
]
ZONE_COLS = ["SHOT_ZONE_BASIC", "SHOT_ZONE_AREA", "SHOT_ZONE_RANGE"]


# ---------- pure helpers (unit tested) ----------

def contest_level(defender_ft):
    for upper, _, label in DEF_BUCKETS:
        if defender_ft < upper:
            return label
    return DEF_BUCKETS[-1][2]


def shrink(makes, attempts, prior_pct, prior_attempts):
    return (makes + prior_attempts * prior_pct) / (attempts + prior_attempts)


def monotone_rates(makes, attempts):
    """FG% per bucket (tightest contest first), pooled so the rate never falls as the defender
    gets farther away (pool-adjacent-violators, weighted by attempts)."""
    blocks = []  # [makes, attempts, n_buckets]
    for m, a in zip(makes, attempts):
        blocks.append([m, a, 1])
        while len(blocks) > 1 and blocks[-2][0] / blocks[-2][1] > blocks[-1][0] / blocks[-1][1]:
            m2, a2, n2 = blocks.pop()
            blocks[-1][0] += m2
            blocks[-1][1] += a2
            blocks[-1][2] += n2
    rates = []
    for m, a, n in blocks:
        rates += [m / a] * n
    return rates


def contest_factors(splits):
    """splits: {"<label>|<dist>|<pts>": [makes, attempts]} -> {same key: factor}."""
    out = {}
    for dist, pts in (("<10", "2"), ("10+", "2"), ("10+", "3")):
        keys = [f"{label}|{dist}|{pts}" for _, _, label in DEF_BUCKETS]
        ms, as_ = zip(*(splits[k] for k in keys))
        overall = sum(ms) / sum(as_)
        for k, rate in zip(keys, monotone_rates(ms, as_)):
            out[k] = rate / overall
    return out


def split_key(defender_ft, shot_distance, shot_type):
    pts = "3" if str(shot_type).startswith("3") else "2"
    dist = "10+" if shot_distance >= 10 or pts == "3" else "<10"
    return f"{contest_level(defender_ft)}|{dist}|{pts}"


def zone_pct(profile, league, zone, prior_attempts):
    """Shrunk FG% for one zone. profile/league: {zone_key: [makes, attempts]}."""
    lg_m, lg_a = league.get(zone, (0, 0))
    lg_pct = lg_m / lg_a if lg_a else 0.4
    m, a = profile.get(zone, (0, 0))
    return shrink(m, a, lg_pct, prior_attempts), m, a, lg_pct


def expected_fg(zone_fg, factor, type_factor=1.0):
    return min(0.99, max(0.01, zone_fg * factor * type_factor))


# Difficulty compares a shot with a typical shot from the same spot, so threes don't score harder
# just for going in less often: 5 = typical, each 5% lower make chance adds about 1 point.
DIFFICULTY_SCALE = 20.0
DIFFICULTY_LABELS = [(3.5, "Easy"), (6.0, "Medium"), (8.0, "Hard"), (float("inf"), "Very hard")]


def difficulty(contest_factor, type_factor, player_factor=1.0, spot_factor=1.0,
               player_weight=0.5, spot_weight=0.5, contest_penalty_weight=1.0):
    """Shot difficulty 1-10, 5 = a typical jump shot:
        5 - 20 x ln(contest' x shot type x player^player_weight x spot^spot_weight)
    contest' = contest^contest_penalty_weight when the contest lowers the make chance (factor < 1),
    so a tight contest counts more than the league's raw FG% splits alone suggest; open shots
    keep their plain factor.
    player = the shooter's season FG% from that zone (shrunk) / the league's from that zone;
    spot = the league's FG% from that zone / its FG% on all shots outside the restricted area,
    so longer, lower-percentage spots (threes) score harder. Weights in config.yaml (xfg:)."""
    contest = contest_factor ** contest_penalty_weight if contest_factor < 1 else contest_factor
    f = contest * type_factor * player_factor ** player_weight * spot_factor ** spot_weight
    raw = 5 - DIFFICULTY_SCALE * math.log(f)
    # squash smoothly into 1-10 instead of clipping, so the hardest shots stay distinguishable
    return round(5.5 + 4.5 * math.tanh((raw - 5.5) / 4.5), 1)


def jumper_baseline(league):
    """League FG% on all shots outside the restricted area (league: {zone_key: [makes, attempts]})."""
    m = a = 0
    for zone, (zm, za) in league.items():
        if not zone.startswith(("Restricted Area", "Backcourt")):
            m, a = m + zm, a + za
    return m / a if a else 0.39


def difficulty_label(score):
    return next(label for upper, label in DIFFICULTY_LABELS if score < upper)


def shot_type_factors(players, prior_makes):
    """players: [(shots df, profile, league)] -> {ACTION_TYPE: factor}.
    factor = (makes + K) / (expected makes + K), expected from each shot's player zone FG%."""
    made, expected = {}, {}
    for shots, profile, league in players:
        for _, r in shots.iterrows():
            zfg = zone_pct(profile, league, zone_key(r), 0)[0]
            t = r["ACTION_TYPE"]
            made[t] = made.get(t, 0) + int(r["SHOT_MADE_FLAG"])
            expected[t] = expected.get(t, 0) + zfg
    return {t: (made[t] + prior_makes) / (expected[t] + prior_makes) for t in made}


def zone_key(row):
    return "|".join(str(row[c]) for c in ZONE_COLS)


# ---------- NBA data (cached) ----------

def fetch_contest_splits(season, cfg):
    """League makes/attempts by closest-defender bucket x distance x 2PT/3PT."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache = CACHE_DIR / f"contest_splits_{season}.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    from nba_api.stats.endpoints import leaguedashteamptshot

    api = cfg["nba_api"]
    splits = {}
    for _, api_range, label in DEF_BUCKETS:
        totals = {}
        for dist_key, dist_param in (("all", ""), ("10+", ">=10.0")):
            df = call_with_retry(
                lambda: leaguedashteamptshot.LeagueDashTeamPtShot(
                    season=season, season_type_all_star="Regular Season",
                    close_def_dist_range_nullable=api_range, shot_dist_range_nullable=dist_param,
                    timeout=30).get_data_frames()[0],
                api["min_seconds_between_calls"], api["max_retries"])
            totals[dist_key] = df[["FG2M", "FG2A", "FG3M", "FG3A"]].sum()
        far, near = totals["10+"], totals["all"] - totals["10+"]
        splits[f"{label}|10+|2"] = [int(far.FG2M), int(far.FG2A)]
        splits[f"{label}|10+|3"] = [int(totals["all"].FG3M), int(totals["all"].FG3A)]
        splits[f"{label}|<10|2"] = [int(near.FG2M), int(near.FG2A)]
    cache.write_text(json.dumps(splits, indent=1), encoding="utf-8")
    return splits


def fetch_player_zones(player_id, season, cfg):
    """(shots df, player {zone: [makes, attempts]}, league {zone: [makes, attempts]}) for a regular season."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache = CACHE_DIR / f"player_shots_{player_id}_{season}.json"
    if cache.exists():
        raw = json.loads(cache.read_text(encoding="utf-8"))
    else:
        from nba_api.stats.endpoints import shotchartdetail

        api = cfg["nba_api"]
        raw = call_with_retry(
            lambda: shotchartdetail.ShotChartDetail(
                team_id=0, player_id=int(player_id), season_nullable=season,
                season_type_all_star="Regular Season", context_measure_simple="FGA",
                timeout=30).get_dict(),
            api["min_seconds_between_calls"], api["max_retries"])
        cache.write_text(json.dumps(raw), encoding="utf-8")
    shots = raw_to_df(raw)
    profile = {}
    for _, r in shots.iterrows():
        z = profile.setdefault(zone_key(r), [0, 0])
        z[0] += int(r["SHOT_MADE_FLAG"])
        z[1] += 1
    la = next(rs for rs in raw["resultSets"] if rs["name"] == "LeagueAverages")
    league = {zone_key(dict(zip(la["headers"], row))): [row[la["headers"].index("FGM")], row[la["headers"].index("FGA")]]
              for row in la["rowSet"]}
    return shots, profile, league


def shot_xfg(shot, defender_ft, profile, league, factors, prior_attempts, type_factors=None, weights=None):
    """xFG% and its parts for one shot (a row with zone columns, SHOT_DISTANCE, SHOT_TYPE, ACTION_TYPE).
    weights: {"player_weight", "spot_weight", "contest_penalty_weight"} for the difficulty score."""
    zfg, m, a, lg = zone_pct(profile, league, zone_key(shot), prior_attempts)
    factor = factors[split_key(defender_ft, shot["SHOT_DISTANCE"], shot["SHOT_TYPE"])]
    tf = (type_factors or {}).get(shot.get("ACTION_TYPE"), 1.0)
    pf = zfg / lg if lg else 1.0
    sf = lg / jumper_baseline(league) if lg else 1.0
    d = difficulty(factor, tf, pf, sf, **(weights or {}))
    return {"zone_fg": round(zfg, 3), "zone_makes": m, "zone_attempts": a, "league_zone_fg": round(lg, 3),
            "contest_factor": round(factor, 3), "type_factor": round(tf, 3),
            "xfg": round(expected_fg(zfg, factor, tf), 3),
            "league_xfg": round(expected_fg(lg, factor, tf), 3),
            "player_factor": round(pf, 3), "spot_factor": round(sf, 3),
            "difficulty": d, "difficulty_label": difficulty_label(d)}


def player_ids(shots_df):
    return sorted(pd.unique(shots_df["PLAYER_ID"]).tolist())
