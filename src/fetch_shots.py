"""Step 1: fetch all jump shots for a game from stats.nba.com (via nba_api).

Usage: python -m src.fetch_shots --game-id 0022400123
Output: data/<game_id>/shots.csv
"""
import argparse
import json
import logging
import time

import pandas as pd

from src.utils import CACHE_DIR, game_dir, load_config, validate_game_id

log = logging.getLogger(__name__)

# Game id digit 3 -> stats.nba.com SeasonType. "6" = NBA Cup final (not in nba_api's
# enums; "IST" is the stats site's In-Season Tournament type, verified on 0062500001).
SEASON_TYPES = {"2": "Regular Season", "4": "Playoffs", "5": "PlayIn", "6": "IST"}
NON_JUMP_WORDS = ("layup", "dunk", "hook", "tip", "putback", "alley oop", "finger roll")

KEEP_COLUMNS = [
    "GAME_ID", "GAME_EVENT_ID", "PLAYER_ID", "PLAYER_NAME", "TEAM_ID", "TEAM_NAME",
    "PERIOD", "MINUTES_REMAINING", "SECONDS_REMAINING", "ACTION_TYPE", "SHOT_TYPE",
    "SHOT_ZONE_BASIC", "SHOT_ZONE_AREA", "SHOT_ZONE_RANGE",
    "SHOT_DISTANCE", "LOC_X", "LOC_Y", "SHOT_MADE_FLAG",
]

_last_call = 0.0


def season_from_game_id(game_id):
    """0022400123 -> ('2024-25', 'Regular Season')."""
    validate_game_id(game_id)
    season_type = SEASON_TYPES.get(game_id[2])
    if season_type is None:
        raise ValueError(f"Unsupported season type digit in game id {game_id}")
    start = 2000 + int(game_id[3:5])
    return f"{start}-{str(start + 1)[-2:]}", season_type


def is_jump_shot(action_type):
    a = str(action_type).lower()
    return ("jump" in a or "fadeaway" in a) and not any(w in a for w in NON_JUMP_WORDS)


def call_with_retry(fn, min_gap_s, max_retries):
    """Rate-limit (>= min_gap_s between calls) and retry with exponential backoff."""
    global _last_call
    for attempt in range(max_retries):
        wait = min_gap_s - (time.monotonic() - _last_call)
        if wait > 0:
            time.sleep(wait)
        _last_call = time.monotonic()
        try:
            return fn()
        except Exception as e:  # nba_api raises plain requests errors / JSON errors
            if attempt == max_retries - 1:
                raise
            backoff = 2 ** (attempt + 1)
            log.warning("NBA API call failed (%s); retrying in %ss", e, backoff)
            time.sleep(backoff)


def fetch_shotchart_raw(game_id, cfg):
    """Return raw shotchartdetail JSON for a game, using the disk cache."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = CACHE_DIR / f"shotchart_{game_id}.json"
    if cache_file.exists():
        log.info("Using cache %s", cache_file)
        return json.loads(cache_file.read_text(encoding="utf-8"))

    from nba_api.stats.endpoints import shotchartdetail

    season, season_type = season_from_game_id(game_id)
    api = cfg["nba_api"]
    resp = call_with_retry(
        lambda: shotchartdetail.ShotChartDetail(
            team_id=0,
            player_id=0,
            game_id_nullable=game_id,
            season_nullable=season,
            season_type_all_star=season_type,
            context_measure_simple="FGA",
            timeout=30,
        ).get_dict(),
        api["min_seconds_between_calls"],
        api["max_retries"],
    )
    if raw_to_df(resp).empty:
        # Don't cache empty results: usually a wrong season/season type, not a real empty game.
        raise RuntimeError(f"No shots returned for {game_id} ({season}, {season_type})")
    cache_file.write_text(json.dumps(resp), encoding="utf-8")
    return resp


def raw_to_df(raw):
    rs = next(r for r in raw["resultSets"] if r["name"] == "Shot_Chart_Detail")
    return pd.DataFrame(rs["rowSet"], columns=rs["headers"])


def fetch_jump_shots(game_id):
    cfg = load_config()
    df = raw_to_df(fetch_shotchart_raw(game_id, cfg))
    jumpers = df[df["ACTION_TYPE"].map(is_jump_shot)][KEEP_COLUMNS].copy()
    log.info("Game %s: %d FGA, %d jump shots", game_id, len(df), len(jumpers))
    out = game_dir(game_id) / "shots.csv"
    jumpers.to_csv(out, index=False)
    log.info("Wrote %s", out)
    return jumpers


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--game-id", required=True)
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    fetch_jump_shots(validate_game_id(args.game_id))


if __name__ == "__main__":
    main()
