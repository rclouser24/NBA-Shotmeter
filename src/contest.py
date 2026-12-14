"""Step 3: Contest Meter. For each synced shot, find the shooter at release and the closest
defender in the video (in court feet), grade the contest, and compute xFG%.

Usage: python -m src.contest --game-id 0022400123 --video data/video/game.mp4
Inputs:  data/<game_id>/sync.csv, config.yaml (contest:, xfg:, games:<id>:light_jersey_team),
         models/court_keypoints.pt (python -m src.court --train ...)
Outputs: data/<game_id>/contest.csv, data/<game_id>/contest/<event_id>.jpg (annotated release frame)

Method (v1):
- Court keypoint model -> rough homography, refined onto the painted lines -> pixels to court feet.
- YOLO pose for people; players = people standing inside the court lines.
- Teams by jersey colour: dark team / referees / light team (config says which team is light).
- Shooter = shooting-team player standing at the NBA-logged shot location (LOC_X/LOC_Y); the
  frame where his hands are highest is the release.
- Each player's floor spot = court position 0.5 s before release, tracked in court feet.
- Closest defender = nearest opposing (or unknown-team) player to the shooter's floor spot, in
  court feet. Each defender is measured at release and 0.5 s earlier; the smaller distance counts.
- xFG% = shooter's zone FG% x contest factor x shot-type factor (src/xfg.py).

--xfg-only recomputes xFG% from the existing contest.csv without reading the video.
"""
import argparse
import logging
import math
import shutil

import numpy as np
import pandas as pd

from src import court, xfg
from src.fetch_shots import season_from_game_id
from src.utils import ROOT, game_dir, load_config, validate_game_id, validate_video_path
from src.xfg import contest_level

log = logging.getLogger(__name__)

NOSE, L_WRIST, R_WRIST, L_ANKLE, R_ANKLE = 0, 9, 10, 15, 16  # COCO pose keypoints
NOSE_TO_ANKLE = 0.88  # share of standing height
COURT_MARGIN_FT = 3.0


# ---------- pure helpers (unit tested) ----------

def team_of(top_dark, top_light, shorts_dark):
    """'dark' / 'light' team or 'ref' from jersey colour shares (see jersey_colours), else None.

    Dark team: black top and black shorts. Referees: black trousers under a grey striped shirt.
    Light team: a mostly white top. Tuned on this broadcast (34 people labelled by hand).
    """
    if top_dark >= 0.7 and shorts_dark >= 0.45:
        return "dark"
    if shorts_dark >= 0.75:
        return "ref"
    if top_light >= 0.35:
        return "light"
    return None


def on_court(xy, margin=COURT_MARGIN_FT):
    return -margin <= xy[0] <= court.COURT_LEN + margin and -margin <= xy[1] <= court.COURT_WID + margin


def dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def pick_shooter(frames, team_group, locations, lift_bonus_ft, max_loc_ft):
    """frames: [(t, players)], player = dict(group, lift, court). locations: {basket: (x, y)}.

    Score = feet from the shot location minus lift_bonus_ft * lift (hands high = shooting).
    Returns (frame_index, player, basket, feet_from_location) or None.
    """
    best = None
    for i, (_, players) in enumerate(frames):
        for p in players:
            if p["group"] != team_group or p.get("court") is None:
                continue
            for basket, loc in locations.items():
                d = dist(p["court"], loc)
                if d > max_loc_ft:
                    continue
                score = d - lift_bonus_ft * p["lift"]
                if best is None or score < best[0]:
                    best = (score, i, p, basket, d)
    return None if best is None else best[1:]


def floor_track(frames, i, player, back_s, max_step_ft=6.0, allowed=None):
    """`player` (from frame i) followed back back_s seconds, frame by frame, by the nearest
    player in court feet. Returns {frame index: player dict}. allowed(frame_index, p) filters
    the candidates (e.g. to keep a defender's track off the shooter)."""
    t_i = frames[i][0]
    track, ref = {i: player}, player
    for k in range(i - 1, -1, -1):
        t, players = frames[k]
        if t < t_i - back_s - 1e-6:
            break
        cands = [p for p in players if p.get("court") is not None and (allowed is None or allowed(k, p))]
        if not cands:
            break
        near = min(cands, key=lambda p: dist(p["court"], ref["court"]))
        if dist(near["court"], ref["court"]) > max_step_ft:
            break
        track[k] = ref = near
    return track


def floor_spot(frames, i, player, back_s, max_step_ft=6.0):
    """Court position of `player` back_s seconds before frame i. Half a second before release a
    shooter's feet are on the floor; at release they are in the air, which throws it off."""
    track = floor_track(frames, i, player, back_s, max_step_ft)
    return track[min(track)]["court"]


def closest_defender(frames, i, shooter, defenders, back_s):
    """(feet, defender) for the closest defender. Each defender is measured from the shooter's
    floor spot at two moments, keeping the smaller: where they stand at release, and where they
    stood back_s earlier (a jumping defender's feet leave the floor and read too far away).
    A defender's track is kept off the shooter's own track."""
    shooter_track = floor_track(frames, i, shooter, back_s)
    spot = shooter_track[min(shooter_track)]["court"]
    best = None
    for d in defenders:
        track = floor_track(frames, i, d, back_s, allowed=lambda k, p: p is not shooter_track.get(k))
        ft = min(dist(spot, d["court"]), dist(spot, track[min(track)]["court"]))
        if best is None or ft < best[0]:
            best = (ft, d)
    return best


# ---------- video ----------

def load_model(name):
    from ultralytics import YOLO
    path = ROOT / "models" / name
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        YOLO(name)  # ultralytics downloads its released weights into the working directory
        shutil.move(name, path)
    return YOLO(str(path))


def jersey_colours(frame, box):
    """(top_dark, top_light, shorts_dark): shares of the grey-ish pixels (court and skin excluded)
    on the torso that are black / white, and on the shorts that are black."""
    import cv2
    x1, y1, x2, y2 = (int(v) for v in box)
    h, w = y2 - y1, x2 - x1

    def shares(lo, hi):
        crop = frame[max(0, y1 + int(lo * h)): max(0, y1 + int(hi * h)), max(0, x1 + w // 5): max(0, x2 - w // 5)]
        if crop.size == 0:
            return 0.0, 0.0
        lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).astype(float)
        neutral = np.hypot(lab[..., 1] - 128, lab[..., 2] - 128) < 14
        n = max(1, neutral.sum())
        return (neutral & (lab[..., 0] < 70)).sum() / n, (neutral & (lab[..., 0] >= 150)).sum() / n

    top_dark, top_light = shares(0.2, 0.5)
    shorts_dark, _ = shares(0.5, 0.68)
    return top_dark, top_light, shorts_dark


def detect_players(model, frame, ccfg):
    r = model.predict(frame, imgsz=ccfg["imgsz"], conf=0.3, device=ccfg.get("device") or None,
                      verbose=False)[0]
    if r.keypoints is None:
        return []
    players = []
    for box, kp in zip(r.boxes.xyxy.tolist(), r.keypoints.data.cpu().numpy()):
        ok = lambda j: kp[j][2] >= 0.3
        ankles = [kp[j] for j in (L_ANKLE, R_ANKLE) if ok(j)]
        foot = ((box[0] + box[2]) / 2, max(a[1] for a in ankles) if ankles else box[3])
        height = (foot[1] - kp[NOSE][1]) / NOSE_TO_ANKLE if ok(NOSE) and ankles else (box[3] - box[1]) * 0.95
        lift = 0.0
        if ok(NOSE) and ok(L_WRIST) and ok(R_WRIST) and height > 1:
            lift = max(0.0, (kp[NOSE][1] - max(kp[L_WRIST][1], kp[R_WRIST][1])) / height)
        players.append({"box": tuple(box), "foot": foot, "lift": lift,
                        "group": team_of(*jersey_colours(frame, box)), "court": None})
    return players


def read_frames(cap, t0, t1, fps):
    import cv2
    t = t0
    while t <= t1:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, frame = cap.read()
        if ok:
            yield t, frame
        t += 1 / fps


def annotate(frame, H, players, shooter, defenders, closest, text):
    import cv2
    img = frame.copy()
    if H is not None:  # the fitted court lines
        p = cv2.perspectiveTransform(court.LINES.reshape(-1, 1, 2), np.linalg.inv(H)).reshape(-1, 2)
        for x, y in p.astype(int):
            if 0 <= x < img.shape[1] and 0 <= y < img.shape[0]:
                cv2.circle(img, (x, y), 3, (255, 0, 255), -1)
    for p in players:
        b = [int(v) for v in p["box"]]
        color = (0, 200, 255) if p is shooter else (60, 60, 255) if p in defenders else (170, 170, 170)
        cv2.rectangle(img, b[:2], b[2:], color, 6 if p is shooter else 2)
    if closest is not None:
        f1 = [int(v) for v in shooter["foot"]]
        f2 = [int(v) for v in closest["foot"]]
        cv2.line(img, f1, f2, (60, 60, 255), 5)
    cv2.rectangle(img, (0, 0), (img.shape[1], 120), (0, 0, 0), -1)
    cv2.putText(img, text, (30, 85), cv2.FONT_HERSHEY_SIMPLEX, 2.2, (255, 255, 255), 5)
    return cv2.resize(img, None, fx=0.5, fy=0.5)


def measure_shot(pose, court_model, cap, shot, cfg, light_team, out_img):
    import cv2
    ccfg = cfg["contest"]
    frames, images, homs = [], [], []
    for t, frame in read_frames(cap, shot.video_ts - ccfg["search_before_s"],
                                shot.video_ts + ccfg["search_after_s"], ccfg["sample_fps"]):
        H = court.frame_homography(court_model, frame, ccfg.get("device") or None,
                                   ccfg["court_min_conf"], ccfg["court_min_quality"])
        players = []
        if H is not None:
            for p in detect_players(pose, frame, ccfg):
                p["court"] = court.to_court(H, [p["foot"]])[0]
                if on_court(p["court"]):
                    players.append(p)
        frames.append((t, players))
        images.append(frame)
        homs.append(H)
    if not any(ps for _, ps in frames):
        return {"status": "no_court", "detail": "court not found in any frame"}

    team = "light" if shot.TEAM_NAME == light_team else "dark"
    other = "dark" if team == "light" else "light"
    locations = {b: court.shot_location(shot.LOC_X, shot.LOC_Y, b) for b in ("left", "right")}
    max_loc = max(ccfg["max_loc_error_ft"], ccfg["max_loc_error_per_ft"] * shot.SHOT_DISTANCE)
    found = pick_shooter(frames, team, locations, ccfg["lift_bonus_ft"], max_loc)
    if found is None:
        return {"status": "no_shooter", "detail": "no shooting-team player near the logged shot spot"}
    i, shooter, basket, loc_err = found
    t, players = frames[i]
    # a defender jumping at the shooter often hides their jersey, so unknown team counts too
    defenders = [p for p in players if p is not shooter and p["group"] in (other, None)]
    if not defenders:
        return {"status": "no_defender", "release_ts": round(t, 2), "basket": basket}

    ft, closest = closest_defender(frames, i, shooter, defenders, ccfg["floor_lookback_s"])
    cv2.imwrite(str(out_img), annotate(
        images[i], homs[i], players, shooter, defenders, closest,
        f"{shot.PLAYER_NAME}: closest D {ft:.1f} ft ({contest_level(ft)}), {loc_err:.1f} ft from logged spot"))
    return {"status": "ok", "release_ts": round(t, 2), "basket": basket, "loc_error_ft": round(loc_err, 1),
            "defender_ft": round(ft, 1), "contest": contest_level(ft), "players_seen": len(players),
            "defenders_seen": len(defenders)}


def contest_game(game_id, video):
    import cv2
    cfg = load_config()
    light_team = ((cfg.get("games") or {}).get(game_id) or {}).get("light_jersey_team")
    if not light_team:
        raise SystemExit(f'Set games: "{game_id}": light_jersey_team: <TEAM_NAME> in config.yaml')
    court_weights = ROOT / "models" / cfg["contest"]["court_model"]
    if not court_weights.exists():
        raise SystemExit(f"Missing {court_weights}: train it with python -m src.court --train ...")
    gdir = game_dir(game_id)
    shots = synced_shots(gdir)

    from ultralytics import YOLO
    pose = load_model(cfg["contest"]["model"])
    court_model = YOLO(str(court_weights))
    cap = cv2.VideoCapture(str(video))
    img_dir = gdir / "contest"
    img_dir.mkdir(exist_ok=True)
    rows = []
    for n, shot in enumerate(shots.itertuples(), 1):
        r = measure_shot(pose, court_model, cap, shot, cfg, light_team, img_dir / f"{int(shot.GAME_EVENT_ID)}.jpg")
        r["GAME_EVENT_ID"] = shot.GAME_EVENT_ID
        log.info("[%d/%d] event %s %s: %s", n, len(shots), shot.GAME_EVENT_ID, shot.PLAYER_NAME,
                 f"D {r['defender_ft']} ft {r['contest']} (spot err {r['loc_error_ft']} ft)"
                 if r["status"] == "ok" else r["status"])
        rows.append(r)
    cap.release()
    out = add_xfg(pd.DataFrame(rows), shots, game_id, cfg)
    out.to_csv(gdir / "contest.csv", index=False)
    log.info("Measured %d/%d synced shots -> %s", (out["status"] == "ok").sum(), len(out), gdir / "contest.csv")
    return out


def synced_shots(gdir):
    sync = pd.read_csv(gdir / "sync.csv")
    missing = [c for c in xfg.ZONE_COLS if c not in sync.columns]
    if missing:  # sync.csv written before shots.csv carried the zone columns
        zones_csv = pd.read_csv(gdir / "shots.csv", usecols=["GAME_EVENT_ID"] + missing)
        sync = sync.merge(zones_csv, on="GAME_EVENT_ID", how="left")
    return sync[sync["video_ts"].notna()]


XFG_COLS = ["zone_fg", "zone_makes", "zone_attempts", "league_zone_fg", "contest_factor", "type_factor", "player_factor", "spot_factor",
            "xfg", "league_xfg", "difficulty", "difficulty_label", "pts_above_expected"]


def add_xfg(measured, shots, game_id, cfg):
    """measured: contest rows (status, defender_ft, GAME_EVENT_ID) -> same rows with xFG% columns."""
    season, _ = season_from_game_id(game_id)
    factors = xfg.contest_factors(xfg.fetch_contest_splits(season, cfg))
    zones = {pid: xfg.fetch_player_zones(pid, season, cfg) for pid in xfg.player_ids(shots)}
    type_factors = xfg.shot_type_factors(zones.values(), cfg["xfg"]["type_prior_makes"])
    prior = cfg["xfg"]["zone_prior_attempts"]
    by_id = {s.GAME_EVENT_ID: s for s in shots.itertuples()}
    out = measured.drop(columns=[c for c in XFG_COLS if c in measured.columns])
    rows = []
    for r in out.to_dict("records"):
        shot = by_id[r["GAME_EVENT_ID"]]
        if r["status"] == "ok":
            _, profile, league = zones[shot.PLAYER_ID]
            r.update(xfg.shot_xfg(shot._asdict(), r["defender_ft"], profile, league, factors, prior, type_factors,
                                  {k: cfg["xfg"][k] for k in ("player_weight", "spot_weight", "contest_penalty_weight")}))
            pts = 3 if str(shot.SHOT_TYPE).startswith("3") else 2
            r["pts_above_expected"] = round(pts * (shot.SHOT_MADE_FLAG - r["xfg"]), 2)
            log.info("event %s %s, %s: xFG %.0f%% (zone %.0f%% x contest %.2f x type %.2f)",
                     shot.GAME_EVENT_ID, shot.PLAYER_NAME, shot.ACTION_TYPE, 100 * r["xfg"],
                     100 * r["zone_fg"], r["contest_factor"], r["type_factor"])
        rows.append(r)
    return pd.DataFrame(rows)


def rescore_game(game_id):
    """Recompute xFG% in contest.csv from NBA data only (no video)."""
    cfg = load_config()
    gdir = game_dir(game_id)
    out = add_xfg(pd.read_csv(gdir / "contest.csv"), synced_shots(gdir), game_id, cfg)
    out.to_csv(gdir / "contest.csv", index=False)
    log.info("Rescored %d shots -> %s", out["xfg"].notna().sum(), gdir / "contest.csv")
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--game-id", required=True)
    p.add_argument("--video")
    p.add_argument("--xfg-only", action="store_true", help="recompute xFG%% from contest.csv, no video")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if args.xfg_only:
        rescore_game(validate_game_id(args.game_id))
    elif not args.video:
        p.error("--video is required unless --xfg-only")
    else:
        contest_game(validate_game_id(args.game_id), validate_video_path(args.video))


if __name__ == "__main__":
    main()
