"""Step 2: sync NBA shots to video timestamps by OCR'ing the scoreboard clock.

Usage:
  python -m src.sync_clock --game-id 0022400123 --video data/video/game.mp4
  python -m src.sync_clock ... --preview-crop   # save a frame with crop boxes to check config
  python -m src.sync_clock ... --cut-clips      # also write per-shot clips with ffmpeg

Inputs:  data/<game_id>/shots.csv (from fetch_shots), config.yaml, sync_overrides.yaml
Outputs: data/<game_id>/clock_samples.csv (OCR cache), data/<game_id>/sync.csv,
         data/<game_id>/clips/<event_id>.mp4 (with --cut-clips)
"""
import argparse
import logging
import re
import subprocess

import pandas as pd

from src.utils import ROOT, game_dir, load_config, load_yaml, validate_game_id, validate_video_path

log = logging.getLogger(__name__)

CLOCK_RE = re.compile(r"^(\d{1,2})[:.]?(\d{2})$")  # 11:45 (OCR often reads ":" as "." or drops it)
TENTHS_RE = re.compile(r"^(\d{1,2})\.(\d)$")    # 45.3 (under a minute)
PERIOD_RE = re.compile(r"^(\d)?(ST|ND|RD|TH|OT|Q)$")


# ---------- pure parsing / matching (unit tested) ----------

def parse_clock(text):
    """Scoreboard text -> seconds remaining in period (float), or None."""
    t = text.strip().replace(" ", "")
    m = CLOCK_RE.match(t)
    if m:
        mins, secs = int(m.group(1)), int(m.group(2))
        return float(mins * 60 + secs) if mins <= 12 and secs < 60 else None
    m = TENTHS_RE.match(t)
    if m:
        return int(m.group(1)) + int(m.group(2)) / 10
    return None


def parse_period(text):
    """'1st' -> 1, 'Q3' -> 3, 'OT' -> 5, '2OT' -> 6, else None."""
    t = text.strip().upper().replace(" ", "")
    if t.startswith("Q") and t[1:].isdigit():   # Q3 style
        t = t[1:] + "Q"
    m = PERIOD_RE.match(t)
    if not m:
        return None
    num, suffix = m.group(1), m.group(2)
    if suffix == "OT":
        return 4 + (int(num) if num else 1)
    if num and 1 <= int(num) <= 4:
        return int(num)
    return None


def match_shot(samples, period, clock_s, max_gap_s):
    """Find the video time when the game clock first reads `clock_s` in `period`.

    samples: list of (video_s, period, clock_s) sorted by video_s.
    Returns (video_s or None, method_or_reason).
    """
    same = [(v, c) for v, p, c in samples if p == period]
    if not same:
        return None, "no clock reads for period"
    for v, c in same:
        if int(c) == int(clock_s):
            return v, "ocr_exact"
    # No exact read: interpolate between the last read above and first read below.
    before = [(v, c) for v, c in same if c > clock_s]
    after = [(v, c) for v, c in same if c < clock_s]
    if before and after:
        (v1, c1), (v2, c2) = before[-1], after[0]
        if 0 < v2 - v1 <= max_gap_s and c1 != c2:
            return v1 + (c1 - clock_s) / (c1 - c2) * (v2 - v1), "ocr_interp"
    return None, "clock value not found in OCR reads"


def clean_samples(samples):
    """Drop reads where the clock goes up within a period (OCR noise)."""
    out, last = [], {}
    for v, p, c in samples:
        if p in last and c > last[p] + 1:
            continue
        last[p] = c
        out.append((v, p, c))
    return out


# ---------- OCR over video ----------

def crop(frame, box, upscale):
    import cv2
    x, y, w, h = box
    img = cv2.cvtColor(frame[y:y + h, x:x + w], cv2.COLOR_BGR2GRAY)
    return cv2.resize(img, None, fx=upscale, fy=upscale, interpolation=cv2.INTER_CUBIC)


def read_text(reader, img, allowlist, min_conf):
    parts = [t for _, t, conf in reader.readtext(img, allowlist=allowlist) if conf >= min_conf]
    return "".join(parts)


def ocr_video(video, bcast, ocr_cfg):
    import cv2
    import easyocr

    reader = easyocr.Reader(["en"], verbose=False)
    cap = cv2.VideoCapture(str(video))
    # Use each frame's own timestamp, not frame_index / fps: screen recordings are
    # variable frame rate, and the index drifts many seconds from real video time.
    rows, next_s = [], 0.0
    while True:
        ok = cap.grab()
        if not ok:
            break
        video_s = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
        if video_s >= next_s:
            next_s = video_s + ocr_cfg["sample_every_s"]
            _, frame = cap.retrieve()
            up, conf = ocr_cfg["upscale"], ocr_cfg["min_confidence"]
            clock_txt = read_text(reader, crop(frame, bcast["clock_crop"], up), "0123456789:.", conf)
            period_txt = read_text(reader, crop(frame, bcast["period_crop"], up),
                                   "0123456789STNDRDHOTQstndrdhotq", conf)
            rows.append({"video_s": video_s, "clock_text": clock_txt, "period_text": period_txt,
                         "clock_s": parse_clock(clock_txt), "period": parse_period(period_txt)})
            if len(rows) % 200 == 0:
                log.info("OCR %.0f s of video", video_s)
    cap.release()
    return pd.DataFrame(rows)


def save_crop_preview(video, bcast, out_path):
    import cv2
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_MSEC, 60_000)  # a frame ~1 min in, past any intro
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError("Could not read a frame from the video")
    for key, color in (("clock_crop", (0, 255, 0)), ("period_crop", (0, 0, 255))):
        x, y, w, h = bcast[key]
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
    cv2.imwrite(str(out_path), frame)
    log.info("Wrote crop preview %s", out_path)


def cut_clip(video, start_s, end_s, out_path):
    # Argument list, never a shell string.
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{max(0.0, start_s):.3f}",
         "-i", str(video), "-t", f"{end_s - max(0.0, start_s):.3f}",
         "-c:v", "libx264", "-an", str(out_path)],
        check=True,
    )


# ---------- main step ----------

def sync_game(game_id, video, broadcast="default", cut_clips=False, reocr=False):
    cfg = load_config()
    bcast = cfg["broadcasts"][broadcast]
    gdir = game_dir(game_id)
    shots = pd.read_csv(gdir / "shots.csv")

    samples_file = gdir / "clock_samples.csv"
    if samples_file.exists() and not reocr:
        samples_df = pd.read_csv(samples_file)
    else:
        samples_df = ocr_video(video, bcast, cfg["ocr"])
        samples_df.to_csv(samples_file, index=False)
    good = samples_df.dropna(subset=["clock_s", "period"]).sort_values("video_s")
    log.info("OCR: %d/%d samples readable", len(good), len(samples_df))
    samples = clean_samples(list(zip(good.video_s, good.period.astype(int), good.clock_s)))

    overrides = (load_yaml(ROOT / "sync_overrides.yaml").get(game_id) or {})
    s = cfg["sync"]
    results = []
    for shot in shots.itertuples():
        clock_s = shot.MINUTES_REMAINING * 60 + shot.SECONDS_REMAINING
        if shot.GAME_EVENT_ID in overrides:
            ts, how = float(overrides[shot.GAME_EVENT_ID]), "override"
        else:
            ts, how = match_shot(samples, shot.PERIOD, clock_s, s["max_interp_gap_s"])
        results.append({
            "video_ts": ts,
            "window_start": None if ts is None else max(0.0, ts - s["window_before_s"]),
            "window_end": None if ts is None else ts + s["window_after_s"],
            "sync_source": how if ts is not None else "none",
            "skip_reason": "" if ts is not None else how,
        })
    out = pd.concat([shots.reset_index(drop=True), pd.DataFrame(results)], axis=1)
    out.to_csv(gdir / "sync.csv", index=False)

    synced = out["video_ts"].notna()
    log.info("Synced %d/%d jump shots (%.0f%%) -> %s", synced.sum(), len(out),
             100 * synced.mean() if len(out) else 0, gdir / "sync.csv")
    for r in out[~synced].itertuples():
        log.warning("Unsynced event %s (Q%s %d:%02d): %s", r.GAME_EVENT_ID, r.PERIOD,
                    r.MINUTES_REMAINING, r.SECONDS_REMAINING, r.skip_reason)

    if cut_clips:
        clips = gdir / "clips"
        clips.mkdir(exist_ok=True)
        for r in out[synced].itertuples():
            cut_clip(video, r.window_start, r.window_end, clips / f"{int(r.GAME_EVENT_ID)}.mp4")
        log.info("Wrote %d clips to %s", synced.sum(), clips)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--game-id", required=True)
    p.add_argument("--video", required=True)
    p.add_argument("--broadcast", default="default", help="key under broadcasts: in config.yaml")
    p.add_argument("--preview-crop", action="store_true")
    p.add_argument("--cut-clips", action="store_true")
    p.add_argument("--reocr", action="store_true", help="ignore cached clock_samples.csv")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    game_id = validate_game_id(args.game_id)
    video = validate_video_path(args.video)
    cfg = load_config()
    if args.broadcast not in cfg["broadcasts"]:
        raise SystemExit(f"Unknown broadcast {args.broadcast!r} in config.yaml")
    if args.preview_crop:
        save_crop_preview(video, cfg["broadcasts"][args.broadcast], game_dir(game_id) / "crop_preview.png")
        return
    sync_game(game_id, video, args.broadcast, args.cut_clips, args.reocr)


if __name__ == "__main__":
    main()
