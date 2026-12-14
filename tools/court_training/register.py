"""Register the court in every frame of a recording, starting from a few hand-made anchors.

Used to label frames for fine-tuning the court model on a court it can't read yet. Each frame
is matched (SIFT features on the floor) against a bank of verified frames, starting with the
anchors; the match gives a rough court -> pixel homography, which is refined onto the painted
lines (src.court.refine) and kept only if it passes src.court.plausible and enough of the court
lines land on painted lines. Good fits are added to the bank every 2 s, so the bank grows to
cover new camera angles. Frames are never chained to the previous frame: that drifted.
Replays, close-ups and ads simply fail to register.

Usage:
  python -m tools.court_training.register --video data/video/game.mp4 \
      --anchors tools/court_training/anchors/<game_id>.json --out data/court_track.npz [--fps 5]

Output .npz: t (s), H (court -> pixel at full resolution, NaN where not registered),
q (line-fit quality share, feature inliers). Takes about 20 min for 18 min of video.
"""
import argparse
import json
import time

import cv2
import numpy as np

from src import court

SCALE = 0.5          # work at half resolution
MIN_QUALITY = 0.18   # share of projected line points on a painted line to accept a frame
BANK_QUALITY = 0.28  # stricter, to add a frame to the bank
MIN_VISIBLE = 150    # projected line points in frame

sift = cv2.SIFT_create(1500)
matcher = cv2.BFMatcher(cv2.NORM_L2)


def floor_features(gray, G):
    """SIFT features that lie on the court (+2 ft), so crowd and scoreboard don't match."""
    kp, des = sift.detectAndCompute(gray, None)
    if des is None:
        return np.zeros((0, 2), np.float32), None
    pts = np.float32([k.pt for k in kp])
    c = cv2.perspectiveTransform(pts.reshape(-1, 1, 2), np.linalg.inv(G)).reshape(-1, 2)
    keep = (c[:, 0] > -2) & (c[:, 0] < 96) & (c[:, 1] > -2) & (c[:, 1] < 52)
    return pts[keep], des[keep]


def fit(mask, G0, radii=(20, 12, 8, 5, 3)):
    """Refine G0 onto the line mask and check it. Returns (G, quality) or None."""
    G = court.refine(mask, G0, radii)
    if G is None or not court.plausible(G, mask.shape):
        return None
    q, visible = court.fit_quality(mask, G)
    return (G, q) if q >= MIN_QUALITY and visible >= MIN_VISIBLE else None


def match_entry(entry, pts, des, mask):
    if entry["des"] is None or len(entry["des"]) < 20:
        return None
    pairs = matcher.knnMatch(entry["des"], des, k=2)
    good = [a for a, b in (x for x in pairs if len(x) == 2) if a.distance < 0.75 * b.distance]
    if len(good) < 20:
        return None
    M, inl = cv2.findHomography(entry["pts"][[a.queryIdx for a in good]], pts[[a.trainIdx for a in good]],
                                cv2.RANSAC, 4)
    if M is None or inl.sum() < 20:
        return None
    r = fit(mask, M @ entry["G"])
    return None if r is None else (*r, int(inl.sum()))


def load_anchors(path):
    return [(a["t"], np.array(a["H"], float)) for a in json.loads(open(path).read())["anchors"]]


def register(video, anchors, fps=5.0, t0=0.0, t1=float("inf"), log_every=250):
    S = np.diag([SCALE, SCALE, 1.0])
    cap = cv2.VideoCapture(str(video))
    bank = []
    for ta, H in anchors:
        cap.set(cv2.CAP_PROP_POS_MSEC, ta * 1000)
        ok, f = cap.read()
        f = cv2.resize(f, None, fx=SCALE, fy=SCALE)
        r = fit(court.line_mask(f), S @ H, (6, 4, 3))
        if r is None:
            raise SystemExit(f"anchor at {ta} s doesn't fit its frame: redo it with anchor.py")
        print(f"anchor {ta} s: quality {r[1]:.2f}")
        pts, des = floor_features(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), r[0])
        bank.append(dict(pts=pts, des=des, G=r[0], used=0.0))

    cap.set(cv2.CAP_PROP_POS_MSEC, t0 * 1000)
    T, Hs, Q = [], [], []
    nxt, start, last_add, last_wide = t0, time.time(), -99.0, -99.0
    while cap.grab():
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
        if t > t1:
            break
        if t + 1e-6 < nxt:
            continue
        nxt += 1 / fps
        _, f = cap.retrieve()
        f = cv2.resize(f, None, fx=SCALE, fy=SCALE)
        mask, gray = court.line_mask(f), cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        kp, des = sift.detectAndCompute(gray, None)
        res = None
        if des is not None and len(kp) >= 30:
            pts = np.float32([k.pt for k in kp])
            wide = t - last_wide >= 2.0  # when lost, try many bank frames, but only every 2 s
            if wide:
                last_wide = t
            for entry in sorted(bank, key=lambda e: -e["used"])[:15 if wide else 3]:
                res = match_entry(entry, pts, des, mask)
                if res:
                    entry["used"] = t
                    break
        T.append(t)
        if res is None:
            Hs.append(np.full((3, 3), np.nan))
            Q.append((0.0, 0.0))
        else:
            G, q, inliers = res
            Hs.append(np.linalg.inv(S) @ G)
            Q.append((q, inliers))
            if t - last_add > 2 and q >= BANK_QUALITY and len(bank) < 150:
                p, d = floor_features(gray, G)
                bank.append(dict(pts=p, des=d, G=G, used=t))
                last_add = t
        if len(T) % log_every == 0:
            share = np.mean([x[0] > 0 for x in Q])
            print(f"t={t:.0f}s frames={len(T)} registered={share:.0%} bank={len(bank)} {time.time() - start:.0f}s",
                  flush=True)
    return np.array(T), np.array(Hs), np.array(Q, float)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--video", required=True)
    p.add_argument("--anchors", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--fps", type=float, default=5.0)
    p.add_argument("--t0", type=float, default=0.0)
    p.add_argument("--t1", type=float, default=float("inf"))
    a = p.parse_args()
    T, H, Q = register(a.video, load_anchors(a.anchors), a.fps, a.t0, a.t1)
    np.savez(a.out, t=T, H=H, q=Q)
    print(f"done: {len(T)} frames, {np.mean(Q[:, 0] > 0):.0%} registered -> {a.out}")


if __name__ == "__main__":
    main()
