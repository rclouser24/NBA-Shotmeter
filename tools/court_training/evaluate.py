"""Check a court model against the registered frames it was not trained on, in court feet.

For held-out registered frames (one per second), runs the model the way src.contest does
(src.court.frame_homography) and measures where a grid of court points lands compared with
the registration.

Usage:
  python -m tools.court_training.evaluate --track data/court_track.npz --video data/video/game.mp4 \
      --weights models/court_keypoints.pt --t0 900 --t1 1120 [--worst worst.jpg]
"""
import argparse

import cv2
import numpy as np
from ultralytics import YOLO

from src import court


def evaluate(track, video, weights, t0, t1, device="mps"):
    d = np.load(track)
    model = YOLO(str(weights))
    cap = cv2.VideoCapture(str(video))
    gx, gy = np.meshgrid(np.arange(0, 95, 4), np.arange(0, 51, 4))
    grid = np.float32(np.stack([gx.ravel(), gy.ravel()], 1))
    errs, tried, worst, last = [], 0, [], -99.0
    for t, G, q in zip(d["t"], d["H"], d["q"][:, 0]):
        if not (t0 <= t <= t1 and q > 0) or t - last < 1.0:
            continue
        last, tried = t, tried + 1
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, f = cap.read()
        H = court.frame_homography(model, f, device) if ok else None
        if H is None:
            continue
        px = cv2.perspectiveTransform(grid.reshape(-1, 1, 2), G).reshape(-1, 2)
        vis = (px[:, 0] >= 0) & (px[:, 0] < f.shape[1]) & (px[:, 1] >= 0) & (px[:, 1] < f.shape[0])
        back = cv2.perspectiveTransform(px[vis].reshape(-1, 1, 2), H).reshape(-1, 2)
        errs.append(float(np.median(np.hypot(*(back - grid[vis]).T))))
        worst.append((errs[-1], t, f, H, G))
    worst.sort(key=lambda x: -x[0])
    return np.array(errs), tried, worst[:4]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--track", required=True)
    p.add_argument("--video", required=True)
    p.add_argument("--weights", required=True)
    p.add_argument("--t0", type=float, required=True)
    p.add_argument("--t1", type=float, required=True)
    p.add_argument("--device", default="mps")
    p.add_argument("--worst", help="save the 4 worst frames: registration green, model magenta")
    a = p.parse_args()
    errs, tried, worst = evaluate(a.track, a.video, a.weights, a.t0, a.t1, a.device)
    if not len(errs):
        raise SystemExit(f"the model fitted none of {tried} held-out frames")
    print(f"fitted {len(errs)}/{tried} held-out frames; median error {np.median(errs):.2f} ft, "
          f"90th percentile {np.percentile(errs, 90):.2f} ft, under 1 ft {np.mean(errs < 1):.0%}")
    if a.worst:
        lines, tiles = court.court_lines(0.25), []
        for e, t, f, H, G in worst:
            for M, col in ((G, (0, 255, 0)), (np.linalg.inv(H), (255, 0, 255))):
                for x, y in court._project(M, lines).astype(int):
                    if 0 <= x < f.shape[1] and 0 <= y < f.shape[0]:
                        cv2.circle(f, (x, y), 4, col, -1)
            cv2.putText(f, f"{t:.0f}s {e:.1f} ft", (40, 120), 0, 3, (0, 255, 255), 6)
            tiles.append(cv2.resize(f, (735, 401)))
        while len(tiles) < 4:
            tiles.append(np.zeros((401, 735, 3), np.uint8))
        cv2.imwrite(a.worst, np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])]))


if __name__ == "__main__":
    main()
