"""Make an anchor: the court -> pixel homography for one hand-checked frame.

The base court model can't read an unusual court (e.g. the NBA Cup final floor). Mark at least
4 court landmarks you can see in one frame, then the fit is refined onto the painted lines.
Make one anchor per half of the court (camera on the left half, camera on the right half).

Usage:
  python -m tools.court_training.anchor --video data/video/game.mp4 --t 60 \
      --point 0,0:930,565 --point 19,17:1450,640 --point 19,33:1100,820 --point 0,50:300,900 \
      --anchors tools/court_training/anchors/<game_id>.json --preview anchor_60.jpg

--point is "court_x,court_y:pixel_x,pixel_y" (court feet as in src/court.py: x 0..94 from the
left baseline, y 0..50 from the far sideline; pixels at full video resolution).
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from src import court


def read_frame(video, t):
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
    ok, frame = cap.read()
    if not ok:
        raise SystemExit(f"Could not read a frame at {t} s")
    return frame


def fit_anchor(frame, court_pts, pixel_pts):
    """Homography from the marked points, refined onto the painted lines. Returns (G, quality)."""
    G, _ = cv2.findHomography(np.float32(court_pts), np.float32(pixel_pts), 0)
    if G is None:
        raise SystemExit("Points don't define a homography (need 4+, not all on one line)")
    mask = court.line_mask(frame)
    refined = court.refine(mask, G, radii=(12, 8, 5, 3, 2))
    G = refined if refined is not None else G
    return G, court.fit_quality(mask, G)[0]


def draw(frame, G):
    img = frame.copy()
    for x, y in court._project(G, court.court_lines(0.25)).astype(int):
        if 0 <= x < img.shape[1] and 0 <= y < img.shape[0]:
            cv2.circle(img, (x, y), 3, (255, 0, 255), -1)
    return img


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--video", required=True)
    p.add_argument("--t", type=float, required=True, help="frame time in seconds")
    p.add_argument("--point", action="append", required=True, help="court_x,court_y:pixel_x,pixel_y")
    p.add_argument("--anchors", required=True, help="JSON file to add the anchor to (created if missing)")
    p.add_argument("--preview", help="write the frame with the fitted court lines drawn")
    a = p.parse_args()
    pairs = [tuple(tuple(map(float, half.split(","))) for half in s.split(":")) for s in a.point]
    frame = read_frame(a.video, a.t)
    G, q = fit_anchor(frame, [c for c, _ in pairs], [px for _, px in pairs])
    print(f"anchor at {a.t} s: {q:.0%} of visible line points land on a painted line")
    if a.preview:
        cv2.imwrite(a.preview, draw(frame, G))
    path = Path(a.anchors)
    data = json.loads(path.read_text()) if path.exists() else {"anchors": []}
    data["anchors"] = [x for x in data["anchors"] if x["t"] != a.t] + [{"t": a.t, "H": G.tolist()}]
    path.write_text(json.dumps(data, indent=1))


if __name__ == "__main__":
    main()
