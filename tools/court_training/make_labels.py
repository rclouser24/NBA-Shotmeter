"""Turn registered frames into a YOLO pose dataset for fine-tuning the court model.

For each registered frame (at most one every --gap seconds) the 33 landmarks in
src.court.COURT_POINTS are projected through its homography and written as labels; frames
between --holdout-t0 and --holdout-t1 go to the validation split, the rest to training.
The dataset yaml also trains on the original Roboflow images so the model keeps working on
regular courts.

Usage:
  python -m tools.court_training.make_labels --track data/court_track.npz --video data/video/game.mp4 \
      --out data/court_finetune --holdout-t0 900 --holdout-t1 1120 --base-dataset data/court_dataset
Then fine-tune:
  python -m src.court --train data/court_finetune/court.yaml --epochs 30 --start models/court_keypoints.pt
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

from src.court import COURT_POINTS

IMG_SIZE = 576
# Landmark i <-> its mirror image across half court (the dataset's flip_idx)
FLIP_IDX = [27, 28, 29, 30, 31, 32, 26, 24, 25, 21, 22, 23, 18, 19, 20, 15, 16, 17,
            12, 13, 14, 9, 10, 11, 7, 8, 6, 0, 1, 2, 3, 4, 5]


def label_line(G, w, h):
    """YOLO pose label for one frame (box = the court outline, 33 keypoints) or None."""
    pts = np.float32([COURT_POINTS[i] for i in range(33)])
    p = cv2.perspectiveTransform(pts.reshape(-1, 1, 2), G).reshape(-1, 2)
    vis = (p[:, 0] >= 0) & (p[:, 0] < w) & (p[:, 1] >= 0) & (p[:, 1] < h)
    if vis.sum() < 4:
        return None
    corners = np.float32([(0, 0), (94, 0), (94, 50), (0, 50)])
    c = cv2.perspectiveTransform(corners.reshape(-1, 1, 2), G).reshape(-1, 2)
    x0, y0 = np.clip(c.min(0), 0, [w, h])
    x1, y1 = np.clip(c.max(0), 0, [w, h])
    vals = [(x0 + x1) / 2 / w, (y0 + y1) / 2 / h, (x1 - x0) / w, (y1 - y0) / h]
    for (x, y), v in zip(p, vis):
        vals += [x / w, y / h, 2] if v else [0, 0, 0]
    return "0 " + " ".join(str(v) if isinstance(v, int) else f"{v:.6f}" for v in vals)


def write_yaml(path, root, train, val, test=None):
    lines = [f"path: {Path(root).resolve()}", f"train: {train}", f"val: {val}"]
    if test:
        lines.append(f"test: {test}")
    lines += ["kpt_shape: [33, 3]", f"flip_idx: {FLIP_IDX}", "nc: 1", "names: ['court']"]
    Path(path).write_text("\n".join(lines) + "\n")


def make_labels(track, video, out, holdout, min_quality=0.28, gap=2.0, base_dataset=None):
    d = np.load(track)
    out = Path(out)
    for split in ("train", "valid"):
        (out / split / "images").mkdir(parents=True, exist_ok=True)
        (out / split / "labels").mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video))
    last, n = {"train": -99.0, "valid": -99.0}, {"train": 0, "valid": 0}
    for t, G, q in zip(d["t"], d["H"], d["q"][:, 0]):
        if not q >= min_quality:
            continue
        split = "valid" if holdout[0] <= t <= holdout[1] else "train"
        if t - last[split] < gap:
            continue
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, f = cap.read()
        if not ok:
            continue
        label = label_line(G, f.shape[1], f.shape[0])
        if label is None:
            continue
        name = f"frame_{t:07.2f}"
        cv2.imwrite(str(out / split / "images" / f"{name}.jpg"), cv2.resize(f, (IMG_SIZE, IMG_SIZE)),
                    [cv2.IMWRITE_JPEG_QUALITY, 92])
        (out / split / "labels" / f"{name}.txt").write_text(label + "\n")
        last[split], n[split] = t, n[split] + 1
    train = "train/images"
    if base_dataset:  # keep the regular-court images in training
        train = f"[train/images, {(Path(base_dataset) / 'train' / 'images').resolve()}]"
    write_yaml(out / "court.yaml", out, train, "valid/images")
    return n


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--track", required=True, help=".npz from register.py")
    p.add_argument("--video", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--holdout-t0", type=float, required=True, help="validation window start (s)")
    p.add_argument("--holdout-t1", type=float, required=True)
    p.add_argument("--min-quality", type=float, default=0.28)
    p.add_argument("--gap", type=float, default=2.0, help="seconds between labelled frames")
    p.add_argument("--base-dataset", help="Roboflow export to train on as well")
    a = p.parse_args()
    n = make_labels(a.track, a.video, a.out, (a.holdout_t0, a.holdout_t1), a.min_quality, a.gap, a.base_dataset)
    print(f"{n['train']} training and {n['valid']} validation frames -> {a.out}/court.yaml")


if __name__ == "__main__":
    main()
