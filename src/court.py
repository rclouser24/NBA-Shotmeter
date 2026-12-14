"""Court mapping: detect court landmarks in a broadcast frame and map pixels to court feet.

Court coordinates are in feet: x = 0..94 from the left baseline to the right baseline,
y = 0..50 from the far sideline (top of the broadcast) to the near sideline.

The keypoint model is a YOLO pose model trained locally (python -m src.court --train ...) on
Roboflow's basketball-court-detection-2 dataset (CC BY 4.0), 33 landmarks.
Fine-tuning for courts it can't read (anchors, registration, labels, evaluation):
tools/court_training/README.md.
"""
import numpy as np

COURT_LEN, COURT_WID = 94.0, 50.0
BASKET_FROM_BASELINE = 5.25

# Landmark index -> court (x, y) in feet. Right half read off the dataset's labels; left half
# mirrors it through the dataset's flip_idx (0<->27 ... 14<->20; 15-17 are on half court).
_RIGHT = {
    27: (94, 0), 28: (94, 3), 29: (94, 17), 30: (94, 33), 31: (94, 47), 32: (94, 50),  # baseline
    26: (94 - BASKET_FROM_BASELINE, 25),                    # basket
    24: (80, 3), 25: (80, 47),                              # corner-3 line ends (14 ft out)
    21: (75, 17), 22: (75, 25), 23: (75, 33),               # free-throw line
    18: (66, 0), 19: (65, 25), 20: (66, 50),                # sideline hash / top of the arc
}
_MIRROR = {27: 0, 28: 1, 29: 2, 30: 3, 31: 4, 32: 5, 26: 6, 24: 7, 25: 8,
           21: 9, 22: 10, 23: 11, 18: 12, 19: 13, 20: 14}
COURT_POINTS = dict(_RIGHT)
COURT_POINTS.update({_MIRROR[i]: (COURT_LEN - x, y) for i, (x, y) in _RIGHT.items()})
COURT_POINTS.update({15: (47, 0), 16: (47, 25), 17: (47, 50)})


def shot_location(loc_x, loc_y, basket):
    """NBA LOC_X/LOC_Y (tenths of ft from the basket, +LOC_X = shooter's right) -> court ft.

    basket: "left" (x = 5.25) or "right" (x = 88.75).
    """
    if basket == "right":
        return COURT_LEN - BASKET_FROM_BASELINE - loc_y / 10, 25 + loc_x / 10
    return BASKET_FROM_BASELINE + loc_y / 10, 25 - loc_x / 10


LEFT_HALF = set(range(0, 15)) | {15, 16, 17}
RIGHT_HALF = set(range(15, 33))


def _fit(keypoints, idx):
    import cv2
    if len(idx) < 4:
        return None, None
    src = np.array([keypoints[i][:2] for i in idx], np.float32)
    dst = np.array([COURT_POINTS[i] for i in idx], np.float32)
    H, inliers = cv2.findHomography(src, dst, cv2.RANSAC, 1.5)
    if H is None or inliers is None or inliers.sum() < 4:
        return None, None
    proj = cv2.perspectiveTransform(src.reshape(-1, 1, 2), H).reshape(-1, 2)
    err = float(np.median(np.hypot(*(proj - dst).T)))
    return H, (int(inliers.sum()), -err)


def homography(keypoints, min_conf=0.5):
    """keypoints: (33, 3) array of x, y, conf in frame pixels -> 3x3 pixel->court matrix or None.

    A broadcast frame shows one half of the court; the model sometimes labels a landmark with its
    mirror-image twin. Fit each half (with the half-court line) separately and keep the better fit.
    """
    seen = [i for i in range(len(keypoints)) if keypoints[i][2] >= min_conf and i in COURT_POINTS]
    best = (None, None)
    for half in (LEFT_HALF, RIGHT_HALF):
        H, score = _fit(keypoints, [i for i in seen if i in half])
        if H is not None and (best[1] is None or score > best[1]):
            best = (H, score)
    return best[0]


def to_court(H, pts):
    """Pixel points [(x, y), ...] -> court feet [(x, y), ...]."""
    import cv2
    arr = np.array(pts, np.float32).reshape(-1, 1, 2)
    return [tuple(p) for p in cv2.perspectiveTransform(arr, H).reshape(-1, 2)]


def detect_court(model, frame, device=None, imgsz=576):
    """Court keypoints (33, 3) in frame pixels. Frames are stretched to a square, as in training."""
    import cv2
    h, w = frame.shape[:2]
    sq = cv2.resize(frame, (imgsz, imgsz))
    r = model.predict(sq, imgsz=imgsz, conf=0.25, device=device, verbose=False)[0]
    if r.keypoints is None or len(r.keypoints) == 0:
        return None
    best = int(r.boxes.conf.argmax())
    kp = r.keypoints.data[best].cpu().numpy().copy()
    kp[:, 0] *= w / imgsz
    kp[:, 1] *= h / imgsz
    return kp


# ---------- line refinement ----------
# The keypoint model gets the court roughly right; the painted lines pin it down. ICP: project
# the court's lines, match each point to the nearest white-line pixel, refit, shrink the radius.

def court_lines(step=0.5):
    """Points (court ft) along the painted lines: boundary, half-court line, both lanes, free-throw
    circles (outer halves) and three-point lines."""
    pts = []

    def seg(a, b):
        n = max(2, int(np.hypot(b[0] - a[0], b[1] - a[1]) / step))
        pts.extend(zip(np.linspace(a[0], b[0], n), np.linspace(a[1], b[1], n)))

    def arc(c, r, a0, a1):
        a = np.linspace(a0, a1, max(2, int(abs(a1 - a0) * r / step)))
        pts.extend(zip(c[0] + r * np.cos(a), c[1] + r * np.sin(a)))

    seg((0, 0), (94, 0)); seg((0, 50), (94, 50)); seg((0, 0), (0, 50)); seg((94, 0), (94, 50))
    seg((47, 0), (47, 50))
    corner = np.arcsin(22 / 23.75)
    for left in (True, False):
        X = (lambda x: x) if left else (lambda x: COURT_LEN - x)
        face = 0 if left else np.pi  # direction from the basket toward half court
        seg((X(0), 3), (X(14), 3)); seg((X(0), 47), (X(14), 47))
        arc((X(BASKET_FROM_BASELINE), 25), 23.75, face - corner, face + corner)
        seg((X(19), 17), (X(19), 33))
        seg((X(0), 17), (X(19), 17)); seg((X(0), 33), (X(19), 33))
        arc((X(19), 25), 6, face - np.pi / 2, face + np.pi / 2)
    return np.array(pts, np.float32)


LINES = court_lines()


def line_mask(frame):
    """1 where a pixel looks like painted line: bright, unsaturated and brighter than its surroundings."""
    import cv2
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    white = (hsv[..., 2] > 160) & (hsv[..., 1] < 80)
    k = max(5, int(round(frame.shape[1] / 135)) | 1)
    tophat = cv2.morphologyEx(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), cv2.MORPH_TOPHAT, np.ones((k, k), np.uint8))
    return ((tophat > 25) & white).astype(np.uint8)


def _project(G, pts):
    import cv2
    return cv2.perspectiveTransform(pts.reshape(-1, 1, 2).astype(np.float32), G).reshape(-1, 2)


def refine(mask, G, radii=(20, 12, 8, 5, 3, 2, 2)):
    """ICP of the court lines onto the line mask. G: court -> pixel. Returns the refined G or None."""
    import cv2
    h, w = mask.shape
    ys, xs = np.nonzero(mask)
    if len(xs) < 50:
        return None
    dist, lab = cv2.distanceTransformWithLabels(1 - mask, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    nearest = np.zeros((lab.max() + 1, 2), np.float32)
    nearest[lab[ys, xs]] = np.stack([xs, ys], 1)
    for r in radii:
        p = _project(G, LINES)
        ok = (p[:, 0] >= 0) & (p[:, 0] < w - 1) & (p[:, 1] >= 0) & (p[:, 1] < h - 1)
        pi = p[ok].astype(int)
        near = dist[pi[:, 1], pi[:, 0]] < r
        if near.sum() < 30:
            return None
        G2, _ = cv2.findHomography(LINES[ok][near], nearest[lab[pi[near, 1], pi[near, 0]]], cv2.RANSAC, max(1.5, r / 3))
        if G2 is None:
            return None
        G = G2
    return G


def fit_quality(mask, G):
    """(share of the in-frame line points within 2 px of a line pixel, number of in-frame points)."""
    import cv2
    h, w = mask.shape
    dist = cv2.distanceTransform(1 - mask, cv2.DIST_L2, 3)
    p = _project(G, LINES)
    ok = (p[:, 0] >= 0) & (p[:, 0] < w - 1) & (p[:, 1] >= 0) & (p[:, 1] < h - 1)
    if not ok.any():
        return 0.0, 0
    pi = p[ok].astype(int)
    return float((dist[pi[:, 1], pi[:, 0]] <= 2).mean()), int(ok.sum())


LANES = (np.float32([(0, 17), (19, 17), (19, 33), (0, 33)]),
         np.float32([(94, 17), (75, 17), (75, 33), (94, 33)]))


def plausible(G, shape, min_lane_area=0.004):
    """Reject fits that can't be a broadcast view of a lane end: a free-throw line must be fully in
    frame, its lane must project to a convex shape covering min_lane_area to half of the frame, and the
    whole court must lie in front of the camera. This catches midcourt views (no lane to pin the fit),
    fits that collapse the court onto one line and fits that fold it through the camera."""
    import cv2
    h, w = shape[:2]
    # the whole court (with a margin) must be in front of the camera: same sign of the projective w
    edge = np.array([(-6, -6, 1), (100, -6, 1), (100, 56, 1), (-6, 56, 1)], float)
    if not (np.asarray(G) @ edge.T)[2].min() > 0 and not (np.asarray(G) @ edge.T)[2].max() < 0:
        return False
    for lane in LANES:
        p = _project(G, lane)
        ft = p[1:3]
        if not ((ft[:, 0] >= 0) & (ft[:, 0] < w) & (ft[:, 1] >= 0) & (ft[:, 1] < h)).all():
            continue
        area = abs(cv2.contourArea(p))
        if min_lane_area * w * h <= area <= 0.5 * w * h and cv2.isContourConvex(p.astype(np.int32)):
            return True
    return False


def frame_homography(model, frame, device=None, min_conf=0.5, min_quality=0.18, scale=0.5):
    """Pixel -> court H for one frame: keypoint model, then line refinement. None if it doesn't fit."""
    return frame_fit(model, frame, device, min_conf, min_quality, scale)[0]


def frame_fit(model, frame, device=None, min_conf=0.5, min_quality=0.18, scale=0.5):
    """(pixel -> court H or None, detected keypoints (33, 3) or None) for one frame."""
    import cv2
    kp = detect_court(model, frame, device)
    H = homography(kp, min_conf) if kp is not None else None
    if H is None:
        return None, kp
    S = np.diag([scale, scale, 1.0])
    small = cv2.resize(frame, None, fx=scale, fy=scale)
    mask = line_mask(small)
    G = refine(mask, S @ np.linalg.inv(H))
    if G is None or not plausible(G, mask.shape):
        return None, kp
    q, n = fit_quality(mask, G)
    if q < min_quality or n < 150:
        return None, kp
    return np.linalg.inv(np.linalg.inv(S) @ G), kp


def train_court(data_yaml, epochs=100, start=None):
    """Train the court keypoint model; writes models/court_keypoints.pt.

    data_yaml: a YOLOv8 pose dataset with absolute paths (see README). Mosaic and geometric
    augmentation are off: they break the court geometry the homography depends on.
    start: weights to fine-tune from (e.g. models/court_keypoints.pt); default the yolo11s-pose base.
    The previous models/court_keypoints.pt is kept as court_keypoints.prev.pt.
    """
    import shutil
    from ultralytics import YOLO
    from src.utils import ROOT
    models = ROOT / "models"
    models.mkdir(exist_ok=True)
    base = models / "yolo11s-pose.pt"
    model = YOLO(str(start) if start else str(base) if base.exists() else "yolo11s-pose.pt")
    model.train(data=str(data_yaml), imgsz=576, epochs=epochs, batch=16, device="mps",
                project=str(models / "court_runs"), name="court", exist_ok=True, patience=25,
                mosaic=0.0, degrees=0, perspective=0.0, plots=False)
    out = models / "court_keypoints.pt"
    if out.exists():
        shutil.copy(out, models / "court_keypoints.prev.pt")
    shutil.copy(models / "court_runs" / "court" / "weights" / "best.pt", out)


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="Train the court keypoint model")
    p.add_argument("--train", required=True, help="dataset yaml (YOLOv8 pose export, absolute paths)")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--start", help="weights to fine-tune from, e.g. models/court_keypoints.pt")
    a = p.parse_args()
    train_court(a.train, a.epochs, a.start)
