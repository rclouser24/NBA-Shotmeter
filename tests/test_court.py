import numpy as np
import pytest

from src import court
from src.court import COURT_POINTS, homography, shot_location, to_court


def test_court_points_are_mirror_symmetric():
    assert len(COURT_POINTS) == 33
    assert COURT_POINTS[0] == (0, 0) and COURT_POINTS[27] == (94, 0)
    assert COURT_POINTS[6] == pytest.approx((5.25, 25)) and COURT_POINTS[26] == pytest.approx((88.75, 25))


def test_shot_location_both_baskets():
    # +LOC_X = shooter's right. Right basket: shooter faces +x, right hand is the near side (+y).
    assert shot_location(233, 96, "right") == pytest.approx((79.15, 48.3))   # Barnes, near corner
    assert shot_location(213, 189, "left") == pytest.approx((24.15, 3.7))    # Anunoby, far wing
    assert shot_location(0, 0, "left") == pytest.approx((5.25, 25))


def test_homography_roundtrip():
    # Fake camera: court ft -> pixels by a known projective map, then recover it.
    import cv2
    M = np.array([[20, 4, 300], [0, 9, 200], [0, 0.002, 1]], np.float64)
    kp = np.zeros((33, 3), np.float32)
    for i, (x, y) in COURT_POINTS.items():
        px = cv2.perspectiveTransform(np.array([[[x, y]]], np.float64), M)[0, 0]
        kp[i] = (px[0], px[1], 0.9 if i >= 15 else 0.1)   # only the right half "visible"
    H = homography(kp)
    pix = cv2.perspectiveTransform(np.array([[[75, 25]]], np.float64), M)[0, 0]
    assert to_court(H, [tuple(pix)])[0] == pytest.approx((75, 25), abs=0.05)


def _render_mask(G, shape=(800, 1400)):
    import cv2
    m = np.zeros(shape, np.uint8)
    p = cv2.perspectiveTransform(court.court_lines(0.1).reshape(-1, 1, 2), G).reshape(-1, 2).astype(int)
    ok = (p[:, 0] >= 0) & (p[:, 0] < shape[1]) & (p[:, 1] >= 0) & (p[:, 1] < shape[0])
    m[p[ok, 1], p[ok, 0]] = 1
    return m


def _view():
    import cv2
    # a left-half broadcast-like view: court ft -> pixels
    src = np.float32([(0, 0), (40, 0), (40, 50), (0, 50)])
    dst = np.float32([(300, 150), (1300, 170), (1380, 760), (20, 700)])
    return cv2.getPerspectiveTransform(src, dst)


def test_court_lines_are_left_right_symmetric():
    pts = court.court_lines()
    mirrored = np.c_[94 - pts[:, 0], pts[:, 1]]
    # every mirrored point lies within half a foot of some original point
    d = np.hypot(*(mirrored[:, None, :] - pts[None, ::7, :]).transpose(2, 0, 1)).min(1)
    assert np.percentile(d, 95) < 2.0


def test_refine_recovers_a_shifted_fit():
    import cv2
    G = _view()
    mask = _render_mask(G)
    shifted = np.array([[1, 0, 9], [0, 1, -6], [0, 0, 1.0]]) @ G  # ~0.4 ft off
    R = court.refine(mask, shifted)
    # where the refined fit puts court points, read back through the true fit: error in feet
    pts = np.float32([(10, 10), (19, 25), (30, 40), (5, 45)]).reshape(-1, 1, 2)
    back = cv2.perspectiveTransform(cv2.perspectiveTransform(pts, R), np.linalg.inv(G))
    assert np.hypot(*(back - pts).reshape(-1, 2).T).max() < 0.5
    q, n = court.fit_quality(mask, R)
    assert q > 0.6 and n > 200


def test_plausible_needs_a_lane_in_frame():
    import cv2
    G = _view()
    assert court.plausible(G, (800, 1400))
    # a midcourt view: x = 35..60 ft fills the frame, both free-throw lines are outside it
    mid = cv2.getPerspectiveTransform(np.float32([(35, 0), (60, 0), (60, 50), (35, 50)]),
                                      np.float32([(0, 0), (1400, 0), (1400, 800), (0, 800)]))
    assert not court.plausible(mid, (800, 1400))
    # a fit that squashes the court flat onto one line is rejected
    flat = np.array([[1, 0, 0], [0, 0.01, 0], [0, 0, 1.0]]) @ G
    assert not court.plausible(flat, (800, 1400))
    # a fit that puts part of the court behind the camera is rejected
    folded = G @ np.array([[1, 0, 0], [0, 1, 0], [-0.03, 0, 1.0]])
    assert not court.plausible(folded, (800, 1400))
