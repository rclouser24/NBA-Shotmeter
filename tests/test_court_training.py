import numpy as np

from tools.court_training.make_labels import FLIP_IDX, label_line


def test_label_line_marks_visible_landmarks():
    # 10 px per foot, court fills 940x500 px of a 1000x600 frame
    G = np.diag([10.0, 10.0, 1.0])
    vals = label_line(G, 1000, 600).split()
    assert vals[0] == "0" and len(vals) == 1 + 4 + 33 * 3
    kps = np.array(vals[5:], float).reshape(33, 3)
    assert (kps[:, 2] == 2).sum() >= 30          # nearly all landmarks inside the frame
    assert label_line(np.diag([10.0, 10.0, 1.0]) @ np.array([[1, 0, -500], [0, 1, 0], [0, 0, 1.0]]), 100, 100) is None


def test_flip_idx_is_an_involution():
    assert sorted(FLIP_IDX) == list(range(33))
    assert all(FLIP_IDX[FLIP_IDX[i]] == i for i in range(33))
