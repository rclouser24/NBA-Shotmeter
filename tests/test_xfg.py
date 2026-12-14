import pytest

import pandas as pd

from src.xfg import (contest_factors, contest_level, difficulty, difficulty_label, expected_fg, monotone_rates, shot_type_factors,
                     shrink, split_key, zone_pct)


@pytest.mark.parametrize("ft,label", [(0.5, "Very tight"), (2.0, "Tight"), (5.9, "Open"), (6.0, "Wide open"), (30, "Wide open")])
def test_contest_level(ft, label):
    assert contest_level(ft) == label


def test_shrink_pulls_small_samples_to_league():
    assert shrink(3, 4, 0.40, 25) == pytest.approx((3 + 10) / 29)   # 3/4 is not 75%
    assert shrink(0, 0, 0.40, 25) == pytest.approx(0.40)             # no data -> league
    assert shrink(450, 1000, 0.40, 25) == pytest.approx(460 / 1025)  # big sample -> mostly player


def test_monotone_rates_pools_backwards_buckets():
    # Real 2025-26 3PT splits, tightest first: 38.7%, 31.3%, 34.4%, 38.4% -> never decreasing
    rates = monotone_rates([391, 3130, 3440, 9600], [1010, 10000, 10000, 25000])
    assert all(a <= b + 1e-12 for a, b in zip(rates, rates[1:]))
    assert monotone_rates([1, 2, 3], [10, 10, 10]) == [0.1, 0.2, 0.3]  # already monotone: unchanged


def test_contest_factors_average_to_one_and_order():
    splits = {}
    for i, label in enumerate(["Very tight", "Tight", "Open", "Wide open"]):
        for dist, pts in (("<10", "2"), ("10+", "2"), ("10+", "3")):
            splits[f"{label}|{dist}|{pts}"] = [30 + 5 * i, 100]
    f = contest_factors(splits)
    assert f["Very tight|10+|3"] < f["Open|10+|3"] < f["Wide open|10+|3"]


def test_split_key():
    assert split_key(1.0, 26, "3PT Field Goal") == "Very tight|10+|3"
    assert split_key(5.0, 8, "2PT Field Goal") == "Open|<10|2"
    assert split_key(9.0, 15, "2PT Field Goal") == "Wide open|10+|2"


def test_zone_pct_and_expected_fg():
    zone = "Above the Break 3|Center(C)|24+ ft."
    zfg, m, a, lg = zone_pct({zone: [40, 100]}, {zone: [357, 1000]}, zone, 25)
    assert (m, a, lg) == (40, 100, 0.357)
    assert zfg == pytest.approx((40 + 25 * 0.357) / 125)
    assert expected_fg(0.5, 0.8) == pytest.approx(0.4)
    assert expected_fg(0.9, 2.0) == 0.99


def test_expected_fg_applies_shot_type_factor():
    assert expected_fg(0.5, 0.9, 0.8) == pytest.approx(0.36)


def test_shot_type_factor_compares_with_same_zone_and_shrinks_to_one():
    zone = {"SHOT_ZONE_BASIC": "Mid-Range", "SHOT_ZONE_AREA": "Center(C)", "SHOT_ZONE_RANGE": "16-24 ft."}
    rows = [dict(zone, ACTION_TYPE="Pullup Jump shot", SHOT_MADE_FLAG=int(i < 30)) for i in range(100)]
    rows += [dict(zone, ACTION_TYPE="Jump Shot", SHOT_MADE_FLAG=int(i < 50)) for i in range(100)]
    profile = {"Mid-Range|Center(C)|16-24 ft.": [80, 200]}  # player shoots 40% there
    f = shot_type_factors([(pd.DataFrame(rows), profile, {})], prior_makes=0)
    assert f["Pullup Jump shot"] == pytest.approx(30 / 40)
    assert f["Jump Shot"] == pytest.approx(50 / 40)
    shrunk = shot_type_factors([(pd.DataFrame(rows), profile, {})], prior_makes=40)
    assert f["Pullup Jump shot"] < shrunk["Pullup Jump shot"] < 1 < shrunk["Jump Shot"] < f["Jump Shot"]


def test_difficulty_scale_and_labels():
    assert difficulty(0.70) == 1.0 and difficulty(0.95) == 1.0
    assert difficulty(0.25) == 10.0 and difficulty(0.10) == 10.0
    assert difficulty(0.385) == 7.3  # wide-open catch-and-shoot three
    assert [difficulty_label(x) for x in (2, 7.3, 8, 9.2)] == ["Easy", "Medium", "Hard", "Very hard"]
