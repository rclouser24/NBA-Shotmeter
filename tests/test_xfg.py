import pytest

import pandas as pd

from src.xfg import (contest_factors, contest_level, difficulty, difficulty_label, jumper_baseline, expected_fg, monotone_rates, shot_type_factors,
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


def test_difficulty_is_relative_to_the_spot():
    assert difficulty(1.0, 1.0) == 5.0                  # typical shot from that spot, two or three
    assert difficulty(1.068, 1.031) == pytest.approx(3.3)  # wide-open catch-and-shoot
    assert difficulty(0.886, 1.031) == pytest.approx(6.8)  # very tight catch-and-shoot three
    assert difficulty(1.307, 0.97) < 2 and difficulty(0.6, 0.9) > 9.5   # open floater / hopeless shot
    # the ends are squashed, not clipped: harder shots still score higher near 10
    assert difficulty(0.75, 1.0) < difficulty(0.7, 1.0) < difficulty(0.65, 1.0) <= 10
    assert [difficulty_label(x) for x in (3.1, 5, 6.8, 9)] == ["Easy", "Medium", "Hard", "Very hard"]
    # the shooter's own zone: 45% where the league makes 36% makes the same shot easier for that shooter
    assert difficulty(1.0, 1.0, 0.45 / 0.36) < 5 < difficulty(1.0, 1.0, 0.30 / 0.36)
    # a three (league 35% there vs 39% on all jumpers) scores harder than a typical jumper
    assert difficulty(1.0, 1.0, 1.0, 0.35 / 0.39) > 5
    assert difficulty(1.0, 1.0, 1.0, 0.35 / 0.39, spot_weight=0) == 5.0
    # a tight contest counts double with contest_penalty_weight=2; a wide-open bonus does not
    assert difficulty(0.939, 1.0, contest_penalty_weight=2) == pytest.approx(7.4, abs=0.05)
    assert difficulty(1.068, 1.0, contest_penalty_weight=2) == difficulty(1.068, 1.0)


def test_jumper_baseline_leaves_out_the_restricted_area():
    league = {"Restricted Area|Center(C)|Less Than 8 ft.": [700, 1000],
              "Mid-Range|Center(C)|16-24 ft.": [40, 100], "Above the Break 3|Center(C)|24+ ft.": [35, 100]}
    assert jumper_baseline(league) == pytest.approx(0.375)
