import pytest

from src.sync_clock import clean_samples, match_shot, parse_clock, parse_period


@pytest.mark.parametrize("text,expected", [
    ("11:45", 705.0), ("0:59", 59.0), ("45.3", 45.3), ("4.0", 4.0),
    ("12:00", 720.0), ("13:00", None), ("1:75", None), ("", None), ("abc", None),
    ("10.44", 644.0), ("7.34", 454.0), ("223", 143.0), ("1044", 644.0),  # OCR-mangled colon
])
def test_parse_clock(text, expected):
    assert parse_clock(text) == expected


@pytest.mark.parametrize("text,expected", [
    ("1st", 1), ("2ND", 2), ("3rd", 3), ("4TH", 4), ("Q3", 3),
    ("OT", 5), ("2OT", 6), ("5th", None), ("", None),
])
def test_parse_period(text, expected):
    assert parse_period(text) == expected


def test_match_shot_exact_takes_first_read():
    # Clock stopped at 600 for a while (e.g. foul after the shot): first read wins.
    samples = [(10.0, 1, 601.0), (11.0, 1, 600.0), (12.0, 1, 600.0), (20.0, 1, 600.0)]
    assert match_shot(samples, 1, 600, 10) == (11.0, "ocr_exact")


def test_match_shot_interpolates_missing_read():
    samples = [(10.0, 1, 605.0), (14.0, 1, 601.0)]
    ts, how = match_shot(samples, 1, 603, 10)
    assert how == "ocr_interp" and ts == pytest.approx(12.0)


def test_match_shot_no_interp_across_big_gap():
    samples = [(10.0, 1, 605.0), (100.0, 1, 601.0)]
    assert match_shot(samples, 1, 603, 10)[0] is None


def test_match_shot_wrong_period():
    assert match_shot([(1.0, 2, 600.0)], 1, 600, 10) == (None, "no clock reads for period")


def test_match_shot_tenths_late_in_period():
    samples = [(50.0, 4, 45.9), (50.5, 4, 45.4), (51.0, 4, 44.9)]
    assert match_shot(samples, 4, 45, 10) == (50.0, "ocr_exact")


def test_clean_samples_drops_upward_jumps():
    samples = [(0, 1, 700.0), (1, 1, 699.0), (2, 1, 799.0), (3, 1, 698.0)]
    assert clean_samples(samples) == [(0, 1, 700.0), (1, 1, 699.0), (3, 1, 698.0)]
