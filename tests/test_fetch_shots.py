import pytest

from src.fetch_shots import is_jump_shot, raw_to_df, season_from_game_id


def test_season_from_game_id():
    assert season_from_game_id("0022400123") == ("2024-25", "Regular Season")
    assert season_from_game_id("0042300401") == ("2023-24", "Playoffs")
    assert season_from_game_id("0062500001") == ("2025-26", "IST")  # NBA Cup final


def test_season_from_game_id_rejects_bad_input():
    with pytest.raises(ValueError):
        season_from_game_id("12345")
    with pytest.raises(ValueError):
        season_from_game_id("0012400123")  # preseason not supported


@pytest.mark.parametrize("action,expected", [
    ("Jump Shot", True),
    ("Pullup Jump shot", True),
    ("Step Back Jump shot", True),
    ("Fadeaway Jump Shot", True),
    ("Turnaround Fadeaway shot", True),
    ("Driving Layup Shot", False),
    ("Dunk Shot", False),
    ("Jump Hook Shot", False),
])
def test_is_jump_shot(action, expected):
    assert is_jump_shot(action) is expected


def test_raw_to_df():
    raw = {"resultSets": [{"name": "Shot_Chart_Detail", "headers": ["A", "B"], "rowSet": [[1, 2]]}]}
    df = raw_to_df(raw)
    assert list(df.columns) == ["A", "B"] and len(df) == 1
