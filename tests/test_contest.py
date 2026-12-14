import pytest

from src.contest import floor_spot, on_court, pick_shooter, team_of


def test_team_of_dark_ref_light():
    # values measured on hand-labelled players in game 0062500001
    assert team_of(0.96, 0.00, 0.73) == "dark"    # Towns, black kit
    assert team_of(0.66, 0.09, 1.00) == "ref"     # referee: striped shirt, black trousers
    assert team_of(0.37, 0.56, 0.78) == "ref"     # referee seen from the front
    assert team_of(0.31, 0.54, 0.51) == "light"   # Spurs #40 in shadow
    assert team_of(0.40, 0.32, 0.30) is None      # unclear: leave out


def test_on_court():
    assert on_court((47, 25)) and on_court((-2, 51))
    assert not on_court((47, 60))


def p(x, foot_y, court_xy, group="light", lift=0.0):
    return {"box": (x, foot_y - 100, x + 40, foot_y), "foot": (x + 20, foot_y), "group": group,
            "lift": lift, "court": court_xy}


def test_pick_shooter_prefers_player_at_logged_spot_with_hands_up():
    locs = {"left": (24, 4), "right": (70, 46)}
    frames = [(0.0, [p(0, 500, (25, 5)), p(100, 500, (24, 4), "dark")]),   # opponent on the spot: ignored
              (0.1, [p(0, 480, (25, 5), lift=0.3), p(300, 500, (40, 20))])]
    i, shooter, basket, d = pick_shooter(frames, "light", locs, 10.0, 6.0)
    assert (i, basket) == (1, "left") and shooter["lift"] == 0.3 and d == pytest.approx(2 ** 0.5)
    assert pick_shooter(frames, "light", {"left": (90, 45)}, 10.0, 6.0) is None  # nobody near


def test_floor_spot_follows_the_player_back_in_court_feet():
    # the camera pans, so pixel positions jump; court positions don't
    frames = [(0.0, [p(900, 500, (24, 4)), p(950, 500, (30, 4))]),
              (0.2, [p(500, 495, (24.5, 5)), p(560, 500, (30, 4))]),
              (0.4, [p(100, 470, (26, 9)), p(170, 500, (30, 4))])]
    assert floor_spot(frames, 2, frames[2][1][0], 0.5) == (24, 4)
    # a defender standing still is followed to his own spot, not the shooter's
    assert floor_spot(frames, 2, frames[2][1][1], 0.5) == (30, 4)
    # nobody within reach in the previous frame: keep the current spot
    assert floor_spot(frames, 2, p(0, 0, (60, 40)), 0.5) == (60, 40)
