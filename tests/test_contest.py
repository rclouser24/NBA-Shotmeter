import pytest

from src.contest import ball_release, closest_defender, floor_spot, follow, on_court, overlay_frames, pick_shooter, team_of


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


def test_closest_defender_keeps_the_smaller_of_release_and_earlier():
    shooter_then, shooter_now = p(0, 0, (20, 20)), p(0, 0, (20, 21))
    jumper_then, jumper_now = p(0, 0, (22, 20)), p(0, 0, (26, 20))  # in the air at release: reads far
    frames = [(0.0, [shooter_then, jumper_then]), (0.5, [shooter_now, jumper_now])]
    ft, d = closest_defender(frames, 1, shooter_now, [jumper_now], 0.5)
    assert d is jumper_now and ft == 2.0


def test_closest_defender_track_does_not_latch_onto_the_shooter():
    shooter_then, shooter_now = p(0, 0, (20, 20)), p(0, 0, (20, 20))
    defender_then, defender_now = p(0, 0, (30, 20)), p(0, 0, (25, 20))  # closing out
    frames = [(0.0, [shooter_then, defender_then]), (0.5, [shooter_now, defender_now])]
    # nearest earlier player to the defender's spot is the shooter (5 ft) - must not be used
    ft, _ = closest_defender(frames, 1, shooter_now, [defender_now], 0.5)
    assert ft == 5.0


def test_follow_tracks_the_player_both_ways():
    a0, a1, a2 = p(0, 0, (20, 20)), p(0, 0, (21, 20)), p(0, 0, (22, 21))
    b0, b1, b2 = p(0, 0, (40, 30)), p(0, 0, (39, 30)), p(0, 0, (38, 30))
    frames = [(0.0, [a0, b0]), (0.1, [b1, a1]), (0.2, [a2, b2])]
    track = follow(frames, 1, a1)
    assert track[0] is a0 and track[1] is a1 and track[2] is a2


def test_overlay_frames_show_the_defender_closing_in():
    import numpy as np
    shooter = [p(0, 0, (20, 20)) for _ in range(3)]
    defender = [p(0, 0, (20, 20 + d)) for d in (9, 6, 3)]  # closing out
    frames = [(0.1 * k, [shooter[k], defender[k]]) for k in range(3)]
    for k in range(3):
        shooter[k]["group"], defender[k]["group"] = "light", "dark"
        shooter[k]["box"] = defender[k]["box"] = (0, 0, 10, 20)
    H = np.eye(3)
    out = overlay_frames(frames, [H] * 3, [None] * 3, 2, shooter[2], "dark", 0.5, 0.05)
    assert [f["ft"] for f in out] == [9.0, 6.0, 3.0]
    # the live value at the release is the measured contest
    assert out[2]["ft"] == closest_defender(frames, 2, shooter[2], [defender[2]], 0.05)[0]
    assert out[2]["release"] and not out[0]["release"] and len(out[0]["G"]) == 9


BOX = (100, 100, 200, 400)  # shooter box: 100 wide, 300 tall


def test_release_is_the_last_frame_with_the_ball_in_hand():
    boxes = {k: BOX for k in range(10)}
    balls = {2: [(150, 300)], 3: [(140, 190)],   # dribbles, even from a crouch: not "in hand"
             4: [(150, 120)], 5: [(160, 90)],   # gathered and up above the head
             7: [(400, 900)]}                    # someone else's ball far away
    assert ball_release(boxes, balls, 8) == (5, "ball")


def test_release_after_a_catch_uses_the_ball_in_the_air():
    boxes = {k: BOX for k in range(12)}
    balls = {2: [(150, 200)],    # the catch, ball at the chest
             9: [(180, -100)]}   # in flight above the head; frames 3-8 lost in blur
    assert ball_release(boxes, balls, 10) == (8, "ball")


def test_release_falls_back_to_the_ball_in_the_air():
    boxes = {k: BOX for k in range(10)}
    balls = {6: [(170, -150)]}  # first seen high above the shooter's head
    assert ball_release(boxes, balls, 8) == (5, "ball")


def test_release_keeps_the_pose_pick_without_the_ball():
    assert ball_release({k: BOX for k in range(10)}, {}, 7) == (7, "pose")


def test_follow_does_not_jump_onto_the_defender():
    shooter0, shooter1 = p(0, 0, (20, 20), "light"), p(0, 0, (21.5, 20), "light")
    defender1 = p(0, 0, (20.5, 20), "dark")   # nearer than the shooter's next position
    frames = [(0.0, [shooter0]), (0.1, [defender1, shooter1])]
    assert follow(frames, 0, shooter0)[1] is shooter1
