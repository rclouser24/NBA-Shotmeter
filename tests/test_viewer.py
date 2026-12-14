import pandas as pd

from src.viewer import FIELDS, shots_for_viewer


def test_shots_for_viewer_keeps_synced_shots_in_video_order():
    row = {f: 0 for f in FIELDS}
    df = pd.DataFrame([
        {**row, "GAME_EVENT_ID": 1, "video_ts": 50.0},
        {**row, "GAME_EVENT_ID": 2, "video_ts": None},   # unsynced: dropped
        {**row, "GAME_EVENT_ID": 3, "video_ts": 10.0},
    ])
    assert [s["GAME_EVENT_ID"] for s in shots_for_viewer(df)] == [3, 1]
