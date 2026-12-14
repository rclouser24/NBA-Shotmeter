# NBA Shotmeter

**Rates how hard every NBA jump shot was, from 1 to 10, using a game recording plus public NBA data.**

![Court-vision overlay: court fit, shooter, closest defender and live defender distance](docs/overlay.gif)
<!-- TODO: add docs/overlay.gif. It is gitignored like all images; add it with `git add -f`. -->

For each jump shot in a game, NBA Shotmeter:

1. pulls the shot from stats.nba.com (shooter, spot, shot type, make or miss),
2. finds the moment in your video by reading the scoreboard clock,
3. maps the court in that frame and finds the shooter and the closest defender, in feet,
4. scores the contest, the expected FG% (xFG%) and a **difficulty from 1 to 10**,
5. writes a local HTML viewer that plays your video with a court-vision overlay: the fitted
   court lines, the shooter, the closest defender and the live defender distance.

> **You supply the video.** This repo ships no game footage, frames or screenshots, and never
> will. Use a recording you have the right to use, for your own analysis.

## How difficulty works

```
Difficulty = 5 − 20 × ln(Contest′ × Shot type × Player^0.5 × Spot^0.5)
```

5 is a typical jump shot. Each factor is a make-chance multiplier (1.0 = no effect), so roughly
every 5% drop in make chance adds 1 point.

| Factor | What it measures |
|---|---|
| **Contest′** | League FG% with the closest defender at this distance ÷ league FG% at any distance, for the same shot distance and 2PT/3PT (from NBA closest-defender splits). When it lowers the make chance it is raised to the power `contest_penalty_weight` (default 2) so tight contests count more than the raw splits suggest. Open shots keep the plain factor. |
| **Shot type** | How the action (pull-up, step-back, catch-and-shoot…) changes the make chance for the same player from the same spot: makes ÷ expected makes, shrunk toward 1. |
| **Player** | The shooter's season FG% from that zone (shrunk toward the league) ÷ the league's. A great shooter makes a shot look easier. |
| **Spot** | League FG% from that zone ÷ league FG% on all shots outside the restricted area, so long, low-percentage spots (threes) rate harder. |

The raw score is squashed smoothly into 1–10 (a `tanh`, not a clip), so the hardest shots stay
distinguishable. Labels: Easy < 3.5 ≤ Medium < 6 ≤ Hard < 8 ≤ Very hard. Weights live under
`xfg:` in `config.yaml`. The code is `difficulty()` in [`src/xfg.py`](src/xfg.py).

xFG% uses the same factors: `player zone FG% × contest × shot type`.

## Setup

Requirements: Python 3.11+, [ffmpeg](https://ffmpeg.org/) on your PATH, and preferably a GPU
(Apple Silicon `mps` by default; set `contest.device` in `config.yaml` to `cuda` or `cpu`).

```bash
git clone https://github.com/rclouser24/NBA-Shotmeter.git
cd NBA-Shotmeter
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt   # slow: EasyOCR and Ultralytics pull in PyTorch
pytest -q
mkdir -p data/video
```

### Models and dataset (not in the repo)

Model weights and the training dataset are gitignored. You need:

- **`yolo11m-pose.pt` and `yolo11m.pt`** (people and ball): Ultralytics release weights,
  downloaded automatically on first run.
- **`models/court_keypoints.pt`** (court landmarks): train it yourself. Download the Roboflow
  dataset [basketball-court-detection-2 v22](https://universe.roboflow.com/roboflow-jvuqo/basketball-court-detection-2/dataset/22)
  in **YOLOv8** format, unzip it to `data/court_dataset/`, then:

  ```bash
  python -c "from tools.court_training.make_labels import write_yaml; \
    write_yaml('data/court_dataset/court.yaml', 'data/court_dataset', 'train/images', 'valid/images', 'test/images')"
  python -m src.court --train data/court_dataset/court.yaml --epochs 100   # ~1 h on an M-series Mac
  ```

## Run it on a game

Put your recording at `data/video/game.mp4` (full screen, scoreboard visible, 1080p or better).
The game ID is the 10-digit number at the end of the game's NBA.com URL.

```bash
GAME=0022400123
VIDEO=data/video/game.mp4

# 1. Frame the scoreboard: edit clock_crop / period_crop in config.yaml until the boxes in
#    data/$GAME/crop_preview.png sit on the game clock and the period
python -m src.fetch_shots --game-id $GAME
python -m src.sync_clock --game-id $GAME --video $VIDEO --preview-crop

# 2. Fetch shots and sync each one to a video timestamp (OCR of the game clock)
python run_pipeline.py --game-id $GAME --video $VIDEO

# 3. Contest Meter: court mapping, shooter, closest defender, xFG%, difficulty
python -m src.contest --game-id $GAME --video $VIDEO

# 4. Viewer with the court-vision overlay; open data/$GAME/viewer.html in a browser
python -m src.viewer --game-id $GAME --video $VIDEO
```

Outputs go to `data/<game_id>/`: `shots.csv`, `sync.csv`, `contest.csv`, `overlay.json`,
annotated release frames in `contest/`, and `viewer.html`.

- Shots the OCR can't place are logged with a reason. Fix them by hand in `sync_overrides.yaml`
  (`GAME_EVENT_ID: video_seconds`).
- Team colours: set `games: <game_id>: light_jersey_team` in `config.yaml`.
- `python -m src.contest --game-id $GAME --xfg-only` recomputes xFG% and difficulty from
  `contest.csv` without the video, for when you tune weights.

## Fine-tuning the court model

The base court model reads regular NBA floors but can fail on unusual ones. On the 2025 NBA Cup
final it fitted 2 of 97 test frames. You can fine-tune it on your own recording: mark a few
landmarks by hand, register the whole video, generate labels and retrain. After fine-tuning it
fitted 88 of 97 held-out frames with a 0.9 ft median error. See
**[tools/court_training/README.md](tools/court_training/README.md)**.

The generated frames and labels (`data/court_finetune/`) come from game footage. They are
gitignored and must not be published.

## Known limitations

- **Jump shots only.** Layups, dunks and other restricted-area shots are out of scope.
- **Tested on few games.** Calibrated and checked mainly on one recording. Expect to tune the
  scoreboard crops and possibly the court model per broadcast.
- **Broadcast camera only.** Replays, close-ups and ads can't be mapped to the court (about 40% of
  frames in the test game). A shot whose release isn't on the main camera is skipped.
- **Teams by jersey colour.** Light vs dark jerseys plus a per-game config entry. Similar
  colours or alternate uniforms can confuse it.
- **Closest defender is 2D.** Distance is measured on the floor, in feet. A contest's height,
  hand position and closing speed are not modelled.
- **Shot-type factors** are built from the season shots of the players in the video, because
  stats.nba.com refuses league-wide shot charts.
- **stats.nba.com** is unofficial, rate-limited and sometimes blocks requests. Responses are cached
  in `data/cache/` and calls are spaced at least 1 s apart. Please keep it that way.
- **Court training** uses Apple `mps` (hard-coded in `src/court.py`). Change it for CUDA or CPU.

## Tests

```bash
pytest -q
```

## Credits and licenses

- Code: [MIT](LICENSE).
- Court landmarks dataset: **basketball-court-detection-2**, version 22, by Roboflow Universe
  user roboflow-jvuqo, licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/):
  <https://universe.roboflow.com/roboflow-jvuqo/basketball-court-detection-2/dataset/22>.
  The dataset is not redistributed here.
- Detection and pose models: **[Ultralytics YOLO11](https://github.com/ultralytics/ultralytics)**,
  licensed **AGPL-3.0**. Ultralytics is a dependency, not bundled. If you distribute or serve
  software built on it, AGPL-3.0 terms apply unless you hold an Ultralytics Enterprise license.
  MIT covers only the code in this repository.
- NBA data comes from stats.nba.com via [`nba_api`](https://github.com/swar/nba_api). This project
  is not affiliated with or endorsed by the NBA. NBA names and footage belong to their owners.
