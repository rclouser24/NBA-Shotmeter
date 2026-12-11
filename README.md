# NBA Shotmeter

Measures how hard every NBA jump shot is using only TV broadcast footage + public NBA data.
Outputs a per-shot **Contest Meter** (defender distance, contest level, xFG%) and a
**Shot-Making Leaderboard** (points above expected).

## Setup
```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```
ffmpeg must be on your PATH. Put game videos in `data/video/` (gitignored, never commit footage).

## Milestone 1: data + sync
```bash
# 1. Fetch jump shots (cached in data/cache/, rate-limited)
python -m src.fetch_shots --game-id 0022400123

# 2. Check the scoreboard crop boxes, then edit config.yaml until they frame the clock/period
python -m src.sync_clock --game-id 0022400123 --video data/video/game.mp4 --preview-crop

# 3. OCR the clock and map each shot to a video timestamp (add --cut-clips for per-shot clips)
python -m src.sync_clock --game-id 0022400123 --video data/video/game.mp4

# Or both steps:
python run_pipeline.py --game-id 0022400123 --video data/video/game.mp4
```
Output: `data/<game_id>/sync.csv`. Shots OCR can't place are logged with a reason; fix them by
adding `GAME_EVENT_ID: video_seconds` entries to `sync_overrides.yaml`.

## Tests
```bash
pytest -q
```
