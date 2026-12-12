I need you to set up and test Milestone 1 of my project NBA Shotmeter on this computer. Walk me through anything that needs me (like recording video), and run the commands yourself where you can.

## Project context
- Repo: git@github.com:rclouser24/NBA-Shotmeter.git
- Goal: measure how hard every NBA jump shot is using only TV broadcast footage plus public NBA play-by-play data (via the `nba_api` Python package).
- Milestone 1 (the only part built so far) = "data + sync":
  - `src/fetch_shots.py`: fetches every jump shot for one game from stats.nba.com via `nba_api` `shotchartdetail`. Caches responses in `data/cache/`, waits at least 1s between calls, retries with backoff. Writes `data/<game_id>/shots.csv`.
  - `src/sync_clock.py`: uses EasyOCR to read the game clock and quarter off the scoreboard in the broadcast video (crop boxes set in `config.yaml`). Maps each shot's logged (period, clock) to a video timestamp, plus a window from 3s before to 1s after. Writes `data/<game_id>/sync.csv`. OCR results are cached in `data/<game_id>/clock_samples.csv` (rerun with `--reocr` to redo). Shots it can't place get a `skip_reason`, and I can fix them by hand in `sync_overrides.yaml`.
  - `run_pipeline.py`: runs both steps.
- Acceptance criteria: for one game, at least 90% of jump shots get a video timestamp (from OCR or overrides).
- Rules: never commit video, cache or output files (`data/` and `output/` are gitignored). Ask me before adding any dependency not in `requirements.txt`. Keep the code simple.

## Steps

1. Check prerequisites and install whatever is missing:
   - Python 3.11 or newer (`python3 --version`)
   - ffmpeg (`ffmpeg -version`). Mac: `brew install ffmpeg`. Windows: `winget install ffmpeg`.
   - git

2. Clone and install:
   ```bash
   git clone git@github.com:rclouser24/NBA-Shotmeter.git
   cd NBA-Shotmeter
   python3 -m venv .venv
   source .venv/bin/activate        # Windows: .venv\Scripts\activate
   pip install -r requirements.txt  # slow: EasyOCR pulls in PyTorch
   pytest -q                        # should report 35 passed
   ```

3. Create the video folder (it's gitignored, so it doesn't come with the clone):
   ```bash
   mkdir -p data/video
   ```

4. Get a game recording (I have to do this part. Tell me what to do and wait for me):
   - Screen-record a game replay from NBA League Pass (or a TV broadcast) with OBS or Cmd+Shift+5 on Mac. Use 1080p, full screen, with the scoreboard visible.
   - For a quick first test, one quarter is enough.
   - Save it as `data/video/game.mp4`.
   - Game ID: open the game on NBA.com. The URL ends in a 10-digit number (e.g. `nba.com/game/lal-vs-gsw-0022400123`) and that number is the game ID.

5. Fetch the shots and confirm the NBA API works:
   ```bash
   python -m src.fetch_shots --game-id <GAME_ID>
   ```
   Check that `data/<GAME_ID>/shots.csv` exists and has rows. If stats.nba.com times out or blocks the request, retry once. Then tell me the error. Don't hammer the API.
   NBA Cup final game IDs (third digit `6`, e.g. `0062500001`) use season type `"IST"`, which hasn't been tested. If you get "No shots returned", verify the game ID on the game's NBA.com page. Then try other `season_type_all_star` values in `src/fetch_shots.py` (e.g. `"Regular Season"`) and tell me which one works.

6. Set the scoreboard crop boxes:
   ```bash
   python -m src.sync_clock --game-id <GAME_ID> --video data/video/game.mp4 --preview-crop
   ```
   Open `data/<GAME_ID>/crop_preview.png` (taken about 1 minute into the video). The green box should tightly frame the game clock and the red box should frame the quarter (e.g. "2ND"). Edit `clock_crop` and `period_crop` in `config.yaml` (`[x, y, width, height]` in pixels) and repeat until both are right. Look at the image yourself to find the right pixel coordinates.

7. Run the sync:
   ```bash
   python run_pipeline.py --game-id <GAME_ID> --video data/video/game.mp4
   ```
   OCR over a full game can be slow without a GPU.

8. Verify:
   - Report the "Synced X/Y jump shots (Z%)" line. The target is at least 90%. If I only recorded part of the game, judge the rate against the shots in that part.
   - Look at `data/<GAME_ID>/clock_samples.csv`. If many rows have empty `clock_s` or `period`, the crops or OCR settings (`upscale`, `min_confidence` in `config.yaml`) need tuning. Fix them and rerun with `--reocr`.
   - Spot-check 5 shots: extract the frame at each `video_ts` from `sync.csv` with ffmpeg (argument list, not a shell string) and confirm a shot is happening there.
   - Optionally add `--cut-clips` to write per-shot clips to `data/<GAME_ID>/clips/`.
   - For shots that still won't sync, help me add `GAME_EVENT_ID: seconds` entries to `sync_overrides.yaml`.

9. Give me a short summary: sync rate, spot-check results, any bugs you found and fixed (show the diff), and anything blocking. Don't commit or push without asking me.
