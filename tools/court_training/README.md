# Court model training

The Contest Meter needs to know where the court is in each frame. A YOLO pose model
(`models/court_keypoints.pt`) finds 33 court landmarks (`src/court.py`, `COURT_POINTS`),
which give a homography from pixels to court feet. These tools train that model.

## 1. Base model (regular NBA courts)

Data: Roboflow Universe, **basketball-court-detection-2**, version 22 (850 labelled images,
CC BY 4.0): https://universe.roboflow.com/roboflow-jvuqo/basketball-court-detection-2/dataset/22
Download it as **YOLOv8** ("Download zip to computer") and unzip it to `data/court_dataset/`.
Then write its dataset file and train (100 epochs, about an hour on an M-series Mac):

```bash
python -c "from tools.court_training.make_labels import write_yaml; \
  write_yaml('data/court_dataset/court.yaml', 'data/court_dataset', 'train/images', 'valid/images', 'test/images')"
python -m src.court --train data/court_dataset/court.yaml --epochs 100
```

This model works on regular courts but **not on unusual floors** such as the 2025 NBA Cup
final (it fitted 2 of 97 test frames).

## 2. Fine-tuning for a court the model can't read

1. **Anchors.** Pick one clear frame with the camera on each half of the court and mark 4+
   landmarks you can see (court feet: x 0..94 from the left baseline, y 0..50 from the far
   sideline; pixels at full resolution). Check the preview: the magenta lines must sit on the
   painted ones.
   ```bash
   python -m tools.court_training.anchor --video data/video/game.mp4 --t 60 \
       --point 0,17:...,... --point 19,17:...,... --point 19,33:...,... --point 0,33:...,... \
       --anchors tools/court_training/anchors/<game_id>.json --preview anchor_60.jpg
   ```
   The anchors used for game 0062500001 are in `anchors/0062500001.json`.
2. **Register the whole recording** from the anchors (about 1 s of compute per second of video):
   ```bash
   python -m tools.court_training.register --video data/video/game.mp4 \
       --anchors tools/court_training/anchors/<game_id>.json --out data/court_track.npz
   ```
   Replays, close-ups and ads don't register; that's expected (about 40% of frames here).
3. **Make labels**, holding out the last few minutes for validation:
   ```bash
   python -m tools.court_training.make_labels --track data/court_track.npz --video data/video/game.mp4 \
       --out data/court_finetune --holdout-t0 900 --holdout-t1 1120 --base-dataset data/court_dataset
   ```
4. **Fine-tune** from the base model (30 epochs). The previous model is kept as
   `models/court_keypoints.prev.pt`:
   ```bash
   python -m src.court --train data/court_finetune/court.yaml --epochs 30 --start models/court_keypoints.pt
   ```
5. **Evaluate** on the held-out frames:
   ```bash
   python -m tools.court_training.evaluate --track data/court_track.npz --video data/video/game.mp4 \
       --weights models/court_keypoints.pt --t0 900 --t1 1120 --worst worst.jpg
   ```

Results on game 0062500001: 320 training and 84 validation frames. The fine-tuned model fitted
88 of 97 held-out frames with a 0.9 ft median error (base model: 2 of 97). In the worst
cases checked, the registration was wrong, not the model.

## Lessons from building this

- **Don't chain frame-to-frame registration.** Small errors accumulate and the fit drifts off
  the court. Match each frame against a bank of verified frames instead.
- **Check every fit for plausibility** (`src.court.plausible`). A free-throw line must be in
  frame, the lane must be convex and sensibly sized, and the whole court must be in front of
  the camera. Without these checks, collapsed or folded fits scored well on line overlap,
  joined the bank and poisoned later frames.
- **Keep the Mac awake** for long runs (`caffeinate -i ...`). A sleep stalled one run for 17 minutes.
