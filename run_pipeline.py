"""Run the pipeline end to end for one game. Steps are added as milestones land.

Usage: python run_pipeline.py --game-id 0022400123 --video data/video/game.mp4
"""
import argparse
import logging

from src.fetch_shots import fetch_jump_shots
from src.sync_clock import sync_game
from src.utils import validate_game_id, validate_video_path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--game-id", required=True)
    p.add_argument("--video", required=True)
    p.add_argument("--broadcast", default="default")
    p.add_argument("--cut-clips", action="store_true")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    game_id = validate_game_id(args.game_id)
    video = validate_video_path(args.video)
    fetch_jump_shots(game_id)
    sync_game(game_id, video, args.broadcast, args.cut_clips)


if __name__ == "__main__":
    main()
