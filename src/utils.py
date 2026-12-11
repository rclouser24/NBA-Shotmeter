"""Small shared helpers: config, paths, input validation."""
import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
CACHE_DIR = DATA_DIR / "cache"

GAME_ID_RE = re.compile(r"^\d{10}$")


def load_yaml(path):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_config():
    return load_yaml(ROOT / "config.yaml")


def validate_game_id(game_id):
    """NBA game ids are 10 digits, e.g. 0022400123."""
    if not GAME_ID_RE.match(game_id or ""):
        raise ValueError(f"Invalid game id {game_id!r}: expected 10 digits")
    return game_id


def validate_video_path(path):
    p = Path(path).expanduser().resolve()
    if p.suffix.lower() != ".mp4":
        raise ValueError(f"Video must be an .mp4 file: {p}")
    if not p.is_file():
        raise FileNotFoundError(f"Video not found: {p}")
    return p


def game_dir(game_id):
    d = DATA_DIR / validate_game_id(game_id)
    d.mkdir(parents=True, exist_ok=True)
    return d
