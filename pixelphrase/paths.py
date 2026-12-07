"""Where PixelPhrase keeps its files (the search index and settings)."""
import os
import sys
from pathlib import Path


def app_home() -> Path:
    """Folder for the index database and downloaded model. Set PIXELPHRASE_HOME to move it."""
    env = os.environ.get("PIXELPHRASE_HOME")
    if env:
        p = Path(env)
    elif sys.platform.startswith("win"):
        p = Path(os.environ.get("APPDATA", str(Path.home()))) / "PixelPhrase"
    elif sys.platform == "darwin":
        p = Path.home() / "Library" / "Application Support" / "PixelPhrase"
    else:
        p = Path(os.environ.get("XDG_DATA_HOME", str(Path.home() / ".local" / "share"))) / "PixelPhrase"
    p.mkdir(parents=True, exist_ok=True)
    return p


def db_path() -> Path:
    return app_home() / "library.db"


def model_dir() -> Path:
    d = app_home() / "model"
    d.mkdir(parents=True, exist_ok=True)
    return d


def resource(name: str) -> Path:
    """Path to a bundled data file. Works from source and from a PyInstaller build."""
    base = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent.parent))
    return base / "pixelphrase" / "data" / name
