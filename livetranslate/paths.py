"""Wo Modelle und Einstellungen liegen."""
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def model_dir() -> Path:
    """$LIVETRANSLATE_MODELS, sonst models/ im geklonten Repository, sonst der Cache."""
    if env := os.environ.get("LIVETRANSLATE_MODELS"):
        return Path(env)
    if (REPO / "pyproject.toml").exists() and (REPO / "models").is_dir():
        return REPO / "models"
    return Path.home() / ".cache" / "livetranslate" / "models"


def config_dir() -> Path:
    """Glossar und Setliste, die auf der Bedienseite entstehen."""
    if env := os.environ.get("LIVETRANSLATE_CONFIG"):
        return Path(env)
    return Path.home() / ".config" / "livetranslate"


def data_dir() -> Path:
    """Mitschriften, die Bedienseite und Fenster fortlaufend sichern."""
    if env := os.environ.get("LIVETRANSLATE_DATA"):
        return Path(env)
    return Path.home() / ".local" / "share" / "livetranslate" / "mitschriften"


def projects_dir() -> Path:
    """Projekte mit Ton und Text. Sichtbar im Benutzerordner, weil man die Dateien weiterverwenden will."""
    if env := os.environ.get("LIVETRANSLATE_PROJECTS"):
        return Path(env)
    return Path.home() / "LiveTranslate"


def source_url() -> str:
    """Quelltext dieser Fassung (AGPL §13). Wer eine geänderte Fassung anbietet, setzt die Variable."""
    return os.environ.get("LIVETRANSLATE_SOURCE_URL") or "https://github.com/TheTesla/livetranslate"
