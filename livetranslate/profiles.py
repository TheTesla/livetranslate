"""Gespeicherte Einstellungen unter einem Namen, für Bedienseite und Kommandozeile."""
from __future__ import annotations

import json
import os

from livetranslate.paths import config_dir


def load() -> dict[str, dict]:
    path = config_dir() / "profiles.json"
    try:
        profiles = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(profiles, dict) or not all(isinstance(p, dict) for p in profiles.values()):
            raise ValueError("falscher Aufbau")
        return profiles
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as e:
        raise ValueError(f"Profile in {path} sind nicht lesbar: {e}") from None


def _store(profiles: dict) -> None:
    path = config_dir() / "profiles.json"
    tmp = path.with_name(path.name + ".neu")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_text(json.dumps(profiles, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, path)
    except OSError as e:
        raise ValueError(f"Das Profil lässt sich nicht speichern: {e}") from None


def put(name: str, settings: dict) -> None:
    name = name.strip()
    if not name:
        raise ValueError("Bitte einen Namen für das Profil angeben")
    _store(dict(sorted({**load(), name: settings}.items(), key=lambda x: x[0].lower())))


def delete(name: str) -> None:
    _store({k: v for k, v in load().items() if k != name})
