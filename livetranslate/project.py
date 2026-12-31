"""Projekte: Ton, Text, Übersetzungen und vorgelesener Ton einer Aufnahme in einem Ordner.

~/LiveTranslate/PROJEKT/2026-12-31_10-00-00/
    original.flac  original.txt  original.srt       was gesagt wurde
    en.txt  en.srt  en.flac                         je Zielsprache; en.flac nur, wenn sie vorgelesen wird

Alles wird laufend geschrieben, der Ton bis zum Ende der Aufnahme als WAV. Nach einem Absturz ist das Bisherige da.
"""
from __future__ import annotations

import os
import re
import time
import wave
from pathlib import Path

import numpy as np

from livetranslate.audio import SR
from livetranslate.export import Line, to_srt, to_text
from livetranslate.paths import projects_dir

PARTS = ("audio", "text", "translations", "speech")
RESERVED = re.compile(r"(?:con|prn|aux|nul|com\d|lpt\d)(?:\..*)?", re.IGNORECASE)      # unter Windows verboten


def folder_name(name: str) -> str:
    safe = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name).strip()[:80]
    if not safe.strip(". "):
        raise ValueError("Bitte einen Namen für das Projekt angeben")
    safe = safe.rstrip(". ")
    return safe + "_" if RESERVED.fullmatch(safe) else safe


def names() -> list[str]:
    try:
        return sorted((p.name for p in projects_dir().iterdir() if p.is_dir()), key=str.lower)
    except OSError:
        return []


def _replace(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".neu")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


class _Sound:
    """Wächst als WAV, das auch nach einem Absturz lesbar ist, und wird am Ende verlustfrei zu FLAC gepackt."""

    def __init__(self, path: Path, rate: int):
        self.path, self.rate, self.length = path, rate, 0
        self._file = wave.open(str(path), "wb")
        self._file.setnchannels(1)
        self._file.setsampwidth(2)
        self._file.setframerate(rate)

    def write(self, audio: np.ndarray) -> None:
        self._file.writeframes((np.clip(audio, -1, 1) * 32767).round().astype("<i2").tobytes())
        self.length += len(audio)

    def write_at(self, seconds: float, audio: np.ndarray) -> None:
        """Bis zum Zeitpunkt mit Stille füllen. Läuft der Satz davor noch, schließt dieser direkt an."""
        gap = int(seconds * self.rate) - self.length
        while gap > 0:
            self.write(np.zeros(min(gap, 60 * self.rate), np.float32))
            gap = int(seconds * self.rate) - self.length
        self.write(audio)

    def close(self) -> None:
        import soundfile
        self._file.close()
        packed = self.path.with_suffix(".flac")
        with soundfile.SoundFile(str(self.path)) as raw, \
                soundfile.SoundFile(str(packed), "w", self.rate, 1, "PCM_16") as out:
            for block in raw.blocks(self.rate * 60, dtype="int16"):
                out.write(block)
        self.path.unlink()


class Recorder:
    """Schreibt mit, was eine Session liefert. Ein Fehler (Platte voll) wird einmal gemeldet und stört sonst nichts."""

    def __init__(self, name: str, save=PARTS, warn=print):
        if bad := [p for p in save if p not in PARTS]:
            raise ValueError(f"Unbekannt: {', '.join(bad)}. Speichern lässt sich: {', '.join(PARTS)}")
        self.save, self.warn = set(save), warn
        base, k = projects_dir() / folder_name(name) / time.strftime("%Y-%m-%d_%H-%M-%S"), 1
        self.folder = base
        while True:
            try:
                self.folder.mkdir(parents=True)
                break
            except FileExistsError:
                k += 1
                self.folder = base.with_name(f"{base.name}_{k}")
            except OSError as e:
                raise ValueError(f"Der Projektordner lässt sich nicht anlegen: {e}") from None
        self.lines: list[Line] = []
        self._sounds: dict[str, _Sound] = {}
        self._broken: set[str] = set()

    def attach(self, session) -> None:
        session.subscribe(self.event)
        if "audio" in self.save:
            session.tap(self.sound)

    def _try(self, part: str, action, *args) -> None:
        if part in self._broken:
            return
        try:
            action(*args)
        except Exception as e:
            if not self._broken:
                self.warn(f"Im Projekt wird nicht alles gespeichert: {e}")
            self._broken.add(part)

    def _open(self, name: str, rate: int) -> _Sound:
        if name not in self._sounds:
            self._sounds[name] = _Sound(self.folder / f"{name}.wav", rate)
        return self._sounds[name]

    def sound(self, block: np.ndarray) -> None:
        self._try("audio", lambda: self._open("original", SR).write(block))

    def _texts(self, name: str, lang: str | None) -> None:
        _replace(self.folder / f"{name}.txt", to_text(self.lines, lang))
        _replace(self.folder / f"{name}.srt", to_srt(self.lines, lang))

    def event(self, e) -> None:
        d = e.data
        if e.kind == "line":
            self.lines.append(Line(d["start"], d["end"], d["text"]))
            if "text" in self.save:
                self._try("text", self._texts, "original", None)
        elif e.kind == "translation":
            self.lines[d["line"]].translations[d["lang"]] = d["text"]
            if "translations" in self.save:
                self._try("translations", self._texts, d["lang"], d["lang"])
        elif e.kind == "audio" and "speech" in self.save:
            start = self.lines[d["line"]].start
            self._try("speech", lambda: self._open(d["lang"], d["rate"]).write_at(start, d["audio"]))
        elif e.kind == "state" and d["state"] == "stopped":
            for name, sound in self._sounds.items():
                self._try(f"{name} schließen", sound.close)
            try:
                self.folder.rmdir()         # nur, wenn nichts darin liegt, etwa ohne Mikrofon
            except OSError:
                pass
