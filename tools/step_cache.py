"""Speichert Whisper-Dekodierschritte, damit die Chunk-Logik ohne STT-Lauf testbar ist.

Schlüssel = Audioinhalt (inkl. Rand) + Pegel + Optionen. Ändert sich nur die Logik,
kommen unveränderte Fenster aus der Datei; das Modell wird erst bei Bedarf geladen.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from livetranslate.asr.seek_stream import TimedWord  # noqa: E402


class CachedStep:
    def __init__(self, make_step, path: Path, tag: str):
        self._make, self._step = make_step, None
        self.path, self.tag = path, tag
        self.peak = -10.0
        self.hits = self.misses = 0
        self._data = {}
        if path.exists():
            for line in path.read_text().splitlines():
                key, *value = json.loads(line)
                self._data[key] = value

    def _model_step(self):
        if self._step is None:
            self._step = self._make()
        self._step.peak = self.peak
        return self._step

    def observe(self, pre, audio, post):
        key = "peak" + self._key(pre, audio, post)
        if key not in self._data:
            self._model_step().observe(pre, audio, post)
            self._save(key, [self._step.peak])
        self.peak = self._data[key][0]

    def _save(self, key, value):
        self._data[key] = value
        with self.path.open("a") as fh:
            fh.write(json.dumps([key, *value], ensure_ascii=False) + "\n")

    def _key(self, pre, audio, post):
        h = hashlib.sha1(f"{self.tag}|{self.peak:.6f}|{len(pre)}|{len(post)}".encode())
        for part in (pre, audio, post):
            h.update(np.ascontiguousarray(part, np.float32).tobytes())
        return h.hexdigest()

    def __call__(self, pre, audio, post):
        key = self._key(pre, audio, post)
        if key in self._data:
            self.hits += 1
            words, advance = self._data[key][:2]
            return [TimedWord(*w) for w in words], advance
        self.misses += 1
        words, advance = self._model_step()(pre, audio, post)
        self._save(key, [[[w.text, w.start, w.end, w.prob] for w in words], advance])
        return words, advance
