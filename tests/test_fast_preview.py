"""Schnelle Vorschau: zeigt nur Offenes, staut nicht, gefährdet den fertigen Text nicht."""

import queue
import sys
import threading
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from livetranslate.asr.fast_preview import FastPreview  # noqa: E402
from livetranslate.asr.seek_stream import SR, TimedWord  # noqa: E402


def seconds(a, b):
    return np.repeat(np.arange(a, b, dtype=np.float32), SR)


def decode(audio):
    """Ein Wort pro Sekunde, benannt nach der absoluten Sekunde im Audio."""
    return [TimedWord(f"w{int(audio[i])}", i / SR + 0.1, i / SR + 0.8)
            for i in range(0, len(audio), SR)]


class Screen:
    def __init__(self):
        self.shown = queue.Queue()

    def __call__(self, words):
        self.shown.put([w.text for w in words])

    def wait(self):
        """Nächste Anzeige, der Reihe nach."""
        return self.shown.get(timeout=5)


def test_shows_only_what_is_not_committed():
    screen = Screen()
    fast = FastPreview(decode, screen)
    fast.start()
    fast.feed(seconds(0, 3))
    assert screen.wait() == ["w0", "w1", "w2"]
    fast.committed(2 * SR)
    fast.feed(seconds(3, 4))
    assert screen.wait() == ["w2", "w3"]
    fast.stop()


def test_busy_model_skips_ahead_and_drops_words_committed_meanwhile():
    screen, started, go = Screen(), threading.Event(), threading.Event()
    calls = []

    def slow(audio):
        calls.append(len(audio) // SR)
        started.set()
        assert go.wait(5)
        return decode(audio)

    fast = FastPreview(slow, screen)
    fast.start()
    fast.feed(seconds(0, 2))
    assert started.wait(5)
    for k in range(2, 6):
        fast.feed(seconds(k, k + 1))
    fast.committed(1 * SR)
    go.set()
    assert screen.wait() == ["w1"]                      # w0 ist inzwischen fertig
    assert screen.wait() == ["w1", "w2", "w3", "w4", "w5"]
    fast.stop()
    assert calls == [2, 5]                              # ein Lauf für alles Aufgelaufene


def test_failure_is_reported_not_raised():
    def broken(audio):
        raise RuntimeError("kein Speicher")

    fast = FastPreview(broken, Screen())
    fast.start()
    fast.feed(seconds(0, 1))
    fast.join(5)
    assert "kein Speicher" in str(fast.error)
    fast.feed(seconds(1, 2))
    fast.stop()
