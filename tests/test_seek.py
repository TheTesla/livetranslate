"""Tests für seek_stream.SeekStreamer (Fensterlogik, ohne Modell)."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from livetranslate.asr.seek_stream import HOP, MARGIN, SR, SeekStreamer, TimedWord  # noqa: E402

CTX = 24.0


class FakeStep:
    """Kodiert die absolute Position ins Audio und 'erkennt' ein Wort pro Sekunde.

    Wie Whisper offline: nur vollständig sichtbare Wörter, vorgerückt wird bis
    zum Ende des letzten.
    """

    def __init__(self, tail_s=2.0):
        self.tail_s, self.calls = tail_s, []

    def __call__(self, pre, audio, post):
        first = int(audio[0])
        assert first % HOP == 0, "Fensteranfang nicht im 10-ms-Raster"
        if len(pre):
            assert int(pre[-1]) == first - 1, "Lücke/Überlappung vor dem Fenster"
        if len(post):
            assert int(post[0]) == int(audio[-1]) + 1
        self.calls.append((first, len(audio)))
        t0, t1 = first / SR, (first + len(audio)) / SR
        words = [TimedWord(f"w{k}", k + 0.1 - t0, k + 0.8 - t0)
                 for k in range(200) if k + 0.1 >= t0 - 1e-6 and k + 0.8 <= t1 - self.tail_s]
        return words, words[-1].end if words else t1 - t0


def stream(seconds):
    return np.arange(int(seconds * SR), dtype=np.float64).astype(np.float32)


@pytest.mark.parametrize("update", [1.0, 2.5, 3.0, 7.0, 30.0])
def test_every_word_exactly_once(update):
    audio, step = stream(100), FakeStep()
    st = SeekStreamer(step, CTX)
    prefix = []
    for i in range(0, len(audio), int(update * SR)):
        st.add_chunk(audio[i:i + int(update * SR)])
        assert st.words[:len(prefix)] == prefix, "fertiger Text wurde geändert"
        prefix = list(st.words)
    step.tail_s = 0.0
    st.flush()
    assert [w.text for w in st.words] == [f"w{k}" for k in range(100)]
    assert max(n for _, n in step.calls) <= CTX * SR


def test_commits_do_not_depend_on_chunking_or_preview():
    def commits(update, preview):
        audio, st = stream(100), SeekStreamer(FakeStep(), CTX)
        for i in range(0, len(audio), int(update * SR)):
            st.add_chunk(audio[i:i + int(update * SR)], preview=preview)
        st.flush()
        return st.words
    assert commits(3.0, True) == commits(3.0, False) == commits(1.0, True) == commits(11.0, False)


def test_preview_continues_committed_text():
    audio, st = stream(60), SeekStreamer(FakeStep(), CTX)
    for i in range(0, len(audio), 3 * SR):
        st.add_chunk(audio[i:i + 3 * SR])
        got = [w.text for w in st.words + st.preview]
        assert got == [f"w{k}" for k in range(len(got))]


def test_silence_advances_whole_window():
    st = SeekStreamer(lambda pre, audio, post: ([], len(audio) / SR), CTX)
    st.add_chunk(np.zeros(int(CTX * SR) + MARGIN, np.float32))
    assert st.seek == CTX * SR and st.words == []
    st.flush()


def test_zero_advance_cannot_hang():
    st = SeekStreamer(lambda pre, audio, post: ([], 0.0), 1.0)
    st.add_chunk(np.zeros(2 * SR, np.float32), preview=False)
    st.flush()
    assert st.committed_text == ""


class LevelStep(FakeStep):
    """Fenstergrenzen hängen vom Pegel ab; ab Sekunde 50 wird es 'lauter'."""

    peak = 0.0

    def observe(self, pre, audio, post):
        if int(audio[-1]) >= 50 * SR:
            self.peak = 1.0

    def __call__(self, pre, audio, post):
        words, _ = super().__call__(pre, audio, post)
        words = words[:20] if self.peak else words[:17]
        return words, words[-1].end if words else len(audio) / SR


def run_level(resync_s, known=False):
    audio, step = stream(300), LevelStep(tail_s=0.0)
    step.peak = 1.0 if known else 0.0
    st, seeks, prefix = SeekStreamer(step, CTX, resync_s), [], []
    for i in range(0, len(audio), 3 * SR):
        st.add_chunk(audio[i:i + 3 * SR], preview=False)
        assert st.words[:len(prefix)] == prefix, "fertiger Text wurde geändert"
        prefix = list(st.words)
        seeks.append(st.seek)
    st.flush()
    return st, seeks


def test_resync_reaches_offline_boundaries_without_touching_text():
    offline, want = run_level(300, known=True)
    live, got = run_level(300)
    assert got[-40:] == want[-40:] and live.replay is None
    assert [w.text for w in live.words] == [w.text for w in offline.words]
    assert len({w.text for w in live.words}) == len(live.words)
    _, never = run_level(0)
    assert never[-40:] != want[-40:], "Test wirkungslos: Grenzen wären auch so gleich"


def test_history_is_released_after_resync_period():
    st, _ = run_level(120)
    assert len(st._audio) < 40 * SR


def test_preview_does_not_touch_the_level():
    """Nur observe() ändert den Pegel, sonst verpasst _observe() einen Anstieg."""
    from types import SimpleNamespace

    from faster_whisper.feature_extractor import FeatureExtractor
    from livetranslate.asr.seek_stream import WhisperStep
    step = WhisperStep(SimpleNamespace(feature_extractor=FeatureExtractor(feature_size=128)))
    tone, none = np.sin(np.arange(SR) / 5).astype(np.float32), np.zeros(0, np.float32)
    step.observe(none, tone, tone[:MARGIN])
    before = step.peak
    step._mel(none, tone[:SR - 77], none)
    assert step.peak == before > -10
