import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from livetranslate.asr.cohere_step import CohereStep, quiet_cut  # noqa: E402
from livetranslate.asr.seek_stream import HOP, SR, SeekStreamer  # noqa: E402


def speech(seconds, pauses, seed=0):
    x = np.random.default_rng(seed).normal(0, 0.1, int(seconds * SR)).astype(np.float32)
    for p in pauses:
        x[int((p - 0.2) * SR):int((p + 0.2) * SR)] *= 0.01
    return x


def test_cut_hits_pause_and_grid():
    cut = quiet_cut(speech(24, [5, 13.5]))
    assert abs(cut / SR - 13.5) < 0.15 and cut % HOP == 0


class FakeModel:
    def session(self, n_threads):
        return self

    def __init__(self):
        self.parts = []

    def run(self, part, language, timestamps):
        self.parts.append((len(part), float(part[0])))
        w = SimpleNamespace(text=f"{part[:50].sum():.4f}", t0_ms=100, t1_ms=500)
        return SimpleNamespace(words=[w])


def commits(audio, update, preview):
    st = SeekStreamer(CohereStep(FakeModel()), 24.0)
    n = int(update * SR)
    for i in range(0, len(audio), n):
        st.add_chunk(audio[i:i + n], preview=preview)
    st.flush()
    return st.words


def test_live_equals_offline_exactly():
    audio = speech(130, [11, 19, 31, 44, 60, 71, 90, 101, 119])
    offline = commits(audio, 130, False)
    assert len(offline) >= 5
    assert commits(audio, 3, True) == commits(audio, 1.3, False) == offline


def test_silence_is_not_decoded():
    model = FakeModel()
    words, advance = CohereStep(model)(None, np.zeros(24 * SR, np.float32), None)
    assert words == [] and advance >= 8 and model.parts == []
