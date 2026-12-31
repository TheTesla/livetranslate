import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from step_cache import CachedStep  # noqa: E402
from livetranslate.asr.seek_stream import TimedWord  # noqa: E402


class Step:
    peak = -10.0

    def observe(self, pre, audio, post):
        self.peak = max(self.peak, float(audio.max()))

    def __call__(self, pre, audio, post):
        return [TimedWord("ja", 0.0, 0.5)], 0.5


def test_second_run_needs_no_model(tmp_path):
    none, a, b = np.zeros(0, np.float32), np.ones(100, np.float32), np.full(100, 2, np.float32)
    first = CachedStep(Step, tmp_path / "c", "t")
    first.observe(none, b, none)
    want = [first(none, a, none), first(a, b, none)]

    def boom():
        raise AssertionError("Modell geladen")
    again = CachedStep(boom, tmp_path / "c", "t")
    again.observe(none, b, none)
    assert [again(none, a, none), again(a, b, none)] == want
    assert (again.hits, again.misses, again.peak) == (2, 0, 2.0)


def test_other_options_or_level_miss(tmp_path):
    none, a = np.zeros(0, np.float32), np.ones(100, np.float32)
    CachedStep(Step, tmp_path / "c", "beam5")(none, a, none)
    other = CachedStep(Step, tmp_path / "c", "beam1")
    other(none, a, none)
    louder = CachedStep(Step, tmp_path / "c", "beam5")
    louder.peak = 3.0
    louder(none, a, none)
    assert other.misses == louder.misses == 1
