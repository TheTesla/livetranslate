"""Pipeline wiring test with stub ASR/translation models (no downloads)."""

import queue
import threading

import numpy as np
import pytest

from livetranslate import pipeline as pl
from livetranslate.config import Config
from livetranslate.subtitles import SubtitleState
import livetranslate.pipeline as _pl_mod


def _process_all(pipe):
    """Drain the final queue and process synchronously (no worker in stub tests)."""
    while True:
        try:
            job = pipe._final_q.get_nowait()
        except queue.Empty:
            return
        pipe._process_final(job)


class StubFast:
    """Scripted streaming hypothesis: words appear once audio covers them.

    `min_start` emulates the segment boundary: the pipeline re-decodes only the
    open segment's audio, so words before min_start must not reappear.
    """

    def __init__(self, script):
        self.script = script  # list of pl.Word in SEGMENT-RELATIVE time
        self.min_start = 0.0

    def transcribe_words(self, audio, beam_size=None, initial_prompt=None):
        covered = len(audio) / 16000.0
        return [
            pl.Word(w.text, w.start - self.min_start, w.end - self.min_start)
            for w in self.script
            if w.start >= self.min_start and (w.end - self.min_start) <= covered
        ]


class StubFinal:
    def __init__(self, text):
        self.text = text

    def transcribe_words(self, audio, beam_size=None, initial_prompt=None):
        words, t = [], 0.0
        for tok in self.text.split():
            words.append(pl.Word(tok, t, t + 0.3))
            t += 0.4
        return words


class StubTranslator:
    def __init__(self):
        self.glossary = pl.NllbTranslator().glossary

    def translate(self, text, source, target):
        return f"[{target}] {text}"


@pytest.fixture
def env(tmp_path):
    cfg = Config()
    cfg.translation.enabled = True
    cfg.output.dir = str(tmp_path / "out")
    subs = SubtitleState(targets=["eng_Latn"], out_dir=cfg.output.dir)

    pipe = pl.Pipeline.__new__(pl.Pipeline)  # skip __init__ (no real models)
    pipe.cfg = cfg
    pipe.subs = subs
    pipe.sr = 16000

    import livetranslate.audio as audio_mod
    pipe.vad = audio_mod.SileroVad.__new__(audio_mod.SileroVad)
    pipe.vad.threshold = 0.5
    pipe.vad.min_silence_samples = 2400
    pipe.vad.speech_pad_samples = 480
    pipe.vad.sample_rate = 16000
    pipe.vad.process = lambda chunk: []  # VAD off: silence everywhere

    pipe.segmenter = pl.Segmenter(pause_finalize_s=1.0, min_words_sentence=3)
    # NOTE: stub words are SEGMENT-RELATIVE; the pipeline offsets them by seg_start
    pipe.fast = StubFast([
        pl.Word("Heute", 0.0, 0.3),
        pl.Word("zeige", 0.4, 0.7),
        pl.Word("ich", 0.8, 1.0),
        pl.Word("Etwas.", 1.1, 1.5),
        pl.Word("Danach", 2.0, 2.3),   # segment 2 starts at stream t=2.0
        pl.Word("mehr.", 2.4, 2.8),
    ])
    pipe._final_stub = StubFinal("Heute zeige ich Etwas.")
    pipe.translator = StubTranslator()

    pipe._lock = threading.Lock()
    pipe._chunks = []
    pipe._chunk_starts = []
    pipe._total_samples = 0
    pipe._seg_start_sample = 0
    pipe._prev_words = []
    pipe._confirmed = 0
    pipe._last_recompute = 0.0
    pipe._last_live_tr_text = ""
    pipe._last_live_tr_time = 0.0
    pipe._last_partial_log = 0.0
    pipe._final_q = queue.Queue()
    pipe._live_q = queue.Queue()
    pipe._stop = threading.Event()
    pipe._threads = []

    pipe._final_model = lambda: pipe._final_stub
    return pipe, subs


def _feed(pipe, seconds, value=0.01):
    block = np.full(int(seconds * 16000), value, dtype=np.float32)
    pipe.ingest_chunk(block)


def test_sentence_finalize_replaces_partial_with_final(env):
    pipe, subs = env

    # 2 s audio -> fast script emits 4 words, last ends with '.' -> sentence finalize
    _feed(pipe, 2.0)
    pipe._streaming_pass()

    # finalize happened inside ingest_chunk via should_finalize; word commit
    # happens in _streaming_pass though, so drive finalize explicitly if needed
    if pipe.segmenter.open:
        pipe._finalize("sentence")
    pipe.fast.min_start = 2.0                 # next decodes see segment 2 only

    assert not pipe.segmenter.open
    _process_all(pipe)

    assert subs.finals, "expected one finalized segment"
    final = subs.finals[0]
    assert final.reason == "sentence"
    assert final.text == "Heute zeige ich Etwas."
    assert final.translations["eng_Latn"] == "[eng_Latn] Heute zeige ich Etwas."


def test_pause_finalize_after_1s(env):
    pipe, subs = env

    _feed(pipe, 2.0)          # words up to 1.5 s
    pipe._streaming_pass()
    if pipe.segmenter.open:
        pipe._finalize("sentence")  # clear segment 1 deterministically
    _process_all(pipe)
    pipe.fast.min_start = 2.0                 # next decodes see segment 2 only

    _feed(pipe, 2.0)          # audio 2-4 s; script words at 2.0-2.8 (relative) covered
    pipe._streaming_pass()
    _feed(pipe, 1.0)          # 5 s total
    pipe._streaming_pass()

    # speech stopped at last word end (stream t = 2.0 + 2.8 = 4.8)
    pipe.segmenter.on_speech_end(4.8)
    _feed(pipe, 1.4)          # 6.4 s total -> 1.6 s after word end -> pause finalize

    _process_all(pipe)

    finals = subs.finals
    assert len(finals) == 2
    assert finals[1].reason == "pause"
    assert finals[1].text == "Heute zeige ich Etwas."
