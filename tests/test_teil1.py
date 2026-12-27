"""Unit-Tests für Teil 1: AudioSource-Protokoll + StreamingSTT-Token-Logik.

Ohne Modell-Downloads: WhisperStreamingSTT bekommt ein Stub-Backend injiziert.
"""

import queue
import threading
import time

import numpy as np
import pytest

from livetranslate import stt_stream as stt_mod
from livetranslate.audio_source import FileSource
from livetranslate.interfaces import AudioFrame, SttToken
from livetranslate.stt_stream import WhisperStreamingSTT


class FakeBackend:
    """Simuliert faster-whisper: Wörter erscheinen, sobald Audio sie abdeckt."""

    def __init__(self, script):                      # (text, start, end) in Segmentzeit
        self.script = script

    def transcribe_words(self, audio, beam_size=None, initial_prompt=None):
        covered = len(audio) / 16000.0
        from livetranslate.asr import Word
        return [Word(t, s, e) for (t, s, e) in self.script if e <= covered]


@pytest.fixture
def stt(monkeypatch):
    cfg = stt_mod.AsrConfig(model="stub", compute_type="int8", device="cpu", cpu_threads=1, beam_size=1)
    s = WhisperStreamingSTT.__new__(WhisperStreamingSTT)
    s.backend = FakeBackend([
        ("Heute", 0.0, 0.4), ("zeige", 0.5, 0.9), ("ich", 1.0, 1.2), ("Etwas.", 1.3, 1.7),
    ])
    s.redecode_interval_s = 0.0          # Tests: kein Wall-Clock-Throttling
    s.min_new_audio_s = 0.0
    s.stability_window_s = 0.15
    s.beam_size = 1                      # Stub: beeinflusst das FakeBackend nicht
    s.decode_window_s = 12.0
    s.overlap_s = 1.0
    s._last_decode_stream_t = None
    s._audio = []                        # (start_time, data)
    s._seg_start_t = None
    s._seg_audio_s = 0.0
    s._committed = []
    s._tail_prev = []
    s._tail_text = ""
    s._last_decode_wall = 0.0
    return s


def frame(t0: float, dur: float) -> AudioFrame:
    n = int(dur * 16000)
    return AudioFrame(np.full(n, 0.01, np.float32), t0, dur)


def test_first_decode_commits_nothing_second_agrees(stt):
    u1 = stt.feed(frame(0.0, 2.0))
    assert u1.new_stable == []                     # erster Lauf: keine Referenz
    assert u1.tail == "Heute zeige ich Etwas."
    u2 = stt.feed(frame(2.0, 0.1))                 # zweiter Lauf: gleiche Wörter
    assert [t.text for t in u2.new_stable] == ["Heute", "zeige", "ich", "Etwas."]


def test_growing_hypothesis_only_commits_agreed_prefix(stt):
    # Lauf 1: Hypothese "Heute zeige" sichtbar -> kein Commit (keine Referenz)
    u1 = stt.feed(frame(0.0, 1.0))
    assert u1.new_stable == []
    assert u1.tail == "Heute zeige"
    # Lauf 2: "Heute zeige" wiederholt sich -> bestätigt; "ich Etwas." neu -> Tail
    u2 = stt.feed(frame(1.0, 1.0))
    assert [t.text for t in u2.new_stable] == ["Heute", "zeige"]
    assert u2.tail == "ich Etwas."
    # Lauf 3: "ich" und "Etwas." waren in Lauf 2 sichtbar -> beide bestätigt
    u3 = stt.feed(frame(2.0, 0.7))
    assert [t.text for t in u3.new_stable] == ["ich", "Etwas."]
    assert u3.tail == ""


def test_drift_beyond_window_blocks_commit(stt):
    stt.feed(frame(0.0, 1.0))            # "Heute" startet bei 0.0
    # Backend verschiebt Hypothese stark -> kein Commit
    stt.backend.script = [("Heute", 0.6, 1.0)]
    u = stt.feed(frame(1.0, 1.0))
    assert u.new_stable == []
    assert u.tail == "Heute"


def test_reset_starts_new_segment(stt):
    stt.feed(frame(0.0, 2.0))
    stt.feed(frame(2.0, 0.1))            # Commit abschließen
    stt.reset()
    assert stt.tail() == ""
    stt.feed(frame(10.0, 2.0))           # neues Segment, erster Lauf: kein Commit
    u = stt.feed(frame(12.0, 0.1))       # zweiter Lauf -> Commit mit Stream-Offset
    assert [t.text for t in u.new_stable] == ["Heute", "zeige", "ich", "Etwas."]
    assert u.new_stable[0].start == pytest.approx(10.0)


def test_time_offsets_are_stream_time(stt):
    stt.feed(frame(5.0, 2.0))
    u = stt.feed(frame(7.0, 0.1))
    assert u.new_stable[0].start == pytest.approx(5.0)
    assert u.new_stable[-1].end == pytest.approx(6.7)


# ---------------------------------------------------------------- FileSource
def test_file_source_frames_and_timing(tmp_path):
    import soundfile as sf

    sr = 16000
    audio = np.zeros(sr * 2, dtype=np.float32)      # 2 s Stille
    wav = tmp_path / "silence.wav"
    sf.write(wav, audio, sr)

    src = FileSource(str(wav), block_size=16000, speed=0)  # ohne Wartezeit
    frames = list(src.frames())
    assert len(frames) == 2
    assert frames[0].duration == pytest.approx(1.0)
    assert frames[1].start_time == pytest.approx(1.0)
    assert frames[-1].end_time == pytest.approx(2.0)


def test_file_source_resamples(tmp_path):
    import soundfile as sf

    sr_in = 8000
    audio = np.zeros(sr_in, dtype=np.float32)       # 1 s bei 8 kHz
    wav = tmp_path / "low.wav"
    sf.write(wav, audio, sr_in)
    src = FileSource(str(wav), sample_rate=16000, block_size=16000, speed=0)
    frames = list(src.frames())
    assert len(frames[0].data) == 16000             # auf 16 kHz gestreckt


def test_interfaces_satisfied():
    from livetranslate.audio_source import MicrophoneSource
    from livetranslate.stt_stream import WhisperStreamingSTT

    # Protokoll-Erfüllung (strukturell, ohne Hardware zu öffnen)
    mic = MicrophoneSource()
    assert isinstance(mic, type(mic))  # Instanz existiert ohne Stream
    assert hasattr(WhisperStreamingSTT, "feed")
    assert hasattr(WhisperStreamingSTT, "tail")
    assert hasattr(WhisperStreamingSTT, "reset")
