"""Tests für Teil 2: Segmenter-Regeln + AudioRingBuffer."""

import numpy as np
import pytest

from livetranslate.audio_buffer import AudioRingBuffer
from livetranslate.interfaces import SttToken
from livetranslate.segmenter2 import Segmenter


def tok(text, start, end):
    return SttToken(text=text, start=start, end=end, stable=True)


@pytest.fixture
def seg():
    return Segmenter(pause_finalize_s=1.0, min_words_sentence=3, min_duration_s=0.0)


# ------------------------------------------------------------ Satzende
def test_sentence_finalizes_on_punctuation(seg):
    out = seg.add([tok("Das", 0.0, 0.3), tok("ist", 0.4, 0.6), tok("gut.", 0.7, 1.0)])
    assert len(out) == 1
    assert out[0].text == "Das ist gut."
    assert out[0].reason == "sentence"
    assert seg.open_text == ""


def test_no_sentence_below_min_words(seg):
    out = seg.add([tok("Ja.", 0.0, 0.3)])
    assert out == []
    assert seg.open_text == "Ja."


def test_sentence_without_punctuation_keeps_open(seg):
    seg.add([tok("Das", 0.0, 0.3), tok("ist", 0.4, 0.6), tok("gut", 0.7, 1.0)])
    assert seg.open_text == "Das ist gut"


# ------------------------------------------------------------ Pause
def test_pause_finalizes_after_threshold(seg):
    seg.add([tok("eins", 0.0, 0.3), tok("zwei", 0.5, 0.9)])
    assert seg.tick(1.5) == []                 # 0.6s still -> nichts
    out = seg.tick(1.91)                       # 1.01s still -> Pause
    assert len(out) == 1
    assert out[0].reason == "pause"
    assert out[0].text == "eins zwei"


def test_new_word_resets_pause_clock(seg):
    seg.add([tok("eins", 0.0, 0.3)])
    seg.tick(1.2)                              # fast Pause
    seg.add([tok("zwei", 1.4, 1.7)])           # neues Wort -> Uhr zurückgesetzt
    assert seg.tick(2.0) == []                 # nur 0.3s still -> nichts


def test_pause_across_add_and_tick(seg):
    out = seg.add([tok("eins", 0.0, 0.3)])
    assert out == []
    out = seg.tick(1.5)                        # 1.2s still -> Pause
    assert len(out) == 1 and out[0].reason == "pause"


# ------------------------------------------------------------ Max-Länge
def test_max_length_guard():
    s = Segmenter(pause_finalize_s=1.0, max_segment_s=5.0, min_duration_s=0.0)
    s.add([tok("wort", 0.0, 0.5)])
    # tick prüft Pause zuerst (1.0s still ab 0.5 -> Pause greift bei >=6.5? nein:
    # bei tick(6.0) ist still = 5.5s >= 1.0 -> Pause gewinnt. Max-Länge greift
    # nur, wenn die Pause-Schwelle noch NICHT erreicht ist (z.B. laufende Rede).
    out = s.tick(1.2)                          # 0.7s still, Segment 1.2s -> nichts
    assert out == []
    out = s.tick(6.0)
    assert len(out) == 1
    assert out[0].reason == "pause"            # Pause-Schwelle zuerst


def test_max_length_only_when_open(seg):
    assert seg.tick(100.0) == []               # kein offenes Segment -> nichts


def test_max_length_with_continuous_speech():
    # max_length greift, wenn der Sprecher nie pausiert: Tokens kommen laufend
    s = Segmenter(pause_finalize_s=1.0, max_segment_s=5.0, sentence_finalize=False,
                  min_duration_s=0.0)
    s.add([tok("wort", 0.0, 4.9)])             # langes "Wort", kein Satzende
    out = s.tick(5.1)                          # 0.2s still, aber Segment 5.1s alt
    assert len(out) == 1
    assert out[0].reason == "max_length"


# ------------------------------------------------------------ Mindestdauer
@pytest.fixture
def seg2():
    return Segmenter(pause_finalize_s=1.0, min_words_sentence=3, min_duration_s=2.0)


def test_min_duration_blocks_short_pause(seg2):
    # "eins zwei" ist nur 0.9s lang -> Pause-Abschluss wird blockiert
    seg2.add([tok("eins", 0.0, 0.3), tok("zwei", 0.5, 0.9)])
    assert seg2.tick(2.5) == []                # 1.6s still, aber Segment < 2.0s
    # Mehr Kontext: weitere Wörter verlängern das Segment über die Mindestdauer
    seg2.add([tok("drei", 3.0, 3.3), tok("vier", 3.4, 3.7)])
    out = seg2.tick(4.9)                       # 1.2s still, Segment jetzt 3.7s lang
    assert len(out) == 1
    assert out[0].reason == "pause"
    assert out[0].text == "eins zwei drei vier"


def test_min_duration_blocks_short_sentence(seg2):
    # Satzzeichen + 3 Wörter, aber nur 0.7s Audio -> kein Abschluss
    out = seg2.add([tok("Das", 0.0, 0.2), tok("ist", 0.3, 0.5), tok("gut.", 0.6, 0.7)])
    assert out == []
    assert seg2.open_text != ""


def test_flush_ignores_min_duration(seg2):
    # EOF schließt IMMER, auch kurze Reste
    seg2.add([tok("hallo", 0.0, 0.4)])
    out = seg2.flush()
    assert out is not None and out.partial


def test_default_min_duration_allows_normal_sentence():
    s = Segmenter(pause_finalize_s=1.0, min_words_sentence=3)   # min_duration_s=2.0
    out = s.add([tok("Heute", 0.0, 0.5), tok("zeige", 0.6, 1.2), tok("etwas.", 1.3, 2.3)])
    assert len(out) == 1                        # 2.3s >= 2.0s -> Abschluss ok


# ------------------------------------------------------------ flush
def test_flush_returns_partial(seg):
    seg.add([tok("hallo", 0.0, 0.4)])
    out = seg.flush()
    assert out is not None
    assert out.partial is True
    assert out.text == "hallo"
    assert seg.open_text == ""
    assert seg.flush() is None                 # nichts mehr offen


# ------------------------------------------------------------ mehrseitiger Fluss
def test_multiple_sentences_flow(seg):
    # 3 Wörter nötig; "Eins zwei." (2 Wörter) bleibt offen
    out = seg.add([tok("Eins", 0.0, 0.3), tok("zwei.", 0.4, 0.7)])
    assert out == []
    out = seg.add([tok("Fünf.", 1.7, 2.0)])    # jetzt 3 Wörter, endet mit . -> Satz
    assert len(out) == 1
    assert out[0].text == "Eins zwei. Fünf."


# ------------------------------------------------------------ AudioRingBuffer
def test_ringbuffer_write_read():
    rb = AudioRingBuffer(max_seconds=10.0)
    rb.write(np.full(16000, 0.1, np.float32))   # 1s
    rb.write(np.full(16000, 0.2, np.float32))   # 1s
    out = rb.read(1.5, 1.8)                     # zweiter Block, Mitte
    assert len(out) == int(0.3 * 16000)
    assert out[0] == pytest.approx(0.2)
    assert rb.stream_time == pytest.approx(2.0)


def test_ringbuffer_discards_old():
    rb = AudioRingBuffer(max_seconds=2.0)
    rb.write(np.full(16000 * 3, 0.1, np.float32))   # 3s -> älteste 1s fliegt raus
    assert rb.earliest_time == pytest.approx(1.0)
    out = rb.read(0.0, 0.5)                          # schon weggekappt
    assert len(out) == 0
    out = rb.read(1.2, 1.5)
    assert len(out) == int(0.3 * 16000)


def test_ringbuffer_read_clamps():
    rb = AudioRingBuffer(max_seconds=10.0)
    rb.write(np.zeros(16000, np.float32))
    assert len(rb.read(0.5, 99.0)) == 16000 * 1 - int(0.5 * 16000)
