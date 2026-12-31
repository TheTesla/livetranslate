"""Satzschnitt, Kanäle, Vorlesen."""

import threading

import numpy as np
import pytest

from livetranslate import speech
from livetranslate.asr.seek_stream import TimedWord
from livetranslate.speech import NullSink, Speaker, Voice, parse_targets, speed_for


def say(text, t=0.0):
    return [TimedWord(w, t + 0.4 * i, t + 0.4 * i + 0.3) for i, w in enumerate(text.split())]


class SentenceSplitter(speech.SentenceSplitter):
    """Nur der zu übersetzende Text, wie ihn die Tests vergleichen."""
    def add(self, new): return [s.clean for s in super().add(new) if s.clean]
    def pause(self, now): return [s.clean for s in super().pause(now)]
    def flush(self): return [s.clean for s in super().flush() if s.clean]


def test_sentences_are_cut_at_punctuation_even_word_by_word():
    s, out = SentenceSplitter(), []
    for w in say("Das ist gut. Wir fahren heute los! Und"):
        out += s.add([w])
    assert out == ["Das ist gut.", "Wir fahren heute los!"]
    assert s.flush() == ["Und"]


def test_abbreviations_and_ordinals_do_not_end_a_sentence():
    text = "Am 15. August kam z. B. Dr. Meier an."
    assert SentenceSplitter().add(say(text)) == [text]


def test_short_answer_joins_the_next_sentence_unless_a_pause_follows():
    assert SentenceSplitter().add(say("Ja. Das stimmt so.")) == ["Ja. Das stimmt so."]
    assert SentenceSplitter().add(say("Ja.") + say("Das stimmt so.", 5)) == ["Ja.", "Das stimmt so."]


def test_open_sentence_ends_only_after_a_real_pause():
    s = SentenceSplitter()
    s.add(say("und dann kam"))                  # letztes Wort endet bei 1,1 s
    assert s.pause(3.0) == []
    assert s.pause(3.2) == ["und dann kam"]


def test_fillers_are_dropped_and_nothing_else():
    s = SentenceSplitter()
    assert s.add(say("Das ist, ähm, äh der Ohm und Ehre.")) == ["Das ist, der Ohm und Ehre."]
    assert s.add(say("ähm")) + s.flush() == []


def test_endless_speech_is_cut_without_losing_words():
    words = say(" ".join(f"w{i}{',' if i % 11 == 0 else ''}" for i in range(200)))
    s = SentenceSplitter()
    out = s.add(words) + s.flush()
    assert " ".join(out).replace(",", "").split() == [w.text.strip(",") for w in words]
    assert max(len(x.split()) for x in out) <= 30


def test_parse_targets():
    assert parse_targets("en, es=3") == {"en": "", "es": "3"}
    with pytest.raises(ValueError):
        parse_targets("xx")


def test_two_languages_left_and_right_one_on_both_sides():
    out = np.ones((6, 2), np.float32)
    sp = Speaker("", ["en", "es"], 10)
    sp.play("en", np.full(4, 0.5, np.float32))
    sp.play("es", np.full(3, 0.2, np.float32))
    sp.play("es", np.full(9, 0.3, np.float32))
    sp.callback(out, 6, None, None)
    assert out[:, 0].tolist() == pytest.approx([.5] * 4 + [0, 0])
    assert out[:, 1].tolist() == pytest.approx([.2] * 3 + [.3] * 3)
    one = Speaker("", ["en"], 10)
    one.play("en", np.full(6, 0.5, np.float32))
    one.callback(out, 6, None, None)
    assert (out == 0.5).all()


def test_speech_gets_faster_when_behind():
    assert speed_for(0) == 1.0 < speed_for(10) < speed_for(20)


def test_sentence_keeps_fillers_and_times_for_the_transcript():
    s, = speech.SentenceSplitter().add(say("Das ist, ähm, gut.", 10))
    assert (s.text, s.clean) == ("Das ist, ähm, gut.", "Das ist, gut.")
    assert (s.start, s.end) == pytest.approx((10, 11.5))


def test_open_text_is_what_no_sentence_has_yet():
    s = speech.SentenceSplitter()
    s.add(say("Das ist gut. Und dann"))
    assert s.open_text == "Und dann"


class Tts:
    rate = 10

    def __call__(self, text, speed):
        yield np.full(len(text), 0.1, np.float32)
        yield np.zeros(2, np.float32)


def test_voice_reports_the_whole_sentence_even_if_the_device_is_broken():
    class Broken(NullSink):
        def play(self, lang, audio): raise OSError("Gerät weg")
    got = []
    v = Voice("en", Tts(), Broken(), threading.Event(), lambda key, lang, audio, rate: got.append((key, len(audio), rate)))
    v.start()
    v.say(1, "Hallo")
    v.say(2, "Welt!!")
    v.finish()
    v.join(5)
    assert got == [(1, 7, 10), (2, 8, 10)]
    assert "Gerät weg" in v.take_error() and v.take_error() == ""


def test_voice_speaks_in_order_and_stops_on_request():
    class Sink(NullSink):
        def __init__(self): self.n = []
        def play(self, lang, audio): self.n.append(len(audio))
    for silent, want in ((False, [5, 2, 6, 2]), (True, [])):
        stop, sink = threading.Event(), Sink()
        if silent:
            stop.set()
        v = Voice("en", Tts(), sink, stop)
        v.start()
        v.say(1, "Hallo")
        v.say(2, "Welt!!")
        v.finish()
        v.join(5)
        assert sink.n == want


def test_open_sinks_groups_by_device(monkeypatch, tmp_path):
    rates = {"en": 10, "es": 10}
    both = speech.open_sinks({"en": "", "es": ""}, rates)
    assert both["en"] is both["es"] and both["en"].langs == ["en", "es"]
    split = speech.open_sinks({"en": "1", "es": "2"}, rates)
    assert split["en"].device == 1 and split["es"].device == 2
    assert isinstance(speech.open_sinks({"en": "none"}, rates)["en"], NullSink)
    with pytest.raises(ValueError, match="WAV"):
        speech.open_sinks({"en": str(tmp_path / "a.wav"), "es": str(tmp_path / "a.wav")}, rates)
    with pytest.raises(ValueError, match="Abtastrate"):
        speech.open_sinks({"en": "", "es": ""}, {"en": 10, "es": 20})


def test_missing_extra_says_what_to_install(monkeypatch):
    monkeypatch.setitem(__import__("sys").modules, "piper_tts", None)
    with pytest.raises(RuntimeError, match=r'pip install "livetranslate\[speech\]"'):
        speech.PiperTts("en")


def test_dead_output_device_does_not_block_forever(monkeypatch):
    import time

    from livetranslate import speech
    monkeypatch.setattr(speech, "DEAD_S", 0.3)
    sp = speech.Speaker("", ["en"], 100)            # Kopfhörer abgezogen: callback wird nie mehr gerufen
    done = []
    class Long(Tts):
        def __call__(self, text, speed): yield np.ones(500, np.float32)
    v = speech.Voice("en", Long(), sp, threading.Event(),
                     lambda *a: done.append(a[0]))
    v.start()
    t0 = time.monotonic()
    for i in range(3):
        v.say(i, "Satz")
    v.finish()
    v.join(5)
    assert not v.is_alive() and time.monotonic() - t0 < 3
    assert done == [0, 1, 2] and "Ausgabegerät" in v.take_error()


def test_speaker_uses_the_same_portaudio_as_the_microphone(monkeypatch):
    from livetranslate import audio, speech
    used = []

    class Sd:
        class OutputStream:
            def __init__(self, **kw): used.append(kw["samplerate"])
            def start(self): pass
    monkeypatch.setattr(audio, "_sounddevice", lambda: Sd)
    speech.Speaker("", ["en"], 100).start()
    assert used == [100]
