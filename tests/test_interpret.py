"""Übersetzen und Vorlesen: Satzschnitt, Reihenfolge, Kanäle, richtige Quellsprache."""

import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from interpret import Interpreter, SentenceSplitter, Speaker, Voice, parse_targets, speed_for  # noqa: E402
from livetranslate.translate import NllbTranslator  # noqa: E402
from livetranslate.asr.seek_stream import TimedWord  # noqa: E402


def say(text, t=0.0):
    return [TimedWord(w, t + 0.4 * i, t + 0.4 * i + 0.3) for i, w in enumerate(text.split())]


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


class Sink:
    def __init__(self):
        self.played = []

    def wait(self, *a):
        pass

    def play(self, lang, audio):
        self.played.append((lang, audio))


def run(translate, stop=None):
    sink, stop, shown = Sink(), stop or threading.Event(), []
    voices = {k: Voice(k, lambda text, speed: [text], sink, stop) for k in ("en", "es")}
    it = Interpreter(translate, ["en", "es"], voices, lambda k, t: shown.append((k, t)))
    for t in (it, *voices.values()):
        t.start()
    it.feed(say("Eins zwei drei. Vier fünf sechs. Rest"), 3.0)
    it.finish()
    return it, sink, shown


def test_every_sentence_is_shown_and_spoken_in_order_including_the_rest():
    it, sink, shown = run(lambda s: ["- E " + s, "S " + s])
    want = ["Eins zwei drei.", "Vier fünf sechs.", "Rest"]
    assert it.lines == {"en": ["E " + w for w in want], "es": ["S " + w for w in want]}
    for k in ("en", "es"):
        assert [a for lang, a in sink.played if lang == k] == it.lines[k] == [t for q, t in shown if q == k]


def test_one_failed_sentence_does_not_stop_the_rest():
    def translate(s):
        if s.startswith("Vier"):
            raise RuntimeError("kaputt")
        return [s, s]
    it, sink, _ = run(translate)
    assert it.lines["en"] == ["Eins zwei drei.", "Rest"]
    assert "kaputt" in it.problems() and it.problems() == ""


def test_stop_silences_speech_but_keeps_the_text():
    stop = threading.Event()
    stop.set()
    it, sink, _ = run(lambda s: [s, s], stop)
    assert sink.played == [] and len(it.lines["es"]) == 3


def test_translator_marks_the_source_language():
    """Früher ging src_lang verloren, und deutscher Text war als Englisch markiert."""
    seen = []

    class Tok:
        src_lang = "eng_Latn"
        def encode(self, text, **kw): return [self.src_lang, *text.split()]
        def convert_ids_to_tokens(self, ids): return ids
        def convert_tokens_to_ids(self, tokens): return tokens
        def decode(self, ids, **kw): return " ".join(ids)

    class Model:
        def translate_batch(self, batch, target_prefix, **kw):
            seen.extend(batch)
            return [SimpleNamespace(hypotheses=[[p[0], "ok", p[0][:3]]]) for p in target_prefix]

    mt = NllbTranslator()
    mt._translator, mt._tokenizer = Model(), Tok()
    assert mt.translate_all("Guten Tag", "deu_Latn", ["eng_Latn", "spa_Latn"]) == ["ok eng", "ok spa"]
    assert [s[0] for s in seen] == ["deu_Latn", "deu_Latn"]
