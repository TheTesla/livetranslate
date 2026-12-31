import threading
import time

import numpy as np
import pytest
import soundfile as sf
from fakes import FakeFactory

from livetranslate import session as sess
from livetranslate.glossary import Entry, Glossary
from livetranslate.session import Session, Settings


@pytest.fixture
def wav(tmp_path):
    def make(seconds=8, level=0.1):
        path = tmp_path / f"{seconds}.wav"
        sf.write(path, np.full(int(seconds * 16000), level, np.float32), 16000, subtype="FLOAT")
        return str(path)
    return make


def run(settings, factory=None, glossary=None, before=lambda s: None):
    s = Session(settings, glossary or Glossary(), factory or FakeFactory())
    events = []
    s.subscribe(events.append)
    before(s)
    s.start()
    assert s.join(20), "Session endet nicht"
    return s, events


def kinds(events, kind):
    return [e.data for e in events if e.kind == kind]


def test_events_in_order_for_a_file(wav):
    s, ev = run(Settings(source=wav(), speed=50, translate=["en", "es"]))
    assert [d["state"] for d in kinds(ev, "state")] == ["loading", "running", "stopping", "stopped"]
    assert " ".join(d["text"] for d in kinds(ev, "final")) == "Das ist gut. Wir fahren heute los."
    assert [d["text"] for d in kinds(ev, "line")] == ["Das ist gut.", "Wir fahren heute los."]
    assert [(d["line"], d["lang"], d["text"]) for d in kinds(ev, "translation")] == [
        (0, "en", "en:Das ist gut."), (0, "es", "es:Das ist gut."),
        (1, "en", "en:Wir fahren heute los."), (1, "es", "es:Wir fahren heute los.")]
    assert s.lines[1].translations == {"en": "en:Wir fahren heute los.", "es": "es:Wir fahren heute los."}
    assert s.state == "stopped"


def test_final_text_equals_streamer_text(wav):
    f = FakeFactory("eins zwei drei vier fünf sechs sieben acht neun zehn")
    s, ev = run(Settings(source=wav(), speed=50), f)
    assert s.text == f.streamers[0].committed_text == "eins zwei drei vier fünf sechs sieben acht neun zehn"
    assert " ".join(x.text for x in s.lines) == s.text


def test_every_sample_reaches_the_recognition(wav):
    f = FakeFactory()
    run(Settings(source=wav(7.3), speed=50), f)
    assert sum(map(len, f.streamers[0].heard)) == int(7.3 * 16000)


def test_glossary_corrects_text_before_it_is_shown(wav):
    g = Glossary([Entry("LoRaWAN", ("Lora WAN",), {"en": "the net"})])
    s, ev = run(Settings(source=wav(), speed=50, translate=["en"]), FakeFactory("Wir haben Lora WAN getestet."), g)
    assert s.text == "Wir haben LoRaWAN getestet."
    assert kinds(ev, "translation")[0]["text"] == "en:Wir haben the net getestet."


def test_new_glossary_counts_for_the_next_sentence(wav):
    s = Session(Settings(source=wav(), speed=50, translate=["en"]), Glossary(), FakeFactory())
    s.set_glossary(Glossary([Entry("gut", (), {"en": "GOOD"})]))
    s.start()
    assert s.join(20)
    assert s.lines[0].translations["en"] == "en:Das ist GOOD."


def test_speech_is_reported_per_sentence(wav):
    _, ev = run(Settings(source=wav(), speed=50, speak={"en": "none"}))
    audio = kinds(ev, "audio")
    assert [(d["line"], d["lang"], d["rate"], len(d["audio"])) for d in audio] == [
        (0, "en", 100, len("en:Das ist gut.")), (1, "en", 100, len("en:Wir fahren heute los."))]


def test_one_failed_sentence_does_not_stop_the_rest(wav):
    s, ev = run(Settings(source=wav(), speed=50, translate=["en"]), FakeFactory("Das ist KAPUTT. Das geht wieder."))
    assert [d["text"] for d in kinds(ev, "translation")] == ["en:Das geht wieder."]
    assert any("Modell streikt" in d["text"] for d in kinds(ev, "warning"))


def slow_recognition(monkeypatch, text="a " * 40):
    f = FakeFactory(text)
    make = f.streamer

    def slow(settings):
        st = make(settings)
        add = st.add_chunk
        st.add_chunk = lambda *a, **k: (time.sleep(0.25), add(*a, **k))[1]
        return st
    f.streamer = slow
    monkeypatch.setattr(sess, "QUEUE_S", 6)
    return f


def test_backlog_reports_the_current_delay_and_all_lost_sound(wav, monkeypatch):
    s, ev = run(Settings(source=wav(40), speed=200), slow_recognition(monkeypatch))
    states = kinds(ev, "backlog")
    assert max(d["sound_s"] for d in states) == 6
    lost = [d["lost_s"] for d in states]
    assert lost == sorted(lost) and lost[-1] == s._dropped * 3 > 0
    assert states[-1]["sound_s"] == 0                                       # aufgeholt
    assert all(a != b for a, b in zip(states, states[1:]))                  # nur Änderungen
    assert not kinds(ev, "warning")


def test_backlog_counts_waiting_translations_down_to_zero(wav):
    f = FakeFactory("Das ist gut. " * 8)
    make = f.translator

    def slow(settings, targets):
        t = make(settings, targets)
        translate = t.translate
        t.translate = lambda *a: (time.sleep(0.05), translate(*a))[1]
        return t
    f.translator = slow
    _, ev = run(Settings(source=wav(), speed=50, translate=["en"]), f)
    waiting = [d["sentences"] for d in kinds(ev, "backlog")]
    assert max(waiting) > 3 and waiting[-1] == 0
    assert not kinds(ev, "warning")


def test_no_backlog_event_while_everything_keeps_up(wav):
    _, ev = run(Settings(source=wav(), speed=5, translate=["en"]))
    assert not kinds(ev, "backlog")


class DeadMic:
    alive = False

    def __init__(self, callback, device=None):
        pass

    def start(self):
        pass

    def stop(self):
        pass


def test_microphone_failure_reports_error_and_session_can_restart(wav, monkeypatch):
    monkeypatch.setattr(sess, "Microphone", DeadMic)
    s, ev = run(Settings())
    assert "Mikrofon" in kinds(ev, "error")[0]["text"] and s.state == "stopped"
    s.settings = Settings(source=wav(), speed=50)
    s.start()
    assert s.join(20) and len(s.lines) == 2


def test_missing_microphone_is_an_event_not_a_crash(monkeypatch):
    def none(*a):
        raise OSError("kein Gerät")
    monkeypatch.setattr(sess, "Microphone", none)
    s, ev = run(Settings())
    assert "kein Gerät" in kinds(ev, "error")[0]["text"] and s.state == "stopped"


def test_start_twice_is_refused(wav):
    s = Session(Settings(source=wav(), speed=1), Glossary(), FakeFactory())
    s.start()
    with pytest.raises(RuntimeError, match="läuft"):
        s.start()
    s.stop(drain=False)
    assert s.join(5)


def test_stop_finishes_text_but_silences_speech(wav):
    s = Session(Settings(source=wav(30), speed=5, speak={"en": "none"}), Glossary(), FakeFactory())
    ev, first = [], threading.Event()
    s.subscribe(lambda e: (ev.append(e), first.set() if e.kind == "final" else None))
    s.start()
    assert first.wait(10)
    s.stop(drain=False)
    assert s.join(10)
    assert s.text == "Das ist gut. Wir fahren heute los." and len(s.lines) == 2
    assert not [d for d in kinds(ev, "audio") if d["line"] == 1]


def test_slow_subscriber_does_not_block_recognition(wav):
    f = FakeFactory()
    s = Session(Settings(source=wav(), speed=100), Glossary(), f)
    gate = threading.Event()
    s.subscribe(lambda e: gate.wait(20))
    s.start()
    t0 = time.monotonic()
    while s.text != "Das ist gut. Wir fahren heute los." and time.monotonic() - t0 < 5:
        time.sleep(0.02)
    assert s.text == "Das ist gut. Wir fahren heute los."
    gate.set()
    assert s.join(10)


def test_broken_subscriber_does_not_hurt_others(wav):
    def bad(e):
        raise ValueError
    s, ev = run(Settings(source=wav(), speed=50), before=lambda s: s.subscribe(bad))
    assert len(kinds(ev, "line")) == 2


def test_hold_feeds_silence_and_keeps_time(wav):
    f, seen = FakeFactory(), []

    def before(s):
        s.hold = True
        s.tap(seen.append)
    s, _ = run(Settings(source=wav(5), speed=50), f, before=before)
    heard = np.concatenate(f.streamers[0].heard)
    assert len(heard) == 5 * 16000 and not heard.any()
    assert np.concatenate(seen).min() == pytest.approx(0.1)


def test_listen_mode_only_passes_sound_to_plugins(wav):
    f, seen = FakeFactory(), []
    s, ev = run(Settings(source=wav(2), speed=50, mode="listen"), f, before=lambda s: s.tap(seen.append))
    assert f.streamers == [] and sum(map(len, seen)) == 32000 and s.text == ""


def test_preview_is_reported(wav):
    _, ev = run(Settings(source=wav(), speed=8, mode="rolling"))
    assert any(d["text"] == "…" for d in kinds(ev, "preview"))


@pytest.mark.parametrize("bad, text", [
    (dict(mode="rolling", model="medium"), "cohere"), (dict(mode="fast", fuse="medium"), "fuse"),
    (dict(context=31), "30"), (dict(mode="x"), "Verfahren"), (dict(update=0), "update"),
    (dict(translate=["xx"]), "en, es"), (dict(speak={"xx": ""}), "Stimme"), (dict(translator="x"), "opus"),
    (dict(speed=0), "speed")])
def test_bad_settings_are_explained(bad, text):
    with pytest.raises(ValueError, match=text):
        Settings(**bad).validate()


def test_held_glossary_word_stays_in_its_sentence_at_a_pause(tmp_path):
    from livetranslate.asr.seek_stream import TimedWord

    class Pausing(FakeFactory):
        """Spricht vier Wörter, danach ist lange Ruhe."""
        def streamer(self, settings):
            st = super().streamer(settings)
            st.script, st.pending_text = [], lambda: ""
            words = [TimedWord(w, i * 0.5, i * 0.5 + 0.4) for i, w in enumerate("Das geht mit Lora.".split())]
            add = st.add_chunk
            st.add_chunk = lambda chunk, **k: add(chunk, **k) or [words.pop(0) for _ in range(min(4, len(words)))]
            return st
    sf.write(tmp_path / "p.wav", np.full(8 * 16000, 0.1, np.float32), 16000, subtype="FLOAT")
    _, ev = run(Settings(source=str(tmp_path / "p.wav"), speed=50), Pausing(),
                Glossary([Entry("LoRaWAN", ("Lora WAN",), {})]))
    assert [d["text"] for d in kinds(ev, "line")] == ["Das geht mit Lora."]


def test_text_so_far_becomes_lines_even_if_recognition_keeps_failing(wav):
    class Failing(FakeFactory):
        def streamer(self, settings):
            st, count = super().streamer(settings), [0]
            add = st.add_chunk

            def broken(*a, **k):
                raise RuntimeError("Grafikkarte weg")

            def add_chunk(chunk, **k):
                count[0] += 1
                if count[0] > 1:
                    broken()
                return add(chunk, **k)
            st.add_chunk, st.flush = add_chunk, broken
            return st
    s, ev = run(Settings(source=wav(), speed=50, update=4, translate=["en"]), Failing())
    assert s.text == "Das ist gut. Wir"
    assert [x.text for x in s.lines] == ["Das ist gut.", "Wir"]
    assert s.lines[1].translations == {"en": "en:Wir"}
    assert len(kinds(ev, "error")) == 1


def test_plugins_hear_sound_at_once_even_if_recognition_is_slow(wav):
    """Songs folgen dem Gesang auch neben einer Aufnahme: Ton kommt in kleinen Stücken und wartet auf niemanden."""
    class Slow(FakeFactory):
        def streamer(self, settings):
            st = super().streamer(settings)
            add = st.add_chunk
            st.add_chunk = lambda *a, **k: (time.sleep(0.4), add(*a, **k))[1]
            return st
    t0, times = [], []
    def listen(chunk):
        t0 or t0.append(time.monotonic())
        times.append((time.monotonic() - t0[0], len(chunk)))
    run(Settings(source=wav(8), speed=20, mode="rolling"), Slow(), before=lambda s: s.tap(listen))
    assert sum(n for _, n in times) == 8 * 16000
    assert max(n for _, n in times) <= 8000 and times[-1][0] < 1.0


def test_broken_plugin_sound_is_reported_once_and_spares_the_others(wav):
    heard = []
    def broken(chunk):
        raise ValueError("kaputt")
    def both(s):
        s.tap(broken)
        s.tap(heard.append)
    _, ev = run(Settings(source=wav(), speed=50), before=both)
    assert sum(map(len, heard)) == 8 * 16000
    assert [d["text"] for d in kinds(ev, "warning")] == ["Plugin: ValueError: kaputt"]


MIXED = "Wir sprechen heute über das Wetter. Thank you very much for the invitation. Muchas gracias por la invitación."


def test_auto_translates_each_sentence_from_its_own_language(wav):
    pytest.importorskip("py3langid")
    s, ev = run(Settings(source=wav(25), speed=50, language="auto", translate=["en", "es"]), FakeFactory(MIXED))
    de, en, es = MIXED.replace(". ", ".|").split("|")
    assert [x.translations for x in s.lines] == [
        {"en": f"en:{de}", "es": f"es:{de}"}, {"en": en, "es": f"en>es:{en}"}, {"en": f"es>en:{es}", "es": es}]
    assert [d["language"] for d in kinds(ev, "line")] == ["de", "en", "es"]


def test_auto_does_not_read_out_what_was_said_in_that_language(wav, tmp_path):
    pytest.importorskip("py3langid")
    s, ev = run(Settings(source=wav(25), speed=50, language="auto", speak={"en": "none"}), FakeFactory(MIXED))
    assert [d["line"] for d in kinds(ev, "audio")] == [0, 2]


def test_fixed_language_never_loads_the_detector(wav, monkeypatch):
    monkeypatch.setattr(sess.langid, "Detector", lambda: pytest.fail("unnötig"))
    _, ev = run(Settings(source=wav(), speed=50, translate=["en"]))
    assert {d["language"] for d in kinds(ev, "line")} == {"de"}


def test_auto_needs_the_standard_model():
    with pytest.raises(ValueError, match="cohere"):
        Settings(language="auto", model="large-v3").validate()
    with pytest.raises(ValueError, match="cohere"):
        Settings(language="auto", fuse="large-v3-turbo").validate()
