from livetranslate.asr import Word, stable_prefix
from livetranslate.segmenter import Segmenter
from livetranslate.subtitles import SubtitleState, _ts
from livetranslate.translate import Glossary


def w(text, start, end):
    return Word(text, start, end)


# ---------------------------------------------------------------- stable_prefix
def test_stable_prefix_identical():
    a = [w("Hallo", 0.0, 0.4), w("Welt", 0.5, 0.9)]
    b = [w("Hallo", 0.02, 0.4), w("Welt", 0.52, 0.9), w("wie", 1.0, 1.3)]
    assert stable_prefix(a, b) == 2


def test_stable_prefix_drift_beyond_window():
    a = [w("Hallo", 0.0, 0.4)]
    b = [w("Hallo", 0.5, 0.9)]
    assert stable_prefix(a, b, window=0.15) == 0


def test_stable_prefix_punctuation_agnostic():
    a = [w("Welt.", 0.5, 0.9)]
    b = [w("Welt", 0.51, 0.9)]
    assert stable_prefix(a, b) == 1


# ---------------------------------------------------------------- segmenter
def make_segmenter(**kw):
    return Segmenter(pause_finalize_s=1.0, min_words_sentence=3, **kw)


def test_no_finalize_without_words():
    s = make_segmenter()
    s.on_speech_start(0.0)
    assert s.should_finalize(10.0) is None


def test_finalize_on_sentence_punctuation():
    s = make_segmenter()
    s.on_words([w("Heute", 0.0, 0.3), w("zeigt", 0.4, 0.8), w("etwas.", 0.9, 1.4)])
    assert s.should_finalize(2.0) == "sentence"
    seg = s.finalize("sentence", 2.0)
    assert seg.text == "Heute zeigt etwas."
    assert seg.reason == "sentence"


def test_no_sentence_finalize_below_min_words():
    s = make_segmenter()
    s.on_words([w("Ja.", 0.0, 0.3)])
    assert s.should_finalize(2.0) is None


def test_finalize_on_pause_1s():
    s = make_segmenter()
    s.on_words([w("eins", 0.0, 0.3), w("zwei", 0.5, 0.9)])
    s.on_speech_end(0.95)
    assert s.should_finalize(1.8) is None      # 0.85 s quiet -> not yet
    assert s.should_finalize(1.96) == "pause"  # >=1.0 s quiet
    seg = s.finalize("pause", 1.96)
    assert seg.text == "eins zwei"


def test_pause_counter_resets_on_new_speech():
    s = make_segmenter()
    s.on_words([w("eins", 0.0, 0.3)])
    s.on_speech_end(0.4)
    s.on_words([w("zwei", 1.0, 1.3)])          # speech resumes before 1 s
    assert s.should_finalize(1.5) is None


def test_max_length_guard():
    s = make_segmenter(max_segment_s=5.0)
    s.on_words([w("blabla", 0.0, 30.5)])
    assert s.should_finalize(31.0) == "max_length"


# ---------------------------------------------------------------- glossary
def test_glossary_protect_restore():
    g = Glossary({"LoRaWAN": {"eng_Latn": "LoRaWAN"}, "MKR WAN 1310": {"eng_Latn": "MKR WAN 1310"}})
    text = "Wir nutzen den MKR WAN 1310 mit LoRaWAN."
    protected, rmap = g.protect(text)
    assert "MKR WAN 1310" not in protected
    assert "LoRaWAN" not in protected
    restored = g.restore(protected, rmap, "eng_Latn")
    assert restored == text


def test_glossary_longest_first():
    g = Glossary({"MKR": {"eng_Latn": "MKR"}, "MKR WAN": {"eng_Latn": "MKR WAN"}})
    protected, rmap = g.protect("Das MKR WAN Board")
    assert "⟦G" in protected
    assert g.restore(protected, rmap, "eng_Latn") == "Das MKR WAN Board"


def test_glossary_case_insensitive():
    g = Glossary({"Arduino": {"eng_Latn": "Arduino"}})
    protected, rmap = g.protect("das ARDUINO board")
    assert "arduino" not in protected.lower()
    assert g.restore(protected, rmap, "eng_Latn") == "das Arduino board"


# ---------------------------------------------------------------- subtitles
def test_timestamp_format():
    assert _ts(0) == "00:00:00,000"
    assert _ts(3661.5) == "01:01:01,500"


def test_subtitle_state_final_and_srt(tmp_path):
    subs = SubtitleState(targets=["eng_Latn"], out_dir=str(tmp_path))
    line = subs.add_final(1.0, 3.5, "Hallo Welt.", "sentence", {"eng_Latn": "Hello world."})
    assert line.index == 1
    srt = (tmp_path / "livetranslate.srt").read_text(encoding="utf-8")
    assert "00:00:01,000 --> 00:00:03,500" in srt
    assert "Hallo Welt." in srt
    srt_en = (tmp_path / "livetranslate.eng_Latn.srt").read_text(encoding="utf-8")
    assert "Hello world." in srt_en


def test_subtitle_state_live_flow(tmp_path, capsys):
    subs = SubtitleState(targets=["eng_Latn"], out_dir=str(tmp_path), jsonl_log=False)
    subs.set_live(["Hallo"], 0.0, end_s=0.5)
    subs.update_live_translation("eng_Latn", "Hello")
    subs.clear_live()
    subs.add_final(0.0, 1.0, "Hallo.", "pause", {"eng_Latn": "Hello."})
    import json
    # jsonl disabled -> only SRTs exist
    assert not (tmp_path / "transcript.jsonl").exists()


def test_live_srt_grows_and_clears(tmp_path):
    subs = SubtitleState(targets=[], out_dir=str(tmp_path), srt_source=False,
                         srt_targets=False, jsonl_log=False)
    # growing partial line appears as the last SRT entry
    subs.set_live(["Heute"], 0.0, end_s=0.3)
    body = (tmp_path / "livetranslate.live.srt").read_text(encoding="utf-8")
    assert "Heute" in body and "00:00:00,000 --> 00:00:00,300" in body
    subs.set_live(["Heute", "zeige"], 0.0, end_s=0.7)
    body = (tmp_path / "livetranslate.live.srt").read_text(encoding="utf-8")
    assert "Heute zeige" in body
    # finalize: partial line disappears, final takes its place
    subs.clear_live()
    subs.add_final(0.0, 1.0, "Heute zeige ich.", "sentence", {})
    body = (tmp_path / "livetranslate.live.srt").read_text(encoding="utf-8")
    assert "Heute zeige ich." in body
    assert "Heute zeige\n" not in body  # partial line is gone
    assert body.lstrip().startswith("1\n")  # exactly one entry


def test_jsonl_log(tmp_path):
    subs = SubtitleState(targets=[], out_dir=str(tmp_path), srt_source=False, srt_targets=False)
    subs.set_live(["eins"], 0.0)
    subs.log_partial("eins", {}, 0.5)
    subs.add_final(0.0, 0.5, "eins.", "pause", {})
    import json
    rows = [json.loads(l) for l in (tmp_path / "transcript.jsonl").read_text().splitlines()]
    assert [r["type"] for r in rows] == ["partial", "final"]
