import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from livetranslate.asr.fuse import Fusion, FWord, clean, fuse_all  # noqa: E402


def ws(text, t0=0.0, prob=0.9, gap=0.4):
    return [FWord(w, t0 + i * gap, t0 + i * gap + 0.3, prob) for i, w in enumerate(text.split())]


def txt(words):
    return " ".join(w.text for w in words)


def test_majority_corrects_each_model():
    r = "Das ist der Fluch der Ressourcen und das wissen alle"
    a, b, c = (r.replace("Fluch", "Flug"), r.replace("wissen", "Kissen"), r.replace("alle", "Halle"))
    assert txt(fuse_all([ws(a), ws(b), ws(c)], [1, 1, 1])) == r


def test_two_models_use_confidence():
    a, b = ws("wir reden über den Fluch heute Abend hier"), ws("wir reden über den Flug heute Abend hier")
    a[4], b[4] = FWord("Fluch", 1.6, 1.9, 0.95), FWord("Flug", 1.6, 1.9, 0.3)
    assert "Fluch" in txt(fuse_all([a, b], [1, 1])) and "Fluch" in txt(fuse_all([b, a], [1, 1]))


def test_loop_and_foreign_script_removed():
    loop = ws("Ja gut " + "und das hat sich geändert " * 10 + "also weiter 我觉得 so")
    assert txt(clean(loop)) == "Ja gut und das hat sich geändert also weiter so"


def test_subtitle_credits_removed():
    assert txt(clean(ws("Vielen Dank. Untertitelung des ZDF, 2020"))) == "Vielen Dank."
    assert txt(clean(ws("Ende. Untertitel der Amara.org-Community"))) == "Ende."
    s = "Die Untertitelung des Films war gut"
    assert txt(clean(ws(s))) == s


def test_normal_repetition_stays():
    s = "ja ja ja das ist so das ist so"
    assert txt(clean(ws(s))) == s


def test_no_mixed_phrase():
    a = ws("er hat das zurecht vielleicht gesagt und dann ging er", prob=0.6)
    b = ws("er hat das zu Recht gesagt und dann ging er", prob=0.9)
    assert txt(fuse_all([a, b], [1, 1])) == "er hat das zu Recht gesagt und dann ging er"


def test_agreeing_long_text_exact_and_incremental():
    s = " ".join(f"wort{i}" for i in range(900))
    m = [ws(s), ws(s, 0.2), ws(s, -0.1)]
    assert txt(fuse_all(m, [1, 1, 1])) == s


def test_live_is_append_only_and_does_not_depend_on_order():
    s = " ".join(f"wort{i}" for i in range(300))
    a, b = ws(s), ws(s, 0.15)
    f, prefix = Fusion([1, 1]), []
    for t in range(0, 125, 5):
        f.add(0, [w for w in a if t <= w.mid < t + 5], t + 5)
        if t >= 20:
            f.add(1, [w for w in b if t - 20 <= w.mid < t - 15], t - 15)
        assert f.words[:len(prefix)] == prefix
        prefix = list(f.words)
    f.add(1, [w for w in b if w.mid >= 105], 125)
    f.flush()
    assert f.text == s


def test_stalled_model_does_not_block():
    s = " ".join(f"wort{i}" for i in range(500))
    f = Fusion([1, 1], max_wait_s=30)
    a = ws(s)
    for t in range(0, 200, 10):
        f.add(0, [w for w in a if t <= w.mid < t + 10], t + 10)
    assert len(f.words) > 200
    f.flush()
    assert f.text == s


def test_model_spec():
    import pytest
    from livetranslate.asr.fuse import ModelSpec
    assert ModelSpec.parse("medium@cpu:b1:w0.8") == ModelSpec("medium", "cpu", "int8", 1, 0.8)
    assert ModelSpec.parse("large-v3:float16").compute == "float16"
    for bad in ("x@gpu", "x:quatsch", "@cpu"):
        with pytest.raises(ValueError):
            ModelSpec.parse(bad)


def test_worker_reports_words_and_survives_errors():
    import queue

    import numpy as np
    from livetranslate.asr.fuse import FusionWorker
    from livetranslate.asr.seek_stream import SeekStreamer, TimedWord

    def step(pre, audio, post):
        return [TimedWord("ja", 0.1, 0.5, 0.7)], len(audio) / 16000
    out = queue.Queue()
    w = FusionWorker(1, SeekStreamer(step, 1.0), out)
    w.start()
    w.chunks.put(np.zeros(40000, np.float32))
    w.chunks.put(None)
    w.join(5)
    got = [out.get() for _ in range(2)]
    assert w.error is None and got[-1][2] == 2.5 and got[0][1][0].prob == 0.7

    bad = FusionWorker(1, SeekStreamer(lambda *a: 1 / 0, 1.0), out)
    bad.start()
    bad.chunks.put(np.zeros(40000, np.float32))
    bad.join(5)
    assert isinstance(bad.error, ZeroDivisionError)


def test_estimated_word_times_do_not_duplicate_sentences():
    """Modell ohne echte Wortzeiten: bis zu 4 s daneben."""
    import math
    s = " ".join(f"wort{i}" for i in range(300))
    a = ws(s)
    b = [FWord(w.text, w.start + 4 * math.sin(i / 25), w.end + 4 * math.sin(i / 25)) for i, w in enumerate(a)]
    b.sort(key=lambda w: w.start)
    assert [w.text for w in b] == s.split(), "Testdaten nicht monoton"
    assert txt(fuse_all([a, b], [1, 1])) == s and txt(fuse_all([a, b, a], [1.5, 1, 1])) == s
