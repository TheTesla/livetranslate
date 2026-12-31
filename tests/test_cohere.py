import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from livetranslate.asr.cohere_step import CohereStep, quiet_cut
from livetranslate.asr.seek_stream import HOP, SR, SeekStreamer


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


class Looping:
    """Sitzung, die sich in jedem Stück über `limit_s` Sekunden verfängt, wie bei gedehntem Gesang."""
    def __init__(self, limit_s):
        self.limit, self.sizes = limit_s * SR, []

    def run(self, part, **options):
        from transcribe_cpp import OutputTruncated
        self.sizes.append(len(part))
        if len(part) > self.limit:
            raise OutputTruncated("decode hit the cap")
        word = type("W", (), {"text": f"w{len(self.sizes)}", "t0_ms": 0, "t1_ms": 1000 * len(part) / SR})
        return type("R", (), {"words": [word]})


def looping_step(limit_s):
    session = Looping(limit_s)
    model = type("M", (), {"session": lambda self, n_threads: session})()
    return CohereStep(model), session


def test_endless_repetition_is_split_instead_of_ending_the_recording():
    step, _ = looping_step(4)
    audio = np.random.default_rng(1).normal(0, 0.1, 10 * SR).astype(np.float32)
    words = step.decode(audio)
    assert len(words) >= 3
    assert words[0].start == 0 and abs(words[-1].end - 10) < 0.01
    assert all(abs(a.end - b.start) < 0.01 for a, b in zip(words, words[1:]))     # lückenlos, richtige Zeiten


def test_hopeless_audio_gives_no_words_but_no_error():
    step, session = looping_step(0)
    assert step.decode(np.full(6 * SR, 0.1, np.float32)) == []
    assert len(session.sizes) < 30


def test_graphics_card_is_chosen_dedicated_first_then_integrated(monkeypatch, tmp_path):
    import pytest
    import transcribe_cpp

    from livetranslate.asr.cohere_step import load_cohere
    (tmp_path / "m").touch()
    monkeypatch.setattr(transcribe_cpp, "Model", lambda path, **kw: kw)
    igpu, gpu = SimpleNamespace(device_type="igpu"), SimpleNamespace(device_type="gpu")
    for found, want in (([igpu, gpu], gpu), ([igpu], igpu)):
        monkeypatch.setattr(transcribe_cpp, "backends", lambda found=found: found)
        assert load_cohere("cuda", str(tmp_path / "m")) == {"device": want}
    monkeypatch.setattr(transcribe_cpp, "backends", lambda: [])
    with pytest.raises(RuntimeError, match="Prozessor"):
        load_cohere("cuda", str(tmp_path / "m"))


def test_full_graphics_memory_is_explained(monkeypatch, tmp_path):
    import pytest
    import transcribe_cpp

    from livetranslate.asr.cohere_step import load_cohere
    (tmp_path / "m").touch()

    def full(path, **kw):
        raise transcribe_cpp.TranscribeError("loading model: out of memory (status 7)")
    monkeypatch.setattr(transcribe_cpp, "Model", full)
    monkeypatch.setattr(transcribe_cpp, "backends", lambda: [SimpleNamespace(device_type="gpu")])
    with pytest.raises(RuntimeError, match="Speicher der Grafikkarte"):
        load_cohere("cuda", str(tmp_path / "m"))


def test_library_chatter_stays_out_of_the_terminal(capfd):
    from livetranslate.asr import cohere_step
    cohere_step._quiet_library()
    import transcribe_cpp
    transcribe_cpp._log_thunk(1, b"sched buffer CPU\n", None)
    transcribe_cpp._log_thunk(3, b"device lost\n", None)
    err = capfd.readouterr().err
    assert "sched buffer" not in err and "device lost" in err


def test_auto_leaves_the_language_to_the_model():
    asked = []

    class Model:
        def session(self, n_threads):
            class S:
                def run(self, audio, language, timestamps):
                    asked.append(language)
                    from types import SimpleNamespace
                    return SimpleNamespace(words=[])
            return S()
    for language in ("auto", "de"):
        CohereStep(Model(), language).decode(np.full(16000, 0.1, np.float32))
    assert asked == [None, "de"]
