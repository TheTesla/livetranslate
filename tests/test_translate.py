import pytest

from livetranslate import translate
from livetranslate.translate.nllb import NllbTranslator


def test_unknown_pair_names_available_languages():
    with pytest.raises(ValueError, match="en, es, fr, it"):
        translate.create("opus", "de", ["xx"])


def test_unknown_translator_names_the_choices():
    with pytest.raises(ValueError, match="opus"):
        translate.create("gibtsnicht", "de", ["en"])


class FakeOpus:
    def __init__(self, target):
        self.target = target

    def __call__(self, text):
        return f"{self.target}:{text}"


@pytest.fixture
def opus():
    t = translate.create("opus", "de", ["en", "es"])
    t._models = {"en": FakeOpus("en"), "es": FakeOpus("es")}
    return t


def test_targets_keep_order(opus):
    assert opus.translate("Hallo Welt", ["es", "en"]) == ["es:Hallo Welt", "en:Hallo Welt"]


def test_empty_text_stays_empty(opus):
    assert opus.translate("  ", ["en", "es"]) == ["", ""]


def test_nllb_marks_the_source_language():
    """Früher ging src_lang verloren, und deutscher Text war als Englisch markiert."""
    from types import SimpleNamespace
    seen = []

    class Tok:
        src_lang = "eng_Latn"
        def encode(self, text): return [self.src_lang, *text.split()]
        def convert_ids_to_tokens(self, ids): return ids
        def convert_tokens_to_ids(self, tokens): return tokens
        def decode(self, ids, **kw): return " ".join(ids)

    class Model:
        def translate_batch(self, batch, target_prefix, **kw):
            seen.extend(batch)
            return [SimpleNamespace(hypotheses=[[p[0], "ok", p[0][:3]]]) for p in target_prefix]

    mt = NllbTranslator("de", ["en", "es"])
    mt._translator, mt._tokenizer = Model(), Tok()
    assert mt.translate("Guten Tag", ["en", "es"]) == ["ok eng", "ok spa"]
    assert [s[0] for s in seen] == ["deu_Latn", "deu_Latn"]


def test_hymt_asks_the_local_server_once_per_language(monkeypatch):
    t = translate.create("hy-mt3", "de", ["en", "es"])
    asked = []
    monkeypatch.setattr(t, "_post", lambda path, body: asked.append(body["prompt"]) or {"response": " ok "})
    assert t.translate("Und das ist der Hammer.", ["en", "es"]) == ["ok", "ok"]
    assert "into English" in asked[0] and "into Spanish" in asked[1]
    assert all("Und das ist der Hammer." in a for a in asked)


@pytest.mark.real_models
def test_opus_does_not_invent_a_sentence():
    """NLLB machte daraus "The Commission has already taken a number of steps …"."""
    t = translate.create("opus", "de", ["en"])
    out, = t.translate("wo diese Frage durchaus weiterhin umstritten ist.", ["en"])
    assert "question" in out and "Commission" not in out
