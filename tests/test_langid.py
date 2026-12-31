import pytest

from livetranslate import langid


@pytest.fixture
def detect():
    pytest.importorskip("py3langid")
    return langid.Detector()


def test_languages_alternate_from_sentence_to_sentence(detect):
    talk = ["Guten Morgen, wir beginnen heute mit dem Wetter.", "Thank you for coming, it is a pleasure to be here.",
            "Hoy queremos hablar del tiempo y del próximo tren.", "Nous sommes très heureux de vous voir."]
    assert [detect(t) for t in talk] == ["de", "en", "es", "fr"]


def test_unclear_short_sentence_keeps_the_language_before(detect):
    assert detect("Buenos días a todos, muchas gracias por venir.") == "es"
    assert detect("No.") == "es" and detect("OK.") == "es" and detect("1984") == "es"
    assert detect("Vielen Dank, das war sehr schön.") == "de"
    assert detect("OK.") == "de"


def test_a_talk_starts_in_german_if_nothing_is_clear(detect):
    assert detect("OK.") == "de"


def test_missing_package_says_what_to_install(monkeypatch):
    import sys

    from livetranslate.extras import MissingExtra
    monkeypatch.setitem(sys.modules, "py3langid", None)
    monkeypatch.setitem(sys.modules, "py3langid.langid", None)
    with pytest.raises(MissingExtra, match="translate"):
        langid.Detector()
