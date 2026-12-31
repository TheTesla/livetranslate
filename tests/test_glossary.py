import json

import pytest

from livetranslate.asr.seek_stream import TimedWord
from livetranslate.glossary import Entry, Glossary, GlossaryTranslator


def words(text):
    return [TimedWord(w, i, i + 0.5, 0.9) for i, w in enumerate(text.split())]


def texts(ws):
    return [w.text for w in ws]


LORA = Entry("LoRaWAN", ("Lora WAN", "Lohra-Wahn"), {"en": "LoRaWAN", "es": "red LoRa"})


def test_heard_variant_of_two_words_becomes_one_word_with_joined_time():
    out = Glossary([LORA]).correct(words("Das Lora WAN, sagt er"))
    assert texts(out) == ["Das", "LoRaWAN,", "sagt", "er"]
    assert (out[1].start, out[1].end) == (1, 2.5)


def test_only_whole_words():
    g = Glossary([Entry("Rat", ("Rad",))])
    assert texts(g.correct(words("Fahrrad Rad Radweg"))) == ["Fahrrad", "Rat", "Radweg"]


def test_empty_glossary_returns_same_words():
    ws = words("a b c")
    assert Glossary([]).correct(ws) is ws


def test_variant_ignores_case_and_keeps_quotes():
    assert texts(Glossary([LORA]).correct(words('das "lohra-wahn".'))) == ["das", '"LoRaWAN".']


class Fake:
    """Übersetzt nicht, zeigt aber, was beim Modell ankommt."""
    placeholder = "XG{}"

    def __init__(self, change=lambda s: s):
        self.change, self.seen = change, []

    def load(self):
        pass

    def translate(self, text, source, targets):
        self.seen.append(text)
        return [self.change(text) for _ in targets]


def run(entries, text, targets=("en",), change=lambda s: s):
    warned = []
    fake = Fake(change)
    return GlossaryTranslator(fake, Glossary(entries), warned.append).translate(text, "de", list(targets)), fake.seen, warned


def test_term_is_hidden_from_the_model_and_gets_its_translation():
    out, seen, warned = run([LORA], "Wir nutzen LoRaWAN hier.", ("en", "es"))
    assert out == ["Wir nutzen LoRaWAN hier.", "Wir nutzen red LoRa hier."]
    assert seen == ["Wir nutzen XG0 hier."] and warned == []


def test_longest_term_wins():
    out, _, _ = run([Entry("Lora", (), {"en": "Laura"}), Entry("Lora Gateway", (), {"en": "gateway"})], "Das Lora Gateway")
    assert out == ["Das gateway"]


def test_regex_characters_in_term():
    out, _, _ = run([Entry("C++", (), {"en": "C++"})], "Ich mag C++, sehr")
    assert out == ["Ich mag C++, sehr"]


def test_missing_translation_keeps_term():
    out, _, _ = run([Entry("Grundbuch", (), {"en": ""})], "Das Grundbuch", ("en", "es"))
    assert out == ["Das Grundbuch", "Das Grundbuch"]


def test_same_term_twice_in_a_sentence():
    out, seen, warned = run([LORA], "LoRaWAN ist LoRaWAN", ("es",))
    assert out == ["red LoRa ist red LoRa"] and warned == []


def test_eleven_terms_do_not_mix_up():
    es = [Entry(f"wort{chr(97 + i)}", (), {"en": f"w{i}!"}) for i in range(11)]
    out, _, _ = run(es, " ".join(e.term for e in es))
    assert out == [" ".join(f"w{i}!" for i in range(11))]


def test_lost_placeholder_retries_without_glossary_and_warns():
    out, seen, warned = run([LORA], "Wir nutzen LoRaWAN", change=lambda s: s.replace("XG0", "G0"))
    assert out == ["Wir nutzen LoRaWAN"]
    assert len(warned) == 1 and "LoRaWAN" in warned[0]


def test_text_that_already_contains_XG0():
    out, _, warned = run([LORA], "XG0 und LoRaWAN", ("es",))
    assert out == ["XG0 und red LoRa"] and warned == []


def test_old_flores_format_is_read(tmp_path):
    p = tmp_path / "g.json"
    p.write_text(json.dumps({"_comment": "x", "glossary": {"Arduino": {"eng_Latn": "Arduino", "spa_Latn": "Ardu"}}}))
    assert Glossary.load(p).entries == [Entry("Arduino", (), {"en": "Arduino", "es": "Ardu"})]


def test_save_and_load(tmp_path):
    p = tmp_path / "neu" / "g.json"
    Glossary([LORA]).save(p)
    assert Glossary.load(p).entries == [LORA]
    assert [f.name for f in p.parent.iterdir()] == ["g.json"]


def test_missing_file_is_an_empty_glossary_but_a_broken_one_is_an_error(tmp_path):
    assert Glossary.load(tmp_path / "nix.json").entries == []
    (tmp_path / "k.json").write_text("{")
    with pytest.raises(ValueError, match="k.json"):
        Glossary.load(tmp_path / "k.json")


def test_csv_round_trip():
    es = [LORA, Entry("a,b", (), {"en": 'x"y'})]
    text = Glossary(es).to_csv()
    assert text.splitlines()[0] == "Begriff,Hörvarianten,en,es"
    assert Glossary.from_csv(text).entries == es


def test_csv_from_german_excel():
    text = "\ufeffBegriff;Hörvarianten;en\r\nLoRaWAN;Lora WAN | Lohra-Wahn;LoRaWAN\r\n;;\r\n"
    assert Glossary.from_csv(text).entries == [Entry("LoRaWAN", ("Lora WAN", "Lohra-Wahn"), {"en": "LoRaWAN"})]


def test_duplicate_or_empty_terms_are_rejected():
    with pytest.raises(ValueError, match="doppelt"):
        Glossary([Entry("A"), Entry("a")])
    with pytest.raises(ValueError, match="leer"):
        Glossary([Entry(" ")])


def test_variant_split_over_two_deliveries_is_still_found():
    """Live kommen Wörter in Schüben. Fertiger Text darf nicht nachträglich geändert werden."""
    c = Glossary([LORA]).corrector()
    a, b, d = words("Das Lora WAN"), words("ist gut Lora"), words("ist")
    assert texts(c.add(a[:2])) == ["Das"]
    assert texts(c.add(a[2:])) == ["LoRaWAN"]
    assert texts(c.add(b)) == ["ist", "gut"]
    assert texts(c.add(d)) == ["Lora", "ist"]
    assert texts(c.add(words("Lora"), final=True)) == ["Lora"]


def test_nothing_is_held_back_without_reason():
    assert texts(Glossary([Entry("Rat", ("Rad",))]).corrector().add(words("ein Rad"))) == ["ein", "Rat"]
