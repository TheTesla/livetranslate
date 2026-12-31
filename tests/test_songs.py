import random

import pytest

from livetranslate.asr.seek_stream import TimedWord
from livetranslate.plugins.songs.follower import Follower
from livetranslate.plugins.songs.lyrics import parse

SONG = """Titel: Drei Sprachen

[Strophe 1]
Morgens steigt die Sonne langsam über unsre Stadt
und die alten Straßen glänzen, weil es Regen hat

[Refrain]
Sing with me until the morning, sing it loud and clear
every voice will find an answer, every heart will hear

[Strophe 2]
Por la noche canta el río cuentos de la mar
y la luna va contando quién va a regresar

[Refrain]

[Strophe 3]
Abends sitzen wir am Feuer, keiner geht nach Haus
und die letzten Lieder tragen uns ins Dunkel raus

[Refrain]
"""


def singing(song, order=None, keep=1.0, seed=1, pace=0.5, noise=()):
    """Gesungene Wörter mit Zeit und wahrer Zeile, in der Reihenfolge der Strophen `order`."""
    rnd, t, out, line = random.Random(seed), 0.0, [], 0
    starts = []
    for s in song.stanzas:
        starts.append(line)
        line += len(s.lines)
    for i in order if order is not None else range(len(song.stanzas)):
        for k, text in enumerate(song.stanzas[i].lines):
            for w in text.split():
                word = rnd.choice(noise) if noise and rnd.random() < 0.15 else w
                if rnd.random() < keep:
                    out.append((TimedWord(word, t, t + pace * 0.8), starts[i] + k))
                t += pace
    return out, t


def follow(follower, sung, end, window=6.0, step=1.0):
    """Anteil der Takte, in denen die angezeigte Zeile stimmt (am Zeilenende gilt auch die nächste)."""
    good = total = 0
    now = step
    while now <= end:
        heard = [w for w, _ in sung if now - window <= w.start and w.end <= now]
        follower.hear(heard)
        true = [line for w, line in sung if w.end <= now]
        if true:
            total += 1
            good += follower.line in (true[-1], true[-1] + 1)
        now += step
    return good / total


def test_blank_line_splits_stanzas():
    s = parse("Titel: A\n\neins\nzwei\n\n\n\ndrei\n")
    assert s.title == "A" and [x.lines for x in s.stanzas] == [["eins", "zwei"], ["drei"]]


def test_title_is_first_line_without_label():
    s = parse("Stille Nacht\n\neins zwei")
    assert (s.title, len(s.stanzas)) == ("Stille Nacht", 1)
    assert parse("eins\nzwei").title == "eins" and parse("eins\nzwei").stanzas[0].lines == ["eins", "zwei"]


def test_empty_named_chorus_repeats_first_one():
    s = parse(SONG)
    assert [x.name for x in s.stanzas] == ["Strophe 1", "Refrain", "Strophe 2", "Refrain", "Strophe 3", "Refrain"]
    assert s.stanzas[1].lines == s.stanzas[3].lines == s.stanzas[5].lines


def test_unknown_empty_name_is_explained():
    with pytest.raises(ValueError, match="Bridge"):
        parse("A\n\neins\n\n[Bridge]\n")
    with pytest.raises(ValueError, match="Text"):
        parse("  \n")


def test_language_is_guessed_per_stanza():
    assert [x.lang for x in parse(SONG).stanzas] == ["de", "en", "es", "en", "de", "en"]
    assert parse("A\n\n[Vers|es]\nHalleluja").stanzas[0].lang == "es"


def test_follows_song_in_three_languages():
    song = parse(SONG)
    assert follow(Follower(song), *singing(song)) > 0.95


@pytest.mark.parametrize("seed", range(5))
def test_half_of_the_words_missing(seed):
    song = parse(SONG)
    assert follow(Follower(song), *singing(song, keep=0.5, seed=seed)) > 0.8


@pytest.mark.parametrize("seed", range(3))
def test_wrong_words_in_between(seed):
    song = parse(SONG)
    assert follow(Follower(song), *singing(song, seed=seed, noise=["oh", "die", "the", "la", "Wagen"])) > 0.9


def test_repeated_chorus_takes_the_next_one():
    song = parse(SONG)
    f = Follower(song)
    sung, end = singing(song, order=[0, 1, 2, 3])
    follow(f, sung, end)
    assert f.line in (7, 8)         # Ende des zweiten Refrains oder schon Strophe 3


def test_repeated_line_counts_each_time():
    song = parse("A\n\nHalleluja\nHalleluja\nHalleluja\nHalleluja\n\nNun ist es genug")
    f = Follower(song)
    seen = []
    for n in range(1, 5):
        f.hear([TimedWord("Halleluja", 3.0 * k, 3.0 * k + 2) for k in range(max(0, n - 2), n)])
        seen.append(f.line)
    assert seen == [1, 2, 3, 4]


def test_unrelated_speech_does_not_move():
    song = parse(SONG)
    f = Follower(song)
    f.goto(4)
    text = "Willkommen zu unserem Abend heute und danke dass ihr alle da seid we are glad to see you muchas gracias"
    words = [TimedWord(w, i * 0.4, i * 0.4 + 0.3) for i, w in enumerate(text.split())]
    for k in range(2, len(words) + 1):
        f.hear(words[max(0, k - 12):k])
    assert f.line == 4


def test_jump_back_needs_several_words():
    song = parse(SONG)
    f = Follower(song)
    sung, end = singing(song, order=[0, 1, 2])
    follow(f, sung, end)
    before = f.line
    f.hear([TimedWord("Sonne", end + 1, end + 2)])
    assert f.line == before
    again = [TimedWord(w, end + 3 + i, end + 3.5 + i) for i, w in enumerate("Morgens steigt die Sonne langsam".split())]
    f.hear(again)
    assert f.line == 0


def test_manual_move_wins_over_hearing():
    song = parse(SONG)
    f = Follower(song)
    sung, end = singing(song, order=[0])
    follow(f, sung, end)
    f.goto(8)
    f.hear([w for w, _ in sung][-10:])                                  # alte Wörter noch im Fenster
    assert f.line == 8
    follow(f, [(TimedWord(w.text, w.start + end, w.end + end), n) for w, n in sung], 2 * end)
    assert f.line == 8                                                  # es wird weiter Strophe 1 gesungen
    new = [TimedWord(w, 2 * end + i, 2 * end + i + .5) for i, w in enumerate("Abends sitzen wir am Feuer keiner geht".split())]
    f.hear(new)
    assert f.line == 8 and f.move(1) == 9 and f.move(-100) == 0 and f.move(1000) == 11


def test_automatic_off_ignores_singing():
    song = parse(SONG)
    f = Follower(song)
    f.auto = False
    follow(f, *singing(song))
    assert f.line == 0


def test_skipped_stanza_is_found_again():
    song = parse(SONG)
    assert follow(Follower(song), *singing(song, order=[0, 1, 4, 5])) > 0.85


def test_stretched_and_misspelled_singing():
    song = parse("A\n\nAmazing grace how sweet the sound\nthat saved a wretch like me")
    f = Follower(song)
    f.hear([TimedWord(w, i, i + .5) for i, w in enumerate("Amaaazing graze how sweeet the".split())])
    assert f.line == 0
    f.hear([TimedWord(w, i + 5, i + 5.5) for i, w in enumerate("sount that safed a".split())])
    assert f.line == 1


def test_unrelated_speech_does_not_move_even_after_singing():
    song = parse(SONG)
    f = Follower(song)
    sung, end = singing(song, order=[0, 1])
    follow(f, sung, end)
    before = f.line
    text = ("Vielen Dank das war sehr schön und nun kommen wir zu der Ansage für die nächste Woche am Montag "
            "ist um acht Uhr Probe und am Mittwoch gehen wir ins Kino wer mit will sagt es bitte mir ") * 4
    words = [TimedWord(w, end + i * 0.4, end + i * 0.4 + 0.3) for i, w in enumerate(text.split())]
    for k in range(2, len(words) + 1, 2):
        f.hear(words[max(0, k - 12):k])
    assert f.line == before


def test_words_revised_in_the_next_window_count_once():
    song = parse("A\n\nHalleluja\nHalleluja\nHalleluja\nHalleluja")
    f = Follower(song)
    f.hear([TimedWord("Halle", 0, 1)])
    f.hear([TimedWord("Halleluja", 0, 2)])
    f.hear([TimedWord("Halleluja", 0.05, 2.05)])
    assert f.line == 1
