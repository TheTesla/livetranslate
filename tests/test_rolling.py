"""Gleitende Fenster: kein Wort doppelt oder verloren, auch bei schwankenden Zeiten."""

import difflib
import random
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from livetranslate.asr.rolling import RollingCommit, RollingStreamer, join_index, missing_part  # noqa: E402
from livetranslate.asr.seek_stream import SR, TimedWord  # noqa: E402


def talk(n, seed):
    """Wörter aus kleinem Vorrat, also mit vielen Wiederholungen."""
    r, t, out = random.Random(seed), 0.0, []
    for _ in range(n):
        d = r.uniform(0.15, 0.5)
        out.append(TimedWord(r.choice("die der und ist nicht so ja Energie Wind Sonne".split()), t, t + d))
        t += d + r.choice([0, 0, 0.05, 0.6])
    return out


def test_words_once_despite_measured_time_jitter():
    """Höchstens 1 Fehler je 10.000 Wörter: springt ein kurzes, direkt wiederholtes Wort um
    seine eigene Länge ("nicht nicht"), ist nicht entscheidbar, welches gemeint ist."""
    wrong = total = 0
    for seed in range(100):
        truth, r, rc = talk(300, seed), random.Random(seed), RollingCommit(1.0)
        now = 1.0
        while now < truth[-1].end + 1:
            # Gemessen zwischen echten Cohere-Fenstern: 95 % unter 0,04 s, 99 % unter 0,21 s.
            window = []
            for w in truth:
                if w.start >= now - 14 and w.end <= now:
                    shift = r.uniform(-0.04, 0.04) if r.random() > 0.02 else r.uniform(-0.2, 0.2)
                    window.append(TimedWord(w.text, w.start + shift, w.end + shift))
            rc.add(window, now)
            now += 1.0
        rc.add(window, now, final=True)
        a, b = [w.text for w in truth], [w.text for w in rc.words]
        same = sum(m.size for m in difflib.SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks())
        wrong += max(len(a), len(b)) - same
        total += len(a)
    assert wrong <= total / 10_000, f"{wrong} von {total}"


def test_changed_word_at_the_seam_is_not_repeated():
    done = [TimedWord("in", 0, .2), TimedWord("Weil", .2, .5), TimedWord("Wilderstadt", .5, 1)]
    new = [TimedWord("in", 0, .2), TimedWord("Weil", .2, .5), TimedWord("Filderstadt", .5, 1),
           TimedWord("genau", 1.1, 1.4)]
    assert join_index(done, new) == 3


def test_last_word_before_a_pause_may_jump_in_time():
    done = [TimedWord("und", 564.5, 564.7), TimedWord("Jungen.", 564.7, 565.1)]
    new = [TimedWord("und", 564.5, 564.7), TimedWord("Jungen.", 567.15, 567.35), TimedWord("Über", 571, 571.4)]
    assert join_index(done, new) == 2


def test_real_repetition_is_kept():
    done = [TimedWord("ja", 0, .3), TimedWord("ja", .4, .7)]
    assert join_index(done, done + [TimedWord("ja", .8, 1.1), TimedWord("gut", 1.2, 1.5)]) == 2


def test_compound_is_completed_not_repeated():
    last = TimedWord("Cheops", 226.39, 226.78)
    assert missing_part(last, TimedWord("Cheops-Pyramide", 226.38, 227.48)).text == "Pyramide"
    assert missing_part(last, TimedWord("Cheops.", 226.38, 226.9)) is None
    assert missing_part(last, TimedWord("eine", 227.8, 228)).text == "eine"


def test_streamer_is_complete_and_never_changes_finished_text_even_with_backlog():
    def decode(audio):          # ein Wort je volle Sekunde, benannt nach dem Sample-Wert
        return [TimedWord(f"w{int(audio[i])}", i / SR + 0.1, i / SR + 0.8)
                for i in range(len(audio)) if i % 400 == 0 and i + 0.8 * SR <= len(audio)
                and audio[i] % 1 == 0 and (i == 0 or audio[i - 1] != audio[i])]
    audio = np.repeat(np.arange(60, dtype=np.float32), SR)
    st, before = RollingStreamer(decode), []
    for k, i in enumerate(range(0, len(audio), SR)):
        st.add_chunk(audio[i:i + SR], preview=k % 11 < 3)       # Rückstand: 8 von 11 Takten
        assert st.words[:len(before)] == before
        before = list(st.words)
    st.flush()
    assert [w.text for w in st.words] == [f"w{k}" for k in range(60)]


def test_rolling_streamer_offers_everything_the_live_loop_uses():
    source = (Path(__file__).resolve().parents[1] / "livetranslate.py").read_text()
    used = set(re.findall(r"\bstreamer\.(\w+)", source))
    st = RollingStreamer(lambda audio: [])
    assert used and not [name for name in used if not hasattr(st, name)]
