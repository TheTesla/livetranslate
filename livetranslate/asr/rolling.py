"""rolling.py — schnell endgültiger Text aus gleitenden Fenstern mit Vorgeschichte (Prototyp).

Jedes Fenster enthält viele Sekunden Vorgeschichte und nur `look_s` Zukunft. Endgültig wird,
was mindestens look_s zurückliegt. Der Anschluss an den fertigen Text wird über die letzten
Wörter (Text und Zeit) gesucht, denn Wortzeiten allein springen zwischen Fenstern um bis zu
einige Zehntelsekunden: genau dort gingen früher Wörter verloren oder kamen doppelt.
Fertiger Text wird nie geändert.
"""

from __future__ import annotations

import re

import numpy as np

from livetranslate.asr.seek_stream import SR, TimedWord

TAIL = 8                # so viele fertige Wörter suchen den Anschluss
NEAR_S = 1.5            # verschiedene Wörter: weiter auseinander nie dieselbe Stelle
SAME_S = 4.0            # gleiches Wort: vor Pausen springt seine Zeit um mehrere Sekunden


def _key(text: str) -> str:
    return re.sub(r"[\W_]+", "", text.lower())


def join_index(done: list[TimedWord], new: list[TimedWord]) -> int:
    """Index des ersten Wortes in `new`, das noch nicht in `done` steht."""
    if not done or not new:
        return 0
    tail = [w for w in done[-TAIL:] if w.end > new[0].start - 0.2]
    if not tail:
        return 0
    # Halbglobale Zuordnung: ganzes tail gegen einen Anfang von new; freier Einstieg in new.
    cost = [[0.0] * (len(new) + 1) for _ in range(len(tail) + 1)]
    for i, a in enumerate(tail, 1):
        cost[i][0] = i
        for j, b in enumerate(new, 1):
            shift = abs((a.start + a.end) / 2 - (b.start + b.end) / 2)
            if _key(a.text) == _key(b.text) and shift <= SAME_S:
                pair = 0.2 * min(shift, 1.5)
            else:
                pair = 0.9 + 0.2 * shift if shift <= NEAR_S else 9.0
            cost[i][j] = min(cost[i - 1][j - 1] + pair, cost[i - 1][j] + 1, cost[i][j - 1] + 1)
    end = done[-1].end
    # Bei fast gleichen Kosten entscheidet die Zeit am Schnitt.
    return min(range(len(new) + 1), key=lambda j: cost[-1][j] + 0.3 * min(1.5, abs(
        (new[j - 1].end if j else new[0].start) - end)))


def missing_part(last: TimedWord, first: TimedWord) -> TimedWord | None:
    """"Cheops" ist fertig, das neue Fenster schreibt "Cheops-Pyramide" -> "Pyramide"."""
    a, b = _key(last.text), _key(first.text)
    if len(a) < 3 or first.start > (last.start + last.end) / 2 or not b.startswith(a):
        return first
    rest, seen = first.text, 0
    for i, c in enumerate(first.text):
        seen += bool(_key(c))
        if seen == len(a):
            rest = first.text[i + 1:].lstrip("-– ")
            break
    return TimedWord(rest, last.end, first.end, first.prob) if _key(rest) else None


class RollingCommit:
    """add(Wörter des Fensters, Zeit des Fensterendes) -> neu endgültige Wörter."""

    def __init__(self, look_s: float = 1.0):
        self.look_s, self.words, self.preview = look_s, [], []

    def add(self, window: list[TimedWord], now: float, final: bool = False) -> list[TimedWord]:
        rest = window[join_index(self.words, window):]
        if self.words and rest:
            first = missing_part(self.words[-1], rest[0])
            rest = ([first] if first else []) + rest[1:]
        n = len(rest)
        if not final:
            n = next((i for i, w in enumerate(rest) if w.end > now - self.look_s), n)
        self.words += rest[:n]
        self.preview = rest[n:]
        return rest[:n]


class RollingStreamer:
    """Wie SeekStreamer zu benutzen, dekodiert aber bei jedem Takt die letzten window_s.

    decode(audio) -> Wörter mit Zeiten ab Audioanfang. Zeit kommt aus der Sample-Zahl.
    """

    replay = None                               # kein Nachführen nötig

    def __init__(self, decode, window_s: float = 14.0, look_s: float = 1.0):
        self.decode, self.size = decode, int(window_s * SR)
        self.commit = RollingCommit(look_s)
        self._audio, self._end, self._dirty = np.zeros(0, np.float32), 0, 0

    @property
    def words(self) -> list[TimedWord]:
        return self.commit.words

    @property
    def preview(self) -> list[TimedWord]:
        return self.commit.preview

    @property
    def seek(self) -> int:
        """Sample-Index, bis zu dem der Text fertig ist (wie bei SeekStreamer)."""
        return round(self.words[-1].end * SR) if self.words else 0

    def _run(self, final: bool) -> list[TimedWord]:
        t0 = (self._end - len(self._audio)) / SR
        window = [TimedWord(w.text, w.start + t0, w.end + t0, w.prob)
                  for w in self.decode(self._audio)]
        self._dirty = 0
        return self.commit.add(window, self._end / SR, final)

    def add_chunk(self, chunk, preview: bool = True, resync: bool = True) -> list[TimedWord]:
        """preview=False (Rückstand): nur sammeln, solange nichts aus dem Fenster fällt."""
        chunk = np.asarray(chunk, np.float32)
        self._end += len(chunk)
        self._dirty += len(chunk)
        grown = np.concatenate([self._audio, chunk])
        self._audio = grown[-self.size:]
        # Mindestens das halbe Fenster muss Vorgeschichte bleiben.
        return self._run(False) if preview or self._dirty >= self.size // 2 else []

    def flush(self) -> list[TimedWord]:
        return self._run(True) if len(self._audio) else []

    @property
    def committed_text(self) -> str:
        return " ".join(w.text for w in self.words)

    def pending_text(self) -> str:
        return " ".join(w.text for w in self.preview)
