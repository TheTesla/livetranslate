"""Position im Liedtext aus gehörten Wörtern.

Der Text ist eine Folge von Wörtern, die Position das nächste erwartete Wort. Jede Position hat Punkte; ein gehörtes
Wort bringt Punkte, wo es im Text passt. Übersprungene Wörter kosten wenig, ein Sprung kostet so viel, dass er erst
mit mehreren passenden Wörtern gewinnt. Deshalb bleibt die Anzeige bei Ansagen stehen, und bei einem Refrain
gewinnt der nächste.

Das Hörfenster gleitet, dieselben Wörter kommen also mehrfach und manchmal verbessert. Darum merkt sich der Follower
den Stand nach jedem Wort und rechnet ab dem Fensteranfang neu.
"""
from __future__ import annotations

import re
import unicodedata
from difflib import SequenceMatcher
from functools import lru_cache

import numpy as np

SKIP = 0.15             # je übersprungenem Wort
NOISE = 0.3             # gehörtes Wort passt nicht
DRIFT = 0.12            # je Wort: Nebenvermutungen verblassen
FORWARD, BACK = 3.0, 4.0    # Sprung
FAR = -30.0
SAME = 0.2              # s: so weit weichen die Zeiten desselben Worts zwischen zwei Fenstern ab
HOLD = 0.9              # darunter bleibt die von Hand gewählte Zeile stehen
CONFIRM = 1.8           # so viele Punkte bestätigen eine von Hand gewählte Stelle


def norm(word: str) -> str:
    """Ohne Akzente, Satzzeichen und gedehnte Buchstaben: "Amaaazing," -> "amazing"."""
    text = unicodedata.normalize("NFD", word.lower().replace("ß", "ss"))
    return re.sub(r"(.)\1+", r"\1", "".join(c for c in text if c.isalnum()))


@lru_cache(maxsize=20000)
def points(heard: str, word: str) -> float:
    weight = 0.25 if len(word) <= 3 else 1.0
    if heard == word:
        return weight
    if min(len(heard), len(word)) <= 3:
        return 0.0
    same = SequenceMatcher(None, heard, word).ratio()
    return weight * (same - 0.4) / 0.6 if same >= 0.75 else 0.0


class Follower:
    def __init__(self, song):
        self._words, self._line_of, self._first = [], [], []
        lines = [x for s in song.stanzas for x in s.lines]
        for k, text in enumerate(lines):
            self._first.append(len(self._words))
            for w in filter(None, map(norm, re.split(r"[\s\-–—/]+", text))):
                self._words.append(w)
                self._line_of.append(k)
        self.count = len(lines)
        self._line_of.append(self.count - 1)
        self.line, self._auto, self._heard_to = 0, True, float("-inf")
        self.goto(0)
        self._states[0] = (*self._states[0][:3], CONFIRM)       # Anfang ist keine Wahl von Hand

    # ------------------------------------------------------------ Handbetrieb
    @property
    def auto(self) -> bool:
        return self._auto

    @auto.setter
    def auto(self, on: bool) -> None:
        self._auto = on
        self.goto(self.line)

    def goto(self, line: int) -> int:
        """Gilt, bis dort wirklich gesungen wird: vorher springt nichts weg."""
        self.line = min(max(line, 0), self.count - 1)
        score = np.full(len(self._words) + 1, FAR)
        score[self._first[self.line]] = 0.0
        self._states = [(self._heard_to, self._heard_to, score, 0.0)]   # (Anfang, Ende, Punkte, Bestätigung)
        return self.line

    def move(self, lines: int) -> int:
        return self.goto(self.line + lines)

    # ------------------------------------------------------------ Hören
    def hear(self, words) -> int:
        """Alle Wörter im Hörfenster, mit Zeit seit Beginn. Gibt die aktuelle Zeile zurück."""
        words = [(norm(w.text), w.start, w.end) for w in words]
        words = [w for w in words if w[0]]
        if words and self._auto:
            first = words[0][1]
            old = [s for s in self._states[1:] if s[0] < first - SAME and s[1] > first + SAME]
            if old:                                         # am Fensteranfang angeschnitten: Früheres gilt
                words = words[1:]
            if words:
                while len(self._states) > 1 and self._states[-1][0] >= words[0][1] - SAME:
                    self._states.pop()
            for word, start, end in words:
                if start > self._states[-1][0]:
                    self._states.append((start, end, *self._step(word, *self._states[-1][2:])))
            self._states = self._states[-60:]
            _, _, score, sure = self._states[-1]
            if sure >= HOLD:                                # sonst gilt noch die Wahl von Hand
                self.line = self._line_of[self._best(score)]
        if words:
            self._heard_to = max(self._heard_to, words[-1][1])
        return self.line

    @staticmethod
    def _best(score) -> int:
        return int(np.argmax(score))

    def _step(self, word: str, score, sure: float):
        """Ein gehörtes Wort: neue Punkte je Position."""
        n, at = len(self._words), self._best(score)
        gain = np.array([points(word, w) for w in self._words])
        index = np.arange(n)
        # Bester Weg zu Wort q von einer Position davor, mit Kosten je übersprungenem Wort
        reach = np.maximum.accumulate(score[:n] + SKIP * index) - SKIP * index
        if sure >= CONFIRM:                                 # bei Gleichstand gewinnt die nächste Stelle vorwärts
            jump = np.where(index >= at, FORWARD + 0.001 * (index - at), BACK + 0.001 * (at - index))
            reach = np.maximum(reach, score[at] - jump)
        new = score - NOISE
        hit = np.where(gain > 0, reach + gain, -np.inf)
        new[1:] = np.maximum(new[1:], hit)
        best = self._best(new)
        if best != at and gain[best - 1] > 0.3:              # kleine Wörter bestätigen nichts
            sure += gain[best - 1]
        new -= DRIFT
        new[best] += DRIFT
        return np.maximum(new - new[best], FAR), sure
