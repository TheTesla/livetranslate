"""fuse.py — Texte mehrerer Modelle zu einem fusionieren (live und offline gleich).

Jedes Modell liefert Wörter mit Zeit und Konfidenz, aus eigenen Fenstern.

  1. Säubern: Wiederholungsschleifen und fremde Schriftzeichen eines Modells raus.
  2. Abbilden: alle Modelle auf gemeinsame Wortstellen alignieren (Text + Zeit).
  3. Anker: Stellen, an denen die Mehrheit dasselbe Wort hat, gelten.
  4. Dazwischen konkurrieren GANZE Phrasen, nicht einzelne Wörter; so entstehen keine
     Mischsätze. Es gewinnt die Phrase, die den anderen am ähnlichsten ist, gewichtet
     mit Konfidenz und Modellgewicht. "Nichts gesagt" ist auch eine Phrase.

Fusion.add() nimmt Text in Stücken an. Offline läuft über fuse_all() derselbe Code.
"""

from __future__ import annotations

import queue
import re
import threading
import unicodedata
from dataclasses import dataclass
from difflib import SequenceMatcher
from functools import lru_cache

GAP = -0.6
MAX_SHIFT_S = 6.0       # großzügig: manche Modelle liefern nur geschätzte Wortzeiten
DEFAULT_MODELS = "cohere"


@dataclass(frozen=True)
class FWord:
    text: str
    start: float
    end: float
    prob: float = 1.0

    @property
    def mid(self) -> float:
        return (self.start + self.end) / 2


@lru_cache(maxsize=100_000)
def norm(word: str) -> str:
    return re.sub(r"[^\w]", "", word.lower())


@lru_cache(maxsize=200_000)
def similar(a: str, b: str) -> float:
    return 1.0 if a == b else SequenceMatcher(None, a, b, autojunk=False).ratio()


# ---------------------------------------------------------------- 1. Säubern
def foreign(word: str) -> bool:
    return any(c.isalpha() and not unicodedata.name(c, "").startswith("LATIN") for c in word)


# Abspann-Texte aus Whispers Trainingsdaten; erscheinen bei Stille, oft in allen Modellen.
CREDITS = re.compile(r"\b(untertitelung (des zdf|im auftrag des zdf|aufgrund der amara org community)"
                     r"( für funk)?( (19|20)\d\d)?|untertitel (des zdf|der amara org community)"
                     r"( (19|20)\d\d)?|untertitelung br( (19|20)\d\d)?)\b")


def drop_credits(words: list[FWord]) -> list[FWord]:
    parts = [(p, k) for k, w in enumerate(words)
             for p in re.sub(r"[^\w]+", " ", w.text.lower()).split()]
    line, owner = "", []
    for p, k in parts:
        line += p + " "
        owner += [k] * (len(p) + 1)
    bad = {owner[c] for m in CREDITS.finditer(line) for c in range(m.start(), m.end())}
    return [w for k, w in enumerate(words) if k not in bad]


def clean(words: list[FWord]) -> list[FWord]:
    """Abspann-Texte und Fremdschrift entfernen; >= 3 gleiche Phrasen (ab 3 Wörtern) hintereinander -> 1."""
    ws = [w for w in drop_credits(words) if norm(w.text) and not foreign(w.text)]
    keys = [norm(w.text) for w in ws]
    out, i = [], 0
    while i < len(ws):
        for n in range(3, 16):
            k = 1
            while keys[i + k * n:i + (k + 1) * n] == keys[i:i + n] and i + (k + 1) * n <= len(ws):
                k += 1
            if k >= 3:
                out += ws[i:i + n]
                i += k * n
                break
        else:
            out.append(ws[i])
            i += 1
    return out


# ---------------------------------------------------------------- 2. Abbilden
def _pair_score(slot: list[FWord | None], w: FWord) -> float:
    best = -9.0
    for x in slot:
        if x is None:
            continue
        shift = abs(x.mid - w.mid)
        if shift > MAX_SHIFT_S:
            continue
        sim = similar(norm(x.text), norm(w.text))
        if sim >= 0.6:
            best = max(best, 2 * sim - 0.5 * shift / MAX_SHIFT_S)
        elif shift <= 0.4:
            best = max(best, -0.8)
    return best


def slots(models: list[list[FWord]]) -> list[list[FWord | None]]:
    """Wortstellen in Reihenfolge; pro Stelle ein Wort (oder None) je Modell."""
    grid: list[list[FWord | None]] = [[w] for w in models[0]]
    for k, words in enumerate(models[1:], 1):
        n, m = len(grid), len(words)
        dp = [[j * GAP for j in range(m + 1)]]
        bt = [[2] * (m + 1)]
        for i in range(1, n + 1):
            prev, row, back = dp[-1], [i * GAP], [1]
            for j in range(1, m + 1):
                best, op = prev[j] + GAP, 1
                if row[j - 1] + GAP > best:
                    best, op = row[j - 1] + GAP, 2
                s = prev[j - 1] + _pair_score(grid[i - 1], words[j - 1])
                if s > best:
                    best, op = s, 0
                row.append(best)
                back.append(op)
            dp.append(row)
            bt.append(back)
        merged, i, j = [], n, m
        while i or j:
            op = bt[i][j] if i and j else (1 if i else 2)
            if op == 0:
                i, j = i - 1, j - 1
                merged.append(grid[i] + [words[j]])
            elif op == 1:
                i -= 1
                merged.append(grid[i] + [None])
            else:
                j -= 1
                merged.append([None] * k + [words[j]])
        grid = merged[::-1]
    return grid


# ---------------------------------------------------------------- 3./4. Abstimmen
def _surface(ws: list[FWord], weights: list[float]) -> FWord:
    """Schreibweise (Satzzeichen, Groß/Klein) mit dem größten Gewicht."""
    votes: dict[str, float] = {}
    for w, g in zip(ws, weights):
        votes[w.text] = votes.get(w.text, 0.0) + g
    text = max(votes, key=votes.get)
    return next(w for w in ws if w.text == text)


def majority(slot, weights) -> FWord | None:
    """Das Wort, auf das mehr als die Hälfte des Gewichts entfällt (bei 2: alle)."""
    groups: dict[str, list[int]] = {}
    for k, w in enumerate(slot):
        if w is not None:
            groups.setdefault(norm(w.text), []).append(k)
    for ks in groups.values():
        if len(ks) >= 2 and 2 * sum(weights[k] for k in ks) > sum(weights):
            return _surface([slot[k] for k in ks], [weights[k] for k in ks])
    return None


def pick_phrase(phrases: list[list[FWord]], weights, null_prob: float) -> list[FWord]:
    texts = ["".join(norm(w.text) for w in p) for p in phrases]

    def conf(p):
        return sum(w.prob for w in p) / len(p) if p else null_prob
    # Eigenes Gewicht zählt voll, fremde nach Ähnlichkeit der ganzen Phrase.
    support = [sum(weights[j] * conf(phrases[j]) *
                   (1.0 if i == j else similar(texts[i], texts[j]) if texts[i] and texts[j]
                    else float(texts[i] == texts[j]))
                   for j in range(len(phrases))) for i in range(len(phrases))]
    return phrases[max(range(len(phrases)), key=lambda i: (support[i], weights[i]))]


def vote(grid, weights, null_prob: float) -> list[FWord]:
    out: list[FWord] = []
    region: list = []
    for slot in grid + [None]:
        word = majority(slot, weights) if slot is not None else None
        if slot is not None and word is None:
            region.append(slot)
            continue
        if region:
            out += pick_phrase([[s[k] for s in region if s[k] is not None]
                                for k in range(len(weights))], weights, null_prob)
            region = []
        if word is not None:
            out.append(word)
    return out


class Fusion:
    """Fortlaufende Fusion. Fertig wird Text bis zu einem Anker, den alle Modelle
    schon hinter sich haben; danach ändert er sich nicht mehr."""

    def __init__(self, weights: list[float], null_prob: float = 0.5, max_wait_s: float = 60.0):
        self.weights, self.null_prob, self.max_wait_s = weights, null_prob, max_wait_s
        self.words: list[FWord] = []
        self._todo: list[list[FWord]] = [[] for _ in weights]
        self._upto = [0.0] * len(weights)
        self._done = 0.0                    # bis hierhin (s) ist fusioniert

    def add(self, model: int, words, upto: float) -> list[FWord]:
        """Neue fertige Wörter eines Modells; `upto`: bis dahin ist es durch."""
        self._todo[model] += [w for w in words if w.mid > self._done]
        self._upto[model] = max(self._upto[model], upto)
        # Ein hängendes Modell hält die anderen höchstens max_wait_s auf.
        limit = max(min(self._upto), max(self._upto) - self.max_wait_s)
        return self._run(limit, final=False)

    def flush(self) -> list[FWord]:
        return self._run(float("inf"), final=True)

    def _run(self, limit: float, final: bool) -> list[FWord]:
        if not final and limit - self._done < 2 * MAX_SHIFT_S:
            return []
        active = [k for k, u in enumerate(self._upto) if final or u >= limit]
        parts = [clean([w for w in self._todo[k] if w.mid <= limit]) for k in active]
        weights = [self.weights[k] for k in active]
        if not any(parts):
            grid = []
            cut_t = limit - MAX_SHIFT_S
        else:
            grid = slots(parts)
            cut_t = None
        if not final and cut_t is None:
            # Schnitt: letzte Stelle mit 3 einstimmigen Wörtern in Folge, MAX_SHIFT_S vor der Grenze.
            run, cut = 0, None
            for i, s in enumerate(grid):
                same = None not in s and len({norm(w.text) for w in s}) == 1
                run = run + 1 if same else 0
                if run >= 3 and max(w.mid for w in s) <= limit - MAX_SHIFT_S:
                    cut = i
            if cut is None:
                if limit - self._done < self.max_wait_s:
                    return []
                cut_t = limit - MAX_SHIFT_S             # kein Anker: hart nach Zeit schneiden
                grid = slots([[w for w in p if w.mid <= cut_t] for p in parts])
            else:
                last = grid[cut]
                rest = {k: next(i for i, w in enumerate(self._todo[k]) if w is last[a]) + 1
                        for a, k in enumerate(active)}
                grid = grid[:cut + 1]
                for k in range(len(self._todo)):
                    self._todo[k] = (self._todo[k][rest[k]:] if k in rest else
                                     [w for w in self._todo[k] if w.mid > last[0].mid])
                self._done = min(w.mid for w in last)
        if final:
            self._todo = [[] for _ in self._todo]
        elif cut_t is not None:
            self._todo = [[w for w in t if w.mid > cut_t] for t in self._todo]
            self._done = cut_t
        new = vote(grid, weights, self.null_prob)
        self.words += new
        return new

    def waiting(self, model: int) -> list[FWord]:
        """Wörter eines Modells, die noch auf die anderen warten."""
        return self._todo[model]

    @property
    def text(self) -> str:
        return " ".join(w.text for w in self.words)


def fuse_all(models: list[list[FWord]], weights: list[float], null_prob: float = 0.5,
             step_s: float = 24.0) -> list[FWord]:
    """Offline: komplette Transkripte fusionieren."""
    f = Fusion(weights, null_prob)
    end = max((w.end for m in models for w in m), default=0.0)
    pos, t = [0] * len(models), 0.0
    while t < end:
        t += step_s
        for k, m in enumerate(models):
            j = pos[k]
            while j < len(m) and m[j].mid <= t:
                j += 1
            f.add(k, m[pos[k]:j], t)
            pos[k] = j
    f.flush()
    return f.words


# ---------------------------------------------------------------- Modelle
@dataclass(frozen=True)
class ModelSpec:
    """'name[@cpu|@cuda][:compute][:bN][:wX]', z. B. 'medium@cpu:b1:w0.8'."""

    name: str
    device: str = "cuda"
    compute: str = "int8_float16"
    beam: int = 5
    weight: float = 1.0

    @classmethod
    def parse(cls, text: str, device: str = "cuda") -> "ModelSpec":
        head, *opts = text.strip().split(":")
        name, _, dev = head.partition("@")
        dev = dev or device
        if not name or dev not in ("cpu", "cuda"):
            raise ValueError(f"Modellangabe {text!r}: erwartet name[@cpu|@cuda][:compute][:bN][:wX]")
        kw = {"compute": "int8" if dev == "cpu" else "int8_float16"}
        for o in opts:
            if re.fullmatch(r"b\d+", o):
                kw["beam"] = int(o[1:])
            elif re.fullmatch(r"w\d*\.?\d+", o):
                kw["weight"] = float(o[1:])
            elif o in ("int8", "int8_float16", "float16", "float32"):
                kw["compute"] = o
            else:
                raise ValueError(f"Modellangabe {text!r}: unbekannte Option {o!r}")
        return cls(name, dev, **kw)

    @property
    def is_cohere(self) -> bool:
        return self.name in ("cohere", "cohere-nano")

    def step(self, language: str, context_s: float, cpu_threads: int = 8, model=None):
        """Dekodierschritt für SeekStreamer; model: schon geladenes Modell weiterbenutzen."""
        model = model or self.load(cpu_threads)
        if self.is_cohere:
            from livetranslate.asr.cohere_step import CohereStep
            return CohereStep(model, language, context_s, cpu_threads)
        from livetranslate.asr.seek_stream import WhisperStep, decode_options
        return WhisperStep(model, **decode_options(language, self.beam, context_s))

    def load(self, cpu_threads: int = 8):
        if self.is_cohere:
            from livetranslate.asr.cohere_step import load_cohere
            return load_cohere(self.device, name=self.name)
        from livetranslate.asr.cuda import preload
        preload()
        from faster_whisper import WhisperModel
        return WhisperModel(self.name, device=self.device, compute_type=self.compute,
                            cpu_threads=cpu_threads)


class FusionWorker(threading.Thread):
    """Ein Zusatzmodell im eigenen Thread. Legt (index, Wörter, bis_wann) in `out`."""

    def __init__(self, index: int, streamer, out: "queue.Queue"):
        super().__init__(daemon=True)
        self.index, self.streamer, self.out = index, streamer, out
        self.chunks: "queue.Queue" = queue.Queue()
        self.error: Exception | None = None

    @property
    def lag(self) -> int:
        return self.chunks.qsize()

    def run(self) -> None:
        try:
            while (chunk := self.chunks.get()) is not None:
                # Vorschau liefert nur das Hauptmodell; Nachführen nur ohne Rückstand.
                new = self.streamer.add_chunk(chunk, preview=False, resync=self.lag <= 4)
                self._emit(new)
            self._emit(self.streamer.flush())
        except Exception as e:      # Ausfall eines Zusatzmodells darf live nichts anhalten
            self.error = e

    def _emit(self, new) -> None:
        self.out.put((self.index, [FWord(w.text, w.start, w.end, w.prob) for w in new],
                      self.streamer.seek / 16000))
