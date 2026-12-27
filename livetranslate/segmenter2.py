"""Teil 2 — Segmentierer: teilt den Wortstrom in Sätze/Chunks.

Schnittstelle: nimmt SttToken(s) entgegen (aus Teil 1) und gibt fertige
Segmente weiter. Ein Segment schließt ab bei:

  1. Satzende   — letztes stabiles Wort endet mit . ! ? …
  2. Pause      — >= pause_finalize_s kein neues Wort
  3. Max-Länge  — Segment älter als max_segment_s (Sprecher macht nie Pause)

Das Segment trägt seinen Text UND die Stream-Zeiten (start/end), damit Teil 3
das Original-Audio aus dem Ringpuffer schneiden kann.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Optional

from .interfaces import SttToken

SENTENCE_END = re.compile(r"[.!?…]$")


@dataclass
class Segment:
    """Ein fertiger Satz/Chunk in Stream-Zeit."""

    text: str
    tokens: List[SttToken] = field(default_factory=list)
    start: float = 0.0
    end: float = 0.0
    reason: str = ""            # "sentence" | "pause" | "max_length"
    partial: bool = False       # True = Stream wurde beendet, Buffer geleert


class Segmenter:
    def __init__(
        self,
        pause_finalize_s: float = 1.0,
        sentence_finalize: bool = True,
        min_words_sentence: int = 3,
        max_segment_s: float = 30.0,
        min_duration_s: float = 2.0,
    ):
        self.pause_finalize_s = pause_finalize_s
        self.sentence_finalize = sentence_finalize
        self.min_words_sentence = min_words_sentence
        self.max_segment_s = max_segment_s
        self.min_duration_s = min_duration_s

        self._open: List[SttToken] = []
        self._last_word_end: Optional[float] = None   # Stream-Zeit des letzten Worts
        self._last_activity: Optional[float] = None   # Stream-Zeit der letzten Aktivität

    # ------------------------------------------------------------- eingang
    def add(self, tokens: List[SttToken]) -> List[Segment]:
        """Neue stabile Tokens aufnehmen; gibt ggf. abgeschlossene Segmente zurück."""
        out: List[Segment] = []
        for tok in tokens:
            self._open.append(tok)
            self._last_word_end = tok.end
            self._last_activity = tok.end
            if self._sentence_complete():
                out.append(self._close("sentence"))
        return out

    def add_flush(self, tokens: List[SttToken]) -> List[Segment]:
        """Tokens aus einem STT-Flush (Stream-/Segment-Ende) aufnehmen.

        Anders als add(): Whisper kann im letzten Lauf (mit vollem Kontext)
        die Wortgrenzen VERSCHOBEN haben — Wörter, die schon im offenen
        Segment stehen, kommen mit leicht anderen Zeiten erneut. Dedupliziert
        wird daher nach Text + grober Zeit (±0.35 s); nur wirklich neue
        Wörter werden angehängt.
        """
        out: List[Segment] = []
        for tok in tokens:
            norm = tok.text.lower().strip(".,!?;:")
            dup = any(
                o.text.lower().strip(".,!?;:") == norm and abs(o.start - tok.start) <= 0.35
                for o in self._open
            )
            if dup:
                continue
            self._open.append(tok)
            self._last_word_end = tok.end
            self._last_activity = tok.end
            if self._sentence_complete():
                out.append(self._close("sentence"))
        return out

    def tick(self, now_stream_time: float) -> List[Segment]:
        """Zeitfortschritt melden (auch ohne Tokens) — löst Pause/Max-Länge aus."""
        out: List[Segment] = []
        if not self._open:
            return out
        if self._last_word_end is not None:
            quiet = now_stream_time - self._last_word_end
            # Mindestdauer: zu kurze Segmente haben zu wenig Kontext für eine
            # sinnvolle Erkennung (Whisper-Anlauf-Artefakte). Ausnahme: der
            # Stream ist wirklich zu Ende (flush() schließt immer).
            if quiet >= self.pause_finalize_s and self._segment_long_enough():
                out.append(self._close("pause"))
                return out
        if self._open and (now_stream_time - self._open[0].start) >= self.max_segment_s:
            out.append(self._close("max_length"))
        return out

    def pause_pending(self, now_stream_time: float) -> bool:
        """True, wenn die Pause-Schwelle erreicht ist, das Segment aber noch
        NICHT geschlossen wurde (z. B. wegen min_duration).

        Der Aufrufer sollte VOR dem Schließen das STT flushen (ausstehende
        Wörter committet), damit das Segment vollständig ist — siehe
        Demo-Loop: pause_pending → stt.flush() → seg.add() → tick().
        """
        if not self._open or self._last_word_end is None:
            return False
        return (now_stream_time - self._last_word_end) >= self.pause_finalize_s

    def flush(self) -> Optional[Segment]:
        """Stream-Ende: offene Reste als partielles Segment herausgeben."""
        if not self._open:
            return None
        return self._close("eof", partial=True)

    # ------------------------------------------------------------- intern
    def _sentence_complete(self) -> bool:
        if not self.sentence_finalize or len(self._open) < self.min_words_sentence:
            return False
        if not SENTENCE_END.search(self._open[-1].text):
            return False
        # Auch Satzabschlüsse respektieren die Mindestdauer: ein 0.5s-Fragment
        # ("Ja.") hat zu wenig Kontext für die finale Erkennung.
        return self._segment_long_enough()

    def _segment_long_enough(self) -> bool:
        """Mindestdauer erreicht? (Satzende- und Pause-Abschluss gleichermaßen)"""
        if not self._open:
            return False
        return (self._open[-1].end - self._open[0].start) >= self.min_duration_s

    def _close(self, reason: str, partial: bool = False) -> Segment:
        text = " ".join(t.text for t in self._open)
        seg = Segment(
            text=text,
            tokens=list(self._open),
            start=self._open[0].start,
            end=self._open[-1].end,
            reason=reason,
            partial=partial,
        )
        self._open = []
        self._last_word_end = None
        self._last_activity = None
        return seg

    @property
    def open_text(self) -> str:
        return " ".join(t.text for t in self._open)
