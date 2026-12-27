"""Segmenter: decides when a sentence/chunk is finished.

Two finalize triggers (per design):
  1. sentence end: the stable partial text ends with sentence-final punctuation
     and has enough words -> finalize immediately
  2. pause: speech ended and >= pause_finalize_s of silence elapsed -> finalize
plus a hard max length guard for speakers who never pause.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Optional

from .asr import Word

SENTENCE_END = re.compile(r"[.!?…]$")


@dataclass
class Segment:
    start_s: float                          # audio time of first word (stream clock)
    end_s: float                            # audio time of last word / cut point
    words: List[Word] = field(default_factory=list)
    text: str = ""
    reason: str = ""                        # "sentence" | "pause" | "max_length" | "eof"


class Segmenter:
    def __init__(
        self,
        pause_finalize_s: float = 1.0,
        sentence_finalize: bool = True,
        min_words_sentence: int = 3,
        max_segment_s: float = 30.0,
        tail_pad_s: float = 0.15,
    ):
        self.pause_finalize_s = pause_finalize_s
        self.sentence_finalize = sentence_finalize
        self.min_words_sentence = min_words_sentence
        self.max_segment_s = max_segment_s
        self.tail_pad_s = tail_pad_s

        self.open: bool = False
        self.start_s: float = 0.0
        self._words: List[Word] = []         # committed (stable) words of the open segment
        self.silence_start: Optional[float] = None  # audio time when speech ended

    # -- state in -------------------------------------------------------------
    def on_speech_start(self, t: float) -> None:
        if not self.open:
            self.open = True
            self.start_s = t
            self._words = []
        self.silence_start = None

    def on_speech_end(self, t: float) -> None:
        """Speech stopped at stream time t (only meaningful when a segment is open)."""
        if self.open and self.silence_start is None:
            self.silence_start = t

    def on_words(self, words: List[Word]) -> None:
        """Add newly stable words (stream-clock timestamps)."""
        if not words:
            return
        if not self.open:
            self.open = True
            self.start_s = words[0].start
        self.silence_start = None             # speech is flowing again
        self._words.extend(words)

    # -- decisions ------------------------------------------------------------
    def should_finalize(self, now_s: float) -> Optional[str]:
        """Return a finalize reason or None. `now_s` is the current stream time."""
        if not self.open or not self._words:
            return None

        last_end = self._words[-1].end

        # hard cap (speaker never pauses)
        if now_s - self.start_s >= self.max_segment_s:
            return "max_length"

        # sentence punctuation: finalize right away (fast path)
        if self.sentence_finalize and len(self._words) >= self.min_words_sentence \
           and SENTENCE_END.search(self._words[-1].text):
            return "sentence"

        # pause: >= pause_finalize_s since speech ended
        if self.silence_start is not None:
            quiet_since = max(self.silence_start, last_end)
            if (now_s - quiet_since) >= self.pause_finalize_s:
                return "pause"

        return None

    # -- finalize -------------------------------------------------------------
    def finalize(self, reason: str, now_s: float) -> Optional[Segment]:
        if not self.open or not self._words:
            self.open = False
            self._words = []
            self.silence_start = None
            return None
        seg = Segment(
            start_s=self.start_s,
            end_s=min(now_s, self._words[-1].end + self.tail_pad_s),
            words=list(self._words),
            text=" ".join(w.text for w in self._words),
            reason=reason,
        )
        self.open = False
        self._words = []
        self.silence_start = None
        return seg

    @property
    def committed_text(self) -> str:
        return " ".join(w.text for w in self._words)

    @property
    def word_count(self) -> int:
        return len(self._words)
