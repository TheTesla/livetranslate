"""Teil 1b — StreamingSTT: schneller Whisper mit wortweisen Zeitstempeln.

Design (Sliding Window, validiert):
  - Bereits committete Wörter sind FINAL: sie werden nie wieder dekodiert,
    geändert oder doppelt emittiert.
  - Dekodiert wird nur die unbestätigte Region (+ Overlap-Kontext). Damit ist
    die Dekodierzeit pro Pass konstant — auch bei schnellen Sprechern, deren
    Segmente sonst ins Unendliche wachsen würden (das verursachte die
    gemeldeten Verzögerungen).
  - Committet wird nur bei Übereinstimmung zweier aufeinanderfolgender Läufe
    über die unbestätigte Region (stable_prefix / LocalAgreement).
  - Der committete Text dient als initial_prompt — Kontext trotz kleinem Fenster.

Zeitstempel sind Stream-Sekunden: Whisper sieht nur Fensteraudio; die Zeiten
werden um den Fensterstart verschoben.
"""

from __future__ import annotations

import logging
import time
from typing import List, Optional, Tuple

import numpy as np

from .asr import WhisperBackend, Word, stable_prefix
from .config import AsrConfig
from .interfaces import AudioFrame, SttToken, SttUpdate

log = logging.getLogger(__name__)


class WhisperStreamingSTT:
    def __init__(
        self,
        cfg: AsrConfig,
        language: str = "de",
        redecode_interval_s: float = 1.5,
        min_new_audio_s: float = 0.3,
        stability_window_s: float = 0.15,
        decode_window_s: float = 12.0,
        overlap_s: float = 1.0,
    ):
        self.backend = WhisperBackend(cfg, language)
        self.redecode_interval_s = redecode_interval_s
        self.min_new_audio_s = min_new_audio_s
        self.stability_window_s = stability_window_s
        self.decode_window_s = decode_window_s
        self.overlap_s = overlap_s
        self.beam_size = getattr(cfg, "beam_size", 5) or 5

        # Segmentzustand
        self._audio: List[Tuple[float, np.ndarray]] = []   # (start_time, data)
        self._seg_start_t: Optional[float] = None
        self._seg_audio_s: float = 0.0
        self._committed: List[Word] = []                   # FINALE Wörter (Stream-Zeit)
        self._tail_prev: List[Word] = []                   # vorherige Tail-Hypothese
        self._tail_text: str = ""
        self._last_decode_wall: float = 0.0
        self._last_decode_stream_t: Optional[float] = None

    # ------------------------------------------------------------- Protocol
    def feed(self, frame: AudioFrame) -> SttUpdate:
        if self._seg_start_t is None:
            self._seg_start_t = frame.start_time
        self._audio.append((frame.start_time, frame.data))
        self._seg_audio_s += frame.duration

        # Dekodier-Gate — in STREAM-Zeit, nicht Wandzeit:
        #
        # Ein Lauf läuft, wenn seit dem letzten Lauf mindestens `interval`
        # Sekunden AUDIO fortgeschritten sind (und mindestens min_new_audio_s
        # neues Audio da ist). Bei Echtzeit-Quellen ist Stream-Zeit ≡ Wandzeit,
        # bei entbremsten Quellen (--speed 0) skaliert die Dekodierhäufigkeit
        # korrekt mit dem Audiofortschritt statt an der Wandzeit zu ersticken.
        since_last = frame.end_time - (self._last_decode_stream_t or self._seg_start_t)
        if since_last < max(self.min_new_audio_s, self.redecode_interval_s):
            return SttUpdate(tail=self._tail_text)
        self._last_decode_stream_t = frame.end_time
        return self._decode()

    def tail(self) -> str:
        return self._tail_text

    def decode_frontier(self) -> float:
        """Stream-Zeit, bis zu der der STT das Audio bereits DEKODIERT hat.

        Dahinter liegt noch unerkanntes Audio — eine Pause-Uhr, die an der
        rohen Stream-Zeit läuft, würde während des Commit-Lags fälschlich
        Feuer (Segmente würden abgeschnitten, während der Sprecher weiter-
        redet). Der Segmentierer sollte diese Zeit für die Pause-Erkennung
        nutzen.
        """
        return self._last_decode_stream_t if self._last_decode_stream_t is not None \
            else (self._seg_start_t or 0.0)

    def committed_text(self) -> str:
        return " ".join(w.text for w in self._committed)

    def reset(self) -> None:
        self._audio = []
        self._seg_start_t = None
        self._seg_audio_s = 0.0
        self._committed = []
        self._tail_prev = []
        self._tail_text = ""
        self._last_decode_wall = 0.0
        self._last_decode_stream_t = None

    def flush(self) -> SttUpdate:
        """Letzte Dekodierung über den verbleibenden Puffer (Stream-/Segment-Ende).

        Liefert die KOMPLETTE verbleibende Hypothese (neue Commits + Tail) —
        OHNE Emissions-Monotonie-Filter: Whisper hat im letzten Lauf vollen
        Kontext und darf Wörter neu verteilen. Der Empfänger (Segmentierer.
        add_flush) dedupliziert gegen das offene Segment.
        """
        if not self._audio:
            return SttUpdate(tail="")
        self._last_decode_wall = 0.0
        upd = self._decode(force_complete=True)
        self._audio = []
        # Keine Korrektur mehr möglich: den gesamten Tail bestätigen.
        for t in upd.tail_tokens:
            self._committed.append(Word(t.text, t.start, t.end))
        result = SttUpdate(new_stable=upd.new_stable + upd.tail_tokens, tail="")
        self._tail_prev = []
        self._tail_text = ""
        return result

    # ------------------------------------------------------------- intern
    def _window_start(self) -> float:
        """Beginn des Dekodierfensters: Segmentstart; bei langen Segmenten nur
        das unbestätigte Ende + Overlap-Kontext (konstante Dekodierzeit)."""
        seg_start = self._seg_start_t or 0.0
        if not self._committed:
            return seg_start
        return max(seg_start, self._committed[-1].end - self.overlap_s)

    def _committed_end(self) -> float:
        return self._committed[-1].end if self._committed else (self._seg_start_t or 0.0)

    def _decode(self, force_complete: bool = False) -> SttUpdate:
        seg_start = self._seg_start_t or 0.0
        stream_end = seg_start + self._seg_audio_s
        win_start = self._window_start()

        # Fensteraudio aus den gepufferten Frames zusammensetzen
        parts = [d for (t0, d) in self._audio if t0 + len(d) / 16000.0 > win_start]
        audio = np.concatenate(parts) if parts else np.zeros(0, np.float32)
        if audio.size < int(0.2 * 16000):
            return SttUpdate(tail=self._tail_text)

        prompt = " ".join(w.text for w in self._committed[-30:]) or None
        try:
            raw = self.backend.transcribe_words(audio, beam_size=self.beam_size,
                                                initial_prompt=prompt)
        except Exception:
            log.exception("STT-Dekodierlauf fehlgeschlagen")
            return SttUpdate(tail=self._tail_text)

        # Zeiten: Fenster-relativ -> Stream-Zeit
        words = [Word(w.text, w.start + win_start, w.end + win_start) for w in raw]

        # Overlap-Zone abschneiden: alles bis zum letzten Commit ist final.
        committed_end = self._committed_end()
        i0 = 0
        while i0 < len(words) and words[i0].end <= committed_end + 0.05:
            i0 += 1
        words = words[i0:]

        if self._tail_prev:
            stable_n = stable_prefix(self._tail_prev, words, self.stability_window_s)
        else:
            # Erster Lauf nach einem Commit: keine Referenz in der neuen
            # unbestätigten Region -> nichts committen (Agreement folgt).
            stable_n = 0

        if force_complete:
            # Letzter Lauf (kein Agreement mehr möglich): ALLES wird final.
            new_tokens = [SttToken(w.text, w.start, w.end, stable=True) for w in words]
            self._committed.extend(words)
            self._tail_prev = []
            self._tail_text = ""
            return SttUpdate(new_stable=new_tokens, tail="", tail_tokens=[])

        new_words = words[:stable_n]
        new_tokens = [SttToken(w.text, w.start, w.end, stable=True) for w in new_words]
        self._committed.extend(new_words)

        tail_words = words[stable_n:]
        tail_tokens = [SttToken(w.text, w.start, w.end, stable=False) for w in tail_words]
        self._tail_text = " ".join(w.text for w in tail_words)

        # _tail_prev auf die JETZTige unbestätigte Region setzen — der nächste
        # Lauf startet am selben Inhaltspunkt (Overlap wird dort wieder
        # abgeschnitten), daher vergleicht der nächste Lauf direkt richtig.
        self._tail_prev = tail_words

        return SttUpdate(new_stable=new_tokens, tail=self._tail_text,
                         tail_tokens=tail_tokens)
