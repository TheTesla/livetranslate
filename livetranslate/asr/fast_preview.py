"""fast_preview.py — schnelle Vorschau mit einem kleinen Modell neben dem Hauptmodell.

Ein eigener Thread dekodiert laufend alles ab dem Ende des fertigen Textes. Ist er noch
beschäftigt, sammelt sich Audio und der nächste Lauf nimmt alles auf einmal: Rückstand
kann nicht wachsen. Den fertigen Text berührt die Vorschau nie.
"""

from __future__ import annotations

import threading

import numpy as np

from livetranslate.asr.seek_stream import SR, TimedWord


class FastPreview(threading.Thread):
    """decode(audio) -> Wörter (Zeiten ab Audioanfang); show(Wörter) zeigt sie an."""

    def __init__(self, decode, show, min_s: float = 0.5):
        super().__init__(daemon=True)
        self.decode, self.show, self.min_s = decode, show, min_s
        self.error: Exception | None = None
        self._cond = threading.Condition()
        self._audio, self._base = np.zeros(0, np.float32), 0    # _base: Sample-Index von _audio[0]
        self._fresh = self._stop_now = False

    def feed(self, chunk: np.ndarray) -> None:
        with self._cond:
            self._audio = np.concatenate([self._audio, np.asarray(chunk, np.float32)])
            self._fresh = True
            self._cond.notify()

    def committed(self, seek: int) -> None:
        """Bis Sample `seek` ist der Text fertig; die Vorschau beginnt ab dort."""
        with self._cond:
            if seek > self._base:
                self._audio, self._base = self._audio[seek - self._base:], seek

    def stop(self) -> None:
        with self._cond:
            self._stop_now = True
            self._cond.notify()
        self.join()

    def run(self) -> None:
        try:
            while True:
                with self._cond:
                    self._cond.wait_for(lambda: self._fresh or self._stop_now)
                    if self._stop_now:
                        return
                    audio, base, self._fresh = self._audio, self._base, False
                if len(audio) < self.min_s * SR:
                    continue
                t0 = base / SR
                words = [TimedWord(w.text, w.start + t0, w.end + t0, w.prob)
                         for w in self.decode(audio)]
                with self._cond:            # inzwischen Fertiges nicht noch einmal zeigen
                    seek = self._base / SR
                    if self._stop_now:
                        return
                self.show([w for w in words if (w.start + w.end) / 2 > seek])
        except Exception as e:              # Vorschau darf den fertigen Text nie gefährden
            self.error = e
