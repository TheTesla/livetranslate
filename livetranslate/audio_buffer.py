"""Teil 2b — AudioRingpuffer: hält die letzten N Sekunden Audio in Stream-Zeit.

Schnittstelle: write(frame) beim Einnähren, read(start_s, end_s) zum Herausschneiden
eines fertigen Segments (inkl. Tail-Puffer). Wird von Teil 3 (finale ASR) gebraucht;
der Segmentierer selbst braucht ihn nicht.
"""

from __future__ import annotations

import numpy as np


class AudioRingBuffer:
    def __init__(self, max_seconds: float = 60.0, sample_rate: int = 16000):
        self.max_samples = int(max_seconds * sample_rate)
        self.sample_rate = sample_rate
        self._buf = np.zeros(0, dtype=np.float32)
        self._start_sample = 0          # absoluter Sample-Index von _buf[0]
        self._total = 0                 # absolute Samples jemals geschrieben

    def write(self, data: np.ndarray) -> None:
        data = np.asarray(data, dtype=np.float32).ravel()
        self._buf = np.concatenate([self._buf, data])
        self._total += len(data)
        # links kappen, aber nur bis max_seconds
        excess = len(self._buf) - self.max_samples
        if excess > 0:
            self._buf = self._buf[excess:]
            self._start_sample += excess

    def read(self, start_s: float, end_s: float) -> np.ndarray:
        """Audio zwischen Stream-Sekunden start_s..end_s (clamped)."""
        lo = max(0, int(start_s * self.sample_rate) - self._start_sample)
        hi = min(len(self._buf), int(end_s * self.sample_rate) - self._start_sample)
        if hi <= lo:
            return np.zeros(0, dtype=np.float32)
        return self._buf[lo:hi]

    @property
    def stream_time(self) -> float:
        """Aktuelle End-Zeit des Buffers in Stream-Sekunden."""
        return self._total / self.sample_rate

    @property
    def earliest_time(self) -> float:
        """Älteste noch gepufferte Stream-Sekunde (vorher ist Audio weg)."""
        return self._start_sample / self.sample_rate
