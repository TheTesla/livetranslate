"""Teil 1a — AudioQuellen: Mikrofon (Echtzeit) und Datei (Echtzeit-Replay).

Beide implementieren das AudioSource-Protokoll aus interfaces.py und liefern
16-kHz-Mono-Float32-Frames. Die Blockgröße bestimmt die Granularität des
Echtzeit-Datastroms (Default 512 Samples = 32 ms, Silero-VAD-kompatibel).
"""

from __future__ import annotations

import queue
import threading
import time
from typing import Iterator, Optional

import numpy as np

from .interfaces import SAMPLE_RATE, AudioFrame


def _resample_mono(data: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    if data.ndim > 1:                       # -> mono
        data = data.mean(axis=1)
    if sr_in == sr_out:
        return data.astype(np.float32)
    try:
        import soxr                          # hochwertiges Resampling
        return soxr.resample(data.astype(np.float32), sr_in, sr_out).astype(np.float32)
    except ImportError:
        # Fallback: linear (Qualität reicht für Wiring-Tests, nicht für WER-Messungen)
        n_out = int(len(data) * sr_out / sr_in)
        return np.interp(
            np.linspace(0.0, len(data) - 1, num=n_out), np.arange(len(data)), data
        ).astype(np.float32)


class MicrophoneSource:
    """Default-Eingabegerät als Echtzeitquelle (Callback -> Queue -> frames())."""

    def __init__(self, sample_rate: int = SAMPLE_RATE, block_size: int = 512):
        self.sample_rate = sample_rate
        self.block_size = block_size
        self._q: "queue.Queue[Optional[np.ndarray]]" = queue.Queue(maxsize=400)
        self._stream = None

    # -- lifecycle -----------------------------------------------------------
    def start(self) -> None:
        import sounddevice as sd

        def callback(indata, frames, time_info, status):  # noqa: ANN001
            if status:
                pass  # Overflows ignorieren wir bewusst (Live-Takt geht vor)
            try:
                self._q.put_nowait(indata[:, 0].copy())
            except queue.Full:
                pass  # Frame verwerfen statt den Echtzeit-Takt zu blockieren

        self._stream = sd.InputStream(
            samplerate=self.sample_rate, channels=1, dtype="float32",
            blocksize=self.block_size, callback=callback,
        )
        self._stream.start()

    def close(self) -> None:
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None
        try:
            self._q.put_nowait(None)
        except queue.Full:
            pass

    # -- AudioSource-Protokoll -------------------------------------------------
    def frames(self) -> Iterator[AudioFrame]:
        t = 0.0
        dt = self.block_size / self.sample_rate
        while True:
            block = self._q.get()
            if block is None:
                return
            yield AudioFrame(block, t, dt)
            t += dt

    def __enter__(self) -> "MicrophoneSource":
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.close()


class FileSource:
    """Spielt eine Audiodatei als Echtzeit-Stream ab (oder schneller mit speed)."""

    def __init__(self, path: str, sample_rate: int = SAMPLE_RATE,
                 block_size: int = 512, speed: float = 1.0):
        import soundfile as sf

        raw, sr = sf.read(path, dtype="float32", always_2d=True)
        self._audio = _resample_mono(raw, sr, sample_rate)
        self.sample_rate = sample_rate
        self.block_size = block_size
        self.speed = speed
        self._cancel = threading.Event()

    def frames(self) -> Iterator[AudioFrame]:
        dt = self.block_size / self.sample_rate
        pause = dt / self.speed if self.speed > 0 else 0.0
        t = 0.0
        for i in range(0, len(self._audio), self.block_size):
            if self._cancel.is_set():
                return
            block = self._audio[i:i + self.block_size]
            yield AudioFrame(block, t, len(block) / self.sample_rate)
            t += len(block) / self.sample_rate
            if pause:
                time.sleep(pause)

    def close(self) -> None:
        self._cancel.set()


def open_source(source: str) -> tuple:
    """ Convenience: 'mic' -> MicrophoneSource, sonst Pfad -> FileSource. """
    if source == "mic":
        return MicrophoneSource()
    return FileSource(source)
