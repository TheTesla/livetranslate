"""Audio: Datei laden, Mikrofon, Datei als Mikrofon-Ersatz, Geräteliste.

Geladen wird mit soundfile, nicht mit PyAV: Live und offline müssen bitgleiches Audio bekommen.
"""
from __future__ import annotations

import ctypes.util
import os
import threading
import time
from dataclasses import dataclass

import numpy as np

SR = 16000
BLOCK = 512


def load_audio(path: str) -> np.ndarray:
    import soundfile as sf
    data, sr = sf.read(path, dtype="float32", always_2d=True)
    data = data.mean(axis=1)
    if sr != SR:
        import soxr
        data = soxr.resample(data, sr, SR)
    return np.ascontiguousarray(data, dtype=np.float32)


def _import_sounddevice():
    import sounddevice
    return sounddevice


def _sounddevice():
    """sounddevice laden. Das AppImage bringt PortAudio mit, falls das System keines hat."""
    find, own = ctypes.util.find_library, os.environ.get("LIVETRANSLATE_PORTAUDIO")
    if own:
        ctypes.util.find_library = lambda name: find(name) or (own if name == "portaudio" else None)
    try:
        return _import_sounddevice()
    except OSError as e:
        raise RuntimeError(f"Für Mikrofon und Lautsprecher fehlt PortAudio ({e}). Unter Debian und Ubuntu: "
                           "sudo apt install libportaudio2") from None
    finally:
        ctypes.util.find_library = find


@dataclass(frozen=True)
class Device:
    id: int
    name: str
    inputs: int
    outputs: int
    default_in: bool
    default_out: bool


def devices() -> list[Device]:
    sd = _sounddevice()
    first_in, first_out = sd.default.device
    return [Device(i, d["name"], d["max_input_channels"], d["max_output_channels"],
                   i == first_in, i == first_out)
            for i, d in enumerate(sd.query_devices())]


class Microphone:
    """Ruft callback(block, status) mit float32-Blöcken in 16 kHz auf; status: Puffer lief über."""

    def __init__(self, callback, device: int | None = None):
        self._stream = _sounddevice().InputStream(
            samplerate=SR, channels=1, dtype="float32", blocksize=BLOCK, device=device,
            callback=lambda data, frames, when, status: callback(data[:, 0].copy(), bool(status)))

    @property
    def alive(self) -> bool:
        return self._stream.active

    def start(self) -> None:
        self._stream.start()

    def stop(self) -> None:
        self._stream.stop()
        self._stream.close()


class FileStream:
    """Datei im Echtzeittakt (mal speed). Setzt eof, wenn alles geliefert ist."""

    alive = True

    def __init__(self, path: str, speed: float, callback, eof: threading.Event):
        try:
            self.audio = load_audio(path)
        except Exception as e:
            raise ValueError(f"Audiodatei {path} ist nicht lesbar: {e}") from None
        self.speed, self.callback, self.eof = max(speed, 0.01), callback, eof
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._play, daemon=True)

    def _play(self) -> None:
        t0 = time.monotonic()
        for i in range(0, len(self.audio), BLOCK):
            if self._stop.wait(max(0.0, t0 + i / SR / self.speed - time.monotonic())):
                break
            self.callback(self.audio[i:i + BLOCK], False)
        self.eof.set()

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2)
