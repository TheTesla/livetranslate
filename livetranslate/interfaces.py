"""Teil 1 — Spezifizierte Schnittstellen der Echtzeit-Pipeline.

Alles weitere baut auf diesen drei Protokollen auf:

  AudioSource  → liefert AudioFrame(s) in Echtzeit (Mikrofon, Datei, ...)
  StreamingSTT → nimmt Frames entgegen, gibt SttToken(s) mit Zeitstempeln zurück
  Consumer     → nimmt Tokens entgegen (hier: Konsole; später: Segmentierer, …)

Ein Token ist "stabil", wenn zwei aufeinanderfolgende Dekodierläufe ihm
zugestimmt haben — es wird nicht mehr geändert. Der instabile Rest (Tail)
wird separat gemeldet und darf sich noch ändern.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterator, List, Protocol, runtime_checkable

import numpy as np

SAMPLE_RATE = 16000  # die gesamte Pipeline arbeitet mit 16 kHz mono


# ------------------------------------------------------------------ Audioquelle
@dataclass(frozen=True)
class AudioFrame:
    """Ein Block 16-kHz-Mono-Audio, float32 im Bereich [-1, 1]."""

    data: np.ndarray
    start_time: float            # Sekunden, Beginn des Blocks im Stream
    duration: float              # Sekunden

    @property
    def end_time(self) -> float:
        return self.start_time + self.duration


@runtime_checkable
class AudioSource(Protocol):
    """Echtzeit-Audioquelle.

    frames() blockt, bis der nächste Frame da ist (echtes Echtzeit-Taktgefühl
    beim Mikrofon) und endet, wenn die Quelle zu Ende ist (z. B. Datei).
    """

    sample_rate: int

    def frames(self) -> Iterator[AudioFrame]: ...

    def close(self) -> None: ...


# ------------------------------------------------------------------ Streaming-STT
@dataclass(frozen=True)
class SttToken:
    """Ein erkanntes Wort mit Zeitstempeln (Stream-Sekunden)."""

    text: str
    start: float
    end: float
    stable: bool = True          # False = instabiler Tail, darf sich ändern


@dataclass
class SttUpdate:
    """Was ein StreamingSTT pro feed() zurückgibt."""

    new_stable: List[SttToken] = field(default_factory=list)   # neu bestätigt
    tail: str = ""                                             # instabiler Rest (Text)
    tail_tokens: List[SttToken] = field(default_factory=list)  # instabile Tokens (für flush)


@runtime_checkable
class StreamingSTT(Protocol):
    """Echtzeit-Spracherkennung mit Wort-Zeitstempeln.

    feed() nimmt genau einen Frame und gibt zurück, was neu bestätigt wurde.
    reset() beginnt ein neues Segment (später vom Segmentierer aufgerufen).
    flush() dekodiert den verbleibenden Puffer beim Stream-Ende.
    """

    def feed(self, frame: AudioFrame) -> SttUpdate: ...

    def tail(self) -> str: ...

    def reset(self) -> None: ...
