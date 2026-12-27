"""Teil 3 — Finale ASR: re-transkribiert fertige Segmente im Batch-Modus.

Schnittstelle: nimmt Segment + Segment-Audio entgegen, liefert den finalen
Text. Im Gegensatz zum Streaming-Pfad:
  - volles Kontextfenster (das ganze Segment auf einmal)
  - großer beam (5)
  - kein Zeitdruck — der Live-Text läuft weiter, während hier gerechnet wird

Das ersetzt die Streaming-Version satzweise und beseitigt deren Anlauf-
und Kontext-Artefakte (die Large-v3-Referenz war im Batch-Modus fast perfekt).
"""

from __future__ import annotations

import logging

import numpy as np

from .asr import WhisperBackend
from .config import AsrConfig

log = logging.getLogger(__name__)


class FinalASR:
    def __init__(self, cfg: AsrConfig, language: str = "de"):
        self.backend = WhisperBackend(cfg, language)

    def transcribe_segment(self, audio: np.ndarray) -> str:
        """Segment-Audio (16 kHz mono, float32) -> finaler Text."""
        audio = np.ascontiguousarray(audio, dtype=np.float32)
        if audio.size < int(0.2 * 16000):          # < 200 ms: nichts Sinnvolles
            return ""
        try:
            segs, _info = self.backend.model.transcribe(
                audio,
                language=self.backend.language,
                beam_size=5,
                word_timestamps=False,             # Final-Text braucht keine Token-Zeiten
                condition_on_previous_text=False,
                vad_filter=True,                   # Stille/Klicks am Segmentrand raus
                vad_parameters={"min_silence_duration_ms": 500},
            )
            return " ".join(s.text.strip() for s in segs).strip()
        except Exception:
            log.exception("Finale ASR fehlgeschlagen")
            return ""
