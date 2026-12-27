"""ASR backends: fast streaming model + slower final model (faster-whisper)."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from .config import AsrConfig

log = logging.getLogger(__name__)


@dataclass
class Word:
    text: str
    start: float
    end: float


class WhisperBackend:
    """Thin wrapper around faster-whisper with CPU/GPU auto selection."""

    def __init__(self, cfg: AsrConfig, language: str):
        if cfg.device != "cpu":
            from .cuda import preload
            preload()                  # muss vor dem ersten GPU-Zugriff passieren
        import ctranslate2

        from faster_whisper import WhisperModel

        self.cfg = cfg
        self.language = None if language in ("", "auto") else language
        if cfg.device == "cuda" and ctranslate2.get_cuda_device_count() == 0:
            raise RuntimeError(
                "device=cuda angefordert, aber keine CUDA-fähige GPU verfügbar "
                "(ctranslate2.get_cuda_device_count()==0). Gerät explizit wählen "
                "statt stillschweigend auf CPU auszuweichen."
            )
        self.model = WhisperModel(
            cfg.model,
            device=cfg.device,
            compute_type=cfg.compute_type,
            cpu_threads=cfg.cpu_threads,
        )
        # Verifikation nach dem Laden: das innere CTranslate2-Modell trägt das
        # echte device (WhisperModel selbst hat kein .device-Attribut).
        actual = str(getattr(getattr(self.model, "model", None), "device", ""))
        if cfg.device == "cuda" and "cuda" not in actual:
            raise RuntimeError(
                f"WhisperModel lief auf {actual!r} statt 'cuda' — GPU-Initialisierung "
                "fehlgeschlagen (typisch: fehlende cu12-Bibliotheken bzw. "
                "fehlgeschlagener ctypes-Preload)."
            )
        log.info(
            "ASR model %s loaded (device=%s, compute=%s)",
            cfg.model, actual, cfg.compute_type,
        )

    def transcribe_words(self, audio: np.ndarray, beam_size: Optional[int] = None,
                         initial_prompt: Optional[str] = None) -> List[Word]:
        """Transcribe float32 16 kHz mono audio; return word-level timestamps."""
        audio = np.ascontiguousarray(audio, dtype=np.float32)
        if audio.size == 0:
            return []
        segments, _info = self.model.transcribe(
            audio,
            language=self.language,
            beam_size=beam_size if beam_size is not None else self.cfg.beam_size,
            word_timestamps=True,
            condition_on_previous_text=False,
            vad_filter=False,          # we run VAD ourselves upstream
            initial_prompt=initial_prompt or None,
        )
        words: List[Word] = []
        for seg in segments:
            for w in (seg.words or []):
                text = (w.word or "").strip()
                if text:
                    words.append(Word(text, float(w.start), float(w.end)))
        return words


def stable_prefix(prev: List[Word], cur: List[Word], window: float = 0.15) -> int:
    """Length of the common prefix of two word hypotheses.

    A word counts as the same when its text matches (case-insensitive) and its
    start time drifted less than `window` seconds.
    """
    n = 0
    for a, b in zip(prev, cur):
        if a.text.lower().strip(".,!?;:") == b.text.lower().strip(".,!?;:") \
           and abs(a.start - b.start) <= window:
            n += 1
        else:
            break
    return n
