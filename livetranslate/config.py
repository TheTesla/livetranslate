"""Configuration loading with defaults (config.yaml optional)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Dict, List

import yaml

# Whisper/ISO -> NLLB (FLORES-200) for common source languages.
ISO_TO_NLLB = {
    "de": "deu_Latn", "en": "eng_Latn", "fr": "fra_Latn", "es": "spa_Latn",
    "it": "ita_Latn", "pt": "por_Latn", "nl": "nld_Latn", "ru": "rus_Cyrl",
    "pl": "pol_Latn", "tr": "tur_Latn", "uk": "ukr_Cyrl", "cs": "ces_Latn",
    "sv": "swe_Latn", "da": "dan_Latn", "fi": "fin_Latn", "el": "ell_Grek",
    "hu": "hun_Latn", "ro": "ron_Latn", "ja": "jpn_Jpan", "ko": "kor_Hang",
    "zh": "zho_Hans", "ar": "arb_Arab", "hi": "hin_Deva", "th": "tha_Thai",
}


def to_nllb_code(code: str) -> str:
    """Accept 'de', 'deu_Latn' or 'German'-style NLLB codes and normalize."""
    code = (code or "").strip()
    if not code:
        raise ValueError("empty language code")
    if "_" in code:
        return code
    low = code.lower()
    if low in ISO_TO_NLLB:
        return ISO_TO_NLLB[low]
    raise ValueError(
        f"Unknown language code {code!r}; use an ISO code (de, en, ...) "
        f"or a FLORES-200 code (deu_Latn, ...)."
    )


@dataclass
class AudioConfig:
    sample_rate: int = 16000
    channels: int = 1
    block_size: int = 1024


@dataclass
class VadConfig:
    threshold: float = 0.5
    min_silence_ms: int = 150
    speech_pad_ms: int = 30


@dataclass
class SegmenterConfig:
    pause_finalize_s: float = 1.0
    sentence_finalize: bool = True
    min_words_sentence: int = 3
    max_segment_s: float = 30.0
    tail_pad_s: float = 0.15


@dataclass
class AsrConfig:
    model: str = "small"
    compute_type: str = "int8"
    device: str = "auto"
    cpu_threads: int = 8
    beam_size: int = 1
    # fast-model streaming knobs
    recompute_interval_s: float = 0.6
    min_new_audio_s: float = 0.35
    stability_window: float = 0.15


@dataclass
class TranslationConfig:
    enabled: bool = True
    model_repo: str = "entai2965/nllb-200-distilled-600M-ctranslate2"
    compute_type: str = "int8"
    device: str = "auto"
    beam_size: int = 1
    max_new_tokens: int = 256
    live_debounce_s: float = 0.7
    glossary_file: str = "glossary.json"


@dataclass
class LanguagesConfig:
    source: str = "de"
    targets: List[str] = field(default_factory=lambda: ["eng_Latn"])

    @property
    def source_nllb(self) -> str:
        return to_nllb_code(self.source)

    @property
    def target_nllb(self) -> List[str]:
        return [to_nllb_code(t) for t in self.targets]


@dataclass
class OutputConfig:
    dir: str = "out"
    srt_source: bool = True
    srt_targets: bool = True
    live_srt: bool = True
    jsonl_log: bool = True


@dataclass
class Config:
    audio: AudioConfig = field(default_factory=AudioConfig)
    vad: VadConfig = field(default_factory=VadConfig)
    segmenter: SegmenterConfig = field(default_factory=SegmenterConfig)
    fast_asr: AsrConfig = field(default_factory=lambda: AsrConfig(model="small", beam_size=1))
    final_asr: AsrConfig = field(default_factory=lambda: AsrConfig(model="medium", beam_size=5))
    translation: TranslationConfig = field(default_factory=TranslationConfig)
    languages: LanguagesConfig = field(default_factory=LanguagesConfig)
    output: OutputConfig = field(default_factory=OutputConfig)


def _merge(dc: Any, data: Dict[str, Any]) -> Any:
    """Set dataclass fields from a dict, ignoring unknown keys."""
    if not isinstance(data, dict):
        return dc
    for k, v in data.items():
        if hasattr(dc, k):
            setattr(dc, k, v)
    return dc


def load_config(path: str | None = None) -> Config:
    cfg = Config()
    if path and os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        _merge(cfg.audio, raw.get("audio", {}))
        _merge(cfg.vad, raw.get("vad", {}))
        _merge(cfg.segmenter, raw.get("segmenter", {}))
        _merge(cfg.fast_asr, raw.get("fast_asr", {}))
        _merge(cfg.final_asr, raw.get("final_asr", {}))
        _merge(cfg.translation, raw.get("translation", {}))
        _merge(cfg.languages, raw.get("languages", {}))
        _merge(cfg.output, raw.get("output", {}))
    return cfg
