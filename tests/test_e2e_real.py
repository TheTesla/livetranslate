"""End-to-end smoke test with real models: generates German speech via
espeak-ng, replays it through the full pipeline (fast ASR -> segmenter ->
final ASR -> NLLB translation) and asserts subtitles + SRTs are produced.

Run:  .venv/bin/python -m pytest tests/test_e2e_real.py -q -s
Downloads ~1 GB of models on first run (HF cache).
"""

import os
import subprocess
import sys
import tempfile

import numpy as np
import pytest

pytestmark = pytest.mark.real_models  # deselect with -m "not real_models"


def _make_speech_wav(path: str, sentences: list[str], gap_s: float = 1.5) -> None:
    """Render each sentence with espeak-ng into its own wav, join with silence."""
    import soundfile as sf

    sr = 16000
    pieces = []
    for s in sentences:
        tmp = path + ".part.wav"
        subprocess.run(
            ["espeak-ng", "-v", "de", "-s", "150", "-w", tmp, s],
            check=True, capture_output=True,
        )
        import soundfile as sf2
        data, esr = sf2.read(tmp, dtype="float32")
        if esr != sr:
            n = int(len(data) * sr / esr)
            data = np.interp(np.linspace(0, len(data) - 1, n), np.arange(len(data)), data)
        pieces.append(data.astype(np.float32))
        pieces.append(np.zeros(int(gap_s * sr), dtype=np.float32))
        os.unlink(tmp)
    audio = np.concatenate(pieces)
    sf.write(path, audio, sr)


@pytest.fixture(scope="module")
def speech_wav(tmp_path_factory):
    path = str(tmp_path_factory.mktemp("e2e") / "speech.wav")
    _make_speech_wav(path, [
        "Heute zeige ich euch den MKR WAN 1310.",
        "Danach schauen wir uns LoRaWAN an.",
    ])
    return path


def test_e2e_real_models(speech_wav, tmp_path):
    from livetranslate.audio import file_source
    from livetranslate.config import load_config
    from livetranslate.pipeline import Pipeline
    from livetranslate.subtitles import SubtitleState

    cfg = load_config("config.yaml")
    cfg.output.dir = str(tmp_path / "out")
    cfg.fast_asr.model = "small"
    cfg.final_asr.model = "small"      # keep smoke test cheap; medium in production
    cfg.languages.source = "de"
    cfg.languages.targets = ["eng_Latn"]
    cfg.segmenter.pause_finalize_s = 1.0

    subs = SubtitleState(
        targets=cfg.languages.target_nllb, out_dir=cfg.output.dir,
        srt_source=True, srt_targets=True, jsonl_log=True, source_label="de",
    )
    pipe = Pipeline(cfg, subs)

    src, join_fn = file_source(speech_wav, sample_rate=cfg.audio.sample_rate,
                               block_size=cfg.audio.block_size, realtime=True)
    pipe.run(src, join_fn)

    finals = subs.finals
    assert finals, "pipeline produced no final segments"
    texts = " ".join(f.text.lower() for f in finals)
    assert "mkr" in texts or "lorawan" in texts or "heute" in texts or "danach" in texts
    translated = " ".join(f.translations.get("eng_Latn", "") for f in finals)
    assert translated.strip(), "no translations produced"

    srt = open(os.path.join(cfg.output.dir, "livetranslate.srt"), encoding="utf-8").read()
    assert "-->" in srt
    srt_en = open(os.path.join(cfg.output.dir, "livetranslate.eng_Latn.srt"), encoding="utf-8").read()
    assert "-->" in srt_en and srt_en.strip() != ""

    print("\n=== finals ===")
    for f in finals:
        print(f"[{f.reason}] {f.text}  ->  {f.translations.get('eng_Latn','')}")
