"""Qualitätsvergleich: Live-Pipeline vs. large-v3-Batch-Referenz (WER-Messung).

Läuft die Teil-2-Pipeline über eine Testdatei und vergleicht das Ergebnis mit
einem Batch-Lauf von large-v3 (beste verfügbare lokale Grundwahrheit).

Aufruf: .venv/bin/python compare_quality.py [audio.wav] [--model small|medium]
"""

import argparse
import ctypes
import glob
import io
import re
import sys
import time
import unicodedata
from pathlib import Path

for _lib in ("cublas", "cudnn"):
    for _so in sorted(glob.glob(str(Path(".venv/lib/python3.12/site-packages/nvidia") / _lib / "lib" / "lib*.so*"))):
        try:
            ctypes.CDLL(_so, mode=ctypes.RTLD_GLOBAL)
        except OSError:
            pass

sys.path.insert(0, str(Path(__file__).resolve().parent))

from faster_whisper import WhisperModel  # noqa: E402
import jiwer  # noqa: E402
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402

from livetranslate.audio_source import FileSource  # noqa: E402
from livetranslate.config import AsrConfig  # noqa: E402
from livetranslate.segmenter2 import Segmenter  # noqa: E402
from livetranslate.stt_stream import WhisperStreamingSTT  # noqa: E402


def normalize(text: str) -> str:
    """WER-Fairness: Kleinzeichen, Interpunktion raus, Umlaute behalten."""
    text = text.lower()
    text = re.sub(r"[^\w\säöüß]", " ", text, flags=re.UNICODE)
    return re.sub(r"\s+", " ", text).strip()


def reference_transcribe(audio16: np.ndarray, sr: int) -> str:
    m = WhisperModel("large-v3", device="cuda", compute_type="int8_float16")
    segs, info = m.transcribe(audio16, language="de", beam_size=5,
                              condition_on_previous_text=False)
    return " ".join(s.text.strip() for s in segs)


def live_transcribe(path: str, model: str, interval: float = 1.0,
                    min_new: float = 0.3) -> tuple[str, float]:
    cfg = AsrConfig(model=model, compute_type="int8_float16", device="cuda",
                    cpu_threads=8, beam_size=5)
    stt = WhisperStreamingSTT(cfg, language="de", redecode_interval_s=interval,
                              min_new_audio_s=min_new)
    seg = Segmenter(pause_finalize_s=1.0, min_duration_s=0.0)

    texts: list[str] = []
    src = FileSource(path, speed=0)
    try:
        for frame in src.frames():
            upd = stt.feed(frame)
            for s in seg.add(upd.new_stable):
                texts.append(s.text)
                stt.reset()
            for s in seg.tick(frame.end_time):
                texts.append(s.text)
                stt.reset()
            # Pause → STT flushen, damit das Segment vollständig ist. Die
            # Pause-Uhr läuft am Dekodier-Frontier (nicht Stream-Zeit), damit
            # sie während des Commit-Lags nicht zu früh feuert.
            if seg.pause_pending(stt.decode_frontier()):
                pending = stt.flush()
                for s in seg.add_flush(pending.new_stable):
                    texts.append(s.text)
                    stt.reset()
                for s in seg.tick(frame.end_time):
                    texts.append(s.text)
                    stt.reset()
        final = stt.flush()
        for s in seg.add(final.new_stable):
            texts.append(s.text)
            stt.reset()
        last = seg.flush()
        if last:
            texts.append(last.text)
    finally:
        src.close()
    return " ".join(texts), time.monotonic()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("audio", nargs="?", default="testaudio/test.wav")
    ap.add_argument("--model", default="medium")
    ap.add_argument("--interval", type=float, default=1.0)
    ap.add_argument("--min-new", type=float, default=0.3,
                    help="min_new_audio_s: Minimum an neuem Audio pro Dekodierlauf")
    args = ap.parse_args()

    d, sr = sf.read(args.audio, dtype="float32")
    if d.ndim > 1:
        d = d.mean(axis=1)
    n16 = int(len(d) * 16000 / sr)
    audio16 = np.interp(np.linspace(0, len(d) - 1, n16), np.arange(len(d)), d).astype(np.float32)

    print("Referenz (large-v3 batch) läuft …")
    t0 = time.monotonic()
    ref = reference_transcribe(audio16, 16000)
    print(f"  ({time.monotonic() - t0:.0f}s)\n  {ref}\n")

    print(f"Live-Pipeline ({args.model}, beam 5, interval={args.interval}) läuft …")
    t0 = time.monotonic()
    live, _ = live_transcribe(args.audio, args.model, args.interval, args.min_new)
    print(f"  ({time.monotonic() - t0:.0f}s)\n  {live}\n")

    ref_n, live_n = normalize(ref), normalize(live)
    wer = jiwer.wer(ref_n, live_n)
    print("=" * 60)
    print(f"WER (Live vs. large-v3-Referenz): {wer * 100:.1f} %")
    print("(Füllwörter/Halluzinationen am Anfang treiben WER hoch;")
    print(" sinngemäß richtige Segmente zählen trotzdem als Fehler.)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
