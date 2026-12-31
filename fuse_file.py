#!/usr/bin/env python
"""Datei transkribieren; mit mehreren Modellen auch fusionieren.

.venv/bin/python fuse_file.py vortrag.wav --out text.txt
.venv/bin/python fuse_file.py vortrag.wav --models cohere,large-v3-turbo,medium@cpu:w0.8

Jedes Modell bekommt die ganze Datei. Es ist immer nur EIN Modell geladen.
"""
import argparse
import gc
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT)]
from livetranslate.asr.cuda import preload  # noqa: E402

preload()
from livetranslate.asr.fuse import DEFAULT_MODELS, FWord, ModelSpec, fuse_all  # noqa: E402
from livetranslate.asr.seek_stream import SR, SeekStreamer, decode_options  # noqa: E402
from livetranslate.audio import load_audio  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description="Datei → mehrere Whisper-Modelle → ein Text")
    ap.add_argument("audio")
    ap.add_argument("--models", default=DEFAULT_MODELS,
                    help="name[@cpu][:compute][:bN][:wGewicht], mit Komma getrennt")
    ap.add_argument("--language", default="de")
    ap.add_argument("--threads", type=int, default=8, help="CPU-Threads für @cpu")
    ap.add_argument("--out", help="Text in diese Datei schreiben")
    a = ap.parse_args()
    specs = [ModelSpec.parse(m) for m in a.models.split(",")]
    audio = load_audio(a.audio)
    texts = []
    for spec in specs:
        t0 = time.monotonic()
        if spec.name == "cohere":           # dieselben Schritte wie live
            streamer = SeekStreamer(spec.step(a.language, 24, a.threads), 24.0)
            streamer.add_chunk(audio, preview=False)
            streamer.flush()
            texts.append([FWord(w.text, w.start, w.end, w.prob) for w in streamer.words])
            del streamer
        else:
            model = spec.load(a.threads)
            segs, _ = model.transcribe(audio, **decode_options(a.language, spec.beam, 30))
            texts.append([FWord(w.word.strip(), w.start, w.end, w.probability)
                          for s in segs for w in s.words or [] if w.word.strip()])
            del model, segs
        gc.collect()
        print(f"{spec.name}@{spec.device}: {len(texts[-1])} Wörter, "
              f"{len(audio) / SR:.0f}s Audio in {time.monotonic() - t0:.0f}s", file=sys.stderr)
    text = " ".join(w.text for w in fuse_all(texts, [s.weight for s in specs]))
    if a.out:
        Path(a.out).write_text(text + "\n", encoding="utf-8")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
