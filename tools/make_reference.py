#!/usr/bin/env python
"""Ganze Datei durch ein oder mehrere Modelle (nacheinander), Wörter mit Zeit + Konfidenz.

.venv/bin/python tools/make_reference.py testaudio/a.wav testaudio/b.wav --models large-v3-turbo,large-v3
Ergebnis: bench_stream/<audio>.words.<modell>.c30.json (vorhandene werden übersprungen)
"""
import argparse
import json
import resource
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
from livetranslate.asr.cuda import preload  # noqa: E402

preload()
from livetranslate.audio import SR, load_audio  # noqa: E402
from faster_whisper import WhisperModel  # noqa: E402
from livetranslate.asr.seek_stream import decode_options  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("audio", nargs="+")
ap.add_argument("--models", default="large-v3-turbo,large-v3,medium")
ap.add_argument("--compute", default="int8_float16")
ap.add_argument("--device", default="cuda")
ap.add_argument("--language", default="de")
ap.add_argument("--beam", type=int, default=5)
ap.add_argument("--threads", type=int, default=8, help="nur für --device cpu")
ap.add_argument("--context", type=int, default=30)
a = ap.parse_args()
# int8 und int8_float16 haben dieselben Gewichte -> ohne Zusatz im Namen
tag = ("" if a.compute.startswith("int8") else f"-{a.compute}") + ("" if a.beam == 5 else f"-b{a.beam}")
for name in a.models.split(","):
    model = None
    for path in a.audio:
        out = ROOT / "bench_stream" / f"{Path(path).stem}.words.{name}{tag}.c{a.context}.json"
        if out.exists():
            continue
        model = model or WhisperModel(name, device=a.device, compute_type=a.compute,
                                      cpu_threads=a.threads)
        audio, t0 = load_audio(path), time.monotonic()
        segs, _ = model.transcribe(audio, **decode_options(a.language, a.beam, a.context))
        words = [[w.word.strip(), round(w.start, 2), round(w.end, 2), round(w.probability, 3)]
                 for s in segs for w in s.words or [] if w.word.strip()]
        out.parent.mkdir(exist_ok=True)
        out.write_text(json.dumps({"words": words}, ensure_ascii=False))
        print(f"{out.name}: {len(audio) / SR:.0f}s Audio in {time.monotonic() - t0:.0f}s, "
              f"RAM max {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.1f} GB", flush=True)
