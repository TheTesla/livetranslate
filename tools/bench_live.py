#!/usr/bin/env python
"""Live gegen nicht-live: gleiches Modell, gleiche Optionen, gleiches Audio.

.venv/bin/python tools/bench_live.py testaudio/vortrag_16k.wav            # nur fertiger Text (~8 min)
.venv/bin/python tools/bench_live.py testaudio/vortrag_16k.wav --preview  # alle 3-s-Takte (~25 min)
Dekodierschritte und Offline-Läufe werden in bench_stream/ zwischengespeichert: Ein
zweiter Lauf braucht die GPU nur für Fenster, die es noch nicht gab.
"""
import argparse
import functools
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
from livetranslate.asr.cuda import preload  # noqa: E402

preload()
from livetranslate.audio import SR, load_audio  # noqa: E402
from faster_whisper import WhisperModel  # noqa: E402
from metrics import score  # noqa: E402
from livetranslate.asr.seek_stream import SeekStreamer, WhisperStep, decode_options  # noqa: E402
from step_cache import CachedStep  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("audio")
ap.add_argument("--model", default="large-v3-turbo")
ap.add_argument("--compute", default="int8_float16")
ap.add_argument("--device", default="cuda")
ap.add_argument("--language", default="de")
ap.add_argument("--update", type=float, default=3.0)
ap.add_argument("--context", type=float, default=24.0)
ap.add_argument("--beam", type=int, default=5)
ap.add_argument("--limit", type=float, default=0)
ap.add_argument("--preview", action="store_true")
ap.add_argument("--max-diff", type=float, default=1.0, help="Ziel in Prozent WER")
a = ap.parse_args()

audio = load_audio(a.audio)
if a.limit:
    audio = audio[:int(a.limit * SR)]
out = ROOT / "bench_stream"
out.mkdir(exist_ok=True)
tag = f"{Path(a.audio).stem}.{a.model}.c{a.context:g}b{a.beam}" + (f".l{a.limit:g}" if a.limit else "")


@functools.cache
def model():
    return WhisperModel(a.model, device=a.device, compute_type=a.compute)


opts = decode_options(a.language, a.beam, a.context)

t0 = time.monotonic()
step = CachedStep(lambda: WhisperStep(model(), **opts), out / "steps.jsonl",
                  f"{a.model}|{a.device}|{a.compute}|{sorted(opts.items())}")
st = SeekStreamer(step, a.context)
up, lat, ticks = int(a.update * SR), [], []
for i in range(0, len(audio), up):
    t1 = time.monotonic()
    new = st.add_chunk(audio[i:i + up], preview=a.preview)
    ticks.append(time.monotonic() - t1)
    lat += [min(i + up, len(audio)) / SR - w.end for w in new]
st.flush()
print(f"live: {len(st.words)} Wörter in {time.monotonic() - t0:.0f}s "
      f"({step.hits} Schritte aus dem Cache, {step.misses} neu)", flush=True)
(out / f"{tag}.live.json").write_text(json.dumps(
    [[w.text, round(w.start, 2), round(w.end, 2)] for w in st.words], ensure_ascii=False))

ref_file = out / f"{tag}.offline.json"
if not ref_file.exists():
    t0 = time.monotonic()
    segs, _ = model().transcribe(audio, **opts)
    ws = [[w.word.strip(), round(w.start, 2), round(w.end, 2)] for s in segs for w in s.words or []]
    ref_file.write_text(json.dumps(ws, ensure_ascii=False))
    print(f"offline: {len(ws)} Wörter in {time.monotonic() - t0:.0f}s", flush=True)
ref = " ".join(w[0] for w in json.loads(ref_file.read_text()))
s = score(ref, st.committed_text)
lat.sort()
ticks.sort()
print({k: round(v, 2) for k, v in s.items()})
if lat:
    print(f"Verzögerung fertiger Text: median {lat[len(lat) // 2]:.1f}s max {lat[-1]:.1f}s")
if step.hits:
    print("Rechenzeiten nicht aussagekräftig (Cache)")
else:
    print(f"Rechenzeit pro Takt: median {ticks[len(ticks) // 2]:.2f}s p95 "
          f"{ticks[int(len(ticks) * .95)]:.2f}s max {ticks[-1]:.2f}s (Budget {a.update:g}s)")
ok = s["wer"] < a.max_diff
print(f"{'ZIEL ERREICHT' if ok else 'ZIEL VERFEHLT'}: {s['wer']:.2f} % (Grenze {a.max_diff:g} %)")
raise SystemExit(0 if ok else 1)
