#!/usr/bin/env python
"""Latenz von livetranslate.py messen: Wie lange nach dem Aussprechen erscheint ein Wort?

.venv/bin/python tools/latency.py testaudio/clip.wav bezug.json --fast
Spielt die Datei in Echtzeit ab und liest die Ausgabe mit. bezug.json: Wörter mit Zeiten
(bench_stream/*.words.*.json). "sichtbar" = in Vorschau oder fertigem Text, "endgültig" =
im fertigen Text. Weitere Optionen gehen an livetranslate.py.
"""
import difflib
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

from metrics import norm

ROOT = Path(__file__).resolve().parents[1]
wav, ref, *opts = sys.argv[1:]
dur = sf.info(wav).duration
R = [(t, w[2]) for w in json.loads(Path(ref).read_text())["words"] if w[2] < dur - 1
     for t in norm(w[0]).split()]
tokens = [t for t, _ in R]
seen, final = {}, {}
done, t0, log = [], None, []


def mark(words, now, store):
    for a, b, n in difflib.SequenceMatcher(None, tokens, words, autojunk=False).get_matching_blocks():
        for k in range(a, a + n):
            if n >= 2 and R[k][1] <= now + 0.3:         # Einzeltreffer sind oft Zufall
                store.setdefault(k, now - R[k][1])


p = subprocess.Popen([sys.executable, "-u", str(ROOT / "livetranslate.py"), "--file", wav, *opts],
                     stdout=subprocess.PIPE, text=True, cwd=ROOT)
for line in p.stdout:
    now = time.monotonic()
    if "Strg+C beendet" in line:
        t0 = now
    if t0 is not None:
        log.append((now - t0, line.rstrip("\n")))
if p.wait():
    sys.exit(p.returncode)
for now, line in log:
    if "STROM (final)" in line:
        break
    if m := re.match(r"\[#\d+ .*?\) \+(.*)", line):
        if "Rückstand" in line and not m[1].startswith("—"):
            done += norm(m[1].split(" ⚠")[0]).split()
            mark(done, now, final)
            mark(done, now, seen)
    elif "Vorschau: " in line:
        mark(done + norm(line.split("Vorschau: ", 1)[1]).split(), now, seen)
for name, store in (("sichtbar", seen), ("endgültig", final)):
    v = np.array(list(store.values()))
    print(f"{name:10} Median {np.median(v):5.1f}s  p90 {np.percentile(v, 90):5.1f}s  "
          f"max {v.max():5.1f}s  ({len(v)}/{len(R)} Wörter)")
never = [k for k in final if abs(seen[k] - final[k]) < 0.05]
print(f"{len(never)} Wörter standen nie so in der Vorschau (anders erkannt), z. B. "
      f"{[tokens[k] for k in never[:12]]}")
v = np.array([seen[k] for k in seen if k not in set(never)])
print(f"sichtbar ohne diese: Median {np.median(v):.1f}s  p90 {np.percentile(v, 90):.1f}s  max {v.max():.1f}s")
gaps = np.diff([t for t, x in log if "Vorschau: " in x])
print(f"Abstand der Vorschauen: Median {np.median(gaps):.1f}s  p90 {np.percentile(gaps, 90):.1f}s  max {gaps.max():.1f}s")
print([x for _, x in log if "verworfen" in x][-1])
