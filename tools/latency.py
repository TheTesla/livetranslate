#!/usr/bin/env python
"""Latenz messen: Wie lange nach dem Aussprechen erscheint ein Wort?

.venv/bin/python tools/latency.py testaudio/clip.wav bezug.json rolling [Takt]
Spielt die Datei in Echtzeit ab (accurate, fast oder rolling) und liest die Ereignisse mit. bezug.json: Wörter mit Zeiten
(bench_stream/*.words.*.json). "sichtbar" = in Vorschau oder fertigem Text, "endgültig" =
im fertigen Text.
"""
import difflib
import json
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path[:0] = [str(Path(__file__).resolve().parents[1])]
from livetranslate.session import Session, Settings  # noqa: E402
from metrics import norm  # noqa: E402

wav, ref, mode, *update = sys.argv[1:]
dur = sf.info(wav).duration
R = [(t, w[2]) for w in json.loads(Path(ref).read_text())["words"] if w[2] < dur - 1
     for t in norm(w[0]).split()]
tokens = [t for t, _ in R]
seen, final = {}, {}
done, t0 = [], []


def mark(words, now, store):
    for a, b, n in difflib.SequenceMatcher(None, tokens, words, autojunk=False).get_matching_blocks():
        for k in range(a, a + n):
            if n >= 2 and R[k][1] <= now + 0.3:         # Einzeltreffer sind oft Zufall
                store.setdefault(k, now - R[k][1])


s = Settings(mode=mode, source=wav, update=float(update[0]) if update else None)
session, preview, dropped = Session(s), [], []


def on(e):
    now = time.monotonic() - t0[0] if t0 else 0.0
    if e.kind == "state" and e.data["state"] == "running":
        t0.append(time.monotonic())
    elif e.kind == "final":
        done.extend(norm(e.data["text"]).split())
        mark(done, now, final)
        mark(done, now, seen)
    elif e.kind == "preview" and e.data["text"]:
        preview.append(now)
        mark(done + norm(e.data["text"]).split(), now, seen)
    elif e.kind in ("warning", "error"):
        print("⚠", e.data["text"])


session.subscribe(on)
session.start()
session.join()
for name, store in (("sichtbar", seen), ("endgültig", final)):
    v = np.array(list(store.values()))
    print(f"{name:10} Median {np.median(v):5.1f}s  p90 {np.percentile(v, 90):5.1f}s  "
          f"max {v.max():5.1f}s  ({len(v)}/{len(R)} Wörter)")
never = [k for k in final if abs(seen[k] - final[k]) < 0.05]
print(f"{len(never)} Wörter standen nie so in der Vorschau (anders erkannt), z. B. "
      f"{[tokens[k] for k in never[:12]]}")
v = np.array([seen[k] for k in seen if k not in set(never)])
print(f"sichtbar ohne diese: Median {np.median(v):.1f}s  p90 {np.percentile(v, 90):.1f}s  max {v.max():.1f}s")
gaps = np.diff(preview)
print(f"Abstand der Vorschauen: Median {np.median(gaps):.1f}s  p90 {np.percentile(gaps, 90):.1f}s  max {gaps.max():.1f}s")
