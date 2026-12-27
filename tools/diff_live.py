#!/usr/bin/env python
"""Zeigt, WO live und offline abweichen, und vergleicht beide mit weiteren Transkripten.

.venv/bin/python tools/diff_live.py bench_stream/<tag> [referenz.txt|.json …]
(<tag> ohne .live.json/.offline.json; braucht keine GPU)
"""
import difflib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from metrics import load_ref, norm, score  # noqa: E402

tag, refs = sys.argv[1], sys.argv[2:]
live, off = (json.loads(Path(f"{tag}.{k}.json").read_text()) for k in ("live", "offline"))


def flat(words):
    return [(p, s) for t, s, _ in words for p in norm(t).split()]


L, O = flat(live), flat(off)
a, b = [w for w, _ in O], [w for w, _ in L]
for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
    if op != "equal":
        t = O[min(i1, len(O) - 1)][1]
        print(f"{t:7.1f}s  {' '.join(a[i1:i2])!r} -> {' '.join(b[j1:j2])!r}")
text = {"live": " ".join(b), "offline": " ".join(a)}
print("live gegen offline:", {k: round(v, 2) for k, v in score(text["offline"], text["live"]).items()})
for r in refs:
    for k, t in text.items():
        s = score(load_ref(r), t)
        print(f"{k:8} gegen {Path(r).name}: {s['wer']:.2f} %")
