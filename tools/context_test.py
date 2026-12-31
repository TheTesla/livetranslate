#!/usr/bin/env python
"""Was braucht Cohere: Audio VOR oder NACH einem Wort?

An festen Stellen t werden die in den letzten 2 s vollständig gesprochenen Wörter geprüft,
dekodiert wird [t - davor, t + danach]. Vortrag: verglichen mit dem Cohere-Text aus langen
Fenstern (kein geprüfter Text!), fleurs_tune: mit dem menschlichen Referenztext.
"""
import difflib
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
from livetranslate.asr.cohere_step import CohereStep, load_cohere  # noqa: E402
from error_classes import load  # noqa: E402
from metrics import norm  # noqa: E402

SR, N = 16000, int(sys.argv[1]) if len(sys.argv) > 1 else 60
CONFIGS = [(12, 3), (2, 1), (4, 1), (2, 3)]
step = CohereStep(load_cohere(), "de", 24.0)
for stem in sys.argv[2].split(","):
    x, _ = sf.read(ROOT / "testaudio" / f"{stem}.wav", dtype="float32", frames=700 * SR)
    truth = [(t, w.start, w.end) for w in load(stem, "cohere2") for t in norm(w.text).split()]
    if stem != "vortrag_16k":           # Zeiten von Cohere, Wörter aus der Referenz
        ref = norm((ROOT / "testaudio" / f"{stem}.txt").read_text()).split()
        timed = []
        for op, i, j, k, l in difflib.SequenceMatcher(
                None, ref, [t for t, _, _ in truth], autojunk=False).get_opcodes():
            for n in range(i, j):
                q = min(k + n - i, len(truth) - 1)
                timed.append((ref[n], *truth[q][1:]))
        truth = timed
    points = np.linspace(20, len(x) / SR - 10, N)
    for before, after in CONFIGS:
        ok = total = 0
        spent = time.time()
        for t in points:
            want = [w for w, a, b in truth if a >= t - 2 and b <= t]
            lo = t - before
            got = [q for w in step.decode(x[int(lo * SR):int((t + after) * SR)])
                   if t - 2.5 <= lo + (w.start + w.end) / 2 <= t + .5 for q in norm(w.text).split()]
            total += len(want)
            ok += sum(m.size for m in difflib.SequenceMatcher(
                None, want, got, autojunk=False).get_matching_blocks())
        print(f"{stem:12} davor {before:>2} s, danach {after:>3} s: "
              f"{100 * (1 - ok / total):5.1f} % falsch/fehlend von {total} Wörtern "
              f"({(time.time() - spent) / N:.1f} s je Fenster)", flush=True)
