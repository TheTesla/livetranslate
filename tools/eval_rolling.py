#!/usr/bin/env python
"""rolling.py an zwischengespeicherten Fenstern prüfen (ohne GPU).

.venv/bin/python tools/eval_rolling.py fleurs_tune [vortrag_16k]
Ohne geprüften Text wird mit dem Cohere-Text aus langen Fenstern verglichen.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
from error_classes import load  # noqa: E402
from metrics import score  # noqa: E402
from livetranslate.asr.rolling import RollingCommit  # noqa: E402
from livetranslate.asr.seek_stream import TimedWord  # noqa: E402

for stem in sys.argv[1:]:
    rows = [json.loads(x) for x in (ROOT / f"bench_stream/{stem}.rolling14.jsonl").open()]
    truth = ROOT / "testaudio" / f"{stem}.txt"
    long = " ".join(w.text for w in load(stem, "cohere2") if w.end <= rows[-1]["t"])
    ref = truth.read_text() if truth.exists() else long
    print(f"{stem}: {len(rows)} Fenster, Vergleich mit "
          f"{'geprüftem Text' if truth.exists() else 'Cohere aus langen Fenstern'}; "
          f"lange Fenster selbst {score(ref, long)['wer']:.2f} %")
    for look in (0.3, 0.5, 1.0, 1.5, 2.0, 3.0):
        rc, delay = RollingCommit(look), []
        for i, row in enumerate(rows):
            new = rc.add([TimedWord(*w) for w in row["w"]], row["t"], final=i == len(rows) - 1)
            delay += [row["t"] - w.end for w in new]
        s = score(ref, " ".join(w.text for w in rc.words))
        print(f"  Vorlauf {look:.1f} s: WER {s['wer']:.2f} (fehlt {s['del']:.2f}, zu viel {s['ins']:.2f}, "
              f"falsch {s['sub']:.2f}, doppelt {s['dup']}); endgültig nach Median "
              f"{np.median(delay):.1f} s, 95 % in {np.percentile(delay, 95):.1f} s + Rechenzeit")
