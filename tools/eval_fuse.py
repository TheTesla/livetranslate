#!/usr/bin/env python
"""Fusion gegen menschlich geprüften Text messen (ohne GPU).

.venv/bin/python tools/eval_fuse.py            # tune: Einstellungen vergleichen, test: gewählte messen
"""
import itertools
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
from livetranslate.asr.fuse import FWord, fuse_all  # noqa: E402
from metrics import score  # noqa: E402

MODELS = ["large-v3-turbo", "large-v3", "medium"]



def load(stem, model, ctx=30):
    raw = json.loads((ROOT / "bench_stream" / f"{stem}.words.{model}.c{ctx}.json").read_text())
    return [FWord(*w) for w in raw["words"]]


def run(job):
    stem, models, weights, null = job
    ref = (ROOT / "testaudio" / f"{stem}.txt").read_text()
    s = score(ref, " ".join(w.text for w in fuse_all([load(stem, m) for m in models], weights, null)))
    return job, s


def main():
    with ProcessPoolExecutor(8) as ex:
        for stem in ("fleurs_tune", "fleurs_test"):
            ref = (ROOT / "testaudio" / f"{stem}.txt").read_text()
            for m in MODELS:
                s = score(ref, " ".join(w.text for w in load(stem, m)))
                print(f"{stem} {m:16} WER {s['wer']:5.2f}  del {s['del']:.2f} ins {s['ins']:.2f} sub {s['sub']:.2f}  n={s['n']}")
        weights3 = [(1, 1, 1), (1, 1.2, .8), (1, 1.2, .6), (1, 1.5, .8), (1.2, 1, .8), (1.2, 1.2, .5)]
        weights2 = [(1, 1), (1, 1.2), (1.2, 1), (1, 1.5)]
        for models, weights in ((MODELS, weights3), (MODELS[:2], weights2)):
            grid = list(itertools.product(weights, (.3, .5, .7)))
            tune = list(ex.map(run, [("fleurs_tune", models, w, n) for w, n in grid]))
            for (_, _, w, n), s in sorted(tune, key=lambda x: x[1]["wer"]):
                print(f"  tune {len(models)} Modelle {w} null={n}: {s['wer']:.2f}")
            best = min(tune, key=lambda x: x[1]["wer"])[0]
            _, s = run(("fleurs_test", *best[1:]))
            print(f"TEST {len(models)} Modelle, gewählt {best[2:]}: WER {s['wer']:.2f}  "
                  f"del {s['del']:.2f} ins {s['ins']:.2f} sub {s['sub']:.2f}")


if __name__ == "__main__":
    main()
