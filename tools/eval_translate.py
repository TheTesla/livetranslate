#!/usr/bin/env python
"""Übersetzung Deutsch -> Englisch/Spanisch gegen geprüften Text (FLEURS, chrF, höher = besser).

Aufruf: tools/eval_translate.py [opus|hy-mt3|nllb ...]    braucht `pip install sacrebleu`
und testaudio/fleurs_download/test{,_en_us,_es_419}.tsv. Nur Sätze aus `tune` (ungerade ID).
Gemessen wird so, wie es live läuft: Satz für Satz, beide Sprachen, auf demselben Gerät.
"""
import csv
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sacrebleu.metrics import CHRF  # noqa: E402

from livetranslate import translate  # noqa: E402

LIMIT = 80


def texts(name):
    path = ROOT / "testaudio" / "fleurs_download" / name
    return {int(r[0]): r[2] for r in csv.reader(path.open(), delimiter="\t", quoting=csv.QUOTE_NONE)}


refs = {"en": texts("test_en_us.tsv"), "es": texts("test_es_419.tsv")}
de = texts("test.tsv")
ids = sorted(i for i in de.keys() & refs["en"].keys() & refs["es"].keys() if i % 2)[:LIMIT]
for name in sys.argv[1:] or ["opus"]:
    mt = translate.create(name, ["de"], list(refs))
    mt.load()
    mt.translate("Aufwärmen.", "de", list(refs))
    out, seconds = [], []
    for i in ids:
        t0 = time.monotonic()
        out.append(mt.translate(de[i], "de", list(refs)))
        seconds.append(time.monotonic() - t0)
    score = {k: CHRF().corpus_score([o[n] for o in out], [[ref[i] for i in ids]]).score
             for n, (k, ref) in enumerate(refs.items())}
    print(f"{name}: en {score['en']:.1f}  es {score['es']:.1f}  ({len(ids)} Sätze)  "
          f"Median {statistics.median(seconds):.2f} s je Satz, längster {max(seconds):.2f} s", flush=True)
