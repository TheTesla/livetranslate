#!/usr/bin/env python
"""Übersetzung Deutsch -> Englisch/Spanisch gegen geprüften Text (FLEURS, chrF, höher = besser).

Aufruf: tools/eval_translate.py [Beam ...]    braucht `pip install sacrebleu`
und testaudio/fleurs_download/test{,_en_us,_es_419}.tsv. Nur Sätze aus `tune` (ungerade ID).
Qualität auf der GPU, Tempo danach auf der CPU (dort läuft die Übersetzung live).
"""
import csv
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sacrebleu.metrics import CHRF  # noqa: E402

from livetranslate.asr.cuda import preload  # noqa: E402

preload()
from livetranslate.translate import NllbTranslator  # noqa: E402

LIMIT = 80


def texts(name):
    path = ROOT / "testaudio" / "fleurs_download" / name
    return {int(r[0]): r[2] for r in csv.reader(path.open(), delimiter="\t", quoting=csv.QUOTE_NONE)}


de, en, es = texts("test.tsv"), texts("test_en_us.tsv"), texts("test_es_419.tsv")
ids = sorted(i for i in de.keys() & en.keys() & es.keys() if i % 2)[:LIMIT]
TARGETS = ["eng_Latn", "spa_Latn"]
gpu = NllbTranslator(device="cuda", compute_type="int8_float16")
cpu = NllbTranslator(device="cpu")
gpu.load()
cpu.load()
cpu.translate_all("Aufwärmen.", "deu_Latn", TARGETS)
for beam in map(int, sys.argv[1:] or ["2"]):
    gpu.beam_size = cpu.beam_size = beam
    out = [gpu.translate_all(de[i], "deu_Latn", TARGETS) for i in ids]
    score = [CHRF().corpus_score([o[k] for o in out], [[ref[i] for i in ids]]).score
             for k, ref in enumerate((en, es))]
    t0 = time.monotonic()
    for i in ids[:6]:
        cpu.translate_all(de[i], "deu_Latn", TARGETS)
    dt = (time.monotonic() - t0) / 6
    print(f"Beam {beam}: en {score[0]:.1f}  es {score[1]:.1f}  ({len(ids)} Sätze)  CPU {dt:.2f} s je Satz", flush=True)
