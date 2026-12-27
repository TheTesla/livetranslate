#!/usr/bin/env python
"""Testaudio mit menschlich geprüftem Text: FLEURS Deutsch (Google, CC-BY 4.0).

Hängt Sätze zu testaudio/fleurs_{tune,test}.wav zusammen (Text: gleichnamige .txt).
holdout = alle übrigen Sätze (nach testaudio/fleurs_holdout.*), erst ganz zum Schluss messen.
tune = zum Einstellen, test = nur zum Messen; keine Satz-ID kommt in beiden vor.
"""
import csv
import io
import sys
import tarfile
import urllib.request
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
URL = "https://huggingface.co/datasets/google/fleurs/resolve/main/data/de_de/"
SR, MINUTES = 16000, float(sys.argv[1]) if len(sys.argv) > 1 else 12
cache = ROOT / "testaudio" / "fleurs_download"
cache.mkdir(parents=True, exist_ok=True)
for name in ("test.tsv", "audio/test.tar.gz"):
    target = cache / Path(name).name
    if not target.exists():
        tmp = target.with_suffix(".part")
        urllib.request.urlretrieve(URL + name, tmp)
        tmp.rename(target)
rows = {}
for r in csv.reader((cache / "test.tsv").open(), delimiter="\t", quoting=csv.QUOTE_NONE):
    rows[r[1]] = (int(r[0]), r[2])              # Datei -> (Satz-ID, Originaltext)
parts = {"tune": [], "test": [], "holdout": []}
texts = {"tune": [], "test": [], "holdout": []}
used = set()
rest = {}


def add(split, tar, m, text):
    x, sr = sf.read(io.BytesIO(tar.extractfile(m).read()), dtype="float32")
    assert sr == SR
    x = x / max(1e-3, np.abs(x).max()) * 0.5
    parts[split] += [x, np.zeros(int(0.4 * SR), np.float32)]
    texts[split].append(text)


with tarfile.open(cache / "test.tar.gz") as tar:     # nur lesen, nichts entpacken
    for m in tar:
        name = Path(m.name).name
        if name not in rows or rows[name][0] in used:
            continue
        sid, text = rows[name]
        split = "tune" if sid % 2 else "test"
        if sum(map(len, parts[split])) > MINUTES * 60 * SR:
            rest.setdefault(sid, (name, text))       # eine Aufnahme je übrigem Satz
            continue
        used.add(sid)
        add(split, tar, m, text)
    members = {Path(m.name).name: m for m in tar.getmembers()}
    for sid, (name, text) in rest.items():
        if sid not in used:
            add("holdout", tar, members[name], text)
for split in parts:
    x = np.concatenate(parts[split])
    sf.write(ROOT / "testaudio" / f"fleurs_{split}.wav", x, SR, subtype="FLOAT")
    (ROOT / "testaudio" / f"fleurs_{split}.txt").write_text(" ".join(texts[split]) + "\n")
    print(split, f"{len(x) / SR / 60:.1f} min, {len(texts[split])} Sätze")
