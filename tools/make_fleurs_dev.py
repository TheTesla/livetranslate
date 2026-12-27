#!/usr/bin/env python
"""Frische Sätze aus FLEURS `dev` (testaudio/fleurs_dev.*), nur zum Bestätigen von Ergebnissen.

Eine Aufnahme je Satz, kein Satz aus dem `test`-Teil (tune/test/holdout), höchstens 25 min.
"""
import csv
import io
import tarfile
import urllib.request
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
URL = "https://huggingface.co/datasets/google/fleurs/resolve/main/data/de_de/"
SR, MINUTES = 16000, 25
cache = ROOT / "testaudio" / "fleurs_download"
for name in ("dev.tsv", "audio/dev.tar.gz"):
    target = cache / Path(name).name
    if not target.exists():
        tmp = target.with_suffix(".part")
        urllib.request.urlretrieve(URL + name, tmp)
        tmp.rename(target)


def read(split):
    with (cache / f"{split}.tsv").open() as f:
        return list(csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE))


used = {r[2] for r in read("test")}
rows = {r[1]: r[2] for r in read("dev")}
parts, texts = [], []
with tarfile.open(cache / "dev.tar.gz") as tar:
    for m in tar:
        text = rows.get(Path(m.name).name)
        if text is None or text in used or sum(map(len, parts)) > MINUTES * 60 * SR:
            continue
        used.add(text)
        x, sr = sf.read(io.BytesIO(tar.extractfile(m).read()), dtype="float32")
        assert sr == SR
        parts += [x / max(1e-3, np.abs(x).max()) * 0.5, np.zeros(int(0.4 * SR), np.float32)]
        texts.append(text)
x = np.concatenate(parts)
sf.write(ROOT / "testaudio" / "fleurs_dev.wav", x, SR, subtype="FLOAT")
(ROOT / "testaudio" / "fleurs_dev.txt").write_text(" ".join(texts) + "\n")
print(f"dev {len(x) / SR / 60:.1f} min, {len(texts)} Sätze")
