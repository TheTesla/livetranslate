#!/usr/bin/env python
"""Untergrenze: Was bliebe übrig, wenn eine Fusion immer das richtige Modell wählte?

.venv/bin/python tools/oracle.py fleurs_holdout cohere2 qwen3asr parakeet …
Ein Fehler des ersten Modells gilt als vermeidbar, wenn IRGENDEIN anderes Modell an dieser
Stelle (mit Nachbarwörtern) den Referenztext hat. Praktisch erreichbar ist das nicht.
"""
import difflib
import re
import sys

from error_classes import ROOT, canon, digits, load
from metrics import norm

stem, *models = sys.argv[1:]
r = norm(digits((ROOT / "testaudio" / f"{stem}.txt").read_text())).split()
texts = [norm(digits(" ".join(w.text for w in load(stem, m)))) for m in models]
h = texts[0].split()
count = {"gesamt": 0, "nur Schreibweise": 0, "einstimmig gegen Referenz": 0,
         "ein anderes Modell hat es richtig": 0, "kein Modell hat es richtig": 0}


def has(text, words):
    return re.search(rf"\b{re.escape(' '.join(words))}\b", text)


for op, i, j, k, l in difflib.SequenceMatcher(None, r, h, autojunk=False).get_opcodes():
    if op == "equal":
        continue
    n = max(j - i, l - k)
    left, right = r[max(0, i - 1):i], r[j:j + 1]
    count["gesamt"] += n
    if canon(r[i:j]) == canon(h[k:l]):
        key = "nur Schreibweise"
    elif all(has(t, left + h[k:l] + right) for t in texts):
        key = "einstimmig gegen Referenz"
    elif any(has(t, left + r[i:j] + right) for t in texts[1:]):
        key = "ein anderes Modell hat es richtig"
    else:
        key = "kein Modell hat es richtig"
    count[key] += n
print(f"{stem}, {models[0]} mit {len(models) - 1} weiteren Modellen, {len(r)} Wörter")
for k, v in count.items():
    print(f"  {k:35}{v:4} = {100 * v / len(r):.2f} %")
