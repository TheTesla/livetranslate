"""Metriken: WER aufgeteilt nach Fehlerart, doppelte Wörter, Verwürfelung."""
from __future__ import annotations

import json
import re
from pathlib import Path

import jiwer


def norm(text: str) -> str:
    """Klein, ohne Satzzeichen, Bindestrich = Leerzeichen."""
    return " ".join(re.sub(r"[^\w\s]", " ", text.lower().replace("’", "'")).split())


def score(ref: str, hyp: str) -> dict:
    r, h = norm(ref), norm(hyp)
    o = jiwer.process_words(r, h)
    n = len(r.split())
    ops = {"delete": 0, "insert": 0, "substitute": 0}
    rw, hw = r.split(), h.split()
    ins, dele = [], []
    for c in o.alignments[0]:
        if c.type == "insert":
            ins += [(c.ref_start_idx, w) for w in hw[c.hyp_start_idx:c.hyp_end_idx]]
        elif c.type == "delete":
            dele += [(c.ref_start_idx + k, rw[c.ref_start_idx + k])
                     for k in range(c.ref_end_idx - c.ref_start_idx)]
    # Verwürfelt: ein Wort fehlt an seiner Stelle und taucht <= 8 Wörter daneben auf
    moved, pool = 0, list(ins)
    for i, w in dele:
        hit = next((p for p in pool if p[1] == w and abs(p[0] - i) <= 8), None)
        if hit:
            pool.remove(hit)
            moved += 1
    dup = sum(1 for i in range(len(hw)) for k in (1, 2, 3, 4, 5, 6)
              if i >= 2 * k - 1 and hw[i - k + 1:i + 1] == hw[i - 2 * k + 1:i - k + 1])
    return {"wer": 100 * o.wer, "del": 100 * o.deletions / n, "ins": 100 * o.insertions / n,
            "sub": 100 * o.substitutions / n, "moved": moved, "dup": dup, "n": n}


def load_ref(path: str, until: float = float("inf")) -> str:
    """Referenz laden: .json aus make_reference.py oder Text mit [0.00s -> 1.00s]-Zeilen."""
    raw = Path(path).read_text()
    if path.endswith(".json"):
        return " ".join(w for w, s, _ in json.loads(raw)["words"] if s < until)
    segs = re.findall(r"^\[([\d.]+)s -> [\d.]+s\]\s*(.*)$", raw, re.M)
    return " ".join(t for s, t in segs if float(s) < until)
