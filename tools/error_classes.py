#!/usr/bin/env python
"""Fehler gegen geprüften Text nach Klassen trennen (ohne GPU).

.venv/bin/python tools/error_classes.py fleurs_test cohere2 [weitere Modelle als Zeugen …]
  schreibweise  gleicher Inhalt: Zusammenschreibung, Einheiten, Zahlwörter, Akzente
  strittig      ALLE Modelle sagen übereinstimmend etwas anderes als die Referenz
                (Sprecher oder Referenz weicht vermutlich ab; nur Anhören klärt das)
  fehler        der Rest
Die Rohfehlerrate bleibt die Hauptzahl; die Klassen erklären sie nur.
"""
import difflib
import json
import re
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
from livetranslate.asr.fuse import FWord, fuse_all  # noqa: E402
from metrics import norm  # noqa: E402

EINER = "null ein zwei drei vier fünf sechs sieben acht neun zehn elf zwölf dreizehn vierzehn " \
        "fünfzehn sechzehn siebzehn achtzehn neunzehn".split()
ZEHNER = {"zwanzig": 20, "dreißig": 30, "vierzig": 40, "fünfzig": 50, "sechzig": 60,
          "siebzig": 70, "achtzig": 80, "neunzig": 90}
ZAHL = {w: str(i) for i, w in enumerate(EINER) if i > 1} | {w: str(v) for w, v in ZEHNER.items()}
ZAHL |= {f"{e}und{z}": str(v + i) for z, v in ZEHNER.items() for i, e in enumerate(EINER[1:10], 1)}
EINHEIT = {"kilometer": "km", "meter": "m", "zentimeter": "cm", "millimeter": "mm", "kilogramm": "kg",
           "prozent": "%", "christus": "chr", "vor": "v", "beziehungsweise": "bzw", "seite": "s",
           "quadratkilometer": "km²", "stunde": "h", "doktor": "dr", "sankt": "st"}


BRUCH = {"¼": " 1 4", "½": " 1 2", "¾": " 3 4", "⅓": " 1 3", "⅔": " 2 3"}


def digits(text: str) -> str:
    """Zahlen einheitlich: Brüche, Dezimalzahlen, Jahrzehnte, Tausender, Jahrhunderte."""
    t = text.lower()
    t = re.sub(r"(\d)[.\u00a0 ](?=\d{3}(?!\d))", r"\1", t)                      # 10.000 -> 10000
    for sign, plain in BRUCH.items():
        t = t.replace(sign, plain)
    t = re.sub(r"\b(?:(1) halb|(1) (?:viertel|drittel)|(3) viertel|(2) drittel)\b",
               lambda m: {"halb": "1 2", "viertel": f"{m[2] or m[3]} 4",
                          "drittel": f"{m[2] or m[4]} 3"}[m[0].split()[1]], t)
    t = re.sub(r"(\d)[.,]5\b(?!\d)", r"\1 1 2", t)                              # 24,5 = 24 1/2
    t = re.sub(r"(\d)[.,]25\b", r"\1 1 4", t)
    t = re.sub(r"(\d)[.,]75\b", r"\1 3 4", t)
    t = re.sub(r"\b(" + "|".join(ZEHNER) + r")er\b", lambda m: f"{ZEHNER[m[1]]}er", t)
    return t.replace("%", " prozent ").replace("°", " grad ").replace("€", " euro ").replace("$", " dollar ")


def canon(words) -> str:
    out = []
    for w in words:
        w = ZAHL.get(w, EINHEIT.get(w, w)).replace("ß", "ss")
        w = "".join(c for c in unicodedata.normalize("NFD", w)
                    if not unicodedata.combining(c) or c == "\u0308")     # Umlaute behalten
        out.append(w)
    return "".join(out)


def load(stem, model):
    raw = json.loads((ROOT / "bench_stream" / f"{stem}.words.{model}.c30.json").read_text())
    return [FWord(*w) for w in raw["words"]]


def align_times(tokens, words):
    """Zeit je Token grob über die Zeichenposition (nur für die Ausgabe)."""
    total, chars = max(1, sum(map(len, tokens))), 0
    out = []
    for t in tokens:
        out.append((t, words[min(len(words) - 1, chars * len(words) // total)].start))
        chars += len(t)
    return out


def classify(ref: str, words: list[FWord], witnesses: list[str]):
    r = norm(digits(ref)).split()
    tok = align_times(norm(digits(" ".join(w.text for w in words))).split(), words)
    h = [p for p, _ in tok]
    items = []
    for op, i, j, k, l in difflib.SequenceMatcher(None, r, h, autojunk=False).get_opcodes():
        if op == "equal":
            continue
        ctx = " ".join(r[max(0, i - 1):i] + h[k:l] + r[j:j + 1])
        if canon(r[i:j]) == canon(h[k:l]):
            kind = "schreibweise"
        elif len(witnesses) >= 3 and all(re.search(rf"\b{re.escape(ctx)}\b", w) for w in witnesses):
            kind = "strittig"
        else:
            kind = "fehler"
        items.append((kind, max(j - i, l - k), tok[min(k, len(tok) - 1)][1],
                      " ".join(r[max(0, i - 2):i]), " ".join(r[i:j]), " ".join(h[k:l]), " ".join(r[j:j + 2])))
    return items, len(r)


def main():
    stem, target, *others = sys.argv[1:]
    ref = (ROOT / "testaudio" / f"{stem}.txt").read_text()
    parts = target.split("+")
    words = fuse_all([load(stem, m) for m in parts], [1] * len(parts))
    wit = [norm(digits(" ".join(w.text for w in load(stem, m)))) for m in dict.fromkeys(parts + others)]
    items, n = classify(ref, words, wit)
    for it in items:
        print(f"{it[0]:13}{it[2]:6.1f}s  {it[3]} [{it[4]} -> {it[5]}] {it[6]}")
    print(f"\n{stem} {target}: {n} Wörter")
    for kind in ("schreibweise", "strittig", "fehler"):
        k = sum(x[1] for x in items if x[0] == kind)
        print(f"  {kind:13}{k:4} Wörter = {100 * k / n:.2f} %")


if __name__ == "__main__":
    main()
