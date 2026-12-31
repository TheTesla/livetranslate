#!/usr/bin/env python
"""Übersicht: wie weichen die Modelle voneinander und vom geprüften Text ab? (ohne GPU)

.venv/bin/python tools/compare_models.py fleurs_test vortrag_16k     # Markdown auf stdout
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
from livetranslate.asr.fuse import FWord, clean  # noqa: E402
from metrics import score  # noqa: E402


def text(words):
    return " ".join(w.text for w in words)


def job(args):
    return score(*args)


def main():
    for stem in sys.argv[1:]:
        files = sorted((ROOT / "bench_stream").glob(f"{stem}.words.*.json"))
        data = {f.name.split(".words.")[1].removesuffix(".json").removesuffix(".c30"):
                [FWord(*w) for w in json.loads(f.read_text())["words"]] for f in files}
        names = list(data)
        ref_file = ROOT / "testaudio" / f"{stem}.txt"
        pairs = [(text(data[a]), text(data[b])) for a in names for b in names]
        refs = [(ref_file.read_text(), text(data[n])) for n in names] if ref_file.exists() else []
        with ProcessPoolExecutor(8) as ex:
            res = list(ex.map(job, pairs + refs))
        print(f"\n### {stem}\n")
        if refs:
            print("| Modell | Fehler gesamt | fehlt | zu viel | falsch |\n|---|---|---|---|---|")
            for n, s in sorted(zip(names, res[len(pairs):]), key=lambda x: x[1]["wer"]):
                print(f"| {n} | **{s['wer']:.2f} %** | {s['del']:.2f} | {s['ins']:.2f} | {s['sub']:.2f} |")
            print()
        print("Halluzinationen (Schleifen/Fremdschrift, von `clean()` entfernte Wörter): "
              + ", ".join(f"{n} {len(data[n]) - len(clean(data[n]))}" for n in names) + "\n")
        print("Abweichung untereinander in % (Zeile = Bezug):\n")
        print("| | " + " | ".join(names) + " |\n|---" * 1 + "|---" * len(names) + "|")
        for i, a in enumerate(names):
            row = res[i * len(names):(i + 1) * len(names)]
            print(f"| {a} | " + " | ".join("–" if a == b else f"{s['wer']:.1f}"
                                           for b, s in zip(names, row)) + " |")


if __name__ == "__main__":
    main()
