#!/usr/bin/env python
"""Wie gut folgt die Songseite dem Gesang?  tools/eval_songs.py AUDIO LIEDTEXT [ZEITEN.json] [--device cpu]

Rechnet wie live (Fenster und Takt aus plugins/songs), aber so schnell es geht. ZEITEN.json: Liste [Sekunde, Zeile] mit
dem Anfang jeder gesungenen Zeile; damit misst das Werkzeug, wie lange die richtige Zeile zu sehen war. Als richtig
gilt auch die nächste Zeile, denn am Zeilenende schaltet die Anzeige weiter. Ohne ZEITEN nur der Verlauf.
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from livetranslate.asr.seek_stream import SR, TimedWord  # noqa: E402
from livetranslate.audio import load_audio  # noqa: E402
from livetranslate.plugins.songs import STEP_S, WINDOW_S, load_decoder  # noqa: E402
from livetranslate.plugins.songs.follower import Follower  # noqa: E402
from livetranslate.plugins.songs.lyrics import parse  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("audio")
ap.add_argument("text")
ap.add_argument("times", nargs="?")
ap.add_argument("--device", default="cuda")
ap.add_argument("--words", action="store_true", help="gehörte Wörter zeigen")
a = ap.parse_args()

audio, song = load_audio(a.audio), parse(Path(a.text).read_text(encoding="utf-8"))
starts = json.loads(Path(a.times).read_text()) if a.times else []
decode, follower = load_decoder(a.device), Follower(song)
right = total = 0
cost, wrong = [], []
for end in range(int(STEP_S * SR), len(audio) + 1, int(STEP_S * SR)):
    begin = max(0, end - int(WINDOW_S * SR))
    t0 = time.monotonic()
    words = [TimedWord(w.text, w.start + begin / SR, w.end + begin / SR) for w in decode(audio[begin:end])]
    cost.append(time.monotonic() - t0)
    before, line, now = follower.line, follower.hear(words), end / SR
    true = next((k for t, k in reversed(starts) if t <= now), None)
    if true is not None:
        total += 1
        right += line in (true, true + 1)
        if line not in (true, true + 1):
            wrong.append((round(now, 1), true, line))
    if a.words or line != before:
        print(f"{now:6.1f} s  Zeile {line + 1}" + (f" (richtig {true + 1})" if true is not None else "") +
              (f"  {' '.join(w.text for w in words)}" if a.words else ""))
print(f"\n{len(audio) / SR:.0f} s Gesang, {sum(cost) / len(cost):.2f} s je Lauf (Takt {STEP_S} s)")
if total:
    print(f"Richtige Zeile: {100 * right / total:.0f} % der Zeit; falsch (Zeit, richtig, gezeigt): {wrong}")
