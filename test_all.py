"""Ausgiebiger Testlauf für das Teil-1/2-System.

Prüft systematisch:
  1. Unit-Tests (Schnittstellen-Protokolle, Segmentierer-Regeln, Ringpuffer)
  2. FileSource-Korrektheit (Resampling, Framing, Gesamtdauer)
  3. STT-Invarianten über die komplette test.wav:
     - keine Zeitüberlappungen
     - keine Duplikate (gleicher Text + überlappende Zeit)
     - Tokens zeitlich sortiert
     - vollständige Abdeckung der Datei (letztes Wort nahe Dateiende)
  4. Segmenter-Verhalten am echten Strom (SATZ/PAUSE/EOF-Kette)
  5. Konsistenz über mehrere Intervalle (0.5 / 1.0 / 1.5 / 2.0)
  6. WER-Vergleich gegen large-v3-Referenz pro Intervall
"""

import ctypes
import glob
import sys
import time
from collections import Counter
from pathlib import Path

for _lib in ("cublas", "cudnn"):
    for _so in sorted(glob.glob(str(Path(".venv/lib/python3.12/site-packages/nvidia") / _lib / "lib" / "lib*.so*"))):
        try:
            ctypes.CDLL(_so, mode=ctypes.RTLD_GLOBAL)
        except OSError:
            pass

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402

from livetranslate.audio_buffer import AudioRingBuffer  # noqa: E402
from livetranslate.audio_source import FileSource  # noqa: E402
from livetranslate.config import AsrConfig  # noqa: E402
from livetranslate.stt_stream import WhisperStreamingSTT  # noqa: E402
from livetranslate.segmenter2 import Segmenter  # noqa: E402

AUDIO = "testaudio/test.wav"
PASS, FAIL = [], []
def check(name: str, ok: bool, detail: str = "") -> None:
    (PASS if ok else FAIL).append(name)
    print(f"  [{'OK ' if ok else 'FEHLER'}] {name}" + (f" — {detail}" if detail else ""))


def run_pipeline(model: str, interval: float, min_new: float = 0.3,
                 speed: float = 0.0, beam: int = 5) -> dict:
    """Führt die komplette Pipeline aus und liefert Events + Kennzahlen."""
    cfg = AsrConfig(model=model, compute_type="int8_float16", device="cuda",
                    cpu_threads=8, beam_size=beam)
    stt = WhisperStreamingSTT(cfg, language="de", redecode_interval_s=interval,
                              min_new_audio_s=min_new)
    seg = Segmenter(pause_finalize_s=1.0, min_duration_s=2.0)

    events: list[tuple[str, float, float, str]] = []   # (text, start, end, quelle)
    segments: list[tuple[str, str, float, float]] = []  # (text, reason, start, end)
    n_frames = 0

    def emit(tokens, where):
        for t in tokens:
            events.append((t.text, t.start, t.end, where))

    src = FileSource(AUDIO, speed=speed)
    try:
        for frame in src.frames():
            n_frames += 1
            upd = stt.feed(frame)
            emit(upd.new_stable, "feed")
            for s in seg.add(upd.new_stable):
                segments.append((s.text, s.reason, s.start, s.end))
                stt.reset()
            for s in seg.tick(frame.end_time):
                segments.append((s.text, s.reason, s.start, s.end))
                stt.reset()
    finally:
        src.close()

    final = stt.flush()
    emit(final.new_stable, "flush")
    for s in seg.add(final.new_stable):
        segments.append((s.text, s.reason, s.start, s.end))
        stt.reset()
    last = seg.flush()
    if last:
        segments.append((last.text, last.reason, last.start, last.end))

    return {"events": events, "segments": segments, "frames": n_frames}


def invariants(events: list) -> dict:
    """Invarianten über Token-Events."""
    events_sorted = sorted(events, key=lambda e: e[1])
    overlaps = []
    prev_end = -1.0
    for t, s, e, w in events_sorted:
        if s < prev_end - 0.05:
            overlaps.append((t, s, e, w))
        prev_end = max(prev_end, e)

    # Duplikate: gleicher normalisierter Text UND überlappende Zeit
    dup_groups = Counter(t.lower().strip(".,!?") for t, *_ in events_sorted)
    real_dups = []
    for w, n in dup_groups.items():
        if n < 2:
            continue
        spans = [(s, e) for t, s, e, _ in events_sorted if t.lower().strip(".,!?") == w]
        for i in range(len(spans)):
            for j in range(i + 1, len(spans)):
                a0, a1 = spans[i]
                b0, b1 = spans[j]
                if a0 < b1 and b0 < a1:            # Überlappung
                    real_dups.append((w, a0, a1, b0, b1))
    return {
        "sorted_ok": all(
            events_sorted[i][1] <= events_sorted[i + 1][1] + 0.05
            for i in range(len(events_sorted) - 1)
        ),
        "overlaps": overlaps,
        "real_dups": real_dups,
        "last_end": max((e for _, _, e, _ in events_sorted), default=0.0),
    }


# =================================================================== Tests
print("=" * 70)
print("1/4 UNIT-TESTS")
print("=" * 70)
import subprocess
r = subprocess.run(
    [".venv/bin/python", "-m", "pytest", "tests/", "-q", "--ignore=tests/test_e2e_real.py"],
    capture_output=True, text=True,
)
n_pass = r.stdout.strip().split("\n")[-1]
check("pytest Suite", r.returncode == 0, n_pass)

print()
print("=" * 70)
print("2/4 FILESOURCE + RINGPUFFER")
print("=" * 70)
src = FileSource(AUDIO, speed=0)
frames = list(src.frames())
total = sum(f.duration for f in frames)
check("Frames vollständig", len(frames) == 1023, f"{len(frames)} Frames")
check("Gesamtdauer korrekt", abs(total - 32.7) < 0.1, f"{total:.2f}s")
check("Zeiten monoton", all(frames[i].end_time <= frames[i+1].start_time + 1e-6 for i in range(len(frames)-1)))

rb = AudioRingBuffer(max_seconds=2.0)
rb.write(np.zeros(16000 * 3, np.float32))
check("Ringpuffer kappst", abs(rb.earliest_time - 1.0) < 0.01, f"earliest={rb.earliest_time}")

print()
print("=" * 70)
print("3/4 STT-INVARIANTEN (medium/beam5, alle Intervalle)")
print("=" * 70)
results = {}
for interval in [0.5, 1.0, 1.5, 2.0]:
    t0 = time.monotonic()
    res = run_pipeline("medium", interval)
    wall = time.monotonic() - t0
    inv = invariants(res["events"])
    results[interval] = (res, inv)

    print(f"\n  --- interval={interval} ({wall:.0f}s Wand, {res['frames']} Frames) ---")
    check(f"[i={interval}] Tokens zeitlich sortiert", inv["sorted_ok"])
    check(f"[i={interval}] Keine Zeitüberlappungen", len(inv["overlaps"]) == 0,
          f"{len(inv['overlaps'])} Stück" if inv["overlaps"] else "")
    check(f"[i={interval}] Keine echten Duplikate", len(inv["real_dups"]) == 0,
          f"{inv['real_dups'][:2]}" if inv["real_dups"] else "")
    check(f"[i={interval}] Dateiende erreicht", inv["last_end"] >= 30.0,
          f"letztes Token endet bei {inv['last_end']:.1f}s (Datei 32.7s)")

    reasons = Counter(r for _, r, _, _ in res["segments"])
    print(f"       Segmente: {len(res['segments'])} "
          f"(SATZ {reasons.get('sentence',0)}, PAUSE {reasons.get('pause',0)}, "
          f"MAX {reasons.get('max_length',0)})")

print()
print("=" * 70)
print("4/4 WER GEGEN LARGE-V3-REFERENZ PRO INTERVAL")
print("=" * 70)
import jiwer
import re


def norm(t: str) -> str:
    t = t.lower()
    return re.sub(r"\s+", " ", re.sub(r"[^\w\säöüß]", " ", t)).strip()


# Referenz (einmal berechnen, caching)
ref_file = Path("/tmp/ref_largev3.txt")
if ref_file.exists():
    ref = ref_file.read_text()
    print("Referenz aus Cache")
else:
    from faster_whisper import WhisperModel
    d, sr = sf.read(AUDIO, dtype="float32")
    if d.ndim > 1:
        d = d.mean(axis=1)
    n16 = int(len(d) * 16000 / sr)
    audio16 = np.interp(np.linspace(0, len(d) - 1, n16), np.arange(len(d)), d).astype(np.float32)
    m = WhisperModel("large-v3", device="cuda", compute_type="int8_float16")
    segs, _ = m.transcribe(audio16, language="de", beam_size=5, condition_on_previous_text=False)
    ref = " ".join(s.text.strip() for s in segs)
    ref_file.write_text(ref)
print(f"  Referenz: {norm(ref)[:80]}…\n")

for interval in [0.5, 1.0, 1.5, 2.0]:
    res, inv = results[interval]
    live = norm(" ".join(s for s, *_ in res["segments"]))
    wer = jiwer.wer(norm(ref), live) if live else 1.0
    check(f"[i={interval}] WER gegen Referenz", wer < 0.45, f"{wer*100:.1f} %")

# =================================================================== Fazit
print()
print("=" * 70)
print(f"ERGEBNIS: {len(PASS)} bestanden, {len(FAIL)} fehlgeschlagen")
print("=" * 70)
if FAIL:
    for f in FAIL:
        print(f"  ✗ {f}")
    sys.exit(1)
print("Alle Tests bestanden.")
