"""Teil 2 — Demo: Mikrofon → Streaming-STT → Segmentierer → Konsole.

Der Segmentierer teilt den Wortstrom in Sätze/Chunks und setzt das STT zurück
(reset()), damit Whisper pro Segment mit frischem Kontext startet — genau das
behebt die Wiederholungs-/Drift-Artefakte aus Teil 1 bei langen Streams.

Aufruf: wie Teil 1 — ./demos/stt_gpu.sh2 oder direkt:
  .venv/bin/python demos/02_segmented.py [mic|datei.wav]
"""

from __future__ import annotations

import argparse
import ctypes
import glob
import os
import subprocess
import sys
import time
from pathlib import Path

# cu12-Bibliotheken vor ctranslate2 laden (siehe Teil 1)
_ROOT = Path(__file__).resolve().parent.parent
for _lib in ("cublas", "cudnn"):
    for _so in sorted(glob.glob(str(_ROOT / ".venv" / "lib" / "python3.12" / "site-packages" / "nvidia" / _lib / "lib" / "lib*.so*"))):
        try:
            ctypes.CDLL(_so, mode=ctypes.RTLD_GLOBAL)
        except OSError:
            pass

sys.path.insert(0, str(_ROOT))

from livetranslate.audio_source import FileSource, MicrophoneSource  # noqa: E402
from livetranslate.config import AsrConfig  # noqa: E402
from livetranslate.interfaces import AudioFrame, AudioSource, SttToken  # noqa: E402
from livetranslate.segmenter2 import Segment, Segmenter  # noqa: E402
from livetranslate.stt_stream import WhisperStreamingSTT  # noqa: E402


def ts(seconds: float) -> str:
    m, s = divmod(max(0.0, seconds), 60)
    return f"{int(m):02d}:{s:05.2f}"


def print_segment(seg: Segment) -> None:
    tag = {"sentence": "SATZ", "pause": "PAUSE", "max_length": "MAX", "eof": "EOF"}.get(seg.reason, seg.reason)
    print(f"\n▸ [{tag} {ts(seg.start)}→{ts(seg.end)}] {seg.text}", flush=True)


def check_gpu_in_use() -> None:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10,
        ).stdout.strip()
        if not out:
            print("⚠️  Kein Prozess auf der GPU — Modell läuft vermutlich auf CPU.\n")
    except Exception:
        pass


def run(source: AudioSource, stt: WhisperStreamingSTT, seg: Segmenter,
        max_seconds: float | None) -> None:
    """Hauptschleife: Frames füttern, Tokens an den Segmentierer, Segmente drucken.

    Live-Zeile: rollierend, zeigt den VOLLSTÄNDIGEN offenen Segment-Text
    (committed + Tail). Der Tail in Klammern darf sich ändern — nichts
    "verschwindet", weil die Zeile jedes Mal komplett neu aufgebaut wird.
    """
    stream_time = 0.0
    started = time.monotonic()
    last_line_len = 0

    def clear_line() -> None:
        nonlocal last_line_len
        print("\r" + " " * last_line_len + "\r", end="", flush=True)
        last_line_len = 0

    def render_live(committed: str, tail: str) -> None:
        nonlocal last_line_len
        text = committed + (" [" + tail + "]" if tail else "")
        line = f"LIVE: {text}"[:170]
        pad = max(last_line_len - len(line), 0)
        print("\r" + line + " " * pad, end="", flush=True)
        last_line_len = len(line) + pad

    print("Höre zu … (Strg+C beendet)\n")
    try:
        for frame in source.frames():
            stream_time = frame.end_time
            update = stt.feed(frame)
            for s in seg.add(update.new_stable):
                clear_line()
                print_segment(s)
                stt.reset()
            render_live(stt.committed_text(), update.tail)

            # Pause erkannt? Erst das STT flushen (ausstehende Wörter committet
            # — das Agreement braucht sonst 2 weitere Läufe, und die Segmente
            # würden abgeschnitten), dann schließen. Die Pause-Uhr läuft am
            # Dekodier-Frontier (nicht an der Stream-Zeit), damit sie während
            # des Commit-Lags nicht zu früh feuert.
            if seg.pause_pending(stt.decode_frontier()):
                pending = stt.flush()
                for s in seg.add_flush(pending.new_stable):
                    stt.reset()
                for s in seg.tick(stream_time):
                    clear_line()
                    print_segment(s)
                    stt.reset()

            for s in seg.tick(stream_time):
                clear_line()
                print_segment(s)
                stt.reset()
            if max_seconds and (time.monotonic() - started) > max_seconds:
                break
    except KeyboardInterrupt:
        pass
    finally:
        source.close()
        clear_line()
        # Verlorener Rest: bis zu interval+min_new_audio Sekunden Audio stecken
        # nach dem letzten Dekodierlauf noch im Puffer — jetzt dekodieren.
        final_update = stt.flush()
        for s in seg.add(final_update.new_stable):
            print_segment(s)
            stt.reset()
        last = seg.flush()
        if last:
            print_segment(last)
            stt.reset()
        print("\n— Ende —")


def main() -> int:
    ap = argparse.ArgumentParser(description="Teil 2: STT → Segmentierung → Konsole")
    ap.add_argument("source", nargs="?", default="mic", help="'mic' oder Audiodatei")
    ap.add_argument("--model", default="medium")
    ap.add_argument("--language", default="de")
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--compute", default=None)
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--interval", type=float, default=0.5)
    ap.add_argument("--pause", type=float, default=1.0, help="Pause-Schwelle in s")
    ap.add_argument("--beam", type=int, default=5,
                    help="beam_size (1=greedy: schnell, aber deutlich schlechter auf Mikrofon)")
    ap.add_argument("--max-seconds", type=float, default=None)
    args = ap.parse_args()

    compute = args.compute or ("int8_float16" if args.device == "cuda" else "int8")
    cfg = AsrConfig(model=args.model, compute_type=compute, device=args.device,
                    cpu_threads=8, beam_size=args.beam)
    stt = WhisperStreamingSTT(cfg, language=args.language, redecode_interval_s=args.interval)
    segmenter = Segmenter(pause_finalize_s=args.pause)

    if args.source == "mic":
        source = MicrophoneSource()
        source.start()
    else:
        source = FileSource(args.source, speed=args.speed)
    if args.device == "cuda":
        check_gpu_in_use()
    run(source, stt, segmenter, args.max_seconds)
    return 0


if __name__ == "__main__":
    sys.exit(main())
