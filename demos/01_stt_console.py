"""Teil 1 — Demo: Mikrofon → Streaming-STT → Konsole (wortweise, mit Zeitstempeln).

Aufruf:
  .venv/bin/python demos/01_stt_console.py                 # Mikrofon
  .venv/bin/python demos/01_stt_console.py pfad/zum.wav    # Datei als Echtzeit-Replay
  .venv/bin/python demos/01_stt_console.py datei.wav --speed 0   # ohne Echtzeit-Wartezeit

Ausgabe: jede neu BESTÄTIGTE Zeile wird sofort gedruckt:
  [00:01.24 → 00:01.58] Heute
Der instabile Tail steht in derselben Konsolenzeile in Klammern und darf
sich bis zur Bestätigung noch ändern.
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

# CTranslate2 dlopens libcublas.so.12; das Torch-Wheel bringt nur cu13 mit.
# Wir suchen die cu12-Bibliotheken im venv und laden sie VOR ctranslate2 mit
# ctypes (globale Flags), damit der dynamische Linker sie beim dlopen findet.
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
from livetranslate.stt_stream import WhisperStreamingSTT  # noqa: E402


def ts(seconds: float) -> str:
    m, s = divmod(max(0.0, seconds), 60)
    return f"{int(m):02d}:{s:05.2f}"


def print_token(tok: SttToken) -> None:
    print(f"[{ts(tok.start)} → {ts(tok.end)}] {tok.text}", flush=True)


def show_tail(tail: str) -> None:
    if tail:
        print(f"    … instabil: ({tail})", end="\r", flush=True)


def run(source: AudioSource, stt: WhisperStreamingSTT, max_seconds: float | None) -> None:
    started = time.monotonic()
    print("Höre zu … (Strg+C beendet)\n")
    try:
        for frame in source.frames():
            update = stt.feed(frame)
            for tok in update.new_stable:
                print_token(tok)
            show_tail(update.tail)
            if max_seconds and (time.monotonic() - started) > max_seconds:
                break
    except KeyboardInterrupt:
        pass
    finally:
        source.close()
        print("\n— Ende —")


def check_gpu_in_use() -> None:
    """Warnt, wenn kein Prozess auf der GPU rechnet (stiller CPU-Fallback)."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10,
        ).stdout.strip()
        if not out:
            print("⚠️  WARNUNG: Kein Prozess auf der GPU! Das Modell läuft vermutlich auf CPU.\n")
    except Exception:
        pass  # nvidia-smi fehlt/keine GPU -> stillschweigend überspringen


def main() -> int:
    ap = argparse.ArgumentParser(description="Teil 1: Echtzeit-Audio → Streaming-STT → Konsole")
    ap.add_argument("source", nargs="?", default="mic",
                    help="'mic' oder Pfad zu einer Audiodatei")
    ap.add_argument("--model", default="medium", help="Whisper-Modellgröße (default: medium)")
    ap.add_argument("--language", default="de")
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu", "auto"],
                    help="Rechengerät (default: cuda; 'auto' fällt auf CPU zurück)")
    ap.add_argument("--compute", default=None,
                    help="int8_float16 (GPU, am schnellsten) | float16 | int8 | float32")
    ap.add_argument("--speed", type=float, default=1.0,
                    help="Datei-Replay-Geschwindigkeit (0 = so schnell wie möglich)")
    ap.add_argument("--interval", type=float, default=0.5,
                    help="Sekunden zwischen Dekodierläufen (GPU verträgt kürzere)")
    ap.add_argument("--max-seconds", type=float, default=None,
                    help="nach so vielen Sekunden stoppen (Test)")
    args = ap.parse_args()

    compute = args.compute or ("int8_float16" if args.device == "cuda" else "int8")
    cfg = AsrConfig(model=args.model, compute_type=compute, device=args.device,
                    cpu_threads=8, beam_size=1)
    stt = WhisperStreamingSTT(cfg, language=args.language, redecode_interval_s=args.interval)

    if args.source == "mic":
        source = MicrophoneSource()
        source.start()
    else:
        source = FileSource(args.source, speed=args.speed)
    if args.device == "cuda":
        check_gpu_in_use()          # 2 s nach Start: erste Dekodierung läuft
    run(source, stt, args.max_seconds)
    return 0


if __name__ == "__main__":
    sys.exit(main())
