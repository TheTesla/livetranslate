"""Teil 3 — Demo: Mikrofon/Datei → Streaming-STT (Live) → Segmentierer →
Ringpuffer → Finale ASR → Konsole.

Zwei Ausgabeebenen:
  LIVE:  wachsender Text (schnell, provisorisch, darf Artefakte haben)
  FINAL: satzweise fertig re-transkribiert (korrekt, ersetzt die Live-Version)

Der finale Pass bekommt das ORIGINAL-Audio des Segments aus dem Ringpuffer —
nie den Live-Text (First-Pass-Fehler dürfen nicht propagieren).

Aufruf:
  .venv/bin/python demos/03_final_asr.py [mic|datei.wav] [--final-model large-v3]
"""

from __future__ import annotations

import argparse
import ctypes
import glob
import os
import subprocess
import sys
import threading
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

from livetranslate.audio_buffer import AudioRingBuffer  # noqa: E402
from livetranslate.audio_source import FileSource, MicrophoneSource  # noqa: E402
from livetranslate.config import AsrConfig  # noqa: E402
from livetranslate.final_asr import FinalASR  # noqa: E402
from livetranslate.interfaces import AudioFrame, AudioSource  # noqa: E402
from livetranslate.segmenter2 import Segment, Segmenter  # noqa: E402
from livetranslate.stt_stream import WhisperStreamingSTT  # noqa: E402


def ts(seconds: float) -> str:
    m, s = divmod(max(0.0, seconds), 60)
    return f"{int(m):02d}:{s:05.2f}"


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


class Pipeline:
    """Verdrahtung: Quelle → STT (live) → Segmentierer → Ringpuffer → Finale ASR.

    Die finale ASR läuft in einem Worker-Thread (Queue), damit der Live-Pfad
    niemals blockiert wird — der finale Text erscheint kurz nach dem Segment,
    während die Live-Zeile weiterläuft.
    """

    def __init__(self, stt: WhisperStreamingSTT, seg: Segmenter,
                 final: FinalASR, buffer_s: float = 120.0):
        self.stt = stt
        self.seg = seg
        self.final = final
        self.ring = AudioRingBuffer(max_seconds=buffer_s)
        self._q: "queue.Queue[Segment]" = __import__("queue").Queue()
        self._threads: list[threading.Thread] = []
        self._running = True
        self._live_len = 0

    # ------------------------------------------------------------ Live-Anzeige
    def clear_line(self) -> None:
        print("\r" + " " * self._live_len + "\r", end="", flush=True)
        self._live_len = 0

    def render_live(self, committed: str, tail: str) -> None:
        text = committed + (" [" + tail + "]" if tail else "")
        line = f"LIVE: {text}"[:170]
        pad = max(self._live_len - len(line), 0)
        print("\r" + line + " " * pad, end="", flush=True)
        self._live_len = len(line) + pad

    # ------------------------------------------------------------ Final-Worker
    def _final_worker(self) -> None:
        while True:
            seg = self._q.get()
            if seg is None:
                return
            # Segment-Audio aus dem Ringpuffer schneiden (mit Rand-Puffer)
            audio = self.ring.read(max(0.0, seg.start - 0.2), seg.end + 0.3)
            text = self.final.transcribe_segment(audio)
            self.clear_line()
            if text:
                print(f"FINAL [{ts(seg.start)}→{ts(seg.end)}] {text}", flush=True)
            else:
                print(f"FINAL [{ts(seg.start)}→{ts(seg.end)}] (keine Sprache erkannt)", flush=True)

    # ------------------------------------------------------------ Hauptschleife
    def feed_frame(self, frame: AudioFrame) -> None:
        self.ring.write(frame.data)
        update = self.stt.feed(frame)
        for s in self.seg.add(update.new_stable):
            self._close_segment(s)
        self.render_live(self.stt.committed_text(), update.tail)

        # Pause: STT flushen (ausstehende Wörter committet), dann schließen.
        # Pause-Uhr am Dekodier-Frontier, damit der Commit-Lag nicht zu früh
        # abschneidet.
        if self.seg.pause_pending(self.stt.decode_frontier()):
            pending = self.stt.flush()
            for s in self.seg.add_flush(pending.new_stable):
                self._close_segment(s)
            for s in self.seg.tick(frame.end_time):
                self._close_segment(s)

        for s in self.seg.tick(frame.end_time):
            self._close_segment(s)

    def _close_segment(self, seg: Segment) -> None:
        self.clear_line()
        self.stt.reset()
        self._q.put(seg)          # finale ASR asynchron

    def run(self, source: AudioSource, stop_fn=None, max_seconds: float | None = None) -> None:
        self._threads = [threading.Thread(target=self._final_worker, daemon=True)]
        for t in self._threads:
            t.start()
        print("Höre zu … (Strg+C beendet)\n")
        started = time.monotonic()
        try:
            for frame in source.frames():
                self.feed_frame(frame)
                if max_seconds and (time.monotonic() - started) > max_seconds:
                    break
        except KeyboardInterrupt:
            pass
        finally:
            if stop_fn:
                stop_fn()
            # Rest flushen
            pending = self.stt.flush()
            for s in self.seg.add_flush(pending.new_stable):
                self._q.put(s)
            last = self.seg.flush()
            if last:
                self._q.put(last)
            self._q.put(None)
            for t in self._threads:
                t.join(timeout=300)
            print("\n— Ende —")


def main() -> int:
    ap = argparse.ArgumentParser(description="Teil 3: Live-STT + Segmentierung + finale ASR")
    ap.add_argument("source", nargs="?", default="mic", help="'mic' oder Audiodatei")
    ap.add_argument("--model", default="medium", help="Live-Modell")
    ap.add_argument("--final-model", default="medium",
                    help="Finale ASR (large-v3 = beste Qualität, braucht ~3 GB VRAM)")
    ap.add_argument("--language", default="de")
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--compute", default=None)
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--interval", type=float, default=1.5)
    ap.add_argument("--pause", type=float, default=1.0, help="Pause-Schwelle in s")
    ap.add_argument("--max-seconds", type=float, default=None)
    args = ap.parse_args()

    compute = args.compute or ("int8_float16" if args.device == "cuda" else "int8")
    live_cfg = AsrConfig(model=args.model, compute_type=compute, device=args.device,
                         cpu_threads=8, beam_size=5)
    stt = WhisperStreamingSTT(live_cfg, language=args.language, redecode_interval_s=args.interval)

    final_cfg = AsrConfig(model=args.final_model, compute_type=compute, device=args.device,
                          cpu_threads=8, beam_size=5)
    final = FinalASR(final_cfg, language=args.language)

    seg = Segmenter(pause_finalize_s=args.pause)
    pipe = Pipeline(stt, seg, final)

    if args.source == "mic":
        source = MicrophoneSource()
        source.start()
    else:
        source = FileSource(args.source, speed=args.speed)
    if args.device == "cuda":
        check_gpu_in_use()
    pipe.run(source, source.close, args.max_seconds)
    return 0


if __name__ == "__main__":
    sys.exit(main())
