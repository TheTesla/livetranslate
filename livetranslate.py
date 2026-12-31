"""livetranslate.py — Mikrofon → Whisper → Konsole, in EINER Datei, OHNE Threads.

Prinzip (minimal):
  - Der Mikrofon-Callback sammelt update_interval lange Chunks und wirft sie
    in eine Queue (sie überbrückt die Whisper-Zeit).
  - Standard (--stitch seek): Das Fenster beginnt am Ende des letzten fertigen
    Segments und wächst bis context_interval. Dann rechnet Whisper denselben
    Schritt wie bei einer Datei, der Text ist fertig, das Fenster rückt vor.
    Siehe seek_stream.py.
  - --stitch pyramid|text: gleitendes Fenster, überlappende Texte werden
    zusammengefügt (Vergleichsverfahren, schlechter).
  - Kein Lock, kein Worker-Thread. (--file nutzt einen Thread als Ersatz für den
    Mikrofon-Callback.)

Alle Intervalle werden vor dem Start in Sample-Anzahlen umgerechnet und
angezeigt.

Aufruf:
  .venv/bin/python livetranslate.py                      # Defaults
  .venv/bin/python livetranslate.py --model medium       # bessere Qualität
  .venv/bin/python livetranslate.py --update 2 --context 15
  .venv/bin/python livetranslate.py --fuse large-v3,medium@cpu   # mehrere Modelle fusionieren
  .venv/bin/python livetranslate.py --file testaudio/test2.wav   # Datei in Echtzeit
  .venv/bin/python livetranslate.py --rolling --speak en,es      # übersetzen und vorlesen

Beenden mit Strg+C.
"""

from __future__ import annotations

import argparse
import ctypes
import glob
import queue
import threading
import time
from pathlib import Path

# CTranslate2 dlopens libcublas.so.12 (CUDA 12); das Torch-Wheel bringt nur
# CUDA-13 mit. Die cu12-Bibliotheken liegen im venv — vor dem Import laden.
_ROOT = Path(__file__).resolve().parent
for _lib in ("cublas", "cudnn"):
    for _so in sorted(glob.glob(str(_ROOT / ".venv" / "lib" / "python3.12" / "site-packages" / "nvidia" / _lib / "lib" / "lib*.so*"))):
        try:
            ctypes.CDLL(_so, mode=ctypes.RTLD_GLOBAL)
        except OSError:
            pass

import numpy as np  # noqa: E402

from tools.compare.text_stitch import TextStitcher  # noqa: E402
from livetranslate.asr.fuse import DEFAULT_MODELS, Fusion, FusionWorker, FWord, ModelSpec  # noqa: E402
from tools.compare.pyramid_stitch import PyramidStitcher  # noqa: E402
from livetranslate.asr.seek_stream import SeekStreamer  # noqa: E402
from livetranslate.asr.fast_preview import FastPreview  # noqa: E402
from livetranslate.asr.rolling import RollingStreamer  # noqa: E402
from interpret import SOURCES, build, parse_targets  # noqa: E402

SAMPLE_RATE = 16000


class FileStream:
    """Datei als Mikrofon-Ersatz: ruft denselben Callback im Echtzeittakt auf."""

    def __init__(self, path: str, speed: float, callback, eof: threading.Event):
        from livetranslate.audio import load_audio
        self.audio, self.speed = load_audio(path), max(speed, 0.01)
        self.callback, self.eof = callback, eof
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._play, daemon=True)

    def _play(self) -> None:
        t0 = time.monotonic()
        for i in range(0, len(self.audio), 512):
            wait = t0 + i / SAMPLE_RATE / self.speed - time.monotonic()
            if self._stop.wait(max(0.0, wait)):
                break
            block = self.audio[i:i + 512]
            self.callback(block[:, None], len(block), None, None)
        self.eof.set()

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2)

    def close(self) -> None:
        pass


def main() -> int:
    ap = argparse.ArgumentParser(description="Mikrofon → Whisper → Konsole")
    ap.add_argument("--model", default=DEFAULT_MODELS,
                    help="cohere (Cohere Transcribe 2, am genauesten) oder ein "
                         "Whisper-Modell (small/medium/large-v3-turbo/large-v3)")
    ap.add_argument("--update", type=float, default=None,
                    help="update_interval: Chunk-Länge für die Queue (Sekunden; "
                         "Standard 3, mit --fast 0.5)")
    ap.add_argument("--fast", action="store_true",
                    help="geringe Latenz: ein kleines Zweitmodell (Cohere Nano) liefert die "
                         "Vorschau, der fertige Text bleibt derselbe")
    ap.add_argument("--context", type=float, default=24.0,
                    help="context_interval: Ring-Array-Länge (Sekunden)")
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--compute", default=None,
                    help="int8_float16 (GPU) | int8 (CPU) | float16 | float32")
    ap.add_argument("--raw", action="store_true",
                    help="rohe Texte gleitender Fenster anzeigen, ohne Zusammenfügen")
    ap.add_argument("--soft-tail", type=int, default=40,
                    help="letzte N Wörter des Stroms bleiben rückwirkend "
                         "korrigierbar (0 = sofort einfrieren; nur --stitch text)")
    ap.add_argument("--stitch", choices=["seek", "pyramid", "text"],
                    default="seek",
                    help="seek: Fenster an Segmentgrenzen wie offline (default) | "
                         "pyramid/text: gleitende Fenster zusammenfügen")
    ap.add_argument("--fuse", default="",
                    help="Zusatzmodelle, deren Texte mit --model fusioniert werden: "
                         "name[@cpu][:compute][:bN][:wGewicht], mit Komma getrennt")
    ap.add_argument("--weight", type=float, default=1.0, help="Gewicht von --model bei --fuse")
    ap.add_argument("--rolling", action="store_true",
                    help="Text schon nach 1-3 s endgültig: gleitende 14-s-Fenster (nur cohere; "
                         "etwas ungenauer; --update 1 braucht eine schnellere GPU als die T550)")
    ap.add_argument("--fast-device", default="cuda", choices=["cuda", "igpu", "cpu"],
                    help="wo das Vorschaumodell von --fast rechnet")
    ap.add_argument("--file", help="Audiodatei statt Mikrofon, in Echtzeit")
    ap.add_argument("--speed", type=float, default=1.0,
                    help="Tempo für --file (1 = Echtzeit)")
    ap.add_argument("--language", default="de")
    ap.add_argument("--out", help="fertigen Text am Ende in diese Datei schreiben")
    ap.add_argument("--translate", default="", metavar="en,es",
                    help="fertigen Text satzweise übersetzen und anzeigen")
    ap.add_argument("--speak", default="", metavar="en,es",
                    help="Übersetzung auch vorlesen. Zwei Sprachen auf einem Gerät: links und "
                         "rechts. en=GERÄT wählt ein Ausgabegerät (Nummer oder Name), "
                         "en=datei.wav schreibt in eine Datei")
    args = ap.parse_args()
    if args.update is None:
        args.update = 0.5 if args.fast else 2.0 if args.rolling else 3.0
    if args.rolling and (args.model != "cohere" or args.fast or args.fuse or args.raw
                         or args.stitch != "seek"):
        ap.error("--rolling geht nur mit --model cohere, ohne --fast, --fuse, --raw und --stitch")
    if args.rolling and not 0.1 <= args.update <= 5:
        ap.error("--rolling braucht --update zwischen 0.1 und 5")
    if args.fast and (args.stitch != "seek" or args.raw or args.fuse):
        ap.error("--fast geht nur mit --stitch seek, ohne --raw und ohne --fuse")
    if not 1 <= args.context <= 30 or args.context != int(args.context):
        ap.error("--context muss ganzzahlig zwischen 1 und 30 liegen (Whisper-Fenster)")

    try:
        extra = [ModelSpec.parse(m, args.device) for m in args.fuse.split(",") if m]
    except ValueError as e:
        ap.error(str(e))
    if extra and (args.stitch != "seek" or args.raw):
        ap.error("--fuse geht nur mit --stitch seek und ohne --raw")

    try:
        targets, speak = parse_targets(args.translate), parse_targets(args.speak)
    except ValueError as e:
        ap.error(str(e))
    if (targets or speak) and (args.stitch != "seek" or args.raw):
        ap.error("--translate und --speak gehen nur mit --stitch seek und ohne --raw")
    if (targets or speak) and args.language not in SOURCES:
        ap.error(f"Übersetzen geht nur aus: {', '.join(SOURCES)}")

    compute = args.compute or ("int8_float16" if args.device == "cuda" else "int8")

    # ---------------------------------------------------------------- Intervalle
    # VOR dem Start in Sample-Anzahlen umrechnen und anzeigen:
    update_samples = int(round(args.update * SAMPLE_RATE))
    context_samples = int(round(args.context * SAMPLE_RATE))
    update_blocks = update_samples // 512          # Mikrofon-Blöcke à 512 Samples

    from faster_whisper import WhisperModel
    seek_mode = args.stitch == "seek" and not args.raw
    if args.model == "cohere" and not seek_mode:
        ap.error("--model cohere geht nur mit --stitch seek und ohne --raw")
    print(f"Lade {args.model} ({args.device}/{compute}) …")
    if seek_mode:
        step = ModelSpec(args.model, args.device, compute).step(args.language, args.context)
    else:
        model = WhisperModel(args.model, device=args.device, compute_type=compute)
    extra_steps = []
    for spec in extra:
        print(f"Lade Zusatzmodell {spec.name} ({spec.device}/{spec.compute}) …")
        extra_steps.append(spec.step(args.language, args.context))
    if args.fast:
        print("Lade Vorschaumodell cohere-nano …")
        nano = ModelSpec("cohere-nano", args.fast_device, compute).step(args.language, args.context)
    interpreter, sinks, silence = None, [], None
    if targets or speak:
        print("Lade Übersetzung" + (" und Stimmen …" if speak else " …"))
        interpreter, sinks, silence = build(
            args.language, targets, speak,
            lambda lang, text: print(f"    {lang.upper()}: {text}", flush=True))
        for s in sinks:
            s.start()
        for t in (interpreter, *interpreter.voices.values()):
            t.start()
        if speak and not args.file:
            print("Hinweis: Kopfhörer benutzen, sonst hört das Mikrofon die Übersetzung mit.")
    print(
        f"bereit.\n"
        f"  update_interval : {args.update:.2f} s = {update_samples} Samples "
        f"({update_blocks} Mikrofon-Blöcke à 512)\n"
        f"  context_interval: {args.context:.2f} s = {context_samples} Samples\n"
        f"  (Strg+C beendet)\n"
    )

    # ---------------------------------------------------------------- Queue
    # Der Callback sammelt update_interval lange Chunks und wirft sie hier ein.
    chunk_q: "queue.Queue[np.ndarray]" = queue.Queue(
        maxsize=max(8, int(24 / args.update)))     # mindestens 24 s Puffer

    pending = []                 # Mikrofon-Blöcke bis zur Chunk-Größe
    pending_samples = 0
    dropped_chunks = 0
    overflow_events = 0

    def callback(indata, frames, time_info, status):  # noqa: ANN001
        nonlocal pending, pending_samples, dropped_chunks, overflow_events
        if status:
            overflow_events += 1
        block = indata[:, 0].copy()
        pending.append(block)
        pending_samples += len(block)
        # Chunk voll? → exakt update_samples heraustrennen, Rest behalten.
        while pending_samples >= update_samples:
            data = b"".join(b.tobytes() for b in pending)
            chunk_all = np.frombuffer(data, dtype=np.float32)
            head, tail = chunk_all[:update_samples], chunk_all[update_samples:]
            pending = [tail.copy()] if len(tail) else []
            pending_samples = len(tail)
            try:
                chunk_q.put_nowait(head.copy())
            except queue.Full:
                dropped_chunks += 1   # Whisper hängt → Chunk verwerfen (Zeitlücke)

    eof = threading.Event()
    if args.file:
        stream = FileStream(args.file, args.speed, callback, eof)
    else:
        import sounddevice as sd
        stream = sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32",
                                blocksize=512, callback=callback)
    stream.start()

    if args.stitch == "seek" and not args.raw:
        streamer = (RollingStreamer(step.decode) if args.rolling
                    else SeekStreamer(step, args.context))
        fused_q: "queue.Queue" = queue.Queue()
        workers = [FusionWorker(k, SeekStreamer(s, args.context), fused_q)
                   for k, s in enumerate(extra_steps, 1)]
        fusion = Fusion([args.weight] + [s.weight for s in extra])
        failed = set()
        for w in workers:
            w.start()

        def fuse(new) -> list:
            """Neue Wörter des Hauptmodells und aller Zusatzmodelle fusionieren."""
            out = fusion.add(0, [FWord(w.text, w.start, w.end, w.prob) for w in new],
                             streamer.seek / SAMPLE_RATE)
            while not fused_q.empty():
                out += fusion.add(*fused_q.get())
            return out

        def live_text() -> str:
            """Vorschau: was das Hauptmodell hinter dem fertigen Text schon hat."""
            if not workers:
                return streamer.pending_text()
            return " ".join([w.text for w in fusion.waiting(0)] + [streamer.pending_text()])

        def feed(chunk) -> None:
            for w in workers:
                w.chunks.put(chunk)

        fast = None
        if args.fast:
            fast = FastPreview(nano.decode, lambda words: print(
                f"    Vorschau: {' '.join(w.text for w in words)}", flush=True))
            fast.start()

        run = 0
        shown_drops = 0
        heard = 0                           # Samples seit Beginn: die Uhr der Übersetzung
        try:
            while True:
                try:
                    chunk = chunk_q.get(timeout=0.2)
                except queue.Empty:
                    if eof.is_set() and chunk_q.empty():
                        break
                    continue
                run += 1
                t0 = time.monotonic()
                feed(chunk)
                if fast:
                    fast.feed(chunk)
                # Bei Rückstand Vorschau und Nachführen auslassen: fertiger Text geht vor.
                new = streamer.add_chunk(chunk, preview=not fast and chunk_q.empty(),
                                         resync=chunk_q.qsize() <= 2)
                if fast:
                    fast.committed(streamer.seek)
                if workers:
                    new = fuse(new)
                heard += len(chunk)
                if interpreter:
                    # Mit --fast kennt das Hauptmodell keine Vorschau: Satz bleibt offen.
                    interpreter.feed(new, heard / SAMPLE_RATE,
                                     quiet=not fast and chunk_q.empty() and not live_text())
                warn = "".join(f" {s.name}:-{w.lag}" for s, w in zip(extra, workers) if w.lag > 1)
                for s, w in zip(extra, workers):
                    if w.error and w.index not in failed:
                        failed.add(w.index)
                        warn += f" ⚠ {s.name} ausgefallen: {w.error}"
                if dropped_chunks > shown_drops:
                    warn += f" ⚠ {dropped_chunks - shown_drops} Chunks verworfen"
                    shown_drops = dropped_chunks
                if interpreter:
                    warn += interpreter.problems()
                if fast and fast.error:
                    warn += f" ⚠ Vorschau ausgefallen: {fast.error}"
                    fast = None
                if streamer.replay is not None:
                    warn += (f" ↻ gleicht Fenstergrenzen an "
                             f"({streamer.replay / SAMPLE_RATE:.0f}/{streamer.seek / SAMPLE_RATE:.0f}s)")
                if args.fast and not new and not warn:
                    continue                # nur die Vorschau hat Neues
                print(f"[#{run:03d} {time.strftime('%H:%M:%S')}] "
                      f"({time.monotonic() - t0:.1f}s, Rückstand {chunk_q.qsize()})"
                      f" +{' '.join(w.text for w in new) or '—'}{warn}")
                if not args.fast:
                    print(f"    Vorschau: {live_text()}", flush=True)
        except KeyboardInterrupt:
            if silence:
                silence.set()               # Strg+C: nicht mehr zu Ende vorlesen
        finally:
            stream.stop()
            stream.close()
            if fast:
                fast.stop()
        def finished(new) -> list:
            return fuse(new) if workers else list(new)

        tail = []
        if pending:                         # angefangener Chunk am Stream-Ende
            rest = np.concatenate(pending)
            feed(rest)
            tail += finished(streamer.add_chunk(rest, preview=False))
        tail += finished(streamer.flush())
        if workers:
            print("Zusatzmodelle rechnen zu Ende …", flush=True)
            feed(None)
            for w in workers:
                w.join()
            tail += fuse([])
            tail += fusion.flush()
        final = fusion.text if workers else streamer.committed_text
        print(f"\n    STROM (final): {final}\n— Ende — "
              f"({dropped_chunks} Chunks verworfen)")
        if args.out:
            Path(args.out).write_text(final + "\n", encoding="utf-8")
        if interpreter:
            interpreter.feed(tail, heard / SAMPLE_RATE)
            try:
                interpreter.finish()
            except KeyboardInterrupt:
                silence.set()
            print(interpreter.problems(), end="")
            for s in sinks:
                s.stop()
            if args.out:
                for lang, lines in interpreter.lines.items():
                    out = Path(args.out)
                    out.with_name(f"{out.stem}.{lang}{out.suffix or '.txt'}").write_text(
                        "\n".join(lines) + "\n", encoding="utf-8")
        return 0

    # ---------------------------------------------------------------- Whisper-Loop
    # pyramid: Zeitanker, emittierter Text unveränderlich.
    # --stitch text: iterativer Stitcher (weiche Zone mit Rückwirkungskorrektur).
    use_pyramid = args.stitch == "pyramid"
    stitcher = (PyramidStitcher(context_s=args.context, update_s=args.update)
                if use_pyramid else TextStitcher(soft_tail=args.soft_tail))
    ring = np.zeros(0, dtype=np.float32)   # wächst bis context_samples, dann gekürzt
    audio_end = 0.0                        # absolute AUDIOzeit des Ring-Endes (nicht Wanduhr!)
    run_number = 0
    last_dropped = 0
    last_overflow = 0
    try:
        while True:
            try:
                chunk = chunk_q.get(timeout=0.5)
            except queue.Empty:
                if eof.is_set() and chunk_q.empty():
                    raise KeyboardInterrupt from None    # Dateiende wie Strg+C
                continue

            # Chunk ans Ring-Array anhängen …
            ring = np.concatenate([ring, chunk])
            # … und am ANFANG so viel abschneiden, dass die Gesamtlänge
            # exakt context_samples beträgt.
            if len(ring) > context_samples:
                ring = ring[-context_samples:]
            # win_end MUSS aus der Audiozeit abgeleitet werden (Chunk-Länge
            # in Samples), nie aus der Wanduhr: Bei Stau läuft die Wanduhr
            # dem Ring-Inhalt davon; schwankt der Rückstand, bekommt dasselbe
            # Wort von verschiedenen Fenstern verschiedene Slot-Labels und
            # wird von zwei Slots emittiert → doppelte Sätze (Repro:
            # demos/06_backlog_repro.py). Es sei denn, Chunks wurden
            # verworfen — dann springt die Audiozeit vor, was korrekt ist
            # (die Zeitlücke ist real).
            audio_end += len(chunk) / SAMPLE_RATE

            run_number += 1
            t0 = time.monotonic()
            segments, _info = model.transcribe(
                np.ascontiguousarray(ring, dtype=np.float32),
                language=args.language,
                beam_size=5,
                word_timestamps=use_pyramid,   # Pyramid braucht Wortzeiten
                condition_on_previous_text=False,
            )
            segs = list(segments)
            text = " ".join(s.text.strip() for s in segs).strip()
            dt = time.monotonic() - t0

            warn = ""
            if dropped_chunks > last_dropped:
                warn += f" ⚠ {dropped_chunks - last_dropped} Chunks verworfen (Whisper zu langsam → Zeitlücke)"
                last_dropped = dropped_chunks
            if overflow_events > last_overflow:
                warn += f" ⚠ {overflow_events - last_overflow} Overflows"
                last_overflow = overflow_events

            if args.raw:
                print(f"[#{run_number:03d} {time.strftime('%H:%M:%S')}] "
                      f"({dt:.1f}s, {len(ring)/SAMPLE_RATE:.1f}s Kontext) "
                      f"{text if text else '—'}{warn}", flush=True)
            elif use_pyramid:
                win_end = audio_end
                win_len = len(ring) / SAMPLE_RATE
                words_ts = [(wd.word.strip(), wd.start, wd.end)
                            for s in segs for wd in (s.words or [])]
                emitted = stitcher.add_window(words_ts, win_end=win_end,
                                              win_len=win_len)
                print(f"[#{run_number:03d} {time.strftime('%H:%M:%S')}] "
                      f"({dt:.1f}s) +{' '.join(emitted) if emitted else '—'}{warn}")
                print(f"    STROM: {stitcher.committed_text}")
                pend = stitcher.pending_text()
                if pend:
                    print(f"    pending: {pend}", flush=True)
            else:
                confirmed = stitcher.add_chunk(text.split())
                corr = " ".join(f"⇄{old}→{new}" for old, new in stitcher.last_corrections)
                pend = " ".join(stitcher.pending)
                print(f"[#{run_number:03d} {time.strftime('%H:%M:%S')}] "
                      f"({dt:.1f}s) +{' '.join(confirmed) if confirmed else '—'}"
                      f"{' ' + corr if corr else ''}{warn}")
                print(f"    STROM: {stitcher.stream_text}")
                if pend:
                    print(f"    pending: {pend}", flush=True)
    except KeyboardInterrupt:
        stitcher.flush()
        final = stitcher.committed_text if use_pyramid else stitcher.stream_text
        print(f"\n    STROM (final): {final}")
        if args.out:
            Path(args.out).write_text(final + "\n", encoding="utf-8")
        print("— Ende —")
    finally:
        stream.stop()
        stream.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
