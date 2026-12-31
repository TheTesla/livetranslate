"""Eine Aufnahme von Anfang bis Ende: Ton -> Erkennung -> Glossar -> Übersetzung -> Stimme.

Kommandozeile, Weboberfläche und Plugins steuern nur die Session und lesen ihre Ereignisse:

  state        {state}: loading, running, stopping, stopped
  progress     {text, download?}: was gerade geladen wird; download: laufender Stand beim Herunterladen
  tick         {time, compute_s, lag}: ein Takt ist gerechnet; lag: wartende Takte
  final        {text}: neue fertige Wörter, ändern sich nie wieder
  preview      {text}: noch nicht fertiger Rest
  line         {line, start, end, text, open}: ein Satz ist vollständig; open: Wörter danach
  translation  {line, lang, text}
  audio        {line, lang, rate, audio}: ein vorgelesener Satz (float32)
  backlog      {sound_s, sentences, lost_s}: aktueller Verzug, ersetzt den vorigen; wartender Ton, wartende
               Übersetzungen (0: hält mit), bisher insgesamt verlorener Ton
  warning      {text}           error  {text}: die Session endet

Threads: Tonquelle -> Queue -> Erkennung -> Übersetzung -> je Sprache eine Stimme. Abonnenten werden aus einem
eigenen Thread bedient und können die Erkennung nicht aufhalten. Zeit kommt immer aus der Sample-Zahl.
"""
from __future__ import annotations

import gc
import queue
import threading
import time
from dataclasses import dataclass, field

import numpy as np

from livetranslate import download, langid, translate
from livetranslate.asr.fast_preview import FastPreview
from livetranslate.asr.fuse import Fusion, FusionWorker, FWord, ModelSpec
from livetranslate.asr.rolling import RollingStreamer
from livetranslate.asr.seek_stream import SeekStreamer
from livetranslate.audio import BLOCK, SR, FileStream, Microphone
from livetranslate.export import Line
from livetranslate.glossary import Glossary, GlossaryTranslator
from livetranslate.speech import VOICES, PiperTts, SentenceSplitter, Voice, open_sinks

QUEUE_S = 24            # so viel Ton darf warten, bevor etwas verloren geht
MODES = {"accurate": 3.0, "fast": 0.5, "rolling": 2.0, "listen": 0.25}     # Verfahren -> Takt in s


@dataclass(frozen=True)
class Event:
    kind: str
    data: dict


@dataclass
class Settings:
    mode: str = "accurate"          # accurate: am genauesten; fast: dazu schnelle Vorschau;
    #                                 rolling: nach Sekunden endgültig; listen: nur Ton für Plugins
    model: str = "cohere"
    device: str = "cuda"
    compute: str | None = None
    fast_device: str = "cuda"
    language: str = "de"            # "auto": je Satz erkennen
    update: float | None = None     # Takt; None: passend zum Verfahren
    context: float = 24.0
    source: str | None = None       # Audiodatei; None: Mikrofon
    mic: int | None = None
    speed: float = 1.0
    translate: list[str] = field(default_factory=list)
    translator: str = "opus"
    speak: dict[str, str] = field(default_factory=dict)     # Sprache -> Gerät, siehe speech.open_sinks
    fuse: str = ""
    weight: float = 1.0

    @property
    def tick(self) -> float:
        return MODES[self.mode] if self.update is None else self.update

    @property
    def targets(self) -> list[str]:
        return list(dict.fromkeys([*self.translate, *self.speak]))

    @property
    def sources(self) -> list[str]:
        return translate.sources(self.language)

    def spec(self) -> ModelSpec:
        return ModelSpec(self.model, self.device,
                         self.compute or ("int8_float16" if self.device == "cuda" else "int8"))

    def extra(self) -> list[ModelSpec]:
        return [ModelSpec.parse(m, self.device) for m in self.fuse.split(",") if m]

    def validate(self) -> None:
        if self.mode not in MODES:
            raise ValueError(f"Verfahren {self.mode!r} unbekannt, möglich: {', '.join(MODES)}")
        if self.mode == "rolling" and self.model != "cohere":
            raise ValueError("rolling geht nur mit dem Modell cohere")
        if self.mode in ("rolling", "fast") and self.fuse:
            raise ValueError("fuse geht nur mit dem Verfahren accurate")
        if not 0.1 <= self.tick <= (5 if self.mode == "rolling" else 30):
            raise ValueError("update muss zwischen 0.1 und 30 Sekunden liegen (rolling: höchstens 5)")
        if not 1 <= self.context <= 30 or self.context != int(self.context):
            raise ValueError("context muss ganzzahlig zwischen 1 und 30 liegen (Whisper-Fenster)")
        if self.speed <= 0:
            raise ValueError("speed muss größer als 0 sein")
        if bad := [k for k in self.speak if k not in VOICES]:
            raise ValueError(f"Keine Stimme für {', '.join(bad)}; möglich: {', '.join(VOICES)}")
        if self.language == translate.AUTO and (self.model != "cohere" or self.fuse):
            raise ValueError("Die Sprache automatisch erkennen kann nur das Modell cohere ohne fuse")
        possible = translate.targets_for(self.translator, self.language)
        if bad := [k for k in self.targets if k not in possible]:
            raise ValueError(f"{self.translator} übersetzt nicht von {self.language} nach {', '.join(bad)}; "
                             f"möglich: {', '.join(possible) or 'nichts'}")
        self.extra()


class ModelFactory:
    """Lädt Modelle und behält sie für die nächste Session. Was nicht mehr gebraucht wird, macht Platz."""

    def __init__(self):
        self._models: dict = {}

    def _step(self, spec: ModelSpec, s: Settings):
        key = (spec.name, spec.device, spec.compute)
        if key not in self._models:
            self._models[key] = spec.load()
        return spec.step(s.language, s.context, model=self._models[key])

    def _specs(self, s: Settings) -> list[ModelSpec]:
        nano = [ModelSpec("cohere-nano", s.fast_device)] if s.mode == "fast" else []
        return [s.spec(), *nano, *s.extra()]

    def streamer(self, s: Settings):
        wanted = {(x.name, x.device, x.compute) for x in self._specs(s)}
        for key in [k for k in self._models if isinstance(k, tuple) and k not in wanted]:
            del self._models[key]
        gc.collect()                    # vor dem Laden: Auf 4 GB passt nur ein großes Modell
        step = self._step(s.spec(), s)
        return RollingStreamer(step.decode) if s.mode == "rolling" else SeekStreamer(step, s.context)

    def preview(self, s: Settings):
        return self._step(ModelSpec("cohere-nano", s.fast_device), s).decode

    def extra(self, s: Settings) -> list:
        return [(spec, self._step(spec, s)) for spec in s.extra()]

    def translator(self, s: Settings, targets: list[str]):
        return translate.create(s.translator, s.sources, targets)

    def tts(self, lang: str):
        if f"tts-{lang}" not in self._models:
            self._models[f"tts-{lang}"] = PiperTts(lang)
        return self._models[f"tts-{lang}"]


class Session:
    def __init__(self, settings: Settings, glossary: Glossary | None = None, factory=None):
        self.settings, self.glossary = settings, glossary or Glossary()
        self.factory = factory or ModelFactory()
        self.state = "stopped"
        self.hold = False               # True: Erkennung bekommt Stille, die Uhr läuft weiter
        self.lines: list[Line] = []
        self.open_text = self.preview_text = ""
        self._words: list[str] = []
        self._subscribers: list = []
        self._taps: list = []
        self._lock = threading.Lock()
        self._runner = self._dispatcher = None
        self._corrector = self._translator = None
        self._stop, self._silence = threading.Event(), threading.Event()

    # ------------------------------------------------------------ Steuern
    @property
    def text(self) -> str:
        return " ".join(self._words)

    def subscribe(self, callback):
        """callback(Event) aufrufen; gibt eine Funktion zum Abmelden zurück."""
        self._subscribers.append(callback)
        return lambda: self._subscribers.remove(callback) if callback in self._subscribers else None

    def tap(self, callback):
        """callback(chunk) mit jedem Stück Ton aufrufen. Muss sofort zurückkehren."""
        self._taps.append(callback)
        return lambda: self._taps.remove(callback) if callback in self._taps else None

    def set_glossary(self, glossary: Glossary) -> None:
        """Gilt ab dem nächsten Satz."""
        self.glossary = glossary
        for part in (self._corrector, self._translator):
            if part is not None:
                part.glossary = glossary

    def start(self) -> None:
        self.settings.validate()
        with self._lock:
            if self.state != "stopped":
                raise RuntimeError("Es läuft schon eine Aufnahme")
            self.state = "loading"
        if self._dispatcher not in (None, threading.current_thread()):
            self._dispatcher.join()
        self.lines, self._words, self.open_text, self.preview_text = [], [], "", ""
        self._stop, self._silence = threading.Event(), threading.Event()
        self._queued = self._translated = 0         # Sätze zum Übersetzen
        self._behind, self._behind_lock = (0, 0, 0), threading.Lock()
        self._events: "queue.Queue[Event | None]" = queue.Queue()
        self._dispatcher = threading.Thread(target=self._dispatch, args=(self._events,), daemon=True)
        self._runner = threading.Thread(target=self._run, daemon=True)
        self._dispatcher.start()
        self._runner.start()

    def stop(self, drain: bool = True) -> None:
        """Aufnahme beenden, Text fertigstellen. drain=False: nicht zu Ende vorlesen."""
        if not drain:
            self._silence.set()
        self._stop.set()

    def join(self, timeout: float | None = None) -> bool:
        """Warten, bis alles fertig und jedes Ereignis zugestellt ist."""
        end = None if timeout is None else time.monotonic() + timeout
        for t in (self._runner, self._dispatcher):
            if t is not None:
                t.join(None if end is None else max(0.0, end - time.monotonic()))
        return not any(t is not None and t.is_alive() for t in (self._runner, self._dispatcher))

    # ------------------------------------------------------------ Ereignisse
    def _emit(self, kind: str, **data) -> None:
        self._events.put(Event(kind, data))

    def _set(self, state: str) -> None:
        self.state = state
        self._emit("state", state=state)

    def _dispatch(self, events) -> None:
        while (event := events.get()) is not None:
            for callback in list(self._subscribers):
                try:
                    callback(event)
                except Exception as e:      # ein kaputter Abonnent schadet den anderen nicht
                    print(f"Fehler in {callback}: {type(e).__name__}: {e}")

    # ------------------------------------------------------------ Ablauf
    def _run(self) -> None:
        self._emit("state", state="loading")
        self._sinks, self._voices, self._sentences = [], {}, None
        try:
            with download.report_to(lambda text: self._emit("progress", text=text, download=True)):
                self._load()
            if not self._stop.is_set():
                self._record()
        except Exception as e:
            self._emit("error", text=str(e) or type(e).__name__)
            self._silence.set()
        finally:
            self._finish_speech()
            self._set("stopped")
            self._events.put(None)

    def _load(self) -> None:
        s = self.settings
        self._streamer, self._nano, self._extra = None, None, []
        self._corrector, self._translator, self._detect = self.glossary.corrector(), None, None
        if s.mode == "listen":
            return
        # Übersetzung und Stimmen zuerst: Fehlt etwas, steht es fest, bevor das große Modell lädt.
        if s.targets and s.language == translate.AUTO:
            self._detect = langid.Detector()
        if s.targets:
            self._emit("progress", text="Lade Übersetzung …")
            self._translator = GlossaryTranslator(self.factory.translator(s, s.targets), self.glossary,
                                                  lambda text: self._emit("warning", text=text))
            self._translator.load()
        if s.speak:
            self._emit("progress", text="Lade Stimmen …")
            tts = {k: self.factory.tts(k) for k in s.speak}
            sinks = open_sinks(s.speak, {k: tts[k].rate for k in s.speak})
            for sink in dict.fromkeys(sinks.values()):
                sink.start()
                self._sinks.append(sink)
            self._voices = {k: Voice(k, tts[k], sinks[k], self._silence, self._spoken) for k in s.speak}
        self._emit("progress", text=f"Lade {s.model} …")
        self._streamer = self.factory.streamer(s)
        if s.mode == "fast":
            self._emit("progress", text="Lade Vorschaumodell …")
            self._nano = self.factory.preview(s)
        self._extra = self.factory.extra(s)

    def _spoken(self, line: int, lang: str, audio: np.ndarray, rate: int) -> None:
        self._emit("audio", line=line, lang=lang, rate=rate, audio=audio)

    def _open_source(self) -> None:
        """Tonquelle und Queue. Der Callback schneidet exakt gleich lange Chunks."""
        s = self.settings
        size = int(round(s.tick * SR))
        self._chunks: "queue.Queue[np.ndarray]" = queue.Queue(maxsize=max(2, int(QUEUE_S / s.tick)))
        self._rest, self._dropped, self._overflows, self._eof = np.zeros(0, np.float32), 0, 0, threading.Event()

        self._sound: "queue.Queue[np.ndarray | None]" = queue.Queue(maxsize=int(QUEUE_S * SR / BLOCK))

        def callback(block, overflow) -> None:
            self._overflows += overflow
            if self._taps and not self._sound.full():
                self._sound.put_nowait(block)
            self._rest = np.concatenate([self._rest, block])
            while len(self._rest) >= size:
                chunk, self._rest = self._rest[:size].copy(), self._rest[size:]
                try:
                    self._chunks.put_nowait(chunk)
                except queue.Full:
                    self._dropped += 1          # Erkennung kommt nicht nach: Zeitlücke

        if s.source:
            self._source = FileStream(s.source, s.speed, callback, self._eof)
        else:
            try:
                self._source = Microphone(callback, s.mic)
            except Exception as e:
                raise RuntimeError(f"Mikrofon nicht verfügbar: {e}") from None

    def _feed_taps(self) -> None:
        """Plugins bekommen den Ton sofort und in kleinen Stücken, egal wie weit die Erkennung ist."""
        broken = set()
        while (block := self._sound.get()) is not None:
            for tap in list(self._taps):
                try:
                    tap(block)
                except Exception as e:
                    if tap not in broken:
                        broken.add(tap)
                        self._emit("warning", text=f"Plugin: {type(e).__name__}: {e}")

    def _record(self) -> None:
        s = self.settings
        self._heard = 0
        self._splitter = SentenceSplitter()
        self._open_source()
        feeder = threading.Thread(target=self._feed_taps, daemon=True)
        feeder.start()
        if self._translator:
            self._sentences = queue.Queue()
            self._mt = threading.Thread(target=self._translate, daemon=True)
            self._mt.start()
            for v in self._voices.values():
                v.start()
        fusion = Fusion([s.weight] + [spec.weight for spec, _ in self._extra])
        fused: "queue.Queue" = queue.Queue()
        workers = [FusionWorker(k, SeekStreamer(step, s.context), fused)
                   for k, (_, step) in enumerate(self._extra, 1)]
        fast = FastPreview(self._nano, lambda ws: self._show(" ".join(w.text for w in ws))) if self._nano else None
        for t in (*workers, *([fast] if fast else [])):
            t.start()
        streamer, shown = self._streamer, {}

        def fuse(new) -> list:
            """Neue Wörter des Hauptmodells und aller Zusatzmodelle fusionieren."""
            out = fusion.add(0, [FWord(w.text, w.start, w.end, w.prob) for w in new], streamer.seek / SR)
            while not fused.empty():
                out += fusion.add(*fused.get())
            return out

        def open_words() -> str:
            waiting = [w.text for w in fusion.waiting(0)] if workers else []
            return " ".join([*waiting, streamer.pending_text()]).strip()

        def take(chunk, final: bool = False) -> None:
            self._heard += len(chunk)
            if streamer is None:
                return
            if self.hold:
                chunk = np.zeros_like(chunk)
            for w in workers:
                w.chunks.put(chunk)
            if fast:
                fast.feed(chunk)
            t0 = time.monotonic()
            # Bei Rückstand Vorschau und Nachführen auslassen: fertiger Text geht vor.
            calm = self._chunks.empty() and not final
            new = streamer.add_chunk(chunk, preview=calm and not fast, resync=self._chunks.qsize() <= 2)
            if fast:
                fast.committed(streamer.seek)
            if workers:
                new = fuse(new)
            # Mit fast kennt das Hauptmodell keine Vorschau: Satz bleibt offen.
            self._words_done(new, quiet=calm and not fast and not open_words())
            self._emit("tick", time=self._heard / SR, compute_s=time.monotonic() - t0, lag=self._chunks.qsize())
            if not fast:
                self._show(open_words())
            self._warn(shown, workers)
            if fast and fast.error:
                self._emit("warning", text=f"Vorschau ausgefallen: {fast.error}")
                fast.error = None

        self._source.start()
        self._set("running")
        quiet_since, failed = time.monotonic(), False
        try:
            while not self._stop.is_set():
                try:
                    chunk = self._chunks.get(timeout=0.2)
                except queue.Empty:
                    if self._eof.is_set() and self._chunks.empty():
                        break
                    if not self._source.alive and time.monotonic() - quiet_since > 1:
                        raise RuntimeError("Das Mikrofon liefert keinen Ton mehr. Ist es noch angeschlossen?") from None
                    continue
                quiet_since = time.monotonic()
                take(chunk)
        except Exception as e:                  # Text bis hierher trotzdem fertigstellen
            self._emit("error", text=str(e) or type(e).__name__)
            failed = True
        self._set("stopping")
        self._source.stop()
        self._sound.put(None)
        feeder.join(5)
        if fast:
            fast.stop()
        new = []
        try:
            while not self._chunks.empty():     # nach Stopp: schon Gehörtes nicht wegwerfen
                take(self._chunks.get(), final=True)
            if len(self._rest):                 # angefangener Chunk am Ende
                take(self._rest, final=True)
            if streamer is not None:
                new = streamer.flush()
        except Exception as e:                  # Erkennung ausgefallen: Fertiges bleibt fertig
            if not failed:
                self._emit("error", text=str(e) or type(e).__name__)
        if streamer is not None:
            if workers:
                self._emit("progress", text="Zusatzmodelle rechnen zu Ende …")
                for w in workers:
                    w.chunks.put(None)
                for w in workers:
                    w.join()
                new = fuse(new) + fusion.flush()
            self._words_done(new, final=True)
            self._show("")

    # ------------------------------------------------------------ Text
    def _words_done(self, new, quiet: bool = False, final: bool = False) -> None:
        now = self._heard / SR
        new = self._corrector.add(new, final, now if quiet else 0.0)
        if new:
            self._words += [w.text for w in new]
            self._emit("final", text=" ".join(w.text for w in new))
        done = self._splitter.add(new)
        done += self._splitter.flush() if final else self._splitter.pause(now) if quiet else []
        self.open_text = self._splitter.open_text
        for sentence in done:
            self.lines.append(Line(sentence.start, sentence.end, sentence.text))
            index = len(self.lines) - 1
            language = self._detect(sentence.clean) if self._detect else self.settings.language
            self._emit("line", line=index, language=language, start=sentence.start, end=sentence.end, text=sentence.text,
                       open=self.open_text if sentence is done[-1] else "")
            if self._sentences is not None and sentence.clean:
                self._queued += 1
                self._sentences.put((index, sentence.clean, language))

    def _show(self, text: str) -> None:
        if text != self.preview_text:
            self.preview_text = text
            self._emit("preview", text=text)

    def _warn(self, shown: dict, workers) -> None:
        self._report_backlog()
        if self._overflows and "overflows" not in shown:
            shown["overflows"] = True
            self._emit("warning", text="Der Audiopuffer des Mikrofons lief über, es fehlt etwas Ton")
        for (spec, _), w in zip(self._extra, workers):
            if w.error and w.index not in shown:
                shown[w.index] = True
                self._emit("warning", text=f"{spec.name} ausgefallen: {w.error}")
        for lang, v in self._voices.items():
            if error := v.take_error():
                self._emit("warning", text=f"Stimme {lang}: {error}")

    def _report_backlog(self) -> None:
        """Erkennung und Übersetzung melden aus verschiedenen Threads; der letzte Stand muss stimmen."""
        with self._behind_lock:
            chunks, sentences = self._chunks.qsize(), self._queued - self._translated
            sound = chunks * self.settings.tick
            now = (sound if chunks >= 2 and sound >= 3 else 0, sentences if sentences > 3 else 0,
                   self._dropped * self.settings.tick)
            if now != self._behind:
                self._behind = now
                self._emit("backlog", sound_s=now[0], sentences=now[1], lost_s=now[2])

    # ------------------------------------------------------------ Übersetzung und Stimme
    def _translate(self) -> None:
        targets = self.settings.targets
        while (item := self._sentences.get()) is not None:
            index, sentence, source = item
            try:
                texts = translate.into(self._translator, sentence, source, targets)
            except Exception as e:      # ein Satz fehlt, der nächste geht weiter
                self._emit("warning", text=f"Übersetzung: {type(e).__name__}: {e}")
                continue
            finally:
                self._translated += 1
                self._report_backlog()
            for lang, text in texts.items():
                self.lines[index].translations[lang] = text
                self._emit("translation", line=index, lang=lang, text=text)
                if lang in self._voices and lang != source and text and not self._silence.is_set():
                    self._voices[lang].say(index, text)

    def _finish_speech(self) -> None:
        """Rest übersetzen und, falls gewünscht, zu Ende vorlesen."""
        if self._sentences is not None:
            self._sentences.put(None)
            self._mt.join()
            for v in self._voices.values():
                v.finish()
            for lang, v in self._voices.items():
                v.join()
                if error := v.take_error():
                    self._emit("warning", text=f"Stimme {lang}: {error}")
        for sink in self._sinks:
            try:
                sink.stop()
            except Exception as e:
                self._emit("warning", text=f"Ausgabegerät: {e}")
