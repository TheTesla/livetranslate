"""interpret.py — fertigen Text satzweise übersetzen und vorlesen (`--translate`, `--speak`).

Fertige Wörter -> SentenceSplitter -> NLLB (ein Thread) -> je Sprache Piper (ein Thread)
-> Ausgabegerät oder WAV-Datei. Übersetzt wird nur fertiger Text, deshalb wird nie etwas
Gesprochenes nachträglich geändert. Alles rechnet auf der CPU, die GPU bleibt der Erkennung.
"""

from __future__ import annotations

import queue
import re
import threading
import wave
from collections import deque
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
VOICE_DIR = ROOT / "models" / "piper"
# Sprachkürzel -> (NLLB-Code, Piper-Stimme); beide Stimmen sind gemeinfrei bzw. CC0.
LANGUAGES = {"en": ("eng_Latn", "en_US-ljspeech-medium"),
             "es": ("spa_Latn", "es_ES-davefx-medium")}
SOURCES = {"de": "deu_Latn", "en": "eng_Latn", "es": "spa_Latn", "fr": "fra_Latn"}

PAUSE_S = 2.0               # so lange nichts gesagt: Satz gilt als beendet
MIN_WORDS = 3
MAX_WORDS = 30              # spätestens dann schneiden, möglichst an einem Komma
CHARS_PER_S = 15            # grobes Sprechtempo, nur zum Schätzen des Rückstands
FILLER = re.compile(r"(?<!\w)(?:äh+m*|ähm+|öh+m*|hm+)(?!\w)[,.]?\s*", re.IGNORECASE)
ABBREVIATION = re.compile(r"(?:^|\W)(?:\w|\d+|bzw|ca|Chr|Dr|etc|evtl|ggf|inkl|Mio|Mrd|Nr|Prof|sog|St|usw|vgl)\.$")


def ends_sentence(word: str) -> bool:
    word = word.rstrip("\"'“”»«)")
    return word.endswith(("!", "?", "…")) or (word.endswith(".") and not ABBREVIATION.search(word))


class SentenceSplitter:
    """add(neue fertige Wörter) -> fertige Sätze."""

    def __init__(self):
        self.words = []

    def _take(self, n: int) -> list[str]:
        text = " ".join(w.text for w in self.words[:n])
        self.words = self.words[n:]
        text = FILLER.sub("", text).strip(" ,")
        return [text] if re.search(r"\w", text) else []

    def add(self, new) -> list[str]:
        out = []
        for w in new:
            if self.words and w.start - self.words[-1].end >= PAUSE_S:
                out += self._take(len(self.words))
            self.words.append(w)
            # Einzelne Wörter ("Ja.") übersetzt NLLB schlecht, sie gehen mit dem nächsten Satz.
            if ends_sentence(w.text) and len(self.words) >= MIN_WORDS:
                out += self._take(len(self.words))
            elif len(self.words) >= MAX_WORDS:
                commas = [i for i, x in enumerate(self.words, 1) if x.text.endswith((",", ";", ":"))]
                out += self._take(commas[-1] if commas and commas[-1] >= MAX_WORDS // 3
                                  else len(self.words))
        return out

    def pause(self, now: float) -> list[str]:
        """Gerade spricht niemand; now: Audiozeit aus der Sample-Zahl."""
        return self.flush() if self.words and now - self.words[-1].end >= PAUSE_S else []

    def flush(self) -> list[str]:
        return self._take(len(self.words))


def parse_targets(text: str) -> dict[str, str]:
    """"en,es=kopfhoerer" -> {"en": "", "es": "kopfhoerer"}"""
    out = {}
    for part in filter(None, (p.strip() for p in text.split(","))):
        lang, _, sink = part.partition("=")
        if lang not in LANGUAGES:
            raise ValueError(f"Sprache {lang!r} unbekannt, möglich: {', '.join(LANGUAGES)}")
        out[lang] = sink
    return out


def speed_for(lag_s: float) -> float:
    """Sprechtempo je nach Ton, der noch zu sprechen ist (mit dem aktuellen Satz)."""
    return 1.0 if lag_s < 8 else 1.2 if lag_s < 14 else 1.4


class Speaker:
    """Ein Ausgabegerät. Eine Sprache: auf beiden Ohren; zwei: links und rechts."""

    def __init__(self, device: str, langs: list[str], rate: int):
        if len(langs) > 2:
            raise ValueError("höchstens zwei Sprachen je Ausgabegerät")
        self.langs, self.rate = langs, rate
        self._parts = {lang: deque() for lang in langs}
        self._lock = threading.Lock()
        self._idle = threading.Condition(self._lock)
        self._stream = None
        self.device = int(device) if device.isdigit() else device or None

    def start(self) -> None:
        import sounddevice as sd
        self._stream = sd.OutputStream(samplerate=self.rate, channels=2, dtype="float32",
                                       device=self.device, callback=self.callback)
        self._stream.start()

    def callback(self, out, frames, time_info, status) -> None:  # noqa: ANN001
        out.fill(0)
        with self._lock:
            for k, lang in enumerate(self.langs):
                parts, pos = self._parts[lang], 0
                while parts and pos < frames:
                    n = min(frames - pos, len(parts[0]))
                    if len(self.langs) == 1:
                        out[pos:pos + n] = parts[0][:n, None]
                    else:
                        out[pos:pos + n, k] = parts[0][:n]
                    parts[0] = parts[0][n:]
                    if not len(parts[0]):
                        parts.popleft()
                    pos += n
            self._idle.notify_all()

    def play(self, lang: str, audio: np.ndarray) -> None:
        with self._lock:
            self._parts[lang].append(audio)

    def _left(self, lang: str) -> float:
        return sum(map(len, self._parts[lang])) / self.rate

    def wait(self, lang: str, below_s: float, stop: threading.Event) -> None:
        """Warten, bis höchstens below_s Ton übrig ist: erst dann steht das Tempo fest."""
        with self._idle:
            while self._left(lang) > below_s and not stop.is_set():
                self._idle.wait(0.2)

    def stop(self) -> None:
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()


class WavFile:
    """Wie Speaker, schreibt aber ohne Pausen in eine Datei."""

    def __init__(self, path: str, rate: int):
        self._wav = wave.open(path, "wb")
        self._wav.setnchannels(1)
        self._wav.setsampwidth(2)
        self._wav.setframerate(rate)

    def start(self) -> None:
        pass

    def play(self, lang: str, audio: np.ndarray) -> None:
        self._wav.writeframes((np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes())

    def wait(self, lang: str, below_s: float, stop: threading.Event) -> None:
        pass

    def stop(self) -> None:
        self._wav.close()


class PiperTts:
    def __init__(self, voice: str):
        from piper_tts import PiperVoice
        path = VOICE_DIR / f"{voice}.onnx"
        if not path.exists():
            from piper_tts.download_voices import download_voice
            print(f"Lade Stimme {voice} herunter …")
            VOICE_DIR.mkdir(parents=True, exist_ok=True)
            download_voice(voice, VOICE_DIR)
        self._voice = PiperVoice.load(path)
        self.rate = self._voice.config.sample_rate
        self._length = self._voice.config.length_scale

    def __call__(self, text: str, speed: float):
        """Liefert Ton stückweise: je Teilsatz, damit der Anfang früh hörbar ist."""
        from piper_tts import SynthesisConfig
        for chunk in self._voice.synthesize(text, SynthesisConfig(length_scale=self._length / speed)):
            yield chunk.audio_float_array.astype(np.float32)
        yield np.zeros(int(0.25 * self.rate), np.float32)       # Pause zwischen Sätzen


class Voice(threading.Thread):
    """Liest die Sätze einer Sprache der Reihe nach vor."""

    def __init__(self, lang: str, tts, sink, stop: threading.Event):
        super().__init__(daemon=True)
        self.lang, self.tts, self.sink, self.stopped = lang, tts, sink, stop
        self.texts: "queue.Queue[str | None]" = queue.Queue()
        self.error = ""

    def lag(self, text: str) -> float:
        return sum(len(t) for t in [text, *list(self.texts.queue)] if t) / CHARS_PER_S

    def run(self) -> None:
        try:
            while (text := self.texts.get()) is not None:
                self.sink.wait(self.lang, 0.3, self.stopped)
                for audio in self.tts(text, speed_for(self.lag(text))):
                    if self.stopped.is_set():
                        return
                    self.sink.play(self.lang, audio)
            self.sink.wait(self.lang, 0.0, self.stopped)
        except Exception as e:  # Übersetzung und Erkennung laufen weiter
            self.error = f"{type(e).__name__}: {e}"


class Interpreter(threading.Thread):
    """feed() aus der Hauptschleife aufrufen; show(lang, text) zeigt Übersetzungen."""

    def __init__(self, translate, langs: list[str], voices: dict[str, Voice], show):
        super().__init__(daemon=True)
        self.translate, self.langs, self.voices, self.show = translate, langs, voices, show
        self.splitter = SentenceSplitter()
        self.sentences: "queue.Queue[str | None]" = queue.Queue()
        self.lines = {lang: [] for lang in langs}
        self.error = ""

    def feed(self, new, now: float, quiet: bool = False) -> None:
        """quiet: die Vorschau ist leer, es folgt also kein weiteres Wort zum offenen Satz."""
        for s in self.splitter.add(new) + (self.splitter.pause(now) if quiet else []):
            self.sentences.put(s)

    def run(self) -> None:
        while (sentence := self.sentences.get()) is not None:
            try:
                texts = self.translate(sentence)
            except Exception as e:  # ein Satz fehlt, der nächste geht weiter
                self.error = f"{type(e).__name__}: {e}"
                continue
            for lang, text in zip(self.langs, texts):
                text = re.sub(r"^[-–]\s*", "", text)      # NLLB setzt vor Kurzes gern "- "
                self.lines[lang].append(text)
                self.show(lang, text)
                if lang in self.voices:
                    self.voices[lang].texts.put(text)
        for v in self.voices.values():
            v.texts.put(None)

    def problems(self) -> str:
        """Neue Fehler, jeder wird einmal gemeldet."""
        out = ""
        for name, part in [("Übersetzung", self), *((f"Stimme {k}", v) for k, v in self.voices.items())]:
            if part.error:
                out += f" ⚠ {name}: {part.error}"
                part.error = ""
        if self.sentences.qsize() > 3:
            out += f" ⚠ Übersetzung {self.sentences.qsize()} Sätze zurück"
        return out

    def finish(self) -> None:
        """Rest übersetzen und zu Ende vorlesen."""
        for s in self.splitter.flush():
            self.sentences.put(s)
        self.sentences.put(None)
        self.join()
        for v in self.voices.values():
            v.join()


def build(source: str, targets: dict[str, str], speak: dict[str, str], show):
    """Modelle laden -> (Interpreter, Ausgaben, Stopp-Signal). Starten muss der Aufrufer."""
    from livetranslate.translate import NllbTranslator, load_glossary_into
    langs = list(dict.fromkeys([*targets, *speak]))
    mt = NllbTranslator(device="cpu", beam_size=1)        # Beam 2: kaum besser, siehe docs
    load_glossary_into(mt, str(ROOT / "glossary.json"))
    mt.load()
    codes = [LANGUAGES[k][0] for k in langs]
    stop, sinks, voices = threading.Event(), [], {}
    tts = {lang: PiperTts(LANGUAGES[lang][1]) for lang in speak}
    for device in dict.fromkeys(speak.values()):
        group = [k for k in speak if speak[k] == device]
        rates = {tts[k].rate for k in group}
        if len(rates) > 1:
            raise ValueError("Stimmen mit verschiedenen Abtastraten brauchen getrennte Geräte")
        if device.endswith(".wav") and len(group) > 1:
            raise ValueError("je Sprache eine eigene WAV-Datei angeben")
        sink = WavFile(device, rates.pop()) if device.endswith(".wav") else Speaker(device, group, rates.pop())
        sinks.append(sink)
        for k in group:
            voices[k] = Voice(k, tts[k], sink, stop)
    return (Interpreter(lambda s: mt.translate_all(s, SOURCES[source], codes), langs, voices, show),
            sinks, stop)
