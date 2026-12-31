"""Fertigen Text in Sätze schneiden und Übersetzungen vorlesen (Piper, auf der CPU).

Vorgelesen wird nur, was fertig ist, deshalb wird nie etwas Gesprochenes nachträglich geändert.
"""
from __future__ import annotations

import queue
import re
import threading
import time
import wave
from collections import deque
from dataclasses import dataclass

import numpy as np

from livetranslate import audio as devices
from livetranslate.extras import MissingExtra
from livetranslate.paths import model_dir

VOICES = {"en": "en_US-ljspeech-medium", "es": "es_ES-davefx-medium", "fr": "fr_FR-siwis-medium",
          "it": "it_IT-paola-medium", "de": "de_DE-thorsten-medium"}

DEAD_S = 2.0                # so lange holt das Ausgabegerät keinen Ton ab: abgezogen
PAUSE_S = 2.0               # so lange nichts gesagt: Satz gilt als beendet
MIN_WORDS = 3
MAX_WORDS = 30              # spätestens dann schneiden, möglichst an einem Komma
CHARS_PER_S = 15            # grobes Sprechtempo, nur zum Schätzen des Rückstands
FILLER = re.compile(r"(?<!\w)(?:äh+m*|ähm+|öh+m*|hm+)(?!\w)[,.]?\s*", re.IGNORECASE)
ABBREVIATION = re.compile(r"(?:^|\W)(?:\w|\d+|bzw|ca|Chr|Dr|etc|evtl|ggf|inkl|Mio|Mrd|Nr|Prof|sog|St|usw|vgl)\.$")


def ends_sentence(word: str) -> bool:
    word = word.rstrip("\"'“”»«)")
    return word.endswith(("!", "?", "…")) or (word.endswith(".") and not ABBREVIATION.search(word))


@dataclass(frozen=True)
class Sentence:
    text: str           # wie erkannt
    clean: str          # ohne "äh", "ähm": das wird übersetzt; leer: nichts zu übersetzen
    start: float
    end: float


class SentenceSplitter:
    """add(neue fertige Wörter) -> fertige Sätze. Kein Wort geht verloren."""

    def __init__(self):
        self.words = []

    @property
    def open_text(self) -> str:
        return " ".join(w.text for w in self.words)

    def _take(self, n: int) -> list[Sentence]:
        part, self.words = self.words[:n], self.words[n:]
        if not part:
            return []
        text = " ".join(w.text for w in part)
        clean = FILLER.sub("", text).strip(" ,")
        return [Sentence(text, clean if re.search(r"\w", clean) else "", part[0].start, part[-1].end)]

    def add(self, new) -> list[Sentence]:
        out = []
        for w in new:
            if self.words and w.start - self.words[-1].end >= PAUSE_S:
                out += self._take(len(self.words))
            self.words.append(w)
            # Einzelne Wörter ("Ja.") übersetzen Modelle schlecht, sie gehen mit dem nächsten Satz.
            if ends_sentence(w.text) and len(self.words) >= MIN_WORDS:
                out += self._take(len(self.words))
            elif len(self.words) >= MAX_WORDS:
                commas = [i for i, x in enumerate(self.words, 1) if x.text.endswith((",", ";", ":"))]
                out += self._take(commas[-1] if commas and commas[-1] >= MAX_WORDS // 3
                                  else len(self.words))
        return out

    def pause(self, now: float) -> list[Sentence]:
        """Gerade spricht niemand; now: Audiozeit aus der Sample-Zahl."""
        return self._take(len(self.words)) if self.words and now - self.words[-1].end >= PAUSE_S else []

    def flush(self) -> list[Sentence]:
        return self._take(len(self.words))


def parse_targets(text: str, possible=VOICES) -> dict[str, str]:
    """"en,es=kopfhoerer" -> {"en": "", "es": "kopfhoerer"}"""
    out = {}
    for part in filter(None, (p.strip() for p in text.split(","))):
        lang, _, sink = part.partition("=")
        if possible is not None and lang not in possible:
            raise ValueError(f"Sprache {lang!r} unbekannt, möglich: {', '.join(possible)}")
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
        self._stream = devices._sounddevice().OutputStream(samplerate=self.rate, channels=2, dtype="float32",
                                       device=self.device, callback=self.callback)
        self._stream.start()

    def callback(self, out, frames, time_info, status) -> None:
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

    def play(self, lang: str, sound: np.ndarray) -> None:
        with self._lock:
            self._parts[lang].append(sound)

    def _left(self, lang: str) -> float:
        return sum(map(len, self._parts[lang])) / self.rate

    def wait(self, lang: str, below_s: float, stop: threading.Event) -> None:
        """Warten, bis höchstens below_s Ton übrig ist: erst dann steht das Tempo fest."""
        with self._idle:
            left, since = self._left(lang), time.monotonic()
            while left > below_s and not stop.is_set():
                self._idle.wait(0.2)
                if (now := self._left(lang)) != left:
                    left, since = now, time.monotonic()
                elif time.monotonic() - since > DEAD_S:
                    raise RuntimeError("nimmt keinen Ton mehr an. Ist es noch angeschlossen?")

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


class NullSink:
    """Kein Ausgabegerät: Der Ton geht nur als Ereignis hinaus, etwa an die Zuhörerseite."""

    def start(self) -> None:
        pass

    def play(self, lang: str, audio: np.ndarray) -> None:
        pass

    def wait(self, lang: str, below_s: float, stop: threading.Event) -> None:
        pass

    def stop(self) -> None:
        pass


class PiperTts:
    def __init__(self, lang: str):
        try:
            from piper_tts import PiperVoice, SynthesisConfig
        except ImportError:
            raise MissingExtra("Die Sprachausgabe", "speech") from None
        voice, folder = VOICES[lang], model_dir() / "piper"
        path = folder / f"{voice}.onnx"
        if not path.exists():
            from piper_tts.download_voices import download_voice
            folder.mkdir(parents=True, exist_ok=True)
            download_voice(voice, folder)
        self._voice, self._config = PiperVoice.load(path), SynthesisConfig
        self.rate = self._voice.config.sample_rate
        self._length = self._voice.config.length_scale

    def __call__(self, text: str, speed: float):
        """Liefert Ton stückweise: je Teilsatz, damit der Anfang früh hörbar ist."""
        for chunk in self._voice.synthesize(text, self._config(length_scale=self._length / speed)):
            yield chunk.audio_float_array.astype(np.float32)
        yield np.zeros(int(0.25 * self.rate), np.float32)       # Pause zwischen Sätzen


class Voice(threading.Thread):
    """Liest die Sätze einer Sprache der Reihe nach vor.

    done(key, lang, audio, rate) bekommt jeden Satz am Stück, auch wenn das Ausgabegerät ausfällt.
    """

    def __init__(self, lang: str, tts, sink, stop: threading.Event, done=lambda *a: None):
        super().__init__(daemon=True)
        self.lang, self.tts, self.sink, self.stopped, self.done = lang, tts, sink, stop, done
        self._texts: "queue.Queue" = queue.Queue()
        self._error = ""

    def say(self, key, text: str) -> None:
        self._texts.put((key, text))

    def finish(self) -> None:
        """Alles Übrige vorlesen, dann endet der Thread."""
        self._texts.put(None)

    def take_error(self) -> str:
        """Neuer Fehler, jeder wird einmal gemeldet."""
        error, self._error = self._error, ""
        return error

    def _sink(self, action: str, *args) -> None:
        try:
            getattr(self.sink, action)(self.lang, *args)
        except Exception as e:
            self._error = f"Ausgabegerät: {e}"
            self.sink = NullSink()

    def lag(self, text: str) -> float:
        return sum(len(x[1]) for x in [(0, text), *list(self._texts.queue)] if x) / CHARS_PER_S

    def run(self) -> None:
        while (item := self._texts.get()) is not None:
            key, text = item
            self._sink("wait", 0.3, self.stopped)
            speed = 1.0 if isinstance(self.sink, NullSink) else speed_for(self.lag(text))
            parts = []
            try:
                for audio in self.tts(text, speed):
                    if self.stopped.is_set():
                        return
                    self._sink("play", audio)
                    parts.append(audio)
            except Exception as e:      # ein Satz fehlt, der nächste geht weiter
                self._error = f"{type(e).__name__}: {e}"
                continue
            self.done(key, self.lang, np.concatenate(parts), self.tts.rate)
        self._sink("wait", 0.0, self.stopped)


def open_sinks(speak: dict[str, str], rates: dict[str, int]) -> dict:
    """{Sprache: Gerät} -> {Sprache: Ausgabe}. Gerät: "" Standard, Nummer, Name, "none" oder datei.wav."""
    out = {}
    for device in dict.fromkeys(speak.values()):
        group = [k for k in speak if speak[k] == device]
        if device == "none":
            out.update({k: NullSink() for k in group})
            continue
        if len({rates[k] for k in group}) > 1:
            raise ValueError("Stimmen mit verschiedenen Abtastraten brauchen getrennte Geräte")
        if device.endswith(".wav"):
            if len(group) > 1:
                raise ValueError("je Sprache eine eigene WAV-Datei angeben")
            sink = WavFile(device, rates[group[0]])
        else:
            sink = Speaker(device, group, rates[group[0]])
        out.update({k: sink for k in group})
    return out
