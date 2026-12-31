"""Attrappen für Modelle: Erkennung, Übersetzung und Stimme ohne Downloads und ohne GPU."""
import numpy as np

from livetranslate.asr.seek_stream import SR, TimedWord


class FakeStreamer:
    """Hört jede Sekunde Ton das nächste Wort aus `script`. Stille ergibt nichts."""
    replay = None

    def __init__(self, script):
        self.script, self.words, self.preview, self.seek, self.heard = script.split(), [], [], 0, []
        self._audio = np.zeros(0, np.float32)

    def add_chunk(self, chunk, preview=True, resync=True):
        self.heard.append(np.array(chunk))
        self._audio = np.concatenate([self._audio, chunk])
        new = []
        while len(self._audio) >= SR:
            t = self.seek / SR
            if np.abs(self._audio[:SR]).max() > 0 and self.script:
                new.append(TimedWord(self.script.pop(0), t, t + 0.8))
            self._audio, self.seek = self._audio[SR:], self.seek + SR
        self.words += new
        self.preview = [TimedWord("…", self.seek / SR, self.seek / SR + 0.1)] if self.script and preview else []
        return new

    def flush(self):
        t, new = self.seek / SR, []
        for w in self.script:
            new.append(TimedWord(w, t, t + 0.8))
        self.script, self.preview = [], []
        self.words += new
        return new

    @property
    def committed_text(self):
        return " ".join(w.text for w in self.words)

    def pending_text(self):
        return " ".join(w.text for w in self.preview)


class FakeTranslator:
    placeholder = "XG{}"

    def __init__(self, sources, targets):
        self.sources = sources

    def load(self):
        pass

    def translate(self, text, source, targets):
        assert source in self.sources and source not in targets
        if "KAPUTT" in text:
            raise RuntimeError("Modell streikt")
        return [f"{t}:{text}" if source == "de" else f"{source}>{t}:{text}" for t in targets]


class FakeTts:
    rate = 100

    def __init__(self, lang):
        self.lang = lang

    def __call__(self, text, speed):
        yield np.full(len(text), 0.1, np.float32)


class FakeFactory:
    def __init__(self, script="Das ist gut. Wir fahren heute los."):
        self.script, self.streamers = script, []

    def streamer(self, settings):
        self.streamers.append(FakeStreamer(self.script))
        return self.streamers[-1]

    def preview(self, settings):
        return lambda audio: [TimedWord("schnell", 0, 0.1)]

    def extra(self, settings):
        return []

    def translator(self, settings, targets):
        return FakeTranslator(settings.sources, targets)

    def tts(self, lang):
        return FakeTts(lang)
