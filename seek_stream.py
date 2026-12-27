"""seek_stream.py — Live-Dekodierung mit denselben Schritten wie ein Offline-Lauf.

faster-whisper transkribiert eine Datei nicht mit gleitenden Fenstern, sondern:
Fenster dekodieren, vollständige Segmente übernehmen, an deren ENDE weitermachen.
SeekStreamer macht live dasselbe:

      seek                                   jetzt
       |—— wächst alle update_s ——————————————|       -> Vorschau (änderbar)
       |———————————— context_s ———————————————|       -> Offline-Schritt:
       |== fertige Segmente ==|~~ Rest ~~|               Text fertig, seek rückt vor

Jede Audiostelle kommt genau einmal in den fertigen Text. Es gibt dort keine
Überlappung, also auch nichts, was doppelt, verloren oder verwürfelt werden kann.
Fertiger Text ist unveränderlich und hinkt höchstens context_s + update_s nach.

Nachführen: Die Fenstergrenzen hängen vom Pegel der ganzen Datei ab (WhisperStep),
und eine um 20 ms andere Grenze verschiebt alle folgenden. Steigt der Pegel in den
ersten resync_s Sekunden, wird die Fensterkette deshalb nebenbei von vorn mit dem
neuen Pegel nachgerechnet, bis sie den Live-Stand einholt; ab dort gelten ihre Grenzen.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

SR = 16000
FPS = 100           # Whisper-Frames pro Sekunde
HOP = SR // FPS
MARGIN = 2 * HOP     # echtes Nachbar-Audio für die FFT an den Fensterrändern


@dataclass(frozen=True)
class TimedWord:
    text: str
    start: float
    end: float
    prob: float = 1.0


class _StepDone(Exception):
    pass


def decode_options(language: str | None, beam_size: int, context_s: float) -> dict:
    """Gemeinsame Optionen für live und offline — nur so sind beide vergleichbar."""
    return dict(language=language, beam_size=beam_size, word_timestamps=True,
                condition_on_previous_text=False, vad_filter=False,
                chunk_length=int(context_s))


class _FixedFeatures:
    """Reicht fertige Mel-Features an transcribe() durch, sonst wie das Original."""

    def __init__(self, original, features):
        self._original, self._features = original, features

    def __getattr__(self, name):
        return getattr(self._original, name)

    def __call__(self, audio, padding=160, chunk_length=None):
        fe = self._original
        if chunk_length is not None:
            fe.n_samples = chunk_length * fe.sampling_rate
            fe.nb_max_frames = fe.n_samples // fe.hop_length
        return self._features


class WhisperStep:
    """Ein Offline-Fensterschritt auf Live-Audio, mit laufendem Pegel.

    faster-whisper kappt das Log-Mel bei (Maximum der GANZEN Datei) - 8. Pro
    Fenster normalisiert ergäben sich andere Features und damit anderer Text.
    Live ist das Dateimaximum unbekannt; `peak` ist das Maximum des bisherigen
    Streams und stimmt überein, sobald die lauteste Stelle vorbei ist.
    """

    def __init__(self, model, **options):
        self.model, self.options = model, options
        self.peak = -10.0

    def _raw_mel(self, pre: np.ndarray, audio: np.ndarray, post: np.ndarray) -> np.ndarray:
        fe = self.model.feature_extractor
        wave = np.concatenate([pre, audio, post]).astype(np.float32)
        if len(post) < HOP:                 # Stream-Ende: wie offline mit Stille auffüllen
            wave = np.pad(wave, (0, HOP))
        window = np.hanning(fe.n_fft + 1)[:-1].astype("float32")
        spec = fe.stft(wave, fe.n_fft, fe.hop_length, window=window,
                       return_complex=True).astype("complex64")
        mel = np.log10(np.clip(fe.mel_filters @ (np.abs(spec[..., :-1]) ** 2), 1e-10, None))
        first = len(pre) // HOP
        return mel[:, first:first + len(audio) // HOP + 1]

    def observe(self, pre: np.ndarray, audio: np.ndarray, post: np.ndarray) -> None:
        """Pegel nachführen, sobald Audio da ist (nur CPU, kein Modell)."""
        self.peak = max(self.peak, float(self._raw_mel(pre, audio, post).max()))

    def _mel(self, pre: np.ndarray, audio: np.ndarray, post: np.ndarray) -> np.ndarray:
        mel = self._raw_mel(pre, audio, post)
        # self.peak gehört observe(): Würde ein Fenster ihn hier anheben, bliebe der
        # Anstieg in SeekStreamer._observe() unbemerkt und das Nachführen fiele aus.
        peak = max(self.peak, float(mel.max()))
        return ((np.maximum(mel, peak - 8.0) + 4.0) / 4.0).astype(np.float32)

    def __call__(self, pre, audio, post) -> tuple[list[TimedWord], float]:
        model, original = self.model, self.model.feature_extractor
        features = self._mel(pre, audio, post)
        model.feature_extractor = _FixedFeatures(original, features)
        try:
            return decode_step(model, audio, **self.options)
        finally:
            model.feature_extractor = original


def decode_step(model, audio: np.ndarray, **options) -> tuple[list[TimedWord], float]:
    """Genau EIN Fensterschritt von faster-whisper.

    Returns: Wörter (Zeiten relativ zu audio) und um wie viele Sekunden der
    Offline-Lauf danach vorrücken würde. faster-whisper gibt diesen Wert nicht
    heraus; er wird an _split_segments_by_timestamps abgegriffen, und der zweite
    encode()-Aufruf (= nächstes Fenster) bricht ab, statt GPU-Zeit zu kosten.
    """
    split, encode = model._split_segments_by_timestamps, model.encode
    seen: dict = {"encodes": 0}

    def split_hook(*args, **kwargs):
        seen["result"] = split(*args, **kwargs)
        return seen["result"]

    def encode_hook(*args, **kwargs):
        if seen["encodes"]:
            raise _StepDone
        seen["encodes"] += 1
        return encode(*args, **kwargs)

    words: list[TimedWord] = []
    model._split_segments_by_timestamps, model.encode = split_hook, encode_hook
    try:
        segments, _ = model.transcribe(np.ascontiguousarray(audio, np.float32), **options)
        for s in segments:
            words += [TimedWord(w.word.strip(), float(w.start), float(w.end),
                                float(w.probability))
                      for w in s.words or [] if w.word.strip()]
    except _StepDone:
        pass
    finally:
        del model._split_segments_by_timestamps, model.encode

    full = len(audio) / SR
    if "result" not in seen:                # keine Sprache: ganzes Fenster überspringen
        return words, full
    current, seek, single_ending = seen["result"]
    if not single_ending:                   # wie generate_segments(): Ende des letzten Worts
        ends = [w["end"] for seg in current for w in seg.get("words") or []]
        if ends and ends[-1] > 0:
            seek = round(ends[-1] * FPS)
    advance = seek / FPS
    return words, min(advance, full) if advance > 0 else full


@dataclass
class SeekStreamer:
    """Audio-Chunks hinein, fertige Wörter heraus; `preview` ist der änderbare Rest.

    step(davor, audio, danach) -> (Wörter, Vorrücken in s); siehe WhisperStep.
    Hat step `observe` und `peak`, wird der Pegel nachgeführt (siehe Modul-Doku).
    """

    step: object
    context_s: float = 24.0
    resync_s: float = 300.0                 # 0 = nie nachführen
    words: list[TimedWord] = field(default_factory=list)
    preview: list[TimedWord] = field(default_factory=list)
    seek: int = 0                           # Sample-Index des Fensteranfangs
    replay: int | None = None               # Stand der nachgerechneten Kette
    _audio: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float32))
    _base: int = 0                          # Sample-Index von _audio[0]
    _seen: int = 0                          # bis hierhin ist der Pegel bekannt

    @property
    def _end(self) -> int:
        return self._base + len(self._audio)

    @property
    def _size(self) -> int:
        return int(self.context_s * SR)

    def _cut(self, start: int, stop: int) -> np.ndarray:
        return self._audio[max(0, start - self._base):max(0, stop - self._base)]

    def _decode(self, start: int, size: int) -> tuple[list[TimedWord], int]:
        """Ein Schritt ab `start`; Wörter in Stream-Zeit und nächster Fensteranfang."""
        stop = start + size
        words, advance = self.step(self._cut(start - MARGIN, start), self._cut(start, stop),
                                   self._cut(stop, stop + MARGIN))
        skip = min(size, max(round(advance * FPS), 1) * HOP)    # bleibt im 10-ms-Raster
        t0 = start / SR
        return [TimedWord(w.text, w.start + t0, w.end + t0, w.prob) for w in words], start + skip

    def _move(self, new: list[TimedWord], seek: int) -> list[TimedWord]:
        self.seek = seek
        self.words += new
        # Bis zum nächsten Takt zeigt die alte Vorschau den noch offenen Rest.
        self.preview = [w for w in self.preview if (w.start + w.end) / 2 > seek / SR]
        return new

    # ------------------------------------------------------------ Nachführen
    def _observe(self, final: bool = False) -> None:
        stop = self._end if final else (self._end - MARGIN) // HOP * HOP
        if not hasattr(self.step, "observe") or stop - self._seen < HOP:
            return
        before = self.step.peak
        self.step.observe(self._cut(self._seen - MARGIN, self._seen),
                          self._cut(self._seen, stop), self._cut(stop, stop + MARGIN))
        self._seen = stop
        if self.step.peak > before and self.seek > 0 and self._base == 0:
            self.replay = 0

    def _replay_step(self, size: int) -> list[TimedWord]:
        words, self.replay = self._decode(self.replay, size)
        if self.replay < self.seek:
            return []
        # Eingeholt: neue Grenze übernehmen, nur noch nicht Ausgegebenes anhängen.
        done = self.words[-1].end if self.words else 0.0
        seek, self.replay = self.replay, None
        return self._move([w for w in words if (w.start + w.end) / 2 > done], seek)

    # ------------------------------------------------------------ Ein-/Ausgabe
    def add_chunk(self, chunk: np.ndarray, preview: bool = True,
                  resync: bool = True) -> list[TimedWord]:
        """Neues Audio; gibt neu fertiggestellte Wörter zurück.

        preview/resync=False spart Rechenzeit, etwa bei Rückstand.
        """
        self._audio = np.concatenate([self._audio, np.asarray(chunk, np.float32)])
        self._observe()
        size, need = self._size, self._size + MARGIN
        new: list[TimedWord] = []
        busy = False
        if resync and self.replay is not None and self._end - self.replay >= need:
            new += self._replay_step(size)
            busy = True
        while self._end - self.seek >= need:
            new += self._move(*self._decode(self.seek, size))
            busy = True
        if preview and not busy and self.replay is None and self._end - self.seek >= SR // 2:
            self.preview, _ = self._decode(self.seek, min(size, self._end - self.seek))
        # Das volle Audio wird nur gebraucht, solange nachgeführt werden kann.
        if self.replay is None and self._end > self.resync_s * SR:
            keep = max(self._base, min(self.seek, self._seen) - MARGIN)
            self._audio, self._base = self._audio[keep - self._base:], keep
        return new

    def flush(self) -> list[TimedWord]:
        """Stream-Ende: den Rest in Offline-Schritten fertigstellen."""
        self._observe(final=True)
        new: list[TimedWord] = []
        while self.replay is not None and self._end - self.replay >= HOP:
            new += self._replay_step(min(self._size, self._end - self.replay))
        while self._end - self.seek >= HOP:
            new += self._move(*self._decode(self.seek, min(self._size, self._end - self.seek)))
        self.preview = []
        return new

    @property
    def committed_text(self) -> str:
        return " ".join(w.text for w in self.words)

    def pending_text(self) -> str:
        return " ".join(w.text for w in self.preview)
