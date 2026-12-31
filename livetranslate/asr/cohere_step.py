"""cohere_step.py — Cohere Transcribe 2 als Dekodierschritt für SeekStreamer.

Läuft über transcribe.cpp (Vulkan oder CPU, kein CUDA nötig), Modell Apache-2.0.
Geschnitten wird an der leisesten Stelle zwischen MIN_CUT_S und dem Fensterende. Das
hängt nur vom Audio im Fenster ab, live und offline ergeben daher denselben Text.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from livetranslate import download
from livetranslate.asr.seek_stream import FPS, HOP, SR, TimedWord
from livetranslate.paths import model_dir

FILES = {       # Name: (Hugging-Face-Repo, Datei, feste Fassung)
    "cohere": ("handy-computer/cohere-transcribe-2.0-gguf", "cohere-transcribe-2.0-Q8_0.gguf",
               "c5ee570b152bafdede71a08da15a10526d889209"),
    "cohere-nano": ("handy-computer/cohere-transcribe-2.0-nano-gguf", "cohere-transcribe-2.0-nano-Q8_0.gguf",
                    "e964315c3683c5c767418452ccce0819f455ac11"),
}
MODEL_DIR = model_dir()
MIN_CUT_S = 8.0
SILENCE = 1e-4              # Spitzenpegel, unter dem ein Fenster als leer gilt
FRAME = SR // 50            # 20 ms

GAP_S = 0.8                 # so viel Gesprochenes ohne Text: übersprungen (nur bei wechselnden Sprachen)


def quiet_cut(audio: np.ndarray, min_s: float = MIN_CUT_S) -> int:
    """Sample-Index der leisesten Stelle (über 0,3 s gemittelt) ab min_s, im 10-ms-Raster."""
    n = len(audio) // FRAME
    power = np.square(audio[:n * FRAME], dtype=np.float64).reshape(n, FRAME).mean(axis=1)
    smooth = np.convolve(np.sqrt(power), np.ones(15) / 15, "same")
    lo, hi = min(int(min_s * SR / FRAME), n // 2), n - 8     # Rand: Mittelung unvollständig
    return (lo + int(np.argmin(smooth[lo:hi]))) * FRAME // HOP * HOP


def _quiet_library() -> None:
    """transcribe.cpp meldet sonst jeden Rechenschritt im Terminal. Fehler bleiben sichtbar."""
    import transcribe_cpp as tc
    tc.set_log_callback(lambda level, text: print(text.rstrip(), file=sys.stderr) if level == 3 else None)


def load_cohere(device: str = "cuda", path: str | None = None, name: str = "cohere"):
    """device: 'cuda' = beste Grafikkarte (über Vulkan), sonst die eingebaute; 'igpu' = im Prozessor eingebaute
    Grafik, 'cpu' = Prozessor."""
    import transcribe_cpp as tc
    _quiet_library()
    repo, filename, revision = FILES[name]
    file = Path(path) if path else MODEL_DIR / filename
    if not file.exists():
        file = Path(download.file(repo, filename, revision, local_dir=MODEL_DIR))
    if device == "cpu":
        return tc.Model(str(file), backend="cpu")
    wanted = ["igpu"] if device == "igpu" else ["gpu", "igpu"]
    gpus = [d for kind in wanted for d in tc.backends() if d.device_type == kind]
    if not gpus:
        raise RuntimeError("Keine passende Grafikkarte gefunden (Vulkan). Langsamer geht es auf dem Prozessor: auf der "
                           "Bedienseite unter „Mehr“, sonst mit --device cpu oder MODELL@cpu.")
    try:
        return tc.Model(str(file), device=gpus[0])
    except tc.TranscribeError as e:
        if "out of memory" not in str(e):
            raise
        raise RuntimeError("Der Speicher der Grafikkarte reicht nicht. Andere Programme schließen, die sie benutzen "
                           "(auch Ollama: „ollama ps“, „ollama stop MODELL“), oder auf dem Prozessor rechnen.") from None


class CohereStep:
    def __init__(self, model, language: str = "de", context_s: float = 24.0, threads: int = 4):
        self.session = model.session(n_threads=threads)
        self.language = None if language == "auto" else language      # None: Das Modell richtet sich nach dem Ton
        self.size = int(context_s * SR)

    def __call__(self, pre, audio, post) -> tuple[list[TimedWord], float]:
        # Volles Fenster: an einer Pause schneiden. Kürzer = Vorschau oder Stream-Ende.
        cut = quiet_cut(audio) if len(audio) >= self.size else len(audio)
        return self.decode(audio[:cut]), cut / HOP / FPS

    def decode(self, audio) -> list[TimedWord]:
        """Alles dekodieren, ohne zu schneiden."""
        part = np.ascontiguousarray(audio, np.float32)
        if len(part) < SR // 4 or float(np.abs(part).max()) < SILENCE:
            return []
        from transcribe_cpp import OutputTruncated
        try:
            result = self.session.run(part, language=self.language, timestamps="word")
        except OutputTruncated:         # verfängt sich in einer Wiederholung (Gesang, Lärm): in Teilen lesen
            if len(part) < 2 * SR:
                return []
            cut = quiet_cut(part, len(part) / SR / 2)
            return self.decode(part[:cut]) + [TimedWord(w.text, w.start + cut / SR, w.end + cut / SR, w.prob)
                                              for w in self.decode(part[cut:])]
        words = [TimedWord(w.text.strip(), w.t0_ms / 1000, w.t1_ms / 1000, 0.9)
                 for w in result.words if w.text.strip()]
        return words if self.language or not words else self._reread(part, words)

    def _reread(self, audio, words) -> list[TimedWord]:
        """Wechselt in einem Fenster die Sprache, überspringt das Modell manchmal einen ganzen Satz. Dort klafft eine
        Lücke zwischen den Wörtern, obwohl gesprochen wird: Diese Stelle einzeln lesen."""
        n = SR // 50
        level = np.sqrt(np.mean(audio[:len(audio) // n * n].reshape(-1, n) ** 2, axis=1))
        said = np.zeros(len(level), bool)
        for w in words:
            said[int(w.start * 50):int(w.end * 50) + 1] = True
        loud = level > max(SILENCE, 0.15 * float(np.median(level[said]))) if said.any() else said
        out, edges = [], [0.0, *(x for w in words for x in (w.start, w.end)), len(audio) / SR]
        for i in range(0, len(edges), 2):
            a, b = edges[i], edges[i + 1]
            if b - a >= GAP_S and loud[int(a * 50):int(b * 50)].sum() >= GAP_S * 50 and b - a < 0.9 * len(audio) / SR:
                out += [TimedWord(w.text, w.start + a, w.end + a, w.prob)
                        for w in self.decode(audio[int(a * SR):int(b * SR)])]
            out += words[i // 2:i // 2 + 1]
        return out
