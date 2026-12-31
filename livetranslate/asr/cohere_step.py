"""cohere_step.py — Cohere Transcribe 2 als Dekodierschritt für SeekStreamer.

Läuft über transcribe.cpp (Vulkan oder CPU, kein CUDA nötig), Modell Apache-2.0.
Geschnitten wird an der leisesten Stelle zwischen MIN_CUT_S und dem Fensterende. Das
hängt nur vom Audio im Fenster ab, live und offline ergeben daher denselben Text.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from livetranslate.asr.seek_stream import FPS, HOP, SR, TimedWord
from livetranslate.paths import model_dir

FILES = {       # Name: (Hugging-Face-Repo, Datei)
    "cohere": ("handy-computer/cohere-transcribe-2.0-gguf", "cohere-transcribe-2.0-Q8_0.gguf"),
    "cohere-nano": ("handy-computer/cohere-transcribe-2.0-nano-gguf",
                    "cohere-transcribe-2.0-nano-Q8_0.gguf"),
}
MODEL_DIR = model_dir()
MIN_CUT_S = 8.0
SILENCE = 1e-4              # Spitzenpegel, unter dem ein Fenster als leer gilt
FRAME = SR // 50            # 20 ms


def quiet_cut(audio: np.ndarray, min_s: float = MIN_CUT_S) -> int:
    """Sample-Index der leisesten Stelle (über 0,3 s gemittelt) ab min_s, im 10-ms-Raster."""
    n = len(audio) // FRAME
    power = np.square(audio[:n * FRAME], dtype=np.float64).reshape(n, FRAME).mean(axis=1)
    smooth = np.convolve(np.sqrt(power), np.ones(15) / 15, "same")
    lo, hi = min(int(min_s * SR / FRAME), n // 2), n - 8     # Rand: Mittelung unvollständig
    return (lo + int(np.argmin(smooth[lo:hi]))) * FRAME // HOP * HOP


def load_cohere(device: str = "cuda", path: str | None = None, name: str = "cohere"):
    """device: 'cuda' = beste Grafikkarte (über Vulkan), 'igpu' = im Prozessor eingebaute
    Grafik, 'cpu' = Prozessor."""
    import transcribe_cpp as tc
    repo, filename = FILES[name]
    file = Path(path) if path else MODEL_DIR / filename
    if not file.exists():
        from huggingface_hub import hf_hub_download
        print(f"Lade {filename} nach {MODEL_DIR} …")
        file = Path(hf_hub_download(repo, filename, local_dir=MODEL_DIR))
    if device == "cpu":
        return tc.Model(str(file), backend="cpu")
    gpus = [d for d in tc.backends() if d.device_type == ("igpu" if device == "igpu" else "gpu")]
    if not gpus:
        raise RuntimeError("Keine Grafikkarte für transcribe.cpp gefunden; '@cpu' verwenden.")
    return tc.Model(str(file), device=gpus[0])


class CohereStep:
    def __init__(self, model, language: str = "de", context_s: float = 24.0, threads: int = 4):
        self.session = model.session(n_threads=threads)
        self.language, self.size = language, int(context_s * SR)

    def __call__(self, pre, audio, post) -> tuple[list[TimedWord], float]:
        # Volles Fenster: an einer Pause schneiden. Kürzer = Vorschau oder Stream-Ende.
        cut = quiet_cut(audio) if len(audio) >= self.size else len(audio)
        return self.decode(audio[:cut]), cut / HOP / FPS

    def decode(self, audio) -> list[TimedWord]:
        """Alles dekodieren, ohne zu schneiden."""
        part = np.ascontiguousarray(audio, np.float32)
        if len(part) < SR // 4 or float(np.abs(part).max()) < SILENCE:
            return []
        result = self.session.run(part, language=self.language, timestamps="word")
        return [TimedWord(w.text.strip(), w.t0_ms / 1000, w.t1_ms / 1000, 0.9)
                for w in result.words if w.text.strip()]
