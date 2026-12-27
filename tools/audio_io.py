"""Audio laden (soundfile statt PyAV: faster-whisper 1.2.1 passt nicht zur installierten av-Version)."""
import numpy as np
import soundfile as sf

SR = 16000


def load_audio(path: str) -> np.ndarray:
    data, sr = sf.read(path, dtype="float32", always_2d=True)
    data = data.mean(axis=1)
    if sr != SR:
        import soxr
        data = soxr.resample(data, sr, SR)
    return np.ascontiguousarray(data, dtype=np.float32)
