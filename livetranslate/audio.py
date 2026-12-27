"""Audio sources (microphone or realtime file replay) and Silero VAD (ONNX).

The VAD iterator is a compact re-implementation of silero-vad v6's
VADIterator using onnxruntime directly, so no PyTorch is required.
"""

from __future__ import annotations

import os
import queue
import time
from dataclasses import dataclass
from typing import Callable, Iterator, List, Optional, Tuple

import numpy as np

SR = 16000


# ---------------------------------------------------------------- audio sources
class AudioChunk:
    __slots__ = ("data", "start_sample")

    def __init__(self, data: np.ndarray, start_sample: int):
        self.data = data                      # float32 mono [-1..1]
        self.start_sample = start_sample      # absolute sample index in the stream


class AudioSource:
    """Pushes AudioChunk objects into a consumer callback (thread-safe)."""

    def __init__(self, sample_rate: int = SR, block_size: int = 1024):
        self.sample_rate = sample_rate
        self.block_size = block_size
        self._q: "queue.Queue[Optional[np.ndarray]]" = queue.Queue(maxsize=200)

    def put(self, block: np.ndarray) -> None:
        self._q.put(block)

    def close(self) -> None:
        try:
            self._q.put_nowait(None)
        except queue.Full:
            pass

    def chunks(self) -> Iterator[np.ndarray]:
        """Yield blocks until closed. Blocks while waiting."""
        while True:
            item = self._q.get()
            if item is None:
                return
            yield item


def microphone_source(sample_rate: int = SR, block_size: int = 1024) -> Tuple[AudioSource, Callable[[], None]]:
    """Open the default microphone. Returns (source, stop_fn)."""
    import sounddevice as sd

    src = AudioSource(sample_rate, block_size)

    def callback(indata, frames, time_info, status):  # noqa: ANN001
        src.put(indata[:, 0].copy())

    stream = sd.InputStream(
        samplerate=sample_rate, channels=1, dtype="float32",
        blocksize=block_size, callback=callback,
    )
    stream.start()

    def stop() -> None:
        stream.stop()
        stream.close()
        src.close()

    return src, stop


def file_source(
    path: str,
    sample_rate: int = SR,
    block_size: int = 1024,
    realtime: bool = True,
) -> Tuple[AudioSource, Callable[[], None]]:
    """Replay a wav/mp3/flac file as a live stream (resampled to 16 kHz mono)."""
    import soundfile as sf

    data, sr = sf.read(path, dtype="float32", always_2d=True)
    mono = data.mean(axis=1)
    if sr != sample_rate:
        # simple linear resample; sufficient for smoke tests
        n_out = int(len(mono) * sample_rate / sr)
        mono = np.interp(
            np.linspace(0.0, len(mono) - 1, num=n_out),
            np.arange(len(mono)),
            mono,
        ).astype(np.float32)

    src = AudioSource(sample_rate, block_size)

    def feeder() -> None:
        try:
            for i in range(0, len(mono), block_size):
                src.put(mono[i:i + block_size])
                if realtime:
                    time.sleep(block_size / sample_rate)
        finally:
            src.close()

    import threading
    t = threading.Thread(target=feeder, daemon=True)
    t.start()
    return src, t.join


# ---------------------------------------------------------------- Silero VAD (ONNX)
def _silero_onnx_path() -> str:
    import importlib.util
    spec = importlib.util.find_spec("silero_vad")
    if spec:
        p = os.path.join(os.path.dirname(spec.origin), "data", "silero_vad.onnx")
        if os.path.exists(p):
            return p
    # fallback: download once into the package cache dir
    from huggingface_hub import hf_hub_download
    return hf_hub_download(
        repo_id="onnx-community/silero-vad", filename="silero_vad.onnx"
    )


@dataclass
class VadEvent:
    kind: str            # "start" | "end"
    sample: int          # absolute sample index in the stream


class SileroVad:
    """Streaming silero-vad v6 (ONNX) with the classic VADIterator logic."""

    def __init__(
        self,
        threshold: float = 0.5,
        min_silence_ms: int = 150,
        speech_pad_ms: int = 30,
        sample_rate: int = SR,
    ):
        import onnxruntime as ort

        self.threshold = threshold
        self.min_silence_samples = int(sample_rate * min_silence_ms / 1000)
        self.speech_pad_samples = int(sample_rate * speech_pad_ms / 1000)
        self.sample_rate = sample_rate
        self._reset()
        opts = ort.SessionOptions()
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = 1
        self.session = ort.InferenceSession(
            _silero_onnx_path(), sess_options=opts, providers=["CPUExecutionProvider"]
        )

    def _reset(self) -> None:
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros((1, 64), dtype=np.float32)
        self.triggered = False
        self.temp_end = 0
        self.current_sample = 0

    def _prob(self, chunk: np.ndarray) -> float:
        x = np.concatenate([self._context, chunk[None, :]], axis=1)
        out, state = self.session.run(
            None,
            {
                "input": x.astype(np.float32),
                "state": self._state,
                "sr": np.array(self.sample_rate, dtype=np.int64),
            },
        )
        self._state = state
        self._context = x[:, -64:]
        return float(out[0][0])

    def process(self, chunk: np.ndarray) -> List[VadEvent]:
        """Feed 16 kHz float32 mono audio of any length; return VAD events."""
        events: List[VadEvent] = []
        n = 0
        while n + 512 <= len(chunk):
            frame = chunk[n:n + 512]
            self.current_sample += 512
            prob = self._prob(frame)

            if prob >= self.threshold and self.temp_end:
                self.temp_end = 0

            if prob >= self.threshold and not self.triggered:
                self.triggered = True
                start = max(0, self.current_sample - self.speech_pad_samples - 512)
                events.append(VadEvent("start", start))

            if prob < (self.threshold - 0.15) and self.triggered:
                if not self.temp_end:
                    self.temp_end = self.current_sample
                if self.current_sample - self.temp_end >= self.min_silence_samples:
                    end = self.temp_end + self.speech_pad_samples - 512
                    self.temp_end = 0
                    self.triggered = False
                    events.append(VadEvent("end", end))
            n += 512
        return events
