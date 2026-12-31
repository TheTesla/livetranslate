"""Datei so schnell wie möglich transkribieren, mit denselben Schritten wie live."""
from __future__ import annotations

import gc

from livetranslate.asr.fuse import FWord, ModelSpec, fuse_all
from livetranslate.asr.seek_stream import SeekStreamer, decode_options
from livetranslate.audio import load_audio


def transcribe(path: str, specs: list[ModelSpec], language: str = "de", threads: int = 8) -> list[FWord]:
    """Mehrere Modelle werden fusioniert. Es ist immer nur EIN Modell geladen."""
    audio, texts = load_audio(path), []
    for spec in specs:
        model = spec.load(threads)
        if spec.is_cohere:
            streamer = SeekStreamer(spec.step(language, 24, threads, model), 24.0)
            streamer.add_chunk(audio, preview=False)
            streamer.flush()
            texts.append([FWord(w.text, w.start, w.end, w.prob) for w in streamer.words])
            del streamer
        else:
            segs, _ = model.transcribe(audio, **decode_options(language, spec.beam, 30))
            texts.append([FWord(w.word.strip(), w.start, w.end, w.probability)
                          for s in segs for w in s.words or [] if w.word.strip()])
            del segs
        del model
        gc.collect()
    return fuse_all(texts, [s.weight for s in specs])
