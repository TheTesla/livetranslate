"""Pipeline orchestrator: audio -> VAD -> fast streaming ASR (word-for-word
subtitles + live translation) -> segmenter -> final ASR (sentence re-transcribe)
-> final translation -> subtitles.

Threads:
  - ingestion (caller thread or internal): audio chunks + VAD events + finalize checks
  - streamer: periodic partial re-decode of the open segment (fast model)
  - finalizer: queue worker for finalized segments (slow model + final translations)
  - translator: queue worker for debounced live translations
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from .asr import WhisperBackend, Word, stable_prefix
from .audio import AudioSource, SileroVad
from .config import Config
from .segmenter import Segment, Segmenter
from .subtitles import SubtitleState
from .translate import NllbTranslator, load_glossary_into

log = logging.getLogger(__name__)


@dataclass
class FinalJob:
    segment: Segment
    audio: np.ndarray
    partial_text: str


@dataclass
class LiveJob:
    text: str
    t_s: float


class Pipeline:
    def __init__(self, cfg: Config, subtitles: SubtitleState):
        self.cfg = cfg
        self.subs = subtitles
        self.sr = cfg.audio.sample_rate

        self.vad = SileroVad(
            threshold=cfg.vad.threshold,
            min_silence_ms=cfg.vad.min_silence_ms,
            speech_pad_ms=cfg.vad.speech_pad_ms,
            sample_rate=self.sr,
        )
        self.segmenter = Segmenter(
            pause_finalize_s=cfg.segmenter.pause_finalize_s,
            sentence_finalize=cfg.segmenter.sentence_finalize,
            min_words_sentence=cfg.segmenter.min_words_sentence,
            max_segment_s=cfg.segmenter.max_segment_s,
            tail_pad_s=cfg.segmenter.tail_pad_s,
        )

        self.fast = WhisperBackend(cfg.fast_asr, cfg.languages.source)
        # final model loads lazily on first segment (keeps startup fast)
        self._final: Optional[WhisperBackend] = None
        self._final_lock = threading.Lock()

        self.translator: Optional[NllbTranslator] = None
        if cfg.translation.enabled:
            self.translator = NllbTranslator(
                model_repo=cfg.translation.model_repo,
                compute_type=cfg.translation.compute_type,
                device=cfg.translation.device,
                beam_size=cfg.translation.beam_size,
                max_new_tokens=cfg.translation.max_new_tokens,
            )
            load_glossary_into(self.translator, cfg.translation.glossary_file)

        # shared streaming state
        self._lock = threading.Lock()
        self._chunks: List[np.ndarray] = []          # all audio since stream start
        self._chunk_starts: List[int] = []           # absolute sample index per chunk
        self._total_samples = 0
        self._seg_start_sample = 0                   # open segment start (absolute)
        self._prev_words: List[Word] = []            # previous fast hypothesis (stream clock)
        self._confirmed = 0                          # number of stable words already shown
        self._last_recompute = 0.0
        self._last_live_tr_text = ""
        self._last_live_tr_time = 0.0
        self._last_partial_log = 0.0

        self._final_q: "queue.Queue[Optional[FinalJob]]" = queue.Queue()
        self._live_q: "queue.Queue[Optional[LiveJob]]" = queue.Queue()
        self._stop = threading.Event()
        self._threads: List[threading.Thread] = []

    # ------------------------------------------------------------ audio access
    def _stream_t(self) -> float:
        return self._total_samples / self.sr

    def _audio_from(self, start_sample: int, end_sample: Optional[int] = None) -> np.ndarray:
        """Concatenate buffered audio between absolute sample indices."""
        end_sample = self._total_samples if end_sample is None else min(end_sample, self._total_samples)
        parts = []
        for chunk, cstart in zip(self._chunks, self._chunk_starts):
            cend = cstart + len(chunk)
            if cend <= start_sample or cstart >= end_sample:
                continue
            lo = max(start_sample - cstart, 0)
            hi = min(end_sample - cstart, len(chunk))
            parts.append(chunk[lo:hi])
        return np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)

    def _trim_buffer(self) -> None:
        """Drop chunks fully before the open segment (bounded memory)."""
        keep_from = max(0, self._seg_start_sample - self.sr)  # 1 s headroom
        while self._chunks and self._chunk_starts[0] + len(self._chunks[0]) < keep_from:
            self._chunks.pop(0)
            self._chunk_starts.pop(0)

    # ------------------------------------------------------------ ingestion
    def ingest_chunk(self, block: np.ndarray) -> None:
        """Feed one audio block (float32 mono). Runs VAD + finalize checks."""
        block = np.asarray(block, dtype=np.float32).ravel()
        with self._lock:
            start = self._total_samples
            self._chunks.append(block)
            self._chunk_starts.append(start)
            self._total_samples += len(block)

        self._handle_vad_events(self.vad.process(block))
        self._check_finalize()
        self._trim_buffer()

    def _check_finalize(self) -> None:
        """Run the segmenter's finalize decision (safe from any thread)."""
        with self._lock:
            now_s = self._stream_t()
            reason = self.segmenter.should_finalize(now_s)
        if reason:
            self._finalize(reason)

    def _handle_vad_events(self, events) -> None:
        for ev in events:
            t = ev.sample / self.sr
            with self._lock:
                if ev.kind == "start":
                    self.segmenter.on_speech_start(t)
                    if self._seg_start_sample == 0 and not self.segmenter.word_count:
                        self._seg_start_sample = ev.sample
                else:
                    self.segmenter.on_speech_end(t)

    # ------------------------------------------------------------ finalize
    def _finalize(self, reason: str) -> None:
        with self._lock:
            seg_start = self._seg_start_sample
            partial_words = list(self.segmenter._words)
            partial_text = self.segmenter.committed_text
            now_s = self._stream_t()
            end_s = now_s
            if partial_words:
                end_s = min(now_s, partial_words[-1].end + self.cfg.segmenter.tail_pad_s)
            audio = self._audio_from(seg_start, int(end_s * self.sr))
            # reset streaming state and close the segment (atomically wrt the streamer)
            self._seg_start_sample = self._total_samples
            self._prev_words = []
            self._confirmed = 0
            seg = self.segmenter.finalize(reason, now_s)
        if seg is None:
            return
        seg.end_s = end_s
        self.subs.clear_live()
        if partial_text:
            self._final_q.put(FinalJob(segment=seg, audio=audio, partial_text=partial_text))

    # ------------------------------------------------------------ streamer
    def _streaming_pass(self) -> None:
        with self._lock:
            if self._seg_start_sample >= self._total_samples:
                return
            audio = self._audio_from(self._seg_start_sample)
            seg_start_t = self._seg_start_sample / self.sr
        if audio.size < int(0.2 * self.sr):     # need some audio to decode
            return

        try:
            words = self.fast.transcribe_words(
                audio,
                beam_size=self.cfg.fast_asr.beam_size,
                initial_prompt=", ".join(self.translator.glossary.terms[:20]) if self.translator else None,
            )
        except Exception:
            log.exception("fast ASR pass failed")
            return
        words = [Word(w.text, w.start + seg_start_t, w.end + seg_start_t) for w in words]

        # first decode of a segment: no previous hypothesis -> everything is new;
        # afterwards only commit the agreed prefix (LocalAgreement-style)
        with self._lock:
            if self._prev_words:
                stable_n = stable_prefix(self._prev_words, words, self.cfg.fast_asr.stability_window)
            else:
                stable_n = len(words)
            new_words = words[self._confirmed:stable_n]
            self._prev_words = words

            if new_words:
                self.segmenter.on_words(new_words)
                self._confirmed = stable_n
            committed = [w.text for w in self.segmenter._words]
            text = self.segmenter.committed_text
            seg_start_display = self.segmenter.start_s

        if new_words:
            last_end = max((w.end for w in self.segmenter._words), default=None)
            self.subs.set_live(committed, seg_start_display, end_s=last_end)

        # live translation (debounced, only when text changed)
        now = time.time()
        if (
            self.translator is not None and text and text != self._last_live_tr_text
            and (now - self._last_live_tr_time) >= self.cfg.translation.live_debounce_s
        ):
            self._last_live_tr_text = text
            self._last_live_tr_time = now
            self._live_q.put(LiveJob(text=text, t_s=self._stream_t()))

        if text and (now - self._last_partial_log) >= 1.0:
            self._last_partial_log = now
            self.subs.log_partial(text, {}, self._stream_t())

    def _streamer_loop(self) -> None:
        while not self._stop.is_set():
            time.sleep(0.05)
            with self._lock:
                open_seg = self.segmenter.open
                total = self._total_samples
            if open_seg:
                # finalize decisions must run here too: with fast (non-realtime)
                # sources, ingestion is long over while words are still streaming in
                self._check_finalize()
            with self._lock:
                open_seg = self.segmenter.open
            if not open_seg:
                continue
            now = time.time()
            with self._lock:
                new_audio_s = (total - self._seg_start_sample) / self.sr - self._confirmed_len_s()
            if new_audio_s < self.cfg.fast_asr.min_new_audio_s:
                continue
            if (now - self._last_recompute) < self.cfg.fast_asr.recompute_interval_s:
                continue
            self._last_recompute = now
            self._streaming_pass()

    def _confirmed_len_s(self) -> float:
        """Seconds of audio already covered by confirmed words (approx)."""
        w = self.segmenter._words
        return (w[-1].end - self.segmenter.start_s) if w else 0.0

    # ------------------------------------------------------------ finalizer
    def _final_model(self) -> WhisperBackend:
        with self._final_lock:
            if self._final is None:
                self._final = WhisperBackend(self.cfg.final_asr, self.cfg.languages.source)
            return self._final

    def _finalizer_loop(self) -> None:
        while True:
            job = self._final_q.get()
            if job is None:
                return
            try:
                self._process_final(job)
            except Exception:
                log.exception("final pass failed")

    def _process_final(self, job: FinalJob) -> None:
        seg = job.segment
        final_text = ""
        try:
            words = self._final_model().transcribe_words(
                job.audio,
                beam_size=self.cfg.final_asr.beam_size,
                initial_prompt=", ".join(self.translator.glossary.terms[:20]) if self.translator else None,
            )
            final_text = " ".join(w.text for w in words).strip()
        except Exception:
            log.exception("final ASR failed; falling back to partial")
        if not final_text and self.cfg.final_asr.device != "__never__":
            if self.cfg.final_asr.beam_size and job.partial_text:
                final_text = job.partial_text  # graceful fallback

        translations = {}
        if self.translator is not None and final_text:
            src = self.cfg.languages.source_nllb
            for tgt in self.cfg.languages.target_nllb:
                try:
                    translations[tgt] = self.translator.translate(final_text, src, tgt)
                except Exception:
                    log.exception("translation to %s failed", tgt)

        line = self.subs.add_final(seg.start_s, seg.end_s, final_text or job.partial_text,
                                   seg.reason, translations)
        self.subs.print_final(line)

    # ------------------------------------------------------------ translator
    def _translator_loop(self) -> None:
        if self.translator is None:
            return
        while True:
            job = self._live_q.get()
            if job is None:
                return
            try:
                src = self.cfg.languages.source_nllb
                for tgt in self.cfg.languages.target_nllb:
                    out = self.translator.translate(job.text, src, tgt)
                    self.subs.update_live_translation(tgt, out)
            except Exception:
                log.exception("live translation failed")

    # ------------------------------------------------------------ lifecycle
    def run(self, source: AudioSource, stop_fn=None) -> None:
        self._threads = [
            threading.Thread(target=self._streamer_loop, name="streamer", daemon=True),
            threading.Thread(target=self._finalizer_loop, name="finalizer", daemon=True),
            threading.Thread(target=self._translator_loop, name="translator", daemon=True),
        ]
        for t in self._threads:
            t.start()
        try:
            for block in source.chunks():
                self.ingest_chunk(block)
        except KeyboardInterrupt:
            pass
        finally:
            if stop_fn:
                stop_fn()
            # let the streamer drain its in-flight pass, then flush
            deadline = time.time() + 60
            while time.time() < deadline:
                with self._lock:
                    busy = self.segmenter.open and self._total_samples > self._seg_start_sample
                if not busy:
                    break
                time.sleep(0.1)
            try:
                self._streaming_pass()
            except Exception:
                log.exception("final streaming pass failed")
            self._finalize("eof")
            self._final_q.put(None)
            self._live_q.put(None)
            self._stop.set()
            for t in self._threads:
                t.join(timeout=180)

    def stop(self) -> None:
        self._stop.set()
