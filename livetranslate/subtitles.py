"""Subtitle state + writers: live word-for-word line, final sentence lines, SRT."""

from __future__ import annotations

import json
import os
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional


def _ts(seconds: float) -> str:
    ms = int(round(max(0.0, seconds) * 1000))
    h, rem = divmod(ms, 3600000)
    m, rem = divmod(rem, 60000)
    s, ms = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


@dataclass
class FinalLine:
    index: int
    start_s: float
    end_s: float
    text: str
    reason: str
    translations: Dict[str, str] = field(default_factory=dict)


class SubtitleState:
    """Thread-safe subtitle state with console display + SRT/JSONL writers.

    Files written into out_dir:
      livetranslate.srt          final source-language lines (satzweise)
      livetranslate.<tgt>.srt    final translation per target
      livetranslate.live.srt     ORIGINAL text, live: all finals + the growing
                                 word-for-word partial line of the open segment
    """

    def __init__(self, targets: List[str], out_dir: str = "out",
                 srt_source: bool = True, srt_targets: bool = True,
                 jsonl_log: bool = True, source_label: str = "src",
                 live_srt: bool = True):
        self.targets = list(targets)
        self.out_dir = out_dir
        self.srt_source = srt_source
        self.srt_targets = srt_targets
        self.jsonl_log = jsonl_log
        self.source_label = source_label
        self.live_srt = live_srt

        self._lock = threading.Lock()
        self._finals: List[FinalLine] = []
        self._next_index = 1
        # live partial state
        self._live_words: List[str] = []
        self._live_translations: Dict[str, str] = {t: "" for t in self.targets}
        self._live_start: Optional[float] = None
        self._live_end: Optional[float] = None

        os.makedirs(out_dir, exist_ok=True)
        self._jsonl_path = os.path.join(out_dir, "transcript.jsonl")
        self._srt_source_path = os.path.join(out_dir, "livetranslate.srt")
        self._srt_live_path = os.path.join(out_dir, "livetranslate.live.srt")
        self._srt_target_paths = {
            t: os.path.join(out_dir, f"livetranslate.{t}.srt") for t in self.targets
        }
        self.on_update: Optional[Callable[[str], None]] = None  # UI hook

    # ------------------------------------------------------------------ live
    def set_live(self, words: List[str], start_s: Optional[float],
                 translations: Optional[Dict[str, str]] = None,
                 end_s: Optional[float] = None) -> None:
        with self._lock:
            self._live_words = list(words)
            self._live_start = start_s
            self._live_end = end_s
            if translations is not None:
                self._live_translations.update(translations)
        self._render_live()
        if self.live_srt:
            self._write_live_srt()

    def update_live_translation(self, target: str, text: str) -> None:
        with self._lock:
            self._live_translations[target] = text
        self._render_live()

    def clear_live(self) -> None:
        with self._lock:
            self._live_words = []
            self._live_start = None
            self._live_end = None
            self._live_translations = {t: "" for t in self.targets}
        self._render_live()
        if self.live_srt:
            self._write_live_srt()

    # ------------------------------------------------------------------ final
    def add_final(self, start_s: float, end_s: float, text: str, reason: str,
                  translations: Dict[str, str]) -> FinalLine:
        with self._lock:
            line = FinalLine(
                index=self._next_index, start_s=start_s, end_s=end_s,
                text=text, reason=reason, translations=dict(translations),
            )
            self._next_index += 1
            self._finals.append(line)
        self._write_srt_all()
        if self.jsonl_log:
            self._append_jsonl({
                "type": "final", "index": line.index, "start": round(start_s, 3),
                "end": round(end_s, 3), "reason": reason, "text": text,
                "translations": translations, "wall_time": time.time(),
            })
        return line

    def log_partial(self, text: str, translation: Dict[str, str], t_s: float) -> None:
        if self.jsonl_log:
            self._append_jsonl({
                "type": "partial", "t": round(t_s, 3), "text": text,
                "translations": translation, "wall_time": time.time(),
            })

    @property
    def finals(self) -> List[FinalLine]:
        with self._lock:
            return list(self._finals)

    # ------------------------------------------------------------------ render
    def _render_live(self) -> None:
        with self._lock:
            src = " ".join(self._live_words)
            trs = {t: txt for t, txt in self._live_translations.items() if txt}
        line = f"\r[LIVE] {src}"[:160]
        for t, txt in trs.items():
            line += f"\n[LIVE·{t}] {txt}"[:160]
        if self.on_update:
            self.on_update(line)
        else:
            print(line, end="", flush=True)

    def print_final(self, line: FinalLine) -> None:
        out = f"\n[#{line.index:03d} {line.reason}] {_ts(line.start_s)}→{_ts(line.end_s)}  {line.text}"
        for t, txt in line.translations.items():
            out += f"\n         {t}: {txt}"
        print(out, flush=True)

    # ------------------------------------------------------------------ files
    def _srt_entry(self, idx: int, line: FinalLine, text: str) -> str:
        return f"{idx}\n{_ts(line.start_s)} --> {_ts(line.end_s)}\n{text}\n"

    def _write_live_srt(self) -> None:
        """Live ORIGINAL-language file: finals + growing partial line."""
        with self._lock:
            finals = list(self._finals)
            live_words = list(self._live_words)
            live_start = self._live_start
            live_end = self._live_end
        entries = [
            self._srt_entry(i + 1, ln, ln.text) for i, ln in enumerate(finals)
        ]
        if live_words:
            start = live_start if live_start is not None else (finals[-1].end_s if finals else 0.0)
            end = live_end if live_end is not None else start + 5.0
            if end <= start:
                end = start + 5.0
            entries.append(
                f"{len(finals) + 1}\n{_ts(start)} --> {_ts(end)}\n{' '.join(live_words)}\n"
            )
        self._atomic_write(self._srt_live_path, "".join(entries))

    def _write_srt_all(self) -> None:
        with self._lock:
            finals = list(self._finals)
        if self.srt_source:
            body = "".join(
                self._srt_entry(i + 1, ln, ln.text) for i, ln in enumerate(finals)
            )
            self._atomic_write(self._srt_source_path, body)
        if self.srt_targets:
            for t in self.targets:
                body = "".join(
                    self._srt_entry(i + 1, ln, ln.translations.get(t, ""))
                    for i, ln in enumerate(finals)
                )
                self._atomic_write(self._srt_target_paths[t], body)
        if self.live_srt:
            self._write_live_srt()

    def _atomic_write(self, path: str, content: str) -> None:
        # unique tmp name: finalizer + streamer threads may write concurrently
        tmp = f"{path}.{threading.get_ident()}.tmp"
        try:
            with open(tmp, "w", encoding="utf-8") as f:
                f.write(content)
            os.replace(tmp, path)
        except FileNotFoundError:
            # another thread's replace already removed our tmp — harmless
            if os.path.exists(path):
                return
            raise

    def _append_jsonl(self, obj: dict) -> None:
        with open(self._jsonl_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")
