"""CLI entry points: `livetranslate` (microphone) and `livetranslate-file`."""

from __future__ import annotations

import argparse
import logging
import sys

from .config import load_config
from .pipeline import Pipeline
from .subtitles import SubtitleState


def _build(cfg_path: str | None, overrides: dict) -> tuple[Pipeline, SubtitleState]:
    cfg = load_config(cfg_path)
    for key, value in overrides.items():
        if value is None:
            continue
        section, _, field_name = key.partition(".")
        setattr(getattr(cfg, section), field_name, value)
    subs = SubtitleState(
        targets=cfg.languages.target_nllb,
        out_dir=cfg.output.dir,
        srt_source=cfg.output.srt_source,
        srt_targets=cfg.output.srt_targets,
        live_srt=cfg.output.live_srt,
        jsonl_log=cfg.output.jsonl_log,
        source_label=cfg.languages.source,
    )
    pipe = Pipeline(cfg, subs)
    return pipe, subs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="livetranslate",
        description="Live subtitles: fast streaming ASR (word-for-word) + slow final ASR (per sentence) + NLLB translation",
    )
    parser.add_argument("-c", "--config", default="config.yaml")
    parser.add_argument("--source", default=None, help="source language (de, en, ...)")
    parser.add_argument("--fast-model", default=None, help="fast streaming model (default: small)")
    parser.add_argument("--final-model", default=None, help="final model (default: medium; GPU: large-v3-turbo)")
    parser.add_argument("--targets", default=None, help="comma-separated NLLB targets (eng_Latn,fra_Latn)")
    parser.add_argument("--pause", type=float, default=None, help="pause in seconds that finalizes a segment (default 1.0)")
    parser.add_argument("--out", default=None, help="output directory (default out/)")
    parser.add_argument("--no-translation", action="store_true")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )
    if args.verbose:
        logging.getLogger("faster_whisper").setLevel(logging.WARNING)

    targets = [t.strip() for t in args.targets.split(",")] if args.targets else None
    overrides = {
        "languages.source": args.source,
        "languages.targets": targets,
        "fast_asr.model": args.fast_model,
        "final_asr.model": args.final_model,
        "segmenter.pause_finalize_s": args.pause,
        "output.dir": args.out,
        "translation.enabled": False if args.no_translation else None,
    }

    pipe, _subs = _build(args.config, overrides)

    from .audio import microphone_source
    src, stop_fn = microphone_source(
        sample_rate=pipe.cfg.audio.sample_rate, block_size=pipe.cfg.audio.block_size
    )
    print("Listening... (Ctrl+C to stop) — subtitles are written to", pipe.cfg.output.dir)
    pipe.run(src, stop_fn)
    return 0


def main_file(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="livetranslate-file",
        description="Replay an audio file as a live stream through the same pipeline (smoke tests)",
    )
    parser.add_argument("file")
    parser.add_argument("-c", "--config", default="config.yaml")
    parser.add_argument("--source", default=None)
    parser.add_argument("--fast-model", default=None)
    parser.add_argument("--final-model", default=None)
    parser.add_argument("--targets", default=None)
    parser.add_argument("--pause", type=float, default=None)
    parser.add_argument("--out", default=None)
    parser.add_argument("--speed", type=float, default=1.0,
                        help="replay speed factor; 0 = as fast as possible (no realtime wait)")
    parser.add_argument("--no-translation", action="store_true")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )
    if args.verbose:
        logging.getLogger("faster_whisper").setLevel(logging.WARNING)

    targets = [t.strip() for t in args.targets.split(",")] if args.targets else None
    overrides = {
        "languages.source": args.source,
        "languages.targets": targets,
        "fast_asr.model": args.fast_model,
        "final_asr.model": args.final_model,
        "segmenter.pause_finalize_s": args.pause,
        "output.dir": args.out,
        "translation.enabled": False if args.no_translation else None,
    }
    pipe, _subs = _build(args.config, overrides)

    from .audio import file_source
    src, join_fn = file_source(
        args.file,
        sample_rate=pipe.cfg.audio.sample_rate,
        block_size=pipe.cfg.audio.block_size,
        realtime=args.speed > 0,
    )
    pipe.run(src, join_fn)
    print("\nDone. Subtitles in", pipe.cfg.output.dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
