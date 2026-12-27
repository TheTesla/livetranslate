"""LiveTranslate: two-pass live subtitle + translation pipeline.

Fast streaming ASR writes word-for-word growing subtitles (with live
translation); a slower, more accurate ASR re-transcribes finalized
segments (sentence end or >=1 s pause) and replaces the partial text.
"""

__version__ = "0.1.0"
