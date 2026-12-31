"""Fertigen Text als Textdatei oder Untertitel (SRT) ausgeben."""
from __future__ import annotations

from dataclasses import dataclass, field

MIN_S = 1.0         # kürzere Untertitel sind nicht lesbar


@dataclass
class Line:
    """Ein Satz mit Zeiten in Sekunden seit Beginn."""
    start: float
    end: float
    text: str
    translations: dict[str, str] = field(default_factory=dict)

    def get(self, lang: str | None) -> str:
        return " ".join((self.translations.get(lang, "") if lang else self.text).split())


def to_text(lines: list[Line], lang: str | None = None) -> str:
    return "".join(t + "\n" for line in lines if (t := line.get(lang)))


def _time(s: float) -> str:
    ms = round(s * 1000)
    return f"{ms // 3600000:02}:{ms // 60000 % 60:02}:{ms // 1000 % 60:02},{ms % 1000:03}"


def to_srt(lines: list[Line], lang: str | None = None) -> str:
    shown = [line for line in lines if line.get(lang)]
    out = []
    for i, line in enumerate(shown):
        end = max(line.end, line.start + MIN_S)
        if i + 1 < len(shown):
            end = min(end, max(shown[i + 1].start, line.start + 0.001))
        out.append(f"{i + 1}\n{_time(line.start)} --> {_time(end)}\n{line.get(lang)}\n\n")
    return "".join(out)
