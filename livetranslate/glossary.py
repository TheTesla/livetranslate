"""Glossar: falsch gehörte Begriffe berichtigen und feste Übersetzungen erzwingen.

Hörvarianten werden im fertigen Text durch den Begriff ersetzt, bevor er angezeigt wird. Beim Übersetzen
geht der Begriff als Platzhalter ins Modell und wird danach eingesetzt.
"""
from __future__ import annotations

import csv
import io
import json
import os
import re
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

OLD_CODES = {"deu_Latn": "de", "eng_Latn": "en", "spa_Latn": "es", "fra_Latn": "fr", "ita_Latn": "it"}
EDGES = re.compile(r"^(\W*)(.*?)(\W*)$", re.DOTALL)

PAUSE_S = 2.0               # wie speech.PAUSE_S: Danach ist der Satz zu Ende


@dataclass(frozen=True)
class Entry:
    term: str
    heard: tuple[str, ...] = ()
    translations: dict[str, str] = field(default_factory=dict)


def _bare(word: str) -> str:
    return EDGES.match(word)[2].casefold()


class Glossary:
    def __init__(self, entries: list[Entry] = ()):
        self.entries = list(entries)
        seen = set()
        for e in self.entries:
            if not e.term.strip():
                raise ValueError("Glossar: ein Begriff ist leer")
            if e.term.casefold() in seen:
                raise ValueError(f"Glossar: {e.term!r} ist doppelt")
            seen.add(e.term.casefold())
        self._heard = sorted(((tuple(_bare(w) for w in h.split()), e) for e in self.entries
                              for h in e.heard if h.strip()), key=lambda x: -len(x[0]))
        self._by_term = {e.term.casefold(): e for e in self.entries}
        terms = "|".join(re.escape(e.term) for e in sorted(self.entries, key=lambda e: -len(e.term)))
        self._terms = re.compile(rf"(?<!\w)(?:{terms})(?!\w)", re.IGNORECASE) if terms else None

    # ------------------------------------------------------------ Hörvarianten
    def correct(self, words: list) -> list:
        """Hörvarianten durch den Begriff ersetzen, nur als ganze Wörter."""
        if not self._heard:
            return words
        bare, out, i = [_bare(w.text) for w in words], [], 0
        while i < len(words):
            for variant, entry in self._heard:
                if tuple(bare[i:i + len(variant)]) == variant:
                    first, last = words[i], words[i + len(variant) - 1]
                    text = EDGES.match(first.text)[1] + entry.term + EDGES.match(last.text)[3]
                    out.append(replace(first, text=text, end=last.end))
                    i += len(variant)
                    break
            else:
                out.append(words[i])
                i += 1
        return out

    def corrector(self) -> "Corrector":
        return Corrector(self)

    def _open(self, words: list) -> int:
        """Wie viele Wörter am Ende der Anfang einer längeren Hörvariante sein könnten."""
        bare = [_bare(w.text) for w in words]
        return max((n for variant, _ in self._heard for n in range(1, min(len(variant), len(bare) + 1))
                    if tuple(bare[-n:]) == variant[:n]), default=0)

    # ------------------------------------------------------------ Übersetzung
    def protect(self, text: str, placeholder: str) -> tuple[str, dict[str, Entry]]:
        if self._terms is None:
            return text, {}
        start = 0
        while placeholder.format(start) in text:
            start += 1
        used: dict[str, Entry] = {}

        def hide(m: re.Match) -> str:
            key = placeholder.format(start + len(used))
            used[key] = self._by_term[m[0].casefold()]
            return key
        return self._terms.sub(hide, text), used

    @staticmethod
    def restore(text: str, used: dict[str, Entry], lang: str) -> str | None:
        """Begriffe einsetzen; None, wenn das Modell einen Platzhalter verloren oder verdoppelt hat."""
        if not used:
            return text
        found = re.compile("(?:" + "|".join(re.escape(k) for k in sorted(used, key=len, reverse=True)) + r")(?!\d)")
        if sorted(found.findall(text)) != sorted(used):
            return None
        return found.sub(lambda m: used[m[0]].translations.get(lang) or used[m[0]].term, text)

    # ------------------------------------------------------------ Dateien
    @classmethod
    def from_dicts(cls, rows: list[dict]) -> "Glossary":
        return cls([Entry(str(r["term"]).strip(), tuple(h.strip() for h in r.get("heard", ()) if h.strip()),
                          {k: v.strip() for k, v in r.get("translations", {}).items() if v.strip()}) for r in rows])

    def to_dicts(self) -> list[dict]:
        return [{**asdict(e), "heard": list(e.heard)} for e in self.entries]

    @classmethod
    def load(cls, path) -> "Glossary":
        path = Path(path)
        if not path.exists():
            return cls()
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("glossary", data), dict):     # altes Format
                return cls([Entry(term, (), {OLD_CODES.get(k, k): v for k, v in tr.items()})
                            for term, tr in data.get("glossary", data).items() if isinstance(tr, dict)])
            return cls.from_dicts(data["glossary"] if isinstance(data, dict) else data)
        except (ValueError, KeyError, TypeError, AttributeError) as e:
            raise ValueError(f"Glossar {path} ist nicht lesbar: {e}") from None

    def save(self, path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".neu")
        tmp.write_text(json.dumps({"glossary": self.to_dicts()}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, path)

    @classmethod
    def from_csv(cls, text: str | bytes) -> "Glossary":
        if isinstance(text, bytes):
            try:
                text = text.decode("utf-8")
            except UnicodeDecodeError:
                text = text.decode("cp1252", "replace")         # Excel unter Windows
        text = text.lstrip("\ufeff")
        head = text.split("\n", 1)[0]
        rows = list(csv.reader(io.StringIO(text), delimiter=";" if head.count(";") > head.count(",") else ","))
        if not rows or len(rows[0]) < 2:
            raise ValueError("CSV: erste Zeile muss Begriff,Hörvarianten,en,… lauten")
        langs = [x.strip().lower() for x in rows[0][2:]]
        return cls.from_dicts([{"term": r[0], "heard": (r[1] if len(r) > 1 else "").split("|"),
                                "translations": dict(zip(langs, r[2:]))} for r in rows[1:] if r and r[0].strip()])

    def to_csv(self) -> str:
        langs = sorted({k for e in self.entries for k in e.translations})
        out = io.StringIO()
        w = csv.writer(out, lineterminator="\n")
        w.writerow(["Begriff", "Hörvarianten", *langs])
        w.writerows([e.term, " | ".join(e.heard), *(e.translations.get(k, "") for k in langs)] for e in self.entries)
        return out.getvalue()


class Corrector:
    """Glossary.correct() für einen Strom: Wörter, die eine längere Variante beginnen könnten, warten kurz."""

    def __init__(self, glossary: Glossary):
        self.glossary, self._held = glossary, []

    def add(self, words: list, final: bool = False, now: float = 0.0) -> list:
        """now: Audiozeit, wenn gerade niemand spricht. Nach einer Pause kommt keine längere Variante mehr."""
        words = self._held + list(words)
        final = final or bool(words) and now - words[-1].end >= PAUSE_S
        keep = 0 if final else self.glossary._open(words)
        self._held = words[len(words) - keep:]
        return self.glossary.correct(words[:len(words) - keep])


class GlossaryTranslator:
    """Übersetzer mit Glossar. Geht ein Platzhalter verloren, wird der Satz ohne Glossar übersetzt."""

    def __init__(self, inner, glossary: Glossary, warn):
        self.inner, self.glossary, self.warn = inner, glossary, warn
        self.placeholder = inner.placeholder

    def load(self) -> None:
        self.inner.load()

    def translate(self, text: str, source: str, targets: list[str]) -> list[str]:
        hidden, used = self.glossary.protect(text, self.placeholder)
        raw = self.inner.translate(hidden, source, targets)
        out = [self.glossary.restore(t, used, lang) for t, lang in zip(raw, targets)]
        if lost := [lang for t, lang in zip(out, targets) if t is None]:
            terms = ", ".join(dict.fromkeys(e.term for e in used.values()))
            self.warn(f"Glossar für {terms} in einem Satz nicht anwendbar ({', '.join(lost)})")
            plain = dict(zip(lost, self.inner.translate(text, source, lost)))
            out = [plain[lang] if t is None else t for t, lang in zip(out, targets)]
        return out
