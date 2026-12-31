"""Übersetzer. Alle haben dieselbe Schnittstelle:

placeholder                    Form der Glossar-Platzhalter, die das Modell unverändert durchreicht
load()                         Modelle laden (und beim ersten Mal herunterladen)
translate(text, source, targets)
                               ein Satz in mehrere Sprachen (ISO-Kürzel), Reihenfolge wie targets
"""
from __future__ import annotations

from typing import Protocol


SPOKEN = ("de", "en", "es", "fr")       # gesprochene Sprachen, zwischen denen „automatisch“ unterscheidet
AUTO = "auto"


class Translator(Protocol):
    placeholder: str

    def load(self) -> None: ...

    def translate(self, text: str, source: str, targets: list[str]) -> list[str]: ...


def _classes() -> dict:
    from .hymt import HyMt
    from .nllb import NllbTranslator
    from .opus import OpusMt
    return {"opus": OpusMt, "hy-mt3": HyMt, "nllb": NllbTranslator}


def names() -> list[str]:
    return list(_classes())


def sources(language: str) -> list[str]:
    return list(SPOKEN) if language == AUTO else [language]


def targets_for(name: str, language: str) -> list[str]:
    classes = _classes()
    if name not in classes:
        raise ValueError(f"Übersetzer {name!r} unbekannt, möglich: {', '.join(classes)}")
    return sorted({t for s in sources(language) for t in classes[name].targets(s)})


def create(name: str, sources: list[str], targets: list[str]) -> Translator:
    for source in sources:
        possible = targets_for(name, source)
        if bad := [t for t in targets if t not in possible and (t != source or len(sources) == 1)]:
            raise ValueError(f"{name} übersetzt nicht von {source} nach {', '.join(bad)}; "
                             f"möglich: {', '.join(possible) or 'nichts'}")
    return _classes()[name](list(sources), list(targets))


def into(translator, text: str, source: str, targets: list[str]) -> dict[str, str]:
    """{Sprache: Text}. Ist der Satz schon in einer Zielsprache gesprochen, bleibt er dort, wie er ist."""
    other = [t for t in targets if t != source]
    done = dict(zip(other, translator.translate(text, source, other))) if other else {}
    return {t: text if t == source else done[t] for t in targets}
