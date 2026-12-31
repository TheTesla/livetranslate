"""Übersetzer. Alle haben dieselbe Schnittstelle:

placeholder                    Form der Glossar-Platzhalter, die das Modell unverändert durchreicht
load()                         Modelle laden (und beim ersten Mal herunterladen)
translate(text, targets)       ein Satz in mehrere Sprachen (ISO-Kürzel), Reihenfolge wie targets
"""
from __future__ import annotations

from typing import Protocol


class Translator(Protocol):
    placeholder: str

    def load(self) -> None: ...

    def translate(self, text: str, targets: list[str]) -> list[str]: ...


def _classes() -> dict:
    from .hymt import HyMt
    from .nllb import NllbTranslator
    from .opus import OpusMt
    return {"opus": OpusMt, "hy-mt3": HyMt, "nllb": NllbTranslator}


def names() -> list[str]:
    return list(_classes())


def targets_for(name: str, source: str) -> list[str]:
    classes = _classes()
    if name not in classes:
        raise ValueError(f"Übersetzer {name!r} unbekannt, möglich: {', '.join(classes)}")
    return sorted(classes[name].targets(source))


def create(name: str, source: str, targets: list[str]) -> Translator:
    possible = targets_for(name, source)
    if bad := [t for t in targets if t not in possible]:
        raise ValueError(f"{name} übersetzt nicht von {source} nach {', '.join(bad)}; "
                         f"möglich: {', '.join(possible) or 'nichts'}")
    return _classes()[name](source, list(targets))
