"""Liedtext einlesen: Leerzeile trennt Strophen, [Refrain] benennt und wiederholt sie."""
from __future__ import annotations

import re
from dataclasses import dataclass

HINTS = {
    "de": "der die das und ich du er wir ihr ist nicht ein eine mein dein dich mich mir dir uns zu von mit auf im am "
          "in den dem des es wie so für bist sind hat nur wenn alle durch über auch noch keiner kein",
    "en": "the and i you he we is not a my your me us to of with on in it that this are for be was will all when "
          "every until am at have has so oh let our his her who from down",
    "es": "el la los las y yo tú tu él que es no un una mi me te nos se de con en por para como más está eres soy "
          "del al su sus lo tus mis va a si sí cuando porque quién",
}
WORDS = {k: set(v.split()) for k, v in HINTS.items()}


@dataclass
class Stanza:
    name: str
    lang: str
    lines: list[str]


@dataclass
class Song:
    title: str
    stanzas: list[Stanza]


def guess(lines: list[str], before: str) -> str:
    """Sprache einer Strophe an ihren kleinen Wörtern erkennen; unklar: wie die Strophe davor."""
    text = " ".join(lines).lower()
    words = re.findall(r"[^\W\d_]+", text)
    score = {k: sum(w in v for w in words) for k, v in WORDS.items()}
    score["de"] += 2 * len(re.findall("[äöüß]", text))
    score["es"] += 2 * len(re.findall("[ñ¿¡áíóú]", text))
    best = max(score, key=score.get)
    return best if score[best] > score.get(before, 0) else before


def parse(text: str) -> Song:
    title, blocks, name, lang, lines = "", [], "", "", []

    def close():
        nonlocal name, lang, lines
        if lines or name:
            blocks.append((name, lang, lines))
        name, lang, lines = "", "", []
    for line in (x.strip() for x in text.lstrip("\ufeff").splitlines()):
        if not title and not blocks and (m := re.match(r"(?i)(?:titel|title|título)\s*:\s*(.+)", line)):
            title = m[1]
        elif m := re.fullmatch(r"\[([^\]|]+)(?:\|\s*(\w+)\s*)?\]", line):
            close()
            name, lang = m[1].strip(), (m[2] or "").lower()
        elif line:
            lines.append(line)
        else:
            close()
    close()
    if not any(b[2] for b in blocks):
        raise ValueError("Dieser Song hat keinen Text")
    if not title:
        title = blocks[0][2][0] if blocks[0][2] else blocks[0][0]
        if len(blocks) > 1 and len(blocks[0][2]) == 1 and not blocks[0][0]:
            blocks = blocks[1:]             # einzelne erste Zeile ist nur der Titel
    stanzas, known, i = [], {}, 0
    while i < len(blocks):
        name, lang, lines = blocks[i]
        if not lines and name.lower() in known:
            stanzas.append(known[name.lower()])
        else:
            if not lines and i + 1 < len(blocks) and not blocks[i + 1][0]:
                i += 1                      # Leerzeile zwischen [Name] und seinem Text
                lines = blocks[i][2]
            if not lines:
                raise ValueError(f"Unter [{name}] steht nichts, und es gibt davor keine Strophe mit diesem Namen")
            stanza = Stanza(name, lang or guess(lines, stanzas[-1].lang if stanzas else "de"), lines)
            stanzas.append(stanza)
            if name:
                known.setdefault(name.lower(), stanza)
        i += 1
    return Song(title, stanzas)
