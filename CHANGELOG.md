# Änderungen

## 0.2.0 (noch nicht veröffentlicht)

Aus den Versuchsskripten ist ein installierbares Programm geworden.

- Ein Befehl `livetranslate` mit `live`, `file`, `web`, `gui` und `devices`; ersetzt `livetranslate.py` und `fuse_file.py`
- Bedienseite im Browser und eigenes Fenster
- Übersetzung mit Opus-MT (kommerziell nutzbar, schneller und ohne erfundene Sätze) statt NLLB; wählbar: Hy-MT3, NLLB
- Glossar mit Hörvarianten und festen Übersetzungen
- Zuhörerseite und Songs als Plugins, eigene Plugins über Entry Points
- Bedienseite sichert jede Mitschrift fortlaufend in einer Datei
- Untertitel (SRT) und Text je Sprache speichern
- AppImage und pip-Paket
- Beenden klappt auch, während ein Modell herunterlädt
- Eine Wiederholungsschleife des Erkennungsmodells beendet die Aufnahme nicht mehr
- Lizenz: AGPL-3.0-or-later
- Entfernt: das alte Zwei-Pass-Programm mit `config.yaml` und die Demos 01 bis 06

## 0.1.0

Versuchsskripte, siehe [docs/PROJECT_HISTORY.md](docs/PROJECT_HISTORY.md).
