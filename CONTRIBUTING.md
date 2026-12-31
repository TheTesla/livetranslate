# Mitmachen

Fehlerberichte, Ideen und Änderungen sind willkommen, auf Deutsch oder Englisch.

```bash
git clone https://github.com/TheTesla/livetranslate && cd livetranslate
python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"
.venv/bin/python -m pytest -q -n auto -m "not real_models"     # Sekunden, ohne Modelle und Grafikkarte
.venv/bin/ruff check .
```

- **Aufbau und Regeln** stehen in [AGENTS.md](AGENTS.md). Sie gelten für Menschen genauso wie für KI-Werkzeuge.
- **Änderungen an der Erkennung** brauchen eine Messung mit `tools/bench_live.py`; Unit-Tests zeigen keine Textqualität. Das Ziel
  und die bisherigen Werte stehen in [docs/STREAMING.md](docs/STREAMING.md).
- **Neue Funktionen**, die nicht jeder braucht, passen oft besser in ein Plugin: [docs/PLUGINS.md](docs/PLUGINS.md).
- Kommentare, Ausgaben und Doku sind deutsch. Jede Änderung im Verhalten bekommt einen Test.
- Keine Aufnahmen, Transkripte oder Liedtexte einchecken, an denen andere Rechte haben.

Beiträge stehen unter derselben Lizenz wie das Projekt (AGPL-3.0-or-later).

## Neue Fassung veröffentlichen

1. Version in `livetranslate/__init__.py` und `CHANGELOG.md` eintragen, committen.
2. `git tag v0.2.0 && git push origin v0.2.0`

GitHub testet, baut AppImage und Python-Paket, prüft beide und legt das Release an. Zum Ausprobieren ohne Veröffentlichung:
Actions → Release → „Run workflow“. Zu PyPI wird erst hochgeladen, wenn dort ein „Trusted Publisher“ eingetragen ist (Workflow
`release.yml`, Umgebung `pypi`) und im Repository die Variable `PYPI_ENABLED` auf `true` steht.
