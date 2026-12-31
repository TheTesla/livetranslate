# Eigene Plugins

Ein Plugin ist eine Klasse mit `start` und `stop`. Es wird erst geladen, wenn man es auf der Bedienseite einschaltet.

```python
class Plugin:
    def __init__(self, controller):
        self.controller = controller

    def start(self, options: dict) -> dict:
        self.leave = self.controller.subscribe(self.event)
        return {"links": []}            # [{"title": ..., "url": ...}] und "qr" (Data-URL) erscheinen auf der Bedienseite

    def stop(self):
        self.leave()

    def event(self, e):
        if e.kind == "translation":
            print(e.data["lang"], e.data["text"])
```

Angemeldet wird es im eigenen Paket:

```toml
[project.entry-points."livetranslate.plugins"]
meinplugin = "mein_paket:Plugin"
```

Was der `controller` bietet:

| | |
|---|---|
| `subscribe(callback)` | Ereignisse aller Aufnahmen, Liste in `livetranslate/session.py`. Gibt eine Funktion zum Abmelden zurück |
| `tap(callback)` | Ton sofort und in kleinen Stücken (float32, 16 kHz, mono), auch wenn die Erkennung im Rückstand ist. Der Callback muss sofort zurückkehren |
| `listen(True, mic)` | Ton auch ohne laufende Aufnahme liefern |
| `hold = True` | die Erkennung hört Stille, die Zeit läuft weiter |
| `snapshot()` | bisheriger Text samt Übersetzungen |

Hat das Plugin ein Attribut `app` (eine ASGI-Anwendung), erscheint sie unter `/plugins/NAME/` auf dem Bedienserver, also nur auf
diesem Rechner. Wer das Netz braucht, startet einen eigenen Server; Vorbild ist `livetranslate/plugins/audience`.
Fehler in `start` zeigt die Bedienseite an, Fehler in `subscribe`-Callbacks stehen im Terminal, der erste Fehler eines
`tap`-Callbacks erscheint als Warnung auf der Seite. Beides hält die Aufnahme nicht an.
