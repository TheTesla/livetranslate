"""Bedienseite im eigenen Fenster (pywebview). Fehlt dafür etwas im System, öffnet sich der Browser."""
from __future__ import annotations

import webbrowser
from importlib.util import find_spec

from livetranslate.extras import MissingExtra


def run(port: int = 8765, glossary: str | None = None, plugins: dict | None = None) -> int:
    try:
        import webview
    except ImportError:
        raise MissingExtra("Das Fenster", "gui") from None
    try:
        from livetranslate.web.server import Running
    except ImportError:
        raise MissingExtra("Die Weboberfläche", "web") from None
    running = Running(port, glossary, plugins)
    try:
        webview.settings["ALLOW_DOWNLOADS"] = True
        webview.create_window("LiveTranslate", running.url, width=1180, height=800, min_size=(420, 480))
        try:
            qt = "qt" if find_spec("PyQt6") else None           # sonst schimpft pywebview erst über fehlendes GTK
            webview.start(gui=qt, private_mode=False)           # private: Einstellungen wären jedes Mal weg
        except webview.WebViewException as e:
            print(f"Kein Fenster möglich ({e}).\nDie Oberfläche läuft im Browser: {running.url}   (Strg+C beendet)",
                  flush=True)
            webbrowser.open(running.url)
            while running.thread.is_alive():
                running.thread.join(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        running.close()
    return 0
