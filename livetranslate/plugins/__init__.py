"""Plugins: erst geladen, wenn sie eingeschaltet werden. Eigene schreiben: docs/PLUGINS.md."""
from __future__ import annotations

import importlib
import threading
from dataclasses import dataclass
from importlib.metadata import entry_points


@dataclass(frozen=True)
class Info:
    title: str
    hint: str
    target: str         # "modul:Klasse"


BUILTIN = {
    "audience": Info("Zuhörerseite", "Mitlesen und Mithören am Handy, im selben WLAN",
                     "livetranslate.plugins.audience:Plugin"),
    "songs": Info("Songs", "Liedtexte zeigen, die dem Gesang folgen", "livetranslate.plugins.songs:Plugin"),
}


def discover() -> dict[str, Info]:
    """Eigene und installierte Plugins. Nichts davon wird hier importiert."""
    found = {e.name: Info(e.name, f"aus {e.dist.name}" if e.dist else "", e.value)
             for e in entry_points(group="livetranslate.plugins")}
    return {**found, **BUILTIN}


class Manager:
    def __init__(self, controller):
        self.controller = controller
        self.running: dict = {}         # Name -> (Plugin, Angaben für die Bedienseite)
        self._lock = threading.Lock()

    def list(self) -> list[dict]:
        running = dict(self.running)
        return [{"name": n, "title": i.title, "hint": i.hint, "running": n in running,
                 "info": running[n][1] if n in running else {}} for n, i in discover().items()]

    def start(self, name: str, options: dict | None = None) -> dict:
        with self._lock:
            if name in self.running:
                return self.running[name][1]
            if name not in (known := discover()):
                raise ValueError(f"Plugin {name!r} gibt es nicht")
            module, _, cls = known[name].target.partition(":")
            try:
                plugin = getattr(importlib.import_module(module), cls)(self.controller)
                info = plugin.start(options or {}) or {}
            except Exception as e:      # ein kaputtes Plugin darf die Bedienseite nicht mitreißen
                raise ValueError(f"{known[name].title} startet nicht: {e or type(e).__name__}") from e
            self.running[name] = (plugin, info)
        self._changed()
        return info

    def stop(self, name: str) -> None:
        with self._lock:
            plugin, _ = self.running.pop(name, (None, None))
            if plugin:
                try:
                    plugin.stop()
                except Exception as e:
                    print(f"Plugin {name}: {type(e).__name__}: {e}")
        self._changed()

    def close(self) -> None:
        for name in list(self.running):
            self.stop(name)

    def app(self, name: str):
        """Eigene Seiten des Plugins unter /plugins/NAME/ (ASGI) oder None."""
        plugin, _ = self.running.get(name, (None, None))
        return getattr(plugin, "app", None)

    def _changed(self) -> None:
        self.controller.publish("plugins", {"plugins": self.list()})
