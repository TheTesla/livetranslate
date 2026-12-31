"""Verbindet Bedienseite und Plugins mit der Session. Es läuft höchstens eine Aufnahme."""
from __future__ import annotations

import shutil
import tempfile
import threading
import time
import uuid
from pathlib import Path

from livetranslate import profiles, project
from livetranslate.glossary import Glossary
from livetranslate.paths import config_dir, data_dir
from livetranslate.plugins import Manager
from livetranslate.session import MODES, Event, ModelFactory, Session, Settings
from livetranslate.web.hub import Hub


class View:
    """Was eine Seite anzeigt. Entsteht aus denselben Ereignissen, die auch die Browser bekommen."""

    def __init__(self):
        self.state, self.progress, self.lines, self.open, self.preview, self.warnings = "stopped", "", [], "", "", []
        self.time, self.targets, self.backlog = 0.0, [], {}

    def apply(self, kind: str, d: dict) -> None:
        if kind == "state":
            if d["state"] == "loading":
                self.__init__()
                self.targets = d.get("targets", [])
            self.state, self.progress = d["state"], ""
        elif kind == "progress":
            self.progress = d["text"]
        elif kind == "tick":
            self.time = d["time"]
        elif kind == "backlog":
            self.backlog = d
        elif kind == "final":
            self.open = f"{self.open} {d['text']}".strip()
        elif kind == "preview":
            self.preview = d["text"]
        elif kind == "line":
            self.lines.append({"start": d["start"], "end": d["end"], "text": d["text"], "language": d["language"], "translations": {}})
            self.open = d["open"]
        elif kind == "translation":
            self.lines[d["line"]]["translations"][d["lang"]] = d["text"]
        elif kind in ("warning", "error"):
            self.warnings = [*self.warnings[-19:], {"kind": kind, "text": d["text"]}]


class Controller:
    def __init__(self, factory=None, glossary_path=None, upload_dir=None):
        self.factory = factory or ModelFactory()
        self.glossary_path = Path(glossary_path or config_dir() / "glossary.json")
        self.glossary = Glossary.load(self.glossary_path)
        self._own_dir = None if upload_dir else tempfile.mkdtemp(prefix="livetranslate-")
        self.upload_dir = Path(upload_dir or self._own_dir)
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        self.hub, self.view, self.session = Hub(), View(), None
        self._subscribers: list = []
        self._taps: list = []
        self._hold = self._closing = False
        self._file: Path | None = None
        self._project, self.folder = False, data_dir()
        self._lock = threading.Lock()
        self._listener, self._listening = None, None
        self.plugins = Manager(self)

    # ------------------------------------------------------------ für Plugins
    def listen(self, on: bool, mic: int | None = None) -> None:
        """Ton auch dann an tap() liefern, wenn keine Aufnahme läuft. Die Mitschrift bleibt unberührt."""
        with self._lock:
            self._listening = Settings(mode="listen", mic=mic) if on else None
            self._stop_listener()
            if on and not self.running:
                self._start_listener()

    def _start_listener(self) -> None:
        self._listener = Session(self._listening, factory=self.factory)
        self._listener.subscribe(lambda e: self.publish("warning", e.data) if e.kind == "error" else None)
        self._listener.tap(self._sound)
        self._listener.start()

    def _stop_listener(self) -> None:
        if self._listener:
            self._listener.stop(drain=False)
            self._listener.join(10)
            self._listener = None

    def _resume_listener(self) -> None:
        with self._lock:
            if self._listening and not self.running and not self._closing:
                self._stop_listener()
                self._start_listener()

    def subscribe(self, callback):
        """callback(Event) für diese und alle späteren Aufnahmen; gibt Abmelden zurück."""
        self._subscribers.append(callback)
        return lambda: self._subscribers.remove(callback) if callback in self._subscribers else None

    def tap(self, callback):
        """callback(chunk) mit dem Ton dieser und aller späteren Aufnahmen."""
        self._taps.append(callback)
        return lambda: self._taps.remove(callback) if callback in self._taps else None

    @property
    def hold(self) -> bool:
        return self._hold

    @hold.setter
    def hold(self, on: bool) -> None:
        self._hold = on
        if self.session:
            self.session.hold = on

    @property
    def running(self) -> bool:
        return self.session is not None and self.session.state != "stopped"

    # ------------------------------------------------------------ Aufnahme
    def settings(self, body: dict) -> Settings:
        """Angaben aus dem Browser. Pfade auf diesem Rechner nimmt die Weboberfläche nicht an."""
        if not isinstance(body, dict):
            raise ValueError("Ungültige Anfrage")
        allowed = {"mode", "language", "translate", "translator", "speak", "mic", "speed", "upload", "device", "fast_device", "project", "save"}
        if unknown := set(body) - allowed:
            raise ValueError(f"Unbekannte Angabe: {', '.join(sorted(unknown))}")
        try:
            s = Settings(mode=str(body.get("mode", "rolling")), language=str(body.get("language", "de")),
                         translate=[str(x) for x in body.get("translate", [])],
                         translator=str(body.get("translator", "opus")),
                         speak={str(k): str(v) for k, v in dict(body.get("speak", {})).items()},
                         mic=None if body.get("mic") in (None, "") else int(body["mic"]),
                         speed=float(body.get("speed", 1.0)), device=str(body.get("device", "cuda")), fast_device=str(body.get("fast_device", "cuda")))
        except (TypeError, ValueError):
            raise ValueError("Ungültige Angabe in den Einstellungen") from None
        if s.mode not in MODES or s.device not in ("cuda", "cpu") or s.fast_device not in ("cuda", "igpu", "cpu"):
            raise ValueError("Verfahren oder Gerät unbekannt")
        if any(v not in ("", "none") and not v.isdigit() for v in s.speak.values()):
            raise ValueError("Ausgabegerät bitte aus der Liste wählen")
        if upload := body.get("upload"):
            path = self.upload_dir / str(upload)
            if not str(upload).isalnum() or not path.is_file():
                raise ValueError("Diese Datei wurde nicht hochgeladen")
            s.source = str(path)
        s.validate()
        return s

    def recorder(self, body: dict) -> project.Recorder | None:
        """Angaben zum Projekt prüfen und den Ordner anlegen. Ohne Namen: kein Projekt."""
        name, save = body.get("project") or "", body.get("save", list(project.PARTS))
        if not isinstance(name, str) or not isinstance(save, list) or not set(map(str, save)) <= set(project.PARTS):
            raise ValueError(f"Speichern lässt sich: {', '.join(project.PARTS)}")
        return project.Recorder(name, save, lambda text: self.publish("warning", {"text": text})) if name.strip() else None

    def save_profile(self, name: str, body: dict) -> None:
        if not isinstance(body, dict):
            raise ValueError("Ungültige Anfrage")
        plugins, rest = body.get("plugins", []), {k: v for k, v in body.items() if k != "plugins"}
        if not isinstance(plugins, list) or not all(isinstance(p, str) for p in plugins) or "upload" in rest:
            raise ValueError("Ungültige Angabe im Profil")
        self.settings(rest)
        if rest.get("project"):
            project.folder_name(str(rest["project"]))
        profiles.put(name, body)

    def start(self, settings: Settings, body: dict | None = None) -> None:
        with self._lock:
            if self.running:
                raise RuntimeError("Es läuft schon eine Aufnahme")
            recorder = self.recorder(body or {})
            if self.session:
                self.session.join(10)
            self._stop_listener()           # ein Mikrofon, ein Benutzer
            self.session = Session(settings, self.glossary, self.factory)
            self.session.hold = self._hold
            self.session.subscribe(self._event)
            self.session.tap(self._sound)
            self._project, self.folder = recorder is not None, recorder.folder if recorder else data_dir()
            if recorder:
                recorder.attach(self.session)
            self.session.start()

    def stop(self, drain: bool = False) -> None:
        if self.session:
            self.session.stop(drain)

    def close(self) -> bool:
        """Alles beenden. False: Ein Modell lädt noch, das lässt sich nicht unterbrechen."""
        self._closing = True
        self.plugins.close()
        self.listen(False)
        self.stop()
        done = self.session is None or self.session.join(0.5 if self.session.state == "loading" else 20)
        if self._own_dir:
            shutil.rmtree(self._own_dir, ignore_errors=True)
        return done

    def _event(self, e: Event) -> None:
        self._save(e)
        if e.kind != "audio":           # Ton geht nur an Plugins, nicht durch den Ereignisstrom
            data = e.data
            if e.kind == "state":
                data = {**data, "targets": self.session.settings.targets, "folder": str(self.folder)}
            self.publish(e.kind, data)
        for callback in list(self._subscribers):
            try:
                callback(e)
            except Exception as error:
                print(f"Fehler in Plugin: {type(error).__name__}: {error}")
        if e.kind == "state" and e.data["state"] == "stopped" and self._listening:
            threading.Thread(target=self._resume_listener, daemon=True).start()

    def _save(self, e: Event) -> None:
        """Jeden fertigen Satz sofort anhängen: Weder Absturz noch neuer Start kosten Text. Ein Projekt schreibt selbst."""
        if self._project:
            return
        if e.kind == "state" and e.data["state"] == "loading":
            name, k = time.strftime("%Y-%m-%d_%H-%M-%S"), 1
            self._file = data_dir() / name
            while self._file.with_name(self._file.name + ".txt").exists():
                k += 1
                self._file = data_dir() / f"{name}_{k}"
        elif e.kind in ("line", "translation") and self._file and e.data["text"]:
            name = f"{self._file.name}.{e.data['lang']}.txt" if e.kind == "translation" else f"{self._file.name}.txt"
            try:
                self._file.parent.mkdir(parents=True, exist_ok=True)
                with (self._file.parent / name).open("a", encoding="utf-8") as out:
                    out.write(e.data["text"] + "\n")
            except OSError as error:
                self._file = None
                self.publish("warning", {"text": f"Die Mitschrift wird nicht gespeichert: {error}"})

    def _sound(self, chunk) -> None:
        for callback in list(self._taps):
            callback(chunk)

    def publish(self, kind: str, data: dict) -> None:
        with self.hub.lock:
            self.view.apply(kind, data)
            self.hub.publish(kind, data)

    def snapshot(self) -> dict:
        with self.hub.lock:
            return {**vars(self.view), "lines": [{**x, "translations": dict(x["translations"])} for x in self.view.lines],
                    "last": self.hub.last}

    # ------------------------------------------------------------ Dateien
    def new_upload(self) -> tuple[str, Path]:
        """Platz für eine neue Datei; frühere werden gelöscht, außer der gerade laufenden."""
        busy = self.session.settings.source if self.running else None
        for old in self.upload_dir.iterdir():
            if str(old) != busy:
                old.unlink()
        name = uuid.uuid4().hex
        return name, self.upload_dir / name

    def set_glossary(self, glossary: Glossary) -> None:
        glossary.save(self.glossary_path)
        self.glossary = glossary
        if self.session:
            self.session.set_glossary(glossary)
