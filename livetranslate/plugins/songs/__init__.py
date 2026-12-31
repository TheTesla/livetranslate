"""Songs: Liedtext zeigen und dem Gesang folgen. Eigene Seiten unter /plugins/songs/ der Bedienseite."""
from __future__ import annotations

import asyncio
import json
import threading
from pathlib import Path

import numpy as np
from starlette.applications import Starlette
from starlette.responses import FileResponse, JSONResponse
from starlette.routing import Mount, Route, WebSocketRoute
from starlette.staticfiles import StaticFiles

from livetranslate import download
from livetranslate.asr.seek_stream import SR, TimedWord
from livetranslate.paths import config_dir
from livetranslate.plugins.songs.follower import Follower
from livetranslate.plugins.songs.lyrics import parse
from livetranslate.web.hub import Hub
from livetranslate.web.server import stream

STATIC = Path(__file__).parent / "static"
WINDOW_S, STEP_S = 6.0, 0.8     # so viel wird jeweils gehört, so oft
LISTEN = True                   # ohne laufende Aufnahme selbst das Mikrofon öffnen


def load_decoder(device: str):
    """Kleines Cohere-Modell. Es versteht Deutsch, Englisch und Spanisch ohne Umschalten."""
    from livetranslate.asr.cohere_step import CohereStep, load_cohere
    try:
        model = load_cohere(device, name="cohere-nano")
    except RuntimeError:
        if device == "cpu":
            raise
        model = load_cohere("cpu", name="cohere-nano")
    return CohereStep(model, "de", WINDOW_S).decode


class Listener(threading.Thread):
    """Dekodiert laufend die letzten Sekunden. Kommt der Rechner nicht nach, wird seltener gehört, nie später."""

    def __init__(self, load, heard, failed, loading):
        super().__init__(daemon=True)
        self.load, self.heard, self.failed, self.loading = load, heard, failed, loading
        self.active = self.ready = False
        self._cond = threading.Condition()
        self._audio, self._end, self._done, self._stop_now = np.zeros(0, np.float32), 0, 0, False

    def feed(self, chunk) -> None:
        with self._cond:
            self._audio = np.concatenate([self._audio, chunk])[-int(WINDOW_S * SR):]
            self._end += len(chunk)
            self._cond.notify()

    def clear(self) -> None:
        with self._cond:
            self._audio = np.zeros(0, np.float32)

    def stop(self) -> None:
        with self._cond:
            self._stop_now = True
            self._cond.notify()
        self.join(30 if self.ready else 0.5)        # beim Laden nicht warten

    def run(self) -> None:
        try:
            with download.report_to(self.loading):
                decode = self.load()
            self.ready = True
            self.heard([])
            failed = 0
            while True:
                with self._cond:
                    self._cond.wait_for(lambda: self._stop_now or
                                        self.active and self._end - self._done >= STEP_S * SR)
                    if self._stop_now:
                        return
                    audio, end, self._done = self._audio, self._end, self._end
                try:
                    words, failed = decode(audio), 0
                except Exception:               # ein Fenster darf ausfallen, das nächste kommt gleich
                    failed += 1
                    if failed == 5:
                        raise
                    continue
                t0 = (end - len(audio)) / SR
                self.heard([TimedWord(w.text, w.start + t0, w.end + t0) for w in words])
        except Exception as e:
            self.failed(f"{type(e).__name__}: {e}")


class Plugin:
    def __init__(self, controller):
        self.ctl, self.hub, self.path = controller, Hub(limit=200), config_dir() / "songs.json"
        self.texts: list[str] = []
        self.song = self.current = self.follower = None
        self.error, self.progress = "", "Lade Modell zum Mithören …"
        self._lock = threading.RLock()

    # ------------------------------------------------------------ Ein und Aus
    def start(self, options: dict) -> dict:
        if self.path.exists():
            self.texts = [t for t in json.loads(self.path.read_text(encoding="utf-8")) if isinstance(t, str)]
        self.listener = Listener(lambda: load_decoder(str(options.get("device", "cuda"))), self._heard, self._failed,
                                 self._loading)
        self.listener.start()
        self._untap = self.ctl.tap(self.listener.feed)
        self.app = self._routes()
        return {"links": [{"title": "Songs bedienen", "url": "/plugins/songs/"},
                          {"title": "Anzeige für Beamer", "url": "/plugins/songs/?anzeige"}]}

    def stop(self) -> None:
        self._untap()
        self.select(None)
        self.listener.stop()

    # ------------------------------------------------------------ Ablauf
    def select(self, index: int | None, mic: int | None = None) -> None:
        if index is not None and not (isinstance(index, int) and 0 <= index < len(self.texts)):
            raise ValueError("Diesen Song gibt es nicht")
        song = parse(self.texts[index]) if index is not None else None
        with self._lock:
            auto = self.follower.auto if self.follower else True
            self.song, self.current = song, self.texts[index] if song else None
            self.follower = Follower(song) if song else None
            if song:
                self.follower.auto = auto
            self.error = "" if self.listener.ready else self.error
            self.listener.clear()
            self.listener.active = song is not None
        self.ctl.hold = song is not None        # Gesang gehört nicht in die Mitschrift
        if LISTEN:
            self.ctl.listen(song is not None, mic)
        self.hub.publish("song", {})

    def _heard(self, words) -> None:
        with self._lock:
            before = self.follower.line if self.follower else 0
            if self.follower and self.follower.hear(words) == before and words:
                return
        self._place()

    def _failed(self, text: str) -> None:
        self.error = f"Mithören geht nicht: {text}. Blättern von Hand geht weiter."
        self._place()

    def _loading(self, text: str) -> None:
        self.progress = text
        self._place()

    def place(self) -> dict:
        f = self.follower
        status = self.error or ("" if self.listener.ready else self.progress)
        return {"line": f.line if f else 0, "auto": f.auto if f else True, "status": status}

    def _place(self) -> None:
        self.hub.publish("place", self.place())

    def state(self) -> dict:
        with self._lock, self.hub.lock:
            song = {"title": self.song.title, "stanzas": [vars(s) for s in self.song.stanzas]} if self.song else None
            index = self.texts.index(self.current) if self.current in self.texts else None
            return {"songs": [{"title": parse(t).title, "text": t} for t in self.texts], "selected": index,
                    "song": song, "last": self.hub.last, **self.place()}

    def save(self, texts) -> None:
        if not isinstance(texts, list) or not all(isinstance(t, str) for t in texts):
            raise ValueError("Ungültige Setliste")
        for i, t in enumerate(texts, 1):
            try:
                parse(t)
            except ValueError as e:
                raise ValueError(f"Song {i}: {e}") from None
        self.path.parent.mkdir(parents=True, exist_ok=True)
        part = self.path.with_suffix(".tmp")
        part.write_text(json.dumps(texts, ensure_ascii=False, indent=1), encoding="utf-8")
        part.replace(self.path)
        self.texts = texts
        self.hub.publish("song", {})

    # ------------------------------------------------------------ Seiten
    def _routes(self):
        async def body(request) -> dict:
            try:
                data = await request.json()
            except ValueError:
                raise ValueError("Ungültige Anfrage") from None
            if not isinstance(data, dict):
                raise ValueError("Ungültige Anfrage")
            return data

        def number(value) -> int:
            if not isinstance(value, int) or isinstance(value, bool):
                raise ValueError("Zahl erwartet")
            return value

        async def index(request):
            return FileResponse(STATIC / "index.html")

        async def state(request):
            return JSONResponse(self.state())

        async def save(request):
            try:
                texts = await request.json()
            except ValueError:
                raise ValueError("Ungültige Anfrage") from None
            self.save(texts)
            return JSONResponse(self.state())

        async def select(request):
            d = await body(request)
            song = None if d.get("song") is None else number(d["song"])
            mic = None if d.get("mic") is None else number(d["mic"])
            await asyncio.to_thread(self.select, song, mic)
            return JSONResponse(self.state())

        async def move(request):
            d = await body(request)
            with self._lock:
                if self.follower is None:
                    raise ValueError("Es ist kein Song gewählt")
                if "to" in d:
                    self.follower.goto(number(d["to"]))
                else:
                    self.follower.move(number(d.get("lines")))
            self._place()
            return JSONResponse(self.place())

        async def auto(request):
            on = bool((await body(request)).get("on"))
            with self._lock:
                if self.follower:
                    self.follower.auto = on
            self._place()
            return JSONResponse(self.place())

        async def events(ws):
            await stream(ws, self.hub)

        async def bad(request, exc):
            return JSONResponse({"error": str(exc)}, 400)

        return Starlette(routes=[
            Route("/", index), Route("/api/state", state), Route("/api/songs", save, methods=["PUT"]),
            Route("/api/select", select, methods=["POST"]), Route("/api/move", move, methods=["POST"]),
            Route("/api/auto", auto, methods=["POST"]), WebSocketRoute("/ws", events),
            Mount("/static", StaticFiles(directory=STATIC))], exception_handlers={ValueError: bad})
