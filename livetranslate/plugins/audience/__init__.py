"""Zuhörerseite: Übersetzung am Handy mitlesen und mithören.

Eigener Server auf eigenem Port. Nur er ist im WLAN erreichbar, und er kann nur lesen.
"""
from __future__ import annotations

import io
import socket
import threading
from collections import OrderedDict
from pathlib import Path

import soundfile
from starlette.applications import Starlette
from starlette.responses import FileResponse, JSONResponse, Response
from starlette.routing import Mount, Route, WebSocketRoute
from starlette.staticfiles import StaticFiles
from uvicorn.protocols.http.h11_impl import H11Protocol

from livetranslate.extras import MissingExtra
from livetranslate.paths import source_url
from livetranslate.web.hub import Hub
from livetranslate.web.server import bind, make_server, stream

STATIC = Path(__file__).parent / "static"
TOTAL, PER_ADDRESS = 400, 20       # Verbindungen: Ein Gerät im WLAN darf das Programm nicht lahmlegen
KEEP = 50               # so viele Sätze Ton je Sprache bleiben abrufbar


def lan_address() -> str:
    """Adresse dieses Rechners im lokalen Netz. Es wird nichts gesendet."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            s.connect(("192.0.2.1", 9))
            return s.getsockname()[0]
        except OSError:
            return "127.0.0.1"


class Limited(H11Protocol):
    """HTTP mit begrenzter Zahl offener Verbindungen, insgesamt und je Adresse. WebSockets zählen mit."""

    def connection_made(self, transport) -> None:
        super().connection_made(transport)
        mine = self.client and self.client[0]
        same = sum(bool(c.client) and c.client[0] == mine for c in self.connections)
        if len(self.connections) > TOTAL or same > PER_ADDRESS:
            transport.abort()


class Plugin:
    def __init__(self, controller):
        self.ctl, self.hub = controller, Hub()
        self.lines: dict[int, dict[str, str]] = {}
        self.sound: dict[str, OrderedDict[int, bytes]] = {}
        self.languages: list[str] = []
        self.spoken: list[str] = []

    def start(self, options: dict) -> dict:
        try:
            import segno
        except ImportError:
            raise MissingExtra("Die Zuhörerseite", "audience") from None
        host, port = str(options.get("host", "0.0.0.0")), int(options.get("port", 8766))
        sock = bind(host, port, "Einen anderen wählen: --audience-port 8770")
        self._leave = self.ctl.subscribe(self._event)
        self._reset()
        for i, line in enumerate(self.ctl.snapshot()["lines"]):     # mitten in einer Aufnahme eingeschaltet
            self.lines[i] = {self._language(): line["text"], **line["translations"]}
        self._server = make_server(self._app(), http=Limited)
        self._thread = threading.Thread(target=self._server.run, kwargs={"sockets": [sock]}, daemon=True)
        self._thread.start()
        url = f"http://{lan_address() if host == '0.0.0.0' else host}:{sock.getsockname()[1]}/"
        return {"links": [{"title": url, "url": url}], "qr": segno.make(url).svg_data_uri(scale=4, border=2)}

    def stop(self) -> None:
        self._leave()
        self._server.should_exit = True
        self._thread.join(10)

    # ------------------------------------------------------------ Ereignisse der Session
    def _language(self) -> str:
        return self.ctl.session.settings.language if self.ctl.session else "de"

    def _reset(self) -> None:
        self.lines, self.sound = {}, {}
        s = self.ctl.session.settings if self.ctl.session else None
        self.languages = [s.language, *sorted(s.targets)] if s else []
        self.spoken = sorted(s.speak) if s else []

    def _event(self, e) -> None:
        d = e.data
        with self.hub.lock:
            if e.kind == "state" and d["state"] == "loading":
                self._reset()
                self.hub.publish("reset", {})
            elif e.kind == "line":
                self._text(d["line"], self._language(), d["text"])
            elif e.kind == "translation":
                self._text(d["line"], d["lang"], d["text"])
            elif e.kind == "audio":
                out = io.BytesIO()
                soundfile.write(out, d["audio"], d["rate"], format="WAV", subtype="PCM_16")
                kept = self.sound.setdefault(d["lang"], OrderedDict())
                kept[d["line"]] = out.getvalue()
                while len(kept) > KEEP:
                    kept.popitem(last=False)
                self.hub.publish("audio", {"line": d["line"], "lang": d["lang"], "url": self._url(d["line"], d["lang"])})

    def _text(self, line: int, lang: str, text: str) -> None:
        self.lines.setdefault(line, {})[lang] = text
        self.hub.publish("line", {"line": line, "lang": lang, "text": text})

    @staticmethod
    def _url(line: int, lang: str) -> str:
        return f"/audio/{line}-{lang}.wav"

    # ------------------------------------------------------------ Seiten
    def _app(self):
        async def index(request):
            return FileResponse(STATIC / "index.html")

        async def text(request):
            lang = request.query_params.get("lang", "")
            with self.hub.lock:
                lines = [{"line": i, "text": x[lang],
                          "audio": self._url(i, lang) if i in self.sound.get(lang, ()) else None}
                         for i, x in sorted(self.lines.items()) if lang in x]
                return JSONResponse({"lines": lines, "languages": self.languages, "spoken": self.spoken,
                                     "last": self.hub.last, "source_url": source_url()})

        async def audio(request):
            line, lang = request.path_params["line"], request.path_params["lang"]
            data = self.sound.get(lang, {}).get(line)
            return Response(data, media_type="audio/wav", headers={"cache-control": "no-store"}) if data else \
                Response(status_code=404)

        async def events(ws):
            lang = ws.query_params.get("lang", "")
            await stream(ws, self.hub, lambda item: item if item["data"].get("lang", lang) == lang else None)

        return Starlette(routes=[
            Route("/", index), Route("/text", text), Route("/audio/{line:int}-{lang}.wav", audio),
            WebSocketRoute("/ws", events), Mount("/static", StaticFiles(directory=STATIC))])
