"""Server der Bedienseite. Nur für diesen Rechner: 127.0.0.1, mit Prüfung von Host und Origin."""
from __future__ import annotations

import asyncio
import json
import shutil
import socket
import webbrowser
from pathlib import Path

import uvicorn
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, PlainTextResponse, Response
from starlette.routing import Mount, Route, WebSocketRoute
from starlette.staticfiles import StaticFiles
from starlette.websockets import WebSocket, WebSocketDisconnect

from livetranslate import __version__, translate
from livetranslate.audio import devices
from livetranslate.export import to_srt, to_text
from livetranslate.glossary import Glossary
from livetranslate.paths import source_url
from livetranslate.speech import VOICES
from livetranslate.web.controller import Controller

STATIC = Path(__file__).parent / "static"
MAX_UPLOAD = 2 * 1024 ** 3
CSP = ("default-src 'self'; connect-src 'self' ws://127.0.0.1:* ws://localhost:*; img-src 'self' data:; "
       "frame-ancestors 'none'; base-uri 'none'; form-action 'none'")


def error(text: str, status: int = 400) -> JSONResponse:
    return JSONResponse({"error": text}, status)


class LocalOnly:
    """Lässt nur Anfragen durch, die von der Bedienseite selbst kommen.

    Host: gegen fremde Domains, die auf 127.0.0.1 zeigen (DNS-Rebinding).
    Origin: gegen fremde Webseiten im selben Browser, die hierher schreiben oder mithören wollen.
    """

    def __init__(self, app, port: int):
        self.app = app
        self.hosts = {f"{h}:{port}" for h in ("127.0.0.1", "localhost")}
        self.origins = {f"http://{h}" for h in self.hosts}

    async def __call__(self, scope, receive, send):
        if scope["type"] in ("http", "websocket"):
            headers = {k.decode("latin1"): v.decode("latin1") for k, v in scope["headers"]}
            origin = headers.get("origin")
            must = scope["type"] == "websocket" or scope["method"] not in ("GET", "HEAD")
            if headers.get("host") not in self.hosts or (origin not in self.origins if origin or must else False):
                if scope["type"] == "websocket":
                    await WebSocket(scope, receive, send).close(1008)
                else:
                    await error("Zugriff nur von der Bedienseite", 403)(scope, receive, send)
                return

            async def secure(message):
                if message["type"] == "http.response.start":
                    message["headers"] = [*message.get("headers", []), (b"content-security-policy", CSP.encode()),
                                          (b"x-content-type-options", b"nosniff"), (b"cache-control", b"no-cache")]
                await send(message)
            await self.app(scope, receive, secure)
        else:
            await self.app(scope, receive, send)


async def _json(request: Request):
    try:
        return await request.json()
    except (json.JSONDecodeError, UnicodeDecodeError):
        raise ValueError("Ungültige Anfrage") from None


async def stream(ws: WebSocket, hub, change=lambda item: item, reload=True) -> None:
    """Ereignisse ab ?after=N senden, bis eine Seite geht. change(item) -> item oder None (nicht senden)."""
    loop, waiting = asyncio.get_running_loop(), asyncio.Queue()

    def put(item):
        loop.call_soon_threadsafe(waiting.put_nowait, item)
    await ws.accept()
    try:
        after = int(ws.query_params.get("after", hub.last))
    except ValueError:
        after = -1
    with hub.lock:
        missed, client = hub.since(after), hub.connect(put, lambda: put(None))
    gone = asyncio.create_task(_until_closed(ws))
    try:
        if missed is None and reload:
            await ws.send_json({"kind": "reload"})
            return
        for item in missed or []:
            if (item := change(item)) is not None:
                await ws.send_json(item)
        while True:
            get = asyncio.create_task(waiting.get())
            await asyncio.wait({get, gone}, return_when=asyncio.FIRST_COMPLETED)
            if not get.done():
                get.cancel()
                return
            if (item := get.result()) is None:
                await ws.close(1013)
                return
            if (item := change(item)) is not None:
                await asyncio.wait_for(ws.send_json(item), 20)
            client.sent()
    except (WebSocketDisconnect, RuntimeError, asyncio.TimeoutError):
        pass
    finally:
        hub.disconnect(client)
        gone.cancel()


async def _until_closed(ws: WebSocket) -> None:
    try:
        while True:
            await ws.receive_text()
    except (WebSocketDisconnect, RuntimeError, KeyError):
        pass


def create_app(ctl: Controller, port: int = 8765):
    async def index(request):
        return FileResponse(STATIC / "index.html")

    async def state(request):
        languages = {n: {s: translate.targets_for(n, s) for s in ("de", "en", "es", "fr")} for n in translate.names()}
        return JSONResponse({**ctl.snapshot(), "languages": languages, "voices": list(VOICES),
                             "version": __version__, "source_url": source_url()})

    async def list_devices(request):
        try:
            return JSONResponse({"devices": [vars(d) for d in await asyncio.to_thread(devices)]})
        except Exception as e:
            return JSONResponse({"devices": [], "error": f"Audiogeräte nicht lesbar: {e}"})

    async def start(request):
        settings = ctl.settings(await _json(request))
        try:
            await asyncio.to_thread(ctl.start, settings)
        except RuntimeError as e:
            return error(str(e), 409)
        return JSONResponse({"ok": True})

    async def stop(request):
        await asyncio.to_thread(ctl.stop)
        return JSONResponse({"ok": True})

    async def upload(request):
        length = request.headers.get("content-length", "")
        if not length.isdigit():
            return error("Größe der Datei fehlt", 411)
        if int(length) > MAX_UPLOAD:
            return error(f"Datei ist größer als {MAX_UPLOAD // 1024 ** 3} GB", 413)
        async with request.form(max_files=1) as form:
            file = form.get("file")
            if not hasattr(file, "file"):
                return error("Keine Datei erhalten")
            name, path = ctl.new_upload()

            def save() -> float:
                import soundfile
                with path.open("wb") as out:
                    shutil.copyfileobj(file.file, out)
                return soundfile.info(str(path)).duration
            try:
                duration = await asyncio.to_thread(save)
            except Exception:
                path.unlink(missing_ok=True)
                return error("Diese Datei ist nicht als Ton lesbar (WAV, FLAC, OGG und MP3 gehen)")
        return JSONResponse({"id": name, "name": file.filename, "duration": duration})

    async def glossary(request):
        if request.method == "PUT":
            rows = await _json(request)
            try:
                ctl.set_glossary(Glossary.from_dicts(rows))
            except (KeyError, TypeError, AttributeError):
                raise ValueError("Ungültiges Glossar") from None
        return JSONResponse(ctl.glossary.to_dicts())

    async def glossary_csv(request):
        if request.method == "POST":
            data = await request.body()
            try:
                text = data.decode("utf-8")
            except UnicodeDecodeError:
                text = data.decode("cp1252", "replace")         # Excel unter Windows
            ctl.set_glossary(Glossary.from_csv(text))
            return JSONResponse(ctl.glossary.to_dicts())
        return Response(ctl.glossary.to_csv(), media_type="text/csv",
                        headers={"content-disposition": 'attachment; filename="glossar.csv"'})

    async def export(request):
        kind, lang = request.query_params.get("format"), request.query_params.get("lang") or None
        if kind not in ("txt", "srt") or (lang and lang not in VOICES):
            return error("format muss txt oder srt sein")
        lines = ctl.session.lines if ctl.session else []
        name = f"livetranslate{'.' + lang if lang else ''}.{kind}"
        return PlainTextResponse((to_srt if kind == "srt" else to_text)(lines, lang),
                                 headers={"content-disposition": f'attachment; filename="{name}"'})

    async def events(ws):
        await stream(ws, ctl.hub)

    async def bad_value(request, exc):
        return error(str(exc))

    app = Starlette(routes=[
        Route("/", index), Route("/api/state", state), Route("/api/devices", list_devices),
        Route("/api/start", start, methods=["POST"]), Route("/api/stop", stop, methods=["POST"]),
        Route("/api/upload", upload, methods=["POST"]), Route("/api/glossary", glossary, methods=["GET", "PUT"]),
        Route("/api/glossary.csv", glossary_csv, methods=["GET", "POST"]), Route("/api/export", export),
        WebSocketRoute("/ws", events), Mount("/static", StaticFiles(directory=STATIC)),
    ], exception_handlers={ValueError: bad_value})
    return LocalOnly(app, port)


def bind(host: str, port: int) -> socket.socket:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        s.bind((host, port))
    except OSError as e:
        s.close()
        raise RuntimeError(f"Port {port} ist belegt ({e.strerror}). Einen anderen wählen: --port 0") from None
    return s


def make_server(app) -> uvicorn.Server:
    return uvicorn.Server(uvicorn.Config(app, log_level="warning", timeout_graceful_shutdown=3))


def serve(port: int = 8765, browser: bool = True, glossary: str | None = None) -> int:
    ctl = Controller(glossary_path=glossary)
    try:
        sock = bind("127.0.0.1", port)
        port = sock.getsockname()[1]
        print(f"Bedienseite: http://127.0.0.1:{port}   (Strg+C beendet)", flush=True)
        if browser:
            webbrowser.open(f"http://127.0.0.1:{port}")
        make_server(create_app(ctl, port)).run(sockets=[sock])
    except KeyboardInterrupt:
        pass
    finally:
        ctl.close()
    return 0
