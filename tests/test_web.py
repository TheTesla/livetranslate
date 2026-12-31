import threading
import time

import numpy as np
import pytest
import soundfile as sf
from fakes import FakeFactory
from starlette.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from livetranslate.web import hub, server
from livetranslate.web.controller import Controller

LOCAL = "http://127.0.0.1:8765"


@pytest.fixture
def ctl(tmp_path, monkeypatch):
    monkeypatch.setenv("LIVETRANSLATE_CONFIG", str(tmp_path / "config"))
    monkeypatch.setenv("LIVETRANSLATE_DATA", str(tmp_path / "data"))
    monkeypatch.setenv("LIVETRANSLATE_PROJECTS", str(tmp_path / "projects"))
    c = Controller(factory=FakeFactory(), glossary_path=tmp_path / "g.json", upload_dir=tmp_path / "up")
    yield c
    c.close()


@pytest.fixture
def web(ctl):
    with TestClient(server.create_app(ctl), base_url=LOCAL, headers={"origin": LOCAL}) as c:
        yield c


@pytest.fixture
def wav(tmp_path):
    sf.write(tmp_path / "a.wav", np.full(8 * 16000, 0.1, np.float32), 16000, subtype="FLOAT")
    return tmp_path / "a.wav"


def start(web, wav, speed=50, **settings):
    up = web.post("/api/upload", files={"file": ("vortrag.wav", wav.read_bytes())}).json()
    r = web.post("/api/start", json={"upload": up["id"], "speed": speed, **settings})
    assert r.status_code == 200, r.text
    return r


def finished(ctl):
    assert ctl.session.join(15)


def test_state_before_the_first_start(web):
    s = web.get("/api/state").json()
    assert s["state"] == "stopped" and s["lines"] == [] and s["source_url"].startswith("https://")
    assert {"en", "es", "fr", "it"} <= set(s["languages"]["opus"]["de"])


def test_recording_a_file(web, ctl, wav):
    start(web, wav, translate=["en"])
    finished(ctl)
    s = web.get("/api/state").json()
    assert [(x["text"], x["translations"]) for x in s["lines"]] == [
        ("Das ist gut.", {"en": "en:Das ist gut."}), ("Wir fahren heute los.", {"en": "en:Wir fahren heute los."})]


def test_reload_gets_all_text_without_duplicates(web, ctl, wav):
    start(web, wav, translate=["en"])
    finished(ctl)
    with web.websocket_connect("ws://127.0.0.1:8765/ws?after=0") as ws:
        all_ = [ws.receive_json() for _ in range(ctl.hub.last)]
    assert [e["id"] for e in all_] == list(range(1, ctl.hub.last + 1))
    mid = next(e["id"] for e in all_ if e["kind"] == "line")
    with web.websocket_connect(f"ws://127.0.0.1:8765/ws?after={mid}") as ws:
        rest = [ws.receive_json() for _ in range(ctl.hub.last - mid)]
    assert rest == all_[mid:]
    state = web.get("/api/state").json()
    assert state["last"] == ctl.hub.last and len(state["lines"]) == 2


def test_client_that_missed_too_much_is_told_to_reload(ctl):
    h = hub.Hub(limit=3)
    for i in range(10):
        h.publish("final", {"text": str(i)})
    assert h.since(8) == h.since(7)[1:] and len(h.since(7)) == 3
    assert h.since(2) is None
    assert h.since(99) is None      # Server wurde neu gestartet


def test_foreign_origin_is_rejected(web):
    for origin in ("http://evil.example", "null", "http://127.0.0.1:1"):
        assert web.post("/api/stop", headers={"origin": origin}).status_code == 403
        assert web.get("/api/state", headers={"origin": origin}).status_code == 403
        with pytest.raises(WebSocketDisconnect), web.websocket_connect("ws://127.0.0.1:8765/ws", headers={"origin": origin}):
            pass


def test_changing_requests_need_an_origin(web):
    del web.headers["origin"]
    assert web.post("/api/stop").status_code == 403
    assert web.get("/api/state").status_code == 200


def test_foreign_host_is_rejected(web):
    """Schutz gegen DNS-Rebinding: Eine fremde Adresse zeigt auf 127.0.0.1."""
    assert web.get("/api/state", headers={"host": "evil.example:8765"}).status_code == 403


def test_second_start_is_409(web, wav, ctl):
    start(web, wav, speed=1)
    r = web.post("/api/start", json={})
    assert r.status_code == 409 and "läuft" in r.json()["error"]
    assert web.post("/api/stop").status_code == 200
    finished(ctl)


def test_path_in_start_request_is_rejected(web, wav):
    for body in ({"source": str(wav)}, {"upload": "../../etc/passwd"}, {"speak": {"en": "/tmp/x.wav"}}):
        r = web.post("/api/start", json=body)
        assert r.status_code == 400, body


def test_bad_settings_give_a_readable_error(web):
    r = web.post("/api/start", json={"translate": ["xx"]})
    assert r.status_code == 400 and "en, es" in r.json()["error"]
    assert web.post("/api/start", content=b"{").status_code == 400
    assert web.post("/api/start", json=[1]).status_code == 400
    assert web.post("/api/start", json={"speed": "x"}).status_code == 400


def test_upload_over_limit_is_413(web, monkeypatch, ctl):
    monkeypatch.setattr(server, "MAX_UPLOAD", 1000)
    assert web.post("/api/upload", files={"file": ("a.wav", b"x" * 5000)}).status_code == 413
    assert list(ctl.upload_dir.glob("*")) == []


def test_unreadable_upload_is_400(web, ctl):
    r = web.post("/api/upload", files={"file": ("a.wav", b"kein ton")})
    assert r.status_code == 400 and "lesbar" in r.json()["error"]
    assert list(ctl.upload_dir.glob("*")) == []


def test_glossary_is_saved_and_applied(web, ctl, wav):
    rows = [{"term": "GUT", "heard": ["gut"], "translations": {"en": "fine"}}]
    assert web.put("/api/glossary", json=rows).status_code == 200
    assert web.get("/api/glossary").json() == rows
    start(web, wav, translate=["en"])
    finished(ctl)
    assert ctl.session.lines[0].text == "Das ist GUT." and ctl.session.lines[0].translations["en"] == "en:Das ist fine."
    assert web.put("/api/glossary", json=[{"term": ""}]).status_code == 400
    assert web.get("/api/glossary").json() == rows


def test_glossary_csv(web):
    text = "Begriff,Hörvarianten,en\nA,b | c,d\n"
    assert web.post("/api/glossary.csv", content=text.encode()).json()[0]["heard"] == ["b", "c"]
    assert web.get("/api/glossary.csv").text == text
    excel = "Begriff;Hörvarianten;en\nÄ;;d\n".encode("cp1252")
    assert web.post("/api/glossary.csv", content=excel).json()[0]["term"] == "Ä"


def test_export(web, ctl, wav):
    start(web, wav, translate=["en"])
    finished(ctl)
    r = web.get("/api/export?format=srt&lang=en")
    assert "en:Das ist gut." in r.text and "attachment" in r.headers["content-disposition"]
    assert web.get("/api/export?format=txt").text == "Das ist gut.\nWir fahren heute los.\n"
    assert web.get("/api/export?format=exe").status_code == 400


def test_slow_client_is_dropped():
    h = hub.Hub(limit=5000, backlog=3)
    slow, fast, gone = [], [], threading.Event()
    a = h.connect(lambda item: slow.append(item), gone.set)
    b = h.connect(lambda item: (fast.append(item), b.sent()), lambda: None)
    for i in range(10):
        h.publish("final", {"text": str(i)})
    assert gone.is_set() and len(slow) == 3 and len(fast) == 10
    assert a not in h.clients and b in h.clients


def test_sound_never_goes_through_the_event_stream(web, ctl, wav):
    start(web, wav, speak={"en": "none"})
    finished(ctl)
    assert not [e for e in ctl.hub.since(0) if e["kind"] == "audio"]


def test_restart_clears_the_page(web, ctl, wav):
    start(web, wav)
    finished(ctl)
    start(web, wav)
    finished(ctl)
    assert len(web.get("/api/state").json()["lines"]) == 2
    states = [e["data"]["state"] for e in ctl.hub.since(0) if e["kind"] == "state"]
    assert states.count("loading") == 2


def test_devices_failure_is_readable(web, monkeypatch):
    def broken():
        raise OSError("PortAudio library not found")
    monkeypatch.setattr(server, "devices", broken)
    r = web.get("/api/devices")
    assert r.status_code == 200 and r.json()["devices"] == [] and "PortAudio" in r.json()["error"]


def test_page_and_unknown_paths(web):
    assert "LiveTranslate" in web.get("/").text
    assert web.get("/static/app.js").status_code == 200
    assert web.get("/static/../server.py").status_code == 404
    assert "default-src 'self'" in web.get("/").headers["content-security-policy"]


def test_port_in_use_is_explained(monkeypatch):
    import socket
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        s.listen()
        with pytest.raises(RuntimeError, match="belegt"):
            server.bind("127.0.0.1", s.getsockname()[1])


def test_live_events_arrive(web, ctl, wav):
    with web.websocket_connect("ws://127.0.0.1:8765/ws?after=0") as ws:
        start(web, wav, speed=20)
        got, end = [], time.monotonic() + 10
        while time.monotonic() < end and not (got and got[-1]["data"].get("state") == "stopped"):
            got.append(ws.receive_json())
    assert [e["data"]["text"] for e in got if e["kind"] == "line"] == ["Das ist gut.", "Wir fahren heute los."]


def test_quit_button_ends_the_program(ctl):
    asked = []
    with TestClient(server.create_app(ctl, quit=lambda: asked.append(1)), base_url=LOCAL, headers={"origin": LOCAL}) as c:
        assert c.post("/api/quit").status_code == 200
        assert asked == [1]
        assert c.post("/api/quit", headers={"origin": "http://evil.example"}).status_code == 403


def test_second_start_opens_the_running_page(tmp_path, monkeypatch):
    monkeypatch.setenv("LIVETRANSLATE_CONFIG", str(tmp_path))
    opened = []
    monkeypatch.setattr(server.webbrowser, "open", opened.append)
    first = server.Running(0)
    try:
        port = int(first.url.rsplit(":", 1)[1].strip("/"))
        assert server.serve(port=port) == 0
        assert opened == [first.url]
    finally:
        first.close()


def test_foreign_program_on_the_port_is_an_error(monkeypatch):
    import socket
    monkeypatch.setattr(server.webbrowser, "open", lambda url: pytest.fail("darf nicht öffnen"))
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        s.listen()
        with pytest.raises(RuntimeError, match="belegt"):
            server.serve(port=s.getsockname()[1])


def test_port_is_taken_from_the_first_moment():
    a = server.bind("127.0.0.1", 0)
    try:
        with pytest.raises(RuntimeError, match="belegt"):
            server.bind("127.0.0.1", a.getsockname()[1])
    finally:
        a.close()


def test_transcript_is_saved_while_it_grows(web, ctl, wav, tmp_path):
    start(web, wav, translate=["en"])
    finished(ctl)
    start(web, wav)                     # neuer Start leert die Seite, nicht die Dateien
    finished(ctl)
    folder = tmp_path / "data"
    assert web.get("/api/state").json()["folder"] == str(folder)
    texts = sorted(folder.glob("*.txt"))
    assert len(texts) == 3
    assert sorted(p.read_text(encoding="utf-8") for p in texts) == ["Das ist gut.\nWir fahren heute los.\n"] * 2 + [
        "en:Das ist gut.\nen:Wir fahren heute los.\n"]


def test_transcript_that_cannot_be_saved_warns_once(web, ctl, wav, tmp_path):
    (tmp_path / "data").write_text("im Weg")
    start(web, wav, translate=["en"])
    finished(ctl)
    s = web.get("/api/state").json()
    assert len(s["lines"]) == 2 and sum("nicht gespeichert" in w["text"] for w in s["warnings"]) == 1


def test_page_cannot_choose_a_model_path(web):
    assert web.post("/api/start", json={"mode": "accurate", "model": "/tmp/x"}).status_code == 400


def test_project_from_the_page(web, ctl, wav, tmp_path):
    start(web, wav, translate=["en"], project="Gemeinde", save=["audio", "text"])
    finished(ctl)
    folder, = (tmp_path / "projects" / "Gemeinde").iterdir()
    assert sorted(p.name for p in folder.iterdir()) == ["original.flac", "original.srt", "original.txt"]
    s = web.get("/api/state").json()
    assert s["projects"] == ["Gemeinde"] and s["folder"] == str(folder)
    assert not (tmp_path / "data").exists()         # nicht doppelt
    start(web, wav, project="")
    finished(ctl)
    assert web.get("/api/state").json()["folder"] == str(tmp_path / "data")


def test_bad_project_is_refused_before_the_start(web, ctl):
    r = web.post("/api/start", json={"project": "x", "save": ["alles"]})
    assert r.status_code == 400 and not ctl.running


SETTINGS = {"mode": "accurate", "language": "en", "translate": ["de"], "speak": {}, "project": "Vortrag", "save": ["text"],
            "plugins": ["songs"]}


def test_profiles_are_kept(web, ctl, tmp_path):
    assert web.get("/api/profiles").json() == {}
    assert web.put("/api/profiles/Vortrag Englisch", json=SETTINGS).status_code == 200
    web.put("/api/profiles/Andacht", json={**SETTINGS, "language": "de", "translate": []})
    assert list(web.get("/api/profiles").json()) == ["Andacht", "Vortrag Englisch"]
    assert web.get("/api/profiles").json()["Vortrag Englisch"] == SETTINGS
    assert (tmp_path / "config" / "profiles.json").exists()
    web.delete("/api/profiles/Andacht")
    assert list(web.get("/api/profiles").json()) == ["Vortrag Englisch"]


@pytest.mark.parametrize("name,body", [(" ", SETTINGS), ("a", {"mode": "quatsch"}), ("a", {"model": "/tmp/x"}), ("a", []), ("a", {"plugins": "songs"})])
def test_bad_profile_is_refused(web, name, body):
    assert web.put(f"/api/profiles/{name}", json=body).status_code == 400
    assert web.get("/api/profiles").json() == {}


def test_broken_profile_file_is_not_overwritten(web, tmp_path):
    path = tmp_path / "config" / "profiles.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text("kaputt")
    assert web.put("/api/profiles/a", json=SETTINGS).status_code == 400
    assert path.read_text(encoding="utf-8") == "kaputt"


def test_windows_does_not_share_the_port(monkeypatch):
    """SO_REUSEADDR ließe unter Windows zwei Programme auf demselben Port zu."""
    import socket
    asked = []

    class Socket(socket.socket):
        def setsockopt(self, level, option, value):
            asked.append(option)
    monkeypatch.setattr(server.socket, "socket", Socket)
    monkeypatch.setattr(server.sys, "platform", "win32")
    server.bind("127.0.0.1", 0).close()
    assert socket.SO_REUSEADDR not in asked


def test_page_keeps_only_the_current_backlog():
    from livetranslate.web.controller import View
    v = View()
    v.apply("backlog", {"sound_s": 6.0, "sentences": 5, "lost_s": 3.0})
    v.apply("backlog", {"sound_s": 0, "sentences": 0, "lost_s": 3.0})
    assert v.backlog == {"sound_s": 0, "sentences": 0, "lost_s": 3.0} and v.warnings == []
    v.apply("state", {"state": "loading", "targets": []})
    assert v.backlog == {}
