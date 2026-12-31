import subprocess
import sys
import types
import urllib.error
import urllib.request

import numpy as np
import pytest
import soundfile as sf
from fakes import FakeFactory
from starlette.testclient import TestClient

from livetranslate import plugins
from livetranslate.web import server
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


def fetch(url):
    try:
        with urllib.request.urlopen(url, timeout=5) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, b""


def play(ctl, tmp_path, **kw):
    sf.write(tmp_path / "a.wav", np.full(8 * 16000, 0.1, np.float32), 16000, subtype="FLOAT")
    from livetranslate.session import Settings
    ctl.start(Settings(source=str(tmp_path / "a.wav"), speed=50, **kw))
    assert ctl.session.join(15)


def test_not_loaded_unless_enabled():
    code = ("import sys; from livetranslate import plugins; from livetranslate.web import server; "
            "assert {'audience', 'songs'} <= set(plugins.discover()); "
            "sys.exit(any(m.startswith('livetranslate.plugins.') for m in sys.modules))")
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0


def test_broken_plugin_does_not_stop_the_web_ui(web, monkeypatch):
    broken = types.ModuleType("broken_plugin")

    class Plugin:
        def __init__(self, controller): pass
        def start(self, options): raise OSError("geht nicht")
        def stop(self): raise OSError("auch nicht")
    broken.Plugin = Plugin
    monkeypatch.setitem(sys.modules, "broken_plugin", broken)
    monkeypatch.setitem(plugins.BUILTIN, "broken", plugins.Info("Kaputt", "", "broken_plugin:Plugin"))
    monkeypatch.setitem(plugins.BUILTIN, "gone", plugins.Info("Weg", "", "gibt_es_nicht:Plugin"))
    for name, text in (("broken", "geht nicht"), ("gone", "gibt_es_nicht")):
        r = web.post(f"/api/plugins/{name}", json={"on": True})
        assert r.status_code == 400 and text in r.json()["error"]
    assert web.post("/api/plugins/unbekannt", json={"on": True}).status_code == 400
    assert web.get("/api/state").status_code == 200


def test_plugin_pages_need_the_plugin_to_run(web):
    assert web.get("/plugins/songs/").status_code == 404


# ---------------------------------------------------------------- Zuhörer
@pytest.fixture
def audience(web):
    r = web.post("/api/plugins/audience", json={"on": True, "options": {"port": 0, "host": "127.0.0.1"}})
    assert r.status_code == 200, r.text
    info = r.json()["info"]
    yield info["links"][0]["url"].rstrip("/"), info
    web.post("/api/plugins/audience", json={"on": False})


def test_listener_reads_and_hears(ctl, audience, tmp_path):
    url, info = audience
    assert info["qr"].startswith("data:image/svg+xml")
    play(ctl, tmp_path, translate=["es"], speak={"en": "none"})
    import json
    text = json.loads(fetch(f"{url}/text?lang=en")[1])
    assert [x["text"] for x in text["lines"]] == ["en:Das ist gut.", "en:Wir fahren heute los."]
    assert text["languages"] == ["de", "en", "es"] and text["spoken"] == ["en"]
    status, wav = fetch(url + text["lines"][0]["audio"])
    assert status == 200 and wav[:4] == b"RIFF"
    assert [x["text"] for x in json.loads(fetch(f"{url}/text?lang=de")[1])["lines"]][0] == "Das ist gut."


def test_has_no_control_routes(audience):
    url, _ = audience
    for path in ("/api/state", "/api/start", "/api/glossary", "/api/export?format=txt", "/plugins/songs/", "/ws/../api/state"):
        assert fetch(url + path)[0] == 404
    request = urllib.request.Request(url + "/text", data=b"x", method="POST")
    with pytest.raises(urllib.error.HTTPError) as e:
        urllib.request.urlopen(request)
    assert e.value.code == 405


def test_off_means_off(web):
    r = web.post("/api/plugins/audience", json={"on": True, "options": {"port": 0, "host": "127.0.0.1"}})
    url = r.json()["info"]["links"][0]["url"]
    assert fetch(url)[0] == 200
    web.post("/api/plugins/audience", json={"on": False})
    with pytest.raises(urllib.error.URLError):
        urllib.request.urlopen(url, timeout=2)


def test_operator_stays_on_localhost_with_audience_on(web, audience):
    assert web.get("/api/state", headers={"host": "192.168.1.5:8765"}).status_code == 403


def test_only_last_sentences_keep_their_sound(ctl, audience):
    from livetranslate.session import Event
    url, _ = audience
    for i in range(60):
        for cb in ctl._subscribers:
            cb(Event("audio", {"line": i, "lang": "en", "rate": 100, "audio": np.zeros(10, np.float32)}))
    assert fetch(f"{url}/audio/0-en.wav")[0] == 404
    assert fetch(f"{url}/audio/59-en.wav")[0] == 200


# ---------------------------------------------------------------- Songs auf der Bedienseite
SONG = "Titel: Test\n\nDas ist gut\nWir fahren heute los\n\nLight of the world\nyou stepped down"


def test_songs_are_stored_and_shown(web, ctl, tmp_path, monkeypatch):
    from livetranslate.plugins import songs
    monkeypatch.setattr(songs, "load_decoder", lambda device: lambda audio: [])
    monkeypatch.setattr(songs, "LISTEN", False)
    assert web.post("/api/plugins/songs", json={"on": True}).status_code == 200
    r = web.put("/plugins/songs/api/songs", json=[SONG])
    assert r.status_code == 200 and r.json()["songs"][0]["title"] == "Test"
    assert web.post("/plugins/songs/api/select", json={"song": 0}).status_code == 200
    s = web.get("/plugins/songs/api/state").json()
    assert s["song"]["stanzas"][1] == {"name": "", "lang": "en", "lines": ["Light of the world", "you stepped down"]}
    assert s["line"] == 0 and ctl.hold is True
    assert web.post("/plugins/songs/api/move", json={"lines": 3}).json()["line"] == 3
    assert web.post("/plugins/songs/api/auto", json={"on": False}).json()["auto"] is False
    assert web.post("/plugins/songs/api/select", json={"song": 7}).status_code == 400
    assert web.post("/plugins/songs/api/select", json={"song": None}).status_code == 200
    assert ctl.hold is False
    web.post("/api/plugins/songs", json={"on": False})
    web.post("/api/plugins/songs", json={"on": True})
    assert web.get("/plugins/songs/api/state").json()["songs"][0]["title"] == "Test"
    web.post("/api/plugins/songs", json={"on": False})


def test_songs_follow_the_sound_and_keep_the_transcript(web, ctl, tmp_path, monkeypatch):
    """Gesang bewegt die Zeile; die Mitschrift bekommt solange Stille, ihr bisheriger Text bleibt."""
    import time

    from livetranslate.asr.seek_stream import TimedWord
    from livetranslate.plugins import songs
    monkeypatch.setattr(songs, "LISTEN", False)
    text = "Das ist gut Wir fahren heute los Light of".split()
    monkeypatch.setattr(songs, "load_decoder", lambda device: lambda audio: [
        TimedWord(w, i * 0.3, i * 0.3 + 0.2) for i, w in enumerate(text[:int(len(audio) / 16000 * 2)])])
    assert web.post("/api/plugins/songs", json={"on": True}).status_code == 200
    web.put("/plugins/songs/api/songs", json=[SONG])
    web.post("/plugins/songs/api/select", json={"song": 0})
    play(ctl, tmp_path)
    end = time.monotonic() + 5
    while time.monotonic() < end and web.get("/plugins/songs/api/state").json()["line"] < 1:
        time.sleep(0.02)
    assert web.get("/plugins/songs/api/state").json()["line"] >= 1
    assert max(np.abs(x).max() for x in ctl.factory.streamers[0].heard if len(x)) == 0


def test_listening_without_a_recording_leaves_the_transcript_alone(ctl, tmp_path, monkeypatch):
    from livetranslate import session
    play(ctl, tmp_path)
    before = ctl.snapshot()["lines"]
    opened, heard = [], []

    class Mic:
        alive = True

        def __init__(self, callback, device=None):
            self.callback = callback
            opened.append(device)

        def start(self): self.callback(np.full(16000, 0.1, np.float32), False)
        def stop(self): pass
    monkeypatch.setattr(session, "Microphone", Mic)
    ctl.tap(heard.append)
    ctl.listen(True, 3)
    import time
    end = time.monotonic() + 5
    while not heard and time.monotonic() < end:
        time.sleep(0.01)
    assert heard and opened == [3] and not ctl.running
    assert ctl.snapshot()["lines"] == before
    play(ctl, tmp_path)                             # Aufnahme verdrängt das Mithören …
    end = time.monotonic() + 5
    while len(opened) < 2 and time.monotonic() < end:
        time.sleep(0.01)
    assert opened == [3, 3]                         # … und danach geht es weiter
    ctl.listen(False)


def test_one_failed_window_does_not_end_the_listening():
    from livetranslate.plugins.songs import Listener
    calls, heard, failed = [], [], []

    def decode(audio):
        calls.append(1)
        if len(calls) in (1, 2):
            raise RuntimeError("kurz weg")
        return []
    x = Listener(lambda: decode, heard.append, failed.append, lambda t: None)
    x.active = True
    x.start()
    import time
    for _ in range(4):
        n = len(calls)
        x.feed(np.zeros(16000, np.float32))
        end = time.monotonic() + 5
        while len(calls) == n and time.monotonic() < end:
            time.sleep(0.005)
    assert len(calls) == 4 and not failed and x.is_alive()
    calls.clear()
    x.stop()


def test_listening_that_keeps_failing_is_reported():
    from livetranslate.plugins.songs import Listener

    def decode(audio):
        raise RuntimeError("Grafikkarte weg")
    failed = []
    x = Listener(lambda: decode, lambda w: None, failed.append, lambda t: None)
    x.active = True
    x.start()
    import time
    end = time.monotonic() + 5
    while not failed and time.monotonic() < end:
        x.feed(np.zeros(16000, np.float32))
        time.sleep(0.005)
    assert failed == ["RuntimeError: Grafikkarte weg"]


def test_flood_of_idle_connections_leaves_room_for_others(audience, monkeypatch):
    import socket
    import time

    from livetranslate.plugins import audience as module
    port = int(audience[0].rsplit(":", 1)[1])
    idle = [socket.create_connection(("127.0.0.1", port)) for _ in range(module.PER_ADDRESS + 30)]
    time.sleep(0.5)
    closed = 0
    for s in idle:
        s.setblocking(False)
        try:
            closed += s.recv(1) == b""
        except BlockingIOError:
            pass
        except ConnectionResetError:
            closed += 1
    assert closed == 30
    for s in idle:
        s.close()
    time.sleep(0.3)
    assert fetch(audience[0] + "/text")[0] == 200
