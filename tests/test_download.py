import huggingface_hub

from livetranslate import download


def fake(monkeypatch, name, steps=(3, 4, 3)):
    calls = []

    def get(repo, *args, tqdm_class=None, **kw):
        calls.append((repo, args, kw))
        with tqdm_class(total=10_000_000_000, unit="B", unit_scale=True, disable=False) as bar:
            for n in steps:
                bar.update(n * 1_000_000_000)
        return "/pfad"
    monkeypatch.setattr(huggingface_hub, name, get)
    return calls


def test_reports_size_and_percent(monkeypatch):
    monkeypatch.setattr(download, "EVERY_S", 0)
    calls, texts = fake(monkeypatch, "hf_hub_download"), []
    with download.report_to(texts.append):
        assert download.file("a/b", "x.gguf", "rev1", local_dir="d") == "/pfad"
    assert calls == [("a/b", ("x.gguf",), {"revision": "rev1", "local_dir": "d"})]
    assert texts[0] == "Lade b herunter: 3,0 von 10,0 GB (30 %)" and texts[-1].endswith("(100 %)")


def test_works_without_a_listener(monkeypatch):
    fake(monkeypatch, "snapshot_download")
    assert download.folder("a/b", "rev", ["*.bin"]) == "/pfad"


def test_no_network_is_explained(monkeypatch):
    def broken(*a, **k):
        raise OSError("Name or service not known")
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", broken)
    try:
        download.file("a/b", "x", "rev")
    except RuntimeError as e:
        assert "Internet" in str(e) and "b" in str(e)
    else:
        raise AssertionError


def test_progress_bar_does_not_keep_the_recording_alive():
    """tqdm startet sonst je Balken einen Thread, der die Aufnahme samt Modell im Grafikspeicher für immer festhält."""
    import gc
    import threading
    import weakref

    class Recording:
        def say(self, text):
            pass
    before = {t for t in threading.enumerate() if t.name == "tqdm_monitor"}
    r = Recording()
    with download.report_to(lambda text, r=r: r.say(text)):
        with download._bar("modell")(total=10, unit="B") as bar:
            bar.update(10)
    alive = weakref.ref(r)
    del r, bar
    gc.collect()
    assert alive() is None
    assert {t for t in threading.enumerate() if t.name == "tqdm_monitor"} == before
