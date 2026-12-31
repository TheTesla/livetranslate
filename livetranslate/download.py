"""Modelle von Hugging Face laden, immer in einer festen Fassung, mit Fortschritt für die Oberfläche."""
from __future__ import annotations

import threading
import time
from contextlib import contextmanager

EVERY_S = 1.0
LOADING = "lädt Modell"         # so heißt ein Thread, solange er in report_to() steckt
_here = threading.local()


@contextmanager
def report_to(callback):
    """Innerhalb des Blocks meldet dieser Thread Downloads als Text an callback."""
    thread = threading.current_thread()
    name, thread.name, _here.callback = thread.name, LOADING, callback
    try:
        yield
    finally:
        thread.name, _here.callback = name, None


def _bar(name: str):
    from tqdm.auto import tqdm
    callback = getattr(_here, "callback", None)

    class Bar(tqdm):
        said = 0.0
        monitor_interval = 0    # kein Überwachungs-Thread: Er hielte callback und damit die Aufnahme für immer fest

        def update(self, n=1):
            shown = super().update(n)
            now = time.monotonic()
            if callback and self.unit == "B" and self.total and (now - self.said >= EVERY_S or self.n >= self.total):
                self.said = now
                big = self.total >= 1e9
                size, unit = (1e9, "GB") if big else (1e6, "MB")
                done, total = (f"{x / size:.{1 if big else 0}f}".replace(".", ",") for x in (self.n, self.total))
                callback(f"Lade {name} herunter: {done} von {total} {unit} ({100 * self.n // self.total} %)")
            return shown
    return Bar


def _get(function: str, repo: str, *args, **options) -> str:
    import huggingface_hub
    name = repo.split("/")[-1]
    try:
        return getattr(huggingface_hub, function)(repo, *args, tqdm_class=_bar(name), **options)
    except Exception as e:
        raise RuntimeError(f"{name} ließ sich nicht herunterladen. Gibt es eine Internetverbindung und genug freien "
                           f"Speicher? ({type(e).__name__}: {e})") from e


def file(repo: str, filename: str, revision: str, **options) -> str:
    return _get("hf_hub_download", repo, filename, revision=revision, **options)


def folder(repo: str, revision: str, patterns: list[str]) -> str:
    return _get("snapshot_download", repo, revision=revision, allow_patterns=patterns)
