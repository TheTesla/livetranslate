"""Ganze Kette mit echten Modellen: gesprochenes Deutsch -> Text -> Englisch -> Stimme.

.venv/bin/python -m pytest tests/test_e2e_real.py -q     (lädt beim ersten Mal etwa 3 GB, braucht espeak-ng)
"""
import shutil
import subprocess

import numpy as np
import pytest
import soundfile as sf

from livetranslate.glossary import Entry, Glossary
from livetranslate.session import Session, Settings

pytestmark = pytest.mark.real_models


@pytest.fixture(scope="module")
def speech_wav(tmp_path_factory):
    if not shutil.which("espeak-ng"):
        pytest.skip("espeak-ng fehlt")
    path = tmp_path_factory.mktemp("e2e") / "s.wav"
    subprocess.run(["espeak-ng", "-v", "de", "-s", "140", "-w", str(path),
                    "Heute sprechen wir über das Wetter. Danach fahren wir mit dem Zug nach Hamburg."], check=True)
    return str(path)


@pytest.mark.parametrize("mode", ["accurate", "rolling"])
def test_speech_to_translated_speech(speech_wav, mode, tmp_path):
    out, audio = tmp_path / "en.wav", []
    s = Session(Settings(mode=mode, source=speech_wav, speed=2, speak={"en": str(out)}),
                Glossary([Entry("Hamburg", (), {"en": "Hamburg City"})]))
    s.subscribe(lambda e: audio.append(e.data) if e.kind in ("audio", "error") else None)
    s.start()
    assert s.join(300)
    assert "wetter" in s.text.lower() and "zug" in s.text.lower()
    english = " ".join(x.translations.get("en", "") for x in s.lines)
    assert "weather" in english and "Hamburg City" in english and "XG" not in english
    data, rate = sf.read(out)
    assert len(data) / rate > 2 and np.abs(data).max() > 0.1 and len(audio) == len(s.lines)
