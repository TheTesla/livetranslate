import os
import subprocess
import sys
import textwrap

import numpy as np
import pytest
import soundfile as sf
from fakes import FakeFactory

from livetranslate import project
from livetranslate.glossary import Glossary
from livetranslate.session import Session, Settings


@pytest.fixture(autouse=True)
def folder(tmp_path, monkeypatch):
    monkeypatch.setenv("LIVETRANSLATE_PROJECTS", str(tmp_path / "p"))
    return tmp_path / "p"


def record(tmp_path, seconds=8, **options):
    path = tmp_path / "ton.wav"
    sf.write(path, 0.5 * np.sin(np.arange(int(seconds * 16000)) / 20).astype(np.float32), 16000, subtype="FLOAT")
    warned = []
    r = project.Recorder("Tag der Energie", warn=warned.append, **options)
    s = Session(Settings(source=str(path), speed=50, translate=["es"], speak={"en": "none"}), Glossary(), FakeFactory())
    r.attach(s)
    s.start()
    assert s.join(20)
    return r, s, warned


def test_project_holds_sound_text_translation_and_speech(tmp_path, folder):
    r, s, warned = record(tmp_path)
    assert r.folder.parent == folder / "Tag der Energie" and warned == []
    assert sorted(p.name for p in r.folder.iterdir()) == [
        "en.flac", "en.srt", "en.txt", "es.srt", "es.txt", "original.flac", "original.srt", "original.txt"]
    assert (r.folder / "original.txt").read_text(encoding="utf-8") == "Das ist gut.\nWir fahren heute los.\n"
    assert (r.folder / "es.txt").read_text(encoding="utf-8") == "es:Das ist gut.\nes:Wir fahren heute los.\n"
    assert (r.folder / "original.srt").read_text(encoding="utf-8").startswith("1\n00:00:00,000 --> 00:00:0")
    sound, rate = sf.read(r.folder / "original.flac")
    wanted, _ = sf.read(tmp_path / "ton.wav")
    assert rate == 16000 and len(sound) == len(wanted) and np.abs(sound - wanted).max() < 1e-4


def test_speech_starts_where_the_sentence_was_said(tmp_path):
    r, s, _ = record(tmp_path)
    sound, rate = sf.read(r.folder / "en.flac")
    start = int(s.lines[1].start * rate)
    assert start > len("en:Das ist gut.")
    assert np.abs(sound[start - 5:start]).max() == 0 and sound[start + 1] > 0.05


@pytest.mark.parametrize("save,files", [
    (["audio"], ["original.flac"]), (["text"], ["original.srt", "original.txt"]),
    (["translations"], ["en.srt", "en.txt", "es.srt", "es.txt"]), (["speech"], ["en.flac"])])
def test_only_the_chosen_parts_are_saved(tmp_path, save, files):
    r, *_ = record(tmp_path, save=save)
    assert sorted(p.name for p in r.folder.iterdir()) == files


def test_every_recording_gets_its_own_folder(tmp_path):
    a, b = record(tmp_path)[0], record(tmp_path)[0]
    assert a.folder != b.folder and a.folder.parent == b.folder.parent
    assert project.names() == ["Tag der Energie"]


@pytest.mark.parametrize("name,safe", [("../../etc/passwd", ".._.._etc_passwd"), ("a:b?", "a_b_"), (" Gebet. ", "Gebet"),
                                       ("CON", "CON_"), ("Ä ö/ß", "Ä ö_ß")])
def test_name_never_leaves_the_folder(name, safe, folder):
    path = project.Recorder(name, warn=print).folder
    assert path.parent.parent == folder and path.parent.name == safe


@pytest.mark.parametrize("name", ["", "  ", "..", "."])
def test_empty_name_is_refused(name):
    with pytest.raises(ValueError, match="Projekt"):
        project.Recorder(name, warn=print)


def test_unknown_part_is_refused():
    with pytest.raises(ValueError, match="audio, text"):
        project.Recorder("x", save=["alles"], warn=print)


def test_full_disk_warns_once_and_the_rest_goes_on(tmp_path, monkeypatch):
    def full(*a):
        raise OSError("Kein Platz")
    monkeypatch.setattr(project, "_replace", full)
    r, s, warned = record(tmp_path)
    assert len(s.lines) == 2 and len(warned) == 1 and "Kein Platz" in warned[0]
    assert len(sf.read(r.folder / "original.flac")[0]) == 8 * 16000


def test_crash_keeps_the_sound_so_far(folder):
    code = textwrap.dedent("""
        import numpy as np, sys, time
        from livetranslate.project import Recorder
        r = Recorder("x", warn=print)
        for _ in range(60): r.sound(0.3 * np.random.default_rng(1).normal(size=16000).astype(np.float32))
        print(r.folder, flush=True); time.sleep(30)""")
    p = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True, env={**os.environ, "PYTHONPATH": os.getcwd()})
    path = p.stdout.readline().strip()
    p.kill()
    p.wait()
    with sf.SoundFile(path + "/original.wav") as f:
        assert len(f.read(60 * 16000)) >= 55 * 16000
