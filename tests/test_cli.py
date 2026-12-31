import sys

import numpy as np
import pytest
import soundfile as sf
from fakes import FakeFactory

from livetranslate import cli


@pytest.fixture
def wav(tmp_path):
    sf.write(tmp_path / "a.wav", np.full(8 * 16000, 0.1, np.float32), 16000, subtype="FLOAT")
    return str(tmp_path / "a.wav")


@pytest.fixture(autouse=True)
def fake(monkeypatch, tmp_path):
    monkeypatch.setattr(cli, "ModelFactory", FakeFactory)
    monkeypatch.setenv("LIVETRANSLATE_CONFIG", str(tmp_path / "config"))


def test_live_is_default(wav, capsys):
    assert cli.main(["--file", wav, "--speed", "50"]) == 0
    assert cli.main(["live", "--file", wav, "--speed", "50"]) == 0
    assert capsys.readouterr().out.count("Wir fahren heute los.\n") == 2


def test_out_writes_text_and_translations(wav, tmp_path):
    out = tmp_path / "t.txt"
    assert cli.main(["--file", wav, "--speed", "50", "--translate", "en,es", "--out", str(out), "--srt",
                     str(tmp_path / "t.srt")]) == 0
    assert out.read_text() == "Das ist gut. Wir fahren heute los.\n"
    assert (tmp_path / "t.en.txt").read_text() == "en:Das ist gut.\nen:Wir fahren heute los.\n"
    assert "00:00:00,000 --> 00:00:02,800\nDas ist gut." in (tmp_path / "t.srt").read_text()
    assert "es:Das ist gut." in (tmp_path / "t.es.srt").read_text()


@pytest.mark.parametrize("args, text", [
    (["--rolling", "--fast"], "--fast"), (["--rolling", "--model", "medium"], "cohere"),
    (["--translate", "xx"], "en, es"), (["--speak", "xx"], "xx"), (["--context", "31"], "30"),
    (["--file", "gibtsnicht.wav"], "gibtsnicht.wav")])
def test_bad_option_combination_exits_2(args, text, capsys):
    with pytest.raises(SystemExit) as e:
        cli.main(args)
    assert e.value.code == 2 and text in capsys.readouterr().err


def test_missing_extra_prints_install_command(monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "starlette", None)
    monkeypatch.setitem(sys.modules, "uvicorn", None)
    monkeypatch.delitem(sys.modules, "livetranslate.web.server", raising=False)
    assert cli.main(["web"]) == 2
    err = capsys.readouterr().err
    assert 'pip install "livetranslate[web]"' in err and "Traceback" not in err


def test_failed_session_is_exit_code_1(wav, monkeypatch, capsys):
    class Bad(FakeFactory):
        def streamer(self, settings):
            raise RuntimeError("Keine Grafikkarte gefunden")
    monkeypatch.setattr(cli, "ModelFactory", Bad)
    assert cli.main(["--file", wav]) == 1
    assert "Keine Grafikkarte gefunden" in capsys.readouterr().err


def test_glossary_option(wav, tmp_path, capsys):
    (tmp_path / "g.csv").write_text("Begriff,Hörvarianten,en\nGUT,gut,\n")
    assert cli.main(["--file", wav, "--speed", "50", "--glossary", str(tmp_path / "g.csv")]) == 0
    assert "Das ist GUT. Wir" in capsys.readouterr().out


def test_file_command_uses_the_same_text(wav, tmp_path, monkeypatch, capsys):
    from livetranslate.asr.seek_stream import TimedWord
    monkeypatch.setattr(cli, "transcribe", lambda *a, **k: [
        TimedWord(w, i, i + .5) for i, w in enumerate("Das ist gut. Ja und nein.".split())])
    assert cli.main(["file", wav]) == 0
    assert capsys.readouterr().out == "Das ist gut. Ja und nein.\n"
    assert cli.main(["file", wav, "--srt", str(tmp_path / "x.srt")]) == 0
    assert "Ja und nein." in (tmp_path / "x.srt").read_text()


def test_version(capsys):
    from livetranslate import __version__
    with pytest.raises(SystemExit) as e:
        cli.main(["--version"])
    assert e.value.code == 0 and __version__ in capsys.readouterr().out
