import threading

import numpy as np
import pytest
import soundfile as sf

from livetranslate import audio


def test_wav_44k_stereo_becomes_16k_mono_float32(tmp_path):
    t = np.arange(44100) / 44100
    tone = 0.5 * np.sin(2 * np.pi * 440 * t)
    sf.write(tmp_path / "a.wav", np.stack([tone, tone], 1), 44100, subtype="FLOAT")
    x = audio.load_audio(str(tmp_path / "a.wav"))
    assert x.dtype == np.float32 and x.ndim == 1 and abs(len(x) - 16000) <= 2
    assert abs(np.sqrt(np.mean(x[1000:-1000] ** 2)) - 0.5 / np.sqrt(2)) < 0.01


def test_16k_float_file_is_bit_identical(tmp_path):
    x = np.random.default_rng(0).normal(0, 0.1, 5000).astype(np.float32)
    sf.write(tmp_path / "a.wav", x, 16000, subtype="FLOAT")
    assert np.array_equal(audio.load_audio(str(tmp_path / "a.wav")), x)


def test_file_stream_delivers_every_sample_then_eof(tmp_path):
    x = np.arange(5000, dtype=np.float32) / 5000
    sf.write(tmp_path / "a.wav", x, 16000, subtype="FLOAT")
    got, eof = [], threading.Event()
    s = audio.FileStream(str(tmp_path / "a.wav"), 100, lambda block, status: got.append(block.copy()), eof)
    s.start()
    assert eof.wait(5)
    s.stop()
    assert np.array_equal(np.concatenate(got), x)


def test_missing_file_is_reported_before_start(tmp_path):
    with pytest.raises(ValueError, match="fehlt.wav"):
        audio.FileStream(str(tmp_path / "fehlt.wav"), 1, lambda b, s: None, threading.Event())


def test_devices_mark_defaults(monkeypatch):
    class Sd:
        class default:
            device = (1, 0)

        @staticmethod
        def query_devices():
            return [{"name": "Kopfhörer", "max_input_channels": 0, "max_output_channels": 2},
                    {"name": "Mikro", "max_input_channels": 1, "max_output_channels": 0}]
    monkeypatch.setattr(audio, "_sounddevice", lambda: Sd)
    a, b = audio.devices()
    assert (a.id, a.name, a.outputs, a.default_out, a.default_in) == (0, "Kopfhörer", 2, True, False)
    assert (b.id, b.inputs, b.default_in) == (1, 1, True)


def test_bundled_portaudio_is_used_when_the_system_has_none(monkeypatch):
    import ctypes.util
    import sys
    import types

    from livetranslate import audio
    asked = {}
    monkeypatch.setattr(ctypes.util, "find_library", lambda name: None)
    monkeypatch.setenv("LIVETRANSLATE_PORTAUDIO", "/app/libportaudio.so.2")
    monkeypatch.delitem(sys.modules, "sounddevice", raising=False)

    def fake_import():
        asked["found"], asked["other"] = ctypes.util.find_library("portaudio"), ctypes.util.find_library("x")
        return types.ModuleType("sounddevice")
    monkeypatch.setattr(audio, "_import_sounddevice", fake_import)
    audio._sounddevice()
    assert asked == {"found": "/app/libportaudio.so.2", "other": None}
    assert ctypes.util.find_library("portaudio") is None        # danach wieder wie vorher


def test_missing_portaudio_names_the_package(monkeypatch):
    from livetranslate import audio

    def missing():
        raise OSError("PortAudio library not found")
    monkeypatch.setattr(audio, "_import_sounddevice", missing)
    monkeypatch.delenv("LIVETRANSLATE_PORTAUDIO", raising=False)
    with pytest.raises(RuntimeError, match="libportaudio2"):
        audio._sounddevice()
