from pathlib import Path

from livetranslate import paths


def test_model_dir_env_wins(monkeypatch, tmp_path):
    monkeypatch.setenv("LIVETRANSLATE_MODELS", str(tmp_path / "m"))
    assert paths.model_dir() == tmp_path / "m"


def test_model_dir_uses_folder_of_a_checkout(monkeypatch, tmp_path):
    monkeypatch.delenv("LIVETRANSLATE_MODELS", raising=False)
    monkeypatch.setattr(paths, "REPO", tmp_path)
    monkeypatch.setenv("HOME", "/home/x")
    monkeypatch.setenv("USERPROFILE", "/home/x")
    (tmp_path / "models").mkdir()           # könnte ein fremdes Paket in site-packages sein
    assert paths.model_dir() == Path("/home/x/.cache/livetranslate/models")
    (tmp_path / "pyproject.toml").touch()
    assert paths.model_dir() == tmp_path / "models"


def test_model_dir_falls_back_to_cache(monkeypatch, tmp_path):
    monkeypatch.delenv("LIVETRANSLATE_MODELS", raising=False)
    monkeypatch.setattr(paths, "REPO", tmp_path)
    monkeypatch.setenv("HOME", "/home/x")
    monkeypatch.setenv("USERPROFILE", "/home/x")
    assert paths.model_dir() == Path("/home/x/.cache/livetranslate/models")


def test_source_url_can_point_to_a_fork(monkeypatch):
    monkeypatch.delenv("LIVETRANSLATE_SOURCE_URL", raising=False)
    assert paths.source_url() == "https://github.com/TheTesla/livetranslate"
    monkeypatch.setenv("LIVETRANSLATE_SOURCE_URL", "https://example.org/fork")
    assert paths.source_url() == "https://example.org/fork"
