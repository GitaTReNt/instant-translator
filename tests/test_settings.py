"""settings.json loading and saving."""
import json
import logging
import os

import pytest

from livesubs import settings


@pytest.fixture
def settings_file(tmp_path, monkeypatch):
    path = tmp_path / "settings.json"
    monkeypatch.setattr(settings, "SETTINGS_PATH", str(path))
    return path


def test_first_run_gives_the_defaults(settings_file, caplog):
    with caplog.at_level(logging.WARNING, logger="livesubs.settings"):
        loaded = settings.load_settings()

    assert loaded == settings.DEFAULTS
    assert loaded is not settings.DEFAULTS
    assert caplog.text == ""  # a missing file is normal, not worth a warning


def test_saved_values_override_defaults_and_new_defaults_fill_gaps(settings_file):
    settings_file.write_text(json.dumps({"target_lang": "JA", "max_lines": 3}), encoding="utf-8")

    loaded = settings.load_settings()

    assert loaded["target_lang"] == "JA"
    assert loaded["max_lines"] == 3
    assert loaded["model_name"] == settings.DEFAULTS["model_name"]


@pytest.mark.parametrize("content", ["{not json", "[1, 2, 3]", ""])
def test_an_unreadable_file_falls_back_to_defaults_with_a_warning(settings_file, caplog, content):
    settings_file.write_text(content, encoding="utf-8")

    with caplog.at_level(logging.WARNING, logger="livesubs.settings"):
        loaded = settings.load_settings()

    assert loaded == settings.DEFAULTS
    assert "using default settings" in caplog.text


def test_save_then_load_round_trips_including_non_ascii(settings_file):
    saved = settings.save_settings({"save_txt_path": "/tmp/字幕.txt", "save_txt": True})

    assert settings.load_settings() == saved
    assert saved["save_txt_path"] == "/tmp/字幕.txt"
    assert "字幕" in settings_file.read_text(encoding="utf-8")  # stored readable, not \\u-escaped


def test_the_defaults_a_fresh_install_runs_with():
    # The combination that used to produce no captions at all; see test_captions.py.
    assert settings.DEFAULTS["low_power_mode"] is True
    assert settings.DEFAULTS["word_timestamps"] is False


def test_the_settings_file_keeps_its_name_and_its_folder():
    # Renaming the package must not move anyone's saved settings.
    assert settings.APP_NAME == "GuiLiveSubs"
    assert os.path.basename(settings.SETTINGS_PATH) == "settings.json"
    assert os.path.basename(os.path.dirname(settings.SETTINGS_PATH)) == "GuiLiveSubs"
