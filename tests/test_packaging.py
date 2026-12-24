"""What importing and launching the package pulls in, checked in a fresh interpreter.

A subprocess, because the test process has already imported most of the package, and because the
fixture in conftest.py that blocks sounddevice and faster_whisper does not reach a new interpreter:
an eager import that crept back in would show up here.
"""
import os
import subprocess
import sys

import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run_python(*args):
    return subprocess.run(
        [sys.executable, *args], cwd=REPO_ROOT, capture_output=True, text=True, timeout=120
    )


def loaded_after_importing(module, *unwanted):
    """Which of the `unwanted` top-level packages are in sys.modules once `module` has been imported."""
    code = (
        "import sys\n"
        f"import {module}\n"
        f"print(sorted(name for name in {unwanted!r} if name in sys.modules))\n"
    )
    result = run_python("-c", code)
    assert result.returncode == 0, result.stderr
    return result.stdout.strip()


def test_the_engine_and_the_bench_import_without_audio_model_or_gui_libraries():
    assert loaded_after_importing("livesubs.engine", "sounddevice", "faster_whisper", "av", "PyQt6") == "[]"
    assert loaded_after_importing("livesubs.bench", "sounddevice", "faster_whisper", "av", "PyQt6") == "[]"


def test_the_window_imports_without_opening_audio_or_loading_the_model_library():
    pytest.importorskip("PyQt6.QtWidgets", reason="PyQt6 is not installed", exc_type=ImportError)

    assert loaded_after_importing("livesubs.ui", "sounddevice", "faster_whisper", "av") == "[]"


def test_python_m_livesubs_help_prints_the_usage_and_exits_cleanly():
    pytest.importorskip("PyQt6.QtWidgets", reason="PyQt6 is not installed", exc_type=ImportError)

    result = run_python("-m", "livesubs", "--help")

    assert result.returncode == 0, result.stderr
    assert result.stdout.startswith("usage: livesubs")
    assert "--mode" in result.stdout and "--debug" in result.stdout


def test_python_m_livesubs_bench_help_prints_the_usage_and_exits_cleanly():
    # No importorskip: the bench must run on a machine without PyQt6.
    result = run_python("-m", "livesubs.bench", "--help")

    assert result.returncode == 0, result.stderr
    assert result.stdout.startswith("usage: livesubs-bench")
    assert "--script" in result.stdout and "--realtime" in result.stdout
