"""What importing and launching the package pulls in, checked in a fresh interpreter.

A subprocess, because the test process has already imported most of the package, and because the
fixture in conftest.py that blocks sounddevice and faster_whisper does not reach a new interpreter:
an eager import that crept back in would show up here.
"""
import os
import site
import subprocess
import sys

import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run_python(*args, env=None):
    return subprocess.run(
        [sys.executable, *args], cwd=REPO_ROOT, capture_output=True, text=True, timeout=120, env=env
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


# ---------------------------------------------------------------- the test session's own environment

def test_a_child_interpreter_looks_for_per_user_packages_where_this_one_does():
    # conftest.py points APPDATA at a throwaway folder, and on Windows that alone would move the
    # child's per-user site-packages there: every test above would fail on numpy or PyQt6 where the
    # dependencies were installed with `pip install --user`.
    result = run_python("-c", "import os, site; print(os.environ.get('PYTHONUSERBASE')); print(site.getuserbase())")

    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == [site.getuserbase(), site.getuserbase()]


def test_the_throwaway_profile_of_a_test_session_is_removed_when_it_ends(tmp_path):
    # What a pytest run does on start-up: import conftest.py, then the package, which creates its
    # settings folder inside the profile.
    code = (
        "import sys\n"
        "sys.path.insert(0, 'tests')\n"
        "import conftest\n"
        "import livesubs.settings\n"
        "print(conftest._PROFILE)\n"
        "print(livesubs.settings.SETTINGS_PATH)\n"
    )
    temp = str(tmp_path)
    result = run_python("-c", code, env=dict(os.environ, TMPDIR=temp, TEMP=temp, TMP=temp))

    assert result.returncode == 0, result.stderr
    profile, settings_path = result.stdout.splitlines()
    assert os.path.dirname(profile) == temp and os.path.basename(profile).startswith("livesubs-tests-")
    if sys.platform != "darwin":  # on macOS the settings folder is always in ~/Library
        assert os.path.dirname(os.path.dirname(settings_path)) == profile  # it was in use, not just made
    assert os.listdir(temp) == []


def test_a_test_that_hangs_gets_the_stack_of_every_thread_printed(pytestconfig):
    # faulthandler_timeout in pyproject.toml. Without it a test stuck in a join() or on a queue shows
    # nothing at all, here or in the CI log, until somebody kills the run.
    assert 0 < float(pytestconfig.getini("faulthandler_timeout") or 0) <= 120
