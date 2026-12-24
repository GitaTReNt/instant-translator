"""Shared test setup.

The tests need no microphone, display, Whisper model or network access.
"""
import atexit
import os
import shutil
import site
import sys
import tempfile

import pytest
import requests

# settings.py creates its directory when imported. Point it at a throwaway
# location on Linux and Windows. (macOS always uses ~/Library/Application
# Support; there the tests may create an empty GuiLiveSubs folder but never
# write into it.)
_PROFILE = tempfile.mkdtemp(prefix="livesubs-tests-")
atexit.register(shutil.rmtree, _PROFILE, ignore_errors=True)  # or every run leaves one behind
# On Windows, Python also finds the per-user site-packages folder through APPDATA. The interpreters
# some tests start inherit this environment and must still find packages installed with
# `pip install --user`, so they are told where this interpreter looked before APPDATA is changed.
os.environ["PYTHONUSERBASE"] = site.getuserbase()
os.environ["XDG_CONFIG_HOME"] = _PROFILE
os.environ["APPDATA"] = _PROFILE
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture(autouse=True)
def _no_real_audio_or_model(monkeypatch):
    """Importing sounddevice or faster_whisper fails in every test, on every machine, unless the test
    installs a fake: a test that reaches the real ones would pass on a laptop and fail on the CI runner.

    PyAV (av) is left alone: reading a sound file needs no hardware, model or network, and
    tests/test_audio.py runs the real decoder."""
    blocked = {"sounddevice", "faster_whisper"}
    # Their submodules too, where one is loaded already (a test module imported the real library):
    # `import faster_whisper.audio` is answered from sys.modules without a look at the parent.
    for name in blocked | {name for name in sys.modules if name.split(".")[0] in blocked}:
        monkeypatch.setitem(sys.modules, name, None)


class FakeResponse:
    def __init__(self, payload=None, status=200, text=""):
        self._payload = payload
        self.status_code = status
        self.text = text

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code} Error for url: https://example.invalid/", response=self)

    def json(self):
        return self._payload


class FakeSession:
    """Stands in for requests.Session: replays canned outcomes and records calls.

    Each outcome is a FakeResponse to return or an exception to raise.
    """

    def __init__(self, *outcomes):
        self._outcomes = list(outcomes)
        self.calls = []

    def _next(self, method, url, kwargs):
        self.calls.append({"method": method, "url": url, **kwargs})
        if not self._outcomes:
            raise AssertionError(f"unexpected {method} {url}")
        outcome = self._outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    def post(self, url, **kwargs):
        return self._next("POST", url, kwargs)

    def get(self, url, **kwargs):
        return self._next("GET", url, kwargs)


@pytest.fixture
def fake_response():
    return FakeResponse


@pytest.fixture
def fake_session():
    return FakeSession
