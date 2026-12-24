"""Shared test setup.

The tests need no microphone, display, Whisper model or network access.
"""
import importlib
import os
import sys
import tempfile
import types

import pytest
import requests

# settings.py creates its directory when imported. Point it at a throwaway
# location on Linux and Windows. (macOS always uses ~/Library/Application
# Support; there the tests may create an empty GuiLiveSubs folder but never
# write into it.)
_PROFILE = tempfile.mkdtemp(prefix="livesubs-tests-")
os.environ["XDG_CONFIG_HOME"] = _PROFILE
os.environ["APPDATA"] = _PROFILE
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


class _Unavailable:
    def __init__(self, *args, **kwargs):
        raise RuntimeError("not available in the test environment")


def _stub_if_unusable(name, **attrs):
    """Let app modules import where an audio/ML dependency cannot load.

    Importing sounddevice starts PortAudio, so it fails with OSError when the
    PortAudio library is missing and with its own PortAudioError when there is
    no audio server to talk to, as on a CI runner. faster-whisper may not be
    installed on a machine that only runs the tests. Neither is exercised
    here: the tests drive the code around them.
    """
    try:
        importlib.import_module(name)
    except Exception:
        module = types.ModuleType(name)
        module.__dict__.update(attrs)
        sys.modules[name] = module


_stub_if_unusable("sounddevice", InputStream=_Unavailable)
_stub_if_unusable("faster_whisper", WhisperModel=_Unavailable)


@pytest.fixture(autouse=True)
def _no_real_audio_or_model(monkeypatch):
    """Importing sounddevice or faster_whisper fails in every test, on every machine, unless the test
    installs a fake: a test that reaches the real ones would pass on a laptop and fail on the CI runner."""
    monkeypatch.setitem(sys.modules, "sounddevice", None)
    monkeypatch.setitem(sys.modules, "faster_whisper", None)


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
