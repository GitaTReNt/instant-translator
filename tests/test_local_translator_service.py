"""Starting, probing and stopping a local LibreTranslate process."""
import shlex
import sys

import pytest
import requests

from livesubs import local_translator_service
from livesubs.local_translator_service import LocalTranslatorService


def python_cmd(code):
    return f"{shlex.quote(sys.executable)} -c {shlex.quote(code)}"


@pytest.fixture
def no_server(monkeypatch):
    def refuse(url, timeout=None):
        raise requests.ConnectionError("connection refused")
    monkeypatch.setattr(local_translator_service.requests, "get", refuse)


@pytest.mark.parametrize("base_url, expected", [
    ("http://127.0.0.1:5000", ("127.0.0.1", 5000)),
    ("http://localhost:5000/", ("localhost", 5000)),
    ("127.0.0.1:8080", ("127.0.0.1", 8080)),
    ("https://translate.example.org", ("translate.example.org", 443)),
    ("http://translate.example.org", ("translate.example.org", 80)),
    ("", ("127.0.0.1", 5000)),
])
def test_host_and_port_come_from_the_configured_url(base_url, expected):
    assert LocalTranslatorService(base_url)._host_port() == expected


def test_default_launch_tries_the_module_then_the_command():
    first, second = LocalTranslatorService("http://127.0.0.1:5001")._build_cmd()

    assert first == [sys.executable, "-m", "libretranslate", "--host", "127.0.0.1", "--port", "5001"]
    assert second == ["libretranslate", "--host", "127.0.0.1", "--port", "5001"]


def test_a_custom_launch_command_replaces_the_defaults():
    service = LocalTranslatorService("http://127.0.0.1:5000", launch_cmd='my-libre --load-only "en,zh"')

    assert service._build_cmd() == [["my-libre", "--load-only", "en,zh"]]


def test_healthcheck_passes_when_languages_endpoint_answers(monkeypatch, fake_response):
    seen = []

    def fake_get(url, timeout=None):
        seen.append(url)
        return fake_response([{"code": "en"}, {"code": "zh"}])

    monkeypatch.setattr(local_translator_service.requests, "get", fake_get)

    assert LocalTranslatorService("http://127.0.0.1:5000/").healthcheck() is True
    assert seen == ["http://127.0.0.1:5000/languages"]


def test_healthcheck_accepts_the_libretranslate_home_page(monkeypatch, fake_response):
    def fake_get(url, timeout=None):
        if url.endswith("/languages"):
            return fake_response(status=404)
        return fake_response(text="<title>LibreTranslate - Free and Open Source</title>")

    monkeypatch.setattr(local_translator_service.requests, "get", fake_get)

    assert LocalTranslatorService("http://127.0.0.1:5000").healthcheck() is True


def test_healthcheck_fails_quietly_when_nothing_is_listening(no_server):
    assert LocalTranslatorService("http://127.0.0.1:5000").healthcheck() is False


def test_start_reports_a_missing_program(no_server):
    service = LocalTranslatorService("http://127.0.0.1:5000", launch_cmd="definitely-not-a-real-program-xyz --x")

    ok, message = service.start()

    assert ok is False
    assert "definitely-not-a-real-program-xyz" in message
    assert not service.is_running()


def test_start_and_stop_a_process_the_app_launched(no_server):
    service = LocalTranslatorService("http://127.0.0.1:5000", launch_cmd=python_cmd("import time; time.sleep(60)"))

    assert service.start() == (True, "started")
    try:
        assert service.is_running()
        assert service.start() == (True, "already-started")
        process = service.proc
    finally:
        service.stop()

    assert process.poll() is not None  # really gone
    assert not service.is_running()


def test_ensure_running_gives_up_when_the_process_dies_during_startup(no_server):
    service = LocalTranslatorService(
        "http://127.0.0.1:5000", launch_cmd=python_cmd("raise SystemExit(3)"), startup_timeout_sec=20,
    )

    ok, message = service.ensure_running()

    assert ok is False
    assert message  # a user-facing explanation
    service.stop()


def test_ensure_running_does_not_launch_anything_when_a_server_already_answers(monkeypatch, fake_response):
    monkeypatch.setattr(local_translator_service.requests, "get", lambda url, timeout=None: fake_response([]))
    service = LocalTranslatorService("http://127.0.0.1:5000", launch_cmd="definitely-not-a-real-program-xyz")

    assert service.ensure_running() == (True, "service-available")
    assert service.proc is None
