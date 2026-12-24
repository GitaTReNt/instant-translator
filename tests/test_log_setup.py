"""Log file setup and the hooks that record uncaught errors."""
import logging
import sys
import threading

import pytest

from livesubs import log_setup


@pytest.fixture
def restore_logging():
    """Put global logging state back the way the test found it."""
    root = logging.getLogger()
    level = root.level
    hooks = (sys.excepthook, threading.excepthook)
    yield
    while log_setup._installed:
        handler = log_setup._installed.pop()
        root.removeHandler(handler)
        handler.close()
    root.setLevel(level)
    sys.excepthook, threading.excepthook = hooks
    logging.getLogger("faster_whisper").setLevel(logging.NOTSET)
    logging.getLogger("urllib3").setLevel(logging.NOTSET)


def read(path):
    for handler in log_setup._installed:
        handler.flush()
    return path.read_text(encoding="utf-8")


def test_records_reach_the_file(tmp_path, restore_logging):
    path = tmp_path / "app.log"

    assert log_setup.setup_logging(path=str(path)) == str(path)
    logging.getLogger("asr_engine").info("Capture started")
    logging.getLogger("asr_engine").debug("too detailed for the default level")

    text = read(path)
    assert "INFO" in text and "asr_engine" in text and "Capture started" in text
    assert "too detailed" not in text


def test_debug_flag_lowers_the_level(tmp_path, restore_logging):
    path = tmp_path / "app.log"

    log_setup.setup_logging(debug=True, path=str(path))
    logging.getLogger("asr_engine").debug("detail")

    assert "detail" in read(path)


def test_calling_twice_does_not_duplicate_lines(tmp_path, restore_logging):
    path = tmp_path / "app.log"

    log_setup.setup_logging(path=str(path))
    log_setup.setup_logging(path=str(path))
    logging.getLogger("ui").info("only once")

    assert read(path).count("only once") == 1


def test_an_unwritable_log_location_falls_back_to_the_console(tmp_path, restore_logging):
    missing_folder = tmp_path / "does-not-exist" / "app.log"

    assert log_setup.setup_logging(path=str(missing_folder)) is None
    logging.getLogger("ui").info("still alive")  # must not raise


def test_noisy_libraries_are_kept_out(tmp_path, restore_logging):
    log_setup.setup_logging(path=str(tmp_path / "app.log"))

    assert logging.getLogger("faster_whisper").getEffectiveLevel() == logging.WARNING
    # urllib3 prints request URLs at DEBUG, and those can contain caption text.
    assert logging.getLogger("urllib3").getEffectiveLevel() == logging.INFO


def test_a_worker_thread_that_dies_leaves_a_traceback_in_the_log(tmp_path, restore_logging):
    path = tmp_path / "app.log"
    log_setup.setup_logging(path=str(path))

    def open_microphone():
        raise OSError("PortAudio: no default input device")

    thread = threading.Thread(target=open_microphone, name="audio-capture")
    thread.start()
    thread.join()

    text = read(path)
    assert "Unhandled error in thread audio-capture" in text
    assert "no default input device" in text
    assert "open_microphone" in text  # the traceback


def test_an_uncaught_main_thread_error_is_logged(tmp_path, restore_logging):
    path = tmp_path / "app.log"
    log_setup.setup_logging(path=str(path))

    try:
        raise ValueError("boom")
    except ValueError:
        sys.excepthook(*sys.exc_info())

    text = read(path)
    assert "CRITICAL" in text and "Unhandled error" in text and "ValueError: boom" in text
