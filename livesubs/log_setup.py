"""Logging for the app: the console plus a rotating file next to settings.json.

Nothing written through here may contain what was said (caption text) or an
API key. Call sites log error types and HTTP status codes, not exception
messages that embed request URLs.
"""
import logging
import logging.handlers
import os
import sys
import threading

from livesubs.settings import app_support_dir

LOG_FILENAME = "livesubs.log"
_FORMAT = "%(asctime)s %(levelname)-7s %(name)s [%(threadName)s] %(message)s"

log = logging.getLogger(__name__)

# Handlers installed by setup_logging(), so that calling it again replaces
# them instead of adding duplicates.
_installed: list[logging.Handler] = []


def default_log_path() -> str:
    return os.path.join(app_support_dir(), LOG_FILENAME)


def setup_logging(debug: bool = False, path: str | None = None) -> str | None:
    """Route all log records to stderr and to a rotating file.

    Returns the path of the log file, or None when it could not be opened and
    only the console is in use.
    """
    root = logging.getLogger()
    root.setLevel(logging.DEBUG if debug else logging.INFO)
    while _installed:
        handler = _installed.pop()
        root.removeHandler(handler)
        handler.close()

    formatter = logging.Formatter(_FORMAT)
    if sys.stderr is not None:  # None when started without a console (pythonw, packaged app)
        console = logging.StreamHandler()
        console.setFormatter(formatter)
        root.addHandler(console)
        _installed.append(console)

    path = path or default_log_path()
    try:
        file_handler = logging.handlers.RotatingFileHandler(
            path, maxBytes=1_000_000, backupCount=3, encoding="utf-8"
        )
    except OSError as e:
        log.warning("Could not open log file %s (%s); logging to the console only", path, type(e).__name__)
        path = None
    else:
        file_handler.setFormatter(formatter)
        root.addHandler(file_handler)
        _installed.append(file_handler)

    # faster-whisper reports every transcribe call at INFO, which is one line per caption.
    logging.getLogger("faster_whisper").setLevel(logging.DEBUG if debug else logging.WARNING)
    # urllib3's DEBUG lines print request URLs, and MyMemory URLs contain the caption text.
    logging.getLogger("urllib3").setLevel(logging.INFO)

    install_excepthooks()
    return path


def install_excepthooks() -> None:
    """Log errors nothing caught, in the main thread and in worker threads.

    Without this a worker thread that dies (for example because the microphone
    cannot be opened) leaves no trace once the app runs without a console.
    """

    def on_exception(exc_type, exc, tb):
        if issubclass(exc_type, KeyboardInterrupt):
            sys.__excepthook__(exc_type, exc, tb)
            return
        log.critical("Unhandled error", exc_info=(exc_type, exc, tb))

    def on_thread_exception(args):
        if args.exc_type is SystemExit:
            return
        name = args.thread.name if args.thread is not None else "unknown"
        log.error(
            "Unhandled error in thread %s", name,
            exc_info=(args.exc_type, args.exc_value, args.exc_traceback),
        )

    sys.excepthook = on_exception
    threading.excepthook = on_thread_exception
