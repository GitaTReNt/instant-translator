import argparse
import logging
import platform
import sys

from PyQt6.QtWidgets import QApplication

from livesubs.log_setup import setup_logging
from livesubs.ui import MainWindow

log = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(prog="livesubs", description="GuiLiveSubs")
    parser.add_argument(
        "--mode",
        choices=["default", "local", "cloud"],
        default="default",
        help="Startup mode: default (saved settings), local (LibreTranslate app mode), cloud (DeepL mode).",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Write debug-level detail to the log.",
    )
    args, qt_args = parser.parse_known_args(sys.argv[1:])

    log_file = setup_logging(debug=args.debug)
    log.info(
        "Starting GuiLiveSubs: mode %s, Python %s on %s; log file: %s",
        args.mode, platform.python_version(), platform.platform(), log_file or "none",
    )

    app = QApplication([sys.argv[0]] + qt_args)
    app.setApplicationName("GuiLiveSubs")
    startup_mode = None if args.mode == "default" else args.mode
    w = MainWindow(startup_mode=startup_mode)
    w.show()
    sys.exit(app.exec())

if __name__ == "__main__":
    main()
