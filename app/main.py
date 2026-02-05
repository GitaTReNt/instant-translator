import sys
import argparse
from PyQt6.QtWidgets import QApplication
from ui import MainWindow

def main():
    parser = argparse.ArgumentParser(description="GuiLiveSubs")
    parser.add_argument(
        "--mode",
        choices=["default", "local", "cloud"],
        default="default",
        help="Startup mode: default (saved settings), local (LibreTranslate app mode), cloud (DeepL mode).",
    )
    args, qt_args = parser.parse_known_args(sys.argv[1:])

    app = QApplication([sys.argv[0]] + qt_args)
    app.setApplicationName("GuiLiveSubs")
    startup_mode = None if args.mode == "default" else args.mode
    w = MainWindow(startup_mode=startup_mode)
    w.show()
    sys.exit(app.exec())

if __name__ == "__main__":
    main()
