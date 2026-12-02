"""The floating orb window using PyQt5 QWebEngineView for true desktop transparency.

Separate from Lara for stability. State arrives as JSON objects over stdin.
"""

from __future__ import annotations

import json
import logging
import os
import sys
import threading
from typing import Final

# Ensure Chromium WebEngine transparency flag is set
os.environ["QTWEBENGINE_CHROMIUM_FLAGS"] = "--disable-gpu-compositing --enable-transparent-visuals"

try:
    from PyQt5 import QtCore, QtWidgets, QtWebEngineWidgets
except ImportError:
    import subprocess
    logger.info("Installing PyQt5 and PyQtWebEngine...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "PyQt5", "PyQtWebEngine"])
    from PyQt5 import QtCore, QtWidgets, QtWebEngineWidgets
from lara.core import paths

logger = logging.getLogger(__name__)

# Dimensions for the orb overlay
WIDTH: Final = 500
HEIGHT: Final = 180


class OrbWindow(QtWebEngineWidgets.QWebEngineView):
    update_signal = QtCore.pyqtSignal(dict)

    def __init__(self, page_url: str):
        super().__init__()

        # Window flags: frameless, always-on-top, tool window (no taskbar button), click-through
        self.setWindowFlags(
            QtCore.Qt.FramelessWindowHint
            | QtCore.Qt.WindowStaysOnTopHint
            | QtCore.Qt.Tool
            | QtCore.Qt.WindowTransparentForInput
        )
        self.setAttribute(QtCore.Qt.WA_TranslucentBackground, True)
        self.page().setBackgroundColor(QtCore.Qt.transparent)

        self.resize(WIDTH, HEIGHT)
        self._place()

        self.update_signal.connect(self._handle_update)
        self.load(QtCore.QUrl.fromLocalFile(page_url))

    def _place(self) -> None:
        """Position the orb at bottom-center directly touching the top of the taskbar."""
        desktop = QtWidgets.QApplication.desktop()
        screen = desktop.primaryScreen()
        available_rect = desktop.availableGeometry(screen)

        x = (available_rect.width() - WIDTH) // 2 + available_rect.left()
        taskbar_top = available_rect.top() + available_rect.height()
        y = taskbar_top - HEIGHT
        self.move(x, y)

    @QtCore.pyqtSlot(dict)
    def _handle_update(self, message: dict) -> None:
        if message.get("quit"):
            QtWidgets.QApplication.quit()
            return
        payload = json.dumps(message)
        self.page().runJavaScript(f"if (window.laraUpdate) window.laraUpdate({payload});")


def _stdin_reader(window: OrbWindow) -> None:
    """Read lines from stdin and emit Qt signals to update the UI thread."""
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            message = json.loads(line)
            window.update_signal.emit(message)
            if message.get("quit"):
                break
        except Exception:
            continue
    window.update_signal.emit({"quit": True})


def run() -> int:
    """Launch the PyQt5 QWebEngineView orb window."""
    app = QtWidgets.QApplication(sys.argv)

    page = paths.bundle_dir() / "lara" / "ui" / "orb" / "index.html"
    if not page.is_file():
        print(f"orb page missing: {page}", file=sys.stderr)
        return 1

    window = OrbWindow(str(page.resolve()))
    window.show()

    t = threading.Thread(target=_stdin_reader, args=(window,), daemon=True)
    t.start()

    return app.exec_()


if __name__ == "__main__":
    sys.exit(run())
