from __future__ import annotations

import sys
import ctypes
import traceback
from pathlib import Path

from PySide6.QtWidgets import QApplication

APP_NAME = "Mielin"
APP_VERSION = "1.0.0"
WINDOWS_APP_ID = "Mielin.Desktop.App"
PACKAGING_SELF_TEST = "--packaging-self-test=xgboost"


def _run_xgboost_packaging_self_test() -> int:
    """Exercise XGBoost inside the frozen app without starting the GUI."""
    try:
        from xgboost import XGBClassifier

        model = XGBClassifier(n_estimators=1, max_depth=1, n_jobs=1, verbosity=0)
        model.fit([[0.0], [1.0], [0.1], [0.9]], [0, 1, 0, 1])
        model.predict([[0.2], [0.8]])
    except Exception:
        report_arg = next(
            (arg for arg in sys.argv if arg.startswith("--self-test-report=")),
            None,
        )
        if report_arg:
            report_path = Path(report_arg.split("=", 1)[1]).expanduser()
            report_path.write_text(traceback.format_exc(), encoding="utf-8")
        return 1
    return 0


def _resource_path(filename: str) -> Path:
    """Resolve a bundled resource both when run from source and when frozen.

    PyInstaller unpacks bundled data files into sys._MEIPASS (the app's
    _internal folder for a one-folder build); fall back to this file's
    directory when running from source.
    """
    base = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
    return base / filename


def _set_windows_app_identity() -> None:
    """Give source and packaged launches a stable Windows taskbar identity."""
    if sys.platform != "win32":
        return
    try:
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(WINDOWS_APP_ID)
    except (AttributeError, OSError):
        pass


def _app_icon_path() -> Path | None:
    """Prefer the multi-resolution Windows icon, falling back to the PNG master."""
    for filename in ("icon.ico", "icon.png"):
        path = _resource_path(filename)
        if path.exists():
            return path
    return None


def _make_splash():
    """Build a minimal splash screen using only PySide6 (no heavy imports)."""
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QColor, QPainter, QPixmap
    from PySide6.QtWidgets import QSplashScreen

    pixmap = QPixmap(420, 240)
    pixmap.fill(QColor("#0A1628"))

    painter = QPainter(pixmap)
    icon_path = _resource_path("icon.png")
    if icon_path.exists():
        icon = QPixmap(str(icon_path)).scaled(
            96, 96,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        painter.drawPixmap((pixmap.width() - icon.width()) // 2, 48, icon)
    painter.setPen(QColor("#E0FBFF"))
    font = painter.font()
    font.setPointSize(12)
    painter.setFont(font)
    painter.drawText(
        pixmap.rect().adjusted(0, 0, 0, -36),
        Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignBottom,
        f"Loading {APP_NAME}...",
    )
    painter.end()

    splash = QSplashScreen(pixmap)
    splash.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint, False)
    return splash


def main(app: QApplication | None = None) -> int:
    _set_windows_app_identity()
    app = app or QApplication.instance() or QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    app.setApplicationVersion(APP_VERSION)
    app.setOrganizationName(APP_NAME)
    icon_path = _app_icon_path()
    if icon_path is not None:
        from PySide6.QtGui import QIcon
        app.setWindowIcon(QIcon(str(icon_path)))

    # Show a splash immediately — the imports below (pandas, sklearn, the
    # node editor) take a couple of seconds, and without visible feedback
    # the app looks hung before the window appears.
    splash = _make_splash()
    splash.show()
    app.processEvents()

    from ml_builder.ui.main_window import MainWindow
    from ml_builder.core.config_manager import ConfigManager
    from ml_builder.ui.themes import get_theme, get_default_theme

    # Check for qtawesome (Material Icons) and initialize silently
    try:
        import qtawesome as qta
        from ml_builder.ui.material_icons import initialize_icons
        initialize_icons()  # Initialize without verbose output
    except ImportError:
        pass  # Silently fall back to default icons

    # Load theme from config and apply stylesheet
    config_manager = ConfigManager()
    theme_name = config_manager.get_theme()
    theme = get_theme(theme_name) or get_default_theme()
    app.setStyleSheet(theme.get_stylesheet())

    window = MainWindow()
    window.setWindowIcon(app.windowIcon())
    window.show()
    splash.finish(window)
    return app.exec()


if __name__ == "__main__":
    if PACKAGING_SELF_TEST in sys.argv:
        raise SystemExit(_run_xgboost_packaging_self_test())
    raise SystemExit(main())
