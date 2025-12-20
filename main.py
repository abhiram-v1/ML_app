from __future__ import annotations

import sys

from PySide6.QtWidgets import QApplication

from ml_builder.ui.main_window import MainWindow
from ml_builder.core.config_manager import ConfigManager
from ml_builder.ui.themes import get_theme, get_default_theme


def main() -> int:
    app = QApplication(sys.argv)
    
    # Silently check C++ visualization library (only build if missing, no verbose output)
    # This check is deferred - the library will be checked when actually needed
    # Remove automatic build check to speed up startup
    # Users can manually build if needed, or it will be checked lazily when visualization is used
    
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
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())

