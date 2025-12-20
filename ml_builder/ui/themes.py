"""
Theme system for Aurora ML Builder with multiple theme options.
"""

from dataclasses import dataclass
from typing import Dict, Optional


@dataclass
class ThemeColors:
    """Color palette for a theme."""
    # Backgrounds
    background_primary: str
    background_secondary: str
    background_tertiary: str
    background_hover: str
    
    # Borders
    border_light: str
    border_medium: str
    border_focus: str
    
    # Text
    text_primary: str
    text_secondary: str
    text_disabled: str
    text_inverse: str
    
    # Accent colors
    accent_primary: str
    accent_secondary: str
    accent_hover: str
    accent_active: str
    
    # Node colors
    node_background: str
    node_background_selected: str
    node_border: str
    node_border_selected: str
    node_shadow: str
    
    # Port colors
    port_input: str
    port_output: str
    port_hover: str
    
    # Connection colors
    connection_normal: str
    connection_hover: str
    connection_active: str
    
    # Status colors
    status_success: str
    status_error: str
    status_warning: str
    status_running: str
    
    # UI element colors
    button_background: str
    button_hover: str
    button_pressed: str
    button_disabled: str
    
    input_background: str
    input_border: str
    input_focus: str


class Theme:
    """A complete theme definition."""
    
    def __init__(self, name: str, display_name: str, colors: ThemeColors, stylesheet: str):
        self.name = name
        self.display_name = display_name
        self.colors = colors
        self.stylesheet = stylesheet
    
    def get_stylesheet(self) -> str:
        """Get the complete stylesheet for this theme."""
        return self.stylesheet


# Dark Theme (Enhanced)
DARK_THEME_COLORS = ThemeColors(
    background_primary="#1e1e1e",
    background_secondary="#252526",
    background_tertiary="#2d2d30",
    background_hover="#3e3e42",
    border_light="#3e3e42",
    border_medium="#5a5a5a",
    border_focus="#0e639c",
    text_primary="#e0e0e0",
    text_secondary="#cccccc",
    text_disabled="#6e6e6e",
    text_inverse="#ffffff",
    accent_primary="#4ec9b0",
    accent_secondary="#0e639c",
    accent_hover="#1177bb",
    accent_active="#094771",
    node_background="#2a2d2e",
    node_background_selected="#3a3d4e",
    node_border="#3e3e42",
    node_border_selected="#4ec9b0",
    node_shadow="rgba(0, 0, 0, 0.4)",
    port_input="#5fb3d3",
    port_output="#fac863",
    port_hover="#ffffff",
    connection_normal="#7a7a7a",
    connection_hover="#4ec9b0",
    connection_active="#fac863",
    status_success="#32CD32",
    status_error="#FF4500",
    status_warning="#FFD700",
    status_running="#FFD700",
    button_background="#0e639c",
    button_hover="#1177bb",
    button_pressed="#0a4f74",
    button_disabled="#3e3e42",
    input_background="#3c3c3c",
    input_border="#5a5a5a",
    input_focus="#0e639c",
)

# Light Theme
LIGHT_THEME_COLORS = ThemeColors(
    background_primary="#ffffff",
    background_secondary="#f5f5f5",
    background_tertiary="#e8e8e8",
    background_hover="#e0e0e0",
    border_light="#d0d0d0",
    border_medium="#b0b0b0",
    border_focus="#0078d4",
    text_primary="#1e1e1e",
    text_secondary="#3e3e3e",
    text_disabled="#9e9e9e",
    text_inverse="#ffffff",
    accent_primary="#0078d4",
    accent_secondary="#005a9e",
    accent_hover="#106ebe",
    accent_active="#004578",
    node_background="#f8f8f8",
    node_background_selected="#e8f4fd",
    node_border="#d0d0d0",
    node_border_selected="#0078d4",
    node_shadow="rgba(0, 0, 0, 0.15)",
    port_input="#0078d4",
    port_output="#ff8c00",
    port_hover="#005a9e",
    connection_normal="#a0a0a0",
    connection_hover="#0078d4",
    connection_active="#ff8c00",
    status_success="#107c10",
    status_error="#d13438",
    status_warning="#ffaa44",
    status_running="#ffaa44",
    button_background="#0078d4",
    button_hover="#106ebe",
    button_pressed="#005a9e",
    button_disabled="#d0d0d0",
    input_background="#ffffff",
    input_border="#d0d0d0",
    input_focus="#0078d4",
)

# High Contrast Theme
HIGH_CONTRAST_THEME_COLORS = ThemeColors(
    background_primary="#000000",
    background_secondary="#1a1a1a",
    background_tertiary="#2a2a2a",
    background_hover="#3a3a3a",
    border_light="#ffffff",
    border_medium="#ffffff",
    border_focus="#ffff00",
    text_primary="#ffffff",
    text_secondary="#ffffff",
    text_disabled="#888888",
    text_inverse="#000000",
    accent_primary="#ffff00",
    accent_secondary="#00ffff",
    accent_hover="#ffff88",
    accent_active="#ffff00",
    node_background="#1a1a1a",
    node_background_selected="#2a2a2a",
    node_border="#ffffff",
    node_border_selected="#ffff00",
    node_shadow="rgba(255, 255, 255, 0.3)",
    port_input="#00ffff",
    port_output="#ffff00",
    port_hover="#ffffff",
    connection_normal="#ffffff",
    connection_hover="#ffff00",
    connection_active="#00ffff",
    status_success="#00ff00",
    status_error="#ff0000",
    status_warning="#ffff00",
    status_running="#ffff00",
    button_background="#ffffff",
    button_hover="#ffff00",
    button_pressed="#ffffff",
    button_disabled="#666666",
    input_background="#000000",
    input_border="#ffffff",
    input_focus="#ffff00",
)


def _generate_stylesheet(colors: ThemeColors) -> str:
    """Generate a complete stylesheet from theme colors."""
    return f"""
/* Modern Professional Theme */
QMainWindow {{
    background-color: {colors.background_primary};
    color: {colors.text_primary};
}}

/* Menu Bar */
QMenuBar {{
    background-color: {colors.background_secondary};
    color: {colors.text_primary};
    border-bottom: 2px solid {colors.border_light};
    padding: 6px;
    font-size: 13px;
    font-weight: 500;
}}

QMenuBar::item {{
    background-color: transparent;
    padding: 8px 14px;
    border-radius: 4px;
    margin: 0 2px;
}}

QMenuBar::item:selected {{
    background-color: {colors.background_hover};
    color: {colors.text_primary};
}}

QMenu {{
    background-color: {colors.background_secondary};
    color: {colors.text_primary};
    border: 2px solid {colors.border_light};
    border-radius: 6px;
    padding: 6px;
    font-size: 13px;
}}

QMenu::item {{
    padding: 8px 28px 8px 28px;
    border-radius: 4px;
    margin: 2px;
}}

QMenu::item:selected {{
    background-color: {colors.accent_active};
    color: {colors.text_inverse};
}}

QMenu::separator {{
    height: 1px;
    background-color: {colors.border_light};
    margin: 6px 12px;
}}

/* Dock Widgets */
QDockWidget {{
    background-color: {colors.background_secondary};
    color: {colors.text_primary};
    titlebar-close-icon: none;
    titlebar-normal-icon: none;
    font-size: 13px;
    border: none;
}}

QDockWidget::title {{
    background-color: {colors.background_tertiary};
    padding: 10px 12px;
    border-bottom: 2px solid {colors.border_light};
    font-weight: 600;
    font-size: 13px;
    color: {colors.text_primary};
    border-top-left-radius: 4px;
    border-top-right-radius: 4px;
}}

QDockWidget::close-button, QDockWidget::float-button {{
    background-color: transparent;
    border: 1px solid transparent;
    padding: 4px 8px;
    border-radius: 4px;
    margin: 2px;
}}

QDockWidget::close-button:hover, QDockWidget::float-button:hover {{
    background-color: {colors.background_hover};
    border-color: {colors.border_medium};
}}

/* Tab Widget */
QTabWidget::pane {{
    border: 2px solid {colors.border_light};
    background-color: {colors.background_primary};
    border-radius: 6px;
    top: -1px;
}}

QTabBar::tab {{
    background-color: {colors.background_tertiary};
    color: {colors.text_secondary};
    padding: 10px 24px;
    margin-right: 3px;
    border-top-left-radius: 6px;
    border-top-right-radius: 6px;
    border: 1px solid transparent;
    border-bottom: none;
    font-size: 13px;
    font-weight: 500;
    min-width: 80px;
}}

QTabBar::tab:hover {{
    background-color: {colors.background_hover};
    color: {colors.text_primary};
    border-color: {colors.border_light};
}}

QTabBar::tab:selected {{
    background-color: {colors.background_primary};
    color: {colors.accent_primary};
    border-color: {colors.border_light};
    border-bottom: 2px solid {colors.accent_primary};
    font-weight: 600;
}}

/* Buttons */
QPushButton {{
    background-color: {colors.button_background};
    color: {colors.text_inverse};
    border: none;
    padding: 10px 20px;
    border-radius: 6px;
    font-size: 13px;
    font-weight: 500;
    min-height: 32px;
}}

QPushButton:hover {{
    background-color: {colors.button_hover};
}}

QPushButton:pressed {{
    background-color: {colors.button_pressed};
    padding-top: 11px;
    padding-bottom: 9px;
}}

QPushButton:disabled {{
    background-color: {colors.button_disabled};
    color: {colors.text_disabled};
}}

/* Input Fields */
QLineEdit, QSpinBox, QDoubleSpinBox {{
    background-color: {colors.input_background};
    color: {colors.text_primary};
    border: 2px solid {colors.input_border};
    padding: 8px 12px;
    border-radius: 6px;
    font-size: 13px;
    selection-background-color: {colors.accent_active};
    selection-color: {colors.text_inverse};
    min-height: 28px;
}}

QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus {{
    border: 2px solid {colors.input_focus};
    background-color: {colors.input_background};
    outline: none;
}}

QComboBox {{
    background-color: {colors.input_background};
    color: {colors.text_primary};
    border: 2px solid {colors.input_border};
    padding: 8px 12px;
    border-radius: 6px;
    font-size: 13px;
    min-height: 32px;
}}

QComboBox:hover {{
    border: 2px solid {colors.border_medium};
    background-color: {colors.input_background};
}}

QComboBox:focus {{
    border: 2px solid {colors.input_focus};
}}

QComboBox::drop-down {{
    border: none;
    width: 28px;
    border-left: 1px solid {colors.border_light};
    border-top-right-radius: 6px;
    border-bottom-right-radius: 6px;
}}

QComboBox::down-arrow {{
    image: none;
    border-left: 5px solid transparent;
    border-right: 5px solid transparent;
    border-top: 6px solid {colors.text_primary};
    width: 0;
    height: 0;
    margin-right: 8px;
}}

QComboBox QAbstractItemView {{
    background-color: {colors.background_secondary};
    color: {colors.text_primary};
    border: 2px solid {colors.border_light};
    border-radius: 6px;
    selection-background-color: {colors.accent_active};
    selection-color: {colors.text_inverse};
    padding: 4px;
}}

/* Text Edit */
QTextEdit {{
    background-color: {colors.input_background};
    color: {colors.text_primary};
    border: 2px solid {colors.input_border};
    border-radius: 6px;
    padding: 8px;
    font-size: 13px;
    selection-background-color: {colors.accent_active};
    selection-color: {colors.text_inverse};
}}

QTextEdit:focus {{
    border: 2px solid {colors.input_focus};
    background-color: {colors.input_background};
    outline: none;
}}

/* List Widget */
QListWidget {{
    background-color: {colors.background_primary};
    color: {colors.text_primary};
    border: 2px solid {colors.border_light};
    border-radius: 6px;
    font-size: 13px;
    outline: none;
    padding: 4px;
}}

QListWidget::item {{
    padding: 10px;
    border-radius: 4px;
    border: none;
    margin: 2px;
}}

QListWidget::item:hover {{
    background-color: {colors.background_hover};
}}

QListWidget::item:selected {{
    background-color: {colors.accent_active};
    color: {colors.text_inverse};
    font-weight: 500;
}}

/* Tree Widget */
QTreeWidget {{
    background-color: {colors.background_primary};
    color: {colors.text_primary};
    border: 2px solid {colors.border_light};
    border-radius: 6px;
    font-size: 13px;
    outline: none;
    alternate-background-color: {colors.background_secondary};
    padding: 4px;
}}

QTreeWidget::item {{
    padding: 6px;
    border-radius: 4px;
    margin: 1px;
}}

QTreeWidget::item:hover {{
    background-color: {colors.background_hover};
}}

QTreeWidget::item:selected {{
    background-color: {colors.accent_active};
    color: {colors.text_inverse};
    font-weight: 500;
}}

QTreeWidget::branch:has-siblings:!adjoins-item {{
    border-image: none;
    border: none;
}}

QTreeWidget::branch:has-siblings:adjoins-item {{
    border-image: none;
    border: none;
}}

QTreeWidget::branch:!has-children:!has-siblings:adjoins-item {{
    border-image: none;
    border: none;
}}

QHeaderView::section {{
    background-color: {colors.background_tertiary};
    color: {colors.text_primary};
    padding: 8px;
    border: none;
    border-right: 1px solid {colors.border_light};
    border-bottom: 2px solid {colors.border_light};
    font-weight: 600;
    font-size: 12px;
}}

QHeaderView::section:hover {{
    background-color: {colors.background_hover};
}}

/* Table Widget */
QTableWidget {{
    background-color: {colors.background_primary};
    color: {colors.text_primary};
    border: 2px solid {colors.border_light};
    border-radius: 6px;
    font-size: 13px;
    gridline-color: {colors.border_light};
    alternate-background-color: {colors.background_secondary};
    padding: 2px;
}}

QTableWidget::item {{
    padding: 6px;
    border: none;
}}

QTableWidget::item:selected {{
    background-color: {colors.accent_active};
    color: {colors.text_inverse};
}}

QTableView {{
    background-color: {colors.background_primary};
    color: {colors.text_primary};
    border: 2px solid {colors.border_light};
    border-radius: 6px;
    font-size: 13px;
    gridline-color: {colors.border_light};
    alternate-background-color: {colors.background_secondary};
    selection-background-color: {colors.accent_active};
    selection-color: {colors.text_inverse};
}}

/* Scrollbars - Slim and subtle like modern browsers */
QScrollBar:vertical {{
    background-color: transparent;
    width: 8px;
    border: none;
    margin: 0;
}}

QScrollBar::handle:vertical {{
    background-color: rgba(128, 128, 128, 0.4);
    min-height: 30px;
    border-radius: 4px;
    margin: 2px 1px;
}}

QScrollBar::handle:vertical:hover {{
    background-color: rgba(128, 128, 128, 0.7);
}}

QScrollBar::handle:vertical:pressed {{
    background-color: rgba(128, 128, 128, 0.9);
}}

QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
    height: 0px;
    background: transparent;
}}

QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{
    background: transparent;
}}

QScrollBar:horizontal {{
    background-color: transparent;
    height: 8px;
    border: none;
    margin: 0;
}}

QScrollBar::handle:horizontal {{
    background-color: rgba(128, 128, 128, 0.4);
    min-width: 30px;
    border-radius: 4px;
    margin: 1px 2px;
}}

QScrollBar::handle:horizontal:hover {{
    background-color: rgba(128, 128, 128, 0.7);
}}

QScrollBar::handle:horizontal:pressed {{
    background-color: rgba(128, 128, 128, 0.9);
}}

QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{
    width: 0px;
    background: transparent;
}}

QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal {{
    background: transparent;
}}

/* Splitter */
QSplitter::handle {{
    background-color: {colors.border_light};
}}

QSplitter::handle:horizontal {{
    width: 4px;
}}

QSplitter::handle:vertical {{
    height: 4px;
}}

QSplitter::handle:hover {{
    background-color: {colors.accent_primary};
}}

/* Group Box */
QGroupBox {{
    border: 2px solid {colors.border_light};
    border-radius: 6px;
    margin-top: 14px;
    padding-top: 14px;
    font-size: 13px;
    font-weight: 600;
    color: {colors.text_primary};
}}

QGroupBox::title {{
    subcontrol-origin: margin;
    subcontrol-position: top left;
    padding: 0 10px;
    background-color: {colors.background_primary};
    color: {colors.accent_primary};
    font-weight: 600;
}}

/* Labels */
QLabel {{
    color: {colors.text_primary};
    font-size: 13px;
}}

/* Frame */
QFrame {{
    background-color: {colors.background_secondary};
    border: 2px solid {colors.border_light};
    border-radius: 6px;
}}

/* Widgets */
QWidget {{
    background-color: {colors.background_primary};
    color: {colors.text_primary};
}}

/* Tooltip */
QToolTip {{
    background-color: {colors.background_tertiary};
    color: {colors.text_primary};
    border: 2px solid {colors.border_light};
    padding: 8px;
    border-radius: 6px;
    font-size: 12px;
}}

/* Checkbox */
QCheckBox {{
    color: {colors.text_primary};
    font-size: 13px;
    spacing: 8px;
}}

QCheckBox::indicator {{
    width: 20px;
    height: 20px;
    border: 2px solid {colors.border_medium};
    border-radius: 4px;
    background-color: {colors.input_background};
}}

QCheckBox::indicator:hover {{
    border-color: {colors.border_focus};
}}

QCheckBox::indicator:checked {{
    background-color: {colors.accent_primary};
    border-color: {colors.accent_primary};
    image: none;
}}

QCheckBox::indicator:checked::after {{
    content: "✓";
    color: {colors.text_inverse};
    font-weight: bold;
}}

/* Progress Bar */
QProgressBar {{
    background-color: {colors.background_tertiary};
    border: 2px solid {colors.border_light};
    border-radius: 6px;
    text-align: center;
    color: {colors.text_primary};
    font-size: 12px;
    height: 24px;
}}

QProgressBar::chunk {{
    background-color: {colors.accent_primary};
    border-radius: 4px;
}}
"""


# Create theme instances
DARK_THEME = Theme("dark", "Dark", DARK_THEME_COLORS, _generate_stylesheet(DARK_THEME_COLORS))
LIGHT_THEME = Theme("light", "Light", LIGHT_THEME_COLORS, _generate_stylesheet(LIGHT_THEME_COLORS))
HIGH_CONTRAST_THEME = Theme("high_contrast", "High Contrast", HIGH_CONTRAST_THEME_COLORS, _generate_stylesheet(HIGH_CONTRAST_THEME_COLORS))

# Theme registry
THEMES: Dict[str, Theme] = {
    "dark": DARK_THEME,
    "light": LIGHT_THEME,
    "high_contrast": HIGH_CONTRAST_THEME,
}


def get_theme(name: str) -> Optional[Theme]:
    """Get a theme by name."""
    return THEMES.get(name)


def get_default_theme() -> Theme:
    """Get the default theme."""
    return DARK_THEME


def list_themes() -> list[str]:
    """List all available theme names."""
    return list(THEMES.keys())
