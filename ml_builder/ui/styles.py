"""
Modern professional stylesheet for Aurora ML Builder
This file is kept for backward compatibility. New code should use themes.py
"""

from .themes import get_theme, get_default_theme, get_theme as _get_theme_by_name

# For backward compatibility - use default theme
_default_theme = get_default_theme()
MODERN_STYLESHEET = _default_theme.get_stylesheet()

# Color constants for use in Python code (backward compatibility)
# These use the default dark theme colors for now
# For dynamic theme support, use get_theme() from themes.py
_default_colors = get_default_theme().colors

class Colors:
    """Modern color palette - uses default theme colors for backward compatibility"""
    BACKGROUND_PRIMARY = _default_colors.background_primary
    BACKGROUND_SECONDARY = _default_colors.background_secondary
    BACKGROUND_TERTIARY = _default_colors.background_tertiary
    BORDER_LIGHT = _default_colors.border_light
    BORDER_MEDIUM = _default_colors.border_medium
    TEXT_PRIMARY = _default_colors.text_primary
    TEXT_SECONDARY = _default_colors.text_secondary
    TEXT_DISABLED = _default_colors.text_disabled
    ACCENT_PRIMARY = _default_colors.accent_primary
    ACCENT_SECONDARY = _default_colors.accent_secondary
    ACCENT_HOVER = _default_colors.accent_hover
    NODE_BACKGROUND = _default_colors.node_background
    NODE_BORDER = _default_colors.node_border
    NODE_BORDER_SELECTED = _default_colors.node_border_selected
    NODE_SHADOW = _default_colors.node_shadow
    PORT_INPUT = _default_colors.port_input
    PORT_OUTPUT = _default_colors.port_output
    PORT_HOVER = _default_colors.port_hover
    CONNECTION_NORMAL = _default_colors.connection_normal
    CONNECTION_HOVER = _default_colors.connection_hover
    CONNECTION_ACTIVE = _default_colors.connection_active
    
    # Status Colors
    STATUS_SUCCESS = _default_colors.status_success
    STATUS_ERROR = _default_colors.status_error
    STATUS_WARNING = _default_colors.status_warning
    STATUS_RUNNING = _default_colors.status_running
    
    # Additional Node Colors
    NODE_BACKGROUND_SELECTED = _default_colors.node_background_selected

# Note: The old stylesheet code below is kept for reference but is not used.
# All styling now comes from themes.py

"""
/* Menu Bar */
QMenuBar {
    background-color: #252526;
    color: #cccccc;
    border-bottom: 1px solid #3e3e42;
    padding: 4px;
    font-size: 13px;
}

QMenuBar::item {
    background-color: transparent;
    padding: 6px 12px;
    border-radius: 4px;
}

QMenuBar::item:selected {
    background-color: #2a2d2e;
}

QMenu {
    background-color: #252526;
    color: #cccccc;
    border: 1px solid #3e3e42;
    padding: 4px;
    font-size: 13px;
}

QMenu::item {
    padding: 6px 24px 6px 24px;
    border-radius: 4px;
}

QMenu::item:selected {
    background-color: #094771;
}

QMenu::separator {
    height: 1px;
    background-color: #3e3e42;
    margin: 4px 8px;
}

/* Dock Widgets */
QDockWidget {
    background-color: #252526;
    color: #cccccc;
    titlebar-close-icon: none;
    titlebar-normal-icon: none;
    font-size: 13px;
}

QDockWidget::title {
    background-color: #2d2d30;
    padding: 8px;
    border-bottom: 1px solid #3e3e42;
    font-weight: 600;
    color: #ffffff;
}

QDockWidget::close-button, QDockWidget::float-button {
    background-color: transparent;
    border: none;
    padding: 4px;
    border-radius: 3px;
}

QDockWidget::close-button:hover, QDockWidget::float-button:hover {
    background-color: #3e3e42;
}

/* Tab Widget */
QTabWidget::pane {
    border: 1px solid #3e3e42;
    background-color: #1e1e1e;
    border-radius: 4px;
}

QTabBar::tab {
    background-color: #2d2d30;
    color: #cccccc;
    padding: 10px 20px;
    margin-right: 2px;
    border-top-left-radius: 6px;
    border-top-right-radius: 6px;
    border-bottom: 2px solid transparent;
    font-size: 13px;
    font-weight: 500;
}

QTabBar::close-button {
    background-color: transparent;
    border: none;
    image: none;
}

QTabBar::close-button:hover {
    background-color: #3e3e42;
    border-radius: 4px;
}

QTabBar::tab:hover {
    background-color: #3e3e42;
    color: #ffffff;
}

QTabBar::tab:selected {
    background-color: #1e1e1e;
    color: #4ec9b0;
    border-bottom: 2px solid #4ec9b0;
}

/* Buttons */
QPushButton {
    background-color: #0e639c;
    color: #ffffff;
    border: none;
    padding: 8px 16px;
    border-radius: 4px;
    font-size: 13px;
    font-weight: 500;
    min-height: 28px;
}

QPushButton:hover {
    background-color: #1177bb;
}

QPushButton:pressed {
    background-color: #0a4f74;
}

QPushButton:disabled {
    background-color: #3e3e42;
    color: #6e6e6e;
}

/* Input Fields */
QLineEdit, QSpinBox, QDoubleSpinBox {
    background-color: #3c3c3c;
    color: #cccccc;
    border: 1px solid #5a5a5a;
    padding: 6px 10px;
    border-radius: 4px;
    font-size: 13px;
    selection-background-color: #094771;
    selection-color: #ffffff;
}

QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus {
    border: 1px solid #0e639c;
    background-color: #454545;
}

QComboBox {
    background-color: #3c3c3c;
    color: #cccccc;
    border: 1px solid #5a5a5a;
    padding: 6px 10px;
    border-radius: 4px;
    font-size: 13px;
    min-height: 28px;
}

QComboBox:hover {
    border: 1px solid #5a5a5a;
    background-color: #454545;
}

QComboBox:focus {
    border: 1px solid #0e639c;
}

QComboBox::drop-down {
    border: none;
    width: 24px;
}

QComboBox::down-arrow {
    image: none;
    border-left: 4px solid transparent;
    border-right: 4px solid transparent;
    border-top: 5px solid #cccccc;
    width: 0;
    height: 0;
    margin-right: 8px;
}

QComboBox QAbstractItemView {
    background-color: #252526;
    color: #cccccc;
    border: 1px solid #3e3e42;
    selection-background-color: #094771;
    selection-color: #ffffff;
    padding: 4px;
}

/* Text Edit */
QTextEdit {
    background-color: #3c3c3c;
    color: #cccccc;
    border: 1px solid #5a5a5a;
    border-radius: 4px;
    padding: 6px;
    font-size: 13px;
    selection-background-color: #094771;
    selection-color: #ffffff;
}

QTextEdit:focus {
    border: 1px solid #0e639c;
    background-color: #454545;
}

/* List Widget */
QListWidget {
    background-color: #1e1e1e;
    color: #cccccc;
    border: 1px solid #3e3e42;
    border-radius: 4px;
    font-size: 13px;
    outline: none;
}

QListWidget::item {
    padding: 8px;
    border-radius: 3px;
    border: none;
}

QListWidget::item:hover {
    background-color: #2a2d2e;
}

QListWidget::item:selected {
    background-color: #094771;
    color: #ffffff;
}

/* Tree Widget */
QTreeWidget {
    background-color: #1e1e1e;
    color: #cccccc;
    border: 1px solid #3e3e42;
    border-radius: 4px;
    font-size: 13px;
    outline: none;
    alternate-background-color: #252526;
}

QTreeWidget::item {
    padding: 4px;
    border-radius: 3px;
}

QTreeWidget::item:hover {
    background-color: #2a2d2e;
}

QTreeWidget::item:selected {
    background-color: #094771;
    color: #ffffff;
}

QTreeWidget::branch:has-siblings:!adjoins-item {
    border-image: none;
    border: none;
}

QTreeWidget::branch:has-siblings:adjoins-item {
    border-image: none;
    border: none;
}

QTreeWidget::branch:!has-children:!has-siblings:adjoins-item {
    border-image: none;
    border: none;
}

QHeaderView::section {
    background-color: #2d2d30;
    color: #cccccc;
    padding: 6px;
    border: none;
    border-right: 1px solid #3e3e42;
    border-bottom: 1px solid #3e3e42;
    font-weight: 600;
    font-size: 12px;
}

QHeaderView::section:hover {
    background-color: #3e3e42;
}

/* Table Widget */
QTableWidget {
    background-color: #1e1e1e;
    color: #cccccc;
    border: 1px solid #3e3e42;
    border-radius: 4px;
    font-size: 13px;
    gridline-color: #3e3e42;
    alternate-background-color: #252526;
}

QTableWidget::item {
    padding: 4px;
}

QTableWidget::item:selected {
    background-color: #094771;
    color: #ffffff;
}

QTableView {
    background-color: #1e1e1e;
    color: #cccccc;
    border: 1px solid #3e3e42;
    border-radius: 4px;
    font-size: 13px;
    gridline-color: #3e3e42;
    alternate-background-color: #252526;
    selection-background-color: #094771;
    selection-color: #ffffff;
}

/* Scrollbars */
QScrollBar:vertical {
    background-color: #1e1e1e;
    width: 12px;
    border: none;
    margin: 0;
}

QScrollBar::handle:vertical {
    background-color: #424242;
    min-height: 30px;
    border-radius: 6px;
    margin: 2px;
}

QScrollBar::handle:vertical:hover {
    background-color: #5a5a5a;
}

QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    height: 0px;
}

QScrollBar:horizontal {
    background-color: #1e1e1e;
    height: 12px;
    border: none;
    margin: 0;
}

QScrollBar::handle:horizontal {
    background-color: #424242;
    min-width: 30px;
    border-radius: 6px;
    margin: 2px;
}

QScrollBar::handle:horizontal:hover {
    background-color: #5a5a5a;
}

QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {
    width: 0px;
}

/* Splitter */
QSplitter::handle {
    background-color: #3e3e42;
}

QSplitter::handle:horizontal {
    width: 4px;
}

QSplitter::handle:vertical {
    height: 4px;
}

QSplitter::handle:hover {
    background-color: #4ec9b0;
}

/* Group Box */
QGroupBox {
    border: 1px solid #3e3e42;
    border-radius: 4px;
    margin-top: 12px;
    padding-top: 12px;
    font-size: 13px;
    font-weight: 600;
    color: #cccccc;
}

QGroupBox::title {
    subcontrol-origin: margin;
    subcontrol-position: top left;
    padding: 0 8px;
    background-color: #1e1e1e;
    color: #4ec9b0;
}

/* Labels */
QLabel {
    color: #cccccc;
    font-size: 13px;
}

/* Frame */
QFrame {
    background-color: #252526;
    border: 1px solid #3e3e42;
    border-radius: 4px;
}

/* Widgets */
QWidget {
    background-color: #1e1e1e;
    color: #cccccc;
}

/* Tooltip */
QToolTip {
    background-color: #252526;
    color: #cccccc;
    border: 1px solid #3e3e42;
    padding: 6px;
    border-radius: 4px;
    font-size: 12px;
}
"""

# This old stylesheet is kept for reference only - not used anymore

