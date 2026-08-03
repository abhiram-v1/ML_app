"""
Material Icons and Symbols integration for PySide6
Uses qtawesome for Material Design icons
"""

try:
    import qtawesome as qta
    QTA_AVAILABLE = True
except ImportError:
    QTA_AVAILABLE = False
    print("Warning: qtawesome not installed. Install with: pip install qtawesome")
    print("Falling back to Unicode symbols.")

# Track if icons have been initialized
_ICONS_INITIALIZED = False

from PySide6.QtWidgets import QLabel
from PySide6.QtCore import Qt
from PySide6.QtGui import QIcon, QPixmap

# Icon name mappings for qtawesome
# qtawesome uses Font Awesome and Material Design icons
ICON_MAPPINGS = {
    # Navigation & UI
    "menu": "mdi.menu",
    "close": "mdi.close",
    "arrow_back": "mdi.arrow-left",
    "arrow_forward": "mdi.arrow-right",
    "expand_more": "mdi.chevron-down",
    "expand_less": "mdi.chevron-up",
    "chevron_right": "mdi.chevron-right",
    "chevron_left": "mdi.chevron-left",
    
    # Actions
    "save": "mdi.content-save",
    "delete": "mdi.delete",
    "edit": "mdi.pencil",
    "code": "mdi.code-tags",
    "add": "mdi.plus",
    "remove": "mdi.minus",
    "refresh": "mdi.refresh",
    "download": "mdi.download",
    "upload": "mdi.upload",
    "settings": "mdi.cog",
    "search": "mdi.magnify",
    "filter": "mdi.filter",
    "more_vert": "mdi.dots-vertical",
    "more_horiz": "mdi.dots-horizontal",
    
    # Data & ML
    "dataset": "mdi.database",
    "data_object": "mdi.code-json",
    "table_chart": "mdi.table",
    "bar_chart": "mdi.chart-bar",
    "show_chart": "mdi.chart-line",
    "insights": "mdi.chart-timeline-variant",
    "analytics": "mdi.google-analytics",
    "model_training": "mdi.brain",
    "psychology": "mdi.psychology",
    "memory": "mdi.memory",
    "speed": "mdi.speedometer",
    
    # Status & Feedback
    "check_circle": "mdi.check-circle",
    "error": "mdi.alert-circle",
    "warning": "mdi.alert",
    "info": "mdi.information",
    "done": "mdi.check",
    "cancel": "mdi.close-circle",
    "check": "mdi.check",
    "radio_button_checked": "mdi.radiobox-marked",
    "radio_button_unchecked": "mdi.radiobox-blank",
    
    # Training Results
    "accuracy": "mdi.target",
    "precision": "mdi.bullseye-arrow",
    "recall": "mdi.reload",
    "f1_score": "mdi.chart-box",
    "confusion_matrix": "mdi.grid",
    "trending_up": "mdi.trending-up",
    "trending_down": "mdi.trending-down",
    "assessment": "mdi.chart-box-outline",
    "analytics": "mdi.chart-timeline-variant",
    
    # Visualization
    "histogram": "mdi.chart-bar",
    "roc_curve": "mdi.chart-roc-curve",
    "pr_curve": "mdi.chart-bell-curve",
    "confusion_matrix": "mdi.grid",
    "residual_plot": "mdi.chart-scatter-plot",
    "prediction_vs_actual": "mdi.chart-line",
    "render_plot": "mdi.view-dashboard",
    "scatter_plot": "mdi.chart-scatter-plot",
    "line_chart": "mdi.chart-line",
    "pie_chart": "mdi.chart-pie",
    "heatmap": "mdi.grid",
    "view_module": "mdi.view-module",
    "view_list": "mdi.view-list",
    
    # Files & Folders
    "folder": "mdi.folder",
    "folder_open": "mdi.folder-open",
    "insert_drive_file": "mdi.file",
    "description": "mdi.file-document",
    "file_download": "mdi.file-download",
    "file_upload": "mdi.file-upload",
    
    # Device
    "computer": "mdi.desktop-classic",
    "memory": "mdi.memory",
    "speed": "mdi.speedometer",
    "storage": "mdi.harddisk",
    "cpu": "mdi.cpu-64-bit",
    "gpu": "mdi.gpu",
    
    # Common operations
    "play_arrow": "mdi.play",
    "pause": "mdi.pause",
    "stop": "mdi.stop",
    "skip_next": "mdi.skip-next",
    "skip_previous": "mdi.skip-previous",
    "fullscreen": "mdi.fullscreen",
    "fullscreen_exit": "mdi.fullscreen-exit",
}


def initialize_icons() -> bool:
    """Initialize qtawesome icons. Should be called after QApplication is created."""
    global _ICONS_INITIALIZED
    if not QTA_AVAILABLE:
        return False
    
    try:
        from PySide6.QtWidgets import QApplication
        if not QApplication.instance():
            return False
        
        # Test if icons work by creating a test icon
        test_icon = qta.icon("mdi.information", color="#cccccc")
        if not test_icon.isNull():
            _ICONS_INITIALIZED = True
            return True
        else:
            print("Warning: qtawesome icons failed to initialize - icons may not display")
            return False
    except Exception as e:
        print(f"Warning: Failed to initialize qtawesome icons: {e}")
        return False


def get_icon_name(icon_key: str) -> str:
    """Get qtawesome icon name from our icon key."""
    return ICON_MAPPINGS.get(icon_key, "mdi.information")


def icon(icon_key: str, color: str = "#cccccc", size: int = 16) -> QIcon:
    """Get QIcon for the specified icon key."""
    if not QTA_AVAILABLE:
        return QIcon()  # Return empty icon if qtawesome not available
    
    # Ensure QApplication exists before creating icons
    from PySide6.QtWidgets import QApplication
    if not QApplication.instance():
        return QIcon()  # Can't create icons without QApplication
    
    icon_name = get_icon_name(icon_key)
    try:
        icon_obj = qta.icon(icon_name, color=color)
        # Verify icon is valid
        if icon_obj.isNull():
            # Try alternative icon name formats
            # Some qtawesome versions use different formats
            alternatives = [
                icon_name.replace("mdi.", "fa5s."),  # Try Font Awesome solid
                icon_name.replace("mdi.", "fa5r."),  # Try Font Awesome regular
                "mdi.information",  # Fallback to info icon
            ]
            for alt_name in alternatives:
                try:
                    alt_icon = qta.icon(alt_name, color=color)
                    if not alt_icon.isNull():
                        return alt_icon
                except Exception:
                    continue
            return QIcon()  # Return empty if all fails
        return icon_obj
    except Exception as e:
        # Fallback to info icon if icon not found
        try:
            fallback = qta.icon("mdi.information", color=color)
            if not fallback.isNull():
                return fallback
        except Exception:
            pass
        return QIcon()  # Return empty icon if all else fails


def icon_label(icon_key: str, size: int = 16, color: str = "#cccccc") -> QLabel:
    """Create a QLabel with Material Icon."""
    if not QTA_AVAILABLE:
        # Fallback to text label
        label = QLabel("●")
        label.setStyleSheet(f"color: {color}; font-size: {size}px;")
        return label
    
    label = QLabel()
    icon_obj = icon(icon_key, color, size)
    pixmap = icon_obj.pixmap(size, size)
    
    # Check if pixmap is valid, if not, use fallback
    if pixmap.isNull():
        # Try to get a valid pixmap with device pixel ratio
        from PySide6.QtWidgets import QApplication
        if QApplication.instance():
            # Try with higher resolution
            pixmap = icon_obj.pixmap(size * 2, size * 2)
            if not pixmap.isNull():
                pixmap = pixmap.scaled(size, size, Qt.KeepAspectRatio, Qt.SmoothTransformation)
            else:
                # Fallback to text symbol
                label.setText("●")
                label.setStyleSheet(f"color: {color}; font-size: {size}px;")
                label.setAlignment(Qt.AlignCenter)
                return label
        else:
            # No QApplication, use text fallback
            label.setText("●")
            label.setStyleSheet(f"color: {color}; font-size: {size}px;")
            label.setAlignment(Qt.AlignCenter)
            return label
    
    label.setPixmap(pixmap)
    label.setAlignment(Qt.AlignCenter)
    return label


def get_icon_char(icon_key: str) -> str:
    """Get icon as character (for text-based usage)."""
    # This is a fallback - qtawesome returns QIcon, not characters
    # But we can use it in buttons with setIcon()
    return ""  # Return empty, use icon() function instead

