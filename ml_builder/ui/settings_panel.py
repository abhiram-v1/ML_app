"""
Inline settings panel for Mielin.
Redesigned with modern card-based UI matching the Mielin dark theme.
"""

from __future__ import annotations

import platform
import sys
from pathlib import Path

from PySide6.QtCore import Qt, QSize, Signal, QObject, QEvent
from PySide6.QtGui import QIcon, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

try:
    from PySide6.QtSvgWidgets import QSvgWidget as _QSvgWidget
    _HAS_SVG = True
except ImportError:
    _HAS_SVG = False

try:
    from PySide6 import __version__ as _pyside_version
except ImportError:
    _pyside_version = "unknown"

_ICONS_DIR = Path(__file__).parent / "icons"

from ..core.config_manager import ConfigManager
from .themes import THEMES
from ..core.live_training import get_global_live_training_controller

_APP_VERSION = "1.0.1"


# ── Shared helpers ─────────────────────────────────────────────────────────────

class _WheelBlocker(QObject):
    """Event filter: ignore wheel events on unfocused widgets so they bubble
    up to the parent QScrollArea instead of changing values unexpectedly."""

    def eventFilter(self, obj: QObject, event: QEvent) -> bool:
        if event.type() == QEvent.Type.Wheel and not obj.hasFocus():
            event.ignore()   # mark as unhandled so QScrollArea catches it
            return False     # don't consume — let it propagate up
        return False


class _InfoBox(QFrame):
    """Teal-tinted hint banner with an info icon."""

    def __init__(self, text: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("infoBox")
        row = QHBoxLayout(self)
        row.setContentsMargins(10, 8, 10, 8)
        row.setSpacing(8)

        icon = QLabel("i")
        icon.setObjectName("infoIcon")
        icon.setFixedWidth(14)
        row.addWidget(icon, 0, Qt.AlignTop)

        lbl = QLabel(text)
        lbl.setObjectName("infoText")
        lbl.setWordWrap(True)
        row.addWidget(lbl, 1)


class _SectionCard(QWidget):
    """Settings section rendered as a card with a left teal accent bar."""

    def __init__(self, title: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)

        outer = QHBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        # 3-px accent bar
        bar = QFrame()
        bar.setObjectName("sectionBar")
        bar.setFixedWidth(3)
        outer.addWidget(bar)

        # Card body
        card = QFrame()
        card.setObjectName("settingsCard")
        body = QVBoxLayout(card)
        body.setContentsMargins(18, 14, 18, 16)
        body.setSpacing(10)

        # Title
        title_lbl = QLabel(title)
        title_lbl.setObjectName("sectionTitle")
        body.addWidget(title_lbl)

        # Divider
        div = QFrame()
        div.setObjectName("sectionDivider")
        div.setFrameShape(QFrame.HLine)
        div.setMaximumHeight(1)
        body.addWidget(div)

        # Public content layout
        self.content = QVBoxLayout()
        self.content.setSpacing(10)
        self.content.setContentsMargins(0, 2, 0, 0)
        body.addLayout(self.content)

        outer.addWidget(card)

    def add_row(self, label_text: str, widget: QWidget, label_width: int = 145) -> None:
        """Add a right-aligned label + control row."""
        row = QHBoxLayout()
        row.setSpacing(12)
        row.setContentsMargins(0, 0, 0, 0)
        lbl = QLabel(label_text)
        lbl.setObjectName("rowLabel")
        lbl.setFixedWidth(label_width)
        row.addWidget(lbl)
        row.addWidget(widget)
        row.addStretch()
        self.content.addLayout(row)

    def add_widget(self, widget: QWidget) -> None:
        self.content.addWidget(widget)

    def add_layout(self, layout) -> None:
        self.content.addLayout(layout)


# ── Main panel ─────────────────────────────────────────────────────────────────

class SettingsPanel(QWidget):
    """VS Code-style inline settings panel rendered as a tab."""

    settings_changed = Signal()

    def __init__(self, config_manager: ConfigManager, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.config_manager = config_manager
        self._wheel_blocker = _WheelBlocker(self)  # single shared instance
        self._build_ui()
        self._apply_stylesheet()
        self._install_wheel_blockers()

    # ── Layout construction ────────────────────────────────────────────────────

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setFrameShape(QFrame.NoFrame)

        content = QWidget()
        content.setObjectName("settingsContent")
        vbox = QVBoxLayout(content)
        vbox.setContentsMargins(20, 16, 20, 24)
        vbox.setSpacing(8)

        vbox.addWidget(self._build_appearance())
        vbox.addWidget(self._build_autosave())
        vbox.addWidget(self._build_canvas())
        vbox.addWidget(self._build_compute())
        vbox.addWidget(self._build_monitoring())
        vbox.addWidget(self._build_training())
        vbox.addWidget(self._build_data_workflow())
        vbox.addWidget(self._build_about())
        vbox.addStretch()

        scroll.setWidget(content)
        root.addWidget(scroll)

    def _install_wheel_blockers(self) -> None:
        """Install the wheel blocker on every QComboBox and QSpinBox in the panel."""
        for widget in self.findChildren(QComboBox) + self.findChildren(QSpinBox):
            widget.installEventFilter(self._wheel_blocker)

    # ── Header (removed) ──────────────────────────────────────────────────────

    # ── Appearance ────────────────────────────────────────────────────────────

    def _build_appearance(self) -> _SectionCard:
        card = _SectionCard("Appearance")

        self.theme_combo = QComboBox()
        for name, theme in THEMES.items():
            self.theme_combo.addItem(theme.display_name, name)
        idx = self.theme_combo.findData(self.config_manager.get_theme())
        if idx >= 0:
            self.theme_combo.setCurrentIndex(idx)
        self.theme_combo.currentIndexChanged.connect(self._on_theme_changed)
        card.add_row("Theme:", self.theme_combo)

        self.font_size_spinbox = QSpinBox()
        self.font_size_spinbox.setRange(8, 24)
        self.font_size_spinbox.setSuffix(" px")
        self.font_size_spinbox.setValue(self.config_manager.get_font_size())
        self.font_size_spinbox.valueChanged.connect(self._on_font_size_changed)
        card.add_row("Font size:", self.font_size_spinbox)

        self.node_style_combo = QComboBox()
        self.node_style_combo.addItem("Modern Flat", "modern")
        self.node_style_combo.addItem("Elevated", "elevated")
        self.node_style_combo.addItem("Neon Edge", "neon")
        self.node_style_combo.addItem("Frosted", "frosted")
        idx = self.node_style_combo.findData(self.config_manager.get_node_style())
        if idx >= 0:
            self.node_style_combo.setCurrentIndex(idx)
        self.node_style_combo.currentIndexChanged.connect(self._on_node_style_changed)
        card.add_row("Node design:", self.node_style_combo)

        return card

    # ── Autosave ──────────────────────────────────────────────────────────────

    def _build_autosave(self) -> _SectionCard:
        card = _SectionCard("Autosave")

        self.autosave_checkbox = QCheckBox("Enable autosave")
        self.autosave_checkbox.setChecked(self.config_manager.get_autosave_enabled())
        self.autosave_checkbox.toggled.connect(self._on_autosave_toggled)
        card.add_widget(self.autosave_checkbox)

        self.interval_spinbox = QSpinBox()
        self.interval_spinbox.setRange(30, 3600)
        self.interval_spinbox.setSingleStep(30)
        self.interval_spinbox.setSuffix(" s")
        self.interval_spinbox.setValue(self.config_manager.get_autosave_interval())
        self.interval_spinbox.setEnabled(self.autosave_checkbox.isChecked())
        self.interval_spinbox.valueChanged.connect(self._on_interval_changed)
        card.add_row("Interval:", self.interval_spinbox)

        return card

    # ── Canvas & Graph (new) ──────────────────────────────────────────────────

    def _build_canvas(self) -> _SectionCard:
        card = _SectionCard("Canvas & Graph")

        self.grid_cb = QCheckBox("Show grid lines")
        self.grid_cb.setChecked(self.config_manager.get_canvas_show_grid())
        self.grid_cb.toggled.connect(self._on_canvas_grid_toggled)
        card.add_widget(self.grid_cb)

        self.snap_cb = QCheckBox("Snap to grid")
        self.snap_cb.setChecked(self.config_manager.get_canvas_snap_to_grid())
        self.snap_cb.toggled.connect(self._on_canvas_snap_toggled)
        card.add_widget(self.snap_cb)

        self.aa_cb = QCheckBox("Antialiasing")
        self.aa_cb.setChecked(self.config_manager.get_canvas_antialiasing())
        self.aa_cb.toggled.connect(self._on_canvas_aa_toggled)
        card.add_widget(self.aa_cb)

        self.navigator_cb = QCheckBox("Show canvas navigator")
        self.navigator_cb.setChecked(self.config_manager.get_canvas_navigator_enabled())
        self.navigator_cb.toggled.connect(self._on_canvas_navigator_toggled)
        card.add_widget(self.navigator_cb)

        self.navigator_persistent_cb = QCheckBox("Keep navigator visible")
        self.navigator_persistent_cb.setChecked(
            self.config_manager.get_canvas_navigator_persistent()
        )
        self.navigator_persistent_cb.toggled.connect(
            self._on_canvas_navigator_persistent_toggled
        )
        card.add_widget(self.navigator_persistent_cb)

        self.navigator_width_spinbox = QSpinBox()
        self.navigator_width_spinbox.setRange(160, 360)
        self.navigator_width_spinbox.setSingleStep(20)
        self.navigator_width_spinbox.setSuffix(" px")
        self.navigator_width_spinbox.setValue(
            self.config_manager.get_canvas_navigator_width()
        )
        self.navigator_width_spinbox.valueChanged.connect(
            self._on_canvas_navigator_width_changed
        )
        card.add_row("Navigator width:", self.navigator_width_spinbox)

        self.navigator_delay_spinbox = QSpinBox()
        self.navigator_delay_spinbox.setRange(1, 10)
        self.navigator_delay_spinbox.setSuffix(" s")
        self.navigator_delay_spinbox.setValue(
            self.config_manager.get_canvas_navigator_hide_delay()
        )
        self.navigator_delay_spinbox.valueChanged.connect(
            self._on_canvas_navigator_delay_changed
        )
        card.add_row("Fade after:", self.navigator_delay_spinbox)

        self._sync_navigator_controls()

        self.conn_style_combo = QComboBox()
        self.conn_style_combo.addItem("Bézier Curve", "bezier")
        self.conn_style_combo.addItem("Straight Line", "straight")
        self.conn_style_combo.addItem("Step / Orthogonal", "step")
        idx = self.conn_style_combo.findData(self.config_manager.get_connection_style())
        if idx >= 0:
            self.conn_style_combo.setCurrentIndex(idx)
        self.conn_style_combo.currentIndexChanged.connect(self._on_connection_style_changed)
        card.add_row("Connection style:", self.conn_style_combo)

        return card

    # ── Compute & Power ───────────────────────────────────────────────────────

    def _build_compute(self) -> _SectionCard:
        card = _SectionCard("Compute & Power")

        # GPU status row
        gpu_detected = self.config_manager.get_gpu_detected()
        gpu_name = self.config_manager.get_gpu_device_name()

        gpu_status_widget = QWidget()
        gpu_status_widget.setStyleSheet("background: transparent;")
        gs_row = QHBoxLayout(gpu_status_widget)
        gs_row.setContentsMargins(0, 0, 0, 0)
        gs_row.setSpacing(6)

        dot = QLabel("●")
        dot_color = "#4ec9b0" if gpu_detected else "#555555"
        dot.setStyleSheet(f"color: {dot_color}; font-size: 10px; background: transparent;")
        gs_row.addWidget(dot)

        name_text = gpu_name if (gpu_detected and gpu_name) else "No GPU detected"
        name_lbl = QLabel(name_text)
        name_color = "#cccccc" if gpu_detected else "#666666"
        name_lbl.setStyleSheet(f"color: {name_color}; font-size: 12px; background: transparent;")
        gs_row.addWidget(name_lbl)
        gs_row.addStretch()

        self.use_gpu_cb = QCheckBox("Use GPU for training")
        self.use_gpu_cb.setChecked(self.config_manager.get_use_gpu())
        self.use_gpu_cb.setEnabled(gpu_detected)
        self.use_gpu_cb.toggled.connect(self._on_use_gpu_toggled)
        gs_row.addWidget(self.use_gpu_cb)

        card.add_row("GPU:", gpu_status_widget)

        self.power_combo = QComboBox()
        self.power_combo.addItem("Default  (auto from hardware)", ConfigManager.POWER_DEFAULT)
        self.power_combo.addItem("Minimum  (low resource use)", ConfigManager.POWER_MINIMUM)
        self.power_combo.addItem("Maximum  (full compute)", ConfigManager.POWER_MAXIMUM)
        idx = self.power_combo.findData(self.config_manager.get_power_profile())
        if idx >= 0:
            self.power_combo.setCurrentIndex(idx)
        self.power_combo.currentIndexChanged.connect(self._on_power_profile_changed)
        card.add_row("Power profile:", self.power_combo)

        card.add_widget(_InfoBox(
            "Default: GPU when available, moderate thread count.  "
            "Minimum: CPU-only, idle priority.  "
            "Maximum: GPU + high priority, maximum threads."
        ))
        return card

    # ── Resource Monitoring ───────────────────────────────────────────────────

    def _build_monitoring(self) -> _SectionCard:
        card = _SectionCard("Resource Monitoring")

        # 2 × 2 grid with colour-coded dots
        grid = QGridLayout()
        grid.setSpacing(10)
        grid.setContentsMargins(0, 0, 0, 0)

        metrics = [
            ("monitor_cpu_cb",  "get_monitor_cpu",  "_on_monitor_cpu_toggled",  "CPU usage",  "#4ec9b0"),
            ("monitor_gpu_cb",  "get_monitor_gpu",  "_on_monitor_gpu_toggled",  "GPU usage",  "#dcdcaa"),
            ("monitor_vram_cb", "get_monitor_vram", "_on_monitor_vram_toggled", "VRAM usage", "#c586c0"),
            ("monitor_ram_cb",  "get_monitor_ram",  "_on_monitor_ram_toggled",  "RAM usage",  "#569cd6"),
        ]

        for i, (attr, getter, handler, label, color) in enumerate(metrics):
            cell = QWidget()
            cell.setStyleSheet("background: transparent;")
            cell_row = QHBoxLayout(cell)
            cell_row.setContentsMargins(0, 0, 0, 0)
            cell_row.setSpacing(5)

            dot = QLabel("●")
            dot.setStyleSheet(f"color: {color}; font-size: 10px; background: transparent;")
            cell_row.addWidget(dot)

            cb = QCheckBox(label)
            cb.setChecked(getattr(self.config_manager, getter)())
            cb.toggled.connect(getattr(self, handler))
            setattr(self, attr, cb)
            cell_row.addWidget(cb)

            grid.addWidget(cell, i // 2, i % 2)

        card.add_layout(grid)
        card.add_widget(_InfoBox(
            "Graphs are shown in the toolbar, to the right of the Run button.  "
            "Toggles apply immediately without restarting."
        ))
        return card

    # ── Training ──────────────────────────────────────────────────────────────

    def _build_training(self) -> _SectionCard:
        card = _SectionCard("Training  (Real-time)")

        self.realtime_adjust_cb = QCheckBox("Enable mid-training hyperparameter adjustments")
        self.realtime_adjust_cb.setChecked(self.config_manager.get_realtime_training_adjustments())
        self.realtime_adjust_cb.toggled.connect(self._on_realtime_adjust_toggled)
        card.add_widget(self.realtime_adjust_cb)

        card.add_widget(_InfoBox(
            "When enabled, only safe parameters can be modified during training: learning rate, "
            "weight decay, gradient clipping, scheduler settings, and batch size at epoch boundaries.  "
            "Structural and dangerous parameters remain locked."
        ))

        self.realtime_graphs_cb = QCheckBox("Enable real-time training graphs")
        self.realtime_graphs_cb.setChecked(self.config_manager.get_realtime_training_graphs())
        self.realtime_graphs_cb.toggled.connect(self._on_realtime_graphs_toggled)
        card.add_widget(self.realtime_graphs_cb)

        return card

    # ── Data & Workflow (new) ─────────────────────────────────────────────────

    def _build_data_workflow(self) -> _SectionCard:
        card = _SectionCard("Data & Workflow")

        self.startup_combo = QComboBox()
        self.startup_combo.addItem("Open last project", "last_project")
        self.startup_combo.addItem("Start with a new project", "new_project")
        self.startup_combo.addItem("Start blank (no file)", "blank")
        idx = self.startup_combo.findData(self.config_manager.get_startup_behavior())
        if idx >= 0:
            self.startup_combo.setCurrentIndex(idx)
        self.startup_combo.currentIndexChanged.connect(self._on_startup_behavior_changed)
        card.add_row("On startup:", self.startup_combo)

        self.preview_rows_spinbox = QSpinBox()
        self.preview_rows_spinbox.setRange(100, 10000)
        self.preview_rows_spinbox.setSingleStep(100)
        self.preview_rows_spinbox.setValue(self.config_manager.get_max_preview_rows())
        self.preview_rows_spinbox.valueChanged.connect(self._on_max_preview_rows_changed)
        card.add_row("Max preview rows:", self.preview_rows_spinbox)

        card.add_widget(_InfoBox(
            "Max preview rows limits how many rows are loaded into the Data Inspector for display.  "
            "Lower values improve performance on large datasets."
        ))

        return card

    # ── About (new) ───────────────────────────────────────────────────────────

    def _build_about(self) -> _SectionCard:
        card = _SectionCard("About")

        py_ver = (
            f"Python {sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
        )
        platform_str = f"{platform.system()} {platform.release()}"

        info_grid = QGridLayout()
        info_grid.setSpacing(5)
        info_grid.setContentsMargins(0, 0, 0, 0)
        info_grid.setColumnMinimumWidth(0, 120)

        rows = [
            ("Application:", f"Mielin  v{_APP_VERSION}"),
            ("Runtime:",     py_ver),
            ("Framework:",   f"PySide6  {_pyside_version}"),
            ("Platform:",    platform_str),
        ]
        for i, (key, val) in enumerate(rows):
            k_lbl = QLabel(key)
            k_lbl.setObjectName("aboutKey")
            v_lbl = QLabel(val)
            v_lbl.setObjectName("aboutVal")
            info_grid.addWidget(k_lbl, i, 0)
            info_grid.addWidget(v_lbl, i, 1)

        card.add_layout(info_grid)

        # Separator
        sep = QFrame()
        sep.setObjectName("sectionDivider")
        sep.setFrameShape(QFrame.HLine)
        sep.setMaximumHeight(1)
        card.add_widget(sep)

        self.reset_btn = QPushButton("Reset All Settings to Defaults")
        self.reset_btn.setObjectName("resetButton")
        self.reset_btn.setMaximumWidth(280)
        self.reset_btn.clicked.connect(self._on_reset_defaults)
        card.add_widget(self.reset_btn)

        return card

    # ── Stylesheet ────────────────────────────────────────────────────────────

    def _apply_stylesheet(self) -> None:
        from .themes import get_default_theme
        self.apply_theme(get_default_theme().colors)

    def apply_theme(self, colors) -> None:
        """Re-apply the settings panel stylesheet using the given ThemeColors."""
        self.setStyleSheet(f"""
            /* ── Root ── */
            SettingsPanel,
            QWidget#settingsContent {{
                background-color: {colors.background_primary};
            }}
            QScrollArea,
            QScrollArea > QWidget > QWidget {{
                background-color: {colors.background_primary};
                border: none;
            }}

            /* ── Section cards ── */
            QFrame#settingsCard {{
                background-color: {colors.background_secondary};
                border: 1px solid {colors.border_light};
                border-radius: 4px;
            }}
            QFrame#sectionBar {{
                background-color: transparent;
            }}
            QFrame#sectionDivider {{
                background-color: {colors.border_light};
                border: none;
                max-height: 1px;
            }}
            QLabel#sectionTitle {{
                font-size: 11px;
                font-weight: 600;
                color: {colors.text_disabled};
                letter-spacing: 0.8px;
                background: transparent;
            }}
            QLabel#rowLabel {{
                font-size: 12px;
                color: {colors.text_secondary};
                background: transparent;
            }}

            /* ── Info boxes ── */
            QFrame#infoBox {{
                background-color: {colors.background_primary};
                border: 1px solid {colors.border_light};
                border-radius: 3px;
            }}
            QLabel#infoIcon {{
                font-size: 12px;
                font-weight: bold;
                color: {colors.text_disabled};
                background: transparent;
            }}
            QLabel#infoText {{
                font-size: 11px;
                color: {colors.text_disabled};
                background: transparent;
            }}

            /* ── Generic labels ── */
            QLabel {{
                background: transparent;
                color: {colors.text_primary};
            }}

            /* ── Checkboxes ── */
            QCheckBox {{
                color: {colors.text_primary};
                font-size: 12px;
                spacing: 8px;
                background: transparent;
            }}
            QCheckBox::indicator {{
                width: 14px;
                height: 14px;
                border: 1px solid {colors.border_medium};
                border-radius: 3px;
                background-color: {colors.input_background};
            }}
            QCheckBox::indicator:hover  {{ border-color: {colors.border_medium}; }}
            QCheckBox::indicator:checked {{
                background-color: {colors.accent_secondary};
                border-color: {colors.accent_secondary};
            }}
            QCheckBox:disabled {{ color: {colors.text_disabled}; }}
            QCheckBox::indicator:disabled {{
                border-color: {colors.border_light};
                background-color: {colors.background_tertiary};
            }}

            /* ── SpinBoxes ── */
            QSpinBox {{
                background-color: {colors.input_background};
                border: 1px solid {colors.input_border};
                border-radius: 3px;
                padding: 3px 6px;
                color: {colors.text_primary};
                font-size: 12px;
                min-width: 80px;
                max-width: 140px;
            }}
            QSpinBox:hover {{ border-color: {colors.border_medium}; }}
            QSpinBox:focus {{ border-color: {colors.input_focus}; }}
            QSpinBox::up-button, QSpinBox::down-button {{
                background-color: {colors.background_tertiary};
                border: none;
                width: 16px;
            }}
            QSpinBox::up-button:hover, QSpinBox::down-button:hover {{
                background-color: {colors.background_hover};
            }}

            /* ── ComboBoxes ── */
            QComboBox {{
                background-color: {colors.input_background};
                border: 1px solid {colors.input_border};
                border-radius: 3px;
                padding: 4px 8px;
                color: {colors.text_primary};
                font-size: 12px;
                min-width: 150px;
            }}
            QComboBox:hover {{ border-color: {colors.border_medium}; }}
            QComboBox:focus {{ border-color: {colors.input_focus}; }}
            QComboBox::drop-down {{ border: none; width: 20px; }}
            QComboBox QAbstractItemView {{
                background-color: {colors.background_secondary};
                border: 1px solid {colors.border_light};
                selection-background-color: {colors.accent_active};
                color: {colors.text_primary};
                outline: none;
            }}

            /* ── Buttons ── */
            QPushButton {{
                background-color: {colors.background_tertiary};
                color: {colors.text_primary};
                border: 1px solid {colors.border_light};
                border-radius: 3px;
                padding: 5px 14px;
                font-size: 12px;
            }}
            QPushButton:hover   {{ background-color: {colors.background_hover}; border-color: {colors.border_medium}; }}
            QPushButton:pressed {{ background-color: {colors.background_secondary}; }}

            QPushButton#resetButton {{
                background-color: transparent;
                color: {colors.status_error};
                border: 1px solid {colors.status_error};
                font-size: 12px;
                opacity: 0.6;
            }}
            QPushButton#resetButton:hover {{
                background-color: {colors.status_error};
                color: {colors.text_inverse};
                border-color: {colors.status_error};
            }}

            /* ── About info grid ── */
            QLabel#aboutKey {{
                font-size: 11px;
                color: {colors.text_disabled};
                background: transparent;
            }}
            QLabel#aboutVal {{
                font-size: 11px;
                color: {colors.text_secondary};
                background: transparent;
            }}

            /* ── Scrollbar ── */
            QScrollBar:vertical {{
                background: transparent;
                width: 6px;
                margin: 0;
            }}
            QScrollBar::handle:vertical {{
                background: {colors.border_medium};
                border-radius: 3px;
                min-height: 24px;
            }}
            QScrollBar::handle:vertical:hover {{ background: {colors.text_disabled}; }}
            QScrollBar::add-line:vertical,
            QScrollBar::sub-line:vertical {{ height: 0; }}
            QScrollBar::add-page:vertical,
            QScrollBar::sub-page:vertical {{ background: none; }}
        """)

    # ── Signal handlers ────────────────────────────────────────────────────────

    def _on_theme_changed(self, index: int) -> None:
        name = self.theme_combo.itemData(index)
        if name:
            self.config_manager.set_theme(name)
            self.settings_changed.emit()

    def _on_font_size_changed(self, value: int) -> None:
        self.config_manager.set_font_size(value)
        self.settings_changed.emit()

    def _on_node_style_changed(self, index: int) -> None:
        style = self.node_style_combo.itemData(index)
        if style:
            self.config_manager.set_node_style(style)
            self.settings_changed.emit()

    def _on_autosave_toggled(self, checked: bool) -> None:
        self.config_manager.set_autosave_enabled(checked)
        self.interval_spinbox.setEnabled(checked)
        self.settings_changed.emit()

    def _on_interval_changed(self) -> None:
        self.config_manager.set_autosave_interval(self.interval_spinbox.value())
        self.settings_changed.emit()

    def _on_canvas_grid_toggled(self, checked: bool) -> None:
        self.config_manager.set_canvas_show_grid(checked)
        self.settings_changed.emit()

    def _on_canvas_snap_toggled(self, checked: bool) -> None:
        self.config_manager.set_canvas_snap_to_grid(checked)
        self.settings_changed.emit()

    def _on_canvas_aa_toggled(self, checked: bool) -> None:
        self.config_manager.set_canvas_antialiasing(checked)
        self.settings_changed.emit()

    def _on_canvas_navigator_toggled(self, checked: bool) -> None:
        self.config_manager.set_canvas_navigator_enabled(checked)
        self._sync_navigator_controls()
        self.settings_changed.emit()

    def _on_canvas_navigator_persistent_toggled(self, checked: bool) -> None:
        self.config_manager.set_canvas_navigator_persistent(checked)
        self._sync_navigator_controls()
        self.settings_changed.emit()

    def _on_canvas_navigator_width_changed(self, value: int) -> None:
        self.config_manager.set_canvas_navigator_width(value)
        self.settings_changed.emit()

    def _on_canvas_navigator_delay_changed(self, value: int) -> None:
        self.config_manager.set_canvas_navigator_hide_delay(value)
        self.settings_changed.emit()

    def _sync_navigator_controls(self) -> None:
        enabled = self.navigator_cb.isChecked()
        persistent = self.navigator_persistent_cb.isChecked()
        self.navigator_persistent_cb.setEnabled(enabled)
        self.navigator_width_spinbox.setEnabled(enabled)
        self.navigator_delay_spinbox.setEnabled(enabled and not persistent)

    def _on_connection_style_changed(self, index: int) -> None:
        style = self.conn_style_combo.itemData(index)
        if style:
            self.config_manager.set_connection_style(style)
            self.settings_changed.emit()

    def _on_use_gpu_toggled(self, checked: bool) -> None:
        self.config_manager.set_use_gpu(checked)
        self.settings_changed.emit()

    def _on_power_profile_changed(self, index: int) -> None:
        profile = self.power_combo.itemData(index)
        if profile:
            self.config_manager.set_power_profile(profile)
            self.settings_changed.emit()

    def _on_monitor_cpu_toggled(self, checked: bool) -> None:
        self.config_manager.set_monitor_cpu(checked)
        self.settings_changed.emit()

    def _on_monitor_gpu_toggled(self, checked: bool) -> None:
        self.config_manager.set_monitor_gpu(checked)
        self.settings_changed.emit()

    def _on_monitor_vram_toggled(self, checked: bool) -> None:
        self.config_manager.set_monitor_vram(checked)
        self.settings_changed.emit()

    def _on_monitor_ram_toggled(self, checked: bool) -> None:
        self.config_manager.set_monitor_ram(checked)
        self.settings_changed.emit()

    def _on_realtime_adjust_toggled(self, checked: bool) -> None:
        self.config_manager.set_realtime_training_adjustments(checked)
        try:
            ctl = get_global_live_training_controller()
            ctl.update(enabled=bool(checked))
        except Exception:
            pass
        self.settings_changed.emit()

    def _on_realtime_graphs_toggled(self, checked: bool) -> None:
        self.config_manager.set_realtime_training_graphs(checked)
        self.settings_changed.emit()

    def _on_startup_behavior_changed(self, index: int) -> None:
        behavior = self.startup_combo.itemData(index)
        if behavior:
            self.config_manager.set_startup_behavior(behavior)
            self.settings_changed.emit()

    def _on_max_preview_rows_changed(self, value: int) -> None:
        self.config_manager.set_max_preview_rows(value)
        self.settings_changed.emit()

    def _on_reset_defaults(self) -> None:
        reply = QMessageBox.question(
            self,
            "Reset Settings",
            "Reset all settings to their defaults?\n\nThis cannot be undone.",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if reply == QMessageBox.Yes:
            self.config_manager.reset_to_defaults()
            self._refresh_all()
            self.settings_changed.emit()

    def _refresh_all(self) -> None:
        """Reload all controls from config (called after reset)."""
        cm = self.config_manager

        def _set_combo(combo: QComboBox, value: str) -> None:
            idx = combo.findData(value)
            if idx >= 0:
                combo.setCurrentIndex(idx)

        _set_combo(self.theme_combo,       cm.get_theme())
        self.font_size_spinbox.setValue(   cm.get_font_size())
        _set_combo(self.node_style_combo,  cm.get_node_style())

        self.autosave_checkbox.setChecked( cm.get_autosave_enabled())
        self.interval_spinbox.setValue(    cm.get_autosave_interval())

        self.grid_cb.setChecked(           cm.get_canvas_show_grid())
        self.snap_cb.setChecked(           cm.get_canvas_snap_to_grid())
        self.aa_cb.setChecked(             cm.get_canvas_antialiasing())
        self.navigator_cb.setChecked(      cm.get_canvas_navigator_enabled())
        self.navigator_persistent_cb.setChecked(cm.get_canvas_navigator_persistent())
        self.navigator_width_spinbox.setValue(cm.get_canvas_navigator_width())
        self.navigator_delay_spinbox.setValue(cm.get_canvas_navigator_hide_delay())
        self._sync_navigator_controls()
        _set_combo(self.conn_style_combo,  cm.get_connection_style())

        self.use_gpu_cb.setChecked(        cm.get_use_gpu())
        _set_combo(self.power_combo,       cm.get_power_profile())

        self.monitor_cpu_cb.setChecked(    cm.get_monitor_cpu())
        self.monitor_gpu_cb.setChecked(    cm.get_monitor_gpu())
        self.monitor_vram_cb.setChecked(   cm.get_monitor_vram())
        self.monitor_ram_cb.setChecked(    cm.get_monitor_ram())

        self.realtime_adjust_cb.setChecked(cm.get_realtime_training_adjustments())
        self.realtime_graphs_cb.setChecked(cm.get_realtime_training_graphs())

        _set_combo(self.startup_combo,     cm.get_startup_behavior())
        self.preview_rows_spinbox.setValue(cm.get_max_preview_rows())
