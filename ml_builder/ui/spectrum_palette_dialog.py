"""
Spectrum Palette Dialog — interactive hue-range color picker.

The user drags two handles on a horizontal rainbow bar to select a hue range.
A brightness slider controls the lightness/darkness of all generated colors.
Below the bars, a row of swatches previews the N evenly-spaced colors that
will be generated. Presets (Cool, Warm, Pastel, etc.) offer one-click palettes.
"""

from __future__ import annotations

from typing import Optional

from PySide6.QtCore import Qt, Signal, QPointF, QRectF
from PySide6.QtGui import (
    QColor, QPainter, QBrush, QPen, QLinearGradient,
    QMouseEvent, QPainterPath,
)
from PySide6.QtWidgets import (
    QWidget, QDialog, QVBoxLayout, QHBoxLayout,
    QLabel, QSpinBox, QPushButton,
    QSizePolicy, QGridLayout,
)

from ml_builder.ui.themes import DARK_THEME_COLORS


# ── Spectrum Bar Widget ───────────────────────────────────────────────────────

class SpectrumBarWidget(QWidget):
    """Horizontal rainbow bar with two draggable handles to select a hue range."""

    rangeChanged = Signal(float, float)  # hue_start, hue_end

    HANDLE_RADIUS = 7
    BAR_HEIGHT = 22

    def __init__(
        self,
        hue_start: float = 180.0,
        hue_end: float = 300.0,
        parent: Optional[QWidget] = None,
    ):
        super().__init__(parent)
        self.setMinimumHeight(self.BAR_HEIGHT + self.HANDLE_RADIUS * 2 + 8)
        self.setFixedHeight(self.BAR_HEIGHT + self.HANDLE_RADIUS * 2 + 8)
        self.setCursor(Qt.ArrowCursor)
        self._hue_start = hue_start
        self._hue_end = hue_end
        self._dragging = None  # "start" | "end" | None
        self._bar_rect = QRectF()

    @property
    def hue_start(self):
        return self._hue_start

    @property
    def hue_end(self):
        return self._hue_end

    def set_range(self, h0: float, h1: float):
        self._hue_start = max(0.0, min(360.0, h0))
        self._hue_end = max(0.0, min(360.0, h1))
        self.update()
        self.rangeChanged.emit(self._hue_start, self._hue_end)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)

        w = self.width()
        margin = self.HANDLE_RADIUS + 2
        bar_x = margin
        bar_w = w - 2 * margin
        bar_y = self.HANDLE_RADIUS + 4
        bar_h = self.BAR_HEIGHT

        self._bar_rect = QRectF(bar_x, bar_y, bar_w, bar_h)

        # Draw full rainbow gradient
        grad = QLinearGradient(bar_x, 0, bar_x + bar_w, 0)
        hue_steps = [
            (0.0,   QColor.fromHsvF(0.0,   0.85, 0.95)),
            (0.166, QColor.fromHsvF(0.083, 0.85, 0.95)),
            (0.25,  QColor.fromHsvF(0.166, 0.85, 0.95)),
            (0.333, QColor.fromHsvF(0.333, 0.85, 0.95)),
            (0.5,   QColor.fromHsvF(0.5,   0.85, 0.95)),
            (0.666, QColor.fromHsvF(0.666, 0.85, 0.95)),
            (0.833, QColor.fromHsvF(0.833, 0.85, 0.95)),
            (1.0,   QColor.fromHsvF(1.0,   0.85, 0.95)),
        ]
        for pos, color in hue_steps:
            grad.setColorAt(pos, color)
        path = QPainterPath()
        path.addRoundedRect(self._bar_rect, 6, 6)
        painter.setPen(Qt.NoPen)
        painter.setBrush(QBrush(grad))
        painter.drawPath(path)

        # Dim the areas outside the selected range
        x_start = self._hue_to_x(self._hue_start)
        x_end = self._hue_to_x(self._hue_end)
        if x_start > x_end:
            x_start, x_end = x_end, x_start

        dim = QColor(0, 0, 0, 140)
        painter.setBrush(QBrush(dim))
        painter.setPen(Qt.NoPen)
        if x_start > bar_x:
            left_path = QPainterPath()
            left_rect = QRectF(bar_x, bar_y, x_start - bar_x, bar_h)
            left_path.addRoundedRect(QRectF(bar_x, bar_y, bar_w, bar_h), 6, 6)
            clip_path = QPainterPath()
            clip_path.addRect(left_rect)
            painter.drawPath(left_path & clip_path)
        if x_end < bar_x + bar_w:
            right_path = QPainterPath()
            right_rect = QRectF(x_end, bar_y, bar_x + bar_w - x_end, bar_h)
            right_path.addRoundedRect(QRectF(bar_x, bar_y, bar_w, bar_h), 6, 6)
            clip_path = QPainterPath()
            clip_path.addRect(right_rect)
            painter.drawPath(right_path & clip_path)

        # Draw handles
        for hue, _ in [(self._hue_start, True), (self._hue_end, False)]:
            hx = self._hue_to_x(hue)
            hy = bar_y + bar_h / 2
            handle_color = QColor.fromHsvF(hue / 360.0, 0.75, 0.90)

            painter.setPen(Qt.NoPen)
            painter.setBrush(QBrush(QColor(255, 255, 255, 40)))
            painter.drawEllipse(QPointF(hx, hy), self.HANDLE_RADIUS + 3, self.HANDLE_RADIUS + 3)

            painter.setPen(QPen(QColor("#ffffff"), 2))
            painter.setBrush(QBrush(handle_color))
            painter.drawEllipse(QPointF(hx, hy), self.HANDLE_RADIUS, self.HANDLE_RADIUS)

            painter.setPen(Qt.NoPen)
            painter.setBrush(QBrush(QColor(255, 255, 255, 90)))
            painter.drawEllipse(QPointF(hx - 2, hy - 2), 3, 3)

        painter.end()

    def _hue_to_x(self, hue: float) -> float:
        br = self._bar_rect
        if br.width() <= 0:
            return br.left()
        return br.left() + (hue / 360.0) * br.width()

    def _x_to_hue(self, x: float) -> float:
        br = self._bar_rect
        if br.width() <= 0:
            return 0.0
        t = (x - br.left()) / br.width()
        return max(0.0, min(360.0, t * 360.0))

    def mousePressEvent(self, event: QMouseEvent):
        pos = event.position()
        x_start = self._hue_to_x(self._hue_start)
        x_end = self._hue_to_x(self._hue_end)
        dist_start = abs(pos.x() - x_start)
        dist_end = abs(pos.x() - x_end)
        threshold = self.HANDLE_RADIUS + 6
        if dist_start <= threshold and dist_start <= dist_end:
            self._dragging = "start"
        elif dist_end <= threshold:
            self._dragging = "end"
        else:
            if dist_start < dist_end:
                self._dragging = "start"
            else:
                self._dragging = "end"
            self._move_handle(pos.x())

    def mouseMoveEvent(self, event: QMouseEvent):
        if self._dragging and event.buttons() & Qt.LeftButton:
            self._move_handle(event.position().x())

    def mouseReleaseEvent(self, event: QMouseEvent):
        self._dragging = None

    def _move_handle(self, x: float):
        hue = self._x_to_hue(x)
        if self._dragging == "start":
            self._hue_start = hue
        elif self._dragging == "end":
            self._hue_end = hue
        self.update()
        self.rangeChanged.emit(self._hue_start, self._hue_end)


# ── Brightness Slider Widget ──────────────────────────────────────────────────

class BrightnessSliderWidget(QWidget):
    """Horizontal gradient bar (dark → bright) with a single draggable handle.

    The gradient mid-hue updates when the hue range changes so it always
    reflects the actual palette colours being generated.
    """

    valueChanged = Signal(float)  # 0.0 (darkest) → 1.0 (brightest)

    HANDLE_RADIUS = 7
    BAR_HEIGHT = 18

    def __init__(self, value: float = 0.90, parent: Optional[QWidget] = None):
        super().__init__(parent)
        total_h = self.BAR_HEIGHT + self.HANDLE_RADIUS * 2 + 8
        self.setFixedHeight(total_h)
        self._value = max(0.0, min(1.0, value))
        self._mid_hue = 0.55          # updated externally to match hue range
        self._dragging = False
        self._bar_rect = QRectF()

    @property
    def value(self) -> float:
        return self._value

    def set_value(self, v: float):
        self._value = max(0.0, min(1.0, v))
        self.update()
        self.valueChanged.emit(self._value)

    def set_mid_hue(self, hue_deg: float):
        """Update the representative hue used to tint the gradient."""
        self._mid_hue = (hue_deg % 360.0) / 360.0
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)

        margin = self.HANDLE_RADIUS + 2
        bar_x = margin
        bar_w = self.width() - 2 * margin
        bar_y = self.HANDLE_RADIUS + 4
        bar_h = self.BAR_HEIGHT

        self._bar_rect = QRectF(bar_x, bar_y, bar_w, bar_h)

        # Gradient: black → saturated hue → white
        grad = QLinearGradient(bar_x, 0, bar_x + bar_w, 0)
        grad.setColorAt(0.0, QColor(15, 15, 15))
        grad.setColorAt(0.45, QColor.fromHsvF(self._mid_hue, 0.85, 0.55))
        grad.setColorAt(0.75, QColor.fromHsvF(self._mid_hue, 0.75, 0.95))
        grad.setColorAt(1.0, QColor(245, 245, 255))

        path = QPainterPath()
        path.addRoundedRect(self._bar_rect, 6, 6)
        painter.setPen(Qt.NoPen)
        painter.setBrush(QBrush(grad))
        painter.drawPath(path)

        # Handle
        hx = bar_x + self._value * bar_w
        hy = bar_y + bar_h / 2
        handle_color = QColor.fromHsvF(self._mid_hue, 0.75, max(0.2, self._value))

        painter.setPen(Qt.NoPen)
        painter.setBrush(QBrush(QColor(255, 255, 255, 40)))
        painter.drawEllipse(QPointF(hx, hy), self.HANDLE_RADIUS + 3, self.HANDLE_RADIUS + 3)

        painter.setPen(QPen(QColor("#ffffff"), 2))
        painter.setBrush(QBrush(handle_color))
        painter.drawEllipse(QPointF(hx, hy), self.HANDLE_RADIUS, self.HANDLE_RADIUS)

        painter.setPen(Qt.NoPen)
        painter.setBrush(QBrush(QColor(255, 255, 255, 90)))
        painter.drawEllipse(QPointF(hx - 2, hy - 2), 3, 3)

        painter.end()

    def mousePressEvent(self, event: QMouseEvent):
        self._dragging = True
        self._move_handle(event.position().x())

    def mouseMoveEvent(self, event: QMouseEvent):
        if self._dragging and event.buttons() & Qt.LeftButton:
            self._move_handle(event.position().x())

    def mouseReleaseEvent(self, event: QMouseEvent):
        self._dragging = False

    def _move_handle(self, x: float):
        br = self._bar_rect
        if br.width() <= 0:
            return
        t = (x - br.left()) / br.width()
        self._value = max(0.0, min(1.0, t))
        self.update()
        self.valueChanged.emit(self._value)


# ── Swatch Preview Row ────────────────────────────────────────────────────────

class SwatchPreviewWidget(QWidget):
    """Row of color swatches showing the currently generated palette."""

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setFixedHeight(32)
        self._colors: list[QColor] = []

    def set_colors(self, colors: list[QColor]):
        self._colors = list(colors)
        self.update()

    def paintEvent(self, event):
        if not self._colors:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        n = len(self._colors)
        w = self.width()
        margin = 4
        total_w = w - 2 * margin
        gap = 3
        swatch_w = max(8, (total_w - (n - 1) * gap) / n)

        for i, c in enumerate(self._colors):
            x = margin + i * (swatch_w + gap)
            rect = QRectF(x, 3, swatch_w, 26)
            painter.setPen(QPen(QColor("#444444"), 1))
            painter.setBrush(QBrush(c))
            painter.drawRoundedRect(rect, 4, 4)

            highlight = QLinearGradient(rect.left(), rect.top(), rect.left(), rect.top() + 12)
            highlight.setColorAt(0, QColor(255, 255, 255, 40))
            highlight.setColorAt(1, QColor(255, 255, 255, 0))
            painter.setPen(Qt.NoPen)
            painter.setBrush(QBrush(highlight))
            top_path = QPainterPath()
            top_path.addRoundedRect(
                QRectF(rect.left() + 1, rect.top() + 1, rect.width() - 2, 12), 3, 3
            )
            painter.drawPath(top_path)

        painter.end()


# ── Main Dialog ───────────────────────────────────────────────────────────────

class SpectrumPaletteDialog(QDialog):
    """Interactive spectrum palette dialog with hue range selection,
    brightness control, color count spinner, swatch preview, and presets."""

    def __init__(
        self,
        hue_start: float = 180.0,
        hue_end: float = 300.0,
        num_colors: int = 6,
        brightness: float = 0.90,
        parent: Optional[QWidget] = None,
    ):
        super().__init__(parent)
        self.setWindowTitle("Spectrum Color Palette")
        self.setWindowFlags(self.windowFlags() & ~Qt.WindowContextHelpButtonHint)
        self.setFixedSize(460, 490)

        self.hue_start = hue_start
        self.hue_end = hue_end
        self.num_colors = max(2, min(20, num_colors))
        self.brightness = max(0.0, min(1.0, brightness))

        self._apply_style()
        self._build_ui()
        self._update_preview()

    def _apply_style(self):
        c = DARK_THEME_COLORS
        self.setStyleSheet(f"""
            QDialog {{
                background-color: {c.background_primary};
                color: {c.text_primary};
            }}
            QLabel {{
                color: {c.text_secondary};
                font-family: 'Segoe UI', sans-serif;
                font-size: 11px;
                font-weight: 500;
            }}
            QLabel#section_title {{
                color: {c.text_primary};
                font-size: 12px;
                font-weight: 600;
            }}
            QLabel#readout {{
                font-size: 10px;
                color: #888888;
            }}
            QSpinBox {{
                background-color: {c.input_background};
                border: 1px solid {c.input_border};
                border-radius: 4px;
                color: {c.text_inverse};
                padding: 4px 8px;
                font-size: 12px;
                min-width: 60px;
                min-height: 18px;
            }}
            QSpinBox:focus {{
                border: 1px solid {c.accent_primary};
            }}
            QPushButton {{
                background-color: {c.accent_primary};
                color: white;
                border: none;
                border-radius: 6px;
                padding: 6px 18px;
                font-weight: 600;
                font-size: 11px;
            }}
            QPushButton:hover {{
                background-color: {c.accent_hover};
            }}
            QPushButton#CancelBtn {{
                background-color: transparent;
                color: {c.text_primary};
                border: 1px solid {c.border_medium};
            }}
            QPushButton#CancelBtn:hover {{
                background-color: {c.background_hover};
                border-color: {c.border_light};
                color: #ffffff;
            }}
            QPushButton#preset_btn {{
                background-color: transparent;
                color: {c.text_primary};
                border: 1px solid {c.border_medium};
                border-radius: 5px;
                padding: 4px 6px;
                font-weight: 500;
                font-size: 10px;
                min-height: 24px;
            }}
            QPushButton#preset_btn:hover {{
                background-color: {c.background_hover};
                border-color: {c.accent_primary};
                color: #ffffff;
            }}
        """)

    def _build_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(7)

        # ── Hue Range ─────────────────────────────────────────────────────────
        hue_title = QLabel("Hue Range")
        hue_title.setObjectName("section_title")
        layout.addWidget(hue_title)

        self._spectrum_bar = SpectrumBarWidget(self.hue_start, self.hue_end)
        self._spectrum_bar.rangeChanged.connect(self._on_range_changed)
        layout.addWidget(self._spectrum_bar)

        hue_readout = QHBoxLayout()
        hue_readout.setContentsMargins(0, 0, 0, 0)
        self._start_label = QLabel(f"Start: {self.hue_start:.0f}°")
        self._end_label = QLabel(f"End: {self.hue_end:.0f}°")
        self._start_label.setObjectName("readout")
        self._end_label.setObjectName("readout")
        hue_readout.addWidget(self._start_label)
        hue_readout.addStretch()
        hue_readout.addWidget(self._end_label)
        layout.addLayout(hue_readout)

        # ── Brightness / Value ─────────────────────────────────────────────────
        bright_title = QLabel("Brightness")
        bright_title.setObjectName("section_title")
        layout.addWidget(bright_title)

        self._brightness_slider = BrightnessSliderWidget(value=self.brightness)
        self._brightness_slider.set_mid_hue((self.hue_start + self.hue_end) / 2.0)
        self._brightness_slider.valueChanged.connect(self._on_brightness_changed)
        layout.addWidget(self._brightness_slider)

        bright_readout = QHBoxLayout()
        bright_readout.setContentsMargins(0, 0, 0, 0)
        dark_lbl = QLabel("Dark")
        dark_lbl.setObjectName("readout")
        self._bright_label = QLabel(f"{int(self.brightness * 100)}%")
        self._bright_label.setObjectName("readout")
        bright_lbl = QLabel("Bright")
        bright_lbl.setObjectName("readout")
        bright_readout.addWidget(dark_lbl)
        bright_readout.addStretch()
        bright_readout.addWidget(self._bright_label)
        bright_readout.addStretch()
        bright_readout.addWidget(bright_lbl)
        layout.addLayout(bright_readout)

        # ── Number of Colors ───────────────────────────────────────────────────
        count_row = QHBoxLayout()
        count_row.setContentsMargins(0, 2, 0, 2)
        count_label = QLabel("Number of Colors")
        count_label.setObjectName("section_title")
        self._count_spin = QSpinBox()
        self._count_spin.setRange(2, 20)
        self._count_spin.setValue(self.num_colors)
        self._count_spin.valueChanged.connect(self._on_count_changed)
        count_row.addWidget(count_label)
        count_row.addStretch()
        count_row.addWidget(self._count_spin)
        layout.addLayout(count_row)

        # ── Presets ────────────────────────────────────────────────────────────
        presets_title = QLabel("Presets")
        presets_title.setObjectName("section_title")
        layout.addWidget(presets_title)

        presets = [
            ("Cool",    180.0, 270.0),
            ("Warm",    0.0,   60.0),
            ("Rainbow", 0.0,   330.0),
            ("Forest",  90.0,  160.0),
            ("Sunset",  340.0, 60.0),
            ("Violet",  250.0, 310.0),
            ("Citrus",  30.0,  80.0),
            ("Bloom",   300.0, 360.0),
        ]

        # 4 columns, 2 rows — each button gets equal width via column stretch
        presets_grid = QGridLayout()
        presets_grid.setHorizontalSpacing(6)
        presets_grid.setVerticalSpacing(6)
        presets_grid.setContentsMargins(0, 0, 0, 2)
        for col in range(4):
            presets_grid.setColumnStretch(col, 1)

        for i, (name, h0, h1) in enumerate(presets):
            btn = QPushButton(name)
            btn.setObjectName("preset_btn")
            btn.setCursor(Qt.PointingHandCursor)
            btn.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
            btn.clicked.connect(lambda _, a=h0, b=h1: self._apply_preset(a, b))
            presets_grid.addWidget(btn, i // 4, i % 4)

        layout.addLayout(presets_grid)

        # ── Preview ────────────────────────────────────────────────────────────
        preview_title = QLabel("Preview")
        preview_title.setObjectName("section_title")
        layout.addWidget(preview_title)

        self._swatch_preview = SwatchPreviewWidget()
        layout.addWidget(self._swatch_preview)

        layout.addStretch()

        # ── Action Buttons ─────────────────────────────────────────────────────
        btn_layout = QHBoxLayout()
        btn_layout.setSpacing(12)
        btn_cancel = QPushButton("Cancel")
        btn_cancel.setObjectName("CancelBtn")
        btn_cancel.clicked.connect(self.reject)
        btn_ok = QPushButton("Apply")
        btn_ok.clicked.connect(self.accept)
        btn_layout.addStretch()
        btn_layout.addWidget(btn_cancel)
        btn_layout.addWidget(btn_ok)
        layout.addLayout(btn_layout)

    # ── Slots ──────────────────────────────────────────────────────────────────

    def _on_range_changed(self, h0: float, h1: float):
        self.hue_start = h0
        self.hue_end = h1
        self._start_label.setText(f"Start: {h0:.0f}°")
        self._end_label.setText(f"End: {h1:.0f}°")
        mid = (h0 + h1) / 2.0
        self._brightness_slider.set_mid_hue(mid)
        self._update_preview()

    def _on_brightness_changed(self, v: float):
        self.brightness = v
        self._bright_label.setText(f"{int(v * 100)}%")
        self._update_preview()

    def _on_count_changed(self, val: int):
        self.num_colors = val
        self._update_preview()

    def _apply_preset(self, h0: float, h1: float):
        self.hue_start = h0
        self.hue_end = h1
        self._spectrum_bar.set_range(h0, h1)
        self._start_label.setText(f"Start: {h0:.0f}°")
        self._end_label.setText(f"End: {h1:.0f}°")
        mid = (h0 + h1) / 2.0
        self._brightness_slider.set_mid_hue(mid)
        self._update_preview()

    def _update_preview(self):
        colors = self._generate_colors(self.num_colors)
        self._swatch_preview.set_colors(colors)

    def _generate_colors(self, n: int) -> list[QColor]:
        colors = []
        h0, h1 = self.hue_start, self.hue_end
        for i in range(n):
            t = i / max(1, n - 1) if n > 1 else 0.5
            hue = (h0 + t * (h1 - h0)) % 360
            # Brightness controls HSV value; saturation eases off slightly at extremes
            sat = 0.75 * (0.6 + 0.4 * self.brightness)
            c = QColor.fromHsvF(hue / 360.0, min(1.0, sat), self.brightness)
            colors.append(c)
        return colors

    @staticmethod
    def getPalette(
        hue_start: float = 180.0,
        hue_end: float = 300.0,
        num_colors: int = 6,
        brightness: float = 0.90,
        parent=None,
        title: str = "Spectrum Color Palette",
    ) -> Optional[list[str]]:
        """Open the dialog and return a list of hex color strings on accept.

        Returns ``None`` if the user cancels.
        """
        dlg = SpectrumPaletteDialog(hue_start, hue_end, num_colors, brightness, parent)
        dlg.setWindowTitle(title)
        if dlg.exec():
            return [c.name() for c in dlg._generate_colors(dlg.num_colors)]
        return None
