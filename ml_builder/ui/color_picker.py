
from typing import Optional, Tuple
from PySide6.QtCore import Qt, Signal, QPoint, QRectF, QSize, QPointF
from PySide6.QtGui import (
    QColor, QPainter, QBrush, QPen, QLinearGradient, 
    QMouseEvent, QCursor, QPixmap, QPainterPath, QGradient, QFont
)
from PySide6.QtWidgets import (
    QWidget, QDialog, QVBoxLayout, QHBoxLayout, 
    QLabel, QLineEdit, QSpinBox, QPushButton, 
    QGridLayout, QFrame, QApplication, QSpacerItem, QSizePolicy
)

from ml_builder.ui.themes import DARK_THEME_COLORS

class ColorMapWidget(QWidget):
    """
    2D Color Selection Area (Saturation x Value).
    """
    colorChanged = Signal(QColor)

    def __init__(self, hue: float = 0.0, parent=None):
        super().__init__(parent)
        self.setCursor(Qt.CrossCursor)
        self._hue = hue  # 0.0 - 360.0
        self._sat = 0.0  # 0.0 - 1.0
        self._val = 0.0  # 0.0 - 1.0
        self.setFixedSize(256, 256)
        
    def setHue(self, hue: float):
        self._hue = hue
        self.update()

    def setSatVal(self, sat: float, val: float):
        self._sat = max(0.0, min(1.0, sat))
        self._val = max(0.0, min(1.0, val))
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, False)
        
        w, h = self.width(), self.height()
        
        # 1. Horizontal Gradient: White -> Hue Color
        hue_color = QColor.fromHsvF(self._hue / 360.0, 1.0, 1.0)
        sat_grad = QLinearGradient(0, 0, w, 0)
        sat_grad.setColorAt(0, Qt.white)
        sat_grad.setColorAt(1, hue_color)
        painter.fillRect(0, 0, w, h, sat_grad)
        
        # 2. Vertical Gradient: Transparent -> Black
        val_grad = QLinearGradient(0, 0, 0, h)
        val_grad.setColorAt(0, Qt.transparent)
        val_grad.setColorAt(1, Qt.black)
        painter.fillRect(0, 0, w, h, val_grad)
        
        # Draw Cursor
        cx = self._sat * w
        cy = (1.0 - self._val) * h
        
        painter.setRenderHint(QPainter.Antialiasing, True)
        painter.setPen(QPen(Qt.black, 3)) # Outline for visibility
        painter.setBrush(Qt.NoBrush)
        painter.drawEllipse(QPointF(cx, cy), 6, 6)
        painter.setPen(QPen(Qt.white, 2)) # Inner white ring
        painter.drawEllipse(QPointF(cx, cy), 6, 6)

    def mousePressEvent(self, event: QMouseEvent):
        self._handleMouse(event.position())

    def mouseMoveEvent(self, event: QMouseEvent):
        # Only update if button is pressed
        if event.buttons() & Qt.LeftButton:
            self._handleMouse(event.position())

    def _handleMouse(self, pos: QPointF):
        w, h = self.width(), self.height()
        if w == 0 or h == 0: return

        x = max(0.0, min(float(w), pos.x()))
        y = max(0.0, min(float(h), pos.y()))
        
        self._sat = x / w
        self._val = 1.0 - (y / h)
        
        self.update()
        
        # Emit Color
        col = QColor.fromHsvF(max(0.0, min(1.0, self._hue / 360.0)), self._sat, self._val)
        self.colorChanged.emit(col)


class HueSlider(QWidget):
    """
    Vertical Hue Slider.
    """
    hueChanged = Signal(float)

    def __init__(self, hue: float = 0.0, parent=None):
        super().__init__(parent)
        self.setFixedWidth(24)
        self.setMinimumHeight(256)
        self.setCursor(Qt.ArrowCursor)
        self._hue = hue
        
    def setHue(self, hue: float):
        self._hue = hue
        self.update()
        
    def paintEvent(self, event):
        painter = QPainter(self)
        w, h = self.width(), self.height()
        
        # Rainbow Gradient
        grad = QLinearGradient(0, 0, 0, h)
        # Stops: Red-Yellow-Green-Cyan-Blue-Magenta-Red
        stops = [
            (0.0, "#ff0000"),
            (0.166, "#ff00ff"),
            (0.333, "#0000ff"),
            (0.5, "#00ffff"),
            (0.666, "#00ff00"),
            (0.833, "#ffff00"),
            (1.0, "#ff0000")
        ]
        # Note: HSV 0 is Red. HSV 360 is Red.
        # Order in standard hue sliders (Top to Bottom):
        # 0 (Red) -> 60 (Yellow) -> 120 (Green) -> ...
        # Or reversed? 
        # Usually 0 at top/bottom. Let's do 0 (Red) at top, 360 (Red) at bottom?
        # Standard Qt QColorDialog Hue slider: Red at Top (0/360) -> Magenta -> Blue -> Cyan -> Green -> Yellow -> Red at Bottom?
        # Actually in HSV 0 is Red. 
        # If we map y=0 to hue=0 (Red) and y=h to hue=360 (Red).
        
        # Let's align with common tools:
        # 0 (Red) at Top. 360 (Red) at Bottom.
        # 0->360 spectral order: R -> Y -> G -> C -> B -> M -> R
        stops = [
            (0.0, QColor(255, 0, 0)),       # Red
            (0.166, QColor(255, 255, 0)),   # Yellow
            (0.333, QColor(0, 255, 0)),     # Green
            (0.5, QColor(0, 255, 255)),     # Cyan
            (0.666, QColor(0, 0, 255)),     # Blue
            (0.833, QColor(255, 0, 255)),   # Magenta
            (1.0, QColor(255, 0, 0))        # Red
        ]
        
        # Use QGradient stops
        for pos, color in stops:
            grad.setColorAt(pos, color)
            
        painter.fillRect(0, 0, w, h, grad)
        
        # Cursor
        # Hue 0..360 maps to 0..h
        if self._hue < 0: self._hue = 0
        y_pos = (self._hue / 360.0) * h
        
        painter.setRenderHint(QPainter.Antialiasing, True)
        painter.setPen(QPen(Qt.black, 2))
        painter.drawRect(0, int(y_pos)-2, w, 4)
        painter.setPen(QPen(Qt.white, 2))
        painter.drawLine(0, int(y_pos), w, int(y_pos))

    def mousePressEvent(self, event: QMouseEvent):
        self._handleMouse(event.position())

    def mouseMoveEvent(self, event: QMouseEvent):
        if event.buttons() & Qt.LeftButton:
            self._handleMouse(event.position())

    def _handleMouse(self, pos: QPointF):
        h_val = self.height()
        if h_val == 0: return
        
        y = max(0.0, min(float(h_val), pos.y()))
        
        # 0 at top, 360 at bottom
        self._hue = (y / h_val) * 360.0
        
        self.update()
        self.hueChanged.emit(self._hue)


class ModernColorDialog(QDialog):
    def __init__(self, initial: QColor = Qt.white, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Pick Color")
        self.setWindowFlags(self.windowFlags() & ~Qt.WindowContextHelpButtonHint)
        self.setAttribute(Qt.WA_DeleteOnClose)
        
        # Increase window size to prevent overlapping on high DPI displays
        self.setFixedSize(640, 600)
        
        if not initial.isValid():
            initial = QColor("#007acc")
            
        self._color = initial
        
        # Main Layout
        self.main_layout = QHBoxLayout(self)
        self.main_layout.setContentsMargins(20, 20, 20, 20)
        self.main_layout.setSpacing(20)
        
        # Styling
        self.setStyleSheet(f"""
            QDialog {{
                background-color: {DARK_THEME_COLORS.background_primary};
                color: {DARK_THEME_COLORS.text_primary};
            }}
            QLabel {{
                color: {DARK_THEME_COLORS.text_secondary};
                font-family: 'Segoe UI', sans-serif;
                font-size: 14px;
                font-weight: 500;
            }}
            QLineEdit {{
                background-color: {DARK_THEME_COLORS.input_background};
                border: 1px solid {DARK_THEME_COLORS.input_border};
                border-radius: 4px;
                color: {DARK_THEME_COLORS.text_inverse};
                padding: 8px;
                font-size: 14px;
                font-family: 'Consolas', monospace;
                selection-background-color: {DARK_THEME_COLORS.accent_primary};
            }}
            QLineEdit:focus {{
                border: 1px solid {DARK_THEME_COLORS.accent_primary};
            }}
            QSpinBox {{
                background-color: {DARK_THEME_COLORS.input_background};
                border: 1px solid {DARK_THEME_COLORS.input_border};
                border-radius: 4px;
                color: {DARK_THEME_COLORS.text_inverse};
                padding: 8px;
                font-size: 14px;
                min-width: 80px;
                min-height: 20px;
            }}
            QSpinBox::up-button, QSpinBox::down-button {{
                background-color: transparent;
                width: 0px; 
            }}
            QPushButton {{
                background-color: {DARK_THEME_COLORS.button_background};
                color: white;
                border: none;
                border-radius: 4px;
                padding: 8px 16px;
                font-weight: 600;
                font-size: 13px;
            }}
            QPushButton:hover {{
                background-color: {DARK_THEME_COLORS.button_hover};
            }}
            QPushButton#CancelBtn {{
                background-color: {DARK_THEME_COLORS.background_tertiary};
                color: {DARK_THEME_COLORS.text_primary};
                border: 1px solid {DARK_THEME_COLORS.border_medium};
            }}
            QPushButton#CancelBtn:hover {{
                background-color: {DARK_THEME_COLORS.background_hover};
            }}
        """)
        
        # Get initial HSV
        h, s, v, a = self._color.getHsv()
        if h < 0: h = 0 
        
        # --- Left Col: Color Map ---
        self.color_map = ColorMapWidget(float(h))
        self.color_map.setSatVal(s/255.0, v/255.0)
        # Slightly larger map since we have more vertical room
        self.color_map.setFixedSize(320, 440)
        
        # --- Mid Col: Hue Slider ---
        self.hue_slider = HueSlider(float(h))
        self.hue_slider.setMinimumHeight(440)
        
        # --- Right Col: Controls ---
        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(16)
        
        # Preview Header
        preview_label = QLabel("Preview")
        right_layout.addWidget(preview_label)
        
        preview_layout = QHBoxLayout()
        preview_layout.setSpacing(0)
        
        self.preview_new = QLabel()
        self.preview_new.setFixedSize(80, 50)
        self.preview_new.setStyleSheet(f"background-color: {self._color.name()}; border-top-left-radius: 4px; border-bottom-left-radius: 4px; border: 1px solid #444;")
        
        self.preview_old = QLabel()
        self.preview_old.setFixedSize(80, 50)
        self.preview_old.setStyleSheet(f"background-color: {self._color.name()}; border-top-right-radius: 4px; border-bottom-right-radius: 4px; border: 1px solid #444;")
        
        preview_layout.addWidget(self.preview_new)
        preview_layout.addWidget(self.preview_old)
        right_layout.addLayout(preview_layout)
        
        # Inputs: Hex
        hex_layout = QVBoxLayout()
        hex_layout.setSpacing(6)
        hex_layout.addWidget(QLabel("Hex Color"))
        self.hex_input = QLineEdit(self._color.name().upper())
        hex_layout.addWidget(self.hex_input)
        right_layout.addLayout(hex_layout)
        
        # Inputs: RGB
        self.spin_r = self._create_spinbox(255)
        self.spin_g = self._create_spinbox(255)
        self.spin_b = self._create_spinbox(255)
        
        rgb_group = QWidget()
        rgb_layout = QGridLayout(rgb_group)
        rgb_layout.setContentsMargins(0, 10, 0, 10) # Added vertical margins
        rgb_layout.setVerticalSpacing(12) # Increased vertical spacing
        rgb_layout.setHorizontalSpacing(10) # Increased horizontal spacing
        
        # RGB Labels with slightly distinct styling if needed, but main QLabel style covers it
        rgb_layout.addWidget(QLabel("R"), 0, 0)
        rgb_layout.addWidget(self.spin_r, 0, 1)
        rgb_layout.addWidget(QLabel("G"), 1, 0)
        rgb_layout.addWidget(self.spin_g, 1, 1)
        rgb_layout.addWidget(QLabel("B"), 2, 0)
        rgb_layout.addWidget(self.spin_b, 2, 1)
        
        right_layout.addWidget(rgb_group)
        
        # Swatches
        right_layout.addWidget(QLabel("Presets"))
        swatches_layout = QGridLayout()
        swatches_layout.setContentsMargins(0, 4, 0, 4)
        swatches_layout.setHorizontalSpacing(8)
        swatches_layout.setVerticalSpacing(8)
        
        presets = [
            "#ff4545", "#ffca28", "#8bc34a", "#29b6f6", 
            "#ab47bc", "#ef5350", "#ffffff", "#1e1e1e"
        ]
        
        for i, hex_code in enumerate(presets):
            btn = QPushButton()
            btn.setFixedSize(26, 26)
            btn.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
            btn.setCursor(Qt.PointingHandCursor)
            btn.setStyleSheet(f"background-color: {hex_code}; border: 1px solid #555; border-radius: 13px;")
            btn.clicked.connect(lambda _, c=hex_code: self.setColor(QColor(c)))
            swatches_layout.addWidget(btn, i // 4, i % 4)
            
        right_layout.addLayout(swatches_layout)
        
        right_layout.addStretch()
        
        # Action Buttons
        btn_layout = QHBoxLayout()
        btn_layout.setSpacing(12)
        self.btn_ok = QPushButton("OK")
        self.btn_cancel = QPushButton("Cancel")
        self.btn_cancel.setObjectName("CancelBtn")
        
        self.btn_ok.clicked.connect(self.accept)
        self.btn_cancel.clicked.connect(self.reject)
        
        btn_layout.addWidget(self.btn_cancel)
        btn_layout.addWidget(self.btn_ok)
        
        right_layout.addLayout(btn_layout)
        
        # Assemble
        self.main_layout.addWidget(self.color_map)
        self.main_layout.addWidget(self.hue_slider)
        self.main_layout.addWidget(right_panel)
        
        # Wiring
        self.color_map.colorChanged.connect(self._on_map_changed)
        self.hue_slider.hueChanged.connect(self._on_hue_changed)
        
        self.spin_r.valueChanged.connect(self._on_rgb_changed)
        self.spin_g.valueChanged.connect(self._on_rgb_changed)
        self.spin_b.valueChanged.connect(self._on_rgb_changed)
        
        self.hex_input.editingFinished.connect(self._on_hex_changed)
        
        # Initial sync
        self._update_all_from_color(initial)

    def _create_spinbox(self, max_val):
        sb = QSpinBox()
        sb.setRange(0, max_val)
        sb.setButtonSymbols(QSpinBox.NoButtons)
        sb.setAlignment(Qt.AlignCenter)
        return sb

    def _on_map_changed(self, color: QColor):
        self._color = color
        self._update_inputs()
        self._update_preview()

    def _on_hue_changed(self, hue: float):
        self.color_map.setHue(hue)
        # Preserve saturation and value from current color state
        # Note: we must respect the current Sat/Val positions on the map
        # But wait, color_map.setHue() updates the internal hue, but doesn't emit colorChanged immediately?
        # Let's check ColorMapWidget. It updates visual but doesn't emit.
        # So we need to calculate the new color here.
        
        # We use the S and V that are implicitly stored in the ColorMapWidget's cursor position.
        # Ideally, ColorMapWidget should just expose 'getCurrentColor()' that uses new Hue.
        # But we can reconstructed it:
        s = self.color_map._sat
        v = self.color_map._val
        
        new_color = QColor.fromHsvF(max(0.0, min(1.0, hue / 360.0)), s, v)
        self._color = new_color
        self._update_inputs()
        self._update_preview()
        
    def _on_rgb_changed(self, val=0):
        r = self.spin_r.value()
        g = self.spin_g.value()
        b = self.spin_b.value()
        self._color = QColor(r, g, b)
        self.hex_input.setText(self._color.name().upper())
        self._update_map_from_color(update_hue=True) # RGB might change hue
        self._update_preview()

    def _on_hex_changed(self):
        txt = self.hex_input.text()
        if QColor.isValidColor(txt):
            self.setColor(QColor(txt))
        else:
            self.hex_input.setText(self._color.name().upper())

    def setColor(self, color: QColor):
        self._color = color
        self._update_all_from_color(color)

    def _update_all_from_color(self, color):
        self._update_inputs()
        self._update_map_from_color(update_hue=True)
        self._update_preview()

    def _update_inputs(self):
        self.blockSignals(True)
        self.spin_r.blockSignals(True)
        self.spin_g.blockSignals(True)
        self.spin_b.blockSignals(True)
        
        self.spin_r.setValue(self._color.red())
        self.spin_g.setValue(self._color.green())
        self.spin_b.setValue(self._color.blue())
        self.hex_input.setText(self._color.name().upper())
        
        self.spin_r.blockSignals(False)
        self.spin_g.blockSignals(False)
        self.spin_b.blockSignals(False)
        self.blockSignals(False)

    def _update_map_from_color(self, update_hue=True):
        h, s, v, _ = self._color.getHsvF()
        if h < 0: h = 0
        
        hue_deg = h * 360.0
        
        self.color_map.blockSignals(True)
        if update_hue:
            self.color_map.setHue(hue_deg)
        self.color_map.setSatVal(s, v)
        self.color_map.blockSignals(False)
        
        if update_hue:
            self.hue_slider.blockSignals(True)
            self.hue_slider.setHue(hue_deg)
            self.hue_slider.blockSignals(False)

    def _update_preview(self):
        self.preview_new.setStyleSheet(f"background-color: {self._color.name()}; border-top-left-radius: 4px; border-bottom-left-radius: 4px; border: 1px solid #444;")

    def currentColor(self):
        return self._color

    @staticmethod
    def getColor(initial: QColor, parent=None, title="Pick Color") -> QColor:
        dlg = ModernColorDialog(initial, parent)
        dlg.setWindowTitle(title)
        if dlg.exec():
            return dlg.currentColor()
        return QColor() # Invalid color
