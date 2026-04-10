"""Zero-widget painted editors for NodeItem inline properties.

Each editor is drawn directly in NodeItem.paint() using QPainter calls.
No QWidget, no QGraphicsProxyWidget — just pixels. This eliminates the
per-widget overhead that causes viewport lag during hover, drag, and pan.

Interactive behavior (click, drag, type) is handled by forwarding mouse
events from NodeItem to the appropriate painted editor.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Callable, List, Optional, Tuple

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
)
from PySide6.QtWidgets import (
    QMenu,
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QScrollArea,
    QCheckBox,
    QRadioButton,
    QButtonGroup,
    QPushButton,
    QLabel,
)

if TYPE_CHECKING:
    from PySide6.QtWidgets import QGraphicsItem


# ── Theme constants (match NodeItem Blender theme) ────────────────────────────

_FONT_FAMILY = "Segoe UI"
_LABEL_SIZE = 8           # px, for muted property labels
_VALUE_SIZE = 9           # px, for control text
_CORNER = 4               # px, universal corner radius for controls
_CTRL_HEIGHT = 22         # px, standard control height
_LABEL_HEIGHT = 14        # px, label row above control
_GAP = 4                  # px, between label and control

# Colors
_BG_IDLE = QColor("#1e1e1e")
_BG_HOVER = QColor("#252525")
_BG_PRESSED = QColor("#1a1a1a")
_BORDER_IDLE = QColor("#2a2a2a")
_BORDER_HOVER = QColor("#4a6fa5")
_BORDER_ACTIVE = QColor("#5a8fd5")
_TEXT_PRIMARY = QColor("#e0e0e0")
_TEXT_SECONDARY = QColor("#a0a0a0")
_TEXT_BRIGHT = QColor("#ffffff")
_FILL_START = QColor("#3a6098")
_FILL_END = QColor("#4a7ab8")
_TOGGLE_ON = QColor("#4a7ab5")
_TOGGLE_OFF = QColor("#3a3a3a")
_TOGGLE_KNOB = QColor("#e8e8e8")
_CHEVRON_COLOR = QColor("#808080")

# Fonts (created once, reused)
_label_font = QFont(_FONT_FAMILY, _LABEL_SIZE)
_label_font.setWeight(QFont.Medium)
_value_font = QFont(_FONT_FAMILY, _VALUE_SIZE)
_value_font_bold = QFont(_FONT_FAMILY, _VALUE_SIZE, QFont.Bold)


# ── Base class ────────────────────────────────────────────────────────────────

class PaintedEditorBase(ABC):
    """Abstract base for zero-widget painted editors.

    Each editor paints itself, hit-tests mouse events, and notifies the
    node when the value changes via a callback.
    """

    # Height consumed by this editor (label + control + gap).
    # Subclasses may override for different layouts.
    TOTAL_HEIGHT: int = _LABEL_HEIGHT + _CTRL_HEIGHT + _GAP

    def __init__(
        self,
        prop_key: str,
        label: str,
        on_value_changed: Optional[Callable[[str, str], None]] = None,
    ) -> None:
        self.prop_key = prop_key
        self.label = self._clean_label(label)
        self.on_value_changed = on_value_changed
        # Layout rect set during paint (control area only, for hit-testing)
        self._ctrl_rect = QRectF()
        self._hovered = False

    # ── Public API ──

    @abstractmethod
    def get_value(self) -> str:
        """Return current value as a string (matches node properties format)."""

    @abstractmethod
    def set_value(self, value: str) -> None:
        """Set current value from a property string."""

    @abstractmethod
    def paint(self, painter: QPainter, x: float, y: float, w: float) -> float:
        """Paint the editor at (x, y) with width w. Return total height consumed."""

    def hit_test(self, pos: QPointF) -> bool:
        """Return True if pos falls within the interactive control area."""
        return self._ctrl_rect.contains(pos)

    def set_hover(self, hovered: bool) -> bool:
        """Update hover state. Return True if visual state changed (needs repaint)."""
        if hovered != self._hovered:
            self._hovered = hovered
            return True
        return False

    def handle_press(self, pos: QPointF, node_item: "QGraphicsItem") -> bool:
        """Handle mouse press. Return True if the event was consumed."""
        return False

    def handle_move(self, pos: QPointF, node_item: "QGraphicsItem") -> bool:
        """Handle mouse move (during drag). Return True if consumed."""
        return False

    def handle_release(self, pos: QPointF, node_item: "QGraphicsItem") -> bool:
        """Handle mouse release. Return True if consumed."""
        return False

    def handle_double_click(self, pos: QPointF, node_item: "QGraphicsItem") -> bool:
        """Handle mouse double-click. Return True if consumed."""
        return False

    # ── Helpers ──

    def _notify_changed(self) -> None:
        """Notify the node that this property's value changed."""
        if self.on_value_changed:
            self.on_value_changed(self.prop_key, self.get_value())

    def _paint_label(self, painter: QPainter, x: float, y: float, w: float) -> None:
        """Paint the muted label row above the control."""
        painter.setPen(_TEXT_SECONDARY)
        painter.setFont(_label_font)
        painter.drawText(QRectF(x, y, w, _LABEL_HEIGHT), Qt.AlignLeft | Qt.AlignVCenter, self.label)

    @staticmethod
    def _clean_label(text: str) -> str:
        """Strip parenthetical notes and trailing colons from a label."""
        if "(" in text:
            text = text.split("(")[0].strip()
        if text.endswith(":"):
            text = text[:-1]
        return text

    @staticmethod
    def _draw_rounded_control(
        painter: QPainter,
        rect: QRectF,
        bg: QColor,
        border: QColor,
        radius: float = _CORNER,
    ) -> None:
        """Draw a rounded control background with border."""
        path = QPainterPath()
        path.addRoundedRect(rect, radius, radius)
        painter.setPen(QPen(border, 1.0))
        painter.setBrush(QBrush(bg))
        painter.drawPath(path)

    @staticmethod
    def _draw_inner_shadow(painter: QPainter, rect: QRectF) -> None:
        """Draw a subtle 1px inner shadow at the top of a control for depth."""
        painter.setPen(QPen(QColor(0, 0, 0, 35), 1.0))
        painter.drawLine(
            QPointF(rect.left() + _CORNER, rect.top() + 1),
            QPointF(rect.right() - _CORNER, rect.top() + 1),
        )


# ── PaintedDropdown ───────────────────────────────────────────────────────────

class PaintedDropdown(PaintedEditorBase):
    """Painted combo-box: rounded rect with selected value + chevron.

    On click, opens a QMenu positioned at the control. No proxy widget.
    """

    def __init__(
        self,
        prop_key: str,
        label: str,
        options: List[str],
        default: str = "",
        on_value_changed: Optional[Callable[[str, str], None]] = None,
    ) -> None:
        super().__init__(prop_key, label, on_value_changed)
        self.options = list(options)
        self._value = default or (options[0] if options else "")

    def get_value(self) -> str:
        return self._value

    def set_value(self, value: str) -> None:
        self._value = value

    def paint(self, painter: QPainter, x: float, y: float, w: float) -> float:
        self._paint_label(painter, x, y, w)

        ctrl_y = y + _LABEL_HEIGHT + _GAP
        ctrl_rect = QRectF(x, ctrl_y, w, _CTRL_HEIGHT)
        self._ctrl_rect = ctrl_rect

        bg = _BG_HOVER if self._hovered else _BG_IDLE
        border = _BORDER_HOVER if self._hovered else _BORDER_IDLE
        self._draw_rounded_control(painter, ctrl_rect, bg, border)
        self._draw_inner_shadow(painter, ctrl_rect)

        # Value text (truncated with ellipsis if needed)
        painter.setPen(_TEXT_PRIMARY)
        painter.setFont(_value_font)
        text_rect = ctrl_rect.adjusted(8, 0, -22, 0)
        display = self._value if len(self._value) <= 24 else self._value[:21] + "..."
        painter.drawText(text_rect, Qt.AlignLeft | Qt.AlignVCenter, display)

        # Chevron arrow (clean V shape)
        self._draw_chevron(painter, ctrl_rect)

        return self.TOTAL_HEIGHT

    def handle_press(self, pos: QPointF, node_item: "QGraphicsItem") -> bool:
        if not self.hit_test(pos):
            return False
        self._show_menu(node_item)
        return True

    def _show_menu(self, node_item: "QGraphicsItem") -> None:
        """Open a QMenu at the control position in screen coordinates."""
        menu = QMenu()
        menu.setWindowFlags(menu.windowFlags() | Qt.WindowStaysOnTopHint)
        menu.setStyleSheet(_MENU_STYLESHEET)

        for opt in self.options:
            action = menu.addAction(opt)
            action.setCheckable(True)
            action.setChecked(opt == self._value)

        # Map control bottom-left to screen coordinates
        scene = node_item.scene()
        if scene and scene.views():
            view = scene.views()[0]
            scene_pos = node_item.mapToScene(self._ctrl_rect.bottomLeft())
            view_pos = view.mapFromScene(scene_pos)
            screen_pos = view.viewport().mapToGlobal(view_pos)
        else:
            screen_pos = None

        chosen = menu.exec(screen_pos) if screen_pos else menu.exec()
        if chosen and chosen.text() != self._value:
            self._value = chosen.text()
            self._notify_changed()

    @staticmethod
    def _draw_chevron(painter: QPainter, rect: QRectF) -> None:
        """Draw a small down-chevron on the right side of the control."""
        cx = rect.right() - 12
        cy = rect.center().y()
        path = QPainterPath()
        path.moveTo(cx - 4, cy - 2)
        path.lineTo(cx, cy + 2)
        path.lineTo(cx + 4, cy - 2)
        painter.setPen(QPen(_CHEVRON_COLOR, 1.5))
        painter.setBrush(Qt.NoBrush)
        painter.drawPath(path)


# ── PaintedSlider ─────────────────────────────────────────────────────────────

class PaintedSlider(PaintedEditorBase):
    """Blender-style slider: rounded track with gradient fill bar.

    Click-drag to scrub. Double-click to type a custom value.
    Label on left, value on right.
    """

    def __init__(
        self,
        prop_key: str,
        label: str,
        value: float = 0.0,
        min_val: float = 0.0,
        max_val: float = 100.0,
        is_float: bool = False,
        decimals: int = 0,
        snap_step: float = 0,
        on_value_changed: Optional[Callable[[str, str], None]] = None,
    ) -> None:
        super().__init__(prop_key, label, on_value_changed)
        self._value = value
        self.min_val = min_val
        self.max_val = max_val
        self.is_float = is_float
        self.decimals = decimals
        self.snap_step = snap_step
        self._dragging = False
        self._editing = False
        self._edit_proxy = None  # temporary QGraphicsProxyWidget during editing

    def get_value(self) -> str:
        if self.is_float:
            return f"{self._value:.{self.decimals}f}"
        return str(int(self._value))

    def set_value(self, value: str) -> None:
        try:
            v = float(value) if value else float(self.min_val)
            self._value = max(self.min_val, min(self.max_val, v))
            if not self.is_float:
                self._value = round(self._value)
        except (ValueError, TypeError):
            pass

    def paint(self, painter: QPainter, x: float, y: float, w: float) -> float:
        self._paint_label(painter, x, y, w)

        ctrl_y = y + _LABEL_HEIGHT + _GAP
        ctrl_rect = QRectF(x, ctrl_y, w, _CTRL_HEIGHT)
        self._ctrl_rect = ctrl_rect

        # When editing via double-click, the QLineEdit proxy covers this area
        if self._editing:
            return self.TOTAL_HEIGHT

        bg = _BG_IDLE
        border = _BORDER_HOVER if (self._hovered or self._dragging) else _BORDER_IDLE
        self._draw_rounded_control(painter, ctrl_rect, bg, border)

        # Fill bar
        frac = self._fraction()
        fill_w = max(0.0, (w - 2) * frac)
        if fill_w > 1:
            fill_rect = QRectF(x + 1, ctrl_y + 1, fill_w, _CTRL_HEIGHT - 2)
            grad = QLinearGradient(fill_rect.topLeft(), fill_rect.topRight())
            grad.setColorAt(0, _FILL_START)
            grad.setColorAt(1, _FILL_END)
            clip = QPainterPath()
            clip.addRoundedRect(
                ctrl_rect.adjusted(1, 1, -1, -1), _CORNER - 1, _CORNER - 1
            )
            painter.save()
            painter.setClipPath(clip)
            painter.setPen(Qt.NoPen)
            painter.setBrush(QBrush(grad))
            painter.drawRect(fill_rect)
            painter.restore()

        # Label on left, value on right (drawn ON the slider bar)
        painter.setFont(_value_font)
        text_rect = ctrl_rect.adjusted(8, 0, -8, 0)
        painter.setPen(_TEXT_SECONDARY)
        painter.drawText(text_rect, Qt.AlignLeft | Qt.AlignVCenter, self.label)
        painter.setPen(_TEXT_BRIGHT)
        painter.setFont(_value_font_bold)
        painter.drawText(text_rect, Qt.AlignRight | Qt.AlignVCenter, self.get_value())

        return self.TOTAL_HEIGHT

    # ── Interaction ──

    def handle_press(self, pos: QPointF, node_item: "QGraphicsItem") -> bool:
        if not self.hit_test(pos):
            return False
        self._dragging = True
        self._update_from_x(pos.x())
        return True

    def handle_move(self, pos: QPointF, node_item: "QGraphicsItem") -> bool:
        if not self._dragging:
            return False
        self._update_from_x(pos.x())
        return True

    def handle_release(self, pos: QPointF, node_item: "QGraphicsItem") -> bool:
        if not self._dragging:
            return False
        self._dragging = False
        self._notify_changed()
        return True

    def handle_double_click(self, pos: QPointF, node_item: "QGraphicsItem") -> bool:
        """Double-click opens a temporary QLineEdit for custom value entry."""
        if not self.hit_test(pos):
            return False
        if self._editing:
            return False
        self._start_value_editing(node_item)
        return True

    def _start_value_editing(self, node_item: "QGraphicsItem") -> None:
        """Spawn a one-shot QLineEdit proxy on top of the slider for manual entry."""
        from PySide6.QtWidgets import QGraphicsProxyWidget, QLineEdit as QLE
        from PySide6.QtGui import QDoubleValidator, QIntValidator

        self._editing = True
        self._dragging = False  # cancel any in-progress drag

        line_edit = QLE(self.get_value())
        line_edit.setFixedHeight(int(self._ctrl_rect.height()))
        line_edit.setFixedWidth(int(self._ctrl_rect.width()))
        line_edit.setStyleSheet("""
            QLineEdit {
                background-color: #1a1a1a;
                border: 1px solid #4a6fa5;
                border-radius: 3px;
                padding: 2px 8px;
                color: #ffffff;
                font-size: 11px;
                font-family: Segoe UI;
            }
        """)
        line_edit.setAlignment(Qt.AlignCenter)

        if self.is_float:
            validator = QDoubleValidator(self.min_val, self.max_val, self.decimals)
            validator.setNotation(QDoubleValidator.StandardNotation)
            line_edit.setValidator(validator)
        else:
            line_edit.setValidator(QIntValidator(int(self.min_val), int(self.max_val)))

        line_edit.selectAll()

        proxy = QGraphicsProxyWidget(node_item)
        proxy.setWidget(line_edit)
        proxy.setPos(self._ctrl_rect.topLeft())
        proxy.setZValue(100)
        self._edit_proxy = proxy

        def finish() -> None:
            if not self._editing:
                return
            text = line_edit.text().strip()
            self._editing = False
            if proxy.scene():
                proxy.scene().removeItem(proxy)
            self._edit_proxy = None

            if text:
                try:
                    new_val = float(text)
                    new_val = max(self.min_val, min(self.max_val, new_val))
                    if self.snap_step > 0:
                        new_val = round(new_val / self.snap_step) * self.snap_step
                    if not self.is_float:
                        new_val = round(new_val)
                    if new_val != self._value:
                        self._value = new_val
                        self._notify_changed()
                except ValueError:
                    pass

            node_item.update()

        line_edit.editingFinished.connect(finish)
        # Commit on focus loss even when text is unchanged.
        original_focus_out = line_edit.focusOutEvent
        def _focus_out(event):
            original_focus_out(event)
            finish()
        line_edit.focusOutEvent = _focus_out
        line_edit.setFocus()
        node_item.update()

    # ── Helpers ──

    def _fraction(self) -> float:
        rng = self.max_val - self.min_val
        if rng <= 0:
            return 0.0
        return max(0.0, min(1.0, (self._value - self.min_val) / rng))

    def _update_from_x(self, mouse_x: float) -> None:
        """Update value based on mouse X position relative to the control rect."""
        if self._ctrl_rect.width() <= 0:
            return
        frac = max(0.0, min(1.0, (mouse_x - self._ctrl_rect.left()) / self._ctrl_rect.width()))
        new_val = self.min_val + frac * (self.max_val - self.min_val)
        if self.snap_step > 0:
            new_val = round(new_val / self.snap_step) * self.snap_step
        if not self.is_float:
            new_val = round(new_val)
        new_val = max(self.min_val, min(self.max_val, new_val))
        if new_val != self._value:
            self._value = new_val
            self._notify_changed()


# ── PaintedCheckbox ───────────────────────────────────────────────────────────

class PaintedCheckbox(PaintedEditorBase):
    """Modern toggle switch (iOS-style) instead of a square checkbox.

    Rounded pill track with a sliding knob indicator.
    """

    TOTAL_HEIGHT = 28  # Slightly less than label + control since there's no label row

    def __init__(
        self,
        prop_key: str,
        label: str,
        checked: bool = False,
        on_value_changed: Optional[Callable[[str, str], None]] = None,
    ) -> None:
        super().__init__(prop_key, label, on_value_changed)
        self._checked = checked

    def get_value(self) -> str:
        return "true" if self._checked else "false"

    def set_value(self, value: str) -> None:
        self._checked = value.lower() in ("true", "1", "yes")

    def paint(self, painter: QPainter, x: float, y: float, w: float) -> float:
        total_h = self.TOTAL_HEIGHT
        ctrl_rect = QRectF(x, y, w, total_h)
        self._ctrl_rect = ctrl_rect

        # Toggle track
        track_w = 36
        track_h = 18
        track_x = x + 4
        track_y = y + (total_h - track_h) / 2
        track_rect = QRectF(track_x, track_y, track_w, track_h)
        track_radius = track_h / 2

        track_color = _TOGGLE_ON if self._checked else _TOGGLE_OFF
        border = _BORDER_HOVER if self._hovered else _BORDER_IDLE
        path = QPainterPath()
        path.addRoundedRect(track_rect, track_radius, track_radius)
        painter.setPen(QPen(border, 1.0))
        painter.setBrush(QBrush(track_color))
        painter.drawPath(path)

        # Knob
        knob_r = (track_h - 6) / 2
        knob_cx = track_x + track_w - knob_r - 4 if self._checked else track_x + knob_r + 4
        knob_cy = track_y + track_h / 2
        painter.setPen(Qt.NoPen)
        painter.setBrush(QBrush(_TOGGLE_KNOB))
        painter.drawEllipse(QPointF(knob_cx, knob_cy), knob_r, knob_r)

        # Label to the right of the toggle
        label_x = track_x + track_w + 10
        painter.setPen(_TEXT_PRIMARY)
        painter.setFont(_value_font)
        label_rect = QRectF(label_x, y, w - (label_x - x), total_h)
        painter.drawText(label_rect, Qt.AlignLeft | Qt.AlignVCenter, self.label)

        return total_h

    def handle_press(self, pos: QPointF, node_item: "QGraphicsItem") -> bool:
        if not self.hit_test(pos):
            return False
        self._checked = not self._checked
        self._notify_changed()
        return True


# ── PaintedColumnSelector ─────────────────────────────────────────────────────

class PaintedColumnSelector(PaintedEditorBase):
    """Painted single-column selector with a column icon.

    Click opens a QMenu listing available columns (fetched lazily from the node).
    Also accepts drag-and-drop of COLUMN_MIME_TYPE (handled by NodeItem.dropEvent).
    """

    def __init__(
        self,
        prop_key: str,
        label: str,
        default: str = "",
        column_source: Optional[Callable[[], List[str]]] = None,
        on_value_changed: Optional[Callable[[str, str], None]] = None,
    ) -> None:
        super().__init__(prop_key, label, on_value_changed)
        self._value = default or ""
        self._column_source = column_source  # callable that returns list of column names

    def get_value(self) -> str:
        return self._value

    def set_value(self, value: str) -> None:
        self._value = value or ""

    def paint(self, painter: QPainter, x: float, y: float, w: float) -> float:
        self._paint_label(painter, x, y, w)

        ctrl_y = y + _LABEL_HEIGHT + _GAP
        ctrl_rect = QRectF(x, ctrl_y, w, _CTRL_HEIGHT)
        self._ctrl_rect = ctrl_rect

        bg = _BG_HOVER if self._hovered else _BG_IDLE
        border = _BORDER_HOVER if self._hovered else _BORDER_IDLE
        self._draw_rounded_control(painter, ctrl_rect, bg, border)
        self._draw_inner_shadow(painter, ctrl_rect)

        # Column icon (small grid-like symbol)
        icon_x = x + 7
        icon_cy = ctrl_rect.center().y()
        painter.setPen(QPen(QColor("#5a9fd4"), 1.2))
        for dy in (-3, 0, 3):
            painter.drawLine(QPointF(icon_x, icon_cy + dy), QPointF(icon_x + 5, icon_cy + dy))

        # Value text
        display = self._value if self._value else "— Select —"
        if len(display) > 22:
            display = display[:19] + "..."
        color = _TEXT_PRIMARY if self._value else _TEXT_SECONDARY
        painter.setPen(color)
        painter.setFont(_value_font)
        text_rect = ctrl_rect.adjusted(18, 0, -22, 0)
        painter.drawText(text_rect, Qt.AlignLeft | Qt.AlignVCenter, display)

        # Chevron
        PaintedDropdown._draw_chevron(painter, ctrl_rect)

        return self.TOTAL_HEIGHT

    def handle_press(self, pos: QPointF, node_item: "QGraphicsItem") -> bool:
        if not self.hit_test(pos):
            return False
        self._show_column_menu(node_item)
        return True

    def _show_column_menu(self, node_item: "QGraphicsItem") -> None:
        """Open a scrollable single-column selector popup (radio list), like the old UI."""
        columns = self._column_source() if self._column_source else []

        # Create popup dialog
        popup = QWidget()
        popup.setWindowFlags(Qt.Popup | Qt.FramelessWindowHint)
        popup.setStyleSheet(
            """
            QWidget {
                background-color: #252526;
                border: 1px solid #4a6fa5;
                border-radius: 4px;
            }
        """
        )

        layout = QVBoxLayout(popup)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(4)

        # Title
        title_label = QLabel("Select Target Feature:")
        title_label.setStyleSheet(
            "color: #e0e0e0; font-size: 11px; font-weight: bold; border: none;"
        )
        layout.addWidget(title_label)

        # Scroll area for radio buttons
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setMaximumHeight(220)
        scroll.setStyleSheet(
            """
            QScrollArea {
                border: none;
                background: transparent;
            }
            QScrollArea > QWidget > QWidget {
                background: transparent;
            }
        """
        )

        radio_container = QWidget()
        radio_container.setStyleSheet("background: transparent; border: none;")
        radio_layout = QVBoxLayout(radio_container)
        radio_layout.setContentsMargins(0, 0, 0, 0)
        radio_layout.setSpacing(2)

        button_group = QButtonGroup(popup)  # prevent GC

        if columns:
            for col in columns:
                radio = QRadioButton(col)
                radio.setChecked(col == self._value)
                radio.setStyleSheet(
                    """
                    QRadioButton {
                        color: #c0c0c0;
                        font-size: 10px;
                        background: transparent;
                        padding: 4px;
                        border: none;
                    }
                    QRadioButton:hover {
                        background-color: #2a2d2e;
                    }
                    QRadioButton::indicator {
                        width: 14px;
                        height: 14px;
                        border: 1px solid #2a2a2a;
                        border-radius: 7px;
                        background-color: #1e1e1e;
                    }
                    QRadioButton::indicator:checked {
                        background-color: #4a6fa5;
                        border-color: #4a6fa5;
                    }
                """
                )
                radio_layout.addWidget(radio)
                button_group.addButton(radio)
        else:
            no_cols_label = QLabel("No columns available.\nConnect a dataset first.")
            no_cols_label.setStyleSheet(
                "color: #888888; font-size: 10px; border: none;"
            )
            no_cols_label.setAlignment(Qt.AlignCenter)
            radio_layout.addWidget(no_cols_label)

        radio_layout.addStretch()
        scroll.setWidget(radio_container)
        layout.addWidget(scroll)

        # Button row: None + spacer + OK
        button_layout = QHBoxLayout()
        button_layout.setSpacing(8)

        none_btn = QPushButton("None")
        none_btn.setFixedHeight(24)
        none_btn.setStyleSheet(
            """
            QPushButton {
                background-color: #2d2d30;
                border: 1px solid #3e3e42;
                border-radius: 3px;
                color: #c0c0c0;
                font-size: 10px;
                padding: 2px 8px;
            }
            QPushButton:hover {
                background-color: #3e3e42;
            }
        """
        )

        def on_none() -> None:
            self._value = ""
            self._notify_changed()
            popup.close()

        none_btn.clicked.connect(on_none)
        button_layout.addWidget(none_btn)
        button_layout.addStretch()

        ok_btn = QPushButton("OK")
        ok_btn.setFixedHeight(26)
        ok_btn.setStyleSheet(
            """
            QPushButton {
                background-color: #4a6fa5;
                border: none;
                border-radius: 3px;
                color: #ffffff;
                font-size: 11px;
                font-weight: bold;
                padding: 4px 16px;
            }
            QPushButton:hover {
                background-color: #5a7fb5;
            }
            QPushButton:pressed {
                background-color: #3a5f95;
            }
        """
        )

        def on_ok() -> None:
            selected_btn = button_group.checkedButton()
            new_val = selected_btn.text() if selected_btn else self._value
            if new_val != self._value:
                self._value = new_val
                self._notify_changed()
            popup.close()

        ok_btn.clicked.connect(on_ok)
        button_layout.addWidget(ok_btn)

        layout.addLayout(button_layout)

        # Position popup under the control using node_item/view coordinates
        scene = node_item.scene()
        if scene and scene.views():
            view = scene.views()[0]
            scene_pos = node_item.mapToScene(self._ctrl_rect.bottomLeft())
            view_pos = view.mapFromScene(scene_pos)
            global_pos = view.viewport().mapToGlobal(view_pos)
        else:
            global_pos = None

        if global_pos is not None:
            popup.move(global_pos)
        popup.setMinimumWidth(max(220, int(self._ctrl_rect.width())))
        popup.adjustSize()
        popup.show()


# ── PaintedMultiColumnSelector ────────────────────────────────────────────────

class PaintedMultiColumnSelector(PaintedEditorBase):
    """Painted multi-column selector — shows summary text, click opens checkbox popup."""

    def __init__(
        self,
        prop_key: str,
        label: str,
        default: str = "",
        column_source: Optional[Callable[[], List[str]]] = None,
        use_json_format: bool = False,
        on_value_changed: Optional[Callable[[str, str], None]] = None,
    ) -> None:
        super().__init__(prop_key, label, on_value_changed)
        self._raw_value = default or ""
        self._column_source = column_source
        self._use_json_format = use_json_format

    def get_value(self) -> str:
        return self._raw_value

    def set_value(self, value: str) -> None:
        self._raw_value = value or ""

    def _selected_list(self) -> List[str]:
        import json as _json
        raw = self._raw_value
        if not raw:
            return []
        if raw.startswith("["):
            try:
                parsed = _json.loads(raw)
                return [str(c) for c in parsed] if isinstance(parsed, list) else []
            except Exception:
                pass
        return [c.strip() for c in raw.split(",") if c.strip()]

    def _summary_text(self) -> str:
        cols = self._selected_list()
        if not cols:
            return "— Select Columns —"
        if len(cols) == 1:
            return cols[0]
        if len(cols) <= 3:
            return ", ".join(cols)
        return f"{len(cols)} columns selected"

    def paint(self, painter: QPainter, x: float, y: float, w: float) -> float:
        self._paint_label(painter, x, y, w)

        ctrl_y = y + _LABEL_HEIGHT + _GAP
        ctrl_rect = QRectF(x, ctrl_y, w, _CTRL_HEIGHT)
        self._ctrl_rect = ctrl_rect

        bg = _BG_HOVER if self._hovered else _BG_IDLE
        border = _BORDER_HOVER if self._hovered else _BORDER_IDLE
        self._draw_rounded_control(painter, ctrl_rect, bg, border)
        self._draw_inner_shadow(painter, ctrl_rect)

        # Summary text
        summary = self._summary_text()
        if len(summary) > 28:
            summary = summary[:25] + "..."
        selected = self._selected_list()
        color = _TEXT_PRIMARY if selected else _TEXT_SECONDARY
        painter.setPen(color)
        painter.setFont(_value_font)
        text_rect = ctrl_rect.adjusted(8, 0, -22, 0)
        painter.drawText(text_rect, Qt.AlignLeft | Qt.AlignVCenter, summary)

        PaintedDropdown._draw_chevron(painter, ctrl_rect)
        return self.TOTAL_HEIGHT

    def handle_press(self, pos: QPointF, node_item: "QGraphicsItem") -> bool:
        if not self.hit_test(pos):
            return False
        self._show_popup(node_item)
        return True

    def _show_popup(self, node_item: "QGraphicsItem") -> None:
        """Show the multi-column selection popup (scrollable checkboxes)."""
        import json as _json

        columns = self._column_source() if self._column_source else []
        selected = set(self._selected_list())

        popup = QWidget()
        popup.setWindowFlags(Qt.Popup | Qt.FramelessWindowHint)
        popup.setStyleSheet(
            """
            QWidget {
                background-color: #252526;
                border: 1px solid #4a6fa5;
                border-radius: 4px;
            }
        """
        )

        layout = QVBoxLayout(popup)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(4)

        title_label = QLabel("Select Columns:")
        title_label.setStyleSheet(
            "color: #e0e0e0; font-size: 11px; font-weight: bold; border: none;"
        )
        layout.addWidget(title_label)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setMaximumHeight(220)
        scroll.setStyleSheet(
            """
            QScrollArea {
                border: none;
                background: transparent;
            }
            QScrollArea > QWidget > QWidget {
                background: transparent;
            }
        """
        )

        checkbox_container = QWidget()
        checkbox_container.setStyleSheet("background: transparent; border: none;")
        checkbox_layout = QVBoxLayout(checkbox_container)
        checkbox_layout.setContentsMargins(0, 0, 0, 0)
        checkbox_layout.setSpacing(2)

        checkboxes: dict[str, QCheckBox] = {}

        if columns:
            for col in columns:
                cb = QCheckBox(col)
                cb.setChecked(col in selected)
                cb.setStyleSheet(
                    """
                    QCheckBox {
                        color: #c0c0c0;
                        font-size: 10px;
                        background: transparent;
                        padding: 4px;
                        border: none;
                    }
                    QCheckBox:hover {
                        background-color: #2a2d2e;
                    }
                    QCheckBox::indicator {
                        width: 14px;
                        height: 14px;
                        border: 1px solid #2a2a2a;
                        border-radius: 2px;
                        background-color: #1e1e1e;
                    }
                    QCheckBox::indicator:hover {
                        border-color: #4a6fa5;
                    }
                    QCheckBox::indicator:checked {
                        background-color: #4a6fa5;
                        border-color: #4a6fa5;
                    }
                """
                )
                checkbox_layout.addWidget(cb)
                checkboxes[col] = cb
        else:
            no_cols_label = QLabel("No columns available.\nConnect a dataset first.")
            no_cols_label.setStyleSheet(
                "color: #888888; font-size: 10px; border: none;"
            )
            no_cols_label.setAlignment(Qt.AlignCenter)
            checkbox_layout.addWidget(no_cols_label)

        checkbox_layout.addStretch()
        scroll.setWidget(checkbox_container)
        layout.addWidget(scroll)

        # Button row: All / None / OK
        button_layout = QHBoxLayout()
        button_layout.setSpacing(8)

        select_all_btn = QPushButton("All")
        select_all_btn.setFixedHeight(24)
        select_all_btn.setStyleSheet(
            """
            QPushButton {
                background-color: #2d2d30;
                border: 1px solid #3e3e42;
                border-radius: 3px;
                color: #c0c0c0;
                font-size: 10px;
                padding: 2px 8px;
            }
            QPushButton:hover {
                background-color: #3e3e42;
            }
        """
        )

        def select_all() -> None:
            for cb in checkboxes.values():
                cb.setChecked(True)

        select_all_btn.clicked.connect(select_all)
        button_layout.addWidget(select_all_btn)

        select_none_btn = QPushButton("None")
        select_none_btn.setFixedHeight(24)
        select_none_btn.setStyleSheet(select_all_btn.styleSheet())

        def select_none() -> None:
            for cb in checkboxes.values():
                cb.setChecked(False)

        select_none_btn.clicked.connect(select_none)
        button_layout.addWidget(select_none_btn)

        button_layout.addStretch()

        ok_btn = QPushButton("OK")
        ok_btn.setFixedHeight(26)
        ok_btn.setStyleSheet(
            """
            QPushButton {
                background-color: #4a6fa5;
                border: none;
                border-radius: 3px;
                color: #ffffff;
                font-size: 11px;
                font-weight: bold;
                padding: 4px 16px;
            }
            QPushButton:hover {
                background-color: #5a7fb5;
            }
            QPushButton:pressed {
                background-color: #3a5f95;
            }
        """
        )

        def on_ok() -> None:
            new_selected = [col for col, cb in checkboxes.items() if cb.isChecked()]
            if self._use_json_format:
                result = _json.dumps(new_selected)
            else:
                result = ", ".join(new_selected)
            if result != self._raw_value:
                self._raw_value = result
                self._notify_changed()
            popup.close()

        ok_btn.clicked.connect(on_ok)
        button_layout.addWidget(ok_btn)

        layout.addLayout(button_layout)

        # Position popup under the control using node_item/view coordinates
        scene = node_item.scene()
        if scene and scene.views():
            view = scene.views()[0]
            scene_pos = node_item.mapToScene(self._ctrl_rect.bottomLeft())
            view_pos = view.mapFromScene(scene_pos)
            global_pos = view.viewport().mapToGlobal(view_pos)
        else:
            global_pos = None

        if global_pos is not None:
            popup.move(global_pos)
        popup.setMinimumWidth(max(220, int(self._ctrl_rect.width())))
        popup.adjustSize()
        popup.show()


# ── PaintedTextInput ──────────────────────────────────────────────────────────

class PaintedTextInput(PaintedEditorBase):
    """Painted text field — draws text in a box, spawns a real QLineEdit on click.

    The QLineEdit is a one-shot QGraphicsProxyWidget that self-destructs on
    Enter/focus-out. Cost: 0 widgets idle, 1 widget during active editing.
    """

    def __init__(
        self,
        prop_key: str,
        label: str,
        default: str = "",
        on_value_changed: Optional[Callable[[str, str], None]] = None,
    ) -> None:
        super().__init__(prop_key, label, on_value_changed)
        self._value = default or ""
        self._editing = False
        self._edit_proxy = None  # temporary proxy during editing

    def get_value(self) -> str:
        return self._value

    def set_value(self, value: str) -> None:
        self._value = value or ""

    def paint(self, painter: QPainter, x: float, y: float, w: float) -> float:
        self._paint_label(painter, x, y, w)

        ctrl_y = y + _LABEL_HEIGHT + _GAP
        ctrl_rect = QRectF(x, ctrl_y, w, _CTRL_HEIGHT)
        self._ctrl_rect = ctrl_rect

        if not self._editing:
            bg = _BG_HOVER if self._hovered else _BG_IDLE
            border = _BORDER_HOVER if self._hovered else _BORDER_IDLE
            self._draw_rounded_control(painter, ctrl_rect, bg, border)
            self._draw_inner_shadow(painter, ctrl_rect)

            # Text (or placeholder)
            display = self._value if self._value else "Click to edit..."
            color = _TEXT_PRIMARY if self._value else QColor("#666666")
            painter.setPen(color)
            painter.setFont(_value_font)
            text_rect = ctrl_rect.adjusted(8, 0, -8, 0)
            painter.drawText(text_rect, Qt.AlignLeft | Qt.AlignVCenter, display)

        return self.TOTAL_HEIGHT

    def handle_press(self, pos: QPointF, node_item: "QGraphicsItem") -> bool:
        if not self.hit_test(pos):
            return False
        if self._editing:
            return False  # already editing
        self._start_editing(node_item)
        return True

    def _start_editing(self, node_item: "QGraphicsItem") -> None:
        """Spawn a temporary QLineEdit proxy on top of the painted rect."""
        from PySide6.QtWidgets import QGraphicsProxyWidget, QLineEdit as QLE

        self._editing = True

        line_edit = QLE(self._value)
        line_edit.setFixedHeight(int(self._ctrl_rect.height()))
        line_edit.setFixedWidth(int(self._ctrl_rect.width()))
        line_edit.setStyleSheet("""
            QLineEdit {
                background-color: #1a1a1a;
                border: 1px solid #4a6fa5;
                border-radius: 3px;
                padding: 2px 8px;
                color: #ffffff;
                font-size: 11px;
                font-family: Segoe UI;
            }
        """)
        line_edit.selectAll()

        proxy = QGraphicsProxyWidget(node_item)
        proxy.setWidget(line_edit)
        proxy.setPos(self._ctrl_rect.topLeft())
        proxy.setZValue(100)
        self._edit_proxy = proxy

        def finish():
            if not self._editing:
                return
            new_text = line_edit.text()
            self._editing = False
            # Destroy the proxy
            if proxy.scene():
                proxy.scene().removeItem(proxy)
            self._edit_proxy = None
            if new_text != self._value:
                self._value = new_text
                self._notify_changed()
            node_item.update()

        line_edit.editingFinished.connect(finish)
        # Also commit on focus loss even when text is unchanged (editingFinished
        # only fires on content change, leaving stale proxies otherwise).
        original_focus_out = line_edit.focusOutEvent
        def _focus_out(event):
            original_focus_out(event)
            finish()
        line_edit.focusOutEvent = _focus_out
        line_edit.setFocus()
        node_item.update()  # repaint to hide the painted rect behind the proxy


# ── PaintedDatasetSelector ────────────────────────────────────────────────────

class PaintedDatasetSelector(PaintedEditorBase):
    """Painted dataset selector — dropdown listing available datasets.

    Fetches dataset list lazily from a callable (dataset_manager.list_datasets).
    """

    def __init__(
        self,
        prop_key: str,
        label: str,
        default: str = "",
        dataset_source: Optional[Callable[[], List[Tuple[str, str, str]]]] = None,
        on_value_changed: Optional[Callable[[str, str], None]] = None,
    ) -> None:
        """
        Args:
            dataset_source: callable returning list of (dataset_id, name, shape_text) tuples.
        """
        super().__init__(prop_key, label, on_value_changed)
        self._value = default or ""  # dataset_id
        self._display_name = ""
        self._dataset_source = dataset_source

    def get_value(self) -> str:
        return self._value

    def set_value(self, value: str) -> None:
        self._value = value or ""
        self._display_name = ""  # will be resolved on next paint/menu

    def paint(self, painter: QPainter, x: float, y: float, w: float) -> float:
        self._paint_label(painter, x, y, w)

        ctrl_y = y + _LABEL_HEIGHT + _GAP
        ctrl_rect = QRectF(x, ctrl_y, w, _CTRL_HEIGHT)
        self._ctrl_rect = ctrl_rect

        bg = _BG_HOVER if self._hovered else _BG_IDLE
        border = _BORDER_HOVER if self._hovered else _BORDER_IDLE
        self._draw_rounded_control(painter, ctrl_rect, bg, border)
        self._draw_inner_shadow(painter, ctrl_rect)

        # Resolve display name
        display = self._display_name or "— Select Dataset —"
        if not self._display_name and self._value and self._dataset_source:
            for did, name, _ in self._dataset_source():
                if did == self._value:
                    self._display_name = name
                    display = name
                    break

        if len(display) > 24:
            display = display[:21] + "..."
        color = _TEXT_PRIMARY if self._value else _TEXT_SECONDARY
        painter.setPen(color)
        painter.setFont(_value_font)
        text_rect = ctrl_rect.adjusted(8, 0, -22, 0)
        painter.drawText(text_rect, Qt.AlignLeft | Qt.AlignVCenter, display)

        PaintedDropdown._draw_chevron(painter, ctrl_rect)
        return self.TOTAL_HEIGHT

    def handle_press(self, pos: QPointF, node_item: "QGraphicsItem") -> bool:
        if not self.hit_test(pos):
            return False
        self._show_dataset_menu(node_item)
        return True

    def _show_dataset_menu(self, node_item: "QGraphicsItem") -> None:
        datasets = self._dataset_source() if self._dataset_source else []

        menu = QMenu()
        menu.setWindowFlags(menu.windowFlags() | Qt.WindowStaysOnTopHint)
        menu.setStyleSheet(_MENU_STYLESHEET)

        none_action = menu.addAction("— No Dataset —")
        none_action.setData("")
        if datasets:
            menu.addSeparator()
        for did, name, shape_text in datasets:
            text = f"{name}  ({shape_text})" if shape_text else name
            action = menu.addAction(text)
            action.setData(did)
            action.setCheckable(True)
            action.setChecked(did == self._value)

        scene = node_item.scene()
        if scene and scene.views():
            view = scene.views()[0]
            scene_pos = node_item.mapToScene(self._ctrl_rect.bottomLeft())
            view_pos = view.mapFromScene(scene_pos)
            screen_pos = view.viewport().mapToGlobal(view_pos)
        else:
            screen_pos = None

        chosen = menu.exec(screen_pos) if screen_pos else menu.exec()
        if chosen is not None:
            new_id = chosen.data() or ""
            if new_id != self._value:
                self._value = new_id
                # Resolve name
                self._display_name = ""
                for did, name, _ in datasets:
                    if did == new_id:
                        self._display_name = name
                        break
                self._notify_changed()


# ── PaintedSpawnSelector ──────────────────────────────────────────────────────

class PaintedSpawnSelector(PaintedEditorBase):
    """Painted spawn channel selector — lazily queries the graph for Spawn nodes.

    Follows the same callable-source pattern as PaintedDatasetSelector so the
    dropdown is always fresh when clicked, even after new Spawn nodes are added.
    """

    def __init__(
        self,
        prop_key: str,
        label: str,
        default: str = "",
        spawn_source: Optional[Callable[[], List[Tuple[str, str]]]] = None,
        on_value_changed: Optional[Callable[[str, str], None]] = None,
    ) -> None:
        """
        Args:
            spawn_source: callable returning list of (channel_id, display_label) tuples.
        """
        super().__init__(prop_key, label, on_value_changed)
        self._value = default or ""  # raw channel id (first 6 hex chars)
        self._display_name = ""
        self._spawn_source = spawn_source

    def get_value(self) -> str:
        return self._value

    def set_value(self, value: str) -> None:
        self._value = value or ""
        self._display_name = ""

    def paint(self, painter: QPainter, x: float, y: float, w: float) -> float:
        self._paint_label(painter, x, y, w)

        ctrl_y = y + _LABEL_HEIGHT + _GAP
        ctrl_rect = QRectF(x, ctrl_y, w, _CTRL_HEIGHT)
        self._ctrl_rect = ctrl_rect

        bg = _BG_HOVER if self._hovered else _BG_IDLE
        border = _BORDER_HOVER if self._hovered else _BORDER_IDLE
        self._draw_rounded_control(painter, ctrl_rect, bg, border)
        self._draw_inner_shadow(painter, ctrl_rect)

        # Resolve display name
        display = self._display_name or "— Select Spawn —"
        if not self._display_name and self._value and self._spawn_source:
            for sid, name in self._spawn_source():
                if sid == self._value:
                    self._display_name = name
                    display = name
                    break

        if len(display) > 24:
            display = display[:21] + "..."
        color = _TEXT_PRIMARY if self._value else _TEXT_SECONDARY
        painter.setPen(color)
        painter.setFont(_value_font)
        text_rect = ctrl_rect.adjusted(8, 0, -22, 0)
        painter.drawText(text_rect, Qt.AlignLeft | Qt.AlignVCenter, display)

        PaintedDropdown._draw_chevron(painter, ctrl_rect)
        return self.TOTAL_HEIGHT

    def handle_press(self, pos: QPointF, node_item: "QGraphicsItem") -> bool:
        if not self.hit_test(pos):
            return False
        self._show_spawn_menu(node_item)
        return True

    def _show_spawn_menu(self, node_item: "QGraphicsItem") -> None:
        spawns = self._spawn_source() if self._spawn_source else []

        menu = QMenu()
        menu.setWindowFlags(menu.windowFlags() | Qt.WindowStaysOnTopHint)
        menu.setStyleSheet(_MENU_STYLESHEET)

        if not spawns:
            no_action = menu.addAction("— No Spawn nodes —")
            no_action.setEnabled(False)
        else:
            for sid, name in spawns:
                action = menu.addAction(name)
                action.setData(sid)
                action.setCheckable(True)
                action.setChecked(sid == self._value)

        scene = node_item.scene()
        if scene and scene.views():
            view = scene.views()[0]
            scene_pos = node_item.mapToScene(self._ctrl_rect.bottomLeft())
            view_pos = view.mapFromScene(scene_pos)
            screen_pos = view.viewport().mapToGlobal(view_pos)
        else:
            screen_pos = None

        chosen = menu.exec(screen_pos) if screen_pos else menu.exec()
        if chosen is not None and chosen.data():
            new_id = chosen.data()
            if new_id != self._value:
                self._value = new_id
                self._display_name = ""
                for sid, name in spawns:
                    if sid == new_id:
                        self._display_name = name
                        break
                self._notify_changed()


# ── PaintedPortCounter ─────────────────────────────────────────────────────────

class PaintedPortCounter(PaintedEditorBase):
    """Painted port counter with up/down arrows and centered value.

    Used for dynamic-port nodes (breakpoint). Clamped 1-10.
    """

    TOTAL_HEIGHT = 42  # label + button row

    def __init__(
        self,
        prop_key: str,
        label: str = "Ports",
        value: int = 1,
        min_val: int = 1,
        max_val: int = 10,
        on_value_changed: Optional[Callable[[str, str], None]] = None,
    ) -> None:
        super().__init__(prop_key, label, on_value_changed)
        self._value = max(min_val, min(max_val, value))
        self._min = min_val
        self._max = max_val
        self._down_rect = QRectF()
        self._up_rect = QRectF()

    def get_value(self) -> str:
        return str(self._value)

    def set_value(self, value: str) -> None:
        try:
            self._value = max(self._min, min(self._max, int(value)))
        except (ValueError, TypeError):
            pass

    def paint(self, painter: QPainter, x: float, y: float, w: float) -> float:
        self._paint_label(painter, x, y, w)

        btn_y = y + _LABEL_HEIGHT + _GAP
        btn_h = 22
        btn_w = 28
        gap = 4
        total_btns_w = btn_w * 2 + 30 + gap * 2  # down + value + up

        bx = x  # left-aligned

        # Down button ▼
        down_rect = QRectF(bx, btn_y, btn_w, btn_h)
        self._down_rect = down_rect
        self._draw_rounded_control(painter, down_rect, _BG_IDLE, _BORDER_IDLE)
        painter.setPen(_TEXT_PRIMARY)
        painter.setFont(_value_font_bold)
        painter.drawText(down_rect, Qt.AlignCenter, "▼")

        # Value label
        val_rect = QRectF(bx + btn_w + gap, btn_y, 30, btn_h)
        painter.setPen(_TEXT_BRIGHT)
        painter.setFont(_value_font_bold)
        painter.drawText(val_rect, Qt.AlignCenter, str(self._value))

        # Up button ▲
        up_rect = QRectF(bx + btn_w + gap + 30 + gap, btn_y, btn_w, btn_h)
        self._up_rect = up_rect
        self._draw_rounded_control(painter, up_rect, _BG_IDLE, _BORDER_IDLE)
        painter.setPen(_TEXT_PRIMARY)
        painter.setFont(_value_font_bold)
        painter.drawText(up_rect, Qt.AlignCenter, "▲")

        # Overall hit rect covers the button row
        self._ctrl_rect = QRectF(bx, btn_y, total_btns_w, btn_h)
        return self.TOTAL_HEIGHT

    def handle_press(self, pos: QPointF, node_item: "QGraphicsItem") -> bool:
        if self._down_rect.contains(pos):
            new_val = max(self._min, self._value - 1)
            if new_val != self._value:
                self._value = new_val
                self._notify_changed()
            return True
        if self._up_rect.contains(pos):
            new_val = min(self._max, self._value + 1)
            if new_val != self._value:
                self._value = new_val
                self._notify_changed()
            return True
        return False


# ── PaintedColorPicker ─────────────────────────────────────────────────────────

class PaintedColorPicker(PaintedEditorBase):
    """Painted color swatch — click opens the modern HSV color dialog."""

    def __init__(
        self,
        prop_key: str,
        label: str,
        default: str = "#007acc",
        on_value_changed: Optional[Callable[[str, str], None]] = None,
    ) -> None:
        super().__init__(prop_key, label, on_value_changed)
        self._color_hex = default or "#007acc"

    def get_value(self) -> str:
        return self._color_hex

    def set_value(self, value: str) -> None:
        if value:
            self._color_hex = value

    def paint(self, painter: QPainter, x: float, y: float, w: float) -> float:
        self._paint_label(painter, x, y, w)

        ctrl_y = y + _LABEL_HEIGHT + _GAP
        ctrl_rect = QRectF(x, ctrl_y, w, _CTRL_HEIGHT)
        self._ctrl_rect = ctrl_rect

        bg = _BG_HOVER if self._hovered else _BG_IDLE
        border = _BORDER_HOVER if self._hovered else _BORDER_IDLE
        self._draw_rounded_control(painter, ctrl_rect, bg, border)

        # Color swatch (rounded rect inside the control)
        swatch_margin = 4
        swatch_size = _CTRL_HEIGHT - 2 * swatch_margin
        swatch_rect = QRectF(x + swatch_margin, ctrl_y + swatch_margin, swatch_size, swatch_size)
        swatch_color = QColor(self._color_hex)
        if not swatch_color.isValid():
            swatch_color = QColor("#007acc")
        painter.setPen(QPen(QColor("#555555"), 1))
        painter.setBrush(QBrush(swatch_color))
        painter.drawRoundedRect(swatch_rect, 3, 3)

        # Hex text
        painter.setPen(_TEXT_PRIMARY)
        painter.setFont(_value_font)
        text_rect = ctrl_rect.adjusted(swatch_size + 10, 0, -8, 0)
        painter.drawText(text_rect, Qt.AlignLeft | Qt.AlignVCenter, self._color_hex)

        return self.TOTAL_HEIGHT

    def handle_press(self, pos: QPointF, node_item: "QGraphicsItem") -> bool:
        if not self.hit_test(pos):
            return False
        self._show_color_dialog(node_item)
        return True

    def _show_color_dialog(self, node_item: "QGraphicsItem") -> None:
        from ml_builder.ui.color_picker import ModernColorDialog

        current = QColor(self._color_hex)
        if not current.isValid():
            current = QColor("#007acc")

        view = None
        scene = node_item.scene()
        if scene and scene.views():
            view = scene.views()[0]

        parent_widget = view.window() if view else None
        color = ModernColorDialog.getColor(current, parent_widget, "Pick Color")
        if color.isValid():
            self._color_hex = color.name()
            self._notify_changed()


# ── PaintedSpectrumPalette ────────────────────────────────────────────────────

class PaintedSpectrumPalette(PaintedEditorBase):
    """Painted spectrum palette editor — shows a mini gradient bar with
    color swatches inline on the node. Click opens a SpectrumPaletteDialog
    for interactive hue-range selection.

    Value is stored as JSON: {"hue_start": 0.0, "hue_end": 270.0, "num_colors": 5}
    """

    TOTAL_HEIGHT = _LABEL_HEIGHT + 36 + _GAP  # taller to fit gradient + swatches

    def __init__(
        self,
        prop_key: str,
        label: str = "Color Palette",
        default: str = "",
        on_value_changed: Optional[Callable[[str, str], None]] = None,
    ) -> None:
        super().__init__(prop_key, label, on_value_changed)
        import json as _json
        self._raw = default or ""
        try:
            d = _json.loads(self._raw) if self._raw else {}
        except Exception:
            d = {}
        self._hue_start: float = float(d.get("hue_start", 180.0))
        self._hue_end: float = float(d.get("hue_end", 300.0))
        self._num_colors: int = int(d.get("num_colors", 6))
        self._brightness: float = float(d.get("brightness", 0.90))

    def get_value(self) -> str:
        import json as _json
        return _json.dumps({
            "hue_start": round(self._hue_start, 1),
            "hue_end": round(self._hue_end, 1),
            "num_colors": self._num_colors,
            "brightness": round(self._brightness, 3),
        })

    def set_value(self, value: str) -> None:
        import json as _json
        self._raw = value or ""
        try:
            d = _json.loads(self._raw) if self._raw else {}
        except Exception:
            d = {}
        self._hue_start = float(d.get("hue_start", self._hue_start))
        self._hue_end = float(d.get("hue_end", self._hue_end))
        self._num_colors = int(d.get("num_colors", self._num_colors))
        self._brightness = float(d.get("brightness", self._brightness))

    def _generate_colors(self, n: int) -> list:
        """Generate n evenly-spaced colors across the selected hue range."""
        colors = []
        h0 = self._hue_start
        h1 = self._hue_end
        for i in range(n):
            t = i / max(1, n - 1) if n > 1 else 0.5
            hue = (h0 + t * (h1 - h0)) % 360
            sat = 0.75 * (0.6 + 0.4 * self._brightness)
            c = QColor.fromHsvF(hue / 360.0, min(1.0, sat), self._brightness)
            colors.append(c)
        return colors

    def paint(self, painter: QPainter, x: float, y: float, w: float) -> float:
        self._paint_label(painter, x, y, w)

        ctrl_y = y + _LABEL_HEIGHT + _GAP
        ctrl_h = 36
        ctrl_rect = QRectF(x, ctrl_y, w, ctrl_h)
        self._ctrl_rect = ctrl_rect

        bg = _BG_HOVER if self._hovered else _BG_IDLE
        border = _BORDER_HOVER if self._hovered else _BORDER_IDLE
        self._draw_rounded_control(painter, ctrl_rect, bg, border)

        # Draw mini gradient bar (top half of ctrl)
        grad_rect = QRectF(x + 4, ctrl_y + 3, w - 8, 14)
        grad = QLinearGradient(grad_rect.left(), 0, grad_rect.right(), 0)
        steps = 12
        for i in range(steps + 1):
            t = i / steps
            hue = (self._hue_start + t * (self._hue_end - self._hue_start)) % 360
            sat = 0.75 * (0.6 + 0.4 * self._brightness)
            c = QColor.fromHsvF(hue / 360.0, min(1.0, sat), self._brightness)
            grad.setColorAt(t, c)
        painter.setPen(Qt.NoPen)
        painter.setBrush(QBrush(grad))
        path = QPainterPath()
        path.addRoundedRect(grad_rect, 3, 3)
        painter.drawPath(path)

        # Draw color swatches (bottom row) — up to 8 visible
        swatch_y = ctrl_y + 19
        swatch_h = 13
        n_show = min(self._num_colors, 8)
        colors = self._generate_colors(n_show)
        total_swatch_w = w - 8
        if n_show > 0:
            swatch_w = min(18, (total_swatch_w - (n_show - 1) * 2) / n_show)
            swatch_start_x = x + 4
            for i, c in enumerate(colors):
                sx = swatch_start_x + i * (swatch_w + 2)
                swatch_rect = QRectF(sx, swatch_y, swatch_w, swatch_h)
                painter.setPen(QPen(QColor("#333333"), 1))
                painter.setBrush(QBrush(c))
                painter.drawRoundedRect(swatch_rect, 2, 2)

        return self.TOTAL_HEIGHT

    def handle_press(self, pos: QPointF, node_item: "QGraphicsItem") -> bool:
        if not self.hit_test(pos):
            return False
        self._show_spectrum_dialog(node_item)
        return True

    def _show_spectrum_dialog(self, node_item: "QGraphicsItem") -> None:
        from ml_builder.ui.spectrum_palette_dialog import SpectrumPaletteDialog

        view = None
        scene = node_item.scene()
        if scene and scene.views():
            view = scene.views()[0]
        parent_widget = view.window() if view else None

        dlg = SpectrumPaletteDialog(
            hue_start=self._hue_start,
            hue_end=self._hue_end,
            num_colors=self._num_colors,
            brightness=self._brightness,
            parent=parent_widget,
        )
        if dlg.exec():
            self._hue_start = dlg.hue_start
            self._hue_end = dlg.hue_end
            self._num_colors = dlg.num_colors
            self._brightness = dlg.brightness
            self._notify_changed()


# ── PaintedBreakpointToggle ───────────────────────────────────────────────────

class PaintedBreakpointToggle(PaintedEditorBase):
    """Painted breakpoint toggle — red glow circle when active, dim when inactive."""

    TOTAL_HEIGHT = 28

    def __init__(
        self,
        prop_key: str,
        label: str = "Breakpoint",
        active: bool = True,
        on_value_changed: Optional[Callable[[str, str], None]] = None,
    ) -> None:
        super().__init__(prop_key, label, on_value_changed)
        self._active = active

    def get_value(self) -> str:
        return "true" if self._active else "false"

    def set_value(self, value: str) -> None:
        self._active = value.lower() in ("true", "1", "yes")

    def paint(self, painter: QPainter, x: float, y: float, w: float) -> float:
        total_h = self.TOTAL_HEIGHT
        self._ctrl_rect = QRectF(x, y, w, total_h)

        # Circle indicator
        circle_r = 8
        circle_cx = x + 4 + circle_r
        circle_cy = y + total_h / 2

        if self._active:
            # Red glow (outer ring)
            glow_color = QColor(255, 50, 50, 80)
            painter.setPen(Qt.NoPen)
            painter.setBrush(QBrush(glow_color))
            painter.drawEllipse(QPointF(circle_cx, circle_cy), circle_r + 4, circle_r + 4)
            # Bright red core
            painter.setBrush(QBrush(QColor("#ff3333")))
            painter.setPen(QPen(QColor("#cc0000"), 1))
            painter.drawEllipse(QPointF(circle_cx, circle_cy), circle_r, circle_r)
            # White highlight dot
            painter.setPen(Qt.NoPen)
            painter.setBrush(QBrush(QColor(255, 255, 255, 140)))
            painter.drawEllipse(QPointF(circle_cx - 2, circle_cy - 2), 3, 3)
        else:
            # Dim gray circle
            painter.setBrush(QBrush(QColor("#444444")))
            painter.setPen(QPen(QColor("#555555"), 1))
            painter.drawEllipse(QPointF(circle_cx, circle_cy), circle_r, circle_r)

        # Status label
        label_x = x + 4 + circle_r * 2 + 12
        status = "Active" if self._active else "Inactive"
        color = QColor("#ff6666") if self._active else _TEXT_SECONDARY
        painter.setPen(color)
        painter.setFont(_value_font)
        label_rect = QRectF(label_x, y, w - (label_x - x), total_h)
        painter.drawText(label_rect, Qt.AlignLeft | Qt.AlignVCenter, status)

        return total_h

    def handle_press(self, pos: QPointF, node_item: "QGraphicsItem") -> bool:
        if not self.hit_test(pos):
            return False
        self._active = not self._active
        self._notify_changed()
        return True


# ── Shared menu stylesheet ────────────────────────────────────────────────────

_MENU_STYLESHEET = """
QMenu {
    background-color: #1e1e1e;
    border: 1px solid #3a3a3a;
    border-radius: 6px;
    padding: 4px 0;
}
QMenu::item {
    color: #e0e0e0;
    padding: 7px 20px;
    font-size: 12px;
    border-radius: 4px;
    margin: 1px 4px;
}
QMenu::item:selected {
    background-color: #2a4a7a;
    color: #ffffff;
}
QMenu::item:checked {
    font-weight: 600;
}
QMenu::separator {
    height: 1px;
    background: #2a2a2a;
    margin: 4px 8px;
}
"""
