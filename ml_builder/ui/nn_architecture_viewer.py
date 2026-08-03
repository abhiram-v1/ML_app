from __future__ import annotations

from typing import List, Optional

from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QColor, QPainter, QPen, QBrush
from PySide6.QtWidgets import QWidget


class NNArchitectureView(QWidget):
    """Read-only neural network diagram (neurons and connections).
    
    When show_input_output=True:
    - First layer (input) is rendered in black
    - Last layer (output) is rendered in red (only if has_output=True)
    - Hidden layers are rendered in default color
    
    When show_input_output=False:
    - All layers are hidden layers, rendered in default color
    """

    PADDING_X = 20
    PADDING_Y = 20
    NEURON_RADIUS = 8
    LAYER_GAP_MIN = 70  # Wider spacing between layers for clarity
    NEURON_GAP_MIN = 22  # More vertical spacing between neurons
    
    # Colors for different layer types
    COLOR_INPUT = QColor("#111111")       # Darker input layer
    COLOR_OUTPUT = QColor("#992222")      # Darker red for output layer
    COLOR_HIDDEN = QColor("#1f1f22")      # Darker hidden layers
    COLOR_STROKE = QColor("#d0d0d0")      # Brighter stroke for contrast
    COLOR_CONNECTION = QColor("#6a6a6a")  # Connection lines
    COLOR_BG = QColor("#181818")          # Diagram background
    COLOR_BG_BORDER = QColor("#2f2f2f")   # Diagram border
    BG_CORNER_RADIUS = 6

    def __init__(self, layers: List[int], parent: QWidget | None = None, show_input_output: bool = False, has_output: bool = True) -> None:
        super().__init__(parent)
        self._layers = layers
        self._show_input_output = show_input_output
        self._has_output = has_output  # Whether output layer is included in layers
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)

    def set_layers(self, layers: List[int], show_input_output: bool = False, has_output: bool = True) -> None:
        self._layers = layers
        self._show_input_output = show_input_output
        self._has_output = has_output
        self.updateGeometry()
        self.update()

    def preferred_height(self, width: int) -> int:
        if not self._layers:
            return 120
        max_neurons = max(self._layers)
        min_height = 120
        height = (
            2 * self.PADDING_Y
            + max_neurons * self.NEURON_GAP_MIN
        )
        return max(min_height, height)

    def sizeHint(self) -> QSize:
        width = self.width() if self.width() > 0 else 280
        return QSize(width, self.preferred_height(width))

    def _get_layer_color(self, layer_idx: int, total_layers: int) -> QColor:
        """Get the fill color for a layer based on its position."""
        if not self._show_input_output:
            # All layers are hidden layers
            return self.COLOR_HIDDEN
        
        if layer_idx == 0:
            # Input layer - black
            return self.COLOR_INPUT
        elif layer_idx == total_layers - 1 and self._has_output:
            # Output layer - red (only if output is present)
            return self.COLOR_OUTPUT
        else:
            # Hidden layers
            return self.COLOR_HIDDEN

    def _get_layer_stroke(self, layer_idx: int, total_layers: int) -> QColor:
        """Get the stroke color for a layer based on its position."""
        if not self._show_input_output:
            return self.COLOR_STROKE
        
        if layer_idx == 0:
            # Input layer - lighter stroke for contrast
            return QColor("#4a4a4a")
        elif layer_idx == total_layers - 1 and self._has_output:
            # Output layer - lighter red stroke (only if output is present)
            return QColor("#ff6666")
        else:
            return self.COLOR_STROKE

    def paintEvent(self, event) -> None:  # noqa: D401
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)

        if not self._layers:
            return

        # Draw background panel to increase contrast
        painter.setPen(QPen(self.COLOR_BG_BORDER, 1))
        painter.setBrush(QBrush(self.COLOR_BG))
        painter.drawRoundedRect(self.rect().adjusted(1, 1, -1, -1), self.BG_CORNER_RADIUS, self.BG_CORNER_RADIUS)

        width = self.width()
        height = self.height()
        layers_count = len(self._layers)
        max_neurons = max(self._layers)

        if layers_count <= 1:
            x_positions = [width / 2]
        else:
            usable_width = max(1, width - 2 * self.PADDING_X)
            gap = max(self.LAYER_GAP_MIN, usable_width / (layers_count - 1))
            x_positions = [self.PADDING_X + i * gap for i in range(layers_count)]

        def y_positions(count: int) -> List[float]:
            if count <= 1:
                return [height / 2]
            usable_height = max(1, height - 2 * self.PADDING_Y)
            gap = max(self.NEURON_GAP_MIN, usable_height / (count - 1))
            start = (height - gap * (count - 1)) / 2
            return [start + i * gap for i in range(count)]

        # Draw connections
        line_pen = QPen(self.COLOR_CONNECTION)
        line_pen.setWidth(1)
        painter.setPen(line_pen)
        for layer_idx in range(layers_count - 1):
            left_count = self._layers[layer_idx]
            right_count = self._layers[layer_idx + 1]
            left_x = x_positions[layer_idx]
            right_x = x_positions[layer_idx + 1]
            left_y = y_positions(left_count)
            right_y = y_positions(right_count)
            for ly in left_y:
                for ry in right_y:
                    painter.drawLine(int(left_x), int(ly), int(right_x), int(ry))

        # Draw neurons with layer-specific colors
        for layer_idx, count in enumerate(self._layers):
            fill_color = self._get_layer_color(layer_idx, layers_count)
            stroke_color = self._get_layer_stroke(layer_idx, layers_count)
            
            # Thicker stroke for input layer and output layer (if present)
            is_input = self._show_input_output and layer_idx == 0
            is_output = self._show_input_output and self._has_output and layer_idx == layers_count - 1
            stroke = QPen(stroke_color)
            stroke.setWidth(2 if is_input or is_output else 1)
            painter.setPen(stroke)
            painter.setBrush(QBrush(fill_color))
            
            x = x_positions[layer_idx]
            ys = y_positions(count)
            for y in ys:
                painter.drawEllipse(int(x - self.NEURON_RADIUS), int(y - self.NEURON_RADIUS),
                                    self.NEURON_RADIUS * 2, self.NEURON_RADIUS * 2)
