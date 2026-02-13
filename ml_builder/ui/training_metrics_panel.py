from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any, Deque, Dict, Optional, Tuple

from PySide6.QtCore import QMimeData, QPoint, QTimer, Qt
from PySide6.QtGui import QDrag, QMouseEvent
from PySide6.QtWidgets import (
    QDockWidget,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QSizePolicy,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

try:
    import pyqtgraph as pg

    pg.setConfigOptions(antialias=True)
except Exception:  # noqa: BLE001
    pg = None

from ..core.metric_bus import get_global_metric_bus
from .performance_manager import get_performance_manager


@dataclass(frozen=True)
class MetricSpec:
    metric_id: str
    title: str
    color: str


METRICS: Tuple[MetricSpec, ...] = (
    MetricSpec(metric_id="training_loss", title="Training Loss", color="#4ec9b0"),
    MetricSpec(metric_id="validation_loss", title="Validation Loss", color="#ff6b6b"),
    MetricSpec(metric_id="gradient_norm", title="Gradient Norm", color="#dcdcaa"),
)


class _DraggableListWidget(QListWidget):
    """Palette list that supports drag-out of metric_id."""

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        item = self.currentItem()
        if item is None:
            return
        if event.buttons() & Qt.LeftButton:
            metric_id = item.data(Qt.UserRole)
            if not metric_id:
                return
            drag = QDrag(self)
            mime = QMimeData()
            mime.setText(str(metric_id))
            drag.setMimeData(mime)
            drag.exec(Qt.CopyAction)
            return
        super().mouseMoveEvent(event)


class MetricTile(QFrame):
    """A draggable/maximizable plot tile with optimized rendering."""

    # Minimum dimensions for readable graphs
    MIN_TILE_WIDTH = 280
    MIN_TILE_HEIGHT = 200
    
    # Performance tuning constants
    MAX_DISPLAY_POINTS = 500  # Maximum points to render (decimated from full data)
    BUFFER_SIZE = 10000  # Ring buffer capacity
    MIN_UPDATE_INTERVAL_MS = 50  # Minimum time between curve updates (20 Hz max)

    def __init__(self, spec: MetricSpec, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.spec = spec
        self.setAcceptDrops(False)
        self.setFrameShape(QFrame.Shape.Box)
        self.setMinimumSize(self.MIN_TILE_WIDTH, self.MIN_TILE_HEIGHT)
        self.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Expanding
        )
        self.setStyleSheet(
            """
            QFrame {
                background-color: #252526;
                border: 1px solid #3e3e42;
                border-radius: 6px;
            }
            QFrame:hover {
                border: 1px solid #4ec9b0;
            }
            """
        )

        self._drag_start: Optional[QPoint] = None

        # Optimized ring buffers using numpy for O(1) append and fast slicing
        self._buf_x = deque(maxlen=self.BUFFER_SIZE)
        self._buf_y = deque(maxlen=self.BUFFER_SIZE)
        self._last_step: int = 0
        self._data_changed: bool = False  # Track if redraw is needed
        self._last_redraw_time: float = 0.0  # Throttle redraws
        self._cached_x: Optional[list] = None  # Cached decimated data
        self._cached_y: Optional[list] = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(6)

        header = QHBoxLayout()
        header.setContentsMargins(0, 0, 0, 0)
        header.setSpacing(6)
        title = QLabel(spec.title)
        title.setStyleSheet("color: #cccccc; font-weight: 600;")
        header.addWidget(title, 1)

        self.btn_max = QPushButton("□")
        self.btn_max.setFixedSize(22, 22)
        self.btn_max.setToolTip("Maximize / restore")
        self.btn_max.setStyleSheet(
            """
            QPushButton { background: transparent; color: #cccccc; border: 1px solid #3e3e42; border-radius: 3px; }
            QPushButton:hover { background: #3e3e42; }
            """
        )
        header.addWidget(self.btn_max)

        self.btn_close = QPushButton("×")
        self.btn_close.setFixedSize(22, 22)
        self.btn_close.setToolTip("Remove graph")
        self.btn_close.setStyleSheet(
            """
            QPushButton { background: transparent; color: #cccccc; border: 1px solid #3e3e42; border-radius: 3px; }
            QPushButton:hover { background: #3e3e42; }
            """
        )
        header.addWidget(self.btn_close)

        layout.addLayout(header)

        if pg is None:
            placeholder = QLabel("pyqtgraph not available")
            placeholder.setStyleSheet("color: #888888;")
            placeholder.setAlignment(Qt.AlignCenter)
            layout.addWidget(placeholder, 1)
            self.plot = None
            self.curve = None
            self._view_box = None
            self._overlay_label = None
        else:
            self.plot = pg.PlotWidget(background="#1e1e1e")
            self.plot.showGrid(x=True, y=True, alpha=0.2)
            self.plot.getPlotItem().setLabel("bottom", "step")
            self.plot.getPlotItem().setLabel("left", spec.title)
            
            # Get the ViewBox for interaction control
            self._view_box = self.plot.getPlotItem().getViewBox()
            
            # ============================================================
            # PROFESSIONAL INTERACTION CONSTRAINTS (TensorBoard-style)
            # ============================================================
            
            # 1. Enable mouse interaction but with constraints
            self._view_box.setMouseEnabled(x=True, y=True)  # Allow zoom/pan
            
            # 2. Restrict pan/zoom to data bounds (prevents drift into empty space)
            # limitsMargin adds a small padding (5%) around data for visual comfort
            self._view_box.setLimits(
                xMin=0,              # X starts at step 0
                xMax=None,           # Will be updated dynamically with data
                yMin=None,           # Will be updated dynamically with data
                yMax=None,           # Will be updated dynamically with data
                minXRange=10,        # Minimum zoom-in: at least 10 steps visible
                minYRange=0.01,      # Minimum Y zoom-in (prevents infinite zoom)
            )
            
            # 3. Disable aspect ratio locking (data can have any shape)
            self._view_box.setAspectLocked(False)
            
            # 4. Performance optimizations for PyQtGraph
            self.plot.setDownsampling(auto=True, mode='peak')  # Auto downsample large datasets
            self.plot.setClipToView(True)  # Only render visible data
            self.plot.getPlotItem().setAutoVisible(y=True)  # Auto-scale visible range only
            
            # 5. Disable auto-range during heavy updates (we'll control it manually)
            self._view_box.enableAutoRange(x=False, y=False)
            self._auto_range_enabled = True  # Start with auto-range
            self._user_interacting = False  # Track if user is manually zooming
            
            # 6. Connect to range change signal to detect user interaction
            # When user zooms/pans, we pause auto-range to respect their view
            self._view_box.sigRangeChangedManually.connect(self._on_user_zoom)
            
            # 7. Use optimized pen with no anti-aliasing during updates
            self.curve = self.plot.plot(
                pen=pg.mkPen(spec.color, width=2),
                skipFiniteCheck=True,  # Skip NaN check for speed
                connect='all',  # Faster line drawing
            )
            
            # 8. Store initial data bounds for limit enforcement
            self._data_x_min: float = 0.0
            self._data_x_max: float = 100.0  # Initial placeholder
            self._data_y_min: float = 0.0
            self._data_y_max: float = 1.0    # Initial placeholder
            
            # 9. Enable double-click to reset zoom
            self.plot.scene().sigMouseClicked.connect(self._on_plot_clicked)
            
            layout.addWidget(self.plot, 1)

            # Overlay label (upper-right) for epoch, step, loss, accuracy, etc.
            self._overlay_label = QLabel(self)
            self._overlay_label.setStyleSheet(
                "background-color: rgba(30, 30, 30, 0.85); color: #e0e0e0; "
                "font-family: monospace; font-size: 11px; padding: 6px 8px; "
                "border-radius: 4px; border: 1px solid #3e3e42;"
            )
            self._overlay_label.setAlignment(Qt.AlignRight | Qt.AlignTop)
            self._overlay_label.setWordWrap(True)
            self._overlay_label.setText("—")
            self._overlay_label.adjustSize()
            self._overlay_label.raise_()

        # Subscription queue (bounded by MetricBus)
        self._sub = get_global_metric_bus().subscribe(spec.metric_id, max_queue=2048)
        self._sub_status = get_global_metric_bus().subscribe("training_status", max_queue=128)
        self._last_status: Optional[Dict[str, Any]] = None
        self._best_val: Optional[float] = None  # running best validation loss (validation_loss tile only)
    
    def _on_user_zoom(self, _view_box) -> None:
        """Called when user manually zooms or pans the graph."""
        # Pause auto-range to respect user's custom view
        self._auto_range_enabled = False
        self._user_interacting = True
    
    def _on_plot_clicked(self, event) -> None:
        """Handle plot clicks - double-click resets zoom to fit all data."""
        if event.double():
            self.reset_zoom()
    
    def reset_zoom(self) -> None:
        """Reset the graph view to show all data (restore auto-range behavior)."""
        if self._view_box is not None:
            self._auto_range_enabled = True
            self._user_interacting = False
            # Immediately fit to current data bounds
            if hasattr(self, '_data_x_min'):
                self._view_box.setRange(
                    xRange=(self._data_x_min, self._data_x_max),
                    yRange=(self._data_y_min, self._data_y_max),
                    padding=0,
                )

    def closeEvent(self, event) -> None:  # type: ignore[override]
        try:
            self._sub.unsubscribe()
            self._sub_status.unsubscribe()
        except Exception:
            pass
        super().closeEvent(event)

    def resizeEvent(self, event) -> None:  # type: ignore[override]
        super().resizeEvent(event)
        if self._overlay_label is not None and self.plot is not None:
            r = self.plot.geometry()
            margin = 8
            w = min(180, max(120, r.width() // 2))
            self._overlay_label.setGeometry(r.right() - w - margin, r.top() + margin, w, min(120, r.height() // 2))

    def _decimate_data(self, x_data: list, y_data: list, max_points: int) -> tuple:
        """
        Decimate data using LTTB (Largest-Triangle-Three-Buckets) algorithm.
        This preserves visual shape while reducing point count.
        """
        n = len(x_data)
        if n <= max_points:
            return x_data, y_data
        
        # Simple uniform decimation for speed (LTTB is more accurate but slower)
        step = n / max_points
        indices = [int(i * step) for i in range(max_points)]
        indices[-1] = n - 1  # Always include last point
        
        return [x_data[i] for i in indices], [y_data[i] for i in indices]

    def _format_overlay_text(self) -> str:
        """Format upper-right overlay from latest training_status (epoch, step, loss, acc, lr, etc.)."""
        s = self._last_status
        if not s:
            return "—"
        parts = []
        if s.get("epoch") is not None:
            parts.append(f"Epoch {s['epoch']}")
        if s.get("step") is not None:
            parts.append(f"Step {s['step']}")
        mid = self.spec.metric_id
        if mid == "training_loss":
            if s.get("train_loss") is not None:
                parts.append(f"Loss {s['train_loss']:.4f}")
            if s.get("lr") is not None:
                parts.append(f"LR {s['lr']:.2e}")
        elif mid == "validation_loss":
            if s.get("val_loss") is not None:
                parts.append(f"Val {s['val_loss']:.4f}")
            if self._best_val is not None:
                parts.append(f"Best {self._best_val:.4f}")
            if s.get("accuracy") is not None:
                parts.append(f"Acc {s['accuracy']:.2%}")
            if s.get("lr") is not None:
                parts.append(f"LR {s['lr']:.2e}")
        elif mid == "gradient_norm":
            if s.get("grad_norm") is not None:
                parts.append(f"Norm {s['grad_norm']:.4f}")
            elif s.get("grad_norm") is None and s.get("train_loss") is not None:
                parts.append(f"Loss {s['train_loss']:.4f}")
            if s.get("lr") is not None:
                parts.append(f"LR {s['lr']:.2e}")
        return " | ".join(parts) if parts else "—"

    def on_timer_tick(self) -> None:
        """Drain events and update plot with throttling and decimation."""
        if self.plot is None or self.curve is None:
            return

        # Always drain status and update overlay so digits stay live even when curve is throttled
        for ev in self._sub_status.drain(max_items=128):
            self._last_status = ev
            # Track best validation loss for validation_loss tile
            if self.spec.metric_id == "validation_loss" and ev.get("val_loss") is not None:
                v = ev["val_loss"]
                if self._best_val is None or v < self._best_val:
                    self._best_val = v
        if self._overlay_label is not None:
            self._overlay_label.setText(self._format_overlay_text())

        # Drain with a smaller cap to reduce UI thread load
        events = self._sub.drain(max_items=200)
        if events:
            # Batch append for efficiency
            for e in events:
                step = int(e["step"])
                val = float(e["value"])
                self._last_step = step
                self._buf_x.append(step)
                self._buf_y.append(val)
            self._data_changed = True
            self._cached_x = None  # Invalidate cache
            self._cached_y = None
        
        if not self._data_changed:
            return
        
        # Throttle redraws to reduce GPU/CPU load
        import time
        now = time.time() * 1000  # ms
        if now - self._last_redraw_time < self.MIN_UPDATE_INTERVAL_MS:
            return
        
        self._last_redraw_time = now
        self._data_changed = False
        
        # Get decimated data for rendering
        n = len(self._buf_x)
        if n == 0:
            return
        
        if n <= self.MAX_DISPLAY_POINTS:
            # Small dataset - render all points
            x_data = list(self._buf_x)
            y_data = list(self._buf_y)
        else:
            # Large dataset - decimate for performance
            if self._cached_x is None:
                x_data, y_data = self._decimate_data(
                    list(self._buf_x), 
                    list(self._buf_y), 
                    self.MAX_DISPLAY_POINTS
                )
                self._cached_x = x_data
                self._cached_y = y_data
            else:
                x_data = self._cached_x
                y_data = self._cached_y
        
        # Update curve with decimated data
        self.curve.setData(x_data, y_data)
        
        # ============================================================
        # DYNAMIC VIEW LIMITS (TensorBoard-style constraints)
        # ============================================================
        # Update ViewBox limits based on actual data range
        # This prevents zooming/panning into empty space
        if self._view_box is not None and x_data and y_data:
            # Calculate data bounds with small margin (5%) for visual comfort
            x_min = min(x_data)
            x_max = max(x_data)
            y_min = min(y_data)
            y_max = max(y_data)
            
            # Handle edge cases (constant values, single point)
            x_range = max(x_max - x_min, 10)  # At least 10 steps range
            y_range = max(y_max - y_min, 0.01)  # At least 0.01 Y range
            
            # Add 5% margin around data for comfortable viewing
            x_margin = x_range * 0.05
            y_margin = y_range * 0.10  # Slightly more Y margin for labels
            
            # Store data bounds
            self._data_x_min = x_min - x_margin
            self._data_x_max = x_max + x_margin
            self._data_y_min = y_min - y_margin
            self._data_y_max = y_max + y_margin
            
            # Update ViewBox limits to prevent zoom/pan beyond data
            self._view_box.setLimits(
                xMin=self._data_x_min,
                xMax=self._data_x_max,
                yMin=self._data_y_min,
                yMax=self._data_y_max,
                minXRange=10,                    # Min zoom: 10 steps visible
                maxXRange=x_range + 2 * x_margin,  # Max zoom-out: full data range
                minYRange=y_range * 0.01,        # Min zoom: very detailed
                maxYRange=y_range + 2 * y_margin,  # Max zoom-out: full Y range
            )
            
            # Auto-range to fit all data (only if user hasn't manually zoomed)
            if self._auto_range_enabled:
                self._view_box.setRange(
                    xRange=(self._data_x_min, self._data_x_max),
                    yRange=(self._data_y_min, self._data_y_max),
                    padding=0,  # We already added margins
                )

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.LeftButton:
            self._drag_start = event.pos()
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._drag_start and (event.buttons() & Qt.LeftButton):
            if (event.pos() - self._drag_start).manhattanLength() > 12:
                drag = QDrag(self)
                mime = QMimeData()
                mime.setText(self.spec.metric_id)
                drag.setMimeData(mime)
                drag.exec(Qt.MoveAction)
                self._drag_start = None
                return
        super().mouseMoveEvent(event)


class TrainingMetricsDock(QDockWidget):
    """Dockable right-side panel: palette + graph tiles canvas."""

    # Minimum dock dimensions for usability
    MIN_DOCK_WIDTH = 380
    MIN_DOCK_HEIGHT = 500

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__("Training Metrics", parent)
        self.setObjectName("TrainingMetricsDock")
        self.setAllowedAreas(Qt.LeftDockWidgetArea | Qt.RightDockWidgetArea)
        self.setFeatures(
            QDockWidget.DockWidgetMovable
            | QDockWidget.DockWidgetFloatable
            | QDockWidget.DockWidgetClosable
        )
        self.setMinimumWidth(self.MIN_DOCK_WIDTH)
        self.setMinimumHeight(self.MIN_DOCK_HEIGHT)

        # Style the dock title bar
        self.setStyleSheet("""
            QDockWidget {
                font-weight: 600;
                color: #cccccc;
            }
            QDockWidget::title {
                background-color: #2d2d30;
                padding: 8px;
                border-bottom: 1px solid #3e3e42;
            }
        """)

        self._tiles: Dict[str, MetricTile] = {}
        self._positions: Dict[str, Tuple[int, int]] = {}  # metric_id -> (row, col)
        self._maximized_metric: Optional[str] = None

        root = QWidget()
        self.setWidget(root)
        layout = QVBoxLayout(root)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)

        splitter = QSplitter(Qt.Vertical)
        splitter.setChildrenCollapsible(True)  # Allow palette to be collapsed
        layout.addWidget(splitter, 1)

        # Palette (compact, collapsible section at top)
        palette_container = QWidget()
        palette_container.setMaximumHeight(160)  # Keep palette compact
        pal_layout = QVBoxLayout(palette_container)
        pal_layout.setContentsMargins(0, 0, 0, 0)
        pal_layout.setSpacing(4)

        pal_header = QLabel(" Available Graphs (drag or double-click)")
        pal_header.setStyleSheet("color: #4ec9b0; font-weight: 600; font-size: 11px;")
        pal_layout.addWidget(pal_header)

        self.palette = _DraggableListWidget()
        self.palette.setSelectionMode(QListWidget.SingleSelection)
        self.palette.setFixedHeight(90)  # Compact palette list
        self.palette.setStyleSheet(
            """
            QListWidget { 
                background-color: #1e1e1e; 
                border: 1px solid #3e3e42; 
                border-radius: 6px; 
                color: #cccccc;
                font-size: 12px;
            }
            QListWidget::item { 
                padding: 4px 8px;
                border-radius: 4px;
            }
            QListWidget::item:hover {
                background-color: #2d2d30;
            }
            QListWidget::item:selected { 
                background-color: #094771; 
                color: #ffffff; 
            }
            """
        )
        for spec in METRICS:
            item = QListWidgetItem(spec.title)
            item.setData(Qt.UserRole, spec.metric_id)
            self.palette.addItem(item)
        self.palette.itemDoubleClicked.connect(lambda it: self.add_metric(it.data(Qt.UserRole)))
        pal_layout.addWidget(self.palette, 1)

        splitter.addWidget(palette_container)

        # Canvas (main graph area - should take most of the space)
        self.canvas = QFrame()
        self.canvas.setAcceptDrops(True)
        self.canvas.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Expanding
        )
        self.canvas.setMinimumHeight(300)
        self.canvas.setStyleSheet("""
            QFrame { 
                background-color: #1e1e1e; 
                border: 1px solid #3e3e42; 
                border-radius: 6px; 
            }
        """)
        self.grid = QGridLayout(self.canvas)
        self.grid.setContentsMargins(10, 10, 10, 10)
        self.grid.setSpacing(10)
        splitter.addWidget(self.canvas)

        # Give much more space to the canvas (graphs) than the palette
        splitter.setSizes([120, 600])

        # Optimized timer: 5 Hz (200ms) is sufficient for smooth visualization
        # Combined with per-tile throttling, this reduces CPU/GPU load significantly
        self._timer = QTimer(self)
        self._timer.setInterval(200)  # 5 Hz - optimal for training visualization
        self._timer.timeout.connect(self._on_tick)
        # Timer is NOT started by default - only when graphs are added
        
        # Connect to performance manager for dynamic interval adjustment
        pm = get_performance_manager()
        pm.limits_changed.connect(self._on_performance_limits_changed)
    
    def _on_performance_limits_changed(self, limits) -> None:
        """Adjust timer interval based on performance mode."""
        if self._timer.isActive():
            self._timer.setInterval(limits.graph_update_interval)

    def _find_spec(self, metric_id: str) -> Optional[MetricSpec]:
        for s in METRICS:
            if s.metric_id == metric_id:
                return s
        return None

    def add_metric(self, metric_id: str) -> None:
        metric_id = str(metric_id or "")
        if not metric_id or metric_id in self._tiles:
            return
        if len(self._tiles) >= 4:
            return  # baseline future-proof grid

        spec = self._find_spec(metric_id)
        if spec is None:
            return

        tile = MetricTile(spec, parent=self.canvas)
        tile.btn_close.clicked.connect(lambda: self.remove_metric(metric_id))
        tile.btn_max.clicked.connect(lambda: self.toggle_maximize(metric_id))
        self._tiles[metric_id] = tile

        self._place_tiles()
        
        # Start timer if we have tiles
        if self._tiles and not self._timer.isActive():
            self._timer.start()

    def remove_metric(self, metric_id: str) -> None:
        metric_id = str(metric_id or "")
        tile = self._tiles.pop(metric_id, None)
        self._positions.pop(metric_id, None)
        if tile is not None:
            tile.setParent(None)
            tile.deleteLater()
        if self._maximized_metric == metric_id:
            self._maximized_metric = None
        self._place_tiles()
        
        # Stop timer if no tiles remain
        if not self._tiles and self._timer.isActive():
            self._timer.stop()

    def toggle_maximize(self, metric_id: str) -> None:
        metric_id = str(metric_id or "")
        if metric_id not in self._tiles:
            return
        self._maximized_metric = None if self._maximized_metric == metric_id else metric_id
        self._place_tiles()

    def _clear_grid(self) -> None:
        """Remove all widgets and reset stretch factors."""
        while self.grid.count():
            item = self.grid.takeAt(0)
            w = item.widget()
            if w is not None:
                w.setParent(None)
        # Reset all stretch factors (up to 4 rows/cols max)
        for i in range(4):
            self.grid.setRowStretch(i, 0)
            self.grid.setColumnStretch(i, 0)

    def _place_tiles(self) -> None:
        """
        Dynamically place tiles based on count:
        - 1 tile: Full canvas (100% space)
        - 2 tiles: Vertical stack (each gets 50% height, 100% width)
        - 3 tiles: 2 on top row, 1 centered on bottom (or spanning full width)
        - 4 tiles: 2×2 grid
        
        This ensures optimal space utilization and readability.
        """
        self._clear_grid()

        # Handle maximized view: one tile fills the canvas
        if self._maximized_metric and self._maximized_metric in self._tiles:
            tile = self._tiles[self._maximized_metric]
            for mid, t in self._tiles.items():
                t.setVisible(mid == self._maximized_metric)
            self.grid.addWidget(tile, 0, 0, 1, 1)
            self.grid.setRowStretch(0, 1)
            self.grid.setColumnStretch(0, 1)
            return

        # Make all tiles visible
        for t in self._tiles.values():
            t.setVisible(True)

        metric_ids = list(self._tiles.keys())
        count = len(metric_ids)

        if count == 0:
            # No tiles - nothing to do
            return

        elif count == 1:
            # Single tile: full canvas space
            tile = self._tiles[metric_ids[0]]
            self._positions[metric_ids[0]] = (0, 0)
            self.grid.addWidget(tile, 0, 0, 1, 1)
            self.grid.setRowStretch(0, 1)
            self.grid.setColumnStretch(0, 1)

        elif count == 2:
            # Two tiles: vertical stack (better for comparing metrics over time)
            # Each tile gets full width, 50% height
            for idx, mid in enumerate(metric_ids):
                self._positions[mid] = (idx, 0)
                self.grid.addWidget(self._tiles[mid], idx, 0, 1, 1)
            self.grid.setRowStretch(0, 1)
            self.grid.setRowStretch(1, 1)
            self.grid.setColumnStretch(0, 1)

        elif count == 3:
            # Three tiles: 2 on top, 1 spanning bottom (for visual balance)
            # Top row: 2 tiles side by side
            self._positions[metric_ids[0]] = (0, 0)
            self._positions[metric_ids[1]] = (0, 1)
            self.grid.addWidget(self._tiles[metric_ids[0]], 0, 0, 1, 1)
            self.grid.addWidget(self._tiles[metric_ids[1]], 0, 1, 1, 1)
            # Bottom row: 1 tile spanning both columns
            self._positions[metric_ids[2]] = (1, 0)
            self.grid.addWidget(self._tiles[metric_ids[2]], 1, 0, 1, 2)
            self.grid.setRowStretch(0, 1)
            self.grid.setRowStretch(1, 1)
            self.grid.setColumnStretch(0, 1)
            self.grid.setColumnStretch(1, 1)

        else:
            # Four or more tiles: 2×2 grid (limit to 4)
            for idx, mid in enumerate(metric_ids[:4]):
                row = idx // 2
                col = idx % 2
                self._positions[mid] = (row, col)
                self.grid.addWidget(self._tiles[mid], row, col, 1, 1)
            self.grid.setRowStretch(0, 1)
            self.grid.setRowStretch(1, 1)
            self.grid.setColumnStretch(0, 1)
            self.grid.setColumnStretch(1, 1)

    def _on_tick(self) -> None:
        # Update only visible tiles; timer throttled at 5 Hz (200ms)
        # Each tile also has internal throttling for further optimization
        for tile in self._tiles.values():
            if tile.isVisible():
                tile.on_timer_tick()

    def start_visualization(self) -> None:
        """Start the visualization timer and show the dock."""
        if self._tiles and not self._timer.isActive():
            self._timer.start()
        if self._tiles:
            self.show()

    def stop_visualization(self) -> None:
        """Stop the visualization timer."""
        if self._timer.isActive():
            self._timer.stop()

    def clear_all_data(self) -> None:
        """Clear all graph data buffers (called when starting new training)."""
        for tile in self._tiles.values():
            tile._buf_x.clear()
            tile._buf_y.clear()
            tile._last_step = 0
            tile._data_changed = False
            tile._cached_x = None  # Clear decimation cache
            tile._cached_y = None
            tile._last_redraw_time = 0.0
            tile._best_val = None  # Reset best val for new run
            # Reset view state for fresh training
            tile._auto_range_enabled = True
            if hasattr(tile, '_user_interacting'):
                tile._user_interacting = False
            if tile.curve is not None:
                tile.curve.setData([], [])

    def clear_and_remove_all(self) -> None:
        """Remove all tiles and stop timer (reset to empty state)."""
        self.stop_visualization()
        metric_ids = list(self._tiles.keys())
        for mid in metric_ids:
            self.remove_metric(mid)

    def has_graphs(self) -> bool:
        """Check if any graphs are configured."""
        return len(self._tiles) > 0

    def configure_for_nodes(self, node_types: set[str]) -> None:
        """Configure which graphs to show based on visualization nodes in the pipeline.
        
        Args:
            node_types: Set of node type names present in the pipeline.
        """
        # Map visualization node types to metric IDs
        node_to_metric = {
            "dl_training_loss_graph": "training_loss",
            "dl_validation_loss_graph": "validation_loss",
            "dl_gradient_norm_graph": "gradient_norm",
        }
        
        # Determine which metrics should be shown
        desired_metrics = set()
        for node_type, metric_id in node_to_metric.items():
            if node_type in node_types:
                desired_metrics.add(metric_id)
        
        # Remove metrics that are no longer needed
        current_metrics = set(self._tiles.keys())
        for mid in current_metrics - desired_metrics:
            self.remove_metric(mid)
        
        # Add new metrics
        for mid in desired_metrics - current_metrics:
            self.add_metric(mid)

    # Drag/drop from palette or from another tile
    def dragEnterEvent(self, event) -> None:  # type: ignore[override]
        if event.mimeData().hasText():
            event.acceptProposedAction()
        else:
            event.ignore()

    def dropEvent(self, event) -> None:  # type: ignore[override]
        metric_id = event.mimeData().text().strip()
        if not metric_id:
            return
        # If dropping an existing tile, rotate order (simple, deterministic move)
        if metric_id in self._tiles:
            keys = list(self._tiles.keys())
            if metric_id in keys:
                keys.remove(metric_id)
                keys.insert(0, metric_id)
                self._tiles = {k: self._tiles[k] for k in keys}
                self._place_tiles()
                event.acceptProposedAction()
                return
        # Otherwise add from palette
        self.add_metric(metric_id)
        event.acceptProposedAction()

