"""
Build PyQtGraph widgets from plot_spec dicts (used by GraphManager._create_widget_from_data).
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from PySide6.QtCore import QRectF
from PySide6.QtWidgets import QWidget, QVBoxLayout, QLabel

try:
    import pyqtgraph as pg
    pg.setConfigOptions(antialias=True)
except Exception:
    pg = None

from ..core.plot_spec import get_plot_type

# Dark theme colors to match the app
PLOT_BG = "#252526"
AXIS_PEN = "#3e3e42"
TEXT_COLOR = "#e0e0e0"


def build_widget_from_spec(spec: Dict[str, Any], parent: Optional[QWidget] = None) -> Optional[QWidget]:
    """Dispatch by plot_type to the appropriate builder. Returns a QWidget or None."""
    plot_type = get_plot_type(spec)
    if plot_type == "histogram":
        return build_histogram(spec, parent)
    if plot_type == "scatter":
        return build_scatter(spec, parent)
    if plot_type == "correlation_heatmap":
        return build_heatmap(spec, parent)
    if plot_type == "box":
        return build_boxplot(spec, parent)
    if plot_type == "line":
        return build_lineplot(spec, parent)
    if pg is None:
        placeholder = QLabel("PyQtGraph not available")
        placeholder.setStyleSheet("color: #808080; padding: 16px;")
        return placeholder
    placeholder = QLabel(f"Unsupported plot type: {plot_type}")
    placeholder.setStyleSheet("color: #808080; padding: 16px;")
    return placeholder


def build_histogram(spec: Dict[str, Any], parent: Optional[QWidget] = None) -> QWidget:
    """Build a PyQtGraph histogram from a plot_spec with precomputed bin_edges and counts."""
    container = QWidget(parent)
    layout = QVBoxLayout(container)
    layout.setContentsMargins(0, 0, 0, 0)

    if pg is None:
        layout.addWidget(QLabel("PyQtGraph not available"))
        return container

    title = spec.get("title", "Histogram")
    bin_edges = spec.get("bin_edges")
    counts = spec.get("counts")
    if bin_edges is None or counts is None or len(bin_edges) < 2 or len(counts) == 0:
        layout.addWidget(QLabel("No histogram data"))
        return container

    try:
        import numpy as np
        bin_edges = np.asarray(bin_edges)
        counts = np.asarray(counts)
    except Exception:
        layout.addWidget(QLabel("Invalid histogram data"))
        return container

    # Bar centers and widths
    widths = bin_edges[1:] - bin_edges[:-1]
    centers = bin_edges[:-1] + widths / 2.0

    plot = pg.PlotWidget(background=PLOT_BG, parent=container)
    plot.setTitle(title, color=TEXT_COLOR)
    plot.getAxis("bottom").setPen(AXIS_PEN)
    plot.getAxis("left").setPen(AXIS_PEN)
    plot.getAxis("bottom").setTextPen(TEXT_COLOR)
    plot.getAxis("left").setTextPen(TEXT_COLOR)

    # Bar color from spec (default teal)
    bar_color = spec.get("bar_color", "#4ec9b0")
    if not isinstance(bar_color, str) or not bar_color.strip().startswith("#"):
        bar_color = "#4ec9b0"
    bar_color = str(bar_color).strip()
    # BarGraphItem expects x, height, width (and optionally x offset for bar position)
    bar = pg.BarGraphItem(
        x=centers,
        height=counts,
        width=widths * 0.9,
        brush=pg.mkBrush(bar_color),
        pen=pg.mkPen(AXIS_PEN, width=1),
    )
    plot.addItem(bar)
    x_min, x_max = float(bin_edges[0]), float(bin_edges[-1])
    y_max = float(max(counts) * 1.05) if counts.size else 1.0
    y_min = 0.0
    plot.setXRange(x_min, x_max, padding=0.02)
    plot.setYRange(y_min, y_max, padding=0.02)
    # Lock zoom/pan to data bounds: user can zoom in but not out past these limits
    vb = plot.getViewBox()
    vb.setLimits(xMin=x_min, xMax=x_max, yMin=y_min, yMax=y_max)

    layout.addWidget(plot)
    return container


def build_scatter(spec: Dict[str, Any], parent: Optional[QWidget] = None) -> QWidget:
    """Build a PyQtGraph scatter plot from a plot_spec with x, y, and optional per-point colors."""
    container = QWidget(parent)
    layout = QVBoxLayout(container)
    layout.setContentsMargins(0, 0, 0, 0)

    if pg is None:
        layout.addWidget(QLabel("PyQtGraph not available"))
        return container

    title = spec.get("title", "Scatter Plot")
    x_vals = spec.get("x")
    y_vals = spec.get("y")
    if x_vals is None or y_vals is None or len(x_vals) != len(y_vals):
        layout.addWidget(QLabel("No scatter data"))
        return container

    try:
        import numpy as np
        x_arr = np.asarray(x_vals, dtype=float)
        y_arr = np.asarray(y_vals, dtype=float)
    except Exception:
        layout.addWidget(QLabel("Invalid scatter data"))
        return container

    colors = spec.get("colors")
    point_color = spec.get("point_color", "#007acc")
    if not isinstance(point_color, str) or not point_color.strip().startswith("#"):
        point_color = "#007acc"
    point_size = max(1, min(50, int(spec.get("point_size", 5))))
    x_label = spec.get("x_label", "")
    y_label = spec.get("y_label", "")

    plot = pg.PlotWidget(background=PLOT_BG, parent=container)
    plot.setTitle(title, color=TEXT_COLOR)
    plot.getAxis("bottom").setPen(AXIS_PEN)
    plot.getAxis("left").setPen(AXIS_PEN)
    plot.getAxis("bottom").setTextPen(TEXT_COLOR)
    plot.getAxis("left").setTextPen(TEXT_COLOR)
    if x_label:
        plot.setLabel("bottom", x_label)
    if y_label:
        plot.setLabel("left", y_label)

    # Per-point brushes if colors list provided and matches length
    if colors and len(colors) == len(x_arr):
        brushes = [pg.mkBrush(c if isinstance(c, str) and c.startswith("#") else point_color) for c in colors]
        scatter = pg.ScatterPlotItem(
            x=x_arr,
            y=y_arr,
            size=point_size,
            brush=brushes,
            pen=pg.mkPen(None),
        )
    else:
        scatter = pg.ScatterPlotItem(
            x=x_arr,
            y=y_arr,
            size=point_size,
            brush=pg.mkBrush(point_color),
            pen=pg.mkPen(AXIS_PEN, width=1),
        )
    plot.addItem(scatter)

    if x_arr.size > 0 and y_arr.size > 0:
        x_min, x_max = float(x_arr.min()), float(x_arr.max())
        y_min, y_max = float(y_arr.min()), float(y_arr.max())
        dx = (x_max - x_min) * 0.05 if x_max > x_min else 0.5
        dy = (y_max - y_min) * 0.05 if y_max > y_min else 0.5
        plot.setXRange(x_min - dx, x_max + dx, padding=0.02)
        plot.setYRange(y_min - dy, y_max + dy, padding=0.02)
        vb = plot.getViewBox()
        vb.setLimits(xMin=x_min - dx, xMax=x_max + dx, yMin=y_min - dy, yMax=y_max + dy)

    layout.addWidget(plot)
    return container


def build_heatmap(spec: Dict[str, Any], parent: Optional[QWidget] = None) -> QWidget:
    """Build a correlation heatmap from a plot_spec with matrix and labels (Phase 4)."""
    container = QWidget(parent)
    layout = QVBoxLayout(container)
    layout.setContentsMargins(0, 0, 0, 0)

    if pg is None:
        layout.addWidget(QLabel("PyQtGraph not available"))
        return container

    import numpy as np
    matrix = spec.get("matrix")
    labels = spec.get("labels") or []
    if not matrix or not labels:
        layout.addWidget(QLabel("No heatmap data"))
        return container

    try:
        arr = np.asarray(matrix, dtype=float)
    except Exception:
        layout.addWidget(QLabel("Invalid heatmap data"))
        return container

    title = spec.get("title", "Correlation Heatmap")
    show_values = spec.get("show_values", True)
    nrows, ncols = arr.shape

    # Flip so row 0 is at top (PyQtGraph y increases upward)
    arr = arr[::-1, :]

    plot = pg.PlotWidget(background=PLOT_BG, parent=container)
    plot.setTitle(title, color=TEXT_COLOR)
    plot.getAxis("bottom").setPen(AXIS_PEN)
    plot.getAxis("left").setPen(AXIS_PEN)
    plot.getAxis("bottom").setTextPen(TEXT_COLOR)
    plot.getAxis("left").setTextPen(TEXT_COLOR)
    img = pg.ImageItem(image=arr)
    img.setRect(QRectF(0, 0, ncols, nrows))
    img.setLevels([-1.0, 1.0])
    lut = _make_rdbu_lut()
    img.setLookupTable(lut)
    plot.addItem(img)
    plot.setAspectLocked(True)
    plot.setXRange(0, ncols)
    plot.setYRange(0, nrows)
    if labels:
        ax_bottom = plot.getAxis("bottom")
        ax_left = plot.getAxis("left")
        ax_bottom.setTicks([[(i + 0.5, labels[i]) for i in range(ncols)]])
        ax_left.setTicks([[(nrows - 0.5 - i, labels[i]) for i in range(nrows)]])
    if show_values and nrows <= 20 and ncols <= 20:
        for i in range(nrows):
            for j in range(ncols):
                val = arr[i, j]
                text = pg.TextItem(text=f"{val:.2f}", color=TEXT_COLOR, anchor=(0.5, 0.5))
                text.setPos(j + 0.5, i + 0.5)
                plot.addItem(text)
    layout.addWidget(plot)
    return container


def _make_rdbu_lut(n: int = 256):
    """Build a blue (-1) -> white (0) -> red (1) lookup table for correlation heatmap."""
    import numpy as np
    lut = np.zeros((n, 4), dtype=np.uint8)
    for i in range(n):
        t = (i / (n - 1)) * 2 - 1  # -1 to 1
        if t < 0:
            r = int(255 * (1 + t))
            g = int(255 * (1 + t))
            b = 255
        else:
            r = 255
            g = int(255 * (1 - t))
            b = int(255 * (1 - t))
        lut[i] = [r, g, b, 255]
    return lut


# Palette for grouped box plots (when group_by is set)
BOX_PALETTE = ["#4ec9b0", "#007acc", "#ce9178", "#c586c0", "#569cd6", "#dcdcaa"]


def build_boxplot(spec: Dict[str, Any], parent: Optional[QWidget] = None) -> QWidget:
    """Build box plot(s) from plot_spec: single box or grouped (one box per group)."""
    container = QWidget(parent)
    layout = QVBoxLayout(container)
    layout.setContentsMargins(0, 0, 0, 0)

    if pg is None:
        layout.addWidget(QLabel("PyQtGraph not available"))
        return container

    title = spec.get("title", "Box Plot")
    box_color = spec.get("box_color", "#4ec9b0")
    if not isinstance(box_color, str) or not (box_color or "").strip().startswith("#"):
        box_color = "#4ec9b0"
    box_color = (box_color or "#4ec9b0").strip()
    pen = pg.mkPen(AXIS_PEN, width=1)

    plot = pg.PlotWidget(background=PLOT_BG, parent=container)
    plot.setTitle(title, color=TEXT_COLOR)
    plot.getAxis("bottom").setPen(AXIS_PEN)
    plot.getAxis("left").setPen(AXIS_PEN)
    plot.getAxis("bottom").setTextPen(TEXT_COLOR)
    plot.getAxis("left").setTextPen(TEXT_COLOR)

    groups = spec.get("groups")
    if groups and len(groups) > 0:
        # Grouped: one box per group at x = 0, 1, 2, ...
        width = 0.35
        all_ymin, all_ymax = float("inf"), float("-inf")
        for i, g in enumerate(groups):
            q1 = float(g.get("q1", 0))
            q2 = float(g.get("q2", 0))
            q3 = float(g.get("q3", 0))
            low = float(g.get("whisker_low", 0))
            high = float(g.get("whisker_high", 0))
            color = BOX_PALETTE[i % len(BOX_PALETTE)]
            brush = pg.mkBrush(color)
            x_center = float(i)
            box = pg.PlotCurveItem(
                x=[x_center - width, x_center + width, x_center + width, x_center - width, x_center - width],
                y=[q1, q1, q3, q3, q1],
                fillLevel=q1,
                brush=brush,
                pen=pen,
            )
            plot.addItem(box)
            plot.addItem(pg.PlotDataItem(x=[x_center - width, x_center + width], y=[q2, q2], pen=pg.mkPen(TEXT_COLOR, width=2)))
            plot.addItem(pg.PlotDataItem(x=[x_center, x_center], y=[q1, low], pen=pen))
            plot.addItem(pg.PlotDataItem(x=[x_center, x_center], y=[q3, high], pen=pen))
            cap_w = width * 0.3
            plot.addItem(pg.PlotDataItem(x=[x_center - cap_w, x_center + cap_w], y=[low, low], pen=pen))
            plot.addItem(pg.PlotDataItem(x=[x_center - cap_w, x_center + cap_w], y=[high, high], pen=pen))
            if high > low:
                all_ymin = min(all_ymin, low)
                all_ymax = max(all_ymax, high)
            else:
                all_ymin = min(all_ymin, low - 0.5)
                all_ymax = max(all_ymax, high + 0.5)
        labels = [g.get("label", str(i)) for i, g in enumerate(groups)]
        plot.getAxis("bottom").setTicks([[(i, labels[i]) for i in range(len(labels))]])
        x_min, x_max = -0.5, len(groups) - 0.5
        if all_ymin == float("inf"):
            all_ymin, all_ymax = -0.5, 0.5
        pad = 0.05 * (all_ymax - all_ymin) if all_ymax > all_ymin else 0.5
        plot.setXRange(x_min, x_max)
        plot.setYRange(all_ymin - pad, all_ymax + pad, padding=0.05)
        vb = plot.getViewBox()
        vb.setLimits(xMin=x_min, xMax=x_max, yMin=all_ymin - pad, yMax=all_ymax + pad)
    else:
        # Single box
        q1 = float(spec.get("q1", 0))
        q2 = float(spec.get("q2", 0))
        q3 = float(spec.get("q3", 0))
        low = float(spec.get("whisker_low", 0))
        high = float(spec.get("whisker_high", 0))
        x_center = 0.0
        width = 0.4
        brush = pg.mkBrush(box_color)
        box = pg.PlotCurveItem(
            x=[x_center - width, x_center + width, x_center + width, x_center - width, x_center - width],
            y=[q1, q1, q3, q3, q1],
            fillLevel=q1,
            brush=brush,
            pen=pen,
        )
        plot.addItem(box)
        plot.addItem(pg.PlotDataItem(x=[x_center - width, x_center + width], y=[q2, q2], pen=pg.mkPen(TEXT_COLOR, width=2)))
        plot.addItem(pg.PlotDataItem(x=[x_center, x_center], y=[q1, low], pen=pen))
        plot.addItem(pg.PlotDataItem(x=[x_center, x_center], y=[q3, high], pen=pen))
        cap_w = width * 0.3
        plot.addItem(pg.PlotDataItem(x=[x_center - cap_w, x_center + cap_w], y=[low, low], pen=pen))
        plot.addItem(pg.PlotDataItem(x=[x_center - cap_w, x_center + cap_w], y=[high, high], pen=pen))
        y_min = min(low, q1) - 0.05 * (high - low) if high > low else low - 0.5
        y_max = max(high, q3) + 0.05 * (high - low) if high > low else high + 0.5
        plot.setXRange(x_center - 1, x_center + 1)
        plot.setYRange(y_min, y_max, padding=0.05)
        vb = plot.getViewBox()
        vb.setLimits(xMin=x_center - 1, xMax=x_center + 1, yMin=y_min, yMax=y_max)

    layout.addWidget(plot)
    return container


# Palette for multi-series line plot (Phase 5)
LINE_PALETTE = ["#007acc", "#4ec9b0", "#ce9178", "#c586c0", "#569cd6", "#dcdcaa"]


def build_lineplot(spec: Dict[str, Any], parent: Optional[QWidget] = None) -> QWidget:
    """Build a line plot from plot_spec: single (x, y) or multiple series (series_by). Phase 5."""
    container = QWidget(parent)
    layout = QVBoxLayout(container)
    layout.setContentsMargins(0, 0, 0, 0)

    if pg is None:
        layout.addWidget(QLabel("PyQtGraph not available"))
        return container

    import numpy as np
    title = spec.get("title", "Line Plot")
    x_label = spec.get("x_label", "")
    y_label = spec.get("y_label", "")
    line_color = spec.get("line_color", "#007acc")
    if not isinstance(line_color, str) or not (line_color or "").strip().startswith("#"):
        line_color = "#007acc"
    line_color = (line_color or "#007acc").strip()
    line_width = max(1, min(10, int(spec.get("line_width", 2))))

    plot = pg.PlotWidget(background=PLOT_BG, parent=container)
    plot.setTitle(title, color=TEXT_COLOR)
    plot.getAxis("bottom").setPen(AXIS_PEN)
    plot.getAxis("left").setPen(AXIS_PEN)
    plot.getAxis("bottom").setTextPen(TEXT_COLOR)
    plot.getAxis("left").setTextPen(TEXT_COLOR)
    if x_label:
        plot.setLabel("bottom", x_label)
    if y_label:
        plot.setLabel("left", y_label)

    # Use PlotCurveItem for line-only drawing (reliable and less lag than PlotDataItem with symbols)
    def add_line_curve(ax, ay, color, width):
        arr_x = np.asarray(ax, dtype=np.float64)
        arr_y = np.asarray(ay, dtype=np.float64)
        if arr_x.size == 0 or arr_y.size != arr_x.size:
            return None
        curve = pg.PlotCurveItem(
            x=arr_x,
            y=arr_y,
            pen=pg.mkPen(color, width=width),
        )
        return curve

    series_list = spec.get("series")
    if series_list and len(series_list) > 0:
        x_min, x_max = float("inf"), float("-inf")
        y_min, y_max = float("inf"), float("-inf")
        for i, s in enumerate(series_list):
            x_vals = s.get("x") or []
            y_vals = s.get("y") or []
            if len(x_vals) != len(y_vals) or len(x_vals) == 0:
                continue
            color = LINE_PALETTE[i % len(LINE_PALETTE)]
            curve = add_line_curve(x_vals, y_vals, color, line_width)
            if curve is not None:
                plot.addItem(curve)
                xa = np.asarray(x_vals, dtype=np.float64)
                ya = np.asarray(y_vals, dtype=np.float64)
                x_min = min(x_min, float(np.nanmin(xa)))
                x_max = max(x_max, float(np.nanmax(xa)))
                y_min = min(y_min, float(np.nanmin(ya)))
                y_max = max(y_max, float(np.nanmax(ya)))
        if x_min != float("inf"):
            dx = (x_max - x_min) * 0.02 if x_max > x_min else 0.5
            dy = (y_max - y_min) * 0.05 if y_max > y_min else 0.5
            plot.setXRange(x_min - dx, x_max + dx, padding=0.02)
            plot.setYRange(y_min - dy, y_max + dy, padding=0.02)
            vb = plot.getViewBox()
            vb.setLimits(xMin=x_min - dx, xMax=x_max + dx, yMin=y_min - dy, yMax=y_max + dy)
    else:
        x_vals = spec.get("x")
        y_vals = spec.get("y")
        if x_vals is None or y_vals is None:
            x_vals = []
            y_vals = []
        if not x_vals or not y_vals or len(x_vals) != len(y_vals):
            layout.addWidget(QLabel("No line data"))
            return container
        x_arr = np.asarray(x_vals, dtype=np.float64)
        y_arr = np.asarray(y_vals, dtype=np.float64)
        if x_arr.size == 0 or y_arr.size == 0:
            layout.addWidget(QLabel("No line data"))
            return container
        curve = pg.PlotCurveItem(
            x=x_arr,
            y=y_arr,
            pen=pg.mkPen(line_color, width=line_width),
        )
        plot.addItem(curve)
        x_min, x_max = float(np.nanmin(x_arr)), float(np.nanmax(x_arr))
        y_min, y_max = float(np.nanmin(y_arr)), float(np.nanmax(y_arr))
        dx = (x_max - x_min) * 0.02 if x_max > x_min else 0.5
        dy = (y_max - y_min) * 0.05 if y_max > y_min else 0.5
        plot.setXRange(x_min - dx, x_max + dx, padding=0.02)
        plot.setYRange(y_min - dy, y_max + dy, padding=0.02)
        vb = plot.getViewBox()
        vb.setLimits(xMin=x_min - dx, xMax=x_max + dx, yMin=y_min - dy, yMax=y_max + dy)

    layout.addWidget(plot)
    return container
