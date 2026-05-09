"""
Build PyQtGraph widgets from plot_spec dicts (used by GraphManager._create_widget_from_data).
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from PySide6.QtCore import QRectF
from PySide6.QtWidgets import QWidget, QVBoxLayout, QHBoxLayout, QLabel, QCheckBox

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


def _apply_theme(plot: "pg.PlotWidget", spec: Dict[str, Any]) -> None:
    """Apply renderer-level theme color and grid visibility to a PlotWidget.

    Reads ``_theme_color`` and ``_show_grid`` stamped by ``_exec_render_plot``.
    Called immediately after creating every PlotWidget so the canvas background
    and grid reflect the user's choice on the Chart Renderer node.
    """
    if pg is None:
        return
    theme = (spec.get("_theme_color") or PLOT_BG).strip()
    if not theme.startswith("#"):
        theme = PLOT_BG
    show_grid = bool(spec.get("_show_grid", False))

    plot.setBackground(theme)
    if show_grid:
        plot.showGrid(x=True, y=True, alpha=0.25)
    else:
        plot.showGrid(x=False, y=False)


def _add_chart_legend_footer(layout: QVBoxLayout, spec: Dict[str, Any]) -> None:
    """Add a footer line to non-evaluation charts: X axis, Y axis, Dataset name, Date."""
    x_axis = (spec.get("x_axis_label") or spec.get("x_label") or "").strip()
    y_axis = (spec.get("y_axis_label") or spec.get("y_label") or "").strip()
    dataset_name = (spec.get("dataset_name") or "").strip()
    chart_date = (spec.get("chart_date") or "").strip()
    if not any([x_axis, y_axis, dataset_name, chart_date]):
        return
    parts = []
    if x_axis:
        parts.append(f"X: {x_axis}")
    if y_axis:
        parts.append(f"Y: {y_axis}")
    if dataset_name:
        parts.append(f"Dataset: {dataset_name}")
    if chart_date:
        parts.append(f"Date: {chart_date}")
    footer = QLabel("  |  ".join(parts))
    footer.setStyleSheet(f"color: #808080; font-size: 10px; padding: 4px 0; background: transparent;")
    footer.setWordWrap(True)
    layout.addWidget(footer)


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
    if plot_type == "roc_curve":
        return build_roc_curve(spec, parent)
    if plot_type == "pr_curve":
        return build_pr_curve(spec, parent)
    if plot_type == "confusion_matrix":
        return build_confusion_matrix(spec, parent)
    if plot_type == "residual_plot":
        return build_residual_plot(spec, parent)
    if plot_type == "prediction_vs_actual":
        return build_prediction_vs_actual(spec, parent)
    if plot_type == "placeholder_message":
        return build_placeholder_message(spec, parent)
    if plot_type == "canvas":
        return build_canvas_widget(spec, parent)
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
    _apply_theme(plot, spec)
    plot.setTitle(title, color=TEXT_COLOR)
    plot.getAxis("bottom").setPen(AXIS_PEN)
    plot.getAxis("left").setPen(AXIS_PEN)
    plot.getAxis("bottom").setTextPen(TEXT_COLOR)
    plot.getAxis("left").setTextPen(TEXT_COLOR)

    # Per-bar coloring (data_sync): palette_colors has one entry per bin.
    # Single-color fallback: palette_colors[0] or bar_color field.
    palette_colors = spec.get("palette_colors")
    n_bins = len(counts)
    if palette_colors and isinstance(palette_colors, list) and len(palette_colors) == n_bins:
        # Data-sync mode — each bar gets its own brush ranked by count
        brushes = [pg.mkBrush(c) for c in palette_colors]
        bar = pg.BarGraphItem(
            x=centers,
            height=counts,
            width=widths * 0.9,
            brushes=brushes,
            pen=pg.mkPen(AXIS_PEN, width=1),
        )
    else:
        if palette_colors and isinstance(palette_colors, list) and len(palette_colors) > 0:
            bar_color = palette_colors[0]
        else:
            bar_color = spec.get("bar_color", "#4ec9b0")
        if not isinstance(bar_color, str) or not bar_color.strip().startswith("#"):
            bar_color = "#4ec9b0"
        bar = pg.BarGraphItem(
            x=centers,
            height=counts,
            width=widths * 0.9,
            brush=pg.mkBrush(str(bar_color).strip()),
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
    _add_chart_legend_footer(layout, spec)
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
    _apply_theme(plot, spec)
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
    _add_chart_legend_footer(layout, spec)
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
    _apply_theme(plot, spec)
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
    _add_chart_legend_footer(layout, spec)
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
    
    # Extract color for the single-box fallback if a palette is provided
    palette_colors = spec.get("palette_colors")
    if palette_colors and len(palette_colors) > 0:
        box_color = palette_colors[0]
    else:
        box_color = spec.get("box_color", "#4ec9b0")
        
    if not isinstance(box_color, str) or not (box_color or "").strip().startswith("#"):
        box_color = "#4ec9b0"
    box_color = (box_color or "#4ec9b0").strip()
    pen = pg.mkPen(AXIS_PEN, width=1)

    plot = pg.PlotWidget(background=PLOT_BG, parent=container)
    _apply_theme(plot, spec)
    plot.setTitle(title, color=TEXT_COLOR)
    plot.getAxis("bottom").setPen(AXIS_PEN)
    plot.getAxis("left").setPen(AXIS_PEN)
    plot.getAxis("bottom").setTextPen(TEXT_COLOR)
    plot.getAxis("left").setTextPen(TEXT_COLOR)

    groups = spec.get("groups")
    if groups and len(groups) > 0:
        # Use user-defined spectrum palette if available, otherwise fall back to default
        palette_colors = spec.get("palette_colors")
        if not palette_colors or len(palette_colors) < len(groups):
            palette_colors = None  # Use default BOX_PALETTE cycling

        # Grouped: one box per group at x = 0, 1, 2, ...
        width = 0.35
        all_ymin, all_ymax = float("inf"), float("-inf")
        group_color_map = {}  # label -> color hex for legend
        for i, g in enumerate(groups):
            q1 = float(g.get("q1", 0))
            q2 = float(g.get("q2", 0))
            q3 = float(g.get("q3", 0))
            low = float(g.get("whisker_low", 0))
            high = float(g.get("whisker_high", 0))
            if palette_colors:
                color = palette_colors[i]
            else:
                color = BOX_PALETTE[i % len(BOX_PALETTE)]
            group_color_map[g.get("label", str(i))] = color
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
    _add_chart_legend_footer(layout, spec)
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
    _apply_theme(plot, spec)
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
        spec_palette = spec.get("palette_colors")
        active_palette = spec_palette if (spec_palette and len(spec_palette) > 0) else LINE_PALETTE
        x_min, x_max = float("inf"), float("-inf")
        y_min, y_max = float("inf"), float("-inf")
        for i, s in enumerate(series_list):
            x_vals = s.get("x") or []
            y_vals = s.get("y") or []
            if len(x_vals) != len(y_vals) or len(x_vals) == 0:
                continue
            color = active_palette[i % len(active_palette)]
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
    _add_chart_legend_footer(layout, spec)
    return container


# Palette for multi-curve ROC/PR (first curve uses curve_color from spec)
CURVE_PALETTE = ["#4ec9b0", "#007acc", "#ce9178", "#c586c0", "#569cd6", "#dcdcaa"]


def build_roc_curve(spec: Dict[str, Any], parent: Optional[QWidget] = None) -> QWidget:
    """Build ROC curve plot from plot_spec with interactive controls."""
    container = QWidget(parent)
    layout = QVBoxLayout(container)
    layout.setContentsMargins(0, 0, 0, 0)

    if pg is None:
        layout.addWidget(QLabel("PyQtGraph not available"))
        return container

    import numpy as np
    title = spec.get("title", "ROC Curve")
    curves = spec.get("curves") or []
    curve_color = spec.get("curve_color", "#4ec9b0")
    if not isinstance(curve_color, str) or not (curve_color or "").strip().startswith("#"):
        curve_color = "#4ec9b0"
    curve_color = (curve_color or "#4ec9b0").strip()
    
    # Initial state from spec, default True
    initial_show_auc = spec.get("show_auc", True)

    plot = pg.PlotWidget(background=PLOT_BG, parent=container)
    _apply_theme(plot, spec)
    plot.setTitle(title, color=TEXT_COLOR)
    plot.setLabel("bottom", "False Positive Rate")
    plot.setLabel("left", "True Positive Rate")
    plot.getAxis("bottom").setPen(AXIS_PEN)
    plot.getAxis("left").setPen(AXIS_PEN)
    plot.getAxis("bottom").setTextPen(TEXT_COLOR)
    plot.getAxis("left").setTextPen(TEXT_COLOR)
    plot.addLegend(offset=(10, 10), pen=AXIS_PEN, textColor=TEXT_COLOR)

    # Add controls
    controls_layout = QHBoxLayout()
    cb_show_auc = QCheckBox("Show AUC")
    cb_show_auc.setChecked(initial_show_auc)
    cb_show_auc.setStyleSheet(f"color: {TEXT_COLOR};")
    controls_layout.addWidget(cb_show_auc)
    controls_layout.addStretch()

    # Pre-process curve data
    processed_curves = []
    for i, c in enumerate(curves):
        fpr = c.get("fpr") or []
        tpr = c.get("tpr") or []
        if len(fpr) != len(tpr) or len(fpr) == 0:
            continue
        
        color = curve_color if i == 0 else CURVE_PALETTE[i % len(CURVE_PALETTE)]
        label = c.get("label", f"Model {i + 1}")
        auc_val = c.get("auc")
        
        processed_curves.append({
            "x": np.asarray(fpr, dtype=np.float64),
            "y": np.asarray(tpr, dtype=np.float64),
            "color": color,
            "label": label,
            "auc": auc_val
        })

    def update_plot():
        plot.clear()
        # Add diagonal guide line (legend updates automatically when we addItem with name=)
        plot.plot(x=[0, 1], y=[0, 1], pen=pg.mkPen(AXIS_PEN, width=1, style=pg.QtCore.Qt.PenStyle.DashLine))
        
        show_auc = cb_show_auc.isChecked()
        
        x_min, x_max = float("inf"), float("-inf")
        y_min, y_max = float("inf"), float("-inf")
        
        for c in processed_curves:
            label = c["label"]
            auc_val = c["auc"]
            
            if show_auc and auc_val is not None:
                display_name = f"{label} (AUC = {auc_val:.3f})"
            else:
                display_name = label
            
            pen = pg.mkPen(c["color"], width=2)
            plot.addItem(pg.PlotDataItem(
                x=c["x"],
                y=c["y"],
                pen=pen,
                name=display_name,
            ))
            
            if c["x"].size > 0:
                x_min = min(x_min, c["x"].min())
                x_max = max(x_max, c["x"].max())
                y_min = min(y_min, c["y"].min())
                y_max = max(y_max, c["y"].max())
        
        if x_min != float("inf"):
            pad = 0.02
            plot.setXRange(max(0, x_min - pad), min(1, x_max + pad), padding=0.02)
            plot.setYRange(max(0, y_min - pad), min(1, y_max + pad), padding=0.02)
            vb = plot.getViewBox()
            vb.setLimits(xMin=0, xMax=1, yMin=0, yMax=1)

    # Initial draw
    update_plot()
    
    # Connect signal
    cb_show_auc.stateChanged.connect(lambda state: update_plot())

    layout.addWidget(plot)
    layout.addLayout(controls_layout)
    return container


def build_pr_curve(spec: Dict[str, Any], parent: Optional[QWidget] = None) -> QWidget:
    """Build Precision-Recall curve plot from plot_spec with interactive controls."""
    container = QWidget(parent)
    layout = QVBoxLayout(container)
    layout.setContentsMargins(0, 0, 0, 0)

    if pg is None:
        layout.addWidget(QLabel("PyQtGraph not available"))
        return container

    import numpy as np
    title = spec.get("title", "Precision-Recall Curve")
    curves = spec.get("curves") or []
    curve_color = spec.get("curve_color", "#4ec9b0")
    if not isinstance(curve_color, str) or not (curve_color or "").strip().startswith("#"):
        curve_color = "#4ec9b0"
    curve_color = (curve_color or "#4ec9b0").strip()
    
    initial_show_auc_ap = spec.get("show_auc_ap", True)

    plot = pg.PlotWidget(background=PLOT_BG, parent=container)
    _apply_theme(plot, spec)
    plot.setTitle(title, color=TEXT_COLOR)
    plot.setLabel("bottom", "Recall")
    plot.setLabel("left", "Precision")
    plot.getAxis("bottom").setPen(AXIS_PEN)
    plot.getAxis("left").setPen(AXIS_PEN)
    plot.getAxis("bottom").setTextPen(TEXT_COLOR)
    plot.getAxis("left").setTextPen(TEXT_COLOR)
    plot.addLegend(offset=(10, 10), pen=AXIS_PEN, textColor=TEXT_COLOR)

    # Add controls
    controls_layout = QHBoxLayout()
    cb_show_ap = QCheckBox("Show AP")
    cb_show_ap.setChecked(initial_show_auc_ap)
    cb_show_ap.setStyleSheet(f"color: {TEXT_COLOR};")
    controls_layout.addWidget(cb_show_ap)
    controls_layout.addStretch()

    # Pre-process curve data
    processed_curves = []
    for i, c in enumerate(curves):
        precision = c.get("precision") or []
        recall = c.get("recall") or []
        if len(precision) != len(recall) or len(precision) == 0:
            continue
        
        color = curve_color if i == 0 else CURVE_PALETTE[i % len(CURVE_PALETTE)]
        label = c.get("label", f"Model {i + 1}")
        ap = c.get("ap")
        
        processed_curves.append({
            "x": np.asarray(recall, dtype=np.float64),
            "y": np.asarray(precision, dtype=np.float64),
            "color": color,
            "label": label,
            "ap": ap
        })

    def update_plot():
        plot.clear()
        show_ap = cb_show_ap.isChecked()
        
        x_min, x_max = float("inf"), float("-inf")
        y_min, y_max = float("inf"), float("-inf")
        
        for c in processed_curves:
            label = c["label"]
            ap = c["ap"]
            
            if show_ap and ap is not None:
                display_name = f"{label} (AP = {ap:.3f})"
            else:
                display_name = label
            
            pen = pg.mkPen(c["color"], width=2)
            plot.addItem(pg.PlotDataItem(
                x=c["x"],
                y=c["y"],
                pen=pen,
                name=display_name,
            ))
            
            if c["x"].size > 0:
                x_min = min(x_min, c["x"].min())
                x_max = max(x_max, c["x"].max())
                y_min = min(y_min, c["y"].min())
                y_max = max(y_max, c["y"].max())
        
        if x_min != float("inf"):
            pad = 0.02
            plot.setXRange(max(0, x_min - pad), min(1, x_max + pad), padding=0.02)
            plot.setYRange(max(0, y_min - pad), min(1, y_max + pad), padding=0.02)
            vb = plot.getViewBox()
            vb.setLimits(xMin=0, xMax=1, yMin=0, yMax=1)

    # Initial draw
    update_plot()
    
    cb_show_ap.stateChanged.connect(lambda state: update_plot())

    layout.addWidget(plot)
    layout.addLayout(controls_layout)
    return container


def _make_teal_lut(hex_color: str, n: int = 256):
    """Build a white -> hex_color lookup table for confusion matrix heatmap."""
    import numpy as np
    try:
        h = hex_color.strip()
        if h.startswith("#"):
            h = h[1:]
        r = int(h[0:2], 16) / 255.0
        g = int(h[2:4], 16) / 255.0
        b = int(h[4:6], 16) / 255.0
    except Exception:
        r, g, b = 0.31, 0.79, 0.69  # #4ec9b0
    lut = np.zeros((n, 4), dtype=np.uint8)
    for i in range(n):
        t = i / (n - 1) if n > 1 else 1.0
        lut[i] = [
            int(255 * (1 - t) + r * 255 * t),
            int(255 * (1 - t) + g * 255 * t),
            int(255 * (1 - t) + b * 255 * t),
            255,
        ]
    return lut


def build_confusion_matrix(spec: Dict[str, Any], parent: Optional[QWidget] = None) -> QWidget:
    """Build confusion matrix heatmap from plot_spec with optional per-class breakdown."""
    container = QWidget(parent)
    layout = QVBoxLayout(container)
    layout.setContentsMargins(0, 0, 0, 0)

    if pg is None:
        layout.addWidget(QLabel("PyQtGraph not available"))
        return container

    import numpy as np
    matrix = spec.get("matrix")
    labels = spec.get("labels") or []
    if not matrix:
        layout.addWidget(QLabel("No confusion matrix data"))
        return container

    try:
        arr = np.asarray(matrix, dtype=np.float64)
    except Exception:
        layout.addWidget(QLabel("Invalid matrix data"))
        return container

    nrows, ncols = arr.shape
    if nrows == 0 or ncols == 0:
        layout.addWidget(QLabel("Empty matrix"))
        return container

    title = spec.get("title", "Confusion Matrix")
    normalized = spec.get("normalized", False)
    per_class_breakdown = spec.get("per_class_breakdown") or []
    color_scheme = (spec.get("color_scheme") or "#4ec9b0").strip()
    if not color_scheme.startswith("#"):
        color_scheme = "#4ec9b0"

    # Normalize for display: 0..1 for color scale
    v_min, v_max = float(np.nanmin(arr)), float(np.nanmax(arr))
    if v_max > v_min:
        arr_norm = (arr - v_min) / (v_max - v_min)
    else:
        arr_norm = np.zeros_like(arr) if v_max == 0 else np.ones_like(arr)
    arr_norm = np.clip(arr_norm, 0.0, 1.0)
    arr_norm = arr_norm[::-1, :]  # row 0 at top

    plot = pg.PlotWidget(background=PLOT_BG, parent=container)
    _apply_theme(plot, spec)
    plot.setTitle(title, color=TEXT_COLOR)
    plot.getAxis("bottom").setPen(AXIS_PEN)
    plot.getAxis("left").setPen(AXIS_PEN)
    plot.getAxis("bottom").setTextPen(TEXT_COLOR)
    plot.getAxis("left").setTextPen(TEXT_COLOR)
    img = pg.ImageItem(image=arr_norm)
    img.setRect(QRectF(0, 0, ncols, nrows))
    img.setLevels([0.0, 1.0])
    img.setLookupTable(_make_teal_lut(color_scheme))
    plot.addItem(img)
    plot.setAspectLocked(True)
    plot.setXRange(0, ncols)
    plot.setYRange(0, nrows)
    if labels:
        n = len(labels)
        ax_bottom = plot.getAxis("bottom")
        ax_left = plot.getAxis("left")
        ax_bottom.setTicks([[(i + 0.5, labels[i] if i < n else str(i)) for i in range(ncols)]])
        ax_left.setTicks([[(nrows - 0.5 - i, labels[i] if i < n else str(i)) for i in range(nrows)]])
    # Show values in cells — capped at 25×25 to avoid creating thousands of
    # QGraphicsItems for large class-count matrices (unreadable at that scale
    # anyway; values would be sub-pixel).
    _TEXT_CELL_LIMIT = 25
    if nrows <= _TEXT_CELL_LIMIT and ncols <= _TEXT_CELL_LIMIT:
        for i in range(nrows):
            for j in range(ncols):
                val = arr[nrows - 1 - i, j]
                if normalized:
                    text = f"{val:.2f}"
                else:
                    text = str(int(val))
                text_item = pg.TextItem(text=text, color=TEXT_COLOR, anchor=(0.5, 0.5))
                text_item.setPos(j + 0.5, i + 0.5)
                plot.addItem(text_item)

    layout.addWidget(plot)

    if per_class_breakdown:
        breakdown_layout = QHBoxLayout()
        lbl_header = QLabel("Per-class:")
        lbl_header.setStyleSheet(f"color: {TEXT_COLOR};")
        breakdown_layout.addWidget(lbl_header)
        for row in per_class_breakdown:
            label = row.get("label", "")
            p = row.get("precision")
            r = row.get("recall")
            f1 = row.get("f1")
            parts = [f"P={p:.2f}" if p is not None else "", f"R={r:.2f}" if r is not None else "", f"F1={f1:.2f}" if f1 is not None else ""]
            s = " ".join(p for p in parts if p)
            lbl = QLabel(f"{label}: {s}")
            lbl.setStyleSheet(f"color: {TEXT_COLOR}; font-size: 11px;")
            breakdown_layout.addWidget(lbl)
        breakdown_layout.addStretch()
        layout.addLayout(breakdown_layout)

    return container


def build_residual_plot(spec: Dict[str, Any], parent: Optional[QWidget] = None) -> QWidget:
    """Build residual (y_true - y_pred) vs y_pred scatter plot."""
    container = QWidget(parent)
    layout = QVBoxLayout(container)
    layout.setContentsMargins(0, 0, 0, 0)

    if pg is None:
        layout.addWidget(QLabel("PyQtGraph not available"))
        return container

    import numpy as np
    y_pred = spec.get("y_pred") or []
    residuals = spec.get("residuals") or []
    if len(y_pred) != len(residuals) or len(y_pred) == 0:
        layout.addWidget(QLabel("No residual data"))
        return container

    title = spec.get("title", "Residual Plot")
    zero_line = spec.get("zero_line", True)
    point_color = (spec.get("point_color") or "#4ec9b0").strip()
    if not point_color.startswith("#"):
        point_color = "#4ec9b0"

    x_arr = np.asarray(y_pred, dtype=np.float64)
    y_arr = np.asarray(residuals, dtype=np.float64)

    plot = pg.PlotWidget(background=PLOT_BG, parent=container)
    _apply_theme(plot, spec)
    plot.setTitle(title, color=TEXT_COLOR)
    plot.setLabel("bottom", "Predicted")
    plot.setLabel("left", "Residual")
    plot.getAxis("bottom").setPen(AXIS_PEN)
    plot.getAxis("left").setPen(AXIS_PEN)
    plot.getAxis("bottom").setTextPen(TEXT_COLOR)
    plot.getAxis("left").setTextPen(TEXT_COLOR)

    if zero_line:
        x_min, x_max = float(x_arr.min()), float(x_arr.max())
        plot.plot(x=[x_min, x_max], y=[0, 0], pen=pg.mkPen(AXIS_PEN, width=1, style=pg.QtCore.Qt.PenStyle.DashLine))
    scatter = pg.PlotDataItem(
        x=x_arr,
        y=y_arr,
        pen=None,
        symbol="o",
        symbolSize=6,
        symbolBrush=pg.mkBrush(point_color),
    )
    plot.addItem(scatter)
    if x_arr.size > 0 and y_arr.size > 0:
        pad_x = (float(np.nanmax(x_arr)) - float(np.nanmin(x_arr))) * 0.05 or 0.5
        pad_y = (float(np.nanmax(y_arr)) - float(np.nanmin(y_arr))) * 0.05 or 0.5
        plot.setXRange(float(np.nanmin(x_arr)) - pad_x, float(np.nanmax(x_arr)) + pad_x, padding=0.02)
        plot.setYRange(float(np.nanmin(y_arr)) - pad_y, float(np.nanmax(y_arr)) + pad_y, padding=0.02)

    layout.addWidget(plot)
    return container


def build_prediction_vs_actual(spec: Dict[str, Any], parent: Optional[QWidget] = None) -> QWidget:
    """Build scatter plot of actual (x) vs predicted (y) with optional y=x diagonal."""
    container = QWidget(parent)
    layout = QVBoxLayout(container)
    layout.setContentsMargins(0, 0, 0, 0)

    if pg is None:
        layout.addWidget(QLabel("PyQtGraph not available"))
        return container

    import numpy as np
    y_true = spec.get("y_true") or []
    y_pred = spec.get("y_pred") or []
    if len(y_true) != len(y_pred) or len(y_true) == 0:
        layout.addWidget(QLabel("No prediction vs actual data"))
        return container

    title = spec.get("title", "Prediction vs Actual")
    show_diagonal = spec.get("show_diagonal", True)
    point_color = (spec.get("point_color") or "#4ec9b0").strip()
    if not point_color.startswith("#"):
        point_color = "#4ec9b0"

    x_arr = np.asarray(y_true, dtype=np.float64)
    y_arr = np.asarray(y_pred, dtype=np.float64)
    lo = min(float(np.nanmin(x_arr)), float(np.nanmin(y_arr)))
    hi = max(float(np.nanmax(x_arr)), float(np.nanmax(y_arr)))

    plot = pg.PlotWidget(background=PLOT_BG, parent=container)
    _apply_theme(plot, spec)
    plot.setTitle(title, color=TEXT_COLOR)
    plot.setLabel("bottom", "Actual")
    plot.setLabel("left", "Predicted")
    plot.getAxis("bottom").setPen(AXIS_PEN)
    plot.getAxis("left").setPen(AXIS_PEN)
    plot.getAxis("bottom").setTextPen(TEXT_COLOR)
    plot.getAxis("left").setTextPen(TEXT_COLOR)

    if show_diagonal:
        plot.plot(x=[lo, hi], y=[lo, hi], pen=pg.mkPen(AXIS_PEN, width=1, style=pg.QtCore.Qt.PenStyle.DashLine))
    scatter = pg.PlotDataItem(
        x=x_arr,
        y=y_arr,
        pen=None,
        symbol="o",
        symbolSize=6,
        symbolBrush=pg.mkBrush(point_color),
    )
    plot.addItem(scatter)
    pad = (hi - lo) * 0.05 if hi > lo else 0.5
    plot.setXRange(lo - pad, hi + pad, padding=0.02)
    plot.setYRange(lo - pad, hi + pad, padding=0.02)
    vb = plot.getViewBox()
    vb.setAspectLocked(True)

    layout.addWidget(plot)
    return container


def build_placeholder_message(spec: Dict[str, Any], parent: Optional[QWidget] = None) -> QWidget:
    """Show a short message (e.g. 'Regression only') when a viz node gets wrong problem type."""
    container = QWidget(parent)
    layout = QVBoxLayout(container)
    msg = spec.get("message", "No data")
    title = spec.get("title", "")
    label = QLabel(msg)
    label.setStyleSheet(f"color: #808080; padding: 16px; font-size: 13px;")
    label.setWordWrap(True)
    layout.addWidget(label)
    if title:
        label.setToolTip(title)
    return container


# ── Canvas builder ────────────────────────────────────────────────────────────

# Default palette cycled when a layer has no explicit color
_CANVAS_PALETTE = [
    "#4ec9b0", "#007acc", "#e74c3c", "#c586c0",
    "#ce9178", "#569cd6", "#dcdcaa", "#9b59b6",
    "#2ecc71", "#e67e22",
]

# English symbol name → pyqtgraph symbol char
_SYMBOL_MAP: Dict[str, str] = {
    "circle":   "o",
    "square":   "s",
    "triangle": "t",
    "diamond":  "d",
    "cross":    "+",
}


# ── Pre-render data decimation ────────────────────────────────────────────────
#
# PyQtGraph's built-in setDownsampling/setClipToView on PlotDataItem crash
# inside GraphicsLayoutWidget (GLW resolves view → GLW instead of ViewBox,
# causing AttributeError on autoRangeEnabled).
#
# Instead we decimate data *before* creating any PyQtGraph item.  This is the
# same peak-preserving algorithm that setDownsampling(method='peak') uses
# internally, but applied at the numpy level — zero interaction with PyQtGraph
# view hierarchy, works identically for PlotWidget and GLW subplots.
#
# The algorithm divides data into bins and keeps the min and max y-value per
# bin, preserving all peaks and valleys.  Visual fidelity is indistinguishable
# from the full series at typical screen resolutions.

_DECIMATE_THRESHOLD = 4000  # Don't decimate below this many points


def _decimate_peak(x, y, max_points: int = _DECIMATE_THRESHOLD):
    """Peak-preserving decimation: keeps min and max per bin.

    Returns (x_dec, y_dec) with at most ~max_points entries.
    If len(x) <= max_points, returns the originals unchanged.
    """
    import numpy as np
    n = len(x)
    if n <= max_points:
        return x, y

    # Each bin produces 2 points (min, max), so we need max_points/2 bins
    n_bins = max(1, max_points // 2)
    bin_size = n / n_bins

    indices = []
    for b in range(n_bins):
        start = int(b * bin_size)
        end   = min(int((b + 1) * bin_size), n)
        if start >= end:
            continue
        chunk = y[start:end]
        idx_min = start + int(np.argmin(chunk))
        idx_max = start + int(np.argmax(chunk))
        # Always add in order so x stays monotonic
        if idx_min <= idx_max:
            indices.append(idx_min)
            if idx_min != idx_max:
                indices.append(idx_max)
        else:
            indices.append(idx_max)
            indices.append(idx_min)

    # Deduplicate and sort
    indices = sorted(set(indices))
    idx_arr = np.array(indices, dtype=np.intp)
    return x[idx_arr], y[idx_arr]


# Scatter data doesn't have the same min/max structure as lines,
# so we use uniform random sampling instead.

def _decimate_scatter(x, y, max_points: int = _DECIMATE_THRESHOLD):
    """Uniform random subsample for scatter data."""
    import numpy as np
    n = len(x)
    if n <= max_points:
        return x, y
    rng = np.random.default_rng(42)  # deterministic for consistency
    idx = np.sort(rng.choice(n, size=max_points, replace=False))
    return x[idx], y[idx]


def _canvas_zoom_limits(plot_item: Any, subplot_dict: Dict[str, Any]) -> None:
    """Apply ViewBox zoom constraints after all layers have been rendered.

    Zoom-out wall  — view is hard-locked to the data bounds.  A 2 % edge
                     buffer is added purely so points sitting on the axis
                     border are not clipped; users cannot zoom or pan beyond
                     the data extent.  Both xMin/xMax walls *and* maxXRange
                     are set so the constraint holds regardless of how the
                     user interacts (scroll, drag, or reset).

    Zoom-in floor  — minimum visible range is 2 % of the total data span.
                     Enough to inspect fine detail; prevents zooming into
                     floating-point noise.
    """
    import numpy as np

    layers  = subplot_dict.get("layers") or []
    x_range = subplot_dict.get("x_range")
    y_range = subplot_dict.get("y_range")

    # Accumulate bounds as running scalars — never build a Python list from
    # the layer arrays.  For large datasets (1M+ points) the old approach of
    # list.extend() + per-element float() was ~100× slower than a single
    # numpy isfinite/min/max vectorized scan.
    xmin = ymin = float("inf")
    xmax = ymax = float("-inf")

    def _expand(arr_like, lo: float, hi: float):
        """Vectorized min/max scan — returns updated (lo, hi)."""
        if arr_like is None:
            return lo, hi
        try:
            arr = np.asarray(arr_like, dtype=np.float64)
            if arr.size == 0:
                return lo, hi
            finite = arr[np.isfinite(arr)]
            if finite.size == 0:
                return lo, hi
            return min(lo, float(finite.min())), max(hi, float(finite.max()))
        except Exception:
            return lo, hi

    for layer in layers:
        t = layer.get("type", "")
        try:
            if t in ("line", "scatter", "bar"):
                xmin, xmax = _expand(layer.get("x"), xmin, xmax)
                ymin, ymax = _expand(layer.get("y"), ymin, ymax)
            elif t == "area":
                xmin, xmax = _expand(layer.get("x"),       xmin, xmax)
                ymin, ymax = _expand(layer.get("y_upper"), ymin, ymax)
                ymin, ymax = _expand(layer.get("y_lower"), ymin, ymax)
            elif t == "error_bar":
                xmin, xmax = _expand(layer.get("x"), xmin, xmax)
                y_arr    = np.asarray(layer.get("y")     or [], dtype=np.float64)
                yerr_arr = np.asarray(layer.get("y_err") or [], dtype=np.float64)
                if y_arr.size and yerr_arr.size == y_arr.size:
                    ymin, ymax = _expand(y_arr - yerr_arr, ymin, ymax)
                    ymin, ymax = _expand(y_arr + yerr_arr, ymin, ymax)
                else:
                    ymin, ymax = _expand(y_arr, ymin, ymax)
            elif t == "histogram":
                edges = layer.get("bin_edges")
                counts = layer.get("counts")
                if edges:
                    xmin, xmax = _expand(edges, xmin, xmax)
                if counts:
                    ymin = min(ymin, 0.0)
                    ymax = _expand(counts, ymin, ymax)[1]
            elif t == "box":
                # x position is a single slot; y spans whiskers
                xmin, xmax = min(xmin, -0.5), max(xmax, 0.5)
                wl = layer.get("whisker_low")
                wh = layer.get("whisker_high")
                if wl is not None: ymin = min(ymin, float(wl))
                if wh is not None: ymax = max(ymax, float(wh))
            elif t == "text":
                try:
                    tx, ty = float(layer.get("x", 0)), float(layer.get("y", 0))
                    xmin, xmax = min(xmin, tx), max(xmax, tx)
                    ymin, ymax = min(ymin, ty), max(ymax, ty)
                except (TypeError, ValueError):
                    pass
            # hline / vline / heatmap / pie are intentionally excluded
        except Exception:
            continue

    if not (xmin < xmax and ymin < ymax):
        return  # not enough finite data to derive meaningful limits

    x_span = (xmax - xmin) if xmax != xmin else (abs(xmax) * 0.1 or 1.0)
    y_span = (ymax - ymin) if ymax != ymin else (abs(ymax) * 0.1 or 1.0)

    # ── Zoom-out walls: locked to data, 2 % edge buffer only ─────────────
    # EDGE_BUF prevents axis border from clipping points at the extremes.
    # maxXRange / maxYRange enforce the same limit from the range side so
    # scroll-to-zoom-out is also blocked (not just panning).
    EDGE_BUF = 0.02
    if x_range and len(x_range) == 2:
        ref_xmin, ref_xmax = float(x_range[0]), float(x_range[1])
        ref_xspan = (ref_xmax - ref_xmin) if ref_xmax != ref_xmin else x_span
    else:
        ref_xmin, ref_xmax, ref_xspan = xmin, xmax, x_span

    if y_range and len(y_range) == 2:
        ref_ymin, ref_ymax = float(y_range[0]), float(y_range[1])
        ref_yspan = (ref_ymax - ref_ymin) if ref_ymax != ref_ymin else y_span
    else:
        ref_ymin, ref_ymax, ref_yspan = ymin, ymax, y_span

    outer_xmin = ref_xmin - ref_xspan * EDGE_BUF
    outer_xmax = ref_xmax + ref_xspan * EDGE_BUF
    outer_ymin = ref_ymin - ref_yspan * EDGE_BUF
    outer_ymax = ref_ymax + ref_yspan * EDGE_BUF

    max_x_range = ref_xspan * (1.0 + 2 * EDGE_BUF)
    max_y_range = ref_yspan * (1.0 + 2 * EDGE_BUF)

    # ── Zoom-in floor: 2 % of the total data span ────────────────────────
    MIN_RANGE_FRAC = 0.02
    min_x_range = x_span * MIN_RANGE_FRAC
    min_y_range = y_span * MIN_RANGE_FRAC

    try:
        vb = plot_item.getViewBox()
        vb.setLimits(
            xMin=outer_xmin,   xMax=outer_xmax,
            yMin=outer_ymin,   yMax=outer_ymax,
            maxXRange=max_x_range, maxYRange=max_y_range,
            minXRange=min_x_range, minYRange=min_y_range,
        )
    except Exception:
        pass  # non-critical — just skip if ViewBox is unavailable


def _canvas_pen_style(style_name: str):
    """Convert 'solid'/'dash'/'dot' to a Qt.PenStyle enum value."""
    try:
        from pyqtgraph.Qt import QtCore
        return {
            "solid": QtCore.Qt.PenStyle.SolidLine,
            "dash":  QtCore.Qt.PenStyle.DashLine,
            "dot":   QtCore.Qt.PenStyle.DotLine,
        }.get(style_name, QtCore.Qt.PenStyle.SolidLine)
    except Exception:
        return None


def _render_layers_onto_plot(plot_item: Any, subplot_dict: Dict[str, Any]) -> None:
    """Render all layers from a subplot dict onto a PlotWidget or PlotItem.

    Both ``pg.PlotWidget`` and ``pg.PlotItem`` (returned by
    ``GraphicsLayoutWidget.addPlot``) expose the same ``addItem``,
    ``setLabel``, ``showGrid``, ``getAxis``, and ``addLegend`` API, so this
    function works with either.

    Malformed individual layers are skipped silently.
    """
    import numpy as np
    from PySide6.QtGui import QColor

    x_label     = subplot_dict.get("x_label", "")
    y_label     = subplot_dict.get("y_label", "")
    show_grid   = bool(subplot_dict.get("grid", True))
    show_legend = bool(subplot_dict.get("legend", True))
    x_range     = subplot_dict.get("x_range")
    y_range     = subplot_dict.get("y_range")
    layers      = subplot_dict.get("layers") or []

    # Axis styling
    for axis_name in ("bottom", "left"):
        ax = plot_item.getAxis(axis_name)
        ax.setPen(AXIS_PEN)
        ax.setTextPen(TEXT_COLOR)

    if x_label:
        plot_item.setLabel("bottom", x_label, color=TEXT_COLOR)
    if y_label:
        plot_item.setLabel("left", y_label, color=TEXT_COLOR)
    if show_grid:
        plot_item.showGrid(x=True, y=True, alpha=0.25)

    legend_item = plot_item.addLegend(
        offset=(10, 10),
        pen=pg.mkPen(AXIS_PEN),
        labelTextColor=TEXT_COLOR,
    ) if show_legend else None

    # Palette cycling per panel (independent per subplot)
    _palette_idx = [0]

    def _resolve(explicit: str) -> str:
        if explicit:
            return explicit
        c = _CANVAS_PALETTE[_palette_idx[0] % len(_CANVAS_PALETTE)]
        _palette_idx[0] += 1
        return c

    for layer in layers:
        layer_type = layer.get("type", "")
        label      = layer.get("label", "") or ""
        color      = _resolve(layer.get("color", "") or "")

        try:
            if layer_type == "line":
                x = np.asarray(layer["x"], dtype=np.float64)
                y = np.asarray(layer["y"], dtype=np.float64)
                if x.size == 0 or x.size != y.size:
                    continue
                # Pre-render decimation: reduce large series to ~4k points
                # using peak-preserving binning (keeps all peaks/valleys).
                x, y = _decimate_peak(x, y)
                pen   = pg.mkPen(color,
                                 width=layer.get("width", 2),
                                 style=_canvas_pen_style(layer.get("style", "solid")))
                curve = pg.PlotCurveItem(x=x, y=y, pen=pen)
                # Skip per-point isfinite() check — data is already float64
                if hasattr(curve, 'setSkipFiniteCheck'):
                    curve.setSkipFiniteCheck(True)
                plot_item.addItem(curve)
                if legend_item and label:
                    legend_item.addItem(curve, label)

            elif layer_type == "scatter":
                x = np.asarray(layer["x"], dtype=np.float64)
                y = np.asarray(layer["y"], dtype=np.float64)
                if x.size == 0 or x.size != y.size:
                    continue
                # Subsample large scatter clouds to keep rendering snappy
                x, y = _decimate_scatter(x, y)
                pg_sym = _SYMBOL_MAP.get(layer.get("symbol", "circle"), "o")
                item   = pg.ScatterPlotItem(
                    x=x, y=y,
                    size=layer.get("size", 8),
                    symbol=pg_sym,
                    brush=pg.mkBrush(color),
                    pen=pg.mkPen(None),
                )
                plot_item.addItem(item)
                if legend_item and label:
                    legend_item.addItem(item, label)

            elif layer_type == "bar":
                x_pos  = np.asarray(layer["x"], dtype=np.float64)
                y_vals = np.asarray(layer["y"], dtype=np.float64)
                if x_pos.size == 0 or x_pos.size != y_vals.size:
                    continue
                bar_width  = float(layer.get("bar_width", 0.7))
                horizontal = bool(layer.get("horizontal", False))
                cat_labels = layer.get("labels", [])

                if not horizontal:
                    bar_item = pg.BarGraphItem(
                        x=x_pos, height=y_vals, width=bar_width,
                        brush=pg.mkBrush(color),
                        pen=pg.mkPen(AXIS_PEN, width=1),
                    )
                    plot_item.addItem(bar_item)
                    if cat_labels:
                        ticks = [(int(i), str(cat_labels[i]))
                                 for i in range(len(cat_labels))]
                        plot_item.getAxis("bottom").setTicks([ticks])
                else:
                    bar_item = pg.BarGraphItem(
                        x0=np.zeros_like(x_pos), x1=y_vals,
                        y=x_pos, height=bar_width,
                        brush=pg.mkBrush(color),
                        pen=pg.mkPen(AXIS_PEN, width=1),
                    )
                    plot_item.addItem(bar_item)
                    if cat_labels:
                        ticks = [(int(i), str(cat_labels[i]))
                                 for i in range(len(cat_labels))]
                        plot_item.getAxis("left").setTicks([ticks])

                if legend_item and label:
                    legend_item.addItem(bar_item, label)

            elif layer_type == "area":
                x       = np.asarray(layer["x"],       dtype=np.float64)
                y_upper = np.asarray(layer["y_upper"], dtype=np.float64)
                y_lower = np.asarray(layer["y_lower"], dtype=np.float64)
                if x.size == 0:
                    continue
                # Decimate area boundaries together with shared x
                x, y_upper = _decimate_peak(x, y_upper)
                # Re-sample y_lower to match the same x indices
                x_full  = np.asarray(layer["x"],       dtype=np.float64)
                y_low_f = np.asarray(layer["y_lower"], dtype=np.float64)
                if len(x) < len(x_full):
                    # Use numpy interp to get y_lower at the decimated x positions
                    y_lower = np.interp(x, x_full, y_low_f)
                alpha_int = int(float(layer.get("alpha", 0.3)) * 255)
                qc = QColor(color)
                qc.setAlpha(alpha_int)
                curve_top = pg.PlotCurveItem(x=x, y=y_upper, pen=pg.mkPen(None))
                curve_bot = pg.PlotCurveItem(x=x, y=y_lower, pen=pg.mkPen(None))
                if hasattr(curve_top, 'setSkipFiniteCheck'):
                    curve_top.setSkipFiniteCheck(True)
                    curve_bot.setSkipFiniteCheck(True)
                fill      = pg.FillBetweenItem(curve_top, curve_bot,
                                               brush=pg.mkBrush(qc))
                plot_item.addItem(curve_top)
                plot_item.addItem(curve_bot)
                plot_item.addItem(fill)
                border = pg.PlotCurveItem(x=x, y=y_upper,
                                          pen=pg.mkPen(color, width=1.5))
                if hasattr(border, 'setSkipFiniteCheck'):
                    border.setSkipFiniteCheck(True)
                plot_item.addItem(border)
                if legend_item and label:
                    legend_item.addItem(border, label)

            elif layer_type == "hline":
                pen   = pg.mkPen(color,
                                 width=layer.get("width", 1),
                                 style=_canvas_pen_style(layer.get("style", "dash")))
                iline = pg.InfiniteLine(
                    pos=float(layer["y"]), angle=0, pen=pen,
                    label=label if label else None,
                    labelOpts={"color": TEXT_COLOR, "movable": False} if label else {},
                )
                plot_item.addItem(iline)

            elif layer_type == "vline":
                pen   = pg.mkPen(color,
                                 width=layer.get("width", 1),
                                 style=_canvas_pen_style(layer.get("style", "dash")))
                iline = pg.InfiniteLine(
                    pos=float(layer["x"]), angle=90, pen=pen,
                    label=label if label else None,
                    labelOpts={"color": TEXT_COLOR, "movable": False} if label else {},
                )
                plot_item.addItem(iline)

            elif layer_type == "text":
                txt_color  = layer.get("color") or TEXT_COLOR
                anchor_raw = layer.get("anchor", [0, 1])
                size_pt    = int(layer.get("size", 11))
                html = (f'<span style="font-size:{size_pt}pt; color:{txt_color};">'
                        f'{layer["text"]}</span>')
                ti = pg.TextItem(html=html,
                                 anchor=(float(anchor_raw[0]), float(anchor_raw[1])))
                ti.setPos(float(layer["x"]), float(layer["y"]))
                plot_item.addItem(ti)

            elif layer_type == "error_bar":
                x    = np.asarray(layer["x"],     dtype=np.float64)
                y    = np.asarray(layer["y"],     dtype=np.float64)
                yerr = np.asarray(layer["y_err"], dtype=np.float64)
                if x.size == 0:
                    continue
                beam = (float(np.min(np.diff(np.sort(x))) * 0.15)
                        if x.size > 1
                        else float(layer.get("cap_size", 5)) * 0.01)
                eb   = pg.ErrorBarItem(x=x, y=y, top=yerr, bottom=yerr,
                                       beam=beam,
                                       pen=pg.mkPen(color, width=1.5))
                dots = pg.ScatterPlotItem(x=x, y=y, size=6,
                                          brush=pg.mkBrush(color),
                                          pen=pg.mkPen(None))
                plot_item.addItem(eb)
                plot_item.addItem(dots)
                if legend_item and label:
                    legend_item.addItem(dots, label)

            elif layer_type == "histogram":
                bin_edges = np.asarray(layer.get("bin_edges") or [], dtype=np.float64)
                counts    = np.asarray(layer.get("counts")    or [], dtype=np.float64)
                if bin_edges.size < 2 or counts.size == 0:
                    continue
                # Build bar positions from bin edges
                x_pos  = (bin_edges[:-1] + bin_edges[1:]) / 2.0
                widths  = bin_edges[1:] - bin_edges[:-1]
                bar_item = pg.BarGraphItem(
                    x=x_pos, height=counts, width=widths,
                    brush=pg.mkBrush(color),
                    pen=pg.mkPen(AXIS_PEN, width=1),
                )
                plot_item.addItem(bar_item)
                if legend_item and label:
                    legend_item.addItem(bar_item, label)

            elif layer_type == "box":
                q1  = float(layer.get("q1",  0))
                q2  = float(layer.get("q2",  0))
                q3  = float(layer.get("q3",  0))
                wl  = float(layer.get("whisker_low",  q1))
                wh  = float(layer.get("whisker_high", q3))
                lbl = layer.get("label", "") or ""

                # Box body
                box_item = pg.BarGraphItem(
                    x=[0], height=[q3 - q1], width=0.6,
                    brush=pg.mkBrush(color),
                    pen=pg.mkPen(AXIS_PEN, width=1),
                )
                # BarGraphItem starts bars at y=0 by default; shift so
                # the bar bottom sits at q1 instead of 0.
                box_item.setOpts(y0=[q1], y1=[q3])
                plot_item.addItem(box_item)

                # Median line
                med = pg.PlotDataItem(
                    x=[-0.3, 0.3], y=[q2, q2],
                    pen=pg.mkPen("#ffffff", width=2),
                )
                plot_item.addItem(med)

                # Whisker lines
                for wy in (wl, wh):
                    wline = pg.PlotDataItem(
                        x=[0, 0], y=[q1 if wy == wl else q3, wy],
                        pen=pg.mkPen(color, width=1.5),
                    )
                    cap = pg.PlotDataItem(
                        x=[-0.15, 0.15], y=[wy, wy],
                        pen=pg.mkPen(color, width=1.5),
                    )
                    plot_item.addItem(wline)
                    plot_item.addItem(cap)

                # x-axis tick label
                if lbl:
                    plot_item.getAxis("bottom").setTicks([[(0, lbl)]])
                if legend_item and lbl:
                    legend_item.addItem(box_item, lbl)

            elif layer_type == "heatmap":
                import numpy as _np
                from PySide6.QtGui import QColor as _QColor
                mat    = layer.get("matrix") or []
                labels = layer.get("labels") or []
                c_low  = layer.get("color_low",  "#4da6ff")
                c_high = layer.get("color_high", "#e74c3c")
                if not mat:
                    continue
                arr = _np.asarray(mat, dtype=np.float64)
                if arr.ndim != 2 or arr.size == 0:
                    continue
                nrows, ncols = arr.shape
                # Build a white→high LUT from c_low to c_high
                def _lerp_lut(lo_hex: str, hi_hex: str, n: int = 256):
                    def _parse(h):
                        h = h.strip().lstrip("#")
                        return int(h[0:2],16)/255, int(h[2:4],16)/255, int(h[4:6],16)/255
                    try:
                        lr,lg,lb = _parse(lo_hex)
                        hr,hg,hb = _parse(hi_hex)
                    except Exception:
                        lr,lg,lb = 0.3,0.65,1.0
                        hr,hg,hb = 0.91,0.30,0.24
                    lut = _np.zeros((n,4), dtype=_np.uint8)
                    for i in range(n):
                        t = i/(n-1) if n>1 else 1.0
                        lut[i] = [int((lr+(hr-lr)*t)*255), int((lg+(hg-lg)*t)*255),
                                  int((lb+(hb-lb)*t)*255), 255]
                    return lut
                v_min, v_max = float(_np.nanmin(arr)), float(_np.nanmax(arr))
                arr_norm = (arr - v_min)/(v_max - v_min) if v_max > v_min else _np.full_like(arr, 0.5)
                arr_norm = _np.clip(arr_norm, 0.0, 1.0)[::-1, :]  # row 0 at top
                img = pg.ImageItem(image=arr_norm)
                img.setRect(QRectF(0, 0, ncols, nrows))
                img.setLevels([0.0, 1.0])
                img.setLookupTable(_lerp_lut(c_low, c_high))
                plot_item.addItem(img)
                plot_item.setAspectLocked(True)
                plot_item.setXRange(0, ncols, padding=0)
                plot_item.setYRange(0, nrows, padding=0)
                if labels:
                    n = len(labels)
                    plot_item.getAxis("bottom").setTicks(
                        [[(i+0.5, labels[i] if i<n else str(i)) for i in range(ncols)]])
                    plot_item.getAxis("left").setTicks(
                        [[(nrows-0.5-i, labels[i] if i<n else str(i)) for i in range(nrows)]])
                # Cell value annotations (skipped for very large matrices)
                if nrows <= 25 and ncols <= 25:
                    for i in range(nrows):
                        for j in range(ncols):
                            val = arr[nrows-1-i, j]
                            ti = pg.TextItem(
                                text=f"{val:.2f}",
                                color=TEXT_COLOR,
                                anchor=(0.5, 0.5),
                            )
                            ti.setPos(j+0.5, i+0.5)
                            plot_item.addItem(ti)

            elif layer_type == "pie":
                # PyQtGraph has no native pie chart; render as stacked arc bars
                # approximated with a horizontal stacked-bar at y=0.
                # For a proper pie we draw arc segments using QGraphicsEllipseItem
                # on the ViewBox scene.
                import math as _math
                from PySide6.QtWidgets import QGraphicsEllipseItem, QGraphicsTextItem
                from PySide6.QtGui import QBrush, QPen, QColor as _QColor, QFont
                from PySide6.QtCore import QRectF as _QRectF

                raw_labels = layer.get("labels") or []
                raw_values = layer.get("values") or []
                if not raw_values or not raw_labels:
                    continue
                total = sum(v for v in raw_values if v > 0)
                if total <= 0:
                    continue

                # Palette: cycle through _CANVAS_PALETTE for each slice
                slice_colors = []
                for k in range(len(raw_labels)):
                    c = _CANVAS_PALETTE[(_palette_idx[0] + k) % len(_CANVAS_PALETTE)]
                    slice_colors.append(c)

                # Draw in the ViewBox scene so arcs scale with zoom
                scene = plot_item.getViewBox().scene()
                vb    = plot_item.getViewBox()
                # Coordinate space: unit circle (centre 0,0 radius 1)
                # We'll set the viewRange to [-1.4, 1.4] x [-1.4, 1.4]
                R  = 1.0   # radius in data coords
                px = 200   # pixel diameter used for scene-space ellipse items

                # Map data coords → scene pixels via vb.mapFromView
                # This is fragile before the widget is shown, so we defer
                # rendering to a QTimer and store the draw function on the
                # layer instead.
                #
                # Simple workaround: use a fixed scene-coord bounding box,
                # then set the ViewBox range so [−1.4,1.4] maps to the widget.
                # All items are added to the *PlotItem* (which is a ViewBox
                # proxy), so they live in data-space coords.

                start_angle = 0.0
                for k, (lbl, val) in enumerate(zip(raw_labels, raw_values)):
                    if val <= 0:
                        continue
                    span = (val / total) * 360.0
                    qcolor = _QColor(slice_colors[k % len(slice_colors)])

                    # pg.QtWidgets is available; use pg.QtCore for RectF
                    from pyqtgraph.Qt import QtCore, QtGui, QtWidgets

                    # Draw filled arc using QPainterPath on an arbitrary item
                    import pyqtgraph as _pg2
                    path_item = _pg2.QtWidgets.QGraphicsPathItem()
                    path = _pg2.QtGui.QPainterPath()
                    # PyQtGraph data coords: build arc from angles
                    cx, cy = 0.0, 0.0
                    r = R
                    sa_r = _math.radians(start_angle)
                    path.moveTo(cx, cy)
                    # Approximate arc with line segments (no QRectF needed)
                    steps = max(4, int(span / 2))
                    for step in range(steps + 1):
                        ang = _math.radians(start_angle + span * step / steps)
                        path.lineTo(cx + r * _math.cos(ang), cy + r * _math.sin(ang))
                    path.lineTo(cx, cy)
                    path_item.setPath(path)
                    path_item.setBrush(_pg2.QtGui.QBrush(qcolor))
                    path_item.setPen(_pg2.QtGui.QPen(_pg2.QtGui.QColor(PLOT_BG), 0.02))
                    plot_item.addItem(path_item)

                    # Label at midpoint of arc
                    if lbl:
                        mid_ang = _math.radians(start_angle + span / 2)
                        lx = cx + (r * 0.65) * _math.cos(mid_ang)
                        ly = cy + (r * 0.65) * _math.sin(mid_ang)
                        pct = val / total * 100
                        ti = pg.TextItem(
                            text=f"{lbl}\n{pct:.1f}%",
                            color=TEXT_COLOR,
                            anchor=(0.5, 0.5),
                        )
                        ti.setPos(lx, ly)
                        plot_item.addItem(ti)

                    start_angle += span

                # Fix view range so the pie fits
                plot_item.setXRange(-1.4, 1.4, padding=0)
                plot_item.setYRange(-1.4, 1.4, padding=0)
                plot_item.setAspectLocked(True)
                plot_item.getAxis("bottom").hide()
                plot_item.getAxis("left").hide()
                # Disable the zoom-limits helper for pie (doesn't apply)
                subplot_dict = dict(subplot_dict)  # shadow local copy
                subplot_dict["_skip_zoom_limits"] = True

        except (KeyError, ValueError, TypeError):
            continue  # skip malformed layer, keep rendering the rest

    if x_range and len(x_range) == 2:
        plot_item.setXRange(float(x_range[0]), float(x_range[1]), padding=0)
    if y_range and len(y_range) == 2:
        plot_item.setYRange(float(y_range[0]), float(y_range[1]), padding=0)

    if not subplot_dict.get("_skip_zoom_limits"):
        _canvas_zoom_limits(plot_item, subplot_dict)


def build_canvas_widget(spec: Dict[str, Any], parent: Optional[QWidget] = None) -> QWidget:
    """Build a PyQtGraph widget from a ``plot_type="canvas"`` spec.

    Dispatches to either a single ``pg.PlotWidget`` (one panel) or a
    ``pg.GraphicsLayoutWidget`` grid (multiple subplots) depending on
    whether the spec contains more than one subplot entry.

    Backward-compatible: specs that pre-date the subplot format (with a
    top-level ``layers`` list instead of ``subplots``) are handled
    transparently by wrapping them in a single-subplot envelope.
    """
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QSizePolicy

    container = QWidget(parent)
    layout = QVBoxLayout(container)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(0)

    if pg is None:
        layout.addWidget(QLabel("PyQtGraph not available — cannot render canvas chart."))
        return container

    # ── Normalise spec to subplot list ────────────────────────────────────
    # New format:  spec["subplots"] = [{row, col, title, layers, ...}, ...]
    # Legacy format: spec["layers"] = [...]  (single chart, no subplots key)
    subplots = spec.get("subplots")
    if not subplots:
        # Legacy or empty — wrap top-level fields into a single subplot dict
        subplots = [{
            "row":     0,
            "col":     0,
            "title":   spec.get("title", ""),
            "x_label": spec.get("x_label", ""),
            "y_label": spec.get("y_label", ""),
            "grid":    spec.get("grid", True),
            "legend":  spec.get("legend", True),
            "x_range": spec.get("x_range"),
            "y_range": spec.get("y_range"),
            "layers":  spec.get("layers") or [],
        }]

    # Check for any actual content
    has_layers = any(s.get("layers") for s in subplots)
    if not has_layers:
        lbl = QLabel(f"Canvas chart \"{spec.get('title', '')}\" has no layers.")
        lbl.setStyleSheet("color: #808080; padding: 16px;")
        layout.addWidget(lbl)
        return container

    # ── Single chart path ─────────────────────────────────────────────────
    if len(subplots) == 1:
        s      = subplots[0]
        title  = s.get("title") or spec.get("title", "")
        aspect = spec.get("aspect", "auto")

        plot = pg.PlotWidget(background=PLOT_BG, parent=container)
        if title:
            plot.setTitle(title, color=TEXT_COLOR, size="12pt")
        if aspect == "equal":
            plot.setAspectLocked(True)

        _render_layers_onto_plot(plot, s)
        layout.addWidget(plot)

        # Defer autoRange so it fires after the widget is visible and sized.
        # When the plot lives in a hidden QStackedWidget page the ViewBox
        # has zero geometry at construction time — autoRange() at that point
        # does nothing.  The QTimer fires on the next event-loop iteration
        # after Qt has given the widget its real size.
        try:
            from PySide6.QtCore import QTimer
            QTimer.singleShot(0, plot.autoRange)
        except Exception:
            pass

        return container

    # ── Subplot grid path ─────────────────────────────────────────────────
    overall_title = spec.get("title", "")
    rows = spec.get("rows", 1)
    cols = spec.get("cols", 1)

    # Optional overall title label above the grid
    if overall_title:
        title_lbl = QLabel(overall_title)
        title_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title_lbl.setStyleSheet(
            f"color: {TEXT_COLOR}; background: transparent; "
            f"font-size: 13pt; font-weight: 600; padding: 6px 0 2px 0;"
        )
        layout.addWidget(title_lbl)

    glw = pg.GraphicsLayoutWidget(parent=container)
    glw.setBackground(PLOT_BG)
    glw.setSizePolicy(
        QSizePolicy.Policy.Expanding,
        QSizePolicy.Policy.Expanding,
    )
    # Spacing between subplot cells
    glw.ci.layout.setSpacing(10)
    glw.ci.layout.setContentsMargins(8, 8, 8, 8)

    layout.addWidget(glw)

    # Sort subplots so they are added row-first (ensures correct grid layout)
    ordered = sorted(subplots, key=lambda s: (s.get("row", 0), s.get("col", 0)))

    # Build all subplot panels. setUpdatesEnabled is intentionally NOT used
    # here: GraphicsLayoutWidget is a QGraphicsView and disabling updates on
    # it also blocks the viewport geometry/resize events that PyQtGraph's
    # ViewBox needs for its initial auto-range calculation — the plots render
    # into a zero-size space and show nothing.  The real throughput wins are
    # setClipToView + setDownsampling inside _render_layers_onto_plot.
    seen_cols: set = set()
    plot_items: list = []
    for s in ordered:
        row   = s.get("row", 0)
        col   = s.get("col", 0)
        title = s.get("title", "")

        plot_item = glw.addPlot(row=row, col=col)

        if title:
            plot_item.setTitle(title, color=TEXT_COLOR, size="11pt")

        _render_layers_onto_plot(plot_item, s)
        seen_cols.add(col)
        plot_items.append(plot_item)

    # ── Apply stretch factors in a single pass after all plots are placed ─
    # Setting these inside the loop triggers a QGraphicsGridLayout
    # invalidation on every iteration; one pass after all plots are placed
    # is equivalent and avoids repeated recalculation overhead.
    grid_layout = glw.ci.layout
    for col in seen_cols:
        grid_layout.setColumnStretchFactor(col, 1)
    for r in range(rows):
        grid_layout.setRowStretchFactor(r, 1)

    # ── Deferred autoRange for every subplot ─────────────────────────────
    # When the GLW lives in a hidden QStackedWidget page the ViewBox geometry
    # is zero at construction time, so autoRange() called during rendering
    # maps all data into a zero-size viewport and the charts appear blank.
    # Scheduling via QTimer(0) defers the call to the next event-loop tick,
    # by which point Qt has given the widget its real on-screen size.
    try:
        from PySide6.QtCore import QTimer
        def _deferred_autorange():
            for pi in plot_items:
                try:
                    pi.autoRange()
                except Exception:
                    pass
        QTimer.singleShot(0, _deferred_autorange)
    except Exception:
        pass

    return container
