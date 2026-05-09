"""
ml_app.chart
------------
Chart and Panel — pure-Python fluent API for building canvas plots and
subplot grids inside @node scripts.

No Qt, no PyQtGraph, no pandas/numpy imports at module level.
All x/y data is coerced to plain Python lists at insertion time.

Single chart
------------
    from ml_app import node, Chart

    @node(name="Loss Curve", category="Visualization",
          outputs=[{"name": "graph_output", "type": "plot_spec"}])
    def loss_curve(df):
        c = Chart(title="Training Loss", x_label="Epoch", y_label="Loss")
        c.line(df["epoch"], df["train_loss"], color="#e74c3c", label="Train")
        c.line(df["epoch"], df["val_loss"],   color="#3498db", style="dash", label="Val")
        c.hline(df["val_loss"].min(), color="#2ecc71", label="Best")
        return c

Subplot grid
------------
    @node(name="Dashboard", category="Visualization",
          outputs=[{"name": "graph_output", "type": "plot_spec"}])
    def dashboard(df):
        c = Chart(rows=2, cols=2, title="Training Dashboard")

        c.subplot(0, 0, title="Loss",     x_label="Epoch", y_label="Loss")  \\
         .line(df["epoch"], df["train_loss"], color="#e74c3c", label="Train") \\
         .line(df["epoch"], df["val_loss"],   color="#3498db", label="Val")

        c.subplot(0, 1, title="Accuracy", x_label="Epoch", y_label="Acc") \\
         .line(df["epoch"], df["train_acc"],  color="#2ecc71")              \\
         .hline(1.0, color="#888", style="dot")

        c.subplot(1, 0, title="Residuals") \\
         .scatter(df["pred"], df["resid"], color="#c586c0", size=5) \\
         .hline(0, color="#888", style="dash")

        c.subplot(1, 1, title="Class Counts") \\
         .bar(df["class"], df["count"], color="#569cd6")

        return c

Wire the ``graph_output`` port to the Chart Renderer node on the canvas.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _to_list(v: Any) -> list:
    """Coerce x/y data to a plain Python list (JSON-safe).

    Handles list, pandas Series, numpy ndarray, any other iterable.
    """
    if isinstance(v, list):
        return v
    if hasattr(v, "tolist"):
        return v.tolist()
    return list(v)


def _opt_color(color: Optional[str]) -> str:
    """Return the color string, or '' to signal 'use next palette color'."""
    if color and isinstance(color, str) and color.strip():
        return color.strip()
    return ""


# ---------------------------------------------------------------------------
# color_scale — public utility
# ---------------------------------------------------------------------------

def _hex_to_rgb(hex_color: str) -> Tuple[int, int, int]:
    h = hex_color.strip().lstrip("#")
    if len(h) != 6:
        return (128, 128, 128)
    try:
        return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))
    except ValueError:
        return (128, 128, 128)


def _lerp_rgb(
    lo: Tuple[int, int, int],
    hi: Tuple[int, int, int],
    t: float,
) -> str:
    r = int(lo[0] + (hi[0] - lo[0]) * t)
    g = int(lo[1] + (hi[1] - lo[1]) * t)
    b = int(lo[2] + (hi[2] - lo[2]) * t)
    return f"#{r:02x}{g:02x}{b:02x}"


def color_scale(
    values: Any,
    low: str = "#4da6ff",
    high: str = "#e74c3c",
    mode: str = "rank",
) -> List[str]:
    """Map a sequence of numeric values to hex colors along a gradient.

    Designed to pair with `.bar()`, `.line()`, `.scatter()` etc. so that the
    element with the highest value gets the ``high`` color and the lowest gets
    the ``low`` color — the same effect as the built-in nodes' *Sync Colors to
    Data* toggle, but fully controllable in script.

    Parameters
    ----------
    values : Sequence of numeric values (list, ndarray, pandas Series).
    low    : Hex color for the lowest value (default cool blue ``"#4da6ff"``).
    high   : Hex color for the highest value (default warm red  ``"#e74c3c"``).
    mode   : ``"rank"``   — assign colors by sorted position (default).
             ``"linear"`` — assign colors proportional to actual magnitude.

    Returns
    -------
    ``list[str]`` — one hex color per input value, in the original order.

    Examples
    --------
    Color bars by their height (rank mode)::

        medians = [df[df["group"]==g]["value"].median() for g in groups]
        colors  = color_scale(medians)               # low → high palette
        for g, med, col in zip(groups, medians, colors):
            c.bar([g], [med], color=col, label=g)

    Color scatter points by a third column (linear mode)::

        colors = color_scale(df["score"], low="#2ecc71", high="#e74c3c", mode="linear")
        for x, y, col in zip(df["a"], df["b"], colors):
            c.scatter([x], [y], color=col, size=7)

    Two-color gradient from your palette picker::

        low_hex, high_hex = "#007acc", "#ff6b6b"   # from PalettePicker
        colors = color_scale(values, low=low_hex, high=high_hex)
    """
    vals = _to_list(values)
    n = len(vals)
    if n == 0:
        return []
    if n == 1:
        return [low]

    if mode == "rank":
        sorted_idx = sorted(range(n), key=lambda i: vals[i])
        rank_of = [0] * n
        for rank, orig in enumerate(sorted_idx):
            rank_of[orig] = rank
        t_values = [rank_of[i] / (n - 1) for i in range(n)]
    else:  # linear
        try:
            min_v = float(min(vals))
            max_v = float(max(vals))
        except (TypeError, ValueError):
            return [low] * n
        span = max_v - min_v
        t_values = [
            (float(v) - min_v) / span if span > 0 else 0.5
            for v in vals
        ]

    lo_rgb = _hex_to_rgb(low)
    hi_rgb = _hex_to_rgb(high)
    return [_lerp_rgb(lo_rgb, hi_rgb, t) for t in t_values]


# ---------------------------------------------------------------------------
# Panel — a single subplot cell
# ---------------------------------------------------------------------------

class Panel:
    """A single subplot panel within a Chart grid.

    Returned by ``Chart.subplot(row, col)``.  Has all the same layer draw
    methods as ``Chart`` — call them directly on the panel object.

    All layer methods return ``self`` so calls can be chained::

        c.subplot(0, 0, title="Loss") \\
         .line(epochs, train_loss, color="#e74c3c", label="Train") \\
         .line(epochs, val_loss,   color="#3498db", label="Val")
    """

    def __init__(
        self,
        row: int,
        col: int,
        title: str = "",
        x_label: str = "",
        y_label: str = "",
        grid: bool = True,
        legend: bool = True,
    ) -> None:
        self.row = row
        self.col = col
        self._title   = title
        self._x_label = x_label
        self._y_label = y_label
        self._grid    = grid
        self._legend  = legend
        self._x_range: Optional[List[float]] = None
        self._y_range: Optional[List[float]] = None
        self._layers:  List[dict] = []

    # ── Config ────────────────────────────────────────────────────────────

    def title(self, value: str) -> "Panel":
        """Set this panel's title."""
        self._title = value
        return self

    def x_label(self, value: str) -> "Panel":
        """Set the X-axis label."""
        self._x_label = value
        return self

    def y_label(self, value: str) -> "Panel":
        """Set the Y-axis label."""
        self._y_label = value
        return self

    def grid(self, enabled: bool = True) -> "Panel":
        """Show (True) or hide (False) grid lines."""
        self._grid = bool(enabled)
        return self

    def legend(self, enabled: bool = True) -> "Panel":
        """Show (True) or hide (False) the legend."""
        self._legend = bool(enabled)
        return self

    def x_range(self, min_val: float, max_val: float) -> "Panel":
        """Fix the X-axis range."""
        self._x_range = [float(min_val), float(max_val)]
        return self

    def y_range(self, min_val: float, max_val: float) -> "Panel":
        """Fix the Y-axis range."""
        self._y_range = [float(min_val), float(max_val)]
        return self

    # ── Layer draw methods ────────────────────────────────────────────────

    def line(
        self,
        x: Any,
        y: Any,
        color: str = "",
        width: float = 2.0,
        label: str = "",
        style: str = "solid",
    ) -> "Panel":
        """Add a continuous line.

        Parameters
        ----------
        x, y  : Sequences of numeric values (list, ndarray, Series).
        color : Hex string e.g. ``"#e74c3c"``. Empty = next palette color.
        width : Line width in pixels (default 2).
        label : Legend label.
        style : ``"solid"`` | ``"dash"`` | ``"dot"``
        """
        self._layers.append({
            "type": "line",
            "x": _to_list(x), "y": _to_list(y),
            "color": _opt_color(color),
            "width": float(width),
            "label": label,
            "style": style if style in ("solid", "dash", "dot") else "solid",
        })
        return self

    def scatter(
        self,
        x: Any,
        y: Any,
        color: str = "",
        size: float = 8.0,
        label: str = "",
        symbol: str = "circle",
    ) -> "Panel":
        """Add a scatter plot.

        Parameters
        ----------
        x, y   : Sequences of numeric values.
        color  : Hex string or empty for palette default.
        size   : Point diameter in pixels (default 8).
        label  : Legend label.
        symbol : ``"circle"`` | ``"square"`` | ``"triangle"`` | ``"diamond"`` | ``"cross"``
        """
        _VALID = {"circle", "square", "triangle", "diamond", "cross"}
        self._layers.append({
            "type": "scatter",
            "x": _to_list(x), "y": _to_list(y),
            "color": _opt_color(color),
            "size": float(size),
            "label": label,
            "symbol": symbol if symbol in _VALID else "circle",
        })
        return self

    def bar(
        self,
        categories: Any,
        values: Any,
        color: str = "",
        label: str = "",
        width: float = 0.7,
        horizontal: bool = False,
    ) -> "Panel":
        """Add a bar chart.

        Parameters
        ----------
        categories : Category labels (strings or numbers).
        values     : Bar heights, one per category.
        color      : Hex string or empty for palette default.
        label      : Legend label.
        width      : Bar width as fraction of slot (0–1, default 0.7).
        horizontal : Draw horizontal bars (default False).
        """
        cats = _to_list(categories)
        vals = _to_list(values)
        self._layers.append({
            "type": "bar",
            "x": list(range(len(cats))),
            "labels": [str(c) for c in cats],
            "y": vals,
            "color": _opt_color(color),
            "label": label,
            "bar_width": float(max(0.05, min(1.0, width))),
            "horizontal": bool(horizontal),
        })
        return self

    def area(
        self,
        x: Any,
        y_upper: Any,
        y_lower: Any,
        color: str = "",
        alpha: float = 0.3,
        label: str = "",
    ) -> "Panel":
        """Add a filled area band between y_upper and y_lower.

        Parameters
        ----------
        x, y_upper, y_lower : Sequences of numeric values.
        color : Hex fill color or empty for palette default.
        alpha : Fill opacity 0–1 (default 0.3).
        label : Legend label (shown on the border line).
        """
        self._layers.append({
            "type": "area",
            "x": _to_list(x),
            "y_upper": _to_list(y_upper),
            "y_lower": _to_list(y_lower),
            "color": _opt_color(color),
            "alpha": float(max(0.0, min(1.0, alpha))),
            "label": label,
        })
        return self

    def hline(
        self,
        y: float,
        color: str = "",
        style: str = "dash",
        label: str = "",
        width: float = 1.0,
    ) -> "Panel":
        """Add a horizontal reference line at y.

        Parameters
        ----------
        y     : Y-axis position.
        color : Hex string or empty for palette default.
        style : ``"solid"`` | ``"dash"`` (default) | ``"dot"``
        label : Inline label drawn on the line.
        width : Line width in pixels (default 1).
        """
        self._layers.append({
            "type": "hline",
            "y": float(y),
            "color": _opt_color(color),
            "style": style if style in ("solid", "dash", "dot") else "dash",
            "label": label,
            "width": float(width),
        })
        return self

    def vline(
        self,
        x: float,
        color: str = "",
        style: str = "dash",
        label: str = "",
        width: float = 1.0,
    ) -> "Panel":
        """Add a vertical reference line at x.

        Parameters
        ----------
        x     : X-axis position.
        color : Hex string or empty for palette default.
        style : ``"solid"`` | ``"dash"`` (default) | ``"dot"``
        label : Inline label drawn on the line.
        width : Line width in pixels (default 1).
        """
        self._layers.append({
            "type": "vline",
            "x": float(x),
            "color": _opt_color(color),
            "style": style if style in ("solid", "dash", "dot") else "dash",
            "label": label,
            "width": float(width),
        })
        return self

    def text(
        self,
        x: float,
        y: float,
        text: str,
        color: str = "",
        size: int = 11,
        anchor: Tuple[float, float] = (0, 1),
    ) -> "Panel":
        """Add a text annotation at data-space coordinates (x, y).

        Parameters
        ----------
        x, y   : Data-space position.
        text   : String to display.
        color  : Hex color (default: theme text color).
        size   : Font size in points (default 11).
        anchor : PyQtGraph anchor ``(ax, ay)``. (0, 1) = bottom-left at point.
        """
        self._layers.append({
            "type": "text",
            "x": float(x), "y": float(y),
            "text": str(text),
            "color": _opt_color(color),
            "size": int(size),
            "anchor": [float(anchor[0]), float(anchor[1])],
        })
        return self

    def error_bar(
        self,
        x: Any,
        y: Any,
        y_err: Any,
        color: str = "",
        label: str = "",
        cap_size: float = 5.0,
    ) -> "Panel":
        """Add symmetric error bars.

        Parameters
        ----------
        x, y   : Center values.
        y_err  : Symmetric half-width per point.
        color  : Hex string or empty for palette default.
        label  : Legend label.
        cap_size : Approximate cap width (default 5).
        """
        self._layers.append({
            "type": "error_bar",
            "x": _to_list(x),
            "y": _to_list(y),
            "y_err": _to_list(y_err),
            "color": _opt_color(color),
            "label": label,
            "cap_size": float(cap_size),
        })
        return self

    def histogram(
        self,
        data: Any,
        bins: int = 30,
        color: str = "",
        label: str = "",
    ) -> "Panel":
        """Add a histogram of *data*.

        Pre-computes bin edges and counts using numpy so the renderer
        only needs to draw bars.

        Parameters
        ----------
        data  : 1-D sequence of numeric values (list, ndarray, Series).
        bins  : Number of bins (default 30).
        color : Bar fill hex string or empty for palette default.
        label : Legend label.
        """
        import numpy as _np
        vals = _np.asarray(_to_list(data), dtype=float)
        vals = vals[_np.isfinite(vals)]
        if vals.size == 0:
            counts_list: list = []
            edges_list:  list = [0.0, 1.0]
        else:
            counts, edges = _np.histogram(vals, bins=max(1, int(bins)))
            counts_list = counts.tolist()
            edges_list  = edges.tolist()
        self._layers.append({
            "type":       "histogram",
            "bin_edges":  edges_list,
            "counts":     counts_list,
            "color":      _opt_color(color),
            "label":      label,
        })
        return self

    def box(
        self,
        data: Any,
        label: str = "",
        color: str = "",
    ) -> "Panel":
        """Add a box-and-whisker plot for a 1-D dataset.

        Uses the standard 1.5 × IQR fence rule for whiskers.

        Parameters
        ----------
        data  : 1-D sequence of numeric values.
        label : Label shown on the x-axis under the box and in the legend.
        color : Box fill hex string or empty for palette default.
        """
        import numpy as _np
        vals = _np.asarray(_to_list(data), dtype=float)
        vals = vals[_np.isfinite(vals)]
        if vals.size == 0:
            q1 = q2 = q3 = wl = wh = 0.0
        else:
            q1  = float(_np.percentile(vals, 25))
            q2  = float(_np.percentile(vals, 50))
            q3  = float(_np.percentile(vals, 75))
            iqr = q3 - q1
            wl  = float(max(vals.min(), q1 - 1.5 * iqr))
            wh  = float(min(vals.max(), q3 + 1.5 * iqr))
        self._layers.append({
            "type":         "box",
            "q1":           q1,
            "q2":           q2,
            "q3":           q3,
            "whisker_low":  wl,
            "whisker_high": wh,
            "color":        _opt_color(color),
            "label":        label,
        })
        return self

    def heatmap(
        self,
        matrix: Any,
        labels: Optional[List[str]] = None,
        color_low: str = "#4da6ff",
        color_high: str = "#e74c3c",
        label: str = "",
    ) -> "Panel":
        """Add a heatmap / correlation-matrix visualisation.

        Parameters
        ----------
        matrix     : 2-D sequence (list of lists, ndarray, DataFrame)
                     whose values are mapped to colours.
        labels     : Row / column labels.  If omitted, integer indices are used.
        color_low  : Hex colour for the lowest value (default cool blue).
        color_high : Hex colour for the highest value (default warm red).
        label      : Legend / title label.
        """
        # Coerce to nested list of plain Python floats
        if hasattr(matrix, "values"):     # pandas DataFrame
            mat_list = matrix.values.tolist()
        elif hasattr(matrix, "tolist"):   # numpy ndarray
            mat_list = matrix.tolist()
        else:
            mat_list = [_to_list(row) for row in matrix]

        n = len(mat_list)
        if labels is None:
            row_labels = [str(i) for i in range(n)]
        else:
            row_labels = [str(l) for l in labels]

        self._layers.append({
            "type":       "heatmap",
            "matrix":     mat_list,
            "labels":     row_labels,
            "color_low":  color_low,
            "color_high": color_high,
            "label":      label,
        })
        return self

    def pie(
        self,
        labels: Any,
        values: Any,
        label: str = "",
    ) -> "Panel":
        """Add a pie chart.

        Parameters
        ----------
        labels : Sequence of slice-label strings.
        values : Sequence of numeric slice sizes (must be the same length).
        label  : Overall chart label / legend entry.
        """
        self._layers.append({
            "type":   "pie",
            "labels": [str(s) for s in _to_list(labels)],
            "values": [float(v) for v in _to_list(values)],
            "label":  label,
        })
        return self

    # ── Serialisation ─────────────────────────────────────────────────────

    def to_dict(self) -> dict:
        """Serialise this panel to a subplot dict for the canvas spec."""
        return {
            "row":     self.row,
            "col":     self.col,
            "title":   self._title,
            "x_label": self._x_label,
            "y_label": self._y_label,
            "x_range": self._x_range,
            "y_range": self._y_range,
            "grid":    self._grid,
            "legend":  self._legend,
            "layers":  list(self._layers),
        }

    def __repr__(self) -> str:
        return (
            f"Panel({self.row},{self.col}, "
            f"title={self._title!r}, layers={len(self._layers)})"
        )


# ---------------------------------------------------------------------------
# Chart — single canvas or subplot grid
# ---------------------------------------------------------------------------

class Chart:
    """Fluent canvas chart builder for FlowLabML custom node scripts.

    **Single chart** (default, ``rows=1, cols=1``)::

        c = Chart(title="My Chart", x_label="X", y_label="Y")
        c.line(x, y)
        c.scatter(x2, y2)
        return c

    **Subplot grid** (``rows`` and/or ``cols`` > 1)::

        c = Chart(rows=2, cols=2, title="Dashboard")
        c.subplot(0, 0, title="Top-left").line(x, y)
        c.subplot(0, 1, title="Top-right").scatter(x, y)
        c.subplot(1, 0, title="Bottom-left").bar(cats, vals)
        c.subplot(1, 1, title="Bottom-right").area(x, hi, lo)
        return c

    Parameters
    ----------
    title   : Overall chart title.
    x_label : X-axis label (single-chart mode only; set per panel in grid mode).
    y_label : Y-axis label (single-chart mode only).
    grid    : Show grid lines (single-chart mode default; override per panel).
    legend  : Show legend (single-chart mode default; override per panel).
    aspect  : ``"auto"`` or ``"equal"`` (single-chart mode only).
    rows    : Number of subplot rows (default 1).
    cols    : Number of subplot columns (default 1).
    """

    def __init__(
        self,
        title: str = "",
        x_label: str = "",
        y_label: str = "",
        grid: bool = True,
        legend: bool = True,
        aspect: str = "auto",
        rows: int = 1,
        cols: int = 1,
    ) -> None:
        self._title  = title
        self._rows   = max(1, int(rows))
        self._cols   = max(1, int(cols))
        self._aspect = aspect
        self._panels: Dict[Tuple[int, int], Panel] = {}

        # In single-chart mode, pre-create the default panel so direct
        # c.line() / c.scatter() calls work without calling subplot() first.
        if self._rows == 1 and self._cols == 1:
            self._panels[(0, 0)] = Panel(
                0, 0,
                title=title,
                x_label=x_label,
                y_label=y_label,
                grid=grid,
                legend=legend,
            )

    # ── Subplot accessor ──────────────────────────────────────────────────

    def subplot(
        self,
        row: int,
        col: int,
        title: str = "",
        x_label: str = "",
        y_label: str = "",
        grid: bool = True,
        legend: bool = True,
    ) -> Panel:
        """Get (or create) the panel at grid position (row, col).

        Returns the ``Panel`` object so layer calls can be chained::

            c.subplot(0, 1, title="Accuracy").line(epochs, acc)

        Parameters
        ----------
        row, col : Zero-based grid coordinates.
        title    : Panel title (shown above the subplot).
        x_label  : X-axis label for this panel.
        y_label  : Y-axis label for this panel.
        grid     : Show grid lines in this panel (default True).
        legend   : Show legend in this panel (default True).
        """
        key = (int(row), int(col))
        if key not in self._panels:
            self._panels[key] = Panel(
                key[0], key[1],
                title=title,
                x_label=x_label,
                y_label=y_label,
                grid=grid,
                legend=legend,
            )
        elif title or x_label or y_label:
            # Update config if extra kwargs were passed on a re-access
            p = self._panels[key]
            if title:   p._title   = title
            if x_label: p._x_label = x_label
            if y_label: p._y_label = y_label
        return self._panels[key]

    # ── Chart-level fluent config ─────────────────────────────────────────

    def title(self, value: str) -> "Chart":
        """Set the overall chart/window title."""
        self._title = value
        # Keep single-panel title in sync
        if (0, 0) in self._panels and self._rows == 1 and self._cols == 1:
            self._panels[(0, 0)]._title = value
        return self

    def x_label(self, value: str) -> "Chart":
        """Set X-axis label (single-chart mode)."""
        if (0, 0) in self._panels:
            self._panels[(0, 0)]._x_label = value
        return self

    def y_label(self, value: str) -> "Chart":
        """Set Y-axis label (single-chart mode)."""
        if (0, 0) in self._panels:
            self._panels[(0, 0)]._y_label = value
        return self

    def grid(self, enabled: bool = True) -> "Chart":
        """Show/hide grid lines (single-chart mode)."""
        if (0, 0) in self._panels:
            self._panels[(0, 0)]._grid = bool(enabled)
        return self

    def legend(self, enabled: bool = True) -> "Chart":
        """Show/hide legend (single-chart mode)."""
        if (0, 0) in self._panels:
            self._panels[(0, 0)]._legend = bool(enabled)
        return self

    def aspect(self, value: str = "auto") -> "Chart":
        """Set aspect ratio: ``'auto'`` or ``'equal'`` (single-chart mode)."""
        self._aspect = value
        return self

    def x_range(self, min_val: float, max_val: float) -> "Chart":
        """Fix X-axis range (single-chart mode)."""
        if (0, 0) in self._panels:
            self._panels[(0, 0)]._x_range = [float(min_val), float(max_val)]
        return self

    def y_range(self, min_val: float, max_val: float) -> "Chart":
        """Fix Y-axis range (single-chart mode)."""
        if (0, 0) in self._panels:
            self._panels[(0, 0)]._y_range = [float(min_val), float(max_val)]
        return self

    # ── Single-chart convenience layer methods ────────────────────────────
    # These delegate to subplot(0, 0) so existing single-chart code keeps
    # working unchanged.

    def line(self, x, y, **kwargs) -> "Chart":
        """Add a line to the default panel (single-chart shortcut)."""
        self.subplot(0, 0).line(x, y, **kwargs)
        return self

    def scatter(self, x, y, **kwargs) -> "Chart":
        """Add a scatter plot to the default panel (single-chart shortcut)."""
        self.subplot(0, 0).scatter(x, y, **kwargs)
        return self

    def bar(self, categories, values, **kwargs) -> "Chart":
        """Add a bar chart to the default panel (single-chart shortcut)."""
        self.subplot(0, 0).bar(categories, values, **kwargs)
        return self

    def area(self, x, y_upper, y_lower, **kwargs) -> "Chart":
        """Add a filled area to the default panel (single-chart shortcut)."""
        self.subplot(0, 0).area(x, y_upper, y_lower, **kwargs)
        return self

    def hline(self, y, **kwargs) -> "Chart":
        """Add a horizontal reference line to the default panel."""
        self.subplot(0, 0).hline(y, **kwargs)
        return self

    def vline(self, x, **kwargs) -> "Chart":
        """Add a vertical reference line to the default panel."""
        self.subplot(0, 0).vline(x, **kwargs)
        return self

    def text(self, x, y, text, **kwargs) -> "Chart":
        """Add a text annotation to the default panel."""
        self.subplot(0, 0).text(x, y, text, **kwargs)
        return self

    def error_bar(self, x, y, y_err, **kwargs) -> "Chart":
        """Add error bars to the default panel."""
        self.subplot(0, 0).error_bar(x, y, y_err, **kwargs)
        return self

    def histogram(self, data, bins: int = 30, **kwargs) -> "Chart":
        """Add a histogram to the default panel (single-chart shortcut)."""
        self.subplot(0, 0).histogram(data, bins=bins, **kwargs)
        return self

    def box(self, data, **kwargs) -> "Chart":
        """Add a box plot to the default panel (single-chart shortcut)."""
        self.subplot(0, 0).box(data, **kwargs)
        return self

    def heatmap(self, matrix, labels=None, **kwargs) -> "Chart":
        """Add a heatmap to the default panel (single-chart shortcut)."""
        self.subplot(0, 0).heatmap(matrix, labels=labels, **kwargs)
        return self

    def pie(self, labels, values, **kwargs) -> "Chart":
        """Add a pie chart to the default panel (single-chart shortcut)."""
        self.subplot(0, 0).pie(labels, values, **kwargs)
        return self

    # ── Serialisation ─────────────────────────────────────────────────────

    def to_spec(self, node_id: str) -> dict:
        """Serialise to a ``plot_spec`` dict for the Chart Renderer pipeline.

        Called automatically by the engine — user code does not need to call
        this directly.
        """
        subplots = [
            p.to_dict()
            for p in sorted(self._panels.values(), key=lambda p: (p.row, p.col))
        ]
        return {
            "plot_type": "canvas",
            "title":     self._title,
            "node_id":   node_id,
            "rows":      self._rows,
            "cols":      self._cols,
            "aspect":    self._aspect,
            "subplots":  subplots,
        }

    def __repr__(self) -> str:
        return (
            f"Chart(title={self._title!r}, "
            f"grid={self._rows}x{self._cols}, "
            f"panels={len(self._panels)})"
        )
