"""
Plot specification contract for visualization nodes and the Chart Renderer.

All visualization nodes output a plot_spec dict. The Render Node collects these
and registers them with GraphManager. Widget creation (PyQtGraph) is done from
the stored spec in the main thread via _create_widget_from_data.

Required keys in every plot_spec:
- plot_type: str (e.g. "histogram", "scatter", "box", "correlation_matrix")
- title: str
- node_id: str (source node id for metadata)

Type-specific payload is passed through. Examples:
- histogram: column, bins, density, log_scale, data (bin_edges, counts), group_by, etc.
- scatter: x_column, y_column, data (x, y, color, size), trendline, etc.
"""

from __future__ import annotations

from typing import Any, Dict


def make_spec(
    plot_type: str,
    title: str,
    node_id: str,
    **kwargs: Any,
) -> Dict[str, Any]:
    """Build a plot_spec dict with required keys and optional payload."""
    spec: Dict[str, Any] = {
        "plot_type": plot_type,
        "title": title,
        "node_id": node_id,
    }
    spec.update(kwargs)
    return spec


def get_plot_type(spec: Dict[str, Any]) -> str:
    """Return plot_type from a spec, or empty string if missing."""
    return str(spec.get("plot_type", ""))
