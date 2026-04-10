"""
ml_app.builtins
---------------
Convenience proxy functions that node scripts can call to interact with
the Aurora ML Builder runtime (chart store, model store, etc.) without
importing internal modules directly.

These are injected into the execution namespace automatically.

Visualisation helpers
~~~~~~~~~~~~~~~~~~~~~
``scatter_plot``, ``line_plot``, ``histogram``, ``bar_chart``,
``heatmap``, ``box_plot``, ``pie_chart`` — emit a chart to the
Visualisation tab from inside a node's body.

Pipeline builder
~~~~~~~~~~~~~~~~
``new_pipeline`` — programmatically create a tab with nodes and
connections (standalone scripting-tab scripts only).
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any, List, Optional

if TYPE_CHECKING:
    import pandas as pd


# ---------------------------------------------------------------------------
# Active graph manager — set by the executor before calling user code
# ---------------------------------------------------------------------------

_active_graph_manager: Any = None  # GraphManager | None


def _set_active_graph_manager(gm: Any) -> None:
    """Called by the executor before running user code. Not public API."""
    global _active_graph_manager
    _active_graph_manager = gm


def _clear_active_graph_manager() -> None:
    """Called by the executor after user code finishes. Not public API."""
    global _active_graph_manager
    _active_graph_manager = None


# ---------------------------------------------------------------------------
# Internal helper — emit a plot_spec via the active graph manager
# ---------------------------------------------------------------------------

def _emit_plot_spec(spec: dict) -> None:
    """Push a plot_spec dict to the currently active GraphManager."""
    gm = _active_graph_manager
    if gm is None:
        return
    try:
        title = spec.get("title", "Chart")
        plot_type = spec.get("plot_type", "unknown")
        node_id = spec.get("node_id", "__script__")
        gm.add_widget_data(
            spec,
            node_id=node_id,
            title=title,
            plot_type=plot_type,
        )
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Scatter / line / histogram (original helpers)
# ---------------------------------------------------------------------------

def scatter_plot(
    df: "pd.DataFrame",
    x: str,
    y: str,
    title: str = "",
    color_col: str = "",
) -> None:
    """Emit a scatter plot to the Visualisation tab.

    Parameters
    ----------
    df : DataFrame
    x, y : column names for the axes.
    title : optional chart title.
    color_col : optional column used for point colour coding.
    """
    import pandas as _pd
    if not isinstance(df, _pd.DataFrame) or x not in df.columns or y not in df.columns:
        return
    spec: dict = {
        "plot_type": "scatter",
        "title": title or f"{y} vs {x}",
        "node_id": "__script__",
        "x_column": x,
        "y_column": y,
        "color_column": color_col if color_col in df.columns else "",
        "data": {
            "x": df[x].tolist(),
            "y": df[y].tolist(),
        },
    }
    if color_col and color_col in df.columns:
        spec["data"]["color"] = df[color_col].tolist()
    _emit_plot_spec(spec)


def line_plot(
    df: "pd.DataFrame",
    x: str,
    y: str,
    title: str = "",
) -> None:
    """Emit a line plot to the Visualisation tab."""
    import pandas as _pd
    if not isinstance(df, _pd.DataFrame) or x not in df.columns or y not in df.columns:
        return
    _emit_plot_spec({
        "plot_type": "line",
        "title": title or str(y),
        "node_id": "__script__",
        "x_column": x,
        "y_column": y,
        "data": {"x": df[x].tolist(), "y": df[y].tolist()},
    })


def histogram(
    df: "pd.DataFrame",
    column: str,
    bins: int = 30,
    title: str = "",
) -> None:
    """Emit a histogram to the Visualisation tab."""
    import pandas as _pd
    import numpy as _np
    if not isinstance(df, _pd.DataFrame) or column not in df.columns:
        return
    counts, edges = _np.histogram(df[column].dropna(), bins=bins)
    _emit_plot_spec({
        "plot_type": "histogram",
        "title": title or f"Distribution of {column}",
        "node_id": "__script__",
        "column": column,
        "bins": bins,
        "data": {"bin_edges": edges.tolist(), "counts": counts.tolist()},
    })


# ---------------------------------------------------------------------------
# New visualisation helpers
# ---------------------------------------------------------------------------

def bar_chart(
    df: "pd.DataFrame",
    x: str,
    y: str,
    title: str = "",
    color_col: str = "",
    horizontal: bool = False,
) -> None:
    """Emit a bar chart to the Visualisation tab.

    Parameters
    ----------
    df : DataFrame
    x : category column (x-axis labels).
    y : value column (bar heights).
    title : optional chart title.
    color_col : optional column for bar colour grouping.
    horizontal : if True, draw horizontal bars.
    """
    import pandas as _pd
    if not isinstance(df, _pd.DataFrame) or x not in df.columns or y not in df.columns:
        return
    spec: dict = {
        "plot_type": "bar",
        "title": title or f"{y} by {x}",
        "node_id": "__script__",
        "x_column": x,
        "y_column": y,
        "horizontal": horizontal,
        "data": {
            "x": df[x].tolist(),
            "y": df[y].tolist(),
        },
    }
    if color_col and color_col in df.columns:
        spec["color_column"] = color_col
        spec["data"]["color"] = df[color_col].tolist()
    _emit_plot_spec(spec)


def heatmap(
    df: "pd.DataFrame",
    columns: Optional[List[str]] = None,
    title: str = "",
) -> None:
    """Emit a correlation heatmap to the Visualisation tab.

    Parameters
    ----------
    df : DataFrame
    columns : subset of numeric columns to correlate. Defaults to all numeric.
    title : optional chart title.
    """
    import pandas as _pd
    if not isinstance(df, _pd.DataFrame):
        return
    numeric_df = df[columns].select_dtypes(include="number") if columns else df.select_dtypes(include="number")
    if numeric_df.empty:
        return
    corr = numeric_df.corr()
    _emit_plot_spec({
        "plot_type": "correlation_matrix",
        "title": title or "Correlation Heatmap",
        "node_id": "__script__",
        "columns": list(corr.columns),
        "data": {
            "matrix": corr.values.tolist(),
            "labels": list(corr.columns),
        },
    })


def box_plot(
    df: "pd.DataFrame",
    column: str,
    group_by: str = "",
    title: str = "",
) -> None:
    """Emit a box plot to the Visualisation tab.

    Parameters
    ----------
    df : DataFrame
    column : numeric column to plot the distribution of.
    group_by : optional categorical column to split boxes by.
    title : optional chart title.
    """
    import pandas as _pd
    if not isinstance(df, _pd.DataFrame) or column not in df.columns:
        return
    spec: dict = {
        "plot_type": "box",
        "title": title or f"Distribution of {column}",
        "node_id": "__script__",
        "column": column,
        "group_by": group_by if group_by in df.columns else "",
    }
    if group_by and group_by in df.columns:
        groups: dict = {}
        for grp, sub in df.groupby(group_by):
            groups[str(grp)] = sub[column].dropna().tolist()
        spec["data"] = {"groups": groups}
    else:
        spec["data"] = {"values": df[column].dropna().tolist()}
    _emit_plot_spec(spec)


def pie_chart(
    df: "pd.DataFrame",
    labels_col: str,
    values_col: str,
    title: str = "",
) -> None:
    """Emit a pie / donut chart to the Visualisation tab.

    Parameters
    ----------
    df : DataFrame
    labels_col : column with slice labels.
    values_col : numeric column with slice sizes.
    title : optional chart title.
    """
    import pandas as _pd
    if not isinstance(df, _pd.DataFrame):
        return
    if labels_col not in df.columns or values_col not in df.columns:
        return
    _emit_plot_spec({
        "plot_type": "pie",
        "title": title or f"{values_col} by {labels_col}",
        "node_id": "__script__",
        "labels_column": labels_col,
        "values_column": values_col,
        "data": {
            "labels": df[labels_col].tolist(),
            "values": df[values_col].tolist(),
        },
    })


# ---------------------------------------------------------------------------
# Model store helpers
# ---------------------------------------------------------------------------

def save_model(model: Any, name: str) -> None:
    """Persist a trained model to the Aurora model store."""
    try:
        from ml_builder.core.model_store import get_model_store
        get_model_store().save(name, model)
    except Exception:
        pass


def load_model(name: str) -> Optional[Any]:
    """Load a previously saved model from the Aurora model store."""
    try:
        from ml_builder.core.model_store import get_model_store
        return get_model_store().load(name)
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Variable store helpers
# ---------------------------------------------------------------------------

def set_variable(name: str, value: Any) -> None:
    """Write a named variable accessible across nodes in the pipeline."""
    try:
        from ml_builder.core.variable_store import VariableStore
        VariableStore.instance().set(name, value)
    except Exception:
        pass


def get_variable(name: str, default: Any = None) -> Any:
    """Read a named variable from the pipeline variable store."""
    try:
        from ml_builder.core.variable_store import VariableStore
        return VariableStore.instance().get(name, default)
    except Exception:
        return default


# ---------------------------------------------------------------------------
# Pipeline builder (re-exported from pipeline_api)
# ---------------------------------------------------------------------------

def new_pipeline(name: str = "New Pipeline"):
    """
    Create a :class:`~ml_app.pipeline_api.PipelineBlueprint` for building a
    pipeline tab programmatically.  See ``pipeline_api`` for full docs.

    Example::

        from ml_app import new_pipeline
        p = new_pipeline("Iris Analysis")
        ds = p.add_node("builtin_dataset", x=80, y=180, builtin_dataset="iris")
        sc = p.add_node("scale_data",      x=320, y=180)
        p.connect(ds, "dataframe", sc, "df")
        p.submit()
    """
    from .pipeline_api import new_pipeline as _new_pipeline
    return _new_pipeline(name)


# ---------------------------------------------------------------------------
# Registry of all builtin proxy functions to inject into exec namespaces
# ---------------------------------------------------------------------------

BUILTIN_PROXIES: dict = {
    # Original plots
    "scatter_plot": scatter_plot,
    "line_plot": line_plot,
    "histogram": histogram,
    # New visualisation
    "bar_chart": bar_chart,
    "heatmap": heatmap,
    "box_plot": box_plot,
    "pie_chart": pie_chart,
    # Model store
    "save_model": save_model,
    "load_model": load_model,
    # Variable store
    "set_variable": set_variable,
    "get_variable": get_variable,
    # Pipeline builder
    "new_pipeline": new_pipeline,
}
