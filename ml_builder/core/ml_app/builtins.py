"""
ml_app.builtins
---------------
Convenience proxy functions that node scripts can call to interact with
the FlowLabML runtime (model store, variable store, pipeline builder) without
importing internal modules directly.

These are injected into the execution namespace automatically.

Visualisation
~~~~~~~~~~~~~
Visualisation is now done via the ``Chart`` API (see ``ml_app.chart``).
The old one-liner helpers (``scatter_plot``, ``histogram``, etc.) have been
removed. Use ``from ml_app import Chart`` and build charts via the fluent
layer API instead.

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
# Model store helpers
# ---------------------------------------------------------------------------

def save_model(model: Any, name: str) -> None:
    """Persist a trained model to the FlowLabML model store."""
    try:
        from ml_builder.core.model_store import get_model_store
        get_model_store().save(name, model)
    except Exception:
        pass


def load_model(name: str) -> Optional[Any]:
    """Load a previously saved model from the FlowLabML model store."""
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
    # Model store
    "save_model": save_model,
    "load_model": load_model,
    # Variable store
    "set_variable": set_variable,
    "get_variable": get_variable,
    # Pipeline builder
    "new_pipeline": new_pipeline,
}
