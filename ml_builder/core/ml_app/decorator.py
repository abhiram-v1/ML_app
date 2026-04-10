"""
ml_app.decorator
----------------
Provides the @node decorator.  Attaches rich metadata to the decorated
function so the custom_node_engine can introspect it later.
"""
from __future__ import annotations

import inspect
from typing import Any, Callable, Dict, List, Optional

from .ui_components import is_ui_component

NODE_METADATA_ATTR = "__ml_app_node__"


def node(
    name: str,
    category: str = "Custom",
    description: str = "",
    color: str = "",
    inputs: Optional[List[Dict[str, Any]]] = None,
    outputs: Optional[List[Dict[str, Any]]] = None,
) -> Callable:
    """
    Decorator that marks a function as a custom ML Builder node.

    Parameters
    ----------
    name        : Display name shown on the node card.
    category    : Palette category (default "Custom").
    description : Optional tooltip / docstring override.
    inputs      : Override auto-detected input port list.
                  Each item: {"name": str, "type": str}
    outputs     : Override auto-detected output port list.
                  Each item: {"name": str, "type": str}

    Example
    -------
    @node(name="K-Means", category="Clustering", color="#e74c3c")
    def kmeans(df, n_clusters: Slider(min=2, max=20, default=3)):
        from sklearn.cluster import KMeans
        km = KMeans(n_clusters=n_clusters)
        df["cluster"] = km.fit_predict(df)
        return df
    """

    def decorator(fn: Callable) -> Callable:
        sig = inspect.signature(fn)
        auto_inputs: List[Dict[str, Any]] = []
        auto_params: List[Dict[str, Any]] = []

        for param_name, param in sig.parameters.items():
            annotation = param.annotation

            if annotation is inspect.Parameter.empty or not is_ui_component(annotation):
                # Plain parameter → graph input port
                # Guess port type from name heuristics
                port_type = _guess_port_type(param_name)
                auto_inputs.append({"name": param_name, "type": port_type})
            else:
                # UI component annotation → param control (not a wired port)
                auto_params.append(annotation.to_dict(param_name))

        # Auto-detect outputs from return annotation if present
        ret = sig.return_annotation
        if outputs is not None:
            resolved_outputs = outputs
        elif ret is inspect.Parameter.empty or ret is None:
            resolved_outputs = _default_outputs()
        elif isinstance(ret, dict):
            resolved_outputs = [{"name": k, "type": v} for k, v in ret.items()]
        else:
            resolved_outputs = _default_outputs()

        metadata: Dict[str, Any] = {
            "name": name,
            "category": category,
            "description": description or (inspect.getdoc(fn) or ""),
            "color": color,
            "inputs": inputs if inputs is not None else auto_inputs,
            "outputs": resolved_outputs,
            "params": auto_params,
            "fn_name": fn.__name__,
        }

        setattr(fn, NODE_METADATA_ATTR, metadata)
        return fn

    return decorator


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_DF_NAMES = {"df", "dataframe", "data", "train", "test", "train_df", "test_df", "X", "X_train", "X_test"}
_MODEL_NAMES = {"model", "estimator", "classifier", "regressor"}
_ANY_NAMES = {"input", "value", "labels", "y", "y_train", "y_test", "target"}


def _guess_port_type(name: str) -> str:
    if name in _DF_NAMES:
        return "dataframe"
    if name in _MODEL_NAMES:
        return "model"
    return "any"


def _default_outputs() -> List[Dict[str, Any]]:
    return [
        {"name": "df", "type": "dataframe"},
        {"name": "result", "type": "any"},
    ]
