"""
custom_node_engine.py
=====================
Parses and registers user-written Python scripts that use the @node decorator
from ml_app.  This is the Unity-style "compile on save" engine.

Public API
----------
parse_node_script(code: str) -> ParseResult
    Execute *code* in a sandboxed namespace that has ml_app pre-injected.
    Returns a ParseResult with extracted metadata or an error string.

apply_to_instance(instance: NodeInstance, result: ParseResult) -> None
    Write the parsed metadata into instance.properties so the node UI and
    pipeline executor can consume it.

CustomNodeEngine (singleton-ish helper)
    Higher-level helper used by the UI layer.
"""
from __future__ import annotations

import json
import traceback
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .nodes import NodeInstance, PortSpec, PortDirection
from .ml_app import NODE_METADATA_ATTR
from .ml_app.ui_components import is_ui_component


# ---------------------------------------------------------------------------
# Result types
# ---------------------------------------------------------------------------

@dataclass
class ParseResult:
    success: bool
    error: str = ""

    # Extracted metadata (populated on success)
    node_name: str = ""
    category: str = "Custom"
    description: str = ""
    color: str = ""          # hex color for the node header (e.g. "#e74c3c")
    inputs: List[Dict[str, Any]] = field(default_factory=list)
    outputs: List[Dict[str, Any]] = field(default_factory=list)
    params: List[Dict[str, Any]] = field(default_factory=list)
    fn_name: str = ""

    # The live function object (kept in memory for execution)
    fn: Any = field(default=None, repr=False)


# ---------------------------------------------------------------------------
# Core parse function
# ---------------------------------------------------------------------------

def parse_node_script(code: str) -> ParseResult:
    """
    Execute *code* in a sandboxed namespace that has ml_app pre-injected.

    The script is expected to define at least one function decorated with
    @node.  If multiple @node functions are present the first one wins.

    Returns a ParseResult.  On failure, .success is False and .error
    contains a user-friendly traceback string.
    """
    if not code or not code.strip():
        return ParseResult(success=False, error="Script is empty.")

    # Build the execution namespace ------------------------------------------------
    import numpy as np
    import pandas as pd

    # Import ml_app components to inject
    from .ml_app import (
        node as node_decorator,
        Slider, Toggle, Dropdown, FeatureSelect, TextInput,
        ColorPicker, PalettePicker, SpinBox,
        is_ui_component,
        Chart,
    )
    from .ml_app.builtins import BUILTIN_PROXIES

    namespace: Dict[str, Any] = {
        # ml_app public API
        "node": node_decorator,
        "Slider": Slider,
        "Toggle": Toggle,
        "Dropdown": Dropdown,
        "FeatureSelect": FeatureSelect,
        "TextInput": TextInput,
        "ColorPicker": ColorPicker,
        "PalettePicker": PalettePicker,
        "SpinBox": SpinBox,
        "Chart": Chart,
        # Common scientific libs
        "np": np,
        "pd": pd,
        # Builtin proxies (scatter_plot, bar_chart, heatmap, new_pipeline, …)
        **BUILTIN_PROXIES,
    }

    # Safe __import__ — restrict what user code can import -----------------------
    import builtins as _builtins

    _original_import = _builtins.__import__

    _ALLOWED_TOP = {
        "numpy", "np", "pandas", "pd",
        "sklearn", "scipy", "math", "random",
        "collections", "itertools", "functools", "operator",
        "re", "json", "csv", "datetime", "copy",
        "statistics", "string", "typing",
        "xgboost", "lightgbm", "catboost", "statsmodels", "plotly",
        "ml_app",  # allow re-imports of ml_app itself
    }

    def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
        top = name.split(".")[0]
        if top in _ALLOWED_TOP or name.startswith("sklearn") or name.startswith("scipy"):
            return _original_import(name, globals, locals, fromlist, level)
        raise ImportError(
            f"Import of '{name}' is not allowed in custom node scripts. "
            f"Allowed: numpy, pandas, sklearn, scipy, math, random, re, json, …"
        )

    namespace["__builtins__"] = {
        k: v for k, v in _builtins.__dict__.items()
        if k not in {"open", "exec", "eval", "compile", "execfile", "__import__"}
    }
    namespace["__builtins__"]["__import__"] = _safe_import

    # Register ml_app as a top-level module alias so user scripts can do
    # "from ml_app import node, Slider, ..."  without knowing the internal path.
    import sys
    import importlib
    _ml_app_mod = importlib.import_module("ml_builder.core.ml_app")
    _prior = sys.modules.get("ml_app")
    sys.modules["ml_app"] = _ml_app_mod
    # Also register submodules so "from ml_app.ui_components import ..." works
    for _sub in ("ui_components", "decorator", "builtins", "pipeline_api", "chart"):
        _full = f"ml_builder.core.ml_app.{_sub}"
        if _full in sys.modules:
            sys.modules[f"ml_app.{_sub}"] = sys.modules[_full]

    # Execute ---------------------------------------------------------------------
    try:
        # dont_inherit=True prevents inheriting CO_FUTURE_ANNOTATIONS from this
        # module (which has 'from __future__ import annotations'), so user-script
        # parameter annotations stay as live objects (Slider/Dropdown instances)
        # rather than being lazily evaluated strings.
        exec(compile(code, "<custom_node>", "exec", dont_inherit=True), namespace)
    except SyntaxError as e:
        return ParseResult(
            success=False,
            error=f"Syntax error on line {e.lineno}: {e.msg}",
        )
    except Exception:
        return ParseResult(
            success=False,
            error=traceback.format_exc(limit=5),
        )

    # Find @node decorated functions ----------------------------------------------
    node_fn = None
    for obj in namespace.values():
        if callable(obj) and hasattr(obj, NODE_METADATA_ATTR):
            node_fn = obj
            break  # first one wins

    if node_fn is None:
        return ParseResult(
            success=False,
            error=(
                "No @node decorated function found in script.\n\n"
                "Add a decorator like:\n"
                "    @node(name='My Node', category='Custom')\n"
                "    def my_node(df, ...):\n"
                "        ..."
            ),
        )

    meta: Dict[str, Any] = getattr(node_fn, NODE_METADATA_ATTR)

    return ParseResult(
        success=True,
        node_name=meta["name"],
        category=meta.get("category", "Custom"),
        description=meta.get("description", ""),
        color=meta.get("color", ""),
        inputs=meta.get("inputs", []),
        outputs=meta.get("outputs", [{"name": "df", "type": "dataframe"}, {"name": "result", "type": "any"}]),
        params=meta.get("params", []),
        fn_name=meta.get("fn_name", node_fn.__name__),
        fn=node_fn,
    )


# ---------------------------------------------------------------------------
# Apply result to a NodeInstance
# ---------------------------------------------------------------------------

def apply_to_instance(instance: NodeInstance, result: ParseResult) -> None:
    """
    Serialize parsed metadata into instance.properties so the node UI and
    pipeline executor can pick it up without holding a live reference.

    Writes:
        _node_name          → display name
        _node_category      → palette category
        _node_description   → tooltip
        _parsed_inputs      → JSON list of {name, type}
        _parsed_outputs     → JSON list of {name, type}
        _parsed_parameters  → JSON list of param control specs
        _fn_name            → name of the decorated function
    """
    instance.properties["_node_name"] = result.node_name
    instance.properties["_node_category"] = result.category
    instance.properties["_node_description"] = result.description
    instance.properties["_parsed_inputs"] = json.dumps(result.inputs)
    instance.properties["_parsed_outputs"] = json.dumps(result.outputs)
    instance.properties["_parsed_parameters"] = json.dumps(result.params)
    instance.properties["_fn_name"] = result.fn_name
    # Persist custom header color (empty string means use default gold)
    if result.color:
        instance.properties["_node_color"] = result.color
    else:
        instance.properties.pop("_node_color", None)

    # Seed default values for params that don't already have a user value
    for param in result.params:
        name = param["name"]
        if name not in instance.properties:
            default = param.get("default", "")
            instance.properties[name] = str(default) if default is not None else ""


# ---------------------------------------------------------------------------
# Execute a parsed node at runtime
# ---------------------------------------------------------------------------

def execute_node(
    instance: NodeInstance,
    inputs: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Re-parse the stored code, find the @node function, build its kwargs
    from *inputs* (graph wires) and instance.properties (UI controls),
    call it, and return an outputs dict.

    Raises ValueError on failure.
    """
    code = instance.properties.get("code", "")
    result = parse_node_script(code)

    if not result.success:
        raise ValueError(f"Failed to parse node script: {result.error}")

    fn = result.fn
    if fn is None:
        raise ValueError("No callable function found after parsing.")

    import inspect
    sig = inspect.signature(fn)

    # Build kwargs ----------------------------------------------------------------
    kwargs: Dict[str, Any] = {}
    for param_name, param in sig.parameters.items():
        annotation = param.annotation

        if annotation is inspect.Parameter.empty or not is_ui_component(annotation):
            # Graph input port — get from wired inputs
            if param_name in inputs:
                val = inputs[param_name]
                # Unwrap dataframe payloads
                if isinstance(val, dict) and "data" in val:
                    val = val["data"]
                kwargs[param_name] = val
            elif param_name in ("df", "dataframe") and "dataframe" in inputs:
                payload = inputs["dataframe"]
                kwargs[param_name] = payload.get("data") if isinstance(payload, dict) else payload
            elif param.default is not inspect.Parameter.empty:
                kwargs[param_name] = param.default
            # else: leave absent — let fn raise naturally
        else:
            # UI control — get from instance.properties, coerce to correct type
            raw = instance.properties.get(param_name)
            kwargs[param_name] = _coerce_param(annotation, raw)

    # Call ------------------------------------------------------------------------
    try:
        import pandas as pd
        import numpy as np

        # Inject common libs into the function's global namespace so user code
        # can call pd / np without importing (convenience, not security risk
        # since we already controlled what exec() can import above).
        fn.__globals__.setdefault("pd", pd)
        fn.__globals__.setdefault("np", np)

        raw_output = fn(**kwargs)
    except Exception:
        raise ValueError(traceback.format_exc(limit=10))

    # Normalise output to dict ----------------------------------------------------
    import pandas as pd
    from .ml_app.chart import Chart as _Chart

    if isinstance(raw_output, dict):
        return raw_output
    if isinstance(raw_output, pd.DataFrame):
        return {"df": raw_output, "dataframe": raw_output}
    if isinstance(raw_output, _Chart):
        # Serialise the Chart to a plot_spec and route it to the graph_output
        # port so it can be wired directly to the Chart Renderer node.
        spec = raw_output.to_spec(node_id=instance.node_id)
        return {"graph_output": spec}
    return {"result": raw_output}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _coerce_param(ui_component: Any, raw: Any) -> Any:
    """Convert a stored string property value to the correct Python type."""
    from .ml_app.ui_components import (
        Slider, Toggle, Dropdown, FeatureSelect, TextInput,
        ColorPicker, PalettePicker, SpinBox,
    )

    if raw is None:
        return _default_for(ui_component)

    if isinstance(ui_component, Slider):
        try:
            val = float(raw)
            # Return int when step >= 1 and value is whole
            if ui_component.step >= 1 and val == int(val):
                return int(val)
            return val
        except (ValueError, TypeError):
            return ui_component.default

    if isinstance(ui_component, SpinBox):
        try:
            return int(round(float(raw)))
        except (ValueError, TypeError):
            return ui_component.default

    if isinstance(ui_component, Toggle):
        if isinstance(raw, bool):
            return raw
        return str(raw).lower() in ("true", "1", "yes")

    if isinstance(ui_component, PalettePicker):
        # Stored value is a spec JSON: {"hue_start": ..., "hue_end": ..., "num_colors": ..., "brightness": ...}
        # Generate the actual color list from the spec.
        return _palette_colors_from_spec(raw, ui_component)

    if isinstance(ui_component, (Dropdown, FeatureSelect, TextInput, ColorPicker)):
        return str(raw)

    return raw


def _default_for(ui_component: Any) -> Any:
    from .ml_app.ui_components import (
        Slider, Toggle, Dropdown, FeatureSelect, TextInput,
        ColorPicker, PalettePicker, SpinBox,
    )
    if isinstance(ui_component, Slider):
        return ui_component.default
    if isinstance(ui_component, SpinBox):
        return ui_component.default
    if isinstance(ui_component, Toggle):
        return ui_component.default
    if isinstance(ui_component, Dropdown):
        return ui_component.default or (ui_component.options[0] if ui_component.options else "")
    if isinstance(ui_component, (FeatureSelect, TextInput, ColorPicker)):
        return ui_component.default
    if isinstance(ui_component, PalettePicker):
        return _palette_colors_from_spec("", ui_component)
    return None


def _palette_colors_from_spec(raw: Any, spec: Any) -> list:
    """Generate a list of hex color strings from a stored palette spec JSON.

    The stored value is a JSON dict produced by PaintedSpectrumPalette.get_value():
        {"hue_start": 180.0, "hue_end": 300.0, "num_colors": 6, "brightness": 0.9}

    Falls back to the PalettePicker spec defaults when the stored value is empty
    or unparseable.
    """
    d: dict = {}
    if raw:
        try:
            d = json.loads(raw)
        except Exception:
            d = {}

    h0 = float(d.get("hue_start", spec.hue_start))
    h1 = float(d.get("hue_end", spec.hue_end))
    n = int(d.get("num_colors", spec.num_colors))
    brightness = float(d.get("brightness", spec.brightness))
    n = max(1, min(20, n))

    import colorsys
    colors = []
    for i in range(n):
        t = i / max(1, n - 1) if n > 1 else 0.5
        hue = ((h0 + t * (h1 - h0)) % 360) / 360.0
        sat = 0.75 * (0.6 + 0.4 * brightness)
        sat = min(1.0, sat)
        r, g, b = colorsys.hsv_to_rgb(hue, sat, brightness)
        colors.append("#{:02x}{:02x}{:02x}".format(int(r * 255), int(g * 255), int(b * 255)))
    return colors


# ---------------------------------------------------------------------------
# High-level engine class (used by UI layer)
# ---------------------------------------------------------------------------

class CustomNodeEngine:
    """
    Stateless helper that the UI layer calls after code is saved.

    Usage (from NodeGraphicsItem):
        result = CustomNodeEngine.parse_and_apply(instance)
        if result.success:
            instance.refresh_editors()
        else:
            show_error(result.error)
    """

    @staticmethod
    def parse_and_apply(instance: NodeInstance) -> ParseResult:
        """Parse the code stored in instance.properties["code"] and write metadata back."""
        code = instance.properties.get("code", "")
        result = parse_node_script(code)
        if result.success:
            apply_to_instance(instance, result)
        return result
