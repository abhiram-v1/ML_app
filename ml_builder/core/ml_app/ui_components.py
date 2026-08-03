"""
ml_app.ui_components
--------------------
Declarative UI control descriptors used inside @node parameter definitions.

Usage in user scripts:
    from ml_app import node, Slider, Toggle, Dropdown, FeatureSelect, TextInput

    @node(name="My Node", category="Custom")
    def my_node(df, learning_rate: Slider(min=0.001, max=1.0, default=0.1),
                method: Dropdown(options=["a","b"], default="a"),
                target: FeatureSelect()):
        ...
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, List, Optional


@dataclass
class Slider:
    """A numeric range slider rendered in the node UI."""
    min: float = 0.0
    max: float = 1.0
    step: float = 0.01
    default: float = 0.5
    label: Optional[str] = None
    decimals: int = 2

    # Internal discriminator used by the engine
    _ui_type: str = field(default="slider", init=False, repr=False)

    def to_dict(self, name: str) -> dict:
        return {
            "name": name,
            "type": "slider",
            "label": self.label or _to_label(name),
            "min": self.min,
            "max": self.max,
            "step": self.step,
            "default": self.default,
            "decimals": self.decimals,
        }


@dataclass
class Toggle:
    """A boolean checkbox/toggle rendered in the node UI."""
    default: bool = False
    label: Optional[str] = None

    _ui_type: str = field(default="checkbox", init=False, repr=False)

    def to_dict(self, name: str) -> dict:
        return {
            "name": name,
            "type": "checkbox",
            "label": self.label or _to_label(name),
            "default": self.default,
        }


@dataclass
class Dropdown:
    """A fixed-choice dropdown rendered in the node UI."""
    options: List[str] = field(default_factory=list)
    default: str = ""
    label: Optional[str] = None

    _ui_type: str = field(default="dropdown", init=False, repr=False)

    def to_dict(self, name: str) -> dict:
        default = self.default or (self.options[0] if self.options else "")
        return {
            "name": name,
            "type": "dropdown",
            "label": self.label or _to_label(name),
            "options": self.options,
            "default": default,
        }


@dataclass
class FeatureSelect:
    """A column/feature selector populated from the connected DataFrame."""
    default: str = ""
    label: Optional[str] = None
    multi: bool = False

    _ui_type: str = field(default="feature_select", init=False, repr=False)

    def to_dict(self, name: str) -> dict:
        return {
            "name": name,
            "type": "feature_select" if not self.multi else "multi_feature_select",
            "label": self.label or _to_label(name),
            "default": self.default,
        }


@dataclass
class TextInput:
    """A free-form text input rendered in the node UI."""
    default: str = ""
    label: Optional[str] = None
    placeholder: str = ""

    _ui_type: str = field(default="text", init=False, repr=False)

    def to_dict(self, name: str) -> dict:
        return {
            "name": name,
            "type": "text",
            "label": self.label or _to_label(name),
            "default": self.default,
            "placeholder": self.placeholder,
        }


@dataclass
class ColorPicker:
    """A color swatch picker rendered in the node UI (opens the modern HSV picker).

    The parameter receives a hex color string (e.g. ``"#e74c3c"``) at runtime.

    Example::

        @node(name="Highlight Rows", category="Custom")
        def highlight(df, color: ColorPicker(default="#3498db")):
            import pandas as pd
            return df.style.highlight_max(color=color)
    """
    default: str = "#3498db"
    label: Optional[str] = None

    _ui_type: str = field(default="color_picker", init=False, repr=False)

    def to_dict(self, name: str) -> dict:
        return {
            "name": name,
            "type": "color_picker",
            "label": self.label or _to_label(name),
            "default": self.default,
        }


@dataclass
class PalettePicker:
    """A spectrum palette picker rendered in the node UI.

    Opens the Spectrum Palette Dialog where the user drags two handles to define
    a hue range.  The parameter receives a **list of hex color strings** at
    runtime (e.g. ``["#6bcadb", "#3a7fb5", "#2040a0"]``).

    Parameters
    ----------
    num_colors:
        Default number of colors to generate (2–20).
    hue_start:
        Default starting hue in degrees (0–360).
    hue_end:
        Default ending hue in degrees (0–360).
    brightness:
        Default brightness / value component (0.0–1.0).

    Example::

        @node(name="Colorful Plot", category="Custom")
        def colorful_plot(df, palette: PalettePicker(num_colors=5, hue_start=180, hue_end=300)):
            # palette → ["#6bcadb", "#3a7fb5", "#2040a0", ...]
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots()
            for i, col in enumerate(df.columns[:len(palette)]):
                ax.plot(df[col], color=palette[i])
            return fig
    """
    num_colors: int = 6
    hue_start: float = 180.0
    hue_end: float = 300.0
    brightness: float = 0.90
    label: Optional[str] = None

    _ui_type: str = field(default="palette_picker", init=False, repr=False)

    def to_dict(self, name: str) -> dict:
        import json as _json
        default_spec = _json.dumps({
            "hue_start": self.hue_start,
            "hue_end": self.hue_end,
            "num_colors": self.num_colors,
            "brightness": self.brightness,
        })
        return {
            "name": name,
            "type": "palette_picker",
            "label": self.label or _to_label(name),
            "num_colors": self.num_colors,
            "hue_start": self.hue_start,
            "hue_end": self.hue_end,
            "brightness": self.brightness,
            "default": default_spec,
        }


@dataclass
class SpinBox:
    """An integer spinner rendered in the node UI.

    Unlike :class:`Slider`, ``SpinBox`` is optimised for discrete integer
    values where a precise number matters more than a visual range.

    Example::

        @node(name="Top-N Filter", category="Custom")
        def top_n(df, n: SpinBox(min=1, max=500, default=10)):
            return df.head(n)
    """
    min: int = 0
    max: int = 100
    default: int = 10
    step: int = 1
    label: Optional[str] = None

    _ui_type: str = field(default="spinbox", init=False, repr=False)

    def to_dict(self, name: str) -> dict:
        return {
            "name": name,
            "type": "spinbox",
            "label": self.label or _to_label(name),
            "min": self.min,
            "max": self.max,
            "step": self.step,
            "default": self.default,
        }


# --- helpers ------------------------------------------------------------------

def _to_label(name: str) -> str:
    """Convert a snake_case param name to a Title Case label."""
    return name.replace("_", " ").title()


def is_ui_component(obj: Any) -> bool:
    """Return True if *obj* is one of the ml_app UI control descriptors."""
    return isinstance(obj, (Slider, Toggle, Dropdown, FeatureSelect, TextInput,
                            ColorPicker, PalettePicker, SpinBox))
