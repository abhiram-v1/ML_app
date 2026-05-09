"""
ml_app  —  FlowLabML user scripting library
====================================================
Users import from this package inside their custom node scripts.

Quick start
-----------
    from ml_app import node, Slider, Toggle, Dropdown, FeatureSelect, TextInput, ColorPicker, PalettePicker

    @node(name="Scale Columns", category="Preprocessing")
    def scale_columns(
        df,
        method: Dropdown(options=["standard", "minmax", "robust"], default="standard"),
        target_column: FeatureSelect(),
        scale_factor: Slider(min=0.1, max=10.0, default=1.0),
    ):
        from sklearn.preprocessing import StandardScaler
        scaler = StandardScaler()
        df[target_column] = scaler.fit_transform(df[[target_column]])
        return df

Node inputs
-----------
Parameters typed with a plain Python type (or no annotation, or ``df``) are
treated as graph *input ports* and receive data wired from upstream nodes.

Parameters annotated with a UI component (Slider, Dropdown, …) are rendered
as interactive controls on the node panel and receive their value from the UI.

Return value
------------
• A single DataFrame → forwarded on the ``df`` output port.
• A dict  → each key becomes a named output port.
• Anything else → forwarded on the ``result`` output port.
"""

from .ui_components import (
    Slider,
    Toggle,
    Dropdown,
    FeatureSelect,
    TextInput,
    ColorPicker,
    PalettePicker,
    SpinBox,
    is_ui_component,
)
from .decorator import node, NODE_METADATA_ATTR
from .pipeline_api import new_pipeline, PipelineBlueprint
from .chart import Chart, color_scale

__all__ = [
    # Decorator
    "node",
    "NODE_METADATA_ATTR",
    # UI controls
    "Slider",
    "Toggle",
    "Dropdown",
    "FeatureSelect",
    "TextInput",
    "ColorPicker",
    "PalettePicker",
    "SpinBox",
    "is_ui_component",
    # Chart canvas API
    "Chart",
    "color_scale",
    # Pipeline builder
    "new_pipeline",
    "PipelineBlueprint",
]
