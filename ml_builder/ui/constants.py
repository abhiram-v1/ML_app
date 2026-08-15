"""Shared constants for UI interactions."""

NODE_MIME_TYPE = "application/x-ml-app-node"
DATASET_MIME_TYPE = "application/x-ml-app-dataset"
MODEL_MIME_TYPE = "application/x-ml-app-model"
CHART_MIME_TYPE = "application/x-ml-app-saved-chart"
COLUMN_MIME_TYPE = "application/x-ml-app-column"

# Category accent colours — keep in sync with NodeGraphicsItem._node_accent
# in node_editor.py so palette entries match node colours on the canvas.
CATEGORY_COLORS = {
    "Data":                  "#29b6f6",
    "Processing":            "#9ccc65",
    "Models":                "#ffca28",
    "Model Tuning":          "#ffb74d",
    "Architecture":          "#ff7043",
    "Activation":            "#f06292",
    "Init & Regularization": "#ba68c8",
    "Training":              "#ef5350",
    "Evaluation":            "#26c6da",
    "Visualization":         "#42a5f5",
    "Outputs":               "#ab47bc",
    "Logic":                 "#7986cb",
    "Variables":             "#4db6ac",
    "Debugging":             "#ff5252",
    "Error Handling":        "#ff6e40",
    "Custom":                "#ffd54f",
}
DEFAULT_CATEGORY_COLOR = "#2196f3"

