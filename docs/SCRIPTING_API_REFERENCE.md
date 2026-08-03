# Mielin — Scripting API Reference

This document covers everything you need to write custom node scripts in The app's **Scripting Tab**. It explains the full `ml_app` SDK: the `@node` decorator, every UI control, all visualisation helpers, the pipeline builder API, and the variable/model store. Read it top to bottom once, then use it as a reference.

---

## Table of Contents

1. [How the Scripting Tab Works](#1-how-the-scripting-tab-works)
2. [Getting Started — Minimal Node](#2-getting-started--minimal-node)
3. [The `@node` Decorator](#3-the-node-decorator)
4. [Input Ports — Receiving Data from the Graph](#4-input-ports--receiving-data-from-the-graph)
5. [UI Controls — Interactive Parameters](#5-ui-controls--interactive-parameters)
   - [Slider](#51-slider)
   - [SpinBox](#52-spinbox)
   - [Toggle](#53-toggle)
   - [Dropdown](#54-dropdown)
   - [FeatureSelect](#55-featureselect)
   - [TextInput](#56-textinput)
   - [ColorPicker](#57-colorpicker)
   - [PalettePicker](#58-palettepicker)
6. [Return Values — Output Ports](#6-return-values--output-ports)
7. [Node Header Colour](#7-node-header-colour)
8. [Visualisation — `Chart` Layer Methods](#8-visualisation--chart-layer-methods)
9. [Canvas Chart — `Chart` and `Panel`](#9-canvas-chart--chart-and-panel)
   - [Chart constructor](#91-chart-constructor)
   - [Layer methods](#92-layer-methods)
   - [Config methods](#93-config-methods)
   - [Subplot grids](#94-subplot-grids)
   - [Wiring to the Chart Renderer](#95-wiring-to-the-chart-renderer)
   - [Complete Chart examples](#96-complete-chart-examples)
   - [Color Utilities — `color_scale()`](#97-color-utilities--color_scale)
10. [Variable Store — Sharing Data Between Nodes](#10-variable-store--sharing-data-between-nodes)
11. [Model Store — Saving and Loading Models](#11-model-store--saving-and-loading-models)
12. [Pipeline Builder API — Creating Tabs from Code](#12-pipeline-builder-api--creating-tabs-from-code)
13. [Allowed Imports](#13-allowed-imports)
14. [Complete Examples](#14-complete-examples)
15. [Node Type Names Reference](#15-node-type-names-reference)
16. [Common Mistakes and Fixes](#16-common-mistakes-and-fixes)

---

## 1. How the Scripting Tab Works

The app's Scripting Tab is an in-app Python editor. When you open it (via double-clicking a **Custom Node** on the canvas, or via **Window → New Script**), you write Python code that the engine parses and executes.

### Two modes of operation

| Mode | What you write | What happens on Run |
|------|---------------|---------------------|
| **Node mode** | A function decorated with `@node` | The custom node on the canvas is updated with new ports, parameters, and logic |
| **Pipeline Builder mode** | A standalone script calling `new_pipeline()` | A brand-new pipeline tab is created with nodes and connections already placed |

### The parse/run cycle

```
You type code
     │
     ▼ (700 ms after last keystroke)
Auto-parse  ──→  Console shows ✓ or ✗  (no changes committed)
     │
     ▼ (you press ▶ Run)
Full parse + commit
     │
     ├─ @node script ──→ Updates the linked node on the canvas
     └─ pipeline script ─→ Creates a new pipeline tab
```

Auto-parse catches syntax and logic errors in real time without touching the canvas. **Run** commits the code.

### Toolbar controls

| Control | Action |
|---------|--------|
| **▶ Run** | Parse, commit to node, navigate to pipeline |
| **Color swatch button** | Left-click: 10-colour preset palette; Right-click: full colour dialog |
| **⊞ Snippets** | Insert ready-made code snippets for charts, pipeline builder, UI controls |

---

## 2. Getting Started — Minimal Node

The smallest valid script:

```python
from ml_app import node

@node(name="Pass Through", category="Custom")
def pass_through(df):
    return df
```

Paste this into the Scripting Tab, press **▶ Run**. The linked Custom Node on the canvas now:
- Has a `df` input port (type: `dataframe`)
- Has a `df` output port and a `result` output port
- Shows "Pass Through" as its name

---

## 3. The `@node` Decorator

```python
@node(
    name        = "Display Name",   # required — shown on the node card
    category    = "Custom",         # palette category (default: "Custom")
    description = "Tooltip text.",  # optional — shown as a tooltip
    color       = "#3498db",        # optional — hex colour for the node header
    inputs      = [...],            # optional — override auto-detected ports
    outputs     = [...],            # optional — override auto-detected ports
)
def my_function(df, ...):
    ...
```

### Parameters

| Parameter | Type | Default | Purpose |
|-----------|------|---------|---------|
| `name` | `str` | — | Display name on the node card. Required. |
| `category` | `str` | `"Custom"` | Groups the node in the palette. Use any string. |
| `description` | `str` | `""` | Tooltip text. Falls back to the function's docstring. |
| `color` | `str` | `""` | Hex colour for the node header (e.g. `"#e74c3c"`). Empty = default gold. |
| `inputs` | `list[dict]` | auto | Override the auto-detected input port list. Each item: `{"name": str, "type": str}`. |
| `outputs` | `list[dict]` | auto | Override the auto-detected output port list. Each item: `{"name": str, "type": str}`. |

### Auto-detection rules

You almost never need to set `inputs` or `outputs` manually. The decorator reads the function signature:

- **Parameters with no annotation** (or annotated with something other than a UI control) → become **input ports**.
- **Parameters annotated with a UI control** (`Slider(...)`, `Toggle(...)`, etc.) → become **interactive controls** on the node panel, not wired ports.
- The **return type annotation** is not used. Default outputs are `df` (dataframe) and `result` (any).

### Port type hints from parameter names

The engine guesses port types from the parameter name automatically:

| Parameter names | Port type |
|----------------|-----------|
| `df`, `dataframe`, `data`, `train`, `test`, `train_df`, `test_df`, `X`, `X_train`, `X_test` | `dataframe` |
| `model`, `estimator`, `classifier`, `regressor` | `model` |
| anything else | `any` |

```python
@node(name="Example", category="Custom")
def example(df, model, confidence_threshold):
    # df         → input port, type: dataframe
    # model      → input port, type: model
    # confidence_threshold → input port, type: any
    ...
```

---

## 4. Input Ports — Receiving Data from the Graph

Parameters with no UI-control annotation receive the data wired from upstream nodes.

```python
from ml_app import node

@node(name="Merge Results", category="Custom")
def merge(df, predictions):
    # df          → receives a DataFrame from the wired upstream node
    # predictions → receives whatever the upstream node outputs on its 'predictions' port
    df["predicted"] = predictions
    return df
```

### Multiple inputs

You can have as many input parameters as you need:

```python
@node(name="Join Two", category="Custom")
def join_two(df, df2):
    import pandas as pd
    return pd.concat([df, df2], ignore_index=True)
```

### Overriding port definitions

If you need explicit control over port names and types:

```python
@node(
    name="Custom Ports",
    category="Custom",
    inputs=[
        {"name": "train_data", "type": "dataframe"},
        {"name": "labels",     "type": "any"},
    ],
    outputs=[
        {"name": "model",      "type": "model"},
        {"name": "accuracy",   "type": "any"},
    ],
)
def custom_ports(train_data, labels):
    from sklearn.ensemble import RandomForestClassifier
    clf = RandomForestClassifier()
    clf.fit(train_data, labels)
    return {"model": clf, "accuracy": clf.score(train_data, labels)}
```

---

## 5. UI Controls — Interactive Parameters

UI controls are **type annotations** on function parameters. They render as interactive widgets on the node's property panel and the user can adjust them without re-running the script.

**Import all the controls you need at the top:**

```python
from ml_app import node, Slider, SpinBox, Toggle, Dropdown, FeatureSelect, TextInput, ColorPicker, PalettePicker
```

---

### 5.1 `Slider`

A continuous numeric range slider. Best for floats and rates.

```python
Slider(
    min      = 0.0,    # minimum value
    max      = 1.0,    # maximum value
    step     = 0.01,   # increment per tick
    default  = 0.5,    # starting value
    label    = None,   # custom label (defaults to Title Cased param name)
    decimals = 2,      # decimal places shown in the UI
)
```

**Runtime type:** `float` (becomes `int` when `step >= 1` and the value is a whole number)

```python
@node(name="Scale Features", category="Preprocessing")
def scale_features(df, factor: Slider(min=0.1, max=10.0, default=1.0, step=0.1)):
    numeric = df.select_dtypes(include="number")
    df[numeric.columns] = numeric * factor
    return df
```

---

### 5.2 `SpinBox`

An integer spinner. Use this instead of `Slider` when you need an **exact integer** (e.g. number of clusters, top-N rows, random seed).

```python
SpinBox(
    min     = 0,    # minimum integer
    max     = 100,  # maximum integer
    default = 10,   # starting value
    step    = 1,    # increment per arrow click
    label   = None, # custom label
)
```

**Runtime type:** `int`

```python
@node(name="Top N Rows", category="Custom")
def top_n(df, n: SpinBox(min=1, max=10000, default=100)):
    return df.head(n)
```

```python
@node(name="K-Means", category="Clustering")
def kmeans(df, k: SpinBox(min=2, max=50, default=3), seed: SpinBox(min=0, max=9999, default=42)):
    from sklearn.cluster import KMeans
    model = KMeans(n_clusters=k, random_state=seed)
    df["cluster"] = model.fit_predict(df.select_dtypes(include="number"))
    return df
```

---

### 5.3 `Toggle`

A boolean checkbox.

```python
Toggle(
    default = False,   # True = checked on
    label   = None,
)
```

**Runtime type:** `bool`

```python
@node(name="Drop NaN", category="Cleaning")
def drop_nan(df, drop: Toggle(default=True, label="Drop missing values")):
    return df.dropna() if drop else df
```

---

### 5.4 `Dropdown`

A fixed-choice dropdown menu.

```python
Dropdown(
    options = ["choice_a", "choice_b"],  # list of string options
    default = "choice_a",                # starting selection (defaults to first if empty)
    label   = None,
)
```

**Runtime type:** `str`

```python
@node(name="Scaler", category="Preprocessing")
def scaler(df, method: Dropdown(options=["standard", "minmax", "robust"], default="standard")):
    from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
    scalers = {"standard": StandardScaler, "minmax": MinMaxScaler, "robust": RobustScaler}
    sc = scalers[method]()
    num = df.select_dtypes(include="number").columns
    df[num] = sc.fit_transform(df[num])
    return df
```

---

### 5.5 `FeatureSelect`

A column selector whose options are populated from the connected upstream DataFrame. Useful when you need the user to pick a column at runtime.

```python
FeatureSelect(
    default = "",     # pre-selected column name (can be empty)
    label   = None,
    multi   = False,  # set True to allow selecting multiple columns
)
```

**Runtime type:** `str` (single selection) or `str` (comma-separated list like `"age,salary,score"`, multi selection)

```python
@node(name="Filter by Column", category="Custom")
def filter_col(df, target: FeatureSelect(label="Target Column")):
    return df[[target]].dropna()
```

```python
@node(name="Select Columns", category="Custom")
def select_cols(df, columns: FeatureSelect(multi=True, label="Columns to Keep")):
    # columns is a comma-separated string like "age,salary,score"
    cols = [c.strip() for c in columns.split(",") if c.strip()]
    return df[cols] if cols else df
```

---

### 5.6 `TextInput`

A free-form single-line text field.

```python
TextInput(
    default     = "",         # initial text
    label       = None,
    placeholder = "",         # greyed-out hint when empty
)
```

**Runtime type:** `str`

```python
@node(name="Rename Column", category="Custom")
def rename_col(df,
               old_name: FeatureSelect(label="Column to rename"),
               new_name: TextInput(placeholder="new column name")):
    return df.rename(columns={old_name: new_name})
```

---

### 5.7 `ColorPicker`

A single-colour swatch that lets the user pick one hex colour at runtime. Clicking the swatch opens the **modern HSV colour dialog** — a custom colour wheel with a hue strip, saturation/value map, RGB spinners, hex input, and preset swatches.

Use `ColorPicker` when your node needs **one colour** (e.g. a highlight colour, a line colour, a background tint).

```python
ColorPicker(
    default = "#3498db",  # initial colour as a hex string
    label   = None,       # custom label (defaults to Title Cased param name)
)
```

**Runtime type:** `str` — a hex colour string like `"#e74c3c"`

**Dialog:** Custom modern HSV picker (hue wheel + saturation/value map + hex + RGB inputs + presets)

```python
@node(name="Flag Outliers", category="Custom")
def flag_outliers(df,
                  column:     FeatureSelect(),
                  flag_color: ColorPicker(default="#e74c3c", label="Flag Colour")):
    """Adds a _flag column with the chosen colour for rows above the 95th percentile."""
    threshold = df[column].quantile(0.95)
    df["_flag"] = df[column].apply(lambda v: flag_color if v > threshold else "")
    return df
```

```python
@node(name="Highlight Max", category="Custom")
def highlight_max(df,
                  column: FeatureSelect(label="Column"),
                  color:  ColorPicker(default="#27ae60", label="Highlight Color")):
    """Marks the maximum value row with a chosen colour."""
    df["_highlight"] = ""
    df.loc[df[column].idxmax(), "_highlight"] = color
    return df
```

---

### 5.8 `PalettePicker`

A multi-colour palette picker that lets the user define a **spectrum of colours** by dragging two handles across a hue bar. Clicking the swatch opens the **Spectrum Palette Dialog** — the same dialog used by box plots and other visualisation nodes.

Use `PalettePicker` when your node needs **a list of colours** (e.g. one per column, one per category, one per chart series).

```python
PalettePicker(
    num_colors = 6,      # default number of colours to generate (2–20)
    hue_start  = 180.0,  # default starting hue in degrees (0–360)
    hue_end    = 300.0,  # default ending hue in degrees (0–360)
    brightness = 0.90,   # default brightness / HSV value (0.0–1.0)
    label      = None,   # custom label
)
```

**Runtime type:** `list[str]` — a list of hex colour strings, e.g. `["#6bcadb", "#3a7fb5", "#2040a0"]`

**Dialog:** Spectrum Palette Dialog — interactive hue-range bar with two draggable handles, brightness slider, colour-count spinner, preset palette buttons (Cool, Warm, Rainbow, Forest, Sunset, Violet, Citrus, Bloom), and a live swatch preview row.

**Node panel display:** A mini gradient bar showing the hue range, with a row of individual colour swatches below it.

#### Basic example

```python
from ml_app import node, PalettePicker

@node(name="Series Colors", category="Custom")
def series_colors(df, palette: PalettePicker(num_colors=5, hue_start=180, hue_end=300)):
    # palette → ["#6bcadb", "#3a7fb5", "#2040a0", "#1a2870", "#0e1440"]
    for i, col in enumerate(df.select_dtypes("number").columns[:len(palette)]):
        print(f"{col} → {palette[i]}")
    return df
```

#### Using the palette with matplotlib

```python
from ml_app import node, PalettePicker

@node(name="Palette Line Plot", category="Custom")
def palette_line_plot(df, palette: PalettePicker(num_colors=6, hue_start=0, hue_end=240)):
    import matplotlib.pyplot as plt
    numeric_cols = df.select_dtypes("number").columns.tolist()
    fig, ax = plt.subplots(figsize=(8, 4))
    for i, col in enumerate(numeric_cols[:len(palette)]):
        ax.plot(df[col], color=palette[i], label=col, linewidth=2)
    ax.legend()
    ax.set_title("Palette Line Plot")
    return {"df": df, "result": fig}
```

#### Combining with ColorPicker

```python
from ml_app import node, ColorPicker, PalettePicker

@node(name="Annotated Chart", category="Custom")
def annotated_chart(
    df,
    series_palette:  PalettePicker(num_colors=4, hue_start=200, hue_end=320, label="Series Colors"),
    highlight_color: ColorPicker(default="#e74c3c", label="Highlight Color"),
):
    """
    series_palette  → list of hex strings, one per series
    highlight_color → single hex string for annotations
    """
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots()
    cols = df.select_dtypes("number").columns.tolist()
    for i, col in enumerate(cols[:len(series_palette)]):
        ax.plot(df[col], color=series_palette[i], label=col)
    # Mark overall maximum with the highlight colour
    max_col = df[cols].max().idxmax()
    ax.axhline(df[max_col].max(), color=highlight_color, linestyle="--", label="max")
    ax.legend()
    return {"df": df, "result": fig}
```

#### Preset hue ranges reference

| Preset name | `hue_start` | `hue_end` | Character |
|-------------|-------------|-----------|-----------|
| Cool        | 180         | 270       | Blues and cyans |
| Warm        | 0           | 60        | Reds, oranges, yellows |
| Rainbow     | 0           | 330       | Full spectrum |
| Forest      | 90          | 160       | Greens |
| Sunset      | 340         | 60        | Pinks, reds, oranges |
| Violet      | 250         | 310       | Purples and magentas |
| Citrus      | 30          | 80        | Oranges and yellows |
| Bloom       | 300         | 360       | Magentas to reds |

#### Notes

- The palette is **lazily generated**: the colour list is computed from the saved hue range when the node runs. If the user has not opened the dialog yet, the default spec (`hue_start`, `hue_end`, `num_colors`, `brightness`) is used.
- The list length always matches `num_colors` as set in the dialog (not the default). Guard against mismatches with `palette[:len(cols)]` or `zip(cols, palette)`.
- Colours are returned in hue order from `hue_start` to `hue_end`. Wrap-around (e.g. 340 → 60) is handled correctly.

---

### Colour controls at a glance

| Control | Returns | Dialog | Best for |
|---------|---------|--------|----------|
| `ColorPicker` | `str` — single hex | Custom HSV wheel | One colour (highlight, tint, line) |
| `PalettePicker` | `list[str]` — hex list | Spectrum range picker | Multiple colours (series, categories) |

---

### Mixing all controls — full example

```python
from ml_app import node, Slider, SpinBox, Toggle, Dropdown, FeatureSelect, TextInput, ColorPicker, PalettePicker

@node(name="Full Demo", category="Custom", color="#9b59b6")
def full_demo(
    df,
    alpha:       Slider(min=0.0, max=1.0, default=0.5, label="Alpha"),
    n_bins:      SpinBox(min=2, max=100, default=10),
    use_log:     Toggle(default=False, label="Log Scale"),
    method:      Dropdown(options=["pearson", "spearman", "kendall"], default="pearson"),
    target_col:  FeatureSelect(label="Target"),
    output_name: TextInput(default="score", placeholder="output column"),
    hi_color:    ColorPicker(default="#2ecc71"),
    palette:     PalettePicker(num_colors=5, hue_start=180, hue_end=300),
):
    """Demonstrates every UI control type."""
    print(f"alpha={alpha}, n_bins={n_bins}, use_log={use_log}")
    print(f"method={method}, target_col={target_col}")
    print(f"output_name={output_name}, hi_color={hi_color}")
    print(f"palette={palette}")   # ["#6bcadb", "#3a7fb5", ...]
    return df
```

---

## 6. Return Values — Output Ports

The engine converts whatever your function returns into a dict of named output ports.

| Return value | What gets wired |
|-------------|-----------------|
| A `DataFrame` | `df` port (type: `dataframe`) |
| A `dict` | Each key becomes a named output port |
| A `Chart` object | `graph_output` port (type: `plot_spec`) — wire to Chart Renderer |
| Anything else | `result` port (type: `any`) |

### Returning a DataFrame (most common)

```python
@node(name="Drop Nulls", category="Cleaning")
def drop_nulls(df):
    return df.dropna()   # → wired on the "df" output port
```

### Returning a dict (multiple outputs)

```python
@node(name="Split by Label", category="Custom")
def split_by_label(df, label_col: FeatureSelect()):
    pos = df[df[label_col] == 1]
    neg = df[df[label_col] == 0]
    return {
        "positives": pos,   # → "positives" output port
        "negatives": neg,   # → "negatives" output port
        "count":     len(df),  # → "count" output port
    }
```

### Returning a model

```python
@node(
    name    = "Train RF",
    category= "Models",
    outputs = [{"name": "model", "type": "model"}, {"name": "accuracy", "type": "any"}],
)
def train_rf(df, target: FeatureSelect(), n_trees: SpinBox(min=10, max=500, default=100)):
    from sklearn.ensemble import RandomForestClassifier
    X = df.drop(columns=[target])
    y = df[target]
    clf = RandomForestClassifier(n_estimators=n_trees, random_state=42)
    clf.fit(X, y)
    return {"model": clf, "accuracy": float(clf.score(X, y))}
```

---

## 7. Node Header Colour

Set `color` in `@node` to give your custom node a distinct header colour on the canvas. Use any valid CSS hex colour.

```python
@node(name="My Red Node",  category="Custom", color="#e74c3c")
@node(name="My Blue Node", category="Custom", color="#3498db")
@node(name="My Node",      category="Custom", color="#2ecc71")
```

You can also pick the colour interactively using the **colour swatch button** in the scripting tab toolbar **without touching the code** — the chosen colour is applied to the node header when you press Run.

The toolbar palette contains these presets:

| Swatch | Hex |
|--------|-----|
| Red | `#e74c3c` |
| Orange | `#e67e22` |
| Yellow | `#f1c40f` |
| Green | `#2ecc71` |
| Teal | `#1abc9c` |
| Blue | `#3498db` |
| Purple | `#9b59b6` |
| Pink | `#e91e63` |
| Cyan | `#00bcd4` |
| Gold (default) | `#d4af37` |

Right-click the swatch button to open a full colour picker dialog for any colour.

---

## 8. Visualisation — `Chart` Layer Methods

> **The old one-liner helpers (`scatter_plot`, `line_plot`, `histogram`, `bar_chart`, `heatmap`, `box_plot`, `pie_chart`) have been removed.**
> They were redundant with the `Chart` API (Section 9), which covers every plot type those helpers offered — plus subplots, mixed layers, annotations, and full Chart Renderer integration.

All visualisation is now done through the **`Chart`** object. See **[Section 9](#9-canvas-chart--chart-and-panel)** for the complete reference.

### Quick migration

| Old helper | `Chart` equivalent |
|---|---|
| `scatter_plot(df, x, y)` | `c.scatter(df[x], df[y])` |
| `line_plot(df, x, y)` | `c.line(df[x], df[y])` |
| `histogram(df, col, bins=30)` | `c.histogram(df[col], bins=30)` |
| `bar_chart(df, x, y)` | `c.bar(df[x], df[y])` |
| `heatmap(df)` | `c.heatmap(df.select_dtypes('number').corr())` |
| `box_plot(df, col)` | `c.box(df[col])` |
| `pie_chart(df, labels_col, vals_col)` | `c.pie(df[labels_col], df[vals_col])` |

---

## 9. Canvas Chart — `Chart` and `Panel`

The `Chart` class is a **full-featured canvas API** for building PyQtGraph visualisations directly in `@node` scripts. It gives you a clean fluent interface to layer exactly what you need — then the engine routes the result through the **Chart Renderer** node on the canvas.

### Quick start

```python
from ml_app import node, Chart

@node(name="Loss Curve", category="Visualization",
      outputs=[{"name": "graph_output", "type": "plot_spec"}])
def loss_curve(df):
    c = Chart(title="Training Loss", x_label="Epoch", y_label="Loss")
    c.line(df["epoch"], df["train_loss"], color="#e74c3c", label="Train")
    c.line(df["epoch"], df["val_loss"],   color="#3498db", style="dash", label="Val")
    c.hline(df["val_loss"].min(), color="#2ecc71", style="dot", label="Best Val")
    return c   # engine routes this to graph_output automatically
```

After pressing **▶ Run**, connect the `graph_output` port of your node to the **Chart Renderer** node on the canvas.

---

### 9.1 `Chart` constructor

```python
Chart(
    title   = "",       # overall title shown above the chart
    x_label = "",       # X-axis label (single-chart mode)
    y_label = "",       # Y-axis label (single-chart mode)
    grid    = True,     # show grid lines
    legend  = True,     # show legend
    aspect  = "auto",   # "auto" or "equal" (equal locks 1:1 aspect ratio)
    rows    = 1,        # number of subplot rows  (1 = single chart)
    cols    = 1,        # number of subplot columns (1 = single chart)
)
```

When `rows=1, cols=1` (the default), the chart is a single panel. All layer methods (`.line()`, `.scatter()`, etc.) can be called directly on the `Chart` object.

When `rows` or `cols` is greater than 1, the chart becomes a grid. Use `c.subplot(row, col)` to access each panel.

---

### 9.2 Layer methods

All layer methods are available on both `Chart` (single-chart shortcut) and `Panel` (an individual subplot cell). Every layer method returns `self` so calls can be chained.

#### `line` — continuous line

```python
c.line(
    x, y,
    color = "",       # hex string e.g. "#e74c3c". Empty = next auto-palette colour
    width = 2.0,      # line width in pixels
    label = "",       # legend entry
    style = "solid",  # "solid" | "dash" | "dot"
)
```

```python
c.line(df["epoch"], df["loss"],     color="#e74c3c", width=2.5, label="Train")
c.line(df["epoch"], df["val_loss"], color="#3498db", style="dash", label="Val")
```

---

#### `scatter` — scatter plot

```python
c.scatter(
    x, y,
    color  = "",        # hex string or empty for auto
    size   = 8.0,       # point diameter in pixels
    label  = "",
    symbol = "circle",  # "circle" | "square" | "triangle" | "diamond" | "cross"
)
```

```python
c.scatter(df["predicted"], df["actual"], color="#c586c0", size=6, label="Predictions")
```

---

#### `bar` — bar chart

```python
c.bar(
    categories, values,
    color      = "",    # hex string or empty for auto
    label      = "",
    width      = 0.7,   # bar width as fraction of slot (0.0–1.0)
    horizontal = False, # True = draw horizontal bars
)
```

`categories` can be strings (used as tick labels) or numbers. `values` is the bar height per category.

```python
c.bar(df["class"], df["count"], color="#569cd6", label="Samples per class")
c.bar(df["model"], df["f1"],    horizontal=True, color="#4ec9b0", label="F1 score")
```

---

#### `area` — filled band between two curves

```python
c.area(
    x, y_upper, y_lower,
    color = "",    # fill hex colour
    alpha = 0.3,   # fill opacity 0.0–1.0
    label = "",    # legend label (shown on the border line)
)
```

Use this to visualise confidence intervals, min/max envelopes, or uncertainty bands.

```python
c.area(df["t"], df["upper_ci"], df["lower_ci"],
       color="#3498db", alpha=0.25, label="95% CI")
c.line(df["t"], df["mean"], color="#3498db", width=2, label="Mean")
```

---

#### `hline` — horizontal reference line

```python
c.hline(
    y,
    color = "",      # hex or empty for auto
    style = "dash",  # "solid" | "dash" | "dot"
    label = "",      # text label drawn on the line
    width = 1.0,
)
```

```python
c.hline(0.5, color="#888888", style="dash",  label="Threshold")
c.hline(1.0, color="#2ecc71", style="dot",   label="Perfect score")
```

---

#### `vline` — vertical reference line

```python
c.vline(
    x,
    color = "",
    style = "dash",
    label = "",
    width = 1.0,
)
```

```python
c.vline(100, color="#e67e22", style="dash", label="Epoch 100")
c.vline(df["t"].iloc[-10], color="#f1c40f", label="Forecast start")
```

---

#### `text` — text annotation at a data-space position

```python
c.text(
    x, y, text,
    color  = "",       # hex or empty (uses theme text colour)
    size   = 11,       # font size in points
    anchor = (0, 1),   # (ax, ay) — (0, 1) = bottom-left aligned at (x, y)
)
```

```python
c.text(df["epoch"].max(), df["loss"].min(), "Best", color="#f1c40f", size=10)
```

---

#### `error_bar` — symmetric error bars

```python
c.error_bar(
    x, y, y_err,
    color    = "",
    label    = "",
    cap_size = 5.0,   # cap width in pixels
)
```

`y_err` is the symmetric half-width: each bar spans from `y - y_err` to `y + y_err`.

```python
c.error_bar(df["model"], df["mean_acc"], df["std_acc"],
            color="#4ec9b0", label="Accuracy ± σ")
```

---

#### `histogram` — distribution histogram

```python
c.histogram(
    data,
    bins  = 30,   # number of bins
    color = "",   # bar fill hex or empty for auto
    label = "",   # legend entry
)
```

`data` is any 1-D sequence (column, list, array). Bin edges and counts are computed automatically.

```python
c.histogram(df["age"], bins=20, color="#569cd6", label="Age distribution")
```

---

#### `box` — box-and-whisker plot

```python
c.box(
    data,
    label = "",   # x-axis tick label and legend entry
    color = "",   # box fill hex or empty for auto
)
```

Uses the standard 1.5 × IQR fence rule for whiskers. The white horizontal line is the median.

```python
c.box(df["salary"], label="Salary", color="#4ec9b0")
```

To show multiple boxes side-by-side, add multiple `.box()` calls or use a subplot grid:

```python
for grp in df["department"].unique():
    c.subplot(0, i).box(df[df["department"] == grp]["salary"], label=grp)
```

---

#### `heatmap` — 2-D colour-mapped grid

```python
c.heatmap(
    matrix,
    labels     = None,       # row/column labels (list of str)
    color_low  = "#4da6ff",  # colour for lowest value
    color_high = "#e74c3c",  # colour for highest value
    label      = "",
)
```

`matrix` can be a 2-D list, numpy array, or pandas DataFrame (`.values` is used automatically).

```python
corr = df.select_dtypes("number").corr()
c.heatmap(corr, labels=corr.columns.tolist(), label="Correlation")
```

---

#### `pie` — pie chart

```python
c.pie(
    labels, values,
    label = "",   # overall legend entry
)
```

`labels` and `values` must be the same length. Zero or negative values are skipped.

```python
counts = df["category"].value_counts()
c.pie(counts.index.tolist(), counts.tolist())
```

---

### 9.3 Config methods

These can be called on either `Chart` (single-chart mode) or `Panel` (per subplot). All return `self` for chaining.

| Method | Effect |
|--------|--------|
| `.title("My Title")` | Set the title shown above the chart or panel |
| `.x_label("Epoch")` | Set the X-axis label |
| `.y_label("Loss")` | Set the Y-axis label |
| `.grid(True)` | Show grid lines (default `True`) |
| `.legend(True)` | Show legend (default `True`) |
| `.x_range(0, 100)` | Lock the X-axis to a fixed range |
| `.y_range(0.0, 1.0)` | Lock the Y-axis to a fixed range |
| `.aspect("equal")` | Lock aspect ratio to 1:1 (`Chart` only, `"auto"` by default) |

Config methods and layer methods can be freely mixed in a chain:

```python
c.x_label("Epoch").y_label("Loss").y_range(0, 2) \
 .line(df["epoch"], df["loss"], color="#e74c3c") \
 .hline(0.5, style="dot")
```

---

### 9.4 Subplot grids

Create a subplot grid by setting `rows` and/or `cols` in the `Chart` constructor, then use `c.subplot(row, col)` to access each panel. `subplot()` returns a `Panel` object that has all the same layer and config methods as `Chart`.

```python
c = Chart(rows=2, cols=2, title="Dashboard")
```

```python
panel = c.subplot(
    row,             # zero-based row index
    col,             # zero-based column index
    title   = "",    # panel title (shown above this subplot only)
    x_label = "",
    y_label = "",
    grid    = True,
    legend  = True,
)
```

Calling `subplot(row, col)` again with the same coordinates returns the **same `Panel`** object — it does not reset any layers already added. Pass `title`, `x_label`, or `y_label` in the first call to configure them.

#### Subplot example

```python
from ml_app import node, Chart

@node(name="Training Dashboard", category="Visualization",
      outputs=[{"name": "graph_output", "type": "plot_spec"}])
def dashboard(df):
    c = Chart(rows=2, cols=2, title="Model Training Report")

    # Top-left: train vs val loss
    c.subplot(0, 0, title="Loss", x_label="Epoch", y_label="Loss") \
     .line(df["epoch"], df["train_loss"], color="#e74c3c", label="Train") \
     .line(df["epoch"], df["val_loss"],   color="#3498db", style="dash", label="Val")

    # Top-right: accuracy over epochs
    c.subplot(0, 1, title="Accuracy", x_label="Epoch", y_label="Acc") \
     .line(df["epoch"], df["train_acc"], color="#2ecc71", label="Train acc") \
     .hline(1.0, color="#888888", style="dot")

    # Bottom-left: residuals scatter
    c.subplot(1, 0, title="Residuals", x_label="Predicted", y_label="Residual") \
     .scatter(df["predicted"], df["residual"], color="#c586c0", size=5) \
     .hline(0, color="#e74c3c", style="dash")

    # Bottom-right: class distribution bar chart
    c.subplot(1, 1, title="Class Distribution") \
     .bar(df["label"], df["count"], color="#569cd6")

    return c
```

---

### 9.5 Wiring to the Chart Renderer

When a `@node` function returns a `Chart` object, the engine automatically:
1. Calls `chart.to_spec(node_id)` to produce a serialisable `plot_spec` dict with `"plot_type": "canvas"`.
2. Routes the spec to the **`graph_output`** output port of your node.

On the canvas, **draw a wire from `graph_output` to the Chart Renderer node's input port**. The chart appears in the renderer's tab.

```
[Your Custom Node]  ──graph_output──►  [Chart Renderer]
```

Always declare the output port explicitly in `@node` so the canvas knows to show it:

```python
@node(name="My Chart", category="Visualization",
      outputs=[{"name": "graph_output", "type": "plot_spec"}])
def my_chart(df):
    c = Chart(title="Chart", x_label="X", y_label="Y")
    c.line(df["x"], df["y"])
    return c   # ← returning a Chart routes it to graph_output automatically
```

> **Note:** If your node also needs to pass a DataFrame downstream, return a dict instead:
> ```python
> return {"df": df, "graph_output": c.to_spec(node_id="my_node")}
> ```
> In practice, most visualisation nodes return only the chart and wire data separately.

---

### 9.6 Complete Chart examples

#### Single chart — line + area + annotations

```python
from ml_app import node, Chart, Toggle, Slider

@node(name="Forecast Chart", category="Visualization",
      outputs=[{"name": "graph_output", "type": "plot_spec"}])
def forecast_chart(
    df,
    show_ci:    Toggle(default=True,  label="Show Confidence Interval"),
    line_width: Slider(min=1.0, max=5.0, default=2.0, step=0.5, label="Line Width"),
):
    c = Chart(title="Forecast with Uncertainty",
              x_label="Time Step", y_label="Value")

    if show_ci:
        c.area(df["t"], df["upper"], df["lower"],
               color="#3498db", alpha=0.2, label="95% CI")

    c.line(df["t"], df["actual"],   color="#e74c3c",  width=line_width, label="Actual")
    c.line(df["t"], df["forecast"], color="#3498db",  width=line_width,
           style="dash", label="Forecast")
    c.vline(float(df["t"].max()) - 10, color="#f1c40f", label="Forecast start")

    return c
```

#### 2×2 dashboard with mixed chart types

```python
from ml_app import node, Chart, FeatureSelect

@node(name="Feature Dashboard", category="Visualization",
      outputs=[{"name": "graph_output", "type": "plot_spec"}])
def feature_dashboard(df, target: FeatureSelect(label="Target Column")):
    numeric = df.select_dtypes("number").columns.tolist()
    others  = [col for col in numeric if col != target][:3]

    c = Chart(rows=2, cols=2, title=f"Feature Analysis — {target}")

    # Top-left: histogram of target (manual bins via bar)
    hist_vals, edges = np.histogram(df[target].dropna(), bins=25)
    centers = [(edges[i] + edges[i+1]) / 2 for i in range(len(hist_vals))]
    c.subplot(0, 0, title=f"Distribution of {target}", y_label="Count") \
     .bar(centers, hist_vals.tolist(), color="#4ec9b0")

    # Top-right: scatter of first other feature vs target
    if others:
        c.subplot(0, 1, title=f"{others[0]} vs {target}") \
         .scatter(df[others[0]], df[target], color="#c586c0", size=5)

    # Bottom-left: sorted values with mean reference line
    sorted_vals = df[target].sort_values().tolist()
    c.subplot(1, 0, title="Sorted Values", y_label=target) \
     .line(list(range(len(sorted_vals))), sorted_vals, color="#569cd6") \
     .hline(float(df[target].mean()), color="#e74c3c", style="dash", label="Mean")

    # Bottom-right: mean ± std error bars across top features
    if others:
        means = [float(df[col].mean()) for col in others]
        stds  = [float(df[col].std())  for col in others]
        c.subplot(1, 1, title="Feature Statistics") \
         .error_bar(list(range(len(others))), means, stds,
                    color="#ce9178", label="Mean ± σ")

    return c
```

#### Using PalettePicker with Chart

```python
from ml_app import node, Chart, PalettePicker, SpinBox

@node(name="Multi-Series Lines", category="Visualization",
      outputs=[{"name": "graph_output", "type": "plot_spec"}])
def multi_series(
    df,
    palette:   PalettePicker(num_colors=6, hue_start=180, hue_end=300, label="Line Colors"),
    max_lines: SpinBox(min=1, max=20, default=6, label="Max Lines"),
):
    numeric_cols = df.select_dtypes("number").columns.tolist()[:max_lines]
    x = list(range(len(df)))

    c = Chart(title="Multi-Series", x_label="Index", y_label="Value", legend=True)
    for i, col in enumerate(numeric_cols):
        color = palette[i] if i < len(palette) else ""
        c.line(x, df[col].tolist(), color=color, label=col)

    return c
```

---

### 9.7 Color Utilities — `color_scale()`

`color_scale()` generates a list of hex color strings that map a sequence of values onto a two-color gradient. It is the building block for **data-driven coloring** — the same ranking logic used internally by the *Sync Colors to Data* toggle on built-in chart nodes, but fully accessible in your own scripts.

```python
from ml_app import color_scale

colors = color_scale(values, low="#4da6ff", high="#e74c3c", mode="rank")
```

#### Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `values` | `list` / array-like | — | The data values to map. Must be numeric. Length determines the number of colors returned. |
| `low` | `str` | `"#4da6ff"` | Hex color assigned to the **lowest** end of the scale (cool / low intensity). |
| `high` | `str` | `"#e74c3c"` | Hex color assigned to the **highest** end of the scale (warm / high intensity). |
| `mode` | `str` | `"rank"` | How values are mapped to positions along the gradient. See table below. |

#### `mode` options

| Mode | Behaviour | When to use |
|------|-----------|-------------|
| `"rank"` | Values are **sorted by magnitude**; position along the gradient is determined by rank (1st lowest → `low`, Nth highest → `high`). Outliers don't distort the spread — every step in the palette is occupied. | Default. Best when you want even visual separation regardless of the actual data distribution. Equivalent to the built-in *Sync Colors to Data* toggle. |
| `"linear"` | Position along the gradient is proportional to the **actual magnitude** relative to `min(values)` / `max(values)`. A value halfway between min and max gets the midpoint color. | Best when the absolute distance between values matters visually — e.g., a column with values `[1, 50, 51, 99]` should show that 50 and 51 are close to each other, not equally spaced in the gradient. |

#### Return value

A `list[str]` of `N` hex color strings (e.g. `["#4da6ff", "#9a6fd9", "#e74c3c"]`), one per input value, **in the same order as the input**. Suitable for passing directly to any layer method's `color` argument or to `brushes` in custom PyQtGraph items.

#### Examples

**Rank mode — color box plot groups by median:**

```python
from ml_app import node, Chart, FeatureSelect, PalettePicker, color_scale

@node(name="Colored Box Plot", category="Visualisation", color="#2ecc71")
def colored_box_plot(
    df,
    group_col: FeatureSelect(),
    value_col: FeatureSelect(),
    low_color:  ColorPicker(default="#4da6ff", label="Low color"),
    high_color: ColorPicker(default="#e74c3c", label="High color"),
):
    groups = df[group_col].unique()
    medians = [df[df[group_col] == g][value_col].median() for g in groups]

    # rank mode: group with lowest median → low_color, highest → high_color
    colors = color_scale(medians, low=low_color, high=high_color, mode="rank")

    c = Chart(title=f"{value_col} by {group_col}", x_label=group_col, y_label=value_col)
    for g, color in zip(groups, colors):
        vals = df[df[group_col] == g][value_col].dropna().tolist()
        c.box(vals, label=str(g), color=color)

    return c
```

**Linear mode — bar chart where bar height and bar color both encode the same value:**

```python
from ml_app import node, Chart, color_scale

@node(name="Value-Colored Bars", category="Visualisation")
def value_colored_bars(df, value_col: FeatureSelect(), label_col: FeatureSelect()):
    labels = df[label_col].tolist()
    values = df[value_col].tolist()

    # linear: color proportional to magnitude, not rank
    colors = color_scale(values, low="#b3d9ff", high="#c0392b", mode="linear")

    c = Chart(title=value_col, x_label=label_col, y_label=value_col)
    for i, (label, val, color) in enumerate(zip(labels, values, colors)):
        c.bar([i], [val], color=color, label=label)

    return c
```

**Using `color_scale` with a histogram (manual bin coloring):**

```python
import numpy as np
from ml_app import node, Chart, FeatureSelect, color_scale

@node(name="Heat Histogram", category="Visualisation")
def heat_histogram(df, col: FeatureSelect(), bins: Slider(min=5, max=100, default=20)):
    data = df[col].dropna().to_numpy()
    counts, edges = np.histogram(data, bins=bins)
    centers = ((edges[:-1] + edges[1:]) / 2).tolist()

    # color each bar by its own count — high bars are warm, low bars are cool
    colors = color_scale(counts.tolist(), low="#4da6ff", high="#e74c3c", mode="rank")

    c = Chart(title=f"Distribution of {col}", x_label=col, y_label="Count")
    for x, h, w, color in zip(centers, counts, np.diff(edges), colors):
        c.bar([x], [float(h)], color=color)

    return c
```

> **Tip — combining with `PalettePicker`:** `color_scale()` always interpolates between two endpoint colors. If you want a multi-stop palette instead, use `PalettePicker` to let the user define the stops, then map values to indices manually with `palette[rank]`. The two approaches are complementary.

---

## 10. Variable Store — Sharing Data Between Nodes

Variables let you pass arbitrary values between nodes without using wire connections.

```python
# In one node — write a value
set_variable("best_k", 5)
set_variable("threshold", 0.87)

# In another node downstream — read it back
k = get_variable("best_k", default=3)
threshold = get_variable("threshold", default=0.5)
```

### Functions

```python
set_variable(name: str, value: Any) -> None
```
Stores `value` under `name`. Overwrites if already set.

```python
get_variable(name: str, default: Any = None) -> Any
```
Returns the stored value, or `default` if not found.

Both are available **without importing** — they are pre-injected into every script's namespace.

### Example — pass a metric from one node to another

```python
# Node 1: compute and store accuracy
@node(name="Train and Store", category="Custom")
def train_and_store(df, target: FeatureSelect()):
    from sklearn.ensemble import RandomForestClassifier
    X = df.drop(columns=[target])
    y = df[target]
    clf = RandomForestClassifier(random_state=42)
    clf.fit(X, y)
    acc = clf.score(X, y)
    set_variable("train_accuracy", acc)   # store for downstream nodes
    return {"model": clf, "df": df}

# Node 2: read the stored accuracy
@node(name="Report Accuracy", category="Custom")
def report(df):
    acc = get_variable("train_accuracy", default=0.0)
    print(f"Training accuracy was: {acc:.4f}")
    return df
```

---

## 11. Model Store — Saving and Loading Models

The model store persists trained models to disk so they survive across pipeline runs and can be loaded in separate pipelines.

```python
save_model(model: Any, name: str) -> None
load_model(name: str) -> Any | None
```

Both are pre-injected — no import needed.

### Example

```python
@node(name="Train and Save", category="Models")
def train_and_save(df,
                   target:    FeatureSelect(),
                   model_name: TextInput(default="my_model", placeholder="model name")):
    from sklearn.ensemble import RandomForestClassifier
    X, y = df.drop(columns=[target]), df[target]
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X, y)
    save_model(clf, model_name)     # persists to disk
    return {"model": clf, "df": df}

@node(name="Load and Predict", category="Models")
def load_and_predict(df,
                     model_name: TextInput(default="my_model"),
                     target_col: TextInput(default="prediction")):
    model = load_model(model_name)  # loads from disk
    if model is None:
        raise ValueError(f"Model '{model_name}' not found. Train it first.")
    df[target_col] = model.predict(df)
    return df
```

---

## 12. Pipeline Builder API — Creating Tabs from Code

The pipeline builder lets you write a script that **creates an entire pipeline tab** with nodes already placed and wired — programmatically. No `@node` decorator needed.

Use this for:
- Setting up a standard analysis template with one click
- Automating repetitive pipeline layouts
- Sharing pre-built workflows as scripts

### Workflow

```
1. Write a script using new_pipeline()
2. Press ▶ Run in the Scripting Tab
3. A new pipeline tab appears with your nodes and connections
```

### Core API

```python
from ml_app import new_pipeline

p = new_pipeline("Tab Name")        # create a blueprint

handle = p.add_node(                # add a node, returns a handle
    type_name,                      # node type (see Section 14)
    x = 0.0,                        # canvas x position
    y = 0.0,                        # canvas y position
    **properties,                   # node properties (all values become strings)
)

p.connect(                          # wire two nodes together
    source, "output_port_name",
    target, "input_port_name",
)

p.submit()                          # queue the blueprint; Run creates the tab
```

### Minimal example

```python
from ml_app import new_pipeline

p = new_pipeline("Quick Classification")

ds  = p.add_node("builtin_dataset", x=80,  y=200, builtin_dataset="iris")
spl = p.add_node("train_test_split", x=300, y=200)
clf = p.add_node("random_forest",    x=520, y=200)

p.connect(ds,  "dataframe",   spl, "dataframe")
p.connect(spl, "train",       clf, "train")
p.connect(spl, "test",        clf, "test")

p.submit()
```

Press **▶ Run** → a new tab "Quick Classification" appears with three nodes already connected.

### Full example — multi-step EDA pipeline

```python
from ml_app import new_pipeline

p = new_pipeline("EDA — Iris Dataset")

# Row 1: data loading and cleaning
ds      = p.add_node("builtin_dataset",    x=80,   y=200, builtin_dataset="iris")
cleaner = p.add_node("data_cleaner",       x=320,  y=200)
profiler= p.add_node("data_profiler",      x=560,  y=200)

# Row 2: preprocessing and model
split   = p.add_node("train_test_split",   x=320,  y=420)
scaler  = p.add_node("feature_scaling",    x=560,  y=420)
rf      = p.add_node("random_forest",      x=800,  y=420, n_estimators="150")

# Row 3: visualisation
scatter = p.add_node("scatter_plot",       x=320,  y=640)
corr    = p.add_node("correlation_heatmap",x=560,  y=640)
render  = p.add_node("render_plot",        x=800,  y=640)

# Wire data flow
p.connect(ds,      "dataframe",  cleaner, "dataframe")
p.connect(cleaner, "dataframe",  profiler,"dataframe")
p.connect(cleaner, "dataframe",  split,   "dataframe")
p.connect(split,   "train",      scaler,  "train")
p.connect(split,   "test",       scaler,  "test")
p.connect(scaler,  "train",      rf,      "train")
p.connect(scaler,  "test",       rf,      "test")

# Wire visualisation
p.connect(cleaner, "dataframe",  scatter, "dataframe")
p.connect(cleaner, "dataframe",  corr,    "dataframe")
p.connect(scatter, "plot_spec",  render,  "plot_spec")
p.connect(corr,    "plot_spec",  render,  "plot_spec")

p.submit()
```

### `add_node` properties

Node properties are passed as keyword arguments and are stored as strings internally. The most common are:

| Node type | Useful property keys |
|-----------|---------------------|
| `builtin_dataset` | `builtin_dataset` — dataset name (e.g. `"iris"`, `"wine"`, `"breast_cancer"`) |
| `random_forest` | `n_estimators`, `max_depth`, `min_samples_split` |
| `kmeans` | `n_clusters` |
| `feature_scaling` | `method` (`"standard"`, `"minmax"`, `"robust"`) |
| `train_test_split` | `test_size` (e.g. `"0.2"`), `random_state` |

All values must be strings (or will be coerced to strings automatically).

### Important rules

- `p.submit()` can only be called **once** per blueprint object. Create a new `new_pipeline()` object for each tab.
- If the `type_name` is not found in the registry, that node is silently skipped.
- The `x` / `y` coordinates are in scene units. Nodes are typically 200-240 px wide; leave ~80 px gap between them horizontally and ~220 px vertically.
- The auto-parse preview (700 ms debounce) also detects pipeline scripts and shows `✓ Pipeline Builder` in the status bar without actually creating the tab.

---

## 13. Allowed Imports

The script sandbox restricts what you can import for security. Allowed packages:

| Package | Import as |
|---------|-----------|
| `numpy` | `import numpy as np` or `np` (pre-injected) |
| `pandas` | `import pandas as pd` or `pd` (pre-injected) |
| `sklearn` | `from sklearn.* import ...` |
| `scipy` | `from scipy.* import ...` |
| `xgboost` | `import xgboost as xgb` |
| `lightgbm` | `import lightgbm as lgb` |
| `catboost` | `from catboost import ...` |
| `statsmodels` | `import statsmodels.api as sm` |
| `plotly` | `import plotly.express as px` |
| `math` | `import math` |
| `random` | `import random` |
| `re` | `import re` |
| `json` | `import json` |
| `csv` | `import csv` |
| `datetime` | `import datetime` |
| `copy` | `import copy` |
| `statistics` | `import statistics` |
| `string` | `import string` |
| `typing` | `from typing import ...` |
| `collections` | `import collections` |
| `itertools` | `import itertools` |
| `functools` | `import functools` |
| `operator` | `import operator` |
| `ml_app` | `from ml_app import ...` |

**Not allowed:** `os`, `sys`, `subprocess`, `exec`, `eval`, `compile`, `pathlib`, `socket`, `requests`, or any file-system/network access.

`numpy` (`np`) and `pandas` (`pd`) are **pre-injected** into every script. You can use them without importing:

```python
@node(name="Add Column", category="Custom")
def add_col(df):
    df["log_value"] = np.log1p(df["value"])   # np available without import
    return df
```

---

## 14. Complete Examples

### Example 1 — Preprocessing node with all control types

```python
from ml_app import node, Slider, SpinBox, Toggle, Dropdown, FeatureSelect

@node(name="Feature Engineer", category="Preprocessing", color="#e67e22")
def feature_engineer(
    df,
    target:     FeatureSelect(label="Target Column"),
    method:     Dropdown(options=["standard", "minmax", "robust"], default="standard"),
    n_features: SpinBox(min=1, max=50, default=10, label="Top N Features"),
    drop_corr:  Toggle(default=True, label="Drop Highly Correlated"),
    threshold:  Slider(min=0.5, max=1.0, default=0.95, label="Correlation Threshold"),
):
    """Scale features, optionally remove highly correlated columns, select top-N."""
    from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
    from sklearn.feature_selection import SelectKBest, f_classif

    scalers = {"standard": StandardScaler, "minmax": MinMaxScaler, "robust": RobustScaler}

    X = df.drop(columns=[target])
    y = df[target]
    num_cols = X.select_dtypes(include="number").columns.tolist()

    # Optional: drop correlated features
    if drop_corr and len(num_cols) > 1:
        corr_matrix = X[num_cols].corr().abs()
        upper = corr_matrix.where(
            np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
        )
        to_drop = [c for c in upper.columns if any(upper[c] > threshold)]
        X = X.drop(columns=to_drop)
        num_cols = X.select_dtypes(include="number").columns.tolist()

    # Scale
    sc = scalers[method]()
    X[num_cols] = sc.fit_transform(X[num_cols])

    # Feature selection
    actual_n = min(n_features, len(num_cols))
    selector = SelectKBest(f_classif, k=actual_n)
    selector.fit(X[num_cols], y)
    selected = [num_cols[i] for i in selector.get_support(indices=True)]
    kept_cols = selected + [c for c in X.columns if c not in num_cols]
    result = X[kept_cols].copy()
    result[target] = y.values

    return result
```

---

### Example 2 — Visualisation node with multiple charts

```python
from ml_app import node, FeatureSelect, Toggle

@node(name="Full EDA Report", category="Visualisation", color="#1abc9c")
def eda_report(df, target: FeatureSelect(label="Target Column"),
               show_heatmap: Toggle(default=True)):
    """Emit scatter, histogram, box plot, and optionally a correlation heatmap."""
    numeric_cols = df.select_dtypes(include="number").columns.tolist()

    if target in numeric_cols:
        others = [c for c in numeric_cols if c != target]

        # Scatter: top feature vs target
        if others:
            scatter_plot(df, x=others[0], y=target,
                         title=f"{others[0]} vs {target}")

        # Histogram of target
        histogram(df, column=target, bins=40,
                  title=f"Distribution of {target}")

        # Box plot grouped by a categorical if available
        cat_cols = df.select_dtypes(include="object").columns.tolist()
        if cat_cols:
            box_plot(df, column=target, group_by=cat_cols[0],
                     title=f"{target} by {cat_cols[0]}")

    # Optional correlation heatmap
    if show_heatmap and len(numeric_cols) > 1:
        heatmap(df, title="Correlation Matrix")

    return df
```

---

### Example 3 — Pipeline builder for a standard classification workflow

```python
from ml_app import new_pipeline

p = new_pipeline("Classification Template")

# Data
ds    = p.add_node("builtin_dataset",  x=80,  y=200, builtin_dataset="breast_cancer")
clean = p.add_node("data_cleaner",     x=320, y=200)
split = p.add_node("train_test_split", x=560, y=200, test_size="0.2", random_state="42")

# Preprocessing
scale = p.add_node("feature_scaling",  x=320, y=420, method="standard")

# Models (parallel)
rf  = p.add_node("random_forest",     x=160, y=640, n_estimators="100")
svm = p.add_node("svm",               x=400, y=640)
lgb = p.add_node("lightgbm",          x=640, y=640)

# Visualisation
cm  = p.add_node("confusion_matrix",  x=160, y=860)
roc = p.add_node("roc_curve",         x=400, y=860)
render = p.add_node("render_plot",    x=560, y=860)

# Wire
p.connect(ds,    "dataframe",  clean, "dataframe")
p.connect(clean, "dataframe",  split, "dataframe")
p.connect(split, "train",      scale, "train")
p.connect(split, "test",       scale, "test")

for model in [rf, svm, lgb]:
    p.connect(scale, "train", model, "train")
    p.connect(scale, "test",  model, "test")

p.connect(rf,  "plot_spec", render, "plot_spec")
p.connect(svm, "plot_spec", render, "plot_spec")

p.submit()
```

---

### Example 4 — Canvas Chart: model evaluation dashboard

```python
from ml_app import node, Chart, FeatureSelect, Dropdown, Toggle

@node(name="Eval Dashboard", category="Visualization", color="#3498db",
      outputs=[
          {"name": "df",           "type": "dataframe"},
          {"name": "graph_output", "type": "plot_spec"},
      ])
def eval_dashboard(
    df,
    target:       FeatureSelect(label="Target Column"),
    pred_col:     FeatureSelect(label="Prediction Column"),
    show_perfect: Toggle(default=True, label="Show Perfect Line"),
):
    """
    2×2 evaluation dashboard:
      [0,0] Predicted vs Actual scatter
      [0,1] Residuals histogram
      [1,0] Residuals over index
      [1,1] Error distribution (abs error sorted)
    Wire graph_output → Chart Renderer to see the dashboard.
    """
    preds   = df[pred_col].dropna()
    actuals = df[target].dropna()
    min_len = min(len(preds), len(actuals))
    preds   = preds.iloc[:min_len].tolist()
    actuals = actuals.iloc[:min_len].tolist()
    resids  = [p - a for p, a in zip(preds, actuals)]
    abs_err = sorted([abs(r) for r in resids])
    idx     = list(range(min_len))

    c = Chart(rows=2, cols=2, title=f"Evaluation: {pred_col} vs {target}")

    # [0,0] Predicted vs Actual
    p = c.subplot(0, 0, title="Predicted vs Actual",
                  x_label=f"Actual ({target})",
                  y_label=f"Predicted ({pred_col})")
    p.scatter(actuals, preds, color="#4ec9b0", size=5, label="Samples")
    if show_perfect:
        lo, hi = min(actuals), max(actuals)
        p.line([lo, hi], [lo, hi], color="#e74c3c", style="dash", label="Perfect")

    # [0,1] Residuals histogram (manual bins)
    hist_vals, edges = np.histogram(resids, bins=20)
    centers = [(edges[i] + edges[i+1]) / 2 for i in range(len(hist_vals))]
    c.subplot(0, 1, title="Residuals Distribution",
              x_label="Residual", y_label="Count") \
     .bar(centers, hist_vals.tolist(), color="#569cd6") \
     .vline(0, color="#e74c3c", style="dash")

    # [1,0] Residuals over index
    c.subplot(1, 0, title="Residuals over Samples",
              x_label="Sample Index", y_label="Residual") \
     .scatter(idx, resids, color="#c586c0", size=4, label="Residual") \
     .hline(0, color="#888888", style="dash")

    # [1,1] Cumulative absolute error
    c.subplot(1, 1, title="Sorted Absolute Error",
              x_label="Sample (sorted)", y_label="|Error|") \
     .line(list(range(len(abs_err))), abs_err, color="#ce9178", label="|error|") \
     .hline(float(np.mean(abs_err)), color="#e74c3c", style="dash", label="Mean |error|")

    return {"df": df, "graph_output": c.to_spec(node_id="eval_dashboard")}
```

---

### Example 5 — Custom node that saves a model and emits a built-in chart

```python
from ml_app import node, SpinBox, Dropdown, FeatureSelect, TextInput

@node(name="Train & Visualise", category="Custom", color="#3498db")
def train_and_viz(
    df,
    target:     FeatureSelect(label="Target"),
    n_trees:    SpinBox(min=10, max=500, default=100),
    criterion:  Dropdown(options=["gini", "entropy"], default="gini"),
    model_name: TextInput(default="rf_model", placeholder="name to save as"),
):
    """Train a Random Forest, save it, and emit a feature importance bar chart."""
    from sklearn.ensemble import RandomForestClassifier

    X = df.drop(columns=[target])
    y = df[target]
    num_X = X.select_dtypes(include="number")

    clf = RandomForestClassifier(n_estimators=n_trees, criterion=criterion, random_state=42)
    clf.fit(num_X, y)

    # Save to model store
    save_model(clf, model_name)

    # Build feature importance DataFrame
    importance_df = pd.DataFrame({
        "feature":    num_X.columns.tolist(),
        "importance": clf.feature_importances_.tolist(),
    }).sort_values("importance", ascending=False).head(15)

    # Emit bar chart
    bar_chart(importance_df, x="feature", y="importance",
              title=f"Top Feature Importances ({model_name})")

    # Also record accuracy as a variable
    acc = float(clf.score(num_X, y))
    set_variable(f"{model_name}_accuracy", acc)

    return {"df": df, "model": clf, "accuracy": acc}
```

---

## 15. Node Type Names Reference

Use these `type_name` strings in `p.add_node(type_name, ...)` when building pipelines.

### Data

| `type_name` | Display Name | Key Properties |
|-------------|-------------|----------------|
| `dataset` | Dataset | — |
| `builtin_dataset` | Preloaded Dataset | `builtin_dataset` = `"iris"` / `"wine"` / `"breast_cancer"` / `"digits"` / `"diabetes"` |
| `python_code` | Python Code | `code` = python source string |
| `data_cleaner` | Data Cleaner | — |
| `data_profiler` | Data Profiler | — |
| `train_test_split` | Train/Test Split | `test_size`, `random_state`, `stratify` |
| `data_split` | Data Split | — |
| `combine_datasets` | Combine Datasets | — |
| `save_dataset` | Save Dataset | — |
| `schema_converter` | Schema Converter | — |
| `data_balancer` | Data Balancer | — |
| `synthetic_input` | Synthetic Input | — |

### Preprocessing

| `type_name` | Display Name |
|-------------|-------------|
| `data_cleaner` | Data Cleaner |
| `feature_scaling` | Feature Scaling |
| `categorical_encoding` | Categorical Encoding |
| `categorical_normalize` | Categorical Normalise |
| `outlier_treatment` | Outlier Treatment |
| `distribution_transform` | Distribution Transform |
| `rare_category_consolidation` | Rare Category Consolidation |

### DataFrame Operations

| `type_name` | Display Name |
|-------------|-------------|
| `filter_rows` | Filter Rows |
| `select_columns` | Select Columns |
| `drop_columns` | Drop Columns |
| `rename_columns` | Rename Columns |
| `sort` | Sort |
| `group_by` | Group By |
| `aggregate` | Aggregate |
| `join_merge` | Join/Merge |
| `pivot` | Pivot |
| `create_column` | Create Column |
| `derived_expression` | Derived Expression |
| `extract` | Extract |

#### Expression-driven filtering

`filter_rows` and `select_columns` both accept the `expression` output from a
`derived_expression` node. A connected expression takes priority over the
node's fallback properties.

Row Filter evaluates the expression once per row. Selected dataframe columns
are available by name:

```python
age >= 18 and status == "active"
```

Column Select accepts either an explicit list:

```python
["age", "income", "country"]
```

or a predicate evaluated once per column:

```python
is_numeric and null_ratio < 0.2 and not starts_with(name, "id_")
```

Column predicates can use `name`, `dtype`, `position`, `is_numeric`,
`is_categorical`, `is_text`, `is_boolean`, `is_datetime`, `n_unique`,
`null_count`, `null_ratio`, and `columns`. The helpers `starts_with`,
`ends_with`, `contains`, and `matches` are also available. Column Select
continues to preserve the configured target column.

### Machine Learning Models

| `type_name` | Display Name | Key Properties |
|-------------|-------------|----------------|
| `random_forest` | Random Forest | `n_estimators`, `max_depth` |
| `svm` | SVM | `kernel`, `C` |
| `logistic_regression` | Logistic Regression | `C`, `max_iter` |
| `linear_regression` | Linear Regression | — |
| `gradient_boosting` | Gradient Boosting | `n_estimators`, `learning_rate` |
| `adaboost` | AdaBoost | `n_estimators` |
| `knn` | KNN | `n_neighbors` |
| `naive_bayes` | Naive Bayes | — |
| `neural_network` | Neural Network | — |
| `kmeans` | K-Means | `n_clusters` |
| `xgboost` | XGBoost | `n_estimators`, `learning_rate` |
| `lightgbm` | LightGBM | `n_estimators`, `learning_rate` |
| `catboost` | CatBoost | `iterations` |
| `ensemble` | Ensemble | — |

### Feature Engineering & Selection

| `type_name` | Display Name |
|-------------|-------------|
| `feature_selection` | Feature Selection |
| `feature_router` | Feature Router |
| `shap_explainer` | SHAP Explainer |
| `grid_search` | Grid Search |
| `random_search` | Random Search |
| `cross_validation` | Cross Validation |
| `stratified_cv` | Stratified CV |
| `hyperparameter_tuner` | Hyperparameter Tuner |
| `cross_validator` | Cross Validator |

### Visualisation

| `type_name` | Display Name | Notes |
|-------------|-------------|-------|
| `scatter_plot` | Scatter Plot | — |
| `line_plot` | Line Plot | — |
| `histogram` | Histogram | — |
| `feature_distribution` | Feature Distribution | — |
| `box_plot` | Box Plot | — |
| `correlation_heatmap` | Correlation Heatmap | — |
| `roc_curve` | ROC Curve | — |
| `pr_curve` | PR Curve | — |
| `confusion_matrix` | Confusion Matrix | — |
| `residual_plot` | Residual Plot | — |
| `prediction_vs_actual` | Prediction vs Actual | — |
| `render_plot` | Render Plot | Accepts `plot_spec` from built-in chart nodes |
| `chart_renderer` | Chart Renderer | Accepts `plot_spec` from `Chart` canvas nodes — wire `graph_output` here |

### Control Flow & Utilities

| `type_name` | Display Name |
|-------------|-------------|
| `branch` | Branch |
| `for_loop` | For Loop |
| `try_catch` | Try/Catch |
| `retry` | Retry |
| `validate` | Validate |
| `log` | Log |
| `inspect` | Inspect |
| `breakpoint` | Breakpoint |
| `get_variable` | Get Variable |
| `set_variable` | Set Variable |
| `increment_variable` | Increment Variable |
| `console` | Console |
| `statistics` | Statistics |
| `file_io` | File I/O |
| `database` | Database |
| `api_call` | API Call |
| `predict` | Predict |
| `saved_model_ref` | Saved Model Ref |

---

## 16. Common Mistakes and Fixes

### ✗ Forgetting `@node` in a node-mode script

```python
# WRONG — no @node, engine reports "No @node decorated function found"
def my_node(df):
    return df

# CORRECT
from ml_app import node

@node(name="My Node", category="Custom")
def my_node(df):
    return df
```

---

### ✗ Annotating an input port parameter with a type hint instead of a UI control

```python
# WRONG — int is not a UI control, so 'n' becomes an input port, not a slider
@node(name="Head", category="Custom")
def head(df, n: int = 10):
    return df.head(n)

# CORRECT — use SpinBox to make it a UI control
from ml_app import node, SpinBox

@node(name="Head", category="Custom")
def head(df, n: SpinBox(min=1, max=1000, default=10)):
    return df.head(n)
```

---

### ✗ Using a UI control without parentheses

```python
# WRONG — Slider without () is the class itself, not an instance
@node(name="Scale", category="Custom")
def scale(df, factor: Slider):   # ← missing ()
    ...

# CORRECT
@node(name="Scale", category="Custom")
def scale(df, factor: Slider(min=0.1, max=10.0, default=1.0)):
    ...
```

---

### ✗ Calling `p.submit()` twice on the same blueprint

```python
# WRONG — raises RuntimeError
p = new_pipeline("Test")
p.submit()
p.submit()   # ← error: already submitted

# CORRECT — create a new blueprint each time
p = new_pipeline("Test 1")
p.submit()

p2 = new_pipeline("Test 2")
p2.submit()
```

---

### ✗ Returning a tuple instead of a dict for multiple outputs

```python
# WRONG — returns a tuple, which becomes the "result" port (not named ports)
@node(name="Split", category="Custom")
def split(df):
    return df.head(50), df.tail(50)

# CORRECT — return a dict so output ports get names
@node(name="Split", category="Custom")
def split(df):
    return {"top": df.head(50), "bottom": df.tail(50)}
```

---

### ✗ Importing a forbidden module

```python
# WRONG — os is not allowed
@node(name="File Node", category="Custom")
def file_node(df):
    import os          # ← ImportError: 'os' is not allowed
    return df

# If you need file paths, use TextInput and pass the path from the UI
# (reading files at execution time with csv/json is allowed)
```

> **Tip:** `xgboost`, `lightgbm`, `catboost`, `statsmodels`, and `plotly` are all allowed — import them freely inside your function body just like `sklearn`.

---

### ✗ Visualisation helpers called outside execution (during parse only)

Visualisation helpers (`scatter_plot`, `bar_chart`, etc.) emit charts only when the pipeline **executes** the node. They do nothing during auto-parse. This is expected — do not worry if you don't see a chart appear until you run the full pipeline.

---

### ✗ `color_col` not found

```python
# colour_col silently does nothing if the column doesn't exist in df
# Make sure the column name exactly matches (case-sensitive)
scatter_plot(df, x="age", y="salary", color_col="department")
# → works only if df has a "department" column
```

---

### ✗ UI controls not appearing after code changes

The scripting tab caches parsed metadata in the node's properties. If you change your script (add/remove a UI control) and press **▶ Run**, the node on the canvas **reloads automatically**. However, if you modified the app's core engine files (e.g. `custom_node_engine.py`), you must **restart the app** for those changes to take effect — Python caches compiled `.pyc` bytecode and the old version keeps running until the process restarts.

---

### ✗ FeatureSelect shows no columns

The `FeatureSelect` dropdown is populated from the **upstream DataFrame**. If it appears empty, make sure a Dataset (or any node that outputs a DataFrame) is connected to the custom node's `df` input port **before** clicking the selector.

---

### ✗ Charts render blank — "Chart 1" label only, no data visible (contributor note)

> **This section is for developers modifying the rendering engine (`plot_builders.py`), not for script authors.**

If you touch the canvas rendering internals, be aware of these constraints that silently break chart rendering:

**1. Do NOT use `PlotDataItem` inside `GraphicsLayoutWidget` (subplot grid)**

`PlotDataItem.setClipToView(True)` triggers an internal view-resolution call (`autoRangeEnabled()`) that PyQtGraph routes to the `GraphicsLayoutWidget` instead of the `ViewBox`. The GLW doesn't have `autoRangeEnabled`, so it crashes with `AttributeError`. This is a PyQtGraph bug, not ours.

`PlotCurveItem` does NOT have `setClipToView()` or `setDownsampling()` at all — calling them is an immediate `AttributeError`.

**Bottom line:** Always use `PlotCurveItem` for canvas chart rendering. Never use `PlotDataItem`, `setClipToView`, or `setDownsampling` in `_render_layers_onto_plot`.

**2. Performance: use `_decimate_peak()` / `_decimate_scatter()` instead**

The safe equivalent of `setDownsampling(method='peak')` is to **decimate the numpy arrays before creating the PlotCurveItem**:

```python
# Pre-render decimation — works identically for single charts and subplots
x, y = _decimate_peak(x, y)                    # line, area
x, y = _decimate_scatter(x, y)                  # scatter points
curve = pg.PlotCurveItem(x=x, y=y, pen=pen)     # no view-hierarchy issues
if hasattr(curve, 'setSkipFiniteCheck'):
    curve.setSkipFiniteCheck(True)               # skip O(n) isfinite check
```

This is pure numpy — zero interaction with PyQtGraph's view hierarchy — and preserves all peaks/valleys. The threshold is `_DECIMATE_THRESHOLD = 4000` points.

**3. Deferred `autoRange()` for widgets inside `QStackedWidget`**

When a chart widget is created on a hidden page of `QStackedWidget` (as in the Chart Renderer tab), PyQtGraph's `ViewBox` has zero pixel dimensions at construction time. Any `autoRange()` call during construction maps all data into a 0×0 viewport — the chart appears blank. Always schedule a deferred auto-range:

```python
from PySide6.QtCore import QTimer
QTimer.singleShot(0, plot.autoRange)  # fires after layout pass
```

This pattern is already applied in `build_canvas_widget()` for both single-chart and multi-subplot paths.

---

*This document covers the full public API of `ml_app` as of the April 2026 expansion (dual colour pickers, `Chart` canvas API, subplot grids, `color_scale()` utility). For pipeline architecture internals, see `PIPELINE_EXECUTION_ARCHITECTURE.md`. For built-in dataset names, see `BUILTIN_DATASETS.md`.*
