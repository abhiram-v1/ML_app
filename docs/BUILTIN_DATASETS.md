# Preloaded (Built-in) Datasets

Preloaded datasets are classic ML/DL datasets available without loading a file. They are exposed as optional nodes so the app can ship without them by default; installers can offer an optional "example datasets" package.

## Node types

| Node type             | Tab   | Purpose |
|-----------------------|-------|--------|
| `builtin_dataset`     | **ML** | Tabular datasets only (iris, wine, breast_cancer, digits). |
| `builtin_dataset_dl`  | **DL** | Same tabular datasets now; **image datasets (e.g. MNIST) must be added only here**, so ML tab never sees DL-specific options. |

Both appear in the palette as **"Preloaded Dataset"**. The ML tab only has `builtin_dataset`; the DL tab only has `builtin_dataset_dl`.

## Current datasets (tabular)

- **iris** – 4 features, 3 classes (sklearn).
- **wine** – 13 features, 3 classes (sklearn).
- **breast_cancer** – 30 features, 2 classes (sklearn).
- **digits** – 64 features (8×8 pixels), 10 classes (sklearn).

Output is the same dataframe payload as the regular Dataset node: `data`, `target` (column name `"target"`), `problem_type`, `dataset_id` (e.g. `builtin:iris`), `raw_schema`, `preprocessors`.

## Adding image datasets (DL only)

To add MNIST (or other image datasets) later:

1. **Only extend the DL node**  
   - In `ml_builder/core/pipeline.py`: add names (e.g. `mnist_tabular`, `mnist_images`) to `_BUILTIN_DATASETS_DL_EXTRA`.  
   - Do **not** add them to `_BUILTIN_DATASETS_TABULAR` or to the ML `builtin_dataset` executor/schema.

2. **Schema**  
   - In `ml_builder/ui/widgets.py`: add the new options only to the `builtin_dataset_dl` schema (`dataset_name` dropdown).

3. **Executor**  
   - In `_exec_builtin_dataset`, branch on `dataset_name` for the new IDs; for image datasets, return a payload compatible with the DL image path (e.g. same shape as Image Dataset output: paths + labels + `image_mode`, or in-memory tensors). Optionally guard behind an optional dependency and show a clear message if the user selects an image dataset without the extra installed.

This keeps **ML tab free of DL-only concepts** (e.g. image datasets).
