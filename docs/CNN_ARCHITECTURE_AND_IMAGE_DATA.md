# CNN Architecture and Image Data

This document describes how Convolutional Neural Networks (CNNs) and image data integrate with the existing DL pipeline and contract.

---

## 1. Overview

- **Goal:** Support training CNNs on image data using the same role-based DL nodes (Architecture → Activation Config → Init & Regularization → Training Strategy → Evaluation).
- **Image data:** Provided by a dedicated **Image Dataset** node; it outputs a tabular-like payload (paths + labels) so existing **Train/Test Split** can be reused. Training loads images on-the-fly from paths.
- **Contract:** The existing [DL_NODE_CONTRACT.md](DL_NODE_CONTRACT.md) is extended with `type: "cnn"` and optional `input_semantics: "spatial"`. CNN-specific params live in the architecture spec and `model_graph`.

---

## 2. New Nodes

### 2.1 Image Dataset

| Aspect | Description |
|--------|-------------|
| **Role** | Source of image data for CNN (and future image-based models). |
| **Inputs** | None. |
| **Outputs** | `dataframe` – payload with `data` (DataFrame with columns `path`, `label`), plus `image_mode: true`, `image_size: (H, W)`, `channels` (default 3), `num_classes`. |
| **Properties** | `source`: `"folder"` \| `"csv"`; `folder_path` (root dir, class = subdir name); `csv_path` + `path_column` + `label_column`; `image_height`, `image_width`; `channels`. |

**Behavior:**

- **Folder mode:** Scan `folder_path` for subdirectories; each subdir = class name; list all image files (e.g. `.png`, `.jpg`, `.jpeg`) and assign label = subdir name. Build DataFrame with columns `path` (absolute path), `label`.
- **CSV mode:** Load CSV with columns `path_column`, `label_column`; normalize paths; infer `num_classes` from unique labels.

Downstream **Train/Test Split** uses this like any dataframe: set target column to `label`; output is `train` / `test` with `X` (DataFrame containing at least `path`) and `y` (labels). So the rest of the pipeline sees train/test as “path + label” and does not load pixels until training.

### 2.2 CNN Architecture (`dl_cnn_architecture`)

| Aspect | Description |
|--------|-------------|
| **Role** | Structural definition for a CNN (conv blocks + optional FC tail). Same contract as `dl_architecture` but `type: "cnn"`. |
| **Inputs** | None. |
| **Outputs** | `architecture` – spec with `type: "cnn"`, `output_semantics: "flat"`, `supports_mask: false`, and CNN-specific fields. |

**Contract fields (see DL_NODE_CONTRACT.md):**

- `type`: `"cnn"`
- `output_semantics`: `"flat"` (after global pool or flatten)
- `supports_mask`: `false`
- `input_semantics`: `"spatial"` (optional; C, H, W)

**CNN-specific fields:**

- `conv_blocks`: list of `{ out_channels, kernel_size, pool_size? }` (e.g. `[ {3, 3, 2}, {16, 3, 2}, {32, 3, 2} ]`).
- `fc_layers`: list of integers (e.g. `[128, 64]`) for the dense tail after conv stack; empty = single linear to num_classes.
- `input_shape`: optional `(C, H, W)`; if omitted, Activation Config infers from data (image_size + channels).

**Properties (UI):**

- Number of conv blocks; per block: `out_channels`, `kernel_size`, `pool_size` (default 2).
- Number of FC layers; per layer: `neurons`.
- Optional override: `input_channels`, `image_height`, `image_width` (else inferred from data).

---

## 3. Modifications to Existing Nodes

### 3.1 Activation Config (`dl_activation_config`)

- **Current:** Accepts only `architecture.type == "mlp"`; infers `input_dim` from flat feature columns; builds `model_graph` with `hidden_layers`, `input_dim`, `output_dim`, `X_train`, `y_train`.
- **Change for CNN:**
  - Accept `architecture.type == "cnn"`.
  - **Input data:** Either (a) `train["X"]` has a `path` or `image_path` column and `train["y"]` = labels, or (b) `train["X"]` is already a 4D tensor `(N, C, H, W)` and `train["y"]` = labels. For (a), do **not** load images here; store in `model_graph`: `image_paths_train` = list of paths, `y_train`, and optionally `image_paths_test` / `y_test` if test is also path-based (test is usually provided later to Training Strategy).
  - **Input shape:** From architecture `input_shape` if present; else from payload metadata `image_size` + `channels` (e.g. `(3, H, W)`).
  - **Output `model_graph` for CNN:** `type: "cnn"`, `input_shape: (C, H, W)`, `conv_blocks`, `fc_layers`, `output_dim`, `problem_type`, `target_type`, `loss_function`, `output_activation`, and **either** `X_train`/`y_train` (tensors) **or** `image_paths_train`/`y_train` (paths + labels). Do not put raw 4D tensors in `model_graph` if using paths; Training Strategy will load from paths.

So: Activation Config for CNN validates architecture and data (path column or 4D tensor), infers `input_shape` and `output_dim`, and passes through path-based or tensor-based train (and optionally test) to downstream.

### 3.2 Init & Regularization (`dl_init_regularization`)

- **Current:** Builds `nn.Sequential` of `Linear` + activations + dropout/batch_norm from `model_graph` (MLP).
- **Change for CNN:** If `model_graph.get("type") == "cnn"` (or `model_graph` has `input_shape` with 3 elements), build a CNN:
  - Input: `(C, H, W)` from `model_graph["input_shape"]`.
  - Stack: for each `conv_blocks` entry, `Conv2d` → (optional BatchNorm2d) → ReLU → (optional Dropout2d) → MaxPool2d. Then `Flatten`, then FC layers from `fc_layers` + final `Linear` to `output_dim`.
  - Use same activation/init/dropout/batch_norm options as MLP where applicable (ReLU, BatchNorm2d, Dropout2d).

Output remains `initialized_model` with `model`, `model_graph`, `init_regularization`.

### 3.3 Training Strategy (`dl_training_strategy`)

- **Current:** Expects `model_graph["X_train"]` and `model_graph["y_train"]` to be array-like; converts to numpy then `torch.tensor`; builds `TensorDataset` and `DataLoader`; runs training loop.
- **Change for CNN:**
  - If `model_graph` contains `image_paths_train` (and optionally `image_paths_test`), or if `X_train` is a DataFrame with a `path` or `image_path` column:
    - Build a PyTorch `Dataset` that in `__getitem__(i)` loads the image from the path (e.g. with PIL/torchvision), applies a minimal transform (resize to `image_size`, to tensor, normalize if desired), and returns `(tensor, label)`.
    - Use this Dataset with `DataLoader` (same batch_size, shuffle, num_workers as today). No need to load all images into memory.
  - If `X_train` is already a 4D tensor (e.g. from an external source), keep current path: `TensorDataset(X_train_tensor, y_train_tensor)` and existing loop.
  - Validation: if test is path-based, build a similar path Dataset for test; if test is tensor, use tensor. Compute validation loss the same way as today.

This keeps the rest of the training loop (optimizer, criterion, epochs, metrics, device) unchanged.

### 3.4 Evaluation & Inference (`dl_evaluation_inference`)

- No change required for basic metrics (accuracy, loss). If later we add prediction on new images, the model forward already supports 4D input once the CNN is built; we only need to pass the same preprocessing (resize, to tensor) for new images.

---

## 4. Image Data Flow Summary

1. **Image Dataset** → outputs `dataframe` with `data` (path + label), `image_mode`, `image_size`, `channels,` `num_classes`.
2. **Train/Test Split** (target = `label`) → outputs `train` and `test`; each has `X` (with `path` column) and `y` (labels).
3. **CNN Architecture** → outputs `architecture` with `type: "cnn"`, `conv_blocks`, `fc_layers`, optional `input_shape`.
4. **Activation Config** (train + architecture) → for `type == "cnn"`, validates path column or 4D tensor; infers `input_shape` and `output_dim`; outputs `model_graph` with CNN fields and either path-based or tensor-based train (and optionally test).
5. **Init & Regularization** (model_graph) → builds CNN `nn.Module` when `type == "cnn"`.
6. **Training Strategy** (test + initialized_model) → if path-based, uses path Dataset + DataLoader; else uses TensorDataset; same training loop.
7. **Evaluation** (model) → unchanged.

---

## 5. Contract Additions (DL_NODE_CONTRACT.md)

- **Architecture spec:** Allow `type: "cnn"`; add optional `input_semantics: "spatial"`. CNN-specific: `conv_blocks`, `fc_layers`, `input_shape`.
- **Activation Config:** Must accept `type == "cnn"` and produce `model_graph` with `type: "cnn"`, `input_shape`, `conv_blocks`, `fc_layers`, and path-based or tensor-based train/test.
- **Init & Regularization:** Must build Conv2d + FC model when `model_graph.type == "cnn"`.
- **Training Strategy:** Must support path-based train (and test) via a path-loading Dataset and 4D tensor train when provided.

---

## 6. File Layout (Implementation)

- **Node definitions:** `ml_builder/core/dl_registry.py` – register `image_dataset`, `dl_cnn_architecture`.
- **Executors:** `ml_builder/core/pipeline.py` – `_exec_image_dataset`, `_exec_dl_cnn_architecture`; extend `_exec_dl_activation_config`, `_exec_dl_init_regularization`, `_exec_dl_training_strategy` for CNN and image paths.
- **Property schemas / UI:** `ml_builder/ui/widgets.py` – schemas for `image_dataset`, `dl_cnn_architecture`; optional special UI for conv/fc layout (can start with simple sliders/text).
- **Contract doc:** `docs/DL_NODE_CONTRACT.md` – add CNN and image semantics.

This keeps the model **fully functional** as a CNN while reusing the existing training strategy and evaluation nodes and avoiding duplication.
