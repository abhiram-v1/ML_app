# DL Node Extension Contract

This document defines the **canonical contract** for Deep Learning architecture and related nodes. All DL architecture nodes must satisfy this contract so that downstream nodes (Activation Config, Init & Regularization, Training Strategy) can validate and route correctly.

## Architecture spec contract

Every architecture node output (e.g. from `dl_architecture`) must produce a spec that includes:

| Field | Type | Description |
|-------|------|-------------|
| `type` | `str` | Architecture type identifier. Supported: `"mlp"`, `"cnn"`. Future: `"rnn"`, `"attention"`. |
| `output_semantics` | `str` | Semantic description of the model output. Current: `"flat"` (batch of scalars/classes). |
| `supports_mask` | `bool` | Whether this architecture consumes a mask tensor. MLP/CNN: `false`. |
| *(architecture-specific)* | — | e.g. `hidden_layers` for MLP; `conv_blocks`, `fc_layers`, optional `input_shape` for CNN. |

Optional fields:

- `input_semantics`: expected input semantics (e.g. `"flat"`, `"spatial"` for CNN).
- `params`: extra architecture parameters.

## Current implementation

- **dl_architecture** (MLP): `type`: `"mlp"`, `output_semantics`: `"flat"`, `supports_mask`: `false`, `hidden_layers` / `layers`.
- **dl_cnn_architecture** (CNN): `type`: `"cnn"`, `output_semantics`: `"flat"`, `supports_mask`: `false`, `input_semantics`: `"spatial"`, `conv_blocks`, `fc_layers`.

Downstream nodes (Activation Config, Init & Regularization, Training Strategy) validate `type` and branch on `"mlp"` vs `"cnn"`.

## Validation rules

- **Activation Config** accepts `type == "mlp"` or `type == "cnn"`. For MLP: requires `hidden_layers`, infers `input_dim` from flat features. For CNN: requires image data (payload with `image_mode` or `path`/`image_path` column), infers `input_shape` and `output_dim`; outputs `model_graph` with `image_paths_train`, `y_train`, `conv_blocks`, `fc_layers`.
- **Init & Regularization** builds `nn.Module` from `model_graph`; when `model_graph.type == "cnn"` builds Conv2d + FC stack; else MLP.
- **Training Strategy** runs the training loop; when `model_graph` contains `image_paths_train`, uses a path-based Dataset and DataLoader to load images on-the-fly; otherwise uses tensor data.

## Image data (CNN)

- **Image Dataset** node outputs a dataframe-like payload with `data` (DataFrame with `path`, `label`), `image_mode`: true, `image_size`: (H, W), `channels`, `num_classes`. Train/Test Split splits this; Activation Config (CNN) and Training Strategy consume path-based train/test.

See [CNN_ARCHITECTURE_AND_IMAGE_DATA.md](CNN_ARCHITECTURE_AND_IMAGE_DATA.md) for full CNN and image flow.

## Future RNN / Attention

When adding new architecture types: extend the architecture output with the same contract fields; update Activation Config and Init to accept the new `type`; ensure mask propagation when `supports_mask` is `true`.

All new DL nodes should obey this contract so the pipeline stays consistent and validatable.
