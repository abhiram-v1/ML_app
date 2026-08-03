# Mielin 1.0.0 Beta

This is the first packaged beta of Mielin, a visual machine-learning workflow
builder for Windows.

Mielin is released under the [MIT License](https://github.com/abhiram-v1/ML_app/blob/main/LICENSE).

## Data Source hotfix

The installer was rebuilt on August 3, 2026 to restore Data Source profiling
with pandas 3. The deprecated `infer_datetime_format` argument was replaced by
the supported mixed-format parser. Existing download links now serve the fixed
build.

## Highlights

- Node-based ML and deep-learning workflow editors.
- Local CSV, JSON, XLS, and XLSX dataset import.
- Preprocessing, dataframe operations, statistics, control-flow, classic ML,
  advanced ML, evaluation, and visualization nodes.
- Multiple statistics operations for more flexible dataset exploration.
- Chart rendering and a separate visualization workspace.
- Project save/open, recent projects, autosave, multiple tabs, undo, and redo.
- Saved model management and model import/export workflows.
- Scripting workspace and custom-node support.
- GPU discovery and CPU/GPU selection for supported deep-learning workflows.
- New Windows application identity, high-resolution icon assets, loading splash,
  and a standard per-user installer with selectable folder and shortcuts.

## Installer

Asset: `Mielin-Setup-1.0.0.exe`

```text
SHA-256: 9EA56BEAA535BF3A13C03CB27E2E5E11EDA5D2C5638E11CEEB6DDC9EE98D84D7
Size: 323,615,709 bytes (approximately 309 MB)
Installed size: approximately 1.2 GB
Platform: 64-bit Windows 10 or Windows 11
```

See the [installation and verification guide](https://github.com/abhiram-v1/ML_app/blob/beta/docs/INSTALLATION.md)
before running the beta.

## Known limitations

- The installer is not digitally signed, so Windows can show a reputation
  warning and managed computers may block installation.
- This is beta software and may contain crashes, incorrect edge-case behavior,
  incomplete workflows, and visual defects.
- First launch may be slower while bundled ML libraries initialize.
- The MNIST dataset requires an internet connection on first use.
- Large datasets and deep-learning workloads can require substantial memory and
  processing time.

## Feedback

Please follow the [Beta Testing Guide](https://github.com/abhiram-v1/ML_app/blob/beta/docs/BETA_TESTING.md)
and use the repository's structured bug or feature request forms.
