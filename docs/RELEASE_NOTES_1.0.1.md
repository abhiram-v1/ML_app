# Mielin 1.0.1 Beta

Mielin 1.0.1 Beta focuses on workflow usability, manual inference, and canvas
stability.

## Highlights

- Added the schema-aware **Enter Data** node for JSON and safe Python literals,
  including multiple inference records and direct use as structured node input.
- Added a focused code-editor experience with line numbers, syntax highlighting,
  formatting, validation, and keyboard save shortcuts.
- Improved model metadata propagation so saved-model feature schemas populate
  inference input automatically without replacing values already entered.
- Simplified tuning search spaces to use ordinary sklearn-style dictionaries and
  improved errors for unknown parameter names.
- Added per-column scaling and category-normalization controls.
- Standardized node names and refined the searchable node palette.
- Fixed canvas rendering artifacts during node, connection, hover, and box-select
  interactions.
- Added a fixed canvas boundary, faster visible grid rendering, and a configurable
  bottom-right navigator that stays anchored to the viewport.

## Compatibility

- Existing Enter Data nodes that used the retired Table mode migrate their rows
  to JSON automatically.
- Existing tuning connections using the old parameter-range port are migrated to
  the new search-space input.

## Verification

- 40 focused built-in-node regression tests pass.
- Preprocessing, model training, expression filtering, and statistical-analysis
  pipeline smoke suites pass.
- The packaged XGBoost native library passes the build-time load probe.

## Known limitations

- The Windows installer is not digitally signed, so Windows may show a reputation
  warning and managed computers may block it.
- This remains beta software and may contain incomplete workflows or edge-case
  defects.
