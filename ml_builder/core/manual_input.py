from __future__ import annotations

import json
from typing import Any, Dict, Iterable, List, Mapping, Sequence

import pandas as pd


_NUMERIC_KINDS = {"number", "numeric", "float", "double", "decimal"}
_INTEGER_KINDS = {"integer", "int", "int64", "int32"}
_BOOLEAN_KINDS = {"boolean", "bool"}
_DATETIME_KINDS = {"datetime", "date", "timestamp"}
_CATEGORICAL_KINDS = {"categorical", "category", "enum"}


def _as_json(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    value = value.strip()
    if not value:
        return None
    try:
        return json.loads(value)
    except json.JSONDecodeError as exc:
        raise ValueError(f"schema is not valid JSON: {exc.msg}") from exc


def _normalise_options(value: Any) -> List[Any]:
    if value in (None, ""):
        return []
    if isinstance(value, str):
        stripped = value.strip()
        if stripped.startswith("["):
            try:
                parsed = json.loads(stripped)
                return list(parsed) if isinstance(parsed, list) else [parsed]
            except json.JSONDecodeError:
                pass
        return [part.strip() for part in value.split(",") if part.strip()]
    if isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
        return list(value)
    return [value]


def _kind_from_dtype(dtype: str) -> str:
    lowered = dtype.lower()
    if "bool" in lowered:
        return "boolean"
    if any(token in lowered for token in ("int", "uint")):
        return "integer"
    if any(token in lowered for token in ("float", "double", "decimal", "number")):
        return "numeric"
    if any(token in lowered for token in ("date", "time")):
        return "datetime"
    if "category" in lowered:
        return "categorical"
    return "string"


def _normalise_spec(spec: Any) -> Dict[str, Any]:
    if isinstance(spec, str):
        return {"name": spec, "kind": "string", "dtype": "object", "options": []}
    if not isinstance(spec, Mapping):
        raise ValueError(f"schema entry must be an object or column name, got {type(spec).__name__}")

    name = str(spec.get("name") or spec.get("column") or spec.get("field") or "").strip()
    if not name:
        raise ValueError("schema contains a column without a name")
    dtype = str(spec.get("dtype") or spec.get("type") or "object").strip()
    kind = str(spec.get("kind") or "").strip().lower() or _kind_from_dtype(dtype)
    if kind in _INTEGER_KINDS:
        kind = "integer"
    elif kind in _NUMERIC_KINDS:
        kind = "numeric"
    elif kind in _BOOLEAN_KINDS:
        kind = "boolean"
    elif kind in _DATETIME_KINDS:
        kind = "datetime"
    elif kind in _CATEGORICAL_KINDS:
        kind = "categorical"
    elif kind not in {"string", "text"}:
        kind = _kind_from_dtype(dtype)

    return {
        "name": name,
        "kind": kind,
        "dtype": dtype,
        "options": _normalise_options(spec.get("options") or spec.get("values") or spec.get("categories")),
    }


def normalise_manual_schema(value: Any) -> List[Dict[str, Any]]:
    """Convert extractor/model/dataset schema shapes into one input-column schema."""
    value = _as_json(value)
    if value is None:
        return []

    target = None
    if isinstance(value, Mapping):
        target = value.get("target_column") or value.get("target")
        for key in ("feature_schema", "raw_schema", "schema"):
            candidate = value.get(key)
            if candidate:
                value = _as_json(candidate)
                break
        else:
            columns = value.get("feature_names") or value.get("feature_columns") or value.get("columns")
            if columns:
                dtypes = value.get("dtypes") or {}
                if isinstance(columns, Mapping):
                    value = [
                        {"name": name, "dtype": dtype}
                        for name, dtype in columns.items()
                    ]
                else:
                    value = [
                        {"name": name, "dtype": dtypes.get(name, "object") if isinstance(dtypes, Mapping) else "object"}
                        for name in columns
                    ]
            else:
                return []

    if not isinstance(value, Sequence) or isinstance(value, (str, bytes, bytearray)):
        raise ValueError("schema must resolve to a list of column definitions")

    result: List[Dict[str, Any]] = []
    seen = set()
    for raw_spec in value:
        spec = _normalise_spec(raw_spec)
        if target and spec["name"] == target:
            continue
        if spec["name"] in seen:
            raise ValueError(f"schema contains duplicate column {spec['name']!r}")
        seen.add(spec["name"])
        result.append(spec)
    return result


def parse_manual_rows(value: Any) -> List[Dict[str, Any]]:
    value = _as_json(value)
    if value is None:
        return []
    if not isinstance(value, list) or any(not isinstance(row, Mapping) for row in value):
        raise ValueError("rows must be a JSON list of objects")
    return [dict(row) for row in value]


def _coerce_boolean(value: Any, row_number: int, field: str) -> Any:
    if pd.isna(value) or value == "":
        return pd.NA
    if isinstance(value, bool):
        return value
    lowered = str(value).strip().lower()
    if lowered in {"true", "1", "yes", "y"}:
        return True
    if lowered in {"false", "0", "no", "n"}:
        return False
    raise ValueError(f"row {row_number}, {field!r}: expected true or false, got {value!r}")


def rows_to_dataframe(rows: Iterable[Mapping[str, Any]], schema: List[Dict[str, Any]]) -> pd.DataFrame:
    rows = [dict(row) for row in rows]
    if not schema:
        raise ValueError("no column schema is available; connect Extract Metadata or define columns in Edit Rows")
    if not rows:
        raise ValueError("no input rows; open Edit Rows and add at least one row")

    expected = [spec["name"] for spec in schema]
    expected_set = set(expected)
    cleaned: List[Dict[str, Any]] = []
    for row_number, row in enumerate(rows, start=1):
        extras = [name for name in row if name not in expected_set]
        if extras:
            raise ValueError(
                f"row {row_number} contains columns not present in the active schema: {extras}. "
                "Open Edit Rows to reconcile the input."
            )
        cleaned.append({name: row.get(name, "") for name in expected})

    df = pd.DataFrame(cleaned, columns=expected)
    for spec in schema:
        name = spec["name"]
        kind = spec.get("kind", "string")
        series = df[name].replace("", pd.NA)
        try:
            if kind == "integer":
                numeric = pd.to_numeric(series, errors="raise")
                non_null = numeric.dropna()
                if not non_null.empty and ((non_null % 1) != 0).any():
                    raise ValueError("expected whole numbers")
                df[name] = numeric.astype("Int64") if numeric.isna().any() else numeric.astype("int64")
            elif kind == "numeric":
                df[name] = pd.to_numeric(series, errors="raise")
            elif kind == "boolean":
                df[name] = pd.Series(
                    [_coerce_boolean(value, index + 1, name) for index, value in enumerate(series)],
                    dtype="boolean",
                )
            elif kind == "datetime":
                df[name] = pd.to_datetime(series, errors="raise")
            else:
                options = spec.get("options") or []
                if options:
                    invalid = [value for value in series.dropna().unique() if value not in options and str(value) not in {str(x) for x in options}]
                    if invalid:
                        raise ValueError(f"allowed values are {options}; got {invalid}")
                df[name] = series.astype("string")
        except (TypeError, ValueError) as exc:
            message = str(exc)
            if message.startswith("row "):
                raise
                raise ValueError(f"column {name!r}: cannot convert values as {kind} ({message})") from exc
    return df
