from __future__ import annotations

import ast
import json
import pprint
from collections.abc import Mapping, Sequence
from typing import Any, Dict, List, Optional

import pandas as pd

from .manual_input import normalise_manual_schema, rows_to_dataframe


MAX_LITERAL_CHARACTERS = 1_000_000
MAX_LITERAL_DEPTH = 50
MAX_LITERAL_ITEMS = 100_000


def migrate_legacy_table_input(properties: Dict[str, Any]) -> str:
    """Convert the removed Table mode to an equivalent JSON record list."""
    input_format = str(properties.get("format") or "json").strip().lower()
    if input_format != "table":
        if input_format not in {"json", "python"}:
            properties["format"] = "json"
            return "json"
        return input_format

    raw_rows = properties.get("rows", "[]")
    try:
        rows = json.loads(raw_rows) if isinstance(raw_rows, str) else raw_rows
    except (json.JSONDecodeError, TypeError):
        rows = []
    if not isinstance(rows, list) or any(not isinstance(row, Mapping) for row in rows):
        rows = []
    properties["format"] = "json"
    properties["content"] = json.dumps([dict(row) for row in rows], indent=2, ensure_ascii=False)
    properties.pop("rows", None)
    return "json"


def parse_data_literal(text: Any, input_format: str) -> Any:
    """Parse an inert JSON or Python literal without executing user code."""
    raw = "" if text is None else str(text)
    if len(raw) > MAX_LITERAL_CHARACTERS:
        raise ValueError("Enter Data input is too large (maximum 1,000,000 characters)")
    if not raw.strip():
        raise ValueError("Enter Data requires a value")

    normalized_format = (input_format or "json").strip().lower()
    try:
        if normalized_format == "json":
            value = json.loads(raw)
        elif normalized_format == "python":
            value = ast.literal_eval(raw)
        else:
            raise ValueError(f"Enter Data does not support format {input_format!r}")
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Invalid JSON at line {exc.lineno}, column {exc.colno}: {exc.msg}"
        ) from exc
    except (MemoryError, RecursionError) as exc:
        raise ValueError("Enter Data literal is too deeply nested or too large to parse safely") from exc
    except (SyntaxError, ValueError) as exc:
        if normalized_format == "python":
            line = getattr(exc, "lineno", None)
            location = f" at line {line}" if line else ""
            message = getattr(exc, "msg", None) or str(exc)
            raise ValueError(f"Invalid Python literal{location}: {message}") from exc
        raise

    _validate_literal_shape(value)
    return value


def cache_schema_and_seed_input(properties: Dict[str, Any], schema_input: Any) -> List[Dict[str, Any]]:
    """Cache an input schema and seed one editable record when the node is empty.

    Schema propagation must not replace data the user has already entered.  Empty
    objects/lists are treated as the untouched defaults created with a new node.
    """
    schema = normalise_manual_schema(schema_input)
    properties["schema"] = json.dumps(schema)
    if not schema:
        return schema

    empty_record = {spec["name"]: None for spec in schema}
    input_format = migrate_legacy_table_input(properties)
    raw_content = properties.get("content", "")
    seedable = not str(raw_content or "").strip()
    if not seedable:
        try:
            current_value = parse_data_literal(raw_content, input_format)
        except ValueError:
            current_value = object()
        seedable = current_value is None or (
            isinstance(current_value, (Mapping, list, tuple, set, frozenset))
            and len(current_value) == 0
        )
    if seedable:
        records = [empty_record]
        if input_format == "json":
            properties["content"] = json.dumps(records, indent=2, ensure_ascii=False)
        else:
            properties["content"] = pprint.pformat(records, width=100, sort_dicts=False)
    return schema


def _validate_literal_shape(value: Any) -> None:
    item_count = 0
    stack = [(value, 0)]
    scalar_types = (type(None), bool, int, float, str, bytes)
    while stack:
        current, depth = stack.pop()
        if depth > MAX_LITERAL_DEPTH:
            raise ValueError(f"Enter Data nesting exceeds {MAX_LITERAL_DEPTH} levels")
        if isinstance(current, scalar_types):
            continue
        if isinstance(current, Mapping):
            item_count += len(current)
            stack.extend((key, depth + 1) for key in current.keys())
            stack.extend((item, depth + 1) for item in current.values())
        elif isinstance(current, (list, tuple, set, frozenset)):
            item_count += len(current)
            stack.extend((item, depth + 1) for item in current)
        else:
            raise ValueError(
                f"Enter Data supports literal values only; {type(current).__name__} is not supported"
            )
        if item_count > MAX_LITERAL_ITEMS:
            raise ValueError(f"Enter Data contains more than {MAX_LITERAL_ITEMS:,} items")


def literal_to_dataframe(value: Any, schema_input: Any = None) -> Optional[pd.DataFrame]:
    """Return a dataframe for record-shaped literals, otherwise ``None``."""
    schema = normalise_manual_schema(schema_input) if schema_input not in (None, "", []) else []

    if isinstance(value, list) and all(isinstance(row, Mapping) for row in value):
        rows = [dict(row) for row in value]
        if schema:
            return rows_to_dataframe(rows, schema)
        return pd.DataFrame(rows)

    if isinstance(value, Mapping) and value:
        columns: Dict[str, List[Any]] = {}
        expected_length: Optional[int] = None
        for name, column_values in value.items():
            if isinstance(column_values, (str, bytes, bytearray)) or not isinstance(column_values, Sequence):
                return None
            values = list(column_values)
            if expected_length is None:
                expected_length = len(values)
            elif len(values) != expected_length:
                return None
            columns[str(name)] = values
        frame = pd.DataFrame(columns)
        if schema:
            return rows_to_dataframe(frame.to_dict(orient="records"), schema)
        return frame

    return None


def build_dataframe_payload(
    frame: pd.DataFrame,
    schema_input: Any = None,
    *,
    dataset_name: str = "Entered data",
) -> Dict[str, Any]:
    schema = normalise_manual_schema(schema_input) if schema_input not in (None, "", []) else []
    problem_type = schema_input.get("problem_type") if isinstance(schema_input, Mapping) else None
    return {
        "data": frame,
        "target": None,
        "problem_type": problem_type,
        "dataset_id": "",
        "dataset_name": dataset_name,
        "raw_schema": schema,
        "preprocessors": [],
    }


def describe_data_value(value: Any) -> str:
    if isinstance(value, Mapping):
        return f"Object · {len(value)} key{'s' if len(value) != 1 else ''}"
    if isinstance(value, (list, tuple, set, frozenset)):
        return f"{type(value).__name__.title()} · {len(value)} item{'s' if len(value) != 1 else ''}"
    if value is None:
        return "Null"
    return type(value).__name__.title()
