from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd


OPENML_DATA_TYPES = {"nominal", "numeric", "string", "date"}


@dataclass
class OpenMLFeatureProfile:
    index: int
    name: str
    data_type: str
    dtype: str
    number_missing_values: int
    nominal_values: Optional[List[str]] = None
    role: str = "feature"
    kind: str = "categorical"
    unique_count: int = 0
    unique_ratio: float = 0.0
    missing_ratio: float = 0.0
    is_id_like: bool = False

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        if data["nominal_values"] is None:
            data["nominal_values"] = []
        if data["data_type"] == "nominal":
            data["options"] = list(data["nominal_values"])
        return data


def build_openml_feature_profile(
    df: pd.DataFrame,
    target_column: Optional[str] = None,
    *,
    max_nominal_values: int = 100,
) -> List[Dict[str, Any]]:
    """Return OpenML-style feature metadata for a dataframe.

    OpenML feature data_type values follow ARFF terminology:
    ``nominal``, ``numeric``, ``string``, and ``date``.
    The extra ``kind`` and ``role`` fields preserve Mielin compatibility.
    """
    profiles: List[Dict[str, Any]] = []
    row_count = max(len(df), 1)
    for index, column in enumerate(df.columns):
        series = df[column]
        non_null = series.dropna()
        missing = int(series.isna().sum())
        unique_count = int(non_null.nunique(dropna=True))
        unique_ratio = float(unique_count / max(len(non_null), 1)) if len(non_null) else 0.0
        role = "target" if target_column and column == target_column else "feature"
        data_type = infer_openml_data_type(series)
        is_id_like = _is_id_like(series, unique_ratio, role)

        nominal_values: Optional[List[str]] = None
        if data_type == "nominal":
            nominal_values = [
                str(value)
                for value in non_null.drop_duplicates().head(max_nominal_values).tolist()
            ]

        kind = _mielin_kind(data_type, series, unique_count)
        if is_id_like and role != "target":
            kind = "id_like"

        profiles.append(
            OpenMLFeatureProfile(
                index=index,
                name=str(column),
                data_type=data_type,
                dtype=str(series.dtype),
                number_missing_values=missing,
                nominal_values=nominal_values,
                role=role,
                kind=kind,
                unique_count=unique_count,
                unique_ratio=round(unique_ratio, 6),
                missing_ratio=round(missing / row_count, 6),
                is_id_like=is_id_like,
            ).to_dict()
        )
    return profiles


def build_dataset_meta_features(
    df: pd.DataFrame,
    target_column: Optional[str] = None,
) -> Dict[str, Any]:
    """Summarise a dataset for optimization-memory and meta-learning use.

    v2 adds statistical moments, correlation structure, target statistics,
    log-scale geometry features, and high-cardinality indicators.
    Use ``meta_feature_version`` to distinguish v1 (no key) from v2 rows.
    """
    features = build_openml_feature_profile(df, target_column)
    feature_only = [f for f in features if f["role"] != "target"]
    n_rows = int(len(df))
    n_cols = int(len(feature_only))
    type_counts = {
        data_type: sum(1 for f in feature_only if f["data_type"] == data_type)
        for data_type in sorted(OPENML_DATA_TYPES)
    }
    kind_counts = {
        kind: sum(1 for f in feature_only if f["kind"] == kind)
        for kind in ("numeric", "categorical", "string", "date", "boolean", "id_like")
    }
    total_cells = max(int(df.shape[0] * df.shape[1]), 1)
    missing_cells = int(df.isna().sum().sum())

    target_meta = next((f for f in features if f["role"] == "target"), None)

    meta: Dict[str, Any] = {
        "meta_feature_version": 2,
        "n_rows": n_rows,
        "n_features": n_cols,
        "n_columns_total": int(df.shape[1]),
        "missing_ratio": round(missing_cells / total_cells, 6),
        "openml_type_counts": type_counts,
        "mielin_kind_counts": kind_counts,
        "numeric_ratio": round(type_counts.get("numeric", 0) / max(n_cols, 1), 6),
        "nominal_ratio": round(type_counts.get("nominal", 0) / max(n_cols, 1), 6),
        "target": target_meta,
    }

    # ── 1.4  Log-scale geometry ──────────────────────────────────────────────
    meta["log_n_rows"] = round(math.log10(max(n_rows, 1)), 6)
    meta["log_n_features"] = round(math.log10(max(n_cols, 1)), 6)
    meta["rows_per_feature"] = round(n_rows / max(n_cols, 1), 4)
    n_features_with_missing = int(
        sum(1 for f in feature_only if f.get("missing_ratio", 0.0) > 0.0)
    )
    meta["frac_missing_features"] = round(n_features_with_missing / max(n_cols, 1), 6)

    # ── 1.1  Statistical moments of numeric features ─────────────────────────
    numeric_col_names = [f["name"] for f in feature_only if f["data_type"] == "numeric"]
    try:
        if numeric_col_names:
            num_df = df[numeric_col_names].apply(pd.to_numeric, errors="coerce")
            skews = num_df.skew(numeric_only=True).abs().dropna()
            kurts = num_df.kurt(numeric_only=True).dropna()
            meta["numeric_mean_skewness"] = round(float(skews.mean()), 6) if len(skews) else None
            meta["numeric_mean_kurtosis"] = round(float(kurts.mean()), 6) if len(kurts) else None
            meta["numeric_frac_skewed"] = round(float((skews > 1.0).mean()), 6) if len(skews) else None
        else:
            meta["numeric_mean_skewness"] = None
            meta["numeric_mean_kurtosis"] = None
            meta["numeric_frac_skewed"] = None
    except Exception:
        meta["numeric_mean_skewness"] = None
        meta["numeric_mean_kurtosis"] = None
        meta["numeric_frac_skewed"] = None

    # ── 1.2  Feature correlation structure ───────────────────────────────────
    try:
        if len(numeric_col_names) >= 2:
            # Cap at 50 columns for speed
            sample_cols = numeric_col_names[:50]
            corr_df = df[sample_cols].apply(pd.to_numeric, errors="coerce")
            corr_matrix = corr_df.corr().abs()
            # Upper-triangle only, exclude diagonal
            n = len(corr_matrix)
            mask = np.triu(np.ones((n, n), dtype=bool), k=1)
            upper = corr_matrix.values[mask]
            upper = upper[~np.isnan(upper)]
            if len(upper):
                meta["numeric_mean_abs_corr"] = round(float(upper.mean()), 6)
                meta["numeric_frac_corr_gt50"] = round(float((upper > 0.5).mean()), 6)
            else:
                meta["numeric_mean_abs_corr"] = None
                meta["numeric_frac_corr_gt50"] = None
        else:
            meta["numeric_mean_abs_corr"] = None
            meta["numeric_frac_corr_gt50"] = None
    except Exception:
        meta["numeric_mean_abs_corr"] = None
        meta["numeric_frac_corr_gt50"] = None

    # ── 1.3  Target statistics ────────────────────────────────────────────────
    try:
        if target_column and target_column in df.columns:
            t = df[target_column].dropna()
            is_numeric_target = pd.api.types.is_numeric_dtype(t)
            n_unique_target = int(t.nunique(dropna=True))
            # Heuristic: treat as classification if low cardinality or non-numeric
            is_clf = (not is_numeric_target) or (
                n_unique_target <= min(20, max(2, int(len(t) * 0.05)))
            )
            if is_clf:
                counts = t.astype(str).value_counts()
                meta["target_n_classes"] = int(len(counts))
                meta["target_imbalance_ratio"] = (
                    round(float(counts.iloc[0] / max(counts.iloc[-1], 1)), 4)
                    if len(counts) >= 2
                    else 1.0
                )
                probs = counts / counts.sum()
                entropy = float(-(probs * np.log2(probs + 1e-12)).sum())
                max_entropy = math.log2(max(len(counts), 2))
                meta["target_entropy"] = round(entropy / max_entropy, 6)
                meta["target_skewness"] = None
                meta["target_cv"] = None
            else:
                meta["target_n_classes"] = None
                meta["target_imbalance_ratio"] = None
                meta["target_entropy"] = None
                t_num = pd.to_numeric(t, errors="coerce").dropna()
                meta["target_skewness"] = round(float(t_num.skew()), 6) if len(t_num) else None
                mean_t = float(t_num.mean())
                meta["target_cv"] = (
                    round(float(t_num.std() / abs(mean_t)), 6) if mean_t != 0 and len(t_num) else None
                )
        else:
            for k in ("target_n_classes", "target_imbalance_ratio", "target_entropy",
                      "target_skewness", "target_cv"):
                meta[k] = None
    except Exception:
        for k in ("target_n_classes", "target_imbalance_ratio", "target_entropy",
                  "target_skewness", "target_cv"):
            meta[k] = None

    # ── 1.5  High-cardinality categorical indicators ─────────────────────────
    try:
        cat_features = [f for f in feature_only if f["data_type"] == "nominal" and not f.get("is_id_like")]
        if cat_features:
            unique_counts = [f["unique_count"] for f in cat_features]
            meta["max_cat_cardinality"] = int(max(unique_counts))
            meta["frac_high_cardinality"] = round(
                sum(1 for u in unique_counts if u > 20) / len(unique_counts), 6
            )
        else:
            meta["max_cat_cardinality"] = 0
            meta["frac_high_cardinality"] = 0.0
    except Exception:
        meta["max_cat_cardinality"] = None
        meta["frac_high_cardinality"] = None

    return meta



def infer_openml_data_type(series: pd.Series) -> str:
    if pd.api.types.is_bool_dtype(series):
        return "nominal"
    if pd.api.types.is_numeric_dtype(series):
        return "numeric"
    if pd.api.types.is_datetime64_any_dtype(series):
        return "date"
    if isinstance(series.dtype, pd.CategoricalDtype):
        return "nominal"

    non_null = series.dropna()
    if non_null.empty:
        return "string"

    if _looks_datetime(non_null):
        return "date"

    unique_count = int(non_null.nunique(dropna=True))
    unique_ratio = unique_count / max(len(non_null), 1)
    avg_length = float(non_null.astype(str).str.len().mean())
    if unique_count <= 2:
        return "nominal"
    if unique_count <= 50 and unique_ratio <= 0.5:
        return "nominal"
    if avg_length <= 32 and unique_ratio <= 0.2:
        return "nominal"
    return "string"


def _mielin_kind(data_type: str, series: pd.Series, unique_count: int) -> str:
    if data_type == "numeric":
        non_null = series.dropna()
        if unique_count <= 2 and set(non_null.unique()).issubset({0, 1, True, False}):
            return "boolean"
        return "numeric"
    if data_type == "nominal":
        if pd.api.types.is_bool_dtype(series):
            return "boolean"
        return "categorical"
    if data_type == "date":
        return "date"
    return "string"


def _looks_datetime(series: pd.Series) -> bool:
    sample = series.astype(str).head(100)
    if sample.empty:
        return False
    # pandas 2 made strict format inference the default and pandas 3 removed
    # the deprecated ``infer_datetime_format`` argument entirely. ``mixed``
    # keeps this heuristic tolerant of columns containing multiple date forms.
    parsed = pd.to_datetime(sample, errors="coerce", format="mixed")
    return float(parsed.notna().mean()) >= 0.8


def _is_id_like(series: pd.Series, unique_ratio: float, role: str) -> bool:
    if role == "target" or len(series) < 20:
        return False
    name = str(series.name).lower()
    if name in {"id", "uuid", "guid"} or name.endswith("_id") or name.endswith("id"):
        return unique_ratio >= 0.9
    if unique_ratio < 0.98:
        return False
    if pd.api.types.is_numeric_dtype(series):
        non_null = series.dropna()
        return bool(non_null.is_monotonic_increasing or non_null.is_monotonic_decreasing)
    return True
