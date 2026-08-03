"""Executors for focused statistical analysis nodes."""
from __future__ import annotations

from datetime import datetime
from math import sqrt
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from ..execution_types import NodeExecutionResult
from ..nodes import NodeInstance


def _dataframe_payload(inputs: Dict[str, Any], node_name: str) -> Tuple[Dict[str, Any], pd.DataFrame]:
    payload = inputs.get("dataframe")
    if not isinstance(payload, dict) or not isinstance(payload.get("data"), pd.DataFrame):
        raise ValueError(f"{node_name} requires a dataframe input")
    df = payload["data"]
    if df.empty:
        raise ValueError(f"{node_name} cannot analyze an empty dataframe")
    return payload, df


def _parse_float(value: Any, label: str, minimum: float, maximum: float) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be a number") from exc
    if not minimum <= parsed <= maximum:
        raise ValueError(f"{label} must be between {minimum} and {maximum}")
    return parsed


def _selected_numeric_columns(df: pd.DataFrame, raw_columns: Any, node_name: str) -> List[str]:
    numeric_columns = df.select_dtypes(include=[np.number]).columns.tolist()
    requested = [part.strip() for part in str(raw_columns or "").split(",") if part.strip()]
    if not requested:
        if not numeric_columns:
            raise ValueError(f"{node_name} requires at least one numeric column")
        return numeric_columns

    missing = [column for column in requested if column not in df.columns]
    non_numeric = [column for column in requested if column in df.columns and column not in numeric_columns]
    if missing:
        raise ValueError(f"Unknown column(s): {', '.join(missing)}")
    if non_numeric:
        raise ValueError(f"Non-numeric column(s) cannot be analyzed: {', '.join(non_numeric)}")
    return list(dict.fromkeys(requested))


def _finite_values(series: pd.Series) -> np.ndarray:
    values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
    return values[np.isfinite(values)]


def _format_number(value: Any) -> str:
    if value is None:
        return "N/A"
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not np.isfinite(numeric):
        return "N/A"
    return f"{numeric:.6g}"


class StatisticsExecMixin:
    """Focused analysis executors that return structured and console-friendly results."""

    def _exec_correlation_analysis(
        self, instance: NodeInstance, inputs: Dict[str, Any]
    ) -> NodeExecutionResult:
        from scipy import stats as scipy_stats

        payload, df = _dataframe_payload(inputs, "Correlation Analysis")
        columns = _selected_numeric_columns(df, instance.properties.get("columns", ""), "Correlation Analysis")
        if len(columns) < 2:
            raise ValueError("Correlation Analysis requires at least two numeric columns")

        method = str(instance.properties.get("method", "pearson") or "pearson").lower()
        if method not in {"pearson", "spearman", "kendall"}:
            raise ValueError("Correlation method must be pearson, spearman, or kendall")
        threshold = _parse_float(
            instance.properties.get("min_absolute_correlation", "0.3"),
            "Minimum absolute correlation",
            0.0,
            1.0,
        )
        try:
            top_pairs = max(1, int(instance.properties.get("top_pairs", "10")))
        except (TypeError, ValueError) as exc:
            raise ValueError("Top pairs must be a positive integer") from exc

        matrix = df[columns].corr(method=method, min_periods=2)
        pairs: List[Dict[str, Any]] = []
        for left_index, left in enumerate(columns):
            for right in columns[left_index + 1 :]:
                pair = df[[left, right]].replace([np.inf, -np.inf], np.nan).dropna()
                coefficient = matrix.at[left, right]
                if pair.shape[0] < 2 or pd.isna(coefficient) or abs(float(coefficient)) < threshold:
                    continue

                p_value = None
                try:
                    if method == "pearson":
                        _, p_value = scipy_stats.pearsonr(pair[left], pair[right])
                    elif method == "spearman":
                        _, p_value = scipy_stats.spearmanr(pair[left], pair[right])
                    else:
                        _, p_value = scipy_stats.kendalltau(pair[left], pair[right])
                except (ValueError, FloatingPointError):
                    p_value = None

                pairs.append(
                    {
                        "column_a": left,
                        "column_b": right,
                        "coefficient": float(coefficient),
                        "absolute_coefficient": abs(float(coefficient)),
                        "p_value": float(p_value) if p_value is not None and np.isfinite(p_value) else None,
                        "sample_size": int(pair.shape[0]),
                    }
                )

        pairs.sort(key=lambda item: item["absolute_coefficient"], reverse=True)
        pairs = pairs[:top_pairs]
        result = {
            "method": method,
            "columns": columns,
            "matrix": matrix.to_dict(orient="index"),
            "strongest_pairs": pairs,
            "minimum_absolute_correlation": threshold,
        }

        lines = [
            f"[{datetime.now().strftime('%H:%M:%S')}] Correlation Analysis",
            "=" * 60,
            f">>> Method: {method.title()}",
            f">>> Columns: {len(columns)} | Rows: {len(df)}",
            f">>> Showing {len(pairs)} pair(s) with |correlation| >= {threshold:g}",
            "",
        ]
        if not pairs:
            lines.append("No column pairs met the selected threshold.")
        else:
            for pair in pairs:
                p_text = _format_number(pair["p_value"])
                lines.append(
                    f"{pair['column_a']} <-> {pair['column_b']}: "
                    f"r={pair['coefficient']:.4f}, p={p_text}, n={pair['sample_size']}"
                )

        return NodeExecutionResult(
            outputs={
                "dataframe": payload,
                "correlations": result,
                "console_output": "\n".join(lines),
            }
        )

    def _exec_distribution_analysis(
        self, instance: NodeInstance, inputs: Dict[str, Any]
    ) -> NodeExecutionResult:
        from scipy import stats as scipy_stats

        payload, df = _dataframe_payload(inputs, "Distribution Analysis")
        columns = _selected_numeric_columns(df, instance.properties.get("columns", ""), "Distribution Analysis")
        requested_test = str(instance.properties.get("normality_test", "auto") or "auto").lower()
        if requested_test not in {"auto", "shapiro", "dagostino", "none"}:
            raise ValueError("Normality test must be auto, shapiro, dagostino, or none")
        alpha = _parse_float(instance.properties.get("alpha", "0.05"), "Alpha", 0.0001, 0.5)

        distributions: Dict[str, Dict[str, Any]] = {}
        lines = [
            f"[{datetime.now().strftime('%H:%M:%S')}] Distribution Analysis",
            "=" * 60,
            f">>> Columns: {len(columns)} | Rows: {len(df)} | Alpha: {alpha:g}",
            "",
        ]

        for column in columns:
            values = _finite_values(df[column])
            count = int(values.size)
            invalid_count = int(len(df) - count)
            if count == 0:
                distributions[column] = {"count": 0, "missing_or_non_finite": invalid_count}
                lines.append(f"{column}: no finite values")
                continue

            q1, median, q3 = np.quantile(values, [0.25, 0.5, 0.75])
            column_result: Dict[str, Any] = {
                "count": count,
                "missing_or_non_finite": invalid_count,
                "mean": float(np.mean(values)),
                "median": float(median),
                "std_dev": float(np.std(values, ddof=1)) if count > 1 else None,
                "min": float(np.min(values)),
                "max": float(np.max(values)),
                "q1": float(q1),
                "q3": float(q3),
                "iqr": float(q3 - q1),
                "skewness": float(scipy_stats.skew(values, bias=False)) if count >= 3 else None,
                "excess_kurtosis": float(scipy_stats.kurtosis(values, fisher=True, bias=False)) if count >= 4 else None,
            }

            test_name = requested_test
            if test_name == "auto":
                test_name = "shapiro" if count <= 5000 else "dagostino"

            normality: Dict[str, Any] = {"test": test_name, "alpha": alpha}
            if test_name == "none":
                normality["performed"] = False
            elif test_name == "shapiro" and count >= 3:
                sample = values
                sampled = False
                if count > 5000:
                    sample = values[np.linspace(0, count - 1, 5000, dtype=int)]
                    sampled = True
                statistic, p_value = scipy_stats.shapiro(sample)
                normality.update(
                    {
                        "performed": True,
                        "statistic": float(statistic),
                        "p_value": float(p_value),
                        "appears_normal": bool(p_value >= alpha),
                        "sample_size": int(sample.size),
                        "sampled": sampled,
                    }
                )
            elif test_name == "dagostino" and count >= 8:
                statistic, p_value = scipy_stats.normaltest(values)
                normality.update(
                    {
                        "performed": True,
                        "statistic": float(statistic),
                        "p_value": float(p_value),
                        "appears_normal": bool(p_value >= alpha),
                        "sample_size": count,
                    }
                )
            else:
                normality.update(
                    {
                        "performed": False,
                        "reason": "Shapiro requires at least 3 values; D'Agostino requires at least 8",
                    }
                )

            column_result["normality"] = normality
            distributions[column] = column_result
            normality_text = "not tested"
            if normality.get("performed"):
                normality_text = (
                    f"{test_name}, p={_format_number(normality.get('p_value'))}, "
                    f"appears_normal={normality.get('appears_normal')}"
                )
            lines.extend(
                [
                    f">>> {column}",
                    f"    n={count}, missing/non-finite={invalid_count}",
                    f"    mean={_format_number(column_result['mean'])}, median={_format_number(column_result['median'])}, std={_format_number(column_result['std_dev'])}",
                    f"    skew={_format_number(column_result['skewness'])}, excess kurtosis={_format_number(column_result['excess_kurtosis'])}",
                    f"    normality: {normality_text}",
                    "",
                ]
            )

        result = {"alpha": alpha, "columns": columns, "distributions": distributions}
        return NodeExecutionResult(
            outputs={
                "dataframe": payload,
                "distributions": result,
                "console_output": "\n".join(lines),
            }
        )

    def _exec_relationship_test(
        self, instance: NodeInstance, inputs: Dict[str, Any]
    ) -> NodeExecutionResult:
        from scipy import stats as scipy_stats

        payload, df = _dataframe_payload(inputs, "Relationship Test")
        column_a = str(instance.properties.get("column_a", "") or "").strip()
        column_b = str(instance.properties.get("column_b", "") or "").strip()
        if not column_a or not column_b:
            raise ValueError("Relationship Test requires Column A and Column B")
        if column_a == column_b:
            raise ValueError("Column A and Column B must be different")
        missing = [column for column in (column_a, column_b) if column not in df.columns]
        if missing:
            raise ValueError(f"Unknown column(s): {', '.join(missing)}")

        alpha = _parse_float(instance.properties.get("alpha", "0.05"), "Alpha", 0.0001, 0.5)
        requested_test = str(instance.properties.get("test", "auto") or "auto").lower()
        supported = {"auto", "pearson", "spearman", "independent_t", "mann_whitney", "chi_square", "one_way_anova"}
        if requested_test not in supported:
            raise ValueError(f"Unsupported relationship test: {requested_test}")

        is_a_numeric = pd.api.types.is_numeric_dtype(df[column_a])
        is_b_numeric = pd.api.types.is_numeric_dtype(df[column_b])
        test_name = requested_test
        if test_name == "auto":
            if is_a_numeric and is_b_numeric:
                test_name = "pearson"
            elif is_a_numeric != is_b_numeric:
                group_column = column_b if is_a_numeric else column_a
                group_count = int(df[group_column].dropna().nunique())
                test_name = "independent_t" if group_count == 2 else "one_way_anova"
            else:
                test_name = "chi_square"

        result: Dict[str, Any] = {
            "test": test_name,
            "requested_test": requested_test,
            "column_a": column_a,
            "column_b": column_b,
            "alpha": alpha,
        }

        if test_name in {"pearson", "spearman"}:
            pair = df[[column_a, column_b]].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
            if pair.shape[0] < 3:
                raise ValueError(f"{test_name.title()} correlation requires at least 3 paired numeric values")
            if pair[column_a].nunique() < 2 or pair[column_b].nunique() < 2:
                raise ValueError("Correlation cannot be computed for a constant column")
            if test_name == "pearson":
                statistic, p_value = scipy_stats.pearsonr(pair[column_a], pair[column_b])
            else:
                statistic, p_value = scipy_stats.spearmanr(pair[column_a], pair[column_b])
            result.update(
                {
                    "statistic_name": "correlation",
                    "statistic": float(statistic),
                    "p_value": float(p_value),
                    "sample_size": int(pair.shape[0]),
                    "effect_size": float(statistic),
                    "effect_size_name": "r",
                }
            )
        elif test_name == "chi_square":
            table = pd.crosstab(df[column_a], df[column_b])
            if table.shape[0] < 2 or table.shape[1] < 2:
                raise ValueError("Chi-square requires at least two categories in each column")
            statistic, p_value, degrees_freedom, expected = scipy_stats.chi2_contingency(table)
            denominator = int(table.to_numpy().sum()) * min(table.shape[0] - 1, table.shape[1] - 1)
            cramers_v = sqrt(float(statistic) / denominator) if denominator > 0 else None
            result.update(
                {
                    "statistic_name": "chi_square",
                    "statistic": float(statistic),
                    "p_value": float(p_value),
                    "degrees_freedom": int(degrees_freedom),
                    "sample_size": int(table.to_numpy().sum()),
                    "effect_size": cramers_v,
                    "effect_size_name": "cramers_v",
                    "contingency_table": table.to_dict(orient="index"),
                    "minimum_expected_frequency": float(np.min(expected)),
                }
            )
        else:
            numeric_column, group_column = self._resolve_numeric_and_group_columns(
                df, column_a, column_b, test_name
            )
            grouped_values: List[Tuple[Any, np.ndarray]] = []
            for group_name, group_data in df[[numeric_column, group_column]].dropna().groupby(group_column, observed=True):
                values = _finite_values(group_data[numeric_column])
                if values.size:
                    grouped_values.append((group_name, values))

            if test_name in {"independent_t", "mann_whitney"} and len(grouped_values) != 2:
                raise ValueError(f"{test_name} requires exactly two non-empty groups")
            if test_name == "one_way_anova" and len(grouped_values) < 2:
                raise ValueError("One-way ANOVA requires at least two non-empty groups")
            if any(values.size < 2 for _, values in grouped_values):
                raise ValueError("Each group must contain at least two numeric values")

            group_summary = {
                str(name): {"count": int(values.size), "mean": float(np.mean(values)), "median": float(np.median(values))}
                for name, values in grouped_values
            }
            result.update({"numeric_column": numeric_column, "group_column": group_column, "groups": group_summary})

            if test_name == "independent_t":
                first, second = grouped_values[0][1], grouped_values[1][1]
                statistic, p_value = scipy_stats.ttest_ind(first, second, equal_var=False)
                pooled_denominator = first.size + second.size - 2
                pooled_variance = (
                    ((first.size - 1) * np.var(first, ddof=1) + (second.size - 1) * np.var(second, ddof=1))
                    / pooled_denominator
                )
                effect = (np.mean(first) - np.mean(second)) / sqrt(pooled_variance) if pooled_variance > 0 else None
                statistic_name, effect_name = "welch_t", "cohens_d"
            elif test_name == "mann_whitney":
                first, second = grouped_values[0][1], grouped_values[1][1]
                statistic, p_value = scipy_stats.mannwhitneyu(first, second, alternative="two-sided")
                effect = 1.0 - (2.0 * float(statistic)) / (first.size * second.size)
                statistic_name, effect_name = "u", "rank_biserial"
            else:
                arrays = [values for _, values in grouped_values]
                statistic, p_value = scipy_stats.f_oneway(*arrays)
                group_count = len(arrays)
                sample_size = sum(array.size for array in arrays)
                denominator = float(statistic) * (group_count - 1) + (sample_size - group_count)
                effect = (float(statistic) * (group_count - 1) / denominator) if denominator > 0 else None
                statistic_name, effect_name = "f", "eta_squared"
            result.update(
                {
                    "statistic_name": statistic_name,
                    "statistic": float(statistic),
                    "p_value": float(p_value),
                    "sample_size": int(sum(values.size for _, values in grouped_values)),
                    "effect_size": float(effect) if effect is not None else None,
                    "effect_size_name": effect_name,
                }
            )

        p_value = result.get("p_value")
        result["significant"] = bool(p_value is not None and np.isfinite(p_value) and p_value < alpha)
        result["conclusion"] = (
            "Evidence of a relationship/difference at the selected alpha."
            if result["significant"]
            else "No statistically significant relationship/difference at the selected alpha."
        )

        lines = [
            f"[{datetime.now().strftime('%H:%M:%S')}] Relationship Test",
            "=" * 60,
            f">>> Columns: {column_a} and {column_b}",
            f">>> Test: {test_name}",
            f">>> Statistic ({result.get('statistic_name')}): {_format_number(result.get('statistic'))}",
            f">>> p-value: {_format_number(result.get('p_value'))} | alpha: {alpha:g}",
            f">>> Significant: {result['significant']}",
        ]
        if result.get("effect_size_name"):
            lines.append(
                f">>> Effect size ({result['effect_size_name']}): {_format_number(result.get('effect_size'))}"
            )
        lines.extend(["", result["conclusion"]])

        return NodeExecutionResult(
            outputs={
                "dataframe": payload,
                "test_result": result,
                "console_output": "\n".join(lines),
            }
        )

    @staticmethod
    def _resolve_numeric_and_group_columns(
        df: pd.DataFrame, column_a: str, column_b: str, test_name: str
    ) -> Tuple[str, str]:
        is_a_numeric = pd.api.types.is_numeric_dtype(df[column_a])
        is_b_numeric = pd.api.types.is_numeric_dtype(df[column_b])
        if is_a_numeric != is_b_numeric:
            return (column_a, column_b) if is_a_numeric else (column_b, column_a)

        if is_a_numeric and is_b_numeric:
            unique_a = int(df[column_a].nunique(dropna=True))
            unique_b = int(df[column_b].nunique(dropna=True))
            maximum_groups = 2 if test_name in {"independent_t", "mann_whitney"} else 50
            if 2 <= unique_a <= maximum_groups and unique_a < unique_b:
                return column_b, column_a
            if 2 <= unique_b <= maximum_groups and unique_b < unique_a:
                return column_a, column_b

        raise ValueError(
            f"{test_name} requires one numeric measurement column and one categorical/group column"
        )
