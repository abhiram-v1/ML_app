"""
Data Profiler - Detects data quality issues without modifying data.

This module implements a modular detector system for identifying common
dataset problems. All detectors follow the BaseDetector pattern and emit
structured findings that can be displayed in the UI.
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import dataclass, field, asdict
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd


class Severity(Enum):
    """Severity levels for findings."""
    INFO = "info"
    WARNING = "warning"
    CRITICAL = "critical"


@dataclass
class ProfilerFinding:
    """A single finding from a detector."""
    level: str  # "column" or "dataset"
    column: Optional[str] = None
    issue_type: str = ""
    severity: str = "info"
    summary: str = ""
    details: Dict[str, Any] = field(default_factory=dict)
    recommended_actions: List[str] = field(default_factory=list)
    suggested_nodes: List[str] = field(default_factory=list)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return asdict(self)


@dataclass
class ProfilerFindings:
    """Collection of all findings from profiler run."""
    findings: List[ProfilerFinding] = field(default_factory=list)
    timestamp: str = ""
    dataset_shape: tuple[int, int] = (0, 0)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "findings": [f.to_dict() for f in self.findings],
            "timestamp": self.timestamp,
            "dataset_shape": list(self.dataset_shape),
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> ProfilerFindings:
        """Create from dictionary."""
        findings = [ProfilerFinding(**f) for f in data.get("findings", [])]
        shape = tuple(data.get("dataset_shape", [0, 0]))
        return cls(
            findings=findings,
            timestamp=data.get("timestamp", ""),
            dataset_shape=shape,
        )


class BaseDetector(ABC):
    """Base class for all detectors."""
    
    def __init__(self, rules: Dict[str, Any]) -> None:
        self.rules = rules
    
    @abstractmethod
    def detect(self, df: pd.DataFrame) -> List[ProfilerFinding]:
        """Detect issues and return findings."""
        pass


class TypeDetector(BaseDetector):
    """Detects column types and mixed-type issues."""
    
    def detect(self, df: pd.DataFrame) -> List[ProfilerFinding]:
        findings = []
        rules = self.rules.get("type_detection", {})
        numeric_ratio_threshold = rules.get("numeric_success_ratio", 0.95)
        datetime_formats = rules.get("datetime_formats", [])
        
        for col in df.columns:
            col_data = df[col].dropna()
            if len(col_data) == 0:
                continue
            
            # Try to detect type
            detected_type, confidence = self._detect_column_type(
                col_data, numeric_ratio_threshold, datetime_formats
            )
            
            # Check for mixed types
            if detected_type == "mixed":
                findings.append(ProfilerFinding(
                    level="column",
                    column=col,
                    issue_type="MIXED_TYPE",
                    severity=Severity.WARNING.value,
                    summary=f"Column '{col}' contains mixed data types",
                    details={
                        "confidence": confidence,
                        "examples": self._get_mixed_examples(col_data, rules.get("max_examples", 5))
                    },
                    recommended_actions=[
                        "Review and clean data before encoding",
                        "Separate numeric and text values",
                        "Use appropriate encoding strategy"
                    ],
                    suggested_nodes=["Categorical Feature Encoding", "Missing Values"]
                ))
        
        return findings
    
    def _detect_column_type(
        self,
        col_data: pd.Series,
        numeric_threshold: float,
        datetime_formats: List[str]
    ) -> tuple[str, float]:
        """Detect column type with confidence score."""
        dtype = col_data.dtype
        
        # Numeric
        if pd.api.types.is_numeric_dtype(dtype):
            return "numeric", 1.0
        
        # Datetime
        if pd.api.types.is_datetime64_any_dtype(dtype):
            return "datetime", 1.0
        
        # Try to parse as numeric
        numeric_count = 0
        total = len(col_data)
        for val in col_data:
            try:
                float(str(val))
                numeric_count += 1
            except (ValueError, TypeError):
                pass
        
        numeric_ratio = numeric_count / total if total > 0 else 0
        if numeric_ratio >= numeric_threshold:
            return "mixed", numeric_ratio
        
        # Try datetime parsing
        datetime_count = 0
        for val in col_data.head(100):  # Sample for performance
            for fmt in datetime_formats:
                try:
                    pd.to_datetime(str(val), format=fmt)
                    datetime_count += 1
                    break
                except (ValueError, TypeError):
                    continue
        
        if datetime_count > 0.5 * min(100, len(col_data)):
            return "datetime", datetime_count / min(100, len(col_data))
        
        # Categorical or text
        unique_ratio = col_data.nunique() / len(col_data) if len(col_data) > 0 else 0
        if unique_ratio < 0.5:
            return "categorical", 1.0 - unique_ratio
        
        return "text", 0.5
    
    def _get_mixed_examples(self, col_data: pd.Series, max_examples: int) -> List[str]:
        """Get examples showing mixed types."""
        examples = []
        seen_types = set()
        
        for val in col_data:
            if len(examples) >= max_examples:
                break
            
            val_str = str(val)
            val_type = type(val).__name__
            
            if val_type not in seen_types:
                examples.append(f"{val_str} ({val_type})")
                seen_types.add(val_type)
        
        return examples


class IDColumnDetector(BaseDetector):
    """Detects ID-like columns (high uniqueness, monotonic)."""
    
    def detect(self, df: pd.DataFrame) -> List[ProfilerFinding]:
        findings = []
        rules = self.rules.get("id_column_detection", {})
        unique_threshold = rules.get("unique_ratio_threshold", 0.98)
        min_rows = rules.get("min_rows", 50)
        check_monotonic = rules.get("monotonic_check", True)
        
        if len(df) < min_rows:
            return findings
        
        for col in df.columns:
            col_data = df[col].dropna()
            if len(col_data) < min_rows:
                continue
            
            unique_ratio = col_data.nunique() / len(col_data)
            
            if unique_ratio >= unique_threshold:
                is_monotonic = False
                if check_monotonic and pd.api.types.is_numeric_dtype(col_data):
                    is_monotonic = (
                        col_data.is_monotonic_increasing or
                        col_data.is_monotonic_decreasing
                    )
                
                findings.append(ProfilerFinding(
                    level="column",
                    column=col,
                    issue_type="ID_LIKE_COLUMN",
                    severity=Severity.INFO.value,
                    summary=f"Column '{col}' appears to be an ID or index",
                    details={
                        "unique_ratio": round(unique_ratio, 3),
                        "is_monotonic": is_monotonic,
                        "unique_count": col_data.nunique(),
                        "total_count": len(col_data)
                    },
                    recommended_actions=[
                        "Exclude from feature set",
                        "Use as index only",
                        "Remove before modeling"
                    ],
                    suggested_nodes=["Drop Columns", "Select Columns"]
                ))
        
        return findings


class ConstantColumnDetector(BaseDetector):
    """Detects constant or near-constant columns."""
    
    def detect(self, df: pd.DataFrame) -> List[ProfilerFinding]:
        findings = []
        rules = self.rules.get("constant_column_detection", {})
        dominant_threshold = rules.get("dominant_value_ratio", 0.995)
        variance_threshold = rules.get("variance_threshold", 0.0001)
        min_rows = rules.get("min_rows", 10)
        
        for col in df.columns:
            col_data = df[col].dropna()
            if len(col_data) < min_rows:
                continue
            
            # Check for constant (single value)
            if col_data.nunique() == 1:
                findings.append(ProfilerFinding(
                    level="column",
                    column=col,
                    issue_type="CONSTANT_COLUMN",
                    severity=Severity.CRITICAL.value,
                    summary=f"Column '{col}' contains only one unique value",
                    details={
                        "unique_value": str(col_data.iloc[0]),
                        "count": len(col_data)
                    },
                    recommended_actions=[
                        "Remove column",
                        "Drop before modeling"
                    ],
                    suggested_nodes=["Drop Columns"]
                ))
                continue
            
            # Check for near-constant (dominant value)
            value_counts = col_data.value_counts()
            dominant_ratio = value_counts.iloc[0] / len(col_data)
            
            if dominant_ratio >= dominant_threshold:
                findings.append(ProfilerFinding(
                    level="column",
                    column=col,
                    issue_type="NEAR_CONSTANT_COLUMN",
                    severity=Severity.WARNING.value,
                    summary=f"Column '{col}' is nearly constant ({dominant_ratio:.1%} same value)",
                    details={
                        "dominant_value": str(value_counts.index[0]),
                        "dominant_ratio": round(dominant_ratio, 3),
                        "unique_count": col_data.nunique()
                    },
                    recommended_actions=[
                        "Consider removing if variance is too low",
                        "Check if column is meaningful"
                    ],
                    suggested_nodes=["Drop Columns"]
                ))
            
            # Check variance for numeric columns
            if pd.api.types.is_numeric_dtype(col_data):
                variance = col_data.var()
                if variance < variance_threshold:
                    findings.append(ProfilerFinding(
                        level="column",
                        column=col,
                        issue_type="LOW_VARIANCE",
                        severity=Severity.WARNING.value,
                        summary=f"Column '{col}' has very low variance",
                        details={
                            "variance": round(variance, 6),
                            "std": round(col_data.std(), 6)
                        },
                        recommended_actions=[
                            "Consider feature scaling",
                            "Evaluate if column is needed"
                        ],
                        suggested_nodes=["Feature Scaling and Normalization"]
                    ))
        
        return findings


class InvalidRangeDetector(BaseDetector):
    """Detects values outside expected ranges."""
    
    def detect(self, df: pd.DataFrame) -> List[ProfilerFinding]:
        findings = []
        rules = self.rules.get("invalid_ranges", {})
        
        for col in df.columns:
            col_data = df[col].dropna()
            if len(col_data) == 0:
                continue
            
            # Check semantic ranges based on column name
            col_lower = col.lower()
            range_config = None
            
            for key, range_def in rules.items():
                if key in col_lower:
                    range_config = range_def
                    break
            
            if not range_config:
                # Generic checks for numeric columns
                if pd.api.types.is_numeric_dtype(col_data):
                    if (col_data < 0).any():
                        findings.append(ProfilerFinding(
                            level="column",
                            column=col,
                            issue_type="NEGATIVE_VALUES",
                            severity=Severity.WARNING.value,
                            summary=f"Column '{col}' contains negative values",
                            details={
                                "min": float(col_data.min()),
                                "max": float(col_data.max()),
                                "negative_count": int((col_data < 0).sum())
                            },
                            recommended_actions=[
                                "Verify if negatives are valid",
                                "Apply clipping if needed"
                            ],
                            suggested_nodes=["Outlier Treatment"]
                        ))
                    
                    if np.isinf(col_data).any():
                        findings.append(ProfilerFinding(
                            level="column",
                            column=col,
                            issue_type="INFINITE_VALUES",
                            severity=Severity.CRITICAL.value,
                            summary=f"Column '{col}' contains infinite values",
                            details={
                                "inf_count": int(np.isinf(col_data).sum())
                            },
                            recommended_actions=[
                                "Remove or replace infinite values",
                                "Check data source"
                            ],
                            suggested_nodes=["Missing Values", "Outlier Treatment"]
                        ))
                continue
            
            # Apply semantic range check
            min_val = range_config.get("min")
            max_val = range_config.get("max")
            
            if min_val is not None or max_val is not None:
                if pd.api.types.is_numeric_dtype(col_data):
                    out_of_range = pd.Series([False] * len(col_data))
                    
                    if min_val is not None:
                        out_of_range |= (col_data < min_val)
                    if max_val is not None:
                        out_of_range |= (col_data > max_val)
                    
                    if out_of_range.any():
                        findings.append(ProfilerFinding(
                            level="column",
                            column=col,
                            issue_type="INVALID_RANGE",
                            severity=Severity.WARNING.value,
                            summary=f"Column '{col}' contains values outside expected range",
                            details={
                                "min_found": float(col_data.min()),
                                "max_found": float(col_data.max()),
                                "expected_min": min_val,
                                "expected_max": max_val,
                                "out_of_range_count": int(out_of_range.sum())
                            },
                            recommended_actions=[
                                "Clip values to valid range",
                                "Remove rows with invalid values",
                                "Manual correction"
                            ],
                            suggested_nodes=["Outlier Treatment", "Row Filter"]
                        ))
        
        return findings


class DuplicateRowDetector(BaseDetector):
    """Detects duplicate rows."""
    
    def detect(self, df: pd.DataFrame) -> List[ProfilerFinding]:
        findings = []
        rules = self.rules.get("duplicate_rows", {})
        
        if not rules.get("enabled", True):
            return findings
        
        duplicates = df.duplicated()
        duplicate_count = duplicates.sum()
        
        if duplicate_count > 0:
            duplicate_pct = (duplicate_count / len(df)) * 100
            
            findings.append(ProfilerFinding(
                level="dataset",
                issue_type="DUPLICATE_ROWS",
                severity=Severity.WARNING.value if duplicate_pct < 10 else Severity.CRITICAL.value,
                summary=f"Dataset contains {duplicate_count} duplicate rows ({duplicate_pct:.1f}%)",
                details={
                    "duplicate_count": int(duplicate_count),
                    "total_rows": len(df),
                    "duplicate_percentage": round(duplicate_pct, 2)
                },
                recommended_actions=[
                    "Remove duplicate rows",
                    "Investigate source of duplicates"
                ],
                suggested_nodes=["Missing Values"]
            ))
        
        return findings


class DataLeakageDetector(BaseDetector):
    """Detects data leakage - features that contain target information not available at prediction time."""
    
    def detect(self, df: pd.DataFrame) -> List[ProfilerFinding]:
        findings = []
        rules = self.rules.get("data_leakage_detection", {})
        
        if not rules.get("enabled", True):
            return findings
        
        # Try to identify target column from common names or get from rules
        target_column = rules.get("target_column")
        if not target_column:
            # Try to infer target column from common names
            target_patterns = ["target", "label", "y", "outcome", "class", "response", "dependent"]
            for col in df.columns:
                col_lower = col.lower()
                if any(pattern in col_lower for pattern in target_patterns):
                    if col_lower not in ["target_mean", "target_std", "target_count"]:
                        target_column = col
                        break
        
        if not target_column or target_column not in df.columns:
            return findings  # Can't detect leakage without target
        
        leakage_columns = []
        
        # Get target column data
        target_data = df[target_column].dropna()
        if len(target_data) == 0:
            return findings
        
        # Detect problem type for mutual information calculation
        is_classification = (
            not pd.api.types.is_numeric_dtype(target_data) or
            target_data.nunique() <= 20
        )
        
        # Prepare data for mutual information (need numeric features)
        numeric_features = []
        feature_names = []
        for col in df.columns:
            if col != target_column and pd.api.types.is_numeric_dtype(df[col]):
                numeric_features.append(col)
                feature_names.append(col)
        
        # Calculate mutual information if we have numeric features
        mi_scores = {}
        if len(numeric_features) > 0:
            try:
                from sklearn.feature_selection import mutual_info_classif, mutual_info_regression
                
                # Prepare feature matrix (align on common indices)
                X_data = df[numeric_features].copy()
                y_data = df[target_column].copy()
                
                # Remove rows with NaN in target or features
                valid_mask = ~(X_data.isna().any(axis=1) | y_data.isna())
                X_clean = X_data[valid_mask]
                y_clean = y_data[valid_mask]
                
                if len(X_clean) > 10:  # Need minimum samples
                    if is_classification:
                        # For classification, encode target if needed
                        if not pd.api.types.is_numeric_dtype(y_clean):
                            from sklearn.preprocessing import LabelEncoder
                            le = LabelEncoder()
                            y_encoded = le.fit_transform(y_clean)
                        else:
                            y_encoded = y_clean.values
                        
                        mi_values = mutual_info_classif(
                            X_clean.values, 
                            y_encoded,
                            random_state=42,
                            n_neighbors=min(3, len(X_clean) // 4)  # Adaptive neighbors
                        )
                    else:
                        mi_values = mutual_info_regression(
                            X_clean.values,
                            y_clean.values,
                            random_state=42,
                            n_neighbors=min(3, len(X_clean) // 4)
                        )
                    
                    # Store MI scores
                    for i, feature_name in enumerate(feature_names):
                        mi_scores[feature_name] = float(mi_values[i])
            except Exception:
                pass  # Skip MI if calculation fails
        
        # Check each feature column for leakage
        for col in df.columns:
            if col == target_column:
                continue
            
            col_data = df[col].dropna()
            if len(col_data) == 0:
                continue
            
            leakage_type = None
            leakage_details = {}
            
            # 1. Check for perfect or near-perfect correlation (numeric columns)
            if pd.api.types.is_numeric_dtype(col_data) and pd.api.types.is_numeric_dtype(target_data):
                # Align both series on common indices (non-null in both)
                common_indices = col_data.index.intersection(target_data.index)
                if len(common_indices) > 0:
                    aligned_col = col_data.loc[common_indices]
                    aligned_target = target_data.loc[common_indices]
                    
                    # Check if column is identical to target
                    if len(aligned_col) > 0:
                        match_ratio = (aligned_col == aligned_target).sum() / len(aligned_col)
                        if match_ratio >= 0.99:
                            leakage_type = "PERFECT_CORRELATION"
                            leakage_details = {
                                "match_ratio": round(match_ratio, 4),
                                "reason": "Column is identical or nearly identical to target"
                            }
                    
                    # Check for high correlation
                    if not leakage_type:
                        try:
                            correlation = aligned_col.corr(aligned_target)
                            if not pd.isna(correlation):
                                high_corr_threshold = rules.get("high_correlation_threshold", 0.95)
                                if abs(correlation) >= high_corr_threshold:
                                    leakage_type = "HIGH_CORRELATION"
                                    leakage_details = {
                                        "correlation": round(correlation, 4),
                                        "reason": f"Column has very high correlation ({correlation:.2%}) with target"
                                    }
                        except Exception:
                            pass
                    
                    # 1b. Check mutual information (for numeric features)
                    if not leakage_type and col in mi_scores:
                        mi_score = mi_scores[col]
                        mi_threshold = rules.get("high_mutual_info_threshold", 0.8)
                        if mi_score >= mi_threshold:
                            leakage_type = "HIGH_MUTUAL_INFORMATION"
                            leakage_details = {
                                "mutual_information": round(mi_score, 4),
                                "reason": f"Column has very high mutual information ({mi_score:.4f}) with target"
                            }
            
            # 2. Check for suspicious column names that suggest leakage
            col_lower = col.lower()
            suspicious_patterns = [
                "predicted", "prediction", "pred", "forecast", "estimated",
                "target", "label", "outcome", "result", "actual",
                "leak", "future", "after", "post", "final",
                "target_mean", "target_std", "target_median", "target_count",
                "target_sum", "label_mean", "label_std"
            ]
            
            if not leakage_type:
                for pattern in suspicious_patterns:
                    if pattern in col_lower:
                        leakage_type = "SUSPICIOUS_NAME"
                        leakage_details = {
                            "matched_pattern": pattern,
                            "reason": f"Column name contains suspicious pattern: '{pattern}'"
                        }
                        break
            
            # 3. Check for categorical columns that perfectly separate target classes
            if not leakage_type and not pd.api.types.is_numeric_dtype(col_data):
                try:
                    # Align both series on common indices
                    common_indices = col_data.index.intersection(target_data.index)
                    if len(common_indices) > 0:
                        aligned_col = col_data.loc[common_indices]
                        aligned_target = target_data.loc[common_indices]
                        
                        # For each unique value in feature, check if it maps to a single target value
                        perfect_separation_ratio = 0.0
                        for feature_val in aligned_col.unique():
                            mask = aligned_col == feature_val
                            if mask.sum() > 0:
                                target_values_for_feature = aligned_target[mask].unique()
                                if len(target_values_for_feature) == 1:
                                    perfect_separation_ratio += mask.sum()
                        
                        separation_ratio = perfect_separation_ratio / len(aligned_col) if len(aligned_col) > 0 else 0.0
                        perfect_sep_threshold = rules.get("perfect_separation_threshold", 0.95)
                        
                        if separation_ratio >= perfect_sep_threshold:
                            leakage_type = "PERFECT_SEPARATION"
                            leakage_details = {
                                "separation_ratio": round(separation_ratio, 4),
                                "reason": f"Categorical column perfectly separates target classes ({separation_ratio:.1%})"
                            }
                except Exception:
                    pass
            
            # 4. Check for columns that might contain aggregated target statistics
            if not leakage_type:
                # Check if column values match common aggregation patterns
                if pd.api.types.is_numeric_dtype(col_data):
                    try:
                        unique_vals = col_data.unique()
                        num_unique = len(unique_vals)
                        unique_ratio = num_unique / len(col_data)
                        
                        # Skip binary columns (0/1 or boolean-like columns) - these are legitimate features
                        is_binary = (
                            num_unique == 2 and 
                            set(unique_vals) in [{0, 1}, {0.0, 1.0}, {False, True}, {0, 1.0}, {0.0, 1}]
                        )
                        
                        if is_binary:
                            # Don't flag binary columns as aggregation leakage
                            pass
                        elif unique_ratio < 0.01 and num_unique <= 5:  # Very few unique values (not binary)
                            # Align both series to check actual matches
                            common_indices = col_data.index.intersection(target_data.index)
                            if len(common_indices) > 0:
                                aligned_col = col_data.loc[common_indices]
                                aligned_target = target_data.loc[common_indices]
                                
                                # Calculate target statistics
                                target_mean = aligned_target.mean()
                                target_std = aligned_target.std()
                                target_median = aligned_target.median()
                                target_min = aligned_target.min()
                                target_max = aligned_target.max()
                                
                                # Check if ALL unique column values closely match target statistics
                                # This suggests the column might be aggregated target stats
                                col_unique_vals = set(aligned_col.unique())
                                target_stats = {target_mean, target_std, target_median, target_min, target_max}
                                
                                # Remove NaN values
                                target_stats = {s for s in target_stats if not pd.isna(s)}
                                col_unique_vals = {v for v in col_unique_vals if not pd.isna(v)}
                                
                                # Check if column values match target statistics (with tolerance for float precision)
                                matches = 0
                                for col_val in col_unique_vals:
                                    for stat in target_stats:
                                        if abs(col_val - stat) < 1e-6:
                                            matches += 1
                                            break
                                
                                # Only flag if most/all unique values match target statistics
                                # AND the column has very few unique values (suggesting aggregation)
                                if matches >= len(col_unique_vals) and matches >= 2:
                                    leakage_type = "POTENTIAL_AGGREGATION"
                                    leakage_details = {
                                        "unique_ratio": round(unique_ratio, 4),
                                        "unique_count": num_unique,
                                        "reason": "Column values match target statistics"
                                    }
                    except Exception:
                        pass
            
            if leakage_type:
                leakage_columns.append({
                    "column": col,
                    "type": leakage_type,
                    "details": leakage_details
                })
        
        # Create findings for each leakage column
        for leakage in leakage_columns:
            col = leakage["column"]
            leakage_type = leakage["type"]
            details = leakage["details"]
            
            # Determine severity based on leakage type
            if leakage_type == "PERFECT_CORRELATION":
                severity = Severity.CRITICAL.value
                summary = f" DATA LEAKAGE: Column '{col}' is identical to target"
            elif leakage_type == "HIGH_CORRELATION":
                severity = Severity.CRITICAL.value
                summary = f" DATA LEAKAGE: Column '{col}' has very high correlation with target ({details.get('correlation', 'N/A')})"
            elif leakage_type == "HIGH_MUTUAL_INFORMATION":
                severity = Severity.CRITICAL.value
                summary = f" DATA LEAKAGE: Column '{col}' has very high mutual information with target (MI={details.get('mutual_information', 'N/A')})"
            elif leakage_type == "PERFECT_SEPARATION":
                severity = Severity.CRITICAL.value
                summary = f" DATA LEAKAGE: Column '{col}' perfectly separates target classes"
            elif leakage_type == "SUSPICIOUS_NAME":
                severity = Severity.WARNING.value
                summary = f"  SUSPICIOUS: Column '{col}' has name suggesting data leakage"
            else:
                severity = Severity.WARNING.value
                summary = f"  POTENTIAL LEAKAGE: Column '{col}' may contain leaked information"
            
            findings.append(ProfilerFinding(
                level="column",
                column=col,
                issue_type="DATA_LEAKAGE",
                severity=severity,
                summary=summary,
                details={
                    "leakage_type": leakage_type,
                    **details,
                    "target_column": target_column
                },
                recommended_actions=[
                    f"Remove column '{col}' from feature set",
                    "Review data collection process to identify why leakage exists",
                    "Ensure features are available at prediction time"
                ],
                suggested_nodes=["Drop Columns", "Select Columns"]
            ))
        
        return findings


class DataProfiler:
    """Main profiler orchestrator."""
    
    def __init__(self, rules_path: Optional[Path] = None, target_column: Optional[str] = None) -> None:
        """Initialize profiler with rules configuration."""
        self.target_column = target_column
        self.rules = self._load_rules(rules_path)
        # Update rules with target column if provided
        if target_column:
            if "data_leakage_detection" not in self.rules:
                self.rules["data_leakage_detection"] = {}
            self.rules["data_leakage_detection"]["target_column"] = target_column
        
        self.detectors = [
            TypeDetector(self.rules),
            IDColumnDetector(self.rules),
            ConstantColumnDetector(self.rules),
            InvalidRangeDetector(self.rules),
            DuplicateRowDetector(self.rules),
            DataLeakageDetector(self.rules),
        ]
    
    def _load_rules(self, rules_path: Optional[Path] = None) -> Dict[str, Any]:
        """Load rules from JSON file or use defaults."""
        if rules_path is None:
            # Try to find in config directory
            config_dir = Path.home() / ".aurora_ml"
            rules_path = config_dir / "profiler_rules.json"
        
        if rules_path.exists():
            try:
                with open(rules_path, "r") as f:
                    return json.load(f)
            except (json.JSONDecodeError, IOError):
                pass
        
        # Return default rules
        rules = {
            "type_detection": {
                "numeric_success_ratio": 0.95,
                "datetime_formats": ["%Y-%m-%d", "%d/%m/%Y"],
            },
            "id_column_detection": {
                "unique_ratio_threshold": 0.98,
                "min_rows": 50,
            },
            "constant_column_detection": {
                "dominant_value_ratio": 0.995,
                "variance_threshold": 0.0001,
            },
            "duplicate_rows": {
                "enabled": True,
            },
            "invalid_ranges": {},
            "data_leakage_detection": {
                "enabled": True,
                "high_correlation_threshold": 0.95,
                "high_mutual_info_threshold": 0.8,
                "perfect_separation_threshold": 0.95,
            },
        }
        
        return rules
    
    def profile(self, df: pd.DataFrame) -> ProfilerFindings:
        """Run all detectors and return findings."""
        from datetime import datetime
        
        all_findings = []
        
        for detector in self.detectors:
            try:
                findings = detector.detect(df)
                all_findings.extend(findings)
            except Exception as e:
                # Log error but continue with other detectors
                all_findings.append(ProfilerFinding(
                    level="dataset",
                    issue_type="DETECTOR_ERROR",
                    severity=Severity.WARNING.value,
                    summary=f"Detector error: {type(detector).__name__}",
                    details={"error": str(e)},
                    recommended_actions=["Review detector configuration"],
                    suggested_nodes=[]
                ))
        
        return ProfilerFindings(
            findings=all_findings,
            timestamp=datetime.now().isoformat(),
            dataset_shape=df.shape,
        )

