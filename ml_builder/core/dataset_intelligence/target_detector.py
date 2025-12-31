"""
Advanced Target Feature Detection and Problem Type Identification.

Uses multiple heuristics and advanced libraries to automatically detect:
1. The most likely target feature in a dataset
2. Whether the problem is classification or regression
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats

try:
    from sklearn.ensemble import IsolationForest
    from sklearn.preprocessing import LabelEncoder
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False


@dataclass
class TargetCandidate:
    """Represents a candidate target feature with detection metadata."""
    column_name: str
    confidence: float  # 0.0 to 1.0
    problem_type: Optional[str]  # "classification" or "regression" or None
    problem_confidence: float  # 0.0 to 1.0
    reasons: List[str]  # List of reasons why this was selected
    metadata: Dict[str, Any]  # Additional metadata


class AdvancedTargetDetector:
    """
    Advanced target feature detector using multiple heuristics and ML techniques.
    
    Detection strategies:
    1. Column position (last column is often target)
    2. Column naming patterns (target, label, y, outcome, etc.)
    3. Data type and distribution analysis
    4. Correlation analysis (targets are often less correlated with features)
    5. Variance analysis (targets often have higher variance)
    6. Missing value patterns (targets may have fewer missing values)
    7. Uniqueness ratio (classification vs regression indicators)
    8. Statistical tests (normality, discrete vs continuous)
    """
    
    # Common target column name patterns (case-insensitive)
    TARGET_NAME_PATTERNS = [
        'target', 'label', 'y', 'outcome', 'result', 'class', 'category',
        'prediction', 'predicted', 'dependent', 'response', 'output',
        'value', 'price', 'cost', 'revenue', 'score', 'rating', 'rank',
        'status', 'flag', 'binary', 'survived', 'churn', 'converted'
    ]
    
    # Common feature column name patterns (to exclude from target candidates)
    FEATURE_NAME_PATTERNS = [
        'id', 'index', 'idx', 'key', 'uuid', 'guid', 'row', 'sample',
        'feature', 'x', 'input', 'independent', 'predictor', 'covariate'
    ]
    
    def __init__(self):
        """Initialize the target detector."""
        pass
    
    def detect_target(
        self,
        df: pd.DataFrame,
        exclude_columns: Optional[List[str]] = None
    ) -> Optional[TargetCandidate]:
        """
        Detect the most likely target feature in a dataset.
        
        Args:
            df: DataFrame to analyze
            exclude_columns: List of column names to exclude from consideration
            
        Returns:
            TargetCandidate if a target is detected, None otherwise
        """
        if df.empty or len(df.columns) == 0:
            return None
        
        exclude_columns = exclude_columns or []
        candidate_columns = [col for col in df.columns if col not in exclude_columns]
        
        if not candidate_columns:
            return None
        
        # Score all candidate columns
        candidates = []
        for col in candidate_columns:
            candidate = self._score_column(df, col)
            if candidate:
                candidates.append(candidate)
        
        if not candidates:
            return None
        
        # Sort by confidence (highest first)
        candidates.sort(key=lambda x: x.confidence, reverse=True)
        
        # Return the best candidate if confidence is above threshold
        best = candidates[0]
        # Require higher confidence - at least 0.5 to avoid false positives
        if best.confidence >= 0.5:
            return best
        
        return None
    
    def _score_column(self, df: pd.DataFrame, column: str) -> Optional[TargetCandidate]:
        """Score a column as a potential target feature."""
        if column not in df.columns:
            return None
        
        series = df[column]
        reasons = []
        confidence = 0.0
        metadata = {}
        
        # 1. Column position score (last column is often target)
        position_score = 0.0
        col_index = list(df.columns).index(column)
        total_cols = len(df.columns)
        if col_index == total_cols - 1:
            position_score = 0.3
            reasons.append("Last column (common target position)")
        elif col_index >= total_cols - 2:
            position_score = 0.15
            reasons.append("Near end of columns")
        metadata['position'] = col_index
        confidence += position_score
        
        # 2. Column naming pattern score
        name_score = 0.0
        col_lower = column.lower()
        for pattern in self.TARGET_NAME_PATTERNS:
            if pattern in col_lower:
                name_score = 0.4
                reasons.append(f"Column name matches target pattern: '{pattern}'")
                break
        
        # Penalize feature-like names
        for pattern in self.FEATURE_NAME_PATTERNS:
            if pattern in col_lower:
                name_score = max(0.0, name_score - 0.2)
                reasons.append(f"Column name suggests feature, not target: '{pattern}'")
                break
        
        confidence += name_score
        
        # 3. Data type and distribution analysis
        is_numeric = pd.api.types.is_numeric_dtype(series)
        unique_count = series.dropna().nunique()
        total_count = len(series.dropna())
        unique_ratio = unique_count / total_count if total_count > 0 else 0
        
        metadata['is_numeric'] = is_numeric
        metadata['unique_count'] = unique_count
        metadata['unique_ratio'] = unique_ratio
        
        # Penalize binary/flag columns that don't look like targets
        if unique_count == 2:
            # Check if it's a binary flag (0/1, True/False) without target-like name
            values = series.dropna().unique()
            # Convert to set for comparison, handling different types
            value_set = set()
            for v in values:
                if pd.isna(v):
                    continue
                # Normalize numeric values
                if isinstance(v, (int, float)):
                    value_set.add(int(v))
                else:
                    value_set.add(str(v).lower())
            
            is_binary_flag = (
                (value_set == {0, 1}) or 
                (value_set == {True, False}) or
                (value_set == {'0', '1'}) or
                (value_set == {'true', 'false'}) or
                (value_set == {'yes', 'no'}) or
                (value_set == {'y', 'n'})
            )
            if is_binary_flag and name_score < 0.2:  # Only penalize if name doesn't suggest target
                # Binary flags are usually features, not targets (unless named as target)
                confidence -= 0.35
                reasons.append("Binary flag column (likely a feature, not target)")
        
        # Penalize columns with very high unique ratio (likely IDs or indices)
        if unique_ratio > 0.95 and unique_count > 100:
            confidence -= 0.4
            reasons.append("Very high uniqueness (likely ID/index column)")
        
        # 4. Missing value analysis (targets often have fewer missing values)
        missing_count = series.isna().sum()
        missing_ratio = missing_count / len(series) if len(series) > 0 else 0
        missing_score = max(0.0, 0.2 * (1.0 - missing_ratio * 2))  # Penalize high missing
        if missing_ratio < 0.1:
            reasons.append("Low missing values (typical for targets)")
        elif missing_ratio > 0.5:
            missing_score = 0.0
            reasons.append("High missing values (unlikely target)")
        confidence += missing_score
        metadata['missing_ratio'] = missing_ratio
        
        # 5. Variance analysis (for numeric columns)
        if is_numeric and total_count > 1:
            variance = series.var()
            if not pd.isna(variance) and variance > 0:
                # Compare variance to other numeric columns
                numeric_cols = df.select_dtypes(include=[np.number]).columns
                if len(numeric_cols) > 1:
                    other_variances = [df[col].var() for col in numeric_cols if col != column]
                    if other_variances:
                        avg_other_variance = np.mean([v for v in other_variances if not pd.isna(v) and v > 0])
                        if avg_other_variance > 0:
                            variance_ratio = variance / avg_other_variance
                            if variance_ratio > 1.5:
                                variance_score = 0.15
                                reasons.append("High variance relative to other columns")
                                confidence += variance_score
                            elif variance_ratio < 0.5:
                                variance_score = -0.1
                                confidence += variance_score
                metadata['variance'] = variance
        
        # 6. Correlation analysis (targets are often less correlated with other features)
        if len(df.columns) > 1 and is_numeric:
            other_numeric = [c for c in df.select_dtypes(include=[np.number]).columns if c != column]
            if other_numeric:
                correlations = [abs(df[[column, c]].corr().iloc[0, 1]) for c in other_numeric]
                correlations = [c for c in correlations if not pd.isna(c)]
                if correlations:
                    avg_correlation = np.mean(correlations)
                    if avg_correlation < 0.3:
                        correlation_score = 0.1
                        reasons.append("Low correlation with other features (typical for targets)")
                        confidence += correlation_score
                    elif avg_correlation > 0.8:
                        correlation_score = -0.15
                        confidence += correlation_score
                    metadata['avg_correlation'] = avg_correlation
        
        # 7. Problem type detection
        problem_type, problem_confidence = self._detect_problem_type(series)
        metadata['problem_type'] = problem_type
        metadata['problem_confidence'] = problem_confidence
        
        # Adjust confidence based on problem type detection
        if problem_type:
            confidence += 0.1 * problem_confidence
            reasons.append(f"Detected as {problem_type} (confidence: {problem_confidence:.1%})")
        
        # Normalize confidence to 0-1 range
        confidence = max(0.0, min(1.0, confidence))
        
        # Require minimum confidence to avoid false positives
        if confidence < 0.3:
            return None  # Too low confidence
        
        return TargetCandidate(
            column_name=column,
            confidence=confidence,
            problem_type=problem_type,
            problem_confidence=problem_confidence,
            reasons=reasons,
            metadata=metadata
        )
    
    def _detect_problem_type(self, series: pd.Series) -> Tuple[Optional[str], float]:
        """
        Detect if a target column represents classification or regression.
        
        Returns:
            Tuple of (problem_type, confidence) where problem_type is
            "classification", "regression", or None, and confidence is 0.0 to 1.0
        """
        if len(series.dropna()) == 0:
            return None, 0.0
        
        is_numeric = pd.api.types.is_numeric_dtype(series)
        unique_count = series.dropna().nunique()
        total_count = len(series.dropna())
        unique_ratio = unique_count / total_count if total_count > 0 else 0
        
        # Strong classification indicators
        classification_score = 0.0
        regression_score = 0.0
        
        # 1. Non-numeric data is almost always classification
        if not is_numeric:
            classification_score = 0.95
            return "classification", classification_score
        
        # 2. Very low unique ratio suggests classification
        if unique_ratio < 0.05 and unique_count <= 20:
            classification_score = 0.9
            return "classification", classification_score
        
        # 3. Low unique count with reasonable ratio suggests classification
        if unique_count <= 10 and unique_ratio < 0.3:
            classification_score = 0.85
            return "classification", classification_score
        
        # 4. Binary classification (2 unique values)
        if unique_count == 2:
            classification_score = 0.95
            return "classification", classification_score
        
        # 5. High unique ratio suggests regression
        if unique_ratio > 0.8 and unique_count > 50:
            regression_score = 0.85
            return "regression", regression_score
        
        # 6. Statistical tests for numeric data
        if is_numeric and total_count >= 10:
            values = series.dropna()
            
            # Check if values are integers (could be classification)
            is_integer = values.apply(lambda x: float(x).is_integer() if pd.notna(x) else False).all()
            
            if is_integer and unique_count <= 20:
                # Integer values with low cardinality - likely classification
                classification_score = 0.7
            elif is_integer and unique_count > 20:
                # Integer values with high cardinality - could be either
                # Check distribution
                if unique_ratio > 0.5:
                    regression_score = 0.6
                else:
                    classification_score = 0.6
            else:
                # Floating point values - likely regression
                regression_score = 0.75
            
            # Additional statistical tests
            if total_count >= 30:
                # Normality test (Shapiro-Wilk for small samples, otherwise use Anderson-Darling)
                try:
                    if total_count < 5000:
                        # Use Shapiro-Wilk for smaller samples
                        stat, p_value = stats.shapiro(values.sample(min(5000, total_count)))
                        if p_value > 0.05:
                            # Normal distribution suggests regression
                            regression_score += 0.1
                    else:
                        # For large samples, use Anderson-Darling
                        result = stats.anderson(values, dist='norm')
                        if result.statistic < result.critical_values[-1]:
                            regression_score += 0.1
                except Exception:
                    pass
                
                # Check for discrete vs continuous
                # If most values are unique, it's likely continuous (regression)
                if unique_ratio > 0.7:
                    regression_score += 0.15
                elif unique_ratio < 0.2:
                    classification_score += 0.15
        
        # Determine final problem type
        if classification_score > regression_score:
            return "classification", min(1.0, classification_score)
        elif regression_score > classification_score:
            return "regression", min(1.0, regression_score)
        else:
            # Ambiguous case
            if unique_count <= 20:
                return "classification", 0.5
            else:
                return "regression", 0.5
    
    def detect_all_candidates(
        self,
        df: pd.DataFrame,
        exclude_columns: Optional[List[str]] = None,
        top_n: int = 5
    ) -> List[TargetCandidate]:
        """
        Detect all potential target candidates, sorted by confidence.
        
        Args:
            df: DataFrame to analyze
            exclude_columns: Columns to exclude
            top_n: Maximum number of candidates to return
            
        Returns:
            List of TargetCandidate objects, sorted by confidence
        """
        if df.empty or len(df.columns) == 0:
            return []
        
        exclude_columns = exclude_columns or []
        candidate_columns = [col for col in df.columns if col not in exclude_columns]
        
        candidates = []
        for col in candidate_columns:
            candidate = self._score_column(df, col)
            if candidate:
                candidates.append(candidate)
        
        # Sort by confidence
        candidates.sort(key=lambda x: x.confidence, reverse=True)
        
        return candidates[:top_n]

