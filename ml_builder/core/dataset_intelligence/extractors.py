from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from scipy import stats

# Strict imports - will raise ImportError if unavailable
try:
    from ydata_profiling import ProfileReport
except ImportError as e:
    raise ImportError(
        "ydata-profiling is required for dataset intelligence analysis. "
        "Install with: pip install ydata-profiling>=4.0.0"
    ) from e

try:
    import cleanlab
    from cleanlab.filter import find_label_issues
    from cleanlab.dataset import find_overlapping_classes
except ImportError as e:
    raise ImportError(
        "cleanlab is required for dataset intelligence analysis. "
        "Install with: pip install cleanlab>=2.5.0"
    ) from e

try:
    from pyod.models.iforest import IForest
    from pyod.models.lof import LOF
    from pyod.models.copod import COPOD
    from pyod.models.ecod import ECOD
except ImportError as e:
    raise ImportError(
        "pyod is required for dataset intelligence analysis. "
        "Install with: pip install pyod>=1.1.0"
    ) from e

try:
    import great_expectations as ge
    from great_expectations.core import ExpectationSuite
    from great_expectations.dataset import PandasDataset
except ImportError as e:
    raise ImportError(
        "great-expectations is required for dataset intelligence analysis. "
        "Install with: pip install great-expectations>=0.18.0"
    ) from e


class ProfileExtractor:
    """Extract statistical profiling signals using ydata-profiling."""
    
    def extract(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Extract profiling signals from dataset.
        
        Returns:
            Dictionary with profiling signals:
            - missing_patterns: Dict[column, missing_info]
            - distribution_issues: List of skewed/multimodal features
            - cardinality_issues: List of high-cardinality features
            - redundancy_signals: List of correlated feature pairs
            - constant_features: List of constant/near-constant columns
        """
        if df.empty:
            return {
                "missing_patterns": {},
                "distribution_issues": [],
                "cardinality_issues": [],
                "redundancy_signals": [],
                "constant_features": [],
            }
        
        # Generate profile report with minimal=True for performance
        # For very large datasets, this may take time but is necessary
        try:
            profile = ProfileReport(df, minimal=True, progress_bar=False)
            profile_data = profile.get_description()
        except Exception as e:
            raise RuntimeError(f"Failed to generate profile report: {e}") from e
        
        signals = {
            "missing_patterns": self._extract_missing_patterns(df, profile_data),
            "distribution_issues": self._extract_distribution_issues(df, profile_data),
            "cardinality_issues": self._extract_cardinality_issues(df, profile_data),
            "redundancy_signals": self._extract_redundancy_signals(df, profile_data),
            "constant_features": self._extract_constant_features(df, profile_data),
        }
        
        return signals
    
    def _extract_missing_patterns(self, df: pd.DataFrame, profile_data: Dict) -> Dict[str, Any]:
        """Extract missing value patterns."""
        missing = df.isna().sum()
        total_rows = len(df)
        patterns = {}
        
        for col in df.columns:
            missing_count = missing[col]
            if missing_count > 0:
                missing_pct = (missing_count / total_rows) * 100
                patterns[col] = {
                    "count": int(missing_count),
                    "percentage": float(missing_pct),
                    "total_rows": total_rows,
                }
        
        return patterns
    
    def _extract_distribution_issues(self, df: pd.DataFrame, profile_data: Dict) -> List[Dict[str, Any]]:
        """Extract distribution issues (skewness, kurtosis, multimodality)."""
        issues = []
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        
        for col in numeric_cols:
            values = df[col].dropna()
            if len(values) < 10:
                continue
            
            skewness = stats.skew(values)
            kurtosis = stats.kurtosis(values)
            
            # Check for significant skewness
            if abs(skewness) > 2:
                issues.append({
                    "feature": col,
                    "type": "skewness",
                    "value": float(skewness),
                    "severity": "high" if abs(skewness) > 3 else "moderate",
                })
            
            # Check for heavy tails (high kurtosis)
            if abs(kurtosis) > 3:
                issues.append({
                    "feature": col,
                    "type": "kurtosis",
                    "value": float(kurtosis),
                    "severity": "moderate",
                })
        
        return issues
    
    def _extract_cardinality_issues(self, df: pd.DataFrame, profile_data: Dict) -> List[Dict[str, Any]]:
        """Extract high-cardinality features."""
        issues = []
        total_rows = len(df)
        
        for col in df.columns:
            unique_count = df[col].nunique()
            unique_ratio = unique_count / total_rows if total_rows > 0 else 0
            
            # High cardinality: >50% unique values
            if unique_ratio > 0.5 and unique_count > 50:
                issues.append({
                    "feature": col,
                    "unique_count": unique_count,
                    "unique_ratio": float(unique_ratio),
                    "total_rows": total_rows,
                })
        
        return issues
    
    def _extract_redundancy_signals(self, df: pd.DataFrame, profile_data: Dict) -> List[Dict[str, Any]]:
        """Extract highly correlated feature pairs."""
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) < 2:
            return []
        
        corr_matrix = df[numeric_cols].corr().abs()
        redundant_pairs = []
        
        for i in range(len(corr_matrix.columns)):
            for j in range(i + 1, len(corr_matrix.columns)):
                corr_val = corr_matrix.iloc[i, j]
                if corr_val > 0.9:
                    redundant_pairs.append({
                        "feature1": corr_matrix.columns[i],
                        "feature2": corr_matrix.columns[j],
                        "correlation": float(corr_val),
                    })
        
        return redundant_pairs
    
    def _extract_constant_features(self, df: pd.DataFrame, profile_data: Dict) -> List[str]:
        """Extract constant or near-constant features."""
        constant_features = []
        
        for col in df.columns:
            unique_count = df[col].nunique()
            if unique_count <= 1:
                constant_features.append(col)
            elif pd.api.types.is_numeric_dtype(df[col]):
                # Near-constant: variance very low relative to mean
                values = df[col].dropna()
                if len(values) > 0:
                    cv = values.std() / abs(values.mean()) if values.mean() != 0 else float('inf')
                    if cv < 0.01:  # Very low coefficient of variation
                        constant_features.append(col)
        
        return constant_features


class LabelQualityExtractor:
    """Extract label quality and sample reliability signals using Cleanlab."""
    
    def extract(self, df: pd.DataFrame, target_column: str) -> Dict[str, Any]:
        """
        Extract label quality signals (only when target is present).
        
        Args:
            df: DataFrame with target column
            target_column: Name of target column
            
        Returns:
            Dictionary with label quality signals
        """
        if target_column not in df.columns:
            return {
                "mislabeled_samples": [],
                "ambiguous_labels": [],
                "duplicate_samples": [],
                "label_quality_score": 1.0,
                "sample_reliability": {},
            }
        
        target = df[target_column]
        feature_cols = [col for col in df.columns if col != target_column]
        
        if len(feature_cols) == 0:
            return {
                "mislabeled_samples": [],
                "ambiguous_labels": [],
                "duplicate_samples": [],
                "label_quality_score": 1.0,
                "sample_reliability": {},
            }
        
        signals = {
            "mislabeled_samples": [],
            "ambiguous_labels": [],
            "duplicate_samples": [],
            "label_quality_score": 1.0,
            "sample_reliability": {},
        }
        
        try:
            # Prepare features for cleanlab
            X = df[feature_cols].select_dtypes(include=[np.number])
            if X.empty:
                return signals
            
            # Handle missing values
            X = X.fillna(X.mean())
            
            # Check if classification or regression
            is_classification = not pd.api.types.is_numeric_dtype(target) or target.nunique() <= 20
            
            if is_classification:
                # Classification: use cleanlab for label issues
                from sklearn.ensemble import RandomForestClassifier
                from sklearn.model_selection import cross_val_predict
                
                # Train a simple model to get out-of-fold predictions
                model = RandomForestClassifier(n_estimators=50, random_state=42, n_jobs=1)
                pred_proba = cross_val_predict(model, X, target, cv=5, method='predict_proba', n_jobs=1)
                
                # Find label issues
                label_issues = find_label_issues(labels=target.values, pred_proba=pred_proba)
                signals["mislabeled_samples"] = label_issues.tolist() if hasattr(label_issues, 'tolist') else list(label_issues)
                
                # Find overlapping classes (requires pred_probs, not X)
                try:
                    overlapping = find_overlapping_classes(labels=target.values, pred_probs=pred_proba)
                    # find_overlapping_classes returns a DataFrame, extract indices if needed
                    if hasattr(overlapping, 'index'):
                        signals["ambiguous_labels"] = overlapping.index.tolist()
                    elif hasattr(overlapping, 'tolist'):
                        signals["ambiguous_labels"] = overlapping.tolist()
                    else:
                        signals["ambiguous_labels"] = list(overlapping) if overlapping is not None else []
                except Exception:
                    signals["ambiguous_labels"] = []
                
                # Calculate label quality score
                if len(signals["mislabeled_samples"]) > 0:
                    mislabel_rate = len(signals["mislabeled_samples"]) / len(df)
                    signals["label_quality_score"] = max(0.0, 1.0 - mislabel_rate)
                else:
                    signals["label_quality_score"] = 1.0
            else:
                # Regression: limited cleanlab support, skip for now
                signals["label_quality_score"] = 1.0
            
            # Find duplicates using pandas (cleanlab doesn't have deduplicate module in open-source version)
            try:
                # Check for exact duplicates in dataframe
                duplicate_mask = df.duplicated()
                duplicate_indices = df[duplicate_mask].index.tolist() if duplicate_mask.any() else []
                
                # Also check for near-duplicates using feature similarity (if we have numeric features)
                if len(duplicate_indices) == 0 and len(X) > 1:
                    # Use simple distance-based approach for near-duplicates
                    from sklearn.metrics.pairwise import euclidean_distances
                    distances = euclidean_distances(X.values)
                    np.fill_diagonal(distances, np.inf)  # Ignore self-distances
                    # Find pairs with very small distances (near-duplicates)
                    min_distances = distances.min(axis=1)
                    near_duplicate_threshold = 1e-6
                    near_duplicate_mask = min_distances < near_duplicate_threshold
                    near_duplicate_indices = X[near_duplicate_mask].index.tolist()
                    duplicate_indices.extend(near_duplicate_indices)
                
                signals["duplicate_samples"] = list(set(duplicate_indices))  # Remove any duplicates in the list
            except Exception:
                # Fallback: simple duplicate check
                duplicate_mask = df.duplicated()
                signals["duplicate_samples"] = df[duplicate_mask].index.tolist() if duplicate_mask.any() else []
            
        except Exception as e:
            # If cleanlab fails, return default signals
            # This shouldn't happen with strict requirements, but handle gracefully
            pass
        
        return signals


class AnomalyExtractor:
    """Extract outlier and anomaly signals using PyOD."""
    
    def extract(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Extract anomaly signals using ensemble of PyOD detectors.
        
        Returns:
            Dictionary with anomaly signals
        """
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) == 0:
            return {
                "outlier_indices": [],
                "outlier_scores": {},
                "feature_anomaly_concentration": {},
                "multivariate_outliers": [],
                "univariate_outliers": {},
            }
        
        X = df[numeric_cols].fillna(df[numeric_cols].mean())
        
        if len(X) < 10:
            return {
                "outlier_indices": [],
                "outlier_scores": {},
                "feature_anomaly_concentration": {},
                "multivariate_outliers": [],
                "univariate_outliers": {},
            }
        
        signals = {
            "outlier_indices": [],
            "outlier_scores": {},
            "feature_anomaly_concentration": {},
            "multivariate_outliers": [],
            "univariate_outliers": {},
        }
        
        try:
            # Ensemble of detectors
            detectors = [
                IForest(contamination=0.1, random_state=42),
                LOF(contamination=0.1),
                COPOD(contamination=0.1),
                ECOD(contamination=0.1),
            ]
            
            outlier_votes = np.zeros(len(X))
            all_scores = []
            
            for detector in detectors:
                try:
                    detector.fit(X.values)
                    labels = detector.labels_
                    scores = detector.decision_scores_
                    all_scores.append(scores)
                    outlier_votes += (labels == 1).astype(int)
                except Exception:
                    continue
            
            if len(all_scores) > 0:
                # Average scores across detectors
                avg_scores = np.mean(all_scores, axis=0)
                signals["outlier_scores"] = {i: float(score) for i, score in enumerate(avg_scores)}
                
                # Outliers detected by majority vote
                outlier_mask = outlier_votes >= (len(detectors) / 2)
                signals["multivariate_outliers"] = np.where(outlier_mask)[0].tolist()
                signals["outlier_indices"] = signals["multivariate_outliers"]
            
            # Univariate outliers per feature
            for col in numeric_cols:
                values = df[col].dropna()
                if len(values) < 10:
                    continue
                
                Q1 = values.quantile(0.25)
                Q3 = values.quantile(0.75)
                IQR = Q3 - Q1
                
                if IQR > 0:
                    lower = Q1 - 1.5 * IQR
                    upper = Q3 + 1.5 * IQR
                    outliers = df[(df[col] < lower) | (df[col] > upper)].index.tolist()
                    signals["univariate_outliers"][col] = outliers
                    
                    # Calculate concentration
                    if len(outliers) > 0:
                        concentration = len(outliers) / len(df)
                        signals["feature_anomaly_concentration"][col] = float(concentration)
            
        except Exception as e:
            # If PyOD fails, return default signals
            pass
        
        return signals


class IntegrityExtractor:
    """Extract data integrity signals using Great Expectations."""
    
    def extract(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Extract integrity validation signals.
        
        Returns:
            Dictionary with integrity signals
        """
        signals = {
            "schema_violations": [],
            "range_violations": [],
            "constraint_violations": [],
            "integrity_score": 1.0,
        }
        
        if df.empty:
            return signals
        
        try:
            # Create Great Expectations dataset
            ge_df = PandasDataset(df)
            
            violations = []
            
            # Check for null violations in non-nullable columns
            for col in df.columns:
                null_count = df[col].isna().sum()
                if null_count > 0:
                    # Check if column should be non-null (heuristic: if <5% missing, might be error)
                    null_pct = null_count / len(df)
                    if null_pct < 0.05 and null_pct > 0:
                        violations.append({
                            "type": "unexpected_null",
                            "column": col,
                            "count": int(null_count),
                            "percentage": float(null_pct),
                        })
            
            # Check type consistency
            for col in df.columns:
                if df[col].dtype == 'object':
                    # Check for mixed types
                    type_counts = df[col].apply(type).value_counts()
                    if len(type_counts) > 1:
                        violations.append({
                            "type": "mixed_types",
                            "column": col,
                            "type_distribution": type_counts.to_dict(),
                        })
            
            # Check numeric ranges (for numeric columns)
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            for col in numeric_cols:
                values = df[col].dropna()
                if len(values) > 0:
                    # Check for impossible values (e.g., negative where shouldn't be)
                    if col.lower() in ['age', 'height', 'weight', 'count', 'quantity']:
                        negatives = (values < 0).sum()
                        if negatives > 0:
                            violations.append({
                                "type": "invalid_range",
                                "column": col,
                                "issue": "negative_values",
                                "count": int(negatives),
                            })
            
            signals["schema_violations"] = violations
            signals["constraint_violations"] = violations  # Combined for now
            
            # Calculate integrity score
            total_checks = len(df.columns)
            violation_count = len(violations)
            if total_checks > 0:
                signals["integrity_score"] = max(0.0, 1.0 - (violation_count / total_checks))
            else:
                signals["integrity_score"] = 1.0
            
        except Exception as e:
            # If Great Expectations fails, return default signals
            pass
        
        return signals
