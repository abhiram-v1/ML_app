from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler


@dataclass
class DataQualityIssue:
    """Represents a single data quality issue."""
    category: str
    severity: str  # "critical", "moderate", "minor"
    title: str
    description: str
    impact: str
    recommendations: List[str]
    affected_features: Optional[List[str]] = None
    metrics: Optional[Dict[str, Any]] = None


class DataQualityAnalyzer:
    """Comprehensive data quality analysis engine."""
    
    def __init__(self):
        self.issues: List[DataQualityIssue] = []
    
    def analyze(self, df: pd.DataFrame, target_column: Optional[str] = None) -> Dict[str, Any]:
        """
        Main entry point - performs comprehensive data quality analysis.
        
        Args:
            df: DataFrame to analyze
            target_column: Optional target column name for supervised analysis
            
        Returns:
            Dictionary with analysis results, issues, and quality score
        """
        self.issues = []
        
        if df.empty:
            return {
                "quality_score": 0.0,
                "issues": [],
                "issues_by_category": {},
                "summary": "Dataset is empty."
            }
        
        # 1. Data Quality & Integrity
        self._analyze_missing_values(df)
        self._detect_duplicates(df)
        self._check_data_integrity(df)
        
        # 2. Noise & Signal Quality
        self._analyze_noise(df)
        
        # 3. Outliers & Anomalies
        self._detect_outliers(df)
        
        # 4. Distribution & Statistical Properties
        self._analyze_distributions(df)
        
        # 5. Feature Relationships & Redundancy
        self._check_multicollinearity(df, target_column)
        
        # 6. Target Variable Health (if supervised)
        if target_column and target_column in df.columns:
            self._analyze_target_health(df, target_column)
        
        # 7. Overfitting/Underfitting Risk Indicators
        self._assess_overfitting_risk(df)
        
        # 8. Data Leakage & Temporal Issues
        if target_column and target_column in df.columns:
            self._detect_leakage(df, target_column)
        
        # 9. Dataset Bias & Representativeness
        self._detect_bias(df, target_column)
        
        # Calculate quality score
        quality_score = self._calculate_quality_score()
        
        # Categorize issues
        issues_by_category = self._categorize_issues()
        
        return {
            "quality_score": quality_score,
            "issues": self.issues,
            "issues_by_category": issues_by_category,
            "summary": self._generate_summary(quality_score, issues_by_category)
        }
    
    def _analyze_missing_values(self, df: pd.DataFrame) -> None:
        """Analyze missing value patterns and randomness."""
        missing = df.isna().sum()
        total_rows = len(df)
        
        if missing.sum() == 0:
            return
        
        missing_cols = missing[missing > 0]
        missing_pct = (missing_cols / total_rows * 100).round(2)
        
        # Check for high missing percentage
        high_missing = missing_pct[missing_pct > 50]
        if len(high_missing) > 0:
            self.issues.append(DataQualityIssue(
                category="Data Quality & Integrity",
                severity="critical",
                title=f"High Missing Values in {len(high_missing)} Column(s)",
                description=f"Columns with >50% missing: {', '.join(high_missing.index[:5])}",
                impact="High missing data can severely degrade model performance and lead to biased estimates.",
                recommendations=[
                    "Consider removing columns with >80% missing values",
                    "Use domain knowledge to determine if missingness is informative (create indicator features)",
                    "Apply appropriate imputation (mean/median for numerical, mode for categorical)",
                    "Consider multiple imputation for critical features"
                ],
                affected_features=list(high_missing.index),
                metrics={"missing_percentage": high_missing.to_dict()}
            ))
        
        # Check for moderate missing
        moderate_missing = missing_pct[(missing_pct > 10) & (missing_pct <= 50)]
        if len(moderate_missing) > 0:
            self.issues.append(DataQualityIssue(
                category="Data Quality & Integrity",
                severity="moderate",
                title=f"Moderate Missing Values in {len(moderate_missing)} Column(s)",
                description=f"Columns with 10-50% missing: {', '.join(moderate_missing.index[:5])}",
                impact="Moderate missing data requires careful handling to avoid introducing bias.",
                recommendations=[
                    "Investigate missingness patterns (MCAR/MAR/MNAR)",
                    "Use appropriate imputation strategies",
                    "Consider creating missing indicator features"
                ],
                affected_features=list(moderate_missing.index),
                metrics={"missing_percentage": moderate_missing.to_dict()}
            ))
        
        # Check for missingness patterns (MCAR/MAR/MNAR hints)
        if len(missing_cols) > 0:
            # Check if missing is correlated with other features
            missing_indicator = df[missing_cols.index].isna()
            if len(missing_cols) > 1:
                missing_corr = missing_indicator.corr().abs()
                high_corr_pairs = []
                for i in range(len(missing_corr.columns)):
                    for j in range(i+1, len(missing_corr.columns)):
                        if missing_corr.iloc[i, j] > 0.7:
                            high_corr_pairs.append((missing_corr.columns[i], missing_corr.columns[j]))
                
                if high_corr_pairs:
                    self.issues.append(DataQualityIssue(
                        category="Data Quality & Integrity",
                        severity="moderate",
                        title="Correlated Missing Patterns Detected",
                        description=f"Missing values in {len(high_corr_pairs)} column pairs are highly correlated (>0.7)",
                        impact="Correlated missingness suggests systematic data collection issues (MAR/MNAR), not random.",
                        recommendations=[
                            "Investigate data collection process",
                            "Consider joint imputation strategies",
                            "Document missingness mechanism for reproducibility"
                        ],
                        metrics={"correlated_pairs": high_corr_pairs[:10]}
                    ))
    
    def _detect_duplicates(self, df: pd.DataFrame) -> None:
        """Detect exact and near-duplicate rows."""
        # Exact duplicates
        exact_dups = df.duplicated().sum()
        total_rows = len(df)
        dup_pct = (exact_dups / total_rows * 100) if total_rows > 0 else 0
        
        if exact_dups > 0:
            severity = "critical" if dup_pct > 5 else "moderate" if dup_pct > 1 else "minor"
            self.issues.append(DataQualityIssue(
                category="Data Quality & Integrity",
                severity=severity,
                title=f"{exact_dups} Exact Duplicate Rows Found",
                description=f"{dup_pct:.2f}% of rows are exact duplicates",
                impact="Duplicate rows can inflate model performance metrics and cause data leakage in train/test splits.",
                recommendations=[
                    "Remove exact duplicates using df.drop_duplicates()",
                    "Investigate why duplicates exist (data collection issue?)",
                    "If duplicates are intentional, document the reason"
                ],
                metrics={"duplicate_count": exact_dups, "duplicate_percentage": dup_pct}
            ))
        
        # Near-duplicates (using hash of key columns for efficiency)
        # For large datasets, sample to check near-duplicates
        if total_rows > 10000:
            sample_df = df.sample(min(5000, total_rows))
        else:
            sample_df = df
        
        # Check for near-duplicates in numerical columns
        numeric_cols = sample_df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 0:
            # Normalize and check for very similar rows
            numeric_data = sample_df[numeric_cols].fillna(0)
            if len(numeric_data) > 1:
                # Use simple distance-based check
                from sklearn.metrics.pairwise import euclidean_distances
                distances = euclidean_distances(numeric_data.values[:100])  # Limit to 100 for performance
                np.fill_diagonal(distances, np.inf)
                near_dup_threshold = 0.01  # Very small distance
                near_dups = (distances < near_dup_threshold).sum() / 2  # Divide by 2 (symmetric)
                
                if near_dups > 0:
                    self.issues.append(DataQualityIssue(
                        category="Data Quality & Integrity",
                        severity="minor",
                        title="Potential Near-Duplicate Rows",
                        description=f"Found {int(near_dups)} pairs of rows with very similar numerical values",
                        impact="Near-duplicates may indicate data entry errors or redundant records.",
                        recommendations=[
                            "Review near-duplicate rows manually",
                            "Consider removing or merging similar records",
                            "Add data validation rules to prevent future duplicates"
                        ],
                        metrics={"near_duplicate_pairs": int(near_dups)}
                    ))
    
    def _check_data_integrity(self, df: pd.DataFrame) -> None:
        """Check for invalid values, impossible values, and inconsistent types."""
        issues_found = []
        
        for col in df.columns:
            col_issues = []
            
            # Check for impossible values in numeric columns
            if pd.api.types.is_numeric_dtype(df[col]):
                # Negative values where they shouldn't exist
                if col.lower() in ['age', 'height', 'weight', 'count', 'quantity']:
                    negatives = (df[col] < 0).sum()
                    if negatives > 0:
                        col_issues.append(f"{negatives} negative values")
                
                # Future dates (if column name suggests date)
                if 'date' in col.lower() or 'time' in col.lower():
                    try:
                        if pd.api.types.is_numeric_dtype(df[col]):
                            # Assume Unix timestamp or similar
                            max_val = df[col].max()
                            if max_val > 1e12:  # Rough check for future timestamps
                                future_count = 0  # Would need actual date parsing
                                if future_count > 0:
                                    col_issues.append(f"{future_count} future dates")
                    except Exception:
                        pass
            
            # Check for inconsistent categorical values (case, spacing)
            if df[col].dtype == 'object':
                unique_vals = df[col].dropna().unique()
                if len(unique_vals) < 100:  # Only check for low-cardinality
                    # Check for case inconsistencies
                    lower_vals = [str(v).lower().strip() for v in unique_vals]
                    if len(lower_vals) != len(set(lower_vals)):
                        col_issues.append("case/spacing inconsistencies detected")
            
            # Check for invalid data types
            # Mixed types in object columns
            if df[col].dtype == 'object':
                type_counts = df[col].apply(type).value_counts()
                if len(type_counts) > 1:
                    col_issues.append("mixed data types detected")
            
            if col_issues:
                issues_found.append((col, col_issues))
        
        if issues_found:
            affected_cols = [col for col, _ in issues_found]
            self.issues.append(DataQualityIssue(
                category="Data Quality & Integrity",
                severity="moderate",
                title=f"Data Integrity Issues in {len(affected_cols)} Column(s)",
                description=f"Issues found: {', '.join([f'{col}: {", ".join(issues)}' for col, issues in issues_found[:3]])}",
                impact="Invalid or inconsistent values can cause model training failures or produce incorrect predictions.",
                recommendations=[
                    "Clean invalid values (remove or correct)",
                    "Standardize categorical values (case, spacing)",
                    "Enforce data type consistency",
                    "Add data validation rules"
                ],
                affected_features=affected_cols,
                metrics={"issues": {col: issues for col, issues in issues_found}}
            ))
    
    def _analyze_noise(self, df: pd.DataFrame) -> None:
        """Estimate noise level and signal-to-noise ratio."""
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) == 0:
            return
        
        noisy_features = []
        low_snr_features = []
        
        for col in numeric_cols:
            values = df[col].dropna()
            if len(values) < 10:
                continue
            
            # Estimate noise using coefficient of variation
            if values.std() > 0:
                cv = values.std() / abs(values.mean()) if values.mean() != 0 else float('inf')
                
                # High CV suggests high noise
                if cv > 2.0:
                    noisy_features.append(col)
                
                # Check for erratic behavior (high variance relative to range)
                value_range = values.max() - values.min()
                if value_range > 0:
                    variance_ratio = values.var() / (value_range ** 2)
                    if variance_ratio > 0.5:  # High variance relative to range
                        low_snr_features.append(col)
        
        if noisy_features:
            self.issues.append(DataQualityIssue(
                category="Noise & Signal Quality",
                severity="moderate",
                title=f"High Noise Detected in {len(noisy_features)} Feature(s)",
                description=f"Features with high coefficient of variation (>2.0): {', '.join(noisy_features[:5])}",
                impact="Noisy features can hurt model generalization and increase variance in predictions.",
                recommendations=[
                    "Consider smoothing or aggregation for noisy features",
                    "Apply feature selection to remove low-signal features",
                    "Use regularization to reduce impact of noisy features",
                    "Investigate if noise is measurement error (improve data collection)"
                ],
                affected_features=noisy_features,
                metrics={"noisy_features": noisy_features}
            ))
        
        if low_snr_features:
            self.issues.append(DataQualityIssue(
                category="Noise & Signal Quality",
                severity="minor",
                title=f"Low Signal-to-Noise Ratio in {len(low_snr_features)} Feature(s)",
                description=f"Features with high variance relative to range: {', '.join(low_snr_features[:5])}",
                impact="Low SNR features may not contribute meaningful signal to the model.",
                recommendations=[
                    "Consider removing features with very low SNR",
                    "Apply feature engineering to extract signal",
                    "Use dimensionality reduction techniques"
                ],
                affected_features=low_snr_features
            ))
    
    def _detect_outliers(self, df: pd.DataFrame) -> None:
        """Detect univariate and multivariate outliers."""
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) == 0:
            return
        
        outlier_cols = []
        extreme_outlier_cols = []
        
        # Univariate outlier detection (IQR method)
        for col in numeric_cols:
            values = df[col].dropna()
            if len(values) < 10:
                continue
            
            Q1 = values.quantile(0.25)
            Q3 = values.quantile(0.75)
            IQR = Q3 - Q1
            
            if IQR > 0:
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR
                outliers = ((values < lower_bound) | (values > upper_bound)).sum()
                outlier_pct = (outliers / len(values)) * 100
                
                if outlier_pct > 10:
                    extreme_outlier_cols.append((col, outlier_pct))
                elif outlier_pct > 5:
                    outlier_cols.append((col, outlier_pct))
        
        if extreme_outlier_cols:
            cols = [col for col, _ in extreme_outlier_cols]
            self.issues.append(DataQualityIssue(
                category="Outliers & Anomalies",
                severity="moderate",
                title=f"High Outlier Percentage in {len(cols)} Feature(s)",
                description=f"Features with >10% outliers: {', '.join([f'{col} ({pct:.1f}%)' for col, pct in extreme_outlier_cols[:3]])}",
                impact="High outlier density can skew model training and lead to poor generalization.",
                recommendations=[
                    "Investigate if outliers are errors (remove) or valid extreme cases (keep)",
                    "Consider robust scaling (RobustScaler) instead of StandardScaler",
                    "Use transformations (log, sqrt) to reduce outlier impact",
                    "Consider capping outliers at reasonable bounds"
                ],
                affected_features=cols,
                metrics={"outlier_percentages": {col: pct for col, pct in extreme_outlier_cols}}
            ))
        
        # Multivariate outlier detection (for smaller datasets)
        if len(numeric_cols) > 1 and len(df) < 10000:
            try:
                numeric_data = df[numeric_cols].dropna()
                if len(numeric_data) > 100:
                    # Sample for performance
                    sample_size = min(5000, len(numeric_data))
                    sample_data = numeric_data.sample(sample_size) if len(numeric_data) > sample_size else numeric_data
                    
                    # Standardize
                    scaler = StandardScaler()
                    scaled = scaler.fit_transform(sample_data)
                    
                    # Isolation Forest
                    iso_forest = IsolationForest(contamination=0.1, random_state=42)
                    outliers = iso_forest.fit_predict(scaled)
                    outlier_count = (outliers == -1).sum()
                    outlier_pct = (outlier_count / len(sample_data)) * 100
                    
                    if outlier_pct > 15:
                        self.issues.append(DataQualityIssue(
                            category="Outliers & Anomalies",
                            severity="moderate",
                            title="Multivariate Outliers Detected",
                            description=f"{outlier_pct:.1f}% of samples identified as multivariate outliers",
                            impact="Multivariate outliers can indicate data quality issues or rare but valid cases.",
                            recommendations=[
                                "Review outlier samples manually to determine if they're errors",
                                "Consider robust models (e.g., robust regression)",
                                "Use anomaly detection as a preprocessing step"
                            ],
                            metrics={"multivariate_outlier_percentage": outlier_pct}
                        ))
            except Exception:
                # Skip if computation fails
                pass
    
    def _analyze_distributions(self, df: pd.DataFrame) -> None:
        """Analyze distribution properties: skewness, normality, multi-modality, scale mismatches."""
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) == 0:
            return
        
        skewed_cols = []
        scale_mismatch_cols = []
        
        for col in numeric_cols:
            values = df[col].dropna()
            if len(values) < 10:
                continue
            
            # Check skewness
            if len(values) > 2:
                skewness = stats.skew(values)
                if abs(skewness) > 2:
                    skewed_cols.append((col, skewness))
            
            # Check scale (coefficient of variation across features)
            if values.std() > 0:
                cv = abs(values.std() / values.mean()) if values.mean() != 0 else float('inf')
                if cv > 10:  # Very high variation
                    scale_mismatch_cols.append(col)
        
        if skewed_cols:
            cols = [col for col, _ in skewed_cols]
            self.issues.append(DataQualityIssue(
                category="Distribution & Statistical Properties",
                severity="moderate",
                title=f"Highly Skewed Distributions in {len(cols)} Feature(s)",
                description=f"Features with |skewness| > 2: {', '.join([f'{col} (skew={sk:.2f})' for col, sk in skewed_cols[:3]])}",
                impact="Skewed distributions violate normality assumptions and can hurt linear models.",
                recommendations=[
                    "Apply log transformation for right-skewed data",
                    "Use Box-Cox transformation for optimal normalization",
                    "Consider binning for highly skewed features",
                    "Use tree-based models (less sensitive to skewness)"
                ],
                affected_features=cols,
                metrics={"skewness": {col: sk for col, sk in skewed_cols}}
            ))
        
        if scale_mismatch_cols:
            self.issues.append(DataQualityIssue(
                category="Distribution & Statistical Properties",
                severity="minor",
                title=f"Scale Mismatches in {len(scale_mismatch_cols)} Feature(s)",
                description=f"Features with very different scales: {', '.join(scale_mismatch_cols[:5])}",
                impact="Scale mismatches can cause numerical instability and bias models toward larger-scale features.",
                recommendations=[
                    "Apply feature scaling (StandardScaler, MinMaxScaler)",
                    "Ensure all features are on similar scales before training",
                    "Consider normalization for neural networks"
                ],
                affected_features=scale_mismatch_cols
            ))
    
    def _check_multicollinearity(self, df: pd.DataFrame, target_column: Optional[str] = None) -> None:
        """Detect multicollinearity and redundant features."""
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) < 2:
            return
        
        # Exclude target from correlation analysis
        if target_column and target_column in numeric_cols:
            numeric_cols = numeric_cols.drop([target_column])
        
        if len(numeric_cols) < 2:
            return
        
        # Calculate correlation matrix
        corr_matrix = df[numeric_cols].corr().abs()
        
        # Find highly correlated pairs
        high_corr_pairs = []
        for i in range(len(corr_matrix.columns)):
            for j in range(i+1, len(corr_matrix.columns)):
                corr_val = corr_matrix.iloc[i, j]
                if corr_val > 0.9:
                    high_corr_pairs.append((
                        corr_matrix.columns[i],
                        corr_matrix.columns[j],
                        corr_val
                    ))
        
        if high_corr_pairs:
            self.issues.append(DataQualityIssue(
                category="Feature Relationships & Redundancy",
                severity="moderate",
                title=f"High Multicollinearity Detected",
                description=f"{len(high_corr_pairs)} feature pairs with correlation >0.9",
                impact="Multicollinearity can cause unstable model coefficients and reduce interpretability.",
                recommendations=[
                    "Remove one feature from each highly correlated pair",
                    "Use dimensionality reduction (PCA) to handle redundancy",
                    "Apply feature selection techniques",
                    "Consider regularization (L1/L2) to handle multicollinearity"
                ],
                metrics={"high_correlation_pairs": high_corr_pairs[:10]}
            ))
        
        # Check for perfect or near-perfect correlation
        perfect_corr = [pair for pair in high_corr_pairs if pair[2] > 0.99]
        if perfect_corr:
            self.issues.append(DataQualityIssue(
                category="Feature Relationships & Redundancy",
                severity="critical",
                title="Perfect/Near-Perfect Feature Correlation",
                description=f"{len(perfect_corr)} feature pairs with correlation >0.99 (likely duplicates)",
                impact="Perfect correlation indicates redundant features that provide no additional information.",
                recommendations=[
                    "Remove duplicate features immediately",
                    "Investigate why duplicates exist in the dataset"
                ],
                affected_features=list(set([f for pair in perfect_corr for f in pair[:2]])),
                metrics={"perfect_correlation_pairs": perfect_corr}
            ))
    
    def _analyze_target_health(self, df: pd.DataFrame, target_column: str) -> None:
        """Analyze target variable for class imbalance, label quality, etc."""
        target = df[target_column]
        
        # Check if classification or regression
        is_numeric = pd.api.types.is_numeric_dtype(target)
        unique_count = target.nunique()
        
        if not is_numeric or unique_count <= 20:
            # Classification case
            value_counts = target.value_counts(dropna=False)
            total = len(target.dropna())
            
            if total == 0:
                return
            
            # Check class imbalance
            class_proportions = value_counts / total
            min_class_pct = class_proportions.min() * 100
            max_class_pct = class_proportions.max() * 100
            
            # Severe imbalance
            if min_class_pct < 1.0:
                self.issues.append(DataQualityIssue(
                    category="Target Variable Health",
                    severity="critical",
                    title="Severe Class Imbalance",
                    description=f"Smallest class: {min_class_pct:.2f}%, Largest class: {max_class_pct:.2f}%",
                    impact="Severe imbalance causes models to ignore minority classes and achieve misleadingly high accuracy.",
                    recommendations=[
                        "Use class weights (class_weight='balanced')",
                        "Apply resampling (SMOTE, undersampling, or combination)",
                        "Use appropriate metrics (F1, precision, recall, ROC-AUC) instead of accuracy",
                        "Consider ensemble methods designed for imbalanced data"
                    ],
                    metrics={
                        "class_distribution": value_counts.to_dict(),
                        "imbalance_ratio": max_class_pct / min_class_pct if min_class_pct > 0 else float('inf')
                    }
                ))
            elif min_class_pct < 5.0:
                self.issues.append(DataQualityIssue(
                    category="Target Variable Health",
                    severity="moderate",
                    title="Moderate Class Imbalance",
                    description=f"Smallest class: {min_class_pct:.2f}%, Largest class: {max_class_pct:.2f}%",
                    impact="Moderate imbalance can still bias models toward majority classes.",
                    recommendations=[
                        "Consider class weights or resampling",
                        "Use stratified train/test splits",
                        "Monitor per-class performance metrics"
                    ],
                    metrics={"class_distribution": value_counts.to_dict()}
                ))
            
            # Check for noisy labels (if we can infer)
            if unique_count > 2:
                # Check if there are many classes with very few samples
                rare_classes = (value_counts < max(5, total * 0.01)).sum()
                if rare_classes > 0:
                    self.issues.append(DataQualityIssue(
                        category="Target Variable Health",
                        severity="minor",
                        title="Rare Classes Detected",
                        description=f"{rare_classes} classes have very few samples (<1% or <5 samples)",
                        impact="Rare classes may be difficult for models to learn and could indicate labeling errors.",
                        recommendations=[
                            "Review rare class samples for labeling errors",
                            "Consider merging rare classes or treating as 'other'",
                            "Use techniques designed for long-tail distributions"
                        ],
                        metrics={"rare_class_count": rare_classes}
                    ))
        else:
            # Regression case
            target_values = target.dropna()
            if len(target_values) > 0:
                # Check for outliers in target
                Q1 = target_values.quantile(0.25)
                Q3 = target_values.quantile(0.75)
                IQR = Q3 - Q1
                if IQR > 0:
                    outliers = ((target_values < Q1 - 3*IQR) | (target_values > Q3 + 3*IQR)).sum()
                    if outliers > len(target_values) * 0.05:
                        self.issues.append(DataQualityIssue(
                            category="Target Variable Health",
                            severity="moderate",
                            title="Outliers in Target Variable",
                            description=f"{outliers} extreme outliers detected in target (5%+ of data)",
                            impact="Target outliers can heavily influence regression models and skew predictions.",
                            recommendations=[
                                "Investigate if outliers are errors or valid extreme cases",
                                "Consider robust regression methods",
                                "Apply log transformation if target is right-skewed",
                                "Use robust evaluation metrics (MAE instead of RMSE)"
                            ],
                            metrics={"outlier_count": outliers}
                        ))
    
    def _assess_overfitting_risk(self, df: pd.DataFrame) -> None:
        """Assess risk of overfitting based on feature-to-sample ratio and high-cardinality features."""
        n_samples = len(df)
        n_features = len(df.columns)
        
        # Feature-to-sample ratio
        if n_samples > 0:
            feature_ratio = n_features / n_samples
            
            if feature_ratio > 1.0:
                self.issues.append(DataQualityIssue(
                    category="Overfitting / Underfitting Risk Indicators",
                    severity="critical",
                    title="High Feature-to-Sample Ratio",
                    description=f"{n_features} features for {n_samples} samples (ratio: {feature_ratio:.2f})",
                    impact="More features than samples guarantees overfitting without strong regularization.",
                    recommendations=[
                        "Apply aggressive feature selection",
                        "Use strong regularization (L1/L2, dropout)",
                        "Consider dimensionality reduction (PCA)",
                        "Collect more data if possible"
                    ],
                    metrics={"feature_ratio": feature_ratio, "n_features": n_features, "n_samples": n_samples}
                ))
            elif feature_ratio > 0.5:
                self.issues.append(DataQualityIssue(
                    category="Overfitting / Underfitting Risk Indicators",
                    severity="moderate",
                    title="Moderate Feature-to-Sample Ratio",
                    description=f"{n_features} features for {n_samples} samples (ratio: {feature_ratio:.2f})",
                    impact="High feature count relative to samples increases overfitting risk.",
                    recommendations=[
                        "Apply feature selection or regularization",
                        "Use cross-validation to detect overfitting",
                        "Monitor train vs validation performance gap"
                    ],
                    metrics={"feature_ratio": feature_ratio}
                ))
        
        # High-cardinality categorical features
        high_cardinality_cols = []
        for col in df.columns:
            if df[col].dtype == 'object' or df[col].dtype.name == 'category':
                unique_count = df[col].nunique()
                if unique_count > 50 and unique_count > n_samples * 0.5:
                    high_cardinality_cols.append((col, unique_count))
        
        if high_cardinality_cols:
            cols = [col for col, _ in high_cardinality_cols]
            self.issues.append(DataQualityIssue(
                category="Overfitting / Underfitting Risk Indicators",
                severity="moderate",
                title=f"High-Cardinality Categorical Features",
                description=f"{len(cols)} features with very high cardinality: {', '.join([f'{col} ({count} unique)' for col, count in high_cardinality_cols[:3]])}",
                impact="High-cardinality features can cause overfitting, especially with one-hot encoding.",
                recommendations=[
                    "Apply target encoding or frequency encoding instead of one-hot",
                    "Group rare categories into 'other'",
                    "Consider feature hashing for very high cardinality",
                    "Use embedding layers (for neural networks)"
                ],
                affected_features=cols,
                metrics={"cardinality": {col: count for col, count in high_cardinality_cols}}
            ))
    
    def _detect_leakage(self, df: pd.DataFrame, target_column: str) -> None:
        """Detect potential data leakage issues."""
        if target_column not in df.columns:
            return
        
        target = df[target_column]
        leakage_features = []
        
        # Check for perfect or near-perfect correlation with target
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if target_column in numeric_cols:
            numeric_cols = numeric_cols.drop([target_column])
        
        for col in numeric_cols:
            if col == target_column:
                continue
            
            corr = df[[col, target_column]].corr().iloc[0, 1]
            if abs(corr) > 0.99:
                leakage_features.append((col, corr))
        
        # Check for features that would not be available at prediction time
        # Common leakage indicators in column names
        leakage_keywords = ['target', 'label', 'outcome', 'result', 'prediction', 'score', 'id']
        suspicious_cols = []
        for col in df.columns:
            if col == target_column:
                continue
            col_lower = col.lower()
            if any(keyword in col_lower for keyword in leakage_keywords):
                # Check if it's actually highly correlated
                if col in numeric_cols:
                    corr = abs(df[[col, target_column]].corr().iloc[0, 1])
                    if corr > 0.8:
                        suspicious_cols.append(col)
        
        if leakage_features:
            cols = [col for col, _ in leakage_features]
            self.issues.append(DataQualityIssue(
                category="Data Leakage & Temporal Issues",
                severity="critical",
                title="Potential Target Leakage Detected",
                description=f"{len(cols)} features with near-perfect correlation (>0.99) with target: {', '.join(cols[:3])}",
                impact="Target leakage creates unrealistically high performance that won't generalize to production.",
                recommendations=[
                    "Remove leaking features immediately",
                    "Investigate why features leak (data collection issue?)",
                    "Ensure train/test split happens before any feature engineering"
                ],
                affected_features=cols,
                metrics={"leakage_correlations": {col: corr for col, corr in leakage_features}}
            ))
        
        if suspicious_cols:
            self.issues.append(DataQualityIssue(
                category="Data Leakage & Temporal Issues",
                severity="moderate",
                title="Suspicious Features (Possible Leakage)",
                description=f"Features with suspicious names and high target correlation: {', '.join(suspicious_cols[:3])}",
                impact="These features may contain information that won't be available at prediction time.",
                recommendations=[
                    "Review feature definitions to ensure availability at prediction time",
                    "Remove features that won't be available in production",
                    "Document feature availability timeline"
                ],
                affected_features=suspicious_cols
            ))
    
    def _detect_bias(self, df: pd.DataFrame, target_column: Optional[str] = None) -> None:
        """Detect sampling bias and underrepresented groups."""
        # Check for underrepresented groups in categorical features
        categorical_cols = df.select_dtypes(include=['object', 'category']).columns
        
        if target_column and target_column in categorical_cols:
            categorical_cols = categorical_cols.drop([target_column])
        
        underrepresented_groups = []
        
        for col in categorical_cols:
            value_counts = df[col].value_counts(dropna=False)
            total = len(df[col].dropna())
            if total == 0:
                continue
            
            # Groups with <1% representation
            rare_groups = value_counts[value_counts < max(1, total * 0.01)]
            if len(rare_groups) > 0:
                underrepresented_groups.append((col, len(rare_groups)))
        
        if underrepresented_groups:
            cols = [col for col, _ in underrepresented_groups]
            self.issues.append(DataQualityIssue(
                category="Dataset Bias & Representativeness",
                severity="minor",
                title=f"Underrepresented Groups in {len(cols)} Feature(s)",
                description=f"Categorical features with groups representing <1% of data",
                impact="Underrepresented groups may not be well-learned by models, affecting fairness and generalization.",
                recommendations=[
                    "Collect more data for underrepresented groups if possible",
                    "Use stratified sampling to ensure group representation",
                    "Monitor model performance across different groups",
                    "Consider fairness-aware modeling techniques"
                ],
                affected_features=cols,
                metrics={"underrepresented_groups": {col: count for col, count in underrepresented_groups}}
            ))
    
    def _calculate_quality_score(self) -> float:
        """Calculate weighted quality score (0-100) based on issue severity."""
        if not self.issues:
            return 100.0
        
        # Weight by severity
        severity_weights = {
            "critical": 10.0,
            "moderate": 5.0,
            "minor": 2.0
        }
        
        total_penalty = sum(severity_weights.get(issue.severity, 1.0) for issue in self.issues)
        
        # Normalize to 0-100 scale (max penalty of 50 points for a perfect 0 score)
        max_penalty = 50.0
        penalty = min(total_penalty, max_penalty)
        score = max(0.0, 100.0 - (penalty / max_penalty * 100))
        
        return round(score, 1)
    
    def _categorize_issues(self) -> Dict[str, List[DataQualityIssue]]:
        """Group issues by category."""
        categorized = {}
        for issue in self.issues:
            if issue.category not in categorized:
                categorized[issue.category] = []
            categorized[issue.category].append(issue)
        return categorized
    
    def _generate_summary(self, quality_score: float, issues_by_category: Dict[str, List[DataQualityIssue]]) -> str:
        """Generate a human-readable summary."""
        total_issues = len(self.issues)
        critical_count = sum(1 for issue in self.issues if issue.severity == "critical")
        moderate_count = sum(1 for issue in self.issues if issue.severity == "moderate")
        minor_count = sum(1 for issue in self.issues if issue.severity == "minor")
        
        if total_issues == 0:
            return "No data quality issues detected. Dataset appears clean."
        
        summary = f"Quality Score: {quality_score}/100\n"
        summary += f"Total Issues: {total_issues} ({critical_count} critical, {moderate_count} moderate, {minor_count} minor)\n"
        summary += f"Issues across {len(issues_by_category)} categories."
        
        return summary
