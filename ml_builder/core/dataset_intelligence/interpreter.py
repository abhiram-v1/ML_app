from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd


@dataclass
class DataQualityIssue:
    """Enhanced data quality issue with intelligence layer metadata."""
    category: str
    severity: str  # "critical", "moderate", "minor"
    title: str
    description: str
    impact: str
    recommendations: List[str]
    affected_features: Optional[List[str]] = None
    metrics: Optional[Dict[str, Any]] = None
    signal_sources: Optional[List[str]] = None  # Which extractors detected this
    confidence: Optional[float] = None  # Confidence score
    compound_risk: bool = False  # Multi-signal issue


class SignalInterpreter:
    """Intelligence layer that interprets signals and generates actionable issues."""
    
    def __init__(self):
        self.issues: List[DataQualityIssue] = []
    
    def interpret(
        self,
        signals: Dict[str, Dict[str, Any]],
        df: pd.DataFrame,
        target_column: Optional[str] = None
    ) -> List[DataQualityIssue]:
        """
        Interpret signals and generate prioritized issues.
        
        Args:
            signals: Dictionary of signals from all extractors
            df: Original DataFrame
            target_column: Optional target column name
            
        Returns:
            List of DataQualityIssue objects
        """
        self.issues = []
        
        # Aggregate signals
        aggregated = self._aggregate_signals(signals, df, target_column)
        
        # Detect compound risks
        compound_risks = self._detect_compound_risks(aggregated, df, target_column)
        
        # Generate issues from signals
        self._generate_issues_from_signals(aggregated, compound_risks, df, target_column)
        
        # Prioritize issues
        self._prioritize_issues()
        
        return self.issues
    
    def _aggregate_signals(
        self,
        signals: Dict[str, Dict[str, Any]],
        df: pd.DataFrame,
        target_column: Optional[str] = None
    ) -> Dict[str, Any]:
        """Aggregate signals from all extractors into unified structure."""
        profile_signals = signals.get("profile", {})
        label_signals = signals.get("label_quality", {})
        anomaly_signals = signals.get("anomaly", {})
        integrity_signals = signals.get("integrity", {})
        
        return {
            "missing_patterns": profile_signals.get("missing_patterns", {}),
            "distribution_issues": profile_signals.get("distribution_issues", []),
            "cardinality_issues": profile_signals.get("cardinality_issues", []),
            "redundancy_signals": profile_signals.get("redundancy_signals", []),
            "constant_features": profile_signals.get("constant_features", []),
            "mislabeled_samples": label_signals.get("mislabeled_samples", []),
            "ambiguous_labels": label_signals.get("ambiguous_labels", []),
            "duplicate_samples": label_signals.get("duplicate_samples", []),
            "label_quality_score": label_signals.get("label_quality_score", 1.0),
            "outlier_indices": anomaly_signals.get("outlier_indices", []),
            "outlier_scores": anomaly_signals.get("outlier_scores", {}),
            "feature_anomaly_concentration": anomaly_signals.get("feature_anomaly_concentration", {}),
            "univariate_outliers": anomaly_signals.get("univariate_outliers", {}),
            "schema_violations": integrity_signals.get("schema_violations", []),
            "integrity_score": integrity_signals.get("integrity_score", 1.0),
        }
    
    def _detect_compound_risks(
        self,
        aggregated: Dict[str, Any],
        df: pd.DataFrame,
        target_column: Optional[str] = None
    ) -> Dict[str, Any]:
        """Detect multi-signal compound risks."""
        compound_risks = {}
        
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        
        # Check for features with multiple issues
        for col in numeric_cols:
            if col == target_column:
                continue
            
            issues = []
            
            # Check distribution issues
            dist_issues = [d for d in aggregated["distribution_issues"] if d.get("feature") == col]
            if dist_issues:
                issues.append("distribution")
            
            # Check anomaly concentration
            if col in aggregated["feature_anomaly_concentration"]:
                conc = aggregated["feature_anomaly_concentration"][col]
                if conc > 0.1:
                    issues.append("anomaly")
            
            # Check missing patterns
            if col in aggregated["missing_patterns"]:
                missing_pct = aggregated["missing_patterns"][col].get("percentage", 0)
                if missing_pct > 10:
                    issues.append("missing")
            
            # Compound risk: multiple issues on same feature
            if len(issues) >= 2:
                compound_risks[col] = {
                    "issues": issues,
                    "severity": "high" if len(issues) >= 3 else "moderate",
                }
        
        return compound_risks
    
    def _generate_issues_from_signals(
        self,
        aggregated: Dict[str, Any],
        compound_risks: Dict[str, Any],
        df: pd.DataFrame,
        target_column: Optional[str] = None
    ) -> None:
        """Generate DataQualityIssue objects from aggregated signals."""
        
        # 1. Data Quality & Integrity
        self._process_missing_values(aggregated["missing_patterns"], df)
        self._process_duplicates(aggregated["duplicate_samples"], df)
        self._process_integrity_violations(aggregated["schema_violations"], df)
        
        # 2. Noise & Signal Quality
        self._process_anomaly_concentration(aggregated["feature_anomaly_concentration"], df)
        self._process_label_quality(aggregated, df, target_column)
        
        # 3. Outliers & Anomalies
        self._process_outliers(aggregated, df)
        
        # 4. Distribution & Statistical Properties
        self._process_distributions(aggregated["distribution_issues"], df)
        self._process_constant_features(aggregated["constant_features"], df)
        
        # 5. Feature Type Issues (ML-specific)
        self._process_categorical_features(df, target_column)
        self._process_high_cardinality(aggregated["cardinality_issues"], df, target_column)
        
        # 6. Feature Relationships & Redundancy
        self._process_redundancy(aggregated["redundancy_signals"], df, target_column)
        
        # 7. Scale Issues
        self._process_scale_mismatches(df, target_column)
        
        # 8. Target Variable Health
        if target_column:
            self._process_target_health(aggregated, df, target_column)
        
        # 9. Overfitting Risk
        self._process_overfitting_risk(aggregated, df)
        
        # 10. Data Leakage
        if target_column:
            self._process_leakage(aggregated, df, target_column)
        
        # 11. Compound Risks
        self._process_compound_risks(compound_risks, df)
    
    def _process_missing_values(self, missing_patterns: Dict, df: pd.DataFrame) -> None:
        """Process missing value patterns."""
        if not missing_patterns:
            return
        
        high_missing = {}
        moderate_missing = {}
        
        for col, info in missing_patterns.items():
            pct = info.get("percentage", 0)
            if pct > 50:
                high_missing[col] = pct
            elif pct > 10:
                moderate_missing[col] = pct
        
        if high_missing:
            self.issues.append(DataQualityIssue(
                category="Data Quality & Integrity",
                severity="critical",
                title=f"High Missing Values in {len(high_missing)} Column(s)",
                description=f"Columns with >50% missing: {', '.join(list(high_missing.keys())[:5])}",
                impact="High missing data severely degrades model performance and leads to biased estimates.",
                recommendations=[
                    "Consider removing columns with >80% missing values",
                    "Use domain knowledge to determine if missingness is informative",
                    "Apply appropriate imputation strategies (mean/median for numeric, mode for categorical)",
                    "Consider multiple imputation for critical features"
                ],
                affected_features=list(high_missing.keys()),
                metrics={"missing_percentage": high_missing},
                signal_sources=["profile"],
                confidence=1.0
            ))
        
        if moderate_missing:
            self.issues.append(DataQualityIssue(
                category="Data Quality & Integrity",
                severity="moderate",
                title=f"Moderate Missing Values in {len(moderate_missing)} Column(s)",
                description=f"Columns with 10-50% missing: {', '.join(list(moderate_missing.keys())[:5])}",
                impact="Moderate missing data requires careful handling to avoid introducing bias.",
                recommendations=[
                    "Investigate missingness patterns (MCAR/MAR/MNAR)",
                    "Use appropriate imputation strategies",
                    "Consider creating missing indicator features"
                ],
                affected_features=list(moderate_missing.keys()),
                metrics={"missing_percentage": moderate_missing},
                signal_sources=["profile"],
                confidence=0.9
            ))
    
    def _process_duplicates(self, duplicate_samples: List, df: pd.DataFrame) -> None:
        """Process duplicate samples."""
        if not duplicate_samples:
            return
        
        dup_count = len(duplicate_samples)
        dup_pct = (dup_count / len(df)) * 100 if len(df) > 0 else 0
        
        severity = "critical" if dup_pct > 5 else "moderate" if dup_pct > 1 else "minor"
        
        self.issues.append(DataQualityIssue(
            category="Data Quality & Integrity",
            severity=severity,
            title=f"{dup_count} Duplicate Samples Detected",
            description=f"{dup_pct:.2f}% of samples are duplicates or near-duplicates",
            impact="Duplicate samples can inflate model performance metrics and cause data leakage in train/test splits.",
                recommendations=[
                    "Remove duplicate rows before train/test splitting",
                    "Investigate why duplicates exist in the dataset",
                    "Ensure proper deduplication is applied during data collection",
                ],
            metrics={"duplicate_count": dup_count, "duplicate_percentage": dup_pct},
            signal_sources=["label_quality"],
            confidence=0.95
        ))
    
    def _process_integrity_violations(self, violations: List, df: pd.DataFrame) -> None:
        """Process integrity violations."""
        if not violations:
            return
        
        critical_violations = [v for v in violations if v.get("type") in ["unexpected_null", "mixed_types"]]
        moderate_violations = [v for v in violations if v.get("type") == "invalid_range"]
        
        if critical_violations:
            affected_cols = [v["column"] for v in critical_violations]
            self.issues.append(DataQualityIssue(
                category="Data Quality & Integrity",
                severity="critical",
                title=f"Critical Integrity Violations in {len(affected_cols)} Column(s)",
                description=f"Schema violations detected: {', '.join(affected_cols[:5])}",
                impact="Integrity violations indicate data corruption or collection errors that will cause model failures.",
                recommendations=[
                    "Standardize categorical values (consistent case and spacing)",
                    "Remove or correct invalid values (e.g., negative ages)",
                    "Ensure data type consistency across the dataset",
                ],
                affected_features=affected_cols,
                metrics={"violations": critical_violations},
                signal_sources=["integrity"],
                confidence=1.0
            ))
    
    def _process_anomaly_concentration(self, concentrations: Dict, df: pd.DataFrame) -> None:
        """Process anomaly concentration."""
        high_concentration = {k: v for k, v in concentrations.items() if v > 0.1}
        
        if high_concentration:
            self.issues.append(DataQualityIssue(
                category="Noise & Signal Quality",
                severity="moderate",
                title=f"High Anomaly Concentration in {len(high_concentration)} Feature(s)",
                description=f"Features with >10% anomalies: {', '.join(list(high_concentration.keys())[:5])}",
                impact="High anomaly concentration suggests noisy features that can hurt model generalization.",
                recommendations=[
                    "Investigate if anomalies are errors (remove) or valid extreme cases (keep)",
                    "Consider robust scaling instead of standard scaling",
                    "Use transformations to reduce outlier impact",
                    "Consider robust models (e.g., robust regression)"
                ],
                affected_features=list(high_concentration.keys()),
                metrics={"anomaly_concentration": high_concentration},
                signal_sources=["anomaly"],
                confidence=0.85
            ))
    
    def _process_label_quality(self, aggregated: Dict, df: pd.DataFrame, target_column: Optional[str]) -> None:
        """Process label quality issues."""
        if not target_column:
            return
        
        mislabeled = aggregated.get("mislabeled_samples", [])
        label_quality_score = aggregated.get("label_quality_score", 1.0)
        
        if len(mislabeled) > 0:
            mislabel_rate = len(mislabeled) / len(df) if len(df) > 0 else 0
            
            severity = "critical" if mislabel_rate > 0.1 else "moderate" if mislabel_rate > 0.05 else "minor"
            
            self.issues.append(DataQualityIssue(
                category="Target Variable Health",
                severity=severity,
                title=f"Label Quality Issues Detected",
                description=f"{len(mislabeled)} samples ({mislabel_rate*100:.1f}%) identified as potentially mislabeled",
                impact="Mislabeled samples cause model confusion and degrade performance, especially in classification tasks.",
                recommendations=[
                    "Review mislabeled samples manually",
                    "Use cleanlab's label cleaning tools to correct labels",
                    "Consider re-labeling ambiguous samples",
                    "Document label quality issues for model interpretation"
                ],
                metrics={
                    "mislabeled_count": len(mislabeled),
                    "mislabel_rate": mislabel_rate,
                    "label_quality_score": label_quality_score
                },
                signal_sources=["label_quality"],
                confidence=0.8
            ))
    
    def _process_outliers(self, aggregated: Dict, df: pd.DataFrame) -> None:
        """Process outlier detection results."""
        outlier_indices = aggregated.get("outlier_indices", [])
        univariate_outliers = aggregated.get("univariate_outliers", {})
        
        if len(outlier_indices) > 0:
            outlier_pct = (len(outlier_indices) / len(df)) * 100 if len(df) > 0 else 0
            
            if outlier_pct > 10:
                severity = "moderate"
            elif outlier_pct > 5:
                severity = "minor"
            else:
                return
            
            self.issues.append(DataQualityIssue(
                category="Outliers & Anomalies",
                severity=severity,
                title=f"Multivariate Outliers Detected",
                description=f"{outlier_pct:.1f}% of samples identified as multivariate outliers",
                impact="High outlier density can skew model training and lead to poor generalization.",
                recommendations=[
                    "Review outlier samples manually to determine if they're errors",
                    "Consider robust scaling (RobustScaler) instead of StandardScaler",
                    "Use transformations (log, sqrt) to reduce outlier impact",
                    "Consider capping outliers at reasonable bounds"
                ],
                metrics={"outlier_count": len(outlier_indices), "outlier_percentage": outlier_pct},
                signal_sources=["anomaly"],
                confidence=0.75
            ))
    
    def _process_distributions(self, distribution_issues: List, df: pd.DataFrame) -> None:
        """Process distribution issues."""
        if not distribution_issues:
            return
        
        skewed_features = [d for d in distribution_issues if d.get("type") == "skewness" and abs(d.get("value", 0)) > 2]
        
        if skewed_features:
            affected = [d["feature"] for d in skewed_features]
            self.issues.append(DataQualityIssue(
                category="Distribution & Statistical Properties",
                severity="moderate",
                title=f"Highly Skewed Distributions in {len(affected)} Feature(s)",
                description=f"Features with |skewness| > 2: {', '.join(affected[:5])}",
                impact="Skewed distributions violate normality assumptions and can hurt linear models.",
                recommendations=[
                    "Apply log transformation for right-skewed features (positive values only)",
                    "Use Box-Cox or Yeo-Johnson transformations for optimal normalization",
                    "Consider square root transformation for moderate skewness",
                    "Note: Tree-based models are less sensitive to skewness",
                ],
                affected_features=affected,
                metrics={"skewness": {d["feature"]: d["value"] for d in skewed_features}},
                signal_sources=["profile"],
                confidence=0.9
            ))
    
    def _process_constant_features(self, constant_features: List, df: pd.DataFrame) -> None:
        """Process constant/near-constant features."""
        if constant_features:
            self.issues.append(DataQualityIssue(
                category="Feature Relationships & Redundancy",
                severity="moderate",
                title=f"Constant/Near-Constant Features Detected",
                description=f"{len(constant_features)} features with no or very low variance: {', '.join(constant_features[:5])}",
                impact="Constant features provide no information and can cause numerical issues in some models.",
                recommendations=[
                    "Remove constant features before training",
                    "Investigate why features are constant (data collection issue?)"
                ],
                affected_features=constant_features,
                signal_sources=["profile"],
                confidence=1.0
            ))
    
    def _process_redundancy(self, redundancy_signals: List, df: pd.DataFrame, target_column: Optional[str]) -> None:
        """Process redundant feature pairs."""
        if not redundancy_signals:
            return
        
        perfect_corr = [r for r in redundancy_signals if r.get("correlation", 0) > 0.99]
        high_corr = [r for r in redundancy_signals if 0.9 < r.get("correlation", 0) <= 0.99]
        
        if perfect_corr:
            affected = list(set([r["feature1"] for r in perfect_corr] + [r["feature2"] for r in perfect_corr]))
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
                affected_features=affected,
                metrics={"perfect_correlation_pairs": perfect_corr},
                signal_sources=["profile"],
                confidence=1.0
            ))
        
        if high_corr:
            self.issues.append(DataQualityIssue(
                category="Feature Relationships & Redundancy",
                severity="moderate",
                title=f"High Multicollinearity Detected",
                description=f"{len(high_corr)} feature pairs with correlation >0.9",
                impact="Multicollinearity can cause unstable model coefficients and reduce interpretability.",
                recommendations=[
                    "Remove one feature from each highly correlated pair",
                    "Use dimensionality reduction (PCA) to handle redundancy",
                    "Apply feature selection to identify and remove redundant features",
                    "Consider regularization (L1/L2) which can handle multicollinearity better",
                ],
                metrics={"high_correlation_pairs": high_corr[:10]},
                signal_sources=["profile"],
                confidence=0.9
            ))
    
    def _process_categorical_features(self, df: pd.DataFrame, target_column: Optional[str]) -> None:
        """Detect high proportion of categorical features - critical ML issue."""
        feature_cols = [col for col in df.columns if col != target_column]
        if not feature_cols:
            return
        
        categorical_cols = []
        for col in feature_cols:
            if df[col].dtype == 'object' or df[col].dtype.name == 'category':
                categorical_cols.append(col)
        
        total_features = len(feature_cols)
        categorical_count = len(categorical_cols)
        
        if total_features == 0:
            return
        
        categorical_ratio = (categorical_count / total_features) * 100
        
        # Critical if >50% of features are categorical
        if categorical_ratio > 50:
            self.issues.append(DataQualityIssue(
                category="Feature Types",
                severity="critical",
                title="High Proportion of Categorical Features",
                description=f"{categorical_count} out of {total_features} features ({categorical_ratio:.1f}%) are categorical. Most ML algorithms require numerical features.",
                impact="Most machine learning algorithms cannot directly process categorical features. They must be encoded to numerical values, which can significantly increase dimensionality and complexity.",
                recommendations=[
                    "Encode categorical features to numerical representations (one-hot, ordinal, or target encoding)",
                    "Consider the trade-offs: one-hot encoding increases dimensionality, ordinal encoding may introduce false ordering",
                    "For high-cardinality features, consider target encoding or feature hashing instead of one-hot",
                ],
                affected_features=categorical_cols,
                metrics={
                    "categorical_count": categorical_count,
                    "total_features": total_features,
                    "categorical_ratio": categorical_ratio,
                },
                signal_sources=["profile"],
                confidence=1.0
            ))
        elif categorical_ratio > 30:
            self.issues.append(DataQualityIssue(
                category="Feature Types",
                severity="moderate",
                title="Moderate Proportion of Categorical Features",
                description=f"{categorical_count} out of {total_features} features ({categorical_ratio:.1f}%) are categorical.",
                impact="Categorical features need encoding before use in most ML algorithms, which requires preprocessing steps.",
                recommendations=[
                    "Apply appropriate encoding methods to convert categorical to numerical features",
                    "Choose encoding strategy based on cardinality and relationship with target",
                ],
                affected_features=categorical_cols,
                metrics={
                    "categorical_count": categorical_count,
                    "total_features": total_features,
                    "categorical_ratio": categorical_ratio,
                },
                signal_sources=["profile"],
                confidence=0.9
            ))
    
    def _process_high_cardinality(self, cardinality_issues: List, df: pd.DataFrame, target_column: Optional[str]) -> None:
        """Process high-cardinality categorical features."""
        if not cardinality_issues:
            return
        
        high_card_cols = [c["feature"] for c in cardinality_issues]
        # Format description with feature names and counts
        desc_parts = []
        for c in cardinality_issues[:3]:
            feat_name = c["feature"]
            count = c["unique_count"]
            desc_parts.append(f"{feat_name} ({count} unique)")
        description = f"{len(high_card_cols)} features with very high cardinality: {', '.join(desc_parts)}"
        
        self.issues.append(DataQualityIssue(
            category="Feature Types",
            severity="moderate",
            title="High-Cardinality Categorical Features",
            description=description,
            impact="High-cardinality categorical features create many features when one-hot encoded, leading to overfitting, increased memory usage, and poor model generalization.",
            recommendations=[
                "Group rare categories into an 'other' category to reduce cardinality",
                "Use target encoding or frequency encoding instead of one-hot encoding",
                "Consider feature hashing for extremely high cardinality features",
                "Evaluate if high-cardinality features are actually useful (may be identifiers or noise)",
            ],
            affected_features=high_card_cols,
            metrics={"cardinality": {c["feature"]: c["unique_count"] for c in cardinality_issues}},
            signal_sources=["profile"],
            confidence=0.9
        ))
    
    def _process_scale_mismatches(self, df: pd.DataFrame, target_column: Optional[str]) -> None:
        """Check for scale mismatches - affects distance-based and gradient-based algorithms."""
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if target_column and target_column in numeric_cols:
            numeric_cols = numeric_cols.drop([target_column])
        
        if len(numeric_cols) < 2:
            return
        
        # Check if features have vastly different scales
        scales = {}
        for col in numeric_cols:
            values = df[col].dropna()
            if len(values) > 0 and values.std() > 0:
                scales[col] = values.std()
        
        if len(scales) < 2:
            return
        
        scale_values = list(scales.values())
        max_scale = max(scale_values)
        min_scale = min(scale_values)
        
        # If max scale is >100x larger than min scale, flag as mismatch
        if max_scale > 0 and min_scale > 0 and (max_scale / min_scale) > 100:
            self.issues.append(DataQualityIssue(
                category="Feature Distributions",
                severity="moderate",
                title="Significant Feature Scale Mismatches",
                description=f"Features have vastly different scales (largest scale is {max_scale/min_scale:.0f}x larger than smallest)",
                impact="Scale mismatches bias models toward larger-scale features, especially in distance-based (KNN, SVM) and gradient-based (neural networks, regression) algorithms.",
                recommendations=[
                    "Apply feature scaling to normalize all features to similar scales",
                    "Use standardization (zero mean, unit variance) or normalization (0-1 range)",
                    "Note: Tree-based models (Random Forest, XGBoost) are less sensitive to scale",
                ],
                affected_features=list(numeric_cols),
                metrics={"scale_ratio": max_scale / min_scale},
                signal_sources=["profile"],
                confidence=0.9
            ))
    
    def _process_target_health(self, aggregated: Dict, df: pd.DataFrame, target_column: str) -> None:
        """Process target variable health."""
        if target_column not in df.columns:
            return
        
        target = df[target_column]
        is_numeric = pd.api.types.is_numeric_dtype(target)
        unique_count = target.nunique()
        
        if not is_numeric or unique_count <= 20:
            # Classification case
            value_counts = target.value_counts(dropna=False)
            total = len(target.dropna())
            
            if total == 0:
                return
            
            class_proportions = value_counts / total
            min_class_pct = class_proportions.min() * 100
            max_class_pct = class_proportions.max() * 100
            
            if min_class_pct < 1.0:
                self.issues.append(DataQualityIssue(
                    category="Target Variable Health",
                    severity="critical",
                    title="Severe Class Imbalance",
                    description=f"Smallest class: {min_class_pct:.2f}%, Largest class: {max_class_pct:.2f}%",
                    impact="Severe imbalance causes models to ignore minority classes and achieve misleadingly high accuracy.",
                recommendations=[
                    "Use class weights to balance importance of classes",
                    "Apply resampling techniques (oversampling minority, undersampling majority, or combination)",
                    "Use appropriate evaluation metrics (F1, precision, recall, ROC-AUC) instead of accuracy",
                    "Consider ensemble methods designed for imbalanced data",
                ],
                    metrics={
                        "class_distribution": value_counts.to_dict(),
                        "imbalance_ratio": max_class_pct / min_class_pct if min_class_pct > 0 else float('inf')
                    },
                    signal_sources=["profile"],
                    confidence=1.0
                ))
    
    def _process_overfitting_risk(self, aggregated: Dict, df: pd.DataFrame) -> None:
        """Process overfitting risk indicators."""
        n_samples = len(df)
        n_features = len(df.columns)
        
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
                        "Apply aggressive feature selection to reduce dimensionality",
                        "Use strong regularization (L1/L2, dropout for neural networks)",
                        "Consider dimensionality reduction (PCA) to compress features",
                        "Collect more data if possible",
                    ],
                    metrics={"feature_ratio": feature_ratio, "n_features": n_features, "n_samples": n_samples},
                    signal_sources=["profile"],
                    confidence=1.0
                ))
            
            # High cardinality features
            cardinality_issues = aggregated.get("cardinality_issues", [])
            if cardinality_issues:
                high_card_cols = [c["feature"] for c in cardinality_issues]
                self.issues.append(DataQualityIssue(
                    category="Overfitting / Underfitting Risk Indicators",
                    severity="moderate",
                    title=f"High-Cardinality Categorical Features",
                    description=f"{len(high_card_cols)} features with very high cardinality: {', '.join(high_card_cols[:3])}",
                    impact="High-cardinality features can cause overfitting, especially with one-hot encoding.",
                    recommendations=[
                        "Group rare categories into an 'other' category to reduce cardinality",
                        "Use target encoding or frequency encoding instead of one-hot encoding",
                        "Consider feature hashing for extremely high cardinality features",
                        "Evaluate if high-cardinality features are actually useful (may be identifiers or noise)",
                    ],
                    affected_features=high_card_cols,
                    metrics={"cardinality": {c["feature"]: c["unique_count"] for c in cardinality_issues}},
                    signal_sources=["profile"],
                    confidence=0.9
                ))
    
    def _process_leakage(self, aggregated: Dict, df: pd.DataFrame, target_column: str) -> None:
        """Process data leakage detection."""
        if target_column not in df.columns:
            return
        
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if target_column in numeric_cols:
            numeric_cols = numeric_cols.drop([target_column])
        
        leakage_features = []
        for col in numeric_cols:
            corr = abs(df[[col, target_column]].corr().iloc[0, 1])
            if corr > 0.99:
                leakage_features.append((col, corr))
        
        if leakage_features:
            cols = [f[0] for f in leakage_features]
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
                metrics={"leakage_correlations": {f[0]: f[1] for f in leakage_features}},
                signal_sources=["profile"],
                confidence=1.0
            ))
    
    def _process_compound_risks(self, compound_risks: Dict, df: pd.DataFrame) -> None:
        """Process compound risks (multi-signal issues)."""
        for feature, risk_info in compound_risks.items():
            issues_list = risk_info.get("issues", [])
            severity = risk_info.get("severity", "moderate")
            
            severity_map = {"high": "critical", "moderate": "moderate"}
            mapped_severity = severity_map.get(severity, "moderate")
            
            self.issues.append(DataQualityIssue(
                category="Distribution & Statistical Properties",
                severity=mapped_severity,
                title=f"Compound Risk: Multiple Issues in '{feature}'",
                description=f"Feature '{feature}' exhibits multiple problems: {', '.join(issues_list)}",
                impact="Features with multiple issues are highly problematic and require immediate attention.",
                recommendations=[
                    "Prioritize this feature for data cleaning",
                    "Consider removing feature if issues cannot be resolved",
                    "Apply multiple preprocessing steps (imputation, transformation, outlier handling)"
                ],
                affected_features=[feature],
                metrics={"compound_issues": issues_list},
                signal_sources=["profile", "anomaly"],
                confidence=0.95,
                compound_risk=True
            ))
    
    def _prioritize_issues(self) -> None:
        """Prioritize issues by severity and impact."""
        severity_order = {"critical": 0, "moderate": 1, "minor": 2}
        self.issues.sort(key=lambda x: (
            severity_order.get(x.severity, 3),
            -x.confidence if x.confidence else 0,
            x.compound_risk  # Compound risks first within same severity
        ))
    
    def calculate_quality_score(
        self,
        signals: Dict[str, Dict[str, Any]],
        issues: List[DataQualityIssue]
    ) -> float:
        """
        Calculate ML suitability score from signals and issues.
        
        ML-focused scoring weights issues based on their impact on machine learning:
        - Critical ML blockers (categorical features, overfitting, leakage): 40%
        - Data quality issues (missing values, duplicates): 25%
        - Distribution & feature issues (skewness, outliers, scale): 20%
        - Target quality (class imbalance): 10%
        - Feature relationships (multicollinearity, constants): 5%
        """
        # Start with base score
        base_score = 100.0
        
        # ML impact weights for different issue types
        ml_impact_weights = {
            # Critical ML blockers
            "High Proportion of Categorical Features": 25.0,
            "High Feature-to-Sample Ratio": 20.0,
            "Potential Target Leakage Detected": 20.0,
            "High Missing Values": 15.0,
            "Perfect/Near-Perfect Feature Correlation": 15.0,
            
            # Moderate ML issues
            "Moderate Proportion of Categorical Features": 10.0,
            "High-Cardinality Categorical Features": 8.0,
            "Severe Class Imbalance": 12.0,
            "High Outlier Percentage": 8.0,
            "Highly Skewed Distributions": 7.0,
            "High Multicollinearity Detected": 6.0,
        }
        
        # Calculate penalties based on issues
        critical_penalty = 0.0
        moderate_penalty = 0.0
        minor_penalty = 0.0
        
        for issue in issues:
            # Base penalty from severity
            if issue.severity == "critical":
                base_penalty = 15.0
            elif issue.severity == "moderate":
                base_penalty = 7.0
            else:
                base_penalty = 3.0
            
            # Apply ML-specific weight
            ml_weight = ml_impact_weights.get(issue.title, 1.0)
            penalty = base_penalty * ml_weight / 10.0
            
            if issue.severity == "critical":
                critical_penalty += penalty
            elif issue.severity == "moderate":
                moderate_penalty += penalty
            else:
                minor_penalty += penalty
        
        # Apply penalties (moderate and minor are weighted less)
        total_penalty = critical_penalty + (moderate_penalty * 0.6) + (minor_penalty * 0.3)
        total_penalty = min(total_penalty, 95.0)  # Cap at 95
        
        score = max(0.0, base_score - total_penalty)
        
        return max(0.0, min(100.0, score))
    
    def _categorize_issues(self) -> Dict[str, List[DataQualityIssue]]:
        """Group issues by category."""
        categorized = {}
        for issue in self.issues:
            if issue.category not in categorized:
                categorized[issue.category] = []
            categorized[issue.category].append(issue)
        return categorized
    
    def _generate_summary(self, quality_score: float, issues_by_category: Dict[str, List[DataQualityIssue]]) -> str:
        """Generate human-readable summary."""
        total_issues = len(self.issues)
        critical_count = sum(1 for issue in self.issues if issue.severity == "critical")
        moderate_count = sum(1 for issue in self.issues if issue.severity == "moderate")
        minor_count = sum(1 for issue in self.issues if issue.severity == "minor")
        
        if total_issues == 0:
            return "No ML readiness issues detected. Dataset appears suitable for machine learning."
        
        # Determine suitability level
        if quality_score >= 80:
            suitability = "Good"
        elif quality_score >= 60:
            suitability = "Moderate"
        elif quality_score >= 40:
            suitability = "Poor"
        else:
            suitability = "Very Poor"
        
        summary = f"ML Suitability Score: {quality_score:.1f}/100 ({suitability})\n"
        summary += f"Total Issues: {total_issues} ({critical_count} critical, {moderate_count} moderate, {minor_count} minor)\n"
        summary += f"Issues across {len(issues_by_category)} categories."
        
        return summary
