"""Background worker for analyzing dataset insights."""

from __future__ import annotations

import traceback
from typing import Any, Dict, Optional

import pandas as pd
import numpy as np
from PySide6.QtCore import QObject, QRunnable, Signal, Slot

from ..core.dataset_manager import DatasetRef


class DatasetInsightsSignals(QObject):
    """Signals for the DatasetInsightsWorker."""
    finished = Signal(dict)  # Emits insights dict
    error = Signal(str)  # Emits error message
    progress = Signal(str)  # Status message


class DatasetInsightsWorker(QRunnable):
    """Async worker for computing dataset insights."""
    
    def __init__(self, dataset_ref: DatasetRef) -> None:
        super().__init__()
        self.dataset_ref = dataset_ref
        self.signals = DatasetInsightsSignals()
    
    @Slot()
    def run(self) -> None:
        """Run the analysis in background thread."""
        try:
            df = self.dataset_ref.dataframe.copy()
            insights = {}
            
            # 1. Class imbalance (if target column exists)
            self.signals.progress.emit("Analyzing class distribution...")
            target_col = self.dataset_ref.target_column
            if target_col and target_col in df.columns:
                class_counts = df[target_col].value_counts()
                total = len(df)
                class_imbalance = {}
                for class_name, count in class_counts.items():
                    percentage = (count / total) * 100
                    class_imbalance[str(class_name)] = {
                        "count": int(count),
                        "percentage": round(percentage, 2)
                    }
                insights["class_imbalance"] = {
                    "classes": class_imbalance,
                    "total_samples": total,
                    "num_classes": len(class_counts)
                }
            
            # 2. Missing values
            self.signals.progress.emit("Analyzing missing values...")
            missing_stats = {}
            for col in df.columns:
                missing_count = df[col].isna().sum()
                missing_pct = (missing_count / len(df)) * 100
                if missing_count > 0:
                    missing_stats[col] = {
                        "count": int(missing_count),
                        "percentage": round(missing_pct, 2)
                    }
            insights["missing_values"] = {
                "columns": missing_stats,
                "total_missing": int(df.isna().sum().sum()),
                "columns_with_missing": len(missing_stats)
            }
            
            # 3. Outlier detection (for numeric columns only)
            self.signals.progress.emit("Detecting outliers...")
            outlier_summary = {}
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            for col in numeric_cols[:20]:  # Limit to first 20 numeric columns
                try:
                    Q1 = df[col].quantile(0.25)
                    Q3 = df[col].quantile(0.75)
                    IQR = Q3 - Q1
                    lower_bound = Q1 - 1.5 * IQR
                    upper_bound = Q3 + 1.5 * IQR
                    outliers = df[(df[col] < lower_bound) | (df[col] > upper_bound)]
                    outlier_count = len(outliers)
                    if outlier_count > 0:
                        outlier_pct = (outlier_count / len(df)) * 100
                        outlier_summary[col] = {
                            "count": int(outlier_count),
                            "percentage": round(outlier_pct, 2)
                        }
                except Exception:
                    continue  # Skip columns that can't be analyzed
            
            insights["outliers"] = {
                "columns": outlier_summary,
                "columns_analyzed": len(numeric_cols[:20])
            }
            
            # 4. Feature relationships (correlations for numeric columns)
            self.signals.progress.emit("Computing feature relationships...")
            numeric_df = df.select_dtypes(include=[np.number])
            if len(numeric_df.columns) > 1:
                # Compute correlation matrix
                corr_matrix = numeric_df.corr()
                # Find strong correlations (|r| > 0.7)
                strong_correlations = []
                for i, col1 in enumerate(corr_matrix.columns):
                    for j, col2 in enumerate(corr_matrix.columns):
                        if i < j:  # Avoid duplicates
                            corr_value = corr_matrix.loc[col1, col2]
                            if abs(corr_value) > 0.7:
                                strong_correlations.append({
                                    "feature1": col1,
                                    "feature2": col2,
                                    "correlation": round(corr_value, 3)
                                })
                
                insights["feature_relationships"] = {
                    "strong_correlations": strong_correlations[:10],  # Limit to top 10
                    "numeric_features": len(numeric_df.columns),
                    "total_features": len(df.columns)
                }
            else:
                insights["feature_relationships"] = {
                    "strong_correlations": [],
                    "numeric_features": len(numeric_df.columns),
                    "total_features": len(df.columns)
                }
            
            # 5. Basic statistics
            insights["basic_stats"] = {
                "rows": len(df),
                "columns": len(df.columns),
                "numeric_columns": len(numeric_df.columns),
                "categorical_columns": len(df.select_dtypes(exclude=[np.number]).columns),
                "memory_usage_mb": round(df.memory_usage(deep=True).sum() / 1024**2, 2)
            }
            
            self.signals.finished.emit(insights)
            
        except Exception as e:
            error_msg = f"Error analyzing dataset: {str(e)}\n{traceback.format_exc()}"
            self.signals.error.emit(error_msg)

