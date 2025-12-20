from __future__ import annotations

from typing import Any, Dict, Optional

import pandas as pd

from .extractors import (
    ProfileExtractor,
    LabelQualityExtractor,
    AnomalyExtractor,
    IntegrityExtractor,
)
from .interpreter import SignalInterpreter


class AnalysisError(Exception):
    """Custom exception for analysis failures."""
    pass


class DatasetIntelligenceAnalyzer:
    """
    Production-grade Dataset Intelligence System.
    
    Multi-stage pipeline that combines specialized libraries (ydata-profiling,
    Cleanlab, PyOD, Great Expectations) with custom intelligence layer for
    interpreting signals and generating actionable recommendations.
    """
    
    def __init__(self):
        """Initialize analyzer with all extractors and interpreter."""
        try:
            self.extractors = {
                'profile': ProfileExtractor(),
                'label_quality': LabelQualityExtractor(),
                'anomaly': AnomalyExtractor(),
                'integrity': IntegrityExtractor(),
            }
            self.interpreter = SignalInterpreter()
        except ImportError as e:
            raise AnalysisError(
                f"Required library not available: {e}\n"
                "Please install all required dependencies:\n"
                "  pip install ydata-profiling>=4.0.0 cleanlab>=2.5.0 pyod>=1.1.0 great-expectations>=0.18.0"
            ) from e
    
    def analyze(self, df: pd.DataFrame, target_column: Optional[str] = None) -> Dict[str, Any]:
        """
        Main entry point - performs comprehensive dataset intelligence analysis.
        
        Args:
            df: DataFrame to analyze
            target_column: Optional target column name for supervised analysis
            
        Returns:
            Dictionary with analysis results:
            - quality_score: float (0-100)
            - issues: List[DataQualityIssue]
            - issues_by_category: Dict[str, List[DataQualityIssue]]
            - summary: str
            - signals: Dict (raw signals for debugging)
        
        Raises:
            AnalysisError: If analysis fails
        """
        if df.empty:
            return {
                "quality_score": 0.0,
                "issues": [],
                "issues_by_category": {},
                "summary": "Dataset is empty.",
                "signals": {},
            }
        
        try:
            # Stage 1: Extract signals from all extractors
            signals = self._extract_signals(df, target_column)
            
            # Stage 2: Interpret signals and generate issues
            issues = self.interpreter.interpret(signals, df, target_column)
            
            # Stage 3: Calculate quality score
            quality_score = self.interpreter.calculate_quality_score(signals, issues)
            
            # Stage 4: Categorize issues
            issues_by_category = self.interpreter._categorize_issues()
            
            # Stage 5: Generate summary
            summary = self.interpreter._generate_summary(quality_score, issues_by_category)
            
            # Stage 6: Format output
            return {
                "quality_score": round(quality_score, 1),
                "issues": issues,
                "issues_by_category": issues_by_category,
                "summary": summary,
                "signals": signals,  # Include raw signals for debugging
            }
        
        except Exception as e:
            raise AnalysisError(
                f"Analysis failed: {str(e)}\n"
                "This may indicate a problem with the dataset or analysis libraries."
            ) from e
    
    def _extract_signals(
        self,
        df: pd.DataFrame,
        target_column: Optional[str] = None
    ) -> Dict[str, Dict[str, Any]]:
        """
        Extract signals from all extractors.
        
        Args:
            df: DataFrame to analyze
            target_column: Optional target column name
            
        Returns:
            Dictionary of signals from each extractor
        """
        signals = {}
        
        # Profile extractor (always runs)
        try:
            signals['profile'] = self.extractors['profile'].extract(df)
        except Exception as e:
            raise AnalysisError(f"Profile extraction failed: {e}") from e
        
        # Label quality extractor (only when target present)
        if target_column and target_column in df.columns:
            try:
                signals['label_quality'] = self.extractors['label_quality'].extract(df, target_column)
            except Exception as e:
                raise AnalysisError(f"Label quality extraction failed: {e}") from e
        else:
            signals['label_quality'] = {}
        
        # Anomaly extractor (always runs)
        try:
            signals['anomaly'] = self.extractors['anomaly'].extract(df)
        except Exception as e:
            raise AnalysisError(f"Anomaly extraction failed: {e}") from e
        
        # Integrity extractor (always runs)
        try:
            signals['integrity'] = self.extractors['integrity'].extract(df)
        except Exception as e:
            raise AnalysisError(f"Integrity extraction failed: {e}") from e
        
        return signals
