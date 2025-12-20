from __future__ import annotations

from typing import Any, Dict, Optional

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QLabel,
    QScrollArea,
    QVBoxLayout,
    QWidget,
    QHBoxLayout,
    QFrame,
)

from ..core.dataset_intelligence import DataQualityIssue


class DatasetAnalysisWindow(QWidget):
    """Window displaying comprehensive dataset quality analysis results."""
    
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._analysis_results: Optional[Dict[str, Any]] = None
        
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(20, 20, 20, 20)
        main_layout.setSpacing(20)
        
        # Quality Score Header - simple, no borders
        score_layout = QHBoxLayout()
        score_layout.setContentsMargins(0, 0, 0, 0)
        
        score_label = QLabel("Dataset Quality Score:")
        score_label.setStyleSheet("font-size: 14px; font-weight: bold; color: #cccccc; background: transparent; border: none; padding: 0;")
        score_layout.addWidget(score_label)
        
        self.score_value_label = QLabel("—")
        self.score_value_label.setStyleSheet("font-size: 24px; font-weight: bold; color: #4a9eff; background: transparent; border: none; padding: 0;")
        score_layout.addWidget(self.score_value_label)
        
        score_layout.addStretch()
        main_layout.addLayout(score_layout)
        
        # Scrollable content area
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        
        content_widget = QWidget()
        content_widget.setStyleSheet("background: transparent; border: none;")
        self.content_layout = QVBoxLayout(content_widget)
        self.content_layout.setContentsMargins(0, 0, 0, 0)
        self.content_layout.setSpacing(15)
        
        scroll.setWidget(content_widget)
        main_layout.addWidget(scroll, 1)
        
        # Initial empty state
        self._show_empty_state()
    
    def _show_empty_state(self) -> None:
        """Show empty state message."""
        self._clear_content()
        empty_label = QLabel("No analysis results available.\nRun analysis from the Data Inspector.")
        empty_label.setAlignment(Qt.AlignCenter)
        empty_label.setStyleSheet("color: #888; font-size: 14px; padding: 40px; background: transparent; border: none;")
        self.content_layout.addWidget(empty_label)
        self.content_layout.addStretch()
    
    def _clear_content(self) -> None:
        """Clear all content widgets."""
        while self.content_layout.count():
            child = self.content_layout.takeAt(0)
            if child.widget():
                child.widget().deleteLater()
    
    def display_analysis(self, results: Dict[str, Any]) -> None:
        """Display analysis results."""
        self._analysis_results = results
        self._clear_content()
        
        # Update quality score
        quality_score = results.get("quality_score", 0.0)
        self.score_value_label.setText(f"{quality_score:.1f}/100")
        
        # Color code the score
        if quality_score < 60:
            color = "#dc3545"  # Red
        elif quality_score < 80:
            color = "#ffc107"  # Yellow
        else:
            color = "#28a745"  # Green
        self.score_value_label.setStyleSheet(f"font-size: 24px; font-weight: bold; color: {color};")
        
        # Get issues by category
        issues_by_category = results.get("issues_by_category", {})
        
        if not issues_by_category:
            # No issues found
            no_issues_label = QLabel("No data quality issues detected. Dataset appears clean.")
            no_issues_label.setStyleSheet("color: #4a9eff; font-size: 14px; padding: 20px; background: transparent; border: none;")
            self.content_layout.addWidget(no_issues_label)
            self.content_layout.addStretch()
            return
        
        # Display issues by category
        category_order = [
            "Data Quality & Integrity",
            "Noise & Signal Quality",
            "Outliers & Anomalies",
            "Distribution & Statistical Properties",
            "Feature Relationships & Redundancy",
            "Target Variable Health",
            "Overfitting / Underfitting Risk Indicators",
            "Data Leakage & Temporal Issues",
            "Dataset Bias & Representativeness"
        ]
        
        for category in category_order:
            issues = issues_by_category.get(category, [])
            if issues:
                category_widget = self._create_category_section(category, issues)
                self.content_layout.addWidget(category_widget)
        
        self.content_layout.addStretch()
    
    def _create_category_section(self, category: str, issues: list[DataQualityIssue]) -> QWidget:
        """Create a section widget for a category of issues."""
        container = QWidget()
        container.setStyleSheet("background: transparent; border: none;")
        
        layout = QVBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)
        
        # Category header
        category_label = QLabel(category)
        category_label.setStyleSheet("font-size: 16px; font-weight: bold; color: #ffffff; margin-top: 15px; margin-bottom: 8px; background: transparent; border: none; padding: 0;")
        layout.addWidget(category_label)
        
        # Issue count
        critical = sum(1 for i in issues if i.severity == "critical")
        moderate = sum(1 for i in issues if i.severity == "moderate")
        minor = sum(1 for i in issues if i.severity == "minor")
        
        count_text = f"{len(issues)} issue(s)"
        if critical > 0:
            count_text += f" — {critical} critical"
        if moderate > 0:
            count_text += f", {moderate} moderate"
        if minor > 0:
            count_text += f", {minor} minor"
        
        count_label = QLabel(count_text)
        count_label.setStyleSheet("color: #888; font-size: 12px; margin-bottom: 15px; background: transparent; border: none; padding: 0;")
        layout.addWidget(count_label)
        
        # Sort issues by severity (critical first)
        severity_order = {"critical": 0, "moderate": 1, "minor": 2}
        sorted_issues = sorted(issues, key=lambda x: severity_order.get(x.severity, 3))
        
        # Add each issue
        for issue in sorted_issues:
            issue_widget = self._create_issue_widget(issue)
            layout.addWidget(issue_widget)
        
        return container
    
    def _create_issue_widget(self, issue: DataQualityIssue) -> QWidget:
        """Create a widget for displaying a single issue."""
        container = QWidget()
        container.setStyleSheet("background: transparent; border: none;")
        
        layout = QVBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        
        # Title with severity indicator
        title_layout = QHBoxLayout()
        
        severity_text = {
            "critical": "Critical",
            "moderate": "Moderate",
            "minor": "Minor"
        }
        severity_label = QLabel(f"[{severity_text.get(issue.severity, 'Unknown')}]")
        severity_label.setStyleSheet("font-weight: bold; font-size: 11px; color: #888; background: transparent; border: none; padding: 0;")
        title_layout.addWidget(severity_label)
        
        title_label = QLabel(issue.title)
        title_label.setStyleSheet("font-weight: bold; font-size: 13px; color: #ffffff; background: transparent; border: none; padding: 0;")
        title_label.setWordWrap(True)
        title_layout.addWidget(title_label, 1)
        
        layout.addLayout(title_layout)
        
        # Description
        desc_label = QLabel(issue.description)
        desc_label.setStyleSheet("color: #cccccc; font-size: 12px; line-height: 1.4; background: transparent; border: none; padding: 0;")
        desc_label.setWordWrap(True)
        layout.addWidget(desc_label)
        
        # Impact
        impact_label = QLabel(f"Impact: {issue.impact}")
        impact_label.setStyleSheet("color: #aaaaaa; font-size: 11px; font-style: italic; line-height: 1.4; background: transparent; border: none; padding: 0;")
        impact_label.setWordWrap(True)
        layout.addWidget(impact_label)
        
        # Recommendations
        if issue.recommendations:
            rec_label = QLabel("Recommended Actions:")
            rec_label.setStyleSheet("color: #4a9eff; font-size: 11px; font-weight: bold; margin-top: 5px; background: transparent; border: none; padding: 0;")
            layout.addWidget(rec_label)
            
            for rec in issue.recommendations:
                rec_item = QLabel(f"• {rec}")
                rec_item.setStyleSheet("color: #bbbbbb; font-size: 11px; margin-left: 15px; line-height: 1.4; background: transparent; border: none; padding: 0;")
                rec_item.setWordWrap(True)
                layout.addWidget(rec_item)
        
        # Affected features (if any)
        if issue.affected_features and len(issue.affected_features) > 0:
            features_text = ", ".join(issue.affected_features[:5])
            if len(issue.affected_features) > 5:
                features_text += f" (+{len(issue.affected_features) - 5} more)"
            features_label = QLabel(f"Affected features: {features_text}")
            features_label.setStyleSheet("color: #888; font-size: 10px; margin-top: 5px; font-style: italic; background: transparent; border: none; padding: 0;")
            features_label.setWordWrap(True)
            layout.addWidget(features_label)
        
        # Add spacing between issues (no separator line)
        layout.addSpacing(15)
        
        return container
