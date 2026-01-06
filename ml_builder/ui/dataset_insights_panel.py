"""Expandable insights panel for dataset nodes."""

from __future__ import annotations

from typing import Any, Dict, Optional

from PySide6.QtCore import Qt, QPropertyAnimation, QEasingCurve, QRect, QSize, Signal
from PySide6.QtGui import QColor, QPainter, QPen, QBrush, QLinearGradient
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QFrame, QScrollArea
)

from .dataset_insights_worker import DatasetInsightsWorker, DatasetInsightsSignals
from ..core.dataset_manager import DatasetRef


class LoadingIndicator(QWidget):
    """Small loading indicator with shimmer effect."""
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedHeight(4)
        self._progress = 0.0
        self._animation_timer = None
        
        # Start animation
        from PySide6.QtCore import QTimer
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._update_animation)
        self._timer.start(30)  # ~30ms for smooth animation
    
    def _update_animation(self):
        """Update animation progress."""
        self._progress = (self._progress + 0.02) % 1.0
        self.update()
    
    def paintEvent(self, event):
        """Draw the loading indicator with shimmer."""
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        
        w = self.width()
        h = self.height()
        
        # Background (subtle dark)
        bg_color = QColor("#1a1a1a")
        painter.fillRect(0, 0, w, h, bg_color)
        
        # Shimmer effect (blue gradient moving)
        shimmer_width = w * 0.4
        shimmer_start = (self._progress * (w + shimmer_width)) - shimmer_width
        
        gradient = QLinearGradient(shimmer_start, 0, shimmer_start + shimmer_width, 0)
        gradient.setColorAt(0, QColor("#1a1a1a"))
        gradient.setColorAt(0.5, QColor("#4a6fa5"))
        gradient.setColorAt(1, QColor("#1a1a1a"))
        
        painter.fillRect(0, 0, w, h, gradient)


class InsightsSection(QFrame):
    """A section within the insights panel."""
    
    def __init__(self, title: str, parent=None):
        super().__init__(parent)
        self.setFrameShape(QFrame.NoFrame)
        self.setStyleSheet("""
            QFrame {
                background: transparent;
            }
        """)
        
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        
        # Title
        title_label = QLabel(title)
        title_label.setStyleSheet("""
            QLabel {
                color: #4a6fa5;
                font-size: 10px;
                font-weight: 600;
                background: transparent;
            }
        """)
        layout.addWidget(title_label)
        
        # Content container
        self.content_widget = QWidget()
        self.content_widget.setStyleSheet("""
            QWidget {
                background: transparent;
            }
        """)
        content_layout = QVBoxLayout(self.content_widget)
        content_layout.setContentsMargins(8, 0, 0, 0)
        content_layout.setSpacing(2)
        layout.addWidget(self.content_widget)
    
    def add_item(self, label: str, value: str):
        """Add an insight item."""
        item_widget = QWidget()
        item_layout = QHBoxLayout(item_widget)
        item_layout.setContentsMargins(0, 0, 0, 0)
        item_layout.setSpacing(8)
        
        label_widget = QLabel(label)
        label_widget.setStyleSheet("""
            QLabel {
                color: #a0a0a0;
                font-size: 9px;
                background: transparent;
            }
        """)
        item_layout.addWidget(label_widget)
        
        item_layout.addStretch()
        
        value_widget = QLabel(value)
        value_widget.setStyleSheet("""
            QLabel {
                color: #e0e0e0;
                font-size: 9px;
                font-weight: 500;
                background: transparent;
            }
        """)
        item_layout.addWidget(value_widget)
        
        self.content_widget.layout().addWidget(item_widget)


class DatasetInsightsPanel(QWidget):
    """Expandable insights panel for dataset nodes."""
    
    # Signal emitted when panel expands/collapses
    expanded_changed = Signal(bool)  # Emits True when expanded, False when collapsed
    
    # Panel dimensions
    COLLAPSED_HEIGHT = 32
    EXPANDED_HEIGHT = 280
    PANEL_WIDTH = 280  # Default, will be set to match node width
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self._is_expanded = False
        self._insights: Optional[Dict[str, Any]] = None
        self._is_loading = False
        
        self.setFixedWidth(self.PANEL_WIDTH)
        self.setFixedHeight(self.COLLAPSED_HEIGHT)
        
        # Main layout
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        
        # Header (always visible)
        self.header = QWidget()
        self.header.setFixedHeight(self.COLLAPSED_HEIGHT)
        self.header.setStyleSheet("""
            QWidget {
                background-color: #252525;
                border-top: 1px solid #3e3e42;
            }
        """)
        header_layout = QHBoxLayout(self.header)
        header_layout.setContentsMargins(12, 0, 12, 0)
        header_layout.setSpacing(8)
        
        # Title
        self.title_label = QLabel("Insights")
        self.title_label.setStyleSheet("""
            QLabel {
                color: #e0e0e0;
                font-size: 11px;
                font-weight: 600;
                background: transparent;
            }
        """)
        header_layout.addWidget(self.title_label)
        
        header_layout.addStretch()
        
        # Expand/collapse button (arrow icon)
        self.expand_button = QLabel("▼")
        self.expand_button.setStyleSheet("""
            QLabel {
                color: #a0a0a0;
                font-size: 10px;
                background: transparent;
            }
        """)
        self.expand_button.setCursor(Qt.PointingHandCursor)
        header_layout.addWidget(self.expand_button)
        
        layout.addWidget(self.header)
        
        # Content area (scrollable)
        self.content_area = QScrollArea()
        self.content_area.setWidgetResizable(True)
        self.content_area.setFrameShape(QFrame.NoFrame)
        self.content_area.setStyleSheet("""
            QScrollArea {
                background-color: #1e1e1e;
                border: none;
            }
            QScrollBar:vertical {
                background: #1e1e1e;
                width: 8px;
                border: none;
            }
            QScrollBar::handle:vertical {
                background: #3e3e42;
                border-radius: 4px;
                min-height: 20px;
            }
            QScrollBar::handle:vertical:hover {
                background: #4a4a4a;
            }
        """)
        self.content_area.hide()  # Hidden when collapsed
        
        # Content widget
        self.content_widget = QWidget()
        content_layout = QVBoxLayout(self.content_widget)
        content_layout.setContentsMargins(12, 8, 12, 12)
        content_layout.setSpacing(8)
        self.content_area.setWidget(self.content_widget)
        
        layout.addWidget(self.content_area)
        
        # Loading indicator
        self.loading_indicator = LoadingIndicator()
        self.loading_indicator.hide()
        layout.addWidget(self.loading_indicator)
        
        # Make header clickable
        self.header.mousePressEvent = self._on_header_clicked
    
    def _on_header_clicked(self, event):
        """Handle header click to toggle expand/collapse."""
        if event.button() == Qt.LeftButton:
            self.toggle_expanded()
    
    def toggle_expanded(self):
        """Toggle expanded/collapsed state."""
        self._is_expanded = not self._is_expanded
        self._update_expanded_state()
    
    def set_expanded(self, expanded: bool):
        """Set expanded state."""
        if self._is_expanded != expanded:
            self._is_expanded = expanded
            self._update_expanded_state()
    
    def _update_expanded_state(self):
        """Update UI based on expanded state."""
        if self._is_expanded:
            self.setFixedHeight(self.EXPANDED_HEIGHT)
            self.content_area.show()
            self.expand_button.setText("▲")
        else:
            self.setFixedHeight(self.COLLAPSED_HEIGHT)
            self.content_area.hide()
            self.expand_button.setText("▼")
        
        # Emit signal for parent node to update bounding rect
        self.expanded_changed.emit(self._is_expanded)
        
        # Notify parent of size change
        if self.parent():
            self.parent().update()
    
    def start_loading(self):
        """Show loading state."""
        self._is_loading = True
        self.loading_indicator.show()
        self.title_label.setText("Analyzing...")
        self._clear_content()
    
    def stop_loading(self):
        """Hide loading state."""
        self._is_loading = False
        self.loading_indicator.hide()
        self.title_label.setText("Insights")
    
    def _clear_content(self):
        """Clear all content sections."""
        layout = self.content_widget.layout()
        while layout.count():
            child = layout.takeAt(0)
            if child.widget():
                child.widget().deleteLater()
    
    def display_insights(self, insights: Dict[str, Any]):
        """Display computed insights."""
        self._insights = insights
        self._clear_content()
        
        layout = self.content_widget.layout()
        
        # Basic stats
        if "basic_stats" in insights:
            stats = insights["basic_stats"]
            section = InsightsSection("Dataset Info")
            section.add_item("Rows", f"{stats['rows']:,}")
            section.add_item("Columns", str(stats['columns']))
            section.add_item("Numeric", str(stats['numeric_columns']))
            section.add_item("Categorical", str(stats['categorical_columns']))
            section.add_item("Memory", f"{stats['memory_usage_mb']} MB")
            layout.addWidget(section)
        
        # Class imbalance
        if "class_imbalance" in insights:
            imb = insights["class_imbalance"]
            section = InsightsSection("Class Distribution")
            for class_name, data in list(imb["classes"].items())[:5]:  # Top 5 classes
                section.add_item(class_name, f"{data['percentage']:.1f}% ({data['count']:,})")
            if len(imb["classes"]) > 5:
                section.add_item("...", f"{len(imb['classes']) - 5} more classes")
            layout.addWidget(section)
        
        # Missing values
        if "missing_values" in insights:
            missing = insights["missing_values"]
            if missing["columns_with_missing"] > 0:
                section = InsightsSection("Missing Values")
                section.add_item("Total Missing", f"{missing['total_missing']:,}")
                section.add_item("Columns Affected", str(missing["columns_with_missing"]))
                # Show top 5 columns with most missing values
                sorted_cols = sorted(
                    missing["columns"].items(),
                    key=lambda x: x[1]["count"],
                    reverse=True
                )[:5]
                for col_name, data in sorted_cols:
                    section.add_item(col_name, f"{data['percentage']:.1f}% ({data['count']:,})")
                layout.addWidget(section)
        
        # Outliers
        if "outliers" in insights:
            outliers = insights["outliers"]
            if outliers["columns"]:
                section = InsightsSection("Outliers (IQR Method)")
                section.add_item("Columns Analyzed", str(outliers["columns_analyzed"]))
                # Show top 5 columns with most outliers
                sorted_cols = sorted(
                    outliers["columns"].items(),
                    key=lambda x: x[1]["count"],
                    reverse=True
                )[:5]
                for col_name, data in sorted_cols:
                    section.add_item(col_name, f"{data['percentage']:.1f}% ({data['count']:,})")
                layout.addWidget(section)
        
        # Feature relationships
        if "feature_relationships" in insights:
            rel = insights["feature_relationships"]
            if rel["strong_correlations"]:
                section = InsightsSection("Strong Correlations")
                for corr in rel["strong_correlations"][:5]:  # Top 5
                    section.add_item(
                        f"{corr['feature1']} ↔ {corr['feature2']}",
                        f"{corr['correlation']:.2f}"
                    )
                layout.addWidget(section)
        
        layout.addStretch()
    
    def start_analysis(self, dataset_ref: DatasetRef, thread_pool):
        """Start background analysis."""
        self.start_loading()
        
        worker = DatasetInsightsWorker(dataset_ref)
        worker.signals.finished.connect(self._on_analysis_finished)
        worker.signals.error.connect(self._on_analysis_error)
        worker.signals.progress.connect(self._on_analysis_progress)
        
        thread_pool.start(worker)
    
    def _on_analysis_finished(self, insights: Dict[str, Any]):
        """Handle analysis completion."""
        self.stop_loading()
        self.display_insights(insights)
    
    def _on_analysis_error(self, error_msg: str):
        """Handle analysis error."""
        self.stop_loading()
        self._clear_content()
        error_label = QLabel(f"Analysis failed:\n{error_msg[:100]}...")
        error_label.setStyleSheet("""
            QLabel {
                color: #ff6b6b;
                font-size: 9px;
                background: transparent;
            }
        """)
        error_label.setWordWrap(True)
        self.content_widget.layout().addWidget(error_label)
    
    def _on_analysis_progress(self, message: str):
        """Handle analysis progress update."""
        # Could update title with progress message if needed
        pass

