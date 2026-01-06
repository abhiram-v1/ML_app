"""
Enhanced Console - Structured UI console for pipeline output with color coding.

Displays structured output from Console, Log, Inspect, Statistics, and Profiler nodes
with proper UI components, color coding, and collapsible sections.
"""

from __future__ import annotations

from typing import Optional, Dict
import datetime

from PySide6.QtCore import Qt, Signal, QSize
from PySide6.QtGui import QColor, QFont, QBrush
from PySide6.QtWidgets import (
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QTreeWidget,
    QTreeWidgetItem,
    QLabel,
    QPushButton,
    QTextEdit,
    QFrame,
)

# Color themes for different node types
NODE_COLORS = {
    "console": {"bg": "#1e3a5f", "border": "#007acc", "text": "#d4d4d4"},  # Blue theme
    "log": {"bg": "#3d2e1f", "border": "#d19a66", "text": "#d4d4d4"},  # Orange/Yellow theme
    "inspect": {"bg": "#1e3d2e", "border": "#4ec9b0", "text": "#d4d4d4"},  # Green theme
    "statistics": {"bg": "#3d1e3d", "border": "#c586c0", "text": "#d4d4d4"},  # Purple theme
    "data_profiler": {"bg": "#3d1e1e", "border": "#ce9178", "text": "#d4d4d4"},  # Red/Orange theme
    "default": {"bg": "#2d2d30", "border": "#3e3e42", "text": "#d4d4d4"},  # Default gray
}

# Log level colors
LOG_LEVEL_COLORS = {
    "DEBUG": {"bg": "#2d2d30", "border": "#6e6e6e", "text": "#888888"},
    "INFO": {"bg": "#1e3a5f", "border": "#007acc", "text": "#d4d4d4"},
    "WARNING": {"bg": "#3d2e1f", "border": "#d19a66", "text": "#d4d4d4"},
    "ERROR": {"bg": "#3d1e1e", "border": "#f48771", "text": "#ffffff"},
}


class ProfilerConsole(QWidget):
    """Enhanced console with structured UI, color coding, and collapsible sections."""
    
    # Signals (kept for backwards compatibility)
    column_selected = Signal(str)  # Emits column name (not used anymore)
    finding_addressed = Signal(str)  # Not used anymore
    
    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._entry_count = 0
        self._setup_ui()
    
    def _setup_ui(self) -> None:
        """Set up the enhanced UI layout."""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        
        # Tree widget for structured display
        self.tree_widget = QTreeWidget()
        self.tree_widget.setHeaderHidden(True)
        self.tree_widget.setRootIsDecorated(True)
        self.tree_widget.setAlternatingRowColors(False)
        self.tree_widget.setIndentation(10)
        self.tree_widget.setStyleSheet("""
            QTreeWidget {
                background-color: #1e1e1e;
                border: none;
                outline: none;
            }
            QTreeWidget::item {
                border: none;
                padding: 4px;
            }
            QTreeWidget::item:selected {
                background-color: #094771;
            }
            QTreeWidget::item:hover {
                background-color: #2a2d2e;
            }
        """)
        layout.addWidget(self.tree_widget)
    
    def _detect_node_type(self, text: str) -> str:
        """Detect node type from console output text."""
        text_lower = text.lower()
        if "[statistics]" in text_lower or "statistics" in text_lower:
            return "statistics"
        elif "[log]" in text_lower or any(level in text for level in ["DEBUG", "INFO", "WARNING", "ERROR"]):
            return "log"
        elif "inspect" in text_lower:
            return "inspect"
        elif "profiler" in text_lower or "findings" in text_lower:
            return "data_profiler"
        elif "[console]" in text_lower or ">>>" in text:
            return "console"
        return "default"
    
    def _detect_log_level(self, text: str) -> Optional[str]:
        """Detect log level from text."""
        for level in ["DEBUG", "INFO", "WARNING", "ERROR"]:
            if f"[{level}]" in text:
                return level
        return None
    
    def _get_node_colors(self, node_type: str, log_level: Optional[str] = None) -> Dict[str, str]:
        """Get color scheme for node type."""
        if node_type == "log" and log_level:
            return LOG_LEVEL_COLORS.get(log_level, NODE_COLORS["log"])
        return NODE_COLORS.get(node_type, NODE_COLORS["default"])
    
    def append_text(self, text: str, node_type: Optional[str] = None) -> None:
        """Append text to the console with structured UI."""
        if not text:
            return
        
        # Detect node type if not provided
        if node_type is None:
            node_type = self._detect_node_type(text)
        
        # Detect log level for log nodes
        log_level = None
        if node_type == "log":
            log_level = self._detect_log_level(text)
        
        # Get colors for this node type
        colors = self._get_node_colors(node_type, log_level)
        
        # Create main entry item
        self._entry_count += 1
        timestamp = datetime.datetime.now().strftime("%H:%M:%S")
        
        # Create header item
        header_item = QTreeWidgetItem(self.tree_widget)
        header_item.setText(0, f"[{timestamp}] {node_type.upper()}")
        header_item.setExpanded(True)
        
        # Style the header
        header_item.setBackground(0, QBrush(QColor(colors["bg"])))
        header_item.setForeground(0, QBrush(QColor(colors["text"])))
        
        # Create font for header
        header_font = QFont("Consolas", 11, QFont.Bold)
        header_item.setFont(0, header_font)
        
        # Parse text into lines and create child items
        lines = text.split("\n")
        for line in lines:
            if line.strip():  # Skip empty lines
                child_item = QTreeWidgetItem(header_item)
                child_item.setText(0, line)
                child_item.setForeground(0, QBrush(QColor(colors["text"])))
                
                # Use monospace font for content
                content_font = QFont("Consolas", 10)
                child_item.setFont(0, content_font)
        
        # Expand the header to show content
        header_item.setExpanded(True)
        
        # Auto-scroll to bottom
        self.tree_widget.scrollToItem(header_item)
    
    def display_findings(self, findings) -> None:
        """Display profiler findings with structured UI."""
        # Import here to avoid circular imports
        from ..core.data_profiler import ProfilerFindings
        
        if not findings or not hasattr(findings, 'findings') or not findings.findings:
            return
        
        colors = NODE_COLORS["data_profiler"]
        timestamp = datetime.datetime.now().strftime("%H:%M:%S")
        
        # Create header item
        header_item = QTreeWidgetItem(self.tree_widget)
        header_item.setText(0, f"[{timestamp}] DATA PROFILER")
        header_item.setExpanded(True)
        
        # Style the header
        header_item.setBackground(0, QBrush(QColor(colors["bg"])))
        header_item.setForeground(0, QBrush(QColor(colors["text"])))
        
        header_font = QFont("Consolas", 11, QFont.Bold)
        header_item.setFont(0, header_font)
        
        # Add findings count
        count_item = QTreeWidgetItem(header_item)
        count_item.setText(0, f">>> Total Findings: {len(findings.findings)}")
        count_item.setForeground(0, QBrush(QColor(colors["text"])))
        
        # Group findings by severity
        critical_findings = [f for f in findings.findings if f.severity == "critical"]
        warning_findings = [f for f in findings.findings if f.severity == "warning"]
        info_findings = [f for f in findings.findings if f.severity == "info"]
        
        # Add findings by severity
        if critical_findings:
            critical_group = QTreeWidgetItem(header_item)
            critical_group.setText(0, f">>> Critical ({len(critical_findings)})")
            critical_group.setForeground(0, QBrush(QColor("#f48771")))
            critical_group.setExpanded(True)
            
            for finding in critical_findings:
                finding_item = QTreeWidgetItem(critical_group)
                column_part = f" [{finding.column}]" if finding.column else ""
                finding_item.setText(0, f"  • {finding.issue_type}{column_part}: {finding.summary}")
                finding_item.setForeground(0, QBrush(QColor(colors["text"])))
        
        if warning_findings:
            warning_group = QTreeWidgetItem(header_item)
            warning_group.setText(0, f">>> Warnings ({len(warning_findings)})")
            warning_group.setForeground(0, QBrush(QColor("#d19a66")))
            warning_group.setExpanded(True)
            
            for finding in warning_findings:
                finding_item = QTreeWidgetItem(warning_group)
                column_part = f" [{finding.column}]" if finding.column else ""
                finding_item.setText(0, f"  • {finding.issue_type}{column_part}: {finding.summary}")
                finding_item.setForeground(0, QBrush(QColor(colors["text"])))
        
        if info_findings:
            info_group = QTreeWidgetItem(header_item)
            info_group.setText(0, f">>> Info ({len(info_findings)})")
            info_group.setForeground(0, QBrush(QColor("#888888")))
            info_group.setExpanded(False)  # Collapsed by default
            
            for finding in info_findings[:10]:  # Limit to first 10
                finding_item = QTreeWidgetItem(info_group)
                column_part = f" [{finding.column}]" if finding.column else ""
                finding_item.setText(0, f"  • {finding.issue_type}{column_part}: {finding.summary}")
                finding_item.setForeground(0, QBrush(QColor(colors["text"])))
            
            if len(info_findings) > 10:
                more_item = QTreeWidgetItem(info_group)
                more_item.setText(0, f"  ... and {len(info_findings) - 10} more")
                more_item.setForeground(0, QBrush(QColor("#666666")))
        
        # Auto-scroll to bottom
        self.tree_widget.scrollToItem(header_item)
    
    def clear(self) -> None:
        """Clear console content."""
        self.tree_widget.clear()
        self._entry_count = 0
    
    def mark_addressed(self, finding_id: str) -> None:
        """Mark a finding as addressed (no-op in enhanced mode)."""
        pass
