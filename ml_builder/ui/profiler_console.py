"""
Profiler Console - UI widget for displaying data profiler findings.

This widget displays findings from the Data Profiler node in an interactive
console format, allowing users to filter, inspect, and act on issues.
"""

from __future__ import annotations

from typing import Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QComboBox,
    QLineEdit,
    QPushButton,
    QTextEdit,
    QSplitter,
    QFrame,
    QSizePolicy,
)

from ..core.data_profiler import ProfilerFindings, ProfilerFinding


class ProfilerConsole(QWidget):
    """Console widget for displaying text output and profiler findings."""
    
    # Signals
    column_selected = Signal(str)  # Emits column name when finding is clicked
    finding_addressed = Signal(str)  # Emits finding ID when marked as addressed
    
    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._findings: ProfilerFindings = ProfilerFindings()
        self._addressed_findings: set[str] = set()
        self._mode: str = "blank"  # "blank", "text", or "findings"
        self._setup_ui()
    
    def _setup_ui(self) -> None:
        """Set up the UI layout."""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        
        # Simple text console (like code editor console) - starts blank
        self.text_console = QTextEdit()
        self.text_console.setReadOnly(True)
        self.text_console.setStyleSheet("""
            QTextEdit {
                background-color: #1e1e1e;
                color: #d4d4d4;
                border: none;
                font-family: 'Consolas', 'Monaco', 'Courier New', monospace;
                font-size: 12px;
            }
        """)
        # Keep console blank initially - only show content when console node runs
        self.text_console.setVisible(False)  # Hidden until content is added
        layout.addWidget(self.text_console)
        
        # Findings UI (hidden by default, shown when findings are displayed)
        self.findings_widget = QWidget()
        findings_layout = QVBoxLayout(self.findings_widget)
        findings_layout.setContentsMargins(8, 8, 8, 8)
        findings_layout.setSpacing(8)
        
        # Filter controls
        filter_layout = QHBoxLayout()
        
        severity_filter = QComboBox()
        severity_filter.addItems(["All", "Critical", "Warning", "Info"])
        severity_filter.setCurrentText("All")
        severity_filter.currentTextChanged.connect(self._filter_findings)
        self.severity_filter = severity_filter
        filter_layout.addWidget(QLabel("Severity:"))
        filter_layout.addWidget(severity_filter)
        
        type_filter = QComboBox()
        type_filter.addItems(["All", "Column", "Dataset"])
        type_filter.setCurrentText("All")
        type_filter.currentTextChanged.connect(self._filter_findings)
        self.type_filter = type_filter
        filter_layout.addWidget(QLabel("Level:"))
        filter_layout.addWidget(type_filter)
        
        search_box = QLineEdit()
        search_box.setPlaceholderText("Search findings...")
        search_box.textChanged.connect(self._filter_findings)
        self.search_box = search_box
        filter_layout.addWidget(search_box)
        
        clear_btn = QPushButton("Clear")
        clear_btn.clicked.connect(self.clear)
        filter_layout.addWidget(clear_btn)
        
        findings_layout.addLayout(filter_layout)
        
        # Splitter for findings list and details
        splitter = QSplitter(Qt.Orientation.Horizontal)
        
        # Findings list
        self.findings_list = QListWidget()
        self.findings_list.itemClicked.connect(self._on_finding_selected)
        self.findings_list.itemDoubleClicked.connect(self._on_finding_double_clicked)
        splitter.addWidget(self.findings_list)
        
        # Details panel
        details_panel = QWidget()
        details_layout = QVBoxLayout(details_panel)
        details_layout.setContentsMargins(8, 8, 8, 8)
        
        details_label = QLabel("Details")
        details_label.setStyleSheet("font-weight: bold;")
        details_layout.addWidget(details_label)
        
        self.details_text = QTextEdit()
        self.details_text.setReadOnly(True)
        self.details_text.setMaximumHeight(300)
        details_layout.addWidget(self.details_text)
        
        # Recommended actions
        actions_label = QLabel("Recommended Actions")
        actions_label.setStyleSheet("font-weight: bold; margin-top: 8px;")
        details_layout.addWidget(actions_label)
        
        self.actions_text = QTextEdit()
        self.actions_text.setReadOnly(True)
        self.actions_text.setMaximumHeight(150)
        details_layout.addWidget(self.actions_text)
        
        # Suggested nodes
        nodes_label = QLabel("Suggested Nodes")
        nodes_label.setStyleSheet("font-weight: bold; margin-top: 8px;")
        details_layout.addWidget(nodes_label)
        
        self.nodes_text = QTextEdit()
        self.nodes_text.setReadOnly(True)
        self.nodes_text.setMaximumHeight(100)
        details_layout.addWidget(self.nodes_text)
        
        details_layout.addStretch()
        splitter.addWidget(details_panel)
        
        splitter.setStretchFactor(0, 2)
        splitter.setStretchFactor(1, 1)
        
        findings_layout.addWidget(splitter)
        
        # Status bar
        self.status_label = QLabel("No findings")
        self.status_label.setStyleSheet("color: #888888; font-size: 11px;")
        findings_layout.addWidget(self.status_label)
        
        self.findings_widget.setVisible(False)
        layout.addWidget(self.findings_widget)
    
    def append_text(self, text: str) -> None:
        """Append text to the console (like a code editor console)."""
        self._mode = "text"
        # Show text console and hide findings widget
        self.text_console.setVisible(True)
        self.findings_widget.setVisible(False)
        # Only append if text is provided
        if text and text.strip():
            self.text_console.append(text)
            # Auto-scroll to bottom
            cursor = self.text_console.textCursor()
            cursor.movePosition(cursor.MoveOperation.End)
            self.text_console.setTextCursor(cursor)
    
    def display_findings(self, findings: ProfilerFindings) -> None:
        """Display profiler findings."""
        self._mode = "findings"
        self._findings = findings
        self.text_console.setVisible(False)
        self.findings_widget.setVisible(True)
        self._refresh_findings_list()
    
    def _refresh_findings_list(self) -> None:
        """Refresh the findings list based on current filters."""
        self.findings_list.clear()
        
        severity_filter = self.severity_filter.currentText().lower()
        level_filter = self.type_filter.currentText().lower()
        search_text = self.search_box.text().lower()
        
        for finding in self._findings.findings:
            # Filter by severity
            if severity_filter != "all" and finding.severity != severity_filter:
                continue
            
            # Filter by level
            if level_filter != "all":
                if level_filter == "column" and finding.level != "column":
                    continue
                if level_filter == "dataset" and finding.level != "dataset":
                    continue
            
            # Filter by search text
            if search_text:
                searchable_text = (
                    finding.summary + " " +
                    (finding.column or "") + " " +
                    finding.issue_type
                ).lower()
                if search_text not in searchable_text:
                    continue
            
            # Create list item
            item = QListWidgetItem(self._format_finding_item(finding))
            item.setData(Qt.UserRole, finding)
            
            # Color code by severity
            if finding.severity == "critical":
                item.setForeground(Qt.GlobalColor.red)
            elif finding.severity == "warning":
                item.setForeground(Qt.GlobalColor.yellow)
            else:
                item.setForeground(Qt.GlobalColor.cyan)
            
            # Strike through if addressed
            finding_id = self._get_finding_id(finding)
            if finding_id in self._addressed_findings:
                font = item.font()
                font.setStrikeOut(True)
                item.setFont(font)
            
            self.findings_list.addItem(item)
        
        # Update status
        total = len(self._findings.findings)
        displayed = self.findings_list.count()
        self.status_label.setText(f"Showing {displayed} of {total} findings")
    
    def _format_finding_item(self, finding: ProfilerFinding) -> str:
        """Format a finding for display in the list."""
        severity_icon = {
            "critical": "🔴",
            "warning": "⚠️",
            "info": "ℹ️"
        }.get(finding.severity, "•")
        
        column_part = f" [{finding.column}]" if finding.column else ""
        return f"{severity_icon} {finding.issue_type}{column_part}: {finding.summary}"
    
    def _get_finding_id(self, finding: ProfilerFinding) -> str:
        """Generate a unique ID for a finding."""
        return f"{finding.level}:{finding.column or 'dataset'}:{finding.issue_type}"
    
    def _filter_findings(self) -> None:
        """Apply filters to findings list."""
        self._refresh_findings_list()
    
    def _on_finding_selected(self, item: QListWidgetItem) -> None:
        """Handle finding selection."""
        finding: ProfilerFinding = item.data(Qt.UserRole)
        if not finding:
            return
        
        # Show details
        details_html = f"""
        <h3>{finding.summary}</h3>
        <p><b>Issue Type:</b> {finding.issue_type}</p>
        <p><b>Severity:</b> {finding.severity.title()}</p>
        <p><b>Level:</b> {finding.level.title()}</p>
        """
        
        if finding.column:
            details_html += f"<p><b>Column:</b> {finding.column}</p>"
        
        if finding.details:
            details_html += "<p><b>Details:</b></p><ul>"
            for key, value in finding.details.items():
                details_html += f"<li><b>{key}:</b> {value}</li>"
            details_html += "</ul>"
        
        self.details_text.setHtml(details_html)
        
        # Show recommended actions
        if finding.recommended_actions:
            actions_html = "<ul>"
            for action in finding.recommended_actions:
                actions_html += f"<li>{action}</li>"
            actions_html += "</ul>"
            self.actions_text.setHtml(actions_html)
        else:
            self.actions_text.setHtml("<p>No specific actions recommended.</p>")
        
        # Show suggested nodes
        if finding.suggested_nodes:
            nodes_html = "<ul>"
            for node in finding.suggested_nodes:
                nodes_html += f"<li>{node}</li>"
            nodes_html += "</ul>"
            self.nodes_text.setHtml(nodes_html)
        else:
            self.nodes_text.setHtml("<p>No specific nodes suggested.</p>")
        
        # Emit signal for column selection
        if finding.column:
            self.column_selected.emit(finding.column)
    
    def _on_finding_double_clicked(self, item: QListWidgetItem) -> None:
        """Handle double-click to mark as addressed."""
        finding: ProfilerFinding = item.data(Qt.UserRole)
        if not finding:
            return
        
        finding_id = self._get_finding_id(finding)
        if finding_id in self._addressed_findings:
            self._addressed_findings.remove(finding_id)
        else:
            self._addressed_findings.add(finding_id)
            self.finding_addressed.emit(finding_id)
        
        self._refresh_findings_list()
    
    def clear(self) -> None:
        """Clear console content and hide it."""
        if self._mode == "findings":
            self._findings = ProfilerFindings()
            self._addressed_findings.clear()
            self.findings_list.clear()
            self.details_text.clear()
            self.actions_text.clear()
            self.nodes_text.clear()
            self.status_label.setText("No findings")
            self.findings_widget.setVisible(False)
        else:
            self.text_console.clear()
            self.text_console.setVisible(False)
        self._mode = "blank"
    
    def mark_addressed(self, finding_id: str) -> None:
        """Mark a finding as addressed."""
        self._addressed_findings.add(finding_id)
        self._refresh_findings_list()

