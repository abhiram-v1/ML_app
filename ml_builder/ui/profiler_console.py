"""
Simple Console - Text-only console for pipeline output.

Displays text output from Console nodes and training logs.
"""

from __future__ import annotations

from typing import Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QPushButton,
    QTextEdit,
)


class ProfilerConsole(QWidget):
    """Simple text console for displaying pipeline output."""
    
    # Signals (kept for backwards compatibility)
    column_selected = Signal(str)  # Emits column name (not used anymore)
    finding_addressed = Signal(str)  # Not used anymore
    
    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._setup_ui()
    
    def _setup_ui(self) -> None:
        """Set up the UI layout."""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        
        # Simple text console
        self.text_console = QTextEdit()
        self.text_console.setReadOnly(True)
        self.text_console.setStyleSheet("""
            QTextEdit {
                background-color: #1e1e1e;
                color: #d4d4d4;
                border: none;
                font-family: 'Consolas', 'Monaco', 'Courier New', monospace;
                font-size: 12px;
                padding: 8px;
            }
        """)
        layout.addWidget(self.text_console)
    
    def append_text(self, text: str) -> None:
        """Append text to the console."""
        if not text:
            return
        
        self.text_console.append(text)
        # Auto-scroll to bottom
        cursor = self.text_console.textCursor()
        cursor.movePosition(cursor.MoveOperation.End)
        self.text_console.setTextCursor(cursor)
    
    def display_findings(self, findings) -> None:
        """Display profiler findings as plain text (simplified)."""
        # Import here to avoid circular imports
        from ..core.data_profiler import ProfilerFindings
        
        if not findings or not hasattr(findings, 'findings') or not findings.findings:
            return
        
        # Display findings as simple text
        self.append_text("\n" + "="*60)
        self.append_text(" Data Profiler Findings>>")
        self.append_text("="*60)
        
        for finding in findings.findings:
            severity_icon = {
                "critical": ">>",
                "warning": ">>",
                "info": ">>",
            }.get(finding.severity, "•")
            
            column_part = f" [{finding.column}]" if finding.column else ""
            self.append_text(f"{severity_icon} {finding.issue_type}{column_part}: {finding.summary}")
        
        self.append_text("="*60 + "\n")
    
    def clear(self) -> None:
        """Clear console content."""
        self.text_console.clear()
    
    def mark_addressed(self, finding_id: str) -> None:
        """Mark a finding as addressed (no-op in simple mode)."""
        pass
