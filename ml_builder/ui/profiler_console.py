"""
Console — structured pipeline output with color-coded entries and text selection.

Displays output from Console, Log, Inspect, Statistics, Profiler, and error nodes.
Each entry has a subtle tinted header, indented content, and can be selected + copied
with Ctrl+C (item text only, no internal file paths or tracebacks).
"""

from __future__ import annotations

from typing import Optional, Dict
import datetime

from PySide6.QtCore import Qt, Signal, QSize
from PySide6.QtGui import QColor, QFont, QBrush, QKeySequence
from PySide6.QtWidgets import (
    QWidget,
    QVBoxLayout,
    QApplication,
    QTreeWidget,
    QTreeWidgetItem,
    QAbstractItemView,
)

# ── Accent + background color pairs per entry type ────────────────────────────
# bg:     very subtle tint — almost invisible, just enough to group entries
# accent: used for the TYPE badge and left-side visual weight
# text:   content line color
NODE_COLORS: Dict[str, Dict[str, str]] = {
    "console":        {"bg": "#151e2b", "accent": "#4da6ff", "text": "#9cdcfe"},
    "log":            {"bg": "#1c1710", "accent": "#d19a66", "text": "#d4c4a8"},
    "inspect":        {"bg": "#0e1c19", "accent": "#4ec9b0", "text": "#a8d8cf"},
    "statistics":     {"bg": "#180f1a", "accent": "#c586c0", "text": "#d4b8d4"},
    "correlation_analysis": {"bg": "#111a22", "accent": "#56b6c2", "text": "#b8dfe3"},
    "distribution_analysis": {"bg": "#181329", "accent": "#a78bfa", "text": "#d8ccff"},
    "relationship_test": {"bg": "#1b1710", "accent": "#e5c07b", "text": "#e8d7ad"},
    "data_profiler":  {"bg": "#1c1209", "accent": "#ce9178", "text": "#d4bca8"},
    "pipeline_error":  {"bg": "#1e0808", "accent": "#f48771", "text": "#f48771"},
    "pipeline_warning":{"bg": "#1c1400", "accent": "#d4a017", "text": "#ffd580"},
    "default":        {"bg": "#1a1a1a", "accent": "#5a5a5a", "text": "#cccccc"},
}

LOG_LEVEL_COLORS: Dict[str, Dict[str, str]] = {
    "DEBUG":   {"bg": "#1a1a1a", "accent": "#5a5a5a", "text": "#777777"},
    "INFO":    {"bg": "#151e2b", "accent": "#4da6ff", "text": "#9cdcfe"},
    "WARNING": {"bg": "#1c1710", "accent": "#d19a66", "text": "#d4c4a8"},
    "ERROR":   {"bg": "#1e0808", "accent": "#f48771", "text": "#f48771"},
}

# Header font — slightly larger, semi-bold feel
_HEADER_FONT = QFont("Consolas", 10, QFont.Weight.DemiBold)
_CONTENT_FONT = QFont("Consolas", 10)
_SEPARATOR_HEIGHT = 6   # px gap between entries


class _ConsoleTree(QTreeWidget):
    """QTreeWidget with Ctrl+C support — copies selected items' text."""

    def keyPressEvent(self, event) -> None:
        if event.matches(QKeySequence.StandardKey.Copy):
            items = self.selectedItems()
            if items:
                lines = [item.text(0).strip() for item in items if item.text(0).strip()]
                QApplication.clipboard().setText("\n".join(lines))
            return
        super().keyPressEvent(event)


class ProfilerConsole(QWidget):
    """Pipeline output console — structured, colour-coded, selectable."""

    # Kept for back-compat; not actively used
    column_selected = Signal(str)
    finding_addressed = Signal(str)

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._entry_count = 0
        self._setup_ui()

    # ── Setup ─────────────────────────────────────────────────────────────────

    def _setup_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        self.tree_widget = _ConsoleTree()
        self.tree_widget.setHeaderHidden(True)
        self.tree_widget.setRootIsDecorated(True)
        self.tree_widget.setAlternatingRowColors(False)
        self.tree_widget.setIndentation(16)
        self.tree_widget.setSelectionMode(
            QAbstractItemView.SelectionMode.ExtendedSelection
        )
        self.tree_widget.setStyleSheet("""
            QTreeWidget {
                background-color: #141414;
                border: none;
                outline: none;
                selection-background-color: transparent;
            }
            QTreeWidget::item {
                border: none;
                padding: 2px 4px;
                border-radius: 0px;
            }
            QTreeWidget::item:selected {
                background-color: #1e3a56;
                color: inherit;
            }
            QTreeWidget::item:hover:!selected {
                background-color: #1e1e1e;
            }
            QTreeWidget::branch {
                background-color: #141414;
            }
            QTreeWidget::branch:open:has-children {
                image: none;
            }
            QTreeWidget::branch:closed:has-children {
                image: none;
            }
        """)
        layout.addWidget(self.tree_widget)

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _detect_node_type(self, text: str) -> str:
        t = text.lower()
        if "correlation analysis" in t:
            return "correlation_analysis"
        if "distribution analysis" in t:
            return "distribution_analysis"
        if "relationship test" in t:
            return "relationship_test"
        if "[statistics]" in t or "statistics" in t:
            return "statistics"
        if "[log]" in t or any(f"[{lv}]" in text for lv in ("DEBUG", "INFO", "WARNING", "ERROR")):
            return "log"
        if "inspect" in t:
            return "inspect"
        if "profiler" in t or "findings" in t:
            return "data_profiler"
        if "[console]" in t or ">>>" in text:
            return "console"
        return "default"

    def _detect_log_level(self, text: str) -> Optional[str]:
        for level in ("DEBUG", "INFO", "WARNING", "ERROR"):
            if f"[{level}]" in text:
                return level
        return None

    def _colors(self, node_type: str, log_level: Optional[str] = None) -> Dict[str, str]:
        if node_type == "log" and log_level:
            return LOG_LEVEL_COLORS.get(log_level, NODE_COLORS["log"])
        return NODE_COLORS.get(node_type, NODE_COLORS["default"])

    def _make_header(self, label: str, source: str, colors: Dict[str, str]) -> QTreeWidgetItem:
        """Create a styled header tree item."""
        timestamp = datetime.datetime.now().strftime("%H:%M:%S")
        item = QTreeWidgetItem(self.tree_widget)
        # Format: accent-colored label badge + dim timestamp + source name
        item.setText(0, f"  {label}  ·  {source}  [{timestamp}]")
        item.setBackground(0, QBrush(QColor(colors["bg"])))
        item.setForeground(0, QBrush(QColor(colors["accent"])))
        item.setFont(0, _HEADER_FONT)
        item.setExpanded(True)
        return item

    def _make_content_line(self, parent: QTreeWidgetItem, text: str, color: str) -> None:
        """Add a single content line under a header item."""
        child = QTreeWidgetItem(parent)
        child.setText(0, f"  {text}")
        child.setForeground(0, QBrush(QColor(color)))
        child.setFont(0, _CONTENT_FONT)

    def _add_spacer(self) -> None:
        """Add a thin invisible spacer item between entries."""
        spacer = QTreeWidgetItem(self.tree_widget)
        spacer.setText(0, "")
        spacer.setFlags(Qt.ItemFlag.NoItemFlags)
        spacer.setSizeHint(0, QSize(0, _SEPARATOR_HEIGHT))
        spacer.setBackground(0, QBrush(QColor("#141414")))

    def _scroll_to_latest(self, item: QTreeWidgetItem) -> None:
        self.tree_widget.scrollToItem(item)

    # ── Public API ────────────────────────────────────────────────────────────

    def append_text(self, text: str, node_type: Optional[str] = None) -> None:
        """Append free-form node output text."""
        if not text:
            return

        if node_type is None:
            node_type = self._detect_node_type(text)

        log_level = self._detect_log_level(text) if node_type == "log" else None
        colors = self._colors(node_type, log_level)

        # Label shown in the header badge
        if node_type == "log" and log_level:
            label = log_level
        else:
            label = node_type.upper().replace("_", " ")

        header = self._make_header(label, "", colors)
        # Override: source is empty here, rewrite header text without the · separator
        timestamp = datetime.datetime.now().strftime("%H:%M:%S")
        header.setText(0, f"  {label}  [{timestamp}]")

        for line in text.split("\n"):
            if line.strip():
                self._make_content_line(header, line, colors["text"])

        self._add_spacer()
        self._scroll_to_latest(header)

    # Plain-English hints for common Python / pandas / sklearn error patterns.
    # Checked in order — first match wins.
    _ERROR_HINTS = [
        ("has no attribute 'tolist'",       "A column selection returned a table instead of a single column. This often happens when X and Y are set to the same feature."),
        ("has no attribute",                "A method was called on the wrong type — a column may have returned a table instead of a single value."),
        ("not in index",                    "A column referenced in settings wasn't found in the dataset after the previous step ran."),
        ("KeyError",                        "A column or key wasn't found. Check that the column name matches exactly (case-sensitive)."),
        ("could not convert string",        "A text value was found where a number was expected. Check your column types or add an encoding step."),
        ("could not convert",               "A value couldn't be converted — check that the selected columns contain the expected data type."),
        ("index out of bounds",             "The dataset may be empty or shorter than expected at this step."),
        ("object is not iterable",          "A node received a single value where it expected a column or list. Check your connections."),
        ("division by zero",                "A calculation divided by zero. Check for zero-variance columns or empty groups."),
        ("NaN",                             "The dataset contains missing values that weren't handled. Try adding a Drop NaN or Imputer node upstream."),
        ("memory",                          "The operation ran out of memory. Try reducing your dataset size or splitting the pipeline."),
        ("No module named",                 "A required library isn't installed in this environment."),
        ("requires dataframe input",        "This node needs a DataFrame connected to its input port."),
        ("requires a valid",                "A required setting hasn't been filled in — check the node's properties panel."),
        ("Cycle detected",                  "The pipeline has a circular connection. Check for feedback loops between nodes."),
        ("fit",                             "The model hasn't been trained yet, or training failed. Check the node upstream that trains the model."),
    ]

    def append_error(
        self,
        source_name: str,
        message: str,
        severity: str = "critical",
    ) -> None:
        """Append a user-facing error or warning entry.

        severity: "critical" → red, "warning" → yellow.
        """
        color_key = "pipeline_error" if severity == "critical" else "pipeline_warning"
        colors = NODE_COLORS[color_key]
        label = "ERROR" if severity == "critical" else "WARNING"

        header = self._make_header(label, source_name, colors)

        for line in message.strip().split("\n"):
            line = line.strip()
            if line:
                self._make_content_line(header, line, colors["text"])

        # Add a plain-English hint when the message looks like a raw Python
        # exception (first match in the table wins).
        hint = self._resolve_error_hint(message)
        if hint:
            hint_color = "#888888"
            self._make_content_line(header, f"→  {hint}", hint_color)

        self._add_spacer()
        self._scroll_to_latest(header)

    def _resolve_error_hint(self, message: str) -> str:
        """Return a plain-English hint for the given error message, or ''."""
        msg_lower = message.lower()
        for pattern, hint in self._ERROR_HINTS:
            if pattern.lower() in msg_lower:
                return hint
        return ""

    def display_findings(self, findings) -> None:
        """Display structured data-profiler findings."""
        from ..core.data_profiler import ProfilerFindings  # avoid circular import

        if not findings or not hasattr(findings, "findings") or not findings.findings:
            return

        colors = NODE_COLORS["data_profiler"]
        header = self._make_header("DATA PROFILER", "", colors)
        timestamp = datetime.datetime.now().strftime("%H:%M:%S")
        header.setText(0, f"  DATA PROFILER  [{timestamp}]  ·  {len(findings.findings)} findings")

        _severity_colors = {
            "critical": "#f48771",
            "warning":  "#d19a66",
            "info":     "#777777",
        }

        for sev_key, sev_label in (("critical", "Critical"), ("warning", "Warnings"), ("info", "Info")):
            group_items = [f for f in findings.findings if f.severity == sev_key]
            if not group_items:
                continue

            collapsed = sev_key == "info"
            group = QTreeWidgetItem(header)
            group.setText(0, f"  {sev_label}  ({len(group_items)})")
            group.setForeground(0, QBrush(QColor(_severity_colors[sev_key])))
            group.setFont(0, _HEADER_FONT)
            group.setExpanded(not collapsed)

            limit = 10 if sev_key == "info" else len(group_items)
            for finding in group_items[:limit]:
                col_part = f" [{finding.column}]" if finding.column else ""
                row = QTreeWidgetItem(group)
                row.setText(0, f"  · {finding.issue_type}{col_part}: {finding.summary}")
                row.setForeground(0, QBrush(QColor(colors["text"])))
                row.setFont(0, _CONTENT_FONT)

            if sev_key == "info" and len(group_items) > limit:
                more = QTreeWidgetItem(group)
                more.setText(0, f"  … and {len(group_items) - limit} more")
                more.setForeground(0, QBrush(QColor("#555555")))
                more.setFont(0, _CONTENT_FONT)

        self._add_spacer()
        self._scroll_to_latest(header)

    def clear(self) -> None:
        self.tree_widget.clear()
        self._entry_count = 0

    def mark_addressed(self, finding_id: str) -> None:
        pass  # no-op, kept for back-compat
