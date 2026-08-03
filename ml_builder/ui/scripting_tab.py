"""
scripting_tab.py
================
In-app Python scripting tab for custom node authoring.

Layout
------
┌─ Toolbar ──────────────────────────────────────────────────────────┐
│ [▶ Run  Ctrl+↵]  [● color]  │  [⊞ Snippets ▾]  │  [node_3f2a1b]  │  [● OK] │
├─ Editor (line-numbered QPlainTextEdit) ─────────────────────────────┤
│  1 │ from ml_app import node, Slider                                │
│  … │                                                                 │
├─ Console (OUTPUT header + clear) ───────────────────────────────────┤
│  OUTPUT                                              3 lines  [Clear]│
│ ─────────────────────────────────────────────────────────────────── │
│ [✓ 12:34:01] Parsed: "Scale Data" (Preprocessing)                  │
├─ Bottom status bar ─────────────────────────────────────────────────┤
│                                               Ln 1, Col 1  │ Python │
└─────────────────────────────────────────────────────────────────────┘

Auto-parse: 700 ms debounce after every keystroke.
Run button / Ctrl+Enter: commits code to the linked node instance,
            rebuilds its ports/editors, then navigates
            to the pipeline tab that contains it.
"""
from __future__ import annotations

import re
from datetime import datetime
from typing import Optional, TYPE_CHECKING

from PySide6.QtCore import (
    Qt, QRect, QSize, QTimer, Signal,
)
from PySide6.QtGui import (
    QColor, QFont, QFontMetrics, QPainter, QTextCharFormat,
    QSyntaxHighlighter, QTextOption, QKeySequence,
)
from PySide6.QtWidgets import (
    QColorDialog, QFrame, QHBoxLayout, QLabel, QMenu, QPlainTextEdit,
    QPushButton, QSizePolicy, QSplitter, QTextEdit,
    QVBoxLayout, QWidget, QWidgetAction,
)

from .material_icons import icon
from .themes import get_default_theme

if TYPE_CHECKING:
    from ..core.nodes import NodeInstance


# ---------------------------------------------------------------------------
# Syntax highlighter
# ---------------------------------------------------------------------------

class _PythonHighlighter(QSyntaxHighlighter):
    _RULES: list[tuple[str, QTextCharFormat]] = []

    @classmethod
    def _build_rules(cls):
        if cls._RULES:
            return
        def fmt(color, bold=False):
            f = QTextCharFormat()
            f.setForeground(QColor(color))
            if bold:
                f.setFontWeight(700)
            return f

        keywords = [
            "and","as","assert","break","class","continue","def","del","elif",
            "else","except","False","finally","for","from","global","if",
            "import","in","is","lambda","None","nonlocal","not","or","pass",
            "raise","return","True","try","while","with","yield",
        ]
        builtins_names = [
            "abs","round","min","max","sum","pow","int","float","str","bool",
            "len","list","dict","tuple","set","print","range","enumerate","zip",
            "map","filter","sorted","reversed","isinstance","type","hasattr",
            "getattr","setattr","open","any","all","next","iter",
        ]
        ml_app_names = [
            "node", "Slider", "Toggle", "Dropdown", "FeatureSelect", "TextInput",
            "ColorPicker", "SpinBox", "new_pipeline",
            "scatter_plot", "line_plot", "histogram",
            "bar_chart", "heatmap", "box_plot", "pie_chart",
        ]

        kw_fmt  = fmt("#569cd6", bold=True)
        bi_fmt  = fmt("#4ec9b0")
        ml_fmt  = fmt("#c586c0", bold=True)
        str_fmt = fmt("#ce9178")
        cmt_fmt = fmt("#6a9955")
        num_fmt = fmt("#b5cea8")
        dec_fmt = fmt("#dcdcaa")

        for kw in keywords:
            cls._RULES.append((rf"\b{kw}\b", kw_fmt))
        for bn in builtins_names:
            cls._RULES.append((rf"\b{bn}\b", bi_fmt))
        for mn in ml_app_names:
            cls._RULES.append((rf"\b{mn}\b", ml_fmt))
        cls._RULES.append((r"@\w+", dec_fmt))
        cls._RULES.append((r'"[^"\\]*(?:\\.[^"\\]*)*"', str_fmt))
        cls._RULES.append((r"'[^'\\]*(?:\\.[^'\\]*)*'", str_fmt))
        cls._RULES.append((r"#[^\n]*", cmt_fmt))
        cls._RULES.append((r"\b\d+\.?\d*\b", num_fmt))

    def __init__(self, document):
        super().__init__(document)
        self._build_rules()

    def highlightBlock(self, text: str):
        for pattern, fmt in self._RULES:
            for m in re.finditer(pattern, text):
                self.setFormat(m.start(), m.end() - m.start(), fmt)


# ---------------------------------------------------------------------------
# Line-number gutter
# ---------------------------------------------------------------------------

class _LineNumberArea(QWidget):
    """Painted left margin showing line numbers for the editor."""

    def __init__(self, editor: "_CodeEditor"):
        super().__init__(editor)
        self._editor = editor

    def sizeHint(self) -> QSize:
        return QSize(self._editor._line_number_area_width(), 0)

    def paintEvent(self, event):
        self._editor._paint_line_numbers(event)


class _CodeEditor(QPlainTextEdit):
    """QPlainTextEdit with a line-number gutter and cursor-position signal."""

    # Emitted when the cursor moves: (line, col) — 1-based
    cursor_position_changed = Signal(int, int)
    # Emitted on Ctrl+Enter
    run_requested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._theme_colors = get_default_theme().colors

        font = QFont("Cascadia Code, Consolas, Courier New", 11)
        font.setStyleHint(QFont.Monospace)
        self.setFont(font)
        self.setTabStopDistance(QFontMetrics(font).horizontalAdvance(" ") * 4)
        self.setWordWrapMode(QTextOption.NoWrap)
        self.setLineWrapMode(QPlainTextEdit.NoWrap)

        self._line_area = _LineNumberArea(self)
        self.blockCountChanged.connect(self._update_line_number_width)
        self.updateRequest.connect(self._update_line_number_area)
        self._update_line_number_width(0)

        self._hl_selection = []
        self._error_selections: list = []  # VS Code-style inline error markers
        self.cursorPositionChanged.connect(self._highlight_current_line)
        self.cursorPositionChanged.connect(self._emit_cursor_pos)
        self._highlight_current_line()

        self.apply_theme(self._theme_colors)

    def apply_theme(self, colors) -> None:
        self._theme_colors = colors
        self.setStyleSheet(f"""
            QPlainTextEdit {{
                background-color: {colors.background_primary};
                color: {colors.text_primary};
                border: none;
                selection-background-color: {colors.accent_active};
            }}
        """)
        self.viewport().update()
        self._line_area.update()

    # --- keyboard shortcut ------------------------------------------------

    def keyPressEvent(self, event):
        if (event.key() in (Qt.Key_Return, Qt.Key_Enter)
                and event.modifiers() == Qt.ControlModifier):
            self.run_requested.emit()
            return
        super().keyPressEvent(event)

    # --- cursor position --------------------------------------------------

    def _emit_cursor_pos(self):
        c = self.textCursor()
        self.cursor_position_changed.emit(c.blockNumber() + 1, c.columnNumber() + 1)

    # --- line number helpers -----------------------------------------------

    def _line_number_area_width(self) -> int:
        digits = max(3, len(str(self.blockCount())))
        return 12 + QFontMetrics(self.font()).horizontalAdvance("9") * digits

    def _update_line_number_width(self, _):
        self.setViewportMargins(self._line_number_area_width(), 0, 0, 0)

    def _update_line_number_area(self, rect: QRect, dy: int):
        if dy:
            self._line_area.scroll(0, dy)
        else:
            self._line_area.update(0, rect.y(), self._line_area.width(), rect.height())
        if rect.contains(self.viewport().rect()):
            self._update_line_number_width(0)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        cr = self.contentsRect()
        self._line_area.setGeometry(
            QRect(cr.left(), cr.top(), self._line_number_area_width(), cr.height())
        )

    def _paint_line_numbers(self, event):
        painter = QPainter(self._line_area)
        colors = self._theme_colors
        painter.fillRect(event.rect(), QColor(colors.background_secondary))

        # Right-edge accent line
        painter.setPen(QColor(colors.border_light))
        painter.drawLine(
            self._line_area.width() - 1, event.rect().top(),
            self._line_area.width() - 1, event.rect().bottom(),
        )

        block  = self.firstVisibleBlock()
        num    = block.blockNumber()
        top    = int(self.blockBoundingGeometry(block).translated(self.contentOffset()).top())
        bottom = top + int(self.blockBoundingRect(block).height())
        h      = int(self.blockBoundingRect(block).height())

        current_line = self.textCursor().blockNumber()
        painter.setFont(self.font())

        while block.isValid() and top <= event.rect().bottom():
            if block.isVisible() and bottom >= event.rect().top():
                is_current = (num == current_line)
                painter.setPen(
                    QColor(colors.text_secondary)
                    if is_current
                    else QColor(colors.text_disabled)
                )
                painter.drawText(
                    0, top, self._line_area.width() - 8, h,
                    Qt.AlignRight | Qt.AlignVCenter,
                    str(num + 1),
                )
            block  = block.next()
            top    = bottom
            bottom = top + int(self.blockBoundingRect(block).height())
            num   += 1

    def _highlight_current_line(self):
        # Current-line highlight
        sel = QTextEdit.ExtraSelection()
        sel.format.setBackground(QColor(self._theme_colors.background_hover))
        sel.format.setProperty(QTextCharFormat.FullWidthSelection, True)
        sel.cursor = self.textCursor()
        sel.cursor.clearSelection()
        # Merge with error selections so both render together
        self.setExtraSelections([sel] + self._error_selections)

    def set_error_lines(self, line_numbers: list[int]) -> None:
        """Highlight the given 1-based line numbers with a red underline.

        Passing an empty list clears all error decorations.
        """
        self._error_selections.clear()
        doc = self.document()
        for lineno in line_numbers:
            block = doc.findBlockByNumber(lineno - 1)  # 0-based
            if not block.isValid():
                continue

            sel = QTextEdit.ExtraSelection()
            # Red wavy underline colour
            fmt = QTextCharFormat()
            fmt.setUnderlineColor(QColor("#f44747"))
            fmt.setUnderlineStyle(QTextCharFormat.WaveUnderline)
            # Full-width background tint so the line is easy to spot
            fmt.setBackground(QColor(40, 10, 10))
            fmt.setProperty(QTextCharFormat.FullWidthSelection, True)
            sel.format = fmt

            cursor = self.textCursor()
            cursor.setPosition(block.position())
            cursor.movePosition(cursor.EndOfBlock, cursor.KeepAnchor)
            sel.cursor = cursor
            self._error_selections.append(sel)

        # Re-apply so both current-line and error selections are active
        current_sel = QTextEdit.ExtraSelection()
        current_sel.format.setBackground(
            QColor(self._theme_colors.background_hover)
        )
        current_sel.format.setProperty(QTextCharFormat.FullWidthSelection, True)
        current_sel.cursor = self.textCursor()
        current_sel.cursor.clearSelection()
        self.setExtraSelections([current_sel] + self._error_selections)


# ---------------------------------------------------------------------------
# Scripting console
# ---------------------------------------------------------------------------

class _ScriptingConsole(QTextEdit):
    """Read-only styled console for parse/runtime messages."""

    _TS_FMT = "%H:%M:%S"

    def __init__(self, parent=None):
        super().__init__(parent)
        self._theme_colors = get_default_theme().colors
        self.setReadOnly(True)
        self.setFont(QFont("Cascadia Code, Consolas, Courier New", 9))
        self.setFrameShape(QFrame.NoFrame)
        self.apply_theme(self._theme_colors)

    def apply_theme(self, colors) -> None:
        self._theme_colors = colors
        self.setStyleSheet(f"""
            QTextEdit {{
                background-color: {colors.background_primary};
                color: {colors.text_secondary};
                border: none;
                padding: 8px 10px;
                selection-background-color: {colors.accent_active};
            }}
        """)

    def _ts(self) -> str:
        return datetime.now().strftime(self._TS_FMT)

    def log_success(self, msg: str):
        self.append(f'<span style="color:#4caf50">[✓ {self._ts()}]</span> '
                    f'<span style="color:#d4d4d4">{self._escape(msg)}</span>')

    def log_error(self, msg: str):
        lines = msg.strip().splitlines()
        header = lines[0] if lines else msg
        self.append(f'<span style="color:#f44747">[✗ {self._ts()}]</span> '
                    f'<span style="color:#f44747">{self._escape(header)}</span>')
        for line in lines[1:]:
            self.append(f'<span style="color:#888">&nbsp;&nbsp;&nbsp;{self._escape(line)}</span>')

    def log_info(self, msg: str):
        self.append(f'<span style="color:#569cd6">[i {self._ts()}]</span> '
                    f'<span style="color:#858585">{self._escape(msg)}</span>')

    def log_run(self, msg: str):
        self.append(f'<span style="color:#d4af37">[▶ {self._ts()}]</span> '
                    f'<span style="color:#d4d4d4">{self._escape(msg)}</span>')

    @staticmethod
    def _escape(s: str) -> str:
        return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


# ---------------------------------------------------------------------------
# Console panel (header bar + console body)
# ---------------------------------------------------------------------------

class _ConsolePanel(QWidget):
    """Collapsible execution output drawer."""

    def __init__(self, console: _ScriptingConsole, parent=None):
        super().__init__(parent)
        self._console = console
        self._theme_colors = get_default_theme().colors
        self._expanded = False
        self._message_count = 0
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        # ── Header ──────────────────────────────────────────────────────
        self._header = QWidget()
        self._header.setObjectName("OutputHeader")
        self._header.setFixedHeight(32)
        hb = QHBoxLayout(self._header)
        hb.setContentsMargins(12, 0, 8, 0)
        hb.setSpacing(6)

        self._toggle_btn = QPushButton("Output")
        self._toggle_btn.setObjectName("OutputToggle")
        self._toggle_btn.setFixedHeight(26)
        self._toggle_btn.setCursor(Qt.PointingHandCursor)
        self._toggle_btn.clicked.connect(self.toggle)
        hb.addWidget(self._toggle_btn)
        hb.addStretch()

        self._count_label = QLabel("")
        self._count_label.setObjectName("OutputCount")
        self._count_label.setAlignment(Qt.AlignCenter)
        self._count_label.setFixedHeight(18)
        hb.addWidget(self._count_label)

        self._clear_btn = QPushButton()
        self._clear_btn.setObjectName("OutputClear")
        self._clear_btn.setFixedSize(26, 26)
        self._clear_btn.setIcon(icon("delete", size=14))
        self._clear_btn.setIconSize(QSize(14, 14))
        self._clear_btn.setToolTip("Clear output")
        self._clear_btn.setCursor(Qt.PointingHandCursor)
        self._clear_btn.clicked.connect(console.clear)
        hb.addWidget(self._clear_btn)

        layout.addWidget(self._header)
        layout.addWidget(console)

        console.document().blockCountChanged.connect(self._update_line_count)
        self.apply_theme(self._theme_colors)
        self._update_line_count(console.document().blockCount())
        self.set_expanded(False)

    def _update_line_count(self, count: int):
        self._message_count = max(0, count - 1)
        self._count_label.setText(
            str(self._message_count) if self._message_count else ""
        )
        has_messages = self._message_count > 0
        self._count_label.setVisible(has_messages)
        self._clear_btn.setVisible(has_messages)

    def toggle(self) -> None:
        self.set_expanded(not self._expanded)

    def set_expanded(self, expanded: bool) -> None:
        self._expanded = expanded
        self._console.setVisible(expanded)
        self.setMinimumHeight(32 if not expanded else 112)
        self.setMaximumHeight(32 if not expanded else 16777215)
        icon_name = "expand_more" if not expanded else "expand_less"
        self._toggle_btn.setIcon(
            icon(icon_name, color=self._theme_colors.text_disabled, size=14)
        )
        self._toggle_btn.setIconSize(QSize(14, 14))
        self._toggle_btn.setToolTip(
            "Show script output" if not expanded else "Hide script output"
        )
        self.updateGeometry()

    def apply_theme(self, colors) -> None:
        self._theme_colors = colors
        self._console.apply_theme(colors)
        self._clear_btn.setIcon(
            icon("delete", color=colors.text_disabled, size=14)
        )
        self.setStyleSheet(f"""
            QWidget#OutputHeader {{
                background: {colors.background_secondary};
                border-top: 1px solid {colors.border_light};
                border-bottom: 1px solid {colors.border_light};
            }}
            QPushButton#OutputToggle {{
                background: transparent;
                color: {colors.text_secondary};
                border: none;
                text-align: left;
                font-size: 11px;
                font-weight: 600;
                padding: 0 4px;
            }}
            QPushButton#OutputToggle:hover {{
                color: {colors.text_primary};
            }}
            QLabel#OutputCount {{
                background: {colors.background_tertiary};
                color: {colors.text_disabled};
                border: 1px solid {colors.border_light};
                border-radius: 3px;
                padding: 0 5px;
                font-size: 9px;
            }}
            QPushButton#OutputClear {{
                background: transparent;
                border: none;
                border-radius: 3px;
            }}
            QPushButton#OutputClear:hover {{
                background: {colors.background_hover};
            }}
        """)
        self.set_expanded(self._expanded)


# ---------------------------------------------------------------------------
# Main ScriptingTab widget
# ---------------------------------------------------------------------------

class ScriptingTab(QWidget):
    """
    Full in-app scripting tab.

    Parameters
    ----------
    node_instance : NodeInstance | None
        When opened via double-click on a node this is the live instance.
        When opened manually (Window menu) this is None.
    node_short_id : str
        Display name for the tab — either the truncated node UUID
        (``node_3f2a1b4c``) or a counter name (``Script``, ``Script (1)`` …).
    main_window : QMainWindow | None
        Reference to the app's main window so Run can navigate tabs.
    """

    # Emitted (node_id) when Run is pressed and the code compiled successfully.
    run_requested = Signal(str)

    # Emitted when the script submitted one or more PipelineBlueprints.
    pipeline_blueprint_ready = Signal(list)

    PARSE_DELAY_MS = 700

    _COLOR_PALETTE = [
        "#e74c3c",  # red
        "#e67e22",  # orange
        "#f1c40f",  # yellow
        "#2ecc71",  # green
        "#1abc9c",  # teal
        "#3498db",  # blue
        "#9b59b6",  # purple
        "#e91e63",  # pink
        "#00bcd4",  # cyan
        "#d4af37",  # gold (default custom node colour)
    ]

    def __init__(
        self,
        node_short_id: str,
        node_instance: Optional["NodeInstance"] = None,
        main_window=None,
        parent=None,
    ):
        super().__init__(parent)
        self._node_instance = node_instance
        self._node_short_id = node_short_id
        self._main_window = main_window
        self._last_parse_ok = False
        self._selected_color: str = ""
        self._modified = False
        self._theme_colors = get_default_theme().colors
        self._status_kind = "idle"
        self._status_text = "Ready"

        self._build_ui()
        self._build_timer()

        if node_instance is not None:
            existing = node_instance.properties.get("code", "")
            if existing.strip():
                self._editor.setPlainText(existing)
            else:
                self._editor.setPlainText(self._default_template())
            self._selected_color = node_instance.properties.get("_node_color", "")
            self._refresh_color_swatch()

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------

    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # ── Toolbar ─────────────────────────────────────────────────────
        self._toolbar = QWidget()
        self._toolbar.setFixedHeight(44)
        self._toolbar.setObjectName("ScriptingToolbar")
        tb = QHBoxLayout(self._toolbar)
        tb.setContentsMargins(12, 0, 12, 0)
        tb.setSpacing(8)

        # Run button
        self._run_btn = QPushButton("▶  Run")
        self._run_btn.setText("Run")
        self._run_btn.setObjectName("ScriptRunButton")
        self._run_btn.setFixedSize(78, 30)
        self._run_btn.setIcon(icon("play_arrow", color="#ffffff", size=15))
        self._run_btn.setIconSize(QSize(15, 15))
        self._run_btn.setToolTip("Run script (Ctrl+Enter)")
        self._run_btn.setCursor(Qt.PointingHandCursor)
        self._run_btn.setStyleSheet("")
        self._run_btn.clicked.connect(self._on_run)
        tb.addWidget(self._run_btn)

        tb.addSpacing(8)

        # Color swatch
        self._color_btn = QPushButton()
        self._color_btn.setFixedSize(24, 24)
        self._color_btn.setToolTip(
            "Node header colour\n"
            "Left-click: palette  |  Right-click: full colour dialog"
        )
        self._color_btn.setCursor(Qt.PointingHandCursor)
        self._color_btn.setStyleSheet(self._color_btn_style("#d4af37"))
        self._color_btn.clicked.connect(self._on_color_btn_clicked)
        self._color_btn.setContextMenuPolicy(Qt.CustomContextMenu)
        self._color_btn.customContextMenuRequested.connect(self._on_color_full_dialog)
        tb.addWidget(self._color_btn)
        self._color_btn.setVisible(self._node_instance is not None)

        # Separator
        tb.addSpacing(10)
        tb.addWidget(self._make_vsep())
        tb.addSpacing(10)

        # Snippets button
        self._snippet_btn = QPushButton("⊞  Snippets")
        self._snippet_btn.setText("Snippets")
        self._snippet_btn.setObjectName("ScriptSecondaryButton")
        self._snippet_btn.setFixedHeight(30)
        self._snippet_btn.setIcon(icon("code", size=15))
        self._snippet_btn.setIconSize(QSize(15, 15))
        self._snippet_btn.setToolTip("Insert a code snippet at cursor")
        self._snippet_btn.setCursor(Qt.PointingHandCursor)
        self._snippet_btn.setStyleSheet("")
        self._snippet_btn.clicked.connect(self._on_snippets_clicked)
        tb.addWidget(self._snippet_btn)

        tb.addStretch()

        context_text = (
            "Custom node" if self._node_instance is not None else "Standalone script"
        )
        self._context_label = QLabel(context_text)
        self._context_label.setObjectName("ScriptContext")
        self._context_label.setToolTip(self._node_short_id)
        self._context_label.setSizePolicy(
            QSizePolicy.Expanding,
            QSizePolicy.Preferred,
        )
        tb.addWidget(self._context_label)

        # Compact validation status
        self._status_label = QLabel("—")
        self._status_label.setText("Ready")
        self._status_label.setObjectName("ScriptStatus")
        self._status_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        tb.addWidget(self._status_label)

        root.addWidget(self._toolbar)

        # ── Editor + Console splitter ────────────────────────────────────
        self._splitter = QSplitter(Qt.Vertical)
        self._splitter.setObjectName("ScriptSplitter")
        self._splitter.setHandleWidth(3)
        self._splitter.setChildrenCollapsible(False)

        self._editor = _CodeEditor()
        _PythonHighlighter(self._editor.document())
        self._editor.textChanged.connect(self._on_text_changed)
        self._editor.run_requested.connect(self._on_run)
        self._editor.cursor_position_changed.connect(self._update_cursor_label)
        self._splitter.addWidget(self._editor)

        self._console = _ScriptingConsole()
        self._console_panel = _ConsolePanel(self._console)
        self._splitter.addWidget(self._console_panel)

        self._splitter.setStretchFactor(0, 1)
        self._splitter.setStretchFactor(1, 0)
        self._splitter.setSizes([760, 32])
        root.addWidget(self._splitter)

        # ── Bottom status bar ────────────────────────────────────────────
        self._status_bar = QWidget()
        self._status_bar.setObjectName("ScriptStatusBar")
        self._status_bar.setFixedHeight(22)
        sb = QHBoxLayout(self._status_bar)
        sb.setContentsMargins(0, 0, 12, 0)
        sb.setSpacing(0)
        sb.addStretch()

        self._cursor_label = QLabel("Ln 1, Col 1")
        self._cursor_label.setObjectName("ScriptMeta")
        sb.addWidget(self._cursor_label)

        sb.addSpacing(10)
        sep2 = QFrame()
        sep2.setObjectName("ScriptSeparator")
        sep2.setFrameShape(QFrame.VLine)
        sep2.setFixedWidth(1)
        sep2.setFixedHeight(12)
        sb.addWidget(sep2)
        sb.addSpacing(10)

        self._lang_label = QLabel("Python")
        self._lang_label.setObjectName("ScriptMeta")
        sb.addWidget(self._lang_label)

        root.addWidget(self._status_bar)

        self._console.log_info(
            "Scripting console ready. "
            "Code is auto-parsed after 0.7 s of inactivity. "
            "Press ▶ Run (or Ctrl+Enter) to commit."
        )
        self._console.clear()
        self.apply_theme(self._theme_colors)

    def apply_theme(self, colors) -> None:
        """Apply the active app theme to the scripting workspace."""
        self._theme_colors = colors
        self._editor.apply_theme(colors)
        self._console_panel.apply_theme(colors)
        self.setStyleSheet(f"""
            QWidget#ScriptingToolbar {{
                background: {colors.background_secondary};
                border-bottom: 1px solid {colors.border_light};
            }}
            QPushButton#ScriptRunButton {{
                background: {colors.button_background};
                color: {colors.text_inverse};
                border: none;
                border-radius: 4px;
                padding: 0 12px;
                font-size: 11px;
                font-weight: 600;
            }}
            QPushButton#ScriptRunButton:hover {{
                background: {colors.button_hover};
            }}
            QPushButton#ScriptRunButton:pressed {{
                background: {colors.button_pressed};
            }}
            QPushButton#ScriptSecondaryButton {{
                background: transparent;
                color: {colors.text_secondary};
                border: 1px solid {colors.border_light};
                border-radius: 4px;
                padding: 0 10px;
                font-size: 11px;
            }}
            QPushButton#ScriptSecondaryButton:hover {{
                background: {colors.background_hover};
                border-color: {colors.border_medium};
                color: {colors.text_primary};
            }}
            QLabel#ScriptContext {{
                background: transparent;
                color: {colors.text_disabled};
                border: none;
                padding-left: 2px;
                font-size: 11px;
            }}
            QLabel#ScriptStatus {{
                background: transparent;
                border: none;
                padding: 0 2px 0 12px;
                font-size: 11px;
                font-weight: 600;
            }}
            QWidget#ScriptStatusBar {{
                background: {colors.background_secondary};
                border-top: 1px solid {colors.border_light};
            }}
            QLabel#ScriptMeta {{
                background: transparent;
                color: {colors.text_disabled};
                border: none;
                font-size: 10px;
            }}
            QFrame#ScriptSeparator {{
                background: {colors.border_light};
                border: none;
            }}
            QSplitter#ScriptSplitter::handle:vertical {{
                background: {colors.border_light};
            }}
            QSplitter#ScriptSplitter::handle:vertical:hover {{
                background: {colors.border_focus};
            }}
        """)
        self._run_btn.setIcon(
            icon("play_arrow", color=colors.text_inverse, size=15)
        )
        self._snippet_btn.setIcon(
            icon("code", color=colors.text_secondary, size=15)
        )
        self._set_status(self._status_kind, self._status_text)

    @staticmethod
    def _make_vsep() -> QFrame:
        """Return a thin vertical separator for the toolbar."""
        sep = QFrame()
        sep.setObjectName("ScriptSeparator")
        sep.setFrameShape(QFrame.VLine)
        sep.setFixedWidth(1)
        sep.setFixedHeight(20)
        return sep

    def _build_timer(self):
        self._parse_timer = QTimer(self)
        self._parse_timer.setSingleShot(True)
        self._parse_timer.timeout.connect(self._do_parse)

    # ------------------------------------------------------------------
    # Slots
    # ------------------------------------------------------------------

    def _update_cursor_label(self, line: int, col: int):
        self._cursor_label.setText(f"Ln {line}, Col {col}")

    def _on_text_changed(self):
        self._modified = True
        self._set_status("typing", "Modified")
        self._parse_timer.start(self.PARSE_DELAY_MS)

    def _do_parse(self):
        """Auto-parse: called by debounce timer.

        VS Code behaviour:
        - Syntax / engine errors → shown as red underlines in the editor
          (ExtraSelections).  Nothing is printed to the console.
        - Successful parse    → clears all underlines, logs one success line.
        - The console is NEVER spammed during typing.
        """
        code = self._editor.toPlainText()
        if not code.strip():
            self._editor.set_error_lines([])
            self._set_status("idle", "Ready")
            return

        self._set_status("parsing", "Checking")

        try:
            from ..core.ml_app.pipeline_api import _PipelineBus
            _PipelineBus.instance().drain()
        except Exception:
            pass

        try:
            from ..core.custom_node_engine import parse_node_script
            result = parse_node_script(code)
        except Exception as exc:
            # Engine error — show in status pill and underline line 1 as fallback
            self._set_status("error", "Error")
            self._editor.set_error_lines([1])
            self._last_parse_ok = False
            return  # ← no console log

        try:
            from ..core.ml_app.pipeline_api import _PipelineBus
            blueprints = _PipelineBus.instance().drain()
            if blueprints:
                total_nodes = sum(len(bp._nodes) for bp in blueprints)
                self._last_parse_ok = True
                self._editor.set_error_lines([])
                pipeline_label = (
                    "1 pipeline"
                    if len(blueprints) == 1
                    else f"{len(blueprints)} pipelines"
                )
                self._set_status("ok", "Valid")
                self._context_label.setText(
                    f"Pipeline builder · {pipeline_label} · {total_nodes} nodes"
                )
                return
        except Exception:
            pass

        if result.success:
            self._last_parse_ok = True
            self._editor.set_error_lines([])  # clear any previous underlines
            self._set_status("ok", "Valid")
            if result.node_name:
                self._context_label.setText(
                    f"{result.node_name} · {result.category}"
                )
        else:
            self._last_parse_ok = False
            self._set_status("error", "Error")
            # Extract line number from error string (e.g. "line 3" or "(line 3,")
            error_lines = []
            if result.error:
                import re as _re
                m = _re.search(r'line\s+(\d+)', result.error, _re.IGNORECASE)
                if m:
                    error_lines = [int(m.group(1))]
                else:
                    error_lines = [1]  # fallback: highlight first line
            self._editor.set_error_lines(error_lines)
            # ← DO NOT log to console here — only underline the offending line

    def _on_run(self):
        """Commit code to the node, rebuild its UI, navigate to its pipeline tab."""
        code = self._editor.toPlainText()
        if not code.strip():
            self._show_output()
            self._console.log_error("Nothing to run — editor is empty.")
            return

        try:
            from ..core.ml_app.pipeline_api import _PipelineBus
            _PipelineBus.instance().drain()
        except Exception:
            pass

        try:
            from ..core.custom_node_engine import parse_node_script, apply_to_instance
            result = parse_node_script(code)
        except Exception as exc:
            self._show_output()
            self._console.log_error(f"Parse failed: {exc}")
            return

        try:
            from ..core.ml_app.pipeline_api import _PipelineBus
            blueprints = _PipelineBus.instance().drain()
            if blueprints:
                for bp in blueprints:
                    self._console.log_run(
                        f'Pipeline blueprint "{bp.name}" — '
                        f'{len(bp._nodes)} node(s), {len(bp._connections)} connection(s). '
                        f'Creating tab…'
                    )
                self._set_status("ok", "Created")
                self.pipeline_blueprint_ready.emit(blueprints)
                return
        except Exception:
            pass

        if not result.success:
            self._show_output()
            self._console.log_error(
                f"Cannot run — fix errors first:\n{result.error}"
            )
            self._set_status("error", "Error")
            return

        if self._node_instance is not None:
            self._node_instance.properties["code"] = code

            if self._selected_color:
                self._node_instance.properties["_node_color"] = self._selected_color

            apply_to_instance(self._node_instance, result)

            self._console.log_run(
                f'Committed "{result.node_name}" to node {self._node_short_id}. '
                f'Navigating to pipeline…'
            )

            if self._main_window is not None:
                self._main_window.focus_node_in_pipeline(self._node_instance.node_id)

            self.run_requested.emit(self._node_instance.node_id)
        else:
            self._show_output()
            self._console.log_run(
                f'"{result.node_name}" parsed OK. '
                f'No node linked — drag a Custom Node onto the canvas first.'
            )

        self._set_status("ok", "Applied")
        self._modified = False

    def is_modified(self) -> bool:
        """Return True if the script has unsaved edits since the last run."""
        return self._modified

    # ------------------------------------------------------------------
    # Color palette helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _color_btn_style(hex_color: str) -> str:
        return (
            f"QPushButton {{"
            f"  background: {hex_color};"
            f"  border: 2px solid rgba(255,255,255,0.15);"
            f"  border-radius: 4px;"
            f"}}"
            f"QPushButton:hover {{ border-color: rgba(255,255,255,0.45); }}"
            f"QPushButton:pressed {{ border-color: rgba(255,255,255,0.6); }}"
        )

    def _refresh_color_swatch(self):
        display = self._selected_color if self._selected_color else "#d4af37"
        self._color_btn.setStyleSheet(self._color_btn_style(display))
        if self._selected_color:
            self._color_btn.setToolTip(
                f"Node colour: {self._selected_color}\n"
                "Left-click: palette  |  Right-click: full dialog  |  Ctrl+click: reset"
            )
        else:
            self._color_btn.setToolTip(
                "Node colour: default (gold)\n"
                "Left-click: palette  |  Right-click: full dialog"
            )

    def _on_color_btn_clicked(self, _checked=False):
        menu = QMenu(self)
        menu.setStyleSheet("""
            QMenu {
                background: #2a2a2a; border: 1px solid #3e3e42;
                border-radius: 6px; padding: 6px;
            }
            QMenu::item { padding: 0; margin: 0; }
        """)

        container = QWidget()
        grid_layout = QHBoxLayout(container)
        grid_layout.setContentsMargins(4, 4, 4, 4)
        grid_layout.setSpacing(5)

        def _make_swatch(color: str):
            btn = QPushButton()
            btn.setFixedSize(22, 22)
            btn.setToolTip(color)
            btn.setCursor(Qt.PointingHandCursor)
            is_selected = (color == self._selected_color)
            border = "2px solid #fff" if is_selected else "1px solid rgba(255,255,255,0.2)"
            btn.setStyleSheet(
                f"background:{color}; border:{border}; border-radius:3px;"
            )
            btn.clicked.connect(lambda _c=False, c=color: self._apply_color(c, menu))
            return btn

        for c in self._COLOR_PALETTE:
            grid_layout.addWidget(_make_swatch(c))

        # Reset button
        reset_btn = QPushButton("✕")
        reset_btn.setFixedSize(22, 22)
        reset_btn.setToolTip("Reset to default colour")
        reset_btn.setCursor(Qt.PointingHandCursor)
        reset_btn.setStyleSheet(
            "background:#2d2d2d; color:#888;"
            " border:1px solid rgba(255,255,255,0.15); border-radius:3px;"
            " font-size:10px;"
        )
        reset_btn.clicked.connect(lambda: self._apply_color("", menu))
        grid_layout.addWidget(reset_btn)

        action = QWidgetAction(menu)
        action.setDefaultWidget(container)
        menu.addAction(action)
        menu.exec(self._color_btn.mapToGlobal(self._color_btn.rect().bottomLeft()))

    def _on_color_full_dialog(self, _pos=None):
        initial = QColor(self._selected_color) if self._selected_color else QColor("#d4af37")
        color = QColorDialog.getColor(initial, self, "Choose Node Colour")
        if color.isValid():
            self._apply_color(color.name(), None)

    def _apply_color(self, hex_color: str, menu=None):
        if menu is not None:
            menu.close()
        self._selected_color = hex_color
        self._refresh_color_swatch()
        self._modified = True
        self._set_status("typing", "Modified")

    # ------------------------------------------------------------------
    # Snippet insertion
    # ------------------------------------------------------------------

    # ── Snippet catalogue ─────────────────────────────────────────────────
    # Each entry: (category_label, title, code)
    #   category_label  — shown as a disabled separator in the menu
    #   title           — the clickable menu item
    #   code            — inserted into the editor
    _SNIPPETS = [
        # ── CUSTOM NODE ──────────────────────────────────────────────────
        (
            "Custom Node",
            "Node template",
            """\
from ml_app import node, Slider, Toggle, Dropdown, FeatureSelect, TextInput, ColorPicker, SpinBox

@node(name="My Node", category="Custom", color="#3498db")
def my_node(
    df,
    # ── UI controls (uncomment what you need) ──────────────────
    # alpha:   Slider(min=0.0, max=1.0, default=0.5),
    # count:   SpinBox(min=1, max=100, default=10),
    # method:  Dropdown(options=["mean", "median", "mode"], default="mean"),
    # target:  FeatureSelect(),               # single column picker
    # cols:    FeatureSelect(multi=True),     # multi-column picker
    # enabled: Toggle(default=True),
    # label:   TextInput(default="value", placeholder="enter label…"),
    # color:   ColorPicker(default="#2ecc71"),
):
    \"\"\"Describe what this node does.\"\"\"

    # df  = input DataFrame from the upstream node
    # Modify and return df, or return a dict of named outputs:
    #   return {"df": df, "metrics": metrics_df}

    return df
""",
        ),

        # ── VISUALISATION ─────────────────────────────────────────────────
        (
            "Visualisation",
            "Visualisation node",
            """\
from ml_app import node, Dropdown, FeatureSelect

@node(name="EDA Charts", category="Visualisation", color="#8e44ad")
def eda_charts(
    df,
    x_col:     FeatureSelect(),
    y_col:     FeatureSelect(),
    group_col: FeatureSelect(),
):
    \"\"\"Emit exploratory charts to the Visualisation tab.\"\"\"

    # ── scatter ─────────────────────────────────────────────────
    scatter_plot(df, x=x_col, y=y_col, color_col=group_col, title="Scatter")

    # ── distribution ────────────────────────────────────────────
    histogram(df, column=x_col, bins=30, title=f"Distribution of {x_col}")
    box_plot(df, column=y_col, group_by=group_col, title=f"{y_col} by group")

    # ── correlation heatmap (numeric columns only) ───────────────
    heatmap(df, title="Correlation Heatmap")

    # ── category breakdown ───────────────────────────────────────
    counts = df.groupby(group_col)[y_col].sum().reset_index()
    bar_chart(counts, x=group_col, y=y_col, title=f"{y_col} by {group_col}")
    pie_chart(counts, labels_col=group_col, values_col=y_col, title="Share")

    return df   # pass-through so the node can be chained
""",
        ),

        # ── PREPROCESSING ─────────────────────────────────────────────────
        (
            "Preprocessing",
            "Preprocessing node",
            """\
from ml_app import node, Dropdown, FeatureSelect, Toggle, Slider
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder

@node(name="Custom Preprocessor", category="Preprocessing", color="#27ae60")
def custom_preprocessor(
    df,
    num_cols:      FeatureSelect(multi=True),   # numeric columns to scale
    cat_cols:      FeatureSelect(multi=True),   # categoricals to encode
    drop_outliers: Toggle(default=False),
    z_thresh:      Slider(min=1.0, max=5.0, default=3.0),
):
    \"\"\"Scale numeric columns, encode categoricals, optionally remove outliers.\"\"\"
    df = df.copy()

    # 1. Drop duplicate rows
    df = df.drop_duplicates()

    # 2. Z-score outlier removal on numeric cols
    if drop_outliers and num_cols:
        z = np.abs((df[num_cols] - df[num_cols].mean()) / df[num_cols].std())
        df = df[(z < z_thresh).all(axis=1)]

    # 3. Standard-scale numeric columns
    if num_cols:
        df[num_cols] = StandardScaler().fit_transform(df[num_cols])

    # 4. Label-encode categorical columns
    for col in (cat_cols or []):
        if col in df.columns:
            df[col] = LabelEncoder().fit_transform(df[col].astype(str))

    return df
""",
        ),

        # ── MACHINE LEARNING ──────────────────────────────────────────────
        (
            "Machine Learning",
            "ML trainer node",
            """\
from ml_app import node, Dropdown, FeatureSelect, SpinBox, Toggle
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, mean_squared_error

@node(name="Custom Trainer", category="ML", color="#e74c3c")
def custom_trainer(
    df,
    target:     FeatureSelect(),
    features:   FeatureSelect(multi=True),
    task:       Dropdown(options=["classification", "regression"], default="classification"),
    test_size:  Slider(min=0.1, max=0.5, default=0.2),
    save_as:    Toggle(default=False),
):
    \"\"\"Train a model, emit evaluation charts, optionally save to model store.\"\"\"
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

    X = df[features].select_dtypes(include="number")
    y = df[target]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42
    )

    if task == "classification":
        model = RandomForestClassifier(n_estimators=100, random_state=42)
        model.fit(X_train, y_train)
        preds  = model.predict(X_test)
        score  = accuracy_score(y_test, preds)
        metric = "accuracy"
    else:
        model = RandomForestRegressor(n_estimators=100, random_state=42)
        model.fit(X_train, y_train)
        preds  = model.predict(X_test)
        score  = mean_squared_error(y_test, preds, squared=False)  # RMSE
        metric = "RMSE"

    # ── emit feature importance chart ────────────────────────────
    imp_df = pd.DataFrame({"feature": X.columns, "importance": model.feature_importances_})
    imp_df = imp_df.sort_values("importance", ascending=False)
    bar_chart(imp_df, x="feature", y="importance", title="Feature Importance")

    # ── optionally save to model store ───────────────────────────
    if save_as:
        save_model(model, name=f"custom_{task}_model")

    # ── store score for downstream nodes ─────────────────────────
    set_variable(f"{metric}_score", round(score, 4))

    # Return predictions appended as a new column
    df = df.copy()
    df["prediction"] = model.predict(X)
    return df
""",
        ),

        # ── PIPELINE BUILDER ─────────────────────────────────────────────
        (
            "Pipeline Builder",
            "Pipeline builder template",
            """\
from ml_app import new_pipeline

p = new_pipeline("My Pipeline")

# p.add_node(type_name, x, y, **node_properties)
ds      = p.add_node("builtin_dataset", x=80,  y=180, builtin_dataset="iris")
imputer = p.add_node("impute_values",   x=320, y=180)
scaler  = p.add_node("scale_data",      x=560, y=180)
clf     = p.add_node("random_forest",   x=800, y=180)

# p.connect(source_handle, output_port, target_handle, input_port)
p.connect(ds,      "dataframe", imputer, "df")
p.connect(imputer, "df",        scaler,  "df")
p.connect(scaler,  "df",        clf,     "df")

p.submit()   # press ▶ Run to create the tab
""",
        ),
    ]

    def _on_snippets_clicked(self):
        menu = QMenu(self)
        menu.setStyleSheet("""
            QMenu {
                background: #252526; border: 1px solid #3e3e42;
                border-radius: 4px; padding: 4px;
                font-size: 12px; color: #d4d4d4;
            }
            QMenu::item { padding: 5px 18px; border-radius: 3px; }
            QMenu::item:selected { background: #094771; color: #fff; }
            QMenu::item:disabled { color: #666; padding: 3px 10px; font-size: 10px;
                                   letter-spacing: 0.5px; text-transform: uppercase; }
            QMenu::separator { height: 1px; background: #3e3e42; margin: 3px 8px; }
        """)

        current_category = None
        for category, title, code in self._SNIPPETS:
            if category != current_category:
                if current_category is not None:   # add separator between groups
                    menu.addSeparator()
                # Category header (disabled / greyed label)
                header = menu.addAction(f"  {category}")
                header.setEnabled(False)
                current_category = category

            act = menu.addAction(f"    {title}")
            act.setData(code)

        chosen = menu.exec(self._snippet_btn.mapToGlobal(
            self._snippet_btn.rect().bottomLeft()
        ))
        if chosen and chosen.data():
            self._insert_snippet(chosen.data())

    def _insert_snippet(self, code: str):
        cursor = self._editor.textCursor()
        cursor.insertText(code)
        self._editor.setTextCursor(cursor)
        self._editor.setFocus()

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _show_output(self) -> None:
        self._console_panel.set_expanded(True)
        available = max(320, self._splitter.height())
        self._splitter.setSizes([max(220, available - 170), 170])

    def _set_status(self, kind: str, text: str):
        self._status_kind = kind
        self._status_text = text
        colors = self._theme_colors
        status_colors = {
            "ok": colors.status_success,
            "error": colors.status_error,
            "parsing": colors.status_running,
            "typing": colors.text_secondary,
            "idle": colors.text_disabled,
        }
        color = status_colors.get(kind, colors.text_disabled)
        self._status_label.setStyleSheet(
            f"QLabel {{ background:transparent; color:{color}; border:none;"
            f" font-size:11px; font-weight:600; padding:0 2px 0 12px; }}"
        )
        self._status_label.setText(text)

    @staticmethod
    def _default_template() -> str:
        return """\
from ml_app import node, Slider, Toggle, Dropdown, FeatureSelect, TextInput
from ml_app import ColorPicker, SpinBox  # new UI controls
# from ml_app import new_pipeline        # uncomment to build a pipeline programmatically

@node(name="My Node", category="Custom")
def my_node(
    df,
    # Add UI controls as type annotations, e.g.:
    # factor: Slider(min=0.1, max=10.0, default=1.0),
    # method: Dropdown(options=["a", "b"], default="a"),
    # target: FeatureSelect(),
    # n:      SpinBox(min=1, max=100, default=10),
    # color:  ColorPicker(default="#3498db"),
):
    \"\"\"Describe what this node does.\"\"\"
    # df is the input DataFrame from the connected upstream node.
    # Call bar_chart(), heatmap(), scatter_plot(), etc. to emit charts.
    # Return a modified DataFrame, a dict of named outputs, or any value.
    return df
"""

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def set_node_instance(self, instance: "NodeInstance"):
        """Attach or re-attach a node instance (used when tab is re-opened)."""
        self._node_instance = instance
        self._color_btn.setVisible(True)
        self._context_label.setText("Custom node")
        self._context_label.setToolTip(instance.node_id)

    def node_id(self) -> Optional[str]:
        """Return the linked node id, or None for standalone tabs."""
        return self._node_instance.node_id if self._node_instance else None
