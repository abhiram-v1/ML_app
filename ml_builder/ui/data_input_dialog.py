from __future__ import annotations

import json
import pprint
from typing import Any

from PySide6.QtCore import QRect, QSize, Qt, QRegularExpression
from PySide6.QtGui import (
    QColor,
    QFontDatabase,
    QKeySequence,
    QPainter,
    QShortcut,
    QSyntaxHighlighter,
    QTextCharFormat,
    QTextFormat,
)
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from ..core.data_input import describe_data_value, parse_data_literal


class _LiteralHighlighter(QSyntaxHighlighter):
    """Small JSON/Python-literal highlighter with no executable language features."""

    def __init__(self, document, input_format: str) -> None:
        super().__init__(document)
        self._rules: list[tuple[QRegularExpression, QTextCharFormat]] = []

        def add(pattern: str, color: str, *, bold: bool = False) -> None:
            text_format = QTextCharFormat()
            text_format.setForeground(QColor(color))
            if bold:
                text_format.setFontWeight(700)
            self._rules.append((QRegularExpression(pattern), text_format))

        string_pattern = r'"(?:\\.|[^"\\])*"'
        if input_format == "json":
            add(r'"(?:\\.|[^"\\])*"(?=\s*:)', "#76c7d8")
            add(string_pattern, "#d9a078")
            add(r"\b(?:true|false|null)\b", "#c394d8", bold=True)
        else:
            add(string_pattern, "#d9a078")
            add(r"'(?:\\.|[^'\\])*'", "#d9a078")
            add(r"\b(?:True|False|None)\b", "#c394d8", bold=True)
        add(r"(?<![\w.])-?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?\b", "#a9cf8f")

    def highlightBlock(self, text: str) -> None:  # noqa: N802 - Qt override
        for expression, text_format in self._rules:
            matches = expression.globalMatch(text)
            while matches.hasNext():
                match = matches.next()
                self.setFormat(match.capturedStart(), match.capturedLength(), text_format)


class _LineNumberArea(QWidget):
    def __init__(self, editor: "LiteralCodeEditor") -> None:
        super().__init__(editor)
        self.editor = editor

    def sizeHint(self) -> QSize:  # noqa: N802 - Qt override
        return QSize(self.editor.line_number_area_width(), 0)

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt override
        self.editor.paint_line_numbers(event)


class LiteralCodeEditor(QPlainTextEdit):
    """A focused literal editor with a gutter and current-line feedback."""

    def __init__(self, input_format: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.line_number_area = _LineNumberArea(self)
        self.blockCountChanged.connect(self._update_line_number_area_width)
        self.updateRequest.connect(self._update_line_number_area)
        self.cursorPositionChanged.connect(self._highlight_current_line)
        self._update_line_number_area_width()
        self._highlight_current_line()
        self.highlighter = _LiteralHighlighter(self.document(), input_format)

    def line_number_area_width(self) -> int:
        digits = max(2, len(str(max(1, self.blockCount()))))
        return 14 + self.fontMetrics().horizontalAdvance("9") * digits

    def _update_line_number_area_width(self, _count: int = 0) -> None:
        self.setViewportMargins(self.line_number_area_width(), 0, 0, 0)

    def _update_line_number_area(self, rect: QRect, dy: int) -> None:
        if dy:
            self.line_number_area.scroll(0, dy)
        else:
            self.line_number_area.update(0, rect.y(), self.line_number_area.width(), rect.height())
        if rect.contains(self.viewport().rect()):
            self._update_line_number_area_width()

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt override
        super().resizeEvent(event)
        contents = self.contentsRect()
        self.line_number_area.setGeometry(
            QRect(contents.left(), contents.top(), self.line_number_area_width(), contents.height())
        )

    def paint_line_numbers(self, event) -> None:
        painter = QPainter(self.line_number_area)
        painter.fillRect(event.rect(), QColor("#1c1f21"))
        painter.setPen(QColor("#353b3e"))
        painter.drawLine(self.line_number_area.width() - 1, 0, self.line_number_area.width() - 1, self.height())

        block = self.firstVisibleBlock()
        block_number = block.blockNumber()
        top = int(self.blockBoundingGeometry(block).translated(self.contentOffset()).top())
        bottom = top + int(self.blockBoundingRect(block).height())
        while block.isValid() and top <= event.rect().bottom():
            if block.isVisible() and bottom >= event.rect().top():
                painter.setPen(QColor("#6f777b"))
                painter.drawText(
                    0,
                    top,
                    self.line_number_area.width() - 8,
                    self.fontMetrics().height(),
                    Qt.AlignRight,
                    str(block_number + 1),
                )
            block = block.next()
            top = bottom
            bottom = top + int(self.blockBoundingRect(block).height())
            block_number += 1

    def _highlight_current_line(self) -> None:
        selection = QTextEdit.ExtraSelection()
        selection.format.setBackground(QColor("#22292b"))
        selection.format.setProperty(QTextFormat.FullWidthSelection, True)
        selection.cursor = self.textCursor()
        selection.cursor.clearSelection()
        self.setExtraSelections([selection])


class DataInputDialog(QDialog):
    """Focused editor for safe JSON and Python-literal values."""

    def __init__(self, input_format: str, content: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.input_format = (input_format or "json").lower()
        self._parsed_value: Any = None
        self.setWindowTitle("Enter Data")
        self.resize(760, 560)
        self.setMinimumSize(560, 400)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 16, 18, 16)
        layout.setSpacing(10)

        toolbar = QHBoxLayout()
        toolbar.setSpacing(8)
        heading = QLabel("input.json" if self.input_format == "json" else "input.py")
        heading.setObjectName("dataInputHeading")
        toolbar.addWidget(heading)
        language = QLabel("JSON" if self.input_format == "json" else "PYTHON LITERAL")
        language.setObjectName("dataInputLanguage")
        toolbar.addWidget(language)
        toolbar.addStretch()
        self.format_button = QPushButton("Format document")
        self.format_button.clicked.connect(self._format_content)
        toolbar.addWidget(self.format_button)
        layout.addLayout(toolbar)

        hint_text = (
            "Enter an object, array, scalar, or table-shaped list of objects."
            if self.input_format == "json"
            else "Enter inert Python literals only: dictionaries, lists, tuples, sets, scalars, or None."
        )
        hint = QLabel(hint_text)
        hint.setWordWrap(True)
        hint.setObjectName("dataInputHint")
        layout.addWidget(hint)

        self.editor = LiteralCodeEditor(self.input_format)
        self.editor.setLineWrapMode(QPlainTextEdit.NoWrap)
        editor_font = QFontDatabase.systemFont(QFontDatabase.FixedFont)
        editor_font.setPointSize(11)
        self.editor.setFont(editor_font)
        self.editor.setTabStopDistance(self.editor.fontMetrics().horizontalAdvance(" ") * 4)
        self.editor.setPlainText(content or ("{}" if self.input_format == "json" else "{}"))
        self.editor.textChanged.connect(self._validate)
        self.editor.cursorPositionChanged.connect(self._update_cursor_position)
        layout.addWidget(self.editor, 1)

        footer = QHBoxLayout()
        self.status_label = QLabel()
        self.status_label.setObjectName("dataInputStatus")
        footer.addWidget(self.status_label, 1)
        self.position_label = QLabel()
        self.position_label.setObjectName("dataInputPosition")
        footer.addWidget(self.position_label)
        layout.addLayout(footer)

        self.buttons = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        layout.addWidget(self.buttons)

        self._save_shortcut = QShortcut(QKeySequence.Save, self)
        self._save_shortcut.activated.connect(self._accept_if_valid)
        self._save_and_close_shortcut = QShortcut(QKeySequence("Ctrl+Return"), self)
        self._save_and_close_shortcut.activated.connect(self._accept_if_valid)

        self.setStyleSheet(
            """
            QDialog { background: #202223; color: #e7e7e7; }
            QLabel#dataInputHeading { color: #e8ecee; font-size: 13px; font-weight: 600; }
            QLabel#dataInputLanguage {
                color: #82cabf;
                background: #25302f;
                border: 1px solid #354a47;
                border-radius: 3px;
                font-size: 9px;
                font-weight: 600;
                padding: 3px 7px;
            }
            QLabel#dataInputHint { color: #9da3a6; font-size: 11px; }
            QLabel#dataInputStatus, QLabel#dataInputPosition { color: #8e969a; font-size: 10px; }
            QPlainTextEdit {
                background: #17191a;
                color: #e8e8e8;
                border: 1px solid #3b4042;
                border-radius: 5px;
                padding: 7px 8px;
                selection-background-color: #176fa6;
            }
            QPlainTextEdit:focus { border-color: #42c7b5; }
            QPushButton {
                background: #2c3032;
                color: #ededed;
                border: 1px solid #41484b;
                border-radius: 4px;
                padding: 7px 14px;
            }
            QPushButton:hover { background: #353a3c; border-color: #42c7b5; }
            QPushButton:disabled { color: #707577; background: #252829; }
            """
        )
        save_button = self.buttons.button(QDialogButtonBox.Save)
        save_button.setText("Save data")
        save_button.setToolTip("Save data (Ctrl+S)")
        self._update_cursor_position()
        self._validate()

    def content(self) -> str:
        return self.editor.toPlainText()

    def parsed_value(self) -> Any:
        return self._parsed_value

    def _validate(self) -> None:
        save_button = self.buttons.button(QDialogButtonBox.Save)
        try:
            self._parsed_value = parse_data_literal(self.content(), self.input_format)
        except ValueError as exc:
            self.status_label.setText(str(exc))
            self.status_label.setStyleSheet("color: #ef767a;")
            save_button.setEnabled(False)
            self.format_button.setEnabled(False)
            return
        self.status_label.setText(f"Valid · {describe_data_value(self._parsed_value)}")
        self.status_label.setStyleSheet("color: #64d8c7;")
        save_button.setEnabled(True)
        self.format_button.setEnabled(True)

    def _format_content(self) -> None:
        if self._parsed_value is None:
            return
        if self.input_format == "json":
            formatted = json.dumps(self._parsed_value, indent=2, ensure_ascii=False)
        else:
            formatted = pprint.pformat(self._parsed_value, width=100, sort_dicts=False)
        self.editor.setPlainText(formatted)

    def _update_cursor_position(self) -> None:
        cursor = self.editor.textCursor()
        self.position_label.setText(
            f"Ln {cursor.blockNumber() + 1}, Col {cursor.positionInBlock() + 1}"
        )

    def _accept_if_valid(self) -> None:
        if self.buttons.button(QDialogButtonBox.Save).isEnabled():
            self.accept()
