from __future__ import annotations

import sys
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QFont, QSyntaxHighlighter, QTextCharFormat, QColor, QFontDatabase, QAction, QKeySequence
from PySide6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QTextEdit, 
    QPushButton, QLabel, QComboBox, QMessageBox, 
    QApplication, QWidget, QFileDialog
)

class PythonHighlighter(QSyntaxHighlighter):
    """Simple Python syntax highlighter."""
    def __init__(self, document):
        super().__init__(document)
        self.highlighting_rules = []

        # Keywords
        keyword_format = QTextCharFormat()
        keyword_format.setForeground(QColor("#569cd6"))  # Blue
        keyword_format.setFontWeight(QFont.Bold)
        keywords = [
            "and", "as", "assert", "break", "class", "continue", "def",
            "del", "elif", "else", "except", "False", "finally", "for",
            "from", "global", "if", "import", "in", "is", "lambda", "None",
            "nonlocal", "not", "or", "pass", "raise", "return", "True",
            "try", "while", "with", "yield"
        ]
        for keyword in keywords:
            pattern = f"\\b{keyword}\\b"
            self.highlighting_rules.append((pattern, keyword_format))

        # Strings (single and double quotes)
        string_format = QTextCharFormat()
        string_format.setForeground(QColor("#ce9178"))  # Orange/Red
        self.highlighting_rules.append(("\".*\"", string_format))
        self.highlighting_rules.append(("'.*'", string_format))
        
        # Comments
        comment_format = QTextCharFormat()
        comment_format.setForeground(QColor("#6a9955"))  # Green
        self.highlighting_rules.append(("#[^\n]*", comment_format))
        
        # Numbers
        number_format = QTextCharFormat()
        number_format.setForeground(QColor("#b5cea8"))  # Light Green
        self.highlighting_rules.append(("\\b[0-9]+\\b", number_format))

        # Builtin / expression functions (math + row-wise) - distinct color
        func_format = QTextCharFormat()
        func_format.setForeground(QColor("#4ec9b0"))  # Teal
        expression_functions = [
            "abs", "round", "min", "max", "sum", "pow", "int", "float", "str", "bool", "len",
            "floor", "ceil", "step", "sqrt", "log", "log10", "exp", "sin", "cos", "tan",
            "cumulative_avg", "cumulative_sum", "row_number",
        ]
        for fn in expression_functions:
            self.highlighting_rules.append((f"\\b{fn}\\b", func_format))

    def highlightBlock(self, text):
        import re
        for pattern, format in self.highlighting_rules:
            expression = re.compile(pattern)
            for match in expression.finditer(text):
                self.setFormat(match.start(), match.end() - match.start(), format)

class CodeEditorDialog(QDialog):
    """Dialog for editing Python code for the custom node."""
    
    def __init__(self, initial_code: str = "", parent=None):
        super().__init__(parent)
        self.setWindowTitle("Python Code Editor")
        self.resize(800, 600)
        
        layout = QVBoxLayout(self)
        
        # Toolbar
        toolbar = QHBoxLayout()
        
        help_label = QLabel("Available variables: df (DataFrame), inputs (dict), result (set this to return)")
        help_label.setStyleSheet("color: #888888; font-style: italic;")
        toolbar.addWidget(help_label)
        
        toolbar.addStretch()
        
        # Font size
        font_combo = QComboBox()
        font_combo.addItems(["10", "11", "12", "14", "16", "18"])
        font_combo.setCurrentText("12")
        font_combo.currentTextChanged.connect(self._change_font_size)
        toolbar.addWidget(QLabel("Font Size:"))
        toolbar.addWidget(font_combo)
        
        layout.addLayout(toolbar)
        
        # Editor
        self.editor = QTextEdit()
        # Set monospaced font
        font = QFontDatabase.systemFont(QFontDatabase.FixedFont)
        font.setPointSize(12)
        self.editor.setFont(font)
        self.editor.setTabStopDistance(20)  # 4 spaces approx
        
        # Set dark theme for editor
        self.editor.setStyleSheet("""
            QTextEdit {
                background-color: #1e1e1e;
                color: #d4d4d4;
                border: 1px solid #3e3e42;
                border-radius: 4px;
                padding: 4px;
            }
        """)
        
        self.editor.setText(initial_code)
        
        # Syntax highlighter
        self.highlighter = PythonHighlighter(self.editor.document())
        
        layout.addWidget(self.editor)
        
        # Buttons
        buttons = QHBoxLayout()
        
        load_btn = QPushButton("Load from File...")
        load_btn.clicked.connect(self._load_from_file)
        buttons.addWidget(load_btn)
        
        save_file_btn = QPushButton("Save to File...")
        save_file_btn.clicked.connect(self._save_to_file)
        buttons.addWidget(save_file_btn)
        
        buttons.addStretch()
        
        cancel_btn = QPushButton("Cancel")
        cancel_btn.clicked.connect(self.reject)
        buttons.addWidget(cancel_btn)
        
        save_btn = QPushButton("Save & Close")
        save_btn.setStyleSheet("""
            QPushButton {
                background-color: #007acc;
                color: white;
                font-weight: bold;
                padding: 6px 12px;
                border-radius: 4px;
            }
            QPushButton:hover {
                background-color: #0098ff;
            }
        """)
        save_btn.clicked.connect(self.accept)
        buttons.addWidget(save_btn)
        
        layout.addLayout(buttons)
        
    def get_code(self) -> str:
        return self.editor.toPlainText()
        
    def _change_font_size(self, size_str: str):
        font = self.editor.font()
        font.setPointSize(int(size_str))
        self.editor.setFont(font)

    def _load_from_file(self):
        filename, _ = QFileDialog.getOpenFileName(
            self, "Open Python File", "", "Python Files (*.py);;All Files (*)"
        )
        if filename:
            try:
                with open(filename, 'r', encoding='utf-8') as f:
                    self.editor.setText(f.read())
            except Exception as e:
                QMessageBox.critical(self, "Error", f"Could not load file: {str(e)}")

    def _save_to_file(self):
        filename, _ = QFileDialog.getSaveFileName(
            self, "Save Python File", "", "Python Files (*.py);;All Files (*)"
        )
        if filename:
            try:
                with open(filename, 'w', encoding='utf-8') as f:
                    f.write(self.editor.toPlainText())
            except Exception as e:
                QMessageBox.critical(self, "Error", f"Could not save file: {str(e)}")
