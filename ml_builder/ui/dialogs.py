from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Iterable, List, Optional, Tuple

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)


def select_dataset_file(parent: QWidget) -> Path | None:
    filters: Iterable[Tuple[str, str]] = [
        ("CSV Files (*.csv)", "*.csv"),
        ("Excel Files (*.xls *.xlsx)", "*.xls *.xlsx"),
        ("JSON Files (*.json)", "*.json"),
    ]
    filter_str = ";;".join(label for label, _ in filters)
    path, _ = QFileDialog.getOpenFileName(parent, "Import Dataset", "", filter_str)
    if not path:
        return None
    return Path(path)


def select_model_file(parent: QWidget) -> Path | None:
    """
    Open a file dialog to select a model file for import.
    
    Supported formats:
    - Scikit-learn: .pkl, .joblib
    - Keras/TensorFlow: .h5, .keras
    - ONNX: .onnx
    - PyTorch: .pt, .pth
    
    Returns:
        Path to selected file, or None if cancelled
    """
    filters: Iterable[Tuple[str, str]] = [
        ("All Model Files", "*.pkl *.joblib *.h5 *.keras *.onnx *.pt *.pth"),
        ("Scikit-learn Models (*.pkl *.joblib)", "*.pkl *.joblib"),
        ("Keras Models (*.h5 *.keras)", "*.h5 *.keras"),
        ("ONNX Models (*.onnx)", "*.onnx"),
        ("PyTorch Models (*.pt *.pth)", "*.pt *.pth"),
    ]
    filter_str = ";;".join(label for label, _ in filters)
    path, _ = QFileDialog.getOpenFileName(parent, "Import Model", "", filter_str)
    if not path:
        return None
    return Path(path)


class ArchivedItemsDialog(QDialog):
    """Dialog to manage archived items (restore or delete permanently)."""

    def __init__(
        self,
        title: str,
        items: List[Any],
        item_label_func: Callable[[Any], str],
        item_id_func: Callable[[Any], str],
        on_restore: Callable[[str], None],
        on_delete: Callable[[str], None],
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(title)
        self.resize(500, 400)
        self._items = items
        self._item_label_func = item_label_func
        self._item_id_func = item_id_func
        self._on_restore = on_restore
        self._on_delete = on_delete

        layout = QVBoxLayout(self)
        
        # Info label
        layout.addWidget(QLabel("Archived Items:"))

        # List widget
        self.list_widget = QListWidget()
        self.list_widget.setSelectionMode(QListWidget.SingleSelection)
        self._populate_list()
        layout.addWidget(self.list_widget)

        # Buttons
        btn_layout = QHBoxLayout()
        
        self.restore_btn = QPushButton("Restore")
        self.restore_btn.clicked.connect(self._handle_restore)
        self.restore_btn.setEnabled(False)
        btn_layout.addWidget(self.restore_btn)
        
        self.delete_btn = QPushButton("Delete Permanently")
        self.delete_btn.setStyleSheet("""
            QPushButton {
                background-color: #dc3545;
                color: white;
                border: none;
                border-radius: 4px;
                padding: 6px 12px;
            }
            QPushButton:hover {
                background-color: #c82333;
            }
        """)
        self.delete_btn.clicked.connect(self._handle_delete)
        self.delete_btn.setEnabled(False)
        btn_layout.addWidget(self.delete_btn)
        
        btn_layout.addStretch()
        
        close_btn = QPushButton("Close")
        close_btn.clicked.connect(self.accept)
        btn_layout.addWidget(close_btn)
        
        layout.addLayout(btn_layout)
        
        # Connect selection
        self.list_widget.itemSelectionChanged.connect(self._update_buttons)

    def _populate_list(self) -> None:
        self.list_widget.clear()
        for item in self._items:
            label = self._item_label_func(item)
            list_item = QListWidgetItem(label)
            list_item.setData(Qt.UserRole, self._item_id_func(item))
            self.list_widget.addItem(list_item)
        
        if not self._items:
            empty = QListWidgetItem("(No archived items)")
            empty.setFlags(Qt.NoItemFlags)
            self.list_widget.addItem(empty)
        
        self._update_buttons()

    def _update_buttons(self) -> None:
        has_selection = bool(self.list_widget.selectedItems())
        self.restore_btn.setEnabled(has_selection)
        self.delete_btn.setEnabled(has_selection)

    def _handle_restore(self) -> None:
        item = self.list_widget.currentItem()
        if not item:
            return
        
        item_id = item.data(Qt.UserRole)
        self._on_restore(item_id)
        
        # Remove from local list logic needs to refresh data from caller or just remove item?
        # Simpler: remove from list widget and internal list
        self.list_widget.takeItem(self.list_widget.row(item))
        self._items = [x for x in self._items if self._item_id_func(x) != item_id]
        self._populate_list() # Re-populate to check empty state or refresh labels
        
        QMessageBox.information(self, "Restored", "Item restored successfully.")

    def _handle_delete(self) -> None:
        item = self.list_widget.currentItem()
        if not item:
            return
            
        item_id = item.data(Qt.UserRole)
        label = item.text()
        
        reply = QMessageBox.question(
            self,
            "Delete Permanently",
            f"Are you sure you want to permanently delete '{label}'?\n\nThis cannot be undone.",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No
        )
        
        if reply == QMessageBox.Yes:
            self._on_delete(item_id)
            self.list_widget.takeItem(self.list_widget.row(item))
            self._items = [x for x in self._items if self._item_id_func(x) != item_id]
            self._populate_list()


