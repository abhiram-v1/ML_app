from __future__ import annotations

from pathlib import Path
from typing import Optional, Any

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QIcon, QAction
from PySide6.QtWidgets import (
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QTabWidget,
    QListWidget,
    QListWidgetItem,
    QGroupBox,
    QPushButton,
    QScrollArea,
    QFrame,
    QMenu,
    QAbstractItemView,
    QMessageBox,
)

from ..core.dataset_manager import DatasetManager
from ..core.model_store import ModelStore


class ArchivedDatasetPanel(QWidget):
    """Panel for displaying and managing archived datasets."""
    
    dataset_restored = Signal(str)  # Emit when dataset is restored
    dataset_deleted = Signal(str)   # Emit when dataset is permanently deleted

    def __init__(self, dataset_manager: DatasetManager) -> None:
        super().__init__()
        self.dataset_manager = dataset_manager
        
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        
        # Scroll area setup
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        
        content_widget = QWidget()
        content_layout = QVBoxLayout(content_widget)
        content_layout.setContentsMargins(8, 8, 8, 8)
        content_layout.setSpacing(12)
        
        # List Widget
        group_box = QGroupBox("Archived Datasets")
        group_layout = QVBoxLayout()
        group_layout.setContentsMargins(8, 20, 8, 8)
        
        self.list_widget = QListWidget()
        self.list_widget.setSelectionMode(QAbstractItemView.SingleSelection)
        self.list_widget.setContextMenuPolicy(Qt.CustomContextMenu)
        self.list_widget.customContextMenuRequested.connect(self._show_context_menu)
        
        group_layout.addWidget(self.list_widget)
        
        # Control buttons (Restore, Delete)
        controls = QHBoxLayout()
        
        restore_btn = QPushButton("Restore Selected")
        restore_btn.clicked.connect(self._restore_selected)
        controls.addWidget(restore_btn)
        
        delete_btn = QPushButton("Delete Permanently")
        delete_btn.setStyleSheet("background-color: #8b0000; color: white;")
        delete_btn.clicked.connect(self._delete_selected)
        controls.addWidget(delete_btn)
        
        controls.addStretch()
        refresh_btn = QPushButton("Refresh")
        refresh_btn.clicked.connect(self.refresh_list)
        controls.addWidget(refresh_btn)
        
        group_layout.addLayout(controls)
        group_box.setLayout(group_layout)
        
        content_layout.addWidget(group_box)
        content_layout.addStretch()
        
        scroll.setWidget(content_widget)
        layout.addWidget(scroll)
        
        self.refresh_list()

    def refresh_list(self) -> None:
        """Refresh the list of archived datasets."""
        self.list_widget.clear()
        dataset_icon_path = Path(__file__).parents[1] / "ui" / "icons" / "datasets.svg"
        dataset_icon = QIcon(str(dataset_icon_path)) if dataset_icon_path.exists() else QIcon()
        
        datasets = self.dataset_manager.list_archived_datasets()
        
        if not datasets:
            # Show empty message or just leave empty
            pass
            
        for ref in datasets:
            suffix = f" · {ref.intent_label}" if getattr(ref, "intent_label", None) else ""
            item = QListWidgetItem(f"{ref.name}{suffix} ({ref.shape_text})")
            item.setIcon(dataset_icon)
            item.setData(Qt.UserRole, ref.dataset_id)
            item.setToolTip(f"Source: {ref.source_path}")
            self.list_widget.addItem(item)

    def _show_context_menu(self, position) -> None:
        item = self.list_widget.itemAt(position)
        if not item:
            return
            
        menu = QMenu()
        restore_action = menu.addAction("Restore")
        delete_action = menu.addAction("Delete Permanently")
        
        action = menu.exec(self.list_widget.mapToGlobal(position))
        
        if action == restore_action:
            self._restore_selected()
        elif action == delete_action:
            self._delete_selected()

    def _restore_selected(self) -> None:
        item = self.list_widget.currentItem()
        if not item:
            return
        dataset_id = item.data(Qt.UserRole)
        if dataset_id:
            try:
                self.dataset_manager.restore_dataset(dataset_id)
                self.dataset_restored.emit(dataset_id)
                self.refresh_list()
            except Exception as e:
                QMessageBox.critical(self, "Error", f"Failed to restore dataset: {e}")

    def _delete_selected(self) -> None:
        item = self.list_widget.currentItem()
        if not item:
            return
        dataset_id = item.data(Qt.UserRole)
        dataset_name = item.text()
        
        reply = QMessageBox.question(
            self,
            "Permanent Delete",
            f"Are you sure you want to PERMANENTLY delete '{dataset_name}' from archives?\nThis cannot be undone.",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No
        )
        
        if reply == QMessageBox.Yes:
            try:
                self.dataset_manager.remove_dataset(dataset_id)
                self.dataset_deleted.emit(dataset_id)
                self.refresh_list()
            except Exception as e:
                QMessageBox.critical(self, "Error", f"Failed to delete dataset: {e}")


class ArchivedModelPanel(QWidget):
    """Panel for displaying and managing archived models."""
    
    model_restored = Signal(str)
    model_deleted = Signal(str)

    def __init__(self, model_store: ModelStore) -> None:
        super().__init__()
        self.model_store = model_store
        
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        
        # Scroll area setup
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        
        content_widget = QWidget()
        content_layout = QVBoxLayout(content_widget)
        content_layout.setContentsMargins(8, 8, 8, 8)
        content_layout.setSpacing(12)
        
        # List Widget
        group_box = QGroupBox("Archived Models")
        group_layout = QVBoxLayout()
        group_layout.setContentsMargins(8, 20, 8, 8)
        
        self.list_widget = QListWidget()
        self.list_widget.setSelectionMode(QAbstractItemView.SingleSelection)
        self.list_widget.setContextMenuPolicy(Qt.CustomContextMenu)
        self.list_widget.customContextMenuRequested.connect(self._show_context_menu)
        
        group_layout.addWidget(self.list_widget)
        
        # Control buttons
        controls = QHBoxLayout()
        
        restore_btn = QPushButton("Restore Selected")
        restore_btn.clicked.connect(self._restore_selected)
        controls.addWidget(restore_btn)
        
        delete_btn = QPushButton("Delete Permanently")
        delete_btn.setStyleSheet("background-color: #8b0000; color: white;")
        delete_btn.clicked.connect(self._delete_selected)
        controls.addWidget(delete_btn)
        
        controls.addStretch()
        refresh_btn = QPushButton("Refresh")
        refresh_btn.clicked.connect(self.refresh_list)
        controls.addWidget(refresh_btn)
        
        group_layout.addLayout(controls)
        group_box.setLayout(group_layout)
        
        content_layout.addWidget(group_box)
        content_layout.addStretch()
        
        scroll.setWidget(content_widget)
        layout.addWidget(scroll)
        
        self.refresh_list()

    def refresh_list(self) -> None:
        """Refresh the list of archived models."""
        self.list_widget.clear()
        try:
            model_icon_path = Path(__file__).parents[1] / "ui" / "icons" / "models.svg"
            model_icon = QIcon(str(model_icon_path)) if model_icon_path.exists() else QIcon()
            
            models = self.model_store.list_archived_models()
            for meta in models:
                ptype = meta.problem_type.capitalize() if meta.problem_type else "Unknown"
                display = f"{meta.model_id} · {meta.algorithm} [{ptype}]"
                item = QListWidgetItem(display)
                item.setIcon(model_icon)
                item.setData(Qt.UserRole, meta.model_id)
                item.setToolTip(f"{meta.name}\nType: {ptype}")
                self.list_widget.addItem(item)
        except Exception:
            pass

    def _show_context_menu(self, position) -> None:
        item = self.list_widget.itemAt(position)
        if not item:
            return
            
        menu = QMenu()
        restore_action = menu.addAction("Restore")
        delete_action = menu.addAction("Delete Permanently")
        
        action = menu.exec(self.list_widget.mapToGlobal(position))
        
        if action == restore_action:
            self._restore_selected()
        elif action == delete_action:
            self._delete_selected()

    def _restore_selected(self) -> None:
        item = self.list_widget.currentItem()
        if not item:
            return
        model_id = item.data(Qt.UserRole)
        if model_id:
            try:
                self.model_store.restore_model(model_id)
                self.model_restored.emit(model_id)
                self.refresh_list()
            except Exception as e:
                QMessageBox.critical(self, "Error", f"Failed to restore model: {e}")

    def _delete_selected(self) -> None:
        item = self.list_widget.currentItem()
        if not item:
            return
        model_id = item.data(Qt.UserRole)
        model_name = item.text()
        
        reply = QMessageBox.question(
            self,
            "Permanent Delete",
            f"Are you sure you want to PERMANENTLY delete '{model_name}'?\nThis cannot be undone.",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No
        )
        
        if reply == QMessageBox.Yes:
            try:
                self.model_store.delete_model(model_id)
                self.model_deleted.emit(model_id)
                self.refresh_list()
            except Exception as e:
                QMessageBox.critical(self, "Error", f"Failed to delete model: {e}")


class ArchivedItemsPanel(QWidget):
    """Main panel aggregating archived Datasets and Models tabs."""
    
    def __init__(self, dataset_manager: DatasetManager, model_store: ModelStore, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.dataset_manager = dataset_manager
        self.model_store = model_store
        
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        
        self.tab_widget = QTabWidget()
        
        # Datasets Tab
        self.datasets_panel = ArchivedDatasetPanel(self.dataset_manager)
        self.tab_widget.addTab(self.datasets_panel, "Datasets")
        
        # Models Tab
        self.models_panel = ArchivedModelPanel(self.model_store)
        self.tab_widget.addTab(self.models_panel, "Models")
        
        layout.addWidget(self.tab_widget)
    
    def refresh_all(self):
        """Refresh all lists."""
        self.datasets_panel.refresh_list()
        self.models_panel.refresh_list()
        
    def show_datasets_tab(self):
        """Switch to datasets tab and refresh."""
        self.tab_widget.setCurrentIndex(0)
        self.datasets_panel.refresh_list()
        
    def show_models_tab(self):
        """Switch to models tab and refresh."""
        self.tab_widget.setCurrentIndex(1)
        self.models_panel.refresh_list()
