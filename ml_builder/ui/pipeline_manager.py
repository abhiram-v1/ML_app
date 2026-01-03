from __future__ import annotations

from typing import List, Optional, Any, Dict
from PySide6.QtWidgets import QWidget, QVBoxLayout, QTabWidget, QToolButton, QMessageBox
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QIcon

from .pipeline_tab import PipelineTab
from ..core.nodes import NodeRegistry
from ..core.dataset_manager import DatasetManager
from ..core.model_store import ModelStore

class PipelineManagerWidget(QWidget):
    """
    Manages multiple PipelineTabs.
    """
    
    # Signals
    tab_changed = Signal(int)
    tab_added = Signal(PipelineTab)
    
    def __init__(
        self,
        registry: NodeRegistry,
        dataset_manager: DatasetManager,
        model_store: ModelStore,
        data_inspector: Any, # Passed from MainWindow
        parent: Optional[QWidget] = None
    ):
        super().__init__(parent)
        
        self.registry = registry
        self.dataset_manager = dataset_manager
        self.model_store = model_store
        self.data_inspector = data_inspector
        
        self.layout = QVBoxLayout(self)
        self.layout.setContentsMargins(0, 0, 0, 0)
        self.layout.setSpacing(0)
        
        self.tabs = QTabWidget()
        self.tabs.setTabsClosable(True)
        self.tabs.setMovable(True)
        self.tabs.tabCloseRequested.connect(self._close_tab)
        self.tabs.currentChanged.connect(self._on_tab_changed)
        
        # Add "New Tab" button to corner
        new_tab_btn = QToolButton()
        new_tab_btn.setText("+")
        new_tab_btn.setToolTip("New Pipeline")
        new_tab_btn.clicked.connect(self.add_new_tab)
        # Style it a bit? Standard tool button is fine
        self.tabs.setCornerWidget(new_tab_btn, Qt.Corner.TopRightCorner)
        
        self.layout.addWidget(self.tabs)
        
        # Add initial tab
        self.add_new_tab("Pipeline 1")
        
    def add_new_tab(self, name: str = "New Pipeline") -> PipelineTab:
        """Create and add a new pipeline tab."""
        tab = PipelineTab(self.registry, self.dataset_manager, self.model_store)
        tab.initialize(self.data_inspector)
        
        # If no name provided, generate one
        if name == "New Pipeline":
            count = self.tabs.count() + 1
            name = f"Pipeline {count}"
            
        index = self.tabs.addTab(tab, name)
        self.tabs.setCurrentIndex(index)
        self.tab_added.emit(tab)
        return tab
        
    def current_tab(self) -> Optional[PipelineTab]:
        """Return the currently active pipeline tab."""
        return self.tabs.currentWidget()
        
    def _close_tab(self, index: int) -> None:
        """Handle tab closing."""
        if self.tabs.count() <= 1:
            # Don't close the last tab
            return
            
        # Optional: Check for unsaved changes?
        # For now, just close it.
        widget = self.tabs.widget(index)
        widget.deleteLater()
        self.tabs.removeTab(index)
        
    def _on_tab_changed(self, index: int) -> None:
        self.tab_changed.emit(index)
    
    def all_tabs(self) -> List[PipelineTab]:
        """Return all pipeline tabs."""
        return [self.tabs.widget(i) for i in range(self.tabs.count())]
