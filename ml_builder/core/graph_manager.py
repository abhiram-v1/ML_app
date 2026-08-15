from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional
import json
from .nodes import NodeRegistry, NodeInstance, Connection, NodeStatus

# Import Qt for widget attributes
try:
    from PySide6.QtCore import Qt
except ImportError:
    Qt = None  # Will be None if Qt not available




@dataclass
class GraphMetadata:
    graph_id: str
    node_id: str
    title: str
    plot_type: str
    timestamp: datetime = field(default_factory=datetime.now)
    features_used: List[str] = field(default_factory=list)
    model_name: Optional[str] = None


class GraphManager:
    """Manages storage and retrieval of generated graphs."""

    def __init__(self) -> None:
        self._graphs: Dict[str, Any] = {}  # Stores widgets or JSON strings
        self._metadata: Dict[str, GraphMetadata] = {}
        self._is_widget: Dict[str, bool] = {}  # Track if stored item is widget or JSON
        self._widget_data: Dict[str, Dict[str, Any]] = {}  # Store data for lazy widget creation
        self._last_render_graph_ids: Dict[str, List[str]] = {}  # {render_node_id: [graph_ids]} from last pipeline run
        self.last_load_warnings: List[str] = []

    def add_graph(
        self,
        figure_json: str,
        node_id: str,
        title: str,
        plot_type: str,
        features_used: Optional[List[str]] = None,
        model_name: Optional[str] = None,
        graph_id: Optional[str] = None,
    ) -> str:
        """Add a graph to the manager and return its ID (legacy Plotly JSON)."""
        if graph_id is None:
            graph_id = uuid.uuid4().hex
        self._graphs[graph_id] = figure_json
        self._is_widget[graph_id] = False
        self._metadata[graph_id] = GraphMetadata(
            graph_id=graph_id,
            node_id=node_id,
            title=title,
            plot_type=plot_type,
            features_used=features_used or [],
            model_name=model_name,
        )
        return graph_id
    
    def add_widget(
        self,
        widget: Any,  # QWidget
        node_id: str,
        title: str,
        plot_type: str,
        features_used: Optional[List[str]] = None,
        model_name: Optional[str] = None,
        graph_id: Optional[str] = None,
        auto_open: bool = True,
    ) -> str:
        """Add a widget to the manager and return its ID.
        
        Args:
            auto_open: If True, automatically open the visualization window (default: True)
        """
        if graph_id is None:
            graph_id = uuid.uuid4().hex
        self._graphs[graph_id] = widget
        self._is_widget[graph_id] = True
        self._metadata[graph_id] = GraphMetadata(
            graph_id=graph_id,
            node_id=node_id,
            title=title,
            plot_type=plot_type,
            features_used=features_used or [],
            model_name=model_name,
        )
        
        # Automatically open visualization window (like matplotlib)
        # Must be done on main thread - use QTimer to defer if in worker thread
        if auto_open:
            try:
                from PySide6.QtCore import QTimer, QThread
                from PySide6.QtWidgets import QApplication
                
                def open_window():
                    try:
                        from ..ui.visualization_window import open_visualization_window
                        app = QApplication.instance()
                        if not app:
                            print("Warning: QApplication instance not available")
                            return
                        parent = app.activeWindow() if app else None
                        open_visualization_window(self, graph_id, parent)
                        print(f"Visualization window opened for graph {graph_id[:8]}...")
                    except Exception as e:
                        import traceback
                        print(f"Warning: Could not open visualization window: {e}")
                        traceback.print_exc()
                
                # Check if we're in the main thread
                app = QApplication.instance()
                if not app:
                    print("Warning: QApplication instance not available, cannot open window")
                    return
                
                current_thread = QThread.currentThread()
                main_thread = app.thread()
                
                if current_thread == main_thread:
                    # We're in the main thread, open directly
                    print(f"Opening visualization window from main thread for graph {graph_id[:8]}...")
                    open_window()
                else:
                    # We're in a worker thread, use QTimer to defer to main thread
                    # Use multiple timers with increasing delays for reliability
                    print(f"Scheduling window open from worker thread for graph {graph_id[:8]}...")
                    QTimer.singleShot(100, open_window)  # First attempt
                    QTimer.singleShot(500, open_window)  # Second attempt (backup)
                    QTimer.singleShot(1000, open_window)  # Third attempt (final backup)
            except Exception as e:
                import traceback
                print(f"Warning: Could not schedule visualization window opening: {e}")
                traceback.print_exc()
        
        return graph_id
    
    def add_widget_data(
        self,
        widget_data: Dict[str, Any],
        node_id: str,
        title: str,
        plot_type: str,
        features_used: Optional[List[str]] = None,
        model_name: Optional[str] = None,
        graph_id: Optional[str] = None,
        auto_open: bool = True,
    ) -> str:
        """Add widget data for lazy creation (use when in worker thread).
        
        Args:
            auto_open: If True, automatically open the visualization window (default: True)
        
        Note: If a graph already exists for this node_id and plot_type, the old one is removed
        (only for non-plot_spec payloads). For plot_spec payloads from the Render Node we add
        multiple charts per run and do not remove by node_id+plot_type.
        """
        # Only remove duplicate (same node_id + plot_type) when not adding a plot_spec from Render Node
        is_plot_spec = isinstance(widget_data, dict) and "plot_type" in widget_data
        if not is_plot_spec:
            existing_graph_id = None
            for gid, meta in self._metadata.items():
                if meta.node_id == node_id and meta.plot_type == plot_type:
                    existing_graph_id = gid
                    break
            if existing_graph_id:
                self.remove_graph(existing_graph_id)
        
        if graph_id is None:
            graph_id = uuid.uuid4().hex
        self._widget_data[graph_id] = widget_data
        self._graphs[graph_id] = None  # Placeholder, will be created lazily
        self._is_widget[graph_id] = True
        self._metadata[graph_id] = GraphMetadata(
            graph_id=graph_id,
            node_id=node_id,
            title=title,
            plot_type=plot_type,
            features_used=features_used or [],
            model_name=model_name,
        )
        
        # Automatically open visualization window (like matplotlib)
        # Must be done on main thread - use QTimer to defer if in worker thread
        if auto_open:
            try:
                from PySide6.QtCore import QTimer, QThread
                from PySide6.QtWidgets import QApplication
                
                def open_window():
                    try:
                        from ..ui.visualization_window import open_visualization_window
                        app = QApplication.instance()
                        if not app:
                            print("Warning: QApplication instance not available")
                            return
                        parent = app.activeWindow() if app else None
                        open_visualization_window(self, graph_id, parent)
                        print(f"Visualization window opened for graph {graph_id[:8]}...")
                    except Exception as e:
                        import traceback
                        print(f"Warning: Could not open visualization window: {e}")
                        traceback.print_exc()
                
                # Check if we're in the main thread
                app = QApplication.instance()
                if not app:
                    print("Warning: QApplication instance not available, cannot open window")
                    return
                
                current_thread = QThread.currentThread()
                main_thread = app.thread()
                
                if current_thread == main_thread:
                    # We're in the main thread, open directly
                    print(f"Opening visualization window from main thread for graph {graph_id[:8]}...")
                    open_window()
                else:
                    # We're in a worker thread, use QTimer to defer to main thread
                    # Use multiple timers with increasing delays for reliability
                    print(f"Scheduling window open from worker thread for graph {graph_id[:8]}...")
                    QTimer.singleShot(100, open_window)  # First attempt
                    QTimer.singleShot(500, open_window)  # Second attempt (backup)
                    QTimer.singleShot(1000, open_window)  # Third attempt (final backup)
            except Exception as e:
                import traceback
                print(f"Warning: Could not schedule visualization window opening: {e}")
                traceback.print_exc()
        
        return graph_id
    
    def get_graph(self, graph_id: str) -> Optional[str]:
        """Retrieve a graph JSON by ID (legacy Plotly; use get_widget() for chart widgets)."""
        # Kept for backward compatibility; use get_widget() for chart display
        if graph_id in self._is_widget and not self._is_widget[graph_id]:
            return self._graphs.get(graph_id)
        return None
    
    def get_widget(self, graph_id: str, parent: Optional[Any] = None) -> Optional[Any]:
        """Retrieve a widget by ID. Creates widget lazily if needed (in main thread).
        
        Args:
            graph_id: The graph ID
            parent: Optional parent widget to keep the widget alive
        """
        if graph_id in self._is_widget and self._is_widget[graph_id]:
            widget = self._graphs.get(graph_id)
            
            # Check if widget exists but has been deleted
            if widget is not None:
                try:
                    # Check if widget is still valid
                    _ = widget.isVisible()
                    # If parent is provided and widget doesn't have one, set it
                    if parent and widget.parent() is None:
                        widget.setParent(parent)
                except RuntimeError:
                    # Widget has been deleted, recreate it
                    widget = None
                    self._graphs[graph_id] = None
            
            # If widget is None but we have data, create it now (should be in main thread)
            if widget is None and graph_id in self._widget_data:
                widget = self._create_widget_from_data(graph_id, parent)
                # If parent provided, set it immediately
                if widget and parent and widget.parent() is None:
                    widget.setParent(parent)
            
            return widget
        return None

    def get_widget_data(self, graph_id: str) -> Optional[Dict[str, Any]]:
        """Return the stored plot_spec (or widget data) for a graph_id, for saving to ChartStore."""
        return self._widget_data.get(graph_id)
    
    def _create_widget_from_data(self, graph_id: str, parent: Optional[Any] = None) -> Optional[Any]:
        """Create widget from stored data (must be called in main thread).
        
        If widget_data has 'plot_type', it is a plot_spec and we build via plot_builders.
        """
        if graph_id not in self._widget_data:
            return None
        payload = self._widget_data[graph_id]
        if not isinstance(payload, dict) or "plot_type" not in payload:
            return None
        try:
            from ..ui.plot_builders import build_widget_from_spec
            widget = build_widget_from_spec(payload, parent)
            if widget is not None:
                self._graphs[graph_id] = widget
            return widget
        except Exception as e:
            import traceback
            print(f"Warning: Failed to create widget from plot_spec: {e}")
            traceback.print_exc()
            return None

    def is_widget(self, graph_id: str) -> bool:
        """Check if a graph ID refers to a widget or JSON."""
        return self._is_widget.get(graph_id, False)

    def get_metadata(self, graph_id: str) -> Optional[GraphMetadata]:
        """Retrieve graph metadata by ID."""
        return self._metadata.get(graph_id)

    def list_graphs(self) -> List[GraphMetadata]:
        """List all graphs sorted by timestamp (newest first)."""
        graphs = list(self._metadata.values())
        graphs.sort(key=lambda x: x.timestamp, reverse=True)
        return graphs

    def clear_graphs(self) -> None:
        """Clear all stored graphs."""
        self._graphs.clear()
        self._metadata.clear()
        self._is_widget.clear()
        self._widget_data.clear()
        self._last_render_graph_ids.clear()

    def append_render_graph_ids(self, render_node_id: str, graph_ids: List[str]) -> None:
        """Append graph IDs for a specific Render Node (called once per render_plot node per run)."""
        self._last_render_graph_ids[render_node_id] = list(graph_ids)

    def set_last_render_graph_ids(self, graph_ids: List[str]) -> None:
        """Legacy single-node setter — stores under a fixed key for backward compatibility."""
        self._last_render_graph_ids["__default__"] = list(graph_ids) if graph_ids else []

    def get_last_render_graph_ids(self) -> List[str]:
        """Legacy getter — returns all graph IDs flattened across all render nodes."""
        result: List[str] = []
        for ids in self._last_render_graph_ids.values():
            result.extend(ids)
        return result

    def get_render_graph_ids_per_node(self) -> Dict[str, List[str]]:
        """Return the full {render_node_id: [graph_ids]} map from the last pipeline run."""
        return dict(self._last_render_graph_ids)

    def remove_graph(self, graph_id: str) -> None:
        """Remove a specific graph."""
        if graph_id in self._graphs:
            # Try to delete widget if it exists
            widget = self._graphs.get(graph_id)
            if widget:
                try:
                    widget.setParent(None)
                    widget.deleteLater()
                except Exception:
                    pass
            del self._graphs[graph_id]
        if graph_id in self._metadata:
            del self._metadata[graph_id]
        if graph_id in self._is_widget:
            del self._is_widget[graph_id]
        if graph_id in self._widget_data:
            del self._widget_data[graph_id]

    def get_graphs_by_node(self, node_id: str) -> List[str]:
        """Get all graph IDs associated with a node."""
        return [
            meta.graph_id
            for meta in self._metadata.values()
            if meta.node_id == node_id
        ]

    def save_pipeline(self, graph, filepath: str) -> None:
        """Save the current pipeline graph to a JSON file."""
        data = {
            "nodes": [],
            "connections": [],
            "comment_boxes": []
        }
        
        for node in graph.nodes.values():
            data["nodes"].append({
                "node_id": node.node_id,
                "type_name": node.definition.type_name,
                "properties": node.properties,
                "position": node.position
            })
            
        for conn in graph.connections:
            data["connections"].append({
                "source_node": conn.source_node,
                "source_port": conn.source_port,
                "target_node": conn.target_node,
                "target_port": conn.target_port
            })
        
        # Save comment boxes
        for comment_id, comment_data in graph.comment_boxes.items():
            data["comment_boxes"].append({
                "comment_id": comment_id,
                "name": comment_data.get("name", "Comment"),
                "color": comment_data.get("color", "#6496FF"),
                "position": comment_data.get("position", (0.0, 0.0)),
                "node_ids": comment_data.get("node_ids", [])
            })
            
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)

    def load_pipeline(self, filepath: str, registry: NodeRegistry) -> Any:
        """Load a pipeline graph from a JSON file."""
        from .pipeline import GraphModel  # Import locally to avoid circular import
        
        with open(filepath, 'r') as f:
            data = json.load(f)
            
        graph = GraphModel()
        self.last_load_warnings = []
        
        # Restore nodes
        for node_data in data["nodes"]:
            definition = registry.get(node_data["type_name"])
            if definition:
                instance = NodeInstance(
                    node_id=node_data["node_id"],
                    definition=definition,
                    properties=node_data["properties"],
                    position=tuple(node_data["position"]),
                    status=NodeStatus.IDLE
                )
                graph.add_node(instance)
            elif node_data["type_name"] in {"random_search", "hyperparameter_tuner"}:
                self.last_load_warnings.append(
                    "Removed old parameter-tuning nodes. Rebuild that section with "
                    "Model Setup, Enter Data (connected to Search Space), Validation Settings, and Tune Model."
                )
            elif node_data["type_name"] in {"get_variable", "set_variable", "increment_variable"}:
                self.last_load_warnings.append(
                    "Removed Read Variable, Write Variable, and Increment Variable. "
                    "Use Spawn and Use Spawn for sharing values between pipeline sections."
                )
                
        # Restore connections
        for conn_data in data["connections"]:
            # Verify nodes still exist (in case registry changed)
            if (conn_data["source_node"] in graph.nodes and 
                conn_data["target_node"] in graph.nodes):
                connection = Connection(
                    source_node=conn_data["source_node"],
                    source_port=conn_data["source_port"],
                    target_node=conn_data["target_node"],
                    target_port=conn_data["target_port"]
                )
                graph.add_connection(connection)
        
        # Restore comment boxes (if present)
        if "comment_boxes" in data:
            for comment_data in data["comment_boxes"]:
                comment_id = comment_data.get("comment_id")
                name = comment_data.get("name", "Comment")
                color = comment_data.get("color", "#6496FF")
                position = tuple(comment_data.get("position", (0.0, 0.0)))
                node_ids = comment_data.get("node_ids", [])
                
                # Only add comment box if it has nodes that still exist
                valid_node_ids = [nid for nid in node_ids if nid in graph.nodes]
                if valid_node_ids and comment_id:
                    graph.add_comment_box(comment_id, name, color, position, valid_node_ids)
                
        self.last_load_warnings = list(dict.fromkeys(self.last_load_warnings))
        return graph

