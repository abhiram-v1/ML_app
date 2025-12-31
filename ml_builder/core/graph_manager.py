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
        """Add a C++ rendered widget to the manager and return its ID.
        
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
        
        Note: If a graph already exists for this node_id, the old one will be removed
        to prevent duplicates (only the latest graph per node is kept).
        """
        # Check for existing graph from the same node with same plot type and remove it to prevent duplicates
        # This ensures each node only has one graph of each type (latest wins)
        existing_graph_id = None
        for gid, meta in self._metadata.items():
            if meta.node_id == node_id and meta.plot_type == plot_type:
                existing_graph_id = gid
                break
        
        # Remove old graph if found (prevents duplicate graphs from same node)
        if existing_graph_id:
            print(f"Removing duplicate graph {existing_graph_id[:8]}... (node: {node_id[:8]}, type: {plot_type})")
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
        """Retrieve a graph JSON by ID (legacy Plotly - deprecated, all graphs now use C++ widgets)."""
        # This method is kept for backward compatibility but should not be used
        # All new graphs should use C++ widgets via get_widget()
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
    
    def _create_widget_from_data(self, graph_id: str, parent: Optional[Any] = None) -> Optional[Any]:
        """Create widget from stored data (must be called in main thread).
        
        Args:
            graph_id: The graph ID
            parent: Optional parent widget to keep the widget alive
        """
        if graph_id not in self._widget_data:
            return None
        
        data = self._widget_data[graph_id]
        widget_type = data.get("type")
        
        try:
            from .cpp_viz_bindings import CppVizEngine, CPP_VIZ_AVAILABLE
            from ..ui.cpp_viz_widget import CppVizWidget
            
            if not CPP_VIZ_AVAILABLE:
                print(f"Warning: C++ visualization not available for graph {graph_id}")
                return None
            
            engine = CppVizEngine()
            cpp_widget = None
            
            # Get properties - ensure it's a dict
            props = data.get("properties", {})
            if not isinstance(props, dict):
                props = {}
            
            # Enable modern renderer by default for scatter plots (can be overridden)
            # Default to False (Legacy) because Modern renderer is experimental and lacks 3D support
            if "use_modern_renderer" not in props:
                 # Check if 3D - Modern renderer does not support 3D yet
                 is_3d = data.get("is_3d", False)
                 
                 # Only enable modern renderer if explicitly requested via animation
                 # and not 3D. Otherwise default to legacy for stability.
                 if "animation_enabled" in props and not is_3d:
                     props["use_modern_renderer"] = True
                 else:
                     props["use_modern_renderer"] = False
            
            if widget_type == "scatter_plot":
                cpp_widget = engine.create_scatter_plot(
                    data["x"], data["y"],
                    z=data.get("z"),
                    colors=data.get("colors"),
                    is_3d=data.get("is_3d", False),
                    title=data.get("title", props.get("title", "Scatter Plot")),
                    properties=props  # Pass all properties for customization
                )
            elif widget_type == "plotly":
                # Legacy Plotly JSON - convert to error message widget
                # All graphs should now use C++ backend
                print(f"Warning: Graph {graph_id} uses legacy Plotly format. Please regenerate this graph.")
                # Return None to indicate this graph cannot be displayed
                return None
            elif widget_type == "roc_curve":
                # Ensure props is a dict
                if not isinstance(props, dict):
                    props = {}
                cpp_widget = engine.create_roc_curve(
                    data["fpr"], data["tpr"],
                    data["auc"],
                    title=data.get("title", props.get("title", "ROC Curve")),
                    properties=props
                )
            elif widget_type == "pr_curve":
                if not isinstance(props, dict):
                    props = {}
                cpp_widget = engine.create_pr_curve(
                    data["precision"], data["recall"],
                    data["ap"],
                    title=data.get("title", props.get("title", "Precision-Recall Curve")),
                    properties=props
                )
            elif widget_type == "confusion_matrix":
                if not isinstance(props, dict):
                    props = {}
                cpp_widget = engine.create_confusion_matrix(
                    data["matrix"],
                    labels=data.get("labels"),
                    title=data.get("title", props.get("title", "Confusion Matrix")),
                    properties=props
                )
            elif widget_type == "feature_distribution":
                if not isinstance(props, dict):
                    props = {}
                bins = int(props.get("bins", data.get("bins", 30)))
                cpp_widget = engine.create_feature_distribution(
                    data["data"],
                    bins=bins,
                    title=data.get("title", props.get("title", "Feature Distribution")),
                    properties=props
                )
            elif widget_type == "correlation_heatmap":
                if not isinstance(props, dict):
                    props = {}
                cpp_widget = engine.create_correlation_heatmap(
                    data["matrix"],
                    labels=data.get("labels"),
                    title=data.get("title", props.get("title", "Correlation Heatmap")),
                    properties=props
                )
            elif widget_type == "loss_curve":
                if not isinstance(props, dict):
                    props = {}
                cpp_widget = engine.create_loss_curve(
                    data["epochs"],
                    data["train_loss"],
                    val_loss=data.get("val_loss"),
                    title=data.get("title", props.get("title", "Loss Curve")),
                    properties=props
                )
            elif widget_type == "shap_plot":
                # SHAP plot uses scatter plot for horizontal bar chart
                if not isinstance(props, dict):
                    props = {}
                cpp_widget = engine.create_scatter_plot(
                    data["x"], data["y"],
                    z=None,
                    colors=None,
                    is_3d=False,
                    title=data.get("title", props.get("title", "SHAP Feature Importance")),
                    properties=props
                )
            elif widget_type == "plotly":
                # Legacy Plotly JSON - all graphs should now use C++ backend
                print(f"Warning: Graph {graph_id} uses legacy Plotly format. Please regenerate this graph.")
                return None
            
            if cpp_widget:
                try:
                    # Verify C++ widget is valid before wrapping
                    try:
                        _ = cpp_widget.isVisible()  # Test if C++ widget is valid
                    except RuntimeError:
                        print(f"Warning: C++ widget for {graph_id} is already deleted")
                        return None
                    
                    # CRITICAL: Set parent on C++ widget BEFORE wrapping to prevent popup windows
                    # If the C++ widget doesn't have a parent, it will appear as a top-level window
                    if parent and cpp_widget.parent() is None:
                        # Create a temporary parent widget if needed
                        # The CppVizWidget will reparent it properly
                        cpp_widget.setParent(parent)
                        # Hide immediately to prevent any flash
                        cpp_widget.setVisible(False)
                        cpp_widget.hide()
                    
                    # Create widget with parent if provided to prevent deletion
                    viz_widget = CppVizWidget(cpp_widget, parent=parent)
                    
                    # Verify the wrapper widget is valid
                    if not viz_widget:
                        print(f"Warning: Failed to create CppVizWidget wrapper for {graph_id}")
                        return None
                    
                    # Store reference to prevent garbage collection
                    self._graphs[graph_id] = viz_widget
                    # Keep data for potential recreation
                    # Ensure widget stays alive by keeping a reference
                    if Qt is not None:
                        try:
                            viz_widget.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, False)
                        except AttributeError:
                            pass  # Attribute might not be available
                    
                    return viz_widget
                except Exception as e:
                    import traceback
                    print(f"Error creating CppVizWidget for {graph_id}: {e}")
                    traceback.print_exc()
                    return None
            else:
                print(f"Warning: C++ engine returned None widget for {graph_id} (type: {widget_type})")
                return None
        except TypeError as e:
            # This usually means the C++ library doesn't have the properties parameter
            # User needs to rebuild the C++ library
            import traceback
            print(f"TypeError creating widget for {graph_id}: {e}")
            print("This usually means the C++ library needs to be rebuilt.")
            print("Please close the app and run: cd cpp_viz && build.bat")
            traceback.print_exc()
            return None
        except Exception as e:
            import traceback
            print(f"Error creating widget from data for {graph_id}: {e}")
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
                
        return graph

