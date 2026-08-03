"""
Undo/Redo manager for node editor and app-level operations.
"""
from __future__ import annotations

import copy
from typing import Any, Callable, Dict, List, Optional, Tuple
from dataclasses import dataclass, field

from ..core.pipeline import GraphModel
from ..core.nodes import Connection, NodeInstance, NodeStatus


@dataclass
class AppUndoEntry:
    """Single app-level undo/redo step (tab add/remove/rename, etc.)."""

    undo_fn: Callable[[], None]
    redo_fn: Callable[[], None]


class AppUndoManager:
    """Tracks app-level actions (tab add/remove/rename) for undo/redo.

    Used in combination with per-tab graph undo. Undo/redo typically run
    app-level first, then graph-level.
    """

    def __init__(self, max_history: int = 20) -> None:
        self.max_history = max_history
        self._undo_stack: List[AppUndoEntry] = []
        self._redo_stack: List[AppUndoEntry] = []

    def push(self, undo_fn: Callable[[], None], redo_fn: Callable[[], None]) -> None:
        """Record an app-level action. undo_fn undoes it; redo_fn re-applies it."""
        self._redo_stack.clear()
        self._undo_stack.append(AppUndoEntry(undo_fn=undo_fn, redo_fn=redo_fn))
        if len(self._undo_stack) > self.max_history:
            self._undo_stack.pop(0)

    def can_undo(self) -> bool:
        return len(self._undo_stack) > 0

    def can_redo(self) -> bool:
        return len(self._redo_stack) > 0

    def undo(self) -> bool:
        if not self.can_undo():
            return False
        entry = self._undo_stack.pop()
        entry.undo_fn()
        # Store redo: redo re-applies what we just undid
        self._redo_stack.append(entry)
        return True

    def redo(self) -> bool:
        if not self.can_redo():
            return False
        entry = self._redo_stack.pop()
        entry.redo_fn()
        self._undo_stack.append(entry)
        return True

    def clear(self) -> None:
        self._undo_stack.clear()
        self._redo_stack.clear()

    def get_undo_count(self) -> int:
        return len(self._undo_stack)

    def get_redo_count(self) -> int:
        return len(self._redo_stack)


@dataclass
class GraphState:
    """Snapshot of graph state for undo/redo.
    
    Stores serializable data that can be used to fully restore a graph state.
    """
    nodes_data: List[Dict[str, Any]] = field(default_factory=list)
    connections_data: List[Dict[str, Any]] = field(default_factory=list)
    comment_boxes_data: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> dict:
        """Convert to dictionary for serialization."""
        return {
            "nodes": self.nodes_data,
            "connections": self.connections_data,
            "comment_boxes": self.comment_boxes_data,
        }
    
    @classmethod
    def from_graph_model(cls, graph: GraphModel, registry) -> 'GraphState':
        """Create state from graph model by serializing all data."""
        state = cls()
        
        # Serialize nodes
        for node_id, node in graph.nodes.items():
            node_data = {
                "node_id": node.node_id,
                "type_name": node.definition.type_name,
                "properties": copy.deepcopy(dict(node.properties)),
                "position": list(node.position),
                "status": node.status.name if node.status else "IDLE",
                "error_message": node.error_message,
            }
            state.nodes_data.append(node_data)
        
        # Serialize connections
        for conn in graph.connections:
            conn_data = {
                "source_node": conn.source_node,
                "source_port": conn.source_port,
                "target_node": conn.target_node,
                "target_port": conn.target_port,
                "joints": [list(joint) for joint in conn.joints] if conn.joints else [],
            }
            state.connections_data.append(conn_data)
        
        # Serialize comment boxes if present
        if hasattr(graph, 'comment_boxes') and graph.comment_boxes:
            state.comment_boxes_data = copy.deepcopy(graph.comment_boxes)
        
        return state
    
    def apply_to_graph(self, graph: GraphModel, registry) -> None:
        """Apply this state to a graph model, fully restoring it."""
        # Clear current graph
        graph.nodes.clear()
        graph.connections.clear()
        if hasattr(graph, 'comment_boxes'):
            graph.comment_boxes.clear()
        
        # Restore nodes
        for node_data in self.nodes_data:
            type_name = node_data["type_name"]
            definition = registry.get(type_name)
            
            if not definition:
                print(f"[UndoManager] Warning: Node definition '{type_name}' not found in registry, skipping node")
                continue
            
            # Parse status
            status_name = node_data.get("status", "IDLE")
            try:
                status = NodeStatus[status_name]
            except KeyError:
                status = NodeStatus.IDLE
            
            # Create new node instance
            node = NodeInstance(
                node_id=node_data["node_id"],
                definition=definition,
                properties=copy.deepcopy(node_data.get("properties", {})),
                position=tuple(node_data.get("position", (0.0, 0.0))),
                status=status,
                error_message=node_data.get("error_message"),
            )
            graph.nodes[node.node_id] = node
        
        # Restore connections
        for conn_data in self.connections_data:
            # Verify source and target nodes exist
            if conn_data["source_node"] not in graph.nodes:
                print(f"[UndoManager] Warning: Source node '{conn_data['source_node']}' not found, skipping connection")
                continue
            if conn_data["target_node"] not in graph.nodes:
                print(f"[UndoManager] Warning: Target node '{conn_data['target_node']}' not found, skipping connection")
                continue
            
            # Create new connection
            joints = [tuple(j) for j in conn_data.get("joints", [])]
            conn = Connection(
                source_node=conn_data["source_node"],
                source_port=conn_data["source_port"],
                target_node=conn_data["target_node"],
                target_port=conn_data["target_port"],
                joints=joints,
            )
            graph.connections.append(conn)
        
        # Restore comment boxes if present
        if hasattr(graph, 'comment_boxes') and self.comment_boxes_data:
            graph.comment_boxes.update(copy.deepcopy(self.comment_boxes_data))


class UndoManager:
    """Manages undo/redo operations for the node editor.
    
    Uses a stack-based approach where:
    - Each action saves the CURRENT state before modification to the undo stack
    - Undo pops from undo stack and pushes current state to redo stack
    - Redo pops from redo stack and pushes current state to undo stack
    - Any new action clears the redo stack
    """
    
    def __init__(self, max_history: int = 15) -> None:
        self.max_history = max_history
        self._undo_stack: List[GraphState] = []
        self._redo_stack: List[GraphState] = []
        self._initial_state_saved = False
    
    def save_state(self, graph: GraphModel, registry) -> None:
        """Save current state to undo stack before an action is performed.
        
        This should be called BEFORE making any modifications to the graph.
        """
        # Create state snapshot
        state = GraphState.from_graph_model(graph, registry)
        
        # Add to undo stack
        self._undo_stack.append(state)
        
        # Limit stack size
        if len(self._undo_stack) > self.max_history:
            self._undo_stack.pop(0)
        
        # Clear redo stack when new action is performed
        self._redo_stack.clear()
        
        self._initial_state_saved = True
    
    def save_initial_state(self, graph: GraphModel, registry) -> None:
        """Save the initial state of the graph (e.g., when loading a project).
        
        This creates an initial undo point that can be restored to.
        """
        if not self._initial_state_saved:
            self.save_state(graph, registry)
    
    def can_undo(self) -> bool:
        """Check if undo is possible."""
        return len(self._undo_stack) > 0
    
    def can_redo(self) -> bool:
        """Check if redo is possible."""
        return len(self._redo_stack) > 0
    
    def undo(self, graph: GraphModel, registry) -> bool:
        """Undo last operation.
        
        Returns True if undo was performed, False otherwise.
        """
        if not self.can_undo():
            return False
        
        # Save current state to redo stack BEFORE restoring
        current_state = GraphState.from_graph_model(graph, registry)
        self._redo_stack.append(current_state)
        
        # Pop and restore previous state
        previous_state = self._undo_stack.pop()
        previous_state.apply_to_graph(graph, registry)
        
        return True
    
    def redo(self, graph: GraphModel, registry) -> bool:
        """Redo last undone operation.
        
        Returns True if redo was performed, False otherwise.
        """
        if not self.can_redo():
            return False
        
        # Save current state to undo stack BEFORE restoring
        current_state = GraphState.from_graph_model(graph, registry)
        self._undo_stack.append(current_state)
        
        # Pop and restore next state
        next_state = self._redo_stack.pop()
        next_state.apply_to_graph(graph, registry)
        
        return True
    
    def clear(self) -> None:
        """Clear all undo/redo history."""
        self._undo_stack.clear()
        self._redo_stack.clear()
        self._initial_state_saved = False
    
    def get_undo_count(self) -> int:
        """Get the number of undo operations available."""
        return len(self._undo_stack)
    
    def get_redo_count(self) -> int:
        """Get the number of redo operations available."""
        return len(self._redo_stack)
