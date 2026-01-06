"""
Undo/Redo manager for node editor operations.
"""
from __future__ import annotations

import copy
from typing import Optional
from dataclasses import dataclass, field

from ..core.pipeline import GraphModel
from ..core.nodes import Connection, NodeInstance


@dataclass
class GraphState:
    """Snapshot of graph state for undo/redo."""
    nodes: dict = field(default_factory=dict)
    connections: list = field(default_factory=list)
    
    def to_dict(self) -> dict:
        """Convert to dictionary for serialization."""
        return {
            "nodes": {
                node_id: {
                    "node_id": node.node_id,
                    "type_name": node.definition.type_name,
                    "properties": dict(node.properties),
                    "position": node.position,
                }
                for node_id, node in self.nodes.items()
            },
            "connections": [
                {
                    "source_node": conn.source_node,
                    "source_port": conn.source_port,
                    "target_node": conn.target_node,
                    "target_port": conn.target_port,
                    "joints": list(conn.joints) if hasattr(conn, 'joints') else [],  # Include joints
                }
                for conn in self.connections
            ]
        }
    
    @classmethod
    def from_graph_model(cls, graph: GraphModel, registry) -> GraphState:
        """Create state from graph model."""
        state = cls()
        state.nodes = dict(graph.nodes)
        state.connections = list(graph.connections)
        return state
    
    def apply_to_graph(self, graph: GraphModel, registry) -> None:
        """Apply this state to a graph model."""
        # Clear current graph
        graph.nodes.clear()
        graph.connections.clear()
        
        # Restore nodes - ensure they have proper definitions from registry
        for node_id, node in self.nodes.items():
            # Get the definition from registry to ensure it's up to date
            if hasattr(node, 'definition') and node.definition:
                type_name = node.definition.type_name
                definition = registry.get(type_name)
                if definition:
                    # Create new node instance with proper definition
                    restored_node = NodeInstance(
                        node_id=node.node_id,
                        definition=definition,
                        properties=dict(node.properties),
                        position=node.position,
                        status=node.status,
                        error_message=node.error_message if hasattr(node, 'error_message') else None
                    )
                    graph.nodes[node_id] = restored_node
                else:
                    # Fallback: use the node as-is
                    graph.nodes[node_id] = node
            else:
                graph.nodes[node_id] = node
        
        # Restore connections
        for conn in self.connections:
            graph.connections.append(conn)


class UndoManager:
    """Manages undo/redo operations for the node editor."""
    
    def __init__(self, max_history: int = 50) -> None:
        self.max_history = max_history
        self._undo_stack: list[GraphState] = []
        self._redo_stack: list[GraphState] = []
        self._current_state: Optional[GraphState] = None
    
    def save_state(self, graph: GraphModel, registry) -> None:
        """Save current state to undo stack."""
        # Create deep copy of current state
        state = GraphState()
        state.nodes = {node_id: copy.deepcopy(node) for node_id, node in graph.nodes.items()}
        state.connections = [copy.deepcopy(conn) for conn in graph.connections]
        
        # Add to undo stack
        self._undo_stack.append(state)
        
        # Limit stack size
        if len(self._undo_stack) > self.max_history:
            self._undo_stack.pop(0)
        
        # Clear redo stack when new action is performed
        self._redo_stack.clear()
    
    def can_undo(self) -> bool:
        """Check if undo is possible."""
        return len(self._undo_stack) > 0
    
    def can_redo(self) -> bool:
        """Check if redo is possible."""
        return len(self._redo_stack) > 0
    
    def undo(self, graph: GraphModel, registry) -> bool:
        """Undo last operation."""
        if not self.can_undo():
            return False
        
        # Save current state to redo stack
        current_state = GraphState()
        current_state.nodes = {node_id: copy.deepcopy(node) for node_id, node in graph.nodes.items()}
        current_state.connections = [copy.deepcopy(conn) for conn in graph.connections]
        self._redo_stack.append(current_state)
        
        # Restore previous state
        previous_state = self._undo_stack.pop()
        previous_state.apply_to_graph(graph, registry)
        
        return True
    
    def redo(self, graph: GraphModel, registry) -> bool:
        """Redo last undone operation."""
        if not self.can_redo():
            return False
        
        # Save current state to undo stack
        current_state = GraphState()
        current_state.nodes = {node_id: copy.deepcopy(node) for node_id, node in graph.nodes.items()}
        current_state.connections = [copy.deepcopy(conn) for conn in graph.connections]
        self._undo_stack.append(current_state)
        
        # Restore next state
        next_state = self._redo_stack.pop()
        next_state.apply_to_graph(graph, registry)
        
        return True
    
    def clear(self) -> None:
        """Clear all undo/redo history."""
        self._undo_stack.clear()
        self._redo_stack.clear()
        self._current_state = None

