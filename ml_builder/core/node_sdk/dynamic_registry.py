"""
Dynamic Node Registry

Manages dynamically generated nodes from python_code nodes.
"""

from __future__ import annotations

import importlib.util
import sys
import uuid
from pathlib import Path
from typing import Dict, Optional, Type

from .base import Node
from .code_to_node import analyze_code_to_node
from .converter import sdk_node_to_definition
from .exceptions import NodeValidationError
from ..nodes import NodeRegistry, NodeDefinition


class DynamicNodeRegistry:
    """Manages dynamically generated nodes from python_code nodes."""
    
    def __init__(self, registry: NodeRegistry):
        self.registry = registry
        self._generated_nodes: Dict[str, Type[Node]] = {}
        self._node_code_map: Dict[str, str] = {}  # node_id -> code hash
        self._custom_nodes_file = Path.home() / ".aurora_ml" / "custom_nodes.json"
        
        # Load persisted nodes on startup
        self.load_custom_nodes()
    
    def save_custom_node(self, name: str, code: str) -> Optional[NodeDefinition]:
        """
        Save a custom node permanently to disk and register it.
        
        Args:
            name: User-friendly name for the node
            code: The Python code
            
        Returns:
            The new NodeDefinition if successful
        """
        import json
        import re
        
        # Generate a safe type name
        safe_name = re.sub(r'[^a-zA-Z0-9_]', '_', name.lower())
        type_name = f"custom_{safe_name}"
        
        # 1. Register in current session
        try:
            # Analyze code and generate node class
            class_code, metadata = analyze_code_to_node(code)
            
            # Override metadata
            metadata["node_name"] = name
            metadata["category"] = "Custom Nodes"  # Force category
            
            # Compile and execute
            node_class = self._compile_node_class(class_code, type_name)
            
            if node_class:
                # Register the node
                definition = sdk_node_to_definition(node_class)
                definition.type_name = type_name
                definition.display_name = name
                definition.category = "Custom Nodes"
                self.registry.register(definition)
                
                # Store class mapping (using type_name as key for custom nodes)
                self._generated_nodes[type_name] = node_class
                
                # Generate and merge property schema for UI
                try:
                    from .ui_generator import generate_property_schema
                    from ...ui.widgets import PROPERTY_SCHEMAS
                    schema = generate_property_schema(definition)
                    if schema:
                        PROPERTY_SCHEMAS[type_name] = schema
                except (ImportError, Exception):
                    # Silently fail if UI widgets aren't available
                    pass
                
                # 2. Save to disk
                self._persist_node_to_disk(type_name, name, code)
                
                return definition
                
        except Exception as e:
            print(f"Error saving custom node: {e}")
            import traceback
            traceback.print_exc()
            return None
            
        return None

    def _persist_node_to_disk(self, type_name: str, name: str, code: str) -> None:
        """Save node definition to JSON file."""
        import json
        
        data = {}
        if self._custom_nodes_file.exists():
            try:
                with open(self._custom_nodes_file, 'r') as f:
                    data = json.load(f)
            except Exception:
                data = {}
        
        data[type_name] = {
            "name": name,
            "code": code,
            "updated_at": str(importlib.util.sys.modules['datetime'].datetime.now()) if 'datetime' in importlib.util.sys.modules else ""
        }
        
        # Ensure dir exists
        self._custom_nodes_file.parent.mkdir(parents=True, exist_ok=True)
        
        with open(self._custom_nodes_file, 'w') as f:
            json.dump(data, f, indent=2)
            
    def load_custom_nodes(self) -> None:
        """Load and register all custom nodes from disk."""
        import json
        
        if not self._custom_nodes_file.exists():
            return
            
        try:
            with open(self._custom_nodes_file, 'r') as f:
                data = json.load(f)
                
            for type_name, node_data in data.items():
                try:
                    name = node_data.get("name", "Unknown Node")
                    code = node_data.get("code", "")
                    
                    if not code:
                        continue
                        
                    # Analyze and compile
                    class_code, metadata = analyze_code_to_node(code)
                    
                    # Force metadata
                    metadata["node_name"] = name
                    
                    node_class = self._compile_node_class(class_code, type_name)
                    
                    if node_class:
                        definition = sdk_node_to_definition(node_class)
                        definition.type_name = type_name
                        definition.display_name = name
                        definition.category = "Custom Nodes"
                        
                        self.registry.register(definition)
                        self._generated_nodes[type_name] = node_class
                        
                        # Generate and merge property schema for UI
                        try:
                            from .ui_generator import generate_property_schema
                            from ...ui.widgets import PROPERTY_SCHEMAS
                            schema = generate_property_schema(definition)
                            if schema:
                                PROPERTY_SCHEMAS[type_name] = schema
                        except (ImportError, Exception):
                            # Silently fail if UI widgets aren't available
                            pass
                        
                except Exception as e:
                    print(f"Error loading custom node {type_name}: {e}")
                    
        except Exception as e:
            print(f"Error reading custom nodes file: {e}")

    def generate_and_register_node(
        self,
        node_id: str,
        code: str,
        node_name: Optional[str] = None,
    ) -> Optional[NodeDefinition]:
        """
        Generate an SDK node from Python code and register it.
        
        Args:
            node_id: The python_code node ID
            code: The Python code
            node_name: Optional custom node name
            
        Returns:
            The generated NodeDefinition, or None if generation failed
        """
        try:
            # Analyze code and generate node class
            class_code, metadata = analyze_code_to_node(code)
            
            # Override node name if provided
            if node_name:
                metadata["node_name"] = node_name
            
            # Generate unique type name
            type_name = f"generated_{node_id[:8]}"
            
            # Compile and execute the generated class
            node_class = self._compile_node_class(class_code, type_name)
            
            if node_class:
                # Register the node
                definition = sdk_node_to_definition(node_class)
                # Override type_name to use our generated one
                definition.type_name = type_name
                self.registry.register(definition)
                
                # Store mapping
                self._generated_nodes[node_id] = node_class
                
                # Generate and merge property schema for UI
                try:
                    from .ui_generator import generate_property_schema
                    from ...ui.widgets import PROPERTY_SCHEMAS
                    schema = generate_property_schema(definition)
                    if schema:
                        PROPERTY_SCHEMAS[type_name] = schema
                except (ImportError, Exception):
                    # Silently fail if UI widgets aren't available
                    pass
                
                return definition
            
        except Exception as e:
            print(f"Error generating node from code: {e}")
            return None
    
    def _compile_node_class(self, class_code: str, type_name: str) -> Optional[Type[Node]]:
        """Compile and execute the generated node class code."""
        try:
            # Create a unique module name
            module_name = f"_generated_node_{uuid.uuid4().hex[:8]}"
            
            # Compile the code
            spec = importlib.util.spec_from_loader(module_name, loader=None)
            module = importlib.util.module_from_spec(spec)
            
            # Execute in module namespace
            exec(class_code, module.__dict__)
            
            # Find the Node class in the module
            for name in dir(module):
                obj = getattr(module, name)
                if (isinstance(obj, type) and 
                    issubclass(obj, Node) and 
                    obj is not Node):
                    return obj
            
            return None
            
        except Exception as e:
            print(f"Error compiling node class: {e}")
            import traceback
            traceback.print_exc()
            return None
    
    def update_node(self, node_id: str, code: str) -> Optional[NodeDefinition]:
        """Update a generated node with new code."""
        # Get the old definition to preserve the name if not specified in code
        old_definition = None
        if node_id in self._generated_nodes:
            try:
                old_class = self._generated_nodes[node_id]
                # Try to get old definition from registry
                for defn in self.registry._definitions.values():
                    if hasattr(defn, '_sdk_class') and defn._sdk_class == old_class:
                        old_definition = defn
                        # Remove old definition from registry
                        self.registry._definitions.pop(defn.type_name, None)
                        break
            except Exception:
                pass
        
        # Generate new node (will use old name if not specified in code)
        node_name = None
        if old_definition:
            node_name = old_definition.display_name
        
        return self.generate_and_register_node(node_id, code, node_name)
    
    def get_generated_node(self, node_id: str) -> Optional[Type[Node]]:
        """Get the generated node class for a node ID."""
        return self._generated_nodes.get(node_id)
    
    def has_generated_node(self, node_id: str) -> bool:
        """Check if a node has been generated."""
        return node_id in self._generated_nodes


# Global instance (will be set by application)
_dynamic_registry: Optional[DynamicNodeRegistry] = None


def set_dynamic_registry(registry: DynamicNodeRegistry) -> None:
    """Set the global dynamic registry instance."""
    global _dynamic_registry
    _dynamic_registry = registry


def get_dynamic_registry() -> Optional[DynamicNodeRegistry]:
    """Get the global dynamic registry instance."""
    return _dynamic_registry

