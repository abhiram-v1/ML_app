"""
SDK Node Registry

Functions to register and load SDK nodes into the main NodeRegistry.
"""

import importlib
import importlib.util
import inspect
import sys
from pathlib import Path
from typing import Dict, List, Optional, Type

from ..nodes import NodeRegistry, NodeDefinition
from .base import Node
from .converter import sdk_node_to_definition, is_sdk_node
from .exceptions import NodeValidationError
from .ui_generator import generate_property_schema, merge_sdk_schemas_into_property_schemas


def register_sdk_node(registry: NodeRegistry, node_cls: Type[Node]) -> None:
    """
    Register a single SDK node class into the registry.
    
    Also automatically generates and merges the property schema for UI.
    
    Args:
        registry: The NodeRegistry to register into
        node_cls: A Node subclass to register
        
    Raises:
        NodeValidationError: If the node class is invalid
    """
    definition = sdk_node_to_definition(node_cls)
    registry.register(definition)
    
    # Generate and merge property schema for UI
    try:
        schema = generate_property_schema(definition)
        if schema:
            from ...ui.widgets import PROPERTY_SCHEMAS
            PROPERTY_SCHEMAS[definition.type_name] = schema
    except (ImportError, Exception):
        # Silently fail if UI widgets aren't available (e.g., during testing)
        pass


def load_sdk_module(registry: NodeRegistry, module_path: str) -> List[str]:
    """
    Load all Node subclasses from a Python module and register them.
    
    Args:
        registry: The NodeRegistry to register into
        module_path: Python module path (e.g., "my_package.my_nodes")
        
    Returns:
        List of registered node type names
        
    Raises:
        ImportError: If the module cannot be imported
        NodeValidationError: If any node class is invalid
    """
    try:
        module = importlib.import_module(module_path)
    except ImportError as e:
        raise ImportError(f"Failed to import module '{module_path}': {e}")
    
    registered_nodes: List[str] = []
    
    # Find all Node subclasses in the module
    for name, obj in inspect.getmembers(module, inspect.isclass):
        # Check if it's a Node subclass (but not Node itself)
        if issubclass(obj, Node) and obj is not Node:
            # Check if it's defined in this module (not imported)
            if obj.__module__ == module_path:
                try:
                    register_sdk_node(registry, obj)
                    definition = sdk_node_to_definition(obj)
                    registered_nodes.append(definition.type_name)
                except NodeValidationError as e:
                    # Log error but continue with other nodes
                    print(f"Warning: Failed to register {name}: {e}")
                    continue
    
    return registered_nodes


def scan_sdk_directory(registry: NodeRegistry, directory: Path) -> List[str]:
    """
    Scan a directory for Python files containing SDK nodes and register them.
    
    Args:
        registry: The NodeRegistry to register into
        directory: Path to directory containing Python files with SDK nodes
        
    Returns:
        List of registered node type names
        
    Raises:
        ValueError: If directory doesn't exist or is not a directory
    """
    if not directory.exists():
        raise ValueError(f"Directory does not exist: {directory}")
    
    if not directory.is_dir():
        raise ValueError(f"Path is not a directory: {directory}")
    
    registered_nodes: List[str] = []
    
    # Find all .py files in the directory
    for py_file in directory.glob("*.py"):
        # Skip __init__.py
        if py_file.name == "__init__.py":
            continue
        
        try:
            # Load module from file path using importlib.util
            module_name = f"sdk_nodes_{py_file.stem}"
            spec = importlib.util.spec_from_file_location(module_name, py_file)
            
            if spec is None or spec.loader is None:
                continue
            
            module = importlib.util.module_from_spec(spec)
            sys.modules[module_name] = module  # Add to sys.modules to avoid re-import issues
            spec.loader.exec_module(module)
            
            # Find all Node subclasses in the module
            for name, obj in inspect.getmembers(module, inspect.isclass):
                # Check if it's a Node subclass (but not Node itself)
                if issubclass(obj, Node) and obj is not Node:
                    # Check if it's defined in this module
                    if hasattr(obj, "__module__") and obj.__module__ == module_name:
                        try:
                            register_sdk_node(registry, obj)
                            definition = sdk_node_to_definition(obj)
                            registered_nodes.append(definition.type_name)
                        except NodeValidationError as e:
                            # Log error but continue with other nodes
                            print(f"Warning: Failed to register {name}: {e}")
                            continue
            
        except Exception as e:
            print(f"Warning: Failed to load nodes from {py_file}: {e}")
            continue
    
    return registered_nodes


def get_sdk_nodes(registry: NodeRegistry) -> Dict[str, NodeDefinition]:
    """
    Get all SDK nodes from the registry.
    
    Args:
        registry: The NodeRegistry
        
    Returns:
        Dictionary mapping type_name to NodeDefinition for all SDK nodes
    """
    sdk_nodes: Dict[str, NodeDefinition] = {}
    
    for type_name, definition in registry._definitions.items():
        if is_sdk_node(definition):
            sdk_nodes[type_name] = definition
    
    return sdk_nodes

