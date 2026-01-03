"""
Converter to transform SDK node classes to NodeDefinition objects.

This allows SDK nodes to integrate seamlessly with the existing node system.
"""

from typing import Dict, List, Optional

from ..nodes import NodeDefinition, PortSpec, PortDirection
from .base import Node
from .metadata import parse_node_class
from .validation import validate_node_class
from .exceptions import NodeValidationError


def sdk_node_to_definition(node_cls: type) -> NodeDefinition:
    """
    Convert an SDK node class to a NodeDefinition.
    
    Args:
        node_cls: A Node subclass
        
    Returns:
        NodeDefinition object compatible with the existing node system
        
    Raises:
        NodeValidationError: If the node class is invalid
    """
    # Validate the node class first
    is_valid, error = validate_node_class(node_cls)
    if not is_valid:
        raise NodeValidationError(f"Invalid node class: {error}")
    
    # Parse the node class
    metadata = parse_node_class(node_cls)
    
    # Convert inputs to PortSpec list
    inputs: List[PortSpec] = []
    for name, input_def in metadata["inputs"].items():
        inputs.append(PortSpec(
            name=name,
            data_type=input_def.type,
            direction=PortDirection.INPUT
        ))
    
    # Convert outputs to PortSpec list
    outputs: List[PortSpec] = []
    for name, output_def in metadata["outputs"].items():
        outputs.append(PortSpec(
            name=name,
            data_type=output_def.type,
            direction=PortDirection.OUTPUT
        ))
    
    # Get node name and category
    node_name = metadata["name"]
    category = metadata["category"]
    
    # Create NodeDefinition
    # Store SDK metadata in a way that can be retrieved later
    # We'll use a special prefix for SDK nodes in type_name
    # Convert class name to snake_case and add sdk_ prefix
    type_name = f"sdk_{node_name.lower().replace(' ', '_').replace('-', '_')}"
    
    # Ensure type_name is unique by checking against existing definitions
    # This is a simple approach - in practice, we might want to handle conflicts better
    
    definition = NodeDefinition(
        type_name=type_name,
        display_name=node_name,
        category=category,
        inputs=inputs,
        outputs=outputs,
        supports_dynamic_outputs=False,  # SDK nodes don't support dynamic ports yet
        supports_dynamic_inputs=False,
    )
    
    # Store the SDK class reference for later execution
    # We'll attach it as a private attribute
    definition._sdk_class = node_cls  # type: ignore
    definition._sdk_metadata = metadata  # type: ignore
    
    return definition


def is_sdk_node(definition: NodeDefinition) -> bool:
    """
    Check if a NodeDefinition is an SDK node.
    
    Args:
        definition: A NodeDefinition
        
    Returns:
        True if this is an SDK node, False otherwise
    """
    return hasattr(definition, "_sdk_class")


def get_sdk_class(definition: NodeDefinition) -> Optional[type]:
    """
    Get the SDK node class from a NodeDefinition.
    
    Args:
        definition: A NodeDefinition (must be an SDK node)
        
    Returns:
        The Node class, or None if not an SDK node
    """
    if is_sdk_node(definition):
        return getattr(definition, "_sdk_class", None)
    return None


def get_sdk_metadata(definition: NodeDefinition) -> Optional[Dict]:
    """
    Get the SDK metadata from a NodeDefinition.
    
    Args:
        definition: A NodeDefinition (must be an SDK node)
        
    Returns:
        The metadata dict, or None if not an SDK node
    """
    if is_sdk_node(definition):
        return getattr(definition, "_sdk_metadata", None)
    return None

