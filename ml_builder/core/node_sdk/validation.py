"""
Validation system for Node SDK.

Validates node classes, connections, and execution parameters.
"""

from typing import Any, Dict, List, Optional, Set, Tuple

from .base import Node
from .ports import Input, Output
from .exceptions import (
    NodeValidationError,
    PortTypeMismatchError,
    NodeExecutionError,
)
from .metadata import parse_node_class, validate_run_signature


def validate_node_class(node_cls: type) -> Tuple[bool, Optional[str]]:
    """
    Validate that a node class is properly structured.
    
    Args:
        node_cls: A class that should inherit from Node
        
    Returns:
        Tuple of (is_valid, error_message)
    """
    # Check inheritance
    if not issubclass(node_cls, Node):
        return False, f"{node_cls.__name__} must inherit from Node"
    
    # Parse the class
    try:
        metadata = parse_node_class(node_cls)
    except NodeValidationError as e:
        return False, str(e)
    
    # Check for at least one output
    if not metadata["outputs"]:
        return False, f"{node_cls.__name__} must have at least one Output"
    
    # Validate run signature
    is_valid, error = validate_run_signature(
        node_cls,
        metadata["inputs"],
        metadata["controls"]
    )
    if not is_valid:
        return False, error
    
    return True, None


def validate_connection(
    source_type: str,
    target_type: str,
    source_name: str = "source",
    target_name: str = "target"
) -> Tuple[bool, Optional[str]]:
    """
    Validate that two port types are compatible for connection.
    
    Args:
        source_type: Type of the source port
        target_type: Type of the target port
        source_name: Name of source port (for error messages)
        target_name: Name of target port (for error messages)
        
    Returns:
        Tuple of (is_valid, error_message)
    """
    # Exact match
    if source_type == target_type:
        return True, None
    
    # "any" accepts anything
    if target_type == "any":
        return True, None
    
    # "any" can connect to anything (but warn)
    if source_type == "any":
        return True, None  # Allow but could warn
    
    # Type mismatch
    return False, (
        f"Type mismatch: {source_name} ({source_type}) cannot connect to "
        f"{target_name} ({target_type})"
    )


def validate_execution(
    node_cls: type,
    provided_inputs: Dict[str, Any],
    provided_controls: Dict[str, Any]
) -> Tuple[bool, Optional[str]]:
    """
    Validate that all required inputs and controls are provided for execution.
    
    Args:
        node_cls: The Node subclass to execute
        provided_inputs: Dictionary of input values (from connections)
        provided_controls: Dictionary of control values (from UI)
        
    Returns:
        Tuple of (is_valid, error_message)
    """
    try:
        metadata = parse_node_class(node_cls)
    except NodeValidationError as e:
        return False, f"Invalid node class: {e}"
    
    # Check required inputs
    for input_name, input_def in metadata["inputs"].items():
        if input_def.required and input_name not in provided_inputs:
            return False, f"Required input '{input_name}' is missing"
    
    # Check all controls are provided (controls are always required)
    for control_name in metadata["controls"].keys():
        if control_name not in provided_controls:
            return False, f"Required control '{control_name}' is missing"
    
    return True, None


def validate_outputs(
    node_cls: type,
    return_value: Any
) -> Tuple[bool, Optional[str], Dict[str, Any]]:
    """
    Validate that the return value matches declared outputs.
    
    Args:
        node_cls: The Node subclass that was executed
        return_value: The value returned by run()
        
    Returns:
        Tuple of (is_valid, error_message, output_dict)
        output_dict maps output names to values
    """
    try:
        metadata = parse_node_class(node_cls)
    except NodeValidationError as e:
        return False, f"Invalid node class: {e}", {}
    
    outputs = metadata["outputs"]
    num_outputs = len(outputs)
    
    if num_outputs == 0:
        return False, "Node has no outputs declared", {}
    
    # Single output: return value directly
    if num_outputs == 1:
        output_name = list(outputs.keys())[0]
        return True, None, {output_name: return_value}
    
    # Multiple outputs: must return a dict
    if not isinstance(return_value, dict):
        return False, (
            f"Node has {num_outputs} outputs but run() returned "
            f"{type(return_value).__name__} instead of dict"
        ), {}
    
    # Check all outputs are present
    missing = set(outputs.keys()) - set(return_value.keys())
    if missing:
        return False, f"Missing output values: {missing}", {}
    
    # Check for extra outputs (warn but allow)
    extra = set(return_value.keys()) - set(outputs.keys())
    if extra:
        # Allow extra outputs but could log a warning
        pass
    
    return True, None, return_value


def get_required_inputs(node_cls: type) -> Set[str]:
    """
    Get the set of required input names for a node class.
    
    Args:
        node_cls: The Node subclass
        
    Returns:
        Set of required input names
    """
    try:
        metadata = parse_node_class(node_cls)
    except NodeValidationError:
        return set()
    
    return {
        name for name, input_def in metadata["inputs"].items()
        if input_def.required
    }

