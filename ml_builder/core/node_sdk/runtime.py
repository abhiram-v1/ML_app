"""
Runtime execution engine for SDK nodes.

This module handles the execution of SDK nodes with proper isolation.
SDK nodes receive ONLY:
- Input values from connected ports
- Control values from node properties

SDK nodes do NOT have access to:
- The graph model
- The pipeline executor
- Other nodes
- (Future) File system, network, threading
"""

from typing import Any, Dict, Optional, Tuple

from ..nodes import NodeInstance
from .base import Node
from .converter import is_sdk_node, get_sdk_class, get_sdk_metadata
from .exceptions import NodeExecutionError, NodeValidationError
from .controls import Slider, Checkbox, Dropdown


class SDKExecutionContext:
    """
    Execution context for SDK nodes.
    
    This class encapsulates what an SDK node has access to during execution.
    It provides a controlled environment that can be extended for sandboxing.
    """
    
    def __init__(
        self,
        node_instance: NodeInstance,
        input_values: Dict[str, Any],
    ):
        self.node_instance = node_instance
        self.input_values = input_values
        self._sdk_class: Optional[type] = None
        self._sdk_metadata: Optional[Dict] = None
        
        # Load SDK class and metadata
        if is_sdk_node(node_instance.definition):
            self._sdk_class = get_sdk_class(node_instance.definition)
            self._sdk_metadata = get_sdk_metadata(node_instance.definition)
    
    @property
    def sdk_class(self) -> Optional[type]:
        """Get the SDK node class."""
        return self._sdk_class
    
    @property
    def metadata(self) -> Optional[Dict]:
        """Get the SDK node metadata."""
        return self._sdk_metadata
    
    def get_control_values(self) -> Dict[str, Any]:
        """
        Extract control values from node properties.
        
        Converts string properties to appropriate types based on control definitions.
        """
        if not self._sdk_metadata:
            return {}
        
        control_values: Dict[str, Any] = {}
        controls = self._sdk_metadata.get("controls", {})
        properties = self.node_instance.properties
        
        for control_name, control in controls.items():
            raw_value = properties.get(control_name)
            
            if isinstance(control, Slider):
                # Convert to float or int
                try:
                    if raw_value is not None:
                        value = float(raw_value)
                    else:
                        value = control.default
                    
                    # Clamp to valid range
                    value = max(control.min, min(control.max, value))
                    
                    # Convert to int if step is >= 1 and all values are integers
                    if control.step >= 1 and value == int(value):
                        value = int(value)
                    
                    control_values[control_name] = value
                except (ValueError, TypeError):
                    control_values[control_name] = control.default
                    
            elif isinstance(control, Checkbox):
                # Convert to boolean
                if raw_value is not None:
                    control_values[control_name] = raw_value.lower() == "true"
                else:
                    control_values[control_name] = control.default
                    
            elif isinstance(control, Dropdown):
                # Use string value, validate against options
                if raw_value is not None and raw_value in control.options:
                    control_values[control_name] = raw_value
                else:
                    control_values[control_name] = control.default
            else:
                # Unknown control type, use raw value
                control_values[control_name] = raw_value
        
        return control_values


def execute_sdk_node(
    instance: NodeInstance,
    inputs: Dict[str, Any],
) -> Tuple[bool, Optional[Dict[str, Any]], Optional[str]]:
    """
    Execute an SDK node with proper isolation.
    
    This is the main entry point for SDK node execution.
    
    Args:
        instance: The NodeInstance to execute
        inputs: Dictionary of input values (from connected ports)
        
    Returns:
        Tuple of (success, outputs_dict, error_message)
        - success: True if execution succeeded
        - outputs_dict: Dictionary mapping output names to values
        - error_message: Error message if execution failed
    """
    # Validate this is an SDK node
    if not is_sdk_node(instance.definition):
        return False, None, "Not an SDK node"
    
    # Create execution context
    context = SDKExecutionContext(instance, inputs)
    
    if context.sdk_class is None:
        return False, None, "SDK class not found"
    
    if context.metadata is None:
        return False, None, "SDK metadata not found"
    
    # Get control values
    control_values = context.get_control_values()
    
    # Prepare kwargs for run()
    # Combine input values and control values
    run_kwargs: Dict[str, Any] = {}
    
    # Add input values
    # Handle dataframe inputs specially - extract data from payload dict if needed
    for input_name, input_def in context.metadata.get("inputs", {}).items():
        if input_name in inputs:
            value = inputs[input_name]
            
            # For dataframe inputs, handle payload structure
            # Also handle 'any' type if it looks like a dataframe payload (seamless integration)
            should_unwrap = input_def.type == "dataframe" or input_def.type == "any"
            
            if should_unwrap and isinstance(value, dict) and "data" in value:
                # Check if it looks like a payload (has 'data')
                # For 'any', we only unwrap if 'data' is a dataframe/series/array to avoid unwrapping generic dicts
                data_obj = value["data"]
                is_data_object = hasattr(data_obj, "shape") or hasattr(data_obj, "iloc") # DataFrame/Series/Array check
                
                if input_def.type == "dataframe" or is_data_object:
                    run_kwargs[input_name] = data_obj
                else:
                    run_kwargs[input_name] = value
            else:
                run_kwargs[input_name] = value
        elif input_def.required:
            return False, None, f"Required input '{input_name}' not connected"
        # Optional inputs that aren't connected are not passed
    
    # Add control values
    run_kwargs.update(control_values)
    
    # Execute the node
    try:
        # Create a fresh instance of the node class
        node_obj = context.sdk_class()
        
        # Call run() with collected arguments
        result = node_obj.run(**run_kwargs)
        
        # Process the result
        outputs = context.metadata.get("outputs", {})
        
        if len(outputs) == 1:
            # Single output: result is the value directly
            output_name = list(outputs.keys())[0]
            return True, {output_name: result}, None
        
        elif len(outputs) > 1:
            # Multiple outputs: result must be a dict
            if not isinstance(result, dict):
                return False, None, (
                    f"Node has {len(outputs)} outputs but run() returned "
                    f"{type(result).__name__} instead of dict"
                )
            
            # Validate all outputs are present
            output_dict: Dict[str, Any] = {}
            for output_name in outputs.keys():
                if output_name not in result:
                    return False, None, f"Missing output '{output_name}' in return value"
                output_dict[output_name] = result[output_name]
            
            return True, output_dict, None
        
        else:
            # No outputs defined (unusual but valid)
            return True, {}, None
            
    except Exception as e:
        # Capture any execution error
        return False, None, f"Execution error: {str(e)}"


def validate_sdk_inputs(
    instance: NodeInstance,
    inputs: Dict[str, Any],
) -> Tuple[bool, Optional[str]]:
    """
    Validate that all required inputs are provided before execution.
    
    Args:
        instance: The NodeInstance to validate
        inputs: Dictionary of available input values
        
    Returns:
        Tuple of (is_valid, error_message)
    """
    if not is_sdk_node(instance.definition):
        return False, "Not an SDK node"
    
    metadata = get_sdk_metadata(instance.definition)
    if metadata is None:
        return False, "SDK metadata not found"
    
    # Check required inputs
    for input_name, input_def in metadata.get("inputs", {}).items():
        if input_def.required and input_name not in inputs:
            return False, f"Required input '{input_name}' not connected"
    
    return True, None

