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
    
    # Track original payloads for metadata passthrough
    # This allows SDK nodes to inherit metadata from inputs for seamless integration
    original_payloads: Dict[str, Dict[str, Any]] = {}
    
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
                    # Store original payload for metadata passthrough
                    original_payloads[input_name] = value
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
        
        # Determine inherited metadata from the first dataframe input payload
        inherited_metadata = {}
        for payload in original_payloads.values():
            if isinstance(payload, dict):
                inherited_metadata = {
                    "target": payload.get("target"),
                    "problem_type": payload.get("problem_type"),
                    "dataset_id": payload.get("dataset_id"),
                    "dataset_name": payload.get("dataset_name"),
                    "raw_schema": payload.get("raw_schema"),
                    "preprocessors": payload.get("preprocessors", []),
                }
                break
        
        if len(outputs) == 1:
            # Single output: result is the value directly
            output_name = list(outputs.keys())[0]
            output_def = list(outputs.values())[0]
            wrapped_result = _wrap_output_value(result, output_def, inherited_metadata)
            return True, {output_name: wrapped_result}, None
        
        elif len(outputs) > 1:
            # Multiple outputs: result must be a dict
            if not isinstance(result, dict):
                return False, None, (
                    f"Node has {len(outputs)} outputs but run() returned "
                    f"{type(result).__name__} instead of dict"
                )
            
            # Validate all outputs are present and wrap them appropriately
            output_dict: Dict[str, Any] = {}
            for output_name, output_def in outputs.items():
                if output_name not in result:
                    return False, None, f"Missing output '{output_name}' in return value"
                output_dict[output_name] = _wrap_output_value(result[output_name], output_def, inherited_metadata)
            
            return True, output_dict, None
        
        else:
            # No outputs defined (unusual but valid)
            return True, {}, None
            
    except Exception as e:
        # Capture any execution error
        return False, None, f"Execution error: {str(e)}"


def _wrap_output_value(value: Any, output_def: Any, inherited_metadata: Dict[str, Any]) -> Any:
    """
    Wrap an output value in the appropriate payload format for seamless integration
    with built-in nodes.
    
    Built-in nodes expect:
    - DataFrame outputs: {"data": df, "target": ..., "problem_type": ..., ...}
    - Model outputs: {"estimator": model, "y_pred": ..., ...}
    - Other types: passed through as-is
    
    Args:
        value: The raw output value from the SDK node
        output_def: The Output definition (has .type attribute)
        inherited_metadata: Metadata inherited from input payloads
        
    Returns:
        The wrapped value in the appropriate format
    """
    output_type = getattr(output_def, "type", "any")
    
    # Check if value is a DataFrame or Series
    is_dataframe = hasattr(value, "iloc") and hasattr(value, "columns")  # DataFrame
    is_series = hasattr(value, "iloc") and not hasattr(value, "columns")  # Series
    is_ndarray = hasattr(value, "shape") and hasattr(value, "dtype") and not (is_dataframe or is_series)
    
    # DataFrame output: wrap in payload format
    if output_type == "dataframe" or (output_type == "any" and is_dataframe):
        if is_dataframe:
            # Already a DataFrame - wrap it
            return {
                "data": value,
                "target": inherited_metadata.get("target"),
                "problem_type": inherited_metadata.get("problem_type"),
                "dataset_id": inherited_metadata.get("dataset_id"),
                "dataset_name": inherited_metadata.get("dataset_name"),
                "raw_schema": inherited_metadata.get("raw_schema"),
                "preprocessors": inherited_metadata.get("preprocessors", []),
            }
        elif isinstance(value, dict) and "data" in value:
            # Already wrapped - pass through but merge metadata
            merged = {**inherited_metadata, **value}
            return merged
        else:
            # Not a DataFrame but typed as one - pass through
            return value
    
    # Model output: ensure it has proper structure
    elif output_type == "model":
        if isinstance(value, dict):
            # Already a dict - ensure required fields are present
            if "estimator" not in value and hasattr(value.get("model"), "fit"):
                # User returned {"model": sklearn_model, ...} - normalize
                value["estimator"] = value.pop("model", None)
            
            # Merge inherited metadata if not present
            if "problem_type" not in value:
                value["problem_type"] = inherited_metadata.get("problem_type")
            if "dataset_id" not in value:
                value["dataset_id"] = inherited_metadata.get("dataset_id")
            if "dataset_name" not in value:
                value["dataset_name"] = inherited_metadata.get("dataset_name")
            if "raw_schema" not in value:
                value["raw_schema"] = inherited_metadata.get("raw_schema")
                
            return value
        elif hasattr(value, "fit"):  # Looks like a sklearn-like model
            # Wrap bare model in payload format
            return {
                "estimator": value,
                "problem_type": inherited_metadata.get("problem_type"),
                "dataset_id": inherited_metadata.get("dataset_id"),
                "dataset_name": inherited_metadata.get("dataset_name"),
                "raw_schema": inherited_metadata.get("raw_schema"),
            }
        else:
            return value
    
    # Any type: check if it looks like a DataFrame and wrap it
    elif output_type == "any":
        if is_dataframe:
            return {
                "data": value,
                "target": inherited_metadata.get("target"),
                "problem_type": inherited_metadata.get("problem_type"),
                "dataset_id": inherited_metadata.get("dataset_id"),
                "dataset_name": inherited_metadata.get("dataset_name"),
                "raw_schema": inherited_metadata.get("raw_schema"),
                "preprocessors": inherited_metadata.get("preprocessors", []),
            }
        else:
            # Pass through as-is
            return value
    
    # Other types: pass through
    else:
        return value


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

