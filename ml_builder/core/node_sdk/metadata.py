"""
Reflection engine for parsing SDK node classes.

Extracts inputs, outputs, controls, and run method signature from node classes.
"""

import inspect
from typing import Any, Dict, List, Optional, Tuple

from .base import Node
from .ports import Input, Output
from .controls import Slider, Checkbox, Dropdown
from .exceptions import NodeValidationError


def parse_node_class(node_cls: type) -> Dict[str, Any]:
    """
    Parse a Node subclass and extract its structure.
    
    Args:
        node_cls: A class that inherits from Node
        
    Returns:
        Dictionary with keys:
            - "inputs": Dict[str, Input] - Input port definitions
            - "outputs": Dict[str, Output] - Output port definitions
            - "controls": Dict[str, Union[Slider, Checkbox, Dropdown]] - UI controls
            - "run": Callable - The run method
            - "name": str - Node name (from __node_name__ or class name)
            - "category": str - Node category (from __category__)
            - "docstring": str - Class docstring
            
    Raises:
        NodeValidationError: If the class is invalid
    """
    # Validate it's a Node subclass
    if not issubclass(node_cls, Node):
        raise NodeValidationError(
            f"{node_cls.__name__} must inherit from Node"
        )
    
    # Check for run method
    if not hasattr(node_cls, "run"):
        raise NodeValidationError(
            f"{node_cls.__name__} must define a run() method"
        )
    
    run_method = getattr(node_cls, "run")
    if not callable(run_method):
        raise NodeValidationError(
            f"{node_cls.__name__}.run must be callable"
        )
    
    # Extract metadata
    inputs: Dict[str, Input] = {}
    outputs: Dict[str, Output] = {}
    controls: Dict[str, Any] = {}
    
    # Iterate through class attributes
    for name, value in vars(node_cls).items():
        # Skip private attributes and methods
        if name.startswith("_"):
            continue
        
        # Skip if it's a method (but not a descriptor)
        if inspect.ismethod(value) or inspect.isfunction(value):
            continue
        
        # Check for Input
        if isinstance(value, Input):
            inputs[name] = value
        # Check for Output
        elif isinstance(value, Output):
            outputs[name] = value
        # Check for Controls
        elif isinstance(value, (Slider, Checkbox, Dropdown)):
            controls[name] = value
    
    # Get node name (from __node_name__ or class name)
    node_name = getattr(node_cls, "__node_name__", None)
    if node_name is None:
        node_name = node_cls.__name__
    
    # Get category
    category = getattr(node_cls, "__category__", "Custom")
    
    # Get docstring
    docstring = inspect.getdoc(node_cls) or ""
    
    return {
        "inputs": inputs,
        "outputs": outputs,
        "controls": controls,
        "run": run_method,
        "name": node_name,
        "category": category,
        "docstring": docstring,
        "class": node_cls,
    }


def get_run_signature(node_cls: type) -> inspect.Signature:
    """
    Get the signature of the run method.
    
    Args:
        node_cls: A Node subclass
        
    Returns:
        inspect.Signature object
    """
    run_method = getattr(node_cls, "run")
    return inspect.signature(run_method)


def validate_run_signature(
    node_cls: type,
    inputs: Dict[str, Input],
    controls: Dict[str, Any]
) -> Tuple[bool, Optional[str]]:
    """
    Validate that the run() method signature matches declared inputs and controls.
    
    Args:
        node_cls: The Node subclass
        inputs: Dictionary of Input definitions
        controls: Dictionary of control definitions
        
    Returns:
        Tuple of (is_valid, error_message)
    """
    try:
        signature = get_run_signature(node_cls)
    except Exception as e:
        return False, f"Failed to get run() signature: {e}"
    
    # Check if **kwargs is present (VAR_KEYWORD parameter)
    has_kwargs = any(
        param.kind == inspect.Parameter.VAR_KEYWORD
        for param in signature.parameters.values()
    )
    
    # Get parameter names (excluding self)
    param_names = set(signature.parameters.keys())
    param_names.discard("self")  # Remove 'self' if present
    
    # Expected parameters: all inputs + all controls
    expected_params = set(inputs.keys()) | set(controls.keys())
    
    # If **kwargs is present, it can accept all parameters, so validation passes
    if has_kwargs:
        # Still check for extra parameters that aren't expected (warn but allow)
        extra = param_names - expected_params
        # Remove **kwargs from extra (it's allowed)
        extra.discard("kwargs")
        if extra:
            # Extra parameters are allowed if **kwargs exists
            pass
        return True, None
    
    # No **kwargs - must have all parameters explicitly
    # Check for missing parameters
    missing = expected_params - param_names
    if missing:
        return False, f"run() method missing parameters: {missing}. Consider using **kwargs to accept all parameters."
    
    # Check for extra parameters
    extra = param_names - expected_params
    if extra:
        return False, f"run() method has unexpected parameters: {extra}"
    
    return True, None

