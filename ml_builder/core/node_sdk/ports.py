"""
Port definitions for the Node SDK.

Ports define the inputs and outputs of a node.
"""

from typing import Optional


class Input:
    """
    Defines an input port for a node.
    
    Args:
        type: The data type this input accepts (e.g., "DataFrame", "any", "number")
        required: Whether this input is required (default: True)
        label: Optional display label (defaults to attribute name)
    
    Example:
        class MyNode(Node):
            data = Input(type="DataFrame")
            optional_data = Input(type="DataFrame", required=False)
    """
    
    def __init__(
        self,
        type: str,
        required: bool = True,
        label: Optional[str] = None
    ) -> None:
        self.type = type
        self.required = required
        self.label = label
    
    def __repr__(self) -> str:
        return f"Input(type={self.type!r}, required={self.required}, label={self.label!r})"


class Output:
    """
    Defines an output port for a node.
    
    Args:
        type: The data type this output produces (e.g., "DataFrame", "any", "model")
        label: Optional display label (defaults to attribute name)
    
    Example:
        class MyNode(Node):
            result = Output(type="DataFrame")
            metadata = Output(type="any")
    """
    
    def __init__(
        self,
        type: str,
        label: Optional[str] = None
    ) -> None:
        self.type = type
        self.label = label
    
    def __repr__(self) -> str:
        return f"Output(type={self.type!r}, label={self.label!r})"

