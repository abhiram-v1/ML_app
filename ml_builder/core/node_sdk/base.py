"""
Base Node class for the Node SDK.

All custom nodes must inherit from this class and implement the run() method.
"""

from typing import Any, Dict, Optional


class Node:
    """
    Base class for all SDK nodes.
    
    Users define custom nodes by inheriting from this class and declaring:
    - Input attributes (using Input class)
    - Output attributes (using Output class)
    - Control attributes (using Slider, Checkbox, Dropdown)
    - A run() method that implements the node's logic
    
    Example:
        class ScaleFeatures(Node):
            data = Input(type="DataFrame")
            factor = Slider(min=0.1, max=10.0, default=1.0)
            output = Output(type="DataFrame")
            
            def run(self, data, factor):
                return data * factor
    """
    
    # Metadata attributes (can be overridden in subclasses)
    __node_name__: Optional[str] = None
    __category__: str = "Custom"
    
    def run(self, **kwargs) -> Any:
        """
        Execute the node's logic.
        
        This method must be implemented by subclasses. It receives:
        - Input values from connected nodes (as keyword arguments matching Input names)
        - Control values from UI (as keyword arguments matching control names)
        
        Returns:
            The output value(s). If multiple outputs are declared, return a dict
            mapping output names to values. If a single output, return the value directly.
            
        Raises:
            NotImplementedError: If not implemented by subclass
        """
        raise NotImplementedError(
            f"{self.__class__.__name__}.run() must be implemented"
        )

