"""
UI control definitions for the Node SDK.

Controls define the user interface elements for node parameters.
"""

from typing import Any, List, Optional, Union


class Slider:
    """
    Defines a slider control for numeric input.
    
    Args:
        min: Minimum value
        max: Maximum value
        step: Step size (default: 1.0)
        default: Default value (default: min)
        label: Optional display label (defaults to attribute name)
    
    Example:
        class MyNode(Node):
            factor = Slider(min=0.1, max=10.0, step=0.1, default=1.0)
    """
    
    def __init__(
        self,
        min: Union[int, float],
        max: Union[int, float],
        step: Union[int, float] = 1.0,
        default: Optional[Union[int, float]] = None,
        label: Optional[str] = None
    ) -> None:
        self.min = float(min)
        self.max = float(max)
        self.step = float(step)
        self.default = float(default) if default is not None else self.min
        self.label = label
        
        # Validate
        if self.min >= self.max:
            raise ValueError(f"Slider min ({self.min}) must be less than max ({self.max})")
        if self.default < self.min or self.default > self.max:
            raise ValueError(f"Slider default ({self.default}) must be between min and max")
    
    def __repr__(self) -> str:
        return (
            f"Slider(min={self.min}, max={self.max}, step={self.step}, "
            f"default={self.default}, label={self.label!r})"
        )


class Checkbox:
    """
    Defines a checkbox control for boolean input.
    
    Args:
        default: Default value (default: False)
        label: Optional display label (defaults to attribute name)
    
    Example:
        class MyNode(Node):
            normalize = Checkbox(default=False)
    """
    
    def __init__(
        self,
        default: bool = False,
        label: Optional[str] = None
    ) -> None:
        self.default = bool(default)
        self.label = label
    
    def __repr__(self) -> str:
        return f"Checkbox(default={self.default}, label={self.label!r})"


class Dropdown:
    """
    Defines a dropdown control for selecting from options.
    
    Args:
        options: List of option values (strings)
        default: Default selected value (must be in options, or None)
        label: Optional display label (defaults to attribute name)
    
    Example:
        class MyNode(Node):
            method = Dropdown(
                options=["onehot", "ordinal", "frequency"],
                default="onehot"
            )
    """
    
    def __init__(
        self,
        options: List[str],
        default: Optional[str] = None,
        label: Optional[str] = None
    ) -> None:
        if not options:
            raise ValueError("Dropdown options cannot be empty")
        if not all(isinstance(opt, str) for opt in options):
            raise ValueError("All dropdown options must be strings")
        
        self.options = list(options)
        self.default = default if default in options else (options[0] if options else None)
        self.label = label
        
        if self.default is not None and self.default not in self.options:
            raise ValueError(f"Dropdown default ({self.default}) must be in options")
    
    def __repr__(self) -> str:
        return f"Dropdown(options={self.options!r}, default={self.default!r}, label={self.label!r})"


class TextArea:
    """
    Defines a multi-line text area control for longer text input.
    
    Args:
        default: Default text value (default: "")
        label: Optional display label (defaults to attribute name)
        placeholder: Optional placeholder text
        rows: Number of visible rows (default: 5)
    
    Example:
        class MyNode(Node):
            code = TextArea(
                default="# Your code here",
                placeholder="Enter Python code...",
                rows=10
            )
    """
    
    def __init__(
        self,
        default: str = "",
        label: Optional[str] = None,
        placeholder: Optional[str] = None,
        rows: int = 5
    ) -> None:
        self.default = str(default)
        self.label = label
        self.placeholder = placeholder
        self.rows = max(1, int(rows))
    
    def __repr__(self) -> str:
        return f"TextArea(default={self.default!r}, label={self.label!r}, placeholder={self.placeholder!r}, rows={self.rows})"

