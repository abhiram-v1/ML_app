"""
UI Generator for SDK nodes.

Converts SDK node controls to PROPERTY_SCHEMAS entries compatible with the existing UI system.
"""

from typing import Dict, Any, Optional

from ..nodes import NodeDefinition
from .converter import is_sdk_node, get_sdk_metadata
from .controls import Slider, Checkbox, Dropdown, TextArea

# Import PropertyField with try/except to handle cases where UI isn't available
try:
    from ...ui.widgets import PropertyField
except ImportError:
    # Fallback for testing or when UI isn't available
    from dataclasses import dataclass
    from typing import Optional
    
    @dataclass
    class PropertyField:  # type: ignore
        label: str
        default: str
        options: Optional[list[str]] = None
        required: bool = False


# Store metadata for SDK node properties (min/max/step for sliders)
# This is used by the UI to create proper controls
_SDK_PROPERTY_METADATA: Dict[str, Dict[str, Dict[str, Any]]] = {}


def generate_property_schema(definition: NodeDefinition) -> Dict[str, PropertyField]:
    """
    Generate a property schema for an SDK node definition.
    
    Args:
        definition: A NodeDefinition (must be an SDK node)
        
    Returns:
        Dictionary mapping property names to PropertyField objects
    """
    if not is_sdk_node(definition):
        return {}
    
    metadata = get_sdk_metadata(definition)
    if metadata is None:
        return {}
    
    schema: Dict[str, PropertyField] = {}
    type_name = definition.type_name
    
    # Initialize metadata storage for this node type
    if type_name not in _SDK_PROPERTY_METADATA:
        _SDK_PROPERTY_METADATA[type_name] = {}
    
    # Convert controls to PropertyField objects
    for control_name, control in metadata["controls"].items():
        if isinstance(control, Slider):
            # Slider → numeric property
            # Store min/max/step in metadata for UI to use
            # Determine if this is a float slider
            is_float = (
                control.step < 1.0 or
                control.min != int(control.min) or
                control.max != int(control.max) or
                (control.default is not None and control.default != int(control.default))
            )
            
            _SDK_PROPERTY_METADATA[type_name][control_name] = {
                "min": control.min,
                "max": control.max,
                "step": control.step,
                "is_float": is_float,
            }
            
            # Determine decimals based on step
            decimals = 0
            if control.step < 1.0:
                decimals = len(str(control.step).split('.')[-1]) if '.' in str(control.step) else 2
            elif control.step < 1:
                decimals = 2
            
            schema[control_name] = PropertyField(
                label=control.label or control_name.replace('_', ' ').title(),
                default=str(control.default),
                options=None,  # Sliders don't have options
                required=False,  # Controls are always optional (have defaults)
            )
            
        elif isinstance(control, Checkbox):
            # Checkbox → boolean dropdown
            schema[control_name] = PropertyField(
                label=control.label or control_name.replace('_', ' ').title(),
                default="true" if control.default else "false",
                options=["true", "false"],
                required=False,
            )
            
        elif isinstance(control, Dropdown):
            # Dropdown → dropdown with options
            schema[control_name] = PropertyField(
                label=control.label or control_name.replace('_', ' ').title(),
                default=control.default or (control.options[0] if control.options else ""),
                options=control.options,
                required=False,
            )
        
        elif isinstance(control, TextArea):
            # TextArea → text property (multi-line)
            # Store metadata for UI to render as textarea
            _SDK_PROPERTY_METADATA[type_name][control_name] = {
                "type": "textarea",
                "rows": control.rows,
                "placeholder": control.placeholder,
            }
            
            schema[control_name] = PropertyField(
                label=control.label or control_name.replace('_', ' ').title(),
                default=control.default,
                options=None,
                required=False,
            )
    
    return schema


def get_sdk_property_metadata(type_name: str, property_name: str) -> Optional[Dict[str, Any]]:
    """
    Get metadata for an SDK node property (e.g., min/max/step for sliders).
    
    Args:
        type_name: The node type name
        property_name: The property name
        
    Returns:
        Metadata dict (e.g., {"min": 0.1, "max": 10.0, "step": 0.1}) or None
    """
    return _SDK_PROPERTY_METADATA.get(type_name, {}).get(property_name)


def generate_all_sdk_schemas(registry) -> Dict[str, Dict[str, PropertyField]]:
    """
    Generate property schemas for all SDK nodes in a registry.
    
    Args:
        registry: A NodeRegistry
    
    Returns:
        Dictionary mapping node type names to property schemas
    """
    from .converter import is_sdk_node
    
    all_schemas: Dict[str, Dict[str, PropertyField]] = {}
    
    # Get SDK nodes directly from registry by checking is_sdk_node
    for type_name, definition in registry._definitions.items():
        if is_sdk_node(definition):
            schema = generate_property_schema(definition)
            if schema:
                all_schemas[type_name] = schema
    
    return all_schemas


def merge_sdk_schemas_into_property_schemas(registry) -> None:
    """
    Merge SDK node property schemas into the global PROPERTY_SCHEMAS.
    
    This should be called after SDK nodes are registered to make their
    properties available in the UI.
    
    Args:
        registry: A NodeRegistry containing SDK nodes
    """
    from ..ui.widgets import PROPERTY_SCHEMAS
    
    sdk_schemas = generate_all_sdk_schemas(registry)
    PROPERTY_SCHEMAS.update(sdk_schemas)

