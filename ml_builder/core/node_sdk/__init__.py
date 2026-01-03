"""
Node Definition SDK (NDS)

A declarative SDK for defining custom nodes in Aurora ML Builder.
Users define nodes using Python classes, and the engine automatically
generates UI, ports, validates connections, and executes logic.
"""

from .base import Node
from .ports import Input, Output
from .controls import Slider, Checkbox, Dropdown
from .exceptions import (
    NodeSDKError,
    NodeValidationError,
    NodeExecutionError,
    PortTypeMismatchError,
)
from .registry import (
    register_sdk_node,
    load_sdk_module,
    scan_sdk_directory,
    get_sdk_nodes,
)
from .converter import (
    sdk_node_to_definition,
    is_sdk_node,
    get_sdk_class,
    get_sdk_metadata,
)
from .ui_generator import (
    generate_property_schema,
    generate_all_sdk_schemas,
    merge_sdk_schemas_into_property_schemas,
    get_sdk_property_metadata,
)
from .runtime import (
    execute_sdk_node,
    validate_sdk_inputs,
    SDKExecutionContext,
)
from .code_to_node import analyze_code_to_node
from .dynamic_registry import (
    DynamicNodeRegistry,
    set_dynamic_registry,
    get_dynamic_registry,
)

__all__ = [
    "Node",
    "Input",
    "Output",
    "Slider",
    "Checkbox",
    "Dropdown",
    "NodeSDKError",
    "NodeValidationError",
    "NodeExecutionError",
    "PortTypeMismatchError",
    "register_sdk_node",
    "load_sdk_module",
    "scan_sdk_directory",
    "get_sdk_nodes",
    "sdk_node_to_definition",
    "is_sdk_node",
    "get_sdk_class",
    "get_sdk_metadata",
    "generate_property_schema",
    "generate_all_sdk_schemas",
    "merge_sdk_schemas_into_property_schemas",
    "get_sdk_property_metadata",
    "execute_sdk_node",
    "validate_sdk_inputs",
    "SDKExecutionContext",
    "analyze_code_to_node",
    "DynamicNodeRegistry",
    "set_dynamic_registry",
    "get_dynamic_registry",
]

