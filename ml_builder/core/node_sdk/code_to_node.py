"""
Code to Node Transformer

Analyzes Python code from python_code nodes and automatically generates
SDK node classes with inputs, outputs, and parameters extracted from the code.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

from .base import Node
from .ports import Input, Output
from .controls import Slider, Checkbox, Dropdown
from .exceptions import NodeValidationError
from .function_parser import parse_function_based_code


class CodeAnalyzer:
    """Analyzes Python code to extract inputs, outputs, and parameters."""
    
    def __init__(self, code: str):
        self.code = code
        self.inputs: Dict[str, Dict[str, Any]] = {}
        self.outputs: Dict[str, Dict[str, Any]] = {}
        self.parameters: Dict[str, Dict[str, Any]] = {}
        self.node_name: Optional[str] = None
        self.category: str = "Custom"
        self.code_body: Optional[str] = None
        self.is_function_based: bool = False
    
    def analyze(self) -> Dict[str, Any]:
        """Analyze the code and return extracted metadata using function-based parsing only."""
        # Use function-based parsing (required - no comment syntax fallback)
        func_result = parse_function_based_code(self.code)
        if func_result.get("is_function_based"):
            self.is_function_based = True
            self.node_name = func_result.get("node_name")
            self.category = func_result.get("category", "Custom")
            self.code_body = func_result.get("code_body")
            
            # Convert lists to dicts for compatibility
            for inp in func_result.get("inputs", []):
                self.inputs[inp["name"]] = {k: v for k, v in inp.items() if k != "name"}
            for out in func_result.get("outputs", []):
                self.outputs[out["name"]] = {k: v for k, v in out.items() if k != "name"}
            for param in func_result.get("parameters", []):
                self.parameters[param["name"]] = {k: v for k, v in param.items() if k != "name"}
            
            return {
                "node_name": self.node_name,
                "category": self.category,
                "inputs": self.inputs,
                "outputs": self.outputs,
                "parameters": self.parameters,
                "code_body": self.code_body,
                "is_function_based": True,
            }
        
        # Function-based syntax not found - raise error
        raise NodeValidationError(
            "Code must use function-based syntax. Define a class inheriting from Node "
            "or a function decorated with @node. See examples for proper syntax."
        )


class CodeToNodeGenerator:
    """Generates SDK node class from analyzed code."""
    
    def __init__(self, code: str, metadata: Dict[str, Any]):
        self.code = code
        self.metadata = metadata
        self.node_name = metadata.get("node_name", "Custom Node")
        self.category = metadata.get("category", "Custom")
        self.inputs = metadata.get("inputs", {})
        self.outputs = metadata.get("outputs", {})
        self.parameters = metadata.get("parameters", {})
    
    def generate_node_class(self) -> str:
        """Generate Python code for an SDK node class."""
        class_name = self._sanitize_class_name(self.node_name)
        
        # Build class definition
        lines = [
            f'"""',
            f'{self.node_name} - Auto-generated from Python Code node',
            f'"""',
            '',
            'from ml_builder.core.node_sdk import Node, Input, Output, Slider, Checkbox, Dropdown',
            'from typing import Any, Dict',
            'import pandas as pd',
            'import numpy as np',
            '',
            '',
            f'class {class_name}(Node):',
            f'    """{self.node_name}"""',
            '',
            f'    __node_name__ = "{self.node_name}"',
            f'    __category__ = "{self.category}"',
            '',
        ]
        
        # Add inputs
        if self.inputs:
            lines.append('    # ========== INPUTS ==========')
            for input_name, input_info in self.inputs.items():
                input_type = input_info.get("type", "any")
                required = input_info.get("required", True)
                lines.append(
                    f'    {input_name} = Input(type="{input_type}", required={required})'
                )
            lines.append('')
        
        # Add outputs
        if self.outputs:
            lines.append('    # ========== OUTPUTS ==========')
            for output_name, output_info in self.outputs.items():
                output_type = output_info.get("type", "any")
                lines.append(f'    {output_name} = Output(type="{output_type}")')
            lines.append('')
        
        # Add parameters (controls)
        if self.parameters:
            lines.append('    # ========== CONTROLS (Parameters) ==========')
            for param_name, param_info in self.parameters.items():
                param_type = param_info.get("type")
                
                if param_type == "slider":
                    min_val = param_info.get("min", 0)
                    max_val = param_info.get("max", 100)
                    step = param_info.get("step", 1.0)
                    default = param_info.get("default")
                    label = param_info.get("label", param_name)
                    
                    default_str = f', default={default}' if default is not None else ''
                    lines.append(
                        f'    {param_name} = Slider('
                    )
                    lines.append(f'        min={min_val},')
                    lines.append(f'        max={max_val},')
                    lines.append(f'        step={step},')
                    if default is not None:
                        lines.append(f'        default={default},')
                    lines.append(f'        label="{label}"')
                    lines.append('    )')
                    lines.append('')
                
                elif param_type == "checkbox":
                    default = param_info.get("default", False)
                    label = param_info.get("label", param_name)
                    lines.append(
                        f'    {param_name} = Checkbox('
                    )
                    lines.append(f'        default={default},')
                    lines.append(f'        label="{label}"')
                    lines.append('    )')
                    lines.append('')
                
                elif param_type == "dropdown":
                    options = param_info.get("options", [])
                    default = param_info.get("default")
                    label = param_info.get("label", param_name)
                    options_str = '[' + ', '.join(f'"{opt}"' for opt in options) + ']'
                    default_str = f', default="{default}"' if default else ''
                    lines.append(
                        f'    {param_name} = Dropdown('
                    )
                    lines.append(f'        options={options_str},')
                    if default:
                        lines.append(f'        default="{default}",')
                    lines.append(f'        label="{label}"')
                    lines.append('    )')
                    lines.append('')
        
        # Add run method
        lines.append('    def run(self, **kwargs) -> Dict[str, Any] | Any:')
        lines.append('        """Execute the custom code."""')
        
        # Build parameter list for run method
        param_names = []
        if self.inputs:
            for input_name in self.inputs.keys():
                param_names.append(input_name)
        if self.parameters:
            for param_name, param_info in self.parameters.items():
                param_names.append(param_name)
                # Add default value
                if param_info.get("type") == "slider":
                    default = param_info.get("default", 0)
                    param_names[-1] = f'{param_name}={default}'
                elif param_info.get("type") == "checkbox":
                    default = param_info.get("default", False)
                    param_names[-1] = f'{param_name}={default}'
                elif param_info.get("type") == "dropdown":
                    default = param_info.get("default", param_info.get("options", [""])[0])
                    param_names[-1] = f'{param_name}="{default}"'
        
        # Extract user code
        # If function-based, use the extracted code body; otherwise extract from full code
        if self.metadata.get("is_function_based") and self.metadata.get("code_body"):
            user_code = self.metadata["code_body"]
        else:
            user_code = self._extract_user_code(self.code)
        
        # Build execution context - extract all inputs and parameters from kwargs
        lines.append('        # Extract inputs and parameters from kwargs')
        
        # Extract all declared inputs
        for input_name in self.inputs.keys():
            if input_name == "df" or input_name == "dataframe":
                # Handle both df and dataframe
                lines.append(f'        df = kwargs.get("df") or kwargs.get("dataframe")')
            elif input_name == "input":
                lines.append(f'        input_value = kwargs.get("input")')
            elif input_name == "inputs":
                lines.append(f'        inputs = kwargs')
            else:
                # Generic input extraction
                required = self.inputs[input_name].get("required", True)
                if required:
                    lines.append(f'        {input_name} = kwargs["{input_name}"]')
                else:
                    lines.append(f'        {input_name} = kwargs.get("{input_name}")')
        
        # Extract all declared parameters (controls)
        if self.parameters:
            for param_name in self.parameters.keys():
                param_info = self.parameters[param_name]
                param_type = param_info.get("type")
                default = param_info.get("default")
                
                if param_type == "slider":
                    default_val = default if default is not None else 0
                    lines.append(f'        {param_name} = kwargs.get("{param_name}", {default_val})')
                elif param_type == "checkbox":
                    default_val = default if default is not None else False
                    lines.append(f'        {param_name} = kwargs.get("{param_name}", {default_val})')
                elif param_type == "dropdown":
                    default_val = default if default is not None else (param_info.get("options", [""])[0] if param_info.get("options") else "")
                    lines.append(f'        {param_name} = kwargs.get("{param_name}", "{default_val}")')
                else:
                    lines.append(f'        {param_name} = kwargs.get("{param_name}")')
        
        lines.append('')
        lines.append('        # User code')
        # Indent user code
        for line in user_code.split('\n'):
            if line.strip():
                lines.append('        ' + line)
            else:
                lines.append('')
        
        lines.append('')
        # Fix: Sync 'df' and 'dataframe' if one is modified but output needs the other
        lines.append('        # Automatic DataFrame output mapping')
        lines.append('        if "df" in locals() and "dataframe" not in locals():')
        lines.append('            dataframe = df')
        lines.append('        elif "dataframe" in locals() and "df" not in locals():')
        lines.append('            df = dataframe')
        
        lines.append('')
        lines.append('        # Return outputs')
        if len(self.outputs) == 1:
            # Single output - return directly
            output_name = list(self.outputs.keys())[0]
            lines.append(f'        return {output_name}')
        else:
            # Multiple outputs - return dictionary
            lines.append('        return {')
            for output_name in self.outputs.keys():
                lines.append(f'            "{output_name}": {output_name},')
            lines.append('        }')
        
        return '\n'.join(lines)
    
    def _sanitize_class_name(self, name: str) -> str:
        """Convert node name to valid Python class name."""
        # Remove special characters, replace spaces with underscores
        class_name = re.sub(r'[^a-zA-Z0-9_]', '_', name)
        # Capitalize words
        class_name = ''.join(word.capitalize() for word in class_name.split('_'))
        # Ensure it starts with a letter
        if class_name and not class_name[0].isalpha():
            class_name = 'Node' + class_name
        return class_name or 'CustomNode'
    
    def _extract_user_code(self, code: str) -> str:
        """Extract user code, removing header/footer if present."""
        # Remove common header patterns
        lines = code.split('\n')
        start_idx = 0
        end_idx = len(lines)
        
        # Find start (skip header comments)
        for i, line in enumerate(lines):
            if not line.strip().startswith('#') and line.strip():
                start_idx = i
                break
        
        # Find end (skip footer comments)
        for i in range(len(lines) - 1, -1, -1):
            if not lines[i].strip().startswith('#') and lines[i].strip():
                end_idx = i + 1
                break
        
        return '\n'.join(lines[start_idx:end_idx])


def analyze_code_to_node(code: str) -> Tuple[str, Dict[str, Any]]:
    """
    Analyze Python code and generate an SDK node class.
    
    Args:
        code: Python code from python_code node
        
    Returns:
        Tuple of (generated_class_code, metadata)
    """
    # Analyze code
    analyzer = CodeAnalyzer(code)
    metadata = analyzer.analyze()
    
    # Generate node class
    generator = CodeToNodeGenerator(code, metadata)
    class_code = generator.generate_node_class()
    
    return class_code, metadata

