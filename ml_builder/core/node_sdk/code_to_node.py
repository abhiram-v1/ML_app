"""
Code to Node Transformer

Analyzes Python code from python_code nodes and automatically generates
SDK node classes with inputs, outputs, and parameters extracted from the code.
"""

from __future__ import annotations

import ast
import inspect
import re
from typing import Any, Dict, List, Optional, Set, Tuple

from .base import Node
from .ports import Input, Output
from .controls import Slider, Checkbox, Dropdown
from .exceptions import NodeValidationError


class CodeAnalyzer:
    """Analyzes Python code to extract inputs, outputs, and parameters."""
    
    def __init__(self, code: str):
        self.code = code
        self.inputs: Dict[str, Dict[str, Any]] = {}
        self.outputs: Dict[str, Dict[str, Any]] = {}
        self.parameters: Dict[str, Dict[str, Any]] = {}
        self.node_name: Optional[str] = None
        self.category: str = "Custom"
    
    def analyze(self) -> Dict[str, Any]:
        """Analyze the code and return extracted metadata."""
        try:
            tree = ast.parse(self.code)
        except SyntaxError as e:
            raise NodeValidationError(f"Invalid Python syntax: {e}") from e
        
        # Extract metadata
        self._extract_node_info(tree)
        self._extract_inputs(tree)
        self._extract_outputs(tree)
        self._extract_parameters(tree)
        
        return {
            "node_name": self.node_name,
            "category": self.category,
            "inputs": self.inputs,
            "outputs": self.outputs,
            "parameters": self.parameters,
        }
    
    def _extract_node_info(self, tree: ast.AST) -> None:
        """Extract node name and category from docstring or comments."""
        # Look for docstring at module level
        if isinstance(tree, ast.Module) and tree.body:
            first_stmt = tree.body[0]
            if isinstance(first_stmt, ast.Expr) and isinstance(first_stmt.value, ast.Constant):
                docstring = first_stmt.value.value
                if isinstance(docstring, str) and docstring:
                    # Extract node name from docstring
                    lines = docstring.strip().split('\n')
                    if lines:
                        self.node_name = lines[0].strip()
        
        # Look for comments with # @node_name or # @category
        # Also check raw source code for comment lines
        if isinstance(tree, ast.Module):
            # Parse source code lines directly
            source_lines = self.code.split('\n')
            for line in source_lines:
                line = line.strip()
                if line.startswith('# @node_name:'):
                    try:
                        self.node_name = line.split(':', 1)[1].strip()
                    except (IndexError, AttributeError):
                        pass
                elif line.startswith('# @category:'):
                    try:
                        self.category = line.split(':', 1)[1].strip()
                    except (IndexError, AttributeError):
                        pass
        
        # Also check AST nodes for string constants
        for node in ast.walk(tree):
            if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
                value = node.value.value
                if isinstance(value, str) and value:
                    try:
                        for line in value.split('\n'):
                            line = line.strip()
                            if line.startswith('# @node_name:'):
                                self.node_name = line.split(':', 1)[1].strip()
                            elif line.startswith('# @category:'):
                                self.category = line.split(':', 1)[1].strip()
                    except (AttributeError, IndexError):
                        pass
    
    def _extract_inputs(self, tree: ast.AST) -> None:
        """Extract inputs from code analysis."""
        # Standard inputs from python_code node
        standard_inputs = {
            "df": {"type": "dataframe", "required": True},
            "dataframe": {"type": "dataframe", "required": True},
            "input": {"type": "any", "required": False},
            "inputs": {"type": "dict", "required": False},
        }
        
        # Check which standard inputs are used
        used_vars = self._find_used_variables(tree)
        
        # Always include df if code uses it (most common case)
        # Check if df is used in the code
        df_used = "df" in used_vars or any(
            isinstance(node, ast.Name) and node.id == "df"
            for node in ast.walk(tree)
        )
        
        if df_used and "df" not in self.inputs:  # Don't override explicit @input annotations
            self.inputs["df"] = standard_inputs["df"]
        
        # Add other standard inputs if used
        for var_name, var_info in standard_inputs.items():
            if var_name in used_vars and var_name not in self.inputs:
                self.inputs[var_name] = var_info
        
        # Look for input annotations in comments
        # Format: # @input: variable_name type required
        # Check source code lines directly
        source_lines = self.code.split('\n')
        for line in source_lines:
            line = line.strip()
            if line.startswith('# @input:'):
                try:
                    parts = line.split(':', 1)[1].strip().split()
                    if len(parts) >= 2:
                        var_name = parts[0]
                        var_type = parts[1]
                        required = len(parts) > 2 and parts[2].lower() == "true"
                        self.inputs[var_name] = {
                            "type": var_type,
                            "required": required,
                        }
                except (IndexError, AttributeError):
                    pass
        
        # Also check AST nodes
        for node in ast.walk(tree):
            if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
                value = node.value.value
                if isinstance(value, str) and value:
                    try:
                        for line in value.split('\n'):
                            line = line.strip()
                            if line.startswith('# @input:'):
                                parts = line.split(':', 1)[1].strip().split()
                                if len(parts) >= 2:
                                    var_name = parts[0]
                                    var_type = parts[1]
                                    required = len(parts) > 2 and parts[2].lower() == "true"
                                    self.inputs[var_name] = {
                                        "type": var_type,
                                        "required": required,
                                    }
                    except (AttributeError, IndexError):
                        pass
    
    def _extract_outputs(self, tree: ast.AST) -> None:
        """Extract outputs from code analysis."""
        # Check for 'result' variable assignment
        if self._variable_assigned(tree, "result"):
            self.outputs["result"] = {"type": "any"}
        
        # Check for 'df' modification (dataframe output)
        if self._variable_modified(tree, "df") or self._variable_modified(tree, "dataframe"):
            self.outputs["dataframe"] = {"type": "dataframe"}
        
        # Look for output annotations in comments
        # Format: # @output: variable_name type
        # Check source code lines directly
        source_lines = self.code.split('\n')
        for line in source_lines:
            line = line.strip()
            if line.startswith('# @output:'):
                try:
                    parts = line.split(':', 1)[1].strip().split()
                    if len(parts) >= 2:
                        var_name = parts[0]
                        var_type = parts[1]
                        self.outputs[var_name] = {"type": var_type}
                except (IndexError, AttributeError):
                    pass
        
        # Also check AST nodes
        for node in ast.walk(tree):
            if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
                value = node.value.value
                if isinstance(value, str) and value:
                    try:
                        for line in value.split('\n'):
                            line = line.strip()
                            if line.startswith('# @output:'):
                                parts = line.split(':', 1)[1].strip().split()
                                if len(parts) >= 2:
                                    var_name = parts[0]
                                    var_type = parts[1]
                                    self.outputs[var_name] = {"type": var_type}
                    except (AttributeError, IndexError):
                        pass
    
    def _extract_parameters(self, tree: ast.AST) -> None:
        """Extract parameters from variable assignments and comments."""
        # Look for parameter annotations in comments
        # Format: # @param: variable_name type min max step default label
        # Check source code lines directly first (more reliable)
        source_lines = self.code.split('\n')
        for line in source_lines:
            line = line.strip()
            if line.startswith('# @param:'):
                try:
                    parts = line.split(':', 1)[1].strip().split('|')
                    if len(parts) >= 2:
                        var_name = parts[0].strip()
                        param_type = parts[1].strip()
                        
                        # Parse parameter definition
                        if param_type == "slider":
                            # @param: var_name slider|min|max|step|default|label
                            if len(parts) >= 6:
                                try:
                                    self.parameters[var_name] = {
                                        "type": "slider",
                                        "min": float(parts[2].strip()),
                                        "max": float(parts[3].strip()),
                                        "step": float(parts[4].strip()),
                                        "default": float(parts[5].strip()) if parts[5].strip() else None,
                                        "label": parts[6].strip() if len(parts) > 6 else var_name,
                                    }
                                except (ValueError, IndexError):
                                    pass
                        elif param_type == "checkbox":
                            # @param: var_name checkbox|default|label
                            if len(parts) >= 3:
                                try:
                                    self.parameters[var_name] = {
                                        "type": "checkbox",
                                        "default": parts[2].strip().lower() == "true",
                                        "label": parts[3].strip() if len(parts) > 3 else var_name,
                                    }
                                except (IndexError, AttributeError):
                                    pass
                        elif param_type == "dropdown":
                            # @param: var_name dropdown|option1,option2,option3|default|label
                            if len(parts) >= 3:
                                try:
                                    options = [opt.strip() for opt in parts[2].strip().split(',') if opt.strip()]
                                    self.parameters[var_name] = {
                                        "type": "dropdown",
                                        "options": options,
                                        "default": parts[3].strip() if len(parts) > 3 and parts[3].strip() else (options[0] if options else None),
                                        "label": parts[4].strip() if len(parts) > 4 else var_name,
                                    }
                                except (IndexError, AttributeError):
                                    pass
                except (IndexError, AttributeError, ValueError):
                    pass
        
        # Also check AST nodes
        for node in ast.walk(tree):
            if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
                value = node.value.value
                if isinstance(value, str) and value:
                    try:
                        for line in value.split('\n'):
                            line = line.strip()
                            if line.startswith('# @param:'):
                                parts = line.split(':', 1)[1].strip().split('|')
                                if len(parts) >= 2:
                                    var_name = parts[0].strip()
                                    param_type = parts[1].strip()
                                    
                                    if param_type == "slider" and len(parts) >= 6:
                                        try:
                                            self.parameters[var_name] = {
                                                "type": "slider",
                                                "min": float(parts[2].strip()),
                                                "max": float(parts[3].strip()),
                                                "step": float(parts[4].strip()),
                                                "default": float(parts[5].strip()) if parts[5].strip() else None,
                                                "label": parts[6].strip() if len(parts) > 6 else var_name,
                                            }
                                        except (ValueError, IndexError):
                                            pass
                                    elif param_type == "checkbox" and len(parts) >= 3:
                                        try:
                                            self.parameters[var_name] = {
                                                "type": "checkbox",
                                                "default": parts[2].strip().lower() == "true",
                                                "label": parts[3].strip() if len(parts) > 3 else var_name,
                                            }
                                        except (IndexError, AttributeError):
                                            pass
                                    elif param_type == "dropdown" and len(parts) >= 3:
                                        try:
                                            options = [opt.strip() for opt in parts[2].strip().split(',') if opt.strip()]
                                            self.parameters[var_name] = {
                                                "type": "dropdown",
                                                "options": options,
                                                "default": parts[3].strip() if len(parts) > 3 and parts[3].strip() else (options[0] if options else None),
                                                "label": parts[4].strip() if len(parts) > 4 else var_name,
                                            }
                                        except (IndexError, AttributeError):
                                            pass
                    except (AttributeError, IndexError, ValueError):
                        pass
        
        # Also check for numeric variables that could be sliders
        numeric_vars = self._find_numeric_assignments(tree)
        for var_name, value in numeric_vars.items():
            if var_name not in self.parameters and var_name not in self.inputs:
                # Create a slider parameter
                if isinstance(value, (int, float)):
                    min_val = max(0, value * 0.1) if value > 0 else -abs(value) * 10
                    max_val = value * 10 if value > 0 else abs(value) * 0.1
                    self.parameters[var_name] = {
                        "type": "slider",
                        "min": float(min_val),
                        "max": float(max_val),
                        "step": 1.0 if isinstance(value, int) else 0.1,
                        "default": float(value),
                        "label": var_name.replace("_", " ").title(),
                    }
    
    def _find_used_variables(self, tree: ast.AST) -> Set[str]:
        """Find all variable names used in the code."""
        used = set()
        
        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                used.add(node.id)
        
        return used
    
    def _variable_assigned(self, tree: ast.AST, var_name: str) -> bool:
        """Check if a variable is assigned in the code."""
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name) and target.id == var_name:
                        return True
        return False
    
    def _variable_modified(self, tree: ast.AST, var_name: str) -> bool:
        """Check if a variable is modified (assigned or has methods called on it)."""
        # Check for assignment
        if self._variable_assigned(tree, var_name):
            return True
        
        # Check for method calls on the variable
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Attribute):
                    if isinstance(node.func.value, ast.Name) and node.func.value.id == var_name:
                        return True
        
        return False
    
    def _find_numeric_assignments(self, tree: ast.AST) -> Dict[str, Any]:
        """Find numeric variable assignments."""
        numeric_vars = {}
        
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        if isinstance(node.value, (ast.Constant, ast.Num)):
                            value = node.value.value if isinstance(node.value, ast.Constant) else node.value.n
                            if isinstance(value, (int, float)):
                                numeric_vars[target.id] = value
        
        return numeric_vars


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
        
        # Extract user code (remove header/footer if present)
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

