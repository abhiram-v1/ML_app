"""
Code Parser for Python Code Nodes

Parses user code to extract inputs, outputs, and parameters for in-place transformation.
This is a lightweight parser that runs on every code change to update the node's ports and controls.

Supports two syntaxes:
1. Function/Class-based (new, recommended): Uses proper Python functions/classes
2. Comment-based (legacy): Uses # @input, # @output, # @param comments
"""

from __future__ import annotations

import ast
import json
import re
from typing import Any, Dict, List, Optional, Tuple

# Import the new function-based parser
from .function_parser import parse_function_based_code


def parse_code_annotations(code: str) -> Dict[str, Any]:
    """
    Parse code to extract node metadata from annotations.
    
    First tries to parse as function/class-based syntax (new, recommended).
    Falls back to comment-based syntax (legacy) if no function/class found.
    
    Function-based syntax:
        from ml_builder.core.node_sdk import Node, Input, Output, Slider
        
        class MyNode(Node):
            __node_name__ = "My Custom Node"
            train = Input(type="dataframe")
            n_clusters = Slider(min=2, max=20, default=3)
            output = Output(type="model")
            
            def run(self, train, n_clusters=3):
                # code here
                return model
    
    Comment-based syntax (legacy):
        # @node_name: My Custom Node
        # @category: Machine Learning
        # @input: name type [required]
        # @output: name type
        # @param: name slider|min|max|step|default|label
    
    Args:
        code: Python source code
        
    Returns:
        Dictionary with:
            - node_name: Optional custom name
            - category: Optional category
            - inputs: List of {name, type, required}
            - outputs: List of {name, type}
            - parameters: List of {name, type, ...}
            - code_body: The actual execution code (if function-based)
            - is_function_based: Whether function-based syntax was used
    """
    if not code:
        return {
            "node_name": None,
            "category": None,
            "inputs": [],
            "outputs": [],
            "parameters": [],
            "code_body": None,
            "is_function_based": False,
        }
    
    # Try function-based parsing first (new syntax)
    func_result = parse_function_based_code(code)
    if func_result.get("is_function_based"):
        return func_result
    
    # Fall back to comment-based parsing (legacy)
    result = {
        "node_name": None,
        "category": None,
        "inputs": [],
        "outputs": [],
        "parameters": [],
        "code_body": None,
        "is_function_based": False,
    }
    
    # Parse line by line for annotations
    for line in code.split('\n'):
        line = line.strip()
        
        # Skip non-comment lines
        if not line.startswith('#'):
            continue
        
        # Node name
        if line.startswith('# @node_name:'):
            try:
                result["node_name"] = line.split(':', 1)[1].strip()
            except IndexError:
                pass
        
        # Category
        elif line.startswith('# @category:'):
            try:
                result["category"] = line.split(':', 1)[1].strip()
            except IndexError:
                pass
        
        # Input annotation: # @input: name type required
        elif line.startswith('# @input:'):
            try:
                parts = line.split(':', 1)[1].strip().split()
                if len(parts) >= 2:
                    result["inputs"].append({
                        "name": parts[0],
                        "type": parts[1],
                        "required": len(parts) > 2 and parts[2].lower() == "true",
                    })
            except (IndexError, ValueError):
                pass
        
        # Output annotation: # @output: name type
        elif line.startswith('# @output:'):
            try:
                parts = line.split(':', 1)[1].strip().split()
                if len(parts) >= 2:
                    result["outputs"].append({
                        "name": parts[0],
                        "type": parts[1],
                    })
            except (IndexError, ValueError):
                pass
        
        # Parameter annotation: # @param: name type|...
        elif line.startswith('# @param:'):
            try:
                param = _parse_parameter_annotation(line)
                if param:
                    result["parameters"].append(param)
            except (IndexError, ValueError):
                pass
    
    # If no explicit inputs, try to detect standard patterns
    if not result["inputs"]:
        result["inputs"] = _detect_standard_inputs(code)
    
    # If no explicit outputs, try to detect standard patterns
    if not result["outputs"]:
        result["outputs"] = _detect_standard_outputs(code)
    
    return result


def _parse_parameter_annotation(line: str) -> Optional[Dict[str, Any]]:
    """Parse a parameter annotation line.
    
    Format: # @param: var_name type|param1|param2|...
    Examples:
        # @param: n_clusters slider|2|20|1|3|Number of Clusters
        # @param: normalize checkbox|true|Normalize Features
        # @param: algorithm dropdown|auto,full,elkan|auto|Algorithm
    """
    content = line.split(':', 1)[1].strip()
    
    # First, split by space to get var_name and the rest
    space_parts = content.split(None, 1)  # Split on first whitespace
    if len(space_parts) < 2:
        return None
    
    var_name = space_parts[0].strip()
    rest = space_parts[1].strip()
    
    # Now split the rest by |
    parts = rest.split('|')
    if len(parts) < 1:
        return None
    
    param_type = parts[0].strip()
    
    if param_type == "slider":
        # Format: slider|min|max|step|default|label
        if len(parts) >= 5:
            try:
                return {
                    "name": var_name,
                    "type": "slider",
                    "min": float(parts[1].strip()),
                    "max": float(parts[2].strip()),
                    "step": float(parts[3].strip()),
                    "default": float(parts[4].strip()) if parts[4].strip() else 0,
                    "label": parts[5].strip() if len(parts) > 5 else var_name.replace('_', ' ').title(),
                }
            except (ValueError, IndexError):
                pass
    
    elif param_type == "checkbox":
        # Format: checkbox|default|label
        if len(parts) >= 2:
            try:
                return {
                    "name": var_name,
                    "type": "checkbox",
                    "default": parts[1].strip().lower() == "true",
                    "label": parts[2].strip() if len(parts) > 2 else var_name.replace('_', ' ').title(),
                }
            except (IndexError, ValueError):
                pass
    
    elif param_type == "dropdown":
        # Format: dropdown|opt1,opt2,opt3|default|label
        if len(parts) >= 2:
            try:
                options = [opt.strip() for opt in parts[1].strip().split(',') if opt.strip()]
                default = parts[2].strip() if len(parts) > 2 and parts[2].strip() else (options[0] if options else "")
                return {
                    "name": var_name,
                    "type": "dropdown",
                    "options": options,
                    "default": default,
                    "label": parts[3].strip() if len(parts) > 3 else var_name.replace('_', ' ').title(),
                }
            except (IndexError, ValueError):
                pass
    
    return None


def _detect_standard_inputs(code: str) -> List[Dict[str, Any]]:
    """Detect standard input patterns in code."""
    inputs = []
    
    # Check for common variable usage
    try:
        tree = ast.parse(code)
        used_vars = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
        
        # Standard ML inputs
        if 'train' in used_vars or 'X_train' in used_vars:
            inputs.append({"name": "train", "type": "dataframe", "required": True})
        if 'test' in used_vars or 'X_test' in used_vars:
            inputs.append({"name": "test", "type": "dataframe", "required": False})
        
        # Standard dataframe input
        if 'df' in used_vars or 'dataframe' in used_vars:
            # Only add if train/test not already added
            if not inputs:
                inputs.append({"name": "df", "type": "dataframe", "required": True})
        
        # Generic input
        if 'input' in used_vars:
            inputs.append({"name": "input", "type": "any", "required": False})
    
    except SyntaxError:
        pass
    
    # Default if nothing detected
    if not inputs:
        inputs = [
            {"name": "dataframe", "type": "dataframe", "required": False},
            {"name": "input", "type": "any", "required": False},
        ]
    
    return inputs


def _detect_standard_outputs(code: str) -> List[Dict[str, Any]]:
    """Detect standard output patterns in code."""
    outputs = []
    
    try:
        tree = ast.parse(code)
        
        # Look for result variable assignment
        assigned_vars = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        assigned_vars.add(target.id)
        
        # Check for common output patterns
        if 'result' in assigned_vars:
            outputs.append({"name": "result", "type": "any"})
        if 'model' in assigned_vars:
            outputs.append({"name": "model", "type": "model"})
        if 'df' in assigned_vars or 'dataframe' in assigned_vars:
            outputs.append({"name": "dataframe", "type": "dataframe"})
        if 'predictions' in assigned_vars or 'y_pred' in assigned_vars:
            outputs.append({"name": "predictions", "type": "any"})
    
    except SyntaxError:
        pass
    
    # Default if nothing detected
    if not outputs:
        outputs = [
            {"name": "dataframe", "type": "dataframe"},
            {"name": "result", "type": "any"},
        ]
    
    return outputs


def update_node_from_code(properties: Dict[str, str], code: str) -> Tuple[bool, Dict[str, str]]:
    """
    Update node properties based on code analysis.
    
    Args:
        properties: Current node properties
        code: Python source code
        
    Returns:
        Tuple of (changed, updated_properties)
    """
    parsed = parse_code_annotations(code)
    
    new_props = dict(properties)
    changed = False
    
    # Update node name if provided
    if parsed["node_name"]:
        if new_props.get("_node_name") != parsed["node_name"]:
            new_props["_node_name"] = parsed["node_name"]
            changed = True
    
    # Store parsed inputs as JSON
    inputs_json = json.dumps(parsed["inputs"])
    if new_props.get("_parsed_inputs") != inputs_json:
        new_props["_parsed_inputs"] = inputs_json
        changed = True
    
    # Store parsed outputs as JSON
    outputs_json = json.dumps(parsed["outputs"])
    if new_props.get("_parsed_outputs") != outputs_json:
        new_props["_parsed_outputs"] = outputs_json
        changed = True
    
    # Store parsed parameters as JSON
    params_json = json.dumps(parsed["parameters"])
    if new_props.get("_parsed_parameters") != params_json:
        new_props["_parsed_parameters"] = params_json
        changed = True
    
    return changed, new_props


def get_parameter_property_schema(parameters: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """
    Convert parsed parameters to a property schema for UI generation.
    
    Args:
        parameters: List of parameter definitions
        
    Returns:
        Dictionary mapping parameter names to PropertyField-like definitions
    """
    schema = {}
    
    for param in parameters:
        name = param["name"]
        param_type = param["type"]
        
        if param_type == "slider":
            schema[name] = {
                "label": param.get("label", name.replace('_', ' ').title()),
                "default": str(param.get("default", 0)),
                "type": "slider",
                "min": param.get("min", 0),
                "max": param.get("max", 100),
                "step": param.get("step", 1),
            }
        elif param_type == "checkbox":
            schema[name] = {
                "label": param.get("label", name.replace('_', ' ').title()),
                "default": "true" if param.get("default", False) else "false",
                "type": "checkbox",
                "options": ["true", "false"],
            }
        elif param_type == "dropdown":
            options = param.get("options", [])
            schema[name] = {
                "label": param.get("label", name.replace('_', ' ').title()),
                "default": param.get("default", options[0] if options else ""),
                "type": "dropdown",
                "options": options,
            }
    
    return schema

