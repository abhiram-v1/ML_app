"""
Function-based Code Parser for Python Code Nodes

Parses user code that uses proper Python functions/classes instead of comment annotations.
Supports both class-based and function-based node definitions.
"""

from __future__ import annotations

import ast
import inspect
from typing import Any, Dict, List, Optional, Tuple, Union


def parse_function_based_code(code: str) -> Dict[str, Any]:
    """
    Parse code that uses function/class-based syntax instead of comments.
    
    Supports two styles:
    
    1. Class-based (recommended):
        from ml_builder.core.node_sdk import Node, Input, Output, Slider, Checkbox, Dropdown
        
        class MyNode(Node):
            __node_name__ = "My Custom Node"
            __category__ = "Machine Learning"
            
            train = Input(type="dataframe")
            test = Input(type="dataframe", required=False)
            n_clusters = Slider(min=2, max=20, default=3)
            normalize = Checkbox(default=True)
            
            output = Output(type="model")
            
            def run(self, train, test=None, n_clusters=3, normalize=True):
                from sklearn.cluster import KMeans
                model = KMeans(n_clusters=n_clusters)
                model.fit(train)
                return model
    
    2. Function-based (alternative):
        from ml_builder.core.node_sdk import node, Input, Output, Slider
        
        @node(name="My Custom Node", category="Machine Learning")
        def my_node(
            train: Input(type="dataframe"),
            n_clusters: Slider(min=2, max=20, default=3)
        ) -> Output(type="model"):
            from sklearn.cluster import KMeans
            model = KMeans(n_clusters=n_clusters)
            model.fit(train)
            return model
    
    Args:
        code: Python source code
        
    Returns:
        Dictionary with:
            - node_name: Optional custom name
            - category: Optional category
            - inputs: List of {name, type, required}
            - outputs: List of {name, type}
            - parameters: List of {name, type, ...}
            - code_body: The actual execution code
    """
    result = {
        "node_name": None,
        "category": None,
        "inputs": [],
        "outputs": [],
        "parameters": [],
        "code_body": None,
        "is_function_based": False,
    }
    
    if not code:
        return result
    
    try:
        tree = ast.parse(code)
        
        # Try to find a class that inherits from Node
        class_def = _find_node_class(tree)
        if class_def:
            return _parse_node_class(class_def, code)
        
        # Try to find a function with @node decorator
        func_def = _find_node_function(tree)
        if func_def:
            return _parse_node_function(func_def, tree, code)
        
    except SyntaxError:
        # If parsing fails, return empty result (will fall back to comment parser)
        pass
    
    return result


def _find_node_class(tree: ast.AST) -> Optional[ast.ClassDef]:
    """Find a class that inherits from Node."""
    if isinstance(tree, ast.Module):
        for node in tree.body:
            if isinstance(node, ast.ClassDef):
                # Check if it inherits from Node
                for base in node.bases:
                    if isinstance(base, ast.Name) and base.id == "Node":
                        return node
                    elif isinstance(base, ast.Attribute):
                        # Handle cases like ml_builder.core.node_sdk.Node
                        if base.attr == "Node":
                            return node
    return None


def _find_node_function(tree: ast.AST) -> Optional[ast.FunctionDef]:
    """Find a function decorated with @node."""
    if isinstance(tree, ast.Module):
        for node in tree.body:
            if isinstance(node, ast.FunctionDef):
                for decorator in node.decorator_list:
                    if isinstance(decorator, ast.Name) and decorator.id == "node":
                        return node
                    elif isinstance(decorator, ast.Call):
                        if isinstance(decorator.func, ast.Name) and decorator.func.id == "node":
                            return node
    return None


def _parse_node_class(class_def: ast.ClassDef, code: str) -> Dict[str, Any]:
    """Parse a Node subclass definition."""
    result = {
        "node_name": None,
        "category": "Custom",
        "inputs": [],
        "outputs": [],
        "parameters": [],
        "code_body": None,
        "is_function_based": True,
    }
    
    # Extract class attributes
    for item in class_def.body:
        if isinstance(item, ast.Assign):
            for target in item.targets:
                if isinstance(target, ast.Name):
                    attr_name = target.id
                    attr_value = item.value
                    
                    # Check for __node_name__ and __category__
                    if attr_name == "__node_name__":
                        if isinstance(attr_value, ast.Constant):
                            result["node_name"] = attr_value.value
                    elif attr_name == "__category__":
                        if isinstance(attr_value, ast.Constant):
                            result["category"] = attr_value.value
                    
                    # Check for Input, Output, Slider, Checkbox, Dropdown attributes
                    elif isinstance(attr_value, ast.Call):
                        # Handle both direct calls and attribute calls (e.g., Input(...) or ml_builder.core.node_sdk.Input(...))
                        func_name = None
                        if isinstance(attr_value.func, ast.Name):
                            func_name = attr_value.func.id
                        elif isinstance(attr_value.func, ast.Attribute):
                            func_name = attr_value.func.attr
                        
                        if func_name == "Input":
                            input_info = _parse_input_call(attr_value)
                            if input_info:
                                result["inputs"].append({
                                    "name": attr_name,
                                    **input_info
                                })
                        elif func_name == "Output":
                            output_info = _parse_output_call(attr_value)
                            if output_info:
                                result["outputs"].append({
                                    "name": attr_name,
                                    **output_info
                                })
                        elif func_name == "Slider":
                            param_info = _parse_slider_call(attr_value)
                            if param_info:
                                result["parameters"].append({
                                    "name": attr_name,
                                    **param_info
                                })
                        elif func_name == "Checkbox":
                            param_info = _parse_checkbox_call(attr_value)
                            if param_info:
                                result["parameters"].append({
                                    "name": attr_name,
                                    **param_info
                                })
                        elif func_name == "Dropdown":
                            param_info = _parse_dropdown_call(attr_value)
                            if param_info:
                                result["parameters"].append({
                                    "name": attr_name,
                                    **param_info
                                })
                        elif func_name == "TextArea":
                            param_info = _parse_textarea_call(attr_value)
                            if param_info:
                                result["parameters"].append({
                                    "name": attr_name,
                                    **param_info
                                })
        
        # Extract run method body
        elif isinstance(item, ast.FunctionDef) and item.name == "run":
            # Get the source code of the run method body
            result["code_body"] = _extract_function_body(item, code)
    
    return result


def _parse_node_function(func_def: ast.FunctionDef, tree: ast.AST, code: str) -> Dict[str, Any]:
    """Parse a function decorated with @node."""
    result = {
        "node_name": None,
        "category": "Custom",
        "inputs": [],
        "outputs": [],
        "parameters": [],
        "code_body": None,
        "is_function_based": True,
    }
    
    # Extract decorator arguments
    for decorator in func_def.decorator_list:
        if isinstance(decorator, ast.Call) and isinstance(decorator.func, ast.Name) and decorator.func.id == "node":
            for keyword in decorator.keywords:
                if keyword.arg == "name" and isinstance(keyword.value, ast.Constant):
                    result["node_name"] = keyword.value.value
                elif keyword.arg == "category" and isinstance(keyword.value, ast.Constant):
                    result["category"] = keyword.value.value
    
    # Parse function parameters (with type annotations)
    for arg in func_def.args.args:
        if arg.arg == "self":
            continue
        
        # Check type annotation
        if arg.annotation:
            annotation = arg.annotation
            
            # Check if it's Input(...)
            if isinstance(annotation, ast.Call):
                if isinstance(annotation.func, ast.Name) and annotation.func.id == "Input":
                    input_info = _parse_input_call(annotation)
                    if input_info:
                        result["inputs"].append({
                            "name": arg.arg,
                            **input_info
                        })
                # Check if it's Slider(...), Checkbox(...), Dropdown(...)
                elif isinstance(annotation.func, ast.Name) and annotation.func.id == "Slider":
                    param_info = _parse_slider_call(annotation)
                    if param_info:
                        result["parameters"].append({
                            "name": arg.arg,
                            **param_info
                        })
                elif isinstance(annotation.func, ast.Name) and annotation.func.id == "Checkbox":
                    param_info = _parse_checkbox_call(annotation)
                    if param_info:
                        result["parameters"].append({
                            "name": arg.arg,
                            **param_info
                        })
                elif isinstance(annotation.func, ast.Name) and annotation.func.id == "Dropdown":
                    param_info = _parse_dropdown_call(annotation)
                    if param_info:
                        result["parameters"].append({
                            "name": arg.arg,
                            **param_info
                        })
                elif isinstance(annotation.func, ast.Name) and annotation.func.id == "TextArea":
                    param_info = _parse_textarea_call(annotation)
                    if param_info:
                        result["parameters"].append({
                            "name": arg.arg,
                            **param_info
                        })
    
    # Parse return type annotation (Output)
    if func_def.returns:
        if isinstance(func_def.returns, ast.Call):
            if isinstance(func_def.returns.func, ast.Name) and func_def.returns.func.id == "Output":
                output_info = _parse_output_call(func_def.returns)
                if output_info:
                    result["outputs"].append({
                        "name": "output",
                        **output_info
                    })
    
    # Extract function body
    result["code_body"] = _extract_function_body(func_def, code)
    
    return result


def _parse_input_call(call: ast.Call) -> Optional[Dict[str, Any]]:
    """Parse Input(type="...", required=...) call."""
    result = {"type": "any", "required": True}
    
    for keyword in call.keywords:
        if keyword.arg == "type" and isinstance(keyword.value, ast.Constant):
            result["type"] = keyword.value.value
        elif keyword.arg == "required" and isinstance(keyword.value, ast.Constant):
            result["required"] = keyword.value.value
    
    return result


def _parse_output_call(call: ast.Call) -> Optional[Dict[str, Any]]:
    """Parse Output(type="...") call."""
    result = {"type": "any"}
    
    for keyword in call.keywords:
        if keyword.arg == "type" and isinstance(keyword.value, ast.Constant):
            result["type"] = keyword.value.value
    
    return result


def _parse_slider_call(call: ast.Call) -> Optional[Dict[str, Any]]:
    """Parse Slider(min=..., max=..., step=..., default=..., label=...) call."""
    result = {
        "type": "slider",
        "min": 0,
        "max": 100,
        "step": 1.0,
        "default": None,
        "label": None,
    }
    
    for keyword in call.keywords:
        if keyword.arg == "min":
            if isinstance(keyword.value, ast.Constant):
                result["min"] = float(keyword.value.value)
        elif keyword.arg == "max":
            if isinstance(keyword.value, ast.Constant):
                result["max"] = float(keyword.value.value)
        elif keyword.arg == "step":
            if isinstance(keyword.value, ast.Constant):
                result["step"] = float(keyword.value.value)
        elif keyword.arg == "default":
            if isinstance(keyword.value, ast.Constant):
                result["default"] = float(keyword.value.value)
        elif keyword.arg == "label":
            if isinstance(keyword.value, ast.Constant):
                result["label"] = keyword.value.value
    
    return result


def _parse_checkbox_call(call: ast.Call) -> Optional[Dict[str, Any]]:
    """Parse Checkbox(default=..., label=...) call."""
    result = {
        "type": "checkbox",
        "default": False,
        "label": None,
    }
    
    for keyword in call.keywords:
        if keyword.arg == "default":
            if isinstance(keyword.value, ast.Constant):
                result["default"] = bool(keyword.value.value)
        elif keyword.arg == "label":
            if isinstance(keyword.value, ast.Constant):
                result["label"] = keyword.value.value
    
    return result


def _parse_dropdown_call(call: ast.Call) -> Optional[Dict[str, Any]]:
    """Parse Dropdown(options=[...], default=..., label=...) call."""
    result = {
        "type": "dropdown",
        "options": [],
        "default": None,
        "label": None,
    }
    
    for keyword in call.keywords:
        if keyword.arg == "options":
            if isinstance(keyword.value, (ast.List, ast.Tuple)):
                result["options"] = [
                    elt.value if isinstance(elt, ast.Constant) else str(elt)
                    for elt in keyword.value.elts
                ]
        elif keyword.arg == "default":
            if isinstance(keyword.value, ast.Constant):
                result["default"] = keyword.value.value
        elif keyword.arg == "label":
            if isinstance(keyword.value, ast.Constant):
                result["label"] = keyword.value.value
    
    if result["options"] and result["default"] is None:
        result["default"] = result["options"][0]
    
    return result


def _parse_textarea_call(call: ast.Call) -> Optional[Dict[str, Any]]:
    """Parse TextArea(default=..., label=..., placeholder=..., rows=...) call."""
    result = {
        "type": "textarea",
        "default": "",
        "label": None,
        "placeholder": None,
        "rows": 5,
    }
    
    for keyword in call.keywords:
        if keyword.arg == "default":
            if isinstance(keyword.value, ast.Constant):
                result["default"] = str(keyword.value.value)
        elif keyword.arg == "label":
            if isinstance(keyword.value, ast.Constant):
                result["label"] = keyword.value.value
        elif keyword.arg == "placeholder":
            if isinstance(keyword.value, ast.Constant):
                result["placeholder"] = keyword.value.value
        elif keyword.arg == "rows":
            if isinstance(keyword.value, ast.Constant):
                result["rows"] = int(keyword.value.value)
    
    return result


def _extract_function_body(func_def: ast.FunctionDef, code: str) -> str:
    """Extract the body of a function as source code."""
    lines = code.split('\n')
    
    # Get line numbers
    start_line = func_def.lineno - 1  # AST uses 1-based, list uses 0-based
    end_line = func_def.end_lineno - 1 if hasattr(func_def, 'end_lineno') else len(lines) - 1
    
    # Find the first line of the function body (after def ...:)
    body_start = start_line
    for i in range(start_line, min(end_line + 1, len(lines))):
        if ':' in lines[i]:
            body_start = i + 1
            break
    
    # Extract body lines
    body_lines = lines[body_start:end_line + 1]
    
    # Remove common indentation
    if body_lines:
        # Find minimum indentation
        min_indent = min(len(line) - len(line.lstrip()) for line in body_lines if line.strip())
        # Remove that indentation
        body_lines = [line[min_indent:] if line.strip() else line for line in body_lines]
    
    return '\n'.join(body_lines)

