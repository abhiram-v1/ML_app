from __future__ import annotations

import ast
import math
import re
from typing import Any, Dict


def _step(x: float) -> float:
    """Step (Heaviside) function: 1 if x >= 0 else 0."""
    return 1.0 if (float(x) >= 0) else 0.0


def _starts_with(value: Any, prefix: Any) -> bool:
    return str(value).startswith(str(prefix))


def _ends_with(value: Any, suffix: Any) -> bool:
    return str(value).endswith(str(suffix))


def _contains(value: Any, item: Any) -> bool:
    try:
        return item in value
    except TypeError:
        return str(item) in str(value)


def _matches(value: Any, pattern: Any) -> bool:
    return re.search(str(pattern), str(value)) is not None


class ExpressionEvaluator:
    """
    Safe Python expression evaluator for node system.
    Supports math operations, comparisons, logical operators, and variable access.
    """
    
    # Row-dependent functions (injected per row by pipeline when evaluating create_column)
    ALLOWED_ROW_FUNCTIONS = frozenset({"cumulative_avg", "cumulative_sum", "row_number"})

    # Names injected by nodes that evaluate expressions against column metadata.
    COLUMN_CONTEXT_NAMES = frozenset(
        {
            "columns",
            "name",
            "dtype",
            "position",
            "is_numeric",
            "is_categorical",
            "is_text",
            "is_boolean",
            "is_datetime",
            "n_unique",
            "null_count",
            "null_ratio",
        }
    )
    
    # Safe builtin functions allowed in expressions
    SAFE_BUILTINS: Dict[str, Any] = {
        # Math operations
        "abs": abs,
        "round": round,
        "min": min,
        "max": max,
        "sum": sum,
        "pow": pow,
        # Type conversions
        "int": int,
        "float": float,
        "str": str,
        "bool": bool,
        # Length and size
        "len": len,
        # Math: floor, ceil, step, and common functions
        "floor": math.floor,
        "ceil": math.ceil,
        "step": _step,
        "sqrt": math.sqrt,
        "log": math.log,
        "log10": math.log10,
        "exp": math.exp,
        "sin": math.sin,
        "cos": math.cos,
        "tan": math.tan,
        # String and collection predicates
        "starts_with": _starts_with,
        "ends_with": _ends_with,
        "contains": _contains,
        "matches": _matches,
    }
    
    def __init__(self, variable_store=None):
        """
        Initialize the expression evaluator.
        
        Args:
            variable_store: Optional VariableStore instance for variable access
        """
        self.variable_store = variable_store
    
    def evaluate(self, expression: str, variables: Dict[str, Any] | None = None) -> Any:
        """
        Evaluate a Python expression safely.
        
        Args:
            expression: Expression string to evaluate (e.g., "(a + b) * c > 10")
            variables: Optional dictionary of variables to inject into expression context
            
        Returns:
            Result of expression evaluation
            
        Raises:
            ValueError: If expression is invalid or unsafe
            SyntaxError: If expression has syntax errors
        """
        if not expression or not expression.strip():
            raise ValueError("Expression cannot be empty")
        
        # Combine variables from parameter and variable_store
        context: Dict[str, Any] = {}
        
        # Add variables from parameter
        if variables:
            context.update(variables)
        
        # Add variables from variable_store if available
        if self.variable_store:
            context.update(self.variable_store.get_all_variables())
        
        # Add safe builtins
        context.update(self.SAFE_BUILTINS)
        
        # Parse and validate the expression
        try:
            # Use ast.literal_eval for simple literals (safest)
            # For expressions with variables/operations, use compile + eval with restricted context
            tree = ast.parse(expression, mode='eval')
            
            # Validate AST - only allow safe operations
            self._validate_ast(tree)
            
            # Compile and evaluate
            code = compile(tree, '<string>', 'eval')
            result = eval(code, {"__builtins__": {}}, context)
            
            return result
            
        except SyntaxError as e:
            raise SyntaxError(f"Invalid expression syntax: {expression}. Error: {e}")
        except Exception as e:
            raise ValueError(f"Error evaluating expression '{expression}': {e}")
    
    def _validate_ast(self, node: ast.AST) -> None:
        """
        Validate AST to ensure only safe operations are allowed.
        
        Args:
            node: AST node to validate
            
        Raises:
            ValueError: If unsafe operations are detected
        """
        # List of allowed node types
        ALLOWED_NODE_TYPES = {
            # Literals
            # Python 3.11+ represents all literals with Constant.  The legacy
            # Num/Str/NameConstant aliases were removed in Python 3.14.
            ast.Constant,
            # Expressions
            ast.Expression,
            # Operators
            ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow,
            # Comparisons
            ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE,
            ast.In, ast.NotIn, ast.Is, ast.IsNot,
            # Logical
            ast.And, ast.Or, ast.Not,
            # Unary
            ast.UAdd, ast.USub,
            # Binary / boolean / unary
            ast.BinOp, ast.Compare, ast.BoolOp, ast.UnaryOp,
            # Conditional expression (x if cond else y)
            ast.IfExp,
            # Names/Variables
            ast.Name, ast.Load,
            # Function calls (restricted)
            ast.Call,
            # Attributes (for accessing object properties, limited)
            ast.Attribute,
            # Subscripts (for list/dict access)
            ast.Subscript, ast.Slice,
            # List/Dict/Tuple
            ast.List, ast.Dict, ast.Tuple, ast.Set,
        }
        
        # Forbid node types
        FORBIDDEN_NODE_TYPES = {
            ast.Import, ast.ImportFrom,
            ast.Delete, ast.Assign, ast.AugAssign,
            ast.Raise, ast.Try, ast.With,
            ast.Lambda, ast.ListComp, ast.DictComp, ast.SetComp, ast.GeneratorExp,
            ast.Yield, ast.YieldFrom,
            ast.AsyncFunctionDef, ast.AsyncFor, ast.AsyncWith,
        }
        
        # Recursively validate all nodes
        for child in ast.walk(node):
            if type(child) in FORBIDDEN_NODE_TYPES:
                raise ValueError(f"Unsafe operation detected: {type(child).__name__}")
            
            # For function calls, ensure we only allow calls to safe builtins or row-injected functions
            if isinstance(child, ast.Call):
                if isinstance(child.func, ast.Name):
                    func_name = child.func.id
                    if (
                        func_name not in self.SAFE_BUILTINS
                        and func_name not in self.ALLOWED_ROW_FUNCTIONS
                        and func_name not in ("__builtins__",)
                    ):
                        raise ValueError(f"Function '{func_name}' is not allowed in expressions")
    
    def validate(self, expression: str) -> tuple[bool, str]:
        """
        Validate an expression without evaluating it.
        
        Args:
            expression: Expression string to validate
            
        Returns:
            Tuple of (is_valid, error_message)
        """
        try:
            if not expression or not expression.strip():
                return False, "Expression cannot be empty"
            
            tree = ast.parse(expression, mode='eval')
            self._validate_ast(tree)
            return True, ""
            
        except SyntaxError as e:
            first_token = expression.lstrip().split(None, 1)[0] if expression.strip() else ""
            block_keywords = {
                "if", "elif", "else", "for", "while", "try", "except", "with",
                "def", "class", "return", "del", "import", "from", "match",
            }
            if first_token.rstrip(":") in block_keywords:
                return False, (
                    "This node accepts one Python expression, not an indented code block. "
                    'For a condition use: age == 25 and sex == "male". '
                    "For a value use: value_if_true if condition else value_if_false. "
                    "Use Branch for separate if/else paths."
                )
            line = e.lineno or 1
            column = e.offset or 1
            detail = e.msg or "invalid syntax"
            return False, f"Python syntax error at line {line}, column {column}: {detail}"
        except ValueError as e:
            return False, str(e)
        except Exception as e:
            return False, f"Validation error: {e}"
