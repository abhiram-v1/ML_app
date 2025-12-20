from __future__ import annotations

from typing import Any, Dict, Optional


class VariableStore:
    """
    Manages variable state during pipeline execution.
    Supports pipeline-level scope (per execution) and scoped variables for loops.
    """
    
    def __init__(self) -> None:
        """Initialize a new variable store."""
        self._variables: Dict[str, Any] = {}
        self._scopes: Dict[str, Dict[str, Any]] = {}  # For loop scoping (future use)
        self._scope_stack: list[str] = []  # Track current scope hierarchy
    
    def get(self, name: str, default: Any = None) -> Any:
        """
        Get a variable value by name.
        
        Args:
            name: Variable name
            default: Default value if variable doesn't exist
            
        Returns:
            Variable value or default if not found
        """
        # Check current scope first (if in a scope)
        if self._scope_stack:
            current_scope = self._scope_stack[-1]
            if current_scope in self._scopes:
                if name in self._scopes[current_scope]:
                    return self._scopes[current_scope][name]
        
        # Check global scope
        return self._variables.get(name, default)
    
    def set(self, name: str, value: Any) -> None:
        """
        Set a variable value.
        If in a scope, sets in scope; otherwise sets globally.
        
        Args:
            name: Variable name
            value: Variable value
        """
        # If in a scope, set in scope
        if self._scope_stack:
            current_scope = self._scope_stack[-1]
            if current_scope not in self._scopes:
                self._scopes[current_scope] = {}
            self._scopes[current_scope][name] = value
        else:
            # Set globally
            self._variables[name] = value
    
    def has(self, name: str) -> bool:
        """
        Check if a variable exists.
        
        Args:
            name: Variable name
            
        Returns:
            True if variable exists, False otherwise
        """
        # Check current scope first
        if self._scope_stack:
            current_scope = self._scope_stack[-1]
            if current_scope in self._scopes:
                if name in self._scopes[current_scope]:
                    return True
        
        # Check global scope
        return name in self._variables
    
    def delete(self, name: str) -> None:
        """
        Delete a variable.
        
        Args:
            name: Variable name
        """
        # Try to delete from current scope first
        if self._scope_stack:
            current_scope = self._scope_stack[-1]
            if current_scope in self._scopes:
                if name in self._scopes[current_scope]:
                    del self._scopes[current_scope][name]
                    return
        
        # Delete from global scope
        if name in self._variables:
            del self._variables[name]
    
    def clear(self) -> None:
        """Clear all variables (both global and scoped)."""
        self._variables.clear()
        self._scopes.clear()
        self._scope_stack.clear()
    
    def create_scope(self, scope_name: str) -> None:
        """
        Create a new scope (for loop variables, etc.).
        Scopes are hierarchical and can be nested.
        
        Args:
            scope_name: Unique scope identifier
        """
        if scope_name not in self._scopes:
            self._scopes[scope_name] = {}
    
    def enter_scope(self, scope_name: str) -> None:
        """
        Enter a scope (push onto scope stack).
        
        Args:
            scope_name: Scope identifier
        """
        if scope_name not in self._scopes:
            self.create_scope(scope_name)
        self._scope_stack.append(scope_name)
    
    def exit_scope(self) -> None:
        """
        Exit the current scope (pop from scope stack).
        Scope variables are preserved but no longer accessible.
        """
        if self._scope_stack:
            self._scope_stack.pop()
    
    def get_all_variables(self) -> Dict[str, Any]:
        """
        Get all variables from current scope and global scope.
        Returns a combined dictionary with scope variables taking precedence.
        
        Returns:
            Dictionary of all accessible variables
        """
        result = self._variables.copy()
        
        # Add variables from current scope(s)
        for scope_name in self._scope_stack:
            if scope_name in self._scopes:
                result.update(self._scopes[scope_name])
        
        return result
    
    def get_global_variables(self) -> Dict[str, Any]:
        """
        Get only global variables (not scoped).
        
        Returns:
            Dictionary of global variables
        """
        return self._variables.copy()

