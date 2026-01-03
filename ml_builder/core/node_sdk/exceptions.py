"""
Custom exceptions for the Node SDK.
"""


class NodeSDKError(Exception):
    """Base exception for all Node SDK errors."""
    pass


class NodeValidationError(NodeSDKError):
    """Raised when a node class fails validation."""
    pass


class NodeExecutionError(NodeSDKError):
    """Raised when a node execution fails."""
    pass


class PortTypeMismatchError(NodeSDKError):
    """Raised when port types don't match during connection validation."""
    pass

