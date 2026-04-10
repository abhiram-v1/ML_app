"""Shared dataclass(es) used by PipelineExecutor and its mixin modules."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict


@dataclass
class NodeExecutionResult:
    outputs: Dict[str, Any]
