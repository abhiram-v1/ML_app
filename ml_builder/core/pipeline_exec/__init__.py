"""Execution helpers for PipelineExecutor.

This package contains helper functions for specific node categories
that are called by methods in `PipelineExecutor`. The goal is to
gradually move heavy executor logic out of the monolithic
`ml_builder/core/pipeline.py` file without changing external behavior.
"""

