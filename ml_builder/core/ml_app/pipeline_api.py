"""
ml_app.pipeline_api
-------------------
Script-side API for programmatically building pipeline tabs from the
scripting console.

A ``PipelineBlueprint`` describes the tab name, nodes, and connections to
create.  Call ``.submit()`` to queue it; the scripting tab detects pending
blueprints after Run and asks the main window to materialise them.

Usage (standalone script — no ``@node`` decorator required)::

    from ml_app import new_pipeline

    p = new_pipeline("Feature Engineering")

    ds      = p.add_node("dataset",     x=80,  y=160, dataset="iris")
    scaler  = p.add_node("scale_data",  x=320, y=160)
    cluster = p.add_node("kmeans",      x=560, y=160, n_clusters="4")

    p.connect(ds,     "dataframe", scaler,  "df")
    p.connect(scaler, "df",        cluster, "df")

    p.submit()   # queues the blueprint; scripting tab creates the tab on Run

You can also mix ``@node`` definitions with pipeline construction in the same
script — define your custom nodes first, then build the pipeline.
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------

@dataclass
class _NodeSpec:
    type_name: str
    node_id: str
    position: Tuple[float, float]
    properties: Dict[str, str]


@dataclass
class _ConnectionSpec:
    source_id: str
    source_port: str
    target_id: str
    target_port: str


class _NodeHandle:
    """
    Thin handle returned by :meth:`PipelineBlueprint.add_node`.
    Pass it to :meth:`PipelineBlueprint.connect` instead of raw node IDs.
    """

    def __init__(self, node_id: str) -> None:
        self._node_id = node_id

    def __repr__(self) -> str:  # pragma: no cover
        return f"<NodeHandle {self._node_id}>"


# ---------------------------------------------------------------------------
# Blueprint
# ---------------------------------------------------------------------------

class PipelineBlueprint:
    """
    Describes a pipeline to be created programmatically.

    Parameters
    ----------
    name : str
        Display name for the new pipeline tab.
    """

    def __init__(self, name: str) -> None:
        self.name: str = name
        self._nodes: List[_NodeSpec] = []
        self._connections: List[_ConnectionSpec] = []
        self._submitted: bool = False

    # ------------------------------------------------------------------
    # Node placement
    # ------------------------------------------------------------------

    def add_node(
        self,
        type_name: str,
        x: float = 0.0,
        y: float = 0.0,
        **properties: Any,
    ) -> _NodeHandle:
        """
        Schedule a node to be added to the pipeline.

        Parameters
        ----------
        type_name : str
            The registered node type name (e.g. ``"scale_data"``,
            ``"kmeans"``, ``"dataset"``).
        x, y : float
            Canvas position in scene coordinates.
        **properties :
            Key-value pairs written directly into ``NodeInstance.properties``.
            Values are coerced to ``str`` as the engine expects.

        Returns
        -------
        _NodeHandle
            Pass to :meth:`connect` to wire this node.
        """
        node_id = uuid.uuid4().hex[:12]
        props: Dict[str, str] = {k: str(v) for k, v in properties.items()}
        self._nodes.append(_NodeSpec(
            type_name=type_name,
            node_id=node_id,
            position=(float(x), float(y)),
            properties=props,
        ))
        return _NodeHandle(node_id)

    # ------------------------------------------------------------------
    # Connections
    # ------------------------------------------------------------------

    def connect(
        self,
        source: _NodeHandle,
        source_port: str,
        target: _NodeHandle,
        target_port: str,
    ) -> None:
        """
        Wire an output port of *source* to an input port of *target*.

        Parameters
        ----------
        source : _NodeHandle
            Handle returned by a previous :meth:`add_node` call.
        source_port : str
            Name of the output port on *source* (e.g. ``"df"``, ``"dataframe"``).
        target : _NodeHandle
            Handle of the receiving node.
        target_port : str
            Name of the input port on *target*.
        """
        self._connections.append(_ConnectionSpec(
            source_id=source._node_id,
            source_port=source_port,
            target_id=target._node_id,
            target_port=target_port,
        ))

    # ------------------------------------------------------------------
    # Submission
    # ------------------------------------------------------------------

    def submit(self) -> None:
        """
        Queue this blueprint.  The scripting tab detects it after Run and
        asks the main window to create the tab with all nodes and connections.
        """
        if self._submitted:
            raise RuntimeError(
                "This PipelineBlueprint has already been submitted. "
                "Create a new one with new_pipeline()."
            )
        _PipelineBus.instance().submit(self)
        self._submitted = True

    # ------------------------------------------------------------------
    # Introspection helpers
    # ------------------------------------------------------------------

    def __repr__(self) -> str:  # pragma: no cover
        return (
            f"<PipelineBlueprint name={self.name!r} "
            f"nodes={len(self._nodes)} "
            f"connections={len(self._connections)}>"
        )


# ---------------------------------------------------------------------------
# Bus (singleton queue used to pass blueprints between script exec and UI)
# ---------------------------------------------------------------------------

class _PipelineBus:
    """
    Singleton queue that bridges script execution and the Qt main thread.

    Scripts call ``blueprint.submit()`` which pushes to this bus.
    After running user code, the scripting tab drains the bus and emits a
    signal that the main window handles.
    """

    _inst: Optional["_PipelineBus"] = None

    def __init__(self) -> None:
        self._pending: List[PipelineBlueprint] = []

    @classmethod
    def instance(cls) -> "_PipelineBus":
        if cls._inst is None:
            cls._inst = cls()
        return cls._inst

    def submit(self, bp: PipelineBlueprint) -> None:
        self._pending.append(bp)

    def drain(self) -> List[PipelineBlueprint]:
        """Return pending blueprints and clear the queue."""
        pending = list(self._pending)
        self._pending.clear()
        return pending

    def has_pending(self) -> bool:
        return bool(self._pending)


# ---------------------------------------------------------------------------
# Public factory function
# ---------------------------------------------------------------------------

def new_pipeline(name: str = "New Pipeline") -> PipelineBlueprint:
    """
    Create a :class:`PipelineBlueprint` for programmatic pipeline building.

    Call :meth:`~PipelineBlueprint.add_node` to add nodes,
    :meth:`~PipelineBlueprint.connect` to wire them, then
    :meth:`~PipelineBlueprint.submit` to queue creation.

    Example::

        from ml_app import new_pipeline

        p = new_pipeline("Iris Analysis")
        ds  = p.add_node("builtin_dataset", x=80,  y=180, builtin_dataset="iris")
        sc  = p.add_node("scale_data",      x=320, y=180)
        km  = p.add_node("kmeans",          x=560, y=180, n_clusters="3")
        p.connect(ds, "dataframe", sc, "df")
        p.connect(sc, "df",        km, "df")
        p.submit()
    """
    return PipelineBlueprint(name)
