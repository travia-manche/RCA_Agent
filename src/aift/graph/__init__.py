"""The LangGraph orchestration layer.

:mod:`~aift.graph.nodes` holds thin state-plumbing wrappers around the agents;
:mod:`~aift.graph.builder` assembles them into a compiled graph with
conditional edges, checkpointing and the human-approval interrupt.

The topology is a deterministic pipeline, not a supervisor agent picking the
next step. Every branch is a readable rule - which matters when someone has
to explain at 3am why a particular ticket was or was not filed.
"""

from aift.graph.builder import (
    NODE_APPROVAL_GATE,
    NODE_FINALIZE,
    NODE_INCIDENT_HISTORY,
    NODE_LOG_ANALYSIS,
    NODE_ROOT_CAUSE,
    NODE_TICKETING,
    build_checkpointer,
    build_graph,
    route_after_extraction,
    thread_config,
)

__all__ = [
    "NODE_APPROVAL_GATE",
    "NODE_FINALIZE",
    "NODE_INCIDENT_HISTORY",
    "NODE_LOG_ANALYSIS",
    "NODE_ROOT_CAUSE",
    "NODE_TICKETING",
    "build_checkpointer",
    "build_graph",
    "route_after_extraction",
    "thread_config",
]
