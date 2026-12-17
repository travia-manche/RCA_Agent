"""Graph assembly: nodes, conditional edges, checkpointing.

The topology is a deterministic pipeline with a few conditional branches, not
a supervisor agent choosing the next step. Every branch below is a rule you
can read, test, and explain to an on-call engineer at 3am - which a
model-driven router is not, at higher cost and with no audit trail.

::

    START
      |
      v
    [log_analysis] --(no errors)------> [finalize]  (clean run)
      |            --(failed)---------> [finalize]
      v
    [incident_history]
      |
      v
    [root_cause]        (skips findings that recur an open incident)
      |
      v
    [approval_gate] ----(pending)-----> INTERRUPT  (resume with approvals)
      |
      v
    [ticketing]
      |
      v
    [finalize] --> END

Checkpointing is on by default and uses ``run_id`` as the thread id. That
gives resumability after a crash, somewhere for the human-approval interrupt
to park, and a replayable trace - for roughly five lines of setup.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from aift.agents.incident_history import IncidentHistoryAgent
from aift.agents.log_analysis import LogAnalysisAgent
from aift.agents.root_cause import RootCauseAgent
from aift.agents.ticketing import TicketingAgent
from aift.config import Settings, get_settings
from aift.graph.nodes import (
    finalize_node,
    make_approval_gate_node,
    make_incident_history_node,
    make_log_analysis_node,
    make_root_cause_node,
    make_ticketing_node,
)
from aift.state import TriageState
from aift.taxonomy import ExtractionStatus

logger = logging.getLogger(__name__)

# Node names, referenced by edges and by the interrupt configuration.
NODE_LOG_ANALYSIS = "log_analysis"
NODE_INCIDENT_HISTORY = "incident_history"
NODE_ROOT_CAUSE = "root_cause"
NODE_APPROVAL_GATE = "approval_gate"
NODE_TICKETING = "ticketing"
NODE_FINALIZE = "finalize"


def route_after_extraction(state: TriageState) -> str:
    """Decide whether to continue after log analysis.

    Two early exits, both common:

    * **No errors** - the overwhelmingly common case. A clean run must
      terminate here rather than falling through into correlation and
      analysis of nothing.
    * **Extraction failed** - there is nothing downstream can work with, so
      failing fast beats producing an empty ticket.

    Args:
        state: Current graph state.

    Returns:
        The name of the next node.
    """
    status = state.get("extraction_status")

    if status == ExtractionStatus.FAILED:
        return NODE_FINALIZE

    if status == ExtractionStatus.NO_ERRORS_FOUND or not state.get("findings"):
        return NODE_FINALIZE

    return NODE_INCIDENT_HISTORY


def build_graph(
    *,
    log_agent: LogAnalysisAgent,
    history_agent: IncidentHistoryAgent,
    rca_agent: RootCauseAgent,
    ticketing_agent: TicketingAgent,
    settings: Settings | None = None,
    checkpointer: Any | None = None,
    change_lookup: Any | None = None,
) -> Any:
    """Assemble and compile the triage graph.

    Args:
        log_agent: Agent 1.
        history_agent: Agent 2.
        rca_agent: Agent 3.
        ticketing_agent: Agent 4.
        settings: Application settings.
        checkpointer: LangGraph checkpointer. One is created from settings if
            omitted. Pass ``False`` to disable checkpointing entirely, which
            also disables the human-approval interrupt.
        change_lookup: Optional callable returning recent changes for a
            component.

    Returns:
        A compiled LangGraph application.

    Raises:
        RuntimeError: If langgraph is not installed.
    """
    try:
        from langgraph.graph import END, START, StateGraph
    except ImportError as exc:  # pragma: no cover - environment issue
        raise RuntimeError(
            "langgraph is required to build the triage graph. "
            "Install with: pip install -e ."
        ) from exc

    resolved = settings or get_settings()

    graph = StateGraph(TriageState)

    graph.add_node(NODE_LOG_ANALYSIS, make_log_analysis_node(log_agent))
    graph.add_node(NODE_INCIDENT_HISTORY, make_incident_history_node(history_agent))
    graph.add_node(NODE_ROOT_CAUSE, make_root_cause_node(rca_agent, change_lookup))
    graph.add_node(
        NODE_APPROVAL_GATE,
        make_approval_gate_node(
            require_approval=resolved.safety.require_human_approval,
            auto_approve_confidence=resolved.thresholds.rca_auto_approve_confidence,
        ),
    )
    graph.add_node(NODE_TICKETING, make_ticketing_node(ticketing_agent))
    graph.add_node(NODE_FINALIZE, finalize_node)

    graph.add_edge(START, NODE_LOG_ANALYSIS)

    # The only conditional branch: stop early on a clean or failed run.
    graph.add_conditional_edges(
        NODE_LOG_ANALYSIS,
        route_after_extraction,
        {
            NODE_INCIDENT_HISTORY: NODE_INCIDENT_HISTORY,
            NODE_FINALIZE: NODE_FINALIZE,
        },
    )

    graph.add_edge(NODE_INCIDENT_HISTORY, NODE_ROOT_CAUSE)
    graph.add_edge(NODE_ROOT_CAUSE, NODE_APPROVAL_GATE)
    graph.add_edge(NODE_APPROVAL_GATE, NODE_TICKETING)
    graph.add_edge(NODE_TICKETING, NODE_FINALIZE)
    graph.add_edge(NODE_FINALIZE, END)

    if checkpointer is False:
        return graph.compile()

    resolved_checkpointer = (
        checkpointer if checkpointer is not None else build_checkpointer(resolved)
    )

    # Interrupting *before* ticketing is what makes the approval gate real:
    # execution stops with the analysis complete and nothing filed, and
    # resumes only once a human supplies approvals.
    interrupt_before = (
        [NODE_TICKETING] if resolved.safety.require_human_approval else []
    )

    return graph.compile(
        checkpointer=resolved_checkpointer,
        interrupt_before=interrupt_before,
    )


def build_checkpointer(settings: Settings | None = None) -> Any:
    """Create a checkpointer from settings.

    SQLite by default so the system runs with no infrastructure. Point
    ``checkpoint_db`` at Postgres for production, where several workers need
    to share state.

    Args:
        settings: Application settings.

    Returns:
        A LangGraph checkpointer, or ``None`` if no backend is installed -
        in which case the graph runs without persistence and the approval
        interrupt is unavailable.
    """
    resolved = settings or get_settings()
    path = resolved.resolve_path(Path(resolved.checkpoint_db))
    path.parent.mkdir(parents=True, exist_ok=True)

    try:
        from langgraph.checkpoint.sqlite import SqliteSaver
    except ImportError:
        logger.warning(
            "langgraph-checkpoint-sqlite is not installed; running without "
            "checkpointing. Resumability and human-approval interrupts are "
            "disabled. Install with: pip install -e ."
        )
        return None

    import sqlite3

    # check_same_thread=False because LangGraph may touch the connection from
    # a worker thread during a parallel fan-out.
    connection = sqlite3.connect(str(path), check_same_thread=False)
    return SqliteSaver(connection)


def thread_config(run_id: str) -> dict[str, Any]:
    """Build the LangGraph config for a run.

    Using ``run_id`` as the thread id is what ties a resumed invocation back
    to its checkpoint - re-invoking with the same run id continues that run
    rather than starting a new one.

    Args:
        run_id: Pipeline run identifier.

    Returns:
        A config dict suitable for ``invoke`` / ``stream``.
    """
    return {"configurable": {"thread_id": run_id}}
