"""The four agents.

Each agent is a plain class with injected collaborators - no global state, no
framework coupling. The LangGraph nodes in :mod:`aift.graph` are thin wrappers
that call these and merge the results into state, which keeps the agents
unit-testable without constructing a graph.

================================  ==========================================
Agent                             Judgment it performs
================================  ==========================================
:class:`~aift.agents.log_analysis.LogAnalysisAgent`
                                  Classify an unfamiliar error
:class:`~aift.agents.incident_history.IncidentHistoryAgent`
                                  Decide whether a past incident is the same issue
:class:`~aift.agents.root_cause.RootCauseAgent`
                                  Reason about cause, or abstain
:class:`~aift.agents.ticketing.TicketingAgent`
                                  Write the ticket narrative
================================  ==========================================

Everything else those agents do - retrieval, routing, priority, idempotency,
rate limiting - is deterministic code.
"""

from aift.agents.incident_history import IncidentHistoryAgent
from aift.agents.log_analysis import ExtractionResult, LogAnalysisAgent
from aift.agents.root_cause import ChangeRecord, RCAContext, RootCauseAgent
from aift.agents.ticketing import TicketingAgent, TicketingOutcome

__all__ = [
    "ChangeRecord",
    "ExtractionResult",
    "IncidentHistoryAgent",
    "LogAnalysisAgent",
    "RCAContext",
    "RootCauseAgent",
    "TicketingAgent",
    "TicketingOutcome",
]
