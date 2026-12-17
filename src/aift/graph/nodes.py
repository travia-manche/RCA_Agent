"""LangGraph nodes.

Each node is a thin wrapper: call an agent, merge the result into state. The
agents hold the logic and are unit-testable without a graph; these functions
handle only state plumbing and audit entries.

Two conventions, both required for correctness under the parallel fan-out:

* **Return partial updates.** A node returns only the keys it owns. LangGraph
  merges them, applying the reducers declared in :mod:`aift.state`.
* **Never mutate the state argument.** Mutating in place bypasses the
  reducers, which produces lost updates the moment two branches run
  concurrently.
"""

from __future__ import annotations

import logging
from typing import Any

from aift.agents.incident_history import IncidentHistoryAgent
from aift.agents.log_analysis import LogAnalysisAgent
from aift.agents.root_cause import ChangeRecord, RootCauseAgent
from aift.agents.ticketing import TicketingAgent
from aift.models import FindingBundle, TokenUsage
from aift.state import TriageState, audit
from aift.taxonomy import ExtractionStatus, RCAOutcome, RecurrenceVerdict

logger = logging.getLogger(__name__)


def _distinct_components(state: TriageState) -> int:
    """Count how many distinct components failed in this run.

    Several components failing at once usually indicates one infrastructure
    event rather than N unrelated bugs, which the routing table uses to raise
    priority.

    Args:
        state: Current graph state.

    Returns:
        Number of distinct components across all findings.
    """
    return len({finding.component for finding in state.get("findings", [])})


def make_log_analysis_node(agent: LogAnalysisAgent):
    """Build the Agent 1 node.

    Args:
        agent: The log analysis agent.

    Returns:
        A node callable for the graph.
    """

    def node(state: TriageState) -> dict[str, Any]:
        """Fetch, filter and classify this run's logs.

        Args:
            state: Current graph state.

        Returns:
            A partial state update carrying findings and extraction status.
        """
        run_id = state["run_id"]
        prefix = state["s3_prefix"]
        logger.info("[%s] analysing logs under %s", run_id, prefix)

        try:
            result = agent.analyze(prefix)
        except Exception as exc:  # noqa: BLE001 - a node must not crash the graph
            logger.exception("[%s] log analysis failed", run_id)
            return {
                "extraction_status": ExtractionStatus.FAILED,
                "errors": [f"log_analysis: {type(exc).__name__}: {exc}"],
                "audit": audit("log_analysis", "failed", error=str(exc)),
                "terminal_reason": "Log analysis failed.",
            }

        # Seed a bundle per finding so downstream nodes have somewhere to
        # write without needing to create entries themselves.
        bundles = {
            finding.fingerprint: FindingBundle(finding=finding) for finding in result.findings
        }

        return {
            "findings": result.findings,
            "clusters": result.clusters,
            "extraction_status": result.status,
            "files_scanned": result.files_scanned,
            "bytes_scanned": result.bytes_scanned,
            "bundles": bundles,
            "token_usage": result.usage,
            "audit": audit(
                "log_analysis",
                "extracted",
                findings=len(result.findings),
                clusters=len(result.clusters),
                files=result.files_scanned,
                status=result.status.value,
                notes=result.notes,
            ),
        }

    return node


def make_incident_history_node(agent: IncidentHistoryAgent):
    """Build the Agent 2 node.

    Args:
        agent: The incident history agent.

    Returns:
        A node callable for the graph.
    """

    def node(state: TriageState) -> dict[str, Any]:
        """Correlate every finding against historical incidents.

        Args:
            state: Current graph state.

        Returns:
            A partial state update with history attached to each bundle.
        """
        run_id = state["run_id"]
        bundles = dict(state.get("bundles", {}))
        total_usage = TokenUsage()
        entries = []

        for fingerprint, bundle in bundles.items():
            try:
                history, usage = agent.correlate(bundle.finding)
            except Exception as exc:  # noqa: BLE001
                logger.exception("[%s] history correlation failed for %s", run_id, fingerprint)
                entries.extend(
                    audit("incident_history", "failed", fingerprint=fingerprint, error=str(exc))
                )
                continue

            total_usage = total_usage.add(usage)
            bundles[fingerprint] = bundle.model_copy(update={"history": history})
            entries.extend(
                audit(
                    "incident_history",
                    "correlated",
                    fingerprint=fingerprint,
                    verdict=history.verdict.value,
                    candidates=len(history.matches),
                    endorsed=len(history.endorsed_matches()),
                )
            )

        return {"bundles": bundles, "token_usage": total_usage, "audit": entries}

    return node


def make_root_cause_node(
    agent: RootCauseAgent,
    change_lookup: Any | None = None,
):
    """Build the Agent 3 node.

    Args:
        agent: The root cause agent.
        change_lookup: Optional callable taking a component value and
            returning recent :class:`~aift.agents.root_cause.ChangeRecord`
            entries. Recent deploys are frequently the single most
            informative input to an analysis, so wiring this up is worth the
            effort even if the source is a flat file.

    Returns:
        A node callable for the graph.
    """

    def node(state: TriageState) -> dict[str, Any]:
        """Analyse each finding that still needs a root cause.

        Args:
            state: Current graph state.

        Returns:
            A partial state update with analyses attached to each bundle.
        """
        run_id = state["run_id"]
        bundles = dict(state.get("bundles", {}))
        total_usage = TokenUsage()
        entries = []

        for fingerprint, bundle in bundles.items():
            history = bundle.history

            # An open incident already covers this failure; the ticketing
            # node will comment on it. Paying for a fresh analysis would
            # duplicate work that is already recorded on that incident.
            if history is not None and history.verdict == RecurrenceVerdict.RECURRING_OPEN:
                entries.extend(
                    audit(
                        "root_cause",
                        "skipped",
                        fingerprint=fingerprint,
                        reason="recurrence of an open incident",
                    )
                )
                continue

            changes: list[ChangeRecord] = []
            if change_lookup is not None:
                try:
                    changes = list(change_lookup(bundle.finding.component.value))
                except Exception as exc:  # noqa: BLE001
                    logger.warning("[%s] change lookup failed: %s", run_id, exc)

            try:
                rca, usage, report = agent.analyze(bundle.finding, history, changes)
            except Exception as exc:  # noqa: BLE001
                logger.exception("[%s] root cause analysis failed for %s", run_id, fingerprint)
                entries.extend(
                    audit("root_cause", "failed", fingerprint=fingerprint, error=str(exc))
                )
                continue

            total_usage = total_usage.add(usage)
            bundles[fingerprint] = bundle.model_copy(update={"rca": rca})
            entries.extend(
                audit(
                    "root_cause",
                    "analysed",
                    fingerprint=fingerprint,
                    outcome=rca.outcome.value,
                    confidence=rca.confidence,
                    evidence=len(rca.evidence),
                    dropped_citations=len(report.dropped_citations),
                    adjustments=report.adjustments,
                )
            )

        return {"bundles": bundles, "token_usage": total_usage, "audit": entries}

    return node


def make_approval_gate_node(require_approval: bool, auto_approve_confidence: float):
    """Build the human-in-the-loop gate.

    Deciding *which* findings need review is policy, so it lives in code
    rather than being inferred. A finding is auto-approved only when the
    analysis resolved confidently; anything inconclusive, flagged for human
    attention, or merely low-confidence goes to a person.

    Args:
        require_approval: Whether the gate is active at all. Start with this
            on, measure the edit rate for a few weeks, then relax it.
        auto_approve_confidence: Confidence at or above which a RESOLVED
            analysis may proceed without review.

    Returns:
        A node callable for the graph.
    """

    def node(state: TriageState) -> dict[str, Any]:
        """Mark findings that need human review before a ticket is filed.

        Args:
            state: Current graph state.

        Returns:
            A partial state update listing fingerprints awaiting approval.
        """
        if not require_approval:
            return {"audit": audit("approval_gate", "disabled")}

        pending: list[str] = []
        for fingerprint, bundle in state.get("bundles", {}).items():
            rca = bundle.rca
            if rca is None:
                # No analysis ran - most likely a recurrence of an open
                # incident, which only results in a comment.
                continue
            if rca.outcome == RCAOutcome.RESOLVED and rca.confidence >= auto_approve_confidence:
                continue
            pending.append(fingerprint)

        return {
            "pending_approval": pending,
            "audit": audit(
                "approval_gate",
                "evaluated",
                pending=len(pending),
                auto_approved=len(state.get("bundles", {})) - len(pending),
            ),
        }

    return node


def make_ticketing_node(agent: TicketingAgent):
    """Build the Agent 4 node.

    Args:
        agent: The ticketing agent.

    Returns:
        A node callable for the graph.
    """

    def node(state: TriageState) -> dict[str, Any]:
        """Route and file a ticket for each finding.

        Args:
            state: Current graph state.

        Returns:
            A partial state update with ticket results attached.
        """
        run_id = state["run_id"]
        bundles = dict(state.get("bundles", {}))
        approvals = state.get("approvals", {})
        pending = set(state.get("pending_approval", []))
        component_count = _distinct_components(state)
        total_usage = TokenUsage()
        entries = []

        for fingerprint, bundle in bundles.items():
            # Respect an explicit human rejection.
            if fingerprint in pending and approvals.get(fingerprint) is False:
                entries.extend(
                    audit(
                        "ticketing",
                        "rejected_by_human",
                        fingerprint=fingerprint,
                        note=state.get("approval_notes", {}).get(fingerprint, ""),
                    )
                )
                continue

            try:
                outcome = agent.process(
                    run_id, bundle, distinct_components_in_run=component_count
                )
            except Exception as exc:  # noqa: BLE001
                logger.exception("[%s] ticketing failed for %s", run_id, fingerprint)
                entries.extend(
                    audit("ticketing", "failed", fingerprint=fingerprint, error=str(exc))
                )
                continue

            total_usage = total_usage.add(outcome.usage)
            bundles[fingerprint] = bundle.model_copy(update={"ticket": outcome.result})
            entries.extend(
                audit(
                    "ticketing",
                    outcome.result.action.value.lower(),
                    fingerprint=fingerprint,
                    external_id=outcome.result.external_id,
                    team=outcome.result.assigned_team,
                    priority=outcome.result.priority,
                    notes=outcome.notes,
                )
            )

        return {"bundles": bundles, "token_usage": total_usage, "audit": entries}

    return node


def finalize_node(state: TriageState) -> dict[str, Any]:
    """Summarise the run.

    Args:
        state: Current graph state.

    Returns:
        A partial state update carrying the terminal reason.
    """
    bundles = state.get("bundles", {})
    created = sum(
        1
        for bundle in bundles.values()
        if bundle.ticket is not None and bundle.ticket.action.value == "CREATED"
    )
    reason = state.get("terminal_reason") or (
        f"Processed {len(bundles)} finding(s); created {created} ticket(s)."
    )
    return {
        "terminal_reason": reason,
        "audit": audit("finalize", "complete", findings=len(bundles), tickets_created=created),
    }
