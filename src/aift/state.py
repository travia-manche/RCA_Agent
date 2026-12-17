"""The LangGraph state object that flows through the pipeline.

Design rules, both of which exist to keep concurrent branches safe:

* **Single writer per field.** Each agent owns a slice of the state and never
  writes another agent's slice. When the graph fans out per-finding, two
  branches writing the same key would be a race; owning disjoint keys means
  there is nothing to race over.
* **Append-only for shared collections.** ``errors``, ``audit`` and
  ``token_usage`` are written by every node, so they use reducers rather than
  plain assignment. LangGraph merges concurrent updates through the reducer
  instead of last-write-wins.
"""

from __future__ import annotations

import operator
from datetime import UTC, datetime
from typing import Annotated, Any, TypedDict

from aift.models import (
    AuditEntry,
    ErrorCluster,
    FindingBundle,
    LogFinding,
    TokenUsage,
)
from aift.taxonomy import ExtractionStatus


def merge_token_usage(left: TokenUsage, right: TokenUsage) -> TokenUsage:
    """Reducer that sums token usage across concurrent branches.

    Args:
        left: Accumulated usage so far.
        right: Usage reported by a node that just finished.

    Returns:
        The summed usage.
    """
    return left.add(right)


def merge_bundles(
    left: dict[str, FindingBundle], right: dict[str, FindingBundle]
) -> dict[str, FindingBundle]:
    """Reducer that merges per-finding bundles keyed by fingerprint.

    When the graph fans out, each branch returns a dict containing only the
    fingerprint it processed. Because branches own disjoint keys, a shallow
    merge is sufficient and order-independent.

    Args:
        left: Bundles accumulated so far.
        right: Bundles from a node that just finished.

    Returns:
        A new merged dict; neither input is mutated.
    """
    merged = dict(left)
    merged.update(right)
    return merged


class TriageState(TypedDict, total=False):
    """State carried through the triage graph.

    ``total=False`` because nodes return partial updates - LangGraph merges
    each node's returned dict into the running state rather than requiring a
    node to reconstruct the whole object.

    Field ownership:

    ===========================  ==================================
    Field                        Written by
    ===========================  ==================================
    ``run_id`` .. ``trigger_*``  caller (graph input)
    ``clusters``, ``findings``   ``agents.log_analysis``
    ``extraction_status``        ``agents.log_analysis``
    ``bundles`` (history slot)   ``agents.incident_history``
    ``bundles`` (rca slot)       ``agents.root_cause``
    ``bundles`` (ticket slot)    ``agents.ticketing``
    ``terminal_reason``          whichever node ends the run
    ``errors`` / ``audit``       every node (append-only)
    ``token_usage``              every node (summed)
    ===========================  ==================================
    """

    # --- Input -------------------------------------------------------------
    run_id: str
    s3_prefix: str
    triggered_at: datetime
    trigger_source: str

    # --- Agent 1: log analysis --------------------------------------------
    clusters: list[ErrorCluster]
    findings: list[LogFinding]
    extraction_status: ExtractionStatus
    files_scanned: int
    bytes_scanned: int

    # --- Agents 2-4: per-finding results ----------------------------------
    # Keyed by fingerprint so parallel branches write disjoint keys.
    bundles: Annotated[dict[str, FindingBundle], merge_bundles]

    # --- Human-in-the-loop -------------------------------------------------
    pending_approval: list[str]          # fingerprints awaiting a human decision
    approvals: dict[str, bool]           # fingerprint -> approved?
    approval_notes: dict[str, str]       # fingerprint -> reviewer comment

    # --- Cross-cutting -----------------------------------------------------
    errors: Annotated[list[str], operator.add]
    audit: Annotated[list[AuditEntry], operator.add]
    token_usage: Annotated[TokenUsage, merge_token_usage]
    terminal_reason: str


def new_state(
    run_id: str,
    s3_prefix: str,
    trigger_source: str = "manual",
) -> TriageState:
    """Build a fresh state object for a run.

    Args:
        run_id: Identifier of the pipeline run being triaged. Also used as the
            LangGraph ``thread_id``, which is what makes a run resumable after
            a crash and gives HITL interrupts somewhere to park.
        s3_prefix: Resolved S3 prefix holding this run's logs.
        trigger_source: How the run was started - ``manual``, ``s3_event``,
            ``schedule``. Recorded for later analysis of which triggers
            produce useful tickets.

    Returns:
        An initialised :class:`TriageState` with all collections empty.
    """
    return TriageState(
        run_id=run_id,
        s3_prefix=s3_prefix,
        triggered_at=datetime.now(UTC),
        trigger_source=trigger_source,
        clusters=[],
        findings=[],
        extraction_status=ExtractionStatus.OK,
        files_scanned=0,
        bytes_scanned=0,
        bundles={},
        pending_approval=[],
        approvals={},
        approval_notes={},
        errors=[],
        audit=[],
        token_usage=TokenUsage(),
        terminal_reason="",
    )


def audit(node: str, event: str, **detail: Any) -> list[AuditEntry]:
    """Build a single-entry audit list for a node to return.

    Nodes return partial state updates, and ``audit`` uses an append reducer,
    so a node contributes entries by returning a list. This helper keeps that
    at one line::

        return {"audit": audit("agent_1", "extracted", findings=len(findings))}

    Args:
        node: Name of the emitting node.
        event: Short event identifier, e.g. ``"extracted"``.
        **detail: Structured context. Keep it small and JSON-serialisable -
            these entries are persisted with the checkpoint.

    Returns:
        A one-element list ready to merge into state.
    """
    return [AuditEntry(node=node, event=event, detail=detail)]
