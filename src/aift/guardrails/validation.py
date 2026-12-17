"""Output validation and citation verification.

Everything a model returns passes through here before it is allowed to
influence a ticket. Three checks, in increasing order of importance:

1. **Enum coercion** - out-of-vocabulary ``component``/``error_type`` values
   become ``UNKNOWN`` rather than flowing into a routing table that has no
   entry for them.
2. **Confidence flooring** - an RCA whose confidence sits below the configured
   threshold is demoted to ``INSUFFICIENT_EVIDENCE`` regardless of what the
   model claimed about itself.
3. **Citation verification** - every ``incident_id`` and ``document_id`` cited
   by the RCA agent is checked against the real incident store and document
   index. This is the single highest-value guardrail in the system: a
   hallucinated incident id that reaches the ticket produces a confident,
   well-written, entirely fictional root cause, and an engineer will act on it.
   The check costs three lines and eliminates that whole class of failure.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field

from aift.models import Evidence, LogFinding, RootCauseAnalysis
from aift.taxonomy import (
    Component,
    ErrorType,
    RCAOutcome,
    Severity,
    normalize_component,
    normalize_error_type,
    normalize_severity,
)

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class ValidationReport:
    """Record of what validation changed and why.

    Attributes:
        adjustments: Human-readable descriptions of each change applied.
        dropped_citations: Citation ids that did not resolve to real records.
        unknown_values: Out-of-vocabulary values coerced to ``UNKNOWN``.
    """

    adjustments: list[str] = field(default_factory=list)
    dropped_citations: list[str] = field(default_factory=list)
    unknown_values: list[str] = field(default_factory=list)

    @property
    def modified(self) -> bool:
        """Whether validation changed anything.

        Returns:
            True if any adjustment was applied.
        """
        return bool(self.adjustments)

    def summary(self) -> str:
        """One-line description for the audit trail.

        Returns:
            Semicolon-joined adjustments, or ``"valid"`` when nothing changed.
        """
        return "; ".join(self.adjustments) if self.adjustments else "valid"


# ---------------------------------------------------------------------------
# Agent 1 output
# ---------------------------------------------------------------------------


def validate_finding(finding: LogFinding) -> tuple[LogFinding, ValidationReport]:
    """Coerce a finding's enum fields into the controlled vocabulary.

    The model is schema-constrained, so this rarely fires - but "rarely" is not
    "never", and an unrecognised component silently breaks Agent 2's SQL filter
    and Agent 4's routing lookup. Coercing to ``UNKNOWN`` keeps the pipeline
    correct and surfaces a countable metric.

    Args:
        finding: A finding as returned by the extraction agent.

    Returns:
        A ``(validated_finding, report)`` tuple. The input is never mutated.
    """
    report = ValidationReport()
    updates: dict[str, object] = {}

    component = normalize_component(str(finding.component))
    if component != finding.component:
        report.unknown_values.append(f"component={finding.component}")
        report.adjustments.append(f"component {finding.component} -> {component}")
        updates["component"] = component

    error_type = normalize_error_type(str(finding.error_type))
    if error_type != finding.error_type:
        report.unknown_values.append(f"error_type={finding.error_type}")
        report.adjustments.append(f"error_type {finding.error_type} -> {error_type}")
        updates["error_type"] = error_type

    severity = normalize_severity(str(finding.severity))
    if severity != finding.severity:
        report.adjustments.append(f"severity {finding.severity} -> {severity}")
        updates["severity"] = severity

    # Confidence is schema-bounded to [0, 1], but a model that returns 1.0 for
    # everything is a calibration problem, not a validation one - that is
    # caught by the calibration eval, not here.
    if not updates:
        return finding, report
    return finding.model_copy(update=updates), report


def validate_findings(
    findings: Iterable[LogFinding],
) -> tuple[list[LogFinding], ValidationReport]:
    """Validate a batch of findings.

    Args:
        findings: Findings from the extraction agent.

    Returns:
        A ``(validated_findings, merged_report)`` tuple.
    """
    merged = ValidationReport()
    validated: list[LogFinding] = []
    for finding in findings:
        clean, report = validate_finding(finding)
        validated.append(clean)
        merged.adjustments.extend(report.adjustments)
        merged.unknown_values.extend(report.unknown_values)
    return validated, merged


# ---------------------------------------------------------------------------
# Agent 3 output
# ---------------------------------------------------------------------------


def verify_citations(
    rca: RootCauseAnalysis,
    *,
    incident_exists: Callable[[str], bool],
    document_exists: Callable[[str], bool],
    known_log_locations: set[str] | None = None,
) -> tuple[RootCauseAnalysis, ValidationReport]:
    """Strip citations that do not resolve to real records.

    This is the guardrail that matters most. The RCA agent is asked to ground
    every claim in a specific incident id, document chunk id or log location.
    Nothing stops it from producing an id that looks right and does not exist -
    and a fabricated citation is *more* dangerous than a missing one, because
    it makes a wrong conclusion look substantiated.

    When citations are dropped, confidence is reduced proportionally: the
    analysis has lost part of the support it claimed, so it should no longer
    be trusted at the level the model asserted. If every piece of evidence is
    fabricated, the outcome is forced to ``INSUFFICIENT_EVIDENCE`` - a
    conclusion resting entirely on invented sources is not a conclusion.

    Args:
        rca: The analysis to verify.
        incident_exists: Predicate returning True if an incident id is real.
        document_exists: Predicate returning True if a document chunk id is real.
        known_log_locations: Log locations supplied to the agent in its prompt.
            When provided, log citations outside this set are dropped too.
            Pass ``None`` to skip log-citation checking.

    Returns:
        A ``(verified_rca, report)`` tuple. The input is never mutated.
    """
    report = ValidationReport()
    kept: list[Evidence] = []

    for item in rca.evidence:
        source_id = item.source_id.strip()
        if not source_id:
            report.dropped_citations.append("<empty>")
            continue

        resolves = True
        if item.source_type == "incident":
            resolves = incident_exists(source_id)
        elif item.source_type == "document":
            resolves = document_exists(source_id)
        elif item.source_type == "log" and known_log_locations is not None:
            resolves = source_id in known_log_locations
        # "change" citations are not verified here: the change log is an
        # external system and may legitimately contain ids we cannot confirm
        # synchronously. Treat them as unverified-but-allowed.

        if resolves:
            kept.append(item)
        else:
            report.dropped_citations.append(f"{item.source_type}:{source_id}")

    if not report.dropped_citations:
        return rca, report

    dropped_count = len(report.dropped_citations)
    report.adjustments.append(
        f"dropped {dropped_count} unverifiable citation(s): "
        f"{', '.join(report.dropped_citations)}"
    )

    # Keep the id lists consistent with the surviving evidence.
    kept_incident_ids = [e.source_id for e in kept if e.source_type == "incident"]
    kept_document_ids = [e.source_id for e in kept if e.source_type == "document"]

    # Reduce confidence in proportion to the support that disappeared.
    original_total = len(rca.evidence)
    survival_ratio = len(kept) / original_total if original_total else 0.0
    adjusted_confidence = round(rca.confidence * survival_ratio, 3)
    report.adjustments.append(
        f"confidence {rca.confidence} -> {adjusted_confidence} (citations unverified)"
    )

    outcome = rca.outcome
    if not kept and rca.outcome == RCAOutcome.RESOLVED:
        # Every citation was fabricated. Whatever this is, it is not a
        # substantiated root cause.
        outcome = RCAOutcome.INSUFFICIENT_EVIDENCE
        report.adjustments.append(
            "outcome RESOLVED -> INSUFFICIENT_EVIDENCE (no verifiable evidence remained)"
        )

    logger.warning(
        "Citation verification dropped %d of %d citations for fingerprint %s",
        dropped_count, original_total, rca.fingerprint,
    )

    verified = rca.model_copy(
        update={
            "evidence": kept,
            "cited_incident_ids": kept_incident_ids,
            "cited_document_ids": kept_document_ids,
            "confidence": adjusted_confidence,
            "outcome": outcome,
        }
    )
    return verified, report


def apply_confidence_floor(
    rca: RootCauseAnalysis, min_confidence: float
) -> tuple[RootCauseAnalysis, ValidationReport]:
    """Demote an under-confident RCA to ``INSUFFICIENT_EVIDENCE``.

    The model states its own confidence; this enforces the policy threshold
    independently. Keeping the two separate means the threshold can be tuned
    from calibration data without touching the prompt.

    Args:
        rca: The analysis to check.
        min_confidence: Floor from ``settings.thresholds.rca_min_confidence``.

    Returns:
        A ``(adjusted_rca, report)`` tuple.
    """
    report = ValidationReport()

    if rca.outcome != RCAOutcome.RESOLVED:
        return rca, report

    problems: list[str] = []
    if rca.confidence < min_confidence:
        problems.append(f"confidence {rca.confidence} below floor {min_confidence}")
    if not rca.evidence:
        # A RESOLVED verdict with no citations is exactly the pattern the
        # grounding requirement exists to prevent.
        problems.append("no supporting evidence")

    if not problems:
        return rca, report

    report.adjustments.append(
        f"outcome RESOLVED -> INSUFFICIENT_EVIDENCE ({'; '.join(problems)})"
    )
    updates: dict[str, object] = {"outcome": RCAOutcome.INSUFFICIENT_EVIDENCE}

    # Give the engineer something to act on even though we are abstaining.
    if not rca.open_questions:
        updates["open_questions"] = [
            "Evidence was insufficient to confirm a root cause automatically. "
            "Manual investigation of the log excerpt and recent changes to the "
            "affected component is required."
        ]

    return rca.model_copy(update=updates), report


def validate_rca(
    rca: RootCauseAnalysis,
    *,
    min_confidence: float,
    incident_exists: Callable[[str], bool],
    document_exists: Callable[[str], bool],
    known_log_locations: set[str] | None = None,
) -> tuple[RootCauseAnalysis, ValidationReport]:
    """Run the full RCA validation chain.

    Order matters: citations are verified *first* so that the confidence
    reduction from dropped evidence is itself subject to the floor check. A
    0.9-confidence analysis whose evidence all evaporates should end up
    abstaining, not sitting at a reduced-but-still-passing score.

    Args:
        rca: The analysis to validate.
        min_confidence: Floor from configuration.
        incident_exists: Predicate for incident ids.
        document_exists: Predicate for document chunk ids.
        known_log_locations: Log locations the agent was actually shown.

    Returns:
        A ``(validated_rca, merged_report)`` tuple.
    """
    verified, citation_report = verify_citations(
        rca,
        incident_exists=incident_exists,
        document_exists=document_exists,
        known_log_locations=known_log_locations,
    )
    floored, floor_report = apply_confidence_floor(verified, min_confidence)

    merged = ValidationReport(
        adjustments=citation_report.adjustments + floor_report.adjustments,
        dropped_citations=citation_report.dropped_citations,
        unknown_values=citation_report.unknown_values,
    )
    return floored, merged
