"""Agent 3: Root Cause Analysis.

The only genuinely agentic node, and the only one whose output an engineer
acts on directly. It gets the most capability (highest effort, adaptive
thinking) and the strictest output validation.

Inputs: the classified finding, confirmed historical incidents with their
recorded resolutions, retrieved runbook and postmortem excerpts, and recent
change history for the affected component.

Two design decisions carry most of the weight:

**Abstention is a first-class success.** ``INSUFFICIENT_EVIDENCE`` with sharp
open questions is a correct answer and is scored as a pass by the eval
harness. Without that, every round of prompt tuning quietly pushes the system
toward confident guessing, because guessing scores better on naive accuracy.
A plausible-but-wrong root cause costs an engineer hours; "I don't know, and
here is what would tell us" costs minutes.

**Every claim must be grounded.** The agent cites specific log locations,
incident ids and document chunk ids, and
:func:`aift.guardrails.validation.validate_rca` verifies each one resolves to
a real record before the analysis is allowed downstream. A fabricated citation
is worse than a missing one: it makes a wrong conclusion look substantiated.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass, field

from pydantic import BaseModel, Field

from aift.config import Settings, get_settings
from aift.guardrails.injection import sanitize_for_prompt
from aift.guardrails.validation import ValidationReport, validate_rca
from aift.llm import LLMClient, LLMError, LLMRefusalError
from aift.llm.prompts import ROOT_CAUSE_SYSTEM
from aift.models import (
    Evidence,
    HistoryResult,
    LogFinding,
    RootCauseAnalysis,
    TokenUsage,
)
from aift.rag.indexes import KnowledgeIndex
from aift.storage.incident_repo import IncidentRepository
from aift.taxonomy import RCAOutcome

logger = logging.getLogger(__name__)


class _EvidenceItem(BaseModel):
    """One citation supporting the analysis."""

    source_type: str = Field(description="log | incident | document | change")
    source_id: str = Field(
        description="Exact identifier from the input: a log location, incident id, "
        "document chunk id, or change id. Do not invent identifiers."
    )
    quote: str = Field(description="The specific text being relied upon.")
    relevance: str = Field(description="Why this supports the hypothesis.")


class _RCAResponse(BaseModel):
    """The model's analysis of one finding."""

    outcome: str = Field(
        description="RESOLVED | INSUFFICIENT_EVIDENCE | NEEDS_HUMAN"
    )
    hypothesis: str = Field(
        default="", description="The proposed root cause. Empty when abstaining."
    )
    evidence: list[_EvidenceItem] = Field(
        default_factory=list,
        description="Required when outcome is RESOLVED. Each entry must cite a "
        "real identifier supplied in the input.",
    )
    recommendation: str = Field(
        default="",
        description="A concrete next action - the config to change, the deploy to "
        "roll back. Not 'investigate the database'.",
    )
    open_questions: list[str] = Field(
        default_factory=list,
        description="Required when outcome is INSUFFICIENT_EVIDENCE: exactly what "
        "additional information would resolve the question.",
    )
    confidence: float = Field(description="0.0-1.0, honestly calibrated against evidence.")


@dataclass(slots=True)
class ChangeRecord:
    """A recent deploy or configuration change.

    Supplied by the caller from whatever change-tracking system exists. Often
    the single most informative input: a large share of production failures
    are traceable to something that shipped in the preceding hours.

    Attributes:
        change_id: Identifier, cited as ``source_type="change"``.
        description: What changed.
        component: Affected component.
        timestamp: When it shipped, ISO 8601.
        author: Who shipped it.
    """

    change_id: str
    description: str
    component: str = ""
    timestamp: str = ""
    author: str = ""


@dataclass(slots=True)
class RCAContext:
    """Everything assembled for one analysis.

    Attributes:
        finding: The failure being analysed.
        history: Confirmed historical matches.
        knowledge_chunks: Retrieved runbook and postmortem excerpts.
        changes: Recent changes to the affected component.
        log_locations: Log locations the agent was shown. Citations outside
            this set are stripped by the validator.
    """

    finding: LogFinding
    history: HistoryResult | None = None
    knowledge_chunks: list = field(default_factory=list)
    changes: list[ChangeRecord] = field(default_factory=list)
    log_locations: set[str] = field(default_factory=set)


def _abstain(fingerprint: str, reason: str, questions: Sequence[str]) -> RootCauseAnalysis:
    """Build an abstaining analysis.

    Args:
        fingerprint: The finding's fingerprint.
        reason: Why the analysis could not proceed.
        questions: What would resolve it.

    Returns:
        An :class:`~aift.models.RootCauseAnalysis` with outcome
        ``INSUFFICIENT_EVIDENCE``.
    """
    return RootCauseAnalysis(
        fingerprint=fingerprint,
        outcome=RCAOutcome.INSUFFICIENT_EVIDENCE,
        hypothesis="",
        evidence=[],
        recommendation="",
        open_questions=[reason, *questions],
        confidence=0.0,
    )


class RootCauseAgent:
    """Reasons about why a failure happened.

    Args:
        repository: Incident store, used for citation verification and to
            fetch full detail on confirmed matches.
        knowledge_index: Runbook and postmortem index. Omit to analyse
            without a knowledge base, which materially weakens
            recommendations.
        llm: Model adapter.
        settings: Application settings.
    """

    def __init__(
        self,
        repository: IncidentRepository,
        llm: LLMClient,
        knowledge_index: KnowledgeIndex | None = None,
        settings: Settings | None = None,
    ) -> None:
        """Store collaborators."""
        self._repository = repository
        self._knowledge_index = knowledge_index
        self._llm = llm
        self._settings = settings or get_settings()

    def analyze(
        self,
        finding: LogFinding,
        history: HistoryResult | None = None,
        changes: Sequence[ChangeRecord] | None = None,
    ) -> tuple[RootCauseAnalysis, TokenUsage, ValidationReport]:
        """Determine the root cause of one finding, or abstain.

        Args:
            finding: The failure to analyse.
            history: Confirmed historical matches, if Agent 2 ran.
            changes: Recent changes to the affected component.

        Returns:
            A ``(analysis, usage, validation_report)`` tuple. The analysis has
            already passed citation verification and the confidence floor, so
            callers can use it directly.
        """
        context = self._build_context(finding, history, changes)
        raw, usage = self._invoke(context)
        verified, report = self._validate(raw, context)

        if report.modified:
            logger.info(
                "RCA for %s adjusted by validation: %s", finding.fingerprint, report.summary()
            )

        return verified, usage, report

    def _build_context(
        self,
        finding: LogFinding,
        history: HistoryResult | None,
        changes: Sequence[ChangeRecord] | None,
    ) -> RCAContext:
        """Gather everything the analysis needs.

        Args:
            finding: The failure being analysed.
            history: Confirmed historical matches.
            changes: Recent changes.

        Returns:
            A populated :class:`RCAContext`.
        """
        knowledge_chunks = []
        if self._knowledge_index is not None and len(self._knowledge_index) > 0:
            # Query with the error code and summary rather than the raw
            # excerpt: the excerpt is mostly stack frames and timestamps,
            # which retrieve poorly.
            query = f"{finding.error_code} {finding.component.value} {finding.summary}"
            knowledge_chunks = self._knowledge_index.search(
                query,
                top_k=self._settings.rag.top_k_knowledge,
                min_score=self._settings.rag.min_similarity,
            )

        location = f"{finding.source_file}:{finding.line_number}"
        return RCAContext(
            finding=finding,
            history=history,
            knowledge_chunks=knowledge_chunks,
            changes=list(changes or []),
            log_locations={location, finding.source_file},
        )

    def _render(self, context: RCAContext) -> str:
        """Render the context as a prompt.

        Args:
            context: The assembled context.

        Returns:
            The user turn.
        """
        finding = context.finding
        excerpt, _ = sanitize_for_prompt(finding.raw_excerpt, tag="log_excerpt", max_chars=3000)
        location = f"{finding.source_file}:{finding.line_number}"

        sections: list[str] = [
            "## The failure",
            f"error_code: {finding.error_code}",
            f"component: {finding.component.value}",
            f"error_type: {finding.error_type.value}",
            f"severity: {finding.severity.value}",
            f"occurrences: {finding.occurrence_count}",
            f"summary: {finding.summary}",
            f"log location (cite as source_id): {location}",
            excerpt,
        ]

        # --- Historical context ---------------------------------------
        endorsed = context.history.endorsed_matches() if context.history else []
        if endorsed:
            sections.append(f"## Confirmed prior occurrences ({len(endorsed)})")
            sections.append(
                f"recurrence verdict: {context.history.verdict.value} "
                f"- {context.history.rationale}"
            )
            for match in endorsed:
                record = match.incident
                block = [
                    f"### {record.incident_id}  (cite as source_id)",
                    f"status: {record.status.value}",
                ]
                if record.last_seen:
                    block.append(f"last_seen: {record.last_seen.isoformat()}")
                description, _ = sanitize_for_prompt(
                    record.error_description, tag="incident_text", max_chars=1000
                )
                block.append(description)
                if record.root_cause:
                    cause, _ = sanitize_for_prompt(
                        record.root_cause, tag="incident_text", max_chars=1000
                    )
                    block.append(f"recorded root cause:\n{cause}")
                if record.resolution_notes:
                    resolution, _ = sanitize_for_prompt(
                        record.resolution_notes, tag="incident_text", max_chars=1000
                    )
                    block.append(f"recorded resolution:\n{resolution}")
                sections.append("\n".join(block))
        else:
            sections.append("## Confirmed prior occurrences\nNone. This appears to be new.")

        # --- Knowledge base -------------------------------------------
        if context.knowledge_chunks:
            sections.append(f"## Runbook and postmortem excerpts ({len(context.knowledge_chunks)})")
            for chunk in context.knowledge_chunks:
                text, _ = sanitize_for_prompt(chunk.text, tag="document", max_chars=2000)
                sections.append(
                    f"### {chunk.chunk_id}  (cite as source_id)\n"
                    f"relevance score: {chunk.score:.2f}\n{text}"
                )
        else:
            sections.append(
                "## Runbook and postmortem excerpts\n"
                "None retrieved. Do not infer a documented procedure that you were "
                "not shown."
            )

        # --- Recent changes -------------------------------------------
        if context.changes:
            sections.append(f"## Recent changes to this component ({len(context.changes)})")
            for change in context.changes:
                sections.append(
                    f"### {change.change_id}  (cite as source_id)\n"
                    f"when: {change.timestamp}  by: {change.author}\n"
                    f"{change.description}"
                )
        else:
            sections.append("## Recent changes\nNo change history was supplied.")

        sections.append(
            "## Your task\n"
            "Determine the root cause if the evidence supports one. If it does not, "
            "return INSUFFICIENT_EVIDENCE with specific open questions - that is a "
            "correct and useful answer. Cite only identifiers that appear above."
        )

        return "\n\n".join(sections)

    def _invoke(self, context: RCAContext) -> tuple[RootCauseAnalysis, TokenUsage]:
        """Call the model and map its response onto the domain model.

        Args:
            context: The assembled context.

        Returns:
            A ``(analysis, usage)`` tuple. Failures abstain rather than raise.
        """
        fingerprint = context.finding.fingerprint

        try:
            response, usage = self._llm.structured(
                model=self._settings.llm.rca_model,
                system=ROOT_CAUSE_SYSTEM,
                user_content=self._render(context),
                response_model=_RCAResponse,
                effort=self._settings.llm.rca_effort,
            )
        except LLMRefusalError as exc:
            logger.warning("RCA declined for %s: %s", fingerprint, exc)
            return (
                _abstain(
                    fingerprint,
                    f"Automated analysis was declined by safety classifiers "
                    f"(category: {exc.category}).",
                    ["Manual review is required for this finding."],
                ),
                TokenUsage(),
            )
        except LLMError as exc:
            logger.error("RCA failed for %s: %s", fingerprint, exc)
            return (
                _abstain(
                    fingerprint,
                    f"Automated analysis failed: {exc}",
                    ["Retry the analysis, or investigate manually."],
                ),
                TokenUsage(),
            )

        try:
            outcome = RCAOutcome(response.outcome)
        except ValueError:
            # An unrecognised outcome string is not something to guess at.
            logger.warning("Unrecognised RCA outcome %r; abstaining.", response.outcome)
            outcome = RCAOutcome.INSUFFICIENT_EVIDENCE

        evidence = [
            Evidence(
                source_type=item.source_type,
                source_id=item.source_id,
                quote=item.quote,
                relevance=item.relevance,
            )
            for item in response.evidence
        ]

        analysis = RootCauseAnalysis(
            fingerprint=fingerprint,
            outcome=outcome,
            hypothesis=response.hypothesis,
            evidence=evidence,
            recommendation=response.recommendation,
            open_questions=response.open_questions,
            confidence=max(0.0, min(1.0, response.confidence)),
            cited_incident_ids=[e.source_id for e in evidence if e.source_type == "incident"],
            cited_document_ids=[e.source_id for e in evidence if e.source_type == "document"],
        )
        return analysis, usage

    def _validate(
        self, analysis: RootCauseAnalysis, context: RCAContext
    ) -> tuple[RootCauseAnalysis, ValidationReport]:
        """Verify citations and apply the confidence floor.

        Args:
            analysis: The raw analysis.
            context: The context it was produced from, used to check that log
                citations refer to locations the agent was actually shown.

        Returns:
            A ``(validated_analysis, report)`` tuple.
        """
        knowledge_index = self._knowledge_index

        def document_exists(chunk_id: str) -> bool:
            """Check a document chunk id against the knowledge index."""
            if knowledge_index is None:
                # No index means no document citation can be verified, so
                # none can be trusted. Fail closed.
                return False
            return knowledge_index.exists(chunk_id)

        return validate_rca(
            analysis,
            min_confidence=self._settings.thresholds.rca_min_confidence,
            incident_exists=self._repository.exists,
            document_exists=document_exists,
            known_log_locations=context.log_locations,
        )
