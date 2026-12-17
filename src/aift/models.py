"""Domain models: the typed contracts passed between agents.

Every object that crosses an agent boundary is defined here. Two conventions
hold throughout:

* **Single writer per field.** Agent 2 never mutates Agent 1's findings. This
  makes the graph's data flow trivially auditable and keeps LangGraph's state
  merging unambiguous.
* **Provenance is mandatory.** Every claim carries a pointer back to the log
  line, incident row or document chunk it came from. Agent 3 cannot report a
  root cause without citations, and ``guardrails.validation`` verifies those
  citations resolve to real records before they reach the ticket.
"""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from aift.taxonomy import (
    Component,
    ErrorType,
    ExtractionStatus,
    IncidentStatus,
    RCAOutcome,
    RecurrenceVerdict,
    Severity,
    TicketAction,
)


def _utc_now() -> datetime:
    """Return the current time as a timezone-aware UTC datetime.

    Naive datetimes are a persistent source of off-by-hours bugs once records
    cross a timezone boundary, so every timestamp in this system is explicit.

    Returns:
        The current UTC time.
    """
    return datetime.now(UTC)


class AIFTModel(BaseModel):
    """Base model with the project's shared Pydantic configuration."""

    model_config = ConfigDict(
        extra="ignore",        # tolerate unexpected keys from model output
        validate_assignment=True,
        use_enum_values=False,
        str_strip_whitespace=True,
    )


# ---------------------------------------------------------------------------
# Ingestion
# ---------------------------------------------------------------------------


class LogExcerpt(AIFTModel):
    """A contiguous window of log lines around a detected error.

    Produced by the deterministic pre-filter in ``ingestion.prefilter``, before
    any model is involved. The excerpt - not the whole file - is what the LLM
    eventually sees.
    """

    source_file: str = Field(description="S3 key or local path the lines came from.")
    start_line: int = Field(description="1-based line number of the first line.")
    end_line: int = Field(description="1-based line number of the last line.")
    text: str = Field(description="The excerpt, already redacted.")
    matched_pattern: str = Field(description="Which detector matched, for debugging.")
    timestamp: datetime | None = Field(
        default=None, description="Parsed from the log line when a known format was recognised."
    )

    def location(self) -> str:
        """Human-readable source location.

        Returns:
            A ``file:start-end`` string suitable for a ticket body.
        """
        return f"{self.source_file}:{self.start_line}-{self.end_line}"


class ErrorCluster(AIFTModel):
    """A group of excerpts that are the *same* error repeated.

    A failing retry loop can emit an identical stack trace thousands of times.
    Sending each occurrence to the model would be slow, expensive, and no more
    informative than sending one. The pre-filter normalises each excerpt
    (stripping timestamps, UUIDs, hex addresses and line numbers), hashes the
    result, and groups by that hash.

    ``occurrence_count`` is preserved because volume is genuinely signal: the
    same error firing 5,000 times is more urgent than firing once.
    """

    fingerprint: str = Field(description="Stable hash of the normalised error text.")
    representative: LogExcerpt = Field(description="One excerpt that stands for the group.")
    occurrence_count: int = Field(default=1, ge=1)
    source_files: list[str] = Field(default_factory=list)
    first_seen: datetime | None = None
    last_seen: datetime | None = None

    @classmethod
    def fingerprint_text(cls, normalized_text: str) -> str:
        """Hash normalised error text into a stable fingerprint.

        Used both here and by the incident store, so that an error seen today
        hashes identically to the same error recorded six months ago.

        Args:
            normalized_text: Error text with volatile tokens already stripped.

        Returns:
            A 16-character hex digest - short enough to eyeball in a log line,
            long enough that collisions are not a practical concern at the
            scale of one organisation's incident history.
        """
        return hashlib.sha256(normalized_text.encode("utf-8")).hexdigest()[:16]


# ---------------------------------------------------------------------------
# Agent 1 - Log Analysis
# ---------------------------------------------------------------------------


class LogFinding(AIFTModel):
    """One classified failure extracted from the logs.

    This is Agent 1's unit of output and the input to everything downstream.
    ``component`` and ``error_type`` are enums rather than free text precisely
    so that Agent 2's SQL filters and Agent 4's routing table can rely on them.
    """

    fingerprint: str = Field(description="Links back to the originating ErrorCluster.")
    error_code: str = Field(
        default="UNKNOWN",
        description="Machine-readable code, e.g. 'ORA-01555'. 'UNKNOWN' when none is present.",
    )
    error_type: ErrorType = ErrorType.UNKNOWN
    component: Component = Component.UNKNOWN
    severity: Severity = Severity.MEDIUM
    summary: str = Field(default="", description="One-line human-readable description.")
    raw_excerpt: str = Field(default="", description="Redacted evidence from the log.")
    source_file: str = ""
    line_number: int | None = None
    occurrence_count: int = Field(default=1, ge=1)
    timestamp: datetime | None = None
    confidence: float = Field(
        default=0.0, ge=0.0, le=1.0, description="Model's confidence in this classification."
    )

    @field_validator("error_code")
    @classmethod
    def _uppercase_code(cls, value: str) -> str:
        """Normalise error codes to uppercase.

        Error codes are case-insensitive identifiers in practice, and equality
        matching in Agent 2 depends on them being consistent.

        Args:
            value: The raw error code.

        Returns:
            The uppercased code, or ``"UNKNOWN"`` if empty.
        """
        return value.strip().upper() or "UNKNOWN"

    def match_key(self) -> tuple[str, str]:
        """The key used for exact historical matching and ticket idempotency.

        Returns:
            A ``(error_code, component)`` tuple.
        """
        return (self.error_code, self.component.value)


# ---------------------------------------------------------------------------
# Agent 2 - Incident History
# ---------------------------------------------------------------------------


class IncidentRecord(AIFTModel):
    """A row from the historical incident store."""

    incident_id: str
    run_id: str | None = None
    component: Component = Component.UNKNOWN
    error_code: str = "UNKNOWN"
    error_description: str = ""
    root_cause: str | None = None
    resolution_notes: str | None = None
    status: IncidentStatus = IncidentStatus.ONGOING
    last_seen: datetime | None = None
    created_at: datetime | None = None
    fingerprint: str | None = None
    assignee: str | None = None
    ticket_ref: str | None = None

    def is_resolved(self) -> bool:
        """Whether this incident was considered closed.

        Returns:
            True for FIXED and WONT_FIX. A re-occurrence of a FIXED incident is
            what Agent 2 escalates to :attr:`RecurrenceVerdict.REGRESSION`.
        """
        return self.status in (IncidentStatus.FIXED, IncidentStatus.WONT_FIX)


class IncidentMatch(AIFTModel):
    """A candidate historical incident, with how and how well it matched.

    ``match_type`` records the retrieval path, cheapest first:

    - ``exact``    - indexed SQL equality on ``(error_code, component)``.
    - ``fuzzy``    - same component and severity class within a time window.
    - ``semantic`` - vector similarity over the incident description.

    ``endorsed`` is set by the model: of the candidates retrieved, which are
    *actually* the same issue. Retrieval proposes; the model disposes.
    """

    incident: IncidentRecord
    match_type: str = Field(description="exact | fuzzy | semantic")
    similarity: float = Field(default=0.0, ge=0.0, le=1.0)
    endorsed: bool = Field(
        default=False, description="Model confirmed this is genuinely the same issue."
    )
    rationale: str = Field(default="", description="Why the model endorsed or rejected it.")


class HistoryResult(AIFTModel):
    """Agent 2's output for a single finding."""

    fingerprint: str
    matches: list[IncidentMatch] = Field(default_factory=list)
    verdict: RecurrenceVerdict = RecurrenceVerdict.NEW
    rationale: str = ""

    def endorsed_matches(self) -> list[IncidentMatch]:
        """Matches the model actively confirmed.

        Returns:
            Endorsed matches sorted by similarity, strongest first.
        """
        return sorted(
            (m for m in self.matches if m.endorsed),
            key=lambda m: m.similarity,
            reverse=True,
        )

    def best_match(self) -> IncidentMatch | None:
        """The single strongest endorsed match, if any.

        Returns:
            The best endorsed :class:`IncidentMatch`, or ``None`` when the
            model rejected every candidate.
        """
        endorsed = self.endorsed_matches()
        return endorsed[0] if endorsed else None


# ---------------------------------------------------------------------------
# Agent 3 - Root Cause Analysis
# ---------------------------------------------------------------------------


class Evidence(AIFTModel):
    """A single grounded citation supporting an RCA claim.

    Agent 3 may not assert a root cause without at least one of these. The
    ``source_id`` is verified against the real incident table or document index
    before the RCA is allowed downstream - see
    ``guardrails.validation.verify_citations``. A hallucinated incident ID that
    reaches the ticket produces a confident, well-written, entirely fictional
    root cause, which is the worst failure mode this system has.
    """

    source_type: str = Field(description="log | incident | document | change")
    source_id: str = Field(description="Log location, incident_id, doc chunk id, or change id.")
    quote: str = Field(default="", description="The specific text being relied upon.")
    relevance: str = Field(default="", description="Why this supports the hypothesis.")


class RootCauseAnalysis(AIFTModel):
    """Agent 3's reasoning output for one finding.

    Abstention is a first-class outcome. ``INSUFFICIENT_EVIDENCE`` with a clear
    ``open_questions`` list is a correct answer, and the eval harness scores it
    as a pass. Allowing cheap, honest abstention is what stops prompt iteration
    from quietly pushing the system toward confident guessing.
    """

    fingerprint: str
    outcome: RCAOutcome = RCAOutcome.INSUFFICIENT_EVIDENCE
    hypothesis: str = Field(default="", description="The proposed root cause.")
    evidence: list[Evidence] = Field(default_factory=list)
    recommendation: str = Field(default="", description="Concrete suggested next action.")
    open_questions: list[str] = Field(
        default_factory=list,
        description="What additional information would resolve the question. "
        "Required when the outcome is INSUFFICIENT_EVIDENCE.",
    )
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    cited_incident_ids: list[str] = Field(default_factory=list)
    cited_document_ids: list[str] = Field(default_factory=list)

    def is_actionable(self, min_confidence: float) -> bool:
        """Whether this RCA is solid enough to drive an automated ticket.

        Args:
            min_confidence: Floor from ``settings.thresholds.rca_min_confidence``.

        Returns:
            True only when the outcome is RESOLVED, confidence clears the
            floor, and at least one piece of evidence is attached. All three
            conditions are required - a confident claim with no citations is
            exactly the pattern this system refuses to act on.
        """
        return (
            self.outcome == RCAOutcome.RESOLVED
            and self.confidence >= min_confidence
            and len(self.evidence) > 0
        )


# ---------------------------------------------------------------------------
# Agent 4 - Ticketing
# ---------------------------------------------------------------------------


class TicketDraft(AIFTModel):
    """A ticket, assembled but not yet submitted.

    The split matters: ``title``/``description`` are LLM-authored prose, while
    ``assigned_team``/``priority`` come from the deterministic routing table.
    An injected instruction hidden in a log file can influence the former; it
    has no lever on the latter.
    """

    fingerprint: str
    idempotency_key: str = Field(description="Hash of (run_id, error_code, component).")
    title: str
    description: str
    assigned_team: str
    queue: str
    priority: str
    labels: list[str] = Field(default_factory=list)
    linked_incident_ids: list[str] = Field(default_factory=list)
    assignee: str | None = None


class TicketResult(AIFTModel):
    """The outcome of attempting to create or link a ticket."""

    fingerprint: str
    action: TicketAction
    external_id: str | None = None
    url: str | None = None
    assigned_team: str | None = None
    priority: str | None = None
    reason: str = Field(default="", description="Why this action was taken.")


# ---------------------------------------------------------------------------
# Cross-cutting
# ---------------------------------------------------------------------------


class AuditEntry(AIFTModel):
    """One recorded step in a run.

    Written by every node for every meaningful decision and tool call. Together
    with the LangGraph checkpointer this gives a fully replayable trace, which
    doubles as the eval dataset and the debugging surface.
    """

    timestamp: datetime = Field(default_factory=_utc_now)
    node: str
    event: str
    detail: dict[str, Any] = Field(default_factory=dict)


class TokenUsage(AIFTModel):
    """Token accounting for one model call or one whole run."""

    input_tokens: int = 0
    output_tokens: int = 0
    cache_creation_tokens: int = 0
    cache_read_tokens: int = 0
    calls: int = 0

    def add(self, other: TokenUsage) -> TokenUsage:
        """Sum two usage records.

        Args:
            other: Usage to add to this one.

        Returns:
            A new :class:`TokenUsage` - neither input is mutated, so this is
            safe to use as a reducer in concurrent graph branches.
        """
        return TokenUsage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            cache_creation_tokens=self.cache_creation_tokens + other.cache_creation_tokens,
            cache_read_tokens=self.cache_read_tokens + other.cache_read_tokens,
            calls=self.calls + other.calls,
        )


class FindingBundle(AIFTModel):
    """Everything the pipeline knows about one finding, collected together.

    Agents write to their own slot and read from the others'. Bundling the
    per-finding results keeps the graph state flat while still letting Agent 4
    see the complete picture for the ticket it is about to write.
    """

    finding: LogFinding
    history: HistoryResult | None = None
    rca: RootCauseAnalysis | None = None
    ticket: TicketResult | None = None
