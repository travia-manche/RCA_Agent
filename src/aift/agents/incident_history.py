"""Agent 2: Incident History.

Answers "have we seen this before?" for each finding.

Retrieval runs in code, cheapest path first:

1. **Fingerprint** - exact hash match. The most reliable signal: the error
   text is structurally identical once volatile tokens are stripped.
2. **Exact** - indexed equality on ``(error_code, component)``.
3. **Fuzzy** - same component, recent, for when an error code drifted between
   releases.
4. **Semantic** - vector similarity, for genuinely novel phrasings.

Tiers 1 and 2 resolve most real traffic for the cost of one indexed query.
The model is only consulted when tiers 3 and 4 produce candidates, and its
job is strictly *adjudication*: of these candidates, which are actually the
same issue?

The bar for endorsement is deliberately high. Two different bugs routinely
produce identical generic messages ("connection timeout", "null pointer").
A false match feeds a confident, wrong history into root-cause analysis and
misroutes the ticket; a missed match merely means the finding is treated as
new. The asymmetry is the whole reason a model adjudicates rather than a
similarity threshold.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from pydantic import BaseModel, Field

from aift.config import Settings, get_settings
from aift.guardrails.injection import sanitize_for_prompt
from aift.llm import LLMClient, LLMError, LLMRefusalError
from aift.llm.prompts import INCIDENT_HISTORY_SYSTEM
from aift.models import HistoryResult, IncidentMatch, IncidentRecord, LogFinding, TokenUsage
from aift.rag.indexes import IncidentIndex
from aift.storage.incident_repo import IncidentRepository
from aift.taxonomy import IncidentStatus, RecurrenceVerdict

logger = logging.getLogger(__name__)


class _Adjudication(BaseModel):
    """The model's verdict on one candidate incident."""

    incident_id: str = Field(description="Must be one of the supplied candidate ids.")
    same_issue: bool = Field(description="True only if this is genuinely the same root issue.")
    rationale: str = Field(description="One line explaining the decision, either way.")


class _HistoryResponse(BaseModel):
    """The model's full adjudication for one finding."""

    adjudications: list[_Adjudication] = Field(
        description="One entry per candidate, including rejections."
    )
    verdict: str = Field(
        description="NEW | RECURRING_OPEN | RECURRING_FIXED | REGRESSION"
    )
    rationale: str = Field(description="One line explaining the overall verdict.")


@dataclass(slots=True)
class _Candidate:
    """A retrieved incident awaiting adjudication.

    Attributes:
        record: The incident.
        match_type: Which retrieval tier found it.
        similarity: Confidence from that tier.
    """

    record: IncidentRecord
    match_type: str
    similarity: float


def _derive_verdict(endorsed: list[IncidentMatch]) -> tuple[RecurrenceVerdict, str]:
    """Derive the recurrence verdict from endorsed matches.

    Computed in code rather than taken from the model. The model decides the
    hard part - *is this the same issue?* - while the mapping from "same
    issue, previously fixed" to REGRESSION is a mechanical rule that should
    behave identically every time. It also drives a graph branch, so it must
    not vary with phrasing.

    Args:
        endorsed: Matches the model confirmed, strongest first.

    Returns:
        A ``(verdict, rationale)`` tuple.
    """
    if not endorsed:
        return RecurrenceVerdict.NEW, "No historical incident matches this failure."

    # An open incident takes precedence over a closed one: if something is
    # already being worked on, linking to it beats opening a duplicate, even
    # if a closed incident matched more strongly.
    for match in endorsed:
        if match.incident.status in (IncidentStatus.ONGOING, IncidentStatus.MONITORING):
            return (
                RecurrenceVerdict.RECURRING_OPEN,
                f"Matches open incident {match.incident.incident_id} "
                f"(status {match.incident.status.value}).",
            )

    best = endorsed[0]
    if best.incident.status == IncidentStatus.FIXED:
        # A failure that was fixed and has returned is a regression: something
        # shipped that undid a known fix. That is more urgent than a new bug,
        # and the routing table bumps its priority accordingly.
        return (
            RecurrenceVerdict.REGRESSION,
            f"Incident {best.incident.incident_id} was marked FIXED and this "
            f"failure has recurred.",
        )

    return (
        RecurrenceVerdict.RECURRING_FIXED,
        f"Matches closed incident {best.incident.incident_id} "
        f"(status {best.incident.status.value}).",
    )


def _render_candidate(candidate: _Candidate, index: int) -> str:
    """Render one candidate incident as a prompt block.

    Args:
        candidate: The candidate to render.
        index: 1-based position.

    Returns:
        A formatted block. Incident text is wrapped as untrusted content -
        descriptions are free text that may have been pasted from a log, and
        therefore may carry an injection attempt.
    """
    record = candidate.record
    description, _ = sanitize_for_prompt(
        record.error_description, tag="incident_text", max_chars=1500
    )

    lines = [
        f"### Candidate {index}",
        f"incident_id: {record.incident_id}",
        f"status: {record.status.value}",
        f"component: {record.component.value}",
        f"error_code: {record.error_code}",
        f"matched_by: {candidate.match_type} (similarity {candidate.similarity:.2f})",
    ]
    if record.last_seen:
        lines.append(f"last_seen: {record.last_seen.isoformat()}")
    lines.append(description)

    if record.root_cause:
        cause, _ = sanitize_for_prompt(record.root_cause, tag="incident_text", max_chars=800)
        lines.append(f"recorded root cause:\n{cause}")
    if record.resolution_notes:
        resolution, _ = sanitize_for_prompt(
            record.resolution_notes, tag="incident_text", max_chars=800
        )
        lines.append(f"recorded resolution:\n{resolution}")

    return "\n".join(lines)


class IncidentHistoryAgent:
    """Correlates findings against historical incidents.

    Args:
        repository: Incident store.
        index: Semantic index over incidents. Omit to disable tier 4.
        llm: Model adapter.
        settings: Application settings.
    """

    def __init__(
        self,
        repository: IncidentRepository,
        llm: LLMClient,
        index: IncidentIndex | None = None,
        settings: Settings | None = None,
    ) -> None:
        """Store collaborators."""
        self._repository = repository
        self._index = index
        self._llm = llm
        self._settings = settings or get_settings()

    def correlate(self, finding: LogFinding) -> tuple[HistoryResult, TokenUsage]:
        """Find and adjudicate historical matches for one finding.

        Args:
            finding: The finding to correlate.

        Returns:
            A ``(history_result, usage)`` tuple. When no candidates are
            retrieved the model is never called and usage is zero.
        """
        candidates = self._retrieve(finding)

        if not candidates:
            return (
                HistoryResult(
                    fingerprint=finding.fingerprint,
                    matches=[],
                    verdict=RecurrenceVerdict.NEW,
                    rationale="No candidate incidents were retrieved.",
                ),
                TokenUsage(),
            )

        # A fingerprint match is an exact structural match on the error text.
        # Asking a model to second-guess that would add cost and latency to
        # reach the same answer, so it is auto-endorsed.
        exact_hits = [c for c in candidates if c.match_type == "fingerprint"]
        if exact_hits:
            matches = [
                IncidentMatch(
                    incident=c.record,
                    match_type=c.match_type,
                    similarity=c.similarity,
                    endorsed=True,
                    rationale="Exact fingerprint match; auto-endorsed.",
                )
                for c in exact_hits
            ]
            verdict, rationale = _derive_verdict(matches)
            return (
                HistoryResult(
                    fingerprint=finding.fingerprint,
                    matches=matches,
                    verdict=verdict,
                    rationale=rationale,
                ),
                TokenUsage(),
            )

        return self._adjudicate(finding, candidates)

    def _retrieve(self, finding: LogFinding) -> list[_Candidate]:
        """Run the retrieval tiers and collect deduplicated candidates.

        Args:
            finding: The finding to search for.

        Returns:
            Candidates, strongest tier first, with duplicates removed.
        """
        seen: set[str] = set()
        candidates: list[_Candidate] = []

        def collect(records: list[IncidentRecord], match_type: str, similarity: float) -> None:
            """Add records not already collected by a stronger tier."""
            for record in records:
                if record.incident_id in seen:
                    continue
                seen.add(record.incident_id)
                candidates.append(_Candidate(record, match_type, similarity))

        # Tier 1: fingerprint.
        collect(self._repository.find_by_fingerprint(finding.fingerprint), "fingerprint", 1.0)
        if candidates:
            # A structural match is definitive; no need to pay for the rest.
            return candidates

        # Tier 2: exact code + component.
        collect(
            self._repository.find_exact(finding.error_code, finding.component),
            "exact",
            0.9,
        )

        # Tier 3: same component, recent.
        collect(self._repository.find_fuzzy(finding.component), "fuzzy", 0.5)

        # Tier 4: semantic similarity.
        if self._index is not None and len(self._index) > 0:
            query = f"{finding.error_code} {finding.summary}".strip()
            floor = self._settings.thresholds.incident_match_similarity_floor
            for chunk in self._index.search(
                query,
                top_k=self._settings.rag.top_k_incidents,
                component=finding.component.value,
                min_score=floor,
            ):
                if chunk.chunk_id in seen:
                    continue
                record = self._repository.get(chunk.chunk_id)
                if record is None:
                    # Index is ahead of the database - the incident was
                    # deleted since indexing. Skip rather than fabricate.
                    logger.debug("Indexed incident %s is not in the store.", chunk.chunk_id)
                    continue
                seen.add(chunk.chunk_id)
                candidates.append(_Candidate(record, "semantic", chunk.score))

        return candidates

    def _adjudicate(
        self, finding: LogFinding, candidates: list[_Candidate]
    ) -> tuple[HistoryResult, TokenUsage]:
        """Ask the model which candidates are genuinely the same issue.

        Args:
            finding: The new finding.
            candidates: Retrieved candidates.

        Returns:
            A ``(history_result, usage)`` tuple.
        """
        excerpt, _ = sanitize_for_prompt(finding.raw_excerpt, tag="log_excerpt", max_chars=2000)

        user_content = "\n\n".join(
            [
                "## New finding",
                f"error_code: {finding.error_code}",
                f"component: {finding.component.value}",
                f"error_type: {finding.error_type.value}",
                f"severity: {finding.severity.value}",
                f"summary: {finding.summary}",
                f"occurrences: {finding.occurrence_count}",
                excerpt,
                f"## Candidate historical incidents ({len(candidates)})",
                "\n\n".join(
                    _render_candidate(candidate, index)
                    for index, candidate in enumerate(candidates, start=1)
                ),
            ]
        )

        try:
            response, usage = self._llm.structured(
                model=self._settings.llm.history_model,
                system=INCIDENT_HISTORY_SYSTEM,
                user_content=user_content,
                response_model=_HistoryResponse,
                effort=self._settings.llm.history_effort,
            )
        except (LLMError, LLMRefusalError) as exc:
            # Degrade to "no known history" rather than failing the run.
            # Treating an unknown history as NEW is the conservative choice:
            # it produces a ticket rather than silently linking to something
            # that may not apply.
            logger.error("History adjudication failed for %s: %s", finding.fingerprint, exc)
            return (
                HistoryResult(
                    fingerprint=finding.fingerprint,
                    matches=[
                        IncidentMatch(
                            incident=c.record,
                            match_type=c.match_type,
                            similarity=c.similarity,
                            endorsed=False,
                            rationale="Adjudication unavailable.",
                        )
                        for c in candidates
                    ],
                    verdict=RecurrenceVerdict.NEW,
                    rationale=f"Could not adjudicate candidates ({exc}); treating as new.",
                ),
                TokenUsage(),
            )

        # Only accept adjudications referring to candidates we actually
        # supplied. An invented incident id must never reach the RCA agent.
        by_id = {c.record.incident_id: c for c in candidates}
        matches: list[IncidentMatch] = []
        adjudicated: set[str] = set()

        for adjudication in response.adjudications:
            candidate = by_id.get(adjudication.incident_id)
            if candidate is None:
                logger.warning(
                    "Model adjudicated unknown incident id %r; ignoring.",
                    adjudication.incident_id,
                )
                continue
            adjudicated.add(adjudication.incident_id)
            matches.append(
                IncidentMatch(
                    incident=candidate.record,
                    match_type=candidate.match_type,
                    similarity=candidate.similarity,
                    endorsed=adjudication.same_issue,
                    rationale=adjudication.rationale,
                )
            )

        # Candidates the model ignored are treated as rejected - the default
        # is reject, so silence is not endorsement.
        for incident_id, candidate in by_id.items():
            if incident_id not in adjudicated:
                matches.append(
                    IncidentMatch(
                        incident=candidate.record,
                        match_type=candidate.match_type,
                        similarity=candidate.similarity,
                        endorsed=False,
                        rationale="Not adjudicated; treated as not matching.",
                    )
                )

        endorsed = sorted(
            (m for m in matches if m.endorsed), key=lambda m: m.similarity, reverse=True
        )
        verdict, derived_rationale = _derive_verdict(endorsed)

        # Prefer the model's rationale when it agrees with the derived
        # verdict; otherwise report the derived one, which is authoritative.
        rationale = (
            response.rationale
            if response.verdict == verdict.value and response.rationale
            else derived_rationale
        )

        return (
            HistoryResult(
                fingerprint=finding.fingerprint,
                matches=matches,
                verdict=verdict,
                rationale=rationale,
            ),
            usage,
        )
