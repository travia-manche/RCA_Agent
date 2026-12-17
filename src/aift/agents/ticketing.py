"""Agent 4: Ticketing.

The split in this module is the point of it:

* **Code decides** the team, the priority, whether to create a ticket at all,
  and whether one already exists. All computed from validated enum fields and
  a YAML rule table.
* **The model writes** the title and description - prose an engineer reads at
  3am.

That division is what makes prompt injection a non-event here. Text injected
into a log file can influence the wording of a ticket; it cannot change where
the ticket goes, how urgent it is, or whether it is filed.

Three protections wrap the only irreversible operation in the system:

1. **Idempotency** - a unique key on ``(run_id, error_code, component)``, so a
   re-run cannot file a duplicate.
2. **Dedupe against open incidents** - when Agent 2 found an open match, the
   agent comments on the existing ticket instead of opening a new one.
3. **Rate limits** - per-run and per-hour caps with a circuit breaker.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from pydantic import BaseModel, Field

from aift.config import Settings, get_settings
from aift.guardrails.limits import RateLimitExceeded, TicketRateLimiter
from aift.llm import LLMClient, LLMError, LLMRefusalError
from aift.llm.prompts import TICKETING_SYSTEM
from aift.models import (
    FindingBundle,
    RootCauseAnalysis,
    TicketDraft,
    TicketResult,
    TokenUsage,
)
from aift.storage.audit_repo import TicketLink, TicketLinkStore, build_idempotency_key
from aift.taxonomy import RCAOutcome, RecurrenceVerdict, TicketAction
from aift.ticketing.providers import TicketProvider, TicketProviderError
from aift.ticketing.routing import RoutingDecision, route, should_suppress

logger = logging.getLogger(__name__)


class _TicketProse(BaseModel):
    """The LLM-authored portion of a ticket.

    Note the absence of team, priority and severity. Those are set from the
    routing decision; asking the model for them would create a second source
    of truth that can disagree with the first.
    """

    title: str = Field(
        description="One line under 120 characters. Lead with the component and "
        "the concrete failure."
    )
    description: str = Field(
        description="Markdown with sections: What happened, Evidence, History, "
        "Root cause, Recommended action. Omit sections you have no information for."
    )


@dataclass(slots=True)
class TicketingOutcome:
    """Result of processing one finding.

    Attributes:
        result: What happened to the ticket.
        usage: Token spend.
        notes: Observations for the audit trail.
    """

    result: TicketResult
    usage: TokenUsage
    notes: list[str]


def _fallback_prose(bundle: FindingBundle, decision: RoutingDecision) -> _TicketProse:
    """Compose a ticket without the model.

    Used when the model call fails. A plainly-formatted ticket containing the
    real evidence is far better than no ticket: the engineer still gets the
    error, the location, the history and the recommendation.

    Args:
        bundle: The finding and its downstream results.
        decision: The routing decision.

    Returns:
        Mechanically-assembled prose.
    """
    finding = bundle.finding
    title = (
        f"{finding.component.value}: {finding.summary or finding.error_code}"
    )[:120]

    parts = [
        "## What happened",
        finding.summary or f"{finding.error_code} in {finding.component.value}.",
        f"\nOccurrences: {finding.occurrence_count}",
        "\n## Evidence",
        f"Location: `{finding.source_file}:{finding.line_number}`",
        f"```\n{finding.raw_excerpt[:1500]}\n```",
    ]

    if bundle.history and bundle.history.endorsed_matches():
        parts.append("\n## History")
        for match in bundle.history.endorsed_matches():
            record = match.incident
            line = f"- {record.incident_id} ({record.status.value})"
            if record.resolution_notes:
                line += f": {record.resolution_notes[:200]}"
            parts.append(line)

    if bundle.rca:
        parts.append("\n## Root cause")
        if bundle.rca.outcome == RCAOutcome.RESOLVED:
            parts.append(bundle.rca.hypothesis)
            if bundle.rca.recommendation:
                parts.append(f"\n## Recommended action\n{bundle.rca.recommendation}")
        else:
            parts.append(
                f"Automated analysis was inconclusive ({bundle.rca.outcome.value}). "
                "Open questions:"
            )
            parts.extend(f"- {question}" for question in bundle.rca.open_questions)

    parts.append(f"\n---\n_Routing: {decision.explain()}_")
    parts.append("_This ticket body was generated without the language model._")

    return _TicketProse(title=title, description="\n".join(parts))


class TicketingAgent:
    """Routes findings and files tickets.

    Args:
        provider: Ticketing backend.
        link_store: Idempotency store.
        llm: Model adapter.
        rate_limiter: Shared limiter. One is created from settings if omitted,
            but callers running several graphs in one process should pass a
            shared instance so the hourly cap is genuinely global.
        settings: Application settings.
    """

    def __init__(
        self,
        provider: TicketProvider,
        link_store: TicketLinkStore,
        llm: LLMClient,
        rate_limiter: TicketRateLimiter | None = None,
        settings: Settings | None = None,
    ) -> None:
        """Store collaborators and build a limiter if none was supplied."""
        self._provider = provider
        self._link_store = link_store
        self._llm = llm
        self._settings = settings or get_settings()
        self._rate_limiter = rate_limiter or TicketRateLimiter(
            max_per_run=self._settings.safety.max_tickets_per_run,
            max_per_hour=self._settings.safety.max_tickets_per_hour,
        )

    def process(
        self,
        run_id: str,
        bundle: FindingBundle,
        *,
        distinct_components_in_run: int = 1,
    ) -> TicketingOutcome:
        """Route one finding and file, link, or suppress a ticket.

        Args:
            run_id: Owning run.
            bundle: The finding with its history and analysis.
            distinct_components_in_run: How many components failed in this
                run, used by the widespread-failure priority rule.

        Returns:
            A :class:`TicketingOutcome`.
        """
        finding = bundle.finding
        notes: list[str] = []

        # --- Routing (deterministic) ----------------------------------
        history = bundle.history
        is_regression = history is not None and history.verdict == RecurrenceVerdict.REGRESSION
        best_match = history.best_match() if history else None
        original_assignee = best_match.incident.assignee if best_match else None

        decision = route(
            error_type=finding.error_type.value,
            component=finding.component.value,
            severity=finding.severity.value,
            is_regression=is_regression,
            distinct_components_in_run=distinct_components_in_run,
            occurrence_count=finding.occurrence_count,
            original_assignee=original_assignee,
        )
        notes.append(f"Routing: {decision.explain()}")

        # --- Suppression ----------------------------------------------
        has_history = bool(history and history.endorsed_matches())
        suppress, suppress_reason = should_suppress(
            severity=finding.severity.value,
            confidence=finding.confidence,
            has_history=has_history,
        )
        if suppress:
            return TicketingOutcome(
                result=TicketResult(
                    fingerprint=finding.fingerprint,
                    action=TicketAction.SUPPRESSED,
                    assigned_team=decision.team,
                    priority=decision.priority,
                    reason=suppress_reason,
                ),
                usage=TokenUsage(),
                notes=notes + [suppress_reason],
            )

        # --- Idempotency ----------------------------------------------
        idempotency_key = build_idempotency_key(
            run_id, finding.error_code, finding.component
        )
        existing = self._link_store.get(idempotency_key)
        if existing is not None:
            reason = (
                f"A ticket already exists for this error in this run "
                f"({existing.external_id})."
            )
            return TicketingOutcome(
                result=TicketResult(
                    fingerprint=finding.fingerprint,
                    action=TicketAction.LINKED_EXISTING,
                    external_id=existing.external_id,
                    url=existing.external_url,
                    assigned_team=decision.team,
                    priority=decision.priority,
                    reason=reason,
                ),
                usage=TokenUsage(),
                notes=notes + [reason],
            )

        # --- Dedupe against an open incident --------------------------
        # Nothing destroys trust in automated triage faster than forty
        # duplicate tickets for one ongoing problem.
        if history and history.verdict == RecurrenceVerdict.RECURRING_OPEN and best_match:
            return self._link_to_open_incident(
                run_id, bundle, decision, best_match, idempotency_key, notes
            )

        # --- Compose and file -----------------------------------------
        return self._create_ticket(run_id, bundle, decision, idempotency_key, notes)

    def _link_to_open_incident(
        self,
        run_id: str,
        bundle: FindingBundle,
        decision: RoutingDecision,
        best_match,
        idempotency_key: str,
        notes: list[str],
    ) -> TicketingOutcome:
        """Comment on the existing ticket rather than opening a new one.

        Args:
            run_id: Owning run.
            bundle: The finding.
            decision: Routing decision, recorded for the audit trail.
            best_match: The endorsed open incident.
            idempotency_key: Key for this finding.
            notes: Audit notes to extend.

        Returns:
            A :class:`TicketingOutcome` describing the link.
        """
        finding = bundle.finding
        incident = best_match.incident
        ticket_ref = incident.ticket_ref

        reason = (
            f"Recurrence of open incident {incident.incident_id}; "
            f"linked rather than creating a duplicate."
        )
        notes.append(reason)

        if ticket_ref and not self._settings.safety.dry_run:
            comment = (
                f"Recurred in run `{run_id}`.\n\n"
                f"- Occurrences this run: {finding.occurrence_count}\n"
                f"- Location: `{finding.source_file}:{finding.line_number}`\n"
                f"- Severity: {finding.severity.value}\n"
            )
            try:
                self._provider.comment(ticket_ref, comment)
            except TicketProviderError as exc:
                # Failing to comment is not worth failing the run over; the
                # link itself is still recorded.
                logger.warning("Could not comment on %s: %s", ticket_ref, exc)
                notes.append(f"Could not comment on {ticket_ref}: {exc}")

        self._link_store.put(
            TicketLink(
                idempotency_key=idempotency_key,
                run_id=run_id,
                fingerprint=finding.fingerprint,
                error_code=finding.error_code,
                component=finding.component.value,
                external_id=ticket_ref,
                provider=self._provider.name,
                action=TicketAction.LINKED_EXISTING.value,
            )
        )

        return TicketingOutcome(
            result=TicketResult(
                fingerprint=finding.fingerprint,
                action=TicketAction.LINKED_EXISTING,
                external_id=ticket_ref,
                assigned_team=decision.team,
                priority=decision.priority,
                reason=reason,
            ),
            usage=TokenUsage(),
            notes=notes,
        )

    def _create_ticket(
        self,
        run_id: str,
        bundle: FindingBundle,
        decision: RoutingDecision,
        idempotency_key: str,
        notes: list[str],
    ) -> TicketingOutcome:
        """Write the prose and file a new ticket.

        Args:
            run_id: Owning run.
            bundle: The finding.
            decision: Routing decision.
            idempotency_key: Key for this finding.
            notes: Audit notes to extend.

        Returns:
            A :class:`TicketingOutcome`.
        """
        finding = bundle.finding

        prose, usage, prose_notes = self._compose(bundle, decision)
        notes.extend(prose_notes)

        draft = TicketDraft(
            fingerprint=finding.fingerprint,
            idempotency_key=idempotency_key,
            title=prose.title,
            description=prose.description,
            assigned_team=decision.team,
            queue=decision.queue,
            priority=decision.priority,
            labels=[
                "aift",
                f"component:{finding.component.value.lower()}",
                f"type:{finding.error_type.value.lower()}",
                f"run:{run_id}",
            ],
            linked_incident_ids=[
                match.incident.incident_id
                for match in (bundle.history.endorsed_matches() if bundle.history else [])
            ],
        )

        # --- Dry run ---------------------------------------------------
        if self._settings.safety.dry_run:
            notes.append("Dry run: no ticket was filed.")
            return TicketingOutcome(
                result=TicketResult(
                    fingerprint=finding.fingerprint,
                    action=TicketAction.SKIPPED_DRY_RUN,
                    assigned_team=decision.team,
                    priority=decision.priority,
                    reason="Dry run mode is enabled.",
                ),
                usage=usage,
                notes=notes,
            )

        # --- Rate limiting --------------------------------------------
        try:
            self._rate_limiter.check()
        except RateLimitExceeded as exc:
            logger.warning("Ticket creation blocked: %s", exc)
            return TicketingOutcome(
                result=TicketResult(
                    fingerprint=finding.fingerprint,
                    action=TicketAction.FAILED,
                    assigned_team=decision.team,
                    priority=decision.priority,
                    reason=str(exc),
                ),
                usage=usage,
                notes=notes + [str(exc)],
            )

        # --- Reserve the key before calling the external system -------
        # Claiming the key first means a crash between the provider call and
        # the bookkeeping cannot produce a duplicate on retry. The trade is a
        # possible orphaned key if creation then fails, which is harmless -
        # it is cleaned up by re-running with a new run_id.
        reserved = self._link_store.put(
            TicketLink(
                idempotency_key=idempotency_key,
                run_id=run_id,
                fingerprint=finding.fingerprint,
                error_code=finding.error_code,
                component=finding.component.value,
                provider=self._provider.name,
                action=TicketAction.CREATED.value,
            )
        )
        if not reserved:
            # Another branch won the race between our earlier check and now.
            existing = self._link_store.get(idempotency_key)
            reason = "A concurrent branch already filed this ticket."
            return TicketingOutcome(
                result=TicketResult(
                    fingerprint=finding.fingerprint,
                    action=TicketAction.LINKED_EXISTING,
                    external_id=existing.external_id if existing else None,
                    assigned_team=decision.team,
                    priority=decision.priority,
                    reason=reason,
                ),
                usage=usage,
                notes=notes + [reason],
            )

        try:
            created = self._provider.create(draft)
        except TicketProviderError as exc:
            logger.error("Ticket creation failed for %s: %s", finding.fingerprint, exc)
            return TicketingOutcome(
                result=TicketResult(
                    fingerprint=finding.fingerprint,
                    action=TicketAction.FAILED,
                    assigned_team=decision.team,
                    priority=decision.priority,
                    reason=str(exc),
                ),
                usage=usage,
                notes=notes + [f"Ticket creation failed: {exc}"],
            )

        self._rate_limiter.record()
        notes.append(f"Created {created.external_id} in {decision.queue}.")

        return TicketingOutcome(
            result=TicketResult(
                fingerprint=finding.fingerprint,
                action=TicketAction.CREATED,
                external_id=created.external_id,
                url=created.url,
                assigned_team=decision.team,
                priority=decision.priority,
                reason=decision.explain(),
            ),
            usage=usage,
            notes=notes,
        )

    def _compose(
        self, bundle: FindingBundle, decision: RoutingDecision
    ) -> tuple[_TicketProse, TokenUsage, list[str]]:
        """Ask the model to write the ticket's title and description.

        Args:
            bundle: The finding with its history and analysis.
            decision: Routing decision, included for context only.

        Returns:
            A ``(prose, usage, notes)`` tuple.
        """
        finding = bundle.finding
        notes: list[str] = []

        sections = [
            "## Failure",
            f"error_code: {finding.error_code}",
            f"component: {finding.component.value}",
            f"error_type: {finding.error_type.value}",
            f"severity: {finding.severity.value}",
            f"occurrences: {finding.occurrence_count}",
            f"location: {finding.source_file}:{finding.line_number}",
            f"summary: {finding.summary}",
            f"\nlog excerpt:\n```\n{finding.raw_excerpt[:2000]}\n```",
        ]

        endorsed = bundle.history.endorsed_matches() if bundle.history else []
        if endorsed:
            sections.append(f"\n## Prior occurrences ({len(endorsed)})")
            sections.append(f"recurrence: {bundle.history.verdict.value}")
            for match in endorsed:
                record = match.incident
                entry = [f"- {record.incident_id} (status {record.status.value})"]
                if record.root_cause:
                    entry.append(f"  root cause: {record.root_cause[:400]}")
                if record.resolution_notes:
                    entry.append(f"  resolution: {record.resolution_notes[:400]}")
                sections.append("\n".join(entry))
        else:
            sections.append("\n## Prior occurrences\nNone - this appears to be new.")

        sections.append("\n## Root cause analysis")
        sections.append(_render_rca(bundle.rca))

        user_content = "\n".join(sections)

        try:
            prose, usage = self._llm.structured(
                model=self._settings.llm.ticketing_model,
                system=TICKETING_SYSTEM,
                user_content=user_content,
                response_model=_TicketProse,
                effort=self._settings.llm.ticketing_effort,
            )
        except (LLMError, LLMRefusalError) as exc:
            logger.warning("Ticket prose generation failed: %s", exc)
            notes.append(f"Ticket prose generated mechanically ({exc}).")
            return _fallback_prose(bundle, decision), TokenUsage(), notes

        return prose, usage, notes


def _render_rca(rca: RootCauseAnalysis | None) -> str:
    """Render an analysis for the ticket-composition prompt.

    Args:
        rca: The analysis, or ``None`` if the stage did not run.

    Returns:
        A text block. When the analysis abstained, this states so plainly -
        the ticket must not present uncertainty as a finding.
    """
    if rca is None:
        return "No root cause analysis was performed."

    if rca.outcome == RCAOutcome.RESOLVED:
        lines = [
            f"outcome: RESOLVED (confidence {rca.confidence:.2f})",
            f"hypothesis: {rca.hypothesis}",
        ]
        if rca.evidence:
            lines.append("evidence:")
            lines.extend(
                f"  - [{item.source_type}] {item.source_id}: {item.quote[:200]}"
                for item in rca.evidence
            )
        if rca.recommendation:
            lines.append(f"recommendation: {rca.recommendation}")
        return "\n".join(lines)

    lines = [
        f"outcome: {rca.outcome.value} (confidence {rca.confidence:.2f})",
        "The automated analysis did NOT determine a root cause. State this "
        "plainly in the ticket; do not present a guess as a finding.",
    ]
    if rca.open_questions:
        lines.append("open questions:")
        lines.extend(f"  - {question}" for question in rca.open_questions)
    return "\n".join(lines)
