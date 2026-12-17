"""Ticket idempotency and the audit trail.

Two concerns, both about not doing the same thing twice and being able to
prove what was done:

* :class:`TicketLinkStore` - the idempotency guarantee. A re-run of the same
  pipeline must not file a second copy of the same ticket.
* :class:`AuditStore` - per-run and per-finding records. This is simultaneously
  the audit log, the evaluation dataset, and the debugging surface.

The idempotency guarantee comes from a ``UNIQUE`` constraint, not from an
application-level "does it exist?" check. Checking-then-inserting is a race:
two concurrent branches both see "no ticket" and both insert. The constraint
makes the database arbitrate, and the loser catches a duplicate-key error.
"""

from __future__ import annotations

import hashlib
import json
import logging
import threading
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Protocol

from aift.models import FindingBundle, TokenUsage
from aift.taxonomy import Component

logger = logging.getLogger(__name__)


def build_idempotency_key(run_id: str, error_code: str, component: Component | str) -> str:
    """Derive the key that identifies "this ticket, for this run".

    Keyed on ``(run_id, error_code, component)`` rather than on the
    fingerprint. The reasoning: fingerprints are derived from normalised log
    text, which can shift when a log format changes or a message is reworded.
    The tuple is stable across those changes and is what a human would
    recognise as "the same problem in the same run".

    Args:
        run_id: Pipeline run identifier.
        error_code: Normalised error code.
        component: Affected component.

    Returns:
        A 32-character hex digest.
    """
    component_value = component.value if isinstance(component, Component) else str(component)
    raw = f"{run_id}|{error_code.upper()}|{component_value.upper()}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]


@dataclass(slots=True)
class TicketLink:
    """A record that a ticket was created (or deliberately not created).

    Attributes:
        idempotency_key: The deduplication key.
        run_id: Run that produced it.
        fingerprint: Finding that produced it.
        error_code: Normalised error code.
        component: Affected component.
        external_id: Ticket id in the external system, if one was created.
        external_url: Link to the ticket.
        provider: Which ticketing backend handled it.
        action: What happened - created, linked, suppressed.
        created_at: When the record was written.
    """

    idempotency_key: str
    run_id: str
    fingerprint: str
    error_code: str
    component: str
    external_id: str | None = None
    external_url: str | None = None
    provider: str = "memory"
    action: str = "CREATED"
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))


class TicketLinkStore(Protocol):
    """Idempotency store for ticket creation."""

    def get(self, idempotency_key: str) -> TicketLink | None:
        """Look up an existing link by key."""
        ...

    def put(self, link: TicketLink) -> bool:
        """Insert a link; return False if the key was already taken."""
        ...


class InMemoryTicketLinkStore:
    """Thread-safe in-memory idempotency store.

    Used by tests, the evaluation harness, and the ``memory`` ticketing
    provider. The lock makes :meth:`put` atomic so it reproduces the
    database's unique-constraint behaviour under concurrent branches.
    """

    def __init__(self) -> None:
        """Start with an empty store."""
        self._links: dict[str, TicketLink] = {}
        self._lock = threading.Lock()

    def get(self, idempotency_key: str) -> TicketLink | None:
        """Look up an existing link.

        Args:
            idempotency_key: Key to look up.

        Returns:
            The link, or ``None``.
        """
        with self._lock:
            return self._links.get(idempotency_key)

    def put(self, link: TicketLink) -> bool:
        """Insert a link if the key is free.

        Args:
            link: The link to store.

        Returns:
            True if inserted, False if the key was already present. The
            check and the insert happen under one lock, so two concurrent
            callers cannot both receive True.
        """
        with self._lock:
            if link.idempotency_key in self._links:
                return False
            self._links[link.idempotency_key] = link
            return True

    def all_links(self) -> list[TicketLink]:
        """Return every stored link.

        Returns:
            All links, for inspection in tests and the CLI.
        """
        with self._lock:
            return list(self._links.values())


class MySQLTicketLinkStore:
    """MySQL-backed idempotency store.

    Args:
        engine: A SQLAlchemy ``Engine``.
    """

    def __init__(self, engine: Any) -> None:
        """Store the engine."""
        self._engine = engine

    def get(self, idempotency_key: str) -> TicketLink | None:
        """Look up an existing link.

        Args:
            idempotency_key: Key to look up.

        Returns:
            The link, or ``None`` if absent or the query failed.
        """
        from sqlalchemy import text

        try:
            with self._engine.connect() as conn:
                row = conn.execute(
                    text(
                        "SELECT idempotency_key, run_id, fingerprint, error_code, "
                        "component, external_id, external_url, provider, action, created_at "
                        "FROM ticket_links WHERE idempotency_key = :key LIMIT 1"
                    ),
                    {"key": idempotency_key},
                ).fetchone()
        except Exception as exc:  # noqa: BLE001
            logger.error("Ticket link lookup failed: %s", exc)
            return None

        if row is None:
            return None
        data = dict(row._mapping)
        return TicketLink(**data)

    def put(self, link: TicketLink) -> bool:
        """Insert a link, relying on the unique constraint for atomicity.

        Args:
            link: The link to store.

        Returns:
            True if inserted, False if the key already existed.

        Note:
            Any insert failure returns False, which the caller treats as "a
            ticket may already exist". Failing closed is correct here: the
            cost of skipping a ticket is a missed notification, while the cost
            of a false "no ticket exists" is a duplicate filed at 3am.
        """
        from sqlalchemy import text
        from sqlalchemy.exc import IntegrityError

        try:
            with self._engine.begin() as conn:
                conn.execute(
                    text(
                        "INSERT INTO ticket_links "
                        "(idempotency_key, run_id, fingerprint, error_code, component, "
                        " external_id, external_url, provider, action, created_at) "
                        "VALUES (:idempotency_key, :run_id, :fingerprint, :error_code, "
                        " :component, :external_id, :external_url, :provider, :action, "
                        " :created_at)"
                    ),
                    {
                        "idempotency_key": link.idempotency_key,
                        "run_id": link.run_id,
                        "fingerprint": link.fingerprint,
                        "error_code": link.error_code,
                        "component": link.component,
                        "external_id": link.external_id,
                        "external_url": link.external_url,
                        "provider": link.provider,
                        "action": link.action,
                        "created_at": link.created_at,
                    },
                )
        except IntegrityError:
            # Expected under concurrency: another branch won the race.
            logger.info("Ticket already exists for key %s", link.idempotency_key)
            return False
        except Exception as exc:  # noqa: BLE001
            logger.error("Could not record ticket link: %s", exc)
            return False
        return True


# ---------------------------------------------------------------------------
# Audit trail
# ---------------------------------------------------------------------------


class AuditStore(Protocol):
    """Persistence for run and finding records."""

    def record_run(self, **fields: Any) -> None:
        """Upsert the summary row for a run."""
        ...

    def record_finding(self, run_id: str, bundle: FindingBundle, **extra: Any) -> None:
        """Upsert the row for one finding within a run."""
        ...


class InMemoryAuditStore:
    """In-memory audit store for tests and local runs."""

    def __init__(self) -> None:
        """Start with empty collections."""
        self.runs: dict[str, dict[str, Any]] = {}
        self.findings: list[dict[str, Any]] = []

    def record_run(self, **fields: Any) -> None:
        """Upsert a run summary.

        Args:
            **fields: Column values; must include ``run_id``.
        """
        run_id = fields["run_id"]
        self.runs.setdefault(run_id, {}).update(fields)

    def record_finding(self, run_id: str, bundle: FindingBundle, **extra: Any) -> None:
        """Record one finding's outcome.

        Args:
            run_id: Owning run.
            bundle: The finding and whatever downstream results exist.
            **extra: Additional columns, e.g. human review fields.
        """
        self.findings.append({"run_id": run_id, **_flatten_bundle(bundle), **extra})


class MySQLAuditStore:
    """MySQL-backed audit store.

    Args:
        engine: A SQLAlchemy ``Engine``.
    """

    def __init__(self, engine: Any) -> None:
        """Store the engine."""
        self._engine = engine

    def record_run(self, **fields: Any) -> None:
        """Upsert a run summary row.

        Args:
            **fields: Column values; must include ``run_id``.

        Note:
            Audit failures are logged but never raised. Losing an audit row is
            bad; failing a triage run that otherwise succeeded because the
            audit write failed is worse.
        """
        from sqlalchemy import text

        columns = ", ".join(fields)
        placeholders = ", ".join(f":{key}" for key in fields)
        updates = ", ".join(f"{key} = VALUES({key})" for key in fields if key != "run_id")

        try:
            with self._engine.begin() as conn:
                conn.execute(
                    text(
                        f"INSERT INTO agent_runs ({columns}) VALUES ({placeholders}) "
                        f"ON DUPLICATE KEY UPDATE {updates}"
                    ),
                    fields,
                )
        except Exception as exc:  # noqa: BLE001
            logger.error("Could not record run audit: %s", exc)

    def record_finding(self, run_id: str, bundle: FindingBundle, **extra: Any) -> None:
        """Upsert one finding's audit row.

        Args:
            run_id: Owning run.
            bundle: The finding and its downstream results.
            **extra: Additional columns.
        """
        from sqlalchemy import text

        payload = {"run_id": run_id, **_flatten_bundle(bundle), **extra}
        columns = ", ".join(payload)
        placeholders = ", ".join(f":{key}" for key in payload)
        updates = ", ".join(
            f"{key} = VALUES({key})" for key in payload if key not in ("run_id", "fingerprint")
        )

        try:
            with self._engine.begin() as conn:
                conn.execute(
                    text(
                        f"INSERT INTO agent_findings ({columns}) VALUES ({placeholders}) "
                        f"ON DUPLICATE KEY UPDATE {updates}"
                    ),
                    payload,
                )
        except Exception as exc:  # noqa: BLE001
            logger.error("Could not record finding audit: %s", exc)


def _flatten_bundle(bundle: FindingBundle) -> dict[str, Any]:
    """Flatten a finding bundle into audit-table columns.

    Args:
        bundle: The bundle to flatten.

    Returns:
        A dict of column values, omitting stages that have not run.
    """
    finding = bundle.finding
    row: dict[str, Any] = {
        "fingerprint": finding.fingerprint,
        "error_code": finding.error_code,
        "error_type": finding.error_type.value,
        "component": finding.component.value,
        "severity": finding.severity.value,
        "summary": finding.summary[:2000],
        "occurrence_count": finding.occurrence_count,
        "extraction_confidence": round(finding.confidence, 3),
    }

    if bundle.history is not None:
        row["recurrence_verdict"] = bundle.history.verdict.value
        row["matched_incident_ids"] = json.dumps(
            [m.incident.incident_id for m in bundle.history.endorsed_matches()]
        )

    if bundle.rca is not None:
        row["rca_outcome"] = bundle.rca.outcome.value
        row["rca_confidence"] = round(bundle.rca.confidence, 3)
        row["rca_hypothesis"] = bundle.rca.hypothesis[:4000]
        row["rca_recommendation"] = bundle.rca.recommendation[:4000]

    if bundle.ticket is not None:
        row["ticket_action"] = bundle.ticket.action.value
        row["ticket_external_id"] = bundle.ticket.external_id
        row["assigned_team"] = bundle.ticket.assigned_team
        row["priority"] = bundle.ticket.priority

    return row


def usage_columns(usage: TokenUsage) -> dict[str, int]:
    """Map token usage onto ``agent_runs`` column names.

    Args:
        usage: Accumulated usage for a run.

    Returns:
        A dict ready to splice into :meth:`AuditStore.record_run`.
    """
    return {
        "input_tokens": usage.input_tokens,
        "output_tokens": usage.output_tokens,
        "cache_read_tokens": usage.cache_read_tokens,
        "cache_creation_tokens": usage.cache_creation_tokens,
        "model_calls": usage.calls,
    }
