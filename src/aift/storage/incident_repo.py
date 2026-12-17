"""Incident store access.

Deliberately **not** a ``run_sql`` tool. Text-to-SQL against a production
incident table is a reliability and security liability for a problem that does
not need it: the queries Agent 2 performs are known in advance and there are
only three of them. Narrow parameterised methods are faster, safe by
construction, and testable without a model in the loop.

Two implementations behind one protocol:

* :class:`MySQLIncidentRepository` - production, via SQLAlchemy.
* :class:`InMemoryIncidentRepository` - tests and the evaluation harness, so
  the pipeline runs end to end with no database.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from typing import Any, Protocol

from aift.models import IncidentRecord
from aift.taxonomy import Component, normalize_component, normalize_incident_status

logger = logging.getLogger(__name__)


class IncidentRepository(Protocol):
    """Read/write access to the historical incident store."""

    def find_by_fingerprint(self, fingerprint: str, limit: int = 10) -> list[IncidentRecord]:
        """Find incidents whose normalised error hash matches exactly."""
        ...

    def find_exact(
        self, error_code: str, component: Component, limit: int = 10
    ) -> list[IncidentRecord]:
        """Find incidents with the same error code and component."""
        ...

    def find_fuzzy(
        self, component: Component, within_days: int = 90, limit: int = 20
    ) -> list[IncidentRecord]:
        """Find recent incidents in the same component."""
        ...

    def get(self, incident_id: str) -> IncidentRecord | None:
        """Fetch a single incident by id."""
        ...

    def exists(self, incident_id: str) -> bool:
        """Whether an incident id refers to a real record."""
        ...


def _row_to_record(row: Any) -> IncidentRecord:
    """Convert a database row into an :class:`IncidentRecord`.

    Status and component are normalised on the way in, because a real incident
    table accumulates ``"fixed"``, ``"Resolved"`` and ``"closed"`` in the same
    column over the years.

    Args:
        row: A SQLAlchemy row or any mapping with the expected keys.

    Returns:
        The populated record.
    """
    data = dict(row._mapping) if hasattr(row, "_mapping") else dict(row)
    return IncidentRecord(
        incident_id=str(data["incident_id"]),
        run_id=data.get("run_id"),
        component=normalize_component(data.get("component")),
        error_code=(data.get("error_code") or "UNKNOWN").upper(),
        error_description=data.get("error_description") or "",
        root_cause=data.get("root_cause"),
        resolution_notes=data.get("resolution_notes"),
        status=normalize_incident_status(data.get("status")),
        last_seen=data.get("last_seen"),
        created_at=data.get("created_at"),
        fingerprint=data.get("fingerprint"),
        assignee=data.get("assignee"),
        ticket_ref=data.get("ticket_ref"),
    )


# Columns selected by every query. Listed explicitly rather than using SELECT *
# so that adding a column to the table cannot silently change behaviour.
_COLUMNS = """
    incident_id, run_id, component, error_code, error_description,
    root_cause, resolution_notes, status, last_seen, created_at,
    fingerprint, assignee, ticket_ref
"""


class MySQLIncidentRepository:
    """MySQL-backed incident store.

    Args:
        engine: A SQLAlchemy ``Engine``. Injected rather than constructed so
            connection pooling is owned by the application.
    """

    def __init__(self, engine: Any) -> None:
        """Store the engine."""
        self._engine = engine

    def _query(self, sql: str, params: dict[str, Any]) -> list[IncidentRecord]:
        """Execute a parameterised query and map the rows.

        Args:
            sql: SQL text with named bind parameters.
            params: Values for those parameters.

        Returns:
            Mapped records; empty on error. A failing history lookup degrades
            the run to "no known history" rather than aborting it - partial
            triage beats none.
        """
        from sqlalchemy import text

        try:
            with self._engine.connect() as conn:
                rows = conn.execute(text(sql), params).fetchall()
        except Exception as exc:  # noqa: BLE001 - degrade, do not abort
            logger.error("Incident query failed: %s", exc)
            return []
        return [_row_to_record(row) for row in rows]

    def find_by_fingerprint(self, fingerprint: str, limit: int = 10) -> list[IncidentRecord]:
        """Find incidents with an identical normalised error hash.

        The most reliable correlation path: a fingerprint match means the
        error text is structurally identical once volatile tokens are removed.

        Args:
            fingerprint: Hash from the pre-filter.
            limit: Maximum rows.

        Returns:
            Matching incidents, most recently seen first.
        """
        return self._query(
            f"SELECT {_COLUMNS} FROM incidents "
            "WHERE fingerprint = :fp "
            "ORDER BY last_seen DESC LIMIT :lim",
            {"fp": fingerprint, "lim": limit},
        )

    def find_exact(
        self, error_code: str, component: Component, limit: int = 10
    ) -> list[IncidentRecord]:
        """Find incidents with the same error code and component.

        Hits ``idx_incidents_exact``. This is the cheapest path and resolves
        the majority of real traffic.

        Args:
            error_code: Normalised, uppercased error code.
            component: Affected component.
            limit: Maximum rows.

        Returns:
            Matching incidents, most recently seen first.
        """
        if error_code == "UNKNOWN":
            # Matching on UNKNOWN would return every unclassified incident
            # ever recorded - a large, uniformly useless candidate set.
            return []
        return self._query(
            f"SELECT {_COLUMNS} FROM incidents "
            "WHERE error_code = :code AND component = :comp "
            "ORDER BY last_seen DESC LIMIT :lim",
            {"code": error_code, "comp": component.value, "lim": limit},
        )

    def find_fuzzy(
        self, component: Component, within_days: int = 90, limit: int = 20
    ) -> list[IncidentRecord]:
        """Find recent incidents affecting the same component.

        Catches the case where an error code drifted between releases but the
        underlying failure is the same.

        Args:
            component: Affected component.
            within_days: How far back to look.
            limit: Maximum rows.

        Returns:
            Recent incidents in that component, most recent first.
        """
        if component == Component.UNKNOWN:
            return []
        cutoff = datetime.now(UTC) - timedelta(days=within_days)
        return self._query(
            f"SELECT {_COLUMNS} FROM incidents "
            "WHERE component = :comp AND last_seen >= :cutoff "
            "ORDER BY last_seen DESC LIMIT :lim",
            {"comp": component.value, "cutoff": cutoff, "lim": limit},
        )

    def get(self, incident_id: str) -> IncidentRecord | None:
        """Fetch one incident by id.

        Args:
            incident_id: The id to fetch.

        Returns:
            The record, or ``None`` if absent.
        """
        rows = self._query(
            f"SELECT {_COLUMNS} FROM incidents WHERE incident_id = :iid LIMIT 1",
            {"iid": incident_id},
        )
        return rows[0] if rows else None

    def exists(self, incident_id: str) -> bool:
        """Check whether an incident id is real.

        This backs the citation-verification guardrail. A model that cites
        ``INC-9999`` must be caught before that fabricated id reaches a
        ticket and an engineer treats it as corroboration.

        Args:
            incident_id: The id to check.

        Returns:
            True if a row with that id exists.
        """
        from sqlalchemy import text

        try:
            with self._engine.connect() as conn:
                result = conn.execute(
                    text("SELECT 1 FROM incidents WHERE incident_id = :iid LIMIT 1"),
                    {"iid": incident_id},
                ).fetchone()
        except Exception as exc:  # noqa: BLE001
            logger.error("Incident existence check failed: %s", exc)
            # Fail closed. If we cannot confirm the citation is real, treat it
            # as unverified and let the guardrail strip it - the alternative
            # lets a hallucinated id through on a transient database blip.
            return False
        return result is not None

    def iter_for_embedding(self, batch_size: int = 500) -> list[IncidentRecord]:
        """Fetch incidents whose vector embedding is missing or stale.

        Args:
            batch_size: Maximum rows per call.

        Returns:
            Incidents needing (re-)embedding.
        """
        return self._query(
            f"SELECT {_COLUMNS} FROM incidents "
            "WHERE embedding_synced_at IS NULL OR embedding_synced_at < updated_at "
            "ORDER BY updated_at DESC LIMIT :lim",
            {"lim": batch_size},
        )

    def mark_embedded(self, incident_ids: Sequence[str]) -> None:
        """Record that incidents have been embedded.

        Args:
            incident_ids: Ids to stamp with the current time.
        """
        if not incident_ids:
            return
        from sqlalchemy import text

        try:
            with self._engine.begin() as conn:
                conn.execute(
                    text(
                        "UPDATE incidents SET embedding_synced_at = :now "
                        "WHERE incident_id IN :ids"
                    ).bindparams(),
                    {"now": datetime.now(UTC), "ids": tuple(incident_ids)},
                )
        except Exception as exc:  # noqa: BLE001
            logger.error("Could not mark incidents as embedded: %s", exc)


class InMemoryIncidentRepository:
    """In-memory incident store for tests and the evaluation harness.

    Implements the same protocol as the MySQL repository so the pipeline runs
    end to end with no database.

    Args:
        records: Seed incidents.
    """

    def __init__(self, records: Sequence[IncidentRecord] | None = None) -> None:
        """Index the seed records by id."""
        self._by_id: dict[str, IncidentRecord] = {
            record.incident_id: record for record in (records or [])
        }

    def add(self, record: IncidentRecord) -> None:
        """Insert or replace an incident.

        Args:
            record: The incident to store.
        """
        self._by_id[record.incident_id] = record

    @classmethod
    def from_json(cls, path: str) -> InMemoryIncidentRepository:
        """Load incidents from a JSON array file.

        Args:
            path: Path to a JSON file containing a list of incident objects.

        Returns:
            A populated repository.
        """
        with open(path, encoding="utf-8") as handle:
            payload = json.load(handle)
        return cls([IncidentRecord.model_validate(item) for item in payload])

    def _sorted(self, records: list[IncidentRecord], limit: int) -> list[IncidentRecord]:
        """Sort by recency and truncate.

        Args:
            records: Candidates.
            limit: Maximum to return.

        Returns:
            The most recently seen records, newest first. Records with no
            ``last_seen`` sort last rather than crashing the comparison.
        """
        epoch = datetime.min.replace(tzinfo=UTC)
        return sorted(
            records,
            key=lambda r: r.last_seen or epoch,
            reverse=True,
        )[:limit]

    def find_by_fingerprint(self, fingerprint: str, limit: int = 10) -> list[IncidentRecord]:
        """Find incidents with a matching fingerprint.

        Args:
            fingerprint: Hash to match.
            limit: Maximum rows.

        Returns:
            Matching incidents, most recent first.
        """
        hits = [r for r in self._by_id.values() if r.fingerprint == fingerprint]
        return self._sorted(hits, limit)

    def find_exact(
        self, error_code: str, component: Component, limit: int = 10
    ) -> list[IncidentRecord]:
        """Find incidents with the same error code and component.

        Args:
            error_code: Normalised error code.
            component: Affected component.
            limit: Maximum rows.

        Returns:
            Matching incidents, most recent first.
        """
        if error_code == "UNKNOWN":
            return []
        hits = [
            r
            for r in self._by_id.values()
            if r.error_code == error_code and r.component == component
        ]
        return self._sorted(hits, limit)

    def find_fuzzy(
        self, component: Component, within_days: int = 90, limit: int = 20
    ) -> list[IncidentRecord]:
        """Find recent incidents in the same component.

        Args:
            component: Affected component.
            within_days: Lookback window.
            limit: Maximum rows.

        Returns:
            Matching incidents, most recent first.
        """
        if component == Component.UNKNOWN:
            return []
        cutoff = datetime.now(UTC) - timedelta(days=within_days)
        hits = [
            r
            for r in self._by_id.values()
            if r.component == component and (r.last_seen is None or r.last_seen >= cutoff)
        ]
        return self._sorted(hits, limit)

    def get(self, incident_id: str) -> IncidentRecord | None:
        """Fetch one incident by id.

        Args:
            incident_id: The id to fetch.

        Returns:
            The record, or ``None``.
        """
        return self._by_id.get(incident_id)

    def exists(self, incident_id: str) -> bool:
        """Check whether an incident id is real.

        Args:
            incident_id: The id to check.

        Returns:
            True if present.
        """
        return incident_id in self._by_id

    def all_records(self) -> list[IncidentRecord]:
        """Return every stored incident.

        Returns:
            All records, used by the in-memory vector index.
        """
        return list(self._by_id.values())
