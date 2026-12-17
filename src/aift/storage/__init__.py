"""Persistence: incident history, idempotency, and the audit trail.

Every store has two implementations behind a shared protocol - a MySQL one for
production and an in-memory one for tests and the evaluation harness. That is
what lets the whole pipeline run end to end with no database, which in turn is
what makes the eval harness practical to run on every prompt change.

Note:
    Re-exports are lazy (:pep:`562`) so importing this package does not pull in
    SQLAlchemy or Pydantic until a store is actually used.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # pragma: no cover - typing only
    from aift.storage.audit_repo import (
        AuditStore,
        InMemoryAuditStore,
        InMemoryTicketLinkStore,
        MySQLAuditStore,
        MySQLTicketLinkStore,
        TicketLink,
        TicketLinkStore,
        build_idempotency_key,
        usage_columns,
    )
    from aift.storage.incident_repo import (
        IncidentRepository,
        InMemoryIncidentRepository,
        MySQLIncidentRepository,
    )

SCHEMA_PATH = Path(__file__).parent / "schema.sql"

_EXPORTS: dict[str, str] = {
    "AuditStore": "audit_repo",
    "InMemoryAuditStore": "audit_repo",
    "InMemoryTicketLinkStore": "audit_repo",
    "MySQLAuditStore": "audit_repo",
    "MySQLTicketLinkStore": "audit_repo",
    "TicketLink": "audit_repo",
    "TicketLinkStore": "audit_repo",
    "build_idempotency_key": "audit_repo",
    "usage_columns": "audit_repo",
    "IncidentRepository": "incident_repo",
    "InMemoryIncidentRepository": "incident_repo",
    "MySQLIncidentRepository": "incident_repo",
}

__all__ = [*sorted(_EXPORTS), "SCHEMA_PATH", "create_engine_from_settings", "read_schema"]


def __getattr__(name: str) -> Any:
    """Resolve a public name by importing its submodule on demand.

    Args:
        name: Attribute being accessed on the package.

    Returns:
        The requested object.

    Raises:
        AttributeError: If the name is not a documented export.
    """
    submodule = _EXPORTS.get(name)
    if submodule is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    import importlib

    module = importlib.import_module(f"{__name__}.{submodule}")
    value = getattr(module, name)
    globals()[name] = value
    return value


def read_schema() -> str:
    """Read the DDL that creates AIFT's tables.

    Returns:
        The contents of ``schema.sql``.
    """
    return SCHEMA_PATH.read_text(encoding="utf-8")


def create_engine_from_settings(settings: Any = None) -> Any:
    """Build a SQLAlchemy engine from application settings.

    Args:
        settings: Optional :class:`~aift.config.Settings`. Defaults to the
            cached global.

    Returns:
        A configured ``Engine``.

    Raises:
        RuntimeError: If SQLAlchemy is not installed.
    """
    from aift.config import get_settings

    resolved = settings or get_settings()
    try:
        from sqlalchemy import create_engine
    except ImportError as exc:  # pragma: no cover - environment issue
        raise RuntimeError(
            "SQLAlchemy is required for database access. Install with: pip install -e ."
        ) from exc

    return create_engine(
        resolved.database.sqlalchemy_url(),
        echo=resolved.database.echo_sql,
        # Recycle below the typical MySQL wait_timeout of 8 hours so a
        # long-lived worker does not pick up a server-closed connection.
        pool_recycle=3600,
        pool_pre_ping=True,
    )
