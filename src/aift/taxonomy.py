"""Controlled vocabularies and the normalisation that enforces them.

Agent 1 asks the model to classify a failure's component and error type. The
model is schema-constrained to the enum values below, but models are not the
only source of these strings - legacy incident rows, hand-written fixtures and
regex heuristics also produce them. This module is the single choke point that
turns any of those into a valid taxonomy value.

The rule that matters: **never let an unrecognised value through**. A novel
``component`` string silently breaks the SQL filters in Agent 2 and the routing
table in Agent 4, and it does so quietly - you get worse results, not an error.
Unrecognised input becomes ``UNKNOWN`` and increments a metric you can alert on.
"""

from __future__ import annotations

import functools
import re
from enum import StrEnum
from pathlib import Path
from typing import Any

import yaml

from aift.config import CONFIG_DIR

TAXONOMY_FILE = CONFIG_DIR / "taxonomy.yaml"


class Component(StrEnum):
    """Which part of the stack failed."""

    DB = "DB"
    NETWORK = "NETWORK"
    AWS = "AWS"
    INTERNAL = "INTERNAL"
    INPUT = "INPUT"
    AUTOMATION = "AUTOMATION"
    UNKNOWN = "UNKNOWN"


class ErrorType(StrEnum):
    """The class of failure. This is what drives team routing."""

    INTERNAL_ERROR = "INTERNAL_ERROR"
    INPUT_ERROR = "INPUT_ERROR"
    AUTOMATION_ERROR = "AUTOMATION_ERROR"
    INFRA_ERROR = "INFRA_ERROR"
    CONFIG_ERROR = "CONFIG_ERROR"
    UNKNOWN = "UNKNOWN"


class Severity(StrEnum):
    """How bad it is. Maps to a baseline ticket priority."""

    CRITICAL = "CRITICAL"
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"

    @property
    def rank(self) -> int:
        """Numeric ordering, higher is worse.

        Returns:
            4 for CRITICAL down to 1 for LOW. Useful for picking the worst
            severity across a set of findings.
        """
        return {"LOW": 1, "MEDIUM": 2, "HIGH": 3, "CRITICAL": 4}[self.value]


class RecurrenceVerdict(StrEnum):
    """Agent 2's judgement about whether we have seen this before.

    This drives a graph branch, so the values are deliberately few and sharply
    distinguished:

    - ``NEW``             - no credible historical match; do the full RCA.
    - ``RECURRING_OPEN``  - an open incident already covers this; link, do not
      create a duplicate ticket.
    - ``RECURRING_FIXED`` - matched a closed incident, but not confidently
      enough to call it a regression.
    - ``REGRESSION``      - matched an incident marked *fixed*. Something
      shipped that undid a known fix; this is more urgent than a new bug.
    """

    NEW = "NEW"
    RECURRING_OPEN = "RECURRING_OPEN"
    RECURRING_FIXED = "RECURRING_FIXED"
    REGRESSION = "REGRESSION"


class RCAOutcome(StrEnum):
    """Agent 3's terminal state.

    ``INSUFFICIENT_EVIDENCE`` is a first-class success, not a failure. A
    well-scoped "I don't know, and here is exactly what would tell us" is more
    useful than a confident guess, and the evaluation harness scores it as a
    pass (see ``evals/metrics.py``).
    """

    RESOLVED = "RESOLVED"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"
    NEEDS_HUMAN = "NEEDS_HUMAN"


class TicketAction(StrEnum):
    """What Agent 4 actually did."""

    CREATED = "CREATED"
    LINKED_EXISTING = "LINKED_EXISTING"
    SUPPRESSED = "SUPPRESSED"
    ESCALATED = "ESCALATED"
    SKIPPED_DRY_RUN = "SKIPPED_DRY_RUN"
    FAILED = "FAILED"


class ExtractionStatus(StrEnum):
    """Outcome of Agent 1.

    ``NO_ERRORS_FOUND`` is a successful, terminal result - a clean pipeline run
    is the common case and must not fall through into RCA.
    """

    OK = "OK"
    PARTIAL = "PARTIAL"
    NO_ERRORS_FOUND = "NO_ERRORS_FOUND"
    FAILED = "FAILED"


class IncidentStatus(StrEnum):
    """Lifecycle state of a row in the incident table."""

    ONGOING = "ONGOING"
    FIXED = "FIXED"
    MONITORING = "MONITORING"
    WONT_FIX = "WONT_FIX"


# ---------------------------------------------------------------------------
# Alias loading and normalisation
# ---------------------------------------------------------------------------

# Strip everything that is not a letter or digit before matching an alias, so
# "data base", "Data-Base" and "DATABASE" all collapse to "database".
_NON_ALNUM = re.compile(r"[^a-z0-9]+")


def _canonical_key(raw: str) -> str:
    """Reduce a free-text label to a stable alias-lookup key.

    Args:
        raw: Any user-, model- or legacy-supplied label.

    Returns:
        Lowercased string with all non-alphanumeric characters removed.
    """
    return _NON_ALNUM.sub("", raw.strip().lower())


@functools.lru_cache(maxsize=1)
def _load_taxonomy(path: Path = TAXONOMY_FILE) -> dict[str, Any]:
    """Load and cache ``taxonomy.yaml``.

    Args:
        path: Location of the taxonomy file.

    Returns:
        The parsed mapping, or an empty dict if the file is absent. Absence is
        tolerated: the enums above are the real vocabulary, and the YAML only
        supplies the convenience aliases.
    """
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


@functools.lru_cache(maxsize=1)
def _component_aliases() -> dict[str, str]:
    """Build the normalised component alias map.

    Returns:
        A mapping of canonical-key to :class:`Component` value, seeded with the
        enum's own members so exact names always resolve.
    """
    aliases = {_canonical_key(member.value): member.value for member in Component}
    for raw, target in (_load_taxonomy().get("component_aliases") or {}).items():
        aliases[_canonical_key(raw)] = target
    return aliases


@functools.lru_cache(maxsize=1)
def _error_type_aliases() -> dict[str, str]:
    """Build the normalised error-type alias map.

    Returns:
        A mapping of canonical-key to :class:`ErrorType` value, seeded with the
        enum's own members.
    """
    aliases = {_canonical_key(member.value): member.value for member in ErrorType}
    for raw, target in (_load_taxonomy().get("error_type_aliases") or {}).items():
        aliases[_canonical_key(raw)] = target
    return aliases


def normalize_component(raw: str | None) -> Component:
    """Coerce arbitrary text into a valid :class:`Component`.

    Args:
        raw: A component label from a model, a legacy row, or a heuristic.
            ``None`` and empty strings are accepted.

    Returns:
        The matching :class:`Component`, or :attr:`Component.UNKNOWN` when the
        value is unrecognised. Never raises - an unmappable component is a
        data-quality signal to be counted, not an exception to be handled at
        every call site.

    Examples:
        >>> normalize_component("PostgreSQL")
        <Component.DB: 'DB'>
        >>> normalize_component("quantum-flux-capacitor")
        <Component.UNKNOWN: 'UNKNOWN'>
    """
    if not raw:
        return Component.UNKNOWN
    resolved = _component_aliases().get(_canonical_key(raw))
    return Component(resolved) if resolved else Component.UNKNOWN


def normalize_error_type(raw: str | None) -> ErrorType:
    """Coerce arbitrary text into a valid :class:`ErrorType`.

    Args:
        raw: An error-type label. ``None`` and empty strings are accepted.

    Returns:
        The matching :class:`ErrorType`, or :attr:`ErrorType.UNKNOWN`.
    """
    if not raw:
        return ErrorType.UNKNOWN
    resolved = _error_type_aliases().get(_canonical_key(raw))
    return ErrorType(resolved) if resolved else ErrorType.UNKNOWN


def normalize_severity(raw: str | None, default: Severity = Severity.MEDIUM) -> Severity:
    """Coerce arbitrary text into a valid :class:`Severity`.

    Unlike component and error type there is no sensible "unknown" severity, so
    this falls back to a caller-supplied default.

    Args:
        raw: A severity label, e.g. ``"high"``, ``"P1"``, ``"fatal"``.
        default: Returned when ``raw`` cannot be mapped.

    Returns:
        The matching :class:`Severity`, or ``default``.
    """
    if not raw:
        return default
    key = _canonical_key(raw)
    direct = {_canonical_key(m.value): m for m in Severity}
    if key in direct:
        return direct[key]
    # Common synonyms seen in real log lines and legacy tickets.
    synonyms: dict[str, Severity] = {
        "fatal": Severity.CRITICAL,
        "sev1": Severity.CRITICAL,
        "p1": Severity.CRITICAL,
        "blocker": Severity.CRITICAL,
        "severe": Severity.HIGH,
        "error": Severity.HIGH,
        "sev2": Severity.HIGH,
        "p2": Severity.HIGH,
        "major": Severity.HIGH,
        "warn": Severity.MEDIUM,
        "warning": Severity.MEDIUM,
        "sev3": Severity.MEDIUM,
        "p3": Severity.MEDIUM,
        "minor": Severity.LOW,
        "info": Severity.LOW,
        "trivial": Severity.LOW,
        "sev4": Severity.LOW,
        "p4": Severity.LOW,
    }
    return synonyms.get(key, default)


def normalize_incident_status(raw: str | None) -> IncidentStatus:
    """Coerce a stored incident status into :class:`IncidentStatus`.

    Legacy incident tables rarely use a tidy enum - expect ``"fixed"``,
    ``"Resolved"``, ``"on-going"``, ``"closed"`` and similar in the same column.

    Args:
        raw: The stored status string.

    Returns:
        The matching :class:`IncidentStatus`; unrecognised values are treated
        as :attr:`IncidentStatus.ONGOING`, which is the safe default - assuming
        an incident is still open means we link rather than open a duplicate.
    """
    if not raw:
        return IncidentStatus.ONGOING
    key = _canonical_key(raw)
    mapping: dict[str, IncidentStatus] = {
        "fixed": IncidentStatus.FIXED,
        "resolved": IncidentStatus.FIXED,
        "closed": IncidentStatus.FIXED,
        "done": IncidentStatus.FIXED,
        "ongoing": IncidentStatus.ONGOING,
        "open": IncidentStatus.ONGOING,
        "active": IncidentStatus.ONGOING,
        "investigating": IncidentStatus.ONGOING,
        "monitoring": IncidentStatus.MONITORING,
        "watching": IncidentStatus.MONITORING,
        "wontfix": IncidentStatus.WONT_FIX,
        "ignored": IncidentStatus.WONT_FIX,
        "bydesign": IncidentStatus.WONT_FIX,
    }
    return mapping.get(key, IncidentStatus.ONGOING)


def allowed_values(enum_cls: type[StrEnum]) -> list[str]:
    """List an enum's values, for embedding in a JSON schema or prompt.

    Args:
        enum_cls: Any :class:`~enum.StrEnum` subclass in this module.

    Returns:
        The member values in declaration order.
    """
    return [member.value for member in enum_cls]
