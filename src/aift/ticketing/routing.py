"""Deterministic ticket routing and priority.

Agent 4 does not ask the model where a ticket should go. The model already
classified the error type; mapping that to a team is a dictionary lookup.

This is not merely an optimisation. It is the load-bearing half of the
prompt-injection defense: a crafted log line can influence the ticket's
*prose*, because prose is what the model writes. It cannot influence the team,
the priority, or whether a ticket is created at all, because those are
computed here from validated enum fields. Delimiting and detection
(:mod:`aift.guardrails.injection`) reduce the chance of a successful
injection; this module removes the payoff.

Rules live in ``config/routing.yaml`` so they can change without a code review
from someone who knows Python.

Pure stdlib apart from PyYAML, and every function is a pure function of its
arguments - which is what makes the routing table exhaustively testable.
"""

from __future__ import annotations

import functools
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

try:
    import yaml
except ImportError:  # pragma: no cover - optional at import time
    # PyYAML is a declared dependency, but keeping this module importable
    # without it means the routing *logic* can be unit-tested in a bare
    # interpreter by passing rules in directly via the `rules=` parameter.
    # Every public function here accepts that override for exactly this
    # reason. At runtime the dependency is present and rules load normally.
    yaml = None  # type: ignore[assignment]

# Resolved relative to this file so the package works regardless of the
# caller's working directory.
_CONFIG_DIR = Path(__file__).resolve().parents[3] / "config"
ROUTING_FILE = _CONFIG_DIR / "routing.yaml"

# Used when routing.yaml is missing or a lookup falls through. Routing to a
# human triage queue is the only safe default: silently dropping a finding
# because its type is unrecognised is worse than asking a person to look.
_FALLBACK_TEAM = {"team": "triage", "display_name": "Triage Queue", "queue": "TRIAGE"}
_FALLBACK_PRIORITY = "P3"


@dataclass(frozen=True, slots=True)
class RoutingDecision:
    """The outcome of routing one finding.

    Frozen because a routing decision is a value, not a mutable record - once
    computed it is passed to the ticket provider unchanged.

    Attributes:
        team: Internal team identifier.
        display_name: Human-readable team name.
        queue: Ticket queue or project key.
        priority: Final priority after all adjustments.
        base_priority: Priority derived from severity alone, before bumps.
        reasons: Ordered explanations for each adjustment. Written into the
            audit trail so a surprising priority can be explained without
            re-deriving it.
    """

    team: str
    display_name: str
    queue: str
    priority: str
    base_priority: str
    reasons: tuple[str, ...] = ()

    def explain(self) -> str:
        """Describe how this decision was reached.

        Returns:
            A one-line summary, e.g.
            ``"sre/P1 (base P2; regression: prior incident was marked fixed)"``.
        """
        if not self.reasons:
            return f"{self.team}/{self.priority}"
        return (
            f"{self.team}/{self.priority} "
            f"(base {self.base_priority}; {'; '.join(self.reasons)})"
        )


@functools.lru_cache(maxsize=1)
def _load_rules(path: Path = ROUTING_FILE) -> dict[str, Any]:
    """Load and cache the routing configuration.

    Args:
        path: Location of ``routing.yaml``.

    Returns:
        The parsed rules, or an empty mapping when the file is absent or
        PyYAML is unavailable. Absence is tolerated: the module-level
        fallbacks are a complete, if blunt, configuration, and routing
        everything to the triage queue is safe. It is also logged loudly,
        because silently routing an entire estate to one queue would
        otherwise look like a model problem rather than a config problem.
    """
    if yaml is None:
        logger.error(
            "PyYAML is not installed, so %s could not be read. Every finding "
            "will route to the triage queue at default priority.",
            path.name,
        )
        return {}
    if not path.exists():
        logger.warning(
            "Routing rules not found at %s; using built-in fallbacks "
            "(everything routes to the triage queue).",
            path,
        )
        return {}
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def reset_rules_cache() -> None:
    """Clear the cached routing rules.

    For tests that load alternative rule files in one process.
    """
    _load_rules.cache_clear()


def _priority_ladder(rules: dict[str, Any]) -> list[str]:
    """Return the ordered priority ladder, lowest urgency first.

    Args:
        rules: Loaded routing rules.

    Returns:
        e.g. ``["P4", "P3", "P2", "P1"]``.
    """
    return list(rules.get("priority_ladder") or ["P4", "P3", "P2", "P1"])


def bump_priority(priority: str, steps: int, rules: dict[str, Any] | None = None) -> str:
    """Raise a priority by a number of steps, clamped at the top.

    Args:
        priority: Current priority, e.g. ``"P3"``.
        steps: How many rungs to climb. Zero or negative returns unchanged.
        rules: Loaded rules; fetched if omitted.

    Returns:
        The adjusted priority. Clamps at the most urgent rung rather than
        wrapping or erroring - a finding that trips every bump rule should end
        at P1, not overflow.

    Examples:
        >>> bump_priority("P3", 1)
        'P2'
        >>> bump_priority("P1", 5)
        'P1'
    """
    if steps <= 0:
        return priority
    ladder = _priority_ladder(rules if rules is not None else _load_rules())
    try:
        index = ladder.index(priority)
    except ValueError:
        # Unrecognised priority: leave it alone rather than guessing.
        return priority
    return ladder[min(index + steps, len(ladder) - 1)]


def resolve_team(
    error_type: str,
    component: str,
    rules: dict[str, Any] | None = None,
) -> dict[str, str]:
    """Map an error type (and possibly component) onto an owning team.

    The component override exists for a specific case: when ``error_type`` is
    ``UNKNOWN`` but the component was identified confidently, the component
    still implies an owner. A DB failure of unknown class belongs with SRE,
    not in the generic triage queue.

    Args:
        error_type: Validated :class:`~aift.taxonomy.ErrorType` value.
        component: Validated :class:`~aift.taxonomy.Component` value.
        rules: Loaded rules; fetched if omitted.

    Returns:
        A mapping with ``team``, ``display_name`` and ``queue``.
    """
    resolved = rules if rules is not None else _load_rules()
    teams: dict[str, Any] = resolved.get("teams") or {}

    entry = teams.get(error_type)

    if error_type == "UNKNOWN":
        overrides: dict[str, str] = resolved.get("component_overrides") or {}
        override_team = overrides.get(component)
        if override_team:
            # Find the full team record matching the override's team id.
            for candidate in teams.values():
                if candidate.get("team") == override_team:
                    return dict(candidate)

    if entry:
        return dict(entry)
    return dict(_FALLBACK_TEAM)


def resolve_priority(severity: str, rules: dict[str, Any] | None = None) -> str:
    """Map a severity onto a baseline priority.

    Args:
        severity: Validated :class:`~aift.taxonomy.Severity` value.
        rules: Loaded rules; fetched if omitted.

    Returns:
        A priority string such as ``"P2"``.
    """
    resolved = rules if rules is not None else _load_rules()
    baseline: dict[str, str] = resolved.get("priority_baseline") or {}
    return baseline.get(severity, _FALLBACK_PRIORITY)


def route(
    *,
    error_type: str,
    component: str,
    severity: str,
    is_regression: bool = False,
    distinct_components_in_run: int = 1,
    occurrence_count: int = 1,
    original_assignee: str | None = None,
    rules: dict[str, Any] | None = None,
) -> RoutingDecision:
    """Decide team and priority for one finding.

    Every input is a validated enum value or an integer computed by code -
    none of it is free text from a model, which is what makes this immune to
    anything injected into a log file.

    Args:
        error_type: Validated error type.
        component: Validated component.
        severity: Validated severity.
        is_regression: Whether a previously-fixed incident has recurred.
        distinct_components_in_run: How many components failed in this run.
            Several at once usually means one infra event rather than N
            unrelated bugs.
        occurrence_count: How many times this error fired.
        original_assignee: Who resolved the prior incident, when this is a
            regression. Routing a regression back to the person who fixed it
            the first time is almost always fastest.
        rules: Loaded rules; fetched if omitted.

    Returns:
        A :class:`RoutingDecision` carrying the outcome and its justification.
    """
    resolved = rules if rules is not None else _load_rules()
    priority_rules: dict[str, Any] = resolved.get("priority_rules") or {}

    team = resolve_team(error_type, component, resolved)
    base_priority = resolve_priority(severity, resolved)

    priority = base_priority
    reasons: list[str] = []

    if is_regression:
        steps = int(priority_rules.get("regression_bump", 1))
        if steps:
            priority = bump_priority(priority, steps, resolved)
            reasons.append("regression: a previously-fixed incident has recurred")

    widespread_threshold = int(priority_rules.get("widespread_component_threshold", 3))
    if distinct_components_in_run >= widespread_threshold:
        steps = int(priority_rules.get("widespread_bump", 1))
        if steps:
            priority = bump_priority(priority, steps, resolved)
            reasons.append(
                f"widespread: {distinct_components_in_run} components failed in this run"
            )

    occurrence_threshold = int(priority_rules.get("high_occurrence_threshold", 500))
    if occurrence_count >= occurrence_threshold:
        steps = int(priority_rules.get("high_occurrence_bump", 1))
        if steps:
            priority = bump_priority(priority, steps, resolved)
            reasons.append(f"high volume: {occurrence_count} occurrences")

    if is_regression and original_assignee:
        reasons.append(f"suggested assignee: {original_assignee} (resolved the prior incident)")

    return RoutingDecision(
        team=team["team"],
        display_name=team["display_name"],
        queue=team["queue"],
        priority=priority,
        base_priority=base_priority,
        reasons=tuple(reasons),
    )


def should_suppress(
    *,
    severity: str,
    confidence: float,
    has_history: bool,
    rules: dict[str, Any] | None = None,
) -> tuple[bool, str]:
    """Decide whether a finding is too weak to warrant a ticket.

    Ticket volume determines whether humans keep the system switched on. A
    low-severity, low-confidence finding with no history is noise: record it
    and surface it in the daily digest, but do not page anyone.

    All three conditions must hold. Suppressing on severity alone would hide
    a confidently-identified recurring problem that merely happens to be
    low-severity.

    Args:
        severity: Validated severity.
        confidence: Extraction confidence in ``[0, 1]``.
        has_history: Whether any historical incident matched.
        rules: Loaded rules; fetched if omitted.

    Returns:
        A ``(suppress, reason)`` tuple. ``reason`` explains the decision
        either way, for the audit trail.
    """
    resolved = rules if rules is not None else _load_rules()
    config: dict[str, Any] = resolved.get("suppression") or {}

    if not config.get("enabled", False):
        return False, "suppression disabled"

    max_severity = config.get("max_severity", "LOW")
    max_confidence = float(config.get("max_confidence", 0.5))
    require_no_history = bool(config.get("require_no_history", True))

    ladder = ["LOW", "MEDIUM", "HIGH", "CRITICAL"]
    try:
        severity_rank = ladder.index(severity)
        threshold_rank = ladder.index(max_severity)
    except ValueError:
        return False, "unrecognised severity; not suppressing"

    if severity_rank > threshold_rank:
        return False, f"severity {severity} exceeds suppression threshold {max_severity}"
    if confidence > max_confidence:
        return False, f"confidence {confidence:.2f} exceeds suppression threshold {max_confidence}"
    if require_no_history and has_history:
        return False, "has historical matches; not suppressing"

    return True, (
        f"suppressed: severity {severity} at or below {max_severity}, "
        f"confidence {confidence:.2f} at or below {max_confidence}"
        + ("" if not require_no_history else ", and no historical match")
    )
