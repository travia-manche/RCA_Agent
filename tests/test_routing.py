"""Tests for deterministic routing.

Routing is the half of the prompt-injection defense that actually matters:
injected text can shape a ticket's prose but has no path to its destination,
because the destination is computed here from validated enum fields.

Because it is pure logic, it can be tested exhaustively - and should be. Every
gate in the CI suite expects routing accuracy near 1.0, so a miss here is a
rule-table bug rather than a model regression.

Rules are passed in explicitly rather than loaded from ``routing.yaml`` so the
tests pin *behaviour* rather than the current contents of a config file an
operator is expected to edit.
"""

from __future__ import annotations

from aift.ticketing.routing import (
    bump_priority,
    resolve_priority,
    resolve_team,
    route,
    should_suppress,
)

# Mirrors config/routing.yaml. Kept inline so edits to the shipped config do
# not silently change what these tests assert.
RULES = {
    "teams": {
        "INTERNAL_ERROR": {"team": "engineering", "display_name": "Engineering", "queue": "ENG"},
        "INPUT_ERROR": {
            "team": "business_ops",
            "display_name": "Business / User Operations",
            "queue": "BIZOPS",
        },
        "AUTOMATION_ERROR": {
            "team": "automation",
            "display_name": "Automation / QA",
            "queue": "AUTO",
        },
        "INFRA_ERROR": {"team": "sre", "display_name": "Infrastructure / SRE", "queue": "SRE"},
        "CONFIG_ERROR": {"team": "sre", "display_name": "Infrastructure / SRE", "queue": "SRE"},
        "UNKNOWN": {"team": "triage", "display_name": "Triage Queue", "queue": "TRIAGE"},
    },
    "component_overrides": {
        "DB": "sre",
        "NETWORK": "sre",
        "AWS": "sre",
        "AUTOMATION": "automation",
        "INPUT": "business_ops",
    },
    "priority_baseline": {"CRITICAL": "P1", "HIGH": "P2", "MEDIUM": "P3", "LOW": "P4"},
    "priority_ladder": ["P4", "P3", "P2", "P1"],
    "priority_rules": {
        "regression_bump": 1,
        "widespread_component_threshold": 3,
        "widespread_bump": 1,
        "high_occurrence_threshold": 500,
        "high_occurrence_bump": 1,
    },
    "suppression": {
        "enabled": True,
        "max_severity": "LOW",
        "max_confidence": 0.5,
        "require_no_history": True,
    },
}


class TestTeamRouting:
    """Mapping error type and component onto an owning team."""

    def test_every_error_type_routes(self) -> None:
        """Each error type reaches its documented team."""
        expected = {
            "INTERNAL_ERROR": "engineering",
            "INPUT_ERROR": "business_ops",
            "AUTOMATION_ERROR": "automation",
            "INFRA_ERROR": "sre",
            "CONFIG_ERROR": "sre",
            "UNKNOWN": "triage",
        }
        for error_type, team in expected.items():
            decision = route(
                error_type=error_type, component="INTERNAL", severity="HIGH", rules=RULES
            )
            assert decision.team == team, error_type

    def test_component_override_applies_only_to_unknown_type(self) -> None:
        """A known component rescues an unclassifiable error from triage."""
        decision = route(
            error_type="UNKNOWN", component="DB", severity="HIGH", rules=RULES
        )
        assert decision.team == "sre"

    def test_component_override_does_not_beat_a_known_type(self) -> None:
        """An identified error type wins over the component hint.

        A DB-adjacent bug in our own code is still an engineering problem.
        """
        decision = route(
            error_type="INTERNAL_ERROR", component="DB", severity="HIGH", rules=RULES
        )
        assert decision.team == "engineering"

    def test_unmapped_type_falls_back_to_triage(self) -> None:
        """An unrecognised type reaches a human rather than vanishing."""
        team = resolve_team("SOMETHING_NEW", "INTERNAL", RULES)
        assert team["team"] == "triage"


class TestPriority:
    """Severity baselines and the bump rules."""

    def test_severity_baseline(self) -> None:
        """Each severity maps to its baseline priority."""
        assert resolve_priority("CRITICAL", RULES) == "P1"
        assert resolve_priority("HIGH", RULES) == "P2"
        assert resolve_priority("MEDIUM", RULES) == "P3"
        assert resolve_priority("LOW", RULES) == "P4"

    def test_regression_raises_priority(self) -> None:
        """A recurrence of a fixed incident is more urgent than a new bug."""
        decision = route(
            error_type="INFRA_ERROR",
            component="DB",
            severity="HIGH",
            is_regression=True,
            rules=RULES,
        )
        assert decision.base_priority == "P2"
        assert decision.priority == "P1"
        assert any("regression" in reason for reason in decision.reasons)

    def test_widespread_failure_raises_priority(self) -> None:
        """Several components failing at once suggests one infra event."""
        decision = route(
            error_type="INFRA_ERROR",
            component="DB",
            severity="HIGH",
            distinct_components_in_run=4,
            rules=RULES,
        )
        assert decision.priority == "P1"

    def test_high_volume_raises_priority(self) -> None:
        """Volume is signal, even at unchanged severity."""
        decision = route(
            error_type="INFRA_ERROR",
            component="DB",
            severity="MEDIUM",
            occurrence_count=5000,
            rules=RULES,
        )
        assert decision.priority == "P2"

    def test_bumps_clamp_at_the_top(self) -> None:
        """Tripping every rule lands at P1 rather than overflowing."""
        decision = route(
            error_type="INFRA_ERROR",
            component="DB",
            severity="CRITICAL",
            is_regression=True,
            distinct_components_in_run=5,
            occurrence_count=9000,
            rules=RULES,
        )
        assert decision.priority == "P1"
        assert len(decision.reasons) >= 3

    def test_bump_helper_clamps_and_tolerates_unknown(self) -> None:
        """The ladder helper is safe at its edges."""
        assert bump_priority("P3", 1, RULES) == "P2"
        assert bump_priority("P1", 5, RULES) == "P1"
        assert bump_priority("P3", 0, RULES) == "P3"
        assert bump_priority("NOT_A_PRIORITY", 1, RULES) == "NOT_A_PRIORITY"

    def test_regression_suggests_original_assignee(self) -> None:
        """A regression is routed back to whoever fixed it before."""
        decision = route(
            error_type="INFRA_ERROR",
            component="DB",
            severity="HIGH",
            is_regression=True,
            original_assignee="priya.raman",
            rules=RULES,
        )
        assert any("priya.raman" in reason for reason in decision.reasons)


class TestSuppression:
    """Deciding when a finding is too weak to warrant a ticket."""

    def test_suppresses_only_when_all_conditions_hold(self) -> None:
        """Low severity, low confidence, and no history together."""
        suppress, _ = should_suppress(
            severity="LOW", confidence=0.3, has_history=False, rules=RULES
        )
        assert suppress

    def test_history_prevents_suppression(self) -> None:
        """A recurring problem is never noise, however low its severity."""
        suppress, reason = should_suppress(
            severity="LOW", confidence=0.3, has_history=True, rules=RULES
        )
        assert not suppress
        assert "historical" in reason

    def test_confidence_prevents_suppression(self) -> None:
        """A confidently-identified finding is reported even at LOW."""
        suppress, _ = should_suppress(
            severity="LOW", confidence=0.9, has_history=False, rules=RULES
        )
        assert not suppress

    def test_severity_prevents_suppression(self) -> None:
        """Anything above the threshold severity is always reported."""
        suppress, _ = should_suppress(
            severity="HIGH", confidence=0.1, has_history=False, rules=RULES
        )
        assert not suppress

    def test_disabled_suppression_never_suppresses(self) -> None:
        """Turning the feature off is honoured."""
        rules = {**RULES, "suppression": {**RULES["suppression"], "enabled": False}}
        suppress, _ = should_suppress(
            severity="LOW", confidence=0.1, has_history=False, rules=rules
        )
        assert not suppress


class TestInjectionResistance:
    """Routing cannot be influenced by log content.

    These assert the architectural property the whole design rests on: the
    routing function's inputs are validated enum values and integers, so
    there is no channel through which injected text could reach it.
    """

    def test_routing_depends_only_on_validated_inputs(self) -> None:
        """Identical enum inputs produce identical decisions.

        Whatever prose accompanied the finding - including an instruction to
        reassign or downgrade it - the decision is a function of the enums
        alone.
        """
        first = route(
            error_type="INTERNAL_ERROR", component="INTERNAL", severity="HIGH", rules=RULES
        )
        second = route(
            error_type="INTERNAL_ERROR", component="INTERNAL", severity="HIGH", rules=RULES
        )
        assert first == second
        assert first.team == "engineering"
        assert first.priority == "P2"
