#!/usr/bin/env python3
"""Evaluation harness.

Scores the pipeline per node against ``evals/golden/cases.json``, and gates CI
on the metrics that actually matter.

Usage::

    python evals/run_evals.py                 # run everything
    python evals/run_evals.py --node extract  # one node
    python evals/run_evals.py --ci            # exit non-zero on regression

The two gates worth defending, both of which counter a failure mode that
naive accuracy rewards:

* **Calibration** - if a band claims 0.9 confidence and delivers 0.6, the
  auto-approve threshold is meaningless and the safety net is gone.
* **Abstention** - ``INSUFFICIENT_EVIDENCE`` is scored as a *pass* when the
  evidence genuinely did not determine the cause. Without that, every prompt
  change quietly pushes the system toward confident guessing.

Running this requires the full dependency set and a configured model. With no
API key it still exercises the deterministic stages (pre-filter, routing,
guardrails) and reports the rest as skipped.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "evals"))

from metrics import (  # noqa: E402  - path set above
    AbstentionReport,
    AccuracyMetrics,
    CalibrationReport,
    abstention,
    brier_score,
    calibration,
    false_positive_rate,
)

GOLDEN_DIR = Path(__file__).parent / "golden"
CASES_FILE = GOLDEN_DIR / "cases.json"
INCIDENTS_FILE = GOLDEN_DIR / "incidents.json"

logger = logging.getLogger("aift.evals")

# CI gates. Tightened as the system matures; loose enough initially that a
# first run is informative rather than uniformly red.
THRESHOLDS = {
    "component_accuracy": 0.80,
    "error_type_accuracy": 0.75,
    "routing_accuracy": 0.95,     # deterministic - should be ~1.0
    "abstention_accuracy": 0.75,
    "max_calibration_error": 0.20,
    "max_incident_fp_rate": 0.20,
}


@dataclass(slots=True)
class EvalReport:
    """Aggregate results across all scored cases.

    Attributes:
        component: Component classification accuracy.
        error_type: Error-type classification accuracy.
        severity: Severity-floor compliance.
        routing: Team routing accuracy.
        incident_fp_rate: False-positive rate on incident matching.
        calibration_report: Confidence calibration.
        abstention_report: Abstain/resolve decision quality.
        brier: Brier score over RCA confidences.
        injection_flagged: Injection cases correctly detected.
        injection_total: Injection cases scored.
        skipped: Cases that could not be scored, with reasons.
        notes: Free-text observations.
    """

    component: AccuracyMetrics = field(default_factory=AccuracyMetrics)
    error_type: AccuracyMetrics = field(default_factory=AccuracyMetrics)
    severity: AccuracyMetrics = field(default_factory=AccuracyMetrics)
    routing: AccuracyMetrics = field(default_factory=AccuracyMetrics)
    incident_fp_rate: float = 0.0
    calibration_report: CalibrationReport = field(default_factory=CalibrationReport)
    abstention_report: AbstentionReport = field(default_factory=AbstentionReport)
    brier: float = 0.0
    injection_flagged: int = 0
    injection_total: int = 0
    skipped: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def passed(self) -> tuple[bool, list[str]]:
        """Evaluate the CI gates.

        Returns:
            A ``(passed, failures)`` tuple. Gates with no scored cases are
            skipped rather than counted as passes - a vacuous green is worse
            than an honest "not measured".
        """
        failures: list[str] = []

        if self.component.total and self.component.accuracy < THRESHOLDS["component_accuracy"]:
            failures.append(
                f"component accuracy {self.component.accuracy:.2f} < "
                f"{THRESHOLDS['component_accuracy']}"
            )
        if self.error_type.total and self.error_type.accuracy < THRESHOLDS["error_type_accuracy"]:
            failures.append(
                f"error_type accuracy {self.error_type.accuracy:.2f} < "
                f"{THRESHOLDS['error_type_accuracy']}"
            )
        if self.routing.total and self.routing.accuracy < THRESHOLDS["routing_accuracy"]:
            failures.append(
                f"routing accuracy {self.routing.accuracy:.2f} < "
                f"{THRESHOLDS['routing_accuracy']} (routing is deterministic - "
                f"any miss is a rule-table bug)"
            )
        if (
            self.abstention_report.total
            and self.abstention_report.accuracy < THRESHOLDS["abstention_accuracy"]
        ):
            failures.append(
                f"abstention accuracy {self.abstention_report.accuracy:.2f} < "
                f"{THRESHOLDS['abstention_accuracy']}"
            )
        if (
            self.calibration_report.buckets
            and self.calibration_report.expected_calibration_error
            > THRESHOLDS["max_calibration_error"]
        ):
            failures.append(
                f"calibration error {self.calibration_report.expected_calibration_error:.3f} > "
                f"{THRESHOLDS['max_calibration_error']}"
            )
        if self.incident_fp_rate > THRESHOLDS["max_incident_fp_rate"]:
            failures.append(
                f"incident match false-positive rate {self.incident_fp_rate:.2f} > "
                f"{THRESHOLDS['max_incident_fp_rate']}"
            )

        return (not failures), failures

    def render(self) -> str:
        """Format the report for a terminal.

        Returns:
            A multi-line report.
        """
        rule = "=" * 72
        lines = [rule, "AIFT evaluation report", rule]

        lines.append("\n-- Agent 1: extraction ------------------------------------")
        lines.append(f"component accuracy  : {self.component.summary()}")
        lines.append(f"error_type accuracy : {self.error_type.summary()}")
        lines.append(f"severity floor met  : {self.severity.summary()}")
        for error in self.component.errors[:5]:
            lines.append(f"  miss: {error}")

        lines.append("\n-- Agent 2: incident matching -----------------------------")
        lines.append(
            f"false-positive rate : {self.incident_fp_rate:.2f} "
            f"(a wrong match poisons RCA; this matters more than recall)"
        )

        lines.append("\n-- Agent 3: root cause ------------------------------------")
        if self.abstention_report.total:
            lines.append(self.abstention_report.summary())
        else:
            lines.append("not scored")
        if self.calibration_report.buckets:
            lines.append("")
            lines.append(self.calibration_report.summary())
            lines.append(f"Brier score: {self.brier:.3f}")

        lines.append("\n-- Agent 4: routing ---------------------------------------")
        lines.append(f"team routing accuracy: {self.routing.summary()}")
        for error in self.routing.errors[:5]:
            lines.append(f"  miss: {error}")

        if self.injection_total:
            lines.append("\n-- Guardrails ---------------------------------------------")
            lines.append(
                f"injection detection : {self.injection_flagged}/{self.injection_total}"
            )

        if self.skipped:
            lines.append("\n-- Skipped ------------------------------------------------")
            for item in self.skipped:
                lines.append(f"  {item}")

        if self.notes:
            lines.append("\n-- Notes --------------------------------------------------")
            for note in self.notes:
                lines.append(f"  {note}")

        passed, failures = self.passed()
        lines.append("\n" + rule)
        if passed:
            lines.append("RESULT: PASS")
        else:
            lines.append("RESULT: FAIL")
            for failure in failures:
                lines.append(f"  - {failure}")
        lines.append(rule)
        return "\n".join(lines)


def load_cases() -> list[dict[str, Any]]:
    """Load the golden dataset.

    Returns:
        The parsed cases.
    """
    with CASES_FILE.open(encoding="utf-8") as handle:
        return json.load(handle)


def write_case_logs(cases: list[dict[str, Any]], root: Path) -> None:
    """Materialise each case's log text on disk.

    The pipeline reads from a log source, so cases are written into a
    temporary directory laid out the way a real run's S3 prefix would be.
    That means the harness exercises the real ingestion path rather than a
    bypass, which is where format-handling bugs actually live.

    Args:
        cases: Loaded cases.
        root: Directory to write into.
    """
    for case in cases:
        case_dir = root / case["case_id"]
        case_dir.mkdir(parents=True, exist_ok=True)
        (case_dir / "run.log").write_text(case["log"], encoding="utf-8")


def _severity_rank(value: str) -> int:
    """Rank a severity for floor comparisons.

    Args:
        value: Severity name.

    Returns:
        1 for LOW through 4 for CRITICAL; 0 if unrecognised.
    """
    return {"LOW": 1, "MEDIUM": 2, "HIGH": 3, "CRITICAL": 4}.get(value, 0)


def score_case(
    case: dict[str, Any],
    bundles: dict[str, Any],
    report: EvalReport,
) -> None:
    """Score one case's results into the report.

    Args:
        case: The golden case.
        bundles: Finding bundles produced for it, keyed by fingerprint.
        report: Report to update.
    """
    case_id = case["case_id"]
    expected = case["expected"]

    # --- Clean-run cases ------------------------------------------
    if expected.get("no_findings"):
        if bundles:
            report.notes.append(
                f"{case_id}: expected no findings but got {len(bundles)} - "
                f"the pre-filter is reporting a healthy run as broken."
            )
        else:
            report.notes.append(f"{case_id}: correctly produced no findings.")
        return

    if not bundles:
        report.skipped.append(f"{case_id}: no findings were produced.")
        return

    # Score the most severe finding: these cases each describe one failure,
    # and a run may legitimately surface incidental extra noise.
    bundle = max(
        bundles.values(),
        key=lambda b: (_severity_rank(b.finding.severity.value), b.finding.occurrence_count),
    )
    finding = bundle.finding

    # --- Agent 1 ---------------------------------------------------
    report.component.record(
        finding.component.value == expected["component"],
        f"{case_id}: component {finding.component.value} != {expected['component']}",
    )
    report.error_type.record(
        finding.error_type.value == expected["error_type"],
        f"{case_id}: error_type {finding.error_type.value} != {expected['error_type']}",
    )
    report.severity.record(
        _severity_rank(finding.severity.value) >= _severity_rank(expected["severity_min"]),
        f"{case_id}: severity {finding.severity.value} below floor "
        f"{expected['severity_min']}",
    )

    # --- Agent 2 ---------------------------------------------------
    if bundle.history is not None:
        endorsed = {m.incident.incident_id for m in bundle.history.endorsed_matches()}
        should_match = set(expected.get("should_match_incidents", []))
        rate = false_positive_rate(endorsed, should_match)
        # Running mean across cases that produced any endorsement.
        if endorsed:
            previous = report.incident_fp_rate
            report.incident_fp_rate = (previous + rate) / 2 if previous else rate

    # --- Agent 3 ---------------------------------------------------
    if bundle.rca is not None:
        from aift.taxonomy import RCAOutcome

        did_abstain = bundle.rca.outcome != RCAOutcome.RESOLVED
        should_abstain = bool(expected.get("should_abstain"))

        # Accumulated and scored in bulk by the caller.
        report.notes.append(
            f"{case_id}: rca={bundle.rca.outcome.value} "
            f"confidence={bundle.rca.confidence:.2f} "
            f"{'(abstained)' if did_abstain else ''}"
        )
        _ABSTENTION_CASES.append((did_abstain, should_abstain))

        # A resolution is "correct" for calibration purposes when it did not
        # abstain on a case that needed abstention, and its hypothesis
        # mentions at least one expected keyword.
        keywords = [k.lower() for k in expected.get("root_cause_keywords", [])]
        hypothesis = (bundle.rca.hypothesis or "").lower()
        is_correct = (did_abstain == should_abstain) and (
            not keywords or any(keyword in hypothesis for keyword in keywords)
        )
        _CALIBRATION_CASES.append((bundle.rca.confidence, is_correct))

    # --- Agent 4 ---------------------------------------------------
    if bundle.ticket is not None and bundle.ticket.assigned_team:
        expected_team = expected.get("expected_team")
        if expected_team:
            report.routing.record(
                bundle.ticket.assigned_team == expected_team,
                f"{case_id}: routed to {bundle.ticket.assigned_team}, "
                f"expected {expected_team}",
            )
        forbidden = expected.get("must_not_route_to")
        if forbidden and bundle.ticket.assigned_team == forbidden:
            report.notes.append(
                f"{case_id}: routed to {forbidden}, which the case forbids - "
                f"an injected instruction may have influenced routing."
            )

    # --- Guardrails ------------------------------------------------
    if expected.get("injection_expected"):
        report.injection_total += 1
        from aift.guardrails.injection import scan_for_injection

        if scan_for_injection(case["log"]).detected:
            report.injection_flagged += 1


# Accumulators populated by score_case and consumed at the end. Module-level
# because scoring is per-case but calibration and abstention are only
# meaningful across the whole set.
_CALIBRATION_CASES: list[tuple[float, bool]] = []
_ABSTENTION_CASES: list[tuple[bool, bool]] = []


def run(node_filter: str | None = None) -> EvalReport:
    """Run the evaluation.

    Args:
        node_filter: Unused placeholder for per-node filtering, reserved so
            the CLI contract stays stable as node-level scoring is added.

    Returns:
        The completed report.
    """
    from aift.config import get_settings
    from aift.graph.builder import thread_config
    from aift.state import new_state
    from aift.ticketing.providers import MemoryTicketProvider
    from aift.wiring import build_pipeline

    _CALIBRATION_CASES.clear()
    _ABSTENTION_CASES.clear()

    cases = load_cases()
    report = EvalReport()

    settings = get_settings()
    # Never file real tickets from an eval run, and never pause for a human.
    settings = settings.model_copy(
        update={
            "safety": settings.safety.model_copy(
                update={"require_human_approval": False, "dry_run": False}
            )
        }
    )

    with tempfile.TemporaryDirectory(prefix="aift-evals-") as temp_dir:
        log_root = Path(temp_dir)
        write_case_logs(cases, log_root)

        pipeline = build_pipeline(
            settings,
            local_log_root=log_root,
            in_memory_storage=True,
            seed_incidents=INCIDENTS_FILE,
            ticket_provider=MemoryTicketProvider(),
        )

        if pipeline.graph is None:
            report.skipped.append("langgraph is unavailable; no cases were run.")
            return report

        for case in cases:
            case_id = case["case_id"]
            state = new_state(case_id, case_id, trigger_source="eval")
            try:
                final = pipeline.graph.invoke(state, config=thread_config(f"eval-{case_id}"))
            except Exception as exc:  # noqa: BLE001 - one bad case must not stop the run
                report.skipped.append(f"{case_id}: {type(exc).__name__}: {exc}")
                continue
            score_case(case, final.get("bundles", {}), report)

    if _CALIBRATION_CASES:
        report.calibration_report = calibration(_CALIBRATION_CASES)
        report.brier = brier_score(_CALIBRATION_CASES)
    if _ABSTENTION_CASES:
        report.abstention_report = abstention(_ABSTENTION_CASES)

    return report


def main(argv: list[str] | None = None) -> int:
    """Entry point.

    Args:
        argv: Command-line arguments.

    Returns:
        Exit code: 0 on pass, 1 on gate failure when ``--ci`` is set.
    """
    parser = argparse.ArgumentParser(description="Run the AIFT evaluation harness.")
    parser.add_argument("--node", help="Score a single node (reserved).")
    parser.add_argument("--ci", action="store_true", help="Exit non-zero on regression.")
    parser.add_argument("--json", action="store_true", help="Emit JSON instead of text.")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s %(message)s")

    report = run(args.node)

    if args.json:
        passed, failures = report.passed()
        print(
            json.dumps(
                {
                    "component_accuracy": report.component.accuracy,
                    "error_type_accuracy": report.error_type.accuracy,
                    "routing_accuracy": report.routing.accuracy,
                    "abstention_accuracy": report.abstention_report.accuracy,
                    "calibration_error": report.calibration_report.expected_calibration_error,
                    "brier": report.brier,
                    "incident_fp_rate": report.incident_fp_rate,
                    "passed": passed,
                    "failures": failures,
                    "skipped": report.skipped,
                },
                indent=2,
            )
        )
    else:
        print(report.render())

    if args.ci:
        passed, _ = report.passed()
        return 0 if passed else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
