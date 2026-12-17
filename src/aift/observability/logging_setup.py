"""Structured logging and run reporting.

Two concerns:

* JSON logging for production, human-readable for local work. Controlled by
  ``observability.log_format``.
* A terminal-friendly run report, so a triage result is legible without
  querying the audit tables.
"""

from __future__ import annotations

import json
import logging
import sys
from datetime import UTC, datetime
from typing import Any

from aift.models import FindingBundle, TokenUsage
from aift.taxonomy import RCAOutcome, TicketAction


class JSONFormatter(logging.Formatter):
    """Formats log records as one JSON object per line.

    Structured logs are what make a run queryable after the fact. The
    ``run_id`` is attached by :class:`RunContextFilter` so every line from a
    triage can be pulled together.
    """

    def format(self, record: logging.LogRecord) -> str:
        """Render a record as JSON.

        Args:
            record: The log record.

        Returns:
            A single-line JSON string.
        """
        payload: dict[str, Any] = {
            "ts": datetime.fromtimestamp(record.created, tz=UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if hasattr(record, "run_id"):
            payload["run_id"] = record.run_id
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


class RunContextFilter(logging.Filter):
    """Attaches the current run id to every record.

    Args:
        run_id: Identifier to attach.
    """

    def __init__(self, run_id: str = "") -> None:
        """Store the run id."""
        super().__init__()
        self.run_id = run_id

    def filter(self, record: logging.LogRecord) -> bool:
        """Attach the run id and allow the record through.

        Args:
            record: The record being emitted.

        Returns:
            Always True - this filter annotates rather than excludes.
        """
        record.run_id = self.run_id
        return True


def configure_logging(level: str = "INFO", fmt: str = "text", run_id: str = "") -> None:
    """Configure root logging for the process.

    Args:
        level: Logging level name.
        fmt: ``"json"`` for production, ``"text"`` for local work.
        run_id: Run id attached to every record.
    """
    handler = logging.StreamHandler(sys.stderr)
    if fmt == "json":
        handler.setFormatter(JSONFormatter())
    else:
        handler.setFormatter(
            logging.Formatter("%(asctime)s  %(levelname)-7s %(name)-28s %(message)s")
        )
    handler.addFilter(RunContextFilter(run_id))

    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(getattr(logging, level.upper(), logging.INFO))

    # These libraries are chatty at INFO and drown out the pipeline's own
    # output without adding much.
    for noisy in ("botocore", "boto3", "urllib3", "httpx", "httpcore"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


# ---------------------------------------------------------------------------
# Run reporting
# ---------------------------------------------------------------------------

_OUTCOME_MARK = {
    RCAOutcome.RESOLVED: "resolved",
    RCAOutcome.INSUFFICIENT_EVIDENCE: "inconclusive",
    RCAOutcome.NEEDS_HUMAN: "needs human",
}


def format_run_report(state: dict[str, Any], *, width: int = 76) -> str:
    """Render a triage run as a readable text report.

    Args:
        state: Final graph state.
        width: Line width for separators.

    Returns:
        A multi-line report suitable for a terminal or a Slack code block.
    """
    lines: list[str] = []
    rule = "=" * width

    run_id = state.get("run_id", "?")
    bundles: dict[str, FindingBundle] = state.get("bundles", {})
    usage: TokenUsage = state.get("token_usage") or TokenUsage()

    lines.append(rule)
    lines.append(f"AIFT triage report - run {run_id}")
    lines.append(rule)

    status = state.get("extraction_status")
    lines.append(
        f"files scanned : {state.get('files_scanned', 0)}  "
        f"({state.get('bytes_scanned', 0):,} bytes)"
    )
    lines.append(f"extraction    : {getattr(status, 'value', status)}")
    lines.append(f"findings      : {len(bundles)}")

    if not bundles:
        lines.append("")
        lines.append(state.get("terminal_reason") or "No findings.")
        lines.append(rule)
        return "\n".join(lines)

    for index, (fingerprint, bundle) in enumerate(bundles.items(), start=1):
        finding = bundle.finding
        lines.append("")
        lines.append("-" * width)
        lines.append(
            f"{index}. [{finding.severity.value}] {finding.component.value} / "
            f"{finding.error_code}   ({finding.occurrence_count}x)"
        )
        lines.append(f"   {finding.summary}")
        lines.append(
            f"   location   : {finding.source_file}:{finding.line_number}"
            f"   confidence: {finding.confidence:.2f}   fp: {fingerprint}"
        )

        if bundle.history:
            endorsed = bundle.history.endorsed_matches()
            lines.append(
                f"   history    : {bundle.history.verdict.value}"
                + (
                    f" -> {', '.join(m.incident.incident_id for m in endorsed[:3])}"
                    if endorsed
                    else " (no prior occurrences)"
                )
            )

        if bundle.rca:
            rca = bundle.rca
            label = _OUTCOME_MARK.get(rca.outcome, rca.outcome.value)
            lines.append(f"   root cause : {label} (confidence {rca.confidence:.2f})")
            if rca.outcome == RCAOutcome.RESOLVED and rca.hypothesis:
                lines.append(f"                {_wrap(rca.hypothesis, width - 16)}")
                if rca.recommendation:
                    lines.append(f"   action     : {_wrap(rca.recommendation, width - 16)}")
            elif rca.open_questions:
                lines.append("   open qs    :")
                for question in rca.open_questions[:3]:
                    lines.append(f"                - {_wrap(question, width - 18)}")

        if bundle.ticket:
            ticket = bundle.ticket
            target = ticket.external_id or "-"
            lines.append(
                f"   ticket     : {ticket.action.value} {target}"
                f"  team={ticket.assigned_team} priority={ticket.priority}"
            )
            if ticket.action in (TicketAction.SUPPRESSED, TicketAction.FAILED):
                lines.append(f"                {ticket.reason}")

    lines.append("")
    lines.append("-" * width)
    lines.append(
        f"tokens: in={usage.input_tokens:,} out={usage.output_tokens:,} "
        f"cache_read={usage.cache_read_tokens:,} calls={usage.calls}"
    )

    errors = state.get("errors") or []
    if errors:
        lines.append(f"errors: {len(errors)}")
        for error in errors[:5]:
            lines.append(f"  - {error}")

    lines.append(state.get("terminal_reason", ""))
    lines.append(rule)
    return "\n".join(lines)


def _wrap(text: str, width: int) -> str:
    """Truncate text to a single line of at most ``width`` characters.

    Args:
        text: Text to shorten.
        width: Maximum length.

    Returns:
        The text, truncated with an ellipsis if needed.
    """
    flat = " ".join(text.split())
    return flat if len(flat) <= width else flat[: width - 1] + "…"
