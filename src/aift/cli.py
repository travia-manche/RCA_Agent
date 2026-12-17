"""Command-line interface.

::

    aift triage RUN_ID                   Run the full pipeline
    aift approve RUN_ID --all            Approve pending findings and resume
    aift init-db                         Print the schema DDL
    aift index                           Build the retrieval indexes
    aift backfill-fingerprints           Populate incident fingerprints
    aift config                          Show effective configuration

``triage`` is the main entry point. ``--local-logs`` and ``--in-memory`` let
the whole pipeline run with no AWS account and no database, which is how the
evaluation harness and local development work.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

from aift.config import get_settings
from aift.observability import configure_logging, format_run_report

logger = logging.getLogger("aift.cli")


def _add_common_arguments(parser: argparse.ArgumentParser) -> None:
    """Add arguments shared by several subcommands.

    Args:
        parser: The subparser to extend.
    """
    parser.add_argument(
        "--local-logs",
        type=Path,
        metavar="DIR",
        help="Read logs from a local directory instead of S3.",
    )
    parser.add_argument(
        "--in-memory",
        action="store_true",
        help="Use in-memory storage instead of MySQL.",
    )
    parser.add_argument(
        "--seed-incidents",
        type=Path,
        metavar="FILE",
        help="JSON file of incidents to preload when using --in-memory.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run everything but do not file tickets.",
    )
    parser.add_argument(
        "--no-approval",
        action="store_true",
        help="Disable the human-approval gate (auto-file every ticket).",
    )
    parser.add_argument(
        "--log-level",
        default=None,
        help="Override the configured log level.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit the final state as JSON instead of a text report.",
    )


def _apply_overrides(settings: Any, args: argparse.Namespace) -> Any:
    """Apply CLI flags on top of loaded settings.

    Args:
        settings: Loaded settings.
        args: Parsed arguments.

    Returns:
        A modified copy. Pydantic models are copied rather than mutated so a
        cached global is not altered for the rest of the process.
    """
    safety = settings.safety.model_copy(
        update={
            "dry_run": args.dry_run or settings.safety.dry_run,
            "require_human_approval": (
                False if args.no_approval else settings.safety.require_human_approval
            ),
        }
    )
    return settings.model_copy(update={"safety": safety})


def command_triage(args: argparse.Namespace) -> int:
    """Run the triage pipeline for one run id.

    Args:
        args: Parsed arguments.

    Returns:
        Process exit code: 0 on success, 2 when the run stopped for human
        approval, 1 on error.
    """
    from aift.graph.builder import thread_config
    from aift.state import new_state
    from aift.wiring import build_pipeline

    settings = _apply_overrides(get_settings(), args)
    configure_logging(
        level=args.log_level or settings.observability.log_level,
        fmt=settings.observability.log_format,
        run_id=args.run_id,
    )

    prefix = args.prefix or settings.s3.prefix_template.format(run_id=args.run_id)

    pipeline = build_pipeline(
        settings,
        local_log_root=args.local_logs,
        in_memory_storage=args.in_memory,
        seed_incidents=args.seed_incidents,
    )

    if pipeline.graph is None:
        logger.error("The graph could not be built; is langgraph installed?")
        return 1

    state = new_state(args.run_id, prefix, trigger_source=args.trigger)
    config = thread_config(args.run_id)

    try:
        final = pipeline.graph.invoke(state, config=config)
    except Exception:  # noqa: BLE001 - top-level handler
        logger.exception("Triage failed for run %s", args.run_id)
        return 1

    # An interrupt leaves pending approvals in state and files nothing.
    pending = final.get("pending_approval") or []
    if pending and settings.safety.require_human_approval:
        print(format_run_report(final))
        print()
        print(f"{len(pending)} finding(s) await human approval.")
        print(f"Review, then run:  aift approve {args.run_id} --all")
        return 2

    if args.json:
        print(json.dumps(_serialisable(final), indent=2, default=str))
    else:
        print(format_run_report(final))
    return 0


def command_approve(args: argparse.Namespace) -> int:
    """Approve pending findings and resume a paused run.

    Args:
        args: Parsed arguments.

    Returns:
        Process exit code.
    """
    from aift.graph.builder import thread_config
    from aift.wiring import build_pipeline

    settings = _apply_overrides(get_settings(), args)
    configure_logging(
        level=args.log_level or settings.observability.log_level,
        fmt=settings.observability.log_format,
        run_id=args.run_id,
    )

    pipeline = build_pipeline(
        settings,
        local_log_root=args.local_logs,
        in_memory_storage=args.in_memory,
        seed_incidents=args.seed_incidents,
    )
    if pipeline.graph is None:
        logger.error("The graph could not be built; is langgraph installed?")
        return 1

    config = thread_config(args.run_id)

    try:
        snapshot = pipeline.graph.get_state(config)
    except Exception as exc:  # noqa: BLE001
        logger.error("Could not load checkpoint for run %s: %s", args.run_id, exc)
        return 1

    if not snapshot or not snapshot.values:
        logger.error("No checkpoint found for run %s.", args.run_id)
        return 1

    pending: list[str] = snapshot.values.get("pending_approval") or []
    if not pending:
        logger.info("Run %s has no pending approvals.", args.run_id)
        return 0

    if args.all:
        approvals = {fingerprint: True for fingerprint in pending}
    elif args.reject_all:
        approvals = {fingerprint: False for fingerprint in pending}
    elif args.approve:
        approvals = {fingerprint: fingerprint in set(args.approve) for fingerprint in pending}
    else:
        print(f"{len(pending)} finding(s) await approval in run {args.run_id}:")
        for fingerprint in pending:
            bundle = snapshot.values.get("bundles", {}).get(fingerprint)
            if bundle is not None:
                finding = bundle.finding
                print(
                    f"  {fingerprint}  [{finding.severity.value}] "
                    f"{finding.component.value}/{finding.error_code} - {finding.summary}"
                )
        print("\nPass --all, --reject-all, or --approve FINGERPRINT [...]")
        return 0

    # Writing approvals into state and resuming with None continues from the
    # interrupt rather than restarting the graph.
    pipeline.graph.update_state(config, {"approvals": approvals})

    try:
        final = pipeline.graph.invoke(None, config=config)
    except Exception:  # noqa: BLE001
        logger.exception("Resuming run %s failed", args.run_id)
        return 1

    print(format_run_report(final))
    return 0


def command_init_db(args: argparse.Namespace) -> int:
    """Print the schema DDL.

    Printing rather than executing is deliberate: applying DDL to a
    production incident table should go through whatever migration process
    the team already trusts, not through this tool.

    Args:
        args: Parsed arguments.

    Returns:
        Process exit code.
    """
    from aift.storage import read_schema

    print(read_schema())
    return 0


def command_index(args: argparse.Namespace) -> int:
    """Build the retrieval indexes and report their size.

    Args:
        args: Parsed arguments.

    Returns:
        Process exit code.
    """
    from aift.wiring import build_pipeline

    settings = get_settings()
    configure_logging(
        level=args.log_level or settings.observability.log_level,
        fmt="text",
    )

    pipeline = build_pipeline(
        settings,
        in_memory_storage=args.in_memory,
        seed_incidents=args.seed_incidents,
        build_graph_app=False,
    )

    print(f"incident index : {len(pipeline.incident_index)} incidents")
    print(f"knowledge index: {len(pipeline.knowledge_index)} chunks")
    return 0


def command_backfill(args: argparse.Namespace) -> int:
    """Populate the ``fingerprint`` column on existing incidents.

    Existing incident rows predate this system and have no fingerprint, so
    Agent 2's cheapest and most reliable match tier cannot fire for them.
    This backfills it from the stored error description.

    Args:
        args: Parsed arguments.

    Returns:
        Process exit code.
    """
    from aift.ingestion.prefilter import fingerprint as compute_fingerprint
    from aift.ingestion.prefilter import normalize_for_fingerprint
    from aift.storage import create_engine_from_settings

    settings = get_settings()
    configure_logging(level=args.log_level or "INFO", fmt="text")

    try:
        from sqlalchemy import text

        engine = create_engine_from_settings(settings)
    except Exception as exc:  # noqa: BLE001
        logger.error("Could not connect to the database: %s", exc)
        return 1

    updated = 0
    with engine.begin() as conn:
        rows = conn.execute(
            text(
                "SELECT incident_id, error_code, error_description FROM incidents "
                "WHERE fingerprint IS NULL OR fingerprint = ''"
            )
        ).fetchall()

        for row in rows:
            data = dict(row._mapping)
            source = f"{data.get('error_code') or ''} {data.get('error_description') or ''}"
            value = compute_fingerprint(normalize_for_fingerprint(source))
            conn.execute(
                text("UPDATE incidents SET fingerprint = :fp WHERE incident_id = :iid"),
                {"fp": value, "iid": data["incident_id"]},
            )
            updated += 1

    print(f"Backfilled fingerprints for {updated} incident(s).")
    return 0


def command_config(args: argparse.Namespace) -> int:
    """Print the effective configuration with secrets masked.

    Args:
        args: Parsed arguments.

    Returns:
        Process exit code.
    """
    settings = get_settings()
    # Pydantic's SecretStr already renders as "**********" in model_dump,
    # so secrets cannot leak through this command.
    print(json.dumps(settings.model_dump(mode="json"), indent=2, default=str))
    return 0


def _serialisable(state: dict[str, Any]) -> dict[str, Any]:
    """Convert final graph state into JSON-friendly values.

    Args:
        state: Final state.

    Returns:
        A dict safe to pass to ``json.dumps``.
    """
    output: dict[str, Any] = {}
    for key, value in state.items():
        if key == "bundles":
            output[key] = {
                fingerprint: bundle.model_dump(mode="json")
                for fingerprint, bundle in value.items()
            }
        elif hasattr(value, "model_dump"):
            output[key] = value.model_dump(mode="json")
        elif isinstance(value, list) and value and hasattr(value[0], "model_dump"):
            output[key] = [item.model_dump(mode="json") for item in value]
        else:
            output[key] = value
    return output


def build_parser() -> argparse.ArgumentParser:
    """Construct the argument parser.

    Returns:
        The configured parser.
    """
    parser = argparse.ArgumentParser(
        prog="aift",
        description="AI Failure Triage System - multi-agent log triage and RCA.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    triage = subparsers.add_parser("triage", help="Run the triage pipeline.")
    triage.add_argument("run_id", help="Pipeline run identifier.")
    triage.add_argument("--prefix", help="Override the S3 prefix for this run's logs.")
    triage.add_argument(
        "--trigger",
        default="manual",
        choices=["manual", "s3_event", "schedule"],
        help="How this run was triggered.",
    )
    _add_common_arguments(triage)
    triage.set_defaults(func=command_triage)

    approve = subparsers.add_parser("approve", help="Approve pending findings and resume.")
    approve.add_argument("run_id", help="Pipeline run identifier.")
    approve.add_argument("--all", action="store_true", help="Approve everything pending.")
    approve.add_argument("--reject-all", action="store_true", help="Reject everything pending.")
    approve.add_argument("--approve", nargs="+", metavar="FP", help="Approve these fingerprints.")
    _add_common_arguments(approve)
    approve.set_defaults(func=command_approve)

    init_db = subparsers.add_parser("init-db", help="Print the schema DDL.")
    init_db.add_argument("--log-level", default=None)
    init_db.set_defaults(func=command_init_db)

    index = subparsers.add_parser("index", help="Build the retrieval indexes.")
    index.add_argument("--in-memory", action="store_true")
    index.add_argument("--seed-incidents", type=Path)
    index.add_argument("--log-level", default=None)
    index.set_defaults(func=command_index)

    backfill = subparsers.add_parser(
        "backfill-fingerprints", help="Populate fingerprints on existing incidents."
    )
    backfill.add_argument("--log-level", default=None)
    backfill.set_defaults(func=command_backfill)

    config = subparsers.add_parser("config", help="Show effective configuration.")
    config.add_argument("--log-level", default=None)
    config.set_defaults(func=command_config)

    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point.

    Args:
        argv: Arguments, defaulting to ``sys.argv[1:]``.

    Returns:
        Process exit code.
    """
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
