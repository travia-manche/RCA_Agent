#!/usr/bin/env python3
"""Developer harness for running the stdlib-only modules without dependencies.

This project's third-party stack (pydantic, langgraph, anthropic) is required
to run the pipeline, but a deliberate subset of modules is pure stdlib so the
core algorithms stay testable in a bare interpreter:

* ``aift.guardrails.redaction``   - secret/PII patterns, Luhn, entropy
* ``aift.guardrails.injection``   - prompt-injection detection
* ``aift.guardrails.limits``      - rate limiting / circuit breaker
* ``aift.ingestion.prefilter``    - error detection, normalisation, fingerprints
* ``aift.rag.bm25``               - sparse retrieval scoring
* ``aift.ticketing.routing``      - routing and priority rules

Usage::

    python scripts/devcheck.py              # run every self-check
    python scripts/devcheck.py redaction    # run one

This is a convenience for local work; ``pytest`` is the real test suite.
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

# Make ``src`` importable without installing the package.
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

# Modules that import cleanly with no third-party packages present. Importing
# them by dotted path (rather than by file) registers them in sys.modules,
# which dataclasses and enums require.
STDLIB_ONLY_MODULES = [
    "aift.guardrails.redaction",
    "aift.guardrails.injection",
    "aift.guardrails.limits",
    "aift.ingestion.prefilter",
    "aift.rag.bm25",
    "aift.ticketing.routing",
]


def load(dotted: str):
    """Import a module by dotted path.

    Args:
        dotted: Fully qualified module name.

    Returns:
        The imported module object.
    """
    return importlib.import_module(dotted)


def check_imports() -> list[str]:
    """Import every stdlib-only module and report failures.

    Returns:
        A list of failure descriptions; empty when all imports succeed.
    """
    failures: list[str] = []
    for name in STDLIB_ONLY_MODULES:
        try:
            load(name)
            print(f"  ok    {name}")
        except Exception as exc:  # noqa: BLE001 - diagnostic harness
            failures.append(f"{name}: {exc}")
            print(f"  FAIL  {name}: {exc}")
    return failures


def main(argv: list[str]) -> int:
    """Entry point.

    Args:
        argv: Command-line arguments; an optional module-name filter.

    Returns:
        Process exit code: 0 on success, 1 if any import failed.
    """
    selector = argv[1] if len(argv) > 1 else None
    targets = (
        [m for m in STDLIB_ONLY_MODULES if selector in m] if selector else STDLIB_ONLY_MODULES
    )
    if not targets:
        print(f"No stdlib-only module matches {selector!r}")
        return 1

    print("Importing stdlib-only modules:")
    failures: list[str] = []
    for name in targets:
        try:
            load(name)
            print(f"  ok    {name}")
        except Exception as exc:  # noqa: BLE001
            failures.append(f"{name}: {exc}")
            print(f"  FAIL  {name}: {exc}")

    if failures:
        print(f"\n{len(failures)} import failure(s).")
        return 1
    print(f"\nAll {len(targets)} module(s) imported cleanly.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
