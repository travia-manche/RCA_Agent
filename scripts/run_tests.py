#!/usr/bin/env python3
"""Minimal stdlib test runner for environments without pytest.

``pytest`` is the real test suite (``pip install -e '.[dev]' && pytest``). This
runner exists so the dependency-free subset of the suite can still be executed
in a bare interpreter - useful in sandboxes, minimal CI images, and during
early development before the environment is provisioned.

It supports the small slice of pytest used by this project: plain ``test_*``
functions, ``Test*`` classes with ``test_*`` methods, and bare ``assert``.
Fixtures, parametrisation and plugins are not supported; tests needing those
should be run under real pytest.

Usage::

    python scripts/run_tests.py                 # all importable test modules
    python scripts/run_tests.py test_prefilter  # one module
"""

from __future__ import annotations

import importlib.util
import sys
import traceback
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
TESTS_DIR = REPO_ROOT / "tests"
sys.path.insert(0, str(REPO_ROOT / "src"))


class Result:
    """Tally of test outcomes across a run."""

    def __init__(self) -> None:
        """Start with empty counters."""
        self.passed = 0
        self.failed: list[tuple[str, str]] = []
        self.skipped: list[tuple[str, str]] = []

    @property
    def total(self) -> int:
        """Total tests attempted.

        Returns:
            Passed plus failed. Skipped modules are counted separately because
            a skip means "could not run", not "ran and succeeded".
        """
        return self.passed + len(self.failed)


def _load_module(path: Path) -> Any:
    """Import a test module from its file path.

    Args:
        path: Path to a ``test_*.py`` file.

    Returns:
        The imported module.

    Raises:
        ImportError: If the spec cannot be created.
    """
    name = path.stem
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    # Register before exec so dataclasses and enums defined in the module can
    # resolve their own __module__ during class creation.
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _run_callable(label: str, func: Any, result: Result) -> None:
    """Execute one test callable and record the outcome.

    Args:
        label: Display name, ``module.Class.method`` or ``module.function``.
        func: The zero-argument callable to invoke.
        result: Tally to update.
    """
    try:
        func()
    except AssertionError as exc:
        tb = traceback.extract_tb(sys.exc_info()[2])
        frame = tb[-1]
        detail = f"{exc or 'assertion failed'} ({frame.filename.split('/')[-1]}:{frame.lineno})"
        if frame.line:
            detail += f"\n           {frame.line.strip()}"
        result.failed.append((label, detail))
        print(f"  FAIL  {label}")
    except Exception as exc:  # noqa: BLE001 - report any error as a failure
        result.failed.append((label, f"{type(exc).__name__}: {exc}"))
        print(f"  ERROR {label}")
    else:
        result.passed += 1
        print(f"  ok    {label}")


def run_module(path: Path, result: Result) -> None:
    """Run every test in one module.

    Args:
        path: Path to the test module.
        result: Tally to update.
    """
    print(f"\n{path.name}")
    try:
        module = _load_module(path)
    except Exception as exc:  # noqa: BLE001
        # Most commonly a missing third-party dependency. Skipping keeps the
        # dependency-free subset runnable rather than aborting the whole run.
        result.skipped.append((path.name, f"{type(exc).__name__}: {exc}"))
        print(f"  SKIP  (import failed: {type(exc).__name__}: {exc})")
        return

    for attr_name in sorted(vars(module)):
        attr = getattr(module, attr_name)

        if attr_name.startswith("test_") and callable(attr):
            _run_callable(f"{attr_name}", attr, result)

        elif attr_name.startswith("Test") and isinstance(attr, type):
            instance = attr()
            for method_name in sorted(dir(instance)):
                if not method_name.startswith("test_"):
                    continue
                _run_callable(f"{attr_name}.{method_name}", getattr(instance, method_name), result)


def main(argv: list[str]) -> int:
    """Entry point.

    Args:
        argv: Command-line arguments; an optional module-name filter.

    Returns:
        Exit code: 0 when every executed test passed, 1 otherwise.
    """
    selector = argv[1] if len(argv) > 1 else None
    paths = sorted(TESTS_DIR.glob("test_*.py"))
    if selector:
        paths = [p for p in paths if selector in p.stem]
    if not paths:
        print(f"No test modules match {selector!r}")
        return 1

    result = Result()
    for path in paths:
        run_module(path, result)

    print("\n" + "=" * 68)
    print(f"passed {result.passed}/{result.total}", end="")
    if result.skipped:
        print(f"   skipped modules: {len(result.skipped)}", end="")
    print()

    for name, detail in result.failed:
        print(f"\nFAILED {name}\n       {detail}")
    for name, reason in result.skipped:
        print(f"\nSKIPPED {name}\n        {reason}")

    return 1 if result.failed else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
