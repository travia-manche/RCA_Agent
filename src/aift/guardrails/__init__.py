"""Guardrails: the boundaries where untrusted input and model output are checked.

Four layers, positioned at boundaries rather than sprinkled through prompts:

1. **Input** (:mod:`~aift.guardrails.redaction`, :mod:`~aift.guardrails.injection`)
   Secrets and PII are stripped, and untrusted log content is scanned and
   delimited, before any model sees it.
2. **Output** (:mod:`~aift.guardrails.validation`)
   Enum coercion, confidence flooring, and citation verification against real
   records.
3. **Action** (:mod:`~aift.guardrails.limits`)
   Rate limits and a circuit breaker on the only irreversible operation -
   creating a ticket. Human approval gating lives in the graph itself.
4. **Observability** (:mod:`aift.observability`)
   Every decision above is recorded in the audit trail.

Note:
    Re-exports are resolved lazily via :pep:`562`. ``redaction``, ``injection``
    and ``limits`` are deliberately pure-stdlib so the core safety logic can be
    imported and tested in a bare interpreter; eagerly importing ``validation``
    here (which needs Pydantic) would take that property away from the whole
    package.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # pragma: no cover - import-time typing only
    from aift.guardrails.injection import (
        InjectionScan,
        sanitize_for_prompt,
        scan_for_injection,
        wrap_untrusted,
    )
    from aift.guardrails.limits import (
        RateLimitExceeded,
        RateLimitState,
        TicketRateLimiter,
    )
    from aift.guardrails.redaction import RedactionReport, redact, redact_text
    from aift.guardrails.validation import (
        ValidationReport,
        apply_confidence_floor,
        validate_finding,
        validate_findings,
        validate_rca,
        verify_citations,
    )

# Public name -> submodule providing it.
_EXPORTS: dict[str, str] = {
    "InjectionScan": "injection",
    "sanitize_for_prompt": "injection",
    "scan_for_injection": "injection",
    "wrap_untrusted": "injection",
    "RateLimitExceeded": "limits",
    "RateLimitState": "limits",
    "TicketRateLimiter": "limits",
    "RedactionReport": "redaction",
    "redact": "redaction",
    "redact_text": "redaction",
    "ValidationReport": "validation",
    "apply_confidence_floor": "validation",
    "validate_finding": "validation",
    "validate_findings": "validation",
    "validate_rca": "validation",
    "verify_citations": "validation",
}

__all__ = sorted(_EXPORTS)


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
    globals()[name] = value  # cache so subsequent lookups skip this path
    return value


def __dir__() -> list[str]:
    """List public attributes, including the lazily-resolved exports.

    Returns:
        Sorted attribute names.
    """
    return sorted(set(__all__) | set(globals()))
