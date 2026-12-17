"""Ticketing: deterministic routing and the backends that file tickets.

:mod:`~aift.ticketing.routing` is pure logic - the rule table that decides
team, priority and suppression. It is the half of the prompt-injection defense
that actually matters: injected text can shape a ticket's prose but has no
path to its destination.

:mod:`~aift.ticketing.providers` wraps the external systems. The protocol is
deliberately narrow - create and comment only - because an agent that can edit
arbitrary tickets has a far larger blast radius than one that can only append.

Note:
    Re-exports are lazy (:pep:`562`) so :mod:`~aift.ticketing.routing` stays
    importable without the HTTP stack present.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # pragma: no cover - typing only
    from aift.ticketing.providers import (
        CreatedTicket,
        JiraTicketProvider,
        MemoryTicketProvider,
        ServiceNowTicketProvider,
        TicketProvider,
        TicketProviderError,
        get_ticket_provider,
    )
    from aift.ticketing.routing import (
        RoutingDecision,
        bump_priority,
        resolve_priority,
        resolve_team,
        route,
        should_suppress,
    )

_EXPORTS: dict[str, str] = {
    "CreatedTicket": "providers",
    "JiraTicketProvider": "providers",
    "MemoryTicketProvider": "providers",
    "ServiceNowTicketProvider": "providers",
    "TicketProvider": "providers",
    "TicketProviderError": "providers",
    "get_ticket_provider": "providers",
    "RoutingDecision": "routing",
    "bump_priority": "routing",
    "resolve_priority": "routing",
    "resolve_team": "routing",
    "route": "routing",
    "should_suppress": "routing",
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
    globals()[name] = value
    return value
