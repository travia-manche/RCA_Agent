"""Rate limiting and circuit breaking for irreversible actions.

Creating a ticket is the only thing this system does that cannot be undone, so
it is the only thing that gets a hard throttle. The failure mode being guarded
against is specific: something goes wrong at 2am - a malformed log format, a
dedupe key collision, a retry storm - and the pipeline files four hundred
tickets before anyone notices.

The guarantee wanted here is "fail loudly and small", not "degrade gracefully".
When a limit trips, ticket creation stops and the run records why.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass


class RateLimitExceeded(RuntimeError):
    """Raised when an action would exceed a configured limit."""


@dataclass(slots=True)
class RateLimitState:
    """Snapshot of a limiter's current state, for logging and tests."""

    used_this_run: int
    used_this_hour: int
    max_per_run: int
    max_per_hour: int
    circuit_open: bool

    def remaining_this_run(self) -> int:
        """How many more actions this run may perform.

        Returns:
            Non-negative count of remaining actions.
        """
        return max(0, self.max_per_run - self.used_this_run)


class TicketRateLimiter:
    """Enforces per-run and per-hour ticket creation caps.

    The per-hour window is a sliding one, tracked as a deque of timestamps, so
    a burst at the end of one clock hour plus a burst at the start of the next
    still trips the limit. A fixed-window counter would let through nearly
    double the configured rate at the boundary.

    Thread-safe: parallel per-finding branches may call this concurrently.

    Args:
        max_per_run: Cap for a single triage run.
        max_per_hour: Cap across all runs in any rolling 60-minute window.
        clock: Monotonic time source, injectable for tests.
    """

    def __init__(
        self,
        max_per_run: int,
        max_per_hour: int,
        clock: object | None = None,
    ) -> None:
        """Initialise the limiter with empty counters."""
        self._max_per_run = max_per_run
        self._max_per_hour = max_per_hour
        self._clock = clock or time.monotonic
        self._run_count = 0
        self._hour_window: deque[float] = deque()
        self._circuit_open = False
        self._circuit_reason = ""
        self._lock = threading.Lock()

    def _now(self) -> float:
        """Read the current time from the injected clock.

        Returns:
            Monotonic seconds.
        """
        return float(self._clock())  # type: ignore[operator]

    def _prune_window(self) -> None:
        """Drop timestamps older than one hour from the sliding window.

        Must be called with the lock held.
        """
        cutoff = self._now() - 3600.0
        while self._hour_window and self._hour_window[0] < cutoff:
            self._hour_window.popleft()

    def check(self) -> None:
        """Verify that one more ticket may be created.

        Raises:
            RateLimitExceeded: If the circuit is open or either cap is reached.
                The message names which limit tripped, so the audit trail
                records the cause rather than a generic failure.
        """
        with self._lock:
            if self._circuit_open:
                raise RateLimitExceeded(
                    f"Circuit breaker is open: {self._circuit_reason}"
                )

            if self._run_count >= self._max_per_run:
                self._trip(f"per-run ticket limit reached ({self._max_per_run})")
                raise RateLimitExceeded(
                    f"Per-run ticket limit of {self._max_per_run} reached. "
                    "Remaining findings were not ticketed."
                )

            self._prune_window()
            if len(self._hour_window) >= self._max_per_hour:
                self._trip(f"per-hour ticket limit reached ({self._max_per_hour})")
                raise RateLimitExceeded(
                    f"Per-hour ticket limit of {self._max_per_hour} reached."
                )

    def record(self) -> None:
        """Register that a ticket was successfully created.

        Call this only after the external system confirms creation. Counting
        attempts rather than successes would let a failing ticketing backend
        exhaust the budget without producing anything.
        """
        with self._lock:
            self._run_count += 1
            self._hour_window.append(self._now())

    def _trip(self, reason: str) -> None:
        """Open the circuit breaker.

        Must be called with the lock held.

        Args:
            reason: Why the breaker tripped, recorded for the audit trail.
        """
        self._circuit_open = True
        self._circuit_reason = reason

    def reset_run(self) -> None:
        """Clear per-run state at the start of a new run.

        The hourly window deliberately survives: it is a cross-run protection
        and resetting it per run would defeat its purpose.
        """
        with self._lock:
            self._run_count = 0
            self._circuit_open = False
            self._circuit_reason = ""

    def state(self) -> RateLimitState:
        """Return a snapshot of current usage.

        Returns:
            A :class:`RateLimitState`.
        """
        with self._lock:
            self._prune_window()
            return RateLimitState(
                used_this_run=self._run_count,
                used_this_hour=len(self._hour_window),
                max_per_run=self._max_per_run,
                max_per_hour=self._max_per_hour,
                circuit_open=self._circuit_open,
            )
