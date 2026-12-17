"""Ticketing backends.

Three providers behind one protocol:

* :class:`MemoryTicketProvider` - the default. Keeps tickets in a list so the
  full pipeline runs end to end with no external system. Used by tests, the
  evaluation harness, and report-only deployments (Phase 1 of the rollout,
  where the system posts a triage summary and files nothing).
* :class:`JiraTicketProvider` - Jira Cloud REST v3.
* :class:`ServiceNowTicketProvider` - ServiceNow Table API.

Creating a ticket is the only irreversible thing this system does, so the
protocol is deliberately narrow: create, comment, and nothing else. There is
no update or delete, because an agent that can edit arbitrary tickets is a
much larger blast radius than one that can only append.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Protocol

from aift.models import TicketDraft

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class CreatedTicket:
    """A ticket that was successfully created.

    Attributes:
        external_id: Identifier in the external system.
        url: Link to the ticket.
        provider: Which backend created it.
    """

    external_id: str
    url: str = ""
    provider: str = ""


class TicketProviderError(RuntimeError):
    """Raised when a ticketing backend cannot complete an operation."""


class TicketProvider(Protocol):
    """Interface implemented by every ticketing backend."""

    @property
    def name(self) -> str:
        """Provider identifier, recorded on each ticket link."""
        ...

    def create(self, draft: TicketDraft) -> CreatedTicket:
        """Create a ticket from a draft."""
        ...

    def comment(self, external_id: str, body: str) -> None:
        """Append a comment to an existing ticket."""
        ...


class MemoryTicketProvider:
    """In-memory provider for tests, evaluation, and report-only mode.

    Attributes:
        tickets: Every draft that was "created", in order.
        comments: Comments appended, keyed by ticket id.
    """

    def __init__(self, url_prefix: str = "memory://ticket/") -> None:
        """Initialise with empty storage.

        Args:
            url_prefix: Prefix for synthesised ticket URLs.
        """
        self.tickets: list[tuple[str, TicketDraft]] = []
        self.comments: dict[str, list[str]] = {}
        self._url_prefix = url_prefix
        self._counter = 0

    @property
    def name(self) -> str:
        """Provider identifier.

        Returns:
            ``"memory"``.
        """
        return "memory"

    def create(self, draft: TicketDraft) -> CreatedTicket:
        """Record a ticket.

        Args:
            draft: The ticket to create.

        Returns:
            A :class:`CreatedTicket` with a synthetic id.
        """
        self._counter += 1
        external_id = f"{draft.queue}-{self._counter}"
        self.tickets.append((external_id, draft))
        logger.info("[memory] created %s: %s", external_id, draft.title)
        return CreatedTicket(
            external_id=external_id,
            url=f"{self._url_prefix}{external_id}",
            provider=self.name,
        )

    def comment(self, external_id: str, body: str) -> None:
        """Append a comment.

        Args:
            external_id: Ticket to comment on.
            body: Comment text.
        """
        self.comments.setdefault(external_id, []).append(body)
        logger.info("[memory] commented on %s", external_id)


class JiraTicketProvider:
    """Jira Cloud provider, via REST API v3.

    Args:
        base_url: Jira site URL, e.g. ``https://acme.atlassian.net``.
        email: Account email for basic auth.
        api_token: API token.
        project_key: Default project key, used when a draft's queue is empty.
        timeout: Per-request timeout in seconds.
    """

    def __init__(
        self,
        base_url: str,
        email: str,
        api_token: str,
        project_key: str,
        timeout: float = 30.0,
    ) -> None:
        """Store connection parameters; the HTTP client is built lazily."""
        self._base_url = base_url.rstrip("/")
        self._email = email
        self._api_token = api_token
        self._project_key = project_key
        self._timeout = timeout
        self._client: Any | None = None

    @property
    def name(self) -> str:
        """Provider identifier.

        Returns:
            ``"jira"``.
        """
        return "jira"

    def _get_client(self) -> Any:
        """Build the HTTP client on first use.

        Returns:
            A configured ``httpx.Client``.

        Raises:
            TicketProviderError: If httpx is not installed.
        """
        if self._client is None:
            try:
                import httpx
            except ImportError as exc:  # pragma: no cover - environment issue
                raise TicketProviderError(
                    "httpx is required for the Jira provider. Install with: pip install -e ."
                ) from exc
            self._client = httpx.Client(
                base_url=self._base_url,
                auth=(self._email, self._api_token),
                timeout=self._timeout,
                headers={"Accept": "application/json", "Content-Type": "application/json"},
            )
        return self._client

    @staticmethod
    def _to_adf(markdown: str) -> dict[str, Any]:
        """Convert plain text into Atlassian Document Format.

        Jira v3 rejects plain strings for rich-text fields. This produces a
        minimal valid ADF document - one paragraph per blank-line-separated
        block - rather than attempting full markdown fidelity. Headings and
        emphasis are left as literal text, which is readable and avoids a
        markdown-to-ADF dependency for marginal gain.

        Args:
            markdown: The description text.

        Returns:
            An ADF document.
        """
        paragraphs = [block.strip() for block in markdown.split("\n\n") if block.strip()]
        return {
            "type": "doc",
            "version": 1,
            "content": [
                {"type": "paragraph", "content": [{"type": "text", "text": block}]}
                for block in paragraphs
            ]
            or [{"type": "paragraph", "content": [{"type": "text", "text": markdown or " "}]}],
        }

    def create(self, draft: TicketDraft) -> CreatedTicket:
        """Create a Jira issue.

        Args:
            draft: The ticket to create.

        Returns:
            The created ticket.

        Raises:
            TicketProviderError: If the API call fails.
        """
        client = self._get_client()
        payload: dict[str, Any] = {
            "fields": {
                "project": {"key": draft.queue or self._project_key},
                "summary": draft.title[:255],  # Jira's hard limit
                "description": self._to_adf(draft.description),
                "issuetype": {"name": "Bug"},
                "labels": draft.labels,
            }
        }
        if draft.assignee:
            payload["fields"]["assignee"] = {"accountId": draft.assignee}

        try:
            response = client.post("/rest/api/3/issue", json=payload)
            response.raise_for_status()
        except Exception as exc:  # noqa: BLE001 - surfaced as a domain error
            raise TicketProviderError(f"Jira issue creation failed: {exc}") from exc

        data = response.json()
        key = data.get("key", "")
        return CreatedTicket(
            external_id=key,
            url=f"{self._base_url}/browse/{key}",
            provider=self.name,
        )

    def comment(self, external_id: str, body: str) -> None:
        """Append a comment to a Jira issue.

        Args:
            external_id: Issue key.
            body: Comment text.

        Raises:
            TicketProviderError: If the API call fails.
        """
        client = self._get_client()
        try:
            response = client.post(
                f"/rest/api/3/issue/{external_id}/comment",
                json={"body": self._to_adf(body)},
            )
            response.raise_for_status()
        except Exception as exc:  # noqa: BLE001
            raise TicketProviderError(f"Jira comment failed: {exc}") from exc


class ServiceNowTicketProvider:
    """ServiceNow provider, via the Table API.

    Args:
        base_url: Instance URL, e.g. ``https://acme.service-now.com``.
        username: Account username.
        password: Account password or token.
        table: Target table.
        timeout: Per-request timeout in seconds.
    """

    # ServiceNow urgency runs 1 (high) to 3 (low); AIFT priorities run P1-P4.
    _URGENCY = {"P1": "1", "P2": "2", "P3": "3", "P4": "3"}

    def __init__(
        self,
        base_url: str,
        username: str,
        password: str,
        table: str = "incident",
        timeout: float = 30.0,
    ) -> None:
        """Store connection parameters; the HTTP client is built lazily."""
        self._base_url = base_url.rstrip("/")
        self._username = username
        self._password = password
        self._table = table
        self._timeout = timeout
        self._client: Any | None = None

    @property
    def name(self) -> str:
        """Provider identifier.

        Returns:
            ``"servicenow"``.
        """
        return "servicenow"

    def _get_client(self) -> Any:
        """Build the HTTP client on first use.

        Returns:
            A configured ``httpx.Client``.

        Raises:
            TicketProviderError: If httpx is not installed.
        """
        if self._client is None:
            try:
                import httpx
            except ImportError as exc:  # pragma: no cover
                raise TicketProviderError(
                    "httpx is required for the ServiceNow provider. "
                    "Install with: pip install -e ."
                ) from exc
            self._client = httpx.Client(
                base_url=self._base_url,
                auth=(self._username, self._password),
                timeout=self._timeout,
                headers={"Accept": "application/json", "Content-Type": "application/json"},
            )
        return self._client

    def create(self, draft: TicketDraft) -> CreatedTicket:
        """Create a ServiceNow record.

        Args:
            draft: The ticket to create.

        Returns:
            The created ticket.

        Raises:
            TicketProviderError: If the API call fails.
        """
        client = self._get_client()
        payload = {
            "short_description": draft.title[:160],
            "description": draft.description,
            "urgency": self._URGENCY.get(draft.priority, "3"),
            "assignment_group": draft.assigned_team,
            "category": "software",
        }

        try:
            response = client.post(f"/api/now/table/{self._table}", json=payload)
            response.raise_for_status()
        except Exception as exc:  # noqa: BLE001
            raise TicketProviderError(f"ServiceNow record creation failed: {exc}") from exc

        result = response.json().get("result", {})
        sys_id = result.get("sys_id", "")
        number = result.get("number", sys_id)
        return CreatedTicket(
            external_id=number,
            url=f"{self._base_url}/nav_to.do?uri={self._table}.do?sys_id={sys_id}",
            provider=self.name,
        )

    def comment(self, external_id: str, body: str) -> None:
        """Append a work note.

        Args:
            external_id: Record number.
            body: Note text.

        Raises:
            TicketProviderError: If the API call fails.
        """
        client = self._get_client()
        try:
            response = client.patch(
                f"/api/now/table/{self._table}/{external_id}",
                json={"work_notes": body},
            )
            response.raise_for_status()
        except Exception as exc:  # noqa: BLE001
            raise TicketProviderError(f"ServiceNow comment failed: {exc}") from exc


def get_ticket_provider(settings: Any = None) -> TicketProvider:
    """Construct the configured ticketing provider.

    Args:
        settings: Optional :class:`~aift.config.Settings`.

    Returns:
        A provider. Falls back to :class:`MemoryTicketProvider` when the
        configured backend is missing required credentials - a misconfigured
        Jira URL should degrade to report-only, not crash the pipeline after
        the analysis work has already been paid for.
    """
    from aift.config import get_settings

    resolved = settings or get_settings()
    config = resolved.ticketing
    provider = (config.provider or "memory").lower()

    if provider == "memory":
        return MemoryTicketProvider()

    token = config.api_token.get_secret_value()

    if provider == "jira":
        if not (config.base_url and config.user_email and token):
            logger.warning(
                "Jira provider selected but base_url/user_email/api_token are "
                "incomplete; falling back to in-memory tickets."
            )
            return MemoryTicketProvider()
        return JiraTicketProvider(
            base_url=config.base_url,
            email=config.user_email,
            api_token=token,
            project_key=config.project_key,
        )

    if provider == "servicenow":
        if not (config.base_url and config.user_email and token):
            logger.warning(
                "ServiceNow provider selected but credentials are incomplete; "
                "falling back to in-memory tickets."
            )
            return MemoryTicketProvider()
        return ServiceNowTicketProvider(
            base_url=config.base_url,
            username=config.user_email,
            password=token,
        )

    logger.warning("Unknown ticket provider %r; using in-memory tickets.", provider)
    return MemoryTicketProvider()
