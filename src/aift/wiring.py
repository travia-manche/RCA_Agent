"""Dependency wiring.

One place that knows how to build the whole system from settings. Everything
else takes its collaborators as constructor arguments, which is what keeps the
agents testable in isolation - but something has to do the assembly, and
scattering that across entry points produces subtly different wiring in the
CLI, the tests, and the eval harness.

:func:`build_pipeline` is that place.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from aift.agents.incident_history import IncidentHistoryAgent
from aift.agents.log_analysis import LogAnalysisAgent
from aift.agents.root_cause import RootCauseAgent
from aift.agents.ticketing import TicketingAgent
from aift.config import Settings, get_settings
from aift.guardrails.limits import TicketRateLimiter
from aift.ingestion.s3_reader import LocalLogReader, LogReader, S3LogReader
from aift.llm import LLMClient, get_llm_client
from aift.rag.embeddings import get_embedder
from aift.rag.indexes import IncidentIndex, KnowledgeIndex
from aift.storage.audit_repo import (
    AuditStore,
    InMemoryAuditStore,
    InMemoryTicketLinkStore,
    MySQLAuditStore,
    MySQLTicketLinkStore,
    TicketLinkStore,
)
from aift.storage.incident_repo import (
    IncidentRepository,
    InMemoryIncidentRepository,
    MySQLIncidentRepository,
)
from aift.ticketing.providers import TicketProvider, get_ticket_provider

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class Pipeline:
    """Every component needed to run a triage.

    Attributes:
        settings: Resolved configuration.
        log_agent: Agent 1.
        history_agent: Agent 2.
        rca_agent: Agent 3.
        ticketing_agent: Agent 4.
        incident_repo: Incident store.
        link_store: Ticket idempotency store.
        audit_store: Run and finding audit store.
        ticket_provider: Ticketing backend.
        incident_index: Semantic index over incidents.
        knowledge_index: Runbook and postmortem index.
        graph: Compiled LangGraph application, if one was built.
    """

    settings: Settings
    log_agent: LogAnalysisAgent
    history_agent: IncidentHistoryAgent
    rca_agent: RootCauseAgent
    ticketing_agent: TicketingAgent
    incident_repo: IncidentRepository
    link_store: TicketLinkStore
    audit_store: AuditStore
    ticket_provider: TicketProvider
    incident_index: IncidentIndex
    knowledge_index: KnowledgeIndex
    graph: Any | None = None


def build_log_reader(settings: Settings, local_root: Path | None = None) -> LogReader:
    """Construct the log source.

    Args:
        settings: Application settings.
        local_root: When provided, read from this directory instead of S3.
            Used by the evaluation harness and local development.

    Returns:
        A :class:`~aift.ingestion.s3_reader.LogReader`.
    """
    if local_root is not None:
        logger.info("Reading logs from local directory %s", local_root)
        return LocalLogReader(local_root)

    if not settings.s3.bucket:
        # No bucket configured: fall back to a local directory rather than
        # failing at import time, so `aift --help` and the eval harness work
        # on a fresh checkout.
        fallback = settings.resolve_path(Path("sample_logs"))
        logger.warning(
            "No S3 bucket configured; reading logs from %s instead.", fallback
        )
        return LocalLogReader(fallback)

    return S3LogReader(
        bucket=settings.s3.bucket,
        region=settings.s3.region,
        endpoint_url=settings.s3.endpoint_url,
    )


def build_storage(
    settings: Settings,
    *,
    in_memory: bool = False,
    seed_incidents: Path | None = None,
) -> tuple[IncidentRepository, TicketLinkStore, AuditStore]:
    """Construct the three persistence components.

    Args:
        settings: Application settings.
        in_memory: Use in-memory stores. The evaluation harness and tests set
            this so the full pipeline runs with no database.
        seed_incidents: JSON file of incidents to preload when ``in_memory``.

    Returns:
        An ``(incident_repo, link_store, audit_store)`` tuple.
    """
    if in_memory:
        repo = (
            InMemoryIncidentRepository.from_json(str(seed_incidents))
            if seed_incidents and seed_incidents.exists()
            else InMemoryIncidentRepository()
        )
        return repo, InMemoryTicketLinkStore(), InMemoryAuditStore()

    try:
        from aift.storage import create_engine_from_settings

        engine = create_engine_from_settings(settings)
    except Exception as exc:  # noqa: BLE001 - degrade rather than fail to start
        logger.error(
            "Could not connect to the database (%s); falling back to in-memory "
            "stores. Historical correlation will find nothing and tickets will "
            "not be deduplicated across runs.",
            exc,
        )
        return InMemoryIncidentRepository(), InMemoryTicketLinkStore(), InMemoryAuditStore()

    return (
        MySQLIncidentRepository(engine),
        MySQLTicketLinkStore(engine),
        MySQLAuditStore(engine),
    )


def build_indexes(
    settings: Settings,
    incident_repo: IncidentRepository,
    *,
    load_knowledge: bool = True,
) -> tuple[IncidentIndex, KnowledgeIndex]:
    """Construct and populate the two retrieval indexes.

    Args:
        settings: Application settings.
        incident_repo: Source of incidents to index.
        load_knowledge: Whether to read and index the knowledge base.

    Returns:
        An ``(incident_index, knowledge_index)`` tuple.
    """
    embedder = get_embedder(settings)

    incident_index = IncidentIndex(
        embedder,
        dense_weight=settings.rag.dense_weight,
        sparse_weight=settings.rag.sparse_weight,
    )

    # Index whatever incidents the repository can enumerate. The MySQL
    # repository exposes a batched iterator for this; the in-memory one just
    # returns everything.
    records = []
    if hasattr(incident_repo, "all_records"):
        records = incident_repo.all_records()
    elif hasattr(incident_repo, "iter_for_embedding"):
        records = incident_repo.iter_for_embedding()
    if records:
        incident_index.index_incidents(records)

    knowledge_index = KnowledgeIndex(
        embedder,
        chunk_target_tokens=settings.rag.chunk_target_tokens,
        chunk_overlap_tokens=settings.rag.chunk_overlap_tokens,
        dense_weight=settings.rag.dense_weight,
        sparse_weight=settings.rag.sparse_weight,
    )
    if load_knowledge:
        knowledge_index.index_directory(
            settings.resolve_path(Path(settings.rag.knowledge_source_dir))
        )

    return incident_index, knowledge_index


def build_pipeline(
    settings: Settings | None = None,
    *,
    llm: LLMClient | None = None,
    local_log_root: Path | None = None,
    in_memory_storage: bool = False,
    seed_incidents: Path | None = None,
    ticket_provider: TicketProvider | None = None,
    load_knowledge: bool = True,
    build_graph_app: bool = True,
) -> Pipeline:
    """Assemble the whole system.

    Args:
        settings: Application settings. Defaults to the cached global.
        llm: Model adapter. One is built from settings if omitted; tests pass
            a fake here.
        local_log_root: Read logs from this directory instead of S3.
        in_memory_storage: Use in-memory persistence.
        seed_incidents: JSON incidents to preload when using in-memory storage.
        ticket_provider: Ticketing backend. Built from settings if omitted.
        load_knowledge: Whether to index the knowledge base.
        build_graph_app: Whether to compile the LangGraph application. Set
            False when only the agents are needed, as the eval harness does
            when scoring a single node.

    Returns:
        A fully wired :class:`Pipeline`.
    """
    resolved = settings or get_settings()
    client = llm or get_llm_client(resolved)

    reader = build_log_reader(resolved, local_log_root)
    incident_repo, link_store, audit_store = build_storage(
        resolved, in_memory=in_memory_storage, seed_incidents=seed_incidents
    )
    incident_index, knowledge_index = build_indexes(
        resolved, incident_repo, load_knowledge=load_knowledge
    )
    provider = ticket_provider or get_ticket_provider(resolved)

    # One limiter shared by the ticketing agent so the hourly cap is global
    # across every finding in the process, not per-finding.
    rate_limiter = TicketRateLimiter(
        max_per_run=resolved.safety.max_tickets_per_run,
        max_per_hour=resolved.safety.max_tickets_per_hour,
    )

    log_agent = LogAnalysisAgent(reader, client, resolved)
    history_agent = IncidentHistoryAgent(incident_repo, client, incident_index, resolved)
    rca_agent = RootCauseAgent(incident_repo, client, knowledge_index, resolved)
    ticketing_agent = TicketingAgent(
        provider, link_store, client, rate_limiter, resolved
    )

    graph = None
    if build_graph_app:
        try:
            from aift.graph.builder import build_graph

            graph = build_graph(
                log_agent=log_agent,
                history_agent=history_agent,
                rca_agent=rca_agent,
                ticketing_agent=ticketing_agent,
                settings=resolved,
            )
        except RuntimeError as exc:
            logger.error("Could not build the graph: %s", exc)

    return Pipeline(
        settings=resolved,
        log_agent=log_agent,
        history_agent=history_agent,
        rca_agent=rca_agent,
        ticketing_agent=ticketing_agent,
        incident_repo=incident_repo,
        link_store=link_store,
        audit_store=audit_store,
        ticket_provider=provider,
        incident_index=incident_index,
        knowledge_index=knowledge_index,
        graph=graph,
    )
