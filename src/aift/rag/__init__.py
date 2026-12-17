"""Retrieval: two indexes, hybrid search.

* :mod:`~aift.rag.bm25` - sparse scoring. Decisive on exact identifiers.
* :mod:`~aift.rag.embeddings` - dense providers, with graceful degradation to
  sparse-only when no backend is configured.
* :mod:`~aift.rag.retriever` - Reciprocal Rank Fusion over both halves.
* :mod:`~aift.rag.indexes` - the incident index (Agent 2) and the knowledge
  index (Agent 3).

Note:
    Re-exports are lazy (:pep:`562`) so :mod:`~aift.rag.bm25` stays importable
    without Pydantic installed.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # pragma: no cover - typing only
    from aift.rag.bm25 import BM25Hit, BM25Index, tokenize
    from aift.rag.embeddings import (
        Embedder,
        LocalEmbedder,
        NullEmbedder,
        VoyageEmbedder,
        cosine_similarity,
        get_embedder,
    )
    from aift.rag.indexes import (
        DocumentChunk,
        IncidentIndex,
        KnowledgeIndex,
        chunk_markdown,
    )
    from aift.rag.retriever import HybridRetriever, RetrievedChunk

_EXPORTS: dict[str, str] = {
    "BM25Hit": "bm25",
    "BM25Index": "bm25",
    "tokenize": "bm25",
    "Embedder": "embeddings",
    "LocalEmbedder": "embeddings",
    "NullEmbedder": "embeddings",
    "VoyageEmbedder": "embeddings",
    "cosine_similarity": "embeddings",
    "get_embedder": "embeddings",
    "DocumentChunk": "indexes",
    "IncidentIndex": "indexes",
    "KnowledgeIndex": "indexes",
    "chunk_markdown": "indexes",
    "HybridRetriever": "retriever",
    "RetrievedChunk": "retriever",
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
