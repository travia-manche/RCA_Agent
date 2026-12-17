"""Hybrid retrieval: BM25 plus dense vectors, fused with Reciprocal Rank Fusion.

Why fuse at all - the two halves fail in opposite directions:

* **BM25** is decisive on exact identifiers (``ORA-01555``, ``ECONNREFUSED``)
  and blind to paraphrase. It cannot connect "connection pool exhausted" to
  "ran out of database handles".
* **Dense vectors** handle paraphrase easily and smear exact identifiers into
  meaningless neighbourhoods, because a rare dash-separated code tokenizes
  into fragments that embed near every other such code.

Log triage needs both constantly, so neither alone is acceptable.

Why RRF rather than a weighted sum of scores: BM25 scores are unbounded and
corpus-dependent while cosine similarities sit in ``[-1, 1]``. Normalising
them onto a common scale requires per-query statistics that are unstable on
small result sets. RRF discards magnitudes and fuses *ranks*, which sidesteps
the problem - a document ranked first by either retriever scores well
regardless of what the raw numbers were.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Sequence

from aift.rag.bm25 import BM25Index, _matches_filter
from aift.rag.embeddings import Embedder, NullEmbedder, cosine_similarity

logger = logging.getLogger(__name__)

# RRF damping constant. 60 is the value from the original Cormack et al.
# paper and is not sensitive enough to be worth tuning: it controls how
# steeply rank position is discounted, and any value in 20-100 behaves
# similarly on result sets of this size.
_RRF_K = 60


@dataclass(slots=True)
class RetrievedChunk:
    """A retrieval result with provenance.

    Attributes:
        chunk_id: Stable identifier. Cited by the RCA agent and verified by
            :func:`aift.guardrails.validation.verify_citations`, so it must
            refer to something that genuinely exists in the index.
        text: The chunk's content.
        score: Fused relevance score. Comparable within one query only.
        source: Where it came from - an incident id or a document path.
        metadata: Arbitrary payload (component, status, section heading).
        dense_rank: 1-based rank from vector search; ``None`` if not retrieved.
        sparse_rank: 1-based rank from BM25; ``None`` if not retrieved.
    """

    chunk_id: str
    text: str
    score: float
    source: str = ""
    metadata: dict[str, object] = field(default_factory=dict)
    dense_rank: int | None = None
    sparse_rank: int | None = None

    def provenance(self) -> str:
        """Describe which retriever found this chunk.

        Useful when debugging a bad retrieval: a chunk found only by BM25 at
        rank 9 is a very different signal from one both retrievers ranked
        first.

        Returns:
            e.g. ``"dense#2,sparse#1"``.
        """
        parts: list[str] = []
        if self.dense_rank is not None:
            parts.append(f"dense#{self.dense_rank}")
        if self.sparse_rank is not None:
            parts.append(f"sparse#{self.sparse_rank}")
        return ",".join(parts) or "unranked"


@dataclass(slots=True)
class _DenseEntry:
    """An indexed document's dense representation.

    Attributes:
        chunk_id: Identifier.
        text: Content.
        vector: Embedding.
        source: Origin identifier.
        metadata: Filterable payload.
    """

    chunk_id: str
    text: str
    vector: list[float]
    source: str = ""
    metadata: dict[str, object] = field(default_factory=dict)


class HybridRetriever:
    """Combines a BM25 index and a dense vector store.

    When the embedder is unavailable the retriever runs BM25-only. That is a
    real quality reduction - paraphrase matching is lost - but it is correct,
    and the exact-identifier matching that carries most traffic is preserved.

    Args:
        embedder: Dense provider. Defaults to the null provider (sparse-only).
        dense_weight: Weight on the dense half during fusion.
        sparse_weight: Weight on the sparse half during fusion.
    """

    def __init__(
        self,
        embedder: Embedder | None = None,
        *,
        dense_weight: float = 0.6,
        sparse_weight: float = 0.4,
    ) -> None:
        """Initialise an empty hybrid index."""
        self._embedder = embedder or NullEmbedder()
        self._dense_weight = dense_weight
        self._sparse_weight = sparse_weight
        self._bm25 = BM25Index()
        self._dense: dict[str, _DenseEntry] = {}

    def __len__(self) -> int:
        """Number of indexed chunks.

        Returns:
            Chunk count from the sparse index, which always has every chunk.
        """
        return len(self._bm25)

    @property
    def dense_enabled(self) -> bool:
        """Whether semantic search is active.

        Returns:
            True when the embedder is available and something is indexed.
        """
        return self._embedder.available and bool(self._dense)

    def add_batch(
        self,
        chunks: Sequence[tuple[str, str, str, dict[str, object]]],
    ) -> None:
        """Index a batch of chunks.

        Batched because embedding one text at a time wastes most of the
        available throughput on hosted providers.

        Args:
            chunks: ``(chunk_id, text, source, metadata)`` tuples.
        """
        if not chunks:
            return

        for chunk_id, text, source, metadata in chunks:
            self._bm25.add(chunk_id, text, {**metadata, "__source": source})

        if not self._embedder.available:
            return

        vectors = self._embedder.embed([text for _, text, _, _ in chunks], is_query=False)
        for (chunk_id, text, source, metadata), vector in zip(chunks, vectors):
            if not vector:
                # Embedding failed for this item; it remains searchable via
                # BM25, just not semantically.
                continue
            self._dense[chunk_id] = _DenseEntry(
                chunk_id=chunk_id,
                text=text,
                vector=vector,
                source=source,
                metadata=metadata,
            )

    def add(
        self,
        chunk_id: str,
        text: str,
        source: str = "",
        metadata: dict[str, object] | None = None,
    ) -> None:
        """Index a single chunk.

        Args:
            chunk_id: Stable identifier.
            text: Content to index.
            source: Origin identifier.
            metadata: Filterable payload.
        """
        self.add_batch([(chunk_id, text, source, metadata or {})])

    def _dense_search(
        self,
        query: str,
        top_k: int,
        metadata_filter: dict[str, object] | None,
    ) -> list[tuple[str, float]]:
        """Run vector search.

        Args:
            query: Query text.
            top_k: Maximum hits.
            metadata_filter: Exact-match constraints applied before scoring.

        Returns:
            ``(chunk_id, similarity)`` pairs, best first. Empty when dense
            search is unavailable.
        """
        if not self.dense_enabled:
            return []

        query_vectors = self._embedder.embed([query], is_query=True)
        if not query_vectors or not query_vectors[0]:
            return []
        query_vector = query_vectors[0]

        scored: list[tuple[str, float]] = []
        for entry in self._dense.values():
            if metadata_filter and not _matches_filter(entry.metadata, metadata_filter):
                continue
            scored.append((entry.chunk_id, cosine_similarity(query_vector, entry.vector)))

        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored[:top_k]

    def search(
        self,
        query: str,
        *,
        top_k: int = 10,
        metadata_filter: dict[str, object] | None = None,
        min_score: float = 0.0,
        candidate_multiplier: int = 3,
    ) -> list[RetrievedChunk]:
        """Retrieve the most relevant chunks for a query.

        Args:
            query: Free-text query.
            top_k: Maximum results.
            metadata_filter: Exact-match constraints on chunk metadata.
                Applied *before* scoring in both halves, so filtering is cheap
                and ``top_k`` is drawn from the filtered subset.
            min_score: Drop results scoring below this after fusion.
            candidate_multiplier: How many candidates each retriever
                contributes relative to ``top_k``. Over-fetching matters: a
                document ranked 15th by BM25 and 2nd by dense should surface,
                and it cannot if BM25 only returned its top 10.

        Returns:
            Fused results, best first.
        """
        if not query.strip() or len(self) == 0:
            return []

        candidate_k = max(top_k * candidate_multiplier, top_k)

        sparse_hits = self._bm25.search(query, top_k=candidate_k, metadata_filter=metadata_filter)
        dense_hits = self._dense_search(query, candidate_k, metadata_filter)

        # Rank maps, 1-based.
        sparse_ranks = {hit.doc_id: rank for rank, hit in enumerate(sparse_hits, start=1)}
        dense_ranks = {chunk_id: rank for rank, (chunk_id, _) in enumerate(dense_hits, start=1)}

        # Reciprocal Rank Fusion over the union of both result sets.
        fused: dict[str, float] = {}
        for chunk_id, rank in sparse_ranks.items():
            fused[chunk_id] = fused.get(chunk_id, 0.0) + self._sparse_weight / (_RRF_K + rank)
        for chunk_id, rank in dense_ranks.items():
            fused[chunk_id] = fused.get(chunk_id, 0.0) + self._dense_weight / (_RRF_K + rank)

        # Rescale to a readable 0-1 range. RRF scores are tiny by construction
        # (around 1/60), which makes thresholds unintuitive to configure.
        max_possible = (self._sparse_weight + self._dense_weight) / (_RRF_K + 1)
        sparse_by_id = {hit.doc_id: hit for hit in sparse_hits}

        results: list[RetrievedChunk] = []
        for chunk_id, raw_score in fused.items():
            normalized = raw_score / max_possible if max_possible else 0.0
            if normalized < min_score:
                continue

            # Prefer the sparse hit for text/metadata since BM25 indexes
            # everything, including chunks whose embedding call failed.
            sparse_hit = sparse_by_id.get(chunk_id)
            dense_entry = self._dense.get(chunk_id)
            if sparse_hit is not None:
                text = sparse_hit.text
                metadata = dict(sparse_hit.metadata)
                source = str(metadata.pop("__source", ""))
            elif dense_entry is not None:
                text = dense_entry.text
                metadata = dict(dense_entry.metadata)
                source = dense_entry.source
            else:  # pragma: no cover - defensive
                continue

            results.append(
                RetrievedChunk(
                    chunk_id=chunk_id,
                    text=text,
                    score=round(normalized, 4),
                    source=source,
                    metadata=metadata,
                    dense_rank=dense_ranks.get(chunk_id),
                    sparse_rank=sparse_ranks.get(chunk_id),
                )
            )

        results.sort(key=lambda chunk: chunk.score, reverse=True)
        return results[:top_k]

    def exists(self, chunk_id: str) -> bool:
        """Check whether a chunk id is real.

        Backs the citation-verification guardrail: a document id invented by
        the RCA agent must be caught before it reaches a ticket. This is an
        exact membership test against the sparse index, which holds every
        chunk (including any whose embedding call failed) - so it is both
        authoritative and O(1).

        Args:
            chunk_id: Identifier to check.

        Returns:
            True if the chunk is indexed.
        """
        return chunk_id in self._bm25

    def clear(self) -> None:
        """Drop every indexed chunk."""
        self._bm25.clear()
        self._dense.clear()
