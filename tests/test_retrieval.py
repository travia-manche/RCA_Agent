"""Tests for the retrieval layer.

Covers the two properties that matter most for triage quality:

* BM25 must be decisive on exact identifiers (``ORA-01555``), since that is
  the retrieval path most real traffic depends on.
* Conversational filler in a query must not outrank technical terms - a
  regression that is invisible until someone phrases a query as a question.
"""

from __future__ import annotations

from aift.rag.bm25 import BM25Index, tokenize
from aift.rag.retriever import HybridRetriever


class _FakeEmbedder:
    """Toy embedder mapping concepts onto fixed axes.

    Deterministic and dependency-free, so fusion behaviour can be tested
    without a model. Each axis represents a concept; texts mentioning that
    concept get a 1.0 on it, which makes paraphrases land near each other.
    """

    @property
    def dimension(self) -> int:
        """Vector size.

        Returns:
            4.
        """
        return 4

    @property
    def available(self) -> bool:
        """Always usable.

        Returns:
            True.
        """
        return True

    def embed(self, texts, *, is_query: bool = False):
        """Map texts onto concept axes.

        Args:
            texts: Texts to embed.
            is_query: Ignored.

        Returns:
            One 4-dimensional vector per text.
        """
        vectors = []
        for text in texts:
            lowered = text.lower()
            vector = [0.0] * 4
            if any(w in lowered for w in ("pool", "handle", "exhaust", "max_connections")):
                vector[0] = 1.0
            if any(w in lowered for w in ("ora-", "snapshot", "oracle")):
                vector[1] = 1.0
            if any(w in lowered for w in ("econnrefused", "refused", "network")):
                vector[2] = 1.0
            if any(w in lowered for w in ("deploy", "config", "rollback")):
                vector[3] = 1.0
            vectors.append(vector)
        return vectors


def _incident_corpus() -> list[tuple[str, str, str, dict[str, object]]]:
    """Build a small incident corpus for retrieval tests.

    Returns:
        ``(chunk_id, text, source, metadata)`` tuples.
    """
    return [
        (
            "INC-001",
            "ORA-01555 snapshot too old during long-running ETL export",
            "INC-001",
            {"component": "DB"},
        ),
        (
            "INC-002",
            "Connection pool exhausted: 20/20 active connections in use",
            "INC-002",
            {"component": "DB"},
        ),
        (
            "INC-003",
            "ECONNREFUSED connecting to payments-api on port 8080",
            "INC-003",
            {"component": "NETWORK"},
        ),
        (
            "INC-004",
            "Ran out of available database handles during nightly batch",
            "INC-004",
            {"component": "DB"},
        ),
    ]


class TestTokenization:
    """Identifier-aware tokenisation."""

    def test_preserves_compound_identifiers(self) -> None:
        """An error code is indexed whole and in parts.

        A generic ``\\w+`` split would shatter ``ORA-01555`` and destroy the
        exact-match property that is BM25's reason for being here.
        """
        tokens = tokenize("ORA-01555 snapshot too old")
        assert "ora-01555" in tokens
        assert "01555" in tokens

    def test_strips_conversational_filler(self) -> None:
        """Question words are removed before scoring.

        Regression test. These words are rare in a technical corpus, so BM25's
        IDF scored them as highly discriminative - a query ending "what do I
        do" once retrieved an unrelated chunk that merely contained those two
        words, outranking the correct runbook.
        """
        tokens = tokenize("connection pool exhausted what do I do")
        assert tokens == ["connection", "pool", "exhausted"]

    def test_keeps_domain_terms(self) -> None:
        """Common technical words stay - they are informative here."""
        tokens = tokenize("connection timeout error")
        assert "connection" in tokens
        assert "timeout" in tokens
        assert "error" in tokens


class TestBM25:
    """Sparse scoring behaviour."""

    def test_exact_identifier_retrieves_one_document(self) -> None:
        """A rare code should pick out its document unambiguously."""
        index = BM25Index()
        for doc_id, text, _, metadata in _incident_corpus():
            index.add(doc_id, text, metadata)
        hits = index.search("ORA-01555", top_k=3)
        assert hits[0].doc_id == "INC-001"

    def test_metadata_filter_restricts_results(self) -> None:
        """Filtering happens before scoring."""
        index = BM25Index()
        for doc_id, text, _, metadata in _incident_corpus():
            index.add(doc_id, text, metadata)
        hits = index.search("connection", top_k=5, metadata_filter={"component": "DB"})
        assert all(hit.metadata["component"] == "DB" for hit in hits)

    def test_membership_is_exact(self) -> None:
        """``in`` is a dict lookup, not an approximate search.

        This backs citation verification, where a fabricated id must be
        rejected with certainty.
        """
        index = BM25Index()
        index.add("INC-001", "some text", {})
        assert "INC-001" in index
        assert "INC-9999" not in index

    def test_removal_updates_statistics(self) -> None:
        """Removing a document leaves the index self-consistent."""
        index = BM25Index()
        index.add("a", "connection pool exhausted", {})
        index.add("b", "unrelated content here", {})
        index.remove("a")
        assert len(index) == 1
        assert "a" not in index
        assert index.search("connection", top_k=5) == []


class TestHybridRetriever:
    """Fusion of sparse and dense retrieval."""

    def test_degrades_to_sparse_without_embedder(self) -> None:
        """No embedding backend means BM25-only, not failure.

        A missing optional dependency must not stop the pipeline - sparse-only
        retrieval is worse at paraphrase but still correct.
        """
        retriever = HybridRetriever()
        retriever.add_batch(_incident_corpus())
        assert not retriever.dense_enabled
        hits = retriever.search("ORA-01555", top_k=3)
        assert hits[0].chunk_id == "INC-001"
        assert hits[0].sparse_rank == 1
        assert hits[0].dense_rank is None

    def test_dense_half_surfaces_paraphrases(self) -> None:
        """Semantic matching finds documents sharing no query tokens.

        "ran out of database handles" and "connection pool exhausted" have no
        tokens in common, so BM25 alone can never connect them. This is the
        gap hybrid retrieval exists to close.
        """
        retriever = HybridRetriever(embedder=_FakeEmbedder())
        retriever.add_batch(_incident_corpus())
        hits = retriever.search("ran out of database handles", top_k=4)
        retrieved = {hit.chunk_id for hit in hits}
        assert "INC-002" in retrieved
        pool_hit = next(hit for hit in hits if hit.chunk_id == "INC-002")
        assert pool_hit.dense_rank is not None

    def test_exact_match_still_wins_with_dense_enabled(self) -> None:
        """Adding semantic search must not dilute identifier matching."""
        retriever = HybridRetriever(embedder=_FakeEmbedder())
        retriever.add_batch(_incident_corpus())
        assert retriever.search("ORA-01555", top_k=3)[0].chunk_id == "INC-001"

    def test_rejects_fabricated_ids(self) -> None:
        """``exists`` underpins the citation guardrail."""
        retriever = HybridRetriever()
        retriever.add_batch(_incident_corpus())
        assert retriever.exists("INC-002")
        assert not retriever.exists("INC-9999")

    def test_empty_query_returns_nothing(self) -> None:
        """A blank query is not an error."""
        retriever = HybridRetriever()
        retriever.add_batch(_incident_corpus())
        assert retriever.search("   ", top_k=5) == []
