"""BM25 sparse retrieval.

Dense vector search is weak exactly where incident triage needs strength:
exact identifiers. ``ORA-01555`` tokenizes into meaningless subword fragments
and embeds near every other dash-separated code; ``ECONNREFUSED`` is a single
rare token that BM25 scores decisively and embeddings smear across "connection
problems" generally.

Conversely BM25 cannot match "connection pool exhausted" to "ran out of
database handles", which embeddings handle easily.

Neither is sufficient. The hybrid retriever in :mod:`aift.rag.retriever`
combines both; this module is the sparse half.

Pure stdlib - no numpy, no external index - so sparse retrieval always works
even when the embedding provider is unavailable.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field

# Tokenisation is deliberately identifier-aware. A generic ``\w+`` split would
# shatter "ORA-01555" into "ORA" and "01555" and destroy the exact-match
# property that is the reason BM25 is here at all.
_TOKEN_RE = re.compile(
    r"[A-Za-z][A-Za-z0-9]*(?:[-_][A-Za-z0-9]+)+"  # ORA-01555, max_connections
    r"|[A-Z]{2,}\d*"                               # ECONNREFUSED, HTTP, S3
    r"|[A-Za-z]+\d+"                               # ipv4, base64
    r"|\d+[A-Za-z]+"                               # 500ms, 2xx
    r"|[A-Za-z]{2,}"                               # ordinary words
    r"|\d{3,}"                                     # status codes, counts
)

# Words carrying no discriminative power for retrieval.
#
# This list is longer than the usual "a/an/the" minimum, deliberately. BM25
# weights rare terms highly, and in a corpus that is entirely technical prose
# the *conversational* words are the rare ones. A query like "connection pool
# exhausted what do I do" was observed scoring an unrelated S3 chunk above the
# correct pool runbook purely because that chunk happened to contain "what"
# and "do" - which are near-absent elsewhere, so IDF treated them as highly
# discriminative. Question words and modals must be removed for the same
# reason ordinary stopwords are.
#
# Technical terms are never added here, however common: "error", "connection"
# and "timeout" are genuinely informative in this domain, and BM25's IDF term
# already down-weights them appropriately.
_STOPWORDS = frozenset(
    """
    a about an and any are as at be been being but by can could did do does
    doing done for from had has have having how i if in into is it its just
    may me might must my need not of on or our should so some such than that
    the their them then there these they this those to too up us was we were
    what when where which while who whom why will with would you your
    """.split()
)

# Standard BM25 parameters. k1 controls term-frequency saturation, b controls
# length normalisation. These are the usual defaults and have not needed
# tuning on log-shaped text.
_K1 = 1.5
_B = 0.75


def tokenize(text: str) -> list[str]:
    """Split text into lowercase search tokens.

    Compound identifiers are preserved whole *and* split into parts, so
    ``ORA-01555`` matches a query for either the full code or ``01555``.

    Args:
        text: Raw text.

    Returns:
        Tokens, stopwords removed.

    Examples:
        >>> tokenize("ORA-01555 snapshot too old")
        ['ora-01555', 'ora', '01555', 'snapshot', 'too', 'old']
    """
    tokens: list[str] = []
    for match in _TOKEN_RE.finditer(text):
        token = match.group(0).lower()
        if token in _STOPWORDS:
            continue
        tokens.append(token)
        # Also index the parts of a compound identifier.
        if "-" in token or "_" in token:
            for part in re.split(r"[-_]", token):
                if len(part) > 1 and part not in _STOPWORDS:
                    tokens.append(part)
    return tokens


@dataclass(slots=True)
class BM25Document:
    """One indexed document.

    Attributes:
        doc_id: Stable identifier returned with search results.
        text: Original text, kept for display.
        tokens: Tokenised form.
        term_frequencies: Token counts within this document.
        length: Token count, used for length normalisation.
        metadata: Arbitrary payload for filtering (component, status, ...).
    """

    doc_id: str
    text: str
    tokens: list[str] = field(default_factory=list)
    term_frequencies: Counter[str] = field(default_factory=Counter)
    length: int = 0
    metadata: dict[str, object] = field(default_factory=dict)


@dataclass(slots=True)
class BM25Hit:
    """A scored search result.

    Attributes:
        doc_id: Identifier of the matching document.
        score: Raw BM25 score. Unbounded above; compare only within one query.
        text: The document's text.
        metadata: The document's metadata.
    """

    doc_id: str
    score: float
    text: str
    metadata: dict[str, object] = field(default_factory=dict)


class BM25Index:
    """An in-memory BM25 index.

    Suitable for the corpus sizes this system deals with - tens of thousands
    of incidents and a few thousand runbook chunks. Beyond roughly 10^5
    documents, move to a real search engine; the :class:`BM25Hit` interface is
    what the retriever depends on, so that swap is local.
    """

    def __init__(self) -> None:
        """Create an empty index."""
        self._documents: dict[str, BM25Document] = {}
        # token -> number of documents containing it, for IDF.
        self._document_frequency: Counter[str] = Counter()
        self._total_length = 0

    def __len__(self) -> int:
        """Number of indexed documents.

        Returns:
            Document count.
        """
        return len(self._documents)

    def __contains__(self, doc_id: str) -> bool:
        """Check whether a document id is indexed.

        Membership is a dict lookup, not a search. This backs the
        citation-verification guardrail, where "does this id exist?" must be
        answered exactly - a search-based approximation would both miss real
        ids and cost far more per call.

        Args:
            doc_id: Identifier to check.

        Returns:
            True if the document is indexed.
        """
        return doc_id in self._documents

    def get(self, doc_id: str) -> BM25Document | None:
        """Fetch an indexed document by id.

        Args:
            doc_id: Identifier to fetch.

        Returns:
            The document, or ``None`` if absent.
        """
        return self._documents.get(doc_id)

    @property
    def average_length(self) -> float:
        """Mean document length in tokens.

        Returns:
            Average length, or 0.0 for an empty index.
        """
        return self._total_length / len(self._documents) if self._documents else 0.0

    def add(self, doc_id: str, text: str, metadata: dict[str, object] | None = None) -> None:
        """Index a document, replacing any existing one with the same id.

        Args:
            doc_id: Stable identifier.
            text: Text to index.
            metadata: Optional payload for post-filtering.
        """
        if doc_id in self._documents:
            self.remove(doc_id)

        tokens = tokenize(text)
        frequencies = Counter(tokens)
        document = BM25Document(
            doc_id=doc_id,
            text=text,
            tokens=tokens,
            term_frequencies=frequencies,
            length=len(tokens),
            metadata=metadata or {},
        )
        self._documents[doc_id] = document
        self._total_length += document.length
        # Document frequency counts documents, not occurrences.
        for term in frequencies:
            self._document_frequency[term] += 1

    def remove(self, doc_id: str) -> None:
        """Remove a document from the index.

        Args:
            doc_id: Identifier to remove. Unknown ids are ignored.
        """
        document = self._documents.pop(doc_id, None)
        if document is None:
            return
        self._total_length -= document.length
        for term in document.term_frequencies:
            self._document_frequency[term] -= 1
            if self._document_frequency[term] <= 0:
                del self._document_frequency[term]

    def _idf(self, term: str) -> float:
        """Inverse document frequency for a term.

        Uses the BM25+ variant with a ``+1`` inside the logarithm, which keeps
        IDF non-negative. The classic Robertson formula goes negative for
        terms appearing in more than half the corpus - a real problem here,
        where words like "error" appear in nearly every document and would
        otherwise *subtract* from scores.

        Args:
            term: The token.

        Returns:
            Non-negative IDF weight.
        """
        document_count = len(self._documents)
        if document_count == 0:
            return 0.0
        containing = self._document_frequency.get(term, 0)
        return math.log(1 + (document_count - containing + 0.5) / (containing + 0.5))

    def search(
        self,
        query: str,
        top_k: int = 10,
        metadata_filter: dict[str, object] | None = None,
    ) -> list[BM25Hit]:
        """Score documents against a query.

        Args:
            query: Free-text query.
            top_k: Maximum hits to return.
            metadata_filter: Exact-match constraints on document metadata.
                Applied before scoring, so filtering is cheap and the top_k
                is taken from the filtered subset rather than discarded after.

        Returns:
            Hits sorted by descending score. Documents scoring zero are
            omitted rather than padding the result to ``top_k`` - a zero
            score means no query term matched at all.
        """
        query_tokens = tokenize(query)
        if not query_tokens or not self._documents:
            return []

        average_length = self.average_length
        hits: list[BM25Hit] = []

        for document in self._documents.values():
            if metadata_filter and not _matches_filter(document.metadata, metadata_filter):
                continue

            score = 0.0
            for term in query_tokens:
                frequency = document.term_frequencies.get(term, 0)
                if frequency == 0:
                    continue
                idf = self._idf(term)
                # Standard BM25 term weight: saturating TF, length-normalised.
                numerator = frequency * (_K1 + 1)
                denominator = frequency + _K1 * (
                    1 - _B + _B * (document.length / average_length if average_length else 1.0)
                )
                score += idf * (numerator / denominator)

            if score > 0:
                hits.append(
                    BM25Hit(
                        doc_id=document.doc_id,
                        score=score,
                        text=document.text,
                        metadata=document.metadata,
                    )
                )

        hits.sort(key=lambda hit: hit.score, reverse=True)
        return hits[:top_k]

    def clear(self) -> None:
        """Drop every indexed document."""
        self._documents.clear()
        self._document_frequency.clear()
        self._total_length = 0


def _matches_filter(metadata: dict[str, object], criteria: dict[str, object]) -> bool:
    """Check metadata against exact-match criteria.

    Args:
        metadata: The document's metadata.
        criteria: Required key/value pairs. A list or tuple value means "any
            of these", which is what lets a caller filter to several
            components in one query.

    Returns:
        True if every criterion is satisfied.
    """
    for key, expected in criteria.items():
        actual = metadata.get(key)
        if isinstance(expected, (list, tuple, set)):
            if actual not in expected:
                return False
        elif actual != expected:
            return False
    return True
