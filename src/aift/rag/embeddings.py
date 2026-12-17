"""Embedding providers, with deliberate graceful degradation.

Three providers, tried in order of quality:

1. :class:`VoyageEmbedder` - hosted, best quality. Needs ``VOYAGE_API_KEY``.
2. :class:`LocalEmbedder` - sentence-transformers, runs offline. Needs the
   ``embeddings-local`` extra.
3. :class:`NullEmbedder` - returns nothing.

The third one matters. When no embedding backend is configured, the hybrid
retriever must not crash - it falls back to BM25-only. Sparse-only retrieval
is meaningfully worse at paraphrase matching ("pool exhausted" vs "ran out of
handles") but it is *correct*, and it keeps the exact-identifier matching that
carries most of the real traffic. A pipeline that degrades to good-enough
retrieval beats one that refuses to start because an optional dependency is
missing.

The degradation is logged loudly once, not silently.
"""

from __future__ import annotations

import logging
import math
from typing import Protocol, Sequence

logger = logging.getLogger(__name__)


class Embedder(Protocol):
    """Turns text into dense vectors."""

    @property
    def dimension(self) -> int:
        """Vector dimensionality; 0 when the provider is a no-op."""
        ...

    @property
    def available(self) -> bool:
        """Whether this provider can actually produce embeddings."""
        ...

    def embed(self, texts: Sequence[str], *, is_query: bool = False) -> list[list[float]]:
        """Embed a batch of texts."""
        ...


class NullEmbedder:
    """A provider that produces no embeddings.

    Selected when neither Voyage nor sentence-transformers is available. The
    retriever checks :attr:`available` and skips the dense half entirely.
    """

    @property
    def dimension(self) -> int:
        """Always zero.

        Returns:
            0.
        """
        return 0

    @property
    def available(self) -> bool:
        """Always False.

        Returns:
            False.
        """
        return False

    def embed(self, texts: Sequence[str], *, is_query: bool = False) -> list[list[float]]:
        """Return empty vectors.

        Args:
            texts: Ignored.
            is_query: Ignored.

        Returns:
            One empty list per input.
        """
        return [[] for _ in texts]


class VoyageEmbedder:
    """Hosted embeddings via Voyage AI.

    Voyage distinguishes query embeddings from document embeddings, which
    measurably improves retrieval. The ``is_query`` flag is plumbed through
    for that reason rather than being cosmetic.

    Args:
        api_key: Voyage API key.
        model: Model name.
        batch_size: Texts per API call.
    """

    def __init__(
        self,
        api_key: str,
        model: str = "voyage-3",
        batch_size: int = 128,
    ) -> None:
        """Store configuration; the client is created lazily."""
        self._api_key = api_key
        self._model = model
        self._batch_size = batch_size
        self._client: object | None = None
        self._dimension = 1024  # voyage-3 default
        self._failed = False

    @property
    def dimension(self) -> int:
        """Vector dimensionality.

        Returns:
            The model's output dimension.
        """
        return self._dimension

    @property
    def available(self) -> bool:
        """Whether the provider is usable.

        Returns:
            True if an API key is configured and no prior call failed fatally.
        """
        return bool(self._api_key) and not self._failed

    def _get_client(self) -> object | None:
        """Create the Voyage client on first use.

        Returns:
            The client, or ``None`` if the package is missing.
        """
        if self._client is None:
            try:
                import voyageai
            except ImportError:
                logger.warning(
                    "voyageai is not installed; falling back. "
                    "Install with: pip install -e '.[embeddings-voyage]'"
                )
                self._failed = True
                return None
            self._client = voyageai.Client(api_key=self._api_key)
        return self._client

    def embed(self, texts: Sequence[str], *, is_query: bool = False) -> list[list[float]]:
        """Embed texts in batches.

        Args:
            texts: Texts to embed.
            is_query: True for search queries, False for indexed documents.

        Returns:
            One vector per input. On failure, empty vectors are returned
            rather than raising - the retriever treats those as "no dense
            signal" and proceeds with BM25 alone.
        """
        if not texts or not self.available:
            return [[] for _ in texts]

        client = self._get_client()
        if client is None:
            return [[] for _ in texts]

        input_type = "query" if is_query else "document"
        vectors: list[list[float]] = []

        for start in range(0, len(texts), self._batch_size):
            batch = list(texts[start : start + self._batch_size])
            try:
                result = client.embed(batch, model=self._model, input_type=input_type)  # type: ignore[attr-defined]
                vectors.extend(result.embeddings)
            except Exception as exc:  # noqa: BLE001 - degrade to sparse-only
                logger.error("Voyage embedding failed: %s", exc)
                vectors.extend([[] for _ in batch])

        if vectors and vectors[0]:
            self._dimension = len(vectors[0])
        return vectors


class LocalEmbedder:
    """Local embeddings via sentence-transformers.

    Runs offline with no API key, at some cost in quality and startup time
    (the model is downloaded on first use).

    Args:
        model_name: A sentence-transformers model identifier.
        batch_size: Texts per encode call.
    """

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        batch_size: int = 64,
    ) -> None:
        """Store configuration; the model is loaded lazily."""
        self._model_name = model_name
        self._batch_size = batch_size
        self._model: object | None = None
        self._dimension = 384  # all-MiniLM-L6-v2 default
        self._failed = False

    @property
    def dimension(self) -> int:
        """Vector dimensionality.

        Returns:
            The model's output dimension.
        """
        return self._dimension

    @property
    def available(self) -> bool:
        """Whether the provider is usable.

        Returns:
            False once a load attempt has failed.
        """
        return not self._failed

    def _get_model(self) -> object | None:
        """Load the model on first use.

        Returns:
            The loaded model, or ``None`` if unavailable.
        """
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError:
                logger.warning(
                    "sentence-transformers is not installed; falling back. "
                    "Install with: pip install -e '.[embeddings-local]'"
                )
                self._failed = True
                return None
            try:
                self._model = SentenceTransformer(self._model_name)
                self._dimension = self._model.get_sentence_embedding_dimension()
            except Exception as exc:  # noqa: BLE001
                logger.error("Could not load embedding model %s: %s", self._model_name, exc)
                self._failed = True
                return None
        return self._model

    def embed(self, texts: Sequence[str], *, is_query: bool = False) -> list[list[float]]:
        """Embed texts locally.

        Args:
            texts: Texts to embed.
            is_query: Ignored - this model does not distinguish query from
                document embeddings.

        Returns:
            One vector per input; empty vectors on failure.
        """
        if not texts or not self.available:
            return [[] for _ in texts]

        model = self._get_model()
        if model is None:
            return [[] for _ in texts]

        try:
            arrays = model.encode(  # type: ignore[attr-defined]
                list(texts),
                batch_size=self._batch_size,
                show_progress_bar=False,
                normalize_embeddings=True,
            )
        except Exception as exc:  # noqa: BLE001
            logger.error("Local embedding failed: %s", exc)
            return [[] for _ in texts]

        return [list(map(float, vector)) for vector in arrays]


def cosine_similarity(left: Sequence[float], right: Sequence[float]) -> float:
    """Cosine similarity between two vectors.

    Implemented in pure Python so the retriever has no hard numpy dependency.
    At the corpus sizes involved (tens of thousands of short documents) the
    difference is not material; if it becomes so, the whole dense half should
    move to a real vector database rather than being micro-optimised here.

    Args:
        left: First vector.
        right: Second vector.

    Returns:
        Similarity in ``[-1, 1]``, or 0.0 when either vector is empty, the
        lengths differ, or either has zero magnitude.
    """
    if not left or not right or len(left) != len(right):
        return 0.0

    dot = 0.0
    left_magnitude = 0.0
    right_magnitude = 0.0
    for a, b in zip(left, right):
        dot += a * b
        left_magnitude += a * a
        right_magnitude += b * b

    if left_magnitude == 0.0 or right_magnitude == 0.0:
        return 0.0
    return dot / (math.sqrt(left_magnitude) * math.sqrt(right_magnitude))


def get_embedder(settings: object | None = None) -> Embedder:
    """Select the best available embedding provider.

    Order of preference: Voyage (if an API key is set), then
    sentence-transformers (if installed), then the null provider.

    Args:
        settings: Optional :class:`~aift.config.Settings`.

    Returns:
        An :class:`Embedder`. Never raises - a missing backend degrades the
        retriever to BM25-only rather than failing the pipeline.
    """
    from aift.config import get_settings

    resolved = settings or get_settings()
    voyage_key = resolved.voyage_api_key.get_secret_value()  # type: ignore[union-attr]

    if voyage_key:
        logger.info("Using Voyage embeddings.")
        return VoyageEmbedder(api_key=voyage_key)

    try:
        import sentence_transformers  # noqa: F401
    except ImportError:
        logger.warning(
            "No embedding provider available - semantic search is disabled and "
            "retrieval will use BM25 only. This still matches exact error codes "
            "well but will miss paraphrases. Set VOYAGE_API_KEY or install "
            "'.[embeddings-local]' to enable it."
        )
        return NullEmbedder()

    logger.info("Using local sentence-transformers embeddings.")
    return LocalEmbedder()
