"""The two retrieval indexes.

Deliberately separate, because they answer different questions and have
different lifecycles. Merging them would be simpler and worse.

* :class:`IncidentIndex` - built from the MySQL incident table. Answers *"has
  this happened before?"* One chunk per incident: these records are short, and
  splitting them would destroy the unit of meaning. Structured fields
  (component, status) stay as **metadata filters** rather than embedded text -
  filtering on them is exact and free, whereas embedding them just adds noise.

* :class:`KnowledgeIndex` - built from runbooks and postmortems on disk.
  Answers *"why does this happen and what fixes it?"* Header-aware chunking,
  because retrieval quality on technical documents depends heavily on the
  section heading surviving into the chunk.

Historical incidents tell you *that* something recurred. Runbooks tell you
*why* and *what fixed it*. The second is what turns a correlation into a
recommendation, which is why the RCA agent reads both.
"""

from __future__ import annotations

import hashlib
import logging
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from aift.models import IncidentRecord
from aift.rag.embeddings import Embedder
from aift.rag.retriever import HybridRetriever, RetrievedChunk

logger = logging.getLogger(__name__)

# Rough token estimate. Precise counting would need the model's tokenizer;
# for chunk sizing a 4-characters-per-token approximation is close enough and
# avoids a dependency and a network call per document.
_CHARS_PER_TOKEN = 4

# Markdown ATX headings, used to split documents at semantic boundaries.
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$", re.MULTILINE)


@dataclass(slots=True)
class DocumentChunk:
    """A chunk of a knowledge-base document.

    Attributes:
        chunk_id: Stable identifier, cited by the RCA agent.
        text: Chunk content, prefixed with its heading path.
        source_path: Originating file, relative to the knowledge root.
        heading_path: Breadcrumb of enclosing headings.
        metadata: Filterable payload.
    """

    chunk_id: str
    text: str
    source_path: str
    heading_path: str = ""
    metadata: dict[str, object] | None = None


def _stable_chunk_id(source_path: str, ordinal: int, text: str) -> str:
    """Build a deterministic chunk identifier.

    Includes a content hash so that editing a document changes the ids of the
    chunks that actually changed, while leaving untouched chunks stable. That
    keeps citations in older tickets resolvable for as long as the cited text
    still exists.

    Args:
        source_path: Document path.
        ordinal: Chunk position within the document.
        text: Chunk content.

    Returns:
        An id such as ``"runbooks/db.md#3:a1b2c3d4"``.
    """
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:8]
    return f"{source_path}#{ordinal}:{digest}"


def chunk_markdown(
    text: str,
    source_path: str,
    *,
    target_tokens: int = 600,
    overlap_tokens: int = 80,
) -> list[DocumentChunk]:
    """Split a markdown document into retrieval chunks.

    Splitting happens at headings first, and only falls back to size-based
    splitting for sections that are too long on their own. Each chunk is
    prefixed with its heading breadcrumb, so a chunk retrieved in isolation
    still carries the context needed to interpret it - "Rollback procedure"
    means little without "Postgres > Connection pool > Rollback procedure".

    Args:
        text: Document contents.
        source_path: Path recorded on each chunk.
        target_tokens: Approximate chunk size.
        overlap_tokens: Overlap between size-split chunks, so a fact spanning
            a boundary is not lost from both sides.

    Returns:
        Chunks in document order.
    """
    target_chars = target_tokens * _CHARS_PER_TOKEN
    overlap_chars = overlap_tokens * _CHARS_PER_TOKEN

    sections = _split_by_headings(text)
    chunks: list[DocumentChunk] = []
    ordinal = 0

    for heading_path, body in sections:
        body = body.strip()
        if not body:
            continue

        prefix = f"[{source_path}" + (f" > {heading_path}" if heading_path else "") + "]\n"

        if len(body) <= target_chars:
            content = prefix + body
            chunks.append(
                DocumentChunk(
                    chunk_id=_stable_chunk_id(source_path, ordinal, content),
                    text=content,
                    source_path=source_path,
                    heading_path=heading_path,
                )
            )
            ordinal += 1
            continue

        # Section is too long: split it on paragraph boundaries with overlap.
        for piece in _split_with_overlap(body, target_chars, overlap_chars):
            content = prefix + piece
            chunks.append(
                DocumentChunk(
                    chunk_id=_stable_chunk_id(source_path, ordinal, content),
                    text=content,
                    source_path=source_path,
                    heading_path=heading_path,
                )
            )
            ordinal += 1

    return chunks


def _split_by_headings(text: str) -> list[tuple[str, str]]:
    """Split markdown into ``(heading_breadcrumb, body)`` sections.

    Args:
        text: Document contents.

    Returns:
        Sections in document order. Content before the first heading is
        returned with an empty breadcrumb.
    """
    matches = list(_HEADING_RE.finditer(text))
    if not matches:
        return [("", text)]

    sections: list[tuple[str, str]] = []

    # Preamble before the first heading.
    preamble = text[: matches[0].start()].strip()
    if preamble:
        sections.append(("", preamble))

    # Stack of (level, title) tracking the current heading path.
    stack: list[tuple[int, str]] = []
    for index, match in enumerate(matches):
        level = len(match.group(1))
        title = match.group(2).strip()

        # Pop headings at or below this level - they are now closed.
        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, title))

        start = match.end()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        body = text[start:end].strip()

        breadcrumb = " > ".join(entry[1] for entry in stack)
        sections.append((breadcrumb, body))

    return sections


def _split_with_overlap(text: str, target_chars: int, overlap_chars: int) -> list[str]:
    """Split long text on paragraph boundaries, with overlap.

    Args:
        text: Text to split.
        target_chars: Approximate piece size.
        overlap_chars: Characters of trailing context to repeat.

    Returns:
        Pieces in order.
    """
    paragraphs = re.split(r"\n\s*\n", text)
    pieces: list[str] = []
    current = ""

    for paragraph in paragraphs:
        candidate = f"{current}\n\n{paragraph}" if current else paragraph
        if len(candidate) <= target_chars or not current:
            current = candidate
            continue
        pieces.append(current)
        # Carry the tail of the previous piece so a fact spanning the
        # boundary remains findable from either side.
        tail = current[-overlap_chars:] if overlap_chars else ""
        current = f"{tail}\n\n{paragraph}" if tail else paragraph

    if current:
        pieces.append(current)
    return pieces


class IncidentIndex:
    """Searchable index over historical incidents.

    One chunk per incident. Structured fields stay in metadata so they can be
    used as exact pre-filters rather than being blurred into the embedding.

    Args:
        embedder: Dense provider; omit for BM25-only.
        dense_weight: Fusion weight for the dense half.
        sparse_weight: Fusion weight for the sparse half.
    """

    def __init__(
        self,
        embedder: Embedder | None = None,
        *,
        dense_weight: float = 0.6,
        sparse_weight: float = 0.4,
    ) -> None:
        """Create an empty incident index."""
        self._retriever = HybridRetriever(
            embedder, dense_weight=dense_weight, sparse_weight=sparse_weight
        )

    def __len__(self) -> int:
        """Number of indexed incidents.

        Returns:
            Incident count.
        """
        return len(self._retriever)

    @staticmethod
    def _searchable_text(incident: IncidentRecord) -> str:
        """Build the text to index for an incident.

        Includes the error code and description plus - when present - the root
        cause and resolution notes. Those last two are what make a historical
        match *useful* rather than merely interesting, so they are searchable
        too: an engineer describing a symptom should be able to find the
        incident whose *fix* mentions it.

        Args:
            incident: The incident to index.

        Returns:
            Concatenated searchable text.
        """
        parts = [incident.error_code, incident.error_description]
        if incident.root_cause:
            parts.append(f"Root cause: {incident.root_cause}")
        if incident.resolution_notes:
            parts.append(f"Resolution: {incident.resolution_notes}")
        return "\n".join(part for part in parts if part)

    def index_incidents(self, incidents: Iterable[IncidentRecord]) -> int:
        """Add or refresh incidents in the index.

        Args:
            incidents: Incidents to index.

        Returns:
            Number indexed.
        """
        batch: list[tuple[str, str, str, dict[str, object]]] = []
        for incident in incidents:
            batch.append(
                (
                    incident.incident_id,
                    self._searchable_text(incident),
                    incident.incident_id,
                    {
                        "component": incident.component.value,
                        "status": incident.status.value,
                        "error_code": incident.error_code,
                        "fingerprint": incident.fingerprint or "",
                    },
                )
            )

        self._retriever.add_batch(batch)
        logger.info("Indexed %d incidents (dense=%s)", len(batch), self._retriever.dense_enabled)
        return len(batch)

    def search(
        self,
        query: str,
        *,
        top_k: int = 8,
        component: str | None = None,
        min_score: float = 0.0,
    ) -> list[RetrievedChunk]:
        """Find incidents similar to a query.

        Args:
            query: Error description to match against.
            top_k: Maximum results.
            component: Restrict to one component. Worth setting whenever the
                component is known - it both improves precision and shrinks
                the candidate set the model has to adjudicate.
            min_score: Drop results below this fused score.

        Returns:
            Matching incident chunks, best first.
        """
        metadata_filter = {"component": component} if component else None
        return self._retriever.search(
            query, top_k=top_k, metadata_filter=metadata_filter, min_score=min_score
        )

    def exists(self, incident_id: str) -> bool:
        """Check whether an incident id is indexed.

        Args:
            incident_id: Id to check.

        Returns:
            True if present.
        """
        return self._retriever.exists(incident_id)


class KnowledgeIndex:
    """Searchable index over runbooks, postmortems and architecture docs.

    This is the index that lets the RCA agent recommend a *fix* rather than
    merely observe a recurrence.

    Args:
        embedder: Dense provider; omit for BM25-only.
        chunk_target_tokens: Approximate chunk size.
        chunk_overlap_tokens: Overlap between size-split chunks.
        dense_weight: Fusion weight for the dense half.
        sparse_weight: Fusion weight for the sparse half.
    """

    def __init__(
        self,
        embedder: Embedder | None = None,
        *,
        chunk_target_tokens: int = 600,
        chunk_overlap_tokens: int = 80,
        dense_weight: float = 0.6,
        sparse_weight: float = 0.4,
    ) -> None:
        """Create an empty knowledge index."""
        self._retriever = HybridRetriever(
            embedder, dense_weight=dense_weight, sparse_weight=sparse_weight
        )
        self._chunk_target_tokens = chunk_target_tokens
        self._chunk_overlap_tokens = chunk_overlap_tokens

    def __len__(self) -> int:
        """Number of indexed chunks.

        Returns:
            Chunk count.
        """
        return len(self._retriever)

    def index_directory(
        self,
        root: Path,
        *,
        patterns: Sequence[str] = ("*.md", "*.markdown", "*.txt"),
    ) -> int:
        """Index every matching document under a directory.

        Args:
            root: Knowledge-base root.
            patterns: Glob patterns to include.

        Returns:
            Number of chunks indexed.
        """
        root = Path(root)
        if not root.exists():
            logger.warning("Knowledge base directory does not exist: %s", root)
            return 0

        paths: list[Path] = []
        for pattern in patterns:
            paths.extend(sorted(root.rglob(pattern)))

        total = 0
        for path in paths:
            try:
                content = path.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError) as exc:
                logger.warning("Could not read %s: %s", path, exc)
                continue
            total += self.index_document(content, str(path.relative_to(root)))

        logger.info(
            "Indexed %d chunks from %d documents (dense=%s)",
            total, len(paths), self._retriever.dense_enabled,
        )
        return total

    def index_document(self, content: str, source_path: str) -> int:
        """Chunk and index a single document.

        Args:
            content: Document text.
            source_path: Path recorded on each chunk.

        Returns:
            Number of chunks indexed.
        """
        chunks = chunk_markdown(
            content,
            source_path,
            target_tokens=self._chunk_target_tokens,
            overlap_tokens=self._chunk_overlap_tokens,
        )
        self._retriever.add_batch(
            [
                (
                    chunk.chunk_id,
                    chunk.text,
                    chunk.source_path,
                    {"heading": chunk.heading_path, "source_path": chunk.source_path},
                )
                for chunk in chunks
            ]
        )
        return len(chunks)

    def search(
        self,
        query: str,
        *,
        top_k: int = 6,
        min_score: float = 0.0,
    ) -> list[RetrievedChunk]:
        """Find knowledge-base chunks relevant to a query.

        Args:
            query: What to search for.
            top_k: Maximum results.
            min_score: Drop results below this fused score.

        Returns:
            Matching chunks, best first.
        """
        return self._retriever.search(query, top_k=top_k, min_score=min_score)

    def exists(self, chunk_id: str) -> bool:
        """Check whether a chunk id is indexed.

        Args:
            chunk_id: Id to check.

        Returns:
            True if present.
        """
        return self._retriever.exists(chunk_id)
