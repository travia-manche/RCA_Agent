"""Reading pipeline logs out of S3 (or a local directory).

Two readers behind one protocol:

* :class:`S3LogReader` - production, backed by boto3.
* :class:`LocalLogReader` - a directory on disk. Used by the evaluation
  harness and for local development, so the full pipeline runs end to end
  with no AWS account.

Both stream rather than buffer. A 2 GiB log file produced by a runaway retry
loop must not be loaded into memory, and the configured byte caps exist to
make that failure loud and early rather than an OOM thirty minutes in.
"""

from __future__ import annotations

import gzip
import io
import logging
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

logger = logging.getLogger(__name__)

# Extensions treated as gzip-compressed.
_GZIP_SUFFIXES = (".gz", ".gzip")

# Files that are never logs. Skipping them avoids wasting the per-run file
# budget on binaries and archives that the pre-filter could not parse anyway.
_SKIP_SUFFIXES = (
    ".jpg", ".jpeg", ".png", ".gif", ".pdf", ".zip", ".tar", ".parquet",
    ".avro", ".bin", ".so", ".dylib", ".class", ".jar", ".whl",
)


@dataclass(slots=True)
class LogFile:
    """One log file's contents plus provenance.

    Attributes:
        key: Identifier - the S3 key or relative path.
        content: Decoded text.
        size_bytes: Size of the *raw* object, before any decompression. This
            is what counts against the per-run budget, since it reflects what
            was actually transferred.
        truncated: Whether the file was cut short by the per-file cap.
    """

    key: str
    content: str
    size_bytes: int
    truncated: bool = False

    @property
    def lines(self) -> list[str]:
        """The content split into lines.

        Returns:
            Lines without trailing newlines.
        """
        return self.content.splitlines()


class LogReader(Protocol):
    """Interface implemented by every log source."""

    def list_keys(self, prefix: str) -> list[str]:
        """List candidate log object keys under a prefix.

        Args:
            prefix: Location to search.

        Returns:
            Keys in a stable order.
        """
        ...

    def read(self, key: str, max_bytes: int) -> LogFile:
        """Read one object, truncating at ``max_bytes``.

        Args:
            key: Object identifier from :meth:`list_keys`.
            max_bytes: Hard cap on bytes read.

        Returns:
            The file's contents.
        """
        ...


def _should_skip(key: str) -> bool:
    """Decide whether a key is obviously not a log file.

    Args:
        key: Object key or path.

    Returns:
        True if the extension indicates a binary or archive.
    """
    lowered = key.lower()
    # Strip a gzip suffix first so "app.log.gz" is judged on ".log".
    for suffix in _GZIP_SUFFIXES:
        if lowered.endswith(suffix):
            lowered = lowered[: -len(suffix)]
            break
    return lowered.endswith(_SKIP_SUFFIXES)


def _decode(raw: bytes, key: str) -> str:
    """Decode bytes to text, decompressing gzip when needed.

    Args:
        raw: Raw object bytes.
        key: Key, used to detect a gzip suffix.

    Returns:
        Decoded text. Undecodable bytes are replaced rather than raising -
        a log file with one bad byte should still be triaged, and the
        replacement character is harmless to the pre-filter's regexes.
    """
    data = raw
    if key.lower().endswith(_GZIP_SUFFIXES):
        try:
            data = gzip.decompress(raw)
        except (OSError, EOFError) as exc:
            # Truncating a gzip stream mid-member makes it undecompressable.
            # Fall back to the raw bytes so partial content is still usable.
            logger.warning("Could not decompress %s (%s); using raw bytes.", key, exc)
            data = raw
    return data.decode("utf-8", errors="replace")


class LocalLogReader:
    """Reads logs from a local directory.

    Used by the evaluation harness and for development, so the pipeline can
    run with no AWS dependency.

    Args:
        root: Directory that prefixes are resolved against.
    """

    def __init__(self, root: Path) -> None:
        """Store the root directory."""
        self.root = Path(root)

    def list_keys(self, prefix: str) -> list[str]:
        """List log files under a directory prefix.

        Args:
            prefix: Directory path relative to ``root``.

        Returns:
            Sorted paths relative to ``root``. Sorting keeps runs
            reproducible, which matters for the eval harness.
        """
        base = self.root / prefix
        if not base.exists():
            logger.warning("Log directory does not exist: %s", base)
            return []

        keys: list[str] = []
        for path in sorted(base.rglob("*")):
            if not path.is_file():
                continue
            key = str(path.relative_to(self.root))
            if _should_skip(key):
                continue
            keys.append(key)
        return keys

    def read(self, key: str, max_bytes: int) -> LogFile:
        """Read one local file.

        Args:
            key: Path relative to ``root``.
            max_bytes: Hard cap on bytes read.

        Returns:
            The file's contents, flagged as truncated if the cap was hit.
        """
        path = self.root / key
        size = path.stat().st_size
        with path.open("rb") as handle:
            raw = handle.read(max_bytes)
        return LogFile(
            key=key,
            content=_decode(raw, key),
            size_bytes=size,
            truncated=size > max_bytes,
        )


class S3LogReader:
    """Reads logs from S3.

    Args:
        bucket: Bucket name.
        client: Pre-built boto3 S3 client. Injectable for tests.
        region: AWS region, used only when constructing a default client.
        endpoint_url: Override for MinIO or LocalStack.
    """

    def __init__(
        self,
        bucket: str,
        client: object | None = None,
        region: str | None = None,
        endpoint_url: str | None = None,
    ) -> None:
        """Store connection parameters; the client is built lazily."""
        self.bucket = bucket
        self._client = client
        self._region = region
        self._endpoint_url = endpoint_url

    @property
    def client(self) -> object:
        """The boto3 S3 client, created on first use.

        Credentials come from the standard boto3 resolution chain
        (environment, shared config, instance role). They are deliberately not
        configurable here - application config is how AWS keys end up in git.

        Returns:
            A boto3 S3 client.

        Raises:
            RuntimeError: If boto3 is not installed.
        """
        if self._client is None:
            try:
                import boto3
            except ImportError as exc:  # pragma: no cover - environment issue
                raise RuntimeError(
                    "boto3 is required for S3 log reading. Install with: pip install -e ."
                ) from exc
            kwargs: dict[str, object] = {}
            if self._region:
                kwargs["region_name"] = self._region
            if self._endpoint_url:
                kwargs["endpoint_url"] = self._endpoint_url
            self._client = boto3.client("s3", **kwargs)
        return self._client

    def list_keys(self, prefix: str) -> list[str]:
        """List object keys under a prefix, following pagination.

        Args:
            prefix: S3 key prefix.

        Returns:
            Sorted keys, excluding directory placeholders and non-log files.
        """
        paginator = self.client.get_paginator("list_objects_v2")  # type: ignore[attr-defined]
        keys: list[str] = []
        for page in paginator.paginate(Bucket=self.bucket, Prefix=prefix):
            for obj in page.get("Contents", []):
                key = obj["Key"]
                # Zero-byte keys ending in "/" are console-created folders.
                if key.endswith("/"):
                    continue
                if _should_skip(key):
                    continue
                keys.append(key)
        return sorted(keys)

    def read(self, key: str, max_bytes: int) -> LogFile:
        """Read one S3 object, capping bytes transferred.

        Uses a ranged GET so the cap limits *network transfer*, not just
        memory. Downloading 2 GiB and then discarding most of it would make
        the cap pointless.

        Args:
            key: Object key.
            max_bytes: Hard cap on bytes read.

        Returns:
            The object's contents, flagged as truncated if the cap was hit.
        """
        head = self.client.head_object(Bucket=self.bucket, Key=key)  # type: ignore[attr-defined]
        size = int(head.get("ContentLength", 0))

        get_kwargs: dict[str, object] = {"Bucket": self.bucket, "Key": key}
        truncated = size > max_bytes
        if truncated:
            get_kwargs["Range"] = f"bytes=0-{max_bytes - 1}"

        response = self.client.get_object(**get_kwargs)  # type: ignore[attr-defined]
        raw = response["Body"].read()
        return LogFile(
            key=key,
            content=_decode(raw, key),
            size_bytes=size,
            truncated=truncated,
        )


@dataclass(slots=True)
class FetchSummary:
    """Totals for one fetch pass, recorded in the audit trail.

    Attributes:
        files_read: Files successfully read.
        bytes_read: Raw bytes accounted against the run budget.
        files_skipped: Files skipped for any reason.
        hit_file_limit: Whether the per-run file cap stopped the scan.
        hit_byte_limit: Whether the per-run byte cap stopped the scan.
        errors: Per-file error descriptions.
    """

    files_read: int = 0
    bytes_read: int = 0
    files_skipped: int = 0
    hit_file_limit: bool = False
    hit_byte_limit: bool = False
    errors: list[str] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        """Initialise the mutable default."""
        if self.errors is None:
            self.errors = []


def fetch_logs(
    reader: LogReader,
    prefix: str,
    *,
    max_files: int,
    max_bytes_per_file: int,
    max_total_bytes: int,
) -> tuple[list[LogFile], FetchSummary]:
    """Fetch every log under a prefix, respecting the configured caps.

    Caps are enforced as the scan proceeds rather than checked afterwards, so
    a pathological run stops early instead of consuming the whole budget and
    then reporting it.

    A single unreadable file is recorded and skipped rather than failing the
    run - one corrupt object should not block triage of the other forty.

    Args:
        reader: Source to read from.
        prefix: Location to scan.
        max_files: Per-run file cap.
        max_bytes_per_file: Per-file byte cap.
        max_total_bytes: Per-run byte cap.

    Returns:
        A ``(files, summary)`` tuple.
    """
    summary = FetchSummary()
    files: list[LogFile] = []

    keys = reader.list_keys(prefix)
    logger.info("Found %d candidate log objects under %s", len(keys), prefix)

    for key in keys:
        if len(files) >= max_files:
            summary.hit_file_limit = True
            summary.files_skipped += len(keys) - len(files)
            logger.warning("Per-run file limit (%d) reached; skipping remainder.", max_files)
            break

        if summary.bytes_read >= max_total_bytes:
            summary.hit_byte_limit = True
            summary.files_skipped += 1
            continue

        # Never let one file consume more than what remains of the run budget.
        remaining = max_total_bytes - summary.bytes_read
        per_file_cap = min(max_bytes_per_file, remaining)

        try:
            log_file = reader.read(key, per_file_cap)
        except Exception as exc:  # noqa: BLE001 - one bad object must not fail the run
            summary.errors.append(f"{key}: {type(exc).__name__}: {exc}")
            summary.files_skipped += 1
            logger.warning("Could not read %s: %s", key, exc)
            continue

        files.append(log_file)
        summary.files_read += 1
        summary.bytes_read += min(log_file.size_bytes, per_file_cap)

        if log_file.truncated:
            logger.warning(
                "Truncated %s at %d bytes (actual size %d).",
                key, per_file_cap, log_file.size_bytes,
            )

    return files, summary


def iter_lines(log_file: LogFile) -> Iterator[tuple[int, str]]:
    """Iterate a file's lines with 1-based numbers.

    Args:
        log_file: The file to iterate.

    Yields:
        ``(line_number, line)`` pairs.
    """
    for index, line in enumerate(io.StringIO(log_file.content), start=1):
        yield index, line.rstrip("\n")
