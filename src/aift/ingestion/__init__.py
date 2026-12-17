"""Log ingestion: fetching logs and reducing them to error clusters.

Two stages, in order:

1. :mod:`~aift.ingestion.s3_reader` - stream logs from S3 (or a local
   directory), enforcing hard byte and file caps.
2. :mod:`~aift.ingestion.prefilter` - detect errors, window them, normalise
   away volatile tokens, and group repeats into clusters.

Together these turn ~100 MB of raw log into ~5% of that in deduplicated
clusters. This happens before any model is involved and is what makes the
pipeline affordable; it also improves accuracy, since the signal is no longer
buried in INFO noise.
"""

from aift.ingestion.prefilter import (
    DetectedError,
    RawCluster,
    RawExcerpt,
    cluster_excerpts,
    detect_errors,
    fingerprint,
    normalize_for_fingerprint,
    prefilter_lines,
    prefilter_text,
    reduction_ratio,
)
from aift.ingestion.s3_reader import (
    FetchSummary,
    LocalLogReader,
    LogFile,
    LogReader,
    S3LogReader,
    fetch_logs,
)

__all__ = [
    "DetectedError",
    "FetchSummary",
    "LocalLogReader",
    "LogFile",
    "LogReader",
    "RawCluster",
    "RawExcerpt",
    "S3LogReader",
    "cluster_excerpts",
    "detect_errors",
    "fetch_logs",
    "fingerprint",
    "normalize_for_fingerprint",
    "prefilter_lines",
    "prefilter_text",
    "reduction_ratio",
]
