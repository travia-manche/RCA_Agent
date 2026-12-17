"""Deterministic log pre-filtering: the stage that makes everything else affordable.

A production log file is mostly INFO noise. Sending it all to a model is slow,
expensive, and - importantly - *worse* for accuracy, because the signal drowns.
This module reduces a raw log to a handful of deduplicated error clusters
before any model is involved. In practice that is a 100 MB to 50 KB reduction.

Four steps:

1. **Detect** - regex for error markers and stack-trace openings.
2. **Window** - capture N lines before and M lines after each hit, merging
   overlapping windows so a single failure is one excerpt rather than five.
3. **Normalise** - strip the parts that vary between otherwise-identical
   errors: timestamps, UUIDs, hex addresses, line numbers, durations. What
   remains is the error's shape.
4. **Fingerprint and group** - hash the normalised text. A retry loop that
   emitted the same stack trace 4,000 times becomes one cluster with
   ``occurrence_count=4000``.

Occurrence count is preserved rather than discarded because volume is genuine
signal: the same error firing 5,000 times is more urgent than firing once.

Pure stdlib, so the cost-critical logic is testable in a bare interpreter.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field

# ---------------------------------------------------------------------------
# Error detection
# ---------------------------------------------------------------------------

# Ordered most-specific first; the first match wins and names the cluster.
# Keep these conservative: a false positive costs one wasted excerpt, while a
# false negative means a real failure is never triaged.
ERROR_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "fatal",
        re.compile(r"\b(?:FATAL|CRITICAL|PANIC|EMERG(?:ENCY)?)\b"),
    ),
    (
        "exception",
        re.compile(
            r"\b\w+(?:Exception|Error)\b"          # NullPointerException, ValueError
            r"|\bTraceback \(most recent call last\)"
            r"|\bpanic:"                            # Go
            r"|\bthread '.*' panicked"              # Rust
        ),
    ),
    (
        "error_level",
        re.compile(r"(?:^|\s|\[|\|)(?:ERROR|ERR|SEVERE)(?:\s|\]|\||:)"),
    ),
    (
        "connection",
        re.compile(
            r"\b(?:ECONNREFUSED|ECONNRESET|ETIMEDOUT|EHOSTUNREACH|ENOTFOUND"
            r"|connection\s+(?:refused|reset|timed?\s*out|closed|failed)"
            r"|could\s+not\s+connect|unable\s+to\s+connect)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "timeout",
        re.compile(r"\b(?:timed?\s*out|timeout\s+(?:exceeded|expired|after)|deadline\s+exceeded)\b",
                   re.IGNORECASE),
    ),
    (
        "permission",
        re.compile(
            r"\b(?:access\s+denied|permission\s+denied|unauthori[sz]ed|forbidden"
            r"|EACCES|EPERM|403\s+Forbidden|401\s+Unauthori[sz]ed)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "resource",
        re.compile(
            r"\b(?:out\s+of\s+memory|OOM(?:Killed)?|ENOSPC|no\s+space\s+left"
            r"|too\s+many\s+open\s+files|EMFILE|pool\s+exhausted"
            r"|resource\s+(?:exhausted|unavailable)|quota\s+exceeded)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "http_5xx",
        re.compile(r"\b(?:HTTP/\d\.\d\s+)?5\d{2}\b(?:\s+(?:Internal|Bad|Service|Gateway))?"),
    ),
    (
        "process_signal",
        re.compile(r"\b(?:SIGKILL|SIGSEGV|SIGABRT|SIGTERM|core\s+dumped|killed|segfault)\b",
                   re.IGNORECASE),
    ),
    (
        "failure_verb",
        re.compile(r"\b(?:failed\s+to|failure\s+in|aborted|crashed|rejected)\b", re.IGNORECASE),
    ),
]

# Lines that continue a stack trace. These are swallowed into the preceding
# excerpt rather than treated as new detections, so one exception yields one
# excerpt instead of forty.
STACK_CONTINUATION = re.compile(
    r"^\s+(?:at\s+\S|File\s+\"|\.{3}\s|\w+\.\w+|Caused by:|\|\s)"
    r"|^\s*\.\.\.\s+\d+\s+more\s*$"
)

# Suppress common benign lines that would otherwise trip "failure_verb" or
# "error_level" - health-check chatter and retry notices that resolved.
BENIGN_SUPPRESSIONS = [
    re.compile(r"\b(?:0 errors?|no errors? (?:found|detected)|error[_\s]?count[=:]\s*0)\b",
               re.IGNORECASE),
    re.compile(r"\bretry (?:succeeded|successful)\b", re.IGNORECASE),
    re.compile(r"\berror[_\s]?(?:rate|budget|handler|handling|log|page|boundary)\b",
               re.IGNORECASE),
]


# ---------------------------------------------------------------------------
# Normalisation
# ---------------------------------------------------------------------------

# Applied in order. Each replaces a class of volatile token with a stable
# placeholder so that two instances of the same error hash identically.
NORMALIZERS: list[tuple[re.Pattern[str], str]] = [
    # ISO-8601 and common log timestamps.
    (re.compile(r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:[.,]\d+)?(?:Z|[+-]\d{2}:?\d{2})?"),
     "<TS>"),
    (re.compile(r"\b\d{2}/\w{3}/\d{4}(?::\d{2}){3}\b"), "<TS>"),       # Apache
    (re.compile(r"\b\w{3}\s+\d{1,2}\s+\d{2}:\d{2}:\d{2}\b"), "<TS>"),  # syslog
    (re.compile(r"\b\d{2}:\d{2}:\d{2}(?:[.,]\d+)?\b"), "<TIME>"),
    # Identifiers.
    (re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b",
                re.IGNORECASE), "<UUID>"),
    (re.compile(r"\b0x[0-9a-fA-F]{4,}\b"), "<ADDR>"),
    (re.compile(r"\b[0-9a-f]{32,}\b", re.IGNORECASE), "<HASH>"),
    # Source locations - the *file* matters, the line number usually does not.
    (re.compile(r"(?<=:)\d+(?=:|\b)"), "<LINE>"),
    (re.compile(r"\bline\s+\d+\b", re.IGNORECASE), "line <LINE>"),
    # Volatile numerics.
    (re.compile(r"\b\d+(?:\.\d+)?\s*(?:ms|milliseconds?|seconds?|secs?|minutes?|mins?)\b",
                re.IGNORECASE), "<DURATION>"),
    (re.compile(r"\b\d+(?:\.\d+)?\s*(?:[KMGT]i?B|bytes?)\b", re.IGNORECASE), "<SIZE>"),
    (re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}(?::\d+)?\b"), "<IP>"),
    (re.compile(r"\bpid[=\s:]+\d+\b", re.IGNORECASE), "pid=<PID>"),
    (re.compile(r"\bthread[=\s:-]+[\w\-]+\b", re.IGNORECASE), "thread=<THREAD>"),
    # Any remaining standalone integer of 3+ digits. Short numbers are kept
    # because they are often meaningful (HTTP 503, pool size 20).
    (re.compile(r"\b\d{3,}\b"), "<NUM>"),
]


@dataclass(slots=True)
class DetectedError:
    """A single error hit before windowing and grouping.

    Attributes:
        line_index: Zero-based index of the matching line.
        pattern_name: Which detector fired.
        line: The raw matching line.
        signature: Fingerprint of the normalised detection line. Used to tell
            a *repeat* of one error from a *cascade* of different errors, which
            is what decides whether two adjacent windows may merge.
    """

    line_index: int
    pattern_name: str
    line: str
    signature: str = ""


@dataclass(slots=True)
class RawExcerpt:
    """A windowed block of log lines around one or more detections.

    Attributes:
        source_file: Where the lines came from.
        start_line: 1-based first line number.
        end_line: 1-based last line number.
        lines: The raw lines in the window.
        pattern_name: Detector that opened this window.
        signature: Fingerprint of the detection line that *opened* this
            window. Clusters are grouped by this - see
            :func:`cluster_excerpts` for why the opening detection, rather
            than the whole window, is the right identity.
    """

    source_file: str
    start_line: int
    end_line: int
    lines: list[str]
    pattern_name: str
    signature: str = ""

    @property
    def text(self) -> str:
        """The window as a single string.

        Returns:
            Newline-joined lines.
        """
        return "\n".join(self.lines)


@dataclass(slots=True)
class RawCluster:
    """Excerpts sharing a fingerprint - the same error repeated.

    Attributes:
        fingerprint: Hash of the normalised text.
        normalized_text: The canonical form used for hashing, kept for debugging.
        excerpts: Every excerpt in the group.
        pattern_name: Detector that fired.
    """

    fingerprint: str
    normalized_text: str
    excerpts: list[RawExcerpt] = field(default_factory=list)
    pattern_name: str = ""

    @property
    def occurrence_count(self) -> int:
        """How many times this error appeared.

        Returns:
            Number of excerpts in the group.
        """
        return len(self.excerpts)

    @property
    def representative(self) -> RawExcerpt:
        """The excerpt that stands for the group.

        Returns:
            The first excerpt - earliest occurrence, which is usually the one
            with the most useful surrounding context (later repeats often land
            mid-retry-storm).
        """
        return self.excerpts[0]

    @property
    def source_files(self) -> list[str]:
        """Distinct files this error appeared in.

        Returns:
            Sorted unique file names. An error spanning several files is a
            useful signal of a systemic rather than local problem.
        """
        return sorted({e.source_file for e in self.excerpts})


def is_suppressed(line: str) -> bool:
    """Check whether a line matches a known-benign pattern.

    Lines like ``"error_count=0"`` or ``"retry succeeded"`` contain error
    keywords without describing a failure.

    Args:
        line: The raw log line.

    Returns:
        True if the line should not count as a detection.
    """
    return any(pattern.search(line) for pattern in BENIGN_SUPPRESSIONS)


def detect_errors(lines: list[str]) -> list[DetectedError]:
    """Find error-indicating lines in a log.

    Stack-trace continuation lines are skipped so that a 40-frame traceback
    produces one detection rather than forty.

    Args:
        lines: The log file split into lines.

    Returns:
        Detections in file order.
    """
    detections: list[DetectedError] = []
    previous_was_error = False

    for index, line in enumerate(lines):
        # A continuation of the error we already detected - absorb it.
        if previous_was_error and STACK_CONTINUATION.match(line):
            continue

        if is_suppressed(line):
            previous_was_error = False
            continue

        matched_name: str | None = None
        for name, pattern in ERROR_PATTERNS:
            if pattern.search(line):
                matched_name = name
                break

        if matched_name is not None:
            detections.append(
                DetectedError(
                    line_index=index,
                    pattern_name=matched_name,
                    line=line,
                    # Signature of this line alone (not the whole window), so
                    # repeats of one error can be told apart from a cascade of
                    # genuinely different errors. See build_excerpts.
                    signature=fingerprint(normalize_for_fingerprint(line)),
                )
            )
            previous_was_error = True
        else:
            previous_was_error = False

    return detections


def build_excerpts(
    lines: list[str],
    detections: list[DetectedError],
    source_file: str,
    *,
    before: int = 5,
    after: int = 15,
) -> list[RawExcerpt]:
    """Expand detections into context windows, merging genuine cascades only.

    Merging is conditional, and the condition is the whole point of this
    function.

    A single failure typically trips several *different* detectors on adjacent
    lines - ``ERROR`` then ``Exception`` then ``failed to``. Those should merge
    into one excerpt describing one event.

    A retry storm is the opposite case: the *same* error repeated hundreds of
    times, each repeat within the previous one's context window. Merging those
    produces one enormous excerpt and destroys deduplication - the thing that
    makes this pipeline affordable. Sixty occurrences of a pool-exhaustion
    error must stay sixty excerpts so they collapse into one cluster with
    ``occurrence_count=60``, not one 257-line excerpt with a count of 1.

    The rule: merge overlapping windows only when the detections have
    *different* signatures. Same signature means a repeat; keep it separate.

    Args:
        lines: The full log, split into lines.
        detections: Output of :func:`detect_errors`.
        source_file: Name recorded on each excerpt.
        before: Context lines to include before a detection.
        after: Context lines to include after a detection.

    Returns:
        Excerpts in file order. Repeats of one error remain distinct; windows
        for a cascade of different errors are merged. Excerpts may overlap
        when repeats are closer together than the window width - that is
        intended, since each repeat is independently a real occurrence.
    """
    if not detections:
        return []

    excerpts: list[RawExcerpt] = []

    # Accumulator for the window currently being built.
    current_start = max(0, detections[0].line_index - before)
    current_end = min(len(lines) - 1, detections[0].line_index + after)
    current_name = detections[0].pattern_name
    # Signatures already folded into the current window, so a third distinct
    # error can join a two-error cascade but a repeat of either cannot.
    current_signatures = {detections[0].signature}
    # Signature of the detection that *opened* this window. This - not the set
    # of everything the window happens to contain - is the excerpt's identity.
    # Keying on the whole window would mean the same error clusters
    # differently depending on what followed it, which undercounts
    # occurrences; volume is signal the routing table depends on.
    current_opening_signature = detections[0].signature

    def flush(start: int, end: int, name: str, opening_signature: str) -> None:
        """Emit the accumulated window as an excerpt.

        Args:
            start: Zero-based first line of the window.
            end: Zero-based last line of the window.
            name: Detector that opened the window.
            opening_signature: Signature of the detection that opened it.
        """
        excerpts.append(
            RawExcerpt(
                source_file=source_file,
                start_line=start + 1,  # 1-based for human consumption
                end_line=end + 1,
                lines=lines[start : end + 1],
                pattern_name=name,
                signature=opening_signature,
            )
        )

    for detection in detections[1:]:
        start = max(0, detection.line_index - before)
        end = min(len(lines) - 1, detection.line_index + after)

        overlaps = start <= current_end + 1
        is_repeat = detection.signature in current_signatures

        if overlaps and not is_repeat:
            # A different error inside the current window: genuine cascade.
            # Extend, keeping the opening detector's name and signature -
            # the window is still "that error, plus what followed".
            current_end = max(current_end, end)
            current_signatures.add(detection.signature)
            continue

        # Either a repeat of an error already in this window, or a window that
        # does not overlap. Close the current excerpt and start a new one.
        flush(current_start, current_end, current_name, current_opening_signature)
        current_start, current_end = start, end
        current_name = detection.pattern_name
        current_signatures = {detection.signature}
        current_opening_signature = detection.signature

    flush(current_start, current_end, current_name, current_opening_signature)
    return excerpts


def normalize_for_fingerprint(text: str) -> str:
    """Reduce error text to its stable shape.

    Strips every token that varies between occurrences of the same error so
    that two instances hash identically.

    Args:
        text: Raw excerpt text.

    Returns:
        Normalised text: placeholders substituted, whitespace collapsed,
        lowercased.

    Examples:
        >>> a = normalize_for_fingerprint("2024-01-01T10:00:00 ERROR took 523ms")
        >>> b = normalize_for_fingerprint("2024-06-12T03:11:42 ERROR took 7ms")
        >>> a == b
        True
    """
    result = text
    for pattern, replacement in NORMALIZERS:
        result = pattern.sub(replacement, result)
    # Collapse whitespace so indentation differences do not split a cluster.
    result = re.sub(r"\s+", " ", result).strip().lower()
    return result


def fingerprint(normalized_text: str) -> str:
    """Hash normalised text into a stable cluster key.

    Args:
        normalized_text: Output of :func:`normalize_for_fingerprint`.

    Returns:
        A 16-character hex digest - short enough to read in a log line, long
        enough that collisions are not a practical concern at the scale of one
        organisation's incident history.
    """
    return hashlib.sha256(normalized_text.encode("utf-8")).hexdigest()[:16]


def cluster_excerpts(excerpts: list[RawExcerpt]) -> list[RawCluster]:
    """Group excerpts by their detection signature.

    Grouping keys on :attr:`RawExcerpt.signature` - a hash of the *detection
    lines* - rather than a hash of the full window text. This matters: two
    occurrences of the same error carry different amounts of surrounding
    context depending on what else was happening nearby, so hashing the window
    splits one logical error across several clusters. Hashing the detection
    lines groups them correctly regardless of their neighbourhood.

    Excerpts produced before signatures existed (or by a caller constructing
    them directly) fall back to hashing the normalised window text.

    Args:
        excerpts: Excerpts from one or more files.

    Returns:
        Clusters sorted by occurrence count, descending - the loudest error
        first, which is the order a human would want to read them in.
    """
    groups: dict[str, RawCluster] = {}

    for excerpt in excerpts:
        normalized = normalize_for_fingerprint(excerpt.text)
        # Prefer the detection-line signature; fall back to window text.
        key = excerpt.signature or fingerprint(normalized)
        cluster = groups.get(key)
        if cluster is None:
            cluster = RawCluster(
                fingerprint=key,
                normalized_text=normalized,
                pattern_name=excerpt.pattern_name,
            )
            groups[key] = cluster
        cluster.excerpts.append(excerpt)

    return sorted(groups.values(), key=lambda c: c.occurrence_count, reverse=True)


def prefilter_lines(
    lines: list[str],
    source_file: str,
    *,
    before: int = 5,
    after: int = 15,
) -> list[RawExcerpt]:
    """Run detection and windowing over one file's lines.

    Args:
        lines: The file split into lines.
        source_file: Name recorded on each excerpt.
        before: Context lines before each detection.
        after: Context lines after each detection.

    Returns:
        Non-overlapping excerpts; empty when the file contains no errors.
    """
    detections = detect_errors(lines)
    return build_excerpts(lines, detections, source_file, before=before, after=after)


def prefilter_text(
    text: str,
    source_file: str,
    *,
    before: int = 5,
    after: int = 15,
) -> list[RawExcerpt]:
    """Convenience wrapper over :func:`prefilter_lines` for a whole string.

    Args:
        text: Entire file contents.
        source_file: Name recorded on each excerpt.
        before: Context lines before each detection.
        after: Context lines after each detection.

    Returns:
        Non-overlapping excerpts.
    """
    return prefilter_lines(text.splitlines(), source_file, before=before, after=after)


def reduction_ratio(original_bytes: int, excerpts: list[RawExcerpt]) -> float:
    """Measure how much the pre-filter shrank the input.

    Worth logging per run: a ratio near 1.0 means the filter is not filtering,
    which usually indicates an unrecognised log format rather than a genuinely
    error-dense file.

    Args:
        original_bytes: Size of the raw input.
        excerpts: Resulting excerpts.

    Returns:
        Retained fraction in ``[0.0, 1.0]``; 0.0 when the input was empty.
    """
    if original_bytes <= 0:
        return 0.0
    kept = sum(len(e.text.encode("utf-8")) for e in excerpts)
    return min(1.0, kept / original_bytes)
