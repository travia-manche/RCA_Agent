"""Tests for the log pre-filter.

This stage decides what the model sees, so it governs both cost and accuracy.
The cases below pin the behaviour that is easy to regress - in particular the
cascade-versus-repeat distinction, which was wrong in the first implementation
and silently destroyed deduplication on retry storms.
"""

from __future__ import annotations

from aift.ingestion.prefilter import (
    cluster_excerpts,
    detect_errors,
    is_suppressed,
    normalize_for_fingerprint,
    prefilter_text,
    reduction_ratio,
)


def _storm_log(repeats: int = 60) -> str:
    """Build a log containing noise plus a repeated pool-exhaustion error.

    Args:
        repeats: How many times the error recurs.

    Returns:
        The log as a single string.
    """
    noise = [
        f"2024-06-12T03:0{i % 10}:11.{i:03d}Z INFO worker-{i % 4} "
        f"processed batch {1000 + i} in {40 + i}ms"
        for i in range(400)
    ]
    storm: list[str] = []
    for i in range(repeats):
        storm += [
            f"2024-06-12T03:1{i % 10}:{i % 60:02d}.{i:03d}Z ERROR pool "
            f"Connection pool exhausted: 20/20 active, waited {30000 + i * 13}ms",
            "    at com.acme.db.PoolManager.acquire(PoolManager.java:142)",
            "    at com.acme.svc.OrderProcessor.handle(OrderProcessor.java:88)",
            "    ... 14 more",
        ]
    return "\n".join(noise[:200] + storm + noise[200:])


class TestDetection:
    """Error detection and benign-line suppression."""

    def test_detects_common_error_shapes(self) -> None:
        """Each supported error style produces exactly one detection."""
        lines = [
            "INFO starting up",
            "2024-01-01 ERROR database unreachable",
            "INFO continuing",
            "java.lang.NullPointerException: boom",
            "INFO fine",
            "FATAL out of memory",
        ]
        detections = detect_errors(lines)
        assert len(detections) == 3
        assert [d.line_index for d in detections] == [1, 3, 5]

    def test_stack_trace_is_one_detection(self) -> None:
        """A multi-frame traceback must not fire once per frame."""
        lines = [
            "ERROR request failed",
            "    at com.acme.A.one(A.java:1)",
            "    at com.acme.B.two(B.java:2)",
            "    at com.acme.C.three(C.java:3)",
            "    ... 12 more",
        ]
        assert len(detect_errors(lines)) == 1

    def test_benign_lines_are_suppressed(self) -> None:
        """Lines containing error keywords but describing success are ignored."""
        assert is_suppressed("INFO health error_count=0 ok")
        assert is_suppressed("INFO retry succeeded after 2 attempts")
        assert is_suppressed("DEBUG error_rate below threshold")
        assert not is_suppressed("ERROR connection refused")

    def test_clean_log_yields_nothing(self) -> None:
        """A run with no failures produces no excerpts at all.

        This is the common case and must terminate the graph early rather than
        falling through into root-cause analysis.
        """
        clean = "\n".join(
            ["INFO all good", "INFO error_count=0", "INFO retry succeeded after 2 attempts"]
        )
        assert prefilter_text(clean, "clean.log") == []


class TestNormalization:
    """Volatile-token stripping used for fingerprinting."""

    def test_collapses_timestamps_durations_and_ids(self) -> None:
        """Two runs of the same error normalise to identical text."""
        first = normalize_for_fingerprint(
            "2024-01-01T10:00:00Z ERROR took 523ms id=7f3a9c2e-1111-2222-3333-444455556666"
        )
        second = normalize_for_fingerprint(
            "2024-06-12T03:11:42Z ERROR took 7ms id=aaaabbbb-9999-8888-7777-666655554444"
        )
        assert first == second

    def test_keeps_distinguishing_content(self) -> None:
        """Genuinely different errors must not normalise together."""
        a = normalize_for_fingerprint("ERROR connection refused to payments")
        b = normalize_for_fingerprint("ERROR connection refused to inventory")
        assert a != b


class TestCascadeVersusRepeat:
    """The distinction that makes deduplication work.

    A cascade of *different* errors should merge into one excerpt describing
    one event. A *repeat* of the same error must stay separate so the repeats
    collapse into a single cluster with an accurate occurrence count.
    """

    def test_distinct_errors_merge_into_one_excerpt(self) -> None:
        """Three different errors in quick succession are one event."""
        log = "\n".join(
            [
                "INFO startup ok",
                "2024-06-12T03:50:00.000Z ERROR api failed to reach upstream",
                "2024-06-12T03:50:00.100Z ERROR api ECONNREFUSED 10.0.0.5:8080",
                "2024-06-12T03:50:00.200Z FATAL api SIGABRT core dumped",
                "INFO done",
            ]
        )
        assert len(prefilter_text(log, "api.log")) == 1

    def test_adjacent_repeats_stay_separate(self) -> None:
        """Back-to-back repeats must not be swallowed into one excerpt."""
        log = "\n".join(["ERROR disk full"] * 3)
        excerpts = prefilter_text(log, "disk.log")
        clusters = cluster_excerpts(excerpts)
        assert len(excerpts) == 3
        assert len(clusters) == 1
        assert clusters[0].occurrence_count == 3

    def test_distant_repeats_cluster_together(self) -> None:
        """Repeats far apart in the file still form one cluster."""
        log = "\n".join(["ERROR disk full"] + ["INFO x"] * 50 + ["ERROR disk full"])
        clusters = cluster_excerpts(prefilter_text(log, "disk.log"))
        assert len(clusters) == 1
        assert clusters[0].occurrence_count == 2

    def test_retry_storm_collapses_to_one_cluster(self) -> None:
        """A 60-occurrence storm is one cluster with the count preserved.

        Regression test. The original implementation merged every overlapping
        window, turning the storm into a single 257-line excerpt with
        ``occurrence_count == 1`` - which both destroyed the volume signal and
        sent the whole storm to the model verbatim.
        """
        clusters = cluster_excerpts(prefilter_text(_storm_log(60), "worker.log"))
        storm = max(clusters, key=lambda c: c.occurrence_count)
        assert storm.occurrence_count == 60

    def test_trailing_cascade_does_not_split_a_cluster(self) -> None:
        """Repeats still cluster together when a different error follows.

        Regression test. Clusters were keyed on the combined signature of
        every detection in a window, so the last repeat before an unrelated
        FATAL line hashed differently from its predecessors and split off
        into its own cluster. The pool error below occurs four times and must
        report ``occurrence_count == 4``, not 3 - the routing table raises
        priority on volume, so an undercount silently downgrades tickets.
        """
        log = "\n".join(
            [
                "INFO starting",
                *[
                    f"2024-06-12T03:0{i}:00.000Z ERROR pool "
                    f"Connection pool exhausted: 20/20 active, waited {30000 + i}ms"
                    for i in range(4)
                ],
                "2024-06-12T03:31:02.001Z FATAL etl job failed after 27 retries",
            ]
        )
        clusters = cluster_excerpts(prefilter_text(log, "etl.log"))
        pool = max(clusters, key=lambda c: c.occurrence_count)
        assert pool.occurrence_count == 4


class TestCostReduction:
    """The pre-filter's reason for existing."""

    def test_model_payload_is_a_small_fraction_of_raw(self) -> None:
        """One representative per cluster should be a fraction of the input.

        The pipeline's economics assume roughly an order-of-magnitude
        reduction. A regression here raises cost without failing anything
        visibly, so it is asserted explicitly.
        """
        log = _storm_log(60)
        clusters = cluster_excerpts(prefilter_text(log, "worker.log"))
        raw_bytes = len(log.encode("utf-8"))
        sent_bytes = sum(len(c.representative.text.encode("utf-8")) for c in clusters)
        assert sent_bytes / raw_bytes < 0.15

    def test_reduction_ratio_handles_empty_input(self) -> None:
        """An empty file reports zero retention rather than dividing by zero."""
        assert reduction_ratio(0, []) == 0.0


class TestExcerptMetadata:
    """Line numbering and provenance carried on each excerpt."""

    def test_line_numbers_are_one_based(self) -> None:
        """Excerpt line numbers match what an engineer sees in an editor."""
        log = "\n".join(["ERROR first line is the error", "INFO after"])
        excerpt = prefilter_text(log, "x.log")[0]
        assert excerpt.start_line == 1
        assert excerpt.source_file == "x.log"

    def test_cluster_tracks_every_source_file(self) -> None:
        """An error spanning files is a signal of a systemic problem."""
        from aift.ingestion.prefilter import RawExcerpt

        shared = [
            RawExcerpt("a.log", 1, 1, ["ERROR same"], "error_level", signature="sig1"),
            RawExcerpt("b.log", 9, 9, ["ERROR same"], "error_level", signature="sig1"),
        ]
        cluster = cluster_excerpts(shared)[0]
        assert cluster.source_files == ["a.log", "b.log"]
