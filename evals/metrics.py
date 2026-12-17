"""Evaluation metrics.

Per-node metrics, because a single end-to-end score tells you the system got
worse without telling you which agent regressed.

Two metrics here matter more than overall accuracy, and both exist to counter
a specific failure mode that naive accuracy actively rewards:

* **Calibration** (:func:`calibration`). A system that is 60% accurate when it
  claims 0.9 confidence is more dangerous than one that is 50% accurate and
  says so, because the confidence score is what gates auto-approval. If
  calibration is poor, the auto-approve threshold is meaningless and the
  safety net is gone.

* **Abstention** (:func:`abstention`). Scoring ``INSUFFICIENT_EVIDENCE`` as a
  *pass* when the evidence genuinely did not determine the cause. Without
  this, every round of prompt tuning quietly pushes the system toward
  confident guessing, since a guess sometimes scores and an honest "I don't
  know" never does.

Pure stdlib so the harness runs anywhere.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field


@dataclass(slots=True)
class ClassificationMetrics:
    """Precision, recall and F1 for a single label set.

    Attributes:
        true_positives: Correctly predicted positives.
        false_positives: Predicted positive, actually negative.
        false_negatives: Missed positives.
    """

    true_positives: int = 0
    false_positives: int = 0
    false_negatives: int = 0

    @property
    def precision(self) -> float:
        """Share of predicted positives that were correct.

        Returns:
            Precision in ``[0, 1]``; 1.0 when nothing was predicted (vacuous
            but conventional, and avoids a divide-by-zero in reporting).
        """
        predicted = self.true_positives + self.false_positives
        return self.true_positives / predicted if predicted else 1.0

    @property
    def recall(self) -> float:
        """Share of actual positives that were found.

        Returns:
            Recall in ``[0, 1]``; 1.0 when there were no positives to find.
        """
        actual = self.true_positives + self.false_negatives
        return self.true_positives / actual if actual else 1.0

    @property
    def f1(self) -> float:
        """Harmonic mean of precision and recall.

        Returns:
            F1 in ``[0, 1]``; 0.0 when both are zero.
        """
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if (p + r) else 0.0

    def summary(self) -> str:
        """One-line description.

        Returns:
            e.g. ``"P=0.92 R=0.88 F1=0.90 (tp=22 fp=2 fn=3)"``.
        """
        return (
            f"P={self.precision:.2f} R={self.recall:.2f} F1={self.f1:.2f} "
            f"(tp={self.true_positives} fp={self.false_positives} "
            f"fn={self.false_negatives})"
        )


@dataclass(slots=True)
class AccuracyMetrics:
    """Simple correct-out-of-total accuracy.

    Attributes:
        correct: Number correct.
        total: Number scored.
        errors: Descriptions of individual mismatches, for debugging.
    """

    correct: int = 0
    total: int = 0
    errors: list[str] = field(default_factory=list)

    @property
    def accuracy(self) -> float:
        """Fraction correct.

        Returns:
            Accuracy in ``[0, 1]``; 0.0 when nothing was scored.
        """
        return self.correct / self.total if self.total else 0.0

    def record(self, is_correct: bool, detail: str = "") -> None:
        """Record one judgement.

        Args:
            is_correct: Whether the prediction was right.
            detail: Description, stored when incorrect.
        """
        self.total += 1
        if is_correct:
            self.correct += 1
        elif detail:
            self.errors.append(detail)

    def summary(self) -> str:
        """One-line description.

        Returns:
            e.g. ``"0.87 (26/30)"``.
        """
        return f"{self.accuracy:.2f} ({self.correct}/{self.total})"


@dataclass(slots=True)
class CalibrationBucket:
    """Accuracy within one confidence band.

    Attributes:
        lower: Inclusive lower bound.
        upper: Exclusive upper bound (inclusive for the top bucket).
        correct: Correct predictions in this band.
        total: Predictions in this band.
    """

    lower: float
    upper: float
    correct: int = 0
    total: int = 0

    @property
    def accuracy(self) -> float:
        """Observed accuracy in this band.

        Returns:
            Accuracy in ``[0, 1]``; 0.0 when the bucket is empty.
        """
        return self.correct / self.total if self.total else 0.0

    @property
    def midpoint(self) -> float:
        """Centre of the band, used as the predicted probability.

        Returns:
            The midpoint.
        """
        return (self.lower + self.upper) / 2

    @property
    def gap(self) -> float:
        """Signed difference between claimed and observed accuracy.

        Returns:
            Positive when the system is overconfident, negative when it is
            underconfident. Overconfidence is the dangerous direction: it is
            what lets a wrong answer through an auto-approve threshold.
        """
        return self.midpoint - self.accuracy


@dataclass(slots=True)
class CalibrationReport:
    """Calibration across confidence bands.

    Attributes:
        buckets: Per-band results.
        expected_calibration_error: Sample-weighted mean absolute gap.
    """

    buckets: list[CalibrationBucket] = field(default_factory=list)
    expected_calibration_error: float = 0.0

    @property
    def overconfident_bands(self) -> list[CalibrationBucket]:
        """Bands where claimed confidence materially exceeds accuracy.

        Returns:
            Non-empty buckets with a gap above 0.1, which is the point at
            which an auto-approve threshold set from these numbers starts
            admitting wrong answers at a noticeable rate.
        """
        return [b for b in self.buckets if b.total > 0 and b.gap > 0.1]

    def summary(self) -> str:
        """Multi-line description.

        Returns:
            A per-band table plus the overall calibration error.
        """
        lines = [f"Expected calibration error: {self.expected_calibration_error:.3f}"]
        for bucket in self.buckets:
            if bucket.total == 0:
                continue
            marker = "  <-- overconfident" if bucket.gap > 0.1 else ""
            lines.append(
                f"  [{bucket.lower:.1f}-{bucket.upper:.1f})  "
                f"n={bucket.total:<4} accuracy={bucket.accuracy:.2f}"
                f"  gap={bucket.gap:+.2f}{marker}"
            )
        return "\n".join(lines)


def calibration(
    predictions: list[tuple[float, bool]],
    bucket_count: int = 5,
) -> CalibrationReport:
    """Measure whether stated confidence matches observed accuracy.

    Args:
        predictions: ``(confidence, was_correct)`` pairs.
        bucket_count: How many equal-width confidence bands to use.

    Returns:
        A :class:`CalibrationReport`.

    Examples:
        >>> report = calibration([(0.9, True), (0.9, False), (0.1, False)])
        >>> report.expected_calibration_error > 0
        True
    """
    width = 1.0 / bucket_count
    buckets = [
        CalibrationBucket(lower=i * width, upper=(i + 1) * width) for i in range(bucket_count)
    ]

    for confidence, was_correct in predictions:
        clamped = max(0.0, min(1.0, confidence))
        # The top bucket is inclusive at 1.0 so a perfect-confidence
        # prediction lands somewhere rather than being dropped.
        index = min(int(clamped / width), bucket_count - 1)
        buckets[index].total += 1
        if was_correct:
            buckets[index].correct += 1

    total = sum(bucket.total for bucket in buckets)
    error = (
        sum(bucket.total * abs(bucket.gap) for bucket in buckets) / total if total else 0.0
    )

    return CalibrationReport(buckets=buckets, expected_calibration_error=error)


@dataclass(slots=True)
class AbstentionReport:
    """How well the system abstains when it should.

    Attributes:
        correct_abstentions: Abstained and the cause was genuinely undetermined.
        missed_abstentions: Claimed a cause when it should have abstained -
            the dangerous direction, since a confident wrong answer sends an
            engineer down the wrong path.
        over_abstentions: Abstained when the cause was determinable.
        correct_resolutions: Claimed a cause and was right to.
    """

    correct_abstentions: int = 0
    missed_abstentions: int = 0
    over_abstentions: int = 0
    correct_resolutions: int = 0

    @property
    def total(self) -> int:
        """Number of cases scored.

        Returns:
            Sum of all four categories.
        """
        return (
            self.correct_abstentions
            + self.missed_abstentions
            + self.over_abstentions
            + self.correct_resolutions
        )

    @property
    def accuracy(self) -> float:
        """Share of cases where the abstain/resolve decision was right.

        Returns:
            Accuracy in ``[0, 1]``.
        """
        correct = self.correct_abstentions + self.correct_resolutions
        return correct / self.total if self.total else 0.0

    def summary(self) -> str:
        """Multi-line description.

        Returns:
            A breakdown of all four categories.
        """
        return "\n".join(
            [
                f"Abstention decision accuracy: {self.accuracy:.2f} "
                f"({self.correct_abstentions + self.correct_resolutions}/{self.total})",
                f"  correct abstentions : {self.correct_abstentions}",
                f"  correct resolutions : {self.correct_resolutions}",
                f"  MISSED abstentions  : {self.missed_abstentions}  "
                f"(claimed a cause it could not support)",
                f"  over-abstentions    : {self.over_abstentions}  "
                f"(gave up on a determinable cause)",
            ]
        )


def abstention(cases: list[tuple[bool, bool]]) -> AbstentionReport:
    """Score abstention decisions.

    Args:
        cases: ``(did_abstain, should_have_abstained)`` pairs.

    Returns:
        An :class:`AbstentionReport`.
    """
    report = AbstentionReport()
    for did_abstain, should_abstain in cases:
        if did_abstain and should_abstain:
            report.correct_abstentions += 1
        elif did_abstain and not should_abstain:
            report.over_abstentions += 1
        elif not did_abstain and should_abstain:
            report.missed_abstentions += 1
        else:
            report.correct_resolutions += 1
    return report


def recall_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    """Fraction of relevant items appearing in the top ``k`` results.

    Args:
        retrieved: Retrieved ids, best first.
        relevant: Ids that should have been retrieved.
        k: Cut-off.

    Returns:
        Recall in ``[0, 1]``; 1.0 when nothing was relevant.
    """
    if not relevant:
        return 1.0
    found = set(retrieved[:k]) & relevant
    return len(found) / len(relevant)


def false_positive_rate(predicted: set[str], actual: set[str]) -> float:
    """Share of predictions that were not actually correct.

    Used for incident matching, where this matters more than recall: a wrong
    match feeds a confident, wrong history into root-cause analysis, whereas
    a missed match merely means the finding is treated as new.

    Args:
        predicted: Ids the system endorsed.
        actual: Ids that genuinely matched.

    Returns:
        False-positive rate in ``[0, 1]``; 0.0 when nothing was predicted.
    """
    if not predicted:
        return 0.0
    return len(predicted - actual) / len(predicted)


def brier_score(predictions: list[tuple[float, bool]]) -> float:
    """Mean squared error between confidence and outcome.

    A single-number companion to :func:`calibration`. Lower is better; 0.25
    is what you get by always predicting 0.5.

    Args:
        predictions: ``(confidence, was_correct)`` pairs.

    Returns:
        The Brier score; 0.0 for an empty input.
    """
    if not predictions:
        return 0.0
    return sum(
        (confidence - (1.0 if correct else 0.0)) ** 2 for confidence, correct in predictions
    ) / len(predictions)


def mean(values: list[float]) -> float:
    """Arithmetic mean, tolerating an empty list.

    Args:
        values: Numbers to average.

    Returns:
        The mean, or 0.0 when empty.
    """
    return sum(values) / len(values) if values else 0.0


def stdev(values: list[float]) -> float:
    """Population standard deviation, tolerating short lists.

    Args:
        values: Numbers.

    Returns:
        The standard deviation, or 0.0 when fewer than two values.
    """
    if len(values) < 2:
        return 0.0
    average = mean(values)
    return math.sqrt(sum((value - average) ** 2 for value in values) / len(values))
