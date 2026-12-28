"""Tests for the scores, checked against examples worked out by hand."""

import math

import pytest

from landslide_detection.metrics import Counts, average_precision, best_cutoff, count_answers

# Six photos, from the highest score to the lowest.
LABELS = [1, 0, 1, 1, 0, 0]
SCORES = [0.9, 0.8, 0.7, 0.6, 0.3, 0.1]


def test_average_precision_worked_out_by_hand():
    # Landslides are at places 1, 3 and 4: precision 1/1, 2/3 and 3/4.
    assert average_precision(LABELS, SCORES) == pytest.approx((1 + 2 / 3 + 3 / 4) / 3)


def test_order_of_the_photos_does_not_matter():
    shuffled = [3, 0, 5, 1, 4, 2]
    labels = [LABELS[i] for i in shuffled]
    scores = [SCORES[i] for i in shuffled]

    assert average_precision(labels, scores) == average_precision(LABELS, SCORES)
    assert best_cutoff(labels, scores) == best_cutoff(LABELS, SCORES)


def test_perfect_and_worst_ranking():
    assert average_precision([1, 1, 0, 0], [4, 3, 2, 1]) == 1
    # Landslides at places 3 and 4: precision 1/3 and 2/4.
    assert average_precision([0, 0, 1, 1], [4, 3, 2, 1]) == pytest.approx((1 / 3 + 2 / 4) / 2)


@pytest.mark.parametrize("labels", [[1, 0, 0, 0], [0, 0, 0, 1]])
def test_equal_scores_give_the_share_of_landslides(labels):
    # A model that cannot tell photos apart must not gain from their order.
    assert average_precision(labels, [0.5] * 4) == 0.25


def test_counts_and_scores_at_a_cutoff():
    counts = count_answers(LABELS, SCORES, cutoff=0.7)  # Yes to the first three.

    assert counts == Counts(found=2, missed=1, false_alarms=1, correct_no=2)
    assert counts.accuracy == pytest.approx(4 / 6)
    assert counts.precision == pytest.approx(2 / 3)
    assert counts.recall == pytest.approx(2 / 3)
    assert counts.f1 == pytest.approx(2 / 3)


def test_precision_and_recall_are_not_swapped():
    counts = Counts(found=3, missed=1, false_alarms=7, correct_no=9)

    assert (counts.accuracy, counts.precision, counts.recall) == (0.6, 0.3, 0.75)
    assert counts.f1 == pytest.approx(2 * 0.3 * 0.75 / (0.3 + 0.75))


def test_always_answering_no():
    counts = count_answers(LABELS, SCORES, cutoff=1)

    assert (counts.accuracy, counts.precision, counts.recall, counts.f1) == (0.5, 0, 0, 0)


def test_best_cutoff_has_the_highest_f1():
    cutoff = best_cutoff(LABELS, SCORES)

    assert cutoff == 0.6
    best = count_answers(LABELS, SCORES, cutoff).f1
    assert best == pytest.approx(6 / 7)
    assert all(count_answers(LABELS, SCORES, other).f1 <= best for other in SCORES)


@pytest.mark.parametrize(
    ("labels", "scores", "message"),
    [
        ([1, 0], [0.5], "labels but"),
        ([1, 2], [0.5, 0.4], "0 or 1"),
        ([0, 0], [0.5, 0.4], "at least one landslide"),
        ([1, 0], [0.5, math.nan], "NaN"),
    ],
)
def test_bad_input_raises_an_error(labels, scores, message):
    with pytest.raises(ValueError, match=message):
        average_precision(labels, scores)
