"""Score predictions. Label 1 (landslide) is the positive class.

A score is any number that is higher when a landslide is more likely. A cutoff
turns it into an answer: yes if the score is at or above the cutoff.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Counts:
    """How many yes/no answers were right and wrong."""

    found: int  # Landslide, answered yes.
    missed: int  # Landslide, answered no.
    false_alarms: int  # No landslide, answered yes.
    correct_no: int  # No landslide, answered no.

    @property
    def accuracy(self) -> float:
        total = self.found + self.missed + self.false_alarms + self.correct_no
        return (self.found + self.correct_no) / total

    @property
    def precision(self) -> float:
        """Of all yes answers, the share that are landslides."""
        yes_answers = self.found + self.false_alarms
        return self.found / yes_answers if yes_answers else 0.0

    @property
    def recall(self) -> float:
        """Of all landslides, the share we found."""
        return self.found / (self.found + self.missed)

    @property
    def f1(self) -> float:
        """One number that is high only if precision and recall are both high."""
        return 2 * self.found / (2 * self.found + self.false_alarms + self.missed)


def average_precision(labels: Sequence[int], scores: Sequence[float]) -> float:
    """Average the precision at each landslide, going from highest to lowest score."""
    _, found, answered_yes = _try_every_cutoff(labels, scores)
    precision = found / answered_yes
    newly_found = np.diff(found, prepend=0)
    return float((precision * newly_found).sum() / found[-1])


def auc(labels: Sequence[int], scores: Sequence[float]) -> float:
    """Take one landslide and one other photo: how often has the landslide the higher score?

    Equal scores count half. 0.5 is guessing and 1.0 is perfect. Unlike average
    precision, the guess level does not depend on how many landslides there are.
    """
    labels, scores = _check(labels, scores)
    others = np.sort(scores[labels == 0])
    if len(others) == 0:
        raise ValueError("AUC needs at least one photo without a landslide")
    landslides = scores[labels == 1]
    lower = np.searchsorted(others, landslides, side="left")
    lower_or_equal = np.searchsorted(others, landslides, side="right")
    return float((lower + lower_or_equal).mean() / 2 / len(others))


def recall_at_false_alarms(
    labels: Sequence[int], scores: Sequence[float], share: float
) -> float:
    """Return the share of landslides we find with a limited number of false alarms.

    A share of 0.05 allows a false alarm on at most 5% of the photos without a
    landslide.
    """
    _, found, answered_yes = _try_every_cutoff(labels, scores)
    false_alarms = answered_yes - found
    # The tiny number keeps rounding from turning a limit of 16 into 15.
    allowed = math.floor(share * false_alarms[-1] + 1e-9)
    return float(found[false_alarms <= allowed].max(initial=0) / found[-1])


def best_cutoff(labels: Sequence[int], scores: Sequence[float]) -> float:
    """Find the cutoff with the highest F1. Use validation photos only."""
    cutoffs, found, answered_yes = _try_every_cutoff(labels, scores)
    # found[-1] is the number of landslides, because the lowest cutoff finds all.
    f1 = 2 * found / (answered_yes + found[-1])
    return float(cutoffs[f1.argmax()])


def count_answers(labels: Sequence[int], scores: Sequence[float], cutoff: float) -> Counts:
    """Compare the yes/no answers at one cutoff with the correct labels."""
    labels, scores = _check(labels, scores)
    yes = scores >= cutoff
    landslide = labels == 1
    return Counts(
        found=int((yes & landslide).sum()),
        missed=int((~yes & landslide).sum()),
        false_alarms=int((yes & ~landslide).sum()),
        correct_no=int((~yes & ~landslide).sum()),
    )


def _try_every_cutoff(labels, scores) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Use each different score as the cutoff, from highest to lowest.

    Return the cutoffs, the landslides found and the number of yes answers.
    """
    labels, scores = _check(labels, scores)
    order = np.argsort(-scores)
    labels, scores = labels[order], scores[order]
    # Photos with equal scores get the same answer, so count them together.
    last_of_equals = np.append(scores[1:] != scores[:-1], True)
    found = np.cumsum(labels)[last_of_equals]
    answered_yes = np.arange(1, len(labels) + 1)[last_of_equals]
    return scores[last_of_equals], found, answered_yes


def _check(labels, scores) -> tuple[np.ndarray, np.ndarray]:
    labels, scores = np.asarray(labels), np.asarray(scores, dtype=np.float64)
    if labels.shape != scores.shape or labels.ndim != 1:
        raise ValueError(f"Got {labels.shape} labels but {scores.shape} scores")
    if not np.isin(labels, (0, 1)).all() or not (labels == 1).any():
        raise ValueError("Labels must be 0 or 1, with at least one landslide")
    if not np.isfinite(scores).all():
        raise ValueError("Scores contain NaN or infinite values")
    return labels.astype(int), scores
