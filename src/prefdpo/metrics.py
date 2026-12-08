"""Small, pure metric functions so they can be unit-tested without any model."""

import math
import random
from collections.abc import Sequence


def pairwise_accuracy(chosen_scores: Sequence[float], rejected_scores: Sequence[float]) -> float:
    """Share of pairs where the chosen answer scores higher; an exact tie counts as half."""
    if len(chosen_scores) != len(rejected_scores) or not chosen_scores:
        raise ValueError("need two non-empty lists of equal length")
    total = 0.0
    for c, r in zip(chosen_scores, rejected_scores, strict=True):
        total += 1.0 if c > r else 0.5 if c == r else 0.0
    return total / len(chosen_scores)


def win_rate(a_scores: Sequence[float], b_scores: Sequence[float]) -> dict:
    """How often A beats B, with ties reported separately and counted as half in the rate."""
    if len(a_scores) != len(b_scores) or not a_scores:
        raise ValueError("need two non-empty lists of equal length")
    wins = sum(1 for a, b in zip(a_scores, b_scores, strict=True) if a > b)
    ties = sum(1 for a, b in zip(a_scores, b_scores, strict=True) if a == b)
    n = len(a_scores)
    return {"n": n, "wins": wins, "ties": ties, "losses": n - wins - ties, "win_rate": (wins + 0.5 * ties) / n}


def mean(values: Sequence[float]) -> float:
    if not values:
        raise ValueError("mean of empty list")
    return sum(values) / len(values)


def bootstrap_ci(values: Sequence[float], seed: int, n_resamples: int = 2000, level: float = 0.95) -> tuple:
    """Percentile bootstrap interval for the mean of per-item values."""
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_resamples))
    lo = means[int(math.floor((1 - level) / 2 * n_resamples))]
    hi = means[int(math.ceil((1 + level) / 2 * n_resamples)) - 1]
    return lo, hi


def pair_outcomes(chosen_scores: Sequence[float], rejected_scores: Sequence[float]) -> list[float]:
    """Per-pair 1 / 0.5 / 0 outcomes, the input for a bootstrap interval on accuracy."""
    return [1.0 if c > r else 0.5 if c == r else 0.0 for c, r in zip(chosen_scores, rejected_scores, strict=True)]
