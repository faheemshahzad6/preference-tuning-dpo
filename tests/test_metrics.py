import pytest

from prefdpo.metrics import bootstrap_ci, mean, pair_outcomes, pairwise_accuracy, win_rate


def test_pairwise_accuracy_counts_ties_as_half():
    assert pairwise_accuracy([2, 1, 3], [1, 2, 3]) == pytest.approx(0.5)
    assert pairwise_accuracy([1.0], [0.0]) == 1.0


def test_pairwise_accuracy_rejects_bad_input():
    with pytest.raises(ValueError):
        pairwise_accuracy([], [])
    with pytest.raises(ValueError):
        pairwise_accuracy([1], [1, 2])


def test_win_rate():
    out = win_rate([3, 1, 2, 2], [1, 3, 2, 0])
    assert out == {"n": 4, "wins": 2, "ties": 1, "losses": 1, "win_rate": 0.625}


def test_bootstrap_ci_brackets_the_mean_and_is_repeatable():
    values = [0.0, 1.0] * 50
    lo, hi = bootstrap_ci(values, seed=1)
    assert lo < mean(values) < hi
    assert (lo, hi) == bootstrap_ci(values, seed=1)


def test_pair_outcomes():
    assert pair_outcomes([1, 2, 3], [0, 2, 4]) == [1.0, 0.5, 0.0]
