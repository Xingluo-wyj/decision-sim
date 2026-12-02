import itertools

import numpy as np

from simcore.matching import min_cost_matching


def _brute_force(cost: np.ndarray) -> float:
    n, m = cost.shape
    k = min(n, m)
    best = float("inf")
    rows_iter = itertools.combinations(range(n), k)
    for rows in rows_iter:
        for cols in itertools.permutations(range(m), k):
            total = sum(cost[r, c] for r, c in zip(rows, cols))
            best = min(best, total)
    return best


def test_matching_is_optimal_against_brute_force():
    rng = np.random.default_rng(0)
    for n, m in [(1, 1), (2, 3), (3, 2), (3, 3), (4, 6), (5, 5)]:
        for _ in range(15):
            cost = rng.integers(0, 100, size=(n, m)).astype(float)
            pairs = min_cost_matching(cost)
            assert len(pairs) == min(n, m)
            assert len({r for r, _ in pairs}) == len(pairs)
            assert len({c for _, c in pairs}) == len(pairs)
            total = sum(cost[r, c] for r, c in pairs)
            assert total == _brute_force(cost)


def test_empty_and_single():
    assert min_cost_matching(np.zeros((0, 3))) == []
    assert min_cost_matching(np.array([[7.0]])) == [(0, 0)]


def test_forbidden_pairs_are_avoided():
    big = 1e9
    cost = np.array([[1.0, big], [big, 1.0]])
    assert min_cost_matching(cost) == [(0, 0), (1, 1)]
