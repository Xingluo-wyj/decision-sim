"""Min-cost bipartite matching (Hungarian algorithm), numpy only.

Why not scipy: keeping the core dependency-light makes the repository trivial
to install, and a self-contained implementation can be unit-tested against
brute force. The algorithm is the standard potentials-based O(n^2 m) variant
for rectangular cost matrices.
"""

from __future__ import annotations

import numpy as np


def min_cost_matching(cost: np.ndarray) -> list[tuple[int, int]]:
    """Return a minimum-cost matching of size ``min(n, m)``.

    ``cost`` is an ``(n, m)`` array. Use a large finite constant for forbidden
    pairs instead of ``inf``. Returns ``(row, col)`` pairs.
    """
    cost = np.asarray(cost, dtype=float)
    if cost.ndim != 2:
        raise ValueError("cost must be a 2-D array")
    n, m = cost.shape
    if n == 0 or m == 0:
        return []
    if n > m:
        swapped = min_cost_matching(cost.T)
        return [(row, col) for col, row in swapped]
    return _hungarian(cost)


def _hungarian(cost: np.ndarray) -> list[tuple[int, int]]:
    n, m = cost.shape  # guaranteed n <= m
    inf = float("inf")
    u = np.zeros(n + 1)
    v = np.zeros(m + 1)
    p = np.zeros(m + 1, dtype=int)
    way = np.zeros(m + 1, dtype=int)

    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = np.full(m + 1, inf)
        used = np.zeros(m + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = inf
            j1 = 0
            for j in range(1, m + 1):
                if used[j]:
                    continue
                cur = cost[i0 - 1, j - 1] - u[i0] - v[j]
                if cur < minv[j]:
                    minv[j] = cur
                    way[j] = j0
                if minv[j] < delta:
                    delta = minv[j]
                    j1 = j
            for j in range(m + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    pairs = [(int(p[j] - 1), int(j - 1)) for j in range(1, m + 1) if p[j] != 0]
    return sorted(pairs)
