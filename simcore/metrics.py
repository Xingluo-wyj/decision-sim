"""Business-facing metric primitives shared by both apps.

Both case studies report the same shapes: a tail latency, an SLA attainment
rate, a fairness index, and a cost per unit of served work. Keeping these in
one place means the two apps are comparable without re-inventing definitions.
"""

from __future__ import annotations

import math
from collections.abc import Sequence


def percentile(values: Sequence[float], q: float) -> float:
    """Linear-interpolated percentile. `q` is in [0, 100]."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    k = (len(ordered) - 1) * q / 100.0
    lo = math.floor(k)
    hi = min(lo + 1, len(ordered) - 1)
    frac = k - lo
    return float(ordered[lo] + (ordered[hi] - ordered[lo]) * frac)


def p50(values: Sequence[float]) -> float:
    return percentile(values, 50)


def p90(values: Sequence[float]) -> float:
    return percentile(values, 90)


def p99(values: Sequence[float]) -> float:
    return percentile(values, 99)


def mean(values: Sequence[float]) -> float:
    return float(sum(values) / len(values)) if values else 0.0


def slo_attainment(latencies: Sequence[float], slo: float) -> float:
    """Fraction of requests whose latency is within the SLO."""
    if not latencies:
        return 1.0
    return sum(1 for v in latencies if v <= slo) / len(latencies)


def jain_fairness(values: Sequence[float]) -> float:
    """Jain's index in [1/n, 1]. 1 means perfectly equal allocation."""
    if not values:
        return 0.0
    total = sum(values)
    if total <= 0:
        return 0.0
    sq = sum(v * v for v in values)
    return (total * total) / (len(values) * sq)


def per_unit_cost(total_cost: float, units: int) -> float:
    return total_cost / units if units else 0.0
