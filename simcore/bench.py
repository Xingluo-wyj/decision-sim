"""Benchmark helper: mean and 95% confidence interval across seeds.

A single-seed comparison cannot tell a real difference from simulator noise, so
every headline number in this repository is reported as mean +/- CI over seeds.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

from simcore.env import Environment
from simcore.runner import rollout

Stats = dict[str, tuple[float, float]]


def benchmark(
    env_factory: Callable[[], Environment],
    strategies: Sequence[type],
    seeds: Sequence[int],
    keys: Sequence[str],
) -> dict[str, Stats]:
    """Run every strategy on every seed and return ``{strategy: {metric: (mean, ci)}}``."""
    out: dict[str, Stats] = {}
    for cls in strategies:
        samples: dict[str, list[float]] = {k: [] for k in keys}
        for seed in seeds:
            metrics = rollout(env_factory(), cls(), seed=int(seed)).metrics
            for key in keys:
                samples[key].append(float(metrics.get(key, 0.0)))
        stats: Stats = {}
        for key, values in samples.items():
            arr = np.asarray(values, dtype=float)
            mean = float(arr.mean())
            if len(arr) > 1:
                ci = float(1.96 * arr.std(ddof=1) / np.sqrt(len(arr)))
            else:
                ci = 0.0
            stats[key] = (mean, ci)
        out[cls.name] = stats
    return out


def format_table(results: dict[str, Stats], columns: Sequence[str], label: str = "strategy") -> str:
    header = f"| {label} | " + " | ".join(columns) + " |"
    lines = [header, "|" + "---|" * (len(columns) + 1)]
    for name, stats in results.items():
        cells = []
        for col in columns:
            mean, ci = stats.get(col, (0.0, 0.0))
            cells.append(f"{mean:.3f} ± {ci:.3f}")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)
