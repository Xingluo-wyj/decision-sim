"""Generate the README figures from the benchmarks.

Run from the repository root:

    python tools/plot_bench.py

Writes PNGs into ``docs/figures/``. Uses English labels so the figures render
without a CJK font installed.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from apps.delivery.env import DeliveryConfig, DeliveryEnv
from apps.delivery.strategies import STRATEGIES as DELIVERY
from apps.tokenpool.env import QuotaConfig, QuotaEnv
from apps.tokenpool.strategies import STRATEGIES as TOKENPOOL
from simcore.bench import benchmark

OUT = Path(__file__).resolve().parents[1] / "docs" / "figures"
SEEDS = range(5)


def delivery_figure() -> Path:
    cfg = DeliveryConfig()
    results = benchmark(
        lambda: DeliveryEnv(cfg),
        DELIVERY,
        SEEDS,
        ["on_time_served", "empty_ratio"],
    )
    names = list(results)
    on_time = [results[n]["on_time_served"][0] for n in names]
    empty = [results[n]["empty_ratio"][0] * 100 for n in names]

    fig, ax1 = plt.subplots(figsize=(10, 4.6))
    x = np.arange(len(names))
    ax1.bar(x - 0.2, on_time, width=0.4, color="#2b6cb0", label="on-time deliveries")
    ax1.set_ylabel("on-time deliveries (count)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, rotation=25, ha="right")
    ax1.set_ylim(0, max(on_time) * 1.35)

    ax2 = ax1.twinx()
    ax2.bar(x + 0.2, empty, width=0.4, color="#dd6b20", label="empty travel share")
    ax2.set_ylabel("empty travel (% of rider time)")
    ax2.set_ylim(0, 100)

    for xi, value in zip(x, on_time):
        ax1.text(xi - 0.2, value + 1, f"{value:.0f}", ha="center", fontsize=8)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=8)
    ax1.set_title("Delivery dispatch: service quality vs wasted travel (5 seeds)")
    fig.tight_layout()

    path = OUT / "delivery_dispatch.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def tokenpool_figure() -> Path:
    cfg = QuotaConfig()
    results = benchmark(
        lambda: QuotaEnv(cfg),
        TOKENPOOL,
        SEEDS,
        ["weighted_slo", "fairness", "completed"],
    )

    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    for name, stats in results.items():
        fairness = stats["fairness"][0]
        slo = stats["weighted_slo"][0] * 100
        completed = stats["completed"][0]
        ax.scatter(fairness, slo, s=completed / 6, color="#2b6cb0", alpha=0.75, edgecolor="white")
        if fairness > 0.98:
            ax.annotate(
                name, (fairness, slo), textcoords="offset points", xytext=(-10, 6), ha="right", fontsize=8
            )
        else:
            ax.annotate(
                name, (fairness, slo), textcoords="offset points", xytext=(8, 4), fontsize=8
            )

    ax.margins(x=0.12, y=0.12)
    ax.set_xlabel("Jain fairness of completion rates (higher is fairer)")
    ax.set_ylabel("weighted SLO attainment (%)")
    ax.set_title("Token quota: efficiency vs fairness frontier (5 seeds)")
    ax.grid(alpha=0.25)
    fig.tight_layout()

    path = OUT / "tokenpool_pareto.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    print(delivery_figure())
    print(tokenpool_figure())
