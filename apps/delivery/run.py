"""Benchmark the delivery dispatch policies over several seeds."""

from __future__ import annotations

import argparse

from apps.delivery.env import DeliveryConfig, DeliveryEnv
from apps.delivery.strategies import STRATEGIES
from simcore.bench import benchmark, format_table

COLUMNS = [
    "served",
    "on_time_served",
    "on_time_rate_fair",
    "feasible_rate",
    "on_time_gap",
    "mean_excess_min",
    "p90_delivery_min",
    "empty_ratio",
    "cost_per_order",
]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--riders", type=int, default=20)
    parser.add_argument("--horizon", type=float, default=120.0)
    parser.add_argument("--capacity", type=int, default=1)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--base-rate", type=float, default=0.45)
    args = parser.parse_args(argv)

    cfg = DeliveryConfig(
        n_riders=args.riders,
        horizon_min=args.horizon,
        capacity=args.capacity,
        base_rate=args.base_rate,
    )
    results = benchmark(
        lambda: DeliveryEnv(cfg), STRATEGIES, list(range(args.seeds)), COLUMNS
    )
    print(format_table(results, COLUMNS))


if __name__ == "__main__":
    main()
