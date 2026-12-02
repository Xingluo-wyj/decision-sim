"""Benchmark the quota allocation policies over several seeds."""

from __future__ import annotations

import argparse

from apps.tokenpool.env import QuotaConfig, QuotaEnv
from apps.tokenpool.strategies import STRATEGIES
from apps.tokenpool.traces import LOADERS
from simcore.bench import benchmark, format_table

COLUMNS = [
    "completed",
    "dropped",
    "slo_attainment",
    "feasible_rate",
    "slo_gap",
    "weighted_slo",
    "ttft_p90_min",
    "tpot_ms",
    "goodput",
]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capacity", type=float, default=70_000.0)
    parser.add_argument("--horizon", type=float, default=120.0)
    parser.add_argument("--concurrency", type=int, default=64)
    parser.add_argument("--tick", type=float, default=0.25, help="simulation step in minutes")
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--trace", type=str, default=None, help="path to a trace CSV")
    parser.add_argument(
        "--trace-format", choices=sorted(LOADERS), default="azure", help="trace schema"
    )
    parser.add_argument("--limit", type=int, default=None, help="max trace rows to load")
    args = parser.parse_args(argv)

    cfg = QuotaConfig(
        capacity_per_min=args.capacity,
        horizon_min=args.horizon,
        max_concurrency=args.concurrency,
        tick_min=args.tick,
    )

    arrivals = None
    if args.trace:
        arrivals = LOADERS[args.trace_format](args.trace, limit=args.limit)
        print(f"# replaying {len(arrivals)} arrivals from {args.trace} ({args.trace_format})")

    results = benchmark(
        lambda: QuotaEnv(cfg, arrivals=arrivals), STRATEGIES, list(range(args.seeds)), COLUMNS
    )
    print(format_table(results, COLUMNS))


if __name__ == "__main__":
    main()
