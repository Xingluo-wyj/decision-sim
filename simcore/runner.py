from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from simcore.env import Environment, Strategy


@dataclass
class RunResult:
    strategy: str
    metrics: dict[str, float]
    history: list[dict[str, float]] = field(default_factory=list)


def rollout(
    env: Environment,
    strategy: Strategy,
    seed: int = 0,
    record_history: bool = False,
) -> RunResult:
    """Run one strategy for a full horizon and return its final metrics.

    Recording per-step metrics is O(requests) on large environments, so it is
    opt-in.
    """
    env.reset(seed)
    strategy.reset(env)
    history: list[dict[str, float]] = []
    while not env.done():
        action = strategy.decide(env)
        env.step(action)
        if record_history:
            history.append({"t": float(env.now), **env.metrics()})
    return RunResult(strategy=strategy.name, metrics=env.metrics(), history=history)


def compare(
    env_factory: Callable[[], Environment],
    strategies: list[Strategy],
    seed: int = 0,
) -> list[RunResult]:
    """Run several strategies on identical environments (same seed).

    Fair comparison relies on the seed fully determining the exogenous stream
    (arrivals, locations). Strategies must not consume randomness from the env.
    """
    return [rollout(env_factory(), strategy, seed=seed) for strategy in strategies]
