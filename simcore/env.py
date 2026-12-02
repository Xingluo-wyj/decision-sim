"""Generic contracts shared by every simulation app.

The two case studies in this repository -- instant-delivery dispatch and LLM
inference quota allocation -- look unrelated, but they share one structure:

    a scarce capacity, a stochastic stream of work, and an online decision
    that trades efficiency against service quality.

`Environment` and `Strategy` are deliberately tiny. The core knows nothing
about riders or tenants; domain knowledge lives in `apps/`.
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class Environment(Protocol):
    """A stateful, time-stepped environment."""

    now: float

    def reset(self, seed: int = 0) -> None:
        """Reset to the initial state. The same seed must give the same run."""

    def step(self, action: Any) -> None:
        """Apply one decision and advance the clock by one tick."""

    def done(self) -> bool:
        """True once the horizon is reached."""

    def metrics(self) -> dict[str, float]:
        """Business-facing metrics for the current state."""


@runtime_checkable
class Strategy(Protocol):
    """An online policy mapping the current state to an action."""

    name: str

    def reset(self, env: Environment) -> None:
        """Called once before the rollout starts."""

    def decide(self, env: Environment) -> Any:
        """Return an action for the current state. Must not mutate the env."""
