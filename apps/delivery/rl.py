"""A learned dispatcher for case study A.

The 2022-2026 dispatch literature is value-based or generative and is usually
trained on large offline logs. This module is a deliberately small, honest
counterpart: a learned **scorer over (order, rider) pairs**, trained with
REINFORCE on the same simulator the heuristics are evaluated on.

Two parameter sets are supported, and the loader picks whichever exists:

* ``rl_mlp_weights.npz`` — 7 -> 64 -> 64 -> 1 network trained by
  :mod:`apps.delivery.rl_nn` with PyTorch;
* ``rl_weights.npz`` — a linear scorer trained by :func:`train` here.

Inference is pure numpy either way, so the repository runs without PyTorch.
PyTorch is only needed to *retrain* the neural variant.

Why not a bigger model: the decision is a matching, so scoring pairs is the
natural action space, and the bottleneck is stepping the simulator rather than
matrix multiplication. A GPU speeds up the forward pass but not the environment
loop, so the shipped baseline does not need one.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from apps.delivery.env import DeliveryEnv, Order, Rider

LINEAR_WEIGHTS = Path(__file__).with_name("rl_weights.npz")
MLP_WEIGHTS = Path(__file__).with_name("rl_mlp_weights.npz")
N_FEATURES = 7


def _dist(a: np.ndarray, b: np.ndarray) -> float:
    return float(abs(a[0] - b[0]) + abs(a[1] - b[1]))


def pair_features(env: DeliveryEnv, order: Order, rider: Rider) -> np.ndarray:
    cfg = env.cfg
    speed = cfg.speed_km_per_min
    promise = max(cfg.promise_min, 1e-9)

    to_pickup = _dist(rider.pos, order.pickup) / speed
    trip = _dist(order.pickup, order.dropoff) / speed
    eta = env.rider_eta(rider, order)
    slack = (order.promise - (env.now + eta)) / promise
    age = (env.now - order.created) / promise
    ready_wait = (env.now - order.ready) / promise
    load = rider.load / max(cfg.capacity, 1)

    return np.array(
        [1.0, to_pickup / promise, trip / promise, slack, age, ready_wait, load],
        dtype=float,
    )


def _candidates(env: DeliveryEnv, orders=None) -> list[tuple[Order, Rider]]:
    free = [r for r in env.riders if r.load < env.cfg.capacity]
    pool = env.pending() if orders is None else orders
    return [(o, r) for o in pool for r in free]


def _softmax(x: np.ndarray) -> np.ndarray:
    z = x - x.max()
    e = np.exp(z)
    return e / e.sum()


def linear_scorer(weights: np.ndarray):
    def score(feats: np.ndarray) -> np.ndarray:
        return feats @ weights

    return score


def mlp_scorer(params: dict[str, np.ndarray]):
    def score(feats: np.ndarray) -> np.ndarray:
        h = np.tanh(feats @ params["w1"].T + params["b1"])
        h = np.tanh(h @ params["w2"].T + params["b2"])
        return (h @ params["w3"].T + params["b3"]).ravel()

    return score


def load_params() -> tuple[str, dict[str, np.ndarray]]:
    if MLP_WEIGHTS.exists():
        data = np.load(MLP_WEIGHTS)
        return "mlp", {k: data[k] for k in data.files}
    if LINEAR_WEIGHTS.exists():
        return "linear", {"w": np.load(LINEAR_WEIGHTS)["weights"]}
    return "linear", {"w": np.zeros(N_FEATURES)}


def greedy_plan(env: DeliveryEnv, score) -> dict[int, int]:
    """Assign pairs greedily until every order or rider is used."""
    pairs = _candidates(env)
    chosen: dict[int, int] = {}
    used_orders: set[int] = set()
    used_riders: set[int] = set()

    while True:
        live = [
            (o, r)
            for o, r in pairs
            if o.oid not in used_orders and r.rid not in used_riders
        ]
        if not live:
            break
        feats = np.stack([pair_features(env, o, r) for o, r in live])
        order, rider = live[int(np.argmax(score(feats)))]
        chosen[order.oid] = rider.rid
        used_orders.add(order.oid)
        used_riders.add(rider.rid)
    return chosen


def sample_plan(
    env: DeliveryEnv, score, rng: np.random.Generator
) -> tuple[dict[int, int], list[tuple[np.ndarray, int]]]:
    """Like :func:`greedy_plan` but samples, and records what it chose."""
    pairs = _candidates(env)
    chosen: dict[int, int] = {}
    used_orders: set[int] = set()
    used_riders: set[int] = set()
    traces: list[tuple[np.ndarray, int]] = []

    while True:
        live = [
            (o, r)
            for o, r in pairs
            if o.oid not in used_orders and r.rid not in used_riders
        ]
        if not live:
            break
        feats = np.stack([pair_features(env, o, r) for o, r in live])
        probs = _softmax(score(feats))
        index = int(rng.choice(len(live), p=probs))
        order, rider = live[index]
        chosen[order.oid] = rider.rid
        used_orders.add(order.oid)
        used_riders.add(rider.rid)
        traces.append((feats, index))
    return chosen, traces


def _reward(env: DeliveryEnv) -> float:
    m = env.metrics()
    return m["on_time_rate_fair"] - 0.25 * m["empty_ratio"]


def train_linear(
    episodes: int = 600,
    seed: int = 0,
    lr: float = 0.02,
    out: Path = LINEAR_WEIGHTS,
) -> np.ndarray:
    """REINFORCE with a linear softmax policy (numpy only, no torch)."""
    rng = np.random.default_rng(seed)
    weights = np.zeros(N_FEATURES)
    baseline = 0.0
    history: list[float] = []

    for episode in range(episodes):
        env = DeliveryEnv()
        env.reset(seed=10_000 + episode)
        traces: list[tuple[np.ndarray, int]] = []
        while not env.done():
            plan, step_traces = sample_plan(env, linear_scorer(weights), rng)
            traces.extend(step_traces)
            env.step(plan)

        reward = _reward(env)
        history.append(reward)
        advantage = reward - baseline
        baseline = 0.95 * baseline + 0.05 * reward

        grad = np.zeros_like(weights)
        for feats, index in traces:
            probs = _softmax(feats @ weights)
            grad += advantage * (feats[index] - probs @ feats)
        if traces:
            weights += lr * grad / len(traces)

    np.savez(out, weights=weights, history=np.array(history))
    tail = float(np.mean(history[-50:])) if history else 0.0
    print(f"trained {episodes} episodes, mean reward (last 50) = {tail:.3f}")
    print(f"saved linear weights to {out}")
    return weights


class RLPolicy:
    name = "rl-reinforce"

    def __init__(self, path: Path | None = None) -> None:
        self._path = path
        self._scorer = None

    @property
    def scorer(self):
        if self._scorer is None:
            if self._path is not None:
                data = np.load(self._path)
                params = {k: data[k] for k in data.files}
                self._scorer = mlp_scorer(params) if "w1" in params else linear_scorer(params["weights"])
            else:
                kind, params = load_params()
                self._scorer = mlp_scorer(params) if kind == "mlp" else linear_scorer(params["w"])
        return self._scorer

    def reset(self, env: DeliveryEnv) -> None:
        pass

    def decide(self, env: DeliveryEnv) -> dict[int, int]:
        return greedy_plan(env, self.scorer)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the linear dispatcher")
    parser.add_argument("--episodes", type=int, default=600)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--lr", type=float, default=0.02)
    args = parser.parse_args()
    train_linear(episodes=args.episodes, seed=args.seed, lr=args.lr)


if __name__ == "__main__":
    main()
