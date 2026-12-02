"""Train a small neural dispatcher with REINFORCE, then export numpy weights.

PyTorch is a *training-time only* dependency: the trained parameters are written
to ``rl_mlp_weights.npz`` and evaluated by :class:`apps.delivery.rl.RLPolicy` with
a hand-written numpy forward pass. Anyone cloning the repository can reproduce the
reported number without installing torch.

The architecture is deliberately tiny (7 -> 64 -> 64 -> 1) because the bottleneck
is stepping the simulator, not the network: a GPU makes the forward pass faster
but the environment loop dominates. That is why the shipped baseline needs no GPU.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from apps.delivery.env import DeliveryEnv
from apps.delivery.rl import _candidates, _reward, pair_features

OUT = Path(__file__).with_name("rl_mlp_weights.npz")


class Scorer(nn.Module):
    def __init__(self, n_features: int = 7, hidden: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def _features(env: DeliveryEnv, pairs) -> torch.Tensor:
    return torch.tensor(
        np.stack([pair_features(env, o, r) for o, r in pairs]), dtype=torch.float32
    )


def train(
    episodes: int = 600,
    seed: int = 0,
    lr: float = 3e-3,
    hidden: int = 64,
    out: Path = OUT,
) -> None:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = Scorer(hidden=hidden)
    optimiser = torch.optim.Adam(model.parameters(), lr=lr)
    baseline = 0.0
    history: list[float] = []

    for episode in range(episodes):
        env = DeliveryEnv()
        env.reset(seed=10_000 + episode)
        log_probs: list[torch.Tensor] = []

        while not env.done():
            free = [r for r in env.riders if r.load < env.cfg.capacity]
            pairs = [(o, r) for o in env.pending() for r in free]
            plan: dict[int, int] = {}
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
                scores = model(_features(env, live))
                probs = torch.softmax(scores, dim=0)
                dist = torch.distributions.Categorical(probs=probs)
                action = dist.sample()
                log_probs.append(dist.log_prob(action))
                order, rider = live[int(action)]
                plan[order.oid] = rider.rid
                used_orders.add(order.oid)
                used_riders.add(rider.rid)

            env.step(plan)

        reward = _reward(env)
        history.append(reward)
        advantage = reward - baseline
        baseline = 0.95 * baseline + 0.05 * reward

        if log_probs:
            loss = -advantage * torch.stack(log_probs).mean()
            optimiser.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimiser.step()

        if (episode + 1) % 100 == 0:
            tail = float(np.mean(history[-50:]))
            print(f"episode {episode + 1:4d}  reward(last 50) = {tail:.3f}")

    export(model, out)
    print(f"saved numpy weights to {out}")


def export(model: Scorer, path: Path) -> None:
    torch.save(model.state_dict(), path.with_suffix(".pt"))
    linears = [m for m in model.net if isinstance(m, nn.Linear)]
    arrays = {}
    for i, layer in enumerate(linears, start=1):
        arrays[f"w{i}"] = layer.weight.detach().numpy().astype(np.float64)
        arrays[f"b{i}"] = layer.bias.detach().numpy().astype(np.float64)
    np.savez(path, **arrays)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the neural dispatcher")
    parser.add_argument("--episodes", type=int, default=600)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--hidden", type=int, default=64)
    args = parser.parse_args()
    train(episodes=args.episodes, seed=args.seed, lr=args.lr, hidden=args.hidden)


if __name__ == "__main__":
    main()
