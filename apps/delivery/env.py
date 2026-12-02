"""Case study A: instant-delivery dispatch on a grid road network.

v0.3 realism upgrades over v0.2
-------------------------------
* **Grid movement.** Riders move along axis-aligned streets (L1 distance), not
  straight lines. A diagonal shortcut is no longer possible.
* **Merchant preparation time.** An order is not collectable before
  ``created + prep_min``. A rider that arrives early waits at the merchant.
* **Hold vs dispatch.** The environment accepts an empty action, so a policy may
  deliberately leave orders unassigned. That makes the dispatch *timing* a real
  decision, not just the matching.

Everything a strategy can see is public; see ``rider_eta`` and ``movable_orders``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from simcore.metrics import mean, p90


def _dist(a: np.ndarray, b: np.ndarray) -> float:
    """L1 (Manhattan) distance: the grid has no diagonal streets."""
    return float(abs(a[0] - b[0]) + abs(a[1] - b[1]))


@dataclass
class DeliveryConfig:
    n_riders: int = 20
    horizon_min: float = 120.0
    tick_min: float = 1.0
    dt_min: float = 0.25
    capacity: int = 1
    speed_km_per_min: float = 0.35
    area_km: float = 10.0
    base_rate: float = 0.45
    peak_amp: float = 1.5
    peak_time: float = 60.0
    peak_width: float = 30.0
    promise_min: float = 45.0
    prep_min: float = 8.0
    commit_min: float = 6.0
    rider_hourly_cost: float = 30.0
    cost_per_km: float = 0.8


@dataclass
class Order:
    oid: int
    pickup: np.ndarray
    dropoff: np.ndarray
    created: float
    promise: float
    ready: float
    lb_min: float
    rider: int | None = None
    picked_at: float | None = None
    delivered_at: float | None = None


@dataclass
class Rider:
    rid: int
    pos: np.ndarray
    route: list[tuple[int, str]] = field(default_factory=list)
    idx: int = 0
    load: int = 0
    carrying: int = 0
    wait_left: float = 0.0
    productive_min: float = 0.0
    empty_min: float = 0.0
    distance_km: float = 0.0


class DeliveryEnv:
    """Time-stepped instant-delivery simulator on a grid street network."""

    def __init__(self, cfg: DeliveryConfig | None = None) -> None:
        self.cfg = cfg or DeliveryConfig()
        self.now = 0.0
        self.orders: dict[int, Order] = {}
        self.riders: list[Rider] = []
        self._delivered: list[tuple[float, float, float, float]] = []
        self.reset()

    # ------------------------------------------------------------------ lifecycle
    def reset(self, seed: int = 0) -> None:
        self.rng = np.random.default_rng(seed)
        self.now = 0.0
        self._next_oid = 0
        self.orders = {}
        self._delivered = []
        self.riders = [Rider(rid=i, pos=self._rand_pos()) for i in range(self.cfg.n_riders)]

    def done(self) -> bool:
        return self.now >= self.cfg.horizon_min - 1e-9

    def step(self, action: dict[int, int] | None) -> None:
        self.apply_plan(action or {})
        t0 = self.now
        t1 = min(t0 + self.cfg.tick_min, self.cfg.horizon_min)
        self._spawn(t0, t1)
        while self.now < t1 - 1e-9:
            dt = min(self.cfg.dt_min, t1 - self.now)
            self._move(dt)
            self.now += dt

    # ------------------------------------------------------------------ queries
    def pending(self) -> list[Order]:
        return [o for o in self.orders.values() if o.rider is None]

    def open_orders(self) -> list[Order]:
        return [
            o
            for o in self.orders.values()
            if o.delivered_at is None and o.picked_at is None
        ]

    def rider_eta(self, rider: Rider, order: Order) -> float:
        """Estimated minutes from now until ``order`` is delivered by ``rider``."""
        travel, end = self._route_time_end(rider.pos, rider.route[rider.idx :])
        speed = self.cfg.speed_km_per_min
        to_pickup = _dist(end, order.pickup) / speed
        arrival = self.now + travel + to_pickup
        wait = max(0.0, order.ready - arrival)
        return travel + to_pickup + wait + _dist(order.pickup, order.dropoff) / speed

    def time_to_stop(self, rider: Rider, oid: int, phase: str) -> float:
        speed = self.cfg.speed_km_per_min
        t = 0.0
        cur = rider.pos
        for k in range(rider.idx, len(rider.route)):
            oid_k, phase_k = rider.route[k]
            order = self.orders[oid_k]
            target = order.pickup if phase_k == "P" else order.dropoff
            t += _dist(cur, target) / speed
            if oid_k == oid and phase_k == phase:
                return t
            cur = target
        return math.inf

    def movable_orders(self) -> list[Order]:
        out: list[Order] = []
        for order in self.orders.values():
            if order.delivered_at is not None or order.picked_at is not None:
                continue
            if order.rider is None:
                out.append(order)
                continue
            if self.time_to_stop(self.riders[order.rider], order.oid, "P") > self.cfg.commit_min:
                out.append(order)
        return out

    # ------------------------------------------------------------------ decisions
    def assign(self, oid: int, rid: int) -> bool:
        order = self.orders.get(oid)
        if order is None or order.rider is not None:
            return False
        rider = self.riders[rid]
        if rider.load >= self.cfg.capacity:
            return False

        n = len(rider.route)
        best: tuple[int, int] | None = None
        best_cost = math.inf
        for i in range(rider.idx, n + 1):
            for j in range(i, n + 1):
                cand = (
                    rider.route[:i]
                    + [(oid, "P")]
                    + rider.route[i:j]
                    + [(oid, "D")]
                    + rider.route[j:]
                )
                cost, _ = self._route_time_end(rider.pos, cand)
                if cost < best_cost:
                    best_cost = cost
                    best = (i, j)
        if best is None:
            return False

        i, j = best
        rider.route = (
            rider.route[:i] + [(oid, "P")] + rider.route[i:j] + [(oid, "D")] + rider.route[j:]
        )
        order.rider = rid
        rider.load += 1
        return True

    def release(self, oid: int) -> bool:
        order = self.orders.get(oid)
        if order is None or order.rider is None or order.picked_at is not None:
            return False
        rider = self.riders[order.rider]
        dropped_before = sum(
            1 for k, (oid_k, _) in enumerate(rider.route) if oid_k == oid and k < rider.idx
        )
        rider.route = [(o, phase) for (o, phase) in rider.route if o != oid]
        rider.idx = min(rider.idx - dropped_before, len(rider.route))
        rider.load -= 1
        if rider.idx >= len(rider.route):
            rider.route = []
            rider.idx = 0
        order.rider = None
        return True

    def apply_plan(self, plan: dict[int, int]) -> None:
        if not plan:
            return
        for oid in plan:
            order = self.orders.get(oid)
            if order is None or order.picked_at is not None:
                continue
            if order.rider is not None:
                self.release(oid)
        for oid, rid in plan.items():
            order = self.orders.get(oid)
            if order is None or order.picked_at is not None or order.rider is not None:
                continue
            self.assign(int(oid), int(rid))

    # ------------------------------------------------------------------ internals
    def _route_time_end(
        self, pos: np.ndarray, route: list[tuple[int, str]]
    ) -> tuple[float, np.ndarray]:
        """Duration (minutes, including merchant waiting) and final position."""
        t = self.now
        cur = pos
        speed = self.cfg.speed_km_per_min
        for oid, phase in route:
            order = self.orders[oid]
            target = order.pickup if phase == "P" else order.dropoff
            t += _dist(cur, target) / speed
            if phase == "P" and t < order.ready:
                t = order.ready
            cur = target
        return t - self.now, cur

    def _move(self, dt: float) -> None:
        speed = self.cfg.speed_km_per_min
        for rider in self.riders:
            if rider.wait_left > 1e-9:
                rider.wait_left = max(0.0, rider.wait_left - dt)
                rider.empty_min += dt
                continue
            if not rider.route:
                continue
            if rider.carrying > 0:
                rider.productive_min += dt
            else:
                rider.empty_min += dt

            budget = speed * dt
            while budget > 1e-12 and rider.route:
                oid, phase = rider.route[rider.idx]
                order = self.orders[oid]
                target = order.pickup if phase == "P" else order.dropoff
                dx = float(target[0] - rider.pos[0])
                dy = float(target[1] - rider.pos[1])
                ax, ay = abs(dx), abs(dy)

                if ax + ay <= 1e-12:
                    self._arrive(rider, oid, phase)
                    rider.idx += 1
                    if rider.idx >= len(rider.route):
                        rider.route = []
                        rider.idx = 0
                    continue

                if ax >= ay:
                    step = min(budget, ax)
                    rider.pos[0] += math.copysign(step, dx) if step > 0 else 0.0
                    if step >= ax - 1e-12:
                        rider.pos[0] = target[0]
                else:
                    step = min(budget, ay)
                    rider.pos[1] += math.copysign(step, dy) if step > 0 else 0.0
                    if step >= ay - 1e-12:
                        rider.pos[1] = target[1]
                rider.distance_km += step
                budget -= step

            if rider.route:
                oid, phase = rider.route[rider.idx]
                order = self.orders[oid]
                target = order.pickup if phase == "P" else order.dropoff
                if _dist(rider.pos, target) <= 1e-12:
                    self._arrive(rider, oid, phase)
                    rider.idx += 1
                    if rider.idx >= len(rider.route):
                        rider.route = []
                        rider.idx = 0

    def _arrive(self, rider: Rider, oid: int, phase: str) -> None:
        order = self.orders[oid]
        if phase == "P":
            rider.carrying += 1
            if self.now < order.ready:
                rider.wait_left = order.ready - self.now
                order.picked_at = order.ready
            else:
                order.picked_at = self.now
        else:
            order.delivered_at = self.now
            rider.carrying -= 1
            rider.load -= 1
            duration = self.now - order.created
            self._delivered.append(
                (self.now, order.promise, duration, duration - order.lb_min)
            )

    def _rand_pos(self) -> np.ndarray:
        return self.rng.uniform(0.0, self.cfg.area_km, size=2)

    def _rate(self, t: float) -> float:
        z = (t - self.cfg.peak_time) / self.cfg.peak_width
        return self.cfg.base_rate * (1.0 + self.cfg.peak_amp * math.exp(-0.5 * z * z))

    def _spawn(self, t0: float, t1: float) -> None:
        if t1 <= t0:
            return
        expected = self._rate(0.5 * (t0 + t1)) * (t1 - t0)
        for _ in range(int(self.rng.poisson(max(expected, 0.0)))):
            self._new_order(float(self.rng.uniform(t0, t1)))

    def _new_order(self, t: float) -> None:
        pickup = self._rand_pos()
        dropoff = self._rand_pos()
        while _dist(pickup, dropoff) < 1.0:
            dropoff = self._rand_pos()
        self.orders[self._next_oid] = Order(
            oid=self._next_oid,
            pickup=pickup,
            dropoff=dropoff,
            created=t,
            promise=t + self.cfg.promise_min,
            ready=t + self.cfg.prep_min,
            lb_min=self.cfg.prep_min
            + _dist(pickup, dropoff) / self.cfg.speed_km_per_min,
        )
        self._next_oid += 1

    # ------------------------------------------------------------------ metrics
    def metrics(self) -> dict[str, float]:
        elapsed = max(self.now, 1e-9)
        durations = [d for _, _, d, _ in self._delivered]
        excess = [e for _, _, _, e in self._delivered]
        served = len(durations)
        on_time = sum(1 for arrived, promise, _, _ in self._delivered if arrived <= promise)

        cutoff = self.cfg.horizon_min - self.cfg.promise_min
        fair = [o for o in self.orders.values() if o.created <= cutoff]
        fair_served = [o for o in fair if o.delivered_at is not None]
        fair_on_time = sum(
            1 for o in fair_served if o.delivered_at is not None and o.delivered_at <= o.promise
        )
        # Physical lower bound: with a rider waiting at the merchant, the fastest
        # possible delivery is prep + direct travel. Any policy is slower.
        feasible = sum(1 for o in fair if o.lb_min <= self.cfg.promise_min - 1e-9)
        feasible_rate = feasible / len(fair) if fair else 1.0
        fair_rate = fair_on_time / len(fair_served) if fair_served else 0.0

        busy_ratio = mean([(r.productive_min + r.empty_min) / elapsed for r in self.riders])
        productive = mean([r.productive_min / elapsed for r in self.riders])
        empty = mean([r.empty_min / elapsed for r in self.riders])

        km = float(sum(r.distance_km for r in self.riders))
        cost = (elapsed / 60.0) * len(self.riders) * self.cfg.rider_hourly_cost
        cost += km * self.cfg.cost_per_km
        return {
            "orders_created": float(len(self.orders)),
            "served": float(served),
            "unserved": float(len(self.orders) - served),
            "unserved_fair": float(len(fair) - len(fair_served)),
            "on_time_served": float(on_time),
            "on_time_rate": on_time / served if served else 0.0,
            "on_time_rate_fair": fair_rate,
            "feasible_rate": feasible_rate,
            "on_time_gap": feasible_rate - fair_rate,
            "mean_delivery_min": mean(durations),
            "p90_delivery_min": p90(durations),
            "mean_excess_min": mean(excess),
            "p90_excess_min": p90(excess),
            "utilization": busy_ratio,
            "productive_ratio": productive,
            "empty_ratio": empty,
            "total_km": km,
            "cost_per_order": cost / served if served else 0.0,
        }
