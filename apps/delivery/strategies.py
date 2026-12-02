"""Dispatch policies. Each one only sees the public environment API."""

from __future__ import annotations

import numpy as np

from apps.delivery.env import DeliveryEnv, Order, Rider
from apps.delivery.rl import RLPolicy
from simcore.matching import min_cost_matching

BIG = 1e9


def _slots(env: DeliveryEnv, fixed_load: dict[int, int] | None = None) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for rider in env.riders:
        load = fixed_load[rider.rid] if fixed_load is not None else rider.load
        for k in range(max(0, env.cfg.capacity - load)):
            out.append((rider.rid, k))
    return out


def _eta_cost(env: DeliveryEnv, rider: Rider, order: Order) -> float:
    return env.rider_eta(rider, order)


def _lateness_cost(env: DeliveryEnv, rider: Rider, order: Order) -> float:
    eta = _eta_cost(env, rider, order)
    late = max(0.0, env.now + eta - order.promise)
    return late + 0.01 * eta


class RandomDispatch:
    name = "random"

    def reset(self, env: DeliveryEnv) -> None:
        self._rng = np.random.default_rng(1234)

    def decide(self, env: DeliveryEnv) -> dict[int, int]:
        action: dict[int, int] = {}
        loads = {r.rid: r.load for r in env.riders}
        for order in sorted(env.pending(), key=lambda o: o.promise):
            options = [r.rid for r in env.riders if loads[r.rid] < env.cfg.capacity]
            if not options:
                continue
            rid = int(self._rng.choice(options))
            action[order.oid] = rid
            loads[rid] += 1
        return action


class FirstComeFirstServed:
    name = "fcfs"

    def reset(self, env: DeliveryEnv) -> None:
        self._cursor = 0

    def decide(self, env: DeliveryEnv) -> dict[int, int]:
        action: dict[int, int] = {}
        loads = {r.rid: r.load for r in env.riders}
        n = len(env.riders)
        for order in sorted(env.pending(), key=lambda o: o.created):
            for k in range(n):
                rid = (self._cursor + k) % n
                if loads[rid] < env.cfg.capacity:
                    action[order.oid] = rid
                    loads[rid] += 1
                    self._cursor = (rid + 1) % n
                    break
        return action


class GreedyNearest:
    name = "greedy-nearest"

    def reset(self, env: DeliveryEnv) -> None:
        pass

    def decide(self, env: DeliveryEnv) -> dict[int, int]:
        action: dict[int, int] = {}
        loads = {r.rid: r.load for r in env.riders}
        for order in sorted(env.pending(), key=lambda o: o.promise):
            best_rid: int | None = None
            best_eta = float("inf")
            for rider in env.riders:
                if loads[rider.rid] >= env.cfg.capacity:
                    continue
                eta = _eta_cost(env, rider, order)
                if eta < best_eta:
                    best_eta = eta
                    best_rid = rider.rid
            if best_rid is not None:
                action[order.oid] = best_rid
                loads[best_rid] += 1
        return action


class _MatchingBase:
    name = "matching"
    cost_fn = staticmethod(_eta_cost)
    switch_penalty = 0.0

    def reset(self, env: DeliveryEnv) -> None:
        pass

    def _orders(self, env: DeliveryEnv) -> list[Order]:
        return sorted(env.pending(), key=lambda o: o.promise)

    def _plan(
        self, env: DeliveryEnv, orders: list[Order], slots: list[tuple[int, int]]
    ) -> dict[int, int]:
        if not orders or not slots:
            return {}
        cost = np.full((len(orders), len(slots)), BIG)
        for a, order in enumerate(orders):
            for b, (rid, k) in enumerate(slots):
                value = self.cost_fn(env, env.riders[rid], order)
                if order.rider is not None and order.rider != rid:
                    value += self.switch_penalty
                cost[a, b] = value + 0.5 * k
        return {
            orders[row].oid: slots[col][0]
            for row, col in min_cost_matching(cost)
            if cost[row, col] < BIG / 2
        }


class Hungarian(_MatchingBase):
    name = "hungarian"
    cost_fn = staticmethod(_eta_cost)

    def decide(self, env: DeliveryEnv) -> dict[int, int]:
        return self._plan(env, self._orders(env), _slots(env))


class HungarianLateness(_MatchingBase):
    name = "hungarian-lateness"
    cost_fn = staticmethod(_lateness_cost)

    def decide(self, env: DeliveryEnv) -> dict[int, int]:
        return self._plan(env, self._orders(env), _slots(env))


class RollingLateness(_MatchingBase):
    name = "rolling-lateness"
    cost_fn = staticmethod(_lateness_cost)
    switch_penalty = 8.0

    def decide(self, env: DeliveryEnv) -> dict[int, int]:
        orders = sorted(env.movable_orders(), key=lambda o: o.promise)
        if not orders:
            return {}
        fixed: dict[int, int] = {r.rid: r.load for r in env.riders}
        for order in orders:
            if order.rider is not None:
                fixed[order.rider] -= 1
        slots = _slots(env, fixed)
        if not slots:
            return {}
        return self._plan(env, orders, slots)


class _Hold(Hungarian):
    """Hold orders for ``window`` minutes, then match the accumulated batch.

    This is the dispatch-timing decision: waiting can produce better matches
    (riders move closer, orders cluster) but every minute waited is a minute
    added to the customer's delivery time.
    """

    window = 1.0

    def reset(self, env: DeliveryEnv) -> None:
        self._last_dispatch = -1e9

    def decide(self, env: DeliveryEnv) -> dict[int, int]:
        if env.now - self._last_dispatch < self.window - 1e-9:
            return {}
        self._last_dispatch = env.now
        return super().decide(env)


class Hold2(_Hold):
    name = "hold-2min"
    window = 2.0


class Hold5(_Hold):
    name = "hold-5min"
    window = 5.0


STRATEGIES = [
    RandomDispatch,
    FirstComeFirstServed,
    GreedyNearest,
    Hungarian,
    HungarianLateness,
    RollingLateness,
    Hold2,
    Hold5,
    RLPolicy,
]
