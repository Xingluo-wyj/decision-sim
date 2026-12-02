"""Quota policies. Each one only sees the public environment API."""

from __future__ import annotations

from apps.tokenpool.env import QuotaEnv, Tenant


def _active(env: QuotaEnv) -> list[Tenant]:
    return [t for t in env.tenants if env.demand(t.tid) > 0]


def _fill(env: QuotaEnv, weights: dict[int, float], cap: float) -> dict[int, float]:
    """Split ``cap`` by ``weights``, cap each tenant at its backlog, redistribute
    the surplus. Without redistribution a policy can waste capacity whenever one
    tenant's share exceeds what it actually has queued."""
    alloc = {tid: 0.0 for tid, w in weights.items() if w > 0}
    if not alloc:
        return {}
    remaining = cap
    demand = {tid: env.demand(tid) for tid in alloc}
    fixed: set[int] = set()
    while remaining > 1e-9:
        open_ids = [tid for tid in alloc if tid not in fixed]
        total_w = sum(weights[tid] for tid in open_ids)
        if total_w <= 0:
            break
        progressed = False
        for tid in open_ids:
            give = remaining * weights[tid] / total_w
            add = min(give, demand[tid] - alloc[tid])
            if add > 0:
                alloc[tid] += add
                remaining -= add
                progressed = True
            if alloc[tid] >= demand[tid] - 1e-9:
                fixed.add(tid)
        if not progressed:
            break
    return alloc


class EqualSplit:
    name = "equal-split"

    def reset(self, env: QuotaEnv) -> None:
        pass

    def decide(self, env: QuotaEnv) -> dict[int, float]:
        active = _active(env)
        if not active:
            return {}
        return _fill(env, {t.tid: 1.0 for t in active}, env.cfg.capacity_per_min)


class ProportionalDemand:
    name = "proportional"

    def reset(self, env: QuotaEnv) -> None:
        pass

    def decide(self, env: QuotaEnv) -> dict[int, float]:
        active = _active(env)
        if not active:
            return {}
        weights = {t.tid: env.demand(t.tid) for t in active}
        return _fill(env, weights, env.cfg.capacity_per_min)


class WeightedDemand:
    """Demand weighted by the commercial priority of the tenant's tier."""

    name = "weighted-demand"

    def reset(self, env: QuotaEnv) -> None:
        pass

    def decide(self, env: QuotaEnv) -> dict[int, float]:
        active = _active(env)
        if not active:
            return {}
        weights = {t.tid: t.weight * env.demand(t.tid) for t in active}
        return _fill(env, weights, env.cfg.capacity_per_min)


class TierPriority:
    """Fill gold first, then silver, then bronze with whatever is left."""

    name = "tier-priority"
    TIERS = ("gold", "silver", "bronze")

    def reset(self, env: QuotaEnv) -> None:
        pass

    def decide(self, env: QuotaEnv) -> dict[int, float]:
        allocation: dict[int, float] = {}
        remaining = env.cfg.capacity_per_min
        for tier in self.TIERS:
            group = [t for t in env.tenants if t.tier == tier and env.demand(t.tid) > 0]
            if not group:
                continue
            part = _fill(env, {t.tid: 1.0 for t in group}, remaining)
            allocation.update(part)
            remaining -= sum(part.values())
            if remaining <= 1e-9:
                break
        return allocation


class MaxMinFair:
    """Water-filling on *normalised* service: equalise completed-token share.

    Finds the highest level ``L`` such that granting every tenant
    ``L * created_tokens - served_tokens`` (capped by its backlog) still fits in
    the capacity budget.
    """

    name = "max-min-fair"

    def reset(self, env: QuotaEnv) -> None:
        pass

    def decide(self, env: QuotaEnv) -> dict[int, float]:
        active = _active(env)
        if not active:
            return {}
        cap = env.cfg.capacity_per_min
        demand = {t.tid: env.demand(t.tid) for t in active}

        def alloc_at(level: float) -> dict[int, float]:
            out: dict[int, float] = {}
            for tenant in active:
                if tenant.created_tokens <= 0:
                    out[tenant.tid] = 0.0
                    continue
                want = level * tenant.created_tokens - tenant.completed_tokens
                out[tenant.tid] = min(max(0.0, want), demand[tenant.tid])
            return out

        lo, hi = 0.0, 1.0
        while sum(alloc_at(hi).values()) < cap and hi < 1e6:
            hi *= 2.0
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            if sum(alloc_at(mid).values()) < cap:
                lo = mid
            else:
                hi = mid
        allocation = alloc_at(hi)
        total = sum(allocation.values())
        if total > cap:
            allocation = {tid: v * cap / total for tid, v in allocation.items()}
        return allocation


STRATEGIES = [EqualSplit, ProportionalDemand, WeightedDemand, TierPriority, MaxMinFair]
