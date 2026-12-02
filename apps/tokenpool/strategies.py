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


class TokenPools:
    """Adapted from Cunningham (2026), *Token Management in Multi-Tenant AI
    Inference Platforms* (arXiv:2603.00356).

    The paper models inference capacity as explicit per-tenant entitlements and
    adds three mechanisms: work-conserving backfill of idle entitlement, burst
    dimensions, and debt-based fairness. This is an adaptation of those three to
    the quota action space:

    * each tenant holds a static entitlement proportional to its tier weight;
    * unused entitlement is lent to tenants with a deficit (work-conserving);
    * a tenant that repeatedly stays below its entitlement builds credit and wins
      a larger share of the surplus later.

    It is not a reproduction of the paper's Kubernetes control plane, only of its
    allocation policy. The entitlement is expressed in decode tokens per minute,
    not in the paper's (tokens, KV, concurrency) triple.
    """

    name = "token-pools-2026"
    debt_decay = 0.9

    def reset(self, env: QuotaEnv) -> None:
        self._credit = {t.tid: 0.0 for t in env.tenants}

    def decide(self, env: QuotaEnv) -> dict[int, float]:
        cap = env.cfg.capacity_per_min
        total_weight = sum(t.weight for t in env.tenants)
        if total_weight <= 0:
            return {}
        entitlement = {t.tid: cap * t.weight / total_weight for t in env.tenants}
        demand = {t.tid: env.demand(t.tid) for t in env.tenants}

        allocation = {
            tid: min(entitlement[tid], demand[tid]) if demand[tid] > 0 else 0.0
            for tid in entitlement
        }
        surplus = cap - sum(allocation.values())
        if surplus > 1e-9:
            deficits = {
                tid: demand[tid] - allocation[tid]
                for tid in entitlement
                if demand[tid] > allocation[tid]
            }
            total_deficit = sum(deficits.values())
            if total_deficit > 0:
                scores = {
                    tid: d * (1.0 + max(0.0, self._credit[tid]) / cap)
                    for tid, d in deficits.items()
                }
                total_score = sum(scores.values())
                for tid, score in scores.items():
                    allocation[tid] += surplus * score / total_score

        for tid in entitlement:
            unused = entitlement[tid] - allocation[tid]
            self._credit[tid] = self.debt_decay * self._credit[tid] + max(0.0, unused)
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


STRATEGIES = [
    EqualSplit,
    ProportionalDemand,
    WeightedDemand,
    TierPriority,
    MaxMinFair,
    TokenPools,
]
