"""Case study B: token quota allocation on a multi-tenant inference platform.

v0.2 replaces the single token-budget model with a three-dimensional service
model:

* **decode capacity** (tokens/min): the scarce shared resource. A tenant's quota
  is its share of this budget. While decoding, a request gets ``quota / n_dec``.
* **concurrency** (slots): at most ``max_concurrency`` requests in flight.
* **KV cache** (tokens): each in-flight request holds ``input + output`` tokens
  of cache, reserved at admission.

Prefill has its own fixed rate, so TTFT is
``queue wait + input_tokens / prefill_rate`` and TPOT is
``1 / (quota / n_dec)``. Requests that miss their deadline while still queued are
dropped, which makes admission control a real decision.

The action stays ``{tenant_id: decode_tokens_per_min}``, so every policy written
for v0.1 still works unchanged.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from simcore.metrics import jain_fairness, mean, p90


@dataclass
class TenantSpec:
    name: str
    tier: str
    weight: float
    rate: float
    mean_input: float
    mean_output: float
    sla_min: float


DEFAULT_TENANTS: list[TenantSpec] = [
    TenantSpec("chat-gold", "gold", 3.0, 32.0, 2_000.0, 400.0, 2.0),
    TenantSpec("search-gold", "gold", 3.0, 28.0, 1_500.0, 300.0, 2.5),
    TenantSpec("app-silver", "silver", 2.0, 24.0, 2_500.0, 500.0, 5.0),
    TenantSpec("batch-silver", "silver", 2.0, 20.0, 3_000.0, 800.0, 8.0),
    TenantSpec("etl-bronze", "bronze", 1.0, 16.0, 4_000.0, 1_000.0, 15.0),
    TenantSpec("crawl-bronze", "bronze", 1.0, 12.0, 5_000.0, 1_200.0, 20.0),
]


@dataclass
class QuotaConfig:
    capacity_per_min: float = 70_000.0       # decode tokens/min, the shared budget
    prefill_tokens_per_min: float = 50_000.0  # per request, not shared
    max_concurrency: int = 64
    kv_capacity: float = 400_000.0
    horizon_min: float = 120.0
    tick_min: float = 0.25
    size_sigma: float = 0.3
    min_decode_rate: float = 60.0             # tokens/min needed before admitting
    drop_late: bool = True
    infra_cost_per_min: float = 1.0


@dataclass
class Tenant:
    tid: int
    name: str
    tier: str
    weight: float
    rate: float
    mean_input: float
    mean_output: float
    sla_min: float
    created: int = 0
    completed: int = 0
    dropped: int = 0
    decode_tokens: float = 0.0
    created_tokens: float = 0.0
    completed_tokens: float = 0.0


@dataclass
class Request:
    rid: int
    tid: int
    input_tokens: float
    output_tokens: float
    created: float
    deadline: float
    state: str = "queued"  # queued | prefill | decode | done | dropped
    prefill_done: float = 0.0
    generated: float = 0.0
    lb_min: float = 0.0
    admitted_at: float | None = None
    ttft: float | None = None
    completed_at: float | None = None

    @property
    def kv_need(self) -> float:
        return self.input_tokens + self.output_tokens

    @property
    def remaining(self) -> float:
        if self.state in ("queued",):
            return self.input_tokens + self.output_tokens
        if self.state in ("done", "dropped"):
            return 0.0
        return max(0.0, self.input_tokens - self.prefill_done) + max(
            0.0, self.output_tokens - self.generated
        )


class QuotaEnv:
    """Minute-stepped multi-tenant inference serving simulator."""

    def __init__(
        self,
        cfg: QuotaConfig | None = None,
        tenants: list[TenantSpec] | None = None,
        arrivals: list | None = None,
    ) -> None:
        self.cfg = cfg or QuotaConfig()
        self.specs = tenants or DEFAULT_TENANTS
        self._arrivals_source = arrivals
        self.reset()

    # ------------------------------------------------------------------ lifecycle
    def reset(self, seed: int = 0) -> None:
        self.rng = np.random.default_rng(seed)
        self.now = 0.0
        self._next_rid = 0
        self.requests: dict[int, Request] = {}
        self.queues: list[list[Request]] = [[] for _ in self.specs]
        self.inflight: list[list[Request]] = [[] for _ in self.specs]
        self.tenants = [
            Tenant(
                tid=i,
                name=s.name,
                tier=s.tier,
                weight=s.weight,
                rate=s.rate,
                mean_input=s.mean_input,
                mean_output=s.mean_output,
                sla_min=s.sla_min,
            )
            for i, s in enumerate(self.specs)
        ]
        self._decode_served = 0.0
        self._kv_peak = 0.0
        self._admitted = 0

        rates = np.asarray([t.rate for t in self.tenants], dtype=float)
        self._tenant_weights = rates / rates.sum() if rates.sum() > 0 else None
        if self._arrivals_source is not None:
            self._arrivals = [
                a for a in self._arrivals_source if 0.0 <= a.t < self.cfg.horizon_min
            ]
        else:
            self._arrivals = None
        self._arrival_idx = 0

    def done(self) -> bool:
        return self.now >= self.cfg.horizon_min - 1e-9

    def step(self, allocation: dict[int, float] | None) -> None:
        t0 = self.now
        t1 = min(t0 + self.cfg.tick_min, self.cfg.horizon_min)
        self._spawn(t0, t1)

        if self.cfg.drop_late:
            self._drop_late()

        positive = {tid: max(0.0, v) for tid, v in (allocation or {}).items()}
        total = sum(positive.values())
        scale = self.cfg.capacity_per_min / total if total > self.cfg.capacity_per_min else 1.0
        budget = {tid: v * scale for tid, v in positive.items()}

        self._admit(budget)
        self._serve(budget)
        self.now = t1
        self._kv_peak = max(self._kv_peak, self.kv_used())

    # ------------------------------------------------------------------ queries
    def demand(self, tid: int) -> float:
        return sum(r.remaining for r in self.queues[tid]) + sum(
            r.remaining for r in self.inflight[tid]
        )

    def backlog(self) -> int:
        return sum(len(q) for q in self.queues)

    def kv_used(self) -> float:
        return float(sum(r.kv_need for list_ in self.inflight for r in list_))

    def in_flight(self) -> int:
        return sum(len(list_) for list_ in self.inflight)

    # ------------------------------------------------------------------ internals
    def _spawn(self, t0: float, t1: float) -> None:
        if t1 <= t0:
            return
        if self._arrivals is not None:
            self._spawn_trace(t0, t1)
            return
        span = t1 - t0
        sigma = self.cfg.size_sigma
        for tenant in self.tenants:
            for _ in range(int(self.rng.poisson(tenant.rate * span))):
                created = float(t0)
                input_tokens = float(
                    self.rng.lognormal(math.log(tenant.mean_input) - 0.5 * sigma**2, sigma)
                )
                output_tokens = float(
                    self.rng.lognormal(math.log(tenant.mean_output) - 0.5 * sigma**2, sigma)
                )
                self._make_request(tenant.tid, created, input_tokens, output_tokens)

    def _spawn_trace(self, t0: float, t1: float) -> None:
        arrivals = self._arrivals or []
        while self._arrival_idx < len(arrivals):
            arrival = arrivals[self._arrival_idx]
            if arrival.t >= t1:
                break
            self._arrival_idx += 1
            if arrival.t < t0:
                continue
            if self._tenant_weights is None:
                tid = 0
            else:
                tid = int(self.rng.choice(len(self.tenants), p=self._tenant_weights))
            self._make_request(tid, arrival.t, arrival.input_tokens, arrival.output_tokens)

    def _make_request(
        self, tid: int, created: float, input_tokens: float, output_tokens: float
    ) -> None:
        tenant = self.tenants[tid]
        req = Request(
            rid=self._next_rid,
            tid=tid,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            created=created,
            deadline=created + tenant.sla_min,
            lb_min=input_tokens / self.cfg.prefill_tokens_per_min
            + output_tokens / self.cfg.capacity_per_min,
        )
        self._next_rid += 1
        self.requests[req.rid] = req
        self.queues[tid].append(req)
        tenant.created += 1
        tenant.created_tokens += input_tokens + output_tokens

    def _drop_late(self) -> None:
        for tid, queue in enumerate(self.queues):
            keep = []
            for req in queue:
                if req.deadline < self.now:
                    req.state = "dropped"
                    self.tenants[tid].dropped += 1
                else:
                    keep.append(req)
            self.queues[tid] = keep

    def _admit(self, budget: dict[int, float]) -> None:
        free = self.cfg.max_concurrency - self.in_flight()
        kv_left = self.cfg.kv_capacity - self.kv_used()
        if free <= 0 or kv_left <= 0:
            return

        order = sorted(self.tenants, key=lambda t: -budget.get(t.tid, 0.0))
        for tenant in order:
            self.queues[tenant.tid].sort(key=lambda r: r.deadline)

        # Round-robin so one tenant cannot monopolise every concurrency slot;
        # a serial pass would let the first tenant take all of them and leave
        # the other tenants' quotas unused.
        while free > 0 and kv_left > 0:
            progressed = False
            for tenant in order:
                if free <= 0 or kv_left <= 0:
                    break
                queue = self.queues[tenant.tid]
                if not queue:
                    continue
                quota = budget.get(tenant.tid, 0.0)
                if quota <= 0:
                    continue
                decoding = sum(1 for r in self.inflight[tenant.tid] if r.state == "decode")
                share = quota / max(decoding + 1, 1)
                if share < self.cfg.min_decode_rate:
                    continue
                req = queue[0]
                if req.kv_need > kv_left:
                    continue
                queue.pop(0)
                req.state = "prefill"
                req.admitted_at = self.now
                self.inflight[tenant.tid].append(req)
                free -= 1
                kv_left -= req.kv_need
                self._admitted += 1
                progressed = True
            if not progressed:
                break

    def _decode_need(self, tenant: Tenant) -> float:
        return sum(
            max(0.0, r.output_tokens - r.generated)
            for r in self.inflight[tenant.tid]
            if r.state == "decode"
        )

    def _decode(self, tenant: Tenant, amount: float) -> float:
        """Serve up to ``amount`` decode tokens for one tenant, EDF order."""
        if amount <= 0:
            return 0.0
        remaining = amount
        used = 0.0
        rate = amount / self.cfg.tick_min
        decoding = sorted(
            (r for r in self.inflight[tenant.tid] if r.state == "decode"),
            key=lambda r: r.deadline,
        )
        for req in decoding:
            if remaining <= 1e-12:
                break
            need = req.output_tokens - req.generated
            if need <= 1e-12:
                continue
            step = min(need, remaining)
            req.generated += step
            remaining -= step
            used += step
            tenant.decode_tokens += step
            self._decode_served += step
            if req.generated >= req.output_tokens - 1e-9:
                finish = self.now + step / rate
                if req.ttft is not None:
                    finish = max(finish, req.ttft)
                req.completed_at = finish
                req.state = "done"
                tenant.completed += 1
                tenant.completed_tokens += req.input_tokens + req.output_tokens
                self.inflight[tenant.tid].remove(req)
        return used

    def _serve(self, budget: dict[int, float]) -> None:
        prefill_step = self.cfg.prefill_tokens_per_min * self.cfg.tick_min
        for tenant in self.tenants:
            # Prefill has a fixed per-request rate and does not consume the
            # shared decode budget.
            for req in list(self.inflight[tenant.tid]):
                if req.state != "prefill":
                    continue
                need = req.input_tokens - req.prefill_done
                step = min(need, prefill_step)
                req.prefill_done += step
                if req.prefill_done >= req.input_tokens - 1e-9:
                    req.state = "decode"
                    req.ttft = self.now + (step / prefill_step) * self.cfg.tick_min

        tick_budget = self.cfg.capacity_per_min * self.cfg.tick_min
        served = 0.0
        for tenant in self.tenants:
            served += self._decode(tenant, budget.get(tenant.tid, 0.0) * self.cfg.tick_min)

        # Work-conserving surplus: quota that a tenant cannot absorb (it has no
        # request with remaining decode work) is redistributed by quota weight
        # instead of being thrown away.
        for _ in range(4):
            surplus = tick_budget - served
            if surplus <= 1e-9:
                break
            open_tenants = [t for t in self.tenants if self._decode_need(t) > 0]
            if not open_tenants:
                break
            weights = {t.tid: max(budget.get(t.tid, 0.0), 1.0) for t in open_tenants}
            total_w = sum(weights.values())
            gained = 0.0
            for tenant in open_tenants:
                gained += self._decode(tenant, surplus * weights[tenant.tid] / total_w)
            if gained <= 1e-9:
                break
            served += gained

    # ------------------------------------------------------------------ metrics
    def metrics(self) -> dict[str, float]:
        elapsed = max(self.now, 1e-9)
        judged = [r for r in self.requests.values() if r.deadline <= self.cfg.horizon_min]
        done = [r for r in judged if r.state == "done"]
        on_time = [r for r in done if r.completed_at is not None and r.completed_at <= r.deadline]

        ttft = [(r.ttft - r.created) for r in done if r.ttft is not None]
        tpot_ms = [
            (r.completed_at - r.ttft) / r.output_tokens * 60_000.0
            for r in done
            if r.ttft is not None and r.completed_at is not None and r.output_tokens > 0
        ]

        total_weight = sum(self.tenants[r.tid].weight for r in judged)
        on_time_weight = sum(self.tenants[r.tid].weight for r in on_time)

        # Physical lower bound: a request served alone takes prefill plus decode
        # of its own output. Any shared system is slower, so this is a bound.
        excess = [
            (r.completed_at - r.created) - r.lb_min
            for r in done
            if r.completed_at is not None
        ]
        feasible = sum(
            1 for r in judged if r.lb_min <= self.tenants[r.tid].sla_min - 1e-9
        )
        feasible_rate = feasible / len(judged) if judged else 1.0
        slo_rate = len(on_time) / len(judged) if judged else 1.0

        tier_slo: dict[str, float] = {}
        for tier in ("gold", "silver", "bronze"):
            sub = [r for r in judged if self.tenants[r.tid].tier == tier]
            hits = [
                r
                for r in sub
                if r.state == "done" and r.completed_at is not None and r.completed_at <= r.deadline
            ]
            tier_slo[f"slo_{tier}"] = len(hits) / len(sub) if sub else 1.0

        rates = [t.completed / t.created for t in self.tenants if t.created > 0]
        return {
            "created": float(len(self.requests)),
            "completed": float(sum(t.completed for t in self.tenants)),
            "dropped": float(sum(t.dropped for t in self.tenants)),
            "backlog": float(self.backlog()),
            "slo_attainment": slo_rate,
            "feasible_rate": feasible_rate,
            "slo_gap": feasible_rate - slo_rate,
            "weighted_slo": on_time_weight / total_weight if total_weight else 1.0,
            "fairness": jain_fairness(rates),
            "goodput": len(on_time) / elapsed,
            "ttft_p90_min": p90(ttft),
            "ttft_mean_min": mean(ttft),
            "tpot_ms": mean(tpot_ms),
            "mean_excess_min": mean(excess),
            "p90_excess_min": p90(excess),
            "utilization": min(1.0, self._decode_served / (self.cfg.capacity_per_min * elapsed)),
            "kv_peak": self._kv_peak,
            "cost_per_request": self.cfg.infra_cost_per_min
            * elapsed
            / max(sum(t.completed for t in self.tenants), 1),
            **tier_slo,
        }
