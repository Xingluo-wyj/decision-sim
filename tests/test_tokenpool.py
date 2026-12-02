import numpy as np
import pytest

from apps.tokenpool.env import QuotaConfig, QuotaEnv
from apps.tokenpool.strategies import STRATEGIES
from simcore.runner import rollout


def _env(**kwargs):
    return QuotaEnv(QuotaConfig(**{"horizon_min": 20.0, **kwargs}))


def test_same_seed_reproduces_the_request_stream():
    a, b = _env(), _env()
    a.reset(seed=11)
    b.reset(seed=11)
    for _ in range(5):
        a.step({})
        b.step({})
    assert len(a.requests) == len(b.requests)
    for rid in a.requests:
        assert a.requests[rid].input_tokens == b.requests[rid].input_tokens
        assert a.requests[rid].output_tokens == b.requests[rid].output_tokens


def test_over_allocation_is_scaled_down():
    env = _env()
    env.reset(seed=2)
    env.step({t.tid: 1e9 for t in env.tenants})
    assert env._decode_served <= env.cfg.capacity_per_min + 1e-6


def test_completion_never_precedes_creation():
    env = _env()
    env.reset(seed=4)
    for _ in range(30):
        env.step({t.tid: env.cfg.capacity_per_min / len(env.tenants) for t in env.tenants})
    finished = [r for r in env.requests.values() if r.completed_at is not None]
    assert finished
    assert all(r.completed_at >= r.created for r in finished)
    assert all(r.ttft >= r.created for r in finished if r.ttft is not None)
    assert all(
        r.completed_at >= r.ttft for r in finished if r.ttft is not None
    ), "TTFT cannot be later than completion"


def test_concurrency_and_kv_limits_hold():
    env = _env(max_concurrency=4, kv_capacity=20_000.0)
    env.reset(seed=3)
    for _ in range(20):
        env.step({t.tid: env.cfg.capacity_per_min for t in env.tenants})
        assert env.in_flight() <= 4
        assert env.kv_used() <= 20_000.0 + 1e-6


def test_metrics_are_bounded():
    result = rollout(_env(), STRATEGIES[-1](), seed=3)
    m = result.metrics
    assert m["created"] > 0
    for key in ("slo_attainment", "weighted_slo", "fairness", "utilization"):
        assert 0.0 <= m[key] <= 1.0, key
    assert m["completed"] + m["dropped"] + m["backlog"] <= m["created"]


def test_lower_bound_metrics():
    result = rollout(_env(horizon_min=60.0), STRATEGIES[-1](), seed=1)
    m = result.metrics
    assert 0.0 <= m["feasible_rate"] <= 1.0
    assert m["mean_excess_min"] >= -1e-9, "no policy can beat the physical bound"
    assert m["slo_gap"] == pytest.approx(m["feasible_rate"] - m["slo_attainment"])


def test_every_strategy_runs():
    for cls in STRATEGIES:
        env = _env(horizon_min=12.0)
        result = rollout(env, cls(), seed=5)
        assert result.strategy == cls.name
        assert result.metrics["created"] > 0


def test_maxmin_fair_never_exceeds_capacity():
    from apps.tokenpool.strategies import MaxMinFair

    env = _env()
    env.reset(seed=6)
    env.step({})
    allocation = MaxMinFair().decide(env)
    assert sum(allocation.values()) <= env.cfg.capacity_per_min + 1e-6


def test_token_pools_never_exceeds_capacity():
    from apps.tokenpool.strategies import TokenPools

    env = _env()
    env.reset(seed=7)
    env.step({})
    strategy = TokenPools()
    strategy.reset(env)
    allocation = strategy.decide(env)
    assert sum(allocation.values()) <= env.cfg.capacity_per_min + 1e-6
    assert all(v >= 0 for v in allocation.values())
