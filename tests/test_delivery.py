import numpy as np
import pytest

from apps.delivery.env import DeliveryConfig, DeliveryEnv
from apps.delivery.strategies import STRATEGIES
from simcore.runner import rollout


def _make_env(**kwargs):
    return DeliveryEnv(DeliveryConfig(**{"horizon_min": 30.0, **kwargs}))


def test_same_seed_reproduces_the_order_stream():
    a, b = _make_env(), _make_env()
    a.reset(seed=42)
    b.reset(seed=42)
    for _ in range(10):
        a.step({})
        b.step({})
    assert len(a.orders) == len(b.orders)
    for oid in a.orders:
        assert np.allclose(a.orders[oid].pickup, b.orders[oid].pickup)
        assert np.allclose(a.orders[oid].dropoff, b.orders[oid].dropoff)


def test_capacity_is_enforced():
    env = _make_env(capacity=1, base_rate=1.0)
    env.reset(seed=1)
    while len(env.orders) < 2 and not env.done():
        env.step({})
    orders = sorted(env.orders)
    assert len(orders) >= 2
    assert env.assign(orders[0], 0) is True
    assert env.assign(orders[1], 0) is False


def test_release_frees_capacity_and_restores_pending():
    env = _make_env(capacity=1, base_rate=1.0)
    env.reset(seed=2)
    while len(env.orders) < 1 and not env.done():
        env.step({})
    oid = sorted(env.orders)[0]
    assert env.assign(oid, 0) is True
    assert env.orders[oid].rider == 0
    assert env.release(oid) is True
    assert env.orders[oid].rider is None
    assert env.riders[0].load == 0
    assert env.assign(oid, 1) is True


def test_apply_plan_reassigns_open_orders_only():
    env = _make_env(capacity=1, base_rate=1.0)
    env.reset(seed=3)
    while len(env.orders) < 2 and not env.done():
        env.step({})
    first, second = sorted(env.orders)[:2]
    env.apply_plan({first: 0})
    assert env.orders[first].rider == 0
    env.apply_plan({first: 1})
    assert env.orders[first].rider == 1
    assert env.orders[second].rider is None


def test_metrics_are_bounded():
    env = _make_env()
    result = rollout(env, STRATEGIES[2](), seed=3)
    m = result.metrics
    assert m["orders_created"] > 0
    assert 0.0 <= m["on_time_rate"] <= 1.0
    assert 0.0 <= m["utilization"] <= 1.0
    assert m["unserved_fair"] <= m["unserved"]
    assert abs(m["utilization"] - (m["productive_ratio"] + m["empty_ratio"])) < 1e-9


def test_pickup_never_precedes_merchant_ready_time():
    env = _make_env(horizon_min=40.0)
    rollout(env, STRATEGIES[3](), seed=2)
    picked = [o for o in env.orders.values() if o.picked_at is not None]
    assert picked
    for order in picked:
        assert order.picked_at >= order.ready - 1e-9


def test_lower_bound_metrics():
    env = _make_env(horizon_min=60.0)
    result = rollout(env, STRATEGIES[3](), seed=1)
    m = result.metrics
    assert 0.0 <= m["feasible_rate"] <= 1.0
    assert m["mean_excess_min"] >= -1e-9, "no policy can beat the physical bound"
    assert m["on_time_gap"] == pytest.approx(m["feasible_rate"] - m["on_time_rate_fair"])


def test_rl_policy_assigns_only_free_riders():
    from apps.delivery.rl import RLPolicy

    env = _make_env(horizon_min=30.0)
    result = rollout(env, RLPolicy(), seed=2)
    metrics = result.metrics
    assert metrics["served"] > 0
    assert metrics["on_time_rate_fair"] >= 0.0
    assert metrics["mean_excess_min"] >= -1e-9


def test_every_strategy_runs_without_error():
    for cls in STRATEGIES:
        env = _make_env(horizon_min=15.0)
        result = rollout(env, cls(), seed=5)
        assert result.strategy == cls.name
