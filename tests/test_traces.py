from pathlib import Path

import pytest

from apps.tokenpool.env import QuotaConfig, QuotaEnv
from apps.tokenpool.traces import (
    clip,
    load_azure_trace,
    load_burstgpt_trace,
)

DATA = Path(__file__).parent / "data"


def test_azure_trace_is_parsed_and_sorted():
    arrivals = load_azure_trace(DATA / "azure_sample.csv", time_scale=1.0)
    assert [a.t for a in arrivals] == [0.0, 1.5, 3.0, 10.0, 70.0]
    assert arrivals[0].input_tokens == 100
    assert arrivals[-1].output_tokens == 100


def test_time_scale_is_applied_and_rebased():
    arrivals = load_azure_trace(DATA / "azure_sample.csv", time_scale=1.0 / 60.0)
    assert arrivals[0].t == pytest.approx(0.0)
    assert arrivals[1].t == pytest.approx(1.5 / 60.0)


def test_burstgpt_trace_is_parsed():
    arrivals = load_burstgpt_trace(DATA / "burstgpt_sample.csv", time_scale=1.0)
    assert len(arrivals) == 3
    assert arrivals[1].input_tokens == 200
    assert arrivals[1].output_tokens == 40


def test_missing_column_is_reported():
    with pytest.raises(ValueError):
        load_azure_trace(DATA / "burstgpt_sample.csv")


def test_clip_respects_horizon():
    arrivals = load_azure_trace(DATA / "azure_sample.csv", time_scale=1.0)
    assert len(clip(arrivals, 10.0)) == 3


def test_real_azure_sample_uses_iso_timestamps():
    arrivals = load_azure_trace(DATA / "azure_conv_sample.csv")
    assert len(arrivals) == 2000
    assert arrivals[0].t == 0.0
    assert arrivals[-1].t > 0.0
    times = [a.t for a in arrivals]
    assert times == sorted(times)
    assert all(a.input_tokens > 0 for a in arrivals)


def test_env_replays_a_trace():
    arrivals = load_azure_trace(DATA / "azure_sample.csv", time_scale=1.0)
    env = QuotaEnv(QuotaConfig(horizon_min=100.0), arrivals=arrivals)
    env.reset(seed=0)
    while not env.done():
        env.step({t.tid: env.cfg.capacity_per_min for t in env.tenants})
    assert env.metrics()["created"] == 5
