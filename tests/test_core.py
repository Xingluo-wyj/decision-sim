import pytest

from simcore.metrics import jain_fairness, percentile, slo_attainment
from simcore.runner import compare, rollout


class CounterEnv:
    """Tiny environment that advances one minute per step."""

    def __init__(self, steps: int = 3) -> None:
        self.steps = steps
        self.now = 0.0
        self.i = 0

    def reset(self, seed: int = 0) -> None:
        self.now = 0.0
        self.i = 0

    def step(self, action) -> None:
        self.i += action
        self.now += 1.0

    def done(self) -> bool:
        return self.now >= self.steps

    def metrics(self) -> dict[str, float]:
        return {"i": float(self.i)}


class OneStrategy:
    name = "one"

    def reset(self, env) -> None:
        pass

    def decide(self, env):
        return 1


class ZeroStrategy:
    name = "zero"

    def reset(self, env) -> None:
        pass

    def decide(self, env):
        return 0


def test_rollout_runs_to_completion():
    result = rollout(CounterEnv(), OneStrategy(), seed=1, record_history=True)
    assert result.metrics["i"] == 3.0
    assert len(result.history) == 3


def test_compare_uses_identical_environments():
    results = compare(lambda: CounterEnv(), [OneStrategy(), ZeroStrategy()], seed=7)
    assert results[0].metrics["i"] == 3.0
    assert results[1].metrics["i"] == 0.0


def test_percentile_interpolates():
    assert percentile([1, 2, 3, 4], 90) == pytest.approx(3.7)
    assert percentile([], 90) == 0.0
    assert percentile([5], 90) == 5.0


def test_slo_attainment():
    assert slo_attainment([10, 20, 30], slo=20) == pytest.approx(2 / 3)


def test_jain_fairness_bounds():
    assert jain_fairness([1, 1, 1]) == pytest.approx(1.0)
    assert jain_fairness([1, 0, 0]) == pytest.approx(1 / 3)
    assert jain_fairness([]) == 0.0


def test_benchmark_reports_zero_ci_for_a_single_seed():
    from simcore.bench import benchmark, format_table

    results = benchmark(lambda: CounterEnv(), [OneStrategy], seeds=[0], keys=["i"])
    mean, ci = results["one"]["i"]
    assert mean == pytest.approx(3.0)
    assert ci == 0.0
    assert "one" in format_table(results, ["i"])


def test_benchmark_aggregates_across_seeds():
    from simcore.bench import benchmark

    class SeededEnv(CounterEnv):
        def reset(self, seed: int = 0) -> None:
            super().reset(seed)
            self.steps = 3 + seed

    results = benchmark(lambda: SeededEnv(), [OneStrategy], seeds=[0, 1, 2], keys=["i"])
    mean, ci = results["one"]["i"]
    assert mean == pytest.approx(4.0)
    assert ci > 0.0
