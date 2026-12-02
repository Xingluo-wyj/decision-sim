# decision-sim

[![ci](https://github.com/Xingluo-wyj/decision-sim/actions/workflows/ci.yml/badge.svg)](https://github.com/Xingluo-wyj/decision-sim/actions/workflows/ci.yml)

One simulation core, two constrained online-allocation case studies.

`simcore` knows nothing about riders or tenants. It only knows
`reset / step / done / metrics`, plus a strategy plugin contract. Everything a
business cares about lives in `apps/`.

## Why these two live together

An instant-delivery dispatcher and a token-quota allocator look unrelated.
Structurally they are the same problem:

| | Delivery dispatch | Token quota |
|---|---|---|
| Scarce capacity | riders | tokens per minute |
| Stochastic arrivals | order stream | request stream |
| Online decision | which rider, and when to dispatch | how much budget each tenant gets |
| Business metrics | late rate, empty travel, cost per order | SLO, weighted SLO, fairness |
| Constraints | time windows, prep time, vehicle capacity | tiered SLAs, fixed budget |

## Layout

```
simcore/            shared core: env contract, runner, metrics, matching, CI benchmark
apps/delivery/      case study A: instant-delivery dispatch
apps/tokenpool/     case study B: multi-tenant token quota allocation
tests/
```

## Benchmarks

All numbers are **mean ± 95% CI over 5 seeds** on identical exogenous streams.
Every policy is labelled *reproduced*, *adapted* or *out of scope* in
[docs/baselines.md](docs/baselines.md) — including the two literature lines this
project deliberately does not reproduce.

**A. Delivery dispatch** — 20 riders, 120 min, capacity 1, grid streets, 8-min
merchant prep:

| strategy | served | on-time | on-time rate | bound | gap | empty travel | cost / order |
|---|---|---|---|---|---|---|---|
| random | 48.0 | 26.2 | 54.6% | 94.5% | 39.9% | 46.1% | 37.02 |
| fcfs | 46.2 | 23.4 | 50.6% | 94.5% | 43.9% | 48.3% | 38.57 |
| greedy-nearest | 52.4 | 36.2 | 69.0% | 94.5% | 25.5% | 41.5% | 33.56 |
| hungarian | **69.8** | 62.4 | 87.9% | 94.5% | 6.6% | 34.5% | **25.19** |
| **hungarian-lateness** | 66.6 | **63.0** | **93.7%** | 94.5% | **0.9%** | 37.9% | 26.33 |
| rolling-lateness | 65.0 | 60.2 | 91.5% | 94.5% | 3.0% | 37.9% | 27.04 |
| hold-2min | 68.8 | 63.0 | 90.3% | 94.5% | 4.2% | 33.2% | 25.39 |
| hold-5min | 67.4 | 61.4 | 89.7% | 94.5% | 4.8% | **29.9%** | 25.43 |
| rl-reinforce | 67.6 | **63.2** | 92.3% | 94.5% | 2.2% | 35.9% | 25.89 |

`bound` is a physical ceiling, not a policy: prep time plus direct travel, with a
rider already waiting at the merchant. No dispatcher can beat it. The best policy
lands **0.9 points** away from it, and its mean delivery time is 5.6 min above the
bound versus 18.2 min for a random policy.

**Scope.** Case study A is a controlled stress test. Demand is synthetic (Poisson
with a lunch peak, uniform locations), the street network is a uniform grid, and
there is no rider repositioning. The point is to isolate one decision — dispatch
and its timing — and measure it against a physical bound, not to forecast a real
city. External validity is carried by case study B, which replays a published
trace. Read the ordering of the policies and the gap to the bound as the
transferable result; the absolute numbers are not a city forecast.

![Delivery dispatch benchmark](docs/figures/delivery_dispatch.png)

**B. Token quota allocation** — 70k decode tokens/min vs ~80k demand, 64 slots,
6 tenants:

| strategy | completed | dropped | SLO | bound | gap | weighted SLO | TTFT p90 | goodput |
|---|---|---|---|---|---|---|---|---|
| equal-split | 12 950 | 2 519 | 45.2% | 100% | 54.8% | 33.8% | 5.5 min | 56.7 |
| proportional | 12 789 | 2 713 | 48.2% | 100% | 51.8% | 36.0% | 5.1 min | 60.5 |
| weighted-demand | 12 865 | 2 600 | 48.2% | 100% | 51.8% | 36.2% | 5.1 min | 60.5 |
| **tier-priority** | **14 745** | **632** | **88.0%** | 100% | **12.0%** | **94.7%** | 14.3 min | **110.4** |
| max-min-fair | 13 830 | 1 257 | 59.7% | 100% | 40.3% | 52.4% | 8.1 min | 74.9 |

Every request is individually feasible (`bound` = 100%): the shortfall is pure
capacity-sharing loss, not an impossible SLA. Under even allocation the
tightest-SLA tier reaches only **12.7%** SLO while the loosest reaches 100%. See
[apps/tokenpool/README.md](apps/tokenpool/README.md) for the per-tier breakdown.

![Token quota frontier](docs/figures/tokenpool_pareto.png)

Details, counter-intuitive results and known limitations live in
[apps/delivery/README.md](apps/delivery/README.md) and
[apps/tokenpool/README.md](apps/tokenpool/README.md).

## Quick start

```bash
pip install -e ".[dev]"
pytest
python -m apps.delivery.run
python -m apps.tokenpool.run

# or
docker compose run --rm delivery
docker compose run --rm tokenpool
```

## Dashboards

```bash
pip install -e ".[viz]"
streamlit run apps/tokenpool/dashboard.py    # port 8501
streamlit run apps/delivery/dashboard.py     # port 8502
```

Both expose the scenario knobs in a sidebar and recompute on demand. The
delivery one additionally rebuilds the batching policy from a hold-window
slider, so the "hold to save empty travel" trade-off can be checked by hand.

**Token quota — efficiency vs fairness**

![Token quota dashboard](docs/figures/dashboard.png)

**Delivery dispatch — quality vs wasted travel**

![Delivery dashboard](docs/figures/delivery_dashboard.png)

## Status

- [x] `simcore`: env/strategy contracts, `rollout`, `compare`, metrics,
      numpy-only min-cost matching, multi-seed CI benchmark
- [x] Physical lower bounds and optimality gaps for both case studies
- [x] `apps/delivery` v0.3: grid streets, merchant prep time, hold-vs-dispatch,
      8 policies, 5-seed confidence intervals
- [x] `apps/tokenpool` v0.1: 5 quota policies, Pareto frontier, fairness metrics
- [ ] `apps/tokenpool` v0.2: three-dimensional capacity (tokens + concurrency + KV cache)
- [x] Streamlit dashboard for case study B
- [x] Streamlit dashboard for case study A (with an interactive hold window)
