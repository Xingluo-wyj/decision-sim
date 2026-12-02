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

**A. Delivery dispatch** — 20 riders, 120 min, capacity 1, grid streets, 8-min
merchant prep:

| strategy | served | on-time | late rate | empty travel | cost / order |
|---|---|---|---|---|---|
| random | 48.0 ± 2.1 | 26.2 | 45.4% | 46.1% | 37.02 |
| fcfs | 46.2 ± 2.1 | 23.4 | 49.4% | 48.3% | 38.57 |
| greedy-nearest | 52.4 ± 2.0 | 36.2 | 31.0% | 41.5% | 33.56 |
| hungarian | **69.8 ± 5.3** | 62.4 | 10.4% | 34.5% | **25.19** |
| **hungarian-lateness** | 66.6 ± 3.4 | **63.0** | **5.4%** | 37.9% | 26.33 |
| rolling-lateness | 65.0 ± 4.5 | 60.2 | 7.4% | 37.9% | 27.04 |
| hold-2min | 68.8 ± 4.8 | 63.0 | 8.4% | 33.2% | 25.39 |
| **hold-5min** | 67.4 ± 4.2 | 61.4 | 8.8% | **29.9%** | 25.43 |

![Delivery dispatch benchmark](docs/figures/delivery_dispatch.png)

**B. Token quota allocation** — 70k decode tokens/min vs ~80k demand, 64 slots,
6 tenants:

| strategy | completed | SLO | weighted SLO | TTFT p90 (min) | fairness | goodput |
|---|---|---|---|---|---|---|
| equal-split | 12 917 | 44.3% | 33.0% | 5.7 | 0.979 | 55.7 |
| proportional | 12 740 | 48.5% | 36.1% | 5.1 | 0.969 | 60.9 |
| weighted-demand | 12 812 | 48.2% | 36.0% | 5.2 | 0.974 | 60.5 |
| **tier-priority** | **14 751** | **87.9%** | **94.7%** | 14.4 | 0.968 | **110.4** |
| max-min-fair | 13 813 | 58.8% | 51.4% | 8.1 | **1.000** | 73.9 |

Under even allocation the tightest-SLA tier reaches only **12.7%** SLO while the
loosest reaches 100%. See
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
- [x] `apps/delivery` v0.3: grid streets, merchant prep time, hold-vs-dispatch,
      8 policies, 5-seed confidence intervals
- [x] `apps/tokenpool` v0.1: 5 quota policies, Pareto frontier, fairness metrics
- [ ] `apps/tokenpool` v0.2: three-dimensional capacity (tokens + concurrency + KV cache)
- [x] Streamlit dashboard for case study B
- [x] Streamlit dashboard for case study A (with an interactive hold window)
