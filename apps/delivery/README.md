# Case study A: instant-delivery dispatch

## The business problem

A city has `N` riders and a stream of orders. Each order has a merchant
location, a customer location and a promised delivery time. Every minute the
platform decides **which rider takes which order** — and, just as important,
**whether to dispatch now or hold the order for a better match later**.

This is the "who delivers what, and when to dispatch it" problem.

## Scope: a controlled stress test, not a city forecast

Demand is synthetic (Poisson arrivals with a lunch peak, uniformly placed
merchants and customers), the street network is a uniform grid, and riders never
reposition while idle. Those are deliberate simplifications: they isolate the
dispatch decision and let every policy be compared against the same physical
lower bound.

Two consequences worth stating up front:

* **The ordering is the result, not the absolute numbers.** Which policy wins, and
  how far it sits from the bound, are the transferable claims. The exact on-time
  rate of a synthetic city is not.
* **External validity is carried by case study B**, which replays a published
  Azure trace. A is where a single decision is isolated; B is where the workload
  is real.

## What is simulated (v0.3)

* Orders arrive as a non-homogeneous Poisson process with a lunch peak.
* **Grid street network**: riders move along axis-aligned streets (L1 distance),
  so there is no diagonal shortcut.
* **Merchant preparation time**: an order is not collectable before
  `created + 8 min`. A rider that arrives early waits at the merchant.
* A rider carries up to `capacity` orders; routes are built by cheapest insertion.
* An assignment can be changed until the rider is within `commit_min` minutes of
  the pickup; after that it is locked.
* The environment accepts an empty action, so **holding is a legal decision**.

## Policies

| Policy | Objective | Timing |
|---|---|---|
| `random` | baseline | every tick |
| `fcfs` | first come, first served | every tick |
| `greedy-nearest` | smallest ETA, earliest promise first | every tick |
| `hungarian` | min total ETA (assignment as matching) | every tick |
| `hungarian-lateness` | min predicted lateness | every tick |
| `rolling-lateness` | min lateness over all movable orders | every tick |
| `hold-2min` | min total ETA, batch then match | every 2 min |
| `hold-5min` | min total ETA, batch then match | every 5 min |

## Results

20 riders, 120 minutes, 0.45 orders/min, capacity 1, **5 seeds**, mean ± 95% CI:

| strategy | served | on-time | on-time rate | bound | gap | mean excess (min) | p90 (min) | empty travel | cost / order |
|---|---|---|---|---|---|---|---|---|---|
| random | 48.0 | 26.2 | 54.6% | 94.5% | 39.9% | 18.2 | 62.3 | 46.1% | 37.02 |
| fcfs | 46.2 | 23.4 | 50.6% | 94.5% | 43.9% | 20.6 | 64.7 | 48.3% | 38.57 |
| greedy-nearest | 52.4 | 36.2 | 69.0% | 94.5% | 25.5% | 11.8 | 58.8 | 41.5% | 33.56 |
| hungarian | **69.8** | 62.4 | 87.9% | 94.5% | 6.6% | 6.4 | 44.8 | 34.5% | **25.19** |
| **hungarian-lateness** | 66.6 | **63.0** | **93.7%** | 94.5% | **0.9%** | **5.6** | **40.9** | 37.9% | 26.33 |
| rolling-lateness | 65.0 | 60.2 | 91.5% | 94.5% | 3.0% | 7.0 | 43.3 | 37.9% | 27.04 |
| hold-2min | 68.8 | 63.0 | 90.3% | 94.5% | 4.2% | 5.9 | 42.7 | 33.2% | 25.39 |
| hold-5min | 67.4 | 61.4 | 89.7% | 94.5% | 4.8% | 6.2 | 43.1 | **29.9%** | 25.43 |
| rl-reinforce | 67.6 | **63.2** | 92.3% | 94.5% | 2.2% | **4.8** | 41.1 | 35.9% | 25.89 |

### Learned baseline

`rl-reinforce` is a matched-style policy: an MLP scores every (order, rider) pair,
pairs are selected sequentially, and the network is trained with REINFORCE on this
same simulator. Reward is `on_time_rate_fair − 0.25 · empty_ratio`.

| | |
|---|---|
| architecture | 7 → 64 → 64 → 1, tanh |
| training | 600 episodes, seeds 10 000+, Adam 3e-3 |
| evaluation | seeds 0-4, never seen in training |
| inference | numpy, weights shipped in `rl_mlp_weights.npz` |
| retrain (neural) | `python -m apps.delivery.rl_nn` (needs PyTorch) |
| retrain (linear) | `python -m apps.delivery.rl` (numpy only) |

It is **not** a reproduction of a published agent — it is a learning baseline
built here. See [docs/baselines.md](../../docs/baselines.md).

It lands within 1.4 points of the best heuristic on on-time rate, but delivers
**more orders on time than any policy** (63.2) and has the **lowest mean excess
over the physical bound** (4.8 min). The gap to `hungarian-lateness` is the price
of serving more orders, not of a worse decision rule.

No GPU is needed: the network is tiny and the simulator's step loop dominates.
A GPU would only matter at a much larger rider count.

**The bound.** `lb = prep + travel(merchant → customer)`, assuming a rider is
already waiting at the merchant when the food is ready. No policy can deliver
faster, so `bound` is the share of orders physically deliverable within the
promise and `gap = bound − achieved` is what dispatch, queueing and rider
availability actually cost. `mean excess` is the same quantity in minutes.

![Delivery dispatch benchmark](../../docs/figures/delivery_dispatch.png)

## Findings

**0. The best policy is 0.9 points from a physical ceiling.**
`hungarian-lateness` reaches 93.7% on-time against a bound of 94.5%, and its mean
delivery is 5.6 minutes above the bound. A random dispatcher leaves 40 points and
18.2 minutes on the table. This is what the "better policy" comparison was hiding:
the remaining headroom is about one percent, not forty.

**1. Dispatch timing is a real lever, and holding reduces waste.**`hold-5min` cuts empty travel from 34.5% (immediate Hungarian) to 29.9% — a 13%
relative reduction — while serving only 2.4 fewer orders. Batching orders before
matching gives the matcher a better choice set. Waiting costs latency, but not
SLA attainment: on-time rate stays at 91.2%.

**2. Optimising a proxy is not optimising the business metric.**
`hungarian` minimises total ETA and serves the most orders, but
`hungarian-lateness` minimises predicted lateness and delivers a higher on-time
rate (94.6% vs 89.6%) with a lower p90 (40.9 vs 44.8 min).

**3. Merchant prep time changes the problem, not just the numbers.**
Before prep time was modelled, sending the nearest rider was almost always right.
Once an order is not collectable for 8 minutes, a rider that arrives early simply
waits — so ETA and *ready time* both matter, and the greedy policy loses a large
part of its advantage.

**4. Rolling re-optimisation is not automatically better.**
Re-planning every tick makes riders turn around: empty travel rises and
throughput falls. With 1-minute decision ticks, myopic matching is already close
to the ceiling.

## Run it

```bash
python -m apps.delivery.run
python -m apps.delivery.run --capacity 2 --riders 30 --seeds 10

# or
docker compose run --rm delivery
```

## Dashboard

```bash
pip install -e ".[viz]"
streamlit run apps/delivery/dashboard.py
```

Sliders change riders, order capacity, arrival rate, horizon and the hold window.
The hold-window slider rebuilds the batching policy on the fly, so the "hold to
save empty travel" trade-off can be checked interactively rather than taken from
the table.

![Delivery dashboard](../../docs/figures/delivery_dashboard.png)

## Known limitations

1. The grid is uniform: no highways, no one-way streets, no time-varying congestion.
2. Order locations are uniform; real demand clusters around merchants and offices.
3. ETA inside one tick is static: orders assigned in the same tick do not see each
   other's marginal delay.
4. No rider acceptance/rejection and no idle repositioning.
5. `rolling-lateness` and the hold policies have untuned parameters.

## Next

* Real rider trajectories and OSM road network behind the same interface
* Idle repositioning as a second decision dimension
* Learning-based dispatch baseline for comparison
* Streamlit dashboard with load and hold-window sliders
