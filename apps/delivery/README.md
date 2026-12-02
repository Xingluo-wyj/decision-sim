# Case study A: instant-delivery dispatch

## The business problem

A city has `N` riders and a stream of orders. Each order has a merchant
location, a customer location and a promised delivery time. Every minute the
platform decides **which rider takes which order** — and, just as important,
**whether to dispatch now or hold the order for a better match later**.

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

| strategy | served | on-time | late rate | p90 (min) | empty travel | cost / order |
|---|---|---|---|---|---|---|
| random | 48.0 ± 2.1 | 26.2 | 45.4% | 62.3 | 46.1% | 37.02 |
| fcfs | 46.2 ± 2.1 | 23.4 | 49.4% | 64.7 | 48.3% | 38.57 |
| greedy-nearest | 52.4 ± 2.0 | 36.2 | 31.0% | 58.8 | 41.5% | 33.56 |
| hungarian | **69.8 ± 5.3** | 62.4 | 10.4% | 44.8 | 34.5% | **25.19** |
| hungarian-lateness | 66.6 ± 3.4 | **63.0** | **5.4%** | **40.9** | 37.9% | 26.33 |
| rolling-lateness | 65.0 ± 4.5 | 60.2 | 7.4% | 43.3 | 37.9% | 27.04 |
| hold-2min | 68.8 ± 4.8 | 63.0 | 8.4% | 42.7 | 33.2% | 25.39 |
| hold-5min | 67.4 ± 4.2 | 61.4 | 8.8% | 43.1 | **29.9%** | 25.43 |

![Delivery dispatch benchmark](../../docs/figures/delivery_dispatch.png)

## Four findings worth keeping

**1. Dispatch timing is a real lever, and holding reduces waste.**
`hold-5min` cuts empty travel from 34.5% (immediate Hungarian) to 29.9% — a 13%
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
