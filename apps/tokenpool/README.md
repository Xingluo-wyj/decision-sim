# Case study B: token quota allocation

## The business problem

A platform owns a fixed inference budget. Several tenants send requests. Each
tenant has a commercial tier (gold / silver / bronze), an SLO and its own arrival
rate. Every tick the control plane must decide **how much decode budget each
tenant gets**. The same capacity, allocated differently, produces very different
SLA attainment, tail latency and fairness.

This is the "token factory to end user" problem.

## What is simulated (v0.2)

Three capacity dimensions, not one:

| Dimension | Default | What it constrains |
|---|---|---|
| decode budget | 70k tokens/min | the scarce shared resource; a tenant's quota is its share |
| concurrency | 64 slots | how many requests can be in flight at once |
| KV cache | 400k tokens | `input + output` reserved per in-flight request |

Service model:

* **prefill** runs at a fixed 50k tokens/min per request, so
  `TTFT = queue wait + input / 50k`;
* **decode** consumes the shared budget in earliest-deadline-first order;
* quota a tenant cannot absorb is redistributed by quota weight, so the budget is
  never wasted on an idle tenant;
* requests that miss their deadline while still queued are **dropped**, which
  makes admission control a real decision.

## Policies

| Policy | Idea |
|---|---|
| `equal-split` | same share to every tenant with a backlog |
| `proportional` | share proportional to current backlog |
| `weighted-demand` | backlog weighted by tier priority |
| `tier-priority` | fill gold, then silver, then bronze |
| `max-min-fair` | water-fill so every tenant's completed-token share is equal |
| `token-pools-2026` | static entitlement + work-conserving borrow + debt credit, adapted from Cunningham (2026) |

`token-pools-2026` is an adaptation of
[*Token Management in Multi-Tenant AI Inference Platforms*](https://arxiv.org/abs/2603.00356):
the paper's entitlements are (tokens, KV, concurrency) on a Kubernetes control
plane; here the entitlement is decode tokens per minute and admission stays in
the environment. The borrow and debt mechanisms are reproduced; the autoscaling
and burst dimensions are not.

## Results

Decode budget 70k tokens/min against ~80k of demand (~14% overload), 64 slots,
120 minutes, **3 seeds**, identical request stream:

| strategy | completed | dropped | SLO | bound | gap | weighted SLO | TTFT p90 (min) | TPOT (ms) | fairness | goodput |
|---|---|---|---|---|---|---|---|---|---|---|
| equal-split | 12 950 | 2 519 | 45.2% | 100% | 54.8% | 33.8% | 5.5 | 18.6 | 0.979 | 56.7 |
| proportional | 12 789 | 2 713 | 48.2% | 100% | 51.8% | 36.0% | 5.1 | 18.7 | 0.970 | 60.5 |
| weighted-demand | 12 865 | 2 600 | 48.2% | 100% | 51.8% | 36.2% | 5.1 | 18.8 | 0.975 | 60.5 |
| **tier-priority** | **14 745** | **632** | **88.0%** | 100% | **12.0%** | **94.7%** | 14.3 | **16.4** | 0.970 | **110.4** |
| max-min-fair | 13 830 | 1 257 | 59.7% | 100% | 40.3% | 52.4% | 8.1 | 18.4 | **1.000** | 74.9 |
| token-pools-2026 | 12 936 | 2 539 | 45.6% | 100% | 54.4% | 34.2% | 5.3 | 20.4 | 0.978 | 57.2 |

**The bound.** A request served completely alone takes
`lb = input / prefill_rate + output / capacity`. If `lb > SLA` the deadline is
physically impossible for any policy. Here **every request is feasible**
(`bound = 100%`), so the entire 12% shortfall of the best policy is queueing and
capacity-sharing loss, not an unreachable SLA. `mean excess` — actual latency
minus `lb` — is 2.5-4.3 minutes across policies.

## Per-tier SLO — the number that matters

| strategy | gold (SLO 2-2.5 min) | silver (5-8 min) | bronze (15-20 min) |
|---|---|---|---|
| equal-split | **12.7%** | 55.8% | **100%** |
| proportional | 10.3% | 71.8% | 100% |
| weighted-demand | 11.3% | 69.4% | 100% |
| tier-priority | **100%** | **100%** | 38.7% |
| max-min-fair | 38.5% | 65.6% | 95.6% |

## Findings

**1. Even allocation starves the tenant with the tightest SLO.**Under `equal-split`, gold reaches 12.7% while bronze reaches 100%. The mechanism
is the drop rule: a gold request that waits more than 2 minutes is dropped, while
a bronze request can wait 20. When the platform is overloaded, "fair" allocation
means the strictest-SLA tenant fails first. The aggregate 44.3% SLO hides a total
failure in the most commercially important tier.

**2. Priority scheduling fixes gold and breaks bronze, and the tail shows it.**
`tier-priority` reaches 100% for gold and silver and drops 4x fewer requests, but
bronze falls to 38.7% and TTFT p90 triples (14.4 min vs 5.7). End-to-end SLO alone
would make this look like a free win; TTFT is what exposes who pays for it.

**3. Token-level fairness is the worst of both worlds here.**
`max-min-fair` equalises completed-token share and reaches a perfect fairness
index, yet gold still sits at 38.5% — far below `tier-priority` — while bronze
stays near 100%. Fairness on tokens does not translate into fairness on requests,
because token-heavy tenants consume far more budget per request.

**4. A modelling change reversed a v0.1 conclusion.**
In the token-flow model, proportional allocation collapsed (32% weighted SLO). In
the time-based model it is close to `equal-split` and better on goodput (60.9 vs
55.7). The earlier "proportional is harmful" claim was an artifact of the
simplified service model, not a property of the policy.

## Real trace replay

The Poisson workload is replaced by the public **Azure LLM inference trace**
(Splitwise, ISCA 2024): 19,366 requests over 58.4 minutes, 332 requests/min,
mean context 1,155 tokens, mean generated 211 tokens — about **70k decode
tokens/min**, which matches the default budget almost exactly.

```bash
python -m apps.tokenpool.run \
  --trace data/AzureLLMInferenceTrace_conv.csv \
  --capacity 70000 --concurrency 64 --tick 0.05 --horizon 60
```

| strategy | completed | dropped | SLO | weighted SLO | TTFT p90 | TPOT | goodput |
|---|---|---|---|---|---|---|---|
| equal-split | 19 040 | 326 | 95.1% | 93.7% | 1.98 min | 61.5 ms | 286.3 |
| proportional | 19 067 | 299 | 95.9% | 94.7% | 1.97 min | 62.5 ms | 288.6 |
| weighted-demand | 19 108 | 258 | 96.4% | 95.3% | 1.97 min | 62.3 ms | 290.0 |
| **tier-priority** | **19 366** | **0** | **100%** | **100%** | 5.33 min | 61.6 ms | **301.0** |
| max-min-fair | 19 300 | 66 | 99.0% | 98.7% | 2.01 min | 57.5 ms | 298.0 |

At near-capacity the policies converge: everything is above 95% SLO. The
differences appear only under deliberate overload, which is what the synthetic
scenario above creates. The trace replay's value is that the *arrival process and
request sizes* are real, so the TTPT/TPOT magnitudes can be checked against a
published workload.

Get the full trace from
[Azure/AzurePublicDataset](https://github.com/Azure/AzurePublicDataset/tree/master/data)
(`data/AzureLLMInferenceTrace_conv.csv`, CC-BY). A 2,000-row sample ships in
`tests/data/azure_conv_sample.csv` so the parser is tested without the download.

The trace has no tenant identity, so replay assigns each request to a tenant by
arrival-rate weight. Arrivals and sizes are real; **the tenant split is
synthetic**, and that is the main caveat of this section.

## Run it

```bash
python -m apps.tokenpool.run
python -m apps.tokenpool.run --capacity 60000 --concurrency 32 --seeds 5

# or
docker compose run --rm tokenpool
```

## Dashboard

```bash
pip install -e ".[viz]"
streamlit run apps/tokenpool/dashboard.py
```

Sliders change the decode budget, concurrency slots, horizon and seed count.

## Known limitations

1. Prefill rate is constant per request; a real engine batches prefill and the
   cost depends on the current batch composition.
2. One model shape per tenant. Model heterogeneity and routing are out of scope.
3. Arrivals are Poisson rather than a real trace (Azure LLM inference trace and
   BurstGPT are the obvious next inputs).
4. `drop_late` drops exactly at the deadline; a production system would shed load
   earlier, based on predicted SLO violation.
5. The decode budget is shared by EDF within a tenant, so per-request TPOT is a
   consequence of the quota rather than an independent control.

## Next

* Real request trace behind the same interface
* Admission control as a first-class policy dimension
* Streamlit sweep: budget vs SLO vs fairness surface
