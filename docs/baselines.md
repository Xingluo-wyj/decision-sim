# Baselines and their provenance

Every policy in this repository is either a reproduction, an adaptation, or a
sanity check. This table says which, because "my policy beats a strawman" is not
a result.

## Case study A — instant delivery

| Baseline | Source | Year | Status |
|---|---|---|---|
| `random`, `fcfs` | folklore | — | sanity checks |
| `greedy-nearest` | nearest-neighbour dispatch | — | sanity check |
| `hungarian` | Kuhn, *The Hungarian method for the assignment problem* | 1955 | **reproduced**; still the industry-standard assignment layer |
| `hungarian-lateness` | earliest-deadline-first objective | — | **adapted**: EDD is classic scheduling, the cost function is ours |
| `rolling-lateness` | re-optimisation with a commit rule | — | adapted, negative result reported |
| `hold-2min`, `hold-5min` | *Dispatch or Hold?* (Transportation Science) | 2026 | **adapted**: fixed batching window; the paper learns the hold policy, we do not |
| OR-Tools VRPTW | Google OR-Tools routing library | 2024+ | **attempted, not shipped**: the routing model crashes natively (0xC0000409) inside this environment, and at capacity 1 a VRPTW reduces to the assignment problem `hungarian` already solves |
| `rl-reinforce` | built here: REINFORCE over (order, rider) pair scores, MLP 7→64→64→1 | 2026 | **learning baseline, not a paper reproduction**: trained on this simulator, numpy inference, weights shipped |
| RL dispatch (KDD'24, GenMatch'26, meal-delivery DRL) | — | 2022-2026 | **not reproduced**, see below |

**Why no published RL reproduction.** The 2022-2026 dispatch literature is
dominated by value-based and generative matching methods. Reproducing one
faithfully needs its offline logs, training infrastructure and a tuned reward.
This project ships instead a **learning baseline trained here** (`rl-reinforce`),
which answers "does learning help at this scale" honestly, without pretending to
reproduce a specific paper. A half-fitted reimplementation of KDD'24 would be
worse evidence than a clearly-labelled home-grown agent.

**What sits above both.** The physical lower bound (`prep + direct travel`) is a
stronger comparator than any single policy: it says how much room is left for
*any* method, learned or not. See the `bound` column in the case study README.

## Case study B — token quota allocation

| Baseline | Source | Year | Status |
|---|---|---|---|
| `equal-split` | fair share | — | sanity check |
| `proportional` | backlog-proportional sharing | — | sanity check |
| `weighted-demand` | priority-weighted sharing | — | sanity check |
| `tier-priority` | strict priority scheduling | — | classic, still what most serving stacks do |
| `max-min-fair` | max-min fair share (water-filling) | — | **reproduced** |
| `token-pools-2026` | Cunningham, *Token Management in Multi-Tenant AI Inference Platforms* (arXiv:2603.00356) | 2026 | **adapted**: entitlement + work-conserving borrow + debt credit reproduced; autoscaling and burst dimensions not |
| DRF | Ghodsi et al., *Dominant Resource Fairness* | 2011 | **n/a**: with a single allocatable resource (decode budget) DRF reduces to `max-min-fair` |
| WFQ | weighted fair queueing | — | n/a for the same reason: one allocatable resource |
| CQB-MNL, M-CMAB | contextual queueing bandits for routing/scheduling | 2026 | **out of scope**: they learn request routing, which this action space does not expose |

**What the 2026 baseline did and did not buy.** `token-pools-2026` reaches 45.6%
SLO, statistically indistinguishable from `equal-split` (45.2%), while improving
fairness only marginally (0.978 vs 0.979). Its stated goal is entitlement
isolation and work-conserving backfill, not tiered SLA attainment — and the result
matches that goal. The lesson is worth keeping: copying a recent control-plane
abstraction does not automatically fix a priority inversion that comes from the
drop rule.

## Honest summary

* Two recent papers are adapted (`token-pools-2026`, dispatch-or-hold), one classic
  algorithm is reproduced faithfully (`hungarian`, `max-min-fair`), and the rest
  are explicit sanity checks.
* One learning baseline is trained here (`rl-reinforce`) and clearly labelled as
  not a paper reproduction; the published RL line is still not reproduced.
* Three things are deliberately not delivered — published RL agents, bandit
  routing and the OR-Tools VRPTW model. Each is documented with its reason rather
  than silently omitted, and the failed one is not shipped broken.
* Every policy is evaluated against a physical lower bound, so a weak baseline
  cannot flatter a strong one.
