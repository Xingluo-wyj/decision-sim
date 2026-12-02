"""Streamlit dashboard for the token quota case study.

    streamlit run apps/tokenpool/dashboard.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from apps.tokenpool.env import QuotaConfig, QuotaEnv
from apps.tokenpool.strategies import STRATEGIES
from simcore.bench import benchmark

TABLE_KEYS = [
    "completed",
    "dropped",
    "slo_attainment",
    "feasible_rate",
    "slo_gap",
    "weighted_slo",
    "ttft_p90_min",
    "tpot_ms",
    "fairness",
    "goodput",
]
TIER_KEYS = ["slo_gold", "slo_silver", "slo_bronze"]
KEYS = TABLE_KEYS + TIER_KEYS

DISPLAY = [
    "completed",
    "dropped",
    "SLO",
    "bound",
    "gap to bound",
    "weighted SLO",
    "TTFT p90 (min)",
    "TPOT (ms)",
    "fairness",
    "goodput",
]

st.set_page_config(page_title="Token quota allocation", layout="wide")

st.title("Token quota allocation")
st.caption(
    "Decode budget, concurrency slots and KV cache are shared across tenants. "
    "Every minute the platform decides how much decode budget each tenant gets."
)

with st.sidebar:
    st.header("Scenario")
    capacity = st.slider("Decode budget (tokens/min)", 40_000, 100_000, 70_000, 5_000)
    concurrency = st.slider("Concurrency slots", 16, 128, 64, 8)
    horizon = st.slider("Horizon (minutes)", 60, 240, 120, 10)
    seeds = st.slider("Seeds", 1, 10, 3)
    run = st.button("Run benchmark", type="primary")


def _benchmark(capacity: int, concurrency: int, horizon: int, seeds: int):
    cfg = QuotaConfig(
        capacity_per_min=float(capacity),
        max_concurrency=int(concurrency),
        horizon_min=float(horizon),
    )
    return benchmark(lambda: QuotaEnv(cfg), STRATEGIES, range(int(seeds)), KEYS)


if run or "tokenpool_result" not in st.session_state:
    with st.spinner("Running simulation..."):
        st.session_state["tokenpool_result"] = _benchmark(capacity, concurrency, horizon, seeds)

results = st.session_state["tokenpool_result"]

rows = {name: {key: stats[key][0] for key in KEYS} for name, stats in results.items()}
frame = pd.DataFrame(rows).T[TABLE_KEYS]
frame.columns = DISPLAY
frame.index.name = "policy"
frame["completed"] = frame["completed"].round(0).astype(int)
frame["dropped"] = frame["dropped"].round(0).astype(int)
float_cols = ["SLO", "bound", "gap to bound", "weighted SLO", "TTFT p90 (min)", "TPOT (ms)", "fairness", "goodput"]
frame[float_cols] = frame[float_cols].round(3)

left, right = st.columns([1, 1])

with left:
    st.subheader("Policies")
    st.dataframe(
        frame,
        width="stretch",
        column_config={
            "SLO": st.column_config.NumberColumn(format="%.3f"),
            "bound": st.column_config.NumberColumn(format="%.3f"),
            "gap to bound": st.column_config.NumberColumn(format="%.3f"),
            "weighted SLO": st.column_config.NumberColumn(format="%.3f"),
            "TTFT p90 (min)": st.column_config.NumberColumn(format="%.2f"),
            "TPOT (ms)": st.column_config.NumberColumn(format="%.1f"),
            "fairness": st.column_config.NumberColumn(format="%.3f"),
            "goodput": st.column_config.NumberColumn(format="%.2f"),
        },
    )

with right:
    st.subheader("Efficiency vs fairness")
    fig, ax = plt.subplots(figsize=(6.2, 4.6))
    for i, (name, stats) in enumerate(results.items()):
        fairness = stats["fairness"][0]
        slo = stats["weighted_slo"][0] * 100
        completed = stats["completed"][0]
        ax.scatter(fairness, slo, s=completed / 6, color="#2b6cb0", alpha=0.75, edgecolor="white")
        right_edge = fairness > 0.98
        ax.annotate(
            name,
            (fairness, slo),
            textcoords="offset points",
            xytext=(-12, 6 + (i % 3) * 10) if right_edge else (8, 4 + (i % 2) * 9),
            ha="right" if right_edge else "left",
            fontsize=8,
        )
    ax.margins(x=0.12, y=0.12)
    ax.set_xlabel("Jain fairness")
    ax.set_ylabel("weighted SLO (%)")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

st.subheader("SLO by tier — who pays for the allocation")
names = list(results)
gold = [results[n]["slo_gold"][0] * 100 for n in names]
silver = [results[n]["slo_silver"][0] * 100 for n in names]
bronze = [results[n]["slo_bronze"][0] * 100 for n in names]

fig2, ax2 = plt.subplots(figsize=(8.4, 3.8))
x = np.arange(len(names))
width = 0.26
ax2.bar(x - width, gold, width, label="gold", color="#c53030")
ax2.bar(x, silver, width, label="silver", color="#2b6cb0")
ax2.bar(x + width, bronze, width, label="bronze", color="#38a169")
ax2.set_xticks(x)
ax2.set_xticklabels(names, rotation=20, ha="right")
ax2.set_ylabel("SLO attainment (%)")
ax2.set_ylim(0, 110)
ax2.legend(ncol=3, fontsize=8)
ax2.grid(axis="y", alpha=0.25)
fig2.tight_layout()
st.pyplot(fig2)
plt.close(fig2)
