"""Streamlit dashboard for the instant-delivery case study.

    streamlit run apps/delivery/dashboard.py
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

from apps.delivery.env import DeliveryConfig, DeliveryEnv
from apps.delivery.strategies import (
    GreedyNearest,
    Hold2,
    Hungarian,
    HungarianLateness,
    RollingLateness,
)
from simcore.bench import benchmark

KEYS = [
    "served",
    "on_time_served",
    "unserved_fair",
    "on_time_rate_fair",
    "feasible_rate",
    "on_time_gap",
    "p90_delivery_min",
    "empty_ratio",
    "cost_per_order",
]

DISPLAY = [
    "served",
    "on-time",
    "unserved",
    "on-time rate",
    "bound",
    "gap to bound",
    "p90 (min)",
    "empty travel",
    "cost / order",
]

st.set_page_config(page_title="Instant delivery dispatch", layout="wide")

st.title("Instant delivery dispatch")
st.caption(
    "Riders move on a grid, orders are not collectable before the merchant is "
    "ready, and the dispatcher may deliberately hold orders for a better match."
)


def _hold_class(window: float) -> type:
    label = f"{window:g}"
    return type(f"Hold{label}", (Hold2,), {"name": f"hold-{label}min", "window": window})


with st.sidebar:
    st.header("Scenario")
    riders = st.slider("Riders", 10, 60, 20, 5)
    capacity = st.slider("Orders per rider", 1, 3, 1, 1)
    base_rate = st.slider("Arrival rate (orders/min)", 0.2, 1.0, 0.45, 0.05)
    horizon = st.slider("Horizon (minutes)", 60, 240, 120, 10)
    seeds = st.slider("Seeds", 1, 5, 3)
    hold_window = st.slider("Hold window (minutes)", 0.0, 8.0, 2.0, 0.5)
    run = st.button("Run benchmark", type="primary")


def _benchmark(riders: int, capacity: int, rate: float, horizon: int, seeds: int, window: float):
    cfg = DeliveryConfig(
        n_riders=int(riders),
        capacity=int(capacity),
        base_rate=float(rate),
        horizon_min=float(horizon),
    )
    strategies = [GreedyNearest, Hungarian, HungarianLateness, RollingLateness]
    if window > 0:
        strategies.append(_hold_class(window))
    return benchmark(lambda: DeliveryEnv(cfg), strategies, range(int(seeds)), KEYS)


if run or "delivery_result" not in st.session_state:
    with st.spinner("Running simulation..."):
        st.session_state["delivery_result"] = _benchmark(
            riders, capacity, base_rate, horizon, seeds, hold_window
        )

results = st.session_state["delivery_result"]

rows = {name: {key: stats[key][0] for key in KEYS} for name, stats in results.items()}
frame = pd.DataFrame(rows).T[KEYS]
frame.columns = DISPLAY
frame.index.name = "policy"
frame["served"] = frame["served"].round(0).astype(int)
frame["on-time"] = frame["on-time"].round(0).astype(int)
frame["unserved"] = frame["unserved"].round(0).astype(int)
float_cols = ["on-time rate", "bound", "gap to bound", "p90 (min)", "empty travel", "cost / order"]
frame[float_cols] = frame[float_cols].round(3)

left, right = st.columns([1, 1])

with left:
    st.subheader("Policies")
    st.dataframe(
        frame,
        width="stretch",
        column_config={
            "on-time rate": st.column_config.NumberColumn(format="%.3f"),
            "bound": st.column_config.NumberColumn(format="%.3f"),
            "gap to bound": st.column_config.NumberColumn(format="%.3f"),
            "p90 (min)": st.column_config.NumberColumn(format="%.1f"),
            "empty travel": st.column_config.NumberColumn(format="%.3f"),
            "cost / order": st.column_config.NumberColumn(format="%.2f"),
        },
    )

with right:
    st.subheader("Service quality vs wasted travel")
    names = list(results)
    on_time = [results[n]["on_time_served"][0] for n in names]
    empty = [results[n]["empty_ratio"][0] * 100 for n in names]

    fig, ax1 = plt.subplots(figsize=(6.4, 4.4))
    x = np.arange(len(names))
    ax1.bar(x - 0.2, on_time, width=0.4, color="#2b6cb0", label="on-time deliveries")
    ax1.set_ylabel("on-time deliveries")
    ax1.set_ylim(0, max(on_time) * 1.35)
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, rotation=25, ha="right", fontsize=8)

    ax2 = ax1.twinx()
    ax2.bar(x + 0.2, empty, width=0.4, color="#dd6b20", label="empty travel")
    ax2.set_ylabel("empty travel (%)")
    ax2.set_ylim(0, 100)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=7)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

st.subheader("Cost per order vs on-time rate")
fig2, ax = plt.subplots(figsize=(7.4, 4.2))
for name, stats in results.items():
    served = stats["served"][0]
    ax.scatter(
        stats["cost_per_order"][0],
        stats["on_time_rate_fair"][0] * 100,
        s=max(served, 1) * 1.6,
        alpha=0.75,
        edgecolor="white",
        color="#2b6cb0",
    )
    ax.annotate(name, (stats["cost_per_order"][0], stats["on_time_rate_fair"][0] * 100),
                textcoords="offset points", xytext=(7, 5), fontsize=8)
ax.set_xlabel("cost per order")
ax.set_ylabel("on-time rate (%)")
ax.margins(x=0.12, y=0.15)
ax.grid(alpha=0.25)
fig2.tight_layout()
st.pyplot(fig2)
plt.close(fig2)
