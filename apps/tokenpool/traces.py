"""Loaders for public LLM serving traces.

Two formats are supported:

* **Azure LLM inference trace** (`AzureLLMInferenceDataset2023`): columns
  ``TIMESTAMP, ContextTokens, GeneratedTokens``.
* **BurstGPT**: columns ``Timestamp, Model, Request tokens, Response tokens,
  Total tokens, Log Type``.

Both loaders return ``Arrival`` records with time in simulation minutes. Column
matching is case-insensitive and tolerates whitespace and a UTF-8 BOM, because
the published files differ slightly between releases.

The traces carry no tenant identity, so a replay assigns each request to a tenant
by arrival-rate weight. Arrivals and request sizes are real; the tenant split is
synthetic. That is stated explicitly in the README rather than hidden.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path


@dataclass(frozen=True)
class Arrival:
    t: float
    input_tokens: float
    output_tokens: float


def _columns(fieldnames: list[str] | None) -> dict[str, str]:
    return {name.strip().lower(): name for name in (fieldnames or [])}


def _seconds(value: str) -> float:
    """Parse a timestamp that is either epoch seconds or an ISO datetime.

    The Azure trace ships ``2023-11-16 18:15:46.6805900``, i.e. seven fractional
    digits, which ``fromisoformat`` rejects before Python 3.11.
    """
    text = value.strip()
    try:
        return float(text)
    except ValueError:
        pass
    if "." in text:
        head, frac = text.split(".", 1)
        text = f"{head}.{frac[:6]}"
    return datetime.fromisoformat(text).timestamp()


def _parse(path: str | Path, t_key: str, i_key: str, o_key: str,
           time_scale: float, limit: int | None) -> list[Arrival]:
    raw: list[tuple[float, float, float]] = []
    with open(path, newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        cols = _columns(reader.fieldnames)
        missing = [k for k in (t_key, i_key, o_key) if k not in cols]
        if missing:
            raise ValueError(
                f"{path}: missing column(s) {missing}; found {sorted(cols)}"
            )
        for row in reader:
            try:
                t = _seconds(row[cols[t_key]])
                inp = float(row[cols[i_key]])
                out = float(row[cols[o_key]])
            except (TypeError, ValueError):
                continue
            raw.append((t, inp, out))
            if limit is not None and len(raw) >= limit:
                break
    if not raw:
        return []
    base = min(item[0] for item in raw)
    rows = [Arrival(t=(t - base) * time_scale, input_tokens=i, output_tokens=o) for t, i, o in raw]
    rows.sort(key=lambda a: a.t)
    return rows


def load_azure_trace(
    path: str | Path,
    time_scale: float = 1.0 / 60.0,
    limit: int | None = None,
) -> list[Arrival]:
    """Azure LLM inference trace. Timestamps are seconds by default."""
    return _parse(path, "timestamp", "contexttokens", "generatedtokens", time_scale, limit)


def load_burstgpt_trace(
    path: str | Path,
    time_scale: float = 1.0 / 60.0,
    limit: int | None = None,
) -> list[Arrival]:
    """BurstGPT trace. Timestamps are seconds by default."""
    return _parse(path, "timestamp", "request tokens", "response tokens", time_scale, limit)


def clip(arrivals: list[Arrival], horizon: float) -> list[Arrival]:
    """Keep arrivals that fall inside the simulated horizon."""
    return [a for a in arrivals if 0.0 <= a.t < horizon]


LOADERS = {
    "azure": load_azure_trace,
    "burstgpt": load_burstgpt_trace,
}
