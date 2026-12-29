"""Confirmed-fractal swing detection (causal — no look-ahead).

A bar i is a swing high when its high is >= the highs of the `k` bars on both
sides (ties broken toward the earlier bar). It is only *known* at bar i+k:
`confirmed_at = i + k`. Any downstream logic must respect that lag.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class Swing:
    index: pd.Timestamp   # bar where the extreme occurred
    confirmed_at: pd.Timestamp
    price: float
    kind: str             # 'high' | 'low'
    swing_id: str         # e.g. 'H-000123'


def detect_swings(df: pd.DataFrame, k: int = 2) -> list[Swing]:
    """Return swings ordered by confirmation time; ties -> earlier bar wins."""
    highs, lows = df["high"].to_numpy(), df["low"].to_numpy()
    idx = df.index
    out: list[Swing] = []
    n = len(df)
    for i in range(k, n - k):
        left_h = highs[i - k : i]
        right_h = highs[i + 1 : i + k + 1]
        if highs[i] >= left_h.max() and highs[i] > right_h.max():
            out.append(Swing(idx[i], idx[i + k], float(highs[i]), "high", ""))
        left_l = lows[i - k : i]
        right_l = lows[i + 1 : i + k + 1]
        if lows[i] <= left_l.min() and lows[i] < right_l.min():
            out.append(Swing(idx[i], idx[i + k], float(lows[i]), "low", ""))
    out.sort(key=lambda s: (s.confirmed_at, s.index))
    for j, s in enumerate(out):
        object.__setattr__(s, "swing_id", f"{'H' if s.kind == 'high' else 'L'}-{j:06d}")
    return out
