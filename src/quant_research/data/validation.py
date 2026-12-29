"""OHLCV integrity validation (Master Spec Part II, §3).

Returns a report dict; optionally drops invalid rows. Checks: ordering,
duplicates, OHLC sanity (high >= open/close, low <= open/close, high >= low),
gaps.
"""

from __future__ import annotations

import pandas as pd


def validate_ohlcv(df: pd.DataFrame, drop_invalid: bool = True) -> tuple[pd.DataFrame, dict]:
    report: dict[str, object] = {"rows_in": len(df)}
    issues = {
        "unsorted": int((df.index.to_series().diff().dt.total_seconds() < 0).sum()),
        "duplicate_ts": int(df.index.duplicated().sum()),
        "high_below_body": int((df["high"] < df[["open", "close"]].max(axis=1)).sum()),
        "low_above_body": int((df["low"] > df[["open", "close"]].min(axis=1)).sum()),
        "high_below_low": int((df["high"] < df["low"]).sum()),
        "nonpositive": int((df[["open", "high", "low", "close"]] <= 0).any(axis=1).sum()),
    }
    report["issues"] = issues
    clean = df[~df.index.duplicated(keep="last")].sort_index()
    valid = (
        (clean["high"] >= clean[["open", "close"]].max(axis=1))
        & (clean["low"] <= clean[["open", "close"]].min(axis=1))
        & (clean["high"] >= clean["low"])
        & (clean[["open", "high", "low", "close"]] > 0).all(axis=1)
    )
    report["rows_dropped"] = int((~valid).sum()) if drop_invalid else 0
    report["rows_out"] = int(valid.sum()) if drop_invalid else len(clean)
    return (clean[valid] if drop_invalid else clean), report


def gap_report(df: pd.DataFrame, freq: str = "1D") -> list:
    """List gaps (missing calendar candles) longer than 1 period."""
    if len(df) < 2:
        return []
    idx = pd.DatetimeIndex(df.index)
    full = pd.date_range(idx[0], idx[-1], freq=freq)
    return [str(d.date()) for d in full.difference(idx.normalize())[:50]]
