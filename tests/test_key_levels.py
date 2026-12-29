"""HTF key-level causality tests: prior-week levels activate only after week close."""

import pandas as pd

from quant_research.market_structure.key_levels import active_levels_at, build_htf_levels


def daily_frame():
    # 10 business days across two calendar weeks (2026-01-01 is a Thursday)
    idx = pd.date_range("2026-01-01", periods=10, freq="1B")
    close = [101, 102, 100, 101, 100, 104, 105, 103, 104, 103]
    df = pd.DataFrame({"open": close, "close": close}, index=idx)
    df["high"] = df["close"] + 0.5
    df["low"] = df["close"] - 0.5
    return df


def test_prior_week_high_not_active_midweek():
    df = daily_frame()
    levels = build_htf_levels(df, ["prior_week_high"])
    mid_week1 = pd.Timestamp("2026-01-02")       # Friday of week 1, week not closed
    assert active_levels_at(levels, mid_week1).empty


def test_prior_week_high_active_next_week():
    df = daily_frame()
    levels = build_htf_levels(df, ["prior_week_high"])
    next_week = pd.Timestamp("2026-01-06")      # Tuesday of week 2
    active = active_levels_at(levels, next_week)
    assert len(active) == 1
    assert active.iloc[0]["price"] == 102.5      # week-1 max high


def test_levels_sorted_and_typed():
    df = daily_frame()
    levels = build_htf_levels(df, ["prior_week_high", "prior_week_low"])
    assert set(levels["level_type"]) == {"prior_week_high", "prior_week_low"}
    assert levels["active_from"].is_monotonic_increasing
