"""Swing detection tests on synthetic candles."""

import pandas as pd

from quant_research.market_structure.swings import detect_swings


def test_swing_high_confirmed_after_k_bars():
    highs = [10, 10.5, 11.2, 10.8, 10.4, 10.0, 9.8]
    lows = [9.5] * len(highs)
    idx = pd.date_range("2026-01-01", periods=len(highs))
    df = pd.DataFrame({"open": highs, "high": highs, "low": lows, "close": lows}, index=idx)
    # make OHLC valid: open/close inside [low, high]
    df["open"] = [ (h + l) / 2 for h, l in zip(df["high"], df["low"])]
    df["close"] = df["open"]
    swings = detect_swings(df, k=2)
    highs_found = [s for s in swings if s.kind == "high"]
    assert len(highs_found) == 1
    s = highs_found[0]
    assert s.index == idx[2]                    # the peak
    assert s.confirmed_at == idx[4]              # 2 bars later — causal
    assert s.price == 11.2


def test_no_swing_when_flat_ties():
    prices = [10.0] * 8
    idx = pd.date_range("2026-01-01", periods=8)
    df = pd.DataFrame({"open": prices, "high": prices, "low": prices, "close": prices}, index=idx)
    # ties broken toward earlier bar: strict on the right prevents flat-tie swings
    assert detect_swings(df, k=2) == []


def test_multiple_swings_ordered_by_confirmation():
    highs = [10, 11, 12.5, 11, 11.2, 13.0, 12, 11.5, 11]
    lows = [9.5, 9.2, 9.4, 9.0, 8.5, 9.3, 9.6, 9.5, 9.4]
    idx = pd.date_range("2026-01-01", periods=len(highs))
    df = pd.DataFrame({"high": highs, "low": lows}, index=idx)
    df["open"] = df["close"] = (df["high"] + df["low"]) / 2
    swings = detect_swings(df, k=2)
    kinds = [s.kind for s in swings]
    # peaks at bars 2 and 5 (both confirmable with 2 bars each side)
    assert kinds.count("high") == 2
    assert kinds.count("low") == 1
    assert [s.confirmed_at for s in swings] == sorted(s.confirmed_at for s in swings)
