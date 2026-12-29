"""MSS break tests: close-mode vs wick-mode."""

import pandas as pd

from quant_research.market_structure.swings import detect_swings


def frame(closes, lows=None, highs=None):
    idx = pd.date_range("2026-01-01", periods=len(closes))
    df = pd.DataFrame({"close": closes}, index=idx)
    df["open"] = df["close"].shift(1).fillna(df["close"])
    df["high"] = highs if highs else df[["open", "close"]].max(axis=1) + 0.2
    df["low"] = lows if lows else df[["open", "close"]].min(axis=1) - 0.2
    return df


def test_close_mode_requires_close_below():
    from quant_research.market_structure.mss import mss_break
    # swing low 99.3 at bar 2 (confirmable), wick below it at bar 5, close stays above
    df = frame([100, 100.2, 99.5, 100.1, 100.0, 99.6],
               lows=[99.8, 99.6, 99.3, 99.9, 99.7, 99.2])
    swings = detect_swings(df, k=2)
    ref = [s for s in swings if s.kind == "low" and abs(s.price - 99.3) < 0.05][0]
    close_break = mss_break(df, ref, "bearish", mode="close")
    wick_break = mss_break(df, ref, "bearish", mode="wick")
    assert close_break is None        # no close below 99.3
    assert wick_break is not None     # bar-5 wick dips below


def test_wick_vs_close_position():
    from quant_research.market_structure.mss import mss_break
    # wick dips below the reference at bar 5; close crosses only at bar 6
    df = frame([100, 100.2, 99.5, 100.1, 100.0, 99.6, 99.0],
               lows=[99.8, 99.6, 99.3, 99.9, 99.7, 99.2, 98.9])
    swings = detect_swings(df, k=2)
    ref = [s for s in swings if s.kind == "low" and abs(s.price - 99.3) < 0.05][0]
    close_break = mss_break(df, ref, "bearish", mode="close")
    wick_break = mss_break(df, ref, "bearish", mode="wick")
    assert close_break is not None
    assert wick_break is not None
    assert wick_break[0] < close_break[0]          # wick strictly earlier here
