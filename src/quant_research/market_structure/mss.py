"""Market Structure Shift detection.

A bearish MSS occurs when price breaks below a confirmed swing low; bullish MSS
breaks above a confirmed swing high. Modes (A-3 in the spec):
- 'close': candle CLOSE beyond the reference (strictest)
- 'wick':  wick beyond the reference (loosest)
'displacement' (break + momentum) is deferred to a later phase.
"""

from __future__ import annotations

import pandas as pd

from .swings import Swing


def mss_break(
    df: pd.DataFrame,
    reference: Swing,
    direction: str,          # 'bearish' breaks below a swing low; 'bullish' above a swing high
    mode: str = "close",
    start_pos: int = 0,
) -> tuple[int, float] | None:
    """First bar position >= start_pos (and after reference confirmation) where
    the break happens. Returns (position, break_price) or None.

    Uses only bars after the swing was confirmed (no look-ahead).
    """
    from_conf = max(start_pos, 0)
    if direction == "bearish":
        ref = reference.price
        for i in range(from_conf, len(df)):
            ts = df.index[i]
            if ts <= reference.confirmed_at:
                continue
            if mode == "close" and df["close"].iat[i] < ref:
                return i, float(df["close"].iat[i])
            if mode == "wick" and df["low"].iat[i] < ref:
                return i, float(df["low"].iat[i])
    elif direction == "bullish":
        ref = reference.price
        for i in range(from_conf, len(df)):
            ts = df.index[i]
            if ts <= reference.confirmed_at:
                continue
            if mode == "close" and df["close"].iat[i] > ref:
                return i, float(df["close"].iat[i])
            if mode == "wick" and df["high"].iat[i] > ref:
                return i, float(df["high"].iat[i])
    else:
        raise ValueError(f"unknown direction {direction}")
    return None
