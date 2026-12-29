"""Trading signals: time-series momentum and z-score mean reversion.

Convention: every signal returned here is the *desired position decided at the
close of day t*, to be held over day t+1. The backtester applies the lag, so
nothing in this module may look ahead.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def momentum_position(closes: pd.Series, lookback: int, skip: int = 0) -> pd.Series:
    """Sign of the past `lookback`-day return (time-series momentum).

    `skip` excludes the most recent `skip` days from the signal window
    (the standard "skip-month" construction that avoids the short-term
    reversal effect contaminating the momentum signal).
    """
    past_ret = closes.shift(skip) / closes.shift(skip + lookback) - 1.0
    return np.sign(past_ret)


def zscore_reversal_position(
    closes: pd.Series,
    window: int = 20,
    entry: float = 2.0,
    exit: float = 0.5,
) -> pd.Series:
    """Fade price dislocations: short above +entry z, long below -entry z.

    z_t = (close_t - SMA_t) / rolling std of close over `window` days.
    Positions persist until |z| crosses back inside `exit` (hysteresis).
    """
    sma = closes.rolling(window).mean()
    std = closes.rolling(window).std()
    z = (closes - sma) / std

    pos = np.zeros(len(closes), dtype="float64")
    zv = z.to_numpy()
    current = 0.0
    for i in range(len(closes)):
        if np.isnan(zv[i]):
            pos[i] = 0.0
            continue
        if current == 0.0:
            if zv[i] >= entry:
                current = -1.0
            elif zv[i] <= -entry:
                current = 1.0
        elif current == -1.0 and zv[i] <= exit:
            current = 0.0
        elif current == 1.0 and zv[i] >= -exit:
            current = 0.0
        pos[i] = current
    return pd.Series(pos, index=closes.index, name=f"zrev_{window}")
