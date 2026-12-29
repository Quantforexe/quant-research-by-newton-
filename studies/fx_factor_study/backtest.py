"""Vectorized daily backtesting with proportional transaction costs.

Alignment (no lookahead):
    sig_t  = position decided at close of day t (function of data <= t)
    r_t    = simple close-to-close return of day t
    gross strategy return on day t+1:  sig_t * r_{t+1}
    cost charged on day t+1:           cost_rate * |sig_t - sig_{t-1}|
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def backtest(returns: pd.Series, signal: pd.Series, cost_bps: float = 1.0) -> dict[str, pd.Series]:
    """Net daily strategy returns and realized turnover.

    `signal` is the desired position decided at each close (unitless, e.g. +1/-1).
    Returns dict with 'returns' (net) and 'turnover' (daily traded fraction).
    """
    sig = signal.reindex(returns.index).fillna(0.0)
    gross = (sig.shift(1) * returns).fillna(0.0)
    turnover = sig.diff().abs().fillna(0.0)
    cost = (cost_bps / 1e4) * turnover.shift(1).fillna(0.0)
    net = gross - cost
    return {"returns": net.rename("returns"), "turnover": turnover.rename("turnover")}


def vol_target(returns: pd.Series, target_ann: float = 0.10, window: int = 60,
               max_leverage: float = 3.0) -> pd.Series:
    """Scale returns to `target_ann` realized vol using only past information."""
    vol = returns.ewm(span=window, min_periods=20).std() * np.sqrt(252.0)
    lev = (target_ann / vol).clip(upper=max_leverage).clip(lower=0.0)
    return (lev.shift(1) * returns).fillna(0.0)
