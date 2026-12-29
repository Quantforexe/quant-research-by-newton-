"""Performance and significance statistics for daily return series."""

from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 252.0


def perf_stats(returns: pd.Series, label: str = "") -> dict[str, float]:
    r = returns.dropna()
    if len(r) < 20:
        return {}
    ann_ret = (1.0 + r).prod() ** (TRADING_DAYS / len(r)) - 1.0
    ann_vol = r.std() * np.sqrt(TRADING_DAYS)
    sharpe = ann_ret / ann_vol if ann_vol > 0 else np.nan
    downside = r[r < 0].std() * np.sqrt(TRADING_DAYS)
    sortino = ann_ret / downside if downside and downside > 0 else np.nan
    wealth = (1.0 + r).cumprod()
    running_max = wealth.cummax()
    max_dd = float((wealth / running_max - 1.0).min())
    calmar = ann_ret / abs(max_dd) if max_dd < 0 else np.nan
    hit = float((r > 0).mean())
    n_years = len(r) / TRADING_DAYS
    t_stat = sharpe * np.sqrt(n_years)  # Lo (2002) iid approximation
    return {
        "label": label,
        "start": str(r.index[0].date()),
        "end": str(r.index[-1].date()),
        "years": round(n_years, 1),
        "CAGR": ann_ret,
        "ann_vol": ann_vol,
        "sharpe": sharpe,
        "sortino": sortino,
        "max_dd": max_dd,
        "calmar": calmar,
        "hit_rate_daily": hit,
        "t_stat": t_stat,
    }


def per_year(returns: pd.Series) -> pd.Series:
    r = returns.dropna()
    return (1.0 + r).groupby(r.index.year).prod() - 1.0


def summary_frame(named_returns: dict[str, pd.Series]) -> pd.DataFrame:
    stats = [perf_stats(r, k) for k, r in named_returns.items() if len(r.dropna()) > 0]
    df = pd.DataFrame(stats).set_index("label")
    pct_cols = ["CAGR", "ann_vol", "max_dd", "hit_rate_daily"]
    for c in pct_cols:
        if c in df:
            df[c] = (df[c] * 100).round(2)
    for c in ["sharpe", "sortino", "calmar", "t_stat", "years"]:
        if c in df:
            df[c] = df[c].round(2)
    return df
