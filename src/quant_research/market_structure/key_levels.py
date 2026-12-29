"""HTF key-level generation (causal).

Levels are derived from *completed* higher periods: a prior-week high only
exists once that week has closed. `active_from` enforces this — a level can
never be used by a detector on a bar before it was knowable.
"""

from __future__ import annotations

import pandas as pd

RESAMPLE = {
    "prior_day": "1D",
    "prior_week": "1W",
    "prior_month": "1MS",
}

AGG = {
    "prior_day_high": ("prior_day", "high", "max"),
    "prior_day_low": ("prior_day", "low", "min"),
    "prior_day_open": ("prior_day", "open", "first"),
    "prior_week_high": ("prior_week", "high", "max"),
    "prior_week_low": ("prior_week", "low", "min"),
    "prior_month_high": ("prior_month", "high", "max"),
    "prior_month_low": ("prior_month", "low", "min"),
}


def build_htf_levels(df: pd.DataFrame, level_types: list[str]) -> pd.DataFrame:
    """Return DataFrame [level_type, price, active_from] for the given LTF frame.

    `df` must have open/high/low/close and a DatetimeIndex. For intraday frames,
    prior-day levels use the full aggregated day (UTC dates).

    Activation (causal, conservative — never earlier than knowable):
      prior_day   label + 1 day        (knowable at that day's close)
      prior_week  label (= Sunday END of the period, pandas W-SUN 'right' label)
      prior_month label + 1 month      (knowable at month end)
    """
    rows: list[dict] = []
    needed_periods = {AGG[lt][0] for lt in level_types}
    frames: dict[str, pd.DataFrame] = {}
    for period, rule in RESAMPLE.items():
        if period not in needed_periods:
            continue
        agg = df.resample(rule).agg({"open": "first", "high": "max", "low": "min", "close": "last"})
        agg = agg.dropna()
        if period == "prior_day":
            agg["active_from"] = agg.index + pd.Timedelta(days=1)
        elif period == "prior_week":
            agg["active_from"] = agg.index                  # W-SUN labels are period ENDs
        else:
            agg["active_from"] = agg.index + pd.offsets.MonthBegin(1)
        frames[period] = agg
    for lt in level_types:
        period, field, how = AGG[lt]
        agg = frames[period]
        for ts, row in agg.iterrows():
            rows.append({
                "level_type": lt,
                "price": float(row[field]),
                "active_from": row["active_from"],
            })
    return pd.DataFrame(rows).sort_values("active_from").reset_index(drop=True)


def active_levels_at(levels: pd.DataFrame, ts: pd.Timestamp) -> pd.DataFrame:
    """Levels knowable at bar timestamp ts (active_from <= ts)."""
    return levels[levels["active_from"] <= ts]
