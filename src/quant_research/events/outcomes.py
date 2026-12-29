"""Outcome engine — the ONLY component allowed to read forward.

For events with a terminal research status (rejected / invalidated), measures
what the market did afterwards: MFE/MAE in ATR multiples, time to each, and a
first-touch classification (A-7 thresholds, configurable).

reversed    : favourable move >= reversal_mfe_atr before adverse >= continuation_mae_atr
continued   : adverse threshold reached first (the setup failed)
indecisive  : neither threshold hit within horizon
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def evaluate_outcomes(events: list, df: pd.DataFrame, horizon_bars: int = 20,
                      reversal_mfe_atr: float = 1.0, continuation_mae_atr: float = 1.0,
                      atr_period: int = 14) -> list[dict]:
    from ..models.qml.detector import atr_series

    atr = atr_series(df, atr_period)
    results = []
    for ev in events:
        if ev.status not in ("rejected", "invalidated"):
            continue
        anchor_name = ev.rejection_time or ev.invalidation_time
        anchor = pd.Timestamp(anchor_name)
        if anchor not in df.index:
            continue
        v = df.index.get_loc(anchor)
        entry = df["close"].iat[v]
        window = df.iloc[v + 1 : v + 1 + horizon_bars]
        if window.empty:
            continue
        if ev.direction == "bearish":
            mfe_series = (entry - window["low"]) / atr.iloc[v]
            mae_series = (window["high"] - entry) / atr.iloc[v]
        else:
            mfe_series = (window["high"] - entry) / atr.iloc[v]
            mae_series = (entry - window["low"]) / atr.iloc[v]
        mfe, mae = float(mfe_series.max()), float(mae_series.max())
        t_mfe = int(mfe_series.values.argmax()) + 1
        t_mae = int(mae_series.values.argmax()) + 1
        hit_rev = np.where(mfe_series >= reversal_mfe_atr)[0]
        hit_con = np.where(mae_series >= continuation_mae_atr)[0]
        first_rev = hit_rev[0] + 1 if len(hit_rev) else None
        first_con = hit_con[0] + 1 if len(hit_con) else None
        if first_rev is not None and (first_con is None or first_rev <= first_con):
            classification = "reversed"
        elif first_con is not None:
            classification = "continued"
        else:
            classification = "indecisive"
        results.append({
            "event_id": ev.event_id, "instrument": ev.instrument, "direction": ev.direction,
            "status": ev.status, "level_type": ev.htf_level_type,
            "mfe_atr": round(mfe, 2), "mae_atr": round(mae, 2),
            "bars_to_mfe": t_mfe, "bars_to_mae": t_mae,
            "classification": classification,
        })
    return results
