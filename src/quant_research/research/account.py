"""$5,000 trading-account simulator with ATR stops and gold-like costs.

Signals: iterable of (entry_idx, direction, atr) sorted by entry_idx.
Entry at the signal bar's close (mid) ± half-cost; SL/TP at ±sl_atr/tp_atr
times ATR from the entry mid; 48-bar observation window; same-candle SL+TP
resolved conservatively (stop first); unresolved trades exit at window end.
No simultaneous positions (overlapping signals are skipped and counted).
Risk = fixed fraction of current balance; leverage-capped; min size enforced.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

START_CAPITAL = 5000.0
HORIZON = 48
HALF_COST = 0.30          # per oz per side (spread+slippage) -> $0.60 round trip
LEV_CAP = 10.0
MIN_UNITS = 0.1


def run_account(signals, h1: pd.DataFrame, risk: float = 0.01,
                sl_atr: float = 1.0, tp_atr: float = 1.0,
                half_cost: float = HALF_COST, start: float = START_CAPITAL,
                horizon: int = HORIZON, lev_cap: float = LEV_CAP,
                min_units: float = MIN_UNITS):
    c = h1["close"].to_numpy()
    h = h1["high"].to_numpy()
    l = h1["low"].to_numpy()
    n = len(c)
    bal = start
    pos_until = -1
    trades: list[dict] = []
    marks: list[tuple[int, float]] = [(0, start)]
    skipped = 0

    for entry_idx, d, a in signals:
        i = int(entry_idx)
        if i <= pos_until or i + 1 >= n or np.isnan(a) or a <= 0:
            skipped += 1
            continue
        risk_usd = bal * risk
        stop = sl_atr * a
        units = risk_usd / stop
        cap = lev_cap * bal / c[i]
        if units > cap:
            units = cap
        if units < min_units:
            skipped += 1
            continue
        em = c[i]
        ee = em + d * half_cost
        sl = em - d * stop
        tp = em + d * tp_atr * a
        outcome, xb, xm, mfe, mae = None, None, None, -np.inf, np.inf
        for j in range(i + 1, min(i + horizon + 1, n)):
            hit_sl = (l[j] <= sl) if d > 0 else (h[j] >= sl)
            hit_tp = (h[j] >= tp) if d > 0 else (l[j] <= tp)
            mfe = max(mfe, d * (h[j] - em) if d > 0 else d * (em - l[j]))
            mae = min(mae, d * (l[j] - em) if d > 0 else d * (em - h[j]))
            if hit_sl and hit_tp:      # ambiguous candle -> conservative
                outcome, xb, xm = "loss", j, sl
                break
            if hit_sl:
                outcome, xb, xm = "loss", j, sl
                break
            if hit_tp:
                outcome, xb, xm = "win", j, tp
                break
        if outcome is None:
            xb = min(i + horizon, n - 1)
            xm = c[xb]
            outcome = "unresolved"
        xe = xm - d * half_cost
        pnl = units * d * (xe - ee)
        r = pnl / risk_usd if risk_usd > 0 else 0.0
        seg_h = h[i + 1: xb + 1]
        seg_l = l[i + 1: xb + 1]
        if d > 0 and len(seg_h):
            best = bal + units * (seg_h.max() - em)
            worst = bal + units * (seg_l.min() - em)
        elif d < 0 and len(seg_l):
            best = bal + units * (em - seg_l.min())
            worst = bal + units * (em - seg_h.max())
        else:
            best = worst = bal
        trades.append({
            "entry_idx": i, "dir": d, "entry": round(float(em), 4),
            "units": round(float(units), 4), "outcome": outcome,
            "exit_idx": xb, "pnl": round(float(pnl), 2), "r": round(float(r), 4),
            "mfe_r": round(float(mfe / stop), 3), "mae_r": round(float(mae / stop), 3),
            "bars_held": xb - i, "bal_after": 0.0,
        })
        bal += pnl
        trades[-1]["bal_after"] = round(bal, 2)
        pos_until = xb
        marks.append((xb, worst))
        marks.append((xb, best))
        marks.append((xb, bal))

    metrics = _metrics(trades, marks, n, start)
    metrics["skipped_signals"] = skipped
    return trades, metrics


def _metrics(trades, marks, n_bars, start):
    if not trades:
        return {"n_trades": 0, "final_balance": start, "max_drawdown_pct": 0.0}
    r = np.array([t["r"] for t in trades])
    pnl = np.array([t["pnl"] for t in trades])
    wins = pnl[pnl > 0]
    losses = pnl[pnl < 0]
    bars = np.array([m[0] for m in marks])
    eqs = np.array([m[1] for m in marks])
    order = np.argsort(bars, kind="stable")
    eqs = eqs[order]
    peak = np.maximum.accumulate(eqs)
    max_dd = float((eqs / peak - 1.0).min()) if len(eqs) else 0.0
    streak = max_streak_loss = max_streak_win = 0
    for t in trades:
        if t["pnl"] < 0:
            streak = streak - 1 if streak < 0 else -1
            max_streak_loss = min(max_streak_loss, streak)
        elif t["pnl"] > 0:
            streak = streak + 1 if streak > 0 else 1
            max_streak_win = max(max_streak_win, streak)
    years = n_bars / 6003.0
    tpy = len(trades) / years if years > 0 else 0
    sharpe = float(r.mean() / r.std() * np.sqrt(tpy)) if len(r) > 2 and r.std() > 0 else np.nan
    downside = r[r < 0]
    sortino = float(r.mean() / downside.std() * np.sqrt(tpy)) if len(downside) > 2 and downside.std() > 0 else np.nan
    n_unres = int((np.array([t["outcome"] for t in trades]) == "unresolved").sum())
    return {
        "n_trades": len(trades),
        "win_rate": float((pnl > 0).mean()),
        "loss_rate": float((pnl < 0).mean()),
        "unresolved_rate": n_unres / len(trades),
        "expectancy_r": float(r.mean()),
        "std_r": float(r.std()),
        "profit_factor": float(wins.sum() / abs(losses.sum())) if len(losses) and losses.sum() != 0 else np.inf,
        "final_balance": float(trades[-1]["bal_after"]),
        "total_return_pct": float(trades[-1]["bal_after"] / start - 1.0),
        "max_drawdown_pct": max_dd,
        "sharpe_trade_ann": sharpe,
        "sortino_trade_ann": sortino,
        "avg_mfe_r": float(np.mean([t["mfe_r"] for t in trades])),
        "avg_mae_r": float(np.mean([t["mae_r"] for t in trades])),
        "avg_bars_held": float(np.mean([t["bars_held"] for t in trades])),
        "max_consec_losses": abs(max_streak_loss),
        "max_consec_wins": max_streak_win,
        "exposure_pct": float(sum(t["bars_held"] for t in trades) / n_bars),
    }
