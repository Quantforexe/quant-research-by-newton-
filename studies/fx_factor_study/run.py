"""End-to-end research run: FX time-series momentum vs short-term reversal.

Usage:  python run.py [--refresh]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from backtest import backtest, vol_target  # noqa: E402
from data import PAIRS, load_prices  # noqa: E402
from metrics import per_year, summary_frame  # noqa: E402
from plots import (  # noqa: E402
    plot_dow,
    plot_drawdown,
    plot_equity,
    plot_rolling_sharpe,
    plot_sharpe_by_lookback,
)
from signals import momentum_position, zscore_reversal_position  # noqa: E402

TABLE_DIR = ROOT / "results" / "tables"

FETCH_START = "2006-06-01"   # warm-up for the 252-day lookback
SAMPLE_START = "2007-01-01" # common evaluation window for every strategy
END = "2026-12-30"
COST_BPS = 1.0
LOOKBACKS = [1, 2, 3, 5, 10, 21, 42, 63, 126, 252]
CORE = 63                 # headline horizon, fixed ex ante (standard 3-month TSMOM)
ENSEMBLE_LOOKBACKS = [21, 63, 126, 252]


def portfolio_from_signals(closes: pd.DataFrame, signals: dict[str, pd.Series],
                           cost_bps: float) -> pd.Series:
    """Equal-weight average of per-pair strategy net returns."""
    rets = closes.pct_change()
    per_pair = []
    for pair in closes.columns:
        bt = backtest(rets[pair], signals[pair], cost_bps=cost_bps)
        per_pair.append(bt["returns"])
    strat = pd.DataFrame(per_pair).T
    return strat.mean(axis=1)


def main(refresh: bool = False) -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    closes_all = load_prices(FETCH_START, END, refresh=refresh)
    closes = closes_all[closes_all.index >= SAMPLE_START].ffill(limit=5)
    closes = closes[closes.index.weekday < 5]  # drop any weekend-dated rows
    rets = closes.pct_change(fill_method=None)
    n_years = (closes.index[-1] - closes.index[0]).days / 365.25
    print(f"[run] sample {closes.index[0].date()} -> {closes.index[-1].date()} "
          f"({n_years:.1f}y), {len(closes)} days, {len(closes.columns)} pairs: "
          f"{list(closes.columns)}")

    # --- 1) Lookback sweep (reversal at short end, momentum at long end) -------
    sweep_specs = [(lb, 0) for lb in LOOKBACKS] + [(126, 21), (252, 21)]
    rows = []
    for lb, skip in sweep_specs:
        tag = f"{lb}d" + (f" skip {skip}d" if skip else "")
        sig = {p: momentum_position(closes_all[p], lb, skip).reindex(closes.index)
               for p in closes.columns}
        net = portfolio_from_signals(closes, sig, COST_BPS)
        gross = portfolio_from_signals(closes, sig, 0.0)
        stats = summary_frame({tag: net}).iloc[0]
        # annualized turnover: average daily |d position| across the portfolio
        turn = np.mean([
            momentum_position(closes_all[p], lb, skip).reindex(closes.index).diff().abs().mean()
            for p in closes.columns
        ]) * 252
        rows.append({
            "lookback": tag, "sharpe_net": stats["sharpe"], "sharpe_gross":
            summary_frame({tag: gross}).iloc[0]["sharpe"],
            "CAGR": stats["CAGR"], "ann_vol": stats["ann_vol"], "max_dd": stats["max_dd"],
            "t_stat": stats["t_stat"], "ann_turnover": round(turn, 1),
        })
    sweep = pd.DataFrame(rows)
    sweep.to_csv(TABLE_DIR / "lookback_sweep.csv", index=False)
    print("\n[lookback sweep] (net of 1bp costs, 7-pair equal weight)")
    print(sweep.to_string(index=False))

    # --- 2) Core strategies ----------------------------------------------------
    tsmom_sig = {p: momentum_position(closes_all[p], CORE).reindex(closes.index) for p in closes.columns}
    tsmom = portfolio_from_signals(closes, tsmom_sig, COST_BPS)

    ens_sig = {
        p: pd.concat([momentum_position(closes_all[p], lb) for lb in ENSEMBLE_LOOKBACKS], axis=1)
        .mean(axis=1).reindex(closes.index)
        for p in closes.columns
    }
    ensemble = portfolio_from_signals(closes, ens_sig, COST_BPS)

    zrev_sig = {p: zscore_reversal_position(closes_all[p]).reindex(closes.index) for p in closes.columns}
    zrev = portfolio_from_signals(closes, zrev_sig, COST_BPS)

    basket = rets.mean(axis=1)  # buy-and-hold equal weight (short-USD bias)

    strategies = {
        "EW basket (buy&hold)": basket,
        f"TSMOM {CORE}d": tsmom,
        f"TSMOM {CORE}d vol-targeted": vol_target(tsmom, 0.10),
        "TSMOM ensemble (21/63/126/252)": ensemble,
        "Z-score reversal (20d, +/-2z)": zrev,
    }
    summary = summary_frame(strategies)
    summary.to_csv(TABLE_DIR / "perf_summary.csv")

    per_year_df = pd.DataFrame({k: per_year(r) for k, r in strategies.items()})
    per_year_df.to_csv(TABLE_DIR / "per_year.csv")

    # --- 3) Per-pair attribution of the core strategy --------------------------
    pair_rows = []
    for p in closes.columns:
        s = backtest(rets[p], tsmom_sig[p], COST_BPS)["returns"]
        st = summary_frame({p: s, f"{p} B&H": rets[p]})
        pair_rows.append({
            "pair": p,
            "sharpe_tsmom": st.loc[p, "sharpe"], "CAGR_tsmom": st.loc[p, "CAGR"],
            "max_dd_tsmom": st.loc[p, "max_dd"],
            "sharpe_buyhold": st.loc[f"{p} B&H", "sharpe"], "CAGR_buyhold": st.loc[f"{p} B&H", "CAGR"],
        })
    pd.DataFrame(pair_rows).to_csv(TABLE_DIR / "per_pair_core.csv", index=False)

    # --- 3.5) Reversal breadth: next-day return conditioned on prior direction --
    rows = []
    for p in closes.columns:
        x = rets[p].dropna()
        after_up = x[x.shift(1) > 0]
        after_dn = x[x.shift(1) < 0]
        spread = after_up.mean() - after_dn.mean()
        se = np.sqrt(after_up.var() / len(after_up) + after_dn.var() / len(after_dn))
        rows.append({
            "pair": p,
            "after_up_bps": after_up.mean() * 1e4,
            "after_down_bps": after_dn.mean() * 1e4,
            "spread_bps": spread * 1e4,
            "t_stat": spread / se,
        })
    reversal_breadth = pd.DataFrame(rows)
    reversal_breadth.to_csv(TABLE_DIR / "reversal_breadth.csv", index=False)
    print("\n[reversal breadth] next-day bps after up-day vs down-day")
    print(reversal_breadth.round(2).to_string(index=False))

    # --- 3.6) Split-sample stability --------------------------------------------
    mid = pd.Timestamp("2016-12-31")
    sub_rows = {}
    for name, r in strategies.items():
        for half, sl in [("2007-2016", r[r.index <= mid]), ("2017-2026", r[r.index > mid])]:
            st = summary_frame({name: sl}).iloc[0]
            sub_rows.setdefault(name, {})[f"sharpe_{half[:4]}s"] = st["sharpe"]
    subperiods = pd.DataFrame(sub_rows).T
    subperiods.to_csv(TABLE_DIR / "subperiods.csv")
    print("\n[sub-period Sharpe]")
    print(subperiods.round(2).to_string())

    # --- 4) Transaction-cost sensitivity ---------------------------------------
    rows = []
    for cb in [0.0, 0.5, 1.0, 2.0, 3.0]:
        rows.append({
            "cost_bps": cb,
            "sharpe_tsmom63": summary_frame({"x": portfolio_from_signals(closes, tsmom_sig, cb)}).iloc[0]["sharpe"],
            "sharpe_ensemble": summary_frame({"x": portfolio_from_signals(closes, ens_sig, cb)}).iloc[0]["sharpe"],
            "sharpe_zrev": summary_frame({"x": portfolio_from_signals(closes, zrev_sig, cb)}).iloc[0]["sharpe"],
        })
    pd.DataFrame(rows).to_csv(TABLE_DIR / "cost_sensitivity.csv", index=False)

    # --- 5) Day-of-week seasonality --------------------------------------------
    basket = basket[basket.index.weekday < 5]
    weekday_mean = basket.groupby(basket.index.weekday).mean()
    weekday_std = basket.groupby(basket.index.weekday).std()
    weekday_n = basket.groupby(basket.index.weekday).count()
    tstats = weekday_mean / (weekday_std / np.sqrt(weekday_n))
    dow = pd.DataFrame(
        [weekday_mean.values, tstats.values],
        columns=["Mon", "Tue", "Wed", "Thu", "Fri"],
        index=["mean_bps", "t_stat"],
    )
    dow.to_csv(TABLE_DIR / "day_of_week.csv")

    # --- 6) Figures -------------------------------------------------------------
    plot_equity(
        {k: v for k, v in strategies.items() if "vol-targeted" not in k},
        "FX strategies, net of 1bp costs (G10 majors, 2007-2026)",
        "equity_curves",
    )
    plot_sharpe_by_lookback(sweep, n_years)
    plot_drawdown(
        {"EW basket": basket, f"TSMOM {CORE}d": tsmom, "Ensemble": ensemble},
        "Drawdowns, net of costs", "drawdowns",
    )
    plot_rolling_sharpe({f"TSMOM {CORE}d": tsmom, "Ensemble": ensemble, "Z-reversal": zrev})
    plot_dow(dow)

    print("\n[perf summary]")
    print(summary.to_string())
    print("\n[per year]")
    print((per_year_df * 100).round(1).to_string())
    print("\n[cost sensitivity]")
    print(pd.read_csv(TABLE_DIR / "cost_sensitivity.csv").to_string(index=False))
    print("\n[day of week] mean bps:", (dow.loc["mean_bps"] * 1e4).round(1).to_dict())
    print("[day of week] t-stat:", dow.loc["t_stat"].round(2).to_dict())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh", action="store_true", help="re-download price data")
    args = parser.parse_args()
    main(refresh=args.refresh)
