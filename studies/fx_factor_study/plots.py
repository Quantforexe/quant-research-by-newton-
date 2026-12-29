"""Plot helpers for the FX momentum/reversal study (SVG for repo + PNG for preview)."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

FIG_DIR = Path(__file__).resolve().parents[1] / "results" / "figures"

BLUE, RED, GREEN, GREY, ORANGE = "#1f5fa8", "#c0392b", "#1e8449", "#7f8c8d", "#d68910"

STYLE = {
    "figure.facecolor": "white",
    "axes.grid": True,
    "grid.color": "#e6e6e6",
    "grid.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
}


def save_fig(fig: plt.Figure, name: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{name}.svg", bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{name}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def wealth(returns: pd.Series) -> pd.Series:
    return (1.0 + returns.fillna(0.0)).cumprod()


def plot_equity(named: dict[str, pd.Series], title: str, name: str,
                log: bool = True) -> None:
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(9, 5))
        colors = [GREY, BLUE, GREEN, ORANGE, RED]
        for (label, r), c in zip(named.items(), colors):
            ax.plot(wealth(r), label=label, color=c, lw=1.4)
        ax.set_title(title)
        ax.set_ylabel("Wealth index (start = 1)")
        if log:
            ax.set_yscale("log")
        ax.legend(frameon=False, fontsize=9)
        save_fig(fig, name)


def plot_sharpe_by_lookback(df: pd.DataFrame, years: float, name: str = "sharpe_by_lookback") -> None:
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(9, 5))
        x = df["lookback"].astype(str)
        ax.bar(x, df["sharpe_net"], color=[BLUE if s > 0 else RED for s in df["sharpe_net"]])
        thr = 1.96 / np.sqrt(years)
        ax.axhline(thr, color=GREEN, ls="--", lw=1.2, label=f"95% significance (|Sharpe| {thr:.2f})")
        ax.axhline(-thr, color=GREEN, ls="--", lw=1.2)
        ax.axhline(0, color="black", lw=0.8)
        ax.set_xlabel("Lookback (trading days)")
        ax.set_ylabel("Net annualized Sharpe (7-pair equal weight)")
        ax.set_title("Time-series momentum Sharpe by lookback, net of 1bp costs")
        ax.legend(frameon=False, fontsize=9)
        save_fig(fig, name)


def plot_drawdown(named: dict[str, pd.Series], title: str, name: str) -> None:
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(9, 4.2))
        for (label, r), c in zip(named.items(), [GREY, BLUE, GREEN, ORANGE, RED]):
            w = wealth(r)
            dd = w / w.cummax() - 1.0
            ax.plot(dd * 100, label=label, color=c, lw=1.2)
        ax.set_title(title)
        ax.set_ylabel("Drawdown (%)")
        ax.legend(frameon=False, fontsize=9, loc="lower left")
        save_fig(fig, name)


def plot_rolling_sharpe(named: dict[str, pd.Series], window: int = 756,
                        name: str = "rolling_sharpe") -> None:
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(9, 4.2))
        for (label, r), c in zip(named.items(), [BLUE, GREEN, ORANGE]):
            roll = r.rolling(window).mean() / r.rolling(window).std() * np.sqrt(252.0)
            ax.plot(roll, label=f"{label} (3y rolling)", color=c, lw=1.3)
        ax.axhline(0, color="black", lw=0.8)
        ax.set_ylabel("Rolling annualized Sharpe")
        ax.set_title("Strategy robustness: 3-year rolling Sharpe")
        ax.legend(frameon=False, fontsize=9)
        save_fig(fig, name)


def plot_dow(table: pd.DataFrame, name: str = "day_of_week") -> None:
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(8, 4.2))
        days = ["Mon", "Tue", "Wed", "Thu", "Fri"]
        x = np.arange(len(days))
        w = 0.38
        ax.bar(x - w / 2, table.loc["mean_bps", days] * 1e4, w, color=BLUE, label="Equal-weight basket")
        ax.bar(x + w / 2, table.loc["t_stat", days], w, color=ORANGE, label="t-stat (mean = 0)")
        ax.axhline(0, color="black", lw=0.8)
        ax.axhline(1.96, color=GREEN, ls="--", lw=1.2)
        ax.set_xticks(x, days)
        ax.set_title("Day-of-week effect: mean daily return (bps) and t-stat")
        ax.legend(frameon=False, fontsize=9)
        save_fig(fig, name)
