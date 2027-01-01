"""Account simulator tests: P&L math, conservative ambiguity rule, no overlap."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from quant_research.research.account import run_account  # noqa: E402


def make_h1(bars):
    idx = pd.date_range("2026-01-05", periods=len(bars), freq="h")
    df = pd.DataFrame(bars, columns=["open", "high", "low", "close"], index=idx)
    df["volume"] = 0.0
    return df


def test_win_trade_math():
    h1 = make_h1([(100, 100.1, 99.9, 100.0), (100.2, 101.4, 100.1, 101.2)])
    trades, m = run_account([(0, 1, 1.0)], h1, risk=0.01, half_cost=0.05)
    t = trades[0]
    assert t["outcome"] == "win"
    assert abs(t["pnl"] - 45.0) < 1e-6
    assert abs(t["r"] - 0.9) < 1e-6


def test_loss_trade_math():
    h1 = make_h1([(100, 100.1, 99.9, 100.0), (100.4, 101.5, 100.1, 101.2)])
    trades, m = run_account([(0, -1, 1.0)], h1, risk=0.01, half_cost=0.05)
    t = trades[0]
    assert t["outcome"] == "loss"
    assert abs(t["pnl"] + 55.0) < 1e-6
    assert abs(t["r"] + 1.1) < 1e-6


def test_conservative_same_candle():
    h1 = make_h1([(100, 100.1, 99.9, 100.0), (100.5, 101.5, 98.5, 99.0)])
    trades, _ = run_account([(0, 1, 1.0)], h1, half_cost=0.05)
    assert trades[0]["outcome"] == "loss"


def test_no_simultaneous_positions():
    h1 = make_h1([(100, 100.1, 99.9, 100.0), (100.0, 100.2, 99.8, 100.0),
                  (100.0, 100.2, 99.8, 100.0), (100.1, 100.3, 99.9, 100.1)])
    trades, m = run_account([(0, 1, 1.0), (1, 1, 1.0)], h1, half_cost=0.05)
    assert len(trades) == 1
    assert m["skipped_signals"] == 1


def test_unresolved_exit():
    h1 = make_h1([(100, 100.1, 99.9, 100.0)] + [(100.0, 100.2, 99.95, 100.05)] * 5)
    trades, _ = run_account([(0, 1, 5.0)], h1, half_cost=0.05, horizon=4)
    assert trades[0]["outcome"] == "unresolved"
    assert trades[0]["exit_idx"] == 4


def test_risk_scales_with_balance():
    h1 = make_h1([(100, 100.1, 99.9, 100.0), (100.0, 101.4, 99.9, 101.0),
                  (101.0, 101.1, 100.9, 101.0), (101.0, 102.4, 100.9, 102.0)])
    trades, _ = run_account([(0, 1, 1.0), (2, 1, 1.0)], h1, risk=0.01, half_cost=0.0)
    assert len(trades) == 2
    assert trades[1]["units"] > trades[0]["units"]
