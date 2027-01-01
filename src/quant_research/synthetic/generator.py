"""Synthetic 100-year hourly gold-like market generator.

One recursive pass: regime-switching drift + OU anchor pull + GARCH(1,1)
volatility + Poisson jumps + session volatility profile + weekend gaps.
Daily bars are aggregations of the H1 bars (consistent by construction).
All randomness from one seeded Generator -> fully reproducible paths.

Calendar: Mon-Fri, 23 trading hours per day (hours 0..22 UTC; hour 23 is the
maintenance break), 261 trading days/year, 600,300 H1 bars per 100-year path.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

DAYS_PER_YEAR = 261
HOURS_PER_DAY = 23
BARS_PER_YEAR = DAYS_PER_YEAR * HOURS_PER_DAY  # 6003
ANNUAL_VOL = 0.15
SIGMA_H = ANNUAL_VOL / math.sqrt(BARS_PER_YEAR)  # ~0.00194 per hour

# session multipliers for UTC hours 0..22: Asia(7) London(5) NY(5) PM(3) late(3)
SESSION_MULT = np.array([0.7] * 7 + [1.35] * 5 + [1.25] * 5 + [1.0] * 3 + [0.55] * 3)

GARCH_A, GARCH_B = 0.02, 0.975
OMEGA = SIGMA_H**2 * (1.0 - GARCH_A - GARCH_B)
JUMP_P = 0.0003          # ~1.8 jumps per year
WEEKEND_GAP_SIGMA = 0.004
RANGE_K = 0.6             # intrabar high/low extension factor


def make_index(years: int, start: str = "1927-01-04"):
    days = pd.bdate_range(start=start, periods=years * DAYS_PER_YEAR)  # Mon-Fri
    hours = pd.to_timedelta(np.tile(np.arange(HOURS_PER_DAY), len(days)), unit="h")
    idx = pd.DatetimeIndex(np.asarray(days.repeat(HOURS_PER_DAY)) + np.asarray(hours))
    return idx, days


def generate_path(env: dict, seed: int, years: int = 100, s0: float = 2000.0):
    """Generate one (h1, daily) OHLCV path. `env` keys: vol, drift, drifts,
    switch_p, kappa, theta_step, jumps."""
    rng = np.random.default_rng(seed)
    n = years * BARS_PER_YEAR
    eps, eta = rng.standard_normal(n), rng.standard_normal(n)
    zh, zl = np.abs(rng.standard_normal(n)), np.abs(rng.standard_normal(n))
    usw, ujp, jsz, gpn = rng.random(n), rng.random(n), rng.standard_normal(n), rng.standard_normal(n)
    sess = np.tile(SESSION_MULT, years * DAYS_PER_YEAR)

    idx, days = make_index(years)
    monday_first = np.zeros(n, dtype=bool)
    monday_first[::HOURS_PER_DAY] = (days.dayofweek.to_numpy() == 0)

    drifts = env.get("drifts")
    drift = env.get("drift", 0.0)
    switch_p = env.get("switch_p", 0.0)
    kappa = env.get("kappa", 0.0)
    theta_step = env.get("theta_step", 0.0)
    jumps = bool(env.get("jumps", False))
    garch = env.get("vol") == "garch"

    sig2 = SIGMA_H**2
    logp = math.log(s0)
    theta = logp
    state = 0
    ret = np.empty(n)
    sig = np.empty(n)
    for t in range(n):
        sb = math.sqrt(sig2)
        s = sb * sess[t]
        if drifts is not None and usw[t] < switch_p:
            state = (state + 1) % len(drifts)
        mu = drifts[state] if drifts is not None else drift
        r = mu + kappa * (theta - logp) + s * eps[t]
        if jumps and ujp[t] < JUMP_P:
            r += jsz[t] * 4.0 * s
        theta += theta_step * eta[t]
        logp += r
        ret[t] = r
        sig[t] = s
        if garch:
            sig2 = OMEGA + GARCH_A * (sb * eps[t]) ** 2 + GARCH_B * sig2
    ret = ret + np.where(monday_first, WEEKEND_GAP_SIGMA * gpn, 0.0)

    close_log = math.log(s0) + np.cumsum(ret)
    open_log = np.concatenate(([math.log(s0)], close_log[:-1]))
    close, open_ = np.exp(close_log), np.exp(open_log)
    high = np.maximum(open_, close) + zh * sig * RANGE_K
    low = np.minimum(open_, close) - zl * sig * RANGE_K
    vol = 1000.0 * sess * (1.0 + np.abs(eps))

    h1 = pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": vol}, index=idx
    )
    g = h1.to_numpy().reshape(years * DAYS_PER_YEAR, HOURS_PER_DAY, 5)
    daily = pd.DataFrame(
        {"open": g[:, 0, 0], "high": g[:, :, 1].max(1), "low": g[:, :, 2].min(1),
         "close": g[:, -1, 3]}, index=days)
    return h1, daily
