"""Synthetic generator tests: reproducibility, OHLC validity, calendar, stylised facts."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from quant_research.synthetic.environments import ENVIRONMENTS  # noqa: E402
from quant_research.synthetic.generator import generate_path  # noqa: E402


@pytest.fixture(scope="module")
def paths():
    return {name: generate_path(cfg, seed=7, years=3) for name, cfg in ENVIRONMENTS.items()}


def test_reproducible(paths):
    h1a, _ = generate_path(ENVIRONMENTS["mixed"], seed=7, years=2)
    h1b, _ = generate_path(ENVIRONMENTS["mixed"], seed=7, years=2)
    pd.testing.assert_frame_equal(h1a, h1b)


def test_ohlcv_validity(paths):
    for name, (h1, daily) in paths.items():
        assert (h1["high"] >= h1[["open", "close"]].max(axis=1)).all()
        assert (h1["low"] <= h1[["open", "close"]].min(axis=1)).all()
        assert (h1["high"] >= h1["low"]).all()
        assert (h1[["open", "high", "low", "close"]] > 0).all().all()
        assert (daily["high"] >= daily[["open", "close"]].max(axis=1)).all()
        assert (daily["low"] <= daily[["open", "close"]].min(axis=1)).all()


def test_calendar(paths):
    h1, daily = paths["no_edge"]
    assert (h1.index.dayofweek < 5).all()          # Mon-Fri only
    assert (h1.groupby(h1.index.date).size() == 23).all()
    assert len(daily) == len(h1) // 23


def test_daily_is_aggregation_of_h1(paths):
    h1, daily = paths["mixed"]
    for d in [10, 100, 500]:
        day = h1[h1.index.normalize() == daily.index[d]]
        assert abs(day["open"].iloc[0] - daily["open"].iloc[d]) < 1e-9
        assert abs(day["close"].iloc[-1] - daily["close"].iloc[d]) < 1e-9
        assert abs(day["high"].max() - daily["high"].iloc[d]) < 1e-9
        assert abs(day["low"].min() - daily["low"].iloc[d]) < 1e-9


def test_vol_clustering_present(paths):
    r = np.log(paths["volcluster"][0]["close"]).diff().dropna()
    a1 = r.abs().autocorr(1)
    a24 = r.abs().autocorr(24)
    assert a1 > 0.05 and a24 > 0.02, f"no clustering: a1={a1:.3f} a24={a24:.3f}"


def test_mean_reversion_present(paths):
    r = np.log(paths["meanrev"][0]["close"]).diff().dropna().to_numpy()
    sums = np.convolve(r, np.ones(48), "valid")[::48]
    vr = np.var(sums) / (48 * np.var(r))
    assert vr < 0.75, f"VR(48)={vr:.3f} not mean-reverting"


def test_weekend_gaps_exist(paths):
    h1 = paths["mixed"][0]
    r = h1["close"] / h1["close"].shift(1) - 1
    monday_first = (h1.index.dayofweek == 0) & (h1.index.hour == 0)
    assert r[monday_first].std() > 1.5 * r[~monday_first].std()
