"""H1 QML detector tests: dual variants, labels, look-ahead, features."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from quant_research.models.qml.detector_h1 import detect_events, fractal_swings  # noqa: E402


def make_h1(bars, start="2026-01-05"):
    idx = pd.date_range(start, periods=len(bars), freq="h")
    df = pd.DataFrame(bars, columns=["open", "high", "low", "close"], index=idx)
    df["volume"] = 0.0
    return df


def make_daily_from(h1):
    g = h1.groupby(h1.index.date).agg(
        open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"))
    g.index = pd.DatetimeIndex(g.index)
    return g


def build_bearish():
    bars = []
    for i in range(65):
        base = 100 + 0.6 * np.sin(i / 3.0)
        bars.append((base, base + 0.3, base - 0.3, base + 0.05))

    def add(*specs):
        for s in specs:
            bars.append(s)

    shoulder_i = len(bars)
    add((101.5, 102.5, 101.0, 101.8),
        (101.8, 101.9, 101.2, 101.3), (101.3, 101.4, 100.9, 101.0),
        (101.0, 101.1, 99.8, 99.9), (99.9, 100.0, 99.4, 99.6),
        (99.6, 99.7, 99.1, 99.4), (99.4, 99.5, 99.0, 99.2))
    low_i = len(bars) - 1
    add((99.2, 99.6, 99.3, 99.5), (99.5, 99.9, 99.4, 99.8),
        (99.8, 100.4, 99.7, 100.3), (100.3, 100.9, 100.2, 100.6),
        (100.6, 101.3, 100.5, 101.2),
        (101.2, 103.2, 100.8, 101.0))
    head_i = len(bars) - 1
    add((101.0, 101.1, 100.4, 100.6), (100.6, 100.7, 100.0, 100.2),
        (100.2, 100.3, 99.6, 99.8), (99.8, 99.9, 99.2, 99.4),
        (99.2, 99.3, 98.2, 98.4),
        (98.4, 98.6, 98.1, 98.3))
    mss_i = len(bars) - 2
    add((98.3, 98.8, 98.2, 98.7), (98.7, 99.4, 98.6, 99.2),
        (99.2, 99.9, 99.1, 99.8), (99.8, 100.5, 99.7, 100.4),
        (100.4, 101.1, 100.3, 101.0), (101.0, 101.6, 100.9, 101.2),
        (101.2, 101.9, 101.0, 100.9))
    body_rej_i = len(bars) - 1
    add((100.9, 101.2, 100.4, 100.6), (100.6, 101.0, 100.2, 100.4),
        (100.4, 100.8, 99.9, 100.1), (100.1, 100.5, 99.6, 99.8),
        (99.8, 100.2, 99.3, 99.5), (99.5, 100.0, 99.4, 99.9),
        (99.9, 100.4, 99.8, 100.3), (100.3, 100.8, 100.2, 100.7),
        (100.7, 102.6, 100.6, 101.9))
    wick_rej_i = len(bars) - 1
    add((101.9, 102.0, 101.2, 101.4), (101.4, 101.5, 100.6, 100.8),
        (100.8, 100.9, 99.9, 100.1), (100.1, 100.2, 99.2, 99.4))
    for _ in range(10):
        bars.append((99.2, 99.4, 98.8, 99.0))
    return bars, dict(shoulder=shoulder_i, low=low_i, head=head_i, mss=mss_i,
                      body_rej=body_rej_i, wick_rej=wick_rej_i)


def mirror(bars):
    return [(200 - o, 200 - l, 200 - h, 200 - c) for (o, h, l, c) in bars]


def find(events, direction, variant, target):
    return [e for e in events if e["direction"] == direction
            and e["variant"] == variant and abs(e["target"] - target) < 1e-9]


@pytest.fixture
def bearish_setup():
    bars, ix = build_bearish()
    h1 = make_h1(bars)
    return h1, make_daily_from(h1), bars, ix


def test_body_variant_detection(bearish_setup):
    h1, daily, _, ix = bearish_setup
    events, _ = detect_events(h1, daily)
    evs = find(events, "bearish", "body", 101.8)
    assert evs, f"body bearish not found: {[(e['direction'], e['variant'], e['label'], e['target']) for e in events]}"
    e = evs[0]
    assert e["label"] == "rejected"
    assert e["i_entry"] == ix["body_rej"]
    assert abs(e["entry_price"] - 100.9) < 1e-9
    assert e["i_shoulder"] == ix["shoulder"] and e["i_head"] == ix["head"]
    assert abs(e["p_ref"] - 99.0) < 1e-9
    assert e["sweep"] == 1 and e["ts"] == 1


def test_wick_variant_detection(bearish_setup):
    h1, daily, _, ix = bearish_setup
    events, _ = detect_events(h1, daily)
    evs = find(events, "bearish", "wick", 102.5)
    assert evs
    e = evs[0]
    assert e["label"] == "rejected"
    assert e["i_entry"] == ix["wick_rej"]
    assert abs(e["entry_price"] - 101.9) < 1e-9


def test_no_lookahead_truncation(bearish_setup):
    _, _, bars, ix = bearish_setup
    for cut, expect_rejected in [(ix["wick_rej"], False), (ix["wick_rej"] + 1, True)]:
        h1c = make_h1(bars[:cut])
        dc = make_daily_from(h1c)
        events, _ = detect_events(h1c, dc)
        evs = find(events, "bearish", "wick", 102.5)
        rejected = [e for e in evs if e["label"] == "rejected"]
        assert bool(rejected) == expect_rejected


def test_no_mss_means_unconfirmed(bearish_setup):
    _, _, bars, ix = bearish_setup
    for j in range(ix["mss"], ix["mss"] + 6):
        o, hh, ll, cc = bars[j]
        bars[j] = (max(o, 99.4), max(hh, 99.5), max(ll, 99.3), max(cc, 99.4))
    h1 = make_h1(bars)
    daily = make_daily_from(h1)
    events, counts = detect_events(h1, daily)
    assert not find(events, "bearish", "body", 101.8)
    assert counts.get("no_mss", 0) >= 1


def test_bullish_mirror(bearish_setup):
    _, _, bars, ix = bearish_setup
    h1 = make_h1(mirror(bars))
    daily = make_daily_from(h1)
    events, _ = detect_events(h1, daily)
    evs = find(events, "bullish", "body", 200 - 101.8)
    assert evs and evs[0]["label"] == "rejected"
    assert evs[0]["i_entry"] == ix["body_rej"]
    evs = find(events, "bullish", "wick", 200 - 102.5)
    assert evs and evs[0]["label"] == "rejected"
    assert evs[0]["sweep"] == 1 and evs[0]["ts"] == 1


def test_fractal_swings_basic():
    high = np.array([1, 2, 5, 2, 1, 2, 4.5, 2, 1], dtype=float)
    low = high - 0.5
    hi, lo = fractal_swings(high, low, k=2)
    assert 2 in hi and 6 in hi
    assert len(lo) >= 1
