"""QML detector tests on hand-crafted synthetic candles.

Fixture (bearish): prior-week resistance 102.0, swing low 99.0 at bar 12,
left-shoulder high 102.2 at bar 18 (sweeps the level by 0.2), bearish MSS on
bar 24 (close 98.4 < 99.0), retest to 102.15 on bar 29 closing 101.5 -> rejected
same bar, then expansion to ~96.8. The bullish fixture is its exact mirror
(price -> 200 - price) around support 98.0.
"""

import pandas as pd

from quant_research.models.qml.detector import QMLDetector
from quant_research.events.outcomes import evaluate_outcomes

BARS = [
    # (open, high, low, close)
    (99.8, 100.1, 99.6, 99.9), (99.9, 100.2, 99.7, 100.0), (100.0, 100.3, 99.8, 100.1),
    (100.1, 100.4, 99.9, 100.2), (100.2, 100.5, 100.0, 100.3), (100.3, 100.6, 100.1, 100.4),
    (100.4, 100.7, 100.2, 100.5), (100.5, 100.8, 100.3, 100.6), (100.6, 100.9, 100.4, 100.7),
    (100.7, 101.0, 100.5, 100.8), (100.8, 101.1, 100.6, 100.9), (100.5, 100.7, 100.0, 100.2),
    (100.2, 100.4, 99.0, 99.6),   # swing low 99.0
    (99.6, 99.9, 99.3, 99.7), (99.7, 100.0, 99.4, 99.8), (99.8, 101.2, 99.6, 101.0),
    (101.0, 101.4, 100.8, 101.2), (101.2, 101.5, 101.0, 101.3),
    (101.3, 102.2, 101.1, 101.8),  # left shoulder: sweeps 102.0
    (101.8, 102.0, 101.2, 101.4), (101.4, 101.6, 100.9, 101.1), (101.1, 101.3, 100.7, 100.9),
    (100.9, 101.1, 100.4, 100.6), (100.6, 100.9, 99.3, 99.5),
    (99.5, 99.7, 98.6, 98.4),     # MSS: close below 99.0
    (98.4, 98.7, 98.2, 98.5),
    (98.5, 99.6, 98.3, 99.4), (99.4, 100.2, 99.2, 100.0), (100.0, 100.8, 99.8, 100.6),
    (100.6, 102.15, 100.4, 101.5),  # retest + same-bar rejection
    (101.5, 101.7, 100.8, 101.0), (101.0, 101.2, 100.2, 100.4), (100.4, 100.6, 99.4, 99.6),
    (99.6, 99.8, 98.8, 99.0), (99.0, 99.2, 98.4, 98.6), (98.6, 98.8, 98.0, 98.2),
    (98.2, 98.4, 97.6, 97.8), (97.8, 98.0, 97.2, 97.4), (97.4, 97.6, 97.0, 97.2),
    (97.2, 97.4, 96.8, 97.0), (97.0, 97.2, 96.6, 96.8),
]


def make_frame(bars=None, start="2026-01-01"):
    bars = bars or BARS
    idx = pd.date_range(start, periods=len(bars), freq="1D")
    df = pd.DataFrame(bars, columns=["open", "high", "low", "close"], index=idx)
    df["volume"] = 0.0
    return df


def mirror(bars):
    return [(200 - o, 200 - l, 200 - h, 200 - c) for (o, h, l, c) in bars]  # h/l swap


LEVEL_HIGH = pd.DataFrame([{"level_type": "prior_week_high", "price": 102.0,
                            "active_from": pd.Timestamp("2025-12-28")}])
LEVEL_LOW = pd.DataFrame([{"level_type": "prior_week_low", "price": 98.0,
                           "active_from": pd.Timestamp("2025-12-28")}])

DETECTOR_KW = dict(instrument="TEST", swing_sensitivity=2, htf_proximity_atr=0.25,
                   htf_max_sweep_atr=1.0, mss_mode="close", mss_max_bars=40,
                   retest_tolerance_atr=0.15, retest_max_bars=20,
                   invalidation_tolerance_atr=0.10)


def test_bearish_qml_full_sequence():
    events = QMLDetector(**DETECTOR_KW).detect(make_frame(), LEVEL_HIGH)
    bear = [e for e in events if e.direction == "bearish" and e.left_shoulder_price == 102.2]
    assert bear, f"expected bearish QML, got {[ (e.direction, e.left_shoulder_price, e.status) for e in events ]}"
    e = bear[0]
    assert e.status == "rejected"
    assert e.htf_level_type == "prior_week_high"
    assert e.htf_level_price == 102.0
    assert e.mss_reference_price == 99.0
    assert e.head_reference == 102.2
    idx = pd.date_range("2026-01-01", periods=len(BARS))
    assert e.left_shoulder_time == str(idx[18].date())
    assert e.mss_time == str(idx[24].date())
    assert e.rejection_time == str(idx[29].date())


def test_bullish_qml_full_sequence():
    events = QMLDetector(**DETECTOR_KW).detect(make_frame(mirror(BARS)), LEVEL_LOW)
    bull = [e for e in events if e.direction == "bullish" and e.left_shoulder_price == 97.8]
    assert bull, f"expected bullish QML, got {[ (e.direction, e.left_shoulder_price, e.status) for e in events ]}"
    e = bull[0]
    assert e.status == "rejected"
    assert e.mss_reference_price == 101.0
    assert e.rejection_time is not None


def test_no_lookahead_truncation():
    """Progressive truncation: rejection at bar 29 must not be visible earlier."""
    det = QMLDetector(**DETECTOR_KW)
    for cut in [28, 30]:
        events = det.detect(make_frame(BARS[:cut]), LEVEL_HIGH)
        rejected = [e for e in events if e.direction == "bearish"
                    and e.left_shoulder_price == 102.2 and e.status == "rejected"]
        if cut == 28:
            assert not rejected
        else:
            assert rejected


def test_open_event_when_data_ends():
    """Data ends mid-retest-window: event stays open (not expired, not rejected)."""
    events = QMLDetector(**DETECTOR_KW).detect(make_frame(BARS[:27]), LEVEL_HIGH)
    bear = [e for e in events if e.direction == "bearish" and e.left_shoulder_price == 102.2]
    assert bear and bear[0].status == "confirmed"   # MSS seen, retest pending


def test_no_mss_means_no_event():
    """Same fixture but price never breaks the 99.0 reference -> no bearish QML."""
    hold = [  # bars 19.. hold above 99.5, kill the MSS, keep the shoulder intact
        (101.8, 102.0, 101.2, 101.4), (101.4, 101.6, 101.0, 101.2), (101.2, 101.5, 100.9, 101.1),
        (101.1, 101.3, 100.8, 101.0), (101.0, 101.2, 100.6, 100.8), (100.8, 101.0, 100.4, 100.7),
        (100.7, 100.9, 100.2, 100.5), (100.5, 100.7, 100.0, 100.3), (100.3, 100.5, 99.9, 100.2),
        (100.2, 100.4, 99.6, 100.0), (100.0, 100.2, 99.5, 99.8), (99.8, 100.0, 99.4, 99.7),
    ]
    bars = list(BARS[:19]) + hold
    events = QMLDetector(**DETECTOR_KW).detect(make_frame(bars), LEVEL_HIGH)
    assert [e for e in events if e.direction == "bearish" and e.left_shoulder_price == 102.2] == []


def test_invalidation_on_overshoot():
    """Retest overshoots and closes above the head -> invalidated, not rejected."""
    over = list(BARS)
    over[29] = (100.6, 102.15, 100.4, 102.6)   # close above 102.2 + tol
    events = QMLDetector(**DETECTOR_KW).detect(make_frame(over), LEVEL_HIGH)
    bear = [e for e in events if e.direction == "bearish" and e.left_shoulder_price == 102.2]
    assert bear and bear[0].status == "invalidated"


def test_outcome_engine_classifies_reversal():
    events = QMLDetector(**DETECTOR_KW).detect(make_frame(), LEVEL_HIGH)
    df = make_frame()
    results = evaluate_outcomes(events, df, horizon_bars=10,
                                reversal_mfe_atr=1.0, continuation_mae_atr=1.0)
    row = [r for r in results if r["event_id"] ==
           [e for e in events if e.left_shoulder_price == 102.2 and e.direction == "bearish"][0].event_id]
    assert row
    r = row[0]
    assert r["classification"] == "reversed"
    assert r["mfe_atr"] > 3.0     # ~5 ATR favourable expansion
    assert r["mae_atr"] < 1.0
