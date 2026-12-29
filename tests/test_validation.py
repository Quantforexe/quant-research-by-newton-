"""Data-integrity validation tests."""

import pandas as pd

from quant_research.data.validation import validate_ohlcv


def test_invalid_high_dropped():
    idx = pd.date_range("2026-01-01", periods=3)
    df = pd.DataFrame(
        {"open": [100, 100, 100], "high": [101, 99.5, 101],  # row 1: high < body
         "low": [99, 99, 99], "close": [100.5, 100.2, 100.5]}, index=idx)
    clean, report = validate_ohlcv(df)
    assert report["issues"]["high_below_body"] == 1
    assert report["rows_dropped"] == 1
    assert len(clean) == 2


def test_duplicate_and_ordering():
    idx = pd.DatetimeIndex(["2026-01-02", "2026-01-01", "2026-01-02"])
    df = pd.DataFrame(
        {"open": [100, 100, 100], "high": [101, 101, 101],
         "low": [99, 99, 99], "close": [100.5, 100.4, 100.5]}, index=idx)
    clean, report = validate_ohlcv(df)
    assert report["issues"]["duplicate_ts"] >= 1
    assert clean.index.is_monotonic_increasing
    assert len(clean) == 2


def test_valid_frame_passes():
    idx = pd.date_range("2026-01-01", periods=5)
    df = pd.DataFrame(
        {"open": [100, 100.2, 100.1, 100.4, 100.3],
         "high": [100.8, 100.9, 100.7, 101.0, 100.9],
         "low": [99.9, 100.0, 99.8, 100.1, 100.0],
         "close": [100.5, 100.6, 100.4, 100.7, 100.6]}, index=idx)
    clean, report = validate_ohlcv(df)
    assert report["rows_dropped"] == 0 and len(clean) == 5
