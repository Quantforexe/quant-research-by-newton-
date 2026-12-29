"""Yahoo Finance OHLCV provider with local CSV cache.

Covers daily (20+ years) and 1-hour (~2 years) history for FX pairs and other
Yahoo-listed instruments. Timestamps are stored in UTC (dates for daily bars).
"""

from __future__ import annotations

import json
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

CACHE_DIR = Path(__file__).resolve().parents[4] / "data" / "raw"
_UA = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36"


def _http_get(url: str, retries: int = 4, timeout: int = 30) -> bytes:
    last: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": _UA, "Accept": "*/*"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except Exception as exc:  # noqa: BLE001 - transient network/HTTP errors
            last = exc
            time.sleep(1.5 * (2**attempt))
    raise RuntimeError(f"GET failed after {retries} retries: {url} ({last})")


def fetch_ohlcv(
    symbol: str,
    interval: str = "1d",
    start: str = "2006-06-01",
    end: str = "2026-12-30",
    use_cache: bool = True,
) -> pd.DataFrame:
    """Return OHLCV frame indexed by UTC timestamp (daily bars -> date index).

    interval: '1d' or '1h' (Yahoo caps 1h at ~730 days, 15m at ~60 days).
    """
    cache = CACHE_DIR / "ohlcv" / f"{symbol.replace('=X','')}_{interval}.csv"
    if use_cache and cache.exists():
        df = pd.read_csv(cache, index_col=0, parse_dates=True)
        if len(df) and pd.Timestamp(start) <= df.index[0] and df.index[-1] >= pd.Timestamp(end) - pd.Timedelta(days=5):
            return df
    p1 = int(datetime.strptime(start, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp())
    p2 = int(datetime.strptime(end, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp()) + 86400
    url = (
        f"https://query2.finance.yahoo.com/v8/finance/chart/{symbol}"
        f"?period1={p1}&period2={p2}&interval={interval}&includeAdjustedClose=true"
    )
    result = json.loads(_http_get(url))["chart"]["result"][0]
    ts = pd.to_datetime(result["timestamp"], unit="s", utc=True)
    q = result["indicators"]["quote"][0]
    df = pd.DataFrame(
        {"open": q["open"], "high": q["high"], "low": q["low"], "close": q["close"],
         "volume": q.get("volume", [0] * len(ts))},
        index=ts,
    ).dropna(subset=["open", "high", "low", "close"])
    if interval == "1d":
        df.index = df.index.tz_localize(None).normalize()
    df = df[~df.index.duplicated(keep="last")].sort_index()
    df = df[(df.index >= pd.Timestamp(start)) & (df.index <= pd.Timestamp(end))]
    cache.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(cache)
    return df


def load_ohlcv(instrument: str, interval: str = "1d", start: str = "2006-06-01",
               end: str = "2026-12-30") -> pd.DataFrame:
    """Convenience wrapper: instrument 'EURUSD' -> symbol 'EURUSD=X'."""
    return fetch_ohlcv(f"{instrument}=X", interval, start, end)
