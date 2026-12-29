"""Daily FX price data: Yahoo Finance (primary) with Frankfurter/ECB (fallback).

All fetchers return close prices indexed by date (UTC calendar dates).
Results are cached as CSV under data/raw/ so the study is reproducible offline.
"""

from __future__ import annotations

import io
import json
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

RAW_DIR = Path(__file__).resolve().parents[2] / "data" / "raw"

# pair -> (yahoo symbol, quote convention helper for Frankfurter ECB reference rates)
# Frankfurter rates R[X] = units of currency X per 1 EUR.
PAIRS: dict[str, dict[str, str]] = {
    "EURUSD": {"yahoo": "EURUSD=X", "ecb": "R['USD']"},
    "USDJPY": {"yahoo": "USDJPY=X", "ecb": "R['JPY'] / R['USD']"},
    "GBPUSD": {"yahoo": "GBPUSD=X", "ecb": "1.0 / R['GBP']"},
    "USDCHF": {"yahoo": "USDCHF=X", "ecb": "R['CHF'] / R['USD']"},
    "AUDUSD": {"yahoo": "AUDUSD=X", "ecb": "1.0 / R['AUD']"},
    "USDCAD": {"yahoo": "USDCAD=X", "ecb": "R['CAD'] / R['USD']"},
    "NZDUSD": {"yahoo": "NZDUSD=X", "ecb": "1.0 / R['NZD']"},
}

_UA = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko)"


def _http_get(url: str, retries: int = 4, timeout: int = 30) -> bytes:
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": _UA, "Accept": "*/*"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except Exception as exc:  # noqa: BLE001 - transient network/HTTP errors
            last_err = exc
            time.sleep(1.5 * (2**attempt))
    raise RuntimeError(f"GET failed after {retries} retries: {url} ({last_err})")


def fetch_yahoo_pair(symbol: str, start: str, end: str) -> pd.Series:
    """Daily closes for one Yahoo symbol. `start`/`end` are YYYY-MM-DD."""
    p1 = int(datetime.strptime(start, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp())
    p2 = int(datetime.strptime(end, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp()) + 86400
    url = (
        f"https://query2.finance.yahoo.com/v8/finance/chart/{symbol}"
        f"?period1={p1}&period2={p2}&interval=1d&includeAdjustedClose=true"
    )
    payload = json.loads(_http_get(url))
    result = payload["chart"]["result"][0]
    ts = result["timestamp"]
    quote = result["indicators"]["quote"][0]
    adj = result["indicators"].get("adjclose", [{}])[0].get("adjclose", quote["close"])
    s = pd.Series(
        [c if c is not None else a for c, a in zip(quote["close"], adj)],
        index=pd.to_datetime(ts, unit="s", utc=True).normalize().tz_localize(None),
        name=symbol,
        dtype="float64",
    )
    s = s.dropna()
    s = s[~s.index.duplicated(keep="last")].sort_index()
    return s[(s.index >= pd.Timestamp(start)) & (s.index <= pd.Timestamp(end))]


def fetch_ecb_all(start: str, end: str) -> dict[str, pd.Series]:
    """ECB daily reference rates via Frankfurter, derived into USD quotes per pair."""
    codes = sorted({c for pair in PAIRS.values() for c in _pair_ccys(pair["ecb"])})
    url = f"https://api.frankfurter.app/{start}..{end}?from=EUR&to={','.join(codes + ['USD'])}"
    payload = json.loads(_http_get(url))
    rows = {d: r for d, r in payload["rates"].items()}
    frame = pd.DataFrame(rows).T  # index=date str, columns=currency
    frame.index = pd.to_datetime(frame.index)
    frame = frame.sort_index().astype("float64")

    out: dict[str, pd.Series] = {}
    for pair, spec in PAIRS.items():
        R = frame  # R[X] = units of X per 1 EUR
        out[pair] = (eval(spec["ecb"], {}, {"R": R})).rename(pair)  # noqa: S307
    return out


def _pair_ccys(expr: str) -> list[str]:
    import re

    return re.findall(r"R\['([A-Z]{3})'\]", expr)


def load_prices(start: str, end: str, refresh: bool = False) -> pd.DataFrame:
    """Close-price panel (date x pair), using cache when available.

    Yahoo is primary; if any pair fails there, ECB reference rates fill the gaps.
    """
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    closes: dict[str, pd.Series] = {}
    missing: list[str] = []

    for pair, spec in PAIRS.items():
        cache = RAW_DIR / f"{pair}.csv"
        if cache.exists() and not refresh:
            s = pd.read_csv(cache, index_col=0, parse_dates=True)["close"]
            s = s.dropna().sort_index()
            if len(s) and pd.Timestamp(start) <= s.index[0] and s.index[-1] >= pd.Timestamp(end):
                closes[pair] = s.astype("float64")
                continue
        try:
            s = fetch_yahoo_pair(spec["yahoo"], start, end)
            if len(s) < 100:
                raise RuntimeError(f"too few rows ({len(s)})")
            s.rename(pair).to_frame("close").to_csv(cache)
            closes[pair] = s.astype("float64")
        except Exception as exc:  # noqa: BLE001
            print(f"[data] {pair}: Yahoo failed ({exc}); will try ECB fallback")
            missing.append(pair)

    if missing:
        print(f"[data] ECB fallback for: {missing}")
        ecb = fetch_ecb_all(start, end)
        for pair in missing:
            s = ecb[pair].dropna().sort_index()
            s.to_frame("close").to_csv(RAW_DIR / f"{pair}.csv")
            closes[pair] = s.astype("float64")

    panel = pd.DataFrame(closes).sort_index()
    return panel
