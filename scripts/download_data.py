"""Download and validate daily OHLC for all configured instruments."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from quant_research.config_loader import load  # noqa: E402
from quant_research.data.providers.yahoo import fetch_ohlcv  # noqa: E402
from quant_research.data.validation import validate_ohlcv  # noqa: E402


def main():
    settings = load("settings")
    fx = load("instruments")["fx_daily"]
    start, end = settings["research"]["sample_start"], settings["research"]["sample_end"]
    print(f"[download] {len(fx)} FX pairs, daily {start}..{end}")
    for pair in fx:
        try:
            df = fetch_ohlcv(f"{pair}=X", "1d", start, end, use_cache=True)
            clean, report = validate_ohlcv(df, drop_invalid=settings["integrity"]["drop_invalid_ohlc"])
            print(f"  {pair:8s} {len(clean):5d} bars  {clean.index[0].date()} -> {clean.index[-1].date()}"
                  f"  issues={report['issues']}")
        except Exception as exc:  # noqa: BLE001
            print(f"  {pair:8s} FAILED: {str(exc)[:100]}")


if __name__ == "__main__":
    main()
