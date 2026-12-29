"""Run QML detection + outcome evaluation on real data.

Usage: python scripts/detect_events.py [--pairs EURUSD GBPUSD ...] [--all]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from quant_research.config_loader import load  # noqa: E402
from quant_research.data.providers.yahoo import fetch_ohlcv  # noqa: E402
from quant_research.data.validation import validate_ohlcv  # noqa: E402
from quant_research.events.outcomes import evaluate_outcomes  # noqa: E402
from quant_research.events.registry import save_events  # noqa: E402
from quant_research.market_structure.key_levels import build_htf_levels  # noqa: E402
from quant_research.models.qml.detector import QMLDetector  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", nargs="+", default=["EURUSD", "GBPUSD", "USDJPY", "AUDUSD"])
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()

    cfg = load("qml")
    settings = load("settings")
    pairs = load("instruments")["fx_daily"] if args.all else args.pairs
    start, end = settings["research"]["sample_start"], settings["research"]["sample_end"]

    all_events, all_outcomes = [], []
    for pair in pairs:
        try:
            raw = fetch_ohlcv(f"{pair}=X", "1d", start, end)
            df, _ = validate_ohlcv(raw)
            df = df[df.index.weekday < 5]
            levels = build_htf_levels(df, cfg["htf"]["level_types"])
            det = QMLDetector(
                instrument=pair,
                swing_sensitivity=cfg["swing"]["sensitivity"],
                htf_proximity_atr=cfg["htf"]["proximity_atr"],
                htf_max_sweep_atr=cfg["htf"]["max_sweep_atr"],
                mss_mode=cfg["mss"]["mode"],
                mss_max_bars=cfg["mss"]["max_bars"],
                retest_tolerance_atr=cfg["retest"]["tolerance_atr"],
                retest_max_bars=cfg["retest"]["max_bars"],
                invalidation_tolerance_atr=cfg["invalidation"]["tolerance_atr"],
            )
            events = det.detect(df, levels)
            outcomes = evaluate_outcomes(
                events, df, horizon_bars=cfg["outcome"]["horizon_bars"],
                reversal_mfe_atr=cfg["outcome"]["reversal_mfe_atr"],
                continuation_mae_atr=cfg["outcome"]["continuation_mae_atr"],
            )
            all_events += events
            all_outcomes += outcomes
            print(f"  {pair:8s} events={len(events):4d} (rejected="
                  f"{sum(e.status == 'rejected' for e in events):3d}) "
                  f"outcomes={len(outcomes):3d}")
        except Exception as exc:  # noqa: BLE001
            print(f"  {pair:8s} FAILED: {str(exc)[:120]}")

    path = save_events(all_events, "qml_events")
    print(f"\n[events] {len(all_events)} saved -> {path}")

    if all_outcomes:
        out = pd.DataFrame(all_outcomes)
        print("\n[outcome classification] status x direction")
        print(pd.crosstab(out["status"], out["direction"], margins=True).to_string())
        print("\n[outcome classification] counts")
        print(out["classification"].value_counts().to_string())
        print("\n[MFE/MAE by classification]")
        print(out.groupby("classification")[["mfe_atr", "mae_atr"]].mean().round(2).to_string())
        print("\n[by HTF level type] (rejected events only)")
        rej = out[out["status"] == "rejected"]
        print(rej.groupby("level_type").agg(
            n=("event_id", "count"), mfe=("mfe_atr", "mean"), mae=("mae_atr", "mean"),
            reversed_pct=("classification", lambda s: (s == "reversed").mean() * 100),
        ).round(2).to_string())
        out_path = Path(path).resolve().parents[1] / "qml_outcomes.csv"
        out.to_csv(out_path, index=False)
        print(f"[outcomes] saved -> {out_path}")


if __name__ == "__main__":
    main()
