"""Phase A of the QML edge study: per-path generation, detection, trading, baselines.

Writes one pickle per (environment, seed) into results/edge_study/raw/.
Run:  python scripts/run_edge_study.py [--envs mixed no_edge ...] [--seeds 1 2 3 4 5]
"""

from __future__ import annotations

import argparse
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from quant_research.research.account import run_account  # noqa: E402
from quant_research.models.qml.detector_h1 import detect_events, atr14  # noqa: E402
from quant_research.synthetic.environments import ENVIRONMENTS  # noqa: E402
from quant_research.synthetic.generator import generate_path  # noqa: E402

OUT_DIR = ROOT / "results" / "edge_study" / "raw"
ENV_SEED_BASE = {"no_edge": 100, "trend": 200, "meanrev": 300, "volcluster": 400, "mixed": 500}


def split_of(idx: int, n: int) -> str:
    f = idx / n
    return "dev" if f < 0.6 else ("val" if f < 0.8 else "final")


def level_proximate_mask(h1: pd.DataFrame, daily: pd.DataFrame) -> np.ndarray:
    """Bars within 0.5 ATR of a prev-day H/L/O/C level (baseline conditioning)."""
    c = h1["close"].to_numpy()
    n = len(c)
    atr = atr14(h1)
    bpd = n // len(daily)
    reps = [np.concatenate(([np.nan], daily[col].to_numpy()[:-1])) for col in
            ("high", "low", "open", "close")]
    best = np.full(n, np.inf)
    for arr in reps:
        daylv = np.repeat(arr, bpd)[:n]
        best = np.minimum(best, np.abs(c - daylv))
    ok = ~np.isnan(atr) & (atr > 0)
    return ok & (best <= 0.5 * np.nan_to_num(atr, nan=1e9))


def process_path(env_name: str, seed_idx: int) -> None:
    t0 = time.time()
    env = ENVIRONMENTS[env_name]
    seed = ENV_SEED_BASE[env_name] + seed_idx
    h1, daily = generate_path(env, seed=seed)
    n = len(h1)
    events, counts = detect_events(h1, daily)
    for e in events:
        e["env"], e["seed"] = env_name, seed_idx
    atr = atr14(h1)

    df = pd.DataFrame(events)
    if len(df) and "label" in df.columns:
        rejected = df[df["label"] == "rejected"].copy()
        rejected["split"] = [split_of(int(i1), n) for i1 in rejected["i_entry"]]
    else:
        rejected = pd.DataFrame(
            columns=["direction", "variant", "label", "i_shoulder", "i_head", "p_head",
                     "p_ref", "i_mss", "target", "i_touch", "i_entry", "split"])

    result = {"env": env_name, "seed_idx": seed_idx, "seed": seed, "n_bars": n,
              "counts": counts, "rejected": rejected}
    if len(df):
        result["confirmed_counts"] = df.groupby("variant").size().to_dict()
        result["touched_counts"] = df[df["i_touch"] >= 0].groupby("variant").size().to_dict()
        result["label_counts"] = df.groupby(["variant", "label"]).size().to_dict()
    else:
        result["confirmed_counts"], result["touched_counts"], result["label_counts"] = {}, {}, {}
    for variant in ("body", "wick"):
        sub = rejected[rejected["variant"] == variant].sort_values("i_entry") if len(rejected) else rejected
        sigs = [(int(r.i_entry), int(r.dir_int), float(r.atr_entry))
                for r in sub.itertuples()] if len(sub) else []
        trades, metrics = run_account(sigs, h1)
        for t in trades:
            t["variant"], t["env"], t["seed_idx"] = variant, env_name, seed_idx
            t["split"] = split_of(t["entry_idx"], n)
        result[f"trades_{variant}"] = trades
        result[f"metrics_{variant}"] = metrics
        result[f"n_signals_{variant}"] = len(sigs)

        rng = np.random.default_rng(9000 + seed)
        pool = np.flatnonzero(level_proximate_mask(h1, daily))
        for bname in ("random", "level_random"):
            if bname == "random":
                idxs = np.sort(rng.integers(60, n - 60, size=len(sigs)))
            else:
                if len(pool) < 10:
                    idxs = np.array([], dtype=int)
                else:
                    idxs = np.sort(rng.choice(pool, size=min(len(sigs), len(pool)), replace=True))
            dirs = rng.choice([-1, 1], size=len(idxs)) if len(idxs) else np.array([], dtype=int)
            bsigs = [(int(i), int(d), float(atr[i])) for i, d in zip(idxs, dirs)
                     if not np.isnan(atr[i])]
            btr, bmet = run_account(bsigs, h1)
            result[f"metrics_{variant}_{bname}"] = bmet
            result[f"n_signals_{variant}_{bname}"] = len(bsigs)

    for bname, sign in (("trend", 1), ("meanrev", -1)):
        c = h1["close"].to_numpy()
        idxs = np.arange(60, n - 60, 24, dtype=int)
        dirs = np.sign(c[idxs] - c[idxs - 24]) * sign
        bsigs = [(int(i), int(d), float(atr[i])) for i, d in zip(idxs, dirs)
                 if d != 0 and not np.isnan(atr[i])]
        btr, bmet = run_account(bsigs, h1)
        result[f"metrics_wick_{bname}"] = bmet
        result[f"n_signals_wick_{bname}"] = len(bsigs)

    result["rejected"] = rejected
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / f"{env_name}_{seed_idx}.pkl", "wb") as fh:
        pickle.dump(result, fh, protocol=4)
    m = result.get("metrics_wick", {})
    print(f"[{env_name}#{seed_idx}] {n} bars, events={len(events)}, rejected="
          f"{len(rejected)}, wick trades={m.get('n_trades', 0)}, "
          f"expR={m.get('expectancy_r', float('nan')):.4f}, "
          f"done in {time.time() - t0:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--envs", nargs="+", default=list(ENVIRONMENTS))
    ap.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3, 4, 5])
    args = ap.parse_args()
    for env_name in args.envs:
        for si in args.seeds:
            out = OUT_DIR / f"{env_name}_{si}.pkl"
            if out.exists():
                print(f"[skip] {out.name} exists", flush=True)
                continue
            try:
                process_path(env_name, si)
            except Exception as exc:  # noqa: BLE001
                print(f"[FAIL] {env_name}#{si}: {exc!r}", flush=True)


if __name__ == "__main__":
    main()
