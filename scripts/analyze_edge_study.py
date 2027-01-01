"""Phase B: statistical analysis, Monte Carlo, sensitivity, figures, report.

Reads results/edge_study/raw/*.pkl written by run_edge_study.py.
All outputs derive from actual experiment data only.
"""

from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from quant_research.models.qml.detector_h1 import detect_events  # noqa: E402
from quant_research.research.account import run_account  # noqa: E402
from quant_research.synthetic.environments import ENVIRONMENTS  # noqa: E402
from quant_research.synthetic.generator import generate_path  # noqa: E402

RAW = ROOT / "results" / "edge_study" / "raw"
TAB = ROOT / "results" / "edge_study" / "tables"
FIG = ROOT / "results" / "edge_study" / "figures"

BLUE, RED, GREEN, GREY, ORANGE = "#1f5fa8", "#c0392b", "#1e8449", "#7f8c8d", "#d68910"
STYLE = {"axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.8,
         "axes.spines.top": False, "axes.spines.right": False, "font.size": 10,
         "axes.titlesize": 11, "axes.titleweight": "bold"}


def load_all():
    out = []
    for p in sorted(RAW.glob("*.pkl")):
        with open(p, "rb") as fh:
            out.append(pickle.load(fh))
    return out


def block_bootstrap_ci(x, n_boot=1000, block=20, seed=0, alpha=0.05):
    """Circular block bootstrap CI for the mean (dependence-aware)."""
    rng = np.random.default_rng(seed)
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n < 10:
        return (float(x.mean()) if n else np.nan, np.nan, np.nan)
    nb = int(np.ceil(n / block))
    starts = rng.integers(0, n, size=(n_boot, nb))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]) % n
    means = x[idx.reshape(n_boot, -1)[:, :n]].mean(axis=1)
    return float(x.mean()), float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def mc_equity(r_seq, risk=0.01, start=5000.0, n_sims=5000, block=20, seed=1,
              ruin_level=2500.0, slice_n=None):
    """Block-bootstrap equity paths from a trade R sequence (fixed-fractional risk).

    slice_n: if set, resample sequences of this many trades (a realistic
    trading-career slice) instead of the full sequence length.
    """
    rng = np.random.default_rng(seed)
    r = np.asarray(r_seq, dtype=float)
    n = len(r)
    take = min(slice_n, n) if slice_n else n
    if n < 10:
        return dict(n=n, p_ruin=np.nan, p_growth=np.nan, q05=np.nan, q50=np.nan, q95=np.nan,
                    dd05=np.nan, dd50=np.nan, dd95=np.nan)
    nb = int(np.ceil(take / block))
    finals, dds = [], []
    chunk = 250
    for s0 in range(0, n_sims, chunk):
        m = min(chunk, n_sims - s0)
        starts = rng.integers(0, n, size=(m, nb))
        idx = (starts[:, :, None] + np.arange(block)[None, None, :]) % n
        rs = r[idx.reshape(m, -1)[:, :take]]
        eq = start * np.cumprod(1.0 + risk * rs, axis=1)
        peak = np.maximum.accumulate(eq, axis=1)
        dd = (eq / peak - 1.0).min(axis=1)
        finals.append(eq[:, -1])
        dds.append(dd)
    finals, dds = np.concatenate(finals), np.concatenate(dds)
    return dict(n=n, p_ruin=float((finals <= ruin_level).mean()),
                p_growth=float((finals > start).mean()),
                q05=float(np.quantile(finals, 0.05)), q50=float(np.quantile(finals, 0.5)),
                q95=float(np.quantile(finals, 0.95)),
                dd05=float(np.quantile(dds, 0.05)), dd50=float(np.quantile(dds, 0.5)),
                dd95=float(np.quantile(dds, 0.95))


def pooled_trades(paths, env=None, variant="wick", split="all"):
    out = []
    for res in paths:
        if env and res["env"] != env:
            continue
        for t in res[f"trades_{variant}"]:
            if split == "all" or t["split"] == split:
                out.append(t)
    return out


def main():
    TAB.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    paths = load_all()
    print(f"[load] {len(paths)} paths")

    perf, touch, per_seed = env_tables(paths)
    perf.to_csv(TAB / "per_path_performance.csv", index=False)
    touch.to_csv(TAB / "touch_respect_rates.csv", index=False)

    stat_rows, mc_rows = [], []
    for env in sorted({p["env"] for p in paths}):
        for variant in ("body", "wick"):
            for split in ("all", "final"):
                tr = pooled_trades(paths, env, variant, split)
                if not tr:
                    continue
                r = np.array([t["r"] for t in tr])
                mean, lo, hi = block_bootstrap_ci(r)
                wins = float((r > 0).mean())
                pf = float(sum(r[r > 0]) / abs(sum(r[r < 0]))) if (r < 0).any() else np.inf
                stat_rows.append({
                    "env": env, "variant": variant, "split": split, "n_trades": len(r),
                    "win_rate": round(wins, 4), "expR": round(mean, 4),
                    "ci_low": round(lo, 4), "ci_high": round(hi, 4),
                    "profit_factor": round(pf, 3),
                    "out_win": round(np.mean([t["outcome"] == "win" for t in tr]), 4),
                    "out_loss": round(np.mean([t["outcome"] == "loss" for t in tr]), 4),
                    "out_unres": round(np.mean([t["outcome"] == "unresolved" for t in tr]), 4),
                    "avg_bars": round(np.mean([t["bars_held"] for t in tr]), 1),
                })

    stats = pd.DataFrame(stat_rows)
    stats.to_csv(TAB / "pooled_statistics.csv", index=False)

    ps = per_seed[per_seed["split"] == "all"]
    disp = ps.groupby(["env", "variant"]).agg(
        seeds=("seed", "count"), mean_expR=("expR", "mean"), sd_expR=("expR", "std"),
        min_expR=("expR", "min"), max_expR=("expR", "max"),
        mean_win=("win", "mean")).round(4).reset_index()
    disp.to_csv(TAB / "seed_dispersion.csv", index=False)

    print("[pooled]")
    print(stats.to_string(index=False))
    print("\n[seed dispersion]")
    print(disp.to_string(index=False))

    rej_all = pd.concat([p["rejected"] for p in paths if len(p["rejected"])],
                        ignore_index=True)
    trades_lookup = {}
    for p in paths:
        for v in ("body", "wick"):
            for t in p[f"trades_{v}"]:
                trades_lookup[(p["env"], p["seed_idx"], v, t["entry_idx"])] = t
    rej_all["r"] = [trades_lookup.get((e.env, e.seed, e.variant, e.i_entry), {}).get("r", np.nan)
                    for e in rej_all.itertuples()] if len(rej_all) else []
    dev = rej_all[rej_all["r"].notna()] if len(rej_all) else rej_all
    dev = dev[dev["split"] == "dev"] if len(dev) else dev

    ab_rows = []

    def ablation(name, mask):
        sub = dev[mask] if len(dev) else dev
        if len(sub) < 30:
            return
        mean, lo, hi = block_bootstrap_ci(sub["r"].to_numpy())
        ab_rows.append({"feature": name, "n": len(sub), "expR": round(mean, 4),
                        "ci_low": round(lo, 4), "ci_high": round(hi, 4)})

    if len(dev):
        ablation("ALL", np.ones(len(dev), dtype=bool))
        ablation("at_level<=0.5ATR", dev["at_level"] == 1)
        ablation("away_from_level", dev["at_level"] == 0)
        ablation("sweep=1", dev["sweep"] == 1)
        ablation("sweep=0", dev["sweep"] == 0)
        ablation("ts=1", dev["ts"] == 1)
        ablation("bos=1", dev["bos"] == 1)
        ablation("trend_aligned", dev["trend48"] == dev["dir_int"])
        ablation("trend_against", dev["trend48"] == -dev["dir_int"])
        for feat in ("mss_disp_atr", "atr_ratio", "rej_str"):
            try:
                med = dev[feat].median()
                ablation(f"{feat}>med", dev[feat] > med)
                ablation(f"{feat}<=med", dev[feat] <= med)
            except Exception:
                pass
    ab = pd.DataFrame(ab_rows)
    ab.to_csv(TAB / "feature_ablation_dev.csv", index=False)
    print("\n[feature ablation, dev split]")
    print(ab.to_string(index=False))

    mc_rows2 = []
    for env in sorted({p["env"] for p in paths}):
        for variant in ("body", "wick"):
            tr_all = pooled_trades(paths, env, variant, "all")
            mc_rows2.append({"env": env, "variant": variant, "horizon": "full",
                            **mc_equity([t["r"] for t in tr_all])})
            mc_rows2.append({"env": env, "variant": variant, "horizon": "500 trades",
                            **mc_equity([t["r"] for t in tr_all], slice_n=500)})
    mc = pd.DataFrame(mc_rows2)
    mc.to_csv(TAB / "monte_carlo.csv", index=False)
    print("\n[monte carlo]")
    print(mc.round(4).to_string(index=False))
    print("\n[body vs wick touch/respect rates]")
    print(touch.groupby("variant")[["touch_rate", "respect_rate"]].mean().round(4).to_string())

    _figures(paths, stats, mc, touch, disp, ab, rej_all)
    _sensitivity()
    print("\n[done] tables ->", TAB, "| figures ->", FIG)


def env_tables(paths):
    rows, touch_rows, per_seed = [], [], []
    for res in paths:
        rej = res["rejected"]
        for variant in ("body", "wick"):
            tr = [t for t in res[f"trades_{variant}"]]
            conf = int(res.get("confirmed_counts", {}).get(variant, 0))
            touched = int(res.get("touched_counts", {}).get(variant, 0))
            rejected_n = int((rej["variant"] == variant).sum()) if len(rej) else 0
            touch_rows.append({
                "env": res["env"], "seed": res["seed_idx"], "variant": variant,
                "confirmed": conf, "touched": touched, "rejected": rejected_n,
                "touch_rate": touched / conf if conf else np.nan,
                "respect_rate": rejected_n / touched if touched else np.nan,
            })
            for split in ("dev", "val", "final", "all"):
                st = [t for t in tr if split == "all" or t["split"] == split]
                if not st:
                    continue
                r = np.array([t["r"] for t in st])
                per_seed.append({
                    "env": res["env"], "seed": res["seed_idx"], "variant": variant,
                    "split": split, "n": len(st),
                    "expR": float(r.mean()), "win": float((r > 0).mean()),
                })
            m = res[f"metrics_{variant}"]
            rows.append({
                "env": res["env"], "seed": res["seed_idx"], "variant": variant,
                "n_signals": res[f"n_signals_{variant}"], "n_trades": m["n_trades"],
                "win_rate": round(m["win_rate"], 4),
                "expectancy_r": round(m["expectancy_r"], 4),
                "profit_factor": round(m["profit_factor"], 3),
                "final_balance": round(m["final_balance"], 1),
                "max_dd_pct": round(m["max_drawdown_pct"], 4),
                "sharpe": round(m["sharpe_trade_ann"], 3) if m["sharpe_trade_ann"] == m["sharpe_trade_ann"] else np.nan,
                "avg_mfe_r": round(m["avg_mfe_r"], 3), "avg_mae_r": round(m["avg_mae_r"], 3),
                "avg_bars": round(m["avg_bars_held"], 1),
                "expR_random": round(res[f"metrics_{variant}_random"]["expectancy_r"], 4),
                "expR_level_random": round(res[f"metrics_{variant}_level_random"]["expectancy_r"], 4),
                "expR_trend": round(res["metrics_wick_trend"]["expectancy_r"], 4),
                "expR_meanrev": round(res["metrics_wick_meanrev"]["expectancy_r"], 4),
            })
    return pd.DataFrame(rows), pd.DataFrame(touch_rows), pd.DataFrame(per_seed)


def _figures(paths, stats, mc, touch, disp, ab, rej_all):
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(5, 1, figsize=(9, 11), sharex=False)
        for ax, env in zip(axes, ["no_edge", "trend", "meanrev", "volcluster", "mixed"]):
            h1, daily = generate_path(ENVIRONMENTS[env], seed=1, years=100)
            ax.plot(daily.index, daily["close"], lw=0.4, color=BLUE)
            ax.set_title(f"{env} (daily, 100y, seed 1)")
            ax.set_ylabel("price")
        fig.tight_layout()
        fig.savefig(FIG / "fig1_synthetic_daily.png", dpi=130, bbox_inches="tight")
        plt.close(fig)

        sub = stats[(stats["split"] == "all")]
        fig, ax = plt.subplots(figsize=(9, 4.5))
        envs = sub["env"].unique()
        x = np.arange(len(envs))
        w = 0.27
        ax.bar(x - w, sub[sub["variant"] == "body"]["out_win"], w, color=BLUE, label="body: reversal (TP)")
        ax.bar(x, sub[sub["variant"] == "wick"]["out_win"], w, color=GREEN, label="wick: reversal (TP)")
        ax.bar(x + w, sub[sub["variant"] == "body"]["out_loss"], w, color=RED, alpha=0.55, label="body: breakout (SL)")
        ax.axhline(0.5, color="black", lw=0.8, ls="--")
        ax.set_xticks(x, envs)
        ax.set_ylabel("fraction of trades")
        ax.set_title("Outcome classification by environment (all seeds, 100y)")
        ax.legend(frameon=False, fontsize=8)
        fig.savefig(FIG / "fig2_outcomes.png", dpi=130, bbox_inches="tight")
        plt.close(fig)

        fin = stats[stats["split"] == "final"]
        fig, ax = plt.subplots(figsize=(9, 4.5))
        x = np.arange(len(fin))
        colors = [BLUE if v == "body" else GREEN for v in fin["variant"]]
        ax.bar(x, fin["expR"], color=colors)
        ax.errorbar(x, fin["expR"], yerr=[fin["expR"] - fin["ci_low"], fin["ci_high"] - fin["expR"]],
                    fmt="none", ecolor="black", elinewidth=1, capsize=3)
        ax.axhline(0, color="black", lw=0.8)
        ax.set_xticks(x, [f"{e}\n{v}" for e, v in zip(fin["env"], fin["variant"])])
        ax.set_ylabel("expectancy per trade (R)")
        ax.set_title("QML expectancy, FINAL 20% split, 95% block-bootstrap CI")
        fig.savefig(FIG / "fig3_expectancy_final.png", dpi=130, bbox_inches="tight")
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(9, 4.2))
        dd = disp[disp["env"] == "mixed"].reset_index(drop=True)
        for i, row in dd.iterrows():
            color = BLUE if row["variant"] == "body" else GREEN
            ax.bar(i, row["mean_expR"], color=color, label=row["variant"] if i < 2 else None)
            ax.errorbar(i, row["mean_expR"], yerr=row["sd_expR"], fmt="none",
                        ecolor="black", capsize=3)
            ax.text(i, row["mean_expR"] - 0.01, f"seeds={int(row['seeds'])}", ha="center", fontsize=8)
        ax.axhline(0, color="black", lw=0.8)
        ax.set_xticks(range(len(dd)), [f"{r['variant']}" for _, r in dd.iterrows()])
        ax.set_ylabel("expectancy (R), mean +/- sd across seeds")
        ax.set_title("Across-seed dispersion (mixed environment)")
        ax.legend(frameon=False)
        fig.savefig(FIG / "fig4_seed_dispersion.png", dpi=130, bbox_inches="tight")
        plt.close(fig)

        if len(ab):
            fig, ax = plt.subplots(figsize=(9, 6))
            y = np.arange(len(ab))[::-1]
            ax.barh(y, ab["expR"], color=[BLUE if e > 0 else RED for e in ab["expR"]])
            ax.errorbar(ab["expR"], y, xerr=[ab["expR"] - ab["ci_low"], ab["ci_high"] - ab["expR"]],
                        fmt="none", ecolor="black", elinewidth=1, capsize=3)
            ax.axvline(0, color="black", lw=0.8)
            ax.set_yticks(y, ab["feature"])
            ax.set_xlabel("expectancy (R), dev split")
            ax.set_title("Feature ablation (one at a time)")
            fig.savefig(FIG / "fig5_feature_ablation.png", dpi=130, bbox_inches="tight")
            plt.close(fig)

        fig, ax = plt.subplots(figsize=(9, 4.5))
        rng = np.random.default_rng(5)
        for variant, color in (("body", BLUE), ("wick", GREEN)):
            r_seq = np.array([t["r"] for t in pooled_trades(paths, "mixed", variant, "all")])
            if len(r_seq) < 10:
                continue
            finals = []
            for _ in range(1000):
                rs = r_seq[rng.integers(0, len(r_seq), size=500)]
                finals.append(5000 * np.prod(1 + 0.01 * rs))
            ax.hist(np.log10(np.clip(finals, 1, None)), bins=60, alpha=0.5,
                    color=color, label=f"{variant} (500-trade slices, n={len(r_seq)} pool)")
        ax.axvline(np.log10(5000), color="black", ls="--", lw=1, label="start $5,000")
        ax.set_xlabel("log10(final equity) after 500 trades, 1% risk")
        ax.set_title("Monte Carlo final-equity distribution (mixed env)")
        ax.legend(frameon=False)
        fig.savefig(FIG / "fig6_mc_equity.png", dpi=130, bbox_inches="tight")
        plt.close(fig)

        h1, daily = generate_path(ENVIRONMENTS["mixed"], seed=1, years=100)
        rej = [p for p in paths if p["env"] == "mixed" and p["seed_idx"] == 1][0]["rejected"]
        ev = rej[rej["variant"] == "wick"].iloc[len(rej) // 2] if len(rej) else None
        if ev is not None:
            i0, i1 = int(ev["i_shoulder"]) - 10, int(ev["i_entry"]) + 60
            win = h1.iloc[i0:i1]
            fig, ax = plt.subplots(figsize=(10, 4.5))
            ax.plot(win.index, win["close"], lw=0.9, color=GREY, label="close")
            ax.plot(win.index, win["high"], lw=0.4, color=GREY, alpha=0.5)
            ax.plot(win.index, win["low"], lw=0.4, color=GREY, alpha=0.5)
            ax.axhline(ev["target"], color=ORANGE, lw=1.2, label=f"retest target {ev['target']:.2f}")
            ax.axhline(ev["p_ref"], color=RED, lw=1.2, label=f"broken swing {ev['p_ref']:.2f}")
            for key, lab, color in [("i_shoulder", "shoulder", BLUE), ("i_head", "head", BLUE),
                                    ("i_mss", "MSS", RED), ("i_entry", "entry", GREEN)]:
                ii = int(ev[key])
                if 0 <= ii - i0 < len(win):
                    ax.axvline(win.index[ii - i0], color=color, ls=":", lw=1, label=lab)
            ax.set_title(f"Example wick-variant QML (mixed env, {ev['direction']})")
            ax.legend(frameon=False, fontsize=8)
            fig.savefig(FIG / "fig7_example_event.png", dpi=130, bbox_inches="tight")
            plt.close(fig)

        tr = touch.groupby("variant").agg(touch_rate=("touch_rate", "mean"),
                                           respect_rate=("respect_rate", "mean")).round(3)
        fig, ax = plt.subplots(figsize=(6, 4))
        x = np.arange(2)
        ax.bar(x - 0.18, [tr.loc["body", "touch_rate"], tr.loc["body", "respect_rate"]], 0.36, color=BLUE, label="body")
        ax.bar(x + 0.18, [tr.loc["wick", "touch_rate"], tr.loc["wick", "respect_rate"]], 0.36, color=GREEN, label="wick")
        ax.set_xticks(x, ["retest reached target zone", "rejected once touched"])
        ax.set_ylabel("rate")
        ax.set_title("Body vs wick: reach rate and respect rate (5 envs x 5 seeds)")
        ax.legend(frameon=False)
        fig.savefig(FIG / "fig8_body_vs_wick.png", dpi=130, bbox_inches="tight")
        plt.close(fig)


def _sensitivity():
    rows = []
    h1, daily = generate_path(ENVIRONMENTS["mixed"], seed=501, years=100)
    base = dict(k=3, head_deadline=60, mss_deadline=60, retest_deadline=48,
                retest_tol=0.15, invalidation_tol=0.10)
    grid = [
        ("baseline", {}),
        ("tol=0.10", dict(retest_tol=0.10)),
        ("tol=0.25", dict(retest_tol=0.25)),
        ("window=24", dict(retest_deadline=24)),
        ("window=96", dict(retest_deadline=96)),
    ]
    for name, delta in grid:
        cfg = {**base, **delta}
        events, _ = detect_events(h1, daily, cfg)
        rej = [e for e in events if e["label"] == "rejected"]
        for variant in ("body", "wick"):
            sigs = sorted([(e["i_entry"], e["dir_int"], e["atr_entry"]) for e in rej
                           if e["variant"] == variant])
            trades, m = run_account(sigs, h1)
            r = np.array([t["r"] for t in trades]) if trades else np.array([np.nan])
            mean, lo, hi = block_bootstrap_ci(r) if len(r) > 10 else (np.nan, np.nan, np.nan)
            rows.append({"setting": name, "variant": variant, "n_signals": len(sigs),
                         "n_trades": m["n_trades"], "expR": round(float(np.nanmean(r)), 4),
                         "ci_low": round(lo, 4) if lo == lo else np.nan,
                         "ci_high": round(hi, 4) if hi == hi else np.nan})
    sens = pd.DataFrame(rows)
    sens.to_csv(TAB / "sensitivity_detection.csv", index=False)
    print("[sensitivity: detection params]")
    print(sens.to_string(index=False))


if __name__ == "__main__":
    main()
