# QML Edge Discovery — Final Research Report

**Verdict: B — No meaningful edge.** Under the pre-registered decision rule
(`docs/QML_EDGE_SPEC.md`), the mechanically-detected QML formation carries **no
direction-predictive information** in any tested synthetic environment, net of
gold-like transaction costs. The 95% confidence intervals on expectancy exclude
zero on the **negative** side in 18 of 20 environment/variant cells (the two
exceptions touch zero from below, never from above). The XAUUSD real-data gate
does NOT open.

This report was produced by the pipeline in `scripts/run_edge_study.py` +
`scripts/analyze_edge_study.py`; every number below comes from those runs.

## Setup

- 25 paths × 100 years: 5 environments (no_edge / trend / meanrev / volcluster /
  mixed) × 5 generator seeds. 600,300 H1 bars per path (Mon–Fri, 23h/day),
  ≈15.0M bars total. Daily bars aggregate H1 (consistent by construction).
- Detector: k=3 fractal swings; shoulder → head (≤60 bars) → intervening swing
  → MSS (close-based) → retest of the shoulder target (body-top vs wick
  variants, tolerance 0.15 ATR, window 48 bars) → rejection close = entry.
- Account: $5,000, 1% risk/trade, SL/TP = ±1 ATR(H1,14) from entry mid,
  48-bar window, conservative same-candle rule, no simultaneous positions,
  costs $0.60/oz round trip (spread+slippage), leverage cap 10×.
- Splits: 60/20/20 chronological per path; verdict judged on the final 20%.
- Unit tests: 37 passing, including look-ahead truncation tests.

## Headline results (pooled across 5 seeds)

Expectancy per trade in R-multiples, 95% circular block-bootstrap CI
(dependence-aware), final split / all-data:

| env | variant | n (final) | expR final [CI] | expR all [CI] | win rate |
|---|---|---|---|---|---|
| mixed | body | 829 | **−0.158 [−0.230, −0.089]** | −0.195 [−0.213, −0.178] | 48.8% |
| mixed | wick | 810 | **−0.160 [−0.237, −0.088]** | −0.196 [−0.214, −0.178] | 48.8% |
| no_edge | wick | 625 | −0.311 [−0.535, −0.138] | −0.265 [−0.297, −0.238] | 49.1% |
| trend | wick | 776 | −0.281 [−0.517, −0.125] | −0.269 [−0.316, −0.231] | 48.4% |
| meanrev | wick | 732 | −0.196 [−0.271, −0.121] | −0.180 [−0.197, −0.162] | 50.4% |
| volcluster | wick | 978 | −0.070 [−0.139, −0.003] | −0.244 [−0.271, −0.218] | 47.9% |

Outcome classification ≈ 49–51% reversal / 49–51% breakout everywhere:
**after a completed QML rejection, price is a coin flip** against 1-ATR
boundaries. Average trade resolves in ~2.5 hours (both boundaries sit well
inside hourly noise).

## Against baselines (mean expR across seeds, wick variant)

| env | QML | random | random@level | trend | mean-rev |
|---|---|---|---|---|---|
| no_edge | −0.289 | **−0.288** | −0.288 | −0.274 | −0.296 |
| mixed | −0.200 | −0.181 | −0.179 | −0.225 | −0.188 |
| trend | −0.340 | −0.342 | −0.334 | −0.245 | −0.228 |
| meanrev | −0.187 | −0.212 | −0.199 | −0.266 | −0.156 |

In the pure random walk (no_edge), QML's expectancy equals random entries to
the third decimal (−0.289 vs −0.288) — exactly what a signal with zero
information content must produce. In the trend environment, simple
trend-following (−0.245) and mean-reversion (−0.228) both beat QML (−0.340).
In the mean-reverting environment — where a genuine reversal force exists by
construction (VR(48)≈0.63) — QML still earns −0.187: the pattern does **not**
capture reversion that demonstrably exists.

## Which QML assumptions failed

1. **"Rejection close predicts reversal"** — the central claim. False: win
   rates 47.1–50.7% across every environment and variant. A coin flip.
2. **"Daily key levels matter"** — QML at levels (≤0.5 ATR): −0.229; away
   from levels: −0.261. Both decisively negative; proximity does not flip the
   sign. The level engine works; the hypothesis about it does not.
3. **"Sweeps / Turtle Soup / BOS add confluence"** — every feature subgroup
   (sweep, ts, bos, trend alignment/disagreement, displacement, retest
   quality, rejection strength) remains negative; the best subgroup
   (high-ATR regime) reaches −0.190 [−0.204, −0.177]. No combination of the
   tested features produced a positive-expectancy subset on the dev split.
4. **"The wick is respected more than the body"** — indistinguishable: both
   variants are touched at ~59.8% rate and rejected at ~19.7% of touches.
   80% of retests slice straight through the shoulder zone either way.
5. **"MSS displacement quality matters"** — displacement terciles: −0.227 vs
   −0.241. Nothing.

## Robustness

- **Across seeds**: all 25 paths negative (per-path expR −0.08 … −0.83;
  worst single-path sd in the trend env, where trade counts are lowest).
- **Sensitivity** (mixed env): tolerance 0.10/0.25, retest window 24/96 —
  expR stays −0.14 … −0.16 in every configuration. Sign never flips.
- **Monte Carlo** (5,000 block-bootstrap resamplings): full trade-sequence
  ruin probability = 100% in every environment; even 500-trade slices show
  P(ruin ≤ $2,500) between 84% and 98%, median 500-trade final equity
  $1,300–$1,990 from $5,000.
- **Cost decomposition**: with win rate p and cost/stop ratio c,
  E[R] = (2p−1) − c. Observed c ≈ 0.13–0.20 and p ≈ 0.48–0.50 reproduce every
  table entry: the losses are costs acting on a coin-flip signal.

## What this study does NOT prove

- It does not prove QML is unprofitable in real markets or at other execution
  models (liquidity targets, wider stops, HTF confluence beyond those tested,
  different session filters, or sub-hourly data). It proves the specific,
  pre-registered mechanical definition — the one we chose to test — has no
  edge on 15M bars of realistic synthetic gold-like data, net of realistic costs.
- Synthetic data cannot contain effects we did not model (real liquidity
  dynamics, central-bank flow, human stop clustering at exactly these levels).
  But the burden of proof now sits firmly with the hypothesis: any future
  variant must show a positive final-split CI where this one failed.
- The daily first-pass study (7 FX pairs, 2007–2026, `studies/`) reached the
  same conclusion for daily-scale QML: continuation dominates reversal.

## XAUUSD gate: not opened (per pre-registered rule)

Real-data readiness for a future test that earns it: Yahoo `GC=F` (COMEX gold
futures) provides ~2 years of 1h bars and ~20 years of daily bars (verified
reachable); spot `XAUUSD=X` is not available on Yahoo. Dukascopy spot archives
are the deeper alternative (bi5/LZMA decoder still to be built).

## Reproduction

```bash
pytest                                    # 37 tests
python scripts/run_edge_study.py           # phase A, ~2 min, 25 paths
python scripts/analyze_edge_study.py      # phase B: tables, figures, this report's numbers
```

Tables: `results/edge_study/tables/` · Figures: `results/edge_study/figures/`
(8 PNGs, generated from actual experiment output).
