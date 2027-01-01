# QML Edge Discovery — Pre-Registered Specification

This document is written BEFORE any results exist. It fixes the methodology,
parameters and the verdict rule so the conclusion cannot be negotiated after
seeing the data. Amendments after results are forbidden; anything discovered
later goes into the report as exploratory, clearly labelled.

## Research question

Does the QML (Quasimodo) formation, detected mechanically on H1 bars against
Daily key levels, carry a statistically significant and economically exploitable
edge — measured against random and systematic baselines, net of costs — or not?

We attempt to DISPROVE the hypothesis. No result is manufactured, hidden or
tuned to favour QML.

## Locked decisions (user-confirmed 2027-01-02)

| Decision | Choice |
|---|---|
| Retest geometry | TWO variants, compared: (a) BODY of the left-shoulder swing candle, (b) WICK (the swing extreme). Report which is respected more often and which performs better |
| Calendar | Mon–Fri, 23 trading hours/day (1h maintenance break), ≈600,300 H1 bars per 100y path |
| Stage deadlines | head ≤60 bars after shoulder; MSS ≤60 bars after head; retest ≤48 bars after MSS (all configurable, sensitivity-tested) |
| Scale | 5 environments × 5 seeds × 100 years |
| Swing detection | k=3 fractal on H1, confirmed k bars later (causal) |
| Entry | at the close of the rejection candle |
| Baseline exits | SL = 1×ATR(H1,14), TP = 1×ATR, from entry mid-price; 48-bar observation window |
| Account | $5,000; risk 1%/trade (0.5/2% in sensitivity); leverage cap 10×; min 0.1 oz; no simultaneous positions |
| Costs | spread $0.30/oz per side + slippage $0.20/oz per side → $1.00/oz round trip on entries+exits (gold-like) |
| Splits | per path, chronological 60% dev / 20% val / 20% final |
| MC | ≥5,000 block-bootstrap resamplings of trade sequences |

## Synthetic environments (identical detector across all)

1. `no_edge` — GBM, constant vol, zero drift (pure null)
2. `trend` — two-state drift regimes (±12%/yr, ~1y sojourns)
3. `meanrev` — OU anchor (half-life ≈28 bars ≈ 1.2 days; VR(48)≈0.63) with slowly wandering anchor
4. `volcluster` — GARCH(1,1) hourly vol (α=0.02, β=0.975)
5. `mixed` — 3-state drift chain + OU pull + GARCH + Poisson jumps (~1.8/yr, 4σ)

All: gold-like scale (start $2,000, ~15% annual vol), session volatility profile
(Asia/London/NY), weekend gaps. Daily bars are aggregations of H1 bars
(consistent by construction). No reward for QML is inserted anywhere; the
mean-reverting environment mechanically favours reversal patterns and is
expected to show that clearly — that is a finding about the environment, not
proof of an edge.

## Detector (H1), per direction

Shoulder (confirmed fractal swing) → head (first higher high / lower low within
60 bars) → intervening opposite swing between them → MSS (close beyond the
intervening swing) within 60 bars → retest of the shoulder target (body or wick)
within 48 bars, tolerance 0.15 ATR → rejection close (VALID, entry) or
invalidation close beyond target+0.10 ATR (failed retest). Labels recorded:
valid(rejected) / failed_retest / confirmed_retest(no rejection) / no_retest /
unconfirmed(no MSS) / invalid(no intervening swing). One event per head
(deduplicated). Features recorded at entry only (no look-ahead): sweep flag,
Turtle-Soup flag, BOS flag, MSS displacement, trend(48 bars), ATR ratio,
retest quality, rejection strength, nearest active Daily level distance
(prev-day H/L/O/C + SBR/RBS windows), plus timestamps.

## Baselines (same account, costs, risk)

1. Random entries, count-matched, random direction
2. Random entries conditioned on Daily key-level proximity (≤0.5 ATR)
3. Trend-following grid (24-bar lookback, 24-bar spacing)
4. Mean-reversion grid (opposite)
5. QML without level filter (= level-proximity ablation)

## Statistics

- Expectancy in R-multiples (per-trade), win rate, profit factor, outcome rates
  (reversal/breakout/unresolved), MFE/MAE, time-to-outcome, Sharpe (trade-based,
  annualised), Sortino, max drawdown, streaks.
- 95% CIs: per-seed stationary block bootstrap (block≈20 trades, dependence-aware)
  + across-seed dispersion (5 seeds). Both reported.
- Feature ablation on the development split only, one feature at a time.
- Monte Carlo: 5,000 block-bootstrap resamplings of the pooled trade sequence →
  final-equity distribution, P(ruin = equity ≤ $2,500), max-DD distribution,
  losing-streak sensitivity. QML vs random-entry compared.
- Sensitivity: retest tolerance {0.10, 0.25}, retest window {24, 96}, SL/TP
  {(1,1.5), (1.5,1)}, risk {0.5%, 2%}. Mixed environment prioritised.
- Same-candle SL+TP → conservative: stop counted first.

## Verdict rule (fixed ex ante)

Judge on the FINAL 20% split, mixed environment primary, others informative:

- **A. Positive edge**: net expectancy > 0 with the 95% CI excluding 0, AND
  point estimate above every baseline with the QML−random CI excluding 0, AND
  sign-stable under every sensitivity perturbation.
- **B. No meaningful edge**: CI includes 0, or any baseline matches QML within
  its CI, or the sign flips under sensitivity.
- **C. Inconclusive**: variance across seeds/environments too large to decide.

The XAUUSD real-data gate (§9 of the assignment) opens only on verdict A or a
narrowly-argued C. Synthetic success is never treated as proof of real
profitability.
