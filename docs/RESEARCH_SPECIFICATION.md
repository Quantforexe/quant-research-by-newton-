# QUANT RESEARCH BY NEWTON — Research Specification & Repository Audit (Phase 1)

This document is the Phase-1 deliverable required by the Master Project Specification:
audit, architecture assessment, component specification, missing definitions,
data requirements, and the development roadmap. It is a living document; each
phase appends its status.

---

## 1. Repository audit (what existed before this restructure)

The repository contained **one completed research study** ("FX factor first pass"),
plus shared infrastructure, all verified working:

| Asset | State | Reuse for the QML platform |
|---|---|---|
| `src/data.py` — Yahoo/Frankfurter fetchers, cached | Working (close-only) | Extended → OHLCV provider in `src/quant_research/data/` |
| `src/backtest.py` — vectorized, cost-aware, lag-correct | Working, independently verified | Kept for factor study; event-level simulation is a new engine (Phase 12) |
| `src/metrics.py` — Sharpe/Sortino/Calmar, per-year, t-stats | Working | Reused by research layer later |
| `src/signals.py`, `src/plots.py` | Working | Reused by factor study |
| `data/raw/*.csv` — daily closes, 7 majors, 2006–2026 | Verified against market anchors (2008 peak, 2011 JPY low, 2015 CHF de-peg) | Superseded by OHLCV cache; kept for the legacy study |
| `results/` — first-pass tables/figures | Complete | Moved with the study |

**First-pass empirical finding (context for why we are here):** time-series momentum
is negative-Sharpe at every lookback in FX 2007–2026 net of costs; short-term
reversal is the only positive effect (weak). Hence the pivot to *structure/liquidity/time*
hypotheses (QML, Turtle Soup, SMT, QT) — untested in our data, genuinely open questions.

**No existing data integrations for Twelve Data or other providers were found** — the
Twelve Data option was only "considered", never configured. Twelve Data requires a
user API key (probe: HTTP 401 without one).

## 2. Architecture assessment

- The old layout (flat `src/` for a single study) **cannot** host a multi-model
  research platform. It has been restructured into the Master Spec layout
  (Part XII). The legacy study still runs, relocated to `studies/fx_factor_study/`.
- New package: `src/quant_research/` with `data`, `market_structure`, `models`,
  `events`, `research`, (later `backtesting`, `ml`, `visualization`).
- All configuration lives in `config/*.yaml`. Every parameter that the Master
  Spec marks as "do not invent" is exposed there with a documented default and an
  `A-n` assumption ID (see §4) — nothing is silently hard-coded.

## 3. Component specification (how the system connects)

```
data providers ──> validation ──> OHLCV store (data/raw, cached)
        │
market_structure: swings, key_levels (HTF), MSS
        │
model detectors: QML | turtle_soup | SMT | quarterly_theory | fib | trendlines
        │
event engine: registry (JSONL event records, unique IDs, status timeline)
        │
outcome engine: MFE/MAE, time-to-target/invalidation, classification
        │
research/statistics: per-condition rates, significance, comparisons, ablation
        │
(later) trade simulation, ML, live signal generation
```

Detection rules are **causal by construction**: swing points are confirmed only
after `k` future bars; HTF levels activate only after their period closes; the
outcome engine is the only component allowed to read forward, and only after an
event reaches a terminal research status.

## 4. Missing definitions — rules we must NOT invent (awaiting your confirmation)

Each has a transparent default in `config/qml.yaml` so work can proceed; the
defaults are **assumptions, not findings**.

| ID | Ambiguity | Default used for now |
|---|---|---|
| A-1 | What counts as "price reaches/interacts with" an HTF level | Bar high within `htf.proximity_atr` (0.25 ATR14) of the level; sweeps up to `htf.max_sweep_atr` (1.0 ATR) beyond still valid |
| A-2 | Which low is "the relevant low" for bearish MSS | Most recent confirmed swing low that precedes the left-shoulder swing high |
| A-3 | Wick vs close MSS | `mss.mode: close` (candle-close break); `wick` and `displacement` selectable, not yet implemented |
| A-4 | Retest tolerance of the head reference | Within `retest.tolerance_atr` (0.15 ATR14) below the reference |
| A-5 | What counts as "rejection" | A close back below the head reference after the retest, without first closing above `invalidation.tolerance_atr` (0.10 ATR) beyond it |
| A-6 | Max time between stages | `stage.max_bars` (40) between stages, else event expires |
| A-7 | "Meaningful" outcome thresholds | Reversal = MFE ≥ 1.0 ATR before MAE ≥ 1.0 ATR (order matters); else continuation/failure or indecisive |
| A-8 | Swing sensitivity | Fractal with `k = 2` bars each side |
| A-9 | SMT minimum correlation & swing-pairing window | Not yet implemented (Phase 6) — will need your rule |
| A-10 | Turtle Soup "reclaim/rejection" quantification | Not yet implemented (Phase 5) — will need your rule |
| A-11 | QT yearly calendar: Q1 = Jan–April **and** "true yearly open = April 1" overlap | Both preserved as separate configurable markers, per Master Spec §16; not merged |
| A-12 | Weekly Friday/weekend allocation | Kept unassigned (separate bucket), per Master Spec §18 |

Also flagged: in your QML description the retest target is *the high of the
left-shoulder formation* ("head reference during the retest"). Classic Quasimodo
literature instead retests the *head extreme*. We implement **your** definition
(retest the left-shoulder reference) and store both swing IDs so the alternative
can be tested as a variant later. Confirm if intended.

## 5. Data requirements (probed 2026-12-30, from this environment)

| Need | Source | Depth available | Verdict |
|---|---|---|---|
| FX daily OHLC, 25 pairs | Yahoo | ~20+ years | ✅ adopted (primary, Phase 2) |
| FX 1-hour OHLC | Yahoo | ~2 years | ✅ adopted (LTF research window) |
| FX 15-min OHLC | Yahoo | 60 days | ⚠️ validation only, not research depth |
| FX deep intraday (1-min) | Dukascopy bi5 (LZMA) | years | ⚠️ reachable; decoder + bulk download is a Phase 2+ task |
| Crypto OHLC any TF | Binance public API | full history | ✅ adopted (24/7 market, good for QT/session studies) |
| Mixed FX + crypto | Twelve Data | — | ❌ needs your API key |
| Economic calendar | FRED / BLS | years | later (Phase 8, news module) |

Timezones: source timestamps stored in UTC; New York session logic (QT Phase 7)
will use IANA `America/New_York` (verified working, DST-safe).

Initial research scale (this phase): daily OHLC for 25 FX pairs; LTF=daily
structure against prior-day/week/month levels. Intraday (1h) QML runs once the
1-hour cache is built — same engine, different inputs.

## 6. Development roadmap (dependencies in brackets)

- **P1 Audit + restructure** ← done in this document
- **P2 Data infrastructure** — OHLCV provider, validation, cache [P1] ← implemented this phase (daily; 1h next)
- **P3 Market structure** — swings, HTF key levels, MSS [P2] ← implemented this phase
- **P4 QML engine** [P3] ← implemented this phase (v0.1: daily scale; statuses: developing/confirmed/retested/rejected/invalidated/expired)
- **P5 Turtle Soup** (TWS/TBS, flexible formations) [P3]
- **P6 SMT divergence** [P2: ≥2 instruments]
- **P7 QT engine** (90-min cycles, NY tz, DST) [P2: intraday data]
- **P8 Additional variables** — Fibonacci, trendlines, news, regime [P3/P2]
- **P9 Unified event engine / relationships** [P4–P8]
- **P10 Statistical research** — experiments A–L, significance, ablation [P9]
- **P11 Visualization & reports** [P9]
- **P12 Trade simulation** [P9] (liquidity targets, ambiguity rule for same-candle stop/target)
- **P13 ML** — only after rule-based baselines [P10] (synthetic-data-first training plan from our earlier discussion slots in here: generator → train → adversarial null runs → real-data final exam)
- **P14 Paper-trading preparation** [P12]

## 7. Phase status: what was built and verified in this iteration

**Built:** `src/quant_research/` (data provider + validation, swings, HTF key
levels, MSS, QML state machine, event registry, outcome engine), `config/*.yaml`,
`scripts/download_data.py`, `scripts/detect_events.py`, `tests/` (18 unit tests
including progressive-truncation look-ahead tests — **all passing**), legacy study
relocated to `studies/fx_factor_study/` (verified reproducing identical results).

**Data:** 25 FX pairs, daily OHLC, 2007–2026, ~5,000 bars each. The validator
drops ~1–3% of Yahoo rows per pair where the close falls outside [low, high] —
dropped, not patched (no manufactured prices).

**First empirical QML run** (EURUSD, GBPUSD, USDJPY, AUDUSD; daily scale; default
parameters A-1..A-8; outcomes measured 1 ATR first-touch):

| metric | value |
|---|---|
| detected events (confirmed+) | 3,332 |
| terminal: rejected / invalidated / expired | 1,241 / 224 / 1,855 |
| after a *rejected* QML: reversed / continued / indecisive | 506 (41%) / 950 (77%) / 9 |
| mean MFE/MAE (ATR) for reversed events | 3.75 / 1.42 |
| mean MFE/MAE (ATR) for continued events | 1.11 / 3.31 |

Reading (preliminary, parameter-dependent): at v0.1 defaults and the daily scale,
price **continues** more often than it reverses after a completed QML rejection
sequence. The QML reversal hypothesis is *not supported* as configured — this is
a finding, not a failure. Caveats: no overlap deduplication, no bootstrap null yet,
and only prior-day levels triggered (the A-1 proximity of 0.25 ATR rarely matches
week/month levels at the daily scale); sensitivity analysis is the immediate next
step.

**Known limitations (honest):** daily-frequency only so far (1h next); MSS
displacement mode not implemented; SBR/RBS level types not yet; overlapping events
not deduplicated by level; single-level selection = nearest active level.
