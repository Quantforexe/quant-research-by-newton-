# Quant Research by Newton

A quantitative market-research, strategy-validation and algorithmic-trading
research platform. We treat proprietary trading concepts (QML market structure,
Turtle Soup, SMT divergence, Quarterly Theory) as **hypotheses to be tested
empirically** — not as facts.

## Status

- **QML edge study (complete):** 100 years × 5 environments × 5 seeds of
  synthetic gold-like H1 data (15M bars). Verdict — **no meaningful edge**;
  see [docs/QML_EDGE_REPORT.md](docs/QML_EDGE_REPORT.md) and the
  pre-registered [docs/QML_EDGE_SPEC.md](docs/QML_EDGE_SPEC.md).
- **Phase 1–4 (platform):** repository audit, data infrastructure,
  market-structure foundation (swings / HTF key levels / MSS), and the QML
  detector v0.1 with unit tests — done. See
  [docs/RESEARCH_SPECIFICATION.md](docs/RESEARCH_SPECIFICATION.md).
- Legacy "FX factor first pass" study (momentum is dead in FX 2007–2026;
  short-term reversal weak) lives in `studies/fx_factor_study/`.

## Layout

```
config/            YAML configuration for every model (all thresholds live here)
docs/              research specification, phase reports
docs/QML_EDGE_*    pre-registered spec + final report of the edge study
src/quant_research/
  synthetic/       100y gold-like market generator (5 environments)
  data/            providers, validation, OHLCV cache
  market_structure/ swings, HTF key levels, MSS
  models/          qml/ (daily + H1 dual-variant detectors)
  events/          registry, outcomes
  research/        account simulator ($5k, ATR stops, costs)
studies/           completed standalone studies
scripts/           run_edge_study.py, analyze_edge_study.py, download_data.py, detect_events.py
tests/             unit tests (37 passing, look-ahead truncation tested)
data/              local cache (gitignored)
```

## Quickstart

```bash
pip install -r requirements.txt
pytest                                   # 37 unit tests
python scripts/run_edge_study.py         # QML edge study, phase A (~2 min)
python scripts/analyze_edge_study.py     # phase B: tables, figures, verdict
```

## Research integrity rules

No look-ahead in detection (swings confirm after k bars; HTF levels activate
after their period closes). Outcomes are measured only after terminal event
status. Assumptions that the Master Spec forbids us to invent are listed in
the specification docs and exposed in `config/`. Verdict criteria are
pre-registered before results exist and cannot be changed afterwards.
