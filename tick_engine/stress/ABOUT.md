# `tick_engine/stress/` — Broker-Cost Stress & Walk-Forward Suite

## Purpose & Role

Implements institutional friction-stress scenarios (baseline ECN `$4/lot` + `0.20p` slip, `+50%` spread inflation, `0.50p` heavy slippage, `$6/lot` commission, and severe composite stress) plus rolling chronological walk-forward fold generation.

## Core Files & Key Symbols

| File | Lines | Key Symbols | Inputs / Outputs & Role |
| :--- | :---: | :--- | :--- |
| `stress_suite.py` | 164 | `evaluate_friction_stress`, `generate_rolling_walkforward_folds` | Re-prices trade streams across 5 ECN cost-stress scenarios and generates non-overlapping rolling chronological train/test folds |

## Governing AGENTS.md Rules

- Never relax stress-test gates (`1.30x` spread + `0.35p` slippage / 5-of-5 stress profiles per [`../../.agents/rules/quant_trading_rules.md`](../../.agents/rules/quant_trading_rules.md)).
- Keep local execution single-threaded (`OPENBLAS_NUM_THREADS=1; MKL_NUM_THREADS=1; OMP_NUM_THREADS=1`).
