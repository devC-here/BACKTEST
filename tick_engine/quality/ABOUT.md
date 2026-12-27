# `tick_engine/quality/` — Data Quality Gate & Regime Classifier

## Purpose & Role

Implements institutional tick-stream quality gating (span hours, minimum tick count, max spread, inverted quotes, retrograde timestamps) and the core 5-state market regime & archetype session-permission classifier consumed by root `MARKET_REGIME_SYSTEM.py` and `live_regime_filter.py`.

## Core Files & Key Symbols

| File | Lines | Key Symbols | Inputs / Outputs & Role |
| :--- | :---: | :--- | :--- |
| `validator.py` | 241 | `WeekQualityReport`; `validate_tick_stream`, `audit_all_datasets` | Audits weekly tick arrays for inversions, retrograde timestamps, gaps, spread spikes, and completeness; returns `WeekQualityReport` records matching `data_splits/clean_weeks_registry.json` criteria |
| `market_regime_classifier.py` | 1066 | `MarketRegimeClassifier(_pip_unit, compute, _classify_regimes_vec, classify_regime)`; `normalize_symbol`, `normalize_strategy_id`, `make_registry_key`, `normalize_archetype`, `normalize_session_name`, `to_utc_timestamp`, `to_utc_ms`, `classify_utc_session`, `get_session_clock_hours`, `evaluate_session_match`, `resolve_strategy_profile`, `evaluate_permission_from_metrics` | Vectorized 5-state regime classifier, UTC session matcher, and strategy archetype permission evaluator |

## Governing AGENTS.md Rules

- Governed by [`../../AGENTS.md`](../../AGENTS.md) and [`../../.agents/rules/quant_trading_rules.md`](../../.agents/rules/quant_trading_rules.md).
- Regime classification must remain strictly causal (right-closed bars, zero future peeking).
- Keep local validation runs single-threaded (`OPENBLAS_NUM_THREADS=1; MKL_NUM_THREADS=1; OMP_NUM_THREADS=1`).
