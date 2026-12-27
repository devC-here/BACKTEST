# `ta_edge_sop/lib/` — Shared Strictly-Causal Strategy Library

## Purpose & Role

Canonical reusable helper package for all `ta_edge_sop` strategy families, Kaggle wave scripts, and validation checks. Eliminates duplicated indicator/execution boilerplate and guarantees zero lookahead via right-closed causal definitions.

## Core Files & Key Symbols

| File | Lines | Key Symbols | Inputs / Outputs & Role |
| :--- | :---: | :--- | :--- |
| `__init__.py` | 194 | Re-exports `MODULAR_SWARM_PRE`, indicators, execution, validation, and Kaggle wave helpers | Top-level public API for `from ta_edge_sop.lib import ...` |
| `execution.py` | 377 | `build_empty_signals`, `finalize_signals`, `apply_exit_profile`, `cartesian_grid`, `dispatch_family_signals`, `apply_side_filter`, `arm_pullback_limit_entries`, `arm_stop_breakout_entries` | Signal array initialization/finalization, exit profiles, grid building, directional filters, and causal pending-entry arming |
| `indicators.py` | 2,027 | `bollinger`, `keltner`, `linreg_slope`, `shift_past`, `zscore`, `calc_ibs`, `body_ratio`, `kalman_1d`, `rolling_ou_halflife`, `variance_ratio`, `semivariance_ratio`, `garman_klass_vol`, `resolve_ts_ms`, `resolve_c_dow`, `resolve_dom`, `resolve_session_hours`, `session_mask`, `weekly_open_series`, `ensure_base_ind`, `resolve_vol`, `wma`, `hma`, `kama`, `vidya`, `psar`, `aroon`, `vortex`, `choppiness_index`, `ehlers_supersmoother`, `ehlers_fisher`, `trix`, `roc`, `stoch_rsi`, `awesome_osc`, `alligator`, `linreg_channel`, `anchored_vwap_weekly`, `anchored_vwap_swing`, `obv_tick`, `mfi_tick`, `heikin_ashi_causal`, `causal_atr_renko`, `causal_vol_clock_bars` | 40+ vectorized strictly causal technical, DSP, state-space, VWAP, tick-flow, and non-time synthetic bar primitives |
| `kaggle_wave.py` | 67 | `sync_all_accounts`, `validate_wave_script_ast`, `make_strategy_meta` | AST validator, metadata builder, and Kaggle wave script sync helpers |
| `validation.py` | 130 | `verify_family_causality` | Prefix-truncation / future-poison causality test harness for strategy families |

## Governing AGENTS.md Rules

- Mandatory reuse target per [`../../.agents/rules/quant_trading_rules.md`](../../.agents/rules/quant_trading_rules.md) §1: import `ensure_base_ind`, `dispatch_family_signals`, `verify_family_causality`, and causal indicators here instead of copy-pasting.
- Zero `.bfill()`, zero negative shifts (`shift(-k)`), and zero future peeking.
- Governed by [`../../AGENTS.md`](../../AGENTS.md).
