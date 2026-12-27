# `deployed_v5_backtest/engine/` — Core Simulation, Risk Guard & Parity Engine

## Purpose & Role

Provides the self-contained runtime modules powering offline `v5.0.11` portfolio backtests and live-parity signal evaluation: multi-source market data loading, correlation & currency-exposure risk guards, equal-1R portfolio simulation with 4 ablation modes and 4 placement modes, dynamic trade lifecycle control, and causal live-bar strategy evaluation.

## Core Files & Key Symbols

| File | Lines / Size | Key Classes, Functions & Constants |
| :--- | ---: | :--- |
| `__init__.py` | 13 / 345 B | Package marker setting `_PKG_ROOT`. |
| `correlation_guard.py` | 1,724 / 73,724 B | `DEFAULT_CORRELATION_CONFIG` (H1 72-bar lookback, min 24 overlap). Class `CorrelationRiskGuard` (17 methods; public: `reset_bars`, `append_closed_bar`, `update_symbol_bars`, `update_symbol_from_mt5_rates`, `get_correlation_matrix`, `compute_currency_exposure`, `compute_active_conflicts`, `evaluate_entry`, `rank_candidate_signals`, `compute_smart_lot_scale`, `select_cluster_room_making_candidate`, `get_telemetry_snapshot`). Helpers: `clean_fx_symbol`, `decompose_fx_symbol`, `direction_to_sign`, `compute_signal_conviction_score`, `_parse_trade_meta`, `_extract_trade_symbol/risk_usd/pnl_usd`, `_extract_loss_depth_pct`, `_parse_utc_datetime`, `_parse_close_ts_ns`, `_compute_log_return_corr`. |
| `data_loader.py` | 1,542 / 59,773 B | Constants: `TICK_DTYPE`, `REQUIRED_M15_COLUMNS`, `SUPPORTED_EXTENSIONS` (`.parquet`, `.npy`, `.csv`), `DEFAULT_8_SYMBOLS`. Dataclass `SymbolEraDataset`. Entrypoint `load_market_data(symbols, source, data_dir, era, weeks, ...)`; loaders `load_m15_bars_from_file`, `_load_from_files`, `_load_from_azure_bridge`, `_load_from_local_mt5`, `_load_parquet_to_m15`, `_ticks_arrays_to_m15`, `_df_ohlc_to_m15`, `parse_weeks_spec`, `_apply_date_filters`. |
| `portfolio_simulator.py` | 2,894 / 124,223 B | Constants: `VALID_MODES` (`deployed`, `v509-binary`, `v502-shield`, `v500-raw`), `VALID_KERNELS` (`fast`, `exact_window`), `VALID_PLACEMENT_MODES` (`single`, `confirm_stop_25`, `pullback_limit_25`, `partial_tp_100`), `_FADE_KEYWORDS`, `_RISK_MODEL_KEYS`, `_CORR_GUARD_KEYS`, `_ALL_GUARD_CODES`. Classes: `SimulationConfig`, `BacktestResult`, `_SymbolFastPrecomp` (`eval_single_entry`, `eval_single_open_trade`, `eval_composite_entry`, `eval_composite_open_trade`), `DeployedFleetBacktester` (`run`, plus clone/slot/equal-1R/multi-leg helpers). Runner `run_ablation(...)` plus `_compute_metrics_summary`, `_compute_sl_tp_atr_arrays`, `_apply_flat_or_nested_overrides`. |
| `trade_controller.py` | 686 / 29,672 B | Constants: `PIP_VALUES_PER_LOT_USD`, `PIP_SIZES`. Classes: `TradeTrajectoryPredictor` (`predict`, `predict_trade_object`), `Trade` (PnL/timeout/loss-depth properties, `update_price`, `check_sl_tp`), `TradeController` (`set_room_making_priority_fn`, `open_trade_count`, `has_free_slot`, `on_tick`, `on_new_signal`, `get_highest_loss_50pct_candidate`, `predict_active_trade`, `get_open_trades_dataframe`, `get_controller_metrics`). |
| `v5_live_engine.py` | 1,329 / 50,534 B | Constants: `V5_LOT_DIVISOR` (`3.0`), `V5_EURUSD_REF_PIP_VAL_USD` (`10.0`), `V5_BASE_EURUSD_RISK_1X_USD` (`75.0`). Functions: `compute_v5_lot`, `resolve_v5_active_family`, `load_v5_fleet_roster`, `mt5_rates_to_causal_m15`, `build_symbol_m15_bundle`, `evaluate_v5_strategy_on_bar`, `_eval_single_entry/open_trade`, `_eval_composite_entry/open_trade`, `_eval_component_on_bar`, `_check_loss_cooldown_blocked`, `_is_htf_bar_closed_now`, `_weekend_rollover_reason`, `_compute_sl_tp_atr_last`, `_compute_target_rr`. |

## Governing AGENTS.md Rules

- Strictly causal bar alignment & execution: never introduce lookahead; use `exact_window` kernel parity checks via `../verify_package.py`.
- Keep local tests lightweight (`OPENBLAS_NUM_THREADS=1; MKL_NUM_THREADS=1; OMP_NUM_THREADS=1`) and never load 10-year raw tick parquets locally.
- Do not modify `BACKTEST/tick_engine/core/engine.py` or hardcode credentials in bridge/MT5 helpers.
