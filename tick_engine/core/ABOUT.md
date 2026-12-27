# `tick_engine/core/` — Core Numba Engine, Dataloader & Causal Primitives

## Purpose & Role

Provides the protected Numba JIT order-matching loop (`engine.py`), memory-mapped tick ingestion & split loading (`dataloader.py`), strictly causal bar resampling and pivots (`causal_bars.py`), live ECN broker friction profiles (`config.py`), pip performance analytics (`metrics.py`), 6-month block sampling (`block_sampler.py`), multi-pair alignment/causality verification (`multipair.py`), and session clock helpers (`session_time.py`).

## Core Files & Key Symbols

| File | Lines | Key Symbols / Constants | Inputs / Outputs & Role |
| :--- | :---: | :--- | :--- |
| `__init__.py` | 20 | Package exports | Re-exports core engine classes/helpers |
| `engine.py` (**PROTECTED**) | 497 | Constants: `TICK_DTYPE`, `TRADE_DTYPE`, `EXIT_REASON_SL`, `EXIT_REASON_TP`, `EXIT_REASON_SIGNAL`, `SIGNAL_HOLD`, `SIGNAL_LONG`, `SIGNAL_SHORT`, `SIGNAL_FORCE_EXIT`, `DEFAULT_COMMISSION_PIPS`, `DEFAULT_ENTRY_SLIPPAGE_PIPS`; Functions: `run_matching_loop_signals`, `run_matching_loop`; Class: `BacktestEngine(run)` | Numba JIT Bid/Ask tick-by-tick matching loop with spread, commission, slippage, gap-through SL handling, `min_entry_timestamp`, and `enforce_subsequent_tick`. **DO NOT MODIFY.** |
| `dataloader.py` | 570 | `parse_dukascopy_csv`, `csv_to_npy`, `csv_to_parquet`, `load_ticks`, `batch_convert_csv_to_npy`, `load_manifest`, `get_split_weeks`, `is_complete_trading_week`, `get_complete_split_weeks`, `get_discovery_weeks`, `get_holdout_test_weeks`, `get_chronological_split_weeks`, `get_week_dataset` | Streams Dukascopy CSVs to `.npy`/`.parquet`, memory-maps ticks (`mmap_mode='r'`), and reads split registries from `data_splits/` |
| `causal_bars.py` | 310 | `build_causal_time_bars`, `resample_causal_bars`, `align_htf_to_ltf`, `get_session_dates`, `get_session_hours`, `compute_prior_day_pivots`, `compute_prior_week_pivots` | Builds strictly causal bars (`closed='right', label='right'`), HTF-to-LTF alignment without lookahead, and lagged daily/weekly pivots |
| `config.py` | 73 | `ROOT_DIR`, `SPLITS_FILE`, `DEFAULT_DOLLAR_PER_LOT` (`4.0`), `DEFAULT_ENTRY_SLIPPAGE_PIPS` (`0.20`), `WARMUP_TICKS` (`100000`), `PIP_SIZES`, `get_friction_pips` | Central ECN friction profiles and pip sizes per symbol; points to `data_splits/master_chronological_splits.json` |
| `metrics.py` | 320 | `compute_metrics`, `print_scorecard`, `print_weekly_progress_header`, `print_weekly_progress_row`, `compute_annual_metrics`, `print_annual_scorecard` | Computes Net Pips, Win Rate, Profit Factor, Max DD, and renders weekly/annual console scorecards |
| `block_sampler.py` | 163 | `sample_train_test_blocks`, `get_weeks_for_blocks`, `format_block_summary` | Legacy 10-block (6-month unit) 6/4 randomized train/test sampler (`SOP-TRD-VAL-5Y-001`) |
| `multipair.py` | 248 | `compute_currency_factors_m15`, `load_peer_m15_closes_panel`, `verify_multipair_truncation_causality`, `evaluate_multipair_partition_raw` | Strictly causal multi-pair currency-factor alignment, truncation invariance checks, and raw-tick partition evaluation |
| `session_time.py` | 100 | `SessionClock(get_market_hours, is_new_york_window, is_london_window, is_tokyo_window)` | UTC/DST-aware trading session windows for FX market hours |

## Governing AGENTS.md Rules

- **`engine.py` is strictly protected** — never edit or bypass its Bid/Ask execution semantics.
- All bar resampling must go through `causal_bars.py` (`closed='right', label='right'`) with zero `.bfill()`.
- Exclude `USDJPY` and `USATECHIDXUSD` in all active workflows.
- Respect local `7.28 GB` RAM cap: stream/mmap only small samples locally; offload multi-year tick runs to cloud compute.
