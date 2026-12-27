# `data_engineering_suite/` — Microstructure Analytics, Feature Mining & Stress Labs

## Purpose & Role

Houses `29` Python scripts for early-to-current FX microstructure analytics, alternative bar builders, candlestick/level/liquidity/session exploration, zero-bias replacement hunting, master symbol alpha discovery, 7-gate fleet stress testing, and unified master slicing.

## Core Files & Key Symbols

### A. Core Analytics, Bars, Features & Discovery Engines (`10` scripts)

| Script | Lines | Key Symbols / CLI Flags | Role |
| :--- | :---: | :--- | :--- |
| `__init__.py` | 16 | Package docstring | `data_engineering_suite` package init |
| `analytics.py` | 95 | `analyze_week_microstructure` | Per-week statistical microstructure profiler |
| `bars.py` | 329 | `build_time_bars`, `build_tick_bars`, `build_range_bars` | Alternative information-driven bar generators |
| `features.py` | 163 | `compute_spread_metrics`, `compute_tick_velocity`, `compute_parkinson_volatility`, `compute_garman_klass_volatility`, `compute_hurst_exponent`, `compute_ou_halflife` | Institutional microstructure & volatility feature functions |
| `opportunities.py` | 219 | Classes: `OFIAbsorptionFadeStrategy`, `TickVelocityIgnitionStrategy` | Microstructure alpha opportunity detector strategies |
| `batch_slice_unified_masters.py` | 512 | `build_schedule_from_bounds`, `normalize_arrow_table`, `partition_symbol_70_30`, `slice_symbol_master`, `update_master_registry`, `main`; flags `--symbol`, `--symbols`, `--source-dir`, `--all`, `--skip-existing` | Batch slicer & 70/30 ingestion engine for 5-year unified master datasets |
| `master_symbol_alpha_discovery_suite.py` | 1,134 | Classes: `DiscoveryStrategy`, `StrategySessionVWAPFade`, `StrategyFibGoldenPocket`, `StrategyDailyPivotSniper`, `StrategyMacroDonchianRetest`; Funcs: `get_symbol_profile`, `build_master_discovery_battery`, `evaluate_symbol_week_worker`, `compute_metrics`, `run_master_discovery_suite`, `main`; flags `--symbol`, `--symbols`, `--hurdle-return`, `--hurdle-pf`, `--max-workers` | Automated multi-stage symbol alpha discovery & qualification battery |
| `hunt_zero_bias_replacements.py` | 1,061 | `get_symbol_friction_pips`, `get_symbol_spec`, `generate_candidate_battery`, `evaluate_symbol_candidates`, `write_strategy_file`, `main`; flags `--symbol`, `--weeks`, `--auto-generate` | Zero-bias alpha replacement hunter & strategy writer |
| `run_fleet_debiased_stress_tests.py` | 532 | `compute_drawdown_series`, `compute_underwater_and_streaks`, `compute_annual_breakdown`, `compute_monte_carlo_and_ror`, `compute_friction_and_slippage`, `compute_outlier_trimming`; flags `--symbol`, `--symbols`, `--all` | 7-gate zero-bias fleet stress-testing suite |
| `simulate_5k_80_strategy_fleet.py` | 643 | `get_champion_battery_for_symbol`, `evaluate_symbol_week_champions_worker`, `load_or_generate_all_80_trades`, `simulate_portfolio`, `main` | Legacy 80-strategy portfolio simulation ($5K / 20 concurrent slots) |

### B. Orchestrators, Scans & Verification Helpers (`6` scripts)

| Script | Lines | Key Symbols / CLI Flags | Role |
| :--- | :---: | :--- | :--- |
| `run_symbol_discovery_labs.py` | 504 | `print_catalog`, `run_single_lab`, `run_batch_labs`, `main`; flags `--list`, `--symbol`, `--lab`, `--batch` | Discovery labs catalog orchestrator |
| `run_deep_data_scan.py` | 225 | `run_deep_data_scan` | Deep tick scan & microstructure runner |
| `deep_market_movement_analyzer.py` | 365 | `analyze_week_market_movement`, `run_market_movement_analysis` | Market movement & edge-window analyzer |
| `mine_algo_signals_for_edge_windows.py` | 363 | `evaluate_week_edge_algos`, `run_algo_benchmark` | Algorithm/indicator matcher for edge windows |
| `mine_indicator_alpha_edges.py` | 402 | `scan_week_all_indicators`, `run_mining_scan` | Multi-indicator alpha edge mining engine |
| `mine_m5_micro_edge_setups.py` | 283 | `evaluate_week_m5_micro_setups`, `run` | M5 intraday micro-edge setup miner |
| `audit_10_symbols_total.py` | 49 | Top-level script | Quick 10-symbol totals audit |
| `verify_all_datasets.py` | 49 | Top-level script | Quick dataset presence/sanity verifier |

### C. Exploratory Research Studies (`11` scripts)

| Script | Lines | Key Functions | Research Question |
| :--- | :---: | :--- | :--- |
| `explore_candlestick_at_levels_vs_nowhere.py` | 180 | `evaluate_location_premium`, `run` | Location premium of candlestick patterns at key levels |
| `explore_candlestick_patterns_spectrum.py` | 434 | `load_all_timeframe_bars`, `audit_patterns_for_timeframe`, `run` | Candlestick pattern efficacy across M5–H4 |
| `explore_h4_order_blocks_and_weekly_levels.py` | 563 | `load_all_timeframes`, `analyze_order_blocks_for_tf`, `analyze_trendlines_for_tf`, `analyze_swing_breaks_for_tf`, `evaluate_cross_timeframe_pair`, `run` | Order blocks, trendlines, swing breaks across H4–M5 |
| `explore_indicator_edge_matrix.py` | 433 | `compute_forward_excursions`, `scan_week_indicators`, `run_indicator_edge_matrix` | Quantitative indicator forward-excursion edge matrix |
| `explore_inside_session_microstructure.py` | 467 | `analyze_week_inside_session_micro`, `run` | Inside-session M5/M1 microstructure (Part 1) |
| `explore_inside_session_microstructure_part2.py` | 465 | `analyze_week_part2`, `run` | Inside-session M5/M1 microstructure (Part 2) |
| `explore_inside_session_microstructure_part3.py` | 433 | `analyze_week_part3`, `run` | Inside-session M5/M1 microstructure (Part 3) |
| `explore_lower_timeframe_movement.py` | 313 | `analyze_week_ltf`, `run` | Lower-timeframe (M5/M1) intraday micro-movement |
| `explore_m5_liquidity_and_fvg.py` | 294 | `evaluate_week_fvg_and_sweeps`, `run` | M5 liquidity sweeps & fair value gaps (FVG) |
| `explore_microstructure_edge_windows.py` | 251 | `analyze_week_breakout_windows`, `run` | Microstructure edge windows & breakout dynamics |
| `explore_pdh_pdl_by_session_and_trendline_break.py` | 306 | `analyze_pdh_pdl_by_session`, `analyze_trendline_retest_trades`, `run` | PDH/PDL by session & trendline breakout-retest |

*(Note: table count check — 10 core + 8 orchestrator/scan/audit + 11 exploratory = 29 `.py` files total.)*

## Governing AGENTS.md Rules

- Respect the local `7.28 GB` RAM cap: set `OPENBLAS_NUM_THREADS=1; MKL_NUM_THREADS=1; OMP_NUM_THREADS=1` and cap `--max-workers <= 2` locally; offload full multi-year scans to Kaggle cloud compute.
- Never load 10-year raw tick parquets locally; permanently exclude `USDJPY` and `USATECHIDXUSD`.
- For new v5.x strictly causal families, prefer `ta_edge_sop.lib` and Gate-0 verification over legacy exploratory scripts.
- Governed by [`../AGENTS.md`](../AGENTS.md).
