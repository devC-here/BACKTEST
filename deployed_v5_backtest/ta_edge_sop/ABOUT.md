# `deployed_v5_backtest/ta_edge_sop/` — Vendored TA Core & Intraday Strategy Registry

## Purpose & Role

Vendored copy of the strictly causal Technical Analysis Edge Discovery SOP library used by the 30 deployed `v5.0.11` strategies at runtime so `deployed_v5_backtest/` remains completely self-contained.

## Key Subfolders

| Subfolder | Role | Contents Summary |
| :--- | :--- | :--- |
| `swarm_families/` | Modular causal FX family packs (`AX`, `CX`, `EX`, `HX`, `MX`, `SX`) | `7` `.py` files (`ABOUT.md` inside) |

## Core Files & Key Symbols

| File | Lines / Size | Key Functions & Constants |
| :--- | ---: | :--- |
| `__init__.py` | 2 / 84 B | Package marker. |
| `ta_core.py` | 1,775 / 72,651 B | Constants: `ROOT_DIR`, `SIGNAL_HOLD` (`0`), `SIGNAL_LONG` (`1`), `SIGNAL_SHORT` (`-1`), `SIGNAL_FORCE_EXIT` (`2`), `UNCOVERED_9_SYMBOLS`, `DEFAULT_SPREAD_LIMITS`, `CERTIFIED_TIERS` (`STRICT_DEPLOYABLE`, `HIGH_FREQ_EXCEPTION`, `PORTFOLIO_COMPONENT`). Indicators: `ema`, `er`, `sma`, `rolling_std/max/min`, `atr`, `rsi`, `adx_di`, `adx`, `stoch_kd`, `macd`, `cci`, `williams_r`, `donchian_prev`, `supertrend`, `ichimoku_causal`. Evaluation & causality: `compute_causal_week_end`, `max_sl_pips_for_symbol`, `load_symbol_tf_segments`, `build_dynamic_exit_signals[_v2/_v3]`, `compute_account_metrics`, `grade_dual_era_viability`, `evaluate_ta_candidate`, `smoke_test_rendered_strategy`, `load_existing_fleet_seeds`, `max_same_symbol_seed_overlap_pct`. |
| `intraday_families_10yr.py` | 2,974 / 156,242 B | Constants: `FAMILY_NAMES`, `TA_ID_TO_BASE`, `_SWARM_PRECOMPUTE_MAP`, `_SWARM_GRID_MAP`, `_SWARM_SIGNALS_MAP`. Functions: `resolve_family_code`, `precompute_family_indicators`, `build_family_grid`, `compute_family_raw_entries`, `compute_family_signals`, `render_standalone_strategy`, `build_m15_component_arrays[_v2]`, `compute_composite_m15_signals[_v2]`, `render_composite_strategy[_v2]`, `_merge_composite_m15_kernel[_v2]`, `_causal_ha_open`, `_causal_session_box`, `_causal_session_vwap`. |

## Governing AGENTS.md Rules

- Strictly causal indicator shifts (`_shift_past`) only — never use centered windows or future bars.
- Do not modify `BACKTEST/tick_engine/core/engine.py`; keep local checks lightweight (`workers <= 2`).
