# `deployed_v5_backtest/tick_engine/core/` — Causal Bars & Instrument Config

## Purpose & Role

Provides the strictly causal time-bar builders, HTF-to-LTF alignment helpers, session/pivot utilities, and FX pip/friction configuration tables consumed by `deployed_v5_backtest/engine/` and all 30 strategies.

## Core Files & Key Symbols

| File | Lines / Size | Key Functions & Constants |
| :--- | ---: | :--- |
| `__init__.py` | 2 / 74 B | Package marker for minimal vendored `tick_engine.core`. |
| `causal_bars.py` | 310 / 10,352 B | `build_causal_time_bars(ticks, timeframe_min, pip_size)`, `resample_causal_bars(ltf_bars, timeframe_min, pip_size)`, `align_htf_to_ltf(ltf_bars, htf_df)`, `get_session_dates(m15_bars, timeframe_min)`, `get_session_hours(bars, timeframe_min)`, `compute_prior_day_pivots(m15_bars, min_bars_per_day, timeframe_min)`, `compute_prior_week_pivots(m15_bars, min_bars_per_week, timeframe_min)`. |
| `config.py` | 67 / 1,776 B | Constants: `ROOT_DIR`, `SPLITS_FILE`, `DEFAULT_DOLLAR_PER_LOT` (`4.0`), `DEFAULT_ENTRY_SLIPPAGE_PIPS` (`0.2`), `WARMUP_TICKS` (`100000`), `PIP_SIZES`, `PIP_VALUES_USD`. Function: `get_friction_pips(symbol, dollar_per_lot)`. |

## Governing AGENTS.md Rules

- Parent `BACKTEST/tick_engine/core/engine.py` is protected and must never be modified; this directory deliberately omits `engine.py`.
- Causal bar functions must only emit closed bars aligned backward (`align_htf_to_ltf`).
