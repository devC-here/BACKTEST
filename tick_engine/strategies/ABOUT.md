# `tick_engine/strategies/` — Base Interface, Registry & Legacy Fleet Adapters

## Purpose & Role

Defines the `BaseStrategy` interface and signal-code constants consumed by `tick_engine.core.engine`, hosts the `STRATEGY_REGISTRY` factory, and supplies reference tick strategies plus the legacy Top-15 institutional adapter and macro retest helper.

## Core Files & Key Symbols

| File | Lines | Key Symbols | Inputs / Outputs & Role |
| :--- | :---: | :--- | :--- |
| `__init__.py` | 92 | `STRATEGY_REGISTRY`, `get_strategy`, `list_strategies` | Registers `ema_crossover`, `tick_momentum`, `s01`–`s15` (`TOP_15_FLEET`), and named aliases (`s01_ict`, `s03_tg_london`, etc.) |
| `base.py` | 48 | `BaseStrategy(generate_signals)`; re-exports `SIGNAL_HOLD`, `SIGNAL_LONG`, `SIGNAL_SHORT`, `SIGNAL_FORCE_EXIT` | Abstract strategy contract taking `TICK_DTYPE` array and returning `int8` signal array |
| `example_strategy.py` | 94 | `EMACrossoverStrategy(generate_signals)`, `compute_ema_crossover_signals` | Numba-accelerated fast/slow tick EMA crossover reference strategy |
| `momentum.py` | 87 | `TickMomentumStrategy(generate_signals)`, `compute_tick_momentum_signals` | Tick-level momentum signal reference strategy |
| `top15.py` | 343 | `Top15Strategy(generate_signals)`, `TOP_15_FLEET`, `TOP_15_BY_ID`, `TOP_15_BY_CODE`, `enrich_timeframe_indicators`, `build_rates_by_timeframe` | Adapter running the legacy Top-15 fleet over multi-timeframe bars derived from ticks |
| `macro_retest_helper.py` | 224 | `precompute_week_data`, `eval_config_on_week` | Shared precomputation and per-week evaluator for macro Donchian/retest discovery |

## Governing AGENTS.md Rules

- All rendered production strategies must implement `generate_signals(self, ticks)` over `TICK_DTYPE` with strict causality (zero lookahead, zero `.bfill()`).
- Prefer `ta_edge_sop.lib` for new v5.x causal strategy families rather than duplicating logic inside `tick_engine/strategies/`.
- Governed by [`../../AGENTS.md`](../../AGENTS.md).
