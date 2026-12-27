# Quantitative Backtesting, Causality & Strategy Rules

## 1. Protected Core Engine & Shared Library (`ta_edge_sop.lib`)
- **Tick Engine**: `tick_engine/core/engine.py` and `tick_engine/run_backtest.py` are protected. Any test check runs via `.venv\Scripts\python.exe tick_engine/run_backtest.py --test`.
- **High-Performance Vectorization**: Use Numba `@njit` and NumPy vectorized execution; avoid pure-Python loops over raw ticks.
- **Reuse `ta_edge_sop.lib`**: All new strategy families, validation checks, and Kaggle wave helpers should import reusable causal indicators, `ensure_base_ind`, `dispatch_family_signals`, `verify_family_causality`, and `smoke_test_rendered_strategy` from `ta_edge_sop.lib` instead of duplicating boilerplate.

## 2. Strict Causality & Gate-0 (Zero Lookahead)
- Use `tick_engine.core.causal_bars` (`closed='right', label='right'` via `resample_causal_bars`) and zero `.bfill()`.
- Every rendered `.py` strategy in `v5.0/strategies/<SYM>/` must pass `smoke_test_rendered_strategy` with **`0` violations** (`ok=True`) and export standalone `generate_signals(self, ticks)` (`TICK_DTYPE`).
- Permanently exclude `USDJPY` and `USATECHIDXUSD`.

## 3. 10-Year Discontinuous Split & Holdout Quarantine
- **Discovery** (parameter selection & `2X/3X` compositing ONLY):
  - `era_2015_2019`: Weeks `1..80` + `181..261`
  - `era_2021_2026`: Weeks `1..100` + `201..300`
- **Quarantined Blind Raw-Tick Holdout** (evaluated strictly once per finalist):
  - `era_2015_2019`: Weeks `81..180` (`1.9231` yrs)
  - `era_2021_2026`: Weeks `101..200` (`1.9231` yrs)
- **Never stitch** `era_2015_2019` and `era_2021_2026` across the 2019–2021 gap, **never snoop Holdout** (`finalists`, `holdout_*`) to tune Discovery, and **never relax** `HOLDOUT` certification gates (`STRICT_DEPLOYABLE`, `HIGH_FREQ_EXCEPTION`, `PORTFOLIO_COMPONENT`, `1.30x` spread + `0.35p` slip stress, `ex3 > 0`).

## 4. Legacy `strategies/` Directory & Tooling
- Standalone `strategies/<strategy_name>/` folders keep `strategy.py` (`BaseStrategy`) + `ABOUT.md` (store logs/outputs in `results/`).
- Use Optuna on Discovery/train blocks only and DuckDB for fast analytics over trade/tick matrices.
