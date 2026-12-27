# `deployed_v5_backtest/tick_engine/` — Vendored Causal Bar Utilities

## Purpose & Role

Minimal vendored `tick_engine` namespace shipped inside `deployed_v5_backtest/` so the 30 deployed strategies import `tick_engine.core.causal_bars` and `tick_engine.core.config` without depending on the parent workspace. Notably, **no `engine.py` resides here** (the protected Numba matching engine lives in parent `BACKTEST/tick_engine/core/engine.py`).

## Key Subfolders

| Subfolder | Role | Contents Summary |
| :--- | :--- | :--- |
| `core/` | Strictly causal bar construction, resampling, pivots, and pip/friction config | `3` `.py` files (`__init__.py`, `causal_bars.py`, `config.py`; `ABOUT.md` inside) |

## Core Files & Key Symbols

| File | Lines / Size | Description |
| :--- | ---: | :--- |
| `__init__.py` | 2 / 87 B | Package marker for vendored `tick_engine`. |

## Governing AGENTS.md Rules

- Never confuse this minimal vendored namespace with parent `BACKTEST/tick_engine/core/engine.py` (strictly protected).
