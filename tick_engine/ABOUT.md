# `tick_engine/` — Protected High-Speed Tick-Level Backtesting Engine

## Purpose & Role

Standalone, Numba JIT-accelerated (`~34.6M ticks/sec`), strictly pip-denominated Bid/Ask tick backtesting engine shared across `BACKTEST/` discovery pipelines, certification harnesses, and verification suites. Uses zero-copy memory-mapped `.npy` / PyArrow `.parquet` ingestion, authentic Bid/Ask order matching (Longs buy at Ask and close at Bid; Shorts sell at Bid and close at Ask), causal bar resampling, broker-cost stress testing, and certified run manifest hashing.

## Key Subfolders

| Subfolder | Files | Role |
| :--- | :---: | :--- |
| [`core/`](core/ABOUT.md) | 9 `.py` | **Protected** Numba matching loop (`engine.py`), dataloader, causal bars, config, metrics, block sampler, session clock, multi-pair causal core |
| [`quality/`](quality/ABOUT.md) | 2 `.py` | Tick-stream data quality validator and 5-state market regime classifier |
| [`reporting/`](reporting/ABOUT.md) | 1 `.py` | SHA-256 code/data hashing and certified run manifest generator |
| [`strategies/`](strategies/ABOUT.md) | 6 `.py` | `BaseStrategy` ABC, strategy registry factory, EMA crossover, tick momentum, Top-15 fleet adapter, macro retest helper |
| [`stress/`](stress/ABOUT.md) | 1 `.py` | 5-profile broker-cost stress testing and rolling chronological walk-forward fold generator |
| [`tests/`](tests/ABOUT.md) | 3 `.py` | Unit, execution-rule, causality, and institutional platform verification suites |

## Core Files & Key Symbols

| File | Lines | Key Symbols / CLI Flags | Inputs / Outputs & Role |
| :--- | :---: | :--- | :--- |
| `run_backtest.py` | 633 | `parse_weeks_string`, `export_weekly_csv`, `run_top15_fleet`, `run_1m_benchmark`, `run_unit_tests`, `main`; flags `--top15`, `--benchmark`, `--test`, `--all`, `--split`, `--random-blocks`, `--seed`, `--blocks` | Primary engine CLI runner, 1M-tick benchmark, Top-15 batch runner, and unit-test harness (`results/*.csv`) |
| `requirements.txt` | — | `numpy>=1.22.0`, `numba>=0.58.0`, `pyarrow>=14.0.0`, `pytest>=7.0.0` | Minimal standalone engine dependencies |
| `README.md` | 122 | `TICK_DTYPE`, `TRADE_DTYPE`, execution rules table, CLI quickstart | Dedicated standalone user guide for `tick_engine` |

### Quick Verification Commands

```powershell
$env:OPENBLAS_NUM_THREADS="1"; $env:MKL_NUM_THREADS="1"; $env:OMP_NUM_THREADS="1"
.venv\Scripts\python.exe tick_engine/run_backtest.py --test
.venv\Scripts\python.exe tick_engine/run_backtest.py --benchmark
```

## Governing AGENTS.md Rules

- **`tick_engine/core/engine.py` and `tick_engine/run_backtest.py` are PROTECTED**: never edit them (enforced by [`../AGENTS.md`](../AGENTS.md) and [`../.agents/rules/quant_trading_rules.md`](../.agents/rules/quant_trading_rules.md)).
- Always use Numba `@njit` / NumPy vectorization; avoid pure-Python loops over raw ticks.
- Keep local tests single-threaded (`OPENBLAS_NUM_THREADS=1; MKL_NUM_THREADS=1; OMP_NUM_THREADS=1`) and never load 10-year raw tick parquets locally (offload heavy evaluations to Kaggle cloud compute).
