# `tick_engine/tests/` — Core Tick Engine Verification Suite

## Purpose & Role

Unit and integration tests validating Bid/Ask fill prices, spread/commission/slippage accounting, gap-through stop-loss fills, strict time causality, Dukascopy CSV/mmap parsing, MT5 reconciliation, data-quality gating, and continuous split integrity.

## Core Files & Key Symbols

| File | Lines | Key Symbols | What It Verifies |
| :--- | :---: | :--- | :--- |
| `test_engine.py` | 262 | `TestTickEngineExecution` (`test_long_fills_at_ask_never_bid`, `test_short_fills_at_bid_never_ask`, `test_long_stop_loss_trigger`, ...) | Core `BacktestEngine` execution price and SL/TP trigger fidelity |
| `test_engine_rules.py` | 323 | `test_spread_penalty_long`, `test_spread_penalty_short`, `test_slippage_through_gaps_on_long_sl`, `test_slippage_through_gaps_on_short_sl`, `test_time_causality`, `test_dukascopy_csv_parsing_and_mmap`, `test_mt5_benchmark_reconciliation` | Pytest suite covering cost deductions, gap slippage, causality, parsing, and MT5 parity |
| `test_institutional_platform.py` | 501 | `TestInstitutionalPlatform` (`test_continuous_split_integrity`, `test_data_quality_gate_rejections`, `test_broker_cost_deductions`, ...) | End-to-end platform integrity across split partitioning, quality validator rejections, and cost stress |

### Run Command

```powershell
$env:OPENBLAS_NUM_THREADS="1"; $env:MKL_NUM_THREADS="1"; $env:OMP_NUM_THREADS="1"
.venv\Scripts\python.exe tick_engine/run_backtest.py --test
```

## Governing AGENTS.md Rules

- Governed by [`../../AGENTS.md`](../../AGENTS.md) — run against unmodified protected `tick_engine/core/engine.py`.
- Keep tests lightweight and single-threaded on the `7.28 GB` local host.
