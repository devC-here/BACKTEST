# TRD v5.0.11 — Self-Contained Deployed Fleet Backtest Package

A portable, zero-dependency (outside standard scientific Python) portfolio backtesting suite that reproduces the **exact live deployed TRD v5.0.11 30-strategy causal FX system** on historical tick/bar files, live Azure MT5 bridge data, or a local MetaTrader 5 terminal.

Unlike offline single-strategy scripts (`ta_core.py` / `v5.0/strategies/*.py`), this package runs the full multi-asset execution stack identically to `production_deploy/mt5_live_runner.py`: bar `n - 1` closed-bar entries, causal HTF partial-bar trimming, `1/3x` EURUSD-referenced equal-1R sizing, 20-slot `TradeController` with `>=50%` SL room-making, **Guards 1–8** (anti-stacking/chop/cooldowns/clone-thesis), **Guard 9** (net `±3` / gross `5` currency caps), **Guard 10** (`H1` `72`-bar correlation cooldown, drawdown, and cluster caps), and **v5.0.10/11 Smart Placement** (conviction ranking, correlation/cap-edge lot tapering, and cluster-aware room-making).

> For the exhaustive technical diff separating offline `v5.0` backtests from deployed `v5.0.11`, see [`DEPLOYMENT_DIFFERENCES.md`](DEPLOYMENT_DIFFERENCES.md).

---

## 1. Standalone Portability & Requirements

`deployed_v5_backtest/` has **zero imports from parent `H1-ONLINE`**. You can copy this folder anywhere (another machine, Linux server, container, or external research repo) and execute it directly.

### Python Dependencies
- **Core required**: `numpy`, `pandas`, `numba` (JIT kernels in `ta_core.py` / `intraday_families_10yr.py`)
- **Optional**:
  - `pyarrow` or `fastparquet` (for `.parquet` tick/bar datasets and `--save-cache-dir`)
  - `openpyxl` (for optional `.xlsx` workbook export; skipped gracefully if absent)
  - `MetaTrader5` (only if using `--source local-mt5` on Windows)
  - `requests` (optional; falls back cleanly to `urllib` for `--source azure-bridge`)

### Invocation (Either Root Works)
```bash
# Option A: From parent repository root
python deployed_v5_backtest/run_deployed_backtest.py --help

# Option B: Standalone from inside copied deployed_v5_backtest/ directory
cd deployed_v5_backtest
python run_deployed_backtest.py --help
```

### Package Layout
```text
deployed_v5_backtest/
├── run_deployed_backtest.py     # Main CLI entrypoint (single-mode & 4-mode ablation)
├── deployed_config.json         # Production v5.0.11 risk_model & correlation_guardrails config
├── FLEET_MANIFEST.json          # Certified 30-strategy manifest + 10-yr holdout metadata
├── PORTFOLIO_10YR_REPORT.json   # Reference 30 / 18 / 8 fleet benchmarks
├── DEPLOYMENT_DIFFERENCES.md    # Complete technical diff & --override parameter spec
├── README.md                    # This guide
├── verify_package.py            # Isolated standalone verification & fast-vs-exact parity tests
├── strategies/                  # All 30 certified strategies across 8 FX pairs (0 USDJPY)
├── tick_engine/                 # Causal bar resampling & ECN friction configuration
├── ta_edge_sop/                 # Intraday strategy family indicators & exit logic
├── engine/
│   ├── v5_live_engine.py        # Bar n-1 evaluator, HTF trimmer, equal-1R lot sizer
│   ├── trade_controller.py      # 20-slot concurrency governor & 50%-loss room-making
│   ├── correlation_guard.py     # Causal H1 correlation, Guard 9/10 & v5.0.10 smart placement
│   ├── data_loader.py           # Multi-source loader (files / azure-bridge / local-mt5)
│   └── portfolio_simulator.py   # fast & exact_window kernels, discontinuous era isolator
└── results/                     # Default output directory for CSV / JSON / XLSX reports
```

---

## 2. Quickstart: Loading 10-Year Tick / Bar Datasets (`--source files`)

`--source files` auto-detects **raw tick arrays** (`.npy`, `.parquet`, `.csv` with `timestamp/time`, `bid`, `ask` — supporting ms, ns, or sec epochs) and **pre-built OHLC bars** (M1/M5/M15/etc., causally normalized or resampled to M15 close timestamps).

### Supported Directory Structures
1. **Discontinuous 10-Year Era Directories** *(recommended for 2015–2019 vs. 2021–2026 holdouts)*:
   ```text
   <data-dir>/
   ├── EURJPY/
   │   ├── era_2015_2019/
   │   │   ├── week_081.parquet ... week_180.parquet
   │   └── era_2021_2026/
   │       ├── week_101.parquet ... week_200.parquet
   └── ...
   ```
   *(Also supports `<data-dir>/era_<name>/<SYM>/week_*.{parquet,npy,csv}`.)*
   **Era Isolation Guarantee**: `era_2015_2019` and `era_2021_2026` are **never stitched across multi-year gaps**. Between eras, the simulator closes any era-end positions (when `close_open_at_era_end=True`) and resets open trades, correlation bar caches, signal queues, and all strategy/symbol/currency cooldowns completely.

2. **Flat Per-Symbol Files**:
   ```text
   <data-dir>/EURJPY.parquet   # or .npy / .csv (or <data-dir>/EURJPY/*.parquet)
   ```

### Examples on 10-Year Data
```bash
# Run full deployed v5.0.11 simulation across both discontinuous eras
python run_deployed_backtest.py --source files --data-dir /path/to/fx_data --era all

# Run only 2015-2019 blind holdout weeks 81-180
python run_deployed_backtest.py --source files --data-dir /path/to/fx_data --era 2015_2019 --weeks 81-180

# Run 2021-2026 holdout with explicit ISO date window on a symbol subset
python run_deployed_backtest.py --source files --data-dir /path/to/fx_data \
  --era 2021_2026 --start-date 2023-01-01 --end-date 2025-12-31 \
  --symbols EURJPY,EURUSD,GBPJPY,AUDJPY
```

---

## 3. Live Azure Bridge Smoke Backtesting (`--source azure-bridge`) & Local MT5

Verify the deployed fleet immediately against authentic live MT5 closed bars streamed by the Azure Private Data Bridge (no historical tick files required):

```bash
# Live smoke backtest on recent 500 M15 bars (~5 trading days) with 250-bar warmup
python run_deployed_backtest.py \
  --source azure-bridge \
  --bridge-url http://172.198.152.252:5001 \
  --bars 500 \
  --warmup-bars 250 \
  --mode deployed

# Optionally cache fetched live bridge bars locally for repeatable offline ablation runs
python run_deployed_backtest.py \
  --source azure-bridge \
  --bars 500 \
  --warmup-bars 250 \
  --save-cache-dir ./data_cache

# Replay cached bridge bars offline with --source files
python run_deployed_backtest.py --source files --data-dir ./data_cache --warmup-bars 250 --ablation
```

When running on a Windows machine with an active MetaTrader 5 terminal (`MetaTrader5` installed), use `--source local-mt5` to pull deeper broker bar history (e.g., `--bars 3000` or more):

```bash
python run_deployed_backtest.py --source local-mt5 --bars 3000 --warmup-bars 300 --ablation
```

---

## 4. Running 4-Mode Ablations (`--ablation`) & Kernels (`--eval-kernel`)

Compare how each production guardrail layer affects Net Pips, Expectancy (Pips), Profit Factor, Max Drawdown (Pips), Total R, Win Rate, Sharpe, Trade Count, and Guard Blocks side-by-side:

```bash
python run_deployed_backtest.py \
  --source files \
  --data-dir /path/to/fx_data \
  --ablation \
  --eval-kernel fast
```

- `deployed` (`v5.0.11`): Full live stack (Guards 1–10 + 20-slot controller + smart conviction ranking + lot tapering + cluster room-making + `1/3x` equal-1R sizing).
- `v509-binary`: Guards 1–10 + 20-slot controller + standard 50% room-making, **without** smart ranking/tapering/cluster cuts.
- `v502-shield`: Guards 1–8 + 20-slot controller, **without** Guard 9/10 correlation & currency caps.
- `v500-raw`: Unconstrained 30-strategy `1x` baseline (no Guards 1–10, 30 slots).

### Choosing `--eval-kernel`
- `--eval-kernel fast` *(default)*: Precomputes full-era causal indicator arrays per symbol/strategy once and replays bar-by-bar with bit-exact parity (`< 1e-4` tol) to `exact_window` at ~100x speed.
- `--eval-kernel exact_window`: Rebuilds the rolling 3,000-bar `build_symbol_m15_bundle` slice on every closed bar identically to `mt5_live_runner.py` (useful for spot-checking short datasets).

---

## 5. Parameter Tweaks & Sensitivity Sweeps (`--override` & `--config`)

Test "small changes" safely without editing `deployed_config.json`:

```bash
# Relax Guard 9 net currency slots to ±4 and extend Guard 10 timing cooldown to 45m
python run_deployed_backtest.py \
  --source files --data-dir /path/to/fx_data \
  --override max_net_currency_slots=4 \
  --override corr_timing_cooldown_minutes=45

# Test v5.0.11 without lot tapering, with fixed $10k calibration (no compounding)
python run_deployed_backtest.py \
  --source files --data-dir /path/to/fx_data \
  --override enable_lot_tapering=false \
  --no-compounding

# Test 1x risk scaling (lot_divisor=1.0) vs default 1/3x (lot_divisor=3.0), disabling extra ECN friction
python run_deployed_backtest.py \
  --source files --data-dir /path/to/fx_data \
  --override lot_divisor=1.0 \
  --no-friction

# Provide a custom full JSON config instead of modifying deployed_config.json
python run_deployed_backtest.py --source files --data-dir /path/to/fx_data --config ./my_experiment.json
```

See Section 5 of [`DEPLOYMENT_DIFFERENCES.md`](DEPLOYMENT_DIFFERENCES.md) for the complete table of valid `--override` keys.

---

## 6. Interpreting Scorecards & Output Artifacts

Per project quantitative standards (`AGENTS.md` Rules 4, 7, and 8), **every console scorecard, CSV table, JSON summary, and Excel sheet reports strictly in Pips and R-Multiples** (never dollar PnL) and always includes all 30 strategies (0-trade models included with `0` trades and `0.0` pips).

### Console Scorecard Sections
1. **Portfolio Group Overview**:
   - **`All 30 Strategies`**: Complete active deployed fleet across all 8 pairs.
   - **`Top 15 Realized Group`**: Top 15 strategies ranked by realized simulation Sharpe (tie-break: Net Pips, Sortino).
   - **`Top 15 Conviction Group`**: Top 15 strategies ranked by pre-trade out-of-sample deployed conviction score (`compute_signal_conviction_score`: Holdout Calmar, PF, Annual Return, Diversified-8/Non-Overlapping tags).
   - **`Non-Overlapping 18`** & **`Diversified 8`**: Official structural subsets from `PORTFOLIO_10YR_REPORT.json`.
   - Metrics reported: `Trades`, `Win %`, `Net Pips`, `Gross Gain (pips)`, `Gross Loss (pips)`, `Exp (Pips)`, `PF`, `Max DD (pips)`, `Total R`, `Exp (R)`, `Sharpe`, `Sortino`, `Calmar`.
2. **Guardrail & Smart Placement Audit**:
   - Counts for Guards `1–10` (`FRIDAY_CHOP_CUTOFF`, `LONDON_FADE_GUARD`, `POST_SL_SYMBOL_COOLDOWN`, `SYMBOL_CAP`, `CLONE_THESIS_GUARD`, `DAILY_STRATEGY_CAP`, `STRATEGY_CANDLE_COOLDOWN`, `SYMBOL_CANDLE_COOLDOWN`, `CURRENCY_NET_CAP`, `CURRENCY_GROSS_CAP`, `CORR_ADVERSE_DRAWDOWN`, `CORR_TIMING_COOLDOWN`, `CORR_CLUSTER_CAP`), controller capacity (`ACCEPTED_DIRECT`, `ACCEPTED_ROOM_MADE`, `QUEUED_UNDER_50PCT`), and v5.0.10 smart actions (`[SMART RANKER]`, `[SMART TAPER]`, `[CLUSTER ROOM CUT]`).
3. **Per-Symbol Breakdown**: Net Pips, Exp (Pips), PF, Max DD (Pips), Total R, Win % across all 8 active pairs.
4. **Full 30-Strategy Table**: Every strategy S01–S30 sorted by Sharpe descending (`0`-trade strategies faithfully preserved).

### Written Artifacts (`--out-dir`, default `./results`)
- `deployed_backtest_trades_<mode>.csv` — Trade-by-trade execution log (strategy, symbol, side, era, entry/exit timestamps & prices, lots, SL/TP pips, Net Pips, R-Multiple, exit reason, taper scale, conviction score).
- `deployed_backtest_strategy_matrix_<mode>.csv` — All 30 strategies sorted by Sharpe desc with pure-Pip & R metrics (`0`-trade rows preserved).
- `deployed_backtest_summary_<mode>.json` — Complete machine-readable summary, Top 15 & structural groups, per-era breakdown, per-symbol breakdown, and guard/smart-placement audit.
- `deployed_backtest_report_<mode>.xlsx` — Optional multi-sheet Excel workbook (written cleanly if `openpyxl` is installed; skipped gracefully otherwise).
- When `--ablation` is passed: writes per-mode artifacts above **plus** `deployed_backtest_ablation_comparison.csv` and `deployed_backtest_ablation_comparison.json`.

---

## 7. Package Verification

Run the isolated verification suite (zero mutations to parent `H1-ONLINE/data/`):

```bash
# Offline isolation + fast/exact_window kernel parity + ablation + era reset + CLI e2e checks
python verify_package.py --verbose

# Include live Azure bridge integration check
python verify_package.py --live-bridge --verbose
```
