# `deployed_v5_backtest/` — Self-Contained TRD v5.0.11 Portfolio Backtest Package

## Purpose & Role

Portable, standalone offline replay and ablation package for the deployed **TRD `v5.0.11`** 30-strategy FX fleet across 8 liquid pairs (`AUDJPY`, `AUDUSD`, `EURJPY`, `EURUSD`, `GBPJPY`, `GBPUSD`, `USDCAD`, `USDCHF`). It bundles its own vendored execution engine (`engine/`), strictly causal bar builder (`tick_engine/`), strategy families (`ta_edge_sop/`), 30 strategy modules (`strategies/`), and cloud 10-year campaign / placement-wave results (`results/`).

## Summary Statistics

- **Active version**: `v5.0.11` (`trade_prefix: "V50_"`, `strategy_engine: "v5.0"`, `deployed_config.json`)
- **Symbols**: `8` (`AUDJPY`, `AUDUSD`, `EURJPY`, `EURUSD`, `GBPJPY`, `GBPUSD`, `USDCAD`, `USDCHF`)
- **Strategy files**: `30` `.py` files (`8` single + `22` composite; Gate-0 verified `30/30` in `PORTFOLIO_10YR_REPORT.json`)
- **Manifests & configs**: `FLEET_MANIFEST.json` (`1,199,041` B, schema `trd_v5_0_deployable`, 30 strategies), `PORTFOLIO_10YR_REPORT.json` (`13,282` B, schema `trd_10yr_portfolio_v1`), `deployed_config.json` (`3,324` B, 20 keys)
- **Key markdown docs**:
  - `README.md` (`12,480` B, 217 lines) — Package guide & CLI usage
  - `DEPLOYED_V5_10YR_BACKTEST_REPORT.md` (`19,727` B, 145 lines) — Full 10-year mechanism backtest report
  - `DEPLOYMENT_DIFFERENCES.md` (`24,402` B, 213 lines) — Offline v5.0 vs deployed v5.0.11 parameter/risk differences
  - `V5_0_12_DEPLOYMENT_HANDOFF.md` (`7,828` B, 109 lines) — `v5.0.12` change specification & handoff

## Key Subfolders

| Subfolder | Role | Contents Summary |
| :--- | :--- | :--- |
| `engine/` | Core simulation, correlation guard, data loader, live parity engine, trade controller | `6` `.py` files (`ABOUT.md` inside) |
| `strategies/` | 30 standalone/composite strategy modules grouped by 8 FX pairs | `8` symbol subdirs, `30` `.py` files (`ABOUT.md` inside) |
| `ta_edge_sop/` | Vendored causal TA core & 20-workload intraday family registry | `3` `.py` files + `swarm_families/` (`7` `.py` files) |
| `tick_engine/` | Minimal vendored causal bar & config helpers (no `engine.py` inside) | `1` `.py` + `core/` (`3` `.py` files) |
| `results/` | Cloud 10-year ablation campaign & placement-mode wave outputs | `cloud_10yr_campaign/` (19 subdirs) + `placement_wave/` (4 subdirs) |

## Core Files & Key Symbols

| File | Lines / Size | Key Symbols & CLI Flags |
| :--- | ---: | :--- |
| `__init__.py` | 16 / 373 B | Package marker; `_PKG_ROOT` |
| `run_deployed_backtest.py` | 1,207 / 49,792 B | Constants: `PKG_ROOT`, `ABLATION_MODES` (`deployed`, `v509-binary`, `v502-shield`, `v500-raw`), `PLACEMENT_MODES` (`single`, `confirm_stop_25`, `pullback_limit_25`, `partial_tp_100`), `GROUP_ORDER`, `DEFAULT_8_SYMBOLS`. Key funcs: `parse_overrides()`, `parse_exclude_strategies()`, `resolve_symbols()`, `render_console_scorecard()`, `build_ablation_comparison_rows()`, `render_ablation_matrix()`, `export_ablation_artifacts()`, `build_arg_parser()`, `main(argv)`; dollar-token sanitizers (`_strip_dollar_tokens()`, `_is_forbidden_dollar_key()`, `_sanitize_tabular_record()`, `_sanitize_json_obj()`). CLI flags: `--source`, `--data-dir`, `--symbols`, `--era`, `--weeks`, `--start-date`, `--end-date`, `--bridge-url`, `--bars`, `--save-cache-dir`, `--mode`, `--ablation`, `--eval-kernel`, `--placement-mode`, `--warmup-bars`, `--no-compounding`, `--no-friction`, `--override`, `--exclude-strategies`, `--config`, `--out-dir`. |
| `verify_package.py` | 953 / 39,747 B | Constants: `PKG_DIR`, `PARENT_DIR`, `EXPECTED_8_SYMBOLS`, `SYMBOL_PROFILES`, `TICK_DTYPE`, `PARITY_TOL`, `TIMING_KEY_RE`, `DOLLAR_COL_RE`. Tests: `test_1_standalone_isolation()`, `test_2_kernel_parity()`, `test_3_guardrails_and_era_isolation()`, `test_4_cli_e2e_and_compliance()`, `test_5_live_bridge(bridge_url)`, `main(argv)`. CLI flags: `--live-bridge`, `--bridge-url`. |
| `FLEET_MANIFEST.json` | 1,199,041 B | Schema `trd_v5_0_deployable`, `fleet_version: "5.0"`, `30` strategies |
| `PORTFOLIO_10YR_REPORT.json` | 13,282 B | Schema `trd_10yr_portfolio_v1`, `gate0_verified_count: 30`, `smoke_checks` (30), `all_certified_fleet`, `non_overlapping_fleet`, `diversified_one_per_symbol` |
| `deployed_config.json` | 3,324 B | 20 keys (`active_version`, `version_major/minor/patch`, `trade_prefix`, `strategy_engine`, `strategies_manifest`, `runner_script`, `runner_module`, `symbols`) |

## Governing AGENTS.md Rules

- Keep local RAM light (`OPENBLAS_NUM_THREADS=1; MKL_NUM_THREADS=1; OMP_NUM_THREADS=1`, `workers <= 2`); offload 10-year tick evaluations to Kaggle cloud.
- Do not modify protected parent `BACKTEST/tick_engine/core/engine.py`, `USDJPY`, `USATECHIDXUSD`, or credential files.
- Package exports enforce zero literal currency/`dollar` tokens in CSV/JSON/stdout outputs (`_strip_dollar_tokens()`, `DOLLAR_COL_RE` verification in `verify_package.py`).
- PowerShell 5.1 syntax only (no `&&`/`||`, no nested double quotes in `python -c`).
