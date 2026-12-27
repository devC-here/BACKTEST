---
project_id: "trd-backtest-engine"
name: "BACKTEST (High-Speed Tick Engine & 10-Year Strategy Discovery Platform)"
folder: "TRD/MODELS GENERATIONS/BACKTEST"
category: "Trading & Crypto"
tags: ["tick-backtester", "numba", "quantitative-research", "multi-asset", "kaggle-cloud", "meta-labeling", "causality"]
status: "Active"
priority: "High"
tech_stack: ["Python", "Numba", "NumPy", "PyArrow", "Pandas", "SciPy", "DuckDB", "Polars", "Optuna", "Plotly", "ta"]
git_repo: true
git_remote: "https://github.com/devC-here/BACKTEST.git"
related_or_duplicate_of: ["TRD/MODELS GENERATIONS/H1-ONLINE", "TRD/MODELS GENERATIONS/DUCKASCOPY-DOWNLOAD"]
entrypoints: ["tick_engine/run_backtest.py", "ta_edge_sop/symbol_miner_10yr.py", "ta_edge_sop/v53_deploy_engine.py", "live_regime_filter.py", "MARKET_REGIME_SYSTEM.py", "trade_controller.py", "tools/eurusd_volatility_gui.py"]
ports: []
last_modified: "2026-12-27"
---

# BACKTEST (High-Speed Tick Engine & 10-Year Strategy Discovery Platform)

> **Governance:** [AGENTS.md](./AGENTS.md) · **Local Rules:** [.agents/rules/quant_trading_rules.md](./.agents/rules/quant_trading_rules.md) · **Workspace Map:** [TRD.map.md](../../../.agents/maps/TRD.map.md) · **Git:** `main` (`7535dd6`) -> `BACKTEST.git`

## Overview & Goal

Institutional, Numba JIT-accelerated (`~34.6M ticks/sec`), strictly causal raw-tick backtesting and 10-year strategy discovery platform feeding `H1-ONLINE` live MetaTrader 5 deployment. Spans core Bid/Ask tick matching (`tick_engine/`), reusable causal TA/multi-asset/meta-labeling/payoff engines (`ta_edge_sop/`), Kaggle cloud wave dispatchers/harvesters (`scripts/` & `kaggle_runs/`), microstructure analytics (`data_engineering_suite/`), split registries (`data_splits/`), and versioned production fleets from `v5.0` through `v5.4_streak_lab`.

## Architecture & Subfolder Map

### Core Engine, Research & Tooling Subfolders

| Subfolder | Docs | Contents & Role |
| :--- | :--- | :--- |
| `.agents/` | [ABOUT.md](./.agents/ABOUT.md) | Workspace rules (`quant_trading_rules.md`), `ta-agent-fleet` skill, and `argon4_mcp_server.py` |
| `tick_engine/` | [ABOUT.md](./tick_engine/ABOUT.md) | Protected Numba tick engine (`core/`, `quality/`, `reporting/`, `strategies/`, `stress/`, `tests/`) |
| `ta_edge_sop/` | [ABOUT.md](./ta_edge_sop/ABOUT.md) | Causal TA core, payoff/white-box/cross-market/v5.3 engines, `agents/`, `four_frontiers/` (29 `.py`), `lib/` (5 `.py`), `swarm_families/` (21 `.py`) |
| `scripts/` | [ABOUT.md](./scripts/ABOUT.md) | 59 Python CLI dispatchers, harvesters, evaluators, portfolio simulators & handoff builders |
| `data_engineering_suite/` | [ABOUT.md](./data_engineering_suite/ABOUT.md) | 29 Python microstructure analytics, alternative bars, discovery & 7-gate stress scripts |
| `data_splits/` | [ABOUT.md](./data_splits/ABOUT.md) | `clean_weeks_registry.json`, Centered 100/100/100 split manifests (`14` FX assets) & generator |
| `docs/` | [ABOUT.md](./docs/ABOUT.md) | SOPs, audit reports, MCP guides, 80-champion `.xlsx` catalog (skips 1 protected credential doc) |
| `tests/` | [ABOUT.md](./tests/ABOUT.md) | 14 pytest files covering Gate-0/prefix-invariance, dispatchers, stocks & portfolio reports |
| `tools/` | [ABOUT.md](./tools/ABOUT.md) | Volatility GUI, `DIRECT_SCRIPT_URLS` generator & remote VM `.bat` launchers |
| `sop/` | [ABOUT.md](./sop/ABOUT.md) | Bias/dual-validation methodology manuals, `run_symbol_sop_audit.py` & `verify_zero_bias_harness.py` |
| `kaggle_runs/` | [ABOUT.md](./kaggle_runs/ABOUT.md) | 4-slot kernel bundles & harvested parquets (`wave9_payoff/`, `wave10_whitebox/`, `wave11_m15_panel/`, `wave12_indices_half_sl/`, `wave14_idx_giveback/`) |
| `scratch/` | [ABOUT.md](./scratch/ABOUT.md) | **Summary-only** cold/ephemeral staging (`135` dirs, `14` files top-level; never recurse blindly) |

### Versioned Fleets & Deployed Snapshots (Sibling Docs)

| Subfolder | Docs | Contents & Role |
| :--- | :--- | :--- |
| `deployed_v5_backtest/` | [ABOUT.md](./deployed_v5_backtest/ABOUT.md) | Reproducible `v5.0.11`/`v5.0.12` 10-yr deployed fleet backtest harness & results (`16` root items) |
| `deployable_10yr_fleet/` | [ABOUT.md](./deployable_10yr_fleet/ABOUT.md) | Consolidated 10-yr deployable fleet manifest, strategies, symbol & TA wave reports (`6` root items) |
| `v5.0/` | [ABOUT.md](./v5.0/ABOUT.md) | `v5.0` FX + macro + Four Frontiers manifests, strategies & wave reports (`11` root items) |
| `v5.1/` | [ABOUT.md](./v5.1/ABOUT.md) | `v5.1` multi-asset expansion, `backtest_results/`, `backtest_results_backtest2/`, `rejected_overlap/` (`12` root items) |
| `v5.2/` | [ABOUT.md](./v5.2/ABOUT.md) | `v5.2` payoff engineering, white-box meta v1/v2, cross-market & indices half-SL reports (`20` root items) |
| `v5.3/` | *(locked — no `ABOUT.md`)* | **IMMUTABLE** 67-file release locked by `v5.4_streak_lab/v53_lock_guard.py` (`V53_IMMUTABLE_LOCK_MANIFEST.json`) — see § `v5.3/` below |
| `v5.4_streak_lab/` | [ABOUT.md](./v5.4_streak_lab/ABOUT.md) | Immutable v5.3-locked streak/giveback research lab & Wave 14 dispatcher (`7` root items) |

### Immutable `v5.3/` Release Tree (DO NOT ADD/MODIFY ANY FILE INSIDE `v5.3/`)

`v5.4_streak_lab/v53_lock_guard.py` enforces an exact non-bytecode file-set check (`expected_v53_tree_count: 67`) against `v5.4_streak_lab/V53_IMMUTABLE_LOCK_MANIFEST.json` — creating even an `ABOUT.md` inside `v5.3/` raises `V53LockViolationError` and breaks `v5.4_streak_lab` runners. Contents (`6 + 1 + 60 = 67` files):

- **Root manifests & docs (`6` files)**: `DEPLOYED_FLEET_MANIFEST.json`, `FLEET_MANIFEST.json`, `PORTFOLIO_10YR_REPORT.json`, `README.md`, `V5_3_DEPLOYMENT_HANDOFF.md`, `deployed_config.json`.
- **`models/` (`1` file)**: `V53_META_AND_CROSS_FILTERS.json`.
- **`strategies/` (`15` symbol dirs, `60` `.py` files)**: `AUDJPY`, `AUDUSD`, `DJI30`, `EURJPY`, `EURUSD`, `FRXEUR`, `GBPJPY`, `GBPUSD`, `GER40`, `HKXHKD`, `SPXUSD`, `UKXGBP`, `USDCAD`, `USDCHF`, `XAUUSD`.
- For full staged strategy-level docs on the unlocked mirror, see `../H1-ONLINE/v5.3/ABOUT.md`.

## Core Files & Key Symbols (Root)

| File | Size / Lines | Key Symbols / Contents | Role |
| :--- | :---: | :--- | :--- |
| `live_regime_filter.py` | 20,276 B (546 L) | `LiveMarketRegimeFilter(compute_metrics, classify_regime, precompute_m15_regimes, evaluate_at_timestamp, evaluate_live_permission)`; `__main__` | Live 5-state market regime & archetype kill-switch engine |
| `MARKET_REGIME_SYSTEM.py` | 58,801 B (1,557 L) | Classes: `MarketRegimeClassifier`, `LiveMarketRegimeFilter`; Funcs: `normalize_symbol`, `normalize_strategy_id`, `make_registry_key`, `normalize_archetype`, `normalize_session_name`, `to_utc_timestamp`, `to_utc_ms`, `classify_utc_session`, `get_session_clock_hours`, `evaluate_session_match`, `resolve_strategy_profile`, `evaluate_permission_from_metrics`; `__main__` | All-in-one v5.0 market regime & kill-switch export |
| `trade_controller.py` | 34,700 B (769 L) | Classes: `Trade(timeout_timestamp_ms, is_timed_out, is_in_profit, is_in_loss, update_price, ...)`, `TradeController(open_trade_count, has_free_slot, on_tick, on_new_signal, _close_position, ...)`; `run_demonstration`; `__main__` | Concurrency & risk governor trade controller |
| `mcp_config.json` | 278 B | `mcpServers.argon4-bridge` -> `.agents/argon4_mcp_server.py` | Local MCP bridge configuration |
| `requirements.txt` | 155 B | `numpy`, `numba`, `pyarrow`, `pandas`, `scipy`, `duckdb`, `polars`, `plotly`, `ta`, `optuna`, `openpyxl` | Platform Python dependencies (`.venv`) |
| `AGENTS.md` | 2,227 B (19 L) | `/swarm`, cloud compute & protected-asset rules | Auto-applied repo rules (**do not modify**) |
| `README.md` | 11,619 B (224 L) | Engine specs, execution rules & legacy CLI quickstart | Legacy high-level overview |
| `DIRECT_SCRIPT_URLS.{json,md}` | 65 KB / 28 KB | Script URL index | Generated by `tools/generate_direct_script_urls.py` |
| `LIVE_DEPLOYMENT_REGIME_SPECIFICATION_AND_FORMULAS.md` | 6,340 B (87 L) | 5-state regime formulas | Live deployment regime specification (v5.0) |
| `MARKET_REGIME_SYSTEM_GUIDE.md` | 7,770 B (121 L) | Agent guide | Regime & archetype kill-switch guide (v5.0) |
| `MARKET_REGIMES_MATHEMATICS_AND_KILL_SWITCH_AUDIT.md` | 12,669 B (130 L) | Math & empirical audit | Regime math & kill-switch audit |
| `NEW_CHAT_HANDOFF_2026_12_01.md` | 9,983 B (81 L) | Handoff memo | TRD v5.0 10-year FX discovery handoff |
| `TRI_ASSET_COMPUTE_SETUP_AND_SOP.md` | 9,715 B (128 L) | Compute SOP | Hybrid CPU-first compute setup & SOP |
| `PROMPT_HISTORY_AND_CHANGELOG.md` / `*_EDGE_ONLY.md` | 655 KB / 693 KB | Historical turn ledgers | Append-only history (do not bulk-read into context) |

## Run / Test / Deploy Commands

```powershell
# Always enforce single-threaded BLAS on the 7.28 GB local laptop:
$env:OPENBLAS_NUM_THREADS="1"; $env:MKL_NUM_THREADS="1"; $env:OMP_NUM_THREADS="1"

# Core tick engine unit tests & 1M-tick benchmark:
.venv\Scripts\python.exe tick_engine/run_backtest.py --test
.venv\Scripts\python.exe tick_engine/run_backtest.py --benchmark

# Causality, miner, dispatcher & report verification suite (14 pytest files):
.venv\Scripts\python.exe -m pytest tests/ -q

# Self-tests on payoff, white-box features & v5.3 deployment engine:
.venv\Scripts\python.exe ta_edge_sop/payoff_engineering.py --self-test
.venv\Scripts\python.exe ta_edge_sop/whitebox_meta_features.py --self-test
.venv\Scripts\python.exe ta_edge_sop/v53_deploy_engine.py --self-test
```

## Agent Guardrails & Relationships

- **Protected Assets**: NEVER modify `tick_engine/core/engine.py`, `tick_engine/run_backtest.py`, or `AGENTS.md`.
- **Permanent Exclusions**: `USDJPY`, `USATECHIDXUSD` (and `NSXUSD` in v5.1/index suites).
- **Strict Causality & Holdout Quarantine**: Right-closed causal bars (`closed='right', label='right'`), zero `.bfill()`, `0` Gate-0 violations; never stitch `era_2015_2019` (`w81..180` holdout) and `era_2021_2026` (`w101..200` holdout); never relax `1.30x` spread + `0.35p` slip stress gates.
- **Secrets & Ignored Paths**: Never read `.kaggle_accounts/`, `ta_edge_sop/kaggle_accounts.py`, `docs/AZURE_VM_CREDENTIALS.md`, or `.env`/token files. Never recurse into `scratch/`.
- **Cloud Offload & Local RAM Cap**: Offload heavy tick runs, sweeps, and multi-year parquets to Kaggle cloud compute (`k1` single-account compliance per global rule; see `AGENTS.md` for historical `K1..K5` architecture).
- **PowerShell 5.1 & Encoding**: No `&&`, `||`, or `Join-String`; write UTF-8 without BOM.
- **Live Upstream Coupling**: Promoted artifacts flow from `v5.0/`–`v5.3/` into sibling `../H1-ONLINE/` (Azure MT5 production; see `../H1-ONLINE/AGENTS.md`).
