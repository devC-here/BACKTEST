# `ta_edge_sop/` — Strictly Causal TA Edge Discovery, Payoff, Meta-Labeling & v5.3 Engine

## Purpose & Role

Core quantitative research and deployment library driving `BACKTEST/` v5.0–v5.3: provides the shared causal TA math & holdout-quarantined loader (`ta_core.py`), the 20-workload intraday strategy library (`intraday_families_10yr.py`), the symbol-by-symbol tri-accelerator miner (`symbol_miner_10yr.py`), Wave 9 payoff engineering (`payoff_engineering.py`), Wave 10 white-box meta-labeling (`whitebox_meta_features.py`, `whitebox_meta_models.py`), Wave 11 cross-market anticipation (`cross_market_patterns.py`), and the unified v5.3 deployment engine (`v53_deploy_engine.py`).

## Key Subfolders

| Subfolder | Files | Role |
| :--- | :---: | :--- |
| [`agents/`](agents/ABOUT.md) | 1 `.json` | Roster & charter (`FLEET_ROSTER.json`) for the 6-specialist TA fleet and Waves 10–34 combo catalog |
| [`four_frontiers/`](four_frontiers/ABOUT.md) | 29 `.py` | Multi-pair RV, tick microstructure, multi-asset, equity indices, US stocks, Dukascopy macro miners, portfolio allocator & live execution bridge |
| [`lib/`](lib/ABOUT.md) | 5 `.py` | Shared reusable causal indicators, execution/grid helpers, causality validator, and Kaggle wave helpers |
| [`swarm_families/`](swarm_families/ABOUT.md) | 21 `.py` | Modular strictly-causal 10-year FX strategy families (`AX_01..ZX_03`) |

## Core Files & Key Symbols

| File | Lines | Key Symbols / CLI Flags | Inputs / Outputs & Role |
| :--- | :---: | :--- | :--- |
| `__init__.py` | 2 | Package docstring | Marks `ta_edge_sop` package |
| `ta_core.py` | 2,121 | `ema`, `er`, `sma`, `rolling_std`, `rolling_max`, `rolling_min`, `atr`, `rsi`, `adx_di`, `adx`, `stoch_kd`, `macd`, `cci`, `williams_r`, `donchian_prev`, `supertrend`, `ichimoku_causal`, `compute_causal_week_end`, `max_sl_pips_for_symbol`, `resolve_symbol_vault_dir`, `ensure_disc_m5_cache`, `load_symbol_tf_segments`, `build_dynamic_exit_signals` (`_v2`/`_v3`), `compute_account_metrics`, `grade_dual_era_viability`, `evaluate_ta_candidate`, `smoke_test_rendered_strategy`, `load_existing_fleet_seeds`, `max_same_symbol_seed_overlap_pct` | Shared causal TA math, segment-isolated Discovery loader (`SegA` `w1..100`, `SegB` `w201..300`), 4-subwindow grader, Gate-0 truncation smoke tester, and seed-overlap dedup |
| `intraday_families_10yr.py` | 3,253 | `resolve_family_code`, `precompute_family_indicators`, `build_family_grid`, `compute_family_raw_entries`, `compute_family_signals`, `render_standalone_strategy`, `build_m15_component_arrays` (`_v2`), `compute_composite_m15_signals` (`_v2`), `render_composite_strategy` (`_v2`) | 20-workload strictly causal intraday strategy library + standalone/composite strategy renderer |
| `symbol_miner_10yr.py` | 2,443 | `main`; flags `--symbol`, `--family`, `--families`, `--timeframes`, `--max-holdout-finalists`, `--workers`, `--out-dir`, `--compose` | Symbol-by-symbol 10-year tri-accelerator (CPU+GPU+TPU) miner and single-shot holdout certifier |
| `payoff_engineering.py` | 1,840 | `resolve_arch_idx`, `run_payoff_engine_signals`, `run_payoff_engine`, `run_all_payoff_architectures`, `run_self_test`, `main`; flag `--self-test` | Wave 9 Numba-accelerated tick-exact multi-tranche payoff engineering engine |
| `whitebox_meta_features.py` | 1,112 | `build_chunk_causal_context`, `extract_entry_features_for_trades`, `compute_causal_trade_state_features`, `run_self_test`, `main`; flag `--self-test` | Wave 10 strictly causal entry/trade-state feature extractor for white-box meta-labeling |
| `whitebox_meta_models.py` | 2,313 | Classes: `WhiteBoxPreprocessor`, `BaseWhiteBoxModel`, `M1L2LogisticMeta`, `M2L1HuberExpectedR`, `M3MonotonicGamEbm`, `_TreeNode`, `M4ShallowInterpretableTree`, `M5RuleFitSparse`, `M6FrictionVolHeuristic`, `FittedMetaBundle`, `SizingPolicy`; Funcs: `canon_asset_class`, `build_discovery_era_folds`, `fit_and_cv_meta_model`, `calibrate_sizing_policy`, `roc_auc_score_np`, `pr_auc_score_np`, `brier_score_np`, `calibration_table_5bin`, `confusion_matrix_veto`, `spearman_ic_np`, `decile_lift_table`, `stationary_weekly_block_bootstrap`, `whites_reality_check_p`, `evaluate_predictions_diagnostics` | Wave 10 pure-NumPy/SciPy interpretable meta-labeling models, CV, calibration, bootstrap, and White's Reality Check diagnostics |
| `cross_market_patterns.py` | 1,585 | `build_panel_symbol_contexts`, `extract_cross_bar_features`, `compute_quarantined_peer_sl_features`, `extract_cross_features_from_panel`, `mine_repeatable_bad_entry_patterns`, `apply_top_cluster_rules_mask`, `evaluate_patterns_on_holdout` | Wave 11 strictly causal cross-symbol anticipation engine and repeatable bad-entry miner |
| `v53_deploy_engine.py` | 1,965 | Classes: `OrderPlan(to_dict)`, `GuardResult`, `VetoResult`, `V53DeploymentEngine(list_profiles, get_profile, resolve_sl_multiplier, resolve_max_lot)`; `main`; flags `--self-test`, `--require-full` | v5.3 unified multi-asset deployment engine combining profiles, SL multipliers, max-lot guards, and vetoes |
| `kaggle_accounts.py` | 11,136 B | `[PROTECTED SECRET/ACCOUNT MODULE — DO NOT READ]` | Name flagged as account/credential helper; unread by policy |
| `README_SOP.md` | 88 L | Partition table, invariants, Waves 1–34 roster, PowerShell commands | Canonical TA Edge Discovery SOP guide (notes historical scripts listed in SOP doc may reside outside current checkout) |

## Governing AGENTS.md Rules

- **Reuse `ta_edge_sop.lib`**: import causal indicators, `ensure_base_ind`, `dispatch_family_signals`, `verify_family_causality`, and `smoke_test_rendered_strategy` rather than duplicating boilerplate (see [`../.agents/rules/quant_trading_rules.md`](../.agents/rules/quant_trading_rules.md)).
- **Holdout Quarantine**: miners must only read Discovery segments (`era_2015_2019`: `w1..80` + `w181..261`; `era_2021_2026`: `w1..100` + `w201..300`) and never snoop Holdout (`w81..180` / `w101..200`).
- **Exclusions & Safety**: permanently exclude `USDJPY` and `USATECHIDXUSD`; never read or echo credential/account module internals (`kaggle_accounts.py`, `.kaggle_accounts/`).
- Governed by [`../AGENTS.md`](../AGENTS.md).
