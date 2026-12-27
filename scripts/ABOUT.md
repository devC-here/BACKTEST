# `scripts/` — Cloud Dispatchers, Evaluators, Portfolio Simulators & Builders

## Purpose & Role

Contains all `59` operational Python CLI scripts orchestrating `BACKTEST/`: Kaggle dataset packaging & code sync, multi-wave strategy discovery dispatch/harvest (`v5.0`–`v5.2`, indices, stocks, macro, multi-pair), blind-holdout portfolio simulators & payoff/meta-labeling/cross-market evaluators, v5.1/v5.3 deployment handoff builders, strategy certification harnesses, and turn/git changelog utilities.

## Core Files & Key Symbols

### A. Portfolio Builders, Deployment Handoffs & Certification (`10` scripts)

| Script | Lines | Key Functions / Classes | CLI Flags | Role |
| :--- | :---: | :--- | :--- | :--- |
| `build_10yr_discovery_m15.py` | 199 | `main` | `--push`, `--publish` | Builds `trd-10yr-discovery-m15` (14 `<SYM>_disc_m15.parquet` files) on Kaggle |
| `build_10yr_portfolio_report.py` | 265 | `main` | — | Multi-pair 10-year blind holdout portfolio verifier |
| `build_v51_deployment_handoff.py` | 1,219 | `is_forbidden_key`, `sanitize_zero_dollar_tree`, `assert_zero_dollar_tree`, `build_deployed_config`, `build_deployed_fleet_manifest`, `build_handoff_markdown` | `--root-dir`, `--v51-dir` | v5.1 zero-dollar deployment config, non-overlapping manifest & handoff builder |
| `build_v51_portfolio_report.py` | 1,030 | `resolve_asset_class`, `normalize_strategy_record`, `audit_missing_tr_arrays`, `sync_manifest_from_wave_reports`, `verify_manifest_disk_and_compile`, `verify_gate0_causality` | `--sync-manifest`, `--skip-gate0` | v5.1 multi-asset 10-year blind holdout portfolio builder & manifest syncer |
| `build_v53_deployment_handoff.py` | 2,109 | `is_forbidden_key`, `sanitize_zero_dollar_tree`, `assert_zero_dollar_tree`, `build_broker_symbol_presets`, `run_all_exact_simulations`, `build_strategy_records` | `--root-dir`, `--v53-dir`, `--verify-only`, `--require-strategies` | v5.3 production config, manifests, 10-yr report & handoff builder |
| `certify_strategy.py` | 421 | `load_strategy_module`, `evaluate_week_causal`, `certify_strategy` | `--strategy`, `--symbol`, `--mode`, `--candidates` | Institutional strategy certification CLI runner |
| `compile_four_frontiers_master_report.py` | 732 | `compile_master_report`, `main` | `--out`, `--skip-live-gate0` | Four-Frontiers master experiment report compiler |
| `run_plan4_portfolio_and_bridge.py` | 464 | `make_synthetic_fx_ticks`, `run_live_bridge_verification`, `main` | — | Plan 4 benchmark & live execution bridge end-to-end runner |
| `verify_strategy_candidate.py` | 458 | `verify_truncation_causality`, `load_fleet_models`, `compute_redundancy_against_fleet`, `verify_candidate_strategy` | `--strategy`, `--symbol`, `--fleet-manifest`, `--output-dir`, `--require-stress-5of5`, `--fast-fail-holdout` | Independent red-team & Gate-0 truncation / stress / redundancy verifier |
| `git_checkpoint.py` | 259 | `generate_visual_tree`, `load_fleet_roster`, `run_cmd`, `update_changelog`, `main` | `--prompt`, `--summary`, `--version`, `--no-commit` | Project tree & changelog checkpoint generator (do not auto-commit during doc-only passes) |

### B. v5.1 / v5.2 Portfolio Simulators & Wave Evaluators (`7` scripts)

| Script | Lines | Key Functions / Classes | CLI Flags | Role |
| :--- | :---: | :--- | :--- | :--- |
| `simulate_v51_backtest2_forward.py` | 651 | `run_backtest2_forward_simulation`, `render_backtest2_markdown`, `main` | `--results-dir`, `--manifest-path`, `--lot-divisor` | Forward OOS portfolio simulator (`backtest-2`: Oct 4 – Dec 11, 2026) |
| `simulate_v51_deployed_portfolio.py` | 1,538 | `PortfolioExperimentConfig`; `sanitize_zero_dollar_obj`, `assert_zero_dollar_tree`, `load_raw_trades_csv`, `load_era_spans_json`, `extract_currency_pair`, `compute_span_years_for_symbols` | `--input-1x`, `--input-stress13x`, `--spans-json`, `--out-dir`, `--report-md`, `--lot-divisor` | Event-driven multi-asset portfolio simulator & prop-challenge evaluator |
| `simulate_v52_payoff_portfolio.py` | 1,718 | `load_era_spans_flexible`, `inspect_parquet_passes`, `load_pass_dataframe`, `compute_raw_payoff_stats`, `evaluate_raw_distributions`, `select_discovery_routing_maps` | `--input-parquet`, `--era-spans`, `--out-json`, `--out-md`, `--self-test` | Wave 9 v5.2 payoff-engineered portfolio & prop evaluator |
| `evaluate_v52_whitebox_meta.py` | 1,607 | `load_era_spans_flexible`, `inspect_parquet_passes`, `load_pass_dataframe_with_state`, `compute_missingness_audit`, `run_v52_whitebox_evaluation`, `run_self_test` | `--input-parquet`, `--era-spans`, `--out-formulas`, `--out-json`, `--out-md`, `--n-boot`, `--embargo-days`, `--self-test` | Wave 10 white-box meta-labeling evaluator & portfolio gate |
| `evaluate_v52_whitebox_meta_v2.py` | 2,535 | `V2M1PayoffWeightedLogistic`, `V2M3MonotonicGamC7`, `V2SizingPolicy`, `V2FittedBundle`; `reconstruct_ger40_atr_norm`, `load_pass_dataframe_v2`, `calibrate_v2_sizing_policy`, `fit_and_cv_v2_spec` | `--input-parquet`, `--era-spans`, `--out-formulas`, `--out-json`, `--out-md`, `--n-boot`, `--embargo-days`, `--self-test` | Wave 10 v2 white-box meta-labeling evaluator (payoff-weighted + monotonic GAM) |
| `evaluate_v52_cross_bad_entries.py` | 1,679 | `PerClusterRwlogBundle`; `run_v52_cross_bad_entries_evaluation`, `run_self_test`, `build_arg_parser`, `main` | `--trades-parquet`, `--panel-parquet`, `--era-spans`, `--out-rules`, `--out-json`, `--out-md`, `--n-boot`, `--embargo-days` | Wave 11 cross-symbol anticipation & repeatable bad-entry evaluator |
| `evaluate_v52_indices_half_sl.py` | 2,171 | `W12SizingPolicy`, `W12PerClusterBundle`; `inspect_idx_variants_parquet`, `load_idx_variant_df`, `load_base_pass_with_cross`, `build_hybrid_pass_dataframe`, `calibrate_w12_policy`, `audit_index_sl_variants` | `--trades-parquet`, `--idx-variants-parquet`, `--panel-parquet`, `--era-spans`, `--out-formulas`, `--out-json`, `--out-md`, `--n-boot` | Wave 12 hybrid fleet tight-SL indices evaluator |

### C. v5.2 & K1 Overnight Wave Dispatchers (`16` scripts)

| Script | Lines | Key Functions | CLI Flags | Role |
| :--- | :---: | :--- | :--- | :--- |
| `dispatch_k1_v52_payoff_10yr.py` | 2,028 | `load_v52_fleet_metadata`, `build_slot_bundle`, `validate_slot_bundle`, `dry_run_wave9`, `push_wave9` | `--dry-run`, `--push`, `--skip-sync`, `--status`, `--harvest`, `--slots` | Wave 9 payoff engineering 4-slot dispatcher & harvester |
| `dispatch_k1_v52_whitebox_10yr.py` | 2,255 | `load_v52_60strat_fleet_metadata`, `build_slot_bundle`, `validate_slot_bundle`, `dry_run_wave10`, `push_wave10`, `status_wave10` | `--dry-run`, `--push`, `--skip-sync`, `--status`, `--harvest`, `--slots` | Wave 10 white-box meta-labeling 4-slot dispatcher & harvester |
| `dispatch_k1_v52_m15_panel_10yr.py` | 1,885 | `render_kernel_source`, `build_slot_bundle`, `validate_slot_bundle`, `self_test_wave11`, `dry_run_wave11`, `push_wave11` | `--self-test`, `--dry-run`, `--push`, `--skip-sync`, `--status`, `--harvest`, `--slots` | Wave 11 15-symbol M15 bar+microstructure panel dispatcher |
| `dispatch_k1_v52_indices_half_sl_10yr.py` | 2,770 | `load_v52_19idx_manifest_and_sources`, `render_kernel_source`, `build_slot_bundle`, `validate_slot_bundle`, `self_test_wave12`, `dry_run_wave12` | `--self-test`, `--dry-run`, `--push`, `--skip-sync`, `--status`, `--harvest`, `--slots` | Wave 12 19-index-strategy tight-SL variant dispatcher |
| `dispatch_k1_overnight_blitz.py` | 847 | `build_slot_configs`, `stage_slots`, `cmd_dry_run`, `cmd_push`, `cmd_status`, `cmd_harvest` | `--dry-run`, `--push`, `--skip-sync`, `--status`, `--harvest` | 4-slot overnight edge-discovery blitz orchestrator |
| `dispatch_k1_wave4_overnight.py` | 592 | `build_slot_configs`, `stage_slots`, `cmd_dry_run`, `cmd_push`, `cmd_status`, `cmd_harvest` | `--dry-run`, `--push`, `--skip-sync`, `--slots`, `--status`, `--harvest` | Wave 4 overnight expansion dispatcher |
| `dispatch_k1_wave5_overnight.py` | 770 | `build_slot_configs`, `stage_slots`, `cmd_dry_run`, `cmd_push`, `cmd_status`, `cmd_harvest` | `--dry-run`, `--push`, `--skip-sync`, `--slots`, `--status`, `--harvest` | Wave 5 4-slot overnight blitz orchestrator |
| `dispatch_k1_wave6_overnight.py` | 1,042 | `build_slot_configs`, `stage_slots`, `cmd_dry_run`, `cmd_push`, `cmd_status`, `cmd_harvest` | `--dry-run`, `--push`, `--skip-sync`, `--slots`, `--status`, `--harvest` | Wave 6 4-slot overnight blitz orchestrator |
| `dispatch_k1_wave7_overnight.py` | 1,243 | `build_slot_configs`, `stage_slots`, `cmd_dry_run`, `cmd_push`, `cmd_status`, `cmd_harvest` | `--dry-run`, `--push`, `--skip-sync`, `--slots`, `--status`, `--harvest` | Wave 7 4-slot overnight blitz orchestrator |
| `dispatch_k1_wave8_fx_methods.py` | 788 | `build_slot_configs`, `stage_slots`, `cmd_dry_run`, `cmd_push`, `cmd_status`, `cmd_harvest` | `--dry-run`, `--push`, `--skip-sync`, `--slots`, `--status`, `--harvest` | Wave 8 alternative FX methods orchestrator |
| `dispatch_new3_125_k1.py` | 818 | `build_slot_bundle`, `validate_slot_bundle`, `cmd_dry_run`, `cmd_push`, `cmd_status`, `cmd_harvest` | `--dry-run`, `--push`, `--skip-sync`, `--status`, `--harvest`, `--slots` | New-3 indices (`GER40`, `STX50`, `JP225`) 125-method dispatcher |
| `dispatch_new3_compose_k1.py` | 895 | `merge_harvested_components`, `build_slot_bundle`, `validate_slot_bundle`, `cmd_dry_run`, `cmd_push`, `cmd_status` | `--dry-run`, `--push`, `--skip-sync`, `--status`, `--harvest`, `--slots` | New-3 indices compose dispatcher |
| `dispatch_new3_indices_wave.py` | 821 | `build_slot_bundle`, `validate_slot_bundle`, `cmd_dry_run`, `cmd_push`, `cmd_status`, `cmd_harvest` | `--dry-run`, `--push`, `--skip-sync`, `--status`, `--harvest`, `--wave`, `--slots` | New-3 indices wave dispatcher |
| `dispatch_new3_ix_specialist_k1.py` | 1,398 | `collect_stage1_components_payload`, `build_slot_bundle`, `validate_slot_bundle`, `cmd_dry_run`, `cmd_push`, `cmd_status` | `--stage`, `--dry-run`, `--push`, `--skip-sync`, `--status`, `--harvest`, `--slots` | `JP225` & `STX50` specialist & composite dispatcher |
| `dispatch_new6_cross_rv.py` | 379 | `cmd_dry_run`, `cmd_push`, `cmd_status`, `cmd_harvest`, `main` | `--symbols`, `--slot-plan`, `--skip-sync`, `--dry-run`, `--push`, `--status`, `--harvest` | 13-live-pair cross-FX RV dispatcher |
| `dispatch_new6_ta_wave.py` | 517 | `cmd_push`, `cmd_status`, `cmd_harvest`, `main` | `--symbols`, `--presets`, `--accel`, `--slot-plan`, `--stage1-fgt`, `--only-unpushed`, `--skip-sync`, `--push` | 6-new-symbol parallel TA/PA wave dispatcher |

### D. Multi-Asset, v5.0/v5.1 Campaign & Frontier Dispatchers (`17` scripts)

| Script | Lines | Key Functions | CLI Flags | Role |
| :--- | :---: | :--- | :--- | :--- |
| `dispatch_deployed_v5_backtest.py` | 1,949 | `compute_extended_mode_audit`, `build_inner_runner_source`, `build_campaign_kernel_bundle`, `validate_campaign_kernel_bundle`, `dry_run_campaign`, `push_campaign` | `--dry-run`, `--push`, `--skip-sync`, `--cpu-only`, `--experiments`, `--accounts`, `--status`, `--harvest` | 19-experiment 10-year deployed `v5.0.11`/`v5.0.12` campaign dispatcher |
| `dispatch_dji30_cross_index.py` | 323 | `cmd_dry_run`, `cmd_push`, `cmd_status`, `cmd_harvest`, `main` | `--accounts`, `--accel`, `--skip-sync`, `--dry-run`, `--push`, `--status`, `--harvest` | DJI30 cross-index & macro peer dispatcher |
| `dispatch_dukascopy_macro_mining.py` | 1,194 | `build_kernel_bundle`, `validate_kernel_bundle`, `dry_run_dispatch`, `push_dispatch`, `status_dispatch`, `harvest_dispatch` | `--wave`, `--k1-only`, `--assets`, `--modes`, `--timeframes`, `--cpu-only`, `--sync`, `--dry-run` | Dukascopy macro & equity mining dispatcher |
| `dispatch_macro_ta_wave_10yr.py` | 1,769 | `get_default_timeframes`, `build_macro_kernel_bundle`, `validate_macro_kernel_bundle`, `dry_run_wave`, `push_wave`, `status_wave` | `--ta-id`, `--families`, `--timeframes`, `--symbols`, `--accounts`, `--target-risk-usd`, `--extra-datasets`, `--cpu-only` | 13-symbol macro & equity parallel TA/PA wave dispatcher |
| `dispatch_placement_wave.py` | 789 | `build_inner_runner_source`, `build_kernel_bundle`, `validate_kernel_bundle`, `dry_run_wave`, `push_wave`, `status_wave` | `--experiments`, `--accounts`, `--cpu-only`, `--dry-run`, `--push`, `--skip-sync`, `--status`, `--harvest` | 4-experiment placement-mode cloud wave dispatcher |
| `dispatch_plan1_multipair.py` | 506 | `dry_run_plan1`, `push_plan1`, `status_plan1`, `harvest_plan1`, `main` | `--wave`, `--dry-run`, `--push`, `--sync`, `--status`, `--harvest`, `--symbols`, `--timeframes` | Plan 1 multi-pair RV 5-kernel dispatcher |
| `dispatch_plan2_microstructure.py` | 494 | `stage_kernel_bundle`, `dry_run_plan2`, `push_plan2`, `status_plan2`, `harvest_plan2`, `main` | `--wave`, `--dry-run`, `--push`, `--sync`, `--status`, `--harvest`, `--symbols`, `--workers` | Plan 2 6×2-symbol CPU microstructure dispatcher |
| `dispatch_plan3_multiasset.py` | 544 | `build_kernel_bundle`, `validate_kernel_bundle`, `dry_run_plan3`, `push_plan3`, `status_plan3`, `harvest_plan3` | `--wave`, `--assets`, `--timeframes`, `--cpu-only`, `--sync`, `--dry-run`, `--push`, `--status` | Plan 3 multi-asset Kaggle dispatcher |
| `dispatch_symbol_10yr.py` | 583 | `show_quotas`, `push_symbol`, `status_symbol`, `harvest_symbol`, `compose_symbol`, `main` | `--symbol`, `--quotas`, `--push`, `--push-batch`, `--status`, `--harvest`, `--compose` | Symbol-by-symbol 20-kernel tri-accelerator dispatcher |
| `dispatch_ta_wave_10yr.py` | 1,997 | `push_wave`, `status_wave`, `harvest_wave`, `compose_all_wave`, `build_r2_seeds`, `push_r2_surgical` | `--ta-id`, `--families`, `--timeframes`, `--symbols`, `--cpu-only`, `--push`, `--status`, `--harvest` | 14-symbol parallel TA/PA wave dispatcher |
| `dispatch_v51_backtest2_forward.py` | 997 | `build_bt2_shard_kernel_bundle`, `validate_bt2_shard_kernel_bundle`, `dry_run_backtest2`, `push_backtest2`, `status_backtest2`, `merge_harvested_bt2_shards` | `--dry-run`, `--push`, `--skip-sync`, `--status`, `--harvest`, `--accounts`, `--shards` | v5.1 forward OOS raw-tick backtester (`backtest-2`: Oct 4 – Dec 11, 2026) |
| `dispatch_v51_full10yr_backtest.py` | 1,480 | `load_v51_fleet_context`, `partition_strategies_into_shards`, `parse_accounts`, `assign_shards_to_accounts`, `build_shard_kernel_bundle`, `validate_shard_kernel_bundle` | `--dry-run`, `--push`, `--skip-sync`, `--status`, `--harvest`, `--accounts`, `--shards` | v5.1 full 10.73-yr multi-asset cloud backtest dispatcher |
| `dispatch_v51_index_focus.py` | 1,440 | `sanitize_report_obj`, `parse_stage`, `parse_symbols`, `parse_modes`, `parse_accounts`, `build_index_wave_plan` | `--stage`, `--symbols`, `--modes`, `--accounts`, `--allow-gpu`, `--workers`, `--max-overlap`, `--n-finalists` | v5.1 equity-index focus dispatcher & harvester |
| `dispatch_v51_ix_and_gen_stocks.py` | 1,531 | `sanitize_report_obj`, `parse_wave`, `parse_accounts`, `build_wave_task_catalog`, `filter_wave_tasks`, `build_wave_plan` | `--wave`, `--only`, `--accounts`, `--allow-gpu`, `--workers`, `--max-overlap`, `--n-finalists`, `--skip-sync` | v5.1 index Waves 6–7 + micro-12 + generalized stocks dispatcher |
| `dispatch_v51_multiasset_wave.py` | 1,135 | `parse_symbols`, `parse_modes`, `parse_accounts`, `default_timeframes_for_symbol`, `build_wave_plan`, `build_kernel_bundle` | `--symbols`, `--modes`, `--accounts`, `--accel`, `--timeframes`, `--workers`, `--wave-tag`, `--sync` | v5.1 multi-asset wave dispatcher & harvester |
| `dispatch_fresh_oct_dec_2026.py` | 548 | `build_fresh_specs`, `push_all_20_slots`, `monitor_once`, `main` | `--dry-run`, `--push`, `--no-sync`, `--status`, `--monitor`, `--interval-sec` | Distributed Dukascopy Oct 4 – Dec 11, 2026 downloader |
| `dispatch_macro_gdrive_chunks.py` | 258 | `push_batch`, `status_batch`, `main` | `--batch`, `--push`, `--no-sync`, `--status` | Chunked Dukascopy -> `gdrive:TRD_10YR_MACRO_VAULT` dispatcher |

### E. Dataset Packaging, Cloud Sync, Monitoring & Changelog (`9` scripts)

| Script | Lines | Key Functions | CLI Flags | Role |
| :--- | :---: | :--- | :--- | :--- |
| `dispatch_kaggle_10yr_datasets.py` | 263 | `main` | `--push-kernels` | 10-year partitioned Kaggle dataset uploader |
| `dispatch_kaggle_macro_datasets.py` | 692 | `build_kernel_bundle`, `validate_kernel_bundle`, `dry_run_macro_dispatch`, `push_macro_dispatch`, `status_macro_dispatch`, `supersede_legacy_kernels` | `--mode`, `--shards`, `--dry-run`, `--supersede-legacy`, `--push`, `--sync`, `--status`, `--harvest-audit` | Macro & equity dataset dispatcher |
| `dispatch_kaggle_merge_10yr.py` | 349 | `main` | `--push-kernels` | Isolated dual-era 10-year vault & integrity auditor |
| `monitor_macro_autobalance.py` | 1,278 | `run_cycle`, `main` | `--interval-sec`, `--once`, `--dry-run`, `--max-chunk-weeks`, `--sync` | Macro/equity 10-yr auto-rebalancing work distributor & progress logger |
| `pack_macro_datasets.py` | 416 | `pack_and_distribute`, `main` | `--symbols`, `--accounts`, `--hub-instance`, `--keep-local`, `--skip-verify` | Packs & distributes completed macro/equity symbols |
| `publish_backtest2_kaggle.py` | 306 | `main` | `--push`, `--verify` | Packs & publishes `gdrive:backtest-2` dataset |
| `reset_kaggle_connections.py` | 575 | `run_sever`, `run_verify`, `run_push_canaries`, `run_check_canaries`, `run_cleanup_canaries`, `run_probe_interactive` | `--instances`, `--sever`, `--verify`, `--push-canaries`, `--check-canaries`, `--cleanup-canaries`, `--probe-interactive` | Cleans & rebuilds Kaggle connection canaries |
| `sync_kaggle_code.py` | 298 | `collect_and_hash`, `push_code_sync`, `trigger_runners`, `main` | `--instances`, `--sync`, `--force`, `--watch`, `--interval`, `--signal` | Code sync & 1-signal runner utility |
| `record_turn.py` | 89 | `get_next_turn_number`, `record_turn`, `main` | `--prompt`, `--response`, `--changes`, `--title` | Single-file turn & prompt recorder for root changelog ledgers |

## Governing AGENTS.md Rules

- **Cloud Account Compliance**: Workspace-global rules mandate single-account **`k1`** offloading; several legacy scripts contain `--accounts` flags referencing `K1..K6` historical capacity documented in [`../AGENTS.md`](../AGENTS.md). Never read `.kaggle_accounts/` or echo credentials.
- Always keep `"is_private": true`, `"enable_internet": false`, exclude `USDJPY`/`USATECHIDXUSD` (and `NSXUSD`), and never run destructive git commands from scripts during doc/audit work.
- Set `OPENBLAS_NUM_THREADS=1; MKL_NUM_THREADS=1; OMP_NUM_THREADS=1` locally and offload heavy tick evaluations to cloud compute.
