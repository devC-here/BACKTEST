# `v5.4_streak_lab/` — Wave 14 Streak-Adaptive & Giveback Research Lab

## Purpose & Role

Isolated research lab evaluating **strictly causal losing-streak mitigation overlays** (throttle / cluster brake / prop challenge simulations) and **tick-exact giveback / breakeven-lock variants** (`GB_00..GB_*`) across the 19 equity-index strategies of the locked `v5.3` release. Also houses the **immutable release lock guard** (`v53_lock_guard.py` + `V53_IMMUTABLE_LOCK_MANIFEST.json`) that protects `BACKTEST/v5.3/**`.

> [!IMPORTANT]
> **`BACKTEST/v5.3/` Immutable Lock (DO NOT Create/Modify Files Inside `v5.3/**`):**
> `v53_lock_guard.py` enforces an exact non-bytecode file-set check, byte size, SHA-256, and OS Read-Only verification over **69 protected files** (`67` files in `v5.3_tree` + `2` `v5.3_companion` deployment scripts) listed in `V53_IMMUTABLE_LOCK_MANIFEST.json`. Adding even an `ABOUT.md` inside `v5.3/**` raises `V53LockViolationError: Extra non-bytecode v5.3 files`. Consequently, `BACKTEST/v5.3/` is intentionally documented here rather than via files inside `v5.3/`.

## Protected `BACKTEST/v5.3/` Release Summary (Read-Only Locked)

- **Fleet**: **`60` certified strategies** (`45` `<35%` non-overlapping default active + `15` optional overlapping peers) across **`15` active symbols** (`38` FX, `19` Equity Index, `3` Gold; `16` strategies at `sl_multiplier=0.50` / `1_to_4_half_sl`, `44` at `1.00` / `1_to_2_baseline`; excludes `USDJPY` and `USATECHIDXUSD`).
- **Root files (6)**: `deployed_config.json` (`41,974` B), `DEPLOYED_FLEET_MANIFEST.json` (`265,060` B, schema `trd_v5_3_deployed_fleet_dashboard_v1`), `FLEET_MANIFEST.json` (`464,797` B, schema `trd_v5_3_multiasset_deployable`), `PORTFOLIO_10YR_REPORT.json` (`874,319` B, schema `trd_v5_3_portfolio_10yr_report_v1`), `README.md` (`2,485` B), `V5_3_DEPLOYMENT_HANDOFF.md` (`9,535` B).
- **Subdirs**:
  - `v5.3/models/` (`1` file): `V53_META_AND_CROSS_FILTERS.json` (`177,835` B, schema `trd_v5_3_meta_and_cross_filters_v1`, `generated_utc: 2026-12-26T14:08:35Z`; Discovery-only frozen Wave 10/11/12 models: `M10_C7_INDICES`, `W11_RWLOG_XC8_INDICES`, `W11_RWLOG_COMB_C7_XC8_ALL60`, `W11_PER_CLUSTER_XC8`, `W12_STACK_SL050_PER_CLUSTER_XC8`, `W12_STACK_SL050_RWLOG_XC8_IDX`, plus `track_a_repeatable_rules`; `feature_sets`: `C7`, `XC8`, `COMB_C7_XC8`, `XPSL18`).
  - `v5.3/strategies/` (`15` symbol subdirs, `60` `.py` files — same roster as `v5.2/strategies/` with `v5.3.0` `sl_multiplier` and `risk_weight_mult` `__init__` validation patched into all 60 classes).
- **Headline simulated metrics (`v5.3/README.md`, `0.25%` base risk)**: default `v53_nonov_5idx14_ger40cap1_025pct` `+4,046.7R` (Cal `8.44`, DD `14.02%`), HO `1x` `+1,381.1R` (Cal `6.60`), `1.30x` stress HO `+1,200.6R` (Cal `5.57`).

## Core Files & Key Symbols (`v5.4_streak_lab/`, 6 Files)

| File | Lines / Size | Classes, Functions, Constants & CLI Flags |
| :--- | ---: | :--- |
| `V53_IMMUTABLE_LOCK_MANIFEST.json` | 19,063 B (RO) | Schema `trd_v5_3_immutable_lock_manifest_v1`. Keys: `locked_version`, `locked_utc`, `expected_v53_tree_count` (`67`), `expected_companion_count` (`2`), `total_protected_count` (`69`), `bytecode_ignored_patterns`, `write_probe_rel_path`, `files` (SHA-256, bytes, group, `locked_utc`). |
| `v53_lock_guard.py` | 612 / 23,725 B | Exception `V53LockViolationError`. Constants: `MANIFEST_REL_PATH`, `DEFAULT_WRITE_PROBE_REL_PATH` (`v5.3/deployed_config.json`), `EXPECTED_V53_TREE_COUNT` (`67`), `EXPECTED_COMPANION_COUNT` (`2`), `EXPECTED_TOTAL_COUNT` (`69`), `_FORBIDDEN_BYTE`, `_FORBIDDEN_CHAR`, `_FORBIDDEN_KEY_TOKENS`. Functions: `assert_v53_immutable(root_dir, check_write_denied)`, `_validate_manifest`, `_is_os_read_only`, `_find_forbidden_keys`, `_sha256_and_size`, `_set_read_only/_set_writable`, `_write_sandbox`, `_run_self_test`, `build_parser`, `main(argv)`. CLI: `--verify`, `--self-test`, `--root`, `--no-write-probe`. |
| `tick_giveback_engine.py` | 931 / 39,077 B | Isolated Numba tick-exact giveback/BE-lock engine. Constants: `ROOT_DIR`, `EXIT_REASON_TRAIL_BE` (`4`), `GIVEBACK_VARIANTS` (`GB_00_NONE_BASE`, `GB_01_T15_BE`, `GB_02_T20_BE`, `GB_03...`), `GIVEBACK_VARIANT_IDS`, `BASE_VARIANT_ID`, `VARIANT_ID_TO_SPEC`, `PAYOFF_PARENT_DTYPE`. Functions: `_compute_lot_1x`, `_quantize_single_lot`, `_tighten_sl`, `_check_sl_hit`, `_check_tp_hit`, `_init_single_position`, `_record_single_trade`, `run_giveback_engine_signals`, `_prepare_arrays`, `run_giveback_engine`, `run_all_giveback_variants`, `run_self_test`, `main`. CLI: `--self-test`. |
| `streak_portfolio_simulator.py` | 1,504 / 64,640 B | Strictly causal streak-adaptive portfolio simulator & scorecard engine. Classes: `ThrottleSpec`, `ClusterBrakeSpec`, `_CausalThrottleState` (`on_retire`, `query_multiplier`). Constants: `ROOT_DIR`, `MS_PER_MIN/HOUR/DAY`, `LOT_STEP` (`0.01`), `LOT_MIN_POS` (`0.01`), `EXIT_REASON_SL` (`1`), `EXIT_REASON_TP` (`2`). Functions: `_is_true_sl_event`, `_resolve_brake_scope`, `simulate_streak_portfolio_sweep`, `_apply_risk_mult_and_001_quant`, `evaluate_streak_overlay`, `simulate_prop_10_5_10_div3`, `_compute_streak_distribution`, `_compute_calendar_and_underwater_stats`, `compute_slice_scorecard`, `compute_dual_slice_scorecards`, `build_v53_cfg`, `_test_causality_and_mechanisms`, `_test_v53_baseline_parity`, `run_self_test`, `main(argv)`. CLI: `--self-test`. |
| `evaluate_streak_mechanisms.py` | 48,206 B | Evaluation runner comparing streak overlays & M3 giveback parquets, emitting `V54_STREAK_MITIGATION_REPORT.json`, `V5_4_STREAK_MITIGATION_REPORT.md`, and `README.md` under `results/` (when run). Key funcs: `_compute_wrc_bundle`, `_fmt_streak_row`, `_build_report_markdown`, `_build_readme_md`, `run_evaluation`, `main(argv)`. CLI: `--phase`, `--m3-parquet`, `--n-boot`, `--out-json`, `--out-md`, `--out-readme`. |
| `dispatch_k1_idx_giveback_10yr.py` | 2,753 / 120,230 B | Wave 14 `k1`-only 4-slot Kaggle tick-exact 19-index-strategy giveback dispatcher. Enforces `_assert_k1_only_auth()`, `_check_v53_immutable()`, `_assert_zero_currency_char()`, `_assert_no_excluded_tokens()`. Functions: `load_v53_19idx_and_engine`, `render_kernel_source`, `build_slot_bundle`, `validate_slot_bundle`, `_run_real_ger40_week99_and_w12_replay`, `self_test_wave14`, `dry_run_wave14`, `push_wave14`, `status_wave14`, `verify_base_parity_vs_wave12`, `merge_harvested_outputs`, `harvest_wave14`, `build_arg_parser`, `main(argv)`. CLI: `--self-test`, `--dry-run`, `--push`, `--status`, `--harvest`, `--slots`. |

## Governing AGENTS.md Rules

- **Strict `v5.3` immutability**: Never modify, add, or delete files inside `BACKTEST/v5.3/**` or unlock `V53_IMMUTABLE_LOCK_MANIFEST.json`.
- **Single-account Kaggle compliance**: `dispatch_k1_idx_giveback_10yr.py` enforces primary account **`k1` (`devchaudharyyyy`)** only (`_assert_k1_only_auth()`).
- Zero currency tokens / excluded symbols (`USDJPY`, `USATECHIDXUSD`) enforced across code and outputs.
- Keep local execution lightweight (`OPENBLAS_NUM_THREADS=1; MKL_NUM_THREADS=1; OMP_NUM_THREADS=1`); offload 10-year tick sweeps to `k1`.
