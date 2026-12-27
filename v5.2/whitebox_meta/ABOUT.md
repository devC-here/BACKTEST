# `v5.2/whitebox_meta/` — Wave 10 White-Box Meta-Labeling (v1 & v2)

## Purpose & Role

Working output directory for **Wave 10 v1** (initial white-box entry/state meta-labeling) and **Wave 10 v2** (1R-normalized, confound-free, geometry-excluded revision with `GER40` fixed-lot normalization) across the `60`-strategy, `15`-symbol `v5.2` fleet. Companion narratives: `../V5_2_WHITEBOX_META_REPORT.md` and `../V5_2_WHITEBOX_META_V2_REPORT.md`.

## Core Files & Key Schemas

| File | Size | Schema / Purpose |
| :--- | ---: | :--- |
| `WHITEBOX_MODEL_FORMULAS.json` | 245,341 B | v1 schema `trd_v52_whitebox_model_formulas_v1`; `feature_names_entry/state/all`, `trained_strictly_on`, `discovery_folds`, `embargo_days`, `models`. |
| `V52_WHITEBOX_META_REPORT.json` | 1,296,262 B | v1 schema `trd_v52_whitebox_meta_report_v1`; `discovery_folds`, `embargo_days`, `prop_challenge_finalists_selected_on_disc_oof`. |
| `WHITEBOX_V2_FORMULAS.json` | 82,940 B | v2 schema `trd_v52_whitebox_v2_formulas_v1`; `feature_sets`, `excluded_geometry_features`, `ger40_fixed_lot_4_normalized`, `ger40_atr_norm_formula`, `models`. |
| `V52_WHITEBOX_META_V2_REPORT.json` | 1,589,715 B | v2 schema `trd_v52_whitebox_meta_v2_report_v1`; `dual_era_gate_rule`, `feature_sets`, `embargo_days`. |
| `v52_60strat_manifest.json` | 29,530 B | Schema `trd_v52_whitebox_fleet_60` (`60` strategies, `15` symbols). |
| `v52_60strat_era_spans.json` | 11,936 B | Global and per-symbol discontinuous era spans. |
| `shard_summary_all.json` | 21,926 B | Harvest status & feature column manifest. |
| `v52_60strat_10yr_features_trades.parquet` | 7,295,042 B | 60-strategy 10-year trade + entry-feature table (**do NOT load locally**). |

## Governing AGENTS.md Rules

- Strictly Discovery-only training (`is_holdout=0`) with temporal embargo; v2 excludes confounding geometry features.
- Do not load the `7.3 MB` `.parquet` locally without cloud offloading / explicit lightweight slicing.
