# `v5.2/milestones/M10_V2_WHITEBOX_META/` — Frozen Wave 10 v2 Milestone

## Purpose & Role

Immutable milestone snapshot capturing the **Wave 10 v2 (1R-normalized, confound-free)** white-box meta-labeling run on the full `60`-strategy, `15`-symbol `v5.2` fleet (including `GER40` fixed-lot normalization formulas).

## Core Files & Key Schemas

| File | Size | Schema / Purpose |
| :--- | ---: | :--- |
| `MILESTONE_MANIFEST.json` | 23,430 B | Schema `trd_v52_milestone_manifest_v1`; `milestone_id`, `created_utc`, `report_schema`, `fleet_size` (`60`), `active_symbols` (`15`), `passes_evaluated`. |
| `MILESTONE_SUMMARY.md` | 9,982 B | Concise milestone summary and key findings. |
| `V5_2_WHITEBOX_META_V2_REPORT.md` | 25,577 B | Snapshot copy of Wave 10 v2 narrative report. |
| `V52_WHITEBOX_META_V2_REPORT.json` | 1,589,715 B | Schema `trd_v52_whitebox_meta_v2_report_v1`; `dual_era_gate_rule`, `feature_sets`, `embargo_days`. |
| `WHITEBOX_V2_FORMULAS.json` | 82,940 B | Schema `trd_v52_whitebox_v2_formulas_v1`; `feature_sets`, `excluded_geometry_features`, `ger40_fixed_lot_4_normalized`, `ger40_atr_norm_formula`, `trained_strictly_on`, `embargo_days`, `models`. |
| `v52_60strat_manifest.json` | 29,530 B | Schema `trd_v52_whitebox_fleet_60`; `total_strategies` (`60`), `active_symbols` (`15`), `overlap_threshold_pct`, `entry_features`. |
| `v52_60strat_era_spans.json` | 11,936 B | Keys: `slots_harvested`, `expected_slots`, `symbols_count`, `symbol_era_spans`, `era_spans_global`. |
| `shard_summary_all.json` | 21,926 B | Keys: `status`, `errors_count`, `arch_id`, `parquet_column_count`, `entry_feature_names`, `slots_count`, `expected_slots`, `strategy_count`, `symbol_count`. |

## Governing AGENTS.md Rules

- Frozen historical milestone — do not edit contents in place.
