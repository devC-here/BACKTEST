# `v5.2/cross_market/` — Wave 11 Cross-Symbol Anticipation & Veto Artifacts

## Purpose & Role

Stores the **Wave 11** cross-market bad-entry & peer-anticipation dataset and frozen Discovery-trained veto models across the 15 active symbols (`5` peer clusters, `stale_peer_ms: 14,400,000` / 4h). Companion narrative: `../V5_2_CROSS_MARKET_BAD_ENTRY_REPORT.md`.

## Core Files & Key Schemas

| File | Size | Schema / Purpose |
| :--- | ---: | :--- |
| `CROSS_MARKET_VETO_RULES.json` | 332,770 B | Schema `trd_v52_cross_market_veto_rules_v1` (`2026-12-25T19:55:05Z`). Keys: `allowed_symbols_15` (15), `peer_clusters` (5), `feature_sets` (5), `excluded_geometry_features` (2), `trained_strictly_on` (`pass_type=1x, is_holdout=0`), `stale_peer_ms` (`14400000`), `track_a_mined_patterns`, `cluster_rule_renorm_scales`, `track_a_holdout_eval`, `track_b_model_formulas`. |
| `V52_CROSS_MARKET_BAD_ENTRY_REPORT.json` | 1,735,375 B | Schema `trd_v52_cross_market_bad_entry_report_v1`. Keys: `trades_parquet`, `panel_parquet`, `passes_evaluated`, `dual_era_gate_rule`, `n_wave11_candidates`, `runtime_stats`, `m10_v2_parity_audit`. |
| `v52_15sym_m15_panel_manifest.json` | 19,862 B | Schema `trd_v52_15sym_10yr_m15_panel` (`status: PASS`, `4` slots harvested, `15` symbols, `2` eras, `columns`, `parquet_bytes`). |
| `v52_15sym_10yr_m15_panel.parquet` | 144,952,351 B | 10-year 15-symbol M15 cross-market feature panel (**do NOT load locally**). |

## Governing AGENTS.md Rules

- Strictly Discovery-trained (`pass_type=1x, is_holdout=0`), zero Holdout refitting; causal `stale_peer_ms` guard.
- Never load the `145 MB` `.parquet` locally on the `7.28 GB` RAM laptop.
