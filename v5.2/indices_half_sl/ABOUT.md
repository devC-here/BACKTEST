# `v5.2/indices_half_sl/` — Wave 12 Hybrid Tight-SL Equity-Index Artifacts

## Purpose & Role

Holds the **Wave 12** tight stop-loss (`0.50×` SL / `1:4` RR) trade evaluation across the **19 equity-index strategies** and stacked Discovery-trained meta-filter formulas later carried into `v5.3`. Companion narrative: `../V5_2_INDICES_HALF_SL_REPORT.md`.

## Core Files & Key Schemas

| File | Size | Schema / Purpose |
| :--- | ---: | :--- |
| `INDICES_HALF_SL_FORMULAS.json` | 73,712 B | Schema `trd_v52_indices_half_sl_formulas_v1`. Keys: `generated_utc`, `sl_variants`, `excluded_geometry_features`, `trained_strictly_on`, `embargo_days`, `references`, `stacked_sl050`. |
| `V52_INDICES_HALF_SL_REPORT.json` | 1,435,290 B | Schema `trd_v52_indices_half_sl_report_v1`. Keys: `trades_parquet`, `idx_variants_parquet`, `panel_parquet`, `passes_evaluated`, `dual_era_gate_rule`, `n_references`, `n_wave12_candidates`. |
| `v52_19idx_sl_variants_manifest.json` | 26,449 B | Schema `trd_v52_19idx_10yr_sl_variants` (`status: PASS`, `15` symbols / `19` index strategies, `sl_variants`). |
| `v52_19idx_10yr_sl_variants_trades.parquet` | 6,337,811 B | 10-year 19-index-strategy SL-variant trade dataset (**do NOT load locally**). |

## Governing AGENTS.md Rules

- Discovery-only model fitting with embargo; base `1.00×` parity verified against `v5.2`/`v5.3`.
- Offload heavy trade-parquet evaluations to Kaggle cloud.
