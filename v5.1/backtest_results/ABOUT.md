# `v5.1/backtest_results/` — Full 10.73–12.73yr Raw-Tick Campaign Outputs

## Purpose & Role

Stores the full historical raw-tick simulation results for the 52-strategy `v5.1` fleet (`12` portfolio experiments across `1.0x` and `1.30x` stress friction), plus the 5 harvested Kaggle raw-trade shards (`raw_shards/`).

## Key Subfolders

| Subfolder | Contents Summary | Total Size |
| :--- | :--- | ---: |
| `raw_shards/fx_s1/` | `shard_summary_fx_s1.json`, `trades_1x_fx_s1.csv`, `trades_stress13x_fx_s1.csv`, `.log` | 2,297,731 B |
| `raw_shards/fx_s2/` | Same 4-file shard schema (`fx_s2`) | 5,126,869 B |
| `raw_shards/fx_s3/` | Same 4-file shard schema (`fx_s3`) | 2,106,122 B |
| `raw_shards/ma_indices/` | Same 4-file shard schema (`ma_indices`) | 1,677,356 B |
| `raw_shards/ma_metals/` | Same 4-file shard schema (`ma_metals`) | 484,891 B |

## Core Files & Key Schemas

- **Summary JSONs & Master CSV**:
  - `V51_CAMPAIGN_MASTER_REPORT.csv` (`3,551` B, 12 experiment rows) & `.json` (`255,939` B; keys `generated_utc`, `lot_divisor`, `risk_pct_per_r`, `experiments_count`, `comparison_rows`, `experiments`).
  - `V51_INDICES_SLICE_SUMMARY.json` (`216,022` B; key `indices_slices`).
  - `V51_LOT_AND_PROP_ANALYSIS.json` (`31,478` B; keys `headline_configs`, `lot_divisors`, `prop_rules`, `lot_divisor_scaling`, `prop_challenge_rolling_5d`).
  - `raw_shards_era_spans.json` (`11,764` B; keys `shards_harvested`, `expected_shards`, `shards_summary`, `symbol_era_spans`, `era_spans_global`, `merged_trades_1x`, `merged_trades_stress13x`).
- **Portfolio Trade CSVs (14 files, 1.0–6.2 MB each; do not bulk-load locally)**:
  - Merged raw: `v51_full10yr_raw_trades_1x.csv` (`5.8 MB`), `v51_full10yr_raw_trades_stress13x.csv` (`5.9 MB`).
  - Filtered slices: `trades_fx_only_{all,nonov}_shield20.csv`, `trades_non_fx_only_shield12.csv`, `trades_v51_{all_raw,all_shield20,all_shield24_ccy4,diversified1_shield,nonov_shield20,nonov_shield20_stress13x,nonov_shield24_ccy4,nonov_shield24_stress13x,strict_only_shield20}.csv`.

## Key Experiment Highlights (`V51_CAMPAIGN_MASTER_REPORT.csv`)

- `v51_nonov_shield24_ccy4` (`1x`, 39 active): `16,180`t, `+2,905.8R`, DD `33.2R`, Cal **`6.87`**, HO `+937.1R` (Cal `5.39`).
- `v51_nonov_shield24_stress13x` (`stress13x`, 39 active): `16,254`t, `+2,508.6R`, DD `35.6R`, Cal `5.54`, HO `+824.3R` (Cal `4.54`).
- `fx_only_nonov_shield20`: `+1,611.2R` (Cal `3.99`); `non_fx_only_shield12`: `+1,109.8R` (Cal `3.50`, PF `1.48`).

## Governing AGENTS.md Rules

- Do not load multi-MB trade CSVs into local RAM (`7.28 GB` cap); inspect summary JSON/CSV headers only.
