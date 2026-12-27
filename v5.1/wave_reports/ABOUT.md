# `v5.1/wave_reports/` — 133 Multi-Asset Discovery Wave JSONs

## Purpose & Role

Archives **133 JSON discovery and composite wave reports** supporting the expansion from `v5.0` (8 FX pairs) to `v5.1` (adding `FRXEUR`, `HKXHKD`, `SPXUSD`, `UKXGBP`, and `XAUUSD`).

## Grouped Report Inventory (`133` `.json` Files)

| Symbol / Prefix | Total | Sub-Group Breakdown |
| :--- | ---: | :--- |
| **`frxeur_*`** | 26 | `ix`: 16, `ma`: 1, `macro28`: 1, `micro12`: 1, `s4`: 1, `s5`: 1, `s7`: 1, `w4`: 2, `w5a`: 1, `w5b`: 1 |
| **`hkxhkd_*`** | 29 | `ix`: 16, `ma`: 1, `macro28`: 1, `micro12`: 1, `s4`: 1, `s5`: 1, `s7`: 1, `w3`: 3, `w4`: 2, `w5a`: 1, `w5b`: 1 |
| **`spxusd_*`** | 29 | `ix`: 16, `ma`: 1, `macro28`: 1, `micro12`: 1, `s4`: 1, `s5`: 1, `s7`: 1, `w3`: 3, `w4`: 2, `w5a`: 1, `w5b`: 1 |
| **`ukxgbp_*`** | 26 | `ix`: 16, `ma`: 1, `macro28`: 1, `micro12`: 1, `s4`: 1, `s5`: 1, `s7`: 1, `w4`: 2, `w5a`: 1, `w5b`: 1 |
| **`xauusd_*`** | 9 | `ma`: 1, `macro28`: 1, `micro12`: 1, `w3`: 2, `w4`: 2, `w5a`: 1, `w5b`: 1 |
| **`v51_*` summaries** | 14 | `ix` summaries: 9 (`gen_stocks_wave1/2` + `stage1..stage7`), `w3`: 1, `w4`: 1, `w5a`: 1, `w5b`: 1, `v51_wave_summary.json`: 1 |

## Common JSON Schema

Sampled from `frxeur_ix_*_report.json` (`~62–152 KB`): `symbol`, `mode`, `asset_class`, `accelerator`, `eras` (`list[2]`), `era_names` (`list[2]`), `timeframes`, `existing_strat_count`, `max_overlap_pct`, `tested_configs`, `disc_survivors_count`, `exported_components_count`, `holdout_finalists_count`, `certified_count`, `elapsed_s`.

## Governing AGENTS.md Rules

- Read-only wave discovery JSONs; do not mutate historical logs.
