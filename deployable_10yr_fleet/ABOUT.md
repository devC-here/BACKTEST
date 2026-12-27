# `deployable_10yr_fleet/` — Pre-v5.0 Certified 33-Strategy 10-Year FX Fleet

## Purpose & Role

Snapshot of the **33 certified 10-year FX strategies** produced by the 14-pair × 24-wave TA & Price Action discovery pipeline (plus follow-on structural/composite waves) prior to packaging into `v5.0/`. Contains the manifest, portfolio scorecard, master TA checklist, 33 strategy `.py` files, 2 symbol-level summaries, and 107 wave summary JSONs.

## Summary Statistics

- **Manifest schema**: `trd_10yr_deployable_v1` (`FLEET_MANIFEST.json`, `1,276,078` B, `33` strategies)
- **Symbols**: `8` (`AUDJPY`, `AUDUSD`, `EURJPY`, `EURUSD`, `GBPJPY`, `GBPUSD`, `USDCAD`, `USDCHF`)
- **Strategy files**: `33` `.py` files (`8` single + `25` composite; Gate-0 verified `33/33` in `PORTFOLIO_10YR_REPORT.json`)
- **Reports & manifests**: `2` root JSONs + `2` symbol report JSONs + `107` TA wave report JSONs + `1` markdown checklist (`TA_STRATEGY_CHECKLIST.md`, `6,193` B, 42 lines)

## Key Subfolders

| Subfolder | Role | Contents Summary |
| :--- | :--- | :--- |
| `strategies/` | 33 standalone/composite FX strategy modules across 8 pairs | `8` symbol subdirs, `33` `.py` files (`ABOUT.md` inside) |
| `symbol_reports/` | Per-symbol multi-family diagnostic rollups | `2` JSONs (`EURUSD_summary.json`, `GBPJPY_summary.json`; `ABOUT.md` inside) |
| `ta_wave_reports/` | Raw per-wave discovery summary JSONs (`TA_*`, `SE_*`) | `107` JSONs (`ABOUT.md` inside) |

## Core Files & Key Symbols

| File | Size | Schema / Purpose |
| :--- | ---: | :--- |
| `FLEET_MANIFEST.json` | 1,276,078 B | Schema `trd_10yr_deployable_v1`; keys `schema`, `account_basis_usd`, `lot_basis`, `symbols_completed`, `strategies` (`33` entries) |
| `PORTFOLIO_10YR_REPORT.json` | 14,210 B | Schema `trd_10yr_portfolio_v1`; `account_basis_usd: 10000.0`, `gate0_verified_count: 33`, `smoke_checks` (`33`), `all_certified_fleet`, `non_overlapping_fleet`, `diversified_one_per_symbol` |
| `TA_STRATEGY_CHECKLIST.md` | 6,193 B | 42-line table tracking `TA_01..TA_32` and `TA_R2` across 14 FX pairs (criteria: `0.20` fixed lot on `$10,000` account, dual-era `2015–2019` & `2021–2026`, `Calmar >= 1.50` / `>= 1.25` HF exception) |

## Governing AGENTS.md Rules

- Discontinuous dual-era evaluation (`era_2015_2019`, `era_2021_2026`); never stitch eras together.
- `USDJPY` and `USATECHIDXUSD` remain permanently excluded; keep local checks lightweight (`OPENBLAS_NUM_THREADS=1`).
