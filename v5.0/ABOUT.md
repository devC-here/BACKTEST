# `v5.0/` — TRD v5.0 Certified 10-Year Institutional FX Fleet & Four Frontiers

## Purpose & Role

Baseline **TRD `v5.0`** release containing the 33 certified 10-year FX strategies (`8` active pairs, `14` pair directories), 9 experimental macro/equity strategies (`macro_strategies/`), wave summary JSONs (`63` FX + `5` macro), and the **`four_frontiers/`** R&D archive exploring multi-pair, microstructure, multi-asset, Dukascopy macro, and portfolio frontiers.

## Summary Statistics

- **Manifest schemas**: `FLEET_MANIFEST.json` (`1,275,541` B, schema `trd_v5_0_deployable`, `33` FX strategies), `MACRO_FLEET_MANIFEST.json` (`163,601` B, schema `trd_v5_0_macro_deployable`, `9` macro strategies, `13` symbol pool)
- **Headline FX Portfolio (`README.md`, `$10,000` basis, 2 discontinuous eras)**:
  - `all_certified_fleet` (`33` strats, 8 pairs): `+281.12%/yr`, worst DD `60.96%`, Calmar `4.61`
  - `non_overlapping_fleet` (`21` strats, 8 pairs): `+174.29%/yr`, worst DD `26.53%`, Calmar `6.57`
  - `diversified_one_per_symbol` (`8` strats, 8 pairs): `+72.31%/yr`, worst DD `17.57%`, Calmar `4.12`
- **Strategy files**: `33` FX `.py` (`strategies/`) + `9` macro `.py` (`macro_strategies/`) + `11` R&D `.py` inside `four_frontiers/`
- **Reports & docs**: `5` root JSONs + `README.md` (`10,578` B, 50 lines) + `63` `wave_reports/` JSONs + `5` `macro_wave_reports/` JSONs + `92` JSONs under `four_frontiers/`

## Key Subfolders

| Subfolder | Role | Contents Summary |
| :--- | :--- | :--- |
| `strategies/` | Certified 33-strategy FX roster across 14 pair dirs | `8` populated dirs (`33` `.py`), `6` empty dirs (`ABOUT.md` inside) |
| `macro_strategies/` | Experimental macro/equity strategies (`AAPL`, `FRXEUR`, `NVDA`, `TSLA`) | `4` populated dirs (`9` `.py`), `9` empty dirs (`ABOUT.md` inside) |
| `wave_reports/` | Retained FX discovery/composite wave JSONs | `63` `.json` files (`ABOUT.md` inside) |
| `macro_wave_reports/` | Macro wave summary JSONs (`MA_*`) | `5` `.json` files (`ABOUT.md` inside) |
| `four_frontiers/` | 4-frontier expansion + Dukascopy macro audit & mining | `6` subdirs, `11` `.py`, `92` `.json` (`ABOUT.md` inside) |

## Core Files & Key Symbols

| File | Size | Schema & Key Contents |
| :--- | ---: | :--- |
| `FLEET_MANIFEST.json` | 1,275,541 B | Schema `trd_v5_0_deployable`, `fleet_version: "5.0"`, `33` strategies |
| `MACRO_FLEET_MANIFEST.json` | 163,601 B | Schema `trd_v5_0_macro_deployable`, `fleet_version: "5.0-macro"`, `9` strategies, `13` `symbols_pool` |
| `PORTFOLIO_10YR_REPORT.json` | 14,210 B | Schema `trd_10yr_portfolio_v1`, `gate0_verified_count: 33` |
| `FOUR_FRONTIERS_EXPERIMENT_REPORT.json` | 159,214 B | Schema `trd_four_frontiers_experiment_report_v1`; `v5_baseline`, `frontiers` (4), `global_gate0_audit`, `multi_frontier_combined_simulations` |
| `LEGACY_VALIDATION_REPORT.json` | 9,115 B | Schema `trd_legacy_10yr_validation_v1`; `results` (`list[8]`) |
| `README.md` | 10,578 B | Certified 33-strategy summary table & portfolio metrics |

## Governing AGENTS.md Rules

- Discontinuous dual-era blind holdouts (`era_2015_2019` W81–180, `era_2021_2026` W101–200; never stitched).
- Gate-0 zero-lookahead verified (`33/33`); `USDJPY` & `USATECHIDXUSD` permanently excluded.
