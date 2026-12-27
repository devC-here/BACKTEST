# `v5.1/` — TRD v5.1 Multi-Asset Institutional Fleet (52 Strategies, 13 Symbols)

## Purpose & Role

Expands `v5.0` from an 8-pair FX fleet (`33` strategies) to a **13-symbol multi-asset fleet (`52` strategies)** spanning FX (`8` pairs, `38` strats incl. 5 promoted microstructure composites), equity indices (`FRXEUR`, `HKXHKD`, `SPXUSD`, `UKXGBP` — `11` strats), and gold (`XAUUSD` — `3` strats). Includes full 10.73–12.73yr raw-tick campaign results (`backtest_results/`), a 10-week unseen forward OOS test (`backtest_results_backtest2/`), 3 overlap-rejected candidates (`rejected_overlap/`), and 133 wave summary JSONs (`wave_reports/`).

## Summary Statistics

- **Active version**: `v5.1.0` (`trade_prefix: "V51_"`, `recommended_profile: "v51_nonov_shield24_ccy4"`)
- **Symbols**: `13` (`AUDJPY`, `AUDUSD`, `EURJPY`, `EURUSD`, `FRXEUR`, `GBPJPY`, `GBPUSD`, `HKXHKD`, `SPXUSD`, `UKXGBP`, `USDCAD`, `USDCHF`, `XAUUSD`)
- **Strategy files**: `52` `.py` (`12` single + `40` composite; `39` non-overlapping default active)
- **Manifests & reports**: `FLEET_MANIFEST.json` (`1,741,691` B, `52` strats), `DEPLOYED_FLEET_MANIFEST.json` (`164,857` B), `PORTFOLIO_10YR_REPORT.json` (`27,943` B), `deployed_config.json` (`10,322` B)
- **Headline 12.73yr result (`V51_CAMPAIGN_MASTER_REPORT.csv`)**: `v51_nonov_shield24_ccy4` — `16,180` trades, `+2,905.8R`, DD `33.2R`, Calmar **`6.87`**, HO `+937.1R` (Cal **`5.39`**); `1.30x` stress `+2,508.6R` (Cal `5.54`).
- **Forward OOS `backtest-2` (Oct 4–Dec 11, 2026)**: `v51_nonov_shield24_ccy4` — `320` trades, `-14.18R` (PF `0.917`, DD `8.18%`).
- **Key markdown docs**:
  - `README.md` (`18,416` B, 92 lines) — Fleet overview
  - `V5_1_BACKTEST_AND_DEPLOYMENT_REPORT.md` (`13,969` B, 135 lines) — 10.73yr campaign & portfolio report
  - `V5_1_DEPLOYMENT_HANDOFF.md` (`14,707` B, 171 lines) — Production deployment handoff spec

## Key Subfolders

| Subfolder | Role | Contents Summary |
| :--- | :--- | :--- |
| `strategies/` | 52 deployed multi-asset strategy `.py` files | `13` symbol subdirs (`ABOUT.md` inside) |
| `rejected_overlap/` | 3 candidates dropped by `<35%` overlap rule | `HKXHKD/` (1 `.py`), `SPXUSD/` (2 `.py`) (`ABOUT.md` inside) |
| `backtest_results/` | 12.73yr raw-tick campaign CSV/JSONs + 5 shards | `19` root files + `raw_shards/` (20 files; `ABOUT.md` inside) |
| `backtest_results_backtest2/` | 10-week forward OOS (`backtest-2`) outputs + 5 shards | `18` root files + `raw_shards/` (20 files; `ABOUT.md` inside) |
| `wave_reports/` | Multi-asset index/gold/micro discovery wave JSONs | `133` `.json` files (`ABOUT.md` inside) |

## Core Files & Key Symbols

| File | Size | Schema & Purpose |
| :--- | ---: | :--- |
| `FLEET_MANIFEST.json` | 1,741,691 B | Schema `trd_v5_1_multiasset_deployable`, `fleet_version: "5.1"`, `52` strategies |
| `DEPLOYED_FLEET_MANIFEST.json` | 164,857 B | Schema `trd_v5_1_deployed_fleet_dashboard_v2`; `selection_policy: "dashboard_discretion"`, `overlap_threshold_pct: 35.0`, `lot_divisor: 3.0` |
| `PORTFOLIO_10YR_REPORT.json` | 27,943 B | Schema `trd_v51_10yr_portfolio_v1`; `manifest_disk_parity: True`, `gate0_verified_count` |
| `deployed_config.json` | 10,322 B | `29` keys (`active_version: "v5.1.0"`, `recommended_profile`, `trade_prefix`, `symbols`, `excluded_symbols_lockout`) |

## Governing AGENTS.md Rules

- Strictly causal, Gate-0 verified; zero currency symbols in exported campaign reports.
- `USDJPY` and `USATECHIDXUSD` permanently excluded; keep local checks lightweight (do not load multi-MB trade CSVs into RAM).
