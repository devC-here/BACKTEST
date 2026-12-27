# `v5.0/four_frontiers/` — Four-Frontier & Dukascopy Macro R&D Archive

## Purpose & Role

Archives the **4 expansion frontier experiments** (`plan1_multipair`, `plan2_microstructure`, `plan3_multiasset`, `plan4_portfolio`), the Dukascopy macro dataset audit (`macro_datasets_audit`), and the `dukascopy_macro` mining campaign (`macro28`, `micro12`). Consolidated results feed `../FOUR_FRONTIERS_EXPERIMENT_REPORT.json`. Total contents: **6 subdirectories, `11` `.py` strategy files, and `92` `.json` reports**.

## Key Subfolders

| Subfolder | `.py` | `.json` | Summary JSON & Certified Yield | Role & Layout |
| :--- | ---: | ---: | :--- | :--- |
| `dukascopy_macro/` | 5 | 21 | `DUKA_MACRO_SUMMARY.json` (`total_certified: 5`) | `macro28/` (11 reports, 3 `.py` in `AAPL`, `MSFT`; 9 empty symbol dirs) + `micro12/` (9 reports, 2 `.py` in `AAPL`; 8 empty symbol dirs). |
| `macro_datasets_audit/` | 0 | 1 | `MACRO_AUDIT_SUMMARY.json` (`190` B) | Keys: `shards`, `audits`, `missing_symbols`, `total_parquets`, `total_bytes`. |
| `plan1_multipair/` | 0 | 26 | `PLAN1_SUMMARY.json` (`0` cert, 10 pairs); `wave2/PLAN1_W2_SUMMARY.json` (`0` cert, 14 pairs) | Multi-pair RV/cross discovery (`reports/` 10 JSONs, `wave2/reports/` 14 JSONs; all `strategies/` subdirs empty). |
| `plan2_microstructure/` | 5 | 29 | `PLAN2_HARVEST_SUMMARY.json` (`0` cert, 12 pairs); `wave2/PLAN2_W2_HARVEST_SUMMARY.json` (`5` cert, 14 pairs) | Root 14 JSONs (12 symbol + 2 summaries) + `wave2/` 15 JSONs (14 symbol + 1 summary); **5 certified `.py` composites** (all 5 later promoted to `v5.1`). |
| `plan3_multiasset/` | 1 | 14 | `PLAN3_SUMMARY.json` (`1` cert, 6 assets); `PLAN3_W2_SUMMARY.json` (`0` cert, 6 assets) | Root 8 JSONs (`BCOUSD`, `SPXUSD`, `UKXGBP`, `WTIUSD`, `XAGUSD`, `XAUUSD` + 2 summaries) + `wave2/` 6 JSONs (`ETXEUR`, `FRXEUR`, `GRXEUR`, `HKXHKD`, `JPXJPY`, `UDXUSD`); **1 `.py` file** (`BCOUSD`). |
| `plan4_portfolio/` | 0 | 1 | `PLAN4_REPORT.json` (`263,922` B) | Portfolio optimization & 2,000-run Monte Carlo (`portfolios`, `monte_carlo_2000`, `live_execution_bridge_verification`). |

## Core Files & Key Symbols (All `11` `.py` Strategy Files)

| Subfolder Path | Class | Family / Notes |
| :--- | :--- | :--- |
| `dukascopy_macro/macro28/strategies/AAPL/AAPL_CM_01_M120_0026.py` | `Plan3MultiAssetStrategy` | `FAMILY = 'CM_01'` (`LONDON_FIX_COMEX_NYMEX_PIT_IMPULSE`, M120) |
| `dukascopy_macro/macro28/strategies/MSFT/MSFT_CM_07_M240_0014.py` | `Plan3MultiAssetStrategy` | `FAMILY = 'CM_07'` (`CASH_CLOSE_REOPEN_GAP_RECLAIM`, M240) |
| `dukascopy_macro/macro28/strategies/MSFT/MSFT_P3C_NT_3X_CM_07M180_CM_05M60_SE_01M120.py` | `Plan3CompositeStrategy` | 3-component macro composite (`CM_07`, `CM_05`, `SE_01`) |
| `dukascopy_macro/micro12/strategies/AAPL/AAPL_MS_HYB_NT_2X_MS_09M120_QX_01M60.py` | `CompositeMicrostructure10YrStrategy` | 2-component micro hybrid (`MS_09`, `QX_01`) |
| `dukascopy_macro/micro12/strategies/AAPL/AAPL_MS_HYB_NT_3X_MS_09M60_MS_09M120_TA_03M120.py` | `CompositeMicrostructure10YrStrategy` | 3-component micro hybrid (`MS_09`, `TA_03`) |
| `plan2_microstructure/wave2/strategies/EURJPY/EURJPY_HYB2NT_MS05M60_SE02M180_3_26.py` | `CompositeMicrostructure10YrStrategy` | Promoted to `v5.1/strategies/EURJPY/` |
| `plan2_microstructure/wave2/strategies/EURJPY/EURJPY_HYB3NT_MS05M60_TA01M240_TA01M120_3_14_20.py` | `CompositeMicrostructure10YrStrategy` | Promoted to `v5.1/strategies/EURJPY/` |
| `plan2_microstructure/wave2/strategies/GBPJPY/GBPJPY_HYB2TR_MS09M120_TA14M120_13_14.py` | `CompositeMicrostructure10YrStrategy` | Promoted to `v5.1/strategies/GBPJPY/` |
| `plan2_microstructure/wave2/strategies/GBPUSD/GBPUSD_MC3_MS04M60_MS04M120_MS01M120_2_5_12.py` | `CompositeMicrostructure10YrStrategy` | Promoted to `v5.1/strategies/GBPUSD/` |
| `plan2_microstructure/wave2/strategies/USDCHF/USDCHF_MC3_MS05M60_MS05M120_MS01M240_2_8_10.py` | `CompositeMicrostructure10YrStrategy` | Promoted to `v5.1/strategies/USDCHF/` |
| `plan3_multiasset/strategies/BCOUSD/BCOUSD_KX_03_M120_0004.py` | `Plan3MultiAssetStrategy` | `FAMILY = 'KX_03'` (`HURST_VARIANCE_RATIO_REGIME_SWITCH`, M120) |

## Governing AGENTS.md Rules

- Strictly causal standalone strategy modules; `USATECHIDXUSD` and `USDJPY` excluded.
- Read-only R&D archive; keep local reads lightweight.
