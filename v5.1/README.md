# TRD v5.1 Multi-Asset Institutional Fleet

## Overview
`v5.1/` unifies the certified **v5.0 Forex base** with the **v5.0 Macro certified base** and certified multi-asset discoveries across **Metals**, **Indices**, and **Stocks**.

- **Account Basis**: `$10,000.00` (max `1` open position per strategy)
- **Validation**: Discontinuous 10-Year Raw-Tick Blind Holdouts (`era_2015_2019` and `era_2021_2026`, `ERA_YEARS = 100/52`; never stitched)
- **Gate-0 Causality & Parity**: `py_compile` `52/52`, `manifest == disk == 52`, Gate-0 `52/52` (`0` violations)
- **Layout**: `v5.1/strategies/<SYMBOL>/<STRATEGY>.py` (preserving `<SYMBOL>/<STRATEGY>.py` structure for `tick_engine` / portfolio compatibility)

## Asset Class Breakdown (Current Certified Base)
| Asset Class | Strategies | Active Symbols | Reserved Discovery Symbols | Source |
| --- | ---: | --- | --- | --- |
| `forex` | 38 | `AUDJPY`, `AUDUSD`, `EURJPY`, `EURUSD`, `GBPJPY`, `GBPUSD`, `USDCAD`, `USDCHF` | — | `v5.0/strategies/` (33) + `v5.0/four_frontiers/plan2_microstructure/wave2/` (5) |
| `metal` | 3 | `XAUUSD` | — | v5.1 waves (3) |
| `index` | 11 | `FRXEUR`, `HKXHKD`, `SPXUSD`, `UKXGBP` | — | `v5.0/macro_strategies/` (1) + v5.1 waves (10) |
| `stock` | 0 | — | — | — |
| **Total** | **52** | **13 symbols** | — | — |

## Multi-Asset Portfolio Summary
| Portfolio | Strategies | Symbols | Comb Return | Worst DD | Portfolio Calmar | 2015–19 Holdout | 2021–26 Holdout | 1.30x Stress (15–19 / 21–26) |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| `v50_forex_base` | 38 | 8 | **+303.90%/yr** | 62.22% | **4.88** | +297.16%/yr (DD 39.25%) | +310.63%/yr (DD 62.22%) | +286.67% / +248.66%/yr |
| `v51_non_fx_multiasset` | 14 | 5 | **+67.75%/yr** | 11.72% | **5.78** | +75.94%/yr (DD 11.72%) | +59.56%/yr (DD 10.16%) | +68.97% / +52.45%/yr |
| `v51_all_certified_fleet` | 52 | 13 | **+371.64%/yr** | 61.40% | **6.05** | +373.10%/yr (DD 38.97%) | +370.19%/yr (DD 61.40%) | +355.64% / +301.12%/yr |
| `v51_non_overlapping_fleet` | 39 | 13 | **+260.68%/yr** | 33.18% | **7.86** | +270.86%/yr (DD 24.55%) | +250.51%/yr (DD 33.18%) | +253.38% / +205.44%/yr |
| `v51_diversified_one_per_symbol` | 13 | 13 | **+108.23%/yr** | 20.43% | **5.30** | +120.68%/yr (DD 14.50%) | +95.78%/yr (DD 20.43%) | +107.52% / +83.78%/yr |

## Directory Structure
- `v5.1/FLEET_MANIFEST.json`: Canonical multi-asset manifest (`schema: trd_v5_1_multiasset_deployable`) with `asset_class`, `source`, `tier`, holdout metrics, and trade arrays.
- `v5.1/PORTFOLIO_10YR_REPORT.json`: Discontinuous 10-year Holdout portfolio aggregation (`v50_forex_base`, `v51_non_fx_multiasset`, `v51_all_certified_fleet`, `v51_non_overlapping_fleet`, `v51_diversified_one_per_symbol`) + Gate-0 and `*_tr` audits.
- `v5.1/strategies/<SYMBOL>/<STRATEGY>.py`: Standalone causal strategy modules (`Strategy` alias).
- `v5.1/README.md`: This specification, portfolio summary, and fleet inventory.

## Certified Strategies
| Asset Class | Symbol | Strategy ID | Family | Sizing | Tier | Comb Return | 2015–19 Holdout | 2021–26 Holdout | File |
| --- | --- | --- | --- | --- | --- | ---: | --- | --- | --- |
| `forex` | AUDJPY | `AUDJPY_COMP_3X_TA_09M180_TA_14M60_TA_22M120` | C01 | atr_norm ($72) | `STRICT_DEPLOYABLE` | **+11.37%/yr** | +8.71%/yr (DD 6.76%, Cal 1.29, PF 1.32, 154t) | +14.03%/yr (DD 4.79%, Cal 2.93, PF 1.47, 171t) | `strategies/AUDJPY/AUDJPY_COMP_3X_TA_09M180_TA_14M60_TA_22M120.py` |
| `forex` | AUDJPY | `AUDJPY_COMP_2X_SW_04M120_TA_02M180` | C01 | atr_norm ($84) | `PORTFOLIO_COMPONENT` | **+6.23%/yr** | +6.06%/yr (DD 5.08%, Cal 1.19, PF 1.38, 96t) | +6.39%/yr (DD 8.19%, Cal 0.78, PF 1.36, 98t) | `strategies/AUDJPY/AUDJPY_COMP_2X_SW_04M120_TA_02M180.py` |
| `forex` | AUDJPY | `AUDJPY_TA_14_M180_D33_RN` | TA_14 | atr_norm ($78) | `PORTFOLIO_COMPONENT` | **+3.15%/yr** | +3.17%/yr (DD 3.75%, Cal 0.85, PF 1.58, 34t) | +3.13%/yr (DD 2.12%, Cal 1.48, PF 1.36, 51t) | `strategies/AUDJPY/AUDJPY_TA_14_M180_D33_RN.py` |
| `forex` | AUDUSD | `AUDUSD_SX_01_M180_REF036` | SX_01 | atr_norm ($75) | `PORTFOLIO_COMPONENT` | **+2.89%/yr** | +3.53%/yr (DD 4.73%, Cal 0.75, PF 1.54, 42t) | +2.25%/yr (DD 3.08%, Cal 0.73, PF 1.25, 60t) | `strategies/AUDUSD/AUDUSD_SX_01_M180_REF036.py` |
| `forex` | EURJPY | `EURJPY_COMP_3X_TA_01M180_TA_03M240_TA_14M120` | C01 | atr_norm ($78) | `STRICT_DEPLOYABLE` | **+15.24%/yr** | +16.38%/yr (DD 11.77%, Cal 1.39, PF 1.46, 170t) | +14.11%/yr (DD 11.09%, Cal 1.27, PF 1.30, 197t) | `strategies/EURJPY/EURJPY_COMP_3X_TA_01M180_TA_03M240_TA_14M120.py` |
| `forex` | EURJPY | `EURJPY_COMP_3X_TA_01M180_TA_03M240_TA_19M180` | C01 | fixed 0.20 | `HIGH_FREQ_EXCEPTION` | **+13.68%/yr** | +11.85%/yr (DD 9.23%, Cal 1.28, PF 1.43, 174t) | +15.50%/yr (DD 7.60%, Cal 2.04, PF 1.36, 198t) | `strategies/EURJPY/EURJPY_COMP_3X_TA_01M180_TA_03M240_TA_19M180.py` |
| `forex` | EURJPY | `EURJPY_COMP_3X_SE_01M60_TA_01M240_TA_12M120` | C01 | atr_norm ($78) | `HIGH_FREQ_EXCEPTION` | **+13.46%/yr** | +12.46%/yr (DD 15.88%, Cal 0.78, PF 1.22, 238t) | +14.46%/yr (DD 12.34%, Cal 1.17, PF 1.23, 252t) | `strategies/EURJPY/EURJPY_COMP_3X_SE_01M60_TA_01M240_TA_12M120.py` |
| `forex` | EURJPY | `EURJPY_COMP_3X_SE_01M60_TA_01M180_TA_01M120` | C01 | atr_norm ($78) | `STRICT_DEPLOYABLE` | **+12.69%/yr** | +13.73%/yr (DD 10.47%, Cal 1.31, PF 1.22, 275t) | +11.65%/yr (DD 11.87%, Cal 0.98, PF 1.17, 283t) | `strategies/EURJPY/EURJPY_COMP_3X_SE_01M60_TA_01M180_TA_01M120.py` |
| `forex` | EURJPY | `EURJPY_COMP_3X_TA_01M240_TA_12M120_TA_01M180` | C01 | atr_norm ($75) | `PORTFOLIO_COMPONENT` | **+12.69%/yr** | +16.26%/yr (DD 5.49%, Cal 2.96, PF 1.47, 184t) | +9.11%/yr (DD 13.16%, Cal 0.69, PF 1.20, 220t) | `strategies/EURJPY/EURJPY_COMP_3X_TA_01M240_TA_12M120_TA_01M180.py` |
| `forex` | EURJPY | `EURJPY_TA_01_M240_D14_RN` | TA_01 | atr_norm ($68) | `STRICT_DEPLOYABLE` | **+11.32%/yr** | +9.38%/yr (DD 6.96%, Cal 1.35, PF 1.29, 188t) | +13.25%/yr (DD 7.88%, Cal 1.68, PF 1.39, 200t) | `strategies/EURJPY/EURJPY_TA_01_M240_D14_RN.py` |
| `forex` | EURJPY | `EURJPY_COMP_3X_SE_08M60_TA_01M180_TA_03M240` | C01 | fixed 0.20 | `HIGH_FREQ_EXCEPTION` | **+10.96%/yr** | +9.21%/yr (DD 11.59%, Cal 0.79, PF 1.26, 230t) | +12.72%/yr (DD 10.53%, Cal 1.21, PF 1.25, 249t) | `strategies/EURJPY/EURJPY_COMP_3X_SE_08M60_TA_01M180_TA_03M240.py` |
| `forex` | EURJPY | `EURJPY_COMP_2X_TA_14M120_TA_10M180` | C01 | atr_norm ($85) | `PORTFOLIO_COMPONENT` | **+10.53%/yr** | +6.91%/yr (DD 9.14%, Cal 0.76, PF 1.50, 57t) | +14.15%/yr (DD 7.39%, Cal 1.91, PF 1.77, 74t) | `strategies/EURJPY/EURJPY_COMP_2X_TA_14M120_TA_10M180.py` |
| `forex` | EURJPY | `EURJPY_COMP_3X_TA_01M240_TA_09M240_SE_01M60` | C01 | atr_norm ($75) | `PORTFOLIO_COMPONENT` | **+10.31%/yr** | +8.32%/yr (DD 13.89%, Cal 0.60, PF 1.15, 252t) | +12.31%/yr (DD 14.97%, Cal 0.82, PF 1.20, 282t) | `strategies/EURJPY/EURJPY_COMP_3X_TA_01M240_TA_09M240_SE_01M60.py` |
| `forex` | EURJPY | `EURJPY_COMP_2X_TA_14M120_SE_02M240` | C01 | atr_norm ($75) | `STRICT_DEPLOYABLE` | **+9.13%/yr** | +6.22%/yr (DD 7.32%, Cal 0.85, PF 1.29, 91t) | +12.05%/yr (DD 8.99%, Cal 1.34, PF 1.46, 110t) | `strategies/EURJPY/EURJPY_COMP_2X_TA_14M120_SE_02M240.py` |
| `forex` | EURJPY | `EURJPY_COMP_3X_TA_03M240_TA_01M120_TA_14M120` | C01 | atr_norm ($72) | `PORTFOLIO_COMPONENT` | **+8.69%/yr** | +10.70%/yr (DD 7.88%, Cal 1.36, PF 1.24, 222t) | +6.68%/yr (DD 10.80%, Cal 0.62, PF 1.14, 224t) | `strategies/EURJPY/EURJPY_COMP_3X_TA_03M240_TA_01M120_TA_14M120.py` |
| `forex` | EURJPY | `EURJPY_COMP_2X_TA_14M120_SW_05M120` | C01 | atr_norm ($75) | `STRICT_DEPLOYABLE` | **+6.56%/yr** | +5.50%/yr (DD 5.49%, Cal 1.00, PF 1.37, 79t) | +7.62%/yr (DD 6.65%, Cal 1.15, PF 1.42, 90t) | `strategies/EURJPY/EURJPY_COMP_2X_TA_14M120_SW_05M120.py` |
| `forex` | EURJPY | `EURJPY_HYB3NT_MS05M60_TA01M240_TA01M120_3_14_20` | MS_HYBRID_COMP | atr_norm ($78) | `PORTFOLIO_COMPONENT` | **+6.28%/yr** | +6.39%/yr (DD 10.24%, Cal 0.62, PF 1.16, 244t) | +6.17%/yr (DD 6.47%, Cal 0.95, PF 1.12, 280t) | `strategies/EURJPY/EURJPY_HYB3NT_MS05M60_TA01M240_TA01M120_3_14_20.py` |
| `forex` | EURJPY | `EURJPY_HYB2NT_MS05M60_SE02M180_3_26` | MS_HYBRID_COMP | atr_norm ($78) | `PORTFOLIO_COMPONENT` | **+3.01%/yr** | +2.10%/yr (DD 3.49%, Cal 0.60, PF 1.32, 36t) | +3.93%/yr (DD 5.29%, Cal 0.74, PF 1.56, 45t) | `strategies/EURJPY/EURJPY_HYB2NT_MS05M60_SE02M180_3_26.py` |
| `forex` | EURUSD | `EURUSD_COMP_3X_TA_22M180_SE_02M120_TA_13M120` | C01 | atr_norm ($72) | `STRICT_DEPLOYABLE` | **+14.33%/yr** | +23.01%/yr (DD 2.56%, Cal 8.99, PF 2.88, 75t) | +5.66%/yr (DD 4.28%, Cal 1.32, PF 1.43, 66t) | `strategies/EURUSD/EURUSD_COMP_3X_TA_22M180_SE_02M120_TA_13M120.py` |
| `forex` | EURUSD | `EURUSD_COMP_2X_TA_12M120_TA_22M180` | C01 | atr_norm ($88) | `STRICT_DEPLOYABLE` | **+11.15%/yr** | +12.05%/yr (DD 7.39%, Cal 1.63, PF 1.49, 97t) | +10.26%/yr (DD 8.19%, Cal 1.25, PF 1.30, 129t) | `strategies/EURUSD/EURUSD_COMP_2X_TA_12M120_TA_22M180.py` |
| `forex` | EURUSD | `EURUSD_COMP_3X_TA_14M120_TA_01M180_SE_02M120` | C01 | atr_norm ($75) | `STRICT_DEPLOYABLE` | **+9.29%/yr** | +9.60%/yr (DD 4.12%, Cal 2.33, PF 1.54, 92t) | +8.98%/yr (DD 9.37%, Cal 0.96, PF 1.33, 125t) | `strategies/EURUSD/EURUSD_COMP_3X_TA_14M120_TA_01M180_SE_02M120.py` |
| `forex` | EURUSD | `EURUSD_COMP_3X_TA_14M120_HX_01M180_TA_22M180` | C01 | atr_norm ($72) | `PORTFOLIO_COMPONENT` | **+7.63%/yr** | +5.98%/yr (DD 8.32%, Cal 0.72, PF 1.30, 87t) | +9.27%/yr (DD 6.19%, Cal 1.50, PF 1.37, 112t) | `strategies/EURUSD/EURUSD_COMP_3X_TA_14M120_HX_01M180_TA_22M180.py` |
| `forex` | EURUSD | `EURUSD_COMP_2X_TA_22M180_SE_02M60` | C01 | atr_norm ($75) | `STRICT_DEPLOYABLE` | **+6.97%/yr** | +4.97%/yr (DD 3.65%, Cal 1.36, PF 1.45, 53t) | +8.97%/yr (DD 5.23%, Cal 1.72, PF 2.14, 45t) | `strategies/EURUSD/EURUSD_COMP_2X_TA_22M180_SE_02M60.py` |
| `forex` | EURUSD | `EURUSD_COMP_3X_TA_13M240_TA_14M120_TA_22M180` | C01 | atr_norm ($72) | `PORTFOLIO_COMPONENT` | **+4.26%/yr** | +3.58%/yr (DD 4.99%, Cal 0.72, PF 1.26, 65t) | +4.95%/yr (DD 6.50%, Cal 0.76, PF 1.36, 65t) | `strategies/EURUSD/EURUSD_COMP_3X_TA_13M240_TA_14M120_TA_22M180.py` |
| `forex` | EURUSD | `EURUSD_TA_01_M240_D36_RAW` | TA_01 | atr_norm ($78) | `PORTFOLIO_COMPONENT` | **+4.20%/yr** | +3.81%/yr (DD 5.10%, Cal 0.75, PF 1.27, 67t) | +4.58%/yr (DD 5.19%, Cal 0.88, PF 1.23, 93t) | `strategies/EURUSD/EURUSD_TA_01_M240_D36_RAW.py` |
| `forex` | GBPJPY | `GBPJPY_COMP_3X_TA_01M120_SE_02M240_TA_01M240` | C01 | atr_norm ($72) | `PORTFOLIO_COMPONENT` | **+12.24%/yr** | +15.48%/yr (DD 10.50%, Cal 1.47, PF 1.28, 267t) | +8.99%/yr (DD 13.39%, Cal 0.67, PF 1.15, 292t) | `strategies/GBPJPY/GBPJPY_COMP_3X_TA_01M120_SE_02M240_TA_01M240.py` |
| `forex` | GBPJPY | `GBPJPY_COMP_3X_SE_02M240_TA_03M120_TA_02M240` | C01 | atr_norm ($68) | `STRICT_DEPLOYABLE` | **+9.86%/yr** | +10.14%/yr (DD 6.30%, Cal 1.61, PF 1.29, 211t) | +9.58%/yr (DD 9.54%, Cal 1.00, PF 1.26, 204t) | `strategies/GBPJPY/GBPJPY_COMP_3X_SE_02M240_TA_03M120_TA_02M240.py` |
| `forex` | GBPJPY | `GBPJPY_TA_03_M120_D30_RN` | TA_03 | atr_norm ($68) | `STRICT_DEPLOYABLE` | **+7.20%/yr** | +5.76%/yr (DD 6.14%, Cal 0.94, PF 1.28, 144t) | +8.64%/yr (DD 4.61%, Cal 1.87, PF 1.33, 168t) | `strategies/GBPJPY/GBPJPY_TA_03_M120_D30_RN.py` |
| `forex` | GBPJPY | `GBPJPY_HYB2TR_MS09M120_TA14M120_13_14` | MS_HYBRID_COMP | atr_norm ($78) | `PORTFOLIO_COMPONENT` | **+3.92%/yr** | +3.25%/yr (DD 5.59%, Cal 0.58, PF 1.23, 70t) | +4.59%/yr (DD 7.08%, Cal 0.65, PF 1.28, 91t) | `strategies/GBPJPY/GBPJPY_HYB2TR_MS09M120_TA14M120_13_14.py` |
| `forex` | GBPJPY | `GBPJPY_COMP_2X_TA_14M120_TA_23M120` | C01 | fixed 0.20 | `PORTFOLIO_COMPONENT` | **+2.91%/yr** | +2.96%/yr (DD 2.16%, Cal 1.37, PF 1.82, 36t) | +2.85%/yr (DD 4.98%, Cal 0.57, PF 1.34, 59t) | `strategies/GBPJPY/GBPJPY_COMP_2X_TA_14M120_TA_23M120.py` |
| `forex` | GBPUSD | `GBPUSD_MC3_MS04M60_MS04M120_MS01M120_2_5_12` | MS_COMP | atr_norm ($78) | `STRICT_DEPLOYABLE` | **+5.69%/yr** | +6.11%/yr (DD 6.32%, Cal 0.97, PF 1.41, 72t) | +5.28%/yr (DD 6.33%, Cal 0.83, PF 1.36, 69t) | `strategies/GBPUSD/GBPUSD_MC3_MS04M60_MS04M120_MS01M120_2_5_12.py` |
| `forex` | GBPUSD | `GBPUSD_MX_03_M120_REF018` | MX_03 | atr_norm ($75) | `PORTFOLIO_COMPONENT` | **+4.73%/yr** | +3.06%/yr (DD 4.92%, Cal 0.62, PF 1.20, 105t) | +6.40%/yr (DD 5.06%, Cal 1.26, PF 1.39, 131t) | `strategies/GBPUSD/GBPUSD_MX_03_M120_REF018.py` |
| `forex` | USDCAD | `USDCAD_COMP_3X_SW_03M240_OX_01M180_OX_01M240` | C01 | atr_norm ($86) | `STRICT_DEPLOYABLE` | **+10.80%/yr** | +6.10%/yr (DD 4.49%, Cal 1.36, PF 1.24, 93t) | +15.49%/yr (DD 5.83%, Cal 2.66, PF 1.53, 117t) | `strategies/USDCAD/USDCAD_COMP_3X_SW_03M240_OX_01M180_OX_01M240.py` |
| `forex` | USDCAD | `USDCAD_MR_01_M240_REF007` | MR_01 | atr_norm ($72) | `PORTFOLIO_COMPONENT` | **+6.51%/yr** | +7.23%/yr (DD 3.65%, Cal 1.98, PF 2.58, 30t) | +5.79%/yr (DD 2.92%, Cal 1.98, PF 2.17, 29t) | `strategies/USDCAD/USDCAD_MR_01_M240_REF007.py` |
| `forex` | USDCAD | `USDCAD_COMP_2X_SW_04M240_CX_03M240` | C01 | atr_norm ($85) | `PORTFOLIO_COMPONENT` | **+3.93%/yr** | +5.35%/yr (DD 4.31%, Cal 1.24, PF 1.46, 56t) | +2.50%/yr (DD 4.38%, Cal 0.57, PF 1.17, 66t) | `strategies/USDCAD/USDCAD_COMP_2X_SW_04M240_CX_03M240.py` |
| `forex` | USDCHF | `USDCHF_MC3_MS05M60_MS05M120_MS01M240_2_8_10` | MS_COMP | atr_norm ($78) | `PORTFOLIO_COMPONENT` | **+3.88%/yr** | +4.66%/yr (DD 3.70%, Cal 1.26, PF 1.45, 58t) | +3.09%/yr (DD 3.65%, Cal 0.85, PF 1.49, 40t) | `strategies/USDCHF/USDCHF_MC3_MS05M60_MS05M120_MS01M240_2_8_10.py` |
| `forex` | USDCHF | `USDCHF_COMP_2X_QX_01M180_AX_03M240` | C01 | atr_norm ($84) | `PORTFOLIO_COMPONENT` | **+3.13%/yr** | +3.44%/yr (DD 5.47%, Cal 0.63, PF 1.47, 32t) | +2.81%/yr (DD 3.73%, Cal 0.75, PF 1.29, 42t) | `strategies/USDCHF/USDCHF_COMP_2X_QX_01M180_AX_03M240.py` |
| `forex` | USDCHF | `USDCHF_TA_17_M180_D26_RAW` | TA_17 | atr_norm ($78) | `PORTFOLIO_COMPONENT` | **+3.08%/yr** | +3.74%/yr (DD 5.74%, Cal 0.65, PF 1.54, 35t) | +2.42%/yr (DD 2.88%, Cal 0.84, PF 1.72, 20t) | `strategies/USDCHF/USDCHF_TA_17_M180_D26_RAW.py` |
| `metal` | XAUUSD | `XAUUSD_C2_4X_HX_01M180_TA_01M60_SE_01M240` | C01_V2 | atr_norm ($75) | `PORTFOLIO_COMPONENT` | **+6.46%/yr** | +5.44%/yr (DD 9.23%, Cal 0.59, PF 1.19, 136t) | +7.47%/yr (DD 6.52%, Cal 1.15, PF 1.21, 159t) | `strategies/XAUUSD/XAUUSD_C2_4X_HX_01M180_TA_01M60_SE_01M240.py` |
| `metal` | XAUUSD | `XAUUSD_TA_03_M240_S15_010` | TA_03 | atr_norm ($75) | `STRICT_DEPLOYABLE` | **+5.13%/yr** | +4.56%/yr (DD 5.21%, Cal 0.88, PF 1.30, 65t) | +5.69%/yr (DD 5.83%, Cal 0.98, PF 1.35, 69t) | `strategies/XAUUSD/XAUUSD_TA_03_M240_S15_010.py` |
| `metal` | XAUUSD | `XAUUSD_RX_03_M240_REF021` | RX_03 | atr_norm ($75) | `PORTFOLIO_COMPONENT` | **+4.18%/yr** | +4.99%/yr (DD 3.08%, Cal 1.62, PF 1.63, 35t) | +3.36%/yr (DD 4.23%, Cal 0.79, PF 1.67, 24t) | `strategies/XAUUSD/XAUUSD_RX_03_M240_REF021.py` |
| `index` | FRXEUR | `FRXEUR_CX_03_M240_REF055` | CX_03 | atr_norm ($75) | `PORTFOLIO_COMPONENT` | **+4.50%/yr** | +4.72%/yr (DD 3.88%, Cal 1.22, PF 1.73, 41t) | +4.09%/yr (DD 3.14%, Cal 1.30, PF 1.64, 20t) | `strategies/FRXEUR/FRXEUR_CX_03_M240_REF055.py` |
| `index` | HKXHKD | `HKXHKD_IXRC_NT_2X_IX_02M180_IX_10M120_0016` | IX_COMP_NT | atr_norm ($75) | `STRICT_DEPLOYABLE` | **+8.21%/yr** | +7.35%/yr (DD 5.51%, Cal 1.33, PF 1.61, 97t) | +9.81%/yr (DD 3.66%, Cal 2.68, PF 1.57, 86t) | `strategies/HKXHKD/HKXHKD_IXRC_NT_2X_IX_02M180_IX_10M120_0016.py` |
| `index` | HKXHKD | `HKXHKD_IXSC_NT_3X_MR_01M240_IX_13M240_CM_08M120_031213` | IX_COMP_NT | atr_norm ($75) | `PORTFOLIO_COMPONENT` | **+4.96%/yr** | +2.34%/yr (DD 3.23%, Cal 0.72, PF 1.34, 53t) | +9.80%/yr (DD 3.12%, Cal 3.14, PF 1.92, 49t) | `strategies/HKXHKD/HKXHKD_IXSC_NT_3X_MR_01M240_IX_13M240_CM_08M120_031213.py` |
| `index` | HKXHKD | `HKXHKD_IXSC_NT_4X_IX_14M180_SW_03M120_MR_01M180_HX_02M1_00010824` | IX_COMP_NT | atr_norm ($75) | `PORTFOLIO_COMPONENT` | **+4.08%/yr** | +3.65%/yr (DD 6.25%, Cal 0.58, PF 1.26, 80t) | +4.88%/yr (DD 3.63%, Cal 1.34, PF 1.34, 50t) | `strategies/HKXHKD/HKXHKD_IXSC_NT_4X_IX_14M180_SW_03M120_MR_01M180_HX_02M1_00010824.py` |
| `index` | HKXHKD | `HKXHKD_IXRC_NT_2X_CM_01M120_IX_24M240_0222` | IX_COMP_NT | atr_norm ($75) | `PORTFOLIO_COMPONENT` | **+3.04%/yr** | +3.76%/yr (DD 4.17%, Cal 0.90, PF 1.49, 64t) | +1.72%/yr (DD 2.53%, Cal 0.68, PF 1.23, 34t) | `strategies/HKXHKD/HKXHKD_IXRC_NT_2X_CM_01M120_IX_24M240_0222.py` |
| `index` | SPXUSD | `SPXUSD_IXRC_NT_3X_CM_01M240_SE_08M120_IX_23M180_011031` | IX_COMP_NT | atr_norm ($75) | `STRICT_DEPLOYABLE` | **+5.52%/yr** | +4.42%/yr (DD 2.61%, Cal 1.69, PF 1.87, 58t) | +7.56%/yr (DD 4.34%, Cal 1.74, PF 1.59, 63t) | `strategies/SPXUSD/SPXUSD_IXRC_NT_3X_CM_01M240_SE_08M120_IX_23M180_011031.py` |
| `index` | SPXUSD | `SPXUSD_IXRC2_NT_3X_CM_01M240_VX_02M120_IX_30M240_010521` | IX_COMP_NT | atr_norm ($75) | `PORTFOLIO_COMPONENT` | **+4.10%/yr** | +2.17%/yr (DD 3.33%, Cal 0.65, PF 1.30, 57t) | +7.66%/yr (DD 3.83%, Cal 2.00, PF 1.89, 41t) | `strategies/SPXUSD/SPXUSD_IXRC2_NT_3X_CM_01M240_VX_02M120_IX_30M240_010521.py` |
| `index` | SPXUSD | `SPXUSD_IXRC2_NTC3_2X_IX_11M180_CM_08M240_0819` | IX_COMP_NT | atr_norm ($75) | `PORTFOLIO_COMPONENT` | **+3.26%/yr** | +2.64%/yr (DD 4.04%, Cal 0.65, PF 1.29, 79t) | +4.40%/yr (DD 4.16%, Cal 1.06, PF 1.27, 84t) | `strategies/SPXUSD/SPXUSD_IXRC2_NTC3_2X_IX_11M180_CM_08M240_0819.py` |
| `index` | UKXGBP | `UKXGBP_IXSC_NT_4X_TA_17M120_IX_15M60_CM_05M60_IX_12M60_03252627` | IX_COMP_NT | atr_norm ($75) | `STRICT_DEPLOYABLE` | **+6.85%/yr** | +7.38%/yr (DD 5.73%, Cal 1.29, PF 1.28, 170t) | +5.86%/yr (DD 5.93%, Cal 0.99, PF 1.23, 97t) | `strategies/UKXGBP/UKXGBP_IXSC_NT_4X_TA_17M120_IX_15M60_CM_05M60_IX_12M60_03252627.py` |
| `index` | UKXGBP | `UKXGBP_IXRC_NT_2X_SE_11M240_IX_12M60_1127` | IX_COMP_NT | atr_norm ($75) | `PORTFOLIO_COMPONENT` | **+4.26%/yr** | +5.01%/yr (DD 5.08%, Cal 0.99, PF 1.71, 53t) | +2.89%/yr (DD 2.39%, Cal 1.21, PF 1.37, 29t) | `strategies/UKXGBP/UKXGBP_IXRC_NT_2X_SE_11M240_IX_12M60_1127.py` |
| `index` | UKXGBP | `UKXGBP_QX_02_M120_REF061` | QX_02 | atr_norm ($75) | `PORTFOLIO_COMPONENT` | **+2.68%/yr** | +3.09%/yr (DD 3.06%, Cal 1.01, PF 1.85, 26t) | +1.93%/yr (DD 3.05%, Cal 0.63, PF 1.31, 20t) | `strategies/UKXGBP/UKXGBP_QX_02_M120_REF061.py` |

> [!NOTE]
> `v5.0/` (including `v5.0/FLEET_MANIFEST.json`) remains strictly unmodified as the frozen v5.0 baseline.
