# `deployable_10yr_fleet/strategies/` — 33 Certified 10-Year FX Strategy Modules

## Purpose & Role

Contains all **33 standalone and composite Python strategy modules** (`8` single-family `Intraday10YrStrategy` + `25` multi-regime `CompositeIntraday10YrStrategy`) matching `v5.0/strategies/` filename-for-filename. Adds 3 composites over `deployed_v5_backtest/strategies/`: `AUDJPY_COMP_2X_SW_04M120_TA_02M180.py`, `USDCAD_COMP_3X_SW_03M240_OX_01M180_OX_01M240.py`, and `USDCHF_COMP_2X_QX_01M180_AX_03M240.py`.

## Key Subfolders (8 Symbols, 33 `.py` Files)

| Symbol | Count | Single | Composite | Added vs `deployed_v5_backtest` |
| :--- | ---: | ---: | ---: | :--- |
| `AUDJPY/` | 3 | 1 | 2 | `+ AUDJPY_COMP_2X_SW_04M120_TA_02M180.py` |
| `AUDUSD/` | 1 | 1 | 0 | — |
| `EURJPY/` | 12 | 1 | 11 | — |
| `EURUSD/` | 7 | 1 | 6 | — |
| `GBPJPY/` | 4 | 1 | 3 | — |
| `GBPUSD/` | 1 | 1 | 0 | — |
| `USDCAD/` | 3 | 1 | 2 | `+ USDCAD_COMP_3X_SW_03M240_OX_01M180_OX_01M240.py` |
| `USDCHF/` | 2 | 1 | 1 | `+ USDCHF_COMP_2X_QX_01M180_AX_03M240.py` |

## Core Files & Key Symbols

All single modules define `class Intraday10YrStrategy(__init__, compute_lots, generate_signals)` with `FAMILY` and `PARAMS`. Composites define `class CompositeIntraday10YrStrategy(__init__, [compute_lots,] generate_signals)` with `COMPONENTS` (note: `EURJPY_COMP_3X_SE_08M60_TA_01M180_TA_03M240`, `EURJPY_COMP_3X_TA_01M180_TA_03M240_TA_19M180`, and `GBPJPY_COMP_2X_TA_14M120_TA_23M120` omit `compute_lots` and run fixed-lot).

- **`AUDJPY/` (3)**: `AUDJPY_COMP_2X_SW_04M120_TA_02M180.py` (`SW_04` M120, `TA_02` M180), `AUDJPY_COMP_3X_TA_09M180_TA_14M60_TA_22M120.py`, `AUDJPY_TA_14_M180_D33_RN.py` (`TA_14` M180).
- **`AUDUSD/` (1)**: `AUDUSD_SX_01_M180_REF036.py` (`SX_01` M180).
- **`EURJPY/` (12)**: `EURJPY_TA_01_M240_D14_RN.py` (`TA_01` M240); `COMP_2X` (`TA_14M120_SE_02M240`, `TA_14M120_SW_05M120`, `TA_14M120_TA_10M180`); `COMP_3X` (`SE_01M60_TA_01M180_TA_01M120`, `SE_01M60_TA_01M240_TA_12M120`, `SE_08M60_TA_01M180_TA_03M240`, `TA_01M180_TA_03M240_TA_14M120`, `TA_01M180_TA_03M240_TA_19M180`, `TA_01M240_TA_09M240_SE_01M60`, `TA_01M240_TA_12M120_TA_01M180`, `TA_03M240_TA_01M120_TA_14M120`).
- **`EURUSD/` (7)**: `EURUSD_TA_01_M240_D36_RAW.py` (`TA_01` M240); `COMP_2X` (`TA_12M120_TA_22M180`, `TA_22M180_SE_02M60`); `COMP_3X` (`TA_13M240_TA_14M120_TA_22M180`, `TA_14M120_HX_01M180_TA_22M180`, `TA_14M120_TA_01M180_SE_02M120`, `TA_22M180_SE_02M120_TA_13M120`).
- **`GBPJPY/` (4)**: `GBPJPY_TA_03_M120_D30_RN.py` (`TA_03` M120); `COMP_2X` (`TA_14M120_TA_23M120`); `COMP_3X` (`SE_02M240_TA_03M120_TA_02M240`, `TA_01M120_SE_02M240_TA_01M240`).
- **`GBPUSD/` (1)**: `GBPUSD_MX_03_M120_REF018.py` (`MX_03` M120).
- **`USDCAD/` (3)**: `USDCAD_MR_01_M240_REF007.py` (`MR_01` M240); `USDCAD_COMP_2X_SW_04M240_CX_03M240.py`; `USDCAD_COMP_3X_SW_03M240_OX_01M180_OX_01M240.py` (`SW_03` M240, `OX_01` M180/M240).
- **`USDCHF/` (2)**: `USDCHF_TA_17_M180_D26_RAW.py` (`TA_17` M180); `USDCHF_COMP_2X_QX_01M180_AX_03M240.py` (`QX_01` M180, `AX_03` M240).

## Governing AGENTS.md Rules

- Strictly causal, Gate-0 verified (`33/33` in `../PORTFOLIO_10YR_REPORT.json`).
- Excludes `USDJPY` and `USATECHIDXUSD`.
