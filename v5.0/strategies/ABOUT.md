# `v5.0/strategies/` — Certified 33-Strategy FX Roster (14 Pair Directories)

## Purpose & Role

Holds the **33 certified `v5.0` FX strategy modules** (`8` single `Intraday10YrStrategy` + `25` composite `CompositeIntraday10YrStrategy`), matching `deployable_10yr_fleet/strategies/` exactly. Out of `14` FX pair directories, **`8` are populated** and **`6` are empty** (zero certified strategies in `v5.0`).

## Key Subfolders (14 Symbol Subdirs: 8 Populated, 6 Empty)

| Symbol | Status | Count | Files |
| :--- | :--- | ---: | :--- |
| `AUDCAD/` | Empty | 0 | — |
| `AUDJPY/` | Populated | 3 | `AUDJPY_COMP_2X_SW_04M120_TA_02M180.py`, `AUDJPY_COMP_3X_TA_09M180_TA_14M60_TA_22M120.py`, `AUDJPY_TA_14_M180_D33_RN.py` |
| `AUDNZD/` | Empty | 0 | — |
| `AUDUSD/` | Populated | 1 | `AUDUSD_SX_01_M180_REF036.py` |
| `EURGBP/` | Empty | 0 | — |
| `EURJPY/` | Populated | 12 | `EURJPY_TA_01_M240_D14_RN.py`, 3× `COMP_2X` (`TA_14M120_{SE_02M240,SW_05M120,TA_10M180}`), 8× `COMP_3X` (`SE_01M60_TA_01M180_TA_01M120`, `SE_01M60_TA_01M240_TA_12M120`, `SE_08M60_TA_01M180_TA_03M240`, `TA_01M180_TA_03M240_TA_14M120`, `TA_01M180_TA_03M240_TA_19M180`, `TA_01M240_TA_09M240_SE_01M60`, `TA_01M240_TA_12M120_TA_01M180`, `TA_03M240_TA_01M120_TA_14M120`) |
| `EURNZD/` | Empty | 0 | — |
| `EURUSD/` | Populated | 7 | `EURUSD_TA_01_M240_D36_RAW.py`, 2× `COMP_2X` (`TA_12M120_TA_22M180`, `TA_22M180_SE_02M60`), 4× `COMP_3X` (`TA_13M240_TA_14M120_TA_22M180`, `TA_14M120_HX_01M180_TA_22M180`, `TA_14M120_TA_01M180_SE_02M120`, `TA_22M180_SE_02M120_TA_13M120`) |
| `GBPCHF/` | Empty | 0 | — |
| `GBPJPY/` | Populated | 4 | `GBPJPY_TA_03_M120_D30_RN.py`, `GBPJPY_COMP_2X_TA_14M120_TA_23M120.py`, `GBPJPY_COMP_3X_SE_02M240_TA_03M120_TA_02M240.py`, `GBPJPY_COMP_3X_TA_01M120_SE_02M240_TA_01M240.py` |
| `GBPUSD/` | Populated | 1 | `GBPUSD_MX_03_M120_REF018.py` |
| `NZDCAD/` | Empty | 0 | — |
| `USDCAD/` | Populated | 3 | `USDCAD_MR_01_M240_REF007.py`, `USDCAD_COMP_2X_SW_04M240_CX_03M240.py`, `USDCAD_COMP_3X_SW_03M240_OX_01M180_OX_01M240.py` |
| `USDCHF/` | Populated | 2 | `USDCHF_TA_17_M180_D26_RAW.py`, `USDCHF_COMP_2X_QX_01M180_AX_03M240.py` |

## Core Files & Key Symbols

- Single-family files (`8`): `class Intraday10YrStrategy(__init__, compute_lots, generate_signals)`, constants `FAMILY`, `PARAMS`.
- Composite files (`25`): `class CompositeIntraday10YrStrategy(__init__, [compute_lots,] generate_signals)`, constant `COMPONENTS`. Fixed-lot exceptions omitting `compute_lots`: `EURJPY_COMP_3X_SE_08M60_TA_01M180_TA_03M240`, `EURJPY_COMP_3X_TA_01M180_TA_03M240_TA_19M180`, `GBPJPY_COMP_2X_TA_14M120_TA_23M120`.
- Full per-file family/param details mirror `deployable_10yr_fleet/strategies/ABOUT.md` and `../README.md`.

## Governing AGENTS.md Rules

- Strictly causal, Gate-0 verified (`33/33`); `USDJPY` permanently excluded.
