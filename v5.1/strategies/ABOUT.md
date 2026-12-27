# `v5.1/strategies/` — 52 Multi-Asset Strategy Modules (13 Symbols)

## Purpose & Role

Holds all **52 certified `v5.1` strategy modules** (`12` single-family + `40` composite) across `13` active symbols: `38` FX (`8` pairs), `11` equity index (`4` indices), and `3` gold (`XAUUSD`). Includes all `33` strategies from `v5.0/strategies/` plus `19` newly promoted strategies (`5` microstructure composites from `v5.0/four_frontiers/plan2_microstructure/wave2`, `1` `FRXEUR` from `v5.0/macro_strategies`, and `13` index/gold specialists).

## Key Subfolders (13 Symbol Dirs, 52 `.py` Files)

| Symbol | Asset Class | Count | New vs `v5.0` | Strategy Class Breakdown |
| :--- | :--- | ---: | ---: | :--- |
| `AUDJPY/` | FX | 3 | 0 | 1 `Intraday10YrStrategy`, 2 `CompositeIntraday10YrStrategy` |
| `AUDUSD/` | FX | 1 | 0 | 1 `Intraday10YrStrategy` |
| `EURJPY/` | FX | 14 | +2 | +2 `CompositeMicrostructure10YrStrategy` (`HYB2NT_MS05M60_SE02M180`, `HYB3NT_MS05M60_TA01M240_TA01M120`) |
| `EURUSD/` | FX | 7 | 0 | 1 single, 6 composite |
| `FRXEUR/` | Index | 1 | +1 | `FRXEUR_CX_03_M240_REF055.py` (`Intraday10YrStrategy`, `CX_03`) |
| `GBPJPY/` | FX | 5 | +1 | +`GBPJPY_HYB2TR_MS09M120_TA14M120_13_14.py` (`CompositeMicrostructure10YrStrategy`) |
| `GBPUSD/` | FX | 2 | +1 | +`GBPUSD_MC3_MS04M60_MS04M120_MS01M120_2_5_12.py` (`CompositeMicrostructure10YrStrategy`) |
| `HKXHKD/` | Index | 4 | +4 | 4× `IndexCompositeStrategy` (`IXRC_NT_2X`×2, `IXSC_NT_3X`, `IXSC_NT_4X`) |
| `SPXUSD/` | Index | 3 | +3 | 3× `IndexCompositeStrategy` (`IXRC2_NTC3_2X`, `IXRC2_NT_3X`, `IXRC_NT_3X`) |
| `UKXGBP/` | Index | 3 | +3 | 2× `IndexCompositeStrategy` (`IXRC_NT_2X`, `IXSC_NT_4X`) + `UKXGBP_QX_02_M120_REF061.py` (`QX_02`) |
| `USDCAD/` | FX | 3 | 0 | 1 single, 2 composite |
| `USDCHF/` | FX | 3 | +1 | +`USDCHF_MC3_MS05M60_MS05M120_MS01M240_2_8_10.py` (`CompositeMicrostructure10YrStrategy`) |
| `XAUUSD/` | Gold | 3 | +3 | `XAUUSD_C2_4X_HX_01M180_TA_01M60_SE_01M240.py` (`CompositeV2Intraday10YrStrategy`), `XAUUSD_RX_03_M240_REF021.py` (`RX_03`), `XAUUSD_TA_03_M240_S15_010.py` (`TA_03`) |

## Core Files & Key Symbols (19 New Modules vs `v5.0`)

All classes implement `__init__`, `compute_lots`, and `generate_signals` (`CompositeMicrostructure10YrStrategy`, `IndexCompositeStrategy`, `CompositeV2Intraday10YrStrategy`, `Intraday10YrStrategy`):
- `EURJPY`: `EURJPY_HYB2NT_MS05M60_SE02M180_3_26.py`, `EURJPY_HYB3NT_MS05M60_TA01M240_TA01M120_3_14_20.py`
- `FRXEUR`: `FRXEUR_CX_03_M240_REF055.py` (`FAMILY='CX_03'`)
- `GBPJPY`: `GBPJPY_HYB2TR_MS09M120_TA14M120_13_14.py`
- `GBPUSD`: `GBPUSD_MC3_MS04M60_MS04M120_MS01M120_2_5_12.py`
- `HKXHKD`: `HKXHKD_IXRC_NT_2X_CM_01M120_IX_24M240_0222.py` (long_only), `HKXHKD_IXRC_NT_2X_IX_02M180_IX_10M120_0016.py`, `HKXHKD_IXSC_NT_3X_MR_01M240_IX_13M240_CM_08M120_031213.py`, `HKXHKD_IXSC_NT_4X_IX_14M180_SW_03M120_MR_01M180_HX_02M1_00010824.py`
- `SPXUSD`: `SPXUSD_IXRC2_NTC3_2X_IX_11M180_CM_08M240_0819.py`, `SPXUSD_IXRC2_NT_3X_CM_01M240_VX_02M120_IX_30M240_010521.py` (long_only), `SPXUSD_IXRC_NT_3X_CM_01M240_SE_08M120_IX_23M180_011031.py`
- `UKXGBP`: `UKXGBP_IXRC_NT_2X_SE_11M240_IX_12M60_1127.py`, `UKXGBP_IXSC_NT_4X_TA_17M120_IX_15M60_CM_05M60_IX_12M60_03252627.py`, `UKXGBP_QX_02_M120_REF061.py` (`FAMILY='QX_02'`)
- `USDCHF`: `USDCHF_MC3_MS05M60_MS05M120_MS01M240_2_8_10.py`
- `XAUUSD`: `XAUUSD_C2_4X_HX_01M180_TA_01M60_SE_01M240.py`, `XAUUSD_RX_03_M240_REF021.py` (`FAMILY='RX_03'`), `XAUUSD_TA_03_M240_S15_010.py` (`FAMILY='TA_03'`)

The remaining `33` files match `v5.0/strategies/ABOUT.md`.

## Governing AGENTS.md Rules

- Strictly causal, Gate-0 verified; `USDJPY` and `USATECHIDXUSD` excluded.
