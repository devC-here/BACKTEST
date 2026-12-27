# `deployed_v5_backtest/strategies/` — Deployed v5.0.11 30-Strategy FX Roster

## Purpose & Role

Houses the exact **30 standalone Python strategy modules** bundled inside the deployed `v5.0.11` backtest package (`8` single-family `Intraday10YrStrategy` + `22` multi-regime `CompositeIntraday10YrStrategy`). Every file defines `generate_signals(...)` (and most define `compute_lots(...)`) consuming vendored `ta_edge_sop/` and `tick_engine/` helpers.

> Note: Compared to `deployable_10yr_fleet/strategies/` and `v5.0/strategies/` (`33` strategies), this deployed snapshot omits `3` strategies: `AUDJPY_COMP_2X_SW_04M120_TA_02M180`, `USDCAD_COMP_3X_SW_03M240_OX_01M180_OX_01M240`, and `USDCHF_COMP_2X_QX_01M180_AX_03M240`.

## Key Subfolders (8 Symbols, 30 `.py` Files)

| Symbol | Count | Single | Composite | Strategies |
| :--- | ---: | ---: | ---: | :--- |
| `AUDJPY/` | 2 | 1 | 1 | `AUDJPY_TA_14_M180_D33_RN.py`, `AUDJPY_COMP_3X_TA_09M180_TA_14M60_TA_22M120.py` |
| `AUDUSD/` | 1 | 1 | 0 | `AUDUSD_SX_01_M180_REF036.py` |
| `EURJPY/` | 12 | 1 | 11 | `EURJPY_TA_01_M240_D14_RN.py`, 3× `COMP_2X`, 8× `COMP_3X` (listed below) |
| `EURUSD/` | 7 | 1 | 6 | `EURUSD_TA_01_M240_D36_RAW.py`, 2× `COMP_2X`, 4× `COMP_3X` (listed below) |
| `GBPJPY/` | 4 | 1 | 3 | `GBPJPY_TA_03_M120_D30_RN.py`, 1× `COMP_2X`, 2× `COMP_3X` (listed below) |
| `GBPUSD/` | 1 | 1 | 0 | `GBPUSD_MX_03_M120_REF018.py` |
| `USDCAD/` | 2 | 1 | 1 | `USDCAD_MR_01_M240_REF007.py`, `USDCAD_COMP_2X_SW_04M240_CX_03M240.py` |
| `USDCHF/` | 1 | 1 | 0 | `USDCHF_TA_17_M180_D26_RAW.py` |

## Core Files & Key Symbols

All single strategies expose `class Intraday10YrStrategy(__init__, compute_lots, generate_signals)` with `FAMILY` and `PARAMS`; composite strategies expose `class CompositeIntraday10YrStrategy(__init__, [compute_lots,] generate_signals)` with `COMPONENTS` (list of `{family, tf, params}`).

| Symbol | File | Class / Methods | Family / Primary Components | Key Param Hint |
| :--- | :--- | :--- | :--- | :--- |
| `AUDJPY` | `AUDJPY_COMP_3X_TA_09M180_TA_14M60_TA_22M120.py` | `CompositeIntraday10YrStrategy` (`compute_lots`, `generate_signals`) | `TA_09` M180, `TA_14` M60, `TA_22` M120 | `sw=16, h4_guard` |
| `AUDJPY` | `AUDJPY_TA_14_M180_D33_RN.py` | `Intraday10YrStrategy` (`compute_lots`, `generate_signals`) | `TA_14` M180 | `trip=[8,21,55], osc=ibs, er_min=0.25` |
| `AUDUSD` | `AUDUSD_SX_01_M180_REF036.py` | `Intraday10YrStrategy` (`compute_lots`, `generate_signals`) | `SX_01` M180 | `lvl_mode=wk_mon_union, trap_2b, be_ratchet` |
| `EURJPY` | `EURJPY_COMP_2X_TA_14M120_SE_02M240.py` | `CompositeIntraday10YrStrategy` (`compute_lots`, `generate_signals`) | `TA_14` M120, `SE_02` M240 | `trip=[8,21,55], er_min=0.35` |
| `EURJPY` | `EURJPY_COMP_2X_TA_14M120_SW_05M120.py` | `CompositeIntraday10YrStrategy` (`compute_lots`, `generate_signals`) | `TA_14` M120, `SW_05` M120 | `trip=[8,21,55], er_min=0.35` |
| `EURJPY` | `EURJPY_COMP_2X_TA_14M120_TA_10M180.py` | `CompositeIntraday10YrStrategy` (`compute_lots`, `generate_signals`) | `TA_14` M120, `TA_10` M180 | `trip=[8,21,55], er_min=0.35` |
| `EURJPY` | `EURJPY_COMP_3X_SE_01M60_TA_01M180_TA_01M120.py` | `CompositeIntraday10YrStrategy` (`compute_lots`, `generate_signals`) | `SE_01` M60, `TA_01` M180/M120 | `tom_fade_post, momentum` |
| `EURJPY` | `EURJPY_COMP_3X_SE_01M60_TA_01M240_TA_12M120.py` | `CompositeIntraday10YrStrategy` (`compute_lots`, `generate_signals`) | `SE_01` M60, `TA_01` M240, `TA_12` M120 | `tom_fade_post, momentum` |
| `EURJPY` | `EURJPY_COMP_3X_SE_08M60_TA_01M180_TA_03M240.py` | `CompositeIntraday10YrStrategy` (`generate_signals` only, fixed lot) | `SE_08` M60, `TA_01` M180, `TA_03` M240 | `break_follow, ext_th=2.6` |
| `EURJPY` | `EURJPY_COMP_3X_TA_01M180_TA_03M240_TA_14M120.py` | `CompositeIntraday10YrStrategy` (`compute_lots`, `generate_signals`) | `TA_01` M180, `TA_03` M240, `TA_14` M120 | `fade_l3_h3, all_clean` |
| `EURJPY` | `EURJPY_COMP_3X_TA_01M180_TA_03M240_TA_19M180.py` | `CompositeIntraday10YrStrategy` (`generate_signals` only, fixed lot) | `TA_01` M180, `TA_03` M240, `TA_19` M180 | `fade_l3_h3, all_clean` |
| `EURJPY` | `EURJPY_COMP_3X_TA_01M240_TA_09M240_SE_01M60.py` | `CompositeIntraday10YrStrategy` (`compute_lots`, `generate_signals`) | `TA_01`/`TA_09` M240, `SE_01` M60 | `fade_l3_h3, london_ny` |
| `EURJPY` | `EURJPY_COMP_3X_TA_01M240_TA_12M120_TA_01M180.py` | `CompositeIntraday10YrStrategy` (`compute_lots`, `generate_signals`) | `TA_01` M240/M180, `TA_12` M120 | `fade_l3_h3, london_ny` |
| `EURJPY` | `EURJPY_COMP_3X_TA_03M240_TA_01M120_TA_14M120.py` | `CompositeIntraday10YrStrategy` (`compute_lots`, `generate_signals`) | `TA_03` M240, `TA_01`/`TA_14` M120 | `don_p=30, er_min=0.25, body_ratio=0.58` |
| `EURJPY` | `EURJPY_TA_01_M240_D14_RN.py` | `Intraday10YrStrategy` (`compute_lots`, `generate_signals`) | `TA_01` M240 | `fade_l3_h3, chandelier_15` |
| `EURUSD` | `EURUSD_COMP_2X_TA_12M120_TA_22M180.py` | `CompositeIntraday10YrStrategy` (`compute_lots`, `generate_signals`) | `TA_12` M120, `TA_22` M180 | `kumo_break, all_clean` |
| `EURUSD` | `EURUSD_COMP_2X_TA_22M180_SE_02M60.py` | `CompositeIntraday10YrStrategy` (`compute_lots`, `generate_signals`) | `TA_22` M180, `SE_02` M60 | `asian_z_fade, z_th=1.7, ibs_th=0.4` |
| `EURUSD` | `EURUSD_COMP_3X_TA_13M240_TA_14M120_TA_22M180.py` | `CompositeIntraday10YrStrategy` (`compute_lots`, `generate_signals`) | `TA_13` M240, `TA_14` M120, `TA_22` M180 | `di_pullback, adx_min=18.0` |
| `EURUSD` | `EURUSD_COMP_3X_TA_14M120_HX_01M180_TA_22M180.py` | `CompositeIntraday10YrStrategy` (`compute_lots`, `generate_signals`) | `TA_14` M120, `HX_01`/`TA_22` M180 | `trip=[5,15,40], er_min=0.35` |
| `EURUSD` | `EURUSD_COMP_3X_TA_14M120_TA_01M180_SE_02M120.py` | `CompositeIntraday10YrStrategy` (`compute_lots`, `generate_signals`) | `TA_14` M120, `TA_01` M180, `SE_02` M120 | `trip=[5,15,40], er_min=0.35` |
| `EURUSD` | `EURUSD_COMP_3X_TA_22M180_SE_02M120_TA_13M120.py` | `CompositeIntraday10YrStrategy` (`compute_lots`, `generate_signals`) | `TA_22` M180, `SE_02`/`TA_13` M120 | `asian_z_fade, z_th=1.7, ibs_th=0.4` |
| `EURUSD` | `EURUSD_TA_01_M240_D36_RAW.py` | `Intraday10YrStrategy` (`compute_lots`, `generate_signals`) | `TA_01` M240 | `weekly_s1_r1, tp_time` |
| `GBPJPY` | `GBPJPY_COMP_2X_TA_14M120_TA_23M120.py` | `CompositeIntraday10YrStrategy` (`generate_signals` only, fixed lot) | `TA_14`/`TA_23` M120 | `trip=[8,21,55], osc=rsi3, er_min=0.15` |
| `GBPJPY` | `GBPJPY_COMP_3X_SE_02M240_TA_03M120_TA_02M240.py` | `CompositeIntraday10YrStrategy` (`compute_lots`, `generate_signals`) | `SE_02`/`TA_02` M240, `TA_03` M120 | `win=[12,14], all_wk, fade` |
| `GBPJPY` | `GBPJPY_COMP_3X_TA_01M120_SE_02M240_TA_01M240.py` | `CompositeIntraday10YrStrategy` (`compute_lots`, `generate_signals`) | `TA_01` M120/M240, `SE_02` M240 | `fade_l3_h3, all_clean` |
| `GBPJPY` | `GBPJPY_TA_03_M120_D30_RN.py` | `Intraday10YrStrategy` (`compute_lots`, `generate_signals`) | `TA_03` M120 | `don_p=30, er_min=0.15, h4_guard` |
| `GBPUSD` | `GBPUSD_MX_03_M120_REF018.py` | `Intraday10YrStrategy` (`compute_lots`, `generate_signals`) | `MX_03` M120 | `atr_band, band_k=1.75, er_max=0.3, h4_guard` |
| `USDCAD` | `USDCAD_COMP_2X_SW_04M240_CX_03M240.py` | `CompositeIntraday10YrStrategy` (`compute_lots`, `generate_signals`) | `SW_04`/`CX_03` M240 | `comp_th=0.92, don_p=20, adx_min=14.0` |
| `USDCAD` | `USDCAD_MR_01_M240_REF007.py` | `Intraday10YrStrategy` (`compute_lots`, `generate_signals`) | `MR_01` M240 | `z_len=24, z_th=1.95, er_max=0.42, h4_guard` |
| `USDCHF` | `USDCHF_TA_17_M180_D26_RAW.py` | `Intraday10YrStrategy` (`compute_lots`, `generate_signals`) | `TA_17` M180 | `z_len=34, z_th=1.3, rsi_len=14, london_ny` |

## Governing AGENTS.md Rules

- Strictly causal, zero lookahead (Gate-0 verified `30/30` in `../PORTFOLIO_10YR_REPORT.json`).
- `USDJPY` and `USATECHIDXUSD` are permanently excluded and absent from this roster.
