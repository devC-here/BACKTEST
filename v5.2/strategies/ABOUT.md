# `v5.2/strategies/` — 60 Multi-Asset Strategy Modules (15 Symbols)

## Purpose & Role

Expands `v5.1/strategies/` (`52` strategies, `13` symbols) to **`60` strategies across `15` symbols** (`15` single + `45` composite: `38` FX, `19` Equity Index, `3` Gold) by adding **`DJI30/` (3)** and **`GER40/` (5)**. All 60 filenames match the locked `v5.3/strategies/` roster (where `v5.3` adds `__init__` `sl_multiplier` and `risk_weight_mult` validation).

## Key Subfolders (15 Symbol Dirs, 60 `.py` Files)

| Symbol | Asset Class | Count | New vs `v5.1` | Notes |
| :--- | :--- | ---: | ---: | :--- |
| `AUDJPY/` | FX | 3 | 0 | Same as `v5.1` |
| `AUDUSD/` | FX | 1 | 0 | Same as `v5.1` |
| `DJI30/` | Index | 3 | **+3** | New in `v5.2` (listed below) |
| `EURJPY/` | FX | 14 | 0 | Same as `v5.1` |
| `EURUSD/` | FX | 7 | 0 | Same as `v5.1` |
| `FRXEUR/` | Index | 1 | 0 | Same as `v5.1` |
| `GBPJPY/` | FX | 5 | 0 | Same as `v5.1` |
| `GBPUSD/` | FX | 2 | 0 | Same as `v5.1` |
| `GER40/` | Index | 5 | **+5** | New in `v5.2` (listed below) |
| `HKXHKD/` | Index | 4 | 0 | Same as `v5.1` |
| `SPXUSD/` | Index | 3 | 0 | Same as `v5.1` |
| `UKXGBP/` | Index | 3 | 0 | Same as `v5.1` |
| `USDCAD/` | FX | 3 | 0 | Same as `v5.1` |
| `USDCHF/` | FX | 3 | 0 | Same as `v5.1` |
| `XAUUSD/` | Gold | 3 | 0 | Same as `v5.1` |

## Core Files & Key Symbols (8 New Modules vs `v5.1`)

| Symbol | File | Class / Methods | Family / Notes |
| :--- | :--- | :--- | :--- |
| `DJI30` | `DJI30_CM_01_M120_0205.py` | `IndexSpecialistStrategy` (`__init__`, `compute_lots`, `generate_signals`) | `FAMILY = 'CM_01'` (`LONDON_FIX_COMEX_NYMEX_PIT_IMPULSE`, M120, long_only) |
| `DJI30` | `DJI30_IXRC2_NT_3X_IX_01M180_IX_17M240_IX_08M60_002433.py` | `IndexCompositeStrategy` (`__init__`, `compute_lots`, `generate_signals`) | 3-comp M15 composite (`IX_01`, `IX_17`, `IX_08`, both) |
| `DJI30` | `DJI30_TA_15_M180_REF031.py` | `Intraday10YrStrategy` (`__init__`, `compute_lots`, `generate_signals`) | `FAMILY = 'TA_15'` (`SUPERTREND_ADX_CHANDELIER_TREND`, M180) |
| `GER40` | `GER40_C2_4X_WX_01M180_PX_02M60_SE_07M180.py` | `CompositeV2Intraday10YrStrategy` (`__init__`, `generate_signals`) | 4-comp V2 composite (fixed lot) |
| `GER40` | `GER40_C2_5X_DX_03M240_WX_01M180_LX_03M120_S09.py` | `CompositeV2Intraday10YrStrategy` (`__init__`, `generate_signals`) | 5-comp V2 composite (fixed lot) |
| `GER40` | `GER40_COMP_2X_WX_01M180_SW_03M60.py` | `CompositeIntraday10YrStrategy` (`__init__`, `generate_signals`) | 2-comp composite (fixed lot) |
| `GER40` | `GER40_P3C_NT_3X_CM_02M120_MR_01M120_TA_01M180.py` | `Plan3CompositeStrategy` (`__init__`, `compute_lots`, `generate_signals`) | 3-comp Plan-3 composite (`CM_02`, `MR_01`, `TA_01`) |
| `GER40` | `GER40_WX_01_M180_REF060.py` | `Intraday10YrStrategy` (`__init__`, `generate_signals`) | `FAMILY = 'WX_01'` (`WEEKLY_AVWAP_BAND_BOUNCE_RECLAIM`, M180, fixed lot) |

The remaining `52` files match `v5.1/strategies/ABOUT.md`.

## Governing AGENTS.md Rules

- Note: 4 `GER40` fixed-lot strategies omit `compute_lots` and require lot normalization during white-box meta-labeling (see `../whitebox_meta/ABOUT.md`).
- `USDJPY` and `USATECHIDXUSD` permanently excluded.
