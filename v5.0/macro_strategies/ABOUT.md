# `v5.0/macro_strategies/` — Non-FX Macro & Equity Strategy Candidates

## Purpose & Role

Stores the **9 macro/equity strategies** indexed in `../MACRO_FLEET_MANIFEST.json` (`schema: trd_v5_0_macro_deployable`, `fleet_version: 5.0-macro`). Out of `13` instrument directories, **`4` are populated** (`AAPL`, `FRXEUR`, `NVDA`, `TSLA`) and **`9` are empty** (`BCOUSD`, `HKXHKD`, `MSFT`, `NGASUSD`, `SPXUSD`, `UKXGBP`, `WTIUSD`, `XAGUSD`, `XAUUSD`). `FRXEUR_CX_03_M240_REF055.py` was later promoted into `v5.1/strategies/FRXEUR/`.

## Key Subfolders (13 Symbol Dirs: 4 Populated, 9 Empty)

- **Populated (4 dirs, 9 `.py`)**: `AAPL/` (5), `FRXEUR/` (1), `NVDA/` (1), `TSLA/` (2)
- **Empty (9 dirs)**: `BCOUSD/`, `HKXHKD/`, `MSFT/`, `NGASUSD/`, `SPXUSD/`, `UKXGBP/`, `WTIUSD/`, `XAGUSD/`, `XAUUSD/`

## Core Files & Key Symbols

| Symbol | File | Lines | Class | Family / Components |
| :--- | :--- | ---: | :--- | :--- |
| `AAPL` | `AAPL_COMP_2X_AX_01M120_SW_01M120.py` | 120 | `CompositeIntraday10YrStrategy` | `AX_01` M120 + `SW_01` M120 |
| `AAPL` | `AAPL_COMP_2X_HX_02M120_TA_09M120.py` | 120 | `CompositeIntraday10YrStrategy` | `HX_02` M120 + `TA_09` M120 |
| `AAPL` | `AAPL_COMP_2X_MX_02M60_SX_02M60.py` | 120 | `CompositeIntraday10YrStrategy` | `MX_02` M60 + `SX_02` M60 |
| `AAPL` | `AAPL_HX_01_M180_REF017.py` | 126 | `Intraday10YrStrategy` | `FAMILY = 'HX_01'` (`HTF_MACD_HIST_IMPULSE_PULLBACK`, M180) |
| `AAPL` | `AAPL_TA_09_M120_REF081.py` | 126 | `Intraday10YrStrategy` | `FAMILY = 'TA_09'` (`FIBONACCI_GOLDEN_POCKET_PULLBACK`, M120) |
| `FRXEUR` | `FRXEUR_CX_03_M240_REF055.py` | 126 | `Intraday10YrStrategy` | `FAMILY = 'CX_03'` (`CROSS_MULTIDAY_EQUILIBRIUM_BAND`, M240) |
| `NVDA` | `NVDA_SW_01_M30_REF046.py` | 126 | `Intraday10YrStrategy` | `FAMILY = 'SW_01'` (`SWING_DONCHIAN_MACRO_BREAKOUT`, M30) |
| `TSLA` | `TSLA_COMP_2X_SW_04M240_TA_12M30.py` | 120 | `CompositeIntraday10YrStrategy` | `SW_04` M240 + `TA_12` M30 |
| `TSLA` | `TSLA_SE_02_M30_REF019.py` | 126 | `Intraday10YrStrategy` | `FAMILY = 'SE_02'` (`STRUCT_DOW_SESSION_LIQUIDITY_DRIFT`, M30) |

## Governing AGENTS.md Rules

- Strictly causal strategy interface (`__init__`, `compute_lots`, `generate_signals`); `USATECHIDXUSD` permanently excluded.
