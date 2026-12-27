# `deployable_10yr_fleet/ta_wave_reports/` — 107 TA & Structural Wave Summary JSONs

## Purpose & Role

Archives **107 JSON discovery wave reports** covering 14 FX pairs across structural calendar/session families (`SE_01..SE_12`), core TA waves (`TA_01..TA_32`), refinement waves (`TA_RN1..TA_RN11`), composite/swarm waves (`TA_W1..TA_W9`), and specialized follow-on runs.

## Grouped Report Inventory (`107` `.json` Files)

| Wave Group | Count | File Pattern / Members |
| :--- | ---: | :--- |
| **Structural Edge Waves (`SE_01..SE_12`)** | 12 | `SE_01_summary.json` .. `SE_12_summary.json` (e.g., `STRUCT_TOM_MIDMONTH_REBALANCING`, `STRUCT_DOW_SESSION_LIQUIDITY_DRIFT`, `STRUCT_OVERNIGHT_CARRY_QUIET_DRIFT`) |
| **Core TA & Price Action Waves (`TA_01..TA_32`)** | 32 | `TA_01_summary.json` .. `TA_32_summary.json` (matching `../TA_STRATEGY_CHECKLIST.md`) |
| **Refinement Waves (`TA_RN1..TA_RN11`)** | 11 | `TA_RN1_summary.json` .. `TA_RN11_summary.json` |
| **Composite & Batch Waves (`TA_W1..TA_W9`)** | 9 | `TA_W1_DIR`, `TA_W2_DIR`, `TA_W3_DIR`, `TA_W4_PC`, `TA_W5_PC`, `TA_W6_PC`, `TA_W7_PC`, `TA_W8_OTHER`, `TA_W9_U10` (`*_summary.json`) |
| **Other / Fresh / Paired Runs** | 24 | `TA_OTHER` (6: `C1`, `C2`, ...), `TA_FRESH` (4: `C1`, `C2`, ...), `TA_C2X` (2: `ALL`, `ONLY`), `TA_CF` (2: `PC`, `UNC1`), `TA_P2` (2: `CROSS`, `H4`), `TA_P3` (2: `MAJORS`, `OCEANIA`), `TA_P4` (2: `KALMAN`, `MACRO`), `TA_SWMR` (2: `C1`, `C2`), `TA_U10` (2: `C1`, `NT1`) |
| **Multi-Family & Swing Clusters** | 5 | `TA_MF1`, `TA_MF2`, `TA_MF3`, `TA_SW1`, `TA_SW2` (`*_summary.json`) |
| **Targeted Singleton Diagnostics** | 14 | `TA_C_FIX`, `TA_CORE8`, `TA_CROSS1`, `TA_CV2_RN1`, `TA_LEG_VAL`, `TA_M180_C1`, `TA_MR1`, `TA_MXCX1`, `TA_MXSX_C6`, `TA_R2`, `TA_SESW8`, `TA_SURG_U10`, `TA_SX1`, `TA_UNCERT_C1` |

## Common JSON Schema

Sampled from `SE_01..SE_03_summary.json` (`~35–38 KB` each):
- `ta_id` (str), `family_name` (str), `symbols` (`list[14]` FX pairs), `new_certified_count` (int), `new_certified` (`list`), `top_diagnostics` (`list[14]`).

## Governing AGENTS.md Rules

- Read-only wave artifacts; do not mutate historical discovery reports.
