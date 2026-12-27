# `v5.1/rejected_overlap/` — Overlap-Quarantined Index Candidates

## Purpose & Role

Quarantines **3 equity-index strategy candidates** removed from the active `v5.1` fleet under the `<35%` same-symbol trade-overlap rule (retaining exact code for auditability).

## Key Subfolders & Core Files

| Symbol | File | Lines | Class | Docstring Summary |
| :--- | :--- | ---: | :--- | :--- |
| `HKXHKD/` | `HKXHKD_IXSC_NT_4X_IX_02M180_MR_01M240_SW_04M240_IX_24M2_00031620.py` | 137 | `IndexCompositeStrategy` | 4-component index specialist M15 composite (`IX_02`, `MR_01`, `SW_04`, `IX_24`) |
| `SPXUSD/` | `SPXUSD_IXRC2_TR_3X_CM_01M240_IX_16M240_MS_09M120_011112.py` | 72 | `IndexMicroCompositeStrategy` | 3-component robust micro-hybrid M15 composite (`CM_01`, `IX_16`, `MS_09`) |
| `SPXUSD/` | `SPXUSD_IX_33_M240_0039.py` | 142 | `IndexSpecialistStrategy` | Standalone `IX_33` `CASH_CLOSE_AUCTION_MOMENTUM_FADE` (M240, long_only) |

## Governing AGENTS.md Rules

- Archived rejected candidates only — do not include in active fleet manifests without re-checking overlap thresholds.
