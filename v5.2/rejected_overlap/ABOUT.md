# `v5.2/rejected_overlap/` — Overlap-Quarantined Index Candidates

## Purpose & Role

Carries forward the **3 equity-index candidates** quarantined by the `<35%` same-symbol trade-overlap rule (identical to `v5.1/rejected_overlap/`).

## Key Subfolders & Core Files

| Symbol | File | Lines | Class | Summary |
| :--- | :--- | ---: | :--- | :--- |
| `HKXHKD/` | `HKXHKD_IXSC_NT_4X_IX_02M180_MR_01M240_SW_04M240_IX_24M2_00031620.py` | 137 | `IndexCompositeStrategy` | 4-comp index specialist M15 composite |
| `SPXUSD/` | `SPXUSD_IXRC2_TR_3X_CM_01M240_IX_16M240_MS_09M120_011112.py` | 72 | `IndexMicroCompositeStrategy` | 3-comp micro-hybrid M15 composite |
| `SPXUSD/` | `SPXUSD_IX_33_M240_0039.py` | 142 | `IndexSpecialistStrategy` | Standalone `IX_33` `CASH_CLOSE_AUCTION_MOMENTUM_FADE` (M240, long_only) |

## Governing AGENTS.md Rules

- Quarantined research files only — excluded from active `v5.2`/`v5.3` deployment manifests.
