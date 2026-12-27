# `v5.2/wave_reports/` — 472 Multi-Asset & Cloud-Slot Discovery Wave JSONs

## Purpose & Role

Superset archive of **472 JSON discovery, composite, WFO, and multi-slot cloud wave reports** combining the `133` inherited `v5.1` reports with `339` new `v5.2` reports covering `DJI30`, `GER40`, `JP225`, `STX50`, 6 cross/minor FX pairs (`AUDNZD`, `EURCHF`, `EURGBP`, `GBPNZD`, `NZDCHF`), and waves `w4..w8` across `cpu`/`gpu1`/`gpu2`/`tpu` slots.

## Grouped Report Inventory (`472` `.json` Files)

| Prefix Group | Total | Breakdown by Sub-Prefix / Accelerator |
| :--- | ---: | :--- |
| **Inherited `v5.1` Symbol Reports (`frxeur`, `hkxhkd`, `spxusd`, `ukxgbp`, `xauusd`)** | 119 | `frxeur`: 26, `hkxhkd`: 29, `spxusd`: 29, `ukxgbp`: 26, `xauusd`: 9 (same breakdown as `v5.1/wave_reports/ABOUT.md`) |
| **Inherited `v5.1` Summaries (`v51_*`)** | 14 | `ix`: 9, `w3`: 1, `w4`: 1, `w5a`: 1, `w5b`: 1, `wave_summary`: 1 |
| **New Index Specialist Sweeps (`jp225_*`, `stx50_*`)** | 30 | `jp225_ix_*`: 15 (`classic_asym` .. `wave7_adaptive_33_38`), `stx50_ix_*`: 15 |
| **`n3_*` & `new3_*` (`GER40`/`STX50` New-3 Campaign)** | 27 | `n3_125`: 12, `n3_comp`: 9 (`cpu`/`tpu` slots); `new3_n3`: 6 (`macro28` reports) |
| **`new6_*` (6-Instrument Expansion: `DJI30` + 5 FX Crosses)** | 75 | `DJI30`: 28, `EURGBP`: 10, `AUDNZD`: 8, `EURCHF`: 8, `GBPNZD`: 8, `NZDCHF`: 8, `cross`: 5 (`new6_cross_rv_*`) |
| **`ov_*` (Overlap / Multi-Slot Re-Screen)** | 54 | `ov_slot1`: 27, `ov_slot2`: 18, `ov_slot3`: 4, `ov_slot4`: 5 |
| **`w4_*` (`DJI30` Cash LTF & Tick Micro)** | 7 | `cpu`: 1, `gpu1`: 5, `tpu`: 1 |
| **`w5_*` (FX Robust Meta & Regime-Inv)** | 15 | `cpu`: 5, `gpu1`: 3, `gpu2`: 2, `tpu`: 5 |
| **`w6_*` (H6/H8 Meta & Raw Deep Sweeps)** | 68 | `cpu`: 33, `gpu1`: 5, `gpu2`: 8, `tpu`: 22 |
| **`w7_*` (New-24 H1/H4 & Meta Sweeps)** | 48 | `cpu`: 21, `gpu1`: 8, `gpu2`: 5, `tpu`: 14 |
| **`w8_*` (FX Walk-Forward Optimization)** | 15 | `cpu`: 3, `gpu1`: 5, `gpu2`: 5, `tpu`: 2 |

## Governing AGENTS.md Rules

- Read-only wave discovery JSONs; do not mutate historical cloud reports.
- `USDJPY` and `USATECHIDXUSD` remain permanently excluded.
