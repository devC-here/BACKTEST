# `ta_edge_sop/swarm_families/` — Modular 10-Year FX Strategy Families

## Purpose & Role

20 modular, strictly causal 10-year FX strategy-family plugins (`3` sub-families each, `60` total codes across `AX..ZX`), authored by `/swarm` specialists on top of `ta_edge_sop.lib`. Every plugin exports the uniform `(build_*_grid, precompute_*_indicators, compute_*_signals)` triple registered via `__init__.py`.

## Core Files & Key Symbols

| File | Lines | Family Codes | Uniform Exports / Focus |
| :--- | :---: | :---: | :--- |
| `__init__.py` | 233 | Registry | Central dispatcher registering all 20 family modules |
| `fam_adaptive_ma_10yr.py` | 511 | `DX_01..DX_03` | `build_fam_adaptive_ma_grid`, `precompute_fam_adaptive_ma_indicators`, `compute_fam_adaptive_ma_signals` — adaptive MA & directional state |
| `fam_anchored_vwap_10yr.py` | 452 | `WX_01..WX_03` | `build_fam_anchored_vwap_grid`, `precompute_fam_anchored_vwap_indicators`, `compute_fam_anchored_vwap_signals` — anchored VWAP & tick-flow |
| `fam_antipod_10yr.py` | 415 | `AX_01..AX_03` | `build_fam_antipod_grid`, `precompute_fam_antipod_indicators`, `compute_fam_antipod_signals` — antipodean crosses MR & swing pivots |
| `fam_asymmetric_ta_10yr.py` | 437 | `YX_01..YX_03` | `build_fam_asymmetric_ta_grid`, `precompute_fam_asymmetric_ta_indicators`, `compute_fam_asymmetric_ta_signals` — asymmetric one-way TA |
| `fam_calendar_macro_10yr.py` | 435 | `QX_01..QX_03` | `build_fam_calendar_macro_grid`, `precompute_fam_calendar_macro_indicators`, `compute_fam_calendar_macro_signals` — calendar macro & multi-week 2B |
| `fam_crosses_10yr.py` | 351 | `CX_01..CX_03` | `build_fam_crosses_grid`, `precompute_fam_crosses_indicators`, `compute_fam_crosses_signals` — cross-pair intraday/multi-day MR |
| `fam_ehlers_dsp_10yr.py` | 456 | `UX_01..UX_03` | `build_fam_ehlers_dsp_grid`, `precompute_fam_ehlers_dsp_indicators`, `compute_fam_ehlers_dsp_signals` — Ehlers DSP, TRIX & StochRSI MR |
| `fam_eurfranc_10yr.py` | 303 | `FX_01..FX_03` | `build_fam_eurfranc_grid`, `precompute_fam_eurfranc_indicators`, `compute_fam_eurfranc_signals` — EUR/CHF cross swing |
| `fam_eurochf_10yr.py` | 369 | `EX_01..EX_03` | `build_fam_eurochf_grid`, `precompute_fam_eurochf_indicators`, `compute_fam_eurochf_signals` — EURCHF intraday & swing |
| `fam_kalman_ou_10yr.py` | 431 | `KX_01..KX_03` | `build_fam_kalman_ou_grid`, `precompute_fam_kalman_ou_indicators`, `compute_fam_kalman_ou_signals` — Kalman, OU half-life & Hurst VR |
| `fam_macroh4_10yr.py` | 449 | `HX_01..HX_03` | `build_fam_macroh4_grid`, `precompute_fam_macroh4_indicators`, `compute_fam_macroh4_signals` — M120–M240 macro & H4 swing |
| `fam_majors_10yr.py` | 491 | Majors | `build_fam_majors_grid`, `precompute_fam_majors_indicators`, `compute_fam_majors_signals` — major FX pairs |
| `fam_nontime_bars_10yr.py` | 447 | `NX_01..NX_03` | `build_fam_nontime_bars_grid`, `precompute_fam_nontime_bars_indicators`, `compute_fam_nontime_bars_signals` — Renko / vol-clock synthetic bars |
| `fam_oceania_10yr.py` | 311 | `OX_01..OX_03` | `build_fam_oceania_grid`, `precompute_fam_oceania_indicators`, `compute_fam_oceania_signals` — Oceania & commodity wide-swing |
| `fam_pending_entries_10yr.py` | 462 | `LX_01..LX_03` | `build_fam_pending_entries_grid`, `precompute_fam_pending_entries_indicators`, `compute_fam_pending_entries_signals` — pullback/stop pending entries |
| `fam_runner_exits_10yr.py` | 469 | `ZX_01..ZX_03` | `build_fam_runner_exits_grid`, `precompute_fam_runner_exits_indicators`, `compute_fam_runner_exits_signals` — runner-exit trend & breakout |
| `fam_structural_10yr.py` | 457 | `SX_01..SX_03` | `build_fam_structural_grid`, `precompute_fam_structural_indicators`, `compute_fam_structural_signals` — M60–M240 structural swing |
| `fam_thinmajors_10yr.py` | 415 | `RX_01..RX_03` | `build_fam_thinmajors_grid`, `precompute_fam_thinmajors_indicators`, `compute_fam_thinmajors_signals` — thin-edge majors swing |
| `fam_vol_asymmetry_10yr.py` | 396 | `VX_01..VX_03` | `build_fam_vol_asymmetry_grid`, `precompute_fam_vol_asymmetry_indicators`, `compute_fam_vol_asymmetry_signals` — volatility asymmetry & persistence |
| `fam_vortex_aroon_10yr.py` | 516 | `PX_01..PX_03` | `build_fam_vortex_aroon_grid`, `precompute_fam_vortex_aroon_indicators`, `compute_fam_vortex_aroon_signals` — Vortex, Aroon & LinReg channels |

## Governing AGENTS.md Rules

- Every family must pass `ta_edge_sop.lib.validation.verify_family_causality` with `0` lookahead violations and zero `.bfill()`.
- Reuse `ta_edge_sop.lib` primitives; exclude `USDJPY` and `USATECHIDXUSD`.
- Governed by [`../../AGENTS.md`](../../AGENTS.md).
