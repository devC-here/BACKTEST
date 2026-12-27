# `deployed_v5_backtest/ta_edge_sop/swarm_families/` — Modular Causal Strategy Families

## Purpose & Role

Vendored specialist strategy-family modules plugged into `intraday_families_10yr.py` via `_SWARM_PRECOMPUTE_MAP`, `_SWARM_GRID_MAP`, and `_SWARM_SIGNALS_MAP`. Covers 18 specialized FX families (`AX_01..03`, `CX_01..03`, `EX_01..03`, `HX_01..03`, `MX_01..03`, `SX_01..03`).

## Core Files & Key Symbols

| File | Lines / Size | Family Codes & Names | Key Functions |
| :--- | ---: | :--- | :--- |
| `__init__.py` | 79 / 2,286 B | Aggregates `SWARM_FAMILY_NAMES` | Re-exports precompute/grid/signal dispatchers. |
| `fam_antipod_10yr.py` | 415 / 17,167 B | `AX_01` (`ANTIPOD_OCEANIA_LONDON_DRIFT_FADE`), `AX_02` (`COMMODITY_CROSS_RSI_ATR_CHANNEL`), `AX_03` (`FAM_ANTIPOD_NAMES`) | `build_fam_antipod_grid`, `precompute_fam_antipod_indicators`, `compute_fam_antipod_signals`, `_session_mask_ax1/ax3`, `_resolve_day_ordinals`. |
| `fam_crosses_10yr.py` | 351 / 13,272 B | `CX_01` (`CROSS_ZSCORE_WR_SNAPBACK`), `CX_02` (`CROSS_SESSION_TRANSITION_FADE`), `CX_03` (`CROSS_M...`) | `build_fam_crosses_grid`, `precompute_fam_crosses_indicators`, `compute_fam_crosses_signals`. |
| `fam_eurochf_10yr.py` | 369 / 13,353 B | `EX_01` (`EURO_SWISS_BOX_MEAN_REVERT`), `EX_02` (`FRANC_CROSS_VOL_BREAK_PULLBACK`), `EX_03` (`LOND...`) | `build_fam_eurochf_grid`, `precompute_fam_eurochf_indicators`, `_signals_ex01/ex02/ex03`, `compute_fam_eurochf_signals`. |
| `fam_macroh4_10yr.py` | 449 / 15,804 B | `HX_01` (`HTF_MACD_HIST_IMPULSE_PULLBACK`), `HX_02` (`SUPERTREND_FLIP_RETEST_SWING`), `HX_03` (`TH...`) | `precompute_fam_macroh4_indicators`, `build_fam_macroh4_grid`, `_signals_hx01/hx02/hx03`, `compute_fam_macroh4_signals`. |
| `fam_majors_10yr.py` | 491 / 19,516 B | `MX_01` (`LONDON_ASIA_BOX_SWEEP_REVERSAL`), `MX_02` (`VOL_SQUEEZE_H4_PULLBACK_CONT`), `MX_03` (`EU...`) | `_causal_asia_box`, `precompute_fam_majors_indicators`, `build_fam_majors_grid`, `_signals_mx01/mx02/mx03`, `compute_fam_majors_signals`. |
| `fam_structural_10yr.py` | 457 / 16,476 B | `SX_01` (`TURN_OF_WEEK_RANGE_SWEEP`), `SX_02` (`NR4_INSIDE_VOL_EXPANSION`), `SX_03` (`WMR_FIX_EXHA...`) | `_compute_causal_turn_of_week_levels`, `build_fam_structural_grid`, `precompute_fam_structural_indicators`, `_sweep_reclaim_mask`, `compute_fam_structural_signals`. |

## Governing AGENTS.md Rules

- Strictly causal indicator computations (`_shift_past`, completed HTF alignment only).
- Do not modify without checking parity against parent `BACKTEST/ta_edge_sop/swarm_families/`.
