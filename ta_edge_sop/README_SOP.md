# Technical Analysis Edge Discovery SOP (`ta_edge_sop/`)

Standard Operating Procedure for discovering, orthogonally filtering, rendering, and certifying **strictly causal Technical Analysis strategies** across the **14 active non-`USDJPY` FX pairs**.

---

## 1. Canonical Partition & Anti-Leakage Rules

| Partition | Weeks | Date Range | Purpose |
| :--- | :--- | :--- | :--- |
| **Discovery (`discovery_70`)** | `1..100` + `201..300` | `2021-01-04 to 2022-12-02` + `2024-11-04 to 2026-10-02` | All TA research, indicator calibration & Discovery ranking (`200` wks) |
| **Holdout (`holdout_test_30`)** | `101..200` | `2022-12-05 to 2024-11-01` | Strictly quarantined single-shot raw-tick verification (`100` wks) |

### Mandatory SOP Invariants
1. **Segment-Isolated Indicator Computation**: `ta_core.load_symbol_tf_segments()` splits Discovery into `SegA (w1..100)` and `SegB (w201..300)` and computes all indicators & trades independently per segment so the 2-year Holdout gap never leaks into EMAs, ATRs, or open positions.
2. **Self-Contained 2-Week Lookbacks**: All indicator periods must warm up inside `WARMUP_PREV_WEEKS = 2` (`H4 <= 52`, `H1 <= 120`, `M30/M15 <= 200`).
3. **Pre-Rollover Hygiene**: Never open trades at `c_hr >= 20` UTC or when `spread > max_spread`.
4. **4-Subwindow Cross-Era Lock**: Passing `STRICT` requires profitability in both `SegA` (`w1..100`) and `SegB` (`w201..300`), `>= 3/4` sub-windows (`w1..50`, `51..100`, `201..250`, `251..300`) with `PF >= 1.05`, `ex_top3 > 0`, both Long & Short viable (`>= 8tr`, `PF >= 0.85`), and survival under `1.30x` spread + `0.35p` slippage stress.
5. **Cross-Symbol Simultaneous Execution & Unlimited Per-Symbol Depth**: Simultaneous trades across different symbols are explicitly permitted and never blocked or penalized. There is **no cap** on how many strategies a single symbol may contribute (`--max-per-symbol 0`); `Gate 5` and Discovery deduplication only reject **same-symbol** clones (`>= 50%` overlap within `±30 min` or same-symbol daily `corr >= 0.50`).
6. **Single-Shot Raw-Tick Holdout Certification**: Distinct Discovery finalists are rendered into `ta_edge_sop/candidates/` and tested **once** on raw ticks (`Weeks 101..200`) via `verify_strategy_candidate.py --require-stress-5of5 --fast-fail-holdout`.

---

## 2. Folder Structure

- `ta_core.py` — Shared causal TA math library, segment-isolated loader, cached Numba Bid/Ask bar simulator, 4-subwindow grader, and Gate 0 synthetic truncation smoke tester.
- `ta_01_trend_structure_miner.py` — Agent 1: EMA Ribbon Pullback, Supertrend Flip, Donchian ATR Breakout, Ichimoku TK/Kumo, MACD Hist Hook.
- `ta_02_volatility_oscillator_miner.py` — Agent 2: TTM Squeeze Breakout, BB+RSI H4-Slope MR, KC+Stoch Hook, Connors RSI2/3 Pullback, CCI+Williams%R Snapback.
- `ta_03_levels_pivots_sweep_miner.py` — Agent 3: Floor Pivot S1/R1 Rejection, Camarilla H3/L3 Fade, Camarilla H4/L4 Breakout, PDH/PDL Turtle Soup, Asian Range London Sweep.
- `ta_04_price_action_mtf_miner.py` — Agent 4 (Wave 1): Pinbar EMA/BB Rejection, Engulfing H4 Confluence, Inside Bar + NR4 Coil Breakout, Causal RSI Swing Divergence, 3-Bar Thrust Pullback.
- `agents/FLEET_ROSTER.json` — Charter & roster for the **6-Specialist TA Agent Fleet (Waves 2–5 + Waves 6–9 Combos)**:
  - **Wave 2**: `wave2_01_trend_pullback.py` .. `wave2_06_mtf_confluence.py`
  - **Wave 3**: `wave3_01_htf_ribbon_donchian_trail.py` .. `wave3_06_htf_regime_hybrids.py`
  - **Wave 4**: `wave4_01_dmi_vortex_keltner_trend.py` .. `wave4_06_h4_structure_ltf_triggers.py`
  - **Wave 5 (`H6` / `M360` expansion)**: `wave5_01_session_h6_keltner_adx_trend.py` .. `wave5_06_htf_squeeze_pivot_hybrids.py`
  - **Wave 6 (Level × Squeeze × Session Combos)**: `combo_w6_01_pivot_squeeze_osc.py`, `combo_w6_02_session_box_vwap_structure.py`
  - **Wave 7 (MTF Divergence & H6 Exhaustion Combos)**: `combo_w7_01_mtf_divergence_pullback.py`, `combo_w7_02_h6_envelope_wick_exhaustion.py`
  - **Wave 8 (Adaptive Trend & Multi-Oscillator Combos)**: `combo_w8_01_kama_vortex_aroon_trend.py`, `combo_w8_02_ultosc_roc_stochrsi_mr.py`
  - **Wave 9 (K-of-5 Multi-Pillar Voting Ensembles)**: `combo_w9_01_five_pillar_mr_voting.py`, `combo_w9_02_five_pillar_breakout_voting.py`
  - **Wave 10 (Price Action MSB & Anchored VWAP Combos)**: `combo_w10_01_price_action_msb_hooks.py`, `combo_w10_02_anchored_vwap_tick_volume.py`
  - **Wave 11 (Triple Screen & Chandelier ER Regime Combos)**: `combo_w11_01_triple_screen_d1_h4_ltf.py`, `combo_w11_02_chandelier_ratchet_er_regimes.py`
  - **Wave 12 (Causal Ichimoku & Heikin-Ashi PSAR Combos)**: `combo_w12_01_ichimoku_kumo_tk_regimes.py`, `combo_w12_02_heikin_ashi_psar_donchian.py`
  - **Wave 13 (Inverse Fisher IBS & Rolling LinReg Channel Combos)**: `combo_w13_01_fisher_connors_ibs_exhaustion.py`, `combo_w13_02_linreg_channel_atr_ratchet.py`
  - **Wave 14 (London Open Judas Sweep & ADX Squeeze SuperTrend)**: `combo_w14_01_london_open_judas_sweep.py`, `combo_w14_02_adx_squeeze_supertrend_ratchet.py`
  - **Wave 15 (ADR Session Exhaustion & McGinley Vortex Pullback)**: `combo_w15_01_weekly_open_adr_exhaustion.py`, `combo_w15_02_mcginley_vortex_pullback.py`
  - **Wave 16 (Keltner Climax Reversal & H4 Coil LTF Breakout)**: `combo_w16_01_atr_ratchet_climax_reversal.py`, `combo_w16_02_h4_inside_coil_ltf_breakout.py`
  - **Wave 17 (NY London-Fix Reversal & ZLEMA Aroon Trend)**: `combo_w17_01_ny_overlap_london_fix_reversal.py`, `combo_w17_02_zlma_aroon_trend_continuation.py`
  - **Wave 18 (Rogers-Satchell HV Ratio & Ehlers Decycler Snapback)**: `combo_w18_01_yang_zhang_hv_ratio_breakout.py`, `combo_w18_02_decycler_bandpass_snapback.py`
  - **Wave 19 (Causal FVG Mitigation & PDHL Multi-Day Trap)**: `combo_w19_01_fvg_displacement_mitigation.py`, `combo_w19_02_prior_day_week_false_break_trap.py`
  - **Wave 20 (Schaff Trend Cycle & TTM Squeeze Momentum)**: `combo_w20_01_schaff_trend_cycle_breakout.py`, `combo_w20_02_keltner_squeeze_momentum_burst.py`
  - **Wave 21 (Choppiness KAMA & Williams Alligator Fractal)**: `combo_w21_01_choppiness_kama_regime_pullback.py`, `combo_w21_02_williams_alligator_fractal_break.py`
  - **Wave 22 (RVI Elder Impulse MR & London/NY ORB)**: `combo_w22_01_rvi_elder_impulse_mean_reversion.py`, `combo_w22_02_london_ny_opening_range_orb.py`
  - **Wave 23 (TRIX Coppock Thrust & QQE Trailing Band)**: `combo_w23_01_trix_coppock_thrust_pullback.py`, `combo_w23_02_qqe_rsi_trailing_band_breakout.py`
  - **Wave 24 (DPO %B Snapback & Mass Index Bulge Reversal)**: `combo_w24_01_dpo_percent_b_mean_reversion.py`, `combo_w24_02_mass_index_bulge_reversal.py`
  - **Wave 25 (Sevcik FDI Regime & Ehlers SuperSmoother Roofing)**: `combo_w25_01_kaufman_fractal_dimension_fdi_regime.py`, `combo_w25_02_ehlers_super_smoother_roofing_cycle.py`
  - **Wave 26 (Elder-Ray Bull/Bear Power & PGO Breakout — Neighbor-Plateau Gate)**: `combo_w26_01_elder_ray_bull_bear_power_pullback.py`, `combo_w26_02_pretty_good_oscillator_pgo_breakout.py`
  - **Wave 27 (VIDYA+CMO Adaptive & Ulcer/Martin Ratio — Neighbor-Plateau Gate)**: `combo_w27_01_tushar_chande_vidya_cmo_adaptive.py`, `combo_w27_02_ulcer_performance_martin_ratio_trend.py`
  - **Wave 28 (Pring KST Multi-ROC & Ehlers COG — Neighbor-Plateau Gate)**: `combo_w28_01_pring_kst_multi_roc_momentum.py`, `combo_w28_02_ehlers_center_of_gravity_cog.py`
  - **Wave 29 (Hull HMA Curvature & Livshin BOP — Neighbor-Plateau Gate)**: `combo_w29_01_hull_hma_curvature_thrust.py`, `combo_w29_02_bop_balance_of_power_exhaustion.py`
  - **Wave 30 (Blau ECO & Hannula PFE — Neighbor-Plateau Gate)**: `combo_w30_01_blau_ergodic_candlestick_eco.py`, `combo_w30_02_hannula_polarized_fractal_efficiency_pfe.py`
  - **Wave 31 (Ehlers Laguerre RSI & Adam White VHF — Neighbor-Plateau Gate)**: `combo_w31_01_ehlers_laguerre_rsi_gamma_cycle.py`, `combo_w31_02_adam_white_vhf_congestion_breakout.py`
  - **Wave 32 (Aroon Oscillator & Chaikin Volatility — Neighbor-Plateau Gate)**: `combo_w32_01_aroon_oscillator_regime_thrust.py`, `combo_w32_02_chaikin_volatility_expansion_breakout.py`
  - **Wave 33 (Chande RAVI & Body-Force Oscillator — Neighbor-Plateau Gate)**: `combo_w33_01_ravi_range_action_verification_trend.py`, `combo_w33_02_klinger_body_force_oscillator.py`
  - **Wave 34 (Ehlers IFT Stochastic & DeMark REI — Neighbor-Plateau Gate)**: `combo_w34_01_ehlers_fisher_stochastic_snapback.py`, `combo_w34_02_demark_range_expansion_rei.py`
  - **GPU Tensor Engine (`v2`, 22.9M combos)**: `gpu_ta_tensor_combo_engine.py` (`16^4 × 5 = 327,680` combos/pair-TF across 14 pairs × 5 TFs)
- `kaggle_accounts.py` — Dual Kaggle account registry (`Kaggle 1` = `devchaudharyyyy`, `Kaggle 2` = `devchaudharyyy2`) using `~/.kaggle/instances.json` and private dataset collaborator sharing (`trd-v5-discovery-m15` + `trd-v5-ticks-shard-1..6`).
- `build_existing_fleet_seeds.py` — Exports Discovery (`Weeks 1..100 + 201..300`) timestamps of all already-certified strategies (`v5_existing` + `ta_edge_sop`) to `results/ta_edge_sop/existing_verified_discovery_ts.json` so new miners & pipelines skip `>= 50%` same-symbol clones before Holdout verification.
- `audit_certified_relationships.py` — Pairwise Holdout & Discovery relationship auditor classifying every certified winner (`NOVEL_SYMBOL_EXPANSION`, `ORTHOGONAL_SAME_SYMBOL_ADDITIVE`, `COMPLEMENTARY_COUSIN`, `DUPLICATE_CLONE_REJECTED`) and rebuilding `results/ta_edge_sop/combined_certified_manifest.json` + `CERTIFIED_FLEET_RELATIONSHIP_REPORT.md`.
- `build_core_deflated_portfolio.py` — Multiple-testing & Bailey/Lopez de Prado Deflated Sharpe Ratio (`DSR_300w`) filter against all cached Holdout trials, pruning the certified fleet into a high-sample `CORE_INSTITUTIONAL` tier (`results/ta_edge_sop/core_deflated_manifest.json` + `CORE_DEFLATED_PORTFOLIO_REPORT.md`).
- `dispatch_kaggle_overnight.py`, `dispatch_kaggle_gpu_hybrid.py`, `dispatch_kaggle_wave10_cpu.py`, `dispatch_kaggle_wave12_cpu.py`, `dispatch_kaggle_wave14_cpu.py`, `dispatch_kaggle_wave17_dual.py` & `harvest_kaggle_overnight.py` — Packages centered `100/100/100` splits, 14-pair Discovery M15 parquets, `ta_edge_sop/` scripts, and existing fleet seeds to Kaggle across CPU Xeon shards on Kaggle `1` & `2` and Dual-Tesla-T4 GPU shards (`trd-ta-gpu-combo-shard-1..4`) and merges harvested results back into the local SOP.
- `run_ta_sop_pipeline.py` — Master SOP runner (aggregates all Waves 1–11 + GPU miners, deduplicates same-symbol clones against both existing fleet seeds and within-pool finalists, smoke-tests rendered `.py` files, and runs sequential raw-tick Holdout certification).
- `candidates/` — Standalone certified/candidate raw-tick `.py` strategies.

---

## 3. Reusable SOP Commands (PowerShell)

```powershell
# 1. Run any individual TA miner on Discovery only (or subset of pairs):
$env:OPENBLAS_NUM_THREADS="1"; $env:MKL_NUM_THREADS="1"; $env:OMP_NUM_THREADS="1"
.venv\Scripts\python.exe ta_edge_sop/ta_01_trend_structure_miner.py --symbols GBPUSD,EURUSD,GBPCHF

# 2. Run the full 4-agent TA SOP end-to-end (Discovery -> Orthogonal Lock -> Raw-Tick Holdout):
.venv\Scripts\python.exe ta_edge_sop/run_ta_sop_pipeline.py --run-miners --verify-holdout

# 3. Verify already-mined Discovery finalists on Holdout without re-mining:
.venv\Scripts\python.exe ta_edge_sop/run_ta_sop_pipeline.py --verify-holdout
```
