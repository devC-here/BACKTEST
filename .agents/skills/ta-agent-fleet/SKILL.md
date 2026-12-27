---
name: ta-agent-fleet
description: >-
  6-specialist Technical Analysis agent fleet for strictly causal FX edge
  discovery on the centered 100/100/100 split (Weeks 1..100 + 201..300 Discovery,
  Weeks 101..200 Quarantined Holdout). Use when running or extending Wave 2 TA
  miners across all 14 non-USDJPY pairs.
---

# TA 6-Specialist Agent Fleet (`ta_edge_sop/`)

## Fleet Roster

1. **Trend Pullback (`ta_trend_pullback_agent`)** -> `ta_edge_sop/wave2_01_trend_pullback.py`
2. **Mean Reversion Dynamic-Exit (`ta_mean_reversion_exit_agent`)** -> `ta_edge_sop/wave2_02_mean_reversion_exit.py`
3. **Volatility Squeeze & Breakout (`ta_squeeze_breakout_agent`)** -> `ta_edge_sop/wave2_03_squeeze_breakout.py`
4. **Session Pivots & 1/Day Sweep (`ta_session_pivots_agent`)** -> `ta_edge_sop/wave2_04_session_pivots.py`
5. **Divergence & Climax Exhaustion (`ta_divergence_exhaustion_agent`)** -> `ta_edge_sop/wave2_05_divergence_exhaustion.py`
6. **Multi-Timeframe Structure (`ta_mtf_confluence_agent`)** -> `ta_edge_sop/wave2_06_mtf_confluence.py`

## Non-Negotiable Rules

- **Holdout Quarantine**: Miners only read `ta_edge_sop.ta_core.load_symbol_tf_segments` (`Weeks 1..100` & `201..300` isolated).
- **Cross-Symbol Simultaneous Execution**: Different symbols firing at the same time are allowed; zero per-symbol strategy count cap.
- **2-Week Self-Contained Warmup**: Lookbacks capped (`H4 <= 52`, `H1 <= 120`, `M30/M15 <= 200`); `er20`, `atr_rel`, and `build_dynamic_exit_signals` provided in `ta_core.py`.
- **Execution Safety**: Run in 2 batches of 3 parallel agents on low-RAM hosts, then run `ta_edge_sop/run_ta_sop_pipeline.py --verify-holdout` sequentially.
