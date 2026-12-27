# `v5.4_streak_lab` — Causal Losing-Streak Mitigation Research

Isolated research lab testing strictly causal losing-streak mitigation mechanisms against the immutable, OS Read-Only `v5.3` fleet release (`69` locked files verified via `v53_lock_guard.py`).

## Active Phase & Frozen Discovery Winners

- **Latest Phase**: `full-with-m3`
- **`M1_BEST` (Risk Throttle)**: `TH_01_IDX_STREAK4_HALF`
- **`M2_BEST` (Post-SL Cluster/AC Brake)**: `BR_05_CLUST2SL_6H_CD4H`
- **`M3_BEST` (Tick-Exact Giveback)**: `GB_03_T20_LOCK025`

## Contents

| File | Purpose |
| :--- | :--- |
| `v53_lock_guard.py` | SHA256 + OS Read-Only immutability guard for all `69` `v5.3` files |
| `V53_IMMUTABLE_LOCK_MANIFEST.json` | Frozen SHA256 manifest for `v5.3` |
| `tick_giveback_engine.py` | Numba tick-exact `M3` profit-giveback / BE-lock kernel (`EXIT_REASON_TRAIL_BE=4`) |
| `streak_portfolio_simulator.py` | Exact `v5.3`-parity causal sweep engine + 6 `M1` throttles + 6 `M2` brakes + dual-slice scorecard |
| `evaluate_streak_mechanisms.py` | End-to-end evaluator (`--phase local-m1-m2` / `--phase full-with-m3`) |
| `results/V54_STREAK_MITIGATION_REPORT.json` | Complete machine-readable results, scorecards, prop rates, and `p_WRC` |
| `V5_4_STREAK_MITIGATION_REPORT.md` | Full human-readable comparison across Modes 1, 2, 3 & `0.375%` |

## Commands (PowerShell 5.1)

```powershell
[Environment]::SetEnvironmentVariable("OPENBLAS_NUM_THREADS","1"); [Environment]::SetEnvironmentVariable("MKL_NUM_THREADS","1"); [Environment]::SetEnvironmentVariable("OMP_NUM_THREADS","1")
.venv\Scripts\python.exe -u v5.4_streak_lab/streak_portfolio_simulator.py --self-test
.venv\Scripts\python.exe -u v5.4_streak_lab/evaluate_streak_mechanisms.py --phase local-m1-m2
```
