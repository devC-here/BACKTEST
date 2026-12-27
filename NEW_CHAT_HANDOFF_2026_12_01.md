# TRD v5.0 10-Year FX Discovery — New Chat Handoff (`2026-12-01`)

> **Quick-Start Prompt for New Chat:**
> *"Read `NEW_CHAT_HANDOFF_2026_12_01.md` and `MASTER_TA_PA_STRATEGY_CHECKLIST.md`, then continue immediately from **Section 6 (Exact Next Actions)**."*

---

## 1. Mission & Core Objective
We are building **`v5.0/`** (`d:\PROJECT\TRD\MODELS GENERATIONS\BACKTEST\v5.0\`) — a **strictly causal, zero-lookahead, 10-year raw-tick verified FX portfolio** targeting **`30+` diversified strategies** across all **14 non-USDJPY FX pairs**:
`EURUSD`, `GBPUSD`, `GBPJPY`, `EURJPY`, `AUDJPY`, `AUDUSD`, `USDCAD`, `USDCHF`, `EURGBP`, `GBPCHF`, `AUDCAD`, `NZDCAD`, `AUDNZD`, `EURNZD`.

### Non-Negotiable Rules (Never Relax)
1. **Strict Causality (Gate-0)**: Every `.py` strategy in `v5.0/strategies/<SYM>/` must pass `smoke_test_rendered_strategy` with **`0` lookahead/truncation violations** and run standalone from 1-symbol `TICK_DTYPE` ticks (`generate_signals(self, ticks)`).
2. **Discontinuous 10-Year Split**:
   - **Discovery** (parameter selection & compositing ONLY): `era_2015_2019` Weeks `1..80` + `181..261`, and `era_2021_2026` Weeks `1..100` + `201..300`.
   - **Quarantined Blind Raw-Tick Holdout** (evaluated ONCE per finalist): `era_2015_2019` Weeks `81..180` (`1.9231 yrs`) and `era_2021_2026` Weeks `101..200` (`1.9231 yrs`).
   - **Never stitch** `era_2015_2019` and `era_2021_2026` equity curves or indicators across the 2019–2021 gap.
   - **Never snoop Holdout** (`finalists`, `holdout_*`) to pick Discovery seeds, parameters, or composite components.
3. **Broker Friction & Stress**: `$10,000` account basis, `$4.00/lot` commission, `0.20p` base slippage (`0.35p` stress), and **`1.30x` spread + `0.35p` slip stress net positive in BOTH eras**.
4. **Protected Assets**: Never modify `tick_engine/core/engine.py`, `USDJPY`, `USATECHIDXUSD`, or credential files.
5. **Mandatory `/swarm`, Maximum Parallelism & GPU/TPU Priority** (`AGENTS.md`, `C:\Users\kdev2\.gemini\config\AGENTS.md`, `.agents/rules/parallel_agents_gpu_tpu_priority.md`, `.agents/rules/tri_asset_compute_sop.md`):
   - **Always use `/swarm`** (`swarm` tool + `.system_generated/swarm/plan.json`) for substantive tasks, spawning as many parallel swarm workers as cleanly map to orthogonal files/symbols/waves.
   - Maximize local + cloud compute saturation across all 5 Kaggle accounts (`K1..K5`) using **TPU (`TpuV5E8`) -> GPU (`NvidiaTeslaT4`) -> CPU** multi-wave async dispatches (`--symbols` sharding, up to `21` simultaneous cloud kernels) and reactive `schedule` wakeups (never shell `sleep`).
6. **Host & Shell Guardrails**:
   - Windows PowerShell: **never use `&&`** (use `; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE };`), **never use nested quotes in `python -c "..."`** (use `@' ... '@ | python -u -`), and **never load raw 10-year tick parquets locally** (`7.28 GB` RAM cap, set `OPENBLAS/MKL/OMP_NUM_THREADS=1`).

---

## 2. Current Certified Fleet (`v5.0/`)
- **Total Certified Strategies**: **`33`** across **`8` pairs** (`EURJPY` ×12, `EURUSD` ×7, `GBPJPY` ×4, `USDCAD` ×3, `AUDJPY` ×3, `USDCHF` ×2, `AUDUSD` ×1, `GBPUSD` ×1), all Gate-0 verified (`33/33` `ok=True`, `0` violations). Tiers: `13` `STRICT_DEPLOYABLE`, `3` `HIGH_FREQ_EXCEPTION`, `17` `PORTFOLIO_COMPONENT`.
- **Remaining Uncertified `6` Pairs**: `EURGBP`, `GBPCHF`, `AUDCAD`, `NZDCAD`, `AUDNZD`, `EURNZD` (Diagnostics archived in `scratch/swarm_notes/diag_majors.md` & `diag_crosses.md`; Phase 4 enriched `components_rn/` across all `10` under-utilized pairs including `+363` surgical legs from `TA_SURG_U10`).
- **Portfolio Metrics** (`v5.0/PORTFOLIO_10YR_REPORT.json`):
  - `all_certified_fleet` (`33` strategies, `8` pairs): **`+281.12%/yr`**, Worst DD **`60.96%`**, **PortCalmar `4.61`** (`15-19: +274.67%/yr` `DD=36.97%` `Cal=7.43`, `21-26: +287.57%/yr` `DD=60.96%` `Cal=4.72`; `1.30x` stress: `+263.84%/yr` & `+231.09%/yr`)
  - `non_overlapping_fleet` (`21` strategies, `8` pairs, `< 35%` `±15m` entry overlap): **`+174.29%/yr`**, Worst DD **`26.53%`**, **PortCalmar `6.57`** (`15-19: +175.73%/yr` `DD=21.61%` `Cal=8.13`, `21-26: +172.84%/yr` `DD=26.53%` `Cal=6.51`; `1.30x` stress: `+167.31%/yr` & `+137.02%/yr`)
  - `diversified_one_per_symbol` (`8` strategies, `8` pairs): **`+72.31%/yr`**, Worst DD **`17.57%`**, **PortCalmar `4.12`** (`15-19: +74.67%/yr` `DD=12.55%` `Cal=5.95`, `21-26: +69.94%/yr` `DD=17.57%` `Cal=3.98`; `1.30x` stress: `+68.36%/yr` & `+52.98%/yr`)

---

## 3. Key Architecture & Code Changes Completed This Session
1. **`ta_edge_sop/lib/` Dedicated Strategy Library (`51` Public Exports)**:
   - Containerized duplicated causal primitives (`indicators.py`: `kalman_1d`, `rolling_ou_halflife`, `variance_ratio`, `semivariance_ratio`, `garman_klass_vol`, `resolve_dom`, `weekly_open_series`, `shift_past`, `zscore`, `ensure_base_ind`), execution/prefix routing (`execution.py`: `MODULAR_SWARM_PREFIXES`, `SWING_EXIT_PREFIXES`, `MR_EXIT_PREFIXES`, `dispatch_family_signals`, `cartesian_grid`), Gate-0 causality checker (`validation.py`: `verify_family_causality`), and Kaggle wrappers (`kaggle_wave.py`).
   - Refactored `fam_oceania_10yr.py`, `fam_eurfranc_10yr.py`, and `fam_thinmajors_10yr.py` onto `ta_edge_sop.lib` with bit-identical SHA-256 signal parity.
2. **Per-Family Finalist Fairness & Wide `rf=-1` Surgical Defense (`ta_edge_sop/symbol_miner_10yr.py`, `scripts/dispatch_ta_wave_10yr.py`)**:
   - Extracted `_select_fair_finalists` (two-pass per-family fairness `<= 3`/family before uncapped backfill) across `_run_multi_family_mode`, `_run_surgical_seeds_mode`, and `_run_direct_candidates_mode`.
   - Upgraded `_run_surgical_seeds_mode` (`14` exit profiles incl. `rf=-1` wide swing profiles + `loss_cd`/`adv_cut`/`prog_lock`), upgraded `build_rn_seeds` (strictly Discovery-only `--symbols` & `--fresh-only` via `rn_surgical_seen.json`), and registered `TA_P4_KALMAN`, `TA_P4_MACRO`, `TA_SURG_U10`, `TA_W9_U10`, `TA_U10_C1`, `TA_U10_NT1`.
3. **101 Total Strategy Families Across Phases 1–4 (`SWARM_FAMILY_NAMES = 36`, `FAMILY_NAMES = 101`)**:
   - Phase 1–3: `SW_01..06`, `MR_01..04`, `MX/CX/SX/AX/EX/HX/OX/FX/RX`.
   - Phase 4 (built purely on `ta_edge_sop.lib`): `fam_kalman_ou_10yr.py` (`KX_01..03`), `fam_calendar_macro_10yr.py` (`QX_01..03`), `fam_vol_asymmetry_10yr.py` (`VX_01..03`) — `9/9` passed `verify_family_causality` (`0` mismatches) and `QX_01M180` co-built `USDCHF_COMP_2X_QX_01M180_AX_03M240`.

---

## 4. Kaggle Account Fleet (`K1..K5`) & Concurrency Limits (Empirically Observed)
| Account | Username | Auth & Datasets | Quotas (GPU / TPU) | Concurrent Batch Limit Observed |
| :--- | :--- | :--- | :--- | :--- |
| **`K1`** | `devchaudharyyyy` | `OK`, `7/7` | `6.0h` / `20.0h` | **`1` concurrent batch session** |
| **`K2`** | `devchaudharyyy2` | `OK`, Owner | `5.4h` / `20.0h` | **`5` concurrent CPU** + `3+` TPU / GPU |
| **`K3`** | `roboloxo` | `OK`, `7/7` | `6.0h` / `20.0h` | **`5` concurrent CPU** + TPU / GPU |
| **`K4`** | `rohankumarrrrr01` | `OK`, `7/7` | `6.0h` / `20.0h` | **`5` concurrent CPU** + `4+` TPU / GPU |
| **`K5`** | `hritiknautiyal` | `OK`, `8/8` (`6/6` shards) | `6.0h` / `20.0h` | **`5` concurrent CPU** + TPU / GPU *(verified 5/5)* |

> **Load-Sharing Tip**: `push_wave` (without `--cpu-only`) automatically uses `K2..K5` TPUs (`TpuV5E8`, `100h/wk` across `K1..K5`), `NvidiaTeslaT4`, and CPU overflow (**`21` total concurrent batch slots**: `K2=5`, `K3=5`, `K4=5`, `K5=5`, `K1=1`).

---

## 5. Completed Waves & Live Fleet State (`2026-12-02`)
- **All Waves Complete (`0` in-flight Kaggle sessions; `K1..K5` synced at `sha256=677149b850fa`)**:
  - **Phases 1–3 (`31` strategies, `8` pairs)**: Grew `v5.0/` from `10` -> `31` (`EURJPY` ×12, `EURUSD` ×7, `GBPJPY` ×4, `USDCAD` ×3 via `OX_01`, `AUDJPY` ×2, `USDCHF` ×1, `AUDUSD` ×1, `GBPUSD` ×1).
  - **Phase 4 `/swarm` Waves (`10` Less-Utilized Pairs — `TA_P4_KALMAN`, `TA_P4_MACRO`, `TA_SURG_U10`, `TA_W9_U10`, `TA_U10_C1`, `TA_U10_NT1`; `48,449` configs tested, `9,422` Discovery survivors, `245` Gate-0 finalists across Blitzes `G1..G3`)**: **`+2` certified strategies -> `33` total strategies (`33/33` Gate-0 `ok=True`, `0` violations)**:
    * **`TA_U10_C1`**: **`USDCHF_COMP_2X_QX_01M180_AX_03M240`** `[PORTFOLIO_COMPONENT]` (`Comb=+3.13%/yr`, `WorstDD=5.47%`, `Calmar=0.57`; `15-19: +3.44%/yr (32t, DD=5.47%, Cal=0.63)`, `21-26: +2.81%/yr (42t, DD=3.73%, Cal=0.75)`, using new Phase-4 **`QX_01M180`** -> **Strategy #32**, **`USDCHF` ×2**).
    * **`TA_U10_C1`**: **`AUDJPY_COMP_2X_SW_04M120_TA_02M180`** `[PORTFOLIO_COMPONENT]` (`Comb=+6.23%/yr`, `WorstDD=8.19%`, `Calmar=0.76`; `15-19: +6.06%/yr (96t, DD=5.08%, Cal=1.19)`, `21-26: +6.39%/yr (98t, DD=8.19%, Cal=0.78)` -> **Strategy #33**, **`AUDJPY` ×3**).

---

## 6. Next Campaign Suggestions (Broker Live Connector & Minor-Cross Research)
1. **Live Broker Bridge / Execution Adapter (If Deploying `v5.0/`)**:
   - Note that all `33` strategies in `v5.0/strategies/<SYM>/` export offline `generate_signals(self, ticks)` (`TICK_DTYPE`) and no live broker connector (MT5 / cTrader / FIX) exists yet; scale `target_risk_usd` by `0.1x` (`~$7–$8.60`) and review `min_lot = 0.04` floor before live paper trading (`diversified_one_per_symbol` `8`-pair portfolio or `non_overlapping_fleet`).
2. **Unlocking Remaining `6` Uncertified Crosses (`EURGBP`, `GBPCHF`, `AUDCAD`, `NZDCAD`, `AUDNZD`, `EURNZD`)**:
   - Single-pair MTF rules on these `6` crosses hit blind Holdout cross-era stationarity ceilings even after fixed-R:R (`notrail`) and trailing (`enable_trail`) composition; future work on those `6` crosses should test **multi-pair cointegration / FX basket relative-value signals** (while strictly obeying single-pair `TICK_DTYPE` or approved multi-symbol causality rules).
3. **Verify & Sync Before Any Cloud Push**:
   - `.venv\Scripts\python.exe -u scripts\build_10yr_portfolio_report.py`
   - `.venv\Scripts\python.exe -u scripts\sync_kaggle_code.py --sync --instances 1,2,3,4,5`
