# v5.0_production Strictly Causal FX Production Fleet

**Status:** Certified & Strictly Causal (`USDJPY` Permanently Excluded)  
**Chronological Split:** Discovery `Weeks 1..210` (70%) / Holdout `Weeks 211..300` (30%, strict single-shot out-of-sample quarantine)  
**Execution Contract:** Subsequent-tick fill (`T_fill > T_signal`), `2`-week rolling causal warmup, floating raw ECN Bid/Ask spreads, `$4.00/lot` round-turn commission, `0.20` pips entry slippage, and **0 Gate-0 truncation-causality violations**.

---

## Certified Fleet Roster (`4` Active Strategies)

Aggregate Unfiltered Holdout (`Weeks 211..300`): **151 trades**, **51.0% WR**, **PF 1.68**, **+1,136.1p** (Discovery `Weeks 1..210`: **366 trades**, **+1,774.8p**).  
Aggregate Regime-Gated Holdout (`results/v5_production_regime_report.json`): **111 trades** (`26.5%` pruned), **51.4% WR**, **PF 1.59**, **+831.7p**.

| Slot | Symbol | Strategy File | Archetype | Base SL/TP (pips) | Discovery (`Weeks 1..210`) | Holdout (`Weeks 211..300`) | Holdout Ex-Top3 | Stress Tier |
| :---: | :--- | :--- | :--- | :---: | :--- | :--- | :---: | :--- |
| 1 | `AUDCAD` | `strategy_01_audcad_h4_bb_ema_mr.py` | `H4_BB_MR_V6` | `48.0 / 96.0` | 94tr (55.3%, PF 1.47, +627.6p) | 43tr (48.8%, PF 1.97, +330.4p) | `+95.6p` | `STRESS_5OF5` (`5/5`) |
| 2 | `EURUSD` | `strategy_02_eurusd_daily_pivot_ny.py` | `DAILY_PIVOT_PB` | `14.0 / 28.0` | 89tr (40.4%, PF 1.20, +153.6p) | 42tr (54.8%, PF 2.06, +292.1p) | `+208.2p` | `STRESS_5OF5` (`5/5`) |
| 3 | `GBPJPY` | `strategy_03_gbpjpy_h4_sqz_brk.py` | `H4_COMP_SQZ_V5` | `40.0 / 60.0` | 88tr (51.1%, PF 1.38, +658.4p) | 40tr (50.0%, PF 1.40, +326.3p) | `+146.8p` | `BASELINE_ONLY_FROM_V50` (`3/5`) |
| 4 | `USDCAD` | `strategy_04_usdcad_pdhl_sweep_ldn.py` | `PDHL_SWEEP` | `16.0 / 32.0` | 95tr (42.1%, PF 1.36, +335.2p) | 26tr (50.0%, PF 1.84, +187.3p) | `+92.2p` | `STRESS_5OF5` (`5/5`) |

*(Note: `strategy_01_audcad_h4_bb_ema_mr.py` uses dynamic causal H4 ATR(14)-scaled SL/TP and forced EMA20/10-bar exits around a `48/96` baseline; Slot 3 `GBPJPY` retains its inherited `BASELINE_ONLY_FROM_V50` stress tier from `v5.0/`, while all new candidate gates enforce `5/5` broker stress survival.)*

---

## Hybrid Discovery & 7-Gate Expansion Summary (`results/v5_production_mining_summary.json`)

Using hybrid **CPU-only Kaggle Shards 1–3 (`trd-v5p-mine-shard-1..3`, 4 Xeon vCPUs each, 0% GPU/TPU)** + local workstation `EURUSD` Discovery screening (`Weeks 1..210` only across all 9 non-USDJPY pairs, `USDJPY` permanently excluded):
- **Wave 2 Discovery Pool (`140.3s` total parallel cloud + merge)**: Screened 14 low-DOF causal archetypes with Friday EOD weekly-close parity, conservative `1.10x/1.55x` intrabar spread cushions, Long/Short symmetry, `>=3/4` positive calendar years (`2021..2024`), `2024 PF >= 1.02`, 3-fold era stability, and `<35%` pairwise overlap -> produced **17 orthogonal Discovery candidates** across 6 pairs (`EURGBP` [4], `EURNZD` [1], `NZDCAD` [1], `EURUSD` [4], `USDCAD` [2], `GBPJPY` [5]; `AUDNZD` & `GBPCHF` returned `0` setups meeting the anti-curve-fit bar, and `AUDCAD` overlapped Slot 1).
- **7-Gate Raw-Tick Holdout Certification (`752.6s` with `--fast-fail-holdout` & `--require-stress-5of5`)**: All `17/17` passed **Gate 0 (`0` truncation causality violations)** and **Gate 5 (`<50%` overlap & `<0.50` correlation)**, while **`0/17` simultaneously cleared Gate 1 (`>=15` Holdout trades), Gate 2 (`PF >= 1.20`), Gate 3 (`Net ex Top 3 > 0`), and Gate 6 (`5/5` Stress)** (`EURGBP H4_BB_EMA_MR` came closest at `37` trades, `PF 1.35`, `+91.1p`, `5/5` Stress, missing only Gate 3 Ex-Top-3 at `-31.0p`). Strict out-of-sample discipline was preserved without relaxing thresholds or multiple-testing on Holdout.

---

## Causal 20-Slot MTM Portfolio Simulation (`results/v5_production_portfolio_simulation.json`)

Evaluated strictly causally on Holdout Weeks `211..300` M15 Bid/Ask timelines (`$5,000` initial equity, `$4.00/lot` commission):

| Scenario | Net USD | ROI % | Max DD | Daily Sharpe | Win Rate | Profit Factor | Acc / Blk / Cut |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `no_cut__fixed_0.03` | `+$260.25` | `+5.21%` | `$51 (0.99%)` | `1.98` | `51.0%` | `1.72` | `151 / 0 / 0` |
| `no_cut__fixed_0.04` | `+$347.00` | `+6.94%` | `$68 (1.30%)` | `1.98` | `51.0%` | `1.72` | `151 / 0 / 0` |
| `no_cut__risk_0.5pct` | `+$1,263.56` | `+25.27%` | `$184 (3.09%)` | `2.12` | `51.0%` | `1.77` | `151 / 0 / 0` |
| `causal_mtm_room_making__risk_0.5pct` | `+$1,244.68` | `+24.89%` | `$184 (3.10%)` | `2.10` | `50.3%` | `1.76` | `151 / 0 / 0` |
| `regime_filtered__risk_0.5pct` | `+$710.27` | `+14.21%` | `$234 (4.16%)` | `1.41` | `50.5%` | `1.54` | `111 / 0 / 0` |

---

## Included Files & Re-Verification Commands

- `FLEET_MANIFEST.json` — Complete manifest, SHA-256 hashes, stress tiers, and Gate 0–6 audit records
- `live_regime_filter.py` — 5-state Discovery-calibrated strictly causal regime classifier (`LiveMarketRegimeFilter`)
- `trade_controller.py` — Risk, spread guard, slot cap, and commission/pip-value controller
- `run_portfolio_simulation.py` — Strictly causal Mark-to-Market 20-slot portfolio simulator

```powershell
$env:OPENBLAS_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'; $env:OMP_NUM_THREADS='1'
.venv\Scripts\python.exe v5.0_production\run_portfolio_simulation.py --manifest v5.0_production\FLEET_MANIFEST.json --trades-dir results\v5_production_manifests --regime-module v5.0_production\live_regime_filter.py --output results\v5_production_portfolio_simulation.json
```
