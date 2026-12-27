# TRD `v5.0.12` Production Deployment Handoff & Change Specification

> **Purpose**: Pass this file directly to your live deployment agent (`H1-ONLINE` / `production_deploy`) to upgrade from live **`v5.0.11`** to any of the verified **`v5.0.12`** configurations backed by `19` full `10.73`-year Dukascopy causal portfolio backtests (`era_2015_2019` + `era_2021_2026`, including `3.82`-yr Blind Holdout `W81–180` + `W101–200`).
> **Evidence & Full Metrics**: [`DEPLOYED_V5_10YR_BACKTEST_REPORT.md`](DEPLOYED_V5_10YR_BACKTEST_REPORT.md) and [`results/cloud_10yr_campaign/CAMPAIGN_MASTER_REPORT.csv`](results/cloud_10yr_campaign/CAMPAIGN_MASTER_REPORT.csv).

---

## 1. Summary of Findings (`v5.0.11` vs `v5.0.12` Candidates)

Live **`v5.0.11`** (`deployed_config.json`) already protects the portfolio cleanly (`10.66%` compounded max DD vs `57.83%` unconstrained `v500-raw`), generating **`+1,013.08R` (`+1,103.98%` / `12.0x` compounded)** over `10.73` years.

However, full-portfolio ablation proved two live bottlenecks in `v5.0.11`:
1. **Smart Lot Tapering (`enable_lot_tapering = true`) hurts risk-adjusted returns**: Down-sizing `48.5%` of entries (`0.835x` avg scale) threw away `+226.09R` (`+1,013.08R` vs `+1,239.17R`) while actually *increasing* Max DD R (`44.74R` vs `39.81R`).
2. **Tight Guard 9/10 caps (`±3` net / `5` gross + `30m` correlation cooldown) over-constrain `GBPJPY`, `EURUSD`, `EURJPY`, and `AUDJPY`**: Blocking `3,389` signals cut `10.73`-yr R from **`+1,629.18R` (`54.9x`)** down to `+1,013.08R` (`12.0x`) for virtually zero reduction in drawdown (`10.90%` vs `10.66%` compounded max DD).

---

## 2. Three Verified `v5.0.12` Promotion Profiles (Choose One)

Keep **`lot_divisor = 3.0`** (`1/3x` = `0.25%` equity 1R per trade), **`concurrency_cap = 20`**, **`USDJPY` permanently excluded**, and **Guards `1–8` ON** across all options.

### Option A — Best Overall Risk-Adjusted & Lowest Drawdown (`v512_nonov18_shield`) *(Recommended)*
- **Concept**: Deploy only the **`18` Non-Overlapping strategies** under **`v502-shield`** (Guards `1–8` ON, Guards `9–10` & lot tapering OFF).
- **10.73-Yr Verified Result**: `8,238` trades | `+64,232.8` pips | **`+1,418.87R`** (`+132.27R/yr`) | **Max DD `35.67R` (`8.92%` comp DD)** | **Calmar `3.71`** | **PF `1.326`** | **`+3,187.15%` (`32.9x`)** compounded | Blind Holdout **`+466.37R`**, **`5.99%` DD**, **Calmar `4.96`**.
- **Config Change (`active_version.json` / `deployed_config.json`)**:
  ```json
  {
    "risk_model": {
      "correlation_guardrails": {
        "enabled": false,
        "enable_signal_ranking": false,
        "enable_lot_tapering": false,
        "enable_cluster_room_making": false
      }
    }
  }
  ```
- **Strategy Roster Change (Exclude these `12` overlapping strategies, leaving `18` active)**:
  1. `EURJPY_COMP_2X_TA_14M120_SE_02M240`
  2. `EURJPY_COMP_2X_TA_14M120_SW_05M120`
  3. `EURJPY_COMP_3X_SE_01M60_TA_01M180_TA_01M120`
  4. `EURJPY_COMP_3X_SE_01M60_TA_01M240_TA_12M120`
  5. `EURJPY_COMP_3X_SE_08M60_TA_01M180_TA_03M240`
  6. `EURJPY_COMP_3X_TA_01M180_TA_03M240_TA_19M180`
  7. `EURJPY_COMP_3X_TA_03M240_TA_01M120_TA_14M120`
  8. `EURUSD_COMP_2X_TA_22M180_SE_02M60`
  9. `EURUSD_COMP_3X_TA_13M240_TA_14M120_TA_22M180`
  10. `EURUSD_COMP_3X_TA_14M120_TA_01M180_SE_02M120`
  11. `GBPJPY_TA_03_M120_D30_RN`
  12. `USDCAD_COMP_2X_SW_04M240_CX_03M240`

---

### Option B — Highest Blind Holdout R & ~`52x–55x` Growth (`v512_shield_prune2` / `v502-shield`)
- **Concept**: Run `v502-shield` (Guards `1–8` ON, Guards `9–10` & lot tapering OFF) across `28` strategies (pruning the `2` Discovery-negative `HIGH_FREQ_EXCEPTION` `EURJPY` models), or all `30` (`full10yr_v502_shield`).
- **10.73-Yr Verified Result (`v512_shield_prune2`)**: `10,250` trades | **`+75,377.7` pips** | **`+1,604.86R`** (`+149.61R/yr`) | Max DD `45.43R` (`10.77%` comp DD) | Calmar `3.29` | **`+5,075.79%` (`51.8x`)** compounded | Blind Holdout **`+516.56R`**, Calmar `3.67`. *(With all `30` unpruned: `+1,629.18R`, `54.9x` at `10.90%` DD; under `1.3x` spread stress: `+1,483.27R`, Calmar `3.05`.)*
- **Config Change (`active_version.json` / `deployed_config.json`)**:
  ```json
  {
    "risk_model": {
      "correlation_guardrails": {
        "enabled": false,
        "enable_signal_ranking": false,
        "enable_lot_tapering": false,
        "enable_cluster_room_making": false
      }
    }
  }
  ```
- **Strategy Roster Change (Prune ONLY these `2` negative `HIGH_FREQ_EXCEPTION` `EURJPY` models for `v512_shield_prune2`)**:
  1. `EURJPY_COMP_3X_SE_01M60_TA_01M240_TA_12M120`
  2. `EURJPY_COMP_3X_TA_01M180_TA_03M240_TA_19M180`

---

### Option C — Keep All `30` Strategies + Keep Guards `9–10` Active (`v512_notaper_ccy4_nocorrcd`)
- **Concept**: Zero strategy deletions and keep Guard `9`/`10` correlation/currency protection active, simply removing lot tapering and loosening the over-tightened caps/cooldowns.
- **10.73-Yr Verified Result**: `9,721` trades | `+64,876.3` pips | **`+1,475.66R`** (`+45.7%` vs `v5.0.11`) | Max DD `40.72R` (**`9.71%`** vs `10.66%`) | **Calmar `3.38`** | **`+3,649.99%` (`37.5x`)** compounded | Blind Holdout `+448.15R` (Calmar `3.40`).
- **Exact Config Diff (`risk_model.correlation_guardrails` in `active_version.json` / `deployed_config.json`)**:
  - `"enabled"`: `true` *(unchanged)*
  - `"enable_signal_ranking"`: `true` *(unchanged)*
  - `"enable_lot_tapering"`: `true` -> **`false`**
  - `"max_net_currency_slots"`: `3` -> **`4`**
  - `"max_gross_currency_slots"`: `5` -> **`6`**
  - `"corr_timing_cooldown_minutes"`: `30` -> **`0`**
  - `"corr_adverse_loss_pct"`: `25.0` -> **`50.0`**

---

## 3. Code Changes Already Made Inside `deployed_v5_backtest/` (Backtest Suite Only)

These local changes were made strictly inside the portable `deployed_v5_backtest/` backtesting package so it can replay 10-year raw tick shards and test strategy pruning (zero modifications were made to `deployed_config.json`, `FLEET_MANIFEST.json`, or any live `production_deploy/` file):

1. [`deployed_v5_backtest/engine/data_loader.py`](engine/data_loader.py):
   - Added `_load_parquet_to_m15()` inside the `.parquet` loader branch of `load_m15_bars_from_file()` to decode Dukascopy delta-compressed tick parquets (`dt, b, sp` columns + PyArrow `ts0, scale` metadata) with zero parent-repo dependencies.
2. [`deployed_v5_backtest/engine/portfolio_simulator.py`](engine/portfolio_simulator.py):
   - Added `exclude_strategies: Tuple[str, ...] = ()` to `SimulationConfig` and `exclude_strategies: Optional[Sequence[str]] = None` to `run_ablation()`.
   - In `DeployedFleetBacktester.run()`, skips excluded `strategy_id`s during active signal evaluation while keeping all `30` entries in `per_strategy` (excluded strategies log `0` trades).
3. [`deployed_v5_backtest/run_deployed_backtest.py`](run_deployed_backtest.py):
   - Added `--exclude-strategies` CLI flag (comma-separated strategy IDs) wired into `SimulationConfig`, `run_ablation()`, scorecard header, and exported JSON metadata.

---

## 4. Verification Checklist for Live Deployment Agent

Before restarting `production_deploy/mt5_live_runner.py` with the chosen Option (`A`, `B`, or `C`):
1. Confirm `active_version.json` / `deployed_config.json` preserves `"lot_divisor": 3.0`, `"concurrency_cap": 20`, `"symbol_max_concurrent": 3`, `"USDJPY"` lockout, and Guards `1–8`.
2. If adopting **Option A** (`18` strategies) or **Option B** (`28` strategies), disable/remove only the listed `strategy_id`s in the live fleet manifest/loader (confirm active strategy count is `18` or `28`).
3. Re-run `python deployed_v5_backtest/run_deployed_backtest.py --source azure-bridge --bars 500 --warmup-bars 250 --config <updated_config.json>` (with `--exclude-strategies ...` if Option A/B) as a final live-bridge smoke check before going live.
