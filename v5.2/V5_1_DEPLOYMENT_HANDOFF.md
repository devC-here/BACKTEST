# TRD `v5.1` Production Deployment Handoff & Change Specification

> **Purpose**: Pass this file directly to your live deployment agent (`H1-ONLINE` / `production_deploy`) alongside `v5.1/deployed_config.json` and `v5.1/DEPLOYED_FLEET_MANIFEST.json` to upgrade to the verified **`v5.1`** multi-asset portfolio.
> **Evidence & Full Metrics**: [`PORTFOLIO_10YR_REPORT.json`](PORTFOLIO_10YR_REPORT.json), [`backtest_results/V51_CAMPAIGN_MASTER_REPORT.json`](backtest_results/V51_CAMPAIGN_MASTER_REPORT.json), and [`V5_1_BACKTEST_AND_DEPLOYMENT_REPORT.md`](V5_1_BACKTEST_AND_DEPLOYMENT_REPORT.md).
> **Units Policy**: All figures are reported strictly in **Pips, R-Multiples, Lots, and Percentage Returns** (ZERO currency symbols).

---

## 1. Executive Summary & Campaign Comparison (`V51_CAMPAIGN_MASTER_REPORT.json`)

- **Unified Fleet with Dashboard Discretion (`52` Certified Shipped / `39` Default Active)**: All `52` certified strategies ship together in `v5.1/DEPLOYED_FLEET_MANIFEST.json` (`0` blanket decoupled). `39` `< 35%` non-overlapping core strategies default to `enabled: true` (`v51_nonov_shield24_ccy4`), while `13` overlapping peers (`>= 35%` same-symbol overlap) ship with `enabled: false` + exact `max_overlap_pct_with_primary` and `overlaps_with_primary_id` linkage so the dashboard can toggle individual strategies or switch `dashboard_controls.active_roster_mode` (`non_overlapping_default`, `all_certified`, `strict_only`, `custom_dashboard_selection`) at runtime.
- **Recommended Default Roster (`v51_nonov_shield24_ccy4`, `39` Default Active across `13` symbols)**: `lot_divisor = 3.0` (`0.25%` 1R), `concurrency_cap = 24`, `per_symbol_cap = 2`, Guards `1–8` ON, and Currency Guard `4/6` (`enable_lot_tapering = false`).
- **10.73-Year Verified Result (`v51_nonov_shield24_ccy4`)**: `16,180` trades | `+340,080.5` pips | **`+2905.83R`** (`+228.21R/yr`) | Max DD `33.20R` (`7.98%` comp DD) | **Calmar `6.87`** | **PF `1.356`**.
- **Blind Holdout (`v51_nonov_shield24_ccy4`)**: `5,852` trades | **`+937.09R`** (`+160.63R/yr`) | Max DD `29.82R` (`7.23%` comp DD) | **Holdout Calmar `5.39`** | **Holdout PF `1.311`**.
- **`1.30x` Spread + Stress Slip (`v51_nonov_shield24_stress13x`)**: `16,254` trades | **`+2508.65R`** (`86.3%` R retention) | Calmar `5.54` | PF `1.300` | Blind Holdout **`+824.29R`** (Calmar `4.54`).
- **Multi-Asset Expansion vs `fx_only_nonov_shield20`**: Total R improves from `+1611.22R` -> **`+2905.83R`**, and Blind Holdout Calmar jumps from `4.06` -> **`5.39`**.
- **Note on Shield8 Reference**: `v51_nonov_shield8` is not a standalone `exp_id` in `V51_CAMPAIGN_MASTER_REPORT.json` (which evaluates `v51_nonov_shield24_ccy4`, `v51_nonov_shield20`, `v51_all_shield20`, `v51_diversified1_shield`, and `v51_strict_only_shield20`); Shield8 (Guards `1–8` ON, Guards `9–10` OFF) is supported in `v5.1/deployed_config.json` and measured in `V51_INDICES_SLICE_SUMMARY.json` when present.

| Config (`exp_id`) | Pass | Strats | Trades | Win % | Total R | Ann R | Max DD R | Calmar R | PF (R) | Comp Ret % | Comp DD % | HO Trades | Holdout R | HO Calmar | HO PF |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v51_nonov_shield24_ccy4` | `1x` | 39 | 16,180 | 43.12% | +2905.83R | +228.21R | 33.20R | 6.87 | 1.356 | +128,809.62% | 7.98% | 5,852 | +937.09R | 5.39 | 1.311 |
| `v51_nonov_shield20` | `1x` | 39 | 15,310 | 42.80% | +2604.91R | +204.57R | 34.72R | 5.89 | 1.336 | +61,031.75% | 8.39% | 5,506 | +837.58R | 4.42 | 1.294 |
| `v51_all_shield20` | `1x` | 52 | 16,784 | 42.75% | +2636.79R | +207.08R | 48.37R | 4.28 | 1.314 | +65,751.72% | 11.42% | 6,064 | +746.12R | 3.67 | 1.238 |
| `v51_all_shield24_ccy4` | `1x` | 52 | 17,945 | 43.13% | +3006.53R | +236.12R | 51.02R | 4.63 | 1.337 | +164,533.96% | 12.01% | 6,511 | +888.93R | 3.74 | 1.266 |
| `v51_diversified1_shield` | `1x` | 13 | 7,615 | 42.94% | +1537.63R | +120.76R | 27.52R | 4.39 | 1.396 | +4,339.12% | 6.73% | 2,769 | +516.08R | 3.50 | 1.361 |
| `fx_only_nonov_shield20` | `1x` | 25 | 10,726 | 43.03% | +1611.22R | +150.20R | 37.61R | 3.99 | 1.286 | +5,133.73% | 9.05% | 3,951 | +583.43R | 4.06 | 1.277 |
| `non_fx_only_shield12` | `1x` | 14 | 4,926 | 42.73% | +1109.84R | +87.16R | 24.87R | 3.50 | 1.484 | +1,457.58% | 6.06% | 1,695 | +297.80R | 2.94 | 1.364 |
| `v51_strict_only_shield20` | `1x` | 18 | 9,559 | 41.96% | +1741.21R | +136.74R | 43.67R | 3.13 | 1.355 | +7,186.54% | 10.36% | 3,466 | +591.20R | 3.87 | 1.325 |
| `v51_nonov_shield24_stress13x` | `stress13x` | 39 | 16,254 | 42.28% | +2508.65R | +197.01R | 35.55R | 5.54 | 1.300 | +47,694.36% | 8.54% | 5,870 | +824.29R | 4.54 | 1.268 |
| `v51_nonov_shield20_stress13x` | `stress13x` | 39 | 15,375 | 41.96% | +2271.94R | +178.42R | 34.50R | 5.17 | 1.286 | +26,502.08% | 8.34% | 5,510 | +735.03R | 3.87 | 1.253 |
| `fx_only_all_shield20` | `1x` | 38 | 12,272 | 42.97% | +1657.61R | +154.52R | 61.92R | 2.50 | 1.262 | +5,742.86% | 14.46% | 4,532 | +502.74R | 3.28 | 1.210 |
| `v51_all_raw` | `1x` | 52 | 30,288 | 43.18% | +5628.12R | +442.00R | 111.41R | 3.97 | 1.376 | +106,316,027.17% | 24.36% | 11,206 | +1867.08R | 3.74 | 1.327 |

---

## 2. Verified `v5.1` Promotion Profiles (`v5.1/deployed_config.json`)

Keep **`lot_divisor = 3.0`** (`0.25%` equity 1R per trade), **`concurrency_cap = 24`** (or `20` in conservative Option C), **`per_symbol_cap = 2`**, **`per_asset_class_caps = {"forex": 20, "stock": 6, "index": 4, "metal": 3}`**, **permanent lockout for `USDJPY`, `USATECHIDXUSD`, `NSXUSD`**, and **Guards `1–8` ON** across all deployment profiles.

### Option A — Recommended Default (`v51_nonov_shield24_ccy4`)
- **Concept**: Deploy the **`39` Non-Overlapping strategies** (`< 35%` overlap) with `concurrency_cap = 24`, Guards `1–8` ON, and Guards `9–10` relaxed currency cap (`max_net_currency_slots = 4`, `max_gross_currency_slots = 6`, `enable_lot_tapering = false`).
- **Verified Full & Blind Holdout**: Full `+2905.83R` (Calmar `6.87`, PF `1.356`) | Blind Holdout `+937.09R` (Calmar `5.39`, PF `1.311`).
```json
{
  "concurrency_cap": 24,
  "risk_model": {
    "correlation_guardrails": {
      "enabled": true,
      "corr_timeframe_minutes": 60,
      "corr_lookback_bars": 72,
      "min_overlap_bars": 24,
      "max_bar_cache": 500,
      "max_net_currency_slots": 4,
      "max_gross_currency_slots": 6,
      "corr_timing_threshold": 0.7,
      "corr_timing_cooldown_minutes": 0,
      "corr_adverse_threshold": 0.65,
      "corr_adverse_loss_pct": 50.0,
      "corr_cluster_threshold": 0.75,
      "max_correlated_cluster_slots": 2,
      "conflict_alert_threshold": 0.65,
      "enable_signal_ranking": true,
      "enable_lot_tapering": false,
      "enable_cluster_room_making": false
    }
  }
}
```

### Option B — Pure Shield8 Mode (`v51_shield8` — Guards `1–8` ON, Correlation Guardrails OFF)
- **Concept**: Keep Guards `1–8` (`concurrency_cap = 24`, `per_symbol_cap = 2`, `per_asset_class_caps`, `post_sl_symbol_cooldown_minutes = 30`, Friday `19:00 UTC` cutoff for `forex`/`metal`) active while turning off Guards `9–10` correlation/currency caps completely.
```json
{
  "concurrency_cap": 24,
  "risk_model": {
    "correlation_guardrails": {
      "enabled": false,
      "enable_signal_ranking": false,
      "enable_lot_tapering": false,
      "enable_cluster_room_making": false,
      "notes": "Shield8 mode keeps Guards 1-8 active while disabling Guards 9-10 currency/correlation guardrails."
    }
  }
}
```

### Option C — Conservative Cap-20 + Tight CCY 3/5 (`v51_nonov_shield20` vs `v51_all_shield20`)
- **`v51_nonov_shield20` (`39` non-overlapping)**: Full `+2604.91R` (Calmar `5.89`, PF `1.336`) | Blind Holdout `+837.58R` (Calmar `4.42`).
- **`v51_all_shield20` (all `52`)**: Full `+2636.79R` (Calmar `4.28`, PF `1.314`) | Blind Holdout `+746.12R` (Calmar `3.67`).

### Rolling 5-Day-Step Prop Challenge (`v51_nonov_shield24_ccy4`)
| Risk Profile | Starts | P1 Pass % | Both Pass % | Completed Pass % | Fail Daily | Fail Max DD | Med Days P1 / Both |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0.25%/R (div=3.0) | 922 | 97.07% | 94.47% | 100.00% | 0 | 0 | 48.6d / 90.6d |
| 0.375%/R (div=2.0) | 922 | 96.53% | 94.03% | 97.75% | 0 | 20 | 32.3d / 60.2d |
| 0.50%/R (div=1.5) | 922 | 91.11% | 84.16% | 86.13% | 21 | 104 | 23.5d / 43.6d |
| 0.75%/R (div=1.0) | 922 | 76.03% | 60.63% | 61.43% | 170 | 181 | 13.6d / 25.7d |
| 0.75%/R + half-risk below -3% DD | 922 | 87.20% | 80.48% | 82.44% | 62 | 96 | 16.7d / 35.2d |
| 1.00%/R + half-risk@-3% + 3% daily stop | 922 | 81.78% | 66.49% | 67.21% | 109 | 190 | 13.5d / 27.8d |

---

## 3. Unified `52`-Strategy Deployed Fleet & Dashboard Controls (`39` Default Enabled / `13` Dashboard-Toggleable Overlap)

- **Dashboard Roster Discretion (`v5.1/deployed_config.json -> dashboard_controls`)**:
  - `non_overlapping_default` *(default)*: enables `39` `PRIMARY_NON_OVERLAPPING` strategies (`enabled_by_default = true`) and keeps `13` `OVERLAPPING_OPTIONAL` strategies loaded in the dashboard (`enabled = false`) for 1-click operator activation.
  - `all_certified`: enables all `52` certified strategies concurrently (`v51_all_shield24_ccy4`).
  - `strict_only`: enables only `STRICT_DEPLOYABLE` strategies.
  - `custom_dashboard_selection`: respects individual per-strategy `enabled` toggles and `strategy_enabled_overrides` set in the dashboard.

| Asset Class | Total Shipped | Default Active (`<35%`) | Optional Overlap | Asset-Class Concurrency Cap |
| :--- | :---: | :---: | :---: | :---: |
| `forex` | 38 | 25 | 13 | 20 |
| `metal` | 3 | 3 | 0 | 3 |
| `index` | 11 | 11 | 0 | 4 |
| `stock` | 0 | 0 | 0 | 6 |

| Symbol | Total Shipped | Default Active (`<35%`) | Optional Overlap |
| :--- | :---: | :---: | :---: |
| `AUDJPY` | 3 | 3 | 0 |
| `AUDUSD` | 1 | 1 | 0 |
| `EURJPY` | 14 | 6 | 8 |
| `EURUSD` | 7 | 4 | 3 |
| `FRXEUR` | 1 | 1 | 0 |
| `GBPJPY` | 5 | 4 | 1 |
| `GBPUSD` | 2 | 2 | 0 |
| `HKXHKD` | 4 | 4 | 0 |
| `SPXUSD` | 3 | 3 | 0 |
| `UKXGBP` | 3 | 3 | 0 |
| `USDCAD` | 3 | 2 | 1 |
| `USDCHF` | 3 | 3 | 0 |
| `XAUUSD` | 3 | 3 | 0 |

### Dashboard-Toggleable Optional Overlapping Strategies (`13` Shipped with `enabled: false` by Default)

| Strategy ID | Symbol | Tier | Max Overlap % | Overlaps With Primary Strategy | Comb Holdout R (`1x`) | Min Holdout PF |
| :--- | :--- | :--- | :---: | :--- | :---: | :---: |
| `EURJPY_COMP_3X_TA_01M180_TA_03M240_TA_19M180` | `EURJPY` | `HIGH_FREQ_EXCEPTION` | 92.35% | `EURJPY_COMP_3X_TA_01M180_TA_03M240_TA_14M120` | +70.15R | 1.360 |
| `EURJPY_COMP_3X_SE_01M60_TA_01M180_TA_01M120` | `EURJPY` | `STRICT_DEPLOYABLE` | 62.35% | `EURJPY_COMP_3X_TA_01M180_TA_03M240_TA_14M120` | +65.08R | 1.170 |
| `EURJPY_TA_01_M240_D14_RN` | `EURJPY` | `STRICT_DEPLOYABLE` | 78.00% | `EURJPY_COMP_3X_SE_01M60_TA_01M240_TA_12M120` | +58.03R | 1.290 |
| `EURJPY_COMP_3X_SE_08M60_TA_01M180_TA_03M240` | `EURJPY` | `HIGH_FREQ_EXCEPTION` | 90.59% | `EURJPY_COMP_3X_TA_01M180_TA_03M240_TA_14M120` | +56.23R | 1.250 |
| `EURUSD_COMP_3X_TA_14M120_TA_01M180_SE_02M120` | `EURUSD` | `STRICT_DEPLOYABLE` | 42.42% | `EURUSD_COMP_3X_TA_22M180_SE_02M120_TA_13M120` | +47.67R | 1.330 |
| `EURJPY_COMP_2X_TA_14M120_SE_02M240` | `EURJPY` | `STRICT_DEPLOYABLE` | 35.14% | `EURJPY_COMP_2X_TA_14M120_TA_10M180` | +46.81R | 1.290 |
| `EURJPY_COMP_3X_TA_03M240_TA_01M120_TA_14M120` | `EURJPY` | `PORTFOLIO_COMPONENT` | 38.60% | `EURJPY_COMP_2X_TA_14M120_TA_10M180` | +44.57R | 1.140 |
| `GBPJPY_TA_03_M120_D30_RN` | `GBPJPY` | `STRICT_DEPLOYABLE` | 51.39% | `GBPJPY_COMP_3X_SE_02M240_TA_03M120_TA_02M240` | +36.91R | 1.280 |
| `EURUSD_COMP_2X_TA_22M180_SE_02M60` | `EURUSD` | `STRICT_DEPLOYABLE` | 41.51% | `EURUSD_COMP_3X_TA_22M180_SE_02M120_TA_13M120` | +35.76R | 1.450 |
| `EURJPY_COMP_2X_TA_14M120_SW_05M120` | `EURJPY` | `STRICT_DEPLOYABLE` | 42.11% | `EURJPY_COMP_2X_TA_14M120_TA_10M180` | +33.64R | 1.370 |
| `EURJPY_HYB3NT_MS05M60_TA01M240_TA01M120_3_14_20` | `EURJPY` | `PORTFOLIO_COMPONENT` | 36.47% | `EURJPY_COMP_3X_TA_01M180_TA_03M240_TA_14M120` | +32.19R | 1.120 |
| `EURUSD_COMP_3X_TA_13M240_TA_14M120_TA_22M180` | `EURUSD` | `PORTFOLIO_COMPONENT` | 35.38% | `EURUSD_COMP_3X_TA_22M180_SE_02M120_TA_13M120` | +21.87R | 1.260 |
| `USDCAD_COMP_2X_SW_04M240_CX_03M240` | `USDCAD` | `PORTFOLIO_COMPONENT` | 40.00% | `USDCAD_MR_01_M240_REF007` | +20.16R | 1.170 |

---

## 4. Equity Index-Only Slice (`V51_INDICES_SLICE_SUMMARY.json`)

| Slice (`slice_id`) | Symbols | Trades | Win % | Total R | Ann R | Max DD R | Calmar R | PF (R) | Holdout R | HO Calmar |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `indices_only_nonov_shield8_1x` | `FRXEUR, HKXHKD, SPXUSD, UKXGBP` | 3,807 | 42.71% | +833.67R | +77.62R | 23.73R | 3.27 | 1.504 | +247.33R | 4.39 |
| `indices_only_nonov_shield8_stress13x` | `FRXEUR, HKXHKD, SPXUSD, UKXGBP` | 3,912 | 41.90% | +751.79R | +70.00R | 26.27R | 2.66 | 1.432 | +217.64R | 3.74 |
| `indices_only_all_shield8_1x` | `FRXEUR, HKXHKD, SPXUSD, UKXGBP` | 3,807 | 42.71% | +833.67R | +77.62R | 23.73R | 3.27 | 1.504 | +247.33R | 4.39 |
| `indices_only_all_shield8_stress13x` | `FRXEUR, HKXHKD, SPXUSD, UKXGBP` | 3,912 | 41.90% | +751.79R | +70.00R | 26.27R | 2.66 | 1.432 | +217.64R | 3.74 |

---

## 5. Verification Checklist for Live Deployment Agent

1. Confirm `v5.1/deployed_config.json` preserves `"lot_divisor": 3.0`, `"risk_pct_per_r": 0.25`, `"concurrency_cap": 24`, `"per_symbol_cap": 2`, `"per_asset_class_caps": {"forex": 20, "stock": 6, "index": 4, "metal": 3}`, and permanent lockout of `USDJPY`, `USATECHIDXUSD`, and `NSXUSD`.
2. Confirm `v5.1/DEPLOYED_FLEET_MANIFEST.json` resolves all `52` certified strategy files under `v5.1/strategies/<SYM>/` (`39` `enabled_by_default: true` + `13` `enabled_by_default: false` toggleable via `dashboard_controls`) and zero `USDJPY`/`USATECHIDXUSD`/`NSXUSD` entries.
3. Confirm `v5.1/deployed_config.json`, `v5.1/DEPLOYED_FLEET_MANIFEST.json`, and `v5.1/V5_1_DEPLOYMENT_HANDOFF.md` contain ZERO currency symbols and ZERO `usd`/`dollar` JSON keys.
4. Run `.venv\Scripts\python.exe scripts/build_v51_portfolio_report.py` (with single-thread BLAS/OMP env vars `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OMP_NUM_THREADS=1`) to confirm `manifest == disk`, `py_compile`, and Gate-0 `0` violations prior to starting `production_deploy/mt5_live_runner.py`.
5. Run a live-bridge smoke check against `v5.1/deployed_config.json` and `v5.1/DEPLOYED_FLEET_MANIFEST.json` before enabling live order routing.
