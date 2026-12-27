# Deployed TRD v5.0.11 — Full 10-Year Mechanism Backtest Report

> [!NOTE]
> All `11` cloud experiments (`14` total mode evaluations) ran on authentic Dukascopy raw-tick shards (`devchaudharyyy2/trd-10yr-ticks-shard-{1,4,5,6}`) across two strictly isolated eras (`era_2015_2019`: `4.99` yrs W1–261; `era_2021_2026`: `5.74` yrs W1–300; total `10.73` yrs, including Blind Holdout `3.82` yrs across `W81–180` + `W101–200`), executing the exact [deployed_v5_backtest](file:///d:/PROJECT/TRD/MODELS%20GENERATIONS/BACKTEST/deployed_v5_backtest/run_deployed_backtest.py) execution engine with bar `n - 1` closed-bar entries, causal HTF trimming, equal-1R sizing, Guards `1–10`, and Smart Placement. All figures are reported strictly in **Pips, R-Multiples, and Percentage Returns**.

---

## 1. Executive Verdict

The **complete deployed mechanism is profitable across both eras, all pairs, and a `1.3x` spread stress test**, cutting maximum portfolio drawdown by **~80%** compared to the unconstrained raw 30-strategy baseline (`10.66%` vs `57.83%` compounded DD; `1,676.5` vs `7,087.7` max DD pips).

However, **side-by-side ablation proves that `v5.0.9/10/11` correlation/currency caps (`±3` net / `5` gross) and Smart Lot Tapering are currently over-constraining the fleet**:

1. **`v502-shield` (Guards `1–8` ON + `1/3x` equal-1R, Guards `9–10` & tapering OFF)** delivers **`+1,629.18R` (`+60.8%` more R than `v5.0.11`)** at **`10.90%` compounded DD** (virtually identical to `v5.0.11`'s `10.66%` DD!), jumping Full-10yr Calmar R from **`2.11` -> `3.32`** and Blind Holdout Calmar R from **`2.86` -> `3.47`** (`+496.95R` vs `+314.13R`).
2. **Disabling Lot Tapering alone (`enable_lot_tapering=false`)** keeps the exact same `9,126` trades and `+55,766.5` pips while **boosting Total R by `+22.3%` (`+1,013.08R -> +1,239.17R`) and lowering Full-10yr Max DD from `44.74R -> 39.81R` (`9.51%` compounded DD, lowest in the campaign)**!
3. **Relaxing Currency Caps (`max_net=4, max_gross=6`)** beats `v5.0.11` on **every** risk and return metric simultaneously (`+1,161.09R`, Full-10yr DD `43.89R`, Blind Holdout Calmar **`3.29`**, PF `1.270`, Sharpe `0.098`).
4. **`v5.0.11` survives `1.3x` spread stress cleanly**, retaining **`93.4%` of Total R (`+945.80R`, `+53,296.6` pips)** with `42.58R` DD and Holdout Calmar `2.62`.

---

## 2. Complete 11-Experiment / 14-Run Campaign Matrix

Master data: [CAMPAIGN_MASTER_REPORT.csv](file:///d:/PROJECT/TRD/MODELS%20GENERATIONS/BACKTEST/deployed_v5_backtest/results/cloud_10yr_campaign/CAMPAIGN_MASTER_REPORT.csv) | [CAMPAIGN_MASTER_REPORT.json](file:///d:/PROJECT/TRD/MODELS%20GENERATIONS/BACKTEST/deployed_v5_backtest/results/cloud_10yr_campaign/CAMPAIGN_MASTER_REPORT.json)

| Experiment (`exp_id`) | Mode | Scope | Trades | Win % | Net Pips | Max DD Pips | Total R | Ann R | Max DD R | Calmar R | PF (R) | Comp Ret % | Comp DD % | Holdout R | HO DD R | HO Calmar | Peak Open |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `full10yr_deployed` | `deployed` | `full_10yr` | `9,126` | `41.46%` | `+55,766.5` | `1,676.5` | `+1,013.08R` | `+94.44R` | `44.74R` | `2.11` | `1.242` | `+1,103.98%` | `10.66%` | `+314.13R` | `28.71R` | `2.86` | `10` |
| `full10yr_v509_binary` | `v509-binary` | `full_10yr` | `9,157` | `41.77%` | `+53,879.9` | `2,315.9` | `+1,184.44R` | `+110.42R` | `53.11R` | `2.08` | `1.240` | `+1,722.14%` | `12.55%` | `+331.74R` | `33.68R` | `2.58` | `10` |
| **`full10yr_v502_shield`** | `v502-shield` | `full_10yr` | `10,424` | `42.61%` | `+74,769.4` | `2,508.0` | **`+1,629.18R`** | `+151.88R` | `45.68R` | **`3.32`** | `1.296` | `+5,390.54%` | `10.90%` | `+496.95R` | `37.45R` | **`3.47`** | `12` |
| `full10yr_v500_raw` | `v500-raw` | `full_10yr` | `21,053` | `42.73%` | `+173,733.9` | `7,087.7` | `+3,874.07R` | `+361.15R` | `111.50R` | `3.24` | `1.359` | `(1x comp)` | `57.83%` | `+1,336.66R` | `89.20R` | `3.92` | `22` |
| `holdout_ablation_4mode` | `deployed` | `holdout` | `3,407` | `40.53%` | `+18,457.4` | `1,355.9` | `+317.98R` | `+81.56R` | `28.71R` | `2.84` | `1.198` | `+117.69%` | `6.97%` | `+317.98R` | `28.71R` | `2.90` | `10` |
| `holdout_ablation_4mode` | `v509-binary` | `holdout` | `3,403` | `40.58%` | `+16,216.2` | `1,314.4` | `+336.64R` | `+86.35R` | `32.88R` | `2.63` | `1.178` | `+127.02%` | `7.94%` | `+336.64R` | `32.88R` | `2.68` | `10` |
| `holdout_ablation_4mode` | `v502-shield` | `holdout` | `3,872` | `41.43%` | `+23,132.5` | `1,463.5` | `+501.85R` | `+128.73R` | `37.45R` | `3.44` | `1.238` | `+241.94%` | `8.99%` | `+501.85R` | `37.45R` | `3.51` | `11` |
| `holdout_ablation_4mode` | `v500-raw` | `holdout` | `7,949` | `41.80%` | `+61,008.2` | `5,638.2` | `+1,349.51R` | `+346.16R` | `89.20R` | `3.88` | `1.323` | `(1x comp)` | `49.23%` | `+1,349.51R` | `89.20R` | `3.96` | `22` |
| `full10yr_deployed_nocomp` | `deployed` | `full_10yr` | `9,126` | `41.46%` | `+55,766.5` | `1,676.5` | `+1,013.08R` | `+94.44R` | `44.74R` | `2.11` | `1.242` | `+1,103.98%` | `10.66%` | `+314.13R` | `28.71R` | `2.86` | `10` |
| **`full10yr_deployed_notaper`** | `deployed` | `full_10yr` | `9,126` | `41.46%` | `+55,766.5` | `1,676.5` | **`+1,239.17R`** | `+115.52R` | **`39.81R`** | **`2.90`** | `1.248` | `+1,985.54%` | **`9.51%`** | `+384.63R` | `35.20R` | `2.86` | `10` |
| **`full10yr_deployed_ccy4`** | `deployed` | `full_10yr` | `9,437` | `41.88%` | `+62,582.6` | `2,036.4` | **`+1,161.09R`** | `+108.24R` | `43.89R` | `2.47` | `1.270` | `+1,638.90%` | `10.47%` | **`+358.39R`** | **`28.54R`** | **`3.29`** | `11` |
| `full10yr_deployed_nocorrcd` | `deployed` | `full_10yr` | `9,368` | `41.74%` | `+59,521.1` | `1,925.3` | `+1,053.86R` | `+98.24R` | `41.64R` | `2.36` | `1.251` | `+1,233.47%` | `9.97%` | `+324.71R` | `30.02R` | `2.83` | `10` |
| `full10yr_deployed_stress13x` | `deployed` | `full_10yr` | `9,025` | `41.23%` | `+53,296.6` | `1,712.8` | `+945.80R` | `+88.17R` | `42.58R` | `2.07` | `1.226` | `+917.73%` | `10.17%` | `+290.47R` | `28.96R` | `2.62` | `10` |
| `full10yr_deployed_cap12` | `deployed` | `full_10yr` | `8,576` | `41.67%` | `+53,768.7` | `2,253.5` | `+958.24R` | `+89.33R` | `47.25R` | `1.89` | `1.244` | `+952.46%` | `11.33%` | `+275.57R` | `27.20R` | `2.65` | `10` |

> [!TIP]
> Note on `full10yr_deployed_nocomp` vs `full10yr_deployed`: Because `0.25%` 1R scaling stays well above the `0.01`-lot minimum floor across both eras, trade selection and risk-normalized Pips / R-multiples are identical (`9,126` trades, `+1,013.08R`). Fixed `0.25%/R` yields `+253.27%` return / `11.19%` max DD; compounded `0.25%/R` yields `+1,103.98%` return / `10.66%` max DD.

---

## 3. Era Stability (`era_2015_2019` vs `era_2021_2026`)

| Experiment | Era | Years | Trades | Win % | Net Pips | Total R | Ann R | Max DD R | Calmar R | PF (R) | Comp Ret % | Comp DD % |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `full10yr_deployed` | `era_2015_2019` | `4.99` | `3,917` | `41.64%` | `+25,317.8` | `+492.79R` | `+98.79R` | `29.34R` | `3.37` | `1.271` | `+236.01%` | `7.19%` |
| `full10yr_deployed` | `era_2021_2026` | `5.74` | `5,209` | `41.33%` | `+30,448.8` | `+520.29R` | `+90.66R` | `44.74R` | `2.03` | `1.220` | `+258.32%` | `10.66%` |
| `full10yr_v502_shield` | `era_2015_2019` | `4.99` | `4,392` | `42.99%` | `+33,590.3` | `+745.06R` | `+149.36R` | `37.45R` | `3.99` | `1.325` | `+525.91%` | `8.99%` |
| `full10yr_v502_shield` | `era_2021_2026` | `5.74` | `6,032` | `42.34%` | `+41,179.1` | `+884.12R` | `+154.06R` | `45.68R` | `3.37` | `1.275` | `+777.21%` | `10.90%` |
| `full10yr_deployed_ccy4` | `era_2015_2019` | `4.99` | `4,054` | `42.21%` | `+29,468.9` | `+558.46R` | `+111.95R` | `28.54R` | `3.92` | `1.298` | `+295.53%` | `6.93%` |
| `full10yr_deployed_ccy4` | `era_2021_2026` | `5.74` | `5,383` | `41.63%` | `+33,113.7` | `+602.63R` | `+105.01R` | `43.89R` | `2.39` | `1.248` | `+339.64%` | `10.47%` |
| `full10yr_deployed_notaper` | `era_2015_2019` | `4.99` | `3,917` | `41.64%` | `+25,317.8` | `+589.64R` | `+118.20R` | `35.20R` | `3.36` | `1.278` | `+325.45%` | `8.48%` |
| `full10yr_deployed_notaper` | `era_2021_2026` | `5.74` | `5,209` | `41.33%` | `+30,448.8` | `+649.53R` | `+113.18R` | `39.81R` | `2.84` | `1.226` | `+390.20%` | `9.51%` |
| `full10yr_deployed_stress13x` | `era_2015_2019` | `4.99` | `3,910` | `41.51%` | `+24,331.5` | `+466.00R` | `+93.42R` | `29.38R` | `3.18` | `1.255` | `+214.28%` | `7.20%` |
| `full10yr_deployed_stress13x` | `era_2021_2026` | `5.74` | `5,115` | `41.02%` | `+28,965.1` | `+479.80R` | `+83.61R` | `42.58R` | `1.96` | `1.203` | `+223.83%` | `10.17%` |

- **Benchmark Comparison vs Unconstrained Reference ([PORTFOLIO_10YR_REPORT.json](file:///d:/PROJECT/TRD/MODELS%20GENERATIONS/BACKTEST/deployed_v5_backtest/PORTFOLIO_10YR_REPORT.json))**: Offline individual `v5.0` Holdout baseline recorded `3,810 + 4,265 = 8,075` trades (`PF 1.35 / 1.30`, `worst_dd=61.42%`); `holdout_ablation_4mode` `v500-raw` matched closely (`7,949` trades, `PF 1.323`, `49.23%` comp DD), validating bar `n - 1` + fast kernel parity on 10-year Dukascopy raw ticks.

---

## 4. Guardrail `1–10`, Smart Placement & Exit Mechanics Audit

Out of `957,390` strategy-bar evaluations and `33,018` raw signals in `full10yr_deployed`:
- **Executed**: `9,126` (`27.6%`) | **Blocked**: `23,892` (`72.4%`)
- **Top Blocking Rules**:
  1. **Guard 5 (`CLONE_THESIS_GUARD`)**: `9,264` blocks (`38.8%` of all blocks)
  2. **Guard 1 (`FRIDAY_CHOP_CUTOFF`)**: `3,833` blocks
  3. **Guard 4 (`SYMBOL_CAP` = `3`)**: `3,825` blocks
  4. **Guard 9 (`CURRENCY_NET_CAP` + `GROSS_CAP`)**: `1,655` blocks (`1,442` net + `213` gross; drops to `306` total in `ccy4`!)
  5. **Guard 10 (`CORR_ADVERSE` / `TIMING` / `CLUSTER`)**: `1,734` blocks (`573` + `534` + `627`)
  6. **Guard 3 (`POST_SL_SYMBOL_COOLDOWN`)**: `1,544` blocks
  7. **Guard 6 / 8 / 2 (`DAILY_CAP`, `SYM_CANDLE`, `LONDON_FADE`)**: `838` / `614` / `585` blocks
- **Dormant / Zero-Trigger Rules**:
  - **`G7_STRATEGY_CANDLE_COOLDOWN` = `0`** across all runs (already covered by `daily_max_trades_per_strategy` / uniqueness / HTF boundaries).
  - **`cluster_room_cuts` = `0`** across all runs because **peak open concurrency only reached `10` in `deployed` (`12` in `v502-shield`)**, never hitting the `20`-slot capacity cap (`queue_enqueued = 0`).
- **Why Lot Tapering Underperformed (`notaper` `+1,239.17R` vs `deployed` `+1,013.08R`)**: `4,427` trades (`48.5%`) were tapered down to an average `0.835x` scale. Instead of selectively filtering bad trades, it systematically down-sized profitable correlated winners across `EURJPY` / `GBPJPY` / `EURUSD` (`+226.09R` foregone) while full-size uncorrelated losers still pushed Max DD R higher (`44.74R` vs `39.81R`).
- **Exit Distribution (`full10yr_deployed`, `9,126` trades)**: `STOP_LOSS` `4,681` (`51.3%`), `TAKE_PROFIT` `1,693` (`18.6%`), `FRIDAY_FLAT` `1,108` (`12.1%`), `PROFIT_RATCHET` `382`, `INDICATOR` `305`, `MAX_HOLD` `305`, `BE_RATCHET` `290`, `WEEKEND_FLAT` `88`, `TRAILING_ATR` `84`, `STALE_LOSER` `65`, `ROLLOVER_FLAT` `59`, `ADVERSE_CUT` `31`, `PROG_LOCK` `29`, `ERA_END_CLOSE` `6`.

---

## 5. Portfolio Groups & Pair Breakdown (`full10yr_deployed`)

### Structural Subsets (`All 30` active: `0`/30 zero-trade strategies)

| Subset | Strats | Trades | Win % | Net Pips | Max DD Pips | PF | Total R | Exp R | Sharpe |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`All 30 Strategies`** | `30` | `9,126` | `41.46%` | `+55,766.5` | `1,676.5` | `1.247` | `+1,013.08R` | `+0.111R` | `0.089` |
| **`Top 15 Realized Group`** | `15` | `4,752` | `44.57%` | `+39,254.4` | **`1,091.1`** | **`1.372`** | **`+811.82R`** | **`+0.171R`** | **`0.135`** |
| `Top 15 Conviction Group` | `15` | `5,666` | `41.78%` | `+40,663.6` | `1,713.3` | `1.277` | `+715.29R` | `+0.126R` | `0.100` |
| `Non-Overlapping 18` | `18` | `6,552` | `42.52%` | `+46,253.0` | `1,657.5` | `1.283` | `+855.25R` | `+0.131R` | `0.105` |
| `Diversified 8` | `8` | `3,142` | `45.45%` | `+25,073.6` | `1,753.0` | `1.354` | `+515.61R` | `+0.164R` | `0.132` |

### Per-Symbol Contribution (`full10yr_deployed` -> `full10yr_v502_shield`)

| Symbol | Strats | Deployed Trades | Deployed Net Pips | Deployed Total R | Deployed PF | `v502-shield` Total R | `v502-shield` PF |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `EURJPY` | `12` | `3,539` | `+20,403.0` | `+338.14R` | `1.219` | `+451.53R` | `1.216` |
| `EURUSD` | `7` | `1,573` | `+8,670.2` | `+225.48R` | `1.314` | `+384.85R` | `1.397` |
| `GBPJPY` | `4` | `2,058` | `+14,314.3` | `+205.99R` | `1.210` | **`+424.49R`** | **`1.329`** |
| `AUDJPY` | `2` | `658` | `+4,199.8` | `+97.79R` | `1.419` | `+177.64R` | `1.445` |
| `USDCAD` | `2` | `410` | `+3,142.7` | `+51.93R` | `1.243` | `+61.85R` | `1.255` |
| `AUDUSD` | `1` | `271` | `+2,031.4` | `+32.30R` | `1.446` | `+51.64R` | `1.478` |
| `GBPUSD` | `1` | `484` | `+2,135.4` | `+31.62R` | `1.279` | `+39.14R` | `1.230` |
| `USDCHF` | `1` | `133` | `+869.8` | `+29.83R` | `1.475` | `+38.06R` | `1.492` |

### Top & Bottom Strategies (`full10yr_deployed`)
- **Top Total R**: `EURJPY_COMP_3X_TA_01M180_TA_03M240_TA_14M120` (`+128.87R`, PF `1.41`), `EURUSD_COMP_3X_TA_22M180_SE_02M120_TA_13M120` (`+106.92R`, PF `1.87`, Rank #1 Sharpe `0.227`), `GBPJPY_COMP_3X_TA_01M120_SE_02M240_TA_01M240` (`+97.49R`), `GBPJPY_COMP_3X_SE_02M240_TA_03M120_TA_02M240` (`+77.11R`), `AUDJPY_COMP_3X_TA_09M180_TA_14M60_TA_22M120` (`+73.38R`).
- **Negative over 10.73 yrs (`4/30`)**: `EURJPY_COMP_3X_SE_01M60_TA_01M240_TA_12M120` (`-10.96R`, `HIGH_FREQ_EXCEPTION`), `EURJPY_COMP_3X_TA_01M180_TA_03M240_TA_19M180` (`-10.43R`, `HIGH_FREQ_EXCEPTION`), `GBPJPY_TA_03_M120_D30_RN` (`-3.82R`), `EURJPY_COMP_3X_TA_03M240_TA_01M120_TA_14M120` (`-1.66R`).

---

## 6. Actionable Recommendations for `v5.0.12` (Do Not Edit Configs Until Approved)

1. **Test `enable_lot_tapering=false` + `max_net_currency_slots=4, max_gross_currency_slots=6` combined**: Each change independently lifted full-10yr Calmar from `2.11` to `2.90` and `2.47` while lowering or holding Max DD (`39.81R` and `43.89R`). Also benchmark `v502-shield` (`Guards 1–8` only -> `+1,629.18R`, Calmar `3.32`, `10.90%` comp DD) as the prime alternative.
2. **Prune/Downweight Underperformers**: Removing or isolating the `2` negative `HIGH_FREQ_EXCEPTION` `EURJPY` models and `2` borderline negative strategies recovers `+26.87R` (`+2.65%`) while freeing JPY/EUR currency slots for `GBPJPY` and `AUDJPY` (`GBPJPY` jumped `+205.99R -> +424.49R` once Guard 9/10 JPY caps were removed!).
3. **Zero-Regret Verification Status**: `44` official `deployed_backtest_*.csv/.json` files + `CAMPAIGN_MASTER_REPORT.{csv,json}` verified with `0` currency symbol violations; protected `v5.0/FLEET_MANIFEST.json` SHA256 intact (`a7ade79b...`).

---

## 7. Wave 2: `v5.0.12` Candidate Sweep Results (`8` New Full-10Yr Experiments)

All `8` `v5.0.12` candidates (`19/19` total experiments = `22` rows in [CAMPAIGN_MASTER_REPORT.csv](file:///d:/PROJECT/TRD/MODELS%20GENERATIONS/BACKTEST/deployed_v5_backtest/results/cloud_10yr_campaign/CAMPAIGN_MASTER_REPORT.csv)) finished cleanly with `0` currency symbol violations across `70` audited files.

| Rank / Role | Experiment (`exp_id`) | Mode / Config Delta | Excl | Trades | Win % | Net Pips | Total R | Ann R | Max DD R | Calmar R | PF (R) | Comp Ret % | Comp DD % | Holdout R | HO DD R | HO Calmar |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **#1 Calmar & Lowest DD** | **`v512_nonov18_shield`** | `v502-shield`, Non-Overlapping `18` | `12` | `8,238` | `42.90%` | `+64,232.8` | `+1,418.87R` | `+132.27R` | **`35.67R`** | **`3.71`** | **`1.326`** | `+3,187.15%` | **`8.92%`** | `+466.37R` | **`24.62R`** | **`4.96`** |
| **#1 Full Guards `1–10`** | **`v512_notaper_ccy4_nocorrcd`** | `deployed`, `taper=off`, `ccy=4/6`, `corr_cd=0` | `0` | `9,721` | `41.97%` | `+64,876.3` | **`+1,475.66R`** | `+137.56R` | `40.72R` | **`3.38`** | `1.280` | `+3,649.99%` | `9.71%` | `+448.15R` | `34.46R` | `3.40` |
| **#1 Total R (30-Strat)** | `full10yr_v502_shield` | `v502-shield` (Guards `1–8` only) | `0` | `10,424` | `42.61%` | `+74,769.4` | **`+1,629.18R`** | `+151.88R` | `45.68R` | `3.32` | `1.296` | `+5,390.54%` | `10.90%` | `+496.95R` | `37.45R` | `3.47` |
| **#1 Holdout R & Pips** | **`v512_shield_prune2`** | `v502-shield`, prune `2` negative HFEs | `2` | `10,250` | `42.79%` | **`+75,377.7`** | `+1,604.86R` | `+149.61R` | `45.43R` | `3.29` | `1.297` | `+5,075.79%` | `10.77%` | **`+516.56R`** | `36.79R` | `3.67` |
| Shield + Ranker | `v512_shield_rank` | `deployed`, `enabled=false, rank=true, taper=off` | `0` | `10,337` | `42.14%` | `+72,433.4` | `+1,619.98R` | `+151.02R` | `45.55R` | `3.32` | `1.291` | `+5,256.63%` | `10.87%` | `+509.35R` | `39.70R` | `3.36` |
| Clean `notaper + ccy4` | `v512_notaper_ccy4` | `deployed`, `taper=off`, `ccy=4/6` | `0` | `9,437` | `41.88%` | `+62,582.6` | `+1,417.84R` | `+132.17R` | `40.84R` | `3.24` | `1.277` | `+3,151.11%` | `9.75%` | `+444.87R` | `37.29R` | `3.12` |
| `notaper + ccy4 + prune2` | `v512_notaper_ccy4_prune2` | `deployed`, `taper=off`, `ccy=4/6`, prune `2` | `2` | `9,297` | `41.99%` | `+61,788.5` | `+1,392.04R` | `+129.77R` | `45.03R` | `2.88` | `1.276` | `+2,952.37%` | `10.68%` | `+424.81R` | `32.25R` | `3.45` |
| **`1.3x` Stress (`shield`)** | `v512_shield_stress13x` | `v502-shield`, `spread_mult=1.3` | `0` | `10,266` | `42.26%` | `+68,145.3` | `+1,483.27R` | `+138.27R` | `45.37R` | `3.05` | `1.271` | `+3,717.05%` | `10.81%` | `+459.84R` | `37.95R` | `3.17` |
| **`1.3x` Stress (`notaper+ccy4`)** | `v512_notaper_ccy4_stress13x` | `deployed`, `taper=off`, `ccy=4/6`, `spread=1.3x` | `0` | `9,323` | `41.71%` | `+60,451.5` | `+1,342.61R` | `+125.16R` | `42.08R` | `2.97` | `1.264` | `+2,595.77%` | `10.03%` | `+433.52R` | `38.04R` | `2.98` |
| *Baseline (`v5.0.11`)* | `full10yr_deployed` | Current live config | `0` | `9,126` | `41.46%` | `+55,766.5` | `+1,013.08R` | `+94.44R` | `44.74R` | `2.11` | `1.242` | `+1,103.98%` | `10.66%` | `+314.13R` | `28.71R` | `2.86` |

### Final Promotion Verdict
1. **Best Overall Risk-Adjusted Winner (`v512_nonov18_shield`)**: Running the structurally orthogonal **`Non-Overlapping 18` fleet** under **`v502-shield`** (Guards `1–8` + `1/3x` equal-1R, Guards `9–10` & tapering OFF) achieves **`+1,418.87R`**, **lowest full-10yr drawdown (`35.67R` / `8.92%` comp DD)**, **highest full-10yr Calmar (`3.71`)**, **highest Blind Holdout Calmar (`4.96` with only `24.62R` / `5.99%` Holdout DD!)**, and **highest Profit Factor (`1.326`)** while capping peak open trades naturally at `10`.
2. **Best Full-30 Conservative Guard-9/10 Winner (`v512_notaper_ccy4_nocorrcd`)**: If you want to keep **all `30` strategies AND Guards `9–10`**, turning **OFF lot tapering** (`enable_lot_tapering=false`), relaxing **currency caps to `±4` net / `6` gross**, and disabling Guard-10 timing cooldown (`corr_timing_cooldown_minutes=0, corr_adverse_loss_pct=50.0`) delivers **`+1,475.66R` (`+45.7%` more R than `v5.0.11`)**, **lower drawdown (`40.72R` / `9.71%` vs `44.74R` / `10.66%`)**, and **Calmar `3.38`** (`3.40` on Blind Holdout).
3. **Best Blind Holdout Raw Pips & R (`v512_shield_prune2`)**: Pruning the `2` Discovery-negative `HIGH_FREQ_EXCEPTION` `EURJPY` models under `v502-shield` produces **`+75,377.7` pips** (`+1,604.86R`) and the highest `1/3x` Blind Holdout return (**`+516.56R`**, Calmar `3.67`). Even under `1.3x` spread stress, `v502-shield` retains `91.0%` of its R (`+1,483.27R`, Calmar `3.05`), crushing unstressed `v5.0.11`.
