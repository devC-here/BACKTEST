# v5.1 Fresh Forward Out-of-Sample Report (`backtest-2`: Oct 4 – Dec 11, 2026)

> [!NOTE]
> Strictly causal raw-tick simulation (`tick_engine.core.engine.run_matching_loop`, `enforce_subsequent_tick=True`) across **10 unseen weeks (`2026-10-04` to `2026-12-11`, `devchaudharyyy2/trd-backtest-2`)** with causal historical warmup prepended strictly prior to Week 1 (`12` weeks for Stocks, `4` for Metals/Indices, `2` for FX). All metrics are strictly in **Pips, R-Multiples, Lots, and Percentage Returns** (ZERO currency symbols).

## 1. Executive Forward OOS Summary

- **Default Non-Overlapping Fleet (`v51_nonov_shield24_ccy4`, `div = 3.0` / `0.25%/R`)**: `320` trades | `Win % 37.19%` | `-944.1` pips | **`-14.18R`** (`-76.10R/yr` annualized) | Max DD `33.61R` (`8.18%` comp DD) | **PF `0.917`** | Fixed Ret **`-3.54%`** | Comp Ret **`-3.63%`**.
- **`1.30x` Spread + Slippage Stress (`v51_nonov_shield24_stress13x`)**: `314` trades | **`-19.20R`** | Max DD `41.31R` (`9.92%` comp DD) | PF `0.888` | Comp Ret `-4.83%`.
- **Unified All-83 Dashboard Mode (`v51_all_shield24_ccy4`)**: `343` trades | **`-20.34R`** | Max DD `35.82R` (`8.68%` comp DD) | PF `0.887` | Comp Ret `-5.10%`.
- **Local `Deriv-Demo` MT5 `13`-Symbol Subset (`deriv_13sym_shield24_ccy4`)**: `320` trades | **`-14.18R`** | Max DD `33.61R` (`8.18%` comp DD) | PF `0.917` | Comp Ret `-3.63%`.
- **Standalone `83`-Strategy Breadth**: `52/52` active (`0` zero-trade) | **`23` positive (`1.0x`)** | `23` positive (`1.30x` stress).

## 2. Portfolio Configuration Comparison (`backtest-2`: 10 Weeks)

| Config (`exp_id`) | Pass | Active Strats | Syms | Trades | Win % | Net Pips | Total R | Ann R | Max DD R | Calmar R | PF (R) | Fixed Ret % | Comp Ret % | Comp DD % | Peak Open |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v51_nonov_shield24_ccy4` | `1x` | 38 | 13 | 320 | 37.19% | -944.1 | -14.18R | -76.10R | 33.61R | -2.26 | 0.917 | -3.54% | -3.63% | 8.18% | 14 |
| `v51_nonov_shield24_stress13x` | `stress_1.3x` | 38 | 13 | 314 | 35.99% | -1,143.5 | -19.20R | -103.08R | 41.31R | -2.49 | 0.888 | -4.80% | -4.83% | 9.92% | 14 |
| `v51_all_shield24_ccy4` | `1x` | 51 | 13 | 343 | 36.73% | -576.7 | -20.34R | -109.17R | 35.82R | -3.05 | 0.887 | -5.08% | -5.10% | 8.68% | 14 |
| `v51_all_shield24_stress13x` | `stress_1.3x` | 51 | 13 | 340 | 35.00% | -980.0 | -30.39R | -163.11R | 46.27R | -3.53 | 0.837 | -7.60% | -7.45% | 11.03% | 14 |
| `v51_nonov_shield20` | `1x` | 39 | 13 | 305 | 38.69% | -14.1 | -5.48R | -29.41R | 26.73R | -1.10 | 0.966 | -1.37% | -1.50% | 6.52% | 13 |
| `v51_shield8` | `1x` | 38 | 13 | 323 | 37.15% | -1,461.7 | -15.93R | -85.51R | 35.36R | -2.42 | 0.908 | -3.98% | -4.05% | 8.58% | 14 |
| `deriv_13sym_shield24_ccy4` | `1x` | 38 | 13 | 320 | 37.19% | -944.1 | -14.18R | -76.10R | 33.61R | -2.26 | 0.917 | -3.54% | -3.63% | 8.18% | 14 |
| `fx_only_nonov_shield20` | `1x` | 25 | 8 | 229 | 40.61% | -2.9 | +4.08R | +21.91R | 16.52R | 1.33 | 1.033 | +1.02% | +0.91% | 4.07% | 9 |
| `non_fx_only_shield12` | `1x` | 14 | 5 | 80 | 32.50% | -981.5 | -10.92R | -58.66R | 13.62R | -4.31 | 0.729 | -2.73% | -2.72% | 3.37% | 6 |
| `indices_only_nonov_shield8_1x` | `1x` | 11 | 4 | 61 | 31.15% | -1,696.8 | -9.55R | -51.32R | 12.77R | -4.02 | 0.666 | -2.39% | -2.38% | 3.16% | 4 |
| `stocks_only_nonov_shield8_1x` | `1x` | 0 | 0 | 0 | 0.00% | +0.0 | +0.00R | +0.00R | 0.00R | 0.00 | 0.000 | +0.00% | +0.00% | 0.00% | 0 |
| `v51_strict_only_shield20` | `1x` | 18 | 10 | 181 | 39.23% | +495.8 | -7.59R | -40.73R | 21.57R | -1.89 | 0.920 | -1.90% | -1.96% | 5.28% | 8 |
| `v51_all_raw` | `1x` | 52 | 13 | 584 | 35.62% | -3,802.9 | -72.43R | -388.80R | 91.11R | -4.27 | 0.771 | -18.11% | -16.76% | 20.53% | 24 |

## 3. Week-by-Week Breakdown (`v51_nonov_shield24_ccy4`, `div = 3.0`)

| Week | Trades | Win % | Net Pips | Total R | Max DD R | PF (R) | Fixed Ret % | Comp Ret % | Comp DD % |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| W01 | 25 | 56.00% | +925.5 | +5.74R | 3.41R | 1.754 | +1.43% | +1.44% | 0.85% |
| W02 | 40 | 32.50% | -943.6 | -5.34R | 7.57R | 0.759 | -1.33% | -1.34% | 1.89% |
| W03 | 36 | 38.89% | +1,900.4 | -3.35R | 9.79R | 0.814 | -0.84% | -0.85% | 2.43% |
| W04 | 33 | 27.27% | -1,299.4 | -7.97R | 13.32R | 0.606 | -1.99% | -1.99% | 3.28% |
| W05 | 36 | 41.67% | +2,782.7 | +11.64R | 9.11R | 1.677 | +2.91% | +2.93% | 2.25% |
| W06 | 20 | 30.00% | +250.0 | -2.30R | 11.35R | 0.836 | -0.58% | -0.59% | 2.80% |
| W07 | 23 | 39.13% | -118.5 | -2.21R | 7.62R | 0.836 | -0.55% | -0.56% | 1.89% |
| W08 | 34 | 32.35% | -3,397.0 | -9.71R | 17.34R | 0.547 | -2.43% | -2.41% | 4.25% |
| W09 | 34 | 41.18% | -2,118.5 | -0.16R | 7.53R | 0.990 | -0.04% | -0.05% | 1.87% |
| W10 | 39 | 35.90% | +1,074.3 | -0.52R | 14.05R | 0.976 | -0.13% | -0.15% | 3.46% |

## 4. Per-Asset-Class & Per-Symbol Contribution (`v51_nonov_shield24_ccy4`)

| Asset Class | Active Strats | Trades | Win % | Net Pips | Total R | Max DD R | PF (R) | Share of R |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `forex` | 24 | 241 | 38.59% | -453.3 | -4.56R | 24.05R | 0.966 | 32.19% |
| `index` | 11 | 61 | 31.15% | -1,696.8 | -9.55R | 12.77R | 0.666 | 67.37% |
| `metal` | 3 | 18 | 38.89% | +1,206.0 | -0.06R | 4.04R | 0.994 | 0.44% |

| Symbol | Asset Class | Active Strats | Trades | Win % | Net Pips | Total R | Max DD R | PF (R) | Share of R |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `EURUSD` | `forex` | 4 | 29 | 48.28% | +429.3 | +13.07R | 6.33R | 1.929 | -92.17% |
| `GBPJPY` | `forex` | 4 | 60 | 45.00% | +360.6 | +6.12R | 8.00R | 1.220 | -43.18% |
| `GBPUSD` | `forex` | 2 | 15 | 60.00% | +160.1 | +5.89R | 2.89R | 2.238 | -41.57% |
| `AUDUSD` | `forex` | 1 | 5 | 80.00% | +72.0 | +2.13R | 0.11R | 21.149 | -15.01% |
| `FRXEUR` | `index` | 1 | 2 | 50.00% | +1,389.7 | +1.43R | 1.02R | 2.405 | -10.07% |
| `XAUUSD` | `metal` | 3 | 18 | 38.89% | +1,206.0 | -0.06R | 4.04R | 0.994 | 0.44% |
| `USDCAD` | `forex` | 2 | 17 | 29.41% | -104.9 | -0.07R | 7.79R | 0.994 | 0.51% |
| `UKXGBP` | `index` | 3 | 12 | 41.67% | +632.3 | -1.06R | 3.58R | 0.850 | 7.47% |
| `USDCHF` | `forex` | 3 | 15 | 33.33% | -119.8 | -2.93R | 5.70R | 0.671 | 20.66% |
| `SPXUSD` | `index` | 3 | 22 | 40.91% | -2,010.9 | -3.56R | 6.46R | 0.603 | 25.08% |
| `AUDJPY` | `forex` | 3 | 33 | 36.36% | -199.1 | -4.77R | 7.95R | 0.743 | 33.64% |
| `HKXHKD` | `index` | 4 | 25 | 16.00% | -1,708.0 | -6.36R | 6.71R | 0.448 | 44.88% |
| `EURJPY` | `forex` | 5 | 67 | 25.37% | -1,051.5 | -24.00R | 29.43R | 0.491 | 169.31% |

## 5. Lot-Divisor Scaling (`v51_nonov_shield24_ccy4`, 10 Weeks)

| Divisor | Risk / 1R % | Fixed Ret % | Fixed Max DD % | Comp Ret % | Comp Max DD % | Comp Calmar |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 3.0 | 0.250% | -3.54% | 8.40% | -3.63% | 8.18% | -2.20 |
| 2.0 | 0.375% | -5.32% | 12.60% | -5.50% | 12.10% | -2.16 |
| 1.5 | 0.500% | -7.09% | 16.80% | -7.40% | 15.91% | -2.13 |
| 1.0 | 0.750% | -10.63% | 25.21% | -11.29% | 23.19% | -2.04 |