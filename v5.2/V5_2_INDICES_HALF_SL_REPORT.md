# Wave 12 v5.2 Hybrid Fleet Tight-SL Indices Report

> [!NOTE]
> **Hybrid Architecture & Strict Quarantine**: `41` FX/Gold strategies remain untouched at `1.00x SL` while `19` Index strategies are swapped to tick-exact tight-SL variants (`0.50x/0.60x/0.70x SL`, untouched TP distance). Online `STATE_FEATURE_NAMES` and `PEER_SL_2` are recomputed AFTER hybrid fleet assembly with strict `is_holdout == 0` quarantine. All stacked bad-entry meta-models are trained strictly on `1x` Discovery of `IDX_SL_050_TRUE1R` (4 era-blocked purged CV folds, 7-day embargo, zero geometry features). Zero bare currency symbols and zero excluded-symbol tokens appear in exported files.

- **Deployment Gate (`v52_60_ger40cap1_shield24_ccy4`)**: `PASS_DEPLOY_GATE: W12_HYB_IDX_SL070_TRUE1R`
- **Dual-Era Gate Rule**: Candidate must beat W12_REF_ALL_100SL_BASE on Blind Holdout in BOTH 1x and stress13x on Calmar AND Sharpe (scale_1x_025pct, continuous_realized_r), improve Holdout Calmar in BOTH Era 1 (era_2015_2019) and Era 2 (era_2021_2026) on BOTH 1x and stress13x, AND achieve White's Reality Check p_WRC < 0.05 on BOTH 1x and stress13x across all 18 Wave 12 candidates.
- **Passes**: `1x, stress13x` | **Runtime**: `262.84s` | **Peak RAM**: `562.0 MB`
- **Artifacts**: [V52_INDICES_HALF_SL_REPORT.json](indices_half_sl/V52_INDICES_HALF_SL_REPORT.json) | [INDICES_HALF_SL_FORMULAS.json](indices_half_sl/INDICES_HALF_SL_FORMULAS.json)

## 1. Parity Audits (`IDX_SL_100_BASE`, `M10 v2`, `W11` Anchors)

- **`IDX_SL_100_BASE` vs `W12_REF_ALL_100SL_BASE` (`1x`)**: `passed=True dn=0 exact_zero=False max_abs_diff=4.986666670703244e-07`
- **`m10_v2_winner`**: `checked=True passed=True g1_dCal1x=0.0 g1_dR1x=0.0`
- **`w11_xc8_idx_winner`**: `checked=True passed=True g1_dCal1x=0.0 g1_dR1x=0.0`
- **`w11_comb_all60_winner`**: `checked=True passed=True g1_dCal1x=0.0 g1_dR1x=0.0`

## 2. Tick-Exact Tight-SL Index Audit vs MAE-Counterfactual (`1x` Blind Holdout, Raw 19 Strategies)

| Variant | Symbol | Trades (dN) | WR% | AvgWin / AvgLoss | ExpR | Total R | MaxStk | MaxDD R | TrdSh | MAE CF R (Stop%) | Tick-MAE dR |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `IDX_SL_050_TRUE1R` | `DJI30` | 412 (+0) | 39.6% | +2.38/-1.01 | +0.3318 | +136.7R | 10 | 21.2R | +0.1620 | +158.5R (53.4%) | -21.8R |
| `IDX_SL_050_TRUE1R` | `FRXEUR` | 61 (+0) | 29.5% | +4.39/-1.02 | +0.5730 | +35.0R | 7 | 7.2R | +0.2228 | +35.0R (70.5%) | -0.1R |
| `IDX_SL_050_TRUE1R` | `GER40` | 2027 (+2) | 32.6% | +2.60/-0.98 | +0.1878 | +380.7R | 27 | 58.4R | +0.0955 | +431.6R (61.0%) | -50.9R |
| `IDX_SL_050_TRUE1R` | `HKXHKD` | 517 (+2) | 31.7% | +3.32/-1.06 | +0.3284 | +169.8R | 15 | 24.7R | +0.1429 | +195.4R (63.5%) | -25.6R |
| `IDX_SL_050_TRUE1R` | `SPXUSD` | 379 (+0) | 36.7% | +2.40/-1.03 | +0.2290 | +86.8R | 16 | 29.1R | +0.1170 | +103.9R (55.4%) | -17.1R |
| `IDX_SL_050_TRUE1R` | `UKXGBP` | 394 (+1) | 24.4% | +3.43/-1.02 | +0.0644 | +25.4R | 23 | 40.6R | +0.0313 | +43.7R (71.5%) | -18.4R |
| `IDX_SL_050_TRUE1R` | `INDICES_6` | 3790 (+5) | 32.7% | +2.73/-1.00 | +0.2201 | +834.3R | 24 | 65.0R | +0.1077 | +968.1R (61.2%) | -133.8R |
| `IDX_SL_050_CAP2` | `DJI30` | 412 (+0) | 39.6% | +2.28/-0.95 | +0.3258 | +134.3R | 10 | 21.2R | +0.1689 | +158.5R (53.4%) | -24.3R |
| `IDX_SL_050_CAP2` | `FRXEUR` | 61 (+0) | 29.5% | +4.39/-1.02 | +0.5730 | +35.0R | 7 | 7.2R | +0.2228 | +35.0R (70.5%) | -0.1R |
| `IDX_SL_050_CAP2` | `GER40` | 2027 (+2) | 32.6% | +2.60/-0.98 | +0.1878 | +380.7R | 27 | 58.4R | +0.0955 | +431.6R (61.0%) | -50.9R |
| `IDX_SL_050_CAP2` | `HKXHKD` | 517 (+2) | 31.7% | +3.32/-1.06 | +0.3284 | +169.8R | 15 | 24.7R | +0.1429 | +195.4R (63.5%) | -25.6R |
| `IDX_SL_050_CAP2` | `SPXUSD` | 379 (+0) | 36.7% | +2.40/-1.02 | +0.2316 | +87.8R | 16 | 29.1R | +0.1188 | +103.9R (55.4%) | -16.1R |
| `IDX_SL_050_CAP2` | `UKXGBP` | 394 (+1) | 24.4% | +3.43/-1.02 | +0.0644 | +25.4R | 23 | 40.6R | +0.0313 | +43.7R (71.5%) | -18.4R |
| `IDX_SL_050_CAP2` | `INDICES_6` | 3790 (+5) | 32.7% | +2.72/-1.00 | +0.2197 | +832.8R | 24 | 63.8R | +0.1082 | +968.1R (61.2%) | -135.3R |
| `IDX_SL_060_TRUE1R` | `DJI30` | 412 (+0) | 45.6% | +2.00/-0.97 | +0.3852 | +158.7R | 10 | 17.1R | +0.2126 | +175.2R (46.1%) | -16.5R |
| `IDX_SL_060_TRUE1R` | `FRXEUR` | 61 (+0) | 31.1% | +3.63/-1.03 | +0.4234 | +25.8R | 5 | 6.6R | +0.1892 | +26.9R (68.8%) | -1.1R |
| `IDX_SL_060_TRUE1R` | `GER40` | 2027 (+2) | 35.8% | +2.15/-0.95 | +0.1555 | +315.2R | 27 | 46.3R | +0.0896 | +362.7R (56.6%) | -47.5R |
| `IDX_SL_060_TRUE1R` | `HKXHKD` | 517 (+2) | 35.2% | +2.73/-1.02 | +0.3000 | +155.1R | 15 | 22.6R | +0.1489 | +176.1R (52.0%) | -21.0R |
| `IDX_SL_060_TRUE1R` | `SPXUSD` | 379 (+0) | 39.6% | +2.03/-0.95 | +0.2284 | +86.6R | 12 | 27.0R | +0.1321 | +98.3R (40.4%) | -11.7R |
| `IDX_SL_060_TRUE1R` | `UKXGBP` | 394 (+1) | 29.9% | +2.80/-0.99 | +0.1465 | +57.7R | 17 | 25.0R | +0.0780 | +71.1R (61.6%) | -13.4R |
| `IDX_SL_060_TRUE1R` | `INDICES_6` | 3790 (+5) | 36.5% | +2.27/-0.97 | +0.2109 | +799.2R | 24 | 56.0R | +0.1166 | +910.2R (54.0%) | -111.1R |
| `IDX_SL_070_TRUE1R` | `DJI30` | 412 (+0) | 49.0% | +1.69/-0.93 | +0.3526 | +145.3R | 8 | 14.8R | +0.2193 | +157.6R (40.3%) | -12.3R |
| `IDX_SL_070_TRUE1R` | `FRXEUR` | 61 (+0) | 32.8% | +3.05/-1.00 | +0.3255 | +19.9R | 5 | 7.9R | +0.1638 | +20.2R (65.6%) | -0.3R |
| `IDX_SL_070_TRUE1R` | `GER40` | 2027 (+2) | 38.3% | +1.85/-0.92 | +0.1431 | +290.1R | 20 | 45.4R | +0.0908 | +321.9R (52.4%) | -31.8R |
| `IDX_SL_070_TRUE1R` | `HKXHKD` | 517 (+2) | 37.1% | +2.36/-0.94 | +0.2889 | +149.4R | 15 | 16.3R | +0.1617 | +161.5R (37.3%) | -12.1R |
| `IDX_SL_070_TRUE1R` | `SPXUSD` | 379 (+0) | 42.0% | +1.75/-0.87 | +0.2270 | +86.0R | 11 | 20.2R | +0.1482 | +93.8R (30.1%) | -7.8R |
| `IDX_SL_070_TRUE1R` | `UKXGBP` | 394 (+1) | 34.0% | +2.39/-0.95 | +0.1845 | +72.7R | 17 | 17.9R | +0.1075 | +83.8R (52.7%) | -11.1R |
| `IDX_SL_070_TRUE1R` | `INDICES_6` | 3790 (+5) | 39.2% | +1.95/-0.92 | +0.2014 | +763.3R | 22 | 47.1R | +0.1237 | +838.7R (47.0%) | -75.4R |

## 3. Joint White's Reality Check (`K=18` Wave 12 Hybrid Candidates vs `W12_REF_ALL_100SL_BASE`)

| Overlay | Pass | K | T (wk) | V_obs | Boot p95 | Best Candidate | Best Weekly dR | p_WRC |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- | :---: | :---: |
| `v52_60_ger40cap1_shield24_ccy4` | `1x` | 18 | 306 | +18.5269 | +10.0653 | `W12_STACK_SL050__PER_CLUSTER_XC8__VETO_15_RENORM` | +1.05911R | **0.0005** |
| `v52_60_ger40cap1_shield24_ccy4` | `stress13x` | 18 | 306 | +14.7328 | +9.9616 | `W12_STACK_SL050__PER_CLUSTER_XC8__VETO_15_RENORM` | +0.84222R | **0.0045** |
| `v52_60_nonov_shield24_ccy4` | `1x` | 18 | 306 | +21.1302 | +11.0904 | `W12_STACK_SL050__PER_CLUSTER_XC8__VETO_15_RENORM` | +1.20793R | **0.0005** |
| `v52_60_nonov_shield24_ccy4` | `stress13x` | 18 | 306 | +15.6822 | +10.6396 | `W12_STACK_SL050__PER_CLUSTER_XC8__VETO_15_RENORM` | +0.89649R | **0.0040** |

## 4. Blind Holdout Leaderboard — `v52_60_ger40cap1_shield24_ccy4` (`scale_1x_025pct`)

| Candidate ID | 1x HO R | 1x HO ExpR (dExpR) | 1x HO DD | 1x HO Cal | 1x HO Sh | 1x E1/E2 Cal | s13x HO R | s13x HO Cal | s13x HO Sh | s13x E1/E2 Cal | 1x dCal CI95 | dCal vs W11W | Gate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `W12_REF_ALL_100SL_BASE` | +1063.8R | +0.1566 (+0.0000) | 11.74% | 4.82 | 0.1119 | 4.62/8.25 | +937.9R | 4.08 | 0.0987 | 4.12/6.34 | [+0.00,+0.00] | -1.63 | `REFERENCE` |
| `W12_REF_M10_V2_WINNER` | +1117.7R | +0.1722 (+0.0156) | 11.30% | 5.33 | 0.1169 | 4.89/9.19 | +951.7R | 4.38 | 0.1012 | 4.15/6.95 | [+0.00,+0.00] | -1.13 | `REFERENCE` |
| `W12_REF_W11_XC8_IDX_WINNER` | +1131.3R | +0.1712 (+0.0146) | 9.47% | 6.45 | 0.1163 | 6.32/8.67 | +1000.4R | 5.36 | 0.1028 | 5.51/6.70 | [+0.00,+0.00] | +0.00 | `REFERENCE` |
| `W12_REF_W11_COMB_ALL60_WINNER` | +1207.7R | +0.1989 (+0.0423) | 11.54% | 5.75 | 0.1211 | 5.44/9.34 | +1040.5R | 4.65 | 0.1052 | 4.58/7.53 | [+0.00,+0.00] | -0.71 | `REFERENCE` |
| `W12_HYB_IDX_SL050_TRUE1R` | +1296.4R | +0.1834 (+0.0268) | 11.91% | 6.08 | 0.1077 | 5.67/10.85 | +1114.2R | 4.96 | 0.0928 | 4.74/8.33 | [-11.07,+15.21] | -0.38 | `FAIL_DEPLOY_GATE` |
| `W12_HYB_IDX_SL050_CAP2` | +1296.2R | +0.1834 (+0.0268) | 11.63% | 6.22 | 0.1082 | 5.80/10.85 | +1114.9R | 5.09 | 0.0933 | 4.86/8.33 | [-10.51,+15.77] | -0.23 | `FAIL_DEPLOY_GATE` |
| `W12_HYB_IDX_SL050_075R` | +1148.8R | +0.1625 (+0.0059) | 11.18% | 5.56 | 0.1086 | 5.17/9.38 | +991.5R | 4.66 | 0.0940 | 4.47/7.19 | [-9.67,+12.19] | -0.89 | `FAIL_DEPLOY_GATE` |
| `W12_HYB_IDX_SL050_SAMELOT` | +1001.1R | +0.1416 (-0.0150) | 10.60% | 4.96 | 0.1066 | 4.57/7.98 | +868.9R | 4.26 | 0.0926 | 4.11/6.10 | [-10.61,+7.00] | -1.50 | `FAIL_DEPLOY_GATE` |
| `W12_HYB_IDX_SL060_TRUE1R` | +1277.3R | +0.1824 (+0.0258) | 13.44% | 5.30 | 0.1138 | 4.82/10.97 | +1098.3R | 4.42 | 0.0980 | 4.17/8.30 | [-9.00,+16.33] | -1.16 | `FAIL_DEPLOY_GATE` |
| `W12_HYB_IDX_SL070_TRUE1R` | +1239.5R | +0.1787 (+0.0221) | 13.26% | 5.17 | 0.1169 | 4.93/10.05 | +1090.6R | 4.72 | 0.1031 | 4.70/7.76 | [-8.26,+15.43] | -1.28 | `PASS_DEPLOY_GATE` |
| `W12_STACK_SL050__RWLOG_C7_IDX__VETO_15_RENORM` | +1234.0R | +0.1842 (+0.0276) | 11.30% | 5.99 | 0.1015 | 5.95/8.03 | +1039.7R | 4.24 | 0.0880 | 4.15/4.49 | [-22.24,+9.89] | -0.46 | `FAIL_DEPLOY_GATE` |
| `W12_STACK_SL050__RWLOG_C7_IDX__VETO_15_UNSCALED` | +1154.7R | +0.1724 (+0.0158) | 10.95% | 5.70 | 0.1033 | 5.61/8.43 | +977.2R | 4.15 | 0.0897 | 4.06/4.55 | [-19.59,+8.17] | -0.76 | `FAIL_DEPLOY_GATE` |
| `W12_STACK_SL050__RWLOG_XC8_IDX__VETO_15_RENORM` | +1300.1R | +0.1895 (+0.0329) | 12.31% | 5.88 | 0.1030 | 6.03/9.71 | +1105.6R | 4.80 | 0.0879 | 5.08/6.62 | [-16.14,+13.37] | -0.57 | `FAIL_DEPLOY_GATE` |
| `W12_STACK_SL050__RWLOG_XC8_IDX__VETO_15_UNSCALED` | +1211.0R | +0.1765 (+0.0199) | 11.81% | 5.61 | 0.1047 | 5.68/9.03 | +1033.3R | 4.65 | 0.0896 | 4.88/6.52 | [-14.06,+11.49] | -0.84 | `FAIL_DEPLOY_GATE` |
| `W12_STACK_SL050__RWLOG_COMB_IDX__VETO_15_RENORM` | +1223.7R | +0.1806 (+0.0239) | 15.51% | 4.31 | 0.0992 | 4.20/8.31 | +968.5R | 3.21 | 0.0809 | 3.14/4.80 | [-21.89,+9.99] | -2.14 | `FAIL_DEPLOY_GATE` |
| `W12_STACK_SL050__RWLOG_COMB_IDX__VETO_15_UNSCALED` | +1145.9R | +0.1691 (+0.0125) | 14.56% | 4.24 | 0.1011 | 4.10/8.78 | +916.8R | 3.23 | 0.0831 | 3.16/4.86 | [-20.41,+8.32] | -2.21 | `FAIL_DEPLOY_GATE` |
| `W12_STACK_SL050__RWLOG_COMB_ALL60__VETO_15_RENORM` | +1202.3R | +0.1961 (+0.0395) | 15.91% | 4.10 | 0.0992 | 3.90/6.68 | +1056.5R | 3.36 | 0.0947 | 3.31/3.82 | [-26.65,+9.25] | -2.35 | `FAIL_DEPLOY_GATE` |
| `W12_STACK_SL050__RWLOG_COMB_ALL60__VETO_15_UNSCALED` | +1021.9R | +0.1667 (+0.0101) | 13.67% | 3.92 | 0.0992 | 3.73/6.39 | +898.0R | 3.22 | 0.0947 | 3.17/3.67 | [-26.65,+9.25] | -2.54 | `FAIL_DEPLOY_GATE` |
| `W12_STACK_SL050__PER_CLUSTER_XC8__VETO_15_RENORM` | +1387.9R | +0.2120 (+0.0554) | 13.25% | 5.94 | 0.1061 | 5.61/12.10 | +1195.7R | 4.86 | 0.0917 | 4.69/7.99 | [-17.05,+14.43] | -0.51 | `FAIL_DEPLOY_GATE` |
| `W12_STACK_SL050__PER_CLUSTER_XC8__VETO_15_UNSCALED` | +1179.8R | +0.1802 (+0.0236) | 11.35% | 5.65 | 0.1061 | 5.35/11.51 | +1016.3R | 4.66 | 0.0917 | 4.50/7.68 | [-17.06,+14.43] | -0.81 | `FAIL_DEPLOY_GATE` |
| `W12_STACK_SL050_075R__RWLOG_XC8_IDX__VETO_15_UNSCALED` | +1084.7R | +0.1581 (+0.0015) | 11.11% | 5.21 | 0.1061 | 5.17/8.07 | +930.9R | 4.41 | 0.0912 | 4.57/6.06 | [-12.04,+8.83] | -1.25 | `FAIL_DEPLOY_GATE` |
| `W12_STACK_SL050_075R__PER_CLUSTER_XC8__VETO_15_UNSCALED` | +1053.4R | +0.1609 (+0.0043) | 10.65% | 5.24 | 0.1076 | 4.83/10.33 | +913.9R | 4.42 | 0.0935 | 4.19/7.61 | [-15.16,+13.13] | -1.21 | `FAIL_DEPLOY_GATE` |

## 5. Blind Holdout Leaderboard — `v52_60_nonov_shield24_ccy4` (`scale_1x_025pct`)

| Candidate ID | 1x HO R | 1x HO ExpR (dExpR) | 1x HO DD | 1x HO Cal | 1x HO Sh | 1x E1/E2 Cal | s13x HO R | s13x HO Cal | s13x HO Sh | s13x E1/E2 Cal | 1x dCal CI95 | dCal vs W11W | Gate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `W12_REF_ALL_100SL_BASE` | +1057.5R | +0.1489 (+0.0000) | 12.86% | 4.37 | 0.1072 | 4.20/8.13 | +941.5R | 3.97 | 0.0954 | 4.10/6.18 | [+0.00,+0.00] | -0.62 | `REFERENCE` |
| `W12_REF_M10_V2_WINNER` | +1127.1R | +0.1664 (+0.0175) | 11.25% | 5.41 | 0.1133 | 5.00/9.22 | +975.5R | 4.55 | 0.0996 | 4.37/7.06 | [+0.00,+0.00] | +0.42 | `REFERENCE` |
| `W12_REF_W11_XC8_IDX_WINNER` | +1114.0R | +0.1613 (+0.0124) | 12.01% | 4.99 | 0.1100 | 4.79/8.69 | +981.7R | 4.37 | 0.0970 | 4.48/6.58 | [+0.00,+0.00] | +0.00 | `REFERENCE` |
| `W12_REF_W11_COMB_ALL60_WINNER` | +1221.5R | +0.1925 (+0.0436) | 11.87% | 5.66 | 0.1178 | 5.40/9.41 | +1052.5R | 4.61 | 0.1024 | 4.57/7.56 | [+0.00,+0.00] | +0.68 | `REFERENCE` |
| `W12_HYB_IDX_SL050_TRUE1R` | +1347.5R | +0.1818 (+0.0329) | 10.23% | 7.44 | 0.1063 | 7.26/9.92 | +1149.0R | 6.15 | 0.0909 | 6.15/6.58 | [-14.69,+15.48] | +2.45 | `FAIL_DEPLOY_GATE` |
| `W12_HYB_IDX_SL050_CAP2` | +1345.7R | +0.1816 (+0.0326) | 10.05% | 7.56 | 0.1066 | 7.37/9.92 | +1147.7R | 6.22 | 0.0912 | 6.22/6.58 | [-14.48,+15.53] | +2.57 | `FAIL_DEPLOY_GATE` |
| `W12_HYB_IDX_SL050_075R` | +1187.1R | +0.1602 (+0.0112) | 9.95% | 6.52 | 0.1074 | 6.28/9.37 | +1017.6R | 5.51 | 0.0923 | 5.50/6.77 | [-12.04,+12.68] | +1.53 | `FAIL_DEPLOY_GATE` |
| `W12_HYB_IDX_SL050_SAMELOT` | +1026.6R | +0.1385 (-0.0104) | 9.86% | 5.50 | 0.1055 | 5.21/7.98 | +886.3R | 4.76 | 0.0912 | 4.74/6.04 | [-10.45,+8.39] | +0.51 | `FAIL_DEPLOY_GATE` |
| `W12_HYB_IDX_SL060_TRUE1R` | +1308.2R | +0.1782 (+0.0293) | 9.80% | 7.49 | 0.1115 | 7.07/10.09 | +1120.6R | 6.41 | 0.0957 | 6.39/6.48 | [-11.64,+14.29] | +2.50 | `PASS_DEPLOY_GATE` |
| `W12_HYB_IDX_SL070_TRUE1R` | +1241.3R | +0.1710 (+0.0221) | 11.12% | 6.17 | 0.1125 | 6.05/9.74 | +1073.3R | 5.36 | 0.0975 | 5.56/6.09 | [-7.83,+15.02] | +1.19 | `FAIL_DEPLOY_GATE` |
| `W12_STACK_SL050__RWLOG_C7_IDX__VETO_15_RENORM` | +1277.8R | +0.1821 (+0.0332) | 10.31% | 6.86 | 0.0993 | 6.88/7.41 | +1055.4R | 4.25 | 0.0845 | 4.74/4.29 | [-22.01,+10.10] | +1.87 | `FAIL_DEPLOY_GATE` |
| `W12_STACK_SL050__RWLOG_C7_IDX__VETO_15_UNSCALED` | +1192.0R | +0.1699 (+0.0209) | 10.10% | 6.42 | 0.1013 | 6.38/7.75 | +990.6R | 4.34 | 0.0864 | 4.58/4.38 | [-19.99,+8.80] | +1.44 | `FAIL_DEPLOY_GATE` |
| `W12_STACK_SL050__RWLOG_XC8_IDX__VETO_15_RENORM` | +1339.4R | +0.1866 (+0.0377) | 11.16% | 6.73 | 0.1005 | 7.04/8.41 | +1125.8R | 5.56 | 0.0848 | 6.00/5.36 | [-18.47,+12.54] | +1.75 | `FAIL_DEPLOY_GATE` |
| `W12_STACK_SL050__RWLOG_XC8_IDX__VETO_15_UNSCALED` | +1244.4R | +0.1734 (+0.0244) | 10.83% | 6.33 | 0.1024 | 6.53/8.64 | +1050.5R | 5.29 | 0.0867 | 5.67/5.43 | [-16.65,+11.26] | +1.34 | `FAIL_DEPLOY_GATE` |
| `W12_STACK_SL050__RWLOG_COMB_IDX__VETO_15_RENORM` | +1284.8R | +0.1813 (+0.0324) | 14.76% | 4.82 | 0.0985 | 4.71/8.27 | +1004.3R | 3.42 | 0.0793 | 3.41/4.66 | [-20.18,+10.48] | -0.16 | `FAIL_DEPLOY_GATE` |
| `W12_STACK_SL050__RWLOG_COMB_IDX__VETO_15_UNSCALED` | +1197.9R | +0.1691 (+0.0201) | 13.91% | 4.69 | 0.1004 | 4.55/8.70 | +947.1R | 3.42 | 0.0815 | 3.41/4.73 | [-17.79,+9.92] | -0.29 | `FAIL_DEPLOY_GATE` |
| `W12_STACK_SL050__RWLOG_COMB_ALL60__VETO_15_RENORM` | +1221.3R | +0.1882 (+0.0392) | 14.59% | 4.55 | 0.0948 | 4.39/6.21 | +1038.1R | 3.56 | 0.0874 | 3.53/3.70 | [-29.25,+7.93] | -0.43 | `FAIL_DEPLOY_GATE` |
| `W12_STACK_SL050__RWLOG_COMB_ALL60__VETO_15_UNSCALED` | +1038.1R | +0.1599 (+0.0110) | 12.52% | 4.35 | 0.0948 | 4.20/5.94 | +882.4R | 3.42 | 0.0874 | 3.40/3.55 | [-29.25,+7.93] | -0.64 | `FAIL_DEPLOY_GATE` |
| `W12_STACK_SL050__PER_CLUSTER_XC8__VETO_15_RENORM` | +1427.2R | +0.2079 (+0.0589) | 12.12% | 6.73 | 0.1036 | 6.50/9.21 | +1215.8R | 5.55 | 0.0886 | 5.48/6.51 | [-18.16,+13.27] | +1.75 | `FAIL_DEPLOY_GATE` |
| `W12_STACK_SL050__PER_CLUSTER_XC8__VETO_15_UNSCALED` | +1213.1R | +0.1767 (+0.0278) | 10.36% | 6.40 | 0.1036 | 6.19/8.75 | +1033.5R | 5.33 | 0.0886 | 5.26/6.24 | [-18.16,+13.27] | +1.42 | `FAIL_DEPLOY_GATE` |
| `W12_STACK_SL050_075R__RWLOG_XC8_IDX__VETO_15_UNSCALED` | +1109.7R | +0.1546 (+0.0057) | 10.41% | 5.72 | 0.1040 | 5.77/8.15 | +943.8R | 4.88 | 0.0887 | 5.14/5.57 | [-13.30,+8.80] | +0.73 | `FAIL_DEPLOY_GATE` |
| `W12_STACK_SL050_075R__PER_CLUSTER_XC8__VETO_15_UNSCALED` | +1078.5R | +0.1571 (+0.0081) | 9.94% | 5.78 | 0.1054 | 5.42/9.16 | +926.7R | 4.91 | 0.0908 | 4.73/6.44 | [-15.62,+11.25] | +0.79 | `FAIL_DEPLOY_GATE` |

## 6. Rolling 5-Day Prop Challenges (`v52_60_ger40cap1_shield24_ccy4`, `+8%` P1 / `+5%` P2, `5%` Daily / `10%` Static Max DD)

| Candidate | Tag | Pass | Window | Profile | Starts | Pass % | Blowup % | Med Days | Worst DD % |
| :--- | :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `W12_REF_ALL_100SL_BASE` | `ref_base_100sl` | `1x` | `full_10yr` | 0.25%/R (div=3.0) | 924 | 93.72% | 1.30% | 77.7d | 11.07% |
| `W12_REF_ALL_100SL_BASE` | `ref_base_100sl` | `1x` | `full_10yr` | 0.50%/R (div=1.5) | 924 | 82.79% | 15.58% | 39.5d | 12.41% |
| `W12_REF_ALL_100SL_BASE` | `ref_base_100sl` | `1x` | `holdout_only` | 0.25%/R (div=3.0) | 422 | 83.65% | 4.74% | 111.6d | 11.07% |
| `W12_REF_ALL_100SL_BASE` | `ref_base_100sl` | `1x` | `holdout_only` | 0.50%/R (div=1.5) | 422 | 77.73% | 17.77% | 57.1d | 12.68% |
| `W12_REF_ALL_100SL_BASE` | `ref_base_100sl` | `stress13x` | `full_10yr` | 0.25%/R (div=3.0) | 924 | 92.42% | 1.19% | 87.6d | 11.21% |
| `W12_REF_ALL_100SL_BASE` | `ref_base_100sl` | `stress13x` | `full_10yr` | 0.50%/R (div=1.5) | 924 | 75.76% | 22.73% | 40.6d | 12.83% |
| `W12_REF_ALL_100SL_BASE` | `ref_base_100sl` | `stress13x` | `holdout_only` | 0.25%/R (div=3.0) | 422 | 83.41% | 3.55% | 124.7d | 11.21% |
| `W12_REF_ALL_100SL_BASE` | `ref_base_100sl` | `stress13x` | `holdout_only` | 0.50%/R (div=1.5) | 422 | 77.73% | 16.82% | 64.1d | 12.53% |
| `W12_REF_W11_XC8_IDX_WINNER` | `ref_w11_xc8_idx` | `1x` | `full_10yr` | 0.25%/R (div=3.0) | 924 | 94.37% | 0.22% | 74.0d | 10.09% |
| `W12_REF_W11_XC8_IDX_WINNER` | `ref_w11_xc8_idx` | `1x` | `full_10yr` | 0.50%/R (div=1.5) | 924 | 79.65% | 18.72% | 35.8d | 10.59% |
| `W12_REF_W11_XC8_IDX_WINNER` | `ref_w11_xc8_idx` | `1x` | `holdout_only` | 0.25%/R (div=3.0) | 422 | 88.39% | 0.00% | 113.2d | 9.29% |
| `W12_REF_W11_XC8_IDX_WINNER` | `ref_w11_xc8_idx` | `1x` | `holdout_only` | 0.50%/R (div=1.5) | 422 | 74.17% | 21.33% | 50.8d | 10.61% |
| `W12_REF_W11_XC8_IDX_WINNER` | `ref_w11_xc8_idx` | `stress13x` | `full_10yr` | 0.25%/R (div=3.0) | 924 | 92.53% | 1.19% | 81.5d | 10.17% |
| `W12_REF_W11_XC8_IDX_WINNER` | `ref_w11_xc8_idx` | `stress13x` | `full_10yr` | 0.50%/R (div=1.5) | 924 | 71.54% | 27.06% | 36.3d | 10.78% |
| `W12_REF_W11_XC8_IDX_WINNER` | `ref_w11_xc8_idx` | `stress13x` | `holdout_only` | 0.25%/R (div=3.0) | 422 | 86.97% | 0.00% | 119.5d | 9.62% |
| `W12_REF_W11_XC8_IDX_WINNER` | `ref_w11_xc8_idx` | `stress13x` | `holdout_only` | 0.50%/R (div=1.5) | 422 | 69.19% | 25.36% | 53.3d | 10.52% |
| `W12_HYB_IDX_SL050_TRUE1R` | `hyb_sl050_true1r` | `1x` | `full_10yr` | 0.25%/R (div=3.0) | 924 | 94.05% | 1.08% | 67.6d | 10.25% |
| `W12_HYB_IDX_SL050_TRUE1R` | `hyb_sl050_true1r` | `1x` | `full_10yr` | 0.50%/R (div=1.5) | 924 | 66.88% | 31.71% | 29.0d | 12.93% |
| `W12_HYB_IDX_SL050_TRUE1R` | `hyb_sl050_true1r` | `1x` | `holdout_only` | 0.25%/R (div=3.0) | 422 | 88.15% | 0.24% | 90.1d | 10.20% |
| `W12_HYB_IDX_SL050_TRUE1R` | `hyb_sl050_true1r` | `1x` | `holdout_only` | 0.50%/R (div=1.5) | 422 | 69.91% | 25.59% | 42.6d | 10.50% |
| `W12_HYB_IDX_SL050_TRUE1R` | `hyb_sl050_true1r` | `stress13x` | `full_10yr` | 0.25%/R (div=3.0) | 924 | 91.45% | 2.81% | 76.3d | 10.28% |
| `W12_HYB_IDX_SL050_TRUE1R` | `hyb_sl050_true1r` | `stress13x` | `full_10yr` | 0.50%/R (div=1.5) | 924 | 56.06% | 42.42% | 30.3d | 12.25% |
| `W12_HYB_IDX_SL050_TRUE1R` | `hyb_sl050_true1r` | `stress13x` | `holdout_only` | 0.25%/R (div=3.0) | 422 | 86.26% | 0.71% | 101.4d | 10.03% |
| `W12_HYB_IDX_SL050_TRUE1R` | `hyb_sl050_true1r` | `stress13x` | `holdout_only` | 0.50%/R (div=1.5) | 422 | 59.48% | 35.07% | 40.8d | 10.52% |
| `W12_HYB_IDX_SL050_075R` | `hyb_sl050_075r` | `1x` | `full_10yr` | 0.25%/R (div=3.0) | 924 | 94.16% | 0.76% | 75.7d | 10.27% |
| `W12_HYB_IDX_SL050_075R` | `hyb_sl050_075r` | `1x` | `full_10yr` | 0.50%/R (div=1.5) | 924 | 76.62% | 21.32% | 35.8d | 11.47% |
| `W12_HYB_IDX_SL050_075R` | `hyb_sl050_075r` | `1x` | `holdout_only` | 0.25%/R (div=3.0) | 422 | 87.20% | 1.18% | 109.5d | 10.27% |
| `W12_HYB_IDX_SL050_075R` | `hyb_sl050_075r` | `1x` | `holdout_only` | 0.50%/R (div=1.5) | 422 | 75.83% | 19.67% | 50.0d | 10.51% |
| `W12_HYB_IDX_SL050_075R` | `hyb_sl050_075r` | `stress13x` | `full_10yr` | 0.25%/R (div=3.0) | 924 | 91.99% | 2.06% | 90.6d | 10.24% |
| `W12_HYB_IDX_SL050_075R` | `hyb_sl050_075r` | `stress13x` | `full_10yr` | 0.50%/R (div=1.5) | 924 | 66.02% | 32.14% | 36.1d | 11.99% |
| `W12_HYB_IDX_SL050_075R` | `hyb_sl050_075r` | `stress13x` | `holdout_only` | 0.25%/R (div=3.0) | 422 | 85.78% | 1.18% | 125.8d | 10.16% |
| `W12_HYB_IDX_SL050_075R` | `hyb_sl050_075r` | `stress13x` | `holdout_only` | 0.50%/R (div=1.5) | 422 | 70.14% | 24.41% | 53.5d | 10.55% |
| `W12_STACK_SL050__RWLOG_XC8_IDX__VETO_15_UNSCALED` | `stack_xc8_idx_unscaled` | `1x` | `full_10yr` | 0.25%/R (div=3.0) | 924 | 93.72% | 1.19% | 70.8d | 10.23% |
| `W12_STACK_SL050__RWLOG_XC8_IDX__VETO_15_UNSCALED` | `stack_xc8_idx_unscaled` | `1x` | `full_10yr` | 0.50%/R (div=1.5) | 924 | 69.91% | 28.90% | 31.6d | 12.21% |
| `W12_STACK_SL050__RWLOG_XC8_IDX__VETO_15_UNSCALED` | `stack_xc8_idx_unscaled` | `1x` | `holdout_only` | 0.25%/R (div=3.0) | 422 | 87.68% | 0.71% | 102.9d | 10.23% |
| `W12_STACK_SL050__RWLOG_XC8_IDX__VETO_15_UNSCALED` | `stack_xc8_idx_unscaled` | `1x` | `holdout_only` | 0.50%/R (div=1.5) | 422 | 67.06% | 28.44% | 42.8d | 10.51% |
| `W12_STACK_SL050__RWLOG_XC8_IDX__VETO_15_UNSCALED` | `stack_xc8_idx_unscaled` | `stress13x` | `full_10yr` | 0.25%/R (div=3.0) | 924 | 91.56% | 2.60% | 85.0d | 10.24% |
| `W12_STACK_SL050__RWLOG_XC8_IDX__VETO_15_UNSCALED` | `stack_xc8_idx_unscaled` | `stress13x` | `full_10yr` | 0.50%/R (div=1.5) | 924 | 58.87% | 39.61% | 31.9d | 13.28% |
| `W12_STACK_SL050__RWLOG_XC8_IDX__VETO_15_UNSCALED` | `stack_xc8_idx_unscaled` | `stress13x` | `holdout_only` | 0.25%/R (div=3.0) | 422 | 86.02% | 0.95% | 116.8d | 10.21% |
| `W12_STACK_SL050__RWLOG_XC8_IDX__VETO_15_UNSCALED` | `stack_xc8_idx_unscaled` | `stress13x` | `holdout_only` | 0.50%/R (div=1.5) | 422 | 59.48% | 35.07% | 42.0d | 10.54% |
| `W12_STACK_SL050__PER_CLUSTER_XC8__VETO_15_RENORM` | `stack_pc_xc8_renorm` | `1x` | `full_10yr` | 0.25%/R (div=3.0) | 924 | 91.45% | 3.68% | 60.5d | 10.28% |
| `W12_STACK_SL050__PER_CLUSTER_XC8__VETO_15_RENORM` | `stack_pc_xc8_renorm` | `1x` | `full_10yr` | 0.50%/R (div=1.5) | 924 | 60.39% | 37.77% | 24.8d | 11.74% |
| `W12_STACK_SL050__PER_CLUSTER_XC8__VETO_15_RENORM` | `stack_pc_xc8_renorm` | `1x` | `holdout_only` | 0.25%/R (div=3.0) | 422 | 83.89% | 6.64% | 80.7d | 10.24% |
| `W12_STACK_SL050__PER_CLUSTER_XC8__VETO_15_RENORM` | `stack_pc_xc8_renorm` | `1x` | `holdout_only` | 0.50%/R (div=1.5) | 422 | 63.03% | 33.89% | 35.7d | 10.63% |
| `W12_STACK_SL050__PER_CLUSTER_XC8__VETO_15_RENORM` | `stack_pc_xc8_renorm` | `stress13x` | `full_10yr` | 0.25%/R (div=3.0) | 924 | 90.04% | 4.65% | 70.5d | 10.29% |
| `W12_STACK_SL050__PER_CLUSTER_XC8__VETO_15_RENORM` | `stack_pc_xc8_renorm` | `stress13x` | `full_10yr` | 0.50%/R (div=1.5) | 924 | 51.84% | 46.43% | 26.3d | 13.50% |
| `W12_STACK_SL050__PER_CLUSTER_XC8__VETO_15_RENORM` | `stack_pc_xc8_renorm` | `stress13x` | `holdout_only` | 0.25%/R (div=3.0) | 422 | 85.07% | 5.21% | 92.8d | 10.28% |
| `W12_STACK_SL050__PER_CLUSTER_XC8__VETO_15_RENORM` | `stack_pc_xc8_renorm` | `stress13x` | `holdout_only` | 0.50%/R (div=1.5) | 422 | 52.37% | 44.08% | 35.4d | 10.70% |
| `W12_STACK_SL050_075R__PER_CLUSTER_XC8__VETO_15_UNSCALED` | `stack_075r_pc_xc8_unscaled` | `1x` | `full_10yr` | 0.25%/R (div=3.0) | 924 | 93.61% | 0.97% | 78.6d | 10.23% |
| `W12_STACK_SL050_075R__PER_CLUSTER_XC8__VETO_15_UNSCALED` | `stack_075r_pc_xc8_unscaled` | `1x` | `full_10yr` | 0.50%/R (div=1.5) | 924 | 80.52% | 16.45% | 39.2d | 11.75% |
| `W12_STACK_SL050_075R__PER_CLUSTER_XC8__VETO_15_UNSCALED` | `stack_075r_pc_xc8_unscaled` | `1x` | `holdout_only` | 0.25%/R (div=3.0) | 422 | 85.55% | 3.79% | 113.2d | 10.20% |
| `W12_STACK_SL050_075R__PER_CLUSTER_XC8__VETO_15_UNSCALED` | `stack_075r_pc_xc8_unscaled` | `1x` | `holdout_only` | 0.50%/R (div=1.5) | 422 | 73.22% | 22.27% | 54.6d | 10.50% |
| `W12_STACK_SL050_075R__PER_CLUSTER_XC8__VETO_15_UNSCALED` | `stack_075r_pc_xc8_unscaled` | `stress13x` | `full_10yr` | 0.25%/R (div=3.0) | 924 | 92.21% | 1.73% | 97.1d | 10.24% |
| `W12_STACK_SL050_075R__PER_CLUSTER_XC8__VETO_15_UNSCALED` | `stack_075r_pc_xc8_unscaled` | `stress13x` | `full_10yr` | 0.50%/R (div=1.5) | 924 | 69.91% | 27.81% | 40.6d | 12.04% |
| `W12_STACK_SL050_075R__PER_CLUSTER_XC8__VETO_15_UNSCALED` | `stack_075r_pc_xc8_unscaled` | `stress13x` | `holdout_only` | 0.25%/R (div=3.0) | 422 | 86.97% | 2.37% | 129.4d | 10.23% |
| `W12_STACK_SL050_075R__PER_CLUSTER_XC8__VETO_15_UNSCALED` | `stack_075r_pc_xc8_unscaled` | `stress13x` | `holdout_only` | 0.50%/R (div=1.5) | 422 | 72.04% | 22.51% | 57.5d | 10.70% |
| `W12_HYB_IDX_SL050_CAP2` | `top_ho_calmar_w12` | `1x` | `full_10yr` | 0.25%/R (div=3.0) | 924 | 94.05% | 1.08% | 67.6d | 10.39% |
| `W12_HYB_IDX_SL050_CAP2` | `top_ho_calmar_w12` | `1x` | `full_10yr` | 0.50%/R (div=1.5) | 924 | 68.51% | 30.09% | 30.3d | 11.77% |
| `W12_HYB_IDX_SL050_CAP2` | `top_ho_calmar_w12` | `1x` | `holdout_only` | 0.25%/R (div=3.0) | 422 | 88.15% | 0.24% | 90.1d | 10.39% |
| `W12_HYB_IDX_SL050_CAP2` | `top_ho_calmar_w12` | `1x` | `holdout_only` | 0.50%/R (div=1.5) | 422 | 70.38% | 25.12% | 42.6d | 10.50% |
| `W12_HYB_IDX_SL050_CAP2` | `top_ho_calmar_w12` | `stress13x` | `full_10yr` | 0.25%/R (div=3.0) | 924 | 91.67% | 2.60% | 76.5d | 10.45% |
| `W12_HYB_IDX_SL050_CAP2` | `top_ho_calmar_w12` | `stress13x` | `full_10yr` | 0.50%/R (div=1.5) | 924 | 56.71% | 41.77% | 30.7d | 11.05% |
| `W12_HYB_IDX_SL050_CAP2` | `top_ho_calmar_w12` | `stress13x` | `holdout_only` | 0.25%/R (div=3.0) | 422 | 86.49% | 0.47% | 100.7d | 10.45% |
| `W12_HYB_IDX_SL050_CAP2` | `top_ho_calmar_w12` | `stress13x` | `holdout_only` | 0.50%/R (div=1.5) | 422 | 59.95% | 34.60% | 41.0d | 10.52% |
