# Wave 10 v5.2 White-Box Meta-Labeling Report

> [!NOTE]
> **Strict Quarantine & Zero Retraining**: Every preprocessor, hyperparameter, asset-class empirical-Bayes shrinkage weight, Platt calibrator, and risk-conserved sizing policy was fit **strictly** on `1x` Discovery (`is_holdout == 0`, 4 era-blocked purged folds with 7-day embargo). Blind Quarantined Holdout (`is_holdout == 1`) and `stress13x` were evaluated once using frozen Discovery objects. Currency amounts use explicit `USD` notation (`USD 75`, `USD 225`, `USD 30k`) with zero currency symbols.

- **Deployment Gate Verdict**: `FAIL_DEPLOY_GATE (No candidate cleared BOTH 1x and stress13x Holdout Calmar+Sharpe + p_WRC < 0.05)`
- **Passes Evaluated**: `1x, stress13x` | **Runtime**: `522.26s` | **Peak RAM**: `516.5 MB`
- **Artifacts**: [V52_WHITEBOX_META_REPORT.json](whitebox_meta/V52_WHITEBOX_META_REPORT.json) | [WHITEBOX_MODEL_FORMULAS.json](whitebox_meta/WHITEBOX_MODEL_FORMULAS.json) (`WHITEBOX_MODEL_FORMULAS.json`)

## 1. White's Reality Check (Across ALL 24 Meta Candidates Simultaneously)

| Pass | Candidates (K) | Holdout Weeks (T) | V_obs | Boot p95 | Best Candidate | Best Mean Weekly dR | p_WRC |
| :--- | :---: | :---: | :---: | :---: | :--- | :---: | :---: |
| `1x` | 24 | 306 | +14.1662 | +10.7470 | `M1_L2_LOGISTIC_META__global__VETO_15_RENORM` | +0.80983R | **0.0050** |
| `stress13x` | 24 | 306 | +9.8443 | +10.8114 | `M2_L1_HUBER_EXPECTED_R__global__VETO_15_RENORM` | +0.56276R | **0.0900** |

## 2. Full Candidate Matrix (`v52_nonov_shield24_ccy4`, `scale_1x_025pct` = `0.25%/R`, `USD 75` @ `USD 30k`)

| Candidate ID | Pool | 1x Disc Mean m | 1x HO Calmar | 1x HO Sharpe | 1x HO DD % | 1x HO Total R | s13x HO Calmar | s13x HO Sharpe | s13x HO DD % | 1x dSharpe 95% CI | Gate |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `M0_STATIC_BASELINE` | `baseline` | 1.0000 | 4.02 | 0.0970 | 16.90% | +1238.70R | 3.62 | 0.0874 | 16.39% | [+0.0000, +0.0000] | `BASELINE` |
| `M1_L2_LOGISTIC_META__ac__SIZE_CONT` | `pooled_by_asset_class` | 1.0000 | 4.02 | 0.0958 | 17.57% | +1279.23R | 3.68 | 0.0863 | 16.30% | [-0.0271, +0.0114] | `FAIL_DEPLOY_GATE` |
| `M1_L2_LOGISTIC_META__ac__VETO_15_RENORM` | `pooled_by_asset_class` | 1.0000 | 4.25 | 0.1051 | 19.41% | +1438.76R | 3.55 | 0.0935 | 19.47% | [-0.0184, +0.0579] | `FAIL_DEPLOY_GATE` |
| `M1_L2_LOGISTIC_META__ac__VETO_25_UNSCALED` | `pooled_by_asset_class` | 0.7500 | 4.53 | 0.1085 | 13.90% | +1163.81R | 3.38 | 0.0970 | 15.43% | [-0.0348, +0.0677] | `FAIL_DEPLOY_GATE` |
| `M2_L1_HUBER_EXPECTED_R__ac__SIZE_CONT` | `pooled_by_asset_class` | 1.0000 | 3.88 | 0.0937 | 18.11% | +1275.56R | 3.53 | 0.0847 | 17.45% | [-0.0310, +0.0037] | `FAIL_DEPLOY_GATE` |
| `M2_L1_HUBER_EXPECTED_R__ac__VETO_15_RENORM` | `pooled_by_asset_class` | 1.0000 | 4.38 | 0.1005 | 18.10% | +1398.80R | 3.72 | 0.0898 | 18.38% | [-0.0400, +0.0253] | `FAIL_DEPLOY_GATE` |
| `M2_L1_HUBER_EXPECTED_R__ac__VETO_25_UNSCALED` | `pooled_by_asset_class` | 0.7500 | 4.10 | 0.0994 | 14.05% | +1085.94R | 3.56 | 0.0887 | 14.13% | [-0.0638, +0.0215] | `FAIL_DEPLOY_GATE` |
| `M3_MONOTONIC_GAM_EBM__ac__SIZE_CONT` | `pooled_by_asset_class` | 1.0000 | 4.40 | 0.0920 | 16.92% | +1335.50R | 4.12 | 0.0841 | 15.64% | [-0.0440, +0.0025] | `FAIL_DEPLOY_GATE` |
| `M3_MONOTONIC_GAM_EBM__ac__VETO_15_RENORM` | `pooled_by_asset_class` | 1.0000 | 4.14 | 0.1046 | 19.79% | +1433.02R | 3.58 | 0.0930 | 19.20% | [-0.0175, +0.0329] | `FAIL_DEPLOY_GATE` |
| `M3_MONOTONIC_GAM_EBM__ac__VETO_25_UNSCALED` | `pooled_by_asset_class` | 0.7500 | 4.43 | 0.1094 | 14.23% | +1166.95R | 4.40 | 0.1038 | 13.12% | [-0.0334, +0.0312] | `FAIL_DEPLOY_GATE` |
| `M4_SHALLOW_INTERPRETABLE_TREE__ac__SIZE_CONT` | `pooled_by_asset_class` | 1.0000 | 4.00 | 0.0903 | 18.01% | +1301.99R | 3.59 | 0.0818 | 17.59% | [-0.0384, -0.0041] | `FAIL_DEPLOY_GATE` |
| `M4_SHALLOW_INTERPRETABLE_TREE__ac__VETO_15_RENORM` | `pooled_by_asset_class` | 1.0000 | 4.20 | 0.0970 | 18.95% | +1402.90R | 3.77 | 0.0874 | 18.38% | [-0.0000, +0.0000] | `FAIL_DEPLOY_GATE` |
| `M4_SHALLOW_INTERPRETABLE_TREE__ac__VETO_25_UNSCALED` | `pooled_by_asset_class` | 0.8830 | 4.02 | 0.0970 | 16.90% | +1238.70R | 3.62 | 0.0874 | 16.39% | [+0.0000, +0.0000] | `FAIL_DEPLOY_GATE` |
| `M5_RULEFIT_SPARSE__ac__SIZE_CONT` | `pooled_by_asset_class` | 1.0000 | 4.54 | 0.0939 | 15.75% | +1292.76R | 4.26 | 0.0848 | 14.77% | [-0.0264, +0.0167] | `FAIL_DEPLOY_GATE` |
| `M5_RULEFIT_SPARSE__ac__VETO_15_RENORM` | `pooled_by_asset_class` | 1.0000 | 3.84 | 0.0981 | 18.22% | +1272.31R | 3.58 | 0.0854 | 16.36% | [-0.0753, +0.0141] | `FAIL_DEPLOY_GATE` |
| `M5_RULEFIT_SPARSE__ac__VETO_25_UNSCALED` | `pooled_by_asset_class` | 0.7696 | 3.61 | 0.0973 | 15.74% | +1074.65R | 3.41 | 0.0851 | 14.09% | [-0.0830, +0.0115] | `FAIL_DEPLOY_GATE` |
| `M6_FRICTION_VOL_HEURISTIC__ac__SIZE_CONT` | `pooled_by_asset_class` | 1.0000 | 3.91 | 0.0879 | 18.04% | +1284.13R | 3.51 | 0.0794 | 17.42% | [-0.0548, -0.0149] | `FAIL_DEPLOY_GATE` |
| `M6_FRICTION_VOL_HEURISTIC__ac__VETO_15_RENORM` | `pooled_by_asset_class` | 1.0000 | 4.59 | 0.0941 | 16.65% | +1364.11R | 4.15 | 0.0867 | 16.57% | [-0.0433, -0.0000] | `FAIL_DEPLOY_GATE` |
| `M6_FRICTION_VOL_HEURISTIC__ac__VETO_25_UNSCALED` | `pooled_by_asset_class` | 0.7500 | 3.49 | 0.0896 | 15.25% | +1020.59R | 3.08 | 0.0798 | 15.21% | [-0.0782, -0.0155] | `FAIL_DEPLOY_GATE` |
| `M1_L2_LOGISTIC_META__global__SIZE_CONT` | `pooled_global` | 1.0000 | 3.93 | 0.0973 | 18.50% | +1307.14R | 3.58 | 0.0874 | 17.16% | [-0.0195, +0.0165] | `FAIL_DEPLOY_GATE` |
| `M1_L2_LOGISTIC_META__global__VETO_15_RENORM` | `pooled_global` | 1.0000 | 4.50 | 0.1076 | 19.12% | +1486.51R | 3.98 | 0.0947 | 17.41% | [+0.0051, +0.0851] | `FAIL_DEPLOY_GATE` |
| `M1_L2_LOGISTIC_META__global__VETO_25_UNSCALED` | `pooled_global` | 0.7500 | 4.46 | 0.1069 | 13.89% | +1149.47R | 3.78 | 0.0939 | 13.10% | [-0.0362, +0.0637] | `FAIL_DEPLOY_GATE` |
| `M2_L1_HUBER_EXPECTED_R__global__SIZE_CONT` | `pooled_global` | 1.0000 | 3.91 | 0.1006 | 18.21% | +1283.85R | 3.57 | 0.0905 | 17.52% | [-0.0082, +0.0326] | `FAIL_DEPLOY_GATE` |
| `M2_L1_HUBER_EXPECTED_R__global__VETO_15_RENORM` | `pooled_global` | 1.0000 | 4.41 | 0.1073 | 18.78% | +1441.48R | 3.96 | 0.0951 | 17.96% | [+0.0012, +0.0819] | `FAIL_DEPLOY_GATE` |
| `M2_L1_HUBER_EXPECTED_R__global__VETO_25_UNSCALED` | `pooled_global` | 0.7500 | 4.23 | 0.1132 | 15.29% | +1186.27R | 4.00 | 0.0995 | 13.87% | [+0.0004, +0.1098] | `FAIL_DEPLOY_GATE` |

## 3. Pre-Portfolio ML Discrimination & Calibration (Blind Holdout `1x`, Overall)

| Model ID | Pool | Disc OOF AUC | HO AUC | HO PR-AUC | HO Brier | HO Spearman IC | HO RMSE | HO MAE | D1 Mean R | D10 Mean R | D10-D1 | ECE (5-bin) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `M1_L2_LOGISTIC_META` | `pooled_by_asset_class` | 0.5371 | 0.5437 | 0.4681 | 0.2438 | +0.0262 | 1.5518 | 1.3092 | +0.1226 | +0.3304 | +0.2078 | 0.0230 |
| `M1_L2_LOGISTIC_META` | `pooled_global` | 0.5393 | 0.5490 | 0.4749 | 0.2435 | +0.0291 | 1.5515 | 1.3105 | +0.0868 | +0.3543 | +0.2675 | 0.0180 |
| `M2_L1_HUBER_EXPECTED_R` | `pooled_by_asset_class` | 0.5266 | 0.5366 | 0.4591 | 0.2445 | +0.0305 | 1.6222 | 1.2409 | +0.1517 | +0.3411 | +0.1894 | 0.0133 |
| `M2_L1_HUBER_EXPECTED_R` | `pooled_global` | 0.5257 | 0.5403 | 0.4658 | 0.2444 | +0.0394 | 1.6230 | 1.2413 | +0.1951 | +0.3245 | +0.1293 | 0.0204 |
| `M3_MONOTONIC_GAM_EBM` | `pooled_by_asset_class` | 0.5039 | 0.5072 | 0.4422 | 0.2453 | +0.0133 | 1.5499 | 1.3131 | +0.1123 | +0.3795 | +0.2673 | 0.0154 |
| `M4_SHALLOW_INTERPRETABLE_TREE` | `pooled_by_asset_class` | 0.5048 | 0.5097 | 0.4360 | 0.2453 | +0.0006 | 1.5495 | 1.3122 | +0.2631 | +0.3543 | +0.0911 | 0.0167 |
| `M5_RULEFIT_SPARSE` | `pooled_by_asset_class` | 0.5185 | 0.5186 | 0.4437 | 0.2452 | +0.0381 | 1.5889 | 1.2544 | +0.2772 | +0.2916 | +0.0144 | 0.0211 |
| `M6_FRICTION_VOL_HEURISTIC` | `pooled_by_asset_class` | 0.5116 | 0.5202 | 0.4454 | 0.2451 | +0.0083 | 1.5902 | 1.2520 | +0.2507 | +0.2371 | -0.0136 | 0.0165 |

### 3.1 Blind Holdout `1x` ROC-AUC & D10-D1 by Asset Class (`pooled_by_asset_class`)

| Model ID | Asset Class | Trades | ROC-AUC | PR-AUC | Spearman IC | D1 Mean R | D10 Mean R | D10-D1 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `M1_L2_LOGISTIC_META` | `forex` | 9,370 | 0.5434 | 0.4573 | +0.0142 | +0.1625 | +0.1435 | -0.0190 |
| `M1_L2_LOGISTIC_META` | `metals` | 488 | 0.4987 | 0.4286 | +0.0071 | +0.1510 | +0.4512 | +0.3002 |
| `M1_L2_LOGISTIC_META` | `indices` | 3,785 | 0.5498 | 0.4944 | +0.0457 | -0.0015 | +0.6907 | +0.6922 |
| `M2_L1_HUBER_EXPECTED_R` | `forex` | 9,370 | 0.5414 | 0.4561 | +0.0265 | +0.1660 | +0.1504 | -0.0156 |
| `M2_L1_HUBER_EXPECTED_R` | `metals` | 488 | 0.4866 | 0.4176 | -0.0199 | +0.2147 | +0.2079 | -0.0067 |
| `M2_L1_HUBER_EXPECTED_R` | `indices` | 3,785 | 0.5505 | 0.4900 | +0.0747 | +0.2541 | +0.5494 | +0.2953 |
| `M3_MONOTONIC_GAM_EBM` | `forex` | 9,370 | 0.4897 | 0.4178 | +0.0129 | +0.1243 | +0.3338 | +0.2094 |
| `M3_MONOTONIC_GAM_EBM` | `metals` | 488 | 0.4977 | 0.4239 | +0.0016 | -0.0491 | +0.2455 | +0.2946 |
| `M3_MONOTONIC_GAM_EBM` | `indices` | 3,785 | 0.5288 | 0.4706 | +0.0192 | +0.0620 | +0.4946 | +0.4326 |
| `M4_SHALLOW_INTERPRETABLE_TREE` | `forex` | 9,370 | 0.5000 | 0.4239 | +0.0000 | +0.2432 | +0.1053 | -0.1379 |
| `M4_SHALLOW_INTERPRETABLE_TREE` | `metals` | 488 | 0.5000 | 0.4098 | +0.0000 | -0.1263 | +0.2135 | +0.3398 |
| `M4_SHALLOW_INTERPRETABLE_TREE` | `indices` | 3,785 | 0.5000 | 0.4486 | +0.0000 | +0.0882 | +0.0703 | -0.0179 |
| `M5_RULEFIT_SPARSE` | `forex` | 9,370 | 0.5075 | 0.4279 | +0.0267 | +0.1622 | +0.0192 | -0.1429 |
| `M5_RULEFIT_SPARSE` | `metals` | 488 | 0.5160 | 0.4353 | +0.0260 | -0.0125 | +0.4901 | +0.5026 |
| `M5_RULEFIT_SPARSE` | `indices` | 3,785 | 0.5268 | 0.4703 | +0.0370 | +0.1769 | +0.1514 | -0.0255 |
| `M6_FRICTION_VOL_HEURISTIC` | `forex` | 9,370 | 0.5211 | 0.4532 | +0.0236 | +0.2568 | +0.2549 | -0.0019 |
| `M6_FRICTION_VOL_HEURISTIC` | `metals` | 488 | 0.4607 | 0.4010 | -0.0713 | +0.4829 | +0.2150 | -0.2679 |
| `M6_FRICTION_VOL_HEURISTIC` | `indices` | 3,785 | 0.5120 | 0.4532 | -0.0158 | -0.0569 | +0.1554 | +0.2123 |

## 4. Rolling 5-Day Prop Challenge (`+8%` P1 / `+5%` P2, `5%` Daily / `10%` Static Max DD)

| Candidate ID | Pass | Profile | Starts | Pass Rate % | Blowup % | Median Clear (d) | p90 Clear (d) | Worst DD % |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `M0_STATIC_BASELINE` | `1x` | 0.25%/R (div=3.0) | 924 | 91.88% | 3.25% | 68.6d | 145.7d | 11.25% |
| `M0_STATIC_BASELINE` | `1x` | 0.50%/R (div=1.5) | 924 | 69.16% | 29.87% | 31.5d | 83.9d | 11.56% |
| `M0_STATIC_BASELINE` | `stress13x` | 0.25%/R (div=3.0) | 924 | 91.23% | 3.14% | 73.3d | 199.7d | 11.04% |
| `M0_STATIC_BASELINE` | `stress13x` | 0.50%/R (div=1.5) | 924 | 62.55% | 36.15% | 31.6d | 85.0d | 11.40% |
| `M1_L2_LOGISTIC_META__ac__SIZE_CONT` | `1x` | 0.25%/R (div=3.0) | 924 | 91.77% | 4.11% | 66.4d | 152.1d | 11.93% |
| `M1_L2_LOGISTIC_META__ac__SIZE_CONT` | `1x` | 0.50%/R (div=1.5) | 924 | 62.99% | 35.71% | 29.4d | 76.7d | 13.74% |
| `M1_L2_LOGISTIC_META__ac__SIZE_CONT` | `stress13x` | 0.25%/R (div=3.0) | 924 | 90.58% | 4.55% | 71.6d | 175.9d | 11.14% |
| `M1_L2_LOGISTIC_META__ac__SIZE_CONT` | `stress13x` | 0.50%/R (div=1.5) | 924 | 60.71% | 38.31% | 30.7d | 74.2d | 12.05% |
| `M3_MONOTONIC_GAM_EBM__ac__VETO_15_RENORM` | `1x` | 0.25%/R (div=3.0) | 924 | 92.42% | 4.00% | 62.6d | 136.3d | 11.22% |
| `M3_MONOTONIC_GAM_EBM__ac__VETO_15_RENORM` | `1x` | 0.50%/R (div=1.5) | 924 | 63.85% | 35.28% | 27.7d | 69.4d | 13.66% |
| `M3_MONOTONIC_GAM_EBM__ac__VETO_15_RENORM` | `stress13x` | 0.25%/R (div=3.0) | 924 | 89.94% | 6.39% | 63.3d | 151.7d | 11.16% |
| `M3_MONOTONIC_GAM_EBM__ac__VETO_15_RENORM` | `stress13x` | 0.50%/R (div=1.5) | 924 | 59.42% | 39.72% | 27.1d | 72.3d | 12.40% |
| `M3_MONOTONIC_GAM_EBM__ac__VETO_25_UNSCALED` | `1x` | 0.25%/R (div=3.0) | 924 | 93.94% | 1.95% | 75.3d | 172.6d | 10.47% |
| `M3_MONOTONIC_GAM_EBM__ac__VETO_25_UNSCALED` | `1x` | 0.50%/R (div=1.5) | 924 | 74.13% | 25.00% | 36.3d | 96.5d | 12.35% |
| `M3_MONOTONIC_GAM_EBM__ac__VETO_25_UNSCALED` | `stress13x` | 0.25%/R (div=3.0) | 924 | 92.86% | 2.27% | 75.5d | 179.7d | 10.53% |
| `M3_MONOTONIC_GAM_EBM__ac__VETO_25_UNSCALED` | `stress13x` | 0.50%/R (div=1.5) | 924 | 73.92% | 25.11% | 36.6d | 102.1d | 13.20% |

## 5. Feature Missingness Audit (All 17 Causal Features)

| Feature | 1x Disc Miss % | 1x HO Miss % | stress13x HO Miss % | 1x Disc p05 / p50 / p95 |
| :--- | :---: | :---: | :---: | :---: |
| `spread_to_atr_ratio` | 0.00% | 0.00% | 0.00% | 0.0128 / 0.0423 / 0.1206 |
| `sl_to_atr_ratio` | 0.00% | 0.00% | 0.00% | 1.4000 / 2.2574 / 3.4618 |
| `tp_to_sl_ratio` | 0.00% | 0.00% | 0.00% | 2.0000 / 2.3750 / 3.5714 |
| `vol_regime_ratio` | 0.11% | 0.00% | 0.00% | 0.7790 / 1.0177 / 1.3828 |
| `gk_vol_zscore` | 0.05% | 0.00% | 0.00% | -1.6844 / -0.0998 / 2.5707 |
| `h1_er20` | 0.00% | 0.00% | 0.00% | 0.0200 / 0.2234 / 0.5995 |
| `h4_er20` | 0.00% | 0.00% | 0.00% | 0.0190 / 0.2122 / 0.5523 |
| `dir_htf_align` | 0.27% | 0.01% | 0.01% | -0.9936 / 0.5480 / 0.9994 |
| `dir_d1_mom` | 0.02% | 0.00% | 0.00% | -0.7801 / 0.0766 / 0.8403 |
| `dir_ofi_align` | 0.00% | 0.00% | 0.00% | -0.0633 / 0.0069 / 0.0857 |
| `micro_jump_share` | 0.00% | 0.00% | 0.00% | 0.0000 / 0.1082 / 0.3448 |
| `is_thin_hour` | 0.00% | 0.00% | 0.00% | 0.0000 / 0.0000 / 0.0000 |
| `is_peak_session` | 0.00% | 0.00% | 0.00% | 0.0000 / 1.0000 / 1.0000 |
| `fri_close_prox` | 0.00% | 0.00% | 0.00% | 0.0000 / 0.0000 / 0.3333 |
| `strat_roll20_exp_r` | 0.00% | 0.00% | 0.00% | -0.1814 / 0.1297 / 0.5495 |
| `ac_roll50_exp_r` | 0.00% | 0.00% | 0.00% | -0.2690 / 0.1381 / 0.6976 |
| `port_dd_state` | 0.00% | 0.00% | 0.00% | -1.0000 / -0.4618 / 0.0000 |
