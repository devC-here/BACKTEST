# Wave 10 v5.2 White-Box Meta-Labeling Report (v2: 1R-Normalized & Confound-Free)

> [!NOTE]
> **Strict 1R Fix, Zero Geometry Leakage, & Quarantine**: The 4 fixed-lot `GER40` strategies were reconstructed to exact `atr_norm` `1R` (`USD 75`, `pip_val = 1.10`, `0.01`-lot rounding, `[0.01, 2.00]` clamp; `pure_sl_r` untouched) on both `1x` and `stress13x` BEFORE recomputing online state features. `tp_to_sl_ratio` and `sl_to_atr_ratio` are excluded from every v2 model. All fits, CV folds (4 era-blocked purged folds, 7-day embargo), Platt calibrators, and sizing policies were trained strictly on `1x` Discovery (`is_holdout == 0`). Zero bare currency symbols appear anywhere in exported JSON/MD.

- **Deployment Gate Verdict (`v52_60_nonov_shield24_ccy4`)**: `PASS_DEPLOY_GATE: V2_M1_RWLOG_C7__INDICES_ONLY__VETO_15_RENORM, V2_M2_HUBER_C7__INDICES_ONLY__SIZE_CONT, V2_M2_HUBER_C7__INDICES_ONLY__VETO_15_RENORM`
- **Dual-Era Gate Rule**: Candidate must beat V2_M0_BASELINE_60 on Blind Holdout in BOTH 1x and stress13x on Calmar AND Sharpe (scale_1x_025pct, continuous_realized_r), improve Holdout Calmar in BOTH Era 1 (era_2015_2019) and Era 2 (era_2021_2026) on BOTH 1x and stress13x, AND achieve White's Reality Check p_WRC < 0.05 on BOTH 1x and stress13x across all 30 candidates.
- **Passes**: `1x, stress13x` | **Runtime**: `250.95s` | **Peak RAM**: `381.5 MB`
- **Artifacts**: [V52_WHITEBOX_META_V2_REPORT.json](whitebox_meta/V52_WHITEBOX_META_V2_REPORT.json) | [WHITEBOX_V2_FORMULAS.json](whitebox_meta/WHITEBOX_V2_FORMULAS.json)

## 1. Exact `GER40` 1R Normalization Audit (`1x`)

| Strategy | Rows | Old Lot Range | New Lot Range | Old p05 R | New p05 R | `pure_sl_r` SL Med |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `GER40_C2_4X_WX_01M180_PX_02M60_SE_07M180` | 1588 | [0.20, 0.20] | [0.02, 0.46] | -3.256R | **-1.069R** | -1.012R |
| `GER40_C2_5X_DX_03M240_WX_01M180_LX_03M120_S09` | 1237 | [0.20, 0.20] | [0.02, 0.42] | -3.544R | **-1.067R** | -1.010R |
| `GER40_COMP_2X_WX_01M180_SW_03M60` | 907 | [0.20, 0.20] | [0.02, 0.36] | -3.716R | **-1.076R** | -1.011R |
| `GER40_WX_01_M180_REF060` | 543 | [0.20, 0.20] | [0.02, 0.24] | -4.144R | **-1.074R** | -1.008R |

- Reference `GER40_P3C_NT_3X` (`n=1654`): `lot_1x` max diff `5.55e-17`, `realized_r` max diff `4.96e-07`, `lot_quantized_r` max diff `4.96e-07`.

## 2. White's Reality Check (Across ALL 30 Meta Candidates Simultaneously)

| Overlay | Pass | K | T (wk) | V_obs | Boot p95 | Best Candidate | Best Weekly dR | p_WRC |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- | :---: | :---: |
| `v52_60_nonov_shield24_ccy4` | `1x` | 30 | 306 | +10.5882 | +7.2384 | `V2_M2_HUBER_M12__ALL_60__VETO_15_RENORM` | +0.60528R | **0.0040** |
| `v52_60_nonov_shield24_ccy4` | `stress13x` | 30 | 306 | +9.4991 | +8.0851 | `V2_M2_HUBER_M12__ALL_60__VETO_15_RENORM` | +0.54303R | **0.0150** |
| `v52_60_ger40cap1_shield24_ccy4` | `1x` | 30 | 306 | +10.6624 | +6.7104 | `V2_M2_HUBER_M12__ALL_60__VETO_15_RENORM` | +0.60953R | **0.0015** |
| `v52_60_ger40cap1_shield24_ccy4` | `stress13x` | 30 | 306 | +9.4634 | +7.6568 | `V2_M2_HUBER_M12__ALL_60__VETO_15_RENORM` | +0.54099R | **0.0120** |

## 3. Full Candidate Matrix (`v52_60_nonov_shield24_ccy4`, `scale_1x_025pct` = `0.25%/R`, `USD 75` @ `USD 30k`)

| Candidate ID | Scope | 1x Routed m | 1x HO R | 1x HO CAGR | 1x HO DD | 1x HO Calmar | 1x HO Sh | 1x E1 HO R / Cal | 1x E2 HO R / Cal | s13x HO Cal | s13x HO Sh | s13x E1 / E2 Cal | 1x dSh CI95 | Gate |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `V2_M0_BASELINE_60` | `ALL_60` | 1.0000 | +1057.5R | +56.2% | 12.86% | 4.37 | 0.1072 | +561.1R/4.20 | +496.4R/8.13 | 3.97 | 0.0954 | 4.10/6.18 | [+0.0000,+0.0000] | `BASELINE` |
| `V2_M0_BASELINE_55_NOGER40` | `NO_GER40` | 1.0000 | +1000.1R | +52.5% | 9.51% | 5.52 | 0.1145 | +528.9R/5.29 | +471.2R/7.63 | 4.70 | 0.1006 | 4.78/5.83 | [+0.0000,+0.0000] | `BASELINE` |
| `V2_M1_RWLOG_M12__ALL_60__SIZE_CONT` | `ALL_60` | 1.0000 | +1099.8R | +58.9% | 12.44% | 4.74 | 0.1079 | +579.3R/4.52 | +520.4R/8.45 | 4.46 | 0.0966 | 4.60/6.17 | [-0.0156,+0.0220] | `FAIL_DEPLOY_GATE` |
| `V2_M1_RWLOG_M12__ALL_60__VETO_15_RENORM` | `ALL_60` | 1.0000 | +1185.8R | +64.7% | 7.96% | 8.12 | 0.1140 | +611.3R/7.53 | +574.5R/9.40 | 6.27 | 0.1018 | 7.70/6.11 | [-0.0351,+0.0545] | `FAIL_DEPLOY_GATE` |
| `V2_M1_RWLOG_M12__ALL_60__VETO_20_UNSCALED` | `ALL_60` | 0.8000 | +966.1R | +50.3% | 7.42% | 6.78 | 0.1149 | +497.5R/6.30 | +468.6R/9.50 | 5.69 | 0.1013 | 6.66/5.51 | [-0.0421,+0.0584] | `FAIL_DEPLOY_GATE` |
| `V2_M1_RWLOG_C7__ALL_60__SIZE_CONT` | `ALL_60` | 1.0000 | +1072.7R | +57.2% | 12.53% | 4.56 | 0.1072 | +565.5R/4.35 | +507.2R/8.28 | 4.32 | 0.0957 | 4.45/5.81 | [-0.0269,+0.0104] | `FAIL_DEPLOY_GATE` |
| `V2_M1_RWLOG_C7__ALL_60__VETO_15_RENORM` | `ALL_60` | 1.0000 | +1151.7R | +62.3% | 11.09% | 5.62 | 0.1115 | +602.4R/5.30 | +549.3R/8.44 | 5.43 | 0.1022 | 5.48/5.55 | [-0.0513,+0.0247] | `FAIL_DEPLOY_GATE` |
| `V2_M1_RWLOG_C7__ALL_60__VETO_20_UNSCALED` | `ALL_60` | 0.8000 | +963.1R | +50.1% | 6.85% | 7.32 | 0.1152 | +477.5R/6.49 | +485.5R/9.38 | 4.86 | 0.1005 | 6.58/4.88 | [-0.0530,+0.0417] | `FAIL_DEPLOY_GATE` |
| `V2_M1_RWLOG_C7__INDICES_ONLY__SIZE_CONT` | `INDICES_ONLY` | 1.0000 | +1064.8R | +56.6% | 12.31% | 4.60 | 0.1076 | +570.0R/4.48 | +494.8R/8.10 | 4.28 | 0.0954 | 4.47/6.06 | [-0.0112,+0.0101] | `FAIL_DEPLOY_GATE` |
| `V2_M1_RWLOG_C7__INDICES_ONLY__VETO_15_RENORM` | `INDICES_ONLY` | 1.0000 | +1127.1R | +60.8% | 11.25% | 5.41 | 0.1133 | +579.4R/5.00 | +547.8R/9.22 | 4.55 | 0.0996 | 4.37/7.06 | [-0.0109,+0.0558] | `PASS_DEPLOY_GATE` |
| `V2_M1_RWLOG_C7__INDICES_ONLY__VETO_20_UNSCALED` | `INDICES_ONLY` | 0.8000 | +1027.9R | +54.2% | 11.94% | 4.54 | 0.1099 | +510.8R/4.03 | +517.1R/8.57 | 4.67 | 0.0986 | 4.66/6.20 | [-0.0343,+0.0321] | `FAIL_DEPLOY_GATE` |
| `V2_M2_HUBER_M12__ALL_60__SIZE_CONT` | `ALL_60` | 1.0000 | +1025.3R | +54.1% | 12.91% | 4.19 | 0.1066 | +533.1R/3.93 | +492.2R/8.59 | 3.81 | 0.0949 | 3.85/6.61 | [-0.0137,+0.0042] | `FAIL_DEPLOY_GATE` |
| `V2_M2_HUBER_M12__ALL_60__VETO_15_RENORM` | `ALL_60` | 1.0000 | +1242.8R | +68.6% | 14.98% | 4.58 | 0.1070 | +658.7R/4.40 | +584.0R/8.51 | 4.14 | 0.0954 | 4.28/6.42 | [-0.0027,+0.0000] | `FAIL_DEPLOY_GATE` |
| `V2_M2_HUBER_M12__ALL_60__VETO_20_UNSCALED` | `ALL_60` | 0.8000 | +1055.8R | +56.1% | 12.86% | 4.36 | 0.1072 | +561.7R/4.21 | +494.1R/8.39 | 3.96 | 0.0956 | 4.12/6.36 | [-0.0081,+0.0036] | `FAIL_DEPLOY_GATE` |
| `V2_M2_HUBER_M12__INDICES_ONLY__SIZE_CONT` | `INDICES_ONLY` | 1.0000 | +1035.4R | +54.7% | 12.33% | 4.44 | 0.1065 | +551.4R/4.29 | +484.0R/7.88 | 4.16 | 0.0945 | 4.35/5.88 | [-0.0192,+0.0046] | `FAIL_DEPLOY_GATE` |
| `V2_M2_HUBER_M12__INDICES_ONLY__VETO_15_RENORM` | `INDICES_ONLY` | 1.0000 | +1084.5R | +57.9% | 10.74% | 5.39 | 0.1111 | +573.9R/5.17 | +510.6R/8.42 | 5.03 | 0.0974 | 5.21/5.93 | [-0.0305,+0.0475] | `FAIL_DEPLOY_GATE` |
| `V2_M2_HUBER_M12__INDICES_ONLY__VETO_20_UNSCALED` | `INDICES_ONLY` | 0.8000 | +986.7R | +51.6% | 11.17% | 4.62 | 0.1081 | +518.1R/4.39 | +468.6R/7.57 | 4.22 | 0.0955 | 4.35/5.55 | [-0.0535,+0.0127] | `FAIL_DEPLOY_GATE` |
| `V2_M2_HUBER_C7__ALL_60__SIZE_CONT` | `ALL_60` | 1.0000 | +1043.7R | +55.2% | 13.07% | 4.23 | 0.1063 | +543.1R/3.97 | +500.5R/8.58 | 3.85 | 0.0946 | 3.91/6.63 | [-0.0152,+0.0030] | `FAIL_DEPLOY_GATE` |
| `V2_M2_HUBER_C7__ALL_60__VETO_15_RENORM` | `ALL_60` | 1.0000 | +1242.6R | +68.6% | 14.98% | 4.58 | 0.1070 | +658.6R/4.40 | +584.0R/8.51 | 4.14 | 0.0954 | 4.28/6.42 | [-0.0027,+0.0000] | `FAIL_DEPLOY_GATE` |
| `V2_M2_HUBER_C7__ALL_60__VETO_20_UNSCALED` | `ALL_60` | 0.8000 | +1056.3R | +56.1% | 12.86% | 4.36 | 0.1070 | +559.9R/4.19 | +496.4R/8.13 | 3.97 | 0.0954 | 4.10/6.18 | [-0.0027,+0.0000] | `FAIL_DEPLOY_GATE` |
| `V2_M2_HUBER_C7__INDICES_ONLY__SIZE_CONT` | `INDICES_ONLY` | 1.0000 | +1096.9R | +58.8% | 12.87% | 4.57 | 0.1076 | +587.1R/4.44 | +509.8R/8.40 | 4.24 | 0.0956 | 4.43/6.31 | [-0.0092,+0.0086] | `PASS_DEPLOY_GATE` |
| `V2_M2_HUBER_C7__INDICES_ONLY__VETO_15_RENORM` | `INDICES_ONLY` | 1.0000 | +1109.0R | +59.5% | 13.45% | 4.43 | 0.1077 | +595.3R/4.32 | +513.7R/8.48 | 4.09 | 0.0962 | 4.21/6.55 | [-0.0133,+0.0163] | `PASS_DEPLOY_GATE` |
| `V2_M2_HUBER_C7__INDICES_ONLY__VETO_20_UNSCALED` | `INDICES_ONLY` | 0.8002 | +1044.0R | +55.3% | 12.67% | 4.36 | 0.1071 | +557.1R/4.23 | +486.9R/7.94 | 3.92 | 0.0935 | 3.99/6.02 | [-0.0226,+0.0106] | `FAIL_DEPLOY_GATE` |
| `V2_M2_HUBER_MS15__ALL_60__SIZE_CONT` | `ALL_60` | 1.0000 | +1048.0R | +55.6% | 13.21% | 4.21 | 0.1084 | +547.9R/3.98 | +500.1R/8.98 | 3.87 | 0.0966 | 3.94/6.78 | [-0.0070,+0.0147] | `FAIL_DEPLOY_GATE` |
| `V2_M2_HUBER_MS15__ALL_60__VETO_15_RENORM` | `ALL_60` | 1.0000 | +1198.5R | +65.5% | 14.98% | 4.37 | 0.1054 | +641.9R/4.25 | +556.6R/8.84 | 3.87 | 0.0923 | 4.08/6.47 | [-0.0196,+0.0270] | `FAIL_DEPLOY_GATE` |
| `V2_M2_HUBER_MS15__ALL_60__VETO_20_UNSCALED` | `ALL_60` | 0.8000 | +1031.0R | +54.5% | 12.78% | 4.26 | 0.1083 | +528.0R/3.92 | +503.0R/9.95 | 3.81 | 0.0942 | 3.87/6.80 | [-0.0160,+0.0396] | `FAIL_DEPLOY_GATE` |
| `V2_M3_MONOGAM_C7__ALL_60__SIZE_CONT` | `ALL_60` | 1.0000 | +1066.8R | +56.8% | 12.22% | 4.64 | 0.1064 | +574.6R/4.55 | +492.2R/7.52 | 4.30 | 0.0951 | 4.53/5.61 | [-0.0244,+0.0099] | `FAIL_DEPLOY_GATE` |
| `V2_M3_MONOGAM_C7__ALL_60__VETO_15_RENORM` | `ALL_60` | 1.0000 | +1194.9R | +65.3% | 9.18% | 7.12 | 0.1157 | +636.5R/6.87 | +558.4R/7.87 | 5.43 | 0.1072 | 5.46/5.83 | [-0.0346,+0.0379] | `FAIL_DEPLOY_GATE` |
| `V2_M3_MONOGAM_C7__ALL_60__VETO_20_UNSCALED` | `ALL_60` | 0.8000 | +1015.3R | +53.5% | 8.78% | 6.10 | 0.1222 | +562.2R/6.19 | +453.1R/7.17 | 4.33 | 0.1051 | 4.55/5.02 | [-0.0314,+0.0574] | `FAIL_DEPLOY_GATE` |
| `V2_M3_MONOGAM_C7__INDICES_ONLY__SIZE_CONT` | `INDICES_ONLY` | 1.0000 | +1066.8R | +56.8% | 12.20% | 4.65 | 0.1070 | +573.5R/4.55 | +493.3R/8.06 | 4.30 | 0.0950 | 4.52/6.02 | [-0.0095,+0.0092] | `FAIL_DEPLOY_GATE` |
| `V2_M3_MONOGAM_C7__INDICES_ONLY__VETO_15_RENORM` | `INDICES_ONLY` | 1.0000 | +1069.4R | +56.9% | 12.63% | 4.50 | 0.1057 | +567.6R/4.33 | +501.7R/8.23 | 3.67 | 0.0912 | 3.67/6.17 | [-0.0362,+0.0173] | `FAIL_DEPLOY_GATE` |
| `V2_M3_MONOGAM_C7__INDICES_ONLY__VETO_20_UNSCALED` | `INDICES_ONLY` | 0.8000 | +1005.0R | +52.7% | 12.27% | 4.30 | 0.1060 | +521.8R/4.03 | +483.2R/7.86 | 3.86 | 0.0973 | 3.89/6.13 | [-0.0426,+0.0054] | `FAIL_DEPLOY_GATE` |

## 4. `GER40` Cap=1 Overlay Headline & Top Candidates (`v52_60_ger40cap1_shield24_ccy4`, `scale_1x_025pct`)

| Candidate ID | 1x HO R | 1x HO DD | 1x HO Calmar | 1x HO Sh | 1x E1 / E2 Cal | s13x HO Cal | s13x HO Sh | s13x E1 / E2 Cal | Gate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `V2_M0_BASELINE_60` | +1063.8R | 11.74% | 4.82 | 0.1119 | 4.62/8.25 | 4.08 | 0.0987 | 4.12/6.34 | `BASELINE` |
| `V2_M0_BASELINE_55_NOGER40` | +1000.1R | 9.51% | 5.52 | 0.1145 | 5.29/7.63 | 4.70 | 0.1006 | 4.78/5.83 | `BASELINE` |
| `V2_M1_RWLOG_M12__ALL_60__VETO_15_RENORM` | +1163.8R | 7.58% | 8.33 | 0.1164 | 7.84/9.03 | 6.08 | 0.1034 | 7.30/5.92 | `FAIL_DEPLOY_GATE` |
| `V2_M3_MONOGAM_C7__ALL_60__VETO_15_RENORM` | +1200.1R | 8.80% | 7.48 | 0.1211 | 7.25/7.89 | 5.51 | 0.1125 | 5.44/6.01 | `FAIL_DEPLOY_GATE` |
| `V2_M1_RWLOG_M12__ALL_60__VETO_20_UNSCALED` | +954.8R | 7.09% | 7.00 | 0.1182 | 6.54/9.29 | 5.63 | 0.1043 | 6.67/5.39 | `FAIL_DEPLOY_GATE` |
| `V2_M1_RWLOG_C7__ALL_60__VETO_20_UNSCALED` | +949.6R | 7.68% | 6.42 | 0.1178 | 5.55/9.46 | 4.74 | 0.1022 | 5.55/4.96 | `FAIL_DEPLOY_GATE` |
| `V2_M3_MONOGAM_C7__ALL_60__VETO_20_UNSCALED` | +1006.5R | 8.78% | 6.03 | 0.1262 | 6.01/7.25 | 4.26 | 0.1084 | 4.46/4.99 | `FAIL_DEPLOY_GATE` |
| `V2_M1_RWLOG_C7__ALL_60__VETO_15_RENORM` | +1154.7R | 11.42% | 5.48 | 0.1158 | 5.11/8.59 | 4.87 | 0.1061 | 4.77/5.78 | `FAIL_DEPLOY_GATE` |
| `V2_M1_RWLOG_C7__INDICES_ONLY__VETO_15_RENORM` | +1117.7R | 11.30% | 5.33 | 0.1169 | 4.89/9.19 | 4.38 | 0.1012 | 4.15/6.95 | `PASS_DEPLOY_GATE` |
| `V2_M2_HUBER_M12__INDICES_ONLY__VETO_15_RENORM` | +1079.2R | 10.87% | 5.30 | 0.1151 | 4.99/8.55 | 4.68 | 0.1021 | 4.80/6.23 | `FAIL_DEPLOY_GATE` |

## 5. Blind Holdout `1x` Discrimination by Asset Class & `GER40` Alone

| Model Spec Key | Slice | Trades | ROC-AUC | Spearman IC | D1 Mean R | D10 Mean R | D10-D1 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `V2_M1_RWLOG_C7__ALL_60` | `routed_all` | 13,643 | 0.5213 | +0.0384 | +0.0977 | +0.2480 | +0.1503 |
| `V2_M1_RWLOG_C7__ALL_60` | `forex` | 9,370 | 0.5244 | +0.0463 | +0.0793 | +0.2640 | +0.1846 |
| `V2_M1_RWLOG_C7__ALL_60` | `indices` | 3,785 | 0.5175 | +0.0243 | -0.0324 | +0.2111 | +0.2434 |
| `V2_M1_RWLOG_C7__ALL_60` | `metals` | 488 | 0.4893 | -0.0153 | +0.0507 | -0.0517 | -0.1025 |
| `V2_M1_RWLOG_C7__ALL_60` | `GER40` | 2,025 | 0.5226 | +0.0294 | -0.1935 | +0.2549 | +0.4483 |
| `V2_M1_RWLOG_C7__INDICES_ONLY` | `routed_all` | 3,785 | 0.5249 | +0.0326 | +0.0721 | +0.1597 | +0.0876 |
| `V2_M1_RWLOG_C7__INDICES_ONLY` | `indices` | 3,785 | 0.5249 | +0.0326 | +0.0721 | +0.1597 | +0.0876 |
| `V2_M1_RWLOG_C7__INDICES_ONLY` | `GER40` | 2,025 | 0.5303 | +0.0444 | +0.0983 | +0.2004 | +0.1021 |
| `V2_M1_RWLOG_M12__ALL_60` | `routed_all` | 13,643 | 0.5170 | +0.0154 | +0.1024 | +0.2616 | +0.1592 |
| `V2_M1_RWLOG_M12__ALL_60` | `forex` | 9,370 | 0.5164 | +0.0190 | +0.0917 | +0.3055 | +0.2138 |
| `V2_M1_RWLOG_M12__ALL_60` | `indices` | 3,785 | 0.5258 | +0.0252 | +0.0508 | +0.1037 | +0.0528 |
| `V2_M1_RWLOG_M12__ALL_60` | `metals` | 488 | 0.4934 | -0.0215 | +0.4480 | +0.0554 | -0.3925 |
| `V2_M1_RWLOG_M12__ALL_60` | `GER40` | 2,025 | 0.5241 | +0.0370 | -0.0429 | +0.1054 | +0.1483 |
| `V2_M2_HUBER_C7__ALL_60` | `routed_all` | 13,643 | 0.5177 | +0.0212 | +0.1308 | +0.2764 | +0.1456 |
| `V2_M2_HUBER_C7__ALL_60` | `forex` | 9,370 | 0.5244 | +0.0300 | +0.0608 | +0.3489 | +0.2880 |
| `V2_M2_HUBER_C7__ALL_60` | `indices` | 3,785 | 0.5052 | +0.0013 | +0.2261 | +0.1778 | -0.0483 |
| `V2_M2_HUBER_C7__ALL_60` | `metals` | 488 | 0.4564 | -0.0814 | +0.4744 | +0.1202 | -0.3542 |
| `V2_M2_HUBER_C7__ALL_60` | `GER40` | 2,025 | 0.4963 | -0.0092 | +0.1390 | +0.2297 | +0.0907 |
| `V2_M2_HUBER_C7__INDICES_ONLY` | `routed_all` | 3,785 | 0.5245 | +0.0319 | +0.1092 | +0.1780 | +0.0687 |
| `V2_M2_HUBER_C7__INDICES_ONLY` | `indices` | 3,785 | 0.5245 | +0.0319 | +0.1092 | +0.1780 | +0.0687 |
| `V2_M2_HUBER_C7__INDICES_ONLY` | `GER40` | 2,025 | 0.5284 | +0.0446 | -0.0575 | +0.1763 | +0.2337 |
| `V2_M2_HUBER_M12__ALL_60` | `routed_all` | 13,643 | 0.5220 | +0.0323 | +0.1208 | +0.2094 | +0.0887 |
| `V2_M2_HUBER_M12__ALL_60` | `forex` | 9,370 | 0.5286 | +0.0415 | +0.0466 | +0.2040 | +0.1574 |
| `V2_M2_HUBER_M12__ALL_60` | `indices` | 3,785 | 0.5106 | +0.0131 | +0.2021 | +0.1712 | -0.0309 |
| `V2_M2_HUBER_M12__ALL_60` | `metals` | 488 | 0.4521 | -0.0845 | +0.3294 | +0.0063 | -0.3231 |
| `V2_M2_HUBER_M12__ALL_60` | `GER40` | 2,025 | 0.4957 | -0.0051 | +0.1701 | +0.1091 | -0.0610 |
| `V2_M2_HUBER_M12__INDICES_ONLY` | `routed_all` | 3,785 | 0.5252 | +0.0174 | +0.0379 | +0.1534 | +0.1155 |
| `V2_M2_HUBER_M12__INDICES_ONLY` | `indices` | 3,785 | 0.5252 | +0.0174 | +0.0379 | +0.1534 | +0.1155 |
| `V2_M2_HUBER_M12__INDICES_ONLY` | `GER40` | 2,025 | 0.5243 | +0.0283 | -0.0122 | +0.1583 | +0.1705 |
| `V2_M2_HUBER_MS15__ALL_60` | `routed_all` | 13,643 | 0.5308 | +0.0424 | +0.1988 | +0.2109 | +0.0121 |
| `V2_M2_HUBER_MS15__ALL_60` | `forex` | 9,370 | 0.5336 | +0.0428 | +0.1955 | +0.2307 | +0.0352 |
| `V2_M2_HUBER_MS15__ALL_60` | `indices` | 3,785 | 0.5260 | +0.0428 | +0.1651 | +0.1699 | +0.0048 |
| `V2_M2_HUBER_MS15__ALL_60` | `metals` | 488 | 0.4919 | -0.0177 | +0.3024 | +0.3646 | +0.0623 |
| `V2_M2_HUBER_MS15__ALL_60` | `GER40` | 2,025 | 0.5168 | +0.0399 | +0.1920 | +0.0878 | -0.1042 |
| `V2_M3_MONOGAM_C7__ALL_60` | `routed_all` | 13,643 | 0.5152 | +0.0208 | +0.1384 | +0.2195 | +0.0811 |
| `V2_M3_MONOGAM_C7__ALL_60` | `forex` | 9,370 | 0.5208 | +0.0372 | +0.1635 | +0.2722 | +0.1088 |
| `V2_M3_MONOGAM_C7__ALL_60` | `indices` | 3,785 | 0.5025 | -0.0221 | +0.0787 | +0.0743 | -0.0043 |
| `V2_M3_MONOGAM_C7__ALL_60` | `metals` | 488 | 0.5009 | +0.0048 | -0.0662 | +0.1918 | +0.2580 |
| `V2_M3_MONOGAM_C7__ALL_60` | `GER40` | 2,025 | 0.4968 | -0.0103 | -0.0339 | +0.0015 | +0.0354 |
| `V2_M3_MONOGAM_C7__INDICES_ONLY` | `routed_all` | 3,785 | 0.5239 | +0.0065 | +0.1587 | +0.0725 | -0.0861 |
| `V2_M3_MONOGAM_C7__INDICES_ONLY` | `indices` | 3,785 | 0.5239 | +0.0065 | +0.1587 | +0.0725 | -0.0861 |
| `V2_M3_MONOGAM_C7__INDICES_ONLY` | `GER40` | 2,025 | 0.5316 | +0.0479 | +0.0520 | +0.1068 | +0.0548 |

## 6. Rolling 5-Day Prop Challenge (`+8%` P1 / `+5%` P2, `5%` Daily / `10%` Static Max DD)

| Label | Pass | Window | Profile | Starts | Pass % | Blowup % | Med Days | p90 Days | Worst DD % |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `v52_60_nonov_shield24_ccy4::V2_M0_BASELINE_55_NOGER40 (baseline)` | `1x` | `full_10yr` | 0.25%/R (div=3.0) | 922 | 94.47% | 0.00% | 85.3d | 211.8d | 9.53% |
| `v52_60_nonov_shield24_ccy4::V2_M0_BASELINE_55_NOGER40 (baseline)` | `1x` | `full_10yr` | 0.50%/R (div=1.5) | 922 | 84.38% | 13.45% | 41.9d | 115.8d | 12.78% |
| `v52_60_nonov_shield24_ccy4::V2_M0_BASELINE_55_NOGER40 (baseline)` | `1x` | `holdout_only` | 0.25%/R (div=3.0) | 422 | 88.39% | 0.00% | 119.8d | 365.6d | 9.33% |
| `v52_60_nonov_shield24_ccy4::V2_M0_BASELINE_55_NOGER40 (baseline)` | `1x` | `holdout_only` | 0.50%/R (div=1.5) | 422 | 77.25% | 18.25% | 57.8d | 193.6d | 12.58% |
| `v52_60_nonov_shield24_ccy4::V2_M0_BASELINE_55_NOGER40 (baseline)` | `stress13x` | `full_10yr` | 0.25%/R (div=3.0) | 922 | 93.60% | 0.00% | 99.6d | 284.6d | 9.81% |
| `v52_60_nonov_shield24_ccy4::V2_M0_BASELINE_55_NOGER40 (baseline)` | `stress13x` | `full_10yr` | 0.50%/R (div=1.5) | 922 | 76.68% | 21.04% | 44.6d | 137.6d | 12.14% |
| `v52_60_nonov_shield24_ccy4::V2_M0_BASELINE_55_NOGER40 (baseline)` | `stress13x` | `holdout_only` | 0.25%/R (div=3.0) | 422 | 86.97% | 0.00% | 136.7d | 377.6d | 9.54% |
| `v52_60_nonov_shield24_ccy4::V2_M0_BASELINE_55_NOGER40 (baseline)` | `stress13x` | `holdout_only` | 0.50%/R (div=1.5) | 422 | 69.19% | 25.36% | 60.6d | 238.3d | 12.44% |
| `v52_60_nonov_shield24_ccy4::V2_M0_BASELINE_60 (baseline)` | `1x` | `full_10yr` | 0.25%/R (div=3.0) | 924 | 93.40% | 1.73% | 76.5d | 159.7d | 10.22% |
| `v52_60_nonov_shield24_ccy4::V2_M0_BASELINE_60 (baseline)` | `1x` | `full_10yr` | 0.50%/R (div=1.5) | 924 | 78.90% | 19.81% | 36.7d | 86.8d | 11.39% |
| `v52_60_nonov_shield24_ccy4::V2_M0_BASELINE_60 (baseline)` | `1x` | `holdout_only` | 0.25%/R (div=3.0) | 422 | 81.52% | 6.87% | 113.3d | 219.2d | 11.19% |
| `v52_60_nonov_shield24_ccy4::V2_M0_BASELINE_60 (baseline)` | `1x` | `holdout_only` | 0.50%/R (div=1.5) | 422 | 77.96% | 17.54% | 55.3d | 132.5d | 12.74% |
| `v52_60_nonov_shield24_ccy4::V2_M0_BASELINE_60 (baseline)` | `stress13x` | `full_10yr` | 0.25%/R (div=3.0) | 924 | 92.75% | 1.30% | 86.8d | 211.0d | 11.55% |
| `v52_60_nonov_shield24_ccy4::V2_M0_BASELINE_60 (baseline)` | `stress13x` | `full_10yr` | 0.50%/R (div=1.5) | 924 | 71.75% | 26.84% | 38.1d | 88.5d | 10.92% |
| `v52_60_nonov_shield24_ccy4::V2_M0_BASELINE_60 (baseline)` | `stress13x` | `holdout_only` | 0.25%/R (div=3.0) | 422 | 82.46% | 4.50% | 134.4d | 235.8d | 11.55% |
| `v52_60_nonov_shield24_ccy4::V2_M0_BASELINE_60 (baseline)` | `stress13x` | `holdout_only` | 0.50%/R (div=1.5) | 422 | 70.62% | 23.93% | 55.4d | 150.3d | 12.30% |
| `v52_60_ger40cap1_shield24_ccy4::V2_M0_BASELINE_60 (baseline_ger40cap1)` | `1x` | `full_10yr` | 0.25%/R (div=3.0) | 924 | 93.72% | 1.30% | 77.7d | 171.6d | 11.07% |
| `v52_60_ger40cap1_shield24_ccy4::V2_M0_BASELINE_60 (baseline_ger40cap1)` | `1x` | `full_10yr` | 0.50%/R (div=1.5) | 924 | 82.79% | 15.58% | 39.5d | 90.4d | 12.41% |
| `v52_60_ger40cap1_shield24_ccy4::V2_M0_BASELINE_60 (baseline_ger40cap1)` | `1x` | `holdout_only` | 0.25%/R (div=3.0) | 422 | 83.65% | 4.74% | 111.6d | 239.6d | 11.07% |
| `v52_60_ger40cap1_shield24_ccy4::V2_M0_BASELINE_60 (baseline_ger40cap1)` | `1x` | `holdout_only` | 0.50%/R (div=1.5) | 422 | 77.73% | 17.77% | 57.1d | 143.3d | 12.68% |
| `v52_60_ger40cap1_shield24_ccy4::V2_M0_BASELINE_60 (baseline_ger40cap1)` | `stress13x` | `full_10yr` | 0.25%/R (div=3.0) | 924 | 92.42% | 1.19% | 87.6d | 238.3d | 11.21% |
| `v52_60_ger40cap1_shield24_ccy4::V2_M0_BASELINE_60 (baseline_ger40cap1)` | `stress13x` | `full_10yr` | 0.50%/R (div=1.5) | 924 | 75.76% | 22.73% | 40.6d | 93.3d | 12.83% |
| `v52_60_ger40cap1_shield24_ccy4::V2_M0_BASELINE_60 (baseline_ger40cap1)` | `stress13x` | `holdout_only` | 0.25%/R (div=3.0) | 422 | 83.41% | 3.55% | 124.7d | 264.3d | 11.21% |
| `v52_60_ger40cap1_shield24_ccy4::V2_M0_BASELINE_60 (baseline_ger40cap1)` | `stress13x` | `holdout_only` | 0.50%/R (div=1.5) | 422 | 77.73% | 16.82% | 64.1d | 160.9d | 12.53% |
| `v52_60_nonov_shield24_ccy4::V2_M2_HUBER_MS15__ALL_60__SIZE_CONT (disc_top_ALL_60)` | `1x` | `full_10yr` | 0.25%/R (div=3.0) | 924 | 94.26% | 1.52% | 76.8d | 182.6d | 10.59% |
| `v52_60_nonov_shield24_ccy4::V2_M2_HUBER_MS15__ALL_60__SIZE_CONT (disc_top_ALL_60)` | `1x` | `full_10yr` | 0.50%/R (div=1.5) | 924 | 79.00% | 19.26% | 36.4d | 92.1d | 12.14% |
| `v52_60_nonov_shield24_ccy4::V2_M2_HUBER_MS15__ALL_60__SIZE_CONT (disc_top_ALL_60)` | `1x` | `holdout_only` | 0.25%/R (div=3.0) | 422 | 80.09% | 7.58% | 113.3d | 213.8d | 11.50% |
| `v52_60_nonov_shield24_ccy4::V2_M2_HUBER_MS15__ALL_60__SIZE_CONT (disc_top_ALL_60)` | `1x` | `holdout_only` | 0.50%/R (div=1.5) | 422 | 75.59% | 18.96% | 53.6d | 125.6d | 12.98% |
| `v52_60_nonov_shield24_ccy4::V2_M2_HUBER_MS15__ALL_60__SIZE_CONT (disc_top_ALL_60)` | `stress13x` | `full_10yr` | 0.25%/R (div=3.0) | 924 | 93.29% | 1.62% | 86.3d | 208.3d | 11.54% |
| `v52_60_nonov_shield24_ccy4::V2_M2_HUBER_MS15__ALL_60__SIZE_CONT (disc_top_ALL_60)` | `stress13x` | `full_10yr` | 0.50%/R (div=1.5) | 924 | 73.27% | 25.76% | 37.8d | 87.9d | 11.02% |
| `v52_60_nonov_shield24_ccy4::V2_M2_HUBER_MS15__ALL_60__SIZE_CONT (disc_top_ALL_60)` | `stress13x` | `holdout_only` | 0.25%/R (div=3.0) | 422 | 81.04% | 5.21% | 124.8d | 227.4d | 11.54% |
| `v52_60_nonov_shield24_ccy4::V2_M2_HUBER_MS15__ALL_60__SIZE_CONT (disc_top_ALL_60)` | `stress13x` | `holdout_only` | 0.50%/R (div=1.5) | 422 | 68.72% | 24.64% | 57.3d | 149.5d | 12.26% |
| `v52_60_nonov_shield24_ccy4::V2_M2_HUBER_M12__INDICES_ONLY__SIZE_CONT (disc_top_INDICES_ONLY)` | `1x` | `full_10yr` | 0.25%/R (div=3.0) | 924 | 93.94% | 1.19% | 76.2d | 168.2d | 11.48% |
| `v52_60_nonov_shield24_ccy4::V2_M2_HUBER_M12__INDICES_ONLY__SIZE_CONT (disc_top_INDICES_ONLY)` | `1x` | `full_10yr` | 0.50%/R (div=1.5) | 924 | 79.44% | 19.26% | 37.6d | 88.7d | 11.31% |
| `v52_60_nonov_shield24_ccy4::V2_M2_HUBER_M12__INDICES_ONLY__SIZE_CONT (disc_top_INDICES_ONLY)` | `1x` | `holdout_only` | 0.25%/R (div=3.0) | 422 | 81.52% | 6.87% | 113.6d | 220.3d | 11.48% |
| `v52_60_nonov_shield24_ccy4::V2_M2_HUBER_M12__INDICES_ONLY__SIZE_CONT (disc_top_INDICES_ONLY)` | `1x` | `holdout_only` | 0.50%/R (div=1.5) | 422 | 76.78% | 18.72% | 54.4d | 139.2d | 12.05% |
| `v52_60_nonov_shield24_ccy4::V2_M2_HUBER_M12__INDICES_ONLY__SIZE_CONT (disc_top_INDICES_ONLY)` | `stress13x` | `full_10yr` | 0.25%/R (div=3.0) | 924 | 92.86% | 1.19% | 87.2d | 214.1d | 10.77% |
| `v52_60_nonov_shield24_ccy4::V2_M2_HUBER_M12__INDICES_ONLY__SIZE_CONT (disc_top_INDICES_ONLY)` | `stress13x` | `full_10yr` | 0.50%/R (div=1.5) | 924 | 74.13% | 24.46% | 40.3d | 97.7d | 10.64% |
| `v52_60_nonov_shield24_ccy4::V2_M2_HUBER_M12__INDICES_ONLY__SIZE_CONT (disc_top_INDICES_ONLY)` | `stress13x` | `holdout_only` | 0.25%/R (div=3.0) | 422 | 83.41% | 3.55% | 139.6d | 255.9d | 10.77% |
| `v52_60_nonov_shield24_ccy4::V2_M2_HUBER_M12__INDICES_ONLY__SIZE_CONT (disc_top_INDICES_ONLY)` | `stress13x` | `holdout_only` | 0.50%/R (div=1.5) | 422 | 68.72% | 25.83% | 58.0d | 156.9d | 10.54% |
| `v52_60_nonov_shield24_ccy4::V2_M1_RWLOG_M12__ALL_60__VETO_15_RENORM (post_hoc_holdout_top_calmar)` | `1x` | `full_10yr` | 0.25%/R (div=3.0) | 924 | 95.89% | 0.00% | 73.5d | 187.4d | 9.81% |
| `v52_60_nonov_shield24_ccy4::V2_M1_RWLOG_M12__ALL_60__VETO_15_RENORM (post_hoc_holdout_top_calmar)` | `1x` | `full_10yr` | 0.50%/R (div=1.5) | 924 | 72.19% | 26.41% | 33.6d | 96.3d | 12.26% |
| `v52_60_nonov_shield24_ccy4::V2_M1_RWLOG_M12__ALL_60__VETO_15_RENORM (post_hoc_holdout_top_calmar)` | `1x` | `holdout_only` | 0.25%/R (div=3.0) | 422 | 90.52% | 0.00% | 110.9d | 220.3d | 7.83% |
| `v52_60_nonov_shield24_ccy4::V2_M1_RWLOG_M12__ALL_60__VETO_15_RENORM (post_hoc_holdout_top_calmar)` | `1x` | `holdout_only` | 0.50%/R (div=1.5) | 422 | 74.41% | 22.04% | 50.1d | 135.4d | 11.52% |
| `v52_60_nonov_shield24_ccy4::V2_M1_RWLOG_M12__ALL_60__VETO_15_RENORM (post_hoc_holdout_top_calmar)` | `stress13x` | `full_10yr` | 0.25%/R (div=3.0) | 924 | 93.29% | 1.84% | 76.6d | 170.5d | 10.27% |
| `v52_60_nonov_shield24_ccy4::V2_M1_RWLOG_M12__ALL_60__VETO_15_RENORM (post_hoc_holdout_top_calmar)` | `stress13x` | `full_10yr` | 0.50%/R (div=1.5) | 924 | 68.94% | 30.19% | 35.3d | 86.3d | 12.30% |
| `v52_60_nonov_shield24_ccy4::V2_M1_RWLOG_M12__ALL_60__VETO_15_RENORM (post_hoc_holdout_top_calmar)` | `stress13x` | `holdout_only` | 0.25%/R (div=3.0) | 422 | 88.86% | 0.00% | 116.8d | 234.2d | 9.17% |
| `v52_60_nonov_shield24_ccy4::V2_M1_RWLOG_M12__ALL_60__VETO_15_RENORM (post_hoc_holdout_top_calmar)` | `stress13x` | `holdout_only` | 0.50%/R (div=1.5) | 422 | 67.77% | 28.44% | 51.9d | 139.1d | 12.56% |
