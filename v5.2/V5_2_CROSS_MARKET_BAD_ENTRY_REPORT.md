# Wave 11 v5.2 Cross-Symbol Anticipation & Bad-Entry Report

> [!NOTE]
> **Strict Causality, Quarantine & Zero Geometry Leakage**: Every `CROSS_BAR_16` feature joins strictly completed peer bars (`bar_close_ms <= entry_time_ms`) with a 4-hour staleness guard (`14,400,000 ms`, emitting `NaN` when stale). `PEER_SL_2` isolates Discovery (`is_holdout == 0`) strictly from Holdout. All Track A veto rules and Track B models are frozen on `1x` Discovery only (4 era-blocked purged CV folds, 7-day embargo). Zero bare currency symbols and zero excluded-symbol tokens appear in exported files.

- **Deployment Gate (`v52_60_nonov_shield24_ccy4`)**: `PASS_DEPLOY_GATE: W11_RWLOG_XC8__INDICES_ONLY__VETO_15_RENORM, W11_RWLOG_COMB_C7_XC8__ALL_60__VETO_15_RENORM`
- **Passes**: `1x, stress13x` | **Runtime**: `268.74s` | **Peak RAM**: `613.8 MB`
- **Peer Freshness Coverage (`1x` overall)**: `99.58%`
- **M10 v2 Winner Parity Audit**: `checked=True passed=True dCal1x=0.0 dR1x=0.0`
- **Artifacts**: [V52_CROSS_MARKET_BAD_ENTRY_REPORT.json](cross_market/V52_CROSS_MARKET_BAD_ENTRY_REPORT.json) | [CROSS_MARKET_VETO_RULES.json](cross_market/CROSS_MARKET_VETO_RULES.json)

## 1. Track A — Repeatable Per-Cluster & Per-Symbol Bad-Entry Rules

- **Holdout Verdict Counts**: `{'CONFIRMED_HO_REPEATABLE': 12, 'PARTIAL_HO': 17, 'FAILED_HO_OVERFIT': 19}`

### 1a. Per-Cluster Rules (Discovery-Frozen -> Single-Shot Blind Holdout)

| Cluster | Rule ID | Expression | Disc dExpR (OOF+) | HO 1x Flagged | HO 1x SL Avoided | HO 1x InstBad Avoided | HO 1x dExpR | HO s13x dExpR | Verdict |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `ASIA_INDEX` | `CLUSTER_ASIA_INDEX_R1` | `peer_ofi_agree_15m <= -0.0320 AND peer_agree_ret_24h >= 0.9088` | +0.0344 (3/4) | 20 (3.9%) | 5.1% | 1.9% | +0.0242 | +0.0231 | `CONFIRMED_HO_REPEATABLE` |
| `ASIA_INDEX` | `CLUSTER_ASIA_INDEX_R2` | `peer_ofi_agree_15m <= -0.0320 AND peer_breadth_1h >= 1.0000` | +0.0325 (3/4) | 31 (6.0%) | 5.1% | 5.6% | +0.0039 | +0.0040 | `PARTIAL_HO` |
| `JPY_CROSSES` | `CLUSTER_JPY_CROSSES_R1` | `peer_spread_stress >= 1.0193 AND peer_vol_regime >= 1.1068` | +0.0135 (4/4) | 577 (8.1%) | 7.2% | 6.3% | -0.0091 | -0.0092 | `FAILED_HO_OVERFIT` |
| `JPY_CROSSES` | `CLUSTER_JPY_CROSSES_R2` | `peer_spread_stress >= 1.0381 AND peer_vol_regime >= 1.1068` | +0.0131 (4/4) | 477 (6.7%) | 6.1% | 5.3% | -0.0048 | -0.0050 | `FAILED_HO_OVERFIT` |
| `JPY_CROSSES` | `CLUSTER_JPY_CROSSES_R3` | `peer_vol_regime >= 1.1384 AND lead_lag_div_4h <= -0.8395` | +0.0093 (3/4) | 278 (3.9%) | 3.6% | 2.6% | -0.0017 | -0.0017 | `FAILED_HO_OVERFIT` |
| `USD_MAJORS` | `CLUSTER_USD_MAJORS_R1` | `peer_ofi_agree_15m >= 0.0249 AND peer_jump_stress <= 0.0933` | +0.0134 (3/4) | 112 (5.0%) | 4.9% | 4.8% | -0.0076 | -0.0074 | `FAILED_HO_OVERFIT` |
| `USD_MAJORS` | `CLUSTER_USD_MAJORS_R2` | `peer_ofi_agree_15m >= 0.0249 AND cross_corr_shift <= -0.0600` | +0.0128 (3/4) | 116 (5.1%) | 5.1% | 4.1% | -0.0069 | -0.0029 | `PARTIAL_HO` |
| `USD_MAJORS` | `CLUSTER_USD_MAJORS_R3` | `peer_ofi_agree_15m >= 0.0205 AND peer_spread_stress >= 1.0338` | +0.0114 (3/4) | 88 (3.9%) | 4.2% | 4.4% | -0.0060 | -0.0051 | `PARTIAL_HO` |
| `GOLD` | `CLUSTER_GOLD_R1` | `lead_lag_div_1h <= -1.3418 AND cross_corr_shift <= -0.0922` | +0.0360 (4/4) | 33 (6.8%) | 9.3% | 9.9% | +0.0467 | +0.0457 | `CONFIRMED_HO_REPEATABLE` |

### 1b. Per-Symbol Best Repeatable Bad-Entry Rule Summary (All 15 Active Symbols)

| Symbol | Cluster | Best Rule ID | Expression | HO 1x Flagged | -1R SL Avoided | Instant-Bad Avoided | HO 1x dExpR | HO 1x R Avoided | HO s13x dExpR | Verdict |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `AUDJPY` | `JPY_CROSSES` | `SYM_AUDJPY_R2` | `smt_nonconfirm_4h >= 0.4178 AND lead_lag_div_1h <= -0.8520` | 73 (13.5%) | 14.7% | 14.6% | +0.0391 | +5.43R | +0.0367 | `CONFIRMED_HO_REPEATABLE` |
| `AUDUSD` | `USD_MAJORS` | `SYM_AUDUSD_R2` | `peer_spread_stress >= 1.0633` | 19 (18.8%) | 21.6% | 25.0% | +0.0596 | +2.68R | +0.0667 | `CONFIRMED_HO_REPEATABLE` |
| `DJI30` | `US_INDICES` | `SYM_DJI30_R2` | `cross_corr_shift <= -0.0494 AND lead_lag_div_4h <= -0.5881` | 18 (4.4%) | 4.4% | 5.4% | -0.0049 | -6.13R | -0.0051 | `PARTIAL_HO` |
| `EURJPY` | `JPY_CROSSES` | `SYM_EURJPY_R2` | `peer_vol_regime >= 1.1046 AND lead_lag_div_4h <= -0.8117` | 286 (5.7%) | 5.8% | 4.5% | +0.0040 | -23.12R | +0.0033 | `CONFIRMED_HO_REPEATABLE` |
| `EURUSD` | `USD_MAJORS` | `SYM_EURUSD_R2` | `cross_corr_shift <= -0.0780` | 200 (17.1%) | 18.4% | 16.8% | +0.0105 | -39.96R | +0.0096 | `PARTIAL_HO` |
| `FRXEUR` | `EU_INDICES` | `SYM_FRXEUR_R1` | `peer_vol_regime >= 1.2846` | 7 (11.5%) | 8.8% | 9.1% | -0.0199 | -3.23R | -0.0198 | `FAILED_HO_OVERFIT` |
| `GBPJPY` | `JPY_CROSSES` | `SYM_GBPJPY_R2` | `peer_agree_ret_1h >= 1.3390 AND lead_lag_div_1h >= 0.2005` | 134 (8.9%) | 9.7% | 11.4% | +0.0186 | +9.04R | +0.0186 | `CONFIRMED_HO_REPEATABLE` |
| `GBPUSD` | `USD_MAJORS` | `SYM_GBPUSD_R1` | `peer_ofi_agree_15m <= -0.0107` | 78 (21.0%) | 21.9% | 12.7% | +0.0172 | -5.97R | -0.0251 | `PARTIAL_HO` |
| `GER40` | `EU_INDICES` | `NONE` | `-` | 0 (0.0%) | 0.0% | 0.0% | +0.0000 | +0.00R | +0.0000 | `NO_DISCOVERY_RULE` |
| `HKXHKD` | `ASIA_INDEX` | `SYM_HKXHKD_R1` | `peer_ofi_agree_1h <= -0.0161 AND peer_breadth_1h >= 1.0000` | 31 (6.0%) | 6.8% | 7.4% | +0.0057 | -3.46R | +0.0060 | `CONFIRMED_HO_REPEATABLE` |
| `SPXUSD` | `US_INDICES` | `SYM_SPXUSD_R1` | `lead_lag_div_4h >= 0.3031 AND peer_breadth_4h >= 1.0000` | 33 (8.7%) | 6.8% | 3.1% | -0.0226 | -13.61R | -0.0247 | `FAILED_HO_OVERFIT` |
| `UKXGBP` | `EU_INDICES` | `SYM_UKXGBP_R1` | `peer_recent_sl_24h >= 1.0000 AND cross_corr_shift <= -0.0493` | 21 (5.3%) | 6.0% | 3.5% | +0.0033 | -2.39R | +0.0014 | `PARTIAL_HO` |
| `USDCAD` | `USD_MAJORS` | `SYM_USDCAD_R2` | `peer_spread_stress >= 1.0368` | 68 (17.4%) | 19.8% | 18.7% | +0.0351 | -5.93R | +0.0394 | `CONFIRMED_HO_REPEATABLE` |
| `USDCHF` | `USD_MAJORS` | `SYM_USDCHF_R1` | `peer_jump_stress <= 0.0956` | 56 (25.1%) | 28.3% | 30.0% | +0.0822 | +2.41R | +0.1441 | `CONFIRMED_HO_REPEATABLE` |
| `XAUUSD` | `GOLD` | `SYM_XAUUSD_R1` | `lead_lag_div_1h <= -1.3418 AND cross_corr_shift <= -0.0922` | 33 (6.8%) | 9.3% | 9.9% | +0.0467 | +15.71R | +0.0457 | `CONFIRMED_HO_REPEATABLE` |

## 2. Track B — White's Reality Check (Across All 30 Wave 11 Candidates Simultaneously)

| Overlay | Pass | K | T (wk) | V_obs | Boot p95 | Best Candidate | Best Weekly dR | p_WRC |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- | :---: | :---: |
| `v52_60_nonov_shield24_ccy4` | `1x` | 30 | 306 | +10.5882 | +7.5099 | `W11_HUBER_COMB_C7_XC8__ALL_60__VETO_15_RENORM` | +0.60528R | **0.0040** |
| `v52_60_nonov_shield24_ccy4` | `stress13x` | 30 | 306 | +9.4991 | +7.5581 | `W11_HUBER_COMB_C7_XC8__ALL_60__VETO_15_RENORM` | +0.54303R | **0.0090** |
| `v52_60_ger40cap1_shield24_ccy4` | `1x` | 30 | 306 | +10.6624 | +7.1563 | `W11_HUBER_COMB_C7_XC8__ALL_60__VETO_15_RENORM` | +0.60953R | **0.0015** |
| `v52_60_ger40cap1_shield24_ccy4` | `stress13x` | 30 | 306 | +9.4634 | +7.3003 | `W11_HUBER_COMB_C7_XC8__ALL_60__VETO_15_RENORM` | +0.54099R | **0.0080** |

## 3. Blind Holdout Leaderboard (`v52_60_nonov_shield24_ccy4`, `scale_1x_025pct` = `0.25%/R`, `USD 75` @ `USD 30k`)

| Candidate ID | Scope | 1x HO R | 1x HO DD | 1x HO Cal | 1x HO Sh | 1x E1 / E2 Cal | s13x HO R | s13x HO Cal | s13x HO Sh | s13x E1 / E2 Cal | 1x dCal CI95 | dCal vs M10W | Gate |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `W11_REF_BASELINE_60` | `ALL_60` | +1057.5R | 12.86% | 4.37 | 0.1072 | 4.20/8.13 | +941.5R | 3.97 | 0.0954 | 4.10/6.18 | [+0.00,+0.00] | -1.04 | `REFERENCE` |
| `W11_REF_M10_V2_WINNER` | `INDICES_ONLY` | +1127.1R | 11.25% | 5.41 | 0.1133 | 5.00/9.22 | +975.5R | 4.55 | 0.0996 | 4.37/7.06 | [+0.00,+0.00] | +0.00 | `REFERENCE` |
| `W11_RULE_CLUSTER_VETO__UNSCALED` | `ALL_60` | +1021.6R | 10.52% | 5.12 | 0.1079 | 5.15/7.63 | +913.6R | 4.63 | 0.0965 | 4.96/5.88 | [-5.28,+13.05] | -0.29 | `FAIL_DEPLOY_GATE` |
| `W11_RULE_CLUSTER_VETO__RENORM` | `ALL_60` | +1072.4R | 10.91% | 5.24 | 0.1077 | 5.27/7.61 | +958.3R | 4.71 | 0.0963 | 5.05/5.86 | [-5.51,+12.69] | -0.17 | `FAIL_DEPLOY_GATE` |
| `W11_RWLOG_XC8__ALL_60__VETO_15_RENORM` | `ALL_60` | +1113.0R | 13.35% | 4.47 | 0.1059 | 3.98/9.21 | +962.5R | 3.75 | 0.0917 | 3.52/6.50 | [-19.73,+9.08] | -0.94 | `FAIL_DEPLOY_GATE` |
| `W11_RWLOG_XC8__ALL_60__VETO_20_UNSCALED` | `ALL_60` | +894.3R | 11.25% | 4.07 | 0.1056 | 3.53/8.49 | +766.9R | 3.42 | 0.0905 | 3.06/6.60 | [-18.54,+8.53] | -1.34 | `FAIL_DEPLOY_GATE` |
| `W11_RWLOG_XC8__ALL_60__SIZE_CONT` | `ALL_60` | +1055.6R | 13.83% | 4.05 | 0.1065 | 3.72/8.04 | +936.6R | 3.58 | 0.0945 | 3.52/6.39 | [-8.47,+3.71] | -1.36 | `FAIL_DEPLOY_GATE` |
| `W11_RWLOG_XC8__INDICES_ONLY__VETO_15_RENORM` | `INDICES_ONLY` | +1114.0R | 12.01% | 4.99 | 0.1100 | 4.79/8.69 | +981.7R | 4.37 | 0.0970 | 4.48/6.58 | [-10.11,+4.97] | -0.42 | `PASS_DEPLOY_GATE` |
| `W11_RWLOG_XC8__INDICES_ONLY__VETO_20_UNSCALED` | `INDICES_ONLY` | +1023.4R | 12.11% | 4.45 | 0.1076 | 4.24/7.91 | +900.6R | 4.01 | 0.0947 | 4.08/5.98 | [-11.32,+2.63] | -0.95 | `FAIL_DEPLOY_GATE` |
| `W11_RWLOG_XC8__INDICES_ONLY__SIZE_CONT` | `INDICES_ONLY` | +1062.4R | 12.71% | 4.44 | 0.1066 | 4.30/8.11 | +942.1R | 3.97 | 0.0946 | 4.13/6.15 | [-4.67,+1.83] | -0.97 | `FAIL_DEPLOY_GATE` |
| `W11_RWLOG_XB16__ALL_60__VETO_15_RENORM` | `ALL_60` | +1112.1R | 10.73% | 5.55 | 0.1070 | 5.24/7.67 | +1006.1R | 4.86 | 0.0965 | 4.73/5.92 | [-18.78,+8.14] | +0.15 | `FAIL_DEPLOY_GATE` |
| `W11_RWLOG_XB16__ALL_60__VETO_20_UNSCALED` | `ALL_60` | +899.8R | 10.78% | 4.28 | 0.1078 | 3.74/7.77 | +804.6R | 4.16 | 0.0963 | 3.72/6.17 | [-19.55,+10.32] | -1.13 | `FAIL_DEPLOY_GATE` |
| `W11_RWLOG_XB16__ALL_60__SIZE_CONT` | `ALL_60` | +1041.6R | 12.11% | 4.55 | 0.1068 | 4.16/8.48 | +927.5R | 4.19 | 0.0950 | 4.11/6.50 | [-7.92,+4.37] | -0.86 | `FAIL_DEPLOY_GATE` |
| `W11_RWLOG_XB16__INDICES_ONLY__VETO_15_RENORM` | `INDICES_ONLY` | +1087.4R | 14.53% | 4.00 | 0.1082 | 3.81/8.52 | +959.7R | 3.72 | 0.0954 | 3.78/6.46 | [-12.65,+3.98] | -1.41 | `FAIL_DEPLOY_GATE` |
| `W11_RWLOG_XB16__INDICES_ONLY__VETO_20_UNSCALED` | `INDICES_ONLY` | +1026.2R | 13.62% | 3.97 | 0.1085 | 3.77/7.97 | +903.3R | 3.55 | 0.0956 | 3.62/5.98 | [-12.59,+2.74] | -1.43 | `FAIL_DEPLOY_GATE` |
| `W11_RWLOG_XB16__INDICES_ONLY__SIZE_CONT` | `INDICES_ONLY` | +1061.8R | 12.77% | 4.42 | 0.1070 | 4.27/8.14 | +941.2R | 4.03 | 0.0949 | 4.18/6.15 | [-4.47,+1.81] | -0.99 | `FAIL_DEPLOY_GATE` |
| `W11_RWLOG_XPSL18__ALL_60__VETO_15_RENORM` | `ALL_60` | +1125.9R | 11.14% | 5.43 | 0.1074 | 5.07/8.03 | +1014.4R | 4.73 | 0.0965 | 4.58/6.75 | [-14.62,+5.94] | +0.02 | `FAIL_DEPLOY_GATE` |
| `W11_RWLOG_XPSL18__ALL_60__VETO_20_UNSCALED` | `ALL_60` | +881.7R | 9.34% | 4.82 | 0.1050 | 4.46/6.80 | +786.8R | 4.62 | 0.0936 | 4.33/5.52 | [-21.82,+8.45] | -0.59 | `FAIL_DEPLOY_GATE` |
| `W11_RWLOG_XPSL18__ALL_60__SIZE_CONT` | `ALL_60` | +1041.8R | 12.27% | 4.49 | 0.1069 | 4.13/8.36 | +928.7R | 4.13 | 0.0953 | 4.08/6.42 | [-7.56,+4.31] | -0.91 | `FAIL_DEPLOY_GATE` |
| `W11_RWLOG_COMB_C7_XC8__ALL_60__VETO_15_RENORM` | `ALL_60` | +1221.5R | 11.87% | 5.66 | 0.1178 | 5.40/9.41 | +1052.5R | 4.61 | 0.1024 | 4.57/7.56 | [-8.83,+17.10] | +0.26 | `PASS_DEPLOY_GATE` |
| `W11_RWLOG_COMB_C7_XC8__ALL_60__VETO_20_UNSCALED` | `ALL_60` | +1000.7R | 12.25% | 4.29 | 0.1186 | 3.86/10.36 | +872.8R | 3.93 | 0.1046 | 3.73/8.11 | [-13.47,+14.05] | -1.12 | `FAIL_DEPLOY_GATE` |
| `W11_RWLOG_COMB_C7_XC8__ALL_60__SIZE_CONT` | `ALL_60` | +1070.3R | 13.43% | 4.24 | 0.1078 | 3.97/8.36 | +948.2R | 3.88 | 0.0959 | 3.92/6.46 | [-6.86,+4.47] | -1.16 | `FAIL_DEPLOY_GATE` |
| `W11_RWLOG_COMB_C7_XC8__INDICES_ONLY__VETO_15_RENORM` | `INDICES_ONLY` | +1098.8R | 15.28% | 3.85 | 0.1093 | 3.67/8.61 | +958.2R | 3.42 | 0.0961 | 3.47/6.45 | [-10.20,+6.93] | -1.56 | `FAIL_DEPLOY_GATE` |
| `W11_RWLOG_COMB_C7_XC8__INDICES_ONLY__VETO_20_UNSCALED` | `INDICES_ONLY` | +1042.6R | 14.10% | 3.91 | 0.1101 | 3.79/7.94 | +903.0R | 3.37 | 0.0962 | 3.35/6.16 | [-9.10,+6.39] | -1.49 | `FAIL_DEPLOY_GATE` |
| `W11_RWLOG_COMB_C7_XC8__INDICES_ONLY__SIZE_CONT` | `INDICES_ONLY` | +1065.9R | 12.95% | 4.38 | 0.1073 | 4.29/8.05 | +937.8R | 4.00 | 0.0949 | 4.21/6.02 | [-3.53,+2.59] | -1.03 | `FAIL_DEPLOY_GATE` |
| `W11_HUBER_COMB_C7_XC8__ALL_60__VETO_15_RENORM` | `ALL_60` | +1242.8R | 14.98% | 4.58 | 0.1070 | 4.40/8.51 | +1107.7R | 4.14 | 0.0954 | 4.28/6.42 | [-1.36,+0.00] | -0.83 | `FAIL_DEPLOY_GATE` |
| `W11_HUBER_COMB_C7_XC8__ALL_60__SIZE_CONT` | `ALL_60` | +1043.8R | 13.24% | 4.17 | 0.1063 | 3.91/8.71 | +929.5R | 3.80 | 0.0947 | 3.84/6.76 | [-4.27,+3.71] | -1.24 | `FAIL_DEPLOY_GATE` |
| `W11_HUBER_COMB_C7_XC8__INDICES_ONLY__VETO_15_RENORM` | `INDICES_ONLY` | +1115.1R | 12.91% | 4.65 | 0.1089 | 4.54/8.52 | +948.2R | 3.71 | 0.0931 | 3.78/6.34 | [-3.98,+5.93] | -0.76 | `FAIL_DEPLOY_GATE` |
| `W11_HUBER_COMB_C7_XC8__INDICES_ONLY__SIZE_CONT` | `INDICES_ONLY` | +1070.2R | 12.72% | 4.48 | 0.1073 | 4.36/8.15 | +943.8R | 4.12 | 0.0951 | 4.30/6.12 | [-2.92,+2.37] | -0.93 | `FAIL_DEPLOY_GATE` |
| `W11_PER_CLUSTER_RWLOG_XC8__VETO_15_RENORM` | `PER_MACRO_GROUP` | +1201.8R | 13.09% | 5.02 | 0.1110 | 4.40/10.22 | +1071.7R | 4.41 | 0.0991 | 4.09/7.81 | [-11.72,+6.85] | -0.38 | `FAIL_DEPLOY_GATE` |
| `W11_PER_CLUSTER_RWLOG_XC8__VETO_20_UNSCALED` | `PER_MACRO_GROUP` | +1010.4R | 12.55% | 4.24 | 0.1144 | 3.74/8.69 | +906.9R | 3.84 | 0.1026 | 3.54/6.90 | [-14.72,+8.42] | -1.17 | `FAIL_DEPLOY_GATE` |
| `W11_PER_CLUSTER_RWLOG_XC8__SIZE_CONT` | `PER_MACRO_GROUP` | +1061.9R | 14.05% | 4.02 | 0.1062 | 3.81/8.47 | +946.1R | 3.58 | 0.0946 | 3.62/6.69 | [-7.78,+3.82] | -1.39 | `FAIL_DEPLOY_GATE` |

## 4. `GER40` Cap=1 Overlay Top Candidates (`v52_60_ger40cap1_shield24_ccy4`, `scale_1x_025pct`)

| Candidate ID | 1x HO R | 1x HO DD | 1x HO Cal | 1x HO Sh | s13x HO Cal | s13x HO Sh | dCal vs M10W | Gate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `W11_REF_BASELINE_60` | +1063.8R | 11.74% | 4.82 | 0.1119 | 4.08 | 0.0987 | -0.50 | `REFERENCE` |
| `W11_REF_M10_V2_WINNER` | +1117.7R | 11.30% | 5.33 | 0.1169 | 4.38 | 0.1012 | +0.00 | `REFERENCE` |
| `W11_RWLOG_XC8__INDICES_ONLY__VETO_15_RENORM` | +1131.3R | 9.47% | 6.45 | 0.1163 | 5.36 | 0.1028 | +1.13 | `PASS_DEPLOY_GATE` |
| `W11_PER_CLUSTER_RWLOG_XC8__VETO_15_RENORM` | +1219.1R | 10.57% | 6.34 | 0.1170 | 5.28 | 0.1046 | +1.02 | `PASS_DEPLOY_GATE` |
| `W11_RULE_CLUSTER_VETO__RENORM` | +1077.0R | 9.85% | 5.83 | 0.1122 | 4.88 | 0.0995 | +0.50 | `FAIL_DEPLOY_GATE` |
| `W11_RWLOG_COMB_C7_XC8__ALL_60__VETO_15_RENORM` | +1207.7R | 11.54% | 5.75 | 0.1211 | 4.65 | 0.1052 | +0.42 | `PASS_DEPLOY_GATE` |
| `W11_RULE_CLUSTER_VETO__UNSCALED` | +1026.3R | 9.46% | 5.73 | 0.1127 | 4.80 | 0.1000 | +0.40 | `FAIL_DEPLOY_GATE` |
| `W11_RWLOG_XC8__INDICES_ONLY__VETO_20_UNSCALED` | +1034.1R | 9.77% | 5.60 | 0.1128 | 4.84 | 0.0993 | +0.27 | `FAIL_DEPLOY_GATE` |
| `W11_PER_CLUSTER_RWLOG_XC8__VETO_20_UNSCALED` | +1021.1R | 10.11% | 5.33 | 0.1203 | 4.63 | 0.1079 | +0.01 | `PASS_DEPLOY_GATE` |
| `W11_RWLOG_XPSL18__ALL_60__VETO_15_RENORM` | +1149.7R | 12.21% | 5.10 | 0.1139 | 4.23 | 0.1024 | -0.23 | `FAIL_DEPLOY_GATE` |
| `W11_HUBER_COMB_C7_XC8__INDICES_ONLY__VETO_15_RENORM` | +1129.7R | 12.01% | 5.08 | 0.1146 | 3.83 | 0.0981 | -0.25 | `FAIL_DEPLOY_GATE` |
| `W11_HUBER_COMB_C7_XC8__ALL_60__VETO_15_RENORM` | +1250.4R | 13.69% | 5.05 | 0.1118 | 4.25 | 0.0987 | -0.27 | `FAIL_DEPLOY_GATE` |

## 5. Rolling 5-Day Prop Challenge (`+8%` P1 / `+5%` P2, `5%` Daily / `10%` Static Max DD)

| Label | Pass | Window | Profile | Starts | Pass % | Blowup % | Med Days | Worst DD % |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `v52_60_nonov_shield24_ccy4::W11_REF_BASELINE_60 (ref_baseline)` | `1x` | `full_10yr` | 0.25%/R (div=3.0) | 924 | 93.40% | 1.73% | 76.5d | 10.22% |
| `v52_60_nonov_shield24_ccy4::W11_REF_BASELINE_60 (ref_baseline)` | `1x` | `full_10yr` | 0.50%/R (div=1.5) | 924 | 78.90% | 19.81% | 36.7d | 11.39% |
| `v52_60_nonov_shield24_ccy4::W11_REF_BASELINE_60 (ref_baseline)` | `1x` | `holdout_only` | 0.25%/R (div=3.0) | 422 | 81.52% | 6.87% | 113.3d | 11.19% |
| `v52_60_nonov_shield24_ccy4::W11_REF_BASELINE_60 (ref_baseline)` | `1x` | `holdout_only` | 0.50%/R (div=1.5) | 422 | 77.96% | 17.54% | 55.3d | 12.74% |
| `v52_60_nonov_shield24_ccy4::W11_REF_BASELINE_60 (ref_baseline)` | `stress13x` | `full_10yr` | 0.25%/R (div=3.0) | 924 | 92.75% | 1.30% | 86.8d | 11.55% |
| `v52_60_nonov_shield24_ccy4::W11_REF_BASELINE_60 (ref_baseline)` | `stress13x` | `full_10yr` | 0.50%/R (div=1.5) | 924 | 71.75% | 26.84% | 38.1d | 10.92% |
| `v52_60_nonov_shield24_ccy4::W11_REF_BASELINE_60 (ref_baseline)` | `stress13x` | `holdout_only` | 0.25%/R (div=3.0) | 422 | 82.46% | 4.50% | 134.4d | 11.55% |
| `v52_60_nonov_shield24_ccy4::W11_REF_BASELINE_60 (ref_baseline)` | `stress13x` | `holdout_only` | 0.50%/R (div=1.5) | 422 | 70.62% | 23.93% | 55.4d | 12.30% |
| `v52_60_nonov_shield24_ccy4::W11_REF_M10_V2_WINNER (ref_m10_winner)` | `1x` | `full_10yr` | 0.25%/R (div=3.0) | 924 | 93.40% | 1.73% | 72.5d | 10.48% |
| `v52_60_nonov_shield24_ccy4::W11_REF_M10_V2_WINNER (ref_m10_winner)` | `1x` | `full_10yr` | 0.50%/R (div=1.5) | 924 | 77.49% | 21.10% | 35.1d | 13.04% |
| `v52_60_nonov_shield24_ccy4::W11_REF_M10_V2_WINNER (ref_m10_winner)` | `1x` | `holdout_only` | 0.25%/R (div=3.0) | 422 | 85.31% | 3.08% | 113.0d | 10.48% |
| `v52_60_nonov_shield24_ccy4::W11_REF_M10_V2_WINNER (ref_m10_winner)` | `1x` | `holdout_only` | 0.50%/R (div=1.5) | 422 | 78.44% | 17.06% | 54.9d | 11.21% |
| `v52_60_nonov_shield24_ccy4::W11_REF_M10_V2_WINNER (ref_m10_winner)` | `stress13x` | `full_10yr` | 0.25%/R (div=3.0) | 924 | 92.64% | 1.41% | 82.1d | 10.37% |
| `v52_60_nonov_shield24_ccy4::W11_REF_M10_V2_WINNER (ref_m10_winner)` | `stress13x` | `full_10yr` | 0.50%/R (div=1.5) | 924 | 69.59% | 29.00% | 36.3d | 13.47% |
| `v52_60_nonov_shield24_ccy4::W11_REF_M10_V2_WINNER (ref_m10_winner)` | `stress13x` | `holdout_only` | 0.25%/R (div=3.0) | 422 | 85.07% | 1.90% | 125.7d | 10.37% |
| `v52_60_nonov_shield24_ccy4::W11_REF_M10_V2_WINNER (ref_m10_winner)` | `stress13x` | `holdout_only` | 0.50%/R (div=1.5) | 422 | 66.59% | 27.96% | 58.3d | 12.88% |
| `v52_60_nonov_shield24_ccy4::W11_RULE_CLUSTER_VETO__UNSCALED (w11_disc_top)` | `1x` | `full_10yr` | 0.25%/R (div=3.0) | 924 | 93.61% | 1.30% | 76.7d | 10.20% |
| `v52_60_nonov_shield24_ccy4::W11_RULE_CLUSTER_VETO__UNSCALED (w11_disc_top)` | `1x` | `full_10yr` | 0.50%/R (div=1.5) | 924 | 82.58% | 14.83% | 37.6d | 12.13% |
| `v52_60_nonov_shield24_ccy4::W11_RULE_CLUSTER_VETO__UNSCALED (w11_disc_top)` | `1x` | `holdout_only` | 0.25%/R (div=3.0) | 422 | 84.83% | 3.08% | 124.0d | 10.20% |
| `v52_60_nonov_shield24_ccy4::W11_RULE_CLUSTER_VETO__UNSCALED (w11_disc_top)` | `1x` | `holdout_only` | 0.50%/R (div=1.5) | 422 | 81.75% | 13.03% | 60.0d | 10.50% |
| `v52_60_nonov_shield24_ccy4::W11_RULE_CLUSTER_VETO__UNSCALED (w11_disc_top)` | `stress13x` | `full_10yr` | 0.25%/R (div=3.0) | 924 | 94.05% | 0.65% | 87.1d | 10.00% |
| `v52_60_nonov_shield24_ccy4::W11_RULE_CLUSTER_VETO__UNSCALED (w11_disc_top)` | `stress13x` | `full_10yr` | 0.50%/R (div=1.5) | 924 | 75.65% | 22.19% | 39.3d | 10.66% |
| `v52_60_nonov_shield24_ccy4::W11_RULE_CLUSTER_VETO__UNSCALED (w11_disc_top)` | `stress13x` | `holdout_only` | 0.25%/R (div=3.0) | 422 | 85.78% | 0.95% | 139.2d | 10.00% |
| `v52_60_nonov_shield24_ccy4::W11_RULE_CLUSTER_VETO__UNSCALED (w11_disc_top)` | `stress13x` | `holdout_only` | 0.50%/R (div=1.5) | 422 | 72.51% | 21.56% | 57.6d | 10.54% |
| `v52_60_nonov_shield24_ccy4::W11_RWLOG_COMB_C7_XC8__ALL_60__VETO_15_RENORM (w11_ho_top_calmar)` | `1x` | `full_10yr` | 0.25%/R (div=3.0) | 924 | 93.18% | 1.73% | 67.8d | 10.95% |
| `v52_60_nonov_shield24_ccy4::W11_RWLOG_COMB_C7_XC8__ALL_60__VETO_15_RENORM (w11_ho_top_calmar)` | `1x` | `full_10yr` | 0.50%/R (div=1.5) | 924 | 75.00% | 22.73% | 32.0d | 13.45% |
| `v52_60_nonov_shield24_ccy4::W11_RWLOG_COMB_C7_XC8__ALL_60__VETO_15_RENORM (w11_ho_top_calmar)` | `1x` | `holdout_only` | 0.25%/R (div=3.0) | 422 | 85.07% | 4.98% | 104.8d | 10.95% |
| `v52_60_nonov_shield24_ccy4::W11_RWLOG_COMB_C7_XC8__ALL_60__VETO_15_RENORM (w11_ho_top_calmar)` | `1x` | `holdout_only` | 0.50%/R (div=1.5) | 422 | 75.59% | 20.38% | 51.5d | 12.67% |
| `v52_60_nonov_shield24_ccy4::W11_RWLOG_COMB_C7_XC8__ALL_60__VETO_15_RENORM (w11_ho_top_calmar)` | `stress13x` | `full_10yr` | 0.25%/R (div=3.0) | 924 | 90.37% | 3.90% | 75.0d | 11.17% |
| `v52_60_nonov_shield24_ccy4::W11_RWLOG_COMB_C7_XC8__ALL_60__VETO_15_RENORM (w11_ho_top_calmar)` | `stress13x` | `full_10yr` | 0.50%/R (div=1.5) | 924 | 67.42% | 30.95% | 34.1d | 12.93% |
| `v52_60_nonov_shield24_ccy4::W11_RWLOG_COMB_C7_XC8__ALL_60__VETO_15_RENORM (w11_ho_top_calmar)` | `stress13x` | `holdout_only` | 0.25%/R (div=3.0) | 422 | 80.09% | 7.35% | 115.9d | 11.17% |
| `v52_60_nonov_shield24_ccy4::W11_RWLOG_COMB_C7_XC8__ALL_60__VETO_15_RENORM (w11_ho_top_calmar)` | `stress13x` | `holdout_only` | 0.50%/R (div=1.5) | 422 | 59.72% | 34.83% | 50.4d | 12.64% |
