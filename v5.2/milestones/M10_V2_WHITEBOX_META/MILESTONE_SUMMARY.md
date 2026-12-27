# Milestone M10_V2_WHITEBOX_META — Frozen Wave 10 v2 Baseline

This immutable snapshot freezes the Wave 10 v5.2 White-Box Meta-Labeling v2 baseline (1R-normalized and confound-free) without duplicating the raw trade parquet.

- **Milestone ID**: `M10_V2_WHITEBOX_META`
- **Fleet Size**: `60` strategies across `15` active symbols (`AUDJPY`, `AUDUSD`, `DJI30`, `EURJPY`, `EURUSD`, `FRXEUR`, `GBPJPY`, `GBPUSD`, `GER40`, `HKXHKD`, `SPXUSD`, `UKXGBP`, `USDCAD`, `USDCHF`, `XAUUSD`)
- **Source Report Generated UTC**: `2026-12-25T19:04:12Z` (`trd_v52_whitebox_meta_v2_report_v1`)
- **Passes Evaluated**: `1x`, `stress13x` | **Embargo**: `7.0` days (4 era-blocked purged CV folds, fit strictly on `1x` Discovery `is_holdout == 0`)
- **Machine-Readable Manifest**: [MILESTONE_MANIFEST.json](MILESTONE_MANIFEST.json) (`23430` bytes, SHA256 `06e09d489ef2d4d5a80342d5fca2e7ad8ee04188cb7ba8dbc2bafce809ced5a6`)
- **Snapshot Report**: [V5_2_WHITEBOX_META_V2_REPORT.md](V5_2_WHITEBOX_META_V2_REPORT.md) | [V52_WHITEBOX_META_V2_REPORT.json](V52_WHITEBOX_META_V2_REPORT.json) | [WHITEBOX_V2_FORMULAS.json](WHITEBOX_V2_FORMULAS.json)

## 1. Frozen `GER40` 1R Sizing Fix Summary

The 4 fixed-lot (`0.20`) `GER40` strategies were reconstructed to exact `atr_norm` `1R` (`USD 75`, `pip_val = 1.10`, `0.01`-lot rounding, `[0.01, 2.00]` clamp; `pure_sl_r` untouched) across both `1x` (`4275` of `37387` rows normalized) and `stress13x` (`4279` of `37459` rows normalized) prior to recomputing online state features. Geometry ratios (`tp_to_sl_ratio`, `sl_to_atr_ratio`) are excluded from all v2 models.

| Strategy | `1x` Rows | Lot Range (Old -> New) | `1x` p05 R (Old -> New) | `1x` `pure_sl_r` SL Med | `stress13x` p05 R (Old -> New) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `GER40_C2_4X_WX_01M180_PX_02M60_SE_07M180` | 1588 | `[0.2, 0.2]` -> `[0.02, 0.46]` | `-3.2562` -> `-1.0685` | `-1.0122` | `-3.2603` -> `-1.0712` |
| `GER40_C2_5X_DX_03M240_WX_01M180_LX_03M120_S09` | 1237 | `[0.2, 0.2]` -> `[0.02, 0.42]` | `-3.5439` -> `-1.0665` | `-1.0104` | `-3.5658` -> `-1.0685` |
| `GER40_COMP_2X_WX_01M180_SW_03M60` | 907 | `[0.2, 0.2]` -> `[0.02, 0.36]` | `-3.7161` -> `-1.0761` | `-1.0109` | `-3.7136` -> `-1.0749` |
| `GER40_WX_01_M180_REF060` | 543 | `[0.2, 0.2]` -> `[0.02, 0.24]` | `-4.1435` -> `-1.074` | `-1.0085` | `-4.1332` -> `-1.0762` |

- Reference parity check (`ger40_ref_check`): `1x` (`n_rows = 1654`) and `stress13x` (`n_rows = 1655`) both record `0.0` in JSON for `lot_1x_max_diff`, `realized_r_max_diff`, and `lot_quantized_r_max_diff` (the markdown report records pre-rounding `1x` max diffs `5.55e-17`, `4.96e-07`, `4.96e-07`).

## 2. White's Reality Check (30 Candidates Simultaneously)

Parameters: `n_candidates = 30`, `t_weeks = 306`, `n_boot = 2000`, `mean_block_len_weeks = 4.0`.

| Overlay | Pass | `v_obs` | `boot_p95` | `p_wrc` | Best Candidate | Best Weekly dR |
| :--- | :--- | :---: | :---: | :---: | :--- | :---: |
| `v52_60_nonov_shield24_ccy4` | `1x` | `10.588163` | `7.238403` | `0.003998` | `V2_M2_HUBER_M12__ALL_60__VETO_15_RENORM` | `0.605285` |
| `v52_60_nonov_shield24_ccy4` | `stress13x` | `9.499138` | `8.085097` | `0.014993` | `V2_M2_HUBER_M12__ALL_60__VETO_15_RENORM` | `0.54303` |
| `v52_60_ger40cap1_shield24_ccy4` | `1x` | `10.662375` | `6.710423` | `0.001499` | `V2_M2_HUBER_M12__ALL_60__VETO_15_RENORM` | `0.609527` |
| `v52_60_ger40cap1_shield24_ccy4` | `stress13x` | `9.463379` | `7.65683` | `0.011994` | `V2_M2_HUBER_M12__ALL_60__VETO_15_RENORM` | `0.540985` |

## 3. Headline Blind Holdout Metrics (Exact JSON Values, `scale_1x_025pct` = `0.25%/R`, `USD 75` @ `USD 30k`)

Dual-era gate rule requires beating `V2_M0_BASELINE_60` on Blind Holdout in both `1x` and `stress13x` on Calmar and Sharpe, improving Holdout Calmar in both Era 1 (`era_2015_2019`) and Era 2 (`era_2021_2026`) on both `1x` and `stress13x`, and achieving `p_WRC < 0.05` on both passes.

### `v52_60_nonov_shield24_ccy4`

All `PASS_DEPLOY_GATE` candidates: `V2_M1_RWLOG_C7__INDICES_ONLY__VETO_15_RENORM`, `V2_M2_HUBER_C7__INDICES_ONLY__SIZE_CONT`, `V2_M2_HUBER_C7__INDICES_ONLY__VETO_15_RENORM`.

| Candidate ID | Gate | 1x Trades | 1x Total R | 1x CAGR % | 1x DD % | 1x Calmar | 1x Sharpe | 1x E1 / E2 Calmar | s13x Total R | s13x DD % | s13x Calmar | s13x Sharpe | s13x E1 / E2 Calmar |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `V2_M0_BASELINE_55_NOGER40` | `BASELINE` | 6186 | `1000.0745` | `52.48` | `9.51` | `5.5196` | `0.1145` | `5.2944` / `7.6261` | `879.5486` | `9.53` | `4.7026` | `0.1006` | `4.777` / `5.8271` |
| `V2_M0_BASELINE_60` | `BASELINE` | 7101 | `1057.5364` | `56.17` | `12.86` | `4.3681` | `0.1072` | `4.2041` / `8.1306` | `941.4889` | `12.25` | `3.9664` | `0.0954` | `4.0999` / `6.183` |
| `V2_M1_RWLOG_C7__INDICES_ONLY__VETO_15_RENORM` | `PASS_DEPLOY_GATE` | 6774 | `1127.1285` | `60.82` | `11.25` | `5.4082` | `0.1133` | `4.9963` / `9.2164` | `975.4674` | `11.14` | `4.552` | `0.0996` | `4.3687` / `7.0568` |
| `V2_M1_RWLOG_M12__ALL_60__VETO_15_RENORM` | `FAIL_DEPLOY_GATE` | 6255 | `1185.7625` | `64.67` | `7.96` | `8.121` | `0.114` | `7.5276` / `9.3982` | `1049.4188` | `8.83` | `6.2693` | `0.1018` | `7.7032` / `6.1077` |

### `v52_60_ger40cap1_shield24_ccy4`

All `PASS_DEPLOY_GATE` candidates: `V2_M1_RWLOG_C7__INDICES_ONLY__VETO_15_RENORM`, `V2_M2_HUBER_M12__ALL_60__VETO_20_UNSCALED`, `V2_M2_HUBER_C7__INDICES_ONLY__VETO_15_RENORM`.

| Candidate ID | Gate | 1x Trades | 1x Total R | 1x CAGR % | 1x DD % | 1x Calmar | 1x Sharpe | 1x E1 / E2 Calmar | s13x Total R | s13x DD % | s13x Calmar | s13x Sharpe | s13x E1 / E2 Calmar |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `V2_M0_BASELINE_60` | `BASELINE` | 6793 | `1063.8423` | `56.63` | `11.74` | `4.8229` | `0.1119` | `4.6157` / `8.2497` | `937.9447` | `11.87` | `4.0778` | `0.0987` | `4.1157` / `6.3447` |
| `V2_M1_RWLOG_C7__INDICES_ONLY__VETO_15_RENORM` | `PASS_DEPLOY_GATE` | 6492 | `1117.7079` | `60.21` | `11.3` | `5.3273` | `0.1169` | `4.8911` / `9.1865` | `951.7019` | `11.24` | `4.3815` | `0.1012` | `4.1537` / `6.9461` |
| `V2_M1_RWLOG_M12__ALL_60__VETO_15_RENORM` | `FAIL_DEPLOY_GATE` | 5988 | `1163.7934` | `63.18` | `7.58` | `8.3329` | `0.1164` | `7.8421` / `9.0286` | `1023.893` | `8.83` | `6.0835` | `0.1034` | `7.2972` / `5.9242` |

- `V2_M1_RWLOG_M12__ALL_60__VETO_15_RENORM` achieved the highest overall Calmar in both overlays (`8.121` / `8.3329` at `1x`) but missed the dual-era gate solely on `stress13x` Era 2 Calmar (`6.1077` vs `6.183` baseline on `nonov`; `5.9242` vs `6.3447` baseline on `ger40cap1`).
- `V2_M1_RWLOG_C7__INDICES_ONLY__VETO_15_RENORM` is the winning `PASS_DEPLOY_GATE` candidate across both `nonov` and `ger40cap1` overlays.

## 4. SHA256 Verification Summary

All 6 copied snapshot files match their source bytes and SHA256 digests verbatim. Raw trade parquet is referenced in place (not copied).

### Copied Immutable Snapshot Files (`v5.2/milestones/M10_V2_WHITEBOX_META/`)

| Snapshot File | Source Rel Path | Bytes | SHA256 |
| :--- | :--- | :---: | :--- |
| [V5_2_WHITEBOX_META_V2_REPORT.md](V5_2_WHITEBOX_META_V2_REPORT.md) | `v5.2/V5_2_WHITEBOX_META_V2_REPORT.md` | 25577 | `1ed27e88d6825c5117f5ec1b5fdb356c3bd4c7b38da1451b073a481154eef728` |
| [V52_WHITEBOX_META_V2_REPORT.json](V52_WHITEBOX_META_V2_REPORT.json) | `v5.2/whitebox_meta/V52_WHITEBOX_META_V2_REPORT.json` | 1589715 | `dce792f5b175449cf0dbde7ad25965c8837af2da06df4a9557d4ce262c5b6d37` |
| [WHITEBOX_V2_FORMULAS.json](WHITEBOX_V2_FORMULAS.json) | `v5.2/whitebox_meta/WHITEBOX_V2_FORMULAS.json` | 82940 | `8bf3ce7bdcb1cdff84fe20989cd7f5c1ddd39364da73a5a0676f52cde6010c26` |
| [v52_60strat_manifest.json](v52_60strat_manifest.json) | `v5.2/whitebox_meta/v52_60strat_manifest.json` | 29530 | `6ff255b356ba3ab4bc99c82c731076a87084b7c7d7560583f49c48316e5d8218` |
| [v52_60strat_era_spans.json](v52_60strat_era_spans.json) | `v5.2/whitebox_meta/v52_60strat_era_spans.json` | 11936 | `10f8e2ab97ab5bf7608a6e4ebeae85d7afeae5a6a6bf8d5127320002c85b3c0f` |
| [shard_summary_all.json](shard_summary_all.json) | `v5.2/whitebox_meta/shard_summary_all.json` | 21926 | `9988fe59faf2b213c48724dd17e4f76a0db8bc1d9aa1fdcebbcb63a96bc348e1` |

### Referenced Dataset, Patched `GER40` Strategies, and Wave 10 v2 Code

| Category | Repo Rel Path | Bytes | SHA256 |
| :--- | :--- | :---: | :--- |
| Dataset (un-copied) | [v52_60strat_10yr_features_trades.parquet](../../whitebox_meta/v52_60strat_10yr_features_trades.parquet) | 7295042 | `bdd5cc38f5484568d2a545158dc8921df8f981df80033aa31a6a9594ea018243` |
| Patched Strategy | [GER40_C2_4X_WX_01M180_PX_02M60_SE_07M180.py](../../strategies/GER40/GER40_C2_4X_WX_01M180_PX_02M60_SE_07M180.py) | 6645 | `a76cf9eb0912ef46c8fa96f225921dea5a8edc5d5627705e1291d0fb6d9877a6` |
| Patched Strategy | [GER40_C2_5X_DX_03M240_WX_01M180_LX_03M120_S09.py](../../strategies/GER40/GER40_C2_5X_DX_03M240_WX_01M180_LX_03M120_S09.py) | 6974 | `f02078df5d153b0ff364ea48c0d72c7aba297f15a4a774d7df70826982d6a826` |
| Patched Strategy | [GER40_COMP_2X_WX_01M180_SW_03M60.py](../../strategies/GER40/GER40_COMP_2X_WX_01M180_SW_03M60.py) | 6081 | `26a137498f372fd0d64c92cb6264a6e9bcbac992973c1e392a7fd50467260670` |
| Patched Strategy | [GER40_WX_01_M180_REF060.py](../../strategies/GER40/GER40_WX_01_M180_REF060.py) | 6249 | `958e449c6b5a09db3caa1c06ffbc9d513cc92539098877f5b3e8413c73b62901` |
| Wave 10 v2 Code | [whitebox_meta_features.py](../../../ta_edge_sop/whitebox_meta_features.py) | 46393 | `c802e62b8602ecac3a4bacdda718ed83f0dde9e59725474a121e73dd89b05369` |
| Wave 10 v2 Code | [whitebox_meta_models.py](../../../ta_edge_sop/whitebox_meta_models.py) | 91353 | `a1e8a14c6fb254229ef69e4a6c9256af6cad2d876720befc7e4e0e0833ec23db` |
| Wave 10 v2 Code | [evaluate_v52_whitebox_meta_v2.py](../../../scripts/evaluate_v52_whitebox_meta_v2.py) | 116019 | `84d9b5719c9b2b3ac3ebcb20cd5cf7970ba51dd49ee1bc3125019c68797ed933` |
