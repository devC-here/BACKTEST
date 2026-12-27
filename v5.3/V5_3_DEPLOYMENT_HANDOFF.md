# TRD `v5.3` Production Deployment Handoff & Change Specification

> **Purpose**: Operator & `H1-ONLINE` / `production_deploy/mt5_live_runner.py` integration guide for the verified **`v5.3`** hybrid multi-asset fleet (`60` certified strategies, `45` non-overlapping default active, `15` symbols).
> **Artifacts**: [`deployed_config.json`](deployed_config.json) | [`DEPLOYED_FLEET_MANIFEST.json`](DEPLOYED_FLEET_MANIFEST.json) | [`FLEET_MANIFEST.json`](FLEET_MANIFEST.json) | [`PORTFOLIO_10YR_REPORT.json`](PORTFOLIO_10YR_REPORT.json) | [`models/V53_META_AND_CROSS_FILTERS.json`](models/V53_META_AND_CROSS_FILTERS.json)
> **Units Policy**: Strictly **Pips, R-Multiples, Lots, and Percentage Returns** (ZERO currency symbols anywhere in `v5.3/`).

---

## 1. Executive Upgrade Summary (`v5.2` `1:2` Baseline -> `v5.3` Hybrid `1:4` Indices)

- **Default Recommended Profile**: `v53_nonov_5idx14_ger40cap1_025pct` (`45` `<35%` non-overlapping strategies active, `5` Indices `DJI30, FRXEUR, GER40, HKXHKD, SPXUSD` at `0.50x SL CAP2`, `UKXGBP` + FX + Gold at `1.00x SL`, `GER40` `per_symbol_cap=1`, `per_asset_class_caps index=6`, `concurrency_cap=24`, `0.25%` uniform risk).
- **Full 10.73yr Improvement vs `v5.2` `1:2` Baseline**: `+3491.0R` (Calmar `8.14`) -> **`+4046.7R`** (Calmar **`8.44`**, Max DD `14.02%`, PF `1.355`).
- **Quarantined Blind Holdout (`1x`)**: `+1138.0R` (Calmar `5.20`) -> **`+1381.1R`** (Calmar **`6.60`**, E1/E2 `6.29/11.53`).
- **`1.30x` Stress Spread Blind Holdout**: `+1007.8R` (Calmar `4.41`) -> **`+1200.6R`** (Calmar **`5.57`**).
- **Permanent Lockout**: `USDJPY, USATECHIDXUSD, NSXUSD` enforced in config, manifests, and `V53DeploymentEngine`.

---

## 2. Verified Profile Matrix (All Metrics Computed by Exact Simulation, `0.25%` Base Risk)

| Profile | 10yr Trades | 10yr R | 10yr DD% | 10yr Cal | 10yr PF | HO 1x R | HO 1x DD% | HO 1x Cal | E1/E2 Cal | HO s13x R | HO s13x Cal | 2-Step 10/5/10 Full | 2-Step 10/5/10 HO |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v52_baseline_nonov_100sl_ger40cap1_025pct` | 19,506 | +3491.0R | 11.86% | 8.14 | 1.361 | +1138.0R | 11.86% | **5.20** | 4.95/9.03 | +1007.8R | 4.41 | 93.4% (84d) | 79.6% (116d) |
| `v53_nonov_5idx14_ger40cap1_025pct` | 20,064 | +4046.7R | 14.02% | 8.44 | 1.355 | +1381.1R | 11.94% | **6.60** | 6.29/11.53 | +1200.6R | 5.57 | 92.6% (76d) | 81.3% (94d) |
| `v53_all60_5idx14_ger40cap1_025pct` | 21,846 | +4121.6R | 14.32% | 8.48 | 1.338 | +1328.7R | 11.18% | **6.69** | 6.10/10.17 | +1167.3R | 6.02 | 92.2% (72d) | 82.5% (94d) |
| `v53_prop_all6idx14_ger40cap1_025pct` | 20,095 | +4021.2R | 12.82% | 9.13 | 1.344 | +1331.0R | 11.78% | **6.36** | 6.18/10.73 | +1148.4R | 5.32 | 93.6% (79d) | 86.3% (105d) |
| `v53_personal_idx0375pct_fx025pct` | 20,064 | +4886.2R | 18.71% | 8.29 | 1.361 | +1683.6R | 14.35% | **7.13** | 6.81/14.92 | +1461.3R | 5.42 | 89.6% (61d) | 78.0% (74d) |
| `v53_personal_idx050pct_fx025pct` | 20,064 | +5725.6R | 23.20% | 8.50 | 1.365 | +1986.1R | 19.32% | **6.64** | 6.35/14.30 | +1722.0R | 5.01 | 78.8% (48d) | 75.4% (61d) |
| `v53_stacked_5idx14_xc8_renorm_025pct` | 18,242 | +4438.9R | 13.78% | 9.79 | 1.365 | +1510.3R | 11.81% | **7.49** | 7.09/13.01 | +1324.7R | 6.26 | 92.6% (67d) | 84.6% (85d) |

*Supplementary Wave 12 SL050-retrained comparison*: `v53_supp_w12_sl050_pc_xc8_renorm_025pct` -> Full `+4398.8R` (Calmar `9.41`), HO `1x` `+1500.3R` (Calmar `6.96`, E1/E2 `6.81/12.84`), HO `s13x` `+1307.6R` (Calmar `5.77`).

### Prop vs Personal Risk Ladder (`1:4` Indices Tiering)

| Tier Profile | 1:4 Index Risk | FX/Gold/UKXGBP Risk | 10yr R | 10yr DD% | HO 1x R | HO 1x DD% | HO 1x Cal | 10/5/10 Full Pass (Days) | 10/5/10 HO Pass (Days) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v53_nonov_5idx14_ger40cap1_025pct` | `0.250%` | `0.25%` | +4046.7R | 14.02% | +1381.1R | 11.94% | 6.60 | 92.6% (76d) | 81.3% (94d) |
| `v53_personal_idx0375pct_fx025pct` | `0.375%` | `0.25%` | +4886.2R | 18.71% | +1683.6R | 14.35% | 7.13 | 89.6% (61d) | 78.0% (74d) |
| `v53_personal_idx050pct_fx025pct` | `0.500%` | `0.25%` | +5725.6R | 23.20% | +1986.1R | 19.32% | 6.64 | 78.8% (48d) | 75.4% (61d) |

### Parity Audit vs Frozen Wave 12 Report (`index_cap=4`)

| Check | Ref HO Calmar | Got HO Calmar | Abs Diff Calmar | Abs Diff R | Passed |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `base_idxcap4_1x` | 4.8229 | 4.8229 | 0.000000 | 0.000000 | `True` |
| `all6_cap2_idxcap4_1x` | 6.2206 | 6.2206 | 0.000000 | 0.000000 | `True` |
| `base_idxcap4_stress13x` | 4.0778 | 4.0778 | 0.000000 | 0.000000 | `True` |
| `all6_cap2_idxcap4_stress13x` | 5.0886 | 5.0886 | 0.000000 | 0.000000 | `True` |

---

## 3. Fleet Composition & Index SL Policy (`15` Active Symbols)

| Symbol | Asset Class | Total | Default Active | Optional Overlap | Default SL Mult | Prop All-6 SL Mult |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `AUDJPY` | `forex` | 3 | 3 | 0 | `1.00x` | `1.00x` |
| `AUDUSD` | `forex` | 1 | 1 | 0 | `1.00x` | `1.00x` |
| `DJI30` | `index` | 3 | 3 | 0 | `0.50x` | `0.50x` |
| `EURJPY` | `forex` | 14 | 6 | 8 | `1.00x` | `1.00x` |
| `EURUSD` | `forex` | 7 | 4 | 3 | `1.00x` | `1.00x` |
| `FRXEUR` | `index` | 1 | 1 | 0 | `0.50x` | `0.50x` |
| `GBPJPY` | `forex` | 5 | 4 | 1 | `1.00x` | `1.00x` |
| `GBPUSD` | `forex` | 2 | 2 | 0 | `1.00x` | `1.00x` |
| `GER40` | `index` | 5 | 3 | 2 | `0.50x` | `0.50x` |
| `HKXHKD` | `index` | 4 | 4 | 0 | `0.50x` | `0.50x` |
| `SPXUSD` | `index` | 3 | 3 | 0 | `0.50x` | `0.50x` |
| `UKXGBP` | `index` | 3 | 3 | 0 | `1.00x` | `0.50x` |
| `USDCAD` | `forex` | 3 | 2 | 1 | `1.00x` | `1.00x` |
| `USDCHF` | `forex` | 3 | 3 | 0 | `1.00x` | `1.00x` |
| `XAUUSD` | `metal` | 3 | 3 | 0 | `1.00x` | `1.00x` |

---

## 4. Broker Symbol Mapping Reference (`deployed_config.json -> broker_symbol_presets`)

| Canonical | `deriv_mt5` | `ftmo_mt5` | `the5ers_mt5` | `canonical_raw` |
| :--- | :--- | :--- | :--- | :--- |
| `AUDJPY` | `AUDJPY.0` | `AUDJPY` | `AUDJPY` | `AUDJPY` |
| `AUDUSD` | `AUDUSD.0` | `AUDUSD` | `AUDUSD` | `AUDUSD` |
| `DJI30` | `Wall Street 30.0` | `US30.cash` | `WS30` | `DJI30` |
| `EURJPY` | `EURJPY.0` | `EURJPY` | `EURJPY` | `EURJPY` |
| `EURUSD` | `EURUSD.0` | `EURUSD` | `EURUSD` | `EURUSD` |
| `FRXEUR` | `France 40.0` | `FRA40.cash` | `FRA40` | `FRXEUR` |
| `GBPJPY` | `GBPJPY.0` | `GBPJPY` | `GBPJPY` | `GBPJPY` |
| `GBPUSD` | `GBPUSD.0` | `GBPUSD` | `GBPUSD` | `GBPUSD` |
| `GER40` | `Germany 40.0` | `GER40.cash` | `GER40` | `GER40` |
| `HKXHKD` | `Hong Kong 50.0` | `HK50.cash` | `HK50` | `HKXHKD` |
| `SPXUSD` | `US SP 500.0` | `US500.cash` | `SPX500` | `SPXUSD` |
| `UKXGBP` | `UK 100.0` | `UK100.cash` | `UK100` | `UKXGBP` |
| `USDCAD` | `USDCAD.0` | `USDCAD` | `USDCAD` | `USDCAD` |
| `USDCHF` | `USDCHF.0` | `USDCHF` | `USDCHF` | `USDCHF` |
| `XAUUSD` | `XAUUSD.0` | `XAUUSD` | `XAUUSD` | `XAUUSD` |

---

## 5. `ta_edge_sop.v53_deploy_engine` & `mt5_live_runner.py` Integration

```python
from ta_edge_sop.v53_deploy_engine import V53DeploymentEngine

engine = V53DeploymentEngine(
    config_path='v5.3/deployed_config.json',
    manifest_path='v5.3/DEPLOYED_FLEET_MANIFEST.json',
    meta_filters_path='v5.3/models/V53_META_AND_CROSS_FILTERS.json',
    profile_id='v53_nonov_5idx14_ger40cap1_025pct',
    broker_preset='deriv_mt5',
)
strategies = engine.load_active_strategies()
# sl_pips returned by strategy.generate_signals(ticks) is ALREADY scaled by sl_multiplier.
# NEVER multiply sl_pips by 0.50 a second time inside compute_order_plan!
```

### Important Live Execution Guardrails
1. **No Double-Halving of SL**: `v5.3/strategies/` multiplies positive `sl_arr` at the final return of `generate_signals(ticks)` by `self.sl_multiplier` (`0.50` on the 5 `1:4` Indices). Pass `sl_is_already_scaled=True` (default) to `compute_order_plan`.
2. **`GER40` Cap Override**: Always enforce `per_symbol_cap_overrides: {"GER40": 1}` (all other symbols allow `2` concurrent open trades).
3. **Portfolio Caps**: `concurrency_cap=24`, `per_asset_class_caps={"forex": 20, "index": 6, "metal": 3, "stock": 6}`, `max_net_currency_slots=4`, `max_gross_currency_slots=6`, `post_sl_symbol_cooldown_minutes=30`, Friday `19:00 UTC` cutoff for `forex` and `metal`.
4. **Equity-Scaled `max_lot`**: For compounding live accounts (`> 30,000` units) or personal tiered risk (`0.375%` / `0.50%`), set `scale_max_lot_with_equity=True` so lot sizing is not artificially clamped at `2.00` lots.

---

## 6. Operator Pre-Flight Verification Checklist

1. Run `.venv\Scripts\python.exe -u scripts/build_v53_deployment_handoff.py --verify-only` (confirm exit `0`, zero currency symbols, zero forbidden JSON keys, all `15` symbols present, `60/60` strategy files resolved).
2. Run `.venv\Scripts\python.exe -u -m ta_edge_sop.v53_deploy_engine --self-test` (confirm lot quantization, non-double-halving SL, `GER40` cap=1, CCY 4/6, lockout, and meta-filter parity).
3. Verify MT5 broker symbol mapping (`deriv_mt5` / `ftmo_mt5` / `the5ers_mt5`) against live `MarketWatch` before routing orders.
4. Confirm account currency tick-value conversion on the broker terminal for all `6` Indices (`DJI30, FRXEUR, GER40, HKXHKD, SPXUSD, UKXGBP`) and `XAUUSD`.
5. Confirm `mt5_live_runner.py` reads `v5.3/deployed_config.json` with `active_version: "v5.3.0"` and `trade_prefix: "V53_"` and starts cleanly in shadow/dry-run mode first.
