# TRD `v5.3` Multi-Asset Deployment Bundle

Production-ready `v5.3` fleet containing **`60` certified strategies** (`45` `<35%` non-overlapping default active + `15` optional overlapping peers) across **`15` active symbols** (`38` Forex, `19` Equity Index, `3` Gold).

## Key Headline Numbers (Simulated Exact, `0.25%` Base Risk)

- **Default (`v53_nonov_5idx14_ger40cap1_025pct`)**: 10.73yr **`+4046.7R`** (Calmar `8.44`, DD `14.02%`) | Blind Holdout `1x` **`+1381.1R`** (Calmar **`6.60`**) | `1.30x` Stress HO `+1200.6R` (Calmar `5.57`)
- **Prop Fortress (`v53_prop_all6idx14_ger40cap1_025pct`)**: Blind Holdout `1x` **`+1331.0R`** (Calmar **`6.36`**, DD `11.78%`)
- **Personal Iso-Unit (`v53_personal_idx050pct_fx025pct`)**: 10.73yr **`+5725.6R`** | Blind Holdout `1x` **`+1986.1R`** (Calmar `6.64`, DD `19.32%`)

## Bundle Contents

| File | Purpose |
| :--- | :--- |
| [`deployed_config.json`](deployed_config.json) | Live config for `mt5_live_runner.py` & `V53DeploymentEngine` (`6` verified profiles, broker presets, risk tiers, caps, lockouts) |
| [`DEPLOYED_FLEET_MANIFEST.json`](DEPLOYED_FLEET_MANIFEST.json) | Dashboard-discretion manifest (`45` default active + `15` optional overlapping peers with exact overlap links) |
| [`FLEET_MANIFEST.json`](FLEET_MANIFEST.json) | Full `60`-strategy manifest with per-strategy 10.73yr & Dual-Era Blind Holdout `1x` / `stress13x` metrics |
| [`PORTFOLIO_10YR_REPORT.json`](PORTFOLIO_10YR_REPORT.json) | Complete simulated metrics for all `6` profiles, `v5.2` `1:2` baseline, risk ladder, and 2-Step `10/5/10` prop challenges |
| [`V5_3_DEPLOYMENT_HANDOFF.md`](V5_3_DEPLOYMENT_HANDOFF.md) | Operator & live deployment handoff specification and pre-flight checklist |
| `strategies/<SYMBOL>/<STRATEGY_ID>.py` | `60` standalone Python strategies (`16` at `sl_multiplier=0.50`, `44` at `1.00`) |
| `models/V53_META_AND_CROSS_FILTERS.json` | Frozen Discovery-trained Wave 10/11/12 cross-market meta-filter models and rules |

## Quick Verification

```powershell
[Environment]::SetEnvironmentVariable("OPENBLAS_NUM_THREADS","1"); [Environment]::SetEnvironmentVariable("MKL_NUM_THREADS","1"); [Environment]::SetEnvironmentVariable("OMP_NUM_THREADS","1")
.venv\Scripts\python.exe -u scripts/build_v53_deployment_handoff.py --verify-only
```

Active Symbols (15): `AUDJPY`, `AUDUSD`, `DJI30`, `EURJPY`, `EURUSD`, `FRXEUR`, `GBPJPY`, `GBPUSD`, `GER40`, `HKXHKD`, `SPXUSD`, `UKXGBP`, `USDCAD`, `USDCHF`, `XAUUSD`.
