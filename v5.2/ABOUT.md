# `v5.2/` — TRD v5.2 Expansion Fleet & Wave 10–12 ML/Payoff Engineering

## Purpose & Role

Expands the `v5.1` fleet (`52` strategies, `13` symbols) to **`60` strategies across `15` active symbols** (adding `DJI30` `3` strats and `GER40` `5` strats) and houses the **Wave 10–12 research outputs**: payoff & multi-tranche engineering (`payoff_results/`), white-box meta-labeling v1 & v2 (`whitebox_meta/`, `milestones/M10_V2_WHITEBOX_META/`), cross-symbol anticipation & bad-entry vetoes (`cross_market/`), tight half-SL equity-index engineering (`indices_half_sl/`), and `472` wave discovery JSONs (`wave_reports/`).

> Note: Root manifests (`FLEET_MANIFEST.json`, `DEPLOYED_FLEET_MANIFEST.json`, `PORTFOLIO_10YR_REPORT.json`, `deployed_config.json`) still carry the `v5.1` (`52`-strategy) base snapshot; the updated 60-strategy `v5.2` manifests reside under `whitebox_meta/v52_60strat_manifest.json` and `milestones/M10_V2_WHITEBOX_META/`.

## Summary Statistics

- **Symbols in `strategies/`**: `15` (`AUDJPY`, `AUDUSD`, `DJI30`, `EURJPY`, `EURUSD`, `FRXEUR`, `GBPJPY`, `GBPUSD`, `GER40`, `HKXHKD`, `SPXUSD`, `UKXGBP`, `USDCAD`, `USDCHF`, `XAUUSD`)
- **Strategy files**: `60` `.py` (`15` single + `45` composite) + `3` overlap-rejected `.py` (`rejected_overlap/`)
- **Wave reports**: `472` `.json` files (`wave_reports/`)
- **Research parquets** (do not load locally): 145 MB M15 panel (`cross_market/`), 27 MB payoff trades (`payoff_results/`), 7.3 MB 60-strat feature trades (`whitebox_meta/`), 6.3 MB 19-idx SL variants (`indices_half_sl/`).
- **Key markdown docs (8 root `.md` files)**:
  - `README.md` (`18,416` B, 92L), `V5_1_BACKTEST_AND_DEPLOYMENT_REPORT.md` (`13,969` B, 135L), `V5_1_DEPLOYMENT_HANDOFF.md` (`14,707` B, 171L) — carried over from `v5.1`
  - `V5_2_PAYOFF_ENGINEERING_REPORT.md` (`80,097` B, 660L) — Payoff & multi-tranche engineering report
  - `V5_2_WHITEBOX_META_REPORT.md` (`13,946` B, 124L) — Wave 10 v1 white-box meta-labeling report
  - `V5_2_WHITEBOX_META_V2_REPORT.md` (`25,577` B, 181L) — Wave 10 v2 (1R-normalized, confound-free) report
  - `V5_2_CROSS_MARKET_BAD_ENTRY_REPORT.md` (`21,216` B, 148L) — Wave 11 cross-symbol anticipation report
  - `V5_2_INDICES_HALF_SL_REPORT.md` (`26,401` B, 181L) — Wave 12 hybrid tight-SL indices report

## Key Subfolders

| Subfolder | Role | Contents Summary |
| :--- | :--- | :--- |
| `strategies/` | 60-strategy multi-asset roster (`+DJI30`, `+GER40` vs `v5.1`) | `15` symbol subdirs, `60` `.py` (`ABOUT.md` inside) |
| `rejected_overlap/` | Overlap-quarantined index candidates (`<35%` rule) | `HKXHKD/` (1 `.py`), `SPXUSD/` (2 `.py`) (`ABOUT.md` inside) |
| `cross_market/` | Wave 11 15-symbol M15 panel & cross-market veto rules | `3` JSONs + `1` `.parquet` (`145 MB`; `ABOUT.md` inside) |
| `indices_half_sl/` | Wave 12 19-index tight-SL variant trades & formulas | `3` JSONs + `1` `.parquet` (`6.3 MB`; `ABOUT.md` inside) |
| `milestones/M10_V2_WHITEBOX_META/` | Frozen Wave 10 v2 milestone snapshot | `6` JSONs + `2` `.md` (`ABOUT.md` inside) |
| `payoff_results/` | Payoff & multi-tranche 10yr trade matrix & report | `3` JSONs + `1` `.parquet` (`27.2 MB`; `ABOUT.md` inside) |
| `whitebox_meta/` | Wave 10 v1/v2 white-box meta-labeling formulas & trades | `7` JSONs + `1` `.parquet` (`7.3 MB`; `ABOUT.md` inside) |
| `wave_reports/` | Combined `v5.1` + `v5.2` discovery & multi-slot wave JSONs | `472` `.json` files (`ABOUT.md` inside) |

## Governing AGENTS.md Rules

- Discovery-only model training (`pass_type=1x, is_holdout=0`) with embargo — zero Holdout refitting.
- Never load large `.parquet` or multi-MB trade artifacts locally (`7.28 GB` RAM cap).
- `USDJPY` and `USATECHIDXUSD` permanently excluded.
