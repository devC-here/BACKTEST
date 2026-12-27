# `data_splits/` — Canonical Split Registries & Clean-Weeks Quality Gate

## Purpose & Role

Stores the machine-readable partition manifests and tick-data quality registry enforcing the Centered Middle-100 Holdout standard (`Weeks 1..100` + `201..300` Discovery vs `Weeks 101..200` Quarantined Holdout) across the 14 FX assets, plus the generator script for rebuilding chronological splits.

## Core Files & Key Symbols

| File | Size / Lines | Key Symbols / Schema | Role |
| :--- | :---: | :--- | :--- |
| `generate_chronological_splits.py` | 61 L (2,390 B) | `generate_chronological_splits`; `__main__` | Generates strictly chronological train/test partitions for all assets into `data_splits/*.json` |
| `clean_weeks_registry.json` | 593,095 B | Keys: `standard` (`Institutional Data Quality Gate (v1.0)`), `requirements` (`min_span_hours: 80.0`, `min_ticks: 15000`, `max_spread_pips: 50.0`, `allow_inverted_quotes: false`, `allow_retrograde_time: false`), `assets` (`10` symbols) | Per-week pass/fail tick-quality registry consumed by `tick_engine.core.dataloader` |
| `master_70_30_splits.json` | 160,892 B | Keys: `standard`, `policy`, `in_sample_range` (`Weeks 1..100` + `201..300`, 200 wks / 66.67%), `holdout_range` (`Weeks 101..200`, 100 wks / 33.33%), `total_assets: 14`, `assets` (`discovery_70`, `holdout_test_30`, etc.) | Centered 100/100/100 split manifest for `AUDCAD`, `AUDJPY`, `AUDNZD`, `AUDUSD`, `EURGBP`, `EURJPY`, `EURNZD`, `EURUSD`, `GBPCHF`, `GBPJPY`, `GBPUSD`, `NZDCAD`, `USDCAD`, `USDCHF` |
| `master_chronological_splits.json` | 160,892 B | Identical schema & 14-asset Centered 100/100/100 partition referenced by `tick_engine/core/config.py` (`SPLITS_FILE`) | Canonical split manifest consumed by `tick_engine.core.dataloader` |

## Governing AGENTS.md Rules

- **Holdout Quarantine**: Never leak `Weeks 101..200` (`holdout_test_30`) into Discovery feature selection, parameter tuning, or compositing.
- For 10-year discontinuous dual-era splits (`era_2015_2019` Weeks `81..180` holdout, `era_2021_2026` Weeks `101..200` holdout), see [`../.agents/rules/quant_trading_rules.md`](../.agents/rules/quant_trading_rules.md) — never stitch across the 2019–2021 gap.
- `USDJPY` and `USATECHIDXUSD` are permanently excluded from active manifests.
