# `deployable_10yr_fleet/symbol_reports/` — Per-Symbol Multi-Family Diagnostics

## Purpose & Role

Stores aggregated per-symbol discovery diagnostic JSONs summarizing tested strategy families before composite promotion.

## Core Files & Key Symbols

| File | Size | Schema Keys & Contents |
| :--- | ---: | :--- |
| `EURUSD_summary.json` | 46,986 B | Keys: `symbol` (`"EURUSD"`), `families` (`list[18]`), `family_top_diagnostics` (`list[18]`), `raw_winners_count` (`0`), `dedup_certified_count` (`0`), `certified_strategies` (`list[0]`). |
| `GBPJPY_summary.json` | 54,395 B | Keys: `symbol` (`"GBPJPY"`), `families` (`list[21]`), `family_top_diagnostics` (`list[21]`), `raw_winners_count` (`0`), `dedup_certified_count` (`0`), `certified_strategies` (`list[0]`). |

## Governing AGENTS.md Rules

- Read-only diagnostic artifacts; keep local JSON reads lightweight.
