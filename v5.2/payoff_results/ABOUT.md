# `v5.2/payoff_results/` — Payoff & Multi-Tranche Engineering Outputs

## Purpose & Role

Archives the 10-year raw-tick payoff-architecture and multi-tranche portfolio engineering matrix across the `v5.2` fleet. Companion narrative: `../V5_2_PAYOFF_ENGINEERING_REPORT.md` (`80 KB`, 660 lines).

## Core Files & Key Schemas

| File | Size | Schema / Purpose |
| :--- | ---: | :--- |
| `V52_PAYOFF_ENGINEERING_REPORT.json` | 1,259,936 B | Schema `trd_v52_payoff_engineering_report_v1`. Keys: `generated_utc`, `input_parquet`, `era_spans_json`, `passes_evaluated`, `architectures`, `runtime_stats`, `discovery_routing`, `raw_payoff_distributions`. |
| `shard_summary_all.json` | 21,612 B | Keys: `status`, `errors_count`, `slots_count`, `expected_slots`, `strategy_count`, `symbol_count`, `symbols`, `merged_parquet`, `merged_era_spans`. |
| `v52_payoff_era_spans.json` | 11,192 B | Keys: `slots_harvested`, `expected_slots`, `symbols_count`, `symbol_era_spans`, `era_spans_global`. |
| `v52_payoff_10yr_trades.parquet` | 27,160,176 B | Merged 10-year payoff-architecture trade matrix (**do NOT load locally**). |

## Governing AGENTS.md Rules

- Keep local RAM light (`7.28 GB` cap); never load `v52_payoff_10yr_trades.parquet` locally.
