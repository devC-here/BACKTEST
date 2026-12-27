# `tick_engine/reporting/` — Certified Run Manifests & Hashing

## Purpose & Role

Produces reproducible, tamper-evident JSON certification manifests by hashing strategy/engine source files and tick datasets (SHA-256) alongside institutional statistical metrics.

## Core Files & Key Symbols

| File | Lines | Key Symbols | Inputs / Outputs & Role |
| :--- | :---: | :--- | :--- |
| `run_manifest.py` | 266 | `compute_file_hash`, `compute_code_hash`, `compute_statistical_metrics`, `create_certified_run_manifest` | Computes SHA-256 digests over code and datasets, calculates Sharpe/Sortino/PF/DD/streak metrics from trade arrays, and emits certified run manifest JSONs |

## Governing AGENTS.md Rules

- Governed by [`../../AGENTS.md`](../../AGENTS.md) and [`../../.agents/rules/quant_trading_rules.md`](../../.agents/rules/quant_trading_rules.md).
- Preserve reproducible audit hashes; never fudge or synthesize missing trade arrays.
