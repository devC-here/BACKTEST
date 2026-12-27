# `sop/` — Dual-Partition Validation & Zero-Bias Audit Harness

## Purpose & Role

Provides institutional methodology manuals covering backtesting biases and dual-partition validation, plus two CLI audit scripts that verify strategy files for lookahead bias (`verify_zero_bias_harness.py`) and run dual-partition symbol SOP audits (`run_symbol_sop_audit.py`).

## Core Files & Key Symbols

| File | Lines | Key Symbols / CLI Flags | Role |
| :--- | :---: | :--- | :--- |
| `BACKTESTING_METHODOLOGY_BIAS_AND_SOLUTIONS_MANUAL.md` | 287 | Manual | Institutional Backtesting Methodology: Biases, Forensic Case Studies, and Solutions Manual |
| `STANDARDIZED_OPERATING_PROCEDURE_DUAL_VALIDATION.md` | 98 | SOP | Quantitative Symbol Alpha Discovery & Dual-Partition Verification SOP |
| `run_symbol_sop_audit.py` | 355 | `get_holdout_weeks`, `generate_candidates_for_symbol`, `evaluate_week_batch`, `run_evaluation_across_weeks`, `main`; flags `--symbol`, `--workers` | Runs dual-partition symbol candidate generation & batch evaluation |
| `verify_zero_bias_harness.py` | 130 | `audit_file`, `main`; flags `--dir`, `--file` | Static/structural zero-bias auditor checking strategy files for common lookahead/leakage patterns |

## Governing AGENTS.md Rules

- Complement `verify_zero_bias_harness.py` with `ta_edge_sop.ta_core.smoke_test_rendered_strategy` (Gate-0 truncation test) for all v5.x strategies.
- Keep `--workers <= 2` locally on the `7.28 GB` RAM host and set `OPENBLAS_NUM_THREADS=1; MKL_NUM_THREADS=1; OMP_NUM_THREADS=1`.
- Governed by [`../AGENTS.md`](../AGENTS.md).
