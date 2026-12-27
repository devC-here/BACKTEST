# `docs/` — SOPs, Quantitative Audits & Operational Guides

## Purpose & Role

Reference library of Standard Operating Procedures (SOPs), forensic bias-correction audits, strategy certification & redundancy reports, remote compute guides, the MCP bridge guide, and the 80-champion Excel catalog. Safe markdown filenames and titles are cataloged below; credential-matching files are strictly skipped.

## Core Files & Key Symbols

| File | Size / Lines | Document Title / Contents |
| :--- | :---: | :--- |
| `ARGON4_MCP_BRIDGE.md` | 5,741 B (131 L) | Gemini 4 Argon MCP Server Bridge Reference Guide |
| `AUDIT_AND_BIAS_CORRECTION_REPORT.md` | 12,177 B (180 L) | Quantitative Audit & Forensic Bias Correction Report |
| `DATASET_70_30_SPLIT_STANDARD.md` | 4,234 B (88 L) | Institutional Standard: 70/30 Randomized Week Partitioning |
| `FLEET_REDUNDANCY_PRUNING_AND_72_STRATEGY_PORTFOLIO_AUDIT.md` | 9,826 B (109 L) | Institutional Fleet Redundancy Pruning & 72-Strategy Portfolio Audit |
| `HOW_TO_USE_GEMINI_INSIDE_ANTIGRAVITY.md` | 6,845 B (160 L) | How to Use Gemini (Argon) from Inside Antigravity |
| `INDIVIDUAL_STRATEGY_CERTIFICATION_AND_STRESS_AUDIT.md` | 22,325 B (188 L) | Individual Strategy Certification, Stress Testing & Reliability Audit (85 Hardened Models) |
| `INSTITUTIONAL_STRATEGY_VERIFICATION_PLATFORM_REPORT.md` | 8,784 B (113 L) | Institutional Strategy Verification Platform: Production Fleet Audit & Hardening Report |
| `MARKET_REGIMES_SESSIONS_AND_DOLLAR_VIABILITY_AUDIT.md` | 8,151 B (89 L) | Market Regime, Session Coverage & Strategy Dollar Viability Audit (85 Hardened Strategies) |
| `PROJECT_TREE_AND_CHANGELOG.md` | 30,242 B (500 L) | Project Directory Tree & Turn-by-Turn Changelog |
| `REMOTE_VM_COMPUTATION_HARNESS_GUIDE.md` | 12,272 B (213 L) | Azure VM Remote Computation Harness Guide for BACKTEST Engine |
| `SOP_3Y_TRAIN_2Y_TEST.md` | 9,543 B (129 L) | Standard Operating Procedure (SOP): 10-Block (6-Month Unit) Validation Protocol |
| `SOP_NEW_SYMBOL_ALPHA_DISCOVERY.md` | 24,371 B (195 L) | Standard Operating Procedure (SOP): Systematic Alpha Discovery & Production Fleet Certification for New Symbols |
| `SOP_STRATEGY_TESTING_AND_DEPLOYMENT_QUALIFICATION.md` | 17,459 B (219 L) | Standard Operating Procedure (SOP): Quantitative Strategy Testing & Live Deployment Qualification |
| `STRATEGY_CATALOG_80_CHAMPIONS.xlsx` | 20,262 B | Binary Excel workbook cataloging 80 champion strategies (metadata only; not loaded into RAM) |
| *(1 protected credential file)* | 4,722 B | `[PROTECTED SECRET/SESSION FILE — DO NOT READ OR ECHO]` (`AZURE_VM_CREDENTIALS.md` — name flagged; skipped unread) |

## Governing AGENTS.md Rules

- **Secret Protection**: Never read, print, commit, or copy contents of credential-matching files in `docs/` (including `AZURE_VM_CREDENTIALS.md`) or `.kaggle_accounts/`.
- Refer to [`../AGENTS.md`](../AGENTS.md) and [`../.agents/rules/quant_trading_rules.md`](../.agents/rules/quant_trading_rules.md) for current cloud compute, causality, and holdout-quarantine policy.
