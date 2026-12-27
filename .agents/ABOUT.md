# `.agents/` — Local Rules, Skills & MCP Bridge

## Purpose & Role

Holds workspace-local Antigravity customization artifacts for `BACKTEST/`: causal backtesting guardrails (`.agents/rules/`), the 6-specialist Technical Analysis fleet skill (`.agents/skills/ta-agent-fleet/`), and the local Gemini 4 Argon Chrome-debug MCP server (`argon4_mcp_server.py`). Read-only catalog — do not modify rule or skill definitions unless explicitly asked.

## Key Subfolders

| Subfolder | Role |
| :--- | :--- |
| `rules/` | Auto-applied quantitative backtesting, causality, and holdout-quarantine rules (`quant_trading_rules.md`) |
| `skills/ta-agent-fleet/` | Skill definition (`SKILL.md`) for running the 6-specialist Wave 2 TA discovery fleet in `ta_edge_sop/` |

## Core Files & Key Symbols

| File | Lines | Key Symbols / Schema | Inputs / Outputs & Role |
| :--- | :---: | :--- | :--- |
| `argon4_mcp_server.py` | 212 | `check_chrome_status`, `ensure_chrome_debug`, `ask_argon4`; `__main__` | MCP stdio server bridging Antigravity to Chrome-debug Gemini 4 Argon session; referenced by `mcp_config.json` |
| `mcp_config.json` | — | JSON (`mcpServers.argon4-bridge`, 278 B) | Launches `.venv/Scripts/python.exe .agents/argon4_mcp_server.py` (`timeoutSeconds: 300`); mirrors root `../mcp_config.json` |
| `rules/quant_trading_rules.md` | 24 | Rules 1–4 (protected `tick_engine`, `ta_edge_sop.lib`, Gate-0 causality, 10-yr discontinuous split & holdout quarantine, legacy `strategies/`) | Auto-applied workspace rule enforcing `closed='right', label='right'` causal bars, zero `.bfill()`, `USDJPY`/`USATECHIDXUSD` exclusion, and `1.30x` spread + `0.35p` slip stress |
| `skills/ta-agent-fleet/SKILL.md` | 26 | YAML skill `ta-agent-fleet` | Documents the 6 Wave 2 specialists (`wave2_01..wave2_06`), `WARMUP_PREV_WEEKS=2` lookback caps (`H4<=52`, `H1<=120`, `M30/M15<=200`), unlimited per-symbol depth, and 2x3 parallel execution |

## Governing AGENTS.md Rules

- Governed by [`../AGENTS.md`](../AGENTS.md) and root `d:\PROJECT\AGENTS.md`.
- Never modify `tick_engine/core/engine.py`, `USDJPY`, `USATECHIDXUSD`, or credential files.
- Keep `rules/` and `skills/` read-only during documentation passes; follow UTF-8 without BOM when authoring rules or skills.
