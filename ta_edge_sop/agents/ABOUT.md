# `ta_edge_sop/agents/` — TA Specialist Fleet Roster

## Purpose & Role

Declarative JSON charter (`FLEET_ROSTER.json`) defining the `TA_6_SPECIALIST_FLEET`, anti-rediscovery rules, Wave 2 agent outputs, Waves 6–9 combo SOP scripts, and Waves 10–34 + Dual-T4 GPU tensor combo scripts.

## Core Files & Key Symbols

| File | Size / Lines | Key Schema / Contents | Role |
| :--- | :---: | :--- | :--- |
| `FLEET_ROSTER.json` | 9,824 B (178 L) | Top keys: `fleet_name` (`TA_6_SPECIALIST_FLEET`), `partition` (`Weeks 101..200 Middle-100 Holdout \| Weeks 1..100 + 201..300 Discovery`), `rules` (`cross_symbol_simultaneous: true`, `per_symbol_cap: 0`, `same_symbol_clone_overlap_pct: 50.0`, `holdout_quarantine`, `anti_rediscovery_seeds`), `combo_sop_waves` (`combo_w6..w9`), `agents` (6 Wave 2 specialists + `wave10_11_and_gpu_combo_fleet` covering `combo_w10..w34` & `gpu_ta_tensor_combo_engine.py`) | Fleet manifest & anti-rediscovery rule contract consumed by SOP orchestrators and docs (see [`../../.agents/skills/ta-agent-fleet/SKILL.md`](../../.agents/skills/ta-agent-fleet/SKILL.md)) |

## Governing AGENTS.md Rules

- Keep `cross_symbol_simultaneous: true` and `per_symbol_cap: 0`; reject only same-symbol clones (`>= 50%` overlap).
- Never feed Holdout (`Weeks 101..200`) into miner scripts.
- Governed by [`../../AGENTS.md`](../../AGENTS.md).
