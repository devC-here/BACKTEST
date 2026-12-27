# Workspace Operations, `/swarm` & Cloud Compute Rules (Auto-Applied)

These workspace-root rules apply across `d:\PROJECT\TRD\MODELS GENERATIONS\BACKTEST\` and supersede any sequential defaults:

1. **Mandatory `/swarm` Multi-Agent Orchestration**:
   - **Always use `/swarm`** (`swarm` tool + `.system_generated/swarm/plan.json` per `swarm_pane`) for all substantive engineering, research, strategy discovery, diagnostics, and verification tasks.
   - **Spawn parallel swarm workers** (`swarm(action="add", ...)`) with clean, orthogonal file and symbol/family ownership so independent tracks execute concurrently rather than sequentially.
   - Use `invoke_subagent` / `run_workflow` only for supplemental read-only/isolated fan-outs when a `/swarm` board is unavailable.

2. **Maximum Parallelism Across `K1..K5` Cloud & Local Compute**:
   - Saturate all 5 Kaggle accounts (`K1..K5`) concurrently using `ThreadPoolExecutor` async pushes, `--symbols` sharding, and reactive `schedule` / `swarm_wait` wakeups (never blocking sleep/poll loops):
     - **CPU Batch Pool (`21` concurrent slots)**: `K2=5`, `K3=5`, `K4=5`, `K5=5`, `K1=1`.
     - **GPU (`NvidiaTeslaT4`, `~30h/wk`) & TPU (`TpuV5E8`, `100h/wk`)**: Stack alongside CPU slots for extra concurrent VMs and tensor pre-screening (`len(grid) > 200`).
   - **Kaggle Guardrails**: Keep `"is_private": true` and `"enable_internet": false`; preserve `.parquet` files with `-t` on dataset updates; search `/kaggle/input` via `rglob` / explicit dataset paths; keep `colab-mcp` unused unless explicitly requested.

3. **Host, Shell & Protected Asset Guardrails**:
   - **Local `7.28 GB` RAM Cap**: Always set `$env:OPENBLAS_NUM_THREADS="1"; $env:MKL_NUM_THREADS="1"; $env:OMP_NUM_THREADS="1"` in local Python commands (`workers <= 2`) and never load 10-year raw tick parquets locally (offload heavy tick evaluations to `K1..K5`).
   - **PowerShell Syntax**: Never use `&&` (use `; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE };`) and never nest double quotes inside `python -c "..."` (use `@' ... '@ | .venv\Scripts\python.exe -u -`).
   - **Protected Assets**: Never modify `tick_engine/core/engine.py`, `USDJPY` (permanently excluded), `USATECHIDXUSD`, or credential files.
