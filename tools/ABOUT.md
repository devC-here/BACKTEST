# `tools/` — Local Volatility GUI, URL Indexer & Remote VM Helpers

## Purpose & Role

Utility launchers and desktop tools supporting `BACKTEST/`: an interactive Numba-accelerated EURUSD volatility/range/Renko chart GUI, the `DIRECT_SCRIPT_URLS.{json,md}` generator, and Windows `.bat` helpers for dispatching jobs to / opening VS Code on a remote VM.

## Core Files & Key Symbols

| File | Size / Lines | Key Symbols | Inputs / Outputs & Role |
| :--- | :---: | :--- | :--- |
| `eurusd_volatility_gui.py` | 712 L (30,105 B) | Class: `VolatilityChartApp(_setup_style, _build_ui, _setup_axes, _on_slider_change, _load_available_files, ...)`; Funcs: `numba_build_range_bars`, `numba_build_renko_bars`, `numba_cumulative_volatility`, `main` | Desktop GUI for exploring EURUSD range bars, Renko bars, and cumulative volatility |
| `generate_direct_script_urls.py` | 272 L (13,094 B) | `generate`; `__main__` | Generates root `DIRECT_SCRIPT_URLS.json` and `DIRECT_SCRIPT_URLS.md` |
| `dispatch_to_vm.bat` | 2,456 B | Windows batch script | Remote VM dispatch helper (paired with legacy guide in `docs/REMOTE_VM_COMPUTATION_HARNESS_GUIDE.md`) |
| `open_remote_vscode.bat` | 602 B | Windows batch script | Opens remote VS Code session |
| `start_volatility_gui.bat` | 532 B | Windows batch script | Launches `eurusd_volatility_gui.py` via `.venv` |

## Governing AGENTS.md Rules

- Never hardcode or print VM credentials inside `tools/` docs or commits; never touch `docs/AZURE_VM_CREDENTIALS.md`.
- Keep local GUI data loads small (`<= 7.28 GB` RAM cap); set single-threaded BLAS env vars before launching Python tools.
- Governed by [`../AGENTS.md`](../AGENTS.md).
