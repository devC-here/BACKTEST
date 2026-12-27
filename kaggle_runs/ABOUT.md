# `kaggle_runs/` — Cloud Kernel Bundles & Harvested Output Staging

## Purpose & Role

Stores generated Kaggle cloud kernel bundles (`kernel-metadata.json`, shard scripts `run_*.py`, frozen fleet manifests), dispatch manifests (`wave*_dispatch_manifest.json`), and harvested `.parquet`/`.json`/`.log` outputs for Waves 9, 10, 11, 12, and 14 (`k1` CPU + 2× GPU + TPU 4-slot topology).

## Key Subfolders

| Wave Subfolder | Slots | Status / Harvest | Objective |
| :--- | :---: | :--- | :--- |
| [`wave9_payoff/`](wave9_payoff/ABOUT.md) | 4 (`1` CPU, `2` GPU, `1` TPU) | Harvested (`harvest/` populated) | Wave 9 v5.2 multi-tranche payoff engineering 10-year tick-exact backtest (`55`-strategy manifest) |
| [`wave10_whitebox/`](wave10_whitebox/ABOUT.md) | 4 (`1` CPU, `2` GPU, `1` TPU) | Harvested (`harvest/` populated) | Wave 10 v5.2 white-box meta-labeling trade-feature extraction (`60`-strategy manifest, `ARCH_00_BASELINE`) |
| [`wave11_m15_panel/`](wave11_m15_panel/ABOUT.md) | 4 (`1` CPU, `2` GPU, `1` TPU) | Harvested (`harvest/` populated) | Wave 11 strictly causal 15-symbol 10-year M15 bar + microstructure panel (`zstd` parquet) |
| [`wave12_indices_half_sl/`](wave12_indices_half_sl/ABOUT.md) | 4 (`1` CPU, `2` GPU, `1` TPU) | Harvested (`harvest/` populated) | Wave 12 tick-exact 19-index-strategy tight-SL variant sweep (`5` SL variants) |
| [`wave14_idx_giveback/`](wave14_idx_giveback/ABOUT.md) | 4 (`1` CPU, `2` GPU, `1` TPU) | Pushed (no `harvest/` yet) | Wave 14 tick-exact 19-index-strategy giveback-lock variant sweep (`7` variants at `0.5x` SL, `2.0x` max lot) |

## Core Files & Key Symbols

No loose files live at `kaggle_runs/` root; every wave owns its `wave*_dispatch_manifest.json`, 4 shard directories, and (once harvested) `harvest/` subdirectory. Corresponding generators/harvesters live in [`../scripts/ABOUT.md`](../scripts/ABOUT.md) (`dispatch_k1_v52_*.py`) and `../v5.4_streak_lab/dispatch_k1_idx_giveback_10yr.py`.

## Governing AGENTS.md Rules

- **Private / Offline Kernels**: keep `"is_private": true` and `"enable_internet": false`; never read `.kaggle_accounts/` or print Kaggle usernames/tokens/secrets in docs.
- **Local RAM Cap**: never load multi-MB/55 MB harvested `.parquet` files into RAM during lightweight navigation — inspect filenames, sizes, and JSON summaries only.
- Note on accounts: workspace-global rules mandate single-account `k1` offloading; `BACKTEST/AGENTS.md` documents historical `K1..K5` multi-account capacity.
