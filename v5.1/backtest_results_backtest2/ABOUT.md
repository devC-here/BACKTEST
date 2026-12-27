# `v5.1/backtest_results_backtest2/` — 10-Week Forward OOS Evaluation (`backtest-2`)

## Purpose & Role

Evaluates the frozen 52-strategy `v5.1` fleet strictly causally on **10 unseen forward weeks (`2026-10-04` to `2026-12-11`)** (`tick_engine.core.engine.run_matching_loop`, `enforce_subsequent_tick=True`) with causal historical warmup prepended strictly prior to Week 1 (`12` wks Stocks, `4` wks Metals/Indices, `2` wks FX). Zero currency symbols appear in exported reports.

## Key Subfolders (`raw_shards/`, 5 Shards × 4 Files = 20 Files)

| Shard Subdir | Files | Total Bytes |
| :--- | :--- | ---: |
| `raw_shards/fx_s1/` | `shard_summary_fx_s1.json`, `trades_1x_fx_s1.csv`, `trades_stress13x_fx_s1.csv`, `trd-v51-bt2-fx-s1.log` | 45,400 B |
| `raw_shards/fx_s2/` | Same 4-file shard schema (`fx_s2`) | 108,209 B |
| `raw_shards/fx_s3/` | Same 4-file shard schema (`fx_s3`) | 44,891 B |
| `raw_shards/ma_indices/` | Same 4-file shard schema (`ma_indices`) | 29,885 B |
| `raw_shards/ma_metals/` | Same 4-file shard schema (`ma_metals`) | 9,983 B |

## Core Files & Key Schemas

- `V51_BACKTEST2_FORWARD_REPORT.md` (`7,198` B, 78 lines) — Human-readable forward OOS scorecard & week-by-week table.
- `V51_BACKTEST2_FORWARD_REPORT.json` (`408,023` B) — Keys: `generated_utc`, `era`, `window_utc`, `lot_divisor`, `risk_pct_per_r`, `span_years`, `manifest_strategy_count`, `raw_trades_1x_count`, `raw_trades_stress13x_count`.
- `raw_shards_era_spans.json` (`7,468` B) — Shard harvest manifest & era spans.
- **Trade CSVs (15 files, 215 B–118 KB)**: `v51_backtest2_raw_trades_{1x,stress13x}.csv`, `trades_bt2_v51_{all_raw,all_shield24_ccy4,all_shield24_stress13x,nonov_shield20,nonov_shield24_ccy4,nonov_shield24_stress13x,shield8,strict_only_shield20}.csv`, `trades_bt2_{deriv_13sym_shield24_ccy4,fx_only_nonov_shield20,indices_only_nonov_shield8_1x,non_fx_only_shield12,stocks_only_nonov_shield8_1x}.csv`.

## Headline Forward OOS Result

- `v51_nonov_shield24_ccy4` (`1x`): `320` trades, `37.19%` win, `-14.18R`, PF `0.917`, DD `8.18%`. (`fx_only_nonov_shield20`: `229`t, `+4.08R`, PF `1.033`; `indices_only`: `-9.55R`, PF `0.666` — motivating `v5.2` Wave 10–12 meta-filter & half-SL research.)

## Governing AGENTS.md Rules

- Forward OOS validation artifacts only — strictly zero refitting on `backtest-2`.
