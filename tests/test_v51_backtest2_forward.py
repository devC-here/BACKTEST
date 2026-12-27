#!/usr/bin/env python3
"""Unit tests for `scripts/dispatch_v51_backtest2_forward.py`."""
from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import scripts.dispatch_v51_backtest2_forward as bt2  # noqa: E402
import scripts.dispatch_v51_full10yr_backtest as full10  # noqa: E402
import scripts.simulate_v51_backtest2_forward as sim2  # noqa: E402


def test_bt2_dry_run_all_8_shards_and_dataset_sources(tmp_path: Path) -> None:
    bundles = bt2.dry_run_backtest2(accounts="2,6", work_dir=tmp_path)
    assert len(bundles) == 5
    total_strats = sum(int(b["strategy_count"]) for b in bundles)
    assert total_strats == 52

    seen_syms = set()
    for b in bundles:
        bt2.validate_bt2_shard_kernel_bundle(b)
        meta = b["meta"]
        assert meta["is_private"] is True
        assert meta["enable_internet"] is False
        assert meta["enable_gpu"] is False
        assert meta["enable_tpu"] is False
        assert bt2.BACKTEST2_DATASET_SLUG in meta["dataset_sources"]
        seen_syms.update(b["symbols"])

    assert len(seen_syms) == 13
    for ex in bt2.EXCLUDED_SYMBOLS:
        assert ex not in seen_syms


def test_bt2_respects_k1_slot_limit_when_included() -> None:
    ctx = full10.load_v51_fleet_context()
    shards = full10.partition_strategies_into_shards(ctx)
    assignments = full10.assign_shards_to_accounts(shards, full10.parse_accounts("1,2,6"))
    k1_slots = sum(1 for _, iid in assignments if iid == 1)
    assert k1_slots <= 1
    assert len(assignments) == 5


def test_bt2_merge_harvested_shards_dedup_and_zero_dollar(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw_shards"
    out_dir = tmp_path / "out"
    sdir = raw_dir / "ma_indices"
    sdir.mkdir(parents=True)

    (sdir / "shard_summary_ma_indices.json").write_text(
        json.dumps({
            "shard_id": "ma_indices",
            "era": bt2.FORWARD_ERA_NAME,
            "symbols": ["SPXUSD"],
            "strategy_count": 1,
            "trades_1x_count": 1,
            "trades_stress13x_count": 1,
            "symbol_era_spans": [{
                "symbol": "SPXUSD",
                "era": bt2.FORWARD_ERA_NAME,
                "min_ts_ms": 1791072000000,
                "max_ts_ms": 1796990400000,
            }],
            "elapsed_sec": 3.5,
        }),
        encoding="utf-8",
    )
    row = "SPXUSD_IX_TEST,SPXUSD,index,STRICT_DEPLOYABLE,1,1,era_2026_10_12,1,1,1791100000000,1791100001000,1791120000000,1,42.5,20.0,45.0,2,0.5,1.25,1.25\n"
    header = ",".join(bt2.TRADE_CSV_COLUMNS) + "\n"
    (sdir / "trades_1x_ma_indices.csv").write_text(header + row + row, encoding="utf-8")
    (sdir / "trades_stress13x_ma_indices.csv").write_text(header + row, encoding="utf-8")

    merged = bt2.merge_harvested_bt2_shards(raw_shards_dir=raw_dir, out_dir=out_dir, expected_shards=["ma_indices"])
    assert merged["merged_trades_1x"] == 1
    assert merged["merged_trades_stress13x"] == 1
    assert bt2.FORWARD_ERA_NAME in merged["era_spans_global"]
    assert "$" not in (out_dir / bt2.MASTER_ERA_SPANS_PATH.name).read_text(encoding="utf-8")


def test_bt2_forward_simulation_smoke(tmp_path: Path) -> None:
    rdir = tmp_path / "res"
    rdir.mkdir()
    header = ",".join(bt2.TRADE_CSV_COLUMNS) + "\n"
    rows = [
        "EURUSD_T1,EURUSD,forex,STRICT_DEPLOYABLE,1,1,era_2026_10_12,1,1,1791100000000,1791100001000,1791103600000,1,20.0,15.0,30.0,2,0.5,1.3,1.3\n",
        "SPXUSD_T1,SPXUSD,index,STRICT_DEPLOYABLE,1,1,era_2026_10_12,2,1,1791700000000,1791700001000,1791703600000,1,30.0,20.0,40.0,2,0.5,1.5,1.5\n",
        "AAPL_T1,AAPL,stock,PORTFOLIO_COMPONENT,1,0,era_2026_10_12,3,1,1792300000000,1792300001000,1792303600000,1,-10.0,15.0,30.0,1,0.5,-1.0,-1.0\n",
    ]
    (rdir / "v51_backtest2_raw_trades_1x.csv").write_text(header + "".join(rows), encoding="utf-8")
    (rdir / "v51_backtest2_raw_trades_stress13x.csv").write_text(header + "".join(rows), encoding="utf-8")
    (rdir / "raw_shards_era_spans.json").write_text(
        json.dumps({
            "symbol_era_spans": [
                {"symbol": sym, "era": bt2.FORWARD_ERA_NAME, "min_ts_ms": 1791072000000, "max_ts_ms": 1796990400000, "holdout_min_ts_ms": 1791072000000, "holdout_max_ts_ms": 1796990400000}
                for sym in ("EURUSD", "SPXUSD", "AAPL")
            ]
        }),
        encoding="utf-8",
    )
    mf = tmp_path / "mf.json"
    mf.write_text(
        json.dumps({
            "strategies": [
                {"strategy_id": "EURUSD_T1", "symbol": "EURUSD", "asset_class": "forex", "tier": "STRICT_DEPLOYABLE"},
                {"strategy_id": "SPXUSD_T1", "symbol": "SPXUSD", "asset_class": "index", "tier": "STRICT_DEPLOYABLE"},
                {"strategy_id": "AAPL_T1", "symbol": "AAPL", "asset_class": "stock", "tier": "PORTFOLIO_COMPONENT"},
            ]
        }),
        encoding="utf-8",
    )
    rep = sim2.run_backtest2_forward_simulation(results_dir=rdir, manifest_path=mf)
    assert rep["experiments"]["v51_nonov_shield24_ccy4"]["summary"]["trades"] == 3
    assert rep["experiments"]["deriv_13sym_shield24_ccy4"]["summary"]["trades"] == 2
    assert "$" not in (rdir / "V51_BACKTEST2_FORWARD_REPORT.json").read_text(encoding="utf-8")
    assert "$" not in (rdir / "V51_BACKTEST2_FORWARD_REPORT.md").read_text(encoding="utf-8")
