from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import ast
import base64
import csv
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import zlib
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import scripts.dispatch_v51_full10yr_backtest as d10  # noqa: E402
import scripts.simulate_v51_deployed_portfolio as s10  # noqa: E402


def _fake_instance_info(iid: int | str) -> Dict[str, Any]:
    users = {
        1: "devchaudharyyyy",
        2: "devchaudharyyy2",
        3: "roboloxo",
        4: "rohankumarrrrr01",
        5: "hritiknautiyal",
        6: "anushkasinghhh01",
    }
    i = int(iid)
    return {"name": f"K{i}", "username": users[i]}


def _extract_payload_b64(py_code: str) -> Dict[str, Any]:
    tree = ast.parse(py_code)
    for node in tree.body:
        val_node = None
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            tgt = node.targets[0]
            if isinstance(tgt, ast.Name) and tgt.id == "PAYLOAD_B64":
                val_node = node.value
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == "PAYLOAD_B64":
            val_node = node.value
        if val_node is not None:
            b64 = ast.literal_eval(val_node)
            raw = zlib.decompress(base64.b64decode(b64.encode("ascii"))).decode("utf-8")
            return json.loads(raw)
    raise AssertionError("PAYLOAD_B64 not found in kernel script")


def _write_delta_parquet(path: Path, ts_ms: np.ndarray, bid: np.ndarray, ask: np.ndarray, scale: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ts0 = int(ts_ms[0])
    dt = np.empty(len(ts_ms), dtype=np.int64)
    dt[0] = 0
    if len(ts_ms) > 1:
        dt[1:] = ts_ms[1:] - ts_ms[:-1]
    b_i = np.rint(bid * float(scale)).astype(np.int64)
    a_i = np.rint(ask * float(scale)).astype(np.int64)
    sp_i = (a_i - b_i).astype(np.int32)
    table = pa.table({
        "dt": pa.array(dt, type=pa.int64()),
        "b": pa.array(b_i, type=pa.int64()),
        "sp": pa.array(sp_i, type=pa.int32()),
    }).replace_schema_metadata({b"ts0": str(ts0).encode("ascii"), b"scale": str(int(scale)).encode("ascii")})
    pq.write_table(table, str(path), compression="zstd")


def _write_raw_parquet(path: Path, ts_ms: np.ndarray, bid: np.ndarray, ask: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.table({
        "timestamp": pa.array(ts_ms, type=pa.int64()),
        "bid": pa.array(bid, type=pa.float64()),
        "ask": pa.array(ask, type=pa.float64()),
    })
    pq.write_table(table, str(path), compression="zstd")


def _assert_zero_dollars_dir(target_dir: Path) -> List[Path]:
    checked: List[Path] = []
    for p in sorted(target_dir.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in (".csv", ".json", ".md", ".txt"):
            continue
        txt = p.read_text(encoding="utf-8")
        assert "$" not in txt, f"Forbidden '$' in {p}"
        if p.suffix.lower() == ".json":
            obj = json.loads(txt)
            s10.assert_zero_dollar_tree(obj, p.name)
        elif p.suffix.lower() == ".csv":
            with open(p, "r", encoding="utf-8", newline="") as fh:
                reader = csv.reader(fh)
                header = next(reader, [])
                for col in header:
                    cl = col.lower()
                    assert "$" not in cl and "usd" not in cl and "dollar" not in cl, f"Forbidden CSV col {col!r} in {p}"
        checked.append(p)
    return checked


# ---------------------------------------------------------------------------
# 1. Shard Partitioning, Exclusions & Dynamic Manifest Loading
# ---------------------------------------------------------------------------
def test_shard_partitioning_live_manifest_and_exclusions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(d10, "get_instance_info", _fake_instance_info)
    ctx = d10.load_v51_fleet_context()
    shards = d10.partition_strategies_into_shards(ctx)
    shard_ids = [s["shard_id"] for s in shards]
    assert shard_ids == ["fx_s1", "fx_s2", "fx_s3", "ma_metals", "ma_indices"]
    assert sum(len(s["strategies"]) for s in shards) == len(ctx["strategies"])
    assert "USDJPY" not in ctx["active_symbols"]
    assert "USATECHIDXUSD" not in ctx["active_symbols"]

    bundles = d10.dry_run_backtest(accounts="2,6,1,3,4,5", work_dir=tmp_path)
    assert len(bundles) == 5
    k1_bundles = [b for b in bundles if b["iid"] == 1]
    assert len(k1_bundles) <= 1

    for b in bundles:
        meta = b["meta"]
        assert meta["is_private"] is True
        assert meta["enable_internet"] is False
        assert meta["enable_gpu"] is False
        assert meta["enable_tpu"] is False
        assert "machine_shape" not in meta
        sid = b["shard_id"]
        assert meta["id"] == f"{b['username']}/trd-v51-bt10y-{sid.replace('_', '-')}"
        assert meta["title"] == f"TRD V51 BT10Y {sid.replace('_', ' ').upper()}"
        assert f"{b['username']}/{d10.CODE_SYNC_SLUG}" in meta["dataset_sources"]

        py_code = Path(b["py_file"]).read_text(encoding="utf-8")
        payload = _extract_payload_b64(py_code)
        assert payload["shard_id"] == sid
        assert len(payload["strategies"]) == b["strategy_count"]
        assert all("code" in item and "Strategy" in item["code"] for item in payload["strategies"])

    # Verify excluded symbols raise AssertionError
    for bad_sym in ("USDJPY", "USATECHIDXUSD"):
        bad_mf = tmp_path / f"bad_{bad_sym}.json"
        bad_rep = tmp_path / f"rep_{bad_sym}.json"
        bad_mf.write_text(json.dumps({"strategies": [{"strategy_id": f"{bad_sym}_X", "symbol": bad_sym, "file": "x.py"}]}))
        bad_rep.write_text(json.dumps({"v51_non_overlapping_fleet": {"strategy_ids": []}, "v51_diversified_one_per_symbol": {"strategy_ids": []}}))
        with pytest.raises(AssertionError):
            d10.load_v51_fleet_context(manifest_path=bad_mf, report_path=bad_rep, root_dir=tmp_path)


def test_dynamic_manifest_subset_skips_empty_shards_and_picks_up_new_assets(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(d10, "get_instance_info", _fake_instance_info)
    strat_a = tmp_path / "v5.1" / "strategies" / "EURUSD" / "EURUSD_T1.py"
    strat_b = tmp_path / "v5.1" / "strategies" / "XAGUSD" / "XAGUSD_T1.py"
    strat_a.parent.mkdir(parents=True, exist_ok=True)
    strat_b.parent.mkdir(parents=True, exist_ok=True)
    strat_a.write_text("class Strategy:\n    pass\n", encoding="utf-8")
    strat_b.write_text("class Strategy:\n    pass\n", encoding="utf-8")

    mf_p = tmp_path / "FLEET_MANIFEST.json"
    rep_p = tmp_path / "PORTFOLIO_10YR_REPORT.json"
    mf_p.write_text(json.dumps({
        "strategies": [
            {"strategy_id": "EURUSD_T1", "symbol": "EURUSD", "asset_class": "forex", "tier": "STRICT_DEPLOYABLE", "file": "v5.1/strategies/EURUSD/EURUSD_T1.py"},
            {"strategy_id": "XAGUSD_T1", "symbol": "XAGUSD", "asset_class": "metal", "tier": "PORTFOLIO_COMPONENT", "file": "v5.1/strategies/XAGUSD/XAGUSD_T1.py"},
        ]
    }), encoding="utf-8")
    rep_p.write_text(json.dumps({
        "v51_non_overlapping_fleet": {"strategy_ids": ["EURUSD_T1"], "symbols": ["EURUSD"]},
        "v51_diversified_one_per_symbol": {"strategy_ids": ["EURUSD_T1", "XAGUSD_T1"], "symbols": ["EURUSD", "XAGUSD"]},
    }), encoding="utf-8")

    ctx = d10.load_v51_fleet_context(manifest_path=mf_p, report_path=rep_p, root_dir=tmp_path)
    shards = d10.partition_strategies_into_shards(ctx)
    assert [s["shard_id"] for s in shards] == ["fx_s1", "ma_metals"]

    b_fx = d10.build_shard_kernel_bundle(shards[0], iid=2, work_dir=tmp_path / "work")
    b_ma = d10.build_shard_kernel_bundle(shards[1], iid=3, work_dir=tmp_path / "work")
    assert b_fx["meta"]["dataset_sources"] == [
        "devchaudharyyy2/trd-10yr-ticks-shard-1",
        "devchaudharyyy2/trd-10yr-code-sync",
    ]
    assert b_ma["meta"]["dataset_sources"] == [
        "devchaudharyyy2/trd-10yr-macro-xagusd",
        "roboloxo/trd-10yr-code-sync",
    ]


# ---------------------------------------------------------------------------
# 2. End-to-End Kernel Execution (Delta + Raw Parquet) & Shard Merge
# ---------------------------------------------------------------------------
def test_kernel_execution_and_harvest_merge(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(d10, "get_instance_info", _fake_instance_info)

    # Create a tiny code-sync mirror under k_in/trd-10yr-code-sync
    k_in = tmp_path / "kaggle_input"
    code_sync = k_in / "trd-10yr-code-sync"
    for pkg_name in ("ta_edge_sop", "tick_engine"):
        shutil.copytree(
            ROOT_DIR / pkg_name,
            code_sync / pkg_name,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )

    # Minimal causal test strategy emitting 1 trade per 60-tick week block
    strat_code = '''from __future__ import annotations
import numpy as np
class Strategy:
    sizing_mode = "atr_norm"
    target_risk_usd = 75.0
    min_lot = 0.01
    max_lot = 2.0
    max_spread = 15.0
    def __init__(self, symbol="EURUSD", asset=None, pip_size=0.0001, **kwargs):
        self.symbol = (asset or symbol).upper()
        self.pip_size = float(pip_size)
    def generate_signals(self, ticks):
        n = len(ticks)
        sigs = np.zeros(n, dtype=np.int8)
        sl = np.zeros(n, dtype=np.float64)
        tp = np.zeros(n, dtype=np.float64)
        for base in range(0, n, 60):
            if base + 45 < n:
                sigs[base + 15] = 1
                sl[base + 15] = 20.0
                tp[base + 15] = 40.0
                sigs[base + 45] = 2
        return sigs, sl, tp
'''
    strat_rel = "v5.1/strategies/EURUSD/EURUSD_SYNTH_TEST.py"
    shard_fx = {
        "shard_id": "fx_s1",
        "symbols": ["EURUSD"],
        "strategies": [{
            "strategy_id": "EURUSD_SYNTH_TEST",
            "symbol": "EURUSD",
            "asset_class": "forex",
            "tier": "STRICT_DEPLOYABLE",
            "in_non_overlapping": 1,
            "in_diversified": 1,
            "file": strat_rel,
            "code": strat_code,
        }],
    }
    shard_ma = {
        "shard_id": "ma_aapl",
        "symbols": ["AAPL"],
        "strategies": [{
            "strategy_id": "AAPL_SYNTH_TEST",
            "symbol": "AAPL",
            "asset_class": "stock",
            "tier": "STRICT_DEPLOYABLE",
            "in_non_overlapping": 1,
            "in_diversified": 1,
            "file": "v5.1/strategies/AAPL/AAPL_SYNTH_TEST.py",
            "code": strat_code.replace("EURUSD", "AAPL").replace("0.0001", "0.01"),
        }],
    }

    b_fx = d10.build_shard_kernel_bundle(shard_fx, iid=2, work_dir=tmp_path / "bundles")
    b_ma = d10.build_shard_kernel_bundle(shard_ma, iid=5, work_dir=tmp_path / "bundles")

    # Populate synthetic ticks for EURUSD (delta parquet, holdout week 81) and AAPL (raw parquet, split json)
    t0_15 = int(pd.Timestamp("2016-07-04T00:00:00Z").timestamp() * 1000)
    t0_21 = int(pd.Timestamp("2022-12-05T00:00:00Z").timestamp() * 1000)
    n_tk = 60
    ts15 = t0_15 + np.arange(n_tk, dtype=np.int64) * 60_000
    ts21 = t0_21 + np.arange(n_tk, dtype=np.int64) * 60_000

    bid_fx = np.linspace(1.1000, 1.1060, n_tk)
    ask_fx = bid_fx + 0.0001
    fx_root = k_in / "trd-10yr-ticks-shard-1" / "EURUSD"
    _write_delta_parquet(fx_root / "era_2015_2019" / "week_081.parquet", ts15, bid_fx, ask_fx, scale=100_000)
    _write_delta_parquet(fx_root / "era_2021_2026" / "week_001.parquet", ts21, bid_fx, ask_fx, scale=100_000)

    bid_st = np.linspace(150.00, 150.60, n_tk)
    ask_st = bid_st + 0.02
    aapl_root = k_in / "trd-10yr-macro-aapl"
    _write_raw_parquet(aapl_root / "era_2017_2019" / "week_001.parquet", ts15, bid_st, ask_st)
    _write_raw_parquet(aapl_root / "era_2017_2019" / "week_010.parquet", ts15 + 7 * 86_400_000, bid_st, ask_st)
    _write_raw_parquet(aapl_root / "era_2021_2026" / "week_001.parquet", ts21, bid_st, ask_st)
    _write_raw_parquet(aapl_root / "era_2021_2026" / "week_101.parquet", ts21 + 7 * 86_400_000, bid_st, ask_st)
    (aapl_root / "split_10yr_100_100.json").write_text(json.dumps({
        "symbol": "AAPL",
        "era_2017_2019": {
            "date_range": ["2017", "2019"],
            "discovery_files": ["era_2017_2019/week_001.parquet"],
            "holdout_files": ["era_2017_2019/week_010.parquet"],
            "holdout_weeks": [10],
        },
        "era_2021_2026": {
            "date_range": ["2021", "2026"],
            "discovery_files": ["era_2021_2026/week_001.parquet"],
            "holdout_files": ["era_2021_2026/week_101.parquet"],
            "holdout_weeks": [101],
        },
    }), encoding="utf-8")

    raw_shards_dir = tmp_path / "raw_shards"
    for b, sid in ((b_fx, "fx_s1"), (b_ma, "ma_aapl")):
        wdir = raw_shards_dir / sid
        wdir.mkdir(parents=True, exist_ok=True)
        env = os.environ.copy()
        env["TRD_KAGGLE_INPUT_DIR"] = str(k_in)
        env["TRD_KAGGLE_WORKING_DIR"] = str(wdir)
        env["TRD_WORK_REPO"] = str(tmp_path / f"repo_{sid}")
        env["OPENBLAS_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        env["OMP_NUM_THREADS"] = "1"
        proc = subprocess.run([sys.executable, "-u", b["py_file"]], env=env, capture_output=True, text=True, check=False)
        assert proc.returncode == 0, f"Kernel {sid} failed:\n{proc.stdout}\n{proc.stderr}"

    merged_out = tmp_path / "results"
    spans = d10.merge_harvested_shards(raw_shards_dir=raw_shards_dir, out_dir=merged_out, expected_shards=["fx_s1", "ma_aapl"])
    assert set(spans["shards_harvested"]) == {"fx_s1", "ma_aapl"}
    assert spans["merged_trades_1x"] == 6  # 2 EURUSD + 4 AAPL
    assert spans["merged_trades_stress13x"] == 6

    rows_1x = s10.load_raw_trades_csv(merged_out / d10.MASTER_TRADES_1X_PATH.name)
    fx_hold = [r for r in rows_1x if r["symbol"] == "EURUSD" and r["era"] == "era_2015_2019"]
    fx_disc = [r for r in rows_1x if r["symbol"] == "EURUSD" and r["era"] == "era_2021_2026"]
    assert len(fx_hold) == 1 and fx_hold[0]["week_num"] == 81 and fx_hold[0]["is_holdout"] == 1
    assert len(fx_disc) == 1 and fx_disc[0]["week_num"] == 1 and fx_disc[0]["is_holdout"] == 0
    aapl_rows = [r for r in rows_1x if r["symbol"] == "AAPL"]
    assert {(r["era"], r["week_num"], r["is_holdout"]) for r in aapl_rows} == {
        ("era_2015_2019", 1, 0),
        ("era_2015_2019", 10, 1),
        ("era_2021_2026", 1, 0),
        ("era_2021_2026", 101, 1),
    }
    # Verify lot_1x & realized_r math for EURUSD (sl=20, pv=10, t_risk=75 -> lot=0.38 -> realized_r = pips*10*0.38/75)
    assert math.isclose(fx_hold[0]["lot_1x"], 0.38, abs_tol=1e-4)
    assert math.isclose(fx_hold[0]["realized_r"], (fx_hold[0]["pips"] * 10.0 * 0.38) / 75.0, abs_tol=1e-4)
    assert math.isclose(fx_hold[0]["pure_sl_r"], fx_hold[0]["pips"] / 20.0, abs_tol=1e-4)

    checked = _assert_zero_dollars_dir(merged_out)
    assert len(checked) >= 3


# ---------------------------------------------------------------------------
# 3. Portfolio Simulator Guardrails, Currency Hedge Exemption & Era Seam Reset
# ---------------------------------------------------------------------------
def _mk_trade(
    strategy_id: str,
    symbol: str,
    asset_class: str,
    entry_ms: int,
    exit_ms: int,
    direction: int = 1,
    realized_r: float = 1.0,
    exit_reason: int = 2,
    era: str = "era_2015_2019",
    is_holdout: int = 0,
    tier: str = "STRICT_DEPLOYABLE",
    in_non_ov: int = 1,
    in_div: int = 1,
) -> Dict[str, Any]:
    return {
        "strategy_id": strategy_id,
        "symbol": symbol,
        "asset_class": asset_class,
        "tier": tier,
        "in_non_overlapping": in_non_ov,
        "in_diversified": in_div,
        "era": era,
        "week_num": 10 if is_holdout == 0 else 90,
        "is_holdout": is_holdout,
        "signal_time_ms": entry_ms - 1000,
        "entry_time_ms": entry_ms,
        "exit_time_ms": exit_ms,
        "direction": direction,
        "pips": realized_r * 20.0,
        "sl_pips": 20.0,
        "tp_pips": 40.0,
        "exit_reason": exit_reason,
        "lot_1x": 0.20,
        "realized_r": realized_r,
        "pure_sl_r": realized_r,
    }


def test_guardrails_currency_hedge_exemption_cooldown_friday_and_era_reset() -> None:
    base_mon = int(pd.Timestamp("2017-01-02T10:00:00Z").timestamp() * 1000)  # Monday 10:00 UTC
    cfg = s10.PortfolioExperimentConfig(
        exp_id="test_guard",
        description="test",
        concurrency_cap=20,
        symbol_max_concurrent=2,
        post_sl_symbol_cooldown_minutes=30,
        friday_cutoff_hour_utc=19,
        currency_net_cap=3,
        currency_gross_cap=5,
        asset_class_caps={"forex": 20, "stock": 2, "index": 4, "metal": 1},
    )

    # Currency net cap = 3 with hedge exemption:
    # 3 open EURUSD Longs (+3 EUR, -3 USD) -> 4th EUR Long (+4 EUR) blocked by CURRENCY_NET_CAP
    # while EURJPY Short (-1 EUR, +1 JPY) REDUCES |EUR net| (3 -> 2) -> ADMITTED!
    cands = [
        _mk_trade("S1", "EURUSD", "forex", base_mon, base_mon + 3_600_000, direction=1),
        _mk_trade("S2", "EURGBP", "forex", base_mon + 1000, base_mon + 3_600_000, direction=1),
        _mk_trade("S3", "EURCAD", "forex", base_mon + 2000, base_mon + 3_600_000, direction=1),
        _mk_trade("S4_BLOCK_NET", "EURCHF", "forex", base_mon + 3000, base_mon + 3_600_000, direction=1),
        _mk_trade("S5_HEDGE_OK", "EURJPY", "forex", base_mon + 4000, base_mon + 3_600_000, direction=-1),
    ]
    sim = s10.simulate_portfolio_sweep(cands, cfg)
    admitted_ids = [t["strategy_id"] for t in sim["admitted"]]
    assert "S4_BLOCK_NET" not in admitted_ids
    assert "S5_HEDGE_OK" in admitted_ids
    assert sim["guard_blocks"]["CURRENCY_NET_CAP"] == 1

    # Post-SL cooldown (30m) + Era seam reset:
    # Trade hits SL at base_mon + 600_000 -> entry at +900_000 (5m later) blocked, +2_400_000 (30m later) allowed.
    # Also SL at end of era_2015_2019 does NOT block trade at start of era_2021_2026 even if close in ms (or era reset).
    e0_end = int(pd.Timestamp("2019-12-20T12:00:00Z").timestamp() * 1000)
    e1_start = int(pd.Timestamp("2021-01-04T00:00:00Z").timestamp() * 1000)
    cands_cd = [
        _mk_trade("CD1_SL", "GBPUSD", "forex", base_mon, base_mon + 600_000, exit_reason=1, realized_r=-1.0),
        _mk_trade("CD2_BLOCK", "GBPUSD", "forex", base_mon + 900_000, base_mon + 1_800_000),
        _mk_trade("CD3_OK", "GBPUSD", "forex", base_mon + 2_400_000, base_mon + 3_000_000),
        # Era 0 still-open trade at seam should not occupy slots in Era 1
        _mk_trade("E0_OPEN", "XAUUSD", "metal", e0_end, e1_start + 3_600_000, era="era_2015_2019"),
        _mk_trade("E1_OK", "XAUUSD", "metal", e1_start + 1000, e1_start + 3_600_000, era="era_2021_2026"),
    ]
    sim_cd = s10.simulate_portfolio_sweep(cands_cd, cfg)
    ids_cd = [t["strategy_id"] for t in sim_cd["admitted"]]
    assert "CD2_BLOCK" not in ids_cd
    assert "CD3_OK" in ids_cd
    assert "E1_OK" in ids_cd
    assert sim_cd["guard_blocks"]["POST_SL_COOLDOWN"] == 1

    # Friday 19:00 UTC cutoff blocks forex/metal, allows stock
    fri_19 = int(pd.Timestamp("2017-01-06T19:00:00Z").timestamp() * 1000)
    cands_fri = [
        _mk_trade("F_FX", "EURUSD", "forex", fri_19, fri_19 + 600_000),
        _mk_trade("F_MT", "XAUUSD", "metal", fri_19 + 1000, fri_19 + 600_000),
        _mk_trade("F_ST", "AAPL", "stock", fri_19 + 2000, fri_19 + 600_000),
        _mk_trade("F_ST2", "MSFT", "stock", fri_19 + 3000, fri_19 + 600_000),
        _mk_trade("F_ST3_CAP", "NVDA", "stock", fri_19 + 4000, fri_19 + 600_000),
    ]
    sim_fri = s10.simulate_portfolio_sweep(cands_fri, cfg)
    ids_fri = [t["strategy_id"] for t in sim_fri["admitted"]]
    assert ids_fri == ["F_ST", "F_ST2"]
    assert sim_fri["guard_blocks"]["FRIDAY_CUTOFF"] == 2
    assert sim_fri["guard_blocks"]["ASSET_CLASS_CAP"] == 1


# ---------------------------------------------------------------------------
# 4. Prop Evaluator, Span Calculation & Full 12-Config Campaign E2E
# ---------------------------------------------------------------------------
def test_prop_evaluator_and_span_years_no_2020_stitch() -> None:
    t_e0 = int(pd.Timestamp("2016-01-04T00:00:00Z").timestamp() * 1000)
    t_e1 = int(pd.Timestamp("2022-01-03T00:00:00Z").timestamp() * 1000)
    span_info = s10.compute_span_years_for_symbols(
        ["EURUSD"],
        [
            {"symbol": "EURUSD", "era": "era_2015_2019", "min_ts_ms": t_e0, "max_ts_ms": t_e0 + int(365.25 * 86_400_000)},
            {"symbol": "EURUSD", "era": "era_2021_2026", "min_ts_ms": t_e1, "max_ts_ms": t_e1 + int(365.25 * 86_400_000)},
        ],
        [],
    )
    assert math.isclose(span_info["full_years"], 2.0, abs_tol=1e-4)

    # Construct 30 winning +1.0R trades spaced 1 day apart -> div_1.0 (0.75%/R) needs 11 trades (+8.25%) for P1 and 7 trades (+5.25%) for P2
    win_trades = [
        _mk_trade(f"W{i}", "EURUSD", "forex", t_e0 + i * 86_400_000, t_e0 + i * 86_400_000 + 3_600_000, realized_r=1.0)
        for i in range(30)
    ]
    prop_res = s10.simulate_rolling_prop_challenges(win_trades)
    by_prof = {p["profile_id"]: p for p in prop_res}
    assert by_prof["div_1.0"]["both_pass_count"] >= 1
    assert by_prof["div_1.0"]["fail_daily_dd_count"] == 0
    assert by_prof["div_1.0"]["fail_max_dd_count"] == 0

    # Daily DD failure test: single -6.0R loss at 1.00%/R triggers FAIL_DAILY_DD
    loss_trades = [
        _mk_trade("L0", "EURUSD", "forex", t_e0, t_e0 + 3_600_000, realized_r=-6.0, exit_reason=1),
        _mk_trade("L1", "EURUSD", "forex", t_e0 + 2 * 86_400_000, t_e0 + 2 * 86_400_000 + 3_600_000, realized_r=1.0),
    ]
    prop_fail = {p["profile_id"]: p for p in s10.simulate_rolling_prop_challenges(loss_trades)}
    assert prop_fail["100pct_half_dd3_dstop3"]["fail_daily_dd_count"] >= 1


def test_full_12_config_campaign_e2e_zero_dollars(tmp_path: Path) -> None:
    trades_1x: List[Dict[str, Any]] = []
    trades_st: List[Dict[str, Any]] = []
    t_e0 = int(pd.Timestamp("2017-02-06T08:00:00Z").timestamp() * 1000)
    t_e1 = int(pd.Timestamp("2022-02-07T08:00:00Z").timestamp() * 1000)

    specs = [
        ("EURUSD_S1", "EURUSD", "forex", "STRICT_DEPLOYABLE", 1, 1),
        ("XAUUSD_S1", "XAUUSD", "metal", "PORTFOLIO_COMPONENT", 1, 1),
        ("FRXEUR_S1", "FRXEUR", "index", "PORTFOLIO_COMPONENT", 1, 1),
        ("AAPL_S1", "AAPL", "stock", "STRICT_DEPLOYABLE", 1, 1),
    ]
    for idx, (sid, sym, ac, tier, nonov, div) in enumerate(specs):
        for k in range(12):
            base_ts = t_e0 if k < 6 else t_e1
            era = "era_2015_2019" if k < 6 else "era_2021_2026"
            et = base_ts + (k % 6) * 5 * 86_400_000 + idx * 60_000
            xt = et + 3_600_000
            r_val = 1.6 if k % 3 != 2 else -1.0
            trades_1x.append(_mk_trade(sid, sym, ac, et, xt, realized_r=r_val, exit_reason=2 if r_val > 0 else 1, era=era, is_holdout=1 if k % 2 == 0 else 0, tier=tier, in_non_ov=nonov, in_div=div))
            trades_st.append(_mk_trade(sid, sym, ac, et, xt, realized_r=r_val - 0.05, exit_reason=2 if r_val > 0 else 1, era=era, is_holdout=1 if k % 2 == 0 else 0, tier=tier, in_non_ov=nonov, in_div=div))

    def _dump_raw(p: Path, rows: List[Dict[str, Any]]) -> None:
        with open(p, "w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(d10.TRADE_CSV_COLUMNS))
            w.writeheader()
            for r in rows:
                w.writerow({k: r[k] for k in d10.TRADE_CSV_COLUMNS})

    p_1x = tmp_path / "raw_1x.csv"
    p_st = tmp_path / "raw_st.csv"
    p_sp = tmp_path / "spans.json"
    _dump_raw(p_1x, trades_1x)
    _dump_raw(p_st, trades_st)
    p_sp.write_text(json.dumps({
        "symbol_era_spans": [
            {"symbol": sym, "era": "era_2015_2019", "min_ts_ms": t_e0, "max_ts_ms": t_e0 + 60 * 86_400_000, "holdout_min_ts_ms": t_e0, "holdout_max_ts_ms": t_e0 + 30 * 86_400_000}
            for _, sym, _, _, _, _ in specs
        ] + [
            {"symbol": sym, "era": "era_2021_2026", "min_ts_ms": t_e1, "max_ts_ms": t_e1 + 60 * 86_400_000, "holdout_min_ts_ms": t_e1, "holdout_max_ts_ms": t_e1 + 30 * 86_400_000}
            for _, sym, _, _, _, _ in specs
        ]
    }), encoding="utf-8")

    out_dir = tmp_path / "backtest_results"
    md_path = tmp_path / "V5_1_BACKTEST_AND_DEPLOYMENT_REPORT.md"
    master, lot_prop = s10.run_v51_portfolio_campaign(
        trades_1x_path=p_1x,
        trades_stress_path=p_st,
        spans_json_path=p_sp,
        out_dir=out_dir,
        report_md_path=md_path,
    )

    assert master["experiments_count"] == 12
    assert len(master["comparison_rows"]) == 12
    for cfg in s10.EXPERIMENT_CONFIGS:
        assert (out_dir / f"trades_{cfg.exp_id}.csv").is_file()
        assert cfg.exp_id in master["experiments"]
    assert set(lot_prop["lot_divisor_scaling"].keys()) == set(s10.HEADLINE_CONFIG_IDS)
    assert set(lot_prop["prop_challenge_rolling_5d"].keys()) == set(s10.HEADLINE_CONFIG_IDS)
    assert md_path.is_file()

    checked = _assert_zero_dollars_dir(tmp_path)
    assert len(checked) >= 16
