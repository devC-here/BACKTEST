from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import ast
import json
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any, Dict

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import scripts.dispatch_v51_full10yr_backtest as d10  # noqa: E402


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


def _write_raw_parquet(path: Path, ts_ms: np.ndarray, bid: np.ndarray, ask: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.table({
        "timestamp": pa.array(ts_ms, type=pa.int64()),
        "bid": pa.array(bid, type=pa.float64()),
        "ask": pa.array(ask, type=pa.float64()),
    })
    pq.write_table(table, str(path), compression="zstd")


def test_rendered_shard_scripts_equity_warmup_12_and_macro_4_fx_2(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(d10, "get_instance_info", _fake_instance_info)
    bundles = d10.dry_run_backtest(accounts="2,6,1,3,4,5", work_dir=tmp_path)
    by_shard = {b["shard_id"]: b for b in bundles}
    assert set(by_shard.keys()) == {"fx_s1", "fx_s2", "fx_s3", "ma_metals", "ma_indices"}

    for sid, bundle in by_shard.items():
        code = Path(bundle["py_file"]).read_text(encoding="utf-8")
        ast.parse(code)
        assert 'EQUITY_4_SYMBOLS = ("AAPL", "MSFT", "NVDA", "TSLA")' in code, sid
        assert "warmup_weeks = 12 if sym in EQUITY_4_SYMBOLS else (4 if is_macro else 2)" in code, sid


def test_equity_warmup_12_vs_index_metal_4_vs_fx_2_runtime(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(d10, "get_instance_info", _fake_instance_info)

    k_in = tmp_path / "kaggle_input"
    code_sync = k_in / "trd-10yr-code-sync"
    for pkg_name in ("ta_edge_sop", "tick_engine"):
        shutil.copytree(
            ROOT_DIR / pkg_name,
            code_sync / pkg_name,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )

    base_code = '''from __future__ import annotations
import numpy as np
class Strategy:
    sizing_mode = "atr_norm"
    target_risk_usd = 75.0
    min_lot = 0.01
    max_lot = 2.0
    max_spread = 50.0
    def __init__(self, symbol="__SYM__", asset=None, pip_size=__PS__, **kwargs):
        self.symbol = (asset or symbol).upper()
        self.pip_size = float(pip_size)
    def generate_signals(self, ticks):
        n = len(ticks)
        sigs = np.zeros(n, dtype=np.int8)
        sl = np.zeros(n, dtype=np.float64)
        tp = np.zeros(n, dtype=np.float64)
        if n > 40:
            sigs[20] = 1
            sl[20] = 20.0
            tp[20] = 40.0
            sigs[35] = 2
        return sigs, sl, tp
'''

    def _mk_bundle(shard_id: str, sym: str, ac: str, ps: float) -> Dict[str, Any]:
        shard = {
            "shard_id": shard_id,
            "symbols": [sym],
            "strategies": [{
                "strategy_id": f"{sym}_WARMUP_TEST",
                "symbol": sym,
                "asset_class": ac,
                "tier": "STRICT_DEPLOYABLE",
                "in_non_overlapping": 1,
                "in_diversified": 1,
                "file": f"v5.1/strategies/{sym}/{sym}_WARMUP_TEST.py",
                "code": base_code.replace("__SYM__", sym).replace("__PS__", str(ps)),
            }],
        }
        return d10.build_shard_kernel_bundle(shard, iid=2, work_dir=tmp_path / "bundles")

    b_aapl = _mk_bundle("ma_aapl", "AAPL", "stock", 0.01)
    b_spx = _mk_bundle("ma_indices", "SPXUSD", "index", 0.1)
    b_xau = _mk_bundle("ma_metals", "XAUUSD", "metal", 0.01)
    b_eur = _mk_bundle("fx_s1", "EURUSD", "forex", 0.0001)

    t0_15 = int(pd.Timestamp("2017-01-02T00:00:00Z").timestamp() * 1000)
    t0_21 = int(pd.Timestamp("2022-01-03T00:00:00Z").timestamp() * 1000)
    n_tk = 50

    for sym, ds_name, base_px, sp in (
        ("AAPL", "trd-10yr-macro-aapl", 150.0, 0.02),
        ("SPXUSD", "trd-10yr-macro-spxusd", 4000.0, 0.5),
        ("XAUUSD", "trd-10yr-macro-xauusd", 1800.0, 0.2),
    ):
        root = k_in / ds_name
        # Create 22 weeks in era 0 so chunk 2 uses prev_weeks[-warmup_weeks:]
        disc_files = []
        for w in range(1, 22):
            ts_w = t0_15 + (w - 1) * 7 * 86_400_000 + np.arange(n_tk, dtype=np.int64) * 60_000
            bid_w = np.linspace(base_px, base_px + 0.5, n_tk)
            _write_raw_parquet(root / "era_2017_2019" / f"week_{w:03d}.parquet", ts_w, bid_w, bid_w + sp)
            if w <= 20:
                disc_files.append(f"era_2017_2019/week_{w:03d}.parquet")
        ts_e1 = t0_21 + np.arange(n_tk, dtype=np.int64) * 60_000
        bid_e1 = np.linspace(base_px, base_px + 0.5, n_tk)
        _write_raw_parquet(root / "era_2021_2026" / "week_001.parquet", ts_e1, bid_e1, bid_e1 + sp)
        (root / "split_10yr_100_100.json").write_text(json.dumps({
            "symbol": sym,
            "era_2017_2019": {
                "discovery_files": disc_files,
                "holdout_files": ["era_2017_2019/week_021.parquet"],
                "holdout_weeks": [21],
            },
            "era_2021_2026": {
                "discovery_files": ["era_2021_2026/week_001.parquet"],
                "holdout_files": [],
                "holdout_weeks": [],
            },
        }), encoding="utf-8")

    fx_dir = k_in / "trd-10yr-ticks-shard-1" / "EURUSD"
    for w in (1, 2, 3):
        ts_w = t0_15 + (w - 1) * 7 * 86_400_000 + np.arange(n_tk, dtype=np.int64) * 60_000
        bid_w = np.linspace(1.10, 1.105, n_tk)
        _write_raw_parquet(fx_dir / "era_2015_2019" / f"week_{w:03d}.parquet", ts_w, bid_w, bid_w + 0.0001)
    ts_e1 = t0_21 + np.arange(n_tk, dtype=np.int64) * 60_000
    bid_e1 = np.linspace(1.10, 1.105, n_tk)
    _write_raw_parquet(fx_dir / "era_2021_2026" / "week_001.parquet", ts_e1, bid_e1, bid_e1 + 0.0001)

    expected_warmups = [
        (b_aapl, "ma_aapl", "AAPL", 12),
        (b_spx, "ma_indices", "SPXUSD", 4),
        (b_xau, "ma_metals", "XAUUSD", 4),
        (b_eur, "fx_s1", "EURUSD", 2),
    ]
    for bundle, sid, sym, exp_w in expected_warmups:
        wdir = tmp_path / "work" / sid
        wdir.mkdir(parents=True, exist_ok=True)
        env = os.environ.copy()
        env["TRD_KAGGLE_INPUT_DIR"] = str(k_in)
        env["TRD_KAGGLE_WORKING_DIR"] = str(wdir)
        env["TRD_WORK_REPO"] = str(tmp_path / f"repo_{sid}")
        env["OPENBLAS_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        env["OMP_NUM_THREADS"] = "1"
        proc = subprocess.run([sys.executable, "-u", bundle["py_file"]], env=env, capture_output=True, text=True, check=False)
        assert proc.returncode == 0, f"{sid} failed:\n{proc.stdout}\n{proc.stderr}"
        assert f"{sym}:" in proc.stdout and f"warmup={exp_w}" in proc.stdout, (
            f"Expected warmup={exp_w} for {sym}, got stdout:\n{proc.stdout}"
        )


def test_excluded_symbols_include_usdjpy_usatechidxusd_nsxusd(tmp_path: Path) -> None:
    assert set(d10.EXCLUDED_SYMBOLS) == {"USDJPY", "USATECHIDXUSD", "NSXUSD"}
    for bad_sym in ("USDJPY", "USATECHIDXUSD", "NSXUSD"):
        with pytest.raises(AssertionError):
            d10._assert_safe_symbol(bad_sym)
        bad_mf = tmp_path / f"bad_{bad_sym}.json"
        bad_rep = tmp_path / f"rep_{bad_sym}.json"
        bad_mf.write_text(json.dumps({"strategies": [{"strategy_id": f"{bad_sym}_X", "symbol": bad_sym, "file": "x.py"}]}))
        bad_rep.write_text(json.dumps({"v51_non_overlapping_fleet": {"strategy_ids": []}, "v51_diversified_one_per_symbol": {"strategy_ids": []}}))
        with pytest.raises(AssertionError):
            d10.load_v51_fleet_context(manifest_path=bad_mf, report_path=bad_rep, root_dir=tmp_path)
