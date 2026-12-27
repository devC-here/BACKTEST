#!/usr/bin/env python3
"""
v5.1 Forward Out-of-Sample Raw-Tick Backtester on `backtest-2` (`Oct 4 – Dec 11, 2026`)
======================================================================================
Evaluates ALL `83` certified `v5.1` strategies (`63` default non-overlapping + `20`
optional overlapping) across all `17` active symbols on `devchaudharyyy2/trd-backtest-2`
(`era_2026_10_12`, `week_001..week_010`) with causal warmup prepended strictly prior to
`week_001` from `era_2021_2026` (`12` weeks for Stocks, `4` for Metals/Indices, `2` for FX),
across `1.0x` base spread and `1.30x` spread + stress slippage (`8` balanced Kaggle CPU
shards, zero `$`, zero excluded symbols).

Usage:
  .venv\\Scripts\\python.exe -u scripts/dispatch_v51_backtest2_forward.py --dry-run
  .venv\\Scripts\\python.exe -u scripts/dispatch_v51_backtest2_forward.py --push --accounts 2,6
  .venv\\Scripts\\python.exe -u scripts/dispatch_v51_backtest2_forward.py --status --accounts 2,6
  .venv\\Scripts\\python.exe -u scripts/dispatch_v51_backtest2_forward.py --harvest
"""
from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import ast
import base64
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
import sys
import threading
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
import zlib

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts import dispatch_v51_full10yr_backtest as full10  # noqa: E402
from ta_edge_sop.kaggle_accounts import (  # noqa: E402
    CODE_SYNC_SLUG,
    get_instance_info,
    run_kaggle_cli,
)
from ta_edge_sop.lib.kaggle_wave import sync_all_accounts  # noqa: E402

BACKTEST2_DATASET_SLUG: str = "devchaudharyyy2/trd-backtest-2"
FORWARD_ERA_NAME: str = "era_2026_10_12"
DEFAULT_BT2_ACCOUNTS_STR: str = "2,6"

EXCLUDED_SYMBOLS = full10.EXCLUDED_SYMBOLS
VALID_ACCOUNT_IIDS = full10.VALID_ACCOUNT_IIDS
SHARD_ORDER = full10.SHARD_ORDER
TRADE_CSV_COLUMNS = full10.TRADE_CSV_COLUMNS

WORK_SCRATCH_DIR: Path = ROOT_DIR / "scratch" / "v51_backtest2_forward"
DISPATCH_MANIFEST_PATH: Path = WORK_SCRATCH_DIR / "dispatch_manifest.json"

BACKTEST_RESULTS_DIR: Path = ROOT_DIR / "v5.1" / "backtest_results_backtest2"
RAW_SHARDS_DIR: Path = BACKTEST_RESULTS_DIR / "raw_shards"
MASTER_TRADES_1X_PATH: Path = BACKTEST_RESULTS_DIR / "v51_backtest2_raw_trades_1x.csv"
MASTER_TRADES_STRESS_PATH: Path = BACKTEST_RESULTS_DIR / "v51_backtest2_raw_trades_stress13x.csv"
MASTER_ERA_SPANS_PATH: Path = BACKTEST_RESULTS_DIR / "raw_shards_era_spans.json"


# ---------------------------------------------------------------------------
# Kaggle Inner Worker Script Template (`era_2026_10_12` w/ Causal Warmup)
# ---------------------------------------------------------------------------
KERNEL_SCRIPT_TEMPLATE = r'''#!/usr/bin/env python3
"""
v5.1 Forward Out-of-Sample Raw-Tick Shard Backtester on `backtest-2` (__SHARD_ID__)
"""
from __future__ import annotations

import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import base64
import bisect
import csv
import gc
import json
from pathlib import Path
import re
import shutil
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import zlib

import numpy as np

SHARD_ID = __SHARD_ID_REPR__
FORWARD_ERA = "era_2026_10_12"
PAYLOAD_B64 = __PAYLOAD_B64_REPR__

TRADE_CSV_COLUMNS: Tuple[str, ...] = (
    "strategy_id",
    "symbol",
    "asset_class",
    "tier",
    "in_non_overlapping",
    "in_diversified",
    "era",
    "week_num",
    "is_holdout",
    "signal_time_ms",
    "entry_time_ms",
    "exit_time_ms",
    "direction",
    "pips",
    "sl_pips",
    "tp_pips",
    "exit_reason",
    "lot_1x",
    "realized_r",
    "pure_sl_r",
)

_WEEK_RE = re.compile(r"week[_-]?(\d+)", re.IGNORECASE)


def _locate_code_sync(k_in: Path) -> Path:
    for p in sorted(k_in.rglob("dukascopy_macro_miner.py")):
        if p.is_file() and p.parent.name == "four_frontiers" and p.parent.parent.name == "ta_edge_sop":
            return p.parent.parent.parent
    raise FileNotFoundError(f"Could not locate trd-10yr-code-sync (dukascopy_macro_miner.py) under {k_in}")


def _extract_week_num(path: Path) -> Optional[int]:
    m = _WEEK_RE.search(path.name)
    return int(m.group(1)) if m else None


def _scan_era_week_files(era_dir: Path) -> Dict[int, Path]:
    out: Dict[int, Path] = {}
    if not era_dir.is_dir():
        return out
    for fp in sorted(era_dir.glob("week_*.parquet")):
        if not fp.is_file():
            continue
        wk = _extract_week_num(fp)
        if wk is not None and wk not in out:
            out[wk] = fp
    return out


def _locate_fresh_week_files(k_in: Path, sym: str) -> Dict[int, Path]:
    sym_u = sym.strip().upper()
    for p in sorted(k_in.rglob(FORWARD_ERA)):
        if p.is_dir() and p.parent.name.strip().upper() == sym_u:
            wf = _scan_era_week_files(p)
            if wf:
                return wf
    raise FileNotFoundError(f"Could not locate {FORWARD_ERA} parquets for {sym_u} under {k_in}")


def _locate_hist_warmup_dir(k_in: Path, sym: str, is_macro: bool) -> Dict[int, Path]:
    sym_u = sym.strip().upper()
    if is_macro:
        from ta_edge_sop.four_frontiers.dukascopy_macro_miner import find_split_manifest
        from ta_edge_sop.ta_core import _parse_split_era_items
        try:
            mp = find_split_manifest(sym_u, k_in)
            era_items = _parse_split_era_items(mp)
            if len(era_items) == 2:
                edir = mp.parent / era_items[1][0]
                wf = _scan_era_week_files(edir)
                if wf:
                    return wf
        except FileNotFoundError:
            pass
    for p in sorted(k_in.rglob("era_2021_2026")):
        if p.is_dir() and p.parent.name.strip().upper() == sym_u:
            wf = _scan_era_week_files(p)
            if wf:
                return wf
    raise FileNotFoundError(f"Could not locate historical era_2021_2026 parquets for warmup of {sym_u} under {k_in}")


def _load_forward_with_causal_warmup(
    fresh_wfiles: Dict[int, Path],
    hist_wfiles: Dict[int, Path],
    warmup_weeks: int,
    load_ticks_fn: Any,
    tick_dtype: Any,
) -> Tuple[np.ndarray, int, List[Tuple[int, int, int]], int]:
    fresh_keys = sorted(fresh_wfiles.keys())
    fresh_parts: List[np.ndarray] = []
    week_ranges: List[Tuple[int, int, int]] = []
    for wi in fresh_keys:
        arr = load_ticks_fn(fresh_wfiles[wi])
        if len(arr) > 0:
            week_ranges.append((int(arr["timestamp"][0]), int(arr["timestamp"][-1]), int(wi)))
            fresh_parts.append(arr)
    if not fresh_parts or not week_ranges:
        return np.empty(0, dtype=tick_dtype), 0, [], 0

    fresh_start_ts = int(week_ranges[0][0])

    # Scan backwards from tail of era_2021_2026 and take up to `warmup_weeks` non-overlapping weeks < fresh_start_ts
    warmup_rev: List[np.ndarray] = []
    for hwk in sorted(hist_wfiles.keys(), reverse=True):
        if len(warmup_rev) >= int(warmup_weeks):
            break
        arr = load_ticks_fn(hist_wfiles[hwk])
        if len(arr) == 0:
            continue
        if int(arr["timestamp"][0]) >= fresh_start_ts:
            continue
        if int(arr["timestamp"][-1]) >= fresh_start_ts:
            arr = arr[arr["timestamp"] < fresh_start_ts]
        if len(arr) > 0:
            warmup_rev.append(arr)

    warmup_parts = list(reversed(warmup_rev))
    warmup_cnt = sum(int(len(a)) for a in warmup_parts)
    all_parts = warmup_parts + fresh_parts
    ticks = all_parts[0] if len(all_parts) == 1 else np.concatenate(all_parts)
    return ticks, warmup_cnt, week_ranges, len(warmup_parts)


def _widen_spread(ticks: np.ndarray, mult: float) -> np.ndarray:
    out = ticks.copy()
    mid = 0.5 * (ticks["bid"] + ticks["ask"])
    half_sp = 0.5 * (ticks["ask"] - ticks["bid"]) * float(mult)
    out["bid"] = mid - half_sp
    out["ask"] = mid + half_sp
    return out


def _resolve_week_num(entry_ms: int, week_ranges: Sequence[Tuple[int, int, int]]) -> int:
    starts = [r[0] for r in week_ranges]
    idx = bisect.bisect_right(starts, entry_ms) - 1
    if idx < 0:
        idx = 0
    elif idx >= len(week_ranges):
        idx = len(week_ranges) - 1
    return int(week_ranges[idx][2])


def _extract_trade_rows(
    tr: np.ndarray,
    ticks: np.ndarray,
    sigs: np.ndarray,
    sl_a: np.ndarray,
    tp_a: np.ndarray,
    inst: Any,
    smeta: Dict[str, Any],
    week_ranges: Sequence[Tuple[int, int, int]],
    fresh_start_ts: int,
    pv: float,
    def_min_lot: float,
    def_max_lot: float,
) -> List[Dict[str, Any]]:
    if len(tr) == 0:
        return []

    sig_mask = (sigs == 1) | (sigs == -1)
    sig_ts_vals = ticks["timestamp"][sig_mask].tolist()
    sl_by_ts = dict(zip(sig_ts_vals, sl_a[sig_mask].tolist()))
    tp_by_ts = dict(zip(sig_ts_vals, tp_a[sig_mask].tolist()))

    sizing_mode = str(getattr(inst, "sizing_mode", "") or "").strip().lower()
    t_risk = float(getattr(inst, "target_risk_usd", 0.0) or 0.0)
    min_lot = float(getattr(inst, "min_lot", def_min_lot) or def_min_lot)
    max_lot = float(getattr(inst, "max_lot", def_max_lot) or def_max_lot)

    rows: List[Dict[str, Any]] = []
    for k in range(len(tr)):
        st_ms = int(tr["signal_time"][k])
        et_ms = int(tr["entry_time"][k])
        if et_ms < fresh_start_ts:
            continue
        xt_ms = int(tr["exit_time"][k])
        direction = int(tr["direction"][k])
        net_pips = float(tr["pips"][k])
        exit_reason = int(tr["exit_reason"][k])

        sl_pips = float(sl_by_ts.get(st_ms, 30.0))
        tp_pips = float(tp_by_ts.get(st_ms, 0.0))
        eff_sl = max(float(sl_pips), 5.0)
        if sizing_mode == "atr_norm" and t_risk > 0.0:
            lot_1x = float(np.round(np.clip(t_risk / (eff_sl * pv), min_lot, max_lot), 2))
        else:
            lot_1x = 0.20

        realized_r = (net_pips * pv * lot_1x) / 75.0
        pure_sl_r = net_pips / eff_sl
        wk_num = _resolve_week_num(et_ms, week_ranges)

        rows.append({
            "strategy_id": smeta["strategy_id"],
            "symbol": smeta["symbol"],
            "asset_class": smeta["asset_class"],
            "tier": smeta["tier"],
            "in_non_overlapping": int(smeta["in_non_overlapping"]),
            "in_diversified": int(smeta["in_diversified"]),
            "era": FORWARD_ERA,
            "week_num": wk_num,
            "is_holdout": 1,
            "signal_time_ms": st_ms,
            "entry_time_ms": et_ms,
            "exit_time_ms": xt_ms,
            "direction": direction,
            "pips": round(net_pips, 4),
            "sl_pips": round(sl_pips, 4),
            "tp_pips": round(tp_pips, 4),
            "exit_reason": exit_reason,
            "lot_1x": round(lot_1x, 4),
            "realized_r": round(realized_r, 6),
            "pure_sl_r": round(pure_sl_r, 6),
        })
    return rows


def main() -> int:
    t0 = time.time()
    k_in = Path(os.environ.get("TRD_KAGGLE_INPUT_DIR", "/kaggle/input"))
    out_dir = Path(os.environ.get("TRD_KAGGLE_WORKING_DIR", "/kaggle/working"))
    out_dir.mkdir(parents=True, exist_ok=True)

    code_src = _locate_code_sync(k_in)
    work_repo = Path(os.environ.get("TRD_WORK_REPO", "/tmp/repo"))
    if work_repo.exists():
        shutil.rmtree(work_repo, ignore_errors=True)
    shutil.copytree(code_src, work_repo)

    os.chdir(work_repo)
    if str(work_repo) not in sys.path:
        sys.path.insert(0, str(work_repo))

    payload = json.loads(zlib.decompress(base64.b64decode(PAYLOAD_B64.encode("ascii"))).decode("utf-8"))
    strategies_meta: List[Dict[str, Any]] = list(payload["strategies"])

    from ta_edge_sop.four_frontiers.dukascopy_macro_miner import register_macro_miner_specs
    from ta_edge_sop.four_frontiers.plan3_multiasset_miner import EXCLUDED_ASSETS
    from ta_edge_sop.ta_core import DEFAULT_SPREAD_LIMITS, MACRO_13_SYMBOLS, _get_symbol_exec_params
    from tick_engine.core.config import PIP_SIZES, PIP_VALUES_USD
    from tick_engine.core.dataloader import load_ticks
    from tick_engine.core.engine import TICK_DTYPE, run_matching_loop

    register_macro_miner_specs()

    by_symbol: Dict[str, List[Dict[str, Any]]] = {}
    compiled_classes: Dict[str, Any] = {}
    for smeta in strategies_meta:
        sym = str(smeta["symbol"]).upper()
        if sym in EXCLUDED_ASSETS:
            raise AssertionError(f"Forbidden symbol in payload: {sym}")
        rel_p = work_repo / str(smeta["file"])
        rel_p.parent.mkdir(parents=True, exist_ok=True)
        rel_p.write_text(str(smeta["code"]), encoding="utf-8")

        ns: Dict[str, Any] = {"__name__": f"v51_bt2_{smeta['strategy_id']}", "__file__": str(rel_p)}
        exec(compile(str(smeta["code"]), str(rel_p), "exec"), ns)
        strat_cls = ns.get("Strategy")
        if strat_cls is None:
            raise ValueError(f"Strategy {smeta['strategy_id']} missing Strategy export")
        compiled_classes[smeta["strategy_id"]] = strat_cls
        by_symbol.setdefault(sym, []).append(smeta)

    trades_1x: List[Dict[str, Any]] = []
    trades_stress: List[Dict[str, Any]] = []
    symbol_era_spans: List[Dict[str, Any]] = []

    EQUITY_4_SYMBOLS = ("AAPL", "MSFT", "NVDA", "TSLA")
    for sym in sorted(by_symbol.keys()):
        sym_strats = by_symbol[sym]
        is_macro = sym in MACRO_13_SYMBOLS
        ps = float(PIP_SIZES[sym])
        pv = float(PIP_VALUES_USD[sym])
        comm_pips, base_slip, stress_slip, def_min_lot, def_max_lot = _get_symbol_exec_params(sym)
        effective_stress_slip = stress_slip if is_macro else 0.35
        warmup_weeks = 12 if sym in EQUITY_4_SYMBOLS else (4 if is_macro else 2)

        fresh_wfiles = _locate_fresh_week_files(k_in, sym)
        hist_wfiles = _locate_hist_warmup_dir(k_in, sym, is_macro=is_macro)
        ticks, warmup_cnt, week_ranges, warmup_wks_used = _load_forward_with_causal_warmup(
            fresh_wfiles, hist_wfiles, warmup_weeks, load_ticks, TICK_DTYPE
        )
        assert len(ticks) > warmup_cnt + 10 and week_ranges, f"Insufficient ticks for {sym}"
        fresh_start_ts = int(week_ranges[0][0])
        min_entry_ts = int(ticks["timestamp"][warmup_cnt])
        assert min_entry_ts == fresh_start_ts, f"Expected entry cutoff {fresh_start_ts}, got {min_entry_ts}"

        era_min_ts = min(r[0] for r in week_ranges)
        era_max_ts = max(r[1] for r in week_ranges)
        total_target_ticks = int(len(ticks) - warmup_cnt)

        print(
            f"[{SHARD_ID}] {sym}: strats={len(sym_strats)} macro={is_macro} "
            f"fresh_wks={len(week_ranges)} warmup_wks={warmup_wks_used}/{warmup_weeks} "
            f"warmup_ticks={warmup_cnt:,} fresh_ticks={total_target_ticks:,}",
            flush=True,
        )

        for smeta in sym_strats:
            sid = smeta["strategy_id"]
            inst = compiled_classes[sid](symbol=sym, asset=sym, pip_size=ps)
            sigs, sl_a, tp_a = inst.generate_signals(ticks)
            if np.any(sigs != 0):
                tr = run_matching_loop(
                    ticks=ticks,
                    signals=sigs,
                    pip_size=ps,
                    sl_pips=sl_a,
                    tp_pips=tp_a,
                    use_slippage=True,
                    close_at_end=True,
                    commission_pips=comm_pips,
                    entry_slippage_pips=base_slip,
                    min_entry_timestamp=min_entry_ts,
                    enforce_subsequent_tick=True,
                )
                trades_1x.extend(
                    _extract_trade_rows(
                        tr, ticks, sigs, sl_a, tp_a, inst, smeta,
                        week_ranges, fresh_start_ts, pv, def_min_lot, def_max_lot,
                    )
                )

        ticks_st = _widen_spread(ticks, 1.30)
        del ticks
        gc.collect()

        for smeta in sym_strats:
            sid = smeta["strategy_id"]
            inst = compiled_classes[sid](symbol=sym, asset=sym, pip_size=ps)
            orig_ms = float(getattr(inst, "max_spread", DEFAULT_SPREAD_LIMITS.get(sym, 10.0)))
            inst.max_spread = orig_ms * 1.35
            try:
                sigs_st, sl_st, tp_st = inst.generate_signals(ticks_st)
            finally:
                inst.max_spread = orig_ms

            if np.any(sigs_st != 0):
                tr_st = run_matching_loop(
                    ticks=ticks_st,
                    signals=sigs_st,
                    pip_size=ps,
                    sl_pips=sl_st,
                    tp_pips=tp_st,
                    use_slippage=True,
                    close_at_end=True,
                    commission_pips=comm_pips,
                    entry_slippage_pips=effective_stress_slip,
                    min_entry_timestamp=min_entry_ts,
                    enforce_subsequent_tick=True,
                )
                trades_stress.extend(
                    _extract_trade_rows(
                        tr_st, ticks_st, sigs_st, sl_st, tp_st, inst, smeta,
                        week_ranges, fresh_start_ts, pv, def_min_lot, def_max_lot,
                    )
                )

        del ticks_st
        gc.collect()

        symbol_era_spans.append({
            "symbol": sym,
            "era": FORWARD_ERA,
            "raw_era_name": FORWARD_ERA,
            "min_ts_ms": int(era_min_ts),
            "max_ts_ms": int(era_max_ts),
            "holdout_min_ts_ms": int(era_min_ts),
            "holdout_max_ts_ms": int(era_max_ts),
            "target_weeks_count": int(len(week_ranges)),
            "holdout_weeks_count": int(len(week_ranges)),
            "warmup_weeks_used": int(warmup_wks_used),
            "warmup_ticks": int(warmup_cnt),
            "total_ticks": int(total_target_ticks),
        })

    def _sort_key(r: Dict[str, Any]) -> Tuple[int, int, str, str]:
        return (
            int(r["entry_time_ms"]),
            int(r["exit_time_ms"]),
            str(r["strategy_id"]),
            str(r["symbol"]),
        )

    trades_1x.sort(key=_sort_key)
    trades_stress.sort(key=_sort_key)

    def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
        with open(path, "w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(TRADE_CSV_COLUMNS))
            writer.writeheader()
            for r in rows:
                clean_r = {k: (str(r[k]).replace("$", "") if isinstance(r[k], str) else r[k]) for k in TRADE_CSV_COLUMNS}
                writer.writerow(clean_r)
        txt = path.read_text(encoding="utf-8")
        if "$" in txt:
            raise AssertionError(f"Forbidden '$' in exported CSV {path}")

    p_1x = out_dir / f"trades_1x_{SHARD_ID}.csv"
    p_st = out_dir / f"trades_stress13x_{SHARD_ID}.csv"
    p_sum = out_dir / f"shard_summary_{SHARD_ID}.json"

    _write_csv(p_1x, trades_1x)
    _write_csv(p_st, trades_stress)

    summary = {
        "shard_id": SHARD_ID,
        "era": FORWARD_ERA,
        "symbols": sorted(by_symbol.keys()),
        "strategy_count": len(strategies_meta),
        "trades_1x_count": len(trades_1x),
        "trades_stress13x_count": len(trades_stress),
        "symbol_era_spans": symbol_era_spans,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    p_sum.write_text(json.dumps(summary, indent=2).replace("$", ""), encoding="utf-8")
    print(
        f"[{SHARD_ID} DONE] 1x={len(trades_1x)} stress13x={len(trades_stress)} elapsed={summary['elapsed_sec']}s",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''


# ---------------------------------------------------------------------------
# Dataset & Kernel Bundle Builders
# ---------------------------------------------------------------------------
def _datasets_for_bt2_shard(shard_id: str, symbols: Sequence[str], account_user: str) -> List[str]:
    ds = full10._datasets_for_shard(shard_id, symbols, account_user)
    if BACKTEST2_DATASET_SLUG not in ds:
        ds.append(BACKTEST2_DATASET_SLUG)
    for d in ds:
        full10._assert_no_excluded_symbols_in_text(d, f"backtest-2 dataset source for {shard_id}")
    return ds


def _shard_slug(user: str, shard_id: str) -> str:
    return f"{user}/trd-v51-bt2-{shard_id.replace('_', '-')}"


def _shard_title(shard_id: str) -> str:
    return f"TRD V51 BT2 {shard_id.replace('_', ' ').upper()}"


def build_bt2_shard_kernel_bundle(
    shard: Mapping[str, Any],
    iid: int,
    *,
    work_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Builds and validates one Kaggle CPU forward-eval bundle for `backtest-2`."""
    iid_i = int(iid)
    if iid_i not in VALID_ACCOUNT_IIDS:
        raise ValueError(f"Invalid Kaggle account iid={iid_i}")

    shard_id = str(shard["shard_id"])
    symbols = [full10._assert_safe_symbol(s) for s in shard["symbols"]]
    strategies = list(shard["strategies"])

    info = get_instance_info(iid_i)
    user = str(info["username"]).strip()
    slug = _shard_slug(user, shard_id)
    title = _shard_title(shard_id)

    payload_obj = {
        "shard_id": shard_id,
        "symbols": symbols,
        "strategies": strategies,
    }
    payload_json = json.dumps(payload_obj, separators=(",", ":"))
    full10._assert_no_excluded_symbols_in_text(payload_json, f"shard {shard_id} payload")
    payload_b64 = base64.b64encode(zlib.compress(payload_json.encode("utf-8"), level=9)).decode("ascii")

    script_src = (
        KERNEL_SCRIPT_TEMPLATE
        .replace("__SHARD_ID__", shard_id)
        .replace("__SHARD_ID_REPR__", repr(shard_id))
        .replace("__PAYLOAD_B64_REPR__", repr(payload_b64))
    )
    ast.parse(script_src)

    wroot = work_dir if work_dir is not None else WORK_SCRATCH_DIR
    kdir = wroot / f"k_{shard_id}_k{iid_i}"
    kdir.mkdir(parents=True, exist_ok=True)
    py_name = f"v51_bt2_{shard_id}.py"
    full10._atomic_write_text(kdir / py_name, script_src)

    dataset_sources = _datasets_for_bt2_shard(shard_id, symbols, user)
    meta: Dict[str, Any] = {
        "id": slug,
        "title": title,
        "code_file": py_name,
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": False,
        "enable_tpu": False,
        "enable_internet": False,
        "dataset_sources": dataset_sources,
        "competition_sources": [],
        "kernel_sources": [],
    }
    full10._atomic_write_json(kdir / "kernel-metadata.json", meta)

    bundle = {
        "shard_id": shard_id,
        "iid": iid_i,
        "username": user,
        "symbols": symbols,
        "strategy_ids": [s["strategy_id"] for s in strategies],
        "strategy_count": len(strategies),
        "slug": slug,
        "title": title,
        "kdir": str(kdir),
        "py_file": str(kdir / py_name),
        "meta": meta,
    }
    validate_bt2_shard_kernel_bundle(bundle)
    return bundle


def validate_bt2_shard_kernel_bundle(bundle: Mapping[str, Any]) -> None:
    """Validates AST, privacy, internet-off, CPU-only, title/slug parity, datasets, and exclusions."""
    meta = dict(bundle["meta"])
    shard_id = str(bundle["shard_id"])
    assert shard_id in SHARD_ORDER, f"Unknown shard_id: {shard_id}"

    py_path = Path(bundle["py_file"])
    code_txt = py_path.read_text(encoding="utf-8")
    ast.parse(code_txt)

    assert meta.get("is_private") is True
    assert meta.get("enable_internet") is False
    assert meta.get("enable_gpu") is False
    assert meta.get("enable_tpu") is False
    assert "machine_shape" not in meta

    slug_tail = str(meta["id"]).split("/", 1)[1]
    assert slug_tail == f"trd-v51-bt2-{shard_id.replace('_', '-')}"
    title_slug = "-".join(str(meta["title"]).lower().split())
    assert title_slug == slug_tail, f"Title/slug mismatch: {title_slug!r} vs {slug_tail!r}"

    user = str(bundle["username"])
    ds = list(meta.get("dataset_sources") or [])
    assert f"{user}/{CODE_SYNC_SLUG}" in ds
    assert BACKTEST2_DATASET_SLUG in ds

    full_blob = (json.dumps(meta) + "\n" + code_txt).lower()
    for ex in EXCLUDED_SYMBOLS:
        assert ex.lower() not in full_blob


def dry_run_backtest2(
    *,
    accounts: str = DEFAULT_BT2_ACCOUNTS_STR,
    shards_filter: str = "",
    work_dir: Optional[Path] = None,
    root_dir: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    ctx = full10.load_v51_fleet_context(root_dir=root_dir)
    shards = full10._filter_shards(full10.partition_strategies_into_shards(ctx), shards_filter)
    acct_list = full10.parse_accounts(accounts)
    assignments = full10.assign_shards_to_accounts(shards, acct_list)

    bundles: List[Dict[str, Any]] = []
    for sh, iid in assignments:
        b = build_bt2_shard_kernel_bundle(sh, iid=iid, work_dir=work_dir)
        bundles.append(b)
        print(
            f"[BT2 DRY-RUN OK] K{iid} CPU {b['shard_id']:<13} | strats={b['strategy_count']:2d} | "
            f"syms={','.join(b['symbols'])} | slug={b['slug']} | datasets={len(b['meta']['dataset_sources'])}",
            flush=True,
        )
    return bundles


def _save_dispatch_manifest(dispatched: Sequence[Dict[str, Any]], partial: bool = False) -> Path:
    WORK_SCRATCH_DIR.mkdir(parents=True, exist_ok=True)
    order_map = {sid: idx for idx, sid in enumerate(SHARD_ORDER)}
    if partial and DISPATCH_MANIFEST_PATH.is_file():
        try:
            existing = json.loads(DISPATCH_MANIFEST_PATH.read_text(encoding="utf-8"))
        except Exception:
            existing = []
        if isinstance(existing, list):
            by_id = {str(r["shard_id"]): r for r in existing if isinstance(r, dict) and r.get("shard_id")}
            for r in dispatched:
                by_id[str(r["shard_id"])] = r
            merged = sorted(by_id.values(), key=lambda r: order_map.get(str(r.get("shard_id", "")), 999))
            full10._atomic_write_json(DISPATCH_MANIFEST_PATH, merged)
            return DISPATCH_MANIFEST_PATH
    ordered = sorted(dispatched, key=lambda r: order_map.get(str(r.get("shard_id", "")), 999))
    full10._atomic_write_json(DISPATCH_MANIFEST_PATH, ordered)
    return DISPATCH_MANIFEST_PATH


def _load_dispatch_manifest(shards_filter: str = "") -> List[Dict[str, Any]]:
    want = {s.strip() for s in shards_filter.split(",") if s.strip()} if shards_filter.strip() else None
    if DISPATCH_MANIFEST_PATH.is_file():
        items = json.loads(DISPATCH_MANIFEST_PATH.read_text(encoding="utf-8"))
    else:
        ctx = full10.load_v51_fleet_context()
        shards = full10.partition_strategies_into_shards(ctx)
        assignments = full10.assign_shards_to_accounts(shards, full10.parse_accounts(DEFAULT_BT2_ACCOUNTS_STR))
        items = []
        for sh, iid in assignments:
            user = str(get_instance_info(iid)["username"]).strip()
            items.append({
                "shard_id": sh["shard_id"],
                "iid": iid,
                "username": user,
                "slug": _shard_slug(user, sh["shard_id"]),
                "symbols": list(sh["symbols"]),
                "strategy_count": len(sh["strategies"]),
            })
    if want is not None:
        items = [it for it in items if str(it.get("shard_id")) in want]
    return items


def push_backtest2(
    *,
    accounts: str = DEFAULT_BT2_ACCOUNTS_STR,
    shards_filter: str = "",
    skip_sync: bool = False,
) -> List[Dict[str, Any]]:
    ctx = full10.load_v51_fleet_context()
    shards = full10._filter_shards(full10.partition_strategies_into_shards(ctx), shards_filter)
    acct_list = full10.parse_accounts(accounts)
    assignments = full10.assign_shards_to_accounts(shards, acct_list)

    if not skip_sync:
        sync_iids = sorted(set(acct_list) | {iid for _, iid in assignments})
        rc = sync_all_accounts(sync_iids)
        if rc != 0:
            raise RuntimeError(f"sync_all_accounts({sync_iids}) failed with rc={rc}")

    by_iid: Dict[int, List[Dict[str, Any]]] = {}
    for sh, iid in assignments:
        by_iid.setdefault(iid, []).append(sh)

    acct_locks = {iid: threading.Lock() for iid in set(acct_list) | set(by_iid.keys())}
    dispatched: List[Dict[str, Any]] = []
    errors: List[str] = []

    def _push_acct(iid: int, acct_shards: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[str]]:
        ok_list: List[Dict[str, Any]] = []
        err_list: List[str] = []
        for sh in acct_shards:
            b = build_bt2_shard_kernel_bundle(sh, iid=iid)
            with acct_locks[iid]:
                ok, out = full10._run_kaggle_push(iid, Path(b["kdir"]))
            print(f"[BT2 PUSH K{iid} CPU {b['shard_id']:<13}] ok={ok} | {out}", flush=True)
            if ok:
                ok_list.append({
                    "shard_id": b["shard_id"],
                    "iid": iid,
                    "username": b["username"],
                    "slug": b["slug"],
                    "symbols": b["symbols"],
                    "strategy_count": b["strategy_count"],
                })
            else:
                err_list.append(f"{b['shard_id']}(K{iid}): {out}")
        return ok_list, err_list

    with ThreadPoolExecutor(max_workers=max(1, len(by_iid))) as pool:
        futs = [pool.submit(_push_acct, iid, by_iid[iid]) for iid in sorted(by_iid)]
        for fut in futs:
            ok_l, err_l = fut.result()
            dispatched.extend(ok_l)
            errors.extend(err_l)

    if dispatched:
        mp_path = _save_dispatch_manifest(dispatched, partial=bool(shards_filter.strip()))
        print(f"[V5.1 BT2 DISPATCHED] {len(dispatched)}/{len(assignments)} shards -> {mp_path}", flush=True)
    if errors:
        raise RuntimeError("; ".join(errors))
    return dispatched


def status_backtest2(*, shards_filter: str = "") -> Dict[str, str]:
    items = _load_dispatch_manifest(shards_filter=shards_filter)
    states: Dict[str, str] = {}

    def _one(it: Mapping[str, Any]) -> Tuple[int, str, str, str]:
        iid = int(it["iid"])
        sid = str(it["shard_id"])
        slug = str(it["slug"])
        res = run_kaggle_cli(iid, ["kernels", "status", slug], check=False, capture_output=True)
        return iid, sid, slug, (res.stdout or res.stderr or "").strip()

    with ThreadPoolExecutor(max_workers=min(8, max(1, len(items)))) as pool:
        for iid, sid, slug, msg in pool.map(_one, items):
            states[sid] = msg
            print(f"[BT2 STATUS K{iid} CPU {sid:<13}] {slug} -> {msg}", flush=True)
    return states


def merge_harvested_bt2_shards(
    raw_shards_dir: Optional[Path] = None,
    out_dir: Optional[Path] = None,
    expected_shards: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    rdir = raw_shards_dir if raw_shards_dir is not None else RAW_SHARDS_DIR
    odir = out_dir if out_dir is not None else BACKTEST_RESULTS_DIR
    odir.mkdir(parents=True, exist_ok=True)

    summary_files = sorted(rdir.rglob("shard_summary_*.json"))
    all_spans: List[Dict[str, Any]] = []
    shard_meta_list: List[Dict[str, Any]] = []
    for sp in summary_files:
        txt = sp.read_text(encoding="utf-8")
        full10._assert_zero_dollars_text(txt, str(sp))
        data = json.loads(txt)
        shard_meta_list.append({
            "shard_id": data.get("shard_id"),
            "symbols": list(data.get("symbols") or []),
            "strategy_count": int(data.get("strategy_count", 0)),
            "trades_1x_count": int(data.get("trades_1x_count", 0)),
            "trades_stress13x_count": int(data.get("trades_stress13x_count", 0)),
            "elapsed_sec": float(data.get("elapsed_sec", 0.0)),
        })
        for span_rec in data.get("symbol_era_spans") or []:
            all_spans.append(dict(span_rec))

    def _merge_csv_glob(pattern: str, dst_path: Path) -> int:
        dedup: Dict[Tuple[str, str, int, int, int], Dict[str, Any]] = {}
        for cp in sorted(rdir.rglob(pattern)):
            with open(cp, "r", encoding="utf-8", newline="") as fh:
                reader = csv.DictReader(fh)
                for row in reader:
                    sym = full10._assert_safe_symbol(str(row.get("symbol", "")))
                    sid = str(row["strategy_id"]).strip()
                    full10._assert_no_excluded_symbols_in_text(sid, str(cp))
                    era = str(row["era"]).strip()
                    et = int(row["entry_time_ms"])
                    xt = int(row["exit_time_ms"])
                    d = int(row["direction"])
                    key = (sid, era, et, xt, d)
                    if key in dedup:
                        continue
                    dedup[key] = {
                        "strategy_id": sid,
                        "symbol": sym,
                        "asset_class": str(row["asset_class"]).strip().lower(),
                        "tier": str(row["tier"]).strip(),
                        "in_non_overlapping": int(row["in_non_overlapping"]),
                        "in_diversified": int(row["in_diversified"]),
                        "era": era,
                        "week_num": int(row["week_num"]),
                        "is_holdout": int(row["is_holdout"]),
                        "signal_time_ms": int(row["signal_time_ms"]),
                        "entry_time_ms": et,
                        "exit_time_ms": xt,
                        "direction": d,
                        "pips": float(row["pips"]),
                        "sl_pips": float(row["sl_pips"]),
                        "tp_pips": float(row["tp_pips"]),
                        "exit_reason": int(row["exit_reason"]),
                        "lot_1x": float(row["lot_1x"]),
                        "realized_r": float(row["realized_r"]),
                        "pure_sl_r": float(row["pure_sl_r"]),
                    }
        ordered = sorted(
            dedup.values(),
            key=lambda r: (
                int(r["entry_time_ms"]),
                int(r["exit_time_ms"]),
                str(r["strategy_id"]),
                str(r["symbol"]),
            ),
        )
        tmp_p = dst_path.with_name(f".{dst_path.name}.tmp.{os.getpid()}")
        with open(tmp_p, "w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(TRADE_CSV_COLUMNS))
            writer.writeheader()
            for r in ordered:
                writer.writerow(r)
        full10._assert_zero_dollars_text(tmp_p.read_text(encoding="utf-8"), str(dst_path))
        os.replace(tmp_p, dst_path)
        return len(ordered)

    n_1x = _merge_csv_glob("trades_1x_*.csv", odir / MASTER_TRADES_1X_PATH.name)
    n_st = _merge_csv_glob("trades_stress13x_*.csv", odir / MASTER_TRADES_STRESS_PATH.name)

    all_spans.sort(key=lambda r: (str(r.get("symbol", "")), str(r.get("era", ""))))
    era_spans_global: Dict[str, Dict[str, Any]] = {}
    sub = [r for r in all_spans if r.get("era") == FORWARD_ERA_NAME and int(r.get("max_ts_ms", 0)) > int(r.get("min_ts_ms", 0))]
    if sub:
        e_min = min(int(r["min_ts_ms"]) for r in sub)
        e_max = max(int(r["max_ts_ms"]) for r in sub)
        era_spans_global[FORWARD_ERA_NAME] = {
            "min_ts_ms": e_min,
            "max_ts_ms": e_max,
            "span_ms": max(0, e_max - e_min),
            "holdout_min_ts_ms": e_min,
            "holdout_max_ts_ms": e_max,
            "holdout_span_ms": max(0, e_max - e_min),
        }

    spans_payload = {
        "shards_harvested": sorted(str(m["shard_id"]) for m in shard_meta_list if m.get("shard_id")),
        "expected_shards": list(expected_shards) if expected_shards is not None else sorted(str(m["shard_id"]) for m in shard_meta_list if m.get("shard_id")),
        "shards_summary": shard_meta_list,
        "symbol_era_spans": all_spans,
        "era_spans_global": era_spans_global,
        "merged_trades_1x": n_1x,
        "merged_trades_stress13x": n_st,
    }
    full10._atomic_write_json(odir / MASTER_ERA_SPANS_PATH.name, spans_payload, check_zero_dollar=True)
    return spans_payload


def harvest_backtest2(*, shards_filter: str = "") -> Dict[str, Any]:
    items = _load_dispatch_manifest(shards_filter=shards_filter)
    RAW_SHARDS_DIR.mkdir(parents=True, exist_ok=True)
    acct_locks = {int(it["iid"]): threading.Lock() for it in items}

    def _fetch(it: Mapping[str, Any]) -> Tuple[Mapping[str, Any], Path, int, str]:
        iid = int(it["iid"])
        sid = str(it["shard_id"])
        slug = str(it["slug"])
        out_dir = RAW_SHARDS_DIR / sid
        out_dir.mkdir(parents=True, exist_ok=True)
        with acct_locks[iid]:
            res = run_kaggle_cli(iid, ["kernels", "output", slug, "-p", str(out_dir)], check=False, capture_output=True)
        return it, out_dir, res.returncode, (res.stdout or res.stderr or "").strip()

    with ThreadPoolExecutor(max_workers=min(8, max(1, len(items)))) as pool:
        fetched = list(pool.map(_fetch, items))

    for it, out_dir, rc, msg in fetched:
        sid = str(it["shard_id"])
        sum_p = next(out_dir.rglob(f"shard_summary_{sid}.json"), out_dir / f"shard_summary_{sid}.json")
        if sum_p.is_file():
            print(f"[BT2 HARVEST OK]   K{it['iid']} {sid:<13} -> {sum_p}", flush=True)
        else:
            print(f"[BT2 HARVEST MISS] K{it['iid']} {sid:<13} rc={rc} | {msg}", flush=True)

    merged = merge_harvested_bt2_shards(
        raw_shards_dir=RAW_SHARDS_DIR,
        out_dir=BACKTEST_RESULTS_DIR,
        expected_shards=[str(it["shard_id"]) for it in items],
    )
    print(
        f"[BT2 HARVEST MERGED] shards={len(merged['shards_harvested'])}/{len(items)} | "
        f"trades_1x={merged['merged_trades_1x']} | trades_stress13x={merged['merged_trades_stress13x']}",
        flush=True,
    )
    return merged


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="v5.1 Forward Out-of-Sample Raw-Tick Backtester on devchaudharyyy2/trd-backtest-2."
    )
    parser.add_argument("--dry-run", action="store_true", help="Build and validate all 8 shard bundles without pushing.")
    parser.add_argument("--push", action="store_true", help="Sync code and push active shard kernels across Kaggle accounts.")
    parser.add_argument("--skip-sync", action="store_true", help="Skip sync_all_accounts before --push.")
    parser.add_argument("--status", action="store_true", help="Check live Kaggle kernel status.")
    parser.add_argument("--harvest", action="store_true", help="Download completed shard outputs and merge master CSVs/JSON.")
    parser.add_argument("--accounts", default=DEFAULT_BT2_ACCOUNTS_STR, help="Comma-separated Kaggle iids (default: 2,6).")
    parser.add_argument("--shards", default="", help="Optional comma-separated shard IDs to filter.")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.dry_run:
        dry_run_backtest2(accounts=args.accounts, shards_filter=args.shards)
        return 0
    if args.push:
        push_backtest2(accounts=args.accounts, shards_filter=args.shards, skip_sync=bool(args.skip_sync))
    if args.status:
        status_backtest2(shards_filter=args.shards)
    if args.harvest:
        harvest_backtest2(shards_filter=args.shards)
    if not (args.dry_run or args.push or args.status or args.harvest):
        status_backtest2(shards_filter=args.shards)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
