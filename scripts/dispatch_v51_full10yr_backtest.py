#!/usr/bin/env python3
"""
v5.1 Full 10.73-Year Multi-Asset Cloud Backtest Dispatcher & Harvester
(`scripts/dispatch_v51_full10yr_backtest.py`)
======================================================================
Dynamically reads `v5.1/FLEET_MANIFEST.json` and `v5.1/PORTFOLIO_10YR_REPORT.json`
at runtime, partitions all active symbols across 8 balanced Kaggle CPU shards,
executes raw-tick 1.0x + 1.30x spread-stress evaluations per isolated era via
`tick_engine.core.engine.run_matching_loop`, and harvests deduplicated sorted
master trade tables + exact era timestamp spans.

Safety & Governance:
  - Permanently excludes `USDJPY` and `USATECHIDXUSD` from symbols, datasets,
    manifest payloads, and generated scripts.
  - Enforces `"is_private": true`, `"enable_internet": false`, `"enable_gpu": false`,
    `"enable_tpu": false`, and exact title/slug parity on all 8 shards.
  - Exports pure-Pip / pure-R CSV and JSON artifacts with ZERO `$` characters
    and ZERO `usd` / `dollar` keys.

Usage (PowerShell 5.1, OPENBLAS_NUM_THREADS=1):
  .venv\\Scripts\\python.exe -u scripts/dispatch_v51_full10yr_backtest.py --dry-run
  .venv\\Scripts\\python.exe -u scripts/dispatch_v51_full10yr_backtest.py --push
  .venv\\Scripts\\python.exe -u scripts/dispatch_v51_full10yr_backtest.py --status
  .venv\\Scripts\\python.exe -u scripts/dispatch_v51_full10yr_backtest.py --harvest
"""
from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import ast
import base64
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
import csv
import json
import math
from pathlib import Path
import re
import sys
import threading
from typing import Any, Dict, List, Optional, Sequence, Tuple
import zlib

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ta_edge_sop.kaggle_accounts import (  # noqa: E402
    CODE_SYNC_SLUG,
    SYMBOL_TO_10YR_SHARD,
    get_instance_info,
    run_kaggle_cli,
)
from ta_edge_sop.lib.kaggle_wave import sync_all_accounts  # noqa: E402
from ta_edge_sop.ta_core import MACRO_13_SYMBOLS  # noqa: E402

EXCLUDED_SYMBOLS: Tuple[str, ...] = ("USDJPY", "USATECHIDXUSD", "NSXUSD")
VALID_ACCOUNT_IIDS: Tuple[int, ...] = (1, 2, 3, 4, 5, 6)
DEFAULT_ACCOUNTS_STR: str = "2,6,1,3,4,5"
ACCOUNT_CPU_CAPACITY: Dict[int, int] = {1: 1, 2: 5, 3: 5, 4: 5, 5: 5, 6: 5}
MACRO_HUB_USER: str = "devchaudharyyy2"

V51_DIR: Path = ROOT_DIR / "v5.1"
MANIFEST_JSON_PATH: Path = V51_DIR / "FLEET_MANIFEST.json"
PORTFOLIO_REPORT_JSON_PATH: Path = V51_DIR / "PORTFOLIO_10YR_REPORT.json"

WORK_SCRATCH_DIR: Path = ROOT_DIR / "scratch" / "v51_full10yr_backtest"
DISPATCH_MANIFEST_PATH: Path = WORK_SCRATCH_DIR / "dispatch_manifest.json"

BACKTEST_RESULTS_DIR: Path = V51_DIR / "backtest_results"
RAW_SHARDS_DIR: Path = BACKTEST_RESULTS_DIR / "raw_shards"
MASTER_TRADES_1X_PATH: Path = BACKTEST_RESULTS_DIR / "v51_full10yr_raw_trades_1x.csv"
MASTER_TRADES_STRESS_PATH: Path = BACKTEST_RESULTS_DIR / "v51_full10yr_raw_trades_stress13x.csv"
MASTER_ERA_SPANS_PATH: Path = BACKTEST_RESULTS_DIR / "raw_shards_era_spans.json"

SHARD_ORDER: Tuple[str, ...] = (
    "fx_s1",
    "fx_s2",
    "fx_s3",
    "ma_metals",
    "ma_indices",
    "ma_aapl",
    "ma_msft_nvda",
    "ma_tsla",
)

SHARD_SYMBOL_FILTERS: Dict[str, Tuple[str, ...]] = {
    "fx_s1": tuple(sorted(s for s, sid in SYMBOL_TO_10YR_SHARD.items() if sid in (1, 2, 3, 4))),
    "fx_s2": tuple(sorted(s for s, sid in SYMBOL_TO_10YR_SHARD.items() if sid == 5)),
    "fx_s3": tuple(sorted(s for s, sid in SYMBOL_TO_10YR_SHARD.items() if sid == 6)),
    "ma_metals": ("XAUUSD", "XAGUSD"),
    "ma_indices": ("FRXEUR", "UKXGBP", "SPXUSD", "HKXHKD"),
    "ma_aapl": ("AAPL",),
    "ma_msft_nvda": ("MSFT", "NVDA"),
    "ma_tsla": ("TSLA",),
}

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

DEFAULT_ASSET_CLASSES: Dict[str, str] = {
    **{s: "forex" for s in SYMBOL_TO_10YR_SHARD},
    "XAUUSD": "metal",
    "XAGUSD": "metal",
    "FRXEUR": "index",
    "UKXGBP": "index",
    "SPXUSD": "index",
    "HKXHKD": "index",
    "AAPL": "stock",
    "MSFT": "stock",
    "NVDA": "stock",
    "TSLA": "stock",
}


# ---------------------------------------------------------------------------
# Zero-Dollar Sanitization & Safe Atomic File Helpers
# ---------------------------------------------------------------------------
def _is_forbidden_key(key: Any) -> bool:
    kl = str(key).strip().lower()
    return ("$" in kl) or ("usd" in kl) or ("dollar" in kl)


def _sanitize_json_obj(obj: Any) -> Any:
    if isinstance(obj, Mapping):
        out: Dict[str, Any] = {}
        for k, v in obj.items():
            if _is_forbidden_key(k):
                raise AssertionError(f"Forbidden key containing dollar/usd in output: {k!r}")
            out[str(k)] = _sanitize_json_obj(v)
        return out
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json_obj(v) for v in obj]
    if isinstance(obj, str):
        return obj.replace("$", "") if "$" in obj else obj
    if isinstance(obj, float):
        if math.isinf(obj):
            return 99.99 if obj > 0 else -99.99
        return round(obj, 6) if math.isfinite(obj) else 0.0
    if isinstance(obj, Path):
        return str(obj).replace("$", "")
    return obj


def _assert_zero_dollars_text(text: str, label: str = "output") -> None:
    if "$" in text:
        raise AssertionError(f"Forbidden '$' character detected in {label}")


def _atomic_write_text(path: Path, text: str, check_zero_dollar: bool = False) -> None:
    if check_zero_dollar:
        _assert_zero_dollars_text(text, str(path))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = path.with_name(f".{path.name}.tmp.{os.getpid()}.{threading.get_ident()}")
    tmp_p.write_text(text, encoding="utf-8")
    os.replace(tmp_p, path)


def _atomic_write_json(path: Path, payload: Any, check_zero_dollar: bool = False) -> None:
    clean = _sanitize_json_obj(payload) if check_zero_dollar else payload
    text = json.dumps(clean, indent=2)
    _atomic_write_text(path, text, check_zero_dollar=check_zero_dollar)


def _assert_no_excluded_symbols_in_text(blob: str, context: str = "") -> None:
    low = blob.lower()
    for ex in EXCLUDED_SYMBOLS:
        if ex.lower() in low:
            raise AssertionError(f"Excluded symbol {ex!r} detected in {context or 'payload'}")


# ---------------------------------------------------------------------------
# Dynamic Manifest & Fleet Partitioning
# ---------------------------------------------------------------------------
def _assert_safe_symbol(symbol: str) -> str:
    sym = str(symbol).strip().upper().split(".", 1)[0]
    if not sym:
        raise ValueError("Empty symbol in manifest")
    if sym in EXCLUDED_SYMBOLS:
        raise AssertionError(f"Excluded symbol {sym!r} is permanently forbidden.")
    return sym


def _resolve_asset_class(sym: str, raw_ac: Any = None, manifest_ac: Optional[Mapping[str, Any]] = None) -> str:
    if raw_ac:
        return str(raw_ac).strip().lower()
    if manifest_ac:
        for ac, meta in manifest_ac.items():
            if not isinstance(meta, Mapping):
                continue
            pool = {str(x).strip().upper() for x in (meta.get("symbols_active") or [])}
            pool |= {str(x).strip().upper() for x in (meta.get("symbols_reserved") or [])}
            if sym in pool:
                return str(ac).strip().lower()
    if sym in DEFAULT_ASSET_CLASSES:
        return DEFAULT_ASSET_CLASSES[sym]
    raise ValueError(f"Cannot resolve asset_class for symbol {sym!r}")


def load_v51_fleet_context(
    manifest_path: Optional[Path] = None,
    report_path: Optional[Path] = None,
    root_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Dynamically reads `v5.1/FLEET_MANIFEST.json` and `v5.1/PORTFOLIO_10YR_REPORT.json`
    at runtime, validating zero `USDJPY` / `USATECHIDXUSD` leakage and resolving
    strategy files, asset classes, and membership flags.
    """
    rdir = root_dir if root_dir is not None else ROOT_DIR
    mf_p = manifest_path if manifest_path is not None else (rdir / "v5.1" / "FLEET_MANIFEST.json")
    rep_p = report_path if report_path is not None else (rdir / "v5.1" / "PORTFOLIO_10YR_REPORT.json")

    if not mf_p.is_file():
        raise FileNotFoundError(f"Missing v5.1 manifest: {mf_p}")
    if not rep_p.is_file():
        raise FileNotFoundError(f"Missing v5.1 portfolio report: {rep_p}")

    mf_raw = mf_p.read_text(encoding="utf-8")
    rep_raw = rep_p.read_text(encoding="utf-8")
    _assert_no_excluded_symbols_in_text(mf_raw, str(mf_p))
    _assert_no_excluded_symbols_in_text(rep_raw, str(rep_p))

    mf = json.loads(mf_raw)
    rep = json.loads(rep_raw)

    non_ov_block = rep.get("v51_non_overlapping_fleet") or {}
    div_block = rep.get("v51_diversified_one_per_symbol") or {}
    non_ov_ids = {str(x).strip() for x in (non_ov_block.get("strategy_ids") or []) if str(x).strip()}
    div_ids = {str(x).strip() for x in (div_block.get("strategy_ids") or []) if str(x).strip()}

    for sid in non_ov_ids | div_ids:
        _assert_no_excluded_symbols_in_text(sid, "portfolio report strategy_ids")
    for sym in list(non_ov_block.get("symbols") or []) + list(div_block.get("symbols") or []):
        _assert_safe_symbol(sym)

    ac_meta = mf.get("asset_classes") or {}
    raw_strats = mf.get("strategies") or []
    if not raw_strats:
        raise ValueError(f"No strategies found in {mf_p}")

    strategies: List[Dict[str, Any]] = []
    seen_sids: set[str] = set()
    for entry in raw_strats:
        if not isinstance(entry, Mapping):
            continue
        sid = str(entry.get("strategy_id") or entry.get("candidate_id") or "").strip()
        if not sid:
            raise ValueError(f"Manifest entry missing strategy_id: {entry}")
        if sid in seen_sids:
            raise ValueError(f"Duplicate strategy_id in manifest: {sid}")
        seen_sids.add(sid)

        sym = _assert_safe_symbol(str(entry.get("symbol") or ""))
        _assert_no_excluded_symbols_in_text(sid, f"strategy_id {sid}")

        ac = _resolve_asset_class(sym, entry.get("asset_class"), ac_meta)
        tier = str(entry.get("tier") or entry.get("holdout_tier") or "PORTFOLIO_COMPONENT").strip()
        rel_file = str(entry.get("file") or "").strip().replace("\\", "/")
        if not rel_file:
            raise ValueError(f"Manifest strategy {sid} missing 'file' field")
        strat_path = rdir / rel_file
        if not strat_path.is_file():
            raise FileNotFoundError(f"Missing strategy file for {sid}: {strat_path}")

        code_str = strat_path.read_text(encoding="utf-8")
        _assert_no_excluded_symbols_in_text(code_str, rel_file)

        strategies.append({
            "strategy_id": sid,
            "symbol": sym,
            "asset_class": ac,
            "tier": tier,
            "in_non_overlapping": int(sid in non_ov_ids),
            "in_diversified": int(sid in div_ids),
            "file": rel_file,
            "code": code_str,
        })

    return {
        "strategies": strategies,
        "non_overlapping_ids": sorted(non_ov_ids),
        "diversified_ids": sorted(div_ids),
        "active_symbols": sorted({s["symbol"] for s in strategies}),
    }


def _shard_for_symbol(symbol: str) -> str:
    sym = _assert_safe_symbol(symbol)
    for shard_id in SHARD_ORDER:
        if sym in SHARD_SYMBOL_FILTERS[shard_id]:
            return shard_id
    raise ValueError(f"Active symbol {sym!r} does not map to any of the 8 v5.1 backtest shards.")


def _datasets_for_shard(shard_id: str, symbols: Sequence[str], account_user: str) -> List[str]:
    ds: List[str] = []
    if shard_id.startswith("fx_"):
        shard_nums = sorted({
            int(SYMBOL_TO_10YR_SHARD[s])
            for s in symbols
            if s in SYMBOL_TO_10YR_SHARD
        })
        ds.extend(f"{MACRO_HUB_USER}/trd-10yr-ticks-shard-{i}" for i in shard_nums)
    else:
        for s in sorted(set(symbols)):
            ds.append(f"{MACRO_HUB_USER}/trd-10yr-macro-{s.lower()}")
    ds.append(f"{account_user}/{CODE_SYNC_SLUG}")
    for d in ds:
        _assert_no_excluded_symbols_in_text(d, f"dataset source for {shard_id}")
    return ds


def partition_strategies_into_shards(context: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """
    Dynamically partitions active manifest strategies into the 8 balanced Kaggle CPU
    shards (`fx_s1`..`fx_s3`, `ma_metals`, `ma_indices`, `ma_aapl`, `ma_msft_nvda`, `ma_tsla`),
    skipping empty shards cleanly.
    """
    by_shard: Dict[str, List[Dict[str, Any]]] = {sid: [] for sid in SHARD_ORDER}
    for s in context.get("strategies") or []:
        shard_id = _shard_for_symbol(s["symbol"])
        by_shard[shard_id].append(dict(s))

    shards: List[Dict[str, Any]] = []
    for shard_id in SHARD_ORDER:
        items = by_shard[shard_id]
        if not items:
            continue
        syms = sorted({str(it["symbol"]).upper() for it in items})
        items_sorted = sorted(items, key=lambda x: (x["symbol"], x["strategy_id"]))
        shards.append({
            "shard_id": shard_id,
            "symbols": syms,
            "strategies": items_sorted,
            "is_fx": shard_id.startswith("fx_"),
        })
    if not shards:
        raise ValueError("All 8 shards are empty after partitioning manifest strategies.")
    return shards


def parse_accounts(accounts_str: str = DEFAULT_ACCOUNTS_STR) -> List[int]:
    tokens = [t.strip() for t in str(accounts_str or DEFAULT_ACCOUNTS_STR).split(",") if t.strip()]
    if not tokens:
        tokens = [t.strip() for t in DEFAULT_ACCOUNTS_STR.split(",")]
    out: List[int] = []
    seen: set[int] = set()
    for tok in tokens:
        low = tok.lower()
        if low.startswith("k"):
            low = low[1:]
        iid = int(low)
        if iid not in VALID_ACCOUNT_IIDS:
            raise ValueError(f"Unsupported Kaggle account iid={iid!r}; expected 1..6")
        if iid not in seen:
            seen.add(iid)
            out.append(iid)
    return out


def assign_shards_to_accounts(
    shards: Sequence[Mapping[str, Any]],
    accounts: Sequence[int],
) -> List[Tuple[Dict[str, Any], int]]:
    """
    Assigns shards across `accounts` in priority order while honoring K1's 1-CPU-slot
    limit (`ACCOUNT_CPU_CAPACITY`) whenever total pool capacity permits.
    """
    if not accounts:
        raise ValueError("accounts cannot be empty")
    acct_list = [int(a) for a in accounts]
    used: Dict[int, int] = {a: 0 for a in acct_list}
    total_cap = sum(ACCOUNT_CPU_CAPACITY.get(a, 5) for a in acct_list)

    assignments: List[Tuple[Dict[str, Any], int]] = []
    cursor = 0
    for sh in shards:
        chosen: Optional[int] = None
        if len(assignments) < total_cap:
            for offset in range(len(acct_list)):
                cand = acct_list[(cursor + offset) % len(acct_list)]
                if used[cand] < ACCOUNT_CPU_CAPACITY.get(cand, 5):
                    chosen = cand
                    cursor = (cursor + offset + 1) % len(acct_list)
                    break
        if chosen is None:
            chosen = acct_list[cursor % len(acct_list)]
            cursor = (cursor + 1) % len(acct_list)
        used[chosen] += 1
        assignments.append((dict(sh), chosen))
    return assignments


# ---------------------------------------------------------------------------
# Kaggle Inner Kernel Script Template (1.0x + 1.30x Raw-Tick Dual-Era Evaluator)
# ---------------------------------------------------------------------------
KERNEL_SCRIPT_TEMPLATE = r'''#!/usr/bin/env python3
"""
v5.1 Full 10.73-Year Raw-Tick Shard Backtester (__SHARD_ID__)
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


def _locate_fx_symbol_eras(k_in: Path, sym: str) -> List[Dict[str, Any]]:
    sym_u = sym.strip().upper()
    sym_dir: Optional[Path] = None
    for era15 in sorted(k_in.rglob("era_2015_2019")):
        if not era15.is_dir():
            continue
        parent = era15.parent
        if parent.name.strip().upper() == sym_u and (parent / "era_2021_2026").is_dir():
            sym_dir = parent
            break
    if sym_dir is None:
        raise FileNotFoundError(f"Could not locate FX symbol dir {sym_u} under {k_in}")

    era0_dir = sym_dir / "era_2015_2019"
    era1_dir = sym_dir / "era_2021_2026"
    w0 = _scan_era_week_files(era0_dir)
    w1 = _scan_era_week_files(era1_dir)
    if not w0 or not w1:
        raise FileNotFoundError(f"Missing weekly parquets for {sym_u}: {era0_dir} / {era1_dir}")

    return [
        {
            "era_idx": 0,
            "era": "era_2015_2019",
            "raw_era_name": "era_2015_2019",
            "era_dir": era0_dir,
            "week_files": w0,
            "holdout_weeks": set(range(81, 181)),
        },
        {
            "era_idx": 1,
            "era": "era_2021_2026",
            "raw_era_name": "era_2021_2026",
            "era_dir": era1_dir,
            "week_files": w1,
            "holdout_weeks": set(range(101, 201)),
        },
    ]


def _locate_macro_symbol_eras(k_in: Path, sym: str) -> List[Dict[str, Any]]:
    from ta_edge_sop.four_frontiers.dukascopy_macro_miner import find_split_manifest, load_dual_era_split
    from ta_edge_sop.ta_core import _parse_split_era_items

    sym_u = sym.strip().upper()
    canon_names = ("era_2015_2019", "era_2021_2026")
    try:
        manifest_p = find_split_manifest(sym_u, k_in)
        base_dir = manifest_p.parent
        era_items = _parse_split_era_items(manifest_p)
        if len(era_items) == 2:
            out: List[Dict[str, Any]] = []
            for idx, (era_key, era_dict) in enumerate(era_items):
                edir = base_dir / era_key
                wfiles = _scan_era_week_files(edir)
                if not wfiles:
                    raise FileNotFoundError(f"No weekly parquets in {edir} for {sym_u}")
                hold_raw = era_dict.get("holdout_weeks")
                if hold_raw is not None:
                    hold_wks = {int(w) for w in hold_raw}
                else:
                    hold_wks = {
                        wk
                        for f in (era_dict.get("holdout_files") or [])
                        for wk in [_extract_week_num(Path(f))]
                        if wk is not None
                    }
                out.append({
                    "era_idx": idx,
                    "era": canon_names[idx],
                    "raw_era_name": str(era_key),
                    "era_dir": edir,
                    "week_files": wfiles,
                    "holdout_weeks": hold_wks,
                })
            return out
    except FileNotFoundError:
        pass

    split_info = load_dual_era_split(sym_u, k_in)
    eras_raw = split_info.get("eras") or []
    if len(eras_raw) != 2:
        raise ValueError(f"Expected 2 eras for {sym_u}, got {len(eras_raw)}")

    out = []
    for idx, einfo in enumerate(eras_raw):
        edir = Path(einfo["era_dir"])
        wfiles = _scan_era_week_files(edir)
        if not wfiles:
            for hp in einfo.get("holdout_files") or []:
                hp_p = Path(hp)
                if hp_p.is_file():
                    wk = _extract_week_num(hp_p)
                    if wk is not None:
                        wfiles[wk] = hp_p
        if not wfiles:
            raise FileNotFoundError(f"No weekly parquets in {edir} for {sym_u}")
        hold_wks = {int(w) for w in (einfo.get("holdout_weeks") or [])}
        out.append({
            "era_idx": idx,
            "era": canon_names[idx],
            "raw_era_name": str(einfo.get("era_key") or canon_names[idx]),
            "era_dir": edir,
            "week_files": wfiles,
            "holdout_weeks": hold_wks,
        })
    return out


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


def _load_chunk_ticks(
    week_files: Dict[int, Path],
    all_weeks: Sequence[int],
    chunk_weeks: Sequence[int],
    warmup_weeks: int,
    load_ticks_fn: Any,
    tick_dtype: Any,
) -> Tuple[np.ndarray, int, List[Tuple[int, int, int]]]:
    first_w = int(chunk_weeks[0])
    prev_weeks = [int(w) for w in all_weeks if int(w) < first_w][-int(warmup_weeks):] if warmup_weeks > 0 else []

    parts: List[np.ndarray] = []
    warmup_cnt = 0
    for w in prev_weeks:
        wp = week_files.get(w)
        if wp is not None and wp.is_file():
            arr = load_ticks_fn(wp)
            if len(arr) > 0:
                parts.append(arr)
                warmup_cnt += len(arr)

    week_ranges: List[Tuple[int, int, int]] = []
    target_cnt = 0
    for w in chunk_weeks:
        wi = int(w)
        wp = week_files.get(wi)
        if wp is not None and wp.is_file():
            arr = load_ticks_fn(wp)
            if len(arr) > 0:
                w_start_ms = int(arr["timestamp"][0])
                w_end_ms = int(arr["timestamp"][-1])
                week_ranges.append((w_start_ms, w_end_ms, wi))
                parts.append(arr)
                target_cnt += len(arr)

    if target_cnt == 0 or not parts:
        return np.empty(0, dtype=tick_dtype), 0, []

    ticks = parts[0] if len(parts) == 1 else np.concatenate(parts)
    return ticks, warmup_cnt, week_ranges


def _extract_trade_rows(
    tr: np.ndarray,
    ticks: np.ndarray,
    sigs: np.ndarray,
    sl_a: np.ndarray,
    tp_a: np.ndarray,
    inst: Any,
    smeta: Dict[str, Any],
    era_name: str,
    week_ranges: Sequence[Tuple[int, int, int]],
    holdout_weeks: set[int],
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
        is_hold = 1 if wk_num in holdout_weeks else 0

        rows.append({
            "strategy_id": smeta["strategy_id"],
            "symbol": smeta["symbol"],
            "asset_class": smeta["asset_class"],
            "tier": smeta["tier"],
            "in_non_overlapping": int(smeta["in_non_overlapping"]),
            "in_diversified": int(smeta["in_diversified"]),
            "era": era_name,
            "week_num": wk_num,
            "is_holdout": is_hold,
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

        ns: Dict[str, Any] = {"__name__": f"v51_bt_{smeta['strategy_id']}", "__file__": str(rel_p)}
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
        has_ms = any(
            ("MS_" in s["strategy_id"]) or ("MS0" in s["strategy_id"]) or ("build_live_micro_context" in s["code"])
            for s in sym_strats
        )
        chunk_size = 12 if (sym == "XAUUSD" or has_ms) else 20

        eras = _locate_macro_symbol_eras(k_in, sym) if is_macro else _locate_fx_symbol_eras(k_in, sym)
        print(
            f"[{SHARD_ID}] {sym}: strats={len(sym_strats)} macro={is_macro} chunk={chunk_size} "
            f"warmup={warmup_weeks} comm={comm_pips} slip={base_slip}/{effective_stress_slip}",
            flush=True,
        )

        for era_info in eras:
            era_name = str(era_info["era"])
            week_files: Dict[int, Path] = era_info["week_files"]
            holdout_weeks: set[int] = era_info["holdout_weeks"]
            all_weeks = sorted(week_files.keys())

            era_min_ts: Optional[int] = None
            era_max_ts: Optional[int] = None
            hold_min_ts: Optional[int] = None
            hold_max_ts: Optional[int] = None
            target_weeks_seen = 0
            hold_weeks_seen = 0
            total_target_ticks = 0

            chunks = [all_weeks[i : i + chunk_size] for i in range(0, len(all_weeks), chunk_size)]
            for chunk_weeks in chunks:
                ticks, warmup_cnt, week_ranges = _load_chunk_ticks(
                    week_files, all_weeks, chunk_weeks, warmup_weeks, load_ticks, TICK_DTYPE
                )
                if len(ticks) <= 10 or not week_ranges:
                    continue

                total_target_ticks += int(len(ticks) - warmup_cnt)
                for w_lo, w_hi, w_num in week_ranges:
                    target_weeks_seen += 1
                    era_min_ts = w_lo if era_min_ts is None else min(era_min_ts, w_lo)
                    era_max_ts = w_hi if era_max_ts is None else max(era_max_ts, w_hi)
                    if w_num in holdout_weeks:
                        hold_weeks_seen += 1
                        hold_min_ts = w_lo if hold_min_ts is None else min(hold_min_ts, w_lo)
                        hold_max_ts = w_hi if hold_max_ts is None else max(hold_max_ts, w_hi)

                min_entry_ts = int(ticks["timestamp"][warmup_cnt]) if 0 < warmup_cnt < len(ticks) else 0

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
                                tr, ticks, sigs, sl_a, tp_a, inst, smeta, era_name,
                                week_ranges, holdout_weeks, pv, def_min_lot, def_max_lot,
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
                                tr_st, ticks_st, sigs_st, sl_st, tp_st, inst, smeta, era_name,
                                week_ranges, holdout_weeks, pv, def_min_lot, def_max_lot,
                            )
                        )

                del ticks_st
                gc.collect()

            symbol_era_spans.append({
                "symbol": sym,
                "era": era_name,
                "raw_era_name": str(era_info["raw_era_name"]),
                "min_ts_ms": int(era_min_ts or 0),
                "max_ts_ms": int(era_max_ts or 0),
                "holdout_min_ts_ms": int(hold_min_ts or 0),
                "holdout_max_ts_ms": int(hold_max_ts or 0),
                "target_weeks_count": int(target_weeks_seen),
                "holdout_weeks_count": int(hold_weeks_seen),
                "total_ticks": int(total_target_ticks),
            })

    def _sort_key(r: Dict[str, Any]) -> Tuple[int, int, int, str, str]:
        return (
            0 if r["era"] == "era_2015_2019" else 1,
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
        "symbols": sorted(by_symbol.keys()),
        "strategy_count": len(strategies_meta),
        "trades_1x_count": len(trades_1x),
        "trades_stress13x_count": len(trades_stress),
        "symbol_era_spans": symbol_era_spans,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    sum_text = json.dumps(summary, indent=2).replace("$", "")
    p_sum.write_text(sum_text, encoding="utf-8")
    print(
        f"[{SHARD_ID} DONE] 1x={len(trades_1x)} stress13x={len(trades_stress)} elapsed={summary['elapsed_sec']}s",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''


# ---------------------------------------------------------------------------
# Bundle Builder, Validator, Dry-Run, Push, Status & Harvest
# ---------------------------------------------------------------------------
def _shard_slug(user: str, shard_id: str) -> str:
    return f"{user}/trd-v51-bt10y-{shard_id.replace('_', '-')}"


def _shard_title(shard_id: str) -> str:
    return f"TRD V51 BT10Y {shard_id.replace('_', ' ').upper()}"


def build_shard_kernel_bundle(
    shard: Mapping[str, Any],
    iid: int,
    *,
    work_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Builds and validates one Kaggle CPU shard kernel bundle (`script` + `kernel-metadata.json`)."""
    iid_i = int(iid)
    if iid_i not in VALID_ACCOUNT_IIDS:
        raise ValueError(f"Invalid Kaggle account iid={iid_i}")

    shard_id = str(shard["shard_id"])
    symbols = [_assert_safe_symbol(s) for s in shard["symbols"]]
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
    _assert_no_excluded_symbols_in_text(payload_json, f"shard {shard_id} payload")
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
    py_name = f"v51_bt10y_{shard_id}.py"
    _atomic_write_text(kdir / py_name, script_src)

    dataset_sources = _datasets_for_shard(shard_id, symbols, user)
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
    _atomic_write_json(kdir / "kernel-metadata.json", meta)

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
    validate_shard_kernel_bundle(bundle)
    return bundle


def validate_shard_kernel_bundle(bundle: Mapping[str, Any]) -> None:
    """Validates AST, privacy, internet-off, CPU-only, title/slug parity, datasets, and exclusions."""
    meta = dict(bundle["meta"])
    shard_id = str(bundle["shard_id"])
    assert shard_id in SHARD_ORDER, f"Unknown shard_id: {shard_id}"

    py_path = Path(bundle["py_file"])
    code_txt = py_path.read_text(encoding="utf-8")
    ast.parse(code_txt)

    assert meta.get("is_private") is True, "is_private must be True"
    assert meta.get("enable_internet") is False, "enable_internet must be False"
    assert meta.get("enable_gpu") is False, "enable_gpu must be False"
    assert meta.get("enable_tpu") is False, "enable_tpu must be False"
    assert "machine_shape" not in meta, "CPU kernel must not set machine_shape"

    slug_parts = str(meta["id"]).split("/", 1)
    assert len(slug_parts) == 2
    slug_tail = slug_parts[1]
    assert slug_tail == f"trd-v51-bt10y-{shard_id.replace('_', '-')}"
    title_slug = "-".join(str(meta["title"]).lower().split())
    assert title_slug == slug_tail, f"Title/slug mismatch: {title_slug!r} vs {slug_tail!r}"

    user = str(bundle["username"])
    ds = list(meta.get("dataset_sources") or [])
    expected_sync = f"{user}/{CODE_SYNC_SLUG}"
    assert expected_sync in ds, f"Missing {expected_sync} in dataset_sources={ds}"
    if shard_id.startswith("fx_"):
        expected_fx = {f"{MACRO_HUB_USER}/trd-10yr-ticks-shard-{SYMBOL_TO_10YR_SHARD[s]}" for s in bundle["symbols"]}
        assert expected_fx.issubset(set(ds)), f"Missing FX shard datasets {expected_fx} in {ds}"
    else:
        expected_ma = {f"{MACRO_HUB_USER}/trd-10yr-macro-{s.lower()}" for s in bundle["symbols"]}
        assert expected_ma.issubset(set(ds)), f"Missing macro datasets {expected_ma} in {ds}"

    full_blob = (json.dumps(meta) + "\n" + code_txt).lower()
    for ex in EXCLUDED_SYMBOLS:
        assert ex.lower() not in full_blob, f"Excluded symbol {ex} leaked into shard bundle {shard_id}"


def _filter_shards(shards: Sequence[Dict[str, Any]], shards_arg: str = "") -> List[Dict[str, Any]]:
    if not shards_arg or not str(shards_arg).strip():
        return list(shards)
    want = [tok.strip() for tok in str(shards_arg).split(",") if tok.strip()]
    by_id = {s["shard_id"]: s for s in shards}
    unknown = [w for w in want if w not in SHARD_ORDER]
    if unknown:
        raise ValueError(f"Unknown shard IDs: {unknown}; valid: {SHARD_ORDER}")
    return [by_id[w] for w in want if w in by_id]


def dry_run_backtest(
    *,
    accounts: str = DEFAULT_ACCOUNTS_STR,
    shards_filter: str = "",
    work_dir: Optional[Path] = None,
    root_dir: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    ctx = load_v51_fleet_context(root_dir=root_dir)
    shards = _filter_shards(partition_strategies_into_shards(ctx), shards_filter)
    acct_list = parse_accounts(accounts)
    assignments = assign_shards_to_accounts(shards, acct_list)

    bundles: List[Dict[str, Any]] = []
    for sh, iid in assignments:
        b = build_shard_kernel_bundle(sh, iid=iid, work_dir=work_dir)
        bundles.append(b)
        print(
            f"[DRY-RUN OK] K{iid} CPU {b['shard_id']:<13} | strats={b['strategy_count']:2d} | "
            f"syms={','.join(b['symbols'])} | slug={b['slug']} | datasets={len(b['meta']['dataset_sources'])}",
            flush=True,
        )
    return bundles


def _run_kaggle_push(iid: int, kdir: Path) -> Tuple[bool, str]:
    res = run_kaggle_cli(iid, ["kernels", "push", "-p", str(kdir)], check=False, capture_output=True)
    combined = "\n".join(s.strip() for s in (res.stdout, res.stderr) if s and s.strip())
    low = combined.lower()
    ok = (
        (res.returncode == 0)
        and ("kernel push error" not in low)
        and ("error:" not in low)
        and ("not valid dataset sources" not in low)
        and ("could not be added to the kernel" not in low)
    )
    return ok, (combined or (res.stdout or res.stderr or "").strip())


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
            _atomic_write_json(DISPATCH_MANIFEST_PATH, merged)
            return DISPATCH_MANIFEST_PATH
    ordered = sorted(dispatched, key=lambda r: order_map.get(str(r.get("shard_id", "")), 999))
    _atomic_write_json(DISPATCH_MANIFEST_PATH, ordered)
    return DISPATCH_MANIFEST_PATH


def _load_dispatch_manifest(shards_filter: str = "") -> List[Dict[str, Any]]:
    want = {s.strip() for s in shards_filter.split(",") if s.strip()} if shards_filter.strip() else None
    if DISPATCH_MANIFEST_PATH.is_file():
        items = json.loads(DISPATCH_MANIFEST_PATH.read_text(encoding="utf-8"))
    else:
        ctx = load_v51_fleet_context()
        shards = partition_strategies_into_shards(ctx)
        assignments = assign_shards_to_accounts(shards, parse_accounts(DEFAULT_ACCOUNTS_STR))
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


def push_backtest(
    *,
    accounts: str = DEFAULT_ACCOUNTS_STR,
    shards_filter: str = "",
    skip_sync: bool = False,
) -> List[Dict[str, Any]]:
    ctx = load_v51_fleet_context()
    shards = _filter_shards(partition_strategies_into_shards(ctx), shards_filter)
    acct_list = parse_accounts(accounts)
    assignments = assign_shards_to_accounts(shards, acct_list)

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
            b = build_shard_kernel_bundle(sh, iid=iid)
            with acct_locks[iid]:
                ok, out = _run_kaggle_push(iid, Path(b["kdir"]))
            print(f"[PUSH K{iid} CPU {b['shard_id']:<13}] ok={ok} | {out}", flush=True)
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
        print(f"[V5.1 BT10Y DISPATCHED] {len(dispatched)}/{len(assignments)} shards -> {mp_path}", flush=True)
    if errors:
        raise RuntimeError("; ".join(errors))
    return dispatched


def status_backtest(*, shards_filter: str = "") -> Dict[str, str]:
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
            print(f"[STATUS K{iid} CPU {sid:<13}] {slug} -> {msg}", flush=True)
    return states


def merge_harvested_shards(
    raw_shards_dir: Optional[Path] = None,
    out_dir: Optional[Path] = None,
    expected_shards: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """
    Merges shard CSVs (`trades_1x_*.csv`, `trades_stress13x_*.csv`) and summaries
    (`shard_summary_*.json`) into deduplicated sorted master CSVs and era spans JSON,
    enforcing zero `$` characters and zero `usd`/`dollar` keys.
    """
    rdir = raw_shards_dir if raw_shards_dir is not None else RAW_SHARDS_DIR
    odir = out_dir if out_dir is not None else BACKTEST_RESULTS_DIR
    odir.mkdir(parents=True, exist_ok=True)

    summary_files = sorted(rdir.rglob("shard_summary_*.json"))
    all_spans: List[Dict[str, Any]] = []
    shard_meta_list: List[Dict[str, Any]] = []
    for sp in summary_files:
        txt = sp.read_text(encoding="utf-8")
        _assert_zero_dollars_text(txt, str(sp))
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
                    sym = _assert_safe_symbol(str(row.get("symbol", "")))
                    sid = str(row["strategy_id"]).strip()
                    _assert_no_excluded_symbols_in_text(sid, str(cp))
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
                0 if r["era"] == "era_2015_2019" else 1,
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
        _assert_zero_dollars_text(tmp_p.read_text(encoding="utf-8"), str(dst_path))
        os.replace(tmp_p, dst_path)
        return len(ordered)

    n_1x = _merge_csv_glob("trades_1x_*.csv", odir / MASTER_TRADES_1X_PATH.name)
    n_st = _merge_csv_glob("trades_stress13x_*.csv", odir / MASTER_TRADES_STRESS_PATH.name)

    all_spans.sort(key=lambda r: (str(r.get("symbol", "")), str(r.get("era", ""))))
    era_spans_global: Dict[str, Dict[str, Any]] = {}
    for era_key in ("era_2015_2019", "era_2021_2026"):
        sub = [r for r in all_spans if r.get("era") == era_key and int(r.get("max_ts_ms", 0)) > int(r.get("min_ts_ms", 0))]
        if sub:
            e_min = min(int(r["min_ts_ms"]) for r in sub)
            e_max = max(int(r["max_ts_ms"]) for r in sub)
            h_sub = [r for r in sub if int(r.get("holdout_max_ts_ms", 0)) > int(r.get("holdout_min_ts_ms", 0))]
            h_min = min(int(r["holdout_min_ts_ms"]) for r in h_sub) if h_sub else 0
            h_max = max(int(r["holdout_max_ts_ms"]) for r in h_sub) if h_sub else 0
            era_spans_global[era_key] = {
                "min_ts_ms": e_min,
                "max_ts_ms": e_max,
                "span_ms": max(0, e_max - e_min),
                "holdout_min_ts_ms": h_min,
                "holdout_max_ts_ms": h_max,
                "holdout_span_ms": max(0, h_max - h_min),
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
    _atomic_write_json(odir / MASTER_ERA_SPANS_PATH.name, spans_payload, check_zero_dollar=True)
    return spans_payload


def harvest_backtest(*, shards_filter: str = "") -> Dict[str, Any]:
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
            print(f"[HARVEST OK]   K{it['iid']} {sid:<13} -> {sum_p}", flush=True)
        else:
            print(f"[HARVEST MISS] K{it['iid']} {sid:<13} rc={rc} | {msg}", flush=True)

    merged = merge_harvested_shards(
        raw_shards_dir=RAW_SHARDS_DIR,
        out_dir=BACKTEST_RESULTS_DIR,
        expected_shards=[str(it["shard_id"]) for it in items],
    )
    print(
        f"[HARVEST MERGED] shards={len(merged['shards_harvested'])}/{len(items)} | "
        f"trades_1x={merged['merged_trades_1x']} | trades_stress13x={merged['merged_trades_stress13x']}",
        flush=True,
    )
    return merged


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="v5.1 Full 10.73-Year Multi-Asset Backtest Dispatcher & Harvester (8 CPU Shards across K1..K6)."
    )
    parser.add_argument("--dry-run", action="store_true", help="Build and validate all shard bundles without pushing.")
    parser.add_argument("--push", action="store_true", help="Sync code and push active shard kernels across Kaggle accounts.")
    parser.add_argument("--skip-sync", action="store_true", help="Skip sync_all_accounts before --push.")
    parser.add_argument("--status", action="store_true", help="Check live Kaggle kernel status.")
    parser.add_argument("--harvest", action="store_true", help="Download completed shard outputs and merge master CSVs/JSON.")
    parser.add_argument("--accounts", default=DEFAULT_ACCOUNTS_STR, help="Comma-separated Kaggle iids (default: 2,6,1,3,4,5).")
    parser.add_argument("--shards", default="", help="Optional comma-separated shard IDs to filter.")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.dry_run:
        dry_run_backtest(accounts=args.accounts, shards_filter=args.shards)
        return 0
    if args.push:
        push_backtest(accounts=args.accounts, shards_filter=args.shards, skip_sync=bool(args.skip_sync))
    if args.status:
        status_backtest(shards_filter=args.shards)
    if args.harvest:
        harvest_backtest(shards_filter=args.shards)
    if not (args.dry_run or args.push or args.status or args.harvest):
        status_backtest(shards_filter=args.shards)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
