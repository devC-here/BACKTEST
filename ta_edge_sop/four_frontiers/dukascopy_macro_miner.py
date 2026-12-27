#!/usr/bin/env python3
"""
Dukascopy Macro & Equity Dual-Era Miner (`ta_edge_sop/four_frontiers/dukascopy_macro_miner.py`)
===============================================================================================
Mines Dukascopy macro & equity tick datasets (`trd-10yr-macro-{sym}`) using
`split_10yr_100_100.json` and `tick_engine.core.dataloader.load_ticks`.

Supports:
  - Dynamic two-era `split_10yr_100_100.json` layouts (`era_2015_2019`+`era_2021_2026`,
    `era_2013_2019`+`era_2021_2024`, `era_2017_2019`+`era_2021_2026`, etc.), splitting
    Era 1 `discovery_files` into `Seg 0/1` and Era 2 `discovery_files` into `Seg 2/3`
    while keeping `holdout_files` strictly blind and isolated across eras.
  - `--mode macro28`: 28 macro/TA families (`18` base + `CM_01..CM_10`) + `2X/3X` `TR`/`NT`
    composites + Gate-0 truncation verification + raw-tick Holdout with `1.30x` stress.
  - `--mode micro12`: 12 microstructure families (`MS_01..MS_12`) + Pure `MS` & Hybrid
    `MS x Classic` `2X/3X` `TR`/`NT` composites + Gate-0 truncation verification +
    raw-tick Holdout with `1.30x` stress.
"""
from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
from concurrent.futures import ProcessPoolExecutor
import gc
import itertools
import json
import multiprocessing as mp
from pathlib import Path
import re
import sys
import time
import traceback
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from tick_engine.core.causal_bars import build_causal_time_bars  # noqa: E402
from tick_engine.core.dataloader import load_ticks  # noqa: E402
from tick_engine.core.engine import TICK_DTYPE, run_matching_loop  # noqa: E402
from ta_edge_sop.intraday_families_10yr import (  # noqa: E402
    build_family_grid,
    compute_family_signals,
    precompute_family_indicators,
)
from ta_edge_sop.ta_core import (  # noqa: E402
    CERTIFIED_TIERS,
    compute_account_metrics,
    grade_dual_era_viability,
)
import ta_edge_sop.four_frontiers.plan3_multiasset_miner as p3  # noqa: E402
from ta_edge_sop.four_frontiers.plan3_multiasset_miner import (  # noqa: E402
    ASSET_SPECS,
    EXCLUDED_ASSETS,
    PLAN3_ALL_FAMILIES as ALL_FAMILIES,
    PLAN3_FAMILY_NAMES,
    _build_multiasset_segment_context,
    _detect_accelerator,
    _sym_overlap_pct,
    _tensor_prescreen_multiasset,
    _widen_spread,
    build_multiasset_family_grid,
    compute_multiasset_composite_m15_signals,
    compute_multiasset_signals,
    evaluate_multiasset_candidate,
    precompute_multiasset_indicators,
    register_multiasset_specs,
    render_multiasset_composite_strategy,
    render_multiasset_standalone_strategy,
    run_multiasset_composite_search,
    verify_rendered_multiasset_strategy,
)
from ta_edge_sop.four_frontiers.plan2_tick_microstructure import (  # noqa: E402
    CLASSIC_HYBRID_FAMILIES as HYBRID_CLASSIC_FAMILIES,
    MICRO_ALL_COLS,
    MS_ALL_FAMILIES,
    MS_FAMILIES,
    MS_FAMILY_NAMES,
    _attach_micro_ratios,
    _build_micro_segment_context,
    _comp_pool_rank_key,
    _is_pos_both_eras,
    _prescreen_classic_indices,
    _select_orthogonal_comp_pool,
    build_causal_micro_bars,
    build_ms_family_grid,
    build_ms_m15_component_arrays,
    compute_ms_composite_m15_signals,
    compute_ms_signals,
    precompute_ms_indicators,
    render_ms_strategy,
)

# Alias for Hybrid MS x Classic composite signal computation (reusing Plan 2 kernel)
compute_hybrid_composite_m15_signals = compute_ms_composite_m15_signals

WARMUP_PREV_WEEKS: int = 4
DEFAULT_TIMEFRAMES: Tuple[int, ...] = (60, 120, 180, 240)
_WEEK_RE = re.compile(r"week_(\d+)", re.IGNORECASE)


# ==============================================================================
# 1. Local Spec Fallback (`MACRO_MINER_SPECS`) & Runtime Registration
# ==============================================================================
def _stock_spec(symbol: str, max_spread: float = 15.0) -> Dict[str, Any]:
    return {
        "symbol": symbol,
        "asset_class": "STOCKS",
        "datasets": [f"trd-10yr-macro-{symbol.lower()}"],
        "pip_size": 0.01,
        "pip_val_usd": 1.0,
        "max_spread": float(max_spread),
        "base_slip": 1.00,
        "stress_slip": 2.00,
        "comm_usd": 1.0,
        "target_risk_usd": 75.0,
        "min_lot": 0.01,
        "max_lot": 2.00,
        "max_sl_pips": 2500.0,
        "spread_floor_pips": 1.00,
    }


MACRO_MINER_SPECS: Dict[str, Dict[str, Any]] = {
    "AAPL": _stock_spec("AAPL", max_spread=15.0),
    "MSFT": _stock_spec("MSFT", max_spread=22.0),
    "NVDA": _stock_spec("NVDA", max_spread=30.0),
    "TSLA": _stock_spec("TSLA", max_spread=55.0),
    "NGASUSD": {
        "symbol": "NGASUSD",
        "asset_class": "ENERGY",
        "datasets": ["trd-10yr-macro-ngasusd"],
        "pip_size": 0.001,
        "pip_val_usd": 10.0,
        "max_spread": 16.0,
        "base_slip": 0.50,
        "stress_slip": 1.00,
        "comm_usd": 4.0,
        "target_risk_usd": 75.0,
        "min_lot": 0.01,
        "max_lot": 2.00,
        "max_sl_pips": 1000.0,
        "spread_floor_pips": 1.00,
    },
    "DJI30": {
        "symbol": "DJI30",
        "asset_class": "INDICES",
        "datasets": ["trd-10yr-macro-dji30"],
        "pip_size": 1.0,
        "pip_val_usd": 1.0,
        "max_spread": 15.0,
        "base_slip": 1.00,
        "stress_slip": 2.00,
        "comm_usd": 1.0,
        "target_risk_usd": 75.0,
        "min_lot": 0.01,
        "max_lot": 2.00,
        "max_sl_pips": 2500.0,
        "spread_floor_pips": 1.00,
    },
    "GER40": {
        "symbol": "GER40",
        "asset_class": "INDICES",
        "datasets": ["trd-10yr-macro-ger40"],
        "pip_size": 0.10,
        "pip_val_usd": 1.10,
        "max_spread": 50.0,
        "base_slip": 0.80,
        "stress_slip": 1.50,
        "comm_usd": 4.0,
        "target_risk_usd": 75.0,
        "min_lot": 0.01,
        "max_lot": 2.00,
        "max_sl_pips": 4000.0,
        "spread_floor_pips": 1.50,
    },
    "STX50": {
        "symbol": "STX50",
        "asset_class": "INDICES",
        "datasets": ["trd-10yr-macro-stx50"],
        "pip_size": 0.10,
        "pip_val_usd": 1.10,
        "max_spread": 45.0,
        "base_slip": 0.80,
        "stress_slip": 1.50,
        "comm_usd": 4.0,
        "target_risk_usd": 75.0,
        "min_lot": 0.01,
        "max_lot": 2.00,
        "max_sl_pips": 3000.0,
        "spread_floor_pips": 1.50,
    },
    "JP225": {
        "symbol": "JP225",
        "asset_class": "INDICES",
        "datasets": ["trd-10yr-macro-jp225"],
        "pip_size": 1.0,
        "pip_val_usd": 0.70,
        "max_spread": 25.0,
        "base_slip": 1.00,
        "stress_slip": 2.00,
        "comm_usd": 4.0,
        "target_risk_usd": 75.0,
        "min_lot": 0.01,
        "max_lot": 2.00,
        "max_sl_pips": 3500.0,
        "spread_floor_pips": 2.00,
    },
}


def register_macro_miner_specs() -> Dict[str, Dict[str, Any]]:
    """
    Injects `MACRO_MINER_SPECS` (Stocks + NGASUSD) into `plan3_multiasset_miner.ASSET_SPECS`
    when absent, then calls `register_multiasset_specs()`.
    """
    for sym, spec in MACRO_MINER_SPECS.items():
        if sym in EXCLUDED_ASSETS:
            raise AssertionError(f"Excluded symbol cannot be registered: {sym}")
        if sym not in ASSET_SPECS:
            ASSET_SPECS[sym] = dict(spec)
    return register_multiasset_specs()


def get_macro_asset_spec(symbol: str) -> Dict[str, Any]:
    sym = str(symbol).strip().upper()
    if sym in EXCLUDED_ASSETS:
        raise ValueError(f"Symbol {sym!r} is permanently excluded.")
    register_macro_miner_specs()
    return p3.get_asset_spec(sym)


register_macro_miner_specs()


# ==============================================================================
# 2. Dynamic `split_10yr_100_100.json` Manifest Loader & Isolation Checks
# ==============================================================================
def _extract_week_num(rel_path: str) -> int:
    m = _WEEK_RE.search(Path(rel_path).name)
    if not m:
        raise ValueError(f"Cannot extract week number from {rel_path!r}")
    return int(m.group(1))


def find_split_manifest(symbol: str, input_root: Path) -> Path:
    """Locates `split_10yr_100_100.json` for `symbol` under `input_root`."""
    sym = symbol.strip().upper()
    root = Path(input_root)
    direct_candidates = [
        root / "split_10yr_100_100.json",
        root / sym / "split_10yr_100_100.json",
        root / sym.lower() / "split_10yr_100_100.json",
        root / f"trd-10yr-macro-{sym.lower()}" / "split_10yr_100_100.json",
        root / f"trd-10yr-macro-{sym.lower()}" / sym / "split_10yr_100_100.json",
    ]
    for cand in direct_candidates:
        if cand.is_file():
            try:
                data = json.loads(cand.read_text(encoding="utf-8"))
                if str(data.get("symbol", "")).upper() == sym:
                    return cand
            except Exception:
                pass

    for cand in sorted(root.rglob("split_10yr_100_100.json")):
        try:
            data = json.loads(cand.read_text(encoding="utf-8"))
            if str(data.get("symbol", "")).upper() == sym:
                return cand
        except Exception:
            continue
    raise FileNotFoundError(f"No split_10yr_100_100.json found for {sym} under {root}")


def _synthesise_split_from_audit_or_dirs(sym: str, input_root: Path) -> Tuple[Path, Dict[str, Any]]:
    """
    Fallback for Kaggle datasets that publish `audit_<SYM>.json` + `era_*` parquet folders
    without `split_10yr_100_100.json`. Builds the identical deterministic centered 100/100 split.
    """
    base_dir: Optional[Path] = None
    audit_name = f"audit_{sym}.json"
    direct_audit_cands = [
        input_root / audit_name,
        input_root / sym / audit_name,
        input_root / sym.lower() / audit_name,
        input_root / f"trd-10yr-macro-{sym.lower()}" / audit_name,
        input_root / f"trd-10yr-macro-{sym.lower()}" / sym / audit_name,
    ]
    for cand in direct_audit_cands:
        if cand.is_file():
            base_dir = cand.parent
            break
    if base_dir is None:
        for cand in sorted(input_root.rglob(audit_name)):
            base_dir = cand.parent
            break
    if base_dir is None:
        for cand_dir in [
            input_root / f"trd-10yr-macro-{sym.lower()}",
            input_root / sym,
            input_root,
        ]:
            if cand_dir.is_dir() and len(list(cand_dir.glob("era_*"))) >= 2:
                base_dir = cand_dir
                break
    if base_dir is None:
        raise FileNotFoundError(f"Neither split_10yr_100_100.json nor {audit_name}/era_* found for {sym} under {input_root}")

    era_dirs = sorted(
        [d for d in base_dir.glob("era_*") if d.is_dir() and any(d.glob("week_*.parquet"))],
        key=lambda p: p.name,
    )
    if len(era_dirs) != 2:
        raise ValueError(f"Expected 2 era_* folders in {base_dir}, found {[d.name for d in era_dirs]}")

    raw: Dict[str, Any] = {"symbol": sym, "schema": "synthesised_centered_100_100", "no_2020_stitch": True}
    for ed in era_dirs:
        files = sorted(p.name for p in ed.glob("week_*.parquet"))
        n_tot = len(files)
        n_hold = min(100, max(10, int(round(n_tot * 0.36))))
        start_idx = max(0, (n_tot - n_hold) // 2)
        end_idx = min(n_tot, start_idx + n_hold)
        hold_files = [f"{ed.name}/{fn}" for fn in files[start_idx:end_idx]]
        disc_files = [f"{ed.name}/{fn}" for i, fn in enumerate(files) if not (start_idx <= i < end_idx)]
        hold_weeks = [_extract_week_num(fn) for fn in hold_files]
        raw[ed.name] = {
            "date_range": [ed.name],
            "holdout_weeks": hold_weeks,
            "holdout_files": hold_files,
            "discovery_files": disc_files,
        }
    return base_dir, raw


def _split_era_discovery_files(
    disc_files: Sequence[str],
    hold_weeks: Sequence[int],
) -> Tuple[List[str], List[str]]:
    """Splits an era's chronological `discovery_files` into two isolated segments."""
    files = list(disc_files)
    if len(files) < 2:
        raise ValueError(f"Era requires >= 2 discovery files, got {len(files)}")
    if hold_weeks:
        min_h = min(int(w) for w in hold_weeks)
        max_h = max(int(w) for w in hold_weeks)
        pre = [f for f in files if _extract_week_num(f) < min_h]
        post = [f for f in files if _extract_week_num(f) > max_h]
        if pre and post:
            return pre, post
    mid = len(files) // 2
    return files[:mid], files[mid:]


def load_dual_era_split(symbol: str, input_root: Path) -> Dict[str, Any]:
    """
    Dynamically reads `split_10yr_100_100.json` for any two-era layout,
    splitting Era 1 `discovery_files` into `Seg 0/1` and Era 2 `discovery_files`
    into `Seg 2/3` while keeping `holdout_files` strictly isolated per era.
    """
    sym = symbol.strip().upper()
    try:
        manifest_path = find_split_manifest(sym, input_root)
        base_dir = manifest_path.parent
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        base_dir, raw = _synthesise_split_from_audit_or_dirs(sym, input_root)
        manifest_path = base_dir / f"audit_{sym}.json"

    era_items = [
        (k, v)
        for k, v in raw.items()
        if k.startswith("era_") and isinstance(v, dict)
    ]
    era_items.sort(key=lambda kv: (str((kv[1].get("date_range") or [""])[0]), kv[0]))
    if len(era_items) != 2:
        raise ValueError(
            f"Expected exactly 2 'era_*' blocks in {manifest_path}, found {[k for k, _ in era_items]}"
        )

    eras_out: List[Dict[str, Any]] = []
    seg_files: Dict[int, List[Path]] = {}
    seg_weeks: Dict[int, List[int]] = {}
    holdout_all_set: set[Path] = set()

    for era_idx, (era_key, era_dict) in enumerate(era_items):
        disc_rel = list(era_dict.get("discovery_files", []))
        hold_rel = list(era_dict.get("holdout_files", []))
        if not disc_rel or not hold_rel:
            raise ValueError(f"Era {era_key} missing discovery_files or holdout_files in {manifest_path}")
        if not set(disc_rel).isdisjoint(set(hold_rel)):
            raise AssertionError(f"Holdout leakage in manifest {manifest_path} for {era_key}!")

        hold_wks = [int(w) for w in era_dict.get("holdout_weeks", [_extract_week_num(f) for f in hold_rel])]
        part_a_rel, part_b_rel = _split_era_discovery_files(disc_rel, hold_wks)
        s0_id = era_idx * 2
        s1_id = era_idx * 2 + 1

        seg_files[s0_id] = [base_dir / p for p in part_a_rel]
        seg_files[s1_id] = [base_dir / p for p in part_b_rel]
        seg_weeks[s0_id] = [_extract_week_num(p) + era_idx * 1000 for p in part_a_rel]
        seg_weeks[s1_id] = [_extract_week_num(p) + era_idx * 1000 for p in part_b_rel]

        hold_paths = [base_dir / p for p in hold_rel]
        holdout_all_set.update(p.resolve() for p in hold_paths)
        eras_out.append(
            {
                "era_id": era_idx,
                "era_key": era_key,
                "era_dir": base_dir / era_key,
                "date_range": era_dict.get("date_range", []),
                "holdout_weeks": hold_wks,
                "holdout_files": hold_paths,
                "discovery_count": len(disc_rel),
            }
        )

    for sid, paths in seg_files.items():
        for p in paths:
            if p.resolve() in holdout_all_set:
                raise AssertionError(f"Discovery file {p} collides with Holdout set!")
            if not p.is_file():
                raise FileNotFoundError(f"Missing discovery parquet: {p}")

    return {
        "symbol": sym,
        "manifest_path": manifest_path,
        "base_dir": base_dir,
        "eras": eras_out,
        "seg_files": seg_files,
        "seg_weeks": seg_weeks,
        "holdout_resolved": holdout_all_set,
    }


# ==============================================================================
# 3. Causal Discovery M15 Builders (Macro28 OHLC & Micro12 Microstructure)
# ==============================================================================
def _build_disc_m15_file_task(
    args: Tuple[str, int, int, int, float, str]
) -> Optional[pd.DataFrame]:
    path_str, seg_id, era_id, week_num, pip_size, mode = args
    ticks = load_ticks(path_str, mmap=True)
    if len(ticks) == 0:
        return None
    if mode == "micro12":
        bars = build_causal_micro_bars(ticks, timeframe_min=15, pip_size=float(pip_size))
    else:
        bars = build_causal_time_bars(ticks, timeframe_min=15, pip_size=float(pip_size))
    if bars.empty:
        return None
    bars["seg_id"] = np.int8(seg_id)
    bars["era_id"] = np.int8(era_id)
    bars["week_num"] = np.int32(week_num)
    return bars


def build_discovery_m15_cache(
    split_info: Dict[str, Any],
    pip_size: float,
    mode: str,
    cache_pq: Path,
    workers: int = 2,
) -> Path:
    """
    Builds or reuses Discovery-only M15 parquet (`Seg 0..3`), strictly excluding
    all Holdout files. When `mode == "macro28"` and `<SYM>_disc_m15.parquet` is
    already present in `split_info["base_dir"]`, validates zero Holdout overlap
    via the `week_num` column and returns it directly.
    """
    mode_norm = str(mode).strip().lower()
    sym = str(split_info["symbol"]).strip().upper()
    if mode_norm == "macro28":
        prebuilt = Path(split_info["base_dir"]) / f"{sym}_disc_m15.parquet"
        if prebuilt.is_file():
            wk_df = pd.read_parquet(prebuilt, columns=["week_num"])
            if wk_df.empty:
                raise AssertionError(f"Empty prebuilt Discovery M15 parquet: {prebuilt}")
            hold_wk_nums = {
                int(era["era_id"]) * 1000 + int(w)
                for era in split_info["eras"]
                for w in era["holdout_weeks"]
            }
            if hold_wk_nums and bool(wk_df["week_num"].astype(np.int64).isin(hold_wk_nums).any()):
                raise AssertionError(
                    f"Holdout week overlap detected in prebuilt Discovery M15 parquet: {prebuilt}"
                )
            schema_cols: set[str] = set()
            try:
                import pyarrow.parquet as pq
                schema_cols = set(pq.read_schema(prebuilt).names)
            except ImportError:
                pass
            if "seg_id" in schema_cols:
                seg_df = pd.read_parquet(prebuilt, columns=["seg_id"])
                n_segs = int(seg_df["seg_id"].nunique())
                if n_segs != 4:
                    raise AssertionError(f"Expected 4 Discovery segments in {prebuilt}, got {n_segs}")
            print(
                f"[CACHE FAST-PATH {sym} {mode_norm}] using prebuilt {prebuilt} (rows={len(wk_df):,})",
                flush=True,
            )
            return prebuilt

    if cache_pq.is_file():
        return cache_pq

    hold_set = split_info["holdout_resolved"]
    tasks: List[Tuple[str, int, int, int, float, str]] = []
    for seg_id in (0, 1, 2, 3):
        era_id = 0 if seg_id < 2 else 1
        for p, wk in zip(split_info["seg_files"][seg_id], split_info["seg_weeks"][seg_id]):
            if p.resolve() in hold_set:
                raise AssertionError(f"Holdout leakage blocked in Discovery builder: {p}")
            tasks.append((str(p), seg_id, era_id, int(wk), float(pip_size), mode))

    parts: List[pd.DataFrame] = []
    n_workers = min(max(1, int(workers)), 4)
    if n_workers <= 1:
        for t in tasks:
            df = _build_disc_m15_file_task(t)
            if df is not None and not df.empty:
                parts.append(df)
    else:
        with ProcessPoolExecutor(
            max_workers=n_workers,
            mp_context=mp.get_context("spawn"),
        ) as pool:
            for df in pool.map(_build_disc_m15_file_task, tasks, chunksize=8):
                if df is not None and not df.empty:
                    parts.append(df)

    if not parts:
        raise RuntimeError(f"No Discovery M15 bars built for {split_info['symbol']} ({mode})")

    full = pd.concat(parts).sort_index()
    cache_pq.parent.mkdir(parents=True, exist_ok=True)
    tmp_pq = cache_pq.with_suffix(".parquet.tmp")
    full.to_parquet(tmp_pq, compression="zstd")
    tmp_pq.replace(cache_pq)
    return cache_pq


def load_macro_tf_segments(
    symbol: str,
    disc_pq: Path,
    split_info: Dict[str, Any],
    tf_min: int,
    mode: str,
) -> List[Dict[str, Any]]:
    """
    Loads Discovery M15 parquet, splits strictly into `Seg 0..3` BEFORE resampling
    or computing any indicators, and returns segment contexts for `tf_min`.
    """
    sym = get_macro_asset_spec(symbol)["symbol"]
    df = pd.read_parquet(disc_pq)
    segments: List[Dict[str, Any]] = []
    for seg_id in (0, 1, 2, 3):
        era_id = 0 if seg_id < 2 else 1
        sub = df[df["seg_id"] == seg_id]
        if sub.empty:
            continue
        seg_yrs = max(float(len(split_info["seg_files"][seg_id])) / 52.0, 0.05)
        if mode == "micro12":
            ctx = _build_micro_segment_context(sub, sym, tf_min=int(tf_min), seg_id=seg_id)
            ctx["era_id"] = int(era_id)
            ctx["years"] = float(seg_yrs)
        else:
            ctx = _build_multiasset_segment_context(
                sub, sym, tf_min=int(tf_min), seg_id=seg_id, era_id=era_id, seg_years=seg_yrs, base_tf=15
            )
        segments.append(ctx)
    if len(segments) != 4:
        raise RuntimeError(f"Expected 4 Discovery segments for {sym} M{tf_min}, got {len(segments)}")
    return segments


# ==============================================================================
# 4. Strategy Rendering & Gate-0 Truncation Verification
# ==============================================================================
def _inject_macro_spec_registration(code_str: str) -> str:
    """Ensures standalone rendered `.py` files register `MACRO_MINER_SPECS` on import."""
    hook = (
        "from ta_edge_sop.four_frontiers.dukascopy_macro_miner import register_macro_miner_specs\n"
        "register_macro_miner_specs()\n"
    )
    if "register_macro_miner_specs()" in code_str:
        return code_str
    marker = "from __future__ import annotations\n"
    if marker in code_str:
        return code_str.replace(marker, marker + "\n" + hook, 1)
    return hook + code_str


def render_macro_miner_strategy(cand: Dict[str, Any], mode: str) -> str:
    if mode == "micro12":
        code_str = render_ms_strategy(cand)
    elif "components" in cand:
        code_str = render_multiasset_composite_strategy(cand)
    else:
        code_str = render_multiasset_standalone_strategy(cand)
    return _inject_macro_spec_registration(code_str)


def verify_macro_miner_strategy(code_str: str, symbol: str) -> Dict[str, Any]:
    register_macro_miner_specs()
    return verify_rendered_multiasset_strategy(code_str, symbol)


# ==============================================================================
# 5. Blind Raw-Tick Holdout Evaluator (Isolated Era 0 & Era 1, 1.0x & 1.30x)
# ==============================================================================
def _resolve_week_parquet(era_dir: Path, week: int) -> Optional[Path]:
    for fmt in (f"week_{int(week):03d}.parquet", f"week_{int(week):02d}.parquet"):
        p = era_dir / fmt
        if p.is_file():
            return p
    return None


def _load_era_holdout_chunk_with_warmup(
    era_dir: Path,
    chunk_weeks: List[int],
) -> Tuple[np.ndarray, int]:
    if not chunk_weeks:
        return np.empty(0, dtype=TICK_DTYPE), 0
    first_w = int(chunk_weeks[0])
    parts: List[np.ndarray] = []
    warmup_cnt = 0
    for w in range(max(1, first_w - WARMUP_PREV_WEEKS), first_w):
        wp = _resolve_week_parquet(era_dir, w)
        if wp is not None:
            arr = load_ticks(wp, mmap=True)
            if len(arr) > 0:
                parts.append(arr)
                warmup_cnt += len(arr)
    target_cnt = 0
    for w in chunk_weeks:
        tp = _resolve_week_parquet(era_dir, int(w))
        if tp is not None:
            arr = load_ticks(tp, mmap=True)
            if len(arr) > 0:
                parts.append(arr)
                target_cnt += len(arr)
    if target_cnt == 0 or not parts:
        return np.empty(0, dtype=TICK_DTYPE), 0
    if len(parts) == 1:
        return parts[0], warmup_cnt
    return np.concatenate(parts), warmup_cnt


def _eval_holdout_chunk_task(
    args: Tuple[str, List[int], str, float, float, float, float, List[Tuple[str, str]]]
) -> Dict[str, Any]:
    era_dir_str, chunk_weeks, symbol, pip_size, comm_pips, base_slip, stress_slip, strat_codes = args
    register_macro_miner_specs()
    era_dir = Path(era_dir_str)
    ticks, w_cnt = _load_era_holdout_chunk_with_warmup(era_dir, chunk_weeks)
    if len(ticks) <= 500 or len(ticks) <= w_cnt:
        return {"chunk": chunk_weeks[0], "results": {}}

    min_entry_ts = int(ticks["timestamp"][w_cnt]) if 0 < w_cnt < len(ticks) else 0
    spec = get_macro_asset_spec(symbol)
    t_risk = float(spec["target_risk_usd"])
    min_lot = float(spec["min_lot"])
    max_lot = float(spec["max_lot"])

    chunk_res: Dict[str, Any] = {}
    base_out: Dict[str, Tuple[List[float], List[float], List[int], List[int]]] = {}
    for cid, code_str in strat_codes:
        ns: Dict[str, Any] = {"__name__": f"dm_holdout_{cid}", "__file__": str(ROOT_DIR / "v5.0" / f"{cid}.py")}
        exec(compile(code_str, f"<{cid}>", "exec"), ns)
        inst = ns["Strategy"](symbol=symbol, asset=symbol, pip_size=pip_size)

        sigs, sl_a, tp_a = inst.generate_signals(ticks)
        if np.any(sigs != 0):
            tr = run_matching_loop(
                ticks=ticks,
                signals=sigs,
                pip_size=pip_size,
                sl_pips=sl_a,
                tp_pips=tp_a,
                use_slippage=True,
                close_at_end=True,
                commission_pips=comm_pips,
                entry_slippage_pips=base_slip,
                min_entry_timestamp=min_entry_ts,
                enforce_subsequent_tick=True,
            )
            p_base = tr["pips"].astype(np.float64).tolist() if len(tr) > 0 else []
            ts_base = tr["entry_time"].astype(np.int64).tolist() if len(tr) > 0 else []
            ex_base = tr["exit_time"].astype(np.int64).tolist() if len(tr) > 0 else []
            if len(tr) > 0:
                sig_mask = (sigs == 1) | (sigs == -1)
                sl_by_ts = dict(zip(ticks["timestamp"][sig_mask].tolist(), sl_a[sig_mask].tolist()))
                sl_base = [float(sl_by_ts.get(int(st), 30.0)) for st in tr["signal_time"]]
            else:
                sl_base = []
        else:
            p_base, ts_base, ex_base, sl_base = [], [], [], []
        base_out[cid] = (p_base, sl_base, ts_base, ex_base)

    # Build widened-spread ticks only after base pass, then free raw ticks to halve peak RAM.
    ticks_st = _widen_spread(ticks, 1.30)
    del ticks
    gc.collect()

    for cid, code_str in strat_codes:
        ns_st: Dict[str, Any] = {"__name__": f"dm_holdout_st_{cid}", "__file__": str(ROOT_DIR / "v5.0" / f"{cid}.py")}
        exec(compile(code_str, f"<{cid}>", "exec"), ns_st)
        inst = ns_st["Strategy"](symbol=symbol, asset=symbol, pip_size=pip_size)

        orig_ms = float(getattr(inst, "max_spread", spec["max_spread"]))
        inst.max_spread = orig_ms * 1.35
        try:
            sigs_st, sl_st, tp_st = inst.generate_signals(ticks_st)
        finally:
            inst.max_spread = orig_ms
        if np.any(sigs_st != 0):
            tr_st = run_matching_loop(
                ticks=ticks_st,
                signals=sigs_st,
                pip_size=pip_size,
                sl_pips=sl_st,
                tp_pips=tp_st,
                use_slippage=True,
                close_at_end=True,
                commission_pips=comm_pips,
                entry_slippage_pips=stress_slip,
                min_entry_timestamp=min_entry_ts,
                enforce_subsequent_tick=True,
            )
            p_st = tr_st["pips"].astype(np.float64).tolist() if len(tr_st) > 0 else []
            ex_st = tr_st["exit_time"].astype(np.int64).tolist() if len(tr_st) > 0 else []
            if len(tr_st) > 0:
                sig_mask_st = (sigs_st == 1) | (sigs_st == -1)
                sl_by_ts_st = dict(zip(ticks_st["timestamp"][sig_mask_st].tolist(), sl_st[sig_mask_st].tolist()))
                sl_s_list = [float(sl_by_ts_st.get(int(st), 30.0)) for st in tr_st["signal_time"]]
            else:
                sl_s_list = []
        else:
            p_st, ex_st, sl_s_list = [], [], []

        p_base, sl_base, ts_base, ex_base = base_out[cid]
        chunk_res[cid] = {
            "p_base": p_base,
            "sl_base": sl_base,
            "ts_base": ts_base,
            "ex_base": ex_base,
            "p_st": p_st,
            "sl_st": sl_s_list,
            "ex_st": ex_st,
            "t_risk": t_risk,
            "min_lot": min_lot,
            "max_lot": max_lot,
        }
    del ticks_st
    gc.collect()
    return {"chunk": chunk_weeks[0], "results": chunk_res}


def _run_era_holdout_span(
    symbol: str,
    era_info: Dict[str, Any],
    finalists: List[Dict[str, Any]],
    era_key: str,
    workers: int = 2,
) -> None:
    register_macro_miner_specs()
    spec = get_macro_asset_spec(symbol)
    sym = str(spec["symbol"]).upper()
    ps = float(spec["pip_size"])
    pip_val = float(spec["pip_val_usd"])
    t_risk = float(spec["target_risk_usd"])
    min_lot = float(spec["min_lot"])
    max_lot = float(spec["max_lot"])
    comm_p = round(float(spec.get("comm_usd", 4.0)) / max(pip_val, 1e-9), 4)
    base_slip = float(spec.get("base_slip", 0.5))
    stress_slip = float(spec.get("stress_slip", 1.0))

    weeks = sorted(int(w) for w in era_info["holdout_weeks"])
    chunks = [weeks[i : i + 10] for i in range(0, len(weeks), 10)]
    strat_codes = [(f["candidate_id"], f["code_str"]) for f in finalists]
    tasks = [
        (str(era_info["era_dir"]), ch, sym, ps, comm_p, base_slip, stress_slip, strat_codes)
        for ch in chunks
    ]

    agg: Dict[str, Dict[str, List[Any]]] = {
        f["candidate_id"]: {"p_base": [], "sl_base": [], "ts_base": [], "ex_base": [], "p_st": [], "sl_st": [], "ex_st": []}
        for f in finalists
    }
    n_workers = min(max(1, int(workers)), len(tasks), 4)
    if n_workers <= 1:
        outs = [_eval_holdout_chunk_task(t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=mp.get_context("spawn")) as pool:
            outs = list(pool.map(_eval_holdout_chunk_task, tasks))

    for o in outs:
        for cid, d in o["results"].items():
            for k in agg[cid]:
                agg[cid][k].extend(d[k])

    era_yrs = max(float(len(weeks)) / 52.0, 0.25)
    for f in finalists:
        cid = f["candidate_id"]
        p_arr = np.asarray(agg[cid]["p_base"], dtype=np.float64)
        sl_arr = np.asarray(agg[cid]["sl_base"], dtype=np.float64)
        st_arr = np.asarray(agg[cid]["p_st"], dtype=np.float64)
        sl_s_arr = np.asarray(agg[cid]["sl_st"], dtype=np.float64)

        f[era_key] = compute_account_metrics(
            p_arr, sym, era_yrs,
            entry_sl_pips=sl_arr, target_risk_usd=t_risk, min_lot=min_lot, max_lot=max_lot,
        )
        f[f"{era_key}_stress"] = compute_account_metrics(
            st_arr, sym, era_yrs,
            entry_sl_pips=sl_s_arr, target_risk_usd=t_risk, min_lot=min_lot, max_lot=max_lot,
        )
        lots_b = (
            np.round(np.clip(t_risk / (np.maximum(sl_arr, 5.0) * pip_val), min_lot, max_lot), 2)
            if len(p_arr) > 0 else np.empty(0, dtype=np.float64)
        )
        lots_s = (
            np.round(np.clip(t_risk / (np.maximum(sl_s_arr, 5.0) * pip_val), min_lot, max_lot), 2)
            if len(st_arr) > 0 else np.empty(0, dtype=np.float64)
        )
        ret_pct = (p_arr * lots_b * pip_val) / 100.0 if len(p_arr) > 0 else np.empty(0, dtype=np.float64)
        st_ret_pct = (st_arr * lots_s * pip_val) / 100.0 if len(st_arr) > 0 else np.empty(0, dtype=np.float64)

        f[f"{era_key}_ts"] = sorted(int(x) for x in agg[cid]["ts_base"])
        f[f"{era_key}_tr"] = [[int(ts), round(float(r), 4)] for ts, r in sorted(zip(agg[cid]["ex_base"], ret_pct.tolist()))]
        f[f"{era_key}_stress_tr"] = [[int(ts), round(float(r), 4)] for ts, r in sorted(zip(agg[cid]["ex_st"], st_ret_pct.tolist()))]


def evaluate_macro_holdout(
    symbol: str,
    split_info: Dict[str, Any],
    finalists: List[Dict[str, Any]],
    workers: int = 2,
) -> None:
    if not finalists:
        return
    era_a, era_b = split_info["eras"][0], split_info["eras"][1]
    _run_era_holdout_span(symbol, era_a, finalists, "holdout_era_a", workers=workers)
    _run_era_holdout_span(symbol, era_b, finalists, "holdout_era_b", workers=workers)

    for f in finalists:
        h_tier, h_viab = grade_dual_era_viability(
            f["holdout_era_a"],
            f["holdout_era_b"],
            f["holdout_era_a_stress"],
            f["holdout_era_b_stress"],
            stage="HOLDOUT",
        )
        f["holdout_tier"] = h_tier
        f["holdout_viability"] = h_viab


# ==============================================================================
# 6. Mode Runners (`macro28` & `micro12`)
# ==============================================================================
def _build_micro_composites(
    sym: str,
    m15_segments: List[Dict[str, Any]],
    ms_pool: List[Dict[str, Any]],
    classic_pool: List[Dict[str, Any]],
    max_sp: float,
    t_risk: float,
    min_lot: float,
    max_lot: float,
    hybrid: bool,
    max_composites: int = 12,
) -> List[Dict[str, Any]]:
    pool = (ms_pool + classic_pool) if hybrid else ms_pool
    n_ms = len(ms_pool)
    if len(pool) < 2 or n_ms == 0:
        return []

    tf_caches: List[Dict[int, Dict[str, Any]]] = [{} for _ in m15_segments]
    comp_seg_arrays: List[List[Dict[str, Any]]] = [
        [build_ms_m15_component_arrays(seg_ctx, c, max_sp, tf_caches[si]) for si, seg_ctx in enumerate(m15_segments)]
        for c in pool
    ]

    def _is_valid_tuple(idxs: Tuple[int, ...]) -> bool:
        if not hybrid:
            return True
        has_ms = any(i < n_ms for i in idxs)
        has_cl = any(i >= n_ms for i in idxs)
        return has_ms and has_cl

    evaluated: List[Dict[str, Any]] = []
    for i in range(len(pool)):
        for j in range(i + 1, len(pool)):
            if not _is_valid_tuple((i, j)):
                continue
            if _sym_overlap_pct(pool[i].get("disc_ts", []), pool[j].get("disc_ts", [])) >= 22.0:
                continue
            for tr_flag in (True, False):
                sub_specs = [pool[i], pool[j]]
                seg_sigs = [
                    compute_hybrid_composite_m15_signals(
                        m15_segments[si],
                        sub_specs,
                        max_sp,
                        precomp_list=[comp_seg_arrays[i][si], comp_seg_arrays[j][si]],
                        enable_trail=tr_flag,
                    )
                    for si in range(len(m15_segments))
                ]
                ev = evaluate_multiasset_candidate(
                    m15_segments, seg_sigs, max_spread=max_sp, rollover_flat=-1,
                    target_risk_usd=t_risk, min_lot=min_lot, max_lot=max_lot,
                )
                tr_tag = "TR" if tr_flag else "NT"
                fam_code = f"MS_HYB_{tr_tag}" if hybrid else f"MS_COMP_{tr_tag}"
                cid = f"{sym}_{fam_code}_2X_{pool[i]['family']}M{pool[i]['tf']}_{pool[j]['family']}M{pool[j]['tf']}"
                evaluated.append(
                    {
                        "candidate_id": cid[:64],
                        "symbol": sym,
                        "family": fam_code,
                        "family_name": "HYBRID_MICRO_CLASSIC_COMPOSITE" if hybrid else "PURE_MICRO_COMPOSITE",
                        "tf": 15,
                        "enable_trail": tr_flag,
                        "components": [
                            {"candidate_id": pool[k]["candidate_id"], "family": pool[k]["family"], "tf": int(pool[k]["tf"]), "params": dict(pool[k]["params"])}
                            for k in (i, j)
                        ],
                        "max_spread": max_sp,
                        "sizing_mode": "atr_norm",
                        "target_risk_usd": t_risk,
                        "min_lot": min_lot,
                        "max_lot": max_lot,
                        "disc_tier": ev["tier"],
                        "disc_score": ev["score"],
                        "diag_score": ev["diag_score"],
                        "disc_viability": ev["viability"],
                        "disc_era_a": ev["seg_a"],
                        "disc_era_b": ev["seg_b"],
                        "disc_combined": ev["combined"],
                        "disc_ts": ev["trade_ts"],
                    }
                )

    top_2x = sorted(evaluated, key=lambda x: (1 if x["disc_tier"] != "REJECTED" else 0, x["disc_score"]), reverse=True)[:8]
    seen_3x: set[Tuple[int, ...]] = set()
    for base in top_2x:
        base_ids = {c["candidate_id"] for c in base["components"]}
        base_idxs = tuple(idx for idx, p in enumerate(pool) if p["candidate_id"] in base_ids)
        for k in range(len(pool)):
            if k in base_idxs:
                continue
            tup = tuple(sorted((*base_idxs, k)))
            if tup in seen_3x or not _is_valid_tuple(tup):
                continue
            seen_3x.add(tup)
            if any(_sym_overlap_pct(pool[k].get("disc_ts", []), pool[bi].get("disc_ts", [])) >= 22.0 for bi in base_idxs):
                continue
            for tr_flag in (True, False):
                sub_specs = [pool[idx] for idx in tup]
                seg_sigs = [
                    compute_hybrid_composite_m15_signals(
                        m15_segments[si],
                        sub_specs,
                        max_sp,
                        precomp_list=[comp_seg_arrays[idx][si] for idx in tup],
                        enable_trail=tr_flag,
                    )
                    for si in range(len(m15_segments))
                ]
                ev = evaluate_multiasset_candidate(
                    m15_segments, seg_sigs, max_spread=max_sp, rollover_flat=-1,
                    target_risk_usd=t_risk, min_lot=min_lot, max_lot=max_lot,
                )
                tr_tag = "TR" if tr_flag else "NT"
                fam_code = f"MS_HYB_{tr_tag}" if hybrid else f"MS_COMP_{tr_tag}"
                cid = f"{sym}_{fam_code}_3X_" + "_".join(f"{pool[idx]['family']}M{pool[idx]['tf']}" for idx in tup)
                evaluated.append(
                    {
                        "candidate_id": cid[:64],
                        "symbol": sym,
                        "family": fam_code,
                        "family_name": "HYBRID_MICRO_CLASSIC_COMPOSITE" if hybrid else "PURE_MICRO_COMPOSITE",
                        "tf": 15,
                        "enable_trail": tr_flag,
                        "components": [
                            {"candidate_id": pool[idx]["candidate_id"], "family": pool[idx]["family"], "tf": int(pool[idx]["tf"]), "params": dict(pool[idx]["params"])}
                            for idx in tup
                        ],
                        "max_spread": max_sp,
                        "sizing_mode": "atr_norm",
                        "target_risk_usd": t_risk,
                        "min_lot": min_lot,
                        "max_lot": max_lot,
                        "disc_tier": ev["tier"],
                        "disc_score": ev["score"],
                        "diag_score": ev["diag_score"],
                        "disc_viability": ev["viability"],
                        "disc_era_a": ev["seg_a"],
                        "disc_era_b": ev["seg_b"],
                        "disc_combined": ev["combined"],
                        "disc_ts": ev["trade_ts"],
                    }
                )

    survivors = [c for c in evaluated if c["disc_tier"] != "REJECTED"]
    survivors.sort(key=lambda x: (2 if x["disc_tier"] in ("STRICT_DISC", "HIGH_FREQ_DISC") else 1, x["disc_score"]), reverse=True)
    deduped: List[Dict[str, Any]] = []
    for c in survivors:
        if any(_sym_overlap_pct(c["disc_ts"], sel["disc_ts"]) >= 35.0 for sel in deduped):
            continue
        deduped.append(c)
        if len(deduped) >= max_composites:
            break
    return deduped


def _select_verified_finalists(
    sym: str,
    mode: str,
    standalone_pool: List[Dict[str, Any]],
    composite_pool: List[Dict[str, Any]],
    max_standalone: int = 12,
    max_composites: int = 8,
) -> List[Dict[str, Any]]:
    finalists: List[Dict[str, Any]] = []
    per_fam: Dict[str, int] = {}

    def _try_add(cand: Dict[str, Any], fam_cap: int) -> bool:
        if cand["candidate_id"] in {f["candidate_id"] for f in finalists}:
            return False
        fkey = str(cand.get("family", "")).upper()
        if fam_cap > 0 and per_fam.get(fkey, 0) >= fam_cap:
            return False
        if any(_sym_overlap_pct(cand.get("disc_ts", []), sel.get("disc_ts", [])) >= 35.0 for sel in finalists):
            return False
        code_str = render_macro_miner_strategy(cand, mode=mode)
        smoke = verify_macro_miner_strategy(code_str, sym)
        if not smoke["ok"] or smoke["violations"] != 0:
            print(f"  [GATE-0 FAIL] {cand['candidate_id']} smoke={smoke}", flush=True)
            return False
        cand["code_str"] = code_str
        cand["smoke"] = smoke
        finalists.append(cand)
        per_fam[fkey] = per_fam.get(fkey, 0) + 1
        return True

    st_sorted = sorted(standalone_pool, key=lambda x: (float(x.get("disc_score", 0.0)), float(x.get("diag_score", 0.0))), reverse=True)
    st_added = 0
    for c in st_sorted:
        if st_added >= max_standalone:
            break
        if _try_add(c, fam_cap=2):
            st_added += 1

    co_sorted = sorted(composite_pool, key=lambda x: (float(x.get("disc_score", 0.0)), float(x.get("diag_score", 0.0))), reverse=True)
    co_added = 0
    for c in co_sorted:
        if co_added >= max_composites:
            break
        if _try_add(c, fam_cap=0):
            co_added += 1

    return finalists


def run_dukascopy_macro_miner(
    symbol: str,
    mode: str = "macro28",
    input_root: Path = Path("/kaggle/input"),
    out_dir: Path = Path("/kaggle/working"),
    work_dir: Optional[Path] = None,
    timeframes: Sequence[int] = DEFAULT_TIMEFRAMES,
    workers: int = 2,
    max_standalone: int = 12,
    max_composites: int = 8,
    skip_holdout: bool = False,
) -> Dict[str, Any]:
    t0 = time.time()
    mode_norm = str(mode).strip().lower()
    if mode_norm not in ("macro28", "micro12"):
        raise ValueError(f"Unsupported mode={mode!r}; expected 'macro28' or 'micro12'.")

    spec = get_macro_asset_spec(symbol)
    sym = spec["symbol"]
    ps = float(spec["pip_size"])
    max_sp = float(spec["max_spread"])
    t_risk = float(spec["target_risk_usd"])
    min_lot = float(spec["min_lot"])
    max_lot = float(spec["max_lot"])
    tfs = [int(tf) for tf in timeframes]
    accel_type, accel_name = _detect_accelerator()

    split_info = load_dual_era_split(sym, Path(input_root))
    cache_dir = Path(work_dir) if work_dir is not None else (Path(out_dir) / "_cache")
    disc_pq = cache_dir / f"{sym}_disc_{mode_norm}_m15.parquet"
    disc_pq = build_discovery_m15_cache(split_info, pip_size=ps, mode=mode_norm, cache_pq=disc_pq, workers=workers)

    tf_segments: Dict[int, List[Dict[str, Any]]] = {
        tf: load_macro_tf_segments(sym, disc_pq, split_info, tf, mode=mode_norm)
        for tf in sorted(set(tfs) | {15})
    }

    tested_configs = 0
    disc_survivors: List[Dict[str, Any]] = []
    near_misses: List[Dict[str, Any]] = []
    diag_pool: List[Dict[str, Any]] = []
    comp_survivors: List[Dict[str, Any]] = []

    if mode_norm == "macro28":
        for fam in ALL_FAMILIES:
            fam_code = str(fam).strip().upper()
            grid = build_multiasset_family_grid(fam_code)
            if not grid:
                continue
            for tf_min in tfs:
                segments = tf_segments[tf_min]
                inds = [precompute_multiasset_indicators(fam_code, ctx) for ctx in segments]
                eval_idxs = (
                    _tensor_prescreen_multiasset(fam_code, segments, inds, grid, max_sp, sym, accel_type, top_k=120)
                    if len(grid) > 200 else list(range(len(grid)))
                )
                tot_bars = sum(int(ctx["n"]) for ctx in segments)
                min_sig = 40 if tot_bars >= 5000 else max(3, tot_bars // 120)
                for gi in eval_idxs:
                    params = dict(grid[gi])
                    params["sizing_mode"] = "atr_norm"
                    params["target_risk_usd"] = t_risk
                    tested_configs += 1
                    seg_sigs = []
                    tot_cnt = 0
                    for ind in inds:
                        s, sl_a, tp_a, cnt = compute_multiasset_signals(fam_code, ind, params, max_sp)
                        seg_sigs.append((s, sl_a, tp_a))
                        tot_cnt += cnt
                    if tot_cnt < min_sig:
                        continue
                    ev = evaluate_multiasset_candidate(
                        segments, seg_sigs, max_spread=max_sp, rollover_flat=int(params.get("roll_flat", 0)),
                        target_risk_usd=t_risk, min_lot=min_lot, max_lot=max_lot,
                    )
                    rec: Dict[str, Any] = {
                        "candidate_id": f"{sym}_{fam_code}_M{tf_min}_{gi:04d}",
                        "symbol": sym,
                        "family": fam_code,
                        "family_name": PLAN3_FAMILY_NAMES.get(fam_code, fam_code),
                        "tf": int(tf_min),
                        "params": params,
                        "max_spread": max_sp,
                        "sizing_mode": "atr_norm",
                        "target_risk_usd": t_risk,
                        "min_lot": min_lot,
                        "max_lot": max_lot,
                        "disc_tier": ev["tier"],
                        "disc_score": ev["score"],
                        "diag_score": ev["diag_score"],
                        "disc_viability": ev["viability"],
                        "disc_era_a": ev["seg_a"],
                        "disc_era_b": ev["seg_b"],
                        "disc_combined": ev["combined"],
                    }
                    diag_pool.append(rec)
                    if ev["tier"] != "REJECTED":
                        rec_s = dict(rec)
                        rec_s["disc_ts"] = ev["trade_ts"]
                        disc_survivors.append(rec_s)
                    elif ev["seg_a"]["net"] > 0.0 and ev["seg_b"]["net"] > 0.0:
                        rec_nm = dict(rec)
                        rec_nm["disc_ts"] = ev["trade_ts"]
                        near_misses.append(rec_nm)

        comp_pool = disc_survivors if len(disc_survivors) >= 4 else (disc_survivors + near_misses)
        comps_tr = run_multiasset_composite_search(
            sym, tf_segments[15], comp_pool, max_composites=max_composites, require_disc_viable=True, enable_trail=True
        )
        comps_nt = run_multiasset_composite_search(
            sym, tf_segments[15], comp_pool, max_composites=max_composites, require_disc_viable=True, enable_trail=False
        )
        comp_survivors = comps_tr + comps_nt

    else:
        classic_survivors: List[Dict[str, Any]] = []
        classic_near_misses: List[Dict[str, Any]] = []
        for fam in MS_ALL_FAMILIES:
            grid = build_ms_family_grid(fam)
            for tf_min in tfs:
                segments = tf_segments[tf_min]
                inds = [precompute_ms_indicators(fam, ctx) for ctx in segments]
                tot_bars = sum(int(ctx["n"]) for ctx in segments)
                min_sig = 35 if tot_bars >= 5000 else max(3, tot_bars // 120)
                for gi, base_params in enumerate(grid):
                    params = dict(base_params)
                    params["sizing_mode"] = "atr_norm"
                    params["target_risk_usd"] = t_risk
                    tested_configs += 1
                    seg_sigs = []
                    tot_cnt = 0
                    for ind in inds:
                        s, sl_a, tp_a, cnt = compute_ms_signals(fam, ind, params, max_sp)
                        seg_sigs.append((s, sl_a, tp_a))
                        tot_cnt += cnt
                    if tot_cnt < min_sig:
                        continue
                    ev = evaluate_multiasset_candidate(
                        segments, seg_sigs, max_spread=max_sp, rollover_flat=int(params.get("roll_flat", -1)),
                        target_risk_usd=t_risk, min_lot=min_lot, max_lot=max_lot,
                    )
                    rec = {
                        "candidate_id": f"{sym}_{fam}_M{tf_min}_{gi:04d}",
                        "symbol": sym,
                        "family": fam,
                        "family_name": MS_FAMILY_NAMES.get(fam, fam),
                        "tf": int(tf_min),
                        "params": params,
                        "max_spread": max_sp,
                        "sizing_mode": "atr_norm",
                        "target_risk_usd": t_risk,
                        "min_lot": min_lot,
                        "max_lot": max_lot,
                        "disc_tier": ev["tier"],
                        "disc_score": ev["score"],
                        "diag_score": ev["diag_score"],
                        "disc_viability": ev["viability"],
                        "disc_era_a": ev["seg_a"],
                        "disc_era_b": ev["seg_b"],
                        "disc_combined": ev["combined"],
                    }
                    diag_pool.append(rec)
                    if ev["tier"] != "REJECTED":
                        rec_s = dict(rec)
                        rec_s["disc_ts"] = ev["trade_ts"]
                        disc_survivors.append(rec_s)
                    elif ev["seg_a"]["net"] > 0.0 and ev["seg_b"]["net"] > 0.0:
                        rec_nm = dict(rec)
                        rec_nm["disc_ts"] = ev["trade_ts"]
                        near_misses.append(rec_nm)

        for fam in HYBRID_CLASSIC_FAMILIES:
            grid = build_family_grid(fam)
            for tf_min in tfs:
                segments = tf_segments[tf_min]
                inds = [precompute_family_indicators(fam, ctx) for ctx in segments]
                eval_idxs = _prescreen_classic_indices(fam, segments, inds, grid, max_sp, sym, top_k=48)
                for gi in eval_idxs:
                    params = dict(grid[gi])
                    params["sizing_mode"] = "atr_norm"
                    params["target_risk_usd"] = t_risk
                    tested_configs += 1
                    seg_sigs = []
                    tot_cnt = 0
                    for ind in inds:
                        s, sl_a, tp_a, cnt = compute_family_signals(fam, ind, params, max_sp)
                        seg_sigs.append((s, sl_a, tp_a))
                        tot_cnt += cnt
                    if tot_cnt < 35:
                        continue
                    rf = int(params["roll_flat"]) if "roll_flat" in params else (1 if tf_min <= 30 else 0)
                    ev = evaluate_multiasset_candidate(
                        segments, seg_sigs, max_spread=max_sp, rollover_flat=rf,
                        target_risk_usd=t_risk, min_lot=min_lot, max_lot=max_lot,
                    )
                    rec = {
                        "candidate_id": f"{sym}_{fam}_M{tf_min}_{gi:04d}",
                        "symbol": sym,
                        "family": fam,
                        "family_name": fam,
                        "tf": int(tf_min),
                        "params": params,
                        "max_spread": max_sp,
                        "sizing_mode": "atr_norm",
                        "target_risk_usd": t_risk,
                        "min_lot": min_lot,
                        "max_lot": max_lot,
                        "disc_tier": ev["tier"],
                        "disc_score": ev["score"],
                        "diag_score": ev["diag_score"],
                        "disc_viability": ev["viability"],
                        "disc_era_a": ev["seg_a"],
                        "disc_era_b": ev["seg_b"],
                        "disc_combined": ev["combined"],
                    }
                    if ev["tier"] != "REJECTED":
                        rec_s = dict(rec)
                        rec_s["disc_ts"] = ev["trade_ts"]
                        classic_survivors.append(rec_s)
                    elif ev["seg_a"]["net"] > 0.0 and ev["seg_b"]["net"] > 0.0:
                        rec_nm = dict(rec)
                        rec_nm["disc_ts"] = ev["trade_ts"]
                        classic_near_misses.append(rec_nm)

        ms_pool = _select_orthogonal_comp_pool(disc_survivors, near_misses, limit=14, min_formal=8, ov_pct=25.0)
        cl_pool = _select_orthogonal_comp_pool(classic_survivors, classic_near_misses, limit=18, min_formal=18, ov_pct=25.0)
        hybrid_comps = _build_micro_composites(
            sym, tf_segments[15], ms_pool, cl_pool, max_sp, t_risk, min_lot, max_lot, hybrid=True, max_composites=max_composites
        )
        pure_ms_comps = _build_micro_composites(
            sym, tf_segments[15], ms_pool, [], max_sp, t_risk, min_lot, max_lot, hybrid=False, max_composites=max_composites
        )
        comp_survivors = hybrid_comps + pure_ms_comps

    finalists = _select_verified_finalists(
        sym, mode_norm, disc_survivors, comp_survivors, max_standalone=max_standalone, max_composites=max_composites
    )
    tf_segments.clear()
    del tf_segments
    gc.collect()

    if not skip_holdout and finalists:
        holdout_workers = 1 if (mode_norm == "micro12" and sym == "XAUUSD") else workers
        evaluate_macro_holdout(sym, split_info, finalists, workers=holdout_workers)

    certified = [f for f in finalists if f.get("holdout_tier") in CERTIFIED_TIERS]
    out_path_dir = Path(out_dir)
    out_path_dir.mkdir(parents=True, exist_ok=True)

    for f in finalists:
        f.pop("disc_ts", None)
        if f.get("holdout_tier") in CERTIFIED_TIERS and "code_str" in f:
            strat_file = out_path_dir / f"{f['candidate_id']}.py"
            strat_file.write_text(f["code_str"], encoding="utf-8")
        elif not skip_holdout:
            f.pop("code_str", None)
            for tk in ("holdout_era_a_tr", "holdout_era_b_tr", "holdout_era_a_stress_tr", "holdout_era_b_stress_tr"):
                f.pop(tk, None)

    diag_pool.sort(key=lambda x: (1 if x["disc_tier"] != "REJECTED" else 0, x["diag_score"]), reverse=True)
    report = {
        "symbol": sym,
        "mode": mode_norm,
        "accelerator": f"{accel_type}:{accel_name}",
        "eras": [e["era_key"] for e in split_info["eras"]],
        "timeframes": tfs,
        "tested_configs": int(tested_configs),
        "disc_survivors_count": len(disc_survivors),
        "comp_survivors_count": len(comp_survivors),
        "holdout_finalists_count": len(finalists),
        "certified_count": len(certified),
        "elapsed_s": round(time.time() - t0, 1),
        "top_disc_diagnostic": diag_pool[:10],
        "finalists": finalists,
    }
    report_path = out_path_dir / f"{sym.lower()}_{mode_norm}_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"[DONE {mode_norm.upper()} {sym}] tested={tested_configs} | disc={len(disc_survivors)} | "
        f"comp={len(comp_survivors)} | cert={len(certified)}/{len(finalists)} | "
        f"elapsed={report['elapsed_s']}s | saved={report_path}",
        flush=True,
    )
    return report


def run_dukascopy_macro_miner_batch(
    symbols: Sequence[str],
    mode: str = "macro28",
    input_root: Path = Path("/kaggle/input"),
    out_dir: Path = Path("/kaggle/working"),
    work_dir: Optional[Path] = None,
    timeframes: Sequence[int] = DEFAULT_TIMEFRAMES,
    workers: int = 2,
    max_standalone: int = 12,
    max_composites: int = 8,
    skip_holdout: bool = False,
) -> Dict[str, Any]:
    """
    Sequentially mines multiple symbols inside per-symbol `try/except`, writing
    `<sym>_<mode>_report.json`, certified `<cid>.py`, and an updated
    `<mode>_batch_summary.json` into `out_dir` immediately after EACH symbol completes.
    """
    t_batch0 = time.time()
    mode_norm = str(mode).strip().lower()
    if mode_norm not in ("macro28", "micro12"):
        raise ValueError(f"Unsupported mode={mode!r}; expected 'macro28' or 'micro12'.")

    sym_list = list(dict.fromkeys(str(s).strip().upper() for s in symbols if str(s).strip()))
    if not sym_list:
        raise ValueError("No symbols provided to run_dukascopy_macro_miner_batch.")

    out_path_dir = Path(out_dir)
    out_path_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_path_dir / f"{mode_norm}_batch_summary.json"
    tmp_summary_path = out_path_dir / f"{mode_norm}_batch_summary.json.tmp"

    results: List[Dict[str, Any]] = []
    succeeded = 0
    failed = 0

    def _flush_summary() -> Dict[str, Any]:
        payload = {
            "mode": mode_norm,
            "requested_symbols": sym_list,
            "completed_count": len(results),
            "total_symbols": len(sym_list),
            "succeeded_count": succeeded,
            "failed_count": failed,
            "total_certified": sum(int(r.get("certified_count", 0)) for r in results),
            "elapsed_s": round(time.time() - t_batch0, 1),
            "results": results,
        }
        tmp_summary_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp_summary_path.replace(summary_path)
        return payload

    summary_payload: Dict[str, Any] = _flush_summary()
    for sym in sym_list:
        try:
            rep = run_dukascopy_macro_miner(
                symbol=sym,
                mode=mode_norm,
                input_root=input_root,
                out_dir=out_path_dir,
                work_dir=work_dir,
                timeframes=timeframes,
                workers=workers,
                max_standalone=max_standalone,
                max_composites=max_composites,
                skip_holdout=skip_holdout,
            )
            cert_ids = [
                str(f["candidate_id"])
                for f in rep.get("finalists", [])
                if f.get("holdout_tier") in CERTIFIED_TIERS
            ]
            results.append({
                "symbol": rep["symbol"],
                "mode": mode_norm,
                "status": "ok",
                "report_file": f"{rep['symbol'].lower()}_{mode_norm}_report.json",
                "tested_configs": int(rep.get("tested_configs", 0)),
                "disc_survivors_count": int(rep.get("disc_survivors_count", 0)),
                "comp_survivors_count": int(rep.get("comp_survivors_count", 0)),
                "holdout_finalists_count": int(rep.get("holdout_finalists_count", 0)),
                "certified_count": int(rep.get("certified_count", 0)),
                "certified_ids": cert_ids,
                "elapsed_s": float(rep.get("elapsed_s", 0.0)),
            })
            succeeded += 1
        except Exception as exc:
            failed += 1
            traceback.print_exc()
            print(f"[BATCH ERROR {mode_norm.upper()} {sym}] {type(exc).__name__}: {exc}", flush=True)
            results.append({
                "symbol": sym,
                "mode": mode_norm,
                "status": "error",
                "error": f"{type(exc).__name__}: {exc}",
                "certified_count": 0,
                "certified_ids": [],
            })
        finally:
            summary_payload = _flush_summary()
            print(
                f"[BATCH PROGRESS {mode_norm.upper()}] {len(results)}/{len(sym_list)} ({sym}) -> {summary_path}",
                flush=True,
            )
            gc.collect()

    print(
        f"[BATCH DONE {mode_norm.upper()}] ok={succeeded}/{len(sym_list)} | failed={failed} | "
        f"certified={summary_payload['total_certified']} | elapsed={summary_payload['elapsed_s']}s",
        flush=True,
    )
    return summary_payload


def _parse_cli_symbols(symbol_arg: str, symbols_arg: str) -> List[str]:
    raw: List[str] = []
    for chunk in (symbols_arg, symbol_arg):
        if str(chunk or "").strip():
            raw.extend(tok.strip().upper() for tok in str(chunk).split(",") if tok.strip())
    return list(dict.fromkeys(raw))


def main() -> None:
    parser = argparse.ArgumentParser(description="Dukascopy Macro & Equity Dual-Era Miner")
    parser.add_argument("--symbol", default="", help="Single symbol (e.g. XAUUSD, FRXEUR, AAPL)")
    parser.add_argument("--symbols", default="", help="Comma-separated symbols (e.g. BCOUSD,WTIUSD,NGASUSD)")
    parser.add_argument("--mode", default="macro28", choices=("macro28", "micro12"), help="Mining mode")
    parser.add_argument("--input-root", type=Path, default=Path("/kaggle/input"), help="Input dataset root")
    parser.add_argument("--out-dir", type=Path, default=Path("/kaggle/working"), help="Output directory")
    parser.add_argument("--work-dir", type=Path, default=None, help="Optional cache directory")
    parser.add_argument("--timeframes", default="60,120,180,240", help="Comma-separated timeframes in minutes")
    parser.add_argument("--workers", type=int, default=2, help="Parallel worker count")
    parser.add_argument("--max-standalone", type=int, default=12, help="Max standalone finalists")
    parser.add_argument("--max-composites", type=int, default=8, help="Max composite finalists")
    parser.add_argument("--skip-holdout", action="store_true", help="Skip blind Holdout evaluation")
    args = parser.parse_args()

    sym_list = _parse_cli_symbols(args.symbol, args.symbols)
    if not sym_list:
        parser.error("Provide --symbol or --symbols")

    tfs = [int(x.strip()) for x in str(args.timeframes).split(",") if x.strip()]
    if len(sym_list) > 1 or bool(str(args.symbols).strip()):
        summary = run_dukascopy_macro_miner_batch(
            symbols=sym_list,
            mode=args.mode,
            input_root=args.input_root,
            out_dir=args.out_dir,
            work_dir=args.work_dir,
            timeframes=tfs,
            workers=args.workers,
            max_standalone=args.max_standalone,
            max_composites=args.max_composites,
            skip_holdout=args.skip_holdout,
        )
        if summary["succeeded_count"] == 0 and summary["failed_count"] > 0:
            raise SystemExit(1)
    else:
        run_dukascopy_macro_miner(
            symbol=sym_list[0],
            mode=args.mode,
            input_root=args.input_root,
            out_dir=args.out_dir,
            work_dir=args.work_dir,
            timeframes=tfs,
            workers=args.workers,
            max_standalone=args.max_standalone,
            max_composites=args.max_composites,
            skip_holdout=args.skip_holdout,
        )


if __name__ == "__main__":
    main()
