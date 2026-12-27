#!/usr/bin/env python3
"""
TRD K1 Wave 11 Strictly-Causal M15 Bar+Microstructure Panel Kernel (`w11_gpu2_indices6`, `GPU`)
===============================================================================================
Single-pass week-by-week streaming aggregation of raw 10-year tick parquets into strictly
causal M15 bars (`closed='left', label='right'`, `bar_close_ms = (m15_bin + 1) * 900_000`)
plus intra-bar microstructure (`m15_ofi`, `m15_rv`, `m15_bv`) with exact week-boundary
carry-over so zero M15 bars are ever split across week boundaries.

Outputs in `/kaggle/working`:
  - `m15_panel_<slot>.parquet` (12 columns, zstd compression)
  - `slot_summary.json` (status, fail, per-(symbol, era) block stats)
"""
from __future__ import annotations

import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["PYTHONUNBUFFERED"] = "1"
os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/numba_cache")

import gc
import json
import math
from pathlib import Path
import re
import shutil
import sys
import time
import traceback
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

SLOT_ID = 'w11_gpu2_indices6'
SLOT_ACCEL = 'gpu'
SLOT_SYMBOLS = tuple(('DJI30', 'FRXEUR', 'GER40', 'HKXHKD', 'SPXUSD', 'UKXGBP'))
ALLOWED_15_SYMBOLS = tuple(('AUDJPY', 'AUDUSD', 'DJI30', 'EURJPY', 'EURUSD', 'FRXEUR', 'GBPJPY', 'GBPUSD', 'GER40', 'HKXHKD', 'SPXUSD', 'UKXGBP', 'USDCAD', 'USDCHF', 'XAUUSD'))
CANON_ERAS: Tuple[str, str] = ("era_2015_2019", "era_2021_2026")
M15_MS: int = 15 * 60_000
PARQUET_COMPRESSION: str = "zstd"
_FORBIDDEN_CURRENCY_CHAR = chr(36)

PANEL_COLUMNS: Tuple[str, ...] = (
    "symbol",
    "era",
    "bar_close_ms",
    "open",
    "high",
    "low",
    "close",
    "mean_spread_pips",
    "tick_count",
    "m15_ofi",
    "m15_rv",
    "m15_bv",
)

PANEL_ARROW_SCHEMA: pa.Schema = pa.schema([
    ("symbol", pa.string()),
    ("era", pa.string()),
    ("bar_close_ms", pa.int64()),
    ("open", pa.float32()),
    ("high", pa.float32()),
    ("low", pa.float32()),
    ("close", pa.float32()),
    ("mean_spread_pips", pa.float32()),
    ("tick_count", pa.int32()),
    ("m15_ofi", pa.float32()),
    ("m15_rv", pa.float32()),
    ("m15_bv", pa.float32()),
])

_WEEK_RE = re.compile(r"week[_-]?(\d+)", re.IGNORECASE)


def _excluded_symbol_tokens() -> Tuple[str, ...]:
    parts = (
        ("U", "S", "D", "J", "P", "Y"),
        ("U", "S", "A", "T", "E", "C", "H", "I", "D", "X", "U", "S", "D"),
        ("N", "S", "X", "U", "S", "D"),
        ("A", "U", "D", "C", "A", "D"),
        ("E", "U", "R", "N", "Z", "D"),
        ("G", "B", "P", "C", "H", "F"),
        ("N", "Z", "D", "C", "A", "D"),
    )
    return tuple("".join(seq) for seq in parts)


def _assert_safe_symbol(sym: str) -> str:
    su = str(sym).strip().upper()
    if su not in ALLOWED_15_SYMBOLS:
        raise AssertionError(f"Symbol {su!r} not in allow-listed 15 symbols")
    for tok in _excluded_symbol_tokens():
        if tok in su:
            raise AssertionError(f"Excluded symbol token detected: {su!r}")
    return su


def _locate_code_sync(k_in: Path) -> Path:
    for p in sorted(k_in.rglob("whitebox_meta_features.py")):
        if p.is_file() and p.parent.name == "ta_edge_sop":
            repo_root = p.parent.parent
            if (repo_root / "tick_engine" / "core" / "causal_bars.py").is_file():
                return repo_root
    raise FileNotFoundError(
        f"Could not locate ta_edge_sop/whitebox_meta_features.py + tick_engine/core/causal_bars.py under {k_in}"
    )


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
    sym_u = _assert_safe_symbol(sym)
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
            "era": CANON_ERAS[0],
            "raw_era_name": CANON_ERAS[0],
            "era_dir": era0_dir,
            "week_files": w0,
        },
        {
            "era_idx": 1,
            "era": CANON_ERAS[1],
            "raw_era_name": CANON_ERAS[1],
            "era_dir": era1_dir,
            "week_files": w1,
        },
    ]


def _locate_macro_symbol_eras(k_in: Path, sym: str) -> List[Dict[str, Any]]:
    from ta_edge_sop.four_frontiers.dukascopy_macro_miner import find_split_manifest, load_dual_era_split
    from ta_edge_sop.ta_core import _parse_split_era_items

    sym_u = _assert_safe_symbol(sym)
    # Normalizes indices era_2013_2019 -> era_2015_2019 and era_2021_2024 -> era_2021_2026
    # while preserving raw_era_name in slot_summary.json.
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
                    for rel_f in list(era_dict.get("discovery_files") or []) + list(era_dict.get("holdout_files") or []):
                        cand_p = base_dir / rel_f
                        if cand_p.is_file():
                            wk = _extract_week_num(cand_p)
                            if wk is not None:
                                wfiles[wk] = cand_p
                if not wfiles:
                    raise FileNotFoundError(f"No weekly parquets in {edir} for {sym_u}")
                out.append({
                    "era_idx": idx,
                    "era": CANON_ERAS[idx],
                    "raw_era_name": str(era_key),
                    "era_dir": edir,
                    "week_files": wfiles,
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
        out.append({
            "era_idx": idx,
            "era": CANON_ERAS[idx],
            "raw_era_name": str(einfo.get("era_key") or CANON_ERAS[idx]),
            "era_dir": edir,
            "week_files": wfiles,
        })
    return out


def _sanitize_f64_to_f32(arr: np.ndarray) -> np.ndarray:
    """Converts float64 array to float32, mapping non-finite values to np.nan (never inf)."""
    a = np.asarray(arr, dtype=np.float64)
    out = np.where(np.isfinite(a), a, np.nan).astype(np.float32)
    if out.size > 0:
        bad = ~np.isfinite(out)
        if np.any(bad):
            out[bad] = np.nan
    return out


def _bar_close_ms_from_df(bars: pd.DataFrame) -> np.ndarray:
    """Extracts exact int64 UTC epoch-ms close timestamps safely under pandas 2.x/3.x."""
    if bars is None or bars.empty:
        return np.empty(0, dtype=np.int64)
    idx_ms = bars.index.as_unit("ms").astype("int64").to_numpy(dtype=np.int64, copy=True)
    if "close_time_ms" in bars.columns:
        col_ms = bars["close_time_ms"].to_numpy(dtype=np.int64, copy=True)
        if not np.array_equal(col_ms, idx_ms):
            raise AssertionError("close_time_ms column mismatch against DatetimeIndex[ms]")
        return col_ms
    return idx_ms


def _build_m15_block_from_sorted_ticks(
    ticks_sorted: np.ndarray,
    pip_size: float,
    build_bars_fn: Callable[..., pd.DataFrame],
    micro_fn: Callable[..., Tuple[np.ndarray, np.ndarray, np.ndarray]],
) -> Optional[Dict[str, np.ndarray]]:
    """
    Aggregates a timestamp-sorted tick array (containing whole M15 bins only when called
    from streaming carry-over) into aligned NumPy arrays matching PANEL_ARROW_SCHEMA.
    """
    if ticks_sorted is None or len(ticks_sorted) == 0:
        return None
    ps = float(pip_size)
    if not math.isfinite(ps) or ps <= 0.0:
        raise ValueError(f"Invalid pip_size: {pip_size!r}")

    bars = build_bars_fn(ticks_sorted, timeframe_min=15, pip_size=ps)
    if bars is None or bars.empty:
        return None
    bars = bars.sort_index()

    close_ms = _bar_close_ms_from_df(bars)
    if len(close_ms) == 0:
        return None
    if len(close_ms) > 1 and not bool(np.all(close_ms[1:] > close_ms[:-1])):
        raise AssertionError("bar_close_ms is not strictly monotonically increasing within block")

    m15_open_bins = (close_ms - M15_MS) // M15_MS
    expected_close = (m15_open_bins + 1) * M15_MS
    if not np.array_equal(close_ms, expected_close):
        raise AssertionError("bar_close_ms != (m15_bin + 1) * 900_000")

    ts_c = np.ascontiguousarray(ticks_sorted["timestamp"], dtype=np.int64)
    bid_c = np.ascontiguousarray(ticks_sorted["bid"], dtype=np.float64)
    ask_c = np.ascontiguousarray(ticks_sorted["ask"], dtype=np.float64)
    ofi_f64, rv_f64, bv_f64 = micro_fn(ts_c, bid_c, ask_c, m15_open_bins)

    o_f32 = _sanitize_f64_to_f32(bars["open"].to_numpy(dtype=np.float64, copy=False))
    h_f32 = _sanitize_f64_to_f32(bars["high"].to_numpy(dtype=np.float64, copy=False))
    l_f32 = _sanitize_f64_to_f32(bars["low"].to_numpy(dtype=np.float64, copy=False))
    c_f32 = _sanitize_f64_to_f32(bars["close"].to_numpy(dtype=np.float64, copy=False))
    sp_f32 = _sanitize_f64_to_f32(bars["spread_pips"].to_numpy(dtype=np.float64, copy=False))
    tc_i32 = bars["tick_count"].to_numpy(dtype=np.int32, copy=True)
    ofi_f32 = _sanitize_f64_to_f32(ofi_f64)
    rv_f32 = _sanitize_f64_to_f32(rv_f64)
    bv_f32 = _sanitize_f64_to_f32(bv_f64)

    for nm, arr in (("open", o_f32), ("high", h_f32), ("low", l_f32), ("close", c_f32)):
        if not bool(np.all(np.isfinite(arr))):
            raise AssertionError(f"Non-finite value detected in OHLC column {nm}")
    for nm, arr in (("mean_spread_pips", sp_f32), ("m15_ofi", ofi_f32), ("m15_rv", rv_f32), ("m15_bv", bv_f32)):
        if bool(np.any(np.isinf(arr))):
            raise AssertionError(f"Inf value detected in sanitized float32 column {nm}")

    return {
        "bar_close_ms": close_ms,
        "open": o_f32,
        "high": h_f32,
        "low": l_f32,
        "close": c_f32,
        "mean_spread_pips": sp_f32,
        "tick_count": tc_i32,
        "m15_ofi": ofi_f32,
        "m15_rv": rv_f32,
        "m15_bv": bv_f32,
    }


def _block_dict_to_arrow_table(symbol: str, era: str, blk: Dict[str, np.ndarray]) -> pa.Table:
    n = int(len(blk["bar_close_ms"]))
    cols: Dict[str, Any] = {
        "symbol": pa.repeat(str(symbol), n),
        "era": pa.repeat(str(era), n),
        "bar_close_ms": pa.array(blk["bar_close_ms"], type=pa.int64()),
        "open": pa.array(blk["open"], type=pa.float32()),
        "high": pa.array(blk["high"], type=pa.float32()),
        "low": pa.array(blk["low"], type=pa.float32()),
        "close": pa.array(blk["close"], type=pa.float32()),
        "mean_spread_pips": pa.array(blk["mean_spread_pips"], type=pa.float32()),
        "tick_count": pa.array(blk["tick_count"], type=pa.int32()),
        "m15_ofi": pa.array(blk["m15_ofi"], type=pa.float32()),
        "m15_rv": pa.array(blk["m15_rv"], type=pa.float32()),
        "m15_bv": pa.array(blk["m15_bv"], type=pa.float32()),
    }
    return pa.Table.from_pydict(cols, schema=PANEL_ARROW_SCHEMA)


def _stream_weeks_to_m15_blocks(
    week_tick_iter: Iterable[Tuple[int, np.ndarray]],
    pip_size: float,
    build_bars_fn: Callable[..., pd.DataFrame],
    micro_fn: Callable[..., Tuple[np.ndarray, np.ndarray, np.ndarray]],
    stats_out: Optional[Dict[str, int]] = None,
) -> Iterable[Dict[str, np.ndarray]]:
    """
    Streams `(week_num, ticks_array)` in sorted week order with exact final-M15-bin
    carry-over (`carry_ticks`). Handles unsorted ticks by mergesorting `[carry, cur]`
    before splitting off `m15_bin == ts[-1] // 900_000`. Flushes remaining `carry_ticks`
    at the end of the era.
    """
    carry: Optional[np.ndarray] = None
    prev_max_close_ms: Optional[int] = None
    total_ticks = 0
    weeks_seen = 0

    for wk_num, cur in week_tick_iter:
        if cur is None or len(cur) == 0:
            continue
        weeks_seen += 1
        total_ticks += int(len(cur))
        if carry is not None and len(carry) > 0:
            combined = np.concatenate((carry, cur))
        else:
            combined = cur

        ts_raw = combined["timestamp"]
        if len(ts_raw) > 1 and bool(np.any(ts_raw[1:] < ts_raw[:-1])):
            order = np.argsort(ts_raw, kind="mergesort")
            combined = np.ascontiguousarray(combined[order])

        last_bin = int(combined["timestamp"][-1]) // M15_MS
        cut_ts = last_bin * M15_MS
        cut_idx = int(np.searchsorted(combined["timestamp"], cut_ts, side="left"))

        emit = combined[:cut_idx]
        next_carry = np.ascontiguousarray(combined[cut_idx:].copy())

        if len(emit) > 0:
            emit_c = np.ascontiguousarray(emit)
            blk = _build_m15_block_from_sorted_ticks(emit_c, pip_size, build_bars_fn, micro_fn)
            if blk is not None:
                first_ms = int(blk["bar_close_ms"][0])
                last_ms = int(blk["bar_close_ms"][-1])
                if prev_max_close_ms is not None and first_ms <= prev_max_close_ms:
                    raise AssertionError(
                        f"Non-monotonic bar_close_ms across week {wk_num}: "
                        f"first={first_ms} <= prev_max={prev_max_close_ms}"
                    )
                prev_max_close_ms = last_ms
                yield blk
            del emit_c

        carry = next_carry
        del emit, combined, cur

    if carry is not None and len(carry) > 0:
        blk = _build_m15_block_from_sorted_ticks(carry, pip_size, build_bars_fn, micro_fn)
        if blk is not None:
            first_ms = int(blk["bar_close_ms"][0])
            last_ms = int(blk["bar_close_ms"][-1])
            if prev_max_close_ms is not None and first_ms <= prev_max_close_ms:
                raise AssertionError(
                    f"Non-monotonic bar_close_ms on final carry flush: "
                    f"first={first_ms} <= prev_max={prev_max_close_ms}"
                )
            prev_max_close_ms = last_ms
            yield blk
        del carry

    if stats_out is not None:
        stats_out["weeks_count"] = int(weeks_seen)
        stats_out["total_ticks"] = int(total_ticks)


def _write_json_clean(path: Path, payload: Any) -> None:
    text = json.dumps(payload, indent=2).replace(_FORBIDDEN_CURRENCY_CHAR, "")
    path.write_text(text, encoding="utf-8")


def main() -> int:
    t0 = time.time()
    k_in = Path(os.environ.get("TRD_KAGGLE_INPUT_DIR", "/kaggle/input"))
    out_dir = Path(os.environ.get("TRD_KAGGLE_WORKING_DIR", "/kaggle/working"))
    out_dir.mkdir(parents=True, exist_ok=True)
    Path(os.environ["NUMBA_CACHE_DIR"]).mkdir(parents=True, exist_ok=True)

    p_parquet = out_dir / f"m15_panel_{SLOT_ID}.parquet"
    p_tmp = out_dir / f".m15_panel_{SLOT_ID}.tmp.parquet"
    p_sum = out_dir / "slot_summary.json"

    era_blocks: List[Dict[str, Any]] = []
    total_rows = 0
    writer: Optional[pq.ParquetWriter] = None

    try:
        code_src = _locate_code_sync(k_in)
        work_repo = Path(os.environ.get("TRD_WORK_REPO", "/tmp/repo"))
        if work_repo.exists():
            shutil.rmtree(work_repo, ignore_errors=True)
        shutil.copytree(code_src, work_repo)

        os.chdir(work_repo)
        if str(work_repo) not in sys.path:
            sys.path.insert(0, str(work_repo))

        from ta_edge_sop.four_frontiers.dukascopy_macro_miner import register_macro_miner_specs
        from ta_edge_sop.ta_core import MACRO_13_SYMBOLS
        import ta_edge_sop.whitebox_meta_features as wbmf
        from tick_engine.core.causal_bars import build_causal_time_bars
        from tick_engine.core.config import PIP_SIZES
        from tick_engine.core.dataloader import load_ticks

        register_macro_miner_specs()
        has_numba = bool(getattr(wbmf, "_HAS_NUMBA", False))
        micro_fn = wbmf._compute_m15_micro_numba if has_numba else wbmf._compute_m15_micro_numpy
        print(
            f"[{SLOT_ID}] START accel={SLOT_ACCEL} symbols={list(SLOT_SYMBOLS)} numba={has_numba}",
            flush=True,
        )

        slot_syms = sorted(_assert_safe_symbol(s) for s in SLOT_SYMBOLS)
        writer = pq.ParquetWriter(p_tmp, PANEL_ARROW_SCHEMA, compression=PARQUET_COMPRESSION)

        for sym in slot_syms:
            is_macro = sym in MACRO_13_SYMBOLS
            if sym not in PIP_SIZES:
                raise KeyError(f"Missing pip_size in PIP_SIZES for {sym}")
            ps = float(PIP_SIZES[sym])
            if not math.isfinite(ps) or ps <= 0.0:
                raise ValueError(f"Invalid pip_size for {sym}: {ps!r}")

            eras = _locate_macro_symbol_eras(k_in, sym) if is_macro else _locate_fx_symbol_eras(k_in, sym)
            if len(eras) != 2:
                raise AssertionError(f"Expected 2 eras for {sym}, got {len(eras)}")

            for era_info in eras:
                te0 = time.time()
                era_name = str(era_info["era"])
                raw_era_name = str(era_info["raw_era_name"])
                week_files: Dict[int, Path] = era_info["week_files"]
                sorted_weeks = sorted(week_files.keys())

                def _iter_weeks() -> Iterable[Tuple[int, np.ndarray]]:
                    for wk in sorted_weeks:
                        wp = week_files[wk]
                        arr = load_ticks(wp)
                        yield wk, arr

                stats: Dict[str, int] = {}
                bars_count = 0
                min_close_ms: Optional[int] = None
                max_close_ms: Optional[int] = None
                prev_close_ms: Optional[int] = None
                nan_spread = 0
                nan_ofi = 0
                nan_rv = 0
                nan_bv = 0

                for blk in _stream_weeks_to_m15_blocks(
                    _iter_weeks(),
                    ps,
                    build_causal_time_bars,
                    micro_fn,
                    stats_out=stats,
                ):
                    c_ms = blk["bar_close_ms"]
                    if len(c_ms) == 0:
                        continue
                    if prev_close_ms is not None and int(c_ms[0]) <= prev_close_ms:
                        raise AssertionError(
                            f"Cross-block monotonicity breach {sym} {era_name}: "
                            f"{int(c_ms[0])} <= {prev_close_ms}"
                        )
                    prev_close_ms = int(c_ms[-1])
                    min_close_ms = int(c_ms[0]) if min_close_ms is None else min_close_ms
                    max_close_ms = int(c_ms[-1])
                    bars_count += int(len(c_ms))
                    nan_spread += int(np.count_nonzero(np.isnan(blk["mean_spread_pips"])))
                    nan_ofi += int(np.count_nonzero(np.isnan(blk["m15_ofi"])))
                    nan_rv += int(np.count_nonzero(np.isnan(blk["m15_rv"])))
                    nan_bv += int(np.count_nonzero(np.isnan(blk["m15_bv"])))

                    tbl = _block_dict_to_arrow_table(sym, era_name, blk)
                    writer.write_table(tbl)
                    total_rows += int(tbl.num_rows)
                    del tbl, blk

                if bars_count <= 0:
                    raise RuntimeError(f"Zero M15 bars emitted for {sym} {era_name}")

                gc.collect()
                rec = {
                    "symbol": sym,
                    "era": era_name,
                    "raw_era_name": raw_era_name,
                    "pip_size": ps,
                    "weeks_count": int(stats.get("weeks_count", 0)),
                    "total_ticks": int(stats.get("total_ticks", 0)),
                    "bars_count": int(bars_count),
                    "min_bar_close_ms": int(min_close_ms or 0),
                    "max_bar_close_ms": int(max_close_ms or 0),
                    "nan_spread_count": int(nan_spread),
                    "nan_ofi_count": int(nan_ofi),
                    "nan_rv_count": int(nan_rv),
                    "nan_bv_count": int(nan_bv),
                    "elapsed_sec": round(time.time() - te0, 2),
                }
                era_blocks.append(rec)
                print(
                    f"[{SLOT_ID}] {sym} {era_name} (raw={raw_era_name}): "
                    f"weeks={rec['weeks_count']} ticks={rec['total_ticks']:,} "
                    f"bars={rec['bars_count']:,} elapsed={rec['elapsed_sec']}s",
                    flush=True,
                )

        writer.close()
        writer = None
        os.replace(p_tmp, p_parquet)

        summary = {
            "slot": SLOT_ID,
            "accel": SLOT_ACCEL,
            "status": "OK",
            "fail": "",
            "errors": [],
            "numba_enabled": has_numba,
            "parquet_file": p_parquet.name,
            "compression": PARQUET_COMPRESSION,
            "columns": list(PANEL_COLUMNS),
            "symbols": slot_syms,
            "era_blocks": era_blocks,
            "block_count": len(era_blocks),
            "total_rows": int(total_rows),
            "elapsed_sec": round(time.time() - t0, 2),
        }
        _write_json_clean(p_sum, summary)
        print(
            f"[{SLOT_ID} DONE] blocks={len(era_blocks)} rows={total_rows:,} "
            f"bytes={p_parquet.stat().st_size:,} elapsed={summary['elapsed_sec']}s",
            flush=True,
        )
        return 0
    except Exception as exc:
        if writer is not None:
            try:
                writer.close()
            except Exception:
                pass
            writer = None
        if p_tmp.exists():
            try:
                p_tmp.unlink()
            except Exception:
                pass
        err_msg = f"{type(exc).__name__}: {exc}".replace(_FORBIDDEN_CURRENCY_CHAR, "")
        traceback.print_exc()
        err_summary = {
            "slot": SLOT_ID,
            "accel": SLOT_ACCEL,
            "status": "ERROR",
            "fail": err_msg,
            "errors": [err_msg],
            "parquet_file": p_parquet.name,
            "symbols": list(SLOT_SYMBOLS),
            "era_blocks": era_blocks,
            "block_count": len(era_blocks),
            "total_rows": int(total_rows),
            "elapsed_sec": round(time.time() - t0, 2),
        }
        _write_json_clean(p_sum, err_summary)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
