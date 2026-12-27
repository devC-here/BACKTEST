#!/usr/bin/env python3
"""
Plan 3: Higher ATR-to-Spread Non-FX Multi-Asset Miner & Holdout Certifier
(`ta_edge_sop/four_frontiers/plan3_multiasset_miner.py`)
=========================================================================
Covers 6 higher ATR-to-spread non-FX assets (strictly excluding USDJPY,
USATECHIDXUSD, NSXUSD):
  - Metals  : XAUUSD, XAGUSD
  - Energy  : WTIUSD, BCOUSD
  - Indices : SPXUSD, UKXGBP

Architecture:
  1. Runtime registration of the 6 non-FX specs into module-local ASSET_SPECS
     and in-process injection into `tick_engine.core.config` (`PIP_SIZES`,
     `PIP_VALUES_USD`) & `ta_edge_sop.ta_core.DEFAULT_SPREAD_LIMITS` without
     modifying `tick_engine/core/engine.py`.
  2. Universal streaming raw-tick ingestion (`Path("/kaggle/input").rglob(...)`)
     with magic-byte detection (gzip, zip, lzma, bz2, plain CSV), HistData
     (`YYYYMMDD HHMMSSNNN,bid,ask,vol`, comma/semicolon) & MT5 (`<DATE>\\t<TIME>`)
     parsers, quote sanitization (`ask >= bid`, conservative spread floor), and
     O(1)-RAM week bucketing into `/tmp/multiasset_ticks/<SYM>/week_XXXX.parquet`.
  3. Centered 67%/33% 6-way split (`Seg 0: 0..16.7%`, `Seg 1: 16.7..33.3%`,
     `Holdout_EraA: 33.3..50.0%`, `Holdout_EraB: 50.0..66.7%`,
     `Seg 2: 66.7..83.3%`, `Seg 3: 83.3..100%`) with strict Holdout quarantine.
  4. 24 causal families (`18` existing `TA/SE/SW/MR/KX/QX/VX` + `6` new `CM_01..CM_06`)
     across `M60, M120, M240`, PyTorch CUDA batched tensor pre-screening,
     and `2X/3X` composites over `<20%`-overlap Discovery survivors
     (`max 12` standalone + `8` composites = up to `20` Holdout finalists/asset).
  5. Gate-0 truncation causality smoke check (`0` violations required) + blind
     raw-tick Holdout (`Holdout_EraA` & `Holdout_EraB`) via `run_matching_loop`
     (`enforce_subsequent_tick=True`) at `1.0x` and `1.30x` spread + `stress_slip`,
     plus extra `modern_2023_2025_oos` blind evaluation for certified `XAUUSD` finalists.
"""
from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import bz2
from concurrent.futures import ProcessPoolExecutor
import gzip
import io
import json
import lzma
import multiprocessing as mp
import re
import shutil
import sys
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Any, BinaryIO, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from tick_engine.core.causal_bars import (  # noqa: E402
    align_htf_to_ltf,
    build_causal_time_bars,
    compute_prior_week_pivots,
    get_session_dates,
    get_session_hours,
    resample_causal_bars,
)
from tick_engine.core.dataloader import load_ticks  # noqa: E402
from tick_engine.core.engine import TICK_DTYPE, run_matching_loop  # noqa: E402
from ta_edge_sop.lib import (  # noqa: E402
    cartesian_grid,
    dispatch_family_signals,
    garman_klass_vol,
    kalman_1d,
    session_mask,
    shift_past,
    weekly_open_series,
)
from ta_edge_sop.ta_core import (  # noqa: E402
    CERTIFIED_TIERS,
    _calc_stats,
    _max_dd_pct,
    _sim_segment_bars_with_sl,
    adx,
    atr,
    build_dynamic_exit_signals_v3,
    compute_account_metrics,
    donchian_prev,
    ema,
    er,
    grade_dual_era_viability,
    rolling_max,
    rolling_min,
    sma,
    smoke_test_rendered_strategy,
)
from ta_edge_sop.intraday_families_10yr import (  # noqa: E402
    FAMILY_NAMES as BASE_FAMILY_NAMES,
    _causal_session_box,
    _causal_session_vwap,
    _exit_flags_from_mode,
    _merge_composite_m15_kernel_v2,
    build_family_grid,
    compute_family_raw_entries,
    precompute_family_indicators,
)


# ==============================================================================
# 1. Asset Specifications, Guardrails & Runtime Registration
# ==============================================================================
EXCLUDED_ASSETS: frozenset[str] = frozenset({"USDJPY", "USATECHIDXUSD", "NSXUSD"})

PLAN3_WAVE1_ASSETS: Tuple[str, ...] = (
    "XAUUSD",
    "XAGUSD",
    "WTIUSD",
    "BCOUSD",
    "SPXUSD",
    "UKXGBP",
)

PLAN3_WAVE2_ASSETS: Tuple[str, ...] = (
    "UDXUSD",
    "GRXEUR",
    "JPXJPY",
    "FRXEUR",
    "ETXEUR",
    "HKXHKD",
)

PLAN3_ASSETS: Tuple[str, ...] = PLAN3_WAVE1_ASSETS + PLAN3_WAVE2_ASSETS

ASSET_SPECS: Dict[str, Dict[str, Any]] = {
    "XAUUSD": {
        "symbol": "XAUUSD",
        "asset_class": "METALS",
        "datasets": [
            "sheldonrobinson/histdata-forex-xauusd",
            "feriandanaputra/comprehensive-xauusd-historical-price-data",
        ],
        "pip_size": 0.10,
        "pip_val_usd": 10.0,
        "max_spread": 10.0,
        "base_slip": 0.50,
        "stress_slip": 1.00,
        "comm_usd": 4.0,
        "target_risk_usd": 75.0,
        "min_lot": 0.01,
        "max_lot": 2.00,
        "max_sl_pips": 1200.0,
        "spread_floor_pips": 0.50,
    },
    "XAGUSD": {
        "symbol": "XAGUSD",
        "asset_class": "METALS",
        "datasets": ["sheldonrobinson/histdata-forex-xagusd"],
        "pip_size": 0.01,
        "pip_val_usd": 50.0,
        "max_spread": 8.0,
        "base_slip": 0.40,
        "stress_slip": 0.80,
        "comm_usd": 4.0,
        "target_risk_usd": 75.0,
        "min_lot": 0.01,
        "max_lot": 2.00,
        "max_sl_pips": 300.0,
        "spread_floor_pips": 0.50,
    },
    "WTIUSD": {
        "symbol": "WTIUSD",
        "asset_class": "ENERGY",
        "datasets": ["sheldonrobinson/histdata-commodities-wtiusd"],
        "pip_size": 0.01,
        "pip_val_usd": 10.0,
        "max_spread": 8.0,
        "base_slip": 0.50,
        "stress_slip": 1.00,
        "comm_usd": 4.0,
        "target_risk_usd": 75.0,
        "min_lot": 0.01,
        "max_lot": 2.00,
        "max_sl_pips": 1000.0,
        "spread_floor_pips": 0.50,
    },
    "BCOUSD": {
        "symbol": "BCOUSD",
        "asset_class": "ENERGY",
        "datasets": ["sheldonrobinson/histdata-commodities-bcousd"],
        "pip_size": 0.01,
        "pip_val_usd": 10.0,
        "max_spread": 8.0,
        "base_slip": 0.50,
        "stress_slip": 1.00,
        "comm_usd": 4.0,
        "target_risk_usd": 75.0,
        "min_lot": 0.01,
        "max_lot": 2.00,
        "max_sl_pips": 1000.0,
        "spread_floor_pips": 0.50,
    },
    "SPXUSD": {
        "symbol": "SPXUSD",
        "asset_class": "INDICES",
        "datasets": ["sheldonrobinson/histdata-indices-spxusd"],
        "pip_size": 0.10,
        "pip_val_usd": 1.0,
        "max_spread": 8.0,
        "base_slip": 0.80,
        "stress_slip": 1.50,
        "comm_usd": 4.0,
        "target_risk_usd": 75.0,
        "min_lot": 0.01,
        "max_lot": 2.00,
        "max_sl_pips": 2500.0,
        "spread_floor_pips": 1.00,
    },
    "UKXGBP": {
        "symbol": "UKXGBP",
        "asset_class": "INDICES",
        "datasets": ["sheldonrobinson/histdata-indices-ukxgbp"],
        "pip_size": 0.10,
        "pip_val_usd": 1.0,
        "max_spread": 50.0,
        "base_slip": 0.80,
        "stress_slip": 1.50,
        "comm_usd": 4.0,
        "target_risk_usd": 75.0,
        "min_lot": 0.01,
        "max_lot": 2.00,
        "max_sl_pips": 2500.0,
        "spread_floor_pips": 1.50,
    },
    "UDXUSD": {
        "symbol": "UDXUSD",
        "asset_class": "FX_INDEX",
        "datasets": ["sheldonrobinson/histdata-indices-udxusd"],
        "pip_size": 0.01,
        "pip_val_usd": 10.0,
        "max_spread": 5.0,
        "base_slip": 0.35,
        "stress_slip": 0.70,
        "comm_usd": 4.0,
        "target_risk_usd": 75.0,
        "min_lot": 0.01,
        "max_lot": 2.00,
        "max_sl_pips": 800.0,
        "spread_floor_pips": 0.50,
    },
    "GRXEUR": {
        "symbol": "GRXEUR",
        "asset_class": "INDICES",
        "datasets": ["sheldonrobinson/histdata-indices-grxeur"],
        "pip_size": 0.10,
        "pip_val_usd": 1.10,
        "max_spread": 12.0,
        "base_slip": 0.80,
        "stress_slip": 1.50,
        "comm_usd": 4.0,
        "target_risk_usd": 75.0,
        "min_lot": 0.01,
        "max_lot": 2.00,
        "max_sl_pips": 4000.0,
        "spread_floor_pips": 1.50,
    },
    "JPXJPY": {
        "symbol": "JPXJPY",
        "asset_class": "INDICES",
        "datasets": ["sheldonrobinson/histdata-indices-jpxjpy"],
        "pip_size": 1.0,
        "pip_val_usd": 0.70,
        "max_spread": 15.0,
        "base_slip": 1.00,
        "stress_slip": 2.00,
        "comm_usd": 4.0,
        "target_risk_usd": 75.0,
        "min_lot": 0.01,
        "max_lot": 2.00,
        "max_sl_pips": 3500.0,
        "spread_floor_pips": 2.00,
    },
    "FRXEUR": {
        "symbol": "FRXEUR",
        "asset_class": "INDICES",
        "datasets": ["sheldonrobinson/histdata-indices-frxeur"],
        "pip_size": 0.10,
        "pip_val_usd": 1.10,
        "max_spread": 18.0,
        "base_slip": 0.80,
        "stress_slip": 1.50,
        "comm_usd": 4.0,
        "target_risk_usd": 75.0,
        "min_lot": 0.01,
        "max_lot": 2.00,
        "max_sl_pips": 3000.0,
        "spread_floor_pips": 1.00,
    },
    "ETXEUR": {
        "symbol": "ETXEUR",
        "asset_class": "INDICES",
        "datasets": ["sheldonrobinson/histdata-indices-etxeur"],
        "pip_size": 0.10,
        "pip_val_usd": 1.10,
        "max_spread": 10.0,
        "base_slip": 0.80,
        "stress_slip": 1.50,
        "comm_usd": 4.0,
        "target_risk_usd": 75.0,
        "min_lot": 0.01,
        "max_lot": 2.00,
        "max_sl_pips": 2500.0,
        "spread_floor_pips": 1.00,
    },
    "HKXHKD": {
        "symbol": "HKXHKD",
        "asset_class": "INDICES",
        "datasets": ["sheldonrobinson/histdata-indices-hkxhkd"],
        "pip_size": 1.0,
        "pip_val_usd": 1.28,
        "max_spread": 15.0,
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

EXISTING_18_FAMILIES: Tuple[str, ...] = (
    "TA_01", "TA_03", "TA_12", "TA_14", "TA_15", "TA_17", "TA_19",
    "SE_01", "SE_02", "SE_08",
    "SW_01", "SW_03", "SW_04",
    "MR_01",
    "KX_01", "KX_03",
    "QX_01", "VX_02",
)

CM_FAMILY_NAMES: Dict[str, str] = {
    "CM_01": "LONDON_FIX_COMEX_NYMEX_PIT_IMPULSE",
    "CM_02": "CASH_INDEX_PIT_OPENING_RANGE_BREAK",
    "CM_03": "SESSION_GAP_TRAP_CONTINUATION",
    "CM_04": "GK_VOL_COMPRESSION_CHANDELIER_TREND",
    "CM_05": "WEEKLY_ANCHOR_EXTREME_SWITCH",
    "CM_06": "INTRADAY_VWAP_RECLAIM_ADX_FILTER",
    "CM_07": "CASH_CLOSE_REOPEN_GAP_RECLAIM",
    "CM_08": "VOL_TERM_STRUCTURE_IGNITION",
    "CM_09": "MULTIDAY_CHANDELIER_PULLBACK_CONT",
    "CM_10": "WEEKLY_ANCHOR_KALMAN_SWITCH",
}

PLAN3_FAMILY_NAMES: Dict[str, str] = {
    **{f: BASE_FAMILY_NAMES.get(f, f) for f in EXISTING_18_FAMILIES},
    **CM_FAMILY_NAMES,
}

PLAN3_WAVE1_FAMILIES: Tuple[str, ...] = EXISTING_18_FAMILIES + (
    "CM_01", "CM_02", "CM_03", "CM_04", "CM_05", "CM_06",
)
PLAN3_ALL_FAMILIES: Tuple[str, ...] = EXISTING_18_FAMILIES + tuple(CM_FAMILY_NAMES.keys())
DEFAULT_TIMEFRAMES: Tuple[int, ...] = (60, 120, 240)
WAVE2_TIMEFRAMES: Tuple[int, ...] = (60, 120, 180, 240)
WARMUP_PREV_WEEKS: int = 4


def register_multiasset_specs() -> Dict[str, Dict[str, Any]]:
    """
    Registers Plan 3 asset specs in-process into `tick_engine.core.config`
    and `ta_edge_sop.ta_core` without touching protected engine files on disk.
    """
    import tick_engine.core.config as te_cfg
    import ta_edge_sop.ta_core as ta_core

    for sym, spec in ASSET_SPECS.items():
        if sym in EXCLUDED_ASSETS:
            raise AssertionError(f"Excluded symbol cannot be registered: {sym}")
        ps = float(spec["pip_size"])
        pv = float(spec["pip_val_usd"])
        ms = float(spec["max_spread"])
        te_cfg.PIP_SIZES[sym] = ps
        te_cfg.PIP_VALUES_USD[sym] = pv
        ta_core.PIP_SIZES[sym] = ps
        ta_core.PIP_VALUES_USD[sym] = pv
        ta_core.DEFAULT_SPREAD_LIMITS[sym] = ms
    return ASSET_SPECS


def get_asset_spec(symbol: str) -> Dict[str, Any]:
    sym = str(symbol).strip().upper()
    if sym in EXCLUDED_ASSETS:
        raise ValueError(f"Symbol {sym!r} is strictly excluded by Plan 3 guardrails.")
    if sym not in ASSET_SPECS:
        raise ValueError(f"Unsupported Plan 3 asset {sym!r}. Valid: {PLAN3_ASSETS}")
    register_multiasset_specs()
    return ASSET_SPECS[sym]


def get_asset_friction(symbol: str) -> Tuple[float, float, float]:
    """Returns `(comm_pips, base_slip_pips, stress_slip_pips)` for a Plan 3 asset."""
    spec = get_asset_spec(symbol)
    comm_p = round(float(spec["comm_usd"]) / float(spec["pip_val_usd"]), 4)
    return comm_p, float(spec["base_slip"]), float(spec["stress_slip"])


register_multiasset_specs()


# ==============================================================================
# 2. Universal Raw-Tick Ingestion & Streaming Weekly Parquet Sharder
# ==============================================================================
_CODE_IGNORE_PARTS = frozenset({
    "trd-10yr-code-sync",
    "ta_edge_sop",
    "tick_engine",
    "scripts",
    "deployable_10yr_fleet",
    "v5.0",
    "data_splits",
    ".git",
    "__pycache__",
})

_TICK_EXTENSIONS = frozenset({
    ".csv", ".zg", ".gz", ".zip", ".xz", ".bz2", ".txt", ".tsv", ".parquet", ".pq",
})


def _detect_magic_compression(head: bytes) -> str:
    """Inspects magic bytes to detect gzip, zip, lzma, bz2, or plain text."""
    if head.startswith(b"\x1f\x8b"):
        return "gzip"
    if head.startswith(b"PK\x03\x04") or head.startswith(b"PK\x05\x06"):
        return "zip"
    if head.startswith(b"\xfd7zXZ"):
        return "lzma"
    if head.startswith(b"BZh"):
        return "bz2"
    return "plain"


def _peek_stream_magic(path: Path) -> str:
    with open(path, "rb") as f:
        head = f.read(8)
    return _detect_magic_compression(head)


def _iter_binary_streams(path: Path) -> Iterator[Tuple[str, BinaryIO]]:
    """
    Yields `(name, binary_stream)` for plain text, gzip, lzma, bz2, and zip archives
    based strictly on file magic bytes (never trusting `.csv.zg` extensions blindly).
    """
    kind = _peek_stream_magic(path)
    if kind == "gzip":
        with gzip.open(path, "rb") as gz:
            yield path.name, gz
    elif kind == "lzma":
        with lzma.open(path, "rb") as xz:
            yield path.name, xz
    elif kind == "bz2":
        with bz2.open(path, "rb") as bz:
            yield path.name, bz
    elif kind == "zip":
        with zipfile.ZipFile(path, "r") as zf:
            for info in sorted(zf.infolist(), key=lambda i: i.filename):
                if info.is_dir():
                    continue
                low = info.filename.lower()
                if low.endswith((".json", ".md", ".pdf", ".png", ".jpg", ".py", ".sh")):
                    continue
                with zf.open(info, "r") as member:
                    head = member.read(8)
                sub_kind = _detect_magic_compression(head)
                with zf.open(info, "r") as member:
                    if sub_kind == "gzip":
                        with gzip.GzipFile(fileobj=member, mode="rb") as gz:
                            yield info.filename, gz
                    elif sub_kind == "lzma":
                        with lzma.LZMAFile(member, mode="rb") as xz:
                            yield info.filename, xz
                    elif sub_kind == "bz2":
                        with bz2.BZ2File(member, mode="rb") as bz:
                            yield info.filename, bz
                    else:
                        yield info.filename, member
    else:
        with open(path, "rb") as f:
            yield path.name, f


def _sniff_text_header_and_sep(bin_stream: BinaryIO) -> Tuple[str, bool, BinaryIO]:
    """Reads initial sample bytes cleanly to sniff delimiter and header presence."""
    raw_head = bin_stream.read(8192)
    if not raw_head:
        return ",", False, io.BytesIO(b"")
    text_sample = raw_head.decode("utf-8", errors="ignore").lstrip("\ufeff")
    first_line = ""
    for line in text_sample.splitlines():
        s = line.strip()
        if s:
            first_line = s
            break
    if "\t" in first_line:
        sep = "\t"
    elif ";" in first_line:
        sep = ";"
    else:
        sep = ","
    has_header = any(ch.isalpha() for ch in first_line)

    class _ChainStream(io.RawIOBase):
        def __init__(self, prefix: bytes, tail: BinaryIO) -> None:
            self._buf = prefix
            self._pos = 0
            self._tail = tail

        def readable(self) -> bool:
            return True

        def read(self, size: int = -1) -> bytes:
            if self._pos < len(self._buf):
                if size is None or size < 0:
                    rem = self._buf[self._pos :]
                    self._pos = len(self._buf)
                    return rem + self._tail.read()
                end = min(len(self._buf), self._pos + size)
                chunk = self._buf[self._pos : end]
                self._pos = end
                if len(chunk) < size:
                    chunk += self._tail.read(size - len(chunk))
                return chunk
            return self._tail.read(size)

        def readinto(self, b: bytearray) -> int:
            data = self.read(len(b))
            n = len(data)
            b[:n] = data
            return n

    return sep, has_header, io.BufferedReader(_ChainStream(raw_head, bin_stream))


def _parse_datetime_series_to_ms(series: pd.Series) -> np.ndarray:
    """
    Parses HistData (`YYYYMMDD HHMMSSNNN`), MT5 (`YYYY.MM.DD HH:MM:SS.fff`), ISO,
    or numeric Unix epochs into strictly UTC epoch milliseconds (`int64`), handling
    both Pandas 2.x (`ns`) and Pandas 3.x (`us`) datetime dtypes identically.
    """
    if pd.api.types.is_numeric_dtype(series):
        vals = pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float64)
        valid = np.isfinite(vals)
        out = np.full(len(vals), -1, dtype=np.int64)
        if np.any(valid):
            v = vals[valid].astype(np.int64)
            med = float(np.median(np.abs(v)))
            if med < 100_000_000_000:
                out[valid] = v * 1000
            elif med > 100_000_000_000_000:
                out[valid] = v // 1_000_000
            else:
                out[valid] = v
        return out

    s = series.astype(str).str.strip()
    non_empty = s[s.str.len() > 0]
    if non_empty.empty:
        return np.empty(0, dtype=np.int64)

    sample = str(non_empty.iloc[0])
    dt: Optional[pd.Series] = None
    # HistData compact format: YYYYMMDD HHMMSSNNN or YYYYMMDD HHMMSS
    if len(sample) >= 15 and sample[:8].isdigit() and sample[8] == " ":
        has_ms = any(len(x) > 15 for x in non_empty.iloc[:8])
        fmt = "%Y%m%d %H%M%S%f" if has_ms else "%Y%m%d %H%M%S"
        try:
            dt = pd.to_datetime(s, format=fmt, utc=True, errors="coerce")
        except Exception:
            dt = None
    elif "." in sample[:10] and ":" in sample:
        has_ms = "." in sample[10:]
        fmt = "%Y.%m.%d %H:%M:%S.%f" if has_ms else "%Y.%m.%d %H:%M:%S"
        try:
            dt = pd.to_datetime(s, format=fmt, utc=True, errors="coerce")
        except Exception:
            dt = None

    if dt is None or dt.isna().all():
        dt = pd.to_datetime(s, utc=True, format="mixed", errors="coerce")

    na_mask = dt.isna().to_numpy()
    ts_ms = np.full(len(dt), -1, dtype=np.int64)
    if not np.all(na_mask):
        valid_dt = dt[~na_mask].dt.tz_localize(None).dt.as_unit("ms").astype("int64")
        ts_ms[~na_mask] = valid_dt.to_numpy(dtype=np.int64)
    return ts_ms


def sanitize_ticks(
    ts: np.ndarray,
    bid: np.ndarray,
    ask: np.ndarray,
    symbol: str,
) -> np.ndarray:
    """
    Cleans raw quotes (`NaN`/`<=0` dropped, extreme inverted prints dropped,
    minor crossed quotes normalized to `ask >= bid`, and sub-floor/zero spreads
    padded symmetrically around mid with `spec["spread_floor_pips"]`).
    """
    spec = get_asset_spec(symbol)
    ps = float(spec["pip_size"])
    floor_px = float(spec["spread_floor_pips"]) * ps

    ts_arr = np.asarray(ts, dtype=np.int64)
    b_arr = np.asarray(bid, dtype=np.float64)
    a_arr = np.asarray(ask, dtype=np.float64)

    valid = (
        (ts_arr > 0)
        & np.isfinite(b_arr)
        & np.isfinite(a_arr)
        & (b_arr > 0.0)
        & (a_arr > 0.0)
    )
    if not np.any(valid):
        return np.empty(0, dtype=TICK_DTYPE)

    ts_arr = ts_arr[valid]
    b_arr = b_arr[valid]
    a_arr = a_arr[valid]

    # Drop wildly corrupt crossed prints; normalize minor crossed ticks
    max_cross = np.maximum(50.0 * ps, 0.02 * b_arr)
    not_corrupt = (b_arr - a_arr) <= max_cross
    if not np.all(not_corrupt):
        ts_arr = ts_arr[not_corrupt]
        b_arr = b_arr[not_corrupt]
        a_arr = a_arr[not_corrupt]

    if len(ts_arr) == 0:
        return np.empty(0, dtype=TICK_DTYPE)

    lo = np.minimum(b_arr, a_arr)
    hi = np.maximum(b_arr, a_arr)
    sp_px = hi - lo
    need_floor = sp_px < floor_px
    if np.any(need_floor):
        mid = 0.5 * (lo[need_floor] + hi[need_floor])
        lo[need_floor] = mid - 0.5 * floor_px
        hi[need_floor] = mid + 0.5 * floor_px

    out = np.empty(len(ts_arr), dtype=TICK_DTYPE)
    out["timestamp"] = ts_arr
    out["bid"] = lo
    out["ask"] = hi
    return out


def _normalize_col_key(col: Any) -> str:
    return re.sub(r"[^a-z0-9]", "", str(col).strip().lower())


def _parse_tick_df_chunk(df: pd.DataFrame, has_header: bool, symbol: str) -> np.ndarray:
    if df is None or df.empty:
        return np.empty(0, dtype=TICK_DTYPE)

    if has_header:
        col_map: Dict[str, Any] = {_normalize_col_key(c): c for c in df.columns}
        date_col = next((col_map[k] for k in ("date", "dt") if k in col_map), None)
        time_col = next((col_map[k] for k in ("time", "tm") if k in col_map), None)
        dt_col = next((col_map[k] for k in ("timestamp", "datetime", "timems", "epoch", "utc", "gmt") if k in col_map), None)

        bid_col = next((col_map[k] for k in ("bid", "bidprice", "closebid", "b", "pricebid") if k in col_map), None)
        ask_col = next((col_map[k] for k in ("ask", "askprice", "closeask", "a", "priceask") if k in col_map), None)
        # Skip OHLC bar files that lack bid/ask quotes
        if bid_col is None and ask_col is None and {"open", "high", "low", "close"}.issubset(col_map):
            return np.empty(0, dtype=TICK_DTYPE)
        if bid_col is None and ask_col is None:
            last_col = next((col_map[k] for k in ("last", "price") if k in col_map), None)
        else:
            last_col = next((col_map[k] for k in ("last", "close", "price") if k in col_map), None)

        if date_col is not None and time_col is not None:
            dt_series = df[date_col].astype(str).str.strip() + " " + df[time_col].astype(str).str.strip()
        elif dt_col is not None:
            dt_series = df[dt_col]
        elif date_col is not None:
            dt_series = df[date_col]
        elif time_col is not None:
            dt_series = df[time_col]
        else:
            dt_series = df.iloc[:, 0]

        ts_ms = _parse_datetime_series_to_ms(dt_series)

        if bid_col is not None and ask_col is not None:
            bid = pd.to_numeric(df[bid_col], errors="coerce").to_numpy(dtype=np.float64)
            ask = pd.to_numeric(df[ask_col], errors="coerce").to_numpy(dtype=np.float64)
        elif last_col is not None:
            last = pd.to_numeric(df[last_col], errors="coerce").to_numpy(dtype=np.float64)
            bid = last.copy()
            ask = last.copy()
        else:
            return np.empty(0, dtype=TICK_DTYPE)

        if last_col is not None:
            last_v = pd.to_numeric(df[last_col], errors="coerce").to_numpy(dtype=np.float64)
            valid_last = np.isfinite(last_v) & (last_v > 0.0)
            bad_b = (~np.isfinite(bid) | (bid <= 0.0)) & valid_last
            bad_a = (~np.isfinite(ask) | (ask <= 0.0)) & valid_last
            if np.any(bad_b):
                bid[bad_b] = last_v[bad_b]
            if np.any(bad_a):
                ask[bad_a] = last_v[bad_a]
    else:
        ncols = df.shape[1]
        if ncols < 3:
            return np.empty(0, dtype=TICK_DTYPE)
        # Support both `dt, bid, ask[, vol]` and `date, time, bid, ask[, vol]`
        c0_s = str(df.iloc[0, 0]).strip()
        if ncols >= 4 and len(c0_s) <= 10 and (":" in str(df.iloc[0, 1]) or len(str(df.iloc[0, 1]).strip()) >= 6):
            # Check if col 1 looks like time rather than float price
            c1_s = str(df.iloc[0, 1]).strip()
            if ":" in c1_s or (c1_s.isdigit() and len(c1_s) in (6, 9)):
                dt_series = df.iloc[:, 0].astype(str).str.strip() + " " + df.iloc[:, 1].astype(str).str.strip()
                bid_idx, ask_idx = 2, 3
            else:
                dt_series = df.iloc[:, 0]
                bid_idx, ask_idx = 1, 2
        else:
            dt_series = df.iloc[:, 0]
            bid_idx, ask_idx = 1, 2

        ts_ms = _parse_datetime_series_to_ms(dt_series)
        bid = pd.to_numeric(df.iloc[:, bid_idx], errors="coerce").to_numpy(dtype=np.float64)
        ask = pd.to_numeric(df.iloc[:, ask_idx], errors="coerce").to_numpy(dtype=np.float64)

    return sanitize_ticks(ts_ms, bid, ask, symbol)


def _iter_ticks_from_file(
    path: Path,
    symbol: str,
    chunksize: int = 500_000,
) -> Iterator[np.ndarray]:
    """Streams cleaned `TICK_DTYPE` chunks from parquet or any compressed/plain CSV."""
    suf = path.suffix.lower()
    if suf in (".parquet", ".pq"):
        pf = pq.ParquetFile(str(path))
        for rg_i in range(pf.num_row_groups):
            tbl = pf.read_row_group(rg_i)
            df = tbl.to_pandas()
            ticks = _parse_tick_df_chunk(df, has_header=True, symbol=symbol)
            if len(ticks) > 0:
                yield ticks
        return

    for _, bin_stream in _iter_binary_streams(path):
        sep, has_header, chained = _sniff_text_header_and_sep(bin_stream)
        peek = chained.peek(1)
        if not peek:
            continue
        reader = pd.read_csv(
            chained,
            sep=sep,
            header=0 if has_header else None,
            chunksize=chunksize,
            dtype=str,
            on_bad_lines="skip",
            low_memory=True,
        )
        for df_chunk in reader:
            ticks = _parse_tick_df_chunk(df_chunk, has_header=has_header, symbol=symbol)
            if len(ticks) > 0:
                yield ticks


def discover_asset_tick_files(
    symbol: str,
    input_root: Path = Path("/kaggle/input"),
) -> Tuple[List[Path], List[Path]]:
    """
    Discovers raw tick files via `rglob` under `input_root`.
    Returns `(main_files, modern_2023_2025_files)` for `symbol`, strictly ignoring
    code-sync/FX/excluded directories.
    """
    spec = get_asset_spec(symbol)
    sym = spec["symbol"]
    if not input_root.exists():
        return [], []

    ds_slugs = [d.split("/", 1)[1].lower() for d in spec["datasets"]]
    modern_slug = "comprehensive-xauusd-historical-price-data"

    cand_files: List[Path] = []
    for p in sorted(input_root.rglob("*")):
        if not p.is_file():
            continue
        parts_low = {pt.lower() for pt in p.parts}
        if parts_low & _CODE_IGNORE_PARTS:
            continue
        if any(ex.lower() in p.as_posix().lower() for ex in EXCLUDED_ASSETS):
            continue
        suf = p.suffix.lower()
        name_low = p.name.lower()
        if suf not in _TICK_EXTENSIONS and not name_low.endswith(".csv.zg"):
            continue
        cand_files.append(p)

    # Filter to files matching the requested asset's dataset/symbol if multiple datasets exist
    matched: List[Path] = []
    for p in cand_files:
        p_low = p.as_posix().lower()
        if any(slug in p_low for slug in ds_slugs) or sym.lower() in p_low:
            matched.append(p)
    if not matched:
        # Fallback when input_root itself is a single asset directory (e.g., local test dir)
        matched = cand_files

    main_files: List[Path] = []
    modern_files: List[Path] = []
    for p in matched:
        p_low = p.as_posix().lower()
        n_low = p.name.lower()
        is_modern = (
            sym == "XAUUSD"
            and (
                modern_slug in p_low
                or "modern_2023" in p_low
                or bool(re.search(r"xauusd[_-]?202[345]", n_low))
            )
        )
        if is_modern:
            modern_files.append(p)
        else:
            main_files.append(p)
    # If XAUUSD modern_files contains explicit 2023/2024/2025 tick CSVs, prioritize those
    if sym == "XAUUSD" and modern_files:
        yr_modern = [p for p in modern_files if re.search(r"202[345]", p.name)]
        if yr_modern:
            modern_files = yr_modern
    return main_files, modern_files


def ingest_files_to_weekly_shards(
    files: Sequence[Path],
    out_dir: Path,
    symbol: str,
    min_ticks_per_week: int = 25,
) -> Dict[str, Any]:
    """
    Streams raw files month-by-month / file-by-file into O(1)-RAM temporary binary
    week buckets, then writes sorted, deduplicated `week_XXXX.parquet` (`TICK_DTYPE`)
    files so peak memory stays well below 4 GB.
    """
    get_asset_spec(symbol)
    out_dir.mkdir(parents=True, exist_ok=True)

    existing_pqs = sorted(out_dir.glob("week_*.parquet"))
    if existing_pqs:
        total_ticks = 0
        start_ms = 0
        end_ms = 0
        for idx_p, wp in enumerate(existing_pqs):
            md = pq.read_metadata(str(wp))
            total_ticks += int(md.num_rows)
            if idx_p == 0:
                t0 = load_ticks(wp)
                if len(t0) > 0:
                    start_ms = int(t0["timestamp"][0])
            if idx_p == len(existing_pqs) - 1:
                t1 = load_ticks(wp)
                if len(t1) > 0:
                    end_ms = int(t1["timestamp"][-1])
        return {
            "symbol": symbol,
            "week_count": len(existing_pqs),
            "total_ticks": total_ticks,
            "start_ms": start_ms,
            "end_ms": end_ms,
            "shard_dir": str(out_dir),
            "cached": True,
        }

    bucket_dir = out_dir / "_raw_buckets"
    if bucket_dir.exists():
        shutil.rmtree(bucket_dir, ignore_errors=True)
    bucket_dir.mkdir(parents=True, exist_ok=True)

    week_ms = 7 * 86_400_000
    epoch_align_ms = 3 * 86_400_000  # align buckets to Monday 00:00 UTC

    for fp in sorted(files):
        try:
            for ticks in _iter_ticks_from_file(fp, symbol):
                if len(ticks) == 0:
                    continue
                wk_buckets = (ticks["timestamp"] + epoch_align_ms) // week_ms
                uniq_wks, inv = np.unique(wk_buckets, return_inverse=True)
                if len(uniq_wks) == 1:
                    bpath = bucket_dir / f"wk_{int(uniq_wks[0]):06d}.bin"
                    with open(bpath, "ab") as bf:
                        bf.write(np.ascontiguousarray(ticks, dtype=TICK_DTYPE).tobytes())
                else:
                    for ui, wk_id in enumerate(uniq_wks):
                        sub = ticks[inv == ui]
                        bpath = bucket_dir / f"wk_{int(wk_id):06d}.bin"
                        with open(bpath, "ab") as bf:
                            bf.write(np.ascontiguousarray(sub, dtype=TICK_DTYPE).tobytes())
        except Exception as exc:
            print(f"  [INGEST WARN] {symbol} {fp.name}: {exc}", flush=True)

    bucket_files = sorted(bucket_dir.glob("wk_*.bin"))
    seq = 0
    total_ticks = 0
    start_ms = 0
    end_ms = 0

    for bf_path in bucket_files:
        arr = np.fromfile(str(bf_path), dtype=TICK_DTYPE)
        bf_path.unlink(missing_ok=True)
        if len(arr) < min_ticks_per_week:
            continue
        if len(arr) > 1 and not np.all(arr["timestamp"][1:] >= arr["timestamp"][:-1]):
            order = np.argsort(arr["timestamp"], kind="mergesort")
            arr = arr[order]
        if len(arr) > 1:
            keep = np.empty(len(arr), dtype=bool)
            keep[0] = True
            keep[1:] = (
                (arr["timestamp"][1:] != arr["timestamp"][:-1])
                | (arr["bid"][1:] != arr["bid"][:-1])
                | (arr["ask"][1:] != arr["ask"][:-1])
            )
            if not np.all(keep):
                arr = arr[keep]
        if len(arr) < min_ticks_per_week:
            continue

        seq += 1
        wp = out_dir / f"week_{seq:04d}.parquet"
        tbl = pa.table({
            "timestamp": pa.array(arr["timestamp"], type=pa.int64()),
            "bid": pa.array(arr["bid"], type=pa.float64()),
            "ask": pa.array(arr["ask"], type=pa.float64()),
        })
        tmp_wp = wp.with_suffix(".parquet.tmp")
        pq.write_table(tbl, str(tmp_wp), compression="zstd")
        tmp_wp.replace(wp)

        total_ticks += len(arr)
        if start_ms == 0:
            start_ms = int(arr["timestamp"][0])
        end_ms = int(arr["timestamp"][-1])

    shutil.rmtree(bucket_dir, ignore_errors=True)
    return {
        "symbol": symbol,
        "week_count": seq,
        "total_ticks": total_ticks,
        "start_ms": start_ms,
        "end_ms": end_ms,
        "shard_dir": str(out_dir),
        "cached": False,
    }


def _find_week_parquet(shard_dir: Path, week_num: int) -> Optional[Path]:
    for pat in (
        f"week_{week_num:04d}.parquet",
        f"week_{week_num:03d}.parquet",
        f"week_{week_num:02d}.parquet",
        f"week_{week_num}.parquet",
    ):
        p = shard_dir / pat
        if p.exists():
            return p
    return None


# ==============================================================================
# 3. Centered 67%/33% 6-Way Split & Isolated Discovery M15 Context Builder
# ==============================================================================
def compute_centered_6way_split(total_weeks: int) -> Dict[str, Any]:
    """
    Partitions `1..total_weeks` into the centered 67%/33% 6-way split:
      - Seg 0       :  0.0% .. 16.7% (Discovery Era A Part 1)
      - Seg 1       : 16.7% .. 33.3% (Discovery Era A Part 2)
      - Holdout_EraA: 33.3% .. 50.0% (QUARANTINED)
      - Holdout_EraB: 50.0% .. 66.7% (QUARANTINED)
      - Seg 2       : 66.7% .. 83.3% (Discovery Era B Part 1)
      - Seg 3       : 83.3% .. 100.0% (Discovery Era B Part 2)
    """
    if total_weeks < 6:
        raise ValueError(f"Need >= 6 contiguous weeks for 6-way split, got {total_weeks}")

    cuts = [0]
    for k in range(1, 6):
        c = int(round((total_weeks * float(k)) / 6.0))
        c = max(cuts[-1] + 1, min(total_weeks - (6 - k), c))
        cuts.append(c)
    cuts.append(total_weeks)

    weeks = list(range(1, total_weeks + 1))
    seg0 = weeks[cuts[0] : cuts[1]]
    seg1 = weeks[cuts[1] : cuts[2]]
    hold_a = weeks[cuts[2] : cuts[3]]
    hold_b = weeks[cuts[3] : cuts[4]]
    seg2 = weeks[cuts[4] : cuts[5]]
    seg3 = weeks[cuts[5] : cuts[6]]

    disc_set = set(seg0 + seg1 + seg2 + seg3)
    hold_set = set(hold_a + hold_b)
    assert disc_set.isdisjoint(hold_set), "Holdout leakage inside 6-way split!"
    assert len(disc_set) + len(hold_set) == total_weeks

    return {
        "total_weeks": total_weeks,
        "seg0": seg0,
        "seg1": seg1,
        "holdout_a": hold_a,
        "holdout_b": hold_b,
        "seg2": seg2,
        "seg3": seg3,
        "discovery_weeks": seg0 + seg1 + seg2 + seg3,
        "holdout_weeks": hold_a + hold_b,
    }


def compute_multiasset_week_end(
    bms: np.ndarray,
    c_dow: np.ndarray,
    c_hr: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Multi-asset weekend/holiday boundary detector: uses `fri_close` (`c_dow==4 & c_hr>=20`
    or weekend) plus backward gaps `> 36h` so overnight equity-index/commodity session pauses
    (e.g. UKXGBP 10-14h overnight close) do NOT trigger false daily force-exits!
    """
    fri_close = (((c_dow == 4) & (c_hr >= 20)) | (c_dow >= 5)).astype(np.uint8)
    gap_reset = np.zeros(len(bms), dtype=np.uint8)
    if len(bms) > 1:
        gap_reset[1:] = ((bms[1:] - bms[:-1]) > 36 * 3600_000).astype(np.uint8)
    week_end = np.maximum(fri_close, gap_reset).astype(np.uint8)
    return fri_close, week_end


def _build_disc_week_m15_task(
    args: Tuple[str, float, float, int, int, int, Tuple[int, ...]]
) -> Optional[pd.DataFrame]:
    pq_str, ps, sp_floor, raw_wk, seg_id, era_id, hold_tuple = args
    if raw_wk in hold_tuple:
        raise AssertionError(f"Holdout leakage blocked in Discovery M15 builder: week {raw_wk}")
    ticks = load_ticks(Path(pq_str))
    if len(ticks) == 0:
        return None
    bars = build_causal_time_bars(ticks, timeframe_min=15, pip_size=ps)
    if bars.empty:
        return None
    bars["spread_pips"] = np.maximum(bars["spread_pips"].to_numpy(np.float64), float(sp_floor))
    bars["week_num"] = np.int32(raw_wk)
    bars["seg_id"] = np.int8(seg_id)
    bars["era_id"] = np.int8(era_id)
    return bars


def build_multiasset_disc_m15_cache(
    symbol: str,
    shard_dir: Path,
    split: Dict[str, Any],
    out_pq: Path,
    workers: int = 2,
) -> Path:
    """Builds or returns `<SYM>_disc_m15.parquet` strictly from Discovery weeks `Seg 0..3`."""
    if out_pq.exists():
        df_chk = pd.read_parquet(out_pq, columns=["week_num"])
        hold_set = set(split["holdout_weeks"])
        if df_chk["week_num"].isin(hold_set).any():
            raise AssertionError(f"Cached {out_pq} contains Holdout weeks!")
        return out_pq

    spec = get_asset_spec(symbol)
    ps = float(spec["pip_size"])
    sp_floor = float(spec["spread_floor_pips"])
    hold_tuple = tuple(int(w) for w in split["holdout_weeks"])

    tasks: List[Tuple[str, float, float, int, int, int, Tuple[int, ...]]] = []
    for seg_id, era_id, wk_list in (
        (0, 0, split["seg0"]),
        (1, 0, split["seg1"]),
        (2, 1, split["seg2"]),
        (3, 1, split["seg3"]),
    ):
        for w in wk_list:
            wp = _find_week_parquet(shard_dir, int(w))
            if wp is not None:
                tasks.append((str(wp), ps, sp_floor, int(w), seg_id, era_id, hold_tuple))

    if not tasks:
        raise RuntimeError(f"No Discovery weekly parquets found in {shard_dir} for {symbol}")

    parts: List[pd.DataFrame] = []
    n_w = min(max(1, int(workers)), 4)
    if n_w == 1 or len(tasks) <= 8:
        for t in tasks:
            res = _build_disc_week_m15_task(t)
            if res is not None and not res.empty:
                parts.append(res)
    else:
        with ProcessPoolExecutor(max_workers=n_w, mp_context=mp.get_context("spawn")) as pool:
            for res in pool.map(_build_disc_week_m15_task, tasks, chunksize=4):
                if res is not None and not res.empty:
                    parts.append(res)

    if not parts:
        raise RuntimeError(f"No Discovery M15 bars generated for {symbol}")

    full = pd.concat(parts).sort_index()
    assert not full["week_num"].isin(hold_tuple).any(), f"Holdout leakage detected for {symbol}!"
    out_pq.parent.mkdir(parents=True, exist_ok=True)
    tmp_pq = out_pq.with_suffix(".parquet.tmp")
    full.to_parquet(tmp_pq, compression="zstd")
    tmp_pq.replace(out_pq)
    return out_pq


def _build_multiasset_segment_context(
    seg_bars: pd.DataFrame,
    symbol: str,
    tf_min: int,
    seg_id: int,
    era_id: int,
    seg_years: float,
    base_tf: int = 15,
) -> Dict[str, Any]:
    spec = get_asset_spec(symbol)
    ps = float(spec["pip_size"])
    sp_floor = float(spec["spread_floor_pips"])

    seg = seg_bars.copy()
    if not isinstance(seg.index, pd.DatetimeIndex):
        seg.index = pd.to_datetime(seg["close_time_ms"], unit="ms")
    seg.index = seg.index.as_unit("ms")
    seg = seg.sort_index()

    if tf_min == base_tf:
        bars = seg.copy()
    else:
        bars = resample_causal_bars(seg, timeframe_min=tf_min, pip_size=ps)
        wk_aligned = align_htf_to_ltf(bars, seg[["week_num"]])
        bars["week_num"] = wk_aligned["week_num"].ffill().fillna(0).to_numpy(np.int32)

    if bars.empty:
        raise ValueError(f"Empty bars for {symbol} seg_id={seg_id} tf={tf_min}")

    h1_src = bars if tf_min == 60 else resample_causal_bars(seg, timeframe_min=60, pip_size=ps)
    h1_h = h1_src["high"].to_numpy(np.float64)
    h1_l = h1_src["low"].to_numpy(np.float64)
    h1_c = h1_src["close"].to_numpy(np.float64)
    h1_rel_df = pd.DataFrame(
        {"atr_rel": atr(h1_h, h1_l, h1_c, 14) / np.maximum(atr(h1_h, h1_l, h1_c, 50), 1e-9)},
        index=h1_src.index,
    )
    atr_rel_arr = (
        h1_rel_df["atr_rel"].fillna(1.0).to_numpy(np.float64)
        if tf_min == 60
        else align_htf_to_ltf(bars, h1_rel_df)["atr_rel"].fillna(1.0).to_numpy(np.float64)
    )

    h4 = bars if tf_min == 240 else resample_causal_bars(seg, timeframe_min=240, pip_size=ps)
    h4_h = h4["high"].to_numpy(np.float64)
    h4_l = h4["low"].to_numpy(np.float64)
    h4_c = h4["close"].to_numpy(np.float64)
    h4_df = pd.DataFrame(
        {
            "h4_ema20": ema(h4_c, 20),
            "h4_ema50": ema(h4_c, 50),
            "h4_ema90": ema(h4_c, 90),
            "h4_adx14": adx(h4_h, h4_l, h4_c, 14),
            "h4_atr14": np.maximum(atr(h4_h, h4_l, h4_c, 14) / ps, 3.0),
        },
        index=h4.index,
    )
    h4_al = h4_df if tf_min == 240 else align_htf_to_ltf(bars, h4_df)

    o = bars["open"].to_numpy(np.float64)
    h = bars["high"].to_numpy(np.float64)
    l = bars["low"].to_numpy(np.float64)
    c = bars["close"].to_numpy(np.float64)
    sp = np.maximum(bars["spread_pips"].to_numpy(np.float64), sp_floor)
    cm = bars["close_time_ms"].to_numpy(np.int64)
    wks = bars["week_num"].to_numpy(np.int32)

    half_sp = 0.5 * sp * ps
    wick_pad = 0.20 * sp * ps
    bo, bh, bl, bc = o - half_sp, h - half_sp, l - half_sp - wick_pad, c - half_sp
    ao, ah, al, ac = o + half_sp, h + half_sp + wick_pad, l + half_sp, c + half_sp

    o_hr = get_session_hours(bars, tf_min).astype(np.int8)
    c_hr = bars.index.hour.to_numpy(np.int8)
    c_dow = bars.index.dayofweek.to_numpy(np.int8)
    fri_close, week_end = compute_multiasset_week_end(cm, c_dow, c_hr)

    h4_e20 = h4_al["h4_ema20"].to_numpy(np.float64)
    h4_e50 = h4_al["h4_ema50"].to_numpy(np.float64)
    h4_e90 = h4_al["h4_ema90"].to_numpy(np.float64)
    h4_adx = h4_al["h4_adx14"].to_numpy(np.float64)
    h4_atr = h4_al["h4_atr14"].to_numpy(np.float64)
    h4_slope = (h4_e20 - h4_e50) / np.maximum(h4_atr * ps, 1e-9)
    d1_slope = (h4_e20 - h4_e90) / np.maximum(h4_atr * ps, 1e-9)

    return {
        "seg_id": int(seg_id),
        "era_id": int(era_id),
        "years": float(seg_years),
        "symbol": symbol,
        "tf": int(tf_min),
        "ps": ps,
        "n": len(bars),
        "bars": bars,
        "o": o, "h": h, "l": l, "c": c,
        "bo": bo, "bh": bh, "bl": bl, "bc": bc,
        "ao": ao, "ah": ah, "al": al, "ac": ac,
        "sp": sp, "cm": cm, "wks": wks,
        "o_hr": o_hr, "c_hr": c_hr, "c_dow": c_dow,
        "fri_close": fri_close,
        "week_end": week_end,
        "h4_ema20": h4_e20,
        "h4_ema50": h4_e50,
        "h4_ema90": h4_e90,
        "h4_adx14": h4_adx,
        "h4_atr14": h4_atr,
        "h4_bull": np.isfinite(h4_e50) & (h4_e20 > h4_e50),
        "h4_bear": np.isfinite(h4_e50) & (h4_e20 < h4_e50),
        "h4_not_strong_bear": np.isfinite(h4_slope) & (h4_slope >= -0.7),
        "h4_not_strong_bull": np.isfinite(h4_slope) & (h4_slope <= 0.7),
        "d1_bull": np.isfinite(h4_e90) & (h4_e20 > h4_e90),
        "d1_bear": np.isfinite(h4_e90) & (h4_e20 < h4_e90),
        "d1_not_runaway_bear": np.isfinite(d1_slope) & (d1_slope >= -1.1),
        "d1_not_runaway_bull": np.isfinite(d1_slope) & (d1_slope <= 1.1),
        "atr_rel": atr_rel_arr,
        "er20": er(c, 20),
    }


def load_multiasset_tf_segments(
    symbol: str,
    disc_m15_pq: Path,
    split: Dict[str, Any],
    tf_min: int,
) -> List[Dict[str, Any]]:
    """
    Loads Discovery M15 parquet, asserts zero Holdout week leakage, splits strictly into
    isolated segments `Seg 0..3` BEFORE computing any indicators or resampling to `tf_min`.
    """
    sym = get_asset_spec(symbol)["symbol"]
    df = pd.read_parquet(disc_m15_pq)
    hold_set = set(int(w) for w in split["holdout_weeks"])
    if df["week_num"].isin(hold_set).any():
        raise AssertionError(f"Holdout leakage detected in {disc_m15_pq} for {sym}!")

    seg_specs = (
        (0, 0, split["seg0"]),
        (1, 0, split["seg1"]),
        (2, 1, split["seg2"]),
        (3, 1, split["seg3"]),
    )
    out: List[Dict[str, Any]] = []
    for seg_id, era_id, wk_list in seg_specs:
        sub = df[df["seg_id"] == seg_id] if "seg_id" in df.columns else df[df["week_num"].isin(wk_list)]
        if sub.empty:
            continue
        seg_yrs = max(float(len(wk_list)) / 52.0, 0.05)
        out.append(_build_multiasset_segment_context(sub, sym, tf_min, seg_id, era_id, seg_yrs, base_tf=15))
    return out


# ==============================================================================
# 4. 10 New Commodity/Index Causal Strategy Families (`CM_01 .. CM_10`) + 18 Base
# ==============================================================================
_CM1_LBS: Tuple[int, ...] = (4, 8, 12)
_CM2_BOXES: Tuple[Tuple[int, int], ...] = ((0, 6), (6, 12), (12, 14))
_CM4_DONS: Tuple[int, ...] = (12, 20, 32)
_CM8_LBS: Tuple[int, ...] = (6, 12)
_CM9_FAST: Tuple[int, ...] = (16, 24)
_CM10_QS: Tuple[float, ...] = (0.02, 0.08)


def _cm_expand_grid(
    exits: Tuple[Tuple[str, float, float, int, int], ...],
    **axes: Any,
) -> List[Dict[str, Any]]:
    grid: List[Dict[str, Any]] = []
    for row in cartesian_grid(**axes):
        for ex_m, sl_m, tp_m, mh, rf in exits:
            grid.append({
                **row,
                "exit_mode": ex_m,
                "sl_m": sl_m,
                "tp_m": tp_m,
                "max_hold": mh,
                "atr_max": 1.95,
                "roll_flat": rf,
            })
    return grid


def build_multiasset_family_grid(family: str) -> List[Dict[str, Any]]:
    fam = str(family).strip().upper()
    if fam == "CM_01":
        return _cm_expand_grid(
            (
                ("tp_time", 1.3, 2.8, 14, 0),
                ("be_ratchet", 1.5, 3.2, 20, 0),
                ("chandelier_15", 1.5, 3.8, 26, -1),
                ("ind_exit", 1.4, 3.0, 18, 0),
            ),
            pit_win=((7, 10), (12, 16), (13, 18)),
            lb=_CM1_LBS,
            er_min=(0.18, 0.28),
        )
    if fam == "CM_02":
        return _cm_expand_grid(
            (
                ("tp_time", 1.3, 2.8, 14, 0),
                ("be_ratchet", 1.5, 3.2, 20, 0),
                ("ind_exit", 1.4, 2.8, 18, 0),
                ("chandelier_15", 1.6, 3.6, 24, -1),
            ),
            box_win=_CM2_BOXES,
            mode=("break", "retest_fade"),
            max_box_atr=(2.2, 3.8),
        )
    if fam == "CM_03":
        return _cm_expand_grid(
            (
                ("tp_time", 1.3, 2.6, 14, 0),
                ("be_ratchet", 1.5, 3.2, 20, 0),
                ("ratchet_stale", 1.4, 2.8, 18, 0),
                ("ind_exit", 1.4, 2.8, 16, 0),
            ),
            mode=("gap_fade", "gap_go"),
            g_th=(0.30, 0.65),
            sess=("all_clean", "lon_ny"),
            h4_flt=(0, 1),
        )
    if fam == "CM_04":
        return _cm_expand_grid(
            (
                ("chandelier_22", 1.6, 4.0, 32, -1),
                ("chandelier_22", 2.0, 5.2, 48, -1),
                ("be_ratchet", 1.7, 3.8, 30, -1),
                ("ind_exit", 1.7, 3.8, 32, -1),
            ),
            sqz_th=(0.86, 0.96),
            don_p=_CM4_DONS,
            adx_min=(14.0, 20.0),
            sess=("all_clean", "lon_ny"),
        )
    if fam == "CM_05":
        return _cm_expand_grid(
            (
                ("be_ratchet", 1.6, 3.6, 30, -1),
                ("chandelier_22", 1.8, 4.4, 40, -1),
                ("ind_exit", 1.5, 3.2, 26, -1),
                ("tp_time", 1.7, 3.8, 36, -1),
            ),
            mode=("wk_extreme_mr", "pwhl_switch"),
            disp_th=(1.5, 2.3),
            adx_th=(24.0, 34.0),
            sess=("all_clean", "lon_ny"),
        )
    if fam == "CM_06":
        return _cm_expand_grid(
            (
                ("be_ratchet", 1.3, 2.8, 18, 0),
                ("ind_exit", 1.3, 2.6, 16, 0),
                ("ratchet_stale", 1.4, 2.8, 18, 0),
                ("tp_time", 1.5, 3.2, 22, 0),
            ),
            mode=("vwap_trend_reclaim", "vwap_stretch_fade"),
            z_th=(0.40, 0.90),
            adx_min=(16.0, 24.0),
            sess=("all_clean", "lon_ny"),
        )
    if fam == "CM_07":
        return _cm_expand_grid(
            (
                ("be_ratchet", 1.4, 3.0, 18, 0),
                ("tp_time", 1.4, 2.8, 16, 0),
                ("ratchet_stale", 1.5, 3.2, 20, -1),
                ("ind_exit", 1.4, 3.0, 18, 0),
            ),
            mode=("gap_reclaim", "close_drive_cont"),
            gap_th=(0.20, 0.50),
            er_min=(0.14, 0.24),
            sess=("all_clean", "lon_ny"),
        )
    if fam == "CM_08":
        return _cm_expand_grid(
            (
                ("be_ratchet", 1.5, 3.4, 22, -1),
                ("chandelier_15", 1.6, 4.0, 28, -1),
                ("ind_exit", 1.4, 3.0, 20, 0),
                ("tp_time", 1.5, 3.2, 22, 0),
            ),
            ts_th=(0.95, 1.15),
            lb=_CM8_LBS,
            adx_min=(15.0, 22.0),
            sess=("all_clean", "lon_ny"),
        )
    if fam == "CM_09":
        return _cm_expand_grid(
            (
                ("chandelier_22", 1.6, 4.4, 40, -1),
                ("chandelier_15", 1.5, 3.8, 32, -1),
                ("be_ratchet", 1.5, 3.4, 28, -1),
                ("ind_exit", 1.6, 4.0, 36, -1),
            ),
            pb_k=(0.15, 0.45),
            adx_min=(16.0, 23.0),
            trend_fast=_CM9_FAST,
            sess=("all_clean", "lon_ny"),
        )
    if fam == "CM_10":
        return _cm_expand_grid(
            (
                ("be_ratchet", 1.5, 3.4, 24, -1),
                ("chandelier_22", 1.7, 4.2, 34, -1),
                ("ind_exit", 1.5, 3.0, 22, -1),
                ("tp_time", 1.6, 3.6, 28, -1),
            ),
            q_scale=_CM10_QS,
            z_th=(1.00, 1.80),
            adx_sw=(22.0, 30.0),
            sess=("all_clean", "lon_ny"),
        )
    return build_family_grid(fam)


def _precompute_cm_indicators(fam: str, ctx: Dict[str, Any], ind: Dict[str, Any]) -> Dict[str, Any]:
    bars = ctx["bars"]
    tf_min = int(ctx["tf"])
    o, h, l, c = ind["o"], ind["h"], ind["l"], ind["c"]
    vol = bars["vol"].to_numpy(np.float64) if "vol" in bars.columns else np.ones(len(c), dtype=np.float64)
    o_hr = ind["o_hr"]
    atr14 = ind["atr14"]
    s_dates = get_session_dates(bars, timeframe_min=tf_min)
    ind["s_dates"] = s_dates
    ind["c_dow"] = ctx["c_dow"] if "c_dow" in ctx else bars.index.dayofweek.to_numpy(np.int8)

    if fam == "CM_01":
        ind["cm1_atr_ratio"] = atr14 / np.maximum(sma(atr14, 48), 1e-12)
        ind["cm1_e16"] = ema(c, 16)
        for lb in _CM1_LBS:
            ind[f"cm1_hh_{lb}"] = shift_past(rolling_max(h, lb), 1)
            ind[f"cm1_ll_{lb}"] = shift_past(rolling_min(l, lb), 1)
    elif fam == "CM_02":
        ind["cm2_e21"] = ema(c, 21)
        for b0, b1 in _CM2_BOXES:
            bh, bl, bok = _causal_session_box(h, l, s_dates, o_hr, b0, b1, min_bars=1)
            ind[f"cm2_bh_{b0}_{b1}"] = bh
            ind[f"cm2_bl_{b0}_{b1}"] = bl
            ind[f"cm2_bok_{b0}_{b1}"] = bok
    elif fam == "CM_03":
        pc = ind["prev_c"]
        ind["cm3_gap_atr"] = (o - pc) / np.maximum(atr14, 1e-12)
        new_day = np.empty(len(c), dtype=bool)
        if len(c) > 0:
            new_day[0] = True
            if len(c) > 1:
                new_day[1:] = s_dates[1:] != s_dates[:-1]
        day_open = pd.Series(np.where(new_day, o, np.nan)).ffill().to_numpy(np.float64)
        ind["cm3_day_ext"] = (c - day_open) / np.maximum(atr14, 1e-12)
        ind["cm3_new_day"] = new_day
        ind["cm3_e14"] = ema(c, 14)
    elif fam == "CM_04":
        gk16 = garman_klass_vol(o, h, l, c, 16)
        gk_sma64 = sma(gk16, 64)
        valid_gk = np.isfinite(gk16) & np.isfinite(gk_sma64) & (gk_sma64 > 0.0)
        gk_ratio = np.where(valid_gk, gk16 / np.maximum(gk_sma64, 1e-12), np.nan)
        ind["cm4_gk_ratio"] = gk_ratio
        ind["cm4_pgk_ratio"] = shift_past(gk_ratio, 1)
        ind["cm4_adx14"] = adx(h, l, c, 14)
        ind["cm4_e21"] = ema(c, 21)
        for dp in _CM4_DONS:
            dh, dl = donchian_prev(h, l, dp)
            ind[f"cm4_dh_{dp}"] = dh
            ind[f"cm4_dl_{dp}"] = dl
    elif fam == "CM_05":
        bms = ctx.get("cm", bars["close_time_ms"].to_numpy(np.int64))
        wk_open = weekly_open_series(o, ind["c_dow"], bms)
        ind["cm5_wk_open"] = wk_open
        ind["cm5_wk_disp"] = (c - wk_open) / np.maximum(atr14, 1e-12)
        ind["cm5_adx14"] = adx(h, l, c, 14)
        ind["cm5_e20"] = ema(c, 20)
        wpivs = compute_prior_week_pivots(
            bars,
            min_bars_per_week=max(4, (24 * 60) // tf_min),
            timeframe_min=tf_min,
        )
        n = int(ctx["n"])
        w_ph = np.full(n, np.nan)
        w_pl = np.full(n, np.nan)
        w_pp = np.full(n, np.nan)
        iso = pd.DatetimeIndex(s_dates).isocalendar()
        yw_arr = (iso.year.to_numpy(dtype=np.int64) * 100) + iso.week.to_numpy(dtype=np.int64)
        for i in range(n):
            wp = wpivs.get(int(yw_arr[i]))
            if wp is not None:
                w_ph[i] = wp["prev_wH"]
                w_pl[i] = wp["prev_wL"]
                w_pp[i] = wp["WP"]
        ind["cm5_wph"] = w_ph
        ind["cm5_wpl"] = w_pl
        ind["cm5_wpp"] = w_pp
    elif fam == "CM_06":
        vwap = _causal_session_vwap(h, l, c, vol, s_dates)
        z_vw = (c - vwap) / np.maximum(atr14, 1e-12)
        ind["cm6_vwap"] = vwap
        ind["cm6_z"] = z_vw
        ind["cm6_pz"] = shift_past(z_vw, 1)
        ind["cm6_adx14"] = adx(h, l, c, 14)
        ind["cm6_e21"] = ema(c, 21)
    elif fam == "CM_07":
        pc = ind["prev_c"]
        new_day = np.empty(len(c), dtype=bool)
        if len(c) > 0:
            new_day[0] = True
            if len(c) > 1:
                new_day[1:] = s_dates[1:] != s_dates[:-1]
        day_open = pd.Series(np.where(new_day, o, np.nan)).ffill().to_numpy(np.float64)
        prev_sess_c = pd.Series(np.where(new_day, pc, np.nan)).ffill().to_numpy(np.float64)
        denom = np.maximum(atr14, 1e-12)
        ind["cm7_day_open"] = day_open
        ind["cm7_prev_sc"] = prev_sess_c
        ind["cm7_gap_atr"] = (day_open - prev_sess_c) / denom
        ind["cm7_bar_gap"] = (o - pc) / denom
        ind["cm7_e16"] = ema(c, 16)
    elif fam == "CM_08":
        gk8 = garman_klass_vol(o, h, l, c, 8)
        gk48 = garman_klass_vol(o, h, l, c, 48)
        atr8 = atr(h, l, c, 8)
        atr48 = atr(h, l, c, 48)
        v_gk = np.isfinite(gk8) & np.isfinite(gk48) & (gk48 > 0.0)
        v_atr = np.isfinite(atr8) & np.isfinite(atr48) & (atr48 > 0.0)
        vol_ts = np.where(
            v_gk & v_atr,
            0.5 * (gk8 / np.maximum(gk48, 1e-12)) + 0.5 * (atr8 / np.maximum(atr48, 1e-12)),
            np.nan,
        )
        ind["cm8_vol_ts"] = vol_ts
        ind["cm8_pvol_ts"] = shift_past(vol_ts, 1)
        ind["cm8_adx14"] = adx(h, l, c, 14)
        ind["cm8_e18"] = ema(c, 18)
        for lb in _CM8_LBS:
            ind[f"cm8_hh_{lb}"] = shift_past(rolling_max(h, lb), 1)
            ind[f"cm8_ll_{lb}"] = shift_past(rolling_min(l, lb), 1)
    elif fam == "CM_09":
        for tf_p in _CM9_FAST:
            ind[f"cm9_ef_{tf_p}"] = ema(c, tf_p)
        ind["cm9_e48"] = ema(c, 48)
        ind["cm9_e96"] = ema(c, 96)
        ind["cm9_adx14"] = adx(h, l, c, 14)
        ind["cm9_ch_l"] = shift_past(rolling_max(h, 16), 1) - 2.2 * atr14
        ind["cm9_ch_s"] = shift_past(rolling_min(l, 16), 1) + 2.2 * atr14
    elif fam == "CM_10":
        bms = ctx.get("cm", bars["close_time_ms"].to_numpy(np.int64))
        wk_open = weekly_open_series(o, ind["c_dow"], bms)
        ind["cm10_wk_open"] = wk_open
        ind["cm10_wk_disp"] = (c - wk_open) / np.maximum(atr14, 1e-12)
        ind["cm10_adx14"] = adx(h, l, c, 14)
        r_var = np.maximum(atr14 * atr14, 1e-12)
        for qs in _CM10_QS:
            kx, kz = kalman_1d(c, q_scale=float(qs), r_var=r_var)
            tag = f"{qs:.2f}"
            ind[f"cm10_kx_{tag}"] = kx
            ind[f"cm10_kz_{tag}"] = kz
            ind[f"cm10_pkz_{tag}"] = shift_past(kz, 1)
    return ind


def precompute_multiasset_indicators(family: str, ctx: Dict[str, Any]) -> Dict[str, Any]:
    fam = str(family).strip().upper()
    ind = precompute_family_indicators(fam if fam not in CM_FAMILY_NAMES else "TA_03", ctx)
    if fam in CM_FAMILY_NAMES:
        return _precompute_cm_indicators(fam, ctx, ind)
    return ind


def _signals_cm01(ind: Dict[str, Any], params: Dict[str, Any], base: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    c, ibs, o_hr = ind["c"], ind["ibs"], ind["o_hr"]
    pc = ind["prev_c"]
    h0, h1 = params["pit_win"]
    lb = int(params["lb"])
    hh, ll = ind[f"cm1_hh_{lb}"], ind[f"cm1_ll_{lb}"]
    sess_ok = (o_hr >= int(h0)) & (o_hr <= int(h1))
    er_ok = ind["er20"] >= float(params["er_min"])
    vol_ok = np.isfinite(ind["cm1_atr_ratio"]) & (ind["cm1_atr_ratio"] >= 0.90)
    br_ok = ind["body_ratio"] >= 0.42
    sig_l = base & sess_ok & er_ok & vol_ok & br_ok & np.isfinite(hh) & np.isfinite(pc) & (pc <= hh) & (c > hh) & (ibs >= 0.56) & ind["h4_not_strong_bear"]
    sig_s = base & sess_ok & er_ok & vol_ok & br_ok & np.isfinite(ll) & np.isfinite(pc) & (pc >= ll) & (c < ll) & (ibs <= 0.44) & ind["h4_not_strong_bull"]
    e16 = ind["cm1_e16"]
    el = (np.isfinite(e16) & (c < e16)).astype(np.uint8)
    ex_s = (np.isfinite(e16) & (c > e16)).astype(np.uint8)
    return sig_l, sig_s, el, ex_s


def _signals_cm02(ind: Dict[str, Any], params: Dict[str, Any], base: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    h, l, c, ibs, o_hr = ind["h"], ind["l"], ind["c"], ind["ibs"], ind["o_hr"]
    pc, atr14 = ind["prev_c"], ind["atr14"]
    b0, b1 = params["box_win"]
    bh, bl, bok = ind[f"cm2_bh_{b0}_{b1}"], ind[f"cm2_bl_{b0}_{b1}"], ind[f"cm2_bok_{b0}_{b1}"]
    sess_ok = bok & (o_hr >= int(b1)) & (o_hr <= min(20, int(b1) + 6))
    box_rng = bh - bl
    if params["mode"] == "break":
        rng_ok = np.isfinite(box_rng) & (box_rng > 0.0) & (box_rng <= float(params["max_box_atr"]) * atr14)
        sig_l = base & sess_ok & rng_ok & np.isfinite(pc) & (pc <= bh) & (c > bh) & (ibs >= 0.54) & ind["h4_not_strong_bear"]
        sig_s = base & sess_ok & rng_ok & np.isfinite(pc) & (pc >= bl) & (c < bl) & (ibs <= 0.46) & ind["h4_not_strong_bull"]
        e21 = ind["cm2_e21"]
        el = (np.isfinite(e21) & (c < e21)).astype(np.uint8)
        ex_s = (np.isfinite(e21) & (c > e21)).astype(np.uint8)
    else:
        rng_ok = np.isfinite(box_rng) & (box_rng >= 0.90 * atr14)
        sig_l = base & sess_ok & rng_ok & (l < bl) & (c > bl) & (ibs >= 0.52) & ind["h4_not_strong_bear"]
        sig_s = base & sess_ok & rng_ok & (h > bh) & (c < bh) & (ibs <= 0.48) & ind["h4_not_strong_bull"]
        mid = 0.5 * (bh + bl)
        el = (np.isfinite(mid) & (c >= mid)).astype(np.uint8)
        ex_s = (np.isfinite(mid) & (c <= mid)).astype(np.uint8)
    return sig_l, sig_s, el, ex_s


def _signals_cm03(ind: Dict[str, Any], params: Dict[str, Any], base: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    o, c, ibs, o_hr = ind["o"], ind["c"], ind["ibs"], ind["o_hr"]
    ga, dext = ind["cm3_gap_atr"], ind["cm3_day_ext"]
    g_th = float(params["g_th"])
    sess_ok = session_mask(o_hr, str(params["sess"]))
    h4_l = ind["h4_bull"] if int(params["h4_flt"]) == 1 else ind["h4_not_strong_bear"]
    h4_s = ind["h4_bear"] if int(params["h4_flt"]) == 1 else ind["h4_not_strong_bull"]
    gap_or_drive_l = (np.isfinite(ga) & (ga <= -g_th)) | (np.isfinite(dext) & (dext <= -1.6 * g_th))
    gap_or_drive_s = (np.isfinite(ga) & (ga >= g_th)) | (np.isfinite(dext) & (dext >= 1.6 * g_th))
    if params["mode"] == "gap_fade":
        sig_l = base & sess_ok & gap_or_drive_l & (c > o) & (ibs >= 0.55) & ind["h4_not_strong_bear"]
        sig_s = base & sess_ok & gap_or_drive_s & (c < o) & (ibs <= 0.45) & ind["h4_not_strong_bull"]
    else:
        sig_l = base & sess_ok & np.isfinite(ga) & (ga >= g_th) & (c > o) & (ibs >= 0.56) & (ind["body_ratio"] >= 0.44) & h4_l
        sig_s = base & sess_ok & np.isfinite(ga) & (ga <= -g_th) & (c < o) & (ibs <= 0.44) & (ind["body_ratio"] >= 0.44) & h4_s
    e14 = ind["cm3_e14"]
    el = (np.isfinite(e14) & (c >= e14 if params["mode"] == "gap_fade" else c < e14)).astype(np.uint8)
    ex_s = (np.isfinite(e14) & (c <= e14 if params["mode"] == "gap_fade" else c > e14)).astype(np.uint8)
    return sig_l, sig_s, el, ex_s


def _signals_cm04(ind: Dict[str, Any], params: Dict[str, Any], base: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    c, o_hr = ind["c"], ind["o_hr"]
    pc = ind["prev_c"]
    sqz_th = float(params["sqz_th"])
    dp = int(params["don_p"])
    adx_min = float(params["adx_min"])
    sess_ok = session_mask(o_hr, str(params["sess"]))
    gkr, pgkr = ind["cm4_gk_ratio"], ind["cm4_pgk_ratio"]
    sqz_ok = (np.isfinite(gkr) & (gkr <= sqz_th)) | (np.isfinite(pgkr) & (pgkr <= sqz_th))
    adx_ok = np.isfinite(ind["cm4_adx14"]) & (ind["cm4_adx14"] >= adx_min)
    dh, dl = ind[f"cm4_dh_{dp}"], ind[f"cm4_dl_{dp}"]
    br_ok = ind["body_ratio"] >= 0.45
    sig_l = base & sess_ok & sqz_ok & adx_ok & br_ok & np.isfinite(dh) & np.isfinite(pc) & (pc <= dh) & (c > dh) & ind["h4_bull"]
    sig_s = base & sess_ok & sqz_ok & adx_ok & br_ok & np.isfinite(dl) & np.isfinite(pc) & (pc >= dl) & (c < dl) & ind["h4_bear"]
    e21 = ind["cm4_e21"]
    el = (np.isfinite(e21) & (c < e21)).astype(np.uint8)
    ex_s = (np.isfinite(e21) & (c > e21)).astype(np.uint8)
    return sig_l, sig_s, el, ex_s


def _signals_cm05(ind: Dict[str, Any], params: Dict[str, Any], base: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    o, h, l, c, ibs, o_hr = ind["o"], ind["h"], ind["l"], ind["c"], ind["ibs"], ind["o_hr"]
    pc = ind["prev_c"]
    sess_ok = session_mask(o_hr, str(params["sess"]))
    adx14 = ind["cm5_adx14"]
    adx_th = float(params["adx_th"])
    if params["mode"] == "wk_extreme_mr":
        disp = ind["cm5_wk_disp"]
        d_th = float(params["disp_th"])
        adx_ok = np.isfinite(adx14) & (adx14 <= adx_th)
        sig_l = base & sess_ok & adx_ok & np.isfinite(disp) & (disp <= -d_th) & (c > o) & (ibs >= 0.54) & ind["h4_not_strong_bear"]
        sig_s = base & sess_ok & adx_ok & np.isfinite(disp) & (disp >= d_th) & (c < o) & (ibs <= 0.46) & ind["h4_not_strong_bull"]
        tgt = ind["cm5_wk_open"]
        el = (np.isfinite(tgt) & (c >= tgt)).astype(np.uint8)
        ex_s = (np.isfinite(tgt) & (c <= tgt)).astype(np.uint8)
    else:
        wph, wpl, wpp, e20 = ind["cm5_wph"], ind["cm5_wpl"], ind["cm5_wpp"], ind["cm5_e20"]
        low_adx = np.isfinite(adx14) & (adx14 <= adx_th)
        hi_adx = np.isfinite(adx14) & (adx14 > adx_th) & (ind["er20"] >= 0.22)
        fade_l = low_adx & np.isfinite(wpl) & (l < wpl) & (c > wpl) & (c > o) & (ibs >= 0.52) & ind["h4_not_strong_bear"]
        fade_s = low_adx & np.isfinite(wph) & (h > wph) & (c < wph) & (c < o) & (ibs <= 0.48) & ind["h4_not_strong_bull"]
        brk_l = hi_adx & np.isfinite(wph) & np.isfinite(pc) & (pc <= wph) & (c > wph) & (ibs >= 0.55) & ind["h4_bull"]
        brk_s = hi_adx & np.isfinite(wpl) & np.isfinite(pc) & (pc >= wpl) & (c < wpl) & (ibs <= 0.45) & ind["h4_bear"]
        sig_l = base & sess_ok & (fade_l | brk_l)
        sig_s = base & sess_ok & (fade_s | brk_s)
        el = (np.isfinite(e20) & ((low_adx & (c >= wpp)) | (hi_adx & (c < e20)))).astype(np.uint8)
        ex_s = (np.isfinite(e20) & ((low_adx & (c <= wpp)) | (hi_adx & (c > e20)))).astype(np.uint8)
    return sig_l, sig_s, el, ex_s


def _signals_cm06(ind: Dict[str, Any], params: Dict[str, Any], base: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    o, c, ibs, o_hr = ind["o"], ind["c"], ind["ibs"], ind["o_hr"]
    vwap, z, pz = ind["cm6_vwap"], ind["cm6_z"], ind["cm6_pz"]
    adx14, e21 = ind["cm6_adx14"], ind["cm6_e21"]
    sess_ok = session_mask(o_hr, str(params["sess"]))
    z_th = float(params["z_th"])
    adx_min = float(params["adx_min"])
    if params["mode"] == "vwap_trend_reclaim":
        adx_ok = np.isfinite(adx14) & (adx14 >= adx_min)
        sig_l = base & sess_ok & adx_ok & ind["h4_bull"] & np.isfinite(pz) & (pz <= -z_th) & (c > vwap) & (c > o) & (ibs >= 0.54)
        sig_s = base & sess_ok & adx_ok & ind["h4_bear"] & np.isfinite(pz) & (pz >= z_th) & (c < vwap) & (c < o) & (ibs <= 0.46)
        el = (np.isfinite(e21) & (c < e21)).astype(np.uint8)
        ex_s = (np.isfinite(e21) & (c > e21)).astype(np.uint8)
    else:
        adx_ok = np.isfinite(adx14) & (adx14 <= 32.0)
        ext = 0.80 + z_th
        sig_l = base & sess_ok & adx_ok & np.isfinite(pz) & (pz <= -ext) & (z > pz) & (c > o) & (ibs >= 0.56) & ind["h4_not_strong_bear"]
        sig_s = base & sess_ok & adx_ok & np.isfinite(pz) & (pz >= ext) & (z < pz) & (c < o) & (ibs <= 0.44) & ind["h4_not_strong_bull"]
        el = (np.isfinite(vwap) & (c >= vwap)).astype(np.uint8)
        ex_s = (np.isfinite(vwap) & (c <= vwap)).astype(np.uint8)
    return sig_l, sig_s, el, ex_s


def _signals_cm07(ind: Dict[str, Any], params: Dict[str, Any], base: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    o, h, l, c, ibs, o_hr = ind["o"], ind["h"], ind["l"], ind["c"], ind["ibs"], ind["o_hr"]
    day_open, prev_sc = ind["cm7_day_open"], ind["cm7_prev_sc"]
    ga, bga, e16 = ind["cm7_gap_atr"], ind["cm7_bar_gap"], ind["cm7_e16"]
    sess_ok = session_mask(o_hr, str(params["sess"]))
    g_th = float(params["gap_th"])
    er_min = float(params["er_min"])
    bga_safe = np.where(np.isfinite(bga), bga, 0.0)
    eff_gap = np.where(np.isfinite(ga) & (np.abs(ga) >= np.abs(bga_safe)), ga, bga)
    if params["mode"] == "gap_reclaim":
        sweep_l = (np.isfinite(prev_sc) & (l < prev_sc) & (c > prev_sc)) | (np.isfinite(day_open) & (l < day_open) & (c > day_open))
        sweep_s = (np.isfinite(prev_sc) & (h > prev_sc) & (c < prev_sc)) | (np.isfinite(day_open) & (h > day_open) & (c < day_open))
        sig_l = base & sess_ok & np.isfinite(eff_gap) & (eff_gap <= -g_th) & sweep_l & (c > o) & (ibs >= 0.54) & (ind["er20"] >= er_min * 0.5) & ind["h4_not_strong_bear"]
        sig_s = base & sess_ok & np.isfinite(eff_gap) & (eff_gap >= g_th) & sweep_s & (c < o) & (ibs <= 0.46) & (ind["er20"] >= er_min * 0.5) & ind["h4_not_strong_bull"]
        el = (np.isfinite(e16) & (c >= e16)).astype(np.uint8)
        ex_s = (np.isfinite(e16) & (c <= e16)).astype(np.uint8)
    else:
        sig_l = base & sess_ok & np.isfinite(eff_gap) & (eff_gap >= g_th) & np.isfinite(prev_sc) & (c > prev_sc) & (c > day_open) & (c > o) & (ibs >= 0.55) & (ind["er20"] >= er_min) & ind["h4_bull"]
        sig_s = base & sess_ok & np.isfinite(eff_gap) & (eff_gap <= -g_th) & np.isfinite(prev_sc) & (c < prev_sc) & (c < day_open) & (c < o) & (ibs <= 0.45) & (ind["er20"] >= er_min) & ind["h4_bear"]
        el = (np.isfinite(e16) & (c < e16)).astype(np.uint8)
        ex_s = (np.isfinite(e16) & (c > e16)).astype(np.uint8)
    return sig_l, sig_s, el, ex_s


def _signals_cm08(ind: Dict[str, Any], params: Dict[str, Any], base: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    c, ibs, o_hr = ind["c"], ind["ibs"], ind["o_hr"]
    ts, pts = ind["cm8_vol_ts"], ind["cm8_pvol_ts"]
    adx14, e18 = ind["cm8_adx14"], ind["cm8_e18"]
    ts_th = float(params["ts_th"])
    lb = int(params["lb"])
    adx_min = float(params["adx_min"])
    sess_ok = session_mask(o_hr, str(params["sess"]))
    hh, ll = ind[f"cm8_hh_{lb}"], ind[f"cm8_ll_{lb}"]
    ignite = np.isfinite(ts) & np.isfinite(pts) & (ts >= ts_th) & (ts > pts) & (pts <= ts_th + 0.12)
    adx_ok = np.isfinite(adx14) & (adx14 >= adx_min) & (ind["body_ratio"] >= 0.44)
    sig_l = base & sess_ok & ignite & adx_ok & np.isfinite(hh) & (c > hh) & (ibs >= 0.55) & ind["h4_bull"]
    sig_s = base & sess_ok & ignite & adx_ok & np.isfinite(ll) & (c < ll) & (ibs <= 0.45) & ind["h4_bear"]
    el = (np.isfinite(e18) & (c < e18)).astype(np.uint8)
    ex_s = (np.isfinite(e18) & (c > e18)).astype(np.uint8)
    return sig_l, sig_s, el, ex_s


def _signals_cm09(ind: Dict[str, Any], params: Dict[str, Any], base: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    o, h, l, c, ibs, o_hr = ind["o"], ind["h"], ind["l"], ind["c"], ind["ibs"], ind["o_hr"]
    atr14, e48, e96, adx14 = ind["atr14"], ind["cm9_e48"], ind["cm9_e96"], ind["cm9_adx14"]
    ef = ind[f"cm9_ef_{int(params['trend_fast'])}"]
    pb_k = float(params["pb_k"])
    adx_min = float(params["adx_min"])
    sess_ok = session_mask(o_hr, str(params["sess"]))
    adx_ok = np.isfinite(adx14) & (adx14 >= adx_min)
    up_tr = np.isfinite(ef) & np.isfinite(e48) & np.isfinite(e96) & (ef > e48) & (e48 > e96) & (c > e48)
    dn_tr = np.isfinite(ef) & np.isfinite(e48) & np.isfinite(e96) & (ef < e48) & (e48 < e96) & (c < e48)
    pb_l = np.isfinite(atr14) & (l <= ef + pb_k * atr14) & (c > ef) & (c > o) & (ibs >= 0.54)
    pb_s = np.isfinite(atr14) & (h >= ef - pb_k * atr14) & (c < ef) & (c < o) & (ibs <= 0.46)
    sig_l = base & sess_ok & adx_ok & up_tr & pb_l & ind["h4_bull"]
    sig_s = base & sess_ok & adx_ok & dn_tr & pb_s & ind["h4_bear"]
    ch_l, ch_s = ind["cm9_ch_l"], ind["cm9_ch_s"]
    el = (np.isfinite(ch_l) & (c < ch_l)).astype(np.uint8)
    ex_s = (np.isfinite(ch_s) & (c > ch_s)).astype(np.uint8)
    return sig_l, sig_s, el, ex_s


def _signals_cm10(ind: Dict[str, Any], params: Dict[str, Any], base: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    o, c, ibs, o_hr = ind["o"], ind["c"], ind["ibs"], ind["o_hr"]
    wk_disp, adx14 = ind["cm10_wk_disp"], ind["cm10_adx14"]
    tag = f"{float(params['q_scale']):.2f}"
    kx, kz, pkz = ind[f"cm10_kx_{tag}"], ind[f"cm10_kz_{tag}"], ind[f"cm10_pkz_{tag}"]
    z_th = float(params["z_th"])
    adx_sw = float(params["adx_sw"])
    sess_ok = session_mask(o_hr, str(params["sess"]))
    low_adx = np.isfinite(adx14) & (adx14 <= adx_sw)
    hi_adx = np.isfinite(adx14) & (adx14 > adx_sw) & (ind["er20"] >= 0.20)
    mr_l = low_adx & np.isfinite(pkz) & np.isfinite(kz) & np.isfinite(wk_disp) & (pkz <= -z_th) & (kz > pkz) & (wk_disp <= -0.80) & (c > o) & (ibs >= 0.54) & ind["h4_not_strong_bear"]
    mr_s = low_adx & np.isfinite(pkz) & np.isfinite(kz) & np.isfinite(wk_disp) & (pkz >= z_th) & (kz < pkz) & (wk_disp >= 0.80) & (c < o) & (ibs <= 0.46) & ind["h4_not_strong_bull"]
    tr_l = hi_adx & np.isfinite(kz) & np.isfinite(kx) & np.isfinite(wk_disp) & (kz >= z_th) & (wk_disp >= 0.50) & (c > kx) & (c > o) & (ibs >= 0.55) & ind["h4_bull"]
    tr_s = hi_adx & np.isfinite(kz) & np.isfinite(kx) & np.isfinite(wk_disp) & (kz <= -z_th) & (wk_disp <= -0.50) & (c < kx) & (c < o) & (ibs <= 0.45) & ind["h4_bear"]
    sig_l = base & sess_ok & (mr_l | tr_l)
    sig_s = base & sess_ok & (mr_s | tr_s)
    el = (np.isfinite(kx) & ((low_adx & (c >= kx)) | (hi_adx & (c < kx)))).astype(np.uint8)
    ex_s = (np.isfinite(kx) & ((low_adx & (c <= kx)) | (hi_adx & (c > kx)))).astype(np.uint8)
    return sig_l, sig_s, el, ex_s


_CM_SIGNAL_MAP = {
    "CM_01": _signals_cm01,
    "CM_02": _signals_cm02,
    "CM_03": _signals_cm03,
    "CM_04": _signals_cm04,
    "CM_05": _signals_cm05,
    "CM_06": _signals_cm06,
    "CM_07": _signals_cm07,
    "CM_08": _signals_cm08,
    "CM_09": _signals_cm09,
    "CM_10": _signals_cm10,
}


def compute_multiasset_raw_entries(
    family: str,
    ind: Dict[str, Any],
    params: Dict[str, Any],
    max_sp: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """
    Computes raw entry vector `es` (`+1/-1/0`), causal exits `(el, ex_s)`, and count
    for both the 6 new `CM_01..CM_06` families and the 18 existing FX/TA families
    (safely scaling the `atr14_pips` proxy for `SPXUSD`/`UKXGBP`/`XAUUSD` so the
    220-pip FX cap inside `intraday_families_10yr` never clips valid high-ATR bars).
    """
    fam = str(family).strip().upper()
    sym = str(ind.get("symbol", "XAUUSD")).upper()
    spec = get_asset_spec(sym)
    max_sl_p = float(spec["max_sl_pips"])

    if fam in CM_FAMILY_NAMES:
        n = int(ind["n"])
        o, c, ibs = ind["o"], ind["c"], ind["ibs"]
        o_hr, c_hr, sp = ind["o_hr"], ind["c_hr"], ind["sp"]
        atr14_p = ind["atr14_pips"]
        amax = float(params.get("atr_max", 1.95))
        sl_m_f = float(params.get("sl_m", 1.4))
        base_ok = (
            np.isfinite(atr14_p)
            & (ind["atr_rel"] <= amax)
            & (atr14_p * sl_m_f <= max_sl_p * 1.85)
            & (o_hr <= 20)
            & (c_hr <= 21)
            & (sp <= float(max_sp))
        )
        sig_l, sig_s, el, ex_s = dispatch_family_signals(fam, ind, params, base_ok, _CM_SIGNAL_MAP)
        entry_ref = str(params.get("entry_ref", "base"))
        if entry_ref == "candle_confirm":
            sig_l = sig_l & (c > o) & (ibs >= 0.56)
            sig_s = sig_s & (c < o) & (ibs <= 0.44)
        elif entry_ref == "h4_strict":
            sig_l = sig_l & ind["h4_bull"]
            sig_s = sig_s & ind["h4_bear"]
        es = np.zeros(n, dtype=np.int8)
        es[sig_l & ~sig_s] = 1
        es[sig_s & ~sig_l] = -1
        return es, el, ex_s, int(np.count_nonzero(es))

    # Existing 18 families: preserve true `atr14_pips` ratio against asset `max_sl_p`
    ind_proxy = dict(ind)
    if max_sl_p > 220.0:
        ind_proxy["atr14_pips"] = ind["atr14_pips"] * (220.0 / max_sl_p)
    p_proxy = dict(params)
    p_proxy["sizing_mode"] = "atr_norm"
    p_proxy["target_risk_usd"] = float(spec["target_risk_usd"])
    return compute_family_raw_entries(fam, ind_proxy, p_proxy, float(max_sp))


def compute_multiasset_signals(
    family: str,
    ind: Dict[str, Any],
    params: Dict[str, Any],
    max_sp: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Full causal signal + SL/TP + dynamic exit builder with asset-accurate friction."""
    sym = str(ind.get("symbol", "XAUUSD")).upper()
    spec = get_asset_spec(sym)
    comm_p, base_slip, _ = get_asset_friction(sym)
    max_sl_p = float(spec["max_sl_pips"])

    es, el, ex_s, cnt = compute_multiasset_raw_entries(family, ind, params, max_sp)
    n = int(ind["n"])
    ex_mode = str(params.get("exit_mode", "tp_time"))
    el_use, ex_use, stale, ratchet, trail_m, be_trig = _exit_flags_from_mode(ex_mode, el, ex_s, n)

    min_sl = 5.0 if int(ind["tf"]) <= 10 else 7.0
    atr_safe = np.nan_to_num(ind["atr14_pips"], nan=20.0)
    sl_a = np.clip(atr_safe * float(params["sl_m"]), min_sl, max_sl_p)
    tp_a = np.clip(atr_safe * float(params["tp_m"]), min_sl * 1.5, max_sl_p * 3.2)

    roll_flat = int(params.get("roll_flat", 0))
    sigs = build_dynamic_exit_signals_v3(
        es, el_use, ex_use, sl_a, tp_a,
        max(5, int(params["max_hold"])),
        ind["fri_close"], ind["week_end"], ind["c_hr"],
        ind["bo"], ind["bh"], ind["bl"], ind["bc"],
        ind["ao"], ind["ah"], ind["al"], ind["ac"],
        ind["atr14"], float(ind["ps"]), float(comm_p), float(base_slip),
        stale, ratchet, roll_flat, trail_m, be_trig,
        int(params.get("loss_cd", 0)),
        float(params.get("adv_cut", 0.0)),
        int(params.get("prog_lock", 0)),
    )
    return sigs, sl_a, tp_a, cnt


# ==============================================================================
# 5. PyTorch CUDA / NumPy Batched Tensor Pre-Screen & Discovery Evaluation
# ==============================================================================
def _detect_accelerator() -> Tuple[str, str]:
    n_cpus = os.cpu_count() or 4
    try:
        import torch  # noqa: WPS433
        if torch.cuda.is_available():
            return "CUDA", f"{torch.cuda.get_device_name(0)} ({n_cpus} host vCPUs)"
    except Exception:
        pass
    return "CPU", f"CPU ({n_cpus} vCPUs)"


def _tensor_prescreen_multiasset(
    family: str,
    segments: List[Dict[str, Any]],
    inds: List[Dict[str, Any]],
    grid: List[Dict[str, Any]],
    max_sp: float,
    symbol: str,
    accel_type: str,
    top_k: int = 120,
) -> List[int]:
    if len(grid) <= top_k:
        return list(range(len(grid)))

    spec = get_asset_spec(symbol)
    ps = float(spec["pip_size"])
    comm_p, base_slip, _ = get_asset_friction(symbol)
    cost_pips = comm_p + 2.0 * base_slip + float(spec["spread_floor_pips"])

    raw_cache: Dict[str, Tuple[List[np.ndarray], int]] = {}
    key_to_gis: Dict[str, List[int]] = {}
    for gi, p in enumerate(grid):
        ek = json.dumps(
            {k: v for k, v in p.items() if k not in ("exit_mode", "sl_m", "tp_m", "max_hold")},
            sort_keys=True,
        )
        key_to_gis.setdefault(ek, []).append(gi)
        if ek not in raw_cache:
            arrs = []
            cnt_tot = 0
            for ind in inds:
                es, _, _, cnt = compute_multiasset_raw_entries(family, ind, p, max_sp)
                arrs.append(es)
                cnt_tot += cnt
            raw_cache[ek] = (arrs, cnt_tot)

    tot_bars = sum(int(ctx["n"]) for ctx in segments)
    min_ek_cnt = 35 if tot_bars >= 5000 else max(2, tot_bars // 150)
    valid_eks = [ek for ek, (_, cnt) in raw_cache.items() if cnt >= min_ek_cnt]
    if not valid_eks:
        # Fallback: take top entry keys with >= 1 signal
        valid_eks = [ek for ek, (_, cnt) in raw_cache.items() if cnt >= 1]
    if not valid_eks:
        return []

    horizons = (2, 4, 8, 14)
    n_ek = len(valid_eks)
    n_h = len(horizons)
    sum_pnl = np.zeros((2, n_h, n_ek), dtype=np.float64)
    sum_sq = np.zeros((2, n_h, n_ek), dtype=np.float64)
    cnt_tr = np.zeros((2, n_h, n_ek), dtype=np.float64)

    for seg_i, ctx in enumerate(segments):
        era_idx = int(ctx.get("era_id", 0 if seg_i < 2 else 1))
        c = ctx["c"]
        n = len(c)
        if n <= 20:
            continue
        fwd_mat = np.zeros((n_h, n), dtype=np.float32)
        for hi, h_bars in enumerate(horizons):
            if n > h_bars:
                fwd_mat[hi, :-h_bars] = ((c[h_bars:] - c[:-h_bars]) / ps).astype(np.float32)

        mat = np.vstack([raw_cache[ek][0][seg_i] for ek in valid_eks]).astype(np.float32)
        if accel_type == "CUDA":
            import torch
            t_mat = torch.from_numpy(mat).cuda()
            t_abs = torch.abs(t_mat)
            t_fwd = torch.from_numpy(fwd_mat).cuda()
            for hi in range(n_h):
                pnl = (t_mat * t_fwd[hi].unsqueeze(0)) - (t_abs * float(cost_pips))
                sum_pnl[era_idx, hi] += pnl.sum(dim=1).cpu().numpy().astype(np.float64)
                sum_sq[era_idx, hi] += ((pnl * pnl) * t_abs).sum(dim=1).cpu().numpy().astype(np.float64)
                cnt_tr[era_idx, hi] += t_abs.sum(dim=1).cpu().numpy().astype(np.float64)
        else:
            m_abs = np.abs(mat)
            c_seg = m_abs.sum(axis=1, dtype=np.float64)
            for hi in range(n_h):
                pnl = (mat * fwd_mat[hi][None, :]) - (m_abs * float(cost_pips))
                sum_pnl[era_idx, hi] += pnl.sum(axis=1, dtype=np.float64)
                sum_sq[era_idx, hi] += ((pnl * pnl) * m_abs).sum(axis=1, dtype=np.float64)
                cnt_tr[era_idx, hi] += c_seg

    min_t_era = 10.0 if tot_bars >= 5000 else 1.0

    def _era_t(era_i: int, hi: int, ki: int) -> float:
        n_t = cnt_tr[era_i, hi, ki]
        if n_t < min_t_era:
            return -9.0
        mu = sum_pnl[era_i, hi, ki] / n_t
        var = max((sum_sq[era_i, hi, ki] / n_t) - (mu * mu), 1e-6)
        return float((mu / np.sqrt(var)) * np.sqrt(n_t))

    scored_eks: List[Tuple[float, float, int]] = []
    for ki in range(n_ek):
        best_min_t = -99.0
        best_sum_t = -99.0
        for hi in range(n_h):
            t_a = _era_t(0, hi, ki)
            t_b = _era_t(1, hi, ki)
            mt = min(t_a, t_b)
            st = t_a + t_b
            if (mt, st) > (best_min_t, best_sum_t):
                best_min_t, best_sum_t = mt, st
        scored_eks.append((best_min_t, best_sum_t, ki))

    scored_eks.sort(reverse=True)
    max_ek = min(40, len(scored_eks))
    per_ek_cap = max(1, top_k // max(max_ek, 1))
    selected: List[int] = []
    for _, _, ki in scored_eks[:max_ek]:
        gis = key_to_gis[valid_eks[ki]]
        if len(gis) <= per_ek_cap:
            selected.extend(gis)
        else:
            step = len(gis) / float(per_ek_cap)
            picked = [gis[min(int(j * step), len(gis) - 1)] for j in range(per_ek_cap)]
            selected.extend(dict.fromkeys(picked))
    return selected[:top_k]


def evaluate_multiasset_candidate(
    segments: List[Dict[str, Any]],
    seg_signals: List[Tuple[np.ndarray, np.ndarray, np.ndarray]],
    max_spread: Optional[float] = None,
    rollover_flat: int = 0,
    target_risk_usd: float = 75.0,
    min_lot: float = 0.01,
    max_lot: float = 2.00,
) -> Dict[str, Any]:
    """
    Evaluates a candidate across the 4 isolated Discovery segments (`Seg 0..3`)
    at `1.0x` (`base_slip`) and `1.30x` spread + `stress_slip` using exact
    asset commission, pip value, and lot bounds (`min_lot=0.01, max_lot=2.00`).
    """
    sym = str(segments[0]["symbol"]).upper()
    spec = get_asset_spec(sym)
    ps = float(spec["pip_size"])
    pip_val = float(spec["pip_val_usd"])
    comm_p, base_slip, stress_slip = get_asset_friction(sym)
    ms = float(max_spread if max_spread is not None else spec["max_spread"])

    p_segs, d_segs, ts_segs, sl_segs, yrs_segs, era_segs = [], [], [], [], [], []
    pst_segs, slst_segs = [], []

    for ctx, (sigs, sl_a, tp_a) in zip(segments, seg_signals):
        p, _, d, b, sl_t = _sim_segment_bars_with_sl(
            sigs, sl_a, tp_a,
            ctx["bo"], ctx["bh"], ctx["bl"], ctx["bc"],
            ctx["ao"], ctx["ah"], ctx["al"], ctx["ac"],
            ctx["sp"], ctx["c_hr"], ctx["week_end"], ctx["wks"],
            ps, comm_p, base_slip, ms, 1.0, int(rollover_flat),
        )
        p_segs.append(p)
        d_segs.append(d)
        sl_segs.append(sl_t)
        ts_segs.append(ctx["cm"][b] if len(b) > 0 else np.empty(0, dtype=np.int64))
        yrs_segs.append(float(ctx.get("years", 1.0)))
        era_segs.append(int(ctx.get("era_id", 0)))

        ps_st, _, _, _, sl_st_t = _sim_segment_bars_with_sl(
            sigs, sl_a, tp_a,
            ctx["bo"], ctx["bh"], ctx["bl"], ctx["bc"],
            ctx["ao"], ctx["ah"], ctx["al"], ctx["ac"],
            ctx["sp"], ctx["c_hr"], ctx["week_end"], ctx["wks"],
            ps, comm_p, stress_slip, ms * 1.30, 1.30, int(rollover_flat),
        )
        pst_segs.append(ps_st)
        slst_segs.append(sl_st_t)

    pips = np.concatenate(p_segs) if p_segs else np.empty(0, dtype=np.float64)
    dirs = np.concatenate(d_segs) if d_segs else np.empty(0, dtype=np.int8)
    sl_pips = np.concatenate(sl_segs) if sl_segs else np.empty(0, dtype=np.float64)
    trade_ts = np.concatenate(ts_segs) if ts_segs else np.empty(0, dtype=np.int64)
    pips_st = np.concatenate(pst_segs) if pst_segs else np.empty(0, dtype=np.float64)
    sl_pips_st = np.concatenate(slst_segs) if slst_segs else np.empty(0, dtype=np.float64)

    def _ret_pct_arr(p_arr: np.ndarray, sl_arr: np.ndarray) -> np.ndarray:
        if len(p_arr) == 0:
            return np.empty(0, dtype=np.float64)
        sl_safe = np.maximum(sl_arr, 5.0)
        lots = np.round(np.clip(float(target_risk_usd) / (sl_safe * pip_val), float(min_lot), float(max_lot)), 2)
        return (p_arr * lots * pip_val) / 100.0  # / 10000 * 100

    ret_segs = [_ret_pct_arr(p_s, sl_s) for p_s, sl_s in zip(p_segs, sl_segs)]
    ret_all = _ret_pct_arr(pips, sl_pips)

    idx_era0 = [i for i, eid in enumerate(era_segs) if eid == 0]
    idx_era1 = [i for i, eid in enumerate(era_segs) if eid == 1]

    p_era0 = np.concatenate([p_segs[i] for i in idx_era0]) if idx_era0 else np.empty(0, dtype=np.float64)
    sl_era0 = np.concatenate([sl_segs[i] for i in idx_era0]) if idx_era0 else np.empty(0, dtype=np.float64)
    pst_era0 = np.concatenate([pst_segs[i] for i in idx_era0]) if idx_era0 else np.empty(0, dtype=np.float64)
    slst_era0 = np.concatenate([slst_segs[i] for i in idx_era0]) if idx_era0 else np.empty(0, dtype=np.float64)
    yrs_era0 = max(sum(yrs_segs[i] for i in idx_era0), 0.1)

    p_era1 = np.concatenate([p_segs[i] for i in idx_era1]) if idx_era1 else np.empty(0, dtype=np.float64)
    sl_era1 = np.concatenate([sl_segs[i] for i in idx_era1]) if idx_era1 else np.empty(0, dtype=np.float64)
    pst_era1 = np.concatenate([pst_segs[i] for i in idx_era1]) if idx_era1 else np.empty(0, dtype=np.float64)
    slst_era1 = np.concatenate([slst_segs[i] for i in idx_era1]) if idx_era1 else np.empty(0, dtype=np.float64)
    yrs_era1 = max(sum(yrs_segs[i] for i in idx_era1), 0.1)

    yrs_tot = max(sum(yrs_segs), 0.1)
    dd_era0 = max([_max_dd_pct(ret_segs[i]) for i in idx_era0], default=0.0)
    dd_era1 = max([_max_dd_pct(ret_segs[i]) for i in idx_era1], default=0.0)
    dd_comb = max(dd_era0, dd_era1)

    comb = compute_account_metrics(
        pips, sym, years=yrs_tot, entry_sl_pips=sl_pips,
        target_risk_usd=target_risk_usd, min_lot=min_lot, max_lot=max_lot, override_max_dd_pct=dd_comb,
    )
    st_res = compute_account_metrics(
        pips_st, sym, years=yrs_tot, entry_sl_pips=sl_pips_st,
        target_risk_usd=target_risk_usd, min_lot=min_lot, max_lot=max_lot,
    )
    seg_a = compute_account_metrics(
        p_era0, sym, years=yrs_era0, entry_sl_pips=sl_era0,
        target_risk_usd=target_risk_usd, min_lot=min_lot, max_lot=max_lot, override_max_dd_pct=dd_era0,
    )
    seg_b = compute_account_metrics(
        p_era1, sym, years=yrs_era1, entry_sl_pips=sl_era1,
        target_risk_usd=target_risk_usd, min_lot=min_lot, max_lot=max_lot, override_max_dd_pct=dd_era1,
    )
    st_a = compute_account_metrics(
        pst_era0, sym, years=yrs_era0, entry_sl_pips=slst_era0,
        target_risk_usd=target_risk_usd, min_lot=min_lot, max_lot=max_lot,
    )
    st_b = compute_account_metrics(
        pst_era1, sym, years=yrs_era1, entry_sl_pips=slst_era1,
        target_risk_usd=target_risk_usd, min_lot=min_lot, max_lot=max_lot,
    )

    subs = [_calc_stats(r, years=y) for r, y in zip(ret_segs, yrs_segs)]
    while len(subs) < 4:
        subs.append(_calc_stats(np.empty(0, dtype=np.float64), years=1.0))
    sub_pfs = [s["pf"] for s in subs[:4]]
    subs_ok_102 = sum(1 for x in sub_pfs if x >= 1.02)
    long_s = _calc_stats(ret_all[dirs == 1])
    short_s = _calc_stats(ret_all[dirs == -1])

    tier_raw, viability = grade_dual_era_viability(seg_a, seg_b, st_a, st_b, stage="DISCOVERY")
    struct_ok_strict = bool(
        subs_ok_102 >= 3
        and min(sub_pfs) >= 0.68
        and comb["ex3"] > 0.0
        and comb["t"] >= 1.72
        and seg_a["t"] >= 0.95
        and seg_b["t"] >= 0.95
        and long_s["trades"] >= 10
        and short_s["trades"] >= 10
        and long_s["pf"] >= 0.80
        and short_s["pf"] >= 0.80
        and st_res["net"] > 0.0
    )
    struct_ok_pc = bool(
        subs_ok_102 >= 3
        and min(sub_pfs) >= 0.58
        and comb["ex3"] > 0.0
        and comb["t"] >= 1.45
        and seg_a["t"] >= 0.75
        and seg_b["t"] >= 0.75
        and long_s["trades"] >= 7
        and short_s["trades"] >= 7
        and long_s["pf"] >= 0.75
        and short_s["pf"] >= 0.75
        and st_res["net"] > 0.0
    )
    if tier_raw in ("STRICT_DISC", "HIGH_FREQ_DISC") and struct_ok_strict:
        tier = tier_raw
    elif tier_raw != "REJECTED" and struct_ok_pc:
        tier = "PORTFOLIO_COMPONENT_DISC"
    else:
        tier = "REJECTED"
        if not struct_ok_pc:
            fr = list(viability.get("fail_reasons", []))
            if subs_ok_102 < 3 or min(sub_pfs) < 0.58:
                fr.append(f"subs={subs_ok_102}/4(min={min(sub_pfs):.2f})")
            if comb["ex3"] <= 0.0:
                fr.append("ex3<=0")
            if comb["t"] < 1.45 or seg_a["t"] < 0.75 or seg_b["t"] < 0.75:
                fr.append(f"t={comb['t']:.2f}(A:{seg_a['t']:.2f},B:{seg_b['t']:.2f})")
            if long_s["trades"] < 7 or short_s["trades"] < 7 or long_s["pf"] < 0.75 or short_s["pf"] < 0.75:
                fr.append(f"dir(L:{long_s['trades']}t/{long_s['pf']:.2f},S:{short_s['trades']}t/{short_s['pf']:.2f})")
            viability["fail_reasons"] = fr

    diag_score = round(
        min(seg_a["ann_return_pct"], seg_b["ann_return_pct"])
        * max(min(seg_a["calmar"], seg_b["calmar"]), 0.05),
        2,
    )
    score = (
        round(
            min(seg_a["calmar"], seg_b["calmar"])
            * min(seg_a["ann_return_pct"], seg_b["ann_return_pct"])
            * np.sqrt(max(comb["t"], 1.0)),
            2,
        )
        if tier != "REJECTED"
        else 0.0
    )

    return {
        "tier": tier,
        "score": score,
        "diag_score": diag_score,
        "viability": viability,
        "combined": comb,
        "seg_a": seg_a,
        "seg_b": seg_b,
        "sub1": subs[0],
        "sub2": subs[1],
        "sub3": subs[2],
        "sub4": subs[3],
        "stress_13x": st_res,
        "stress_era_a": st_a,
        "stress_era_b": st_b,
        "long": long_s,
        "short": short_s,
        "trade_ts": [int(x) for x in trade_ts],
    }


# ==============================================================================
# 6. Multi-Asset M15 Composite Engine (`2X/3X` over `<20%`-Overlap Survivors)
# ==============================================================================
def build_multiasset_m15_component_arrays(
    m15_ctx: Dict[str, Any],
    comp_spec: Dict[str, Any],
    max_sp: float,
    tf_ctx_cache: Optional[Dict[int, Dict[str, Any]]] = None,
    ind_cache: Optional[Dict[Tuple[str, int], Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    tf_min = int(comp_spec["tf"])
    fam = str(comp_spec["family"]).upper()
    params = dict(comp_spec["params"])
    sym = str(m15_ctx.get("symbol", "XAUUSD")).upper()
    spec = get_asset_spec(sym)
    ps = float(spec["pip_size"])
    sp_floor = float(spec["spread_floor_pips"])
    max_sl_p = float(spec["max_sl_pips"])

    m15_bars = m15_ctx["bars"]
    n15 = int(m15_ctx["n"])
    bms15 = m15_ctx["cm"]

    if tf_min == 15:
        ctx_k = m15_ctx
    elif tf_ctx_cache is not None and tf_min in tf_ctx_cache:
        ctx_k = tf_ctx_cache[tf_min]
    else:
        bars_k = resample_causal_bars(m15_bars, timeframe_min=tf_min, pip_size=ps)
        o_k = bars_k["open"].to_numpy(np.float64)
        h_k = bars_k["high"].to_numpy(np.float64)
        l_k = bars_k["low"].to_numpy(np.float64)
        c_k = bars_k["close"].to_numpy(np.float64)
        sp_k = np.maximum(bars_k["spread_pips"].to_numpy(np.float64), sp_floor)
        o_hr_k = get_session_hours(bars_k, tf_min).astype(np.int8)
        c_hr_k = bars_k.index.hour.to_numpy(np.int8)
        c_dow_k = bars_k.index.dayofweek.to_numpy(np.int8)
        bms_k = bars_k["close_time_ms"].to_numpy(np.int64)
        htf_df = pd.DataFrame(
            {
                "atr_rel": m15_ctx["atr_rel"],
                "h4_adx14": m15_ctx["h4_adx14"],
                "h4_bull": m15_ctx["h4_bull"].astype(np.float64),
                "h4_bear": m15_ctx["h4_bear"].astype(np.float64),
                "h4_nsb": m15_ctx["h4_not_strong_bear"].astype(np.float64),
                "h4_nsu": m15_ctx["h4_not_strong_bull"].astype(np.float64),
                "d1_bull": m15_ctx.get("d1_bull", m15_ctx["h4_bull"]).astype(np.float64),
                "d1_bear": m15_ctx.get("d1_bear", m15_ctx["h4_bear"]).astype(np.float64),
                "d1_nrb": m15_ctx.get("d1_not_runaway_bear", m15_ctx["h4_not_strong_bear"]).astype(np.float64),
                "d1_nru": m15_ctx.get("d1_not_runaway_bull", m15_ctx["h4_not_strong_bull"]).astype(np.float64),
            },
            index=m15_bars.index,
        )
        htf_al = align_htf_to_ltf(bars_k, htf_df)
        ctx_k = {
            "symbol": sym,
            "n": len(bars_k),
            "tf": tf_min,
            "ps": ps,
            "bars": bars_k,
            "o": o_k, "h": h_k, "l": l_k, "c": c_k, "sp": sp_k,
            "o_hr": o_hr_k, "c_hr": c_hr_k, "c_dow": c_dow_k, "cm": bms_k,
            "fri_close": np.zeros(len(bars_k), dtype=np.uint8),
            "week_end": np.zeros(len(bars_k), dtype=np.uint8),
            "atr_rel": htf_al["atr_rel"].fillna(1.0).to_numpy(np.float64),
            "h4_adx14": htf_al["h4_adx14"].fillna(20.0).to_numpy(np.float64),
            "er20": er(c_k, 20),
            "h4_bull": htf_al["h4_bull"].fillna(0.0).to_numpy(np.float64) > 0.5,
            "h4_bear": htf_al["h4_bear"].fillna(0.0).to_numpy(np.float64) > 0.5,
            "h4_not_strong_bear": htf_al["h4_nsb"].fillna(1.0).to_numpy(np.float64) > 0.5,
            "h4_not_strong_bull": htf_al["h4_nsu"].fillna(1.0).to_numpy(np.float64) > 0.5,
            "d1_bull": htf_al["d1_bull"].fillna(0.0).to_numpy(np.float64) > 0.5,
            "d1_bear": htf_al["d1_bear"].fillna(0.0).to_numpy(np.float64) > 0.5,
            "d1_not_runaway_bear": htf_al["d1_nrb"].fillna(1.0).to_numpy(np.float64) > 0.5,
            "d1_not_runaway_bull": htf_al["d1_nru"].fillna(1.0).to_numpy(np.float64) > 0.5,
        }
        if tf_ctx_cache is not None:
            tf_ctx_cache[tf_min] = ctx_k

    if ind_cache is not None and (fam, tf_min) in ind_cache:
        ind = ind_cache[(fam, tf_min)]
    else:
        ind = precompute_multiasset_indicators(fam, ctx_k)
        if ind_cache is not None:
            ind_cache[(fam, tf_min)] = ind

    es_k, el_k, exs_k, _ = compute_multiasset_raw_entries(fam, ind, params, max_sp)
    el_use, ex_use, stale, ratchet, trail_m, be_trig = _exit_flags_from_mode(
        str(params.get("exit_mode", "tp_time")), el_k, exs_k, int(ctx_k["n"])
    )
    atr_safe_p = np.nan_to_num(ind["atr14_pips"], nan=20.0)
    sl_k = np.clip(atr_safe_p * float(params["sl_m"]), 7.0, max_sl_p)
    tp_k = np.clip(atr_safe_p * float(params["tp_m"]), 10.5, max_sl_p * 3.2)
    atr_px_k = np.nan_to_num(ind["atr14"], nan=20.0 * ps)

    es15 = np.zeros(n15, dtype=np.int8)
    el15 = np.zeros(n15, dtype=np.uint8)
    exs15 = np.zeros(n15, dtype=np.uint8)
    sl15 = np.full(n15, 25.0, dtype=np.float64)
    tp15 = np.full(n15, 50.0, dtype=np.float64)
    atr15 = np.zeros(n15, dtype=np.float64)

    if tf_min == 15:
        es15, el15, exs15, sl15, tp15, atr15 = es_k, el_use, ex_use, sl_k, tp_k, atr_px_k
    else:
        bms_k = ctx_k["cm"]
        pos = np.searchsorted(bms15, bms_k)
        valid_m = (pos < n15) & (bms15[np.minimum(pos, max(n15 - 1, 0))] == bms_k)
        idx15 = pos[valid_m]
        es15[idx15] = es_k[valid_m]
        el15[idx15] = el_use[valid_m]
        exs15[idx15] = ex_use[valid_m]
        sl15[idx15] = sl_k[valid_m]
        tp15[idx15] = tp_k[valid_m]
        atr15[idx15] = atr_px_k[valid_m]

    scale = max(1, tf_min // 15)
    return {
        "es": es15, "el": el15, "exs": exs15,
        "sl": sl15, "tp": tp15, "atr": atr15,
        "mh": int(max(5, int(params["max_hold"])) * scale),
        "stale": int(stale * scale),
        "ratchet": int(ratchet),
        "roll_flat": int(params.get("roll_flat", 0)),
        "trail": float(trail_m),
        "be_trig": float(be_trig),
        "adv_cut": float(params.get("adv_cut", 0.0)),
        "prog_lock": int(params.get("prog_lock", 0)),
    }


def compute_multiasset_composite_m15_signals(
    m15_ctx: Dict[str, Any],
    comp_specs: List[Dict[str, Any]],
    max_sp: float,
    precomp_list: Optional[List[Dict[str, Any]]] = None,
    comp_meta: Optional[Dict[str, Any]] = None,
    enable_trail: Optional[bool] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if precomp_list is None:
        tf_cache: Dict[int, Dict[str, Any]] = {}
        ind_cache: Dict[Tuple[str, int], Dict[str, Any]] = {}
        precomp_list = [
            build_multiasset_m15_component_arrays(m15_ctx, sp, max_sp, tf_cache, ind_cache)
            for sp in comp_specs
        ]
    es_mat = np.vstack([p["es"] for p in precomp_list]).astype(np.int8)
    el_mat = np.vstack([p["el"] for p in precomp_list]).astype(np.uint8)
    exs_mat = np.vstack([p["exs"] for p in precomp_list]).astype(np.uint8)
    sl_mat = np.vstack([p["sl"] for p in precomp_list]).astype(np.float64)
    tp_mat = np.vstack([p["tp"] for p in precomp_list]).astype(np.float64)
    atr_mat = np.vstack([p["atr"] for p in precomp_list]).astype(np.float64)
    mh_arr = np.asarray([p["mh"] for p in precomp_list], dtype=np.int32)
    stale_arr = np.asarray([p["stale"] for p in precomp_list], dtype=np.int32)
    ratch_arr = np.asarray([p["ratchet"] for p in precomp_list], dtype=np.int8)
    roll_arr = np.asarray([p.get("roll_flat", 0) for p in precomp_list], dtype=np.int8)
    eff_trail = enable_trail if enable_trail is not None else (comp_meta or {}).get("enable_trail")
    if eff_trail is True:
        trail_arr = np.asarray(
            [float(p.get("trail", 0.0)) if float(p.get("trail", 0.0)) > 0.0 else 1.8 for p in precomp_list],
            dtype=np.float64,
        )
    elif eff_trail is False:
        trail_arr = np.zeros(len(precomp_list), dtype=np.float64)
    else:
        trail_arr = np.asarray([p.get("trail", 0.0) for p in precomp_list], dtype=np.float64)
    be_trig_arr = np.asarray([p.get("be_trig", 1.25) for p in precomp_list], dtype=np.float64)
    adv_cut_arr = np.asarray([p.get("adv_cut", 0.0) for p in precomp_list], dtype=np.float64)
    prog_lock_arr = np.asarray([p.get("prog_lock", 0) for p in precomp_list], dtype=np.int8)

    sym = str(m15_ctx.get("symbol", "XAUUSD")).upper()
    spec = get_asset_spec(sym)
    ps = float(spec["pip_size"])
    comm_p, base_slip, _ = get_asset_friction(sym)
    if "bo" in m15_ctx and "ac" in m15_ctx:
        bo15, bh15, bl15, bc15 = m15_ctx["bo"], m15_ctx["bh"], m15_ctx["bl"], m15_ctx["bc"]
        ao15, ah15, al15, ac15 = m15_ctx["ao"], m15_ctx["ah"], m15_ctx["al"], m15_ctx["ac"]
    else:
        sp15 = np.maximum(np.asarray(m15_ctx["sp"], dtype=np.float64), float(spec["spread_floor_pips"]))
        half_sp = 0.5 * sp15 * ps
        wick_pad = 0.20 * sp15 * ps
        o15, h15, l15, c15 = m15_ctx["o"], m15_ctx["h"], m15_ctx["l"], m15_ctx["c"]
        bo15, bh15, bl15, bc15 = o15 - half_sp, h15 - half_sp, l15 - half_sp - wick_pad, c15 - half_sp
        ao15, ah15, al15, ac15 = o15 + half_sp, h15 + half_sp + wick_pad, l15 + half_sp, c15 + half_sp

    fri_close = m15_ctx.get("fri_close", np.zeros(int(m15_ctx["n"]), dtype=np.uint8))
    c_dow15 = m15_ctx["c_dow"] if "c_dow" in m15_ctx else m15_ctx["bars"].index.dayofweek.to_numpy(np.int8)
    meta = comp_meta or {}
    return _merge_composite_m15_kernel_v2(
        es_mat, el_mat, exs_mat, sl_mat, tp_mat, atr_mat,
        mh_arr, stale_arr, ratch_arr, roll_arr,
        trail_arr, be_trig_arr, adv_cut_arr, prog_lock_arr,
        fri_close, m15_ctx["week_end"], m15_ctx["c_hr"], c_dow15,
        bo15, bh15, bl15, bc15, ao15, ah15, al15, ac15,
        ps, float(comm_p), float(base_slip),
        int(meta.get("loss_cd", 0)),
        float(meta.get("adv_cut", 0.0)),
        int(meta.get("prog_lock", 0)),
        int(meta.get("fri_cut", 0)),
    )


def _sym_overlap_pct(ts_a: Sequence[int], ts_b: Sequence[int], tol_ms: int = 15 * 60_000) -> float:
    if not ts_a or not ts_b:
        return 0.0
    a = np.sort(np.asarray(ts_a, dtype=np.int64))
    b = np.sort(np.asarray(ts_b, dtype=np.int64))
    small, large = (a, b) if len(a) <= len(b) else (b, a)
    idx = np.searchsorted(large, small)
    matched = 0
    for i, pos in enumerate(idx):
        best_diff = tol_ms + 1
        if pos < len(large):
            best_diff = min(best_diff, abs(int(large[pos]) - int(small[i])))
        if pos > 0:
            best_diff = min(best_diff, abs(int(large[pos - 1]) - int(small[i])))
        if best_diff <= tol_ms:
            matched += 1
    return round(100.0 * float(matched) / float(len(small)), 1)


def run_multiasset_composite_search(
    sym: str,
    m15_segments: List[Dict[str, Any]],
    candidate_pool: List[Dict[str, Any]],
    max_composites: int = 8,
    require_disc_viable: bool = True,
    enable_trail: Optional[bool] = None,
    overlap_pct: float = 20.0,
) -> List[Dict[str, Any]]:
    """Builds `2X` and `3X` single-position M15 composites over orthogonal Discovery candidates."""
    spec = get_asset_spec(sym)
    max_sp = float(spec["max_spread"])
    t_risk = float(spec["target_risk_usd"])
    min_lot = float(spec["min_lot"])
    max_lot = float(spec["max_lot"])

    sorted_pool = sorted(
        candidate_pool,
        key=lambda x: (
            1 if x.get("disc_tier", "REJECTED") != "REJECTED" else 0,
            1 if str(x.get("family", "")).startswith("CM_") else 0,
            float(x.get("disc_score", 0.0)),
            float(x.get("diag_score", 0.0)),
        ),
        reverse=True,
    )
    ov_limit = float(overlap_pct)
    comps: List[Dict[str, Any]] = []
    for c in sorted_pool:
        if not c.get("disc_ts"):
            continue
        if any(_sym_overlap_pct(c["disc_ts"], sel["disc_ts"]) >= ov_limit for sel in comps):
            continue
        comps.append(c)
        if len(comps) >= 24:
            break

    if len(comps) < 2:
        return []

    tf_caches: List[Dict[int, Dict[str, Any]]] = [{} for _ in m15_segments]
    ind_caches: List[Dict[Tuple[str, int], Dict[str, Any]]] = [{} for _ in m15_segments]
    comp_seg_arrays: List[List[Dict[str, Any]]] = [
        [
            build_multiasset_m15_component_arrays(seg_ctx, c, max_sp, tf_caches[si], ind_caches[si])
            for si, seg_ctx in enumerate(m15_segments)
        ]
        for c in comps
    ]

    def _eval_idx_tuple(idxs: Tuple[int, ...]) -> Dict[str, Any]:
        sub_specs = [comps[i] for i in idxs]
        comp_meta = {"enable_trail": enable_trail} if enable_trail is not None else {}
        seg_sigs = [
            compute_multiasset_composite_m15_signals(
                m15_segments[si],
                sub_specs,
                max_sp,
                precomp_list=[comp_seg_arrays[i][si] for i in idxs],
                comp_meta=comp_meta,
                enable_trail=enable_trail,
            )
            for si in range(len(m15_segments))
        ]
        ev = evaluate_multiasset_candidate(
            m15_segments, seg_sigs, max_spread=max_sp, rollover_flat=-1,
            target_risk_usd=t_risk, min_lot=min_lot, max_lot=max_lot,
        )
        trail_tag = "TR_" if enable_trail is True else ("NT_" if enable_trail is False else "")
        comp_fam = "P3_C01_TR" if enable_trail is True else ("P3_C01_NT" if enable_trail is False else "P3_C01")
        cid = f"{sym}_P3C_{trail_tag}{len(idxs)}X_" + "_".join(f"{comps[i]['family']}M{comps[i]['tf']}" for i in idxs)
        return {
            "candidate_id": cid[:64],
            "symbol": sym,
            "family": comp_fam,
            "family_name": "PLAN3_MULTIASSET_SINGLE_POS_COMPOSITE",
            "tf": 15,
            "enable_trail": enable_trail,
            "comp_meta": comp_meta,
            "idxs": list(idxs),
            "components": [
                {
                    "candidate_id": comps[i]["candidate_id"],
                    "family": comps[i]["family"],
                    "tf": int(comps[i]["tf"]),
                    "params": dict(comps[i]["params"]),
                }
                for i in idxs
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

    n_c = len(comps)
    pair_ok = [[False] * n_c for _ in range(n_c)]
    for i in range(n_c):
        for j in range(i + 1, n_c):
            if _sym_overlap_pct(comps[i]["disc_ts"], comps[j]["disc_ts"]) < ov_limit:
                pair_ok[i][j] = pair_ok[j][i] = True

    evaluated: List[Dict[str, Any]] = []
    for i in range(n_c):
        for j in range(i + 1, n_c):
            if pair_ok[i][j]:
                evaluated.append(_eval_idx_tuple((i, j)))

    evaluated.sort(key=lambda x: (1 if x["disc_tier"] != "REJECTED" else 0, x["disc_score"], x["diag_score"]), reverse=True)
    top_2x = [tuple(e["idxs"]) for e in evaluated[:16]]
    seen_tups = set(top_2x)
    for a, b in top_2x:
        for k in range(n_c):
            if k in (a, b) or not (pair_ok[a][k] and pair_ok[b][k]):
                continue
            tup = tuple(sorted((a, b, k)))
            if tup not in seen_tups:
                seen_tups.add(tup)
                evaluated.append(_eval_idx_tuple(tup))

    evaluated.sort(
        key=lambda x: (1 if x["disc_tier"] != "REJECTED" else 0, x["disc_score"], x["diag_score"]),
        reverse=True,
    )
    out: List[Dict[str, Any]] = []
    for cand in evaluated:
        if require_disc_viable and cand["disc_tier"] == "REJECTED":
            continue
        if any(_sym_overlap_pct(cand["disc_ts"], sel["disc_ts"]) >= 35.0 for sel in out):
            continue
        out.append(cand)
        if len(out) >= max_composites:
            break
    return out


# ==============================================================================
# 7. Standalone & Composite Renderers + Gate-0 Truncation Audit
# ==============================================================================
def render_multiasset_standalone_strategy(cand: Dict[str, Any]) -> str:
    sym = str(cand["symbol"]).upper()
    spec = get_asset_spec(sym)
    family = str(cand["family"]).upper()
    tf_min = int(cand["tf"])
    params = dict(cand["params"])
    fam_name = PLAN3_FAMILY_NAMES.get(family, family)
    max_sp = float(cand.get("max_spread", spec["max_spread"]))
    t_risk = float(spec["target_risk_usd"])
    min_lot = float(spec["min_lot"])
    max_lot = float(spec["max_lot"])
    sp_floor = float(spec["spread_floor_pips"])

    return f'''#!/usr/bin/env python3
"""Plan 3 Standalone Causal Multi-Asset Strategy: {family} {fam_name} ({sym} M{tf_min})"""
from __future__ import annotations
from typing import Any, Dict, Optional, Tuple
import numpy as np
import pandas as pd
from tick_engine.core.causal_bars import align_htf_to_ltf, build_causal_time_bars, get_session_hours, resample_causal_bars
from tick_engine.core.config import PIP_SIZES, PIP_VALUES_USD
from ta_edge_sop.ta_core import adx, atr, ema, er
from ta_edge_sop.four_frontiers.plan3_multiasset_miner import (
    compute_multiasset_signals,
    compute_multiasset_week_end,
    precompute_multiasset_indicators,
    register_multiasset_specs,
)

register_multiasset_specs()

FAMILY = {family!r}
PARAMS: Dict[str, Any] = {params!r}


class Plan3MultiAssetStrategy:
    name = "{cand.get('candidate_id', f'{sym}_{family}_M{tf_min}')}"
    tf_min = {tf_min}
    max_spread = {max_sp}
    spread_floor_pips = {sp_floor}
    sizing_mode = "atr_norm"
    target_risk_usd = {t_risk}
    min_lot = {min_lot}
    max_lot = {max_lot}

    def __init__(self, symbol: str = "{sym}", asset: Optional[str] = None, pip_size: Optional[float] = None, **kwargs):
        register_multiasset_specs()
        self.symbol = (asset or symbol or "{sym}").upper()
        self.pip_size = float(pip_size if pip_size is not None else PIP_SIZES[self.symbol])

    def compute_lots(self, sl_pips: float) -> float:
        pv = float(PIP_VALUES_USD[self.symbol])
        return float(np.round(np.clip(self.target_risk_usd / (max(float(sl_pips), 5.0) * pv), self.min_lot, self.max_lot), 2))

    def generate_signals(self, ticks: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        n_ticks = len(ticks)
        sigs = np.zeros(n_ticks, dtype=np.int8)
        sl_arr = np.zeros(n_ticks, dtype=np.float64)
        tp_arr = np.zeros(n_ticks, dtype=np.float64)
        if n_ticks == 0:
            return sigs, sl_arr, tp_arr

        ps = self.pip_size
        base_bars = build_causal_time_bars(ticks, timeframe_min=15, pip_size=ps)
        if base_bars.empty:
            return sigs, sl_arr, tp_arr
        base_bars["spread_pips"] = np.maximum(base_bars["spread_pips"].to_numpy(np.float64), self.spread_floor_pips)
        bars = base_bars if self.tf_min == 15 else resample_causal_bars(base_bars, timeframe_min=self.tf_min, pip_size=ps)
        if bars.empty or len(bars) < 25:
            return sigs, sl_arr, tp_arr

        n_bars = len(bars)
        o = bars["open"].to_numpy(np.float64)
        h = bars["high"].to_numpy(np.float64)
        l = bars["low"].to_numpy(np.float64)
        c = bars["close"].to_numpy(np.float64)
        sp = np.maximum(bars["spread_pips"].to_numpy(np.float64), self.spread_floor_pips)
        o_hr = get_session_hours(bars, self.tf_min).astype(np.int8)
        c_hr = bars.index.hour.to_numpy(np.int8)
        c_dow = bars.index.dayofweek.to_numpy(np.int8)
        bms = bars["close_time_ms"].to_numpy(np.int64)
        fri_close, week_end = compute_multiasset_week_end(bms, c_dow, c_hr)

        h1 = bars if self.tf_min == 60 else resample_causal_bars(base_bars, timeframe_min=60, pip_size=ps)
        if h1.empty:
            return sigs, sl_arr, tp_arr
        h1_h, h1_l, h1_c = h1["high"].to_numpy(np.float64), h1["low"].to_numpy(np.float64), h1["close"].to_numpy(np.float64)
        h1_df = pd.DataFrame({{"atr_rel": atr(h1_h, h1_l, h1_c, 14) / np.maximum(atr(h1_h, h1_l, h1_c, 50), 1e-9)}}, index=h1.index)
        atr_rel = (h1_df if self.tf_min == 60 else align_htf_to_ltf(bars, h1_df))["atr_rel"].fillna(1.0).to_numpy(np.float64)

        h4 = bars if self.tf_min == 240 else resample_causal_bars(base_bars, timeframe_min=240, pip_size=ps)
        if h4.empty:
            return sigs, sl_arr, tp_arr
        h4_h, h4_l_a, h4_c = h4["high"].to_numpy(np.float64), h4["low"].to_numpy(np.float64), h4["close"].to_numpy(np.float64)
        h4_df = pd.DataFrame(
            {{
                "h4_e20": ema(h4_c, 20),
                "h4_e50": ema(h4_c, 50),
                "h4_e90": ema(h4_c, 90),
                "h4_adx14": adx(h4_h, h4_l_a, h4_c, 14),
                "h4_atr": np.maximum(atr(h4_h, h4_l_a, h4_c, 14) / ps, 3.0),
            }},
            index=h4.index,
        )
        h4_al = h4_df if self.tf_min == 240 else align_htf_to_ltf(bars, h4_df)
        h4_e20 = h4_al["h4_e20"].to_numpy(np.float64)
        h4_e50 = h4_al["h4_e50"].to_numpy(np.float64)
        h4_e90 = h4_al["h4_e90"].to_numpy(np.float64)
        h4_adx14 = h4_al["h4_adx14"].to_numpy(np.float64)
        h4_atr = h4_al["h4_atr"].to_numpy(np.float64)
        h4_slope = (h4_e20 - h4_e50) / np.maximum(h4_atr * ps, 1e-9)
        d1_slope = (h4_e20 - h4_e90) / np.maximum(h4_atr * ps, 1e-9)

        ctx = {{
            "symbol": self.symbol, "n": n_bars, "tf": self.tf_min, "ps": ps, "bars": bars, "cm": bms,
            "o": o, "h": h, "l": l, "c": c, "sp": sp, "o_hr": o_hr, "c_hr": c_hr, "c_dow": c_dow,
            "fri_close": fri_close, "week_end": week_end,
            "atr_rel": atr_rel, "er20": er(c, 20), "h4_adx14": h4_adx14,
            "h4_bull": np.isfinite(h4_e50) & (h4_e20 > h4_e50),
            "h4_bear": np.isfinite(h4_e50) & (h4_e20 < h4_e50),
            "h4_not_strong_bear": np.isfinite(h4_slope) & (h4_slope >= -0.7),
            "h4_not_strong_bull": np.isfinite(h4_slope) & (h4_slope <= 0.7),
            "d1_bull": np.isfinite(h4_e90) & (h4_e20 > h4_e90),
            "d1_bear": np.isfinite(h4_e90) & (h4_e20 < h4_e90),
            "d1_not_runaway_bear": np.isfinite(d1_slope) & (d1_slope >= -1.1),
            "d1_not_runaway_bull": np.isfinite(d1_slope) & (d1_slope <= 1.1),
        }}
        ind = precompute_multiasset_indicators(FAMILY, ctx)
        bar_sigs, bar_sl, bar_tp, _ = compute_multiasset_signals(FAMILY, ind, PARAMS, self.max_spread)

        tick_ts = ticks["timestamp"]
        t_bid = ticks["bid"]
        t_ask = ticks["ask"]
        for bi in np.where(bar_sigs != 0)[0]:
            ti = int(np.searchsorted(tick_ts, bms[bi], side="left"))
            if 0 <= ti < n_ticks:
                bs = bar_sigs[bi]
                if bs == 2 or ((t_ask[ti] - t_bid[ti]) / ps <= self.max_spread):
                    sigs[ti] = bs
                    sl_arr[ti] = bar_sl[bi]
                    tp_arr[ti] = bar_tp[bi]
        return sigs, sl_arr, tp_arr


Strategy = Plan3MultiAssetStrategy
'''


def render_multiasset_composite_strategy(cand: Dict[str, Any]) -> str:
    sym = str(cand["symbol"]).upper()
    spec = get_asset_spec(sym)
    cid = str(cand["candidate_id"])
    specs = [{"family": c["family"], "tf": int(c["tf"]), "params": dict(c["params"])} for c in cand["components"]]
    comp_meta = dict(cand.get("comp_meta", {}))
    if "enable_trail" in cand and cand["enable_trail"] is not None and "enable_trail" not in comp_meta:
        comp_meta["enable_trail"] = bool(cand["enable_trail"])
    max_sp = float(cand.get("max_spread", spec["max_spread"]))
    t_risk = float(spec["target_risk_usd"])
    min_lot = float(spec["min_lot"])
    max_lot = float(spec["max_lot"])
    sp_floor = float(spec["spread_floor_pips"])

    return f'''#!/usr/bin/env python3
"""Plan 3 Standalone Multi-Asset Composite Strategy: {cid} ({sym})"""
from __future__ import annotations
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from tick_engine.core.causal_bars import align_htf_to_ltf, build_causal_time_bars, get_session_hours, resample_causal_bars
from tick_engine.core.config import PIP_SIZES, PIP_VALUES_USD
from ta_edge_sop.ta_core import adx, atr, ema, er
from ta_edge_sop.four_frontiers.plan3_multiasset_miner import (
    compute_multiasset_composite_m15_signals,
    compute_multiasset_week_end,
    register_multiasset_specs,
)

register_multiasset_specs()

COMPONENTS: List[Dict[str, Any]] = {specs!r}
COMP_META: Dict[str, Any] = {comp_meta!r}


class Plan3CompositeStrategy:
    name = "{cid}"
    tf_min = 15
    max_spread = {max_sp}
    spread_floor_pips = {sp_floor}
    sizing_mode = "atr_norm"
    target_risk_usd = {t_risk}
    min_lot = {min_lot}
    max_lot = {max_lot}

    def __init__(self, symbol: str = "{sym}", asset: Optional[str] = None, pip_size: Optional[float] = None, **kwargs):
        register_multiasset_specs()
        self.symbol = (asset or symbol or "{sym}").upper()
        self.pip_size = float(pip_size if pip_size is not None else PIP_SIZES[self.symbol])

    def compute_lots(self, sl_pips: float) -> float:
        pv = float(PIP_VALUES_USD[self.symbol])
        return float(np.round(np.clip(self.target_risk_usd / (max(float(sl_pips), 5.0) * pv), self.min_lot, self.max_lot), 2))

    def generate_signals(self, ticks: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        n_ticks = len(ticks)
        sigs = np.zeros(n_ticks, dtype=np.int8)
        sl_arr = np.zeros(n_ticks, dtype=np.float64)
        tp_arr = np.zeros(n_ticks, dtype=np.float64)
        if n_ticks == 0:
            return sigs, sl_arr, tp_arr

        ps = self.pip_size
        bars = build_causal_time_bars(ticks, timeframe_min=15, pip_size=ps)
        if bars.empty or len(bars) < 25:
            return sigs, sl_arr, tp_arr
        bars["spread_pips"] = np.maximum(bars["spread_pips"].to_numpy(np.float64), self.spread_floor_pips)

        n_bars = len(bars)
        o = bars["open"].to_numpy(np.float64)
        h = bars["high"].to_numpy(np.float64)
        l = bars["low"].to_numpy(np.float64)
        c = bars["close"].to_numpy(np.float64)
        sp = np.maximum(bars["spread_pips"].to_numpy(np.float64), self.spread_floor_pips)
        o_hr = get_session_hours(bars, 15).astype(np.int8)
        c_hr = bars.index.hour.to_numpy(np.int8)
        c_dow = bars.index.dayofweek.to_numpy(np.int8)
        bms = bars["close_time_ms"].to_numpy(np.int64)
        fri_close, week_end = compute_multiasset_week_end(bms, c_dow, c_hr)

        h1 = resample_causal_bars(bars, timeframe_min=60, pip_size=ps)
        if h1.empty:
            return sigs, sl_arr, tp_arr
        h1_h, h1_l, h1_c = h1["high"].to_numpy(np.float64), h1["low"].to_numpy(np.float64), h1["close"].to_numpy(np.float64)
        h1_df = pd.DataFrame({{"atr_rel": atr(h1_h, h1_l, h1_c, 14) / np.maximum(atr(h1_h, h1_l, h1_c, 50), 1e-9)}}, index=h1.index)
        atr_rel = align_htf_to_ltf(bars, h1_df)["atr_rel"].fillna(1.0).to_numpy(np.float64)

        h4 = resample_causal_bars(bars, timeframe_min=240, pip_size=ps)
        if h4.empty:
            return sigs, sl_arr, tp_arr
        h4_h, h4_l_a, h4_c = h4["high"].to_numpy(np.float64), h4["low"].to_numpy(np.float64), h4["close"].to_numpy(np.float64)
        h4_df = pd.DataFrame(
            {{
                "h4_e20": ema(h4_c, 20),
                "h4_e50": ema(h4_c, 50),
                "h4_e90": ema(h4_c, 90),
                "h4_adx14": adx(h4_h, h4_l_a, h4_c, 14),
                "h4_atr": np.maximum(atr(h4_h, h4_l_a, h4_c, 14) / ps, 3.0),
            }},
            index=h4.index,
        )
        h4_al = align_htf_to_ltf(bars, h4_df)
        h4_e20 = h4_al["h4_e20"].to_numpy(np.float64)
        h4_e50 = h4_al["h4_e50"].to_numpy(np.float64)
        h4_e90 = h4_al["h4_e90"].to_numpy(np.float64)
        h4_adx14 = h4_al["h4_adx14"].to_numpy(np.float64)
        h4_atr = h4_al["h4_atr"].to_numpy(np.float64)
        h4_slope = (h4_e20 - h4_e50) / np.maximum(h4_atr * ps, 1e-9)
        d1_slope = (h4_e20 - h4_e90) / np.maximum(h4_atr * ps, 1e-9)

        m15_ctx = {{
            "symbol": self.symbol, "n": n_bars, "tf": 15, "ps": ps, "bars": bars, "cm": bms,
            "o": o, "h": h, "l": l, "c": c, "sp": sp, "o_hr": o_hr, "c_hr": c_hr, "c_dow": c_dow,
            "fri_close": fri_close, "week_end": week_end,
            "atr_rel": atr_rel, "er20": er(c, 20), "h4_adx14": h4_adx14,
            "h4_bull": np.isfinite(h4_e50) & (h4_e20 > h4_e50),
            "h4_bear": np.isfinite(h4_e50) & (h4_e20 < h4_e50),
            "h4_not_strong_bear": np.isfinite(h4_slope) & (h4_slope >= -0.7),
            "h4_not_strong_bull": np.isfinite(h4_slope) & (h4_slope <= 0.7),
            "d1_bull": np.isfinite(h4_e90) & (h4_e20 > h4_e90),
            "d1_bear": np.isfinite(h4_e90) & (h4_e20 < h4_e90),
            "d1_not_runaway_bear": np.isfinite(d1_slope) & (d1_slope >= -1.1),
            "d1_not_runaway_bull": np.isfinite(d1_slope) & (d1_slope <= 1.1),
        }}
        bar_sigs, bar_sl, bar_tp = compute_multiasset_composite_m15_signals(
            m15_ctx, COMPONENTS, self.max_spread, comp_meta=COMP_META
        )

        tick_ts = ticks["timestamp"]
        t_bid = ticks["bid"]
        t_ask = ticks["ask"]
        for bi in np.where(bar_sigs != 0)[0]:
            ti = int(np.searchsorted(tick_ts, bms[bi], side="left"))
            if 0 <= ti < n_ticks:
                bs = bar_sigs[bi]
                if bs == 2 or ((t_ask[ti] - t_bid[ti]) / ps <= self.max_spread):
                    sigs[ti] = bs
                    sl_arr[ti] = bar_sl[bi]
                    tp_arr[ti] = bar_tp[bi]
        return sigs, sl_arr, tp_arr


Strategy = Plan3CompositeStrategy
'''


def verify_rendered_multiasset_strategy(code_str: str, symbol: str) -> Dict[str, Any]:
    """
    Runs the canonical `smoke_test_rendered_strategy(code_str, symbol=symbol)` AND
    an asset-scaled multi-week Gate-0 truncation audit so signals are strictly verified
    at realistic price magnitudes (`0` violations required).
    """
    register_multiasset_specs()
    smoke = smoke_test_rendered_strategy(code_str, symbol=symbol)
    if not smoke["ok"] or smoke["violations"] != 0:
        return smoke

    # Secondary asset-scaled synthetic check to ensure >= 1 emitted signal is also truncation-tested
    spec = get_asset_spec(symbol)
    ps = float(spec["pip_size"])
    ns: Dict[str, Any] = {"__name__": "p3_smoke_scaled", "__file__": str(ROOT_DIR / "v5.0" / "p3_smoke.py")}
    exec(compile(code_str, "<p3_smoke_scaled>", "exec"), ns)
    inst = ns["Strategy"](symbol=symbol, asset=symbol, pip_size=ps)

    base_px = {
        "XAUUSD": 1950.0,
        "XAGUSD": 24.0,
        "WTIUSD": 75.0,
        "BCOUSD": 79.0,
        "SPXUSD": 4500.0,
        "UKXGBP": 7600.0,
        "UDXUSD": 103.0,
        "GRXEUR": 18500.0,
        "JPXJPY": 38000.0,
        "FRXEUR": 7600.0,
        "ETXEUR": 4900.0,
        "HKXHKD": 20000.0,
    }.get(symbol, 100.0)
    amp_px = base_px * 0.025
    n = 12000
    ts0 = int(pd.Timestamp("2025-01-20T00:00:00Z").timestamp() * 1000)
    ticks = np.zeros(n, dtype=TICK_DTYPE)
    ticks["timestamp"] = ts0 + np.arange(n, dtype=np.int64) * 300_000
    t_lin = np.linspace(0.0, 22.0 * np.pi, n)
    mid = (
        base_px
        + amp_px * np.sin(t_lin)
        + 0.35 * amp_px * np.cos(2.13 * t_lin)
        + 0.40 * amp_px * (np.sin(4.3 * t_lin) ** 3)
    )
    half_sp = (float(spec["spread_floor_pips"]) * ps) * 0.5
    ticks["bid"] = mid - half_sp
    ticks["ask"] = mid + half_sp

    res = inst.generate_signals(ticks)
    sigs, sl_a, tp_a = res[0], res[1], res[2]
    nz = np.where(sigs != 0)[0]
    violations = 0
    tested = 0
    for idx in nz[:3]:
        tested += 1
        tr_res = inst.generate_signals(ticks[: idx + 1].copy())
        if int(tr_res[0][idx]) != int(sigs[idx]):
            violations += 1
        if abs(float(tr_res[1][idx]) - float(sl_a[idx])) > 1e-6:
            violations += 1
        if abs(float(tr_res[2][idx]) - float(tp_a[idx])) > 1e-6:
            violations += 1

    return {
        "ok": bool(smoke["ok"] and violations == 0),
        "emitted_signals": int(max(smoke["emitted_signals"], len(nz))),
        "tested_signals": int(max(smoke["tested_signals"], tested)),
        "violations": int(smoke["violations"] + violations),
    }


# ==============================================================================
# 8. Blind Raw-Tick Holdout Evaluator & XAUUSD Modern 2023-2025 OOS
# ==============================================================================
def _load_shard_chunk_with_warmup(shard_dir: Path, chunk_weeks: List[int]) -> Tuple[np.ndarray, int]:
    if not chunk_weeks:
        return np.empty(0, dtype=TICK_DTYPE), 0
    first_w = int(chunk_weeks[0])
    parts: List[np.ndarray] = []
    warmup_cnt = 0
    for w in range(max(1, first_w - WARMUP_PREV_WEEKS), first_w):
        wp = _find_week_parquet(shard_dir, w)
        if wp is not None:
            arr = load_ticks(wp)
            if len(arr) > 0:
                parts.append(arr)
                warmup_cnt += len(arr)
    target_cnt = 0
    for w in chunk_weeks:
        tp = _find_week_parquet(shard_dir, int(w))
        if tp is not None:
            arr = load_ticks(tp)
            if len(arr) > 0:
                parts.append(arr)
                target_cnt += len(arr)
    if target_cnt == 0 or not parts:
        return np.empty(0, dtype=TICK_DTYPE), 0
    if len(parts) == 1:
        return parts[0], warmup_cnt
    return np.concatenate(parts), warmup_cnt


def _widen_spread(ticks: np.ndarray, mult: float) -> np.ndarray:
    out = ticks.copy()
    mid = 0.5 * (ticks["bid"] + ticks["ask"])
    half_sp = 0.5 * (ticks["ask"] - ticks["bid"]) * float(mult)
    out["bid"] = mid - half_sp
    out["ask"] = mid + half_sp
    return out


def _eval_multiasset_holdout_chunk(
    args: Tuple[str, List[int], str, float, float, float, float, List[Tuple[str, str]]]
) -> Dict[str, Any]:
    shard_dir_str, chunk_weeks, symbol, pip_size, comm_pips, base_slip, stress_slip, strat_codes = args
    register_multiasset_specs()
    shard_dir = Path(shard_dir_str)
    ticks, w_cnt = _load_shard_chunk_with_warmup(shard_dir, chunk_weeks)
    if len(ticks) <= 500 or len(ticks) <= w_cnt:
        return {"chunk": chunk_weeks[0], "results": {}}

    ticks_st = _widen_spread(ticks, 1.30)
    min_entry_ts = int(ticks["timestamp"][w_cnt]) if 0 < w_cnt < len(ticks) else 0
    spec = get_asset_spec(symbol)
    t_risk = float(spec["target_risk_usd"])
    min_lot = float(spec["min_lot"])
    max_lot = float(spec["max_lot"])

    chunk_res: Dict[str, Any] = {}
    for cid, code_str in strat_codes:
        ns: Dict[str, Any] = {"__name__": f"p3_holdout_{cid}", "__file__": str(ROOT_DIR / "v5.0" / f"{cid}.py")}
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
                sl_st_list = [float(sl_by_ts_st.get(int(st), 30.0)) for st in tr_st["signal_time"]]
            else:
                sl_st_list = []
        else:
            p_st, ex_st, sl_st_list = [], [], []

        chunk_res[cid] = {
            "p_base": p_base,
            "ts_base": ts_base,
            "ex_base": ex_base,
            "p_st": p_st,
            "ex_st": ex_st,
            "sl_base": sl_base,
            "sl_st": sl_st_list,
            "t_risk": t_risk,
            "min_lot": min_lot,
            "max_lot": max_lot,
        }
    return {"chunk": chunk_weeks[0], "results": chunk_res}


def _run_raw_tick_span(
    symbol: str,
    shard_dir: Path,
    weeks: List[int],
    items: List[Dict[str, Any]],
    era_key: str,
    workers: int = 2,
) -> None:
    if not items or not weeks:
        return
    spec = get_asset_spec(symbol)
    ps = float(spec["pip_size"])
    pip_val = float(spec["pip_val_usd"])
    comm_p, base_slip, stress_slip = get_asset_friction(symbol)
    t_risk = float(spec["target_risk_usd"])
    min_l = float(spec["min_lot"])
    max_l = float(spec["max_lot"])

    chunks = [weeks[i : i + 10] for i in range(0, len(weeks), 10)]
    strat_codes = [(f["candidate_id"], f["code_str"]) for f in items]
    tasks = [
        (str(shard_dir), ch, symbol, ps, comm_p, base_slip, stress_slip, strat_codes)
        for ch in chunks
    ]
    agg: Dict[str, Dict[str, Any]] = {
        f["candidate_id"]: {
            "p_base": [], "ts_base": [], "ex_base": [],
            "p_st": [], "ex_st": [], "sl_base": [], "sl_st": [],
        }
        for f in items
    }

    n_w = min(max(1, int(workers)), 4)
    if n_w == 1 or len(tasks) <= 2:
        outs = [_eval_multiasset_holdout_chunk(t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=n_w, mp_context=mp.get_context("spawn")) as pool:
            outs = list(pool.map(_eval_multiasset_holdout_chunk, tasks, chunksize=1))

    for out in outs:
        for cid, rec in out["results"].items():
            agg[cid]["p_base"].extend(rec["p_base"])
            agg[cid]["ts_base"].extend(rec["ts_base"])
            agg[cid]["ex_base"].extend(rec.get("ex_base", []))
            agg[cid]["p_st"].extend(rec["p_st"])
            agg[cid]["ex_st"].extend(rec.get("ex_st", []))
            agg[cid]["sl_base"].extend(rec.get("sl_base", []))
            agg[cid]["sl_st"].extend(rec.get("sl_st", []))

    yrs = max(len(weeks) / 52.0, 0.1)
    for f in items:
        cid = f["candidate_id"]
        p_arr = np.asarray(agg[cid]["p_base"], dtype=np.float64)
        st_arr = np.asarray(agg[cid]["p_st"], dtype=np.float64)
        sl_arr = np.asarray(agg[cid]["sl_base"], dtype=np.float64)
        sl_st_arr = np.asarray(agg[cid]["sl_st"], dtype=np.float64)

        f[era_key] = compute_account_metrics(
            p_arr, symbol, years=yrs, entry_sl_pips=sl_arr,
            target_risk_usd=t_risk, min_lot=min_l, max_lot=max_l,
        )
        f[f"{era_key}_stress"] = compute_account_metrics(
            st_arr, symbol, years=yrs, entry_sl_pips=sl_st_arr,
            target_risk_usd=t_risk, min_lot=min_l, max_lot=max_l,
        )
        lots_b = (
            np.round(np.clip(t_risk / (np.maximum(sl_arr, 5.0) * pip_val), min_l, max_l), 2)
            if len(p_arr) > 0 else np.empty(0, dtype=np.float64)
        )
        lots_s = (
            np.round(np.clip(t_risk / (np.maximum(sl_st_arr, 5.0) * pip_val), min_l, max_l), 2)
            if len(st_arr) > 0 else np.empty(0, dtype=np.float64)
        )
        ret_pct = (p_arr * lots_b * pip_val) / 100.0 if len(p_arr) > 0 else np.empty(0, dtype=np.float64)
        st_ret_pct = (st_arr * lots_s * pip_val) / 100.0 if len(st_arr) > 0 else np.empty(0, dtype=np.float64)

        f[f"{era_key}_ts"] = sorted(int(x) for x in agg[cid]["ts_base"])
        f[f"{era_key}_tr"] = [[int(ts), round(float(r), 4)] for ts, r in sorted(zip(agg[cid]["ex_base"], ret_pct.tolist()))]
        f[f"{era_key}_stress_tr"] = [[int(ts), round(float(r), 4)] for ts, r in sorted(zip(agg[cid]["ex_st"], st_ret_pct.tolist()))]


def evaluate_multiasset_finalists_holdout(
    symbol: str,
    shard_dir: Path,
    split: Dict[str, Any],
    finalists: List[Dict[str, Any]],
    workers: int = 2,
    modern_shard_dir: Optional[Path] = None,
    modern_weeks: Optional[List[int]] = None,
) -> Dict[str, Any]:
    if not finalists:
        return {"modern_oos_evaluated": 0}

    _run_raw_tick_span(symbol, shard_dir, split["holdout_a"], finalists, "holdout_era_a", workers=workers)
    _run_raw_tick_span(symbol, shard_dir, split["holdout_b"], finalists, "holdout_era_b", workers=workers)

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

    certified = [f for f in finalists if f.get("holdout_tier") in CERTIFIED_TIERS]
    modern_summary: Dict[str, Any] = {"modern_oos_evaluated": 0}
    if symbol == "XAUUSD" and certified and modern_shard_dir is not None and modern_weeks:
        _run_raw_tick_span(
            symbol, modern_shard_dir, modern_weeks, certified, "modern_2023_2025_oos", workers=workers
        )
        modern_summary = {
            "modern_oos_evaluated": len(certified),
            "modern_oos_weeks": len(modern_weeks),
            "modern_oos_positive": sum(
                1 for f in certified
                if f.get("modern_2023_2025_oos", {}).get("net", 0.0) > 0.0
                and f.get("modern_2023_2025_oos_stress", {}).get("net", 0.0) > 0.0
            ),
        }
    return modern_summary


# ==============================================================================
# 9. End-to-End Asset Mining, Composite Selection & CLI Entrypoint
# ==============================================================================
def _select_standalone_finalists(
    sym: str,
    disc_survivors: List[Dict[str, Any]],
    max_standalone: int = 12,
    per_fam_cap: int = 2,
) -> List[Dict[str, Any]]:
    if not disc_survivors or max_standalone <= 0:
        return []
    ordered = sorted(
        disc_survivors,
        key=lambda x: (
            1 if str(x.get("family", "")).startswith("CM_") else 0,
            float(x.get("disc_score", 0.0)),
            float(x.get("diag_score", 0.0)),
        ),
        reverse=True,
    )
    finalists: List[Dict[str, Any]] = []
    per_fam_counts: Dict[str, int] = {}
    picked: set = set()
    rejected: set = set()

    for enforce_cap in (True, False):
        if len(finalists) >= max_standalone:
            break
        for idx, cand in enumerate(ordered):
            if idx in picked or idx in rejected:
                continue
            fkey = str(cand.get("family", "")).upper()
            if enforce_cap and per_fam_counts.get(fkey, 0) >= per_fam_cap:
                continue
            if any(_sym_overlap_pct(cand["disc_ts"], sel["disc_ts"]) >= 35.0 for sel in finalists):
                rejected.add(idx)
                continue
            code_str = render_multiasset_standalone_strategy(cand)
            smoke = verify_rendered_multiasset_strategy(code_str, sym)
            if not smoke["ok"]:
                print(f"  [GATE-0 FAIL] {cand['candidate_id']} smoke={smoke}", flush=True)
                rejected.add(idx)
                continue
            cand["code_str"] = code_str
            cand["smoke"] = smoke
            finalists.append(cand)
            picked.add(idx)
            per_fam_counts[fkey] = per_fam_counts.get(fkey, 0) + 1
            if len(finalists) >= max_standalone:
                break
    return finalists


def mine_and_certify_asset(
    symbol: str,
    input_root: Path = Path("/kaggle/input"),
    work_dir: Path = Path("/tmp/multiasset_ticks"),
    out_dir: Path = Path("/kaggle/working"),
    timeframes: Sequence[int] = DEFAULT_TIMEFRAMES,
    families: Sequence[str] = PLAN3_ALL_FAMILIES,
    workers: int = 2,
    max_standalone: int = 12,
    max_composites: int = 8,
    wave: str = "wave1",
) -> Dict[str, Any]:
    t0 = time.time()
    wave_norm = str(wave).strip().lower()
    if wave_norm not in ("wave1", "wave2"):
        raise ValueError(f"Unsupported wave={wave!r}; expected 'wave1' or 'wave2'.")
    spec = get_asset_spec(symbol)
    sym = spec["symbol"]
    max_sp = float(spec["max_spread"])
    t_risk = float(spec["target_risk_usd"])
    min_lot = float(spec["min_lot"])
    max_lot = float(spec["max_lot"])
    tfs = [int(tf) for tf in timeframes]
    accel_type, accel_name = _detect_accelerator()

    print(
        f"[PLAN3 START] {sym} ({spec['asset_class']}) | Accel={accel_type} ({accel_name}) | "
        f"TFs={tfs} | fams={len(families)} | risk=${t_risk} lots=[{min_lot},{max_lot}]",
        flush=True,
    )

    main_files, modern_files = discover_asset_tick_files(sym, input_root=input_root)
    if not main_files:
        raise FileNotFoundError(f"No raw tick files found for {sym} under {input_root}")

    sym_shard_dir = work_dir / sym
    ingest_info = ingest_files_to_weekly_shards(main_files, sym_shard_dir, sym)
    n_weeks = int(ingest_info["week_count"])
    split = compute_centered_6way_split(n_weeks)
    print(
        f"[INGEST {sym}] files={len(main_files)} weeks={n_weeks} ticks={ingest_info['total_ticks']:,} | "
        f"Disc={len(split['discovery_weeks'])}w Holdout={len(split['holdout_weeks'])}w",
        flush=True,
    )

    modern_shard_dir: Optional[Path] = None
    modern_weeks: List[int] = []
    if sym == "XAUUSD" and modern_files:
        modern_shard_dir = work_dir / f"{sym}_MODERN_2023_2025"
        mod_info = ingest_files_to_weekly_shards(modern_files, modern_shard_dir, sym)
        modern_weeks = list(range(1, int(mod_info["week_count"]) + 1))
        print(
            f"[INGEST XAUUSD MODERN_OOS] files={len(modern_files)} weeks={len(modern_weeks)} "
            f"ticks={mod_info['total_ticks']:,}",
            flush=True,
        )

    disc_pq = work_dir / f"{sym}_disc_m15.parquet"
    build_multiasset_disc_m15_cache(sym, sym_shard_dir, split, disc_pq, workers=workers)

    tf_segments: Dict[int, List[Dict[str, Any]]] = {
        tf: load_multiasset_tf_segments(sym, disc_pq, split, tf) for tf in sorted(set(tfs) | {15})
    }

    tested_configs = 0
    total_grid_configs = 0
    disc_survivors: List[Dict[str, Any]] = []
    diag_pool: List[Dict[str, Any]] = []

    for fam in families:
        fam_code = str(fam).strip().upper()
        grid = build_multiasset_family_grid(fam_code)
        if not grid:
            continue
        fam_hits = 0
        for tf_min in tfs:
            segments = tf_segments[tf_min]
            inds = [precompute_multiasset_indicators(fam_code, ctx) for ctx in segments]
            total_grid_configs += len(grid)
            eval_idxs = (
                _tensor_prescreen_multiasset(fam_code, segments, inds, grid, max_sp, sym, accel_type, top_k=120)
                if len(grid) > 200
                else list(range(len(grid)))
            )
            tot_bars = sum(int(ctx["n"]) for ctx in segments)
            min_sig_cnt = 40 if tot_bars >= 5000 else max(3, tot_bars // 120)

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
                if tot_cnt < min_sig_cnt:
                    continue
                roll_flat = int(params.get("roll_flat", 0))
                ev = evaluate_multiasset_candidate(
                    segments, seg_sigs, max_spread=max_sp, rollover_flat=roll_flat,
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
                if (
                    ev["tier"] != "REJECTED"
                    or (
                        ev["seg_a"]["net"] > 0.0
                        and ev["seg_b"]["net"] > 0.0
                    )
                ):
                    rec["disc_ts"] = ev["trade_ts"]
                diag_pool.append(rec)
                if ev["tier"] != "REJECTED":
                    fam_hits += 1
                    rec_surv = dict(rec)
                    rec_surv["disc_ts"] = ev["trade_ts"]
                    disc_survivors.append(rec_surv)
        print(f"  [DISC {sym} {fam_code}] grid={len(grid)}/TF | survivors={fam_hits}", flush=True)

    standalone_finalists = _select_standalone_finalists(sym, disc_survivors, max_standalone=max_standalone, per_fam_cap=2)

    comp_pool: List[Dict[str, Any]] = list(disc_survivors)
    comp_overlap = 20.0
    if len(disc_survivors) < 8:
        comp_overlap = 25.0
        comp_seen_ids = {str(d["candidate_id"]) for d in comp_pool}
        pos_diag = sorted(
            [
                d for d in diag_pool
                if d.get("disc_ts")
                and str(d["candidate_id"]) not in comp_seen_ids
                and float(d.get("disc_era_a", {}).get("net", 0.0)) > 0.0
                and float(d.get("disc_era_b", {}).get("net", 0.0)) > 0.0
            ],
            key=lambda x: (float(x.get("diag_score", 0.0)), float(x.get("disc_score", 0.0))),
            reverse=True,
        )
        for d in pos_diag:
            if any(_sym_overlap_pct(d["disc_ts"], sel["disc_ts"]) >= 25.0 for sel in comp_pool):
                continue
            comp_pool.append(d)
            if len(comp_pool) >= 24:
                break

    comp_finalists: List[Dict[str, Any]] = []
    if wave_norm == "wave2":
        half_cap = max(1, (max_composites + 1) // 2)
        for tr_flag, cap in ((True, half_cap), (False, max(1, max_composites - half_cap))):
            tr_cands = run_multiasset_composite_search(
                sym,
                tf_segments[15],
                comp_pool,
                max_composites=cap,
                require_disc_viable=True,
                enable_trail=tr_flag,
                overlap_pct=comp_overlap,
            )
            mode_accepted: List[Dict[str, Any]] = []
            for cc in tr_cands:
                if any(_sym_overlap_pct(cc["disc_ts"], sf["disc_ts"]) >= 35.0 for sf in standalone_finalists):
                    continue
                if any(_sym_overlap_pct(cc["disc_ts"], ma["disc_ts"]) >= 35.0 for ma in mode_accepted):
                    continue
                code_str = render_multiasset_composite_strategy(cc)
                smoke = verify_rendered_multiasset_strategy(code_str, sym)
                if not smoke["ok"]:
                    print(f"  [GATE-0 COMP FAIL] {cc['candidate_id']} smoke={smoke}", flush=True)
                    continue
                cc["code_str"] = code_str
                cc["smoke"] = smoke
                mode_accepted.append(cc)
                comp_finalists.append(cc)
                if len(mode_accepted) >= cap:
                    break
    else:
        comp_cands = run_multiasset_composite_search(
            sym,
            tf_segments[15],
            comp_pool,
            max_composites=max_composites,
            require_disc_viable=True,
            overlap_pct=comp_overlap,
        )
        for cc in comp_cands:
            if any(_sym_overlap_pct(cc["disc_ts"], sf["disc_ts"]) >= 35.0 for sf in standalone_finalists):
                continue
            code_str = render_multiasset_composite_strategy(cc)
            smoke = verify_rendered_multiasset_strategy(code_str, sym)
            if not smoke["ok"]:
                print(f"  [GATE-0 COMP FAIL] {cc['candidate_id']} smoke={smoke}", flush=True)
                continue
            cc["code_str"] = code_str
            cc["smoke"] = smoke
            comp_finalists.append(cc)
            if len(comp_finalists) >= max_composites:
                break

    finalists = standalone_finalists + comp_finalists
    print(
        f"[PLAN3 HOLDOUT {sym}] grid_total={total_grid_configs} tested={tested_configs} "
        f"disc_surv={len(disc_survivors)} standalone={len(standalone_finalists)} comp={len(comp_finalists)}",
        flush=True,
    )

    modern_summary = evaluate_multiasset_finalists_holdout(
        sym, sym_shard_dir, split, finalists, workers=workers,
        modern_shard_dir=modern_shard_dir, modern_weeks=modern_weeks,
    )
    certified = [f for f in finalists if f.get("holdout_tier") in CERTIFIED_TIERS]

    for f in finalists:
        ha = f.get("holdout_era_a", {})
        hb = f.get("holdout_era_b", {})
        hv = f.get("holdout_viability", {})
        print(
            f"  [{f.get('holdout_tier', 'N/A'):<19}] {f['candidate_id']} | "
            f"Comb={hv.get('comb_ann_return_pct', 0.0):+.2f}%/yr WorstDD={hv.get('worst_dd_pct', 0.0):.2f}% Calmar={hv.get('worst_calmar', 0.0):.2f} | "
            f"EraA={ha.get('ann_return_pct', 0.0):+.2f}%/yr PF={ha.get('pf', 0.0):.2f} ({ha.get('trades', 0)}t) | "
            f"EraB={hb.get('ann_return_pct', 0.0):+.2f}%/yr PF={hb.get('pf', 0.0):.2f} ({hb.get('trades', 0)}t)",
            flush=True,
        )
        if f.get("holdout_tier") not in CERTIFIED_TIERS:
            f.pop("code_str", None)
            for tk in ("holdout_era_a_tr", "holdout_era_b_tr", "holdout_era_a_stress_tr", "holdout_era_b_stress_tr"):
                f.pop(tk, None)
        f.pop("disc_ts", None)

    diag_pool.sort(key=lambda x: (1 if x["disc_tier"] != "REJECTED" else 0, x["diag_score"]), reverse=True)
    top_diag = [{k: v for k, v in d.items() if k != "disc_ts"} for d in diag_pool[:8]]

    out_dir.mkdir(parents=True, exist_ok=True)
    rep_name = f"{sym.lower()}_plan3_w2_multiasset_report.json" if wave_norm == "wave2" else f"{sym.lower()}_plan3_multiasset_report.json"
    out_path = out_dir / rep_name
    report: Dict[str, Any] = {
        "plan": "PLAN3_MULTIASSET",
        "wave": wave_norm,
        "timeframes": tfs,
        "symbol": sym,
        "asset_class": spec["asset_class"],
        "spec": spec,
        "split": {
            "total_weeks": split["total_weeks"],
            "seg0_count": len(split["seg0"]),
            "seg1_count": len(split["seg1"]),
            "holdout_a_count": len(split["holdout_a"]),
            "holdout_b_count": len(split["holdout_b"]),
            "seg2_count": len(split["seg2"]),
            "seg3_count": len(split["seg3"]),
        },
        "ingest_summary": ingest_info,
        "modern_2023_2025_oos": modern_summary,
        "accel_type": accel_type,
        "accel_name": accel_name,
        "host_cpus": os.cpu_count() or 4,
        "families_count": len(families),
        "total_grid_configs": total_grid_configs,
        "tested_configs": tested_configs,
        "disc_survivors_count": len(disc_survivors),
        "holdout_finalists_count": len(finalists),
        "certified_count": len(certified),
        "elapsed_s": round(time.time() - t0, 1),
        "top_disc_diagnostic": top_diag,
        "finalists": finalists,
    }
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"[PLAN3 DONE] {sym} | certified={len(certified)}/{len(finalists)} | "
        f"elapsed={report['elapsed_s']}s | saved={out_path}",
        flush=True,
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Plan 3 Non-FX Multi-Asset Discovery + Blind Raw-Tick Holdout Miner.")
    parser.add_argument("--wave", choices=["wave1", "wave2"], default="wave1", help="Mining wave preset (wave1 or wave2).")
    parser.add_argument("--assets", default="", help="Comma-separated Plan 3 asset symbols (defaults to wave preset).")
    parser.add_argument("--input-root", default="/kaggle/input", help="Root folder containing Kaggle input datasets.")
    parser.add_argument("--work-dir", default="/tmp/multiasset_ticks", help="Streaming weekly parquet & M15 cache dir.")
    parser.add_argument("--out-dir", default="/kaggle/working", help="Output directory for reports.")
    parser.add_argument("--timeframes", default="", help="Comma-separated timeframes in minutes (defaults to wave preset).")
    parser.add_argument("--families", default="", help="Comma-separated families (defaults to wave preset).")
    parser.add_argument("--workers", type=int, default=2, help="Max worker processes.")
    parser.add_argument("--max-standalone", type=int, default=12)
    parser.add_argument("--max-composites", type=int, default=8)
    args = parser.parse_args()

    wave_norm = str(args.wave).strip().lower()
    raw_assets = args.assets.strip() if args.assets.strip() else ",".join(
        PLAN3_WAVE2_ASSETS if wave_norm == "wave2" else PLAN3_WAVE1_ASSETS
    )
    raw_tfs = args.timeframes.strip() if args.timeframes.strip() else ",".join(
        str(tf) for tf in (WAVE2_TIMEFRAMES if wave_norm == "wave2" else DEFAULT_TIMEFRAMES)
    )
    raw_fams = args.families.strip() if args.families.strip() else ",".join(
        PLAN3_ALL_FAMILIES if wave_norm == "wave2" else PLAN3_WAVE1_FAMILIES
    )

    assets = [a.strip().upper() for a in raw_assets.split(",") if a.strip()]
    tfs = [int(x.strip()) for x in raw_tfs.split(",") if x.strip()]
    fams = [f.strip().upper() for f in raw_fams.split(",") if f.strip()]

    for sym in assets:
        get_asset_spec(sym)

    for sym in assets:
        mine_and_certify_asset(
            symbol=sym,
            input_root=Path(args.input_root),
            work_dir=Path(args.work_dir),
            out_dir=Path(args.out_dir),
            timeframes=tfs,
            families=fams,
            workers=int(args.workers),
            max_standalone=int(args.max_standalone),
            max_composites=int(args.max_composites),
            wave=wave_norm,
        )


if __name__ == "__main__":
    main()
