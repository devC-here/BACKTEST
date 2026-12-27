#!/usr/bin/env python3
"""
Wave 11 K1 4-Slot Strictly-Causal 15-Symbol 10-Year M15 Bar+Microstructure Panel Dispatcher
(`scripts/dispatch_k1_v52_m15_panel_10yr.py`)
==========================================================================================
Stages, self-tests, validates, pushes, monitors, and harvests 4 concurrent Kaggle `K1`
(`devchaudharyyyy`) kernels performing a single-pass week-by-week streaming tick-to-M15
aggregation (zero strategy loops, low RAM) across ALL `15` allow-listed symbols:

  1. `w11_cpu_fx_s14`     (CPU):          EURUSD, USDCAD, AUDJPY, AUDUSD
  2. `w11_tpu_fx_s5`      (TPU TpuV5E8):  EURJPY
  3. `w11_gpu1_fx_s6_xau` (GPU Tesla T4): GBPUSD, GBPJPY, USDCHF, XAUUSD
  4. `w11_gpu2_indices6`  (GPU Tesla T4): DJI30, FRXEUR, GER40, HKXHKD, SPXUSD, UKXGBP

Safety & Governance:
  - Strictly K1 (`iid == 1`, `devchaudharyyyy`) ONLY; never reads `.kaggle_accounts`
    or touches K2..K5.
  - K1-only code sync via `scripts/sync_kaggle_code.py` (`push_code_sync([1], force=True)`).
  - Enforces `"is_private": true` and `"enable_internet": false`.
  - Dynamic `_excluded_symbol_tokens()` guard: zero literal excluded-symbol tokens
    anywhere in the dispatcher, staged manifests, or generated `run_w11_panel.py`.
  - Zero bare currency symbols anywhere in code comments, JSON manifests, summaries, or logs.

Usage (PowerShell 5.1, OPENBLAS_NUM_THREADS=1):
  .venv\\Scripts\\python.exe -u scripts/dispatch_k1_v52_m15_panel_10yr.py --self-test
  .venv\\Scripts\\python.exe -u scripts/dispatch_k1_v52_m15_panel_10yr.py --dry-run
  .venv\\Scripts\\python.exe -u scripts/dispatch_k1_v52_m15_panel_10yr.py --push [--skip-sync]
  .venv\\Scripts\\python.exe -u scripts/dispatch_k1_v52_m15_panel_10yr.py --status
  .venv\\Scripts\\python.exe -u scripts/dispatch_k1_v52_m15_panel_10yr.py --harvest
"""
from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import ast
from collections.abc import Mapping
from datetime import datetime, timezone
import importlib
import json
import math
from pathlib import Path
import re
import shutil
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from kaggle.api.kaggle_api_extended import slugify  # noqa: E402
from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelSessionStatusRequest  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from ta_edge_sop.kaggle_accounts import (  # noqa: E402
    CODE_SYNC_SLUG,
    build_kaggle_client,
    get_instance_info,
    run_kaggle_cli,
)

K1_IID: int = 1
K1_USERNAME: str = "devchaudharyyyy"
MACRO_HUB_USER: str = "devchaudharyyy2"
PUSH_PACE_SEC: float = 8.0
EXPECTED_SYMBOL_COUNT: int = 15
CANON_ERAS: Tuple[str, str] = ("era_2015_2019", "era_2021_2026")
EXPECTED_BLOCK_COUNT: int = EXPECTED_SYMBOL_COUNT * len(CANON_ERAS)
M15_MS: int = 15 * 60_000
PARQUET_COMPRESSION: str = "zstd"

STAGE_ROOT: Path = ROOT_DIR / "kaggle_runs" / "wave11_m15_panel"
HARVEST_DIR: Path = STAGE_ROOT / "harvest"
DISPATCH_MANIFEST_PATH: Path = STAGE_ROOT / "wave11_dispatch_manifest.json"

CROSS_MARKET_DIR: Path = ROOT_DIR / "v5.2" / "cross_market"
MERGED_PANEL_PATH: Path = CROSS_MARKET_DIR / "v52_15sym_10yr_m15_panel.parquet"
MERGED_MANIFEST_PATH: Path = CROSS_MARKET_DIR / "v52_15sym_m15_panel_manifest.json"

FOREX_8_SYMBOLS: Tuple[str, ...] = (
    "AUDJPY",
    "AUDUSD",
    "EURJPY",
    "EURUSD",
    "GBPJPY",
    "GBPUSD",
    "USDCAD",
    "USDCHF",
)
METAL_1_SYMBOLS: Tuple[str, ...] = ("XAUUSD",)
INDICES_6_SYMBOLS: Tuple[str, ...] = ("DJI30", "FRXEUR", "GER40", "HKXHKD", "SPXUSD", "UKXGBP")
ALLOWED_15_SYMBOLS: Tuple[str, ...] = tuple(sorted(FOREX_8_SYMBOLS + METAL_1_SYMBOLS + INDICES_6_SYMBOLS))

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

SLOT_ORDER: Tuple[str, ...] = (
    "w11_cpu_fx_s14",
    "w11_tpu_fx_s5",
    "w11_gpu1_fx_s6_xau",
    "w11_gpu2_indices6",
)

SLOT_DEFINITIONS: Tuple[Dict[str, Any], ...] = (
    {
        "slot": "w11_cpu_fx_s14",
        "accel": "cpu",
        "machine_shape": None,
        "slug": f"{K1_USERNAME}/trd-k1-w11-cpu-m15-fx-s14",
        "title": "TRD K1 W11 CPU M15 FX S14",
        "symbols": ("EURUSD", "USDCAD", "AUDJPY", "AUDUSD"),
        "datasets": (
            f"{MACRO_HUB_USER}/trd-10yr-ticks-shard-1",
            f"{MACRO_HUB_USER}/trd-10yr-ticks-shard-4",
            f"{K1_USERNAME}/{CODE_SYNC_SLUG}",
        ),
    },
    {
        "slot": "w11_tpu_fx_s5",
        "accel": "tpu",
        "machine_shape": "TpuV5E8",
        "slug": f"{K1_USERNAME}/trd-k1-w11-tpu-m15-fx-s5",
        "title": "TRD K1 W11 TPU M15 FX S5",
        "symbols": ("EURJPY",),
        "datasets": (
            f"{MACRO_HUB_USER}/trd-10yr-ticks-shard-5",
            f"{K1_USERNAME}/{CODE_SYNC_SLUG}",
        ),
    },
    {
        "slot": "w11_gpu1_fx_s6_xau",
        "accel": "gpu",
        "machine_shape": "NvidiaTeslaT4",
        "slug": f"{K1_USERNAME}/trd-k1-w11-gpu1-m15-fx-s6-xau",
        "title": "TRD K1 W11 GPU1 M15 FX S6 XAU",
        "symbols": ("GBPUSD", "GBPJPY", "USDCHF", "XAUUSD"),
        "datasets": (
            f"{MACRO_HUB_USER}/trd-10yr-ticks-shard-6",
            f"{MACRO_HUB_USER}/trd-10yr-macro-xauusd",
            f"{K1_USERNAME}/{CODE_SYNC_SLUG}",
        ),
    },
    {
        "slot": "w11_gpu2_indices6",
        "accel": "gpu",
        "machine_shape": "NvidiaTeslaT4",
        "slug": f"{K1_USERNAME}/trd-k1-w11-gpu2-m15-indices6",
        "title": "TRD K1 W11 GPU2 M15 Indices6",
        "symbols": ("DJI30", "FRXEUR", "GER40", "HKXHKD", "SPXUSD", "UKXGBP"),
        "datasets": (
            f"{MACRO_HUB_USER}/trd-10yr-macro-dji30",
            f"{MACRO_HUB_USER}/trd-10yr-macro-frxeur",
            f"{MACRO_HUB_USER}/trd-10yr-macro-ger40",
            f"{MACRO_HUB_USER}/trd-10yr-macro-hkxhkd",
            f"{MACRO_HUB_USER}/trd-10yr-macro-spxusd",
            f"{MACRO_HUB_USER}/trd-10yr-macro-ukxgbp",
            f"{K1_USERNAME}/{CODE_SYNC_SLUG}",
        ),
    },
)

DATASET_SLUG_RE = re.compile(r"\A[a-z0-9][a-z0-9-]*/[a-z0-9][a-z0-9-]*\Z")
_FORBIDDEN_CURRENCY_CHAR = chr(36)


# ---------------------------------------------------------------------------
# Dynamic Exclusion Guard & Safe Atomic I/O
# ---------------------------------------------------------------------------
def _excluded_symbol_tokens() -> Tuple[str, ...]:
    """Constructs excluded symbol tokens dynamically with zero literal occurrences."""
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


def _assert_no_excluded_tokens(text: str, context: str = "") -> None:
    low = text.lower()
    for tok in _excluded_symbol_tokens():
        if tok.lower() in low:
            raise AssertionError(f"Excluded symbol token detected in {context or 'payload'}")


def _assert_zero_currency_char(text: str, context: str = "") -> None:
    if _FORBIDDEN_CURRENCY_CHAR in text:
        raise AssertionError(f"Forbidden bare currency symbol detected in {context or 'payload'}")


def _assert_allowed_symbol(symbol: str) -> str:
    sym = str(symbol).strip().upper().split(".", 1)[0]
    if not sym:
        raise ValueError("Empty symbol identifier")
    _assert_no_excluded_tokens(sym, f"symbol {sym!r}")
    if sym not in ALLOWED_15_SYMBOLS:
        raise AssertionError(f"Symbol {sym!r} is outside the allow-listed {EXPECTED_SYMBOL_COUNT} symbols")
    return sym


def _assert_k1_only_auth() -> Dict[str, Any]:
    info = get_instance_info(K1_IID)
    user = str(info.get("username") or "").strip()
    iid = int(info.get("instance_id", K1_IID))
    if iid != K1_IID or user.lower() != K1_USERNAME:
        raise AssertionError(
            f"Strictly K1 ({K1_USERNAME}) allowed; got iid={iid!r}, username={user!r}"
        )
    return dict(info)


def _sanitize_zero_currency(obj: Any) -> Any:
    if isinstance(obj, Mapping):
        return {str(k): _sanitize_zero_currency(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_zero_currency(v) for v in obj]
    if isinstance(obj, str):
        return obj.replace(_FORBIDDEN_CURRENCY_CHAR, "") if _FORBIDDEN_CURRENCY_CHAR in obj else obj
    if isinstance(obj, float):
        if math.isinf(obj):
            return 99.99 if obj > 0 else -99.99
        return round(obj, 6) if math.isfinite(obj) else 0.0
    if isinstance(obj, Path):
        return str(obj).replace(_FORBIDDEN_CURRENCY_CHAR, "")
    return obj


def _atomic_write_text(path: Path, text: str, check_zero_currency: bool = True) -> None:
    if check_zero_currency:
        _assert_zero_currency_char(text, str(path))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = path.with_name(f".{path.name}.tmp.{os.getpid()}.{threading.get_ident()}")
    tmp_p.write_text(text, encoding="utf-8")
    os.replace(tmp_p, path)


def _atomic_write_json(path: Path, payload: Any, check_zero_currency: bool = True) -> None:
    clean = _sanitize_zero_currency(payload) if check_zero_currency else payload
    text = json.dumps(clean, indent=2)
    _atomic_write_text(path, text, check_zero_currency=check_zero_currency)


# ---------------------------------------------------------------------------
# Generated Kaggle Kernel (`run_w11_panel.py`) Template
# ---------------------------------------------------------------------------
KERNEL_TEMPLATE = r'''#!/usr/bin/env python3
"""
TRD K1 Wave 11 Strictly-Causal M15 Bar+Microstructure Panel Kernel (`__SLOT_ID__`, `__ACCEL__`)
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

SLOT_ID = __SLOT_ID_REPR__
SLOT_ACCEL = __SLOT_ACCEL_REPR__
SLOT_SYMBOLS = tuple(__SLOT_SYMBOLS_REPR__)
ALLOWED_15_SYMBOLS = tuple(__ALLOWED_15_REPR__)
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
'''


# ---------------------------------------------------------------------------
# Kernel Rendering, Staging, Validation & Dry-Run
# ---------------------------------------------------------------------------
def render_kernel_source(slot_spec: Mapping[str, Any]) -> str:
    slot_id = str(slot_spec["slot"])
    accel = str(slot_spec["accel"]).lower()
    symbols = tuple(_assert_allowed_symbol(s) for s in slot_spec["symbols"])
    return (
        KERNEL_TEMPLATE
        .replace("__SLOT_ID__", slot_id)
        .replace("__ACCEL__", accel.upper())
        .replace("__SLOT_ID_REPR__", repr(slot_id))
        .replace("__SLOT_ACCEL_REPR__", repr(accel))
        .replace("__SLOT_SYMBOLS_REPR__", repr(symbols))
        .replace("__ALLOWED_15_REPR__", repr(ALLOWED_15_SYMBOLS))
    )


def _load_kernel_module_from_source(script_src: str) -> Dict[str, Any]:
    ns: Dict[str, Any] = {"__name__": "w11_panel_selftest_mod"}
    exec(compile(script_src, "<run_w11_panel.py>", "exec"), ns)
    return ns


def build_slot_bundle(
    slot_spec: Mapping[str, Any],
    *,
    stage_root: Optional[Path] = None,
) -> Dict[str, Any]:
    _assert_k1_only_auth()
    slot_id = str(slot_spec["slot"])
    accel = str(slot_spec["accel"]).lower()
    machine_shape = slot_spec.get("machine_shape")
    slug = str(slot_spec["slug"])
    title = str(slot_spec["title"])
    symbols = tuple(_assert_allowed_symbol(s) for s in slot_spec["symbols"])
    datasets = list(slot_spec["datasets"])

    script_src = render_kernel_source(slot_spec)
    sroot = stage_root if stage_root is not None else STAGE_ROOT
    kdir = sroot / slot_id
    kdir.mkdir(parents=True, exist_ok=True)
    py_path = kdir / "run_w11_panel.py"
    meta_path = kdir / "kernel-metadata.json"

    meta: Dict[str, Any] = {
        "id": slug,
        "title": title,
        "code_file": "run_w11_panel.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": (accel == "gpu"),
        "enable_tpu": (accel == "tpu"),
        "enable_internet": False,
        "dataset_sources": datasets,
        "competition_sources": [],
        "kernel_sources": [],
    }
    if machine_shape:
        meta["machine_shape"] = str(machine_shape)

    _atomic_write_text(py_path, script_src, check_zero_currency=True)
    _atomic_write_json(meta_path, meta, check_zero_currency=True)

    bundle = {
        "slot": slot_id,
        "accel": accel,
        "machine_shape": machine_shape,
        "username": K1_USERNAME,
        "slug": slug,
        "title": title,
        "symbols": list(symbols),
        "datasets": datasets,
        "kdir": str(kdir),
        "py_file": str(py_path),
        "meta_file": str(meta_path),
        "meta": meta,
    }
    validate_slot_bundle(bundle, slot_spec=slot_spec)
    return bundle


def validate_slot_bundle(bundle: Mapping[str, Any], *, slot_spec: Mapping[str, Any]) -> None:
    slot_id = str(bundle["slot"])
    meta = dict(bundle["meta"])
    py_path = Path(bundle["py_file"])
    code_txt = py_path.read_text(encoding="utf-8")
    ast.parse(code_txt)

    if meta.get("is_private") is not True:
        raise AssertionError(f"{slot_id}: is_private must be True")
    if meta.get("enable_internet") is not False:
        raise AssertionError(f"{slot_id}: enable_internet must be False")
    if meta.get("code_file") != "run_w11_panel.py":
        raise AssertionError(f"{slot_id}: code_file must be run_w11_panel.py")

    owner, tail = str(meta["id"]).split("/", 1)
    if owner != K1_USERNAME:
        raise AssertionError(f"{slot_id}: slug owner must be {K1_USERNAME}, got {owner!r}")
    if slugify(str(meta["title"])) != tail:
        raise AssertionError(f"{slot_id}: title {meta['title']!r} -> {slugify(str(meta['title']))!r} != {tail!r}")

    accel = str(slot_spec["accel"]).lower()
    if accel == "cpu":
        assert meta.get("enable_gpu") is False and meta.get("enable_tpu") is False
        assert "machine_shape" not in meta
    elif accel == "tpu":
        assert meta.get("enable_tpu") is True and meta.get("enable_gpu") is False
        assert meta.get("machine_shape") == "TpuV5E8"
    elif accel == "gpu":
        assert meta.get("enable_gpu") is True and meta.get("enable_tpu") is False
        assert meta.get("machine_shape") == "NvidiaTeslaT4"

    ds = list(meta.get("dataset_sources") or [])
    expected_ds = list(slot_spec["datasets"])
    if ds != expected_ds:
        raise AssertionError(f"{slot_id}: dataset_sources mismatch {ds} != {expected_ds}")
    for d in ds:
        if not DATASET_SLUG_RE.match(d):
            raise AssertionError(f"{slot_id}: invalid dataset slug format {d!r}")

    for marker in ("rglob(", "build_causal_time_bars", "_compute_m15_micro_numba", "_compute_m15_micro_numpy", "m15_panel_", "slot_summary.json"):
        if marker not in code_txt:
            raise AssertionError(f"{slot_id}: run_w11_panel.py missing required marker {marker!r}")

    meta_txt = json.dumps(meta)
    for label, text in (("kernel-metadata", meta_txt), ("run_w11_panel.py", code_txt)):
        _assert_no_excluded_tokens(text, f"{slot_id}:{label}")
        _assert_zero_currency_char(text, f"{slot_id}:{label}")


def _filter_slot_specs(slots_arg: str = "") -> List[Dict[str, Any]]:
    specs = [dict(sp) for sp in SLOT_DEFINITIONS]
    if not slots_arg or not str(slots_arg).strip():
        return specs
    want = [tok.strip() for tok in str(slots_arg).split(",") if tok.strip()]
    unknown = [w for w in want if w not in SLOT_ORDER]
    if unknown:
        raise ValueError(f"Unknown slot IDs {unknown}; valid: {SLOT_ORDER}")
    by_id = {sp["slot"]: sp for sp in specs}
    return [by_id[w] for w in want if w in by_id]


def _verify_runtime_imports() -> Tuple[List[str], Dict[str, float]]:
    required_modules = (
        "numpy",
        "pandas",
        "pyarrow",
        "pyarrow.parquet",
        "tick_engine.core.config",
        "tick_engine.core.causal_bars",
        "tick_engine.core.dataloader",
        "tick_engine.core.engine",
        "ta_edge_sop.ta_core",
        "ta_edge_sop.whitebox_meta_features",
        "ta_edge_sop.four_frontiers.dukascopy_macro_miner",
    )
    loaded: List[str] = []
    for mod_name in required_modules:
        importlib.import_module(mod_name)
        loaded.append(mod_name)

    from ta_edge_sop.four_frontiers.dukascopy_macro_miner import register_macro_miner_specs
    from tick_engine.core.config import PIP_SIZES

    register_macro_miner_specs()
    pip_map: Dict[str, float] = {}
    for sym in ALLOWED_15_SYMBOLS:
        if sym not in PIP_SIZES:
            raise KeyError(f"Missing pip_size for {sym}")
        ps = float(PIP_SIZES[sym])
        if not math.isfinite(ps) or ps <= 0.0:
            raise ValueError(f"Invalid pip_size for {sym}: {ps!r}")
        pip_map[sym] = ps
    return loaded, pip_map


def _save_dispatch_manifest(
    bundles: Sequence[Mapping[str, Any]],
    *,
    mode: str,
    partial: bool = False,
    stage_root: Optional[Path] = None,
) -> Path:
    sroot = stage_root if stage_root is not None else STAGE_ROOT
    mpath = sroot / DISPATCH_MANIFEST_PATH.name
    order_map = {sid: idx for idx, sid in enumerate(SLOT_ORDER)}

    rows = [
        {
            "slot": b["slot"],
            "accel": b["accel"],
            "machine_shape": b.get("machine_shape"),
            "iid": K1_IID,
            "username": K1_USERNAME,
            "slug": b["slug"],
            "title": b["title"],
            "symbols": list(b["symbols"]),
            "datasets": list(b["datasets"]),
            "kdir": b["kdir"],
            **({k: b[k] for k in ("push_rc", "push_out", "pushed_at_utc") if k in b}),
        }
        for b in bundles
    ]

    if partial and mpath.is_file():
        try:
            old = json.loads(mpath.read_text(encoding="utf-8"))
            by_slot = {str(r["slot"]): r for r in (old.get("slots") or []) if isinstance(r, Mapping) and r.get("slot")}
        except Exception:
            by_slot = {}
        for r in rows:
            by_slot[str(r["slot"])] = r
        merged = sorted(by_slot.values(), key=lambda r: order_map.get(str(r.get("slot", "")), 999))
    else:
        merged = sorted(rows, key=lambda r: order_map.get(str(r.get("slot", "")), 999))

    payload = {
        "instance": K1_IID,
        "username": K1_USERNAME,
        "mode": mode,
        "schema_columns": list(PANEL_COLUMNS),
        "compression": PARQUET_COMPRESSION,
        "expected_symbols": list(ALLOWED_15_SYMBOLS),
        "expected_eras": list(CANON_ERAS),
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "slots": merged,
    }
    _assert_no_excluded_tokens(json.dumps(payload), "wave11_dispatch_manifest")
    _atomic_write_json(mpath, payload, check_zero_currency=True)
    return mpath


# ---------------------------------------------------------------------------
# Self-Test (Exact Streaming Parity, Mid-Bar Unsorted Splits & Gate-0 Proof)
# ---------------------------------------------------------------------------
def _concat_blocks(blocks: Sequence[Dict[str, np.ndarray]]) -> Dict[str, np.ndarray]:
    if not blocks:
        return {
            "bar_close_ms": np.empty(0, dtype=np.int64),
            "open": np.empty(0, dtype=np.float32),
            "high": np.empty(0, dtype=np.float32),
            "low": np.empty(0, dtype=np.float32),
            "close": np.empty(0, dtype=np.float32),
            "mean_spread_pips": np.empty(0, dtype=np.float32),
            "tick_count": np.empty(0, dtype=np.int32),
            "m15_ofi": np.empty(0, dtype=np.float32),
            "m15_rv": np.empty(0, dtype=np.float32),
            "m15_bv": np.empty(0, dtype=np.float32),
        }
    return {k: np.concatenate([b[k] for b in blocks]) for k in blocks[0].keys()}


def _assert_blocks_bit_equal(a: Dict[str, np.ndarray], b: Dict[str, np.ndarray], label: str) -> float:
    keys = ("bar_close_ms", "open", "high", "low", "close", "mean_spread_pips", "tick_count", "m15_ofi", "m15_rv", "m15_bv")
    max_diff = 0.0
    for k in keys:
        va = a[k]
        vb = b[k]
        if va.shape != vb.shape:
            raise AssertionError(f"{label}: {k} shape mismatch {va.shape} vs {vb.shape}")
        if va.dtype != vb.dtype:
            raise AssertionError(f"{label}: {k} dtype mismatch {va.dtype} vs {vb.dtype}")
        if k in ("bar_close_ms", "tick_count"):
            if not np.array_equal(va, vb):
                bad = int(np.count_nonzero(va != vb))
                raise AssertionError(f"{label}: {k} exact mismatch ({bad} rows)")
        else:
            if bool(np.any(np.isinf(va))) or bool(np.any(np.isinf(vb))):
                raise AssertionError(f"{label}: {k} contains inf")
            na_a = np.isnan(va)
            na_b = np.isnan(vb)
            if not np.array_equal(na_a, na_b):
                raise AssertionError(f"{label}: {k} NaN mask mismatch ({int(na_a.sum())} vs {int(na_b.sum())})")
            fin = ~na_a
            if bool(np.any(fin)):
                diff = float(np.max(np.abs(va[fin].astype(np.float64) - vb[fin].astype(np.float64))))
                max_diff = max(max_diff, diff)
                if diff != 0.0:
                    raise AssertionError(f"{label}: {k} max_abs_diff={diff}")
    return max_diff


def _assert_monotonic_clean_block(blk: Dict[str, np.ndarray], label: str) -> None:
    cms = blk["bar_close_ms"]
    if len(cms) == 0:
        raise AssertionError(f"{label}: empty block")
    if len(cms) > 1 and not bool(np.all(cms[1:] > cms[:-1])):
        raise AssertionError(f"{label}: bar_close_ms is not strictly unique and monotonic")
    for k in ("open", "high", "low", "close"):
        if not bool(np.all(np.isfinite(blk[k]))):
            raise AssertionError(f"{label}: non-finite values in {k}")
    for k in ("mean_spread_pips", "m15_ofi", "m15_rv", "m15_bv"):
        if bool(np.any(np.isinf(blk[k]))):
            raise AssertionError(f"{label}: inf detected in {k}")


def _make_synthetic_ticks(tick_dtype: np.dtype, pip_size: float = 0.0001) -> np.ndarray:
    """
    Constructs a multi-week synthetic tick array containing:
      - Normal weekday trading across 3 weeks
      - Intentional mid-M15-bar splits with duplicate timestamps
      - Exact 900_000 ms bar-boundary ticks
      - Unsorted ticks spanning a week boundary inside the same M15 bin
      - One isolated NaN bid/ask tick (testing float32 sanitization)
    """
    rng = np.random.default_rng(20261225)
    base_ms = int(pd.Timestamp("2024-01-01T00:00:00Z").value // 1_000_000)
    parts_ts: List[np.ndarray] = []
    for w in range(3):
        w_start = base_ms + w * 7 * 86_400_000
        # 24 hours per week spread over multiple M15 bars (fast & dense enough for rich RV/BV)
        offsets = np.sort(rng.integers(0, 24 * 3_600_000, size=8_000, dtype=np.int64))
        parts_ts.append(w_start + offsets)
    # Inject exact M15 boundaries and a timestamp tie
    b_exact = np.array([
        base_ms + 900_000,
        base_ms + 900_000,
        base_ms + 2 * 900_000 - 1,
        base_ms + 2 * 900_000,
        base_ms + 7 * 86_400_000 + 3 * 900_000 + 123,
        base_ms + 7 * 86_400_000 + 3 * 900_000 + 123,
    ], dtype=np.int64)
    ts = np.sort(np.concatenate((*parts_ts, b_exact)))
    n = len(ts)
    steps = rng.normal(0.0, 0.00004, size=n)
    jumps = rng.random(n) < 0.004
    steps[jumps] += rng.normal(0.0, 0.0005, size=int(np.sum(jumps)))
    mid = 1.1000 * np.exp(np.cumsum(steps))
    sp = np.maximum(0.2 * pip_size, (0.6 + 1.5 * rng.random(n)) * pip_size)

    arr = np.empty(n, dtype=tick_dtype)
    arr["timestamp"] = ts
    arr["bid"] = mid - 0.5 * sp
    arr["ask"] = mid + 0.5 * sp
    # Inject one non-finite quote mid-bar (must never corrupt OHLC or emit inf)
    nan_pos = n // 3
    arr["bid"][nan_pos] = np.nan
    arr["ask"][nan_pos] = np.nan
    return arr


def _split_mid_bar_with_unsorted_boundary(ticks_sorted: np.ndarray) -> List[Tuple[int, np.ndarray]]:
    """
    Splits sorted ticks into 5 artificial weeks such that:
      - Week 0/1, 1/2, 2/3, 3/4 cuts land RIGHT INSIDE occupied M15 bars.
      - Week 2 contains a single-bin tail and Week 3 is empty (edge case).
      - Boundary ticks around Week 0/1 and Week 1/2 are shuffled out of order inside the split M15 bin.
    """
    ts = ticks_sorted["timestamp"]
    bins = ts // M15_MS
    uniq_bins = np.unique(bins)
    assert len(uniq_bins) >= 12, "Need >= 12 occupied M15 bins for mid-bar split test"

    rng = np.random.default_rng(9001)
    cut_bins = [uniq_bins[len(uniq_bins) // 5], uniq_bins[(2 * len(uniq_bins)) // 5], uniq_bins[(3 * len(uniq_bins)) // 5], uniq_bins[(4 * len(uniq_bins)) // 5]]
    cut_indices: List[int] = []
    for cb in cut_bins:
        lo = int(np.searchsorted(bins, cb, side="left"))
        hi = int(np.searchsorted(bins, cb, side="right"))
        if hi - lo >= 2:
            mid = (lo + hi) // 2
        else:
            mid = hi
        cut_indices.append(mid)

    # First ensure unsorted boundary inside week 0's tail bin and week 1's head bin
    w0 = ticks_sorted[: cut_indices[0]].copy()
    w1 = ticks_sorted[cut_indices[0] : cut_indices[1]].copy()
    w2 = ticks_sorted[cut_indices[1] : cut_indices[2]].copy()
    w3 = ticks_sorted[:0].copy()  # intentional empty week
    w4 = ticks_sorted[cut_indices[2] : cut_indices[3]].copy()
    w5 = ticks_sorted[cut_indices[3] :].copy()

    # Reverse last few ticks strictly inside w0's final M15 bin (same ts ties preserved if distinct ts)
    b0_last = int(w0["timestamp"][-1]) // M15_MS
    b0_lo = int(np.searchsorted(w0["timestamp"], b0_last * M15_MS, side="left"))
    if len(w0) - b0_lo >= 4:
        # Swap a strict-timestamp pair so mergesort must actually run
        sub = w0[b0_lo:]
        uniq_sub_ts = np.unique(sub["timestamp"])
        if len(uniq_sub_ts) >= 2:
            order_sub = np.argsort(rng.random(len(sub)), kind="mergesort")
            # Keep duplicate-timestamp relative order identical to sorted original so tie order stays canonical
            ts_sub_vals = sub["timestamp"]
            if len(np.unique(ts_sub_vals)) == len(ts_sub_vals):
                w0[b0_lo:] = sub[order_sub]
            else:
                # Reverse order across distinct timestamp groups only
                grp_ids = np.unique(ts_sub_vals, return_inverse=True)[1]
                rev_grp = np.max(grp_ids) - grp_ids
                stable_ord = np.argsort(rev_grp, kind="mergesort")
                w0[b0_lo:] = sub[stable_ord]

    # Swap distinct timestamp groups at head of w1 inside the split M15 bin
    b1_first = int(w1["timestamp"][0]) // M15_MS
    b1_hi = int(np.searchsorted(w1["timestamp"], (b1_first + 1) * M15_MS, side="left"))
    if b1_hi >= 4:
        sub1 = w1[:b1_hi]
        grp_ids1 = np.unique(sub1["timestamp"], return_inverse=True)[1]
        if int(np.max(grp_ids1)) >= 1:
            rev_grp1 = np.max(grp_ids1) - grp_ids1
            w1[:b1_hi] = sub1[np.argsort(rev_grp1, kind="mergesort")]

    return [(0, w0), (1, w1), (2, w2), (3, w3), (4, w4), (5, w5)]


def _run_dataset_self_test(
    label: str,
    ticks_sorted: np.ndarray,
    pip_size: float,
    kmod: Dict[str, Any],
    build_bars_fn: Any,
    micro_nb_fn: Any,
    micro_np_fn: Any,
    n_cuts: int = 10,
) -> None:
    # 1. Single-array reference
    ref_blk = kmod["_build_m15_block_from_sorted_ticks"](ticks_sorted, pip_size, build_bars_fn, micro_nb_fn)
    assert ref_blk is not None
    _assert_monotonic_clean_block(ref_blk, f"{label}:ref")

    # 2. Streaming with intentional mid-M15-bar splits + unsorted boundary ticks + empty week
    week_splits = _split_mid_bar_with_unsorted_boundary(ticks_sorted)
    stats: Dict[str, int] = {}
    stream_parts = list(
        kmod["_stream_weeks_to_m15_blocks"](
            week_splits, pip_size, build_bars_fn, micro_nb_fn, stats_out=stats
        )
    )
    stream_blk = _concat_blocks(stream_parts)
    _assert_monotonic_clean_block(stream_blk, f"{label}:stream")
    split_diff = _assert_blocks_bit_equal(ref_blk, stream_blk, f"{label}:split_parity")
    assert stats["total_ticks"] == len(ticks_sorted)

    # 3. Single-bin carry-only week edge case (every tick of chunk sits inside one bin)
    first_bin = int(ticks_sorted["timestamp"][0]) // M15_MS
    b_hi = int(np.searchsorted(ticks_sorted["timestamp"], (first_bin + 1) * M15_MS, side="left"))
    single_bin_splits = [(0, ticks_sorted[:b_hi]), (1, ticks_sorted[b_hi:])]
    sb_blk = _concat_blocks(
        list(kmod["_stream_weeks_to_m15_blocks"](single_bin_splits, pip_size, build_bars_fn, micro_nb_fn))
    )
    _assert_blocks_bit_equal(ref_blk, sb_blk, f"{label}:single_bin_carry")

    # 4. NumPy fallback parity vs Numba kernel
    ref_np = kmod["_build_m15_block_from_sorted_ticks"](ticks_sorted, pip_size, build_bars_fn, micro_np_fn)
    assert ref_np is not None
    np_diff = _assert_blocks_bit_equal(ref_blk, ref_np, f"{label}:numba_vs_numpy")

    # 5. Gate-0 prefix-truncation causality proof across 10 cut points (mix of exact closes & mid-bar cuts)
    cms = ref_blk["bar_close_ms"]
    n_bars = len(cms)
    assert n_bars >= n_cuts, f"{label}: need >= {n_cuts} bars for Gate-0 cuts, got {n_bars}"
    cut_indices = np.unique(np.linspace(1, n_bars - 1, n_cuts).astype(np.int64))
    cut_ts_list: List[int] = []
    for pos_i, bi in enumerate(cut_indices):
        if pos_i % 2 == 0:
            # Exact bar close timestamp
            cut_ts_list.append(int(cms[bi]))
        else:
            # Mid-bar timestamp inside (close - 900_000, close)
            cut_ts_list.append(int(cms[bi]) - 321_000)
    max_g0_diff = 0.0
    for ci, t_cut in enumerate(cut_ts_list):
        t_idx = int(np.searchsorted(ticks_sorted["timestamp"], t_cut, side="right"))
        t_trunc = ticks_sorted[:t_idx]
        trunc_blk = kmod["_build_m15_block_from_sorted_ticks"](t_trunc, pip_size, build_bars_fn, micro_nb_fn)
        mask = cms <= t_cut
        assert bool(np.any(mask)), f"{label}: cut {ci} yielded zero expected bars"
        assert trunc_blk is not None
        # Compare strictly completed bars (bar_close_ms <= t_cut)
        t_mask = trunc_blk["bar_close_ms"] <= t_cut
        ref_slice = {k: v[mask] for k, v in ref_blk.items()}
        tr_slice = {k: v[t_mask] for k, v in trunc_blk.items()}
        d = _assert_blocks_bit_equal(ref_slice, tr_slice, f"{label}:gate0_cut{ci}@{t_cut}")
        max_g0_diff = max(max_g0_diff, d)

    # 6. Arrow schema & zstd round-trip
    tbl = kmod["_block_dict_to_arrow_table"]("GER40" if "GER40" in label else "EURUSD", CANON_ERAS[0], stream_blk)
    assert tbl.schema.equals(PANEL_ARROW_SCHEMA, check_metadata=False)
    buf = pa.BufferOutputStream()
    pq.write_table(tbl, buf, compression=PARQUET_COMPRESSION)
    rt = pq.read_table(pa.BufferReader(buf.getvalue()))
    assert rt.num_rows == len(stream_blk["bar_close_ms"])
    assert rt.schema.equals(PANEL_ARROW_SCHEMA, check_metadata=False)

    print(
        f"[SELF-TEST OK] {label}: ticks={len(ticks_sorted):,} bars={n_bars:,} "
        f"split_diff={split_diff:.1f} numba_vs_np_diff={np_diff:.1f} "
        f"gate0_cuts={len(cut_ts_list)} gate0_max_diff={max_g0_diff:.1f} "
        f"nan_ohlc=0 inf=0 zstd_bytes={buf.getvalue().size:,}",
        flush=True,
    )


def self_test_wave11() -> None:
    print("=== WAVE 11 K1 M15 PANEL SELF-TEST ===", flush=True)
    self_src = Path(__file__).read_text(encoding="utf-8")
    _assert_no_excluded_tokens(self_src, Path(__file__).name)
    _assert_zero_currency_char(self_src, Path(__file__).name)
    print("[GUARD OK] dispatcher source: 0 excluded tokens, 0 bare currency chars", flush=True)

    _assert_k1_only_auth()
    _verify_runtime_imports()
    from ta_edge_sop.whitebox_meta_features import _compute_m15_micro_numba, _compute_m15_micro_numpy
    from tick_engine.core.causal_bars import build_causal_time_bars
    from tick_engine.core.dataloader import load_ticks
    from tick_engine.core.engine import TICK_DTYPE

    # Compile & execute the exact generated run_w11_panel.py source (zero drift vs Kaggle!)
    sample_src = render_kernel_source(SLOT_DEFINITIONS[0])
    ast.parse(sample_src)
    _assert_no_excluded_tokens(sample_src, "rendered run_w11_panel.py")
    _assert_zero_currency_char(sample_src, "rendered run_w11_panel.py")
    kmod = _load_kernel_module_from_source(sample_src)
    print("[GUARD OK] rendered run_w11_panel.py: valid AST, 0 excluded tokens, 0 bare currency chars", flush=True)

    # Test 1: Synthetic multi-week array (with mid-bar splits, unsorted boundaries, ties, NaN quote)
    synth_ticks = _make_synthetic_ticks(TICK_DTYPE, pip_size=0.0001)
    _run_dataset_self_test(
        "synthetic_3wk_eurusd",
        synth_ticks,
        0.0001,
        kmod,
        build_causal_time_bars,
        _compute_m15_micro_numba,
        _compute_m15_micro_numpy,
        n_cuts=10,
    )

    # Test 2: Real local tick parquet if present (GER40 sample)
    local_pq = ROOT_DIR / "scratch" / "new3_samples" / "GER40_week_099.parquet"
    if local_pq.is_file():
        real_ticks = load_ticks(local_pq)
        if len(real_ticks) > 1 and bool(np.any(real_ticks["timestamp"][1:] < real_ticks["timestamp"][:-1])):
            ord_r = np.argsort(real_ticks["timestamp"], kind="mergesort")
            real_ticks = np.ascontiguousarray(real_ticks[ord_r])
        _run_dataset_self_test(
            "local_GER40_week_099",
            real_ticks,
            0.1,
            kmod,
            build_causal_time_bars,
            _compute_m15_micro_numba,
            _compute_m15_micro_numpy,
            n_cuts=10,
        )
    else:
        print(f"[SKIP] optional local parquet not found: {local_pq}", flush=True)

    print("[SELF-TEST PASS] ALL WAVE 11 CHECKS PASSED.", flush=True)


# ---------------------------------------------------------------------------
# Dry-Run, Push, Status & Harvest
# ---------------------------------------------------------------------------
def dry_run_wave11(*, slots_filter: str = "", stage_root: Optional[Path] = None) -> Dict[str, Any]:
    k1_info = _assert_k1_only_auth()
    loaded_mods, pip_map = _verify_runtime_imports()
    specs = _filter_slot_specs(slots_filter)

    print("=== WAVE 11 K1 M15 PANEL DRY-RUN ===", flush=True)
    print(f"[AUTH] K1={k1_info['username']} (iid={K1_IID})", flush=True)
    print(f"[SCHEMA] columns={len(PANEL_COLUMNS)} ({', '.join(PANEL_COLUMNS)}) | compression={PARQUET_COMPRESSION}", flush=True)
    print(f"[IMPORTS OK] {len(loaded_mods)} modules verified", flush=True)
    print(f"[PIP_SIZES OK] {len(pip_map)} symbols: {pip_map}", flush=True)

    bundles: List[Dict[str, Any]] = []
    seen_syms: List[str] = []
    for sp in specs:
        b = build_slot_bundle(sp, stage_root=stage_root)
        bundles.append(b)
        seen_syms.extend(b["symbols"])
        print(
            f"[DRY-RUN OK] {b['slot']:<20} | accel={b['accel'].upper():<3} shape={str(b['machine_shape'] or 'CPU'):<14} | "
            f"syms={','.join(b['symbols'])} | datasets={len(b['datasets'])} | slug={b['slug']}",
            flush=True,
        )
        for ds in b["datasets"]:
            print(f"    dataset_ok: {ds}", flush=True)

    if not slots_filter.strip():
        if len(seen_syms) != EXPECTED_SYMBOL_COUNT or set(seen_syms) != set(ALLOWED_15_SYMBOLS):
            raise AssertionError(
                f"Slot symbol partition mismatch: {sorted(seen_syms)} vs {list(ALLOWED_15_SYMBOLS)}"
            )

    sroot = stage_root if stage_root is not None else STAGE_ROOT
    mp = _save_dispatch_manifest(bundles, mode="dry_run", partial=bool(slots_filter.strip()), stage_root=sroot)
    print(f"[MANIFEST] staged -> {mp}", flush=True)
    return {"bundles": bundles, "imports": loaded_mods, "pip_sizes": pip_map}


def _load_dispatch_manifest(slots_filter: str = "") -> List[Dict[str, Any]]:
    want = {s.strip() for s in slots_filter.split(",") if s.strip()} if slots_filter.strip() else None
    if DISPATCH_MANIFEST_PATH.is_file():
        data = json.loads(DISPATCH_MANIFEST_PATH.read_text(encoding="utf-8"))
        rows = list(data.get("slots") or [])
    else:
        rows = [
            {
                "slot": sp["slot"],
                "accel": sp["accel"],
                "machine_shape": sp.get("machine_shape"),
                "iid": K1_IID,
                "username": K1_USERNAME,
                "slug": sp["slug"],
                "title": sp["title"],
                "symbols": list(sp["symbols"]),
                "datasets": list(sp["datasets"]),
                "kdir": str(STAGE_ROOT / sp["slot"]),
            }
            for sp in SLOT_DEFINITIONS
        ]
    if want is not None:
        rows = [r for r in rows if str(r.get("slot")) in want]
    return rows


def _sync_k1_only() -> None:
    """Strictly sync code to K1 (iid=1) only via scripts/sync_kaggle_code.py."""
    from scripts.sync_kaggle_code import STATE_FILE, push_code_sync

    _assert_k1_only_auth()
    print(f"[SYNC] Syncing code strictly to K1 ({K1_USERNAME})...", flush=True)
    pushed = push_code_sync([K1_IID], force=True)
    if not pushed:
        raise RuntimeError("K1-only push_code_sync([1], force=True) returned False unexpectedly")
    if STATE_FILE.is_file():
        st = json.loads(STATE_FILE.read_text(encoding="utf-8"))
        if list(st.get("instances") or []) != [K1_IID]:
            raise RuntimeError(f"K1-only sync did not succeed cleanly; state={st}")
    else:
        raise RuntimeError(f"K1-only sync state file missing after push: {STATE_FILE}")


def push_wave11(*, skip_sync: bool = False, slots_filter: str = "") -> List[Dict[str, Any]]:
    _assert_k1_only_auth()
    _verify_runtime_imports()
    specs = _filter_slot_specs(slots_filter)

    if not skip_sync:
        _sync_k1_only()

    bundles = [build_slot_bundle(sp) for sp in specs]
    for idx, b in enumerate(bundles):
        if idx > 0:
            print(f"  [PACE] Waiting {int(PUSH_PACE_SEC)}s before pushing next K1 slot...", flush=True)
            time.sleep(PUSH_PACE_SEC)

        rc = -1
        out = ""
        for att in range(3):
            res = run_kaggle_cli(K1_IID, ["kernels", "push", "-p", str(b["kdir"])], check=False, capture_output=True)
            rc = int(res.returncode)
            out = "\n".join(s.strip() for s in (res.stdout, res.stderr) if s and s.strip())
            out_l = out.lower()
            if rc == 0 and "successfully pushed" in out_l:
                break
            if att < 2 and any(tok in out_l for tok in ("429", "connection aborted", "jsondecodeerror", "502", "503", "504", "timed out")):
                wait_s = 15.0 * (att + 1)
                print(f"  [RETRY {b['slot']}] transient push error (attempt {att + 1}/3); sleeping {wait_s:.0f}s...", flush=True)
                time.sleep(wait_s)
                continue
            break

        b["push_rc"] = rc
        b["push_out"] = out.replace(_FORBIDDEN_CURRENCY_CHAR, "")
        b["pushed_at_utc"] = datetime.now(timezone.utc).isoformat()
        print(f"[PUSH {b['slot']}] rc={rc} | {b['push_out']}", flush=True)
        if rc != 0 or "successfully pushed" not in out.lower():
            _save_dispatch_manifest(bundles, mode="partial_push_error", partial=bool(slots_filter.strip()))
            raise RuntimeError(f"Push failed for {b['slot']}: {b['push_out']}")

    mp = _save_dispatch_manifest(bundles, mode="pushed", partial=bool(slots_filter.strip()))
    print(f"[WAVE 11 PUSHED] {len(bundles)}/{len(SLOT_DEFINITIONS)} K1 slots -> {mp}", flush=True)
    return bundles


def status_wave11(*, slots_filter: str = "") -> List[Dict[str, Any]]:
    _assert_k1_only_auth()
    items = _load_dispatch_manifest(slots_filter=slots_filter)
    rows: List[Dict[str, Any]] = []
    print("\n=== K1 WAVE 11 M15 PANEL STATUS ===", flush=True)
    with build_kaggle_client(K1_IID) as kc:
        for it in items:
            owner, slug = str(it["slug"]).split("/", 1)
            if owner != K1_USERNAME:
                raise AssertionError(f"Non-K1 kernel slug detected: {it['slug']}")
            req = ApiGetKernelSessionStatusRequest()
            req.user_name = owner
            req.kernel_slug = slug
            try:
                st = kc.kernels.kernels_api_client.get_kernel_session_status(req)
                st_str = str(st.status)
                fm = str(getattr(st, "failure_message", "") or "").replace(_FORBIDDEN_CURRENCY_CHAR, "")
            except Exception as exc:
                st_str = f"ERR:{exc}".replace(_FORBIDDEN_CURRENCY_CHAR, "")
                fm = ""
            rows.append({**it, "status": st_str, "failure_message": fm})
            print(
                f"  {it['slot']:<20} | {str(it['accel']).upper():<3} | {st_str:<28} | fail={fm!r}",
                flush=True,
            )
            time.sleep(0.25)
    return rows


def merge_harvested_outputs(
    *,
    harvest_dir: Optional[Path] = None,
    out_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Validates all 4 slot summaries (`status == 'OK'`, `fail == ''`, 0 errors),
    checks all 15 symbols x 2 canonical eras = 30 `(symbol, era)` blocks,
    verifies unique strictly increasing `bar_close_ms` and 0 NaN/inf OHLC per block,
    and concatenates sorted by `(symbol, era, bar_close_ms)` into
    `v5.2/cross_market/v52_15sym_10yr_m15_panel.parquet` (`zstd`) + manifest JSON.
    """
    hdir = harvest_dir if harvest_dir is not None else HARVEST_DIR
    odir = out_dir if out_dir is not None else CROSS_MARKET_DIR
    odir.mkdir(parents=True, exist_ok=True)

    slot_summaries: List[Dict[str, Any]] = []
    block_sources: Dict[Tuple[str, str], Tuple[str, Path]] = {}
    block_meta_by_key: Dict[Tuple[str, str], Dict[str, Any]] = {}
    seen_slots: List[str] = []

    for slot_id in SLOT_ORDER:
        sdir = hdir / slot_id
        sum_cands = sorted(sdir.rglob("slot_summary.json")) if sdir.is_dir() else []
        if not sum_cands:
            raise FileNotFoundError(f"Missing slot_summary.json under {sdir}")
        sum_data = json.loads(sum_cands[0].read_text(encoding="utf-8"))
        fail_msg = str(sum_data.get("fail") or "")
        if fail_msg != "":
            raise RuntimeError(f"Slot {slot_id} reported non-empty fail: {fail_msg!r}")
        if str(sum_data.get("status") or "").upper() != "OK":
            raise RuntimeError(f"Slot {slot_id} status != OK: {sum_data.get('status')!r}")
        if list(sum_data.get("errors") or []):
            raise RuntimeError(f"Slot {slot_id} errors: {sum_data.get('errors')}")

        pq_cands = sorted(sdir.rglob(f"m15_panel_{slot_id}.parquet"))
        if not pq_cands:
            raise FileNotFoundError(f"Missing m15_panel_{slot_id}.parquet under {sdir}")
        pq_path = pq_cands[0]

        with pq.ParquetFile(pq_path) as pf:
            cols = tuple(pf.schema_arrow.names)
            if cols != PANEL_COLUMNS:
                raise AssertionError(f"{slot_id}: parquet columns {cols} != {PANEL_COLUMNS}")

        era_blocks = list(sum_data.get("era_blocks") or [])
        if not era_blocks:
            raise ValueError(f"Slot {slot_id}: zero era_blocks in slot_summary.json")
        for eb in era_blocks:
            sym = _assert_allowed_symbol(str(eb["symbol"]))
            era = str(eb["era"])
            if era not in CANON_ERAS:
                raise AssertionError(f"{slot_id}: non-canonical era {era!r} for {sym}")
            key = (sym, era)
            if key in block_sources:
                raise AssertionError(f"Duplicate (symbol, era) block {key} across slots")
            block_sources[key] = (slot_id, pq_path)
            block_meta_by_key[key] = dict(eb)

        seen_slots.append(slot_id)
        slot_summaries.append({
            "slot": slot_id,
            "accel": sum_data.get("accel"),
            "status": sum_data.get("status"),
            "fail": fail_msg,
            "symbols": list(sum_data.get("symbols") or []),
            "block_count": len(era_blocks),
            "total_rows": int(sum_data.get("total_rows", 0)),
            "elapsed_sec": float(sum_data.get("elapsed_sec", 0.0)),
        })

    expected_keys = {(s, e) for s in ALLOWED_15_SYMBOLS for e in CANON_ERAS}
    if set(block_sources.keys()) != expected_keys or len(block_sources) != EXPECTED_BLOCK_COUNT:
        missing = sorted(expected_keys - set(block_sources.keys()))
        extra = sorted(set(block_sources.keys()) - expected_keys)
        raise AssertionError(
            f"(symbol, era) block mismatch ({len(block_sources)}/{EXPECTED_BLOCK_COUNT}): "
            f"missing={missing} extra={extra}"
        )

    merged_pq_dst = odir / MERGED_PANEL_PATH.name
    tmp_pq = merged_pq_dst.with_name(f".{merged_pq_dst.name}.tmp.{os.getpid()}.{threading.get_ident()}")
    verified_blocks: List[Dict[str, Any]] = []
    merged_rows = 0

    # Read one slot parquet at a time to keep local RAM well below 7.28 GB, then emit blocks in sorted order.
    slot_tables: Dict[str, Path] = {src[0]: src[1] for src in block_sources.values()}
    writer: Optional[pq.ParquetWriter] = None
    try:
        writer = pq.ParquetWriter(tmp_pq, PANEL_ARROW_SCHEMA, compression=PARQUET_COMPRESSION)
        for slot_id in sorted(slot_tables.keys(), key=lambda s: sorted(
            (k for k, v in block_sources.items() if v[0] == s)
        )[0]):
            pq_path = slot_tables[slot_id]
            tbl_slot = pq.read_table(pq_path).cast(PANEL_ARROW_SCHEMA)
            df_slot = tbl_slot.to_pandas()
            del tbl_slot

            slot_keys = sorted(k for k, v in block_sources.items() if v[0] == slot_id)
            for sym, era in slot_keys:
                sub = df_slot.loc[(df_slot["symbol"] == sym) & (df_slot["era"] == era)].copy()
                if sub.empty:
                    raise AssertionError(f"Missing rows in {slot_id} parquet for ({sym}, {era})")
                sub.sort_values(by="bar_close_ms", inplace=True, kind="mergesort")
                cms = sub["bar_close_ms"].to_numpy(dtype=np.int64, copy=False)
                if len(cms) > 1 and not bool(np.all(cms[1:] > cms[:-1])):
                    raise AssertionError(f"Non-unique or non-monotonic bar_close_ms for ({sym}, {era})")
                for col in ("open", "high", "low", "close"):
                    vals = sub[col].to_numpy(dtype=np.float32, copy=False)
                    if not bool(np.all(np.isfinite(vals))):
                        raise AssertionError(f"NaN/inf detected in {col} for ({sym}, {era})")
                for col in ("mean_spread_pips", "m15_ofi", "m15_rv", "m15_bv"):
                    vals = sub[col].to_numpy(dtype=np.float32, copy=False)
                    if bool(np.any(np.isinf(vals))):
                        raise AssertionError(f"Inf detected in {col} for ({sym}, {era})")

                expected_rows = int(block_meta_by_key[(sym, era)].get("bars_count", len(sub)))
                if len(sub) != expected_rows:
                    raise AssertionError(
                        f"Row count mismatch for ({sym}, {era}): parquet={len(sub)} summary={expected_rows}"
                    )

                out_tbl = pa.Table.from_pandas(sub, schema=PANEL_ARROW_SCHEMA, preserve_index=False)
                writer.write_table(out_tbl)
                merged_rows += int(out_tbl.num_rows)
                eb = dict(block_meta_by_key[(sym, era)])
                eb["verified_rows"] = int(out_tbl.num_rows)
                eb["verified_min_bar_close_ms"] = int(cms[0])
                eb["verified_max_bar_close_ms"] = int(cms[-1])
                verified_blocks.append(eb)
                del sub, out_tbl
            del df_slot
    finally:
        if writer is not None:
            writer.close()

    # Wait: ensure global file order is strictly sorted by (symbol, era, bar_close_ms) even if slots interleave symbols.
    sym_keys_in_order = [(b["symbol"], b["era"]) for b in verified_blocks]
    if sym_keys_in_order != sorted(sym_keys_in_order):
        # Rewrite in global sorted (symbol, era) order using predicate row-group filters (low RAM).
        tmp_pq_sorted = merged_pq_dst.with_name(f".{merged_pq_dst.name}.sort.{os.getpid()}.{threading.get_ident()}")
        writer_s: Optional[pq.ParquetWriter] = None
        try:
            writer_s = pq.ParquetWriter(tmp_pq_sorted, PANEL_ARROW_SCHEMA, compression=PARQUET_COMPRESSION)
            for sym, era in sorted(expected_keys):
                sub_t = pq.read_table(tmp_pq, filters=[("symbol", "=", sym), ("era", "=", era)]).cast(PANEL_ARROW_SCHEMA)
                writer_s.write_table(sub_t)
                del sub_t
        finally:
            if writer_s is not None:
                writer_s.close()
        os.replace(tmp_pq_sorted, tmp_pq)
        verified_blocks.sort(key=lambda r: (str(r["symbol"]), str(r["era"])))

    os.replace(tmp_pq, merged_pq_dst)

    manifest = {
        "schema": "trd_v52_15sym_10yr_m15_panel",
        "status": "PASS",
        "fail": "",
        "slots_harvested": seen_slots,
        "expected_slots": list(SLOT_ORDER),
        "symbol_count": EXPECTED_SYMBOL_COUNT,
        "symbols": list(ALLOWED_15_SYMBOLS),
        "eras": list(CANON_ERAS),
        "block_count": len(verified_blocks),
        "expected_block_count": EXPECTED_BLOCK_COUNT,
        "total_rows": int(merged_rows),
        "columns": list(PANEL_COLUMNS),
        "compression": PARQUET_COMPRESSION,
        "parquet_path": str(merged_pq_dst),
        "parquet_bytes": int(merged_pq_dst.stat().st_size),
        "slots": slot_summaries,
        "blocks": verified_blocks,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    _assert_no_excluded_tokens(json.dumps(manifest), MERGED_MANIFEST_PATH.name)
    _atomic_write_json(odir / MERGED_MANIFEST_PATH.name, manifest, check_zero_currency=True)
    return manifest


def harvest_wave11(*, slots_filter: str = "") -> Dict[str, Any]:
    _assert_k1_only_auth()
    statuses = status_wave11(slots_filter=slots_filter)
    HARVEST_DIR.mkdir(parents=True, exist_ok=True)

    incomplete = [s["slot"] for s in statuses if "COMPLETE" not in str(s.get("status", "")).upper()]
    if incomplete:
        raise RuntimeError(f"Cannot harvest incomplete Wave 11 K1 slots: {incomplete}")
    failed = [(s["slot"], s.get("failure_message")) for s in statuses if str(s.get("failure_message") or "") != ""]
    if failed:
        raise RuntimeError(f"Cannot harvest failed Wave 11 K1 slots: {failed}")

    for s in statuses:
        slot = str(s["slot"])
        slug = str(s["slug"])
        dl_dir = HARVEST_DIR / slot
        if dl_dir.exists():
            shutil.rmtree(dl_dir, ignore_errors=True)
        dl_dir.mkdir(parents=True, exist_ok=True)
        res = run_kaggle_cli(K1_IID, ["kernels", "output", slug, "-p", str(dl_dir)], check=False, capture_output=True)
        out = "\n".join(x.strip() for x in (res.stdout, res.stderr) if x and x.strip())
        print(f"[HARVEST DL {slot}] rc={res.returncode} | {out[:200]}", flush=True)
        if res.returncode != 0:
            raise RuntimeError(f"kaggle kernels output failed for {slug}: {out}")

    manifest = merge_harvested_outputs(harvest_dir=HARVEST_DIR, out_dir=CROSS_MARKET_DIR)
    print(
        f"[HARVEST MERGED OK] slots={len(manifest['slots_harvested'])}/4 | "
        f"blocks={manifest['block_count']}/{EXPECTED_BLOCK_COUNT} | "
        f"rows={manifest['total_rows']:,} | bytes={manifest['parquet_bytes']:,} -> {manifest['parquet_path']}",
        flush=True,
    )
    return manifest


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------
def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Wave 11 K1 4-Slot 15-Symbol 10-Year Causal M15 Bar+Microstructure Panel Dispatcher."
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Verify exact streaming carry-over parity, Gate-0 causality across 10 cuts, schema, and guards.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Stage all 4 slot folders, parse AST, verify private/no-internet, K1 auth, zero excluded tokens, zero currency chars.",
    )
    parser.add_argument("--push", action="store_true", help="Sync code strictly to K1 and push the 4 Wave 11 kernels.")
    parser.add_argument("--skip-sync", action="store_true", help="Skip code sync to K1 before --push.")
    parser.add_argument("--status", action="store_true", help="Check live Kaggle K1 kernel statuses.")
    parser.add_argument("--harvest", action="store_true", help="Download all 4 K1 outputs, validate 30 blocks, and merge into zstd parquet.")
    parser.add_argument("--slots", default="", help="Optional comma-separated subset of slot IDs.")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.self_test:
        self_test_wave11()
        return 0
    if args.dry_run:
        dry_run_wave11(slots_filter=args.slots)
        return 0
    if args.push:
        push_wave11(skip_sync=bool(args.skip_sync), slots_filter=args.slots)
        return 0
    if args.harvest:
        harvest_wave11(slots_filter=args.slots)
        return 0
    status_wave11(slots_filter=args.slots)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
