#!/usr/bin/env python3
"""
Wave 4 Cross-Asset Macro-to-FX Lead-Lag & Equity-Risk Regime Miner
(`ta_edge_sop/four_frontiers/new5_macro_fx_miner.py`)
===============================================================================
Strictly-causal Discovery and blind raw-tick Dual-Era Holdout certifier for
the 5 new FX pairs (`EURGBP`, `EURCHF`, `AUDNZD`, `GBPNZD`, `NZDCHF`) driven by
the 5 live macro datasets (`XAUUSD`, `SPXUSD`, `DJI30`, `UKXGBP`, `FRXEUR`).

Causality & Holdout Isolation Guarantees:
  1. Macro peer M15 bars in Discovery are loaded strictly within each FX
     segment's `[seg_min_ms - 35*DAY_MS, seg_max_ms]` UTC window (never past
     `seg_max_ms`, never touching FX holdout weeks, never joining on integer
     week numbers across FX and Macro).
  2. Every macro peer close is aligned onto target FX bars via
     `pd.merge_asof(..., direction="backward") + .ffill() + shift_past(..., 1)`
     BEFORE any indicator or signal logic (zero `.bfill()`, zero contemporaneous
     or future-bar leakage). Rolling OLS and correlation weights also shift by 1 bar.
  3. 8 strictly-causal families (`MFX_01..MFX_08`) across `M60, M120, M180, M240`
     (plus `M30` on `MFX_02`, `MFX_06`), 8-profile Hope Refiner, `2X`/`3X`
     M15 composites (`trail=False/True`, `rollover_flat=-1`, `pos_halves >= 3`),
     `< 25%` overlap deduplication, Gate-0 multipair truncation audit (`0` violations),
     and blind Dual-Era Holdout (`25`-week chunks + `4`-week FX warmup, `workers=1`,
     `1.0x` baseline & `1.35x` stress spread + `0.35p` slip) graded via
     `grade_dual_era_viability(..., stage="HOLDOUT")` (`>= 5.00%` combined ann).
"""
from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import ast
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import gc
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ta_edge_sop.four_frontiers.dukascopy_macro_miner import (  # noqa: E402
    get_macro_asset_spec,
    register_macro_miner_specs,
)
from ta_edge_sop.intraday_families_10yr import (  # noqa: E402
    _exit_flags_from_mode,
    _merge_composite_m15_kernel,
    _merge_composite_m15_kernel_trail,
)
from ta_edge_sop.lib import (  # noqa: E402
    DEFAULT_SPREAD_LIMITS,
    apply_exit_profile,
    atr,
    body_ratio,
    calc_ibs,
    cartesian_grid,
    donchian_prev,
    efficiency_ratio,
    ema,
    finalize_signals,
    rolling_std,
    rsi,
    shift_past,
    sma,
    zscore,
)
from ta_edge_sop.ta_core import (  # noqa: E402
    CERTIFIED_TIERS,
    _build_segment_context,
    build_dynamic_exit_signals_v3,
    compute_account_metrics,
    compute_causal_week_end,
    evaluate_ta_candidate,
    grade_dual_era_viability,
    max_same_symbol_seed_overlap_pct,
)
from tick_engine.core.causal_bars import (  # noqa: E402
    align_htf_to_ltf,
    build_causal_time_bars,
    get_session_hours,
    resample_causal_bars,
)
from tick_engine.core.config import PIP_SIZES, PIP_VALUES_USD, get_friction_pips  # noqa: E402
from tick_engine.core.dataloader import load_ticks  # noqa: E402
from tick_engine.core.engine import TICK_DTYPE, run_matching_loop  # noqa: E402

register_macro_miner_specs()

TARGET_5_NEW_FX: Tuple[str, ...] = ("EURGBP", "EURCHF", "AUDNZD", "GBPNZD", "NZDCHF")
MACRO_PEERS: Tuple[str, ...] = ("XAUUSD", "SPXUSD", "DJI30", "UKXGBP", "FRXEUR")
REQUIRED_PEERS: Tuple[str, ...] = MACRO_PEERS
FORBIDDEN_SYMBOLS = frozenset({"USDJPY", "USATECHIDXUSD", "NSXUSD", "AUDCAD", "EURNZD", "GBPCHF", "NZDCAD"})

MFX_FAMILIES: Tuple[str, ...] = (
    "MFX_01", "MFX_02", "MFX_03", "MFX_04",
    "MFX_05", "MFX_06", "MFX_07", "MFX_08",
)

MFX_FAMILY_NAMES: Dict[str, str] = {
    "MFX_01": "GOLD_LEAD_LAG_SAFE_HAVEN_DIV",
    "MFX_02": "EUROPE_UK_EQUITY_SPREAD_FLOW",
    "MFX_03": "GLOBAL_EQUITY_RISK_REGIME_GATE",
    "MFX_04": "CROSS_ASSET_VOL_REGIME_SWITCHER",
    "MFX_05": "CAUSAL_MULTI_MACRO_RIDGE_OLS_RESID",
    "MFX_06": "LON_NY_EQUITY_OPEN_HANDOVER",
    "MFX_07": "GOLD_SPX_RATIO_RISK_ROTATION",
    "MFX_08": "CROSS_ASSET_CORR_BREAK_DECOUPLING",
}

MFX_FAMILY_TFS: Dict[str, Tuple[int, ...]] = {
    "MFX_01": (60, 120, 180, 240),
    "MFX_02": (30, 60, 120, 180, 240),
    "MFX_03": (60, 120, 180, 240),
    "MFX_04": (60, 120, 180, 240),
    "MFX_05": (60, 120, 180, 240),
    "MFX_06": (30, 60, 120, 180, 240),
    "MFX_07": (60, 120, 180, 240),
    "MFX_08": (60, 120, 180, 240),
}

DEFAULT_TIMEFRAMES: Tuple[int, ...] = (30, 60, 120, 180, 240)
VALID_EXIT_MODES = frozenset({"tp_time", "be_ratchet", "chandelier_22", "ind_exit", "tp_stale"})
DAY_MS = 86_400_000
WARMUP_PREV_WEEKS = 4
HOLDOUT_CHUNK_WEEKS = 25


# ==============================================================================
# 1. Symlink-Safe Asset Discovery, Parquet Bounds & Safe Loaders
# ==============================================================================
def _safe_load_ticks(pq_path: Path, mmap: bool = False) -> np.ndarray:
    try:
        return load_ticks(pq_path, mmap=mmap)
    except Exception as exc:
        print(f"[WARN] Skipping corrupt tick file {pq_path}: {exc}", flush=True)
        return np.empty(0, dtype=TICK_DTYPE)


def _find_week_file(era_dir: Path, w: int) -> Optional[Path]:
    for pat in (f"week_{w:03d}.parquet", f"week_{w:04d}.parquet", f"week_{w:02d}.parquet", f"week_{w}.parquet"):
        p = era_dir / pat
        if p.is_file():
            return p
    return None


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


def _detect_accelerator() -> Tuple[str, str]:
    n_cpus = os.cpu_count() or 4
    try:
        import torch  # noqa: WPS433
        if torch.cuda.is_available():
            return "CUDA", f"{torch.cuda.get_device_name(0)} ({n_cpus} host vCPUs)"
    except Exception:
        pass
    try:
        import jax  # noqa: WPS433
        devs = jax.devices()
        if any("tpu" in str(d).lower() for d in devs):
            return "TPU", f"JAX TPU ({len(devs)} cores, {n_cpus} host vCPUs)"
    except Exception:
        pass
    return "CPU", f"CPU ({n_cpus} vCPUs)"


def _infer_fx_symbol_from_dir(sym_dir: Path, allowed: set[str]) -> Optional[str]:
    name_u = sym_dir.name.upper()
    if name_u in allowed:
        return name_u
    tail = name_u.split("-")[-1]
    if tail in allowed:
        return tail
    sp_json = sym_dir / "split_10yr_100_100.json"
    if sp_json.is_file():
        try:
            data = json.loads(sp_json.read_text(encoding="utf-8"))
            cand = str(data.get("symbol", "")).strip().upper()
            if cand in allowed:
                return cand
        except Exception:
            pass
    hits = [
        p.name.replace("_disc_m15.parquet", "").upper()
        for p in sorted(sym_dir.glob("*_disc_m15.parquet"))
        if p.name.replace("_disc_m15.parquet", "").upper() in allowed
    ]
    if len(hits) == 1:
        return hits[0]
    return None


def resolve_fx_vault_dirs(input_root: Path = Path("/kaggle/input")) -> Dict[str, Path]:
    """Resolves `era_2015_2019` + `era_2021_2026` dirs for target 5 FX pairs (symlink-safe)."""
    found: Dict[str, Path] = {}
    search_roots: List[Path] = []
    env_dir = os.environ.get("TRD_10YR_VAULT_DIR", "").strip()
    if env_dir:
        search_roots.append(Path(env_dir))
    for cand_r in (Path("/tmp/ticks_10yr"), Path(input_root), Path("/kaggle/input")):
        if cand_r not in search_roots:
            search_roots.append(cand_r)

    allowed = set(TARGET_5_NEW_FX)
    for base in search_roots:
        if not base.exists():
            continue
        for sym in TARGET_5_NEW_FX:
            if sym in found:
                continue
            direct = base / sym
            if (direct / "era_2015_2019").exists() and (direct / "era_2021_2026").exists():
                found[sym] = direct
        for dirpath, dirnames, _filenames in os.walk(base, followlinks=True):
            if "era_2015_2019" in dirnames and "era_2021_2026" in dirnames:
                sym_dir = Path(dirpath)
                sym = _infer_fx_symbol_from_dir(sym_dir, allowed)
                if sym and sym not in found:
                    found[sym] = sym_dir
            dirnames[:] = [d for d in dirnames if not d.startswith("era_")]
    if not found:
        raise RuntimeError(f"Found 0 FX vault directories under {search_roots}")
    return found


def resolve_fx_disc_m15_paths(input_root: Path = Path("/kaggle/input")) -> Dict[str, Path]:
    """Discovers `<SYM>_disc_m15.parquet` across env/temp/input roots (symlink-safe)."""
    found: Dict[str, Path] = {}
    allowed = set(TARGET_5_NEW_FX)
    roots: List[Path] = []
    for ev in ("TA_DISC_M15_DIR", "TRD_10YR_VAULT_DIR"):
        v = os.environ.get(ev, "").strip()
        if v:
            roots.append(Path(v))
    for cand_r in (Path("/tmp/disc_m15"), Path("/tmp/ticks_10yr"), Path(input_root), Path("/kaggle/input")):
        if cand_r not in roots:
            roots.append(cand_r)

    for r in roots:
        if not r.exists():
            continue
        for sym in TARGET_5_NEW_FX:
            if sym in found:
                continue
            for cand in (r / f"{sym}_disc_m15.parquet", r / sym / f"{sym}_disc_m15.parquet"):
                if cand.exists():
                    found[sym] = cand
                    break
        for dirpath, dirnames, filenames in os.walk(r, followlinks=True):
            for fn in sorted(filenames):
                if fn.endswith("_disc_m15.parquet"):
                    sym = fn.replace("_disc_m15.parquet", "").upper()
                    if sym in allowed and sym not in found:
                        found[sym] = Path(dirpath) / fn
            dirnames[:] = [d for d in dirnames if not d.startswith("era_")]
    return found


def _infer_macro_symbol_from_dir(sym_dir: Path, allowed: set[str]) -> Optional[str]:
    name_u = sym_dir.name.upper()
    if name_u in allowed:
        return name_u
    tail = name_u.split("-")[-1]
    if tail in allowed:
        return tail
    sp_json = sym_dir / "split_10yr_100_100.json"
    if sp_json.is_file():
        try:
            cand = str(json.loads(sp_json.read_text(encoding="utf-8")).get("symbol", "")).strip().upper()
            if cand in allowed:
                return cand
        except Exception:
            pass
    for aj in sorted(sym_dir.glob("audit_*.json")):
        cand = aj.stem.replace("audit_", "").upper()
        if cand in allowed:
            return cand
    hits = [
        p.name.replace("_disc_m15.parquet", "").upper()
        for p in sorted(sym_dir.glob("*_disc_m15.parquet"))
        if p.name.replace("_disc_m15.parquet", "").upper() in allowed
    ]
    if len(hits) == 1:
        return hits[0]
    return None


def locate_macro_base_dir(symbol: str, input_root: Path) -> Path:
    """Symlink-safe resolver for macro asset vault directories (`era_*` folders)."""
    sym = str(symbol).strip().upper()
    if sym in FORBIDDEN_SYMBOLS:
        raise ValueError(f"Forbidden symbol requested: {sym}")
    sym_l = sym.lower()

    roots: List[Path] = []
    env_dir = os.environ.get("TRD_10YR_VAULT_DIR", "").strip()
    if env_dir:
        roots.append(Path(env_dir))
    for cand_r in (Path("/tmp/ticks_10yr"), Path(input_root), Path("/kaggle/input")):
        if cand_r not in roots:
            roots.append(cand_r)

    for r in roots:
        if not r.exists():
            continue
        direct_cands = [
            r / sym,
            r / sym_l,
            r / f"trd-10yr-macro-{sym_l}",
            r / f"trd-10yr-macro-{sym_l}" / sym,
            r / "datasets" / "devchaudharyyy2" / f"trd-10yr-macro-{sym_l}",
            r / "datasets" / "devchaudharyyy2" / f"trd-10yr-macro-{sym_l}" / sym,
            r,
        ]
        for c in direct_cands:
            if c.is_dir() and len([d for d in c.glob("era_*") if d.is_dir()]) >= 2:
                if c != r or _infer_macro_symbol_from_dir(c, {sym}) == sym:
                    return c

    for r in roots:
        if not r.exists():
            continue
        for dirpath, dirnames, filenames in os.walk(r, followlinks=True):
            d_path = Path(dirpath)
            era_cnt = sum(1 for d in dirnames if d.startswith("era_") and (d_path / d).is_dir())
            if era_cnt >= 2:
                inf = _infer_macro_symbol_from_dir(d_path, {sym})
                if inf == sym:
                    return d_path
            if "split_10yr_100_100.json" in filenames:
                try:
                    data = json.loads((d_path / "split_10yr_100_100.json").read_text(encoding="utf-8"))
                    if str(data.get("symbol", "")).strip().upper() == sym and era_cnt >= 1:
                        return d_path
                except Exception:
                    pass
            if f"audit_{sym}.json" in filenames and era_cnt >= 1:
                return d_path
            dirnames[:] = [d for d in dirnames if not d.startswith("era_")]

    raise FileNotFoundError(f"Cannot locate macro directory for {sym} under {roots}")


def _parquet_ts_bounds(wp: Path) -> Optional[Tuple[int, int]]:
    try:
        import pyarrow.parquet as pq
        pf = pq.ParquetFile(wp)
        schema = pf.schema_arrow
        names = set(schema.names)
        meta = schema.metadata or {}
        if {"dt", "b", "sp"}.issubset(names) and b"ts0" in meta:
            ts0 = int(meta[b"ts0"].decode("ascii"))
            dt_arr = pf.read(columns=["dt"])["dt"].to_numpy()
            if len(dt_arr) == 0:
                return None
            return ts0 + int(dt_arr[0]), ts0 + int(np.sum(dt_arr, dtype=np.int64))
        md = pf.metadata
        if md is not None and md.num_row_groups > 0 and "timestamp" in names:
            c_idx = schema.names.index("timestamp")
            mins: List[int] = []
            maxs: List[int] = []
            for rg in range(md.num_row_groups):
                st = md.row_group(rg).column(c_idx).statistics
                if st is not None and st.has_min_max:
                    mins.append(int(st.min))
                    maxs.append(int(st.max))
            if mins and maxs:
                return min(mins), max(maxs)
    except Exception:
        pass
    ticks = _safe_load_ticks(wp, mmap=True)
    if len(ticks) == 0:
        return None
    return int(ticks["timestamp"][0]), int(ticks["timestamp"][-1])


def index_peer_week_parquets(peer: str, input_root: Path) -> List[Tuple[int, int, Path]]:
    base = locate_macro_base_dir(peer, input_root)
    rows: List[Tuple[int, int, Path]] = []
    for era_d in sorted(base.glob("era_*")):
        if not era_d.is_dir():
            continue
        for wp in sorted(era_d.glob("week_*.parquet")):
            bounds = _parquet_ts_bounds(wp)
            if bounds is not None:
                rows.append((bounds[0], bounds[1], wp))
    rows.sort(key=lambda x: (x[0], x[1]))
    return rows


def _norm_dt_df(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if not isinstance(out.index, pd.DatetimeIndex):
        if "close_time_ms" in out.columns:
            out.index = pd.to_datetime(out["close_time_ms"], unit="ms")
        else:
            out.index = pd.to_datetime(out.index, unit="ms")
    idx = out.index
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    out.index = idx.as_unit("ms")
    out = out.sort_index()
    if out.index.has_duplicates:
        out = out[~out.index.duplicated(keep="last")]
    return out


def _resample_peer_close(src: Any, sym: str, tf_min: int) -> pd.Series:
    ps = float(get_macro_asset_spec(sym)["pip_size"]) if sym in MACRO_PEERS else float(PIP_SIZES.get(sym, 0.0001))
    if isinstance(src, pd.Series):
        ser = src.dropna()
        if ser.empty:
            return pd.Series(dtype=np.float64)
        idx = pd.to_datetime(ser.index)
        if idx.tz is not None:
            idx = idx.tz_localize(None)
        df = pd.DataFrame(
            {
                "open": ser.to_numpy(np.float64),
                "high": ser.to_numpy(np.float64),
                "low": ser.to_numpy(np.float64),
                "close": ser.to_numpy(np.float64),
            },
            index=idx.as_unit("ms"),
        )
    else:
        df = _norm_dt_df(src)
    if df.empty or "close" not in df.columns:
        return pd.Series(dtype=np.float64)
    if tf_min == 15:
        out = df["close"].astype(np.float64)
    else:
        for col in ("open", "high", "low"):
            if col not in df.columns:
                df[col] = df["close"]
        res = resample_causal_bars(df, timeframe_min=int(tf_min), pip_size=ps)
        if res.empty:
            return pd.Series(dtype=np.float64)
        out = res["close"].astype(np.float64)
    out = out.sort_index()
    if out.index.has_duplicates:
        out = out[~out.index.duplicated(keep="last")]
    return out


def build_peer_m15_for_span(
    peer_symbol: str,
    week_index: Sequence[Tuple[int, int, Path]],
    start_ms: int,
    end_ms: int,
    pip_size: float,
    week_m15_cache: Optional[Dict[Path, pd.Series]] = None,
) -> pd.Series:
    """Loads peer parquets overlapping `[start_ms, end_ms]` and builds causal M15 closes."""
    sel_paths = [wp for mn, mx, wp in week_index if mx >= int(start_ms) and mn <= int(end_ms)]
    if not sel_paths:
        return pd.Series(dtype=np.float64)
    parts: List[pd.Series] = []
    for wp in sel_paths:
        wp_key = wp.resolve()
        cached = week_m15_cache.get(wp_key) if week_m15_cache is not None else None
        if cached is not None:
            if not cached.empty:
                parts.append(cached)
            continue
        ticks = _safe_load_ticks(wp, mmap=True)
        if len(ticks) == 0:
            if week_m15_cache is not None:
                week_m15_cache[wp_key] = pd.Series(dtype=np.float64)
            continue
        bars = build_causal_time_bars(ticks, timeframe_min=15, pip_size=float(pip_size))
        s = bars["close"].astype(np.float64) if not bars.empty else pd.Series(dtype=np.float64)
        if week_m15_cache is not None:
            week_m15_cache[wp_key] = s
        if not s.empty:
            parts.append(s)
    if not parts:
        return pd.Series(dtype=np.float64)
    merged = pd.concat(parts).sort_index()
    idx = pd.to_datetime(merged.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    merged.index = idx.as_unit("ms")
    if merged.index.has_duplicates:
        merged = merged[~merged.index.duplicated(keep="last")]
    t0 = pd.to_datetime(int(start_ms), unit="ms")
    t1 = pd.to_datetime(int(end_ms), unit="ms")
    out = merged.loc[(merged.index >= t0) & (merged.index <= t1)].copy()
    if not out.empty:
        max_out_ms = int(out.index.as_unit("ms").asi8[-1])
        if max_out_ms > int(end_ms):
            raise AssertionError(f"Peer span leakage in {peer_symbol}: {max_out_ms} > {end_ms}")
    return out


def build_peer_panel_for_span(
    peer_indices: Dict[str, List[Tuple[int, int, Path]]],
    start_ms: int,
    end_ms: int,
    week_m15_cache: Optional[Dict[Path, pd.Series]] = None,
) -> pd.DataFrame:
    cols: Dict[str, pd.Series] = {}
    for peer in MACRO_PEERS:
        ps = float(get_macro_asset_spec(peer)["pip_size"])
        ser = build_peer_m15_for_span(
            peer, peer_indices.get(peer, ()), start_ms, end_ms, ps, week_m15_cache=week_m15_cache
        )
        if not ser.empty:
            cols[peer] = ser
    if not cols:
        return pd.DataFrame()
    panel = pd.DataFrame(cols).sort_index().ffill()
    idx = pd.to_datetime(panel.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    panel.index = idx.as_unit("ms")
    return panel


def load_fx_discovery_segments_raw(sym: str, m15_pq: Path) -> List[pd.DataFrame]:
    """Loads strictly isolated Discovery M15 DataFrames for `sym` (zero Holdout weeks)."""
    df = pd.read_parquet(m15_pq)
    if not isinstance(df.index, pd.DatetimeIndex):
        if "close_time_ms" in df.columns:
            df.index = pd.to_datetime(df["close_time_ms"], unit="ms")
        else:
            df.index = pd.to_datetime(df.index)
    idx = df.index
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    df.index = idx.as_unit("ms")
    df = df.sort_index()
    if "week_num" not in df.columns:
        raise ValueError(f"Missing 'week_num' in {m15_pq}")

    wk = df["week_num"]
    if wk.between(81, 180).any() or wk.between(1101, 1200).any():
        raise AssertionError(f"Holdout leakage detected in {m15_pq} for {sym}!")

    if int(wk.max()) > 1000:
        return [
            df[wk <= 80].copy(),
            df[(wk >= 181) & (wk <= 261)].copy(),
            df[(wk >= 1001) & (wk <= 1100)].copy(),
            df[wk >= 1201].copy(),
        ]
    if wk.between(101, 200).any():
        raise AssertionError(f"Holdout leakage detected in {m15_pq} for {sym}!")
    return [
        df[wk <= 100].copy(),
        df[wk >= 201].copy(),
    ]


# ==============================================================================
# 2. Strictly Causal Peer Alignment & Cross-Asset Feature Bundle
# ==============================================================================
def _roll_mean_std_causal(arr: np.ndarray, w: int) -> Tuple[np.ndarray, np.ndarray]:
    s = pd.Series(np.asarray(arr, dtype=np.float64))
    mp_req = max(8, w // 3)
    mu = s.rolling(w, min_periods=mp_req).mean().to_numpy(np.float64)
    sd = np.maximum(s.rolling(w, min_periods=mp_req).std(ddof=0).to_numpy(np.float64), 1e-9)
    return mu, sd


def _causal_log_ret(arr: np.ndarray, lb: int) -> np.ndarray:
    n = len(arr)
    out = np.full(n, np.nan, dtype=np.float64)
    ok = np.isfinite(arr) & (arr > 0.0)
    lc = np.full(n, np.nan, dtype=np.float64)
    lc[ok] = np.log(arr[ok])
    if n > lb:
        out[lb:] = lc[lb:] - lc[:-lb]
    return out


def _causal_log_ret_z(arr: np.ndarray, lb: int, win: int = 48) -> np.ndarray:
    ret = _causal_log_ret(arr, lb)
    mu, sd = _roll_mean_std_causal(ret, win)
    return (ret - mu) / sd


def _causal_ridge_ols_features(
    y_ret: np.ndarray,
    X_cols: List[np.ndarray],
    window: int,
    alpha: float = 0.05,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Strictly causal rolling multi-asset Ridge-OLS (`beta` fitted strictly on `< i`,
    applied to lagged peer returns at `i`):
      y_t = b0 + sum_k b_k * X_{t, k}
    Returns `(resid_z, fair_z, r2_arr)`.
    """
    n = len(y_ret)
    k_cnt = len(X_cols)
    p = k_cnt + 1
    nan_arr = np.full(n, np.nan, dtype=np.float64)
    if n < max(24, window // 2):
        return nan_arr, nan_arr.copy(), nan_arr.copy()

    # Scale log returns to percent units (~0.1-1.0) for clean numerical conditioning
    y_pct = 100.0 * np.asarray(y_ret, dtype=np.float64)
    X_mat = np.column_stack([np.ones(n, dtype=np.float64)] + [100.0 * np.asarray(c, dtype=np.float64) for c in X_cols])

    valid = np.isfinite(y_pct) & np.all(np.isfinite(X_mat), axis=1)
    y_c = np.where(valid, y_pct, 0.0)
    X_c = np.where(valid[:, None], X_mat, 0.0)

    mp_req = max(16, window // 2)
    XX = np.einsum("ni,nj->nij", X_c, X_c).reshape(n, p * p)
    Xy = X_c * y_c[:, None]
    S_XX = pd.DataFrame(XX).rolling(window, min_periods=mp_req).sum().shift(1).to_numpy(np.float64).reshape(n, p, p)
    S_Xy = pd.DataFrame(Xy).rolling(window, min_periods=mp_req).sum().shift(1).to_numpy(np.float64)
    S_yy = pd.Series(y_c * y_c).rolling(window, min_periods=mp_req).sum().shift(1).to_numpy(np.float64)
    S_y = pd.Series(y_c).rolling(window, min_periods=mp_req).sum().shift(1).to_numpy(np.float64)
    cnt = pd.Series(valid.astype(np.float64)).rolling(window, min_periods=mp_req).sum().shift(1).to_numpy(np.float64)

    ok_fit = np.isfinite(cnt) & (cnt >= mp_req)
    S_XX_safe = np.where(np.isfinite(S_XX), S_XX, 0.0)
    S_Xy_safe = np.where(np.isfinite(S_Xy), S_Xy, 0.0)

    # Adaptive scale-invariant Ridge penalty strictly from prior window trace
    diag_trace = np.trace(S_XX_safe[:, 1:, 1:], axis1=1, axis2=2) / max(k_cnt, 1)
    lam = np.maximum(float(alpha) * np.maximum(diag_trace, 1e-4), 1e-4)
    reg = np.zeros((n, p, p), dtype=np.float64)
    reg[:, 0, 0] = 1e-4
    for j in range(1, p):
        reg[:, j, j] = lam

    A = S_XX_safe + reg
    beta = np.linalg.solve(A, S_Xy_safe[..., None])[..., 0]
    fair = np.where(ok_fit & np.all(np.isfinite(X_mat[:, 1:]), axis=1), np.einsum("ni,ni->n", X_c, beta), np.nan)
    resid = np.where(ok_fit & valid, y_c - fair, np.nan)

    # Causal prior-window R^2
    sse_prior = np.maximum(S_yy - np.sum(beta * S_Xy_safe, axis=1), 0.0)
    tss_prior = np.maximum(S_yy - (S_y * S_y) / np.maximum(cnt, 1.0), 1e-9)
    r2 = np.where(ok_fit, np.clip(1.0 - sse_prior / tss_prior, 0.0, 1.0), np.nan)

    mu_r, sd_r = _roll_mean_std_causal(resid, window)
    resid_z = (resid - mu_r) / sd_r
    mu_f, sd_f = _roll_mean_std_causal(fair, window)
    fair_z = (fair - mu_f) / sd_f
    return resid_z, fair_z, r2


def align_macro_peers_to_bars(
    bars: pd.DataFrame,
    peer_m15_source: Any,
    tf_min: int,
    target_symbol: str,
    peer_tf_cache: Optional[Dict[str, pd.Series]] = None,
) -> Tuple[pd.DataFrame, int]:
    """
    Strictly causal alignment of `(XAUUSD, SPXUSD, DJI30, UKXGBP, FRXEUR)` M15
    closes onto target FX `bars.index`:
      1. Resample peer M15 closes with `resample_causal_bars(..., closed="right", label="right")`.
      2. Align via `pd.merge_asof(..., direction="backward")` + `.ffill()` (ZERO `.bfill()`).
      3. Apply `shift_past(..., 1)` BEFORE any feature/signal computation so bar `i`
         only sees macro peer prices strictly from prior bars `<= i - 1`.
    """
    t_sym = str(target_symbol).upper()
    bars_idx = pd.to_datetime(bars.index)
    if bars_idx.tz is not None:
        bars_idx = bars_idx.tz_localize(None)
    bars_idx = bars_idx.as_unit("ms")

    peer_tf: Dict[str, pd.Series] = {}
    if isinstance(peer_m15_source, pd.DataFrame):
        norm_p = _norm_dt_df(peer_m15_source)
        for s in MACRO_PEERS:
            if s in norm_p.columns:
                if peer_tf_cache is not None and s in peer_tf_cache:
                    peer_tf[s] = peer_tf_cache[s]
                else:
                    ser = _resample_peer_close(norm_p[s], s, tf_min)
                    if not ser.empty:
                        peer_tf[s] = ser
                        if peer_tf_cache is not None:
                            peer_tf_cache[s] = ser
    elif isinstance(peer_m15_source, dict):
        for s in MACRO_PEERS:
            if s in peer_m15_source:
                if peer_tf_cache is not None and s in peer_tf_cache:
                    peer_tf[s] = peer_tf_cache[s]
                else:
                    ser = _resample_peer_close(peer_m15_source[s], s, tf_min)
                    if not ser.empty:
                        peer_tf[s] = ser
                        if peer_tf_cache is not None:
                            peer_tf_cache[s] = ser

    first_bar_ts = bars_idx[0]
    pre_times: Optional[pd.DatetimeIndex] = None
    for s in ("SPXUSD", "XAUUSD", "DJI30", "UKXGBP", "FRXEUR"):
        ser = peer_tf.get(s)
        if ser is not None and not ser.empty:
            pt = ser.index[ser.index < first_bar_ts]
            if len(pt) > 0:
                pre_times = pt if pre_times is None else pre_times.union(pt)
    pre_idx = pre_times.sort_values() if pre_times is not None else pd.DatetimeIndex([], dtype="datetime64[ms]")
    n_pre = int(len(pre_idx))
    ext_idx = pre_idx.append(bars_idx) if n_pre > 0 else bars_idx
    ext_base = pd.DataFrame(index=ext_idx)
    ext_base.index.name = "ts"

    aligned: Dict[str, np.ndarray] = {}
    t_close = bars["close"].to_numpy(dtype=np.float64)
    if n_pre > 0:
        aligned[t_sym] = np.concatenate([np.full(n_pre, np.nan, dtype=np.float64), t_close])
    else:
        aligned[t_sym] = t_close

    for s in MACRO_PEERS:
        ser = peer_tf.get(s)
        if ser is None or ser.empty:
            aligned[s] = np.full(len(ext_idx), np.nan, dtype=np.float64)
            continue
        merged = pd.merge_asof(
            ext_base, ser.rename(s).to_frame(), left_index=True, right_index=True, direction="backward"
        )
        # Strictly causal lag-1 shift BEFORE feature/signal computation
        aligned[s] = shift_past(merged[s].ffill().to_numpy(dtype=np.float64), 1)

    return pd.DataFrame(aligned, index=ext_idx), n_pre


def compute_mfx_feature_bundle(
    aligned: pd.DataFrame,
    target_symbol: str,
    n_pre: int = 0,
) -> Dict[str, np.ndarray]:
    """Computes strictly causal cross-asset Macro-to-FX features on `aligned`."""
    t_sym = str(target_symbol).upper()
    n_ext = len(aligned)
    n_out = max(0, n_ext - int(n_pre))
    if n_out == 0:
        return {}

    def _keep(arr: np.ndarray) -> np.ndarray:
        return np.ascontiguousarray(arr[n_pre:], dtype=np.float64)

    c_fx = aligned[t_sym].to_numpy(np.float64) if t_sym in aligned.columns else np.full(n_ext, np.nan)
    c_xau = aligned["XAUUSD"].to_numpy(np.float64) if "XAUUSD" in aligned.columns else np.full(n_ext, np.nan)
    c_spx = aligned["SPXUSD"].to_numpy(np.float64) if "SPXUSD" in aligned.columns else np.full(n_ext, np.nan)
    c_dji = aligned["DJI30"].to_numpy(np.float64) if "DJI30" in aligned.columns else np.full(n_ext, np.nan)
    c_ukx = aligned["UKXGBP"].to_numpy(np.float64) if "UKXGBP" in aligned.columns else np.full(n_ext, np.nan)
    c_frx = aligned["FRXEUR"].to_numpy(np.float64) if "FRXEUR" in aligned.columns else np.full(n_ext, np.nan)

    feats: Dict[str, np.ndarray] = {}

    # 1. Multi-horizon causal log returns & z-scores (macro closes already shifted by 1 bar)
    r_fx: Dict[int, np.ndarray] = {}
    r_xau: Dict[int, np.ndarray] = {}
    r_spx: Dict[int, np.ndarray] = {}
    r_dji: Dict[int, np.ndarray] = {}
    r_ukx: Dict[int, np.ndarray] = {}
    r_frx: Dict[int, np.ndarray] = {}
    z_fx: Dict[int, np.ndarray] = {}
    z_xau: Dict[int, np.ndarray] = {}

    for lb in (1, 2, 4, 8):
        fx_r = _causal_log_ret(c_fx, lb)
        x_r = _causal_log_ret(c_xau, lb)
        s_r = _causal_log_ret(c_spx, lb)
        d_r = _causal_log_ret(c_dji, lb)
        u_r = _causal_log_ret(c_ukx, lb)
        f_r = _causal_log_ret(c_frx, lb)
        r_fx[lb], r_xau[lb], r_spx[lb], r_dji[lb], r_ukx[lb], r_frx[lb] = fx_r, x_r, s_r, d_r, u_r, f_r

        mu_f, sd_f = _roll_mean_std_causal(fx_r, 48)
        fx_z = (fx_r - mu_f) / sd_f
        mu_x, sd_x = _roll_mean_std_causal(x_r, 48)
        x_z = (x_r - mu_x) / sd_x
        z_fx[lb] = fx_z
        z_xau[lb] = x_z
        feats[f"fx_z_{lb}"] = _keep(fx_z)
        feats[f"xau_z_{lb}"] = _keep(x_z)

        # MFX_01: Gold vs FX divergence z-score
        div_raw = x_r - fx_r
        mu_dv, sd_dv = _roll_mean_std_causal(div_raw, 48)
        feats[f"xau_fx_div_{lb}"] = _keep((div_raw - mu_dv) / sd_dv)

        # MFX_02: Europe vs UK Equity Spread (FRXEUR - UKXGBP)
        eu_uk_sp = f_r - u_r
        mu_eu, sd_eu = _roll_mean_std_causal(eu_uk_sp, 48)
        eu_uk_z = (eu_uk_sp - mu_eu) / sd_eu
        feats[f"eu_uk_z_{lb}"] = _keep(eu_uk_z)
        feats[f"eu_uk_pz_{lb}"] = _keep(shift_past(eu_uk_z, 1))

        # MFX_06: EU & US Cash-Open equity basket returns z-scores
        eu_bask = 0.5 * (np.nan_to_num(f_r, nan=0.0) + np.nan_to_num(u_r, nan=0.0))
        mu_eb, sd_eb = _roll_mean_std_causal(eu_bask, 48)
        feats[f"eu_eq_z_{lb}"] = _keep((eu_bask - mu_eb) / sd_eb)

        us_bask = 0.5 * (np.nan_to_num(s_r, nan=0.0) + np.nan_to_num(d_r, nan=0.0))
        mu_ub, sd_ub = _roll_mean_std_causal(us_bask, 48)
        feats[f"us_eq_z_{lb}"] = _keep((us_bask - mu_ub) / sd_ub)

    # 2. MFX_03: Global Equity Risk-On / Risk-Off Regime (SPXUSD + DJI30 trend & drawdown)
    spx_safe = np.nan_to_num(c_spx, nan=0.0)
    dji_safe = np.nan_to_num(c_dji, nan=0.0)
    spx_e20, spx_e50 = ema(spx_safe, 20), ema(spx_safe, 50)
    dji_e20, dji_e50 = ema(dji_safe, 20), ema(dji_safe, 50)
    us_bull = np.isfinite(c_spx) & np.isfinite(c_dji) & (spx_e20 > spx_e50) & (dji_e20 > dji_e50)
    us_bear = np.isfinite(c_spx) & np.isfinite(c_dji) & (spx_e20 < spx_e50) & (dji_e20 < dji_e50)
    feats["us_eq_bull"] = _keep(us_bull.astype(np.float64))
    feats["us_eq_bear"] = _keep(us_bear.astype(np.float64))

    lp_spx = np.where(np.isfinite(c_spx) & (c_spx > 0.0), np.log(np.maximum(c_spx, 1e-9)), np.nan)
    lp_dji = np.where(np.isfinite(c_dji) & (c_dji > 0.0), np.log(np.maximum(c_dji, 1e-9)), np.nan)
    lp_xau = np.where(np.isfinite(c_xau) & (c_xau > 0.0), np.log(np.maximum(c_xau, 1e-9)), np.nan)
    us_lp = 0.5 * (lp_spx + lp_dji)
    us_rmax = pd.Series(us_lp).rolling(64, min_periods=16).max().to_numpy(np.float64)
    feats["us_eq_dd"] = _keep(us_lp - us_rmax)

    # 3. MFX_04: Cross-Asset Realized-Vol Percentile (SPXUSD + XAUUSD)
    v_spx = rolling_std(np.nan_to_num(r_spx[1], nan=0.0), 16)
    v_xau = rolling_std(np.nan_to_num(r_xau[1], nan=0.0), 16)
    v_spx_n = v_spx / np.maximum(sma(v_spx, 64), 1e-8)
    v_xau_n = v_xau / np.maximum(sma(v_xau, 64), 1e-8)
    macro_vol_comp = 0.5 * (v_spx_n + v_xau_n)
    macro_vol_pct = pd.Series(macro_vol_comp).rolling(96, min_periods=24).rank(pct=True).to_numpy(np.float64)
    feats["macro_vol_pct"] = _keep(macro_vol_pct)

    # 4. MFX_05: Causal Rolling Multi-Asset Ridge-OLS Fair-Value Residual
    for lb in (2, 4):
        for w in (48, 96):
            for alpha in (0.05, 0.25):
                a_tag = f"{alpha:.2f}"
                rz, fz, r2 = _causal_ridge_ols_features(
                    r_fx[lb],
                    [r_xau[lb], r_spx[lb], r_ukx[lb], r_frx[lb]],
                    window=w,
                    alpha=alpha,
                )
                feats[f"ols_rz_{lb}_{w}_{a_tag}"] = _keep(rz)
                feats[f"ols_prz_{lb}_{w}_{a_tag}"] = _keep(shift_past(rz, 1))
                feats[f"ols_fz_{lb}_{w}_{a_tag}"] = _keep(fz)
                feats[f"ols_r2_{lb}_{w}_{a_tag}"] = _keep(r2)

    # 5. MFX_07: Gold / SPX Ratio (XAUUSD / SPXUSD) Risk Appetite
    gs_ratio = lp_xau - lp_spx
    gs_safe = np.nan_to_num(gs_ratio, nan=0.0)
    gs_e20 = ema(gs_safe, 20)
    gs_e50 = ema(gs_safe, 50)
    feats["gs_bull"] = _keep((np.isfinite(gs_ratio) & (gs_e20 > gs_e50)).astype(np.float64))
    feats["gs_bear"] = _keep((np.isfinite(gs_ratio) & (gs_e20 < gs_e50)).astype(np.float64))
    gs_z = zscore(gs_ratio, 48)
    feats["gs_z"] = _keep(gs_z)
    feats["gs_pz"] = _keep(shift_past(gs_z, 1))

    # 6. MFX_08: Cross-Asset Correlation-Break Decoupling
    macro_bask_4 = 0.25 * (
        np.nan_to_num(r_spx[4], nan=0.0)
        + np.nan_to_num(r_xau[4], nan=0.0)
        + np.nan_to_num(r_ukx[4], nan=0.0)
        + np.nan_to_num(r_frx[4], nan=0.0)
    )
    mu_mb, sd_mb = _roll_mean_std_causal(macro_bask_4, 48)
    macro_bask_z4 = (macro_bask_4 - mu_mb) / sd_mb
    s_fx4 = pd.Series(r_fx[4])
    s_mb4 = pd.Series(macro_bask_4)
    corr_long = s_fx4.rolling(192, min_periods=48).corr(s_mb4).shift(1).to_numpy(np.float64)
    feats["corr_long"] = _keep(corr_long)
    sgn_c = np.where(np.isfinite(corr_long) & (np.abs(corr_long) >= 0.08), np.sign(corr_long), 1.0)
    dec_raw = z_fx[4] - sgn_c * macro_bask_z4
    for w in (48, 96):
        corr_s = s_fx4.rolling(w, min_periods=max(16, w // 2)).corr(s_mb4).shift(1).to_numpy(np.float64)
        feats[f"corr_short_{w}"] = _keep(corr_s)
        mu_dc, sd_dc = _roll_mean_std_causal(dec_raw, w)
        dec_z = (dec_raw - mu_dc) / sd_dc
        feats[f"decouple_z_{w}"] = _keep(dec_z)
        feats[f"decouple_pz_{w}"] = _keep(shift_past(dec_z, 1))

    return feats


def precompute_mfx_indicators(ctx: Dict[str, Any], mfx_feats: Dict[str, np.ndarray]) -> Dict[str, Any]:
    """Combines target FX OHLC/TA arrays with causal cross-asset Macro features."""
    o = np.asarray(ctx["o"], dtype=np.float64)
    h = np.asarray(ctx["h"], dtype=np.float64)
    l = np.asarray(ctx["l"], dtype=np.float64)
    c = np.asarray(ctx["c"], dtype=np.float64)
    ps = float(ctx["ps"])

    a14 = atr(h, l, c, 14)
    a14_p = np.maximum(a14 / ps, 1.5)
    rng = np.maximum(h - l, 1e-12)
    r7 = rsi(c, 7)
    r14 = rsi(c, 14)
    dh12, dl12 = donchian_prev(h, l, 12)
    dh20, dl20 = donchian_prev(h, l, 20)

    return {
        **ctx,
        **mfx_feats,
        "o": o,
        "h": h,
        "l": l,
        "c": c,
        "atr14": a14,
        "atr14_pips": a14_p,
        "ibs": calc_ibs(h, l, c),
        "br": body_ratio(o, h, l, c),
        "up_wick": (h - np.maximum(o, c)) / rng,
        "dn_wick": (np.minimum(o, c) - l) / rng,
        "e8": ema(c, 8),
        "e20": ema(c, 20),
        "e34": ema(c, 34),
        "e60": ema(c, 60),
        "e96": ema(c, 96),
        "z20": zscore(c, 20),
        "z48": zscore(c, 48),
        "r7": r7,
        "pr7": shift_past(r7, 1),
        "r14": r14,
        "er20": efficiency_ratio(c, 20),
        "dh12": dh12,
        "dl12": dl12,
        "dh20": dh20,
        "dl20": dl20,
        "sp_ok_cache": {},
    }


# ==============================================================================
# 3. 8 Strictly-Causal Macro-to-FX Families (`MFX_01..MFX_08`)
# ==============================================================================
def build_mfx_family_grid(family: str) -> List[Dict[str, Any]]:
    f = str(family).strip().upper()
    if f == "MFX_01":
        base = cartesian_grid(
            lb=(2, 4, 8),
            mode=("div_fade", "lead_follow"),
            z_th=(1.5, 2.0),
            pol=(1, -1),
            sess=("all_clean", "lon_ny"),
            ex=(("be_ratchet", 1.4, 3.2, 24), ("ind_exit", 1.4, 3.0, 22), ("tp_time", 1.5, 3.4, 24)),
        )
    elif f == "MFX_02":
        base = cartesian_grid(
            lb=(2, 4, 8),
            mode=("cont", "snap"),
            z_th=(1.4, 1.9),
            pol=(1, -1),
            sess=("eu_active", "all_clean"),
            ex=(("be_ratchet", 1.3, 3.0, 22), ("ind_exit", 1.4, 3.0, 20), ("chandelier_22", 1.5, 3.8, 28)),
        )
    elif f == "MFX_03":
        base = cartesian_grid(
            mode=("risk_pb", "haven_fade"),
            dd_th=(0.012, 0.025),
            rsi_th=(38.0, 46.0),
            pol=(1, -1),
            ex=(("be_ratchet", 1.4, 3.2, 24), ("chandelier_22", 1.5, 4.0, 30), ("ind_exit", 1.4, 3.0, 22)),
        )
    elif f == "MFX_04":
        base = cartesian_grid(
            hi_pct=(0.68, 0.78),
            lo_pct=(0.25, 0.35),
            don_p=(12, 20),
            z_th=(1.5, 2.0),
            ex=(("be_ratchet", 1.4, 3.2, 24), ("chandelier_22", 1.5, 3.8, 28), ("tp_stale", 1.4, 3.0, 22)),
        )
    elif f == "MFX_05":
        base = cartesian_grid(
            lb=(2, 4),
            win=(48, 96),
            alpha=(0.05, 0.25),
            mode=("mr_resid", "lead_fair"),
            z_th=(1.5, 2.0),
            ex=(("ind_exit", 1.3, 3.0, 22), ("be_ratchet", 1.4, 3.2, 24), ("tp_stale", 1.4, 3.0, 20)),
        )
    elif f == "MFX_06":
        base = cartesian_grid(
            lb=(2, 4),
            win_mode=("both_handover", "lon", "ny"),
            mode=("follow", "fade"),
            eq_th=(0.9, 1.4),
            pol=(1, -1),
            dir_mode=("both", "long_only", "short_only"),
            ex=(("tp_time", 1.3, 2.8, 18), ("be_ratchet", 1.3, 3.0, 20)),
        )
    elif f == "MFX_07":
        base = cartesian_grid(
            mode=("trend_pb", "ratio_ext"),
            rsi_th=(38.0, 46.0),
            z_th=(1.4, 1.9),
            pol=(1, -1),
            ex=(("be_ratchet", 1.4, 3.2, 24), ("ind_exit", 1.4, 3.0, 22), ("chandelier_22", 1.5, 3.8, 28)),
        )
    elif f == "MFX_08":
        base = cartesian_grid(
            win=(48, 96),
            mode=("snapback", "breakout"),
            z_th=(1.4, 1.9),
            corr_cap=(0.20, 0.35),
            ex=(("ind_exit", 1.3, 3.0, 22), ("be_ratchet", 1.4, 3.2, 24), ("chandelier_22", 1.5, 3.8, 28)),
        )
    else:
        raise ValueError(f"Unknown MFX family: {family!r}")

    out: List[Dict[str, Any]] = []
    for raw in base:
        ex_mode, sl_m, tp_m, mh = raw.pop("ex")
        if ex_mode not in VALID_EXIT_MODES:
            raise AssertionError(f"Invalid exit_mode={ex_mode}")
        raw["exit_mode"] = ex_mode
        raw["sl_m"] = float(sl_m)
        raw["tp_m"] = float(tp_m)
        raw["max_hold"] = int(mh)
        out.append(raw)
    return out


def _mfx_session_ok(o_hr: np.ndarray, sess: str) -> np.ndarray:
    if sess == "lon_ny":
        return (o_hr >= 6) & (o_hr <= 16)
    if sess == "eu_active":
        return (o_hr >= 7) & (o_hr <= 17)
    if sess == "lon_open":
        return (o_hr >= 7) & (o_hr <= 11)
    if sess == "ny_open":
        return (o_hr >= 13) & (o_hr <= 17)
    if sess == "both_handover":
        return ((o_hr >= 7) & (o_hr <= 11)) | ((o_hr >= 13) & (o_hr <= 17))
    return ~np.isin(o_hr, (21, 22, 23))


def compute_mfx_raw_entries(
    family: str,
    ind: Dict[str, Any],
    params: Dict[str, Any],
    max_sp: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    fam = str(family).strip().upper()
    n = int(ind["n"])
    if n < 36:
        z = np.zeros(n, dtype=np.int8)
        u = np.zeros(n, dtype=np.uint8)
        return z, u, u, 0

    sp_ok = ind["sp_ok_cache"].get(max_sp)
    if sp_ok is None:
        sp_ok = np.asarray(ind["sp"], dtype=np.float64) <= float(max_sp)
        ind["sp_ok_cache"][max_sp] = sp_ok

    o, c = ind["o"], ind["c"]
    o_hr = np.asarray(ind["o_hr"], dtype=np.int8)
    a14 = ind["atr14"]
    ibs, br = ind["ibs"], ind["br"]
    r7, pr7, r14 = ind["r7"], ind["pr7"], ind["r14"]
    e20 = ind["e20"]

    sess_key = str(params.get("win_mode", params.get("sess", "all_clean")))
    base_ok = sp_ok & _mfx_session_ok(o_hr, sess_key) & np.isfinite(a14) & (a14 > 0.0)

    sig_l = np.zeros(n, dtype=bool)
    sig_s = np.zeros(n, dtype=bool)
    el = np.zeros(n, dtype=bool)
    exs = np.zeros(n, dtype=bool)

    if fam == "MFX_01":
        lb = int(params.get("lb", 4))
        mode = str(params.get("mode", "div_fade"))
        z_th = float(params.get("z_th", 1.5))
        pol = int(params.get("pol", 1))
        div_z = ind[f"xau_fx_div_{lb}"]
        xau_z = ind[f"xau_z_{lb}"]
        fx_z = ind[f"fx_z_{lb}"]
        if mode == "div_fade":
            ok = base_ok & np.isfinite(div_z)
            raw_pos = ok & (div_z >= z_th) & (c > o)
            raw_neg = ok & (div_z <= -z_th) & (c < o)
            sig_l, sig_s = (raw_pos, raw_neg) if pol == 1 else (raw_neg, raw_pos)
            el = np.isfinite(div_z) & ((div_z <= 0.1) if pol == 1 else (div_z >= -0.1))
            exs = np.isfinite(div_z) & ((div_z >= -0.1) if pol == 1 else (div_z <= 0.1))
        else:
            ok = base_ok & np.isfinite(xau_z) & np.isfinite(fx_z)
            raw_pos = ok & (xau_z >= z_th) & (np.abs(fx_z) <= 1.8)
            raw_neg = ok & (xau_z <= -z_th) & (np.abs(fx_z) <= 1.8)
            sig_l, sig_s = (raw_pos, raw_neg) if pol == 1 else (raw_neg, raw_pos)
            el = np.isfinite(e20) & (c < e20)
            exs = np.isfinite(e20) & (c > e20)

    elif fam == "MFX_02":
        lb = int(params.get("lb", 4))
        mode = str(params.get("mode", "cont"))
        z_th = float(params.get("z_th", 1.4))
        pol = int(params.get("pol", 1))
        ez = ind[f"eu_uk_z_{lb}"]
        epz = ind[f"eu_uk_pz_{lb}"]
        if mode == "cont":
            ok = base_ok & np.isfinite(ez)
            raw_pos = ok & (ez >= z_th) & (c >= o)
            raw_neg = ok & (ez <= -z_th) & (c <= o)
            sig_l, sig_s = (raw_pos, raw_neg) if pol == 1 else (raw_neg, raw_pos)
            el = np.isfinite(e20) & (c < e20)
            exs = np.isfinite(e20) & (c > e20)
        else:
            ok = base_ok & np.isfinite(ez) & np.isfinite(epz)
            raw_pos = ok & (epz <= -z_th) & (ez > epz) & (c > o)
            raw_neg = ok & (epz >= z_th) & (ez < epz) & (c < o)
            sig_l, sig_s = (raw_pos, raw_neg) if pol == 1 else (raw_neg, raw_pos)
            el = np.isfinite(ez) & (ez >= 0.0)
            exs = np.isfinite(ez) & (ez <= 0.0)

    elif fam == "MFX_03":
        mode = str(params.get("mode", "risk_pb"))
        dd_th = float(params.get("dd_th", 0.012))
        r_th = float(params.get("rsi_th", 42.0))
        pol = int(params.get("pol", 1))
        us_bull = ind["us_eq_bull"] > 0.5
        us_bear = ind["us_eq_bear"] > 0.5
        us_dd = ind["us_eq_dd"]
        us_z4 = ind["us_eq_z_4"]
        ok = base_ok & np.isfinite(us_dd) & np.isfinite(r7) & np.isfinite(pr7)
        if mode == "risk_pb":
            risk_on = us_bull & (us_dd > -dd_th)
            risk_off = us_bear | (us_dd <= -dd_th)
            raw_pos = ok & risk_on & (pr7 <= r_th) & (r7 > pr7) & (c > o)
            raw_neg = ok & risk_off & (pr7 >= (100.0 - r_th)) & (r7 < pr7) & (c < o)
            sig_l, sig_s = (raw_pos, raw_neg) if pol == 1 else (raw_neg, raw_pos)
        else:
            raw_pos = ok & (us_dd <= -dd_th) & np.isfinite(us_z4) & (us_z4 <= -1.0) & (r7 <= r_th) & (c > o)
            raw_neg = ok & (us_dd >= -0.25 * dd_th) & np.isfinite(us_z4) & (us_z4 >= 1.0) & (r7 >= (100.0 - r_th)) & (c < o)
            sig_l, sig_s = (raw_pos, raw_neg) if pol == 1 else (raw_neg, raw_pos)
        el = np.isfinite(r7) & (r7 >= 65.0)
        exs = np.isfinite(r7) & (r7 <= 35.0)

    elif fam == "MFX_04":
        hi_pct = float(params.get("hi_pct", 0.70))
        lo_pct = float(params.get("lo_pct", 0.30))
        don_p = int(params.get("don_p", 12))
        z_th = float(params.get("z_th", 1.5))
        vp = ind["macro_vol_pct"]
        dh = ind[f"dh{don_p}"]
        dl = ind[f"dl{don_p}"]
        z20 = ind["z20"]
        hi_ok = base_ok & np.isfinite(vp) & (vp >= hi_pct) & np.isfinite(dh) & np.isfinite(dl)
        lo_ok = base_ok & np.isfinite(vp) & (vp <= lo_pct) & np.isfinite(z20)
        sig_l = (hi_ok & (c > dh) & (ibs >= 0.54)) | (lo_ok & (z20 <= -z_th) & (c > o))
        sig_s = (hi_ok & (c < dl) & (ibs <= 0.46)) | (lo_ok & (z20 >= z_th) & (c < o))
        el = np.isfinite(e20) & (c < e20)
        exs = np.isfinite(e20) & (c > e20)

    elif fam == "MFX_05":
        lb = int(params.get("lb", 2))
        win = int(params.get("win", 48))
        alpha = float(params.get("alpha", 0.05))
        mode = str(params.get("mode", "mr_resid"))
        z_th = float(params.get("z_th", 1.5))
        a_tag = f"{alpha:.2f}"
        rz = ind[f"ols_rz_{lb}_{win}_{a_tag}"]
        prz = ind.get(f"ols_prz_{lb}_{win}_{a_tag}", shift_past(rz, 1))
        fz = ind[f"ols_fz_{lb}_{win}_{a_tag}"]
        fx_z = ind[f"fx_z_{lb}"]
        if mode == "mr_resid":
            ok = base_ok & np.isfinite(rz) & np.isfinite(prz)
            sig_l = ok & (prz <= -z_th) & (rz > prz) & (c > o)
            sig_s = ok & (prz >= z_th) & (rz < prz) & (c < o)
            el = np.isfinite(rz) & (rz >= 0.0)
            exs = np.isfinite(rz) & (rz <= 0.0)
        else:
            ok = base_ok & np.isfinite(fz) & np.isfinite(fx_z)
            sig_l = ok & (fz >= z_th) & (np.abs(fx_z) <= 1.6) & (c >= o)
            sig_s = ok & (fz <= -z_th) & (np.abs(fx_z) <= 1.6) & (c <= o)
            el = np.isfinite(e20) & (c < e20)
            exs = np.isfinite(e20) & (c > e20)

    elif fam == "MFX_06":
        lb = int(params.get("lb", 2))
        wmode = str(params.get("win_mode", "both_handover"))
        mode = str(params.get("mode", "follow"))
        eq_th = float(params.get("eq_th", 0.9))
        pol = int(params.get("pol", 1))
        eu_z = ind[f"eu_eq_z_{lb}"]
        us_z = ind[f"us_eq_z_{lb}"]
        is_lon = (o_hr >= 7) & (o_hr <= 11)
        is_ny = (o_hr >= 13) & (o_hr <= 17)
        if wmode == "lon":
            drv = eu_z
            w_mask = is_lon
        elif wmode == "ny":
            drv = us_z
            w_mask = is_ny
        else:
            drv = np.where(is_lon, eu_z, us_z)
            w_mask = is_lon | is_ny
        ok = base_ok & w_mask & np.isfinite(drv)
        if mode == "follow":
            raw_pos = ok & (drv >= eq_th) & (c >= o)
            raw_neg = ok & (drv <= -eq_th) & (c <= o)
        else:
            raw_pos = ok & (drv <= -eq_th) & (c > o) & (ibs >= 0.52)
            raw_neg = ok & (drv >= eq_th) & (c < o) & (ibs <= 0.48)
        sig_l, sig_s = (raw_pos, raw_neg) if pol == 1 else (raw_neg, raw_pos)
        el = (o_hr >= 18) | (np.isfinite(e20) & (c < e20))
        exs = (o_hr >= 18) | (np.isfinite(e20) & (c > e20))

    elif fam == "MFX_07":
        mode = str(params.get("mode", "trend_pb"))
        r_th = float(params.get("rsi_th", 42.0))
        z_th = float(params.get("z_th", 1.5))
        pol = int(params.get("pol", 1))
        gs_bull = ind["gs_bull"] > 0.5
        gs_bear = ind["gs_bear"] > 0.5
        gs_z = ind["gs_z"]
        gs_pz = ind["gs_pz"]
        ok = base_ok & np.isfinite(r7) & np.isfinite(pr7) & np.isfinite(r14)
        if mode == "trend_pb":
            raw_pos = ok & gs_bull & (pr7 <= r_th) & (r7 > pr7) & (r14 <= 60.0) & (c > o)
            raw_neg = ok & gs_bear & (pr7 >= (100.0 - r_th)) & (r7 < pr7) & (r14 >= 40.0) & (c < o)
        else:
            ok_z = ok & np.isfinite(gs_z) & np.isfinite(gs_pz)
            raw_pos = ok_z & (gs_pz <= -z_th) & (gs_z > gs_pz) & (r14 <= r_th + 10.0) & (c > o)
            raw_neg = ok_z & (gs_pz >= z_th) & (gs_z < gs_pz) & (r14 >= (90.0 - r_th)) & (c < o)
        sig_l, sig_s = (raw_pos, raw_neg) if pol == 1 else (raw_neg, raw_pos)
        el = np.isfinite(r14) & (r14 >= 60.0)
        exs = np.isfinite(r14) & (r14 <= 40.0)

    elif fam == "MFX_08":
        win = int(params.get("win", 48))
        mode = str(params.get("mode", "snapback"))
        z_th = float(params.get("z_th", 1.5))
        c_cap = float(params.get("corr_cap", 0.25))
        c_long = ind["corr_long"]
        c_short = ind[f"corr_short_{win}"]
        dec_z = ind[f"decouple_z_{win}"]
        pdec_z = ind.get(f"decouple_pz_{win}", shift_past(dec_z, 1))
        c_break = (
            np.isfinite(c_long)
            & np.isfinite(c_short)
            & (np.abs(c_long) >= 0.12)
            & ((np.abs(c_short) <= c_cap) | (c_short < c_long - 0.15))
        )
        if mode == "snapback":
            ok = base_ok & c_break & np.isfinite(dec_z) & np.isfinite(pdec_z)
            sig_l = ok & (pdec_z <= -z_th) & (dec_z > pdec_z) & (c > o)
            sig_s = ok & (pdec_z >= z_th) & (dec_z < pdec_z) & (c < o)
            el = np.isfinite(dec_z) & (dec_z >= 0.0)
            exs = np.isfinite(dec_z) & (dec_z <= 0.0)
        else:
            ok = base_ok & c_break & np.isfinite(ind["dh12"]) & np.isfinite(ind["dl12"]) & (ind["er20"] >= 0.18)
            sig_l = ok & (c > ind["dh12"]) & (ibs >= 0.54)
            sig_s = ok & (c < ind["dl12"]) & (ibs <= 0.46)
            el = np.isfinite(e20) & (c < e20)
            exs = np.isfinite(e20) & (c > e20)

    d_mode = str(params.get("dir_mode", "both"))
    if d_mode == "long_only":
        sig_s = np.zeros(n, dtype=bool)
    elif d_mode == "short_only":
        sig_l = np.zeros(n, dtype=bool)

    entry_ref = str(params.get("entry_ref", "base"))
    if entry_ref == "candle_confirm":
        sig_l &= (c > o) & (ibs >= 0.56)
        sig_s &= (c < o) & (ibs <= 0.44)
    elif entry_ref == "wick_or_body":
        sig_l &= (ind["dn_wick"] >= 0.35) | ((c > o) & (br >= 0.50))
        sig_s &= (ind["up_wick"] >= 0.35) | ((c < o) & (br >= 0.50))
    elif entry_ref == "session_tight":
        tight = (ind["sp"] <= 0.80 * max_sp) & (~((ind["c_dow"] == 4) & (o_hr >= 14)))
        sig_l &= tight
        sig_s &= tight

    warm = min(n, 36)
    sig_l[:warm] = False
    sig_s[:warm] = False
    sl_f, ss_f, el_f, ex_f = finalize_signals(sig_l, sig_s, el, exs)
    es = np.zeros(n, dtype=np.int8)
    es[sl_f] = 1
    es[ss_f] = -1
    return es, el_f, ex_f, int(np.count_nonzero(es))


def compute_mfx_signals(
    family: str,
    ind: Dict[str, Any],
    params: Dict[str, Any],
    max_sp: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    es, el, exs, cnt = compute_mfx_raw_entries(family, ind, params, max_sp)
    n = int(ind["n"])
    if n == 0:
        return np.empty(0, dtype=np.int8), np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64), 0

    ex_mode = str(params.get("exit_mode", "tp_time"))
    if ex_mode not in VALID_EXIT_MODES:
        raise ValueError(f"Unsupported MFX exit_mode={ex_mode!r}")
    prof = apply_exit_profile(params, default_sl=1.4, default_tp=3.2, default_hold=24, default_roll_flat=0, default_cooldown=0)
    el_use, ex_use, stale, ratchet, trail_m, be_trig = _exit_flags_from_mode(ex_mode, el, exs, n)

    sym = str(ind.get("symbol", "")).strip().upper()
    comm_p, slip_p = get_friction_pips(sym) if sym else (0.40, 0.20)
    min_sl = 5.0 if int(ind["tf"]) <= 15 else 7.0
    atr_safe = np.nan_to_num(ind["atr14_pips"], nan=12.0)
    sl_a = np.clip(atr_safe * prof["sl_m"], min_sl, 240.0)
    tp_a = np.clip(atr_safe * prof["tp_m"], min_sl * 1.5, 720.0)
    roll_flat = int(params.get("roll_flat", 0))

    sigs = build_dynamic_exit_signals_v3(
        es, el_use, ex_use, sl_a, tp_a,
        max(5, prof["max_hold"]),
        ind["fri_close"], ind["week_end"], ind["c_hr"],
        ind["bo"], ind["bh"], ind["bl"], ind["bc"],
        ind["ao"], ind["ah"], ind["al"], ind["ac"],
        ind["atr14"], float(ind["ps"]), float(comm_p), float(slip_p),
        stale, ratchet, roll_flat, trail_m, be_trig,
        int(params.get("loss_cd", 0)),
        float(params.get("adv_cut", 0.0)),
        int(params.get("prog_lock", 0)),
    )
    return sigs, sl_a, tp_a, cnt


# ==============================================================================
# 4. M15 Single-Position Composite Builder (`2X` / `3X`, `rollover_flat=-1`)
# ==============================================================================
def build_mfx_m15_component_arrays(
    m15_ctx: Dict[str, Any],
    comp_spec: Dict[str, Any],
    max_sp: float,
    tf_ind_map: Dict[int, Tuple[Dict[str, Any], Dict[str, Any]]],
) -> Dict[str, Any]:
    tf_min = int(comp_spec["tf"])
    fam = str(comp_spec["family"]).upper()
    params = dict(comp_spec["params"])
    ctx_k, ind_k = tf_ind_map[tf_min]

    es_k, el_k, exs_k, _ = compute_mfx_raw_entries(fam, ind_k, params, max_sp)
    prof = apply_exit_profile(params, default_sl=1.4, default_tp=3.2, default_hold=24, default_roll_flat=-1, default_cooldown=0)
    el_use, ex_use, stale, ratchet, trail_m, be_trig = _exit_flags_from_mode(prof["exit_mode"], el_k, exs_k, int(ctx_k["n"]))

    ps = float(m15_ctx["ps"])
    atr_safe = np.nan_to_num(ind_k["atr14_pips"], nan=12.0)
    sl_k = np.clip(atr_safe * prof["sl_m"], 7.0, 240.0)
    tp_k = np.clip(atr_safe * prof["tp_m"], 10.5, 720.0)
    atr_px_k = np.nan_to_num(ind_k["atr14"], nan=12.0 * ps)

    n15 = int(m15_ctx["n"])
    bms15 = m15_ctx["cm"]
    es15 = np.zeros(n15, dtype=np.int8)
    el15 = np.zeros(n15, dtype=np.uint8)
    exs15 = np.zeros(n15, dtype=np.uint8)
    sl15 = np.full(n15, 15.0, dtype=np.float64)
    tp15 = np.full(n15, 30.0, dtype=np.float64)
    atr15 = np.zeros(n15, dtype=np.float64)

    if tf_min == 15:
        es15, el15, exs15, sl15, tp15, atr15 = es_k, el_use, ex_use, sl_k, tp_k, atr_px_k
    else:
        bms_k = ctx_k["cm"]
        if n15 > 0 and len(bms_k) > 0:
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
        "mh": int(max(5, prof["max_hold"]) * scale),
        "stale": int(stale * scale),
        "ratchet": int(ratchet),
        "roll_flat": -1,
        "trail_m": float(trail_m),
        "be_trig": float(be_trig),
    }


def compute_mfx_composite_signals(
    m15_ctx: Dict[str, Any],
    comp_specs: List[Dict[str, Any]],
    max_sp: float,
    tf_ind_map: Dict[int, Tuple[Dict[str, Any], Dict[str, Any]]],
    precomp_list: Optional[List[Dict[str, Any]]] = None,
    enable_trail: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if precomp_list is None:
        precomp_list = [build_mfx_m15_component_arrays(m15_ctx, sp, max_sp, tf_ind_map) for sp in comp_specs]
    if not precomp_list or int(m15_ctx["n"]) == 0:
        n15 = int(m15_ctx["n"])
        return np.zeros(n15, dtype=np.int8), np.zeros(n15, dtype=np.float64), np.zeros(n15, dtype=np.float64)

    es_mat = np.vstack([p["es"] for p in precomp_list]).astype(np.int8)
    el_mat = np.vstack([p["el"] for p in precomp_list]).astype(np.uint8)
    exs_mat = np.vstack([p["exs"] for p in precomp_list]).astype(np.uint8)
    sl_mat = np.vstack([p["sl"] for p in precomp_list]).astype(np.float64)
    tp_mat = np.vstack([p["tp"] for p in precomp_list]).astype(np.float64)
    atr_mat = np.vstack([p["atr"] for p in precomp_list]).astype(np.float64)
    mh_arr = np.asarray([p["mh"] for p in precomp_list], dtype=np.int32)
    stale_arr = np.asarray([p["stale"] for p in precomp_list], dtype=np.int32)
    ratch_arr = np.asarray([p["ratchet"] for p in precomp_list], dtype=np.int8)
    roll_arr = np.asarray([p.get("roll_flat", -1) for p in precomp_list], dtype=np.int8)

    ps = float(m15_ctx["ps"])
    sym = str(m15_ctx.get("symbol", "")).strip().upper()
    comm_p, slip_p = get_friction_pips(sym) if sym else (0.40, 0.20)
    fri_close = m15_ctx.get("fri_close", np.zeros(int(m15_ctx["n"]), dtype=np.uint8))

    if enable_trail:
        trail_arr = np.asarray([p.get("trail_m", 0.0) for p in precomp_list], dtype=np.float64)
        be_arr = np.asarray([p.get("be_trig", 1.25) for p in precomp_list], dtype=np.float64)
        return _merge_composite_m15_kernel_trail(
            es_mat, el_mat, exs_mat, sl_mat, tp_mat, atr_mat,
            mh_arr, stale_arr, ratch_arr, roll_arr,
            fri_close, m15_ctx["week_end"], m15_ctx["c_hr"],
            m15_ctx["bo"], m15_ctx["bh"], m15_ctx["bl"], m15_ctx["bc"],
            m15_ctx["ao"], m15_ctx["ah"], m15_ctx["al"], m15_ctx["ac"],
            ps, float(comm_p), float(slip_p), trail_arr, be_arr,
        )
    return _merge_composite_m15_kernel(
        es_mat, el_mat, exs_mat, sl_mat, tp_mat, atr_mat,
        mh_arr, stale_arr, ratch_arr, roll_arr,
        fri_close, m15_ctx["week_end"], m15_ctx["c_hr"],
        m15_ctx["bo"], m15_ctx["bh"], m15_ctx["bl"], m15_ctx["bc"],
        m15_ctx["ao"], m15_ctx["ah"], m15_ctx["al"], m15_ctx["ac"],
        ps, float(comm_p), float(slip_p),
    )


# ==============================================================================
# 5. Runtime Execution, Standalone Renderer & Multipair Gate-0 Truncation Audit
# ==============================================================================
def _build_tick_ctx_for_tf(
    base_bars: pd.DataFrame,
    target_symbol: str,
    tf_min: int,
    ps: float,
) -> Dict[str, Any]:
    bars = base_bars if tf_min == 15 else resample_causal_bars(base_bars, timeframe_min=tf_min, pip_size=ps)
    if bars.empty:
        return {"n": 0, "tf": tf_min, "ps": ps, "symbol": target_symbol, "bars": bars}

    n_bars = len(bars)
    o = bars["open"].to_numpy(np.float64)
    h = bars["high"].to_numpy(np.float64)
    l = bars["low"].to_numpy(np.float64)
    c = bars["close"].to_numpy(np.float64)
    sp = np.maximum(bars["spread_pips"].to_numpy(np.float64), 0.1)
    o_hr = get_session_hours(bars, tf_min).astype(np.int8)
    c_hr = bars.index.hour.to_numpy(np.int8)
    c_dow = bars.index.dayofweek.to_numpy(np.int8)
    bms = bars["close_time_ms"].to_numpy(np.int64)
    fri_close, week_end = compute_causal_week_end(bms, c_dow, c_hr)

    half_sp = 0.5 * sp * ps
    wick_pad = 0.20 * sp * ps
    bo, bh, bl, bc = o - half_sp, h - half_sp, l - half_sp - wick_pad, c - half_sp
    ao, ah, al, ac = o + half_sp, h + half_sp + wick_pad, l + half_sp, c + half_sp

    h1 = bars if tf_min == 60 else resample_causal_bars(base_bars, timeframe_min=60, pip_size=ps)
    if h1.empty:
        atr_rel = np.ones(n_bars, dtype=np.float64)
    else:
        h1_h, h1_l, h1_c = h1["high"].to_numpy(np.float64), h1["low"].to_numpy(np.float64), h1["close"].to_numpy(np.float64)
        h1_df = pd.DataFrame({"atr_rel": atr(h1_h, h1_l, h1_c, 14) / np.maximum(atr(h1_h, h1_l, h1_c, 50), 1e-9)}, index=h1.index)
        atr_rel = (h1_df if tf_min == 60 else align_htf_to_ltf(bars, h1_df))["atr_rel"].fillna(1.0).to_numpy(np.float64)

    return {
        "symbol": target_symbol, "n": n_bars, "tf": tf_min, "ps": ps, "bars": bars, "cm": bms,
        "o": o, "h": h, "l": l, "c": c, "sp": sp,
        "bo": bo, "bh": bh, "bl": bl, "bc": bc,
        "ao": ao, "ah": ah, "al": al, "ac": ac,
        "o_hr": o_hr, "c_hr": c_hr, "c_dow": c_dow,
        "fri_close": fri_close, "week_end": week_end,
        "atr_rel": atr_rel,
    }


def _map_bars_to_ticks(
    ticks: np.ndarray,
    bms: np.ndarray,
    bar_sigs: np.ndarray,
    bar_sl: np.ndarray,
    bar_tp: np.ndarray,
    ps: float,
    max_spread: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_ticks = len(ticks)
    sigs = np.zeros(n_ticks, dtype=np.int8)
    sl_arr = np.zeros(n_ticks, dtype=np.float64)
    tp_arr = np.zeros(n_ticks, dtype=np.float64)
    if n_ticks == 0 or len(bar_sigs) == 0:
        return sigs, sl_arr, tp_arr
    tick_ts = ticks["timestamp"]
    t_bid = ticks["bid"]
    t_ask = ticks["ask"]
    for bi in np.where(bar_sigs != 0)[0]:
        ti = int(np.searchsorted(tick_ts, bms[bi], side="left"))
        if 0 <= ti < n_ticks:
            bs = int(bar_sigs[bi])
            if bs == 2 or ((t_ask[ti] - t_bid[ti]) / ps <= max_spread):
                sigs[ti] = bs
                sl_arr[ti] = bar_sl[bi]
                tp_arr[ti] = bar_tp[bi]
    return sigs, sl_arr, tp_arr


def run_standalone_mfx_multipair(
    ticks: np.ndarray,
    peer_m15_panel: pd.DataFrame,
    target_symbol: str,
    family: str,
    tf_min: int,
    params: Dict[str, Any],
    max_spread: float,
    pip_size: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_ticks = len(ticks)
    if n_ticks == 0 or peer_m15_panel is None or len(peer_m15_panel) == 0:
        return np.zeros(n_ticks, dtype=np.int8), np.zeros(n_ticks, dtype=np.float64), np.zeros(n_ticks, dtype=np.float64)
    t_sym = str(target_symbol).upper()
    if t_sym in FORBIDDEN_SYMBOLS:
        raise ValueError(f"Forbidden symbol: {t_sym}")

    base_bars = build_causal_time_bars(ticks, timeframe_min=15, pip_size=pip_size)
    if base_bars.empty:
        return np.zeros(n_ticks, dtype=np.int8), np.zeros(n_ticks, dtype=np.float64), np.zeros(n_ticks, dtype=np.float64)

    ctx = _build_tick_ctx_for_tf(base_bars, t_sym, tf_min, pip_size)
    if int(ctx["n"]) <= 36:
        return np.zeros(n_ticks, dtype=np.int8), np.zeros(n_ticks, dtype=np.float64), np.zeros(n_ticks, dtype=np.float64)

    aligned, n_pre = align_macro_peers_to_bars(ctx["bars"], peer_m15_panel, tf_min=tf_min, target_symbol=t_sym)
    feats = compute_mfx_feature_bundle(aligned, t_sym, n_pre=n_pre)
    ind = precompute_mfx_indicators(ctx, feats)
    bar_sigs, bar_sl, bar_tp, _ = compute_mfx_signals(family, ind, params, max_spread)
    return _map_bars_to_ticks(ticks, ctx["cm"], bar_sigs, bar_sl, bar_tp, pip_size, max_spread)


def run_composite_mfx_multipair(
    ticks: np.ndarray,
    peer_m15_panel: pd.DataFrame,
    target_symbol: str,
    components: List[Dict[str, Any]],
    max_spread: float,
    pip_size: float,
    enable_trail: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_ticks = len(ticks)
    if n_ticks == 0 or peer_m15_panel is None or len(peer_m15_panel) == 0 or not components:
        return np.zeros(n_ticks, dtype=np.int8), np.zeros(n_ticks, dtype=np.float64), np.zeros(n_ticks, dtype=np.float64)
    t_sym = str(target_symbol).upper()
    if t_sym in FORBIDDEN_SYMBOLS:
        raise ValueError(f"Forbidden symbol: {t_sym}")

    base_bars = build_causal_time_bars(ticks, timeframe_min=15, pip_size=pip_size)
    if base_bars.empty or len(base_bars) <= 36:
        return np.zeros(n_ticks, dtype=np.int8), np.zeros(n_ticks, dtype=np.float64), np.zeros(n_ticks, dtype=np.float64)

    m15_ctx = _build_tick_ctx_for_tf(base_bars, t_sym, 15, pip_size)
    tf_ind_map: Dict[int, Tuple[Dict[str, Any], Dict[str, Any]]] = {}
    for comp in components:
        tf_k = int(comp["tf"])
        if tf_k in tf_ind_map:
            continue
        ctx_k = m15_ctx if tf_k == 15 else _build_tick_ctx_for_tf(base_bars, t_sym, tf_k, pip_size)
        if int(ctx_k["n"]) == 0:
            return np.zeros(n_ticks, dtype=np.int8), np.zeros(n_ticks, dtype=np.float64), np.zeros(n_ticks, dtype=np.float64)
        aligned_k, n_pre_k = align_macro_peers_to_bars(ctx_k["bars"], peer_m15_panel, tf_min=tf_k, target_symbol=t_sym)
        feats_k = compute_mfx_feature_bundle(aligned_k, t_sym, n_pre=n_pre_k)
        ind_k = precompute_mfx_indicators(ctx_k, feats_k)
        tf_ind_map[tf_k] = (ctx_k, ind_k)

    bar_sigs, bar_sl, bar_tp = compute_mfx_composite_signals(
        m15_ctx, components, max_sp=max_spread, tf_ind_map=tf_ind_map, enable_trail=enable_trail
    )
    return _map_bars_to_ticks(ticks, m15_ctx["cm"], bar_sigs, bar_sl, bar_tp, pip_size, max_spread)


def render_mfx_strategy(cand: Dict[str, Any]) -> str:
    symbol = str(cand["symbol"]).upper()
    cid = str(cand["candidate_id"])
    family = str(cand["family"]).upper()
    tf_min = int(cand["tf"])
    max_sp = float(cand.get("max_spread", DEFAULT_SPREAD_LIMITS.get(symbol, 3.5)))
    t_risk = float(cand.get("target_risk_usd", 85.0))
    min_lot_v = float(cand.get("min_lot", 0.04))
    max_lot_v = float(cand.get("max_lot", 0.50))
    is_comp = bool(family == "MFX_COMP" or "components" in cand)
    fam_name = str(cand.get("family_name", MFX_FAMILY_NAMES.get(family, family)))

    if is_comp:
        specs = [{"family": str(c["family"]).upper(), "tf": int(c["tf"]), "params": dict(c["params"])} for c in cand["components"]]
        enable_trail = bool(cand.get("enable_trail", False))
        meta_block = f"COMPONENTS: List[Dict[str, Any]] = {specs!r}\nENABLE_TRAIL: bool = {enable_trail!r}"
        body_call = (
            "        return run_composite_mfx_multipair(\n"
            "            ticks=ticks,\n"
            "            peer_m15_panel=peer_m15_panel,\n"
            "            target_symbol=sym,\n"
            "            components=COMPONENTS,\n"
            "            max_spread=self.max_spread,\n"
            "            pip_size=ps,\n"
            "            enable_trail=ENABLE_TRAIL,\n"
            "        )"
        )
        run_import = "run_composite_mfx_multipair"
    else:
        params = dict(cand["params"])
        meta_block = f"PARAMS: Dict[str, Any] = {params!r}"
        body_call = (
            "        return run_standalone_mfx_multipair(\n"
            "            ticks=ticks,\n"
            "            peer_m15_panel=peer_m15_panel,\n"
            "            target_symbol=sym,\n"
            "            family=FAMILY,\n"
            "            tf_min=self.tf_min,\n"
            "            params=PARAMS,\n"
            "            max_spread=self.max_spread,\n"
            "            pip_size=ps,\n"
            "        )"
        )
        run_import = "run_standalone_mfx_multipair"

    return f'''#!/usr/bin/env python3
"""Standalone Causal Macro-to-FX Strategy: {cid} ({symbol} {family} M{tf_min})"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

from ta_edge_sop.four_frontiers.dukascopy_macro_miner import register_macro_miner_specs
from ta_edge_sop.four_frontiers.new5_macro_fx_miner import {run_import}
from tick_engine.core.config import PIP_SIZES, PIP_VALUES_USD

register_macro_miner_specs()

STRATEGY_TYPE = "MACRO_FX_MULTIPAIR"
FAMILY = {family!r}
FAMILY_NAME = {fam_name!r}
REQUIRED_PEERS: Tuple[str, ...] = ("XAUUSD", "SPXUSD", "DJI30", "UKXGBP", "FRXEUR")
{meta_block}


class MacroFxStrategy:
    name = {cid!r}
    tf_min = {tf_min}
    max_spread = {max_sp}
    is_multipair = True
    sizing_mode = "atr_norm"
    target_risk_usd = {t_risk}
    min_lot = {min_lot_v}
    max_lot = {max_lot_v}

    def __init__(
        self,
        symbol: str = "{symbol}",
        asset: Optional[str] = None,
        pip_size: Optional[float] = None,
        **kwargs: Any,
    ) -> None:
        self.symbol = (asset or symbol or "{symbol}").upper()
        self.pip_size = float(pip_size if pip_size is not None else PIP_SIZES.get(self.symbol, 0.0001))

    def compute_lots(self, sl_pips: float) -> float:
        pv = float(PIP_VALUES_USD.get(self.symbol, 10.0))
        return float(np.round(np.clip(self.target_risk_usd / (max(float(sl_pips), 5.0) * pv), self.min_lot, self.max_lot), 2))

    def generate_signals_multipair(
        self,
        ticks: np.ndarray,
        peer_m15_panel: pd.DataFrame,
        target_symbol: Optional[str] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        sym = (target_symbol or self.symbol).upper()
        ps = float(PIP_SIZES.get(sym, self.pip_size))
{body_call}

    def generate_signals(
        self,
        ticks: np.ndarray,
        peer_m15_panel: Optional[pd.DataFrame] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        if peer_m15_panel is None:
            n = len(ticks)
            return np.zeros(n, dtype=np.int8), np.zeros(n, dtype=np.float64), np.zeros(n, dtype=np.float64)
        return self.generate_signals_multipair(ticks, peer_m15_panel, self.symbol)


Strategy = MacroFxStrategy
'''


def synthesize_macro_fx_test_streams(
    target_symbol: str = "EURGBP",
    n_bars: int = 4800,
    step_ms: int = 900_000,
    seed: int = 2026,
    start_ts_iso: str = "2024-01-02T00:00:00Z",
) -> Tuple[np.ndarray, pd.DataFrame]:
    """
    Deterministic multi-regime synthetic target FX + 5 macro peer M15 streams
    covering low-vol chop, high-vol shocks, EU/UK divergence, US drawdowns,
    and correlation-break decoupling so all 8 `MFX_01..MFX_08` families trigger.
    """
    sym = str(target_symbol).upper()
    rng = np.random.default_rng(seed)
    ts0 = int(pd.Timestamp(start_ts_iso).timestamp() * 1000)
    ts = ts0 + np.arange(n_bars, dtype=np.int64) * int(step_ms)
    idx = np.arange(n_bars, dtype=np.float64)
    t = np.linspace(0.0, 44.0 * np.pi, n_bars)

    # Multi-regime envelope: quiet chop vs volatile shocks
    vol_env = np.where((np.arange(n_bars) % 960) < 420, 0.28, 1.45)
    # Periodic risk-off drawdown pulses (~2.5-3.5%)
    dd_pulse = np.where((np.arange(n_bars) % 800 >= 200) & (np.arange(n_bars) % 800 < 340), -0.028, 0.0)

    spx_drv = np.cumsum(rng.normal(0.00004, 0.0007, n_bars)) + vol_env * 0.018 * np.sin(t) + dd_pulse
    dji_drv = 0.92 * spx_drv + 0.008 * np.cos(1.3 * t)
    xau_drv = np.cumsum(rng.normal(0.00003, 0.0008, n_bars)) - vol_env * 0.020 * np.sin(1.25 * t + 0.5) - 0.8 * dd_pulse
    ukx_drv = 0.70 * spx_drv + vol_env * 0.015 * np.sin(1.8 * t + 0.3)
    frx_drv = 0.70 * spx_drv - vol_env * 0.016 * np.sin(1.8 * t + 0.9) + 0.012 * np.cos(2.7 * t)

    macro_bases = {"XAUUSD": 2150.0, "SPXUSD": 5000.0, "DJI30": 38500.0, "UKXGBP": 7750.0, "FRXEUR": 7950.0}
    macro_drvs = {"XAUUSD": xau_drv, "SPXUSD": spx_drv, "DJI30": dji_drv, "UKXGBP": ukx_drv, "FRXEUR": frx_drv}

    m15_cols: Dict[str, pd.Series] = {}
    for p_sym in MACRO_PEERS:
        p_ps = float(get_macro_asset_spec(p_sym)["pip_size"])
        idio = np.cumsum(rng.normal(0.0, 0.0003, n_bars))
        mid_p = macro_bases[p_sym] * np.exp(macro_drvs[p_sym] + idio)
        tk_p = np.empty(n_bars, dtype=TICK_DTYPE)
        tk_p["timestamp"] = ts
        tk_p["bid"] = mid_p - 0.5 * p_ps
        tk_p["ask"] = mid_p + 0.5 * p_ps
        bars_p = build_causal_time_bars(tk_p, timeframe_min=15, pip_size=p_ps)
        m15_cols[p_sym] = bars_p["close"]

    panel = pd.DataFrame(m15_cols).sort_index().ffill()
    panel.index = pd.to_datetime(panel.index).as_unit("ms")

    # Target FX stream: correlated in odd blocks, decoupled + sharp swing oscillations in even blocks
    corr_block = np.where((np.arange(n_bars) % 1200) < 600, 1.0, -0.6)
    fx_base = {"EURGBP": 0.855, "EURCHF": 0.945, "AUDNZD": 1.095, "GBPNZD": 2.085, "NZDCHF": 0.535}.get(sym, 1.0)
    fx_ps = float(PIP_SIZES.get(sym, 0.0001))
    fx_wave = (
        0.011 * corr_block * (frx_drv - ukx_drv) * 1.4
        + 0.009 * vol_env * np.sin(2.4 * t + 0.7)
        + 0.005 * np.cos(5.3 * t)
        + 0.0025 * np.sin(0.35 * idx)
    )
    fx_idio = np.cumsum(rng.normal(0.0, 0.00025, n_bars))
    fx_mid = fx_base * np.exp(fx_wave + fx_idio)
    ticks_fx = np.empty(n_bars, dtype=TICK_DTYPE)
    ticks_fx["timestamp"] = ts
    ticks_fx["bid"] = fx_mid - 0.5 * fx_ps
    ticks_fx["ask"] = fx_mid + 0.5 * fx_ps
    return ticks_fx, panel


def smoke_test_macro_fx_strategy(
    code_str: str,
    symbol: str,
    ticks: Optional[np.ndarray] = None,
    peer_m15_panel: Optional[pd.DataFrame] = None,
    max_signals: int = 4,
    min_signals: int = 0,
    require_nonzero: bool = False,
) -> Dict[str, Any]:
    """
    Compiles rendered `.py` strategy, verifies fallback `generate_signals(ticks)` returns
    zeros safely, and executes Gate-0 prefix-truncation check on `generate_signals_multipair`
    with BOTH `ticks[:cut]` and `peer_m15_panel[<= t_cut]` (`0` violations required).
    """
    sym = str(symbol).upper()
    ns: Dict[str, Any] = {"__name__": "mfx_gate0_mod", "__file__": str(ROOT_DIR / "v5.2" / "mfx_gate0.py")}
    exec(compile(code_str, "<mfx_gate0>", "exec"), ns)
    strat_cls = ns.get("Strategy")
    if strat_cls is None:
        raise ValueError("Rendered strategy missing `Strategy` alias")
    ps = float(PIP_SIZES.get(sym, 0.0001))
    inst = strat_cls(symbol=sym, asset=sym, pip_size=ps)

    if ticks is None or peer_m15_panel is None:
        ticks, peer_m15_panel = synthesize_macro_fx_test_streams(target_symbol=sym)

    # Confirm safe fallback when peer_m15_panel is omitted
    fb_sigs, fb_sl, fb_tp = inst.generate_signals(ticks)
    if len(fb_sigs) != len(ticks) or np.any(fb_sigs != 0):
        return {
            "ok": False,
            "emitted_signals": 0,
            "tested_signals": 0,
            "violations": 1,
            "details": ["Fallback generate_signals(ticks, None) did not return all-zero tuple"],
        }

    res = inst.generate_signals_multipair(ticks, peer_m15_panel, sym)
    sigs, sl_a, tp_a = res[0], res[1], res[2]
    nz = np.where(sigs != 0)[0]

    tested = 0
    violations = 0
    details: List[str] = []
    for idx in nz[:max_signals]:
        cut = min(len(ticks), int(idx) + 1)
        t_cut = pd.to_datetime(int(ticks["timestamp"][idx]), unit="ms")
        t_sub = ticks[:cut].copy()
        p_sub = peer_m15_panel.loc[peer_m15_panel.index <= t_cut].copy()
        r2 = inst.generate_signals_multipair(t_sub, p_sub, sym)
        tested += 1
        prefix_mism = int(np.count_nonzero(r2[0][:cut] != sigs[:cut]))
        if (
            prefix_mism > 0
            or int(r2[0][idx]) != int(sigs[idx])
            or abs(float(r2[1][idx]) - float(sl_a[idx])) > 1e-6
            or abs(float(r2[2][idx]) - float(tp_a[idx])) > 1e-6
        ):
            violations += 1
            details.append(
                f"idx={idx} prefix_mism={prefix_mism} full=({sigs[idx]},{sl_a[idx]:.2f},{tp_a[idx]:.2f}) "
                f"trunc=({r2[0][idx]},{r2[1][idx]:.2f},{r2[2][idx]:.2f})"
            )

    req_cnt = max(int(min_signals), 1 if require_nonzero else 0)
    return {
        "ok": bool(violations == 0 and len(nz) >= req_cnt),
        "emitted_signals": int(len(nz)),
        "tested_signals": tested,
        "violations": violations,
        "details": details,
    }


# ==============================================================================
# 6. Existing Seed Overlap Check & Blind Raw-Tick Dual-Era Holdout Evaluator
# ==============================================================================
def _load_existing_seeds_safe(
    sym: str,
    strat_dir: Optional[Path],
    input_root: Path,
    m15_segs: List[Dict[str, Any]],
    seg_peer_panels: Optional[Dict[int, pd.DataFrame]] = None,
) -> Dict[str, List[Dict[str, Any]]]:
    """Safely collects same-symbol discovery seed timestamps from file cache + live strategy files."""
    seeds_map: Dict[str, List[Dict[str, Any]]] = {}
    candidates: List[Path] = [ROOT_DIR / "results" / "ta_edge_sop" / "existing_verified_discovery_ts.json"]
    env_p = os.environ.get("TA_FLEET_SEEDS_JSON", "").strip()
    if env_p:
        candidates.insert(0, Path(env_p))
    if input_root.exists():
        for dirpath, _dirnames, filenames in os.walk(input_root, followlinks=True):
            if "existing_verified_discovery_ts.json" in filenames:
                candidates.append(Path(dirpath) / "existing_verified_discovery_ts.json")

    for p in candidates:
        try:
            if p.is_file():
                data = json.loads(p.read_text(encoding="utf-8"))
                by_sym = data.get("by_symbol", data) if isinstance(data, dict) else {}
                if isinstance(by_sym, dict):
                    for k, v in by_sym.items():
                        if isinstance(v, list):
                            seeds_map.setdefault(str(k).upper(), []).extend(v)
                    break
        except Exception:
            continue

    if strat_dir is not None:
        sym_u = sym.upper()
        sym_dir = strat_dir / sym_u
        if sym_dir.is_dir():
            ps = float(PIP_SIZES.get(sym_u, 0.0001))
            for sp_file in sorted(sym_dir.glob("*.py")):
                try:
                    code_str = sp_file.read_text(encoding="utf-8")
                    ns: Dict[str, Any] = {"__name__": f"ex_{sp_file.stem}", "__file__": str(sp_file)}
                    exec(compile(code_str, str(sp_file), "exec"), ns)
                    scls = ns.get("Strategy")
                    if scls is None or not m15_segs:
                        continue
                    inst = scls(symbol=sym_u, asset=sym_u, pip_size=ps)
                    ts_list: List[int] = []
                    for si, ctx in enumerate(m15_segs):
                        bars = ctx["bars"]
                        t_arr = np.zeros(len(bars), dtype=TICK_DTYPE)
                        t_arr["timestamp"] = ctx["cm"]
                        half_s = 0.5 * ctx["sp"] * ps
                        t_arr["bid"] = ctx["c"] - half_s
                        t_arr["ask"] = ctx["c"] + half_s
                        if getattr(inst, "is_multipair", False) and seg_peer_panels is not None and si in seg_peer_panels:
                            req_peers = set(getattr(inst, "REQUIRED_PEERS", ns.get("REQUIRED_PEERS", ())))
                            if not req_peers or req_peers.issubset(set(MACRO_PEERS)):
                                sigs, _, _ = inst.generate_signals_multipair(t_arr, seg_peer_panels[si], sym_u)
                            else:
                                continue
                        else:
                            sigs, _, _ = inst.generate_signals(t_arr)
                        en_m = (sigs == 1) | (sigs == -1)
                        ts_list.extend(t_arr["timestamp"][en_m].astype(np.int64).tolist())
                    if ts_list:
                        seeds_map.setdefault(sym_u, []).append(
                            {
                                "strategy_id": sp_file.stem,
                                "candidate_id": sp_file.stem,
                                "entry_ts": ts_list[:600],
                                "disc_ts": ts_list[:600],
                            }
                        )
                except Exception:
                    continue
    return seeds_map


def _widen_spread(ticks: np.ndarray, mult: float) -> np.ndarray:
    out = ticks.copy()
    mid = 0.5 * (ticks["bid"] + ticks["ask"])
    half_sp = 0.5 * (ticks["ask"] - ticks["bid"]) * float(mult)
    out["bid"] = mid - half_sp
    out["ask"] = mid + half_sp
    return out


def _load_chunk_ticks(
    era_dir: Path,
    chunk_weeks: List[int],
    warmup_weeks: int = WARMUP_PREV_WEEKS,
) -> Tuple[np.ndarray, int]:
    if not chunk_weeks:
        return np.empty(0, dtype=TICK_DTYPE), 0
    first_w = int(chunk_weeks[0])
    parts: List[np.ndarray] = []
    warmup_cnt = 0
    for w in range(max(1, first_w - warmup_weeks), first_w):
        wp = _find_week_file(era_dir, w)
        if wp is not None:
            arr = _safe_load_ticks(wp)
            if len(arr) > 0:
                parts.append(arr)
                warmup_cnt += len(arr)
    target_cnt = 0
    for w in chunk_weeks:
        tp = _find_week_file(era_dir, int(w))
        if tp is not None:
            arr = _safe_load_ticks(tp)
            if len(arr) > 0:
                parts.append(arr)
                target_cnt += len(arr)
    if target_cnt == 0 or not parts:
        return np.empty(0, dtype=TICK_DTYPE), 0
    return (parts[0] if len(parts) == 1 else np.concatenate(parts)), warmup_cnt


def _evaluate_mfx_holdout(
    sym: str,
    sym_dir: Path,
    peer_indices: Dict[str, List[Tuple[int, int, Path]]],
    finalists: List[Dict[str, Any]],
    week_m15_cache: Optional[Dict[Path, pd.Series]] = None,
) -> None:
    """Evaluates finalists strictly sequentially (workers=1) on blind raw Holdout ticks."""
    if not finalists:
        return
    ps = float(PIP_SIZES[sym])
    pip_val = float(PIP_VALUES_USD[sym])
    comm_p, slip_p = get_friction_pips(sym)

    sp_file = sym_dir / "split_10yr_100_100.json"
    if sp_file.is_file():
        raw_sp = json.loads(sp_file.read_text(encoding="utf-8"))
        era_items = [(k, v) for k, v in raw_sp.items() if str(k).startswith("era_") and isinstance(v, dict)]
        if not era_items and isinstance(raw_sp.get("eras"), dict):
            era_items = [(k, v) for k, v in raw_sp["eras"].items() if isinstance(v, dict)]
        era_items.sort(key=lambda kv: (str((kv[1].get("date_range") or [""])[0]), kv[0]))
        era_tuples = (
            ("holdout_15_19", era_items[0][0], sorted(int(w) for w in era_items[0][1]["holdout_weeks"])),
            ("holdout_21_26", era_items[1][0], sorted(int(w) for w in era_items[1][1]["holdout_weeks"])),
        )
    else:
        era_tuples = (
            ("holdout_15_19", "era_2015_2019", list(range(81, 181))),
            ("holdout_21_26", "era_2021_2026", list(range(101, 201))),
        )

    compiled: List[Tuple[Dict[str, Any], Any]] = []
    for f in finalists:
        cid = str(f["candidate_id"])
        ns: Dict[str, Any] = {"__name__": f"mfx_ho_{cid}", "__file__": str(ROOT_DIR / "v5.2" / f"{cid}.py")}
        exec(compile(f["code_str"], f"<{cid}>", "exec"), ns)
        compiled.append((f, ns["Strategy"](symbol=sym, asset=sym, pip_size=ps)))

    for era_key, era_sub, weeks in era_tuples:
        era_dir = sym_dir / era_sub
        chunks = [weeks[i : i + HOLDOUT_CHUNK_WEEKS] for i in range(0, len(weeks), HOLDOUT_CHUNK_WEEKS)]
        agg: Dict[str, Dict[str, Any]] = {
            str(f["candidate_id"]): {
                "p_base": [], "ts_base": [], "ex_base": [], "sl_base": [],
                "p_st": [], "ex_st": [], "sl_st": [],
                "t_risk": float(f.get("target_risk_usd", 85.0)),
                "min_lot": float(f.get("min_lot", 0.04)),
                "max_lot": float(f.get("max_lot", 0.50)),
            }
            for f in finalists
        }

        for ch in chunks:
            ticks, w_cnt = _load_chunk_ticks(era_dir, ch, warmup_weeks=WARMUP_PREV_WEEKS)
            if len(ticks) <= 500 or len(ticks) <= w_cnt:
                continue
            min_entry_ts = int(ticks["timestamp"][w_cnt]) if 0 < w_cnt < len(ticks) else 0
            span_start = int(ticks["timestamp"][0]) - 35 * DAY_MS
            span_end = int(ticks["timestamp"][-1])
            peer_panel = build_peer_panel_for_span(
                peer_indices, span_start, span_end, week_m15_cache=week_m15_cache
            )
            if peer_panel.empty:
                del ticks
                gc.collect()
                continue

            for f, inst in compiled:
                cid = str(f["candidate_id"])
                sigs, sl_a, tp_a = inst.generate_signals_multipair(ticks, peer_panel, sym)
                if np.any(sigs != 0):
                    tr = run_matching_loop(
                        ticks=ticks, signals=sigs, pip_size=ps, sl_pips=sl_a, tp_pips=tp_a,
                        use_slippage=True, close_at_end=True, commission_pips=comm_p,
                        entry_slippage_pips=slip_p, min_entry_timestamp=min_entry_ts,
                        enforce_subsequent_tick=True,
                    )
                    if len(tr) > 0:
                        agg[cid]["p_base"].extend(tr["pips"].astype(np.float64).tolist())
                        agg[cid]["ts_base"].extend(tr["signal_time"].astype(np.int64).tolist())
                        agg[cid]["ex_base"].extend(tr["exit_time"].astype(np.int64).tolist())
                        sig_m = (sigs == 1) | (sigs == -1)
                        sl_map = dict(zip(ticks["timestamp"][sig_m].tolist(), sl_a[sig_m].tolist()))
                        agg[cid]["sl_base"].extend([float(sl_map.get(int(st), 30.0)) for st in tr["signal_time"]])

            ticks_st = _widen_spread(ticks, 1.35)
            del ticks
            gc.collect()

            for f, inst in compiled:
                cid = str(f["candidate_id"])
                orig_ms = float(getattr(inst, "max_spread", DEFAULT_SPREAD_LIMITS.get(sym, 3.5)))
                inst.max_spread = orig_ms * 1.35
                try:
                    sigs_st, sl_st, tp_st = inst.generate_signals_multipair(ticks_st, peer_panel, sym)
                finally:
                    inst.max_spread = orig_ms
                if np.any(sigs_st != 0):
                    tr_st = run_matching_loop(
                        ticks=ticks_st, signals=sigs_st, pip_size=ps, sl_pips=sl_st, tp_pips=tp_st,
                        use_slippage=True, close_at_end=True, commission_pips=comm_p,
                        entry_slippage_pips=0.35, min_entry_timestamp=min_entry_ts,
                        enforce_subsequent_tick=True,
                    )
                    if len(tr_st) > 0:
                        agg[cid]["p_st"].extend(tr_st["pips"].astype(np.float64).tolist())
                        agg[cid]["ex_st"].extend(tr_st["exit_time"].astype(np.int64).tolist())
                        sig_ms = (sigs_st == 1) | (sigs_st == -1)
                        sl_maps = dict(zip(ticks_st["timestamp"][sig_ms].tolist(), sl_st[sig_ms].tolist()))
                        agg[cid]["sl_st"].extend([float(sl_maps.get(int(st), 30.0)) for st in tr_st["signal_time"]])

            del ticks_st, peer_panel
            gc.collect()

        yrs = max(len(weeks) / 52.0, 0.25)
        for f in finalists:
            cid = str(f["candidate_id"])
            rec = agg[cid]
            p_arr = np.asarray(rec["p_base"], dtype=np.float64)
            st_arr = np.asarray(rec["p_st"], dtype=np.float64)
            sl_arr = np.asarray(rec["sl_base"], dtype=np.float64)
            sl_st_arr = np.asarray(rec["sl_st"], dtype=np.float64)
            f[era_key] = compute_account_metrics(
                p_arr, sym, years=yrs, entry_sl_pips=sl_arr,
                target_risk_usd=rec["t_risk"], min_lot=rec["min_lot"], max_lot=rec["max_lot"],
            )
            f[f"{era_key}_stress"] = compute_account_metrics(
                st_arr, sym, years=yrs, entry_sl_pips=sl_st_arr,
                target_risk_usd=rec["t_risk"], min_lot=rec["min_lot"], max_lot=rec["max_lot"],
            )
            lots_b = np.round(np.clip(rec["t_risk"] / (np.maximum(sl_arr, 5.0) * pip_val), rec["min_lot"], rec["max_lot"]), 2) if len(p_arr) > 0 else np.empty(0)
            lots_s = np.round(np.clip(rec["t_risk"] / (np.maximum(sl_st_arr, 5.0) * pip_val), rec["min_lot"], rec["max_lot"]), 2) if len(st_arr) > 0 else np.empty(0)
            ret_pct = (p_arr * lots_b * pip_val) / 100.0 if len(p_arr) > 0 else np.empty(0)
            st_ret_pct = (st_arr * lots_s * pip_val) / 100.0 if len(st_arr) > 0 else np.empty(0)
            f[f"{era_key}_ts"] = sorted(int(x) for x in rec["ts_base"])
            f[f"{era_key}_tr"] = [[int(tx), round(float(r), 4)] for tx, r in sorted(zip(rec["ex_base"], ret_pct.tolist()))]
            f[f"{era_key}_stress_tr"] = [[int(tx), round(float(r), 4)] for tx, r in sorted(zip(rec["ex_st"], st_ret_pct.tolist()))]

    for f in finalists:
        tier, viab = grade_dual_era_viability(
            f["holdout_15_19"], f["holdout_21_26"], f["holdout_15_19_stress"], f["holdout_21_26_stress"], stage="HOLDOUT"
        )
        f["holdout_tier"] = tier
        f["holdout_viability"] = viab


# ==============================================================================
# 7. End-to-End Symbol Pipeline (`run_mfx_symbol`)
# ==============================================================================
def _build_mfx_tf_context_segments(
    sym_u: str,
    seg_dfs: List[pd.DataFrame],
    seg_peer_panels: Dict[int, pd.DataFrame],
    needed_tfs: Sequence[int],
) -> Tuple[Dict[int, List[Dict[str, Any]]], Dict[int, List[Dict[str, Any]]]]:
    tf_segments: Dict[int, List[Dict[str, Any]]] = {}
    tf_inds: Dict[int, List[Dict[str, Any]]] = {}
    for tf_min in sorted(set(int(x) for x in needed_tfs) | {15}):
        segs: List[Dict[str, Any]] = []
        inds: List[Dict[str, Any]] = []
        for seg_id, sdf in enumerate(seg_dfs):
            ctx = _build_segment_context(sdf, sym_u, tf_min=tf_min, seg_id=seg_id, base_tf=15)
            bars_seg = pd.DataFrame({"close": ctx["c"]}, index=pd.to_datetime(ctx["cm"], unit="ms"))
            aligned_p, n_pre = align_macro_peers_to_bars(
                bars_seg, seg_peer_panels[seg_id], tf_min=tf_min, target_symbol=sym_u
            )
            feats = compute_mfx_feature_bundle(aligned_p, sym_u, n_pre=n_pre)
            ind = precompute_mfx_indicators(ctx, feats)
            segs.append(ctx)
            inds.append(ind)
        tf_segments[tf_min] = segs
        tf_inds[tf_min] = inds
    return tf_segments, tf_inds


def _select_ortho_composite_pool(
    disc_survivors: List[Dict[str, Any]],
    near_misses: List[Dict[str, Any]],
    single_dir_misses: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    ranked_bal = sorted(
        disc_survivors + near_misses,
        key=lambda x: (1 if x["disc_tier"] != "REJECTED" else 0, float(x["disc_score"]), float(x["diag_score"])),
        reverse=True,
    )
    ortho: List[Dict[str, Any]] = []
    for c in ranked_bal:
        if any(_sym_overlap_pct(c.get("disc_ts", []), s.get("disc_ts", [])) >= 25.0 for s in ortho):
            continue
        ortho.append(c)
        if len(ortho) >= 18:
            break

    # Inject top net-positive single-direction seeds (especially MFX_06 long_only/short_only) for pairing
    for d_tag in ("long_only", "short_only"):
        dir_cands = sorted(
            [c for c in single_dir_misses if str(c["params"].get("dir_mode", "")) == d_tag],
            key=lambda x: (
                min(float(x["disc_15_19"]["pf"]), float(x["disc_21_26"]["pf"])),
                float(x["disc_15_19"]["net"]) + float(x["disc_21_26"]["net"]),
            ),
            reverse=True,
        )
        added_d = 0
        for c in dir_cands:
            if any(_sym_overlap_pct(c.get("disc_ts", []), s.get("disc_ts", [])) >= 25.0 for s in ortho):
                continue
            ortho.append(c)
            added_d += 1
            if added_d >= 3 or len(ortho) >= 24:
                break
        if len(ortho) >= 24:
            break
    return ortho


def run_mfx_symbol(
    sym: str,
    sym_dir: Path,
    m15_pq: Path,
    peer_indices: Dict[str, List[Tuple[int, int, Path]]],
    families: Sequence[str],
    cli_timeframes: Sequence[int],
    input_root: Path,
    out_dir: Path,
    strat_dir: Optional[Path],
    workers: int = 4,
    max_holdout_finalists: int = 16,
    skip_holdout: bool = False,
    week_m15_cache: Optional[Dict[Path, pd.Series]] = None,
) -> Dict[str, Any]:
    t0 = time.time()
    sym_u = sym.upper()
    if sym_u in FORBIDDEN_SYMBOLS:
        raise ValueError(f"Forbidden symbol: {sym_u}")
    _ = workers  # Discovery is vectorized; Holdout uses workers=1 for OOM safety
    accel_type, accel_name = _detect_accelerator()
    max_sp = float(DEFAULT_SPREAD_LIMITS.get(sym_u, 3.5))

    cli_tf_set = {int(t) for t in cli_timeframes}
    fam_list = [str(f).strip().upper() for f in families if str(f).strip().upper() in MFX_FAMILY_NAMES]
    fam_tfs_map: Dict[str, List[int]] = {}
    needed_tfs_set = {15}
    for fam in fam_list:
        allowed_tfs = [tf for tf in MFX_FAMILY_TFS[fam] if not cli_tf_set or tf in cli_tf_set]
        if not allowed_tfs:
            allowed_tfs = sorted(cli_tf_set) if cli_tf_set else list(MFX_FAMILY_TFS[fam])
        fam_tfs_map[fam] = allowed_tfs
        needed_tfs_set.update(allowed_tfs)
    needed_tfs = sorted(needed_tfs_set)
    print(f"\n[MFX START {sym_u}] accel={accel_type} ({accel_name}) | fams={fam_list} | tfs={needed_tfs}", flush=True)

    seg_dfs = load_fx_discovery_segments_raw(sym_u, m15_pq)
    seg_peer_panels: Dict[int, pd.DataFrame] = {}
    for seg_id, sdf in enumerate(seg_dfs):
        if sdf.empty:
            raise RuntimeError(f"Empty Discovery segment {seg_id} in {m15_pq}")
        s_min = int(sdf["close_time_ms"].min()) if "close_time_ms" in sdf.columns else int(sdf.index.as_unit("ms").asi8[0])
        s_max = int(sdf["close_time_ms"].max()) if "close_time_ms" in sdf.columns else int(sdf.index.as_unit("ms").asi8[-1])
        panel = build_peer_panel_for_span(
            peer_indices, s_min - 35 * DAY_MS, s_max, week_m15_cache=week_m15_cache
        )
        if panel.empty:
            raise RuntimeError(f"Empty macro peer panel for {sym_u} seg {seg_id} [{s_min - 35 * DAY_MS}, {s_max}]")
        seg_peer_panels[seg_id] = panel
        print(f"  seg {seg_id}: fx_m15={len(sdf)} peer_panel={len(panel)}", flush=True)

    tf_segments, tf_inds = _build_mfx_tf_context_segments(sym_u, seg_dfs, seg_peer_panels, needed_tfs)

    tested_configs = 0
    disc_survivors: List[Dict[str, Any]] = []
    near_misses: List[Dict[str, Any]] = []
    single_dir_misses: List[Dict[str, Any]] = []
    diag_pool: List[Dict[str, Any]] = []

    hope_profiles: Tuple[Tuple[str, float, float, int, float, str], ...] = (
        ("be_ratchet", 1.3, 3.0, 22, 85.0, "base"),
        ("be_ratchet", 1.5, 3.6, 28, 95.0, "candle_confirm"),
        ("chandelier_22", 1.5, 4.2, 32, 85.0, "base"),
        ("chandelier_22", 1.6, 4.6, 36, 95.0, "wick_or_body"),
        ("ind_exit", 1.4, 3.2, 24, 85.0, "candle_confirm"),
        ("ind_exit", 1.5, 3.6, 28, 95.0, "session_tight"),
        ("tp_stale", 1.4, 3.0, 22, 85.0, "wick_or_body"),
        ("tp_time", 1.5, 3.4, 24, 95.0, "session_tight"),
    )

    for fam in fam_list:
        grid = build_mfx_family_grid(fam)
        search_tfs = fam_tfs_map[fam]
        fam_hope_seeds: List[Dict[str, Any]] = []
        fam_dir_seeds: List[Dict[str, Any]] = []

        for tf_min in search_tfs:
            segs = tf_segments[tf_min]
            inds = tf_inds[tf_min]
            for gi, base_p in enumerate(grid):
                tested_configs += 1
                params = {**base_p, "sizing_mode": "atr_norm", "target_risk_usd": 85.0}
                seg_sigs = []
                tot_cnt = 0
                for ind in inds:
                    s, sl_a, tp_a, cnt = compute_mfx_signals(fam, ind, params, max_sp)
                    seg_sigs.append((s, sl_a, tp_a))
                    tot_cnt += cnt
                min_req_cnt = 22 if str(params.get("dir_mode", "both")) != "both" else 38
                if tot_cnt < min_req_cnt:
                    continue
                ev = evaluate_ta_candidate(
                    segs, seg_sigs, max_spread=max_sp, rollover_flat=0,
                    target_risk_usd=85.0, min_lot=0.04, max_lot=0.50,
                )
                rec = {
                    "candidate_id": f"{sym_u}_{fam}_M{tf_min}_{gi:04d}",
                    "symbol": sym_u,
                    "family": fam,
                    "family_name": MFX_FAMILY_NAMES[fam],
                    "tf": int(tf_min),
                    "params": params,
                    "max_spread": max_sp,
                    "sizing_mode": "atr_norm",
                    "target_risk_usd": 85.0,
                    "min_lot": 0.04,
                    "max_lot": 0.50,
                    "disc_tier": ev["tier"],
                    "disc_score": ev["score"],
                    "diag_score": ev["diag_score"],
                    "disc_viability": ev["viability"],
                    "disc_15_19": ev["seg_a"],
                    "disc_21_26": ev["seg_b"],
                    "disc_combined": ev["combined"],
                }
                diag_pool.append(rec)
                d_mode = str(params.get("dir_mode", "both"))
                if ev["tier"] != "REJECTED":
                    disc_survivors.append({**rec, "disc_ts": ev["trade_ts"]})
                elif ev["seg_a"]["net"] > 0.0 and ev["seg_b"]["net"] > 0.0:
                    if d_mode != "both":
                        if min(float(ev["seg_a"]["pf"]), float(ev["seg_b"]["pf"])) >= 1.04 and int(ev["combined"]["trades"]) >= 20:
                            single_dir_misses.append({**rec, "disc_ts": ev["trade_ts"]})
                            fam_dir_seeds.append(rec)
                    else:
                        near_misses.append({**rec, "disc_ts": ev["trade_ts"]})
                if d_mode == "both" and ev["combined"]["trades"] >= 38 and min(float(ev["seg_a"]["pf"]), float(ev["seg_b"]["pf"])) >= 1.02:
                    fam_hope_seeds.append(rec)

        fam_hope_seeds.sort(
            key=lambda x: (1 if x["disc_tier"] != "REJECTED" else 0, float(x["diag_score"])),
            reverse=True,
        )
        fam_dir_seeds.sort(
            key=lambda x: (min(float(x["disc_15_19"]["pf"]), float(x["disc_21_26"]["pf"])), float(x["diag_score"])),
            reverse=True,
        )
        hope_seeds = fam_hope_seeds[:3] + fam_dir_seeds[:2]

        ri = 0
        for seed in hope_seeds:
            tf_i = int(seed["tf"])
            segs_h = tf_segments[tf_i]
            inds_h = tf_inds[tf_i]
            for ex_m, sl_m, tp_m, mh, r_usd, eref in hope_profiles:
                ri += 1
                tested_configs += 1
                rp = {
                    **seed["params"],
                    "exit_mode": ex_m,
                    "sl_m": float(sl_m),
                    "tp_m": float(tp_m),
                    "max_hold": int(mh),
                    "entry_ref": eref,
                    "sizing_mode": "atr_norm",
                    "target_risk_usd": float(r_usd),
                }
                seg_sigs_h = []
                tot_h = 0
                for ind_h in inds_h:
                    sh, sl_h, tp_h, cnth = compute_mfx_signals(fam, ind_h, rp, max_sp)
                    seg_sigs_h.append((sh, sl_h, tp_h))
                    tot_h += cnth
                d_mode_h = str(rp.get("dir_mode", "both"))
                if tot_h < (20 if d_mode_h != "both" else 36):
                    continue
                ev_h = evaluate_ta_candidate(
                    segs_h, seg_sigs_h, max_spread=max_sp, rollover_flat=0,
                    target_risk_usd=float(r_usd), min_lot=0.04, max_lot=0.50,
                )
                rec_h = {
                    "candidate_id": f"{sym_u}_{fam}_M{tf_i}_REF{ri:02d}",
                    "symbol": sym_u,
                    "family": fam,
                    "family_name": MFX_FAMILY_NAMES[fam],
                    "tf": tf_i,
                    "params": rp,
                    "max_spread": max_sp,
                    "sizing_mode": "atr_norm",
                    "target_risk_usd": float(r_usd),
                    "min_lot": 0.04,
                    "max_lot": 0.50,
                    "disc_tier": ev_h["tier"],
                    "disc_score": ev_h["score"],
                    "diag_score": ev_h["diag_score"],
                    "disc_viability": ev_h["viability"],
                    "disc_15_19": ev_h["seg_a"],
                    "disc_21_26": ev_h["seg_b"],
                    "disc_combined": ev_h["combined"],
                }
                diag_pool.append(rec_h)
                if ev_h["tier"] != "REJECTED":
                    disc_survivors.append({**rec_h, "disc_ts": ev_h["trade_ts"]})
                elif ev_h["seg_a"]["net"] > 0.0 and ev_h["seg_b"]["net"] > 0.0:
                    if d_mode_h != "both":
                        if min(float(ev_h["seg_a"]["pf"]), float(ev_h["seg_b"]["pf"])) >= 1.04 and int(ev_h["combined"]["trades"]) >= 20:
                            single_dir_misses.append({**rec_h, "disc_ts": ev_h["trade_ts"]})
                    else:
                        near_misses.append({**rec_h, "disc_ts": ev_h["trade_ts"]})

    # Phase 3: 2X & 3X M15 Composites (`trail=False` and `trail=True`, `rollover_flat=-1`)
    ortho = _select_ortho_composite_pool(disc_survivors, near_misses, single_dir_misses)
    m15_segs = tf_segments[15]
    pre_by_seg: List[List[Dict[str, Any]]] = [[] for _ in range(len(m15_segs))]
    for si in range(len(m15_segs)):
        tf_map = {tf_k: (tf_segments[tf_k][si], tf_inds[tf_k][si]) for tf_k in needed_tfs}
        for sp_c in ortho:
            pre_by_seg[si].append(build_mfx_m15_component_arrays(m15_segs[si], sp_c, max_sp, tf_map))

    comp_survivors: List[Dict[str, Any]] = []
    comp_diag: List[Dict[str, Any]] = []
    n_o = len(ortho)
    if n_o >= 2:
        combos: List[Tuple[int, ...]] = []
        for i in range(n_o):
            for j in range(i + 1, n_o):
                combos.append((i, j))
        for i in range(min(n_o, 8)):
            for j in range(i + 1, min(n_o, 10)):
                for k in range(j + 1, min(n_o, 12)):
                    combos.append((i, j, k))

        for trail_flag in (False, True):
            tag = "TR" if trail_flag else "NT"
            for idxs in combos:
                specs = [ortho[x] for x in idxs]
                seg_sigs_c = [
                    compute_mfx_composite_signals(
                        m15_segs[si], specs, max_sp, {},
                        precomp_list=[pre_by_seg[si][x] for x in idxs],
                        enable_trail=trail_flag,
                    )
                    for si in range(len(m15_segs))
                ]
                if sum(int(np.count_nonzero((s == 1) | (s == -1))) for s, _, _ in seg_sigs_c) < 35:
                    continue
                for r_usd in (85.0, 95.0):
                    ev_c = evaluate_ta_candidate(
                        m15_segs, seg_sigs_c, max_spread=max_sp, rollover_flat=-1,
                        target_risk_usd=r_usd, min_lot=0.04, max_lot=0.50,
                    )
                    tested_configs += 1
                    if int(ev_c["combined"]["trades"]) < 40:
                        continue
                    pos_halves = sum(
                        1 for sk in ("sub1", "sub2", "sub3", "sub4")
                        if float(ev_c.get(sk, {}).get("pf", 0.0)) >= 1.0
                    )
                    cid_c = (
                        f"{sym_u}_MFXC_{tag}_{len(idxs)}X_"
                        + "_".join(f"{ortho[x]['family']}M{ortho[x]['tf']}" for x in idxs)
                        + f"_R{int(r_usd)}_"
                        + "".join(f"{x:02d}" for x in idxs)
                    )
                    c_rec = {
                        "candidate_id": cid_c[:64],
                        "symbol": sym_u,
                        "family": "MFX_COMP",
                        "family_name": f"MFX_COMPOSITE_{len(idxs)}X_{tag}",
                        "tf": 15,
                        "enable_trail": trail_flag,
                        "components": [{"family": ortho[x]["family"], "tf": ortho[x]["tf"], "params": ortho[x]["params"]} for x in idxs],
                        "max_spread": max_sp,
                        "target_risk_usd": r_usd,
                        "min_lot": 0.04,
                        "max_lot": 0.50,
                        "pos_halves": pos_halves,
                        "disc_tier": ev_c["tier"],
                        "disc_score": ev_c["score"],
                        "diag_score": ev_c["diag_score"],
                        "disc_viability": ev_c["viability"],
                        "disc_15_19": ev_c["seg_a"],
                        "disc_21_26": ev_c["seg_b"],
                        "disc_combined": ev_c["combined"],
                    }
                    comp_diag.append(c_rec)
                    if ev_c["tier"] != "REJECTED" and pos_halves >= 3:
                        comp_survivors.append({**c_rec, "disc_ts": ev_c["trade_ts"]})
                    elif ev_c["seg_a"]["net"] > 0.0 and ev_c["seg_b"]["net"] > 0.0 and pos_halves >= 3:
                        near_misses.append({**c_rec, "disc_ts": ev_c["trade_ts"]})

    # Phase 4: Gate-0 Multipair Audit & Orthogonal Selection -> Blind Holdout -> .py Export
    existing_seeds = _load_existing_seeds_safe(
        sym_u, strat_dir, input_root, m15_segs, seg_peer_panels=seg_peer_panels
    )
    smoke_ticks, smoke_panel = synthesize_macro_fx_test_streams(target_symbol=sym_u)
    finalists: List[Dict[str, Any]] = []
    selected_ts: List[List[int]] = []
    per_fam: Dict[str, int] = defaultdict(int)

    all_cands = sorted(
        comp_survivors + disc_survivors,
        key=lambda x: (1 if x["disc_tier"] != "REJECTED" else 0, float(x["disc_score"]), float(x["diag_score"])),
        reverse=True,
    )
    if len(all_cands) < 6:
        seen_cids = {c["candidate_id"] for c in all_cands}
        for c in sorted(near_misses, key=lambda x: float(x["diag_score"]), reverse=True):
            if c["candidate_id"] not in seen_cids:
                all_cands.append(c)
                seen_cids.add(c["candidate_id"])
                if len(all_cands) >= 12:
                    break

    for cand in all_cands:
        if len(finalists) >= max_holdout_finalists:
            break
        fk = str(cand["family"])
        cap = 6 if fk == "MFX_COMP" else 3
        if per_fam[fk] >= cap:
            continue
        ts_c = cand.get("disc_ts", [])
        if any(_sym_overlap_pct(ts_c, pts) >= 25.0 for pts in selected_ts):
            continue
        ov_ex, _ = max_same_symbol_seed_overlap_pct(sym_u, ts_c, existing_seeds, tol_ms=15 * 60_000)
        if ov_ex >= 25.0:
            continue
        code_str = render_mfx_strategy(cand)
        ast.parse(code_str)
        smoke = smoke_test_macro_fx_strategy(
            code_str, symbol=sym_u, ticks=smoke_ticks, peer_m15_panel=smoke_panel, max_signals=4
        )
        if not smoke["ok"] or smoke["violations"] != 0:
            print(f"  [GATE-0 FAIL] {cand['candidate_id']} smoke={smoke}", flush=True)
            continue
        cand["code_str"] = code_str
        cand["smoke"] = smoke
        finalists.append(cand)
        selected_ts.append(ts_c)
        per_fam[fk] += 1

    print(
        f"[MFX {sym_u} DISC] tested={tested_configs} disc={len(disc_survivors)} "
        f"comp={len(comp_survivors)} single_dir_nm={len(single_dir_misses)} gate0_finalists={len(finalists)}",
        flush=True,
    )
    tf_segments.clear()
    tf_inds.clear()
    seg_peer_panels.clear()
    gc.collect()

    if not skip_holdout and finalists:
        _evaluate_mfx_holdout(
            sym_u, sym_dir, peer_indices, finalists, week_m15_cache=week_m15_cache
        )

    certified = [f for f in finalists if f.get("holdout_tier") in CERTIFIED_TIERS]
    out_dir.mkdir(parents=True, exist_ok=True)
    for f in finalists:
        f.pop("disc_ts", None)
        if f.get("holdout_tier") in CERTIFIED_TIERS and "code_str" in f:
            s_sub = out_dir / sym_u
            s_sub.mkdir(parents=True, exist_ok=True)
            (s_sub / f"{f['candidate_id']}.py").write_text(f["code_str"], encoding="utf-8")
        elif not skip_holdout:
            f.pop("code_str", None)
            for tk in ("holdout_15_19_tr", "holdout_21_26_tr", "holdout_15_19_stress_tr", "holdout_21_26_stress_tr"):
                f.pop(tk, None)

    diag_pool.sort(key=lambda x: (1 if x["disc_tier"] != "REJECTED" else 0, float(x["diag_score"])), reverse=True)
    comp_diag.sort(key=lambda x: (1 if x["disc_tier"] != "REJECTED" else 0, float(x["diag_score"])), reverse=True)
    top_pos_comps = [{k: v for k, v in o.items() if k not in ("code_str", "disc_ts")} for o in ortho[:18]]

    report = {
        "symbol": sym_u,
        "mode": "mfx_macro_fx",
        "required_peers": list(REQUIRED_PEERS),
        "accelerator": f"{accel_type}:{accel_name}",
        "families": fam_list,
        "timeframes": needed_tfs,
        "tested_configs": int(tested_configs),
        "disc_survivors_count": len(disc_survivors),
        "comp_survivors_count": len(comp_survivors),
        "single_dir_near_miss_count": len(single_dir_misses),
        "holdout_finalists_count": len(finalists),
        "certified_count": len(certified),
        "elapsed_s": round(time.time() - t0, 1),
        "top_disc_diagnostic": [{k: v for k, v in d.items() if k != "disc_ts"} for d in diag_pool[:10]],
        "top_comp_diagnostic": [{k: v for k, v in c.items() if k != "disc_ts"} for c in comp_diag[:5]],
        "top_positive_components": top_pos_comps,
        "finalists": finalists,
    }
    rp = out_dir / f"new5_mfx_{sym_u}_report.json"
    rp.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"[MFX DONE {sym_u}] cert={len(certified)}/{len(finalists)} | tested={tested_configs} | elapsed={report['elapsed_s']}s | saved={rp}",
        flush=True,
    )
    return report


# ==============================================================================
# 8. Offline Gate-0 Self-Test & CLI Entrypoint
# ==============================================================================
def run_self_test() -> None:
    """Offline synthetic Gate-0 prefix-truncation & exit-mode parity self-test across all 8 MFX families + composites."""
    print("=== MFX MINER OFFLINE GATE-0 SELF-TEST ===", flush=True)
    register_macro_miner_specs()

    # 1. Verify distinct _exit_flags_from_mode signatures across all 5 valid exit modes
    dummy_el = np.zeros(10, dtype=np.uint8)
    dummy_el[3] = 1
    dummy_ex = np.zeros(10, dtype=np.uint8)
    dummy_ex[7] = 1
    sigs_seen = set()
    for em in sorted(VALID_EXIT_MODES):
        el_u, ex_u, st, rat, tr_m, be_t = _exit_flags_from_mode(em, dummy_el, dummy_ex, 10)
        sig = (int(np.any(el_u)), int(np.any(ex_u)), int(st), int(rat), round(float(tr_m), 2), round(float(be_t), 2))
        sigs_seen.add(sig)
    assert len(sigs_seen) == len(VALID_EXIT_MODES), f"Duplicate exit signatures: {sigs_seen}"
    print(f"[PASS] All {len(VALID_EXIT_MODES)} exit_modes produce distinct flags.", flush=True)

    # 2. Synthesize deterministic multi-regime target FX + 5 macro peer streams
    sym = "EURGBP"
    ps = float(PIP_SIZES[sym])
    ticks, panel = synthesize_macro_fx_test_streams(target_symbol=sym, n_bars=4800, step_ms=900_000, seed=2026)
    base_bars = build_causal_time_bars(ticks, timeframe_min=15, pip_size=ps)
    assert not base_bars.empty and not panel.empty

    comp_specs: List[Dict[str, Any]] = []
    for fam in MFX_FAMILIES:
        tf_min = 60 if 60 in MFX_FAMILY_TFS[fam] else MFX_FAMILY_TFS[fam][0]
        grid = build_mfx_family_grid(fam)
        assert grid, f"Empty grid for {fam}"
        params = {**grid[0], "sizing_mode": "atr_norm", "target_risk_usd": 85.0}
        if fam in ("MFX_01", "MFX_05"):
            comp_specs.append({"family": fam, "tf": tf_min, "params": params})

        # Direct ctx-level prefix truncation parity check
        ctx_full = _build_tick_ctx_for_tf(base_bars, sym, tf_min, ps)
        al_full, np_full = align_macro_peers_to_bars(ctx_full["bars"], panel, tf_min, sym)
        ind_full = precompute_mfx_indicators(ctx_full, compute_mfx_feature_bundle(al_full, sym, np_full))
        sig_f, _, _, _ = compute_mfx_signals(fam, ind_full, params, 5.0)

        cut_ticks = 3200
        t_cut = pd.to_datetime(int(ticks["timestamp"][cut_ticks - 1]), unit="ms")
        base_sub = build_causal_time_bars(ticks[:cut_ticks], timeframe_min=15, pip_size=ps)
        ctx_sub = _build_tick_ctx_for_tf(base_sub, sym, tf_min, ps)
        p_sub = panel.loc[panel.index <= t_cut].copy()
        al_sub, np_sub = align_macro_peers_to_bars(ctx_sub["bars"], p_sub, tf_min, sym)
        ind_sub = precompute_mfx_indicators(ctx_sub, compute_mfx_feature_bundle(al_sub, sym, np_sub))
        sig_p, _, _, _ = compute_mfx_signals(fam, ind_sub, params, 5.0)
        n_cmp = max(0, len(sig_p) - 2)
        mism = int(np.count_nonzero(sig_f[:n_cmp] != sig_p[:n_cmp]))
        assert mism == 0, f"Ctx-level truncation mismatch in {fam}: mism={mism}"

        # Render standalone .py, assert zero forbidden symbol strings, AST parse, and run Gate-0 audit
        cand = {
            "candidate_id": f"{sym}_{fam}_M{tf_min}_TEST",
            "symbol": sym,
            "family": fam,
            "tf": tf_min,
            "params": params,
            "max_spread": 5.0,
            "target_risk_usd": 85.0,
        }
        code_str = render_mfx_strategy(cand)
        for bad in FORBIDDEN_SYMBOLS:
            assert bad not in code_str.upper(), f"Forbidden symbol {bad} found in rendered {fam}"
        ast.parse(code_str)
        smoke = smoke_test_macro_fx_strategy(
            code_str, symbol=sym, ticks=ticks, peer_m15_panel=panel,
            max_signals=4, min_signals=3, require_nonzero=True,
        )
        assert smoke["ok"] and smoke["violations"] == 0 and smoke["emitted_signals"] >= 3, (
            f"Gate-0 fail on {fam}: {smoke}"
        )
        print(
            f"[PASS] {fam} M{tf_min} | direct_ctx_mism={mism} | emitted={smoke['emitted_signals']} | "
            f"tested={smoke['tested_signals']} | violations={smoke['violations']}",
            flush=True,
        )

    for trail_flag in (False, True):
        tag = "TR" if trail_flag else "NT"
        cand_c = {
            "candidate_id": f"{sym}_MFXC_{tag}_2X_TEST",
            "symbol": sym,
            "family": "MFX_COMP",
            "tf": 15,
            "enable_trail": trail_flag,
            "components": comp_specs,
            "max_spread": 5.0,
            "target_risk_usd": 85.0,
        }
        code_c = render_mfx_strategy(cand_c)
        for bad in FORBIDDEN_SYMBOLS:
            assert bad not in code_c.upper(), f"Forbidden symbol {bad} found in rendered MFX_COMP"
        ast.parse(code_c)
        smoke_c = smoke_test_macro_fx_strategy(
            code_c, symbol=sym, ticks=ticks, peer_m15_panel=panel,
            max_signals=4, min_signals=3, require_nonzero=True,
        )
        assert smoke_c["ok"] and smoke_c["violations"] == 0 and smoke_c["emitted_signals"] >= 3, (
            f"Composite Gate-0 fail trail={trail_flag}: {smoke_c}"
        )
        print(
            f"[PASS] MFX_COMP trail={trail_flag} | emitted={smoke_c['emitted_signals']} | "
            f"tested={smoke_c['tested_signals']} | violations={smoke_c['violations']}",
            flush=True,
        )

    print("=== ALL MFX SELF-TESTS PASSED (8/8 FAMILIES + 2 COMPOSITES, 0 VIOLATIONS) ===", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Wave 4 Cross-Asset Macro-to-FX Miner (MFX_01..MFX_08)")
    parser.add_argument("--symbols", default=",".join(TARGET_5_NEW_FX), help="Comma-separated target FX symbols")
    parser.add_argument("--families", default=",".join(MFX_FAMILIES), help="Comma-separated MFX_01..MFX_08")
    parser.add_argument("--timeframes", default="30,60,120,180,240", help="Comma-separated bar timeframes (min)")
    parser.add_argument("--input-root", default="/kaggle/input", help="Input root containing ticks and *_disc_m15.parquet")
    parser.add_argument("--workers", type=int, default=4, help="Worker hint (Holdout enforces workers=1 for OOM safety)")
    parser.add_argument("--out-dir", default="/kaggle/working/macro_fx", help="Output directory")
    parser.add_argument("--strat-dir", default=str(ROOT_DIR / "v5.2" / "strategies"), help="Existing certified strategies dir")
    parser.add_argument("--max-holdout-finalists", type=int, default=16, help="Max finalists per symbol")
    parser.add_argument("--time-budget-sec", type=float, default=36000.0, help="Soft time budget across symbols (s)")
    parser.add_argument("--skip-holdout", action="store_true", help="Skip Holdout phase (Discovery only)")
    parser.add_argument("--self-test", action="store_true", help="Run offline synthetic Gate-0 self-test and exit")
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

    register_macro_miner_specs()
    t_start = time.time()
    in_root = Path(args.input_root)
    out_dir = Path(args.out_dir)
    strat_dir = Path(args.strat_dir) if args.strat_dir else None
    symbols = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
    families = [f.strip().upper() for f in args.families.split(",") if f.strip()]
    timeframes = [int(t.strip()) for t in args.timeframes.split(",") if t.strip()]

    for sym in symbols:
        if sym in FORBIDDEN_SYMBOLS:
            raise ValueError(f"Forbidden symbol requested: {sym}")

    vaults = resolve_fx_vault_dirs(in_root)
    m15_paths = resolve_fx_disc_m15_paths(in_root)
    print(f"[MFX INIT] fx_vaults={sorted(vaults.keys())} fx_m15={sorted(m15_paths.keys())}", flush=True)

    print("[MFX INIT] Indexing 5 macro peer parquet timestamp bounds...", flush=True)
    peer_indices = {peer: index_peer_week_parquets(peer, in_root) for peer in MACRO_PEERS}
    for peer, idx_rows in peer_indices.items():
        print(f"  macro peer {peer}: {len(idx_rows)} week parquets indexed", flush=True)

    week_m15_cache: Dict[Path, pd.Series] = {}
    reports = []
    for sym in symbols:
        elapsed_tot = time.time() - t_start
        if elapsed_tot >= float(args.time_budget_sec):
            print(f"[MFX BUDGET] Stopping cleanly before {sym} ({elapsed_tot:.0f}s >= {args.time_budget_sec:.0f}s)", flush=True)
            break
        if sym not in vaults or sym not in m15_paths:
            print(f"[MFX SKIP] {sym}: vault={sym in vaults} m15={sym in m15_paths}", flush=True)
            continue
        rep = run_mfx_symbol(
            sym=sym,
            sym_dir=vaults[sym],
            m15_pq=m15_paths[sym],
            peer_indices=peer_indices,
            families=families,
            cli_timeframes=timeframes,
            input_root=in_root,
            out_dir=out_dir,
            strat_dir=strat_dir,
            workers=int(args.workers),
            max_holdout_finalists=int(args.max_holdout_finalists),
            skip_holdout=bool(args.skip_holdout),
            week_m15_cache=week_m15_cache,
        )
        reports.append({
            "symbol": sym,
            "certified": rep["certified_count"],
            "finalists": rep["holdout_finalists_count"],
            "elapsed_s": rep["elapsed_s"],
        })

    if not reports:
        raise RuntimeError(
            f"MFX ran 0/{len(symbols)} symbols (vaults={sorted(vaults.keys())}, m15={sorted(m15_paths.keys())})"
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "mfx_summary.json").write_text(
        json.dumps({"runs": reports, "total_elapsed_s": round(time.time() - t_start, 1)}, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
