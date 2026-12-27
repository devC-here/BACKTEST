#!/usr/bin/env python3
"""
Method #3: Strictly Causal Multi-Day / Weekly Structural Mean Reversion & Swing Miner
(`ta_edge_sop/four_frontiers/daily_weekly_swing_fx_miner.py`)
=====================================================================================
Targets the 5 FX crosses (`EURGBP`, `EURCHF`, `AUDNZD`, `GBPNZD`, `NZDCHF`) across
NY-Close (`22:00 UTC`) `H12` (`720m`) and `D1` (`1440m`) bars with completed `W1`
(Friday `22:00 UTC`) structural overlays, weekend-holding execution (`rollover_flat=-1`),
and raw-tick Dual-Era Holdout verification (`WARMUP_PREV_WEEKS=16`, `HOLDOUT_CHUNK_WEEKS=50`).

Six Strictly Causal Swing Families (`DWS_01..DWS_06`):
  - `DWS_01`: `DAILY_BB_ZSCORE_RANGE_FADE`
  - `DWS_02`: `WEEKLY_VALUE_AREA_SWEEP_FADE`
  - `DWS_03`: `CONNORS_RSI_MULTIDAY_PULLBACK`
  - `DWS_04`: `WEEKLY_ATR_STRETCH_REVERSAL`
  - `DWS_05`: `ADAPTIVE_CHOP_KELTNER_SWING`
  - `DWS_06`: `ASYM_WEEKLY_DRIFT_PULLBACK`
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
import hashlib
import json
import multiprocessing as mp
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ta_edge_sop.intraday_families_10yr import (  # noqa: E402
    _exit_flags_from_mode,
    _merge_composite_m15_kernel_v2,
)
from ta_edge_sop.lib import (  # noqa: E402
    DEFAULT_SPREAD_LIMITS,
    adx,
    atr,
    bollinger,
    calc_ibs,
    cartesian_grid,
    choppiness_index,
    compute_account_metrics,
    efficiency_ratio,
    ema,
    evaluate_ta_candidate,
    grade_dual_era_viability,
    heikin_ashi_causal,
    keltner,
    rsi,
    shift_past,
    stoch_rsi,
    zscore,
)
from ta_edge_sop.ta_core import (  # noqa: E402
    CERTIFIED_TIERS,
    build_dynamic_exit_signals_v3,
    max_same_symbol_seed_overlap_pct,
)
from tick_engine.core.causal_bars import (  # noqa: E402
    align_htf_to_ltf,
    build_causal_time_bars,
)
from tick_engine.core.config import PIP_SIZES, PIP_VALUES_USD, get_friction_pips  # noqa: E402
from tick_engine.core.dataloader import load_ticks  # noqa: E402
from tick_engine.core.engine import TICK_DTYPE, run_matching_loop  # noqa: E402

# ==============================================================================
# 0. Strict Allow-Lists, Constants & Epoch Anchors
# ==============================================================================
TARGET_5_NEW_FX: Tuple[str, ...] = ("EURGBP", "EURCHF", "AUDNZD", "GBPNZD", "NZDCHF")
TARGET_5_SET: frozenset[str] = frozenset(TARGET_5_NEW_FX)

CLI_ALLOWED_TIMEFRAMES: Tuple[int, ...] = (720, 1440)
CLI_ALLOWED_TF_SET: frozenset[int] = frozenset(CLI_ALLOWED_TIMEFRAMES)

DWS_FAMILIES: Tuple[str, ...] = (
    "DWS_01",
    "DWS_02",
    "DWS_03",
    "DWS_04",
    "DWS_05",
    "DWS_06",
)

DWS_FAMILY_NAMES: Dict[str, str] = {
    "DWS_01": "DAILY_BB_ZSCORE_RANGE_FADE",
    "DWS_02": "WEEKLY_VALUE_AREA_SWEEP_FADE",
    "DWS_03": "CONNORS_RSI_MULTIDAY_PULLBACK",
    "DWS_04": "WEEKLY_ATR_STRETCH_REVERSAL",
    "DWS_05": "ADAPTIVE_CHOP_KELTNER_SWING",
    "DWS_06": "ASYM_WEEKLY_DRIFT_PULLBACK",
}

VALID_EXIT_MODES: frozenset[str] = frozenset(
    {"tp_time", "be_ratchet", "chandelier_22", "ind_exit", "tp_stale"}
)

DEFAULT_TARGET_RISK_USD = 95.0
MIN_LOT = 0.01
MAX_LOT = 0.50
SL_MIN_PIPS = 25.0
SL_MAX_PIPS = 600.0
TP_MIN_PIPS = 40.0
TP_MAX_PIPS = 1800.0

MIN_BAR_TICKS = 10
WARMUP_PREV_WEEKS = 16
HOLDOUT_CHUNK_WEEKS = 50
CERT_MIN_COMB_ANN_PCT = 5.00
PEER_OVERLAP_MAX_PCT = 30.0
EXISTING_OVERLAP_MAX_PCT = 30.0

HOUR_MS = 3_600_000
DAY_MS = 86_400_000
H12_MS = 12 * HOUR_MS
WEEK_MS = 7 * DAY_MS
H12_ANCHOR_MS = 10 * HOUR_MS      # 1970-01-01 10:00:00 UTC -> buckets 10:00 & 22:00 UTC
D1_ANCHOR_MS = 22 * HOUR_MS       # 1970-01-01 22:00:00 UTC -> NY-Close 22:00 UTC
W1_ANCHOR_MS = DAY_MS + 22 * HOUR_MS  # 1970-01-02 22:00:00 UTC (Friday 22:00 UTC)
INTER_ERA_GAP_MS = 10 * DAY_MS


# ==============================================================================
# 1. Input Validators & Utilities
# ==============================================================================
def validate_target_symbol(symbol: str) -> str:
    """Strictly validates that `symbol` belongs to `TARGET_5_NEW_FX`."""
    sym = str(symbol).strip().upper()
    if sym not in TARGET_5_SET:
        raise ValueError(f"Unsupported symbol {sym!r}; allowed ONLY: {TARGET_5_NEW_FX}")
    return sym


def validate_target_symbols(symbols: Sequence[str]) -> List[str]:
    """Parses and validates target symbols against `TARGET_5_NEW_FX`."""
    out: List[str] = []
    seen: set[str] = set()
    for raw in symbols:
        s = str(raw).strip()
        if not s:
            continue
        sym = validate_target_symbol(s)
        if sym not in seen:
            seen.add(sym)
            out.append(sym)
    if not out:
        raise ValueError("No valid target symbols provided.")
    return out


def validate_timeframes(timeframes: Sequence[int]) -> List[int]:
    """Strictly enforces `{720, 1440}` allow-list for `--timeframes`."""
    out: List[int] = []
    seen: set[int] = set()
    for raw in timeframes:
        tf = int(raw)
        if tf not in CLI_ALLOWED_TF_SET:
            raise ValueError(
                f"Invalid timeframe {tf}; strictly allow-listed to {sorted(CLI_ALLOWED_TF_SET)}."
            )
        if tf not in seen:
            seen.add(tf)
            out.append(tf)
    if not out:
        raise ValueError("No valid timeframes provided.")
    return out


def _safe_load_ticks(pq_path: Path) -> np.ndarray:
    """Loads raw ticks safely, returning empty array on corrupt parquet."""
    try:
        return load_ticks(pq_path)
    except Exception as exc:
        print(f"[WARN] Skipping corrupt tick file {pq_path}: {exc}", flush=True)
        return np.empty(0, dtype=TICK_DTYPE)


def _find_week_file(era_dir: Path, week_num: int) -> Optional[Path]:
    """Locates `week_XXX.parquet` inside an era directory."""
    w = int(week_num)
    for pat in (f"week_{w:03d}.parquet", f"week_{w:04d}.parquet", f"week_{w:02d}.parquet", f"week_{w}.parquet"):
        p = era_dir / pat
        if p.is_file():
            return p
    return None


def _widen_spread(ticks: np.ndarray, mult: float) -> np.ndarray:
    """Widens bid-ask spread symmetrically around mid-price by `mult`."""
    out = ticks.copy()
    mid = 0.5 * (ticks["bid"] + ticks["ask"])
    half_sp = 0.5 * (ticks["ask"] - ticks["bid"]) * float(mult)
    out["bid"] = mid - half_sp
    out["ask"] = mid + half_sp
    return out


def _sym_overlap_pct(
    ts_a: Sequence[int],
    ts_b: Sequence[int],
    tol_ms: int = 12 * HOUR_MS,
) -> float:
    """Symmetric timestamp overlap percentage within `tol_ms`."""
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


def _short_cid(prefix: str, seed_key: str) -> str:
    """Produces deterministic <= 64-char candidate ID."""
    clean = "".join(ch if (ch.isalnum() or ch == "_") else "_" for ch in prefix)
    if len(clean) <= 64:
        return clean
    sfx = hashlib.sha1(seed_key.encode("utf-8")).hexdigest()[:6]
    return f"{clean[:57]}_{sfx}"


def _detect_accelerator() -> Tuple[str, str]:
    """Reports available CPU / CUDA / TPU hardware without raising."""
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


def _normalize_dt_index(df: pd.DataFrame) -> pd.DataFrame:
    """Normalizes bar index to timezone-naive sorted `datetime64[ms]`."""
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


# ==============================================================================
# 2. NY-Close (22:00 UTC) D1 / H12 & Completed W1 Causal Bar Builders
# ==============================================================================
def _causal_ny_close_bin_ms(
    m15_bars: pd.DataFrame,
    period_ms: int,
    anchor_ms: int,
) -> np.ndarray:
    """
    Assigns each right-labeled M15 bar to its NY-Close (`22:00 UTC`) HTF bin close
    timestamp (`(prev_boundary, boundary]`, `closed='right', label='right'`).

    Summer DST FX open guard (strictly causal):
    If an M15 bar opens on Sunday `20:00..21:59 UTC` (`open_dt.dayofweek == 6`
    and `20 <= open_dt.hour < 22`) AND the preceding `(Sat 22:00, Sun 20:00]`
    window on that same calendar Sunday had `< MIN_BAR_TICKS` ticks (real FX
    weekend closed -> Sunday open, rather than a continuous 24/7 synthetic feed),
    its bin key shifts `+2h` so Sunday `21:00..22:00` folds cleanly into Monday
    without creating a 1-hour Sunday partial bar.
    """
    idx = m15_bars.index.as_unit("ms")
    c_ms = idx.asi8.astype(np.int64)
    open_dt = idx - pd.Timedelta(minutes=15)
    vol_arr = (
        m15_bars["vol"].to_numpy(np.float64)
        if "vol" in m15_bars.columns
        else np.ones(len(m15_bars), dtype=np.float64)
    )

    is_sun_early = (open_dt.dayofweek == 6) & (open_dt.hour < 20)
    is_sun_open = (open_dt.dayofweek == 6) & (open_dt.hour >= 20) & (open_dt.hour < 22)

    eff_ms = c_ms.copy()
    if np.any(is_sun_open):
        # Strictly causal check per Sunday date: count ticks already observed earlier that Sunday
        open_dates = open_dt.normalize()
        sun_early_vol: Dict[pd.Timestamp, float] = {}
        if np.any(is_sun_early):
            for dt_k, v_k in zip(open_dates[is_sun_early], vol_arr[is_sun_early]):
                sun_early_vol[dt_k] = sun_early_vol.get(dt_k, 0.0) + float(v_k)
        for pos in np.where(is_sun_open)[0]:
            if sun_early_vol.get(open_dates[pos], 0.0) < float(MIN_BAR_TICKS):
                eff_ms[pos] = c_ms[pos] + 2 * HOUR_MS

    return ((eff_ms - int(anchor_ms) - 1) // int(period_ms) + 1) * int(period_ms) + int(anchor_ms)


def _aggregate_m15_by_bin(
    m15_bars: pd.DataFrame,
    bin_close_ms: np.ndarray,
    pip_size: float,
    min_vol: int = MIN_BAR_TICKS,
    last_tick_ts: Optional[int] = None,
) -> pd.DataFrame:
    """
    Aggregates right-labeled M15 bars by integer `bin_close_ms` (`closed='right',
    label='right'`), filtering out sparse weekend artifact bars (`vol < min_vol`)
    and any still-incomplete tail bar (`close_time_ms > last_tick_ts`).
    """
    if m15_bars is None or m15_bars.empty or len(bin_close_ms) == 0:
        return pd.DataFrame()

    p_size = float(pip_size)
    df = m15_bars.copy()
    has_vol = "vol" in df.columns
    has_sp = "spread_pips" in df.columns
    has_wk = "week_num" in df.columns
    if not has_vol:
        df["vol"] = np.ones(len(df), dtype=np.float64)
    if not has_sp:
        df["spread_pips"] = 0.0
    df["_w_sp"] = df["spread_pips"].to_numpy(np.float64) * df["vol"].to_numpy(np.float64)
    df["_bin_ms"] = np.asarray(bin_close_ms, dtype=np.int64)

    agg_spec: Dict[str, str] = {
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
        "vol": "sum",
        "_w_sp": "sum",
    }
    if has_wk:
        agg_spec["week_num"] = "last"

    bars = df.groupby("_bin_ms", sort=True).agg(agg_spec)
    bars = bars.dropna(subset=["open", "high", "low", "close"])
    if bars.empty:
        return pd.DataFrame()

    close_ms = bars.index.to_numpy(dtype=np.int64)
    keep = bars["vol"].to_numpy(np.float64) >= float(min_vol)
    if last_tick_ts is not None:
        keep &= close_ms <= int(last_tick_ts)
    bars = bars.loc[keep].copy()
    if bars.empty:
        return pd.DataFrame()

    close_ms = bars.index.to_numpy(dtype=np.int64)
    vol_safe = np.maximum(bars["vol"].to_numpy(np.float64), 1.0)
    bars["spread_pips"] = bars["_w_sp"].to_numpy(np.float64) / vol_safe
    bars = bars.drop(columns=["_w_sp"])
    bars["volume"] = bars["vol"]
    bars["tick_count"] = bars["vol"]
    bars["range_pips"] = (bars["high"] - bars["low"]) / p_size
    bars["body_pips"] = (bars["close"] - bars["open"]).abs() / p_size
    bars["close_time_ms"] = close_ms
    bars.index = pd.to_datetime(close_ms, unit="ms").as_unit("ms")
    return bars


def build_ny_close_bars(
    m15_bars: pd.DataFrame,
    tf_min: int,
    pip_size: float,
    min_vol: int = MIN_BAR_TICKS,
    last_tick_ts: Optional[int] = None,
) -> pd.DataFrame:
    """
    Resamples right-labeled M15 bars strictly causally into NY-Close `22:00 UTC`
    `D1` (`1440m`) or `10:00`/`22:00 UTC` `H12` (`720m`) bars.
    """
    tf_int = int(tf_min)
    if tf_int not in CLI_ALLOWED_TF_SET:
        raise ValueError(f"build_ny_close_bars only supports {sorted(CLI_ALLOWED_TF_SET)}, got {tf_int}")
    if m15_bars is None or m15_bars.empty:
        return pd.DataFrame()
    norm = _normalize_dt_index(m15_bars)
    if tf_int == 1440:
        bins = _causal_ny_close_bin_ms(norm, DAY_MS, D1_ANCHOR_MS)
    else:
        bins = _causal_ny_close_bin_ms(norm, H12_MS, H12_ANCHOR_MS)
    return _aggregate_m15_by_bin(norm, bins, pip_size=pip_size, min_vol=min_vol, last_tick_ts=last_tick_ts)


def build_completed_w1_bars(
    m15_bars: pd.DataFrame,
    pip_size: float,
    min_vol: int = MIN_BAR_TICKS,
    last_tick_ts: Optional[int] = None,
) -> pd.DataFrame:
    """
    Resamples right-labeled M15 bars strictly causally into Weekly (`W1`) bars
    closing every Friday `22:00 UTC` (`(prev_Fri 22:00, Fri 22:00]`).
    """
    if m15_bars is None or m15_bars.empty:
        return pd.DataFrame()
    norm = _normalize_dt_index(m15_bars)
    bins = _causal_ny_close_bin_ms(norm, WEEK_MS, W1_ANCHOR_MS)
    return _aggregate_m15_by_bin(norm, bins, pip_size=pip_size, min_vol=min_vol, last_tick_ts=last_tick_ts)


def compute_swing_gap_week_end(bms: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Causal swing engine flags:
      - `fri_close`: strictly all-zeros so multi-day trades hold over weekends.
      - `week_end`: 1 ONLY on arrival of a post-gap bar after a >10-day inter-era
        gap (`bms[i] - bms[i-1] > 10 * 86_400_000`), NEVER on normal 48h weekends.
    """
    n = len(bms)
    fri_close = np.zeros(n, dtype=np.uint8)
    week_end = np.zeros(n, dtype=np.uint8)
    if n > 1:
        bms_i = np.asarray(bms, dtype=np.int64)
        week_end[1:] = ((bms_i[1:] - bms_i[:-1]) > INTER_ERA_GAP_MS).astype(np.uint8)
    return fri_close, week_end


def _assemble_dws_ctx(
    bars: pd.DataFrame,
    w1_bars: pd.DataFrame,
    symbol: str,
    tf_min: int,
    ps: float,
    seg_id: int = 0,
    era_id: int = 0,
    years: float = 1.0,
) -> Dict[str, Any]:
    """Builds standardized swing segment/tick context from NY-Close bars + W1 bars."""
    o = bars["open"].to_numpy(np.float64)
    h = bars["high"].to_numpy(np.float64)
    l = bars["low"].to_numpy(np.float64)
    c = bars["close"].to_numpy(np.float64)
    vol = bars["vol"].to_numpy(np.float64) if "vol" in bars.columns else np.ones(len(bars), dtype=np.float64)
    sp = np.maximum(bars["spread_pips"].to_numpy(np.float64), 0.1)
    bms = bars["close_time_ms"].to_numpy(np.int64)
    wks = bars["week_num"].to_numpy(np.int16) if "week_num" in bars.columns else np.zeros(len(bars), dtype=np.int16)

    open_dt = (bars.index - pd.Timedelta(minutes=tf_min)).as_unit("ms")
    o_hr = open_dt.hour.to_numpy(np.int8)
    c_hr = bars.index.hour.to_numpy(np.int8)
    c_dow = bars.index.dayofweek.to_numpy(np.int8)
    fri_close, week_end = compute_swing_gap_week_end(bms)

    half_sp = 0.5 * sp * ps
    wick_pad = 0.20 * sp * ps
    bo, bh, bl, bc = o - half_sp, h - half_sp, l - half_sp - wick_pad, c - half_sp
    ao, ah, al, ac = o + half_sp, h + half_sp + wick_pad, l + half_sp, c + half_sp

    return {
        "seg_id": int(seg_id),
        "era_id": int(era_id),
        "years": float(years),
        "symbol": str(symbol).upper(),
        "tf": int(tf_min),
        "ps": float(ps),
        "n": len(bars),
        "bars": bars,
        "w1_bars": w1_bars,
        "o": o,
        "h": h,
        "l": l,
        "c": c,
        "vol": vol,
        "bo": bo,
        "bh": bh,
        "bl": bl,
        "bc": bc,
        "ao": ao,
        "ah": ah,
        "al": al,
        "ac": ac,
        "sp": sp,
        "cm": bms,
        "wks": wks,
        "o_hr": o_hr,
        "c_hr": c_hr,
        "c_dow": c_dow,
        "fri_close": fri_close,
        "week_end": week_end,
    }


def build_dws_ctx_from_m15(
    m15_bars: pd.DataFrame,
    symbol: str,
    tf_min: int,
    ps: float,
    seg_id: int = 0,
    era_id: int = 0,
    years: float = 1.0,
    last_tick_ts: Optional[int] = None,
) -> Optional[Dict[str, Any]]:
    """Builds NY-Close D1/H12 + completed W1 context from M15 bars."""
    sym = validate_target_symbol(symbol)
    tf_int = int(tf_min)
    if tf_int not in CLI_ALLOWED_TF_SET:
        raise ValueError(f"Unsupported swing TF {tf_int}; allowed={CLI_ALLOWED_TIMEFRAMES}")
    bars = build_ny_close_bars(m15_bars, tf_min=tf_int, pip_size=ps, last_tick_ts=last_tick_ts)
    if bars.empty:
        return None
    w1_bars = build_completed_w1_bars(m15_bars, pip_size=ps, last_tick_ts=last_tick_ts)
    return _assemble_dws_ctx(
        bars=bars,
        w1_bars=w1_bars,
        symbol=sym,
        tf_min=tf_int,
        ps=ps,
        seg_id=seg_id,
        era_id=era_id,
        years=years,
    )


def build_dws_ctx_from_ticks(
    ticks: np.ndarray,
    symbol: str,
    tf_min: int,
    ps: float,
    min_bars: int = 12,
) -> Optional[Dict[str, Any]]:
    """Builds strictly causal NY-Close swing context directly from raw `TICK_DTYPE`."""
    if len(ticks) == 0:
        return None
    last_tick_ts = int(ticks["timestamp"][-1])
    m15_bars = build_causal_time_bars(ticks, timeframe_min=15, pip_size=ps)
    if m15_bars.empty:
        return None
    ctx = build_dws_ctx_from_m15(
        m15_bars,
        symbol=symbol,
        tf_min=tf_min,
        ps=ps,
        last_tick_ts=last_tick_ts,
    )
    if ctx is None or int(ctx["n"]) < int(min_bars):
        return None
    return ctx


# ==============================================================================
# 3. Strict Discovery Vault/Cache Loader (`/tmp/dws_disc_cache/`)
# ==============================================================================
def _resolve_dws_cache_dir(cache_dir: Optional[Path] = None) -> Path:
    if cache_dir is not None:
        p = Path(cache_dir)
        p.mkdir(parents=True, exist_ok=True)
        return p
    base = Path("/tmp") if Path("/tmp").exists() else Path(tempfile.gettempdir())
    p = base / "dws_disc_cache"
    p.mkdir(parents=True, exist_ok=True)
    return p


def _infer_allowed_symbol_from_dir(sym_dir: Path) -> Optional[str]:
    name_u = sym_dir.name.upper()
    if name_u in TARGET_5_SET:
        return name_u
    tail = name_u.split("-")[-1]
    if tail in TARGET_5_SET:
        return tail
    sp_json = sym_dir / "split_10yr_100_100.json"
    if sp_json.is_file():
        try:
            data = json.loads(sp_json.read_text(encoding="utf-8"))
            cand = str(data.get("symbol", "")).strip().upper()
            if cand in TARGET_5_SET:
                return cand
        except Exception:
            pass
    hits = [
        p.name.replace("_disc_m15.parquet", "").upper()
        for p in sorted(sym_dir.glob("*_disc_m15.parquet"))
        if p.name.replace("_disc_m15.parquet", "").upper() in TARGET_5_SET
    ]
    if len(hits) == 1:
        return hits[0]
    return None


def resolve_fx_vault_dirs(input_root: Path = Path("/kaggle/input")) -> Dict[str, Path]:
    """Resolves raw 10yr tick directories (`era_2015_2019` + `era_2021_2026`) for `TARGET_5_NEW_FX`."""
    found: Dict[str, Path] = {}
    search_roots: List[Path] = []
    env_dir = os.environ.get("TRD_10YR_VAULT_DIR", "").strip()
    if env_dir:
        search_roots.append(Path(env_dir))
    for cand_r in (Path("/tmp/ticks_10yr"), Path(input_root), Path("/kaggle/input")):
        if cand_r not in search_roots:
            search_roots.append(cand_r)

    for base in search_roots:
        if not base.exists():
            continue
        for sym in TARGET_5_NEW_FX:
            if sym in found:
                continue
            direct = base / sym
            if (direct / "era_2015_2019").is_dir() and (direct / "era_2021_2026").is_dir():
                found[sym] = direct
        for dirpath, dirnames, _filenames in os.walk(base, followlinks=True):
            if "era_2015_2019" in dirnames and "era_2021_2026" in dirnames:
                sym_dir = Path(dirpath)
                sym = _infer_allowed_symbol_from_dir(sym_dir)
                if sym and sym not in found:
                    found[sym] = sym_dir
            dirnames[:] = [d for d in dirnames if not d.startswith("era_")]
    return found


def resolve_fx_disc_m15_paths(
    input_root: Path = Path("/kaggle/input"),
    cache_dir: Optional[Path] = None,
) -> Dict[str, Path]:
    """Discovers `<SYM>_disc_m15.parquet` across env/cache/input roots for `TARGET_5_NEW_FX`."""
    found: Dict[str, Path] = {}
    roots: List[Path] = []
    for ev in ("TA_DISC_M15_DIR", "TRD_10YR_VAULT_DIR"):
        v = os.environ.get(ev, "").strip()
        if v:
            roots.append(Path(v))
    c_dir = _resolve_dws_cache_dir(cache_dir)
    for cand_r in (Path(input_root), Path("/tmp/ticks_10yr"), Path("/tmp/disc_m15"), c_dir, Path("/kaggle/input")):
        if cand_r not in roots:
            roots.append(cand_r)

    for r in roots:
        if not r.exists():
            continue
        for sym in TARGET_5_NEW_FX:
            if sym in found:
                continue
            for cand in (r / f"{sym}_disc_m15.parquet", r / sym / f"{sym}_disc_m15.parquet"):
                if cand.is_file():
                    found[sym] = cand
                    break
        for dirpath, dirnames, filenames in os.walk(r, followlinks=True):
            for fn in sorted(filenames):
                if fn.endswith("_disc_m15.parquet"):
                    sym = fn.replace("_disc_m15.parquet", "").upper()
                    if sym in TARGET_5_SET and sym not in found:
                        found[sym] = Path(dirpath) / fn
            dirnames[:] = [d for d in dirnames if not d.startswith("era_")]
    return found


def _assert_no_holdout_week_nums(df: pd.DataFrame, source_label: str, sym: str) -> None:
    """Hard assertion blocking any Holdout week numbers from entering Discovery."""
    if "week_num" not in df.columns:
        raise ValueError(f"Missing 'week_num' column in {source_label} for {sym}")
    wk = df["week_num"].astype(np.int64)
    if wk.between(81, 180).any():
        raise AssertionError(f"Holdout leakage detected in {source_label} ({sym}): 2015-19 weeks 81..180 present!")
    if wk.between(1101, 1200).any():
        raise AssertionError(f"Holdout leakage detected in {source_label} ({sym}): 2021-26 weeks 101..200 present!")
    if len(wk) > 0 and int(wk.max()) <= 300 and wk.between(101, 200).any():
        raise AssertionError(f"Holdout leakage detected in {source_label} ({sym}): legacy weeks 101..200 present!")


def _build_disc_week_m15_task(args: Tuple[str, float, int, int]) -> Optional[pd.DataFrame]:
    pq_str, ps, raw_w, encoded_w = args
    ticks = _safe_load_ticks(Path(pq_str))
    if len(ticks) == 0:
        return None
    bars = build_causal_time_bars(ticks, timeframe_min=15, pip_size=ps)
    if bars.empty:
        return None
    bars["week_num"] = np.int16(encoded_w)
    bars["raw_week"] = np.int16(raw_w)
    return bars


def build_disc_m15_from_ticks(
    sym: str,
    sym_dir: Path,
    cache_dir: Optional[Path] = None,
    workers: int = 1,
) -> Path:
    """
    Strictly builds `<SYM>_disc_m15.parquet` inside `/tmp/dws_disc_cache/` using ONLY
    quarantined Discovery weeks (`W1..80`, `W181..261`, `W1001..1100`, `W1201..1300`).
    """
    sym_u = validate_target_symbol(sym)
    out_dir = _resolve_dws_cache_dir(cache_dir)
    out_pq = out_dir / f"{sym_u}_disc_m15.parquet"
    if out_pq.is_file():
        df_chk = pd.read_parquet(out_pq)
        _assert_no_holdout_week_nums(df_chk, str(out_pq), sym_u)
        return out_pq

    ps = float(PIP_SIZES[sym_u])
    era15_weeks = list(range(1, 81)) + list(range(181, 262))
    era21_weeks = list(range(1, 101)) + list(range(201, 301))

    assert not any(81 <= w <= 180 for w in era15_weeks), "Era 15-19 Holdout weeks leaked into Discovery list!"
    assert not any(101 <= w <= 200 for w in era21_weeks), "Era 21-26 Holdout weeks leaked into Discovery list!"

    tasks: List[Tuple[str, float, int, int]] = []
    era15_dir = sym_dir / "era_2015_2019"
    for w in era15_weeks:
        assert not (81 <= w <= 180)
        wp = _find_week_file(era15_dir, w)
        if wp is not None:
            tasks.append((str(wp), ps, w, w))

    era21_dir = sym_dir / "era_2021_2026"
    for w in era21_weeks:
        assert not (101 <= w <= 200)
        enc_w = 1000 + w
        assert not (1101 <= enc_w <= 1200)
        wp = _find_week_file(era21_dir, w)
        if wp is not None:
            tasks.append((str(wp), ps, w, enc_w))

    if not tasks:
        raise FileNotFoundError(f"No Discovery week parquets found under {sym_dir} for {sym_u}")

    parts: List[pd.DataFrame] = []
    n_w = min(max(1, int(workers)), 4)
    if n_w > 1 and len(tasks) > 8:
        with ProcessPoolExecutor(max_workers=n_w, mp_context=mp.get_context("spawn")) as pool:
            for res in pool.map(_build_disc_week_m15_task, tasks, chunksize=8):
                if res is not None and not res.empty:
                    parts.append(res)
    else:
        for t_arg in tasks:
            res = _build_disc_week_m15_task(t_arg)
            if res is not None and not res.empty:
                parts.append(res)

    if not parts:
        raise RuntimeError(f"Built 0 M15 Discovery bars for {sym_u} from {sym_dir}")

    full = pd.concat(parts).sort_index()
    if full.index.has_duplicates:
        full = full[~full.index.duplicated(keep="last")]
    _assert_no_holdout_week_nums(full, f"built:{sym_u}", sym_u)

    tmp_pq = out_pq.with_suffix(".parquet.tmp")
    full.to_parquet(tmp_pq)
    tmp_pq.replace(out_pq)
    print(f"[DWS CACHE] Built Discovery M15 cache for {sym_u}: {len(full)} bars -> {out_pq}", flush=True)
    return out_pq


def load_dws_discovery_segments(
    sym: str,
    m15_pq: Path,
    timeframes: Sequence[int],
) -> Tuple[List[pd.DataFrame], Dict[int, List[Dict[str, Any]]]]:
    """
    Loads isolated Discovery M15 segments (`Seg 0..3`, zero Holdout weeks) and builds
    NY-Close `720m` / `1440m` + completed `W1` segment contexts for each TF.
    """
    sym_u = validate_target_symbol(sym)
    tfs = validate_timeframes(timeframes)
    ps = float(PIP_SIZES[sym_u])

    df = pd.read_parquet(m15_pq)
    df = _normalize_dt_index(df)
    _assert_no_holdout_week_nums(df, str(m15_pq), sym_u)

    wk = df["week_num"].astype(np.int64)
    if int(wk.max()) > 1000:
        seg_specs = [
            (0, 0, 80.0 / 52.0, df[wk <= 80].copy()),
            (1, 0, 81.0 / 52.0, df[(wk >= 181) & (wk <= 261)].copy()),
            (2, 1, 100.0 / 52.0, df[(wk >= 1001) & (wk <= 1100)].copy()),
            (3, 1, 100.0 / 52.0, df[wk >= 1201].copy()),
        ]
    else:
        seg_specs = [
            (0, 0, 100.0 / 52.0, df[wk <= 100].copy()),
            (1, 1, 100.0 / 52.0, df[wk >= 201].copy()),
        ]

    m15_segs = [sdf for _, _, _, sdf in seg_specs]
    tf_contexts: Dict[int, List[Dict[str, Any]]] = {tf: [] for tf in tfs}
    for tf_min in tfs:
        for seg_id, era_id, yrs, sdf in seg_specs:
            if sdf.empty:
                raise AssertionError(f"Empty Discovery M15 segment {seg_id} for {sym_u}")
            ctx = build_dws_ctx_from_m15(
                sdf,
                symbol=sym_u,
                tf_min=tf_min,
                ps=ps,
                seg_id=seg_id,
                era_id=era_id,
                years=yrs,
            )
            if ctx is None or int(ctx["n"]) == 0:
                raise AssertionError(f"Empty resampled M{tf_min} segment {seg_id} for {sym_u}")
            tf_contexts[tf_min].append(ctx)

    return m15_segs, tf_contexts


# ==============================================================================
# 4. W1 Structural Features & D1/H12 Precomputed Indicators
# ==============================================================================
def _compute_w1_value_area(
    w1_l: np.ndarray,
    w1_c: np.ndarray,
    w1_h: np.ndarray,
    window: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Strictly causal rolling `[Q10, Q50, Q90]` over `window` completed W1 bars."""
    m = len(w1_c)
    w = int(window)
    q10 = np.full(m, np.nan, dtype=np.float64)
    q50 = np.full(m, np.nan, dtype=np.float64)
    q90 = np.full(m, np.nan, dtype=np.float64)
    if m < w or w < 1:
        return q10, q50, q90
    for k in range(w - 1, m):
        sl = slice(k - w + 1, k + 1)
        pts = np.concatenate([w1_l[sl], w1_c[sl], w1_h[sl]])
        fin = pts[np.isfinite(pts)]
        if len(fin) >= 3:
            v10, v50, v90 = np.percentile(fin, [10.0, 50.0, 90.0])
            q10[k] = float(v10)
            q50[k] = float(v50)
            q90[k] = float(v90)
    return q10, q50, q90


def _align_htf_strict_backward(
    exec_bars: pd.DataFrame,
    htf_df: pd.DataFrame,
    allow_exact: bool,
) -> pd.DataFrame:
    """Backward `merge_asof` aligning completed W1 bars onto D1/H12 (`0` lookahead)."""
    if htf_df.empty or exec_bars.empty:
        return pd.DataFrame(index=exec_bars.index, columns=htf_df.columns, dtype=np.float64)
    if allow_exact:
        return align_htf_to_ltf(exec_bars[["close"]], htf_df).drop(columns=["close"], errors="ignore")
    ltf_s = exec_bars[["close"]].sort_index()
    htf_s = htf_df.sort_index()
    ltf_s.index = ltf_s.index.as_unit("ms")
    htf_s.index = htf_s.index.as_unit("ms")
    merged = pd.merge_asof(
        ltf_s,
        htf_s,
        left_index=True,
        right_index=True,
        direction="backward",
        allow_exact_matches=False,
    )
    return merged.drop(columns=["close"], errors="ignore")


def precompute_dws_indicators(ctx: Dict[str, Any]) -> Dict[str, Any]:
    """Precomputes all strictly causal D1/H12 & completed-W1 indicator arrays."""
    o = ctx["o"]
    h = ctx["h"]
    l = ctx["l"]
    c = ctx["c"]
    ps = float(ctx["ps"])
    n = int(ctx["n"])
    tf = int(ctx["tf"])
    bars = ctx["bars"]
    w1_bars = ctx.get("w1_bars")

    a14 = atr(h, l, c, 14)
    a14_p = np.maximum(a14 / ps, 5.0)
    ibs = calc_ibs(h, l, c)
    pc = shift_past(c, 1)
    ph = shift_past(h, 1)
    pl = shift_past(l, 1)

    e5 = ema(c, 5)
    e10 = ema(c, 10)
    e20 = ema(c, 20)
    e30 = ema(c, 30)
    e40 = ema(c, 40)

    adx14 = adx(h, l, c, 14)
    chop14 = choppiness_index(h, l, c, 14)
    er14 = efficiency_ratio(c, 14)

    bb_m16, bb_u16, bb_d16 = bollinger(c, 16, 2.0)
    bb_m24, bb_u24, bb_d24 = bollinger(c, 24, 2.0)
    z16 = zscore(c, 16)
    z24 = zscore(c, 24)

    kc_m13, kc_u13, kc_d13 = keltner(h, l, c, 20, 14, 1.3)
    kc_m18, kc_u18, kc_d18 = keltner(h, l, c, 20, 14, 1.8)

    r2 = rsi(c, 2)
    r3 = rsi(c, 3)
    r4 = rsi(c, 4)
    sk8, _ = stoch_rsi(c, rsi_p=8, stoch_p=8, smooth_k=3, smooth_d=3)

    ha_o, _, _, ha_c = heikin_ashi_causal(o, h, l, c)
    pha_o = shift_past(ha_o, 1)
    pha_c = shift_past(ha_c, 1)

    # Completed W1 structural indicators aligned strictly backward onto D1/H12
    nan_arr = np.full(n, np.nan, dtype=np.float64)
    w1_feats: Dict[str, np.ndarray] = {
        "w1_q10_4": nan_arr, "w1_q50_4": nan_arr, "w1_q90_4": nan_arr,
        "w1_q10_6": nan_arr, "w1_q50_6": nan_arr, "w1_q90_6": nan_arr,
        "w1_q10_8": nan_arr, "w1_q50_8": nan_arr, "w1_q90_8": nan_arr,
        "w1_e5": nan_arr, "w1_e8": nan_arr, "w1_a6": nan_arr, "w1_a10": nan_arr,
        "w1_prev_c": nan_arr, "w1_prev_e5": nan_arr, "w1_prev_e8": nan_arr,
    }
    if w1_bars is not None and not w1_bars.empty:
        wh = w1_bars["high"].to_numpy(np.float64)
        wl = w1_bars["low"].to_numpy(np.float64)
        wc = w1_bars["close"].to_numpy(np.float64)

        va_cols: Dict[str, np.ndarray] = {}
        for w_win in (4, 6, 8):
            q10, q50, q90 = _compute_w1_value_area(wl, wc, wh, w_win)
            va_cols[f"w1_q10_{w_win}"] = q10
            va_cols[f"w1_q50_{w_win}"] = q50
            va_cols[f"w1_q90_{w_win}"] = q90
        va_df = pd.DataFrame(va_cols, index=w1_bars.index)
        va_al = _align_htf_strict_backward(bars, va_df, allow_exact=False)
        for col in va_cols:
            w1_feats[col] = va_al[col].to_numpy(np.float64)

        we5 = ema(wc, 5)
        we8 = ema(wc, 8)
        wa6 = atr(wh, wl, wc, 6)
        wa10 = atr(wh, wl, wc, 10)

        w_struct_df = pd.DataFrame(
            {
                "w1_e5": we5,
                "w1_e8": we8,
                "w1_a6": wa6,
                "w1_a10": wa10,
            },
            index=w1_bars.index,
        )
        # Strict < T_exec_close for weekly baseline prior to Friday close, and <= T_exec_close for closed W1 trend
        w_strict = _align_htf_strict_backward(bars, w_struct_df, allow_exact=False)
        w_incl = _align_htf_strict_backward(bars, w_struct_df, allow_exact=True)
        w1_feats["w1_prev_e5"] = w_strict["w1_e5"].to_numpy(np.float64)
        w1_feats["w1_prev_e8"] = w_strict["w1_e8"].to_numpy(np.float64)
        w1_feats["w1_a6"] = w_strict["w1_a6"].to_numpy(np.float64)
        w1_feats["w1_a10"] = w_strict["w1_a10"].to_numpy(np.float64)
        w1_feats["w1_e5"] = w_incl["w1_e5"].to_numpy(np.float64)
        w1_feats["w1_e8"] = w_incl["w1_e8"].to_numpy(np.float64)
        w_c_df = pd.DataFrame({"w1_prev_c": wc}, index=w1_bars.index)
        w1_feats["w1_prev_c"] = _align_htf_strict_backward(bars, w_c_df, allow_exact=True)["w1_prev_c"].to_numpy(np.float64)

    return {
        "symbol": str(ctx["symbol"]).upper(),
        "tf": tf,
        "ps": ps,
        "n": n,
        "o": o,
        "h": h,
        "l": l,
        "c": c,
        "pc": pc,
        "ph": ph,
        "pl": pl,
        "bo": ctx["bo"],
        "bh": ctx["bh"],
        "bl": ctx["bl"],
        "bc": ctx["bc"],
        "ao": ctx["ao"],
        "ah": ctx["ah"],
        "al": ctx["al"],
        "ac": ctx["ac"],
        "sp": ctx["sp"],
        "cm": ctx["cm"],
        "o_hr": ctx["o_hr"],
        "c_hr": ctx["c_hr"],
        "c_dow": ctx["c_dow"],
        "fri_close": ctx["fri_close"],
        "week_end": ctx["week_end"],
        "atr14": a14,
        "atr14_pips": a14_p,
        "ibs": ibs,
        "e5": e5,
        "e10": e10,
        "e20": e20,
        "e30": e30,
        "e40": e40,
        "pe30_3": shift_past(e30, 3),
        "pe40_3": shift_past(e40, 3),
        "adx14": adx14,
        "chop14": chop14,
        "er14": er14,
        "bb_m16": bb_m16, "bb_u16": bb_u16, "bb_d16": bb_d16,
        "bb_m24": bb_m24, "bb_u24": bb_u24, "bb_d24": bb_d24,
        "z16": z16, "pz16": shift_past(z16, 1),
        "z24": z24, "pz24": shift_past(z24, 1),
        "kc_m13": kc_m13, "kc_u13": kc_u13, "kc_d13": kc_d13,
        "pkc_u13": shift_past(kc_u13, 1), "pkc_d13": shift_past(kc_d13, 1),
        "kc_m18": kc_m18, "kc_u18": kc_u18, "kc_d18": kc_d18,
        "pkc_u18": shift_past(kc_u18, 1), "pkc_d18": shift_past(kc_d18, 1),
        "r2": r2, "pr2": shift_past(r2, 1),
        "r3": r3, "pr3": shift_past(r3, 1),
        "r4": r4, "pr4": shift_past(r4, 1),
        "sk8": sk8,
        "ha_bull_rev": np.isfinite(ha_o) & np.isfinite(pha_o) & (ha_c > ha_o) & (pha_c <= pha_o),
        "ha_bear_rev": np.isfinite(ha_o) & np.isfinite(pha_o) & (ha_c < ha_o) & (pha_c >= pha_o),
        **w1_feats,
    }


# ==============================================================================
# 5. Six Strictly Causal Swing Families (DWS_01..DWS_06) & 2X Composites
# ==============================================================================
def build_dws_family_grid(fam: str, tf_min: int = 1440) -> List[Dict[str, Any]]:
    """Returns feasible swing parameter grid (`<= 40 D1` bars / `<= 10 W1` bars)."""
    f = str(fam).strip().upper()
    mh_scale = 2 if int(tf_min) == 720 else 1

    if f == "DWS_01":
        base = cartesian_grid(
            bb_p=(16, 24),
            z_th=(1.35, 1.75),
            adx_max=(26.0, 34.0),
            chop_min=(42.0, 50.0),
            dir_mode=("both", "long_only", "short_only"),
            ex=(
                ("ind_exit", 1.6, 3.2, 8 * mh_scale),
                ("be_ratchet", 1.7, 3.6, 10 * mh_scale),
                ("tp_time", 1.6, 2.8, 6 * mh_scale),
            ),
        )
    elif f == "DWS_02":
        base = cartesian_grid(
            w1_win=(4, 6, 8),
            sweep_k=(0.05, 0.25),
            use_chop=(False, True),
            dir_mode=("both", "long_only", "short_only"),
            ex=(
                ("ind_exit", 1.6, 3.4, 9 * mh_scale),
                ("be_ratchet", 1.7, 3.8, 12 * mh_scale),
                ("tp_stale", 1.6, 3.2, 8 * mh_scale),
            ),
        )
    elif f == "DWS_03":
        base = cartesian_grid(
            mode=("rsi_turn", "stoch_rsi"),
            rsi_p=(2, 3, 4),
            ema_tr=(30, 40),
            r_th=(18.0, 28.0),
            dir_mode=("both", "long_only", "short_only"),
            ex=(
                ("ind_exit", 1.5, 3.2, 7 * mh_scale),
                ("be_ratchet", 1.6, 3.6, 10 * mh_scale),
                ("tp_time", 1.6, 2.8, 6 * mh_scale),
            ),
        )
    elif f == "DWS_04":
        base = cartesian_grid(
            w1_ema=(5, 8),
            st_th=(0.65, 1.05),
            conf_mode=("ha_flip", "candle_turn"),
            dir_mode=("both", "long_only", "short_only"),
            ex=(
                ("ind_exit", 1.7, 3.6, 10 * mh_scale),
                ("be_ratchet", 1.8, 4.0, 12 * mh_scale),
                ("tp_stale", 1.7, 3.4, 9 * mh_scale),
            ),
        )
    elif f == "DWS_05":
        base = cartesian_grid(
            kc_key=("13", "18"),
            regime=("dual", "mr_only", "tr_only"),
            er_th=(0.26, 0.34),
            dir_mode=("both", "long_only", "short_only"),
            ex=(
                ("be_ratchet", 1.6, 3.6, 10 * mh_scale),
                ("chandelier_22", 1.7, 4.2, 12 * mh_scale),
                ("ind_exit", 1.6, 3.2, 8 * mh_scale),
            ),
        )
    elif f == "DWS_06":
        base = cartesian_grid(
            pb_mode=("ema20_pb", "rsi4_pb"),
            w1_ema=(5, 8),
            dir_mode=("long_only", "short_only", "both"),
            ex=(
                ("chandelier_22", 1.8, 4.5, 12 * mh_scale),
                ("be_ratchet", 1.6, 3.8, 11 * mh_scale),
                ("ind_exit", 1.7, 4.0, 12 * mh_scale),
            ),
        )
    else:
        raise ValueError(f"Unknown DWS family: {f}")

    out: List[Dict[str, Any]] = []
    for raw in base:
        ex_mode, sl_m, tp_m, mh = raw.pop("ex")
        if ex_mode not in VALID_EXIT_MODES:
            raise AssertionError(f"Invalid exit_mode={ex_mode}")
        raw["exit_mode"] = ex_mode
        raw["sl_m"] = float(sl_m)
        raw["tp_m"] = float(tp_m)
        raw["max_hold"] = int(mh)
        raw["roll_flat"] = -1
        out.append(raw)
    return out


def compute_dws_raw_entries(
    family: str,
    ind: Dict[str, Any],
    params: Dict[str, Any],
    max_sp: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Computes strictly causal entry/exit boolean streams for `DWS_01..DWS_06`."""
    fam = str(family).strip().upper()
    n = int(ind["n"])
    if n == 0:
        return np.zeros(0, dtype=np.int8), np.zeros(0, dtype=np.uint8), np.zeros(0, dtype=np.uint8), 0

    o, h, l, c = ind["o"], ind["h"], ind["l"], ind["c"]
    pc, ph, pl = ind["pc"], ind["ph"], ind["pl"]
    sp, a14, ibs = ind["sp"], ind["atr14"], ind["ibs"]

    base_ok = (sp <= max_sp) & np.isfinite(a14) & (a14 > 0.0) & np.isfinite(pc)
    sig_l = np.zeros(n, dtype=bool)
    sig_s = np.zeros(n, dtype=bool)
    el = np.zeros(n, dtype=np.uint8)
    exs = np.zeros(n, dtype=np.uint8)

    if fam == "DWS_01":
        bb_p = int(params.get("bb_p", 16))
        z_th = float(params.get("z_th", 1.50))
        adx_max = float(params.get("adx_max", 32.0))
        chop_min = float(params.get("chop_min", 48.0))
        z = ind[f"z{bb_p}"]
        pz = ind[f"pz{bb_p}"]
        bb_mid = ind[f"bb_m{bb_p}"]
        bb_up = ind[f"bb_u{bb_p}"]
        bb_dn = ind[f"bb_d{bb_p}"]
        reg_ok = (
            base_ok
            & np.isfinite(pz)
            & np.isfinite(z)
            & np.isfinite(ind["adx14"])
            & np.isfinite(ind["chop14"])
            & (ind["adx14"] <= adx_max)
            & (ind["chop14"] >= chop_min)
        )
        sig_l = reg_ok & ((pz <= -z_th) | (pl <= bb_dn) | (l <= bb_dn)) & (z > pz) & (c > o) & (ibs >= 0.45)
        sig_s = reg_ok & ((pz >= z_th) | (ph >= bb_up) | (h >= bb_up)) & (z < pz) & (c < o) & (ibs <= 0.55)
        el = (np.isfinite(bb_mid) & (c >= bb_mid)).astype(np.uint8)
        exs = (np.isfinite(bb_mid) & (c <= bb_mid)).astype(np.uint8)

    elif fam == "DWS_02":
        w1_win = int(params.get("w1_win", 6))
        sweep_k = float(params.get("sweep_k", 0.15))
        use_chop = bool(params.get("use_chop", False))
        q10 = ind[f"w1_q10_{w1_win}"]
        q50 = ind[f"w1_q50_{w1_win}"]
        q90 = ind[f"w1_q90_{w1_win}"]
        ok = base_ok & np.isfinite(q10) & np.isfinite(q50) & np.isfinite(q90)
        if use_chop:
            ok &= np.isfinite(ind["chop14"]) & (ind["chop14"] >= 45.0)
        sig_l = ok & ((l <= q10 - sweep_k * a14) | (pl <= q10 - sweep_k * a14)) & (c >= q10) & (c > o) & (ibs >= 0.45)
        sig_s = ok & ((h >= q90 + sweep_k * a14) | (ph >= q90 + sweep_k * a14)) & (c <= q90) & (c < o) & (ibs <= 0.55)
        el = (np.isfinite(q50) & (c >= q50)).astype(np.uint8)
        exs = (np.isfinite(q50) & (c <= q50)).astype(np.uint8)

    elif fam == "DWS_03":
        mode = str(params.get("mode", "rsi_turn"))
        rsi_p = int(params.get("rsi_p", 3))
        ema_tr = int(params.get("ema_tr", 30))
        r_th = float(params.get("r_th", 22.0))
        r_fast = ind[f"r{rsi_p}"]
        pr_fast = ind[f"pr{rsi_p}"]
        e_tr = ind[f"e{ema_tr}"]
        pe_tr = ind[f"pe{ema_tr}_3"]
        ok = base_ok & np.isfinite(e_tr) & np.isfinite(pe_tr) & np.isfinite(pr_fast)
        bull_tr = (e_tr > pe_tr) & (c >= e_tr - 0.6 * a14)
        bear_tr = (e_tr < pe_tr) & (c <= e_tr + 0.6 * a14)
        if mode == "stoch_rsi":
            sk = ind["sk8"]
            ok &= np.isfinite(sk)
            sig_l = ok & bull_tr & (sk <= r_th + 10.0) & (r_fast > pr_fast) & (c >= o)
            sig_s = ok & bear_tr & (sk >= 90.0 - r_th) & (r_fast < pr_fast) & (c <= o)
        else:
            sig_l = ok & bull_tr & (pr_fast <= r_th) & (r_fast > pr_fast) & (c > o)
            sig_s = ok & bear_tr & (pr_fast >= 100.0 - r_th) & (r_fast < pr_fast) & (c < o)
        el = (np.isfinite(ind["e5"]) & ((c >= ind["e5"]) | (r_fast >= 72.0))).astype(np.uint8)
        exs = (np.isfinite(ind["e5"]) & ((c <= ind["e5"]) | (r_fast <= 28.0))).astype(np.uint8)

    elif fam == "DWS_04":
        w1_ema_p = int(params.get("w1_ema", 5))
        w1_atr_k = "w1_a6" if w1_ema_p == 5 else "w1_a10"
        st_th = float(params.get("st_th", 0.85))
        conf_mode = str(params.get("conf_mode", "ha_flip"))
        we = ind[f"w1_prev_e{w1_ema_p}"]
        wa = ind[w1_atr_k]
        ok = base_ok & np.isfinite(we) & np.isfinite(wa) & (wa > 0.0)
        st_l = (np.minimum(l, pl) - we) / np.maximum(wa, 1e-9)
        st_h = (np.maximum(h, ph) - we) / np.maximum(wa, 1e-9)
        if conf_mode == "ha_flip":
            conf_l = ind["ha_bull_rev"] & (c >= o)
            conf_s = ind["ha_bear_rev"] & (c <= o)
        else:
            conf_l = (c > o) & (c > pc) & (ibs >= 0.50)
            conf_s = (c < o) & (c < pc) & (ibs <= 0.50)
        sig_l = ok & (st_l <= -st_th) & conf_l
        sig_s = ok & (st_h >= st_th) & conf_s
        el = (np.isfinite(we) & (c >= we)).astype(np.uint8)
        exs = (np.isfinite(we) & (c <= we)).astype(np.uint8)

    elif fam == "DWS_05":
        kc_key = str(params.get("kc_key", "13"))
        regime = str(params.get("regime", "dual"))
        er_th = float(params.get("er_th", 0.30))
        kc_mid = ind[f"kc_m{kc_key}"]
        kc_up = ind[f"kc_u{kc_key}"]
        kc_dn = ind[f"kc_d{kc_key}"]
        pkc_up = ind[f"pkc_u{kc_key}"]
        pkc_dn = ind[f"pkc_d{kc_key}"]
        er14 = ind["er14"]
        chop14 = ind["chop14"]
        ok = base_ok & np.isfinite(kc_up) & np.isfinite(pkc_up) & np.isfinite(er14) & np.isfinite(chop14)

        mr_ok = ok & ((er14 <= er_th) | (chop14 >= 48.0))
        tr_ok = ok & (er14 >= er_th + 0.08) & (chop14 <= 44.0)
        mr_l = mr_ok & ((l <= kc_dn) | (pc <= pkc_dn)) & (c >= kc_dn) & (c > o) & (ibs >= 0.45)
        mr_s = mr_ok & ((h >= kc_up) | (pc >= pkc_up)) & (c <= kc_up) & (c < o) & (ibs <= 0.55)
        tr_l = tr_ok & (c > kc_up) & (pc <= pkc_up) & (c > o) & (ibs >= 0.55)
        tr_s = tr_ok & (c < kc_dn) & (pc >= pkc_dn) & (c < o) & (ibs <= 0.45)

        if regime == "mr_only":
            sig_l, sig_s = mr_l, mr_s
            el = (np.isfinite(kc_mid) & (c >= kc_mid)).astype(np.uint8)
            exs = (np.isfinite(kc_mid) & (c <= kc_mid)).astype(np.uint8)
        elif regime == "tr_only":
            sig_l, sig_s = tr_l, tr_s
            el = (np.isfinite(kc_mid) & (c < kc_mid)).astype(np.uint8)
            exs = (np.isfinite(kc_mid) & (c > kc_mid)).astype(np.uint8)
        else:
            sig_l = mr_l | tr_l
            sig_s = mr_s | tr_s
            el = (np.isfinite(ind["e10"]) & (c < ind["e10"]) & (c < o)).astype(np.uint8)
            exs = (np.isfinite(ind["e10"]) & (c > ind["e10"]) & (c > o)).astype(np.uint8)

    elif fam == "DWS_06":
        pb_mode = str(params.get("pb_mode", "ema20_pb"))
        w1_ema_p = int(params.get("w1_ema", 5))
        we = ind[f"w1_e{w1_ema_p}"]
        w_prev_c = ind["w1_prev_c"]
        e20, e40 = ind["e20"], ind["e40"]
        ok = base_ok & np.isfinite(we) & np.isfinite(w_prev_c) & np.isfinite(e20) & np.isfinite(e40)
        w1_bull = (w_prev_c > we) & (e20 > e40)
        w1_bear = (w_prev_c < we) & (e20 < e40)
        if pb_mode == "rsi4_pb":
            r4, pr4 = ind["r4"], ind["pr4"]
            ok &= np.isfinite(pr4)
            sig_l = ok & w1_bull & (pr4 <= 42.0) & (r4 > pr4) & (c > o)
            sig_s = ok & w1_bear & (pr4 >= 58.0) & (r4 < pr4) & (c < o)
        else:
            sig_l = ok & w1_bull & (l <= e20 + 0.30 * a14) & (c > e20) & (c > o) & (ibs >= 0.45)
            sig_s = ok & w1_bear & (h >= e20 - 0.30 * a14) & (c < e20) & (c < o) & (ibs <= 0.55)
        el = (np.isfinite(e40) & (c < e40)).astype(np.uint8)
        exs = (np.isfinite(e40) & (c > e40)).astype(np.uint8)

    else:
        raise ValueError(f"Unknown DWS family: {fam}")

    d_mode = str(params.get("dir_mode", "both")).strip().lower()
    if d_mode == "long_only":
        sig_s = np.zeros(n, dtype=bool)
    elif d_mode == "short_only":
        sig_l = np.zeros(n, dtype=bool)

    es = np.zeros(n, dtype=np.int8)
    es[sig_l & ~sig_s] = 1
    es[sig_s & ~sig_l] = -1
    return es, el, exs, int(np.count_nonzero(es))


def _pad_last_bar_for_exit_kernel(
    es: np.ndarray,
    el: np.ndarray,
    exs: np.ndarray,
    sl_a: np.ndarray,
    tp_a: np.ndarray,
    ind: Dict[str, Any],
) -> Tuple[Any, ...]:
    """Appends 1 synthetic trailing bar ONLY for `allow_last_entry=True` tick mode."""
    z1_i = np.zeros(1, dtype=np.int8)
    z1_u = np.zeros(1, dtype=np.uint8)
    last_c = float(ind["c"][-1])
    last_sp = float(ind["sp"][-1]) * float(ind["ps"])
    return (
        np.concatenate([es, z1_i]),
        np.concatenate([el, z1_u]),
        np.concatenate([exs, z1_u]),
        np.concatenate([sl_a, np.array([float(sl_a[-1])], dtype=np.float64)]),
        np.concatenate([tp_a, np.array([float(tp_a[-1])], dtype=np.float64)]),
        np.concatenate([ind["fri_close"], z1_u]),
        np.concatenate([ind["week_end"], z1_u]),
        np.concatenate([ind["c_hr"], np.array([int(ind["c_hr"][-1])], dtype=np.int8)]),
        np.concatenate([ind["bo"], np.array([last_c - 0.5 * last_sp], dtype=np.float64)]),
        np.concatenate([ind["bh"], np.array([last_c - 0.5 * last_sp], dtype=np.float64)]),
        np.concatenate([ind["bl"], np.array([last_c - 0.5 * last_sp], dtype=np.float64)]),
        np.concatenate([ind["bc"], np.array([last_c - 0.5 * last_sp], dtype=np.float64)]),
        np.concatenate([ind["ao"], np.array([last_c + 0.5 * last_sp], dtype=np.float64)]),
        np.concatenate([ind["ah"], np.array([last_c + 0.5 * last_sp], dtype=np.float64)]),
        np.concatenate([ind["al"], np.array([last_c + 0.5 * last_sp], dtype=np.float64)]),
        np.concatenate([ind["ac"], np.array([last_c + 0.5 * last_sp], dtype=np.float64)]),
        np.concatenate([ind["atr14"], np.array([float(ind["atr14"][-1])], dtype=np.float64)]),
    )


def compute_dws_signals(
    family: str,
    ind: Dict[str, Any],
    params: Dict[str, Any],
    max_sp: float,
    allow_last_entry: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Builds complete causal DWS signal array with `rollover_flat=-1` & `[25, 600]` SL."""
    es, el, exs, cnt = compute_dws_raw_entries(family, ind, params, max_sp)
    n = int(ind["n"])
    if n == 0:
        return np.zeros(0, dtype=np.int8), np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64), 0

    ex_mode = str(params.get("exit_mode", "tp_time"))
    if ex_mode not in VALID_EXIT_MODES:
        raise ValueError(f"Unsupported DWS exit_mode={ex_mode!r}")
    el_use, ex_use, stale, ratchet, trail_m, be_trig = _exit_flags_from_mode(ex_mode, el, exs, n)

    sym = str(ind.get("symbol", "")).strip().upper()
    comm_p, slip_p = get_friction_pips(sym) if sym else (0.40, 0.20)
    atr_safe = np.nan_to_num(ind["atr14_pips"], nan=80.0)
    sl_a = np.clip(atr_safe * float(params.get("sl_m", 1.6)), SL_MIN_PIPS, SL_MAX_PIPS)
    tp_a = np.clip(atr_safe * float(params.get("tp_m", 3.4)), TP_MIN_PIPS, TP_MAX_PIPS)
    max_hold = max(2, int(params.get("max_hold", 10)))

    if allow_last_entry:
        (
            es_p, el_p, ex_p, sl_p, tp_p, fc_p, we_p, chr_p,
            bo_p, bh_p, bl_p, bc_p, ao_p, ah_p, al_p, ac_p, atr_p,
        ) = _pad_last_bar_for_exit_kernel(es, el_use, ex_use, sl_a, tp_a, ind)
        sigs_p = build_dynamic_exit_signals_v3(
            es_p, el_p, ex_p, sl_p, tp_p, max_hold,
            fc_p, we_p, chr_p,
            bo_p, bh_p, bl_p, bc_p,
            ao_p, ah_p, al_p, ac_p,
            atr_p, float(ind["ps"]), float(comm_p), float(slip_p),
            stale, ratchet, -1, trail_m, be_trig,
            int(params.get("loss_cd", 0)),
            float(params.get("adv_cut", 0.0)),
            int(params.get("prog_lock", 0)),
        )
        return sigs_p[:-1], sl_a, tp_a, cnt

    sigs = build_dynamic_exit_signals_v3(
        es, el_use, ex_use, sl_a, tp_a, max_hold,
        ind["fri_close"], ind["week_end"], ind["c_hr"],
        ind["bo"], ind["bh"], ind["bl"], ind["bc"],
        ind["ao"], ind["ah"], ind["al"], ind["ac"],
        ind["atr14"], float(ind["ps"]), float(comm_p), float(slip_p),
        stale, ratchet, -1, trail_m, be_trig,
        int(params.get("loss_cd", 0)),
        float(params.get("adv_cut", 0.0)),
        int(params.get("prog_lock", 0)),
    )
    return sigs, sl_a, tp_a, cnt


def build_dws_exec_component_arrays(
    exec_ctx: Dict[str, Any],
    comp_spec: Dict[str, Any],
    max_sp: float,
    tf_map: Dict[int, Tuple[Dict[str, Any], Dict[str, Any]]],
) -> Dict[str, Any]:
    """Maps a `720m` or `1440m` swing component causally onto `exec_ctx` (`720m` or `1440m`)."""
    exec_tf = int(exec_ctx["tf"])
    comp_tf = int(comp_spec["tf"])
    fam = str(comp_spec["family"]).upper()
    params = dict(comp_spec["params"])
    ps = float(exec_ctx["ps"])
    n_exec = int(exec_ctx["n"])

    ctx_k, ind_k = tf_map[comp_tf]
    es_k, el_k, exs_k, _ = compute_dws_raw_entries(fam, ind_k, params, max_sp)
    el_use, ex_use, stale, ratchet, trail_m, be_trig = _exit_flags_from_mode(
        str(params.get("exit_mode", "tp_time")), el_k, exs_k, int(ctx_k["n"])
    )
    atr_safe_p = np.nan_to_num(ind_k["atr14_pips"], nan=80.0)
    sl_k = np.clip(atr_safe_p * float(params.get("sl_m", 1.6)), SL_MIN_PIPS, SL_MAX_PIPS)
    tp_k = np.clip(atr_safe_p * float(params.get("tp_m", 3.4)), TP_MIN_PIPS, TP_MAX_PIPS)
    atr_px_k = np.nan_to_num(ind_k["atr14"], nan=80.0 * ps)

    if comp_tf == exec_tf:
        es_e, el_e, exs_e, sl_e, tp_e, atr_e = es_k, el_use, ex_use, sl_k, tp_k, atr_px_k
    else:
        es_e = np.zeros(n_exec, dtype=np.int8)
        el_e = np.zeros(n_exec, dtype=np.uint8)
        exs_e = np.zeros(n_exec, dtype=np.uint8)
        sl_e = np.full(n_exec, 80.0, dtype=np.float64)
        tp_e = np.full(n_exec, 160.0, dtype=np.float64)
        atr_e = np.zeros(n_exec, dtype=np.float64)
        bms_exec = exec_ctx["cm"]
        bms_k = ctx_k["cm"]
        if n_exec > 0 and len(bms_k) > 0:
            pos = np.searchsorted(bms_exec, bms_k)
            valid_m = (pos < n_exec) & (bms_exec[np.minimum(pos, n_exec - 1)] == bms_k)
            idx_e = pos[valid_m]
            es_e[idx_e] = es_k[valid_m]
            el_e[idx_e] = el_use[valid_m]
            exs_e[idx_e] = ex_use[valid_m]
            sl_e[idx_e] = sl_k[valid_m]
            tp_e[idx_e] = tp_k[valid_m]
            atr_e[idx_e] = atr_px_k[valid_m]

    scale = max(1, comp_tf // exec_tf)
    return {
        "es": es_e,
        "el": el_e,
        "exs": exs_e,
        "sl": sl_e,
        "tp": tp_e,
        "atr": atr_e,
        "mh": int(max(2, int(params.get("max_hold", 10))) * scale),
        "stale": int(stale * scale),
        "ratchet": int(ratchet),
        "roll_flat": -1,
        "trail_m": float(trail_m),
        "be_trig": float(be_trig),
    }


def compute_dws_composite_signals(
    exec_ctx: Dict[str, Any],
    comp_specs: Sequence[Dict[str, Any]],
    max_sp: float,
    tf_map: Optional[Dict[int, Tuple[Dict[str, Any], Dict[str, Any]]]] = None,
    precomp_list: Optional[List[Dict[str, Any]]] = None,
    enable_trail: bool = False,
    allow_last_entry: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Merges `2X` swing components on `720m` or `1440m` execution with `rollover_flat=-1`."""
    n = int(exec_ctx["n"])
    if n == 0:
        return np.zeros(0, dtype=np.int8), np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)

    if precomp_list is None:
        assert tf_map is not None
        precomp_list = [build_dws_exec_component_arrays(exec_ctx, sp, max_sp, tf_map) for sp in comp_specs]

    es_mat = np.vstack([p["es"] for p in precomp_list]).astype(np.int8)
    el_mat = np.vstack([p["el"] for p in precomp_list]).astype(np.uint8)
    exs_mat = np.vstack([p["exs"] for p in precomp_list]).astype(np.uint8)
    sl_mat = np.vstack([p["sl"] for p in precomp_list]).astype(np.float64)
    tp_mat = np.vstack([p["tp"] for p in precomp_list]).astype(np.float64)
    atr_mat = np.vstack([p["atr"] for p in precomp_list]).astype(np.float64)
    mh_arr = np.asarray([p["mh"] for p in precomp_list], dtype=np.int32)
    stale_arr = np.asarray([p["stale"] for p in precomp_list], dtype=np.int32)
    ratch_arr = np.asarray([p["ratchet"] for p in precomp_list], dtype=np.int8)
    roll_arr = np.full(len(precomp_list), -1, dtype=np.int8)
    if enable_trail:
        trail_arr = np.asarray([max(float(p["trail_m"]), 1.8) for p in precomp_list], dtype=np.float64)
    else:
        trail_arr = np.zeros(len(precomp_list), dtype=np.float64)
    be_arr = np.asarray([p["be_trig"] for p in precomp_list], dtype=np.float64)
    adv_arr = np.zeros(len(precomp_list), dtype=np.float64)
    prog_arr = np.zeros(len(precomp_list), dtype=np.int8)

    ps = float(exec_ctx["ps"])
    sym = str(exec_ctx.get("symbol", "")).strip().upper()
    comm_p, slip_p = get_friction_pips(sym) if sym else (0.40, 0.20)

    if allow_last_entry:
        k_cnt = es_mat.shape[0]
        z_col_i = np.zeros((k_cnt, 1), dtype=np.int8)
        z_col_u = np.zeros((k_cnt, 1), dtype=np.uint8)
        z1_u = np.zeros(1, dtype=np.uint8)
        last_c = float(exec_ctx["c"][-1])
        last_sp = float(exec_ctx["sp"][-1]) * ps
        sigs_p, sl_p, tp_p = _merge_composite_m15_kernel_v2(
            np.hstack([es_mat, z_col_i]),
            np.hstack([el_mat, z_col_u]),
            np.hstack([exs_mat, z_col_u]),
            np.hstack([sl_mat, sl_mat[:, -1:]]),
            np.hstack([tp_mat, tp_mat[:, -1:]]),
            np.hstack([atr_mat, atr_mat[:, -1:]]),
            mh_arr,
            stale_arr,
            ratch_arr,
            roll_arr,
            trail_arr,
            be_arr,
            adv_arr,
            prog_arr,
            np.concatenate([exec_ctx["fri_close"], z1_u]),
            np.concatenate([exec_ctx["week_end"], z1_u]),
            np.concatenate([exec_ctx["c_hr"], np.array([int(exec_ctx["c_hr"][-1])], dtype=np.int8)]),
            np.concatenate([exec_ctx["c_dow"], np.array([int(exec_ctx["c_dow"][-1])], dtype=np.int8)]),
            np.concatenate([exec_ctx["bo"], np.array([last_c - 0.5 * last_sp], dtype=np.float64)]),
            np.concatenate([exec_ctx["bh"], np.array([last_c - 0.5 * last_sp], dtype=np.float64)]),
            np.concatenate([exec_ctx["bl"], np.array([last_c - 0.5 * last_sp], dtype=np.float64)]),
            np.concatenate([exec_ctx["bc"], np.array([last_c - 0.5 * last_sp], dtype=np.float64)]),
            np.concatenate([exec_ctx["ao"], np.array([last_c + 0.5 * last_sp], dtype=np.float64)]),
            np.concatenate([exec_ctx["ah"], np.array([last_c + 0.5 * last_sp], dtype=np.float64)]),
            np.concatenate([exec_ctx["al"], np.array([last_c + 0.5 * last_sp], dtype=np.float64)]),
            np.concatenate([exec_ctx["ac"], np.array([last_c + 0.5 * last_sp], dtype=np.float64)]),
            ps,
            float(comm_p),
            float(slip_p),
            0,
            0.0,
            0,
            0,
        )
        return sigs_p[:-1], sl_p[:-1], tp_p[:-1]

    return _merge_composite_m15_kernel_v2(
        es_mat,
        el_mat,
        exs_mat,
        sl_mat,
        tp_mat,
        atr_mat,
        mh_arr,
        stale_arr,
        ratch_arr,
        roll_arr,
        trail_arr,
        be_arr,
        adv_arr,
        prog_arr,
        exec_ctx["fri_close"],
        exec_ctx["week_end"],
        exec_ctx["c_hr"],
        exec_ctx["c_dow"],
        exec_ctx["bo"],
        exec_ctx["bh"],
        exec_ctx["bl"],
        exec_ctx["bc"],
        exec_ctx["ao"],
        exec_ctx["ah"],
        exec_ctx["al"],
        exec_ctx["ac"],
        ps,
        float(comm_p),
        float(slip_p),
        0,
        0.0,
        0,
        0,
    )


# ==============================================================================
# 6. Standalone Renderer & Gate-0 375-Day Smoke Tester
# ==============================================================================
def render_dws_strategy(cand: Dict[str, Any]) -> str:
    """Renders standalone or 2X-composite `.py` strategy module with `Strategy` alias."""
    symbol = validate_target_symbol(cand["symbol"])
    cid = str(cand["candidate_id"])
    max_sp = float(cand.get("max_spread", DEFAULT_SPREAD_LIMITS.get(symbol, 3.5)))
    t_risk = float(cand.get("target_risk_usd", DEFAULT_TARGET_RISK_USD))
    min_lot = float(cand.get("min_lot", MIN_LOT))
    max_lot = float(cand.get("max_lot", MAX_LOT))
    is_comp = str(cand.get("family", "")).upper() == "DWS_COMP"

    if is_comp:
        specs = [
            {"family": str(c["family"]).upper(), "tf": int(c["tf"]), "params": dict(c["params"])}
            for c in cand["components"]
        ]
        tf_val = int(cand.get("tf", 720 if any(int(c["tf"]) == 720 for c in specs) else 1440))
        enable_trail = bool(cand.get("enable_trail", False))
        payload_def = (
            f"COMPONENTS: List[Dict[str, Any]] = {specs!r}\n"
            f"ENABLE_TRAIL = {enable_trail!r}"
        )
        sig_block = """        tf_map: Dict[int, Tuple[Dict[str, Any], Dict[str, Any]]] = {}
        for comp in COMPONENTS:
            c_tf = int(comp["tf"])
            if c_tf not in tf_map:
                c_ctx = ctx if c_tf == self.tf_min else build_dws_ctx_from_m15(
                    m15_bars, self.symbol, c_tf, ps, last_tick_ts=last_tick_ts
                )
                if c_ctx is None:
                    return sigs, sl_arr, tp_arr
                tf_map[c_tf] = (c_ctx, precompute_dws_indicators(c_ctx))
        bar_sigs, bar_sl, bar_tp = compute_dws_composite_signals(
            ctx, COMPONENTS, self.max_spread, tf_map=tf_map,
            enable_trail=ENABLE_TRAIL, allow_last_entry=True
        )"""
    else:
        fam = str(cand["family"]).upper()
        tf_val = int(cand["tf"])
        params = dict(cand["params"])
        payload_def = f"FAMILY = {fam!r}\nPARAMS: Dict[str, Any] = {params!r}"
        sig_block = """        ind = precompute_dws_indicators(ctx)
        bar_sigs, bar_sl, bar_tp, _ = compute_dws_signals(
            FAMILY, ind, PARAMS, self.max_spread, allow_last_entry=True
        )"""

    return f'''#!/usr/bin/env python3
"""Standalone Causal NY-Close Daily/Weekly Swing Strategy: {cid} ({symbol})"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from tick_engine.core.causal_bars import build_causal_time_bars
from tick_engine.core.config import PIP_SIZES, PIP_VALUES_USD
from ta_edge_sop.four_frontiers.daily_weekly_swing_fx_miner import (
    build_dws_ctx_from_m15,
    compute_dws_composite_signals,
    compute_dws_signals,
    precompute_dws_indicators,
)

{payload_def}


class DwsSwingStrategy:
    name = {cid!r}
    tf_min = {tf_val}
    max_spread = {max_sp}
    sizing_mode = "atr_norm"
    target_risk_usd = {t_risk}
    min_lot = {min_lot}
    max_lot = {max_lot}
    rollover_flat = -1

    def __init__(self, symbol: str = "{symbol}", asset: Optional[str] = None, pip_size: Optional[float] = None, **kwargs):
        self.symbol = (asset or symbol or "{symbol}").upper()
        self.pip_size = float(pip_size if pip_size is not None else PIP_SIZES.get(self.symbol, 0.0001))

    def compute_lots(self, sl_pips: float) -> float:
        pv = float(PIP_VALUES_USD.get(self.symbol, 10.0))
        return float(np.round(np.clip(self.target_risk_usd / (max(float(sl_pips), 25.0) * pv), self.min_lot, self.max_lot), 2))

    def generate_signals(self, ticks: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        n_ticks = len(ticks)
        sigs = np.zeros(n_ticks, dtype=np.int8)
        sl_arr = np.zeros(n_ticks, dtype=np.float64)
        tp_arr = np.zeros(n_ticks, dtype=np.float64)
        if n_ticks == 0:
            return sigs, sl_arr, tp_arr
        ps = self.pip_size
        last_tick_ts = int(ticks["timestamp"][-1])
        m15_bars = build_causal_time_bars(ticks, timeframe_min=15, pip_size=ps)
        if m15_bars.empty:
            return sigs, sl_arr, tp_arr
        ctx = build_dws_ctx_from_m15(m15_bars, self.symbol, self.tf_min, ps, last_tick_ts=last_tick_ts)
        if ctx is None or int(ctx["n"]) < 12:
            return sigs, sl_arr, tp_arr
        bms = ctx["cm"]
{sig_block}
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


Strategy = DwsSwingStrategy
'''


def make_synthetic_swing_ticks(symbol: str = "EURGBP", n_ticks: int = 18000) -> np.ndarray:
    """
    Generates a deterministic 375-day synthetic tick stream (`18,000` ticks at
    30-min spacing) with multi-day oscillations, regime shifts, and trend reversals.
    """
    sym = validate_target_symbol(symbol)
    ps = float(PIP_SIZES[sym])
    ts0 = int(pd.Timestamp("2024-01-01T00:00:00Z").timestamp() * 1000)
    ticks = np.zeros(int(n_ticks), dtype=TICK_DTYPE)
    ticks["timestamp"] = ts0 + np.arange(int(n_ticks), dtype=np.int64) * 1_800_000  # 30-min spacing

    base_map = {
        "EURGBP": 0.855,
        "EURCHF": 0.960,
        "AUDNZD": 1.085,
        "GBPNZD": 2.080,
        "NZDCHF": 0.540,
    }
    base = float(base_map.get(sym, 1.0))
    amp = 0.032 * base
    x = np.linspace(0.0, 1.0, int(n_ticks), dtype=np.float64)
    rng = np.random.default_rng(2026)

    # Piecewise macro drift (up -> flat chop -> down -> recovery) + multi-day swings + daily candle overlap
    drift = np.where(
        x < 0.30,
        0.045 * base * (x / 0.30),
        np.where(
            x < 0.55,
            0.045 * base,
            np.where(
                x < 0.82,
                0.045 * base - 0.065 * base * ((x - 0.55) / 0.27),
                -0.020 * base + 0.030 * base * ((x - 0.82) / 0.18),
            ),
        ),
    )
    chop_env = np.where((x >= 0.30) & (x < 0.55), 1.35, 0.85)
    micro = np.where((x >= 0.30) & (x < 0.55), 0.30, 0.12) * amp * np.sin(2.0 * np.pi * x * 311.0)
    jitter = (
        np.where((x >= 0.30) & (x < 0.55), 1.5, 0.8)
        * rng.normal(0.0, 0.0014 * base, int(n_ticks))
    )
    wave = (
        chop_env * amp * np.sin(2.0 * np.pi * x * 16.0)
        + 0.45 * amp * np.cos(2.0 * np.pi * x * 39.0)
        + 0.28 * amp * (np.sin(2.0 * np.pi * x * 91.0) ** 3)
        + micro
        + jitter
    )
    mid = base + drift + wave
    half_sp = 0.5 * 1.0 * ps
    ticks["bid"] = mid - half_sp
    ticks["ask"] = mid + half_sp
    return ticks


def smoke_test_swing_strategy(code_str: str, sym: str = "EURGBP") -> Dict[str, Any]:
    """
    Gate-0 375-day (`18,000` ticks @ 30-min) smoke test:
      - Compiles rendered strategy in memory & asserts `Strategy` alias.
      - Asserts `emitted_signals > 0`.
      - Checks prefix-truncation causality (`ticks[:idx+1]`) on up to `5` signals (`0` violations).
    """
    sym_u = validate_target_symbol(sym)
    ns: Dict[str, Any] = {"__name__": "dws_smoke_mod", "__file__": str(ROOT_DIR / "v5.2" / "dws_smoke.py")}
    exec(compile(code_str, "<dws_smoke>", "exec"), ns)
    strat_cls = ns.get("Strategy")
    if strat_cls is None:
        raise ValueError("Rendered strategy missing `Strategy` alias")

    ps = float(PIP_SIZES[sym_u])
    ticks = make_synthetic_swing_ticks(sym_u, n_ticks=18000)
    inst = strat_cls(symbol=sym_u, asset=sym_u, pip_size=ps)
    sigs, sl_a, tp_a = inst.generate_signals(ticks)
    nz = np.where(sigs != 0)[0]
    emitted = int(len(nz))
    if emitted <= 0:
        return {
            "ok": False,
            "emitted_signals": 0,
            "tested_signals": 0,
            "violations": 1,
            "reason": "zero_emitted_signals",
        }

    # Select up to 5 signals covering entries and exits cleanly
    entries = [int(i) for i in nz if sigs[i] in (1, -1)]
    exits = [int(i) for i in nz if sigs[i] == 2]
    sample_idx: List[int] = []
    for lst in (entries[:3], exits[:2], entries[3:5]):
        for idx in lst:
            if idx not in sample_idx:
                sample_idx.append(idx)
            if len(sample_idx) >= 5:
                break
        if len(sample_idx) >= 5:
            break
    if not sample_idx:
        sample_idx = [int(i) for i in nz[:5]]

    violations = 0
    tested = 0
    for idx in sample_idx[:5]:
        tested += 1
        inst_p = strat_cls(symbol=sym_u, asset=sym_u, pip_size=ps)
        tr_sigs, tr_sl, tr_tp = inst_p.generate_signals(ticks[: idx + 1].copy())
        if int(tr_sigs[idx]) != int(sigs[idx]):
            violations += 1
        elif int(np.count_nonzero(tr_sigs != sigs[: idx + 1])) > 0:
            violations += 1
        elif abs(float(tr_sl[idx]) - float(sl_a[idx])) > 1e-9:
            violations += 1
        elif abs(float(tr_tp[idx]) - float(tp_a[idx])) > 1e-9:
            violations += 1

    return {
        "ok": (emitted > 0) and (violations == 0),
        "emitted_signals": emitted,
        "tested_signals": tested,
        "violations": violations,
    }


# ==============================================================================
# 7. Discovery Screening, Dual Holdout Grading & Symbol Pipeline
# ==============================================================================
def _count_pos_halves(ev: Dict[str, Any]) -> int:
    return sum(
        1
        for sk in ("sub1", "sub2", "sub3", "sub4")
        if float(ev.get(sk, {}).get("net", 0.0)) > 0.0 and float(ev.get(sk, {}).get("pf", 0.0)) >= 1.00
    )


def _grade_dws_discovery(ev: Dict[str, Any], dir_mode: str = "both") -> Tuple[str, float, int]:
    """
    Non-overfit swing Discovery screening:
      - Both `seg_a` & `seg_b` positive (`net > 0`)
      - `1.3x` spread stress positive in BOTH eras (`stress_15_19 > 0` & `stress_21_26 > 0`)
      - At least `3/4` subwindows (`sub1..sub4`) with `pf >= 1.00`
      - `combined["t"] >= 1.4` and `combined["ex3"] > 0`
    """
    sa, sb = ev["seg_a"], ev["seg_b"]
    st_a, st_b, st_comb = ev["stress_15_19"], ev["stress_21_26"], ev["stress_13x"]
    comb = ev["combined"]
    pos_halves = _count_pos_halves(ev)
    sub_pfs = [float(ev[sk]["pf"]) for sk in ("sub1", "sub2", "sub3", "sub4")]
    comb_ann = float(ev["viability"].get("comb_ann_return_pct", 0.0))

    d_mode = str(dir_mode).strip().lower()
    min_era_tr = 10 if d_mode in ("long_only", "short_only") else 12
    min_era_pf = 1.10 if d_mode in ("long_only", "short_only") else 1.08

    ok = bool(
        float(sa["net"]) > 0.0
        and float(sb["net"]) > 0.0
        and float(st_a["net"]) > 0.0
        and float(st_b["net"]) > 0.0
        and float(st_comb["net"]) > 0.0
        and pos_halves >= 3
        and min(sub_pfs) >= 0.50
        and float(comb["t"]) >= 1.40
        and float(sa["t"]) >= 0.60
        and float(sb["t"]) >= 0.60
        and float(comb["ex3"]) > 0.0
        and int(sa["trades"]) >= min_era_tr
        and int(sb["trades"]) >= min_era_tr
        and min(float(sa["pf"]), float(sb["pf"])) >= min_era_pf
        and comb_ann >= 2.00
    )
    if not ok:
        return "REJECTED", 0.0, pos_halves

    sc = round(
        min(float(sa["calmar"]), float(sb["calmar"]))
        * min(float(sa["ann_return_pct"]), float(sb["ann_return_pct"]))
        * np.sqrt(max(float(comb["t"]), 1.0)),
        2,
    )
    tier = "SWING_DISC_ASYM" if d_mode in ("long_only", "short_only") else "SWING_DISC_STRICT"
    return tier, float(sc), pos_halves


def grade_swing_viability(
    era15: Dict[str, Any],
    era21: Dict[str, Any],
    stress15: Dict[str, Any],
    stress21: Dict[str, Any],
) -> Tuple[str, Dict[str, Any]]:
    """
    Diagnostic Swing Holdout viability grader (`SWING_VIABLE` vs `REJECTED`):
      `comb_ann >= 5.00%`, `min_era_ann >= 3.00%`, `worst_calmar >= 0.80`,
      `min_pf >= 1.15`, `min_tr >= 15`, `stress_both_pos == True`.
    """
    tot_yrs = max(float(era15["years"]) + float(era21["years"]), 0.1)
    comb_ann = round((float(era15["total_return_pct"]) + float(era21["total_return_pct"])) / tot_yrs, 2)
    min_era_ann = round(min(float(era15["ann_return_pct"]), float(era21["ann_return_pct"])), 2)
    worst_dd_pct = round(max(float(era15["max_dd_pct"]), float(era21["max_dd_pct"])), 2)
    worst_calmar = round(comb_ann / max(worst_dd_pct, 0.20), 2) if comb_ann > 0 else 0.0
    min_pf = round(min(float(era15["pf"]), float(era21["pf"])), 2)
    min_tr = int(min(int(era15["trades"]), int(era21["trades"])))
    stress_both_pos = bool(float(stress15["net"]) > 0.0 and float(stress21["net"]) > 0.0)

    fails: List[str] = []
    if comb_ann < 5.00:
        fails.append(f"comb_ann={comb_ann:.2f}%<5.00%")
    if min_era_ann < 3.00:
        fails.append(f"min_era_ann={min_era_ann:.2f}%<3.00%")
    if worst_calmar < 0.80:
        fails.append(f"worst_calmar={worst_calmar:.2f}<0.80")
    if min_pf < 1.15:
        fails.append(f"min_pf={min_pf:.2f}<1.15")
    if min_tr < 15:
        fails.append(f"min_tr={min_tr}<15")
    if not stress_both_pos:
        fails.append("stress_both_pos=False")

    tier = "SWING_VIABLE" if not fails else "REJECTED"
    viab: Dict[str, Any] = {
        "comb_ann_return_pct": comb_ann,
        "min_era_ann_return_pct": min_era_ann,
        "worst_dd_pct": worst_dd_pct,
        "worst_calmar": worst_calmar,
        "min_pf": min_pf,
        "min_trades": min_tr,
        "stress_both_pos": stress_both_pos,
    }
    if fails:
        viab["fail_reasons"] = fails
    return tier, viab


def _load_chunk_ticks_safe(
    era_dir: Path,
    chunk_weeks: List[int],
    warmup_weeks: int = WARMUP_PREV_WEEKS,
) -> Tuple[np.ndarray, int]:
    """Loads Holdout chunk ticks preceded by `warmup_weeks` raw tick parquets."""
    if not chunk_weeks:
        return np.empty(0, dtype=TICK_DTYPE), 0
    first_w = int(chunk_weeks[0])
    parts: List[np.ndarray] = []
    warmup_cnt = 0
    for w in range(max(1, first_w - int(warmup_weeks)), first_w):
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


def _evaluate_dws_holdout(
    sym: str,
    sym_dir: Path,
    finalists: List[Dict[str, Any]],
    target_risk_usd: float = DEFAULT_TARGET_RISK_USD,
) -> None:
    """
    Strictly sequential (`workers=1`) raw-tick Dual-Era Holdout evaluator:
      - `HOLDOUT_CHUNK_WEEKS = 50`, `WARMUP_PREV_WEEKS = 16`
      - `1.0x` baseline spread (`0.20p` slip) and `1.35x` widened spread (`0.35p` slip)
      - Computes BOTH official `holdout_tier` (`grade_dual_era_viability(..., stage='HOLDOUT')`)
        AND diagnostic `swing_tier` (`grade_swing_viability(...)`).
    """
    if not finalists:
        return
    sym_u = validate_target_symbol(sym)
    ps = float(PIP_SIZES[sym_u])
    pip_val = float(PIP_VALUES_USD[sym_u])
    comm_p, slip_p = get_friction_pips(sym_u)

    sp_file = sym_dir / "split_10yr_100_100.json"
    if sp_file.is_file():
        raw_sp = json.loads(sp_file.read_text(encoding="utf-8"))
        era_items = [(k, v) for k, v in raw_sp.items() if str(k).startswith("era_") and isinstance(v, dict)]
        if not era_items and isinstance(raw_sp.get("eras"), dict):
            era_items = [(k, v) for k, v in raw_sp["eras"].items() if isinstance(v, dict)]
        era_items.sort(key=lambda kv: (str((kv[1].get("date_range") or [""])[0]), kv[0]))
        era_specs = (
            ("holdout_15_19", era_items[0][0], sorted(int(w) for w in era_items[0][1]["holdout_weeks"])),
            ("holdout_21_26", era_items[1][0], sorted(int(w) for w in era_items[1][1]["holdout_weeks"])),
        )
    else:
        era_specs = (
            ("holdout_15_19", "era_2015_2019", list(range(81, 181))),
            ("holdout_21_26", "era_2021_2026", list(range(101, 201))),
        )

    compiled: List[Tuple[Dict[str, Any], Any]] = []
    for f in finalists:
        cid = str(f["candidate_id"])
        ns: Dict[str, Any] = {"__name__": f"dws_ho_{cid}", "__file__": str(ROOT_DIR / "v5.2" / f"{cid}.py")}
        exec(compile(f["code_str"], f"<{cid}>", "exec"), ns)
        compiled.append((f, ns["Strategy"](symbol=sym_u, asset=sym_u, pip_size=ps)))

    for era_key, era_sub, weeks in era_specs:
        era_dir = sym_dir / era_sub
        chunks = [weeks[i : i + HOLDOUT_CHUNK_WEEKS] for i in range(0, len(weeks), HOLDOUT_CHUNK_WEEKS)]
        agg: Dict[str, Dict[str, Any]] = {
            str(f["candidate_id"]): {
                "p_base": [],
                "ts_base": [],
                "ex_base": [],
                "sl_base": [],
                "p_st": [],
                "ex_st": [],
                "sl_st": [],
                "t_risk": float(f.get("target_risk_usd", target_risk_usd)),
                "min_lot": float(f.get("min_lot", MIN_LOT)),
                "max_lot": float(f.get("max_lot", MAX_LOT)),
            }
            for f in finalists
        }

        for ch in chunks:
            ticks, w_cnt = _load_chunk_ticks_safe(era_dir, ch, warmup_weeks=WARMUP_PREV_WEEKS)
            if len(ticks) <= 500 or len(ticks) <= w_cnt:
                continue
            min_entry_ts = int(ticks["timestamp"][w_cnt]) if 0 < w_cnt < len(ticks) else 0

            for f, inst in compiled:
                cid = str(f["candidate_id"])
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
                        commission_pips=comm_p,
                        entry_slippage_pips=slip_p,
                        min_entry_timestamp=min_entry_ts,
                        enforce_subsequent_tick=True,
                    )
                    if len(tr) > 0:
                        agg[cid]["p_base"].extend(tr["pips"].astype(np.float64).tolist())
                        agg[cid]["ts_base"].extend(tr["signal_time"].astype(np.int64).tolist())
                        agg[cid]["ex_base"].extend(tr["exit_time"].astype(np.int64).tolist())
                        sig_m = (sigs == 1) | (sigs == -1)
                        sl_map = dict(zip(ticks["timestamp"][sig_m].tolist(), sl_a[sig_m].tolist()))
                        agg[cid]["sl_base"].extend([float(sl_map.get(int(st), 80.0)) for st in tr["signal_time"]])

            ticks_st = _widen_spread(ticks, 1.35)
            del ticks
            gc.collect()

            for f, inst in compiled:
                cid = str(f["candidate_id"])
                orig_ms = float(getattr(inst, "max_spread", DEFAULT_SPREAD_LIMITS.get(sym_u, 3.5)))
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
                        commission_pips=comm_p,
                        entry_slippage_pips=0.35,
                        min_entry_timestamp=min_entry_ts,
                        enforce_subsequent_tick=True,
                    )
                    if len(tr_st) > 0:
                        agg[cid]["p_st"].extend(tr_st["pips"].astype(np.float64).tolist())
                        agg[cid]["ex_st"].extend(tr_st["exit_time"].astype(np.int64).tolist())
                        sig_ms = (sigs_st == 1) | (sigs_st == -1)
                        sl_maps = dict(zip(ticks_st["timestamp"][sig_ms].tolist(), sl_st[sig_ms].tolist()))
                        agg[cid]["sl_st"].extend([float(sl_maps.get(int(st), 80.0)) for st in tr_st["signal_time"]])

            del ticks_st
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
                p_arr,
                sym_u,
                years=yrs,
                entry_sl_pips=sl_arr,
                target_risk_usd=rec["t_risk"],
                min_lot=rec["min_lot"],
                max_lot=rec["max_lot"],
            )
            f[f"{era_key}_stress"] = compute_account_metrics(
                st_arr,
                sym_u,
                years=yrs,
                entry_sl_pips=sl_st_arr,
                target_risk_usd=rec["t_risk"],
                min_lot=rec["min_lot"],
                max_lot=rec["max_lot"],
            )
            lots_b = (
                np.round(np.clip(rec["t_risk"] / (np.maximum(sl_arr, SL_MIN_PIPS) * pip_val), rec["min_lot"], rec["max_lot"]), 2)
                if len(p_arr) > 0
                else np.empty(0)
            )
            lots_s = (
                np.round(np.clip(rec["t_risk"] / (np.maximum(sl_st_arr, SL_MIN_PIPS) * pip_val), rec["min_lot"], rec["max_lot"]), 2)
                if len(st_arr) > 0
                else np.empty(0)
            )
            ret_pct = (p_arr * lots_b * pip_val) / 100.0 if len(p_arr) > 0 else np.empty(0)
            st_ret_pct = (st_arr * lots_s * pip_val) / 100.0 if len(st_arr) > 0 else np.empty(0)
            f[f"{era_key}_ts"] = sorted(int(x) for x in rec["ts_base"])
            f[f"{era_key}_tr"] = [[int(tx), round(float(r), 4)] for tx, r in sorted(zip(rec["ex_base"], ret_pct.tolist()))]
            f[f"{era_key}_stress_tr"] = [[int(tx), round(float(r), 4)] for tx, r in sorted(zip(rec["ex_st"], st_ret_pct.tolist()))]

    for f in finalists:
        h_tier, h_viab = grade_dual_era_viability(
            f["holdout_15_19"],
            f["holdout_21_26"],
            f["holdout_15_19_stress"],
            f["holdout_21_26_stress"],
            stage="HOLDOUT",
        )
        s_tier, s_viab = grade_swing_viability(
            f["holdout_15_19"],
            f["holdout_21_26"],
            f["holdout_15_19_stress"],
            f["holdout_21_26_stress"],
        )
        f["holdout_tier"] = h_tier
        f["holdout_viability"] = h_viab
        f["swing_tier"] = s_tier
        f["swing_viability"] = s_viab


def _load_existing_seeds_safe(
    sym: str,
    strat_dir: Optional[Path],
    input_root: Path,
    m15_segs: List[pd.DataFrame],
) -> Dict[str, List[Dict[str, Any]]]:
    """Safely collects same-symbol discovery timestamps from seed JSON & strategy files."""
    sym_u = validate_target_symbol(sym)
    seeds_map: Dict[str, List[Dict[str, Any]]] = {}
    candidates: List[Path] = [ROOT_DIR / "results" / "ta_edge_sop" / "existing_verified_discovery_ts.json"]
    env_p = os.environ.get("TA_FLEET_SEEDS_JSON", "").strip()
    if env_p:
        candidates.insert(0, Path(env_p))
    if input_root.exists():
        try:
            candidates.extend(sorted(input_root.rglob("existing_verified_discovery_ts.json")))
        except Exception:
            pass
    for p in candidates:
        try:
            if p.is_file():
                data = json.loads(p.read_text(encoding="utf-8"))
                by_sym = data.get("by_symbol", data) if isinstance(data, dict) else {}
                if isinstance(by_sym, dict) and isinstance(by_sym.get(sym_u), list):
                    for item in by_sym[sym_u]:
                        if isinstance(item, dict):
                            ts_vals = item.get("entry_ts", item.get("disc_ts", []))
                            if ts_vals:
                                seeds_map.setdefault(sym_u, []).append(
                                    {"strategy_id": str(item.get("strategy_id", item.get("candidate_id", ""))), "entry_ts": ts_vals}
                                )
                    break
        except Exception:
            continue

    if strat_dir is not None:
        sym_dir = strat_dir / sym_u
        if sym_dir.is_dir() and m15_segs:
            ps = float(PIP_SIZES[sym_u])
            seg_ticks: List[np.ndarray] = []
            for sdf in m15_segs:
                bms = sdf["close_time_ms"].to_numpy(np.int64) if "close_time_ms" in sdf.columns else sdf.index.as_unit("ms").asi8.astype(np.int64)
                half_s = 0.5 * np.maximum(sdf["spread_pips"].to_numpy(np.float64), 0.1) * ps
                t_arr = np.zeros(len(sdf), dtype=TICK_DTYPE)
                t_arr["timestamp"] = bms
                t_arr["bid"] = sdf["close"].to_numpy(np.float64) - half_s
                t_arr["ask"] = sdf["close"].to_numpy(np.float64) + half_s
                seg_ticks.append(t_arr)

            for py_file in sorted(sym_dir.glob("*.py")):
                try:
                    code_str = py_file.read_text(encoding="utf-8")
                    ns: Dict[str, Any] = {"__name__": f"dws_ex_{py_file.stem}", "__file__": str(py_file)}
                    exec(compile(code_str, str(py_file), "exec"), ns)
                    scls = ns.get("Strategy")
                    if scls is None:
                        continue
                    inst = scls(symbol=sym_u, asset=sym_u, pip_size=ps)
                    if bool(getattr(inst, "is_multipair", False)):
                        continue
                    ts_list: List[int] = []
                    for t_arr in seg_ticks:
                        if len(t_arr) == 0:
                            continue
                        sigs, _, _ = inst.generate_signals(t_arr)
                        en_m = (sigs == 1) | (sigs == -1)
                        if np.any(en_m):
                            ts_list.extend(t_arr["timestamp"][en_m].astype(np.int64).tolist())
                    if ts_list:
                        seeds_map.setdefault(sym_u, []).append(
                            {"strategy_id": py_file.stem, "entry_ts": ts_list[:500]}
                        )
                except Exception:
                    continue
    return seeds_map


def run_dws_symbol(
    sym: str,
    sym_dir: Optional[Path],
    m15_pq: Path,
    families: Sequence[str] = DWS_FAMILIES,
    timeframes: Sequence[int] = CLI_ALLOWED_TIMEFRAMES,
    input_root: Path = Path("/kaggle/input"),
    out_dir: Path = Path("/kaggle/working/daily_weekly_swing"),
    strat_dir: Optional[Path] = None,
    target_risk_usd: float = DEFAULT_TARGET_RISK_USD,
    max_holdout_finalists: int = 12,
    skip_holdout: bool = False,
) -> Dict[str, Any]:
    """Runs Discovery -> Hope Refiner -> 2X Swing Composites -> Gate-0 -> Holdout for `sym`."""
    t0 = time.time()
    sym_u = validate_target_symbol(sym)
    search_tfs = validate_timeframes(timeframes)
    fam_list = [str(f).strip().upper() for f in families if str(f).strip().upper() in DWS_FAMILY_NAMES]
    if not fam_list:
        raise ValueError(f"No valid DWS families requested: {families}")

    accel_type, accel_name = _detect_accelerator()
    max_sp = float(DEFAULT_SPREAD_LIMITS.get(sym_u, 3.5))
    print(
        f"\n[DWS START {sym_u}] accel={accel_type} ({accel_name}) | fams={fam_list} | tfs={search_tfs} | risk=${target_risk_usd}",
        flush=True,
    )

    m15_segs, tf_contexts = load_dws_discovery_segments(sym_u, m15_pq, search_tfs)
    tf_inds: Dict[int, List[Dict[str, Any]]] = {
        tf: [precompute_dws_indicators(ctx) for ctx in segs]
        for tf, segs in tf_contexts.items()
    }

    tested_configs = 0
    disc_survivors: List[Dict[str, Any]] = []
    asym_survivors: List[Dict[str, Any]] = []
    near_misses: List[Dict[str, Any]] = []
    diag_pool: List[Dict[str, Any]] = []

    def _record_eval(
        cid: str,
        fam: str,
        tf_min: int,
        params: Dict[str, Any],
        r_usd: float,
        ev: Dict[str, Any],
    ) -> Dict[str, Any]:
        d_mode = str(params.get("dir_mode", "both")).strip().lower()
        sw_tier, sw_score, pos_h = _grade_dws_discovery(ev, dir_mode=d_mode)
        rec = {
            "candidate_id": _short_cid(cid, f"{sym_u}|{fam}|{tf_min}|{json.dumps(params, sort_keys=True)}"),
            "symbol": sym_u,
            "family": fam,
            "family_name": DWS_FAMILY_NAMES[fam],
            "tf": int(tf_min),
            "params": dict(params),
            "max_spread": max_sp,
            "sizing_mode": "atr_norm",
            "target_risk_usd": float(r_usd),
            "min_lot": MIN_LOT,
            "max_lot": MAX_LOT,
            "pos_halves": int(pos_h),
            "disc_tier": ev["tier"],
            "swing_disc_tier": sw_tier,
            "swing_disc_score": float(sw_score),
            "disc_score": float(ev["score"]),
            "diag_score": float(ev["diag_score"]),
            "disc_viability": ev["viability"],
            "disc_15_19": ev["seg_a"],
            "disc_21_26": ev["seg_b"],
            "disc_combined": ev["combined"],
        }
        diag_pool.append(rec)
        if sw_tier == "SWING_DISC_STRICT" or ev["tier"] != "REJECTED":
            disc_survivors.append({**rec, "disc_ts": ev["trade_ts"]})
        elif sw_tier == "SWING_DISC_ASYM":
            asym_survivors.append({**rec, "disc_ts": ev["trade_ts"]})
        elif (
            float(ev["seg_a"]["net"]) > 0.0
            and float(ev["seg_b"]["net"]) > 0.0
            and float(ev["stress_15_19"]["net"]) > 0.0
            and float(ev["stress_21_26"]["net"]) > 0.0
            and pos_h >= 2
        ):
            near_misses.append({**rec, "disc_ts": ev["trade_ts"]})
        return rec

    hope_profiles: Tuple[Tuple[str, float, float, int], ...] = (
        ("be_ratchet", 1.5, 3.6, 10),
        ("be_ratchet", 1.8, 4.2, 12),
        ("chandelier_22", 1.7, 4.4, 14),
        ("ind_exit", 1.6, 3.4, 10),
        ("tp_stale", 1.6, 3.2, 9),
        ("tp_time", 1.7, 3.0, 8),
    )

    for fam in fam_list:
        fam_hope_seeds: List[Dict[str, Any]] = []
        for tf_min in search_tfs:
            grid = build_dws_family_grid(fam, tf_min=tf_min)
            segs = tf_contexts[tf_min]
            inds = tf_inds[tf_min]
            for gi, base_p in enumerate(grid):
                tested_configs += 1
                params = {**base_p, "sizing_mode": "atr_norm", "target_risk_usd": float(target_risk_usd)}
                seg_sigs = []
                tot_cnt = 0
                for ind in inds:
                    s, sl_a, tp_a, cnt = compute_dws_signals(fam, ind, params, max_sp)
                    seg_sigs.append((s, sl_a, tp_a))
                    tot_cnt += cnt
                min_req = 16 if str(params.get("dir_mode", "both")) != "both" else 20
                if tot_cnt < min_req:
                    continue
                ev = evaluate_ta_candidate(
                    segs,
                    seg_sigs,
                    max_spread=max_sp,
                    rollover_flat=-1,
                    target_risk_usd=float(target_risk_usd),
                    min_lot=MIN_LOT,
                    max_lot=MAX_LOT,
                )
                rec = _record_eval(f"{sym_u}_{fam}_M{tf_min}_{gi:04d}", fam, tf_min, params, float(target_risk_usd), ev)
                if (
                    float(ev["seg_a"]["net"]) > 0.0
                    and float(ev["seg_b"]["net"]) > 0.0
                    and min(float(ev["seg_a"]["pf"]), float(ev["seg_b"]["pf"])) >= 1.03
                    and int(ev["combined"]["trades"]) >= min_req
                ):
                    fam_hope_seeds.append(rec)

        fam_hope_seeds.sort(
            key=lambda x: (
                1 if x["swing_disc_tier"] != "REJECTED" else 0,
                float(x["swing_disc_score"]),
                float(x["diag_score"]),
            ),
            reverse=True,
        )
        ri = 0
        for seed in fam_hope_seeds[:3]:
            tf_i = int(seed["tf"])
            mh_scale = 2 if tf_i == 720 else 1
            segs_h = tf_contexts[tf_i]
            inds_h = tf_inds[tf_i]
            for ex_m, sl_m, tp_m, mh_d in hope_profiles:
                ri += 1
                tested_configs += 1
                rp = {
                    **seed["params"],
                    "exit_mode": ex_m,
                    "sl_m": float(sl_m),
                    "tp_m": float(tp_m),
                    "max_hold": int(mh_d * mh_scale),
                    "roll_flat": -1,
                    "sizing_mode": "atr_norm",
                    "target_risk_usd": float(target_risk_usd),
                }
                seg_sigs_h = []
                tot_h = 0
                for ind_h in inds_h:
                    sh, sl_h, tp_h, cnth = compute_dws_signals(fam, ind_h, rp, max_sp)
                    seg_sigs_h.append((sh, sl_h, tp_h))
                    tot_h += cnth
                min_req_h = 16 if str(rp.get("dir_mode", "both")) != "both" else 20
                if tot_h < min_req_h:
                    continue
                ev_h = evaluate_ta_candidate(
                    segs_h,
                    seg_sigs_h,
                    max_spread=max_sp,
                    rollover_flat=-1,
                    target_risk_usd=float(target_risk_usd),
                    min_lot=MIN_LOT,
                    max_lot=MAX_LOT,
                )
                _record_eval(f"{sym_u}_{fam}_M{tf_i}_REF{ri:02d}", fam, tf_i, rp, float(target_risk_usd), ev_h)

    # 2X Swing Composites at 720m or 1440m execution (`rollover_flat=-1`)
    ranked_pool = sorted(
        disc_survivors + asym_survivors + near_misses,
        key=lambda x: (
            1 if x["swing_disc_tier"] != "REJECTED" else 0,
            float(x["swing_disc_score"]),
            float(x["diag_score"]),
        ),
        reverse=True,
    )
    ortho: List[Dict[str, Any]] = []
    for c in ranked_pool:
        if any(_sym_overlap_pct(c.get("disc_ts", []), s.get("disc_ts", [])) >= PEER_OVERLAP_MAX_PCT for s in ortho):
            continue
        ortho.append(c)
        if len(ortho) >= 18:
            break

    n_seg = len(m15_segs)
    tf_maps_by_seg = [
        {tf_k: (tf_contexts[tf_k][si], tf_inds[tf_k][si]) for tf_k in search_tfs}
        for si in range(n_seg)
    ]

    comp_survivors: List[Dict[str, Any]] = []
    comp_diag: List[Dict[str, Any]] = []
    n_o = len(ortho)
    if n_o >= 2:
        pairs: List[Tuple[int, int]] = []
        for i in range(n_o):
            for j in range(i + 1, n_o):
                if _sym_overlap_pct(ortho[i].get("disc_ts", []), ortho[j].get("disc_ts", [])) < PEER_OVERLAP_MAX_PCT:
                    pairs.append((i, j))

        pre_cache: Dict[Tuple[int, int], List[Dict[str, Any]]] = {}
        for idx_c, sp_c in enumerate(ortho):
            for exec_tf in search_tfs:
                if int(sp_c["tf"]) < exec_tf:
                    continue
                pre_cache[(idx_c, exec_tf)] = [
                    build_dws_exec_component_arrays(tf_contexts[exec_tf][si], sp_c, max_sp, tf_maps_by_seg[si])
                    for si in range(n_seg)
                ]

        for i, j in pairs:
            exec_tf = 1440 if (int(ortho[i]["tf"]) == 1440 and int(ortho[j]["tf"]) == 1440) else 720
            if exec_tf not in tf_contexts:
                exec_tf = search_tfs[0]
            exec_segs = tf_contexts[exec_tf]
            specs = [ortho[i], ortho[j]]
            for trail_flag in (False, True):
                tag = "TR" if trail_flag else "NT"
                seg_sigs_c = [
                    compute_dws_composite_signals(
                        exec_segs[si],
                        specs,
                        max_sp,
                        precomp_list=[pre_cache[(i, exec_tf)][si], pre_cache[(j, exec_tf)][si]],
                        enable_trail=trail_flag,
                    )
                    for si in range(n_seg)
                ]
                if sum(int(np.count_nonzero((s == 1) | (s == -1))) for s, _, _ in seg_sigs_c) < 20:
                    continue
                tested_configs += 1
                ev_c = evaluate_ta_candidate(
                    exec_segs,
                    seg_sigs_c,
                    max_spread=max_sp,
                    rollover_flat=-1,
                    target_risk_usd=float(target_risk_usd),
                    min_lot=MIN_LOT,
                    max_lot=MAX_LOT,
                )
                sw_c, sc_c, ph_c = _grade_dws_discovery(ev_c, dir_mode="both")
                cid_raw = f"{sym_u}_DWSC_{tag}_M{exec_tf}_{ortho[i]['family'][-2:]}_{ortho[j]['family'][-2:]}_{i:02d}{j:02d}"
                cid_c = _short_cid(cid_raw, f"{sym_u}|{tag}|{exec_tf}|{ortho[i]['candidate_id']}|{ortho[j]['candidate_id']}")
                c_rec = {
                    "candidate_id": cid_c,
                    "symbol": sym_u,
                    "family": "DWS_COMP",
                    "family_name": f"DWS_COMPOSITE_2X_{tag}_M{exec_tf}",
                    "tf": int(exec_tf),
                    "enable_trail": bool(trail_flag),
                    "components": [
                        {"family": ortho[i]["family"], "tf": int(ortho[i]["tf"]), "params": dict(ortho[i]["params"])},
                        {"family": ortho[j]["family"], "tf": int(ortho[j]["tf"]), "params": dict(ortho[j]["params"])},
                    ],
                    "max_spread": max_sp,
                    "sizing_mode": "atr_norm",
                    "target_risk_usd": float(target_risk_usd),
                    "min_lot": MIN_LOT,
                    "max_lot": MAX_LOT,
                    "pos_halves": int(ph_c),
                    "disc_tier": ev_c["tier"],
                    "swing_disc_tier": sw_c,
                    "swing_disc_score": float(sc_c),
                    "disc_score": float(ev_c["score"]),
                    "diag_score": float(ev_c["diag_score"]),
                    "disc_viability": ev_c["viability"],
                    "disc_15_19": ev_c["seg_a"],
                    "disc_21_26": ev_c["seg_b"],
                    "disc_combined": ev_c["combined"],
                }
                comp_diag.append(c_rec)
                if sw_c != "REJECTED" or ev_c["tier"] != "REJECTED":
                    comp_survivors.append({**c_rec, "disc_ts": ev_c["trade_ts"]})
                elif (
                    float(ev_c["seg_a"]["net"]) > 0.0
                    and float(ev_c["seg_b"]["net"]) > 0.0
                    and float(ev_c["stress_15_19"]["net"]) > 0.0
                    and float(ev_c["stress_21_26"]["net"]) > 0.0
                    and ph_c >= 3
                ):
                    near_misses.append({**c_rec, "disc_ts": ev_c["trade_ts"]})

    # Gate-0 Audit & Orthogonal Selection -> Holdout -> .py Export
    existing_seeds = _load_existing_seeds_safe(sym_u, strat_dir, input_root, m15_segs)
    finalists: List[Dict[str, Any]] = []
    selected_ts: List[List[int]] = []
    per_fam: Dict[str, int] = defaultdict(int)
    seen_cids: set[str] = set()

    def _try_add(c: Dict[str, Any], fam_cap: int) -> bool:
        cid = str(c["candidate_id"])
        if cid in seen_cids:
            return False
        fk = str(c["family"])
        if fam_cap > 0 and per_fam[fk] >= fam_cap:
            return False
        ts_c = c.get("disc_ts", [])
        if any(_sym_overlap_pct(ts_c, pts) >= PEER_OVERLAP_MAX_PCT for pts in selected_ts):
            return False
        ov_ex, _ = max_same_symbol_seed_overlap_pct(sym_u, ts_c, existing_seeds, tol_ms=30 * 60_000)
        if ov_ex >= EXISTING_OVERLAP_MAX_PCT:
            return False
        code_str = render_dws_strategy(c)
        ast.parse(code_str)
        smoke = smoke_test_swing_strategy(code_str, sym=sym_u)
        if not smoke["ok"] or int(smoke["violations"]) != 0:
            print(f"  [GATE-0 FAIL] {cid} smoke={smoke}", flush=True)
            return False
        c_copy = dict(c)
        c_copy["code_str"] = code_str
        c_copy["smoke"] = smoke
        finalists.append(c_copy)
        seen_cids.add(cid)
        selected_ts.append(ts_c)
        per_fam[fk] += 1
        return True

    max_comp_fin = max(1, int(max_holdout_finalists) // 3)
    for c in sorted(
        comp_survivors,
        key=lambda x: (float(x.get("swing_disc_score", 0.0)), float(x.get("diag_score", 0.0))),
        reverse=True,
    ):
        if len(finalists) >= max_comp_fin:
            break
        _try_add(c, fam_cap=max_comp_fin)

    standalone_pool = sorted(
        disc_survivors + asym_survivors,
        key=lambda x: (
            1 if x["swing_disc_tier"] != "REJECTED" else 0,
            float(x.get("swing_disc_score", 0.0)),
            float(x.get("diag_score", 0.0)),
        ),
        reverse=True,
    )
    for c in standalone_pool:
        if len(finalists) >= int(max_holdout_finalists):
            break
        _try_add(c, fam_cap=2)

    if len(finalists) < min(6, int(max_holdout_finalists)):
        for c in sorted(
            near_misses,
            key=lambda x: (float(x.get("swing_disc_score", 0.0)), float(x.get("diag_score", 0.0))),
            reverse=True,
        ):
            if len(finalists) >= min(10, int(max_holdout_finalists)):
                break
            _try_add(c, fam_cap=3)

    print(
        f"[DWS {sym_u} DISC] tested={tested_configs} disc={len(disc_survivors)} "
        f"asym={len(asym_survivors)} comp={len(comp_survivors)} gate0_finalists={len(finalists)}",
        flush=True,
    )

    tf_contexts.clear()
    tf_inds.clear()
    gc.collect()

    if not skip_holdout and finalists:
        if sym_dir is None:
            raise FileNotFoundError(f"Holdout requested for {sym_u}, but raw tick vault is missing.")
        _evaluate_dws_holdout(sym_u, sym_dir, finalists, target_risk_usd=float(target_risk_usd))

    out_dir_p = Path(out_dir)
    out_dir_p.mkdir(parents=True, exist_ok=True)
    certified: List[Dict[str, Any]] = []
    swing_viable: List[Dict[str, Any]] = []

    ranked_fin = sorted(
        finalists,
        key=lambda f: (
            1 if f.get("holdout_tier") in CERTIFIED_TIERS else 0,
            1 if f.get("swing_tier") == "SWING_VIABLE" else 0,
            float(f.get("holdout_viability", {}).get("comb_ann_return_pct", f.get("swing_disc_score", 0.0))),
        ),
        reverse=True,
    )
    top_ids = {str(f["candidate_id"]) for f in ranked_fin[:3]}

    for f in finalists:
        f.pop("disc_ts", None)
        cid = str(f["candidate_id"])
        comb_ann = float(f.get("holdout_viability", {}).get("comb_ann_return_pct", 0.0))
        is_cert = (f.get("holdout_tier") in CERTIFIED_TIERS) and (comb_ann >= CERT_MIN_COMB_ANN_PCT)
        is_sw_viable = f.get("swing_tier") == "SWING_VIABLE"
        if is_cert:
            certified.append(f)
        if is_sw_viable:
            swing_viable.append(f)

        code_text = str(f.pop("code_str", ""))
        if is_cert and code_text:
            out_sub = out_dir_p / sym_u
            out_sub.mkdir(parents=True, exist_ok=True)
            out_py = out_sub / f"{cid}.py"
            out_py.write_text(code_text, encoding="utf-8")
            f["strategy_file"] = str(out_py)
            if strat_dir is not None:
                st_sub = Path(strat_dir) / sym_u
                st_sub.mkdir(parents=True, exist_ok=True)
                (st_sub / f"{cid}.py").write_text(code_text, encoding="utf-8")

        if (is_cert or is_sw_viable or (cid in top_ids)) and code_text:
            f["rendered_code"] = code_text
        elif not skip_holdout:
            for tk in ("holdout_15_19_tr", "holdout_21_26_tr", "holdout_15_19_stress_tr", "holdout_21_26_stress_tr"):
                f.pop(tk, None)

    diag_pool.sort(
        key=lambda x: (1 if x["swing_disc_tier"] != "REJECTED" else 0, float(x["swing_disc_score"]), float(x["diag_score"])),
        reverse=True,
    )
    comp_diag.sort(
        key=lambda x: (1 if x["swing_disc_tier"] != "REJECTED" else 0, float(x["swing_disc_score"]), float(x["diag_score"])),
        reverse=True,
    )
    best_ho_ann = max(
        [float(f.get("holdout_viability", {}).get("comb_ann_return_pct", 0.0)) for f in finalists],
        default=0.0,
    )

    report = {
        "symbol": sym_u,
        "mode": "daily_weekly_swing",
        "accelerator": f"{accel_type}:{accel_name}",
        "families": fam_list,
        "timeframes": search_tfs,
        "warmup_prev_weeks": WARMUP_PREV_WEEKS,
        "holdout_chunk_weeks": HOLDOUT_CHUNK_WEEKS,
        "tested_configs": int(tested_configs),
        "disc_survivors_count": len(disc_survivors),
        "asym_survivors_count": len(asym_survivors),
        "comp_survivors_count": len(comp_survivors),
        "holdout_finalists_count": len(finalists),
        "certified_count": len(certified),
        "swing_viable_count": len(swing_viable),
        "best_holdout_comb_ann_pct": round(best_ho_ann, 2),
        "elapsed_s": round(time.time() - t0, 1),
        "top_disc_diagnostic": diag_pool[:10],
        "top_comp_diagnostic": comp_diag[:5],
        "finalists": finalists,
    }
    rp = out_dir_p / f"dws_{sym_u}_report.json"
    rp.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"[DWS DONE {sym_u}] cert={len(certified)}/{len(finalists)} swing_viable={len(swing_viable)} "
        f"(best_ho_ann={best_ho_ann:.2f}%) | tested={tested_configs} | elapsed={report['elapsed_s']}s | saved={rp}",
        flush=True,
    )
    return report


# ==============================================================================
# 8. Deterministic Offline Self-Test (`--self-test`) & CLI
# ==============================================================================
def _make_dst_and_winter_fx_ticks(symbol: str = "EURGBP") -> np.ndarray:
    """Builds 6-week synthetic FX ticks (winter EST + summer EDT + weekend stray ticks)."""
    ps = float(PIP_SIZES[symbol])
    rng = np.random.default_rng(77)
    rows: List[Tuple[int, float, float]] = []
    px = 0.8550
    for start_str in ("2024-01-07 22:00:00", "2024-06-02 21:00:00"):
        t_start = pd.Timestamp(start_str, tz="UTC")
        open_h = t_start.hour
        span_h = 120 if open_h == 21 else 120
        for w in range(3):
            ws = t_start + pd.Timedelta(days=7 * w)
            ts_list = pd.date_range(ws, ws + pd.Timedelta(hours=span_h) - pd.Timedelta(seconds=1), freq="5min")
            for ts in ts_list:
                px += float(rng.normal(0.0, 0.00025))
                rows.append((int(ts.timestamp() * 1000), px - 0.5 * ps, px + 0.5 * ps))
            # Sparse Saturday stray ticks (must be filtered out causally by vol < 10)
            for m_off in (0, 10):
                sat = ws + pd.Timedelta(days=6, hours=14, minutes=m_off)
                rows.append((int(sat.timestamp() * 1000), px - ps, px + ps))
    arr = np.array(rows, dtype=TICK_DTYPE)
    arr.sort(order="timestamp")
    return arr


def run_self_test() -> Dict[str, Any]:
    """
    Comprehensive offline Gate-0 & causality self-test:
      1. Verifies `--timeframes` allow-list `{720, 1440}` and `TARGET_5_NEW_FX` allow-list.
      2. Verifies NY-Close `D1` (`22:00 UTC`), `H12` (`10:00`/`22:00 UTC`), and completed `W1`
         (`Fri 22:00 UTC`) exact causal prefix equivalence across winter/summer DST & stray weekend ticks
         (zero Sunday partial bars, zero changes to any completed past bar when future ticks arrive).
      3. Verifies swing engine flags hold over weekends (`rollover_flat=-1`, `fri_close==0`,
         `week_end==0` on normal 48h weekends, `week_end==1` ONLY on `>10d` inter-era gaps).
      4. Verifies ALL 6 `DWS_01..DWS_06` families emit nonzero signals across BOTH `720` and `1440`
         with `0` direct ctx prefix-truncation violations.
      5. Verifies `smoke_test_swing_strategy` (375-day 18,000-tick stream, up to 5 signals) passes
         with `0` violations across ALL 6 rendered standalone strategies + rendered 2X composites (`720` & `1440`).
    """
    print("=== DAILY/WEEKLY SWING FX MINER OFFLINE SELF-TEST ===", flush=True)

    # 1. Validators & Holdout leakage guard
    for bad_tf in (15, 60, 240, 480):
        try:
            validate_timeframes([bad_tf])
            raise AssertionError(f"Expected ValueError for disallowed tf={bad_tf}")
        except ValueError:
            pass
    assert validate_timeframes([720, 1440]) == [720, 1440]
    assert validate_target_symbols(TARGET_5_NEW_FX) == list(TARGET_5_NEW_FX)
    try:
        validate_target_symbol("INVALID_SYM")
        raise AssertionError("Expected ValueError for non-target symbol")
    except ValueError:
        pass
    bad_df = pd.DataFrame(
        {"open": [1.0], "high": [1.0], "low": [1.0], "close": [1.0], "week_num": [85]},
        index=pd.date_range("2024-01-01", periods=1, freq="15min").as_unit("ms"),
    )
    try:
        _assert_no_holdout_week_nums(bad_df, "synthetic_bad", "EURGBP")
        raise AssertionError("Expected AssertionError for Holdout week 85")
    except AssertionError:
        pass
    print("[PASS] Allow-list validators & Holdout-leakage assertion verified.", flush=True)

    # 2. NY-Close D1 / H12 / W1 causal prefix equivalence (winter EST + summer EDT + stray Sat ticks)
    dst_ticks = _make_dst_and_winter_fx_ticks("EURGBP")
    ps = float(PIP_SIZES["EURGBP"])
    m15_full = build_causal_time_bars(dst_ticks, timeframe_min=15, pip_size=ps)
    last_full_ts = int(dst_ticks["timestamp"][-1])

    d1_full = build_ny_close_bars(m15_full, 1440, ps, last_tick_ts=last_full_ts)
    h12_full = build_ny_close_bars(m15_full, 720, ps, last_tick_ts=last_full_ts)
    w1_full = build_completed_w1_bars(m15_full, ps, last_tick_ts=last_full_ts)

    assert not d1_full.empty and not h12_full.empty and not w1_full.empty
    assert int((d1_full.index.dayofweek == 6).sum()) == 0, "Sunday partial bar found in D1!"
    assert int((h12_full.index.dayofweek == 6).sum()) == 0, "Sunday partial bar found in H12!"
    assert set(d1_full.index.hour.unique().tolist()) == {22}, f"D1 hours != {{22}}: {d1_full.index.hour.unique().tolist()}"
    assert set(h12_full.index.hour.unique().tolist()) == {10, 22}, f"H12 hours != {{10, 22}}: {h12_full.index.hour.unique().tolist()}"
    assert set(w1_full.index.dayofweek.unique().tolist()) == {4}, f"W1 dow != {{4}}: {w1_full.index.dayofweek.unique().tolist()}"
    assert set(w1_full.index.hour.unique().tolist()) == {22}, f"W1 hours != {{22}}: {w1_full.index.hour.unique().tolist()}"

    # Check swing engine flags across normal weekends vs >10d gap between Jan & Jun
    fc_d1, we_d1 = compute_swing_gap_week_end(d1_full["close_time_ms"].to_numpy(np.int64))
    assert int(np.count_nonzero(fc_d1)) == 0, "fri_close must be all zeros!"
    assert int(np.count_nonzero(we_d1)) == 1, f"Expected exactly 1 >10d inter-era gap, got {int(np.count_nonzero(we_d1))}"

    # Verify prefix truncation at multiple points never mutates ANY closed D1 / H12 / W1 bar
    for frac in (0.18, 0.37, 0.62, 0.85):
        cut = int(len(dst_ticks) * frac)
        t_pref = dst_ticks[:cut].copy()
        last_p_ts = int(t_pref["timestamp"][-1])
        m15_p = build_causal_time_bars(t_pref, timeframe_min=15, pip_size=ps)
        d1_p = build_ny_close_bars(m15_p, 1440, ps, last_tick_ts=last_p_ts)
        h12_p = build_ny_close_bars(m15_p, 720, ps, last_tick_ts=last_p_ts)
        w1_p = build_completed_w1_bars(m15_p, ps, last_tick_ts=last_p_ts)
        for name_b, full_b, pref_b in (("D1", d1_full, d1_p), ("H12", h12_full, h12_p), ("W1", w1_full, w1_p)):
            k_p = len(pref_b)
            assert k_p > 0, f"Empty {name_b} at frac={frac}"
            pd.testing.assert_frame_equal(
                full_b.iloc[:k_p][["open", "high", "low", "close", "vol", "spread_pips", "close_time_ms"]],
                pref_b[["open", "high", "low", "close", "vol", "spread_pips", "close_time_ms"]],
            )
    print(
        f"[PASS] NY-Close D1={len(d1_full)}, H12={len(h12_full)}, W1={len(w1_full)} "
        "(0 Sunday bars, exact Fri 22:00 W1, 0 prefix-truncation diffs).",
        flush=True,
    )

    # 3. 375-day 18,000-tick synthetic test across ALL 6 families x {720, 1440} + 2X composites
    sym = "EURGBP"
    max_sp = 5.0
    ticks = make_synthetic_swing_ticks(sym, n_ticks=18000)
    pref_cut = int(0.72 * len(ticks))
    ticks_pref = ticks[:pref_cut].copy()

    summary: Dict[str, Any] = {"families": {}, "composites": {}, "total_violations": 0}
    comp_specs_720: List[Dict[str, Any]] = []
    comp_specs_1440: List[Dict[str, Any]] = []

    for tf_min in (720, 1440):
        ctx_f = build_dws_ctx_from_ticks(ticks, sym, tf_min, ps)
        ctx_p = build_dws_ctx_from_ticks(ticks_pref, sym, tf_min, ps)
        assert ctx_f is not None and ctx_p is not None
        ind_f = precompute_dws_indicators(ctx_f)
        ind_p = precompute_dws_indicators(ctx_p)

        for fam in DWS_FAMILIES:
            grid = build_dws_family_grid(fam, tf_min=tf_min)
            assert len(grid) > 0
            best_p: Optional[Dict[str, Any]] = None
            best_cnt = -1
            for p_try in grid:
                sf, _, _, _ = compute_dws_signals(fam, ind_f, p_try, max_sp, allow_last_entry=True)
                ec = int(np.count_nonzero((sf == 1) | (sf == -1)))
                if ec > best_cnt:
                    best_cnt = ec
                    best_p = p_try
                if ec >= 6:
                    break
            assert best_p is not None and best_cnt > 0, f"{fam} M{tf_min} emitted 0 signals!"

            sig_f, _, _, _ = compute_dws_signals(fam, ind_f, best_p, max_sp, allow_last_entry=True)
            sig_p, _, _, _ = compute_dws_signals(fam, ind_p, best_p, max_sp, allow_last_entry=True)
            n_cmp = len(sig_p)
            mism = int(np.count_nonzero(sig_f[:n_cmp] != sig_p))
            assert mism == 0, f"{fam} M{tf_min} direct ctx truncation mism={mism}"

            key = f"{fam}_M{tf_min}"
            summary["families"][key] = {"entries": best_cnt, "ctx_mism": mism}
            if tf_min == 720 and fam in ("DWS_01", "DWS_03"):
                comp_specs_720.append({"family": fam, "tf": 720, "params": best_p})
            if tf_min == 1440 and fam in ("DWS_02", "DWS_04"):
                comp_specs_1440.append({"family": fam, "tf": 1440, "params": best_p})

            # Render and smoke-test all 6 standalone strategies on 1440m (and also 720m for odd families)
            if tf_min == 1440 or fam in ("DWS_01", "DWS_03", "DWS_05"):
                cand = {
                    "candidate_id": f"{sym}_{fam}_M{tf_min}_ST",
                    "symbol": sym,
                    "family": fam,
                    "tf": tf_min,
                    "params": best_p,
                    "max_spread": max_sp,
                    "target_risk_usd": DEFAULT_TARGET_RISK_USD,
                }
                code_s = render_dws_strategy(cand)
                ast.parse(code_s)
                smoke = smoke_test_swing_strategy(code_s, sym=sym)
                assert smoke["ok"] and smoke["emitted_signals"] > 0 and smoke["violations"] == 0, f"Smoke fail {key}: {smoke}"
                summary["total_violations"] += int(smoke["violations"])
                summary["families"][key]["smoke"] = smoke
                print(
                    f"[PASS] {key} | entries={best_cnt} | ctx_mism={mism} | smoke={smoke}",
                    flush=True,
                )
            else:
                print(f"[PASS] {key} | entries={best_cnt} | ctx_mism={mism}", flush=True)

    # Render & smoke-test 2X swing composites on both 720m and 1440m execution (including mixed 720+1440)
    comp_specs_mixed = [comp_specs_1440[0], comp_specs_720[0]]
    for tag, exec_tf, specs_c, trail_f in (
        ("M1440_NT", 1440, comp_specs_1440, False),
        ("M720_TR", 720, comp_specs_720, True),
        ("MIX720_TR", 720, comp_specs_mixed, True),
    ):
        cand_c = {
            "candidate_id": f"{sym}_DWSC_{tag}_2X_ST",
            "symbol": sym,
            "family": "DWS_COMP",
            "tf": exec_tf,
            "enable_trail": trail_f,
            "components": specs_c,
            "max_spread": max_sp,
            "target_risk_usd": DEFAULT_TARGET_RISK_USD,
        }
        code_c = render_dws_strategy(cand_c)
        ast.parse(code_c)
        smoke_c = smoke_test_swing_strategy(code_c, sym=sym)
        assert smoke_c["ok"] and smoke_c["emitted_signals"] > 0 and smoke_c["violations"] == 0, f"Comp smoke fail {tag}: {smoke_c}"
        summary["total_violations"] += int(smoke_c["violations"])
        summary["composites"][tag] = smoke_c
        print(f"[PASS] DWS_COMP {tag} | smoke={smoke_c}", flush=True)

    # 4. Dual grading check (`grade_swing_viability`)
    e_ok = {"years": 1.9, "total_return_pct": 11.0, "ann_return_pct": 5.8, "max_dd_pct": 5.5, "calmar": 1.05, "pf": 1.35, "trades": 18, "trades_per_yr": 9.5, "net": 100.0}
    s_ok = {"net": 45.0}
    sw_t, sw_v = grade_swing_viability(e_ok, e_ok, s_ok, s_ok)
    assert sw_t == "SWING_VIABLE" and sw_v["stress_both_pos"] is True

    assert summary["total_violations"] == 0
    print("=== ALL DWS SELF-TESTS PASSED (0 VIOLATIONS) ===", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Method #3: Strictly Causal Daily/Weekly Swing FX Miner")
    parser.add_argument("--symbols", default=",".join(TARGET_5_NEW_FX), help="Comma-separated target FX symbols")
    parser.add_argument("--families", default=",".join(DWS_FAMILIES), help="Comma-separated DWS_01..DWS_06")
    parser.add_argument("--timeframes", default="720,1440", help="Comma-separated TFs strictly in {720, 1440}")
    parser.add_argument("--input-root", default="/kaggle/input", help="Input root for raw ticks / *_disc_m15.parquet")
    parser.add_argument("--out-dir", default="/kaggle/working/daily_weekly_swing", help="Output directory")
    parser.add_argument("--strat-dir", default=str(ROOT_DIR / "v5.2" / "strategies"), help="Certified strategies dir")
    parser.add_argument("--target-risk-usd", type=float, default=DEFAULT_TARGET_RISK_USD, help="Risk per trade in USD")
    parser.add_argument("--max-holdout-finalists", type=int, default=12, help="Max Holdout finalists per symbol")
    parser.add_argument("--workers", type=int, default=1, help="Discovery cache builder worker count (Holdout is sequential)")
    parser.add_argument("--time-budget-sec", type=float, default=25200.0, help="Soft time budget across symbols (s)")
    parser.add_argument("--skip-holdout", action="store_true", help="Skip blind raw-tick Holdout phase")
    parser.add_argument("--self-test", action="store_true", help="Run offline causality & smoke self-test and exit")
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

    t_start = time.time()
    symbols = validate_target_symbols([s.strip() for s in str(args.symbols).split(",")])
    timeframes = validate_timeframes([int(t.strip()) for t in str(args.timeframes).split(",") if t.strip()])
    families = [f.strip().upper() for f in str(args.families).split(",") if f.strip()]

    in_root = Path(args.input_root)
    out_dir = Path(args.out_dir)
    strat_dir = Path(args.strat_dir) if str(args.strat_dir).strip() else None

    vaults = resolve_fx_vault_dirs(in_root)
    m15_paths = resolve_fx_disc_m15_paths(in_root)
    print(f"[DWS INIT] symbols={symbols} tfs={timeframes} vaults={sorted(vaults.keys())} m15={sorted(m15_paths.keys())}", flush=True)

    runs: List[Dict[str, Any]] = []
    for sym in symbols:
        if (time.time() - t_start) >= float(args.time_budget_sec):
            print(f"[DWS BUDGET] Stopping cleanly before {sym}", flush=True)
            break
        sym_dir = vaults.get(sym)
        if not args.skip_holdout and sym_dir is None:
            print(f"[DWS SKIP] {sym}: raw tick vault missing under {in_root}", flush=True)
            continue
        m15_pq = m15_paths.get(sym)
        if m15_pq is None:
            if sym_dir is None:
                print(f"[DWS SKIP] {sym}: neither *_disc_m15.parquet nor raw vault found", flush=True)
                continue
            m15_pq = build_disc_m15_from_ticks(sym, sym_dir, workers=int(args.workers))

        rep = run_dws_symbol(
            sym=sym,
            sym_dir=sym_dir,
            m15_pq=m15_pq,
            families=families,
            timeframes=timeframes,
            input_root=in_root,
            out_dir=out_dir,
            strat_dir=strat_dir,
            target_risk_usd=float(args.target_risk_usd),
            max_holdout_finalists=int(args.max_holdout_finalists),
            skip_holdout=bool(args.skip_holdout),
        )
        runs.append(
            {
                "symbol": sym,
                "tested_configs": rep["tested_configs"],
                "disc_survivors": rep["disc_survivors_count"],
                "asym_survivors": rep["asym_survivors_count"],
                "comp_survivors": rep["comp_survivors_count"],
                "finalists": rep["holdout_finalists_count"],
                "certified": rep["certified_count"],
                "swing_viable": rep["swing_viable_count"],
                "best_holdout_comb_ann_pct": rep["best_holdout_comb_ann_pct"],
                "elapsed_s": rep["elapsed_s"],
            }
        )

    if not runs:
        raise RuntimeError(f"DWS miner ran 0/{len(symbols)} symbols (vaults={sorted(vaults.keys())}, m15={sorted(m15_paths.keys())})")

    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "mode": "daily_weekly_swing",
        "timeframes": timeframes,
        "warmup_prev_weeks": WARMUP_PREV_WEEKS,
        "holdout_chunk_weeks": HOLDOUT_CHUNK_WEEKS,
        "runs": runs,
        "total_elapsed_s": round(time.time() - t_start, 1),
    }
    (out_dir / "daily_weekly_swing_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
