#!/usr/bin/env python3
"""
Plan 2: Causal Intra-Bar Raw-Tick Microstructure Aggregated to H1-H4
(`ta_edge_sop/four_frontiers/plan2_tick_microstructure.py`)
====================================================================
Strictly causal raw-tick microstructure feature aggregator, 4-segment Discovery
micro-cache builder, 6 microstructure alpha families (`MS_01..MS_06`) across
`M60, M120, M180, M240`, `2X/3X` orthogonal composites (`target_risk_usd=78.0`),
standalone `.py` strategy renderers (`class Strategy`), and blind raw-tick
Holdout certifier.

Holdout Isolation Contract:
  - Discovery reads ONLY:
      * era_2015_2019: W1..80 (week_num 1..80) + W181..261 (week_num 181..261)
      * era_2021_2026: W1..100 (week_num 1001..1100) + W201..300 (week_num 1201..1300)
  - Hard assertions block any access to 15-19 W81..180 or 21-26 W101..200 during
    Discovery caching and loading.
  - Blind raw-tick Holdout evaluates only Gate-0 smoke-tested finalists on
    15-19 W81..180 and 21-26 W101..200 at 1.0x baseline and 1.30x spread + 0.35p slip.
"""
from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path
import sys
import tempfile
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ta_edge_sop.intraday_families_10yr import (  # noqa: E402
    _exit_flags_from_mode,
    _merge_composite_m15_kernel,
    _merge_composite_m15_kernel_trail,
    build_family_grid,
    compute_composite_m15_signals,
    compute_composite_m15_signals_v2,
    compute_family_raw_entries,
    compute_family_signals,
    precompute_family_indicators,
)
from ta_edge_sop.lib import (  # noqa: E402
    DEFAULT_SPREAD_LIMITS,
    HTF_REGIME_KEYS,
    adx,
    apply_exit_profile,
    atr,
    body_ratio,
    build_empty_signals,
    cartesian_grid,
    dispatch_family_signals,
    donchian_prev,
    efficiency_ratio,
    ema,
    ensure_base_ind,
    finalize_signals,
    rsi,
    session_mask,
    shift_past,
    sma,
    zscore,
)
from ta_edge_sop.ta_core import (  # noqa: E402
    CERTIFIED_TIERS,
    NEW_FX_SYMBOLS,
    _build_segment_context,
    _find_week_file,
    build_dynamic_exit_signals_v3,
    compute_account_metrics,
    ensure_disc_m5_cache,
    evaluate_ta_candidate,
    grade_dual_era_viability,
    max_sl_pips_for_symbol,
    resolve_symbol_vault_dir,
    smoke_test_rendered_strategy,
)
from tick_engine.core.causal_bars import (  # noqa: E402
    align_htf_to_ltf,
    build_causal_time_bars,
    get_session_dates,
    get_session_hours,
    resample_causal_bars,
)
from tick_engine.core.config import (  # noqa: E402
    PIP_SIZES,
    PIP_VALUES_USD,
    get_friction_pips,
)
from tick_engine.core.dataloader import load_ticks  # noqa: E402
from tick_engine.core.engine import TICK_DTYPE, run_matching_loop  # noqa: E402
from tick_engine.core.multipair import ACTIVE_14_SYMBOLS  # noqa: E402


MS_FAMILY_NAMES: Dict[str, str] = {
    "MS_01": "OFI_ABSORPTION_REVERSAL",
    "MS_02": "SPREAD_SHOCK_HEAL_SWEEP",
    "MS_03": "HAWKES_BURST_BREAKOUT",
    "MS_04": "BIPOWER_JUMP_SKEW_FADE",
    "MS_05": "QUOTE_INITIATION_PULLBACK",
    "MS_06": "INTENSITY_VWAP_SNAPBACK",
    "MS_07": "TICK_KYLE_LAMBDA_HOLLOW_MOVE_FADE",
    "MS_08": "ROLL_SPREAD_AUTOCOV_BREAKOUT",
    "MS_09": "TICK_JUMP_ASYMMETRY_PULLBACK",
    "MS_10": "LONDON_NY_OPEN_OFI_ANCHOR_CONTINUATION",
    "MS_11": "CUMULATIVE_TICK_OFI_PRICE_DIVERGENCE",
    "MS_12": "SPREAD_AND_RV_COMPRESSION_SWING",
}
MS_WAVE1_FAMILIES: Tuple[str, ...] = ("MS_01", "MS_02", "MS_03", "MS_04", "MS_05", "MS_06")
MS_WAVE2_FAMILIES: Tuple[str, ...] = ("MS_07", "MS_08", "MS_09", "MS_10", "MS_11", "MS_12")
MS_FAMILIES: Tuple[str, ...] = MS_WAVE1_FAMILIES
MS_ALL_FAMILIES: Tuple[str, ...] = tuple(MS_FAMILY_NAMES.keys())
CLASSIC_HYBRID_FAMILIES: Tuple[str, ...] = (
    "TA_01", "TA_03", "TA_14", "SE_02", "SW_03", "SW_04", "MR_01", "KX_01", "QX_01",
)
MS_TIMEFRAMES: Tuple[int, ...] = (60, 120, 180, 240)
TARGET_RISK_USD_DEFAULT: float = 78.0
WARMUP_PREV_WEEKS: int = 4
GAP_RESET_MS: int = 3_600_000

MICRO_SUM_COLS: Tuple[str, ...] = (
    "up_ticks",
    "dn_ticks",
    "ask_init",
    "bid_init",
    "burst_ticks",
    "sum_r2",
    "sum_bv",
    "sum_r3",
    "up_jump_pips",
    "dn_jump_pips",
    "intensity_px_num",
    "intensity_den",
)
MICRO_RATIO_COLS: Tuple[str, ...] = (
    "ofi_ratio",
    "quote_asym",
    "burst_share",
    "jump_share",
    "rskew",
    "sp_shock",
    "sp_heal",
    "ivwap",
    "ivwap_dev_atr",
)
MICRO_ALL_COLS: Tuple[str, ...] = (
    *MICRO_SUM_COLS,
    "sp_mean",
    "sp_max",
    "sp_last",
    *MICRO_RATIO_COLS,
)


def _timeframe_rule(timeframe_min: int) -> str:
    tf = int(timeframe_min)
    if tf < 60:
        return f"{tf}min"
    if tf % 1440 == 0:
        return f"{tf // 1440}D"
    if tf % 60 == 0:
        return f"{tf // 60}h"
    return f"{tf}min"


def _attach_micro_ratios(bars: pd.DataFrame, pip_size: float) -> pd.DataFrame:
    """Computes normalized microstructure ratios from associative bar sums."""
    if bars.empty:
        return bars

    p_size = float(pip_size)
    vol = np.maximum(bars["vol"].to_numpy(dtype=np.float64), 1.0)
    up = bars["up_ticks"].to_numpy(dtype=np.float64)
    dn = bars["dn_ticks"].to_numpy(dtype=np.float64)
    ai = bars["ask_init"].to_numpy(dtype=np.float64)
    bi = bars["bid_init"].to_numpy(dtype=np.float64)
    bt = bars["burst_ticks"].to_numpy(dtype=np.float64)
    sr2 = bars["sum_r2"].to_numpy(dtype=np.float64)
    sbv = bars["sum_bv"].to_numpy(dtype=np.float64)
    sr3 = bars["sum_r3"].to_numpy(dtype=np.float64)
    sp_mean = bars["spread_pips"].to_numpy(dtype=np.float64)
    sp_denom = np.maximum(sp_mean, 0.1)
    sp_max = bars["sp_max"].to_numpy(dtype=np.float64)
    sp_last = bars["sp_last"].to_numpy(dtype=np.float64)
    ipn = bars["intensity_px_num"].to_numpy(dtype=np.float64)
    idn = np.maximum(bars["intensity_den"].to_numpy(dtype=np.float64), 1e-9)

    bars["sp_mean"] = sp_mean
    bars["ofi_ratio"] = (up - dn) / np.maximum(up + dn, 1.0)
    bars["quote_asym"] = (ai - bi) / np.maximum(ai + bi, 1.0)
    bars["burst_share"] = bt / vol
    bars["jump_share"] = np.clip((sr2 - sbv) / np.maximum(sr2, 1e-9), 0.0, 1.0)
    bars["rskew"] = sr3 / np.maximum(np.power(np.maximum(sr2, 0.0), 1.5), 1e-9)
    bars["sp_shock"] = sp_max / sp_denom
    bars["sp_heal"] = sp_last / sp_denom
    ivwap = ipn / idn
    bars["ivwap"] = ivwap

    h_arr = bars["high"].to_numpy(dtype=np.float64)
    l_arr = bars["low"].to_numpy(dtype=np.float64)
    c_arr = bars["close"].to_numpy(dtype=np.float64)
    atr14 = atr(h_arr, l_arr, c_arr, 14)
    atr_safe = np.where(np.isfinite(atr14), np.maximum(atr14, p_size), np.nan)
    bars["ivwap_dev_atr"] = (c_arr - ivwap) / atr_safe
    return bars


# ==============================================================================
# 1. Strictly Causal Micro-Bar Builder & Exact Associative Resampler
# ==============================================================================
def build_causal_micro_bars(
    ticks: np.ndarray,
    timeframe_min: int = 15,
    pip_size: float = 0.0001,
) -> pd.DataFrame:
    """
    Aggregates raw `TICK_DTYPE` (`timestamp, bid, ask`) arrays into strictly causal
    microstructure bars indexed by BAR CLOSE timestamp (`closed='left', label='right'`,
    `datetime64[ms]`), matching `build_causal_time_bars` timestamps identically.
    """
    n = len(ticks)
    if n == 0:
        return pd.DataFrame()

    p_size = float(pip_size)
    ts_arr = np.asarray(ticks["timestamp"], dtype=np.int64)
    bid = np.asarray(ticks["bid"], dtype=np.float64)
    ask = np.asarray(ticks["ask"], dtype=np.float64)
    mid = 0.5 * (bid + ask)
    spread = (ask - bid) / p_size

    dt_ms = np.empty(n, dtype=np.int64)
    dt_ms[0] = GAP_RESET_MS + 1
    if n > 1:
        dt_ms[1:] = ts_arr[1:] - ts_arr[:-1]

    valid_diff = np.zeros(n, dtype=bool)
    if n > 1:
        valid_diff[1:] = (dt_ms[1:] >= 0) & (dt_ms[1:] <= GAP_RESET_MS)

    d_bid = np.zeros(n, dtype=np.float64)
    d_ask = np.zeros(n, dtype=np.float64)
    d_mid = np.zeros(n, dtype=np.float64)
    if n > 1:
        d_bid[1:] = np.where(valid_diff[1:], np.diff(bid), 0.0)
        d_ask[1:] = np.where(valid_diff[1:], np.diff(ask), 0.0)
        d_mid[1:] = np.where(valid_diff[1:], np.diff(mid), 0.0)

    up_ticks = (d_bid > 0.0).astype(np.float64) + (d_ask > 0.0).astype(np.float64)
    dn_ticks = (d_bid < 0.0).astype(np.float64) + (d_ask < 0.0).astype(np.float64)
    ask_init = ((d_ask > 0.0) & (d_bid >= 0.0)).astype(np.float64)
    bid_init = ((d_bid < 0.0) & (d_ask <= 0.0)).astype(np.float64)
    burst_ticks = (valid_diff & (dt_ms <= 150)).astype(np.float64)

    r = d_mid / p_size
    r_prev = np.zeros(n, dtype=np.float64)
    if n > 1:
        r_prev[1:] = r[:-1]
    sum_r2_t = r * r
    sum_bv_t = (0.5 * np.pi) * np.abs(r) * np.abs(r_prev)
    sum_r3_t = sum_r2_t * r
    up_jump_t = np.maximum(r, 0.0)
    dn_jump_t = np.maximum(-r, 0.0)

    w_int = np.clip(1000.0 / np.maximum(dt_ms.astype(np.float64), 25.0), 0.1, 40.0)
    int_px_num_t = mid * w_int

    ts_idx = pd.to_datetime(ts_arr, unit="ms").as_unit("ms")
    df = pd.DataFrame(
        {
            "open": mid,
            "high": mid,
            "low": mid,
            "close": mid,
            "spread_pips": spread,
            "sp_max": spread,
            "sp_last": spread,
            "vol": np.ones(n, dtype=np.int64),
            "up_ticks": up_ticks,
            "dn_ticks": dn_ticks,
            "ask_init": ask_init,
            "bid_init": bid_init,
            "burst_ticks": burst_ticks,
            "sum_r2": sum_r2_t,
            "sum_bv": sum_bv_t,
            "sum_r3": sum_r3_t,
            "up_jump_pips": up_jump_t,
            "dn_jump_pips": dn_jump_t,
            "intensity_px_num": int_px_num_t,
            "intensity_den": w_int,
        },
        index=ts_idx,
    )

    rule = _timeframe_rule(timeframe_min)
    agg_spec: Dict[str, str] = {
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
        "spread_pips": "mean",
        "sp_max": "max",
        "sp_last": "last",
        "vol": "count",
        "up_ticks": "sum",
        "dn_ticks": "sum",
        "ask_init": "sum",
        "bid_init": "sum",
        "burst_ticks": "sum",
        "sum_r2": "sum",
        "sum_bv": "sum",
        "sum_r3": "sum",
        "up_jump_pips": "sum",
        "dn_jump_pips": "sum",
        "intensity_px_num": "sum",
        "intensity_den": "sum",
    }
    bars = (
        df.resample(rule, closed="left", label="right")
        .agg(agg_spec)
        .dropna(subset=["open", "high", "low", "close"])
    )
    if bars.empty:
        return pd.DataFrame()

    bars.index = bars.index.as_unit("ms")
    bars["vol"] = bars["vol"].astype(np.int64)
    bars["volume"] = bars["vol"]
    bars["tick_count"] = bars["vol"]
    bars["range_pips"] = (bars["high"] - bars["low"]) / p_size
    bars["body_pips"] = (bars["close"] - bars["open"]).abs() / p_size
    bars["close_time_ms"] = bars.index.asi8.astype(np.int64)
    return _attach_micro_ratios(bars, p_size)


def resample_micro_bars(
    m15_micro: pd.DataFrame,
    tf_min: int,
    pip_size: float = 0.0001,
) -> pd.DataFrame:
    """
    Exact associative resampling of right-labeled LTF causal microstructure bars
    (`closed='right', label='right'`), matching `build_causal_micro_bars(ticks, tf_min)`
    across all OHLC, additive sums, extremal spreads, and derived ratios.
    """
    if m15_micro is None or m15_micro.empty:
        return pd.DataFrame()

    p_size = float(pip_size)
    df = m15_micro.copy()
    if not isinstance(df.index, pd.DatetimeIndex):
        if "close_time_ms" in df.columns:
            df.index = pd.to_datetime(df["close_time_ms"], unit="ms")
        else:
            df.index = pd.to_datetime(df.index, unit="ms")
    df.index = df.index.as_unit("ms")
    df = df.sort_index()

    df["_weighted_spread"] = df["spread_pips"].to_numpy(np.float64) * df["vol"].to_numpy(np.float64)
    agg_spec: Dict[str, str] = {
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
        "vol": "sum",
        "_weighted_spread": "sum",
        "sp_max": "max",
        "sp_last": "last",
        "up_ticks": "sum",
        "dn_ticks": "sum",
        "ask_init": "sum",
        "bid_init": "sum",
        "burst_ticks": "sum",
        "sum_r2": "sum",
        "sum_bv": "sum",
        "sum_r3": "sum",
        "up_jump_pips": "sum",
        "dn_jump_pips": "sum",
        "intensity_px_num": "sum",
        "intensity_den": "sum",
    }

    rule = _timeframe_rule(tf_min)
    bars = (
        df.resample(rule, closed="right", label="right")
        .agg(agg_spec)
        .dropna(subset=["open", "high", "low", "close"])
    )
    if bars.empty:
        return pd.DataFrame()

    bars.index = bars.index.as_unit("ms")
    vol_arr = bars["vol"].to_numpy(dtype=np.float64)
    bars["spread_pips"] = bars["_weighted_spread"].to_numpy(dtype=np.float64) / np.maximum(vol_arr, 1.0)
    bars = bars.drop(columns=["_weighted_spread"])
    bars["vol"] = bars["vol"].astype(np.int64)
    bars["volume"] = bars["vol"]
    bars["tick_count"] = bars["vol"]
    bars["range_pips"] = (bars["high"] - bars["low"]) / p_size
    bars["body_pips"] = (bars["close"] - bars["open"]).abs() / p_size
    bars["close_time_ms"] = bars.index.asi8.astype(np.int64)
    return _attach_micro_ratios(bars, p_size)


# ==============================================================================
# 2. Discovery Micro-Cache Builder & Segment-Isolated Context Loader
# ==============================================================================
def _disc_micro_cache_dir() -> Path:
    env_dir = os.environ.get("TA_DISC_MICRO_M15_DIR", "").strip()
    if env_dir:
        p = Path(env_dir)
        p.mkdir(parents=True, exist_ok=True)
        return p
    return Path("/tmp") if Path("/tmp").exists() else Path(tempfile.gettempdir())


def _build_week_micro_m15_task(args: Tuple[str, float, int, int, str]) -> Optional[pd.DataFrame]:
    pq_str, ps, raw_wk, stored_wk, era_name = args
    # Hard Holdout isolation assertions
    if era_name == "era_2015_2019" or stored_wk < 1000:
        if 81 <= raw_wk <= 180:
            raise AssertionError(f"Holdout leakage blocked in Micro M15 builder: 15-19 week {raw_wk}")
    if era_name == "era_2021_2026" or stored_wk >= 1000:
        if 101 <= raw_wk <= 200:
            raise AssertionError(f"Holdout leakage blocked in Micro M15 builder: 21-26 week {raw_wk}")

    try:
        ticks = load_ticks(Path(pq_str))
    except Exception as exc:
        print(f"[WARN] Skipping corrupt tick file {pq_str}: {exc}", flush=True)
        return None
    if len(ticks) == 0:
        return None
    bars = build_causal_micro_bars(ticks, timeframe_min=15, pip_size=ps)
    if bars.empty:
        return None
    bars["week_num"] = np.int16(stored_wk)
    return bars


def ensure_disc_micro_m15_cache(
    symbol: str,
    workers: int = 4,
    out_path: Optional[Path] = None,
) -> Path:
    """
    Builds or returns `/tmp/{SYM}_disc_micro_m15.parquet` strictly from Discovery weeks:
      - era_2015_2019: W1..80 (week_num 1..80) + W181..261 (week_num 181..261)
      - era_2021_2026: W1..100 (week_num 1001..1100) + W201..300 (week_num 1201..1300)
    Hard assertion blocks 15-19 W81..180 and 21-26 W101..200.
    """
    sym = symbol.upper()
    if sym not in ACTIVE_14_SYMBOLS and sym not in NEW_FX_SYMBOLS:
        raise ValueError(f"Symbol {sym} is not in ACTIVE_14_SYMBOLS or NEW_FX_SYMBOLS")

    out_pq = Path(out_path) if out_path is not None else (_disc_micro_cache_dir() / f"{sym}_disc_micro_m15.parquet")
    if out_pq.exists():
        return out_pq

    sym_dir = resolve_symbol_vault_dir(sym)
    if sym_dir is None:
        raise FileNotFoundError(f"Cannot locate raw 10yr ticks for {sym} to build Discovery Micro M15 cache")

    ps = float(PIP_SIZES[sym])
    tasks: List[Tuple[str, float, int, int, str]] = []
    era15 = sym_dir / "era_2015_2019"
    for w in list(range(1, 81)) + list(range(181, 262)):
        if 81 <= w <= 180:
            raise AssertionError(f"Holdout leakage blocked in Micro M15 task list: 15-19 week {w}")
        wp = _find_week_file(era15, w)
        if wp is not None:
            tasks.append((str(wp), ps, w, w, "era_2015_2019"))

    era21 = sym_dir / "era_2021_2026"
    for w in list(range(1, 101)) + list(range(201, 301)):
        if 101 <= w <= 200:
            raise AssertionError(f"Holdout leakage blocked in Micro M15 task list: 21-26 week {w}")
        wp = _find_week_file(era21, w)
        if wp is not None:
            tasks.append((str(wp), ps, w, 1000 + w, "era_2021_2026"))

    parts: List[pd.DataFrame] = []
    n_workers = min(max(1, int(workers)), 12)
    if n_workers <= 1:
        for t in tasks:
            res = _build_week_micro_m15_task(t)
            if res is not None and not res.empty:
                parts.append(res)
    else:
        with ProcessPoolExecutor(
            max_workers=n_workers,
            mp_context=mp.get_context("spawn"),
        ) as pool:
            for res in pool.map(_build_week_micro_m15_task, tasks, chunksize=8):
                if res is not None and not res.empty:
                    parts.append(res)

    if not parts:
        raise RuntimeError(f"No Discovery Micro M15 bars built for {sym}")

    full = pd.concat(parts).sort_index()
    if full["week_num"].between(81, 180).any():
        raise AssertionError(f"Holdout leakage detected before writing {out_pq}: 15-19 W81..180 present")
    if full["week_num"].between(1101, 1200).any():
        raise AssertionError(f"Holdout leakage detected before writing {out_pq}: 21-26 W101..200 present")

    out_pq.parent.mkdir(parents=True, exist_ok=True)
    tmp_pq = out_pq.with_suffix(".parquet.tmp")
    full.to_parquet(tmp_pq, compression="zstd")
    tmp_pq.replace(out_pq)
    return out_pq


def _build_micro_segment_context(
    seg_m15: pd.DataFrame,
    symbol: str,
    tf_min: int,
    seg_id: int,
) -> Dict[str, Any]:
    """
    Builds a standard `_build_segment_context` for `tf_min` from an isolated M15
    microstructure DataFrame, and attaches exact associative resampled micro arrays.
    """
    seg = seg_m15.copy()
    if not isinstance(seg.index, pd.DatetimeIndex):
        seg.index = pd.to_datetime(seg["close_time_ms"], unit="ms")
    seg.index = seg.index.as_unit("ms")
    seg = seg.sort_index()
    if "week_num" not in seg.columns:
        seg["week_num"] = np.int16(1)

    ctx = _build_segment_context(seg, symbol, tf_min, seg_id=seg_id, base_tf=15)
    ps = float(ctx["ps"])

    if tf_min == 15:
        bars_micro = _attach_micro_ratios(seg.copy(), ps)
    else:
        bars_micro = resample_micro_bars(seg, tf_min=tf_min, pip_size=ps)
        bars_micro["week_num"] = ctx["wks"]

    if len(bars_micro) != ctx["n"]:
        raise AssertionError(
            f"Micro/OHLC bar count mismatch for {symbol} M{tf_min} seg={seg_id}: "
            f"{len(bars_micro)} vs {ctx['n']}"
        )

    for col in MICRO_ALL_COLS:
        if col in bars_micro.columns:
            arr = bars_micro[col].to_numpy(dtype=np.float64)
            ctx["bars"][col] = arr
            ctx[col] = arr

    ctx["vol"] = bars_micro["vol"].to_numpy(dtype=np.float64)
    ctx["bars"]["vol"] = bars_micro["vol"].to_numpy(dtype=np.int64)
    return ctx


def load_symbol_tf_micro_segments(
    symbol: str,
    tf_min: int,
    workers: int = 4,
    cache_path: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    """
    Loads `/tmp/{SYM}_disc_micro_m15.parquet`, asserts zero Holdout week leakage,
    splits strictly into 4 isolated Discovery segments (`Seg 0..3`) BEFORE resampling
    or computing indicators, and returns segment context dicts for `tf_min`.
    """
    sym = symbol.upper()
    if sym not in ACTIVE_14_SYMBOLS and sym not in NEW_FX_SYMBOLS:
        raise ValueError(f"Symbol {sym} is not in ACTIVE_14_SYMBOLS or NEW_FX_SYMBOLS")

    pq = Path(cache_path) if cache_path is not None else ensure_disc_micro_m15_cache(sym, workers=workers)
    df = pd.read_parquet(pq)
    if df["week_num"].between(81, 180).any():
        raise AssertionError(f"Holdout leakage detected in {pq}: 2015-19 weeks 81..180 present!")
    if df["week_num"].between(1101, 1200).any():
        raise AssertionError(f"Holdout leakage detected in {pq}: 2021-26 weeks 101..200 present!")

    seg_defs = [
        (0, df[df["week_num"] <= 80]),
        (1, df[(df["week_num"] >= 181) & (df["week_num"] <= 261)]),
        (2, df[(df["week_num"] >= 1001) & (df["week_num"] <= 1100)]),
        (3, df[df["week_num"] >= 1201]),
    ]
    out: List[Dict[str, Any]] = []
    for seg_id, seg_df in seg_defs:
        if not seg_df.empty:
            out.append(_build_micro_segment_context(seg_df, sym, tf_min, seg_id=seg_id))
    return out


def build_live_micro_context(
    ticks: np.ndarray,
    symbol: str,
    tf_min: int,
    pip_size: Optional[float] = None,
) -> Optional[Dict[str, Any]]:
    """
    Strictly causal single-pass raw-tick -> M15 micro -> target `tf_min` context builder
    used identically by standalone rendered `.py` strategies (`Strategy.generate_signals`)
    and blind raw-tick Holdout verification.
    """
    if len(ticks) == 0:
        return None
    sym = symbol.upper()
    ps = float(pip_size if pip_size is not None else PIP_SIZES.get(sym, 0.0001))
    m15_micro = build_causal_micro_bars(ticks, timeframe_min=15, pip_size=ps)
    if m15_micro.empty:
        return None
    m15_micro["week_num"] = np.int16(1)
    ctx = _build_micro_segment_context(m15_micro, sym, tf_min=int(tf_min), seg_id=0)
    if ctx["n"] == 0:
        return None
    return ctx


# ==============================================================================
# 3. 6 Microstructure Alpha Families (`MS_01..MS_06`) & Parameter Grids
# ==============================================================================
_MS_MR_EXITS: Tuple[Tuple[str, float, float, int, int], ...] = (
    ("tp_time", 1.5, 3.0, 22, 0),
    ("be_ratchet", 1.5, 3.2, 26, -1),
    ("ratchet_stale", 1.4, 2.8, 22, 0),
    ("ind_exit", 1.6, 3.4, 28, -1),
    ("tp_time", 1.8, 3.8, 34, -1),
)
_MS_SWING_EXITS: Tuple[Tuple[str, float, float, int, int], ...] = (
    ("chandelier_22", 1.6, 4.0, 36, -1),
    ("chandelier_22", 2.0, 5.2, 52, -1),
    ("be_ratchet", 1.7, 3.8, 34, -1),
    ("ind_exit", 1.7, 3.8, 36, -1),
    ("tp_time", 1.9, 4.6, 48, -1),
)


def _expand_ms_grid(
    exits: Sequence[Tuple[str, float, float, int, int]],
    **axes: Sequence[Any],
) -> List[Dict[str, Any]]:
    grid: List[Dict[str, Any]] = []
    for row in cartesian_grid(**axes, _exit=exits):
        ex_m, sl_m, tp_m, mh, rf = row.pop("_exit")
        row["exit_mode"] = ex_m
        row["sl_m"] = sl_m
        row["tp_m"] = tp_m
        row["max_hold"] = mh
        row["roll_flat"] = rf
        row["atr_max"] = 1.80
        row["sizing_mode"] = "atr_norm"
        row["target_risk_usd"] = TARGET_RISK_USD_DEFAULT
        grid.append(row)
    return grid


def build_ms_family_grid(family: str) -> List[Dict[str, Any]]:
    """
    Builds 40-config/TF grids for `MS_01..MS_06` (`40 * 4 TFs * 6 = 960` configs/symbol).
    """
    fam = str(family).upper()
    if fam == "MS_01":
        return _expand_ms_grid(
            _MS_MR_EXITS,
            mode=("abs_rev", "ofi_div"),
            z_th=(1.10, 1.50),
            sess=("all_clean", "lon_ny"),
        )
    if fam == "MS_02":
        return _expand_ms_grid(
            _MS_MR_EXITS,
            mode=("sweep_reclaim", "shock_fade"),
            shock_th=(1.35, 1.75),
            heal_max=(1.10, 1.25),
        )
    if fam == "MS_03":
        return _expand_ms_grid(
            _MS_SWING_EXITS,
            mode=("burst_donchian", "burst_impulse"),
            bz_th=(0.65, 1.25),
            ofi_min=(0.06, 0.16),
        )
    if fam == "MS_04":
        return _expand_ms_grid(
            _MS_MR_EXITS,
            mode=("prev_jump_reclaim", "bar_jump_exhaust"),
            j_th=(0.15, 0.28),
            sk_th=(0.10, 0.22),
        )
    if fam == "MS_05":
        return _expand_ms_grid(
            _MS_SWING_EXITS,
            qa_th=(0.05, 0.14),
            r_th=(44.0, 56.0),
            sess=("all_clean", "lon_ny"),
        )
    if fam == "MS_06":
        return _expand_ms_grid(
            _MS_MR_EXITS,
            vwap_w=(12, 24),
            dev_th=(0.75, 1.25),
            sess=("all_clean", "lon_ny"),
        )
    if fam == "MS_07":
        return _expand_ms_grid(
            _MS_MR_EXITS,
            mode=("hollow_sweep", "hollow_exhaust"),
            kl_z=(0.85, 1.35),
            sess=("all_clean", "lon_ny"),
        )
    if fam == "MS_08":
        return _expand_ms_grid(
            _MS_SWING_EXITS,
            mode=("autocov_flip_brk", "eff_spread_brk"),
            w=(16, 28),
            acc_th=(1.05, 1.25),
        )
    if fam == "MS_09":
        return _expand_ms_grid(
            _MS_SWING_EXITS,
            sm_p=(4, 8),
            ja_z=(-0.15, 0.35),
            r_th=(44.0, 54.0),
        )
    if fam == "MS_10":
        return _expand_ms_grid(
            _MS_SWING_EXITS,
            mode=("anchor_cont", "anchor_retest"),
            win_set=("london", "lon_ny"),
            ofi_th=(0.06, 0.14),
        )
    if fam == "MS_11":
        return _expand_ms_grid(
            _MS_MR_EXITS,
            lb=(12, 24),
            lag=(4, 8),
            sess=("all_clean", "lon_ny"),
        )
    if fam == "MS_12":
        swing_only = tuple((m, sl, tp, mh, -1) for m, sl, tp, mh, _ in _MS_SWING_EXITS)
        return _expand_ms_grid(
            swing_only,
            comp_th=(0.85, 1.05),
            qa_th=(0.05, 0.14),
            h4_mode=("h4_align", "h4_guard"),
        )
    return []


def _causal_session_open_ofi(
    up_ticks: np.ndarray,
    dn_ticks: np.ndarray,
    ipn: np.ndarray,
    idn: np.ndarray,
    s_dates: np.ndarray,
    o_hr: np.ndarray,
    start_hr: int,
    end_hr: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Strictly causal per-session open-window cumulative OFI and intensity anchor."""
    n = len(o_hr)
    open_ofi = np.full(n, np.nan, dtype=np.float64)
    open_px = np.full(n, np.nan, dtype=np.float64)
    ready = np.zeros(n, dtype=bool)
    cur_d = None
    cum_up = 0.0
    cum_dn = 0.0
    cum_ipn = 0.0
    cum_idn = 0.0
    cnt = 0
    for i in range(n):
        d = s_dates[i]
        if d != cur_d:
            cur_d = d
            cum_up = 0.0
            cum_dn = 0.0
            cum_ipn = 0.0
            cum_idn = 0.0
            cnt = 0
        hr = int(o_hr[i])
        if start_hr <= hr <= end_hr:
            cum_up += float(up_ticks[i])
            cum_dn += float(dn_ticks[i])
            cum_ipn += float(ipn[i])
            cum_idn += float(idn[i])
            cnt += 1
        elif hr > end_hr and cnt >= 1:
            open_ofi[i] = (cum_up - cum_dn) / max(cum_up + cum_dn, 1.0)
            open_px[i] = cum_ipn / max(cum_idn, 1e-9)
            ready[i] = True
    return open_ofi, open_px, ready


def _get_micro_arr(ctx: Dict[str, Any], ind: Dict[str, Any], col: str) -> np.ndarray:
    if col in ctx:
        return np.asarray(ctx[col], dtype=np.float64)
    bars = ctx.get("bars")
    if bars is not None and col in bars.columns:
        return bars[col].to_numpy(dtype=np.float64)
    return np.zeros(int(ind["n"]), dtype=np.float64)


def precompute_ms_indicators(
    family: str,
    ctx: Dict[str, Any],
    ind: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Precomputes strictly causal microstructure indicators onto `ind`."""
    fam = str(family).upper()
    out: Dict[str, Any] = {} if ind is None else ind
    ensure_base_ind(ctx, out, htf_keys=HTF_REGIME_KEYS)

    n = int(out["n"])
    if n == 0:
        return out

    o, h, l, c = out["o"], out["h"], out["l"], out["c"]
    ps = float(ctx.get("ps", PIP_SIZES.get(str(ctx.get("symbol", "")).upper(), 0.0001)))
    out["symbol"] = str(ctx.get("symbol", ""))
    out["ps"] = ps
    out["sp"] = np.asarray(ctx["sp"], dtype=np.float64)
    out["c_hr"] = np.asarray(ctx["c_hr"], dtype=np.int8)
    out["fri_close"] = np.asarray(ctx.get("fri_close", np.zeros(n, dtype=np.uint8)), dtype=np.uint8)
    out["week_end"] = np.asarray(ctx.get("week_end", np.zeros(n, dtype=np.uint8)), dtype=np.uint8)
    out["atr_rel"] = np.asarray(ctx.get("atr_rel", np.ones(n, dtype=np.float64)), dtype=np.float64)
    out["er20"] = np.asarray(ctx.get("er20", efficiency_ratio(c, 20)), dtype=np.float64)
    out["atr14_pips"] = out["atr14"] / ps
    out["body_ratio"] = body_ratio(o, h, l, c)
    rng = np.maximum(h - l, 1e-12)
    out["dn_wick"] = (np.minimum(o, c) - l) / rng
    out["up_wick"] = (h - np.maximum(o, c)) / rng
    out["prev_c"] = shift_past(c, 1)
    out["prev_h"] = shift_past(h, 1)
    out["prev_l"] = shift_past(l, 1)

    for key in ("bo", "bh", "bl", "bc", "ao", "ah", "al", "ac"):
        if key in ctx:
            out[key] = np.asarray(ctx[key], dtype=np.float64)
    if "bo" not in out:
        sp_a = out["sp"]
        half_sp = 0.5 * sp_a * ps
        wick_pad = 0.20 * sp_a * ps
        out["bo"], out["bh"], out["bl"], out["bc"] = o - half_sp, h - half_sp, l - half_sp - wick_pad, c - half_sp
        out["ao"], out["ah"], out["al"], out["ac"] = o + half_sp, h + half_sp + wick_pad, l + half_sp, c + half_sp

    for col in (
        "ofi_ratio", "quote_asym", "burst_share", "burst_ticks",
        "jump_share", "rskew", "sp_shock", "sp_heal", "sp_max", "sp_last",
        "up_ticks", "dn_ticks", "up_jump_pips", "dn_jump_pips", "sum_r2",
        "intensity_px_num", "intensity_den", "ivwap_dev_atr", "vol",
    ):
        out[col] = _get_micro_arr(ctx, out, col)

    if fam == "MS_01":
        ofi = out["ofi_ratio"]
        out["ms1_p_ofi"] = shift_past(ofi, 1)
        out["ms1_z_ofi"] = zscore(ofi, 16)
        out["ms1_pz_ofi"] = shift_past(out["ms1_z_ofi"], 1)
        out["ms1_pz_px"] = shift_past(zscore(c, 20), 1)
        out["ms1_sma5"] = sma(c, 5)
        out["ms1_sma20"] = sma(c, 20)
    elif fam == "MS_02":
        out["ms2_p_shock"] = shift_past(out["sp_shock"], 1)
        out["ms2_p_sp_max"] = shift_past(out["sp_max"], 1)
        dh12, dl12 = donchian_prev(h, l, 12)
        out["ms2_dh12"] = dh12
        out["ms2_dl12"] = dl12
        out["ms2_sma12"] = sma(c, 12)
        out["ms2_e20"] = ema(c, 20)
        out["ms2_z_px"] = zscore(c, 20)
    elif fam == "MS_03":
        bs = out["burst_share"]
        out["ms3_z_burst"] = zscore(bs, 24)
        out["ms3_vol_rel"] = out["vol"] / np.maximum(sma(out["vol"], 24), 1.0)
        dh14, dl14 = donchian_prev(h, l, 14)
        out["ms3_dh14"] = dh14
        out["ms3_dl14"] = dl14
        out["ms3_e21"] = ema(c, 21)
    elif fam == "MS_04":
        out["ms4_p_jump"] = shift_past(out["jump_share"], 1)
        out["ms4_p_rskew"] = shift_past(out["rskew"], 1)
        out["ms4_z_px"] = zscore(c, 20)
        out["ms4_sma20"] = sma(c, 20)
    elif fam == "MS_05":
        qa = out["quote_asym"]
        out["ms5_p_qa"] = shift_past(qa, 1)
        out["ms5_e12"] = ema(c, 12)
        out["ms5_e36"] = ema(c, 36)
        r5 = rsi(c, 5)
        out["ms5_r5"] = r5
        out["ms5_pr5"] = shift_past(r5, 1)
    elif fam == "MS_06":
        ipn = out["intensity_px_num"]
        idn = out["intensity_den"]
        atr_safe = np.maximum(out["atr14"], ps)
        for w in (12, 24):
            num_w = sma(ipn, w)
            den_w = np.maximum(sma(idn, w), 1e-9)
            riv = num_w / den_w
            dev = np.where(np.isfinite(riv) & np.isfinite(atr_safe), (c - riv) / atr_safe, np.nan)
            out[f"ms6_riv_{w}"] = riv
            out[f"ms6_dev_{w}"] = dev
            out[f"ms6_pdev_{w}"] = shift_past(dev, 1)
    elif fam == "MS_07":
        net_ticks = np.maximum(np.abs(out["up_ticks"] - out["dn_ticks"]), 5.0)
        kl = (np.abs(c - o) / ps) / net_ticks
        z_kl = zscore(kl, 24)
        out["ms7_z_kl"] = z_kl
        out["ms7_pz_kl"] = shift_past(z_kl, 1)
        out["ms7_z_px"] = zscore(c, 20)
        out["ms7_pz_px"] = shift_past(out["ms7_z_px"], 1)
        dh20, dl20 = donchian_prev(h, l, 20)
        out["ms7_dh20"] = dh20
        out["ms7_dl20"] = dl20
        out["ms7_pdh20"] = shift_past(dh20, 1)
        out["ms7_pdl20"] = shift_past(dl20, 1)
        out["ms7_sma20"] = sma(c, 20)
    elif fam == "MS_08":
        r_bar = (c - out["prev_c"]) / ps
        pr_bar = shift_past(r_bar, 1)
        prod_r = r_bar * pr_bar
        for w in (16, 28):
            cov1 = sma(prod_r, w) - sma(r_bar, w) * sma(pr_bar, w)
            out[f"ms8_cov_{w}"] = cov1
            out[f"ms8_pcov_{w}"] = shift_past(cov1, 1)
            out[f"ms8_reff_{w}"] = 2.0 * np.sqrt(np.maximum(-cov1, 0.0))
        out["ms8_vol_acc"] = sma(out["vol"], 3) / np.maximum(sma(out["vol"], 24), 1.0)
        dh14, dl14 = donchian_prev(h, l, 14)
        out["ms8_dh14"] = dh14
        out["ms8_dl14"] = dl14
        out["ms8_e21"] = ema(c, 21)
    elif fam == "MS_09":
        uj = out["up_jump_pips"]
        dj = out["dn_jump_pips"]
        ja = (uj - dj) / np.maximum(uj + dj, 0.5)
        for sm_p in (4, 8):
            z_ja = zscore(ema(ja, sm_p), 24)
            out[f"ms9_zja_{sm_p}"] = z_ja
            out[f"ms9_pzja_{sm_p}"] = shift_past(z_ja, 1)
        out["ms9_e12"] = ema(c, 12)
        out["ms9_e36"] = ema(c, 36)
        r5 = rsi(c, 5)
        out["ms9_r5"] = r5
        out["ms9_pr5"] = shift_past(r5, 1)
    elif fam == "MS_10":
        bars_df = ctx.get("bars")
        if bars_df is None or not isinstance(bars_df.index, pd.DatetimeIndex):
            ts_ms = np.asarray(ctx.get("cm", np.arange(n, dtype=np.int64) * 3_600_000), dtype=np.int64)
            bars_df = pd.DataFrame(index=pd.to_datetime(ts_ms, unit="ms").as_unit("ms"))
        s_dates = get_session_dates(bars_df, timeframe_min=int(out["tf"]))
        lon_ofi, lon_px, lon_ok = _causal_session_open_ofi(
            out["up_ticks"], out["dn_ticks"], out["intensity_px_num"], out["intensity_den"],
            s_dates, out["o_hr"], 6, 9,
        )
        ny_ofi, ny_px, ny_ok = _causal_session_open_ofi(
            out["up_ticks"], out["dn_ticks"], out["intensity_px_num"], out["intensity_den"],
            s_dates, out["o_hr"], 12, 15,
        )
        out["ms10_lon_ofi"], out["ms10_lon_px"], out["ms10_lon_ok"] = lon_ofi, lon_px, lon_ok
        out["ms10_ny_ofi"], out["ms10_ny_px"], out["ms10_ny_ok"] = ny_ofi, ny_px, ny_ok
        out["ms10_vol_rel"] = out["vol"] / np.maximum(sma(out["vol"], 24), 1.0)
    elif fam == "MS_11":
        dt_t = out["up_ticks"] - out["dn_ticks"]
        tot_t = out["up_ticks"] + out["dn_ticks"]
        cvd_flow = sma(dt_t, 6) / np.maximum(sma(tot_t, 6), 1.0)
        cvd_z = zscore(sma(dt_t, 6), 24)
        out["ms11_cvd_flow"] = cvd_flow
        out["ms11_pcvd_flow"] = shift_past(cvd_flow, 1)
        out["ms11_cvd_z"] = cvd_z
        for lag in (4, 8):
            out[f"ms11_cvd_z_lag_{lag}"] = shift_past(cvd_z, lag)
        for lb in (12, 24):
            dh_lb, dl_lb = donchian_prev(h, l, lb)
            out[f"ms11_dh_{lb}"] = dh_lb
            out[f"ms11_dl_{lb}"] = dl_lb
        out["ms11_z_px"] = zscore(c, 20)
        out["ms11_sma20"] = sma(c, 20)
    elif fam == "MS_12":
        rv_comp = sma(out["sum_r2"], 6) / np.maximum(sma(out["sum_r2"], 30), 1e-9)
        sp_comp = sma(out["sp_shock"], 6) / np.maximum(sma(out["sp_shock"], 30), 1e-9)
        out["ms12_prv_comp"] = shift_past(rv_comp, 1)
        out["ms12_psp_comp"] = shift_past(sp_comp, 1)
        out["ms12_burst_z"] = zscore(out["burst_share"], 24)
        out["ms12_vol_rel"] = out["vol"] / np.maximum(sma(out["vol"], 24), 1.0)
        dh10, dl10 = donchian_prev(h, l, 10)
        out["ms12_dh10"] = dh10
        out["ms12_dl10"] = dl10
        out["ms12_e21"] = ema(c, 21)

    return out


def _signals_ms01(ind: Dict[str, Any], params: Dict[str, Any], base_ok: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    o, c, l, h = ind["o"], ind["c"], ind["l"], ind["h"]
    ibs = ind["ibs"]
    sess_ok = session_mask(ind["o_hr"], str(params.get("sess", "all_clean")))
    ofi = ind["ofi_ratio"]
    p_ofi = ind["ms1_p_ofi"]
    z_ofi = ind["ms1_z_ofi"]
    pz_ofi = ind["ms1_pz_ofi"]
    pz_px = ind["ms1_pz_px"]
    sma5 = ind["ms1_sma5"]
    sma20 = ind["ms1_sma20"]
    z_th = float(params["z_th"])
    mode = str(params.get("mode", "abs_rev"))

    valid = np.isfinite(ofi) & np.isfinite(p_ofi) & np.isfinite(pz_ofi) & np.isfinite(pz_px) & np.isfinite(ibs)
    if mode == "abs_rev":
        sig_l = (
            base_ok & sess_ok & valid
            & (pz_ofi <= -z_th) & (pz_px <= -0.65)
            & (ofi > p_ofi) & (c > o) & (ibs >= 0.54)
            & ind["h4_not_strong_bear"]
        )
        sig_s = (
            base_ok & sess_ok & valid
            & (pz_ofi >= z_th) & (pz_px >= 0.65)
            & (ofi < p_ofi) & (c < o) & (ibs <= 0.46)
            & ind["h4_not_strong_bull"]
        )
    else:
        sweep_l = np.isfinite(ind["prev_l"]) & (l <= ind["prev_l"]) | (np.isfinite(sma5) & (c < sma5))
        sweep_s = np.isfinite(ind["prev_h"]) & (h >= ind["prev_h"]) | (np.isfinite(sma5) & (c > sma5))
        sig_l = (
            base_ok & sess_ok & valid & sweep_l
            & (pz_px <= -0.45) & (ofi > 0.0) & (ofi > p_ofi + 0.05)
            & (c > o) & (ibs >= 0.52) & ind["h4_not_strong_bear"]
        )
        sig_s = (
            base_ok & sess_ok & valid & sweep_s
            & (pz_px >= 0.45) & (ofi < 0.0) & (ofi < p_ofi - 0.05)
            & (c < o) & (ibs <= 0.48) & ind["h4_not_strong_bull"]
        )

    el = (np.isfinite(z_ofi) & (z_ofi >= 0.50) | (np.isfinite(sma20) & (c >= sma20))).astype(np.uint8)
    ex_s = (np.isfinite(z_ofi) & (z_ofi <= -0.50) | (np.isfinite(sma20) & (c <= sma20))).astype(np.uint8)
    return sig_l, sig_s, el, ex_s


def _signals_ms02(ind: Dict[str, Any], params: Dict[str, Any], base_ok: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    o, h, l, c = ind["o"], ind["h"], ind["l"], ind["c"]
    ibs = ind["ibs"]
    sp_shock = ind["sp_shock"]
    p_shock = ind["ms2_p_shock"]
    sp_heal = ind["sp_heal"]
    sp_max = ind["sp_max"]
    p_sp_max = ind["ms2_p_sp_max"]
    sp_last = ind["sp_last"]
    shock_th = float(params["shock_th"])
    heal_max = float(params["heal_max"])
    mode = str(params.get("mode", "sweep_reclaim"))

    shock_peak = np.where(np.isfinite(p_shock), np.maximum(sp_shock, p_shock), sp_shock)
    peak_sp_max = np.where(np.isfinite(p_sp_max), np.maximum(sp_max, p_sp_max), sp_max)
    micro_gate = (
        np.isfinite(shock_peak) & np.isfinite(sp_heal)
        & (shock_peak >= shock_th)
        & (sp_heal <= heal_max)
        & (sp_last <= peak_sp_max * 0.85)
    )

    if mode == "sweep_reclaim":
        pl = ind["prev_l"]
        ph = ind["prev_h"]
        dl12 = ind["ms2_dl12"]
        dh12 = ind["ms2_dh12"]
        lvl_l = np.where(np.isfinite(dl12), np.minimum(pl, dl12), pl)
        lvl_s = np.where(np.isfinite(dh12), np.maximum(ph, dh12), ph)
        sig_l = (
            base_ok & micro_gate & np.isfinite(lvl_l)
            & (l < lvl_l) & (c > lvl_l) & (c > o) & (ibs >= 0.52)
            & ind["h4_not_strong_bear"]
        )
        sig_s = (
            base_ok & micro_gate & np.isfinite(lvl_s)
            & (h > lvl_s) & (c < lvl_s) & (c < o) & (ibs <= 0.48)
            & ind["h4_not_strong_bull"]
        )
    else:
        z_px = ind["ms2_z_px"]
        sm12 = ind["ms2_sma12"]
        sig_l = (
            base_ok & micro_gate & np.isfinite(z_px) & np.isfinite(sm12)
            & (z_px <= -0.55) & (c <= sm12) & (c > o) & (ibs >= 0.55)
            & ((ind["dn_wick"] >= 0.22) | (ind["body_ratio"] >= 0.40))
            & ind["h4_not_strong_bear"]
        )
        sig_s = (
            base_ok & micro_gate & np.isfinite(z_px) & np.isfinite(sm12)
            & (z_px >= 0.55) & (c >= sm12) & (c < o) & (ibs <= 0.45)
            & ((ind["up_wick"] >= 0.22) | (ind["body_ratio"] >= 0.40))
            & ind["h4_not_strong_bull"]
        )

    e20 = ind["ms2_e20"]
    el = (np.isfinite(e20) & (c >= e20)).astype(np.uint8)
    ex_s = (np.isfinite(e20) & (c <= e20)).astype(np.uint8)
    return sig_l, sig_s, el, ex_s


def _signals_ms03(ind: Dict[str, Any], params: Dict[str, Any], base_ok: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    o, c = ind["o"], ind["c"]
    ibs = ind["ibs"]
    br = ind["body_ratio"]
    ofi = ind["ofi_ratio"]
    bt = ind["burst_ticks"]
    z_burst = ind["ms3_z_burst"]
    vol_rel = ind["ms3_vol_rel"]
    dh14 = ind["ms3_dh14"]
    dl14 = ind["ms3_dl14"]
    e21 = ind["ms3_e21"]
    pc = ind["prev_c"]
    bz_th = float(params["bz_th"])
    ofi_min = float(params["ofi_min"])
    mode = str(params.get("mode", "burst_donchian"))

    burst_ok = (bt > 0.0) & np.isfinite(z_burst) & ((z_burst >= bz_th) | (np.isfinite(vol_rel) & (vol_rel >= 1.35)))
    if mode == "burst_donchian":
        sig_l = (
            base_ok & burst_ok & np.isfinite(dh14) & np.isfinite(pc)
            & (pc <= dh14) & (c > dh14)
            & (ofi >= ofi_min) & (br >= 0.42) & ind["h4_bull"]
        )
        sig_s = (
            base_ok & burst_ok & np.isfinite(dl14) & np.isfinite(pc)
            & (pc >= dl14) & (c < dl14)
            & (ofi <= -ofi_min) & (br >= 0.42) & ind["h4_bear"]
        )
    else:
        sig_l = (
            base_ok & burst_ok & np.isfinite(e21)
            & (c > e21) & (c > o) & (ibs >= 0.58)
            & (ofi >= ofi_min) & (br >= 0.45) & (ind["er20"] >= 0.20) & ind["h4_bull"]
        )
        sig_s = (
            base_ok & burst_ok & np.isfinite(e21)
            & (c < e21) & (c < o) & (ibs <= 0.42)
            & (ofi <= -ofi_min) & (br >= 0.45) & (ind["er20"] >= 0.20) & ind["h4_bear"]
        )

    el = (np.isfinite(e21) & (c < e21)).astype(np.uint8)
    ex_s = (np.isfinite(e21) & (c > e21)).astype(np.uint8)
    return sig_l, sig_s, el, ex_s


def _signals_ms04(ind: Dict[str, Any], params: Dict[str, Any], base_ok: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    o, c = ind["o"], ind["c"]
    ibs = ind["ibs"]
    js = ind["jump_share"]
    p_js = ind["ms4_p_jump"]
    rsk = ind["rskew"]
    p_rsk = ind["ms4_p_rskew"]
    z_px = ind["ms4_z_px"]
    sm20 = ind["ms4_sma20"]
    j_th = float(params["j_th"])
    sk_th = float(params["sk_th"])
    mode = str(params.get("mode", "prev_jump_reclaim"))

    if mode == "prev_jump_reclaim":
        valid = np.isfinite(p_js) & np.isfinite(p_rsk) & np.isfinite(rsk)
        sig_l = (
            base_ok & valid
            & (p_js >= j_th) & (p_rsk <= -sk_th) & (rsk > p_rsk)
            & (c > o) & (ibs >= 0.52) & ind["h4_not_strong_bear"]
        )
        sig_s = (
            base_ok & valid
            & (p_js >= j_th) & (p_rsk >= sk_th) & (rsk < p_rsk)
            & (c < o) & (ibs <= 0.48) & ind["h4_not_strong_bull"]
        )
    else:
        valid = np.isfinite(js) & np.isfinite(rsk) & np.isfinite(z_px)
        sig_l = (
            base_ok & valid
            & (js >= j_th) & (rsk <= -sk_th) & (z_px <= -0.55)
            & (c > o) & (ibs >= 0.55) & ind["h4_not_strong_bear"]
        )
        sig_s = (
            base_ok & valid
            & (js >= j_th) & (rsk >= sk_th) & (z_px >= 0.55)
            & (c < o) & (ibs <= 0.45) & ind["h4_not_strong_bull"]
        )

    el = (np.isfinite(sm20) & (c >= sm20)).astype(np.uint8)
    ex_s = (np.isfinite(sm20) & (c <= sm20)).astype(np.uint8)
    return sig_l, sig_s, el, ex_s


def _signals_ms05(ind: Dict[str, Any], params: Dict[str, Any], base_ok: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    o, c = ind["o"], ind["c"]
    ibs = ind["ibs"]
    sess_ok = session_mask(ind["o_hr"], str(params.get("sess", "all_clean")))
    qa = ind["quote_asym"]
    p_qa = ind["ms5_p_qa"]
    e12 = ind["ms5_e12"]
    e36 = ind["ms5_e36"]
    r5 = ind["ms5_r5"]
    pr5 = ind["ms5_pr5"]
    qa_th = float(params["qa_th"])
    r_th = float(params["r_th"])

    valid = np.isfinite(qa) & np.isfinite(p_qa) & np.isfinite(e36) & np.isfinite(r5) & np.isfinite(pr5)
    sig_l = (
        base_ok & sess_ok & valid
        & (e12 > e36) & ind["h4_bull"]
        & (pr5 <= r_th) & (r5 > pr5)
        & (qa >= qa_th) & (qa > p_qa)
        & (c > o) & (ibs >= 0.52)
    )
    sig_s = (
        base_ok & sess_ok & valid
        & (e12 < e36) & ind["h4_bear"]
        & (pr5 >= (100.0 - r_th)) & (r5 < pr5)
        & (qa <= -qa_th) & (qa < p_qa)
        & (c < o) & (ibs <= 0.48)
    )
    el = (np.isfinite(e36) & (c < e36)).astype(np.uint8)
    ex_s = (np.isfinite(e36) & (c > e36)).astype(np.uint8)
    return sig_l, sig_s, el, ex_s


def _signals_ms06(ind: Dict[str, Any], params: Dict[str, Any], base_ok: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    o, c = ind["o"], ind["c"]
    ibs = ind["ibs"]
    sess_ok = session_mask(ind["o_hr"], str(params.get("sess", "all_clean")))
    w = int(params.get("vwap_w", 12))
    dev_th = float(params["dev_th"])
    riv = ind[f"ms6_riv_{w}"]
    dev = ind[f"ms6_dev_{w}"]
    pdev = ind[f"ms6_pdev_{w}"]
    bar_dev = ind["ivwap_dev_atr"]

    valid = np.isfinite(dev) & np.isfinite(pdev) & np.isfinite(bar_dev) & np.isfinite(riv)
    sig_l = (
        base_ok & sess_ok & valid
        & (pdev <= -dev_th) & (dev > pdev) & (bar_dev >= -0.05)
        & (c > o) & (ibs >= 0.53) & ind["h4_not_strong_bear"]
    )
    sig_s = (
        base_ok & sess_ok & valid
        & (pdev >= dev_th) & (dev < pdev) & (bar_dev <= 0.05)
        & (c < o) & (ibs <= 0.47) & ind["h4_not_strong_bull"]
    )
    el = (np.isfinite(riv) & (c >= riv)).astype(np.uint8)
    ex_s = (np.isfinite(riv) & (c <= riv)).astype(np.uint8)
    return sig_l, sig_s, el, ex_s


def _signals_ms07(ind: Dict[str, Any], params: Dict[str, Any], base_ok: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    o, h, l, c = ind["o"], ind["h"], ind["l"], ind["c"]
    ibs = ind["ibs"]
    sess_ok = session_mask(ind["o_hr"], str(params.get("sess", "all_clean")))
    z_kl = ind["ms7_z_kl"]
    pz_kl = ind["ms7_pz_kl"]
    pz_px = ind["ms7_pz_px"]
    dh20 = ind["ms7_dh20"]
    dl20 = ind["ms7_dl20"]
    sm20 = ind["ms7_sma20"]
    kl_z = float(params["kl_z"])
    mode = str(params.get("mode", "hollow_sweep"))

    if mode == "hollow_sweep":
        kl_hi = np.where(np.isfinite(pz_kl), np.maximum(z_kl, pz_kl), z_kl)
        p_dh20 = ind["ms7_pdh20"]
        p_dl20 = ind["ms7_pdl20"]
        sweep_l = (
            (np.isfinite(dl20) & (l < dl20) & (c > dl20))
            | (np.isfinite(p_dl20) & np.isfinite(ind["prev_l"]) & (ind["prev_l"] < p_dl20) & (c > p_dl20))
        )
        sweep_s = (
            (np.isfinite(dh20) & (h > dh20) & (c < dh20))
            | (np.isfinite(p_dh20) & np.isfinite(ind["prev_h"]) & (ind["prev_h"] > p_dh20) & (c < p_dh20))
        )
        sig_l = base_ok & sess_ok & np.isfinite(kl_hi) & (kl_hi >= kl_z) & sweep_l & (c > o) & (ibs >= 0.54) & ind["h4_not_strong_bear"]
        sig_s = base_ok & sess_ok & np.isfinite(kl_hi) & (kl_hi >= kl_z) & sweep_s & (c < o) & (ibs <= 0.46) & ind["h4_not_strong_bull"]
    else:
        valid = np.isfinite(pz_kl) & np.isfinite(pz_px) & np.isfinite(ind["prev_c"])
        sig_l = (
            base_ok & sess_ok & valid
            & (pz_kl >= kl_z) & (pz_px <= -0.65)
            & (c > o) & (ibs >= 0.54) & ind["h4_not_strong_bear"]
        )
        sig_s = (
            base_ok & sess_ok & valid
            & (pz_kl >= kl_z) & (pz_px >= 0.65)
            & (c < o) & (ibs <= 0.46) & ind["h4_not_strong_bull"]
        )

    el = (np.isfinite(sm20) & (c >= sm20)).astype(np.uint8)
    ex_s = (np.isfinite(sm20) & (c <= sm20)).astype(np.uint8)
    return sig_l, sig_s, el, ex_s


def _signals_ms08(ind: Dict[str, Any], params: Dict[str, Any], base_ok: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    o, c = ind["o"], ind["c"]
    ibs = ind["ibs"]
    ofi = ind["ofi_ratio"]
    br = ind["body_ratio"]
    pc = ind["prev_c"]
    w = int(params.get("w", 16))
    acc_th = float(params["acc_th"])
    mode = str(params.get("mode", "autocov_flip_brk"))

    cov1 = ind[f"ms8_cov_{w}"]
    pcov1 = ind[f"ms8_pcov_{w}"]
    reff = ind[f"ms8_reff_{w}"]
    vol_acc = ind["ms8_vol_acc"]
    dh14, dl14 = ind["ms8_dh14"], ind["ms8_dl14"]
    e21 = ind["ms8_e21"]

    acc_ok = np.isfinite(vol_acc) & (vol_acc >= acc_th)
    if mode == "autocov_flip_brk":
        cov_ok = np.isfinite(cov1) & np.isfinite(pcov1) & (pcov1 < 0.0) & (cov1 > pcov1)
        sig_l = (
            base_ok & acc_ok & cov_ok & np.isfinite(dh14) & np.isfinite(pc)
            & (pc <= dh14) & (c > dh14) & (ofi >= 0.03) & (br >= 0.40) & ind["h4_bull"]
        )
        sig_s = (
            base_ok & acc_ok & cov_ok & np.isfinite(dl14) & np.isfinite(pc)
            & (pc >= dl14) & (c < dl14) & (ofi <= -0.03) & (br >= 0.40) & ind["h4_bear"]
        )
    else:
        eff_ok = np.isfinite(reff) & (reff <= 1.25 * np.maximum(ind["atr14_pips"], 1.0))
        sig_l = (
            base_ok & acc_ok & eff_ok & np.isfinite(e21)
            & (c > e21) & (c > o) & (ibs >= 0.56) & (ofi >= 0.05) & ind["h4_bull"]
        )
        sig_s = (
            base_ok & acc_ok & eff_ok & np.isfinite(e21)
            & (c < e21) & (c < o) & (ibs <= 0.44) & (ofi <= -0.05) & ind["h4_bear"]
        )

    el = (np.isfinite(e21) & (c < e21)).astype(np.uint8)
    ex_s = (np.isfinite(e21) & (c > e21)).astype(np.uint8)
    return sig_l, sig_s, el, ex_s


def _signals_ms09(ind: Dict[str, Any], params: Dict[str, Any], base_ok: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    o, c = ind["o"], ind["c"]
    ibs = ind["ibs"]
    sm_p = int(params.get("sm_p", 4))
    ja_z = float(params["ja_z"])
    r_th = float(params["r_th"])

    z_ja = ind[f"ms9_zja_{sm_p}"]
    pz_ja = ind[f"ms9_pzja_{sm_p}"]
    e12, e36 = ind["ms9_e12"], ind["ms9_e36"]
    r5, pr5 = ind["ms9_r5"], ind["ms9_pr5"]

    valid = np.isfinite(z_ja) & np.isfinite(pz_ja) & np.isfinite(e36) & np.isfinite(r5) & np.isfinite(pr5)
    sig_l = (
        base_ok & valid
        & (e12 > e36) & ind["h4_bull"]
        & (pr5 <= r_th) & (r5 > pr5)
        & (z_ja > pz_ja) & (z_ja >= ja_z)
        & (c > o) & (ibs >= 0.52)
    )
    sig_s = (
        base_ok & valid
        & (e12 < e36) & ind["h4_bear"]
        & (pr5 >= (100.0 - r_th)) & (r5 < pr5)
        & (z_ja < pz_ja) & (z_ja <= -ja_z)
        & (c < o) & (ibs <= 0.48)
    )
    el = (np.isfinite(e36) & (c < e36)).astype(np.uint8)
    ex_s = (np.isfinite(e36) & (c > e36)).astype(np.uint8)
    return sig_l, sig_s, el, ex_s


def _signals_ms10(ind: Dict[str, Any], params: Dict[str, Any], base_ok: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    o, h, l, c = ind["o"], ind["h"], ind["l"], ind["c"]
    ibs = ind["ibs"]
    atr14 = ind["atr14"]
    ofi = ind["ofi_ratio"]
    ofi_th = float(params["ofi_th"])
    mode = str(params.get("mode", "anchor_cont"))
    win_set = str(params.get("win_set", "london"))

    lon_ok = ind["ms10_lon_ok"]
    ny_ok = ind["ms10_ny_ok"]
    if win_set == "london":
        use_ok = lon_ok
        open_ofi = ind["ms10_lon_ofi"]
        open_px = ind["ms10_lon_px"]
    else:
        use_ny = ny_ok
        use_ok = lon_ok | use_ny
        open_ofi = np.where(use_ny, ind["ms10_ny_ofi"], ind["ms10_lon_ofi"])
        open_px = np.where(use_ny, ind["ms10_ny_px"], ind["ms10_lon_px"])

    burst_anchor = np.isfinite(ind["ms10_vol_rel"]) & ((ind["ms10_vol_rel"] >= 0.85) | (ind["burst_ticks"] > 0.0))
    valid = use_ok & burst_anchor & np.isfinite(open_ofi) & np.isfinite(open_px) & np.isfinite(atr14)

    if mode == "anchor_cont":
        sig_l = (
            base_ok & valid
            & (open_ofi >= ofi_th) & (c > open_px) & (ofi >= 0.0)
            & (c > o) & (ibs >= 0.54) & ind["h4_not_strong_bear"]
        )
        sig_s = (
            base_ok & valid
            & (open_ofi <= -ofi_th) & (c < open_px) & (ofi <= 0.0)
            & (c < o) & (ibs <= 0.46) & ind["h4_not_strong_bull"]
        )
    else:
        sig_l = (
            base_ok & valid
            & (open_ofi >= ofi_th) & (l <= open_px + 0.35 * atr14) & (c > open_px)
            & (c > o) & (ibs >= 0.52) & ind["h4_not_strong_bear"]
        )
        sig_s = (
            base_ok & valid
            & (open_ofi <= -ofi_th) & (h >= open_px - 0.35 * atr14) & (c < open_px)
            & (c < o) & (ibs <= 0.48) & ind["h4_not_strong_bull"]
        )

    el = (np.isfinite(open_px) & (c < open_px)).astype(np.uint8)
    ex_s = (np.isfinite(open_px) & (c > open_px)).astype(np.uint8)
    return sig_l, sig_s, el, ex_s


def _signals_ms11(ind: Dict[str, Any], params: Dict[str, Any], base_ok: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    o, h, l, c = ind["o"], ind["h"], ind["l"], ind["c"]
    ibs = ind["ibs"]
    sess_ok = session_mask(ind["o_hr"], str(params.get("sess", "all_clean")))
    lb = int(params.get("lb", 12))
    lag = int(params.get("lag", 4))

    cvd_flow = ind["ms11_cvd_flow"]
    pcvd_flow = ind["ms11_pcvd_flow"]
    cvd_z = ind["ms11_cvd_z"]
    cvd_z_lag = ind[f"ms11_cvd_z_lag_{lag}"]
    dh_lb = ind[f"ms11_dh_{lb}"]
    dl_lb = ind[f"ms11_dl_{lb}"]
    z_px = ind["ms11_z_px"]
    sm20 = ind["ms11_sma20"]

    valid = (
        np.isfinite(cvd_flow) & np.isfinite(pcvd_flow)
        & np.isfinite(cvd_z) & np.isfinite(cvd_z_lag)
        & np.isfinite(dh_lb) & np.isfinite(dl_lb) & np.isfinite(z_px)
    )
    sig_l = (
        base_ok & sess_ok & valid
        & (l <= dl_lb) & (z_px <= -0.45)
        & (cvd_z > cvd_z_lag) & (cvd_flow > pcvd_flow) & (ind["ofi_ratio"] > 0.0)
        & (c > o) & (ibs >= 0.53) & ind["h4_not_strong_bear"]
    )
    sig_s = (
        base_ok & sess_ok & valid
        & (h >= dh_lb) & (z_px >= 0.45)
        & (cvd_z < cvd_z_lag) & (cvd_flow < pcvd_flow) & (ind["ofi_ratio"] < 0.0)
        & (c < o) & (ibs <= 0.47) & ind["h4_not_strong_bull"]
    )
    el = (np.isfinite(sm20) & (c >= sm20)).astype(np.uint8)
    ex_s = (np.isfinite(sm20) & (c <= sm20)).astype(np.uint8)
    return sig_l, sig_s, el, ex_s


def _signals_ms12(ind: Dict[str, Any], params: Dict[str, Any], base_ok: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    o, c = ind["o"], ind["c"]
    ibs = ind["ibs"]
    comp_th = float(params["comp_th"])
    qa_th = float(params["qa_th"])
    h4_mode = str(params.get("h4_mode", "h4_align"))

    prv_c = ind["ms12_prv_comp"]
    psp_c = ind["ms12_psp_comp"]
    bz = ind["ms12_burst_z"]
    vr = ind["ms12_vol_rel"]
    dh10, dl10 = ind["ms12_dh10"], ind["ms12_dl10"]
    e21 = ind["ms12_e21"]
    qa = ind["quote_asym"]

    comp_ok = np.isfinite(prv_c) & np.isfinite(psp_c) & (prv_c <= comp_th) & (psp_c <= 1.05)
    ignite = (ind["burst_ticks"] > 0.0) & (
        (np.isfinite(bz) & (bz >= 0.45)) | (np.isfinite(vr) & (vr >= 1.15))
    )
    reg_l = ind["h4_bull"] if h4_mode == "h4_align" else ind["h4_not_strong_bear"]
    reg_s = ind["h4_bear"] if h4_mode == "h4_align" else ind["h4_not_strong_bull"]

    sig_l = (
        base_ok & comp_ok & ignite & np.isfinite(dh10) & np.isfinite(qa)
        & (qa >= qa_th) & (c > dh10) & (c > o) & (ibs >= 0.54) & reg_l
    )
    sig_s = (
        base_ok & comp_ok & ignite & np.isfinite(dl10) & np.isfinite(qa)
        & (qa <= -qa_th) & (c < dl10) & (c < o) & (ibs <= 0.46) & reg_s
    )
    el = (np.isfinite(e21) & (c < e21)).astype(np.uint8)
    ex_s = (np.isfinite(e21) & (c > e21)).astype(np.uint8)
    return sig_l, sig_s, el, ex_s


_MS_SIGNAL_MAP: Dict[str, Callable] = {
    "MS_01": _signals_ms01,
    "MS_02": _signals_ms02,
    "MS_03": _signals_ms03,
    "MS_04": _signals_ms04,
    "MS_05": _signals_ms05,
    "MS_06": _signals_ms06,
    "MS_07": _signals_ms07,
    "MS_08": _signals_ms08,
    "MS_09": _signals_ms09,
    "MS_10": _signals_ms10,
    "MS_11": _signals_ms11,
    "MS_12": _signals_ms12,
}


def compute_ms_raw_entries(
    family: str,
    ind: Dict[str, Any],
    params: Dict[str, Any],
    max_sp: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Computes causal entry signals and indicator-exit masks for `MS_01..MS_06`."""
    fam = str(family).upper()
    n = int(ind.get("n", len(ind.get("c", []))))
    if n == 0 or fam not in _MS_SIGNAL_MAP:
        sl, ss, el, exs = build_empty_signals(n)
        return np.zeros(n, dtype=np.int8), el, exs, 0

    atr14_p = ind["atr14_pips"]
    o_hr = ind["o_hr"]
    c_hr = ind["c_hr"]
    sp = ind["sp"]
    amax = float(params.get("atr_max", 1.80))
    max_sl_p = 220.0 if params.get("sizing_mode") == "atr_norm" else max_sl_pips_for_symbol(
        ind.get("symbol", ""), max_risk_usd=float(params.get("risk_usd", TARGET_RISK_USD_DEFAULT))
    )
    sl_m_f = float(params.get("sl_m", 1.5))
    idx_ok = np.arange(n, dtype=np.int64) >= 24

    base_ok = (
        idx_ok
        & np.isfinite(atr14_p)
        & (atr14_p > 0.0)
        & (ind["atr_rel"] <= amax)
        & (atr14_p * sl_m_f <= max_sl_p * 1.85)
        & (c_hr < 20)
        & (o_hr < 20)
        & (sp <= float(max_sp))
    )
    sig_l, sig_s, el, ex_s = dispatch_family_signals(fam, ind, params, base_ok, _MS_SIGNAL_MAP)
    es = np.zeros(n, dtype=np.int8)
    es[sig_l] = 1
    es[sig_s] = -1
    return es, el, ex_s, int(np.count_nonzero(es))


def compute_ms_signals(
    family: str,
    ind: Dict[str, Any],
    params: Dict[str, Any],
    max_sp: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Computes full lifecycle non-overlapping signals `(sigs, sl_arr, tp_arr, raw_cnt)`."""
    es, el, ex_s, cnt = compute_ms_raw_entries(family, ind, params, max_sp)
    n = int(ind["n"])
    if n == 0:
        empty_f = np.empty(0, dtype=np.float64)
        return np.empty(0, dtype=np.int8), empty_f, empty_f, 0

    prof = apply_exit_profile(
        params,
        default_sl=1.6,
        default_tp=3.6,
        default_hold=30,
        default_atr_max=1.80,
        default_roll_flat=-1,
        default_cooldown=0,
    )
    el_use, ex_use, stale, ratchet, trail_m, be_trig = _exit_flags_from_mode(
        prof["exit_mode"], el, ex_s, n
    )
    sym = str(ind.get("symbol", ""))
    max_sl_p = 220.0 if params.get("sizing_mode") == "atr_norm" else max_sl_pips_for_symbol(
        sym, max_risk_usd=float(prof["risk_usd"])
    )
    min_sl = 7.0
    atr_safe = np.nan_to_num(ind["atr14_pips"], nan=12.0)
    sl_a = np.clip(atr_safe * prof["sl_m"], min_sl, max_sl_p)
    tp_a = np.clip(atr_safe * prof["tp_m"], min_sl * 1.5, max_sl_p * 3.2)

    comm_p, slip_p = get_friction_pips(sym) if sym else (0.40, 0.20)
    roll_flat = prof["roll_flat"]
    sigs = build_dynamic_exit_signals_v3(
        es, el_use, ex_use, sl_a, tp_a,
        max(5, prof["max_hold"]),
        ind["fri_close"], ind["week_end"], ind["c_hr"],
        ind["bo"], ind["bh"], ind["bl"], ind["bc"],
        ind["ao"], ind["ah"], ind["al"], ind["ac"],
        ind["atr14"], float(ind["ps"]), float(comm_p), float(slip_p),
        stale, ratchet, roll_flat, trail_m, be_trig,
        prof["loss_cd"], prof["adv_cut"], prof["prog_lock"],
    )
    return sigs, sl_a, tp_a, cnt


# ==============================================================================
# 4. 2X/3X Microstructure Composite Builder
# ==============================================================================
def build_ms_m15_component_arrays(
    m15_ctx: Dict[str, Any],
    comp_spec: Dict[str, Any],
    max_sp: float,
    tf_ctx_cache: Optional[Dict[int, Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Maps a single-TF `MS_*` component causally onto M15 bar-close indices."""
    tf_min = int(comp_spec["tf"])
    fam = str(comp_spec["family"]).upper()
    params = dict(comp_spec["params"])
    ps = float(m15_ctx["ps"])
    m15_bars = m15_ctx["bars"]
    n15 = int(m15_ctx["n"])
    bms15 = m15_ctx["cm"]

    if tf_min == 15:
        ctx_k = m15_ctx
    elif tf_ctx_cache is not None and tf_min in tf_ctx_cache:
        ctx_k = tf_ctx_cache[tf_min]
    else:
        bars_k = resample_micro_bars(m15_bars, tf_min=tf_min, pip_size=ps)
        o_k = bars_k["open"].to_numpy(np.float64)
        h_k = bars_k["high"].to_numpy(np.float64)
        l_k = bars_k["low"].to_numpy(np.float64)
        c_k = bars_k["close"].to_numpy(np.float64)
        sp_k = np.maximum(bars_k["spread_pips"].to_numpy(np.float64), 0.1)
        o_hr_k = get_session_hours(bars_k, tf_min).astype(np.int8)
        c_hr_k = bars_k.index.hour.to_numpy(np.int8)
        c_dow_k = bars_k.index.dayofweek.to_numpy(np.int8)
        bms_k = bars_k["close_time_ms"].to_numpy(np.int64)
        htf_df = pd.DataFrame(
            {
                "atr_rel": m15_ctx["atr_rel"],
                "h4_adx14": m15_ctx.get("h4_adx14", np.full(n15, 20.0, dtype=np.float64)),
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
            "symbol": str(m15_ctx.get("symbol", "")),
            "n": len(bars_k), "tf": tf_min, "ps": ps, "bars": bars_k,
            "o": o_k, "h": h_k, "l": l_k, "c": c_k, "sp": sp_k,
            "o_hr": o_hr_k, "c_hr": c_hr_k, "c_dow": c_dow_k, "cm": bms_k,
            "fri_close": np.zeros(len(bars_k), dtype=np.uint8),
            "week_end": np.zeros(len(bars_k), dtype=np.uint8),
            "atr_rel": htf_al["atr_rel"].fillna(1.0).to_numpy(np.float64),
            "h4_adx14": htf_al["h4_adx14"].fillna(20.0).to_numpy(np.float64),
            "er20": efficiency_ratio(c_k, 20),
            "h4_bull": htf_al["h4_bull"].fillna(0.0).to_numpy(np.float64) > 0.5,
            "h4_bear": htf_al["h4_bear"].fillna(0.0).to_numpy(np.float64) > 0.5,
            "h4_not_strong_bear": htf_al["h4_nsb"].fillna(1.0).to_numpy(np.float64) > 0.5,
            "h4_not_strong_bull": htf_al["h4_nsu"].fillna(1.0).to_numpy(np.float64) > 0.5,
            "d1_bull": htf_al["d1_bull"].fillna(0.0).to_numpy(np.float64) > 0.5,
            "d1_bear": htf_al["d1_bear"].fillna(0.0).to_numpy(np.float64) > 0.5,
            "d1_not_runaway_bear": htf_al["d1_nrb"].fillna(1.0).to_numpy(np.float64) > 0.5,
            "d1_not_runaway_bull": htf_al["d1_nru"].fillna(1.0).to_numpy(np.float64) > 0.5,
            "vol": bars_k["vol"].to_numpy(np.float64),
        }
        for col in MICRO_ALL_COLS:
            if col in bars_k.columns:
                ctx_k[col] = bars_k[col].to_numpy(np.float64)
        if tf_ctx_cache is not None:
            tf_ctx_cache[tf_min] = ctx_k

    if fam in MS_FAMILY_NAMES:
        ind = precompute_ms_indicators(fam, ctx_k)
        es_k, el_k, exs_k, _ = compute_ms_raw_entries(fam, ind, params, max_sp)
    else:
        ind = precompute_family_indicators(fam, ctx_k)
        es_k, el_k, exs_k, _ = compute_family_raw_entries(fam, ind, params, max_sp)
    el_use, ex_use, stale, ratchet, trail_m, be_trig = _exit_flags_from_mode(
        str(params.get("exit_mode", "tp_time")), el_k, exs_k, int(ctx_k["n"])
    )
    sym = str(m15_ctx.get("symbol", ""))
    max_sl_p = 220.0 if params.get("sizing_mode") == "atr_norm" else max_sl_pips_for_symbol(
        sym, max_risk_usd=float(params.get("risk_usd", TARGET_RISK_USD_DEFAULT))
    )
    atr_safe_p = np.nan_to_num(ind["atr14_pips"], nan=12.0)
    sl_k = np.clip(atr_safe_p * float(params["sl_m"]), 7.0, max_sl_p)
    tp_k = np.clip(atr_safe_p * float(params["tp_m"]), 10.5, max_sl_p * 3.2)
    atr_px_k = np.nan_to_num(ind["atr14"], nan=12.0 * ps)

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
    default_rf = -1 if fam in MS_FAMILY_NAMES else (1 if tf_min <= 30 else 0)
    return {
        "es": es15, "el": el15, "exs": exs15,
        "sl": sl15, "tp": tp15, "atr": atr15,
        "mh": int(max(5, int(params["max_hold"])) * scale),
        "stale": int(stale * scale),
        "ratchet": int(ratchet),
        "roll_flat": int(params["roll_flat"]) if "roll_flat" in params else default_rf,
        "trail_m": float(trail_m),
        "be_trig": float(be_trig),
    }


def compute_ms_composite_m15_signals(
    m15_ctx: Dict[str, Any],
    comp_specs: List[Dict[str, Any]],
    max_sp: float,
    precomp_list: Optional[List[Dict[str, Any]]] = None,
    enable_trail: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Merges orthogonal `MS_*` components onto a single-position M15 execution stream."""
    if precomp_list is None:
        tf_cache: Dict[int, Dict[str, Any]] = {}
        precomp_list = [build_ms_m15_component_arrays(m15_ctx, sp, max_sp, tf_cache) for sp in comp_specs]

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
    if "bo" in m15_ctx and "ac" in m15_ctx:
        bo15, bh15, bl15, bc15 = m15_ctx["bo"], m15_ctx["bh"], m15_ctx["bl"], m15_ctx["bc"]
        ao15, ah15, al15, ac15 = m15_ctx["ao"], m15_ctx["ah"], m15_ctx["al"], m15_ctx["ac"]
    else:
        sp15 = np.asarray(m15_ctx["sp"], dtype=np.float64)
        half_sp = 0.5 * sp15 * ps
        wick_pad = 0.20 * sp15 * ps
        o15, h15, l15, c15 = m15_ctx["o"], m15_ctx["h"], m15_ctx["l"], m15_ctx["c"]
        bo15, bh15, bl15, bc15 = o15 - half_sp, h15 - half_sp, l15 - half_sp - wick_pad, c15 - half_sp
        ao15, ah15, al15, ac15 = o15 + half_sp, h15 + half_sp + wick_pad, l15 + half_sp, c15 + half_sp

    sym = str(m15_ctx.get("symbol", ""))
    comm_p, slip_p = get_friction_pips(sym) if sym else (0.40, 0.20)
    fri_close = m15_ctx.get("fri_close", np.zeros(int(m15_ctx["n"]), dtype=np.uint8))

    if enable_trail:
        trail_arr = np.asarray([p.get("trail_m", 0.0) for p in precomp_list], dtype=np.float64)
        be_trig_arr = np.asarray([p.get("be_trig", 1.25) for p in precomp_list], dtype=np.float64)
        return _merge_composite_m15_kernel_trail(
            es_mat, el_mat, exs_mat, sl_mat, tp_mat, atr_mat,
            mh_arr, stale_arr, ratch_arr, roll_arr,
            fri_close, m15_ctx["week_end"], m15_ctx["c_hr"],
            bo15, bh15, bl15, bc15, ao15, ah15, al15, ac15,
            ps, float(comm_p), float(slip_p),
            trail_arr, be_trig_arr,
        )
    return _merge_composite_m15_kernel(
        es_mat, el_mat, exs_mat, sl_mat, tp_mat, atr_mat,
        mh_arr, stale_arr, ratch_arr, roll_arr,
        fri_close, m15_ctx["week_end"], m15_ctx["c_hr"],
        bo15, bh15, bl15, bc15, ao15, ah15, al15, ac15,
        ps, float(comm_p), float(slip_p),
    )


# ==============================================================================
# 5. Standalone Strategy Renderers (`class Strategy` with `TICK_DTYPE`)
# ==============================================================================
def _map_bar_signals_to_ticks(
    ticks: np.ndarray,
    bms: np.ndarray,
    bar_sigs: np.ndarray,
    bar_sl: np.ndarray,
    bar_tp: np.ndarray,
    pip_size: float,
    max_spread: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_ticks = len(ticks)
    sigs = np.zeros(n_ticks, dtype=np.int8)
    sl_arr = np.zeros(n_ticks, dtype=np.float64)
    tp_arr = np.zeros(n_ticks, dtype=np.float64)
    tick_ts = ticks["timestamp"]
    t_bid = ticks["bid"]
    t_ask = ticks["ask"]
    ps = float(pip_size)
    ms = float(max_spread)

    for bi in np.where(bar_sigs != 0)[0]:
        ti = int(np.searchsorted(tick_ts, bms[bi], side="left"))
        if 0 <= ti < n_ticks:
            bs = int(bar_sigs[bi])
            if bs == 2 or ((t_ask[ti] - t_bid[ti]) / ps <= ms):
                sigs[ti] = bs
                sl_arr[ti] = float(bar_sl[bi])
                tp_arr[ti] = float(bar_tp[bi])
    return sigs, sl_arr, tp_arr


def render_ms_standalone_strategy(cand: Dict[str, Any]) -> str:
    """Renders a self-contained single-symbol standalone `.py` strategy exposing `Strategy`."""
    family = str(cand["family"]).upper()
    symbol = str(cand["symbol"]).upper()
    tf_min = int(cand["tf"])
    params = dict(cand["params"])
    max_sp = float(cand.get("max_spread", DEFAULT_SPREAD_LIMITS.get(symbol, 2.5)))
    fam_name = MS_FAMILY_NAMES.get(family, family)
    t_risk = float(cand.get("target_risk_usd", params.get("target_risk_usd", TARGET_RISK_USD_DEFAULT)))
    max_lot_val = float(cand.get("max_lot", params.get("max_lot", 0.50)))
    cid = str(cand.get("candidate_id", f"{symbol}_{family}_M{tf_min}"))

    return f'''#!/usr/bin/env python3
"""Standalone Causal Microstructure Strategy: {cid} ({symbol} M{tf_min})"""
from __future__ import annotations

from typing import Any, Dict, Optional, Tuple
import numpy as np

from tick_engine.core.config import PIP_SIZES, PIP_VALUES_USD
from ta_edge_sop.four_frontiers.plan2_tick_microstructure import (
    _map_bar_signals_to_ticks,
    build_live_micro_context,
    compute_ms_signals,
    precompute_ms_indicators,
)

FAMILY = {family!r}
PARAMS: Dict[str, Any] = {params!r}


class Microstructure10YrStrategy:
    name = "{cid}"
    tf_min = {tf_min}
    max_spread = {max_sp}
    sizing_mode = "atr_norm"
    target_risk_usd = {t_risk}
    min_lot = 0.04
    max_lot = {max_lot_val}

    def __init__(self, symbol: str = "{symbol}", asset: Optional[str] = None, pip_size: Optional[float] = None, **kwargs):
        self.symbol = (asset or symbol or "{symbol}").upper()
        self.pip_size = float(pip_size if pip_size is not None else PIP_SIZES.get(self.symbol, 0.0001))

    def compute_lots(self, sl_pips: float) -> float:
        pv = float(PIP_VALUES_USD.get(self.symbol, 10.0))
        return float(np.round(np.clip(self.target_risk_usd / (max(float(sl_pips), 5.0) * pv), self.min_lot, self.max_lot), 2))

    def generate_signals(self, ticks: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        n_ticks = len(ticks)
        if n_ticks == 0:
            return (
                np.zeros(0, dtype=np.int8),
                np.zeros(0, dtype=np.float64),
                np.zeros(0, dtype=np.float64),
            )
        ctx = build_live_micro_context(ticks, symbol=self.symbol, tf_min=self.tf_min, pip_size=self.pip_size)
        if ctx is None or ctx["n"] == 0:
            return (
                np.zeros(n_ticks, dtype=np.int8),
                np.zeros(n_ticks, dtype=np.float64),
                np.zeros(n_ticks, dtype=np.float64),
            )
        ind = precompute_ms_indicators(FAMILY, ctx)
        bar_sigs, bar_sl, bar_tp, _ = compute_ms_signals(FAMILY, ind, PARAMS, self.max_spread)
        return _map_bar_signals_to_ticks(
            ticks, ctx["cm"], bar_sigs, bar_sl, bar_tp, self.pip_size, self.max_spread
        )


Strategy = Microstructure10YrStrategy
'''


def render_ms_composite_strategy(cand: Dict[str, Any]) -> str:
    """Renders a self-contained `2X/3X` M15 microstructure composite `.py` strategy."""
    symbol = str(cand["symbol"]).upper()
    cid = str(cand["candidate_id"])
    specs = [{"family": c["family"], "tf": int(c["tf"]), "params": dict(c["params"])} for c in cand["components"]]
    max_sp = float(cand.get("max_spread", DEFAULT_SPREAD_LIMITS.get(symbol, 2.5)))
    t_risk = float(cand.get("target_risk_usd", TARGET_RISK_USD_DEFAULT))
    max_lot_val = float(cand.get("max_lot", 0.50))
    enable_trail = bool(cand.get("enable_trail", True))

    return f'''#!/usr/bin/env python3
"""Standalone Causal Microstructure Composite Strategy: {cid} ({symbol})"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from tick_engine.core.config import PIP_SIZES, PIP_VALUES_USD
from ta_edge_sop.four_frontiers.plan2_tick_microstructure import (
    _map_bar_signals_to_ticks,
    build_live_micro_context,
    compute_ms_composite_m15_signals,
)

COMPONENTS: List[Dict[str, Any]] = {specs!r}


class CompositeMicrostructure10YrStrategy:
    name = "{cid}"
    tf_min = 15
    max_spread = {max_sp}
    sizing_mode = "atr_norm"
    target_risk_usd = {t_risk}
    min_lot = 0.04
    max_lot = {max_lot_val}

    def __init__(self, symbol: str = "{symbol}", asset: Optional[str] = None, pip_size: Optional[float] = None, **kwargs):
        self.symbol = (asset or symbol or "{symbol}").upper()
        self.pip_size = float(pip_size if pip_size is not None else PIP_SIZES.get(self.symbol, 0.0001))

    def compute_lots(self, sl_pips: float) -> float:
        pv = float(PIP_VALUES_USD.get(self.symbol, 10.0))
        return float(np.round(np.clip(self.target_risk_usd / (max(float(sl_pips), 5.0) * pv), self.min_lot, self.max_lot), 2))

    def generate_signals(self, ticks: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        n_ticks = len(ticks)
        if n_ticks == 0:
            return (
                np.zeros(0, dtype=np.int8),
                np.zeros(0, dtype=np.float64),
                np.zeros(0, dtype=np.float64),
            )
        m15_ctx = build_live_micro_context(ticks, symbol=self.symbol, tf_min=15, pip_size=self.pip_size)
        if m15_ctx is None or m15_ctx["n"] == 0:
            return (
                np.zeros(n_ticks, dtype=np.int8),
                np.zeros(n_ticks, dtype=np.float64),
                np.zeros(n_ticks, dtype=np.float64),
            )
        bar_sigs, bar_sl, bar_tp = compute_ms_composite_m15_signals(
            m15_ctx, COMPONENTS, self.max_spread, enable_trail={enable_trail!r}
        )
        return _map_bar_signals_to_ticks(
            ticks, m15_ctx["cm"], bar_sigs, bar_sl, bar_tp, self.pip_size, self.max_spread
        )


Strategy = CompositeMicrostructure10YrStrategy
'''


def render_ms_strategy(cand: Dict[str, Any]) -> str:
    if str(cand.get("family", "")).upper().startswith("MS_COMP") or "components" in cand:
        return render_ms_composite_strategy(cand)
    return render_ms_standalone_strategy(cand)


# ==============================================================================
# 6. Overlap Dedup, Existing Fleet Check & Blind Raw-Tick Holdout Evaluator
# ==============================================================================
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


def _load_v5_existing_disc_ts_from_micro(
    sym: str,
    tf_seg_cache: Dict[int, List[Dict[str, Any]]],
    m15_cache_path: Optional[Path] = None,
) -> List[List[int]]:
    """
    Computes Discovery trade timestamps for existing `v5.0/strategies/<SYM>/*.py`
    using already-built isolated Discovery micro segments (zero Holdout access,
    and no separate `trd-10yr-discovery-m15` mount required).
    """
    sdir = ROOT_DIR / "v5.0" / "strategies" / sym.upper()
    if not sdir.exists():
        return []
    out_ts: List[List[int]] = []
    max_sp = float(DEFAULT_SPREAD_LIMITS.get(sym.upper(), 2.5))
    ind_cache: Dict[Tuple[str, int], List[Dict[str, Any]]] = {}

    for sp_file in sorted(sdir.glob("*.py")):
        try:
            ns: Dict[str, Any] = {"__name__": f"v5_disc_ms_{sp_file.stem}", "__file__": str(sp_file)}
            exec(compile(sp_file.read_text(encoding="utf-8"), str(sp_file), "exec"), ns)
            strat_cls = ns.get("Strategy")
            if strat_cls is None:
                continue
            t_risk = float(getattr(strat_cls, "target_risk_usd", 0.0))
            ms = float(getattr(strat_cls, "max_spread", max_sp))
            if "COMPONENTS" in ns:
                comps = list(ns["COMPONENTS"])
                if 15 not in tf_seg_cache:
                    tf_seg_cache[15] = load_symbol_tf_micro_segments(sym, 15, workers=1, cache_path=m15_cache_path)
                m15_segs = tf_seg_cache[15]
                if "COMP_META" in ns:
                    seg_sigs = [
                        compute_composite_m15_signals_v2(ctx, comps, ms, comp_meta=dict(ns["COMP_META"]))
                        for ctx in m15_segs
                    ]
                else:
                    seg_sigs = [
                        compute_composite_m15_signals(ctx, comps, ms)
                        for ctx in m15_segs
                    ]
                ev = evaluate_ta_candidate(m15_segs, seg_sigs, max_spread=ms, target_risk_usd=t_risk)
                if ev.get("trade_ts"):
                    out_ts.append(ev["trade_ts"])
            elif "FAMILY" in ns and "PARAMS" in ns:
                fam = str(ns["FAMILY"]).upper()
                tf_min = int(getattr(strat_cls, "tf_min", 60))
                params = dict(ns["PARAMS"])
                if tf_min < 15:
                    ensure_disc_m5_cache(sym, workers=1)
                    from ta_edge_sop.ta_core import load_symbol_tf_segments
                    segs = load_symbol_tf_segments(sym, tf_min)
                else:
                    if tf_min not in tf_seg_cache:
                        tf_seg_cache[tf_min] = load_symbol_tf_micro_segments(
                            sym, tf_min, workers=1, cache_path=m15_cache_path
                        )
                    segs = tf_seg_cache[tf_min]
                if (fam, tf_min) not in ind_cache:
                    ind_cache[(fam, tf_min)] = [precompute_family_indicators(fam, ctx) for ctx in segs]
                roll_flat = int(params["roll_flat"]) if "roll_flat" in params else (1 if tf_min <= 30 else 0)
                seg_sigs = []
                for ind in ind_cache[(fam, tf_min)]:
                    s_a, sl_a, tp_a, _ = compute_family_signals(fam, ind, params, ms)
                    seg_sigs.append((s_a, sl_a, tp_a))
                ev = evaluate_ta_candidate(segs, seg_sigs, max_spread=ms, rollover_flat=roll_flat, target_risk_usd=t_risk)
                if ev.get("trade_ts"):
                    out_ts.append(ev["trade_ts"])
        except Exception as exc:
            print(f"  [V5 DISC OVERLAP SKIP] {sp_file.name}: {exc}", flush=True)
    return out_ts


def _load_chunk_with_warmup(era_dir: Path, chunk_weeks: List[int]) -> Tuple[np.ndarray, int]:
    if not chunk_weeks:
        return np.empty(0, dtype=TICK_DTYPE), 0
    first_w = int(chunk_weeks[0])
    parts: List[np.ndarray] = []
    warmup_cnt = 0
    for w in range(max(1, first_w - WARMUP_PREV_WEEKS), first_w):
        wp = _find_week_file(era_dir, w)
        if wp is not None:
            arr = load_ticks(wp)
            if len(arr) > 0:
                parts.append(arr)
                warmup_cnt += len(arr)
    target_cnt = 0
    for w in chunk_weeks:
        tp = _find_week_file(era_dir, int(w))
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


def _eval_holdout_chunk_task(
    args: Tuple[str, List[int], str, float, float, float, List[Tuple[str, str]]]
) -> Dict[str, Any]:
    era_dir_str, chunk_weeks, symbol, pip_size, comm_pips, slip_pips, strat_codes = args
    era_dir = Path(era_dir_str)
    ticks, w_cnt = _load_chunk_with_warmup(era_dir, chunk_weeks)
    if len(ticks) <= 500 or len(ticks) <= w_cnt:
        return {"chunk": chunk_weeks[0], "results": {}}
    ticks_st = _widen_spread(ticks, 1.30)
    min_entry_ts = int(ticks["timestamp"][w_cnt]) if 0 < w_cnt < len(ticks) else 0

    chunk_res: Dict[str, Any] = {}
    for cid, code_str in strat_codes:
        ns: Dict[str, Any] = {"__name__": f"holdout_ms_{cid}", "__file__": str(ROOT_DIR / "v5.0" / f"{cid}.py")}
        exec(compile(code_str, f"<{cid}>", "exec"), ns)
        inst = ns["Strategy"](symbol=symbol, asset=symbol, pip_size=pip_size)
        t_risk = float(getattr(inst, "target_risk_usd", 0.0))
        min_lot = float(getattr(inst, "min_lot", 0.04))
        max_lot = float(getattr(inst, "max_lot", 0.50))

        sigs, sl_a, tp_a = inst.generate_signals(ticks)
        if np.any(sigs != 0):
            tr = run_matching_loop(
                ticks=ticks, signals=sigs, pip_size=pip_size, sl_pips=sl_a, tp_pips=tp_a,
                use_slippage=True, close_at_end=True, commission_pips=comm_pips,
                entry_slippage_pips=slip_pips, min_entry_timestamp=min_entry_ts,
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

        sigs_st, sl_st, tp_st = inst.generate_signals(ticks_st)
        if np.any(sigs_st != 0):
            tr_st = run_matching_loop(
                ticks=ticks_st, signals=sigs_st, pip_size=pip_size, sl_pips=sl_st, tp_pips=tp_st,
                use_slippage=True, close_at_end=True, commission_pips=comm_pips,
                entry_slippage_pips=0.35, min_entry_timestamp=min_entry_ts,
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
            "p_base": p_base, "ts_base": ts_base, "ex_base": ex_base,
            "p_st": p_st, "ex_st": ex_st,
            "sl_base": sl_base, "sl_st": sl_st_list,
            "t_risk": t_risk, "min_lot": min_lot, "max_lot": max_lot,
        }
    return {"chunk": chunk_weeks[0], "results": chunk_res}


def evaluate_plan2_raw_holdout(
    symbol: str,
    finalists: List[Dict[str, Any]],
    workers: int = 4,
) -> None:
    """
    Evaluates Gate-0 finalists on blind raw-tick Holdout (`15-19 W81..180` & `21-26 W101..200`)
    at 1.0x baseline and 1.30x spread + 0.35p slip stress, grading with `grade_dual_era_viability`.
    """
    if not finalists:
        return
    sym_dir = resolve_symbol_vault_dir(symbol)
    if sym_dir is None:
        raise FileNotFoundError(f"Cannot locate raw 10yr ticks for {symbol}")

    ps = float(PIP_SIZES[symbol])
    pip_val = float(PIP_VALUES_USD.get(symbol.upper(), 10.0))
    comm_p, slip_p = get_friction_pips(symbol)
    strat_codes = [(f["candidate_id"], f["code_str"]) for f in finalists]
    n_workers = min(max(1, int(workers)), os.cpu_count() or 4, 16)

    for era_key, era_sub, weeks in (
        ("holdout_15_19", "era_2015_2019", list(range(81, 181))),
        ("holdout_21_26", "era_2021_2026", list(range(101, 201))),
    ):
        era_dir = sym_dir / era_sub
        chunks = [weeks[i : i + 10] for i in range(0, len(weeks), 10)]
        tasks = [(str(era_dir), ch, symbol, ps, comm_p, slip_p, strat_codes) for ch in chunks]
        agg: Dict[str, Dict[str, Any]] = {
            f["candidate_id"]: {
                "p_base": [], "ts_base": [], "ex_base": [],
                "p_st": [], "ex_st": [], "sl_base": [], "sl_st": [],
                "t_risk": float(f.get("target_risk_usd", TARGET_RISK_USD_DEFAULT)),
                "min_lot": 0.04, "max_lot": 0.50,
            }
            for f in finalists
        }

        if n_workers <= 1:
            outputs = [_eval_holdout_chunk_task(t) for t in tasks]
        else:
            with ProcessPoolExecutor(max_workers=n_workers, mp_context=mp.get_context("spawn")) as pool:
                outputs = list(pool.map(_eval_holdout_chunk_task, tasks, chunksize=1))

        for out in outputs:
            for cid, rec in out["results"].items():
                agg[cid]["p_base"].extend(rec["p_base"])
                agg[cid]["ts_base"].extend(rec["ts_base"])
                agg[cid]["ex_base"].extend(rec.get("ex_base", []))
                agg[cid]["p_st"].extend(rec["p_st"])
                agg[cid]["ex_st"].extend(rec.get("ex_st", []))
                agg[cid]["sl_base"].extend(rec.get("sl_base", []))
                agg[cid]["sl_st"].extend(rec.get("sl_st", []))
                if rec.get("t_risk", 0.0) > 0.0:
                    agg[cid]["t_risk"] = float(rec["t_risk"])
                    agg[cid]["min_lot"] = float(rec.get("min_lot", 0.04))
                    agg[cid]["max_lot"] = float(rec.get("max_lot", 0.50))

        yrs = len(weeks) / 52.0
        for f in finalists:
            cid = f["candidate_id"]
            p_arr = np.asarray(agg[cid]["p_base"], dtype=np.float64)
            st_arr = np.asarray(agg[cid]["p_st"], dtype=np.float64)
            t_risk = float(agg[cid]["t_risk"])
            if t_risk > 0.0:
                sl_arr = np.asarray(agg[cid]["sl_base"], dtype=np.float64)
                sl_st_arr = np.asarray(agg[cid]["sl_st"], dtype=np.float64)
                min_l, max_l = float(agg[cid]["min_lot"]), float(agg[cid]["max_lot"])
                f[era_key] = compute_account_metrics(
                    p_arr, symbol, years=yrs, entry_sl_pips=sl_arr,
                    target_risk_usd=t_risk, min_lot=min_l, max_lot=max_l,
                )
                f[f"{era_key}_stress"] = compute_account_metrics(
                    st_arr, symbol, years=yrs, entry_sl_pips=sl_st_arr,
                    target_risk_usd=t_risk, min_lot=min_l, max_lot=max_l,
                )
                lots_b = np.round(np.clip(t_risk / (np.maximum(sl_arr, 5.0) * pip_val), min_l, max_l), 2) if len(p_arr) > 0 else np.empty(0, dtype=np.float64)
                lots_s = np.round(np.clip(t_risk / (np.maximum(sl_st_arr, 5.0) * pip_val), min_l, max_l), 2) if len(st_arr) > 0 else np.empty(0, dtype=np.float64)
                ret_pct = (p_arr * lots_b * pip_val) / 100.0 if len(p_arr) > 0 else np.empty(0, dtype=np.float64)
                st_ret_pct = (st_arr * lots_s * pip_val) / 100.0 if len(st_arr) > 0 else np.empty(0, dtype=np.float64)
            else:
                f[era_key] = compute_account_metrics(p_arr, symbol, years=yrs)
                f[f"{era_key}_stress"] = compute_account_metrics(st_arr, symbol, years=yrs)
                ret_pct = (p_arr * (pip_val * 0.20)) / 100.0 if len(p_arr) > 0 else np.empty(0, dtype=np.float64)
                st_ret_pct = (st_arr * (pip_val * 0.20)) / 100.0 if len(st_arr) > 0 else np.empty(0, dtype=np.float64)

            f[f"{era_key}_ts"] = sorted(int(x) for x in agg[cid]["ts_base"])
            f[f"{era_key}_tr"] = [[int(ts), round(float(r), 4)] for ts, r in sorted(zip(agg[cid]["ex_base"], ret_pct.tolist()))]
            f[f"{era_key}_stress_tr"] = [[int(ts), round(float(r), 4)] for ts, r in sorted(zip(agg[cid]["ex_st"], st_ret_pct.tolist()))]

    for f in finalists:
        h_tier, h_viab = grade_dual_era_viability(
            f["holdout_15_19"], f["holdout_21_26"],
            f["holdout_15_19_stress"], f["holdout_21_26_stress"],
            stage="HOLDOUT",
        )
        f["holdout_tier"] = h_tier
        f["holdout_viability"] = h_viab


# ==============================================================================
# 7. Single-Symbol Plan 2 Pipeline (`MS_01..MS_06` + `2X/3X` + Holdout)
# ==============================================================================
def _build_ms_composites(
    sym: str,
    m15_segments: List[Dict[str, Any]],
    surv_pool: List[Dict[str, Any]],
    max_sp: float,
    target_risk_usd: float,
) -> List[Dict[str, Any]]:
    """Builds `2X` and `3X` orthogonal composites (`<20%` overlap) over `MS_*` Discovery survivors."""
    if len(surv_pool) < 2 or not m15_segments:
        return []

    sorted_pool = sorted(
        surv_pool,
        key=lambda x: (
            2 if x.get("disc_tier") in ("STRICT_DISC", "HIGH_FREQ_DISC") else (1 if x.get("disc_tier") != "REJECTED" else 0),
            float(x.get("disc_score", 0.0)) if x.get("disc_tier") != "REJECTED" else 0.0,
            float(x.get("diag_score", 0.0)),
            1 if x.get("disc_viability", {}).get("stress_both_pos") else 0,
        ),
        reverse=True,
    )
    comps: List[Dict[str, Any]] = []
    for c in sorted_pool:
        if any(_sym_overlap_pct(c.get("disc_ts", []), sel.get("disc_ts", [])) >= 20.0 for sel in comps):
            continue
        comps.append(c)
        if len(comps) >= 20:
            break
    if len(comps) < 2:
        return []

    tf_caches: List[Dict[int, Dict[str, Any]]] = [{} for _ in m15_segments]
    comp_arrays: List[List[Dict[str, Any]]] = [
        [build_ms_m15_component_arrays(seg_ctx, c, max_sp, tf_caches[si]) for si, seg_ctx in enumerate(m15_segments)]
        for c in comps
    ]

    n_c = len(comps)
    pair_ok = [[False] * n_c for _ in range(n_c)]
    for i in range(n_c):
        for j in range(i + 1, n_c):
            if _sym_overlap_pct(comps[i].get("disc_ts", []), comps[j].get("disc_ts", [])) < 20.0:
                pair_ok[i][j] = pair_ok[j][i] = True

    def _eval_tuple(idxs: Tuple[int, ...]) -> Dict[str, Any]:
        sub_specs = [comps[i] for i in idxs]
        seg_sigs = [
            compute_ms_composite_m15_signals(
                m15_segments[si],
                sub_specs,
                max_sp,
                precomp_list=[comp_arrays[i][si] for i in idxs],
                enable_trail=True,
            )
            for si in range(len(m15_segments))
        ]
        ev = evaluate_ta_candidate(
            m15_segments, seg_sigs, max_spread=max_sp,
            rollover_flat=-1, target_risk_usd=float(target_risk_usd),
        )
        idx_tag = "_".join(str(i) for i in idxs)
        comp_tag = "_".join(f"{comps[i]['family'].replace('_', '')}M{comps[i]['tf']}" for i in idxs)
        cid = f"{sym}_MC{len(idxs)}_{comp_tag}_{idx_tag}"
        return {
            "candidate_id": cid[:64],
            "symbol": sym,
            "family": "MS_COMP",
            "family_name": "MICROSTRUCTURE_MULTI_HORIZON_COMPOSITE",
            "tf": 15,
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
            "enable_trail": True,
            "sizing_mode": "atr_norm",
            "target_risk_usd": float(target_risk_usd),
            "disc_tier": ev["tier"],
            "disc_score": ev["score"],
            "diag_score": ev["diag_score"],
            "disc_viability": ev["viability"],
            "disc_15_19": ev["seg_a"],
            "disc_21_26": ev["seg_b"],
            "disc_combined": ev["combined"],
            "disc_ts": ev["trade_ts"],
        }

    evaluated: List[Dict[str, Any]] = []
    for i in range(n_c):
        for j in range(i + 1, n_c):
            if pair_ok[i][j]:
                evaluated.append(_eval_tuple((i, j)))

    evaluated.sort(key=lambda x: (1 if x["disc_tier"] != "REJECTED" else 0, x["disc_score"], x["diag_score"]), reverse=True)
    top_2x_tuples = [tuple(e["idxs"]) for e in evaluated[:16]]
    seen = set(top_2x_tuples)
    for a, b in top_2x_tuples:
        for k in range(n_c):
            if k in (a, b) or not (pair_ok[a][k] and pair_ok[b][k]):
                continue
            tup = tuple(sorted((a, b, k)))
            if tup not in seen:
                seen.add(tup)
                evaluated.append(_eval_tuple(tup))

    return [e for e in evaluated if e["disc_tier"] != "REJECTED"]


def run_symbol_plan2(
    symbol: str,
    out_dir: Path,
    workers: int = 4,
    timeframes: Sequence[int] = MS_TIMEFRAMES,
    families: Sequence[str] = MS_FAMILIES,
    max_holdout_finalists: int = 12,
    target_risk_usd: float = TARGET_RISK_USD_DEFAULT,
    micro_cache_path: Optional[Path] = None,
    skip_holdout: bool = False,
) -> Dict[str, Any]:
    """Runs complete Plan 2 Discovery + Gate-0 + 2X/3X Composite + Blind Holdout for 1 symbol."""
    t0 = time.time()
    sym = symbol.upper()
    tfs = [int(t) for t in timeframes]
    fams = [str(f).upper() for f in families]
    max_sp = float(DEFAULT_SPREAD_LIMITS.get(sym, 2.5))
    n_workers = min(max(1, int(workers)), os.cpu_count() or 4, 16)

    cache_pq = micro_cache_path if micro_cache_path is not None else ensure_disc_micro_m15_cache(sym, workers=n_workers)
    tf_seg_cache: Dict[int, List[Dict[str, Any]]] = {}
    for tf_min in sorted(set([15, *tfs])):
        tf_seg_cache[tf_min] = load_symbol_tf_micro_segments(
            sym, tf_min=tf_min, workers=n_workers, cache_path=cache_pq
        )

    disc_survivors: List[Dict[str, Any]] = []
    diag_pool: List[Dict[str, Any]] = []
    family_summary: Dict[str, Dict[str, int]] = {}
    tested_configs = 0

    for fam in fams:
        grid = build_ms_family_grid(fam)
        fam_tested = 0
        fam_surv = 0
        for tf_min in tfs:
            segments = tf_seg_cache[tf_min]
            inds = [precompute_ms_indicators(fam, ctx) for ctx in segments]
            tf_hits = 0
            for gi, base_params in enumerate(grid):
                params = dict(base_params)
                params["sizing_mode"] = "atr_norm"
                params["target_risk_usd"] = float(target_risk_usd)
                tested_configs += 1
                fam_tested += 1
                seg_sigs = []
                tot_cnt = 0
                for ind in inds:
                    s, sl_a, tp_a, cnt = compute_ms_signals(fam, ind, params, max_sp)
                    seg_sigs.append((s, sl_a, tp_a))
                    tot_cnt += cnt
                if tot_cnt < 35:
                    continue
                roll_flat = int(params.get("roll_flat", -1))
                ev = evaluate_ta_candidate(
                    segments, seg_sigs, max_spread=max_sp,
                    rollover_flat=roll_flat, target_risk_usd=float(target_risk_usd),
                )
                rec: Dict[str, Any] = {
                    "candidate_id": f"{sym}_{fam}_M{tf_min}_{gi:04d}",
                    "symbol": sym,
                    "family": fam,
                    "family_name": MS_FAMILY_NAMES.get(fam, fam),
                    "tf": tf_min,
                    "params": params,
                    "max_spread": max_sp,
                    "sizing_mode": "atr_norm",
                    "target_risk_usd": float(target_risk_usd),
                    "disc_tier": ev["tier"],
                    "disc_score": ev["score"],
                    "diag_score": ev["diag_score"],
                    "disc_viability": ev["viability"],
                    "disc_15_19": ev["seg_a"],
                    "disc_21_26": ev["seg_b"],
                    "disc_combined": ev["combined"],
                }
                diag_pool.append(rec)
                if ev["tier"] != "REJECTED":
                    fam_surv += 1
                    tf_hits += 1
                    rec_surv = dict(rec)
                    rec_surv["disc_ts"] = ev["trade_ts"]
                    disc_survivors.append(rec_surv)
            print(f"  [MS DISC {sym} {fam} M{tf_min}] grid={len(grid)} | survivors={tf_hits}", flush=True)
        family_summary[fam] = {"tested": fam_tested, "disc_survivors": fam_surv}

    # Build 2X/3X composites strictly over <20%-overlap MS_* Discovery survivors
    comp_survivors = _build_ms_composites(
        sym, tf_seg_cache[15], disc_survivors, max_sp, float(target_risk_usd)
    )
    print(
        f"[MS COMP {sym}] single_surv={len(disc_survivors)} | comp_surv={len(comp_survivors)}",
        flush=True,
    )

    existing_disc_ts = _load_v5_existing_disc_ts_from_micro(sym, tf_seg_cache, m15_cache_path=cache_pq)
    disc_survivors.sort(
        key=lambda x: (2 if x["disc_tier"] in ("STRICT_DISC", "HIGH_FREQ_DISC") else 1, x["disc_score"]),
        reverse=True,
    )
    comp_survivors.sort(
        key=lambda x: (2 if x["disc_tier"] in ("STRICT_DISC", "HIGH_FREQ_DISC") else 1, x["disc_score"]),
        reverse=True,
    )

    finalists: List[Dict[str, Any]] = []
    per_fam_counts: Dict[str, int] = {}

    def _try_add_finalist(cand: Dict[str, Any], enforce_cap: int = 2) -> bool:
        if cand["candidate_id"] in {f["candidate_id"] for f in finalists}:
            return False
        fam_k = str(cand["family"]).upper()
        if enforce_cap > 0 and per_fam_counts.get(fam_k, 0) >= enforce_cap:
            return False
        if any(_sym_overlap_pct(cand.get("disc_ts", []), ex_ts) >= 42.0 for ex_ts in existing_disc_ts):
            return False
        if any(_sym_overlap_pct(cand.get("disc_ts", []), sel.get("disc_ts", [])) >= 35.0 for sel in finalists):
            return False
        code_str = render_ms_strategy(cand)
        smoke = smoke_test_rendered_strategy(code_str, symbol=sym)
        if not smoke["ok"]:
            print(f"  [GATE-0 FAIL] {cand['candidate_id']} smoke={smoke}", flush=True)
            return False
        cand["code_str"] = code_str
        cand["smoke"] = smoke
        finalists.append(cand)
        per_fam_counts[fam_k] = per_fam_counts.get(fam_k, 0) + 1
        return True

    single_quota = max(1, max_holdout_finalists // 2)
    for cand in disc_survivors:
        if len(finalists) >= single_quota:
            break
        _try_add_finalist(cand, enforce_cap=2)
    for cand in comp_survivors:
        if len(finalists) >= max_holdout_finalists:
            break
        _try_add_finalist(cand, enforce_cap=6)
    for cand in disc_survivors:
        if len(finalists) >= max_holdout_finalists:
            break
        if cand["candidate_id"] not in {f["candidate_id"] for f in finalists}:
            _try_add_finalist(cand, enforce_cap=0)

    if not skip_holdout and finalists:
        print(f"[PLAN2 HOLDOUT {sym}] gate0_finalists={len(finalists)} | workers={n_workers}", flush=True)
        evaluate_plan2_raw_holdout(sym, finalists, workers=n_workers)

    certified = [f for f in finalists if f.get("holdout_tier") in CERTIFIED_TIERS]
    for f in finalists:
        f.pop("disc_ts", None)
        if not skip_holdout and f.get("holdout_tier") not in CERTIFIED_TIERS:
            f.pop("code_str", None)
            for tk in ("holdout_15_19_tr", "holdout_21_26_tr", "holdout_15_19_stress_tr", "holdout_21_26_stress_tr"):
                f.pop(tk, None)

    diag_pool.sort(key=lambda x: (1 if x["disc_tier"] != "REJECTED" else 0, x["diag_score"]), reverse=True)
    top_diag = diag_pool[:10]

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{sym.lower()}_plan2_ms_report.json"
    report = {
        "symbol": sym,
        "plan": "PLAN2_TICK_MICROSTRUCTURE",
        "families": fams,
        "timeframes": tfs,
        "target_risk_usd": float(target_risk_usd),
        "tested_configs": int(tested_configs),
        "family_summary": family_summary,
        "disc_survivors_count": len(disc_survivors),
        "comp_survivors_count": len(comp_survivors),
        "holdout_finalists_count": len(finalists),
        "certified_count": len(certified),
        "elapsed_s": round(time.time() - t0, 1),
        "top_disc_diagnostic": top_diag,
        "finalists": finalists,
    }
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"[DONE PLAN2 {sym}] tested={tested_configs} | disc_surv={len(disc_survivors)} | "
        f"comp_surv={len(comp_survivors)} | cert={len(certified)}/{len(finalists)} | "
        f"elapsed={report['elapsed_s']}s | saved={out_path}",
        flush=True,
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plan 2: Causal Intra-Bar Raw-Tick Microstructure Discovery & Blind Holdout Certifier."
    )
def _prescreen_classic_indices(
    family: str,
    segments: List[Dict[str, Any]],
    inds: List[Dict[str, Any]],
    grid: List[Dict[str, Any]],
    max_sp: float,
    symbol: str,
    top_k: int = 48,
) -> List[int]:
    """Fast Discovery-only NumPy t-stat prescreener for large classic OHLC grids."""
    if len(grid) <= top_k:
        return list(range(len(grid)))

    ps = float(PIP_SIZES[symbol])
    comm_p, slip_p = get_friction_pips(symbol)
    cost_pips = comm_p + 2.0 * slip_p + 0.8

    raw_cache: Dict[str, Tuple[List[np.ndarray], int]] = {}
    key_to_gis: Dict[str, List[int]] = {}
    exit_exclude = {"exit_mode", "sl_m", "tp_m", "max_hold", "roll_flat"}
    for gi, p in enumerate(grid):
        ek = json.dumps({k: v for k, v in p.items() if k not in exit_exclude}, sort_keys=True)
        key_to_gis.setdefault(ek, []).append(gi)
        if ek not in raw_cache:
            arrs = []
            cnt_tot = 0
            for ind in inds:
                es, _, _, cnt = compute_family_raw_entries(family, ind, p, max_sp)
                arrs.append(es)
                cnt_tot += cnt
            raw_cache[ek] = (arrs, cnt_tot)

    valid_eks = [ek for ek, (_, cnt) in raw_cache.items() if cnt >= 35]
    if not valid_eks:
        return []

    horizons = (2, 4, 8, 14)
    n_ek = len(valid_eks)
    n_h = len(horizons)
    sum_pnl = np.zeros((2, n_h, n_ek), dtype=np.float64)
    sum_sq = np.zeros((2, n_h, n_ek), dtype=np.float64)
    cnt_tr = np.zeros((2, n_h, n_ek), dtype=np.float64)

    for seg_i, ctx in enumerate(segments):
        era_idx = 0 if ctx.get("seg_id", seg_i) < 2 else 1
        c = ctx["c"]
        n = len(c)
        if n <= 20:
            continue
        fwd_mat = np.zeros((n_h, n), dtype=np.float64)
        for hi, h_bars in enumerate(horizons):
            if n > h_bars:
                fwd_mat[hi, :-h_bars] = (c[h_bars:] - c[:-h_bars]) / ps
        mat = np.vstack([raw_cache[ek][0][seg_i] for ek in valid_eks]).astype(np.float64)
        m_abs = np.abs(mat)
        c_seg = m_abs.sum(axis=1)
        for hi in range(n_h):
            pnl = (mat * fwd_mat[hi][None, :]) - (m_abs * float(cost_pips))
            sum_pnl[era_idx, hi] += pnl.sum(axis=1)
            sum_sq[era_idx, hi] += ((pnl * pnl) * m_abs).sum(axis=1)
            cnt_tr[era_idx, hi] += c_seg

    def _era_t(ei: int, hi: int, ki: int) -> float:
        nt = cnt_tr[ei, hi, ki]
        if nt < 12.0:
            return -9.0
        mu = sum_pnl[ei, hi, ki] / nt
        var = max((sum_sq[ei, hi, ki] / nt) - (mu * mu), 1e-6)
        return float((mu / np.sqrt(var)) * np.sqrt(nt))

    scored: List[Tuple[float, float, int]] = []
    for ki in range(n_ek):
        best_mt, best_st = -99.0, -99.0
        for hi in range(n_h):
            t0 = _era_t(0, hi, ki)
            t1 = _era_t(1, hi, ki)
            if (min(t0, t1), t0 + t1) > (best_mt, best_st):
                best_mt, best_st = min(t0, t1), t0 + t1
        scored.append((best_mt, best_st, ki))

    scored.sort(reverse=True)
    max_ek = min(16, len(scored))
    per_ek = max(1, top_k // max(max_ek, 1))
    selected: List[int] = []
    for _, _, ki in scored[:max_ek]:
        gis = key_to_gis[valid_eks[ki]]
        if len(gis) <= per_ek:
            selected.extend(gis)
        else:
            step = len(gis) / float(per_ek)
            selected.extend(dict.fromkeys(gis[min(int(j * step), len(gis) - 1)] for j in range(per_ek)))
    return selected[:top_k]


def _is_pos_both_eras(rec: Dict[str, Any]) -> bool:
    return (
        float(rec.get("disc_15_19", {}).get("net", 0.0)) > 0.0
        and float(rec.get("disc_21_26", {}).get("net", 0.0)) > 0.0
    )


def _comp_pool_rank_key(rec: Dict[str, Any]) -> Tuple[int, float, float, int]:
    tier = str(rec.get("disc_tier", "REJECTED"))
    tier_rank = 2 if tier in ("STRICT_DISC", "HIGH_FREQ_DISC") else (1 if tier != "REJECTED" else 0)
    d_score = float(rec.get("disc_score", 0.0)) if tier != "REJECTED" else 0.0
    return (
        tier_rank,
        d_score,
        float(rec.get("diag_score", 0.0)),
        1 if rec.get("disc_viability", {}).get("stress_both_pos") else 0,
    )


def _dedup_orthogonal_pool(
    items: List[Dict[str, Any]],
    limit: int,
    ov_pct: float = 25.0,
) -> List[Dict[str, Any]]:
    eligible = [
        it for it in items
        if str(it.get("disc_tier", "REJECTED")) != "REJECTED" or _is_pos_both_eras(it)
    ]
    ordered = sorted(eligible, key=_comp_pool_rank_key, reverse=True)
    picked: List[Dict[str, Any]] = []
    for it in ordered:
        if any(_sym_overlap_pct(it.get("disc_ts", []), sel.get("disc_ts", [])) >= ov_pct for sel in picked):
            continue
        picked.append(it)
        if len(picked) >= limit:
            break
    return picked


def _select_orthogonal_comp_pool(
    formal_surv: List[Dict[str, Any]],
    pos_near_misses: List[Dict[str, Any]],
    limit: int,
    min_formal: int,
    ov_pct: float = 25.0,
) -> List[Dict[str, Any]]:
    """
    Selects up to `limit` orthogonal (`< ov_pct` overlap) composite legs.
    Formal Discovery survivors rank first; when fewer than `min_formal` formal
    survivors exist, supplements from `diag_score`-ranked candidates that are
    net-positive (`net > 0`) in both eras.
    """
    picked = _dedup_orthogonal_pool(formal_surv, limit=limit, ov_pct=ov_pct)
    if len(formal_surv) < min_formal or len(picked) < min(min_formal, limit):
        seen_ids = {str(p.get("candidate_id", "")) for p in picked}
        ordered_fb = sorted(
            [it for it in pos_near_misses if _is_pos_both_eras(it)],
            key=_comp_pool_rank_key,
            reverse=True,
        )
        for it in ordered_fb:
            if len(picked) >= limit:
                break
            cid = str(it.get("candidate_id", ""))
            if cid and cid in seen_ids:
                continue
            if any(_sym_overlap_pct(it.get("disc_ts", []), sel.get("disc_ts", [])) >= ov_pct for sel in picked):
                continue
            picked.append(it)
            if cid:
                seen_ids.add(cid)
    return picked


def _build_hybrid_composites(
    sym: str,
    m15_segments: List[Dict[str, Any]],
    ms_pool: List[Dict[str, Any]],
    classic_pool: List[Dict[str, Any]],
    max_sp: float,
    target_risk_usd: float,
    return_all: bool = False,
) -> List[Dict[str, Any]]:
    """
    Searches BOTH `enable_trail=True` & `enable_trail=False` Hybrid `2X/3X` composites
    strictly guaranteed to contain >=1 `MS_*` leg (`<=14` `<25%`-overlap legs) and >=1
    classic/swarm OHLC leg (`<=18` `<25%`-overlap legs), enforcing `<20%` pairwise
    overlap between combined legs.
    """
    if not ms_pool or not classic_pool or not m15_segments:
        return []

    ms_legs = _dedup_orthogonal_pool(ms_pool, limit=14, ov_pct=25.0)
    cl_legs = _dedup_orthogonal_pool(classic_pool, limit=18, ov_pct=25.0)
    if not ms_legs or not cl_legs:
        return []

    all_legs = [*ms_legs, *cl_legs]
    n_ms = len(ms_legs)
    n_all = len(all_legs)

    tf_caches: List[Dict[int, Dict[str, Any]]] = [{} for _ in m15_segments]
    comp_arrays: List[List[Dict[str, Any]]] = [
        [build_ms_m15_component_arrays(seg_ctx, c, max_sp, tf_caches[si]) for si, seg_ctx in enumerate(m15_segments)]
        for c in all_legs
    ]

    pair_ok = [[False] * n_all for _ in range(n_all)]
    for i in range(n_all):
        for j in range(i + 1, n_all):
            if _sym_overlap_pct(all_legs[i].get("disc_ts", []), all_legs[j].get("disc_ts", [])) < 20.0:
                pair_ok[i][j] = pair_ok[j][i] = True

    def _is_hybrid(idxs: Tuple[int, ...]) -> bool:
        has_ms = any(i < n_ms for i in idxs)
        has_cl = any(i >= n_ms for i in idxs)
        return has_ms and has_cl

    def _eval_hybrid_tuple(idxs: Tuple[int, ...], enable_trail: bool) -> Dict[str, Any]:
        sub_specs = [all_legs[i] for i in idxs]
        seg_sigs = [
            compute_ms_composite_m15_signals(
                m15_segments[si],
                sub_specs,
                max_sp,
                precomp_list=[comp_arrays[i][si] for i in idxs],
                enable_trail=enable_trail,
            )
            for si in range(len(m15_segments))
        ]
        ev = evaluate_ta_candidate(
            m15_segments, seg_sigs, max_spread=max_sp,
            rollover_flat=-1, target_risk_usd=float(target_risk_usd),
        )
        t_tag = "TR" if enable_trail else "NT"
        idx_tag = "_".join(str(i) for i in idxs)
        comp_tag = "_".join(f"{all_legs[i]['family'].replace('_', '')}M{all_legs[i]['tf']}" for i in idxs)
        cid = f"{sym}_HYB{len(idxs)}{t_tag}_{comp_tag}_{idx_tag}"
        return {
            "candidate_id": cid[:64],
            "symbol": sym,
            "family": "MS_HYBRID_COMP",
            "family_name": "HYBRID_MICRO_CLASSIC_COMPOSITE",
            "tf": 15,
            "idxs": list(idxs),
            "components": [
                {
                    "candidate_id": all_legs[i]["candidate_id"],
                    "family": all_legs[i]["family"],
                    "tf": int(all_legs[i]["tf"]),
                    "params": dict(all_legs[i]["params"]),
                }
                for i in idxs
            ],
            "max_spread": max_sp,
            "enable_trail": bool(enable_trail),
            "sizing_mode": "atr_norm",
            "target_risk_usd": float(target_risk_usd),
            "disc_tier": ev["tier"],
            "disc_score": ev["score"],
            "diag_score": ev["diag_score"],
            "disc_viability": ev["viability"],
            "disc_15_19": ev["seg_a"],
            "disc_21_26": ev["seg_b"],
            "disc_combined": ev["combined"],
            "disc_ts": ev["trade_ts"],
        }

    evaluated: List[Dict[str, Any]] = []
    for i in range(n_ms):
        for j in range(n_ms, n_all):
            if pair_ok[i][j]:
                for tr_flag in (True, False):
                    evaluated.append(_eval_hybrid_tuple((i, j), tr_flag))

    evaluated.sort(
        key=lambda x: (
            1 if x["disc_tier"] != "REJECTED" else 0,
            float(x["disc_score"]) if x["disc_tier"] != "REJECTED" else 0.0,
            float(x["diag_score"]),
        ),
        reverse=True,
    )
    seed_2x: List[Tuple[int, int]] = []
    seen_2x = set()
    for e in evaluated:
        tup = tuple(e["idxs"])
        if len(tup) == 2 and tup not in seen_2x:
            seen_2x.add(tup)
            seed_2x.append((tup[0], tup[1]))
            if len(seed_2x) >= 12:
                break

    seen_3x = set()
    for a, b in seed_2x:
        for k in range(n_all):
            if k in (a, b) or not (pair_ok[a][k] and pair_ok[b][k]):
                continue
            tup = tuple(sorted((a, b, k)))
            if tup not in seen_3x and _is_hybrid(tup):
                seen_3x.add(tup)
                for tr_flag in (True, False):
                    evaluated.append(_eval_hybrid_tuple(tup, tr_flag))

    if return_all:
        return evaluated
    return [e for e in evaluated if e["disc_tier"] != "REJECTED"]


def run_symbol_plan2_wave2(
    symbol: str,
    out_dir: Path,
    workers: int = 4,
    timeframes: Sequence[int] = MS_TIMEFRAMES,
    max_holdout_finalists: int = 14,
    target_risk_usd: float = TARGET_RISK_USD_DEFAULT,
    micro_cache_path: Optional[Path] = None,
    skip_holdout: bool = False,
) -> Dict[str, Any]:
    """
    Wave 2 Expansion for 1 symbol:
      - Evaluates `MS_07..MS_12` (`960` configs) + `MS_01..MS_06` Discovery survivors
        + representative orthogonal classic/swarm OHLC families
        (`TA_01, TA_03, TA_14, SE_02, SW_03, SW_04, MR_01, KX_01, QX_01`).
      - Searches BOTH `enable_trail=True` and `enable_trail=False` Hybrid `2X/3X`
        composites (`>=1 MS_*` + `>=1 classic/swarm`) plus `MS_07..MS_12` standalone.
      - Saves `<sym>_plan2_w2_ms_report.json` (never overwrites Wave 1).
    """
    t0 = time.time()
    sym = symbol.upper()
    tfs = [int(t) for t in timeframes]
    max_sp = float(DEFAULT_SPREAD_LIMITS.get(sym, 2.5))
    n_workers = min(max(1, int(workers)), os.cpu_count() or 4, 16)

    cache_pq = micro_cache_path if micro_cache_path is not None else ensure_disc_micro_m15_cache(sym, workers=n_workers)
    tf_seg_cache: Dict[int, List[Dict[str, Any]]] = {}
    for tf_min in sorted(set([15, *tfs])):
        tf_seg_cache[tf_min] = load_symbol_tf_micro_segments(
            sym, tf_min=tf_min, workers=n_workers, cache_path=cache_pq
        )

    w2_survivors: List[Dict[str, Any]] = []
    w1_survivors: List[Dict[str, Any]] = []
    ms_pos_near_misses: List[Dict[str, Any]] = []
    classic_survivors: List[Dict[str, Any]] = []
    classic_near_misses: List[Dict[str, Any]] = []
    diag_pool: List[Dict[str, Any]] = []
    family_summary: Dict[str, Dict[str, int]] = {}
    tested_configs = 0

    for fam in (*MS_WAVE2_FAMILIES, *MS_WAVE1_FAMILIES):
        grid = build_ms_family_grid(fam)
        fam_tested = 0
        fam_surv = 0
        is_w2 = fam in MS_WAVE2_FAMILIES
        for tf_min in tfs:
            segments = tf_seg_cache[tf_min]
            inds = [precompute_ms_indicators(fam, ctx) for ctx in segments]
            tf_hits = 0
            for gi, base_params in enumerate(grid):
                params = dict(base_params)
                params["sizing_mode"] = "atr_norm"
                params["target_risk_usd"] = float(target_risk_usd)
                tested_configs += 1
                fam_tested += 1
                seg_sigs = []
                tot_cnt = 0
                for ind in inds:
                    s, sl_a, tp_a, cnt = compute_ms_signals(fam, ind, params, max_sp)
                    seg_sigs.append((s, sl_a, tp_a))
                    tot_cnt += cnt
                if tot_cnt < 35:
                    continue
                roll_flat = int(params.get("roll_flat", -1))
                ev = evaluate_ta_candidate(
                    segments, seg_sigs, max_spread=max_sp,
                    rollover_flat=roll_flat, target_risk_usd=float(target_risk_usd),
                )
                rec: Dict[str, Any] = {
                    "candidate_id": f"{sym}_{fam}_M{tf_min}_{gi:04d}",
                    "symbol": sym,
                    "family": fam,
                    "family_name": MS_FAMILY_NAMES.get(fam, fam),
                    "tf": tf_min,
                    "params": params,
                    "max_spread": max_sp,
                    "sizing_mode": "atr_norm",
                    "target_risk_usd": float(target_risk_usd),
                    "disc_tier": ev["tier"],
                    "disc_score": ev["score"],
                    "diag_score": ev["diag_score"],
                    "disc_viability": ev["viability"],
                    "disc_15_19": ev["seg_a"],
                    "disc_21_26": ev["seg_b"],
                    "disc_combined": ev["combined"],
                }
                if is_w2:
                    diag_pool.append(rec)
                if ev["tier"] != "REJECTED":
                    fam_surv += 1
                    tf_hits += 1
                    rec_surv = dict(rec)
                    rec_surv["disc_ts"] = ev["trade_ts"]
                    (w2_survivors if is_w2 else w1_survivors).append(rec_surv)
                elif _is_pos_both_eras(rec):
                    rec_nm = dict(rec)
                    rec_nm["disc_ts"] = ev["trade_ts"]
                    ms_pos_near_misses.append(rec_nm)
            print(f"  [W2 MS DISC {sym} {fam} M{tf_min}] grid={len(grid)} | survivors={tf_hits}", flush=True)
        family_summary[fam] = {"tested": fam_tested, "disc_survivors": fam_surv}

    # Evaluate representative classic/swarm OHLC families for Hybrid MS x Classic composites
    for fam in CLASSIC_HYBRID_FAMILIES:
        grid = build_family_grid(fam)
        fam_tested = 0
        fam_surv = 0
        for tf_min in tfs:
            segments = tf_seg_cache[tf_min]
            inds = [precompute_family_indicators(fam, ctx) for ctx in segments]
            eval_idxs = _prescreen_classic_indices(fam, segments, inds, grid, max_sp, sym, top_k=48)
            for gi in eval_idxs:
                params = dict(grid[gi])
                params["sizing_mode"] = "atr_norm"
                params["target_risk_usd"] = float(target_risk_usd)
                tested_configs += 1
                fam_tested += 1
                seg_sigs = []
                tot_cnt = 0
                for ind in inds:
                    s, sl_a, tp_a, cnt = compute_family_signals(fam, ind, params, max_sp)
                    seg_sigs.append((s, sl_a, tp_a))
                    tot_cnt += cnt
                if tot_cnt < 35:
                    continue
                roll_flat = int(params["roll_flat"]) if "roll_flat" in params else (1 if tf_min <= 30 else 0)
                ev = evaluate_ta_candidate(
                    segments, seg_sigs, max_spread=max_sp,
                    rollover_flat=roll_flat, target_risk_usd=float(target_risk_usd),
                )
                rec = {
                    "candidate_id": f"{sym}_{fam}_M{tf_min}_{gi:04d}",
                    "symbol": sym,
                    "family": fam,
                    "family_name": fam,
                    "tf": tf_min,
                    "params": params,
                    "max_spread": max_sp,
                    "sizing_mode": "atr_norm",
                    "target_risk_usd": float(target_risk_usd),
                    "disc_tier": ev["tier"],
                    "disc_score": ev["score"],
                    "diag_score": ev["diag_score"],
                    "disc_viability": ev["viability"],
                    "disc_15_19": ev["seg_a"],
                    "disc_21_26": ev["seg_b"],
                    "disc_combined": ev["combined"],
                }
                if ev["tier"] != "REJECTED":
                    fam_surv += 1
                    rec_surv = dict(rec)
                    rec_surv["disc_ts"] = ev["trade_ts"]
                    classic_survivors.append(rec_surv)
                elif _is_pos_both_eras(rec):
                    rec_nm = dict(rec)
                    rec_nm["disc_ts"] = ev["trade_ts"]
                    classic_near_misses.append(rec_nm)
        family_summary[fam] = {"tested": fam_tested, "disc_survivors": fam_surv}
        print(f"  [W2 CLASSIC {sym} {fam}] tested={fam_tested} | survivors={fam_surv}", flush=True)

    ms_all_surv = w2_survivors + w1_survivors
    ms_comp_pool = _select_orthogonal_comp_pool(
        ms_all_surv, ms_pos_near_misses, limit=14, min_formal=8, ov_pct=25.0
    )
    classic_pool = _select_orthogonal_comp_pool(
        classic_survivors, classic_near_misses, limit=18, min_formal=18, ov_pct=25.0
    )
    hybrid_survivors = _build_hybrid_composites(
        sym, tf_seg_cache[15], ms_comp_pool, classic_pool, max_sp, float(target_risk_usd)
    )
    pure_ms_composites = _build_ms_composites(
        sym, tf_seg_cache[15], ms_comp_pool, max_sp, float(target_risk_usd)
    )
    print(
        f"[W2 COMP {sym}] ms_w2={len(w2_survivors)} | ms_w1={len(w1_survivors)} | "
        f"ms_pool={len(ms_comp_pool)} (fb={len(ms_pos_near_misses)}) | "
        f"classic={len(classic_survivors)} (pool={len(classic_pool)}) | "
        f"hybrid_comp={len(hybrid_survivors)} | pure_ms_comp={len(pure_ms_composites)}",
        flush=True,
    )

    existing_disc_ts = _load_v5_existing_disc_ts_from_micro(sym, tf_seg_cache, m15_cache_path=cache_pq)
    w2_survivors.sort(
        key=lambda x: (2 if x["disc_tier"] in ("STRICT_DISC", "HIGH_FREQ_DISC") else 1, x["disc_score"]),
        reverse=True,
    )
    hybrid_survivors.sort(
        key=lambda x: (2 if x["disc_tier"] in ("STRICT_DISC", "HIGH_FREQ_DISC") else 1, x["disc_score"]),
        reverse=True,
    )
    pure_ms_composites.sort(
        key=lambda x: (2 if x["disc_tier"] in ("STRICT_DISC", "HIGH_FREQ_DISC") else 1, x["disc_score"]),
        reverse=True,
    )

    finalists: List[Dict[str, Any]] = []
    per_fam_counts: Dict[str, int] = {}

    def _try_add(cand: Dict[str, Any], enforce_cap: int = 2) -> bool:
        if cand["candidate_id"] in {f["candidate_id"] for f in finalists}:
            return False
        fam_k = str(cand["family"]).upper()
        if enforce_cap > 0 and per_fam_counts.get(fam_k, 0) >= enforce_cap:
            return False
        if any(_sym_overlap_pct(cand.get("disc_ts", []), ex_ts) >= 42.0 for ex_ts in existing_disc_ts):
            return False
        if any(_sym_overlap_pct(cand.get("disc_ts", []), sel.get("disc_ts", [])) >= 35.0 for sel in finalists):
            return False
        code_str = render_ms_strategy(cand)
        smoke = smoke_test_rendered_strategy(code_str, symbol=sym)
        if not smoke["ok"]:
            print(f"  [GATE-0 FAIL] {cand['candidate_id']} smoke={smoke}", flush=True)
            return False
        cand["code_str"] = code_str
        cand["smoke"] = smoke
        finalists.append(cand)
        per_fam_counts[fam_k] = per_fam_counts.get(fam_k, 0) + 1
        return True

    standalone_cap = max(2, min(6, max_holdout_finalists // 2))
    for cand in w2_survivors:
        if len(finalists) >= standalone_cap:
            break
        _try_add(cand, enforce_cap=2)

    hyb_trail = [h for h in hybrid_survivors if h.get("enable_trail", True)]
    hyb_notrail = [h for h in hybrid_survivors if not h.get("enable_trail", True)]
    for cand_t, cand_nt in zip(hyb_trail, hyb_notrail):
        if len(finalists) >= max_holdout_finalists:
            break
        _try_add(cand_t, enforce_cap=8)
        if len(finalists) >= max_holdout_finalists:
            break
        _try_add(cand_nt, enforce_cap=8)
    for cand in hybrid_survivors + pure_ms_composites + w2_survivors:
        if len(finalists) >= max_holdout_finalists:
            break
        _try_add(cand, enforce_cap=0)

    if not skip_holdout and finalists:
        print(f"[PLAN2 W2 HOLDOUT {sym}] gate0_finalists={len(finalists)} | workers={n_workers}", flush=True)
        evaluate_plan2_raw_holdout(sym, finalists, workers=n_workers)

    certified = [f for f in finalists if f.get("holdout_tier") in CERTIFIED_TIERS]
    for f in finalists:
        f.pop("disc_ts", None)
        if not skip_holdout and f.get("holdout_tier") not in CERTIFIED_TIERS:
            f.pop("code_str", None)
            for tk in ("holdout_15_19_tr", "holdout_21_26_tr", "holdout_15_19_stress_tr", "holdout_21_26_stress_tr"):
                f.pop(tk, None)

    diag_pool.sort(key=lambda x: (1 if x["disc_tier"] != "REJECTED" else 0, x["diag_score"]), reverse=True)
    top_diag = diag_pool[:10]

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{sym.lower()}_plan2_w2_ms_report.json"
    report = {
        "symbol": sym,
        "plan": "PLAN2_TICK_MICROSTRUCTURE_WAVE2",
        "wave": "wave2",
        "families": list((*MS_WAVE2_FAMILIES, *MS_WAVE1_FAMILIES, *CLASSIC_HYBRID_FAMILIES)),
        "timeframes": tfs,
        "target_risk_usd": float(target_risk_usd),
        "tested_configs": int(tested_configs),
        "family_summary": family_summary,
        "w2_disc_survivors_count": len(w2_survivors),
        "w1_disc_survivors_count": len(w1_survivors),
        "ms_comp_pool_count": len(ms_comp_pool),
        "classic_disc_survivors_count": len(classic_survivors),
        "classic_comp_pool_count": len(classic_pool),
        "hybrid_comp_survivors_count": len(hybrid_survivors),
        "pure_ms_comp_survivors_count": len(pure_ms_composites),
        "disc_survivors_count": len(ms_all_surv),
        "comp_survivors_count": len(hybrid_survivors) + len(pure_ms_composites),
        "holdout_finalists_count": len(finalists),
        "certified_count": len(certified),
        "elapsed_s": round(time.time() - t0, 1),
        "top_disc_diagnostic": top_diag,
        "finalists": finalists,
    }
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"[DONE PLAN2 W2 {sym}] tested={tested_configs} | ms_w2={len(w2_survivors)} | "
        f"hybrid_comp={len(hybrid_survivors)} | cert={len(certified)}/{len(finalists)} | "
        f"elapsed={report['elapsed_s']}s | saved={out_path}",
        flush=True,
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plan 2: Causal Intra-Bar Raw-Tick Microstructure Discovery & Blind Holdout Certifier."
    )
    parser.add_argument("--wave", default="wave1", choices=("wave1", "wave2"), help="wave1 (MS_01..MS_06) or wave2 (MS_07..MS_12 + Hybrid MS x Classic)")
    parser.add_argument("--symbols", required=True, help="Comma-separated FX symbols (e.g. EURGBP,GBPCHF)")
    parser.add_argument("--timeframes", default="60,120,180,240")
    parser.add_argument("--families", default="")
    parser.add_argument("--max-holdout-finalists", type=int, default=12)
    parser.add_argument("--target-risk-usd", type=float, default=TARGET_RISK_USD_DEFAULT)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out-dir", default="/kaggle/working")
    parser.add_argument("--skip-holdout", action="store_true")
    args = parser.parse_args()

    wave = str(args.wave).lower()
    symbols = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
    tfs = [int(t.strip()) for t in args.timeframes.split(",") if t.strip()]
    out_dir = Path(args.out_dir)

    if wave == "wave2":
        max_fin = 14 if args.max_holdout_finalists == 12 else int(args.max_holdout_finalists)
        for sym in symbols:
            run_symbol_plan2_wave2(
                symbol=sym,
                out_dir=out_dir,
                workers=int(args.workers),
                timeframes=tfs,
                max_holdout_finalists=max_fin,
                target_risk_usd=float(args.target_risk_usd),
                skip_holdout=bool(args.skip_holdout),
            )
    else:
        fams = (
            [f.strip().upper() for f in args.families.split(",") if f.strip()]
            if args.families.strip()
            else list(MS_WAVE1_FAMILIES)
        )
        for sym in symbols:
            run_symbol_plan2(
                symbol=sym,
                out_dir=out_dir,
                workers=int(args.workers),
                timeframes=tfs,
                families=fams,
                max_holdout_finalists=int(args.max_holdout_finalists),
                target_risk_usd=float(args.target_risk_usd),
                skip_holdout=bool(args.skip_holdout),
            )


if __name__ == "__main__":
    main()
