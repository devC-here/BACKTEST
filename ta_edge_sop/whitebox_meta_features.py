#!/usr/bin/env python3
"""
Wave 10 v5.2 White-Box Meta-Labeling Strictly-Causal Feature Engine
(`ta_edge_sop/whitebox_meta_features.py`).
================================================================================
Pure NumPy / Pandas / Numba strictly-causal feature extraction shared by the
Wave 10 K1 tick-chunk dispatcher and the local white-box meta-model evaluator.

Guarantees:
  1. Completed-bar indexing: reuses `build_causal_time_bars` and
     `resample_causal_bars` (`closed='left', label='right'` on ticks ->
     `bar_close_ms = bar_open_ms + tf_min * 60_000`) and looks up ONLY completed
     bars via `np.searchsorted(bar_close_ms, entry_time_ms, side='right') - 1`.
  2. Intra-bar microstructure (`m15_ofi`, `m15_rv`, `m15_bv`, `m15_jump_share_4`):
     strictly confined to ticks inside each completed M15 bar `[open_ms, close_ms)`.
  3. Zero future-fill / zero `inf`: warmup gaps emit `np.nan` in `float32`.
  4. Online closed-trade state (`STATE_FEATURE_NAMES`): era-reset min-heap event
     stream revealing ONLY trades with `exit_time_ms < entry_time_ms` (strict `<`).
"""
from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
from collections import defaultdict, deque
import heapq
import math
from pathlib import Path
import sys
import time
from typing import Any, Deque, Dict, List, Tuple

import numpy as np
import pandas as pd

try:
    from numba import njit
    _HAS_NUMBA = True
except ImportError:
    _HAS_NUMBA = False

    def njit(*args, **kwargs):
        if len(args) == 1 and callable(args[0]) and not kwargs:
            return args[0]
        return lambda fn: fn

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ta_edge_sop.lib.indicators import garman_klass_vol  # noqa: E402
from ta_edge_sop.ta_core import atr, ema, er  # noqa: E402
from tick_engine.core.causal_bars import (  # noqa: E402
    build_causal_time_bars,
    resample_causal_bars,
)
from tick_engine.core.engine import TICK_DTYPE  # noqa: E402

# ------------------------------------------------------------------------------
# Shared Feature Contract (used verbatim by dispatcher & evaluator)
# ------------------------------------------------------------------------------
ENTRY_FEATURE_NAMES: Tuple[str, ...] = (
    "spread_to_atr_ratio",
    "sl_to_atr_ratio",
    "tp_to_sl_ratio",
    "vol_regime_ratio",
    "gk_vol_zscore",
    "h1_er20",
    "h4_er20",
    "dir_htf_align",
    "dir_d1_mom",
    "dir_ofi_align",
    "micro_jump_share",
    "is_thin_hour",
    "is_peak_session",
    "fri_close_prox",
)

STATE_FEATURE_NAMES: Tuple[str, ...] = (
    "strat_roll20_exp_r",
    "ac_roll50_exp_r",
    "port_dd_state",
)

_M1_MS: int = 60_000
_M15_MS: int = 15 * 60_000
_H1_MS: int = 60 * 60_000
_H4_MS: int = 240 * 60_000
_DAY_MS: int = 86_400_000
_HALF_PI: float = 0.5 * math.pi

_EU_UK_INDICES = frozenset({"GER40", "FRXEUR", "UKXGBP"})
_HK_INDICES = frozenset({"HKXHKD"})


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


# ------------------------------------------------------------------------------
# Intra-Bar Microstructure Kernel (OFI + 1-min Sub-Return RV / BV)
# ------------------------------------------------------------------------------
@njit(cache=False)
def _compute_m15_micro_numba(
    timestamps: np.ndarray,
    bids: np.ndarray,
    asks: np.ndarray,
    m15_open_bins: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Single-pass strictly causal computation of `(m15_ofi, m15_rv, m15_bv)` aligned
    1-to-1 with completed M15 bar bins (`m15_open_bins = (close_ms - 900_000) // 900_000`).

    - `m15_ofi`: `(up_ticks - down_ticks) / max(total_ticks, 1)` from intra-bar mid diffs.
    - `m15_rv`: `sum(r_j^2)` over intra-bar 1-min mid-price log-returns.
    - `m15_bv`: `(pi / 2) * sum(|r_j| * |r_{j-1}|)` over intra-bar 1-min log-returns.
    """
    n_bars = m15_open_bins.shape[0]
    ofi_out = np.zeros(n_bars, dtype=np.float64)
    rv_out = np.zeros(n_bars, dtype=np.float64)
    bv_out = np.zeros(n_bars, dtype=np.float64)
    n_ticks = timestamps.shape[0]
    if n_bars == 0 or n_ticks == 0:
        return ofi_out, rv_out, bv_out

    bar_ptr = 0
    in_bar = False
    cur_bin = np.int64(0)

    up_ticks = np.int64(0)
    down_ticks = np.int64(0)
    total_ticks = np.int64(0)
    prev_mid = 0.0

    cur_m1_bin = np.int64(0)
    cur_m1_close = 0.0
    has_cur_m1 = False
    prev_m1_close = 0.0
    has_prev_m1 = False
    prev_abs_r = 0.0
    has_prev_r = False
    rv_acc = 0.0
    bv_acc = 0.0

    for i in range(n_ticks):
        mid = 0.5 * (bids[i] + asks[i])
        if not np.isfinite(mid):
            continue
        t_ms = timestamps[i]
        b_bin = t_ms // _M15_MS
        m1_bin = t_ms // _M1_MS

        if in_bar and b_bin != cur_bin:
            # Finalize last occupied 1-min sub-bucket inside the closing M15 bar.
            if has_cur_m1:
                if has_prev_m1 and prev_m1_close > 0.0 and cur_m1_close > 0.0:
                    r_val = math.log(cur_m1_close / prev_m1_close)
                    rv_acc += r_val * r_val
                    abs_r = abs(r_val)
                    if has_prev_r:
                        bv_acc += prev_abs_r * abs_r
                    prev_abs_r = abs_r
                    has_prev_r = True
            denom = total_ticks if total_ticks > 1 else np.int64(1)
            ofi_out[bar_ptr] = float(up_ticks - down_ticks) / float(denom)
            rv_out[bar_ptr] = rv_acc
            bv_out[bar_ptr] = _HALF_PI * bv_acc
            bar_ptr += 1
            in_bar = False
            if bar_ptr >= n_bars:
                break

        if not in_bar:
            while bar_ptr < n_bars and m15_open_bins[bar_ptr] < b_bin:
                bar_ptr += 1
            if bar_ptr >= n_bars:
                break
            if m15_open_bins[bar_ptr] != b_bin:
                continue
            in_bar = True
            cur_bin = b_bin
            up_ticks = np.int64(0)
            down_ticks = np.int64(0)
            total_ticks = np.int64(1)
            prev_mid = mid

            cur_m1_bin = m1_bin
            cur_m1_close = mid
            has_cur_m1 = mid > 0.0
            prev_m1_close = 0.0
            has_prev_m1 = False
            prev_abs_r = 0.0
            has_prev_r = False
            rv_acc = 0.0
            bv_acc = 0.0
        else:
            total_ticks += 1
            if mid > prev_mid:
                up_ticks += 1
            elif mid < prev_mid:
                down_ticks += 1
            prev_mid = mid

            if mid > 0.0:
                if not has_cur_m1:
                    cur_m1_bin = m1_bin
                    cur_m1_close = mid
                    has_cur_m1 = True
                elif m1_bin == cur_m1_bin:
                    cur_m1_close = mid
                else:
                    if has_prev_m1 and prev_m1_close > 0.0 and cur_m1_close > 0.0:
                        r_val = math.log(cur_m1_close / prev_m1_close)
                        rv_acc += r_val * r_val
                        abs_r = abs(r_val)
                        if has_prev_r:
                            bv_acc += prev_abs_r * abs_r
                        prev_abs_r = abs_r
                        has_prev_r = True
                    prev_m1_close = cur_m1_close
                    has_prev_m1 = True
                    cur_m1_bin = m1_bin
                    cur_m1_close = mid

    if in_bar and bar_ptr < n_bars:
        if has_cur_m1 and has_prev_m1 and prev_m1_close > 0.0 and cur_m1_close > 0.0:
            r_val = math.log(cur_m1_close / prev_m1_close)
            rv_acc += r_val * r_val
            abs_r = abs(r_val)
            if has_prev_r:
                bv_acc += prev_abs_r * abs_r
        denom = total_ticks if total_ticks > 1 else np.int64(1)
        ofi_out[bar_ptr] = float(up_ticks - down_ticks) / float(denom)
        rv_out[bar_ptr] = rv_acc
        bv_out[bar_ptr] = _HALF_PI * bv_acc

    return ofi_out, rv_out, bv_out


def _compute_m15_micro_numpy(
    timestamps: np.ndarray,
    bids: np.ndarray,
    asks: np.ndarray,
    m15_open_bins: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pure NumPy fallback matching `_compute_m15_micro_numba`."""
    n_bars = len(m15_open_bins)
    ofi_out = np.zeros(n_bars, dtype=np.float64)
    rv_out = np.zeros(n_bars, dtype=np.float64)
    bv_out = np.zeros(n_bars, dtype=np.float64)
    if n_bars == 0 or len(timestamps) == 0:
        return ofi_out, rv_out, bv_out

    mid = 0.5 * (bids + asks)
    valid_m = np.isfinite(mid)
    if not np.any(valid_m):
        return ofi_out, rv_out, bv_out
    ts_v = timestamps[valid_m]
    mid_v = mid[valid_m]
    b_bins = ts_v // _M15_MS
    bar_idx = np.searchsorted(m15_open_bins, b_bins, side="left")
    in_range = (bar_idx < n_bars) & (m15_open_bins[np.minimum(bar_idx, n_bars - 1)] == b_bins)
    if not np.any(in_range):
        return ofi_out, rv_out, bv_out

    ts_v = ts_v[in_range]
    mid_v = mid_v[in_range]
    bar_idx = bar_idx[in_range]

    tot = np.bincount(bar_idx, minlength=n_bars).astype(np.int64)
    if len(mid_v) > 1:
        same_bar = bar_idx[1:] == bar_idx[:-1]
        dm = mid_v[1:] - mid_v[:-1]
        up = np.bincount(bar_idx[1:][same_bar & (dm > 0.0)], minlength=n_bars).astype(np.int64)
        dn = np.bincount(bar_idx[1:][same_bar & (dm < 0.0)], minlength=n_bars).astype(np.int64)
        ofi_out = (up - dn).astype(np.float64) / np.maximum(tot, 1).astype(np.float64)

    pos = mid_v > 0.0
    if np.any(pos):
        m1_bins = ts_v[pos] // _M1_MS
        pos_bar = bar_idx[pos]
        pos_mid = mid_v[pos]
        # Last tick within each occupied 1-min bucket
        is_last = np.empty(len(m1_bins), dtype=np.bool_)
        is_last[-1] = True
        if len(m1_bins) > 1:
            is_last[:-1] = (m1_bins[1:] != m1_bins[:-1]) | (pos_bar[1:] != pos_bar[:-1])
        c_bar = pos_bar[is_last]
        c_mid = pos_mid[is_last]
        if len(c_mid) > 1:
            sb = c_bar[1:] == c_bar[:-1]
            r = np.zeros(len(c_mid) - 1, dtype=np.float64)
            r[sb] = np.log(c_mid[1:][sb] / c_mid[:-1][sb])
            r_bar = c_bar[1:]
            rv_out = np.bincount(r_bar[sb], weights=r[sb] * r[sb], minlength=n_bars).astype(np.float64)
            if len(r) > 1:
                sb2 = sb[1:] & sb[:-1] & (r_bar[1:] == r_bar[:-1])
                abs_r = np.abs(r)
                bv_raw = np.bincount(
                    r_bar[1:][sb2],
                    weights=abs_r[1:][sb2] * abs_r[:-1][sb2],
                    minlength=n_bars,
                ).astype(np.float64)
                bv_out = _HALF_PI * bv_raw

    return ofi_out, rv_out, bv_out


def _ensure_sorted_ticks(ticks: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    """Extracts contiguous sorted `(timestamp, bid, ask, was_sorted)` arrays without copying when sorted."""
    ts = np.ascontiguousarray(ticks["timestamp"], dtype=np.int64)
    bid = np.ascontiguousarray(ticks["bid"], dtype=np.float64)
    ask = np.ascontiguousarray(ticks["ask"], dtype=np.float64)
    was_sorted = not (len(ts) > 1 and bool(np.any(ts[1:] < ts[:-1])))
    if not was_sorted:
        order = np.argsort(ts, kind="mergesort")
        ts = np.ascontiguousarray(ts[order], dtype=np.int64)
        bid = np.ascontiguousarray(bid[order], dtype=np.float64)
        ask = np.ascontiguousarray(ask[order], dtype=np.float64)
    return ts, bid, ask, was_sorted


def _sanitize_f64_to_f32(arr: np.ndarray) -> np.ndarray:
    """Converts float64 array to float32, mapping any non-finite values to `np.nan` (never `inf`)."""
    a = np.asarray(arr, dtype=np.float64)
    out = np.where(np.isfinite(a), a, np.nan).astype(np.float32)
    if out.size > 0:
        bad = ~np.isfinite(out)
        if np.any(bad):
            out[bad] = np.nan
    return out


def _causal_bar_lookup(values: np.ndarray, idx_arr: np.ndarray) -> np.ndarray:
    """Looks up bar-level array at `idx_arr`, placing `np.nan` whenever `idx_arr < 0`."""
    out = np.full(len(idx_arr), np.nan, dtype=np.float64)
    if len(values) == 0 or len(idx_arr) == 0:
        return out
    valid = idx_arr >= 0
    if np.any(valid):
        out[valid] = values[idx_arr[valid]]
    return out


def _empty_float64() -> np.ndarray:
    return np.empty(0, dtype=np.float64)


def _empty_int64() -> np.ndarray:
    return np.empty(0, dtype=np.int64)


def _bar_close_ms_from_df(bars: pd.DataFrame) -> np.ndarray:
    """Extracts exact int64 UTC epoch-ms close timestamps from causal bars DataFrame."""
    if bars is None or bars.empty:
        return _empty_int64()
    if "close_time_ms" in bars.columns:
        return bars["close_time_ms"].to_numpy(dtype=np.int64, copy=True)
    idx_ms = bars.index.as_unit("ms")
    return idx_ms.astype("int64").to_numpy(dtype=np.int64, copy=True)


# ------------------------------------------------------------------------------
# Chunk-Level Strictly Causal Context Builder
# ------------------------------------------------------------------------------
def build_chunk_causal_context(
    ticks: np.ndarray,
    pip_size: float,
    symbol: str,
) -> Dict[str, Any]:
    """
    Builds shared strictly-causal bar & microstructure context once per
    `(symbol, era, chunk)` tick array.

    Completed-bar convention matches `tick_engine.core.causal_bars`:
      - M15 ticks in `[bar_open_ms, bar_close_ms)` -> labeled `bar_close_ms = bar_open_ms + 15*60_000`.
      - H1/H4 resampled from M15 via `resample_causal_bars` (`closed='right', label='right'`).
    """
    ps = float(pip_size)
    if not np.isfinite(ps) or ps <= 0.0:
        raise ValueError(f"pip_size must be finite and > 0, got {pip_size!r}")
    sym = str(symbol).strip().upper()
    _assert_no_excluded_tokens(sym, f"symbol {sym!r}")

    empty_ctx: Dict[str, Any] = {
        "symbol": sym,
        "m15_close_ms": _empty_int64(),
        "h1_close_ms": _empty_int64(),
        "h4_close_ms": _empty_int64(),
        "h1_atr14": _empty_float64(),
        "h1_atr100": _empty_float64(),
        "h4_atr14": _empty_float64(),
        "h4_ema50": _empty_float64(),
        "h4_close": _empty_float64(),
        "h1_close": _empty_float64(),
        "h1_close_shift24": _empty_float64(),
        "vol_regime_ratio": _empty_float64(),
        "gk_vol_zscore": _empty_float64(),
        "h1_er20": _empty_float64(),
        "h4_er20": _empty_float64(),
        "m15_ofi": _empty_float64(),
        "m15_rv": _empty_float64(),
        "m15_bv": _empty_float64(),
        "m15_jump_share_4": _empty_float64(),
    }
    if ticks is None or len(ticks) == 0:
        return empty_ctx

    ts, bid, ask, was_sorted = _ensure_sorted_ticks(ticks)
    if len(ts) == 0:
        return empty_ctx

    # Avoid unnecessary structured-array copy when caller passed sorted TICK_DTYPE.
    if ticks.dtype == TICK_DTYPE and was_sorted:
        ticks_sorted = ticks
    else:
        ticks_sorted = np.empty(len(ts), dtype=TICK_DTYPE)
        ticks_sorted["timestamp"] = ts
        ticks_sorted["bid"] = bid
        ticks_sorted["ask"] = ask

    m15 = build_causal_time_bars(ticks_sorted, timeframe_min=15, pip_size=ps)
    if m15.empty:
        return empty_ctx
    m15 = m15.sort_index()
    h1 = resample_causal_bars(m15, timeframe_min=60, pip_size=ps)
    h4 = resample_causal_bars(m15, timeframe_min=240, pip_size=ps)

    m15_close_ms = _bar_close_ms_from_df(m15)
    h1_close_ms = _bar_close_ms_from_df(h1)
    h4_close_ms = _bar_close_ms_from_df(h4)

    # --- H1 features ---
    n_h1 = len(h1_close_ms)
    if n_h1 > 0:
        h1_o = h1["open"].to_numpy(dtype=np.float64, copy=False)
        h1_h = h1["high"].to_numpy(dtype=np.float64, copy=False)
        h1_l = h1["low"].to_numpy(dtype=np.float64, copy=False)
        h1_c = h1["close"].to_numpy(dtype=np.float64, copy=True)

        h1_atr14 = atr(h1_h, h1_l, h1_c, 14)
        h1_atr100 = atr(h1_h, h1_l, h1_c, 100)
        h1_close_shift24 = pd.Series(h1_c, dtype=np.float64).shift(24).to_numpy(np.float64)
        vol_regime_ratio = h1_atr14 / np.maximum(h1_atr100, 1e-6)

        gk_raw = garman_klass_vol(h1_o, h1_h, h1_l, h1_c, window=20)
        gk_s = pd.Series(gk_raw, dtype=np.float64)
        gk_mu = gk_s.rolling(100, min_periods=30).mean().to_numpy(np.float64)
        gk_sd = gk_s.rolling(100, min_periods=30).std(ddof=0).to_numpy(np.float64)
        gk_vol_zscore = np.full(n_h1, np.nan, dtype=np.float64)
        valid_gk = np.isfinite(gk_raw) & np.isfinite(gk_mu) & np.isfinite(gk_sd)
        if np.any(valid_gk):
            gk_vol_zscore[valid_gk] = np.clip(
                (gk_raw[valid_gk] - gk_mu[valid_gk]) / np.maximum(gk_sd[valid_gk], 1e-12),
                -4.0,
                4.0,
            )

        h1_er20 = er(h1_c, 20)
    else:
        h1_c = _empty_float64()
        h1_atr14 = _empty_float64()
        h1_atr100 = _empty_float64()
        h1_close_shift24 = _empty_float64()
        vol_regime_ratio = _empty_float64()
        gk_vol_zscore = _empty_float64()
        h1_er20 = _empty_float64()

    # --- H4 features ---
    n_h4 = len(h4_close_ms)
    if n_h4 > 0:
        h4_h = h4["high"].to_numpy(dtype=np.float64, copy=False)
        h4_l = h4["low"].to_numpy(dtype=np.float64, copy=False)
        h4_c = h4["close"].to_numpy(dtype=np.float64, copy=True)

        h4_atr14 = atr(h4_h, h4_l, h4_c, 14)
        h4_ema50 = ema(h4_c, 50)
        h4_er20 = er(h4_c, 20)
    else:
        h4_c = _empty_float64()
        h4_atr14 = _empty_float64()
        h4_ema50 = _empty_float64()
        h4_er20 = _empty_float64()

    # --- M15 microstructure features (strictly intra-bar) ---
    m15_open_bins = (m15_close_ms - _M15_MS) // _M15_MS
    if _HAS_NUMBA:
        m15_ofi, m15_rv, m15_bv = _compute_m15_micro_numba(ts, bid, ask, m15_open_bins)
    else:
        m15_ofi, m15_rv, m15_bv = _compute_m15_micro_numpy(ts, bid, ask, m15_open_bins)

    n_m15 = len(m15_close_ms)
    m15_jump_share_4 = np.full(n_m15, np.nan, dtype=np.float64)
    if n_m15 >= 4:
        rv4 = pd.Series(m15_rv, dtype=np.float64).rolling(4, min_periods=4).sum().to_numpy(np.float64)
        bv4 = pd.Series(m15_bv, dtype=np.float64).rolling(4, min_periods=4).sum().to_numpy(np.float64)
        valid_jb = np.isfinite(rv4) & np.isfinite(bv4)
        if np.any(valid_jb):
            m15_jump_share_4[valid_jb] = np.clip(
                np.maximum(0.0, rv4[valid_jb] - bv4[valid_jb]) / np.maximum(rv4[valid_jb], 1e-12),
                0.0,
                1.0,
            )

    return {
        "symbol": sym,
        "m15_close_ms": m15_close_ms,
        "h1_close_ms": h1_close_ms,
        "h4_close_ms": h4_close_ms,
        "h1_atr14": h1_atr14,
        "h1_atr100": h1_atr100,
        "h4_atr14": h4_atr14,
        "h4_ema50": h4_ema50,
        "h4_close": h4_c,
        "h1_close": h1_c,
        "h1_close_shift24": h1_close_shift24,
        "vol_regime_ratio": vol_regime_ratio,
        "gk_vol_zscore": gk_vol_zscore,
        "h1_er20": h1_er20,
        "h4_er20": h4_er20,
        "m15_ofi": m15_ofi,
        "m15_rv": m15_rv,
        "m15_bv": m15_bv,
        "m15_jump_share_4": m15_jump_share_4,
    }


# ------------------------------------------------------------------------------
# Entry-Tick Feature Extraction (14 strictly causal float32 features)
# ------------------------------------------------------------------------------
def extract_entry_features_for_trades(
    ctx: Dict[str, Any],
    ticks: np.ndarray,
    entry_time_ms: np.ndarray,
    direction: np.ndarray,
    sl_pips: np.ndarray,
    tp_pips: np.ndarray,
    pip_size: float,
) -> Dict[str, np.ndarray]:
    """
    Extracts the 14 `ENTRY_FEATURE_NAMES` as 1D `np.float32` arrays aligned to
    each trade's `entry_time_ms`. Never reads future ticks or uncompleted bars.
    """
    ps = float(pip_size)
    if not np.isfinite(ps) or ps <= 0.0:
        raise ValueError(f"pip_size must be finite and > 0, got {pip_size!r}")

    entry_ts = np.asarray(entry_time_ms, dtype=np.int64).reshape(-1)
    n_trades = len(entry_ts)
    if n_trades == 0:
        return {name: np.empty(0, dtype=np.float32) for name in ENTRY_FEATURE_NAMES}

    dir_arr = np.asarray(direction, dtype=np.float64).reshape(-1)
    sl_arr = np.asarray(sl_pips, dtype=np.float64).reshape(-1)
    tp_arr = np.asarray(tp_pips, dtype=np.float64).reshape(-1)
    if not (len(dir_arr) == n_trades and len(sl_arr) == n_trades and len(tp_arr) == n_trades):
        raise ValueError("entry_time_ms, direction, sl_pips, tp_pips must have identical length")

    # Causal entry-tick spread lookup (never reads a tick with timestamp > entry_time_ms).
    entry_spread_pips = np.full(n_trades, np.nan, dtype=np.float64)
    if ticks is not None and len(ticks) > 0:
        t_ts = ticks["timestamp"]
        t_bid = ticks["bid"]
        t_ask = ticks["ask"]
        n_ticks = len(t_ts)
        idx = np.searchsorted(t_ts, entry_ts, side="left")
        idx = np.clip(idx, 0, n_ticks - 1)
        too_late = t_ts[idx] > entry_ts
        can_dec = too_late & (idx > 0)
        idx = np.where(can_dec, idx - 1, idx)
        valid_tick = t_ts[idx] <= entry_ts
        if np.any(valid_tick):
            sp_raw = (
                np.asarray(t_ask[idx[valid_tick]], dtype=np.float64)
                - np.asarray(t_bid[idx[valid_tick]], dtype=np.float64)
            ) / ps
            entry_spread_pips[valid_tick] = np.maximum(0.0, sp_raw)

    # Strictly completed bar indices (`bar_close_ms <= entry_time_ms`).
    m15_idx = np.searchsorted(ctx["m15_close_ms"], entry_ts, side="right") - 1
    h1_idx = np.searchsorted(ctx["h1_close_ms"], entry_ts, side="right") - 1
    h4_idx = np.searchsorted(ctx["h4_close_ms"], entry_ts, side="right") - 1

    h1_atr14 = _causal_bar_lookup(ctx["h1_atr14"], h1_idx)
    h1_atr14_pips = h1_atr14 / ps
    h1_close = _causal_bar_lookup(ctx["h1_close"], h1_idx)
    h1_close_s24 = _causal_bar_lookup(ctx["h1_close_shift24"], h1_idx)
    vol_regime_ratio = _causal_bar_lookup(ctx["vol_regime_ratio"], h1_idx)
    gk_vol_zscore = _causal_bar_lookup(ctx["gk_vol_zscore"], h1_idx)
    h1_er20 = _causal_bar_lookup(ctx["h1_er20"], h1_idx)

    h4_atr14 = _causal_bar_lookup(ctx["h4_atr14"], h4_idx)
    h4_ema50 = _causal_bar_lookup(ctx["h4_ema50"], h4_idx)
    h4_close = _causal_bar_lookup(ctx["h4_close"], h4_idx)
    h4_er20 = _causal_bar_lookup(ctx["h4_er20"], h4_idx)

    m15_ofi = _causal_bar_lookup(ctx["m15_ofi"], m15_idx)
    micro_jump_share = _causal_bar_lookup(ctx["m15_jump_share_4"], m15_idx)

    spread_to_atr_ratio = entry_spread_pips / np.maximum(h1_atr14_pips, 1e-6)
    sl_to_atr_ratio = sl_arr / np.maximum(h1_atr14_pips, 1e-6)
    tp_to_sl_ratio = tp_arr / np.maximum(sl_arr, 1e-6)

    dir_htf_align = dir_arr * np.tanh((h4_close - h4_ema50) / np.maximum(h4_atr14, 1e-6))
    dir_d1_mom = dir_arr * np.tanh(
        (h1_close - h1_close_s24) / np.maximum(h1_atr14 * math.sqrt(24.0), 1e-6)
    )
    dir_ofi_align = dir_arr * m15_ofi

    # Entry-timestamp UTC clock features (pure functions of `entry_time_ms`).
    hour_int = (entry_ts // _H1_MS) % 24
    hour_float = (entry_ts % _DAY_MS).astype(np.float64) / float(_H1_MS)
    # Unix epoch 1970-01-01 was Thursday (weekday=3 with Mon=0..Sun=6).
    weekday = ((entry_ts // _DAY_MS) + 3) % 7

    is_thin_hour = ((hour_int >= 21) | (hour_int == 0)).astype(np.float64)

    sym = str(ctx.get("symbol", "")).strip().upper()
    if sym in _EU_UK_INDICES:
        is_peak_session = ((hour_int >= 7) & (hour_int <= 16)).astype(np.float64)
    elif sym in _HK_INDICES:
        is_peak_session = ((hour_int >= 1) & (hour_int <= 7)).astype(np.float64)
    else:
        is_peak_session = ((hour_int >= 12) & (hour_int <= 16)).astype(np.float64)

    fri_close_prox = np.where(
        weekday == 4,
        np.clip((hour_float - 12.0) / 9.0, 0.0, 1.0),
        0.0,
    )

    raw_map: Dict[str, np.ndarray] = {
        "spread_to_atr_ratio": spread_to_atr_ratio,
        "sl_to_atr_ratio": sl_to_atr_ratio,
        "tp_to_sl_ratio": tp_to_sl_ratio,
        "vol_regime_ratio": vol_regime_ratio,
        "gk_vol_zscore": gk_vol_zscore,
        "h1_er20": h1_er20,
        "h4_er20": h4_er20,
        "dir_htf_align": dir_htf_align,
        "dir_d1_mom": dir_d1_mom,
        "dir_ofi_align": dir_ofi_align,
        "micro_jump_share": micro_jump_share,
        "is_thin_hour": is_thin_hour,
        "is_peak_session": is_peak_session,
        "fri_close_prox": fri_close_prox,
    }
    return {name: _sanitize_f64_to_f32(raw_map[name]) for name in ENTRY_FEATURE_NAMES}


# ------------------------------------------------------------------------------
# Online Closed-Trade Causal State Features (3 float32 features)
# ------------------------------------------------------------------------------
def _canonicalize_asset_class(val: Any) -> str:
    s = "" if val is None or (isinstance(val, float) and math.isnan(val)) else str(val).strip().lower()
    if s in ("metal", "metals"):
        return "metals"
    if s in ("index", "indices"):
        return "indices"
    if s in ("forex", "fx"):
        return "forex"
    return s if s else "unknown"


def compute_causal_trade_state_features(df_trades: pd.DataFrame) -> pd.DataFrame:
    """
    Computes the 3 strictly-causal online closed-trade state features:
      - `strat_roll20_exp_r`: shrinkage rolling mean over last 20 closed trades per strategy
      - `ac_roll50_exp_r`: shrinkage rolling mean over last 50 closed trades per asset_class
      - `port_dd_state`: `clip(eq_r - hwm_r, -20.0, 0.0) / 20.0`

    Processes chronologically per `era` sorted by `(entry_time_ms, strategy_id, symbol)`,
    resetting ALL state at every era boundary and releasing closed trades strictly when
    `exit_time_ms < entry_time_ms` (strict inequality via min-heap).
    """
    if df_trades is None or df_trades.empty:
        idx = df_trades.index if df_trades is not None else pd.RangeIndex(0)
        return pd.DataFrame(
            {name: np.empty(0, dtype=np.float32) for name in STATE_FEATURE_NAMES},
            index=idx,
        )

    required = ("entry_time_ms", "exit_time_ms", "strategy_id", "realized_r")
    missing = [c for c in required if c not in df_trades.columns]
    if missing:
        raise ValueError(f"df_trades missing required columns: {missing}")

    n_rows = len(df_trades)
    out_strat = np.zeros(n_rows, dtype=np.float64)
    out_ac = np.zeros(n_rows, dtype=np.float64)
    out_dd = np.zeros(n_rows, dtype=np.float64)

    entry_all = df_trades["entry_time_ms"].to_numpy(dtype=np.int64, copy=False)
    exit_all = df_trades["exit_time_ms"].to_numpy(dtype=np.int64, copy=False)
    r_all = df_trades["realized_r"].to_numpy(dtype=np.float64, copy=False)
    strat_all = df_trades["strategy_id"].astype(str).to_numpy(copy=False)

    if "symbol" in df_trades.columns:
        sym_all = df_trades["symbol"].astype(str).to_numpy(copy=False)
    else:
        sym_all = np.full(n_rows, "", dtype=object)

    if "asset_class" in df_trades.columns:
        ac_raw = df_trades["asset_class"].to_numpy(copy=False)
        ac_all = np.array([_canonicalize_asset_class(v) for v in ac_raw], dtype=object)
    else:
        ac_all = np.full(n_rows, "unknown", dtype=object)

    if "era" in df_trades.columns:
        era_series = df_trades["era"].astype(str)
        era_groups: List[np.ndarray] = [
            pos.astype(np.int64)
            for pos in era_series.groupby(era_series, sort=False).indices.values()
        ]
    else:
        era_groups = [np.arange(n_rows, dtype=np.int64)]

    for pos in era_groups:
        if len(pos) == 0:
            continue
        # Deterministic chronological sort by (entry_time_ms, strategy_id, symbol).
        order_keys = sorted(
            range(len(pos)),
            key=lambda k: (int(entry_all[pos[k]]), str(strat_all[pos[k]]), str(sym_all[pos[k]])),
        )
        ordered_pos = pos[np.asarray(order_keys, dtype=np.int64)]

        pending: List[Tuple[int, str, str, float]] = []
        strat_dqs: Dict[str, Deque[float]] = defaultdict(lambda: deque(maxlen=20))
        ac_dqs: Dict[str, Deque[float]] = defaultdict(lambda: deque(maxlen=50))
        eq_r = 0.0
        hwm_r = 0.0

        for idx in ordered_pos:
            e_ts = int(entry_all[idx])
            x_ts = int(exit_all[idx])
            s_id = str(strat_all[idx])
            ac_id = str(ac_all[idx])
            r_val = float(r_all[idx])

            # Strict inequality: ONLY trades closed strictly before current entry are visible.
            while pending and pending[0][0] < e_ts:
                _, p_strat, p_ac, p_r = heapq.heappop(pending)
                strat_dqs[p_strat].append(p_r)
                ac_dqs[p_ac].append(p_r)
                eq_r += p_r
                if eq_r > hwm_r:
                    hwm_r = eq_r

            s_dq = strat_dqs.get(s_id)
            if s_dq:
                n_s = len(s_dq)
                out_strat[idx] = (n_s / (n_s + 10.0)) * (sum(s_dq) / n_s)
            else:
                out_strat[idx] = 0.0

            a_dq = ac_dqs.get(ac_id)
            if a_dq:
                n_a = len(a_dq)
                out_ac[idx] = (n_a / (n_a + 20.0)) * (sum(a_dq) / n_a)
            else:
                out_ac[idx] = 0.0

            dd_r = eq_r - hwm_r
            if dd_r < -20.0:
                dd_r = -20.0
            elif dd_r > 0.0:
                dd_r = 0.0
            out_dd[idx] = dd_r / 20.0

            if math.isfinite(r_val):
                heapq.heappush(pending, (x_ts, s_id, ac_id, r_val))

    return pd.DataFrame(
        {
            "strat_roll20_exp_r": _sanitize_f64_to_f32(out_strat),
            "ac_roll50_exp_r": _sanitize_f64_to_f32(out_ac),
            "port_dd_state": _sanitize_f64_to_f32(out_dd),
        },
        index=df_trades.index,
    )


# ------------------------------------------------------------------------------
# Synthetic Gate-0 Prefix-Truncation & Online State Leakage Self-Test
# ------------------------------------------------------------------------------
def _generate_synthetic_fx_weeks(
    n_weeks: int = 5,
    ticks_per_week: int = 50_000,
    seed: int = 20260420,
    pip_size: float = 0.0001,
) -> np.ndarray:
    """Generates weekday synthetic FX ticks with regime volatility and occasional jumps."""
    rng = np.random.default_rng(seed)
    # Start Monday 2024-01-01 00:00:00 UTC.
    base_ms = int(pd.Timestamp("2024-01-01T00:00:00Z").value // 1_000_000)
    week_trading_ms = 5 * _DAY_MS  # Mon 00:00 .. Sat 00:00 (covers full Friday 21-24 UTC).

    total_ticks = n_weeks * ticks_per_week
    ts_parts: List[np.ndarray] = []
    for w in range(n_weeks):
        w_start = base_ms + w * 7 * _DAY_MS
        offsets = np.sort(rng.integers(0, week_trading_ms, size=ticks_per_week, dtype=np.int64))
        ts_parts.append(w_start + offsets)
    timestamps = np.concatenate(ts_parts)
    # Guarantee strictly non-decreasing timestamps across weeks.
    timestamps.sort()

    # Volatility clustering + occasional micro-jumps.
    vol_regime = 1.0 + 0.6 * np.sin(np.linspace(0.0, 6.0 * math.pi, total_ticks))
    steps = rng.normal(0.0, 0.00003, size=total_ticks) * vol_regime
    jump_mask = rng.random(total_ticks) < 0.0025
    steps[jump_mask] += rng.normal(0.0, 0.00045, size=int(np.sum(jump_mask)))
    mid = 1.1000 * np.exp(np.cumsum(steps))

    hours = (timestamps // _H1_MS) % 24
    base_sp = np.where((hours >= 21) | (hours == 0), 2.2, 0.7) * pip_size
    spread = np.maximum(0.2 * pip_size, base_sp * (0.7 + 0.6 * rng.random(total_ticks)))
    bid = mid - 0.5 * spread
    ask = mid + 0.5 * spread

    ticks = np.empty(total_ticks, dtype=TICK_DTYPE)
    ticks["timestamp"] = timestamps
    ticks["bid"] = bid
    ticks["ask"] = ask
    return ticks


def _assert_feature_dicts_bit_equal(
    full_f: Dict[str, np.ndarray],
    trunc_f: Dict[str, np.ndarray],
    label: str,
) -> float:
    max_diff = 0.0
    for name in ENTRY_FEATURE_NAMES:
        a = full_f[name]
        b = trunc_f[name]
        if a.dtype != np.float32 or b.dtype != np.float32:
            raise AssertionError(f"{label}: {name} dtype mismatch ({a.dtype} vs {b.dtype})")
        if np.any(np.isinf(a)) or np.any(np.isinf(b)):
            raise AssertionError(f"{label}: {name} contains inf")
        na_a = np.isnan(a)
        na_b = np.isnan(b)
        if not np.array_equal(na_a, na_b):
            raise AssertionError(
                f"{label}: {name} NaN mask mismatch (full={int(na_a.sum())}, trunc={int(na_b.sum())})"
            )
        fin = ~na_a
        if np.any(fin):
            diff = float(np.max(np.abs(a[fin].astype(np.float64) - b[fin].astype(np.float64))))
            if diff > max_diff:
                max_diff = diff
            if diff != 0.0:
                raise AssertionError(f"{label}: {name} leakage max_abs_diff={diff}")
    return max_diff


def run_self_test() -> None:
    print("[self-test] Wave 10 White-Box Meta Features verification starting...")
    src_text = Path(__file__).read_text(encoding="utf-8")
    _assert_no_excluded_tokens(src_text, "whitebox_meta_features.py")
    print("[self-test] Excluded-symbol token guard: 0 hits")

    pip_size = 0.0001
    ticks = _generate_synthetic_fx_weeks(n_weeks=5, ticks_per_week=50_000, seed=20260420, pip_size=pip_size)
    n_ticks = len(ticks)
    print(f"[self-test] Generated {n_ticks:,} synthetic ticks across 5 weeks (numba={_HAS_NUMBA})")

    # Build full context once (also warms up Numba JIT, then time second pass for throughput visibility).
    t0 = time.perf_counter()
    ctx_full = build_chunk_causal_context(ticks, pip_size=pip_size, symbol="EURUSD")
    t_build_first = time.perf_counter() - t0
    t1 = time.perf_counter()
    ctx_full = build_chunk_causal_context(ticks, pip_size=pip_size, symbol="EURUSD")
    t_build_warm = time.perf_counter() - t1

    # Select 50 entry timestamps across Weeks 3..5 (including bar boundaries & Friday afternoon).
    rng = np.random.default_rng(77)
    wk3_start = int(ticks["timestamp"][2 * 50_000])
    wk5_end = int(ticks["timestamp"][-1])
    entry_idx_pool = np.where((ticks["timestamp"] >= wk3_start) & (ticks["timestamp"] <= wk5_end))[0]
    chosen_tick_idx = np.sort(rng.choice(entry_idx_pool, size=44, replace=False))
    entry_ts_list = ticks["timestamp"][chosen_tick_idx].tolist()

    # Add 6 exact boundary & Friday-close timestamps inside Weeks 3..5.
    base_ms = int(pd.Timestamp("2024-01-01T00:00:00Z").value // 1_000_000)
    extra_ts = [
        base_ms + 2 * 7 * _DAY_MS + 4 * _DAY_MS + 12 * _H1_MS,         # Wk3 Fri 12:00 UTC exact
        base_ms + 2 * 7 * _DAY_MS + 4 * _DAY_MS + 16 * _H1_MS + 30 * _M1_MS,  # Wk3 Fri 16:30 UTC
        base_ms + 3 * 7 * _DAY_MS + 4 * _DAY_MS + 21 * _H1_MS,         # Wk4 Fri 21:00 UTC exact
        base_ms + 3 * 7 * _DAY_MS + 1 * _DAY_MS + 0 * _H1_MS + 15 * _M1_MS,   # Wk4 Tue 00:15 UTC exact
        base_ms + 4 * 7 * _DAY_MS + 2 * _DAY_MS + 15 * _H1_MS,         # Wk5 Wed 15:00 UTC exact
        int(ticks["timestamp"][-1]),                                   # Exact last tick
    ]
    entry_ts = np.sort(np.asarray(entry_ts_list + extra_ts, dtype=np.int64))
    assert len(entry_ts) == 50

    direction = rng.choice(np.asarray([-1.0, 1.0]), size=len(entry_ts))
    sl_pips = rng.uniform(10.0, 45.0, size=len(entry_ts))
    tp_pips = sl_pips * rng.uniform(1.2, 3.0, size=len(entry_ts))

    t2 = time.perf_counter()
    full_feats = extract_entry_features_for_trades(ctx_full, ticks, entry_ts, direction, sl_pips, tp_pips, pip_size)
    t_extract = time.perf_counter() - t2

    # Gate-0 Prefix-Truncation Proof: 12 cuts spanning Weeks 3..5 + final tick.
    cut_positions = np.unique(np.linspace(4, len(entry_ts) - 1, 12).astype(np.int64))
    global_max_diff = 0.0
    for c_pos in cut_positions:
        cut_ts = int(entry_ts[c_pos])
        cut_idx = int(np.searchsorted(ticks["timestamp"], cut_ts, side="right"))
        ticks_trunc = ticks[:cut_idx]
        ctx_trunc = build_chunk_causal_context(ticks_trunc, pip_size=pip_size, symbol="EURUSD")
        mask = entry_ts <= cut_ts
        trunc_feats = extract_entry_features_for_trades(
            ctx_trunc,
            ticks_trunc,
            entry_ts[mask],
            direction[mask],
            sl_pips[mask],
            tp_pips[mask],
            pip_size,
        )
        full_slice = {k: v[mask] for k, v in full_feats.items()}
        d = _assert_feature_dicts_bit_equal(full_slice, trunc_feats, f"cut@{c_pos}(n_ticks={cut_idx})")
        if d > global_max_diff:
            global_max_diff = d
    assert global_max_diff == 0.0, f"Prefix-truncation failure: {global_max_diff}"
    print(f"[self-test] Gate-0 Prefix-Truncation Proof ({len(cut_positions)} cuts, 50 entries): max_abs_diff={global_max_diff:.1f} PASS")

    # Cross-check UTC clock features & symbol session rules against pandas UTC timestamps.
    dt_utc = pd.to_datetime(entry_ts, unit="ms", utc=True)
    hr_pd = dt_utc.hour.to_numpy()
    dow_pd = dt_utc.dayofweek.to_numpy()
    expected_thin = np.isin(hr_pd, [21, 22, 23, 0]).astype(np.float32)
    expected_fx_peak = ((hr_pd >= 12) & (hr_pd <= 16)).astype(np.float32)
    expected_fri = np.where(
        dow_pd == 4,
        np.clip(((hr_pd + dt_utc.minute.to_numpy() / 60.0 + dt_utc.second.to_numpy() / 3600.0 + dt_utc.microsecond.to_numpy() / 3.6e9) - 12.0) / 9.0, 0.0, 1.0),
        0.0,
    ).astype(np.float32)
    assert np.array_equal(full_feats["is_thin_hour"], expected_thin)
    assert np.array_equal(full_feats["is_peak_session"], expected_fx_peak)
    assert float(np.max(np.abs(full_feats["fri_close_prox"] - expected_fri))) <= 1e-6

    for sym_check, lo_h, hi_h in (("GER40", 7, 16), ("FRXEUR", 7, 16), ("UKXGBP", 7, 16), ("HKXHKD", 1, 7)):
        ctx_s = dict(ctx_full)
        ctx_s["symbol"] = sym_check
        fs = extract_entry_features_for_trades(ctx_s, ticks, entry_ts, direction, sl_pips, tp_pips, pip_size)
        exp_pk = ((hr_pd >= lo_h) & (hr_pd <= hi_h)).astype(np.float32)
        assert np.array_equal(fs["is_peak_session"], exp_pk), f"{sym_check} is_peak_session mismatch"

    # Empty & pre-bar warmup edge-case checks (zero inf, no future-fill).
    empty_ctx = build_chunk_causal_context(ticks[:0], pip_size=pip_size, symbol="EURUSD")
    empty_f = extract_entry_features_for_trades(empty_ctx, ticks[:0], _empty_int64(), _empty_float64(), _empty_float64(), _empty_float64(), pip_size)
    assert all(len(empty_f[k]) == 0 and empty_f[k].dtype == np.float32 for k in ENTRY_FEATURE_NAMES)
    early_ts = np.asarray([int(ticks["timestamp"][0]) - 60_000, int(ticks["timestamp"][0])], dtype=np.int64)
    early_f = extract_entry_features_for_trades(ctx_full, ticks, early_ts, np.ones(2), np.full(2, 20.0), np.full(2, 30.0), pip_size)
    assert np.isnan(early_f["spread_to_atr_ratio"]).all()
    assert np.isnan(early_f["h1_er20"]).all()
    assert np.isnan(early_f["micro_jump_share"]).all()
    assert not any(np.any(np.isinf(early_f[k])) for k in ENTRY_FEATURE_NAMES)

    # Check NumPy fallback matches Numba kernel cleanly on a slice.
    if _HAS_NUMBA:
        m15_open_bins = (ctx_full["m15_close_ms"] - _M15_MS) // _M15_MS
        ofi_nb, rv_nb, bv_nb = _compute_m15_micro_numba(
            ticks["timestamp"], ticks["bid"], ticks["ask"], m15_open_bins
        )
        ofi_np, rv_np, bv_np = _compute_m15_micro_numpy(
            ticks["timestamp"], ticks["bid"], ticks["ask"], m15_open_bins
        )
        assert float(np.max(np.abs(ofi_nb - ofi_np))) <= 1e-12
        assert float(np.max(np.abs(rv_nb - rv_np))) <= 1e-12
        assert float(np.max(np.abs(bv_nb - bv_np))) <= 1e-12
        print("[self-test] Numba vs NumPy micro kernel parity: PASS (diff <= 1e-12)")

    # Online State Leakage Proof (multi-era, multi-strategy, asset-class canon, exact exit==entry tie).
    n_tr = 300
    t_rng = np.random.default_rng(12345)
    t_base_1 = int(pd.Timestamp("2016-01-01T00:00:00Z").value // 1_000_000)
    t_base_2 = int(pd.Timestamp("2022-01-01T00:00:00Z").value // 1_000_000)
    strats = np.array(["S_A", "S_B", "S_C", "S_D"])
    syms_ac = [("EURUSD", "forex"), ("GBPUSD", "fx"), ("XAUUSD", "metal"), ("XAUUSD", "metals"), ("GER40", "index"), ("SPXUSD", "indices")]

    rows: List[Dict[str, Any]] = []
    for era_idx, (era_name, t_base) in enumerate((("era_2015_2019", t_base_1), ("era_2021_2026", t_base_2))):
        cur_t = t_base
        for i in range(n_tr // 2):
            cur_t += int(t_rng.integers(1, 18) * _H1_MS)
            dur = int(t_rng.integers(1, 36) * _H1_MS)
            sym_i, ac_i = syms_ac[int(t_rng.integers(0, len(syms_ac)))]
            rows.append({
                "era": era_name,
                "entry_time_ms": cur_t,
                "exit_time_ms": cur_t + dur,
                "strategy_id": str(strats[int(t_rng.integers(0, len(strats)))]),
                "symbol": sym_i,
                "asset_class": ac_i,
                "realized_r": float(t_rng.normal(0.05, 1.0)),
            })
        # Inject an explicit exit_time_ms == entry_time_ms boundary tie at era mid-point.
        tie_ts = int(rows[-75]["entry_time_ms"])
        rows.append({
            "era": era_name,
            "entry_time_ms": tie_ts - _H1_MS,
            "exit_time_ms": tie_ts,
            "strategy_id": "S_A",
            "symbol": "EURUSD",
            "asset_class": "forex",
            "realized_r": 2.5,
        })

    df_orig = pd.DataFrame(rows).sample(frac=1.0, random_state=99)  # Shuffled index alignment check.
    t3 = time.perf_counter()
    st_orig = compute_causal_trade_state_features(df_orig)
    t_state = time.perf_counter() - t3
    assert st_orig.index.equals(df_orig.index)
    assert list(st_orig.columns) == list(STATE_FEATURE_NAMES)
    assert all(st_orig[c].dtype == np.float32 for c in STATE_FEATURE_NAMES)

    # Era-1 cutoff T: mutate realized_r for ALL era_2015_2019 trades with exit_time_ms >= T
    # (including trades already entered at <= T and exact exit==T ties!) AND all of era_2021_2026.
    era1_entries = np.sort(df_orig.loc[df_orig["era"] == "era_2015_2019", "entry_time_ms"].to_numpy())
    T_cut = int(era1_entries[len(era1_entries) // 2])
    df_mut = df_orig.copy()
    mut_mask = ((df_mut["era"] == "era_2015_2019") & (df_mut["exit_time_ms"] >= T_cut)) | (df_mut["era"] == "era_2021_2026")
    assert int(mut_mask.sum()) > 100
    df_mut.loc[mut_mask, "realized_r"] = df_mut.loc[mut_mask, "realized_r"] * -50.0 + 999.0
    st_mut = compute_causal_trade_state_features(df_mut)

    check_mask = (df_orig["era"] == "era_2015_2019") & (df_orig["entry_time_ms"] <= T_cut)
    state_max_diff = 0.0
    for col in STATE_FEATURE_NAMES:
        a = st_orig.loc[check_mask, col].to_numpy()
        b = st_mut.loc[check_mask, col].to_numpy()
        d = float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64))))
        state_max_diff = max(state_max_diff, d)
        assert d == 0.0, f"Online state leakage on {col}: max_abs_diff={d}"
    assert float(st_orig["port_dd_state"].min()) >= -1.0 and float(st_orig["port_dd_state"].max()) <= 0.0
    # Verify era boundary resets port_dd_state to 0.0 on first entry of era_2021_2026.
    era2_first_idx = df_orig.loc[df_orig["era"] == "era_2021_2026"].sort_values("entry_time_ms").index[0]
    assert float(st_orig.loc[era2_first_idx, "port_dd_state"]) == 0.0
    assert float(st_orig.loc[era2_first_idx, "strat_roll20_exp_r"]) == 0.0
    assert float(st_orig.loc[era2_first_idx, "ac_roll50_exp_r"]) == 0.0

    # Empty state DF check.
    st_empty = compute_causal_trade_state_features(df_orig.iloc[:0])
    assert st_empty.empty and list(st_empty.columns) == list(STATE_FEATURE_NAMES)

    print(
        f"[self-test] Online State Leakage Proof ({int(check_mask.sum())} checked, "
        f"{int(mut_mask.sum())} mutated): max_abs_diff={state_max_diff:.1f} PASS"
    )
    print(
        f"[self-test] Timing: build_ctx_first={t_build_first*1000:.1f}ms | "
        f"build_ctx_warm={t_build_warm*1000:.1f}ms | extract_50={t_extract*1000:.2f}ms | "
        f"state_302={t_state*1000:.2f}ms"
    )
    print("[self-test] Entry feature summary (50 trades, Weeks 3-5):")
    for name in ENTRY_FEATURE_NAMES:
        arr = full_feats[name].astype(np.float64)
        nan_pct = 100.0 * float(np.mean(np.isnan(arr)))
        fin = arr[np.isfinite(arr)]
        if len(fin) > 0:
            p05, p50, p95 = np.percentile(fin, [5, 50, 95])
            print(f"  {name:20s} nan={nan_pct:5.1f}%  min={fin.min():9.4f}  p50={p50:9.4f}  p95={p95:9.4f}  max={fin.max():9.4f}")
        else:
            print(f"  {name:20s} nan={nan_pct:5.1f}%  (all NaN)")
    print("[self-test] State feature summary (302 trades, 2 eras):")
    for name in STATE_FEATURE_NAMES:
        arr = st_orig[name].to_numpy(dtype=np.float64)
        nan_pct = 100.0 * float(np.mean(np.isnan(arr)))
        p05, p50, p95 = np.percentile(arr, [5, 50, 95])
        print(f"  {name:20s} nan={nan_pct:5.1f}%  min={arr.min():9.4f}  p50={p50:9.4f}  p95={p95:9.4f}  max={arr.max():9.4f}")
    print("[self-test] ALL CHECKS PASSED.")


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Wave 10 strictly-causal white-box meta-features")
    parser.add_argument("--self-test", action="store_true", help="Run Gate-0 truncation & state leakage proofs")
    args = parser.parse_args(argv)
    if args.self_test:
        run_self_test()
        return 0
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
