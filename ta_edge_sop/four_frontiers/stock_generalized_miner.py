#!/usr/bin/env python3
"""
Generalized Multi-Ticker US Equity Discovery & Certification Miner
(`ta_edge_sop/four_frontiers/stock_generalized_miner.py`)
==================================================================
Discovers and certifies scale-invariant, cross-stock universal alpha strategies
across the 4 allowed US equity CFDs (`AAPL`, `MSFT`, `NVDA`, `TSLA`) using:

  - Strictly causal `SG_01..SG_10` scale-invariant equity families (each <= 3
    structural parameters + standardized 3-exit ATR set, zero ticker-specific
    pip/price constants, and optional `fri_flat` exit at Friday `c_hr >= 19` UTC).
  - Compact low-DOF Classic Universal Pool (`CM_01, CM_05, CM_07, SW_01, TA_09,
    HX_01, RX_01`) with `fri_flat` option (`sg_universal_classic`).
  - 3-Layer Discovery-Only Anti-Overfitting Pipeline (zero Holdout peeking):
      1. Pooled 4-stock Discovery viability (`pooled_pf >= 1.14`,
         `pooled_calmar >= 0.70`, `stress_both_pos = True`),
      2. Cross-stock consensus (`>= 3/4` tickers positive in BOTH Discovery eras
         and `min_ticker_disc_pf >= 0.85`),
      3. Parameter-plateau stability (perturb `sl_m`, `tp_m`, primary entry param
         by +/-1 grid step up to 6 neighbors -> `>= 60%` profitable and
         `median_neighbor_pf >= 1.06`).
  - `sg_audit_existing` cross-transfer audit across all existing `.py` strategies
    in `--strat-dir/{AAPL,MSFT,NVDA,TSLA}` with zero `$` characters in JSON.
  - `sg_universal_2x` Wave 2 M15-aligned universal 2X composite track.
  - Gate-0 prefix-truncation causality (`violations == 0`), `< 35%` overlap
    deduplication, `WARMUP_PREV_WEEKS = 12` rendered standalone `Strategy`, and
    untouched single-shot `evaluate_macro_holdout(...)` certification.
"""
from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import ast
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

try:
    from numba import njit
except ImportError:
    def njit(*args, **kwargs):
        if len(args) == 1 and callable(args[0]) and not kwargs:
            return args[0]
        return lambda fn: fn

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from tick_engine.core.causal_bars import (  # noqa: E402
    align_htf_to_ltf,
    build_causal_time_bars,
    get_session_hours,
    resample_causal_bars,
)
from tick_engine.core.config import PIP_SIZES, PIP_VALUES_USD  # noqa: E402
from tick_engine.core.engine import TICK_DTYPE, run_matching_loop  # noqa: E402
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
)
from ta_edge_sop.lib import (  # noqa: E402
    cartesian_grid,
    dispatch_family_signals,
    garman_klass_vol,
    shift_past,
    weekly_open_series,
)
from ta_edge_sop.intraday_families_10yr import (  # noqa: E402
    FAMILY_NAMES as BASE_FAMILY_NAMES,
    _exit_flags_from_mode,
    _merge_composite_m15_kernel_v2,
    compute_composite_m15_signals,
    compute_composite_m15_signals_v2,
    compute_family_signals,
    precompute_family_indicators,
)
from ta_edge_sop.four_frontiers.dukascopy_macro_miner import (  # noqa: E402
    build_discovery_m15_cache,
    evaluate_macro_holdout,
    get_macro_asset_spec,
    load_dual_era_split,
    load_macro_tf_segments,
    register_macro_miner_specs,
)
from ta_edge_sop.four_frontiers.plan3_multiasset_miner import (  # noqa: E402
    ASSET_SPECS,
    CM_FAMILY_NAMES,
    PLAN3_FAMILY_NAMES,
    _sym_overlap_pct,
    build_multiasset_family_grid,
    compute_multiasset_composite_m15_signals,
    compute_multiasset_raw_entries,
    compute_multiasset_signals,
    get_asset_friction,
    precompute_multiasset_indicators,
    verify_rendered_multiasset_strategy,
)


# ==============================================================================
# 1. Universe Guardrails, Constants & Spec Registration
# ==============================================================================
STOCK_4_SYMBOLS: Tuple[str, ...] = ("AAPL", "MSFT", "NVDA", "TSLA")
EXCLUDED_STOCK_SYMBOLS: frozenset[str] = frozenset({"USDJPY", "USATECHIDXUSD", "NSXUSD"})
WARMUP_PREV_WEEKS: int = 12

SG_TIMEFRAMES: Tuple[int, ...] = (60, 120, 180, 240)
SG_FAMILIES_1_5: Tuple[str, ...] = ("SG_01", "SG_02", "SG_03", "SG_04", "SG_05")
SG_FAMILIES_6_10: Tuple[str, ...] = ("SG_06", "SG_07", "SG_08", "SG_09", "SG_10")
SG_ALL_FAMILIES: Tuple[str, ...] = SG_FAMILIES_1_5 + SG_FAMILIES_6_10
SG_CLASSIC_FAMILIES: Tuple[str, ...] = (
    "CM_01", "CM_05", "CM_07", "SW_01", "TA_09", "HX_01", "RX_01",
)

VALID_STOCK_MODES: Tuple[str, ...] = (
    "sg_universal_1_5",
    "sg_universal_6_10",
    "sg_universal_classic",
    "sg_universal_fri_flat",
    "sg_audit_existing",
    "sg_universal_2x",
)

SG_FAMILY_NAMES: Dict[str, str] = {
    "SG_01": "CASH_TREND_EMA_RSI_PULLBACK_RECLAIM",
    "SG_02": "GK_ATR_VOL_SQUEEZE_DONCHIAN_BREAKOUT",
    "SG_03": "US_CASH_OPEN_IMPULSE_VWAP_CONT",
    "SG_04": "OVERNIGHT_GAP_EXHAUSTION_FADE_VWAP",
    "SG_05": "WILDER_RSI_FLUSH_RECLAIM_LONG",
    "SG_06": "PRIOR_CASHDAY_WEEKLY_SWEEP_RECLAIM",
    "SG_07": "ADX_ER_INST_MOMENTUM_THRUST_PULLBACK",
    "SG_08": "QUIET_REGIME_HIGHER_LOW_DRIFT_SWING",
    "SG_09": "DEFENSIVE_BEAR_REGIME_BREAKDOWN_SHORT",
    "SG_10": "ANCHORED_VWAP_EMA21_ZSCORE_STRETCH_REV",
    **{
        k: CM_FAMILY_NAMES.get(k, BASE_FAMILY_NAMES.get(k, PLAN3_FAMILY_NAMES.get(k, k)))
        for k in SG_CLASSIC_FAMILIES
    },
    "SG_COMP_TR": "STOCK_UNIVERSAL_COMPOSITE_TRAIL",
    "SG_COMP_NT": "STOCK_UNIVERSAL_COMPOSITE_NOTRAIL",
}

_SG_STD_EXITS: Tuple[Tuple[str, float, float, int], ...] = (
    ("ind_exit", 1.5, 3.2, 20),
    ("be_ratchet", 1.6, 3.6, 28),
    ("chandelier_15", 1.7, 4.2, 36),
)

_SG_PRIMARY_PARAM: Dict[str, str] = {
    "SG_01": "rsi_th",
    "SG_02": "sqz_th",
    "SG_03": "pb_k",
    "SG_04": "gap_th",
    "SG_05": "rsi_th",
    "SG_06": "sw_k",
    "SG_07": "adx_min",
    "SG_08": "atr_cap",
    "SG_09": "adx_min",
    "SG_10": "z_th",
    "CM_01": "er_min",
    "CM_05": "disp_th",
    "CM_07": "gap_th",
    "SW_01": "don_p",
    "TA_09": "sw",
    "HX_01": "mode",
    "RX_01": "lb",
}


def register_stock_generalized_specs() -> Dict[str, Dict[str, Any]]:
    """
    Registers all 4 allowed US equity specs (`AAPL, MSFT, NVDA, TSLA`) via
    `dukascopy_macro_miner.register_macro_miner_specs()` while asserting that
    excluded symbols (`USDJPY`, `USATECHIDXUSD`, `NSXUSD`) are never registered.
    """
    for ex in EXCLUDED_STOCK_SYMBOLS:
        if ex in ASSET_SPECS:
            raise AssertionError(f"Excluded symbol present in ASSET_SPECS: {ex}")
    register_macro_miner_specs()
    return {sym: dict(get_macro_asset_spec(sym)) for sym in STOCK_4_SYMBOLS}


def validate_stock_symbol(symbol: str) -> str:
    """Validates `symbol` against `STOCK_4_SYMBOLS` and blocks excluded tickers."""
    sym = str(symbol).strip().upper()
    if sym in EXCLUDED_STOCK_SYMBOLS:
        raise ValueError(f"Excluded symbol {sym!r} is strictly prohibited.")
    if sym not in STOCK_4_SYMBOLS:
        raise ValueError(f"Unsupported stock symbol {sym!r}; allowed: {STOCK_4_SYMBOLS}")
    register_stock_generalized_specs()
    return sym


def get_stock_asset_spec(symbol: str) -> Dict[str, Any]:
    """Returns execution/risk specification for an allowed `STOCK_4_SYMBOLS` ticker."""
    sym = validate_stock_symbol(symbol)
    return get_macro_asset_spec(sym)


def parse_target_stock_symbols(arg: str) -> List[str]:
    """Parses comma-separated `--target-symbols` (defaulting to `STOCK_4_SYMBOLS`)."""
    raw = str(arg or "").strip()
    if not raw:
        return list(STOCK_4_SYMBOLS)
    out = [validate_stock_symbol(tok) for tok in raw.split(",") if tok.strip()]
    if not out:
        raise ValueError("No valid target stock symbols provided.")
    return list(dict.fromkeys(out))


register_stock_generalized_specs()


# ==============================================================================
# 2. Strictly Causal US Equity Session, `fri_flat` & Wilder RSI Primitives
# ==============================================================================
def compute_stock_week_end(
    bms: np.ndarray,
    c_dow: np.ndarray,
    c_hr: np.ndarray,
    fri_flat: int = 1,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Strictly causal Friday-flat (`fri_close`) and weekend/holiday gap (`week_end`) flags.
    When `fri_flat == 1`, marks Friday close hours `c_hr >= 19` UTC (or weekend bars)
    so `build_dynamic_exit_signals_v3` emits `SIGNAL_FORCE_EXIT` (`2`) before the
    weekend close. Uses only current bar timestamp and backward gap `bms[i] - bms[i-1]`.
    """
    bms_arr = np.asarray(bms, dtype=np.int64)
    dow_arr = np.asarray(c_dow, dtype=np.int8)
    hr_arr = np.asarray(c_hr, dtype=np.int8)
    n = len(bms_arr)
    if n == 0:
        return np.empty(0, dtype=np.uint8), np.empty(0, dtype=np.uint8)

    if n > 1:
        gap_reset = np.zeros(n, dtype=np.uint8)
        gap_reset[1:] = ((bms_arr[1:] - bms_arr[:-1]) > 36 * 3600_000).astype(np.uint8)
    else:
        gap_reset = np.zeros(n, dtype=np.uint8)

    if int(fri_flat) == 1:
        fri_close = (((dow_arr == 4) & (hr_arr >= 19)) | (dow_arr >= 5)).astype(np.uint8)
        week_end = np.maximum(fri_close, gap_reset).astype(np.uint8)
    else:
        fri_close = np.zeros(n, dtype=np.uint8)
        week_end = gap_reset
    return fri_close, week_end


@njit(cache=True)
def _causal_wilder_rsi_kernel(close: np.ndarray, period: int) -> np.ndarray:
    n = len(close)
    out = np.full(n, np.nan, dtype=np.float64)
    if n <= period or period < 1:
        return out

    init_sum_g = 0.0
    init_sum_l = 0.0
    init_cnt = 0
    avg_g = 0.0
    avg_l = 0.0
    initialized = False
    has_prev = False
    prev_c = 0.0
    p_f = float(period)

    for i in range(n):
        c_i = close[i]
        if not np.isfinite(c_i):
            continue
        if not has_prev:
            prev_c = c_i
            has_prev = True
            continue
        diff = c_i - prev_c
        prev_c = c_i
        gain = diff if diff > 0.0 else 0.0
        loss = -diff if diff < 0.0 else 0.0
        if not initialized:
            init_sum_g += gain
            init_sum_l += loss
            init_cnt += 1
            if init_cnt == period:
                avg_g = init_sum_g / p_f
                avg_l = init_sum_l / p_f
                initialized = True
                if avg_g == 0.0 and avg_l == 0.0:
                    out[i] = 50.0
                elif avg_l <= 1e-15:
                    out[i] = 100.0
                else:
                    out[i] = 100.0 - (100.0 / (1.0 + avg_g / avg_l))
        else:
            avg_g = ((avg_g * (p_f - 1.0)) + gain) / p_f
            avg_l = ((avg_l * (p_f - 1.0)) + loss) / p_f
            if avg_g == 0.0 and avg_l == 0.0:
                out[i] = 50.0
            elif avg_l <= 1e-15:
                out[i] = 100.0
            else:
                out[i] = 100.0 - (100.0 / (1.0 + avg_g / avg_l))
    return out


def causal_wilder_rsi(close: np.ndarray, period: int) -> np.ndarray:
    """Strictly causal Wilder RSI (`0..100`), bit-for-bit prefix-invariant."""
    p = int(period)
    if p < 1:
        raise ValueError(f"period must be >= 1, got {period}")
    arr = np.ascontiguousarray(close, dtype=np.float64)
    if len(arr) == 0:
        return np.empty(0, dtype=np.float64)
    return _causal_wilder_rsi_kernel(arr, p)


@njit(cache=True)
def _stock_session_levels_kernel(
    o: np.ndarray,
    h: np.ndarray,
    l: np.ndarray,
    c: np.ndarray,
    vol: np.ndarray,
    o_hr: np.ndarray,
    day_id: np.ndarray,
    tf_min: int,
) -> Tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray,
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray,
]:
    n = len(c)
    prev_cash_h = np.full(n, np.nan, dtype=np.float64)
    prev_cash_l = np.full(n, np.nan, dtype=np.float64)
    prev_cash_c = np.full(n, np.nan, dtype=np.float64)
    prev_cash_valid = np.zeros(n, dtype=np.bool_)
    cash_day_open = np.full(n, np.nan, dtype=np.float64)
    cash_vwap = np.full(n, np.nan, dtype=np.float64)
    cash_bar_idx = np.full(n, -1, dtype=np.int32)
    is_cash = np.zeros(n, dtype=np.bool_)
    is_open_14_17 = np.zeros(n, dtype=np.bool_)

    if n == 0:
        return (
            prev_cash_h, prev_cash_l, prev_cash_c, prev_cash_valid,
            cash_day_open, cash_vwap, cash_bar_idx, is_cash, is_open_14_17,
        )

    tf_hr = float(max(1, tf_min)) / 60.0
    has_prev = False
    p_h = np.nan
    p_l = np.nan
    p_c = np.nan

    cur_day = -999999999
    cur_cnt = 0
    cur_o = np.nan
    cur_h = -1e18
    cur_l = 1e18
    cur_c = np.nan
    cum_pv = 0.0
    cum_v = 0.0

    for i in range(n):
        d = day_id[i]
        hr_f = float(o_hr[i])
        in_cash = (hr_f < 21.0) and ((hr_f + tf_hr) > 13.0)
        in_open_win = (hr_f < 17.0) and ((hr_f + tf_hr) > 14.0)

        if cur_cnt > 0 and d != cur_day:
            p_h = cur_h
            p_l = cur_l
            p_c = cur_c
            has_prev = True
            cur_cnt = 0

        if d != cur_day:
            cur_day = d
            cur_o = o[i]
            cur_h = h[i]
            cur_l = l[i]
            cur_c = c[i]
            cur_cnt = 1
            cum_pv = 0.0
            cum_v = 0.0
        else:
            if h[i] > cur_h:
                cur_h = h[i]
            if l[i] < cur_l:
                cur_l = l[i]
            cur_c = c[i]
            cur_cnt += 1

        v_i = vol[i] if (np.isfinite(vol[i]) and vol[i] > 1.0) else 1.0
        tp_i = (h[i] + l[i] + c[i]) / 3.0
        cum_pv += tp_i * v_i
        cum_v += v_i
        cash_vwap[i] = cum_pv / cum_v
        cash_day_open[i] = cur_o
        cash_bar_idx[i] = cur_cnt - 1
        is_cash[i] = in_cash
        is_open_14_17[i] = in_open_win

        if has_prev:
            prev_cash_h[i] = p_h
            prev_cash_l[i] = p_l
            prev_cash_c[i] = p_c
            prev_cash_valid[i] = True

    return (
        prev_cash_h, prev_cash_l, prev_cash_c, prev_cash_valid,
        cash_day_open, cash_vwap, cash_bar_idx, is_cash, is_open_14_17,
    )


def compute_stock_session_levels(ctx: Dict[str, Any]) -> Dict[str, np.ndarray]:
    """
    Computes strictly causal US equity session anchors (prior completed trading day
    H/L/C, current day open, causal intraday cash VWAP, and 14:00-17:00 UTC
    cash-open impulse mask) using only `0..i` bars at bar `i`.
    """
    bars = ctx.get("bars")
    o = np.asarray(ctx["o"] if "o" in ctx else bars["open"], dtype=np.float64)
    h = np.asarray(ctx["h"] if "h" in ctx else bars["high"], dtype=np.float64)
    l = np.asarray(ctx["l"] if "l" in ctx else bars["low"], dtype=np.float64)
    c = np.asarray(ctx["c"] if "c" in ctx else bars["close"], dtype=np.float64)
    n = len(c)
    tf_min = int(ctx.get("tf", 60))

    if "vol" in ctx and ctx["vol"] is not None and len(ctx["vol"]) == n:
        vol = np.asarray(ctx["vol"], dtype=np.float64)
    elif bars is not None and "vol" in bars.columns and len(bars) == n:
        vol = bars["vol"].to_numpy(np.float64)
    else:
        vol = np.ones(n, dtype=np.float64)

    cm: Optional[np.ndarray] = None
    for key in ("cm", "close_time_ms"):
        if key in ctx and ctx[key] is not None and len(ctx[key]) == n:
            cm = np.asarray(ctx[key], dtype=np.int64)
            break
    if cm is None and bars is not None and len(bars) == n:
        if "close_time_ms" in bars:
            cm = bars["close_time_ms"].to_numpy(np.int64)
        elif isinstance(bars.index, pd.DatetimeIndex):
            cm = bars.index.as_unit("ms").asi8.astype(np.int64)

    tf_ms = int(max(1, tf_min)) * 60_000
    if "o_hr" in ctx and ctx["o_hr"] is not None and len(ctx["o_hr"]) == n:
        o_hr = np.asarray(ctx["o_hr"], dtype=np.int32)
    elif cm is not None:
        o_hr = (((cm - tf_ms) // 3_600_000) % 24).astype(np.int32)
    elif bars is not None and len(bars) == n:
        o_hr = get_session_hours(bars, tf_min).astype(np.int32)
    else:
        o_hr = np.zeros(n, dtype=np.int32)

    if cm is not None:
        day_id = ((cm - tf_ms) // 86_400_000).astype(np.int64)
    else:
        day_id = np.zeros(n, dtype=np.int64)
        cur_d = 0
        for i in range(1, n):
            if o_hr[i] < o_hr[i - 1]:
                cur_d += 1
            day_id[i] = cur_d

    res = _stock_session_levels_kernel(
        np.ascontiguousarray(o, dtype=np.float64),
        np.ascontiguousarray(h, dtype=np.float64),
        np.ascontiguousarray(l, dtype=np.float64),
        np.ascontiguousarray(c, dtype=np.float64),
        np.ascontiguousarray(vol, dtype=np.float64),
        np.ascontiguousarray(o_hr, dtype=np.int32),
        np.ascontiguousarray(day_id, dtype=np.int64),
        int(tf_min),
    )
    keys = (
        "prev_cash_h", "prev_cash_l", "prev_cash_c", "prev_cash_valid",
        "cash_day_open", "cash_vwap", "cash_bar_idx", "is_cash", "is_open_14_17",
    )
    return dict(zip(keys, res))


# ==============================================================================
# 3. `SG_01..SG_10` Universal Equity Families + Low-DOF Classic Pool
# ==============================================================================
def _expand_sg_grid(
    fri_flat_opts: Tuple[int, ...],
    **axes: Any,
) -> List[Dict[str, Any]]:
    grid: List[Dict[str, Any]] = []
    for row in cartesian_grid(**axes):
        for ex_m, sl_m, tp_m, mh in _SG_STD_EXITS:
            for ff in fri_flat_opts:
                ff_i = int(ff)
                grid.append({
                    **row,
                    "exit_mode": ex_m,
                    "sl_m": float(sl_m),
                    "tp_m": float(tp_m),
                    "max_hold": int(mh),
                    "atr_max": 2.15,
                    "fri_flat": ff_i,
                    "roll_flat": 0 if ff_i == 1 else -1,
                })
    return grid


def _build_sg_classic_grid(fam: str, fri_flat_opts: Tuple[int, ...]) -> List[Dict[str, Any]]:
    """Compact low-DOF Classic Universal Pool (`<= 3` structural axes + 3 exits + `fri_flat`)."""
    fam_u = str(fam).strip().upper()
    base_grid = build_multiasset_family_grid(fam_u)
    seen_core: set[str] = set()
    core_entries: List[Dict[str, Any]] = []

    for row in base_grid:
        if fam_u == "CM_01" and tuple(row.get("pit_win", ())) not in ((12, 16), (13, 18)):
            continue
        if "sess" in row and row["sess"] not in ("all_clean", "ny", "ny_ovlp", "london_ny"):
            continue
        ck = json.dumps(
            {
                k: v
                for k, v in row.items()
                if k not in ("exit_mode", "sl_m", "tp_m", "max_hold", "roll_flat", "atr_max")
            },
            sort_keys=True,
        )
        if ck in seen_core:
            continue
        seen_core.add(ck)
        core_entries.append(row)
        if len(core_entries) >= 8:
            break

    if not core_entries:
        core_entries = base_grid[:6]

    grid: List[Dict[str, Any]] = []
    for base in core_entries:
        b_clean = {
            k: v
            for k, v in base.items()
            if k not in ("exit_mode", "sl_m", "tp_m", "max_hold", "roll_flat")
        }
        for ex_m, sl_m, tp_m, mh in _SG_STD_EXITS:
            for ff in fri_flat_opts:
                ff_i = int(ff)
                grid.append({
                    **b_clean,
                    "exit_mode": ex_m,
                    "sl_m": float(sl_m),
                    "tp_m": float(tp_m),
                    "max_hold": int(mh),
                    "atr_max": float(b_clean.get("atr_max", 2.05)),
                    "fri_flat": ff_i,
                    "roll_flat": 0 if ff_i == 1 else -1,
                })
    return grid


def build_stock_family_grid(
    family: str,
    fri_flat_opts: Optional[Sequence[int]] = None,
) -> List[Dict[str, Any]]:
    """
    Returns compact, strictly <=3-structural-parameter search grid for `SG_01..SG_10`
    and `SG_CLASSIC_FAMILIES`, paired with the standardized 3-exit ATR set and `fri_flat`.
    """
    fam = str(family).strip().upper()
    ff_opts = tuple(int(x) for x in fri_flat_opts) if fri_flat_opts is not None else (0, 1)

    if fam == "SG_01":
        return _expand_sg_grid(
            ff_opts,
            rsi_th=(35.0, 42.0, 48.0),
            htf_flt=(0, 1),
            dir_mode=("long_only", "both"),
        )
    if fam == "SG_02":
        return _expand_sg_grid(
            ff_opts,
            sqz_th=(0.78, 0.88, 0.98),
            don_p=(12, 20),
            dir_mode=("both", "long_only"),
        )
    if fam == "SG_03":
        return _expand_sg_grid(
            ff_opts,
            pb_k=(0.15, 0.35, 0.60),
            er_min=(0.12, 0.22),
            dir_mode=("both", "long_only"),
        )
    if fam == "SG_04":
        return _expand_sg_grid(
            ff_opts,
            gap_th=(0.30, 0.60, 1.00),
            adx_max=(26.0, 34.0),
            dir_mode=("both", "long_only"),
        )
    if fam == "SG_05":
        return _expand_sg_grid(
            ff_opts,
            rsi_th=(15.0, 22.0, 30.0),
            rsi_p=(3, 5),
            flush_bars=(1, 2),
        )
    if fam == "SG_06":
        return _expand_sg_grid(
            ff_opts,
            sw_k=(0.05, 0.20, 0.40),
            ref_mode=("prev_cash", "wk_open"),
            dir_mode=("both", "long_only"),
        )
    if fam == "SG_07":
        return _expand_sg_grid(
            ff_opts,
            adx_min=(15.0, 20.0, 25.0),
            pb_k=(0.10, 0.35),
            dir_mode=("both", "long_only"),
        )
    if fam == "SG_08":
        return _expand_sg_grid(
            ff_opts,
            atr_cap=(1.05, 1.25, 1.45),
            hl_lb=(4, 8),
            dir_mode=("long_only", "both"),
        )
    if fam == "SG_09":
        return _expand_sg_grid(
            ff_opts,
            adx_min=(14.0, 19.0, 24.0),
            brk_mode=("don_break", "rally_reject"),
            don_p=(10, 18),
        )
    if fam == "SG_10":
        return _expand_sg_grid(
            ff_opts,
            z_th=(0.90, 1.35, 1.80),
            anchor=("cash_vwap", "ema21"),
            dir_mode=("both", "long_only"),
        )
    if fam in SG_CLASSIC_FAMILIES:
        return _build_sg_classic_grid(fam, ff_opts)
    return build_multiasset_family_grid(fam)


def precompute_stock_indicators(family: str, ctx: Dict[str, Any]) -> Dict[str, Any]:
    """
    Precomputes strictly causal, scale-invariant indicators for `SG_01..SG_10`
    and classic universal families on `ctx`.
    """
    fam = str(family).strip().upper()
    if fam not in SG_ALL_FAMILIES:
        ind = precompute_multiasset_indicators(fam, ctx)
        n = int(ind["n"])
        bars = ctx.get("bars")
        cm = ctx.get("cm", bars["close_time_ms"].to_numpy(np.int64) if bars is not None and "close_time_ms" in bars else None)
        if cm is not None:
            ind["cm"] = np.asarray(cm, dtype=np.int64)
        ind["c_dow"] = np.asarray(
            ctx.get("c_dow", bars.index.dayofweek.to_numpy(np.int8) if bars is not None else np.zeros(n, dtype=np.int8)),
            dtype=np.int8,
        )
        return ind

    ind = precompute_multiasset_indicators("TA_03", ctx)
    n = int(ind["n"])
    o, h, l, c = ind["o"], ind["h"], ind["l"], ind["c"]
    atr14 = ind["atr14"]
    bars = ctx.get("bars")

    cm = ctx.get("cm")
    if cm is None and bars is not None and "close_time_ms" in bars:
        cm = bars["close_time_ms"].to_numpy(np.int64)
    if cm is not None:
        ind["cm"] = np.asarray(cm, dtype=np.int64)

    ind["c_dow"] = np.asarray(
        ctx.get("c_dow", bars.index.dayofweek.to_numpy(np.int8) if bars is not None else np.zeros(n, dtype=np.int8)),
        dtype=np.int8,
    )
    for k in ("d1_bull", "d1_bear", "d1_not_runaway_bear", "d1_not_runaway_bull"):
        ind[k] = np.asarray(ctx.get(k, np.ones(n, dtype=bool)), dtype=bool)
    if "h4_ema90" in ctx:
        ind["h4_ema90"] = np.asarray(ctx["h4_ema90"], dtype=np.float64)
    else:
        ind["h4_ema90"] = np.full(n, np.nan, dtype=np.float64)

    sess_lvl = compute_stock_session_levels(ctx)
    ind.update(sess_lvl)

    if fam in ("SG_01", "SG_08", "SG_09"):
        ind["sg_e20"] = ema(c, 20)
        ind["sg_e50"] = ema(c, 50)
    if fam in ("SG_01", "SG_05"):
        ind["sg_wrsi3"] = causal_wilder_rsi(c, 3)
        ind["sg_wrsi5"] = causal_wilder_rsi(c, 5)
        ind["sg_pwrsi5"] = shift_past(ind["sg_wrsi5"], 1)
    if fam == "SG_02":
        gk12 = garman_klass_vol(o, h, l, c, 12)
        gk_sma48 = sma(gk12, 48)
        valid_gk = np.isfinite(gk12) & np.isfinite(gk_sma48) & (gk_sma48 > 0.0)
        gk_ratio = np.where(valid_gk, gk12 / np.maximum(gk_sma48, 1e-12), np.nan)
        ind["sg2_gk_ratio"] = gk_ratio
        ind["sg2_pgk_ratio"] = shift_past(gk_ratio, 1)
        ind["sg2_e21"] = ema(c, 21)
        for dp in (12, 20):
            dh, dl = donchian_prev(h, l, dp)
            ind[f"sg2_dh_{dp}"] = dh
            ind[f"sg2_dl_{dp}"] = dl
    if fam == "SG_03":
        ind["sg3_pvwap"] = shift_past(ind["cash_vwap"], 1)
    if fam in ("SG_04", "SG_07", "SG_09"):
        ind["sg_adx14"] = adx(h, l, c, 14)
    if fam == "SG_05":
        ind["sg5_e5"] = ema(c, 5)
        ind["sg5_e100"] = ema(c, 100)
        ind["sg5_pc2"] = shift_past(c, 2)
        ind["sg5_pwrsi3"] = shift_past(ind["sg_wrsi3"], 1)
    if fam == "SG_06":
        ind["sg6_wk_open"] = weekly_open_series(o, ind["c_dow"], ind.get("cm"))
        ind["sg6_e16"] = ema(c, 16)
    if fam == "SG_07":
        ind["sg7_e16"] = ema(c, 16)
        ind["sg7_e40"] = ema(c, 40)
    if fam == "SG_08":
        for lb in (4, 8):
            rmin = rolling_min(l, lb)
            rmax = rolling_max(h, lb)
            ind[f"sg8_prev_ll_{lb}"] = shift_past(rmin, 1)
            ind[f"sg8_older_ll_{lb}"] = shift_past(rmin, lb + 1)
            ind[f"sg8_prev_hh_{lb}"] = shift_past(rmax, 1)
            ind[f"sg8_older_hh_{lb}"] = shift_past(rmax, lb + 1)
    if fam == "SG_09":
        for dp in (10, 18):
            _, dl = donchian_prev(h, l, dp)
            ind[f"sg9_dl_{dp}"] = dl
    if fam == "SG_10":
        ind["sg10_e21"] = ema(c, 21)
        denom = np.maximum(atr14, 1e-12)
        z_vw = (c - ind["cash_vwap"]) / denom
        z_e21 = (c - ind["sg10_e21"]) / denom
        ind["sg10_z_vw"] = z_vw
        ind["sg10_pz_vw"] = shift_past(z_vw, 1)
        ind["sg10_z_e21"] = z_e21
        ind["sg10_pz_e21"] = shift_past(z_e21, 1)

    return ind


def _apply_stock_dir_mode(
    sig_l: np.ndarray,
    sig_s: np.ndarray,
    dir_mode: str,
) -> Tuple[np.ndarray, np.ndarray]:
    dm = str(dir_mode).strip().lower()
    if dm == "long_only":
        return sig_l, np.zeros(len(sig_l), dtype=bool)
    if dm == "short_only":
        return np.zeros(len(sig_s), dtype=bool), sig_s
    if dm == "both":
        return sig_l, sig_s
    raise ValueError(f"Invalid dir_mode={dir_mode!r}; expected 'both', 'long_only', or 'short_only'.")


def _signals_sg01(ind: Dict[str, Any], params: Dict[str, Any], base: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    o, h, l, c, ibs = ind["o"], ind["h"], ind["l"], ind["c"], ind["ibs"]
    atr14, e20, e50 = ind["atr14"], ind["sg_e20"], ind["sg_e50"]
    r5, pr5 = ind["sg_wrsi5"], ind["sg_pwrsi5"]
    r_th = float(params["rsi_th"])
    htf_strict = int(params["htf_flt"]) == 1
    htf_l = ind["h4_bull"] if htf_strict else ind["h4_not_strong_bear"]
    htf_s = ind["h4_bear"] if htf_strict else ind["h4_not_strong_bull"]

    pb_l = ((np.isfinite(pr5) & (pr5 <= r_th)) | (l <= e20 + 0.15 * atr14)) & np.isfinite(r5) & np.isfinite(pr5) & (r5 > pr5)
    pb_s = ((np.isfinite(pr5) & (pr5 >= (100.0 - r_th))) | (h >= e20 - 0.15 * atr14)) & np.isfinite(r5) & np.isfinite(pr5) & (r5 < pr5)

    sig_l = base & np.isfinite(e50) & (e20 > e50) & (c > e20) & (c > o) & (ibs >= 0.52) & pb_l & htf_l
    sig_s = base & np.isfinite(e50) & (e20 < e50) & (c < e20) & (c < o) & (ibs <= 0.48) & pb_s & htf_s
    el = (np.isfinite(e20) & ((c < e20) | (np.isfinite(r5) & (r5 >= 75.0)))).astype(np.uint8)
    exs = (np.isfinite(e20) & ((c > e20) | (np.isfinite(r5) & (r5 <= 25.0)))).astype(np.uint8)
    return sig_l, sig_s, el, exs


def _signals_sg02(ind: Dict[str, Any], params: Dict[str, Any], base: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    c, ibs, pc = ind["c"], ind["ibs"], ind["prev_c"]
    gkr, pgkr, e21 = ind["sg2_gk_ratio"], ind["sg2_pgk_ratio"], ind["sg2_e21"]
    sqz_th = float(params["sqz_th"])
    dp = int(params["don_p"])
    dh, dl = ind[f"sg2_dh_{dp}"], ind[f"sg2_dl_{dp}"]

    sqz_ok = ((np.isfinite(gkr) & (gkr <= sqz_th)) | (np.isfinite(pgkr) & (pgkr <= sqz_th))) & (ind["atr_rel"] <= 1.35)
    br_ok = ind["body_ratio"] >= 0.40
    sig_l = base & sqz_ok & br_ok & np.isfinite(dh) & np.isfinite(pc) & (pc <= dh) & (c > dh) & (ibs >= 0.54) & ind["h4_not_strong_bear"]
    sig_s = base & sqz_ok & br_ok & np.isfinite(dl) & np.isfinite(pc) & (pc >= dl) & (c < dl) & (ibs <= 0.46) & ind["h4_not_strong_bull"]
    el = (np.isfinite(e21) & (c < e21)).astype(np.uint8)
    exs = (np.isfinite(e21) & (c > e21)).astype(np.uint8)
    return sig_l, sig_s, el, exs


def _signals_sg03(ind: Dict[str, Any], params: Dict[str, Any], base: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    o, h, l, c, ibs = ind["o"], ind["h"], ind["l"], ind["c"], ind["ibs"]
    pc, atr14, vw, pvw = ind["prev_c"], ind["atr14"], ind["cash_vwap"], ind["sg3_pvwap"]
    sess_ok = ind["is_open_14_17"]
    er_ok = ind["er20"] >= float(params["er_min"])
    pb_k = float(params["pb_k"])

    touch_l = (l <= vw + pb_k * atr14) | (np.isfinite(pc) & np.isfinite(pvw) & (pc <= pvw))
    touch_s = (h >= vw - pb_k * atr14) | (np.isfinite(pc) & np.isfinite(pvw) & (pc >= pvw))
    sig_l = base & sess_ok & er_ok & np.isfinite(vw) & (c > vw) & (c > o) & (ibs >= 0.54) & touch_l & ind["h4_not_strong_bear"]
    sig_s = base & sess_ok & er_ok & np.isfinite(vw) & (c < vw) & (c < o) & (ibs <= 0.46) & touch_s & ind["h4_not_strong_bull"]
    el = (np.isfinite(vw) & (c < vw)).astype(np.uint8)
    exs = (np.isfinite(vw) & (c > vw)).astype(np.uint8)
    return sig_l, sig_s, el, exs


def _signals_sg04(ind: Dict[str, Any], params: Dict[str, Any], base: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    o, c, ibs, atr14 = ind["o"], ind["c"], ind["ibs"], ind["atr14"]
    vw, adx14 = ind["cash_vwap"], ind["sg_adx14"]
    p_cc, p_ok, c_open = ind["prev_cash_c"], ind["prev_cash_valid"], ind["cash_day_open"]
    gap_th = float(params["gap_th"])
    adx_ok = np.isfinite(adx14) & (adx14 <= float(params["adx_max"]))
    gap_atr = (c_open - p_cc) / np.maximum(atr14, 1e-12)
    vw_dev = (c - vw) / np.maximum(atr14, 1e-12)

    fade_l = p_ok & np.isfinite(gap_atr) & (gap_atr <= -gap_th) & np.isfinite(vw) & (vw_dev <= -0.15) & (c < vw)
    fade_s = p_ok & np.isfinite(gap_atr) & (gap_atr >= gap_th) & np.isfinite(vw) & (vw_dev >= 0.15) & (c > vw)
    sig_l = base & adx_ok & fade_l & (c > o) & (ibs >= 0.54) & ind["h4_not_strong_bear"]
    sig_s = base & adx_ok & fade_s & (c < o) & (ibs <= 0.46) & ind["h4_not_strong_bull"]
    el = (np.isfinite(vw) & (c >= vw)).astype(np.uint8)
    exs = (np.isfinite(vw) & (c <= vw)).astype(np.uint8)
    return sig_l, sig_s, el, exs


def _signals_sg05(ind: Dict[str, Any], params: Dict[str, Any], base: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    o, c, pc, pc2, ibs = ind["o"], ind["c"], ind["prev_c"], ind["sg5_pc2"], ind["ibs"]
    e5, e100 = ind["sg5_e5"], ind["sg5_e100"]
    rp = int(params["rsi_p"])
    r_val = ind[f"sg_wrsi{rp}"]
    pr_val = ind[f"sg5_pwrsi3"] if rp == 3 else ind["sg_pwrsi5"]
    r_th = float(params["rsi_th"])

    if int(params["flush_bars"]) >= 2:
        flush_ok = np.isfinite(pc) & np.isfinite(pc2) & (pc < pc2)
    else:
        flush_ok = np.isfinite(pc)

    h4_e90 = ind.get("h4_ema90", np.full(len(c), np.nan))
    d1_guard = np.where(np.isfinite(h4_e90), ind["d1_not_runaway_bear"], True)
    trend_guard = d1_guard & ind["h4_not_strong_bear"] & np.where(np.isfinite(e100), c > e100 * 0.96, True)
    rsi_dip = (np.isfinite(r_val) & (r_val <= r_th)) | (np.isfinite(pr_val) & (pr_val <= r_th) & np.isfinite(r_val) & (r_val > pr_val))

    sig_l = base & trend_guard & flush_ok & rsi_dip & (c > o) & (ibs >= 0.52)
    sig_s = np.zeros(len(c), dtype=bool)
    el = ((np.isfinite(e5) & (c >= e5)) | (np.isfinite(r_val) & (r_val >= 65.0))).astype(np.uint8)
    exs = np.zeros(len(c), dtype=np.uint8)
    return sig_l, sig_s, el, exs


def _signals_sg06(ind: Dict[str, Any], params: Dict[str, Any], base: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    o, h, l, c, ibs, atr14 = ind["o"], ind["h"], ind["l"], ind["c"], ind["ibs"], ind["atr14"]
    sw_k = float(params["sw_k"])
    if params["ref_mode"] == "wk_open":
        ref_h = ind["sg6_wk_open"]
        ref_l = ind["sg6_wk_open"]
        ref_ok = np.isfinite(ref_h)
    else:
        ref_h = ind["prev_cash_h"]
        ref_l = ind["prev_cash_l"]
        ref_ok = ind["prev_cash_valid"] & np.isfinite(ref_h) & np.isfinite(ref_l)

    e16 = ind["sg6_e16"]
    sig_l = base & ref_ok & (l < ref_l - sw_k * atr14) & (c > ref_l) & (c > o) & (ibs >= 0.52) & ind["h4_not_strong_bear"]
    sig_s = base & ref_ok & (h > ref_h + sw_k * atr14) & (c < ref_h) & (c < o) & (ibs <= 0.48) & ind["h4_not_strong_bull"]
    el = (np.isfinite(e16) & (c < e16)).astype(np.uint8)
    exs = (np.isfinite(e16) & (c > e16)).astype(np.uint8)
    return sig_l, sig_s, el, exs


def _signals_sg07(ind: Dict[str, Any], params: Dict[str, Any], base: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    o, h, l, c, ibs, atr14 = ind["o"], ind["h"], ind["l"], ind["c"], ind["ibs"], ind["atr14"]
    adx14, e16, e40 = ind["sg_adx14"], ind["sg7_e16"], ind["sg7_e40"]
    adx_ok = np.isfinite(adx14) & (adx14 >= float(params["adx_min"])) & (ind["er20"] >= 0.16)
    pb_k = float(params["pb_k"])

    sig_l = base & adx_ok & np.isfinite(e40) & (e16 > e40) & (l <= e16 + pb_k * atr14) & (c > e16) & (c > o) & (ibs >= 0.54) & ind["h4_bull"]
    sig_s = base & adx_ok & np.isfinite(e40) & (e16 < e40) & (h >= e16 - pb_k * atr14) & (c < e16) & (c < o) & (ibs <= 0.46) & ind["h4_bear"]
    el = (np.isfinite(e40) & (c < e40)).astype(np.uint8)
    exs = (np.isfinite(e40) & (c > e40)).astype(np.uint8)
    return sig_l, sig_s, el, exs


def _signals_sg08(ind: Dict[str, Any], params: Dict[str, Any], base: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    o, c, ibs = ind["o"], ind["c"], ind["ibs"]
    e20, e50 = ind["sg_e20"], ind["sg_e50"]
    lb = int(params["hl_lb"])
    prev_ll, older_ll = ind[f"sg8_prev_ll_{lb}"], ind[f"sg8_older_ll_{lb}"]
    prev_hh, older_hh = ind[f"sg8_prev_hh_{lb}"], ind[f"sg8_older_hh_{lb}"]
    quiet_ok = ind["atr_rel"] <= float(params["atr_cap"])

    hl_ok = np.isfinite(prev_ll) & np.isfinite(older_ll) & (prev_ll > older_ll)
    lh_ok = np.isfinite(prev_hh) & np.isfinite(older_hh) & (prev_hh < older_hh)
    sig_l = base & quiet_ok & hl_ok & np.isfinite(e50) & (c > e20) & (e20 >= e50 * 0.995) & (c > o) & (ibs >= 0.52) & ind["h4_not_strong_bear"]
    sig_s = base & quiet_ok & lh_ok & np.isfinite(e50) & (c < e20) & (e20 <= e50 * 1.005) & (c < o) & (ibs <= 0.48) & ind["h4_not_strong_bull"]
    el = (np.isfinite(e20) & (c < e20)).astype(np.uint8)
    exs = (np.isfinite(e20) & (c > e20)).astype(np.uint8)
    return sig_l, sig_s, el, exs


def _signals_sg09(ind: Dict[str, Any], params: Dict[str, Any], base: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    o, h, c, pc, ibs, atr14 = ind["o"], ind["h"], ind["c"], ind["prev_c"], ind["ibs"], ind["atr14"]
    e20, e50, adx14 = ind["sg_e20"], ind["sg_e50"], ind["sg_adx14"]
    h4_e90 = ind.get("h4_ema90", np.full(len(c), np.nan))
    d1_bear_eff = np.where(np.isfinite(h4_e90), ind["d1_bear"], True)
    bear_reg = ind["h4_bear"] & d1_bear_eff & np.isfinite(e50) & (e20 < e50) & np.isfinite(adx14) & (adx14 >= float(params["adx_min"]))

    if params["brk_mode"] == "don_break":
        dl = ind[f"sg9_dl_{int(params['don_p'])}"]
        sig_s = base & bear_reg & np.isfinite(dl) & np.isfinite(pc) & (pc >= dl) & (c < dl) & (c < o) & (ibs <= 0.45) & (ind["body_ratio"] >= 0.36)
    else:
        sig_s = base & bear_reg & np.isfinite(atr14) & (h >= e20 - 0.20 * atr14) & (c < e20) & (c < o) & (ibs <= 0.45)

    sig_l = np.zeros(len(c), dtype=bool)
    el = np.zeros(len(c), dtype=np.uint8)
    exs = (np.isfinite(e20) & (c > e20)).astype(np.uint8)
    return sig_l, sig_s, el, exs


def _signals_sg10(ind: Dict[str, Any], params: Dict[str, Any], base: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    o, c, ibs = ind["o"], ind["c"], ind["ibs"]
    h4_adx = ind["h4_adx14"]
    adx_cap = np.isfinite(h4_adx) & (h4_adx <= 34.0)
    z_th = float(params["z_th"])
    if params["anchor"] == "cash_vwap":
        anchor_px, z, pz = ind["cash_vwap"], ind["sg10_z_vw"], ind["sg10_pz_vw"]
    else:
        anchor_px, z, pz = ind["sg10_e21"], ind["sg10_z_e21"], ind["sg10_pz_e21"]

    sig_l = base & adx_cap & np.isfinite(pz) & np.isfinite(z) & (pz <= -z_th) & (z > pz) & (c > o) & (ibs >= 0.54) & ind["h4_not_strong_bear"]
    sig_s = base & adx_cap & np.isfinite(pz) & np.isfinite(z) & (pz >= z_th) & (z < pz) & (c < o) & (ibs <= 0.46) & ind["h4_not_strong_bull"]
    el = (np.isfinite(anchor_px) & (c >= anchor_px)).astype(np.uint8)
    exs = (np.isfinite(anchor_px) & (c <= anchor_px)).astype(np.uint8)
    return sig_l, sig_s, el, exs


_SG_SIGNAL_MAP: Dict[str, Callable[..., Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]] = {
    "SG_01": _signals_sg01,
    "SG_02": _signals_sg02,
    "SG_03": _signals_sg03,
    "SG_04": _signals_sg04,
    "SG_05": _signals_sg05,
    "SG_06": _signals_sg06,
    "SG_07": _signals_sg07,
    "SG_08": _signals_sg08,
    "SG_09": _signals_sg09,
    "SG_10": _signals_sg10,
}


def compute_stock_raw_entries(
    family: str,
    ind: Dict[str, Any],
    params: Dict[str, Any],
    max_sp: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """
    Computes strictly causal raw entry signals `(es, el, ex_s, cnt)` for `SG_01..SG_10`
    and classic universal families, enforcing scale-invariant ATR/spread guards and
    blocking new entries on Friday `c_hr >= 19` UTC when `fri_flat == 1`.
    """
    fam = str(family).strip().upper()
    n = int(ind["n"])
    if n == 0:
        empty_i8 = np.empty(0, dtype=np.int8)
        empty_u8 = np.empty(0, dtype=np.uint8)
        return empty_i8, empty_u8, empty_u8, 0

    sym = validate_stock_symbol(str(ind.get("symbol", "AAPL")))
    spec = get_stock_asset_spec(sym)
    max_sl_p = float(spec["max_sl_pips"])
    fri_flat = int(params.get("fri_flat", 0))

    if fam in _SG_SIGNAL_MAP:
        atr14_p = ind["atr14_pips"]
        amax = float(params.get("atr_max", 2.15))
        sl_m_f = float(params.get("sl_m", 1.5))
        base_ok = (
            np.isfinite(atr14_p)
            & (ind["atr_rel"] <= amax)
            & (atr14_p * sl_m_f <= max_sl_p * 1.85)
            & (ind["sp"] <= float(max_sp))
        )
        if fri_flat == 1:
            base_ok &= ~(((ind["c_dow"] == 4) & (ind["c_hr"] >= 19)) | (ind["c_dow"] >= 5))

        sig_l, sig_s, el, ex_s = dispatch_family_signals(fam, ind, params, base_ok, _SG_SIGNAL_MAP)
        default_dm = "long_only" if fam == "SG_05" else ("short_only" if fam == "SG_09" else "both")
        dm = str(params.get("dir_mode", default_dm)).lower()
        sig_l, sig_s = _apply_stock_dir_mode(sig_l, sig_s, dm)
        es = np.zeros(n, dtype=np.int8)
        es[sig_l & ~sig_s] = 1
        es[sig_s & ~sig_l] = -1
        return es, el, ex_s, int(np.count_nonzero(es))

    es, el, ex_s, _ = compute_multiasset_raw_entries(fam, ind, params, max_sp)
    if fri_flat == 1:
        no_fri = ~(((ind["c_dow"] == 4) & (ind["c_hr"] >= 19)) | (ind["c_dow"] >= 5))
        es = np.where(no_fri, es, np.int8(0)).astype(np.int8)
    return es, el, ex_s, int(np.count_nonzero(es))


def compute_stock_signals(
    family: str,
    ind: Dict[str, Any],
    params: Dict[str, Any],
    max_sp: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """
    Full strictly causal signal + ATR SL/TP + `build_dynamic_exit_signals_v3` builder
    emitting `exit_signal == 2` on Friday `c_hr >= 19` UTC when `fri_flat == 1`.
    """
    sym = validate_stock_symbol(str(ind.get("symbol", "AAPL")))
    spec = get_stock_asset_spec(sym)
    comm_p, base_slip, _ = get_asset_friction(sym)
    max_sl_p = float(spec["max_sl_pips"])

    es, el, ex_s, cnt = compute_stock_raw_entries(family, ind, params, max_sp)
    n = int(ind["n"])
    if n == 0:
        return es, np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64), 0

    ex_mode = str(params.get("exit_mode", "ind_exit"))
    el_use, ex_use, stale, ratchet, trail_m, be_trig = _exit_flags_from_mode(ex_mode, el, ex_s, n)

    atr_safe = np.nan_to_num(ind["atr14_pips"], nan=50.0)
    sl_a = np.clip(atr_safe * float(params["sl_m"]), 7.0, max_sl_p)
    tp_a = np.clip(atr_safe * float(params["tp_m"]), 10.5, max_sl_p * 3.2)

    fri_flat = int(params.get("fri_flat", 0))
    cm = ind.get("cm")
    if cm is not None and len(cm) == n:
        fri_close, week_end = compute_stock_week_end(cm, ind["c_dow"], ind["c_hr"], fri_flat=fri_flat)
    else:
        if fri_flat == 1:
            fri_close = (((ind["c_dow"] == 4) & (ind["c_hr"] >= 19)) | (ind["c_dow"] >= 5)).astype(np.uint8)
        else:
            fri_close = np.zeros(n, dtype=np.uint8)
        week_end = np.maximum(ind.get("week_end", np.zeros(n, dtype=np.uint8)), fri_close).astype(np.uint8)

    roll_flat = 0 if fri_flat == 1 else int(params.get("roll_flat", -1))
    sigs = build_dynamic_exit_signals_v3(
        es, el_use, ex_use, sl_a, tp_a,
        max(5, int(params["max_hold"])),
        fri_close, week_end, ind["c_hr"],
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
# 4. 3-Layer Discovery-Only Anti-Overfitting Pipeline
# ==============================================================================
def _apply_stock_week_end_context(ctx: Dict[str, Any], fri_flat: int) -> Tuple[np.ndarray, np.ndarray]:
    if "cm" in ctx and len(ctx["cm"]) == int(ctx["n"]):
        return compute_stock_week_end(ctx["cm"], ctx["c_dow"], ctx["c_hr"], fri_flat=fri_flat)
    if int(fri_flat) == 1:
        fc = (((ctx["c_dow"] == 4) & (ctx["c_hr"] >= 19)) | (ctx["c_dow"] >= 5)).astype(np.uint8)
    else:
        fc = np.zeros(int(ctx["n"]), dtype=np.uint8)
    return fc, np.maximum(ctx.get("week_end", np.zeros(int(ctx["n"]), dtype=np.uint8)), fc).astype(np.uint8)


def evaluate_stock_candidate(
    segments: List[Dict[str, Any]],
    seg_signals: List[Tuple[np.ndarray, np.ndarray, np.ndarray]],
    max_spread: Optional[float] = None,
    fri_flat: int = 0,
    target_risk_usd: float = 75.0,
    min_lot: float = 0.01,
    max_lot: float = 2.00,
) -> Dict[str, Any]:
    """
    Evaluates a universal candidate on ONE stock across its 4 Discovery segments (`Seg 0..3`)
    at `1.0x` (`base_slip`) and `1.30x` spread + `stress_slip` (`fri_flat` respected identically).
    """
    sym = validate_stock_symbol(str(segments[0]["symbol"]))
    spec = get_stock_asset_spec(sym)
    ps = float(spec["pip_size"])
    pip_val = float(spec["pip_val_usd"])
    comm_p, base_slip, stress_slip = get_asset_friction(sym)
    ms = float(max_spread if max_spread is not None else spec["max_spread"])
    roll_flat = 0 if int(fri_flat) == 1 else -1

    p_segs, d_segs, ts_segs, sl_segs, yrs_segs, era_segs = [], [], [], [], [], []
    pst_segs, slst_segs = [], []

    for ctx, (sigs, sl_a, tp_a) in zip(segments, seg_signals):
        _, we_eff = _apply_stock_week_end_context(ctx, fri_flat=int(fri_flat))
        p, _, d, b, sl_t = _sim_segment_bars_with_sl(
            sigs, sl_a, tp_a,
            ctx["bo"], ctx["bh"], ctx["bl"], ctx["bc"],
            ctx["ao"], ctx["ah"], ctx["al"], ctx["ac"],
            ctx["sp"], ctx["c_hr"], we_eff, ctx["wks"],
            ps, comm_p, base_slip, ms, 1.0, roll_flat,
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
            ctx["sp"], ctx["c_hr"], we_eff, ctx["wks"],
            ps, comm_p, stress_slip, ms * 1.30, 1.30, roll_flat,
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
        return (p_arr * lots * pip_val) / 100.0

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

    gp_pct = float(np.sum(ret_all[ret_all > 0.0])) if len(ret_all) > 0 else 0.0
    gl_pct = float(np.abs(np.sum(ret_all[ret_all < 0.0]))) if len(ret_all) > 0 else 0.0
    comb["gp_pct"] = round(gp_pct, 4)
    comb["gl_pct"] = round(gl_pct, 4)

    tier_raw, viability = grade_dual_era_viability(seg_a, seg_b, st_a, st_b, stage="DISCOVERY")
    long_s = _calc_stats(ret_all[dirs == 1])
    short_s = _calc_stats(ret_all[dirs == -1])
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
        if tier_raw != "REJECTED"
        else 0.0
    )

    return {
        "symbol": sym,
        "tier": tier_raw,
        "score": score,
        "diag_score": diag_score,
        "viability": viability,
        "combined": comb,
        "seg_a": seg_a,
        "seg_b": seg_b,
        "stress_13x": st_res,
        "stress_era_a": st_a,
        "stress_era_b": st_b,
        "long": long_s,
        "short": short_s,
        "trade_ts": [int(x) for x in trade_ts],
        "_ret_pairs": list(zip(trade_ts.tolist(), ret_all.tolist())),
    }


def _infer_gp_gl(comb: Dict[str, Any]) -> Tuple[float, float]:
    """Extracts `(gp, gl)` from `combined` dict (using exact `gp_pct`/`gl_pct` when present)."""
    if "gp_pct" in comb and "gl_pct" in comb:
        return float(comb["gp_pct"]), float(comb["gl_pct"])
    if "gp" in comb and "gl" in comb:
        return float(comb["gp"]), float(comb["gl"])
    pf = float(comb.get("pf", 0.0))
    net = float(comb.get("total_return_pct", comb.get("net", 0.0)))
    trades = int(comb.get("trades", 0))
    if trades <= 0:
        return 0.0, 0.0
    if pf >= 99.0 and net > 0.0:
        return net, 0.0
    if pf <= 0.0:
        return 0.0, abs(net)
    if abs(pf - 1.0) > 1e-4:
        gl = max(net / (pf - 1.0), 0.0)
        gp = pf * gl
        if gp >= 0.0 and gl >= 0.0 and (net >= 0.0 and pf > 1.0 or net <= 0.0 and pf < 1.0):
            return gp, gl
    scale = max(abs(net), float(trades))
    return pf * scale, scale


def aggregate_4stock_discovery(per_stock_evals: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """
    Aggregates per-stock Discovery evaluations across all 4 stocks into pooled
    profit factor, pooled Calmar, stress positivity, and cross-stock pass stats.
    """
    n_stocks = max(len(per_stock_evals), 1)
    tot_gp = 0.0
    tot_gl = 0.0
    tot_ret = 0.0
    tot_yrs = 0.0
    tot_trades = 0
    stress_a_net = 0.0
    stress_b_net = 0.0
    dd_list: List[float] = []
    ret_pairs: List[Tuple[int, float]] = []
    pass_count = 0
    ticker_pfs: List[float] = []

    for sym, ev in per_stock_evals.items():
        comb = ev.get("combined") or {}
        seg_a = ev.get("seg_a") or {}
        seg_b = ev.get("seg_b") or {}
        st_a = ev.get("stress_era_a") or {}
        st_b = ev.get("stress_era_b") or {}

        gp_i, gl_i = _infer_gp_gl(comb)
        tot_gp += gp_i
        tot_gl += gl_i
        tot_ret += float(comb.get("total_return_pct", float(seg_a.get("total_return_pct", 0.0)) + float(seg_b.get("total_return_pct", 0.0))))
        yrs_i = float(comb.get("years", float(seg_a.get("years", 0.0)) + float(seg_b.get("years", 0.0))))
        if yrs_i <= 0.0:
            yrs_i = 1.0
        tot_yrs += yrs_i
        tot_trades += int(comb.get("trades", int(seg_a.get("trades", 0)) + int(seg_b.get("trades", 0))))
        stress_a_net += float(st_a.get("net", 0.0))
        stress_b_net += float(st_b.get("net", 0.0))

        dd_i = float(comb.get("max_dd_pct", max(float(seg_a.get("max_dd_pct", 0.0)), float(seg_b.get("max_dd_pct", 0.0)))))
        dd_list.append(dd_i)

        if ev.get("_ret_pairs"):
            ret_pairs.extend(ev["_ret_pairs"])

        both_pos = float(seg_a.get("net", 0.0)) > 0.0 and float(seg_b.get("net", 0.0)) > 0.0
        if both_pos:
            pass_count += 1
        pf_i = float(comb.get("pf", 0.0))
        ticker_pfs.append(pf_i)

    pooled_pf = round(tot_gp / tot_gl, 2) if tot_gl > 1e-9 else (99.0 if tot_gp > 0.0 else 0.0)
    pooled_ann_ret = round(tot_ret / max(tot_yrs, 0.1), 2)

    if ret_pairs:
        ret_pairs.sort(key=lambda x: x[0])
        ew_rets = np.asarray([r / float(n_stocks) for _, r in ret_pairs], dtype=np.float64)
        pooled_dd = round(max(_max_dd_pct(ew_rets), 0.20), 2)
    else:
        avg_dd = float(np.mean(dd_list)) if dd_list else 0.0
        pooled_dd = round(max(avg_dd, 0.20), 2)

    pooled_calmar = round(pooled_ann_ret / max(pooled_dd, 0.20), 2) if pooled_ann_ret > 0.0 else 0.0
    stress_both_pos = bool(stress_a_net > 0.0 and stress_b_net > 0.0)
    min_ticker_pf = round(min(ticker_pfs) if ticker_pfs else 0.0, 2)

    return {
        "pooled_pf": float(pooled_pf),
        "pooled_calmar": float(pooled_calmar),
        "pooled_ann_return_pct": float(pooled_ann_ret),
        "pooled_max_dd_pct": float(pooled_dd),
        "pooled_trades": int(tot_trades),
        "stress_both_pos": stress_both_pos,
        "stress_era_a_net": round(stress_a_net, 2),
        "stress_era_b_net": round(stress_b_net, 2),
        "cross_stock_pass_count": int(pass_count),
        "total_stocks": int(len(per_stock_evals)),
        "min_ticker_disc_pf": float(min_ticker_pf),
    }


def check_pooled_viability_gate(
    pooled_eval: Dict[str, Any],
    *,
    min_pooled_pf: float = 1.14,
    min_pooled_calmar: float = 0.70,
) -> Tuple[bool, List[str]]:
    """Layer 1 Gate: Pooled 4-stock Discovery viability (`pooled_pf`, `pooled_calmar`, `stress_both_pos`)."""
    reasons: List[str] = []
    pf = float(pooled_eval.get("pooled_pf", 0.0))
    cal = float(pooled_eval.get("pooled_calmar", 0.0))
    st_ok = bool(pooled_eval.get("stress_both_pos", False))

    if pf < float(min_pooled_pf):
        reasons.append(f"pooled_pf={pf:.2f}<{min_pooled_pf:.2f}")
    if cal < float(min_pooled_calmar):
        reasons.append(f"pooled_calmar={cal:.2f}<{min_pooled_calmar:.2f}")
    if not st_ok:
        reasons.append("stress_both_pos=False")
    return len(reasons) == 0, reasons


def check_cross_stock_consensus(
    per_stock_evals: Dict[str, Dict[str, Any]],
    *,
    min_pass_count: int = 3,
    min_ticker_pf: float = 0.85,
) -> Tuple[bool, Dict[str, Any]]:
    """
    Layer 2 Gate: Cross-stock consensus (`>= 3/4` stocks positive in BOTH Discovery
    eras `seg_a["net"] > 0` and `seg_b["net"] > 0`) AND `min_ticker_disc_pf >= 0.85`.
    """
    pass_syms: List[str] = []
    fail_syms: List[str] = []
    ticker_pfs: Dict[str, float] = {}
    for sym, ev in per_stock_evals.items():
        seg_a = ev.get("seg_a") or {}
        seg_b = ev.get("seg_b") or {}
        comb = ev.get("combined") or {}
        pf_i = float(comb.get("pf", 0.0))
        ticker_pfs[sym] = pf_i
        if float(seg_a.get("net", 0.0)) > 0.0 and float(seg_b.get("net", 0.0)) > 0.0:
            pass_syms.append(sym)
        else:
            fail_syms.append(sym)

    min_pf = min(ticker_pfs.values()) if ticker_pfs else 0.0
    reasons: List[str] = []
    if len(pass_syms) < int(min_pass_count):
        reasons.append(f"consensus={len(pass_syms)}/{len(per_stock_evals)}<{min_pass_count}")
    if min_pf < float(min_ticker_pf):
        reasons.append(f"min_ticker_disc_pf={min_pf:.2f}<{min_ticker_pf:.2f}")

    meta = {
        "cross_stock_pass_count": len(pass_syms),
        "total_stocks": len(per_stock_evals),
        "pass_symbols": pass_syms,
        "fail_symbols": fail_syms,
        "min_ticker_disc_pf": round(min_pf, 2),
        "ticker_pfs": ticker_pfs,
        "fail_reasons": reasons,
    }
    return len(reasons) == 0, meta


def _param_lookup_key(params: Dict[str, Any]) -> str:
    clean = {
        k: v
        for k, v in params.items()
        if k not in ("sizing_mode", "target_risk_usd")
    }
    return json.dumps(clean, sort_keys=True)


def build_plateau_neighbor_params(
    family: str,
    params: Dict[str, Any],
    grid: Optional[Sequence[Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """
    Generates up to `6` local parameter neighbors in the same `(family, tf)` by
    perturbing `sl_m`, `tp_m`, and the family's primary entry parameter by +/-1 grid step.
    """
    fam = str(family).strip().upper()
    base = dict(params)
    neighbors: List[Dict[str, Any]] = []
    seen_keys: set[str] = {_param_lookup_key(base)}

    def _add_cand(cand_p: Dict[str, Any]) -> None:
        k = _param_lookup_key(cand_p)
        if k not in seen_keys:
            seen_keys.add(k)
            neighbors.append(cand_p)

    # 1. Perturb sl_m by +/-1 step (grid adjacent or +/-0.20)
    cur_sl = float(base.get("sl_m", 1.5))
    sl_vals = sorted({round(float(g["sl_m"]), 4) for g in (grid or ()) if "sl_m" in g})
    if len(sl_vals) >= 2 and round(cur_sl, 4) in sl_vals:
        idx = sl_vals.index(round(cur_sl, 4))
        sl_cands = []
        if idx > 0:
            sl_cands.append(sl_vals[idx - 1])
        else:
            sl_cands.append(max(0.7, round(cur_sl - 0.20, 2)))
        if idx + 1 < len(sl_vals):
            sl_cands.append(sl_vals[idx + 1])
        else:
            sl_cands.append(round(cur_sl + 0.20, 2))
    else:
        sl_cands = [max(0.7, round(cur_sl - 0.20, 2)), round(cur_sl + 0.20, 2)]
    for sv in sl_cands:
        np_d = dict(base)
        np_d["sl_m"] = float(sv)
        _add_cand(np_d)

    # 2. Perturb tp_m by +/-1 step (grid adjacent or +/-0.40)
    cur_tp = float(base.get("tp_m", 3.2))
    tp_vals = sorted({round(float(g["tp_m"]), 4) for g in (grid or ()) if "tp_m" in g})
    if len(tp_vals) >= 2 and round(cur_tp, 4) in tp_vals:
        idx = tp_vals.index(round(cur_tp, 4))
        tp_cands = []
        if idx > 0:
            tp_cands.append(max(cur_sl + 0.3, tp_vals[idx - 1]))
        else:
            tp_cands.append(max(cur_sl + 0.3, round(cur_tp - 0.40, 2)))
        if idx + 1 < len(tp_vals):
            tp_cands.append(tp_vals[idx + 1])
        else:
            tp_cands.append(round(cur_tp + 0.40, 2))
    else:
        tp_cands = [max(cur_sl + 0.3, round(cur_tp - 0.40, 2)), round(cur_tp + 0.40, 2)]
    for tv in tp_cands:
        np_d = dict(base)
        np_d["tp_m"] = float(tv)
        _add_cand(np_d)

    # 3. Perturb primary entry parameter by +/-1 grid step
    p_key = _SG_PRIMARY_PARAM.get(fam)
    if not p_key or p_key not in base:
        ignore = {"exit_mode", "sl_m", "tp_m", "max_hold", "atr_max", "fri_flat", "roll_flat", "sizing_mode", "target_risk_usd", "dir_mode"}
        for k, v in base.items():
            if k not in ignore and isinstance(v, (int, float)):
                p_key = k
                break

    if p_key and p_key in base:
        grid_vals = []
        if grid:
            raw_vals = [g[p_key] for g in grid if p_key in g]
            try:
                grid_vals = sorted(set(raw_vals))
            except TypeError:
                grid_vals = list(dict.fromkeys(raw_vals))
        cur_val = base[p_key]
        if cur_val in grid_vals and len(grid_vals) >= 2:
            idx = grid_vals.index(cur_val)
            if idx > 0:
                np_d = dict(base)
                np_d[p_key] = grid_vals[idx - 1]
                _add_cand(np_d)
            if idx + 1 < len(grid_vals):
                np_d = dict(base)
                np_d[p_key] = grid_vals[idx + 1]
                _add_cand(np_d)
        elif isinstance(cur_val, (int, float)) and not isinstance(cur_val, bool):
            step = max(abs(float(cur_val)) * 0.20, 1.0 if isinstance(cur_val, int) else 0.15)
            for d_val in (-step, step):
                np_d = dict(base)
                new_v = cur_val + d_val
                np_d[p_key] = int(round(new_v)) if isinstance(cur_val, int) else round(float(new_v), 4)
                _add_cand(np_d)

    return neighbors[:6]


def check_parameter_plateau(
    neighbor_pooled_evals: Sequence[Dict[str, Any]],
    *,
    min_pass_pct: float = 60.0,
    min_median_pf: float = 1.06,
) -> Tuple[bool, Dict[str, Any]]:
    """
    Layer 3 Gate: Parameter-Plateau Stability over local `+/-1` step neighbors.
    Requires `>= 60%` of neighbors profitable (`pooled_pf > 1.0`) AND
    `median_neighbor_pf >= 1.06`.
    """
    pfs = [float(n.get("pooled_pf", 0.0)) for n in neighbor_pooled_evals]
    n_tot = len(pfs)
    if n_tot == 0:
        return False, {
            "plateau_neighbors": 0,
            "plateau_pass_count": 0,
            "plateau_pass_pct": 0.0,
            "plateau_median_pf": 0.0,
            "fail_reasons": ["no_plateau_neighbors"],
        }

    pass_cnt = sum(1 for pf in pfs if pf > 1.0)
    pass_pct = round(100.0 * float(pass_cnt) / float(n_tot), 1)
    median_pf = round(float(np.median(np.asarray(pfs, dtype=np.float64))), 2)

    reasons: List[str] = []
    if pass_pct < float(min_pass_pct):
        reasons.append(f"plateau_pass_pct={pass_pct:.1f}%<{min_pass_pct:.1f}%")
    if median_pf < float(min_median_pf):
        reasons.append(f"plateau_median_pf={median_pf:.2f}<{min_median_pf:.2f}")

    return len(reasons) == 0, {
        "plateau_neighbors": int(n_tot),
        "plateau_pass_count": int(pass_cnt),
        "plateau_pass_pct": pass_pct,
        "plateau_median_pf": median_pf,
        "neighbor_pfs": [round(x, 2) for x in pfs],
        "fail_reasons": reasons,
    }


def screen_3layer_universal_candidate(
    family: str,
    params: Dict[str, Any],
    per_stock_evals: Dict[str, Dict[str, Any]],
    neighbor_eval_fn: Callable[[Dict[str, Any]], Dict[str, Any]],
    grid: Optional[Sequence[Dict[str, Any]]] = None,
    *,
    min_pooled_pf: float = 1.14,
    min_pooled_calmar: float = 0.70,
    min_pass_count: int = 3,
    min_ticker_pf: float = 0.85,
    min_plateau_pct: float = 60.0,
    min_plateau_median_pf: float = 1.06,
) -> Dict[str, Any]:
    """
    Executes the full 3-Layer Discovery-only Anti-Overfitting Gate on a universal
    `(family, tf, params)` candidate across all 4 stocks.
    """
    pooled = aggregate_4stock_discovery(per_stock_evals)
    l1_ok, l1_reasons = check_pooled_viability_gate(
        pooled, min_pooled_pf=min_pooled_pf, min_pooled_calmar=min_pooled_calmar
    )
    l2_ok, l2_meta = check_cross_stock_consensus(
        per_stock_evals, min_pass_count=min_pass_count, min_ticker_pf=min_ticker_pf
    )

    l3_ok = False
    l3_meta: Dict[str, Any] = {
        "plateau_neighbors": 0,
        "plateau_pass_count": 0,
        "plateau_pass_pct": 0.0,
        "plateau_median_pf": 0.0,
        "fail_reasons": ["skipped_prior_layer_failed"],
    }
    if l1_ok and l2_ok:
        neigh_params = build_plateau_neighbor_params(family, params, grid=grid)
        neigh_evals = [neighbor_eval_fn(np_p) for np_p in neigh_params]
        l3_ok, l3_meta = check_parameter_plateau(
            neigh_evals, min_pass_pct=min_plateau_pct, min_median_pf=min_plateau_median_pf
        )

    passed = bool(l1_ok and l2_ok and l3_ok)
    all_reasons = l1_reasons + list(l2_meta.get("fail_reasons", [])) + (list(l3_meta.get("fail_reasons", [])) if (l1_ok and l2_ok) else [])
    return {
        "passed": passed,
        "layer1_ok": l1_ok,
        "layer2_ok": l2_ok,
        "layer3_ok": l3_ok,
        "fail_reasons": all_reasons,
        **pooled,
        "pass_symbols": l2_meta["pass_symbols"],
        "fail_symbols": l2_meta["fail_symbols"],
        "ticker_pfs": l2_meta["ticker_pfs"],
        "plateau_neighbors": l3_meta["plateau_neighbors"],
        "plateau_pass_count": l3_meta["plateau_pass_count"],
        "plateau_pass_pct": l3_meta["plateau_pass_pct"],
        "plateau_median_pf": l3_meta["plateau_median_pf"],
    }


# ==============================================================================
# 5. Wave 2 M15 Composite Engine (`sg_universal_2x`)
# ==============================================================================
def _is_universal_stage1_component(item: Dict[str, Any]) -> bool:
    """
    Validates that a Stage 1 component passed cross-stock universal consensus
    (`>= 3/4` stocks positive in both Discovery eras, `min_ticker_disc_pf >= 0.85`),
    pooled viability (`pooled_pf >= 1.14`, `pooled_calmar >= 0.70`, `stress_both_pos`),
    and parameter plateau stability (`>= 60%` neighbors profitable, `median_pf >= 1.06`).
    """
    if "passed_3layer" in item and not bool(item["passed_3layer"]):
        return False
    if int(item.get("cross_stock_pass_count", 0) or 0) < 3:
        return False
    if item.get("min_ticker_disc_pf") is not None and float(item["min_ticker_disc_pf"]) < 0.85:
        return False
    if item.get("pooled_pf") is not None and float(item["pooled_pf"]) < 1.14:
        return False
    if item.get("pooled_calmar") is not None and float(item["pooled_calmar"]) < 0.70:
        return False
    if "stress_both_pos" in item and item["stress_both_pos"] is not None and not bool(item["stress_both_pos"]):
        return False
    if float(item.get("plateau_pass_pct", 0.0) or 0.0) < 60.0:
        return False
    if float(item.get("plateau_median_pf", 0.0) or 0.0) < 1.06:
        return False
    return True


def _component_rank_key(item: Dict[str, Any]) -> Tuple[float, int, float, float]:
    return (
        float(item.get("plateau_median_pf", 0.0) or 0.0),
        int(item.get("cross_stock_pass_count", 0) or 0),
        float(item.get("pooled_pf", item.get("disc_score", 0.0)) or 0.0),
        float(item.get("disc_score", 0.0) or 0.0),
    )


def _component_overlap_pct(c_a: Dict[str, Any], c_b: Dict[str, Any]) -> float:
    pst_a = c_a.get("per_stock_ts") or {}
    pst_b = c_b.get("per_stock_ts") or {}
    shared = [s for s in STOCK_4_SYMBOLS if pst_a.get(s) and pst_b.get(s)]
    if shared:
        vals = [_sym_overlap_pct(pst_a[s], pst_b[s]) for s in shared]
        return float(np.mean(vals))
    ts_a = c_a.get("disc_ts") or []
    ts_b = c_b.get("disc_ts") or []
    if ts_a and ts_b:
        return float(_sym_overlap_pct(ts_a, ts_b))
    return 0.0


def load_stock_stage1_components(
    comp_dirs: Sequence[Path],
    out_dir: Optional[Path] = None,
    target_symbol: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    Scans `comp_dirs` (and `out_dir`) via `rglob("*_disc_components.json")` for
    Wave 1 plateau-verified & cross-stock universal stock components (handling both
    per-ticker `{sym}_sg_*_disc_components.json` and shared universal component lists),
    deduplicating by `(family, tf, params)` and preserving `per_stock_ts`.
    """
    scan_dirs: List[Path] = []
    seen_dirs: set[Path] = set()
    for d in list(comp_dirs) + ([out_dir] if out_dir is not None else []):
        if d is None:
            continue
        p = Path(d)
        rp = p.resolve()
        if p.is_dir() and rp not in seen_dirs:
            seen_dirs.add(rp)
            scan_dirs.append(p)

    by_sig: Dict[str, Dict[str, Any]] = {}
    order: List[str] = []
    sym_filter = validate_stock_symbol(target_symbol) if target_symbol else None
    index_prefixes = ("spxusd_", "ukxgbp_", "frxeur_", "hkxhkd_", "ix_")

    for d in scan_dirs:
        for fp in sorted(d.rglob("*_disc_components.json")):
            fname = fp.name.lower()
            if "sg_universal_2x" in fname or "_ix_" in fname or fname.startswith(index_prefixes):
                continue
            try:
                data = json.loads(fp.read_text(encoding="utf-8"))
            except Exception:
                continue
            items = data if isinstance(data, list) else (data.get("components", []) if isinstance(data, dict) else [])
            for item in items:
                if not isinstance(item, dict) or "components" in item:
                    continue
                src_mode = str(item.get("source_mode", "")).strip().lower()
                if src_mode.startswith("ix_") or src_mode == "sg_universal_2x":
                    continue
                fam = str(item.get("family", "")).strip().upper()
                if fam not in SG_ALL_FAMILIES and fam not in SG_CLASSIC_FAMILIES:
                    continue
                if "tf" not in item or not isinstance(item.get("params"), dict):
                    continue
                try:
                    tf_val = int(item["tf"])
                except Exception:
                    continue
                if tf_val <= 0:
                    continue

                item_sym = str(item.get("symbol", "")).strip().upper()
                if item_sym in EXCLUDED_STOCK_SYMBOLS:
                    continue
                is_shared_univ = item_sym in ("", "ALL", "UNIVERSAL", "*")
                if not is_shared_univ and item_sym not in STOCK_4_SYMBOLS:
                    continue
                if sym_filter and not is_shared_univ and item_sym != sym_filter:
                    continue
                if not _is_universal_stage1_component(item):
                    continue

                sig_k = f"{fam}|M{tf_val}|{_param_lookup_key(item['params'])}"
                rec = dict(item)
                rec["family"] = fam
                rec["tf"] = tf_val
                rec["candidate_id"] = str(
                    rec.get("candidate_id") or rec.get("universal_id") or f"{fam}_M{tf_val}"
                ).strip()

                pst: Dict[str, List[int]] = {}
                raw_pst = rec.get("per_stock_ts")
                if isinstance(raw_pst, dict):
                    for ks, vts in raw_pst.items():
                        ks_u = str(ks).strip().upper()
                        if ks_u in STOCK_4_SYMBOLS and isinstance(vts, (list, tuple)) and vts:
                            pst[ks_u] = [int(x) for x in vts]
                raw_dts = rec.get("disc_ts")
                if item_sym in STOCK_4_SYMBOLS and isinstance(raw_dts, (list, tuple)) and raw_dts:
                    pst[item_sym] = [int(x) for x in raw_dts]
                if pst:
                    rec["per_stock_ts"] = pst
                if sym_filter and sym_filter in pst:
                    rec["disc_ts"] = list(pst[sym_filter])
                elif not rec.get("disc_ts") and pst:
                    for s_ord in STOCK_4_SYMBOLS:
                        if s_ord in pst:
                            rec["disc_ts"] = list(pst[s_ord])
                            break

                if sig_k not in by_sig:
                    order.append(sig_k)
                    by_sig[sig_k] = rec
                else:
                    existing = by_sig[sig_k]
                    merged_pst = dict(existing.get("per_stock_ts") or {})
                    merged_pst.update(pst)
                    if _component_rank_key(rec) > _component_rank_key(existing):
                        if not rec.get("disc_ts") and existing.get("disc_ts"):
                            rec["disc_ts"] = list(existing["disc_ts"])
                        by_sig[sig_k] = rec
                        existing = rec
                    if merged_pst:
                        existing["per_stock_ts"] = merged_pst
                        if sym_filter and sym_filter in merged_pst:
                            existing["disc_ts"] = list(merged_pst[sym_filter])
                        elif not existing.get("disc_ts"):
                            for s_ord in STOCK_4_SYMBOLS:
                                if s_ord in merged_pst:
                                    existing["disc_ts"] = list(merged_pst[s_ord])
                                    break

    out = [by_sig[k] for k in order]
    out.sort(key=_component_rank_key, reverse=True)
    return out


def build_sg_m15_component_arrays(
    m15_ctx: Dict[str, Any],
    comp_spec: Dict[str, Any],
    max_sp: float,
    tf_ctx_cache: Optional[Dict[int, Dict[str, Any]]] = None,
    ind_cache: Optional[Dict[Tuple[str, int], Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Builds M15-aligned signal/exit component arrays for `SG_*` or classic stock components."""
    tf_min = int(comp_spec["tf"])
    fam = str(comp_spec["family"]).strip().upper()
    params = dict(comp_spec["params"])
    sym = validate_stock_symbol(str(m15_ctx.get("symbol", "AAPL")))
    spec = get_stock_asset_spec(sym)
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
                "h4_ema90": m15_ctx.get("h4_ema90", np.full(n15, np.nan)),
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
            "h4_ema90": htf_al["h4_ema90"].to_numpy(np.float64),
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
        ind = precompute_stock_indicators(fam, ctx_k)
        if ind_cache is not None:
            ind_cache[(fam, tf_min)] = ind

    es_k, el_k, exs_k, _ = compute_stock_raw_entries(fam, ind, params, max_sp)
    el_use, ex_use, stale, ratchet, trail_m, be_trig = _exit_flags_from_mode(
        str(params.get("exit_mode", "ind_exit")), el_k, exs_k, int(ctx_k["n"])
    )
    atr_safe_p = np.nan_to_num(ind["atr14_pips"], nan=50.0)
    sl_k = np.clip(atr_safe_p * float(params["sl_m"]), 7.0, max_sl_p)
    tp_k = np.clip(atr_safe_p * float(params["tp_m"]), 10.5, max_sl_p * 3.2)
    atr_px_k = np.nan_to_num(ind["atr14"], nan=50.0 * ps)

    es15 = np.zeros(n15, dtype=np.int8)
    el15 = np.zeros(n15, dtype=np.uint8)
    exs15 = np.zeros(n15, dtype=np.uint8)
    sl15 = np.full(n15, 50.0, dtype=np.float64)
    tp15 = np.full(n15, 100.0, dtype=np.float64)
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
    ff = int(params.get("fri_flat", 0))
    return {
        "es": es15, "el": el15, "exs": exs15,
        "sl": sl15, "tp": tp15, "atr": atr15,
        "mh": int(max(5, int(params["max_hold"])) * scale),
        "stale": int(stale * scale),
        "ratchet": int(ratchet),
        "roll_flat": 0 if ff == 1 else int(params.get("roll_flat", -1)),
        "trail": float(trail_m),
        "be_trig": float(be_trig),
        "adv_cut": float(params.get("adv_cut", 0.0)),
        "prog_lock": int(params.get("prog_lock", 0)),
    }


def compute_sg_composite_m15_signals(
    m15_ctx: Dict[str, Any],
    comp_specs: List[Dict[str, Any]],
    max_sp: float,
    precomp_list: Optional[List[Dict[str, Any]]] = None,
    comp_meta: Optional[Dict[str, Any]] = None,
    enable_trail: Optional[bool] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Combines orthogonal M15-aligned stock components via `_merge_composite_m15_kernel_v2`."""
    if precomp_list is None:
        tf_cache: Dict[int, Dict[str, Any]] = {}
        ind_cache: Dict[Tuple[str, int], Dict[str, Any]] = {}
        precomp_list = [
            build_sg_m15_component_arrays(m15_ctx, sp, max_sp, tf_cache, ind_cache)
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

    meta = dict(comp_meta or {})
    if "fri_flat" in meta and meta["fri_flat"] is not None:
        ff = int(meta["fri_flat"])
        roll_arr = (
            np.zeros(len(precomp_list), dtype=np.int8)
            if ff == 1
            else np.full(len(precomp_list), -1, dtype=np.int8)
        )
    else:
        roll_arr = np.asarray([p.get("roll_flat", -1) for p in precomp_list], dtype=np.int8)
        ff = 1 if np.any(roll_arr >= 0) else 0

    eff_trail = enable_trail if enable_trail is not None else meta.get("enable_trail")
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

    sym = validate_stock_symbol(str(m15_ctx.get("symbol", "AAPL")))
    spec = get_stock_asset_spec(sym)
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

    c_dow15 = m15_ctx["c_dow"] if "c_dow" in m15_ctx else m15_ctx["bars"].index.dayofweek.to_numpy(np.int8)
    fri_close, week_end = compute_stock_week_end(m15_ctx["cm"], c_dow15, m15_ctx["c_hr"], fri_flat=ff)
    if ff == 1 and np.any(fri_close == 1):
        es_mat = es_mat.copy()
        es_mat[:, fri_close == 1] = 0
    return _merge_composite_m15_kernel_v2(
        es_mat, el_mat, exs_mat, sl_mat, tp_mat, atr_mat,
        mh_arr, stale_arr, ratch_arr, roll_arr,
        trail_arr, be_trig_arr, adv_cut_arr, prog_lock_arr,
        fri_close, week_end, m15_ctx["c_hr"], c_dow15,
        bo15, bh15, bl15, bc15, ao15, ah15, al15, ac15,
        ps, float(comm_p), float(base_slip),
        int(meta.get("loss_cd", 0)),
        float(meta.get("adv_cut", 0.0)),
        int(meta.get("prog_lock", 0)),
        int(meta.get("fri_cut", 0)),
    )


def run_stock_universal_2x_search(
    m15_by_sym: Dict[str, List[Dict[str, Any]]],
    comp_pool: List[Dict[str, Any]],
    *,
    max_composites: int = 16,
    overlap_pct: float = 25.0,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], int]:
    """
    Evaluates strictly `2X` (`len(components) == 2`) M15-aligned universal equity
    composites over orthogonal plateau-verified Stage 1 components across ALL 4 stocks
    (`AAPL, MSFT, NVDA, TSLA`) simultaneously, sweeping `fri_flat in (0, 1)` x
    `enable_trail in (True, False)` and enforcing Layer 1 + Layer 2 gates.
    """
    if set(m15_by_sym.keys()) != set(STOCK_4_SYMBOLS):
        raise ValueError(
            f"sg_universal_2x requires all 4 stocks {STOCK_4_SYMBOLS} Discovery caches; got {tuple(m15_by_sym.keys())}"
        )

    valid_pool = [
        c for c in comp_pool
        if isinstance(c, dict)
        and "components" not in c
        and str(c.get("family", "")).strip().upper() in (set(SG_ALL_FAMILIES) | set(SG_CLASSIC_FAMILIES))
        and isinstance(c.get("params"), dict)
        and "tf" in c
    ]
    if len(valid_pool) < 2:
        return [], [], 0

    selected_comps: List[Dict[str, Any]] = []
    seen_sel_keys: set[str] = set()
    fam_counts: Dict[str, int] = {}
    for per_fam_cap in (4, 0):
        for c in valid_pool:
            fam_u = str(c["family"]).strip().upper()
            sig_k = f"{fam_u}|M{int(c['tf'])}|{_param_lookup_key(c['params'])}"
            if sig_k in seen_sel_keys:
                continue
            if per_fam_cap > 0 and fam_counts.get(fam_u, 0) >= per_fam_cap:
                continue
            if any(_component_overlap_pct(c, sel) >= float(overlap_pct) for sel in selected_comps):
                continue
            seen_sel_keys.add(sig_k)
            selected_comps.append(c)
            fam_counts[fam_u] = fam_counts.get(fam_u, 0) + 1
            if len(selected_comps) >= 18:
                break
        if len(selected_comps) >= 18:
            break

    if len(selected_comps) < 2:
        return [], [], 0

    syms = list(STOCK_4_SYMBOLS)
    comp_arrays_by_sym: Dict[str, List[List[Dict[str, Any]]]] = {}
    for sym in syms:
        max_sp = float(get_stock_asset_spec(sym)["max_spread"])
        segs = m15_by_sym[sym]
        tf_caches: List[Dict[int, Dict[str, Any]]] = [{} for _ in segs]
        ind_caches: List[Dict[Tuple[str, int], Dict[str, Any]]] = [{} for _ in segs]
        comp_arrays_by_sym[sym] = [
            [
                build_sg_m15_component_arrays(seg_ctx, comp, max_sp, tf_caches[si], ind_caches[si])
                for si, seg_ctx in enumerate(segs)
            ]
            for comp in selected_comps
        ]
        tf_caches.clear()
        ind_caches.clear()
        gc.collect()

    n_c = len(selected_comps)
    survivors: List[Dict[str, Any]] = []
    diag_pool: List[Dict[str, Any]] = []
    tested = 0

    for i in range(n_c):
        for j in range(i + 1, n_c):
            if _component_overlap_pct(selected_comps[i], selected_comps[j]) >= float(overlap_pct):
                continue
            sub_specs = [selected_comps[i], selected_comps[j]]
            comp_min_pl_pct = min(
                float(selected_comps[i].get("plateau_pass_pct", 100.0) or 100.0),
                float(selected_comps[j].get("plateau_pass_pct", 100.0) or 100.0),
            )
            comp_min_pl_pf = min(
                float(selected_comps[i].get("plateau_median_pf", 1.06) or 1.06),
                float(selected_comps[j].get("plateau_median_pf", 1.06) or 1.06),
            )
            for ff in (0, 1):
                for tr_flag in (True, False):
                    tested += 1
                    comp_meta = {"enable_trail": bool(tr_flag), "fri_flat": int(ff)}
                    per_stock_evals: Dict[str, Dict[str, Any]] = {}
                    for sym in syms:
                        spec = get_stock_asset_spec(sym)
                        max_sp = float(spec["max_spread"])
                        segs = m15_by_sym[sym]
                        seg_sigs = [
                            compute_sg_composite_m15_signals(
                                segs[si],
                                sub_specs,
                                max_sp,
                                precomp_list=[comp_arrays_by_sym[sym][i][si], comp_arrays_by_sym[sym][j][si]],
                                comp_meta=comp_meta,
                                enable_trail=tr_flag,
                            )
                            for si in range(len(segs))
                        ]
                        per_stock_evals[sym] = evaluate_stock_candidate(
                            segs,
                            seg_sigs,
                            max_spread=max_sp,
                            fri_flat=int(ff),
                            target_risk_usd=float(spec["target_risk_usd"]),
                            min_lot=float(spec["min_lot"]),
                            max_lot=float(spec["max_lot"]),
                        )

                    pooled = aggregate_4stock_discovery(per_stock_evals)
                    l1_ok, l1_r = check_pooled_viability_gate(pooled)
                    l2_ok, l2_m = check_cross_stock_consensus(per_stock_evals)
                    tr_tag = "TR" if tr_flag else "NT"
                    ff_tag = "FF" if ff == 1 else "NF"
                    fam_code = f"SG_COMP_{tr_tag}"
                    univ_cid = (
                        f"UNIV_SG2X_{tr_tag}_{ff_tag}_"
                        f"{selected_comps[i]['family']}M{selected_comps[i]['tf']}_"
                        f"{selected_comps[j]['family']}M{selected_comps[j]['tf']}_{i:02d}{j:02d}"
                    )[:64]

                    comp_entries = [
                        {
                            "candidate_id": str(
                                selected_comps[k].get("candidate_id")
                                or selected_comps[k].get("universal_id")
                                or f"{selected_comps[k]['family']}_M{int(selected_comps[k]['tf'])}"
                            ),
                            "family": str(selected_comps[k]["family"]).upper(),
                            "tf": int(selected_comps[k]["tf"]),
                            "params": dict(selected_comps[k]["params"]),
                        }
                        for k in (i, j)
                    ]
                    assert len(comp_entries) == 2

                    passed_2x = bool(l1_ok and l2_ok)
                    diag_score = round(
                        max(pooled["pooled_calmar"], 0.0)
                        * max(pooled["pooled_ann_return_pct"], 0.1)
                        * (l2_m["cross_stock_pass_count"] / 4.0),
                        3,
                    )
                    rec: Dict[str, Any] = {
                        "universal_id": univ_cid,
                        "family": fam_code,
                        "family_name": SG_FAMILY_NAMES.get(fam_code, fam_code),
                        "tf": 15,
                        "enable_trail": bool(tr_flag),
                        "fri_flat": int(ff),
                        "comp_meta": comp_meta,
                        "components": comp_entries,
                        "per_stock": {
                            s: {k: v for k, v in ev.items() if k not in ("trade_ts", "_ret_pairs")}
                            for s, ev in per_stock_evals.items()
                        },
                        "per_stock_ts": {s: list(ev["trade_ts"]) for s, ev in per_stock_evals.items()},
                        "pooled_pf": pooled["pooled_pf"],
                        "pooled_calmar": pooled["pooled_calmar"],
                        "pooled_ann_return_pct": pooled["pooled_ann_return_pct"],
                        "pooled_trades": pooled["pooled_trades"],
                        "stress_both_pos": pooled["stress_both_pos"],
                        "cross_stock_pass_count": l2_m["cross_stock_pass_count"],
                        "min_ticker_disc_pf": l2_m["min_ticker_disc_pf"],
                        "pass_symbols": l2_m["pass_symbols"],
                        "fail_symbols": l2_m["fail_symbols"],
                        "ticker_pfs": l2_m["ticker_pfs"],
                        "comp_plateau_min_pct": comp_min_pl_pct,
                        "comp_plateau_min_pf": comp_min_pl_pf,
                        "plateau_pass_pct": 100.0 if passed_2x else 0.0,
                        "plateau_median_pf": pooled["pooled_pf"],
                        "passed_3layer": passed_2x,
                        "fail_reasons": l1_r + list(l2_m.get("fail_reasons", [])),
                        "disc_score": diag_score if passed_2x else 0.0,
                        "diag_score": diag_score,
                    }
                    diag_pool.append(rec)
                    if passed_2x:
                        survivors.append(rec)

    survivors.sort(key=lambda x: (x["cross_stock_pass_count"], x["disc_score"], x["pooled_pf"]), reverse=True)
    return survivors[: max(max_composites * 4, 64)], diag_pool, tested


# ==============================================================================
# 6. Standalone & Composite Renderers (`WARMUP_PREV_WEEKS = 12`) + Gate-0
# ==============================================================================
def render_stock_standalone_strategy(cand: Dict[str, Any]) -> str:
    """
    Renders a standalone `Strategy` subclass (`StockGeneralizedStrategy`) with
    `WARMUP_PREV_WEEKS = 12` (critical for H4 EMA90 convergence across US 6.5h/day
    equity weeks) and strict `fri_flat` weekend flattening.
    """
    sym = validate_stock_symbol(str(cand["symbol"]))
    spec = get_stock_asset_spec(sym)
    family = str(cand["family"]).strip().upper()
    tf_min = int(cand["tf"])
    params = dict(cand["params"])
    fam_name = SG_FAMILY_NAMES.get(family, family)
    max_sp = float(cand.get("max_spread", spec["max_spread"]))
    t_risk = float(spec["target_risk_usd"])
    min_lot = float(spec["min_lot"])
    max_lot = float(spec["max_lot"])
    sp_floor = float(spec["spread_floor_pips"])
    fri_flat = int(params.get("fri_flat", cand.get("fri_flat", 0)))
    cid = str(cand.get("candidate_id", f"{sym}_{family}_M{tf_min}"))

    return f'''#!/usr/bin/env python3
"""Universal Stock Generalized Strategy: {family} {fam_name} ({sym} M{tf_min}, fri_flat={fri_flat})"""
from __future__ import annotations
from typing import Any, Dict, Optional, Tuple
import numpy as np
import pandas as pd
from tick_engine.core.causal_bars import align_htf_to_ltf, build_causal_time_bars, get_session_hours, resample_causal_bars
from tick_engine.core.config import PIP_SIZES, PIP_VALUES_USD
from ta_edge_sop.ta_core import adx, atr, ema, er
from ta_edge_sop.four_frontiers.stock_generalized_miner import (
    compute_stock_signals,
    compute_stock_week_end,
    precompute_stock_indicators,
    register_stock_generalized_specs,
)

register_stock_generalized_specs()

WARMUP_PREV_WEEKS = {int(WARMUP_PREV_WEEKS)}
FAMILY = {family!r}
PARAMS: Dict[str, Any] = {params!r}
FRI_FLAT = {fri_flat}


class StockGeneralizedStrategy:
    name = "{cid}"
    tf_min = {tf_min}
    max_spread = {max_sp}
    spread_floor_pips = {sp_floor}
    sizing_mode = "atr_norm"
    target_risk_usd = {t_risk}
    min_lot = {min_lot}
    max_lot = {max_lot}
    warmup_prev_weeks = WARMUP_PREV_WEEKS
    fri_flat = FRI_FLAT

    def __init__(self, symbol: str = "{sym}", asset: Optional[str] = None, pip_size: Optional[float] = None, **kwargs):
        register_stock_generalized_specs()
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
        fri_close, week_end = compute_stock_week_end(bms, c_dow, c_hr, fri_flat=self.fri_flat)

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
            "atr_rel": atr_rel, "er20": er(c, 20), "h4_adx14": h4_adx14, "h4_ema90": h4_e90,
            "h4_bull": np.isfinite(h4_e50) & (h4_e20 > h4_e50),
            "h4_bear": np.isfinite(h4_e50) & (h4_e20 < h4_e50),
            "h4_not_strong_bear": np.isfinite(h4_slope) & (h4_slope >= -0.7),
            "h4_not_strong_bull": np.isfinite(h4_slope) & (h4_slope <= 0.7),
            "d1_bull": np.isfinite(h4_e90) & (h4_e20 > h4_e90),
            "d1_bear": np.isfinite(h4_e90) & (h4_e20 < h4_e90),
            "d1_not_runaway_bear": np.isfinite(d1_slope) & (d1_slope >= -1.1),
            "d1_not_runaway_bull": np.isfinite(d1_slope) & (d1_slope <= 1.1),
        }}
        ind = precompute_stock_indicators(FAMILY, ctx)
        bar_sigs, bar_sl, bar_tp, _ = compute_stock_signals(FAMILY, ind, PARAMS, self.max_spread)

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


Strategy = StockGeneralizedStrategy
'''


def render_stock_composite_strategy(cand: Dict[str, Any]) -> str:
    """Renders standalone M15 composite `Strategy` with `WARMUP_PREV_WEEKS = 12`."""
    sym = validate_stock_symbol(str(cand["symbol"]))
    spec = get_stock_asset_spec(sym)
    cid = str(cand["candidate_id"])
    specs = [
        {"family": str(c["family"]).upper(), "tf": int(c["tf"]), "params": dict(c["params"])}
        for c in cand["components"]
    ]
    comp_meta = dict(cand.get("comp_meta", {}))
    if "enable_trail" in cand and cand["enable_trail"] is not None and "enable_trail" not in comp_meta:
        comp_meta["enable_trail"] = bool(cand["enable_trail"])
    if "fri_flat" in cand and cand["fri_flat"] is not None and "fri_flat" not in comp_meta:
        comp_meta["fri_flat"] = int(cand["fri_flat"])
    if "fri_flat" not in comp_meta:
        comp_meta["fri_flat"] = 1 if any(int((c.get("params") or {}).get("fri_flat", 0)) == 1 for c in specs) else 0
    fri_flat = int(comp_meta.get("fri_flat", 0))

    max_sp = float(cand.get("max_spread", spec["max_spread"]))
    t_risk = float(spec["target_risk_usd"])
    min_lot = float(spec["min_lot"])
    max_lot = float(spec["max_lot"])
    sp_floor = float(spec["spread_floor_pips"])

    return f'''#!/usr/bin/env python3
"""Universal Stock Generalized M15 Composite Strategy: {cid} ({sym})"""
from __future__ import annotations
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from tick_engine.core.causal_bars import align_htf_to_ltf, build_causal_time_bars, get_session_hours, resample_causal_bars
from tick_engine.core.config import PIP_SIZES, PIP_VALUES_USD
from ta_edge_sop.ta_core import adx, atr, ema, er
from ta_edge_sop.four_frontiers.stock_generalized_miner import (
    compute_sg_composite_m15_signals,
    compute_stock_week_end,
    register_stock_generalized_specs,
)

register_stock_generalized_specs()

WARMUP_PREV_WEEKS = {int(WARMUP_PREV_WEEKS)}
COMPONENTS: List[Dict[str, Any]] = {specs!r}
COMP_META: Dict[str, Any] = {comp_meta!r}
FRI_FLAT = {fri_flat}


class StockGeneralizedCompositeStrategy:
    name = "{cid}"
    tf_min = 15
    max_spread = {max_sp}
    spread_floor_pips = {sp_floor}
    sizing_mode = "atr_norm"
    target_risk_usd = {t_risk}
    min_lot = {min_lot}
    max_lot = {max_lot}
    warmup_prev_weeks = WARMUP_PREV_WEEKS
    fri_flat = FRI_FLAT

    def __init__(self, symbol: str = "{sym}", asset: Optional[str] = None, pip_size: Optional[float] = None, **kwargs):
        register_stock_generalized_specs()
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
        fri_close, week_end = compute_stock_week_end(bms, c_dow, c_hr, fri_flat=self.fri_flat)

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
            "atr_rel": atr_rel, "er20": er(c, 20), "h4_adx14": h4_adx14, "h4_ema90": h4_e90,
            "h4_bull": np.isfinite(h4_e50) & (h4_e20 > h4_e50),
            "h4_bear": np.isfinite(h4_e50) & (h4_e20 < h4_e50),
            "h4_not_strong_bear": np.isfinite(h4_slope) & (h4_slope >= -0.7),
            "h4_not_strong_bull": np.isfinite(h4_slope) & (h4_slope <= 0.7),
            "d1_bull": np.isfinite(h4_e90) & (h4_e20 > h4_e90),
            "d1_bear": np.isfinite(h4_e90) & (h4_e20 < h4_e90),
            "d1_not_runaway_bear": np.isfinite(d1_slope) & (d1_slope >= -1.1),
            "d1_not_runaway_bull": np.isfinite(d1_slope) & (d1_slope <= 1.1),
        }}
        eff_meta = dict(COMP_META)
        eff_meta["fri_flat"] = int(self.fri_flat)
        bar_sigs, bar_sl, bar_tp = compute_sg_composite_m15_signals(
            m15_ctx, COMPONENTS, self.max_spread, comp_meta=eff_meta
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


Strategy = StockGeneralizedCompositeStrategy
'''


def render_stock_universal_2x_strategy(cand: Dict[str, Any]) -> str:
    """
    Renders a Wave 2 `sg_universal_2x` standalone M15 `2X` composite `Strategy`
    enforcing strict `len(components) == 2`, `WARMUP_PREV_WEEKS = 12`, and `fri_flat`.
    """
    comps = list(cand.get("components") or [])
    if len(comps) != 2:
        raise ValueError(f"sg_universal_2x strictly requires exactly 2 components (2X), got {len(comps)}")
    return render_stock_composite_strategy(cand)


def _build_us_equity_gate0_ticks(symbol: str, n_weeks: int = 12, mode: str = "mixed", seed: int = 7) -> np.ndarray:
    spec = get_stock_asset_spec(symbol)
    ps = float(spec["pip_size"])
    rng = np.random.default_rng(seed)
    start_mon = pd.Timestamp("2025-01-06T13:30:00Z")
    ts_list: List[int] = []
    px_list: List[float] = []
    base_px = 150.0
    price = base_px
    step = 0
    for wk in range(n_weeks):
        mon = start_mon + pd.Timedelta(days=7 * wk)
        for dow in range(5):
            day_start = mon + pd.Timedelta(days=dow)
            if mode == "mixed" and (dow > 0 or wk > 0):
                gap_dir = 1.0 if ((wk + dow) % 2 == 0) else -1.0
                price = max(25.0, price + gap_dir * base_px * 0.012)
            elif mode == "downtrend":
                price = max(20.0, price - base_px * 0.004)
            for k in range(88):
                t = day_start + pd.Timedelta(minutes=5 * k)
                ts_ms = int(t.timestamp() * 1000)
                if mode == "mixed":
                    phase = (wk * 5 + dow) % 6
                    drift = (0.0018 if phase < 2 else (-0.0019 if phase < 4 else 0.0005 * np.sin(0.35 * k))) * base_px
                    wave = 0.0030 * base_px * np.sin(0.28 * step) + float(rng.normal(0.0, 0.0014 * base_px))
                    if (wk % 3 == 1) and dow in (1, 3) and 10 <= k <= 18:
                        drift -= 0.0045 * base_px
                    elif (wk % 3 == 2) and dow in (2, 4) and 10 <= k <= 18:
                        drift += 0.0045 * base_px
                else:
                    drift = -0.0012 * base_px
                    wave = 0.0015 * base_px * np.sin(0.20 * step)
                price = max(15.0, price + drift * 0.12 + wave * 0.15)
                ts_list.append(ts_ms)
                px_list.append(price)
                step += 1
    ticks = np.zeros(len(ts_list), dtype=TICK_DTYPE)
    mid = np.asarray(px_list, dtype=np.float64)
    half_sp = (float(spec["spread_floor_pips"]) * ps) * 0.5
    ticks["timestamp"] = np.asarray(ts_list, dtype=np.int64)
    ticks["bid"] = mid - half_sp
    ticks["ask"] = mid + half_sp
    return ticks


def verify_stock_strategy(code_str: str, symbol: str) -> Dict[str, Any]:
    """AST-parses and runs Gate-0 prefix-truncation verification (`violations == 0`)."""
    sym = validate_stock_symbol(symbol)
    ast.parse(code_str)
    res = verify_rendered_multiasset_strategy(code_str, sym)
    if not res.get("ok") or int(res.get("violations", 1)) != 0:
        return res
    if int(res.get("tested_signals", 0)) > 0:
        return res

    # Fallback US-session gapped/trend stream so gap/bear families also verify real emitted signals
    spec = get_stock_asset_spec(sym)
    ps = float(spec["pip_size"])
    ns: Dict[str, Any] = {"__name__": f"sg_gate0_{sym}", "__file__": str(ROOT_DIR / "v5.1" / f"sg_gate0_{sym}.py")}
    exec(compile(code_str, "<sg_gate0>", "exec"), ns)
    inst = ns["Strategy"](symbol=sym, asset=sym, pip_size=ps)

    emitted = int(res.get("emitted_signals", 0))
    tested = 0
    violations = 0
    for mode_s, seed_i in (("mixed", 7), ("downtrend", 19)):
        ticks = _build_us_equity_gate0_ticks(sym, n_weeks=12, mode=mode_s, seed=seed_i)
        sigs, sl_a, tp_a = inst.generate_signals(ticks)
        nz = np.where(sigs != 0)[0]
        if len(nz) == 0:
            continue
        emitted = max(emitted, int(len(nz)))
        for idx in nz[:3]:
            tested += 1
            tr_sigs, tr_sl, tr_tp = inst.generate_signals(ticks[: idx + 1].copy())
            if int(tr_sigs[idx]) != int(sigs[idx]):
                violations += 1
            if not np.isclose(float(tr_sl[idx]), float(sl_a[idx]), atol=1e-6, rtol=1e-6):
                violations += 1
            if not np.isclose(float(tr_tp[idx]), float(tp_a[idx]), atol=1e-6, rtol=1e-6):
                violations += 1
        if tested > 0:
            break

    return {
        "ok": bool(violations == 0),
        "emitted_signals": int(emitted),
        "tested_signals": int(tested),
        "violations": int(violations),
    }


# ==============================================================================
# 7. Existing Strategy Cross-Transfer Audit (`sg_audit_existing`) & Overlap
# ==============================================================================
def classify_cross_transfer_tier(cross_stock_pass_count: int) -> str:
    """
    Classifies a strategy by Discovery cross-stock positive consistency:
      - `>= 3/4` tickers positive in BOTH Discovery eras -> `"UNIVERSAL"`
      - `2/4` -> `"PARTIAL_TRANSFER"`
      - `<= 1/4` -> `"TICKER_SPECIFIC"`
    """
    cnt = int(cross_stock_pass_count)
    if cnt >= 3:
        return "UNIVERSAL"
    if cnt == 2:
        return "PARTIAL_TRANSFER"
    return "TICKER_SPECIFIC"


def _bars_to_synthetic_ticks(bars: pd.DataFrame, ps: float, sp_floor: float = 1.0) -> np.ndarray:
    """Converts causal M15 OHLC bars into a strictly causal 4-tick-per-bar `TICK_DTYPE` array."""
    if bars is None or bars.empty:
        return np.empty(0, dtype=TICK_DTYPE)
    n = len(bars)
    o = bars["open"].to_numpy(np.float64)
    h = bars["high"].to_numpy(np.float64)
    l = bars["low"].to_numpy(np.float64)
    c = bars["close"].to_numpy(np.float64)
    sp = np.maximum(bars["spread_pips"].to_numpy(np.float64) if "spread_pips" in bars else np.full(n, sp_floor), sp_floor)
    bms = bars["close_time_ms"].to_numpy(np.int64) if "close_time_ms" in bars else bars.index.as_unit("ms").asi8.astype(np.int64)
    open_ms = bms - 15 * 60_000

    up_bar = c >= o
    p0 = o
    p1 = np.where(up_bar, l, h)
    p2 = np.where(up_bar, h, l)
    p3 = c

    ts = np.empty(4 * n, dtype=np.int64)
    px = np.empty(4 * n, dtype=np.float64)
    half_sp = np.repeat(0.5 * sp * ps, 4)

    ts[0::4] = open_ms + 1_000
    ts[1::4] = open_ms + 300_000
    ts[2::4] = open_ms + 600_000
    ts[3::4] = np.maximum(open_ms + 1_000, bms - 1_000)
    px[0::4] = p0
    px[1::4] = p1
    px[2::4] = p2
    px[3::4] = p3

    ticks = np.empty(4 * n, dtype=TICK_DTYPE)
    ticks["timestamp"] = ts
    ticks["bid"] = px - half_sp
    ticks["ask"] = px + half_sp
    return ticks


def _eval_raw_strategy_on_segments(
    strat_cls: Any,
    sym: str,
    m15_segs: List[Dict[str, Any]],
    max_sp: float,
) -> Dict[str, Any]:
    """Fallback evaluator calling `Strategy(symbol=sym).generate_signals(ticks)` on Discovery segments."""
    spec = get_stock_asset_spec(sym)
    ps = float(spec["pip_size"])
    pip_val = float(spec["pip_val_usd"])
    comm_p, base_slip, _ = get_asset_friction(sym)
    t_risk = float(getattr(strat_cls, "target_risk_usd", spec["target_risk_usd"]))
    min_l = float(getattr(strat_cls, "min_lot", spec["min_lot"]))
    max_l = float(getattr(strat_cls, "max_lot", spec["max_lot"]))

    inst = strat_cls(symbol=sym, asset=sym, pip_size=ps)
    if hasattr(inst, "max_spread"):
        inst.max_spread = float(max_sp)

    p_era = {0: [], 1: []}
    sl_era = {0: [], 1: []}
    yrs_era = {0: 0.0, 1: 0.0}
    trade_ts: List[int] = []

    for ctx in m15_segs:
        eid = int(ctx.get("era_id", 0))
        yrs_era[eid] += float(ctx.get("years", 0.5))
        ticks = _bars_to_synthetic_ticks(ctx["bars"], ps=ps, sp_floor=float(spec["spread_floor_pips"]))
        if len(ticks) < 100:
            continue
        res = inst.generate_signals(ticks)
        if isinstance(res, tuple):
            sigs = np.asarray(res[0], dtype=np.int8)
            sl_a = np.asarray(res[1], dtype=np.float64)
            tp_a = np.asarray(res[2], dtype=np.float64)
        else:
            sigs = np.asarray(res, dtype=np.int8)
            sl_a = np.full(len(ticks), float(getattr(inst, "sl_pips", 50.0)), dtype=np.float64)
            tp_a = np.full(len(ticks), float(getattr(inst, "tp_pips", 100.0)), dtype=np.float64)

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
                entry_slippage_pips=base_slip,
                enforce_subsequent_tick=True,
            )
            if len(tr) > 0:
                p_arr = tr["pips"].astype(np.float64).tolist()
                sig_mask = (sigs == 1) | (sigs == -1)
                sl_by_ts = dict(zip(ticks["timestamp"][sig_mask].tolist(), sl_a[sig_mask].tolist()))
                sl_list = [float(sl_by_ts.get(int(st), 50.0)) for st in tr["signal_time"]]
                p_era[eid].extend(p_arr)
                sl_era[eid].extend(sl_list)
                trade_ts.extend(int(x) for x in tr["entry_time"].tolist())

    pa = np.asarray(p_era[0], dtype=np.float64)
    sla = np.asarray(sl_era[0], dtype=np.float64)
    pb = np.asarray(p_era[1], dtype=np.float64)
    slb = np.asarray(sl_era[1], dtype=np.float64)
    p_all = np.concatenate([pa, pb])
    sl_all = np.concatenate([sla, slb])

    seg_a = compute_account_metrics(pa, sym, max(yrs_era[0], 0.1), entry_sl_pips=sla, target_risk_usd=t_risk, min_lot=min_l, max_lot=max_l)
    seg_b = compute_account_metrics(pb, sym, max(yrs_era[1], 0.1), entry_sl_pips=slb, target_risk_usd=t_risk, min_lot=min_l, max_lot=max_l)
    comb = compute_account_metrics(p_all, sym, max(yrs_era[0] + yrs_era[1], 0.1), entry_sl_pips=sl_all, target_risk_usd=t_risk, min_lot=min_l, max_lot=max_l)
    return {
        "symbol": sym,
        "seg_a": seg_a,
        "seg_b": seg_b,
        "combined": comb,
        "trade_ts": sorted(trade_ts),
    }


def evaluate_existing_strategy_on_stock(
    py_path: Path,
    target_sym: str,
    disc_pq: Path,
    split_info: Dict[str, Any],
    tf_segments: Optional[Dict[int, List[Dict[str, Any]]]] = None,
    work_dir: Optional[Path] = None,
    home_sym: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Evaluates an existing `.py` strategy (standalone `FAMILY`/`PARAMS`, `COMPONENTS`
    composites including `MS_HYB`, `Plan3`, `CompositeV2`, `StockGeneralized`, or
    exotic `Strategy(symbol=sym)` raw fallback) on `target_sym` Discovery ONLY.
    """
    sym = validate_stock_symbol(target_sym)
    spec = get_stock_asset_spec(sym)
    seg_cache: Dict[int, List[Dict[str, Any]]] = tf_segments if tf_segments is not None else {}

    src = py_path.read_text(encoding="utf-8")
    ns: Dict[str, Any] = {"__name__": f"sg_audit_{py_path.stem}_{sym}", "__file__": str(py_path)}
    exec(compile(src, str(py_path), "exec"), ns)
    strat_cls = ns.get("Strategy")
    if strat_cls is None:
        raise ValueError(f"{py_path.name} missing Strategy class")

    is_home = (home_sym is not None and str(home_sym).strip().upper() == sym)
    ms = float(getattr(strat_cls, "max_spread", spec["max_spread"])) if is_home else float(spec["max_spread"])
    t_risk = float(getattr(strat_cls, "target_risk_usd", spec["target_risk_usd"]))
    min_l = float(getattr(strat_cls, "min_lot", spec["min_lot"]))
    max_l = float(getattr(strat_cls, "max_lot", spec["max_lot"]))

    if "COMPONENTS" in ns and isinstance(ns["COMPONENTS"], list):
        comps = list(ns["COMPONENTS"])
        comp_meta = dict(ns.get("COMP_META", {}))
        has_ms = any(str(c.get("family", "")).upper().startswith("MS_") for c in comps)
        has_sg = any(str(c.get("family", "")).upper().startswith("SG_") for c in comps)

        if has_ms:
            try:
                from ta_edge_sop.four_frontiers.plan2_tick_microstructure import compute_ms_composite_m15_signals

                cache_base = Path(work_dir) if work_dir is not None else disc_pq.parent
                micro_pq = cache_base / f"{sym}_disc_micro12_m15.parquet"
                micro_pq = build_discovery_m15_cache(
                    split_info, pip_size=float(spec["pip_size"]), mode="micro12", cache_pq=micro_pq, workers=1
                )
                micro_segs = load_macro_tf_segments(sym, micro_pq, split_info, 15, mode="micro12")
                enable_tr = False if ("_NT_" in py_path.stem or "enable_trail=False" in src) else None
                seg_sigs = [
                    compute_ms_composite_m15_signals(ctx, comps, ms, comp_meta=comp_meta, enable_trail=enable_tr)
                    for ctx in micro_segs
                ]
                return evaluate_stock_candidate(
                    micro_segs, seg_sigs, max_spread=ms, fri_flat=0,
                    target_risk_usd=t_risk, min_lot=min_l, max_lot=max_l,
                )
            except Exception:
                if 15 not in seg_cache:
                    seg_cache[15] = load_macro_tf_segments(sym, disc_pq, split_info, 15, mode="macro28")
                return _eval_raw_strategy_on_segments(strat_cls, sym, seg_cache[15], max_sp=ms)

        if 15 not in seg_cache:
            seg_cache[15] = load_macro_tf_segments(sym, disc_pq, split_info, 15, mode="macro28")
        m15_segs = seg_cache[15]

        if has_sg or ("compute_sg_composite_m15_signals" in src):
            ff = int(comp_meta.get("fri_flat", getattr(strat_cls, "fri_flat", 0)))
            seg_sigs = [compute_sg_composite_m15_signals(ctx, comps, ms, comp_meta=comp_meta) for ctx in m15_segs]
            return evaluate_stock_candidate(
                m15_segs, seg_sigs, max_spread=ms, fri_flat=ff,
                target_risk_usd=t_risk, min_lot=min_l, max_lot=max_l,
            )

        if "compute_multiasset_composite_m15_signals" in src:
            seg_sigs = [compute_multiasset_composite_m15_signals(ctx, comps, ms, comp_meta=comp_meta) for ctx in m15_segs]
            return evaluate_stock_candidate(
                m15_segs, seg_sigs, max_spread=ms, fri_flat=0,
                target_risk_usd=t_risk, min_lot=min_l, max_lot=max_l,
            )

        if "compute_composite_m15_signals_v2" in src:
            seg_sigs = [compute_composite_m15_signals_v2(ctx, comps, ms, comp_meta=comp_meta) for ctx in m15_segs]
            return evaluate_stock_candidate(
                m15_segs, seg_sigs, max_spread=ms, fri_flat=0,
                target_risk_usd=t_risk, min_lot=min_l, max_lot=max_l,
            )

        en_tr = ("enable_trail=True" in src)
        seg_sigs = [compute_composite_m15_signals(ctx, comps, ms, enable_trail=en_tr) for ctx in m15_segs]
        return evaluate_stock_candidate(
            m15_segs, seg_sigs, max_spread=ms, fri_flat=0,
            target_risk_usd=t_risk, min_lot=min_l, max_lot=max_l,
        )

    if "FAMILY" in ns and "PARAMS" in ns and isinstance(ns["PARAMS"], dict):
        fam = str(ns["FAMILY"]).strip().upper()
        tf_min = int(getattr(strat_cls, "tf_min", 60))
        params = dict(ns["PARAMS"])
        if tf_min not in seg_cache:
            seg_cache[tf_min] = load_macro_tf_segments(sym, disc_pq, split_info, tf_min, mode="macro28")
        segs = seg_cache[tf_min]

        seg_sigs: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        ff = int(params.get("fri_flat", getattr(strat_cls, "fri_flat", 0)))
        if fam in SG_ALL_FAMILIES:
            for ctx in segs:
                ind = precompute_stock_indicators(fam, ctx)
                s_a, sl_a, tp_a, _ = compute_stock_signals(fam, ind, params, ms)
                seg_sigs.append((s_a, sl_a, tp_a))
            return evaluate_stock_candidate(
                segs, seg_sigs, max_spread=ms, fri_flat=ff,
                target_risk_usd=t_risk, min_lot=min_l, max_lot=max_l,
            )
        if fam in PLAN3_FAMILY_NAMES:
            for ctx in segs:
                ind = precompute_multiasset_indicators(fam, ctx)
                s_a, sl_a, tp_a, _ = compute_multiasset_signals(fam, ind, params, ms)
                seg_sigs.append((s_a, sl_a, tp_a))
        else:
            for ctx in segs:
                ind = precompute_family_indicators(fam, ctx)
                s_a, sl_a, tp_a, _ = compute_family_signals(fam, ind, params, ms)
                seg_sigs.append((s_a, sl_a, tp_a))
        return evaluate_stock_candidate(
            segs, seg_sigs, max_spread=ms, fri_flat=ff,
            target_risk_usd=t_risk, min_lot=min_l, max_lot=max_l,
        )

    if 15 not in seg_cache:
        seg_cache[15] = load_macro_tf_segments(sym, disc_pq, split_info, 15, mode="macro28")
    return _eval_raw_strategy_on_segments(strat_cls, sym, seg_cache[15], max_sp=ms)


def sanitize_zero_dollar_and_usd_keys(obj: Any) -> Any:
    """
    Recursively strips `$` characters and removes/renames any `usd`/`dollar` keys
    so exported audit JSON contains ZERO `$` characters and ZERO `usd`/`dollar` keys.
    """
    if isinstance(obj, dict):
        out: Dict[str, Any] = {}
        for k, v in obj.items():
            kl = str(k).lower()
            if "usd" in kl or "dollar" in kl or "$" in kl:
                continue
            out[str(k)] = sanitize_zero_dollar_and_usd_keys(v)
        return out
    if isinstance(obj, list):
        return [sanitize_zero_dollar_and_usd_keys(x) for x in obj]
    if isinstance(obj, str):
        return obj.replace("$", "")
    return obj


def _compact_disc_summary(ev: Dict[str, Any]) -> Dict[str, Any]:
    seg_a = ev.get("seg_a") or {}
    seg_b = ev.get("seg_b") or {}
    comb = ev.get("combined") or {}
    st_a = ev.get("stress_era_a") or {}
    st_b = ev.get("stress_era_b") or {}
    return {
        "disc_era_a_net": round(float(seg_a.get("net", 0.0)), 2),
        "disc_era_a_pf": round(float(seg_a.get("pf", 0.0)), 2),
        "disc_era_a_ann_pct": round(float(seg_a.get("ann_return_pct", 0.0)), 2),
        "disc_era_a_trades": int(seg_a.get("trades", 0)),
        "disc_era_b_net": round(float(seg_b.get("net", 0.0)), 2),
        "disc_era_b_pf": round(float(seg_b.get("pf", 0.0)), 2),
        "disc_era_b_ann_pct": round(float(seg_b.get("ann_return_pct", 0.0)), 2),
        "disc_era_b_trades": int(seg_b.get("trades", 0)),
        "disc_combined_pf": round(float(comb.get("pf", 0.0)), 2),
        "disc_combined_calmar": round(float(comb.get("calmar", 0.0)), 2),
        "disc_combined_trades": int(comb.get("trades", 0)),
        "stress_both_pos": bool(float(st_a.get("net", 0.0)) > 0.0 and float(st_b.get("net", 0.0)) > 0.0),
        "positive_both_eras": bool(float(seg_a.get("net", 0.0)) > 0.0 and float(seg_b.get("net", 0.0)) > 0.0),
    }


def run_stock_cross_transfer_audit(
    strat_dir: Path,
    input_root: Path,
    out_dir: Path,
    work_dir: Optional[Path] = None,
    workers: int = 2,
) -> Dict[str, Any]:
    """
    Evaluates all existing `.py` strategies in `--strat-dir/{AAPL,MSFT,NVDA,TSLA}`
    across ALL 4 stocks strictly on Discovery (ZERO Holdout peeking) and writes
    `<out-dir>/stock_cross_transfer_audit.json` (zero `$` characters).
    """
    t0 = time.time()
    strat_root = Path(strat_dir)
    out_path_dir = Path(out_dir)
    out_path_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(work_dir) if work_dir is not None else (out_path_dir / "_cache")

    strat_entries: List[Tuple[str, Path]] = []
    for home_sym in STOCK_4_SYMBOLS:
        sdir = strat_root / home_sym
        if sdir.is_dir():
            for py_p in sorted(sdir.glob("*.py")):
                strat_entries.append((home_sym, py_p))

    split_infos: Dict[str, Dict[str, Any]] = {}
    disc_pqs: Dict[str, Path] = {}
    for sym in STOCK_4_SYMBOLS:
        sp = load_dual_era_split(sym, Path(input_root))
        ps = float(get_stock_asset_spec(sym)["pip_size"])
        pq = build_discovery_m15_cache(sp, pip_size=ps, mode="macro28", cache_pq=cache_dir / f"{sym}_disc_m15.parquet", workers=workers)
        split_infos[sym] = sp
        disc_pqs[sym] = pq
        gc.collect()

    per_strat_results: Dict[str, Dict[str, Any]] = {
        f"{home_sym}/{py_p.stem}": {
            "strategy_id": py_p.stem,
            "home_symbol": home_sym,
            "file": str(py_p.as_posix()),
            "per_ticker": {},
        }
        for home_sym, py_p in strat_entries
    }

    # Evaluate ticker-by-ticker sequentially (clearing cached segments after each ticker to cap RAM)
    for target_sym in STOCK_4_SYMBOLS:
        tf_cache: Dict[int, List[Dict[str, Any]]] = {}
        for home_sym, py_p in strat_entries:
            key = f"{home_sym}/{py_p.stem}"
            try:
                ev = evaluate_existing_strategy_on_stock(
                    py_p,
                    target_sym,
                    disc_pqs[target_sym],
                    split_infos[target_sym],
                    tf_segments=tf_cache,
                    work_dir=cache_dir,
                    home_sym=home_sym,
                )
                per_strat_results[key]["per_ticker"][target_sym] = {
                    "status": "ok",
                    **_compact_disc_summary(ev),
                }
            except Exception as exc:
                per_strat_results[key]["per_ticker"][target_sym] = {
                    "status": "error",
                    "error": f"{type(exc).__name__}: {exc}",
                    "positive_both_eras": False,
                }
        tf_cache.clear()
        del tf_cache
        gc.collect()

    strategies_out: List[Dict[str, Any]] = []
    counts = {"UNIVERSAL": 0, "PARTIAL_TRANSFER": 0, "TICKER_SPECIFIC": 0}
    for home_sym, py_p in strat_entries:
        key = f"{home_sym}/{py_p.stem}"
        rec = per_strat_results[key]
        pass_tickers = [
            s
            for s in STOCK_4_SYMBOLS
            if bool((rec["per_ticker"].get(s) or {}).get("positive_both_eras", False))
        ]
        pass_cnt = len(pass_tickers)
        tier = classify_cross_transfer_tier(pass_cnt)
        counts[tier] += 1
        rec["cross_stock_pass_count"] = int(pass_cnt)
        rec["pass_tickers"] = pass_tickers
        rec["classification"] = tier
        rec["generalization_tier"] = tier
        strategies_out.append(rec)

    payload = sanitize_zero_dollar_and_usd_keys({
        "mode": "sg_audit_existing",
        "symbols_audited": list(STOCK_4_SYMBOLS),
        "total_strategies": len(strategies_out),
        "classification_counts": counts,
        "elapsed_s": round(time.time() - t0, 1),
        "strategies": strategies_out,
    })

    audit_path = out_path_dir / "stock_cross_transfer_audit.json"
    raw_text = json.dumps(payload, indent=2)
    assert "$" not in raw_text, "Forbidden '$' found in stock_cross_transfer_audit.json!"
    tmp = audit_path.with_suffix(".json.tmp")
    tmp.write_text(raw_text, encoding="utf-8")
    tmp.replace(audit_path)
    print(
        f"[DONE SG_AUDIT_EXISTING] total={len(strategies_out)} | "
        f"UNIVERSAL={counts['UNIVERSAL']} PARTIAL={counts['PARTIAL_TRANSFER']} "
        f"SPECIFIC={counts['TICKER_SPECIFIC']} | saved={audit_path}",
        flush=True,
    )
    return payload


def load_existing_stock_strat_disc_ts(
    symbol: str,
    strat_dir: Optional[Path],
    disc_pq: Path,
    split_info: Dict[str, Any],
    tf_segments: Optional[Dict[int, List[Dict[str, Any]]]] = None,
    work_dir: Optional[Path] = None,
) -> List[Tuple[str, List[int]]]:
    """Loads existing `.py` strategies in `<strat_dir>/<SYM>/` and extracts Discovery `disc_ts`."""
    sym = validate_stock_symbol(symbol)
    if strat_dir is None:
        return []
    sym_dir = Path(strat_dir) / sym
    if not sym_dir.is_dir():
        return []

    seg_cache: Dict[int, List[Dict[str, Any]]] = tf_segments if tf_segments is not None else {}
    out: List[Tuple[str, List[int]]] = []
    for py_path in sorted(sym_dir.glob("*.py")):
        try:
            ev = evaluate_existing_strategy_on_stock(
                py_path,
                sym,
                disc_pq,
                split_info,
                tf_segments=seg_cache,
                work_dir=work_dir,
                home_sym=sym,
            )
            if ev.get("trade_ts"):
                out.append((py_path.stem, list(ev["trade_ts"])))
        except Exception as exc:
            print(f"  [EXISTING OVERLAP SKIP {sym}] {py_path.name}: {exc}", flush=True)
    return out


# ==============================================================================
# 8. Finalist Selection, Untouched Holdout Certification & CLI Entrypoint
# ==============================================================================
def _normalize_overlap_pct(max_overlap: float) -> float:
    val = float(max_overlap)
    if val <= 0.0:
        return 0.0
    return val * 100.0 if val <= 1.0 else val


def select_stock_finalists(
    sym: str,
    pool: List[Dict[str, Any]],
    *,
    mode: str = "sg_universal_1_5",
    is_composite: bool = False,
    n_finalists: int = 8,
    max_overlap: float = 0.35,
    existing_disc_ts: Optional[Sequence[Tuple[str, List[int]]]] = None,
) -> List[Dict[str, Any]]:
    """
    Selects up to `n_finalists` Gate-0 verified (`violations == 0`), orthogonal
    finalists for `sym` screened against `<strat_dir>/<SYM>/` and peer finalists
    (`< max_overlap`, default `35%`).
    """
    sym_u = validate_stock_symbol(sym)
    if not pool or n_finalists <= 0:
        return []

    spec = get_stock_asset_spec(sym_u)
    ov_pct = _normalize_overlap_pct(max_overlap)
    ex_list = list(existing_disc_ts or [])

    ordered = sorted(
        pool,
        key=lambda x: (
            int(x.get("cross_stock_pass_count", 0)),
            float(x.get("plateau_median_pf", 0.0)),
            float(x.get("disc_score", 0.0)),
            float(x.get("pooled_pf", 0.0)),
        ),
        reverse=True,
    )

    finalists: List[Dict[str, Any]] = []
    per_fam: Dict[str, int] = {}
    picked: set[str] = set()
    rejected: set[str] = set()
    fam_caps = (0,) if is_composite else (2, 0)
    mode_tag = "_FF" if str(mode).strip().lower() == "sg_universal_fri_flat" else ""

    for fam_cap in fam_caps:
        if len(finalists) >= n_finalists:
            break
        for cand in ordered:
            univ_id = str(cand.get("universal_id", cand.get("candidate_id", "")))
            if univ_id in picked or univ_id in rejected:
                continue
            fam = str(cand["family"]).upper()
            if fam_cap > 0 and per_fam.get(fam, 0) >= fam_cap:
                continue

            sym_ts = (cand.get("per_stock_ts") or {}).get(sym_u)
            if sym_ts is None:
                sym_ts = cand.get("disc_ts", [])
            sym_ts = list(sym_ts or [])
            if not sym_ts:
                rejected.add(univ_id)
                continue

            if any(_sym_overlap_pct(sym_ts, ex_ts) >= ov_pct for _, ex_ts in ex_list):
                rejected.add(univ_id)
                continue
            if any(_sym_overlap_pct(sym_ts, sel.get("disc_ts", [])) >= ov_pct for sel in finalists):
                rejected.add(univ_id)
                continue

            if is_composite:
                cid_raw = f"{sym_u}_{univ_id.replace('UNIV_', '')}"
            else:
                gi_val = int(cand.get("grid_idx", 0))
                cid_raw = f"{sym_u}_{fam}{mode_tag}_M{int(cand['tf'])}_{gi_val:04d}"
            cid = cid_raw[:64]

            sym_ev = (cand.get("per_stock") or {}).get(sym_u) or {}
            sym_cand: Dict[str, Any] = {
                "candidate_id": cid,
                "universal_id": univ_id,
                "symbol": sym_u,
                "family": fam,
                "family_name": cand.get("family_name", SG_FAMILY_NAMES.get(fam, fam)),
                "tf": int(cand["tf"]),
                "fri_flat": int(cand.get("fri_flat", 0)),
                "warmup_prev_weeks": WARMUP_PREV_WEEKS,
                "max_spread": float(spec["max_spread"]),
                "sizing_mode": "atr_norm",
                "target_risk_usd": float(spec["target_risk_usd"]),
                "min_lot": float(spec["min_lot"]),
                "max_lot": float(spec["max_lot"]),
                "disc_tier": sym_ev.get("tier", "UNIVERSAL_DISC"),
                "disc_score": float(cand.get("disc_score", 0.0)),
                "diag_score": float(sym_ev.get("diag_score", cand.get("disc_score", 0.0))),
                "disc_era_a": sym_ev.get("seg_a", {}),
                "disc_era_b": sym_ev.get("seg_b", {}),
                "disc_combined": sym_ev.get("combined", {}),
                "disc_viability": sym_ev.get("viability", {}),
                "pooled_pf": float(cand.get("pooled_pf", 0.0)),
                "pooled_calmar": float(cand.get("pooled_calmar", 0.0)),
                "cross_stock_pass_count": int(cand.get("cross_stock_pass_count", 0)),
                "min_ticker_disc_pf": float(cand.get("min_ticker_disc_pf", 0.0)),
                "plateau_pass_pct": float(cand.get("plateau_pass_pct", 0.0)),
                "plateau_median_pf": float(cand.get("plateau_median_pf", 0.0)),
                "disc_ts": sym_ts,
            }
            if is_composite:
                sym_cand["components"] = list(cand["components"])
                sym_cand["comp_meta"] = dict(cand.get("comp_meta", {}))
                sym_cand["enable_trail"] = bool(cand.get("enable_trail", False))
                code_str = (
                    render_stock_universal_2x_strategy(sym_cand)
                    if str(mode).strip().lower() == "sg_universal_2x"
                    else render_stock_composite_strategy(sym_cand)
                )
            else:
                sym_cand["params"] = dict(cand["params"])
                code_str = render_stock_standalone_strategy(sym_cand)

            smoke = verify_stock_strategy(code_str, sym_u)
            if not smoke.get("ok") or int(smoke.get("violations", 1)) != 0:
                print(f"  [GATE-0 FAIL] {cid} smoke={smoke}", flush=True)
                rejected.add(univ_id)
                continue

            sym_cand["code_str"] = code_str
            sym_cand["smoke"] = smoke
            finalists.append(sym_cand)
            picked.add(univ_id)
            per_fam[fam] = per_fam.get(fam, 0) + 1
            if len(finalists) >= n_finalists:
                break

    return finalists


def _dedup_post_holdout_overlap(finalists: List[Dict[str, Any]], max_overlap: float) -> None:
    ov_pct = _normalize_overlap_pct(max_overlap)
    cert_ranked = sorted(
        [f for f in finalists if f.get("holdout_tier") in CERTIFIED_TIERS],
        key=lambda f: (
            float((f.get("holdout_viability") or {}).get("comb_ann_return_pct", 0.0)),
            min(
                float((f.get("holdout_era_a") or {}).get("calmar", 0.0)),
                float((f.get("holdout_era_b") or {}).get("calmar", 0.0)),
            ),
            float(f.get("disc_score", 0.0)),
            str(f.get("candidate_id", "")),
        ),
        reverse=True,
    )
    kept: List[Dict[str, Any]] = []
    for f in cert_ranked:
        f_d = f.get("disc_ts", [])
        f_ha = f.get("holdout_era_a_ts", [])
        f_hb = f.get("holdout_era_b_ts", [])
        max_ov = 0.0
        matched_cid = ""
        for k in kept:
            ov_k = max(
                _sym_overlap_pct(f_d, k.get("disc_ts", [])),
                _sym_overlap_pct(f_ha, k.get("holdout_era_a_ts", [])),
                _sym_overlap_pct(f_hb, k.get("holdout_era_b_ts", [])),
            )
            if ov_k > max_ov:
                max_ov = ov_k
                matched_cid = str(k.get("candidate_id", ""))
            if max_ov >= ov_pct:
                break
        if max_ov >= ov_pct:
            f["raw_holdout_tier"] = f["holdout_tier"]
            f["holdout_tier"] = "REJECTED_OVERLAP"
            f["overlap_rejected_against"] = matched_cid
            f["overlap_rejected_pct"] = round(max_ov, 1)
            viab = dict(f.get("holdout_viability") or {})
            fr = list(viab.get("fail_reasons", []))
            fr.append(f"post_holdout_overlap={max_ov:.1f}%>={ov_pct:.1f}%({matched_cid})")
            viab["fail_reasons"] = fr
            f["holdout_viability"] = viab
        else:
            kept.append(f)


def _export_sym_disc_components(
    sym: str,
    survivors: List[Dict[str, Any]],
    mode: str,
    cap: int = 36,
) -> List[Dict[str, Any]]:
    mode_tag = "_FF" if str(mode).strip().lower() == "sg_universal_fri_flat" else ""
    out: List[Dict[str, Any]] = []
    seen_cids: set[str] = set()
    for cand in survivors:
        if "components" in cand:
            continue
        fam = str(cand["family"]).upper()
        tf_min = int(cand["tf"])
        gi = int(cand.get("grid_idx", 0))
        cid = f"{sym}_{fam}{mode_tag}_M{tf_min}_{gi:04d}"[:64]
        if cid in seen_cids:
            continue
        sym_ts = list((cand.get("per_stock_ts") or {}).get(sym, []))
        if not sym_ts:
            continue
        sym_ev = (cand.get("per_stock") or {}).get(sym) or {}
        seen_cids.add(cid)
        out.append({
            "candidate_id": cid,
            "universal_id": cand.get("universal_id", cid),
            "symbol": sym,
            "family": fam,
            "family_name": cand.get("family_name", SG_FAMILY_NAMES.get(fam, fam)),
            "tf": tf_min,
            "params": dict(cand["params"]),
            "fri_flat": int(cand.get("fri_flat", 0)),
            "source_mode": mode,
            "disc_tier": sym_ev.get("tier", "UNIVERSAL_DISC"),
            "disc_score": float(cand.get("disc_score", 0.0)),
            "diag_score": float(sym_ev.get("diag_score", cand.get("disc_score", 0.0))),
            "disc_era_a": sym_ev.get("seg_a", {}),
            "disc_era_b": sym_ev.get("seg_b", {}),
            "disc_combined": sym_ev.get("combined", {}),
            "disc_viability": sym_ev.get("viability", {}),
            "pooled_pf": float(cand.get("pooled_pf", 0.0)),
            "pooled_calmar": float(cand.get("pooled_calmar", 0.0)),
            "cross_stock_pass_count": int(cand.get("cross_stock_pass_count", 0)),
            "min_ticker_disc_pf": float(cand.get("min_ticker_disc_pf", 0.0)),
            "plateau_pass_pct": float(cand.get("plateau_pass_pct", 0.0)),
            "plateau_median_pf": float(cand.get("plateau_median_pf", 0.0)),
            "disc_ts": sym_ts,
        })
        if len(out) >= cap:
            break
    return out


def _parse_csv_paths(arg: str) -> List[Path]:
    if not str(arg or "").strip():
        return []
    return [Path(tok.strip()) for tok in str(arg).split(",") if tok.strip()]


def run_stock_generalized_miner(
    mode: str = "sg_universal_1_5",
    input_root: Path = Path("/kaggle/input"),
    out_dir: Path = Path("/kaggle/working"),
    strat_dir: Optional[Path] = ROOT_DIR / "v5.1" / "strategies",
    target_symbols: Optional[Sequence[str]] = None,
    comp_dirs: Sequence[Path] = (),
    work_dir: Optional[Path] = None,
    timeframes: Optional[Sequence[int]] = None,
    workers: int = 2,
    max_overlap: float = 0.35,
    n_finalists: int = 8,
    skip_holdout: bool = False,
) -> Dict[str, Any]:
    """
    Runs end-to-end Generalized Multi-Ticker Stock Discovery (3-Layer Anti-Overfit)
    or `sg_audit_existing` / `sg_universal_2x`, plus Gate-0 (`violations == 0`),
    `< 35%` overlap screening, and untouched `evaluate_macro_holdout(...)` certification.
    """
    t0 = time.time()
    mode_norm = str(mode).strip().lower()
    if mode_norm not in VALID_STOCK_MODES:
        raise ValueError(f"Unsupported mode={mode!r}; expected {VALID_STOCK_MODES}")

    if mode_norm == "sg_audit_existing":
        return run_stock_cross_transfer_audit(
            strat_dir=Path(strat_dir) if strat_dir is not None else (ROOT_DIR / "v5.1" / "strategies"),
            input_root=Path(input_root),
            out_dir=Path(out_dir),
            work_dir=work_dir,
            workers=workers,
        )

    register_stock_generalized_specs()
    target_syms = (
        [validate_stock_symbol(s) for s in target_symbols]
        if target_symbols is not None
        else list(STOCK_4_SYMBOLS)
    )
    if not target_syms:
        raise ValueError("No target symbols provided.")

    tfs = [int(tf) for tf in (timeframes if timeframes else SG_TIMEFRAMES)]
    out_path_dir = Path(out_dir)
    out_path_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(work_dir) if work_dir is not None else (out_path_dir / "_cache")

    # Layer 0: Load ALL 4 stocks' Discovery caches sequentially (`gc.collect()` between stocks)
    split_infos: Dict[str, Dict[str, Any]] = {}
    disc_pqs: Dict[str, Path] = {}
    for sym in STOCK_4_SYMBOLS:
        sp = load_dual_era_split(sym, Path(input_root))
        ps = float(get_stock_asset_spec(sym)["pip_size"])
        pq = build_discovery_m15_cache(
            sp, pip_size=ps, mode="macro28", cache_pq=cache_dir / f"{sym}_disc_m15.parquet", workers=workers
        )
        split_infos[sym] = sp
        disc_pqs[sym] = pq
        gc.collect()

    tested_configs = 0
    layer1_pass_cnt = 0
    layer2_pass_cnt = 0
    universal_survivors: List[Dict[str, Any]] = []
    diag_pool: List[Dict[str, Any]] = []

    if mode_norm == "sg_universal_2x":
        m15_by_sym: Dict[str, List[Dict[str, Any]]] = {
            sym: load_macro_tf_segments(sym, disc_pqs[sym], split_infos[sym], 15, mode="macro28")
            for sym in STOCK_4_SYMBOLS
        }
        stage1_comps = load_stock_stage1_components(comp_dirs=comp_dirs, out_dir=out_path_dir)
        universal_survivors, diag_pool, tested_configs = run_stock_universal_2x_search(
            m15_by_sym, stage1_comps, max_composites=max(n_finalists * 2, 16)
        )
        layer1_pass_cnt = sum(1 for d in diag_pool if check_pooled_viability_gate(d)[0])
        layer2_pass_cnt = len(universal_survivors)
        m15_by_sym.clear()
        del m15_by_sym
        gc.collect()
    else:
        if mode_norm == "sg_universal_1_5":
            families = SG_FAMILIES_1_5
            ff_opts: Optional[Tuple[int, ...]] = (0, 1)
        elif mode_norm == "sg_universal_6_10":
            families = SG_FAMILIES_6_10
            ff_opts = (0, 1)
        elif mode_norm == "sg_universal_classic":
            families = SG_CLASSIC_FAMILIES
            ff_opts = (0, 1)
        elif mode_norm == "sg_universal_fri_flat":
            families = SG_ALL_FAMILIES
            ff_opts = (1,)
        else:
            raise ValueError(f"Unsupported mode={mode_norm!r}")

        for tf_min in tfs:
            tf_segs_by_sym: Dict[str, List[Dict[str, Any]]] = {
                sym: load_macro_tf_segments(sym, disc_pqs[sym], split_infos[sym], tf_min, mode="macro28")
                for sym in STOCK_4_SYMBOLS
            }
            for fam in families:
                fam_code = str(fam).strip().upper()
                grid = build_stock_family_grid(fam_code, fri_flat_opts=ff_opts)
                if not grid:
                    continue
                inds_by_sym = {
                    sym: [precompute_stock_indicators(fam_code, ctx) for ctx in tf_segs_by_sym[sym]]
                    for sym in STOCK_4_SYMBOLS
                }
                eval_cache: Dict[str, Tuple[Dict[str, Dict[str, Any]], Dict[str, Any]]] = {}

                def _eval_params_4stocks(p_in: Dict[str, Any]) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Any]]:
                    pk = _param_lookup_key(p_in)
                    if pk in eval_cache:
                        return eval_cache[pk]
                    per_st: Dict[str, Dict[str, Any]] = {}
                    ff_val = int(p_in.get("fri_flat", 0))
                    for sym in STOCK_4_SYMBOLS:
                        spec = get_stock_asset_spec(sym)
                        ms = float(spec["max_spread"])
                        seg_sigs: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
                        for ind in inds_by_sym[sym]:
                            s_a, sl_a, tp_a, _ = compute_stock_signals(fam_code, ind, p_in, ms)
                            seg_sigs.append((s_a, sl_a, tp_a))
                        per_st[sym] = evaluate_stock_candidate(
                            tf_segs_by_sym[sym],
                            seg_sigs,
                            max_spread=ms,
                            fri_flat=ff_val,
                            target_risk_usd=float(spec["target_risk_usd"]),
                            min_lot=float(spec["min_lot"]),
                            max_lot=float(spec["max_lot"]),
                        )
                    pooled_d = aggregate_4stock_discovery(per_st)
                    eval_cache[pk] = (per_st, pooled_d)
                    return eval_cache[pk]

                tot_bars_sym = sum(int(ctx["n"]) for ctx in tf_segs_by_sym[STOCK_4_SYMBOLS[0]])
                min_sig_sym = (10 if tf_min >= 120 else 18) if tot_bars_sym >= 1500 else max(2, tot_bars_sym // 120)

                for gi, base_params in enumerate(grid):
                    params = dict(base_params)
                    params["sizing_mode"] = "atr_norm"
                    params["target_risk_usd"] = 75.0
                    tested_configs += 1

                    # Quick signal-count gate across the 4 stocks before Numba simulation
                    active_stocks = 0
                    for sym in STOCK_4_SYMBOLS:
                        ms = float(get_stock_asset_spec(sym)["max_spread"])
                        cnt_s = 0
                        for ind in inds_by_sym[sym]:
                            _, _, _, cnt_i = compute_stock_raw_entries(fam_code, ind, params, ms)
                            cnt_s += cnt_i
                        if cnt_s >= min_sig_sym:
                            active_stocks += 1
                    if active_stocks < 3:
                        continue

                    per_st_evals, pooled_eval = _eval_params_4stocks(params)
                    l1_ok, _ = check_pooled_viability_gate(pooled_eval)
                    l2_ok, _ = check_cross_stock_consensus(per_st_evals)
                    if l1_ok:
                        layer1_pass_cnt += 1
                    if l1_ok and l2_ok:
                        layer2_pass_cnt += 1

                    gate_res = screen_3layer_universal_candidate(
                        fam_code,
                        params,
                        per_st_evals,
                        neighbor_eval_fn=lambda np_p: _eval_params_4stocks(np_p)[1],
                        grid=grid,
                    )

                    ff_val = int(params.get("fri_flat", 0))
                    univ_id = f"UNIV_{fam_code}_M{tf_min}_{gi:04d}"
                    diag_score = round(
                        max(gate_res["pooled_calmar"], 0.0)
                        * gate_res["pooled_ann_return_pct"]
                        * (gate_res["cross_stock_pass_count"] / 4.0),
                        3,
                    )
                    rec = {
                        "universal_id": univ_id,
                        "family": fam_code,
                        "family_name": SG_FAMILY_NAMES.get(fam_code, fam_code),
                        "tf": int(tf_min),
                        "grid_idx": int(gi),
                        "params": params,
                        "fri_flat": ff_val,
                        "pooled_pf": gate_res["pooled_pf"],
                        "pooled_calmar": gate_res["pooled_calmar"],
                        "pooled_ann_return_pct": gate_res["pooled_ann_return_pct"],
                        "stress_both_pos": gate_res["stress_both_pos"],
                        "cross_stock_pass_count": gate_res["cross_stock_pass_count"],
                        "min_ticker_disc_pf": gate_res["min_ticker_disc_pf"],
                        "plateau_neighbors": gate_res["plateau_neighbors"],
                        "plateau_pass_count": gate_res["plateau_pass_count"],
                        "plateau_pass_pct": gate_res["plateau_pass_pct"],
                        "plateau_median_pf": gate_res["plateau_median_pf"],
                        "passed_3layer": gate_res["passed"],
                        "fail_reasons": gate_res["fail_reasons"],
                        "disc_score": diag_score if gate_res["passed"] else 0.0,
                        "diag_score": diag_score,
                    }
                    diag_pool.append(rec)
                    if gate_res["passed"]:
                        surv = dict(rec)
                        surv["per_stock"] = {
                            s: {k: v for k, v in ev.items() if k not in ("trade_ts", "_ret_pairs")}
                            for s, ev in per_st_evals.items()
                        }
                        surv["per_stock_ts"] = {s: list(ev["trade_ts"]) for s, ev in per_st_evals.items()}
                        universal_survivors.append(surv)

            tf_segs_by_sym.clear()
            del tf_segs_by_sym
            gc.collect()

    universal_survivors.sort(
        key=lambda x: (
            int(x.get("cross_stock_pass_count", 0)),
            float(x.get("plateau_median_pf", 0.0)),
            float(x.get("disc_score", 0.0)),
            float(x.get("pooled_pf", 0.0)),
        ),
        reverse=True,
    )

    is_comp = mode_norm == "sg_universal_2x"
    by_symbol_out: Dict[str, Dict[str, Any]] = {}
    all_finalists_flat: List[Dict[str, Any]] = []
    total_certified = 0

    for sym in target_syms:
        existing_ts = load_existing_stock_strat_disc_ts(
            sym, strat_dir, disc_pqs[sym], split_infos[sym], work_dir=cache_dir
        )
        sym_finalists = select_stock_finalists(
            sym,
            universal_survivors,
            mode=mode_norm,
            is_composite=is_comp,
            n_finalists=n_finalists,
            max_overlap=max_overlap,
            existing_disc_ts=existing_ts,
        )
        gc.collect()

        if not skip_holdout and sym_finalists:
            evaluate_macro_holdout(sym, split_infos[sym], sym_finalists, workers=workers)
            _dedup_post_holdout_overlap(sym_finalists, max_overlap=max_overlap)

        sym_cert = [f for f in sym_finalists if f.get("holdout_tier") in CERTIFIED_TIERS]
        total_certified += len(sym_cert)

        for f in sym_finalists:
            f.pop("disc_ts", None)
            if f.get("holdout_tier") in CERTIFIED_TIERS and "code_str" in f:
                strat_file = out_path_dir / f"{f['candidate_id']}.py"
                strat_file.write_text(f["code_str"], encoding="utf-8")
            elif not skip_holdout:
                f.pop("code_str", None)
                for tk in ("holdout_era_a_tr", "holdout_era_b_tr", "holdout_era_a_stress_tr", "holdout_era_b_stress_tr"):
                    f.pop(tk, None)

        exported_comps = _export_sym_disc_components(sym, universal_survivors, mode_norm)
        comp_path = out_path_dir / f"{sym.lower()}_{mode_norm}_disc_components.json"
        comp_tmp = comp_path.with_suffix(".json.tmp")
        comp_tmp.write_text(json.dumps(exported_comps, indent=2), encoding="utf-8")
        comp_tmp.replace(comp_path)

        by_symbol_out[sym] = {
            "symbol": sym,
            "existing_strat_count": len(existing_ts),
            "exported_components_count": len(exported_comps),
            "holdout_finalists_count": len(sym_finalists),
            "certified_count": len(sym_cert),
            "finalists": sym_finalists,
        }
        all_finalists_flat.extend(sym_finalists)
        gc.collect()

    diag_pool.sort(key=lambda x: (1 if x.get("passed_3layer") else 0, float(x.get("diag_score", 0.0))), reverse=True)
    report: Dict[str, Any] = {
        "mode": mode_norm,
        "target_symbols": target_syms,
        "universal_universe": list(STOCK_4_SYMBOLS),
        "timeframes": tfs,
        "warmup_prev_weeks": WARMUP_PREV_WEEKS,
        "max_overlap_pct": _normalize_overlap_pct(max_overlap),
        "tested_configs": int(tested_configs),
        "layer1_pass_count": int(layer1_pass_cnt),
        "layer2_pass_count": int(layer2_pass_cnt),
        "layer3_pass_count": int(len(universal_survivors)),
        "universal_survivors_count": int(len(universal_survivors)),
        "disc_survivors_count": int(len(universal_survivors)),
        "holdout_finalists_count": int(len(all_finalists_flat)),
        "certified_count": int(total_certified),
        "elapsed_s": round(time.time() - t0, 1),
        "by_symbol": by_symbol_out,
        "top_disc_diagnostic": diag_pool[:12],
        "finalists": all_finalists_flat,
    }
    if len(target_syms) == 1:
        report_path = out_path_dir / f"stock_{mode_norm}_{target_syms[0].lower()}_report.json"
    else:
        report_path = out_path_dir / f"stock_{mode_norm}_report.json"
    report["report_file"] = report_path.name
    rep_tmp = report_path.with_suffix(".json.tmp")
    rep_tmp.write_text(json.dumps(report, indent=2), encoding="utf-8")
    rep_tmp.replace(report_path)

    print(
        f"[DONE {mode_norm.upper()}] tested={tested_configs} | L1={layer1_pass_cnt} L2={layer2_pass_cnt} "
        f"L3={len(universal_survivors)} | cert={total_certified}/{len(all_finalists_flat)} | "
        f"elapsed={report['elapsed_s']}s | saved={report_path}",
        flush=True,
    )
    return report


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Generalized Multi-Ticker US Equity Discovery & Holdout Certifier")
    parser.add_argument("--mode", required=True, choices=VALID_STOCK_MODES, help="Generalized stock mining or audit mode")
    parser.add_argument("--input-root", type=Path, default=Path("/kaggle/input"), help="Input dataset root")
    parser.add_argument("--out-dir", type=Path, default=Path("/kaggle/working"), help="Output directory")
    parser.add_argument(
        "--strat-dir",
        type=Path,
        default=ROOT_DIR / "v5.1" / "strategies",
        help="Directory containing existing <SYM>/*.py strategies",
    )
    parser.add_argument(
        "--target-symbols",
        default=",".join(STOCK_4_SYMBOLS),
        help="Comma-separated target equity symbols (default AAPL,MSFT,NVDA,TSLA)",
    )
    parser.add_argument(
        "--comp-dirs",
        default="",
        help="Comma-separated directories with *_disc_components.json (Wave 2 sg_universal_2x)",
    )
    parser.add_argument("--work-dir", type=Path, default=None, help="Optional cache directory")
    parser.add_argument("--timeframes", default="", help="Optional comma-separated timeframes override (minutes)")
    parser.add_argument("--workers", type=int, default=2, help="Parallel worker count")
    parser.add_argument("--max-overlap", type=float, default=0.35, help="Max overlap threshold (fraction <=1 or pct >1)")
    parser.add_argument("--n-finalists", type=int, default=8, help="Maximum Gate-0 finalists per symbol sent to Holdout")
    parser.add_argument("--skip-holdout", action="store_true", help="Skip raw-tick Holdout evaluation")
    args = parser.parse_args(argv)

    target_syms = parse_target_stock_symbols(args.target_symbols)
    tfs = [int(x.strip()) for x in str(args.timeframes).split(",") if x.strip()] or None
    comp_dirs = _parse_csv_paths(args.comp_dirs)

    run_stock_generalized_miner(
        mode=args.mode,
        input_root=args.input_root,
        out_dir=args.out_dir,
        strat_dir=args.strat_dir,
        target_symbols=target_syms,
        comp_dirs=comp_dirs,
        work_dir=args.work_dir,
        timeframes=tfs,
        workers=args.workers,
        max_overlap=args.max_overlap,
        n_finalists=args.n_finalists,
        skip_holdout=args.skip_holdout,
    )


if __name__ == "__main__":
    main()
