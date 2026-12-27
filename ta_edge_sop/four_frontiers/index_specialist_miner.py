#!/usr/bin/env python3
"""
Dedicated Equity Index Specialist Discovery & Certification Miner
(`ta_edge_sop/four_frontiers/index_specialist_miner.py`)
=================================================================
Specialized strictly-causal discovery and dual-era raw-tick Holdout certifier
for the 4 allowed global equity index CFDs:
  - SPXUSD (US cash session 13..21 UTC)
  - UKXGBP (London cash session 07..17 UTC)
  - FRXEUR (Paris cash session 07..17 UTC)
  - HKXHKD (Hong Kong cash session 01..09 UTC with 04:00 UTC lunch break: 01..04 + 05..09)

Strictly excludes `USDJPY`, `USATECHIDXUSD`, and `NSXUSD`.
Never modifies `dukascopy_macro_miner.py`, `plan3_multiasset_miner.py`, `ta_core.py`,
`tick_engine/core/engine.py`, or anything inside `v5.0/`.

Tracks (`--mode`):
  1. `ix_pit_trend`    : `IX_01..IX_05` (Cash ORB, Overnight-to-Cash Drive,
                          Anchored Cash VWAP Pullback, Prior Cash-Day H/L Reclaim,
                          Afternoon / Post-Lunch Expansion Breakout)
  2. `ix_mr_vol`       : `IX_06..IX_10` (Causal Wilder RSI(2..5) Flush Long MR,
                          GK/ATR Compression Squeeze Breakout, Cash VWAP/EMA Stretch
                          Reversion, Weekly/Cash-Open Sweep Reclaim, Defensive Bear-Regime Short)
  3. `ix_classic_asym` : Re-mines `CM_01, CM_03, CM_05, CM_07, CM_08, CM_10` with
                          `INDEX_SESSION_ANCHORS`, `loss_cd`, `adv_cut`, and `dir_mode`
  4. `ix_super_comp`   : Stage 2 2X/3X M15-aligned composite miner over Stage 1
                          `<sym>_*_disc_components.json` pools via `_merge_composite_m15_kernel_v2`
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
from typing import Any, Dict, List, Optional, Sequence, Tuple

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
    garman_klass_vol,
    kalman_1d,
    shift_past,
    weekly_open_series,
)
from ta_edge_sop.intraday_families_10yr import (  # noqa: E402
    FAMILY_NAMES as BASE_FAMILY_NAMES,
    _exit_flags_from_mode,
    _merge_composite_m15_kernel_v2,
    compute_family_signals,
    precompute_family_indicators,
)
from ta_edge_sop.four_frontiers.dukascopy_macro_miner import (  # noqa: E402
    WARMUP_PREV_WEEKS,
    build_discovery_m15_cache,
    evaluate_macro_holdout,
    get_macro_asset_spec,
    load_dual_era_split,
    load_macro_tf_segments,
    register_macro_miner_specs,
)
from ta_edge_sop.four_frontiers.plan3_multiasset_miner import (  # noqa: E402
    CM_FAMILY_NAMES,
    PLAN3_FAMILY_NAMES,
    _detect_accelerator,
    _sym_overlap_pct,
    build_multiasset_family_grid,
    compute_multiasset_raw_entries,
    compute_multiasset_signals,
    compute_multiasset_week_end,
    get_asset_friction,
    precompute_multiasset_indicators,
    verify_rendered_multiasset_strategy,
)
from ta_edge_sop.four_frontiers.index_wave3_families import (  # noqa: E402
    WAVE3_FAMILY_NAMES,
    WAVE3_HTF_PROVEN_FAMILIES,
    WAVE3_HTF_STRUCT_FAMILIES,
    WAVE3_SPECIALIST_FAMILIES,
    build_wave3_family_grid,
    compute_wave3_raw_entries,
    precompute_wave3_indicators,
)
from ta_edge_sop.four_frontiers.index_wave4_families import (  # noqa: E402
    WAVE4_FAMILY_NAMES,
    WAVE4_SPECIALIST_FAMILIES,
    build_wave4_family_grid,
    compute_wave4_raw_entries,
    precompute_wave4_indicators,
)
from ta_edge_sop.four_frontiers.index_wave5_families import (  # noqa: E402
    WAVE5_FAMILY_NAMES,
    WAVE5_SPECIALIST_FAMILIES,
    build_wave5_family_grid,
    compute_wave5_raw_entries,
    precompute_wave5_indicators,
)
from ta_edge_sop.four_frontiers.index_wave6_families import (  # noqa: E402
    WAVE6_FAMILY_NAMES,
    WAVE6_SPECIALIST_FAMILIES,
    build_wave6_family_grid,
    compute_wave6_raw_entries,
    precompute_wave6_indicators,
)
from ta_edge_sop.four_frontiers.index_wave7_families import (  # noqa: E402
    WAVE7_FAMILY_NAMES,
    WAVE7_SPECIALIST_FAMILIES,
    build_wave7_family_grid,
    compute_wave7_raw_entries,
    precompute_wave7_indicators,
)


# ==============================================================================
# 1. Universe Guardrails, Family Registry & Index Session Anchors
# ==============================================================================
INDEX_4_SYMBOLS: Tuple[str, ...] = ("SPXUSD", "UKXGBP", "FRXEUR", "HKXHKD", "DJI30", "GER40", "STX50", "JP225")
EXCLUDED_INDEX_SYMBOLS: frozenset[str] = frozenset({"USDJPY", "USATECHIDXUSD", "NSXUSD"})

INDEX_PIT_TREND_FAMILIES: Tuple[str, ...] = ("IX_01", "IX_02", "IX_03", "IX_04", "IX_05")
INDEX_MR_VOL_FAMILIES: Tuple[str, ...] = ("IX_06", "IX_07", "IX_08", "IX_09", "IX_10")
INDEX_SWING_CAL_FAMILIES: Tuple[str, ...] = WAVE3_SPECIALIST_FAMILIES
INDEX_REGIME_FAMILIES: Tuple[str, ...] = WAVE4_SPECIALIST_FAMILIES
INDEX_HTF_QUANT_FAMILIES: Tuple[str, ...] = WAVE5_SPECIALIST_FAMILIES
INDEX_WAVE6_FAMILIES: Tuple[str, ...] = WAVE6_SPECIALIST_FAMILIES
INDEX_WAVE7_FAMILIES: Tuple[str, ...] = WAVE7_SPECIALIST_FAMILIES
INDEX_CLASSIC_M180_FAMILIES: Tuple[str, ...] = INDEX_PIT_TREND_FAMILIES + INDEX_MR_VOL_FAMILIES
INDEX_SPECIALIST_FAMILIES: Tuple[str, ...] = (
    INDEX_PIT_TREND_FAMILIES
    + INDEX_MR_VOL_FAMILIES
    + INDEX_SWING_CAL_FAMILIES
    + INDEX_REGIME_FAMILIES
    + INDEX_HTF_QUANT_FAMILIES
    + INDEX_WAVE6_FAMILIES
    + INDEX_WAVE7_FAMILIES
)
INDEX_CLASSIC_ASYM_FAMILIES: Tuple[str, ...] = ("CM_01", "CM_03", "CM_05", "CM_07", "CM_08", "CM_10")
INDEX_HTF_PROVEN_FAMILIES: Tuple[str, ...] = WAVE3_HTF_PROVEN_FAMILIES
EXTRA_HTF_STRUCT_FAMILIES: Tuple[str, ...] = ("SE_08", "SE_11", "VX_01", "FX_01", "TA_13")
INDEX_HTF_STRUCT_FAMILIES: Tuple[str, ...] = WAVE3_HTF_STRUCT_FAMILIES + EXTRA_HTF_STRUCT_FAMILIES
INDEX_HTF_ALL_FAMILIES: Tuple[str, ...] = INDEX_HTF_PROVEN_FAMILIES + INDEX_HTF_STRUCT_FAMILIES

VALID_INDEX_MODES: Tuple[str, ...] = (
    "ix_pit_trend",
    "ix_mr_vol",
    "ix_classic_asym",
    "ix_htf_proven_asym",
    "ix_htf_struct_asym",
    "ix_swing_cal_11_15",
    "ix_regime_16_20",
    "ix_htf_quant_21_25",
    "ix_wave6_inst_26_32",
    "ix_wave7_adaptive_33_38",
    "ix_m180_ix01_10",
    "ix_super_comp",
)
VALID_DIR_MODES: Tuple[str, ...] = ("both", "long_only", "short_only")

INDEX_FAMILY_NAMES: Dict[str, str] = {
    "IX_01": "CASH_ORB_HTF_TREND",
    "IX_02": "OVERNIGHT_TO_CASH_OPENING_DRIVE",
    "IX_03": "ANCHORED_CASH_VWAP_PULLBACK_TREND",
    "IX_04": "PRIOR_CASH_DAY_HL_RECLAIM_MOMENTUM",
    "IX_05": "AFTERNOON_POST_LUNCH_EXPANSION_BREAKOUT",
    "IX_06": "CAUSAL_WILDER_RSI_FLUSH_LONG_MR",
    "IX_07": "GK_ATR_COMPRESSION_SQUEEZE_BREAKOUT",
    "IX_08": "CASH_VWAP_EMA_STRETCH_REVERSION",
    "IX_09": "WEEKLY_CASH_OPEN_SWEEP_RECLAIM",
    "IX_10": "DEFENSIVE_BEAR_REGIME_BREAKDOWN_SHORT",
    **{k: CM_FAMILY_NAMES[k] for k in INDEX_CLASSIC_ASYM_FAMILIES},
    **WAVE3_FAMILY_NAMES,
    **WAVE4_FAMILY_NAMES,
    **WAVE5_FAMILY_NAMES,
    **WAVE6_FAMILY_NAMES,
    **WAVE7_FAMILY_NAMES,
    **{
        k: BASE_FAMILY_NAMES.get(k, PLAN3_FAMILY_NAMES.get(k, k))
        for k in EXTRA_HTF_STRUCT_FAMILIES
    },
    "IX_COMP_TR": "INDEX_SUPER_COMPOSITE_TRAIL",
    "IX_COMP_NT": "INDEX_SUPER_COMPOSITE_NOTRAIL",
}

DEFAULT_MODE_TIMEFRAMES: Dict[str, Tuple[int, ...]] = {
    "ix_pit_trend": (15, 30, 60),
    "ix_mr_vol": (30, 60, 120),
    "ix_classic_asym": (30, 60, 120, 240),
    "ix_htf_proven_asym": (120, 180, 240),
    "ix_htf_struct_asym": (120, 180, 240),
    "ix_swing_cal_11_15": (60, 120, 180, 240),
    "ix_regime_16_20": (60, 120, 180, 240),
    "ix_htf_quant_21_25": (120, 180, 240),
    "ix_wave6_inst_26_32": (60, 120, 180, 240),
    "ix_wave7_adaptive_33_38": (60, 120, 180, 240),
    "ix_m180_ix01_10": (120, 180, 240),
    "ix_super_comp": (15,),
}

INDEX_SESSION_ANCHORS: Dict[str, Dict[str, Any]] = {
    "SPXUSD": {
        "open_hr": 13,
        "close_hr": 21,
        "lunch_hr": None,
        "or_hours": (13, 15),
        "pm_or_hours": None,
        "windows": {
            "cash_open": ((13, 16),),
            "cash_full": ((13, 21),),
            "cash_pm": ((16, 21),),
            "pre_to_cash": ((11, 21),),
            "all": ((0, 24),),
        },
        "roll_flat_hr": 21,
    },
    "DJI30": {
        "open_hr": 13,
        "close_hr": 21,
        "lunch_hr": None,
        "or_hours": (13, 15),
        "pm_or_hours": None,
        "windows": {
            "cash_open": ((13, 16),),
            "cash_full": ((13, 21),),
            "cash_pm": ((16, 21),),
            "pre_to_cash": ((11, 21),),
            "all": ((0, 24),),
        },
        "roll_flat_hr": 21,
    },
    "UKXGBP": {
        "open_hr": 7,
        "close_hr": 17,
        "lunch_hr": None,
        "or_hours": (7, 9),
        "pm_or_hours": None,
        "windows": {
            "cash_open": ((7, 10),),
            "cash_full": ((7, 17),),
            "cash_pm": ((12, 17),),
            "pre_to_cash": ((6, 17),),
            "all": ((0, 24),),
        },
        "roll_flat_hr": 17,
    },
    "FRXEUR": {
        "open_hr": 7,
        "close_hr": 17,
        "lunch_hr": None,
        "or_hours": (7, 9),
        "pm_or_hours": None,
        "windows": {
            "cash_open": ((7, 10),),
            "cash_full": ((7, 17),),
            "cash_pm": ((12, 17),),
            "pre_to_cash": ((6, 17),),
            "all": ((0, 24),),
        },
        "roll_flat_hr": 17,
    },
    "HKXHKD": {
        "open_hr": 1,
        "close_hr": 9,
        "lunch_hr": 4,
        "or_hours": (1, 2),
        "pm_or_hours": (5, 6),
        "windows": {
            "cash_open": ((1, 4), (5, 6)),
            "cash_full": ((1, 4), (5, 9)),
            "cash_pm": ((5, 9),),
            "pre_to_cash": ((0, 4), (5, 9)),
            "all": ((0, 24),),
        },
        "roll_flat_hr": 9,
    },
    "GER40": {
        "open_hr": 7,
        "close_hr": 17,
        "lunch_hr": None,
        "or_hours": (7, 9),
        "pm_or_hours": None,
        "windows": {
            "cash_open": ((7, 10),),
            "cash_full": ((7, 17),),
            "cash_pm": ((12, 17),),
            "pre_to_cash": ((6, 17),),
            "all": ((0, 24),),
        },
        "roll_flat_hr": 17,
    },
    "STX50": {
        "open_hr": 7,
        "close_hr": 17,
        "lunch_hr": None,
        "or_hours": (7, 9),
        "pm_or_hours": None,
        "windows": {
            "cash_open": ((7, 10),),
            "cash_full": ((7, 17),),
            "cash_pm": ((12, 17),),
            "pre_to_cash": ((7, 17),),
            "all": ((0, 24),),
        },
        "roll_flat_hr": 17,
    },
    "JP225": {
        "open_hr": 0,
        "close_hr": 8,
        "lunch_hr": 4,
        "or_hours": (0, 2),
        "pm_or_hours": (5, 6),
        "windows": {
            "cash_open": ((0, 4), (5, 6)),
            "cash_full": ((0, 4), (5, 8)),
            "cash_pm": ((5, 8),),
            "pre_to_cash": ((23, 24), (0, 4), (5, 8)),
            "all": ((0, 24),),
        },
        "roll_flat_hr": 8,
    },
}


def validate_index_symbol(symbol: str) -> str:
    """Validates `symbol` against `INDEX_4_SYMBOLS` and ensures specs are registered."""
    sym = str(symbol).strip().upper()
    if sym in EXCLUDED_INDEX_SYMBOLS:
        raise ValueError(f"Excluded symbol {sym!r} is strictly prohibited in index_specialist_miner.")
    if sym not in INDEX_4_SYMBOLS:
        raise ValueError(f"Unsupported index symbol {sym!r}; allowed: {INDEX_4_SYMBOLS}")
    register_macro_miner_specs()
    return sym


def get_index_asset_spec(symbol: str) -> Dict[str, Any]:
    """Returns registered execution/risk spec for an allowed `INDEX_4_SYMBOLS` asset."""
    sym = validate_index_symbol(symbol)
    return get_macro_asset_spec(sym)


def index_session_mask(
    o_hr: np.ndarray,
    symbol: str,
    preset: str = "cash_full",
    tf_min: int = 15,
) -> np.ndarray:
    """
    Returns a strictly causal boolean session mask over bar-open UTC hours `o_hr`
    using `INDEX_SESSION_ANCHORS[symbol]["windows"][preset]`.

    For `tf_min <= 60`, matches exact half-open hour intervals `[lo, hi)` and excludes
    `lunch_hr` (unless `preset == "all"`). For HTF bars (`tf_min > 60`), matches bars
    whose interval `[o_hr, o_hr + tf_min / 60)` overlaps `[lo, hi)`.
    """
    sym = validate_index_symbol(symbol)
    anchor = INDEX_SESSION_ANCHORS[sym]
    windows = anchor["windows"]
    if preset not in windows:
        raise ValueError(f"Unknown session preset {preset!r}; valid: {tuple(windows.keys())}")
    hr = np.asarray(o_hr, dtype=np.float64)
    if len(hr) == 0:
        return np.zeros(0, dtype=bool)
    if preset == "all":
        return np.ones(len(hr), dtype=bool)

    mask = np.zeros(len(hr), dtype=bool)
    tf_hr = float(max(1, int(tf_min))) / 60.0
    lunch_hr = anchor.get("lunch_hr")
    for lo, hi in windows[preset]:
        if tf_min <= 60:
            mask |= (hr >= float(lo)) & (hr < float(hi))
        else:
            mask |= (hr < float(hi)) & ((hr + tf_hr) > float(lo))
    if lunch_hr is not None and tf_min <= 60:
        mask &= (hr != float(lunch_hr))
    return mask


# ==============================================================================
# 2. Strictly Causal Helpers (Wilder RSI & Anchored Cash-Session Levels)
# ==============================================================================
@njit(cache=True)
def _causal_wilder_rsi_kernel(close: np.ndarray, period: int) -> np.ndarray:
    n = len(close)
    out = np.full(n, np.nan, dtype=np.float64)
    if n <= period or period < 1:
        return out

    # Track causal Wilder smoothing only over valid sequential closes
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
                    rs = avg_g / avg_l
                    out[i] = 100.0 - (100.0 / (1.0 + rs))
        else:
            avg_g = ((avg_g * (p_f - 1.0)) + gain) / p_f
            avg_l = ((avg_l * (p_f - 1.0)) + loss) / p_f
            if avg_g == 0.0 and avg_l == 0.0:
                out[i] = 50.0
            elif avg_l <= 1e-15:
                out[i] = 100.0
            else:
                rs = avg_g / avg_l
                out[i] = 100.0 - (100.0 / (1.0 + rs))
    return out


def causal_wilder_rsi(close: np.ndarray, period: int) -> np.ndarray:
    """
    Strictly causal Wilder's Relative Strength Index (`0..100`).
    Prefix-invariant: output on `close[:k]` is bit-identical to `causal_wilder_rsi(close, p)[:k]`.
    """
    p = int(period)
    if p < 1:
        raise ValueError(f"period must be >= 1, got {period}")
    arr = np.ascontiguousarray(close, dtype=np.float64)
    if len(arr) == 0:
        return np.empty(0, dtype=np.float64)
    return _causal_wilder_rsi_kernel(arr, p)


def _resolve_open_hours_and_days(ctx: Dict[str, Any], n: int, tf_min: int) -> Tuple[np.ndarray, np.ndarray]:
    """Resolves causal per-bar open UTC hour (`0..23`) and monotonic day index without future lookahead."""
    tf_ms = int(max(1, tf_min)) * 60_000
    bars = ctx.get("bars")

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

    if "o_hr" in ctx and ctx["o_hr"] is not None and len(ctx["o_hr"]) == n:
        o_hr = np.asarray(ctx["o_hr"], dtype=np.int32)
    elif cm is not None:
        open_ms = cm - tf_ms
        o_hr = ((open_ms // 3_600_000) % 24).astype(np.int32)
    elif bars is not None and len(bars) == n:
        o_hr = get_session_hours(bars, tf_min).astype(np.int32)
    else:
        o_hr = np.zeros(n, dtype=np.int32)

    if cm is not None:
        open_ms = cm - tf_ms
        day_id = (open_ms // 86_400_000).astype(np.int64)
    else:
        # Causal wrap-around counter when synthetic ctx omits timestamps
        day_id = np.zeros(n, dtype=np.int64)
        cur_d = 0
        for i in range(1, n):
            if o_hr[i] < o_hr[i - 1]:
                cur_d += 1
            day_id[i] = cur_d
    return o_hr, day_id


@njit(cache=True)
def _anchored_session_levels_kernel(
    o: np.ndarray,
    h: np.ndarray,
    l: np.ndarray,
    c: np.ndarray,
    vol: np.ndarray,
    o_hr: np.ndarray,
    day_id: np.ndarray,
    open_hr: int,
    close_hr: int,
    lunch_hr: int,
    tf_min: int,
) -> Tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray,
    np.ndarray, np.ndarray, np.ndarray,
    np.ndarray, np.ndarray, np.ndarray,
    np.ndarray, np.ndarray, np.ndarray,
    np.ndarray, np.ndarray, np.ndarray,
    np.ndarray, np.ndarray, np.ndarray,
    np.ndarray, np.ndarray, np.ndarray,
    np.ndarray, np.ndarray,
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray,
]:
    n = len(c)
    prev_cash_h = np.full(n, np.nan, dtype=np.float64)
    prev_cash_l = np.full(n, np.nan, dtype=np.float64)
    prev_cash_c = np.full(n, np.nan, dtype=np.float64)
    prev_cash_o = np.full(n, np.nan, dtype=np.float64)
    prev_cash_valid = np.zeros(n, dtype=np.bool_)

    cash_day_open = np.full(n, np.nan, dtype=np.float64)
    or_h = np.full(n, np.nan, dtype=np.float64)
    or_l = np.full(n, np.nan, dtype=np.float64)
    or_ok = np.zeros(n, dtype=np.bool_)

    or2_h = np.full(n, np.nan, dtype=np.float64)
    or2_l = np.full(n, np.nan, dtype=np.float64)
    or2_ok = np.zeros(n, dtype=np.bool_)

    pm_or_h = np.full(n, np.nan, dtype=np.float64)
    pm_or_l = np.full(n, np.nan, dtype=np.float64)
    pm_or_ok = np.zeros(n, dtype=np.bool_)

    morning_h = np.full(n, np.nan, dtype=np.float64)
    morning_l = np.full(n, np.nan, dtype=np.float64)
    morning_ok = np.zeros(n, dtype=np.bool_)

    on_h = np.full(n, np.nan, dtype=np.float64)
    on_l = np.full(n, np.nan, dtype=np.float64)
    on_ok = np.zeros(n, dtype=np.bool_)
    on_run_h = np.full(n, np.nan, dtype=np.float64)
    on_run_l = np.full(n, np.nan, dtype=np.float64)

    cash_vwap = np.full(n, np.nan, dtype=np.float64)
    pm_vwap = np.full(n, np.nan, dtype=np.float64)

    cash_bar_idx = np.full(n, -1, dtype=np.int32)
    is_cash_arr = np.zeros(n, dtype=np.bool_)
    is_lunch_arr = np.zeros(n, dtype=np.bool_)
    is_on_arr = np.zeros(n, dtype=np.bool_)
    is_open_arr = np.zeros(n, dtype=np.bool_)
    is_pm_arr = np.zeros(n, dtype=np.bool_)

    if n == 0:
        return (
            prev_cash_h, prev_cash_l, prev_cash_c, prev_cash_o, prev_cash_valid,
            cash_day_open, or_h, or_l, or_ok, or2_h, or2_l, or2_ok,
            pm_or_h, pm_or_l, pm_or_ok, morning_h, morning_l, morning_ok,
            on_h, on_l, on_ok, on_run_h, on_run_l, cash_vwap, pm_vwap,
            cash_bar_idx, is_cash_arr, is_lunch_arr, is_on_arr, is_open_arr, is_pm_arr,
        )

    tf_hr = float(tf_min) / 60.0
    open_f = float(open_hr)
    close_f = float(close_hr)
    has_lunch = lunch_hr >= 0
    mid_hr = (lunch_hr + 1) if has_lunch else (open_hr + max(1, (close_hr - open_hr) // 2))
    open_win_end = min(close_hr, open_hr + 3)

    # Prior completed cash state
    has_prev_cash = False
    p_ch = np.nan
    p_cl = np.nan
    p_cc = np.nan
    p_co = np.nan

    # Active cash day accumulators
    cur_cash_day = -999999999
    cur_cash_cnt = 0
    cur_co = np.nan
    cur_ch = -1e18
    cur_cl = 1e18
    cur_cc = np.nan
    cum_pv = 0.0
    cum_v = 0.0
    pm_cum_pv = 0.0
    pm_cum_v = 0.0

    # Intraday session box accumulators (reset each cash day)
    box_day = -999999999
    cur_or1_h = -1e18
    cur_or1_l = 1e18
    cur_or1_cnt = 0
    cur_or2_h = -1e18
    cur_or2_l = 1e18
    cur_or2_cnt = 0
    cur_pm_or_h = -1e18
    cur_pm_or_l = 1e18
    cur_pm_or_cnt = 0
    cur_morn_h = -1e18
    cur_morn_l = 1e18
    cur_morn_cnt = 0

    # Overnight accumulators (from prior close_hr to today's open_hr)
    cur_on_h = -1e18
    cur_on_l = 1e18
    cur_on_cnt = 0
    was_in_cash = False
    froz_on_day = -999999999
    froz_on_h = np.nan
    froz_on_l = np.nan
    froz_on_ok = False

    for i in range(n):
        d = day_id[i]
        hr = o_hr[i]
        hr_f = float(hr)

        is_lunch = has_lunch and (tf_min <= 60) and (hr == lunch_hr)
        if tf_min <= 60:
            in_cash_span = (hr >= open_hr) and (hr < close_hr)
        else:
            in_cash_span = (hr_f < close_f) and ((hr_f + tf_hr) > open_f)
        is_cash = in_cash_span and (not is_lunch)

        # Finalize prior active cash session once we move past close_hr or onto a new day
        if cur_cash_cnt > 0 and ((d != cur_cash_day) or (hr >= close_hr)):
            p_ch = cur_ch
            p_cl = cur_cl
            p_cc = cur_cc
            p_co = cur_co
            has_prev_cash = True
            cur_cash_cnt = 0

        if is_cash:
            if d != box_day:
                box_day = d
                cur_or1_h = -1e18
                cur_or1_l = 1e18
                cur_or1_cnt = 0
                cur_or2_h = -1e18
                cur_or2_l = 1e18
                cur_or2_cnt = 0
                cur_pm_or_h = -1e18
                cur_pm_or_l = 1e18
                cur_pm_or_cnt = 0
                cur_morn_h = -1e18
                cur_morn_l = 1e18
                cur_morn_cnt = 0

            if cur_cash_cnt == 0 or d != cur_cash_day:
                cur_cash_day = d
                cur_co = o[i]
                cur_ch = h[i]
                cur_cl = l[i]
                cur_cc = c[i]
                cur_cash_cnt = 1
                cum_pv = 0.0
                cum_v = 0.0
                pm_cum_pv = 0.0
                pm_cum_v = 0.0
                if cur_on_cnt > 0:
                    froz_on_day = d
                    froz_on_h = cur_on_h
                    froz_on_l = cur_on_l
                    froz_on_ok = True
                else:
                    froz_on_day = d
                    froz_on_h = np.nan
                    froz_on_l = np.nan
                    froz_on_ok = False
                cur_on_cnt = 0
                cur_on_h = -1e18
                cur_on_l = 1e18
            else:
                if h[i] > cur_ch:
                    cur_ch = h[i]
                if l[i] < cur_cl:
                    cur_cl = l[i]
                cur_cc = c[i]
                cur_cash_cnt += 1

            was_in_cash = True
            v_i = vol[i] if (np.isfinite(vol[i]) and vol[i] > 1.0) else 1.0
            tp_i = (h[i] + l[i] + c[i]) / 3.0
            cum_pv += tp_i * v_i
            cum_v += v_i
            cash_vwap[i] = cum_pv / cum_v
            cash_day_open[i] = cur_co
            cash_bar_idx[i] = cur_cash_cnt - 1
            is_cash_arr[i] = True
            is_open_arr[i] = (hr >= open_hr) and (hr < open_win_end)
            is_pm = hr >= mid_hr
            is_pm_arr[i] = is_pm

            if is_pm:
                pm_cum_pv += tp_i * v_i
                pm_cum_v += v_i
                pm_vwap[i] = pm_cum_pv / pm_cum_v

            # Opening range 1h ([open_hr, open_hr + 1)) -> exposed strictly after completed
            if (hr >= open_hr) and (hr < open_hr + 1) if tf_min <= 60 else ((hr_f < open_f + 1.0) and ((hr_f + tf_hr) > open_f)):
                if h[i] > cur_or1_h:
                    cur_or1_h = h[i]
                if l[i] < cur_or1_l:
                    cur_or1_l = l[i]
                cur_or1_cnt += 1
            elif hr >= (open_hr + 1) and cur_or1_cnt > 0:
                or_h[i] = cur_or1_h
                or_l[i] = cur_or1_l
                or_ok[i] = True

            # Opening range 2h ([open_hr, open_hr + 2)) -> exposed strictly after completed
            or2_end = min(close_hr, open_hr + 2)
            if (hr >= open_hr) and (hr < or2_end) if tf_min <= 60 else ((hr_f < float(or2_end)) and ((hr_f + tf_hr) > open_f)):
                if h[i] > cur_or2_h:
                    cur_or2_h = h[i]
                if l[i] < cur_or2_l:
                    cur_or2_l = l[i]
                cur_or2_cnt += 1
            elif hr >= or2_end and cur_or2_cnt > 0:
                or2_h[i] = cur_or2_h
                or2_l[i] = cur_or2_l
                or2_ok[i] = True

            # Morning range & post-lunch afternoon OR (when applicable)
            morn_end = lunch_hr if has_lunch else mid_hr
            if hr < morn_end:
                if h[i] > cur_morn_h:
                    cur_morn_h = h[i]
                if l[i] < cur_morn_l:
                    cur_morn_l = l[i]
                cur_morn_cnt += 1
            elif hr >= mid_hr and cur_morn_cnt > 0:
                morning_h[i] = cur_morn_h
                morning_l[i] = cur_morn_l
                morning_ok[i] = True

            if has_lunch:
                pm_or_start = lunch_hr + 1
                pm_or_end = pm_or_start + 1
                if (hr >= pm_or_start) and (hr < pm_or_end) if tf_min <= 60 else ((hr_f < float(pm_or_end)) and ((hr_f + tf_hr) > float(pm_or_start))):
                    if h[i] > cur_pm_or_h:
                        cur_pm_or_h = h[i]
                    if l[i] < cur_pm_or_l:
                        cur_pm_or_l = l[i]
                    cur_pm_or_cnt += 1
                elif hr >= pm_or_end and cur_pm_or_cnt > 0:
                    pm_or_h[i] = cur_pm_or_h
                    pm_or_l[i] = cur_pm_or_l
                    pm_or_ok[i] = True

            if froz_on_ok and froz_on_day == d:
                on_h[i] = froz_on_h
                on_l[i] = froz_on_l
                on_ok[i] = True
        else:
            if is_lunch:
                is_lunch_arr[i] = True
                if froz_on_ok and froz_on_day == d:
                    on_h[i] = froz_on_h
                    on_l[i] = froz_on_l
                    on_ok[i] = True
            else:
                is_on_arr[i] = True
                if was_in_cash:
                    cur_on_h = -1e18
                    cur_on_l = 1e18
                    cur_on_cnt = 0
                    was_in_cash = False
                if cur_on_cnt == 0:
                    cur_on_h = h[i]
                    cur_on_l = l[i]
                    cur_on_cnt = 1
                else:
                    if h[i] > cur_on_h:
                        cur_on_h = h[i]
                    if l[i] < cur_on_l:
                        cur_on_l = l[i]
                    cur_on_cnt += 1
                on_run_h[i] = cur_on_h
                on_run_l[i] = cur_on_l

        if has_prev_cash:
            prev_cash_h[i] = p_ch
            prev_cash_l[i] = p_cl
            prev_cash_c[i] = p_cc
            prev_cash_o[i] = p_co
            prev_cash_valid[i] = True

    return (
        prev_cash_h, prev_cash_l, prev_cash_c, prev_cash_o, prev_cash_valid,
        cash_day_open, or_h, or_l, or_ok, or2_h, or2_l, or2_ok,
        pm_or_h, pm_or_l, pm_or_ok, morning_h, morning_l, morning_ok,
        on_h, on_l, on_ok, on_run_h, on_run_l, cash_vwap, pm_vwap,
        cash_bar_idx, is_cash_arr, is_lunch_arr, is_on_arr, is_open_arr, is_pm_arr,
    )


def compute_anchored_session_levels(
    ctx: Dict[str, Any],
    open_hr: int,
    close_hr: int,
    lunch_hr: Optional[int] = None,
) -> Dict[str, np.ndarray]:
    """
    Computes strictly causal cash-session anchor levels using only completed past
    bars (`0..i` at bar `i`, prefix-invariant zero-lookahead):
      - `prev_cash_h`, `prev_cash_l`, `prev_cash_c`, `prev_cash_o`, `prev_cash_valid`
      - `cash_day_open`, `or_h`, `or_l`, `or_ok`, `or2_h`, `or2_l`, `or2_ok`
      - `pm_or_h`, `pm_or_l`, `pm_or_ok`, `morning_h`, `morning_l`, `morning_ok`
      - `on_h`, `on_l`, `on_ok`, `on_running_h`, `on_running_l`
      - `cash_vwap`, `pm_vwap`, `cash_bar_idx`, `is_cash`, `is_lunch`, `is_overnight`,
        `is_cash_open`, `is_cash_pm`
    """
    bars = ctx.get("bars")
    o = np.asarray(ctx["o"] if "o" in ctx else bars["open"], dtype=np.float64)
    h = np.asarray(ctx["h"] if "h" in ctx else bars["high"], dtype=np.float64)
    l = np.asarray(ctx["l"] if "l" in ctx else bars["low"], dtype=np.float64)
    c = np.asarray(ctx["c"] if "c" in ctx else bars["close"], dtype=np.float64)
    n = len(c)
    tf_min = int(ctx.get("tf", 15))
    if "vol" in ctx and ctx["vol"] is not None and len(ctx["vol"]) == n:
        vol = np.asarray(ctx["vol"], dtype=np.float64)
    elif bars is not None and "vol" in bars.columns and len(bars) == n:
        vol = bars["vol"].to_numpy(np.float64)
    else:
        vol = np.ones(n, dtype=np.float64)

    o_hr, day_id = _resolve_open_hours_and_days(ctx, n, tf_min)
    l_hr = -1 if lunch_hr is None else int(lunch_hr)

    res = _anchored_session_levels_kernel(
        np.ascontiguousarray(o, dtype=np.float64),
        np.ascontiguousarray(h, dtype=np.float64),
        np.ascontiguousarray(l, dtype=np.float64),
        np.ascontiguousarray(c, dtype=np.float64),
        np.ascontiguousarray(vol, dtype=np.float64),
        np.ascontiguousarray(o_hr, dtype=np.int32),
        np.ascontiguousarray(day_id, dtype=np.int64),
        int(open_hr),
        int(close_hr),
        l_hr,
        int(tf_min),
    )
    keys = (
        "prev_cash_h", "prev_cash_l", "prev_cash_c", "prev_cash_o", "prev_cash_valid",
        "cash_day_open", "or_h", "or_l", "or_ok", "or2_h", "or2_l", "or2_ok",
        "pm_or_h", "pm_or_l", "pm_or_ok", "morning_h", "morning_l", "morning_ok",
        "on_h", "on_l", "on_ok", "on_running_h", "on_running_l", "cash_vwap", "pm_vwap",
        "cash_bar_idx", "is_cash", "is_lunch", "is_overnight", "is_cash_open", "is_cash_pm",
    )
    return dict(zip(keys, res))


# ==============================================================================
# 3. 10 Specialist Grids, Indicators & Causal Signals (`IX_01..IX_10` + `ix_classic_asym`)
# ==============================================================================
_IX_RISK_PROFILES: Tuple[Tuple[int, float], ...] = ((0, 0.0), (4, 0.75))
_IX_RSI_PERIODS: Tuple[int, ...] = (2, 3, 5)
_IX_DON_PERIODS: Tuple[int, ...] = (12, 20, 32)


def _expand_ix_grid(
    exits: Tuple[Tuple[str, float, float, int, int], ...],
    risk_profiles: Tuple[Tuple[int, float], ...] = _IX_RISK_PROFILES,
    **axes: Any,
) -> List[Dict[str, Any]]:
    grid: List[Dict[str, Any]] = []
    for row in cartesian_grid(**axes):
        for loss_cd, adv_cut in risk_profiles:
            for ex_m, sl_m, tp_m, mh, rf in exits:
                grid.append({
                    **row,
                    "loss_cd": int(loss_cd),
                    "adv_cut": float(adv_cut),
                    "exit_mode": ex_m,
                    "sl_m": float(sl_m),
                    "tp_m": float(tp_m),
                    "max_hold": int(mh),
                    "atr_max": 1.95,
                    "roll_flat": int(rf),
                })
    return grid


def _build_classic_asym_grid(fam: str, symbol: str) -> List[Dict[str, Any]]:
    """Builds streamlined asymmetric `CM_*` grid anchored to `INDEX_SESSION_ANCHORS`."""
    base_grid = build_multiasset_family_grid(fam)
    # Deduplicate core entry variations across up to 2 representative exit sets, then cross with Index controls
    seen_core: set[str] = set()
    core_entries: List[Dict[str, Any]] = []
    for row in base_grid:
        if "sess" in row and row["sess"] != "all_clean":
            continue
        if fam == "CM_01" and tuple(row.get("pit_win", ())) != (7, 10):
            continue
        ck = json.dumps(
            {k: v for k, v in row.items() if k not in ("exit_mode", "sl_m", "tp_m", "max_hold", "roll_flat", "sess", "pit_win")},
            sort_keys=True,
        )
        if ck not in seen_core:
            seen_core.add(ck)
            core_entries.append(row)
        if len(core_entries) >= 8:
            break

    exits = (
        ("be_ratchet", 1.5, 3.2, 22, 0),
        ("chandelier_15", 1.6, 3.8, 28, -1),
        ("tp_time", 1.4, 3.0, 18, 0),
        ("ind_exit", 1.5, 3.2, 20, 0),
    )
    sess_opts = ("cash_full", "cash_open", "cash_pm", "all")
    dir_opts = ("both", "long_only", "short_only")
    grid: List[Dict[str, Any]] = []
    for base in core_entries:
        b_clean = {k: v for k, v in base.items() if k not in ("exit_mode", "sl_m", "tp_m", "max_hold", "roll_flat")}
        if fam == "CM_01":
            b_clean["pit_win"] = (0, 23)
        elif "sess" in b_clean:
            b_clean["sess"] = "all_clean"
        for ix_sess in sess_opts:
            for dir_mode in dir_opts:
                for loss_cd, adv_cut in _IX_RISK_PROFILES:
                    for ex_m, sl_m, tp_m, mh, rf in exits:
                        grid.append({
                            **b_clean,
                            "ix_sess": ix_sess,
                            "dir_mode": dir_mode,
                            "loss_cd": int(loss_cd),
                            "adv_cut": float(adv_cut),
                            "exit_mode": ex_m,
                            "sl_m": float(sl_m),
                            "tp_m": float(tp_m),
                            "max_hold": int(mh),
                            "atr_max": 1.95,
                            "roll_flat": int(rf),
                        })
    return grid


def _build_asym_htf_fallback_grid(
    fam: str,
    symbol: str,
    dir_modes: Optional[Tuple[str, ...]] = None,
) -> List[Dict[str, Any]]:
    """Builds asymmetric HTF grid anchored to `INDEX_SESSION_ANCHORS` for extra `BASE_FAMILY_NAMES`."""
    base_grid = build_multiasset_family_grid(fam)
    has_all_clean = any(row.get("sess") == "all_clean" for row in base_grid)
    seen_core: set[str] = set()
    core_entries: List[Dict[str, Any]] = []
    for row in base_grid:
        if has_all_clean and "sess" in row and row["sess"] != "all_clean":
            continue
        ck = json.dumps(
            {
                k: v
                for k, v in row.items()
                if k not in ("exit_mode", "sl_m", "tp_m", "max_hold", "roll_flat", "sess")
            },
            sort_keys=True,
        )
        if ck not in seen_core:
            seen_core.add(ck)
            core_entries.append(row)
        if len(core_entries) >= 8:
            break

    exits = (
        ("be_ratchet", 1.5, 3.2, 20, -1),
        ("chandelier_15", 1.6, 3.8, 24, -1),
        ("tp_time", 1.4, 3.0, 16, 0),
        ("ind_exit", 1.5, 3.2, 18, -1),
    )
    sess_opts = ("cash_full", "cash_open", "cash_pm", "all")
    dir_opts = dir_modes or ("both", "long_only", "short_only")
    grid: List[Dict[str, Any]] = []
    for base in core_entries:
        b_clean = {k: v for k, v in base.items() if k not in ("exit_mode", "sl_m", "tp_m", "max_hold", "roll_flat")}
        if "sess" in b_clean:
            b_clean["sess"] = "all_clean"
        for ix_sess in sess_opts:
            for dir_mode in dir_opts:
                for loss_cd, adv_cut in _IX_RISK_PROFILES:
                    for ex_m, sl_m, tp_m, mh, rf in exits:
                        grid.append({
                            **b_clean,
                            "ix_sess": ix_sess,
                            "dir_mode": dir_mode,
                            "loss_cd": int(loss_cd),
                            "adv_cut": float(adv_cut),
                            "exit_mode": ex_m,
                            "sl_m": float(sl_m),
                            "tp_m": float(tp_m),
                            "max_hold": int(mh),
                            "atr_max": float(b_clean.get("atr_max", 1.95)),
                            "roll_flat": int(rf),
                        })
    return grid


def build_index_family_grid(
    family: str,
    symbol: str = "SPXUSD",
    dir_modes: Optional[Sequence[str]] = None,
) -> List[Dict[str, Any]]:
    """Returns parameter search grid for `IX_01..IX_20`, Wave 3 HTF, `CM_*`, and fallback families."""
    sym = validate_index_symbol(symbol)
    fam = str(family).strip().upper()
    dm_override = tuple(str(d).strip().lower() for d in dir_modes) if dir_modes else None

    if fam == "IX_01":
        or_opts = ("or1", "or2", "both_am_pm") if INDEX_SESSION_ANCHORS[sym]["lunch_hr"] is not None else ("or1", "or2")
        grid = _expand_ix_grid(
            (
                ("be_ratchet", 1.4, 3.0, 18, 0),
                ("chandelier_15", 1.5, 3.6, 24, 0),
                ("tp_time", 1.3, 2.8, 14, 0),
                ("ind_exit", 1.4, 3.0, 18, 0),
            ),
            or_kind=or_opts,
            max_box_atr=(2.0, 3.2),
            er_min=(0.14, 0.24),
            htf_mode=("guard", "strict"),
            dir_mode=dm_override or ("both", "long_only"),
        )
    elif fam == "IX_02":
        grid = _expand_ix_grid(
            (
                ("be_ratchet", 1.4, 3.0, 18, 0),
                ("tp_time", 1.3, 2.8, 14, 0),
                ("ratchet_stale", 1.4, 2.8, 16, 0),
                ("ind_exit", 1.4, 3.0, 16, 0),
            ),
            mode=("on_break_drive", "gap_go"),
            gap_th=(0.20, 0.55),
            sess=("cash_open", "cash_full"),
            htf_flt=(0, 1),
            dir_mode=dm_override or ("both", "long_only", "short_only"),
        )
    elif fam == "IX_03":
        grid = _expand_ix_grid(
            (
                ("be_ratchet", 1.4, 3.0, 20, 0),
                ("chandelier_15", 1.5, 3.6, 26, 0),
                ("ind_exit", 1.4, 2.8, 18, 0),
                ("tp_time", 1.4, 3.0, 16, 0),
            ),
            sess=("cash_full", "cash_pm"),
            pb_k=(0.0, 0.30),
            adx_min=(14.0, 20.0),
            dir_mode=dm_override or ("both", "long_only"),
        )
    elif fam == "IX_04":
        grid = _expand_ix_grid(
            (
                ("be_ratchet", 1.5, 3.2, 20, 0),
                ("chandelier_15", 1.5, 3.8, 26, -1),
                ("tp_time", 1.4, 2.8, 16, 0),
                ("ind_exit", 1.4, 3.0, 18, 0),
            ),
            mode=("break_cont", "sweep_reclaim"),
            sess=("cash_open", "cash_full"),
            er_min=(0.12, 0.22),
            dir_mode=dm_override or ("both", "long_only", "short_only"),
        )
    elif fam == "IX_05":
        grid = _expand_ix_grid(
            (
                ("be_ratchet", 1.4, 3.0, 18, 0),
                ("tp_time", 1.3, 2.8, 14, 0),
                ("chandelier_15", 1.5, 3.6, 22, 0),
                ("ind_exit", 1.4, 2.8, 16, 0),
            ),
            mode=("morning_break", "pm_orb_expand"),
            max_rng_atr=(2.8, 4.8),
            adx_min=(12.0, 18.0),
            dir_mode=dm_override or ("both", "long_only"),
        )
    elif fam == "IX_06":
        grid = _expand_ix_grid(
            (
                ("ind_exit", 1.5, 3.2, 18, -1),
                ("be_ratchet", 1.5, 3.4, 20, -1),
                ("tp_time", 1.4, 3.0, 16, 0),
                ("ratchet_stale", 1.5, 3.0, 18, 0),
            ),
            rsi_p=_IX_RSI_PERIODS,
            rsi_th=(12.0, 22.0),
            flush_bars=(1, 2),
            reg_flt=("d1_guard", "ema100"),
            sess=("cash_full", "all"),
            dir_mode=dm_override or ("long_only", "both"),
        )
    elif fam == "IX_07":
        grid = _expand_ix_grid(
            (
                ("chandelier_15", 1.5, 3.8, 28, -1),
                ("chandelier_22", 1.8, 4.6, 40, -1),
                ("be_ratchet", 1.6, 3.6, 26, -1),
                ("ind_exit", 1.5, 3.4, 24, -1),
            ),
            sqz_th=(0.80, 0.94),
            don_p=_IX_DON_PERIODS,
            adx_min=(13.0, 19.0),
            sess=("cash_full", "all"),
            dir_mode=dm_override or ("both", "long_only"),
        )
    elif fam == "IX_08":
        grid = _expand_ix_grid(
            (
                ("ind_exit", 1.4, 2.8, 16, 0),
                ("be_ratchet", 1.4, 3.0, 18, 0),
                ("ratchet_stale", 1.4, 2.8, 16, 0),
                ("tp_time", 1.4, 2.8, 14, 0),
            ),
            anchor=("cash_vwap", "ema21"),
            z_th=(1.20, 1.80),
            h4_adx_max=(26.0, 34.0),
            sess=("cash_full", "cash_pm", "all"),
            dir_mode=dm_override or ("both", "long_only"),
        )
    elif fam == "IX_09":
        grid = _expand_ix_grid(
            (
                ("be_ratchet", 1.5, 3.2, 22, -1),
                ("ind_exit", 1.4, 3.0, 20, -1),
                ("ratchet_stale", 1.4, 2.8, 18, 0),
                ("tp_time", 1.5, 3.2, 22, -1),
            ),
            mode=("wk_open_sweep", "cash_on_sweep"),
            sweep_k=(0.10, 0.35),
            sess=("cash_open", "cash_full", "all"),
            dir_mode=dm_override or ("both", "long_only", "short_only"),
        )
    elif fam == "IX_10":
        grid = _expand_ix_grid(
            (
                ("chandelier_15", 1.5, 3.8, 24, -1),
                ("be_ratchet", 1.5, 3.4, 22, -1),
                ("ind_exit", 1.4, 3.0, 18, 0),
                ("tp_time", 1.4, 3.2, 18, 0),
            ),
            mode=("breakdown", "bear_rally_reject"),
            don_p=(12, 20),
            adx_min=(15.0, 22.0),
            sess=("cash_full", "cash_open", "all"),
            dir_mode=("short_only",),
        )
    elif fam in WAVE3_FAMILY_NAMES:
        grid = build_wave3_family_grid(fam, symbol=sym, dir_modes=dm_override)
    elif fam in WAVE4_FAMILY_NAMES:
        grid = build_wave4_family_grid(fam, symbol=sym, dir_modes=dm_override)
    elif fam in WAVE5_FAMILY_NAMES:
        grid = build_wave5_family_grid(fam, symbol=sym, dir_modes=dm_override)
    elif fam in WAVE6_FAMILY_NAMES:
        grid = build_wave6_family_grid(fam, symbol=sym, dir_modes=dm_override)
    elif fam in WAVE7_FAMILY_NAMES:
        grid = build_wave7_family_grid(fam, symbol=sym, dir_modes=dm_override)
    elif fam in INDEX_CLASSIC_ASYM_FAMILIES:
        grid = _build_classic_asym_grid(fam, sym)
    elif fam in EXTRA_HTF_STRUCT_FAMILIES:
        grid = _build_asym_htf_fallback_grid(fam, sym, dir_modes=dm_override)
    else:
        grid = build_multiasset_family_grid(fam)
    return grid


def precompute_index_indicators(family: str, ctx: Dict[str, Any]) -> Dict[str, Any]:
    """
    Precomputes causal indicators for `IX_01..IX_25`, Wave 3 HTF families,
    `ix_classic_asym` `CM_*`, and standard multi-asset/base families on `ctx`.
    """
    fam = str(family).strip().upper()
    sym = str(ctx.get("symbol", "SPXUSD")).strip().upper()

    if fam in WAVE3_FAMILY_NAMES:
        return precompute_wave3_indicators(fam, ctx)
    if fam in WAVE4_FAMILY_NAMES:
        return precompute_wave4_indicators(fam, ctx)
    if fam in WAVE5_FAMILY_NAMES:
        return precompute_wave5_indicators(fam, ctx)
    if fam in WAVE6_FAMILY_NAMES:
        return precompute_wave6_indicators(fam, ctx)
    if fam in WAVE7_FAMILY_NAMES:
        return precompute_wave7_indicators(fam, ctx)

    if fam not in _IX_SIGNAL_MAP:
        ind = precompute_multiasset_indicators(fam, ctx)
        # Ensure D1 regime masks and timestamp/bars refs are present
        n = int(ind["n"])
        for k in ("d1_bull", "d1_bear", "d1_not_runaway_bear", "d1_not_runaway_bull"):
            if k not in ind:
                ind[k] = np.asarray(ctx.get(k, np.ones(n, dtype=bool)), dtype=bool)
        return ind

    ind = precompute_multiasset_indicators("TA_03", ctx)
    n = int(ind["n"])
    o, h, l, c = ind["o"], ind["h"], ind["l"], ind["c"]
    atr14 = ind["atr14"]

    for k in ("d1_bull", "d1_bear", "d1_not_runaway_bear", "d1_not_runaway_bull"):
        ind[k] = np.asarray(ctx.get(k, np.ones(n, dtype=bool)), dtype=bool)
    ind["c_dow"] = np.asarray(
        ctx.get("c_dow", ctx["bars"].index.dayofweek.to_numpy(np.int8) if "bars" in ctx else np.zeros(n, dtype=np.int8)),
        dtype=np.int8,
    )
    if "cm" in ctx:
        ind["cm"] = ctx["cm"]
    elif "bars" in ctx and "close_time_ms" in ctx["bars"]:
        ind["cm"] = ctx["bars"]["close_time_ms"].to_numpy(np.int64)

    anchor = INDEX_SESSION_ANCHORS.get(sym, INDEX_SESSION_ANCHORS["SPXUSD"])
    lvl = compute_anchored_session_levels(
        ctx,
        open_hr=int(anchor["open_hr"]),
        close_hr=int(anchor["close_hr"]),
        lunch_hr=anchor.get("lunch_hr"),
    )
    ind.update(lvl)

    if fam in ("IX_01", "IX_02", "IX_03", "IX_04", "IX_05"):
        ind["ix_e16"] = ema(c, 16)
    if fam in ("IX_03", "IX_05", "IX_07", "IX_10"):
        ind["ix_adx14"] = adx(h, l, c, 14)
    if fam in ("IX_03", "IX_08"):
        ind["ix_e21"] = ema(c, 21)
    if fam == "IX_03":
        ind["ix_e55"] = ema(c, 55)
    if fam == "IX_06":
        for rp in _IX_RSI_PERIODS:
            ind[f"ix_wrsi_{rp}"] = causal_wilder_rsi(c, rp)
        ind["ix_e5"] = ema(c, 5)
        ind["ix_e100"] = ema(c, 100)
        ind["ix_pc2"] = shift_past(c, 2)
    if fam == "IX_07":
        gk16 = garman_klass_vol(o, h, l, c, 16)
        gk_sma64 = sma(gk16, 64)
        valid_gk = np.isfinite(gk16) & np.isfinite(gk_sma64) & (gk_sma64 > 0.0)
        gk_ratio = np.where(valid_gk, gk16 / np.maximum(gk_sma64, 1e-12), np.nan)
        ind["ix_gk_ratio"] = gk_ratio
        ind["ix_pgk_ratio"] = shift_past(gk_ratio, 1)
        ind["ix_e21"] = ema(c, 21)
        for dp in _IX_DON_PERIODS:
            dh, dl = donchian_prev(h, l, dp)
            ind[f"ix_dh_{dp}"] = dh
            ind[f"ix_dl_{dp}"] = dl
    if fam == "IX_08":
        denom = np.maximum(atr14, 1e-12)
        z_vw = (c - ind["cash_vwap"]) / denom
        z_e21 = (c - ind["ix_e21"]) / denom
        ind["ix_z_vw"] = z_vw
        ind["ix_pz_vw"] = shift_past(z_vw, 1)
        ind["ix_z_e21"] = z_e21
        ind["ix_pz_e21"] = shift_past(z_e21, 1)
    if fam == "IX_09":
        ind["ix_wk_open"] = weekly_open_series(o, ind["c_dow"], ind.get("cm"))
        ind["ix_e16"] = ema(c, 16)
    if fam == "IX_10":
        ind["ix_e20"] = ema(c, 20)
        ind["ix_e50"] = ema(c, 50)
        for dp in (12, 20):
            _, dl = donchian_prev(h, l, dp)
            ind[f"ix_dl_{dp}"] = dl

    return ind


def _default_dir_mode(family: str) -> str:
    fam = str(family).strip().upper()
    if fam == "IX_10":
        return "short_only"
    if fam == "IX_28":
        return "long_only"
    return "both"


def _apply_dir_mode(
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
    raise ValueError(f"Invalid dir_mode={dir_mode!r}; expected {VALID_DIR_MODES}")


def _signals_ix01(ind: Dict[str, Any], params: Dict[str, Any], base: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    c, ibs, pc = ind["c"], ind["ibs"], ind["prev_c"]
    atr14, br = ind["atr14"], ind["body_ratio"]
    sym = str(ind.get("symbol", "SPXUSD")).upper()
    tf_min = int(ind["tf"])
    or_kind = str(params["or_kind"])

    if or_kind == "or2":
        bh, bl, bok = ind["or2_h"], ind["or2_l"], ind["or2_ok"]
        sess_ok = index_session_mask(ind["o_hr"], sym, "cash_full", tf_min)
    elif or_kind == "both_am_pm":
        pm_ok = ind["pm_or_ok"] & ind["is_cash_pm"]
        bh = np.where(pm_ok, ind["pm_or_h"], ind["or_h"])
        bl = np.where(pm_ok, ind["pm_or_l"], ind["or_l"])
        bok = pm_ok | ind["or_ok"]
        sess_ok = index_session_mask(ind["o_hr"], sym, "cash_full", tf_min)
    else:
        bh, bl, bok = ind["or_h"], ind["or_l"], ind["or_ok"]
        sess_ok = index_session_mask(ind["o_hr"], sym, "cash_full", tf_min)

    box_rng = bh - bl
    rng_ok = bok & np.isfinite(box_rng) & (box_rng >= 0.20 * atr14) & (box_rng <= float(params["max_box_atr"]) * atr14)
    er_ok = ind["er20"] >= float(params["er_min"])
    htf_l = ind["h4_bull"] if params["htf_mode"] == "strict" else ind["h4_not_strong_bear"]
    htf_s = ind["h4_bear"] if params["htf_mode"] == "strict" else ind["h4_not_strong_bull"]

    sig_l = base & sess_ok & rng_ok & er_ok & (br >= 0.35) & np.isfinite(pc) & (pc <= bh) & (c > bh) & (ibs >= 0.54) & htf_l
    sig_s = base & sess_ok & rng_ok & er_ok & (br >= 0.35) & np.isfinite(pc) & (pc >= bl) & (c < bl) & (ibs <= 0.46) & htf_s
    e16 = ind["ix_e16"]
    el = (np.isfinite(e16) & (c < e16)).astype(np.uint8)
    exs = (np.isfinite(e16) & (c > e16)).astype(np.uint8)
    return sig_l, sig_s, el, exs


def _signals_ix02(ind: Dict[str, Any], params: Dict[str, Any], base: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    o, c, ibs, pc = ind["o"], ind["c"], ind["ibs"], ind["prev_c"]
    atr14, br = ind["atr14"], ind["body_ratio"]
    sym = str(ind.get("symbol", "SPXUSD")).upper()
    tf_min = int(ind["tf"])
    sess_ok = index_session_mask(ind["o_hr"], sym, str(params["sess"]), tf_min)

    gap_th = float(params["gap_th"])
    p_cc = ind["prev_cash_c"]
    p_ok = ind["prev_cash_valid"]
    c_open = ind["cash_day_open"]
    gap_atr = (c_open - p_cc) / np.maximum(atr14, 1e-12)
    htf_l = ind["h4_bull"] if int(params["htf_flt"]) == 1 else ind["h4_not_strong_bear"]
    htf_s = ind["h4_bear"] if int(params["htf_flt"]) == 1 else ind["h4_not_strong_bull"]

    if params["mode"] == "on_break_drive":
        on_h, on_l, on_ok = ind["on_h"], ind["on_l"], ind["on_ok"]
        brk_l = on_ok & np.isfinite(pc) & (pc <= on_h) & (c > on_h)
        brk_s = on_ok & np.isfinite(pc) & (pc >= on_l) & (c < on_l)
        drv_l = on_ok & p_ok & np.isfinite(gap_atr) & (gap_atr >= gap_th) & (c > on_h)
        drv_s = on_ok & p_ok & np.isfinite(gap_atr) & (gap_atr <= -gap_th) & (c < on_l)
        sig_l = base & sess_ok & (brk_l | drv_l) & (c > o) & (ibs >= 0.54) & (br >= 0.38) & htf_l
        sig_s = base & sess_ok & (brk_s | drv_s) & (c < o) & (ibs <= 0.46) & (br >= 0.38) & htf_s
    else:
        sig_l = base & sess_ok & p_ok & np.isfinite(gap_atr) & (gap_atr >= gap_th) & np.isfinite(c_open) & (c > c_open) & (c > p_cc) & (c > o) & (ibs >= 0.55) & (br >= 0.40) & htf_l
        sig_s = base & sess_ok & p_ok & np.isfinite(gap_atr) & (gap_atr <= -gap_th) & np.isfinite(c_open) & (c < c_open) & (c < p_cc) & (c < o) & (ibs <= 0.45) & (br >= 0.40) & htf_s

    e16 = ind["ix_e16"]
    el = (np.isfinite(e16) & (c < e16)).astype(np.uint8)
    exs = (np.isfinite(e16) & (c > e16)).astype(np.uint8)
    return sig_l, sig_s, el, exs


def _signals_ix03(ind: Dict[str, Any], params: Dict[str, Any], base: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    o, h, l, c, ibs = ind["o"], ind["h"], ind["l"], ind["c"], ind["ibs"]
    atr14, vw = ind["atr14"], ind["cash_vwap"]
    e21, adx14 = ind["ix_e21"], ind["ix_adx14"]
    sym = str(ind.get("symbol", "SPXUSD")).upper()
    tf_min = int(ind["tf"])
    sess_ok = index_session_mask(ind["o_hr"], sym, str(params["sess"]), tf_min)
    adx_ok = np.isfinite(adx14) & (adx14 >= float(params["adx_min"]))
    pb_k = float(params["pb_k"])

    vw_ok = np.isfinite(vw) & np.isfinite(e21)
    sig_l = base & sess_ok & vw_ok & adx_ok & ind["h4_bull"] & (c > e21) & (l <= vw + pb_k * atr14) & (c > vw) & (c > o) & (ibs >= 0.54)
    sig_s = base & sess_ok & vw_ok & adx_ok & ind["h4_bear"] & (c < e21) & (h >= vw - pb_k * atr14) & (c < vw) & (c < o) & (ibs <= 0.46)
    el = (np.isfinite(vw) & (c < vw)).astype(np.uint8)
    exs = (np.isfinite(vw) & (c > vw)).astype(np.uint8)
    return sig_l, sig_s, el, exs


def _signals_ix04(ind: Dict[str, Any], params: Dict[str, Any], base: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    o, h, l, c, ibs, pc = ind["o"], ind["h"], ind["l"], ind["c"], ind["ibs"], ind["prev_c"]
    ph, pl, pok = ind["prev_cash_h"], ind["prev_cash_l"], ind["prev_cash_valid"]
    sym = str(ind.get("symbol", "SPXUSD")).upper()
    tf_min = int(ind["tf"])
    sess_ok = index_session_mask(ind["o_hr"], sym, str(params["sess"]), tf_min)
    er_min = float(params["er_min"])

    if params["mode"] == "break_cont":
        er_ok = ind["er20"] >= er_min
        sig_l = base & sess_ok & pok & er_ok & np.isfinite(pc) & (pc <= ph) & (c > ph) & (ibs >= 0.54) & ind["h4_not_strong_bear"]
        sig_s = base & sess_ok & pok & er_ok & np.isfinite(pc) & (pc >= pl) & (c < pl) & (ibs <= 0.46) & ind["h4_not_strong_bull"]
    else:
        er_ok = ind["er20"] >= (er_min * 0.5)
        sig_l = base & sess_ok & pok & er_ok & (l < pl) & (c > pl) & (c > o) & (ibs >= 0.54) & ind["h4_not_strong_bear"]
        sig_s = base & sess_ok & pok & er_ok & (h > ph) & (c < ph) & (c < o) & (ibs <= 0.46) & ind["h4_not_strong_bull"]

    e16 = ind["ix_e16"]
    el = (np.isfinite(e16) & (c < e16)).astype(np.uint8)
    exs = (np.isfinite(e16) & (c > e16)).astype(np.uint8)
    return sig_l, sig_s, el, exs


def _signals_ix05(ind: Dict[str, Any], params: Dict[str, Any], base: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    o, c, ibs, pc = ind["o"], ind["c"], ind["ibs"], ind["prev_c"]
    atr14, adx14 = ind["atr14"], ind["ix_adx14"]
    sym = str(ind.get("symbol", "SPXUSD")).upper()
    tf_min = int(ind["tf"])
    sess_ok = index_session_mask(ind["o_hr"], sym, "cash_pm", tf_min)

    if params["mode"] == "pm_orb_expand":
        has_pm_or = ind["pm_or_ok"]
        lvl_h = np.where(has_pm_or, ind["pm_or_h"], ind["morning_h"])
        lvl_l = np.where(has_pm_or, ind["pm_or_l"], ind["morning_l"])
        lvl_ok = has_pm_or | ind["morning_ok"]
    else:
        lvl_h, lvl_l, lvl_ok = ind["morning_h"], ind["morning_l"], ind["morning_ok"]

    rng_lvl = lvl_h - lvl_l
    rng_ok = lvl_ok & np.isfinite(rng_lvl) & (rng_lvl > 0.20 * atr14) & (rng_lvl <= float(params["max_rng_atr"]) * atr14)
    adx_ok = np.isfinite(adx14) & (adx14 >= float(params["adx_min"]))
    sig_l = base & sess_ok & rng_ok & adx_ok & np.isfinite(pc) & (pc <= lvl_h) & (c > lvl_h) & (c > o) & (ibs >= 0.54) & ind["h4_not_strong_bear"]
    sig_s = base & sess_ok & rng_ok & adx_ok & np.isfinite(pc) & (pc >= lvl_l) & (c < lvl_l) & (c < o) & (ibs <= 0.46) & ind["h4_not_strong_bull"]
    e16 = ind["ix_e16"]
    el = (np.isfinite(e16) & (c < e16)).astype(np.uint8)
    exs = (np.isfinite(e16) & (c > e16)).astype(np.uint8)
    return sig_l, sig_s, el, exs


def _signals_ix06(ind: Dict[str, Any], params: Dict[str, Any], base: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    c, pc, pc2 = ind["c"], ind["prev_c"], ind["ix_pc2"]
    e5, e100 = ind["ix_e5"], ind["ix_e100"]
    rp = int(params["rsi_p"])
    r_th = float(params["rsi_th"])
    r_val = ind[f"ix_wrsi_{rp}"]
    sym = str(ind.get("symbol", "SPXUSD")).upper()
    tf_min = int(ind["tf"])
    sess_ok = index_session_mask(ind["o_hr"], sym, str(params["sess"]), tf_min)

    if int(params["flush_bars"]) >= 2:
        flush_l = np.isfinite(pc) & np.isfinite(pc2) & (c < pc) & (pc < pc2)
        flush_s = np.isfinite(pc) & np.isfinite(pc2) & (c > pc) & (pc > pc2)
    else:
        flush_l = np.isfinite(pc) & (c < pc)
        flush_s = np.isfinite(pc) & (c > pc)

    if params["reg_flt"] == "ema100":
        reg_l = np.isfinite(e100) & (c > e100)
        reg_s = np.isfinite(e100) & (c < e100)
    else:
        reg_l = ind["d1_not_runaway_bear"] & ind["h4_not_strong_bear"]
        reg_s = ind["d1_not_runaway_bull"] & ind["h4_not_strong_bull"]

    sig_l = base & sess_ok & reg_l & np.isfinite(r_val) & np.isfinite(e5) & (r_val <= r_th) & flush_l & (c < e5)
    sig_s = base & sess_ok & reg_s & np.isfinite(r_val) & np.isfinite(e5) & (r_val >= (100.0 - r_th)) & flush_s & (c > e5)
    el = (np.isfinite(e5) & ((c >= e5) | (np.isfinite(r_val) & (r_val >= 65.0)))).astype(np.uint8)
    exs = (np.isfinite(e5) & ((c <= e5) | (np.isfinite(r_val) & (r_val <= 35.0)))).astype(np.uint8)
    return sig_l, sig_s, el, exs


def _signals_ix07(ind: Dict[str, Any], params: Dict[str, Any], base: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    c, ibs, pc = ind["c"], ind["ibs"], ind["prev_c"]
    gkr, pgkr = ind["ix_gk_ratio"], ind["ix_pgk_ratio"]
    adx14, e21 = ind["ix_adx14"], ind["ix_e21"]
    sqz_th = float(params["sqz_th"])
    dp = int(params["don_p"])
    dh, dl = ind[f"ix_dh_{dp}"], ind[f"ix_dl_{dp}"]
    sym = str(ind.get("symbol", "SPXUSD")).upper()
    tf_min = int(ind["tf"])
    sess_ok = index_session_mask(ind["o_hr"], sym, str(params["sess"]), tf_min)

    sqz_ok = ((np.isfinite(gkr) & (gkr <= sqz_th)) | (np.isfinite(pgkr) & (pgkr <= sqz_th))) & (ind["atr_rel"] <= 1.25)
    adx_ok = np.isfinite(adx14) & (adx14 >= float(params["adx_min"])) & (ind["body_ratio"] >= 0.40)

    sig_l = base & sess_ok & sqz_ok & adx_ok & np.isfinite(dh) & np.isfinite(pc) & (pc <= dh) & (c > dh) & (ibs >= 0.54) & ind["h4_bull"]
    sig_s = base & sess_ok & sqz_ok & adx_ok & np.isfinite(dl) & np.isfinite(pc) & (pc >= dl) & (c < dl) & (ibs <= 0.46) & ind["h4_bear"]
    el = (np.isfinite(e21) & (c < e21)).astype(np.uint8)
    exs = (np.isfinite(e21) & (c > e21)).astype(np.uint8)
    return sig_l, sig_s, el, exs


def _signals_ix08(ind: Dict[str, Any], params: Dict[str, Any], base: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    o, c, ibs = ind["o"], ind["c"], ind["ibs"]
    sym = str(ind.get("symbol", "SPXUSD")).upper()
    tf_min = int(ind["tf"])
    sess_ok = index_session_mask(ind["o_hr"], sym, str(params["sess"]), tf_min)
    h4_adx = ind["h4_adx14"]
    adx_cap = np.isfinite(h4_adx) & (h4_adx <= float(params["h4_adx_max"]))
    z_th = float(params["z_th"])

    if params["anchor"] == "cash_vwap":
        anchor_px, z, pz = ind["cash_vwap"], ind["ix_z_vw"], ind["ix_pz_vw"]
    else:
        anchor_px, z, pz = ind["ix_e21"], ind["ix_z_e21"], ind["ix_pz_e21"]

    sig_l = base & sess_ok & adx_cap & np.isfinite(pz) & np.isfinite(z) & (pz <= -z_th) & (z > pz) & (c > o) & (ibs >= 0.54) & ind["h4_not_strong_bear"]
    sig_s = base & sess_ok & adx_cap & np.isfinite(pz) & np.isfinite(z) & (pz >= z_th) & (z < pz) & (c < o) & (ibs <= 0.46) & ind["h4_not_strong_bull"]
    el = (np.isfinite(anchor_px) & (c >= anchor_px)).astype(np.uint8)
    exs = (np.isfinite(anchor_px) & (c <= anchor_px)).astype(np.uint8)
    return sig_l, sig_s, el, exs


def _signals_ix09(ind: Dict[str, Any], params: Dict[str, Any], base: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    o, h, l, c, ibs, atr14 = ind["o"], ind["h"], ind["l"], ind["c"], ind["ibs"], ind["atr14"]
    sym = str(ind.get("symbol", "SPXUSD")).upper()
    tf_min = int(ind["tf"])
    sess_ok = index_session_mask(ind["o_hr"], sym, str(params["sess"]), tf_min)
    sw_k = float(params["sweep_k"])

    if params["mode"] == "wk_open_sweep":
        ref_h = ind["ix_wk_open"]
        ref_l = ind["ix_wk_open"]
        ref_ok = np.isfinite(ref_h)
    else:
        on_ok = ind["on_ok"]
        c_open = ind["cash_day_open"]
        ref_h = np.where(on_ok, ind["on_h"], c_open)
        ref_l = np.where(on_ok, ind["on_l"], c_open)
        ref_ok = np.isfinite(ref_h) & np.isfinite(ref_l)

    sig_l = base & sess_ok & ref_ok & (l < ref_l - sw_k * atr14) & (c > ref_l) & (c > o) & (ibs >= 0.54) & ind["h4_not_strong_bear"]
    sig_s = base & sess_ok & ref_ok & (h > ref_h + sw_k * atr14) & (c < ref_h) & (c < o) & (ibs <= 0.46) & ind["h4_not_strong_bull"]
    e16 = ind["ix_e16"]
    el = (np.isfinite(e16) & (c >= e16)).astype(np.uint8)
    exs = (np.isfinite(e16) & (c <= e16)).astype(np.uint8)
    return sig_l, sig_s, el, exs


def _signals_ix10(ind: Dict[str, Any], params: Dict[str, Any], base: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    o, h, c, ibs, pc = ind["o"], ind["h"], ind["c"], ind["ibs"], ind["prev_c"]
    atr14, adx14 = ind["atr14"], ind["ix_adx14"]
    e20, e50 = ind["ix_e20"], ind["ix_e50"]
    sym = str(ind.get("symbol", "SPXUSD")).upper()
    tf_min = int(ind["tf"])
    sess_ok = index_session_mask(ind["o_hr"], sym, str(params["sess"]), tf_min)

    bear_reg = ind["h4_bear"] & ind["d1_bear"] & np.isfinite(adx14) & (adx14 >= float(params["adx_min"]))
    if params["mode"] == "breakdown":
        dl = ind[f"ix_dl_{int(params['don_p'])}"]
        sig_s = base & sess_ok & bear_reg & np.isfinite(dl) & np.isfinite(pc) & (pc >= dl) & (c < dl) & (c < o) & (ibs <= 0.45) & (ind["body_ratio"] >= 0.38)
    else:
        sig_s = base & sess_ok & bear_reg & np.isfinite(e20) & np.isfinite(e50) & (e20 < e50) & (h >= e20 - 0.25 * atr14) & (c < e20) & (c < o) & (ibs <= 0.45)

    sig_l = np.zeros(len(c), dtype=bool)
    el = np.zeros(len(c), dtype=np.uint8)
    exs = (np.isfinite(e20) & (c > e20)).astype(np.uint8)
    return sig_l, sig_s, el, exs


_IX_SIGNAL_MAP = {
    "IX_01": _signals_ix01,
    "IX_02": _signals_ix02,
    "IX_03": _signals_ix03,
    "IX_04": _signals_ix04,
    "IX_05": _signals_ix05,
    "IX_06": _signals_ix06,
    "IX_07": _signals_ix07,
    "IX_08": _signals_ix08,
    "IX_09": _signals_ix09,
    "IX_10": _signals_ix10,
}


def compute_index_raw_entries(
    family: str,
    ind: Dict[str, Any],
    params: Dict[str, Any],
    max_sp: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """
    Computes strictly causal raw entry signals `(es, el, ex_s, cnt)` for `IX_01..IX_25`,
    Wave 3 HTF families, and `CM_*` / `BASE_FAMILY_NAMES` (`ix_sess` + `dir_mode`).
    """
    fam = str(family).strip().upper()
    if fam in WAVE3_FAMILY_NAMES:
        return compute_wave3_raw_entries(fam, ind, params, max_sp)
    if fam in WAVE4_FAMILY_NAMES:
        return compute_wave4_raw_entries(fam, ind, params, max_sp)
    if fam in WAVE5_FAMILY_NAMES:
        return compute_wave5_raw_entries(fam, ind, params, max_sp)
    if fam in WAVE6_FAMILY_NAMES:
        return compute_wave6_raw_entries(fam, ind, params, max_sp)
    if fam in WAVE7_FAMILY_NAMES:
        return compute_wave7_raw_entries(fam, ind, params, max_sp)

    sym = validate_index_symbol(str(ind.get("symbol", "SPXUSD")))
    spec = get_index_asset_spec(sym)
    max_sl_p = float(spec["max_sl_pips"])
    n = int(ind["n"])

    if fam in _IX_SIGNAL_MAP:
        sp = ind["sp"]
        atr14_p = ind["atr14_pips"]
        amax = float(params.get("atr_max", 1.95))
        sl_m_f = float(params.get("sl_m", 1.4))
        base_ok = (
            np.isfinite(atr14_p)
            & (ind["atr_rel"] <= amax)
            & (atr14_p * sl_m_f <= max_sl_p * 1.85)
            & (sp <= float(max_sp))
        )
        sig_l, sig_s, el, ex_s = _IX_SIGNAL_MAP[fam](ind, params, base_ok)
        dir_mode = str(params.get("dir_mode", _default_dir_mode(fam))).lower()
        sig_l, sig_s = _apply_dir_mode(sig_l, sig_s, dir_mode)
        es = np.zeros(n, dtype=np.int8)
        es[sig_l & ~sig_s] = 1
        es[sig_s & ~sig_l] = -1
        return es, el, ex_s, int(np.count_nonzero(es))

    # Re-mined classic CM_* (or fallback Plan 3 families) with Index session anchors + dir_mode
    es, el, ex_s, _ = compute_multiasset_raw_entries(fam, ind, params, max_sp)
    if "ix_sess" in params:
        s_mask = index_session_mask(ind["o_hr"], sym, str(params["ix_sess"]), int(ind["tf"]))
        es = np.where(s_mask, es, np.int8(0)).astype(np.int8)
    dir_mode = str(params.get("dir_mode", "both")).lower()
    if dir_mode == "long_only":
        es = np.where(es == 1, es, np.int8(0)).astype(np.int8)
    elif dir_mode == "short_only":
        es = np.where(es == -1, es, np.int8(0)).astype(np.int8)
    elif dir_mode != "both":
        raise ValueError(f"Invalid dir_mode={dir_mode!r}")
    return es, el, ex_s, int(np.count_nonzero(es))


def compute_index_signals(
    family: str,
    ind: Dict[str, Any],
    params: Dict[str, Any],
    max_sp: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Full causal signal, SL/TP, and `build_dynamic_exit_signals_v3` exit builder."""
    sym = validate_index_symbol(str(ind.get("symbol", "SPXUSD")))
    spec = get_index_asset_spec(sym)
    comm_p, base_slip, _ = get_asset_friction(sym)
    max_sl_p = float(spec["max_sl_pips"])

    es, el, ex_s, cnt = compute_index_raw_entries(family, ind, params, max_sp)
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
# 4. Tensor Pre-Screening & Asymmetric Index Discovery Evaluator
# ==============================================================================
def _tensor_prescreen_index(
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

    spec = get_index_asset_spec(symbol)
    ps = float(spec["pip_size"])
    comm_p, base_slip, _ = get_asset_friction(symbol)
    cost_pips = comm_p + 2.0 * base_slip + float(spec["spread_floor_pips"])

    raw_cache: Dict[str, Tuple[List[np.ndarray], int]] = {}
    key_to_gis: Dict[str, List[int]] = {}
    for gi, p in enumerate(grid):
        ek = json.dumps(
            {k: v for k, v in p.items() if k not in ("exit_mode", "sl_m", "tp_m", "max_hold", "loss_cd", "adv_cut")},
            sort_keys=True,
        )
        key_to_gis.setdefault(ek, []).append(gi)
        if ek not in raw_cache:
            arrs = []
            cnt_tot = 0
            for ind in inds:
                es, _, _, cnt = compute_index_raw_entries(family, ind, p, max_sp)
                arrs.append(es)
                cnt_tot += cnt
            raw_cache[ek] = (arrs, cnt_tot)

    tot_bars = sum(int(ctx["n"]) for ctx in segments)
    max_seg_tf = max((int(ctx.get("tf", 15)) for ctx in segments), default=15)
    min_ek_cnt = (20 if max_seg_tf >= 120 else 35) if tot_bars >= 5000 else max(2, tot_bars // 150)
    valid_eks = [ek for ek, (_, cnt) in raw_cache.items() if cnt >= min_ek_cnt]
    if not valid_eks:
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
        best_min_t, best_sum_t = -99.0, -99.0
        for hi in range(n_h):
            t_a = _era_t(0, hi, ki)
            t_b = _era_t(1, hi, ki)
            mt, st = min(t_a, t_b), t_a + t_b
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


def evaluate_index_candidate(
    segments: List[Dict[str, Any]],
    seg_signals: List[Tuple[np.ndarray, np.ndarray, np.ndarray]],
    dir_mode: str = "both",
    max_spread: Optional[float] = None,
    rollover_flat: int = 0,
    target_risk_usd: float = 75.0,
    min_lot: float = 0.01,
    max_lot: float = 2.00,
) -> Dict[str, Any]:
    """
    Evaluates an Equity Index candidate across the 4 isolated Discovery segments (`Seg 0..3`)
    at `1.0x` (`base_slip`) and `1.30x` spread + `stress_slip`.

    Supports `dir_mode in ("both", "long_only", "short_only")`:
      - `"long_only"` removes inactive-side `short_s["trades"] >= 7..10` and `short_s["pf"]` checks.
      - `"short_only"` removes inactive-side `long_s["trades"] >= 7..10` and `long_s["pf"]` checks.
      - Preserves strict dual-era `grade_dual_era_viability(..., stage="DISCOVERY")` and `1.30x` stress gating.
    """
    dm = str(dir_mode).strip().lower()
    if dm not in VALID_DIR_MODES:
        raise ValueError(f"Unsupported dir_mode={dir_mode!r}; expected {VALID_DIR_MODES}")

    sym = validate_index_symbol(str(segments[0]["symbol"]))
    spec = get_index_asset_spec(sym)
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

    subs = [_calc_stats(r, years=y) for r, y in zip(ret_segs, yrs_segs)]
    while len(subs) < 4:
        subs.append(_calc_stats(np.empty(0, dtype=np.float64), years=1.0))
    sub_pfs = [s["pf"] for s in subs[:4]]
    subs_ok_102 = sum(1 for x in sub_pfs if x >= 1.02)
    long_s = _calc_stats(ret_all[dirs == 1])
    short_s = _calc_stats(ret_all[dirs == -1])

    def _dir_ok(min_tr: int, min_pf: float) -> bool:
        if dm == "long_only":
            return bool(long_s["trades"] >= min_tr and long_s["pf"] >= min_pf)
        if dm == "short_only":
            return bool(short_s["trades"] >= min_tr and short_s["pf"] >= min_pf)
        return bool(
            long_s["trades"] >= min_tr and short_s["trades"] >= min_tr
            and long_s["pf"] >= min_pf and short_s["pf"] >= min_pf
        )

    tier_raw, viability = grade_dual_era_viability(seg_a, seg_b, st_a, st_b, stage="DISCOVERY")
    struct_ok_strict = bool(
        subs_ok_102 >= 3
        and min(sub_pfs) >= 0.68
        and comb["ex3"] > 0.0
        and comb["t"] >= 1.72
        and seg_a["t"] >= 0.95
        and seg_b["t"] >= 0.95
        and _dir_ok(10, 0.80)
        and st_res["net"] > 0.0
    )
    struct_ok_pc = bool(
        subs_ok_102 >= 3
        and min(sub_pfs) >= 0.58
        and comb["ex3"] > 0.0
        and comb["t"] >= 1.45
        and seg_a["t"] >= 0.75
        and seg_b["t"] >= 0.75
        and _dir_ok(7, 0.75)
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
            if not _dir_ok(7, 0.75):
                fr.append(f"dir[{dm}](L:{long_s['trades']}t/{long_s['pf']:.2f},S:{short_s['trades']}t/{short_s['pf']:.2f})")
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
        "dir_mode": dm,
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
# 5. Stage 2 M15 Composite Kernel Adapter (`ix_super_comp`)
# ==============================================================================
def _is_supported_component_family(family: str) -> bool:
    fam = str(family).strip().upper()
    return (
        fam in INDEX_SPECIALIST_FAMILIES
        or fam in WAVE3_FAMILY_NAMES
        or fam in WAVE4_FAMILY_NAMES
        or fam in WAVE5_FAMILY_NAMES
        or fam in WAVE6_FAMILY_NAMES
        or fam in WAVE7_FAMILY_NAMES
        or fam in INDEX_HTF_ALL_FAMILIES
        or fam in PLAN3_FAMILY_NAMES
        or fam in BASE_FAMILY_NAMES
    )


def build_index_m15_component_arrays(
    m15_ctx: Dict[str, Any],
    comp_spec: Dict[str, Any],
    max_sp: float,
    tf_ctx_cache: Optional[Dict[int, Dict[str, Any]]] = None,
    ind_cache: Optional[Dict[Tuple[str, int], Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Builds M15-aligned signal/exit component arrays for `IX_*`, `CM_*`, or base TA families."""
    tf_min = int(comp_spec["tf"])
    fam = str(comp_spec["family"]).strip().upper()
    params = dict(comp_spec["params"])
    sym = validate_index_symbol(str(m15_ctx.get("symbol", "SPXUSD")))
    spec = get_index_asset_spec(sym)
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
        if "h4_ema50" in m15_ctx:
            htf_df["h4_ema50"] = np.asarray(m15_ctx["h4_ema50"], dtype=np.float64)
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
        if "h4_ema50" in htf_al.columns:
            ctx_k["h4_ema50"] = htf_al["h4_ema50"].to_numpy(np.float64)
        if tf_ctx_cache is not None:
            tf_ctx_cache[tf_min] = ctx_k

    if ind_cache is not None and (fam, tf_min) in ind_cache:
        ind = ind_cache[(fam, tf_min)]
    else:
        ind = precompute_index_indicators(fam, ctx_k)
        if ind_cache is not None:
            ind_cache[(fam, tf_min)] = ind

    if (
        fam in INDEX_SPECIALIST_FAMILIES
        or fam in WAVE3_FAMILY_NAMES
        or fam in WAVE4_FAMILY_NAMES
        or fam in WAVE5_FAMILY_NAMES
        or fam in WAVE6_FAMILY_NAMES
        or fam in WAVE7_FAMILY_NAMES
        or fam in INDEX_HTF_ALL_FAMILIES
        or "ix_sess" in params
        or "dir_mode" in params
    ):
        es_k, el_k, exs_k, _ = compute_index_raw_entries(fam, ind, params, max_sp)
    else:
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


def compute_index_composite_m15_signals(
    m15_ctx: Dict[str, Any],
    comp_specs: List[Dict[str, Any]],
    max_sp: float,
    precomp_list: Optional[List[Dict[str, Any]]] = None,
    comp_meta: Optional[Dict[str, Any]] = None,
    enable_trail: Optional[bool] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Combines orthogonal M15-aligned index/multiasset components using `_merge_composite_m15_kernel_v2`."""
    if precomp_list is None:
        tf_cache: Dict[int, Dict[str, Any]] = {}
        ind_cache: Dict[Tuple[str, int], Dict[str, Any]] = {}
        precomp_list = [
            build_index_m15_component_arrays(m15_ctx, sp, max_sp, tf_cache, ind_cache)
            for sp in comp_specs
        ]

    es_mat = np.vstack([p["es"] for p in precomp_list]).astype(np.int8)
    meta = dict(comp_meta or {})
    dir_mode = str(meta.get("dir_mode", "both")).strip().lower()
    if dir_mode == "long_only":
        es_mat = np.where(es_mat == 1, es_mat, np.int8(0)).astype(np.int8)
    elif dir_mode == "short_only":
        es_mat = np.where(es_mat == -1, es_mat, np.int8(0)).astype(np.int8)

    el_mat = np.vstack([p["el"] for p in precomp_list]).astype(np.uint8)
    exs_mat = np.vstack([p["exs"] for p in precomp_list]).astype(np.uint8)
    sl_mat = np.vstack([p["sl"] for p in precomp_list]).astype(np.float64)
    tp_mat = np.vstack([p["tp"] for p in precomp_list]).astype(np.float64)
    atr_mat = np.vstack([p["atr"] for p in precomp_list]).astype(np.float64)
    mh_arr = np.asarray([p["mh"] for p in precomp_list], dtype=np.int32)
    stale_arr = np.asarray([p["stale"] for p in precomp_list], dtype=np.int32)
    ratch_arr = np.asarray([p["ratchet"] for p in precomp_list], dtype=np.int8)
    roll_arr = np.asarray([p.get("roll_flat", 0) for p in precomp_list], dtype=np.int8)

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

    sym = validate_index_symbol(str(m15_ctx.get("symbol", "SPXUSD")))
    spec = get_index_asset_spec(sym)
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


def load_index_stage1_components(
    symbol: str,
    comp_dirs: Sequence[Path],
    out_dir: Optional[Path] = None,
    include_existing_components: bool = False,
) -> List[Dict[str, Any]]:
    """
    Scans `comp_dirs` (and `out_dir`) via `rglob` for Stage 1 `<sym>_*_disc_components.json`
    files (plus optional `<SYM>.json` files), validating & deduplicating by `candidate_id`.
    """
    sym = validate_index_symbol(symbol)
    sym_l = sym.lower()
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

    by_cid: Dict[str, Dict[str, Any]] = {}
    order: List[str] = []

    def _consider(item: Any) -> None:
        if not isinstance(item, dict):
            return
        if str(item.get("symbol", sym)).strip().upper() != sym:
            return
        fam = str(item.get("family", "")).strip().upper()
        if not fam or not _is_supported_component_family(fam):
            return
        if "components" in item or "tf" not in item or not isinstance(item.get("params"), dict):
            return
        disc_ts = item.get("disc_ts")
        if not isinstance(disc_ts, list) or not disc_ts:
            return
        cid = str(item.get("candidate_id", "")).strip()
        if not cid:
            return
        rec = dict(item)
        rec["symbol"] = sym
        rec["family"] = fam
        if cid not in by_cid:
            order.append(cid)
            by_cid[cid] = rec
        elif float(rec.get("disc_score") or 0.0) > float(by_cid[cid].get("disc_score") or 0.0):
            by_cid[cid] = rec

    def _load_json_list(fp: Path) -> None:
        try:
            data = json.loads(fp.read_text(encoding="utf-8"))
        except Exception:
            return
        if isinstance(data, list):
            for it in data:
                _consider(it)
        elif isinstance(data, dict):
            for key in ("components", "disc_survivors", "top_positive_components"):
                val = data.get(key)
                if isinstance(val, list):
                    for it in val:
                        _consider(it)

    for d in scan_dirs:
        for fp in sorted(d.rglob("*_disc_components.json")):
            fname = fp.name.lower()
            if not fname.startswith(f"{sym_l}_") or "ix_super_comp" in fname:
                continue
            _load_json_list(fp)
        for fp in sorted(d.rglob(f"{sym}.json")):
            if fp.is_file():
                _load_json_list(fp)

    if include_existing_components:
        rn_fp = ROOT_DIR / "scratch" / "macro_ta_waves" / "components_rn" / f"{sym}.json"
        if rn_fp.is_file():
            _load_json_list(rn_fp)

    out = [by_cid[cid] for cid in order]
    out.sort(
        key=lambda c: (
            2 if str(c.get("family", "")).startswith("IX_") else (1 if str(c.get("family", "")).startswith("CM_") else 0),
            1 if c.get("disc_tier", "REJECTED") != "REJECTED" else 0,
            float(c.get("disc_score") or 0.0),
            float(c.get("diag_score") or 0.0),
        ),
        reverse=True,
    )
    return out


def _infer_composite_dir_mode(comp_specs: Sequence[Dict[str, Any]]) -> str:
    dirs = set()
    for c in comp_specs:
        fam = str(c.get("family", "")).upper()
        p = c.get("params") or {}
        dm = str(p.get("dir_mode", _default_dir_mode(fam))).strip().lower()
        dirs.add(dm)
    if dirs == {"long_only"}:
        return "long_only"
    if dirs == {"short_only"}:
        return "short_only"
    return "both"


def _comp_rank_key(x: Dict[str, Any]) -> Tuple[int, int, float, float]:
    era_a = x.get("disc_era_a") or {}
    era_b = x.get("disc_era_b") or {}
    viab = x.get("disc_viability") or {}
    tier_rank = 2 if x.get("disc_tier") in ("STRICT_DISC", "HIGH_FREQ_DISC") else (1 if x.get("disc_tier", "REJECTED") != "REJECTED" else 0)
    nm_ok = 1 if (
        float(era_a.get("net", 0.0)) > 0.0
        and float(era_b.get("net", 0.0)) > 0.0
        and bool(viab.get("stress_both_pos"))
    ) else 0
    return (tier_rank, nm_ok, float(x.get("disc_score", 0.0)), float(x.get("diag_score", 0.0)))


def _is_comp_near_miss(c: Dict[str, Any]) -> bool:
    era_a = c.get("disc_era_a") or {}
    era_b = c.get("disc_era_b") or {}
    viab = c.get("disc_viability") or {}
    return bool(
        float(era_a.get("net", 0.0)) > 0.0
        and float(era_b.get("net", 0.0)) > 0.0
        and bool(viab.get("stress_both_pos"))
    )


def run_index_super_composite_search(
    symbol: str,
    m15_segments: List[Dict[str, Any]],
    comp_pool: List[Dict[str, Any]],
    max_composites: int = 24,
    overlap_pct: float = 22.0,
) -> List[Dict[str, Any]]:
    """
    Stage 2 `2X -> 3X -> 4X` M15-aligned composite search over interleaved `IX_*`/`CM_*`/`RN_*`
    Stage 1 components using `_merge_composite_m15_kernel_v2` and `evaluate_index_candidate`.
    """
    sym = validate_index_symbol(symbol)
    spec = get_index_asset_spec(sym)
    max_sp = float(spec["max_spread"])
    t_risk = float(spec["target_risk_usd"])
    min_lot = float(spec["min_lot"])
    max_lot = float(spec["max_lot"])

    valid_pool = [c for c in comp_pool if c.get("disc_ts")]

    def _comp_disc_quality_key(x: Dict[str, Any]) -> Tuple[int, float, float, float, float]:
        # Strictly Discovery-only quality key (zero Holdout inspection)
        era_a = x.get("disc_era_a") or x.get("disc_15_19") or {}
        era_b = x.get("disc_era_b") or x.get("disc_21_26") or {}
        comb = x.get("disc_combined") or {}
        min_era_pf = min(float(era_a.get("pf", 0.0)), float(era_b.get("pf", 0.0)))
        comb_pf = float(comb.get("pf", 0.0))
        return (
            1 if x.get("disc_tier", "REJECTED") != "REJECTED" else 0,
            float(x.get("disc_score", 0.0)),
            round(min_era_pf, 4),
            round(comb_pf, 4),
            float(x.get("diag_score", 0.0)),
        )

    def _interleave_buckets(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        ix_b: List[Dict[str, Any]] = []
        htf_b: List[Dict[str, Any]] = []
        cm_b: List[Dict[str, Any]] = []
        rn_b: List[Dict[str, Any]] = []
        for c in items:
            fam_u = str(c.get("family", "")).upper()
            if fam_u.startswith("IX_"):
                ix_b.append(c)
            elif fam_u in INDEX_HTF_ALL_FAMILIES:
                htf_b.append(c)
            elif fam_u.startswith("CM_"):
                cm_b.append(c)
            else:
                rn_b.append(c)
        for bucket in (ix_b, htf_b, cm_b, rn_b):
            bucket.sort(key=_comp_disc_quality_key, reverse=True)
        out_seq: List[Dict[str, Any]] = []
        max_len = max((len(ix_b), len(htf_b), len(cm_b), len(rn_b)), default=0)
        for b_idx in range(max_len):
            for bucket in (ix_b, htf_b, cm_b, rn_b):
                if b_idx < len(bucket):
                    out_seq.append(bucket[b_idx])
        return out_seq

    htf_interleaved = _interleave_buckets([c for c in valid_pool if int(c.get("tf", 15)) >= 120])
    ltf_interleaved = _interleave_buckets([c for c in valid_pool if int(c.get("tf", 15)) < 120])

    ov_lim = float(overlap_pct)
    max_comps_pool = 36
    htf_target = int(round(0.75 * max_comps_pool))  # Reserve ~75% (27/36) for HTF (tf >= 120)
    comps: List[Dict[str, Any]] = []
    chosen_ids: set[int] = set()

    # Phase A: Prioritize HTF (tf >= 120) interleaved components up to 75% quota
    for c in htf_interleaved:
        if len(comps) >= htf_target:
            break
        if any(_sym_overlap_pct(c["disc_ts"], sel["disc_ts"]) >= ov_lim for sel in comps):
            continue
        comps.append(c)
        chosen_ids.add(id(c))

    # Phase B: Fill remaining slots up to 36 from LTF (tf < 120) first, then overflow HTF
    for c in ltf_interleaved + htf_interleaved:
        if len(comps) >= max_comps_pool:
            break
        if id(c) in chosen_ids:
            continue
        if any(_sym_overlap_pct(c["disc_ts"], sel["disc_ts"]) >= ov_lim for sel in comps):
            continue
        comps.append(c)
        chosen_ids.add(id(c))

    if len(comps) < 2:
        return []

    tf_caches: List[Dict[int, Dict[str, Any]]] = [{} for _ in m15_segments]
    ind_caches: List[Dict[Tuple[str, int], Dict[str, Any]]] = [{} for _ in m15_segments]
    comp_seg_arrays: List[List[Dict[str, Any]]] = [
        [
            build_index_m15_component_arrays(seg_ctx, c, max_sp, tf_caches[si], ind_caches[si])
            for si, seg_ctx in enumerate(m15_segments)
        ]
        for c in comps
    ]

    meta_presets: Tuple[Tuple[bool, int, float], ...] = (
        (True, 0, 0.0),
        (False, 0, 0.0),
        (True, 3, 0.75),
        (False, 3, 0.75),
        (True, 5, 0.65),
    )

    def _eval_idx_tuple(idxs: Tuple[int, ...], tr_flag: bool, loss_cd: int, adv_cut: float) -> Dict[str, Any]:
        sub_specs = [comps[i] for i in idxs]
        eff_dm = _infer_composite_dir_mode(sub_specs)
        comp_meta = {
            "enable_trail": bool(tr_flag),
            "loss_cd": int(loss_cd),
            "adv_cut": float(adv_cut),
            "dir_mode": eff_dm,
        }
        seg_sigs = [
            compute_index_composite_m15_signals(
                m15_segments[si],
                sub_specs,
                max_sp,
                precomp_list=[comp_seg_arrays[i][si] for i in idxs],
                comp_meta=comp_meta,
                enable_trail=tr_flag,
            )
            for si in range(len(m15_segments))
        ]
        ev = evaluate_index_candidate(
            m15_segments, seg_sigs, dir_mode=eff_dm, max_spread=max_sp, rollover_flat=-1,
            target_risk_usd=t_risk, min_lot=min_lot, max_lot=max_lot,
        )
        tr_tag = "TR" if tr_flag else "NT"
        cd_tag = f"C{loss_cd}" if loss_cd > 0 else ""
        fam_code = f"IX_COMP_{tr_tag}"
        tag = "_" + "".join(f"{i:02d}" for i in idxs)
        prefix = f"{sym}_IXSC_{tr_tag}{cd_tag}_{len(idxs)}X_" + "_".join(f"{comps[i]['family']}M{comps[i]['tf']}" for i in idxs)
        cid = prefix[: 64 - len(tag)] + tag
        return {
            "candidate_id": cid,
            "symbol": sym,
            "family": fam_code,
            "family_name": INDEX_FAMILY_NAMES.get(fam_code, fam_code),
            "tf": 15,
            "dir_mode": eff_dm,
            "enable_trail": bool(tr_flag),
            "loss_cd": int(loss_cd),
            "adv_cut": float(adv_cut),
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
            if _sym_overlap_pct(comps[i]["disc_ts"], comps[j]["disc_ts"]) < ov_lim:
                pair_ok[i][j] = pair_ok[j][i] = True

    evaluated_2x: List[Dict[str, Any]] = []
    for i in range(n_c):
        for j in range(i + 1, n_c):
            if not pair_ok[i][j]:
                continue
            for tr_flag, lcd, acut in meta_presets:
                evaluated_2x.append(_eval_idx_tuple((i, j), tr_flag, lcd, acut))

    evaluated_2x.sort(key=_comp_rank_key, reverse=True)
    top_2x_tups: List[Tuple[int, ...]] = []
    seen_2x_tups: set[Tuple[int, ...]] = set()
    for e in evaluated_2x:
        tup = tuple(e["idxs"])
        if tup not in seen_2x_tups:
            seen_2x_tups.add(tup)
            top_2x_tups.append(tup)
        if len(top_2x_tups) >= 18:
            break

    evaluated_3x: List[Dict[str, Any]] = []
    seen_3x: set[Tuple[int, ...]] = set()
    for a, b in top_2x_tups:
        for k in range(n_c):
            if k in (a, b) or not (pair_ok[a][k] and pair_ok[b][k]):
                continue
            tup = tuple(sorted((a, b, k)))
            if tup in seen_3x:
                continue
            seen_3x.add(tup)
            for tr_flag, lcd, acut in meta_presets[:3]:
                evaluated_3x.append(_eval_idx_tuple(tup, tr_flag, lcd, acut))

    evaluated_3x.sort(key=_comp_rank_key, reverse=True)
    top_3x_tups: List[Tuple[int, ...]] = []
    seen_3x_tups: set[Tuple[int, ...]] = set()
    for e in evaluated_3x:
        tup = tuple(e["idxs"])
        if tup not in seen_3x_tups:
            seen_3x_tups.add(tup)
            top_3x_tups.append(tup)
        if len(top_3x_tups) >= 18:
            break

    evaluated_4x: List[Dict[str, Any]] = []
    seen_4x: set[Tuple[int, ...]] = set()
    for a, b, k in top_3x_tups:
        for m in range(n_c):
            if m in (a, b, k) or not (pair_ok[a][m] and pair_ok[b][m] and pair_ok[k][m]):
                continue
            tup = tuple(sorted((a, b, k, m)))
            if tup in seen_4x:
                continue
            seen_4x.add(tup)
            for tr_flag, lcd, acut in meta_presets[:3]:
                evaluated_4x.append(_eval_idx_tuple(tup, tr_flag, lcd, acut))

    evaluated = evaluated_2x + evaluated_3x + evaluated_4x
    evaluated.sort(key=_comp_rank_key, reverse=True)

    peer_ov_pct = max(ov_lim, 52.0)
    out: List[Dict[str, Any]] = []
    for cand in evaluated:
        if cand["disc_tier"] == "REJECTED" and not _is_comp_near_miss(cand):
            continue
        if any(_sym_overlap_pct(cand["disc_ts"], sel["disc_ts"]) >= peer_ov_pct for sel in out):
            continue
        out.append(cand)
        if len(out) >= max_composites:
            break
    return out


# ==============================================================================
# 6. Gate-0 Verified Strategy Renderers & Overlap Screening
# ==============================================================================
def render_index_standalone_strategy(cand: Dict[str, Any]) -> str:
    """
    Renders a standalone `Strategy` subclass (`IndexSpecialistStrategy`) with
    `WARMUP_PREV_WEEKS = 4` causal M15/H1/H4/D1 resampling, embedded
    `INDEX_SESSION_ANCHORS`, `loss_cd`, `adv_cut`, and `dir_mode`.
    """
    sym = validate_index_symbol(str(cand["symbol"]))
    spec = get_index_asset_spec(sym)
    family = str(cand["family"]).strip().upper()
    tf_min = int(cand["tf"])
    params = dict(cand["params"])
    fam_name = INDEX_FAMILY_NAMES.get(family, PLAN3_FAMILY_NAMES.get(family, family))
    max_sp = float(cand.get("max_spread", spec["max_spread"]))
    t_risk = float(spec["target_risk_usd"])
    min_lot = float(spec["min_lot"])
    max_lot = float(spec["max_lot"])
    sp_floor = float(spec["spread_floor_pips"])
    dir_mode = str(params.get("dir_mode", cand.get("dir_mode", _default_dir_mode(family)))).lower()
    loss_cd = int(params.get("loss_cd", cand.get("loss_cd", 0)))
    adv_cut = float(params.get("adv_cut", cand.get("adv_cut", 0.0)))
    cid = str(cand.get("candidate_id", f"{sym}_{family}_M{tf_min}"))
    anchor_sym = dict(INDEX_SESSION_ANCHORS[sym])

    return f'''#!/usr/bin/env python3
"""Index Specialist Standalone Strategy: {family} {fam_name} ({sym} M{tf_min}, {dir_mode})"""
from __future__ import annotations
from typing import Any, Dict, Optional, Tuple
import numpy as np
import pandas as pd
from tick_engine.core.causal_bars import align_htf_to_ltf, build_causal_time_bars, get_session_hours, resample_causal_bars
from tick_engine.core.config import PIP_SIZES, PIP_VALUES_USD
from ta_edge_sop.ta_core import adx, atr, ema, er
from ta_edge_sop.four_frontiers.dukascopy_macro_miner import register_macro_miner_specs
from ta_edge_sop.four_frontiers.plan3_multiasset_miner import compute_multiasset_week_end
from ta_edge_sop.four_frontiers.index_specialist_miner import (
    compute_index_signals,
    precompute_index_indicators,
)

register_macro_miner_specs()

WARMUP_PREV_WEEKS = {int(WARMUP_PREV_WEEKS)}
FAMILY = {family!r}
PARAMS: Dict[str, Any] = {params!r}
DIR_MODE = {dir_mode!r}
LOSS_CD = {loss_cd}
ADV_CUT = {adv_cut}
INDEX_SESSION_ANCHORS: Dict[str, Dict[str, Any]] = {{{sym!r}: {anchor_sym!r}}}


class IndexSpecialistStrategy:
    name = "{cid}"
    tf_min = {tf_min}
    max_spread = {max_sp}
    spread_floor_pips = {sp_floor}
    sizing_mode = "atr_norm"
    target_risk_usd = {t_risk}
    min_lot = {min_lot}
    max_lot = {max_lot}
    warmup_prev_weeks = WARMUP_PREV_WEEKS
    dir_mode = DIR_MODE
    loss_cd = LOSS_CD
    adv_cut = ADV_CUT

    def __init__(self, symbol: str = "{sym}", asset: Optional[str] = None, pip_size: Optional[float] = None, **kwargs):
        register_macro_miner_specs()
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
            "atr_rel": atr_rel, "er20": er(c, 20), "h4_adx14": h4_adx14, "h4_ema50": h4_e50,
            "h4_bull": np.isfinite(h4_e50) & (h4_e20 > h4_e50),
            "h4_bear": np.isfinite(h4_e50) & (h4_e20 < h4_e50),
            "h4_not_strong_bear": np.isfinite(h4_slope) & (h4_slope >= -0.7),
            "h4_not_strong_bull": np.isfinite(h4_slope) & (h4_slope <= 0.7),
            "d1_bull": np.isfinite(h4_e90) & (h4_e20 > h4_e90),
            "d1_bear": np.isfinite(h4_e90) & (h4_e20 < h4_e90),
            "d1_not_runaway_bear": np.isfinite(d1_slope) & (d1_slope >= -1.1),
            "d1_not_runaway_bull": np.isfinite(d1_slope) & (d1_slope <= 1.1),
        }}
        ind = precompute_index_indicators(FAMILY, ctx)
        bar_sigs, bar_sl, bar_tp, _ = compute_index_signals(FAMILY, ind, PARAMS, self.max_spread)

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


Strategy = IndexSpecialistStrategy
'''


def render_index_composite_strategy(cand: Dict[str, Any]) -> str:
    """
    Renders a standalone `Strategy` subclass (`IndexCompositeStrategy`) combining
    M15-aligned Stage 1 components with `WARMUP_PREV_WEEKS = 4`, embedded
    `INDEX_SESSION_ANCHORS`, `loss_cd`, `adv_cut`, and `dir_mode`.
    """
    sym = validate_index_symbol(str(cand["symbol"]))
    spec = get_index_asset_spec(sym)
    cid = str(cand["candidate_id"])
    specs = [
        {"family": str(c["family"]).upper(), "tf": int(c["tf"]), "params": dict(c["params"])}
        for c in cand["components"]
    ]
    comp_meta = dict(cand.get("comp_meta", {}))
    if "enable_trail" in cand and cand["enable_trail"] is not None and "enable_trail" not in comp_meta:
        comp_meta["enable_trail"] = bool(cand["enable_trail"])
    if "loss_cd" in cand and "loss_cd" not in comp_meta:
        comp_meta["loss_cd"] = int(cand["loss_cd"])
    if "adv_cut" in cand and "adv_cut" not in comp_meta:
        comp_meta["adv_cut"] = float(cand["adv_cut"])
    if "dir_mode" in cand and "dir_mode" not in comp_meta:
        comp_meta["dir_mode"] = str(cand["dir_mode"]).lower()
    dir_mode = str(comp_meta.get("dir_mode", _infer_composite_dir_mode(specs))).lower()
    loss_cd = int(comp_meta.get("loss_cd", 0))
    adv_cut = float(comp_meta.get("adv_cut", 0.0))

    max_sp = float(cand.get("max_spread", spec["max_spread"]))
    t_risk = float(spec["target_risk_usd"])
    min_lot = float(spec["min_lot"])
    max_lot = float(spec["max_lot"])
    sp_floor = float(spec["spread_floor_pips"])
    anchor_sym = dict(INDEX_SESSION_ANCHORS[sym])

    return f'''#!/usr/bin/env python3
"""Index Specialist M15 Composite Strategy: {cid} ({sym}, {dir_mode})"""
from __future__ import annotations
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from tick_engine.core.causal_bars import align_htf_to_ltf, build_causal_time_bars, get_session_hours, resample_causal_bars
from tick_engine.core.config import PIP_SIZES, PIP_VALUES_USD
from ta_edge_sop.ta_core import adx, atr, ema, er
from ta_edge_sop.four_frontiers.dukascopy_macro_miner import register_macro_miner_specs
from ta_edge_sop.four_frontiers.plan3_multiasset_miner import compute_multiasset_week_end
from ta_edge_sop.four_frontiers.index_specialist_miner import compute_index_composite_m15_signals

register_macro_miner_specs()

WARMUP_PREV_WEEKS = {int(WARMUP_PREV_WEEKS)}
COMPONENTS: List[Dict[str, Any]] = {specs!r}
COMP_META: Dict[str, Any] = {comp_meta!r}
DIR_MODE = {dir_mode!r}
LOSS_CD = {loss_cd}
ADV_CUT = {adv_cut}
INDEX_SESSION_ANCHORS: Dict[str, Dict[str, Any]] = {{{sym!r}: {anchor_sym!r}}}


class IndexCompositeStrategy:
    name = "{cid}"
    tf_min = 15
    max_spread = {max_sp}
    spread_floor_pips = {sp_floor}
    sizing_mode = "atr_norm"
    target_risk_usd = {t_risk}
    min_lot = {min_lot}
    max_lot = {max_lot}
    warmup_prev_weeks = WARMUP_PREV_WEEKS
    dir_mode = DIR_MODE
    loss_cd = LOSS_CD
    adv_cut = ADV_CUT

    def __init__(self, symbol: str = "{sym}", asset: Optional[str] = None, pip_size: Optional[float] = None, **kwargs):
        register_macro_miner_specs()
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
            "atr_rel": atr_rel, "er20": er(c, 20), "h4_adx14": h4_adx14, "h4_ema50": h4_e50,
            "h4_bull": np.isfinite(h4_e50) & (h4_e20 > h4_e50),
            "h4_bear": np.isfinite(h4_e50) & (h4_e20 < h4_e50),
            "h4_not_strong_bear": np.isfinite(h4_slope) & (h4_slope >= -0.7),
            "h4_not_strong_bull": np.isfinite(h4_slope) & (h4_slope <= 0.7),
            "d1_bull": np.isfinite(h4_e90) & (h4_e20 > h4_e90),
            "d1_bear": np.isfinite(h4_e90) & (h4_e20 < h4_e90),
            "d1_not_runaway_bear": np.isfinite(d1_slope) & (d1_slope >= -1.1),
            "d1_not_runaway_bull": np.isfinite(d1_slope) & (d1_slope <= 1.1),
        }}
        bar_sigs, bar_sl, bar_tp = compute_index_composite_m15_signals(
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


Strategy = IndexCompositeStrategy
'''


def verify_index_strategy(code_str: str, symbol: str) -> Dict[str, Any]:
    """AST-parses and executes Gate-0 prefix-truncation causality check via `verify_rendered_multiasset_strategy`."""
    sym = validate_index_symbol(symbol)
    ast.parse(code_str)
    return verify_rendered_multiasset_strategy(code_str, sym)


def _normalize_overlap_pct(max_overlap: float) -> float:
    val = float(max_overlap)
    if val <= 0.0:
        return 0.0
    return val * 100.0 if val <= 1.0 else val


def load_existing_strat_dir_disc_ts(
    symbol: str,
    strat_dir: Optional[Path],
    disc_pq: Path,
    split_info: Dict[str, Any],
    tf_segments: Optional[Dict[int, List[Dict[str, Any]]]] = None,
) -> List[Tuple[str, List[int]]]:
    """
    Loads already certified `.py` strategies in `<strat_dir>/<SYM>/` and computes
    their Discovery-only `disc_ts` arrays for overlap screening (`< max_overlap`).
    """
    sym = validate_index_symbol(symbol)
    if strat_dir is None:
        return []
    sym_dir = Path(strat_dir) / sym
    if not sym_dir.is_dir():
        return []

    spec = get_index_asset_spec(sym)
    seg_cache: Dict[int, List[Dict[str, Any]]] = tf_segments if tf_segments is not None else {}
    out: List[Tuple[str, List[int]]] = []

    for py_path in sorted(sym_dir.glob("*.py")):
        try:
            ns: Dict[str, Any] = {"__name__": f"ix_existing_{py_path.stem}", "__file__": str(py_path)}
            exec(compile(py_path.read_text(encoding="utf-8"), str(py_path), "exec"), ns)
            strat_cls = ns.get("Strategy")
            if strat_cls is None:
                continue
            ms = float(getattr(strat_cls, "max_spread", spec["max_spread"]))
            t_risk = float(getattr(strat_cls, "target_risk_usd", spec["target_risk_usd"]))
            min_l = float(getattr(strat_cls, "min_lot", spec["min_lot"]))
            max_l = float(getattr(strat_cls, "max_lot", spec["max_lot"]))

            if "COMPONENTS" in ns:
                comps = list(ns["COMPONENTS"])
                if 15 not in seg_cache:
                    seg_cache[15] = load_macro_tf_segments(sym, disc_pq, split_info, 15, mode="macro28")
                m15_segs = seg_cache[15]
                comp_meta = dict(ns.get("COMP_META", {}))
                dm = str(comp_meta.get("dir_mode", _infer_composite_dir_mode(comps))).lower()
                seg_sigs = [
                    compute_index_composite_m15_signals(ctx, comps, ms, comp_meta=comp_meta)
                    for ctx in m15_segs
                ]
                ev = evaluate_index_candidate(
                    m15_segs, seg_sigs, dir_mode=dm, max_spread=ms, rollover_flat=-1,
                    target_risk_usd=t_risk, min_lot=min_l, max_lot=max_l,
                )
                if ev.get("trade_ts"):
                    out.append((py_path.stem, ev["trade_ts"]))
            elif "FAMILY" in ns and "PARAMS" in ns:
                fam = str(ns["FAMILY"]).strip().upper()
                tf_min = int(getattr(strat_cls, "tf_min", 60))
                params = dict(ns["PARAMS"])
                if tf_min not in seg_cache:
                    seg_cache[tf_min] = load_macro_tf_segments(sym, disc_pq, split_info, tf_min, mode="macro28")
                segs = seg_cache[tf_min]
                seg_sigs: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
                dm = str(params.get("dir_mode", _default_dir_mode(fam))).lower()

                if (
                    fam in INDEX_SPECIALIST_FAMILIES
                    or fam in WAVE3_FAMILY_NAMES
                    or fam in WAVE4_FAMILY_NAMES
                    or fam in WAVE5_FAMILY_NAMES
                    or fam in WAVE6_FAMILY_NAMES
                    or fam in WAVE7_FAMILY_NAMES
                    or fam in INDEX_HTF_ALL_FAMILIES
                    or "ix_sess" in params
                    or "dir_mode" in params
                ):
                    for ctx in segs:
                        ind = precompute_index_indicators(fam, ctx)
                        s_a, sl_a, tp_a, _ = compute_index_signals(fam, ind, params, ms)
                        seg_sigs.append((s_a, sl_a, tp_a))
                elif fam in PLAN3_FAMILY_NAMES:
                    for ctx in segs:
                        ind = precompute_multiasset_indicators(fam, ctx)
                        s_a, sl_a, tp_a, _ = compute_multiasset_signals(fam, ind, params, ms)
                        seg_sigs.append((s_a, sl_a, tp_a))
                else:
                    for ctx in segs:
                        ind = precompute_family_indicators(fam, ctx)
                        s_a, sl_a, tp_a, _ = compute_family_signals(fam, ind, params, ms)
                        seg_sigs.append((s_a, sl_a, tp_a))

                roll_flat = int(params.get("roll_flat", 0))
                ev = evaluate_index_candidate(
                    segs, seg_sigs, dir_mode=dm, max_spread=ms, rollover_flat=roll_flat,
                    target_risk_usd=t_risk, min_lot=min_l, max_lot=max_l,
                )
                if ev.get("trade_ts"):
                    out.append((py_path.stem, ev["trade_ts"]))
        except Exception as exc:
            print(f"  [EXISTING OVERLAP SKIP {sym}] {py_path.name}: {exc}", flush=True)
    return out


def select_index_finalists(
    sym: str,
    pool: List[Dict[str, Any]],
    *,
    is_composite: bool = False,
    n_finalists: int = 12,
    max_overlap: float = 0.35,
    existing_disc_ts: Optional[Sequence[Tuple[str, List[int]]]] = None,
) -> List[Dict[str, Any]]:
    """
    Selects up to `n_finalists` Gate-0 verified (`violations == 0`), orthogonal finalists
    screened against both existing `<strat_dir>/<SYM>/` strategies and peers (`< max_overlap`).
    """
    if not pool or n_finalists <= 0:
        return []

    ov_pct = _normalize_overlap_pct(max_overlap)
    peer_ov_pct = max(ov_pct, 52.0) if is_composite else ov_pct
    ordered = sorted(
        pool,
        key=_comp_rank_key,
        reverse=True,
    )
    finalists: List[Dict[str, Any]] = []
    per_fam: Dict[str, int] = {}
    picked: set[str] = set()
    rejected: set[str] = set()
    ex_list = list(existing_disc_ts or [])
    fam_caps = (0,) if is_composite else (2, 0)

    for fam_cap in fam_caps:
        if len(finalists) >= n_finalists:
            break
        for cand in ordered:
            cid = str(cand["candidate_id"])
            if cid in picked or cid in rejected:
                continue
            fkey = str(cand.get("family", "")).upper()
            if fam_cap > 0 and per_fam.get(fkey, 0) >= fam_cap:
                continue
            c_ts = cand.get("disc_ts", [])
            if any(_sym_overlap_pct(c_ts, ex_ts) >= ov_pct for _, ex_ts in ex_list):
                rejected.add(cid)
                continue
            if any(_sym_overlap_pct(c_ts, sel.get("disc_ts", [])) >= peer_ov_pct for sel in finalists):
                rejected.add(cid)
                continue

            code_str = render_index_composite_strategy(cand) if is_composite else render_index_standalone_strategy(cand)
            smoke = verify_index_strategy(code_str, sym)
            if not smoke.get("ok") or int(smoke.get("violations", 1)) != 0:
                print(f"  [GATE-0 FAIL] {cid} smoke={smoke}", flush=True)
                rejected.add(cid)
                continue

            cand["code_str"] = code_str
            cand["smoke"] = smoke
            finalists.append(cand)
            picked.add(cid)
            per_fam[fkey] = per_fam.get(fkey, 0) + 1
            if len(finalists) >= n_finalists:
                break

    return finalists


# ==============================================================================
# 7. Discovery + Holdout Orchestrator & CLI Entrypoint
# ==============================================================================
def _export_disc_components(
    disc_survivors: List[Dict[str, Any]],
    near_misses: List[Dict[str, Any]],
    mode: str,
    cap: int = 48,
) -> List[Dict[str, Any]]:
    """Packages Discovery components (with `disc_ts`) for Stage 2 `ix_super_comp`."""
    pool: List[Dict[str, Any]] = []
    seen_ids: set[str] = set()
    ordered_surv = sorted(
        disc_survivors,
        key=lambda x: (
            2 if x.get("disc_tier") in ("STRICT_DISC", "HIGH_FREQ_DISC") else 1,
            float(x.get("disc_score", 0.0)),
            float(x.get("diag_score", 0.0)),
        ),
        reverse=True,
    )
    for c in ordered_surv:
        cid = str(c["candidate_id"])
        if cid in seen_ids or not c.get("disc_ts"):
            continue
        seen_ids.add(cid)
        item = {k: v for k, v in c.items() if k not in ("code_str", "smoke")}
        item["source_mode"] = mode
        pool.append(item)
        if len(pool) >= cap:
            return pool

    if len(pool) < 8:
        ordered_nm = sorted(
            near_misses,
            key=lambda x: (float(x.get("diag_score", 0.0)), float(x.get("disc_score", 0.0))),
            reverse=True,
        )
        for c in ordered_nm:
            cid = str(c["candidate_id"])
            if cid in seen_ids or not c.get("disc_ts"):
                continue
            seen_ids.add(cid)
            item = {k: v for k, v in c.items() if k not in ("code_str", "smoke")}
            item["source_mode"] = mode
            pool.append(item)
            if len(pool) >= cap:
                break
    return pool


def _parse_csv_paths(arg: str) -> List[Path]:
    if not str(arg or "").strip():
        return []
    return [Path(tok.strip()) for tok in str(arg).split(",") if tok.strip()]


def run_index_specialist_miner(
    symbol: str,
    mode: str = "ix_pit_trend",
    input_root: Path = Path("/kaggle/input"),
    out_dir: Path = Path("/kaggle/working"),
    strat_dir: Optional[Path] = ROOT_DIR / "v5.1" / "strategies",
    comp_dirs: Sequence[Path] = (),
    work_dir: Optional[Path] = None,
    timeframes: Optional[Sequence[int]] = None,
    workers: int = 2,
    max_overlap: float = 0.35,
    n_finalists: int = 12,
    skip_holdout: bool = False,
    include_existing_components: bool = False,
) -> Dict[str, Any]:
    """
    Runs end-to-end Equity Index Discovery, Gate-0 verification, existing-fleet
    overlap screening, and UNCHANGED `evaluate_macro_holdout(...)` certification.
    Always emits `<out_dir>/<sym>_<mode>_report.json` and
    `<out_dir>/<sym>_<mode>_disc_components.json`.
    """
    t0 = time.time()
    sym = validate_index_symbol(symbol)
    mode_norm = str(mode).strip().lower()
    if mode_norm not in VALID_INDEX_MODES:
        raise ValueError(f"Unsupported mode={mode!r}; expected {VALID_INDEX_MODES}")

    spec = get_index_asset_spec(sym)
    ps = float(spec["pip_size"])
    max_sp = float(spec["max_spread"])
    t_risk = float(spec["target_risk_usd"])
    min_lot = float(spec["min_lot"])
    max_lot = float(spec["max_lot"])
    tfs = [int(tf) for tf in (timeframes if timeframes else DEFAULT_MODE_TIMEFRAMES[mode_norm])]
    accel_type, accel_name = _detect_accelerator()

    split_info = load_dual_era_split(sym, Path(input_root))
    cache_dir = Path(work_dir) if work_dir is not None else (Path(out_dir) / "_cache")
    disc_pq = cache_dir / f"{sym}_disc_m15.parquet"
    disc_pq = build_discovery_m15_cache(split_info, pip_size=ps, mode="macro28", cache_pq=disc_pq, workers=workers)

    tf_segments: Dict[int, List[Dict[str, Any]]] = {
        tf: load_macro_tf_segments(sym, disc_pq, split_info, tf, mode="macro28")
        for tf in sorted(set(tfs) | {15})
    }

    existing_disc_ts = load_existing_strat_dir_disc_ts(
        sym, strat_dir, disc_pq, split_info, tf_segments=tf_segments
    )

    tested_configs = 0
    disc_survivors: List[Dict[str, Any]] = []
    near_misses: List[Dict[str, Any]] = []
    diag_pool: List[Dict[str, Any]] = []
    exported_components: List[Dict[str, Any]] = []
    finalists: List[Dict[str, Any]] = []

    if mode_norm == "ix_super_comp":
        stage1_comps = load_index_stage1_components(
            sym, comp_dirs=comp_dirs, out_dir=out_dir, include_existing_components=include_existing_components
        )
        comp_pool = run_index_super_composite_search(
            sym, tf_segments[15], stage1_comps, max_composites=max(n_finalists, 24), overlap_pct=22.0
        )
        tested_configs = len(stage1_comps)
        disc_survivors = list(comp_pool)
        diag_pool = [{k: v for k, v in c.items() if k != "disc_ts"} for c in comp_pool]
        finalists = select_index_finalists(
            sym, comp_pool, is_composite=True, n_finalists=n_finalists,
            max_overlap=max_overlap, existing_disc_ts=existing_disc_ts,
        )
    else:
        if mode_norm == "ix_pit_trend":
            families = INDEX_PIT_TREND_FAMILIES
        elif mode_norm == "ix_mr_vol":
            families = INDEX_MR_VOL_FAMILIES
        elif mode_norm == "ix_classic_asym":
            families = INDEX_CLASSIC_ASYM_FAMILIES
        elif mode_norm == "ix_htf_proven_asym":
            families = INDEX_HTF_PROVEN_FAMILIES
        elif mode_norm == "ix_htf_struct_asym":
            families = INDEX_HTF_STRUCT_FAMILIES
        elif mode_norm == "ix_swing_cal_11_15":
            families = INDEX_SWING_CAL_FAMILIES
        elif mode_norm == "ix_regime_16_20":
            families = INDEX_REGIME_FAMILIES
        elif mode_norm == "ix_htf_quant_21_25":
            families = INDEX_HTF_QUANT_FAMILIES
        elif mode_norm == "ix_wave6_inst_26_32":
            families = INDEX_WAVE6_FAMILIES
        elif mode_norm == "ix_wave7_adaptive_33_38":
            families = INDEX_WAVE7_FAMILIES
        elif mode_norm == "ix_m180_ix01_10":
            families = INDEX_CLASSIC_M180_FAMILIES
        else:
            raise ValueError(f"Unsupported index specialist mode={mode_norm!r}")

        for fam in families:
            fam_code = str(fam).strip().upper()
            grid = build_index_family_grid(fam_code, symbol=sym)
            if not grid:
                continue
            for tf_min in tfs:
                segments = tf_segments[tf_min]
                inds = [precompute_index_indicators(fam_code, ctx) for ctx in segments]
                eval_idxs = (
                    _tensor_prescreen_index(fam_code, segments, inds, grid, max_sp, sym, accel_type, top_k=120)
                    if len(grid) > 200 else list(range(len(grid)))
                )
                tot_bars = sum(int(ctx["n"]) for ctx in segments)
                min_sig = (24 if tf_min >= 120 else 35) if tot_bars >= 5000 else max(3, tot_bars // 120)

                for gi in eval_idxs:
                    params = dict(grid[gi])
                    params["sizing_mode"] = "atr_norm"
                    params["target_risk_usd"] = t_risk
                    dm = str(params.get("dir_mode", _default_dir_mode(fam_code))).lower()
                    tested_configs += 1
                    seg_sigs = []
                    tot_cnt = 0
                    for ind in inds:
                        s, sl_a, tp_a, cnt = compute_index_signals(fam_code, ind, params, max_sp)
                        seg_sigs.append((s, sl_a, tp_a))
                        tot_cnt += cnt
                    if tot_cnt < min_sig:
                        continue

                    ev = evaluate_index_candidate(
                        segments, seg_sigs, dir_mode=dm, max_spread=max_sp,
                        rollover_flat=int(params.get("roll_flat", 0)),
                        target_risk_usd=t_risk, min_lot=min_lot, max_lot=max_lot,
                    )
                    rec: Dict[str, Any] = {
                        "candidate_id": f"{sym}_{fam_code}_M{tf_min}_{gi:04d}",
                        "symbol": sym,
                        "family": fam_code,
                        "family_name": INDEX_FAMILY_NAMES.get(fam_code, fam_code),
                        "tf": int(tf_min),
                        "dir_mode": dm,
                        "loss_cd": int(params.get("loss_cd", 0)),
                        "adv_cut": float(params.get("adv_cut", 0.0)),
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

        exported_components = _export_disc_components(disc_survivors, near_misses, mode_norm)
        finalist_pool = disc_survivors if len(disc_survivors) >= 2 else (disc_survivors + near_misses)
        # Strictly certify Discovery-viable survivors in Stage 1 (`disc_tier != "REJECTED"`)
        viable_pool = [c for c in finalist_pool if c.get("disc_tier", "REJECTED") != "REJECTED"]
        finalists = select_index_finalists(
            sym, viable_pool, is_composite=False, n_finalists=n_finalists,
            max_overlap=max_overlap, existing_disc_ts=existing_disc_ts,
        )

    tf_segments.clear()
    del tf_segments
    gc.collect()

    if not skip_holdout and finalists:
        evaluate_macro_holdout(sym, split_info, finalists, workers=workers)

    ov_pct = _normalize_overlap_pct(max_overlap)
    if not skip_holdout and finalists:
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
        kept_cert: List[Dict[str, Any]] = []
        for f in cert_ranked:
            f_disc_ts = f.get("disc_ts", [])
            f_ha_ts = f.get("holdout_era_a_ts", [])
            f_hb_ts = f.get("holdout_era_b_ts", [])
            max_peer_ov = 0.0
            matched_cid = ""
            for k in kept_cert:
                ov_d = _sym_overlap_pct(f_disc_ts, k.get("disc_ts", []))
                ov_ha = _sym_overlap_pct(f_ha_ts, k.get("holdout_era_a_ts", []))
                ov_hb = _sym_overlap_pct(f_hb_ts, k.get("holdout_era_b_ts", []))
                ov_k = max(ov_d, ov_ha, ov_hb)
                if ov_k > max_peer_ov:
                    max_peer_ov = ov_k
                    matched_cid = str(k.get("candidate_id", ""))
                if max_peer_ov >= ov_pct:
                    break
            if max_peer_ov >= ov_pct:
                orig_tier = f["holdout_tier"]
                f["raw_holdout_tier"] = orig_tier
                f["holdout_tier"] = "REJECTED_OVERLAP"
                f["overlap_rejected_against"] = matched_cid
                f["overlap_rejected_pct"] = round(max_peer_ov, 1)
                viab = dict(f.get("holdout_viability") or {})
                fr = list(viab.get("fail_reasons", []))
                fr.append(f"post_holdout_overlap={max_peer_ov:.1f}%>={ov_pct:.1f}%({matched_cid})")
                viab["fail_reasons"] = fr
                f["holdout_viability"] = viab
            else:
                kept_cert.append(f)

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

    diag_pool.sort(key=lambda x: (1 if x.get("disc_tier", "REJECTED") != "REJECTED" else 0, float(x.get("diag_score", 0.0))), reverse=True)
    report: Dict[str, Any] = {
        "symbol": sym,
        "mode": mode_norm,
        "asset_class": "index",
        "accelerator": f"{accel_type}:{accel_name}",
        "eras": [e["era_key"] for e in split_info["eras"]],
        "era_names": [e["era_key"] for e in split_info["eras"]],
        "timeframes": tfs,
        "existing_strat_count": len(existing_disc_ts),
        "max_overlap_pct": _normalize_overlap_pct(max_overlap),
        "tested_configs": int(tested_configs),
        "disc_survivors_count": len(disc_survivors),
        "exported_components_count": len(exported_components),
        "holdout_finalists_count": len(finalists),
        "certified_count": len(certified),
        "elapsed_s": round(time.time() - t0, 1),
        "top_disc_diagnostic": diag_pool[:10],
        "finalists": finalists,
    }

    comp_path = out_path_dir / f"{sym.lower()}_{mode_norm}_disc_components.json"
    comp_tmp = comp_path.with_suffix(".json.tmp")
    comp_tmp.write_text(json.dumps(exported_components, indent=2), encoding="utf-8")
    comp_tmp.replace(comp_path)

    report_path = out_path_dir / f"{sym.lower()}_{mode_norm}_report.json"
    rep_tmp = report_path.with_suffix(".json.tmp")
    rep_tmp.write_text(json.dumps(report, indent=2), encoding="utf-8")
    rep_tmp.replace(report_path)

    print(
        f"[DONE {mode_norm.upper()} {sym}] tested={tested_configs} | disc={len(disc_survivors)} | "
        f"comps={len(exported_components)} | cert={len(certified)}/{len(finalists)} | "
        f"elapsed={report['elapsed_s']}s | saved={report_path}",
        flush=True,
    )
    return report


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Equity Index Specialist Discovery & Certification Miner")
    parser.add_argument("--symbol", required=True, help="Target index symbol (SPXUSD, UKXGBP, FRXEUR, HKXHKD)")
    parser.add_argument("--mode", required=True, choices=VALID_INDEX_MODES, help="Index mining track")
    parser.add_argument("--input-root", type=Path, default=Path("/kaggle/input"), help="Input dataset root")
    parser.add_argument("--out-dir", type=Path, default=Path("/kaggle/working"), help="Output directory")
    parser.add_argument(
        "--strat-dir",
        type=Path,
        default=ROOT_DIR / "v5.1" / "strategies",
        help="Directory containing already certified <SYM>/*.py strategies for overlap screening",
    )
    parser.add_argument(
        "--comp-dirs",
        default="",
        help="Comma-separated directories to scan for *_disc_components.json (Stage 2 ix_super_comp)",
    )
    parser.add_argument("--work-dir", type=Path, default=None, help="Optional cache directory")
    parser.add_argument("--timeframes", default="", help="Optional comma-separated timeframes override (minutes)")
    parser.add_argument("--workers", type=int, default=2, help="Parallel worker count")
    parser.add_argument("--max-overlap", type=float, default=0.35, help="Max overlap threshold (fraction <=1 or pct >1)")
    parser.add_argument("--n-finalists", type=int, default=12, help="Maximum Gate-0 finalists sent to Holdout")
    parser.add_argument("--skip-holdout", action="store_true", help="Skip raw-tick Holdout evaluation")
    parser.add_argument(
        "--include-existing-components",
        action="store_true",
        help="Also scan scratch/macro_ta_waves/components_rn/<SYM>.json during ix_super_comp",
    )
    args = parser.parse_args(argv)

    tfs = [int(x.strip()) for x in str(args.timeframes).split(",") if x.strip()] or None
    comp_dirs = _parse_csv_paths(args.comp_dirs)
    run_index_specialist_miner(
        symbol=args.symbol,
        mode=args.mode,
        input_root=args.input_root,
        out_dir=args.out_dir,
        strat_dir=args.strat_dir,
        comp_dirs=comp_dirs,
        work_dir=args.work_dir,
        timeframes=tfs,
        workers=args.workers,
        max_overlap=args.max_overlap,
        n_finalists=args.n_finalists,
        skip_holdout=args.skip_holdout,
        include_existing_components=args.include_existing_components,
    )


if __name__ == "__main__":
    main()
