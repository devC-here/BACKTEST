#!/usr/bin/env python3
"""
20-Workload Strictly-Causal Intraday Strategy Library (`ta_edge_sop/intraday_families_10yr.py`)
=============================================================================================
Covers M10..H4 across 12 CPU families (F01..F12), 4 GPU deep-matrix families (G01..G04),
and 4 TPU deep-grid families (T01..T04).

Zero-lookahead guarantees:
  - Every indicator, session range, VWAP, and HTF alignment is strictly causal.
  - Exits use `build_dynamic_exit_signals_v2` with `tp_time`, `tp_stale` (5-bar underwater
    stale-loser cut), and `ind_exit`, plus weekend/gap flatting.
  - Every rendered `.py` strategy defines `Strategy` and passes Gate-0 truncation test.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

try:
    from numba import njit
except ImportError:
    def njit(*args, **kwargs):
        if len(args) == 1 and callable(args[0]) and not kwargs:
            return args[0]
        return lambda fn: fn

from tick_engine.core.causal_bars import align_htf_to_ltf, get_session_hours, resample_causal_bars
from tick_engine.core.config import get_friction_pips
from ta_edge_sop.ta_core import (
    DEFAULT_SPREAD_LIMITS,
    MACRO_13_SYMBOLS,
    _get_symbol_exec_params,
    adx,
    adx_di,
    atr,
    build_dynamic_exit_signals_v3,
    cci,
    compute_causal_week_end,
    compute_prior_day_pivots,
    compute_prior_week_pivots,
    donchian_prev,
    ema,
    er,
    get_session_dates,
    ichimoku_causal,
    macd,
    max_sl_pips_for_symbol,
    rolling_max,
    rolling_min,
    rolling_std,
    rsi,
    sma,
    stoch_kd,
    supertrend,
    williams_r,
)

from ta_edge_sop.swarm_families import (
    FAM_ADAPTIVE_MA_NAMES,
    FAM_ANCHORED_VWAP_NAMES,
    FAM_ANTIPOD_NAMES,
    FAM_ASYMMETRIC_TA_NAMES,
    FAM_CALENDAR_MACRO_NAMES,
    FAM_CROSSES_NAMES,
    FAM_EHLERS_DSP_NAMES,
    FAM_EURFRANC_NAMES,
    FAM_EUROCHF_NAMES,
    FAM_KALMAN_OU_NAMES,
    FAM_MACROH4_NAMES,
    FAM_MAJORS_NAMES,
    FAM_NONTIME_BARS_NAMES,
    FAM_OCEANIA_NAMES,
    FAM_PENDING_ENTRIES_NAMES,
    FAM_RUNNER_EXITS_NAMES,
    FAM_STRUCTURAL_NAMES,
    FAM_THINMAJORS_NAMES,
    FAM_VOL_ASYMMETRY_NAMES,
    FAM_VORTEX_AROON_NAMES,
    SWARM_FAMILY_NAMES,
    build_fam_adaptive_ma_grid,
    build_fam_anchored_vwap_grid,
    build_fam_antipod_grid,
    build_fam_asymmetric_ta_grid,
    build_fam_calendar_macro_grid,
    build_fam_crosses_grid,
    build_fam_ehlers_dsp_grid,
    build_fam_eurfranc_grid,
    build_fam_eurochf_grid,
    build_fam_kalman_ou_grid,
    build_fam_macroh4_grid,
    build_fam_majors_grid,
    build_fam_nontime_bars_grid,
    build_fam_oceania_grid,
    build_fam_pending_entries_grid,
    build_fam_runner_exits_grid,
    build_fam_structural_grid,
    build_fam_thinmajors_grid,
    build_fam_vol_asymmetry_grid,
    build_fam_vortex_aroon_grid,
    compute_fam_adaptive_ma_signals,
    compute_fam_anchored_vwap_signals,
    compute_fam_antipod_signals,
    compute_fam_asymmetric_ta_signals,
    compute_fam_calendar_macro_signals,
    compute_fam_crosses_signals,
    compute_fam_ehlers_dsp_signals,
    compute_fam_eurfranc_signals,
    compute_fam_eurochf_signals,
    compute_fam_kalman_ou_signals,
    compute_fam_macroh4_signals,
    compute_fam_majors_signals,
    compute_fam_nontime_bars_signals,
    compute_fam_oceania_signals,
    compute_fam_pending_entries_signals,
    compute_fam_runner_exits_signals,
    compute_fam_structural_signals,
    compute_fam_thinmajors_signals,
    compute_fam_vol_asymmetry_signals,
    compute_fam_vortex_aroon_signals,
    precompute_fam_adaptive_ma_indicators,
    precompute_fam_anchored_vwap_indicators,
    precompute_fam_antipod_indicators,
    precompute_fam_asymmetric_ta_indicators,
    precompute_fam_calendar_macro_indicators,
    precompute_fam_crosses_indicators,
    precompute_fam_ehlers_dsp_indicators,
    precompute_fam_eurfranc_indicators,
    precompute_fam_eurochf_indicators,
    precompute_fam_kalman_ou_indicators,
    precompute_fam_macroh4_indicators,
    precompute_fam_majors_indicators,
    precompute_fam_nontime_bars_indicators,
    precompute_fam_oceania_indicators,
    precompute_fam_pending_entries_indicators,
    precompute_fam_runner_exits_indicators,
    precompute_fam_structural_indicators,
    precompute_fam_thinmajors_indicators,
    precompute_fam_vol_asymmetry_indicators,
    precompute_fam_vortex_aroon_indicators,
)

_SWARM_PRECOMPUTE_MAP: Dict[str, Any] = {}
_SWARM_GRID_MAP: Dict[str, Any] = {}
_SWARM_SIGNALS_MAP: Dict[str, Any] = {}
for _names, _pre_fn, _grid_fn, _sig_fn in (
    (FAM_MAJORS_NAMES, precompute_fam_majors_indicators, build_fam_majors_grid, compute_fam_majors_signals),
    (FAM_CROSSES_NAMES, precompute_fam_crosses_indicators, build_fam_crosses_grid, compute_fam_crosses_signals),
    (FAM_STRUCTURAL_NAMES, precompute_fam_structural_indicators, build_fam_structural_grid, compute_fam_structural_signals),
    (FAM_ANTIPOD_NAMES, precompute_fam_antipod_indicators, build_fam_antipod_grid, compute_fam_antipod_signals),
    (FAM_EUROCHF_NAMES, precompute_fam_eurochf_indicators, build_fam_eurochf_grid, compute_fam_eurochf_signals),
    (FAM_MACROH4_NAMES, precompute_fam_macroh4_indicators, build_fam_macroh4_grid, compute_fam_macroh4_signals),
    (FAM_OCEANIA_NAMES, precompute_fam_oceania_indicators, build_fam_oceania_grid, compute_fam_oceania_signals),
    (FAM_EURFRANC_NAMES, precompute_fam_eurfranc_indicators, build_fam_eurfranc_grid, compute_fam_eurfranc_signals),
    (FAM_THINMAJORS_NAMES, precompute_fam_thinmajors_indicators, build_fam_thinmajors_grid, compute_fam_thinmajors_signals),
    (FAM_KALMAN_OU_NAMES, precompute_fam_kalman_ou_indicators, build_fam_kalman_ou_grid, compute_fam_kalman_ou_signals),
    (FAM_CALENDAR_MACRO_NAMES, precompute_fam_calendar_macro_indicators, build_fam_calendar_macro_grid, compute_fam_calendar_macro_signals),
    (FAM_VOL_ASYMMETRY_NAMES, precompute_fam_vol_asymmetry_indicators, build_fam_vol_asymmetry_grid, compute_fam_vol_asymmetry_signals),
    (FAM_ADAPTIVE_MA_NAMES, precompute_fam_adaptive_ma_indicators, build_fam_adaptive_ma_grid, compute_fam_adaptive_ma_signals),
    (FAM_VORTEX_AROON_NAMES, precompute_fam_vortex_aroon_indicators, build_fam_vortex_aroon_grid, compute_fam_vortex_aroon_signals),
    (FAM_EHLERS_DSP_NAMES, precompute_fam_ehlers_dsp_indicators, build_fam_ehlers_dsp_grid, compute_fam_ehlers_dsp_signals),
    (FAM_ANCHORED_VWAP_NAMES, precompute_fam_anchored_vwap_indicators, build_fam_anchored_vwap_grid, compute_fam_anchored_vwap_signals),
    (FAM_NONTIME_BARS_NAMES, precompute_fam_nontime_bars_indicators, build_fam_nontime_bars_grid, compute_fam_nontime_bars_signals),
    (FAM_ASYMMETRIC_TA_NAMES, precompute_fam_asymmetric_ta_indicators, build_fam_asymmetric_ta_grid, compute_fam_asymmetric_ta_signals),
    (FAM_PENDING_ENTRIES_NAMES, precompute_fam_pending_entries_indicators, build_fam_pending_entries_grid, compute_fam_pending_entries_signals),
    (FAM_RUNNER_EXITS_NAMES, precompute_fam_runner_exits_indicators, build_fam_runner_exits_grid, compute_fam_runner_exits_signals),
):
    for _fam_code in _names:
        _SWARM_PRECOMPUTE_MAP[_fam_code] = _pre_fn
        _SWARM_GRID_MAP[_fam_code] = _grid_fn
        _SWARM_SIGNALS_MAP[_fam_code] = _sig_fn

FAMILY_NAMES: Dict[str, str] = {
    "F01": "LONDON_JUDAS_ASIAN_SWEEP",
    "F02": "SESSION_VWAP_ZSCORE_IBS_SNAPBACK",
    "F03": "LONDON_NY_ORB_MICRO_BREAKOUT",
    "F04": "CONNORS_RSI2_TREND_PULLBACK",
    "F05": "KELTNER_BB_SQUEEZE_IGNITION",
    "F06": "DONCHIAN_TURTLE_SOUP_TRAP",
    "F07": "EMA_RIBBON_STAIRCASE_PULLBACK",
    "F08": "PRIOR_DAY_CAMARILLA_REACTION",
    "F09": "SUPERTREND_RSI_FAST_FLIP",
    "F10": "TICK_VOL_CLIMAX_BB_SNAPBACK",
    "F11": "NY_OVERLAP_FIX_EXHAUSTION",
    "F12": "ASIAN_CHANNEL_WEEKLY_PIVOT_SCALP",
    "G01": "GPU_ZSCORE_RSI_REGIME_MATRIX",
    "G02": "GPU_BREAKOUT_SQUEEZE_IMPULSE_MATRIX",
    "G03": "GPU_RIBBON_PULLBACK_HARMONIC_MATRIX",
    "G04": "GPU_PRICE_ACTION_ENGULFING_PINBAR_FVG_STRUCTURE",
    "T01": "TPU_SWEEP_WICK_CLIMAX_DEEP_GRID",
    "T02": "TPU_MULTI_PIVOT_CAMARILLA_WEEKLY_GRID",
    "T03": "TPU_SUPERTREND_CHANDELIER_RATIOS_GRID",
    "T04": "TPU_SESSION_TRANSITION_FIX_FLOW_GRID",
    "TA_01": "DAILY_WEEKLY_FLOOR_CAMARILLA_PIVOTS",
    "TA_02": "PRICE_ACTION_ENGULFING_PINBAR_FVG",
    "TA_03": "DONCHIAN_STRUCTURE_BREAKOUT_IMPULSE",
    "TA_04": "ASIAN_RANGE_SWEEP_JUDAS_LONDON_BREAK",
    "TA_05": "LONDON_NY_ORB_NARROW_BOX_BREAKOUT",
    "TA_06": "PDH_PDL_LIQUIDITY_SWEEP_INSIDE_NR4",
    "TA_07": "SWING_WICK_CLIMAX_LIQUIDITY_REJECTION",
    "TA_08": "DONCHIAN_TURTLE_SOUP_TRAP",
    "TA_09": "FIBONACCI_GOLDEN_POCKET_PULLBACK",
    "TA_10": "RSI_MACD_SWING_DIVERGENCE",
    "TA_11": "MACD_ZERO_CROSS_HISTOGRAM_HOOK",
    "TA_12": "ICHIMOKU_KUMO_BREAKOUT_KIJUN_BOUNCE",
    "TA_13": "ADX_DI_DIRECTIONAL_MOVEMENT_IGNITION",
    "TA_14": "EMA_RIBBON_STAIRCASE_PULLBACK",
    "TA_15": "SUPERTREND_ADX_CHANDELIER_TREND",
    "TA_16": "TTM_BOLLINGER_KELTNER_SQUEEZE",
    "TA_17": "BOLLINGER_ZSCORE_RSI_CONFLUENCE",
    "TA_18": "CONNORS_RSI2_TREND_PULLBACK",
    "TA_19": "SESSION_VWAP_DEVIATION_IBS",
    "TA_20": "CCI_WILLIAMS_R_EXHAUSTION_HOOK",
    "TA_21": "ELDER_TRIPLE_SCREEN_MTF",
    "TA_22": "ASIAN_CHANNEL_WEEKLY_PIVOT_FADE",
    "TA_23": "LONDON_WMR_FIX_OVEREXTENSION",
    "SE_01": "STRUCT_TOM_MIDMONTH_REBALANCING",
    "SE_02": "STRUCT_DOW_SESSION_LIQUIDITY_DRIFT",
    "SE_03": "STRUCT_OVERNIGHT_CARRY_QUIET_DRIFT",
    "SE_04": "STRUCT_OPEN_GAP_IMBALANCE_FADE_BREAK",
    "SE_05": "STRUCT_VOL_SPREAD_SHOCK_EXHAUSTION",
    "SE_06": "STRUCT_REALIZED_VOL_TERM_SWITCH",
    "SE_07": "STRUCT_GOTOBI_WMR_FIX_FLOW",
    "SE_08": "STRUCT_DAILY_OPEN_ADR_EXHAUSTION",
    "SE_09": "STRUCT_WEEKLY_OPEN_ANCHOR_DRIFT",
    "SE_10": "STRUCT_HTF_REGIME_PULLBACK_CONTINUATION",
    "SE_11": "STRUCT_LONDON_NY_LIQUIDITY_SWEEP_REVERSAL",
    "SE_12": "STRUCT_BREAKOUT_FIRST_PULLBACK_CONTINUATION",
    "SW_01": "SWING_DONCHIAN_MACRO_BREAKOUT",
    "SW_02": "SWING_MTF_EMA_PULLBACK_CONTINUATION",
    "SW_03": "SWING_WEEKLY_EXTREME_ZSCORE_REVERSION",
    "SW_04": "SWING_VOL_COMPRESSION_REGIME_EXPANSION",
    "SW_05": "SWING_PRIOR_WEEK_HL_SWEEP_AND_BREAK",
    "SW_06": "SWING_FAKEY_INSIDE_TRAP_AND_BOS",
    "MR_01": "OU_ZSCORE_LOW_ER_EQUILIBRIUM_FADE",
    "MR_02": "KELTNER_STOCH_EXTREME_SNAPBACK",
    "MR_03": "MULTI_DAY_RANGE_QUANTILE_SWEEP_FADE",
    "MR_04": "SESSION_HANDOFF_OVEREXTENSION_SNAPBACK",
    **SWARM_FAMILY_NAMES,
}

TA_ID_TO_BASE: Dict[str, str] = {
    "TA_01": "T02",
    "TA_02": "G04",
    "TA_03": "G02",
    "TA_04": "F01",
    "TA_05": "F03",
    "TA_06": "TA_06",
    "TA_07": "T01",
    "TA_08": "F06",
    "TA_09": "TA_09",
    "TA_10": "TA_10",
    "TA_11": "TA_11",
    "TA_12": "TA_12",
    "TA_13": "TA_13",
    "TA_14": "G03",
    "TA_15": "T03",
    "TA_16": "F05",
    "TA_17": "G01",
    "TA_18": "F04",
    "TA_19": "F02",
    "TA_20": "TA_20",
    "TA_21": "TA_21",
    "TA_22": "F12",
    "TA_23": "T04",
    "SE_01": "SE_01",
    "SE_02": "SE_02",
    "SE_03": "SE_03",
    "SE_04": "SE_04",
    "SE_05": "SE_05",
    "SE_06": "SE_06",
    "SE_07": "SE_07",
    "SE_08": "SE_08",
    "SE_09": "SE_09",
    "SE_10": "SE_10",
    "SE_11": "SE_11",
    "SE_12": "SE_12",
    "SW_01": "SW_01",
    "SW_02": "SW_02",
    "SW_03": "SW_03",
    "SW_04": "SW_04",
    "SW_05": "SW_05",
    "SW_06": "SW_06",
    "MR_01": "MR_01",
    "MR_02": "MR_02",
    "MR_03": "MR_03",
    "MR_04": "MR_04",
    **{k: k for k in SWARM_FAMILY_NAMES},
}


def resolve_family_code(family: str) -> str:
    fam = str(family).upper()
    return TA_ID_TO_BASE.get(fam, fam)


def _shift_past(x: np.ndarray, k: int = 1) -> np.ndarray:
    out = np.full(len(x), np.nan, dtype=np.float64)
    if len(x) > k:
        out[k:] = x[:-k]
    return out


@njit(cache=True)
def _causal_ha_open(o: np.ndarray, ha_c: np.ndarray) -> np.ndarray:
    n = len(o)
    out = np.empty(n, dtype=np.float64)
    if n == 0:
        return out
    out[0] = 0.5 * (o[0] + ha_c[0])
    for i in range(1, n):
        out[i] = 0.5 * (out[i - 1] + ha_c[i - 1])
    return out


def _causal_session_box(
    h: np.ndarray, l: np.ndarray, s_dates: np.ndarray, o_hr: np.ndarray,
    box_start_hr: int, box_end_hr: int, min_bars: int = 1,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(h)
    box_h = np.full(n, np.nan, dtype=np.float64)
    box_l = np.full(n, np.nan, dtype=np.float64)
    box_ok = np.zeros(n, dtype=bool)
    cur_d = None
    cur_h = -1e18
    cur_l = 1e18
    cnt = 0
    for i in range(n):
        d = s_dates[i]
        if d != cur_d:
            cur_d = d
            cur_h = -1e18
            cur_l = 1e18
            cnt = 0
        hr = int(o_hr[i])
        if box_start_hr <= hr < box_end_hr:
            if h[i] > cur_h:
                cur_h = h[i]
            if l[i] < cur_l:
                cur_l = l[i]
            cnt += 1
        elif hr >= box_end_hr and cnt >= min_bars:
            box_h[i] = cur_h
            box_l[i] = cur_l
            box_ok[i] = True
    return box_h, box_l, box_ok


def _causal_session_vwap(
    h: np.ndarray, l: np.ndarray, c: np.ndarray, vol: np.ndarray, s_dates: np.ndarray,
) -> np.ndarray:
    n = len(c)
    vwap = np.full(n, np.nan, dtype=np.float64)
    cur_d = None
    cum_pv = 0.0
    cum_v = 0.0
    for i in range(n):
        if s_dates[i] != cur_d:
            cur_d = s_dates[i]
            cum_pv = 0.0
            cum_v = 0.0
        v = max(float(vol[i]), 1.0)
        tp = (h[i] + l[i] + c[i]) / 3.0
        cum_pv += tp * v
        cum_v += v
        vwap[i] = cum_pv / cum_v
    return vwap


def precompute_family_indicators(family: str, ctx: Dict[str, Any]) -> Dict[str, Any]:
    fam = resolve_family_code(family)
    ps = float(ctx["ps"])
    tf_min = int(ctx["tf"])
    bars = ctx["bars"]
    o, h, l, c = ctx["o"], ctx["h"], ctx["l"], ctx["c"]
    vol = bars["vol"].to_numpy(np.float64) if "vol" in bars.columns else np.ones(len(c), dtype=np.float64)
    o_hr = ctx["o_hr"]
    c_hr = ctx["c_hr"]
    atr14 = atr(h, l, c, 14)
    atr14_pips = atr14 / ps
    rng = np.maximum(h - l, 1e-12)
    ibs = (c - l) / rng
    sp = np.asarray(ctx["sp"], dtype=np.float64)
    if "bo" in ctx and "ac" in ctx:
        bo, bh, bl, bc = ctx["bo"], ctx["bh"], ctx["bl"], ctx["bc"]
        ao, ah, al, ac = ctx["ao"], ctx["ah"], ctx["al"], ctx["ac"]
    else:
        half_sp = 0.5 * sp * ps
        wick_pad = 0.20 * sp * ps
        bo, bh, bl, bc = o - half_sp, h - half_sp, l - half_sp - wick_pad, c - half_sp
        ao, ah, al, ac = o + half_sp, h + half_sp + wick_pad, l + half_sp, c + half_sp

    po = _shift_past(o, 1)
    pc_arr = _shift_past(c, 1)
    ind: Dict[str, Any] = {
        "symbol": str(ctx.get("symbol", "")),
        "n": int(ctx["n"]),
        "tf": tf_min,
        "ps": ps,
        "o": o, "h": h, "l": l, "c": c,
        "bo": bo, "bh": bh, "bl": bl, "bc": bc,
        "ao": ao, "ah": ah, "al": al, "ac": ac,
        "vol": vol,
        "sp": sp,
        "o_hr": o_hr,
        "c_hr": c_hr,
        "fri_close": ctx.get("fri_close", np.zeros(len(c), dtype=np.uint8)),
        "week_end": ctx["week_end"],
        "atr14": atr14,
        "atr14_pips": atr14_pips,
        "ibs": ibs,
        "rng": rng,
        "body_ratio": np.abs(c - o) / rng,
        "dn_wick": (np.minimum(o, c) - l) / rng,
        "up_wick": (h - np.maximum(o, c)) / rng,
        "bull_eng": np.isfinite(po) & (pc_arr < po) & (c > o) & (c >= po) & (o <= pc_arr),
        "bear_eng": np.isfinite(po) & (pc_arr > po) & (c < o) & (c <= po) & (o >= pc_arr),
        "prev_c": pc_arr,
        "prev_h": _shift_past(h, 1),
        "prev_l": _shift_past(l, 1),
        "atr_rel": np.asarray(ctx["atr_rel"], dtype=np.float64),
        "er20": np.asarray(ctx["er20"], dtype=np.float64),
        "h4_adx14": np.asarray(ctx.get("h4_adx14", np.full(len(c), 20.0)), dtype=np.float64),
        "h4_bull": np.asarray(ctx["h4_bull"], dtype=bool),
        "h4_bear": np.asarray(ctx["h4_bear"], dtype=bool),
        "h4_not_strong_bear": np.asarray(ctx["h4_not_strong_bear"], dtype=bool),
        "h4_not_strong_bull": np.asarray(ctx["h4_not_strong_bull"], dtype=bool),
    }

    if fam in ("F01", "F02", "F03", "F08", "F12", "T02", "TA_06", "SW_05"):
        ind["s_dates"] = get_session_dates(bars, timeframe_min=tf_min)

    if fam == "F01":
        ah, al, aok = _causal_session_box(h, l, ind["s_dates"], o_hr, 0, 6, min_bars=max(1, 120 // tf_min))
        ind["asian_h"], ind["asian_l"], ind["asian_ok"] = ah, al, aok
    elif fam == "F02":
        vwap = _causal_session_vwap(h, l, c, vol, ind["s_dates"])
        dev = c - vwap
        z_vwap = dev / np.maximum(rolling_std(dev, 20), 1e-12)
        ind["vwap"] = vwap
        ind["z_vwap"] = z_vwap
        ind["pz_vwap"] = _shift_past(z_vwap, 1)
    elif fam == "F03":
        lh, ll, lok = _causal_session_box(h, l, ind["s_dates"], o_hr, 6, 8, min_bars=max(1, 60 // tf_min))
        nh, nl, nok = _causal_session_box(h, l, ind["s_dates"], o_hr, 12, 14, min_bars=max(1, 60 // tf_min))
        ind["lon_h"], ind["lon_l"], ind["lon_ok"] = lh, ll, lok
        ind["ny_h"], ind["ny_l"], ind["ny_ok"] = nh, nl, nok
    elif fam == "F04":
        ind["rsi2"] = rsi(c, 2)
        ind["rsi3"] = rsi(c, 3)
        ind["ema5"] = ema(c, 5)
        ind["ema50"] = ema(c, 50)
        ind["ema100"] = ema(c, 100)
    elif fam == "F05":
        sma20 = sma(c, 20)
        sd20 = rolling_std(c, 20)
        bb_w = 4.0 * sd20
        kc_w = 3.0 * atr14
        sqz = (bb_w < kc_w)
        sqz_prev = _shift_past(sqz.astype(np.float64), 1) == 1.0
        sqz_prev2 = _shift_past(sqz.astype(np.float64), 2) == 1.0
        ind["ema10"] = ema(c, 10)
        ind["sqz_rel"] = (~sqz) & (sqz_prev | sqz_prev2)
        ind["bb_up"] = sma20 + 2.0 * sd20
        ind["bb_dn"] = sma20 - 2.0 * sd20
    elif fam == "F06":
        for p in (14, 20, 28):
            dh, dl = donchian_prev(h, l, p)
            ind[f"dh_{p}"] = dh
            ind[f"dl_{p}"] = dl
    elif fam == "F07":
        ind["ema8"] = ema(c, 8)
        ind["ema21"] = ema(c, 21)
        ind["ema55"] = ema(c, 55)
    elif fam in ("F08", "T02"):
        pivs = compute_prior_day_pivots(bars, min_bars_per_day=max(4, (10 * 60) // tf_min), timeframe_min=tf_min)
        wpivs = compute_prior_week_pivots(bars, min_bars_per_week=max(12, (40 * 60) // tf_min), timeframe_min=tf_min)
        n = int(ctx["n"])
        h3 = np.full(n, np.nan); l3 = np.full(n, np.nan)
        h4 = np.full(n, np.nan); l4 = np.full(n, np.nan)
        s1 = np.full(n, np.nan); r1 = np.full(n, np.nan)
        ph = np.full(n, np.nan); pl = np.full(n, np.nan)
        pp = np.full(n, np.nan); ins = np.zeros(n, dtype=bool)
        ws1 = np.full(n, np.nan); wr1 = np.full(n, np.nan); wpp = np.full(n, np.nan)
        sd_arr = ind["s_dates"]
        iso = pd.DatetimeIndex(sd_arr).isocalendar()
        yw_arr = (iso.year.to_numpy(dtype=np.int64) * 100) + iso.week.to_numpy(dtype=np.int64)
        for i in range(n):
            pv = pivs.get(sd_arr[i])
            if pv is not None:
                h3[i] = pv["cam_H3"]; l3[i] = pv["cam_L3"]
                h4[i] = pv["cam_H4"]; l4[i] = pv["cam_L4"]
                s1[i] = pv["S1"]; r1[i] = pv["R1"]
                ph[i] = pv["prev_H"]; pl[i] = pv["prev_L"]
                pp[i] = pv["P"]; ins[i] = bool(pv.get("is_inside_day", False))
            wp = wpivs.get(int(yw_arr[i]))
            if wp is not None:
                ws1[i] = wp["WS1"]; wr1[i] = wp["WR1"]; wpp[i] = wp["WP"]
        ind["cam_h3"], ind["cam_l3"] = h3, l3
        ind["cam_h4"], ind["cam_l4"] = h4, l4
        ind["d_s1"], ind["d_r1"], ind["d_pp"] = s1, r1, pp
        ind["d_ph"], ind["d_pl"], ind["d_inside"] = ph, pl, ins
        ind["w_s1"], ind["w_r1"], ind["w_pp"] = ws1, wr1, wpp
    elif fam == "F09":
        for mult in (1.8, 2.2, 2.6):
            st_d, _ = supertrend(h, l, c, 10, mult)
            ind[f"st_dir_{mult}"] = st_d
            ind[f"st_prev_{mult}"] = _shift_past(st_d.astype(np.float64), 1)
        ind["rsi14"] = rsi(c, 14)
    elif fam == "F10":
        sma20 = sma(c, 20)
        sd20 = rolling_std(c, 20)
        vsma = np.maximum(sma(vol, 20), 1.0)
        ind["sma20"] = sma20
        ind["sd20"] = sd20
        ind["vratio"] = vol / vsma
    elif fam == "F11":
        ema20 = ema(c, 20)
        ema34 = ema(c, 34)
        k_st, d_st = stoch_kd(h, l, c, 14, 3, 3)
        ind["ema20"] = ema20
        ind["dist_atr"] = (c - ema34) / np.maximum(atr14, 1e-12)
        ind["pdist_atr"] = _shift_past(ind["dist_atr"], 1)
        ind["k_st"] = k_st
        ind["d_st"] = d_st
    elif fam == "F12":
        sma16 = sma(c, 16)
        sd16 = np.maximum(rolling_std(c, 16), 1e-12)
        z16 = (c - sma16) / sd16
        ind["sma16"] = sma16
        ind["z16"] = z16
        ind["pz16"] = _shift_past(z16, 1)
        wpivs = compute_prior_week_pivots(bars, min_bars_per_week=max(12, (40 * 60) // tf_min), timeframe_min=tf_min)
        n = int(ctx["n"])
        ws1 = np.full(n, np.nan); wr1 = np.full(n, np.nan); wpp = np.full(n, np.nan)
        sd_arr = ind["s_dates"]
        iso = pd.DatetimeIndex(sd_arr).isocalendar()
        yw_arr = (iso.year.to_numpy(dtype=np.int64) * 100) + iso.week.to_numpy(dtype=np.int64)
        for i in range(n):
            wp = wpivs.get(int(yw_arr[i]))
            if wp is not None:
                ws1[i] = wp["WS1"]; wr1[i] = wp["WR1"]; wpp[i] = wp["WP"]
        ind["w_s1"], ind["w_r1"], ind["w_pp"] = ws1, wr1, wpp
    elif fam == "G01":
        for zl in (12, 20, 34):
            sm = sma(c, zl)
            sd = np.maximum(rolling_std(c, zl), 1e-12)
            z = (c - sm) / sd
            ind[f"sma_{zl}"] = sm
            ind[f"z_{zl}"] = z
            ind[f"pz_{zl}"] = _shift_past(z, 1)
        for rl in (3, 7, 14):
            ind[f"rsi_{rl}"] = rsi(c, rl)
    elif fam == "G02":
        for dp in (10, 18, 30, 48):
            dh, dl = donchian_prev(h, l, dp)
            ind[f"dh_{dp}"] = dh
            ind[f"dl_{dp}"] = dl
        ind["ema20"] = ema(c, 20)
    elif fam == "G03":
        for f_p, m_p, s_p in ((8, 21, 55), (13, 34, 89), (5, 15, 40)):
            ind[f"ema_{f_p}"] = ema(c, f_p)
            ind[f"ema_{m_p}"] = ema(c, m_p)
            ind[f"ema_{s_p}"] = ema(c, s_p)
        ind["rsi3"] = rsi(c, 3)
        k_st, d_st = stoch_kd(h, l, c, 14, 3, 3)
        ind["k_st"] = k_st
        ind["d_st"] = d_st
    elif fam == "G04":
        po = _shift_past(o, 1)
        pc = ind["prev_c"]
        n = int(ctx["n"])
        ind["bull_eng"] = np.isfinite(po) & (pc < po) & (c > o) & (c >= po) & (o <= pc)
        ind["bear_eng"] = np.isfinite(po) & (pc > po) & (c < o) & (c <= po) & (o >= pc)
        ind["dn_wick"] = (np.minimum(o, c) - l) / rng
        ind["up_wick"] = (h - np.maximum(o, c)) / rng
        ind["ema21"] = ema(c, 21)
        ind["ema55"] = ema(c, 55)
        for sw in (10, 20):
            dh, dl = donchian_prev(h, l, sw)
            ind[f"dh_{sw}"] = dh
            ind[f"dl_{sw}"] = dl
        in_bull_fvg = np.zeros(n, dtype=bool)
        in_bear_fvg = np.zeros(n, dtype=bool)
        b_act = False; b_bot = 0.0; b_top = 0.0; b_age = 0
        s_act = False; s_bot = 0.0; s_top = 0.0; s_age = 0
        for i in range(n):
            if b_act:
                b_age += 1
                if c[i] <= b_bot or b_age > 12:
                    b_act = False
                elif l[i] <= b_top and c[i] > b_bot:
                    in_bull_fvg[i] = True
            if s_act:
                s_age += 1
                if c[i] >= s_top or s_age > 12:
                    s_act = False
                elif h[i] >= s_bot and c[i] < s_top:
                    in_bear_fvg[i] = True
            if i >= 2 and np.isfinite(atr14[i]):
                if l[i] > h[i - 2] + 0.15 * atr14[i]:
                    b_act = True; b_bot = h[i - 2]; b_top = l[i]; b_age = 0
                if h[i] < l[i - 2] - 0.15 * atr14[i]:
                    s_act = True; s_bot = h[i]; s_top = l[i - 2]; s_age = 0
        ind["in_bull_fvg"] = in_bull_fvg
        ind["in_bear_fvg"] = in_bear_fvg
    elif fam == "T01":
        vsma = np.maximum(sma(vol, 20), 1.0)
        ind["vratio"] = vol / vsma
        ind["up_wick"] = (h - np.maximum(o, c)) / rng
        ind["dn_wick"] = (np.minimum(o, c) - l) / rng
        for sw in (8, 16, 28):
            dh, dl = donchian_prev(h, l, sw)
            ind[f"dh_{sw}"] = dh
            ind[f"dl_{sw}"] = dl
        ind["ema20"] = ema(c, 20)
    elif fam == "T03":
        for sp_p in (7, 10, 14):
            for mult in (1.8, 2.4, 3.0):
                st_d, _ = supertrend(h, l, c, sp_p, mult)
                ind[f"st_{sp_p}_{mult}"] = st_d
                ind[f"pst_{sp_p}_{mult}"] = _shift_past(st_d.astype(np.float64), 1)
        ind["adx14"] = adx(h, l, c, 14)
        ind["hh20"] = rolling_max(h, 20)
        ind["ll20"] = rolling_min(l, 20)
    elif fam == "T04":
        e13 = ema(c, 13); e34 = ema(c, 34)
        ind["e13"] = e13
        ind["dist13"] = (c - e13) / np.maximum(atr14, 1e-12)
        ind["pdist13"] = _shift_past(ind["dist13"], 1)
        ind["dist34"] = (c - e34) / np.maximum(atr14, 1e-12)
        ind["pdist34"] = _shift_past(ind["dist34"], 1)
        ind["rsi5"] = rsi(c, 5)
    elif fam == "TA_06":
        pivs = compute_prior_day_pivots(bars, min_bars_per_day=max(4, (10 * 60) // tf_min), timeframe_min=tf_min)
        n = int(ctx["n"])
        ph = np.full(n, np.nan); pl = np.full(n, np.nan); ins = np.zeros(n, dtype=bool)
        sd_arr = ind["s_dates"]
        for i in range(n):
            pv = pivs.get(sd_arr[i])
            if pv is not None:
                ph[i] = pv["prev_H"]; pl[i] = pv["prev_L"]; ins[i] = bool(pv.get("is_inside_day", False))
        ind["d_ph"], ind["d_pl"], ind["d_inside"] = ph, pl, ins
        ind["nr4"] = rng < _shift_past(rolling_min(rng, 3), 1)
    elif fam == "TA_09":
        ind["ema50"] = ema(c, 50)
        for sw in (16, 32):
            ind[f"hh_{sw}"] = _shift_past(rolling_max(h, sw), 1)
            ind[f"ll_{sw}"] = _shift_past(rolling_min(l, sw), 1)
    elif fam == "TA_10":
        r14 = rsi(c, 14)
        _, _, m_hist = macd(c, 12, 26, 9)
        ind["rsi14"] = r14
        ind["m_hist"] = m_hist
        for k in (8, 16):
            ind[f"pl_{k}"] = _shift_past(rolling_min(l, k), 3)
            ind[f"ph_{k}"] = _shift_past(rolling_max(h, k), 3)
            ind[f"pr_min_{k}"] = _shift_past(rolling_min(r14, k), 3)
            ind[f"pr_max_{k}"] = _shift_past(rolling_max(r14, k), 3)
            ind[f"pm_min_{k}"] = _shift_past(rolling_min(m_hist, k), 3)
            ind[f"pm_max_{k}"] = _shift_past(rolling_max(m_hist, k), 3)
    elif fam == "TA_11":
        ind["ema50"] = ema(c, 50)
        for fp, sp_p in ((8, 21), (12, 26)):
            ln, sg, hs = macd(c, fp, sp_p, 9)
            ind[f"ml_{fp}"] = ln; ind[f"ms_{fp}"] = sg; ind[f"mh_{fp}"] = hs
            ind[f"pml_{fp}"] = _shift_past(ln, 1); ind[f"pms_{fp}"] = _shift_past(sg, 1)
            ind[f"pmh1_{fp}"] = _shift_past(hs, 1); ind[f"pmh2_{fp}"] = _shift_past(hs, 2)
    elif fam == "TA_12":
        tk, kj, sa, sb = ichimoku_causal(h, l, 9, 26, 52)
        ind["tk"], ind["kj"] = tk, kj
        ind["kumo_top"] = np.maximum(sa, sb)
        ind["kumo_bot"] = np.minimum(sa, sb)
    elif fam == "TA_13":
        av, pdi, ndi = adx_di(h, l, c, 14)
        ind["adx14"] = av; ind["padx14"] = _shift_past(av, 1)
        ind["pdi"] = pdi; ind["ppdi"] = _shift_past(pdi, 1)
        ind["ndi"] = ndi; ind["pndi"] = _shift_past(ndi, 1)
        ind["ema50"] = ema(c, 50)
    elif fam == "TA_20":
        for cp in (14, 20):
            cv = cci(h, l, c, cp)
            ind[f"cci_{cp}"] = cv; ind[f"pcci_{cp}"] = _shift_past(cv, 1)
        wr = williams_r(h, l, c, 14)
        ind["wr14"] = wr; ind["pwr14"] = _shift_past(wr, 1)
        ind["ema50"] = ema(c, 50)
    elif fam == "TA_21":
        r5 = rsi(c, 5)
        k_st, _ = stoch_kd(h, l, c, 14, 3, 3)
        ind["prsi5_min2"] = _shift_past(rolling_min(r5, 2), 1)
        ind["prsi5_max2"] = _shift_past(rolling_max(r5, 2), 1)
        ind["pk_min2"] = _shift_past(rolling_min(k_st, 2), 1)
        ind["pk_max2"] = _shift_past(rolling_max(k_st, 2), 1)
        ind["ema20"] = ema(c, 20)
    elif fam in ("SE_01", "SE_02", "SE_03", "SE_04", "SE_05", "SE_06", "SE_07", "SE_08", "SE_09", "SE_10", "SE_11", "SE_12"):
        ind["dom"] = bars.index.day.to_numpy(np.int8)
        ind["gap_atr"] = (o - pc_arr) / np.maximum(atr14, 1e-12)
        ind["vratio"] = vol / np.maximum(sma(vol, 20), 1.0)
        sp_med = pd.Series(sp).rolling(40, min_periods=10).median().to_numpy(np.float64)
        ind["sp_ratio"] = sp / np.maximum(sp_med, 0.1)
        ind["prev_sp_ratio"] = _shift_past(ind["sp_ratio"], 1)
        ind["prev_vratio"] = _shift_past(ind["vratio"], 1)
        ind["prev_rng_atr"] = _shift_past((h - l) / np.maximum(atr14, 1e-12), 1)
        ind["prev_bull"] = _shift_past((c > o).astype(np.float64), 1) > 0.5
        ind["prev_bear"] = _shift_past((c < o).astype(np.float64), 1) > 0.5
        log_hl = np.log(np.maximum(h / np.maximum(l, 1e-12), 1.0 + 1e-12))
        rv5 = pd.Series(log_hl ** 2).rolling(5, min_periods=5).mean().to_numpy(np.float64)
        rv40 = pd.Series(log_hl ** 2).rolling(40, min_periods=20).mean().to_numpy(np.float64)
        ind["rv_ratio"] = np.sqrt(np.maximum(rv5, 0.0) / np.maximum(rv40, 1e-12))
        ind["prv_ratio"] = _shift_past(ind["rv_ratio"], 1)
        ind["ret_5"] = (c - _shift_past(c, 5)) / np.maximum(atr14, 1e-12)
        d_ord = bars.index.normalize().asi8
        new_day = np.empty(len(c), dtype=bool)
        new_day[0] = True
        new_day[1:] = d_ord[1:] != d_ord[:-1]
        day_open = pd.Series(np.where(new_day, o, np.nan)).ffill().to_numpy(np.float64)
        ind["day_ext_atr"] = (c - day_open) / np.maximum(atr14, 1e-12)
        w_ord = bars.index.to_period("W").asi8
        new_wk = np.empty(len(c), dtype=bool)
        new_wk[0] = True
        new_wk[1:] = w_ord[1:] != w_ord[:-1]
        wk_open = pd.Series(np.where(new_wk, o, np.nan)).ffill().to_numpy(np.float64)
        ind["wk_ext_atr"] = (c - wk_open) / np.maximum(atr14, 1e-12)
        ind["e21"] = ema(c, 21)
        for lb_k in (12, 20, 32, 36):
            ind[f"hh{lb_k}"] = _shift_past(rolling_max(h, lb_k), 1)
            ind[f"ll{lb_k}"] = _shift_past(rolling_min(l, lb_k), 1)
        for lb_b in (20, 36):
            hh_b, ll_b = ind[f"hh{lb_b}"], ind[f"ll{lb_b}"]
            ind[f"brk_u{lb_b}"] = _shift_past(pd.Series(((c > hh_b) & np.isfinite(hh_b)).astype(np.float64)).rolling(6, min_periods=1).max().to_numpy(np.float64), 1) > 0.5
            ind[f"brk_d{lb_b}"] = _shift_past(pd.Series(((c < ll_b) & np.isfinite(ll_b)).astype(np.float64)).rolling(6, min_periods=1).max().to_numpy(np.float64), 1) > 0.5
    elif fam == "SW_01":
        for dp in (24, 42, 64):
            dh, dl = donchian_prev(h, l, dp)
            ind[f"sw_dh_{dp}"] = dh
            ind[f"sw_dl_{dp}"] = dl
        ind["sw_e20"] = ema(c, 20)
        ind["sw_e30"] = ema(c, 30)
        ind["sw_e60"] = ema(c, 60)
        st_d, _ = supertrend(h, l, c, 14, 2.5)
        ind["sw_st"] = st_d
    elif fam == "SW_02":
        ind["sw_e21"] = ema(c, 21)
        ind["sw_e55"] = ema(c, 55)
        ind["sw_e120"] = ema(c, 120)
        r5 = rsi(c, 5)
        ind["sw_rsi5"] = r5
        ind["sw_prsi5"] = _shift_past(r5, 1)
        ind["sw_adx14"] = adx(h, l, c, 14)
    elif fam == "SW_03":
        for zl in (40, 72):
            sm = sma(c, zl)
            sd = np.maximum(rolling_std(c, zl), 1e-12)
            z = (c - sm) / sd
            ind[f"sw_sm_{zl}"] = sm
            ind[f"sw_z_{zl}"] = z
            ind[f"sw_pz_{zl}"] = _shift_past(z, 1)
        ind["sw_rsi14"] = rsi(c, 14)
        ind["sw_adx14"] = adx(h, l, c, 14)
    elif fam == "SW_04":
        atr_sma60 = np.maximum(sma(atr14, 60), 1e-12)
        ind["sw_atr_comp4"] = _shift_past(rolling_min(atr14 / atr_sma60, 4), 1)
        for dp in (20, 36):
            dh, dl = donchian_prev(h, l, dp)
            ind[f"sw_dh_{dp}"] = dh
            ind[f"sw_dl_{dp}"] = dl
        av, pdi, ndi = adx_di(h, l, c, 14)
        ind["sw_adx14"] = av
        ind["sw_pdi"] = pdi
        ind["sw_ndi"] = ndi
        ind["sw_e34"] = ema(c, 34)
    elif fam == "SW_05":
        wpivs = compute_prior_week_pivots(bars, min_bars_per_week=max(10, (36 * 60) // tf_min), timeframe_min=tf_min)
        n = int(ctx["n"])
        w_ph = np.full(n, np.nan); w_pl = np.full(n, np.nan)
        w_pp = np.full(n, np.nan); w_r1 = np.full(n, np.nan); w_s1 = np.full(n, np.nan)
        sd_arr = ind["s_dates"]
        iso = pd.DatetimeIndex(sd_arr).isocalendar()
        yw_arr = (iso.year.to_numpy(dtype=np.int64) * 100) + iso.week.to_numpy(dtype=np.int64)
        for i in range(n):
            wp = wpivs.get(int(yw_arr[i]))
            if wp is not None:
                w_ph[i] = wp["prev_wH"]; w_pl[i] = wp["prev_wL"]
                w_pp[i] = wp["WP"]; w_r1[i] = wp["WR1"]; w_s1[i] = wp["WS1"]
        ind["w_ph"] = w_ph
        ind["w_pl"] = w_pl
        ind["w_pp"] = w_pp
        ind["w_r1"] = w_r1
        ind["w_s1"] = w_s1
        ind["sw5_e34"] = ema(c, 34)
    elif fam == "SW_06":
        h1 = _shift_past(h, 1)
        l1 = _shift_past(l, 1)
        h2 = _shift_past(h, 2)
        l2 = _shift_past(l, 2)
        ind["sw6_h1"] = h1
        ind["sw6_l1"] = l1
        ind["sw6_was_ib"] = np.isfinite(h2) & (h1 < h2) & (l1 > l2)
        ha_c = 0.25 * (o + h + l + c)
        ha_o = _causal_ha_open(o, ha_c)
        ind["sw6_ha_bull"] = ha_c > ha_o
        ind["sw6_ha_bear"] = ha_c < ha_o
        for sw_lb in (12, 24):
            ind[f"sw6_sh_{sw_lb}"] = _shift_past(rolling_max(h, sw_lb), 1)
            ind[f"sw6_sl_{sw_lb}"] = _shift_past(rolling_min(l, sw_lb), 1)
        ind["sw6_e34"] = ema(c, 34)
    elif fam == "MR_01":
        for zl in (24, 48):
            sm = sma(c, zl)
            sd = np.maximum(rolling_std(c, zl), 1e-12)
            z = (c - sm) / sd
            ind[f"mr1_sm_{zl}"] = sm
            ind[f"mr1_z_{zl}"] = z
            ind[f"mr1_pz_{zl}"] = _shift_past(z, 1)
        r7 = rsi(c, 7)
        ind["mr1_pr7"] = _shift_past(r7, 1)
    elif fam == "MR_02":
        e20 = ema(c, 20)
        k_st, d_st = stoch_kd(h, l, c, 14, 3, 3)
        ind["mr2_e20"] = e20
        ind["mr2_k"] = k_st
        ind["mr2_pk"] = _shift_past(k_st, 1)
        ind["mr2_d"] = d_st
        ind["mr2_low_d"] = (l - e20) / np.maximum(atr14, 1e-12)
        ind["mr2_high_d"] = (h - e20) / np.maximum(atr14, 1e-12)
    elif fam == "MR_03":
        for lb in (20, 36, 56):
            ind[f"mr3_hh_{lb}"] = _shift_past(rolling_max(h, lb), 1)
            ind[f"mr3_ll_{lb}"] = _shift_past(rolling_min(l, lb), 1)
        ind["mr3_r14"] = rsi(c, 14)
    elif fam == "MR_04":
        d_ord = bars.index.normalize().asi8
        new_day = np.empty(len(c), dtype=bool)
        if len(c) > 0:
            new_day[0] = True
            if len(c) > 1:
                new_day[1:] = d_ord[1:] != d_ord[:-1]
        day_open = pd.Series(np.where(new_day, o, np.nan)).ffill().to_numpy(np.float64)
        ind["mr4_pday_ext"] = _shift_past((c - day_open) / np.maximum(atr14, 1e-12), 1)
        ind["mr4_pret4"] = _shift_past((c - _shift_past(c, 4)) / np.maximum(atr14, 1e-12), 1)
        ind["mr4_e16"] = ema(c, 16)
    ind["c_dow"] = ctx["c_dow"] if "c_dow" in ctx else ctx["bars"].index.dayofweek.to_numpy(np.int8)
    ind["d1_bull"] = ctx.get("d1_bull", ctx["h4_bull"])
    ind["d1_bear"] = ctx.get("d1_bear", ctx["h4_bear"])
    ind["d1_not_runaway_bear"] = ctx.get("d1_not_runaway_bear", ctx["h4_not_strong_bear"])
    ind["d1_not_runaway_bull"] = ctx.get("d1_not_runaway_bull", ctx["h4_not_strong_bull"])
    ind["h4_adx14"] = ctx.get("h4_adx14", np.full(len(c), 20.0, dtype=np.float64))
    if fam in _SWARM_PRECOMPUTE_MAP:
        _SWARM_PRECOMPUTE_MAP[fam](fam, ctx, ind)
    return ind


def build_family_grid(family: str) -> List[Dict[str, Any]]:
    fam = resolve_family_code(family)
    if fam in _SWARM_GRID_MAP:
        return _SWARM_GRID_MAP[fam](fam)
    grid: List[Dict[str, Any]] = []
    brackets = ((1.1, 2.2, 12), (1.4, 2.8, 20), (1.7, 3.4, 30), (1.3, 2.0, 14))
    exits = ("tp_time", "be_ratchet", "ratchet_stale", "ind_exit")

    if fam == "F01":
        for mode in ("sweep_fade", "london_break"):
            for thr in (0.9, 1.5):
                for ex in exits:
                    for sl_m, tp_m, mh in brackets:
                        grid.append({"mode": mode, "thr": thr, "exit_mode": ex, "sl_m": sl_m, "tp_m": tp_m, "max_hold": mh, "atr_max": 1.65})
    elif fam == "F02":
        for z_th in (1.4, 1.8):
            for ibs_th in (0.32, 0.45):
                for sess in ("london_ny", "all_clean"):
                    for ex in exits:
                        for sl_m, tp_m, mh in ((1.2, 2.4, 14), (1.5, 3.0, 22), (1.3, 2.0, 10)):
                            grid.append({"z_th": z_th, "ibs_th": ibs_th, "sess": sess, "exit_mode": ex, "sl_m": sl_m, "tp_m": tp_m, "max_hold": mh, "atr_max": 1.55})
    elif fam == "F03":
        for box_mode in ("both", "london"):
            for max_rng in (2.4, 3.8):
                for ex in ("tp_time", "tp_stale"):
                    for sl_m, tp_m, mh in brackets:
                        grid.append({"box_mode": box_mode, "max_rng_atr": max_rng, "exit_mode": ex, "sl_m": sl_m, "tp_m": tp_m, "max_hold": mh, "atr_max": 1.65})
    elif fam == "F04":
        for rsi_len in (2, 3):
            for rsi_th in (15.0, 25.0):
                for sess in ("london_ny", "all_clean"):
                    for ex in exits:
                        for sl_m, tp_m, mh in ((1.1, 2.2, 10), (1.4, 2.8, 16), (1.6, 3.2, 24)):
                            grid.append({"rsi_len": rsi_len, "rsi_th": rsi_th, "sess": sess, "exit_mode": ex, "sl_m": sl_m, "tp_m": tp_m, "max_hold": mh, "atr_max": 1.55})
    elif fam == "F05":
        for er_min in (0.16, 0.26):
            for h4_mode in ("h4_guard", "h4_align"):
                for ex in exits:
                    for sl_m, tp_m, mh in brackets:
                        grid.append({"er_min": er_min, "h4_mode": h4_mode, "exit_mode": ex, "sl_m": sl_m, "tp_m": tp_m, "max_hold": mh, "atr_max": 1.65})
    elif fam == "F06":
        for don_p in (14, 20, 28):
            for er_max in (0.35, 0.55):
                for ex in exits:
                    for sl_m, tp_m, mh in ((1.2, 2.4, 14), (1.5, 3.0, 22), (1.3, 2.1, 12)):
                        grid.append({"don_p": don_p, "er_max": er_max, "exit_mode": ex, "sl_m": sl_m, "tp_m": tp_m, "max_hold": mh, "atr_max": 1.55})
    elif fam == "F07":
        for er_min in (0.18, 0.28):
            for sess in ("london_ny", "all_clean"):
                for ex in exits:
                    for sl_m, tp_m, mh in brackets:
                        grid.append({"er_min": er_min, "sess": sess, "exit_mode": ex, "sl_m": sl_m, "tp_m": tp_m, "max_hold": mh, "atr_max": 1.65})
    elif fam == "F08":
        for mode in ("fade_l3_h3", "break_l4_h4", "fade_s1_r1", "inside_day_break"):
            for sess in ("london_ny", "all_clean"):
                for ex in exits:
                    for sl_m, tp_m, mh in ((1.2, 2.4, 14), (1.5, 3.0, 22), (1.3, 2.1, 12)):
                        grid.append({"mode": mode, "sess": sess, "exit_mode": ex, "sl_m": sl_m, "tp_m": tp_m, "max_hold": mh, "atr_max": 1.65})
    elif fam == "F09":
        for mult in (1.8, 2.2, 2.6):
            for rsi_band in ((48.0, 52.0), (53.0, 47.0)):
                for ex in exits:
                    for sl_m, tp_m, mh in ((1.2, 2.4, 16), (1.5, 3.0, 24), (1.7, 3.4, 32)):
                        grid.append({"mult": mult, "rsi_l": rsi_band[0], "rsi_s": rsi_band[1], "exit_mode": ex, "sl_m": sl_m, "tp_m": tp_m, "max_hold": mh, "atr_max": 1.65})
    elif fam == "F10":
        for vr_th in (1.5, 2.0):
            for bb_k in (1.7, 2.1):
                for ex in exits:
                    for sl_m, tp_m, mh in brackets:
                        grid.append({"vr_th": vr_th, "bb_k": bb_k, "exit_mode": ex, "sl_m": sl_m, "tp_m": tp_m, "max_hold": mh, "atr_max": 1.65})
    elif fam == "F11":
        for dist_th in (1.4, 1.9):
            for stoch_th in (25.0, 38.0):
                for ex in exits:
                    for sl_m, tp_m, mh in brackets:
                        grid.append({"dist_th": dist_th, "stoch_th": stoch_th, "exit_mode": ex, "sl_m": sl_m, "tp_m": tp_m, "max_hold": mh, "atr_max": 1.65})
    elif fam == "F12":
        for mode in ("asian_z_fade", "weekly_s1_r1_fade"):
            for z_th in (1.3, 1.7):
                for ex in exits:
                    for sl_m, tp_m, mh in brackets:
                        grid.append({"mode": mode, "z_th": z_th, "ibs_th": 0.40, "exit_mode": ex, "sl_m": sl_m, "tp_m": tp_m, "max_hold": mh, "atr_max": 1.55})
    elif fam == "G01":
        for zl in (12, 20, 34):
            for z_th in (1.3, 1.65, 2.0, 2.35):
                for rl in (3, 7, 14):
                    for rth in (24.0, 35.0):
                        for amax in (1.25, 1.55):
                            for sess in ("london_ny", "all_clean"):
                                for ex in ("tp_time", "be_ratchet", "ratchet_stale"):
                                    for sl_m, tp_m, mh in ((1.2, 2.4, 14), (1.5, 3.0, 24)):
                                        grid.append({
                                            "z_len": zl, "z_th": z_th, "rsi_len": rl, "rsi_th": rth,
                                            "atr_max": amax, "sess": sess, "exit_mode": ex,
                                            "sl_m": sl_m, "tp_m": tp_m, "max_hold": mh,
                                        })
    elif fam == "G02":
        for dp in (10, 18, 30, 48):
            for er_min in (0.15, 0.25, 0.35):
                for br in (0.40, 0.58):
                    for amax in (1.40, 1.80):
                        for h4m in ("h4_guard", "h4_align"):
                            for sess in ("london_ny", "all_clean"):
                                for ex in ("tp_time", "be_ratchet", "ratchet_stale"):
                                    for sl_m, tp_m, mh in ((1.2, 2.4, 14), (1.5, 3.0, 24), (1.8, 3.6, 32), (1.3, 2.1, 12)):
                                        grid.append({
                                            "don_p": dp, "er_min": er_min, "body_ratio": br,
                                            "atr_max": amax, "h4_mode": h4m, "sess": sess,
                                            "exit_mode": ex, "sl_m": sl_m, "tp_m": tp_m, "max_hold": mh,
                                        })
    elif fam == "G03":
        for trip in ((8, 21, 55), (13, 34, 89), (5, 15, 40)):
            for osc in ("rsi3", "stoch", "ibs"):
                for er_min in (0.15, 0.25, 0.35):
                    for sess in ("london_ny", "all_clean"):
                        for amax in (1.35, 1.70):
                            for ex in ("tp_time", "be_ratchet", "ratchet_stale"):
                                for sl_m, tp_m, mh in ((1.2, 2.4, 14), (1.5, 3.0, 24), (1.7, 3.4, 30), (1.3, 2.0, 12)):
                                    grid.append({
                                        "trip": trip, "osc": osc, "er_min": er_min, "sess": sess,
                                        "atr_max": amax, "exit_mode": ex, "sl_m": sl_m, "tp_m": tp_m, "max_hold": mh,
                                    })
    elif fam == "G04":
        for pa_mode in ("engulf_pullback", "pinbar_sweep", "fvg_bos_retest"):
            for sw in (10, 20):
                for br, wk in ((0.45, 0.50), (0.58, 0.60)):
                    for sess in ("london_ny", "all_clean"):
                        for h4m in ("h4_guard", "h4_align"):
                            for amax in (1.35, 1.70):
                                for ex in ("tp_time", "be_ratchet", "ratchet_stale"):
                                    for sl_m, tp_m, mh in ((1.1, 2.4, 14), (1.4, 3.0, 22), (1.6, 3.4, 28), (1.2, 2.0, 12)):
                                        grid.append({
                                            "pa_mode": pa_mode, "sw": sw, "br": br, "wk": wk,
                                            "sess": sess, "h4_mode": h4m, "atr_max": amax,
                                            "exit_mode": ex, "sl_m": sl_m, "tp_m": tp_m, "max_hold": mh,
                                        })
    elif fam == "T01":
        for sw in (8, 16, 28):
            for wick in (0.45, 0.58):
                for vr in (1.1, 1.6):
                    for sess in ("london_ny", "all_clean"):
                        for ex in exits:
                            for sl_m, tp_m, mh in brackets:
                                grid.append({"sw": sw, "wick": wick, "vr": vr, "sess": sess, "exit_mode": ex, "sl_m": sl_m, "tp_m": tp_m, "max_hold": mh, "atr_max": 1.65})
    elif fam == "T02":
        for mode in ("fade_l3_h3", "break_l4_h4", "fade_s1_r1", "inside_day_break", "weekly_s1_r1", "daily_pp_bounce"):
            for sess in ("london_ny", "all_clean"):
                for h4m in ("h4_guard", "none"):
                    for ex in exits:
                        for sl_m, tp_m, mh in brackets:
                            grid.append({"mode": mode, "sess": sess, "h4_mode": h4m, "exit_mode": ex, "sl_m": sl_m, "tp_m": tp_m, "max_hold": mh, "atr_max": 1.65})
    elif fam == "T03":
        for sp_p in (7, 10, 14):
            for mult in (1.8, 2.4, 3.0):
                for adx_min in (14.0, 22.0):
                    for ex in exits:
                        for sl_m, tp_m, mh in ((1.2, 2.4, 14), (1.5, 3.0, 24), (1.7, 3.4, 32), (1.3, 2.1, 12)):
                            grid.append({"sp_p": sp_p, "mult": mult, "adx_min": adx_min, "exit_mode": ex, "sl_m": sl_m, "tp_m": tp_m, "max_hold": mh, "atr_max": 1.65})
    elif fam == "T04":
        for win in ((6, 9), (10, 13), (12, 15), (15, 17)):
            for dth in (1.1, 1.6, 2.1):
                for rth in (30.0, 42.0):
                    for ex in exits:
                        for sl_m, tp_m, mh in brackets:
                            grid.append({"win": win, "dth": dth, "rth": rth, "exit_mode": ex, "sl_m": sl_m, "tp_m": tp_m, "max_hold": mh, "atr_max": 1.65})
    elif fam == "TA_06":
        for mode in ("pdh_pdl_sweep_fade", "pdh_pdl_break", "inside_nr4_break"):
            for sess in ("london_ny", "all_clean"):
                for h4m in ("h4_guard", "none"):
                    for ex in ("tp_time", "be_ratchet", "ratchet_stale"):
                        for sl_m, tp_m, mh in brackets:
                            grid.append({"mode": mode, "sess": sess, "h4_mode": h4m, "exit_mode": ex, "sl_m": sl_m, "tp_m": tp_m, "max_hold": mh, "atr_max": 1.65})
    elif fam == "TA_09":
        for sw in (16, 32):
            for sess in ("london_ny", "all_clean"):
                for h4m in ("h4_guard", "h4_align"):
                    for ex in exits:
                        for sl_m, tp_m, mh in ((1.1, 2.4, 14), (1.4, 3.0, 22), (1.6, 3.4, 30)):
                            grid.append({"sw": sw, "sess": sess, "h4_mode": h4m, "exit_mode": ex, "sl_m": sl_m, "tp_m": tp_m, "max_hold": mh, "atr_max": 1.65})
    elif fam == "TA_10":
        for osc in ("rsi", "macd"):
            for k in (8, 16):
                for sess in ("london_ny", "all_clean"):
                    for ex in exits:
                        for sl_m, tp_m, mh in ((1.1, 2.2, 12), (1.4, 2.8, 20), (1.6, 3.2, 28)):
                            grid.append({"osc": osc, "k": k, "sess": sess, "exit_mode": ex, "sl_m": sl_m, "tp_m": tp_m, "max_hold": mh, "atr_max": 1.65})
    elif fam == "TA_11":
        for mode in ("zero_cross", "hist_hook"):
            for fp in (8, 12):
                for sess in ("london_ny", "all_clean"):
                    for ex in exits:
                        for sl_m, tp_m, mh in ((1.2, 2.4, 14), (1.5, 3.0, 24), (1.7, 3.4, 30)):
                            grid.append({"mode": mode, "fp": fp, "sess": sess, "exit_mode": ex, "sl_m": sl_m, "tp_m": tp_m, "max_hold": mh, "atr_max": 1.65})
    elif fam == "TA_12":
        for mode in ("kumo_break", "kijun_bounce"):
            for sess in ("london_ny", "all_clean"):
                for h4m in ("h4_guard", "none"):
                    for ex in exits:
                        for sl_m, tp_m, mh in ((1.2, 2.4, 14), (1.5, 3.0, 24), (1.7, 3.4, 32)):
                            grid.append({"mode": mode, "sess": sess, "h4_mode": h4m, "exit_mode": ex, "sl_m": sl_m, "tp_m": tp_m, "max_hold": mh, "atr_max": 1.65})
    elif fam == "TA_13":
        for mode in ("di_cross", "di_pullback"):
            for adx_min in (18.0, 24.0):
                for sess in ("london_ny", "all_clean"):
                    for ex in exits:
                        for sl_m, tp_m, mh in ((1.2, 2.4, 14), (1.5, 3.0, 24), (1.7, 3.4, 32)):
                            grid.append({"mode": mode, "adx_min": adx_min, "sess": sess, "exit_mode": ex, "sl_m": sl_m, "tp_m": tp_m, "max_hold": mh, "atr_max": 1.65})
    elif fam == "TA_20":
        for mode in ("cci_hook", "cci_thrust", "willr_fade"):
            for cp in (14, 20):
                for ex in exits:
                    for sl_m, tp_m, mh in ((1.1, 2.2, 12), (1.4, 2.8, 20), (1.6, 3.2, 28)):
                        grid.append({"mode": mode, "cp": cp, "exit_mode": ex, "sl_m": sl_m, "tp_m": tp_m, "max_hold": mh, "atr_max": 1.65})
    elif fam == "TA_21":
        for osc in ("rsi5", "stoch"):
            for sess in ("london_ny", "all_clean"):
                for amax in (1.40, 1.70):
                    for ex in exits:
                        for sl_m, tp_m, mh in ((1.1, 2.2, 12), (1.4, 2.8, 20), (1.6, 3.4, 28)):
                            grid.append({"osc": osc, "sess": sess, "atr_max": amax, "exit_mode": ex, "sl_m": sl_m, "tp_m": tp_m, "max_hold": mh})
    elif fam == "SE_01":
        for mode in ("tom_drift", "tom_fade_post", "midmonth_flow"):
            for dir_m in ("momentum", "contrarian"):
                for sess in ("london_ny", "london_open"):
                    for ex in ("tp_time", "be_ratchet", "fast_cut_ratchet"):
                        for sl_m, tp_m, mh in ((1.1, 2.2, 12), (1.4, 2.8, 20), (1.6, 3.4, 28)):
                            grid.append({"mode": mode, "dir_m": dir_m, "sess": sess, "exit_mode": ex, "sl_m": sl_m, "tp_m": tp_m, "max_hold": mh, "atr_max": 1.65})
    elif fam == "SE_02":
        for win in ((6, 8), (12, 14), (17, 19)):
            for dow_set in ("mon_tue", "wed_thu", "fri_fade", "all_wk"):
                for dir_m in ("follow", "fade"):
                    for ex in ("tp_time", "be_ratchet"):
                        for sl_m, tp_m, mh in ((1.1, 2.2, 10), (1.4, 2.8, 18), (1.6, 3.4, 26)):
                            grid.append({"win": win, "dow_set": dow_set, "dir_m": dir_m, "exit_mode": ex, "sl_m": sl_m, "tp_m": tp_m, "max_hold": mh, "atr_max": 1.65})
    elif fam == "SE_03":
        for win in ((17, 20), (0, 4)):
            for dir_m in ("carry_long", "carry_short", "quiet_fade"):
                for sp_f in (0.70, 0.90):
                    for ex in ("tp_time", "be_ratchet", "fast_cut_ratchet"):
                        for sl_m, tp_m, mh in ((1.0, 2.0, 10), (1.3, 2.6, 16), (1.6, 3.2, 24)):
                            grid.append({"win": win, "dir_m": dir_m, "sp_f": sp_f, "exit_mode": ex, "sl_m": sl_m, "tp_m": tp_m, "max_hold": mh, "atr_max": 1.55})
    elif fam == "SE_04":
        for mode in ("wknd_gap", "session_open_imb"):
            for dir_m in ("fade", "go"):
                for g_th in (0.25, 0.55):
                    for ex in ("tp_time", "be_ratchet", "fast_cut_ratchet"):
                        for sl_m, tp_m, mh in ((1.0, 2.2, 12), (1.3, 2.8, 18), (1.6, 3.4, 26)):
                            grid.append({"mode": mode, "dir_m": dir_m, "g_th": g_th, "exit_mode": ex, "sl_m": sl_m, "tp_m": tp_m, "max_hold": mh, "atr_max": 1.65})
    elif fam == "SE_05":
        for vr_th in (1.7, 2.4):
            for sp_th in (1.20, 1.50):
                for dir_m in ("fade_sweep", "follow_sweep"):
                    for ex in ("tp_time", "be_ratchet", "fast_cut_ratchet"):
                        for sl_m, tp_m, mh in ((1.0, 2.2, 10), (1.3, 2.8, 16), (1.6, 3.4, 24)):
                            grid.append({"vr_th": vr_th, "sp_th": sp_th, "dir_m": dir_m, "exit_mode": ex, "sl_m": sl_m, "tp_m": tp_m, "max_hold": mh, "atr_max": 1.75})
    elif fam == "SE_06":
        for mode in ("comp_expand", "vol_climax_revert"):
            for r_th in (0.65, 0.80):
                for sess in ("london_ny", "all_clean"):
                    for ex in ("tp_time", "be_ratchet", "chandelier_15"):
                        for sl_m, tp_m, mh in ((1.1, 2.4, 14), (1.4, 3.0, 22), (1.6, 3.6, 30)):
                            grid.append({"mode": mode, "r_th": r_th, "sess": sess, "exit_mode": ex, "sl_m": sl_m, "tp_m": tp_m, "max_hold": mh, "atr_max": 1.65})
    elif fam == "SE_07":
        for mode in ("tokyo_gotobi", "wmr_post_fade", "wmr_pre_flow"):
            for day_flt in ("special_days", "all_days"):
                for ex in ("tp_time", "be_ratchet", "fast_cut_ratchet"):
                    for sl_m, tp_m, mh in ((1.1, 2.2, 10), (1.4, 2.8, 16), (1.6, 3.4, 24)):
                        grid.append({"mode": mode, "day_flt": day_flt, "exit_mode": ex, "sl_m": sl_m, "tp_m": tp_m, "max_hold": mh, "atr_max": 1.65})
    elif fam == "SE_08":
        for mode in ("ext_fade", "break_follow"):
            for ext_th in (1.8, 2.6, 3.5):
                for ex in ("tp_time", "be_ratchet", "ratchet_stale"):
                    for sl_m, tp_m, mh in ((1.1, 2.2, 12), (1.4, 2.8, 18), (1.7, 3.4, 26)):
                        grid.append({"mode": mode, "ext_th": ext_th, "exit_mode": ex, "sl_m": sl_m, "tp_m": tp_m, "max_hold": mh, "atr_max": 1.70})
    elif fam == "SE_09":
        for mode in ("midweek_fade", "mon_tue_break"):
            for ext_th in (2.2, 3.6, 5.0):
                for ex in ("tp_time", "be_ratchet", "chandelier_15"):
                    for sl_m, tp_m, mh in ((1.2, 2.6, 16), (1.5, 3.2, 24), (1.8, 3.8, 32)):
                        grid.append({"mode": mode, "ext_th": ext_th, "exit_mode": ex, "sl_m": sl_m, "tp_m": tp_m, "max_hold": mh, "atr_max": 1.70})
    elif fam == "SE_10":
        for pb_th in (0.8, 1.3, 1.9):
            for adx_th in (16.0, 22.0):
                for ex in ("be_ratchet", "chandelier_22", "tp_time"):
                    for sl_m, tp_m, mh in ((1.3, 3.0, 18), (1.5, 3.8, 28), (1.8, 4.6, 38)):
                        grid.append({"pb_th": pb_th, "adx_th": adx_th, "exit_mode": ex, "sl_m": sl_m, "tp_m": tp_m, "max_hold": mh, "atr_max": 1.85})
    elif fam == "SE_11":
        for lb in (12, 20, 32):
            for sess in ("london_ny", "all_clean"):
                for ex in ("tp_time", "be_ratchet", "ratchet_stale"):
                    for sl_m, tp_m, mh in ((1.1, 2.3, 12), (1.4, 2.9, 18), (1.7, 3.6, 26)):
                        grid.append({"lb": lb, "sess": sess, "exit_mode": ex, "sl_m": sl_m, "tp_m": tp_m, "max_hold": mh, "atr_max": 1.75})
    elif fam == "SE_12":
        for lb in (20, 36):
            for pb_tol in (0.35, 0.75, 1.15):
                for ex in ("be_ratchet", "chandelier_15", "tp_time"):
                    for sl_m, tp_m, mh in ((1.2, 2.8, 16), (1.5, 3.6, 24), (1.8, 4.4, 34)):
                        grid.append({"lb": lb, "pb_tol": pb_tol, "exit_mode": ex, "sl_m": sl_m, "tp_m": tp_m, "max_hold": mh, "atr_max": 1.80})
    elif fam == "SW_01":
        for dp in (24, 42, 64):
            for er_min in (0.16, 0.26):
                for tm in ("ema_stack", "supertrend"):
                    for ex in ("chandelier_22", "be_ratchet", "tp_time"):
                        for sl_m, tp_m, mh in ((1.6, 3.8, 36), (2.0, 5.0, 56)):
                            grid.append({"don_p": dp, "er_min": er_min, "trend_m": tm, "exit_mode": ex, "sl_m": sl_m, "tp_m": tp_m, "max_hold": mh, "atr_max": 1.85, "roll_flat": -1})
    elif fam == "SW_02":
        for r_th in (30.0, 40.0):
            for adx_min in (14.0, 20.0):
                for pb_m in ("rsi_hook", "ema_touch"):
                    for ex in ("be_ratchet", "chandelier_22", "tp_time"):
                        for sl_m, tp_m, mh in ((1.6, 3.8, 34), (2.0, 4.8, 52)):
                            grid.append({"r_th": r_th, "adx_min": adx_min, "pb_m": pb_m, "exit_mode": ex, "sl_m": sl_m, "tp_m": tp_m, "max_hold": mh, "atr_max": 1.85, "roll_flat": -1})
    elif fam == "SW_03":
        for zl in (40, 72):
            for z_th in (1.75, 2.20):
                for adx_max in (26.0, 34.0):
                    for ex in ("ind_exit", "be_ratchet", "tp_time"):
                        for sl_m, tp_m, mh in ((1.6, 3.4, 32), (2.0, 4.4, 48)):
                            grid.append({"z_len": zl, "z_th": z_th, "adx_max": adx_max, "exit_mode": ex, "sl_m": sl_m, "tp_m": tp_m, "max_hold": mh, "atr_max": 1.75, "roll_flat": -1})
    elif fam == "SW_04":
        for c_th in (0.80, 0.92):
            for dp in (20, 36):
                for adx_min in (14.0, 20.0):
                    for ex in ("chandelier_22", "be_ratchet", "tp_time"):
                        for sl_m, tp_m, mh in ((1.6, 4.0, 38), (2.1, 5.4, 60)):
                            grid.append({"comp_th": c_th, "don_p": dp, "adx_min": adx_min, "exit_mode": ex, "sl_m": sl_m, "tp_m": tp_m, "max_hold": mh, "atr_max": 1.85, "roll_flat": -1})
    elif fam == "SW_05":
        for mode in ("pwh_pwl_sweep", "pwh_pwl_break", "wr1_ws1_fade"):
            for er_min in (0.15, 0.25):
                for ex in ("be_ratchet", "chandelier_22", "ind_exit"):
                    for sl_m, tp_m, mh in ((1.6, 3.8, 36), (2.0, 4.8, 54)):
                        grid.append({"mode": mode, "er_min": er_min, "exit_mode": ex, "sl_m": sl_m, "tp_m": tp_m, "max_hold": mh, "atr_max": 1.80, "roll_flat": -1})
    elif fam == "SW_06":
        for mode in ("fakey_trap", "ha_bos_impulse"):
            for sw_lb in (12, 24):
                for ex in ("be_ratchet", "chandelier_22", "tp_time"):
                    for sl_m, tp_m, mh, rf in ((1.5, 3.6, 32, -1), (1.9, 4.6, 50, -1), (1.3, 3.0, 22, 0)):
                        grid.append({"mode": mode, "sw_lb": sw_lb, "exit_mode": ex, "sl_m": sl_m, "tp_m": tp_m, "max_hold": mh, "atr_max": 1.80, "roll_flat": rf})
    elif fam == "MR_01":
        for zl in (24, 48):
            for z_th in (1.55, 1.95):
                for er_max in (0.32, 0.42):
                    for guard in ("none", "h4_guard"):
                        for ex in ("ind_exit", "be_ratchet", "tp_time"):
                            for sl_m, tp_m, mh, rf in ((1.6, 2.8, 28, -1), (1.4, 2.4, 20, 0)):
                                grid.append({"z_len": zl, "z_th": z_th, "er_max": er_max, "guard": guard, "exit_mode": ex, "sl_m": sl_m, "tp_m": tp_m, "max_hold": mh, "atr_max": 1.75, "roll_flat": rf})
    elif fam == "MR_02":
        for mode in ("kc_fade", "stoch_pullback"):
            for kc_k in (1.65, 2.05):
                for adx_max in (28.0, 38.0):
                    for ex in ("ind_exit", "be_ratchet", "tp_time"):
                        for sl_m, tp_m, mh, rf in ((1.4, 2.8, 22, 0), (1.8, 3.6, 36, -1)):
                            grid.append({"mode": mode, "kc_k": kc_k, "adx_max": adx_max, "exit_mode": ex, "sl_m": sl_m, "tp_m": tp_m, "max_hold": mh, "atr_max": 1.75, "roll_flat": rf})
    elif fam == "MR_03":
        for lb in (20, 36, 56):
            for mode in ("sweep_reclaim", "decile_fade"):
                for adx_max in (28.0, 36.0):
                    for ex in ("ind_exit", "be_ratchet", "tp_time"):
                        for sl_m, tp_m, mh, rf in ((1.5, 3.0, 28, -1), (1.8, 3.8, 44, -1)):
                            grid.append({"lb": lb, "mode": mode, "adx_max": adx_max, "exit_mode": ex, "sl_m": sl_m, "tp_m": tp_m, "max_hold": mh, "atr_max": 1.75, "roll_flat": rf})
    elif fam == "MR_04":
        for win in ("both_handoffs", "lon_asia_fade", "ny_pm_fade"):
            for ext_k in (1.15, 1.55):
                for ex in ("ind_exit", "be_ratchet", "ratchet_stale"):
                    for sl_m, tp_m, mh, rf in ((1.3, 2.6, 16, 0), (1.6, 3.2, 24, 0)):
                        grid.append({"win": win, "ext_k": ext_k, "exit_mode": ex, "sl_m": sl_m, "tp_m": tp_m, "max_hold": mh, "atr_max": 1.75, "roll_flat": rf})
    return grid


def compute_family_raw_entries(
    family: str, ind: Dict[str, Any], params: Dict[str, Any], max_sp: float
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    fam = resolve_family_code(family)
    n = int(ind["n"])
    o, h, l, c = ind["o"], ind["h"], ind["l"], ind["c"]
    atr14 = ind["atr14"]
    atr14_p = ind["atr14_pips"]
    o_hr = ind["o_hr"]
    c_hr = ind["c_hr"]
    sp = ind["sp"]
    ibs = ind["ibs"]
    amax = float(params.get("atr_max", 1.65))
    sym_u = str(ind.get("symbol", "")).strip().upper()
    max_sl_p = (
        max_sl_pips_for_symbol(sym_u, max_risk_usd=float(params.get("risk_usd", 85.0)))
        if (sym_u in MACRO_13_SYMBOLS or params.get("sizing_mode") != "atr_norm")
        else 220.0
    )
    sl_m_f = float(params.get("sl_m", 1.3))

    base_ok = (
        np.isfinite(atr14_p)
        & (ind["atr_rel"] <= amax)
        & (atr14_p * sl_m_f <= max_sl_p * 1.85)
        & (c_hr < 20) & (o_hr < 20) & (sp <= max_sp)
    )
    sig_l = np.zeros(n, dtype=bool)
    sig_s = np.zeros(n, dtype=bool)
    el = np.zeros(n, dtype=np.uint8)
    ex_s = np.zeros(n, dtype=np.uint8)

    if fam == "F01":
        ah, al, aok = ind["asian_h"], ind["asian_l"], ind["asian_ok"]
        if params.get("mode", "sweep_fade") == "sweep_fade":
            rng_ok = (ah - al) >= float(params["thr"]) * atr14
            sess_ok = (o_hr >= 6) & (o_hr <= 11)
            sig_l = base_ok & aok & rng_ok & sess_ok & ind["h4_not_strong_bear"] & (l < al) & (c > al) & (ibs >= 0.45)
            sig_s = base_ok & aok & rng_ok & sess_ok & ind["h4_not_strong_bull"] & (h > ah) & (c < ah) & (ibs <= 0.55)
            mid = 0.5 * (ah + al)
            el = (aok & (c >= mid)).astype(np.uint8)
            ex_s = (aok & (c <= mid)).astype(np.uint8)
        else:
            rng_ok = (ah - al) <= (float(params["thr"]) + 0.8) * atr14
            sess_ok = (o_hr >= 6) & (o_hr <= 10)
            pc = ind["prev_c"]
            sig_l = base_ok & aok & rng_ok & sess_ok & np.isfinite(pc) & (pc <= ah) & (c > ah) & (ibs >= 0.55)
            sig_s = base_ok & aok & rng_ok & sess_ok & np.isfinite(pc) & (pc >= al) & (c < al) & (ibs <= 0.45)
    elif fam == "F02":
        z, pz, vw = ind["z_vwap"], ind["pz_vwap"], ind["vwap"]
        sess_ok = ((o_hr >= 7) & (o_hr <= 17)) if params["sess"] == "london_ny" else np.ones(n, dtype=bool)
        z_th = float(params["z_th"]); ibs_th = float(params["ibs_th"])
        sig_l = base_ok & sess_ok & np.isfinite(pz) & (pz <= -z_th) & (z > pz) & (ibs <= ibs_th) & ind["h4_not_strong_bear"]
        sig_s = base_ok & sess_ok & np.isfinite(pz) & (pz >= z_th) & (z < pz) & (ibs >= (1.0 - ibs_th)) & ind["h4_not_strong_bull"]
        el = (np.isfinite(vw) & (c >= vw)).astype(np.uint8)
        ex_s = (np.isfinite(vw) & (c <= vw)).astype(np.uint8)
    elif fam == "F03":
        pc = ind["prev_c"]
        max_r = float(params["max_rng_atr"]) * atr14
        lon_ok = ind["lon_ok"] & ((o_hr >= 7) & (o_hr <= 11)) & ((ind["lon_h"] - ind["lon_l"]) <= max_r)
        ny_ok = ind["ny_ok"] & ((o_hr >= 13) & (o_hr <= 16)) & ((ind["ny_h"] - ind["ny_l"]) <= max_r)
        l_lon = lon_ok & np.isfinite(pc) & (pc <= ind["lon_h"]) & (c > ind["lon_h"]) & (ibs >= 0.52)
        s_lon = lon_ok & np.isfinite(pc) & (pc >= ind["lon_l"]) & (c < ind["lon_l"]) & (ibs <= 0.48)
        if params["box_mode"] == "both":
            l_ny = ny_ok & np.isfinite(pc) & (pc <= ind["ny_h"]) & (c > ind["ny_h"]) & (ibs >= 0.52)
            s_ny = ny_ok & np.isfinite(pc) & (pc >= ind["ny_l"]) & (c < ind["ny_l"]) & (ibs <= 0.48)
            sig_l = base_ok & (l_lon | l_ny)
            sig_s = base_ok & (s_lon | s_ny)
        else:
            sig_l = base_ok & l_lon
            sig_s = base_ok & s_lon
    elif fam == "F04":
        r = ind["rsi2"] if int(params["rsi_len"]) == 2 else ind["rsi3"]
        rth = float(params["rsi_th"])
        sess_ok = ((o_hr >= 7) & (o_hr <= 17)) if params["sess"] == "london_ny" else np.ones(n, dtype=bool)
        e5, e50, e100 = ind["ema5"], ind["ema50"], ind["ema100"]
        sig_l = base_ok & sess_ok & np.isfinite(e100) & (c > e50) & (e50 > e100) & (r <= rth) & ind["h4_not_strong_bear"]
        sig_s = base_ok & sess_ok & np.isfinite(e100) & (c < e50) & (e50 < e100) & (r >= (100.0 - rth)) & ind["h4_not_strong_bull"]
        el = (np.isfinite(e5) & (c >= e5)).astype(np.uint8)
        ex_s = (np.isfinite(e5) & (c <= e5)).astype(np.uint8)
    elif fam == "F05":
        sess_ok = (o_hr >= 6) & (o_hr <= 16)
        h4_l = ind["h4_bull"] if params["h4_mode"] == "h4_align" else ind["h4_not_strong_bear"]
        h4_s = ind["h4_bear"] if params["h4_mode"] == "h4_align" else ind["h4_not_strong_bull"]
        er_ok = ind["er20"] >= float(params["er_min"])
        sig_l = base_ok & sess_ok & er_ok & h4_l & ind["sqz_rel"] & (c > ind["bb_up"]) & (ibs >= 0.52)
        sig_s = base_ok & sess_ok & er_ok & h4_s & ind["sqz_rel"] & (c < ind["bb_dn"]) & (ibs <= 0.48)
        el = (np.isfinite(ind["ema10"]) & (c < ind["ema10"])).astype(np.uint8)
        ex_s = (np.isfinite(ind["ema10"]) & (c > ind["ema10"])).astype(np.uint8)
    elif fam == "F06":
        dp = int(params["don_p"])
        dh, dl = ind[f"dh_{dp}"], ind[f"dl_{dp}"]
        mid = 0.5 * (dh + dl)
        er_ok = ind["er20"] <= float(params["er_max"])
        sess_ok = (o_hr >= 6) & (o_hr <= 17)
        sig_l = base_ok & sess_ok & er_ok & np.isfinite(dl) & (l < dl) & (c > dl) & (ibs >= 0.45)
        sig_s = base_ok & sess_ok & er_ok & np.isfinite(dh) & (h > dh) & (c < dh) & (ibs <= 0.55)
        el = (np.isfinite(mid) & (c >= mid)).astype(np.uint8)
        ex_s = (np.isfinite(mid) & (c <= mid)).astype(np.uint8)
    elif fam == "F07":
        e8, e21, e55 = ind["ema8"], ind["ema21"], ind["ema55"]
        sess_ok = ((o_hr >= 7) & (o_hr <= 17)) if params["sess"] == "london_ny" else np.ones(n, dtype=bool)
        er_ok = ind["er20"] >= float(params["er_min"])
        sig_l = base_ok & sess_ok & er_ok & np.isfinite(e55) & (e8 > e21) & (e21 > e55) & (l <= e21) & (c > e21) & (c > o) & ind["h4_not_strong_bear"]
        sig_s = base_ok & sess_ok & er_ok & np.isfinite(e55) & (e8 < e21) & (e21 < e55) & (h >= e21) & (c < e21) & (c < o) & ind["h4_not_strong_bull"]
        el = (np.isfinite(e21) & (c < e21)).astype(np.uint8)
        ex_s = (np.isfinite(e21) & (c > e21)).astype(np.uint8)
    elif fam in ("F08", "T02"):
        sess_ok = ((o_hr >= 7) & (o_hr <= 17)) if params["sess"] == "london_ny" else np.ones(n, dtype=bool)
        h3, l3, h4, l4 = ind["cam_h3"], ind["cam_l3"], ind["cam_h4"], ind["cam_l4"]
        s1, r1, pp, pc = ind["d_s1"], ind["d_r1"], ind["d_pp"], ind["prev_c"]
        h4_l = ind["h4_not_strong_bear"] if params.get("h4_mode", "h4_guard") == "h4_guard" else np.ones(n, dtype=bool)
        h4_s = ind["h4_not_strong_bull"] if params.get("h4_mode", "h4_guard") == "h4_guard" else np.ones(n, dtype=bool)
        m = params["mode"]
        if m == "fade_l3_h3":
            sig_l = base_ok & sess_ok & h4_l & np.isfinite(l3) & (l <= l3) & (c > l3) & (ibs >= 0.45)
            sig_s = base_ok & sess_ok & h4_s & np.isfinite(h3) & (h >= h3) & (c < h3) & (ibs <= 0.55)
            el = (np.isfinite(pp) & (c >= pp)).astype(np.uint8); ex_s = (np.isfinite(pp) & (c <= pp)).astype(np.uint8)
        elif m == "break_l4_h4":
            sig_l = base_ok & sess_ok & np.isfinite(h4) & np.isfinite(pc) & (pc <= h4) & (c > h4) & (ibs >= 0.52)
            sig_s = base_ok & sess_ok & np.isfinite(l4) & np.isfinite(pc) & (pc >= l4) & (c < l4) & (ibs <= 0.48)
        elif m == "fade_s1_r1":
            sig_l = base_ok & sess_ok & h4_l & np.isfinite(s1) & (l <= s1) & (c > s1) & (ibs >= 0.45)
            sig_s = base_ok & sess_ok & h4_s & np.isfinite(r1) & (h >= r1) & (c < r1) & (ibs <= 0.55)
            el = (np.isfinite(pp) & (c >= pp)).astype(np.uint8); ex_s = (np.isfinite(pp) & (c <= pp)).astype(np.uint8)
        elif m == "inside_day_break":
            ph, pl, ins = ind["d_ph"], ind["d_pl"], ind["d_inside"]
            sig_l = base_ok & sess_ok & ins & np.isfinite(ph) & np.isfinite(pc) & (pc <= ph) & (c > ph) & (ibs >= 0.52)
            sig_s = base_ok & sess_ok & ins & np.isfinite(pl) & np.isfinite(pc) & (pc >= pl) & (c < pl) & (ibs <= 0.48)
        elif m == "weekly_s1_r1":
            ws1, wr1, wpp = ind["w_s1"], ind["w_r1"], ind["w_pp"]
            sig_l = base_ok & sess_ok & h4_l & np.isfinite(ws1) & (l <= ws1) & (c > ws1) & (ibs >= 0.45)
            sig_s = base_ok & sess_ok & h4_s & np.isfinite(wr1) & (h >= wr1) & (c < wr1) & (ibs <= 0.55)
            el = (np.isfinite(wpp) & (c >= wpp)).astype(np.uint8); ex_s = (np.isfinite(wpp) & (c <= wpp)).astype(np.uint8)
        else:
            sig_l = base_ok & sess_ok & h4_l & np.isfinite(pp) & (l <= pp) & (c > pp) & (ibs >= 0.52)
            sig_s = base_ok & sess_ok & h4_s & np.isfinite(pp) & (h >= pp) & (c < pp) & (ibs <= 0.48)
    elif fam == "F09":
        m = float(params["mult"])
        st, pst = ind[f"st_dir_{m}"], ind[f"st_prev_{m}"]
        r14 = ind["rsi14"]
        sess_ok = (o_hr >= 6) & (o_hr <= 16)
        sig_l = base_ok & sess_ok & (st == 1) & (pst == -1) & (r14 >= float(params["rsi_l"])) & ind["h4_not_strong_bear"]
        sig_s = base_ok & sess_ok & (st == -1) & (pst == 1) & (r14 <= float(params["rsi_s"])) & ind["h4_not_strong_bull"]
        el = (st == -1).astype(np.uint8)
        ex_s = (st == 1).astype(np.uint8)
    elif fam == "F10":
        sm, sd, vr, pc = ind["sma20"], ind["sd20"], ind["vratio"], ind["prev_c"]
        bb_k = float(params["bb_k"]); vr_th = float(params["vr_th"])
        up = sm + bb_k * sd; dn = sm - bb_k * sd
        sess_ok = (o_hr >= 6) & (o_hr <= 18)
        sig_l = base_ok & sess_ok & np.isfinite(dn) & np.isfinite(pc) & (l < dn) & (c > o) & (vr >= vr_th) & ind["h4_not_strong_bear"]
        sig_s = base_ok & sess_ok & np.isfinite(up) & np.isfinite(pc) & (h > up) & (c < o) & (vr >= vr_th) & ind["h4_not_strong_bull"]
        el = (np.isfinite(sm) & (c >= sm)).astype(np.uint8)
        ex_s = (np.isfinite(sm) & (c <= sm)).astype(np.uint8)
    elif fam == "F11":
        da, pda = ind["dist_atr"], ind["pdist_atr"]
        k_st, d_st = ind["k_st"], ind["d_st"]
        dth = float(params["dist_th"]); sth = float(params["stoch_th"])
        sess_ok = (o_hr >= 11) & (o_hr <= 16)
        sig_l = base_ok & sess_ok & np.isfinite(pda) & (pda <= -dth) & (da > pda) & (k_st <= sth) & (k_st > d_st)
        sig_s = base_ok & sess_ok & np.isfinite(pda) & (pda >= dth) & (da < pda) & (k_st >= (100.0 - sth)) & (k_st < d_st)
        el = (np.isfinite(ind["ema20"]) & (c >= ind["ema20"])).astype(np.uint8)
        ex_s = (np.isfinite(ind["ema20"]) & (c <= ind["ema20"])).astype(np.uint8)
    elif fam == "F12":
        if params.get("mode", "asian_z_fade") == "asian_z_fade":
            z, pz, sm = ind["z16"], ind["pz16"], ind["sma16"]
            z_th = float(params["z_th"]); ibs_th = float(params["ibs_th"])
            tight_ok = (sp <= 0.70 * max_sp) & (o_hr >= 0) & (o_hr <= 5)
            sig_l = base_ok & tight_ok & np.isfinite(pz) & (pz <= -z_th) & (z > pz) & (ibs <= ibs_th)
            sig_s = base_ok & tight_ok & np.isfinite(pz) & (pz >= z_th) & (z < pz) & (ibs >= (1.0 - ibs_th))
            el = ((np.isfinite(sm) & (c >= sm)) | (o_hr >= 6)).astype(np.uint8)
            ex_s = ((np.isfinite(sm) & (c <= sm)) | (o_hr >= 6)).astype(np.uint8)
        else:
            ws1, wr1, wpp = ind["w_s1"], ind["w_r1"], ind["w_pp"]
            sess_ok = (o_hr >= 6) & (o_hr <= 17)
            sig_l = base_ok & sess_ok & np.isfinite(ws1) & (l <= ws1) & (c > ws1) & (ibs >= 0.48) & ind["h4_not_strong_bear"]
            sig_s = base_ok & sess_ok & np.isfinite(wr1) & (h >= wr1) & (c < wr1) & (ibs <= 0.52) & ind["h4_not_strong_bull"]
            el = (np.isfinite(wpp) & (c >= wpp)).astype(np.uint8)
            ex_s = (np.isfinite(wpp) & (c <= wpp)).astype(np.uint8)
    elif fam == "G01":
        zl = int(params["z_len"]); z_th = float(params["z_th"])
        rl = int(params["rsi_len"]); rth = float(params["rsi_th"])
        z, pz, sm = ind[f"z_{zl}"], ind[f"pz_{zl}"], ind[f"sma_{zl}"]
        rv = ind[f"rsi_{rl}"]
        sess_ok = ((o_hr >= 7) & (o_hr <= 17)) if params["sess"] == "london_ny" else np.ones(n, dtype=bool)
        sig_l = base_ok & sess_ok & np.isfinite(pz) & (pz <= -z_th) & (z > pz) & (rv <= rth) & ind["h4_not_strong_bear"]
        sig_s = base_ok & sess_ok & np.isfinite(pz) & (pz >= z_th) & (z < pz) & (rv >= (100.0 - rth)) & ind["h4_not_strong_bull"]
        el = (np.isfinite(sm) & (c >= sm)).astype(np.uint8)
        ex_s = (np.isfinite(sm) & (c <= sm)).astype(np.uint8)
    elif fam == "G02":
        dp = int(params["don_p"]); dh, dl = ind[f"dh_{dp}"], ind[f"dl_{dp}"]
        pc = ind["prev_c"]
        sess_ok = ((o_hr >= 7) & (o_hr <= 17)) if params["sess"] == "london_ny" else np.ones(n, dtype=bool)
        er_ok = ind["er20"] >= float(params["er_min"])
        br_ok = ind["body_ratio"] >= float(params["body_ratio"])
        h4_l = ind["h4_bull"] if params["h4_mode"] == "h4_align" else ind["h4_not_strong_bear"]
        h4_s = ind["h4_bear"] if params["h4_mode"] == "h4_align" else ind["h4_not_strong_bull"]
        sig_l = base_ok & sess_ok & er_ok & br_ok & h4_l & np.isfinite(dh) & np.isfinite(pc) & (pc <= dh) & (c > dh)
        sig_s = base_ok & sess_ok & er_ok & br_ok & h4_s & np.isfinite(dl) & np.isfinite(pc) & (pc >= dl) & (c < dl)
        el = (np.isfinite(ind["ema20"]) & (c < ind["ema20"])).astype(np.uint8)
        ex_s = (np.isfinite(ind["ema20"]) & (c > ind["ema20"])).astype(np.uint8)
    elif fam == "G03":
        f_p, m_p, s_p = params["trip"]
        ef, em, es_a = ind[f"ema_{f_p}"], ind[f"ema_{m_p}"], ind[f"ema_{s_p}"]
        sess_ok = ((o_hr >= 7) & (o_hr <= 17)) if params["sess"] == "london_ny" else np.ones(n, dtype=bool)
        er_ok = ind["er20"] >= float(params["er_min"])
        osc = params["osc"]
        if osc == "rsi3":
            ol = ind["rsi3"] <= 25.0; os_ = ind["rsi3"] >= 75.0
        elif osc == "stoch":
            ol = (ind["k_st"] <= 35.0) & (ind["k_st"] > ind["d_st"]); os_ = (ind["k_st"] >= 65.0) & (ind["k_st"] < ind["d_st"])
        else:
            ol = ibs >= 0.55; os_ = ibs <= 0.45
        sig_l = base_ok & sess_ok & er_ok & np.isfinite(es_a) & (ef > em) & (em > es_a) & (l <= em) & (c > em) & ol
        sig_s = base_ok & sess_ok & er_ok & np.isfinite(es_a) & (ef < em) & (em < es_a) & (h >= em) & (c < em) & os_
        el = (np.isfinite(em) & (c < em)).astype(np.uint8)
        ex_s = (np.isfinite(em) & (c > em)).astype(np.uint8)
    elif fam == "G04":
        pa_mode = str(params["pa_mode"])
        sess_ok = ((o_hr >= 7) & (o_hr <= 17)) if params["sess"] == "london_ny" else np.ones(n, dtype=bool)
        h4_l = ind["h4_bull"] if params["h4_mode"] == "h4_align" else ind["h4_not_strong_bear"]
        h4_s = ind["h4_bear"] if params["h4_mode"] == "h4_align" else ind["h4_not_strong_bull"]
        e21, e55 = ind["ema21"], ind["ema55"]
        if pa_mode == "engulf_pullback":
            sig_l = base_ok & sess_ok & h4_l & np.isfinite(e55) & (e21 > e55) & (l <= e21 + 0.25 * atr14) & ind["bull_eng"] & (ind["body_ratio"] >= float(params["br"]))
            sig_s = base_ok & sess_ok & h4_s & np.isfinite(e55) & (e21 < e55) & (h >= e21 - 0.25 * atr14) & ind["bear_eng"] & (ind["body_ratio"] >= float(params["br"]))
        elif pa_mode == "pinbar_sweep":
            sw = int(params["sw"]); dh, dl = ind[f"dh_{sw}"], ind[f"dl_{sw}"]; wk = float(params["wk"])
            sig_l = base_ok & sess_ok & h4_l & np.isfinite(dl) & (l <= dl + 0.15 * atr14) & (c > dl) & (ind["dn_wick"] >= wk) & (ibs >= 0.58)
            sig_s = base_ok & sess_ok & h4_s & np.isfinite(dh) & (h >= dh - 0.15 * atr14) & (c < dh) & (ind["up_wick"] >= wk) & (ibs <= 0.42)
        else:
            wk = float(params["wk"])
            sig_l = base_ok & sess_ok & h4_l & np.isfinite(e55) & (e21 > e55) & ind["in_bull_fvg"] & (c > o) & ((ibs >= 0.60) | ind["bull_eng"] | (ind["dn_wick"] >= wk))
            sig_s = base_ok & sess_ok & h4_s & np.isfinite(e55) & (e21 < e55) & ind["in_bear_fvg"] & (c < o) & ((ibs <= 0.40) | ind["bear_eng"] | (ind["up_wick"] >= wk))
        el = (np.isfinite(e21) & (c < e21)).astype(np.uint8)
        ex_s = (np.isfinite(e21) & (c > e21)).astype(np.uint8)
    elif fam == "T01":
        sw = int(params["sw"]); dh, dl = ind[f"dh_{sw}"], ind[f"dl_{sw}"]
        sess_ok = ((o_hr >= 7) & (o_hr <= 17)) if params["sess"] == "london_ny" else np.ones(n, dtype=bool)
        vr_ok = ind["vratio"] >= float(params["vr"])
        wk = float(params["wick"])
        sig_l = base_ok & sess_ok & vr_ok & np.isfinite(dl) & (l < dl) & (c > dl) & (ind["dn_wick"] >= wk) & ind["h4_not_strong_bear"]
        sig_s = base_ok & sess_ok & vr_ok & np.isfinite(dh) & (h > dh) & (c < dh) & (ind["up_wick"] >= wk) & ind["h4_not_strong_bull"]
        el = (np.isfinite(ind["ema20"]) & (c >= ind["ema20"])).astype(np.uint8)
        ex_s = (np.isfinite(ind["ema20"]) & (c <= ind["ema20"])).astype(np.uint8)
    elif fam == "T03":
        sp_p = int(params["sp_p"]); mult = float(params["mult"])
        st, pst = ind[f"st_{sp_p}_{mult}"], ind[f"pst_{sp_p}_{mult}"]
        adx_ok = ind["adx14"] >= float(params["adx_min"])
        sess_ok = (o_hr >= 6) & (o_hr <= 17)
        sig_l = base_ok & sess_ok & adx_ok & (st == 1) & (pst == -1) & ind["h4_not_strong_bear"]
        sig_s = base_ok & sess_ok & adx_ok & (st == -1) & (pst == 1) & ind["h4_not_strong_bull"]
        el = (c < (ind["hh20"] - 2.2 * atr14)).astype(np.uint8)
        ex_s = (c > (ind["ll20"] + 2.2 * atr14)).astype(np.uint8)
    elif fam == "T04":
        h0, h1 = params["win"]
        sess_ok = (o_hr >= int(h0)) & (o_hr <= int(h1))
        dth = float(params["dth"]); rth = float(params["rth"])
        da, pda = ind["dist34"], ind["pdist34"]
        r5 = ind["rsi5"]
        sig_l = base_ok & sess_ok & np.isfinite(pda) & (pda <= -dth) & (da > pda) & (r5 <= rth) & ind["h4_not_strong_bear"]
        sig_s = base_ok & sess_ok & np.isfinite(pda) & (pda >= dth) & (da < pda) & (r5 >= (100.0 - rth)) & ind["h4_not_strong_bull"]
        el = (np.isfinite(ind["e13"]) & (c >= ind["e13"])).astype(np.uint8)
        ex_s = (np.isfinite(ind["e13"]) & (c <= ind["e13"])).astype(np.uint8)
    elif fam == "TA_06":
        sess_ok = ((o_hr >= 7) & (o_hr <= 17)) if params["sess"] == "london_ny" else np.ones(n, dtype=bool)
        h4_l = ind["h4_not_strong_bear"] if params["h4_mode"] == "h4_guard" else np.ones(n, dtype=bool)
        h4_s = ind["h4_not_strong_bull"] if params["h4_mode"] == "h4_guard" else np.ones(n, dtype=bool)
        ph, pl, pc = ind["d_ph"], ind["d_pl"], ind["prev_c"]
        m = params["mode"]
        if m == "pdh_pdl_sweep_fade":
            sig_l = base_ok & sess_ok & h4_l & np.isfinite(pl) & (l < pl) & (c > pl) & (ibs >= 0.50)
            sig_s = base_ok & sess_ok & h4_s & np.isfinite(ph) & (h > ph) & (c < ph) & (ibs <= 0.50)
        elif m == "pdh_pdl_break":
            sig_l = base_ok & sess_ok & h4_l & np.isfinite(ph) & np.isfinite(pc) & (pc <= ph) & (c > ph) & (ind["body_ratio"] >= 0.45)
            sig_s = base_ok & sess_ok & h4_s & np.isfinite(pl) & np.isfinite(pc) & (pc >= pl) & (c < pl) & (ind["body_ratio"] >= 0.45)
        else:
            cond = ind["d_inside"] | ind["nr4"]
            sig_l = base_ok & sess_ok & h4_l & cond & np.isfinite(ph) & np.isfinite(pc) & (pc <= ph) & (c > ph) & (ibs >= 0.52)
            sig_s = base_ok & sess_ok & h4_s & cond & np.isfinite(pl) & np.isfinite(pc) & (pc >= pl) & (c < pl) & (ibs <= 0.48)
    elif fam == "TA_09":
        sw = int(params["sw"]); hh, ll = ind[f"hh_{sw}"], ind[f"ll_{sw}"]
        e50 = ind["ema50"]; sw_rng = hh - ll
        sess_ok = ((o_hr >= 7) & (o_hr <= 17)) if params["sess"] == "london_ny" else np.ones(n, dtype=bool)
        h4_l = ind["h4_bull"] if params["h4_mode"] == "h4_align" else ind["h4_not_strong_bear"]
        h4_s = ind["h4_bear"] if params["h4_mode"] == "h4_align" else ind["h4_not_strong_bull"]
        sig_l = base_ok & sess_ok & h4_l & np.isfinite(e50) & np.isfinite(sw_rng) & (c > e50) & (sw_rng >= 2.2 * atr14) & (l <= hh - 0.382 * sw_rng) & (l >= hh - 0.68 * sw_rng) & (c > hh - 0.50 * sw_rng) & (c > o)
        sig_s = base_ok & sess_ok & h4_s & np.isfinite(e50) & np.isfinite(sw_rng) & (c < e50) & (sw_rng >= 2.2 * atr14) & (h >= ll + 0.382 * sw_rng) & (h <= ll + 0.68 * sw_rng) & (c < ll + 0.50 * sw_rng) & (c < o)
    elif fam == "TA_10":
        k = int(params["k"]); sess_ok = ((o_hr >= 7) & (o_hr <= 17)) if params["sess"] == "london_ny" else np.ones(n, dtype=bool)
        pl, ph = ind[f"pl_{k}"], ind[f"ph_{k}"]
        if params["osc"] == "rsi":
            r14 = ind["rsi14"]
            sig_l = base_ok & sess_ok & np.isfinite(pl) & (l < pl) & (r14 > ind[f"pr_min_{k}"] + 4.0) & (r14 <= 42.0) & (c > o) & ind["h4_not_strong_bear"]
            sig_s = base_ok & sess_ok & np.isfinite(ph) & (h > ph) & (r14 < ind[f"pr_max_{k}"] - 4.0) & (r14 >= 58.0) & (c < o) & ind["h4_not_strong_bull"]
        else:
            mh = ind["m_hist"]
            sig_l = base_ok & sess_ok & np.isfinite(pl) & (l < pl) & (mh > ind[f"pm_min_{k}"]) & (mh < 0.0) & (c > o) & ind["h4_not_strong_bear"]
            sig_s = base_ok & sess_ok & np.isfinite(ph) & (h > ph) & (mh < ind[f"pm_max_{k}"]) & (mh > 0.0) & (c < o) & ind["h4_not_strong_bull"]
    elif fam == "TA_11":
        fp = int(params["fp"]); sess_ok = ((o_hr >= 7) & (o_hr <= 17)) if params["sess"] == "london_ny" else np.ones(n, dtype=bool)
        ln, sg, hs = ind[f"ml_{fp}"], ind[f"ms_{fp}"], ind[f"mh_{fp}"]
        pln, psg = ind[f"pml_{fp}"], ind[f"pms_{fp}"]
        ph1, ph2 = ind[f"pmh1_{fp}"], ind[f"pmh2_{fp}"]
        e50 = ind["ema50"]
        if params["mode"] == "zero_cross":
            sig_l = base_ok & sess_ok & np.isfinite(pln) & np.isfinite(e50) & (c > e50) & (ln > sg) & (pln <= psg) & (ln < 0.0) & ind["h4_not_strong_bear"]
            sig_s = base_ok & sess_ok & np.isfinite(pln) & np.isfinite(e50) & (c < e50) & (ln < sg) & (pln >= psg) & (ln > 0.0) & ind["h4_not_strong_bull"]
        else:
            sig_l = base_ok & sess_ok & np.isfinite(ph2) & (ln > 0.0) & (hs > ph1) & (ph1 < ph2) & (ph1 < 0.0) & (c > o) & ind["h4_not_strong_bear"]
            sig_s = base_ok & sess_ok & np.isfinite(ph2) & (ln < 0.0) & (hs < ph1) & (ph1 > ph2) & (ph1 > 0.0) & (c < o) & ind["h4_not_strong_bull"]
        el = (np.isfinite(ln) & (ln < sg)).astype(np.uint8); ex_s = (np.isfinite(ln) & (ln > sg)).astype(np.uint8)
    elif fam == "TA_12":
        tk, kj, kt, kb, pc = ind["tk"], ind["kj"], ind["kumo_top"], ind["kumo_bot"], ind["prev_c"]
        sess_ok = ((o_hr >= 7) & (o_hr <= 17)) if params["sess"] == "london_ny" else np.ones(n, dtype=bool)
        h4_l = ind["h4_not_strong_bear"] if params["h4_mode"] == "h4_guard" else np.ones(n, dtype=bool)
        h4_s = ind["h4_not_strong_bull"] if params["h4_mode"] == "h4_guard" else np.ones(n, dtype=bool)
        if params["mode"] == "kumo_break":
            sig_l = base_ok & sess_ok & h4_l & np.isfinite(kt) & np.isfinite(pc) & (pc <= kt) & (c > kt) & (tk > kj) & (ibs >= 0.52)
            sig_s = base_ok & sess_ok & h4_s & np.isfinite(kb) & np.isfinite(pc) & (pc >= kb) & (c < kb) & (tk < kj) & (ibs <= 0.48)
        else:
            sig_l = base_ok & sess_ok & h4_l & np.isfinite(kt) & (c > kt) & (tk > kj) & (l <= kj) & (c > kj) & (c > o)
            sig_s = base_ok & sess_ok & h4_s & np.isfinite(kb) & (c < kb) & (tk < kj) & (h >= kj) & (c < kj) & (c < o)
        el = (np.isfinite(kj) & (c < kj)).astype(np.uint8); ex_s = (np.isfinite(kj) & (c > kj)).astype(np.uint8)
    elif fam == "TA_13":
        av, pav, pdi, ppdi, ndi, pndi, e50 = ind["adx14"], ind["padx14"], ind["pdi"], ind["ppdi"], ind["ndi"], ind["pndi"], ind["ema50"]
        sess_ok = ((o_hr >= 7) & (o_hr <= 17)) if params["sess"] == "london_ny" else np.ones(n, dtype=bool)
        adx_ok = np.isfinite(pav) & (av >= float(params["adx_min"])) & (av > pav)
        if params["mode"] == "di_cross":
            sig_l = base_ok & sess_ok & adx_ok & (pdi > ndi) & (ppdi <= pndi) & (c > e50) & ind["h4_not_strong_bear"]
            sig_s = base_ok & sess_ok & adx_ok & (ndi > pdi) & (pndi <= ppdi) & (c < e50) & ind["h4_not_strong_bull"]
        else:
            sig_l = base_ok & sess_ok & adx_ok & (pdi > ndi) & (l <= e50 + 0.3 * atr14) & (c > e50) & (c > o) & ind["h4_not_strong_bear"]
            sig_s = base_ok & sess_ok & adx_ok & (ndi > pdi) & (h >= e50 - 0.3 * atr14) & (c < e50) & (c < o) & ind["h4_not_strong_bull"]
        el = (ndi > pdi).astype(np.uint8); ex_s = (pdi > ndi).astype(np.uint8)
    elif fam == "TA_20":
        cp = int(params["cp"]); cv, pcv = ind[f"cci_{cp}"], ind[f"pcci_{cp}"]
        wr, pwr = ind["wr14"], ind["pwr14"]; e50 = ind["ema50"]
        sess_ok = (o_hr >= 6) & (o_hr <= 17)
        if params["mode"] == "cci_hook":
            sig_l = base_ok & sess_ok & np.isfinite(pcv) & (pcv <= -110.0) & (cv > pcv) & (c > o) & ind["h4_not_strong_bear"]
            sig_s = base_ok & sess_ok & np.isfinite(pcv) & (pcv >= 110.0) & (cv < pcv) & (c < o) & ind["h4_not_strong_bull"]
        elif params["mode"] == "cci_thrust":
            sig_l = base_ok & sess_ok & np.isfinite(pcv) & np.isfinite(e50) & (c > e50) & (pcv <= 100.0) & (cv > 100.0) & (ibs >= 0.55)
            sig_s = base_ok & sess_ok & np.isfinite(pcv) & np.isfinite(e50) & (c < e50) & (pcv >= -100.0) & (cv < -100.0) & (ibs <= 0.45)
        else:
            sig_l = base_ok & sess_ok & np.isfinite(pwr) & (pwr <= -85.0) & (wr > -75.0) & (c > o) & ind["h4_not_strong_bear"]
            sig_s = base_ok & sess_ok & np.isfinite(pwr) & (pwr >= -15.0) & (wr < -25.0) & (c < o) & ind["h4_not_strong_bull"]
    elif fam == "TA_21":
        sess_ok = ((o_hr >= 7) & (o_hr <= 17)) if params["sess"] == "london_ny" else np.ones(n, dtype=bool)
        if params["osc"] == "rsi5":
            wl = ind["prsi5_min2"] <= 35.0; ws = ind["prsi5_max2"] >= 65.0
        else:
            wl = ind["pk_min2"] <= 30.0; ws = ind["pk_max2"] >= 70.0
        sig_l = base_ok & sess_ok & ind["h4_bull"] & wl & np.isfinite(ind["prev_h"]) & (c > ind["prev_h"]) & (ibs >= 0.55)
        sig_s = base_ok & sess_ok & ind["h4_bear"] & ws & np.isfinite(ind["prev_l"]) & (c < ind["prev_l"]) & (ibs <= 0.45)
        el = (np.isfinite(ind["ema20"]) & (c < ind["ema20"])).astype(np.uint8)
        ex_s = (np.isfinite(ind["ema20"]) & (c > ind["ema20"])).astype(np.uint8)
    elif fam == "SE_01":
        dom = ind["dom"]
        if params["mode"] == "tom_drift":
            cal_ok = (dom >= 25) | (dom <= 3)
        elif params["mode"] == "tom_fade_post":
            cal_ok = (dom >= 2) & (dom <= 6)
        else:
            cal_ok = (dom >= 13) & (dom <= 17)
        sess_ok = ((o_hr >= 7) & (o_hr <= 16)) if params["sess"] == "london_ny" else ((o_hr >= 6) & (o_hr <= 10))
        r5 = ind["ret_5"]
        if params["dir_m"] == "momentum":
            sig_l = base_ok & cal_ok & sess_ok & np.isfinite(r5) & (r5 > 0.3) & (c > o)
            sig_s = base_ok & cal_ok & sess_ok & np.isfinite(r5) & (r5 < -0.3) & (c < o)
        else:
            sig_l = base_ok & cal_ok & sess_ok & np.isfinite(r5) & (r5 < -0.6) & (c > o)
            sig_s = base_ok & cal_ok & sess_ok & np.isfinite(r5) & (r5 > 0.6) & (c < o)
    elif fam == "SE_02":
        w0, w1 = params["win"]
        sess_ok = (o_hr >= int(w0)) & (o_hr <= int(w1))
        dow = ind["c_dow"]
        dm = params["dow_set"]
        if dm == "mon_tue":
            dow_ok = (dow == 0) | (dow == 1)
        elif dm == "wed_thu":
            dow_ok = (dow == 2) | (dow == 3)
        elif dm == "fri_fade":
            dow_ok = (dow == 4) & (o_hr < 16)
        else:
            dow_ok = (dow >= 0) & (dow <= 4)
        r5 = ind["ret_5"]
        if params["dir_m"] == "follow":
            sig_l = base_ok & sess_ok & dow_ok & np.isfinite(r5) & (r5 > 0.25) & (ibs >= 0.54)
            sig_s = base_ok & sess_ok & dow_ok & np.isfinite(r5) & (r5 < -0.25) & (ibs <= 0.46)
        else:
            sig_l = base_ok & sess_ok & dow_ok & np.isfinite(r5) & (r5 < -0.65) & (ibs >= 0.52)
            sig_s = base_ok & sess_ok & dow_ok & np.isfinite(r5) & (r5 > 0.65) & (ibs <= 0.48)
    elif fam == "SE_03":
        w0, w1 = params["win"]
        sess_ok = (o_hr >= int(w0)) & (o_hr <= int(w1)) & (sp <= float(params["sp_f"]) * max_sp)
        dm = params["dir_m"]
        if dm == "carry_long":
            sig_l = base_ok & sess_ok & (c > o) & ind["h4_not_strong_bear"]
        elif dm == "carry_short":
            sig_s = base_ok & sess_ok & (c < o) & ind["h4_not_strong_bull"]
        else:
            r5 = ind["ret_5"]
            sig_l = base_ok & sess_ok & np.isfinite(r5) & (r5 < -0.75) & (ibs >= 0.52)
            sig_s = base_ok & sess_ok & np.isfinite(r5) & (r5 > 0.75) & (ibs <= 0.48)
    elif fam == "SE_04":
        ga = ind["gap_atr"]
        g_th = float(params["g_th"])
        if params["mode"] == "wknd_gap":
            open_ok = (ind["c_dow"] == 0) & (o_hr >= 0) & (o_hr <= 6)
        else:
            open_ok = (o_hr == 6) | (o_hr == 12)
        if params["dir_m"] == "fade":
            sig_l = base_ok & open_ok & np.isfinite(ga) & (ga <= -g_th) & (c > o)
            sig_s = base_ok & open_ok & np.isfinite(ga) & (ga >= g_th) & (c < o)
        else:
            sig_l = base_ok & open_ok & np.isfinite(ga) & (ga >= g_th) & (c > o) & (ibs >= 0.55)
            sig_s = base_ok & open_ok & np.isfinite(ga) & (ga <= -g_th) & (c < o) & (ibs <= 0.45)
    elif fam == "SE_05":
        vr_th = float(params["vr_th"]); sp_th = float(params["sp_th"])
        shock = np.isfinite(ind["prev_vratio"]) & (ind["prev_vratio"] >= vr_th) & (ind["prev_sp_ratio"] >= sp_th) & (ind["prev_rng_atr"] >= 1.35) & (ind["sp_ratio"] <= 1.15)
        if params["dir_m"] == "fade_sweep":
            sig_l = base_ok & shock & ind["prev_bear"] & (c > o)
            sig_s = base_ok & shock & ind["prev_bull"] & (c < o)
        else:
            sig_l = base_ok & shock & ind["prev_bull"] & (c > o)
            sig_s = base_ok & shock & ind["prev_bear"] & (c < o)
    elif fam == "SE_06":
        sess_ok = ((o_hr >= 7) & (o_hr <= 17)) if params["sess"] == "london_ny" else np.ones(n, dtype=bool)
        rv, prv = ind["rv_ratio"], ind["prv_ratio"]
        r_th = float(params["r_th"])
        if params["mode"] == "comp_expand":
            trig = np.isfinite(prv) & (prv <= r_th) & (rv > r_th)
            sig_l = base_ok & sess_ok & trig & (c > o) & (ibs >= 0.58) & ind["h4_not_strong_bear"]
            sig_s = base_ok & sess_ok & trig & (c < o) & (ibs <= 0.42) & ind["h4_not_strong_bull"]
        else:
            climax = np.isfinite(prv) & (prv >= (1.0 / max(r_th, 0.5))) & (rv < prv)
            sig_l = base_ok & sess_ok & climax & ind["prev_bear"] & (c > o) & (ibs >= 0.55)
            sig_s = base_ok & sess_ok & climax & ind["prev_bull"] & (c < o) & (ibs <= 0.45)
    elif fam == "SE_07":
        dom = ind["dom"]
        dow = ind["c_dow"]
        mode = params["mode"]
        if mode == "tokyo_gotobi":
            d_ok = np.isin(dom, (4, 5, 9, 10, 14, 15, 19, 20, 24, 25, 29, 30)) if params["day_flt"] == "special_days" else np.ones(n, dtype=bool)
            w_ok = np.isin(o_hr, (22, 23, 0))
            sig_l = base_ok & d_ok & w_ok & (c > o) & (ibs >= 0.55) & ind["h4_not_strong_bear"]
            sig_s = base_ok & d_ok & w_ok & (c < o) & (ibs <= 0.45) & ind["h4_not_strong_bull"]
        elif mode == "wmr_post_fade":
            d_ok = ((dow == 4) | (dom >= 25) | (dom <= 2)) if params["day_flt"] == "special_days" else np.ones(n, dtype=bool)
            w_ok = np.isin(o_hr, (16, 17))
            r5 = ind["ret_5"]
            sig_l = base_ok & d_ok & w_ok & np.isfinite(r5) & (r5 <= -0.8) & (c > o) & (ibs >= 0.55)
            sig_s = base_ok & d_ok & w_ok & np.isfinite(r5) & (r5 >= 0.8) & (c < o) & (ibs <= 0.45)
        else:
            d_ok = ((dow == 4) | (dom >= 25) | (dom <= 2)) if params["day_flt"] == "special_days" else np.ones(n, dtype=bool)
            w_ok = np.isin(o_hr, (13, 14, 15))
            sig_l = base_ok & d_ok & w_ok & (c > o) & (ibs >= 0.60) & ind["h4_bull"]
            sig_s = base_ok & d_ok & w_ok & (c < o) & (ibs <= 0.40) & ind["h4_bear"]
    elif fam == "SE_08":
        de = ind["day_ext_atr"]
        eth = float(params["ext_th"])
        if params["mode"] == "ext_fade":
            w_ok = (o_hr >= 12) & (o_hr <= 19)
            sig_l = base_ok & w_ok & np.isfinite(de) & (de <= -eth) & (c > o) & (ibs >= 0.55) & ind["h4_not_strong_bear"]
            sig_s = base_ok & w_ok & np.isfinite(de) & (de >= eth) & (c < o) & (ibs <= 0.45) & ind["h4_not_strong_bull"]
        else:
            w_ok = (o_hr >= 7) & (o_hr <= 13)
            sig_l = base_ok & w_ok & np.isfinite(de) & (de >= eth) & (c > o) & (ibs >= 0.60) & ind["h4_bull"]
            sig_s = base_ok & w_ok & np.isfinite(de) & (de <= -eth) & (c < o) & (ibs <= 0.40) & ind["h4_bear"]
    elif fam == "SE_09":
        we = ind["wk_ext_atr"]
        dow = ind["c_dow"]
        eth = float(params["ext_th"])
        if params["mode"] == "midweek_fade":
            d_ok = (dow >= 2) & (o_hr >= 7) & (o_hr <= 18)
            sig_l = base_ok & d_ok & np.isfinite(we) & (we <= -eth) & (c > o) & (ibs >= 0.55) & ind["h4_not_strong_bear"]
            sig_s = base_ok & d_ok & np.isfinite(we) & (we >= eth) & (c < o) & (ibs <= 0.45) & ind["h4_not_strong_bull"]
        else:
            d_ok = (dow <= 1) & (o_hr >= 7) & (o_hr <= 16)
            sig_l = base_ok & d_ok & np.isfinite(we) & (we >= eth) & (c > o) & (ibs >= 0.60) & ind["h4_bull"]
            sig_s = base_ok & d_ok & np.isfinite(we) & (we <= -eth) & (c < o) & (ibs <= 0.40) & ind["h4_bear"]
    elif fam == "SE_10":
        adx_ok = np.isfinite(ind["h4_adx14"]) & (ind["h4_adx14"] >= float(params["adx_th"]))
        de = ind["day_ext_atr"]
        r5 = ind["ret_5"]
        pth = float(params["pb_th"])
        w_ok = (o_hr >= 6) & (o_hr <= 18)
        pb_l = (np.isfinite(de) & (de <= -pth)) | (np.isfinite(r5) & (r5 <= -pth))
        pb_s = (np.isfinite(de) & (de >= pth)) | (np.isfinite(r5) & (r5 >= pth))
        sig_l = base_ok & w_ok & adx_ok & ind["d1_bull"] & ind["h4_bull"] & pb_l & (c > o) & (ibs >= 0.55)
        sig_s = base_ok & w_ok & adx_ok & ind["d1_bear"] & ind["h4_bear"] & pb_s & (c < o) & (ibs <= 0.45)
    elif fam == "SE_11":
        hh, ll = ind[f"hh{int(params['lb'])}"], ind[f"ll{int(params['lb'])}"]
        w_ok = ((o_hr >= 6) & (o_hr <= 17)) if params["sess"] == "london_ny" else np.ones(n, dtype=bool)
        sig_l = base_ok & w_ok & np.isfinite(ll) & (l < ll) & (c > ll) & (c > o) & (ibs >= 0.56) & ind["h4_not_strong_bear"]
        sig_s = base_ok & w_ok & np.isfinite(hh) & (h > hh) & (c < hh) & (c < o) & (ibs <= 0.44) & ind["h4_not_strong_bull"]
    elif fam == "SE_12":
        bu, bd = ind[f"brk_u{int(params['lb'])}"], ind[f"brk_d{int(params['lb'])}"]
        e21 = ind["e21"]
        tol = float(params["pb_tol"]) * atr14
        w_ok = (o_hr >= 6) & (o_hr <= 17)
        sig_l = base_ok & w_ok & bu & ind["prev_bear"] & np.isfinite(e21) & (l <= e21 + tol) & (c > e21) & (c > o) & (ibs >= 0.56) & ind["h4_bull"]
        sig_s = base_ok & w_ok & bd & ind["prev_bull"] & np.isfinite(e21) & (h >= e21 - tol) & (c < e21) & (c < o) & (ibs <= 0.44) & ind["h4_bear"]
    elif fam == "SW_01":
        dp = int(params["don_p"])
        dh, dl = ind[f"sw_dh_{dp}"], ind[f"sw_dl_{dp}"]
        pc = ind["prev_c"]
        er_ok = ind["er20"] >= float(params["er_min"])
        if params.get("trend_m", "ema_stack") == "ema_stack":
            tl = np.isfinite(ind["sw_e60"]) & (ind["sw_e20"] > ind["sw_e60"])
            ts = np.isfinite(ind["sw_e60"]) & (ind["sw_e20"] < ind["sw_e60"])
        else:
            tl = ind["sw_st"] == 1
            ts = ind["sw_st"] == -1
        sig_l = base_ok & er_ok & tl & np.isfinite(dh) & np.isfinite(pc) & (pc <= dh) & (c > dh) & (ibs >= 0.52)
        sig_s = base_ok & er_ok & ts & np.isfinite(dl) & np.isfinite(pc) & (pc >= dl) & (c < dl) & (ibs <= 0.48)
        el = (np.isfinite(ind["sw_e30"]) & (c < ind["sw_e30"])).astype(np.uint8)
        ex_s = (np.isfinite(ind["sw_e30"]) & (c > ind["sw_e30"])).astype(np.uint8)
    elif fam == "SW_02":
        e21, e55, e120 = ind["sw_e21"], ind["sw_e55"], ind["sw_e120"]
        adx_ok = np.isfinite(ind["sw_adx14"]) & (ind["sw_adx14"] >= float(params["adx_min"]))
        if params.get("pb_m", "rsi_hook") == "rsi_hook":
            rth = float(params["r_th"])
            pl_ok = np.isfinite(ind["sw_prsi5"]) & (ind["sw_prsi5"] <= rth) & (ind["sw_rsi5"] > ind["sw_prsi5"])
            ps_ok = np.isfinite(ind["sw_prsi5"]) & (ind["sw_prsi5"] >= (100.0 - rth)) & (ind["sw_rsi5"] < ind["sw_prsi5"])
        else:
            pl_ok = (l <= e21 + 0.25 * atr14) & (c > e21)
            ps_ok = (h >= e21 - 0.25 * atr14) & (c < e21)
        sig_l = base_ok & adx_ok & np.isfinite(e120) & (e21 > e55) & (e55 > e120) & pl_ok & (c > o) & (ibs >= 0.54)
        sig_s = base_ok & adx_ok & np.isfinite(e120) & (e21 < e55) & (e55 < e120) & ps_ok & (c < o) & (ibs <= 0.46)
        el = (np.isfinite(e55) & (c < e55)).astype(np.uint8)
        ex_s = (np.isfinite(e55) & (c > e55)).astype(np.uint8)
    elif fam == "SW_03":
        zl = int(params["z_len"]); z_th = float(params["z_th"])
        sm, z, pz = ind[f"sw_sm_{zl}"], ind[f"sw_z_{zl}"], ind[f"sw_pz_{zl}"]
        adx_ok = np.isfinite(ind["sw_adx14"]) & (ind["sw_adx14"] <= float(params["adx_max"]))
        sig_l = base_ok & adx_ok & np.isfinite(pz) & (pz <= -z_th) & (z > pz) & (ind["sw_rsi14"] <= 38.0) & (c > o) & (ibs >= 0.52)
        sig_s = base_ok & adx_ok & np.isfinite(pz) & (pz >= z_th) & (z < pz) & (ind["sw_rsi14"] >= 62.0) & (c < o) & (ibs <= 0.48)
        el = (np.isfinite(sm) & (c >= sm)).astype(np.uint8)
        ex_s = (np.isfinite(sm) & (c <= sm)).astype(np.uint8)
    elif fam == "SW_04":
        dp = int(params["don_p"]); dh, dl = ind[f"sw_dh_{dp}"], ind[f"sw_dl_{dp}"]
        pc = ind["prev_c"]
        comp_ok = np.isfinite(ind["sw_atr_comp4"]) & (ind["sw_atr_comp4"] <= float(params["comp_th"]))
        adx_ok = np.isfinite(ind["sw_adx14"]) & (ind["sw_adx14"] >= float(params["adx_min"]))
        sig_l = base_ok & comp_ok & adx_ok & np.isfinite(dh) & np.isfinite(pc) & (pc <= dh) & (c > dh) & (ind["sw_pdi"] > ind["sw_ndi"]) & (ind["body_ratio"] >= 0.45)
        sig_s = base_ok & comp_ok & adx_ok & np.isfinite(dl) & np.isfinite(pc) & (pc >= dl) & (c < dl) & (ind["sw_ndi"] > ind["sw_pdi"]) & (ind["body_ratio"] >= 0.45)
        el = (np.isfinite(ind["sw_e34"]) & (c < ind["sw_e34"])).astype(np.uint8)
        ex_s = (np.isfinite(ind["sw_e34"]) & (c > ind["sw_e34"])).astype(np.uint8)
    elif fam == "SW_05":
        clean = base_ok & (~np.isin(o_hr, (21, 22, 23)))
        pc = ind["prev_c"]
        mode = str(params.get("mode", "pwh_pwl_sweep"))
        if mode == "pwh_pwl_sweep":
            w_pl, w_ph, w_pp = ind["w_pl"], ind["w_ph"], ind["w_pp"]
            sig_l = clean & np.isfinite(w_pl) & (l < w_pl) & (c > w_pl) & (c > o) & (ibs >= 0.52) & ind["h4_not_strong_bear"]
            sig_s = clean & np.isfinite(w_ph) & (h > w_ph) & (c < w_ph) & (c < o) & (ibs <= 0.48) & ind["h4_not_strong_bull"]
            el = (np.isfinite(w_pp) & (c >= w_pp)).astype(np.uint8)
            ex_s = (np.isfinite(w_pp) & (c <= w_pp)).astype(np.uint8)
        elif mode == "pwh_pwl_break":
            w_ph, w_pl, e34 = ind["w_ph"], ind["w_pl"], ind["sw5_e34"]
            er_ok = ind["er20"] >= float(params["er_min"])
            sig_l = clean & er_ok & np.isfinite(w_ph) & np.isfinite(pc) & (pc <= w_ph) & (c > w_ph) & (c > o) & (ibs >= 0.55) & ind["h4_bull"]
            sig_s = clean & er_ok & np.isfinite(w_pl) & np.isfinite(pc) & (pc >= w_pl) & (c < w_pl) & (c < o) & (ibs <= 0.45) & ind["h4_bear"]
            el = (np.isfinite(e34) & (c < e34)).astype(np.uint8)
            ex_s = (np.isfinite(e34) & (c > e34)).astype(np.uint8)
        else:
            w_s1, w_r1, w_pp = ind["w_s1"], ind["w_r1"], ind["w_pp"]
            sig_l = clean & np.isfinite(w_s1) & (l <= w_s1) & (c > w_s1) & (c > o) & (ibs >= 0.54) & ind["h4_not_strong_bear"]
            sig_s = clean & np.isfinite(w_r1) & (h >= w_r1) & (c < w_r1) & (c < o) & (ibs <= 0.46) & ind["h4_not_strong_bull"]
            el = (np.isfinite(w_pp) & (c >= w_pp)).astype(np.uint8)
            ex_s = (np.isfinite(w_pp) & (c <= w_pp)).astype(np.uint8)
    elif fam == "SW_06":
        clean = base_ok & (~np.isin(o_hr, (21, 22, 23)))
        mode = str(params.get("mode", "fakey_trap"))
        if mode == "fakey_trap":
            h1, l1 = ind["sw6_h1"], ind["sw6_l1"]
            mid1 = 0.5 * (h1 + l1)
            sig_l = clean & ind["sw6_was_ib"] & (l < l1) & (c > mid1) & (c > o) & (ibs >= 0.55) & ind["h4_not_strong_bear"]
            sig_s = clean & ind["sw6_was_ib"] & (h > h1) & (c < mid1) & (c < o) & (ibs <= 0.45) & ind["h4_not_strong_bull"]
        else:
            sw_lb = int(params["sw_lb"])
            sh, sl_lvl = ind[f"sw6_sh_{sw_lb}"], ind[f"sw6_sl_{sw_lb}"]
            pc = ind["prev_c"]
            sig_l = clean & ind["sw6_ha_bull"] & np.isfinite(sh) & np.isfinite(pc) & (pc <= sh) & (c > sh) & ind["h4_bull"] & (ind["body_ratio"] >= 0.40)
            sig_s = clean & ind["sw6_ha_bear"] & np.isfinite(sl_lvl) & np.isfinite(pc) & (pc >= sl_lvl) & (c < sl_lvl) & ind["h4_bear"] & (ind["body_ratio"] >= 0.40)
        e34 = ind["sw6_e34"]
        el = (np.isfinite(e34) & (c < e34)).astype(np.uint8)
        ex_s = (np.isfinite(e34) & (c > e34)).astype(np.uint8)
    elif fam == "MR_01":
        zl = int(params["z_len"]); z_th = float(params["z_th"])
        sm, z, pz = ind[f"mr1_sm_{zl}"], ind[f"mr1_z_{zl}"], ind[f"mr1_pz_{zl}"]
        pr7 = ind["mr1_pr7"]
        clean = base_ok & (~np.isin(o_hr, (21, 22, 23))) & (ind["er20"] <= float(params["er_max"]))
        sig_l = clean & np.isfinite(pz) & (pz <= -z_th) & (z > pz) & np.isfinite(pr7) & (pr7 <= 36.0) & (c > o) & (ibs >= 0.50)
        sig_s = clean & np.isfinite(pz) & (pz >= z_th) & (z < pz) & np.isfinite(pr7) & (pr7 >= 64.0) & (c < o) & (ibs <= 0.50)
        if params.get("guard") == "h4_guard":
            sig_l &= ind["h4_not_strong_bear"]
            sig_s &= ind["h4_not_strong_bull"]
        el = (np.isfinite(sm) & (c >= sm)).astype(np.uint8)
        ex_s = (np.isfinite(sm) & (c <= sm)).astype(np.uint8)
    elif fam == "MR_02":
        e20, k_st, pk_st, d_st = ind["mr2_e20"], ind["mr2_k"], ind["mr2_pk"], ind["mr2_d"]
        low_d, high_d = ind["mr2_low_d"], ind["mr2_high_d"]
        kc_k = float(params["kc_k"])
        clean = base_ok & (~np.isin(o_hr, (21, 22, 23))) & (ind["h4_adx14"] <= float(params["adx_max"]))
        if str(params.get("mode", "kc_fade")) == "kc_fade":
            sig_l = clean & np.isfinite(low_d) & (low_d <= -kc_k) & np.isfinite(pk_st) & (pk_st <= 25.0) & (k_st > pk_st) & (c > o) & (ibs >= 0.52) & ind["h4_not_strong_bear"]
            sig_s = clean & np.isfinite(high_d) & (high_d >= kc_k) & np.isfinite(pk_st) & (pk_st >= 75.0) & (k_st < pk_st) & (c < o) & (ibs <= 0.48) & ind["h4_not_strong_bull"]
            el = (np.isfinite(e20) & (c >= e20)).astype(np.uint8)
            ex_s = (np.isfinite(e20) & (c <= e20)).astype(np.uint8)
        else:
            sig_l = clean & ind["h4_bull"] & np.isfinite(low_d) & (low_d <= 0.25) & np.isfinite(pk_st) & (pk_st <= 28.0) & (k_st > d_st) & (c > o) & (ibs >= 0.54)
            sig_s = clean & ind["h4_bear"] & np.isfinite(high_d) & (high_d >= -0.25) & np.isfinite(pk_st) & (pk_st >= 72.0) & (k_st < d_st) & (c < o) & (ibs <= 0.46)
            el = (np.isfinite(k_st) & (k_st >= 82.0)).astype(np.uint8)
            ex_s = (np.isfinite(k_st) & (k_st <= 18.0)).astype(np.uint8)
    elif fam == "MR_03":
        lb = int(params["lb"])
        hh, ll, r14 = ind[f"mr3_hh_{lb}"], ind[f"mr3_ll_{lb}"], ind["mr3_r14"]
        clean = base_ok & (~np.isin(o_hr, (21, 22, 23)))
        mid = 0.5 * (hh + ll)
        rng_b = np.maximum(hh - ll, 1e-12)
        if str(params.get("mode", "sweep_reclaim")) == "sweep_reclaim":
            sig_l = clean & np.isfinite(ll) & (l < ll) & (c > ll) & (c > o) & (ibs >= 0.52) & ind["h4_not_strong_bear"]
            sig_s = clean & np.isfinite(hh) & (h > hh) & (c < hh) & (c < o) & (ibs <= 0.48) & ind["h4_not_strong_bull"]
        else:
            adx_ok = np.isfinite(ind["h4_adx14"]) & (ind["h4_adx14"] <= float(params["adx_max"]))
            sig_l = clean & adx_ok & np.isfinite(ll) & (((l - ll) / rng_b) <= 0.08) & np.isfinite(r14) & (r14 <= 42.0) & (c > o) & (ibs >= 0.55)
            sig_s = clean & adx_ok & np.isfinite(hh) & (((h - ll) / rng_b) >= 0.92) & np.isfinite(r14) & (r14 >= 58.0) & (c < o) & (ibs <= 0.45)
        el = (np.isfinite(mid) & (c >= mid)).astype(np.uint8)
        ex_s = (np.isfinite(mid) & (c <= mid)).astype(np.uint8)
    elif fam == "MR_04":
        pday_ext, pret4, e16 = ind["mr4_pday_ext"], ind["mr4_pret4"], ind["mr4_e16"]
        ext_k = float(params["ext_k"])
        win = str(params.get("win", "both_handoffs"))
        clean = base_ok
        lon_l = (o_hr >= 6) & (o_hr <= 10) & np.isfinite(pret4) & (pret4 <= -ext_k)
        lon_s = (o_hr >= 6) & (o_hr <= 10) & np.isfinite(pret4) & (pret4 >= ext_k)
        ny_l = (o_hr >= 14) & (o_hr <= 18) & np.isfinite(pday_ext) & (pday_ext <= -1.25 * ext_k)
        ny_s = (o_hr >= 14) & (o_hr <= 18) & np.isfinite(pday_ext) & (pday_ext >= 1.25 * ext_k)
        if win == "lon_asia_fade":
            win_l, win_s = lon_l, lon_s
        elif win == "ny_pm_fade":
            win_l, win_s = ny_l, ny_s
        else:
            win_l, win_s = (lon_l | ny_l), (lon_s | ny_s)
        sig_l = clean & win_l & (c > o) & (ibs >= 0.55) & ind["h4_not_strong_bear"]
        sig_s = clean & win_s & (c < o) & (ibs <= 0.45) & ind["h4_not_strong_bull"]
        el = (np.isfinite(e16) & (c >= e16)).astype(np.uint8)
        ex_s = (np.isfinite(e16) & (c <= e16)).astype(np.uint8)
    elif fam in _SWARM_SIGNALS_MAP:
        sig_l, sig_s, el, ex_s = _SWARM_SIGNALS_MAP[fam](fam, ind, params, base_ok)

    entry_ref = str(params.get("entry_ref", "base"))
    if entry_ref == "candle_confirm":
        sig_l &= (c > o) & (ibs >= 0.56)
        sig_s &= (c < o) & (ibs <= 0.44)
    elif entry_ref == "wick_or_body":
        sig_l &= (ind["dn_wick"] >= 0.35) | ((c > o) & (ind["body_ratio"] >= 0.50))
        sig_s &= (ind["up_wick"] >= 0.35) | ((c < o) & (ind["body_ratio"] >= 0.50))
    elif entry_ref == "prime_lon_ny":
        w_ok = (o_hr >= 6) & (o_hr <= 15)
        sig_l &= w_ok; sig_s &= w_ok
    elif entry_ref == "london_focus":
        w_ok = (o_hr >= 5) & (o_hr <= 11)
        sig_l &= w_ok; sig_s &= w_ok
    elif entry_ref == "ny_overlap":
        w_ok = (o_hr >= 11) & (o_hr <= 16)
        sig_l &= w_ok; sig_s &= w_ok
    elif entry_ref == "h4_strict":
        sig_l &= ind["h4_bull"]
        sig_s &= ind["h4_bear"]
    elif entry_ref == "no_runaway_adx":
        adx_ok = ind["h4_adx14"] <= 30.0
        sig_l &= adx_ok; sig_s &= adx_ok
    elif entry_ref == "tight_spread_er_trend":
        ok2 = (sp <= 0.80 * max_sp) & (ind["er20"] >= 0.22)
        sig_l &= ok2; sig_s &= ok2
    elif entry_ref == "tight_spread_er_mr":
        ok2 = (sp <= 0.80 * max_sp) & (ind["er20"] <= 0.38)
        sig_l &= ok2; sig_s &= ok2
    elif entry_ref == "fri_cutoff_13":
        ok_t = ~(((ind["c_dow"] == 4) & (o_hr >= 13)) | ((ind["c_dow"] == 0) & (o_hr < 6)))
        sig_l &= ok_t; sig_s &= ok_t
    elif entry_ref == "d1_trend_align":
        ok_t = ~((ind["c_dow"] == 4) & (o_hr >= 14))
        sig_l &= ind["d1_bull"] & ok_t
        sig_s &= ind["d1_bear"] & ok_t
    elif entry_ref == "d1_mr_guard":
        ok_t = (ind["h4_adx14"] <= 28.0) & (ind["atr_rel"] <= 1.35) & (~((ind["c_dow"] == 4) & (o_hr >= 14)))
        sig_l &= ind["d1_not_runaway_bear"] & ok_t
        sig_s &= ind["d1_not_runaway_bull"] & ok_t
    elif entry_ref == "pa_confirm_prime":
        ok_t = (o_hr >= 6) & (o_hr <= 16) & (sp <= 0.80 * max_sp) & (~((ind["c_dow"] == 4) & (o_hr >= 13)))
        sig_l &= ok_t & (c > o) & ((ibs >= 0.58) | (ind["dn_wick"] >= 0.35))
        sig_s &= ok_t & (c < o) & ((ibs <= 0.42) | (ind["up_wick"] >= 0.35))
    elif entry_ref == "low_vol_mr_clean":
        ok_t = (ind["atr_rel"] <= 1.25) & (ind["er20"] <= 0.34) & (sp <= 0.75 * max_sp) & (~((ind["c_dow"] == 4) & (o_hr >= 13)))
        sig_l &= ok_t; sig_s &= ok_t

    es = np.zeros(n, dtype=np.int8)
    es[sig_l & ~sig_s] = 1
    es[sig_s & ~sig_l] = -1
    cnt = int(np.count_nonzero(es))
    return es, el, ex_s, cnt


def _exit_flags_from_mode(ex_mode: str, el: np.ndarray, ex_s: np.ndarray, n: int) -> Tuple[np.ndarray, np.ndarray, int, int, float, float]:
    if ex_mode == "ind_exit":
        return el, ex_s, 0, 0, 0.0, 1.25
    if ex_mode == "tp_stale":
        return np.zeros(n, dtype=np.uint8), np.zeros(n, dtype=np.uint8), 5, 0, 0.0, 1.25
    if ex_mode == "be_ratchet":
        return np.zeros(n, dtype=np.uint8), np.zeros(n, dtype=np.uint8), 0, 1, 0.0, 1.25
    if ex_mode == "ratchet_stale":
        return np.zeros(n, dtype=np.uint8), np.zeros(n, dtype=np.uint8), 5, 1, 0.0, 1.25
    if ex_mode == "chandelier_15":
        return np.zeros(n, dtype=np.uint8), np.zeros(n, dtype=np.uint8), 0, 0, 1.5, 1.25
    if ex_mode == "chandelier_22":
        return np.zeros(n, dtype=np.uint8), np.zeros(n, dtype=np.uint8), 0, 0, 2.2, 1.25
    if ex_mode == "fast_cut_ratchet":
        return np.zeros(n, dtype=np.uint8), np.zeros(n, dtype=np.uint8), 3, 1, 0.0, 0.85
    if ex_mode == "trail_fast_cut":
        return np.zeros(n, dtype=np.uint8), np.zeros(n, dtype=np.uint8), 3, 1, 1.8, 0.90
    return np.zeros(n, dtype=np.uint8), np.zeros(n, dtype=np.uint8), 0, 0, 0.0, 1.25


def compute_family_signals(
    family: str, ind: Dict[str, Any], params: Dict[str, Any], max_sp: float
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    es, el, ex_s, cnt = compute_family_raw_entries(family, ind, params, max_sp)
    n = int(ind["n"])
    ex_mode = str(params.get("exit_mode", "tp_time"))
    el_use, ex_use, stale, ratchet, trail_m, be_trig = _exit_flags_from_mode(ex_mode, el, ex_s, n)

    sym = str(ind.get("symbol", "")).strip().upper()
    max_sl_p = (
        max_sl_pips_for_symbol(sym, max_risk_usd=float(params.get("risk_usd", 85.0)))
        if (sym in MACRO_13_SYMBOLS or params.get("sizing_mode") != "atr_norm")
        else 220.0
    )
    min_sl = 5.0 if int(ind["tf"]) <= 10 else 7.0
    atr_safe = np.nan_to_num(ind["atr14_pips"], nan=12.0)
    sl_a = np.clip(atr_safe * float(params["sl_m"]), min_sl, max_sl_p)
    tp_a = np.clip(atr_safe * float(params["tp_m"]), min_sl * 1.5, max_sl_p * 3.2)

    comm_p, slip_p = _get_symbol_exec_params(sym)[:2] if sym else (0.40, 0.20)
    roll_flat = int(params["roll_flat"]) if "roll_flat" in params else (1 if int(ind["tf"]) <= 30 else 0)
    sigs = build_dynamic_exit_signals_v3(
        es, el_use, ex_use, sl_a, tp_a,
        max(5, int(params["max_hold"])),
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


def render_standalone_strategy(cand: Dict[str, Any]) -> str:
    family = str(cand["family"]).upper()
    symbol = str(cand["symbol"]).upper()
    if symbol in MACRO_13_SYMBOLS:
        from ta_edge_sop.four_frontiers.dukascopy_macro_miner import register_macro_miner_specs
        register_macro_miner_specs()
    tf_min = int(cand["tf"])
    params = dict(cand["params"])
    max_sp = float(cand.get("max_spread", DEFAULT_SPREAD_LIMITS.get(symbol, 2.5)))
    fam_name = FAMILY_NAMES.get(family, family)
    t_risk = float(cand.get("target_risk_usd", params.get("target_risk_usd", 0.0)))
    min_lot_val = float(cand.get("min_lot", params.get("min_lot", 0.04)))
    max_lot_val = float(cand.get("max_lot", params.get("max_lot", 0.50)))
    pv_import = ", PIP_VALUES_USD" if t_risk > 0.0 else ""
    macro_hook = (
        "from ta_edge_sop.four_frontiers.dukascopy_macro_miner import register_macro_miner_specs\n"
        "register_macro_miner_specs()\n"
    ) if symbol in MACRO_13_SYMBOLS else ""
    sizing_block = (
        f'\n    sizing_mode = "atr_norm"\n    target_risk_usd = {t_risk}\n    min_lot = {min_lot_val}\n    max_lot = {max_lot_val}'
        if t_risk > 0.0 else ""
    )
    compute_lots_block = (
        "\n\n    def compute_lots(self, sl_pips: float) -> float:\n"
        "        pv = float(PIP_VALUES_USD.get(self.symbol, 10.0))\n"
        "        return float(np.round(np.clip(self.target_risk_usd / (max(float(sl_pips), 5.0) * pv), self.min_lot, self.max_lot), 2))"
        if t_risk > 0.0 else ""
    )

    return f'''#!/usr/bin/env python3
"""Standalone Causal Strategy: {family} {fam_name} ({symbol} M{tf_min})"""
from __future__ import annotations
{macro_hook}from typing import Any, Dict, Optional, Tuple
import numpy as np
import pandas as pd
from tick_engine.core.causal_bars import align_htf_to_ltf, build_causal_time_bars, get_session_hours, resample_causal_bars
from tick_engine.core.config import PIP_SIZES{pv_import}
from ta_edge_sop.intraday_families_10yr import compute_family_signals, precompute_family_indicators
from ta_edge_sop.ta_core import adx, atr, compute_causal_week_end, ema, er

FAMILY = {family!r}
PARAMS: Dict[str, Any] = {params!r}


class Intraday10YrStrategy:
    name = "{family}_{fam_name}_{symbol}_M{tf_min}"
    tf_min = {tf_min}
    max_spread = {max_sp}{sizing_block}

    def __init__(self, symbol: str = "{symbol}", asset: Optional[str] = None, pip_size: Optional[float] = None, **kwargs):
        self.symbol = (asset or symbol or "{symbol}").upper()
        self.pip_size = float(pip_size if pip_size is not None else PIP_SIZES.get(self.symbol, 0.0001)){compute_lots_block}

    def generate_signals(self, ticks: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        n_ticks = len(ticks)
        sigs = np.zeros(n_ticks, dtype=np.int8)
        sl_arr = np.zeros(n_ticks, dtype=np.float64)
        tp_arr = np.zeros(n_ticks, dtype=np.float64)
        if n_ticks == 0:
            return sigs, sl_arr, tp_arr

        ps = self.pip_size
        base_tf = 5 if self.tf_min in (5, 10) else 15
        base_bars = build_causal_time_bars(ticks, timeframe_min=base_tf, pip_size=ps)
        if base_bars.empty:
            return sigs, sl_arr, tp_arr
        bars = base_bars if self.tf_min == base_tf else resample_causal_bars(base_bars, timeframe_min=self.tf_min, pip_size=ps)
        if bars.empty or len(bars) < 25:
            return sigs, sl_arr, tp_arr

        n_bars = len(bars)
        o = bars["open"].to_numpy(np.float64)
        h = bars["high"].to_numpy(np.float64)
        l = bars["low"].to_numpy(np.float64)
        c = bars["close"].to_numpy(np.float64)
        sp = np.maximum(bars["spread_pips"].to_numpy(np.float64), 0.1)
        o_hr = get_session_hours(bars, self.tf_min).astype(np.int8)
        c_hr = bars.index.hour.to_numpy(np.int8)
        c_dow = bars.index.dayofweek.to_numpy(np.int8)
        bms = bars["close_time_ms"].to_numpy(np.int64)
        fri_close, week_end = compute_causal_week_end(bms, c_dow, c_hr)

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
            "symbol": self.symbol, "n": n_bars, "tf": self.tf_min, "ps": ps, "bars": bars,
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
        ind = precompute_family_indicators(FAMILY, ctx)
        bar_sigs, bar_sl, bar_tp, _ = compute_family_signals(FAMILY, ind, PARAMS, self.max_spread)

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


Strategy = Intraday10YrStrategy
'''


# ==============================================================================
# Single-Position Multi-Regime Composite Engine (Max 1 Open Trade = 0.20 Lot)
# ==============================================================================
@njit(cache=True)
def _merge_composite_m15_kernel(
    es_mat: np.ndarray,
    el_mat: np.ndarray,
    exs_mat: np.ndarray,
    sl_mat: np.ndarray,
    tp_mat: np.ndarray,
    atr_mat: np.ndarray,
    mh_arr: np.ndarray,
    stale_arr: np.ndarray,
    ratch_arr: np.ndarray,
    roll_arr: np.ndarray,
    fri_close: np.ndarray,
    week_end: np.ndarray,
    c_hr15: np.ndarray,
    bo15: np.ndarray,
    bh15: np.ndarray,
    bl15: np.ndarray,
    bc15: np.ndarray,
    ao15: np.ndarray,
    ah15: np.ndarray,
    al15: np.ndarray,
    ac15: np.ndarray,
    ps: float,
    comm_pips: float,
    slip_pips: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    k_cnt, n = es_mat.shape
    out_sig = np.zeros(n, dtype=np.int8)
    out_sl = np.full(n, 15.0, dtype=np.float64)
    out_tp = np.full(n, 30.0, dtype=np.float64)

    sim_pos = 0
    act_k = 0
    bars_held = 0
    ent_px = 0.0
    sl_px = 0.0
    tp_px = 0.0
    ent_atr = 0.0
    best_fav = 0.0

    pend_dir = 0
    pend_k = 0
    pend_sl = 0.0
    pend_tp = 0.0
    pend_atr = 0.0
    comm_px = comm_pips * ps

    for i in range(n):
        if pend_dir != 0:
            if (roll_arr[pend_k] == -1 or week_end[i] == 0) and not (roll_arr[pend_k] == 1 and c_hr15[i] >= 20):
                if pend_dir == 1:
                    sim_pos = 1
                    ent_px = ao15[i] + slip_pips * ps
                    sl_px = ent_px - pend_sl * ps if pend_sl > 0.0 else 0.0
                    tp_px = ent_px + pend_tp * ps if pend_tp > 0.0 else 0.0
                else:
                    sim_pos = -1
                    ent_px = bo15[i] - slip_pips * ps
                    sl_px = ent_px + pend_sl * ps if pend_sl > 0.0 else 0.0
                    tp_px = ent_px - pend_tp * ps if pend_tp > 0.0 else 0.0
                act_k = pend_k
                bars_held = 0
                ent_atr = pend_atr
                best_fav = 0.0
            pend_dir = 0

        if sim_pos == 1:
            if sl_px > 0.0 and bl15[i] <= sl_px:
                sim_pos = 0
                bars_held = 0
                best_fav = 0.0
            elif tp_px > 0.0 and bh15[i] >= tp_px:
                sim_pos = 0
                bars_held = 0
                best_fav = 0.0
        elif sim_pos == -1:
            if sl_px > 0.0 and ah15[i] >= sl_px:
                sim_pos = 0
                bars_held = 0
                best_fav = 0.0
            elif tp_px > 0.0 and al15[i] <= tp_px:
                sim_pos = 0
                bars_held = 0
                best_fav = 0.0

        if sim_pos != 0:
            if (roll_arr[act_k] >= 0 and (fri_close[i] == 1 or week_end[i] == 1)) or (roll_arr[act_k] == 1 and c_hr15[i] >= 20):
                out_sig[i] = 2
                sim_pos = 0
                bars_held = 0
                best_fav = 0.0
                pend_dir = 0
                continue
        elif fri_close[i] == 1 or week_end[i] == 1:
            pend_dir = 0
            continue

        if sim_pos != 0:
            bars_held += 1
            fav_now = (bh15[i] - ent_px) if sim_pos == 1 else (ent_px - al15[i])
            if fav_now > best_fav:
                best_fav = fav_now
            net_now = (bc15[i] - ent_px - comm_px) if sim_pos == 1 else (ent_px - ac15[i] - comm_px)
            need_exit = False
            if sim_pos == 1 and el_mat[act_k, i] == 1:
                need_exit = True
            elif sim_pos == -1 and exs_mat[act_k, i] == 1:
                need_exit = True
            elif ratch_arr[act_k] == 1 and ent_atr > 0.0:
                if best_fav >= 2.00 * ent_atr:
                    floor = 0.55 * best_fav
                    if net_now <= floor:
                        need_exit = True
                elif best_fav >= 1.25 * ent_atr:
                    floor = 0.15 * ent_atr
                    if net_now <= floor:
                        need_exit = True
            st_b = stale_arr[act_k]
            if not need_exit and st_b > 0 and bars_held == st_b and ent_atr > 0.0 and best_fav < 0.30 * ent_atr:
                if net_now <= -0.15 * ent_atr:
                    need_exit = True
            if not need_exit and mh_arr[act_k] > 0 and bars_held >= mh_arr[act_k]:
                need_exit = True
            if need_exit:
                out_sig[i] = 2
                sim_pos = 0
                bars_held = 0
                best_fav = 0.0
            continue

        if i < n - 1:
            for k in range(k_cnt):
                s = es_mat[k, i]
                if s == 1 or s == -1:
                    out_sig[i] = s
                    out_sl[i] = sl_mat[k, i]
                    out_tp[i] = tp_mat[k, i]
                    pend_dir = s
                    pend_k = k
                    pend_sl = sl_mat[k, i]
                    pend_tp = tp_mat[k, i]
                    pend_atr = atr_mat[k, i]
                    break
    return out_sig, out_sl, out_tp


@njit(cache=True)
def _merge_composite_m15_kernel_trail(
    es_mat: np.ndarray,
    el_mat: np.ndarray,
    exs_mat: np.ndarray,
    sl_mat: np.ndarray,
    tp_mat: np.ndarray,
    atr_mat: np.ndarray,
    mh_arr: np.ndarray,
    stale_arr: np.ndarray,
    ratch_arr: np.ndarray,
    roll_arr: np.ndarray,
    fri_close: np.ndarray,
    week_end: np.ndarray,
    c_hr15: np.ndarray,
    bo15: np.ndarray,
    bh15: np.ndarray,
    bl15: np.ndarray,
    bc15: np.ndarray,
    ao15: np.ndarray,
    ah15: np.ndarray,
    al15: np.ndarray,
    ac15: np.ndarray,
    ps: float,
    comm_pips: float,
    slip_pips: float,
    trail_arr: np.ndarray,
    be_trig_arr: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    k_cnt, n = es_mat.shape
    out_sig = np.zeros(n, dtype=np.int8)
    out_sl = np.full(n, 15.0, dtype=np.float64)
    out_tp = np.full(n, 30.0, dtype=np.float64)

    sim_pos = 0
    act_k = 0
    bars_held = 0
    ent_px = 0.0
    sl_px = 0.0
    tp_px = 0.0
    ent_atr = 0.0
    best_fav = 0.0

    pend_dir = 0
    pend_k = 0
    pend_sl = 0.0
    pend_tp = 0.0
    pend_atr = 0.0
    comm_px = comm_pips * ps

    for i in range(n):
        if pend_dir != 0:
            if (roll_arr[pend_k] == -1 or week_end[i] == 0) and not (roll_arr[pend_k] == 1 and c_hr15[i] >= 20):
                if pend_dir == 1:
                    sim_pos = 1
                    ent_px = ao15[i] + slip_pips * ps
                    sl_px = ent_px - pend_sl * ps if pend_sl > 0.0 else 0.0
                    tp_px = ent_px + pend_tp * ps if pend_tp > 0.0 else 0.0
                else:
                    sim_pos = -1
                    ent_px = bo15[i] - slip_pips * ps
                    sl_px = ent_px + pend_sl * ps if pend_sl > 0.0 else 0.0
                    tp_px = ent_px - pend_tp * ps if pend_tp > 0.0 else 0.0
                act_k = pend_k
                bars_held = 0
                ent_atr = pend_atr
                best_fav = 0.0
            pend_dir = 0

        if sim_pos == 1:
            if sl_px > 0.0 and bl15[i] <= sl_px:
                sim_pos = 0
                bars_held = 0
                best_fav = 0.0
            elif tp_px > 0.0 and bh15[i] >= tp_px:
                sim_pos = 0
                bars_held = 0
                best_fav = 0.0
        elif sim_pos == -1:
            if sl_px > 0.0 and ah15[i] >= sl_px:
                sim_pos = 0
                bars_held = 0
                best_fav = 0.0
            elif tp_px > 0.0 and al15[i] <= tp_px:
                sim_pos = 0
                bars_held = 0
                best_fav = 0.0

        if sim_pos != 0:
            if (roll_arr[act_k] >= 0 and (fri_close[i] == 1 or week_end[i] == 1)) or (roll_arr[act_k] == 1 and c_hr15[i] >= 20):
                out_sig[i] = 2
                sim_pos = 0
                bars_held = 0
                best_fav = 0.0
                pend_dir = 0
                continue
        elif fri_close[i] == 1 or week_end[i] == 1:
            pend_dir = 0
            continue

        if sim_pos != 0:
            bars_held += 1
            fav_now = (bh15[i] - ent_px) if sim_pos == 1 else (ent_px - al15[i])
            if fav_now > best_fav:
                best_fav = fav_now
            net_now = (bc15[i] - ent_px - comm_px) if sim_pos == 1 else (ent_px - ac15[i] - comm_px)
            need_exit = False
            if sim_pos == 1 and el_mat[act_k, i] == 1:
                need_exit = True
            elif sim_pos == -1 and exs_mat[act_k, i] == 1:
                need_exit = True
            elif trail_arr[act_k] > 0.0 and ent_atr > 0.0 and best_fav >= 1.00 * ent_atr:
                trail_floor = best_fav - trail_arr[act_k] * ent_atr
                if net_now <= trail_floor:
                    need_exit = True
            if not need_exit and ratch_arr[act_k] == 1 and ent_atr > 0.0:
                if best_fav >= 2.00 * ent_atr:
                    if net_now <= 0.55 * best_fav:
                        need_exit = True
                elif best_fav >= be_trig_arr[act_k] * ent_atr:
                    if net_now <= 0.12 * ent_atr:
                        need_exit = True
            st_b = stale_arr[act_k]
            if not need_exit and st_b > 0 and bars_held == st_b and ent_atr > 0.0 and best_fav < 0.30 * ent_atr:
                if net_now <= -0.15 * ent_atr:
                    need_exit = True
            if not need_exit and mh_arr[act_k] > 0 and bars_held >= mh_arr[act_k]:
                need_exit = True
            if need_exit:
                out_sig[i] = 2
                sim_pos = 0
                bars_held = 0
                best_fav = 0.0
            continue

        if i < n - 1:
            for k in range(k_cnt):
                s = es_mat[k, i]
                if s == 1 or s == -1:
                    out_sig[i] = s
                    out_sl[i] = sl_mat[k, i]
                    out_tp[i] = tp_mat[k, i]
                    pend_dir = s
                    pend_k = k
                    pend_sl = sl_mat[k, i]
                    pend_tp = tp_mat[k, i]
                    pend_atr = atr_mat[k, i]
                    break
    return out_sig, out_sl, out_tp


def build_m15_component_arrays(
    m15_ctx: Dict[str, Any],
    comp_spec: Dict[str, Any],
    max_sp: float,
    tf_ctx_cache: Optional[Dict[int, Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Maps a single-TF (multiples of M15) component causally onto exact M15 bar-close indices."""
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
        bars_k = resample_causal_bars(m15_bars, timeframe_min=tf_min, pip_size=ps)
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

    ind = precompute_family_indicators(fam, ctx_k)
    es_k, el_k, exs_k, _ = compute_family_raw_entries(fam, ind, params, max_sp)
    el_use, ex_use, stale, ratchet, trail_m, be_trig = _exit_flags_from_mode(
        str(params.get("exit_mode", "tp_time")), el_k, exs_k, int(ctx_k["n"])
    )
    sym = str(m15_ctx.get("symbol", "")).strip().upper()
    max_sl_p = (
        max_sl_pips_for_symbol(sym, max_risk_usd=float(params.get("risk_usd", 85.0)))
        if (sym in MACRO_13_SYMBOLS or params.get("sizing_mode") != "atr_norm")
        else 220.0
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
    return {
        "es": es15, "el": el15, "exs": exs15,
        "sl": sl15, "tp": tp15, "atr": atr15,
        "mh": int(max(5, int(params["max_hold"])) * scale),
        "stale": int(stale * scale),
        "ratchet": int(ratchet),
        "roll_flat": int(params["roll_flat"]) if "roll_flat" in params else (1 if tf_min <= 30 else 0),
        "trail_m": float(trail_m),
        "be_trig": float(be_trig),
    }


def compute_composite_m15_signals(
    m15_ctx: Dict[str, Any],
    comp_specs: List[Dict[str, Any]],
    max_sp: float,
    precomp_list: Optional[List[Dict[str, Any]]] = None,
    enable_trail: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if precomp_list is None:
        tf_cache: Dict[int, Dict[str, Any]] = {}
        precomp_list = [build_m15_component_arrays(m15_ctx, sp, max_sp, tf_cache) for sp in comp_specs]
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
    sym = str(m15_ctx.get("symbol", "")).strip().upper()
    comm_p, slip_p = _get_symbol_exec_params(sym)[:2] if sym else (0.40, 0.20)
    fri_close = m15_ctx.get("fri_close", np.zeros(int(m15_ctx["n"]), dtype=np.uint8))
    if enable_trail:
        trail_arr = np.asarray([p.get("trail_m", p.get("trail", 0.0)) for p in precomp_list], dtype=np.float64)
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


def render_composite_strategy(cand: Dict[str, Any]) -> str:
    symbol = str(cand["symbol"]).upper()
    if symbol in MACRO_13_SYMBOLS:
        from ta_edge_sop.four_frontiers.dukascopy_macro_miner import register_macro_miner_specs
        register_macro_miner_specs()
    cid = str(cand["candidate_id"])
    specs = [{"family": c["family"], "tf": int(c["tf"]), "params": dict(c["params"])} for c in cand["components"]]
    max_sp = float(cand.get("max_spread", DEFAULT_SPREAD_LIMITS.get(symbol, 2.5)))
    t_risk = float(cand.get("target_risk_usd", 0.0))
    min_lot_val = float(cand.get("min_lot", 0.04))
    max_lot_val = float(cand.get("max_lot", 0.50))
    trail_arg = ", enable_trail=True" if cand.get("enable_trail") else ""
    pv_import = ", PIP_VALUES_USD" if t_risk > 0.0 else ""
    macro_hook = (
        "from ta_edge_sop.four_frontiers.dukascopy_macro_miner import register_macro_miner_specs\n"
        "register_macro_miner_specs()\n"
    ) if symbol in MACRO_13_SYMBOLS else ""
    sizing_block = (
        f'\n    sizing_mode = "atr_norm"\n    target_risk_usd = {t_risk}\n    min_lot = {min_lot_val}\n    max_lot = {max_lot_val}'
        if t_risk > 0.0 else ""
    )
    compute_lots_block = (
        "\n\n    def compute_lots(self, sl_pips: float) -> float:\n"
        "        pv = float(PIP_VALUES_USD.get(self.symbol, 10.0))\n"
        "        return float(np.round(np.clip(self.target_risk_usd / (max(float(sl_pips), 5.0) * pv), self.min_lot, self.max_lot), 2))"
        if t_risk > 0.0 else ""
    )

    return f'''#!/usr/bin/env python3
"""Standalone Single-Position Multi-Regime Composite Strategy: {cid} ({symbol})"""
from __future__ import annotations
{macro_hook}from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from tick_engine.core.causal_bars import align_htf_to_ltf, build_causal_time_bars, get_session_hours, resample_causal_bars
from tick_engine.core.config import PIP_SIZES{pv_import}
from ta_edge_sop.intraday_families_10yr import compute_composite_m15_signals
from ta_edge_sop.ta_core import adx, atr, compute_causal_week_end, ema, er

COMPONENTS: List[Dict[str, Any]] = {specs!r}


class CompositeIntraday10YrStrategy:
    name = "{cid}"
    tf_min = 15
    max_spread = {max_sp}{sizing_block}

    def __init__(self, symbol: str = "{symbol}", asset: Optional[str] = None, pip_size: Optional[float] = None, **kwargs):
        self.symbol = (asset or symbol or "{symbol}").upper()
        self.pip_size = float(pip_size if pip_size is not None else PIP_SIZES.get(self.symbol, 0.0001)){compute_lots_block}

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

        n_bars = len(bars)
        o = bars["open"].to_numpy(np.float64)
        h = bars["high"].to_numpy(np.float64)
        l = bars["low"].to_numpy(np.float64)
        c = bars["close"].to_numpy(np.float64)
        sp = np.maximum(bars["spread_pips"].to_numpy(np.float64), 0.1)
        o_hr = get_session_hours(bars, 15).astype(np.int8)
        c_hr = bars.index.hour.to_numpy(np.int8)
        c_dow = bars.index.dayofweek.to_numpy(np.int8)
        bms = bars["close_time_ms"].to_numpy(np.int64)
        fri_close, week_end = compute_causal_week_end(bms, c_dow, c_hr)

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
        bar_sigs, bar_sl, bar_tp = compute_composite_m15_signals(m15_ctx, COMPONENTS, self.max_spread{trail_arg})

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


Strategy = CompositeIntraday10YrStrategy
'''


# ==============================================================================
# V2 Composite Engine (Chandelier + H4/D1 Alignment + Surgical Exit Meta)
# ==============================================================================
@njit(cache=True)
def _merge_composite_m15_kernel_v2(
    es_mat: np.ndarray,
    el_mat: np.ndarray,
    exs_mat: np.ndarray,
    sl_mat: np.ndarray,
    tp_mat: np.ndarray,
    atr_mat: np.ndarray,
    mh_arr: np.ndarray,
    stale_arr: np.ndarray,
    ratch_arr: np.ndarray,
    roll_arr: np.ndarray,
    trail_arr: np.ndarray,
    be_trig_arr: np.ndarray,
    adv_cut_arr: np.ndarray,
    prog_lock_arr: np.ndarray,
    fri_close: np.ndarray,
    week_end: np.ndarray,
    c_hr15: np.ndarray,
    c_dow15: np.ndarray,
    bo15: np.ndarray,
    bh15: np.ndarray,
    bl15: np.ndarray,
    bc15: np.ndarray,
    ao15: np.ndarray,
    ah15: np.ndarray,
    al15: np.ndarray,
    ac15: np.ndarray,
    ps: float,
    comm_pips: float,
    slip_pips: float,
    comp_loss_cd: int = 0,
    comp_adv_cut: float = 0.0,
    comp_prog_lock: int = 0,
    comp_fri_cut: int = 0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    k_cnt, n = es_mat.shape
    out_sig = np.zeros(n, dtype=np.int8)
    out_sl = np.full(n, 15.0, dtype=np.float64)
    out_tp = np.full(n, 30.0, dtype=np.float64)

    sim_pos = 0
    act_k = 0
    bars_held = 0
    ent_px = 0.0
    sl_px = 0.0
    tp_px = 0.0
    ent_atr = 0.0
    best_fav = 0.0

    pend_dir = 0
    pend_k = 0
    pend_sl = 0.0
    pend_tp = 0.0
    pend_atr = 0.0
    comm_px = comm_pips * ps
    cd_rem = 0

    for i in range(n):
        if cd_rem > 0:
            cd_rem -= 1
        if pend_dir != 0:
            if (roll_arr[pend_k] == -1 or week_end[i] == 0) and not (roll_arr[pend_k] == 1 and c_hr15[i] >= 20):
                if pend_dir == 1:
                    sim_pos = 1
                    ent_px = ao15[i] + slip_pips * ps
                    sl_px = ent_px - pend_sl * ps if pend_sl > 0.0 else 0.0
                    tp_px = ent_px + pend_tp * ps if pend_tp > 0.0 else 0.0
                else:
                    sim_pos = -1
                    ent_px = bo15[i] - slip_pips * ps
                    sl_px = ent_px + pend_sl * ps if pend_sl > 0.0 else 0.0
                    tp_px = ent_px - pend_tp * ps if pend_tp > 0.0 else 0.0
                act_k = pend_k
                bars_held = 0
                ent_atr = pend_atr
                best_fav = 0.0
            pend_dir = 0

        if sim_pos == 1:
            if sl_px > 0.0 and bl15[i] <= sl_px:
                sim_pos = 0
                bars_held = 0
                best_fav = 0.0
                if comp_loss_cd > 0:
                    cd_rem = comp_loss_cd
            elif tp_px > 0.0 and bh15[i] >= tp_px:
                sim_pos = 0
                bars_held = 0
                best_fav = 0.0
        elif sim_pos == -1:
            if sl_px > 0.0 and ah15[i] >= sl_px:
                sim_pos = 0
                bars_held = 0
                best_fav = 0.0
                if comp_loss_cd > 0:
                    cd_rem = comp_loss_cd
            elif tp_px > 0.0 and al15[i] <= tp_px:
                sim_pos = 0
                bars_held = 0
                best_fav = 0.0

        if sim_pos != 0:
            if (roll_arr[act_k] >= 0 and (fri_close[i] == 1 or week_end[i] == 1)) or (roll_arr[act_k] == 1 and c_hr15[i] >= 20):
                out_sig[i] = 2
                sim_pos = 0
                bars_held = 0
                best_fav = 0.0
                pend_dir = 0
                if week_end[i] == 1:
                    cd_rem = 0
                continue
        elif fri_close[i] == 1 or week_end[i] == 1:
            pend_dir = 0
            if week_end[i] == 1:
                cd_rem = 0
            continue

        if sim_pos != 0:
            bars_held += 1
            fav_now = (bh15[i] - ent_px) if sim_pos == 1 else (ent_px - al15[i])
            if fav_now > best_fav:
                best_fav = fav_now
            net_now = (bc15[i] - ent_px - comm_px) if sim_pos == 1 else (ent_px - ac15[i] - comm_px)
            need_exit = False
            if sim_pos == 1 and el_mat[act_k, i] == 1:
                need_exit = True
            elif sim_pos == -1 and exs_mat[act_k, i] == 1:
                need_exit = True
            elif trail_arr[act_k] > 0.0 and ent_atr > 0.0 and best_fav >= 1.00 * ent_atr:
                trail_floor = best_fav - trail_arr[act_k] * ent_atr
                if net_now <= trail_floor:
                    need_exit = True
            if not need_exit and ratch_arr[act_k] == 1 and ent_atr > 0.0:
                if best_fav >= 2.00 * ent_atr:
                    if net_now <= 0.55 * best_fav:
                        need_exit = True
                elif best_fav >= be_trig_arr[act_k] * ent_atr:
                    if net_now <= 0.12 * ent_atr:
                        need_exit = True
            pl_use = prog_lock_arr[act_k] if prog_lock_arr[act_k] > comp_prog_lock else comp_prog_lock
            if not need_exit and pl_use == 1 and ent_atr > 0.0:
                if best_fav >= 2.40 * ent_atr and net_now <= 0.68 * best_fav:
                    need_exit = True
                elif best_fav >= 1.50 * ent_atr and net_now <= 0.45 * best_fav:
                    need_exit = True
                elif best_fav >= 0.85 * ent_atr and net_now <= 0.10 * ent_atr:
                    need_exit = True
            ac_use = adv_cut_arr[act_k] if adv_cut_arr[act_k] > comp_adv_cut else comp_adv_cut
            if not need_exit and ac_use > 0.0 and ent_atr > 0.0 and bars_held >= 1:
                opp_bar = (bc15[i] < bo15[i]) if sim_pos == 1 else (ac15[i] > ao15[i])
                if opp_bar and net_now <= -ac_use * ent_atr:
                    need_exit = True
            st_b = stale_arr[act_k]
            if not need_exit and st_b > 0 and bars_held == st_b and ent_atr > 0.0 and best_fav < 0.30 * ent_atr:
                if net_now <= -0.15 * ent_atr:
                    need_exit = True
            if not need_exit and mh_arr[act_k] > 0 and bars_held >= mh_arr[act_k]:
                need_exit = True
            if need_exit:
                out_sig[i] = 2
                sim_pos = 0
                bars_held = 0
                best_fav = 0.0
                if comp_loss_cd > 0 and net_now < 0.0:
                    cd_rem = comp_loss_cd
            continue

        if comp_fri_cut == 1 and ((c_dow15[i] == 4 and c_hr15[i] >= 13) or (c_dow15[i] == 0 and c_hr15[i] < 6)):
            continue

        if cd_rem == 0 and i < n - 1:
            for k in range(k_cnt):
                s = es_mat[k, i]
                if s == 1 or s == -1:
                    out_sig[i] = s
                    out_sl[i] = sl_mat[k, i]
                    out_tp[i] = tp_mat[k, i]
                    pend_dir = s
                    pend_k = k
                    pend_sl = sl_mat[k, i]
                    pend_tp = tp_mat[k, i]
                    pend_atr = atr_mat[k, i]
                    break
    return out_sig, out_sl, out_tp


def build_m15_component_arrays_v2(
    m15_ctx: Dict[str, Any],
    comp_spec: Dict[str, Any],
    max_sp: float,
    tf_ctx_cache: Optional[Dict[int, Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """V2 component mapper preserving H4 ADX14, D1 EMA90 slope, c_dow, trail_m, be_trig, adv_cut, prog_lock."""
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
        bars_k = resample_causal_bars(m15_bars, timeframe_min=tf_min, pip_size=ps)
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
            "symbol": str(m15_ctx.get("symbol", "")),
            "n": len(bars_k), "tf": tf_min, "ps": ps, "bars": bars_k,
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

    ind = precompute_family_indicators(fam, ctx_k)
    es_k, el_k, exs_k, _ = compute_family_raw_entries(fam, ind, params, max_sp)
    el_use, ex_use, stale, ratchet, trail_m, be_trig = _exit_flags_from_mode(
        str(params.get("exit_mode", "tp_time")), el_k, exs_k, int(ctx_k["n"])
    )
    sym = str(m15_ctx.get("symbol", "")).strip().upper()
    max_sl_p = (
        max_sl_pips_for_symbol(sym, max_risk_usd=float(params.get("risk_usd", 85.0)))
        if (sym in MACRO_13_SYMBOLS or params.get("sizing_mode") != "atr_norm")
        else 220.0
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
    return {
        "es": es15, "el": el15, "exs": exs15,
        "sl": sl15, "tp": tp15, "atr": atr15,
        "mh": int(max(5, int(params["max_hold"])) * scale),
        "stale": int(stale * scale),
        "ratchet": int(ratchet),
        "roll_flat": int(params["roll_flat"]) if "roll_flat" in params else (1 if tf_min <= 30 else 0),
        "trail": float(trail_m),
        "be_trig": float(be_trig),
        "adv_cut": float(params.get("adv_cut", 0.0)),
        "prog_lock": int(params.get("prog_lock", 0)),
    }


def compute_composite_m15_signals_v2(
    m15_ctx: Dict[str, Any],
    comp_specs: List[Dict[str, Any]],
    max_sp: float,
    precomp_list: Optional[List[Dict[str, Any]]] = None,
    comp_meta: Optional[Dict[str, Any]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if precomp_list is None:
        tf_cache: Dict[int, Dict[str, Any]] = {}
        precomp_list = [build_m15_component_arrays_v2(m15_ctx, sp, max_sp, tf_cache) for sp in comp_specs]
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
    trail_arr = np.asarray([p.get("trail", 0.0) for p in precomp_list], dtype=np.float64)
    be_trig_arr = np.asarray([p.get("be_trig", 1.25) for p in precomp_list], dtype=np.float64)
    adv_cut_arr = np.asarray([p.get("adv_cut", 0.0) for p in precomp_list], dtype=np.float64)
    prog_lock_arr = np.asarray([p.get("prog_lock", 0) for p in precomp_list], dtype=np.int8)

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

    sym = str(m15_ctx.get("symbol", "")).strip().upper()
    comm_p, slip_p = _get_symbol_exec_params(sym)[:2] if sym else (0.40, 0.20)
    fri_close = m15_ctx.get("fri_close", np.zeros(int(m15_ctx["n"]), dtype=np.uint8))
    c_dow15 = m15_ctx["c_dow"] if "c_dow" in m15_ctx else m15_ctx["bars"].index.dayofweek.to_numpy(np.int8)
    meta = comp_meta or {}
    return _merge_composite_m15_kernel_v2(
        es_mat, el_mat, exs_mat, sl_mat, tp_mat, atr_mat,
        mh_arr, stale_arr, ratch_arr, roll_arr,
        trail_arr, be_trig_arr, adv_cut_arr, prog_lock_arr,
        fri_close, m15_ctx["week_end"], m15_ctx["c_hr"], c_dow15,
        bo15, bh15, bl15, bc15, ao15, ah15, al15, ac15,
        ps, float(comm_p), float(slip_p),
        int(meta.get("loss_cd", 0)),
        float(meta.get("adv_cut", 0.0)),
        int(meta.get("prog_lock", 0)),
        int(meta.get("fri_cut", 0)),
    )


def render_composite_strategy_v2(cand: Dict[str, Any]) -> str:
    symbol = str(cand["symbol"]).upper()
    if symbol in MACRO_13_SYMBOLS:
        from ta_edge_sop.four_frontiers.dukascopy_macro_miner import register_macro_miner_specs
        register_macro_miner_specs()
    cid = str(cand["candidate_id"])
    specs = [{"family": c["family"], "tf": int(c["tf"]), "params": dict(c["params"])} for c in cand["components"]]
    comp_meta = dict(cand.get("comp_meta", {}))
    max_sp = float(cand.get("max_spread", DEFAULT_SPREAD_LIMITS.get(symbol, 2.5)))
    t_risk = float(cand.get("target_risk_usd", 0.0))
    min_lot_val = float(cand.get("min_lot", 0.04))
    max_lot_val = float(cand.get("max_lot", 0.50))
    pv_import = ", PIP_VALUES_USD" if t_risk > 0.0 else ""
    macro_hook = (
        "from ta_edge_sop.four_frontiers.dukascopy_macro_miner import register_macro_miner_specs\n"
        "register_macro_miner_specs()\n"
    ) if symbol in MACRO_13_SYMBOLS else ""
    sizing_block = (
        f'\n    sizing_mode = "atr_norm"\n    target_risk_usd = {t_risk}\n    min_lot = {min_lot_val}\n    max_lot = {max_lot_val}'
        if t_risk > 0.0 else ""
    )
    compute_lots_block = (
        "\n\n    def compute_lots(self, sl_pips: float) -> float:\n"
        "        pv = float(PIP_VALUES_USD.get(self.symbol, 10.0))\n"
        "        return float(np.round(np.clip(self.target_risk_usd / (max(float(sl_pips), 5.0) * pv), self.min_lot, self.max_lot), 2))"
        if t_risk > 0.0 else ""
    )

    return f'''#!/usr/bin/env python3
"""Standalone Single-Position Multi-Regime Composite V2 Strategy: {cid} ({symbol})"""
from __future__ import annotations
{macro_hook}from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from tick_engine.core.causal_bars import align_htf_to_ltf, build_causal_time_bars, get_session_hours, resample_causal_bars
from tick_engine.core.config import PIP_SIZES{pv_import}
from ta_edge_sop.intraday_families_10yr import compute_composite_m15_signals_v2
from ta_edge_sop.ta_core import adx, atr, compute_causal_week_end, ema, er

COMPONENTS: List[Dict[str, Any]] = {specs!r}
COMP_META: Dict[str, Any] = {comp_meta!r}


class CompositeV2Intraday10YrStrategy:
    name = "{cid}"
    tf_min = 15
    max_spread = {max_sp}{sizing_block}

    def __init__(self, symbol: str = "{symbol}", asset: Optional[str] = None, pip_size: Optional[float] = None, **kwargs):
        self.symbol = (asset or symbol or "{symbol}").upper()
        self.pip_size = float(pip_size if pip_size is not None else PIP_SIZES.get(self.symbol, 0.0001)){compute_lots_block}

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

        n_bars = len(bars)
        o = bars["open"].to_numpy(np.float64)
        h = bars["high"].to_numpy(np.float64)
        l = bars["low"].to_numpy(np.float64)
        c = bars["close"].to_numpy(np.float64)
        sp = np.maximum(bars["spread_pips"].to_numpy(np.float64), 0.1)
        o_hr = get_session_hours(bars, 15).astype(np.int8)
        c_hr = bars.index.hour.to_numpy(np.int8)
        c_dow = bars.index.dayofweek.to_numpy(np.int8)
        bms = bars["close_time_ms"].to_numpy(np.int64)
        fri_close, week_end = compute_causal_week_end(bms, c_dow, c_hr)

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
        bar_sigs, bar_sl, bar_tp = compute_composite_m15_signals_v2(m15_ctx, COMPONENTS, self.max_spread, comp_meta=COMP_META)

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


Strategy = CompositeV2Intraday10YrStrategy
'''
