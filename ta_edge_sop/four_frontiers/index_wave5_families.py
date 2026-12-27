#!/usr/bin/env python3
"""
Wave 5 Quantitative HTF Equity Index Specialist Families
(`ta_edge_sop/four_frontiers/index_wave5_families.py`)
=========================================================
Strictly-causal plugin exporting 5 HTF (`M120/M180/M240`) Equity Index specialist
families (`IX_21..IX_25`) across the 4 allowed global index CFDs (`SPXUSD`, `UKXGBP`,
`FRXEUR`, `HKXHKD`) with zero lookahead and bit-for-bit prefix-invariance:

  - `IX_21`: Causal Return-Quantile / Rolling-Percentile Extreme Reversal
             (non-parametric rolling percentile rank of causal K-bar log return
             against strictly past W bars + H4/D1/vol gate).
  - `IX_22`: Causal Efficiency-Ratio Adaptive Regime Switch
             (high `er(c, n)` trades Donchian breakout continuation; low `er(c, n)`
             fades stretched EMA / anchored cash-VWAP extremes).
  - `IX_23`: Causal Volatility-Normalized Oscillator Exhaustion & Snapback
             (`(c - 0.5*(dh+dl)) / max(atr, eps)` extreme excursion + causal Wilder
             RSI momentum turn).
  - `IX_24`: Causal Semi-Variance / Downside-Vol Skew Filter Trend & Capitulation Dip
             (trailing downside vs upside squared-return asymmetry gating equity-index
             capitulation long dips & breakdown shorts).
  - `IX_25`: Causal Narrow-Range-7 (`NR7`) Volatility Compression Cash Breakout
             (strictly past completed 7-bar minimum True Range compression
             `shift_past(tr, 1) <= min(tr[i-7:i-1])` breaking into exchange cash hours).

Note: Lazy-imports `index_specialist_miner` inside `_ism()` so `index_specialist_miner`
can import this plugin at top level without circular imports.
"""
from __future__ import annotations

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

from tick_engine.core.causal_bars import get_session_hours  # noqa: E402
from ta_edge_sop.intraday_families_10yr import precompute_family_indicators  # noqa: E402
from ta_edge_sop.lib import (  # noqa: E402
    cartesian_grid,
    dispatch_family_signals,
    semivariance_ratio,
    shift_past,
)
from ta_edge_sop.ta_core import (  # noqa: E402
    adx,
    atr,
    donchian_prev,
    ema,
    er,
    rolling_max,
    rolling_min,
    sma,
)


# ==============================================================================
# 1. Required Plugin Exports & Constants
# ==============================================================================
WAVE5_SPECIALIST_FAMILIES: Tuple[str, ...] = (
    "IX_21",
    "IX_22",
    "IX_23",
    "IX_24",
    "IX_25",
)

WAVE5_FAMILY_NAMES: Dict[str, str] = {
    "IX_21": "RETURN_QUANTILE_EXTREME_REVERSAL",
    "IX_22": "ER_ADAPTIVE_REGIME_SWITCH",
    "IX_23": "VOL_NORM_OSCILLATOR_SNAPBACK",
    "IX_24": "SEMIVAR_SKEW_CAPITULATION_TREND",
    "IX_25": "NR7_VOL_COMPRESSION_CASH_BREAKOUT",
}

_VALID_DIR_MODES: Tuple[str, ...] = ("both", "long_only", "short_only")

_IX21_RET_HORIZONS: Tuple[int, ...] = (3, 6)
_IX21_PCT_WINDOWS: Tuple[int, ...] = (30, 60)
_IX22_ER_PERIODS: Tuple[int, ...] = (14, 24)
_IX23_DON_PERIODS: Tuple[int, ...] = (14, 24)
_IX23_RSI_PERIODS: Tuple[int, ...] = (3, 5)
_IX24_SV_WINDOWS: Tuple[int, ...] = (20, 40)

# Curated risk/exit bundles covering loss_cd in (0, 3, 5), adv_cut in (0.0, 0.75),
# exit_mode in ("ind_exit", "be_ratchet", "chandelier_15", "tp_time"), and roll_flat in (-1, 0).
_W5_MR_RISK_EXITS: Tuple[Tuple[int, float, str, float, float, int, int], ...] = (
    (0, 0.0, "ind_exit", 1.5, 3.2, 16, 0),
    (3, 0.75, "be_ratchet", 1.5, 3.4, 20, -1),
    (5, 0.75, "chandelier_15", 1.6, 3.8, 24, -1),
    (3, 0.0, "tp_time", 1.4, 3.0, 14, 0),
)

_W5_TREND_RISK_EXITS: Tuple[Tuple[int, float, str, float, float, int, int], ...] = (
    (0, 0.0, "chandelier_15", 1.6, 3.8, 26, -1),
    (3, 0.75, "be_ratchet", 1.5, 3.4, 22, -1),
    (5, 0.75, "ind_exit", 1.5, 3.2, 20, 0),
    (3, 0.0, "tp_time", 1.5, 3.2, 18, 0),
)


def _ism():
    """Lazy accessor for `index_specialist_miner` to prevent circular imports."""
    from ta_edge_sop.four_frontiers import index_specialist_miner as ism

    return ism


def _validate_wave5_family(family: str) -> str:
    fam = str(family).strip().upper()
    if fam not in WAVE5_SPECIALIST_FAMILIES:
        raise ValueError(
            f"Unsupported Wave 5 family {family!r}; expected {WAVE5_SPECIALIST_FAMILIES}"
        )
    return fam


# ==============================================================================
# 2. Strictly Causal Quantitative Primitives
# ==============================================================================
def tr_series(h: np.ndarray, l: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Computes strictly causal True Range series without future lookahead."""
    h_arr = np.asarray(h, dtype=np.float64)
    l_arr = np.asarray(l, dtype=np.float64)
    c_arr = np.asarray(c, dtype=np.float64)
    n = len(c_arr)
    if n == 0:
        return np.empty(0, dtype=np.float64)
    pc = np.empty(n, dtype=np.float64)
    pc[0] = c_arr[0]
    pc[1:] = c_arr[:-1]
    return np.maximum(h_arr - l_arr, np.maximum(np.abs(h_arr - pc), np.abs(l_arr - pc)))


def causal_log_return(c: np.ndarray, k: int) -> np.ndarray:
    """Computes causal K-bar log return `ln(c[i] / c[i - k])` (`NaN` for `i < k`)."""
    arr = np.asarray(c, dtype=np.float64)
    n = len(arr)
    k_int = int(k)
    out = np.full(n, np.nan, dtype=np.float64)
    if n == 0 or k_int < 1 or n <= k_int:
        return out
    c_cur = arr[k_int:]
    c_lag = arr[:-k_int]
    valid = np.isfinite(c_cur) & np.isfinite(c_lag) & (c_cur > 0.0) & (c_lag > 0.0)
    res = np.full(len(c_cur), np.nan, dtype=np.float64)
    res[valid] = np.log(c_cur[valid] / c_lag[valid])
    out[k_int:] = res
    return out


@njit(cache=True)
def _causal_rolling_pct_rank_kernel(x: np.ndarray, window: int) -> np.ndarray:
    """
    Computes empirical percentile rank in `[0.0, 1.0]` of `x[i]` against the
    strictly past completed `window` values `x[i - window : i]` (`NaN` until
    all `window` strictly prior values and `x[i]` are finite).
    """
    n = len(x)
    out = np.full(n, np.nan, dtype=np.float64)
    if n == 0 or window < 2 or n <= window:
        return out

    for i in range(window, n):
        cur = x[i]
        if not np.isfinite(cur):
            continue
        less = 0
        eq = 0
        cnt = 0
        for j in range(i - window, i):
            v = x[j]
            if np.isfinite(v):
                cnt += 1
                if v < cur:
                    less += 1
                elif v == cur:
                    eq += 1
        if cnt == window:
            out[i] = (float(less) + 0.5 * float(eq)) / float(cnt)
    return out


def causal_rolling_pct_rank(x: np.ndarray, window: int) -> np.ndarray:
    """
    Strictly causal non-parametric rolling percentile rank of `x[i]` relative to
    past `window` observations `[i - window .. i - 1]` (prefix-invariant).
    """
    w_int = int(window)
    if w_int < 2:
        raise ValueError(f"window must be >= 2, got {window}")
    arr = np.ascontiguousarray(x, dtype=np.float64)
    if len(arr) == 0:
        return np.empty(0, dtype=np.float64)
    return _causal_rolling_pct_rank_kernel(arr, w_int)


def _resolve_cm_and_dow(
    ctx: Dict[str, Any], n: int
) -> Tuple[Optional[np.ndarray], np.ndarray]:
    """Resolves causal close-timestamp array `cm` and close day-of-week `c_dow`."""
    cm: Optional[np.ndarray] = None
    for key in ("cm", "close_time_ms"):
        val = ctx.get(key)
        if val is not None and len(val) == n:
            cm = np.asarray(val, dtype=np.int64)
            break

    bars = ctx.get("bars")
    if cm is None and bars is not None and len(bars) == n:
        if "close_time_ms" in bars:
            cm = bars["close_time_ms"].to_numpy(np.int64)
        elif isinstance(bars.index, pd.DatetimeIndex):
            idx = bars.index.tz_convert("UTC") if bars.index.tz is not None else bars.index
            cm = idx.as_unit("ms").asi8.astype(np.int64)

    c_dow: Optional[np.ndarray] = None
    if ctx.get("c_dow") is not None and len(ctx["c_dow"]) == n:
        c_dow = np.asarray(ctx["c_dow"], dtype=np.int8)
    elif bars is not None and len(bars) == n and isinstance(bars.index, pd.DatetimeIndex):
        idx = bars.index.tz_convert("UTC") if bars.index.tz is not None else bars.index
        c_dow = idx.dayofweek.to_numpy(np.int8)
    elif cm is not None and n > 0:
        c_dow = pd.to_datetime(cm, unit="ms", utc=True).dayofweek.to_numpy(np.int8)
    else:
        c_dow = np.zeros(n, dtype=np.int8)
    return cm, c_dow


def _build_safe_ctx(ctx: Dict[str, Any]) -> Dict[str, Any]:
    """Populates optional HTF/session/spread/bars fields on a shallow copy of `ctx`."""
    bars = ctx.get("bars")
    o = np.asarray(ctx["o"] if "o" in ctx else bars["open"], dtype=np.float64)
    h = np.asarray(ctx["h"] if "h" in ctx else bars["high"], dtype=np.float64)
    l = np.asarray(ctx["l"] if "l" in ctx else bars["low"], dtype=np.float64)
    c = np.asarray(ctx["c"] if "c" in ctx else bars["close"], dtype=np.float64)
    n = len(c)
    tf_min = int(ctx.get("tf", 180))
    sym = str(ctx.get("symbol", "SPXUSD")).strip().upper()

    out = dict(ctx)
    out["symbol"] = sym
    out["n"] = int(ctx.get("n", n))
    out["tf"] = tf_min
    out["o"] = o
    out["h"] = h
    out["l"] = l
    out["c"] = c
    if "ps" not in out:
        out["ps"] = float(_ism().get_index_asset_spec(sym)["pip_size"])

    cm, c_dow = _resolve_cm_and_dow(ctx, n)
    if cm is not None and "cm" not in out:
        out["cm"] = cm
    if "c_dow" not in out:
        out["c_dow"] = c_dow

    if "sp" not in out or out["sp"] is None:
        if bars is not None and "spread_pips" in bars.columns and len(bars) == n:
            out["sp"] = np.maximum(bars["spread_pips"].to_numpy(np.float64), 0.1)
        else:
            out["sp"] = np.ones(n, dtype=np.float64)

    if "vol" in out and out["vol"] is not None and len(out["vol"]) == n:
        vol = np.asarray(out["vol"], dtype=np.float64)
    elif bars is not None and "vol" in bars.columns and len(bars) == n:
        vol = bars["vol"].to_numpy(np.float64)
    else:
        vol = np.ones(n, dtype=np.float64)
    out["vol"] = vol

    if bars is None or len(bars) != n:
        if n > 0:
            if cm is not None:
                bar_cm = cm
            else:
                step_ms = int(max(1, tf_min)) * 60_000
                bar_cm = 1_735_689_600_000 + (np.arange(n, dtype=np.int64) + 1) * step_ms
                out["cm"] = bar_cm
            idx = pd.to_datetime(bar_cm, unit="ms", utc=True).tz_localize(None).as_unit("ms")
            out["bars"] = pd.DataFrame(
                {
                    "open": o,
                    "high": h,
                    "low": l,
                    "close": c,
                    "spread_pips": out["sp"],
                    "close_time_ms": bar_cm,
                    "vol": vol,
                },
                index=idx,
            )
            bars = out["bars"]

    if "o_hr" not in out or out["o_hr"] is None:
        if bars is not None and len(bars) == n and isinstance(bars.index, pd.DatetimeIndex):
            out["o_hr"] = get_session_hours(bars, tf_min).astype(np.int8)
        elif cm is not None and n > 0:
            open_dt = pd.to_datetime(cm - tf_min * 60_000, unit="ms", utc=True)
            out["o_hr"] = open_dt.hour.to_numpy(np.int8)
        else:
            out["o_hr"] = np.zeros(n, dtype=np.int8)

    if "c_hr" not in out or out["c_hr"] is None:
        if bars is not None and len(bars) == n and isinstance(bars.index, pd.DatetimeIndex):
            out["c_hr"] = bars.index.hour.to_numpy(np.int8)
        elif cm is not None and n > 0:
            out["c_hr"] = pd.to_datetime(cm, unit="ms", utc=True).hour.to_numpy(np.int8)
        else:
            out["c_hr"] = np.zeros(n, dtype=np.int8)

    if "week_end" not in out:
        out["week_end"] = np.zeros(n, dtype=np.uint8)
    if "fri_close" not in out:
        out["fri_close"] = np.zeros(n, dtype=np.uint8)
    if "atr_rel" not in out:
        out["atr_rel"] = np.ones(n, dtype=np.float64)
    if "er20" not in out:
        out["er20"] = er(c, 20) if n > 0 else np.empty(0, dtype=np.float64)
    for k in (
        "h4_bull",
        "h4_bear",
        "h4_not_strong_bear",
        "h4_not_strong_bull",
        "d1_bull",
        "d1_bear",
        "d1_not_runaway_bear",
        "d1_not_runaway_bull",
    ):
        if k not in out:
            out[k] = np.ones(n, dtype=bool)
    if "h4_adx14" not in out:
        out["h4_adx14"] = np.full(n, 20.0, dtype=np.float64)
    return out


# ==============================================================================
# 3. Bounded Asymmetric Parameter Grids (`IX_21..IX_25`, 192 Configs / Family)
# ==============================================================================
def _normalize_dir_modes(dir_modes: Optional[Sequence[str]]) -> Tuple[str, ...]:
    if not dir_modes:
        return _VALID_DIR_MODES
    cleaned: List[str] = []
    for d in dir_modes:
        dm = str(d).strip().lower()
        if dm not in _VALID_DIR_MODES:
            raise ValueError(f"Invalid dir_mode={d!r}; expected subset of {_VALID_DIR_MODES}")
        if dm not in cleaned:
            cleaned.append(dm)
    return tuple(cleaned)


def _expand_wave5_grid(
    risk_exits: Tuple[Tuple[int, float, str, float, float, int, int], ...],
    ix_sessions: Tuple[str, ...],
    dir_opts: Tuple[str, ...],
    atr_max: float = 1.95,
    **axes: Any,
) -> List[Dict[str, Any]]:
    """Crosses entry axes with `ix_sess`, `dir_mode`, and paired risk/exit bundles."""
    grid: List[Dict[str, Any]] = []
    for row in cartesian_grid(**axes):
        for ix_sess in ix_sessions:
            for dm in dir_opts:
                for loss_cd, adv_cut, ex_m, sl_m, tp_m, mh, rf in risk_exits:
                    grid.append({
                        **row,
                        "ix_sess": str(ix_sess),
                        "dir_mode": str(dm),
                        "loss_cd": int(loss_cd),
                        "adv_cut": float(adv_cut),
                        "exit_mode": str(ex_m),
                        "sl_m": float(sl_m),
                        "tp_m": float(tp_m),
                        "max_hold": int(mh),
                        "atr_max": float(atr_max),
                        "roll_flat": int(rf),
                    })
    return grid


def build_wave5_family_grid(
    family: str,
    symbol: str = "SPXUSD",
    dir_modes: Optional[Sequence[str]] = None,
) -> List[Dict[str, Any]]:
    """
    Builds bounded (`192` configs/family) asymmetric HTF parameter grids for
    `IX_21..IX_25` covering `dir_mode`, `ix_sess`, `loss_cd in (0, 3, 5)`,
    `adv_cut in (0.0, 0.75)`, `exit_mode`, `sl_m`, `tp_m`, `max_hold`, and `roll_flat`.
    """
    _ism().validate_index_symbol(symbol)
    fam = _validate_wave5_family(family)
    dm_opts = _normalize_dir_modes(dir_modes)

    if fam == "IX_21":
        # 2 * 2 * 2 * 2 * 3 * 4 = 192 configs
        return _expand_wave5_grid(
            _W5_MR_RISK_EXITS,
            ix_sessions=("cash_full", "all"),
            dir_opts=dm_opts,
            atr_max=1.95,
            ret_k=_IX21_RET_HORIZONS,
            pct_w=_IX21_PCT_WINDOWS,
            q_th=(0.07, 0.13),
        )

    if fam == "IX_22":
        # 2 * 2 * 2 * 2 * 3 * 4 = 192 configs
        return _expand_wave5_grid(
            _W5_TREND_RISK_EXITS,
            ix_sessions=("cash_full", "all"),
            dir_opts=dm_opts,
            atr_max=1.95,
            er_p=_IX22_ER_PERIODS,
            er_hi=(0.30, 0.38),
            er_lo=(0.18,),
            don_p=(16,),
            z_th=(1.10,),
            anchor=("ema21", "vwap20"),
        )

    if fam == "IX_23":
        # 2 * 2 * 2 * 2 * 3 * 4 = 192 configs
        return _expand_wave5_grid(
            _W5_MR_RISK_EXITS,
            ix_sessions=("cash_full", "all"),
            dir_opts=dm_opts,
            atr_max=1.95,
            don_p=_IX23_DON_PERIODS,
            osc_th=(1.05, 1.50),
            rsi_p=_IX23_RSI_PERIODS,
            rsi_th=(38.0,),
        )

    if fam == "IX_24":
        # 2 * 2 * 2 * 2 * 3 * 4 = 192 configs (higher atr_max for capitulation dips)
        return _expand_wave5_grid(
            _W5_TREND_RISK_EXITS,
            ix_sessions=("cash_full", "all"),
            dir_opts=dm_opts,
            atr_max=2.35,
            sv_w=_IX24_SV_WINDOWS,
            skew_th=(0.18, 0.32),
            mode=("capitulation_dip", "skew_trend"),
        )

    # IX_25: 2 * 2 * 2 * 2 * 3 * 4 = 192 configs (strictly gated to exchange cash hours)
    return _expand_wave5_grid(
        _W5_TREND_RISK_EXITS,
        ix_sessions=("cash_open", "cash_full"),
        dir_opts=dm_opts,
        atr_max=1.95,
        mode=("bar_break", "don4_break"),
        exp_k=(1.10, 1.45),
        htf_flt=("guard", "strict"),
    )


# ==============================================================================
# 4. Strictly Causal Indicator Precomputation (`IX_21..IX_25`)
# ==============================================================================
def precompute_wave5_indicators(family: str, ctx: Dict[str, Any]) -> Dict[str, Any]:
    """
    Precomputes strictly causal indicators for `IX_21..IX_25`. Every array is
    prefix-invariant (`ind_cut[k] == ind_full[k][:n_cut]`, `equal_nan=True`).
    """
    fam = _validate_wave5_family(family)
    ism = _ism()
    sym = ism.validate_index_symbol(str(ctx.get("symbol", "SPXUSD")))

    c_raw = ctx.get("c")
    bars_raw = ctx.get("bars")
    if "n" in ctx:
        n_raw = int(ctx["n"])
    elif c_raw is not None:
        n_raw = len(c_raw)
    elif bars_raw is not None:
        n_raw = len(bars_raw)
    else:
        n_raw = 0

    if n_raw == 0:
        empty_f = np.empty(0, dtype=np.float64)
        empty_b = np.zeros(0, dtype=bool)
        empty_i8 = np.empty(0, dtype=np.int8)
        empty_u8 = np.empty(0, dtype=np.uint8)
        ps_val = float(ctx["ps"]) if "ps" in ctx else float(ism.get_index_asset_spec(sym)["pip_size"])
        return {
            "symbol": sym,
            "family": fam,
            "n": 0,
            "tf": int(ctx.get("tf", 180)),
            "ps": ps_val,
            "o": empty_f, "h": empty_f, "l": empty_f, "c": empty_f,
            "bo": empty_f, "bh": empty_f, "bl": empty_f, "bc": empty_f,
            "ao": empty_f, "ah": empty_f, "al": empty_f, "ac": empty_f,
            "sp": empty_f, "atr14": empty_f, "atr14_pips": empty_f,
            "o_hr": empty_i8, "c_hr": empty_i8, "c_dow": empty_i8,
            "fri_close": empty_u8, "week_end": empty_u8,
            "atr_rel": empty_f, "er20": empty_f, "ibs": empty_f, "body_ratio": empty_f,
            "prev_c": empty_f, "prev_h": empty_f, "prev_l": empty_f,
            "h4_adx14": empty_f,
            "h4_bull": empty_b, "h4_bear": empty_b,
            "h4_not_strong_bear": empty_b, "h4_not_strong_bull": empty_b,
            "d1_bull": empty_b, "d1_bear": empty_b,
            "d1_not_runaway_bear": empty_b, "d1_not_runaway_bull": empty_b,
        }

    safe_ctx = _build_safe_ctx(ctx)
    n = int(safe_ctx["n"])

    ind = precompute_family_indicators("TA_03", safe_ctx)
    h, l, c = ind["h"], ind["l"], ind["c"]
    ind["family"] = fam
    ind["c_dow"] = np.asarray(safe_ctx["c_dow"], dtype=np.int8)
    if "cm" in safe_ctx:
        ind["cm"] = safe_ctx["cm"]
    for k in ("d1_bull", "d1_bear", "d1_not_runaway_bear", "d1_not_runaway_bull"):
        ind[k] = np.asarray(safe_ctx[k], dtype=bool)

    anchor = ism.INDEX_SESSION_ANCHORS[sym]
    lvl = ism.compute_anchored_session_levels(
        safe_ctx,
        open_hr=int(anchor["open_hr"]),
        close_hr=int(anchor["close_hr"]),
        lunch_hr=anchor.get("lunch_hr"),
    )
    ind.update(lvl)

    if fam == "IX_21":
        ind["ix21_e20"] = ema(c, 20)
        for rk in _IX21_RET_HORIZONS:
            ret_k = causal_log_return(c, rk)
            ind[f"ix21_ret_{rk}"] = ret_k
            for pw in _IX21_PCT_WINDOWS:
                prank = causal_rolling_pct_rank(ret_k, pw)
                ind[f"ix21_pct_{rk}_{pw}"] = prank
                ind[f"ix21_ppct_{rk}_{pw}"] = shift_past(prank, 1)

    elif fam == "IX_22":
        e16 = ema(c, 16)
        e21 = ema(c, 21)
        vol = np.asarray(safe_ctx["vol"], dtype=np.float64)
        v_safe = np.where(np.isfinite(vol) & (vol > 1.0), vol, 1.0)
        tp = (h + l + c) / 3.0
        vwap20 = sma(tp * v_safe, 20) / np.maximum(sma(v_safe, 20), 1e-12)
        ind["ix22_e16"] = e16
        ind["ix22_e21"] = e21
        ind["ix22_vwap20"] = vwap20
        atr_safe = np.maximum(ind["atr14"], 1e-12)
        z_e21 = (c - e21) / atr_safe
        z_vw20 = (c - vwap20) / atr_safe
        z_cvw = (c - ind["cash_vwap"]) / atr_safe
        ind["ix22_z_e21"] = z_e21
        ind["ix22_pz_e21"] = shift_past(z_e21, 1)
        ind["ix22_z_vw20"] = z_vw20
        ind["ix22_pz_vw20"] = shift_past(z_vw20, 1)
        ind["ix22_z_vw"] = z_cvw
        ind["ix22_pz_vw"] = shift_past(z_cvw, 1)
        dh16, dl16 = donchian_prev(h, l, 16)
        ind["ix22_dh_16"] = dh16
        ind["ix22_dl_16"] = dl16
        for ep in _IX22_ER_PERIODS:
            # Mask warmup bars where er(c, ep) fills 0.0 before ep bars exist
            er_raw = er(c, ep)
            valid_er = np.isfinite(shift_past(c, ep))
            ind[f"ix22_er_{ep}"] = np.where(valid_er, er_raw, np.nan)

    elif fam == "IX_23":
        atr_safe = np.maximum(ind["atr14"], 1e-12)
        for dp in _IX23_DON_PERIODS:
            dh, dl = donchian_prev(h, l, dp)
            mid = 0.5 * (dh + dl)
            osc = (c - mid) / atr_safe
            ind[f"ix23_mid_{dp}"] = mid
            ind[f"ix23_osc_{dp}"] = osc
            ind[f"ix23_posc_{dp}"] = shift_past(osc, 1)
        for rp in _IX23_RSI_PERIODS:
            wrsi = ism.causal_wilder_rsi(c, rp)
            ind[f"ix23_wrsi_{rp}"] = wrsi
            ind[f"ix23_pwrsi_{rp}"] = shift_past(wrsi, 1)

    elif fam == "IX_24":
        ind["ix24_e20"] = ema(c, 20)
        ind["ix24_e50"] = ema(c, 50)
        dh12, dl12 = donchian_prev(h, l, 12)
        ind["ix24_dh_12"] = dh12
        ind["ix24_dl_12"] = dl12
        r3 = ism.causal_wilder_rsi(c, 3)
        ind["ix24_wrsi_3"] = r3
        ind["ix24_pwrsi_3"] = shift_past(r3, 1)
        for sw in _IX24_SV_WINDOWS:
            _, _, asym = semivariance_ratio(c, sw)
            ind[f"ix24_asym_{sw}"] = asym
            ind[f"ix24_pasym_{sw}"] = shift_past(asym, 1)

    elif fam == "IX_25":
        tr = tr_series(h, l, c)
        ptr1 = shift_past(tr, 1)
        prior6_min = shift_past(rolling_min(tr, 6), 2)
        nr7_setup = (
            np.isfinite(ptr1)
            & np.isfinite(prior6_min)
            & (ptr1 > 0.0)
            & (ptr1 <= prior6_min)
        )
        dh4, dl4 = donchian_prev(h, l, 4)
        ind["ix25_tr"] = tr
        ind["ix25_ptr1"] = ptr1
        ind["ix25_prior6_min"] = prior6_min
        ind["ix25_nr7_setup"] = nr7_setup
        ind["ix25_dh_4"] = dh4
        ind["ix25_dl_4"] = dl4
        ind["ix25_e16"] = ema(c, 16)

    return ind


# ==============================================================================
# 5. Strictly Causal Signal Generators (`IX_21..IX_25`)
# ==============================================================================
def _signals_ix21(
    ind: Dict[str, Any], params: Dict[str, Any], base: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    ism = _ism()
    o, c, ibs = ind["o"], ind["c"], ind["ibs"]
    e20, h4_adx = ind["ix21_e20"], ind["h4_adx14"]
    sym = str(ind.get("symbol", "SPXUSD")).upper()
    tf_min = int(ind["tf"])
    sess_key = str(params.get("ix_sess", params.get("sess", "cash_full")))
    sess_ok = ism.index_session_mask(ind["o_hr"], sym, sess_key, tf_min)

    rk = int(params.get("ret_k", 3))
    pw = int(params.get("pct_w", 30))
    q_th = float(params.get("q_th", 0.08))

    pk_key = f"ix21_pct_{rk}_{pw}"
    ppk_key = f"ix21_ppct_{rk}_{pw}"
    if pk_key in ind and ppk_key in ind:
        rank = ind[pk_key]
        prank = ind[ppk_key]
    else:
        rank = causal_rolling_pct_rank(causal_log_return(c, rk), pw)
        prank = shift_past(rank, 1)

    vol_gate = np.isfinite(ind["atr_rel"]) & (ind["atr_rel"] <= 1.75) & np.isfinite(h4_adx) & (h4_adx <= 38.0)
    rank_ok = np.isfinite(rank) & np.isfinite(prank) & np.isfinite(e20)

    ext_l = (rank <= q_th) | (prank <= q_th)
    ext_s = (rank >= (1.0 - q_th)) | (prank >= (1.0 - q_th))

    sig_l = (
        base
        & sess_ok
        & vol_gate
        & rank_ok
        & ext_l
        & (c < e20)
        & (c > o)
        & (ibs >= 0.52)
        & ind["h4_not_strong_bear"]
        & ind["d1_not_runaway_bear"]
    )
    sig_s = (
        base
        & sess_ok
        & vol_gate
        & rank_ok
        & ext_s
        & (c > e20)
        & (c < o)
        & (ibs <= 0.48)
        & ind["h4_not_strong_bull"]
        & ind["d1_not_runaway_bull"]
    )

    el = (
        (np.isfinite(e20) & (c >= e20))
        | (np.isfinite(rank) & (rank >= 0.65))
    ).astype(np.uint8)
    exs = (
        (np.isfinite(e20) & (c <= e20))
        | (np.isfinite(rank) & (rank <= 0.35))
    ).astype(np.uint8)
    return sig_l, sig_s, el, exs


def _signals_ix22(
    ind: Dict[str, Any], params: Dict[str, Any], base: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    ism = _ism()
    o, h, l, c, ibs, pc = ind["o"], ind["h"], ind["l"], ind["c"], ind["ibs"], ind["prev_c"]
    br = ind["body_ratio"]
    e16, e21 = ind["ix22_e16"], ind["ix22_e21"]
    sym = str(ind.get("symbol", "SPXUSD")).upper()
    tf_min = int(ind["tf"])
    sess_key = str(params.get("ix_sess", params.get("sess", "cash_full")))
    sess_ok = ism.index_session_mask(ind["o_hr"], sym, sess_key, tf_min)

    ep = int(params.get("er_p", 14))
    er_hi = float(params.get("er_hi", 0.30))
    er_lo = float(params.get("er_lo", 0.18))
    dp = int(params.get("don_p", 16))
    z_th = float(params.get("z_th", 1.10))
    anchor = str(params.get("anchor", "ema21"))

    er_key = f"ix22_er_{ep}"
    if er_key in ind:
        er_val = ind[er_key]
    else:
        er_val = np.where(np.isfinite(shift_past(c, ep)), er(c, ep), np.nan)

    if f"ix22_dh_{dp}" in ind and f"ix22_dl_{dp}" in ind:
        dh, dl = ind[f"ix22_dh_{dp}"], ind[f"ix22_dl_{dp}"]
    else:
        dh, dl = donchian_prev(h, l, dp)

    if anchor == "cash_vwap":
        anchor_px, z, pz = ind["cash_vwap"], ind["ix22_z_vw"], ind["ix22_pz_vw"]
    elif anchor == "vwap20":
        anchor_px, z, pz = ind["ix22_vwap20"], ind["ix22_z_vw20"], ind["ix22_pz_vw20"]
    else:
        anchor_px, z, pz = e21, ind["ix22_z_e21"], ind["ix22_pz_e21"]

    hi_reg = np.isfinite(er_val) & (er_val >= er_hi)
    lo_reg = np.isfinite(er_val) & (er_val <= er_lo)

    trend_l = (
        hi_reg
        & np.isfinite(dh)
        & np.isfinite(pc)
        & (pc <= dh)
        & (c > dh)
        & (c > o)
        & (ibs >= 0.54)
        & (br >= 0.35)
        & ind["h4_not_strong_bear"]
    )
    trend_s = (
        hi_reg
        & np.isfinite(dl)
        & np.isfinite(pc)
        & (pc >= dl)
        & (c < dl)
        & (c < o)
        & (ibs <= 0.46)
        & (br >= 0.35)
        & ind["h4_not_strong_bull"]
    )

    mr_l = (
        lo_reg
        & np.isfinite(anchor_px)
        & np.isfinite(z)
        & np.isfinite(pz)
        & (pz <= -z_th)
        & (z > pz)
        & (c < anchor_px)
        & (c > o)
        & (ibs >= 0.52)
        & ind["h4_not_strong_bear"]
        & ind["d1_not_runaway_bear"]
    )
    mr_s = (
        lo_reg
        & np.isfinite(anchor_px)
        & np.isfinite(z)
        & np.isfinite(pz)
        & (pz >= z_th)
        & (z < pz)
        & (c > anchor_px)
        & (c < o)
        & (ibs <= 0.48)
        & ind["h4_not_strong_bull"]
        & ind["d1_not_runaway_bull"]
    )

    sig_l = base & sess_ok & (trend_l | mr_l)
    sig_s = base & sess_ok & (trend_s | mr_s)

    trend_el = np.isfinite(e16) & (c < e16)
    trend_exs = np.isfinite(e16) & (c > e16)
    mr_el = np.isfinite(anchor_px) & (c >= anchor_px)
    mr_exs = np.isfinite(anchor_px) & (c <= anchor_px)

    el = np.where(hi_reg, trend_el, mr_el).astype(np.uint8)
    exs = np.where(hi_reg, trend_exs, mr_exs).astype(np.uint8)
    return sig_l, sig_s, el, exs


def _signals_ix23(
    ind: Dict[str, Any], params: Dict[str, Any], base: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    ism = _ism()
    o, h, l, c, ibs = ind["o"], ind["h"], ind["l"], ind["c"], ind["ibs"]
    atr_safe = np.maximum(ind["atr14"], 1e-12)
    sym = str(ind.get("symbol", "SPXUSD")).upper()
    tf_min = int(ind["tf"])
    sess_key = str(params.get("ix_sess", params.get("sess", "cash_full")))
    sess_ok = ism.index_session_mask(ind["o_hr"], sym, sess_key, tf_min)

    dp = int(params.get("don_p", 14))
    osc_th = float(params.get("osc_th", 1.15))
    rp = int(params.get("rsi_p", 3))
    rsi_th = float(params.get("rsi_th", 38.0))

    if f"ix23_osc_{dp}" in ind and f"ix23_posc_{dp}" in ind:
        osc = ind[f"ix23_osc_{dp}"]
        posc = ind[f"ix23_posc_{dp}"]
    else:
        dh, dl = donchian_prev(h, l, dp)
        osc = (c - 0.5 * (dh + dl)) / atr_safe
        posc = shift_past(osc, 1)

    if f"ix23_wrsi_{rp}" in ind and f"ix23_pwrsi_{rp}" in ind:
        wrsi = ind[f"ix23_wrsi_{rp}"]
        pwrsi = ind[f"ix23_pwrsi_{rp}"]
    else:
        wrsi = ism.causal_wilder_rsi(c, rp)
        pwrsi = shift_past(wrsi, 1)

    ok_vals = np.isfinite(osc) & np.isfinite(posc) & np.isfinite(wrsi) & np.isfinite(pwrsi)

    sig_l = (
        base
        & sess_ok
        & ok_vals
        & (posc <= -osc_th)
        & (osc > posc)
        & (pwrsi <= rsi_th)
        & (wrsi > pwrsi)
        & (c > o)
        & (ibs >= 0.52)
        & ind["h4_not_strong_bear"]
        & ind["d1_not_runaway_bear"]
    )
    sig_s = (
        base
        & sess_ok
        & ok_vals
        & (posc >= osc_th)
        & (osc < posc)
        & (pwrsi >= (100.0 - rsi_th))
        & (wrsi < pwrsi)
        & (c < o)
        & (ibs <= 0.48)
        & ind["h4_not_strong_bull"]
        & ind["d1_not_runaway_bull"]
    )

    el = ((np.isfinite(osc) & (osc >= 0.0)) | (np.isfinite(wrsi) & (wrsi >= 72.0))).astype(np.uint8)
    exs = ((np.isfinite(osc) & (osc <= 0.0)) | (np.isfinite(wrsi) & (wrsi <= 28.0))).astype(np.uint8)
    return sig_l, sig_s, el, exs


def _signals_ix24(
    ind: Dict[str, Any], params: Dict[str, Any], base: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    ism = _ism()
    o, l, h, c, ibs, pc = ind["o"], ind["l"], ind["h"], ind["c"], ind["ibs"], ind["prev_c"]
    atr14 = ind["atr14"]
    e20, e50 = ind["ix24_e20"], ind["ix24_e50"]
    dl12 = ind["ix24_dl_12"]
    r3, pr3 = ind["ix24_wrsi_3"], ind["ix24_pwrsi_3"]

    sym = str(ind.get("symbol", "SPXUSD")).upper()
    tf_min = int(ind["tf"])
    sess_key = str(params.get("ix_sess", params.get("sess", "cash_full")))
    sess_ok = ism.index_session_mask(ind["o_hr"], sym, sess_key, tf_min)

    sw = int(params.get("sv_w", 20))
    skew_th = float(params.get("skew_th", 0.20))
    mode = str(params.get("mode", "capitulation_dip"))

    if f"ix24_asym_{sw}" in ind and f"ix24_pasym_{sw}" in ind:
        asym = ind[f"ix24_asym_{sw}"]
        pasym = ind[f"ix24_pasym_{sw}"]
    else:
        _, _, asym = semivariance_ratio(c, sw)
        pasym = shift_past(asym, 1)

    sv_ok = np.isfinite(asym) & np.isfinite(pasym) & np.isfinite(e20) & np.isfinite(r3) & np.isfinite(pr3)

    if mode == "skew_trend":
        sig_l = (
            base
            & sess_ok
            & sv_ok
            & np.isfinite(e50)
            & ind["h4_bull"]
            & (pasym >= 0.5 * skew_th)
            & (c > e50)
            & (l <= e20 + 0.25 * atr14)
            & (c > o)
            & (ibs >= 0.52)
        )
        brk_s = (
            (asym >= skew_th)
            & ind["h4_bear"]
            & ind["d1_bear"]
            & np.isfinite(dl12)
            & np.isfinite(pc)
            & (pc >= dl12)
            & (c < dl12)
            & (c < o)
            & (ibs <= 0.45)
        )
        euph_s = (
            (pasym <= -skew_th)
            & (asym > pasym)
            & (pr3 >= 65.0)
            & (r3 < pr3)
            & (c > e20)
            & (c < o)
            & (ibs <= 0.46)
            & ind["h4_not_strong_bull"]
            & ind["d1_not_runaway_bull"]
        )
        sig_s = base & sess_ok & sv_ok & (brk_s | euph_s)
    else:
        # capitulation_dip: leverage-effect downside skew exhaustion long dips & bear breakdown shorts
        dip_turn_l = (asym < pasym) | ((pr3 <= 40.0) & (r3 > pr3))
        sig_l = (
            base
            & sess_ok
            & sv_ok
            & (pasym >= skew_th)
            & dip_turn_l
            & (c < e20)
            & (c > o)
            & (ibs >= 0.54)
            & ind["h4_not_strong_bear"]
            & ind["d1_not_runaway_bear"]
        )
        sig_s = (
            base
            & sess_ok
            & sv_ok
            & (asym >= skew_th)
            & ind["h4_bear"]
            & ind["d1_bear"]
            & np.isfinite(dl12)
            & np.isfinite(pc)
            & (pc >= dl12)
            & (c < dl12)
            & (c < o)
            & (ibs <= 0.45)
        )

    el = (np.isfinite(e20) & (c >= e20)).astype(np.uint8)
    exs = (np.isfinite(e20) & (c > e20)).astype(np.uint8)
    return sig_l, sig_s, el, exs


def _signals_ix25(
    ind: Dict[str, Any], params: Dict[str, Any], base: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    ism = _ism()
    o, c, ibs = ind["o"], ind["c"], ind["ibs"]
    ph, pl, pc = ind["prev_h"], ind["prev_l"], ind["prev_c"]
    br = ind["body_ratio"]
    tr, ptr1 = ind["ix25_tr"], ind["ix25_ptr1"]
    nr7_setup = ind["ix25_nr7_setup"]
    dh4, dl4 = ind["ix25_dh_4"], ind["ix25_dl_4"]
    e16 = ind["ix25_e16"]

    sym = str(ind.get("symbol", "SPXUSD")).upper()
    tf_min = int(ind["tf"])
    sess_key = str(params.get("ix_sess", params.get("sess", "cash_full")))
    sess_ok = ism.index_session_mask(ind["o_hr"], sym, sess_key, tf_min)

    exp_k = float(params.get("exp_k", 1.15))
    exp_ok = np.isfinite(tr) & np.isfinite(ptr1) & (ptr1 > 0.0) & (tr >= exp_k * ptr1)

    if str(params.get("htf_flt", "guard")) == "strict":
        htf_l = ind["h4_bull"] & ind["d1_bull"]
        htf_s = ind["h4_bear"] & ind["d1_bear"]
    else:
        htf_l = ind["h4_not_strong_bear"] & ind["d1_not_runaway_bear"]
        htf_s = ind["h4_not_strong_bull"] & ind["d1_not_runaway_bull"]

    if str(params.get("mode", "bar_break")) == "don4_break":
        brk_l = np.isfinite(dh4) & np.isfinite(pc) & (pc <= dh4) & (c > dh4)
        brk_s = np.isfinite(dl4) & np.isfinite(pc) & (pc >= dl4) & (c < dl4)
    else:
        brk_l = np.isfinite(ph) & (c > ph)
        brk_s = np.isfinite(pl) & (c < pl)

    sig_l = (
        base
        & sess_ok
        & nr7_setup
        & exp_ok
        & brk_l
        & (c > o)
        & (ibs >= 0.55)
        & (br >= 0.35)
        & htf_l
    )
    sig_s = (
        base
        & sess_ok
        & nr7_setup
        & exp_ok
        & brk_s
        & (c < o)
        & (ibs <= 0.45)
        & (br >= 0.35)
        & htf_s
    )

    el = (np.isfinite(e16) & (c < e16)).astype(np.uint8)
    exs = (np.isfinite(e16) & (c > e16)).astype(np.uint8)
    return sig_l, sig_s, el, exs


_WAVE5_SIGNAL_MAP: Dict[
    str,
    Callable[
        [Dict[str, Any], Dict[str, Any], np.ndarray],
        Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    ],
] = {
    "IX_21": _signals_ix21,
    "IX_22": _signals_ix22,
    "IX_23": _signals_ix23,
    "IX_24": _signals_ix24,
    "IX_25": _signals_ix25,
}


def compute_wave5_raw_entries(
    family: str,
    ind: Dict[str, Any],
    params: Dict[str, Any],
    max_sp: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """
    Computes strictly causal raw entry signals `(es, el, ex_s, cnt)` for `IX_21..IX_25`,
    returning `es` (`int8` in `{-1, 0, 1}`), `el`/`ex_s` (`uint8` in `{0, 1}`),
    and non-zero entry count.
    """
    fam = _validate_wave5_family(family)
    ism = _ism()
    sym = ism.validate_index_symbol(str(ind.get("symbol", "SPXUSD")))
    spec = ism.get_index_asset_spec(sym)
    max_sl_p = float(spec["max_sl_pips"])
    n = int(ind.get("n", len(ind.get("c", []))))

    if n <= 0:
        return (
            np.empty(0, dtype=np.int8),
            np.empty(0, dtype=np.uint8),
            np.empty(0, dtype=np.uint8),
            0,
        )

    dir_mode = str(params.get("dir_mode", "both")).strip().lower()
    if dir_mode not in _VALID_DIR_MODES:
        raise ValueError(f"Invalid dir_mode={dir_mode!r}; expected {_VALID_DIR_MODES}")

    sp = ind["sp"]
    atr14_p = ind["atr14_pips"]
    default_amax = 2.35 if fam == "IX_24" else 1.95
    amax = float(params.get("atr_max", default_amax))
    sl_m_f = float(params.get("sl_m", 1.5))
    base_ok = (
        np.isfinite(atr14_p)
        & (ind["atr_rel"] <= amax)
        & (atr14_p * sl_m_f <= max_sl_p * 1.85)
        & (sp <= float(max_sp))
    )

    sig_l, sig_s, el, ex_s = dispatch_family_signals(
        fam, ind, params, base_ok, _WAVE5_SIGNAL_MAP
    )
    sig_l, sig_s = ism._apply_dir_mode(sig_l, sig_s, dir_mode)

    es = np.zeros(n, dtype=np.int8)
    es[sig_l & ~sig_s] = 1
    es[sig_s & ~sig_l] = -1
    el_u = np.asarray(el, dtype=np.uint8)
    exs_u = np.asarray(ex_s, dtype=np.uint8)
    return es, el_u, exs_u, int(np.count_nonzero(es))


__all__ = [
    "WAVE5_SPECIALIST_FAMILIES",
    "WAVE5_FAMILY_NAMES",
    "tr_series",
    "causal_log_return",
    "causal_rolling_pct_rank",
    "build_wave5_family_grid",
    "precompute_wave5_indicators",
    "compute_wave5_raw_entries",
]
