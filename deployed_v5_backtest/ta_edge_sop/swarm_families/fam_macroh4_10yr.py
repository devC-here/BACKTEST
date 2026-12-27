#!/usr/bin/env python3
"""
All-Pair Strictly-Causal M120-M240 Macro & H4 Swing Families (`HX_01..HX_03`)
=============================================================================
Owned by `@p2-fam-macroh4` under `ta_edge_sop/swarm_families/`.

All three families target M120-M240 swings across all 14 active pairs with
`roll_flat = -1` and zero sub-spread clipping:
  - `HX_01` (`HTF_MACD_HIST_IMPULSE_PULLBACK`): MACD(12,26,9) histogram pullback
    hooks & signal-line crosses aligned with EMA(34) and causal H4/D1 regime.
  - `HX_02` (`SUPERTREND_FLIP_RETEST_SWING`): Causal Supertrend(10, mult) flip
    impulses & trend-line retests filtered by Kaufman ER(20) and H4 regime.
  - `HX_03` (`THREE_BAR_EXHAUSTION_REVERSAL_SWING`): 3-bar ATR-normalized thrust
    exhaustion reversals with IBS confirmation and EMA(14) mean-reversion exit.
"""
from __future__ import annotations

from typing import Any, Dict, List, Tuple
import numpy as np

from tick_engine.core.causal_bars import get_session_hours
from ta_edge_sop.ta_core import atr, ema, er, macd, supertrend

FAM_MACROH4_NAMES: Dict[str, str] = {
    "HX_01": "HTF_MACD_HIST_IMPULSE_PULLBACK",
    "HX_02": "SUPERTREND_FLIP_RETEST_SWING",
    "HX_03": "THREE_BAR_EXHAUSTION_REVERSAL_SWING",
}

_HX2_MULTS: Tuple[float, ...] = (2.0, 2.5, 3.0)


def _shift_past(x: np.ndarray, k: int = 1) -> np.ndarray:
    """Strictly causal lag shift (`out[i] = x[i - k]`, `NaN` for `i < k`)."""
    out = np.full(len(x), np.nan, dtype=np.float64)
    if k == 0:
        out[:] = x
    elif k > 0 and len(x) > k:
        out[k:] = x[:-k]
    return out


def _session_mask(o_hr: np.ndarray, sess: str) -> np.ndarray:
    """Returns bar-open-hour mask compatible with M120-M240 swings."""
    if sess == "lon_ny":
        return (o_hr >= 6) & (o_hr <= 16)
    return np.ones(len(o_hr), dtype=bool)


def _ensure_base_ind(ctx: Dict[str, Any], ind: Dict[str, Any]) -> None:
    """Populates missing base causal arrays onto `ind` from `ctx` safely."""
    bars = ctx.get("bars")
    if "o" not in ind:
        ind["o"] = np.asarray(ctx["o"] if "o" in ctx else bars["open"], dtype=np.float64)
    if "h" not in ind:
        ind["h"] = np.asarray(ctx["h"] if "h" in ctx else bars["high"], dtype=np.float64)
    if "l" not in ind:
        ind["l"] = np.asarray(ctx["l"] if "l" in ctx else bars["low"], dtype=np.float64)
    if "c" not in ind:
        ind["c"] = np.asarray(ctx["c"] if "c" in ctx else bars["close"], dtype=np.float64)

    o, h, l, c = ind["o"], ind["h"], ind["l"], ind["c"]
    n = len(c)
    tf_min = int(ind.get("tf", ctx.get("tf", 120)))
    ind.setdefault("n", int(ctx.get("n", n)))
    ind.setdefault("tf", tf_min)

    if n == 0:
        empty_f = np.empty(0, dtype=np.float64)
        empty_b = np.zeros(0, dtype=bool)
        empty_i = np.empty(0, dtype=np.int8)
        for key in ("atr14", "rng", "ibs", "er20"):
            ind.setdefault(key, empty_f)
        ind.setdefault("o_hr", empty_i)
        for reg_key in (
            "h4_bull", "h4_bear", "h4_not_strong_bear", "h4_not_strong_bull",
            "d1_bull", "d1_bear",
        ):
            ind.setdefault(reg_key, empty_b)
        return

    if "o_hr" not in ind:
        if "o_hr" in ctx:
            ind["o_hr"] = np.asarray(ctx["o_hr"], dtype=np.int8)
        elif bars is not None:
            ind["o_hr"] = get_session_hours(bars, tf_min).astype(np.int8)
        else:
            ind["o_hr"] = np.zeros(n, dtype=np.int8)

    if "atr14" not in ind:
        ind["atr14"] = atr(h, l, c, 14)
    if "rng" not in ind:
        ind["rng"] = np.maximum(h - l, 1e-12)
    if "ibs" not in ind:
        ind["ibs"] = (c - l) / ind["rng"]
    if "er20" not in ind:
        ind["er20"] = np.asarray(ctx["er20"], dtype=np.float64) if "er20" in ctx else er(c, 20)

    for reg_key in ("h4_bull", "h4_bear", "h4_not_strong_bear", "h4_not_strong_bull"):
        if reg_key not in ind:
            ind[reg_key] = np.asarray(ctx[reg_key], dtype=bool) if reg_key in ctx else np.ones(n, dtype=bool)

    if "d1_bull" not in ind:
        ind["d1_bull"] = np.asarray(ctx["d1_bull"], dtype=bool) if "d1_bull" in ctx else ind["h4_bull"]
    if "d1_bear" not in ind:
        ind["d1_bear"] = np.asarray(ctx["d1_bear"], dtype=bool) if "d1_bear" in ctx else ind["h4_bear"]


def _precompute_hx01(ctx: Dict[str, Any], ind: Dict[str, Any]) -> None:
    """Precomputes causal MACD(12,26,9) lags and EMA(34) for `HX_01`."""
    n = int(ind["n"])
    c = ind["c"]
    if n == 0:
        empty_f = np.empty(0, dtype=np.float64)
        for key in ("hx1_m", "hx1_s", "hx1_hist", "hx1_pm", "hx1_ps", "hx1_ph1", "hx1_ph2", "hx1_e34"):
            ind[key] = empty_f
        return

    m_line, s_line, hist = macd(c, 12, 26, 9)
    ind["hx1_m"] = m_line
    ind["hx1_s"] = s_line
    ind["hx1_hist"] = hist
    ind["hx1_pm"] = _shift_past(m_line, 1)
    ind["hx1_ps"] = _shift_past(s_line, 1)
    ind["hx1_ph1"] = _shift_past(hist, 1)
    ind["hx1_ph2"] = _shift_past(hist, 2)
    ind["hx1_e34"] = ema(c, 34)


def _precompute_hx02(ctx: Dict[str, Any], ind: Dict[str, Any]) -> None:
    """Precomputes causal Supertrend(10, mult) arrays for `HX_02`."""
    n = int(ind["n"])
    h, l, c = ind["h"], ind["l"], ind["c"]
    if n == 0:
        empty_f = np.empty(0, dtype=np.float64)
        empty_i = np.zeros(0, dtype=np.int8)
        for mult in _HX2_MULTS:
            tag = f"{mult:.1f}"
            ind[f"hx2_st_dir_{tag}"] = empty_i
            ind[f"hx2_st_line_{tag}"] = empty_f
            ind[f"hx2_prev_dir_{tag}"] = empty_f
        return

    for mult in _HX2_MULTS:
        tag = f"{mult:.1f}"
        # `supertrend` in ta_core returns `(trend_dir, st_line)`
        st_dir, st_line = supertrend(h, l, c, 10, mult)
        ind[f"hx2_st_dir_{tag}"] = st_dir
        ind[f"hx2_st_line_{tag}"] = st_line
        ind[f"hx2_prev_dir_{tag}"] = _shift_past(st_dir.astype(np.float64), 1)


def _precompute_hx03(ctx: Dict[str, Any], ind: Dict[str, Any]) -> None:
    """Precomputes causal 3-bar OHLC shifts and EMA(14) for `HX_03`."""
    n = int(ind["n"])
    o, c = ind["o"], ind["c"]
    if n == 0:
        empty_f = np.empty(0, dtype=np.float64)
        for key in ("hx3_o1", "hx3_c1", "hx3_o2", "hx3_c2", "hx3_o3", "hx3_c3", "hx3_e14"):
            ind[key] = empty_f
        return

    ind["hx3_o1"] = _shift_past(o, 1)
    ind["hx3_c1"] = _shift_past(c, 1)
    ind["hx3_o2"] = _shift_past(o, 2)
    ind["hx3_c2"] = _shift_past(c, 2)
    ind["hx3_o3"] = _shift_past(o, 3)
    ind["hx3_c3"] = _shift_past(c, 3)
    ind["hx3_e14"] = ema(c, 14)


_PRECOMPUTE_MAP = {
    "HX_01": _precompute_hx01,
    "HX_02": _precompute_hx02,
    "HX_03": _precompute_hx03,
}


def precompute_fam_macroh4_indicators(
    fam: str, ctx: Dict[str, Any], ind: Dict[str, Any]
) -> Dict[str, Any]:
    """Adds strictly causal indicator arrays for `HX_01..HX_03` onto `ind`."""
    code = str(fam).upper()
    _ensure_base_ind(ctx, ind)
    fn = _PRECOMPUTE_MAP.get(code)
    if fn is not None:
        fn(ctx, ind)
    return ind


def build_fam_macroh4_grid(fam: str) -> List[Dict[str, Any]]:
    """Builds the discovery parameter grid for `HX_01` (48), `HX_02` (48), or `HX_03` (36)."""
    code = str(fam).upper()
    grid: List[Dict[str, Any]] = []

    if code == "HX_01":
        for mode in ("hist_zero_hook", "macd_cross_trend"):
            for htf_m in ("h4_align", "d1_h4_align"):
                for sess in ("all_clean", "lon_ny"):
                    for ex in ("chandelier_22", "be_ratchet", "tp_time"):
                        for sl_m, tp_m, mh in ((1.6, 3.4, 32), (2.0, 4.6, 48)):
                            grid.append({
                                "mode": mode,
                                "htf_m": htf_m,
                                "sess": sess,
                                "exit_mode": ex,
                                "sl_m": sl_m,
                                "tp_m": tp_m,
                                "max_hold": mh,
                                "atr_max": 1.75,
                                "roll_flat": -1,
                            })
    elif code == "HX_02":
        exits_2 = (
            ("ind_exit", 1.7, 3.8, 36),
            ("chandelier_22", 2.0, 4.8, 50),
            ("be_ratchet", 1.6, 3.6, 34),
            ("tp_time", 1.8, 4.2, 42),
        )
        for mult in _HX2_MULTS:
            for mode in ("flip_impulse", "line_retest"):
                for er_min in (0.16, 0.24):
                    for ex_m, sl_m, tp_m, mh in exits_2:
                        grid.append({
                            "mult": mult,
                            "mode": mode,
                            "er_min": er_min,
                            "exit_mode": ex_m,
                            "sl_m": sl_m,
                            "tp_m": tp_m,
                            "max_hold": mh,
                            "atr_max": 1.75,
                            "roll_flat": -1,
                        })
    elif code == "HX_03":
        for thrust_k in (1.6, 2.1, 2.6):
            for ibs_th in (0.55, 0.65):
                for ex in ("ind_exit", "be_ratchet", "tp_time"):
                    for sl_m, tp_m, mh in ((1.5, 3.0, 22), (1.9, 4.0, 36)):
                        grid.append({
                            "thrust_k": thrust_k,
                            "ibs_th": ibs_th,
                            "exit_mode": ex,
                            "sl_m": sl_m,
                            "tp_m": tp_m,
                            "max_hold": mh,
                            "atr_max": 1.80,
                            "roll_flat": -1,
                        })

    return grid


def _signals_hx01(
    ind: Dict[str, Any], params: Dict[str, Any], base_ok: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    o, c = ind["o"], ind["c"]
    ibs, o_hr = ind["ibs"], ind["o_hr"]
    m_line, s_line, hist = ind["hx1_m"], ind["hx1_s"], ind["hx1_hist"]
    prev_m, prev_s = ind["hx1_pm"], ind["hx1_ps"]
    prev_h1, prev_h2 = ind["hx1_ph1"], ind["hx1_ph2"]
    ema34 = ind["hx1_e34"]

    sess_ok = _session_mask(o_hr, str(params.get("sess", "all_clean")))
    if str(params.get("htf_m", "h4_align")) == "d1_h4_align":
        htf_l = ind["h4_bull"] & ind["d1_bull"]
        htf_s = ind["h4_bear"] & ind["d1_bear"]
    else:
        htf_l = ind["h4_bull"]
        htf_s = ind["h4_bear"]

    mode = str(params.get("mode", "hist_zero_hook"))
    if mode == "macd_cross_trend":
        valid_mc = (
            np.isfinite(ema34)
            & np.isfinite(prev_m)
            & np.isfinite(prev_s)
            & np.isfinite(m_line)
            & np.isfinite(s_line)
        )
        sig_l = base_ok & sess_ok & htf_l & valid_mc & (prev_m <= prev_s) & (m_line > s_line) & (c > ema34)
        sig_s = base_ok & sess_ok & htf_s & valid_mc & (prev_m >= prev_s) & (m_line < s_line) & (c < ema34)
    else:
        valid_hh = np.isfinite(ema34) & np.isfinite(hist) & np.isfinite(prev_h1) & np.isfinite(prev_h2)
        sig_l = (
            base_ok
            & sess_ok
            & htf_l
            & valid_hh
            & (c > ema34)
            & ((prev_h1 < 0.0) | (prev_h1 < prev_h2))
            & (hist > prev_h1)
            & (c > o)
            & (ibs >= 0.54)
        )
        sig_s = (
            base_ok
            & sess_ok
            & htf_s
            & valid_hh
            & (c < ema34)
            & ((prev_h1 > 0.0) | (prev_h1 > prev_h2))
            & (hist < prev_h1)
            & (c < o)
            & (ibs <= 0.46)
        )

    valid_ms = np.isfinite(m_line) & np.isfinite(s_line)
    el = (valid_ms & (m_line < s_line)).astype(np.uint8)
    ex_s = (valid_ms & (m_line > s_line)).astype(np.uint8)
    return sig_l, sig_s, el, ex_s


def _signals_hx02(
    ind: Dict[str, Any], params: Dict[str, Any], base_ok: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    o, h, l, c = ind["o"], ind["h"], ind["l"], ind["c"]
    atr14, ibs, er20 = ind["atr14"], ind["ibs"], ind["er20"]

    mult = float(params.get("mult", 2.5))
    tag = f"{mult:.1f}"
    if f"hx2_st_dir_{tag}" in ind:
        st_dir = ind[f"hx2_st_dir_{tag}"]
        st_line = ind[f"hx2_st_line_{tag}"]
        prev_dir = ind[f"hx2_prev_dir_{tag}"]
    else:
        st_dir, st_line = supertrend(h, l, c, 10, mult)
        prev_dir = _shift_past(st_dir.astype(np.float64), 1)

    er_min = float(params.get("er_min", 0.16))
    er_ok = np.isfinite(er20) & (er20 >= er_min)

    mode = str(params.get("mode", "flip_impulse"))
    if mode == "line_retest":
        valid_rt = np.isfinite(st_line) & np.isfinite(atr14)
        sig_l = (
            base_ok
            & er_ok
            & valid_rt
            & (st_dir == 1)
            & (prev_dir == 1.0)
            & ((l - st_line) <= 0.45 * atr14)
            & (c > st_line)
            & (c > o)
            & ind["h4_bull"]
        )
        sig_s = (
            base_ok
            & er_ok
            & valid_rt
            & (st_dir == -1)
            & (prev_dir == -1.0)
            & ((st_line - h) <= 0.45 * atr14)
            & (c < st_line)
            & (c < o)
            & ind["h4_bear"]
        )
    else:
        sig_l = base_ok & er_ok & (prev_dir == -1.0) & (st_dir == 1) & (ibs >= 0.52) & ind["h4_not_strong_bear"]
        sig_s = base_ok & er_ok & (prev_dir == 1.0) & (st_dir == -1) & (ibs <= 0.48) & ind["h4_not_strong_bull"]

    el = (st_dir == -1).astype(np.uint8)
    ex_s = (st_dir == 1).astype(np.uint8)
    return sig_l, sig_s, el, ex_s


def _signals_hx03(
    ind: Dict[str, Any], params: Dict[str, Any], base_ok: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    o, c = ind["o"], ind["c"]
    atr14, ibs = ind["atr14"], ind["ibs"]
    o1, c1 = ind["hx3_o1"], ind["hx3_c1"]
    o2, c2 = ind["hx3_o2"], ind["hx3_c2"]
    o3, c3 = ind["hx3_o3"], ind["hx3_c3"]
    e14 = ind["hx3_e14"]

    thrust_k = float(params.get("thrust_k", 1.6))
    ibs_th = float(params.get("ibs_th", 0.55))
    valid_pa = (
        np.isfinite(o3)
        & np.isfinite(c3)
        & np.isfinite(o2)
        & np.isfinite(c2)
        & np.isfinite(o1)
        & np.isfinite(c1)
        & np.isfinite(atr14)
    )

    sig_l = (
        base_ok
        & valid_pa
        & (c1 < o1)
        & (c2 < o2)
        & (c3 < o3)
        & ((o3 - c1) >= thrust_k * atr14)
        & (c > o)
        & (ibs >= ibs_th)
        & ind["h4_not_strong_bear"]
    )
    sig_s = (
        base_ok
        & valid_pa
        & (c1 > o1)
        & (c2 > o2)
        & (c3 > o3)
        & ((c1 - o3) >= thrust_k * atr14)
        & (c < o)
        & (ibs <= (1.0 - ibs_th))
        & ind["h4_not_strong_bull"]
    )

    el = (np.isfinite(e14) & (c >= e14)).astype(np.uint8)
    ex_s = (np.isfinite(e14) & (c <= e14)).astype(np.uint8)
    return sig_l, sig_s, el, ex_s


_SIGNAL_MAP = {
    "HX_01": _signals_hx01,
    "HX_02": _signals_hx02,
    "HX_03": _signals_hx03,
}


def compute_fam_macroh4_signals(
    fam: str,
    ind: Dict[str, Any],
    params: Dict[str, Any],
    base_ok: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Computes strictly causal `(sig_l, sig_s, el, ex_s)` for `HX_01..HX_03`."""
    code = str(fam).upper()
    n = int(ind.get("n", len(ind["c"])))
    fn = _SIGNAL_MAP.get(code)
    if fn is None or n == 0:
        return (
            np.zeros(n, dtype=bool),
            np.zeros(n, dtype=bool),
            np.zeros(n, dtype=np.uint8),
            np.zeros(n, dtype=np.uint8),
        )

    base = np.asarray(base_ok, dtype=bool)
    sig_l, sig_s, el, ex_s = fn(ind, params, base)
    both = sig_l & sig_s
    if np.any(both):
        sig_l = sig_l & ~both
        sig_s = sig_s & ~both
    return sig_l.astype(bool, copy=False), sig_s.astype(bool, copy=False), el, ex_s
