#!/usr/bin/env python3
"""
Calendar Macro & Multi-Week 2B Strictly-Causal Families (`QX_01..QX_03`)
========================================================================
Engineered for M60-M240 FX swings with `roll_flat = -1`, `atr_max = 1.80`, and
zero sub-spread clipping:
  - `QX_01` (`MONTH_BOUNDARY_OVEREXTENSION_REVERSAL`, 48 configs):
      Uses `resolve_dom(ctx, ind, ts_ms, n)` to fade overextended prior drift
      `(shift_past(c, 1) - shift_past(c, lb)) / atr14` inside the month-end
      (`dom >= 25`) / month-start (`dom <= 5`) rebalance window, confirmed by
      reversal bar (`c > o`/`c < o`, `ibs`) and `h4_not_strong_*`.
  - `QX_02` (`MULTI_WEEK_DONCHIAN_FAILURE_2B_SWING`, 48 configs):
      Multi-week (`don_p` in `(48, 84, 120)` bars) `donchian_prev` false-breakout
      2B spring/upthrust catching both 1-bar wick sweeps (`l < dl & c > dl`) and
      2-bar unconfirmed prior-bar breaks reclaimed on bar `i` (`prev_l < prev_dl &
      c > prev_dl`) with bounded overshoot (`<= ov_k * atr14`), `ibs >= 0.55` /
      `<= 0.45`, `h4_adx14 <= adx_max`, and `h4_not_strong_*`.
  - `QX_03` (`WEEKLY_OPEN_TO_MIDWEEK_REVERSAL_CYCLE`, 48 configs):
      Uses `weekly_open_series(o, c_dow, ts_ms)` and midweek window `c_dow in
      (1, 2, 3)` to fade overextended weekly displacement `(c - wk_open) / atr14`
      paired with `rsi(9)` extreme, reversal confirmation, and `h4_adx14 <= adx_max`.
"""
from __future__ import annotations

from typing import Any, Dict, List, Tuple
import numpy as np

from ta_edge_sop.lib import (
    HTF_REGIME_KEYS,
    atr,
    calc_ibs,
    cartesian_grid,
    dispatch_family_signals,
    donchian_prev,
    ema,
    ensure_base_ind,
    resolve_c_dow,
    resolve_dom,
    resolve_ts_ms,
    rsi,
    session_mask,
    shift_past,
    weekly_open_series,
)

FAM_CALENDAR_MACRO_NAMES: Dict[str, str] = {
    "QX_01": "MONTH_BOUNDARY_OVEREXTENSION_REVERSAL",
    "QX_02": "MULTI_WEEK_DONCHIAN_FAILURE_2B_SWING",
    "QX_03": "WEEKLY_OPEN_TO_MIDWEEK_REVERSAL_CYCLE",
}

_QX1_LOOKBACKS: Tuple[int, ...] = (12, 24)
_QX2_DON_PERIODS: Tuple[int, ...] = (48, 84, 120)

_QX1_EXITS: Tuple[Tuple[str, float, float, int], ...] = (
    ("ind_exit", 1.5, 3.0, 26),
    ("be_ratchet", 1.6, 3.4, 32),
    ("tp_time", 1.6, 3.4, 30),
    ("tp_time", 1.9, 4.2, 42),
)
_QX2_EXITS: Tuple[Tuple[str, float, float, int], ...] = (
    ("chandelier_22", 1.7, 4.2, 42),
    ("chandelier_22", 2.0, 5.2, 56),
    ("be_ratchet", 1.7, 3.8, 38),
    ("tp_time", 1.8, 4.4, 46),
)
_QX3_EXITS: Tuple[Tuple[str, float, float, int], ...] = (
    ("ind_exit", 1.5, 3.0, 24),
    ("be_ratchet", 1.6, 3.4, 30),
    ("tp_time", 1.6, 3.4, 28),
    ("tp_time", 1.9, 4.2, 40),
)


def _expand_grid(
    exits: Tuple[Tuple[str, float, float, int], ...],
    **axes: Any,
) -> List[Dict[str, Any]]:
    """Expand parameter axes via `cartesian_grid` paired with standardized exit profiles."""
    grid: List[Dict[str, Any]] = []
    for row in cartesian_grid(**axes):
        for ex_m, sl_m, tp_m, mh in exits:
            grid.append({
                **row,
                "exit_mode": ex_m,
                "sl_m": sl_m,
                "tp_m": tp_m,
                "max_hold": mh,
                "atr_max": 1.80,
                "roll_flat": -1,
            })
    return grid


def build_fam_calendar_macro_grid(fam: str) -> List[Dict[str, Any]]:
    """Build parameter grids for `QX_01` (48), `QX_02` (48), and `QX_03` (48)."""
    code = str(fam).upper()
    if code == "QX_01":
        return _expand_grid(
            _QX1_EXITS,
            lb=_QX1_LOOKBACKS,
            drift_th=(1.6, 2.2, 2.8),
            sess=("all_clean", "lon_ny"),
        )
    if code == "QX_02":
        return _expand_grid(
            _QX2_EXITS,
            don_p=_QX2_DON_PERIODS,
            ov_k=(0.65, 1.25),
            adx_max=(30.0, 42.0),
        )
    if code == "QX_03":
        return _expand_grid(
            _QX3_EXITS,
            disp_th=(1.4, 2.0, 2.6),
            r_os=(34.0, 40.0),
            adx_max=(30.0, 38.0),
        )
    return []


def _mean_revert_exits(
    c: np.ndarray,
    target: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build causal long/short indicator exit flags when close reverts to `target`."""
    valid = np.isfinite(c) & np.isfinite(target)
    el = (valid & (c >= target)).astype(np.uint8)
    ex_s = (valid & (c <= target)).astype(np.uint8)
    return el, ex_s


def _safe_atr14(ind: Dict[str, Any]) -> np.ndarray:
    """Return ATR(14) floored safely while preserving leading NaN warmup."""
    if "atr14" in ind:
        a = np.asarray(ind["atr14"], dtype=np.float64)
    else:
        a = atr(ind["h"], ind["l"], ind["c"], 14)
    return np.where(np.isfinite(a), np.maximum(a, 1e-12), np.nan)


def _precompute_qx01(ctx: Dict[str, Any], ind: Dict[str, Any]) -> None:
    """Precompute causal day-of-month, prior drift, and EMA(16) exit target for `QX_01`."""
    c = ind["c"]
    n = len(c)
    ts_ms = resolve_ts_ms(ctx, ind, n)
    ind["dom"] = resolve_dom(ctx, ind, ts_ms, n)
    atr_safe = _safe_atr14(ind)
    pc1 = shift_past(c, 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        for lb in _QX1_LOOKBACKS:
            ind[f"qx1_pdrift_{lb}"] = (pc1 - shift_past(c, lb)) / atr_safe
    ind["qx1_e16"] = ema(c, 16)


def _precompute_qx02(ctx: Dict[str, Any], ind: Dict[str, Any]) -> None:
    """Precompute shifted Donchian levels and 1-bar lag OHLC/IBS for `QX_02`."""
    o, h, l, c = ind["o"], ind["h"], ind["l"], ind["c"]
    ibs = np.asarray(ind["ibs"], dtype=np.float64)
    ind["qx2_po"] = shift_past(o, 1)
    ind["qx2_ph"] = shift_past(h, 1)
    ind["qx2_pl"] = shift_past(l, 1)
    ind["qx2_pc"] = shift_past(c, 1)
    ind["qx2_pibs"] = shift_past(ibs, 1)
    for dp in _QX2_DON_PERIODS:
        dh, dl = donchian_prev(h, l, dp)
        ind[f"qx2_dh_{dp}"] = dh
        ind[f"qx2_dl_{dp}"] = dl
        ind[f"qx2_pdh_{dp}"] = shift_past(dh, 1)
        ind[f"qx2_pdl_{dp}"] = shift_past(dl, 1)


def _precompute_qx03(ctx: Dict[str, Any], ind: Dict[str, Any]) -> None:
    """Precompute causal weekly open displacement, RSI(9), and EMA(16) for `QX_03`."""
    o, c = ind["o"], ind["c"]
    n = len(c)
    ts_ms = resolve_ts_ms(ctx, ind, n)
    c_dow = resolve_c_dow(ctx, ind, ts_ms, n)
    ind["c_dow"] = c_dow
    wk_open = weekly_open_series(o, c_dow, ts_ms)
    atr_safe = _safe_atr14(ind)
    ind["qx3_wk_open"] = wk_open
    with np.errstate(invalid="ignore", divide="ignore"):
        ind["qx3_disp"] = (c - wk_open) / atr_safe
    ind["qx3_r9"] = rsi(c, 9)
    ind["qx3_e16"] = ema(c, 16)


_PRECOMPUTE_MAP = {
    "QX_01": _precompute_qx01,
    "QX_02": _precompute_qx02,
    "QX_03": _precompute_qx03,
}


def precompute_fam_calendar_macro_indicators(
    fam: str, ctx: Dict[str, Any], ind: Dict[str, Any]
) -> Dict[str, Any]:
    """Precompute strictly causal `QX_01..QX_03` indicators onto `ind` and return `ind`."""
    code = str(fam).upper()
    ensure_base_ind(ctx, ind, htf_keys=HTF_REGIME_KEYS)
    if int(ind["n"]) == 0 or len(ind["c"]) == 0:
        return ind
    fn = _PRECOMPUTE_MAP.get(code)
    if fn is not None:
        fn(ctx, ind)
    return ind


def _signals_qx01(
    ind: Dict[str, Any], params: Dict[str, Any], base: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate `QX_01` month-boundary overextension reversal signals."""
    o, h, l, c = ind["o"], ind["h"], ind["l"], ind["c"]
    n = len(c)
    ibs = np.asarray(ind["ibs"], dtype=np.float64) if "ibs" in ind else calc_ibs(h, l, c)
    o_hr = np.asarray(ind["o_hr"], dtype=np.int8) if "o_hr" in ind else np.zeros(n, dtype=np.int8)

    if "dom" in ind:
        dom = np.asarray(ind["dom"], dtype=np.int8)
    else:
        ts_ms = resolve_ts_ms({}, ind, n)
        dom = resolve_dom({}, ind, ts_ms, n)

    lb = int(params.get("lb", 12))
    drift_th = float(params.get("drift_th", 2.0))
    sess_ok = session_mask(o_hr, str(params.get("sess", "all_clean")))

    if f"qx1_pdrift_{lb}" in ind:
        pdrift = np.asarray(ind[f"qx1_pdrift_{lb}"], dtype=np.float64)
    else:
        atr_safe = _safe_atr14(ind)
        with np.errstate(invalid="ignore", divide="ignore"):
            pdrift = (shift_past(c, 1) - shift_past(c, lb)) / atr_safe

    e16 = np.asarray(ind["qx1_e16"], dtype=np.float64) if "qx1_e16" in ind else ema(c, 16)
    dom_ok = (dom >= 25) | (dom <= 5)
    valid = np.isfinite(pdrift) & np.isfinite(ibs) & np.isfinite(c) & np.isfinite(o)

    with np.errstate(invalid="ignore"):
        sig_l = (
            base
            & dom_ok
            & sess_ok
            & valid
            & (pdrift <= -drift_th)
            & (c > o)
            & (ibs >= 0.55)
            & np.asarray(ind["h4_not_strong_bear"], dtype=bool)
        )
        sig_s = (
            base
            & dom_ok
            & sess_ok
            & valid
            & (pdrift >= drift_th)
            & (c < o)
            & (ibs <= 0.45)
            & np.asarray(ind["h4_not_strong_bull"], dtype=bool)
        )

    el, ex_s = _mean_revert_exits(c, e16)
    return sig_l, sig_s, el, ex_s


def _signals_qx02(
    ind: Dict[str, Any], params: Dict[str, Any], base: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate `QX_02` multi-week Donchian false-breakout 2B spring/upthrust signals."""
    o, h, l, c = ind["o"], ind["h"], ind["l"], ind["c"]
    ibs = np.asarray(ind["ibs"], dtype=np.float64) if "ibs" in ind else calc_ibs(h, l, c)
    atr_safe = _safe_atr14(ind)
    h4_adx14 = np.asarray(ind["h4_adx14"], dtype=np.float64)

    dp = int(params.get("don_p", 84))
    ov_k = float(params.get("ov_k", 1.25))
    adx_max = float(params.get("adx_max", 42.0))
    ibs_th = 0.55

    po = np.asarray(ind["qx2_po"], dtype=np.float64) if "qx2_po" in ind else shift_past(o, 1)
    ph = np.asarray(ind["qx2_ph"], dtype=np.float64) if "qx2_ph" in ind else shift_past(h, 1)
    pl = np.asarray(ind["qx2_pl"], dtype=np.float64) if "qx2_pl" in ind else shift_past(l, 1)
    pc = np.asarray(ind["qx2_pc"], dtype=np.float64) if "qx2_pc" in ind else shift_past(c, 1)
    pibs = np.asarray(ind["qx2_pibs"], dtype=np.float64) if "qx2_pibs" in ind else shift_past(ibs, 1)

    if f"qx2_dh_{dp}" in ind:
        dh = np.asarray(ind[f"qx2_dh_{dp}"], dtype=np.float64)
        dl = np.asarray(ind[f"qx2_dl_{dp}"], dtype=np.float64)
        pdh = np.asarray(ind[f"qx2_pdh_{dp}"], dtype=np.float64)
        pdl = np.asarray(ind[f"qx2_pdl_{dp}"], dtype=np.float64)
    else:
        dh, dl = donchian_prev(h, l, dp)
        pdh = shift_past(dh, 1)
        pdl = shift_past(dl, 1)

    with np.errstate(invalid="ignore"):
        adx_ok = np.isfinite(h4_adx14) & (h4_adx14 <= adx_max)
        valid_cur = np.isfinite(atr_safe) & np.isfinite(ibs) & np.isfinite(c) & np.isfinite(o)

        # 1-bar intrabar sweep-reclaim OR 2-bar failed break (only when bar i-1 did not confirm)
        s1_l = np.isfinite(dl) & (l < dl) & (c > dl) & ((dl - l) <= ov_k * atr_safe)
        prev_unconf_l = (
            np.isfinite(pdl)
            & np.isfinite(pl)
            & np.isfinite(pc)
            & np.isfinite(po)
            & np.isfinite(pibs)
            & ((pc <= pdl) | (pibs < ibs_th) | (pc <= po))
        )
        s2_l = (
            prev_unconf_l
            & (pl < pdl)
            & (c > pdl)
            & ((pdl - pl) <= ov_k * atr_safe)
        )

        s1_s = np.isfinite(dh) & (h > dh) & (c < dh) & ((h - dh) <= ov_k * atr_safe)
        prev_unconf_s = (
            np.isfinite(pdh)
            & np.isfinite(ph)
            & np.isfinite(pc)
            & np.isfinite(po)
            & np.isfinite(pibs)
            & ((pc >= pdh) | (pibs > (1.0 - ibs_th)) | (pc >= po))
        )
        s2_s = (
            prev_unconf_s
            & (ph > pdh)
            & (c < pdh)
            & ((ph - pdh) <= ov_k * atr_safe)
        )

        sig_l = (
            base
            & valid_cur
            & adx_ok
            & (s1_l | s2_l)
            & (c > o)
            & (ibs >= ibs_th)
            & np.asarray(ind["h4_not_strong_bear"], dtype=bool)
        )
        sig_s = (
            base
            & valid_cur
            & adx_ok
            & (s1_s | s2_s)
            & (c < o)
            & (ibs <= (1.0 - ibs_th))
            & np.asarray(ind["h4_not_strong_bull"], dtype=bool)
        )

    mid = 0.5 * (dh + dl)
    el, ex_s = _mean_revert_exits(c, mid)
    return sig_l, sig_s, el, ex_s


def _signals_qx03(
    ind: Dict[str, Any], params: Dict[str, Any], base: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate `QX_03` weekly-open-to-midweek reversal cycle signals."""
    o, h, l, c = ind["o"], ind["h"], ind["l"], ind["c"]
    n = len(c)
    ibs = np.asarray(ind["ibs"], dtype=np.float64) if "ibs" in ind else calc_ibs(h, l, c)
    h4_adx14 = np.asarray(ind["h4_adx14"], dtype=np.float64)

    ts_ms = None
    if "c_dow" in ind:
        c_dow = np.asarray(ind["c_dow"], dtype=np.int8)
    else:
        ts_ms = resolve_ts_ms({}, ind, n)
        c_dow = resolve_c_dow({}, ind, ts_ms, n)

    if "qx3_disp" in ind:
        disp = np.asarray(ind["qx3_disp"], dtype=np.float64)
    else:
        if ts_ms is None:
            ts_ms = resolve_ts_ms({}, ind, n)
        wk_open = weekly_open_series(o, c_dow, ts_ms)
        atr_safe = _safe_atr14(ind)
        with np.errstate(invalid="ignore", divide="ignore"):
            disp = (c - wk_open) / atr_safe

    r9 = np.asarray(ind["qx3_r9"], dtype=np.float64) if "qx3_r9" in ind else rsi(c, 9)
    e16 = np.asarray(ind["qx3_e16"], dtype=np.float64) if "qx3_e16" in ind else ema(c, 16)

    disp_th = float(params.get("disp_th", 2.0))
    r_os = float(params.get("r_os", 36.0))
    adx_max = float(params.get("adx_max", 34.0))

    midweek = (c_dow == 1) | (c_dow == 2) | (c_dow == 3)
    valid = np.isfinite(disp) & np.isfinite(r9) & np.isfinite(ibs) & np.isfinite(h4_adx14)

    with np.errstate(invalid="ignore"):
        adx_ok = h4_adx14 <= adx_max
        sig_l = (
            base
            & midweek
            & valid
            & adx_ok
            & (disp <= -disp_th)
            & (r9 <= r_os)
            & (c > o)
            & (ibs >= 0.52)
        )
        sig_s = (
            base
            & midweek
            & valid
            & adx_ok
            & (disp >= disp_th)
            & (r9 >= (100.0 - r_os))
            & (c < o)
            & (ibs <= 0.48)
        )

    el, ex_s = _mean_revert_exits(c, e16)
    return sig_l, sig_s, el, ex_s


_SIGNAL_MAP = {
    "QX_01": _signals_qx01,
    "QX_02": _signals_qx02,
    "QX_03": _signals_qx03,
}


def compute_fam_calendar_macro_signals(
    fam: str,
    ind: Dict[str, Any],
    params: Dict[str, Any],
    base_ok: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute strictly causal `(sig_l, sig_s, el, ex_s)` for `QX_01..QX_03`."""
    return dispatch_family_signals(fam, ind, params, base_ok, _SIGNAL_MAP)
