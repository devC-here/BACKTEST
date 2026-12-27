#!/usr/bin/env python3
"""
Non-Time Synthetic Bar Strictly-Causal Families (`NX_01..NX_03`)
================================================================
All-pair M60-M240 strategy families (`144` total configs) built exclusively on
reusable strictly-causal primitives from `ta_edge_sop.lib` with `roll_flat = -1`,
`atr_max = 1.80`, and zero sub-spread clipping:
  - `NX_01` (`HEIKIN_ASHI_NO_WICK_TREND_FLIP`, 48 configs):
      Uses `heikin_ashi_causal(o, h, l, c)` consecutive color flip (1-bar or 2-bar)
      with shaved/flat lower HA wick (bull) or upper HA wick (bear), strong HA
      body ratio, and `h4_bull` / `h4_bear` alignment.
  - `NX_02` (`ATR_RENKO_BRICK_REVERSAL_TREND`, 48 configs):
      Uses `causal_atr_renko(c, atr14, brick_mult)` `renko_flip` reversals and
      fresh `renko_streak` continuation bricks aligned with `ema(c, ema_p)` and
      `h4_bull` / `h4_bear`.
  - `NX_03` (`VOL_CLOCK_RANGE_BREAK_AND_FADE`, 48 configs):
      Uses `causal_vol_clock_bars(o, h, l, c, atr14, range_mult)` `vc_done` and
      `vc_ret_atr` in two modes: `break` (momentum continuation after large
      directional vol-clock bar) and `fade` (overextended vol-clock exhaustion
      snapback with reversal confirmation).
"""
from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from ta_edge_sop.lib import (
    HTF_REGIME_KEYS,
    atr,
    calc_ibs,
    cartesian_grid,
    causal_atr_renko,
    causal_vol_clock_bars,
    dispatch_family_signals,
    ema,
    ensure_base_ind,
    heikin_ashi_causal,
    session_mask,
    shift_past,
)

FAM_NONTIME_BARS_NAMES: Dict[str, str] = {
    "NX_01": "HEIKIN_ASHI_NO_WICK_TREND_FLIP",
    "NX_02": "ATR_RENKO_BRICK_REVERSAL_TREND",
    "NX_03": "VOL_CLOCK_RANGE_BREAK_AND_FADE",
}

_NX2_BRICK_MULTS: Tuple[float, ...] = (0.75, 1.00, 1.35)
_NX2_EMA_PERIODS: Tuple[int, ...] = (21, 50)
_NX3_RANGE_MULTS: Tuple[float, ...] = (2.0, 2.8)


def _expand_exit_grid(
    exits: Tuple[Tuple[str, float, float, int], ...],
    **axes: Sequence[Any],
) -> List[Dict[str, Any]]:
    """Build flat parameter dicts by crossing `axes` with standardized exit tuples."""
    grid: List[Dict[str, Any]] = []
    for row in cartesian_grid(**axes, _exit=exits):
        ex_m, sl_m, tp_m, mh = row.pop("_exit")
        row["exit_mode"] = ex_m
        row["sl_m"] = sl_m
        row["tp_m"] = tp_m
        row["max_hold"] = mh
        row["atr_max"] = 1.80
        row["roll_flat"] = -1
        grid.append(row)
    return grid


def build_fam_nontime_bars_grid(fam: str) -> List[Dict[str, Any]]:
    """Build parameter grids for `NX_01` (48), `NX_02` (48), and `NX_03` (48)."""
    code = str(fam).upper()
    if code == "NX_01":
        return _expand_exit_grid(
            (
                ("chandelier_22", 1.7, 4.2, 38),
                ("be_ratchet", 1.7, 4.0, 36),
                ("tp_time", 1.9, 4.8, 48),
            ),
            flip_bars=(1, 2),
            wick_tol=(0.12, 0.04),
            body_min=(0.42, 0.54),
            sess=("all_clean", "lon_ny"),
        )
    if code == "NX_02":
        return _expand_exit_grid(
            (
                ("chandelier_22", 1.7, 4.2, 40),
                ("chandelier_22", 2.0, 5.2, 54),
                ("be_ratchet", 1.8, 4.4, 42),
                ("ind_exit", 1.8, 4.4, 46),
            ),
            brick_mult=_NX2_BRICK_MULTS,
            ema_p=_NX2_EMA_PERIODS,
            mode=("flip", "streak"),
        )
    if code == "NX_03":
        return _expand_exit_grid(
            (
                ("be_ratchet", 1.7, 3.8, 34),
                ("tp_time", 1.8, 4.2, 40),
                ("ind_exit", 1.6, 3.4, 28),
            ),
            mode=("break", "fade"),
            range_mult=_NX3_RANGE_MULTS,
            ret_th=(0.70, 1.15),
            sess=("all_clean", "lon_ny"),
        )
    return []


def _ha_features(
    o: np.ndarray,
    h: np.ndarray,
    l: np.ndarray,
    c: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute causal Heikin-Ashi direction, prior dirs, body ratio, and wick fractions."""
    ha_o, ha_h, ha_l, ha_c = heikin_ashi_causal(o, h, l, c)
    ha_rng = np.maximum(ha_h - ha_l, 1e-12)
    with np.errstate(invalid="ignore", divide="ignore"):
        fin = np.isfinite(ha_o) & np.isfinite(ha_h) & np.isfinite(ha_l) & np.isfinite(ha_c)
        ha_dir = np.where(fin & (ha_c > ha_o), 1.0, np.where(fin & (ha_c < ha_o), -1.0, np.where(fin, 0.0, np.nan)))
        ha_body = np.where(fin, np.abs(ha_c - ha_o) / ha_rng, np.nan)
        ha_dn_wick = np.where(fin, (np.minimum(ha_o, ha_c) - ha_l) / ha_rng, np.nan)
        ha_up_wick = np.where(fin, (ha_h - np.maximum(ha_o, ha_c)) / ha_rng, np.nan)
    return ha_dir, ha_body, ha_dn_wick, ha_up_wick, shift_past(ha_dir, 1)


def _precompute_nx01(ctx: Dict[str, Any], ind: Dict[str, Any]) -> None:
    """Precompute causal Heikin-Ashi bar attributes and lag directions for `NX_01`."""
    ha_dir, ha_body, ha_dn_wick, ha_up_wick, p1 = _ha_features(ind["o"], ind["h"], ind["l"], ind["c"])
    ind["nx1_dir"] = ha_dir
    ind["nx1_p1"] = p1
    ind["nx1_p2"] = shift_past(ha_dir, 2)
    ind["nx1_p3"] = shift_past(ha_dir, 3)
    ind["nx1_body"] = ha_body
    ind["nx1_dn_wick"] = ha_dn_wick
    ind["nx1_up_wick"] = ha_up_wick


def _precompute_nx02(ctx: Dict[str, Any], ind: Dict[str, Any]) -> None:
    """Precompute causal ATR Renko states and EMA baselines for `NX_02`."""
    c = ind["c"]
    atr14 = np.asarray(ind["atr14"], dtype=np.float64)
    for bm in _NX2_BRICK_MULTS:
        tag = f"{bm:.2f}"
        r_dir, r_streak, _, r_flip = causal_atr_renko(c, atr14, bm)
        ind[f"nx2_dir_{tag}"] = r_dir
        ind[f"nx2_streak_{tag}"] = r_streak
        ind[f"nx2_pstreak_{tag}"] = shift_past(r_streak.astype(np.float64), 1)
        ind[f"nx2_flip_{tag}"] = r_flip
    for ep in _NX2_EMA_PERIODS:
        ind[f"nx2_ema_{ep}"] = ema(c, ep)


def _precompute_nx03(ctx: Dict[str, Any], ind: Dict[str, Any]) -> None:
    """Precompute causal volatility-clock bar completions and EMA(20) for `NX_03`."""
    o, h, l, c = ind["o"], ind["h"], ind["l"], ind["c"]
    atr14 = np.asarray(ind["atr14"], dtype=np.float64)
    for rm in _NX3_RANGE_MULTS:
        tag = f"{rm:.1f}"
        vc_done, _, _, _, _, vc_ret = causal_vol_clock_bars(o, h, l, c, atr14, rm)
        ind[f"nx3_done_{tag}"] = vc_done
        ind[f"nx3_ret_{tag}"] = vc_ret
        p_done = np.zeros(len(c), dtype=bool)
        if len(c) > 1:
            p_done[1:] = vc_done[:-1]
        ind[f"nx3_pdone_{tag}"] = p_done
        ind[f"nx3_pret_{tag}"] = shift_past(vc_ret, 1)
    ind["nx3_e20"] = ema(c, 20)


_PRECOMPUTE_MAP = {
    "NX_01": _precompute_nx01,
    "NX_02": _precompute_nx02,
    "NX_03": _precompute_nx03,
}


def precompute_fam_nontime_bars_indicators(
    fam: str,
    ctx: Dict[str, Any],
    ind: Dict[str, Any],
) -> Dict[str, Any]:
    """Precompute strictly causal `NX_01..NX_03` indicators onto `ind` and return `ind`."""
    code = str(fam).upper()
    ensure_base_ind(ctx, ind, htf_keys=HTF_REGIME_KEYS)
    if int(ind["n"]) == 0:
        return ind
    fn = _PRECOMPUTE_MAP.get(code)
    if fn is not None:
        fn(ctx, ind)
    return ind


def _signals_nx01(
    ind: Dict[str, Any],
    params: Dict[str, Any],
    base: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate `NX_01` Heikin-Ashi consecutive color flip with shaved wick signals."""
    o = np.asarray(ind["o"], dtype=np.float64)
    h = np.asarray(ind["h"], dtype=np.float64)
    l = np.asarray(ind["l"], dtype=np.float64)
    c = np.asarray(ind["c"], dtype=np.float64)
    sess_ok = session_mask(np.asarray(ind["o_hr"], dtype=np.int8), str(params.get("sess", "all_clean")))

    flip_bars = int(params.get("flip_bars", 1))
    wick_tol = float(params.get("wick_tol", 0.08))
    body_min = float(params.get("body_min", 0.45))

    if "nx1_dir" in ind:
        ha_dir = np.asarray(ind["nx1_dir"], dtype=np.float64)
        p1 = np.asarray(ind["nx1_p1"], dtype=np.float64)
        p2 = np.asarray(ind["nx1_p2"], dtype=np.float64)
        p3 = np.asarray(ind["nx1_p3"], dtype=np.float64)
        ha_body = np.asarray(ind["nx1_body"], dtype=np.float64)
        ha_dn_wick = np.asarray(ind["nx1_dn_wick"], dtype=np.float64)
        ha_up_wick = np.asarray(ind["nx1_up_wick"], dtype=np.float64)
    else:
        ha_dir, ha_body, ha_dn_wick, ha_up_wick, p1 = _ha_features(o, h, l, c)
        p2 = shift_past(ha_dir, 2)
        p3 = shift_past(ha_dir, 3)

    h4_bull = np.asarray(ind["h4_bull"], dtype=bool)
    h4_bear = np.asarray(ind["h4_bear"], dtype=bool)
    h4_flip_l = np.zeros(len(c), dtype=bool)
    h4_flip_s = np.zeros(len(c), dtype=bool)
    if len(c) > 1:
        h4_flip_l[1:] = h4_bull[1:] & (~h4_bull[:-1])
        h4_flip_s[1:] = h4_bear[1:] & (~h4_bear[:-1])

    with np.errstate(invalid="ignore"):
        valid = np.isfinite(ha_dir) & np.isfinite(p1) & np.isfinite(ha_body) & np.isfinite(ha_dn_wick) & np.isfinite(ha_up_wick)
        recent_l = (p1 < 0.0) | (np.isfinite(p2) & (p2 < 0.0)) | (np.isfinite(p3) & (p3 < 0.0)) | h4_flip_l
        recent_s = (p1 > 0.0) | (np.isfinite(p2) & (p2 > 0.0)) | (np.isfinite(p3) & (p3 > 0.0)) | h4_flip_s
        if flip_bars >= 2:
            flip_l = recent_l & (p1 > 0.0) & (ha_dir > 0.0)
            flip_s = recent_s & (p1 < 0.0) & (ha_dir < 0.0)
        else:
            flip_l = recent_l & (ha_dir > 0.0)
            flip_s = recent_s & (ha_dir < 0.0)

        sig_l = (
            base
            & sess_ok
            & valid
            & flip_l
            & (ha_dn_wick <= wick_tol)
            & (ha_body >= body_min)
            & (c > o)
            & h4_bull
        )
        sig_s = (
            base
            & sess_ok
            & valid
            & flip_s
            & (ha_up_wick <= wick_tol)
            & (ha_body >= body_min)
            & (c < o)
            & h4_bear
        )

    el = (np.isfinite(ha_dir) & (ha_dir < 0.0)).astype(np.uint8)
    ex_s = (np.isfinite(ha_dir) & (ha_dir > 0.0)).astype(np.uint8)
    return sig_l, sig_s, el, ex_s


def _signals_nx02(
    ind: Dict[str, Any],
    params: Dict[str, Any],
    base: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate `NX_02` causal ATR Renko brick reversal and streak continuation signals."""
    h = np.asarray(ind["h"], dtype=np.float64)
    l = np.asarray(ind["l"], dtype=np.float64)
    c = np.asarray(ind["c"], dtype=np.float64)
    ibs = np.asarray(ind["ibs"], dtype=np.float64) if "ibs" in ind else calc_ibs(h, l, c)
    atr14 = np.asarray(ind["atr14"], dtype=np.float64) if "atr14" in ind else atr(h, l, c, 14)

    bm = float(params.get("brick_mult", 1.00))
    ep = int(params.get("ema_p", 21))
    mode = str(params.get("mode", "flip"))
    tag = f"{bm:.2f}"

    if f"nx2_dir_{tag}" in ind:
        r_dir = np.asarray(ind[f"nx2_dir_{tag}"], dtype=np.int8)
        r_streak = np.asarray(ind[f"nx2_streak_{tag}"], dtype=np.int32)
        pstreak = np.asarray(ind[f"nx2_pstreak_{tag}"], dtype=np.float64)
        r_flip = np.asarray(ind[f"nx2_flip_{tag}"], dtype=np.int8)
    else:
        r_dir, r_streak, _, r_flip = causal_atr_renko(c, atr14, bm)
        pstreak = shift_past(r_streak.astype(np.float64), 1)

    ema_val = np.asarray(ind[f"nx2_ema_{ep}"], dtype=np.float64) if f"nx2_ema_{ep}" in ind else ema(c, ep)

    with np.errstate(invalid="ignore"):
        valid = np.isfinite(ema_val) & np.isfinite(c) & np.isfinite(ibs)
        if mode == "streak":
            trig_l = np.isfinite(pstreak) & (r_dir == 1) & (r_streak >= 2) & (r_streak > pstreak)
            trig_s = np.isfinite(pstreak) & (r_dir == -1) & (r_streak <= -2) & (r_streak < pstreak)
            htf_l = np.asarray(ind["h4_bull"], dtype=bool)
            htf_s = np.asarray(ind["h4_bear"], dtype=bool)
        else:
            trig_l = r_flip == 1
            trig_s = r_flip == -1
            htf_l = np.asarray(ind["h4_not_strong_bear"], dtype=bool)
            htf_s = np.asarray(ind["h4_not_strong_bull"], dtype=bool)

        sig_l = (
            base
            & valid
            & trig_l
            & (c > ema_val)
            & (ibs >= 0.52)
            & htf_l
        )
        sig_s = (
            base
            & valid
            & trig_s
            & (c < ema_val)
            & (ibs <= 0.48)
            & htf_s
        )

    el = (r_dir == -1).astype(np.uint8)
    ex_s = (r_dir == 1).astype(np.uint8)
    return sig_l, sig_s, el, ex_s


def _signals_nx03(
    ind: Dict[str, Any],
    params: Dict[str, Any],
    base: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate `NX_03` causal volatility-clock range breakout and exhaustion fade signals."""
    o = np.asarray(ind["o"], dtype=np.float64)
    h = np.asarray(ind["h"], dtype=np.float64)
    l = np.asarray(ind["l"], dtype=np.float64)
    c = np.asarray(ind["c"], dtype=np.float64)
    ibs = np.asarray(ind["ibs"], dtype=np.float64) if "ibs" in ind else calc_ibs(h, l, c)
    atr14 = np.asarray(ind["atr14"], dtype=np.float64) if "atr14" in ind else atr(h, l, c, 14)
    sess_ok = session_mask(np.asarray(ind["o_hr"], dtype=np.int8), str(params.get("sess", "all_clean")))

    mode = str(params.get("mode", "break"))
    rm = float(params.get("range_mult", 2.0))
    ret_th = float(params.get("ret_th", 0.70))
    tag = f"{rm:.1f}"

    if f"nx3_done_{tag}" in ind:
        vc_done = np.asarray(ind[f"nx3_done_{tag}"], dtype=bool)
        vc_ret = np.asarray(ind[f"nx3_ret_{tag}"], dtype=np.float64)
        p_done = np.asarray(ind[f"nx3_pdone_{tag}"], dtype=bool)
        p_ret = np.asarray(ind[f"nx3_pret_{tag}"], dtype=np.float64)
    else:
        vc_done, _, _, _, _, vc_ret = causal_vol_clock_bars(o, h, l, c, atr14, rm)
        p_done = np.zeros(len(c), dtype=bool)
        if len(c) > 1:
            p_done[1:] = vc_done[:-1]
        p_ret = shift_past(vc_ret, 1)

    e20 = np.asarray(ind["nx3_e20"], dtype=np.float64) if "nx3_e20" in ind else ema(c, 20)

    with np.errstate(invalid="ignore"):
        valid = np.isfinite(ibs) & np.isfinite(c) & np.isfinite(o)
        if mode == "fade":
            # Fade overextended completed vol-clock bucket on next-bar or same-bar reversal confirm.
            ext_l = (p_done & np.isfinite(p_ret) & (p_ret <= -ret_th)) | (vc_done & np.isfinite(vc_ret) & (vc_ret <= -ret_th))
            ext_s = (p_done & np.isfinite(p_ret) & (p_ret >= ret_th)) | (vc_done & np.isfinite(vc_ret) & (vc_ret >= ret_th))
            sig_l = (
                base
                & sess_ok
                & valid
                & ext_l
                & (c > o)
                & (ibs >= 0.55)
                & np.asarray(ind["h4_not_strong_bear"], dtype=bool)
            )
            sig_s = (
                base
                & sess_ok
                & valid
                & ext_s
                & (c < o)
                & (ibs <= 0.45)
                & np.asarray(ind["h4_not_strong_bull"], dtype=bool)
            )
            el = (np.isfinite(e20) & (c >= e20)).astype(np.uint8)
            ex_s = (np.isfinite(e20) & (c <= e20)).astype(np.uint8)
        else:
            sig_l = (
                base
                & sess_ok
                & valid
                & vc_done
                & np.isfinite(vc_ret)
                & (vc_ret >= ret_th)
                & (c > o)
                & (ibs >= 0.54)
                & np.asarray(ind["h4_bull"], dtype=bool)
            )
            sig_s = (
                base
                & sess_ok
                & valid
                & vc_done
                & np.isfinite(vc_ret)
                & (vc_ret <= -ret_th)
                & (c < o)
                & (ibs <= 0.46)
                & np.asarray(ind["h4_bear"], dtype=bool)
            )
            el = (np.isfinite(e20) & (c < e20)).astype(np.uint8)
            ex_s = (np.isfinite(e20) & (c > e20)).astype(np.uint8)

    return sig_l, sig_s, el, ex_s


_SIGNAL_MAP = {
    "NX_01": _signals_nx01,
    "NX_02": _signals_nx02,
    "NX_03": _signals_nx03,
}


def compute_fam_nontime_bars_signals(
    fam: str,
    ind: Dict[str, Any],
    params: Dict[str, Any],
    base_ok: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute strictly causal `(sig_l, sig_s, el, ex_s)` for `NX_01..NX_03`."""
    return dispatch_family_signals(fam, ind, params, base_ok, _SIGNAL_MAP)


__all__ = [
    "FAM_NONTIME_BARS_NAMES",
    "build_fam_nontime_bars_grid",
    "precompute_fam_nontime_bars_indicators",
    "compute_fam_nontime_bars_signals",
]
