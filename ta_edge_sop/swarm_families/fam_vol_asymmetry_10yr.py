#!/usr/bin/env python3
"""
Volatility-Asymmetry & Persistence Strictly-Causal Families (`VX_01..VX_03`)
============================================================================
All-pair M60-M240 strategy families (`144` total configs) built exclusively on
reusable strictly-causal primitives from `ta_edge_sop.lib` with `roll_flat = -1`,
`atr_max = 1.80`, and zero sub-spread clipping:
  - `VX_01` (`DOWNSIDE_UPSIDE_SEMIVARIANCE_ASYMMETRY`, 48 configs):
      Uses trailing realized semivariance asymmetry `semivariance_ratio(c, window)`
      (`window` in `(24, 48)`) to fade decelerating panic selloffs (`prev_asym >= asym_th`,
      `asym < prev_asym`, `ibs >= 0.58`, `h4_not_strong_bear`) and mirror blowoffs.
  - `VX_02` (`PARKINSON_GARMAN_KLASS_VOL_SQUEEZE_BREAK`, 48 configs):
      Uses `garman_klass_vol(o, h, l, c, 16) / sma(gk16, 64) <= sqz_th` range-vol
      compression paired with high-body (`body_ratio >= 0.55`) shifted Donchian
      breakouts (`don_p` in `(10, 16, 22)`) aligned with `h4_bull` / `h4_bear`.
  - `VX_03` (`AUTOCORR_MOMENTUM_PERSISTENCE_PULLBACK`, 48 configs):
      Uses ATR-normalized macro trend persistence `linreg_slope(c, wl) / atr14`
      (`wl` in `(30, 50)`) + shallow `rsi(5)` pullback toward `ema(c, 21)` with a
      directional resumption bar (`c > o` / `c < o`) and `h4_bull` / `h4_bear`.
"""
from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from ta_edge_sop.lib import (
    HTF_REGIME_KEYS,
    atr,
    body_ratio,
    cartesian_grid,
    dispatch_family_signals,
    donchian_prev,
    ema,
    ensure_base_ind,
    garman_klass_vol,
    linreg_slope,
    rsi,
    semivariance_ratio,
    session_mask,
    shift_past,
    sma,
)

FAM_VOL_ASYMMETRY_NAMES: Dict[str, str] = {
    "VX_01": "DOWNSIDE_UPSIDE_SEMIVARIANCE_ASYMMETRY",
    "VX_02": "PARKINSON_GARMAN_KLASS_VOL_SQUEEZE_BREAK",
    "VX_03": "AUTOCORR_MOMENTUM_PERSISTENCE_PULLBACK",
}

_VX1_WINDOWS: Tuple[int, ...] = (24, 48)
_VX2_DON_PERIODS: Tuple[int, ...] = (10, 16, 22)
_VX3_SLOPE_WINDOWS: Tuple[int, ...] = (30, 50)


def _expand_exit_grid(
    exits: Tuple[Tuple[str, float, float, int], ...],
    **axes: Sequence[Any],
) -> List[Dict[str, Any]]:
    """Builds flat parameter dicts by crossing `axes` with exit tuples."""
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


def build_fam_vol_asymmetry_grid(fam: str) -> List[Dict[str, Any]]:
    """Builds parameter grids for `VX_01` (48), `VX_02` (48), and `VX_03` (48)."""
    code = str(fam).upper()
    if code == "VX_01":
        return _expand_exit_grid(
            (
                ("tp_time", 1.6, 3.4, 28),
                ("be_ratchet", 1.6, 3.6, 32),
                ("ratchet_stale", 1.5, 3.2, 26),
                ("ind_exit", 1.7, 3.8, 36),
            ),
            window=_VX1_WINDOWS,
            asym_th=(0.15, 0.25, 0.35),
            sess=("all_clean", "lon_ny"),
        )
    if code == "VX_02":
        return _expand_exit_grid(
            (
                ("chandelier_22", 1.6, 4.0, 36),
                ("chandelier_22", 2.0, 5.2, 52),
                ("be_ratchet", 1.8, 4.4, 42),
                ("tp_time", 1.8, 4.4, 44),
            ),
            sqz_th=(0.88, 0.96),
            don_p=_VX2_DON_PERIODS,
            sess=("all_clean", "lon_ny"),
        )
    if code == "VX_03":
        return _expand_exit_grid(
            (
                ("chandelier_22", 1.7, 4.2, 38),
                ("be_ratchet", 1.7, 4.0, 36),
                ("tp_time", 2.0, 5.0, 52),
            ),
            wl=_VX3_SLOPE_WINDOWS,
            slope_th=(0.018, 0.035),
            r_th=(42.0, 52.0),
            sess=("all_clean", "lon_ny"),
        )
    return []


def _gk_squeeze_ratio(
    o: np.ndarray,
    h: np.ndarray,
    l: np.ndarray,
    c: np.ndarray,
) -> np.ndarray:
    """Computes causal `garman_klass_vol(..., 16) / sma(gk16, 64)` with zero-guard."""
    gk16 = garman_klass_vol(o, h, l, c, 16)
    gk_sma64 = sma(gk16, 64)
    valid = np.isfinite(gk16) & np.isfinite(gk_sma64) & (gk_sma64 > 0.0)
    return np.where(valid, gk16 / np.maximum(gk_sma64, 1e-12), np.nan)


def _norm_slope(c: np.ndarray, atr14: np.ndarray, wl: int) -> np.ndarray:
    """Computes ATR-normalized causal OLS slope `linreg_slope(c, wl) / atr14`."""
    slp = linreg_slope(c, wl)
    valid = np.isfinite(slp) & np.isfinite(atr14) & (atr14 > 0.0)
    return np.where(valid, slp / np.maximum(atr14, 1e-12), np.nan)


def _precompute_vx01(ctx: Dict[str, Any], ind: Dict[str, Any]) -> None:
    c = ind["c"]
    for win in _VX1_WINDOWS:
        _, _, asym = semivariance_ratio(c, win)
        ind[f"vx1_asym_{win}"] = asym
        ind[f"vx1_pasym_{win}"] = shift_past(asym, 1)


def _precompute_vx02(ctx: Dict[str, Any], ind: Dict[str, Any]) -> None:
    o, h, l, c = ind["o"], ind["h"], ind["l"], ind["c"]
    ind["vx2_gk_ratio"] = _gk_squeeze_ratio(o, h, l, c)
    ind["vx2_br"] = body_ratio(o, h, l, c)
    ind["vx2_pc"] = shift_past(c, 1)
    ind["vx2_e21"] = ema(c, 21)
    for dp in _VX2_DON_PERIODS:
        dh, dl = donchian_prev(h, l, dp)
        ind[f"vx2_dh_{dp}"] = dh
        ind[f"vx2_dl_{dp}"] = dl


def _precompute_vx03(ctx: Dict[str, Any], ind: Dict[str, Any]) -> None:
    h, l, c = ind["h"], ind["l"], ind["c"]
    atr14 = np.asarray(ind["atr14"], dtype=np.float64)
    for wl in _VX3_SLOPE_WINDOWS:
        ind[f"vx3_slp_{wl}"] = _norm_slope(c, atr14, wl)
    r5 = rsi(c, 5)
    e21 = ema(c, 21)
    ind["vx3_r5"] = r5
    ind["vx3_pr5"] = shift_past(r5, 1)
    ind["vx3_e21"] = e21
    ind["vx3_pe21"] = shift_past(e21, 1)
    ind["vx3_pl"] = shift_past(l, 1)
    ind["vx3_ph"] = shift_past(h, 1)


_PRECOMPUTE_MAP = {
    "VX_01": _precompute_vx01,
    "VX_02": _precompute_vx02,
    "VX_03": _precompute_vx03,
}


def precompute_fam_vol_asymmetry_indicators(
    fam: str,
    ctx: Dict[str, Any],
    ind: Dict[str, Any],
) -> Dict[str, Any]:
    """Precomputes strictly causal `VX_01..VX_03` indicators onto `ind` and returns `ind`."""
    code = str(fam).upper()
    ensure_base_ind(ctx, ind, htf_keys=HTF_REGIME_KEYS)
    if int(ind["n"]) == 0:
        return ind
    fn = _PRECOMPUTE_MAP.get(code)
    if fn is not None:
        fn(ctx, ind)
    return ind


def _signals_vx01(
    ind: Dict[str, Any],
    params: Dict[str, Any],
    base: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    c = np.asarray(ind["c"], dtype=np.float64)
    ibs = np.asarray(ind["ibs"], dtype=np.float64)
    sess_ok = session_mask(np.asarray(ind["o_hr"], dtype=np.int8), str(params.get("sess", "all_clean")))

    win = int(params.get("window", params.get("win", 24)))
    asym_th = float(params["asym_th"])

    if f"vx1_asym_{win}" in ind and f"vx1_pasym_{win}" in ind:
        asym = np.asarray(ind[f"vx1_asym_{win}"], dtype=np.float64)
        pasym = np.asarray(ind[f"vx1_pasym_{win}"], dtype=np.float64)
    else:
        _, _, asym = semivariance_ratio(c, win)
        pasym = shift_past(asym, 1)

    valid = np.isfinite(asym) & np.isfinite(pasym) & np.isfinite(ibs)
    sig_l = (
        base
        & sess_ok
        & valid
        & (pasym >= asym_th)
        & (asym < pasym)
        & (ibs >= 0.58)
        & ind["h4_not_strong_bear"]
    )
    sig_s = (
        base
        & sess_ok
        & valid
        & (pasym <= -asym_th)
        & (asym > pasym)
        & (ibs <= 0.42)
        & ind["h4_not_strong_bull"]
    )
    el = (np.isfinite(asym) & (asym <= 0.0)).astype(np.uint8)
    ex_s = (np.isfinite(asym) & (asym >= 0.0)).astype(np.uint8)
    return sig_l, sig_s, el, ex_s


def _signals_vx02(
    ind: Dict[str, Any],
    params: Dict[str, Any],
    base: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    o = np.asarray(ind["o"], dtype=np.float64)
    h = np.asarray(ind["h"], dtype=np.float64)
    l = np.asarray(ind["l"], dtype=np.float64)
    c = np.asarray(ind["c"], dtype=np.float64)
    sess_ok = session_mask(np.asarray(ind["o_hr"], dtype=np.int8), str(params.get("sess", "all_clean")))

    sqz_th = float(params["sqz_th"])
    dp = int(params.get("don_p", params.get("dp", 18)))

    gk_ratio = (
        np.asarray(ind["vx2_gk_ratio"], dtype=np.float64)
        if "vx2_gk_ratio" in ind
        else _gk_squeeze_ratio(o, h, l, c)
    )
    br = (
        np.asarray(ind["vx2_br"], dtype=np.float64)
        if "vx2_br" in ind
        else body_ratio(o, h, l, c)
    )
    pc = np.asarray(ind["vx2_pc"], dtype=np.float64) if "vx2_pc" in ind else shift_past(c, 1)
    e21 = np.asarray(ind["vx2_e21"], dtype=np.float64) if "vx2_e21" in ind else ema(c, 21)

    if f"vx2_dh_{dp}" in ind and f"vx2_dl_{dp}" in ind:
        dh = np.asarray(ind[f"vx2_dh_{dp}"], dtype=np.float64)
        dl = np.asarray(ind[f"vx2_dl_{dp}"], dtype=np.float64)
    else:
        dh, dl = donchian_prev(h, l, dp)

    sqz_ok = np.isfinite(gk_ratio) & (gk_ratio <= sqz_th)
    body_ok = np.isfinite(br) & (br >= 0.55)
    sig_l = (
        base
        & sess_ok
        & sqz_ok
        & body_ok
        & np.isfinite(dh)
        & np.isfinite(pc)
        & (pc <= dh)
        & (c > dh)
        & (c > o)
        & ind["h4_bull"]
    )
    sig_s = (
        base
        & sess_ok
        & sqz_ok
        & body_ok
        & np.isfinite(dl)
        & np.isfinite(pc)
        & (pc >= dl)
        & (c < dl)
        & (c < o)
        & ind["h4_bear"]
    )
    el = (np.isfinite(e21) & (c < e21)).astype(np.uint8)
    ex_s = (np.isfinite(e21) & (c > e21)).astype(np.uint8)
    return sig_l, sig_s, el, ex_s


def _signals_vx03(
    ind: Dict[str, Any],
    params: Dict[str, Any],
    base: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    o = np.asarray(ind["o"], dtype=np.float64)
    h = np.asarray(ind["h"], dtype=np.float64)
    l = np.asarray(ind["l"], dtype=np.float64)
    c = np.asarray(ind["c"], dtype=np.float64)
    atr14 = np.asarray(ind["atr14"], dtype=np.float64) if "atr14" in ind else atr(h, l, c, 14)
    sess_ok = session_mask(np.asarray(ind["o_hr"], dtype=np.int8), str(params.get("sess", "all_clean")))

    wl = int(params.get("wl", 30))
    slope_th = float(params["slope_th"])
    r_th = float(params["r_th"])

    slp_norm = (
        np.asarray(ind[f"vx3_slp_{wl}"], dtype=np.float64)
        if f"vx3_slp_{wl}" in ind
        else _norm_slope(c, atr14, wl)
    )
    r5 = np.asarray(ind["vx3_r5"], dtype=np.float64) if "vx3_r5" in ind else rsi(c, 5)
    pr5 = np.asarray(ind["vx3_pr5"], dtype=np.float64) if "vx3_pr5" in ind else shift_past(r5, 1)
    e21 = np.asarray(ind["vx3_e21"], dtype=np.float64) if "vx3_e21" in ind else ema(c, 21)
    pe21 = np.asarray(ind["vx3_pe21"], dtype=np.float64) if "vx3_pe21" in ind else shift_past(e21, 1)
    pl = np.asarray(ind["vx3_pl"], dtype=np.float64) if "vx3_pl" in ind else shift_past(l, 1)
    ph = np.asarray(ind["vx3_ph"], dtype=np.float64) if "vx3_ph" in ind else shift_past(h, 1)

    valid = (
        np.isfinite(slp_norm)
        & np.isfinite(r5)
        & np.isfinite(pr5)
        & np.isfinite(e21)
        & np.isfinite(atr14)
        & (atr14 > 0.0)
    )
    near_e21_l = (l <= e21 + 1.00 * atr14) | (
        np.isfinite(pl) & np.isfinite(pe21) & (pl <= pe21 + 1.00 * atr14)
    )
    near_e21_s = (h >= e21 - 1.00 * atr14) | (
        np.isfinite(ph) & np.isfinite(pe21) & (ph >= pe21 - 1.00 * atr14)
    )

    sig_l = (
        base
        & sess_ok
        & valid
        & (slp_norm >= slope_th)
        & (pr5 <= r_th)
        & (r5 > pr5)
        & near_e21_l
        & (c >= e21 - 0.25 * atr14)
        & (c > o)
        & ind["h4_bull"]
    )
    sig_s = (
        base
        & sess_ok
        & valid
        & (slp_norm <= -slope_th)
        & (pr5 >= (100.0 - r_th))
        & (r5 < pr5)
        & near_e21_s
        & (c <= e21 + 0.25 * atr14)
        & (c < o)
        & ind["h4_bear"]
    )
    el = (np.isfinite(slp_norm) & (slp_norm <= 0.0)).astype(np.uint8)
    ex_s = (np.isfinite(slp_norm) & (slp_norm >= 0.0)).astype(np.uint8)
    return sig_l, sig_s, el, ex_s


_SIGNAL_MAP = {
    "VX_01": _signals_vx01,
    "VX_02": _signals_vx02,
    "VX_03": _signals_vx03,
}


def compute_fam_vol_asymmetry_signals(
    fam: str,
    ind: Dict[str, Any],
    params: Dict[str, Any],
    base_ok: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Computes strictly causal `(sig_l, sig_s, el, ex_s)` for `VX_01..VX_03`."""
    return dispatch_family_signals(fam, ind, params, base_ok, _SIGNAL_MAP)


__all__ = [
    "FAM_VOL_ASYMMETRY_NAMES",
    "build_fam_vol_asymmetry_grid",
    "precompute_fam_vol_asymmetry_indicators",
    "compute_fam_vol_asymmetry_signals",
]
