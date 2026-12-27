#!/usr/bin/env python3
"""
Asymmetric One-Way TA Strictly-Causal Families (`YX_01..YX_03`)
=================================================================
All-pair M60-M240 strategy families (`144` total configs) built exclusively on
reusable strictly-causal primitives from `ta_edge_sop.lib` with `roll_flat = -1`,
`atr_max = 1.80`, explicit `side=("long_only", "short_only")` filtering via
`apply_side_filter(...)`, and zero sub-spread clipping:
  - `YX_01` (`ASYM_KAMA_VORTEX_ONE_WAY_TREND`, 48 configs):
      Uses `kama` + `vortex` directional crossovers filtered to `long_only` /
      `short_only` with runner exits (`chandelier_22`, `be_ratchet`, `tp_time`,
      `prog_lock = 1`).
  - `YX_02` (`ASYM_AVWAP_FISHER_ONE_WAY_PULLBACK`, 48 configs):
      Uses `anchored_vwap_weekly` pullback zone + `ehlers_fisher` hook reversals
      filtered to `long_only` / `short_only`.
  - `YX_03` (`ASYM_RENKO_LINREG_ONE_WAY_SWING`, 48 configs):
      Uses `causal_atr_renko` brick advances + `linreg_channel` slope & `r2`
      trend-quality swing entries filtered to `long_only` / `short_only` with
      runner exits (`prog_lock = 1`).
"""
from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from ta_edge_sop.lib import (
    HTF_REGIME_KEYS,
    anchored_vwap_weekly,
    apply_side_filter,
    atr,
    calc_ibs,
    cartesian_grid,
    causal_atr_renko,
    dispatch_family_signals,
    ehlers_fisher,
    ensure_base_ind,
    kama,
    linreg_channel,
    linreg_slope,
    resolve_c_dow,
    resolve_ts_ms,
    resolve_vol,
    session_mask,
    shift_past,
    vortex,
)

FAM_ASYMMETRIC_TA_NAMES: Dict[str, str] = {
    "YX_01": "ASYM_KAMA_VORTEX_ONE_WAY_TREND",
    "YX_02": "ASYM_AVWAP_FISHER_ONE_WAY_PULLBACK",
    "YX_03": "ASYM_RENKO_LINREG_ONE_WAY_SWING",
}

_YX1_KAMA_ERS: Tuple[int, ...] = (10, 16)
_YX1_VORTEX_PS: Tuple[int, ...] = (14, 21)
_YX2_FISHER_PS: Tuple[int, ...] = (8, 13)
_YX3_BRICK_MULTS: Tuple[float, ...] = (0.80, 1.15)
_YX3_LR_PERIODS: Tuple[int, ...] = (20, 32)


def _expand_exit_grid(
    exits: Tuple[Tuple[str, float, float, int], ...],
    prog_lock: int = 0,
    **axes: Sequence[Any],
) -> List[Dict[str, Any]]:
    """Build flat parameter dicts by crossing `axes` with exit tuples and `prog_lock`."""
    grid: List[Dict[str, Any]] = []
    for row in cartesian_grid(**axes, _exit=exits):
        ex_m, sl_m, tp_m, mh = row.pop("_exit")
        row["exit_mode"] = ex_m
        row["sl_m"] = sl_m
        row["tp_m"] = tp_m
        row["max_hold"] = mh
        row["atr_max"] = 1.80
        row["roll_flat"] = -1
        if prog_lock:
            row["prog_lock"] = int(prog_lock)
        grid.append(row)
    return grid


def build_fam_asymmetric_ta_grid(fam: str) -> List[Dict[str, Any]]:
    """Build parameter grids for `YX_01` (48), `YX_02` (48), and `YX_03` (48)."""
    code = str(fam).upper()
    if code == "YX_01":
        return _expand_exit_grid(
            (
                ("chandelier_22", 1.7, 4.4, 42),
                ("be_ratchet", 1.7, 4.0, 38),
                ("tp_time", 1.9, 4.8, 50),
            ),
            prog_lock=1,
            side=("long_only", "short_only"),
            er_p=_YX1_KAMA_ERS,
            vp=_YX1_VORTEX_PS,
            vi_th=(0.06, 0.16),
        )
    if code == "YX_02":
        return _expand_exit_grid(
            (
                ("be_ratchet", 1.6, 3.6, 32),
                ("tp_time", 1.7, 3.8, 34),
                ("ind_exit", 1.5, 3.2, 26),
            ),
            prog_lock=0,
            side=("long_only", "short_only"),
            fish_p=_YX2_FISHER_PS,
            fish_th=(0.45, 1.00),
            sess=("all_clean", "lon_ny"),
        )
    if code == "YX_03":
        return _expand_exit_grid(
            (
                ("chandelier_22", 1.7, 4.4, 44),
                ("be_ratchet", 1.7, 4.0, 38),
                ("tp_time", 2.0, 5.0, 52),
            ),
            prog_lock=1,
            side=("long_only", "short_only"),
            brick_mult=_YX3_BRICK_MULTS,
            lr_p=_YX3_LR_PERIODS,
            r2_min=(0.20, 0.38),
        )
    return []


def _safe_atr14(ind: Dict[str, Any]) -> np.ndarray:
    """Return `atr14` floored safely while preserving leading NaN warmup."""
    a = np.asarray(ind["atr14"], dtype=np.float64) if "atr14" in ind else atr(ind["h"], ind["l"], ind["c"], 14)
    return np.where(np.isfinite(a), np.maximum(a, 1e-12), np.nan)


def _precompute_yx01(ctx: Dict[str, Any], ind: Dict[str, Any]) -> None:
    """Precompute causal KAMA and Vortex arrays for `YX_01`."""
    h, l, c = ind["h"], ind["l"], ind["c"]
    ind["yx1_pc"] = shift_past(c, 1)
    for ep in _YX1_KAMA_ERS:
        km = kama(c, er_p=ep, fast=2, slow=30)
        ind[f"yx1_kama_{ep}"] = km
        ind[f"yx1_pkama_{ep}"] = shift_past(km, 1)
    for vp in _YX1_VORTEX_PS:
        vip, vim = vortex(h, l, c, p=vp)
        diff = vip - vim
        ind[f"yx1_vdiff_{vp}"] = diff
        ind[f"yx1_pvdiff_{vp}"] = shift_past(diff, 1)


def _precompute_yx02(ctx: Dict[str, Any], ind: Dict[str, Any]) -> None:
    """Precompute weekly anchored VWAP deviation and Ehlers Fisher arrays for `YX_02`."""
    h, l, c = ind["h"], ind["l"], ind["c"]
    n = int(ind["n"])
    ts_ms = resolve_ts_ms(ctx, ind, n)
    if ts_ms is not None and "cm" not in ind:
        ind["cm"] = ts_ms
    vol = np.asarray(ind["vol"], dtype=np.float64)
    c_dow = np.asarray(ind["c_dow"], dtype=np.int8)

    avwap_w = anchored_vwap_weekly(h, l, c, vol, c_dow, ts_ms)
    atr_safe = _safe_atr14(ind)
    with np.errstate(invalid="ignore", divide="ignore"):
        dev = (c - avwap_w) / atr_safe
    ind["yx2_avwap"] = avwap_w
    ind["yx2_dev"] = dev

    for fp in _YX2_FISHER_PS:
        fish, fish_sig = ehlers_fisher(h, l, p=fp)
        ind[f"yx2_fish_{fp}"] = fish
        ind[f"yx2_fsig_{fp}"] = fish_sig


def _precompute_yx03(ctx: Dict[str, Any], ind: Dict[str, Any]) -> None:
    """Precompute causal ATR Renko states and rolling OLS regression channels for `YX_03`."""
    c = ind["c"]
    atr14 = np.asarray(ind["atr14"], dtype=np.float64)
    for bm in _YX3_BRICK_MULTS:
        tag = f"{bm:.2f}"
        r_dir, r_streak, _, r_flip = causal_atr_renko(c, atr14, bm)
        ind[f"yx3_dir_{tag}"] = r_dir
        ind[f"yx3_streak_{tag}"] = r_streak
        ind[f"yx3_pstreak_{tag}"] = shift_past(r_streak.astype(np.float64), 1)
        ind[f"yx3_flip_{tag}"] = r_flip
    for lp in _YX3_LR_PERIODS:
        mid, upper, lower, r2 = linreg_channel(c, p=lp, k=1.8)
        ind[f"yx3_mid_{lp}"] = mid
        ind[f"yx3_up_{lp}"] = upper
        ind[f"yx3_lo_{lp}"] = lower
        ind[f"yx3_r2_{lp}"] = r2
        ind[f"yx3_slp_{lp}"] = linreg_slope(c, p=lp)


_PRECOMPUTE_MAP = {
    "YX_01": _precompute_yx01,
    "YX_02": _precompute_yx02,
    "YX_03": _precompute_yx03,
}


def precompute_fam_asymmetric_ta_indicators(
    fam: str,
    ctx: Dict[str, Any],
    ind: Dict[str, Any],
) -> Dict[str, Any]:
    """Precompute strictly causal `YX_01..YX_03` indicators onto `ind` and return `ind`."""
    code = str(fam).upper()
    ensure_base_ind(ctx, ind, htf_keys=HTF_REGIME_KEYS)
    if int(ind["n"]) == 0:
        return ind
    fn = _PRECOMPUTE_MAP.get(code)
    if fn is not None:
        fn(ctx, ind)
    return ind


def _signals_yx01(
    ind: Dict[str, Any],
    params: Dict[str, Any],
    base: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate `YX_01` KAMA + Vortex one-way trend signals filtered via `apply_side_filter`."""
    h = np.asarray(ind["h"], dtype=np.float64)
    l = np.asarray(ind["l"], dtype=np.float64)
    c = np.asarray(ind["c"], dtype=np.float64)
    ibs = np.asarray(ind["ibs"], dtype=np.float64) if "ibs" in ind else calc_ibs(h, l, c)

    ep = int(params.get("er_p", 10))
    vp = int(params.get("vp", 14))
    vi_th = float(params.get("vi_th", 0.05))
    side = str(params.get("side", "both"))

    pc = np.asarray(ind["yx1_pc"], dtype=np.float64) if "yx1_pc" in ind else shift_past(c, 1)
    if f"yx1_kama_{ep}" in ind:
        km = np.asarray(ind[f"yx1_kama_{ep}"], dtype=np.float64)
        pkm = np.asarray(ind[f"yx1_pkama_{ep}"], dtype=np.float64)
    else:
        km = kama(c, er_p=ep, fast=2, slow=30)
        pkm = shift_past(km, 1)

    if f"yx1_vdiff_{vp}" in ind:
        vdiff = np.asarray(ind[f"yx1_vdiff_{vp}"], dtype=np.float64)
        pvdiff = np.asarray(ind[f"yx1_pvdiff_{vp}"], dtype=np.float64)
    else:
        vip, vim = vortex(h, l, c, p=vp)
        vdiff = vip - vim
        pvdiff = shift_past(vdiff, 1)

    with np.errstate(invalid="ignore"):
        valid = np.isfinite(km) & np.isfinite(pkm) & np.isfinite(vdiff) & np.isfinite(pvdiff) & np.isfinite(pc) & np.isfinite(ibs)
        cross_l = ((pvdiff < vi_th) & (vdiff >= vi_th)) | ((pc <= pkm) & (c > km) & (vdiff >= vi_th))
        cross_s = ((pvdiff > -vi_th) & (vdiff <= -vi_th)) | ((pc >= pkm) & (c < km) & (vdiff <= -vi_th))
        exp_l = (vdiff >= vi_th) & (vdiff > pvdiff) & np.asarray(ind["h4_bull"], dtype=bool)
        exp_s = (vdiff <= -vi_th) & (vdiff < pvdiff) & np.asarray(ind["h4_bear"], dtype=bool)

        sig_l = (
            base
            & valid
            & (km > pkm)
            & (c > km)
            & (ibs >= 0.54)
            & ((cross_l & np.asarray(ind["h4_not_strong_bear"], dtype=bool)) | exp_l)
        )
        sig_s = (
            base
            & valid
            & (km < pkm)
            & (c < km)
            & (ibs <= 0.46)
            & ((cross_s & np.asarray(ind["h4_not_strong_bull"], dtype=bool)) | exp_s)
        )

    sig_l, sig_s = apply_side_filter(sig_l, sig_s, side)
    el = ((np.isfinite(vdiff) & (vdiff < 0.0)) | (np.isfinite(km) & (c < km))).astype(np.uint8)
    ex_s = ((np.isfinite(vdiff) & (vdiff > 0.0)) | (np.isfinite(km) & (c > km))).astype(np.uint8)
    return sig_l, sig_s, el, ex_s


def _signals_yx02(
    ind: Dict[str, Any],
    params: Dict[str, Any],
    base: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate `YX_02` weekly AVWAP + Ehlers Fisher one-way pullback signals."""
    o = np.asarray(ind["o"], dtype=np.float64)
    h = np.asarray(ind["h"], dtype=np.float64)
    l = np.asarray(ind["l"], dtype=np.float64)
    c = np.asarray(ind["c"], dtype=np.float64)
    n = len(c)
    ibs = np.asarray(ind["ibs"], dtype=np.float64) if "ibs" in ind else calc_ibs(h, l, c)
    sess_ok = session_mask(np.asarray(ind["o_hr"], dtype=np.int8), str(params.get("sess", "all_clean")))

    fp = int(params.get("fish_p", 10))
    fish_th = float(params.get("fish_th", 0.50))
    side = str(params.get("side", "both"))

    if "yx2_avwap" in ind:
        avwap_w = np.asarray(ind["yx2_avwap"], dtype=np.float64)
        dev = np.asarray(ind["yx2_dev"], dtype=np.float64)
    else:
        ts_ms = resolve_ts_ms({}, ind, n)
        c_dow = resolve_c_dow({}, ind, ts_ms, n)
        vol = resolve_vol({}, ind, n)
        avwap_w = anchored_vwap_weekly(h, l, c, vol, c_dow, ts_ms)
        with np.errstate(invalid="ignore", divide="ignore"):
            dev = (c - avwap_w) / _safe_atr14(ind)

    if f"yx2_fish_{fp}" in ind:
        fish = np.asarray(ind[f"yx2_fish_{fp}"], dtype=np.float64)
        fsig = np.asarray(ind[f"yx2_fsig_{fp}"], dtype=np.float64)
    else:
        fish, fsig = ehlers_fisher(h, l, p=fp)

    with np.errstate(invalid="ignore"):
        valid = np.isfinite(avwap_w) & np.isfinite(dev) & np.isfinite(fish) & np.isfinite(fsig) & np.isfinite(ibs)
        sig_l = (
            base
            & sess_ok
            & valid
            & (dev >= -1.80)
            & (dev <= 0.85)
            & (fsig <= -fish_th)
            & (fish > fsig)
            & (c > o)
            & (ibs >= 0.52)
            & np.asarray(ind["h4_not_strong_bear"], dtype=bool)
        )
        sig_s = (
            base
            & sess_ok
            & valid
            & (dev <= 1.80)
            & (dev >= -0.85)
            & (fsig >= fish_th)
            & (fish < fsig)
            & (c < o)
            & (ibs <= 0.48)
            & np.asarray(ind["h4_not_strong_bull"], dtype=bool)
        )

    sig_l, sig_s = apply_side_filter(sig_l, sig_s, side)
    el = (np.isfinite(fish) & (fish >= 1.15)).astype(np.uint8)
    ex_s = (np.isfinite(fish) & (fish <= -1.15)).astype(np.uint8)
    return sig_l, sig_s, el, ex_s


def _signals_yx03(
    ind: Dict[str, Any],
    params: Dict[str, Any],
    base: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate `YX_03` ATR Renko + LinReg channel one-way swing signals."""
    h = np.asarray(ind["h"], dtype=np.float64)
    l = np.asarray(ind["l"], dtype=np.float64)
    c = np.asarray(ind["c"], dtype=np.float64)
    ibs = np.asarray(ind["ibs"], dtype=np.float64) if "ibs" in ind else calc_ibs(h, l, c)
    atr14 = np.asarray(ind["atr14"], dtype=np.float64) if "atr14" in ind else atr(h, l, c, 14)

    bm = float(params.get("brick_mult", 0.80))
    lp = int(params.get("lr_p", 20))
    r2_min = float(params.get("r2_min", 0.25))
    side = str(params.get("side", "both"))
    tag = f"{bm:.2f}"

    if f"yx3_dir_{tag}" in ind:
        r_dir = np.asarray(ind[f"yx3_dir_{tag}"], dtype=np.int8)
        r_streak = np.asarray(ind[f"yx3_streak_{tag}"], dtype=np.int32)
        pstreak = np.asarray(ind[f"yx3_pstreak_{tag}"], dtype=np.float64)
        r_flip = np.asarray(ind[f"yx3_flip_{tag}"], dtype=np.int8)
    else:
        r_dir, r_streak, _, r_flip = causal_atr_renko(c, atr14, bm)
        pstreak = shift_past(r_streak.astype(np.float64), 1)

    if f"yx3_mid_{lp}" in ind:
        mid = np.asarray(ind[f"yx3_mid_{lp}"], dtype=np.float64)
        upper = np.asarray(ind[f"yx3_up_{lp}"], dtype=np.float64)
        lower = np.asarray(ind[f"yx3_lo_{lp}"], dtype=np.float64)
        r2 = np.asarray(ind[f"yx3_r2_{lp}"], dtype=np.float64)
        slp = np.asarray(ind[f"yx3_slp_{lp}"], dtype=np.float64)
    else:
        mid, upper, lower, r2 = linreg_channel(c, p=lp, k=1.8)
        slp = linreg_slope(c, p=lp)

    with np.errstate(invalid="ignore"):
        valid = np.isfinite(mid) & np.isfinite(upper) & np.isfinite(lower) & np.isfinite(r2) & np.isfinite(slp) & np.isfinite(pstreak) & np.isfinite(ibs)
        adv_l = (r_dir == 1) & ((r_flip == 1) | (r_streak > pstreak))
        adv_s = (r_dir == -1) & ((r_flip == -1) | (r_streak < pstreak))

        sig_l = (
            base
            & valid
            & adv_l
            & (slp > 0.0)
            & (r2 >= r2_min)
            & (c > mid)
            & (ibs >= 0.52)
            & np.asarray(ind["h4_bull"], dtype=bool)
        )
        sig_s = (
            base
            & valid
            & adv_s
            & (slp < 0.0)
            & (r2 >= r2_min)
            & (c < mid)
            & (ibs <= 0.48)
            & np.asarray(ind["h4_bear"], dtype=bool)
        )

    sig_l, sig_s = apply_side_filter(sig_l, sig_s, side)
    el = ((r_dir == -1) | (np.isfinite(lower) & (c < lower))).astype(np.uint8)
    ex_s = ((r_dir == 1) | (np.isfinite(upper) & (c > upper))).astype(np.uint8)
    return sig_l, sig_s, el, ex_s


_SIGNAL_MAP = {
    "YX_01": _signals_yx01,
    "YX_02": _signals_yx02,
    "YX_03": _signals_yx03,
}


def compute_fam_asymmetric_ta_signals(
    fam: str,
    ind: Dict[str, Any],
    params: Dict[str, Any],
    base_ok: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute strictly causal `(sig_l, sig_s, el, ex_s)` for `YX_01..YX_03`."""
    return dispatch_family_signals(fam, ind, params, base_ok, _SIGNAL_MAP)


__all__ = [
    "FAM_ASYMMETRIC_TA_NAMES",
    "build_fam_asymmetric_ta_grid",
    "precompute_fam_asymmetric_ta_indicators",
    "compute_fam_asymmetric_ta_signals",
]
