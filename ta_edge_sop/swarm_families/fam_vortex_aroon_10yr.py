#!/usr/bin/env python3
"""
Vortex, Aroon & Linear-Regression Channel Regime Families (`PX_01..PX_03`)
==========================================================================
All-pair M60-M480 strictly-causal strategy families (`144` total configs) built
exclusively on reusable primitives from `ta_edge_sop.lib` with `roll_flat = -1`,
`atr_max = 1.80`, and zero sub-spread clipping:
  - `PX_01` (`VORTEX_VI_CROSS_CHOP_EXPANSION`, 48 configs):
      Uses `vortex(h, l, c, p)` (`vi_plus` / `vi_minus` crossovers) emerging from
      prior `choppiness_index` compression (`max_past_8 >= chop_th` & falling
      choppiness) aligned with `h4_bull` / `h4_bear`.
  - `PX_02` (`AROON_TREND_IGNITION_RETEST`, 48 configs):
      Uses `aroon(h, l, p)` (`aroon_up` / `aroon_dn` / `aroon_osc`) strong trend
      ignition paired with pullback retests near `ema(c, 20)` and `ibs`.
  - `PX_03` (`LINREG_CHANNEL_R2_BREAK_AND_FADE`, 48 configs):
      Uses `linreg_channel(c, p, k)` in two parameter modes (`fade`: low `r2`
      outer-band mean reversion back to `mid`; `break`: high `r2` channel
      continuation aligned with `mid` slope and `h4_not_strong_*`).
"""
from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

from ta_edge_sop.lib import (
    HTF_REGIME_KEYS,
    aroon,
    atr,
    calc_ibs,
    cartesian_grid,
    choppiness_index,
    dispatch_family_signals,
    ema,
    ensure_base_ind,
    linreg_channel,
    session_mask,
    shift_past,
    vortex,
)

FAM_VORTEX_AROON_NAMES: Dict[str, str] = {
    "PX_01": "VORTEX_VI_CROSS_CHOP_EXPANSION",
    "PX_02": "AROON_TREND_IGNITION_RETEST",
    "PX_03": "LINREG_CHANNEL_R2_BREAK_AND_FADE",
}

_PX1_VI_PERIODS: Tuple[int, ...] = (14, 21, 28)
_PX2_AROON_PERIODS: Tuple[int, ...] = (14, 20, 28)
_PX3_LR_PERIODS: Tuple[int, ...] = (14, 28)
_PX3_FADE_K: Tuple[float, ...] = (0.8, 1.1)
_PX3_BREAK_K: Tuple[float, ...] = (0.8, 1.1)

_SWING_EXITS: Tuple[Tuple[str, float, float, int], ...] = (
    ("chandelier_22", 1.7, 4.2, 40),
    ("be_ratchet", 1.6, 3.8, 36),
    ("tp_time", 1.9, 4.8, 50),
    ("ind_exit", 1.7, 4.0, 38),
)
_PX3_FADE_EXITS: Tuple[Tuple[str, float, float, int], ...] = (
    ("tp_time", 1.6, 3.4, 28),
    ("be_ratchet", 1.6, 3.6, 32),
    ("ind_exit", 1.7, 3.8, 34),
)
_PX3_BREAK_EXITS: Tuple[Tuple[str, float, float, int], ...] = (
    ("chandelier_22", 1.7, 4.2, 40),
    ("be_ratchet", 1.7, 4.0, 36),
    ("ind_exit", 1.8, 4.4, 42),
)


def _expand_exit_grid(
    exits: Tuple[Tuple[str, float, float, int], ...],
    **axes: Sequence[Any],
) -> List[Dict[str, Any]]:
    """Build flat parameter dicts by crossing `axes` with exit tuples."""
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


def build_fam_vortex_aroon_grid(fam: str) -> List[Dict[str, Any]]:
    """Build parameter grids for `PX_01` (48), `PX_02` (48), and `PX_03` (48)."""
    code = str(fam).upper()
    if code == "PX_01":
        return _expand_exit_grid(
            _SWING_EXITS,
            vi_p=_PX1_VI_PERIODS,
            chop_th=(42.0, 50.0),
            sess=("all_clean", "lon_ny"),
        )
    if code == "PX_02":
        return _expand_exit_grid(
            _SWING_EXITS,
            aroon_p=_PX2_AROON_PERIODS,
            osc_th=(35.0, 55.0),
            sess=("all_clean", "lon_ny"),
        )
    if code == "PX_03":
        fade_grid = _expand_exit_grid(
            _PX3_FADE_EXITS,
            mode=("fade",),
            lr_p=_PX3_LR_PERIODS,
            lr_k=_PX3_FADE_K,
            r2_th=(0.40, 0.52),
        )
        break_grid = _expand_exit_grid(
            _PX3_BREAK_EXITS,
            mode=("break",),
            lr_p=_PX3_LR_PERIODS,
            lr_k=_PX3_BREAK_K,
            r2_th=(0.48, 0.62),
        )
        return fade_grid + break_grid
    return []


def _safe_atr14(ind: Dict[str, Any]) -> np.ndarray:
    """Return causal ATR(14) floored safely while preserving leading NaNs."""
    if "atr14" in ind:
        a = np.asarray(ind["atr14"], dtype=np.float64)
    else:
        a = atr(ind["h"], ind["l"], ind["c"], 14)
    return np.where(np.isfinite(a), np.maximum(a, 1e-12), np.nan)


def _prior_chop_max8(pchop: np.ndarray) -> np.ndarray:
    """Strictly causal trailing 8-bar max of shifted `choppiness_index`."""
    return pd.Series(pchop, dtype=np.float64).rolling(8, min_periods=3).max().to_numpy(np.float64)


def _recent_cross_12(cross_flag: np.ndarray) -> np.ndarray:
    """True if `cross_flag` occurred within the current or prior 11 bars (strictly causal)."""
    return pd.Series(cross_flag.astype(np.float64), dtype=np.float64).rolling(12, min_periods=1).max().to_numpy(np.float64) > 0.5


def _shift_bool_prev(arr: np.ndarray) -> np.ndarray:
    """Strictly causal 1-bar lag of boolean array with `False` at index `0`."""
    out = np.zeros(len(arr), dtype=bool)
    if len(arr) > 1:
        out[1:] = arr[:-1]
    return out


def _precompute_px01(ctx: Dict[str, Any], ind: Dict[str, Any]) -> None:
    h, l, c = ind["h"], ind["l"], ind["c"]
    chop14 = choppiness_index(h, l, c, 14)
    pchop = shift_past(chop14, 1)
    ind["px1_chop14"] = chop14
    ind["px1_pchop"] = pchop
    ind["px1_chop_max8"] = _prior_chop_max8(pchop)
    for vp in _PX1_VI_PERIODS:
        vip, vim = vortex(h, l, c, vp)
        ind[f"px1_vip_{vp}"] = vip
        ind[f"px1_vim_{vp}"] = vim
        ind[f"px1_pvip_{vp}"] = shift_past(vip, 1)
        ind[f"px1_pvim_{vp}"] = shift_past(vim, 1)


def _precompute_px02(ctx: Dict[str, Any], ind: Dict[str, Any]) -> None:
    h, l, c = ind["h"], ind["l"], ind["c"]
    e20 = ema(c, 20)
    ind["px2_e20"] = e20
    ind["px2_pe20"] = shift_past(e20, 1)
    ind["px2_pl"] = shift_past(l, 1)
    ind["px2_ph"] = shift_past(h, 1)
    for ap in _PX2_AROON_PERIODS:
        up, dn, osc = aroon(h, l, ap)
        ind[f"px2_up_{ap}"] = up
        ind[f"px2_dn_{ap}"] = dn
        ind[f"px2_osc_{ap}"] = osc
        ind[f"px2_posc_{ap}"] = shift_past(osc, 1)


def _precompute_px03(ctx: Dict[str, Any], ind: Dict[str, Any]) -> None:
    c = ind["c"]
    ind["px3_pc"] = shift_past(c, 1)
    all_k = tuple(sorted(set(_PX3_FADE_K + _PX3_BREAK_K)))
    for lp in _PX3_LR_PERIODS:
        for lk in all_k:
            tag = f"{lp}_{lk:.1f}"
            mid, upper, lower, r2 = linreg_channel(c, lp, lk)
            ind[f"px3_mid_{tag}"] = mid
            ind[f"px3_pmid_{tag}"] = shift_past(mid, 1)
            ind[f"px3_up_{tag}"] = upper
            ind[f"px3_pup_{tag}"] = shift_past(upper, 1)
            ind[f"px3_lo_{tag}"] = lower
            ind[f"px3_plo_{tag}"] = shift_past(lower, 1)
            ind[f"px3_r2_{tag}"] = r2
            ind[f"px3_pr2_{tag}"] = shift_past(r2, 1)


_PRECOMPUTE_MAP = {
    "PX_01": _precompute_px01,
    "PX_02": _precompute_px02,
    "PX_03": _precompute_px03,
}


def precompute_fam_vortex_aroon_indicators(
    fam: str,
    ctx: Dict[str, Any],
    ind: Dict[str, Any],
) -> Dict[str, Any]:
    """Precompute strictly causal `PX_01..PX_03` indicators onto `ind` and return `ind`."""
    code = str(fam).upper()
    ensure_base_ind(ctx, ind, htf_keys=HTF_REGIME_KEYS)
    if int(ind["n"]) == 0 or len(ind["c"]) == 0:
        return ind
    fn = _PRECOMPUTE_MAP.get(code)
    if fn is not None:
        fn(ctx, ind)
    return ind


def _signals_px01(
    ind: Dict[str, Any],
    params: Dict[str, Any],
    base: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate `PX_01` Vortex crossover + choppiness expansion signals."""
    o = np.asarray(ind["o"], dtype=np.float64)
    h = np.asarray(ind["h"], dtype=np.float64)
    l = np.asarray(ind["l"], dtype=np.float64)
    c = np.asarray(ind["c"], dtype=np.float64)
    ibs = np.asarray(ind["ibs"], dtype=np.float64) if "ibs" in ind else calc_ibs(h, l, c)
    sess_ok = session_mask(np.asarray(ind["o_hr"], dtype=np.int8), str(params.get("sess", "all_clean")))

    vp = int(params.get("vi_p", 14))
    chop_th = float(params.get("chop_th", 46.0))

    if "px1_chop14" in ind:
        chop14 = np.asarray(ind["px1_chop14"], dtype=np.float64)
        pchop = np.asarray(ind["px1_pchop"], dtype=np.float64)
        chop_max8 = np.asarray(ind["px1_chop_max8"], dtype=np.float64)
    else:
        chop14 = choppiness_index(h, l, c, 14)
        pchop = shift_past(chop14, 1)
        chop_max8 = _prior_chop_max8(pchop)

    if f"px1_vip_{vp}" in ind:
        vip = np.asarray(ind[f"px1_vip_{vp}"], dtype=np.float64)
        vim = np.asarray(ind[f"px1_vim_{vp}"], dtype=np.float64)
        pvip = np.asarray(ind[f"px1_pvip_{vp}"], dtype=np.float64)
        pvim = np.asarray(ind[f"px1_pvim_{vp}"], dtype=np.float64)
    else:
        vip, vim = vortex(h, l, c, vp)
        pvip = shift_past(vip, 1)
        pvim = shift_past(vim, 1)

    h4_bull = np.asarray(ind["h4_bull"], dtype=bool)
    h4_bear = np.asarray(ind["h4_bear"], dtype=bool)
    ph4_bull = _shift_bool_prev(h4_bull)
    ph4_bear = _shift_bool_prev(h4_bear)

    with np.errstate(invalid="ignore"):
        valid = (
            np.isfinite(vip)
            & np.isfinite(vim)
            & np.isfinite(pvip)
            & np.isfinite(pvim)
            & np.isfinite(chop14)
            & np.isfinite(pchop)
            & np.isfinite(chop_max8)
            & np.isfinite(ibs)
        )
        cross_l = valid & (pvip <= pvim) & (vip > vim)
        cross_s = valid & (pvip >= pvim) & (vip < vim)
        recent_l = _recent_cross_12(cross_l)
        recent_s = _recent_cross_12(cross_s)

        chop_exp = valid & (chop_max8 >= chop_th) & (chop14 < pchop)
        # Fire on fresh Vortex cross during chop expansion OR when H4 regime confirms a recent Vortex cross
        trig_l = cross_l | (recent_l & (vip > vim) & h4_bull & (~ph4_bull))
        trig_s = cross_s | (recent_s & (vip < vim) & h4_bear & (~ph4_bear))

        sig_l = (
            base
            & sess_ok
            & chop_exp
            & trig_l
            & (c > o)
            & (ibs >= 0.52)
            & h4_bull
        )
        sig_s = (
            base
            & sess_ok
            & chop_exp
            & trig_s
            & (c < o)
            & (ibs <= 0.48)
            & h4_bear
        )
        el = (np.isfinite(vip) & np.isfinite(vim) & (vip < vim)).astype(np.uint8)
        ex_s = (np.isfinite(vip) & np.isfinite(vim) & (vip > vim)).astype(np.uint8)
    return sig_l, sig_s, el, ex_s


def _signals_px02(
    ind: Dict[str, Any],
    params: Dict[str, Any],
    base: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate `PX_02` Aroon trend ignition + EMA pullback retest signals."""
    o = np.asarray(ind["o"], dtype=np.float64)
    h = np.asarray(ind["h"], dtype=np.float64)
    l = np.asarray(ind["l"], dtype=np.float64)
    c = np.asarray(ind["c"], dtype=np.float64)
    ibs = np.asarray(ind["ibs"], dtype=np.float64) if "ibs" in ind else calc_ibs(h, l, c)
    atr_safe = _safe_atr14(ind)
    sess_ok = session_mask(np.asarray(ind["o_hr"], dtype=np.int8), str(params.get("sess", "all_clean")))

    ap = int(params.get("aroon_p", 20))
    osc_th = float(params.get("osc_th", 40.0))

    e20 = np.asarray(ind["px2_e20"], dtype=np.float64) if "px2_e20" in ind else ema(c, 20)
    pe20 = np.asarray(ind["px2_pe20"], dtype=np.float64) if "px2_pe20" in ind else shift_past(e20, 1)
    pl = np.asarray(ind["px2_pl"], dtype=np.float64) if "px2_pl" in ind else shift_past(l, 1)
    ph = np.asarray(ind["px2_ph"], dtype=np.float64) if "px2_ph" in ind else shift_past(h, 1)

    if f"px2_up_{ap}" in ind:
        up = np.asarray(ind[f"px2_up_{ap}"], dtype=np.float64)
        dn = np.asarray(ind[f"px2_dn_{ap}"], dtype=np.float64)
        osc = np.asarray(ind[f"px2_osc_{ap}"], dtype=np.float64)
        posc = np.asarray(ind[f"px2_posc_{ap}"], dtype=np.float64)
    else:
        up, dn, osc = aroon(h, l, ap)
        posc = shift_past(osc, 1)

    with np.errstate(invalid="ignore"):
        valid = (
            np.isfinite(up)
            & np.isfinite(dn)
            & np.isfinite(osc)
            & np.isfinite(posc)
            & np.isfinite(e20)
            & np.isfinite(atr_safe)
            & np.isfinite(ibs)
        )
        retest_l = (l <= e20 + 0.65 * atr_safe) | (
            np.isfinite(pl) & np.isfinite(pe20) & (pl <= pe20 + 0.65 * atr_safe)
        )
        retest_s = (h >= e20 - 0.65 * atr_safe) | (
            np.isfinite(ph) & np.isfinite(pe20) & (ph >= pe20 - 0.65 * atr_safe)
        )
        ign_l = (posc < osc_th) & (osc >= osc_th)
        ign_s = (posc > -osc_th) & (osc <= -osc_th)

        sig_l = (
            base
            & sess_ok
            & valid
            & (up >= 75.0)
            & (osc >= osc_th)
            & (retest_l | ign_l)
            & (c > e20)
            & (c > o)
            & (ibs >= 0.54)
            & np.asarray(ind["h4_not_strong_bear"], dtype=bool)
        )
        sig_s = (
            base
            & sess_ok
            & valid
            & (dn >= 75.0)
            & (osc <= -osc_th)
            & (retest_s | ign_s)
            & (c < e20)
            & (c < o)
            & (ibs <= 0.46)
            & np.asarray(ind["h4_not_strong_bull"], dtype=bool)
        )
        el = (np.isfinite(osc) & (osc <= 0.0)).astype(np.uint8)
        ex_s = (np.isfinite(osc) & (osc >= 0.0)).astype(np.uint8)
    return sig_l, sig_s, el, ex_s


def _signals_px03(
    ind: Dict[str, Any],
    params: Dict[str, Any],
    base: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate `PX_03` dual-mode linear regression channel (`fade` / `break`) signals."""
    o = np.asarray(ind["o"], dtype=np.float64)
    h = np.asarray(ind["h"], dtype=np.float64)
    l = np.asarray(ind["l"], dtype=np.float64)
    c = np.asarray(ind["c"], dtype=np.float64)
    ibs = np.asarray(ind["ibs"], dtype=np.float64) if "ibs" in ind else calc_ibs(h, l, c)
    sess_ok = session_mask(np.asarray(ind["o_hr"], dtype=np.int8), str(params.get("sess", "all_clean")))

    mode = str(params.get("mode", "fade")).strip().lower()
    lp = int(params.get("lr_p", 14))
    lk = float(params.get("lr_k", 0.8))
    r2_th = float(params.get("r2_th", 0.45 if mode == "fade" else 0.55))
    tag = f"{lp}_{lk:.1f}"

    pc = np.asarray(ind["px3_pc"], dtype=np.float64) if "px3_pc" in ind else shift_past(c, 1)
    if f"px3_mid_{tag}" in ind:
        mid = np.asarray(ind[f"px3_mid_{tag}"], dtype=np.float64)
        pmid = np.asarray(ind[f"px3_pmid_{tag}"], dtype=np.float64)
        upper = np.asarray(ind[f"px3_up_{tag}"], dtype=np.float64)
        pupper = np.asarray(ind[f"px3_pup_{tag}"], dtype=np.float64)
        lower = np.asarray(ind[f"px3_lo_{tag}"], dtype=np.float64)
        plower = np.asarray(ind[f"px3_plo_{tag}"], dtype=np.float64)
        r2 = np.asarray(ind[f"px3_r2_{tag}"], dtype=np.float64)
        pr2 = np.asarray(ind[f"px3_pr2_{tag}"], dtype=np.float64)
    else:
        mid, upper, lower, r2 = linreg_channel(c, lp, lk)
        pmid = shift_past(mid, 1)
        pupper = shift_past(upper, 1)
        plower = shift_past(lower, 1)
        pr2 = shift_past(r2, 1)

    with np.errstate(invalid="ignore"):
        valid = (
            np.isfinite(mid)
            & np.isfinite(pmid)
            & np.isfinite(upper)
            & np.isfinite(pupper)
            & np.isfinite(lower)
            & np.isfinite(plower)
            & np.isfinite(r2)
            & np.isfinite(pr2)
            & np.isfinite(pc)
            & np.isfinite(ibs)
        )
        if mode == "break":
            r2_ok = valid & (r2 >= r2_th)
            sig_l = (
                base
                & sess_ok
                & r2_ok
                & ((pc <= pupper) | (pr2 < r2_th))
                & (c > upper)
                & (mid > pmid)
                & (c > o)
                & (ibs >= 0.52)
                & np.asarray(ind["h4_not_strong_bear"], dtype=bool)
            )
            sig_s = (
                base
                & sess_ok
                & r2_ok
                & ((pc >= plower) | (pr2 < r2_th))
                & (c < lower)
                & (mid < pmid)
                & (c < o)
                & (ibs <= 0.48)
                & np.asarray(ind["h4_not_strong_bull"], dtype=bool)
            )
            el = (np.isfinite(mid) & (c < mid)).astype(np.uint8)
            ex_s = (np.isfinite(mid) & (c > mid)).astype(np.uint8)
            return sig_l, sig_s, el, ex_s

        r2_ok = valid & (r2 <= r2_th)
        sig_l = (
            base
            & sess_ok
            & r2_ok
            & ((pc <= plower) | (l <= lower))
            & (c > lower)
            & (c <= mid + 0.20 * (mid - lower))
            & (c > o)
            & (ibs >= 0.52)
            & np.asarray(ind["h4_not_strong_bear"], dtype=bool)
        )
        sig_s = (
            base
            & sess_ok
            & r2_ok
            & ((pc >= pupper) | (h >= upper))
            & (c < upper)
            & (c >= mid - 0.20 * (upper - mid))
            & (c < o)
            & (ibs <= 0.48)
            & np.asarray(ind["h4_not_strong_bull"], dtype=bool)
        )
        el = (np.isfinite(mid) & (c >= mid)).astype(np.uint8)
        ex_s = (np.isfinite(mid) & (c <= mid)).astype(np.uint8)
    return sig_l, sig_s, el, ex_s


_SIGNAL_MAP = {
    "PX_01": _signals_px01,
    "PX_02": _signals_px02,
    "PX_03": _signals_px03,
}


def compute_fam_vortex_aroon_signals(
    fam: str,
    ind: Dict[str, Any],
    params: Dict[str, Any],
    base_ok: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute strictly causal `(sig_l, sig_s, el, ex_s)` for `PX_01..PX_03`."""
    return dispatch_family_signals(fam, ind, params, base_ok, _SIGNAL_MAP)


__all__ = [
    "FAM_VORTEX_AROON_NAMES",
    "build_fam_vortex_aroon_grid",
    "precompute_fam_vortex_aroon_indicators",
    "compute_fam_vortex_aroon_signals",
]
