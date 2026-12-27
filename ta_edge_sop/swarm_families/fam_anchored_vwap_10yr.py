#!/usr/bin/env python3
"""
Anchored VWAP & Tick-Flow Strictly-Causal Families (`WX_01..WX_03`)
===================================================================
All-pair M60-M240 strategy families (`144` total configs) built exclusively on
reusable strictly-causal primitives from `ta_edge_sop.lib` with `roll_flat = -1`,
`atr_max = 1.80`, and zero sub-spread clipping:
  - `WX_01` (`WEEKLY_AVWAP_BAND_BOUNCE_RECLAIM`, 48 configs):
      Uses causal `anchored_vwap_weekly(h, l, c, vol, c_dow, ts_ms)` and ATR
      deviation bands (`avwap_w +/- band_k * atr14`) to enter sweep-reclaims and
      band bounces confirmed by `c > o`/`c < o`, `ibs`, and `h4_not_strong_*`.
  - `WX_02` (`SWING_AVWAP_PINCH_BREAKOUT`, 48 configs):
      Uses causal `anchored_vwap_swing(h, l, c, vol, lb)` (`lb` in `(30, 38, 48)`)
      pinch compression (`min(pinch, prev_pinch) <= pinch_k`) followed by
      a breakout or retest close clearing both `avwap_hi` and `avwap_lo` aligned
      with `h4_bull` / `h4_bear`.
  - `WX_03` (`TICK_MFI_OBV_DIVERGENCE_SNAPBACK`, 48 configs):
      Uses `mfi_tick(h, l, c, vol, p)` and `zscore(obv_tick(c, vol), z_p)` in
      coincident exhaustion snapback (`extreme`) and price-vs-OBV accumulation
      divergence (`div_snap`) modes confirmed by `ibs` and `h4_not_strong_*`.
"""
from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from ta_edge_sop.lib import (
    HTF_REGIME_KEYS,
    anchored_vwap_swing,
    anchored_vwap_weekly,
    atr,
    calc_ibs,
    cartesian_grid,
    dispatch_family_signals,
    ema,
    ensure_base_ind,
    mfi_tick,
    obv_tick,
    resolve_c_dow,
    resolve_ts_ms,
    resolve_vol,
    session_mask,
    shift_past,
    zscore,
)

FAM_ANCHORED_VWAP_NAMES: Dict[str, str] = {
    "WX_01": "WEEKLY_AVWAP_BAND_BOUNCE_RECLAIM",
    "WX_02": "SWING_AVWAP_PINCH_BREAKOUT",
    "WX_03": "TICK_MFI_OBV_DIVERGENCE_SNAPBACK",
}

_WX2_SWING_LBS: Tuple[int, ...] = (30, 38, 48)
_WX3_MFI_PERIODS: Tuple[int, ...] = (10, 14)
_WX3_Z_PERIODS: Tuple[int, ...] = (20, 34)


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


def build_fam_anchored_vwap_grid(fam: str) -> List[Dict[str, Any]]:
    """Build parameter grids for `WX_01` (48), `WX_02` (48), and `WX_03` (48)."""
    code = str(fam).upper()
    if code == "WX_01":
        return _expand_exit_grid(
            (
                ("ind_exit", 1.5, 3.2, 26),
                ("be_ratchet", 1.6, 3.6, 32),
                ("tp_time", 1.7, 3.8, 34),
                ("ratchet_stale", 1.5, 3.2, 28),
            ),
            band_k=(0.80, 1.25, 1.75),
            ibs_th=(0.52, 0.60),
            sess=("all_clean", "lon_ny"),
        )
    if code == "WX_02":
        return _expand_exit_grid(
            (
                ("chandelier_22", 1.6, 4.0, 36),
                ("chandelier_22", 2.0, 5.2, 52),
                ("be_ratchet", 1.8, 4.4, 42),
                ("tp_time", 1.8, 4.4, 44),
            ),
            lb=_WX2_SWING_LBS,
            pinch_k=(1.10, 1.65),
            sess=("all_clean", "lon_ny"),
        )
    if code == "WX_03":
        return _expand_exit_grid(
            (
                ("ind_exit", 1.5, 3.2, 26),
                ("be_ratchet", 1.6, 3.6, 32),
                ("tp_time", 1.7, 3.8, 36),
            ),
            p=_WX3_MFI_PERIODS,
            z_p=_WX3_Z_PERIODS,
            mode=("extreme", "div_snap"),
            mfi_os=(26.0, 34.0),
        )
    return []


def _safe_atr14(ind: Dict[str, Any]) -> np.ndarray:
    """Return `atr14` floored safely while preserving leading NaN warmup."""
    a = np.asarray(ind["atr14"], dtype=np.float64) if "atr14" in ind else atr(ind["h"], ind["l"], ind["c"], 14)
    return np.where(np.isfinite(a), np.maximum(a, 1e-12), np.nan)


def _precompute_wx01(ctx: Dict[str, Any], ind: Dict[str, Any]) -> None:
    """Precompute weekly anchored VWAP, ATR-normalized deviation, and lag series."""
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

    ind["wx1_avwap"] = avwap_w
    ind["wx1_atr_safe"] = atr_safe
    ind["wx1_p_atr_safe"] = shift_past(atr_safe, 1)
    ind["wx1_pavwap"] = shift_past(avwap_w, 1)
    ind["wx1_dev"] = dev
    ind["wx1_pdev"] = shift_past(dev, 1)
    ind["wx1_pc"] = shift_past(c, 1)


def _precompute_wx02(ctx: Dict[str, Any], ind: Dict[str, Any]) -> None:
    """Precompute swing-anchored VWAP bands and pinch width for `WX_02`."""
    h, l, c = ind["h"], ind["l"], ind["c"]
    vol = np.asarray(ind["vol"], dtype=np.float64)
    atr_safe = _safe_atr14(ind)

    ind["wx2_pc"] = shift_past(c, 1)
    for lb in _WX2_SWING_LBS:
        av_hi, av_lo = anchored_vwap_swing(h, l, c, vol, lb)
        top = np.maximum(av_hi, av_lo)
        bot = np.minimum(av_hi, av_lo)
        with np.errstate(invalid="ignore", divide="ignore"):
            pinch = np.abs(av_hi - av_lo) / atr_safe
        ppinch = shift_past(pinch, 1)
        ind[f"wx2_top_{lb}"] = top
        ind[f"wx2_bot_{lb}"] = bot
        ind[f"wx2_ptop_{lb}"] = shift_past(top, 1)
        ind[f"wx2_pbot_{lb}"] = shift_past(bot, 1)
        ind[f"wx2_mid_{lb}"] = 0.5 * (av_hi + av_lo)
        ind[f"wx2_minpinch_{lb}"] = np.fmin(pinch, ppinch)


def _precompute_wx03(ctx: Dict[str, Any], ind: Dict[str, Any]) -> None:
    """Precompute tick MFI, OBV z-score, price z-score, and EMA(20) for `WX_03`."""
    h, l, c = ind["h"], ind["l"], ind["c"]
    vol = np.asarray(ind["vol"], dtype=np.float64)

    for p in _WX3_MFI_PERIODS:
        mfi = mfi_tick(h, l, c, vol, p)
        ind[f"wx3_mfi_{p}"] = mfi
        ind[f"wx3_pmfi_{p}"] = shift_past(mfi, 1)

    obv = obv_tick(c, vol)
    for zp in _WX3_Z_PERIODS:
        obv_z = zscore(obv, zp)
        px_z = zscore(c, zp)
        ind[f"wx3_obvz_{zp}"] = obv_z
        ind[f"wx3_pobvz_{zp}"] = shift_past(obv_z, 1)
        ind[f"wx3_pxz_{zp}"] = px_z
        ind[f"wx3_ppxz_{zp}"] = shift_past(px_z, 1)

    ind["wx3_e20"] = ema(c, 20)


_PRECOMPUTE_MAP = {
    "WX_01": _precompute_wx01,
    "WX_02": _precompute_wx02,
    "WX_03": _precompute_wx03,
}


def precompute_fam_anchored_vwap_indicators(
    fam: str,
    ctx: Dict[str, Any],
    ind: Dict[str, Any],
) -> Dict[str, Any]:
    """Precompute strictly causal `WX_01..WX_03` indicators onto `ind` and return `ind`."""
    code = str(fam).upper()
    ensure_base_ind(ctx, ind, htf_keys=HTF_REGIME_KEYS)
    if int(ind["n"]) == 0:
        return ind
    fn = _PRECOMPUTE_MAP.get(code)
    if fn is not None:
        fn(ctx, ind)
    return ind


def _signals_wx01(
    ind: Dict[str, Any],
    params: Dict[str, Any],
    base: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate `WX_01` weekly AVWAP ATR-deviation band bounce/reclaim signals."""
    o = np.asarray(ind["o"], dtype=np.float64)
    h = np.asarray(ind["h"], dtype=np.float64)
    l = np.asarray(ind["l"], dtype=np.float64)
    c = np.asarray(ind["c"], dtype=np.float64)
    n = len(c)
    ibs = np.asarray(ind["ibs"], dtype=np.float64) if "ibs" in ind else calc_ibs(h, l, c)
    sess_ok = session_mask(np.asarray(ind["o_hr"], dtype=np.int8), str(params.get("sess", "all_clean")))

    band_k = float(params.get("band_k", 1.25))
    ibs_th = float(params.get("ibs_th", 0.55))

    if "wx1_avwap" in ind:
        avwap_w = np.asarray(ind["wx1_avwap"], dtype=np.float64)
        atr_safe = np.asarray(ind["wx1_atr_safe"], dtype=np.float64)
        p_atr_safe = np.asarray(ind["wx1_p_atr_safe"], dtype=np.float64)
        pavwap_w = np.asarray(ind["wx1_pavwap"], dtype=np.float64)
        pdev = np.asarray(ind["wx1_pdev"], dtype=np.float64)
        pc = np.asarray(ind["wx1_pc"], dtype=np.float64)
    else:
        ts_ms = resolve_ts_ms({}, ind, n)
        c_dow = resolve_c_dow({}, ind, ts_ms, n)
        vol = resolve_vol({}, ind, n)
        avwap_w = anchored_vwap_weekly(h, l, c, vol, c_dow, ts_ms)
        atr_safe = _safe_atr14(ind)
        p_atr_safe = shift_past(atr_safe, 1)
        pavwap_w = shift_past(avwap_w, 1)
        with np.errstate(invalid="ignore", divide="ignore"):
            pdev = shift_past((c - avwap_w) / atr_safe, 1)
        pc = shift_past(c, 1)

    lower_b = avwap_w - band_k * atr_safe
    upper_b = avwap_w + band_k * atr_safe
    plower_b = pavwap_w - band_k * p_atr_safe
    pupper_b = pavwap_w + band_k * p_atr_safe

    with np.errstate(invalid="ignore"):
        valid = np.isfinite(avwap_w) & np.isfinite(atr_safe) & np.isfinite(ibs) & np.isfinite(c) & np.isfinite(o)
        reclaim_l = (l <= lower_b) & (c > lower_b)
        bounce_l = np.isfinite(pdev) & np.isfinite(pc) & np.isfinite(plower_b) & (pdev <= -band_k) & (pc <= plower_b) & (c > lower_b)
        reclaim_s = (h >= upper_b) & (c < upper_b)
        bounce_s = np.isfinite(pdev) & np.isfinite(pc) & np.isfinite(pupper_b) & (pdev >= band_k) & (pc >= pupper_b) & (c < upper_b)

        sig_l = (
            base
            & sess_ok
            & valid
            & (reclaim_l | bounce_l)
            & (c > o)
            & (ibs >= ibs_th)
            & np.asarray(ind["h4_not_strong_bear"], dtype=bool)
        )
        sig_s = (
            base
            & sess_ok
            & valid
            & (reclaim_s | bounce_s)
            & (c < o)
            & (ibs <= (1.0 - ibs_th))
            & np.asarray(ind["h4_not_strong_bull"], dtype=bool)
        )

    el = (np.isfinite(avwap_w) & (c >= avwap_w)).astype(np.uint8)
    ex_s = (np.isfinite(avwap_w) & (c <= avwap_w)).astype(np.uint8)
    return sig_l, sig_s, el, ex_s


def _signals_wx02(
    ind: Dict[str, Any],
    params: Dict[str, Any],
    base: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate `WX_02` swing AVWAP pinch compression and dual-band breakout signals."""
    o = np.asarray(ind["o"], dtype=np.float64)
    h = np.asarray(ind["h"], dtype=np.float64)
    l = np.asarray(ind["l"], dtype=np.float64)
    c = np.asarray(ind["c"], dtype=np.float64)
    n = len(c)
    ibs = np.asarray(ind["ibs"], dtype=np.float64) if "ibs" in ind else calc_ibs(h, l, c)
    sess_ok = session_mask(np.asarray(ind["o_hr"], dtype=np.int8), str(params.get("sess", "all_clean")))

    lb = int(params.get("lb", 38))
    pinch_k = float(params.get("pinch_k", 1.25))

    pc = np.asarray(ind["wx2_pc"], dtype=np.float64) if "wx2_pc" in ind else shift_past(c, 1)
    if f"wx2_top_{lb}" in ind:
        top = np.asarray(ind[f"wx2_top_{lb}"], dtype=np.float64)
        bot = np.asarray(ind[f"wx2_bot_{lb}"], dtype=np.float64)
        ptop = np.asarray(ind[f"wx2_ptop_{lb}"], dtype=np.float64)
        pbot = np.asarray(ind[f"wx2_pbot_{lb}"], dtype=np.float64)
        mid = np.asarray(ind[f"wx2_mid_{lb}"], dtype=np.float64)
        min_pinch = np.asarray(ind[f"wx2_minpinch_{lb}"], dtype=np.float64)
    else:
        vol = resolve_vol({}, ind, n)
        av_hi, av_lo = anchored_vwap_swing(h, l, c, vol, lb)
        top = np.maximum(av_hi, av_lo)
        bot = np.minimum(av_hi, av_lo)
        ptop = shift_past(top, 1)
        pbot = shift_past(bot, 1)
        mid = 0.5 * (av_hi + av_lo)
        atr_safe = _safe_atr14(ind)
        with np.errstate(invalid="ignore", divide="ignore"):
            pinch = np.abs(av_hi - av_lo) / atr_safe
        min_pinch = np.fmin(pinch, shift_past(pinch, 1))

    with np.errstate(invalid="ignore"):
        valid = np.isfinite(top) & np.isfinite(bot) & np.isfinite(ptop) & np.isfinite(pbot) & np.isfinite(pc) & np.isfinite(min_pinch) & np.isfinite(ibs)
        pinch_ok = valid & (min_pinch <= pinch_k)

        sig_l = (
            base
            & sess_ok
            & pinch_ok
            & ((pc <= ptop) | (l <= top))
            & (c > top)
            & (c > o)
            & (ibs >= 0.52)
            & np.asarray(ind["h4_bull"], dtype=bool)
        )
        sig_s = (
            base
            & sess_ok
            & pinch_ok
            & ((pc >= pbot) | (h >= bot))
            & (c < bot)
            & (c < o)
            & (ibs <= 0.48)
            & np.asarray(ind["h4_bear"], dtype=bool)
        )

    el = (np.isfinite(mid) & (c < mid)).astype(np.uint8)
    ex_s = (np.isfinite(mid) & (c > mid)).astype(np.uint8)
    return sig_l, sig_s, el, ex_s


def _signals_wx03(
    ind: Dict[str, Any],
    params: Dict[str, Any],
    base: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate `WX_03` tick MFI + tick OBV z-score extreme/divergence snapback signals."""
    o = np.asarray(ind["o"], dtype=np.float64)
    h = np.asarray(ind["h"], dtype=np.float64)
    l = np.asarray(ind["l"], dtype=np.float64)
    c = np.asarray(ind["c"], dtype=np.float64)
    n = len(c)
    ibs = np.asarray(ind["ibs"], dtype=np.float64) if "ibs" in ind else calc_ibs(h, l, c)

    p = int(params.get("p", 14))
    zp = int(params.get("z_p", 20))
    mode = str(params.get("mode", "extreme"))
    mfi_os = float(params.get("mfi_os", 30.0))

    if f"wx3_mfi_{p}" in ind:
        mfi = np.asarray(ind[f"wx3_mfi_{p}"], dtype=np.float64)
        pmfi = np.asarray(ind[f"wx3_pmfi_{p}"], dtype=np.float64)
    else:
        vol = resolve_vol({}, ind, n)
        mfi = mfi_tick(h, l, c, vol, p)
        pmfi = shift_past(mfi, 1)

    if f"wx3_obvz_{zp}" in ind:
        obvz = np.asarray(ind[f"wx3_obvz_{zp}"], dtype=np.float64)
        pobvz = np.asarray(ind[f"wx3_pobvz_{zp}"], dtype=np.float64)
        pxz = np.asarray(ind[f"wx3_pxz_{zp}"], dtype=np.float64)
        ppxz = np.asarray(ind[f"wx3_ppxz_{zp}"], dtype=np.float64)
    else:
        vol = resolve_vol({}, ind, n)
        obvz = zscore(obv_tick(c, vol), zp)
        pobvz = shift_past(obvz, 1)
        pxz = zscore(c, zp)
        ppxz = shift_past(pxz, 1)

    e20 = np.asarray(ind["wx3_e20"], dtype=np.float64) if "wx3_e20" in ind else ema(c, 20)

    with np.errstate(invalid="ignore"):
        valid = np.isfinite(mfi) & np.isfinite(pmfi) & np.isfinite(obvz) & np.isfinite(pobvz) & np.isfinite(pxz) & np.isfinite(ppxz) & np.isfinite(ibs)
        if mode == "div_snap":
            # Price oversold vs relative tick-OBV accumulation strength + MFI turning up.
            cond_l = (ppxz <= -1.00) & (pobvz >= ppxz + 0.20) & (pmfi <= mfi_os + 10.0) & (mfi > pmfi) & (obvz > pobvz)
            cond_s = (ppxz >= 1.00) & (pobvz <= ppxz - 0.20) & (pmfi >= (90.0 - mfi_os)) & (mfi < pmfi) & (obvz < pobvz)
        else:
            obv_th = 0.90 if mfi_os <= 28.0 else 1.25
            cond_l = (pmfi <= mfi_os) & (mfi > pmfi) & (pobvz <= -obv_th) & (obvz > pobvz)
            cond_s = (pmfi >= (100.0 - mfi_os)) & (mfi < pmfi) & (pobvz >= obv_th) & (obvz < pobvz)

        sig_l = (
            base
            & valid
            & cond_l
            & (c > o)
            & (ibs >= 0.56)
            & np.asarray(ind["h4_not_strong_bear"], dtype=bool)
        )
        sig_s = (
            base
            & valid
            & cond_s
            & (c < o)
            & (ibs <= 0.44)
            & np.asarray(ind["h4_not_strong_bull"], dtype=bool)
        )

    el = (np.isfinite(e20) & (c >= e20)).astype(np.uint8)
    ex_s = (np.isfinite(e20) & (c <= e20)).astype(np.uint8)
    return sig_l, sig_s, el, ex_s


_SIGNAL_MAP = {
    "WX_01": _signals_wx01,
    "WX_02": _signals_wx02,
    "WX_03": _signals_wx03,
}


def compute_fam_anchored_vwap_signals(
    fam: str,
    ind: Dict[str, Any],
    params: Dict[str, Any],
    base_ok: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute strictly causal `(sig_l, sig_s, el, ex_s)` for `WX_01..WX_03`."""
    return dispatch_family_signals(fam, ind, params, base_ok, _SIGNAL_MAP)


__all__ = [
    "FAM_ANCHORED_VWAP_NAMES",
    "build_fam_anchored_vwap_grid",
    "precompute_fam_anchored_vwap_indicators",
    "compute_fam_anchored_vwap_signals",
]
