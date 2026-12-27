#!/usr/bin/env python3
"""
Pending-Entry Strictly-Causal Strategy Families (`LX_01..LX_03`)
=================================================================
All-pair M60-M240 strategy families (`144` total configs: `48` per family) built
exclusively on reusable strictly-causal primitives from `ta_edge_sop.lib` with
`roll_flat = -1`, `atr_max = 1.80`, zero sub-spread clipping, and causal pending
state machines (`arm_pullback_limit_entries`, `arm_stop_breakout_entries`):
  - `LX_01` (`LIMIT_PULLBACK_DONCHIAN_HMA_TREND`, 48 configs):
      Detects fresh shifted `donchian_prev` breakouts aligned with positive/negative
      `hma` slope and `h4_bull`/`h4_bear`, then enters ONLY on a causal ATR pullback
      retest via `arm_pullback_limit_entries(...)`.
  - `LX_02` (`STOP_BREAKOUT_SQUEEZE_CHOP_TRIGGER`, 48 configs):
      Detects volatility compression via `bollinger`/`keltner` squeeze ratio and
      elevated `choppiness_index` paired with `vortex`/`ema` directional bias, then
      arms a causal stop breakout at the setup bar high/low via
      `arm_stop_breakout_entries(...)`.
  - `LX_03` (`LIMIT_PULLBACK_AVWAP_MFI_RETEST`, 48 configs):
      Detects `anchored_vwap_weekly` directional control paired with `mfi_tick`
      momentum shift, then enters on a causal pullback retest via
      `arm_pullback_limit_entries(...)` (`h4_not_strong_*` guards).
"""
from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from ta_edge_sop.lib import (
    HTF_REGIME_KEYS,
    anchored_vwap_weekly,
    arm_pullback_limit_entries,
    arm_stop_breakout_entries,
    atr,
    bollinger,
    cartesian_grid,
    choppiness_index,
    dispatch_family_signals,
    donchian_prev,
    ema,
    ensure_base_ind,
    hma,
    keltner,
    mfi_tick,
    resolve_c_dow,
    resolve_ts_ms,
    resolve_vol,
    session_mask,
    shift_past,
    vortex,
)

FAM_PENDING_ENTRIES_NAMES: Dict[str, str] = {
    "LX_01": "LIMIT_PULLBACK_DONCHIAN_HMA_TREND",
    "LX_02": "STOP_BREAKOUT_SQUEEZE_CHOP_TRIGGER",
    "LX_03": "LIMIT_PULLBACK_AVWAP_MFI_RETEST",
}

_LX1_DON_PERIODS: Tuple[int, ...] = (12, 20)
_LX1_HMA_PERIOD: int = 20
_LX1_INVAL_K: float = 1.35

_LX2_BB_P: int = 20
_LX2_KC_EMA_P: int = 20
_LX2_KC_ATR_P: int = 14
_LX2_KC_MULT: float = 2.0
_LX2_CHOP_P: int = 14
_LX2_VORTEX_P: int = 14

_LX3_MFI_PERIODS: Tuple[int, ...] = (10, 14)
_LX3_INVAL_K: float = 1.35
_LX3_WINDOW: int = 6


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


def build_fam_pending_entries_grid(fam: str) -> List[Dict[str, Any]]:
    """Builds parameter grids for `LX_01` (48), `LX_02` (48), and `LX_03` (48)."""
    code = str(fam).upper()
    if code == "LX_01":
        return _expand_exit_grid(
            (
                ("chandelier_22", 1.7, 4.4, 42),
                ("be_ratchet", 1.6, 3.8, 36),
                ("ind_exit", 1.7, 4.0, 38),
            ),
            don_p=_LX1_DON_PERIODS,
            pb_k=(0.25, 0.45),
            window=(4, 6),
            sess=("all_clean", "lon_ny"),
        )
    if code == "LX_02":
        return _expand_exit_grid(
            (
                ("chandelier_22", 1.7, 4.4, 42),
                ("be_ratchet", 1.6, 3.8, 36),
                ("ind_exit", 1.7, 4.0, 38),
            ),
            chop_th=(42.0, 48.0),
            sqz_k=(1.00, 1.15),
            window=(3, 5),
            sess=("all_clean", "lon_ny"),
        )
    if code == "LX_03":
        return _expand_exit_grid(
            (
                ("tp_time", 1.6, 3.6, 30),
                ("be_ratchet", 1.6, 3.8, 34),
                ("ind_exit", 1.7, 3.8, 36),
            ),
            mfi_p=_LX3_MFI_PERIODS,
            mfi_th=(45.0, 55.0),
            pb_k=(0.20, 0.35),
            sess=("all_clean", "lon_ny"),
        )
    return []


def _get_atr14(ind: Dict[str, Any]) -> np.ndarray:
    """Returns cached `atr14` or computes it causally from OHLC arrays."""
    if "atr14" in ind:
        return np.asarray(ind["atr14"], dtype=np.float64)
    return atr(ind["h"], ind["l"], ind["c"], 14)


def _precompute_lx01(ctx: Dict[str, Any], ind: Dict[str, Any]) -> None:
    h, l, c = ind["h"], ind["l"], ind["c"]
    ind["lx1_pc"] = shift_past(c, 1)
    hma_v = hma(c, _LX1_HMA_PERIOD)
    ind["lx1_hma"] = hma_v
    ind["lx1_phma"] = shift_past(hma_v, 1)
    for dp in _LX1_DON_PERIODS:
        dh, dl = donchian_prev(h, l, dp)
        ind[f"lx1_dh_{dp}"] = dh
        ind[f"lx1_dl_{dp}"] = dl


def _precompute_lx02(ctx: Dict[str, Any], ind: Dict[str, Any]) -> None:
    h, l, c = ind["h"], ind["l"], ind["c"]
    _, bb_up, bb_dn = bollinger(c, _LX2_BB_P, 2.0)
    _, kc_up, kc_dn = keltner(h, l, c, _LX2_KC_EMA_P, _LX2_KC_ATR_P, _LX2_KC_MULT)
    kc_w = np.maximum(kc_up - kc_dn, 1e-12)
    bb_w = bb_up - bb_dn
    valid_w = np.isfinite(bb_w) & np.isfinite(kc_up) & np.isfinite(kc_dn) & (kc_w > 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        ind["lx2_sqz_ratio"] = np.where(valid_w, bb_w / kc_w, np.nan)
    ind["lx2_chop"] = choppiness_index(h, l, c, _LX2_CHOP_P)
    vi_p, vi_m = vortex(h, l, c, _LX2_VORTEX_P)
    ind["lx2_vi_p"] = vi_p
    ind["lx2_vi_m"] = vi_m
    ind["lx2_e21"] = ema(c, 21)


def _precompute_lx03(ctx: Dict[str, Any], ind: Dict[str, Any]) -> None:
    h, l, c = ind["h"], ind["l"], ind["c"]
    n = int(ind["n"])
    ts_ms = resolve_ts_ms(ctx, ind, n)
    c_dow = resolve_c_dow(ctx, ind, ts_ms, n)
    vol = resolve_vol(ctx, ind, n)
    ind["c_dow"] = c_dow
    ind["vol"] = vol
    if ts_ms is not None and "close_time_ms" not in ind:
        ind["close_time_ms"] = ts_ms
    avwap_wk = anchored_vwap_weekly(h, l, c, vol, c_dow, ts_ms)
    ind["lx3_avwap_wk"] = avwap_wk
    ind["lx3_pavwap_wk"] = shift_past(avwap_wk, 1)
    ind["lx3_pc"] = shift_past(c, 1)
    for mp in _LX3_MFI_PERIODS:
        mfi = mfi_tick(h, l, c, vol, mp)
        ind[f"lx3_mfi_{mp}"] = mfi
        ind[f"lx3_pmfi_{mp}"] = shift_past(mfi, 1)


_PRECOMPUTE_MAP = {
    "LX_01": _precompute_lx01,
    "LX_02": _precompute_lx02,
    "LX_03": _precompute_lx03,
}


def precompute_fam_pending_entries_indicators(
    fam: str,
    ctx: Dict[str, Any],
    ind: Dict[str, Any],
) -> Dict[str, Any]:
    """Precomputes strictly causal `LX_01..LX_03` indicators onto `ind` and returns `ind`."""
    code = str(fam).upper()
    ensure_base_ind(ctx, ind, htf_keys=HTF_REGIME_KEYS)
    if int(ind["n"]) == 0 or len(ind["c"]) == 0:
        return ind
    fn = _PRECOMPUTE_MAP.get(code)
    if fn is not None:
        fn(ctx, ind)
    return ind


def _signals_lx01(
    ind: Dict[str, Any],
    params: Dict[str, Any],
    base: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    o = np.asarray(ind["o"], dtype=np.float64)
    h = np.asarray(ind["h"], dtype=np.float64)
    l = np.asarray(ind["l"], dtype=np.float64)
    c = np.asarray(ind["c"], dtype=np.float64)
    atr14 = _get_atr14(ind)
    sess_ok = session_mask(np.asarray(ind["o_hr"], dtype=np.int8), str(params.get("sess", "all_clean")))

    dp = int(params.get("don_p", 12))
    pb_k = float(params.get("pb_k", 0.30))
    inval_k = float(params.get("inval_k", _LX1_INVAL_K))
    window = int(params.get("window", 5))

    pc = np.asarray(ind["lx1_pc"], dtype=np.float64) if "lx1_pc" in ind else shift_past(c, 1)
    if "lx1_hma" in ind and "lx1_phma" in ind:
        hma_v = np.asarray(ind["lx1_hma"], dtype=np.float64)
        phma = np.asarray(ind["lx1_phma"], dtype=np.float64)
    else:
        hma_v = hma(c, _LX1_HMA_PERIOD)
        phma = shift_past(hma_v, 1)

    if f"lx1_dh_{dp}" in ind and f"lx1_dl_{dp}" in ind:
        dh = np.asarray(ind[f"lx1_dh_{dp}"], dtype=np.float64)
        dl = np.asarray(ind[f"lx1_dl_{dp}"], dtype=np.float64)
    else:
        dh, dl = donchian_prev(h, l, dp)

    h4_bull = np.asarray(ind["h4_bull"], dtype=bool)
    h4_bear = np.asarray(ind["h4_bear"], dtype=bool)

    with np.errstate(invalid="ignore"):
        valid = (
            np.isfinite(atr14)
            & (atr14 > 0.0)
            & np.isfinite(pc)
            & np.isfinite(hma_v)
            & np.isfinite(phma)
        )
        setup_l = (
            base
            & valid
            & np.isfinite(dh)
            & (pc <= dh)
            & (c > dh)
            & (hma_v > phma)
            & (c > hma_v)
            & h4_bull
        )
        setup_s = (
            base
            & valid
            & np.isfinite(dl)
            & (pc >= dl)
            & (c < dl)
            & (hma_v < phma)
            & (c < hma_v)
            & h4_bear
        )

    trig_l, trig_s = arm_pullback_limit_entries(
        setup_l,
        setup_s,
        o,
        h,
        l,
        c,
        atr14,
        pb_k=pb_k,
        inval_k=inval_k,
        window=window,
    )
    sig_l = base & sess_ok & trig_l & h4_bull
    sig_s = base & sess_ok & trig_s & h4_bear

    with np.errstate(invalid="ignore"):
        el = (np.isfinite(hma_v) & (c < hma_v)).astype(np.uint8)
        ex_s = (np.isfinite(hma_v) & (c > hma_v)).astype(np.uint8)
    return sig_l, sig_s, el, ex_s


def _signals_lx02(
    ind: Dict[str, Any],
    params: Dict[str, Any],
    base: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    h = np.asarray(ind["h"], dtype=np.float64)
    l = np.asarray(ind["l"], dtype=np.float64)
    c = np.asarray(ind["c"], dtype=np.float64)
    sess_ok = session_mask(np.asarray(ind["o_hr"], dtype=np.int8), str(params.get("sess", "all_clean")))

    chop_th = float(params.get("chop_th", 50.0))
    sqz_k = float(params.get("sqz_k", 1.15))
    window = int(params.get("window", 4))

    if "lx2_sqz_ratio" in ind:
        sqz_ratio = np.asarray(ind["lx2_sqz_ratio"], dtype=np.float64)
    else:
        _, bb_up, bb_dn = bollinger(c, _LX2_BB_P, 2.0)
        _, kc_up, kc_dn = keltner(h, l, c, _LX2_KC_EMA_P, _LX2_KC_ATR_P, _LX2_KC_MULT)
        kc_w = np.maximum(kc_up - kc_dn, 1e-12)
        bb_w = bb_up - bb_dn
        valid_w = np.isfinite(bb_w) & np.isfinite(kc_up) & np.isfinite(kc_dn) & (kc_w > 0.0)
        with np.errstate(invalid="ignore", divide="ignore"):
            sqz_ratio = np.where(valid_w, bb_w / kc_w, np.nan)

    chop = np.asarray(ind["lx2_chop"], dtype=np.float64) if "lx2_chop" in ind else choppiness_index(h, l, c, _LX2_CHOP_P)
    if "lx2_vi_p" in ind and "lx2_vi_m" in ind:
        vi_p = np.asarray(ind["lx2_vi_p"], dtype=np.float64)
        vi_m = np.asarray(ind["lx2_vi_m"], dtype=np.float64)
    else:
        vi_p, vi_m = vortex(h, l, c, _LX2_VORTEX_P)
    e21 = np.asarray(ind["lx2_e21"], dtype=np.float64) if "lx2_e21" in ind else ema(c, 21)

    h4_nsb = np.asarray(ind["h4_not_strong_bear"], dtype=bool)
    h4_nsu = np.asarray(ind["h4_not_strong_bull"], dtype=bool)

    with np.errstate(invalid="ignore"):
        sqz_ok = np.isfinite(sqz_ratio) & (sqz_ratio <= sqz_k)
        chop_ok = np.isfinite(chop) & (chop >= chop_th)
        comp_ok = sqz_ok | chop_ok
        valid = np.isfinite(vi_p) & np.isfinite(vi_m) & np.isfinite(e21) & np.isfinite(h) & np.isfinite(l)
        setup_l = base & valid & comp_ok & (vi_p > vi_m) & (c >= e21) & h4_nsb
        setup_s = base & valid & comp_ok & (vi_m > vi_p) & (c <= e21) & h4_nsu

    trig_l, trig_s = arm_stop_breakout_entries(
        setup_l,
        setup_s,
        h,
        l,
        c,
        window=window,
    )
    sig_l = base & sess_ok & trig_l & h4_nsb
    sig_s = base & sess_ok & trig_s & h4_nsu

    with np.errstate(invalid="ignore"):
        el = (np.isfinite(e21) & np.isfinite(vi_p) & np.isfinite(vi_m) & ((c < e21) & (vi_m > vi_p))).astype(np.uint8)
        ex_s = (np.isfinite(e21) & np.isfinite(vi_p) & np.isfinite(vi_m) & ((c > e21) & (vi_p > vi_m))).astype(np.uint8)
    return sig_l, sig_s, el, ex_s


def _signals_lx03(
    ind: Dict[str, Any],
    params: Dict[str, Any],
    base: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    o = np.asarray(ind["o"], dtype=np.float64)
    h = np.asarray(ind["h"], dtype=np.float64)
    l = np.asarray(ind["l"], dtype=np.float64)
    c = np.asarray(ind["c"], dtype=np.float64)
    n = len(c)
    atr14 = _get_atr14(ind)
    sess_ok = session_mask(np.asarray(ind["o_hr"], dtype=np.int8), str(params.get("sess", "all_clean")))

    mfi_p = int(params.get("mfi_p", 10))
    mfi_th = float(params.get("mfi_th", 48.0))
    pb_k = float(params.get("pb_k", 0.35))
    inval_k = float(params.get("inval_k", _LX3_INVAL_K))
    window = int(params.get("window", _LX3_WINDOW))

    if "lx3_avwap_wk" in ind and "lx3_pavwap_wk" in ind:
        avwap_wk = np.asarray(ind["lx3_avwap_wk"], dtype=np.float64)
        pavwap_wk = np.asarray(ind["lx3_pavwap_wk"], dtype=np.float64)
        vol = np.asarray(ind["vol"], dtype=np.float64) if "vol" in ind else resolve_vol({}, ind, n)
    else:
        ts_ms = resolve_ts_ms({}, ind, n)
        c_dow = np.asarray(ind["c_dow"], dtype=np.int8) if "c_dow" in ind else resolve_c_dow({}, ind, ts_ms, n)
        vol = np.asarray(ind["vol"], dtype=np.float64) if "vol" in ind else resolve_vol({}, ind, n)
        avwap_wk = anchored_vwap_weekly(h, l, c, vol, c_dow, ts_ms)
        pavwap_wk = shift_past(avwap_wk, 1)

    pc = np.asarray(ind["lx3_pc"], dtype=np.float64) if "lx3_pc" in ind else shift_past(c, 1)
    if f"lx3_mfi_{mfi_p}" in ind and f"lx3_pmfi_{mfi_p}" in ind:
        mfi = np.asarray(ind[f"lx3_mfi_{mfi_p}"], dtype=np.float64)
        pmfi = np.asarray(ind[f"lx3_pmfi_{mfi_p}"], dtype=np.float64)
    else:
        mfi = mfi_tick(h, l, c, vol, mfi_p)
        pmfi = shift_past(mfi, 1)

    h4_nsb = np.asarray(ind["h4_not_strong_bear"], dtype=bool)
    h4_nsu = np.asarray(ind["h4_not_strong_bull"], dtype=bool)

    with np.errstate(invalid="ignore"):
        valid = (
            np.isfinite(atr14)
            & (atr14 > 0.0)
            & np.isfinite(avwap_wk)
            & np.isfinite(mfi)
            & np.isfinite(pmfi)
        )
        reclaim_l = np.isfinite(pc) & np.isfinite(pavwap_wk) & (pc <= pavwap_wk) & (c > avwap_wk)
        reclaim_s = np.isfinite(pc) & np.isfinite(pavwap_wk) & (pc >= pavwap_wk) & (c < avwap_wk)
        near_avwap_l = (c > avwap_wk) & ((c - avwap_wk) <= 1.50 * atr14)
        near_avwap_s = (c < avwap_wk) & ((avwap_wk - c) <= 1.50 * atr14)

        shift_l = (mfi > pmfi) & ((pmfi <= mfi_th) | reclaim_l)
        shift_s = (mfi < pmfi) & ((pmfi >= (100.0 - mfi_th)) | reclaim_s)

        setup_l = base & valid & (near_avwap_l | reclaim_l) & shift_l & h4_nsb
        setup_s = base & valid & (near_avwap_s | reclaim_s) & shift_s & h4_nsu

    trig_l, trig_s = arm_pullback_limit_entries(
        setup_l,
        setup_s,
        o,
        h,
        l,
        c,
        atr14,
        pb_k=pb_k,
        inval_k=inval_k,
        window=window,
    )
    sig_l = base & sess_ok & trig_l & h4_nsb
    sig_s = base & sess_ok & trig_s & h4_nsu

    with np.errstate(invalid="ignore"):
        el = (np.isfinite(mfi) & (mfi >= 75.0)).astype(np.uint8)
        ex_s = (np.isfinite(mfi) & (mfi <= 25.0)).astype(np.uint8)
    return sig_l, sig_s, el, ex_s


_SIGNAL_MAP = {
    "LX_01": _signals_lx01,
    "LX_02": _signals_lx02,
    "LX_03": _signals_lx03,
}


def compute_fam_pending_entries_signals(
    fam: str,
    ind: Dict[str, Any],
    params: Dict[str, Any],
    base_ok: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Computes strictly causal `(sig_l, sig_s, el, ex_s)` for `LX_01..LX_03`."""
    return dispatch_family_signals(fam, ind, params, base_ok, _SIGNAL_MAP)


__all__ = [
    "FAM_PENDING_ENTRIES_NAMES",
    "build_fam_pending_entries_grid",
    "precompute_fam_pending_entries_indicators",
    "compute_fam_pending_entries_signals",
]
