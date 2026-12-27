#!/usr/bin/env python3
"""
Ehlers DSP, TRIX & StochRSI Mean-Reversion Families (`UX_01..UX_03`)
===================================================================
All-pair M60-M480 strictly-causal strategy families (`144` total configs) built
exclusively on reusable primitives from `ta_edge_sop.lib` with `roll_flat = -1`,
`atr_max = 1.80`, and zero sub-spread clipping:
  - `UX_01` (`EHLERS_FISHER_TURN_SUPERSMOOTHER`, 48 configs):
      Uses `ehlers_fisher(h, l, p)` turning at extremes (`fisher` crossing
      `fisher_sig`) aligned with `ehlers_supersmoother(c, ss_p)` trend slope
      and `h4_not_strong_*` guards.
  - `UX_02` (`TRIX_ZERO_SIGNAL_ROC_THRUST`, 48 configs):
      Uses `trix(c, p, sig_p)` signal/zero crossovers paired with `roc(c, roc_p)`
      momentum thrust and `h4_bull` / `h4_bear`.
  - `UX_03` (`STOCHRSI_SUPERSMOOTHER_MEAN_REVERT`, 48 configs):
      Uses `stoch_rsi(c, 12, 12, 3, 3)` extreme turns against ATR-normalized
      stretch from `ehlers_supersmoother(c, ss_p)` with `ibs` and
      `h4_not_strong_*` guards.
"""
from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from ta_edge_sop.lib import (
    HTF_REGIME_KEYS,
    atr,
    calc_ibs,
    cartesian_grid,
    dispatch_family_signals,
    ehlers_fisher,
    ehlers_supersmoother,
    ensure_base_ind,
    roc,
    session_mask,
    shift_past,
    stoch_rsi,
    trix,
)

FAM_EHLERS_DSP_NAMES: Dict[str, str] = {
    "UX_01": "EHLERS_FISHER_TURN_SUPERSMOOTHER",
    "UX_02": "TRIX_ZERO_SIGNAL_ROC_THRUST",
    "UX_03": "STOCHRSI_SUPERSMOOTHER_MEAN_REVERT",
}

_UX1_DSP_CFGS: Tuple[Tuple[int, int], ...] = (
    (8, 12),
    (12, 18),
    (16, 24),
)
_UX2_TRIX_CFGS: Tuple[Tuple[int, int], ...] = (
    (7, 5),
    (10, 7),
    (13, 8),
)
_UX3_SS_PERIODS: Tuple[int, ...] = (16, 24, 34)

_SWING_EXITS: Tuple[Tuple[str, float, float, int], ...] = (
    ("chandelier_22", 1.7, 4.2, 40),
    ("be_ratchet", 1.6, 3.8, 36),
    ("tp_time", 1.9, 4.8, 50),
    ("ind_exit", 1.7, 4.0, 38),
)
_MR_EXITS: Tuple[Tuple[str, float, float, int], ...] = (
    ("tp_time", 1.6, 3.4, 28),
    ("be_ratchet", 1.6, 3.6, 32),
    ("ratchet_stale", 1.5, 3.2, 26),
    ("ind_exit", 1.7, 3.8, 34),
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


def build_fam_ehlers_dsp_grid(fam: str) -> List[Dict[str, Any]]:
    """Build parameter grids for `UX_01` (48), `UX_02` (48), and `UX_03` (48)."""
    code = str(fam).upper()
    if code == "UX_01":
        raw = _expand_exit_grid(
            _SWING_EXITS,
            dsp_cfg=_UX1_DSP_CFGS,
            fish_th=(0.75, 1.25),
            sess=("all_clean", "lon_ny"),
        )
        for row in raw:
            fish_p, ss_p = row.pop("dsp_cfg")
            row["fish_p"] = fish_p
            row["ss_p"] = ss_p
        return raw

    if code == "UX_02":
        raw = _expand_exit_grid(
            _SWING_EXITS,
            trix_cfg=_UX2_TRIX_CFGS,
            roc_th=(0.06, 0.16),
            cross_mode=("sig", "zero"),
        )
        for row in raw:
            trix_p, sig_p = row.pop("trix_cfg")
            row["trix_p"] = trix_p
            row["sig_p"] = sig_p
            row["roc_p"] = trix_p
        return raw

    if code == "UX_03":
        return _expand_exit_grid(
            _MR_EXITS,
            ss_p=_UX3_SS_PERIODS,
            ext_th=(0.85, 1.35),
            sk_os=(22.0, 32.0),
        )

    return []


def _safe_atr14(ind: Dict[str, Any]) -> np.ndarray:
    """Return causal ATR(14) floored safely while preserving leading NaNs."""
    if "atr14" in ind:
        a = np.asarray(ind["atr14"], dtype=np.float64)
    else:
        a = atr(ind["h"], ind["l"], ind["c"], 14)
    return np.where(np.isfinite(a), np.maximum(a, 1e-12), np.nan)


def _precompute_ux01(ctx: Dict[str, Any], ind: Dict[str, Any]) -> None:
    h, l, c = ind["h"], ind["l"], ind["c"]
    for fish_p, ss_p in _UX1_DSP_CFGS:
        fish, fsig = ehlers_fisher(h, l, fish_p)
        ind[f"ux1_fish_{fish_p}"] = fish
        ind[f"ux1_fsig_{fish_p}"] = fsig
        ind[f"ux1_pfsig_{fish_p}"] = shift_past(fsig, 1)
        ss = ehlers_supersmoother(c, ss_p)
        pss = shift_past(ss, 1)
        ind[f"ux1_ss_{ss_p}"] = ss
        ind[f"ux1_pss_{ss_p}"] = pss
        ind[f"ux1_ppss_{ss_p}"] = shift_past(pss, 1)


def _precompute_ux02(ctx: Dict[str, Any], ind: Dict[str, Any]) -> None:
    c = ind["c"]
    for trix_p, sig_p in _UX2_TRIX_CFGS:
        tline, tsig = trix(c, trix_p, sig_p)
        tag = f"{trix_p}_{sig_p}"
        ind[f"ux2_tline_{tag}"] = tline
        ind[f"ux2_ptline_{tag}"] = shift_past(tline, 1)
        ind[f"ux2_tsig_{tag}"] = tsig
        ind[f"ux2_ptsig_{tag}"] = shift_past(tsig, 1)
        ind[f"ux2_roc_{trix_p}"] = roc(c, trix_p)


def _precompute_ux03(ctx: Dict[str, Any], ind: Dict[str, Any]) -> None:
    c = ind["c"]
    atr_safe = _safe_atr14(ind)
    sk, sd = stoch_rsi(c, rsi_p=12, stoch_p=12, smooth_k=3, smooth_d=3)
    ind["ux3_sk"] = sk
    ind["ux3_psk"] = shift_past(sk, 1)
    ind["ux3_sd"] = sd
    for ss_p in _UX3_SS_PERIODS:
        ss = ehlers_supersmoother(c, ss_p)
        with np.errstate(invalid="ignore", divide="ignore"):
            stretch = np.where(np.isfinite(ss) & np.isfinite(atr_safe), (c - ss) / atr_safe, np.nan)
        ind[f"ux3_ss_{ss_p}"] = ss
        ind[f"ux3_stretch_{ss_p}"] = stretch
        ind[f"ux3_pstretch_{ss_p}"] = shift_past(stretch, 1)


_PRECOMPUTE_MAP = {
    "UX_01": _precompute_ux01,
    "UX_02": _precompute_ux02,
    "UX_03": _precompute_ux03,
}


def precompute_fam_ehlers_dsp_indicators(
    fam: str,
    ctx: Dict[str, Any],
    ind: Dict[str, Any],
) -> Dict[str, Any]:
    """Precompute strictly causal `UX_01..UX_03` indicators onto `ind` and return `ind`."""
    code = str(fam).upper()
    ensure_base_ind(ctx, ind, htf_keys=HTF_REGIME_KEYS)
    if int(ind["n"]) == 0 or len(ind["c"]) == 0:
        return ind
    fn = _PRECOMPUTE_MAP.get(code)
    if fn is not None:
        fn(ctx, ind)
    return ind


def _signals_ux01(
    ind: Dict[str, Any],
    params: Dict[str, Any],
    base: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate `UX_01` Ehlers Fisher extreme turn + SuperSmoother signals."""
    o = np.asarray(ind["o"], dtype=np.float64)
    h = np.asarray(ind["h"], dtype=np.float64)
    l = np.asarray(ind["l"], dtype=np.float64)
    c = np.asarray(ind["c"], dtype=np.float64)
    ibs = np.asarray(ind["ibs"], dtype=np.float64) if "ibs" in ind else calc_ibs(h, l, c)
    atr_safe = _safe_atr14(ind)
    sess_ok = session_mask(np.asarray(ind["o_hr"], dtype=np.int8), str(params.get("sess", "all_clean")))

    fish_p = int(params.get("fish_p", 12))
    ss_p = int(params.get("ss_p", 24))
    fish_th = float(params.get("fish_th", 1.0))

    if f"ux1_fish_{fish_p}" in ind:
        fish = np.asarray(ind[f"ux1_fish_{fish_p}"], dtype=np.float64)
        fsig = np.asarray(ind[f"ux1_fsig_{fish_p}"], dtype=np.float64)
        pfsig = np.asarray(ind[f"ux1_pfsig_{fish_p}"], dtype=np.float64)
    else:
        fish, fsig = ehlers_fisher(h, l, fish_p)
        pfsig = shift_past(fsig, 1)

    if f"ux1_ss_{ss_p}" in ind:
        ss = np.asarray(ind[f"ux1_ss_{ss_p}"], dtype=np.float64)
        pss = np.asarray(ind[f"ux1_pss_{ss_p}"], dtype=np.float64)
        ppss = np.asarray(ind[f"ux1_ppss_{ss_p}"], dtype=np.float64)
    else:
        ss = ehlers_supersmoother(c, ss_p)
        pss = shift_past(ss, 1)
        ppss = shift_past(pss, 1)

    with np.errstate(invalid="ignore"):
        valid = (
            np.isfinite(fish)
            & np.isfinite(fsig)
            & np.isfinite(pfsig)
            & np.isfinite(ss)
            & np.isfinite(pss)
            & np.isfinite(ppss)
            & np.isfinite(atr_safe)
            & np.isfinite(ibs)
        )
        ss_bull = (ss > pss) | (((ss - pss) > (pss - ppss)) & (c > ss))
        ss_bear = (ss < pss) | (((ss - pss) < (pss - ppss)) & (c < ss))
        sig_l = (
            base
            & sess_ok
            & valid
            & (pfsig >= fsig)
            & (fsig <= -fish_th)
            & (fish > fsig)
            & ss_bull
            & (c >= ss - 0.65 * atr_safe)
            & (c > o)
            & (ibs >= 0.52)
            & np.asarray(ind["h4_not_strong_bear"], dtype=bool)
        )
        sig_s = (
            base
            & sess_ok
            & valid
            & (pfsig <= fsig)
            & (fsig >= fish_th)
            & (fish < fsig)
            & ss_bear
            & (c <= ss + 0.65 * atr_safe)
            & (c < o)
            & (ibs <= 0.48)
            & np.asarray(ind["h4_not_strong_bull"], dtype=bool)
        )
        fin_exit = np.isfinite(fish) & np.isfinite(fsig) & np.isfinite(ss)
        el = (fin_exit & (((fish < fsig) & (fish > 0.0)) | (c < ss))).astype(np.uint8)
        ex_s = (fin_exit & (((fish > fsig) & (fish < 0.0)) | (c > ss))).astype(np.uint8)
    return sig_l, sig_s, el, ex_s


def _signals_ux02(
    ind: Dict[str, Any],
    params: Dict[str, Any],
    base: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate `UX_02` TRIX zero/signal cross + ROC thrust signals."""
    o = np.asarray(ind["o"], dtype=np.float64)
    h = np.asarray(ind["h"], dtype=np.float64)
    l = np.asarray(ind["l"], dtype=np.float64)
    c = np.asarray(ind["c"], dtype=np.float64)
    ibs = np.asarray(ind["ibs"], dtype=np.float64) if "ibs" in ind else calc_ibs(h, l, c)
    sess_ok = session_mask(np.asarray(ind["o_hr"], dtype=np.int8), str(params.get("sess", "all_clean")))

    trix_p = int(params.get("trix_p", 11))
    sig_p = int(params.get("sig_p", 7))
    roc_p = int(params.get("roc_p", trix_p))
    roc_th = float(params.get("roc_th", 0.10))
    cross_mode = str(params.get("cross_mode", "sig")).strip().lower()
    tag = f"{trix_p}_{sig_p}"

    if f"ux2_tline_{tag}" in ind:
        tline = np.asarray(ind[f"ux2_tline_{tag}"], dtype=np.float64)
        ptline = np.asarray(ind[f"ux2_ptline_{tag}"], dtype=np.float64)
        tsig = np.asarray(ind[f"ux2_tsig_{tag}"], dtype=np.float64)
        ptsig = np.asarray(ind[f"ux2_ptsig_{tag}"], dtype=np.float64)
    else:
        tline, tsig = trix(c, trix_p, sig_p)
        ptline = shift_past(tline, 1)
        ptsig = shift_past(tsig, 1)

    rc = np.asarray(ind[f"ux2_roc_{roc_p}"], dtype=np.float64) if f"ux2_roc_{roc_p}" in ind else roc(c, roc_p)

    with np.errstate(invalid="ignore"):
        valid = (
            np.isfinite(tline)
            & np.isfinite(ptline)
            & np.isfinite(tsig)
            & np.isfinite(ptsig)
            & np.isfinite(rc)
            & np.isfinite(ibs)
        )
        if cross_mode == "zero":
            cross_l = (ptline <= 0.0) & (tline > 0.0)
            cross_s = (ptline >= 0.0) & (tline < 0.0)
        else:
            cross_l = (ptline <= ptsig) & (tline > tsig)
            cross_s = (ptline >= ptsig) & (tline < tsig)

        sig_l = (
            base
            & sess_ok
            & valid
            & cross_l
            & (rc >= roc_th)
            & (c > o)
            & (ibs >= 0.52)
            & np.asarray(ind["h4_not_strong_bear"], dtype=bool)
        )
        sig_s = (
            base
            & sess_ok
            & valid
            & cross_s
            & (rc <= -roc_th)
            & (c < o)
            & (ibs <= 0.48)
            & np.asarray(ind["h4_not_strong_bull"], dtype=bool)
        )
        fin_exit = np.isfinite(tline) & np.isfinite(tsig)
        el = (fin_exit & ((tline < tsig) | (tline < 0.0))).astype(np.uint8)
        ex_s = (fin_exit & ((tline > tsig) | (tline > 0.0))).astype(np.uint8)
    return sig_l, sig_s, el, ex_s


def _signals_ux03(
    ind: Dict[str, Any],
    params: Dict[str, Any],
    base: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate `UX_03` StochRSI extreme turn + SuperSmoother stretch MR signals."""
    o = np.asarray(ind["o"], dtype=np.float64)
    h = np.asarray(ind["h"], dtype=np.float64)
    l = np.asarray(ind["l"], dtype=np.float64)
    c = np.asarray(ind["c"], dtype=np.float64)
    ibs = np.asarray(ind["ibs"], dtype=np.float64) if "ibs" in ind else calc_ibs(h, l, c)
    atr_safe = _safe_atr14(ind)
    sess_ok = session_mask(np.asarray(ind["o_hr"], dtype=np.int8), str(params.get("sess", "all_clean")))

    ss_p = int(params.get("ss_p", 24))
    ext_th = float(params.get("ext_th", 1.0))
    sk_os = float(params.get("sk_os", 26.0))

    if "ux3_sk" in ind:
        sk = np.asarray(ind["ux3_sk"], dtype=np.float64)
        psk = np.asarray(ind["ux3_psk"], dtype=np.float64)
    else:
        sk, _ = stoch_rsi(c, rsi_p=12, stoch_p=12, smooth_k=3, smooth_d=3)
        psk = shift_past(sk, 1)

    if f"ux3_stretch_{ss_p}" in ind:
        ss = np.asarray(ind[f"ux3_ss_{ss_p}"], dtype=np.float64)
        stretch = np.asarray(ind[f"ux3_stretch_{ss_p}"], dtype=np.float64)
        pstretch = np.asarray(ind[f"ux3_pstretch_{ss_p}"], dtype=np.float64)
    else:
        ss = ehlers_supersmoother(c, ss_p)
        with np.errstate(invalid="ignore", divide="ignore"):
            stretch = np.where(np.isfinite(ss) & np.isfinite(atr_safe), (c - ss) / atr_safe, np.nan)
        pstretch = shift_past(stretch, 1)

    with np.errstate(invalid="ignore"):
        valid = (
            np.isfinite(sk)
            & np.isfinite(psk)
            & np.isfinite(ss)
            & np.isfinite(stretch)
            & np.isfinite(pstretch)
            & np.isfinite(ibs)
        )
        sig_l = (
            base
            & sess_ok
            & valid
            & ((pstretch <= -ext_th) | (stretch <= -ext_th))
            & (psk <= sk_os)
            & (sk > psk)
            & (c > o)
            & (ibs >= 0.54)
            & np.asarray(ind["h4_not_strong_bear"], dtype=bool)
        )
        sig_s = (
            base
            & sess_ok
            & valid
            & ((pstretch >= ext_th) | (stretch >= ext_th))
            & (psk >= (100.0 - sk_os))
            & (sk < psk)
            & (c < o)
            & (ibs <= 0.46)
            & np.asarray(ind["h4_not_strong_bull"], dtype=bool)
        )
        fin_exit = np.isfinite(ss) & np.isfinite(sk)
        el = (fin_exit & ((c >= ss) | (sk >= 80.0))).astype(np.uint8)
        ex_s = (fin_exit & ((c <= ss) | (sk <= 20.0))).astype(np.uint8)
    return sig_l, sig_s, el, ex_s


_SIGNAL_MAP = {
    "UX_01": _signals_ux01,
    "UX_02": _signals_ux02,
    "UX_03": _signals_ux03,
}


def compute_fam_ehlers_dsp_signals(
    fam: str,
    ind: Dict[str, Any],
    params: Dict[str, Any],
    base_ok: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute strictly causal `(sig_l, sig_s, el, ex_s)` for `UX_01..UX_03`."""
    return dispatch_family_signals(fam, ind, params, base_ok, _SIGNAL_MAP)


__all__ = [
    "FAM_EHLERS_DSP_NAMES",
    "build_fam_ehlers_dsp_grid",
    "precompute_fam_ehlers_dsp_indicators",
    "compute_fam_ehlers_dsp_signals",
]
