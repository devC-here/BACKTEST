#!/usr/bin/env python3
"""
Adaptive Moving Average & Directional-State Families (`DX_01..DX_03`)
======================================================================
All-pair M60-M480 strictly-causal strategy families (`144` total configs) built
exclusively on reusable primitives from `ta_edge_sop.lib` with `roll_flat = -1`,
`atr_max = 1.80`, and zero sub-spread clipping:
  - `DX_01` (`HULL_MA_SLOPE_CHOP_TREND`, 48 configs):
      Uses `hma(c, hma_p)` with ATR-normalized `linreg_slope(hma, 5) / atr14`
      and `choppiness_index(h, l, c, 14) <= chop_th` aligned with `h4_bull` /
      `h4_bear` on fresh slope breakouts or HMA pullbacks.
  - `DX_02` (`KAMA_VIDYA_ADAPTIVE_CROSS_PULLBACK`, 48 configs):
      Uses `kama(c, kama_er, 2, 30)` and `vidya(c, vidya_p, cmo_p)` trend
      alignment with `rsi(5)` reclaim near `kama` guarded by
      `h4_not_strong_bear` / `h4_not_strong_bull`.
  - `DX_03` (`PSAR_FLIP_ALLIGATOR_MOMENTUM`, 48 configs):
      Uses causal `psar(h, l)` direction flips/resumptions aligned with
      Bill Williams `alligator(h, l)` (`lips > teeth > jaw` / `<`),
      `body_ratio >= br_th`, and `ibs` confirmation.
"""
from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from ta_edge_sop.lib import (
    HTF_REGIME_KEYS,
    alligator,
    atr,
    body_ratio,
    calc_ibs,
    cartesian_grid,
    choppiness_index,
    dispatch_family_signals,
    ensure_base_ind,
    hma,
    kama,
    linreg_slope,
    psar,
    rsi,
    session_mask,
    shift_past,
    vidya,
)

FAM_ADAPTIVE_MA_NAMES: Dict[str, str] = {
    "DX_01": "HULL_MA_SLOPE_CHOP_TREND",
    "DX_02": "KAMA_VIDYA_ADAPTIVE_CROSS_PULLBACK",
    "DX_03": "PSAR_FLIP_ALLIGATOR_MOMENTUM",
}

_DX1_HMA_PERIODS: Tuple[int, ...] = (16, 25)
_DX1_REGIME_CFGS: Tuple[Tuple[float, float], ...] = (
    (50.0, 0.03),
    (56.0, 0.07),
    (46.0, 0.05),
)
_DX2_ADAPT_CFGS: Tuple[Tuple[int, int, int], ...] = (
    (10, 24, 10),
    (14, 30, 14),
)
_DX3_AF_CFGS: Tuple[Tuple[float, float], ...] = (
    (0.015, 0.15),
    (0.020, 0.20),
    (0.030, 0.25),
)

_SWING_EXITS: Tuple[Tuple[str, float, float, int], ...] = (
    ("chandelier_22", 1.7, 4.2, 40),
    ("be_ratchet", 1.6, 3.8, 36),
    ("tp_time", 1.9, 4.8, 50),
    ("ind_exit", 1.7, 4.0, 38),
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


def build_fam_adaptive_ma_grid(fam: str) -> List[Dict[str, Any]]:
    """Build parameter grids for `DX_01` (48), `DX_02` (48), and `DX_03` (48)."""
    code = str(fam).upper()
    if code == "DX_01":
        raw = _expand_exit_grid(
            _SWING_EXITS,
            hma_p=_DX1_HMA_PERIODS,
            regime_cfg=_DX1_REGIME_CFGS,
            sess=("all_clean", "lon_ny"),
        )
        for row in raw:
            chop_th, slope_th = row.pop("regime_cfg")
            row["chop_th"] = chop_th
            row["slope_th"] = slope_th
        return raw

    if code == "DX_02":
        raw = _expand_exit_grid(
            _SWING_EXITS,
            adapt_cfg=_DX2_ADAPT_CFGS,
            r_th=(36.0, 44.0, 52.0),
            sess=("all_clean", "lon_ny"),
        )
        for row in raw:
            kama_er, vidya_p, cmo_p = row.pop("adapt_cfg")
            row["kama_er"] = kama_er
            row["vidya_p"] = vidya_p
            row["cmo_p"] = cmo_p
        return raw

    if code == "DX_03":
        raw = _expand_exit_grid(
            _SWING_EXITS,
            af_cfg=_DX3_AF_CFGS,
            br_th=(0.28, 0.42),
            sess=("all_clean", "lon_ny"),
        )
        for row in raw:
            af_step, af_max = row.pop("af_cfg")
            row["af_step"] = af_step
            row["af_max"] = af_max
        return raw

    return []


def _safe_atr14(ind: Dict[str, Any]) -> np.ndarray:
    """Return causal ATR(14) floored safely while preserving leading NaNs."""
    if "atr14" in ind:
        a = np.asarray(ind["atr14"], dtype=np.float64)
    else:
        a = atr(ind["h"], ind["l"], ind["c"], 14)
    return np.where(np.isfinite(a), np.maximum(a, 1e-12), np.nan)


def _hma_norm_slope(
    c: np.ndarray,
    atr_safe: np.ndarray,
    hma_p: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute causal `hma(c, hma_p)` and ATR-normalized `linreg_slope(hma, 5)`."""
    h_ma = hma(c, hma_p)
    slp = linreg_slope(h_ma, 5)
    with np.errstate(invalid="ignore", divide="ignore"):
        slp_norm = np.where(np.isfinite(slp) & np.isfinite(atr_safe), slp / atr_safe, np.nan)
    return h_ma, slp_norm


def _shift_dir_prev(sar_dir: np.ndarray) -> np.ndarray:
    """Lag `int8` SAR direction by 1 bar with `0` sentinel at bar `0`."""
    prev_dir = np.zeros(len(sar_dir), dtype=np.int8)
    if len(sar_dir) > 1:
        prev_dir[1:] = sar_dir[:-1]
    return prev_dir


def _precompute_dx01(ctx: Dict[str, Any], ind: Dict[str, Any]) -> None:
    h, l, c = ind["h"], ind["l"], ind["c"]
    atr_safe = _safe_atr14(ind)
    ind["dx1_chop14"] = choppiness_index(h, l, c, 14)
    ind["dx1_pl"] = shift_past(l, 1)
    ind["dx1_ph"] = shift_past(h, 1)
    for hp in _DX1_HMA_PERIODS:
        h_ma, slp_norm = _hma_norm_slope(c, atr_safe, hp)
        ind[f"dx1_hma_{hp}"] = h_ma
        ind[f"dx1_phma_{hp}"] = shift_past(h_ma, 1)
        ind[f"dx1_slp_{hp}"] = slp_norm
        ind[f"dx1_pslp_{hp}"] = shift_past(slp_norm, 1)


def _precompute_dx02(ctx: Dict[str, Any], ind: Dict[str, Any]) -> None:
    h, l, c = ind["h"], ind["l"], ind["c"]
    r5 = rsi(c, 5)
    ind["dx2_r5"] = r5
    ind["dx2_pr5"] = shift_past(r5, 1)
    ind["dx2_pl"] = shift_past(l, 1)
    ind["dx2_ph"] = shift_past(h, 1)
    for kama_er, vidya_p, cmo_p in _DX2_ADAPT_CFGS:
        tag = f"{kama_er}_{vidya_p}_{cmo_p}"
        k_val = kama(c, er_p=kama_er, fast=2, slow=30)
        v_val = vidya(c, p=vidya_p, cmo_p=cmo_p)
        ind[f"dx2_k_{tag}"] = k_val
        ind[f"dx2_pk_{tag}"] = shift_past(k_val, 1)
        ind[f"dx2_v_{tag}"] = v_val
        ind[f"dx2_pv_{tag}"] = shift_past(v_val, 1)


def _precompute_dx03(ctx: Dict[str, Any], ind: Dict[str, Any]) -> None:
    o, h, l, c = ind["o"], ind["h"], ind["l"], ind["c"]
    ind["dx3_br"] = body_ratio(o, h, l, c)
    jaw, teeth, lips = alligator(h, l)
    ind["dx3_jaw"] = jaw
    ind["dx3_teeth"] = teeth
    ind["dx3_lips"] = lips
    ind["dx3_pjaw"] = shift_past(jaw, 1)
    ind["dx3_pteeth"] = shift_past(teeth, 1)
    ind["dx3_plips"] = shift_past(lips, 1)
    for af_step, af_max in _DX3_AF_CFGS:
        tag = f"{af_step:.3f}_{af_max:.2f}"
        sar_val, sar_dir = psar(h, l, af_start=af_step, af_step=af_step, af_max=af_max)
        ind[f"dx3_sar_{tag}"] = sar_val
        ind[f"dx3_dir_{tag}"] = sar_dir
        ind[f"dx3_pdir_{tag}"] = _shift_dir_prev(sar_dir)


_PRECOMPUTE_MAP = {
    "DX_01": _precompute_dx01,
    "DX_02": _precompute_dx02,
    "DX_03": _precompute_dx03,
}


def precompute_fam_adaptive_ma_indicators(
    fam: str,
    ctx: Dict[str, Any],
    ind: Dict[str, Any],
) -> Dict[str, Any]:
    """Precompute strictly causal `DX_01..DX_03` indicators onto `ind` and return `ind`."""
    code = str(fam).upper()
    ensure_base_ind(ctx, ind, htf_keys=HTF_REGIME_KEYS)
    if int(ind["n"]) == 0 or len(ind["c"]) == 0:
        return ind
    fn = _PRECOMPUTE_MAP.get(code)
    if fn is not None:
        fn(ctx, ind)
    return ind


def _signals_dx01(
    ind: Dict[str, Any],
    params: Dict[str, Any],
    base: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate `DX_01` Hull MA slope + choppiness trend signals."""
    o = np.asarray(ind["o"], dtype=np.float64)
    h = np.asarray(ind["h"], dtype=np.float64)
    l = np.asarray(ind["l"], dtype=np.float64)
    c = np.asarray(ind["c"], dtype=np.float64)
    ibs = np.asarray(ind["ibs"], dtype=np.float64) if "ibs" in ind else calc_ibs(h, l, c)
    atr_safe = _safe_atr14(ind)
    sess_ok = session_mask(np.asarray(ind["o_hr"], dtype=np.int8), str(params.get("sess", "all_clean")))

    hma_p = int(params.get("hma_p", 16))
    chop_th = float(params.get("chop_th", 52.0))
    slope_th = float(params.get("slope_th", 0.05))

    chop14 = np.asarray(ind["dx1_chop14"], dtype=np.float64) if "dx1_chop14" in ind else choppiness_index(h, l, c, 14)
    pl = np.asarray(ind["dx1_pl"], dtype=np.float64) if "dx1_pl" in ind else shift_past(l, 1)
    ph = np.asarray(ind["dx1_ph"], dtype=np.float64) if "dx1_ph" in ind else shift_past(h, 1)

    if f"dx1_slp_{hma_p}" in ind:
        h_ma = np.asarray(ind[f"dx1_hma_{hma_p}"], dtype=np.float64)
        phma = np.asarray(ind[f"dx1_phma_{hma_p}"], dtype=np.float64)
        slp = np.asarray(ind[f"dx1_slp_{hma_p}"], dtype=np.float64)
        pslp = np.asarray(ind[f"dx1_pslp_{hma_p}"], dtype=np.float64)
    else:
        h_ma, slp = _hma_norm_slope(c, atr_safe, hma_p)
        phma = shift_past(h_ma, 1)
        pslp = shift_past(slp, 1)

    with np.errstate(invalid="ignore"):
        valid = (
            np.isfinite(h_ma)
            & np.isfinite(slp)
            & np.isfinite(pslp)
            & np.isfinite(chop14)
            & np.isfinite(atr_safe)
            & np.isfinite(ibs)
        )
        chop_ok = valid & (chop14 <= chop_th)
        pb_l = (l <= h_ma + 0.35 * atr_safe) | (np.isfinite(pl) & np.isfinite(phma) & (pl <= phma + 0.35 * atr_safe))
        pb_s = (h >= h_ma - 0.35 * atr_safe) | (np.isfinite(ph) & np.isfinite(phma) & (ph >= phma - 0.35 * atr_safe))

        trig_l = (pslp < slope_th) | pb_l
        trig_s = (pslp > -slope_th) | pb_s

        sig_l = (
            base
            & sess_ok
            & chop_ok
            & (slp >= slope_th)
            & trig_l
            & (c > h_ma)
            & (c > o)
            & (ibs >= 0.54)
            & np.asarray(ind["h4_bull"], dtype=bool)
        )
        sig_s = (
            base
            & sess_ok
            & chop_ok
            & (slp <= -slope_th)
            & trig_s
            & (c < h_ma)
            & (c < o)
            & (ibs <= 0.46)
            & np.asarray(ind["h4_bear"], dtype=bool)
        )
        el = (np.isfinite(slp) & np.isfinite(h_ma) & ((slp <= 0.0) | (c < h_ma))).astype(np.uint8)
        ex_s = (np.isfinite(slp) & np.isfinite(h_ma) & ((slp >= 0.0) | (c > h_ma))).astype(np.uint8)
    return sig_l, sig_s, el, ex_s


def _signals_dx02(
    ind: Dict[str, Any],
    params: Dict[str, Any],
    base: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate `DX_02` KAMA + VIDYA adaptive alignment pullback signals."""
    o = np.asarray(ind["o"], dtype=np.float64)
    h = np.asarray(ind["h"], dtype=np.float64)
    l = np.asarray(ind["l"], dtype=np.float64)
    c = np.asarray(ind["c"], dtype=np.float64)
    ibs = np.asarray(ind["ibs"], dtype=np.float64) if "ibs" in ind else calc_ibs(h, l, c)
    atr_safe = _safe_atr14(ind)
    sess_ok = session_mask(np.asarray(ind["o_hr"], dtype=np.int8), str(params.get("sess", "all_clean")))

    kama_er = int(params.get("kama_er", 10))
    vidya_p = int(params.get("vidya_p", 24))
    cmo_p = int(params.get("cmo_p", 10))
    r_th = float(params.get("r_th", 44.0))
    tag = f"{kama_er}_{vidya_p}_{cmo_p}"

    r5 = np.asarray(ind["dx2_r5"], dtype=np.float64) if "dx2_r5" in ind else rsi(c, 5)
    pr5 = np.asarray(ind["dx2_pr5"], dtype=np.float64) if "dx2_pr5" in ind else shift_past(r5, 1)
    pl = np.asarray(ind["dx2_pl"], dtype=np.float64) if "dx2_pl" in ind else shift_past(l, 1)
    ph = np.asarray(ind["dx2_ph"], dtype=np.float64) if "dx2_ph" in ind else shift_past(h, 1)

    if f"dx2_k_{tag}" in ind:
        k_val = np.asarray(ind[f"dx2_k_{tag}"], dtype=np.float64)
        pk = np.asarray(ind[f"dx2_pk_{tag}"], dtype=np.float64)
        v_val = np.asarray(ind[f"dx2_v_{tag}"], dtype=np.float64)
        pv = np.asarray(ind[f"dx2_pv_{tag}"], dtype=np.float64)
    else:
        k_val = kama(c, er_p=kama_er, fast=2, slow=30)
        pk = shift_past(k_val, 1)
        v_val = vidya(c, p=vidya_p, cmo_p=cmo_p)
        pv = shift_past(v_val, 1)

    with np.errstate(invalid="ignore"):
        valid = (
            np.isfinite(k_val)
            & np.isfinite(pk)
            & np.isfinite(v_val)
            & np.isfinite(pv)
            & np.isfinite(r5)
            & np.isfinite(pr5)
            & np.isfinite(atr_safe)
            & np.isfinite(ibs)
        )
        cross_l = (pk <= pv) & (k_val > v_val) & (c > k_val) & (r5 > pr5)
        cross_s = (pk >= pv) & (k_val < v_val) & (c < k_val) & (r5 < pr5)
        pb_l = (
            (k_val > v_val)
            & ((l <= k_val + 0.65 * atr_safe) | (np.isfinite(pl) & (pl <= pk + 0.65 * atr_safe)))
            & (c >= k_val - 0.25 * atr_safe)
            & (pr5 <= r_th)
            & (r5 > pr5)
        )
        pb_s = (
            (k_val < v_val)
            & ((h >= k_val - 0.65 * atr_safe) | (np.isfinite(ph) & (ph >= pk - 0.65 * atr_safe)))
            & (c <= k_val + 0.25 * atr_safe)
            & (pr5 >= (100.0 - r_th))
            & (r5 < pr5)
        )

        sig_l = (
            base
            & sess_ok
            & valid
            & (cross_l | pb_l)
            & (c > o)
            & (ibs >= 0.52)
            & np.asarray(ind["h4_not_strong_bear"], dtype=bool)
        )
        sig_s = (
            base
            & sess_ok
            & valid
            & (cross_s | pb_s)
            & (c < o)
            & (ibs <= 0.48)
            & np.asarray(ind["h4_not_strong_bull"], dtype=bool)
        )
        el = (np.isfinite(k_val) & np.isfinite(v_val) & (k_val < v_val) & (c < v_val)).astype(np.uint8)
        ex_s = (np.isfinite(k_val) & np.isfinite(v_val) & (k_val > v_val) & (c > v_val)).astype(np.uint8)
    return sig_l, sig_s, el, ex_s


def _signals_dx03(
    ind: Dict[str, Any],
    params: Dict[str, Any],
    base: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate `DX_03` Parabolic SAR flip + causal Alligator momentum signals."""
    o = np.asarray(ind["o"], dtype=np.float64)
    h = np.asarray(ind["h"], dtype=np.float64)
    l = np.asarray(ind["l"], dtype=np.float64)
    c = np.asarray(ind["c"], dtype=np.float64)
    ibs = np.asarray(ind["ibs"], dtype=np.float64) if "ibs" in ind else calc_ibs(h, l, c)
    sess_ok = session_mask(np.asarray(ind["o_hr"], dtype=np.int8), str(params.get("sess", "all_clean")))

    af_step = float(params.get("af_step", 0.02))
    af_max = float(params.get("af_max", 0.20))
    br_th = float(params.get("br_th", 0.40))
    tag = f"{af_step:.3f}_{af_max:.2f}"

    br = np.asarray(ind["dx3_br"], dtype=np.float64) if "dx3_br" in ind else body_ratio(o, h, l, c)
    if "dx3_jaw" in ind:
        jaw = np.asarray(ind["dx3_jaw"], dtype=np.float64)
        teeth = np.asarray(ind["dx3_teeth"], dtype=np.float64)
        lips = np.asarray(ind["dx3_lips"], dtype=np.float64)
        pjaw = np.asarray(ind["dx3_pjaw"], dtype=np.float64)
        pteeth = np.asarray(ind["dx3_pteeth"], dtype=np.float64)
        plips = np.asarray(ind["dx3_plips"], dtype=np.float64)
    else:
        jaw, teeth, lips = alligator(h, l)
        pjaw = shift_past(jaw, 1)
        pteeth = shift_past(teeth, 1)
        plips = shift_past(lips, 1)

    if f"dx3_sar_{tag}" in ind:
        sar_val = np.asarray(ind[f"dx3_sar_{tag}"], dtype=np.float64)
        sar_dir = np.asarray(ind[f"dx3_dir_{tag}"], dtype=np.int8)
        prev_dir = np.asarray(ind[f"dx3_pdir_{tag}"], dtype=np.int8)
    else:
        sar_val, sar_dir = psar(h, l, af_start=af_step, af_step=af_step, af_max=af_max)
        prev_dir = _shift_dir_prev(sar_dir)

    with np.errstate(invalid="ignore"):
        fin_gator = np.isfinite(jaw) & np.isfinite(teeth) & np.isfinite(lips)
        fin_pgator = np.isfinite(pjaw) & np.isfinite(pteeth) & np.isfinite(plips)
        gator_bull = fin_gator & (lips > teeth) & (teeth > jaw)
        gator_bear = fin_gator & (lips < teeth) & (teeth < jaw)
        pgator_bull = fin_pgator & (plips > pteeth) & (pteeth > pjaw)
        pgator_bear = fin_pgator & (plips < pteeth) & (pteeth < pjaw)

        flip_l = (prev_dir == -1) & (sar_dir == 1)
        flip_s = (prev_dir == 1) & (sar_dir == -1)
        align_l = (sar_dir == 1) & gator_bull & (~pgator_bull)
        align_s = (sar_dir == -1) & gator_bear & (~pgator_bear)

        valid = np.isfinite(sar_val) & np.isfinite(br) & np.isfinite(ibs)
        sig_l = (
            base
            & sess_ok
            & valid
            & gator_bull
            & (flip_l | align_l)
            & (c > sar_val)
            & (br >= br_th)
            & (c > o)
            & (ibs >= 0.52)
            & np.asarray(ind["h4_not_strong_bear"], dtype=bool)
        )
        sig_s = (
            base
            & sess_ok
            & valid
            & gator_bear
            & (flip_s | align_s)
            & (c < sar_val)
            & (br >= br_th)
            & (c < o)
            & (ibs <= 0.48)
            & np.asarray(ind["h4_not_strong_bull"], dtype=bool)
        )
        el = ((sar_dir == -1) | (np.isfinite(teeth) & (c < teeth))).astype(np.uint8)
        ex_s = ((sar_dir == 1) | (np.isfinite(teeth) & (c > teeth))).astype(np.uint8)
    return sig_l, sig_s, el, ex_s


_SIGNAL_MAP = {
    "DX_01": _signals_dx01,
    "DX_02": _signals_dx02,
    "DX_03": _signals_dx03,
}


def compute_fam_adaptive_ma_signals(
    fam: str,
    ind: Dict[str, Any],
    params: Dict[str, Any],
    base_ok: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute strictly causal `(sig_l, sig_s, el, ex_s)` for `DX_01..DX_03`."""
    return dispatch_family_signals(fam, ind, params, base_ok, _SIGNAL_MAP)


__all__ = [
    "FAM_ADAPTIVE_MA_NAMES",
    "build_fam_adaptive_ma_grid",
    "precompute_fam_adaptive_ma_indicators",
    "compute_fam_adaptive_ma_signals",
]
