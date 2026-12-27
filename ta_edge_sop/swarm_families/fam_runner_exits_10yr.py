#!/usr/bin/env python3
"""
Runner-Exit Strictly-Causal Trend & Breakout Strategy Families (`ZX_01..ZX_03`)
===============================================================================
All-pair M60-M240 runner-exit strategy families (`144` total configs: `48` per
family) built exclusively on reusable strictly-causal primitives from
`ta_edge_sop.lib` with `prog_lock = 1`, `roll_flat = -1`, `atr_max = 1.80`, zero
sub-spread clipping, and wide runner exit sweeps (`trail_fast_cut`,
`chandelier_22`, `be_ratchet`, `chandelier_15`):
  - `ZX_01` (`RUNNER_HMA_VORTEX_FISHER_TRIAD`, 48 configs):
      Combines `hma` trend slope, `vortex` directional alignment, `ehlers_fisher`
      pullback turn triggers (`fisher > fisher_sig` / `fisher < fisher_sig`), and
      `h4_bull`/`h4_bear` regime alignment.
  - `ZX_02` (`RUNNER_KAMA_AVWAP_RENKO_ALIGN`, 48 configs):
      Combines `kama` adaptive trend slope, `anchored_vwap_weekly` institutional
      bias, `causal_atr_renko` fresh brick advancement (`renko_streak` /
      `renko_flip`), `ibs`/`body_ratio` bar strength, and `h4_bull`/`h4_bear`.
  - `ZX_03` (`RUNNER_ALLIGATOR_AO_STOP_TRIGGER`, 48 configs):
      Combines strictly causal past-shifted `alligator(h, l)` mouth alignment
      and `awesome_osc(h, l)` saucer/zero-cross momentum setups armed via
      `arm_stop_breakout_entries(...)` and gated by `h4_bull`/`h4_bear`.
"""
from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from ta_edge_sop.lib import (
    HTF_REGIME_KEYS,
    alligator,
    anchored_vwap_weekly,
    arm_stop_breakout_entries,
    atr,
    awesome_osc,
    body_ratio,
    calc_ibs,
    cartesian_grid,
    causal_atr_renko,
    dispatch_family_signals,
    ehlers_fisher,
    ensure_base_ind,
    hma,
    kama,
    resolve_c_dow,
    resolve_ts_ms,
    resolve_vol,
    session_mask,
    shift_past,
    vortex,
)

FAM_RUNNER_EXITS_NAMES: Dict[str, str] = {
    "ZX_01": "RUNNER_HMA_VORTEX_FISHER_TRIAD",
    "ZX_02": "RUNNER_KAMA_AVWAP_RENKO_ALIGN",
    "ZX_03": "RUNNER_ALLIGATOR_AO_STOP_TRIGGER",
}

_RUNNER_EXIT_PROFILES: Tuple[Tuple[str, float, float, int], ...] = (
    ("trail_fast_cut", 1.6, 4.4, 44),
    ("chandelier_22", 1.9, 5.2, 56),
    ("be_ratchet", 1.7, 4.6, 48),
    ("chandelier_15", 1.7, 4.4, 42),
)

_ZX1_HMA_PERIODS: Tuple[int, ...] = (16, 26, 36)
_ZX1_FISHER_PERIODS: Tuple[int, ...] = (10, 14)
_ZX1_VORTEX_P: int = 14
_ZX1_VI_DIFF: float = 0.02
_ZX1_FISH_TH: float = 2.40

_ZX2_ER_PERIODS: Tuple[int, ...] = (10, 16)
_ZX2_BRICK_MULTS: Tuple[float, ...] = (0.75, 1.00, 1.25)


def _expand_exit_grid(
    exits: Tuple[Tuple[str, float, float, int], ...] = _RUNNER_EXIT_PROFILES,
    **axes: Sequence[Any],
) -> List[Dict[str, Any]]:
    """Builds flat parameter dicts with `prog_lock=1` across runner exit tuples."""
    grid: List[Dict[str, Any]] = []
    for row in cartesian_grid(**axes, _exit=exits):
        ex_m, sl_m, tp_m, mh = row.pop("_exit")
        row["exit_mode"] = ex_m
        row["sl_m"] = sl_m
        row["tp_m"] = tp_m
        row["max_hold"] = mh
        row["atr_max"] = 1.80
        row["roll_flat"] = -1
        row["prog_lock"] = 1
        grid.append(row)
    return grid


def build_fam_runner_exits_grid(fam: str) -> List[Dict[str, Any]]:
    """Builds parameter grids for `ZX_01` (48), `ZX_02` (48), and `ZX_03` (48)."""
    code = str(fam).upper()
    if code == "ZX_01":
        return _expand_exit_grid(
            _RUNNER_EXIT_PROFILES,
            hma_p=_ZX1_HMA_PERIODS,
            fish_p=_ZX1_FISHER_PERIODS,
            sess=("all_clean", "lon_ny"),
        )
    if code == "ZX_02":
        return _expand_exit_grid(
            _RUNNER_EXIT_PROFILES,
            er_p=_ZX2_ER_PERIODS,
            brick_mult=_ZX2_BRICK_MULTS,
            br_min=(0.30, 0.45),
        )
    if code == "ZX_03":
        return _expand_exit_grid(
            _RUNNER_EXIT_PROFILES,
            ao_mode=("saucer", "zero_cross"),
            window=(3, 5, 7),
            sess=("all_clean", "lon_ny"),
        )
    return []


def _get_atr14(ind: Dict[str, Any]) -> np.ndarray:
    """Returns cached `atr14` or computes it causally from OHLC arrays."""
    if "atr14" in ind:
        return np.asarray(ind["atr14"], dtype=np.float64)
    return atr(ind["h"], ind["l"], ind["c"], 14)


def _precompute_zx01(ctx: Dict[str, Any], ind: Dict[str, Any]) -> None:
    h, l, c = ind["h"], ind["l"], ind["c"]
    for hp in _ZX1_HMA_PERIODS:
        hma_v = hma(c, hp)
        ind[f"zx1_hma_{hp}"] = hma_v
        ind[f"zx1_phma_{hp}"] = shift_past(hma_v, 1)
    vi_p, vi_m = vortex(h, l, c, _ZX1_VORTEX_P)
    ind["zx1_vi_p"] = vi_p
    ind["zx1_vi_m"] = vi_m
    for fp in _ZX1_FISHER_PERIODS:
        fish, fish_sig = ehlers_fisher(h, l, fp)
        ind[f"zx1_fish_{fp}"] = fish
        ind[f"zx1_fsig_{fp}"] = fish_sig


def _precompute_zx02(ctx: Dict[str, Any], ind: Dict[str, Any]) -> None:
    o, h, l, c = ind["o"], ind["h"], ind["l"], ind["c"]
    n = int(ind["n"])
    atr14 = _get_atr14(ind)
    ts_ms = resolve_ts_ms(ctx, ind, n)
    c_dow = resolve_c_dow(ctx, ind, ts_ms, n)
    vol = resolve_vol(ctx, ind, n)
    ind["c_dow"] = c_dow
    ind["vol"] = vol
    if ts_ms is not None and "close_time_ms" not in ind:
        ind["close_time_ms"] = ts_ms
    ind["zx2_avwap_wk"] = anchored_vwap_weekly(h, l, c, vol, c_dow, ts_ms)
    ind["zx2_br"] = body_ratio(o, h, l, c)
    for ep in _ZX2_ER_PERIODS:
        kv = kama(c, er_p=ep, fast=2, slow=30)
        ind[f"zx2_kama_{ep}"] = kv
        ind[f"zx2_pkama_{ep}"] = shift_past(kv, 1)
    for bm in _ZX2_BRICK_MULTS:
        tag = f"{bm:.2f}"
        r_dir, r_streak, _, _ = causal_atr_renko(c, atr14, brick_mult=bm)
        ind[f"zx2_rdir_{tag}"] = r_dir
        ind[f"zx2_rstr_{tag}"] = r_streak
        ind[f"zx2_prstr_{tag}"] = shift_past(r_streak.astype(np.float64), 1)


def _precompute_zx03(ctx: Dict[str, Any], ind: Dict[str, Any]) -> None:
    h, l = ind["h"], ind["l"]
    jaw, teeth, lips = alligator(h, l)
    ao = awesome_osc(h, l)
    ind["zx3_jaw"] = jaw
    ind["zx3_teeth"] = teeth
    ind["zx3_lips"] = lips
    ind["zx3_ao"] = ao
    ind["zx3_pao"] = shift_past(ao, 1)


_PRECOMPUTE_MAP = {
    "ZX_01": _precompute_zx01,
    "ZX_02": _precompute_zx02,
    "ZX_03": _precompute_zx03,
}


def precompute_fam_runner_exits_indicators(
    fam: str,
    ctx: Dict[str, Any],
    ind: Dict[str, Any],
) -> Dict[str, Any]:
    """Precomputes strictly causal `ZX_01..ZX_03` indicators onto `ind` and returns `ind`."""
    code = str(fam).upper()
    ensure_base_ind(ctx, ind, htf_keys=HTF_REGIME_KEYS)
    if int(ind["n"]) == 0 or len(ind["c"]) == 0:
        return ind
    fn = _PRECOMPUTE_MAP.get(code)
    if fn is not None:
        fn(ctx, ind)
    return ind


def _signals_zx01(
    ind: Dict[str, Any],
    params: Dict[str, Any],
    base: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    h = np.asarray(ind["h"], dtype=np.float64)
    l = np.asarray(ind["l"], dtype=np.float64)
    c = np.asarray(ind["c"], dtype=np.float64)
    sess_ok = session_mask(np.asarray(ind["o_hr"], dtype=np.int8), str(params.get("sess", "all_clean")))

    hma_p = int(params.get("hma_p", 26))
    fish_p = int(params.get("fish_p", 10))
    vi_diff = float(params.get("vi_diff", _ZX1_VI_DIFF))
    fish_th = float(params.get("fish_th", _ZX1_FISH_TH))

    if f"zx1_hma_{hma_p}" in ind and f"zx1_phma_{hma_p}" in ind:
        hma_v = np.asarray(ind[f"zx1_hma_{hma_p}"], dtype=np.float64)
        phma = np.asarray(ind[f"zx1_phma_{hma_p}"], dtype=np.float64)
    else:
        hma_v = hma(c, hma_p)
        phma = shift_past(hma_v, 1)

    if "zx1_vi_p" in ind and "zx1_vi_m" in ind:
        vi_p = np.asarray(ind["zx1_vi_p"], dtype=np.float64)
        vi_m = np.asarray(ind["zx1_vi_m"], dtype=np.float64)
    else:
        vi_p, vi_m = vortex(h, l, c, _ZX1_VORTEX_P)

    if f"zx1_fish_{fish_p}" in ind and f"zx1_fsig_{fish_p}" in ind:
        fish = np.asarray(ind[f"zx1_fish_{fish_p}"], dtype=np.float64)
        fsig = np.asarray(ind[f"zx1_fsig_{fish_p}"], dtype=np.float64)
    else:
        fish, fsig = ehlers_fisher(h, l, fish_p)

    h4_bull = np.asarray(ind["h4_bull"], dtype=bool)
    h4_bear = np.asarray(ind["h4_bear"], dtype=bool)

    with np.errstate(invalid="ignore"):
        valid = (
            np.isfinite(hma_v)
            & np.isfinite(phma)
            & np.isfinite(vi_p)
            & np.isfinite(vi_m)
            & np.isfinite(fish)
            & np.isfinite(fsig)
        )
        sig_l = (
            base
            & sess_ok
            & valid
            & (hma_v > phma)
            & (c > hma_v)
            & ((vi_p - vi_m) >= vi_diff)
            & (fsig <= fish_th)
            & (fish > fsig)
            & h4_bull
        )
        sig_s = (
            base
            & sess_ok
            & valid
            & (hma_v < phma)
            & (c < hma_v)
            & ((vi_m - vi_p) >= vi_diff)
            & (fsig >= -fish_th)
            & (fish < fsig)
            & h4_bear
        )
        el = (np.isfinite(hma_v) & np.isfinite(vi_p) & np.isfinite(vi_m) & (c < hma_v) & (vi_m > vi_p)).astype(np.uint8)
        ex_s = (np.isfinite(hma_v) & np.isfinite(vi_p) & np.isfinite(vi_m) & (c > hma_v) & (vi_p > vi_m)).astype(np.uint8)
    return sig_l, sig_s, el, ex_s


def _signals_zx02(
    ind: Dict[str, Any],
    params: Dict[str, Any],
    base: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    o = np.asarray(ind["o"], dtype=np.float64)
    h = np.asarray(ind["h"], dtype=np.float64)
    l = np.asarray(ind["l"], dtype=np.float64)
    c = np.asarray(ind["c"], dtype=np.float64)
    n = len(c)
    ibs = np.asarray(ind["ibs"], dtype=np.float64) if "ibs" in ind else calc_ibs(h, l, c)
    br = np.asarray(ind["zx2_br"], dtype=np.float64) if "zx2_br" in ind else body_ratio(o, h, l, c)

    er_p = int(params.get("er_p", 10))
    bm = float(params.get("brick_mult", 1.00))
    br_min = float(params.get("br_min", 0.30))
    bm_tag = f"{bm:.2f}"

    if "zx2_avwap_wk" in ind:
        avwap_wk = np.asarray(ind["zx2_avwap_wk"], dtype=np.float64)
    else:
        ts_ms = resolve_ts_ms({}, ind, n)
        c_dow = np.asarray(ind["c_dow"], dtype=np.int8) if "c_dow" in ind else resolve_c_dow({}, ind, ts_ms, n)
        vol = np.asarray(ind["vol"], dtype=np.float64) if "vol" in ind else resolve_vol({}, ind, n)
        avwap_wk = anchored_vwap_weekly(h, l, c, vol, c_dow, ts_ms)

    if f"zx2_kama_{er_p}" in ind and f"zx2_pkama_{er_p}" in ind:
        kv = np.asarray(ind[f"zx2_kama_{er_p}"], dtype=np.float64)
        pkv = np.asarray(ind[f"zx2_pkama_{er_p}"], dtype=np.float64)
    else:
        kv = kama(c, er_p=er_p, fast=2, slow=30)
        pkv = shift_past(kv, 1)

    if f"zx2_rdir_{bm_tag}" in ind and f"zx2_rstr_{bm_tag}" in ind and f"zx2_prstr_{bm_tag}" in ind:
        r_dir = np.asarray(ind[f"zx2_rdir_{bm_tag}"], dtype=np.int8)
        r_streak = np.asarray(ind[f"zx2_rstr_{bm_tag}"], dtype=np.int32)
        pr_streak = np.asarray(ind[f"zx2_prstr_{bm_tag}"], dtype=np.float64)
    else:
        atr14 = _get_atr14(ind)
        r_dir, r_streak, _, _ = causal_atr_renko(c, atr14, brick_mult=bm)
        pr_streak = shift_past(r_streak.astype(np.float64), 1)

    h4_bull = np.asarray(ind["h4_bull"], dtype=bool)
    h4_bear = np.asarray(ind["h4_bear"], dtype=bool)

    with np.errstate(invalid="ignore"):
        valid = (
            np.isfinite(kv)
            & np.isfinite(pkv)
            & np.isfinite(avwap_wk)
            & np.isfinite(pr_streak)
            & np.isfinite(ibs)
            & np.isfinite(br)
        )
        r_str_f = r_streak.astype(np.float64)
        sig_l = (
            base
            & valid
            & (kv > pkv)
            & (c > kv)
            & (c > avwap_wk)
            & (r_dir == 1)
            & (r_str_f > pr_streak)
            & (ibs >= 0.54)
            & (br >= br_min)
            & h4_bull
        )
        sig_s = (
            base
            & valid
            & (kv < pkv)
            & (c < kv)
            & (c < avwap_wk)
            & (r_dir == -1)
            & (r_str_f < pr_streak)
            & (ibs <= 0.46)
            & (br >= br_min)
            & h4_bear
        )
    el = (r_dir == -1).astype(np.uint8)
    ex_s = (r_dir == 1).astype(np.uint8)
    return sig_l, sig_s, el, ex_s


def _signals_zx03(
    ind: Dict[str, Any],
    params: Dict[str, Any],
    base: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    h = np.asarray(ind["h"], dtype=np.float64)
    l = np.asarray(ind["l"], dtype=np.float64)
    c = np.asarray(ind["c"], dtype=np.float64)
    sess_ok = session_mask(np.asarray(ind["o_hr"], dtype=np.int8), str(params.get("sess", "all_clean")))

    ao_mode = str(params.get("ao_mode", "saucer"))
    window = int(params.get("window", 5))

    if "zx3_jaw" in ind and "zx3_teeth" in ind and "zx3_lips" in ind:
        jaw = np.asarray(ind["zx3_jaw"], dtype=np.float64)
        teeth = np.asarray(ind["zx3_teeth"], dtype=np.float64)
        lips = np.asarray(ind["zx3_lips"], dtype=np.float64)
    else:
        jaw, teeth, lips = alligator(h, l)

    if "zx3_ao" in ind and "zx3_pao" in ind:
        ao = np.asarray(ind["zx3_ao"], dtype=np.float64)
        pao = np.asarray(ind["zx3_pao"], dtype=np.float64)
    else:
        ao = awesome_osc(h, l)
        pao = shift_past(ao, 1)

    h4_bull = np.asarray(ind["h4_bull"], dtype=bool)
    h4_bear = np.asarray(ind["h4_bear"], dtype=bool)
    h4_nsb = np.asarray(ind["h4_not_strong_bear"], dtype=bool)
    h4_nsu = np.asarray(ind["h4_not_strong_bull"], dtype=bool)

    with np.errstate(invalid="ignore"):
        valid = (
            np.isfinite(jaw)
            & np.isfinite(teeth)
            & np.isfinite(lips)
            & np.isfinite(ao)
            & np.isfinite(pao)
            & np.isfinite(h)
            & np.isfinite(l)
        )
        if ao_mode == "zero_cross":
            setup_l = base & valid & (c > teeth) & (pao <= 0.0) & (ao > 0.0) & h4_nsb
            setup_s = base & valid & (c < teeth) & (pao >= 0.0) & (ao < 0.0) & h4_nsu
            guard_l, guard_s = h4_nsb, h4_nsu
        else:
            setup_l = (
                base
                & valid
                & (lips > teeth)
                & (teeth > jaw)
                & (c > lips)
                & (ao > 0.0)
                & (ao > pao)
                & h4_bull
            )
            setup_s = (
                base
                & valid
                & (lips < teeth)
                & (teeth < jaw)
                & (c < lips)
                & (ao < 0.0)
                & (ao < pao)
                & h4_bear
            )
            guard_l, guard_s = h4_bull, h4_bear

    trig_l, trig_s = arm_stop_breakout_entries(
        setup_l,
        setup_s,
        h,
        l,
        c,
        window=window,
    )
    sig_l = base & sess_ok & trig_l & guard_l
    sig_s = base & sess_ok & trig_s & guard_s

    with np.errstate(invalid="ignore"):
        el = (np.isfinite(lips) & np.isfinite(teeth) & (c < teeth) & (lips < teeth)).astype(np.uint8)
        ex_s = (np.isfinite(lips) & np.isfinite(teeth) & (c > teeth) & (lips > teeth)).astype(np.uint8)
    return sig_l, sig_s, el, ex_s


_SIGNAL_MAP = {
    "ZX_01": _signals_zx01,
    "ZX_02": _signals_zx02,
    "ZX_03": _signals_zx03,
}


def compute_fam_runner_exits_signals(
    fam: str,
    ind: Dict[str, Any],
    params: Dict[str, Any],
    base_ok: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Computes strictly causal `(sig_l, sig_s, el, ex_s)` for `ZX_01..ZX_03`."""
    return dispatch_family_signals(fam, ind, params, base_ok, _SIGNAL_MAP)


__all__ = [
    "FAM_RUNNER_EXITS_NAMES",
    "build_fam_runner_exits_grid",
    "precompute_fam_runner_exits_indicators",
    "compute_fam_runner_exits_signals",
]
