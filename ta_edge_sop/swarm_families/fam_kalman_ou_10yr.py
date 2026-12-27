#!/usr/bin/env python3
"""
Kalman State-Space, Ornstein-Uhlenbeck & Hurst Variance-Ratio Families (`KX_01..KX_03`)
======================================================================================
Strictly causal wide-swing / mean-reversion and regime-switching families engineered
for M60-M240 FX pairs with `roll_flat = -1`, `atr_max = 1.80`, and zero sub-spread
clipping:
  - `KX_01` (`KALMAN_ADAPTIVE_SPREAD_REVERSION`, 48 configs):
      Causal 1D Kalman filter (`r_var = max(atr14, 1e-12)^2`) prior innovation
      z-score hook (`|prev_z| >= z_th`, decelerating toward state mean) with `ibs`
      confirmation, `er20 <= er_max`, and `h4_not_strong_*` guards.
  - `KX_02` (`OU_HALFLIFE_ADAPTIVE_BOUNDARY_FADE`, 48 configs):
      Causal rolling Ornstein-Uhlenbeck halflife stationary gate
      (`4.0 <= halflife <= hl_max`) paired with rolling `zscore` extreme hook,
      `ibs` confirmation, and `h4_not_strong_*` guards.
  - `KX_03` (`HURST_VARIANCE_RATIO_REGIME_SWITCH`, 48 configs):
      Causal Lo-MacKinlay `variance_ratio(c, q, 64)` regime switch — fades
      `keltner` outer-band hooks when `vr <= vr_low` (`0.80, 0.88`) and rides
      shifted `donchian_prev` breakouts aligned with `h4_bull`/`h4_bear` when
      `vr >= vr_high` (`1.15, 1.25`).
"""
from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple
import numpy as np

from ta_edge_sop.lib import (
    HTF_REGIME_KEYS,
    atr,
    cartesian_grid,
    dispatch_family_signals,
    donchian_prev,
    efficiency_ratio,
    ensure_base_ind,
    kalman_1d,
    keltner,
    rolling_ou_halflife,
    shift_past,
    sma,
    variance_ratio,
    zscore,
)

FAM_KALMAN_OU_NAMES: Dict[str, str] = {
    "KX_01": "KALMAN_ADAPTIVE_SPREAD_REVERSION",
    "KX_02": "OU_HALFLIFE_ADAPTIVE_BOUNDARY_FADE",
    "KX_03": "HURST_VARIANCE_RATIO_REGIME_SWITCH",
}

_KX1_Q_SCALES: Tuple[float, ...] = (0.005, 0.015, 0.035)
_KX2_WINDOWS: Tuple[int, ...] = (20, 32)
_KX3_VR_Q: Tuple[int, ...] = (4, 8)
_KX3_VR_WINDOW: int = 64
_KX3_KC_EMA_P: int = 20
_KX3_KC_ATR_P: int = 14
_KX3_KC_MULTS: Tuple[float, ...] = (1.4, 1.8)
_KX3_DON_PERIODS: Tuple[int, ...] = (14, 22)

_MR_EXIT_PROFILES: Tuple[Tuple[str, float, float, int], ...] = (
    ("tp_time", 1.6, 3.6, 30),
    ("tp_time", 2.0, 4.6, 44),
    ("be_ratchet", 1.7, 3.8, 34),
    ("ind_exit", 1.8, 4.2, 38),
)

_KX2_EXIT_PROFILES: Tuple[Tuple[str, float, float, int], ...] = (
    ("tp_time", 1.6, 3.6, 30),
    ("be_ratchet", 1.7, 3.8, 34),
    ("chandelier_22", 1.9, 4.6, 42),
    ("ind_exit", 1.8, 4.2, 38),
)

_SWING_EXIT_PROFILES: Tuple[Tuple[str, float, float, int], ...] = (
    ("tp_time", 1.7, 4.0, 36),
    ("chandelier_22", 1.8, 4.6, 44),
    ("be_ratchet", 1.6, 3.8, 34),
)


def _expand_exit_grid(
    entry_rows: Sequence[Dict[str, Any]],
    exits: Sequence[Tuple[str, float, float, int]],
) -> List[Dict[str, Any]]:
    """Attaches wide-swing exit profiles and risk flags to each entry dict."""
    grid: List[Dict[str, Any]] = []
    for row in entry_rows:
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


def build_fam_kalman_ou_grid(fam: str) -> List[Dict[str, Any]]:
    """Builds 48-config grids for `KX_01`, `KX_02`, and `KX_03` (144 total)."""
    code = str(fam).upper()
    if code == "KX_01":
        entries = cartesian_grid(
            q_scale=_KX1_Q_SCALES,
            z_th=(1.35, 1.75),
            er_max=(0.48, 0.58),
        )
        return _expand_exit_grid(entries, _MR_EXIT_PROFILES)

    if code == "KX_02":
        entries = cartesian_grid(
            window=_KX2_WINDOWS,
            hl_max=(32.0, 48.0),
            z_th=(1.20, 1.35, 1.50),
        )
        return _expand_exit_grid(entries, _KX2_EXIT_PROFILES)

    if code == "KX_03":
        raw_entries = cartesian_grid(
            q=_KX3_VR_Q,
            vr_pair=((0.80, 1.25), (0.88, 1.15)),
            kc_mult=_KX3_KC_MULTS,
            don_p=_KX3_DON_PERIODS,
        )
        entries = [
            {
                "q": row["q"],
                "vr_low": row["vr_pair"][0],
                "vr_high": row["vr_pair"][1],
                "kc_mult": row["kc_mult"],
                "don_p": row["don_p"],
            }
            for row in raw_entries
        ]
        return _expand_exit_grid(entries, _SWING_EXIT_PROFILES)

    return []


def _ensure_kalman_base_ind(ctx: Dict[str, Any], ind: Dict[str, Any]) -> None:
    """Ensures shared base causal arrays plus `er20` exist on `ind` safely (handles `n == 0`)."""
    ensure_base_ind(ctx, ind, htf_keys=HTF_REGIME_KEYS)
    n = int(ind["n"])
    if n == 0:
        ind.setdefault("er20", np.empty(0, dtype=np.float64))
        return
    if "er20" not in ind:
        ind["er20"] = (
            np.asarray(ctx["er20"], dtype=np.float64)
            if "er20" in ctx
            else efficiency_ratio(ind["c"], 20)
        )


def _get_atr14(ind: Dict[str, Any]) -> np.ndarray:
    """Returns cached `atr14` or computes it causally from OHLC arrays."""
    if "atr14" in ind:
        return np.asarray(ind["atr14"], dtype=np.float64)
    return atr(ind["h"], ind["l"], ind["c"], 14)


def _get_er20(ind: Dict[str, Any]) -> np.ndarray:
    """Returns cached `er20` or computes `efficiency_ratio(c, 20)` causally."""
    if "er20" in ind:
        return np.asarray(ind["er20"], dtype=np.float64)
    return efficiency_ratio(ind["c"], 20)


def _mean_revert_exits(
    c: np.ndarray, target: np.ndarray, atr14: np.ndarray, overshoot_atr: float = 0.35
) -> Tuple[np.ndarray, np.ndarray]:
    """Builds causal MR indicator exits once close clears `target +/- overshoot_atr * atr14`."""
    valid = np.isfinite(c) & np.isfinite(target) & np.isfinite(atr14)
    el = (valid & (c >= (target + overshoot_atr * atr14))).astype(np.uint8)
    ex_s = (valid & (c <= (target - overshoot_atr * atr14))).astype(np.uint8)
    return el, ex_s


def _precompute_kx01(ctx: Dict[str, Any], ind: Dict[str, Any]) -> None:
    c = ind["c"]
    r_var = np.maximum(_get_atr14(ind), 1e-12) ** 2
    for qs in _KX1_Q_SCALES:
        tag = f"{qs:.3f}"
        x_est, z_innov = kalman_1d(c, qs, r_var=r_var)
        ind[f"kx1_x_{tag}"] = x_est
        ind[f"kx1_z_{tag}"] = z_innov
        ind[f"kx1_pz_{tag}"] = shift_past(z_innov, 1)


def _precompute_kx02(ctx: Dict[str, Any], ind: Dict[str, Any]) -> None:
    c = ind["c"]
    for win in _KX2_WINDOWS:
        _, halflife = rolling_ou_halflife(c, win)
        z = zscore(c, win)
        ind[f"kx2_hl_{win}"] = halflife
        ind[f"kx2_z_{win}"] = z
        ind[f"kx2_pz_{win}"] = shift_past(z, 1)
        ind[f"kx2_mid_{win}"] = sma(c, win)


def _precompute_kx03(ctx: Dict[str, Any], ind: Dict[str, Any]) -> None:
    h, l, c = ind["h"], ind["l"], ind["c"]
    ind["kx3_pc"] = shift_past(c, 1)
    for q in _KX3_VR_Q:
        ind[f"kx3_vr_{q}"] = variance_ratio(c, q, _KX3_VR_WINDOW)
    for km in _KX3_KC_MULTS:
        tag = f"{km:.1f}"
        _, k_up, k_dn = keltner(h, l, c, ema_p=_KX3_KC_EMA_P, atr_p=_KX3_KC_ATR_P, mult=km)
        ind[f"kx3_ku_{tag}"] = k_up
        ind[f"kx3_kd_{tag}"] = k_dn
        ind[f"kx3_pku_{tag}"] = shift_past(k_up, 1)
        ind[f"kx3_pkd_{tag}"] = shift_past(k_dn, 1)
    for dp in _KX3_DON_PERIODS:
        dh, dl = donchian_prev(h, l, dp)
        ind[f"kx3_dh_{dp}"] = dh
        ind[f"kx3_dl_{dp}"] = dl


_PRECOMPUTE_MAP = {
    "KX_01": _precompute_kx01,
    "KX_02": _precompute_kx02,
    "KX_03": _precompute_kx03,
}


def precompute_fam_kalman_ou_indicators(
    fam: str, ctx: Dict[str, Any], ind: Dict[str, Any]
) -> Dict[str, Any]:
    """Precomputes strictly causal `KX_01..KX_03` indicators onto `ind` and returns `ind`."""
    code = str(fam).upper()
    _ensure_kalman_base_ind(ctx, ind)
    if int(ind["n"]) == 0:
        return ind
    fn = _PRECOMPUTE_MAP.get(code)
    if fn is not None:
        fn(ctx, ind)
    return ind


def _signals_kx01(
    ind: Dict[str, Any], params: Dict[str, Any], base: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    o, c = ind["o"], ind["c"]
    ibs = np.asarray(ind["ibs"], dtype=np.float64)
    atr14 = _get_atr14(ind)
    er20 = _get_er20(ind)

    qs = float(params.get("q_scale", 0.015))
    z_th = float(params["z_th"])
    er_max = float(params["er_max"])
    tag = f"{qs:.3f}"

    if f"kx1_pz_{tag}" in ind:
        x_est = np.asarray(ind[f"kx1_x_{tag}"], dtype=np.float64)
        z = np.asarray(ind[f"kx1_z_{tag}"], dtype=np.float64)
        pz = np.asarray(ind[f"kx1_pz_{tag}"], dtype=np.float64)
    else:
        r_var = np.maximum(atr14, 1e-12) ** 2
        x_est, z = kalman_1d(c, qs, r_var=r_var)
        pz = shift_past(z, 1)

    valid = np.isfinite(z) & np.isfinite(pz) & np.isfinite(er20) & np.isfinite(ibs)
    er_ok = valid & (er20 <= er_max)

    sig_l = (
        base
        & er_ok
        & (pz <= -z_th)
        & (z > pz)
        & (c > o)
        & (ibs >= 0.54)
        & ind["h4_not_strong_bear"]
    )
    sig_s = (
        base
        & er_ok
        & (pz >= z_th)
        & (z < pz)
        & (c < o)
        & (ibs <= 0.46)
        & ind["h4_not_strong_bull"]
    )
    el, ex_s = _mean_revert_exits(c, x_est, atr14)
    return sig_l, sig_s, el, ex_s


def _signals_kx02(
    ind: Dict[str, Any], params: Dict[str, Any], base: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    o, c = ind["o"], ind["c"]
    ibs = np.asarray(ind["ibs"], dtype=np.float64)
    atr14 = _get_atr14(ind)

    win = int(params.get("window", 20))
    hl_max = float(params["hl_max"])
    z_th = float(params["z_th"])

    if f"kx2_pz_{win}" in ind:
        hl = np.asarray(ind[f"kx2_hl_{win}"], dtype=np.float64)
        z = np.asarray(ind[f"kx2_z_{win}"], dtype=np.float64)
        pz = np.asarray(ind[f"kx2_pz_{win}"], dtype=np.float64)
        mid = np.asarray(ind[f"kx2_mid_{win}"], dtype=np.float64)
    else:
        _, hl = rolling_ou_halflife(c, win)
        z = zscore(c, win)
        pz = shift_past(z, 1)
        mid = sma(c, win)

    valid = np.isfinite(hl) & np.isfinite(z) & np.isfinite(pz) & np.isfinite(ibs)
    stationary = valid & (hl >= 4.0) & (hl <= hl_max)

    sig_l = (
        base
        & stationary
        & (pz <= -z_th)
        & (z > pz)
        & (c > o)
        & (ibs >= 0.54)
        & ind["h4_not_strong_bear"]
    )
    sig_s = (
        base
        & stationary
        & (pz >= z_th)
        & (z < pz)
        & (c < o)
        & (ibs <= 0.46)
        & ind["h4_not_strong_bull"]
    )
    el, ex_s = _mean_revert_exits(c, mid, atr14)
    return sig_l, sig_s, el, ex_s


def _signals_kx03(
    ind: Dict[str, Any], params: Dict[str, Any], base: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    o, h, l, c = ind["o"], ind["h"], ind["l"], ind["c"]
    ibs = np.asarray(ind["ibs"], dtype=np.float64)

    q = int(params.get("q", 4))
    vr_low = float(params["vr_low"])
    vr_high = float(params["vr_high"])
    km = float(params.get("kc_mult", 1.4))
    dp = int(params.get("don_p", 14))
    km_tag = f"{km:.1f}"

    pc = np.asarray(ind["kx3_pc"], dtype=np.float64) if "kx3_pc" in ind else shift_past(c, 1)
    vr = (
        np.asarray(ind[f"kx3_vr_{q}"], dtype=np.float64)
        if f"kx3_vr_{q}" in ind
        else variance_ratio(c, q, _KX3_VR_WINDOW)
    )

    if f"kx3_pku_{km_tag}" in ind:
        k_up = np.asarray(ind[f"kx3_ku_{km_tag}"], dtype=np.float64)
        k_dn = np.asarray(ind[f"kx3_kd_{km_tag}"], dtype=np.float64)
        pk_up = np.asarray(ind[f"kx3_pku_{km_tag}"], dtype=np.float64)
        pk_dn = np.asarray(ind[f"kx3_pkd_{km_tag}"], dtype=np.float64)
    else:
        _, k_up, k_dn = keltner(h, l, c, ema_p=_KX3_KC_EMA_P, atr_p=_KX3_KC_ATR_P, mult=km)
        pk_up = shift_past(k_up, 1)
        pk_dn = shift_past(k_dn, 1)

    if f"kx3_dh_{dp}" in ind:
        dh = np.asarray(ind[f"kx3_dh_{dp}"], dtype=np.float64)
        dl = np.asarray(ind[f"kx3_dl_{dp}"], dtype=np.float64)
    else:
        dh, dl = donchian_prev(h, l, dp)

    valid_base = np.isfinite(vr) & np.isfinite(pc) & np.isfinite(ibs)
    mr_regime = valid_base & (vr <= vr_low)
    tr_regime = valid_base & (vr >= vr_high)

    fade_l = (
        mr_regime
        & np.isfinite(k_dn)
        & np.isfinite(pk_dn)
        & ((pc <= pk_dn) | (l < k_dn))
        & (c > k_dn)
        & (c > o)
        & (ibs >= 0.54)
        & ind["h4_not_strong_bear"]
    )
    fade_s = (
        mr_regime
        & np.isfinite(k_up)
        & np.isfinite(pk_up)
        & ((pc >= pk_up) | (h > k_up))
        & (c < k_up)
        & (c < o)
        & (ibs <= 0.46)
        & ind["h4_not_strong_bull"]
    )

    brk_l = (
        tr_regime
        & np.isfinite(dh)
        & (pc <= dh)
        & (c > dh)
        & (ibs >= 0.55)
        & ind["h4_bull"]
    )
    brk_s = (
        tr_regime
        & np.isfinite(dl)
        & (pc >= dl)
        & (c < dl)
        & (ibs <= 0.45)
        & ind["h4_bear"]
    )

    return base & (fade_l | brk_l), base & (fade_s | brk_s)


_SIGNAL_MAP = {
    "KX_01": _signals_kx01,
    "KX_02": _signals_kx02,
    "KX_03": _signals_kx03,
}


def compute_fam_kalman_ou_signals(
    fam: str,
    ind: Dict[str, Any],
    params: Dict[str, Any],
    base_ok: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Computes strictly causal `(sig_l, sig_s, el, ex_s)` for `KX_01..KX_03`."""
    return dispatch_family_signals(fam, ind, params, base_ok, _SIGNAL_MAP)
