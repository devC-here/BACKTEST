#!/usr/bin/env python3
"""
Cross-Pair Strictly-Causal Intraday & Multi-Day Mean-Reversion Families (`CX_01..CX_03`)
==========================================================================================
Engineered for high-spread crosses (`GBPCHF`, `AUDCAD`, `NZDCAD`, `AUDNZD`, `EURNZD`)
on M60-M240 with wide ATR targets (2.2-3.6 ATR) and calibrated 12-35 trades/yr density.
"""
from __future__ import annotations

from typing import Any, Dict, List, Tuple
import numpy as np

from ta_edge_sop.ta_core import (
    atr,
    ema,
    rolling_std,
    sma,
    stoch_kd,
    williams_r,
)

FAM_CROSSES_NAMES: Dict[str, str] = {
    "CX_01": "CROSS_ZSCORE_WR_SNAPBACK",
    "CX_02": "CROSS_SESSION_TRANSITION_FADE",
    "CX_03": "CROSS_MULTIDAY_EQUILIBRIUM_BAND",
}

_CX1_Z_LENS = (20, 24, 30)
_CX2_LOOKBACKS = (4, 6)
_CX3_EMA_LENS = (24, 36)


def _shift_past(x: np.ndarray, k: int = 1) -> np.ndarray:
    """Strictly causal forward shift by `k` bars (`out[i] = x[i-k]`, leading `NaN`)."""
    out = np.full(len(x), np.nan, dtype=np.float64)
    if k >= 0 and len(x) > k:
        out[k:] = x[:-k] if k > 0 else x
    return out


def _mean_revert_exits(c: np.ndarray, target: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Builds causal long/short indicator exit flags when price reverts to `target`."""
    valid = np.isfinite(target) & np.isfinite(c)
    el = (valid & (c >= target)).astype(np.uint8)
    ex_s = (valid & (c <= target)).astype(np.uint8)
    return el, ex_s


def _session_mask(o_hr: np.ndarray, sess: str) -> np.ndarray:
    """Returns bar-open-hour mask for cross-pair session regimes."""
    if sess == "lon_ny":
        return (o_hr >= 6) & (o_hr <= 16)
    if sess == "lon_open":
        return (o_hr >= 6) & (o_hr <= 11)
    return np.ones(len(o_hr), dtype=bool)


def _get_atr14(ind: Dict[str, Any], h: np.ndarray, l: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Returns cached ATR(14) from `ind` or computes it causally."""
    if "atr14" in ind:
        return np.asarray(ind["atr14"], dtype=np.float64)
    if len(c) == 0:
        return np.empty(0, dtype=np.float64)
    return atr(h, l, c, 14)


def build_fam_crosses_grid(fam: str) -> List[Dict[str, Any]]:
    """Builds 48-config wide-target parameter grids for `CX_01`, `CX_02`, or `CX_03`."""
    code = str(fam).upper()
    grid: List[Dict[str, Any]] = []

    if code == "CX_01":
        exits_1 = (
            ("ind_exit", 1.5, 2.8, 20),
            ("ind_exit", 1.7, 3.2, 28),
            ("be_ratchet", 1.6, 3.0, 24),
            ("tp_time", 1.9, 3.6, 32),
        )
        for mode in ("wr_hook", "stoch_hook"):
            for z_th in (1.30, 1.50, 1.70):
                for sess in ("all_clean", "lon_ny"):
                    for ex_m, sl_m, tp_m, mh in exits_1:
                        grid.append({
                            "mode": mode,
                            "z_len": 24,
                            "z_th": z_th,
                            "sess": sess,
                            "exit_mode": ex_m,
                            "sl_m": sl_m,
                            "tp_m": tp_m,
                            "max_hold": mh,
                            "atr_max": 1.65,
                            "roll_flat": 0,
                        })
    elif code == "CX_02":
        exits_2 = (
            ("ind_exit", 1.5, 2.6, 18),
            ("ind_exit", 1.7, 3.2, 24),
            ("be_ratchet", 1.6, 3.0, 22),
            ("tp_time", 1.9, 3.6, 30),
        )
        for n_lb in _CX2_LOOKBACKS:
            for ext_k in (1.3, 1.6, 1.9):
                for sess in ("lon_ny", "lon_open"):
                    for ex_m, sl_m, tp_m, mh in exits_2:
                        grid.append({
                            "n_lb": n_lb,
                            "ext_k": ext_k,
                            "ibs_th": 0.55,
                            "sess": sess,
                            "exit_mode": ex_m,
                            "sl_m": sl_m,
                            "tp_m": tp_m,
                            "max_hold": mh,
                            "atr_max": 1.65,
                            "roll_flat": 0,
                        })
    elif code == "CX_03":
        exits_3 = (
            ("ind_exit", 1.5, 2.8, 28),
            ("be_ratchet", 1.7, 3.2, 34),
            ("tp_time", 1.9, 3.6, 42),
        )
        for mode in ("wick_reclaim", "band_hook"):
            for ema_len in _CX3_EMA_LENS:
                for kc_k in (1.35, 1.75):
                    for adx_max in (26.0, 34.0):
                        for ex_m, sl_m, tp_m, mh in exits_3:
                            grid.append({
                                "mode": mode,
                                "ema_len": ema_len,
                                "kc_k": kc_k,
                                "adx_max": adx_max,
                                "exit_mode": ex_m,
                                "sl_m": sl_m,
                                "tp_m": tp_m,
                                "max_hold": mh,
                                "atr_max": 1.75,
                                "roll_flat": -1,
                            })
    return grid


def precompute_fam_crosses_indicators(
    fam: str, ctx: Dict[str, Any], ind: Dict[str, Any]
) -> Dict[str, Any]:
    """Precomputes strictly causal `CX_01..CX_03` indicators onto `ind` and returns `ind`."""
    code = str(fam).upper()
    o = np.asarray(ind.get("o", ctx["o"]), dtype=np.float64)
    h = np.asarray(ind.get("h", ctx["h"]), dtype=np.float64)
    l = np.asarray(ind.get("l", ctx["l"]), dtype=np.float64)
    c = np.asarray(ind.get("c", ctx["c"]), dtype=np.float64)
    n = len(c)

    if "o" not in ind:
        ind["o"] = o
    if "h" not in ind:
        ind["h"] = h
    if "l" not in ind:
        ind["l"] = l
    if "c" not in ind:
        ind["c"] = c
    if "n" not in ind:
        ind["n"] = int(ctx.get("n", n))
    if "o_hr" not in ind and "o_hr" in ctx:
        ind["o_hr"] = np.asarray(ctx["o_hr"], dtype=np.int8)
    if "ibs" not in ind:
        rng = np.maximum(h - l, 1e-12)
        ind["ibs"] = (c - l) / rng if n > 0 else np.empty(0, dtype=np.float64)
    if "h4_not_strong_bear" not in ind and "h4_not_strong_bear" in ctx:
        ind["h4_not_strong_bear"] = np.asarray(ctx["h4_not_strong_bear"], dtype=bool)
    if "h4_not_strong_bull" not in ind and "h4_not_strong_bull" in ctx:
        ind["h4_not_strong_bull"] = np.asarray(ctx["h4_not_strong_bull"], dtype=bool)
    if "h4_adx14" not in ind:
        ind["h4_adx14"] = np.asarray(ctx.get("h4_adx14", np.full(n, 20.0)), dtype=np.float64)

    atr14 = _get_atr14(ind, h, l, c)
    if "atr14" not in ind:
        ind["atr14"] = atr14

    if n == 0:
        return ind

    atr_safe = np.maximum(atr14, 1e-12)

    if code == "CX_01":
        for zl in _CX1_Z_LENS:
            sm = sma(c, zl)
            sd = np.maximum(rolling_std(c, zl), 1e-12)
            z = (c - sm) / sd
            ind[f"cx1_sm_{zl}"] = sm
            ind[f"cx1_z_{zl}"] = z
            ind[f"cx1_pz_{zl}"] = _shift_past(z, 1)
        wr14 = williams_r(h, l, c, 14)
        k_st, d_st = stoch_kd(h, l, c, 14, 3, 3)
        ind["cx1_wr14"] = wr14
        ind["cx1_pwr14"] = _shift_past(wr14, 1)
        ind["cx1_k"] = k_st
        ind["cx1_pk"] = _shift_past(k_st, 1)
        ind["cx1_d"] = d_st
    elif code == "CX_02":
        for n_lb in _CX2_LOOKBACKS:
            ret_n = (c - _shift_past(c, n_lb)) / atr_safe
            ind[f"cx2_ret_{n_lb}"] = ret_n
            ind[f"cx2_pret_{n_lb}"] = _shift_past(ret_n, 1)
        ind["cx2_e20"] = ema(c, 20)
    elif code == "CX_03":
        for elen in _CX3_EMA_LENS:
            e_eq = ema(c, elen)
            close_d = (c - e_eq) / atr_safe
            ind[f"cx3_eq_{elen}"] = e_eq
            ind[f"cx3_low_d_{elen}"] = (l - e_eq) / atr_safe
            ind[f"cx3_high_d_{elen}"] = (h - e_eq) / atr_safe
            ind[f"cx3_close_d_{elen}"] = close_d
            ind[f"cx3_pclose_d_{elen}"] = _shift_past(close_d, 1)

    return ind


def compute_fam_crosses_signals(
    fam: str,
    ind: Dict[str, Any],
    params: Dict[str, Any],
    base_ok: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Computes strictly causal `(sig_l, sig_s, el, ex_s)` for `CX_01..CX_03`."""
    code = str(fam).upper()
    c = np.asarray(ind["c"], dtype=np.float64)
    n = len(c)
    if n == 0:
        empty_b = np.zeros(0, dtype=bool)
        empty_u = np.zeros(0, dtype=np.uint8)
        return empty_b, empty_b.copy(), empty_u, empty_u.copy()

    o = np.asarray(ind["o"], dtype=np.float64)
    h = np.asarray(ind["h"], dtype=np.float64)
    l = np.asarray(ind["l"], dtype=np.float64)
    ibs = np.asarray(ind["ibs"], dtype=np.float64)
    o_hr = np.asarray(ind["o_hr"], dtype=np.int8)
    h4_nsb = np.asarray(ind["h4_not_strong_bear"], dtype=bool)
    h4_nsu = np.asarray(ind["h4_not_strong_bull"], dtype=bool)
    base = np.asarray(base_ok, dtype=bool)

    sig_l = np.zeros(n, dtype=bool)
    sig_s = np.zeros(n, dtype=bool)
    el = np.zeros(n, dtype=np.uint8)
    ex_s = np.zeros(n, dtype=np.uint8)

    if code == "CX_01":
        zl = int(params.get("z_len", 24))
        z_th = float(params["z_th"])
        if f"cx1_z_{zl}" in ind:
            sm = ind[f"cx1_sm_{zl}"]
            z = ind[f"cx1_z_{zl}"]
            pz = ind[f"cx1_pz_{zl}"]
        else:
            sm = sma(c, zl)
            sd = np.maximum(rolling_std(c, zl), 1e-12)
            z = (c - sm) / sd
            pz = _shift_past(z, 1)

        sess_ok = _session_mask(o_hr, str(params.get("sess", "all_clean")))
        mode = str(params.get("mode", "wr_hook"))
        if mode == "stoch_hook":
            k_st, pk, d_st = ind["cx1_k"], ind["cx1_pk"], ind["cx1_d"]
            osc_l = np.isfinite(pk) & (pk <= 25.0) & (k_st > pk) & (k_st > d_st)
            osc_s = np.isfinite(pk) & (pk >= 75.0) & (k_st < pk) & (k_st < d_st)
        else:
            wr, pwr = ind["cx1_wr14"], ind["cx1_pwr14"]
            osc_l = np.isfinite(pwr) & (pwr <= -80.0) & (wr > pwr + 3.0)
            osc_s = np.isfinite(pwr) & (pwr >= -20.0) & (wr < pwr - 3.0)

        sig_l = (
            base & sess_ok & h4_nsb & np.isfinite(pz)
            & (pz <= -z_th) & (z > pz) & osc_l & (c > o) & (ibs >= 0.54)
        )
        sig_s = (
            base & sess_ok & h4_nsu & np.isfinite(pz)
            & (pz >= z_th) & (z < pz) & osc_s & (c < o) & (ibs <= 0.46)
        )
        el, ex_s = _mean_revert_exits(c, sm)

    elif code == "CX_02":
        n_lb = int(params.get("n_lb", 4))
        ext_k = float(params["ext_k"])
        ibs_th = float(params.get("ibs_th", 0.55))
        if f"cx2_pret_{n_lb}" in ind:
            ret_n = ind[f"cx2_ret_{n_lb}"]
            pret_n = ind[f"cx2_pret_{n_lb}"]
        else:
            atr_safe = np.maximum(_get_atr14(ind, h, l, c), 1e-12)
            ret_n = (c - _shift_past(c, n_lb)) / atr_safe
            pret_n = _shift_past(ret_n, 1)

        sess_ok = _session_mask(o_hr, str(params.get("sess", "lon_ny")))
        sig_l = (
            base & sess_ok & h4_nsb & np.isfinite(pret_n) & np.isfinite(ret_n)
            & (pret_n <= -ext_k) & (ret_n < 0.0) & (c > o) & (ibs >= ibs_th)
        )
        sig_s = (
            base & sess_ok & h4_nsu & np.isfinite(pret_n) & np.isfinite(ret_n)
            & (pret_n >= ext_k) & (ret_n > 0.0) & (c < o) & (ibs <= (1.0 - ibs_th))
        )
        el, ex_s = _mean_revert_exits(c, ind["cx2_e20"])

    elif code == "CX_03":
        elen = int(params.get("ema_len", 24))
        kc_k = float(params["kc_k"])
        adx_max = float(params["adx_max"])
        if f"cx3_eq_{elen}" in ind:
            e_eq = ind[f"cx3_eq_{elen}"]
            low_d = ind[f"cx3_low_d_{elen}"]
            high_d = ind[f"cx3_high_d_{elen}"]
            close_d = ind[f"cx3_close_d_{elen}"]
            pclose_d = ind[f"cx3_pclose_d_{elen}"]
        else:
            atr_safe = np.maximum(_get_atr14(ind, h, l, c), 1e-12)
            e_eq = ema(c, elen)
            low_d = (l - e_eq) / atr_safe
            high_d = (h - e_eq) / atr_safe
            close_d = (c - e_eq) / atr_safe
            pclose_d = _shift_past(close_d, 1)

        h4_adx14 = np.asarray(ind["h4_adx14"], dtype=np.float64)
        adx_ok = np.isfinite(h4_adx14) & (h4_adx14 <= adx_max)
        mode = str(params.get("mode", "wick_reclaim"))

        if mode == "band_hook":
            sig_l = (
                base & adx_ok & h4_nsb & np.isfinite(pclose_d)
                & (pclose_d <= -kc_k) & (close_d > pclose_d)
                & (c > o) & (ibs >= 0.50) & (close_d <= -0.20)
            )
            sig_s = (
                base & adx_ok & h4_nsu & np.isfinite(pclose_d)
                & (pclose_d >= kc_k) & (close_d < pclose_d)
                & (c < o) & (ibs <= 0.50) & (close_d >= 0.20)
            )
        else:
            sig_l = (
                base & adx_ok & h4_nsb & np.isfinite(low_d)
                & (low_d <= -kc_k) & (c > o) & (ibs >= 0.52) & (close_d <= -0.25)
            )
            sig_s = (
                base & adx_ok & h4_nsu & np.isfinite(high_d)
                & (high_d >= kc_k) & (c < o) & (ibs <= 0.48) & (close_d >= 0.25)
            )
        el, ex_s = _mean_revert_exits(c, e_eq)

    return sig_l, sig_s, el, ex_s
