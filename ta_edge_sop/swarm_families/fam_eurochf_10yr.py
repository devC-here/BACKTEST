#!/usr/bin/env python3
"""
Euro-Swiss Strictly-Causal Intraday & Swing Families (`EX_01..EX_03`)
=====================================================================
Engineered for `EURGBP`, `GBPCHF`, `USDCHF`, and `EURUSD` on M120-M240
with `roll_flat = -1` and zero sub-spread clipping (`base_ok` only):
  - `EX_01` (`EURO_SWISS_BOX_MEAN_REVERT`): Shifted causal rolling box fade
    during 06:00-17:00 UTC under low `er20` efficiency regimes with midline exit.
  - `EX_02` (`FRANC_CROSS_VOL_BREAK_PULLBACK`): Causal Donchian breakout (1-3 bars
    prior) followed by an `ema20` pullback continuation aligned with `h4_bull`/`h4_bear`.
  - `EX_03` (`LONDON_CLOSE_EUROPEAN_SNAPBACK`): European/London-NY close (12:00-18:00 UTC)
    prior-bar ATR stretch fade with RSI(5) hook and `ema12` midline exit.
"""
from __future__ import annotations

from typing import Any, Dict, List, Tuple
import numpy as np

from tick_engine.core.causal_bars import get_session_hours
from ta_edge_sop.ta_core import (
    atr,
    donchian_prev,
    ema,
    er,
    rolling_max,
    rolling_min,
    rsi,
)

FAM_EUROCHF_NAMES: Dict[str, str] = {
    "EX_01": "EURO_SWISS_BOX_MEAN_REVERT",
    "EX_02": "FRANC_CROSS_VOL_BREAK_PULLBACK",
    "EX_03": "LONDON_CLOSE_EUROPEAN_SNAPBACK",
}

_EX1_LOOKBACKS = (14, 22)
_EX2_DON_PERIODS = (12, 20)
_EX3_LOOKBACKS = (3, 5)
_HTF_REGIME_KEYS = (
    "h4_bull",
    "h4_bear",
    "h4_not_strong_bear",
    "h4_not_strong_bull",
)


def _shift_past(x: np.ndarray, k: int = 1) -> np.ndarray:
    """Strictly causal lag shift (`out[i] = x[i - k]`, `NaN` for `i < k`)."""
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


def _recent_donchian_breaks(
    c: np.ndarray, dh: np.ndarray, dl: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Builds strictly causal 1..3-bar-ago Donchian breakout flags (`c > dh` / `c < dl`)."""
    raw_l = np.where(np.isfinite(dh), (c > dh).astype(np.float64), np.nan)
    raw_s = np.where(np.isfinite(dl), (c < dl).astype(np.float64), np.nan)
    brk_l = np.zeros(len(c), dtype=bool)
    brk_s = np.zeros(len(c), dtype=bool)
    for k in (1, 2, 3):
        sh_l = _shift_past(raw_l, k)
        sh_s = _shift_past(raw_s, k)
        brk_l |= np.isfinite(sh_l) & (sh_l > 0.5)
        brk_s |= np.isfinite(sh_s) & (sh_s > 0.5)
    return brk_l, brk_s


def _session_mask(o_hr: np.ndarray, sess: str) -> np.ndarray:
    """Returns bar-open-hour mask for European/NY (`06..17`) or all-clean sessions."""
    if sess == "lon_ny":
        return (o_hr >= 6) & (o_hr <= 17)
    return np.ones(len(o_hr), dtype=bool)


def _ensure_base_ind(ctx: Dict[str, Any], ind: Dict[str, Any]) -> None:
    """Safely populates required base OHLCV/regime arrays onto `ind` without clobbering."""
    bars = ctx.get("bars")
    for key, bar_col in (("o", "open"), ("h", "high"), ("l", "low"), ("c", "close")):
        if key not in ind:
            src = ctx[key] if key in ctx else bars[bar_col]
            ind[key] = np.asarray(src, dtype=np.float64)

    o, h, l, c = ind["o"], ind["h"], ind["l"], ind["c"]
    n = len(c)
    tf_min = int(ind.get("tf", ctx.get("tf", 120)))
    ind.setdefault("n", int(ctx.get("n", n)))
    ind.setdefault("tf", tf_min)

    if n == 0:
        empty_f = np.empty(0, dtype=np.float64)
        empty_b = np.zeros(0, dtype=bool)
        ind.setdefault("o_hr", np.empty(0, dtype=np.int8))
        ind.setdefault("ibs", empty_f)
        ind.setdefault("atr14", empty_f)
        ind.setdefault("er20", empty_f)
        for reg_key in _HTF_REGIME_KEYS:
            ind.setdefault(reg_key, empty_b)
        return

    if "o_hr" not in ind:
        if "o_hr" in ctx:
            ind["o_hr"] = np.asarray(ctx["o_hr"], dtype=np.int8)
        elif bars is not None:
            ind["o_hr"] = get_session_hours(bars, tf_min).astype(np.int8)
        else:
            ind["o_hr"] = np.zeros(n, dtype=np.int8)

    if "ibs" not in ind:
        bar_rng = np.maximum(h - l, 1e-12)
        ind["ibs"] = (c - l) / bar_rng
    if "atr14" not in ind:
        ind["atr14"] = atr(h, l, c, 14)
    if "er20" not in ind:
        ind["er20"] = np.asarray(ctx["er20"], dtype=np.float64) if "er20" in ctx else er(c, 20)

    for reg_key in _HTF_REGIME_KEYS:
        if reg_key not in ind:
            ind[reg_key] = (
                np.asarray(ctx[reg_key], dtype=bool)
                if reg_key in ctx
                else np.ones(n, dtype=bool)
            )


def build_fam_eurochf_grid(fam: str) -> List[Dict[str, Any]]:
    """Builds calibrated parameter grids for `EX_01` (48), `EX_02` (48), and `EX_03` (36)."""
    code = str(fam).upper()
    grid: List[Dict[str, Any]] = []

    if code == "EX_01":
        for lb in _EX1_LOOKBACKS:
            for er_max in (0.34, 0.44):
                for pad in (0.05, 0.15):
                    for ex_m in ("ind_exit", "be_ratchet", "tp_time"):
                        for sl_m, tp_m, mh in ((1.5, 2.8, 20), (1.8, 3.5, 30)):
                            grid.append({
                                "lb": lb,
                                "er_max": er_max,
                                "pad": pad,
                                "exit_mode": ex_m,
                                "sl_m": sl_m,
                                "tp_m": tp_m,
                                "max_hold": mh,
                                "atr_max": 1.70,
                                "roll_flat": -1,
                            })
    elif code == "EX_02":
        for dp in _EX2_DON_PERIODS:
            for pb_atr in (0.25, 0.55):
                for sess in ("all_clean", "lon_ny"):
                    for ex_m in ("chandelier_22", "be_ratchet", "tp_time"):
                        for sl_m, tp_m, mh in ((1.5, 3.2, 28), (1.9, 4.2, 44)):
                            grid.append({
                                "don_p": dp,
                                "pb_atr": pb_atr,
                                "sess": sess,
                                "exit_mode": ex_m,
                                "sl_m": sl_m,
                                "tp_m": tp_m,
                                "max_hold": mh,
                                "atr_max": 1.75,
                                "roll_flat": -1,
                            })
    elif code == "EX_03":
        for k_lb in _EX3_LOOKBACKS:
            for ext_k in (1.15, 1.45, 1.75):
                for ex_m in ("ind_exit", "be_ratchet", "tp_time"):
                    for sl_m, tp_m, mh in ((1.5, 2.8, 18), (1.8, 3.4, 28)):
                        grid.append({
                            "k_lb": k_lb,
                            "ext_k": ext_k,
                            "exit_mode": ex_m,
                            "sl_m": sl_m,
                            "tp_m": tp_m,
                            "max_hold": mh,
                            "atr_max": 1.70,
                            "roll_flat": -1,
                        })
    return grid


def precompute_fam_eurochf_indicators(
    fam: str, ctx: Dict[str, Any], ind: Dict[str, Any]
) -> Dict[str, Any]:
    """Precomputes strictly causal `EX_01..EX_03` indicators onto `ind` and returns `ind`."""
    code = str(fam).upper()
    _ensure_base_ind(ctx, ind)

    h, l, c = ind["h"], ind["l"], ind["c"]
    n = len(c)
    if n == 0:
        return ind

    atr_safe = np.maximum(ind["atr14"], 1e-12)

    if code == "EX_01":
        for lb in _EX1_LOOKBACKS:
            ind[f"ex1_hh_{lb}"] = _shift_past(rolling_max(h, lb), 1)
            ind[f"ex1_ll_{lb}"] = _shift_past(rolling_min(l, lb), 1)
    elif code == "EX_02":
        for dp in _EX2_DON_PERIODS:
            dh, dl = donchian_prev(h, l, dp)
            brk_l, brk_s = _recent_donchian_breaks(c, dh, dl)
            ind[f"ex2_dh_{dp}"] = dh
            ind[f"ex2_dl_{dp}"] = dl
            ind[f"ex2_brk_l_{dp}"] = brk_l
            ind[f"ex2_brk_s_{dp}"] = brk_s
        ind["ex2_ema20"] = ema(c, 20)
    elif code == "EX_03":
        for k_lb in _EX3_LOOKBACKS:
            ret_k = (c - _shift_past(c, k_lb)) / atr_safe
            ind[f"ex3_pret_{k_lb}"] = _shift_past(ret_k, 1)
        r5 = rsi(c, 5)
        ind["ex3_rsi5"] = r5
        ind["ex3_prsi5"] = _shift_past(r5, 1)
        ind["ex3_ema12"] = ema(c, 12)

    return ind


def _signals_ex01(
    ind: Dict[str, Any], params: Dict[str, Any], base: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    o, h, l, c = ind["o"], ind["h"], ind["l"], ind["c"]
    o_hr, ibs = ind["o_hr"], ind["ibs"]
    er20 = np.asarray(ind["er20"], dtype=np.float64)
    lb = int(params.get("lb", 14))
    er_max = float(params["er_max"])
    pad = float(params["pad"])

    if f"ex1_hh_{lb}" in ind:
        hh = ind[f"ex1_hh_{lb}"]
        ll = ind[f"ex1_ll_{lb}"]
    else:
        hh = _shift_past(rolling_max(h, lb), 1)
        ll = _shift_past(rolling_min(l, lb), 1)

    mid = 0.5 * (hh + ll)
    box_rng = np.maximum(hh - ll, 1e-12)
    valid_box = np.isfinite(hh) & np.isfinite(ll)
    sess_ok = (o_hr >= 6) & (o_hr <= 17)
    er_ok = np.isfinite(er20) & (er20 <= er_max)

    sig_l = (
        base & sess_ok & er_ok & valid_box
        & (l <= ll + pad * box_rng) & (c > o) & (ibs >= 0.52)
        & ind["h4_not_strong_bear"]
    )
    sig_s = (
        base & sess_ok & er_ok & valid_box
        & (h >= hh - pad * box_rng) & (c < o) & (ibs <= 0.48)
        & ind["h4_not_strong_bull"]
    )
    el, ex_s = _mean_revert_exits(c, mid)
    return sig_l, sig_s, el, ex_s


def _signals_ex02(
    ind: Dict[str, Any], params: Dict[str, Any], base: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    o, h, l, c = ind["o"], ind["h"], ind["l"], ind["c"]
    o_hr, ibs, atr14 = ind["o_hr"], ind["ibs"], ind["atr14"]
    dp = int(params.get("don_p", 12))
    pb_atr = float(params["pb_atr"])

    if f"ex2_brk_l_{dp}" in ind:
        brk_l = ind[f"ex2_brk_l_{dp}"]
        brk_s = ind[f"ex2_brk_s_{dp}"]
    else:
        dh, dl = donchian_prev(h, l, dp)
        brk_l, brk_s = _recent_donchian_breaks(c, dh, dl)

    ema20 = ind["ex2_ema20"] if "ex2_ema20" in ind else ema(c, 20)
    sess_ok = _session_mask(o_hr, str(params.get("sess", "all_clean")))
    valid = np.isfinite(ema20) & np.isfinite(atr14)

    sig_l = (
        base & sess_ok & valid & brk_l
        & (c > ema20) & (l <= ema20 + pb_atr * atr14)
        & (c > o) & (ibs >= 0.52) & ind["h4_bull"]
    )
    sig_s = (
        base & sess_ok & valid & brk_s
        & (c < ema20) & (h >= ema20 - pb_atr * atr14)
        & (c < o) & (ibs <= 0.48) & ind["h4_bear"]
    )
    valid_e = np.isfinite(ema20) & np.isfinite(c)
    el = (valid_e & (c < ema20)).astype(np.uint8)
    ex_s = (valid_e & (c > ema20)).astype(np.uint8)
    return sig_l, sig_s, el, ex_s


def _signals_ex03(
    ind: Dict[str, Any], params: Dict[str, Any], base: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    o, c = ind["o"], ind["c"]
    o_hr, atr14 = ind["o_hr"], ind["atr14"]
    k_lb = int(params.get("k_lb", 3))
    ext_k = float(params["ext_k"])

    if f"ex3_pret_{k_lb}" in ind:
        pret = ind[f"ex3_pret_{k_lb}"]
    else:
        atr_safe = np.maximum(atr14, 1e-12)
        pret = _shift_past((c - _shift_past(c, k_lb)) / atr_safe, 1)

    rsi5 = ind["ex3_rsi5"] if "ex3_rsi5" in ind else rsi(c, 5)
    prev_rsi5 = ind["ex3_prsi5"] if "ex3_prsi5" in ind else _shift_past(rsi5, 1)
    ema12 = ind["ex3_ema12"] if "ex3_ema12" in ind else ema(c, 12)

    sess_ok = (o_hr >= 12) & (o_hr <= 18)
    valid = np.isfinite(pret) & np.isfinite(prev_rsi5) & np.isfinite(rsi5)

    sig_l = (
        base & sess_ok & valid
        & (pret <= -ext_k) & (prev_rsi5 <= 30.0) & (rsi5 > prev_rsi5)
        & (c > o) & ind["h4_not_strong_bear"]
    )
    sig_s = (
        base & sess_ok & valid
        & (pret >= ext_k) & (prev_rsi5 >= 70.0) & (rsi5 < prev_rsi5)
        & (c < o) & ind["h4_not_strong_bull"]
    )
    el, ex_s = _mean_revert_exits(c, ema12)
    return sig_l, sig_s, el, ex_s


_SIGNAL_HANDLERS = {
    "EX_01": _signals_ex01,
    "EX_02": _signals_ex02,
    "EX_03": _signals_ex03,
}


def compute_fam_eurochf_signals(
    fam: str,
    ind: Dict[str, Any],
    params: Dict[str, Any],
    base_ok: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Computes strictly causal `(sig_l, sig_s, el, ex_s)` for `EX_01..EX_03`."""
    code = str(fam).upper()
    c = np.asarray(ind["c"], dtype=np.float64)
    n = len(c)
    handler = _SIGNAL_HANDLERS.get(code)
    if n == 0 or handler is None:
        empty_b = np.zeros(n, dtype=bool)
        empty_u = np.zeros(n, dtype=np.uint8)
        return empty_b, empty_b.copy(), empty_u, empty_u.copy()

    base = np.asarray(base_ok, dtype=bool)
    sig_l, sig_s, el, ex_s = handler(ind, params, base)
    both = sig_l & sig_s
    if np.any(both):
        sig_l = sig_l & ~both
        sig_s = sig_s & ~both
    return sig_l.astype(bool, copy=False), sig_s.astype(bool, copy=False), el, ex_s
