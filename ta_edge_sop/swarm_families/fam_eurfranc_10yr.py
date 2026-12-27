#!/usr/bin/env python3
"""
Euro & Swiss Franc Cross Strictly-Causal Swing Families (`FX_01..FX_03`)
=========================================================================
Engineered for `EURGBP`, `GBPCHF`, `USDCHF`, and Euro/Franc crosses on `M120-M240`
with `roll_flat = -1`, wide `tp_m = 3.2..4.8` targets, and unconstrained trailing/TP/time
exits (`el = ex_s = zeros`):
  - `FX_01` (`EURGBP_CHF_WR_BOS_REVERSAL`): Oversold/overbought prior-bar Williams %R(14/24)
    reversal breaking prior bar high/low (`c > ph1` / `c < pl1`) guarded by
    `d1_not_runaway_bear` / `d1_not_runaway_bull`.
  - `FX_02` (`EUROPEAN_MORNING_IMPULSE_WMR_FLOW`): Causal 3-bar ATR-normalized impulse
    (`imp3`) driving European morning continuation thrusts (`07..13` UTC) and WMR fix
    exhaustion fades (`14..18` UTC / `16..18` close).
  - `FX_03` (`FRANC_ADX_DI_THRUST_SWING`): Rising ADX(14) (`adx_v > pad2`) with directional
    DI spread (`|pdi - mdi| >= di_gap`), EMA(21) trend alignment, IBS confirmation, and
    `h4_bull`/`h4_bear` regime alignment.
"""
from __future__ import annotations

from typing import Any, Dict, List, Tuple
import numpy as np

from ta_edge_sop.lib import dispatch_family_signals, ema, ensure_base_ind, shift_past
from ta_edge_sop.ta_core import adx_di, williams_r

FAM_EURFRANC_NAMES: Dict[str, str] = {
    "FX_01": "EURGBP_CHF_WR_BOS_REVERSAL",
    "FX_02": "EUROPEAN_MORNING_IMPULSE_WMR_FLOW",
    "FX_03": "FRANC_ADX_DI_THRUST_SWING",
}

_FX1_WR_PERIODS: Tuple[int, ...] = (14, 24)
_FX1_WR_LEVELS: Tuple[Tuple[float, float], ...] = ((-88.0, -12.0), (-82.0, -18.0))
_FX1_EXITS: Tuple[Tuple[str, float, float, int], ...] = (
    ("tp_time", 1.5, 3.2, 26),
    ("tp_time", 1.8, 4.2, 38),
    ("chandelier_22", 1.6, 3.8, 32),
    ("chandelier_22", 1.9, 4.6, 44),
    ("be_ratchet", 1.6, 3.4, 28),
    ("be_ratchet", 1.9, 4.2, 40),
)

_FX2_EXITS: Tuple[Tuple[str, float, float, int], ...] = (
    ("tp_time", 1.5, 3.2, 24),
    ("tp_time", 1.7, 3.8, 34),
    ("tp_time", 1.9, 4.4, 42),
    ("chandelier_22", 1.5, 3.6, 28),
    ("chandelier_22", 1.7, 4.2, 36),
    ("chandelier_22", 1.9, 4.6, 44),
    ("be_ratchet", 1.6, 3.4, 28),
    ("be_ratchet", 1.8, 4.2, 40),
)

_FX3_EXITS: Tuple[Tuple[str, float, float, int], ...] = (
    ("chandelier_22", 1.6, 3.8, 34),
    ("chandelier_22", 1.9, 4.8, 48),
    ("tp_time", 1.7, 4.2, 40),
)


def _session_mask(o_hr: np.ndarray, sess: str) -> np.ndarray:
    """Returns bar-open-hour mask for European/NY (`06..17` UTC) or all-clean sessions."""
    if sess in ("eur_ny", "lon_ny"):
        return (o_hr >= 6) & (o_hr <= 17)
    return np.ones(len(o_hr), dtype=bool)


def _ensure_eurfranc_ind(ctx: Dict[str, Any], ind: Dict[str, Any]) -> None:
    """Populates shared base arrays via `ensure_base_ind` plus `c_hr` and D1 runaway guards."""
    ensure_base_ind(ctx, ind)
    n = len(ind["c"])
    if n == 0:
        empty_b = np.zeros(0, dtype=bool)
        ind.setdefault("c_hr", np.empty(0, dtype=np.int8))
        ind.setdefault("d1_not_runaway_bear", empty_b)
        ind.setdefault("d1_not_runaway_bull", empty_b)
        return

    if "c_hr" not in ind:
        bars = ctx.get("bars")
        if "c_hr" in ctx:
            ind["c_hr"] = np.asarray(ctx["c_hr"], dtype=np.int8)
        elif bars is not None and len(bars) == n:
            ind["c_hr"] = bars.index.hour.to_numpy(np.int8)
        else:
            step_hr = max(int(ind["tf"]) // 60, 1)
            ind["c_hr"] = ((ind["o_hr"].astype(np.int16) + step_hr) % 24).astype(np.int8)

    for d1_key, h4_fallback in (
        ("d1_not_runaway_bear", "h4_not_strong_bear"),
        ("d1_not_runaway_bull", "h4_not_strong_bull"),
    ):
        if d1_key not in ind:
            ind[d1_key] = (
                np.asarray(ctx[d1_key], dtype=bool) if d1_key in ctx else ind[h4_fallback]
            )


def build_fam_eurfranc_grid(fam: str) -> List[Dict[str, Any]]:
    """Builds parameter grids for `FX_01` (48), `FX_02` (48), and `FX_03` (36)."""
    code = str(fam).upper()
    grid: List[Dict[str, Any]] = []

    if code == "FX_01":
        for wp in _FX1_WR_PERIODS:
            for sess in ("all_clean", "eur_ny"):
                for wr_os, wr_ob in _FX1_WR_LEVELS:
                    for ex_m, sl_m, tp_m, mh in _FX1_EXITS:
                        grid.append({
                            "wp": wp,
                            "sess": sess,
                            "wr_os": wr_os,
                            "wr_ob": wr_ob,
                            "exit_mode": ex_m,
                            "sl_m": sl_m,
                            "tp_m": tp_m,
                            "max_hold": mh,
                            "atr_max": 1.75,
                            "roll_flat": -1,
                        })
    elif code == "FX_02":
        for mode in ("lon_cont_thrust", "wmr_exhaust_fade"):
            for imp_k in (1.2, 1.6, 2.0):
                for ex_m, sl_m, tp_m, mh in _FX2_EXITS:
                    grid.append({
                        "mode": mode,
                        "imp_k": imp_k,
                        "exit_mode": ex_m,
                        "sl_m": sl_m,
                        "tp_m": tp_m,
                        "max_hold": mh,
                        "atr_max": 1.75,
                        "roll_flat": -1,
                    })
    elif code == "FX_03":
        for adx_min in (17.0, 21.0, 25.0):
            for di_gap in (5.0, 9.0):
                for sess in ("all_clean", "eur_ny"):
                    for ex_m, sl_m, tp_m, mh in _FX3_EXITS:
                        grid.append({
                            "adx_min": adx_min,
                            "di_gap": di_gap,
                            "sess": sess,
                            "exit_mode": ex_m,
                            "sl_m": sl_m,
                            "tp_m": tp_m,
                            "max_hold": mh,
                            "atr_max": 1.75,
                            "roll_flat": -1,
                        })

    return grid


def precompute_fam_eurfranc_indicators(
    fam: str, ctx: Dict[str, Any], ind: Dict[str, Any]
) -> Dict[str, Any]:
    """Precomputes strictly causal `FX_01..FX_03` indicators onto `ind` and returns `ind`."""
    code = str(fam).upper()
    _ensure_eurfranc_ind(ctx, ind)

    h, l, c = ind["h"], ind["l"], ind["c"]
    n = len(c)
    if n == 0:
        return ind

    if code == "FX_01":
        for wp in _FX1_WR_PERIODS:
            wr = williams_r(h, l, c, wp)
            ind[f"fx1_wr_{wp}"] = wr
            ind[f"fx1_pwr_{wp}"] = shift_past(wr, 1)
        ind["fx1_ph1"] = ind["prev_h"] if "prev_h" in ind else shift_past(h, 1)
        ind["fx1_pl1"] = ind["prev_l"] if "prev_l" in ind else shift_past(l, 1)
    elif code == "FX_02":
        atr_safe = np.maximum(ind["atr14"], 1e-12)
        raw_imp3 = (c - shift_past(c, 3)) / atr_safe
        ind["fx2_imp3"] = shift_past(raw_imp3, 1)
    elif code == "FX_03":
        adx_v, pdi, mdi = adx_di(h, l, c, 14)
        ind["fx3_adx"] = adx_v
        ind["fx3_pad2"] = shift_past(adx_v, 2)
        ind["fx3_pdi"] = pdi
        ind["fx3_mdi"] = mdi
        ind["fx3_e21"] = ema(c, 21)

    return ind


def _signals_fx01(
    ind: Dict[str, Any], params: Dict[str, Any], base: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    o, h, l, c = ind["o"], ind["h"], ind["l"], ind["c"]
    o_hr = np.asarray(ind["o_hr"], dtype=np.int8)
    wp = int(params.get("wp", 14))
    wr_os = float(params.get("wr_os", -86.0))
    wr_ob = float(params.get("wr_ob", -14.0))

    if f"fx1_pwr_{wp}" in ind:
        prev_wr = np.asarray(ind[f"fx1_pwr_{wp}"], dtype=np.float64)
    else:
        prev_wr = shift_past(williams_r(h, l, c, wp), 1)
    ph1 = np.asarray(ind["fx1_ph1"], dtype=np.float64) if "fx1_ph1" in ind else shift_past(h, 1)
    pl1 = np.asarray(ind["fx1_pl1"], dtype=np.float64) if "fx1_pl1" in ind else shift_past(l, 1)

    sess_ok = _session_mask(o_hr, str(params.get("sess", "all_clean")))
    valid = np.isfinite(prev_wr) & np.isfinite(ph1) & np.isfinite(pl1)
    d1_nrb = np.asarray(ind["d1_not_runaway_bear"], dtype=bool)
    d1_nru = np.asarray(ind["d1_not_runaway_bull"], dtype=bool)

    sig_l = base & sess_ok & valid & (prev_wr <= wr_os) & (c > ph1) & (c > o) & d1_nrb
    sig_s = base & sess_ok & valid & (prev_wr >= wr_ob) & (c < pl1) & (c < o) & d1_nru
    return sig_l, sig_s


def _signals_fx02(
    ind: Dict[str, Any], params: Dict[str, Any], base: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    o, c = ind["o"], ind["c"]
    ibs = np.asarray(ind["ibs"], dtype=np.float64)
    o_hr = np.asarray(ind["o_hr"], dtype=np.int8)
    c_hr = np.asarray(ind["c_hr"], dtype=np.int8)

    if "fx2_imp3" in ind:
        imp3 = np.asarray(ind["fx2_imp3"], dtype=np.float64)
    else:
        atr_safe = np.maximum(np.asarray(ind["atr14"], dtype=np.float64), 1e-12)
        imp3 = shift_past((c - shift_past(c, 3)) / atr_safe, 1)

    imp_k = float(params.get("imp_k", 1.6))
    mode = str(params.get("mode", "lon_cont_thrust"))
    valid = np.isfinite(imp3) & np.isfinite(ibs)

    if mode == "wmr_exhaust_fade":
        # Include bars closing into 15:00-18:00 UTC so M180/M240 stay active under `c_hr < 20`.
        wmr_ok = ((o_hr >= 14) & (o_hr <= 18)) | ((c_hr >= 15) & (c_hr <= 18))
        h4_nsb = np.asarray(ind["h4_not_strong_bear"], dtype=bool)
        h4_nsu = np.asarray(ind["h4_not_strong_bull"], dtype=bool)
        sig_l = base & wmr_ok & valid & (imp3 <= -imp_k) & (c > o) & h4_nsb
        sig_s = base & wmr_ok & valid & (imp3 >= imp_k) & (c < o) & h4_nsu
        return sig_l, sig_s

    lon_ok = (o_hr >= 7) & (o_hr <= 13)
    h4_bull = np.asarray(ind["h4_bull"], dtype=bool)
    h4_bear = np.asarray(ind["h4_bear"], dtype=bool)
    sig_l = base & lon_ok & valid & (imp3 >= imp_k) & (c > o) & (ibs >= 0.56) & h4_bull
    sig_s = base & lon_ok & valid & (imp3 <= -imp_k) & (c < o) & (ibs <= 0.44) & h4_bear
    return sig_l, sig_s


def _signals_fx03(
    ind: Dict[str, Any], params: Dict[str, Any], base: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    h, l, c = ind["h"], ind["l"], ind["c"]
    ibs = np.asarray(ind["ibs"], dtype=np.float64)
    o_hr = np.asarray(ind["o_hr"], dtype=np.int8)

    if "fx3_adx" in ind:
        adx_v = np.asarray(ind["fx3_adx"], dtype=np.float64)
        pad2 = np.asarray(ind["fx3_pad2"], dtype=np.float64)
        pdi = np.asarray(ind["fx3_pdi"], dtype=np.float64)
        mdi = np.asarray(ind["fx3_mdi"], dtype=np.float64)
        e21 = np.asarray(ind["fx3_e21"], dtype=np.float64)
    else:
        adx_v, pdi, mdi = adx_di(h, l, c, 14)
        pad2 = shift_past(adx_v, 2)
        e21 = ema(c, 21)

    adx_min = float(params.get("adx_min", 21.0))
    di_gap = float(params.get("di_gap", 5.0))
    sess_ok = _session_mask(o_hr, str(params.get("sess", "all_clean")))
    valid = (
        np.isfinite(adx_v)
        & np.isfinite(pad2)
        & np.isfinite(pdi)
        & np.isfinite(mdi)
        & np.isfinite(e21)
        & np.isfinite(ibs)
    )
    adx_ok = (adx_v >= adx_min) & (adx_v > pad2)
    h4_bull = np.asarray(ind["h4_bull"], dtype=bool)
    h4_bear = np.asarray(ind["h4_bear"], dtype=bool)

    sig_l = base & sess_ok & valid & adx_ok & ((pdi - mdi) >= di_gap) & (c > e21) & (ibs >= 0.55) & h4_bull
    sig_s = base & sess_ok & valid & adx_ok & ((mdi - pdi) >= di_gap) & (c < e21) & (ibs <= 0.45) & h4_bear
    return sig_l, sig_s


_SIGNAL_HANDLERS = {
    "FX_01": _signals_fx01,
    "FX_02": _signals_fx02,
    "FX_03": _signals_fx03,
}


def compute_fam_eurfranc_signals(
    fam: str,
    ind: Dict[str, Any],
    params: Dict[str, Any],
    base_ok: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Computes strictly causal `(sig_l, sig_s, el, ex_s)` for `FX_01..FX_03`."""
    return dispatch_family_signals(fam, ind, params, base_ok, _SIGNAL_HANDLERS)
