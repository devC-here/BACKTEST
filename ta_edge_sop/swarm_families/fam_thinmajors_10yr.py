#!/usr/bin/env python3
"""
Thin-Edge Majors Strictly-Causal Swing Families (`RX_01..RX_03`)
=================================================================
Targeted for `GBPUSD`, `AUDUSD`, `USDCAD`, and `AUDJPY` on `M60-M240` with
`roll_flat = -1`, zero sub-spread clipping, and wide swing exits (`chandelier_22`,
`be_ratchet`, `tp_time`):
  - `RX_01` (`NY_OVERLAP_SWEEP_AND_GO_SWING`): Causal N-bar swing high/low liquidity
    sweep-reclaim and clean breakout continuation during NY-overlap (`11..17` UTC)
    or London-NY (`07..17` UTC).
  - `RX_02` (`EMA_RIBBON_RSI5_HOOK_SWING`): Causal 13/34/89 EMA ribbon trend with
    HTF alignment (`h4_only` / `d1_h4`) and RSI(5) pullback hook above/below EMA(34).
  - `RX_03` (`NR_CLUSTER_EXPANSION_SWING`): Causal NR4/NR7/NR10 narrow-range
    cluster compression followed by ATR expansion breakout aligned with H4 regime.
"""
from __future__ import annotations

from typing import Any, Dict, List, Tuple
import numpy as np

from ta_edge_sop.lib import (
    atr,
    dispatch_family_signals,
    ema,
    ensure_base_ind,
    rsi,
    shift_past,
)
from ta_edge_sop.ta_core import rolling_max, rolling_min

FAM_THINMAJORS_NAMES: Dict[str, str] = {
    "RX_01": "NY_OVERLAP_SWEEP_AND_GO_SWING",
    "RX_02": "EMA_RIBBON_RSI5_HOOK_SWING",
    "RX_03": "NR_CLUSTER_EXPANSION_SWING",
}

_RX1_LOOKBACKS: Tuple[int, ...] = (8, 14, 22)
_RX3_NR_LOOKBACKS: Tuple[int, ...] = (4, 7, 10)


def _session_mask(o_hr: np.ndarray, sess: str) -> np.ndarray:
    """Returns bar-open-hour mask for NY overlap (`11..17`), Lon-NY (`07..17`), or all."""
    if sess == "ny_ovlp":
        return (o_hr >= 11) & (o_hr <= 17)
    if sess == "lon_ny":
        return (o_hr >= 7) & (o_hr <= 17)
    return np.ones(len(o_hr), dtype=bool)


def _ensure_base_ind(ctx: Dict[str, Any], ind: Dict[str, Any]) -> None:
    """Populates base causal arrays via `ensure_base_ind` plus `prev_*` and `d1_*` fields."""
    ensure_base_ind(ctx, ind)
    n = int(ind["n"])
    if n == 0:
        empty_f = np.empty(0, dtype=np.float64)
        empty_b = np.zeros(0, dtype=bool)
        for key in ("prev_c", "prev_h", "prev_l"):
            ind.setdefault(key, empty_f)
        for key in ("d1_bull", "d1_bear"):
            ind.setdefault(key, empty_b)
        return

    if "prev_c" not in ind:
        ind["prev_c"] = shift_past(ind["c"], 1)
    if "prev_h" not in ind:
        ind["prev_h"] = shift_past(ind["h"], 1)
    if "prev_l" not in ind:
        ind["prev_l"] = shift_past(ind["l"], 1)
    if "d1_bull" not in ind:
        ind["d1_bull"] = (
            np.asarray(ctx["d1_bull"], dtype=bool)
            if "d1_bull" in ctx
            else ind["h4_bull"]
        )
    if "d1_bear" not in ind:
        ind["d1_bear"] = (
            np.asarray(ctx["d1_bear"], dtype=bool)
            if "d1_bear" in ctx
            else ind["h4_bear"]
        )


def _precompute_rx01(ctx: Dict[str, Any], ind: Dict[str, Any]) -> None:
    """Precomputes causal N-bar rolling highs/lows for `RX_01`."""
    n = int(ind["n"])
    h, l = ind["h"], ind["l"]
    if n == 0:
        empty_f = np.empty(0, dtype=np.float64)
        for lb in _RX1_LOOKBACKS:
            ind[f"rx1_hh_{lb}"] = empty_f
            ind[f"rx1_ll_{lb}"] = empty_f
        return

    for lb in _RX1_LOOKBACKS:
        ind[f"rx1_hh_{lb}"] = shift_past(rolling_max(h, lb), 1)
        ind[f"rx1_ll_{lb}"] = shift_past(rolling_min(l, lb), 1)


def _precompute_rx02(ctx: Dict[str, Any], ind: Dict[str, Any]) -> None:
    """Precomputes causal EMA(13/34/89) ribbon and RSI(5) hook arrays for `RX_02`."""
    n = int(ind["n"])
    c = ind["c"]
    if n == 0:
        empty_f = np.empty(0, dtype=np.float64)
        for key in ("rx2_e13", "rx2_e34", "rx2_e89", "rx2_r5", "rx2_pr5"):
            ind[key] = empty_f
        return

    r5 = rsi(c, 5)
    ind["rx2_e13"] = ema(c, 13)
    ind["rx2_e34"] = ema(c, 34)
    ind["rx2_e89"] = ema(c, 89)
    ind["rx2_r5"] = r5
    ind["rx2_pr5"] = shift_past(r5, 1)


def _precompute_rx03(ctx: Dict[str, Any], ind: Dict[str, Any]) -> None:
    """Precomputes causal raw bar range, prior range, and NR cluster minima for `RX_03`."""
    n = int(ind["n"])
    h, l = ind["h"], ind["l"]
    if n == 0:
        empty_f = np.empty(0, dtype=np.float64)
        ind["rx3_rng"] = empty_f
        ind["rx3_prng"] = empty_f
        for nr_k in _RX3_NR_LOOKBACKS:
            ind[f"rx3_min_rng_{nr_k}"] = empty_f
        return

    raw_rng = h - l
    ind["rx3_rng"] = raw_rng
    ind["rx3_prng"] = shift_past(raw_rng, 1)
    for nr_k in _RX3_NR_LOOKBACKS:
        ind[f"rx3_min_rng_{nr_k}"] = shift_past(rolling_min(raw_rng, nr_k), 1)


_PRECOMPUTE_MAP = {
    "RX_01": _precompute_rx01,
    "RX_02": _precompute_rx02,
    "RX_03": _precompute_rx03,
}


def precompute_fam_thinmajors_indicators(
    fam: str, ctx: Dict[str, Any], ind: Dict[str, Any]
) -> Dict[str, Any]:
    """Adds strictly causal indicator arrays for `RX_01..RX_03` onto `ind` safely."""
    code = str(fam).upper()
    _ensure_base_ind(ctx, ind)
    fn = _PRECOMPUTE_MAP.get(code)
    if fn is not None:
        fn(ctx, ind)
    return ind


def build_fam_thinmajors_grid(fam: str) -> List[Dict[str, Any]]:
    """Builds discovery parameter grids for `RX_01` (48), `RX_02` (48), and `RX_03` (36)."""
    code = str(fam).upper()
    grid: List[Dict[str, Any]] = []

    if code == "RX_01":
        exits_1 = (
            ("tp_time", 1.5, 3.2, 26),
            ("chandelier_22", 1.7, 4.0, 36),
            ("chandelier_22", 1.9, 4.6, 46),
            ("be_ratchet", 1.6, 3.6, 32),
        )
        for lb in _RX1_LOOKBACKS:
            for sess in ("ny_ovlp", "lon_ny"):
                for mode in ("sweep_reclaim", "clean_break"):
                    for ex_m, sl_m, tp_m, mh in exits_1:
                        grid.append({
                            "lb": lb,
                            "sess": sess,
                            "mode": mode,
                            "exit_mode": ex_m,
                            "sl_m": sl_m,
                            "tp_m": tp_m,
                            "max_hold": mh,
                            "atr_max": 1.80,
                            "roll_flat": -1,
                        })
    elif code == "RX_02":
        exits_2 = (
            ("chandelier_22", 1.6, 3.8, 34),
            ("chandelier_22", 1.9, 4.8, 48),
            ("be_ratchet", 1.6, 3.6, 32),
            ("tp_time", 1.7, 4.0, 38),
        )
        for htf in ("h4_only", "d1_h4"):
            for r_th in (30.0, 36.0, 42.0):
                for sess in ("all_clean", "lon_ny"):
                    for ex_m, sl_m, tp_m, mh in exits_2:
                        grid.append({
                            "htf": htf,
                            "r_th": r_th,
                            "sess": sess,
                            "exit_mode": ex_m,
                            "sl_m": sl_m,
                            "tp_m": tp_m,
                            "max_hold": mh,
                            "atr_max": 1.80,
                            "roll_flat": -1,
                        })
    elif code == "RX_03":
        exits_3 = (
            ("chandelier_22", 1.5, 3.6, 32),
            ("chandelier_22", 1.9, 4.6, 46),
            ("tp_time", 1.6, 3.8, 36),
            ("tp_time", 2.0, 4.8, 50),
            ("be_ratchet", 1.5, 3.4, 30),
            ("be_ratchet", 1.8, 4.2, 40),
        )
        for nr_k in _RX3_NR_LOOKBACKS:
            for exp_k in (0.9, 1.2):
                for ex_m, sl_m, tp_m, mh in exits_3:
                    grid.append({
                        "nr_k": nr_k,
                        "exp_k": exp_k,
                        "exit_mode": ex_m,
                        "sl_m": sl_m,
                        "tp_m": tp_m,
                        "max_hold": mh,
                        "atr_max": 1.85,
                        "roll_flat": -1,
                    })

    return grid


def _signals_rx01(
    ind: Dict[str, Any], params: Dict[str, Any], base_ok: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    o, h, l, c = ind["o"], ind["h"], ind["l"], ind["c"]
    ibs, o_hr, pc = ind["ibs"], ind["o_hr"], ind["prev_c"]
    n = len(c)

    lb = int(params.get("lb", 14))
    if f"rx1_hh_{lb}" in ind and f"rx1_ll_{lb}" in ind:
        hh = ind[f"rx1_hh_{lb}"]
        ll = ind[f"rx1_ll_{lb}"]
    else:
        hh = shift_past(rolling_max(h, lb), 1)
        ll = shift_past(rolling_min(l, lb), 1)

    sess_ok = _session_mask(o_hr, str(params.get("sess", "ny_ovlp")))
    mode = str(params.get("mode", "sweep_reclaim"))

    if mode == "clean_break":
        sig_l = (
            base_ok
            & sess_ok
            & np.isfinite(hh)
            & np.isfinite(pc)
            & (pc <= hh)
            & (c > hh)
            & (ibs >= 0.58)
            & ind["h4_bull"]
            & ind["d1_bull"]
        )
        sig_s = (
            base_ok
            & sess_ok
            & np.isfinite(ll)
            & np.isfinite(pc)
            & (pc >= ll)
            & (c < ll)
            & (ibs <= 0.42)
            & ind["h4_bear"]
            & ind["d1_bear"]
        )
    else:
        sig_l = (
            base_ok
            & sess_ok
            & np.isfinite(ll)
            & (l < ll)
            & (c > ll)
            & (c > o)
            & (ibs >= 0.55)
            & ind["h4_not_strong_bear"]
        )
        sig_s = (
            base_ok
            & sess_ok
            & np.isfinite(hh)
            & (h > hh)
            & (c < hh)
            & (c < o)
            & (ibs <= 0.45)
            & ind["h4_not_strong_bull"]
        )

    zeros = np.zeros(n, dtype=np.uint8)
    return sig_l, sig_s, zeros, zeros.copy()


def _signals_rx02(
    ind: Dict[str, Any], params: Dict[str, Any], base_ok: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    o, c = ind["o"], ind["c"]
    o_hr = ind["o_hr"]
    e13, e34, e89 = ind["rx2_e13"], ind["rx2_e34"], ind["rx2_e89"]
    r5, pr5 = ind["rx2_r5"], ind["rx2_pr5"]

    sess_ok = _session_mask(o_hr, str(params.get("sess", "all_clean")))
    if str(params.get("htf", "h4_only")) == "d1_h4":
        htf_l = ind["h4_bull"] & ind["d1_bull"]
        htf_s = ind["h4_bear"] & ind["d1_bear"]
    else:
        htf_l = ind["h4_bull"]
        htf_s = ind["h4_bear"]

    r_th = float(params.get("r_th", 36.0))
    valid = (
        np.isfinite(e13)
        & np.isfinite(e34)
        & np.isfinite(e89)
        & np.isfinite(r5)
        & np.isfinite(pr5)
    )

    sig_l = (
        base_ok
        & sess_ok
        & valid
        & htf_l
        & (e13 > e34)
        & (e34 > e89)
        & (pr5 <= r_th)
        & (r5 > pr5)
        & (c > e34)
        & (c > o)
    )
    sig_s = (
        base_ok
        & sess_ok
        & valid
        & htf_s
        & (e13 < e34)
        & (e34 < e89)
        & (pr5 >= (100.0 - r_th))
        & (r5 < pr5)
        & (c < e34)
        & (c < o)
    )

    valid_e34 = np.isfinite(e34)
    el = (valid_e34 & (c < e34)).astype(np.uint8)
    ex_s = (valid_e34 & (c > e34)).astype(np.uint8)
    return sig_l, sig_s, el, ex_s


def _signals_rx03(
    ind: Dict[str, Any], params: Dict[str, Any], base_ok: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    h, l, c = ind["h"], ind["l"], ind["c"]
    atr14, ibs = ind["atr14"], ind["ibs"]
    ph1, pl1 = ind["prev_h"], ind["prev_l"]
    n = len(c)

    raw_rng = ind["rx3_rng"] if "rx3_rng" in ind else (h - l)
    prng = ind["rx3_prng"] if "rx3_prng" in ind else shift_past(raw_rng, 1)
    nr_k = int(params.get("nr_k", 7))
    if f"rx3_min_rng_{nr_k}" in ind:
        min_rng = ind[f"rx3_min_rng_{nr_k}"]
    else:
        min_rng = shift_past(rolling_min(raw_rng, nr_k), 1)

    exp_k = float(params.get("exp_k", 0.9))
    valid = (
        np.isfinite(prng)
        & np.isfinite(min_rng)
        & np.isfinite(atr14)
        & (atr14 > 0.0)
        & (prng <= 1.05 * min_rng)
        & (raw_rng >= exp_k * atr14)
    )

    sig_l = (
        base_ok
        & valid
        & np.isfinite(ph1)
        & (c > ph1)
        & (ibs >= 0.58)
        & ind["h4_bull"]
    )
    sig_s = (
        base_ok
        & valid
        & np.isfinite(pl1)
        & (c < pl1)
        & (ibs <= 0.42)
        & ind["h4_bear"]
    )

    zeros = np.zeros(n, dtype=np.uint8)
    return sig_l, sig_s, zeros, zeros.copy()


_SIGNAL_MAP = {
    "RX_01": _signals_rx01,
    "RX_02": _signals_rx02,
    "RX_03": _signals_rx03,
}


def compute_fam_thinmajors_signals(
    fam: str,
    ind: Dict[str, Any],
    params: Dict[str, Any],
    base_ok: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Computes strictly causal `(sig_l, sig_s, el, ex_s)` for `RX_01..RX_03`."""
    return dispatch_family_signals(fam, ind, params, base_ok, _SIGNAL_MAP)
