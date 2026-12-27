#!/usr/bin/env python3
"""
Shared Execution, Signal Finalization & Grid Helpers (`ta_edge_sop/lib/execution.py`)
=====================================================================================
Common utilities for building empty signal buffers, enforcing mutual exclusion and
canonical dtypes, normalizing exit/risk profiles, generating Cartesian parameter grids,
and dispatching family signal generators.
"""
from __future__ import annotations

import itertools
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    from numba import njit
except ImportError:
    def njit(*args, **kwargs):
        if len(args) == 1 and callable(args[0]) and not kwargs:
            return args[0]
        return lambda fn: fn

MODULAR_SWARM_PREFIXES: Tuple[str, ...] = (
    "SW_", "MR_", "MX_", "CX_", "SX_", "AX_", "EX_",
    "HX_", "OX_", "FX_", "RX_", "KX_", "QX_", "VX_",
    "DX_", "PX_", "UX_", "WX_", "NX_", "YX_", "LX_", "ZX_",
)
SWING_EXIT_PREFIXES: Tuple[str, ...] = (
    "SW_", "CX_03", "SX_01", "SX_02", "AX_03", "EX_02",
    "HX_", "OX_", "FX_", "RX_", "KX_03", "QX_02", "VX_02", "VX_03",
    "DX_", "PX_01", "PX_02", "UX_01", "UX_02", "WX_02",
    "NX_01", "NX_02", "YX_01", "YX_03", "LX_01", "LX_02", "ZX_",
)
MR_EXIT_PREFIXES: Tuple[str, ...] = (
    "MR_", "MX_", "CX_01", "CX_02", "SX_03", "AX_01",
    "AX_02", "EX_01", "EX_03", "KX_01", "KX_02", "QX_01", "QX_03", "VX_01",
    "PX_03", "UX_03", "WX_01", "WX_03", "NX_03", "YX_02", "LX_03",
)

__all__ = [
    "MODULAR_SWARM_PREFIXES",
    "SWING_EXIT_PREFIXES",
    "MR_EXIT_PREFIXES",
    "build_empty_signals",
    "finalize_signals",
    "apply_exit_profile",
    "apply_side_filter",
    "arm_pullback_limit_entries",
    "arm_stop_breakout_entries",
    "cartesian_grid",
    "dispatch_family_signals",
]


def build_empty_signals(n: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return zero-initialized `(sig_l, sig_s, el, ex_s)` arrays of length `n`."""
    size = max(0, int(n))
    return (
        np.zeros(size, dtype=bool),
        np.zeros(size, dtype=bool),
        np.zeros(size, dtype=np.uint8),
        np.zeros(size, dtype=np.uint8),
    )


def finalize_signals(
    sig_l: np.ndarray,
    sig_s: np.ndarray,
    el: Optional[np.ndarray] = None,
    ex_s: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Resolve default `uint8` exit arrays, enforce long/short mutual exclusion,
    and return `(sig_l, sig_s, el, ex_s)` with canonical dtypes.
    """
    sl = np.asarray(sig_l, dtype=bool)
    ss = np.asarray(sig_s, dtype=bool)
    n = len(sl)
    el_arr = np.zeros(n, dtype=np.uint8) if el is None else np.asarray(el, dtype=np.uint8)
    ex_arr = np.zeros(n, dtype=np.uint8) if ex_s is None else np.asarray(ex_s, dtype=np.uint8)

    both = sl & ss
    if np.any(both):
        sl = sl & ~both
        ss = ss & ~both

    return sl.astype(bool, copy=False), ss.astype(bool, copy=False), el_arr, ex_arr


def apply_exit_profile(
    params: Dict[str, Any],
    default_sl: float = 1.8,
    default_tp: float = 4.2,
    default_hold: int = 48,
    default_atr_max: float = 1.80,
    default_roll_flat: int = -1,
    default_cooldown: int = 2,
) -> Dict[str, Any]:
    """Extract and normalize exit and risk parameters from `params`."""
    cd = int(params.get("cooldown", params.get("loss_cd", default_cooldown)))
    return {
        "exit_mode": str(params.get("exit_mode", "tp_time")),
        "sl_m": float(params.get("sl_m", default_sl)),
        "tp_m": float(params.get("tp_m", default_tp)),
        "max_hold": max(1, int(params.get("max_hold", default_hold))),
        "atr_max": float(params.get("atr_max", default_atr_max)),
        "roll_flat": int(params.get("roll_flat", default_roll_flat)),
        "cooldown": cd,
        "loss_cd": cd,
        "adv_cut": float(params.get("adv_cut", 0.0)),
        "prog_lock": int(params.get("prog_lock", 0)),
        "risk_usd": float(params.get("risk_usd", 85.0)),
    }


def cartesian_grid(**axes: Sequence[Any]) -> List[Dict[str, Any]]:
    """Build a parameter grid as a list of dicts from the Cartesian product of `axes`."""
    if not axes:
        return []
    keys = list(axes.keys())
    return [dict(zip(keys, vals)) for vals in itertools.product(*(axes[k] for k in keys))]


def dispatch_family_signals(
    fam: str,
    ind: Dict[str, Any],
    params: Dict[str, Any],
    base_ok: np.ndarray,
    signal_map: Dict[str, Callable],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Dispatch a family signal generator from `signal_map`, handling empty inputs,
    unknown families, `base_ok` boolean casting, and `finalize_signals(...)`.
    """
    fam_code = str(fam).upper()
    n = int(ind.get("n", len(ind["c"]) if "c" in ind else len(base_ok)))
    fn = signal_map.get(fam_code)
    if fn is None or n <= 0:
        return build_empty_signals(max(0, n))

    base_mask = np.asarray(base_ok, dtype=bool)
    res = fn(ind, params, base_mask)
    if len(res) == 2:
        return finalize_signals(res[0], res[1])
    sig_l, sig_s, el, ex_s = res
    return finalize_signals(sig_l, sig_s, el, ex_s)


def apply_side_filter(
    sig_l: np.ndarray,
    sig_s: np.ndarray,
    side: str = "both",
) -> Tuple[np.ndarray, np.ndarray]:
    """Filter `(sig_l, sig_s)` by direction mode `'both'`, `'long_only'`, or `'short_only'`."""
    sl = np.asarray(sig_l, dtype=bool).copy()
    ss = np.asarray(sig_s, dtype=bool).copy()
    if len(sl) != len(ss):
        raise ValueError(f"sig_l length {len(sl)} != sig_s length {len(ss)}")
    mode = str(side).strip().lower()
    if mode == "both":
        return sl, ss
    if mode == "long_only":
        return sl, np.zeros(len(ss), dtype=bool)
    if mode == "short_only":
        return np.zeros(len(sl), dtype=bool), ss
    raise ValueError(f"Unsupported side filter {side!r}; expected 'both', 'long_only', or 'short_only'")


@njit(cache=True)
def _arm_pullback_limit_kernel(
    setup_l: np.ndarray,
    setup_s: np.ndarray,
    o: np.ndarray,
    h: np.ndarray,
    l: np.ndarray,
    c: np.ndarray,
    atr_arr: np.ndarray,
    pb_k: float,
    inval_k: float,
    window: int,
) -> Tuple[np.ndarray, np.ndarray]:
    n = len(c)
    trig_l = np.zeros(n, dtype=np.bool_)
    trig_s = np.zeros(n, dtype=np.bool_)
    if n == 0 or window < 1:
        return trig_l, trig_s

    armed_l = False
    lim_l = 0.0
    inval_l = 0.0
    exp_l = -1

    armed_s = False
    lim_s = 0.0
    inval_s = 0.0
    exp_s = -1

    for t in range(n):
        oi = o[t]
        hi = h[t]
        li = l[t]
        ci = c[t]
        ai = atr_arr[t]
        bar_ok = np.isfinite(oi) and np.isfinite(hi) and np.isfinite(li) and np.isfinite(ci)

        resolved_l = False
        if armed_l:
            if bar_ok:
                if li <= inval_l:
                    armed_l = False
                    resolved_l = True
                elif li <= lim_l and ci > oi:
                    trig_l[t] = True
                    armed_l = False
                    resolved_l = True
                elif t >= exp_l:
                    armed_l = False
            elif t >= exp_l:
                armed_l = False

        resolved_s = False
        if armed_s:
            if bar_ok:
                if hi >= inval_s:
                    armed_s = False
                    resolved_s = True
                elif hi >= lim_s and ci < oi:
                    trig_s[t] = True
                    armed_s = False
                    resolved_s = True
                elif t >= exp_s:
                    armed_s = False
            elif t >= exp_s:
                armed_s = False

        if (not armed_l) and (not resolved_l) and setup_l[t]:
            if np.isfinite(ci) and np.isfinite(ai) and ai > 0.0:
                armed_l = True
                lim_l = ci - pb_k * ai
                inval_l = ci - inval_k * ai
                exp_l = t + window

        if (not armed_s) and (not resolved_s) and setup_s[t]:
            if np.isfinite(ci) and np.isfinite(ai) and ai > 0.0:
                armed_s = True
                lim_s = ci + pb_k * ai
                inval_s = ci + inval_k * ai
                exp_s = t + window

    return trig_l, trig_s


def arm_pullback_limit_entries(
    setup_l: np.ndarray,
    setup_s: np.ndarray,
    o: np.ndarray,
    h: np.ndarray,
    l: np.ndarray,
    c: np.ndarray,
    atr_arr: np.ndarray,
    pb_k: float = 0.5,
    inval_k: float = 1.2,
    window: int = 5,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Strictly causal pullback-limit entry state machine (`@njit(cache=True)`) returning
    `(trig_l, trig_s)` bool arrays.
    """
    sl = np.ascontiguousarray(setup_l, dtype=bool)
    ss = np.ascontiguousarray(setup_s, dtype=bool)
    o_arr = np.ascontiguousarray(o, dtype=np.float64)
    h_arr = np.ascontiguousarray(h, dtype=np.float64)
    l_arr = np.ascontiguousarray(l, dtype=np.float64)
    c_arr = np.ascontiguousarray(c, dtype=np.float64)
    a_arr = np.ascontiguousarray(atr_arr, dtype=np.float64)
    n = len(c_arr)
    if (
        len(sl) != n
        or len(ss) != n
        or len(o_arr) != n
        or len(h_arr) != n
        or len(l_arr) != n
        or len(a_arr) != n
    ):
        raise ValueError("All input arrays to arm_pullback_limit_entries must have equal length")
    w_int = int(window)
    if n == 0 or w_int < 1:
        return np.zeros(n, dtype=bool), np.zeros(n, dtype=bool)
    return _arm_pullback_limit_kernel(sl, ss, o_arr, h_arr, l_arr, c_arr, a_arr, float(pb_k), float(inval_k), w_int)


@njit(cache=True)
def _arm_stop_breakout_kernel(
    setup_l: np.ndarray,
    setup_s: np.ndarray,
    h: np.ndarray,
    l: np.ndarray,
    c: np.ndarray,
    window: int,
) -> Tuple[np.ndarray, np.ndarray]:
    n = len(c)
    trig_l = np.zeros(n, dtype=np.bool_)
    trig_s = np.zeros(n, dtype=np.bool_)
    if n == 0 or window < 1:
        return trig_l, trig_s

    armed_l = False
    armed_high = 0.0
    exp_l = -1

    armed_s = False
    armed_low = 0.0
    exp_s = -1

    for t in range(n):
        hi = h[t]
        li = l[t]
        ci = c[t]
        c_fin = np.isfinite(ci)

        just_trig_l = False
        if armed_l:
            if c_fin and ci > armed_high:
                trig_l[t] = True
                armed_l = False
                just_trig_l = True
            elif t >= exp_l:
                armed_l = False

        just_trig_s = False
        if armed_s:
            if c_fin and ci < armed_low:
                trig_s[t] = True
                armed_s = False
                just_trig_s = True
            elif t >= exp_s:
                armed_s = False

        if (not armed_l) and (not just_trig_l) and setup_l[t] and np.isfinite(hi):
            armed_l = True
            armed_high = hi
            exp_l = t + window

        if (not armed_s) and (not just_trig_s) and setup_s[t] and np.isfinite(li):
            armed_s = True
            armed_low = li
            exp_s = t + window

    return trig_l, trig_s


def arm_stop_breakout_entries(
    setup_l: np.ndarray,
    setup_s: np.ndarray,
    h: np.ndarray,
    l: np.ndarray,
    c: np.ndarray,
    window: int = 4,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Strictly causal stop-breakout entry state machine (`@njit(cache=True)`) returning
    `(trig_l, trig_s)` bool arrays.
    """
    sl = np.ascontiguousarray(setup_l, dtype=bool)
    ss = np.ascontiguousarray(setup_s, dtype=bool)
    h_arr = np.ascontiguousarray(h, dtype=np.float64)
    l_arr = np.ascontiguousarray(l, dtype=np.float64)
    c_arr = np.ascontiguousarray(c, dtype=np.float64)
    n = len(c_arr)
    if len(sl) != n or len(ss) != n or len(h_arr) != n or len(l_arr) != n:
        raise ValueError("All input arrays to arm_stop_breakout_entries must have equal length")
    w_int = int(window)
    if n == 0 or w_int < 1:
        return np.zeros(n, dtype=bool), np.zeros(n, dtype=bool)
    return _arm_stop_breakout_kernel(sl, ss, h_arr, l_arr, c_arr, w_int)
