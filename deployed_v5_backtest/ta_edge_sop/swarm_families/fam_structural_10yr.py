#!/usr/bin/env python3
"""
Strictly-Causal M60-M240 Structural & Swing Strategy Families (`SX_01..SX_03`)
=============================================================================
Owned by `@fam-structural` under `ta_edge_sop/swarm_families/`.

Families:
  - `SX_01` (`TURN_OF_WEEK_RANGE_SWEEP`):
      Causal prior-week / Monday range (strictly prior closed bars only) sweep
      and reclaim on Tue-Thu (`c_dow` in {1, 2, 3}) with `h4_not_strong_bear/bull`
      guard (`roll_flat = -1` compatible).
  - `SX_02` (`NR4_INSIDE_VOL_EXPANSION`):
      Strictly causal narrowest-4-bar / inside-bar compression breakout in the
      direction of `h4_bull` / `h4_bear` with `body_ratio >= 0.42` (`roll_flat = -1`).
  - `SX_03` (`WMR_FIX_EXHAUSTION_REVERSAL`):
      `15:00-18:00` UTC post-fix exhaustion reversal after `>= ext_k * ATR`
      causal 6-bar directional stretch with reversal candle confirmation
      (`c > o` / `c < o` + IBS).
"""
from __future__ import annotations

from typing import Any, Dict, List, Tuple
import numpy as np
import pandas as pd

from tick_engine.core.causal_bars import get_session_dates
from ta_edge_sop.ta_core import atr, ema, rolling_min

FAM_STRUCTURAL_NAMES: Dict[str, str] = {
    "SX_01": "TURN_OF_WEEK_RANGE_SWEEP",
    "SX_02": "NR4_INSIDE_VOL_EXPANSION",
    "SX_03": "WMR_FIX_EXHAUSTION_REVERSAL",
}


def _shift_past(x: np.ndarray, k: int = 1) -> np.ndarray:
    """Returns `x` shifted right by `k` bars with NaN warmup padding (0 lookahead)."""
    out = np.full(len(x), np.nan, dtype=np.float64)
    if len(x) > k:
        out[k:] = x[:-k]
    return out


def _compute_causal_turn_of_week_levels(
    h: np.ndarray,
    l: np.ndarray,
    c: np.ndarray,
    s_dates: np.ndarray,
    tf_min: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Computes strictly causal Monday session range (`mon_h`, `mon_l`) and
    prior-ISO-week high/low/pivot (`w_ph`, `w_pl`, `w_pp`) using ONLY closed bars
    strictly prior to index `i` (`0..i-1`).

    Sunday evening bars are already merged into Monday by `get_session_dates`.
    """
    n = len(c)
    mon_h = np.full(n, np.nan, dtype=np.float64)
    mon_l = np.full(n, np.nan, dtype=np.float64)
    w_ph = np.full(n, np.nan, dtype=np.float64)
    w_pl = np.full(n, np.nan, dtype=np.float64)
    w_pp = np.full(n, np.nan, dtype=np.float64)
    if n == 0:
        return mon_h, mon_l, w_ph, w_pl, w_pp

    sd_idx = pd.DatetimeIndex(s_dates)
    iso = sd_idx.isocalendar()
    yw_arr = (iso.year.to_numpy(dtype=np.int64) * 100) + iso.week.to_numpy(dtype=np.int64)
    s_dow = sd_idx.dayofweek.to_numpy(dtype=np.int8)

    min_wk_bars = max(4, (24 * 60) // max(int(tf_min), 1))
    min_mon_bars = max(3, (12 * 60) // max(int(tf_min), 1))

    cur_yw = -1
    cur_w_h = -1e18
    cur_w_l = 1e18
    cur_w_c = np.nan
    cur_w_cnt = 0

    prev_w_h = np.nan
    prev_w_l = np.nan
    prev_w_pp = np.nan

    mon_h_acc = -1e18
    mon_l_acc = 1e18
    mon_cnt = 0

    for i in range(n):
        yw_i = int(yw_arr[i])
        if yw_i != cur_yw:
            if cur_yw != -1 and cur_w_cnt >= min_wk_bars:
                prev_w_h = cur_w_h
                prev_w_l = cur_w_l
                prev_w_pp = (cur_w_h + cur_w_l + cur_w_c) / 3.0
            cur_yw = yw_i
            cur_w_h = -1e18
            cur_w_l = 1e18
            cur_w_c = np.nan
            cur_w_cnt = 0
            mon_h_acc = -1e18
            mon_l_acc = 1e18
            mon_cnt = 0

        # Emit strictly prior-closed-bar levels before incorporating bar i.
        w_ph[i] = prev_w_h
        w_pl[i] = prev_w_l
        w_pp[i] = prev_w_pp
        if mon_cnt >= min_mon_bars:
            mon_h[i] = mon_h_acc
            mon_l[i] = mon_l_acc

        hi = float(h[i])
        lo = float(l[i])
        ci = float(c[i])
        if hi > cur_w_h:
            cur_w_h = hi
        if lo < cur_w_l:
            cur_w_l = lo
        cur_w_c = ci
        cur_w_cnt += 1

        if int(s_dow[i]) == 0:
            if hi > mon_h_acc:
                mon_h_acc = hi
            if lo < mon_l_acc:
                mon_l_acc = lo
            mon_cnt += 1

    return mon_h, mon_l, w_ph, w_pl, w_pp


def _ensure_base_ind_fields(ctx: Dict[str, Any], ind: Dict[str, Any]) -> None:
    """Ensures base indicator arrays exist on `ind` if called standalone."""
    o = np.asarray(ind.get("o", ctx["o"]), dtype=np.float64)
    h = np.asarray(ind.get("h", ctx["h"]), dtype=np.float64)
    l = np.asarray(ind.get("l", ctx["l"]), dtype=np.float64)
    c = np.asarray(ind.get("c", ctx["c"]), dtype=np.float64)
    n = int(ind.get("n", ctx.get("n", len(c))))
    tf_min = int(ind.get("tf", ctx.get("tf", 60)))

    ind.setdefault("n", n)
    ind.setdefault("tf", tf_min)
    ind.setdefault("o", o)
    ind.setdefault("h", h)
    ind.setdefault("l", l)
    ind.setdefault("c", c)

    if n == 0:
        empty_f = np.empty(0, dtype=np.float64)
        empty_b = np.zeros(0, dtype=bool)
        empty_i = np.empty(0, dtype=np.int8)
        for k, v in (
            ("atr14", empty_f),
            ("rng", empty_f),
            ("ibs", empty_f),
            ("body_ratio", empty_f),
            ("prev_c", empty_f),
            ("prev_h", empty_f),
            ("prev_l", empty_f),
            ("o_hr", empty_i),
            ("c_hr", empty_i),
            ("c_dow", empty_i),
            ("h4_adx14", empty_f),
            ("h4_bull", empty_b),
            ("h4_bear", empty_b),
            ("h4_not_strong_bear", empty_b),
            ("h4_not_strong_bull", empty_b),
        ):
            ind.setdefault(k, v)
        return

    rng = np.asarray(ind.get("rng", np.maximum(h - l, 1e-12)), dtype=np.float64)
    ind.setdefault("rng", rng)
    if "atr14" not in ind:
        ind["atr14"] = atr(h, l, c, 14)
    ind.setdefault("ibs", (c - l) / rng)
    ind.setdefault("body_ratio", np.abs(c - o) / rng)
    ind.setdefault("prev_c", _shift_past(c, 1))
    ind.setdefault("prev_h", _shift_past(h, 1))
    ind.setdefault("prev_l", _shift_past(l, 1))
    ind.setdefault("o_hr", np.asarray(ctx["o_hr"], dtype=np.int8))
    ind.setdefault("c_hr", np.asarray(ctx["c_hr"], dtype=np.int8))
    if "c_dow" not in ind:
        ind["c_dow"] = (
            np.asarray(ctx["c_dow"], dtype=np.int8)
            if "c_dow" in ctx
            else ctx["bars"].index.dayofweek.to_numpy(np.int8)
        )
    ind.setdefault("h4_adx14", np.asarray(ctx.get("h4_adx14", np.full(n, 20.0)), dtype=np.float64))
    ind.setdefault("h4_bull", np.asarray(ctx["h4_bull"], dtype=bool))
    ind.setdefault("h4_bear", np.asarray(ctx["h4_bear"], dtype=bool))
    ind.setdefault("h4_not_strong_bear", np.asarray(ctx["h4_not_strong_bear"], dtype=bool))
    ind.setdefault("h4_not_strong_bull", np.asarray(ctx["h4_not_strong_bull"], dtype=bool))


def build_fam_structural_grid(fam: str) -> List[Dict[str, Any]]:
    """Builds the 36-config parameter grid for `SX_01`, `SX_02`, or `SX_03`."""
    code = str(fam).upper()
    grid: List[Dict[str, Any]] = []
    if code == "SX_01":
        for lvl_mode in ("mon_range", "wk_mon_union"):
            for reclaim_m in ("wick_1b", "trap_2b"):
                for ex in ("be_ratchet", "ind_exit", "chandelier_22"):
                    for sl_m, tp_m, mh in ((1.4, 3.0, 24), (1.7, 3.8, 36), (2.0, 4.6, 48)):
                        grid.append({
                            "lvl_mode": lvl_mode,
                            "reclaim_m": reclaim_m,
                            "exit_mode": ex,
                            "sl_m": sl_m,
                            "tp_m": tp_m,
                            "max_hold": mh,
                            "atr_max": 1.80,
                            "roll_flat": -1,
                        })
    elif code == "SX_02":
        for comp_mode in ("nr4_break", "ib_break", "nr4_2b_box"):
            for br_min in (0.42, 0.50):
                for ex in ("be_ratchet", "chandelier_22", "ind_exit"):
                    for sl_m, tp_m, mh in ((1.5, 3.6, 32), (1.9, 4.8, 52)):
                        grid.append({
                            "comp_mode": comp_mode,
                            "br_min": br_min,
                            "exit_mode": ex,
                            "sl_m": sl_m,
                            "tp_m": tp_m,
                            "max_hold": mh,
                            "atr_max": 1.85,
                            "roll_flat": -1,
                        })
    elif code == "SX_03":
        for ext_k in (1.15, 1.50, 1.85):
            for guard in ("h4_guard", "adx_cap"):
                for ex in ("ind_exit", "be_ratchet", "ratchet_stale"):
                    for sl_m, tp_m, mh, rf in ((1.4, 2.8, 18, 0), (1.7, 3.6, 28, -1)):
                        grid.append({
                            "ext_k": ext_k,
                            "guard": guard,
                            "exit_mode": ex,
                            "sl_m": sl_m,
                            "tp_m": tp_m,
                            "max_hold": mh,
                            "atr_max": 1.75,
                            "roll_flat": rf,
                        })
    return grid


def precompute_fam_structural_indicators(
    fam: str, ctx: Dict[str, Any], ind: Dict[str, Any]
) -> Dict[str, Any]:
    """Adds strictly causal structural indicators for `SX_01..SX_03` onto `ind`."""
    code = str(fam).upper()
    _ensure_base_ind_fields(ctx, ind)

    n = int(ind["n"])
    tf_min = int(ind["tf"])
    h = ind["h"]
    l = ind["l"]
    c = ind["c"]
    atr14 = ind["atr14"]
    rng = ind["rng"]

    if code == "SX_01":
        if "s_dates" not in ind:
            ind["s_dates"] = (
                get_session_dates(ctx["bars"], timeframe_min=tf_min)
                if n > 0
                else np.empty(0, dtype=object)
            )
        mon_h, mon_l, w_ph, w_pl, w_pp = _compute_causal_turn_of_week_levels(
            h, l, c, ind["s_dates"], tf_min
        )
        ind["sx1_mon_h"] = mon_h
        ind["sx1_mon_l"] = mon_l
        ind["sx1_w_ph"] = w_ph
        ind["sx1_w_pl"] = w_pl
        ind["sx1_w_pp"] = w_pp
    elif code == "SX_02":
        h1 = ind["prev_h"]
        l1 = ind["prev_l"]
        h2 = _shift_past(h, 2)
        l2 = _shift_past(l, 2)
        rng1 = _shift_past(rng, 1)
        min_rng_prev3 = _shift_past(rolling_min(rng, 3), 2) if n >= 5 else np.full(n, np.nan, dtype=np.float64)
        atr_prev = _shift_past(atr14, 1)

        ind["sx2_h1"] = h1
        ind["sx2_l1"] = l1
        ind["sx2_box_h2"] = np.maximum(h1, h2)
        ind["sx2_box_l2"] = np.minimum(l1, l2)
        ind["sx2_was_nr4"] = np.isfinite(rng1) & np.isfinite(min_rng_prev3) & (rng1 < min_rng_prev3)
        ind["sx2_was_ib"] = (
            np.isfinite(h2) & np.isfinite(l2) & (h1 <= h2) & (l1 >= l2) & ((h1 < h2) | (l1 > l2))
        )
        ind["sx2_comp_atr"] = np.isfinite(rng1) & np.isfinite(atr_prev) & (rng1 <= 0.95 * atr_prev)
        ind["sx2_e34"] = ema(c, 34) if n > 0 else np.empty(0, dtype=np.float64)
    elif code == "SX_03":
        if n > 0:
            ret6 = (c - _shift_past(c, 6)) / np.maximum(atr14, 1e-12)
            ind["sx3_pret6"] = _shift_past(ret6, 1)
            ind["sx3_e16"] = ema(c, 16)
        else:
            ind["sx3_pret6"] = np.empty(0, dtype=np.float64)
            ind["sx3_e16"] = np.empty(0, dtype=np.float64)

    return ind


def _sweep_reclaim_mask(
    lvl: np.ndarray,
    px_ext: np.ndarray,
    prev_ext: np.ndarray,
    prev_c: np.ndarray,
    c: np.ndarray,
    is_long: bool,
    reclaim_m: str,
) -> np.ndarray:
    """Evaluates 1-bar wick or 2-bar trap sweep & reclaim against `lvl`."""
    finite_lvl = np.isfinite(lvl)
    if is_long:
        wick = px_ext < lvl
        if reclaim_m == "trap_2b":
            trap = np.isfinite(prev_ext) & np.isfinite(prev_c) & (prev_ext < lvl) & (prev_c <= lvl)
            swept = wick | trap
        else:
            swept = wick
        return finite_lvl & swept & (c > lvl)

    wick = px_ext > lvl
    if reclaim_m == "trap_2b":
        trap = np.isfinite(prev_ext) & np.isfinite(prev_c) & (prev_ext > lvl) & (prev_c >= lvl)
        swept = wick | trap
    else:
        swept = wick
    return finite_lvl & swept & (c < lvl)


def compute_fam_structural_signals(
    fam: str,
    ind: Dict[str, Any],
    params: Dict[str, Any],
    base_ok: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Computes `(sig_l, sig_s, el, ex_s)` for `SX_01..SX_03`."""
    code = str(fam).upper()
    n = int(ind["n"])
    sig_l = np.zeros(n, dtype=bool)
    sig_s = np.zeros(n, dtype=bool)
    el = np.zeros(n, dtype=np.uint8)
    ex_s = np.zeros(n, dtype=np.uint8)
    if n == 0:
        return sig_l, sig_s, el, ex_s

    base = np.asarray(base_ok, dtype=bool)
    o, h, l, c = ind["o"], ind["h"], ind["l"], ind["c"]
    ibs = ind["ibs"]

    if code == "SX_01":
        dow = ind["c_dow"]
        dow_ok = (dow == 1) | (dow == 2) | (dow == 3)
        mon_h, mon_l = ind["sx1_mon_h"], ind["sx1_mon_l"]
        w_ph, w_pl, w_pp = ind["sx1_w_ph"], ind["sx1_w_pl"], ind["sx1_w_pp"]
        prev_l, prev_h, prev_c = ind["prev_l"], ind["prev_h"], ind["prev_c"]
        lvl_mode = str(params.get("lvl_mode", "mon_range"))
        reclaim_m = str(params.get("reclaim_m", "wick_1b"))

        sw_l = _sweep_reclaim_mask(mon_l, l, prev_l, prev_c, c, True, reclaim_m)
        sw_s = _sweep_reclaim_mask(mon_h, h, prev_h, prev_c, c, False, reclaim_m)
        mon_mid = 0.5 * (mon_h + mon_l)
        if lvl_mode == "wk_mon_union":
            sw_l = sw_l | _sweep_reclaim_mask(w_pl, l, prev_l, prev_c, c, True, reclaim_m)
            sw_s = sw_s | _sweep_reclaim_mask(w_ph, h, prev_h, prev_c, c, False, reclaim_m)
            mid = np.where(np.isfinite(mon_mid), mon_mid, w_pp)
        else:
            mid = mon_mid

        sig_l = base & dow_ok & sw_l & (c > o) & (ibs >= 0.52) & ind["h4_not_strong_bear"]
        sig_s = base & dow_ok & sw_s & (c < o) & (ibs <= 0.48) & ind["h4_not_strong_bull"]
        el = (np.isfinite(mid) & (c >= mid)).astype(np.uint8)
        ex_s = (np.isfinite(mid) & (c <= mid)).astype(np.uint8)

    elif code == "SX_02":
        comp_mode = str(params.get("comp_mode", "nr4_break"))
        br_min = max(0.42, float(params.get("br_min", 0.42)))
        if comp_mode == "nr4_break":
            comp_ok = ind["sx2_was_nr4"]
            lvl_h, lvl_l = ind["sx2_h1"], ind["sx2_l1"]
        elif comp_mode == "ib_break":
            comp_ok = ind["sx2_was_ib"]
            lvl_h, lvl_l = ind["sx2_h1"], ind["sx2_l1"]
        else:
            comp_ok = (ind["sx2_was_nr4"] | ind["sx2_was_ib"]) & ind["sx2_comp_atr"]
            lvl_h, lvl_l = ind["sx2_box_h2"], ind["sx2_box_l2"]

        body_ok = ind["body_ratio"] >= br_min
        sig_l = (
            base
            & comp_ok
            & np.isfinite(lvl_h)
            & (c > lvl_h)
            & body_ok
            & (c > o)
            & (ibs >= 0.54)
            & ind["h4_bull"]
        )
        sig_s = (
            base
            & comp_ok
            & np.isfinite(lvl_l)
            & (c < lvl_l)
            & body_ok
            & (c < o)
            & (ibs <= 0.46)
            & ind["h4_bear"]
        )
        e34 = ind["sx2_e34"]
        el = (np.isfinite(e34) & (c < e34)).astype(np.uint8)
        ex_s = (np.isfinite(e34) & (c > e34)).astype(np.uint8)

    elif code == "SX_03":
        o_hr, c_hr = ind["o_hr"], ind["c_hr"]
        fix_ok = ((o_hr >= 15) & (o_hr <= 18)) | ((c_hr >= 16) & (c_hr <= 18))
        ext_k = float(params.get("ext_k", 1.65))
        pret6 = ind["sx3_pret6"]

        guard_l = ind["h4_not_strong_bear"]
        guard_s = ind["h4_not_strong_bull"]
        if str(params.get("guard", "h4_guard")) == "adx_cap":
            adx_ok = np.isfinite(ind["h4_adx14"]) & (ind["h4_adx14"] <= 36.0)
            guard_l = guard_l & adx_ok
            guard_s = guard_s & adx_ok

        sig_l = (
            base
            & fix_ok
            & guard_l
            & np.isfinite(pret6)
            & (pret6 <= -ext_k)
            & (c > o)
            & (ibs >= 0.52)
        )
        sig_s = (
            base
            & fix_ok
            & guard_s
            & np.isfinite(pret6)
            & (pret6 >= ext_k)
            & (c < o)
            & (ibs <= 0.48)
        )
        e16 = ind["sx3_e16"]
        el = (np.isfinite(e16) & (c >= e16)).astype(np.uint8)
        ex_s = (np.isfinite(e16) & (c <= e16)).astype(np.uint8)

    return sig_l, sig_s, el, ex_s
