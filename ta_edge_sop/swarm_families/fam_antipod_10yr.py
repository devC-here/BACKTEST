#!/usr/bin/env python3
"""
Antipodean Crosses Strictly-Causal Mean-Reversion & Swing Pivot Families (`AX_01..AX_03`)
==========================================================================================
Engineered for `NZDCAD`, `AUDCAD`, `AUDNZD`, and `EURNZD` on M120/M180/M240 with wide
ATR stops/targets (`roll_flat = -1`, `atr_max = 1.75`, no sub-spread clipping) calibrated
for `18-32` trades/yr:
  - `AX_01` (`ANTIPOD_OCEANIA_LONDON_DRIFT_FADE`):
      Fades prior-bar intraday drift from causal `day_open` during `lon_handoff` (`07..11`
      UTC) or `lon_ny` (`07..15` UTC) with reversal candle, `IBS`, and `h4_not_strong_*`
      guards; indicator exit at `ema(c, 16)`.
  - `AX_02` (`COMMODITY_CROSS_RSI_ATR_CHANNEL`):
      ATR channel touch around `ema20`/`ema32` paired with an RSI(7) oversold/overbought
      hook (`<= 32` / `>= 68`) and `h4_adx14 <= adx_max`; indicator exit at `ema_n`.
  - `AX_03` (`CROSS_SWING_PIVOT_RECLAIM`):
      Strictly causal prior-day high/low (`d_pl`/`d_ph`), daily `S1/R1`, and weekly
      `S1/R1` reclaim setups gated by `h4_not_strong_*`; indicator exit at `d_pp` / `w_pp`.
"""
from __future__ import annotations

from typing import Any, Dict, List, Tuple
import numpy as np
import pandas as pd

from ta_edge_sop.ta_core import (
    atr,
    compute_prior_day_pivots,
    compute_prior_week_pivots,
    ema,
    get_session_dates,
    get_session_hours,
    rsi,
)

FAM_ANTIPOD_NAMES: Dict[str, str] = {
    "AX_01": "ANTIPOD_OCEANIA_LONDON_DRIFT_FADE",
    "AX_02": "COMMODITY_CROSS_RSI_ATR_CHANNEL",
    "AX_03": "CROSS_SWING_PIVOT_RECLAIM",
}

_AX2_EMA_LENS = (20, 32)


def _shift_past(x: np.ndarray, k: int = 1) -> np.ndarray:
    """Strictly causal lag shift (`out[i] = x[i - k]`, leading `NaN`)."""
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


def _get_atr14(ind: Dict[str, Any], h: np.ndarray, l: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Returns cached ATR(14) from `ind` or computes it causally."""
    if "atr14" in ind:
        return np.asarray(ind["atr14"], dtype=np.float64)
    if len(c) == 0:
        return np.empty(0, dtype=np.float64)
    return atr(h, l, c, 14)


def _ensure_base_ind(ctx: Dict[str, Any], ind: Dict[str, Any]) -> None:
    """Populates missing base indicator fields onto `ind` from `ctx` without clobbering."""
    bars = ctx.get("bars")
    o = np.asarray(ind.get("o", ctx["o"] if "o" in ctx else bars["open"]), dtype=np.float64)
    h = np.asarray(ind.get("h", ctx["h"] if "h" in ctx else bars["high"]), dtype=np.float64)
    l = np.asarray(ind.get("l", ctx["l"] if "l" in ctx else bars["low"]), dtype=np.float64)
    c = np.asarray(ind.get("c", ctx["c"] if "c" in ctx else bars["close"]), dtype=np.float64)
    n = len(c)
    tf_min = int(ind.get("tf", ctx.get("tf", 120)))

    ind.setdefault("o", o)
    ind.setdefault("h", h)
    ind.setdefault("l", l)
    ind.setdefault("c", c)
    ind.setdefault("n", int(ctx.get("n", n)))
    ind.setdefault("tf", tf_min)

    if "o_hr" not in ind:
        if "o_hr" in ctx:
            ind["o_hr"] = np.asarray(ctx["o_hr"], dtype=np.int8)
        elif bars is not None and len(bars) == n:
            ind["o_hr"] = get_session_hours(bars, tf_min).astype(np.int8)
        else:
            ind["o_hr"] = np.zeros(n, dtype=np.int8)

    if "ibs" not in ind:
        rng = np.maximum(h - l, 1e-12)
        ind["ibs"] = (c - l) / rng if n > 0 else np.empty(0, dtype=np.float64)

    for reg_key in ("h4_not_strong_bear", "h4_not_strong_bull"):
        if reg_key not in ind:
            if reg_key in ctx:
                ind[reg_key] = np.asarray(ctx[reg_key], dtype=bool)
            else:
                ind[reg_key] = np.ones(n, dtype=bool)

    if "h4_adx14" not in ind:
        ind["h4_adx14"] = np.asarray(
            ctx.get("h4_adx14", np.full(n, 20.0, dtype=np.float64)),
            dtype=np.float64,
        )

    if "atr14" not in ind:
        ind["atr14"] = atr(h, l, c, 14) if n > 0 else np.empty(0, dtype=np.float64)


def _session_mask_ax1(o_hr: np.ndarray, sess: str) -> np.ndarray:
    """Returns bar-open-hour mask for `AX_01` Oceania/London drift-fade regimes."""
    if sess == "lon_handoff":
        return (o_hr >= 7) & (o_hr <= 11)
    if sess == "lon_ny":
        return (o_hr >= 7) & (o_hr <= 15)
    return np.ones(len(o_hr), dtype=bool)


def _session_mask_ax3(o_hr: np.ndarray, sess: str) -> np.ndarray:
    """Returns bar-open-hour mask for `AX_03` swing pivot reclaim regimes."""
    if sess == "lon_ny":
        return (o_hr >= 6) & (o_hr <= 16)
    return np.ones(len(o_hr), dtype=bool)


def _resolve_day_ordinals(ctx: Dict[str, Any], n: int) -> np.ndarray:
    """Extracts normalized UTC day ordinals causally from `ctx['bars']` or `ctx['cm']`."""
    bars = ctx.get("bars")
    if bars is not None and isinstance(bars.index, pd.DatetimeIndex):
        return bars.index.normalize().asi8
    if "cm" in ctx:
        return pd.to_datetime(ctx["cm"], unit="ms").normalize().asi8
    return np.zeros(n, dtype=np.int64)


def _build_bars_frame(ctx: Dict[str, Any], h: np.ndarray, l: np.ndarray, c: np.ndarray) -> pd.DataFrame | None:
    """Returns a bar-close DatetimeIndex DataFrame for causal pivot computation."""
    bars = ctx.get("bars")
    if bars is not None and not bars.empty and isinstance(bars.index, pd.DatetimeIndex):
        return bars
    if "cm" in ctx and len(c) > 0:
        idx = pd.to_datetime(ctx["cm"], unit="ms").as_unit("ms")
        return pd.DataFrame({"high": h, "low": l, "close": c}, index=idx)
    return None


def build_fam_antipod_grid(fam: str) -> List[Dict[str, Any]]:
    """Builds calibrated parameter grids for `AX_01` (48), `AX_02` (48), and `AX_03` (36)."""
    code = str(fam).upper()
    grid: List[Dict[str, Any]] = []

    if code == "AX_01":
        ex_modes = ("ind_exit", "be_ratchet", "tp_time", "ratchet_stale")
        brackets = ((1.6, 3.0, 20), (1.9, 3.8, 30))
        for ext_k in (0.95, 1.25, 1.55):
            for sess in ("lon_handoff", "lon_ny"):
                for ex_m in ex_modes:
                    for sl_m, tp_m, mh in brackets:
                        grid.append({
                            "ext_k": ext_k,
                            "sess": sess,
                            "exit_mode": ex_m,
                            "sl_m": sl_m,
                            "tp_m": tp_m,
                            "max_hold": mh,
                            "atr_max": 1.75,
                            "roll_flat": -1,
                        })
    elif code == "AX_02":
        exits_2 = (
            ("ind_exit", 1.6, 3.0, 24),
            ("be_ratchet", 1.7, 3.4, 28),
            ("tp_time", 1.9, 3.8, 34),
            ("chandelier_15", 1.7, 3.6, 30),
        )
        for ema_len in _AX2_EMA_LENS:
            for chan_k in (1.20, 1.45, 1.70):
                for adx_max in (30.0, 38.0):
                    for ex_m, sl_m, tp_m, mh in exits_2:
                        grid.append({
                            "ema_len": ema_len,
                            "chan_k": chan_k,
                            "adx_max": adx_max,
                            "exit_mode": ex_m,
                            "sl_m": sl_m,
                            "tp_m": tp_m,
                            "max_hold": mh,
                            "atr_max": 1.75,
                            "roll_flat": -1,
                        })
    elif code == "AX_03":
        ex_modes = ("ind_exit", "be_ratchet", "tp_time")
        brackets = ((1.6, 3.2, 26), (2.0, 4.2, 42))
        for mode in ("pdhl_reclaim", "daily_s1r1_reclaim", "weekly_s1r1_reclaim"):
            for sess in ("all_clean", "lon_ny"):
                for ex_m in ex_modes:
                    for sl_m, tp_m, mh in brackets:
                        grid.append({
                            "mode": mode,
                            "sess": sess,
                            "exit_mode": ex_m,
                            "sl_m": sl_m,
                            "tp_m": tp_m,
                            "max_hold": mh,
                            "atr_max": 1.75,
                            "roll_flat": -1,
                        })
    return grid


def precompute_fam_antipod_indicators(
    fam: str, ctx: Dict[str, Any], ind: Dict[str, Any]
) -> Dict[str, Any]:
    """Precomputes strictly causal `AX_01..AX_03` indicators onto `ind` and returns `ind`."""
    code = str(fam).upper()
    _ensure_base_ind(ctx, ind)

    o = np.asarray(ind["o"], dtype=np.float64)
    h = np.asarray(ind["h"], dtype=np.float64)
    l = np.asarray(ind["l"], dtype=np.float64)
    c = np.asarray(ind["c"], dtype=np.float64)
    n = len(c)
    if n == 0:
        return ind

    atr14 = _get_atr14(ind, h, l, c)
    atr_safe = np.maximum(atr14, 1e-12)

    if code == "AX_01":
        d_ord = _resolve_day_ordinals(ctx, n)
        new_day = np.empty(n, dtype=bool)
        new_day[0] = True
        if n > 1:
            new_day[1:] = d_ord[1:] != d_ord[:-1]
        o_src = np.asarray(ctx.get("o", o), dtype=np.float64)
        day_open = pd.Series(np.where(new_day, o_src, np.nan)).ffill().to_numpy(np.float64)
        ind["ax1_day_open"] = day_open
        ind["ax1_p_drift"] = _shift_past((c - day_open) / atr_safe, 1)
        ind["ax1_e16"] = ema(c, 16)

    elif code == "AX_02":
        for elen in _AX2_EMA_LENS:
            ind[f"ax2_ema_{elen}"] = ema(c, elen)
        rsi7 = rsi(c, 7)
        ind["ax2_rsi7"] = rsi7
        ind["ax2_prsi7"] = _shift_past(rsi7, 1)

    elif code == "AX_03":
        tf_min = int(ind.get("tf", ctx.get("tf", 120)))
        bars = _build_bars_frame(ctx, h, l, c)
        d_s1 = np.full(n, np.nan, dtype=np.float64)
        d_r1 = np.full(n, np.nan, dtype=np.float64)
        d_pp = np.full(n, np.nan, dtype=np.float64)
        d_pl = np.full(n, np.nan, dtype=np.float64)
        d_ph = np.full(n, np.nan, dtype=np.float64)
        w_s1 = np.full(n, np.nan, dtype=np.float64)
        w_r1 = np.full(n, np.nan, dtype=np.float64)
        w_pp = np.full(n, np.nan, dtype=np.float64)

        if bars is not None and not bars.empty:
            if "s_dates" not in ind:
                ind["s_dates"] = get_session_dates(bars, timeframe_min=tf_min)
            sd_arr = ind["s_dates"]
            pivs = compute_prior_day_pivots(
                bars,
                min_bars_per_day=max(4, (10 * 60) // max(tf_min, 1)),
                timeframe_min=tf_min,
            )
            wpivs = compute_prior_week_pivots(
                bars,
                min_bars_per_week=max(10, (36 * 60) // max(tf_min, 1)),
                timeframe_min=tf_min,
            )
            iso = pd.DatetimeIndex(sd_arr).isocalendar()
            yw_arr = (iso.year.to_numpy(dtype=np.int64) * 100) + iso.week.to_numpy(dtype=np.int64)
            for i in range(n):
                pv = pivs.get(sd_arr[i])
                if pv is not None:
                    d_s1[i] = pv["S1"]
                    d_r1[i] = pv["R1"]
                    d_pp[i] = pv["P"]
                    d_pl[i] = pv["prev_L"]
                    d_ph[i] = pv["prev_H"]
                wp = wpivs.get(int(yw_arr[i]))
                if wp is not None:
                    w_s1[i] = wp["WS1"]
                    w_r1[i] = wp["WR1"]
                    w_pp[i] = wp["WP"]

        ind["ax3_d_s1"] = np.asarray(ind["d_s1"], dtype=np.float64) if "d_s1" in ind else d_s1
        ind["ax3_d_r1"] = np.asarray(ind["d_r1"], dtype=np.float64) if "d_r1" in ind else d_r1
        ind["ax3_d_pp"] = np.asarray(ind["d_pp"], dtype=np.float64) if "d_pp" in ind else d_pp
        ind["ax3_d_pl"] = np.asarray(ind["d_pl"], dtype=np.float64) if "d_pl" in ind else d_pl
        ind["ax3_d_ph"] = np.asarray(ind["d_ph"], dtype=np.float64) if "d_ph" in ind else d_ph
        ind["ax3_w_s1"] = np.asarray(ind["w_s1"], dtype=np.float64) if "w_s1" in ind else w_s1
        ind["ax3_w_r1"] = np.asarray(ind["w_r1"], dtype=np.float64) if "w_r1" in ind else w_r1
        ind["ax3_w_pp"] = np.asarray(ind["w_pp"], dtype=np.float64) if "w_pp" in ind else w_pp

    return ind


def compute_fam_antipod_signals(
    fam: str,
    ind: Dict[str, Any],
    params: Dict[str, Any],
    base_ok: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Computes strictly causal `(sig_l, sig_s, el, ex_s)` for `AX_01..AX_03`."""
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

    if code == "AX_01":
        ext_k = float(params["ext_k"])
        sess_ok = _session_mask_ax1(o_hr, str(params.get("sess", "lon_ny")))
        p_drift = np.asarray(ind["ax1_p_drift"], dtype=np.float64)
        e16 = np.asarray(ind["ax1_e16"], dtype=np.float64)

        sig_l = (
            base & sess_ok & h4_nsb & np.isfinite(p_drift)
            & (p_drift <= -ext_k) & (c > o) & (ibs >= 0.52)
        )
        sig_s = (
            base & sess_ok & h4_nsu & np.isfinite(p_drift)
            & (p_drift >= ext_k) & (c < o) & (ibs <= 0.48)
        )
        el, ex_s = _mean_revert_exits(c, e16)

    elif code == "AX_02":
        elen = int(params.get("ema_len", 20))
        chan_k = float(params["chan_k"])
        adx_max = float(params["adx_max"])

        ema_n = (
            np.asarray(ind[f"ax2_ema_{elen}"], dtype=np.float64)
            if f"ax2_ema_{elen}" in ind
            else ema(c, elen)
        )
        rsi7 = np.asarray(ind["ax2_rsi7"], dtype=np.float64)
        prev_rsi7 = np.asarray(ind["ax2_prsi7"], dtype=np.float64)
        atr14 = _get_atr14(ind, h, l, c)
        h4_adx14 = np.asarray(ind["h4_adx14"], dtype=np.float64)

        adx_ok = np.isfinite(h4_adx14) & (h4_adx14 <= adx_max)
        valid_ind = (
            np.isfinite(ema_n) & np.isfinite(atr14)
            & np.isfinite(rsi7) & np.isfinite(prev_rsi7)
        )
        sig_l = (
            base & adx_ok & valid_ind
            & (l <= ema_n - chan_k * atr14)
            & (prev_rsi7 <= 32.0) & (rsi7 > prev_rsi7) & (c > o)
        )
        sig_s = (
            base & adx_ok & valid_ind
            & (h >= ema_n + chan_k * atr14)
            & (prev_rsi7 >= 68.0) & (rsi7 < prev_rsi7) & (c < o)
        )
        el, ex_s = _mean_revert_exits(c, ema_n)

    elif code == "AX_03":
        mode = str(params.get("mode", "pdhl_reclaim"))
        sess_ok = _session_mask_ax3(o_hr, str(params.get("sess", "all_clean")))

        if mode == "daily_s1r1_reclaim":
            d_s1 = np.asarray(ind["ax3_d_s1"], dtype=np.float64)
            d_r1 = np.asarray(ind["ax3_d_r1"], dtype=np.float64)
            d_pp = np.asarray(ind["ax3_d_pp"], dtype=np.float64)
            sig_l = base & sess_ok & h4_nsb & np.isfinite(d_s1) & (l <= d_s1) & (c > d_s1) & (ibs >= 0.50)
            sig_s = base & sess_ok & h4_nsu & np.isfinite(d_r1) & (h >= d_r1) & (c < d_r1) & (ibs <= 0.50)
            el, ex_s = _mean_revert_exits(c, d_pp)
        elif mode == "weekly_s1r1_reclaim":
            w_s1 = np.asarray(ind["ax3_w_s1"], dtype=np.float64)
            w_r1 = np.asarray(ind["ax3_w_r1"], dtype=np.float64)
            w_pp = np.asarray(ind["ax3_w_pp"], dtype=np.float64)
            sig_l = base & sess_ok & h4_nsb & np.isfinite(w_s1) & (l <= w_s1) & (c > w_s1) & (ibs >= 0.50)
            sig_s = base & sess_ok & h4_nsu & np.isfinite(w_r1) & (h >= w_r1) & (c < w_r1) & (ibs <= 0.50)
            el, ex_s = _mean_revert_exits(c, w_pp)
        else:
            d_pl = np.asarray(ind["ax3_d_pl"], dtype=np.float64)
            d_ph = np.asarray(ind["ax3_d_ph"], dtype=np.float64)
            d_pp = np.asarray(ind["ax3_d_pp"], dtype=np.float64)
            sig_l = base & sess_ok & h4_nsb & np.isfinite(d_pl) & (l < d_pl) & (c > d_pl) & (ibs >= 0.50)
            sig_s = base & sess_ok & h4_nsu & np.isfinite(d_ph) & (h > d_ph) & (c < d_ph) & (ibs <= 0.50)
            el, ex_s = _mean_revert_exits(c, d_pp)

    both = sig_l & sig_s
    if np.any(both):
        sig_l = sig_l & ~both
        sig_s = sig_s & ~both
    return sig_l.astype(bool, copy=False), sig_s.astype(bool, copy=False), el, ex_s
