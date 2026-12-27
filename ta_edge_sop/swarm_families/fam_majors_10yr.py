#!/usr/bin/env python3
"""
Majors Swarm Strategy Families (`ta_edge_sop/swarm_families/fam_majors_10yr.py`)
================================================================================
Strictly causal M60-M240 intraday/swing TA & price-action families engineered for
GBPUSD, AUDUSD, and EURGBP:
  - MX_01 (`LONDON_ASIA_BOX_SWEEP_REVERSAL`): 00:00-06:59 UTC causal Asia box
    high/low sweep and reclaim during 07:00-12:00 UTC with reversal candle & IBS.
  - MX_02 (`VOL_SQUEEZE_H4_PULLBACK_CONT`): H1 volatility squeeze (`atr_rel`) +
    pullback to fast EMA (`ema8`/`ema13`) inside `h4_bull`/`h4_bear` with breakout close.
  - MX_03 (`EURO_SESSION_CHANNEL_SNAPBACK`): ATR/std band touch during 06:00-16:00 UTC
    when `er20 <= er_max` with short RSI-5 hook back toward SMA midline.
"""
from __future__ import annotations

from typing import Any, Dict, List, Tuple
import numpy as np

from tick_engine.core.causal_bars import get_session_dates, get_session_hours
from ta_edge_sop.ta_core import atr, ema, er, rolling_min, rolling_std, rsi, sma

FAM_MAJORS_NAMES: Dict[str, str] = {
    "MX_01": "LONDON_ASIA_BOX_SWEEP_REVERSAL",
    "MX_02": "VOL_SQUEEZE_H4_PULLBACK_CONT",
    "MX_03": "EURO_SESSION_CHANNEL_SNAPBACK",
}


def _shift_past(x: np.ndarray, k: int = 1) -> np.ndarray:
    """Strictly causal lag shift (`out[i] = x[i - k]`, `NaN` for `i < k`)."""
    out = np.full(len(x), np.nan, dtype=np.float64)
    if len(x) > k:
        out[k:] = x[:-k]
    return out


def _shift_past_bool(x: np.ndarray, k: int = 1) -> np.ndarray:
    """Strictly causal boolean lag shift (`False` for `i < k`)."""
    out = np.zeros(len(x), dtype=bool)
    if len(x) > k:
        out[k:] = x[:-k]
    return out


def _causal_asia_box(
    h: np.ndarray,
    l: np.ndarray,
    s_dates: np.ndarray,
    o_hr: np.ndarray,
    min_bars: int = 1,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Stateful bar-by-bar 00:00-06:59 UTC session box resetting at session-date
    boundaries. Only completed `0 <= o_hr < 7` bars contribute, and the box is
    exposed strictly on bars with `o_hr >= 7`.
    """
    n = len(h)
    asia_h = np.full(n, np.nan, dtype=np.float64)
    asia_l = np.full(n, np.nan, dtype=np.float64)
    asia_ok = np.zeros(n, dtype=bool)
    cur_d = None
    cur_h = -1e18
    cur_l = 1e18
    cnt = 0
    for i in range(n):
        d = s_dates[i]
        if d != cur_d:
            cur_d = d
            cur_h = -1e18
            cur_l = 1e18
            cnt = 0
        hr = int(o_hr[i])
        if 0 <= hr < 7:
            hi = h[i]
            li = l[i]
            if np.isfinite(hi) and hi > cur_h:
                cur_h = float(hi)
            if np.isfinite(li) and li < cur_l:
                cur_l = float(li)
            cnt += 1
        elif hr >= 7 and cnt >= min_bars and cur_h > cur_l:
            asia_h[i] = cur_h
            asia_l[i] = cur_l
            asia_ok[i] = True
    return asia_h, asia_l, asia_ok


def _ensure_base_ind(ctx: Dict[str, Any], ind: Dict[str, Any]) -> None:
    """Populates missing base fields onto `ind` from `ctx` without clobbering."""
    bars = ctx.get("bars")
    if "o" not in ind:
        ind["o"] = np.asarray(ctx["o"] if "o" in ctx else bars["open"], dtype=np.float64)
    if "h" not in ind:
        ind["h"] = np.asarray(ctx["h"] if "h" in ctx else bars["high"], dtype=np.float64)
    if "l" not in ind:
        ind["l"] = np.asarray(ctx["l"] if "l" in ctx else bars["low"], dtype=np.float64)
    if "c" not in ind:
        ind["c"] = np.asarray(ctx["c"] if "c" in ctx else bars["close"], dtype=np.float64)

    o, h, l, c = ind["o"], ind["h"], ind["l"], ind["c"]
    n = len(c)
    tf_min = int(ind.get("tf", ctx.get("tf", 60)))
    ind.setdefault("n", int(ctx.get("n", n)))
    ind.setdefault("tf", tf_min)
    ind.setdefault("ps", float(ctx.get("ps", 0.0001)))

    if "o_hr" not in ind:
        if "o_hr" in ctx:
            ind["o_hr"] = np.asarray(ctx["o_hr"], dtype=np.int16)
        elif bars is not None:
            ind["o_hr"] = get_session_hours(bars, tf_min).astype(np.int16)
        else:
            ind["o_hr"] = np.zeros(n, dtype=np.int16)

    if "atr14" not in ind:
        ind["atr14"] = atr(h, l, c, 14) if n > 0 else np.empty(0, dtype=np.float64)
    if "rng" not in ind:
        ind["rng"] = np.maximum(h - l, 1e-12)
    if "ibs" not in ind:
        ind["ibs"] = (c - l) / ind["rng"]
    if "body_ratio" not in ind:
        ind["body_ratio"] = np.abs(c - o) / ind["rng"]
    if "prev_h" not in ind:
        ind["prev_h"] = _shift_past(h, 1)
    if "prev_l" not in ind:
        ind["prev_l"] = _shift_past(l, 1)
    if "prev_c" not in ind:
        ind["prev_c"] = _shift_past(c, 1)

    if "atr_rel" not in ind:
        ind["atr_rel"] = np.asarray(ctx.get("atr_rel", np.ones(n, dtype=np.float64)), dtype=np.float64)
    if "er20" not in ind:
        if "er20" in ctx:
            ind["er20"] = np.asarray(ctx["er20"], dtype=np.float64)
        else:
            ind["er20"] = er(c, 20) if n > 0 else np.empty(0, dtype=np.float64)
    if "h4_adx14" not in ind:
        ind["h4_adx14"] = np.asarray(ctx.get("h4_adx14", np.full(n, 20.0, dtype=np.float64)), dtype=np.float64)

    for reg_key, default_val in (
        ("h4_bull", True),
        ("h4_bear", True),
        ("h4_not_strong_bear", True),
        ("h4_not_strong_bull", True),
    ):
        if reg_key not in ind:
            if reg_key in ctx:
                ind[reg_key] = np.asarray(ctx[reg_key], dtype=bool)
            else:
                ind[reg_key] = np.full(n, default_val, dtype=bool)


def _precompute_mx01(ctx: Dict[str, Any], ind: Dict[str, Any]) -> None:
    """Precomputes causal 00:00-06:59 UTC Asian box arrays for `MX_01`."""
    n = int(ind["n"])
    tf_min = int(ind["tf"])
    if "s_dates" not in ind:
        bars = ctx.get("bars")
        if bars is not None:
            ind["s_dates"] = get_session_dates(bars, timeframe_min=tf_min)
        else:
            ind["s_dates"] = np.arange(n, dtype=np.int64)

    s_dates = ind["s_dates"]
    min_bars = max(1, 120 // max(tf_min, 15))
    ah, al, aok = _causal_asia_box(ind["h"], ind["l"], s_dates, ind["o_hr"], min_bars=min_bars)
    prev_same_day = np.zeros(n, dtype=bool)
    if n > 1:
        prev_same_day[1:] = s_dates[1:] == s_dates[:-1]

    ind["mx1_asia_h"] = ah
    ind["mx1_asia_l"] = al
    ind["mx1_asia_ok"] = aok
    ind["mx1_prev_asia_ok"] = _shift_past_bool(aok, 1)
    ind["mx1_prev_same_day"] = prev_same_day


def _precompute_mx02(ctx: Dict[str, Any], ind: Dict[str, Any]) -> None:
    """Precomputes causal EMA pullback & H1 squeeze state for `MX_02`."""
    n = int(ind["n"])
    c = ind["c"]
    if n == 0:
        empty = np.empty(0, dtype=np.float64)
        for key in ("mx2_ema8", "mx2_ema13", "mx2_ema34", "mx2_pema8", "mx2_pema13", "mx2_patr14", "mx2_psqz_min6"):
            ind[key] = empty
        return

    ema8 = ema(c, 8)
    ema13 = ema(c, 13)
    ind["mx2_ema8"] = ema8
    ind["mx2_ema13"] = ema13
    ind["mx2_ema34"] = ema(c, 34)
    ind["mx2_pema8"] = _shift_past(ema8, 1)
    ind["mx2_pema13"] = _shift_past(ema13, 1)
    ind["mx2_patr14"] = _shift_past(ind["atr14"], 1)
    ind["mx2_psqz_min6"] = _shift_past(rolling_min(ind["atr_rel"], 6), 1)


def _precompute_mx03(ctx: Dict[str, Any], ind: Dict[str, Any]) -> None:
    """Precomputes causal SMA midline, std deviation, and RSI-5 for `MX_03`."""
    n = int(ind["n"])
    c = ind["c"]
    if n == 0:
        empty = np.empty(0, dtype=np.float64)
        for key in ("mx3_sm_20", "mx3_sd_20", "mx3_psm_20", "mx3_psd_20", "mx3_patr14", "mx3_rsi5", "mx3_prsi5"):
            ind[key] = empty
        return

    sm20 = sma(c, 20)
    sd20 = np.maximum(rolling_std(c, 20), 1e-12)
    r5 = rsi(c, 5)
    ind["mx3_sm_20"] = sm20
    ind["mx3_sd_20"] = sd20
    ind["mx3_psm_20"] = _shift_past(sm20, 1)
    ind["mx3_psd_20"] = _shift_past(sd20, 1)
    ind["mx3_patr14"] = _shift_past(ind["atr14"], 1)
    ind["mx3_rsi5"] = r5
    ind["mx3_prsi5"] = _shift_past(r5, 1)


_PRECOMPUTE_MAP = {
    "MX_01": _precompute_mx01,
    "MX_02": _precompute_mx02,
    "MX_03": _precompute_mx03,
}


def precompute_fam_majors_indicators(
    fam: str, ctx: Dict[str, Any], ind: Dict[str, Any]
) -> Dict[str, Any]:
    """Adds strictly causal indicator arrays for `MX_01..MX_03` onto `ind` safely."""
    fam_code = str(fam).upper()
    _ensure_base_ind(ctx, ind)
    fn = _PRECOMPUTE_MAP.get(fam_code)
    if fn is not None:
        fn(ctx, ind)
    return ind


def build_fam_majors_grid(fam: str) -> List[Dict[str, Any]]:
    """Returns calibrated 48-config discovery parameter grid for `MX_01..MX_03`."""
    fam_code = str(fam).upper()
    grid: List[Dict[str, Any]] = []

    if fam_code == "MX_01":
        exits = (("be_ratchet", 1.2, 2.5, 14), ("fast_cut_ratchet", 1.15, 2.3, 12), ("ind_exit", 1.3, 2.8, 18))
        for mode in ("wick_reclaim", "two_bar_reclaim"):
            for min_box, max_box in ((0.40, 2.4), (0.65, 2.8)):
                for er_max in (0.44, 1.0):
                    for ibs_th in (0.52, 0.58):
                        for ex_m, sl_m, tp_m, mh in exits:
                            grid.append({
                                "mode": mode,
                                "min_box": min_box,
                                "max_box": max_box,
                                "er_max": er_max,
                                "ibs_th": ibs_th,
                                "win_end": 12,
                                "sess": "london",
                                "exit_mode": ex_m,
                                "sl_m": sl_m,
                                "tp_m": tp_m,
                                "max_hold": mh,
                                "atr_max": 1.65,
                            })
    elif fam_code == "MX_02":
        exits = (("be_ratchet", 1.2, 2.8, 18), ("chandelier_15", 1.3, 3.4, 24), ("fast_cut_ratchet", 1.15, 2.5, 16))
        for ema_len in (8, 13):
            for sqz_th in (0.94, 1.06):
                for h4_mode in ("h4_align", "h4_guard"):
                    for mode in ("prev_hl_break", "strong_close"):
                        for ex_m, sl_m, tp_m, mh in exits:
                            grid.append({
                                "ema_len": ema_len,
                                "sqz_th": sqz_th,
                                "h4_mode": h4_mode,
                                "mode": mode,
                                "er_min": 0.12,
                                "sess": "london_ny",
                                "exit_mode": ex_m,
                                "sl_m": sl_m,
                                "tp_m": tp_m,
                                "max_hold": mh,
                                "atr_max": 1.65,
                            })
    elif fam_code == "MX_03":
        exits = (("ind_exit", 1.2, 2.4, 16), ("tp_stale", 1.3, 2.8, 20), ("fast_cut_ratchet", 1.15, 2.4, 14))
        for mode in ("atr_band", "std_band"):
            for band_k in (1.35, 1.75):
                for er_max in (0.30, 0.42):
                    for guard in ("h4_guard", "adx30"):
                        for ex_m, sl_m, tp_m, mh in exits:
                            grid.append({
                                "mode": mode,
                                "band_k": band_k,
                                "er_max": er_max,
                                "guard": guard,
                                "chan_len": 20,
                                "rsi_th": 34.0,
                                "sess": "euro_06_16",
                                "exit_mode": ex_m,
                                "sl_m": sl_m,
                                "tp_m": tp_m,
                                "max_hold": mh,
                                "atr_max": 1.65,
                            })
    return grid


def _signals_mx01(
    ind: Dict[str, Any], params: Dict[str, Any], base_ok: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    o, h, l, c = ind["o"], ind["h"], ind["l"], ind["c"]
    atr14 = ind["atr14"]
    o_hr = ind["o_hr"]
    ibs = ind["ibs"]
    ah, al, aok = ind["mx1_asia_h"], ind["mx1_asia_l"], ind["mx1_asia_ok"]

    tf_scale = float(np.sqrt(60.0 / float(max(int(ind["tf"]), 15))))
    box_rng = ah - al
    min_b = float(params.get("min_box", 0.40)) * tf_scale * atr14
    max_b = float(params.get("max_box", 2.60)) * tf_scale * atr14
    rng_ok = aok & np.isfinite(atr14) & (box_rng >= min_b) & (box_rng <= max_b)

    er_max = float(params.get("er_max", 1.0))
    er_ok = np.ones(len(c), dtype=bool) if er_max >= 0.99 else (np.isfinite(ind["er20"]) & (ind["er20"] <= er_max))

    win_end = int(params.get("win_end", 12))
    sess_ok = (o_hr >= 7) & (o_hr <= win_end)
    ibs_th = float(params.get("ibs_th", 0.55))
    mode = str(params.get("mode", "wick_reclaim"))

    sweep_l = (l < al) & (c > al)
    sweep_s = (h > ah) & (c < ah)
    if mode == "two_bar_reclaim":
        prev_lon = ind["mx1_prev_same_day"] & ind["mx1_prev_asia_ok"]
        pl, ph, pc = ind["prev_l"], ind["prev_h"], ind["prev_c"]
        sweep_l = sweep_l | (prev_lon & np.isfinite(pl) & np.isfinite(pc) & (pl < al) & (pc <= al) & (c > al))
        sweep_s = sweep_s | (prev_lon & np.isfinite(ph) & np.isfinite(pc) & (ph > ah) & (pc >= ah) & (c < ah))

    sig_l = base_ok & rng_ok & er_ok & sess_ok & ind["h4_not_strong_bear"] & sweep_l & (c > o) & (ibs >= ibs_th)
    sig_s = base_ok & rng_ok & er_ok & sess_ok & ind["h4_not_strong_bull"] & sweep_s & (c < o) & (ibs <= (1.0 - ibs_th))

    # Exit near opposite 75% edge of Asian box so ind_exit captures the swing without premature mid-box scratches
    el = (aok & np.isfinite(ah) & np.isfinite(al) & (c >= (al + 0.75 * box_rng))).astype(np.uint8)
    ex_s = (aok & np.isfinite(ah) & np.isfinite(al) & (c <= (ah - 0.75 * box_rng))).astype(np.uint8)
    return sig_l, sig_s, el, ex_s


def _signals_mx02(
    ind: Dict[str, Any], params: Dict[str, Any], base_ok: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    o, h, l, c = ind["o"], ind["h"], ind["l"], ind["c"]
    atr14, patr14 = ind["atr14"], ind["mx2_patr14"]
    o_hr, ibs, body_ratio = ind["o_hr"], ind["ibs"], ind["body_ratio"]
    ph, pl = ind["prev_h"], ind["prev_l"]

    ema_len = int(params.get("ema_len", 8))
    ef = ind["mx2_ema13"] if ema_len == 13 else ind["mx2_ema8"]
    pef = ind["mx2_pema13"] if ema_len == 13 else ind["mx2_pema8"]
    e34 = ind["mx2_ema34"]

    sqz_th = float(params.get("sqz_th", 0.98))
    psqz_min6 = ind["mx2_psqz_min6"]
    sqz_ok = np.isfinite(psqz_min6) & (psqz_min6 <= sqz_th) & (ind["atr_rel"] <= min(1.35, sqz_th + 0.25))
    er_min = float(params.get("er_min", 0.12))
    er_ok = np.isfinite(ind["er20"]) & (ind["er20"] >= er_min)

    sess = str(params.get("sess", "london_ny"))
    sess_ok = ((o_hr >= 6) & (o_hr <= 17)) if sess == "london_ny" else np.ones(len(c), dtype=bool)

    pb_tol = 0.30
    pb_l = np.isfinite(ef) & np.isfinite(atr14) & (
        (l <= ef + pb_tol * atr14)
        | (np.isfinite(pl) & np.isfinite(pef) & np.isfinite(patr14) & (pl <= pef + pb_tol * patr14))
    )
    pb_s = np.isfinite(ef) & np.isfinite(atr14) & (
        (h >= ef - pb_tol * atr14)
        | (np.isfinite(ph) & np.isfinite(pef) & np.isfinite(patr14) & (ph >= pef - pb_tol * patr14))
    )

    mode = str(params.get("mode", "prev_hl_break"))
    if mode == "prev_hl_break":
        conf_l = np.isfinite(ph) & (c > ph) & (c > o) & (ibs >= 0.54)
        conf_s = np.isfinite(pl) & (c < pl) & (c < o) & (ibs <= 0.46)
    else:
        conf_l = ((np.isfinite(ph) & (c > ph)) | ((c > o) & (ibs >= 0.62) & (body_ratio >= 0.42)))
        conf_s = ((np.isfinite(pl) & (c < pl)) | ((c < o) & (ibs <= 0.38) & (body_ratio >= 0.42)))

    struct_l = np.isfinite(e34) & (c > ef) & (c > e34)
    struct_s = np.isfinite(e34) & (c < ef) & (c < e34)

    if str(params.get("h4_mode", "h4_align")) == "h4_guard":
        htf_l = ind["h4_not_strong_bear"]
        htf_s = ind["h4_not_strong_bull"]
    else:
        htf_l = ind["h4_bull"]
        htf_s = ind["h4_bear"]

    sig_l = base_ok & sess_ok & sqz_ok & er_ok & htf_l & struct_l & pb_l & conf_l
    sig_s = base_ok & sess_ok & sqz_ok & er_ok & htf_s & struct_s & pb_s & conf_s

    el = (np.isfinite(e34) & (c < e34)).astype(np.uint8)
    ex_s = (np.isfinite(e34) & (c > e34)).astype(np.uint8)
    return sig_l, sig_s, el, ex_s


def _signals_mx03(
    ind: Dict[str, Any], params: Dict[str, Any], base_ok: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    o, h, l, c = ind["o"], ind["h"], ind["l"], ind["c"]
    ph, pl = ind["prev_h"], ind["prev_l"]
    o_hr, ibs = ind["o_hr"], ind["ibs"]

    sm, psm = ind["mx3_sm_20"], ind["mx3_psm_20"]
    r5, pr5 = ind["mx3_rsi5"], ind["mx3_prsi5"]
    mode = str(params.get("mode", "atr_band"))
    band_k = float(params.get("band_k", 1.50))

    if mode == "std_band":
        w_cur = ind["mx3_sd_20"]
        w_prev = ind["mx3_psd_20"]
    else:
        w_cur = ind["atr14"]
        w_prev = ind["mx3_patr14"]

    upper = sm + band_k * w_cur
    lower = sm - band_k * w_cur
    p_upper = psm + band_k * w_prev
    p_lower = psm - band_k * w_prev

    sess_ok = (o_hr >= 6) & (o_hr <= 16)
    er_ok = np.isfinite(ind["er20"]) & (ind["er20"] <= float(params.get("er_max", 0.40)))
    r_th = float(params.get("rsi_th", 34.0))

    touch_l = (np.isfinite(lower) & (l <= lower)) | (np.isfinite(p_lower) & np.isfinite(pl) & (pl <= p_lower))
    touch_s = (np.isfinite(upper) & (h >= upper)) | (np.isfinite(p_upper) & np.isfinite(ph) & (ph >= p_upper))

    hook_l = np.isfinite(pr5) & np.isfinite(r5) & (pr5 <= r_th) & (r5 > pr5)
    hook_s = np.isfinite(pr5) & np.isfinite(r5) & (pr5 >= (100.0 - r_th)) & (r5 < pr5)

    sig_l = base_ok & sess_ok & er_ok & touch_l & hook_l & np.isfinite(sm) & (c < sm) & (c > o) & (ibs >= 0.50)
    sig_s = base_ok & sess_ok & er_ok & touch_s & hook_s & np.isfinite(sm) & (c > sm) & (c < o) & (ibs <= 0.50)

    guard = str(params.get("guard", "h4_guard"))
    if guard == "h4_guard":
        sig_l = sig_l & ind["h4_not_strong_bear"]
        sig_s = sig_s & ind["h4_not_strong_bull"]
    elif guard == "adx30":
        adx_ok = np.isfinite(ind["h4_adx14"]) & (ind["h4_adx14"] <= 30.0)
        sig_l = sig_l & adx_ok & ind["h4_not_strong_bear"]
        sig_s = sig_s & adx_ok & ind["h4_not_strong_bull"]

    el = (np.isfinite(sm) & (c >= sm)).astype(np.uint8)
    ex_s = (np.isfinite(sm) & (c <= sm)).astype(np.uint8)
    return sig_l, sig_s, el, ex_s


_SIGNAL_MAP = {
    "MX_01": _signals_mx01,
    "MX_02": _signals_mx02,
    "MX_03": _signals_mx03,
}


def compute_fam_majors_signals(
    fam: str,
    ind: Dict[str, Any],
    params: Dict[str, Any],
    base_ok: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Computes `(sig_l, sig_s, el, ex_s)` for `MX_01..MX_03` without sub-spread clipping."""
    fam_code = str(fam).upper()
    n = int(ind.get("n", len(ind["c"])))
    base_mask = np.asarray(base_ok, dtype=bool)
    fn = _SIGNAL_MAP.get(fam_code)
    if fn is None or n == 0:
        return (
            np.zeros(n, dtype=bool),
            np.zeros(n, dtype=bool),
            np.zeros(n, dtype=np.uint8),
            np.zeros(n, dtype=np.uint8),
        )

    sig_l, sig_s, el, ex_s = fn(ind, params, base_mask)
    both = sig_l & sig_s
    if np.any(both):
        sig_l = sig_l & ~both
        sig_s = sig_s & ~both
    return sig_l.astype(bool, copy=False), sig_s.astype(bool, copy=False), el, ex_s
