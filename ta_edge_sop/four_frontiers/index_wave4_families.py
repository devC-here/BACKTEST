#!/usr/bin/env python3
"""
Wave 4 Equity Index Regime / Structure / MOC Specialist Families
(`ta_edge_sop/four_frontiers/index_wave4_families.py`)
=================================================================
Strictly-causal plugin exporting 5 Equity Index specialist families (`IX_16..IX_20`)
with zero lookahead across all indicators, session windows, and entry/exit signals:

  - `IX_16`: Dual-Vol Regime Switch (`atr_rel < 0.85` breakout continuation vs
             `atr_rel > 1.35` defensive breakdown short or oversold flush reversion)
  - `IX_17`: Confirmed Causal Swing Fractal Reclaim (pivot confirmed ONLY after
             `left + right` bars strictly in the past via `shift_past`)
  - `IX_18`: Prior-Week Range Position Magnet & Midpoint Reversion (strictly
             completed prior UTC week High/Low/Mid latched at week rollover +
             causal Wilder RSI(3..5) turn toward weekly midpoint/open)
  - `IX_19`: Cash-Close Power-Hour / Pre-Close Imbalance Drift (final 2 UTC hours
             before exchange cash close: SPXUSD {18,19}->20, UKXGBP/FRXEUR {14,15}->16,
             HKXHKD {6,7}->8)
  - `IX_20`: Multi-Timeframe D1+H4 EMA-Ribbon Pullback Continuation (LTF EMA20/EMA50
             pullback touch aligned with D1+H4 trend, asymmetric `dir_mode`,
             `loss_cd in (0, 3, 5)`, `adv_cut in (0.0, 0.75)`)

Note: Avoids top-level imports of `index_specialist_miner` so `index_specialist_miner`
can import this plugin cleanly without circular-import hazards.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

try:
    from numba import njit
except ImportError:
    def njit(*args, **kwargs):
        if len(args) == 1 and callable(args[0]) and not kwargs:
            return args[0]
        return lambda fn: fn

from ta_edge_sop.four_frontiers.plan3_multiasset_miner import (
    precompute_multiasset_indicators,
)
from ta_edge_sop.lib import cartesian_grid, shift_past
from ta_edge_sop.ta_core import (
    adx,
    donchian_prev,
    ema,
    rolling_max,
    rolling_min,
)


# ==============================================================================
# 1. Required Plugin Exports & Constants
# ==============================================================================
WAVE4_SPECIALIST_FAMILIES: Tuple[str, ...] = (
    "IX_16",
    "IX_17",
    "IX_18",
    "IX_19",
    "IX_20",
)

WAVE4_FAMILY_NAMES: Dict[str, str] = {
    "IX_16": "DUAL_VOL_REGIME_SWITCH",
    "IX_17": "CAUSAL_SWING_FRACTAL_RECLAIM",
    "IX_18": "PRIOR_WEEK_RANGE_MAGNET_REVERSION",
    "IX_19": "CASH_CLOSE_POWER_HOUR_IMBALANCE_DRIFT",
    "IX_20": "MTF_D1_H4_EMA_RIBBON_PULLBACK_CONT",
}

IX19_POWER_HOUR_SPECS: Dict[str, Dict[str, Any]] = {
    "SPXUSD": {"power_hours": (18, 19), "close_hr": 20},
    "DJI30": {"power_hours": (18, 19), "close_hr": 20},
    "UKXGBP": {"power_hours": (14, 15), "close_hr": 16},
    "FRXEUR": {"power_hours": (14, 15), "close_hr": 16},
    "HKXHKD": {"power_hours": (6, 7), "close_hr": 8},
    "GER40": {"power_hours": (14, 15), "close_hr": 16},
    "STX50": {"power_hours": (14, 15), "close_hr": 16},
    "JP225": {"power_hours": (5, 6), "close_hr": 7},
}

_IX16_DON_PERIODS: Tuple[int, ...] = (12, 20)
_IX17_FRACTAL_ORDERS: Tuple[Tuple[int, int], ...] = ((2, 2), (3, 2), (3, 3), (4, 3))
_IX18_RSI_PERIODS: Tuple[int, ...] = (3, 4, 5)
_WAVE4_RISK_PROFILES: Tuple[Tuple[int, float], ...] = ((0, 0.0), (4, 0.75))


def _get_ism():
    """Lazy import to prevent circular import with `index_specialist_miner`."""
    import ta_edge_sop.four_frontiers.index_specialist_miner as ism
    return ism


def _validate_wave4_family(family: str) -> str:
    fam = str(family).strip().upper()
    if fam not in WAVE4_SPECIALIST_FAMILIES:
        raise ValueError(
            f"Unsupported Wave 4 family {family!r}; expected {WAVE4_SPECIALIST_FAMILIES}"
        )
    return fam


# ==============================================================================
# 2. Strictly Causal Wave 4 Primitives (Fractals & Prior-UTC-Week Latching)
# ==============================================================================
def compute_causal_swing_fractals(
    h: np.ndarray,
    l: np.ndarray,
    left: int,
    right: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Strictly causal swing fractal confirmation using `shift_past`.

    A bar `p = i - right` becomes a confirmed swing high at bar `i` ONLY after
    `left` bars strictly before `p` and `right` completed bars strictly after `p`
    have closed (`i == p + right`). The latched level is then shifted by `1` bar
    (`shift_past(..., 1)`) so bar `i` only trades against previously confirmed levels.
    """
    h_arr = np.asarray(h, dtype=np.float64)
    l_arr = np.asarray(l, dtype=np.float64)
    n = len(h_arr)
    lf = int(left)
    rt = int(right)
    if n == 0 or lf < 1 or rt < 1:
        nan_arr = np.full(n, np.nan, dtype=np.float64)
        false_arr = np.zeros(n, dtype=bool)
        return nan_arr, nan_arr.copy(), false_arr, false_arr.copy()

    cand_h = shift_past(h_arr, rt)
    cand_l = shift_past(l_arr, rt)

    left_max_h = shift_past(rolling_max(h_arr, lf), rt + 1)
    right_max_h = rolling_max(h_arr, rt)

    left_min_l = shift_past(rolling_min(l_arr, lf), rt + 1)
    right_min_l = rolling_min(l_arr, rt)

    is_piv_h = (
        np.isfinite(cand_h)
        & np.isfinite(left_max_h)
        & np.isfinite(right_max_h)
        & (cand_h > left_max_h)
        & (cand_h >= right_max_h)
    )
    is_piv_l = (
        np.isfinite(cand_l)
        & np.isfinite(left_min_l)
        & np.isfinite(right_min_l)
        & (cand_l < left_min_l)
        & (cand_l <= right_min_l)
    )

    raw_ph = np.where(is_piv_h, cand_h, np.nan)
    raw_pl = np.where(is_piv_l, cand_l, np.nan)
    ff_h = pd.Series(raw_ph, dtype=np.float64).ffill().to_numpy(np.float64)
    ff_l = pd.Series(raw_pl, dtype=np.float64).ffill().to_numpy(np.float64)

    last_sw_h = shift_past(ff_h, 1)
    last_sw_l = shift_past(ff_l, 1)
    return last_sw_h, last_sw_l, is_piv_h, is_piv_l


def _resolve_utc_week_ids(
    cm: Optional[np.ndarray],
    c_dow: np.ndarray,
    tf_min: int,
    n: int,
) -> np.ndarray:
    """
    Computes strictly causal monotonic UTC week IDs (`0..W`) per bar, merging
    Sunday evening futures open bars (`open_dow == 6`) into Monday's trading week.
    """
    if n == 0:
        return np.empty(0, dtype=np.int64)
    if cm is not None and len(cm) == n:
        tf_ms = int(max(1, tf_min)) * 60_000
        open_ms = np.asarray(cm, dtype=np.int64) - tf_ms
        day_num = open_ms // 86_400_000
        # 1970-01-01 was Thursday (dow=3); 1970-01-05 (day_num=4) was Monday (dow=0).
        open_dow = (day_num + 3) % 7
        eff_day = np.where(open_dow == 6, day_num + 1, day_num)
        return ((eff_day - 4) // 7).astype(np.int64)

    dow = np.asarray(c_dow, dtype=np.int8)
    wk_ids = np.zeros(n, dtype=np.int64)
    cur = 0
    for i in range(1, n):
        if dow[i] < dow[i - 1]:
            cur += 1
        wk_ids[i] = cur
    return wk_ids


@njit(cache=True)
def _causal_prior_week_levels_kernel(
    o: np.ndarray,
    h: np.ndarray,
    l: np.ndarray,
    c: np.ndarray,
    week_ids: np.ndarray,
    min_wk_bars: int,
) -> Tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray
]:
    """
    Streams OHLC bar-by-bar and latches strictly completed prior UTC week
    `(prev_wk_h, prev_wk_l, prev_wk_c, prev_wk_mid, prev_wk_valid, cur_wk_open, cur_wk_cnt)`
    only when `week_ids[i]` advances onto a new week. Prefix-invariant by construction.
    """
    n = len(c)
    prev_wk_h = np.full(n, np.nan, dtype=np.float64)
    prev_wk_l = np.full(n, np.nan, dtype=np.float64)
    prev_wk_c = np.full(n, np.nan, dtype=np.float64)
    prev_wk_mid = np.full(n, np.nan, dtype=np.float64)
    prev_wk_valid = np.zeros(n, dtype=np.bool_)
    cur_wk_open = np.full(n, np.nan, dtype=np.float64)
    cur_wk_cnt_arr = np.zeros(n, dtype=np.int32)

    if n == 0:
        return (
            prev_wk_h,
            prev_wk_l,
            prev_wk_c,
            prev_wk_mid,
            prev_wk_valid,
            cur_wk_open,
            cur_wk_cnt_arr,
        )

    has_prev = False
    p_wh = np.nan
    p_wl = np.nan
    p_wc = np.nan
    p_wmid = np.nan

    cur_wk = week_ids[0]
    cur_wo = o[0]
    cur_wh = h[0]
    cur_wl = l[0]
    cur_wc = c[0]
    cur_cnt = 1

    cur_wk_open[0] = cur_wo
    cur_wk_cnt_arr[0] = cur_cnt

    for i in range(1, n):
        wk = week_ids[i]
        if wk != cur_wk:
            if cur_cnt >= min_wk_bars and np.isfinite(cur_wh) and np.isfinite(cur_wl):
                p_wh = cur_wh
                p_wl = cur_wl
                p_wc = cur_wc
                p_wmid = 0.5 * (cur_wh + cur_wl)
                has_prev = True
            cur_wk = wk
            cur_wo = o[i]
            cur_wh = h[i]
            cur_wl = l[i]
            cur_wc = c[i]
            cur_cnt = 1
        else:
            if h[i] > cur_wh:
                cur_wh = h[i]
            if l[i] < cur_wl:
                cur_wl = l[i]
            cur_wc = c[i]
            cur_cnt += 1

        cur_wk_open[i] = cur_wo
        cur_wk_cnt_arr[i] = cur_cnt
        if has_prev:
            prev_wk_h[i] = p_wh
            prev_wk_l[i] = p_wl
            prev_wk_c[i] = p_wc
            prev_wk_mid[i] = p_wmid
            prev_wk_valid[i] = True

    return (
        prev_wk_h,
        prev_wk_l,
        prev_wk_c,
        prev_wk_mid,
        prev_wk_valid,
        cur_wk_open,
        cur_wk_cnt_arr,
    )


def compute_causal_prior_week_levels(
    o: np.ndarray,
    h: np.ndarray,
    l: np.ndarray,
    c: np.ndarray,
    cm: Optional[np.ndarray],
    c_dow: np.ndarray,
    tf_min: int,
) -> Dict[str, np.ndarray]:
    """Computes strictly causal prior-UTC-week H/L/C/Mid & current-week open."""
    n = len(c)
    wk_ids = _resolve_utc_week_ids(cm, c_dow, tf_min, n)
    min_wk_bars = max(2, 240 // max(1, int(tf_min)))
    res = _causal_prior_week_levels_kernel(
        np.ascontiguousarray(o, dtype=np.float64),
        np.ascontiguousarray(h, dtype=np.float64),
        np.ascontiguousarray(l, dtype=np.float64),
        np.ascontiguousarray(c, dtype=np.float64),
        np.ascontiguousarray(wk_ids, dtype=np.int64),
        int(min_wk_bars),
    )
    keys = (
        "prev_wk_h",
        "prev_wk_l",
        "prev_wk_c",
        "prev_wk_mid",
        "prev_wk_valid",
        "cur_wk_open",
        "cur_wk_cnt",
    )
    return dict(zip(keys, res))


# ==============================================================================
# 3. Parameter Grid Builders (`IX_16..IX_20`, ~120-260 Configs per Family)
# ==============================================================================
def _expand_wave4_grid(
    exits: Tuple[Tuple[str, float, float, int, int], ...],
    risk_profiles: Sequence[Tuple[int, float]] = _WAVE4_RISK_PROFILES,
    atr_max: float = 1.95,
    **axes: Any,
) -> List[Dict[str, Any]]:
    grid: List[Dict[str, Any]] = []
    for row in cartesian_grid(**axes):
        for loss_cd, adv_cut in risk_profiles:
            for ex_m, sl_m, tp_m, mh, rf in exits:
                grid.append({
                    **row,
                    "loss_cd": int(loss_cd),
                    "adv_cut": float(adv_cut),
                    "exit_mode": str(ex_m),
                    "sl_m": float(sl_m),
                    "tp_m": float(tp_m),
                    "max_hold": int(mh),
                    "atr_max": float(atr_max),
                    "roll_flat": int(rf),
                })
    return grid


def build_wave4_family_grid(
    family: str,
    symbol: str = "SPXUSD",
    dir_modes: Optional[Sequence[str]] = None,
) -> List[Dict[str, Any]]:
    """
    Builds bounded parameter grids (`~120-260` configs per family) matching the
    schema expected by `evaluate_index_candidate` and `render_index_standalone_strategy`.
    """
    ism = _get_ism()
    ism.validate_index_symbol(symbol)
    fam = _validate_wave4_family(family)

    dm_override: Optional[Tuple[str, ...]] = None
    if dir_modes:
        cleaned: List[str] = []
        for d in dir_modes:
            ds = str(d).strip().lower()
            if ds not in ism.VALID_DIR_MODES:
                raise ValueError(f"Invalid dir_mode={d!r}; expected {ism.VALID_DIR_MODES}")
            cleaned.append(ds)
        dm_override = tuple(cleaned)

    if fam == "IX_16":
        # 2 * 2 * 2 * 3 * 2 * 4 = 192 configs
        return _expand_wave4_grid(
            (
                ("be_ratchet", 1.5, 3.2, 20, 0),
                ("chandelier_15", 1.6, 3.8, 28, -1),
                ("ind_exit", 1.4, 3.0, 18, 0),
                ("tp_time", 1.4, 3.0, 16, 0),
            ),
            atr_max=2.60,
            hv_mode=("brk_short", "flush_rev"),
            don_p=_IX16_DON_PERIODS,
            sess=("cash_full", "all"),
            low_vol_th=(0.85,),
            high_vol_th=(1.35,),
            dir_mode=dm_override or ("both", "long_only", "short_only"),
        )

    if fam == "IX_17":
        # 2 * 2 * 2 * 2 * 3 * 2 * 2 = 192 configs
        return _expand_wave4_grid(
            (
                ("be_ratchet", 1.5, 3.2, 22, 0),
                ("ind_exit", 1.5, 3.4, 24, -1),
            ),
            mode=("breakout", "reclaim"),
            frac_lr=((2, 2), (3, 2)),
            htf_flt=("guard", "strict"),
            sess=("cash_full", "all"),
            dir_mode=dm_override or ("both", "long_only", "short_only"),
        )

    if fam == "IX_18":
        # 2 * 3 * 2 * 3 * 2 * 3 = 216 configs
        return _expand_wave4_grid(
            (
                ("ind_exit", 1.4, 3.0, 20, -1),
                ("be_ratchet", 1.5, 3.2, 22, 0),
                ("tp_time", 1.4, 3.0, 18, 0),
            ),
            target=("pw_mid", "wk_open"),
            rsi_p=_IX18_RSI_PERIODS,
            sess=("cash_full", "all"),
            dir_mode=dm_override or ("both", "long_only", "short_only"),
        )

    if fam == "IX_19":
        # 2 * 2 * 2 * 3 * 2 * 3 = 144 configs (roll_flat=0 so final-hour MOC fills cleanly)
        return _expand_wave4_grid(
            (
                ("be_ratchet", 1.3, 2.8, 10, 0),
                ("tp_time", 1.2, 2.4, 8, 0),
                ("ind_exit", 1.3, 2.8, 10, 0),
            ),
            mode=("drift_cont", "vwap_moc_push"),
            anchor=("cash_open", "cash_vwap"),
            ext_k=(0.20, 0.55),
            dir_mode=dm_override or ("both", "long_only", "short_only"),
        )

    # IX_20: 2 * 2 * 3 * 6 (loss_cd in (0,3,5) x adv_cut in (0.0,0.75)) * 3 = 216 configs
    ix20_risk_profiles = tuple(
        (lcd, ac) for lcd in (0, 3, 5) for ac in (0.0, 0.75)
    )
    return _expand_wave4_grid(
        (
            ("be_ratchet", 1.5, 3.4, 24, 0),
            ("chandelier_15", 1.6, 4.0, 32, -1),
            ("ind_exit", 1.5, 3.4, 24, -1),
        ),
        risk_profiles=ix20_risk_profiles,
        pb_mode=("e20_zone", "ribbon_deep"),
        sess=("cash_full", "all"),
        dir_mode=dm_override or ("both", "long_only", "short_only"),
    )


# ==============================================================================
# 4. Indicator Precomputation (`precompute_wave4_indicators`)
# ==============================================================================
def precompute_wave4_indicators(family: str, ctx: Dict[str, Any]) -> Dict[str, Any]:
    """
    Precomputes strictly causal indicators for `IX_16..IX_20` on segment or
    inference context `ctx`.
    """
    fam = _validate_wave4_family(family)
    ism = _get_ism()
    sym = ism.validate_index_symbol(str(ctx.get("symbol", "SPXUSD")))

    c_raw = ctx.get("c")
    n_raw = int(ctx.get("n", len(c_raw) if c_raw is not None else 0))
    if n_raw == 0:
        empty_f = np.empty(0, dtype=np.float64)
        empty_b = np.zeros(0, dtype=bool)
        empty_i = np.empty(0, dtype=np.int8)
        return {
            "symbol": sym,
            "family": fam,
            "n": 0,
            "tf": int(ctx.get("tf", 15)),
            "ps": float(ctx.get("ps", 0.1)),
            "o": empty_f, "h": empty_f, "l": empty_f, "c": empty_f,
            "sp": empty_f, "o_hr": empty_i, "c_hr": empty_i, "c_dow": empty_i,
            "atr14": empty_f, "atr14_pips": empty_f, "atr_rel": empty_f,
            "er20": empty_f, "ibs": empty_f, "body_ratio": empty_f,
            "prev_c": empty_f, "prev_h": empty_f, "prev_l": empty_f,
            "fri_close": np.empty(0, dtype=np.uint8),
            "week_end": np.empty(0, dtype=np.uint8),
            "h4_bull": empty_b, "h4_bear": empty_b,
            "h4_not_strong_bear": empty_b, "h4_not_strong_bull": empty_b,
            "d1_bull": empty_b, "d1_bear": empty_b,
            "d1_not_runaway_bear": empty_b, "d1_not_runaway_bull": empty_b,
        }

    ind = precompute_multiasset_indicators("TA_03", ctx)
    n = int(ind["n"])
    h, l, c = ind["h"], ind["l"], ind["c"]

    ind["family"] = fam
    for k in ("d1_bull", "d1_bear", "d1_not_runaway_bear", "d1_not_runaway_bull"):
        ind[k] = np.asarray(ctx.get(k, np.ones(n, dtype=bool)), dtype=bool)
    ind["c_dow"] = np.asarray(
        ctx.get(
            "c_dow",
            ctx["bars"].index.dayofweek.to_numpy(np.int8)
            if "bars" in ctx and isinstance(ctx["bars"].index, pd.DatetimeIndex)
            else np.zeros(n, dtype=np.int8),
        ),
        dtype=np.int8,
    )
    if "cm" in ctx:
        ind["cm"] = np.asarray(ctx["cm"], dtype=np.int64)
    elif "bars" in ctx and "close_time_ms" in ctx["bars"]:
        ind["cm"] = ctx["bars"]["close_time_ms"].to_numpy(np.int64)

    anchor = ism.INDEX_SESSION_ANCHORS.get(sym, ism.INDEX_SESSION_ANCHORS["SPXUSD"])
    lvl = ism.compute_anchored_session_levels(
        ctx,
        open_hr=int(anchor["open_hr"]),
        close_hr=int(anchor["close_hr"]),
        lunch_hr=anchor.get("lunch_hr"),
    )
    ind.update(lvl)

    if fam == "IX_16":
        ind["ix16_e16"] = ema(c, 16)
        wrsi3 = ism.causal_wilder_rsi(c, 3)
        ind["ix16_wrsi_3"] = wrsi3
        ind["ix16_pwrsi_3"] = shift_past(wrsi3, 1)
        for dp in _IX16_DON_PERIODS:
            dh, dl = donchian_prev(h, l, dp)
            ind[f"ix16_dh_{dp}"] = dh
            ind[f"ix16_dl_{dp}"] = dl

    elif fam == "IX_17":
        ind["ix17_e20"] = ema(c, 20)
        for lf, rt in _IX17_FRACTAL_ORDERS:
            sw_h, sw_l, piv_h, piv_l = compute_causal_swing_fractals(h, l, lf, rt)
            ind[f"ix17_sw_h_{lf}_{rt}"] = sw_h
            ind[f"ix17_sw_l_{lf}_{rt}"] = sw_l
            ind[f"ix17_piv_h_{lf}_{rt}"] = piv_h
            ind[f"ix17_piv_l_{lf}_{rt}"] = piv_l

    elif fam == "IX_18":
        wk_lvl = compute_causal_prior_week_levels(
            ind["o"],
            h,
            l,
            c,
            ind.get("cm"),
            ind["c_dow"],
            int(ind["tf"]),
        )
        ind.update(wk_lvl)
        for rp in _IX18_RSI_PERIODS:
            wrsi = ism.causal_wilder_rsi(c, rp)
            ind[f"ix18_wrsi_{rp}"] = wrsi
            ind[f"ix18_pwrsi_{rp}"] = shift_past(wrsi, 1)

    elif fam == "IX_19":
        ind["ix19_e16"] = ema(c, 16)

    elif fam == "IX_20":
        e20 = ema(c, 20)
        e50 = ema(c, 50)
        ind["ix20_e20"] = e20
        ind["ix20_e50"] = e50
        ind["ix20_pe20"] = shift_past(e20, 1)
        ind["ix20_pe50"] = shift_past(e50, 1)
        ind["ix20_adx14"] = adx(h, l, c, 14)

    return ind


# ==============================================================================
# 5. Strictly Causal Signal Generators (`IX_16..IX_20`)
# ==============================================================================
def _signals_ix16(
    ind: Dict[str, Any],
    params: Dict[str, Any],
    base: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    ism = _get_ism()
    o, c, ibs, pc = ind["o"], ind["c"], ind["ibs"], ind["prev_c"]
    br, atr_rel = ind["body_ratio"], ind["atr_rel"]
    sym = str(ind.get("symbol", "SPXUSD")).upper()
    tf_min = int(ind["tf"])
    sess_ok = ism.index_session_mask(ind["o_hr"], sym, str(params.get("sess", "cash_full")), tf_min)

    low_th = float(params.get("low_vol_th", 0.85))
    high_th = float(params.get("high_vol_th", 1.35))
    dp = int(params.get("don_p", 20))
    hv_mode = str(params.get("hv_mode", "brk_short"))

    dh = ind.get(f"ix16_dh_{dp}")
    dl = ind.get(f"ix16_dl_{dp}")
    if dh is None or dl is None:
        dh, dl = donchian_prev(ind["h"], ind["l"], dp)

    low_reg = np.isfinite(atr_rel) & (atr_rel < low_th)
    hi_reg = np.isfinite(atr_rel) & (atr_rel > high_th)

    low_l = (
        low_reg
        & np.isfinite(dh)
        & np.isfinite(pc)
        & (pc <= dh)
        & (c > dh)
        & (c > o)
        & (ibs >= 0.54)
        & (br >= 0.35)
        & ind["h4_not_strong_bear"]
    )
    low_s = (
        low_reg
        & np.isfinite(dl)
        & np.isfinite(pc)
        & (pc >= dl)
        & (c < dl)
        & (c < o)
        & (ibs <= 0.46)
        & (br >= 0.35)
        & ind["h4_not_strong_bull"]
    )

    e16 = ind["ix16_e16"]
    if hv_mode == "flush_rev":
        wrsi = ind["ix16_wrsi_3"]
        pwrsi = ind["ix16_pwrsi_3"]
        rsi_th = float(params.get("rsi_th", 25.0))
        hi_l = (
            hi_reg
            & np.isfinite(pwrsi)
            & np.isfinite(wrsi)
            & (pwrsi <= rsi_th)
            & (wrsi > pwrsi)
            & (c > o)
            & (ibs >= 0.52)
            & ind["d1_not_runaway_bear"]
        )
        hi_s = (
            hi_reg
            & np.isfinite(pwrsi)
            & np.isfinite(wrsi)
            & (pwrsi >= (100.0 - rsi_th))
            & (wrsi < pwrsi)
            & (c < o)
            & (ibs <= 0.48)
            & ind["d1_not_runaway_bull"]
        )
        sig_l = base & sess_ok & (low_l | hi_l)
        sig_s = base & sess_ok & (low_s | hi_s)
        cross_e16 = np.isfinite(e16) & np.isfinite(pc) & (
            ((pc >= e16) & (c < e16)) | ((pc < e16) & (c >= e16))
        )
        el = cross_e16.astype(np.uint8)
        ex_s = cross_e16.astype(np.uint8)
    else:
        hi_s = (
            hi_reg
            & np.isfinite(dl)
            & np.isfinite(pc)
            & (pc >= dl)
            & (c < dl)
            & (c < o)
            & (ibs <= 0.45)
            & (br >= 0.38)
            & (ind["h4_bear"] | ind["d1_bear"])
        )
        sig_l = base & sess_ok & low_l
        sig_s = base & sess_ok & (low_s | hi_s)
        el = (np.isfinite(e16) & (c < e16)).astype(np.uint8)
        ex_s = (np.isfinite(e16) & (c > e16)).astype(np.uint8)

    return sig_l, sig_s, el, ex_s


def _signals_ix17(
    ind: Dict[str, Any],
    params: Dict[str, Any],
    base: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    ism = _get_ism()
    o, h, l, c, ibs, pc = ind["o"], ind["h"], ind["l"], ind["c"], ind["ibs"], ind["prev_c"]
    atr14, br = ind["atr14"], ind["body_ratio"]
    sym = str(ind.get("symbol", "SPXUSD")).upper()
    tf_min = int(ind["tf"])
    sess_ok = ism.index_session_mask(ind["o_hr"], sym, str(params.get("sess", "cash_full")), tf_min)

    frac_lr = params.get("frac_lr", (2, 2))
    lf, rt = int(frac_lr[0]), int(frac_lr[1])
    key_h = f"ix17_sw_h_{lf}_{rt}"
    key_l = f"ix17_sw_l_{lf}_{rt}"
    if key_h in ind and key_l in ind:
        sw_h, sw_l = ind[key_h], ind[key_l]
    else:
        sw_h, sw_l, _, _ = compute_causal_swing_fractals(h, l, lf, rt)

    if str(params.get("htf_flt", "guard")) == "strict":
        htf_l = ind["h4_bull"] & ind["d1_bull"]
        htf_s = ind["h4_bear"] & ind["d1_bear"]
    else:
        htf_l = ind["h4_not_strong_bear"] & ind["d1_not_runaway_bear"]
        htf_s = ind["h4_not_strong_bull"] & ind["d1_not_runaway_bull"]

    if str(params.get("mode", "breakout")) == "reclaim":
        sw_k = float(params.get("sweep_k", 0.08))
        sig_l = (
            base & sess_ok & htf_l
            & np.isfinite(sw_l)
            & (l < sw_l - sw_k * atr14)
            & (c > sw_l)
            & (c > o)
            & (ibs >= 0.54)
        )
        sig_s = (
            base & sess_ok & htf_s
            & np.isfinite(sw_h)
            & (h > sw_h + sw_k * atr14)
            & (c < sw_h)
            & (c < o)
            & (ibs <= 0.46)
        )
    else:
        sig_l = (
            base & sess_ok & htf_l
            & np.isfinite(sw_h)
            & np.isfinite(pc)
            & (pc <= sw_h)
            & (c > sw_h)
            & (c > o)
            & (ibs >= 0.54)
            & (br >= 0.35)
        )
        sig_s = (
            base & sess_ok & htf_s
            & np.isfinite(sw_l)
            & np.isfinite(pc)
            & (pc >= sw_l)
            & (c < sw_l)
            & (c < o)
            & (ibs <= 0.46)
            & (br >= 0.35)
        )

    e20 = ind["ix17_e20"]
    el = (np.isfinite(e20) & (c < e20)).astype(np.uint8)
    ex_s = (np.isfinite(e20) & (c > e20)).astype(np.uint8)
    return sig_l, sig_s, el, ex_s


def _signals_ix18(
    ind: Dict[str, Any],
    params: Dict[str, Any],
    base: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    ism = _get_ism()
    o, c, ibs, atr14 = ind["o"], ind["c"], ind["ibs"], ind["atr14"]
    sym = str(ind.get("symbol", "SPXUSD")).upper()
    tf_min = int(ind["tf"])
    sess_ok = ism.index_session_mask(ind["o_hr"], sym, str(params.get("sess", "cash_full")), tf_min)

    pw_h = ind["prev_wk_h"]
    pw_l = ind["prev_wk_l"]
    pw_mid = ind["prev_wk_mid"]
    pw_ok = ind["prev_wk_valid"]
    pw_rng = pw_h - pw_l

    rp = int(params.get("rsi_p", 3))
    rsi_k = f"ix18_wrsi_{rp}"
    prsi_k = f"ix18_pwrsi_{rp}"
    if rsi_k in ind and prsi_k in ind:
        wrsi, pwrsi = ind[rsi_k], ind[prsi_k]
    else:
        wrsi = ism.causal_wilder_rsi(c, rp)
        pwrsi = shift_past(wrsi, 1)

    target_px = pw_mid if str(params.get("target", "pw_mid")) == "pw_mid" else ind["cur_wk_open"]
    zone_th = float(params.get("zone_th", 0.30))
    rsi_th = float(params.get("rsi_th", 32.0))

    rng_ok = pw_ok & np.isfinite(pw_rng) & (pw_rng >= 0.35 * atr14) & np.isfinite(target_px)
    pw_pos = (c - pw_l) / np.maximum(pw_rng, 1e-12)
    rsi_ok = np.isfinite(wrsi) & np.isfinite(pwrsi)

    sig_l = (
        base & sess_ok & rng_ok & rsi_ok
        & (pw_pos <= zone_th)
        & (c < target_px - 0.15 * atr14)
        & (pwrsi <= rsi_th)
        & (wrsi > pwrsi)
        & (c > o)
        & (ibs >= 0.52)
        & ind["h4_not_strong_bear"]
        & ind["d1_not_runaway_bear"]
    )
    sig_s = (
        base & sess_ok & rng_ok & rsi_ok
        & (pw_pos >= (1.0 - zone_th))
        & (c > target_px + 0.15 * atr14)
        & (pwrsi >= (100.0 - rsi_th))
        & (wrsi < pwrsi)
        & (c < o)
        & (ibs <= 0.48)
        & ind["h4_not_strong_bull"]
        & ind["d1_not_runaway_bull"]
    )
    el = (np.isfinite(target_px) & (c >= target_px)).astype(np.uint8)
    ex_s = (np.isfinite(target_px) & (c <= target_px)).astype(np.uint8)
    return sig_l, sig_s, el, ex_s


def _signals_ix19(
    ind: Dict[str, Any],
    params: Dict[str, Any],
    base: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    o, h, l, c, ibs = ind["o"], ind["h"], ind["l"], ind["c"], ind["ibs"]
    atr14, br = ind["atr14"], ind["body_ratio"]
    sym = str(ind.get("symbol", "SPXUSD")).upper()
    power_hours = IX19_POWER_HOUR_SPECS[sym]["power_hours"]

    o_hr = np.asarray(ind["o_hr"], dtype=np.int32)
    pwr_mask = np.isin(o_hr, power_hours)

    c_open = ind["cash_day_open"]
    c_vwap = ind["cash_vwap"]
    lvl_ok = np.isfinite(c_open) & np.isfinite(c_vwap) & ind["is_cash"]
    anchor_px = c_open if str(params.get("anchor", "cash_open")) == "cash_open" else c_vwap
    ext_k = float(params.get("ext_k", 0.25))

    if str(params.get("mode", "drift_cont")) == "vwap_moc_push":
        sig_l = (
            base & pwr_mask & lvl_ok
            & (l <= anchor_px + ext_k * atr14)
            & (c > anchor_px)
            & (c > c_vwap)
            & (c > o)
            & (ibs >= 0.54)
            & (br >= 0.30)
            & ind["h4_not_strong_bear"]
        )
        sig_s = (
            base & pwr_mask & lvl_ok
            & (h >= anchor_px - ext_k * atr14)
            & (c < anchor_px)
            & (c < c_vwap)
            & (c < o)
            & (ibs <= 0.46)
            & (br >= 0.30)
            & ind["h4_not_strong_bull"]
        )
    else:
        disp = (c - anchor_px) / np.maximum(atr14, 1e-12)
        sig_l = (
            base & pwr_mask & lvl_ok
            & (disp >= ext_k)
            & (c > c_open)
            & (c > c_vwap)
            & (c > o)
            & (ibs >= 0.55)
            & (br >= 0.35)
            & ind["h4_not_strong_bear"]
        )
        sig_s = (
            base & pwr_mask & lvl_ok
            & (disp <= -ext_k)
            & (c < c_open)
            & (c < c_vwap)
            & (c < o)
            & (ibs <= 0.45)
            & (br >= 0.35)
            & ind["h4_not_strong_bull"]
        )

    e16 = ind["ix19_e16"]
    exit_ref = np.where(np.isfinite(c_vwap), c_vwap, e16)
    el = (np.isfinite(exit_ref) & (c < exit_ref)).astype(np.uint8)
    ex_s = (np.isfinite(exit_ref) & (c > exit_ref)).astype(np.uint8)
    return sig_l, sig_s, el, ex_s


def _signals_ix20(
    ind: Dict[str, Any],
    params: Dict[str, Any],
    base: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    ism = _get_ism()
    o, h, l, c, ibs = ind["o"], ind["h"], ind["l"], ind["c"], ind["ibs"]
    ph, pl = ind["prev_h"], ind["prev_l"]
    atr14, br = ind["atr14"], ind["body_ratio"]
    e20, e50 = ind["ix20_e20"], ind["ix20_e50"]
    pe20 = ind["ix20_pe20"]
    adx14 = ind["ix20_adx14"]

    sym = str(ind.get("symbol", "SPXUSD")).upper()
    tf_min = int(ind["tf"])
    sess_ok = ism.index_session_mask(ind["o_hr"], sym, str(params.get("sess", "cash_full")), tf_min)

    adx_ok = np.isfinite(adx14) & (adx14 >= float(params.get("adx_min", 14.0)))
    rib_ok = np.isfinite(e20) & np.isfinite(e50)
    bull_reg = ind["d1_bull"] & ind["h4_bull"] & rib_ok & (e20 > e50) & adx_ok
    bear_reg = ind["d1_bear"] & ind["h4_bear"] & rib_ok & (e20 < e50) & adx_ok

    if str(params.get("pb_mode", "e20_zone")) == "ribbon_deep":
        pb_l = (l <= e20) & (l >= e50 - 0.35 * atr14) & (c > e50)
        pb_s = (h >= e20) & (h <= e50 + 0.35 * atr14) & (c < e50)
    else:
        pb_tol = float(params.get("pb_tol", 0.25))
        touch_l = (l <= e20 + pb_tol * atr14) | (
            np.isfinite(pl) & np.isfinite(pe20) & (pl <= pe20 + pb_tol * atr14)
        )
        touch_s = (h >= e20 - pb_tol * atr14) | (
            np.isfinite(ph) & np.isfinite(pe20) & (ph >= pe20 - pb_tol * atr14)
        )
        pb_l = touch_l & (c > e20) & (c > e50)
        pb_s = touch_s & (c < e20) & (c < e50)

    sig_l = base & sess_ok & bull_reg & pb_l & (c > o) & (ibs >= 0.52) & (br >= 0.25)
    sig_s = base & sess_ok & bear_reg & pb_s & (c < o) & (ibs <= 0.48) & (br >= 0.25)
    el = (np.isfinite(e50) & (c < e50)).astype(np.uint8)
    ex_s = (np.isfinite(e50) & (c > e50)).astype(np.uint8)
    return sig_l, sig_s, el, ex_s


_WAVE4_SIGNAL_MAP: Dict[
    str, Callable[[Dict[str, Any], Dict[str, Any], np.ndarray], Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]
] = {
    "IX_16": _signals_ix16,
    "IX_17": _signals_ix17,
    "IX_18": _signals_ix18,
    "IX_19": _signals_ix19,
    "IX_20": _signals_ix20,
}


def compute_wave4_raw_entries(
    family: str,
    ind: Dict[str, Any],
    params: Dict[str, Any],
    max_sp: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """
    Computes strictly causal raw entry signals `(es, el, ex_s, cnt)` for `IX_16..IX_20`.
    """
    fam = _validate_wave4_family(family)
    ism = _get_ism()
    sym = ism.validate_index_symbol(str(ind.get("symbol", "SPXUSD")))
    spec = ism.get_index_asset_spec(sym)
    max_sl_p = float(spec["max_sl_pips"])
    n = int(ind.get("n", len(ind.get("c", []))))
    if n <= 0:
        return (
            np.empty(0, dtype=np.int8),
            np.empty(0, dtype=np.uint8),
            np.empty(0, dtype=np.uint8),
            0,
        )

    sp = ind["sp"]
    atr14_p = ind["atr14_pips"]
    default_amax = 2.60 if fam == "IX_16" else 1.95
    amax = float(params.get("atr_max", default_amax))
    sl_m_f = float(params.get("sl_m", 1.4))
    base_ok = (
        np.isfinite(atr14_p)
        & (ind["atr_rel"] <= amax)
        & (atr14_p * sl_m_f <= max_sl_p * 1.85)
        & (sp <= float(max_sp))
    )

    sig_l, sig_s, el, ex_s = _WAVE4_SIGNAL_MAP[fam](ind, params, base_ok)
    dir_mode = str(params.get("dir_mode", "both")).lower()
    sig_l, sig_s = ism._apply_dir_mode(sig_l, sig_s, dir_mode)

    es = np.zeros(n, dtype=np.int8)
    es[sig_l & ~sig_s] = 1
    es[sig_s & ~sig_l] = -1
    el_u = np.asarray(el, dtype=np.uint8)
    exs_u = np.asarray(ex_s, dtype=np.uint8)
    return es, el_u, exs_u, int(np.count_nonzero(es))


__all__ = [
    "WAVE4_SPECIALIST_FAMILIES",
    "WAVE4_FAMILY_NAMES",
    "IX19_POWER_HOUR_SPECS",
    "compute_causal_swing_fractals",
    "compute_causal_prior_week_levels",
    "build_wave4_family_grid",
    "precompute_wave4_indicators",
    "compute_wave4_raw_entries",
]
