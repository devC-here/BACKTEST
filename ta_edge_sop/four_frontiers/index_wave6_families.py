#!/usr/bin/env python3
"""
Wave 6 Institutional Equity Index Specialist Families
(`ta_edge_sop/four_frontiers/index_wave6_families.py`)
======================================================
Strictly-causal plugin exporting 7 low-DOF (`<= 3` structural parameters each +
standardized 3-exit set) institutional Equity Index specialist families (`IX_26..IX_32`)
across the 4 allowed global index CFDs (`SPXUSD`, `UKXGBP`, `FRXEUR`, `HKXHKD`) with
zero lookahead and bit-for-bit prefix-invariance:

  - `IX_26`: `TURN_OF_WEEK_DRIFT_REVERSAL` — causal Monday/Tuesday pullback &
             mid-week institutional drift with H4/D1 trend guard (`both` / `long_only`).
  - `IX_27`: `VOL_TARGETED_GAP_REGIME_SWITCH` — ATR-normalized overnight/cash-open gap
             fade in low-ADX chop vs gap-go continuation in high-ER trend.
  - `IX_28`: `DOUBLE_DIP_CAPITULATION_RECLAIM` — 2-wave causal Wilder RSI/Z-score panic
             flush with bullish higher-low reclaim above D1/H4 trend guard (`long_only`).
  - `IX_29`: `CROSS_SESSION_HANDOVER_BREAKOUT` — pre-cash range compression ->
             cash-open directional breakout using `INDEX_SESSION_ANCHORS`.
  - `IX_30`: `SLOW_INSTITUTIONAL_KELTNER_DONCHIAN_SWING` — M180/M240 low-turnover
             grind-up trend pullback with wide ATR ratchet/chandelier stops.
  - `IX_31`: `NR4_NR7_CASH_COMPRESSION_BREAKOUT` — causal narrow-range cash-day
             compression (`cash_rng < k * rolling_median_rng`) breakout on cash session
             (strictly prior completed cash days only).
  - `IX_32`: `CRASH_VOL_SHORT_V_RECOVERY_LONG` — asymmetric realized-volatility spike
             breakdown short below H4 EMA50 + V-recovery reclaim long after vol climax.

Note: Lazy-imports `index_specialist_miner` inside `_ism()` so `index_specialist_miner`
can import this plugin at top level without circular imports.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    from numba import njit
except ImportError:
    def njit(*args, **kwargs):
        if len(args) == 1 and callable(args[0]) and not kwargs:
            return args[0]
        return lambda fn: fn

from ta_edge_sop.four_frontiers.index_wave5_families import (  # noqa: E402
    _build_safe_ctx,
    _normalize_dir_modes,
    causal_log_return,
)
from ta_edge_sop.intraday_families_10yr import precompute_family_indicators  # noqa: E402
from ta_edge_sop.lib import (  # noqa: E402
    cartesian_grid,
    dispatch_family_signals,
    keltner,
    shift_past,
    zscore,
)
from ta_edge_sop.ta_core import (  # noqa: E402
    adx,
    donchian_prev,
    ema,
    er,
    rolling_max,
    sma,
)


# ==============================================================================
# 1. Required Plugin Exports & Constants
# ==============================================================================
WAVE6_SPECIALIST_FAMILIES: Tuple[str, ...] = (
    "IX_26",
    "IX_27",
    "IX_28",
    "IX_29",
    "IX_30",
    "IX_31",
    "IX_32",
)

WAVE6_FAMILY_NAMES: Dict[str, str] = {
    "IX_26": "TURN_OF_WEEK_DRIFT_REVERSAL",
    "IX_27": "VOL_TARGETED_GAP_REGIME_SWITCH",
    "IX_28": "DOUBLE_DIP_CAPITULATION_RECLAIM",
    "IX_29": "CROSS_SESSION_HANDOVER_BREAKOUT",
    "IX_30": "SLOW_INSTITUTIONAL_KELTNER_DONCHIAN_SWING",
    "IX_31": "NR4_NR7_CASH_COMPRESSION_BREAKOUT",
    "IX_32": "CRASH_VOL_SHORT_V_RECOVERY_LONG",
}

_VALID_DIR_MODES: Tuple[str, ...] = ("both", "long_only", "short_only")

# Standardized 3-exit sets covering loss_cd in (0, 3, 5), adv_cut in (0.0, 0.75),
# indicator exit, ATR break-even ratchet, and ATR chandelier trailing stop.
_W6_STD_RISK_EXITS: Tuple[Tuple[int, float, str, float, float, int, int], ...] = (
    (0, 0.0, "ind_exit", 1.5, 3.2, 20, 0),
    (3, 0.75, "be_ratchet", 1.6, 3.6, 26, -1),
    (5, 0.75, "chandelier_15", 1.7, 4.0, 30, -1),
)

_W6_SWING_RISK_EXITS: Tuple[Tuple[int, float, str, float, float, int, int], ...] = (
    (0, 0.0, "ind_exit", 1.8, 4.2, 36, -1),
    (3, 0.75, "be_ratchet", 2.0, 4.6, 42, -1),
    (5, 0.75, "chandelier_22", 2.2, 5.2, 48, -1),
)

_IX28_RSI_PERIODS: Tuple[int, ...] = (3, 5)
_IX28_FLUSH_PRESETS: Dict[str, Tuple[float, float]] = {
    "mod": (32.0, 1.10),
    "deep": (22.0, 1.50),
}
_IX30_DON_PERIODS: Tuple[int, ...] = (20, 32)
_IX30_KC_MULTS: Tuple[float, ...] = (1.2, 1.8)
_IX32_RV_WINDOWS: Tuple[int, ...] = (4, 8)


def _ism():
    """Lazy accessor for `index_specialist_miner` to prevent circular imports."""
    from ta_edge_sop.four_frontiers import index_specialist_miner as ism

    return ism


def _validate_wave6_family(family: str) -> str:
    fam = str(family).strip().upper()
    if fam not in WAVE6_SPECIALIST_FAMILIES:
        raise ValueError(
            f"Unsupported Wave 6 family {family!r}; expected {WAVE6_SPECIALIST_FAMILIES}"
        )
    return fam


# ==============================================================================
# 2. Strictly Causal Wave 6 Quantitative Kernels
# ==============================================================================
def _resolve_causal_day_week_ids(
    safe_ctx: Dict[str, Any],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Computes strictly causal `(day_id, open_dow, week_ids)` without lookahead,
    merging Sunday evening bars (`open_dow == 6`) into Monday's trading week.
    """
    n = int(safe_ctx["n"])
    if n == 0:
        return (
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int8),
            np.empty(0, dtype=np.int64),
        )

    tf_min = int(safe_ctx["tf"])
    cm = safe_ctx.get("cm")
    if cm is not None and len(cm) == n:
        open_ms = np.asarray(cm, dtype=np.int64) - int(max(1, tf_min)) * 60_000
        day_id = (open_ms // 86_400_000).astype(np.int64)
        # Unix epoch 1970-01-01 was Thursday (dow=3); 1970-01-05 (day_num=4) was Monday.
        open_dow = ((day_id + 3) % 7).astype(np.int8)
        eff_day = np.where(open_dow == 6, day_id + 1, day_id)
        wk_ids = ((eff_day - 4) // 7).astype(np.int64)
        return day_id, open_dow, wk_ids

    dow = np.asarray(safe_ctx["c_dow"], dtype=np.int8)
    o_hr = np.asarray(safe_ctx["o_hr"], dtype=np.int32)
    day_id = np.zeros(n, dtype=np.int64)
    wk_ids = np.zeros(n, dtype=np.int64)
    cur_d = 0
    cur_w = 0
    for i in range(1, n):
        if dow[i] != dow[i - 1] or o_hr[i] < o_hr[i - 1]:
            cur_d += 1
        if dow[i] < dow[i - 1]:
            cur_w += 1
        day_id[i] = cur_d
        wk_ids[i] = cur_w
    return day_id, dow, wk_ids


@njit(cache=True)
def _causal_turn_of_week_kernel(
    o: np.ndarray,
    c: np.ndarray,
    day_id: np.ndarray,
    open_dow: np.ndarray,
    wk_ids: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Streams OHLC bar-by-bar and latches:
      - `wk_open[i]`: opening price of current trading week `wk_ids[i]`.
      - `mon_o[i], mon_c[i], mon_valid[i]`: strictly completed Monday open/close
        for the current week (only valid after Monday finishes).
      - `prev_fri_c[i]`: strictly completed prior Friday close (valid through
        current week).
    """
    n = len(c)
    wk_open = np.full(n, np.nan, dtype=np.float64)
    mon_o = np.full(n, np.nan, dtype=np.float64)
    mon_c = np.full(n, np.nan, dtype=np.float64)
    mon_valid = np.zeros(n, dtype=np.bool_)
    prev_fri_c = np.full(n, np.nan, dtype=np.float64)
    if n == 0:
        return wk_open, mon_o, mon_c, mon_valid, prev_fri_c

    cur_wk = wk_ids[0]
    cur_wk_open = o[0]

    cur_d = day_id[0]
    cur_dow = open_dow[0]
    cur_d_wk = wk_ids[0]
    cur_do = o[0]
    cur_dc = c[0]

    has_mon = False
    froz_mon_wk = -999999999
    froz_mon_o = np.nan
    froz_mon_c = np.nan

    has_fri = False
    froz_fri_wk = -999999999
    froz_fri_c = np.nan

    for i in range(n):
        w = wk_ids[i]
        d = day_id[i]
        dw = open_dow[i]

        if i > 0 and w != cur_wk:
            cur_wk = w
            cur_wk_open = o[i]

        if i > 0 and (d != cur_d or dw != cur_dow):
            if cur_dow == 0 and np.isfinite(cur_do) and np.isfinite(cur_dc):
                has_mon = True
                froz_mon_wk = cur_d_wk
                froz_mon_o = cur_do
                froz_mon_c = cur_dc
            elif cur_dow == 4 and np.isfinite(cur_dc):
                has_fri = True
                froz_fri_wk = cur_d_wk
                froz_fri_c = cur_dc
            cur_d = d
            cur_dow = dw
            cur_d_wk = w
            cur_do = o[i]
            cur_dc = c[i]
        else:
            cur_dc = c[i]

        wk_open[i] = cur_wk_open
        if has_mon and froz_mon_wk == cur_wk:
            mon_o[i] = froz_mon_o
            mon_c[i] = froz_mon_c
            mon_valid[i] = True
        if has_fri and (0 <= (cur_wk - froz_fri_wk) <= 1):
            prev_fri_c[i] = froz_fri_c

    return wk_open, mon_o, mon_c, mon_valid, prev_fri_c


@njit(cache=True)
def _causal_double_dip_kernel(
    o: np.ndarray,
    h: np.ndarray,
    l: np.ndarray,
    c: np.ndarray,
    atr14: np.ndarray,
    ibs: np.ndarray,
    e20: np.ndarray,
    wrsi: np.ndarray,
    z20: np.ndarray,
    rsi_th: float,
    z_th: float,
    max_sep: int = 16,
) -> np.ndarray:
    """
    Strictly causal 2-wave capitulation state machine (`IX_28`).
    Detects Wave 1 flush (`wrsi <= rsi_th` or `z20 <= -z_th`), intermediate bounce,
    and Wave 2 higher-low bullish reclaim (`c > o`, `ibs >= 0.54`, `wrsi > pwrsi`).
    Uses only bars `0..i` at every step `i` (prefix-invariant).
    """
    n = len(c)
    out = np.zeros(n, dtype=np.bool_)
    if n < 3:
        return out

    w1_idx = -1
    w1_low = 1e18
    saw_bounce = False
    bounce_high = -1e18

    for i in range(1, n):
        c_i = c[i]
        o_i = o[i]
        l_i = l[i]
        h_i = h[i]
        a_i = atr14[i]
        ibs_i = ibs[i]
        e_i = e20[i]
        r_i = wrsi[i]
        pr_i = wrsi[i - 1]
        z_i = z20[i]
        pz_i = z20[i - 1]
        pc_i = c[i - 1]
        pl_i = l[i - 1]
        pe_i = e20[i - 1]

        if not (
            np.isfinite(c_i)
            and np.isfinite(o_i)
            and np.isfinite(l_i)
            and np.isfinite(h_i)
            and np.isfinite(a_i)
            and np.isfinite(ibs_i)
            and np.isfinite(e_i)
            and np.isfinite(r_i)
            and np.isfinite(pr_i)
            and np.isfinite(z_i)
        ):
            continue

        # 1. Check Wave 2 bullish higher-low reclaim BEFORE updating Wave 1 state on bar i
        if w1_idx >= 0 and saw_bounce and (2 <= (i - w1_idx) <= max_sep):
            w2_low = l_i if l_i < pl_i else pl_i
            hl_ok = (w2_low >= (w1_low - 0.12 * a_i)) and (c_i > w1_low)
            dip_ctx = (
                (np.isfinite(pe_i) and pc_i < pe_i)
                or (l_i < e_i)
                or (pr_i <= rsi_th + 12.0)
                or (np.isfinite(pz_i) and pz_i <= -0.70 * z_th)
            )
            reclaim_bar = (c_i > o_i) and (c_i > pc_i) and (ibs_i >= 0.54) and (r_i > pr_i)
            if hl_ok and dip_ctx and reclaim_bar:
                out[i] = True
                w1_idx = -1
                saw_bounce = False
                bounce_high = -1e18
                continue

        # 2. Update Wave 1 / bounce state strictly up to bar i
        is_flush = (r_i <= rsi_th) or (z_i <= -z_th)
        if is_flush:
            if w1_idx < 0 or (i - w1_idx) > max_sep or (saw_bounce and l_i < w1_low):
                w1_idx = i
                w1_low = l_i
                saw_bounce = False
                bounce_high = h_i
            elif not saw_bounce:
                w1_idx = i
                if l_i < w1_low:
                    w1_low = l_i
                if h_i > bounce_high:
                    bounce_high = h_i
        elif w1_idx >= 0:
            if (i - w1_idx) > max_sep:
                w1_idx = -1
                saw_bounce = False
                bounce_high = -1e18
            elif not saw_bounce and i > w1_idx:
                if (c_i > pc_i or h_i > bounce_high) and (r_i > pr_i):
                    saw_bounce = True
                if h_i > bounce_high:
                    bounce_high = h_i

    return out


@njit(cache=True)
def _causal_overnight_median_kernel(
    on_h: np.ndarray,
    on_l: np.ndarray,
    on_ok: np.ndarray,
    day_id: np.ndarray,
    med_window: int = 14,
    min_days: int = 3,
) -> np.ndarray:
    """
    Computes trailing median of strictly completed PRIOR days' overnight ranges
    (`on_h - on_l`). Today's frozen `on_rng` is NEVER included in its own median
    baseline; it is committed to history only after today's `on_ok` window ends.
    """
    n = len(on_ok)
    med_out = np.full(n, np.nan, dtype=np.float64)
    if n == 0:
        return med_out

    hist = np.empty(n, dtype=np.float64)
    buf = np.empty(med_window, dtype=np.float64)
    hist_cnt = 0

    has_pending = False
    pending_day = -999999999
    pending_rng = np.nan
    cur_med = np.nan

    for i in range(n):
        d = day_id[i]
        ok_i = on_ok[i]

        if has_pending and ((not ok_i) or (d != pending_day)):
            if np.isfinite(pending_rng) and pending_rng > 0.0:
                hist[hist_cnt] = pending_rng
                hist_cnt += 1
            has_pending = False
            pending_rng = np.nan
            cur_med = np.nan

        if ok_i:
            rng_i = on_h[i] - on_l[i]
            if (not has_pending) and np.isfinite(rng_i):
                has_pending = True
                pending_day = d
                pending_rng = rng_i
                if hist_cnt >= min_days:
                    start = hist_cnt - med_window
                    if start < 0:
                        start = 0
                    cnt = hist_cnt - start
                    for j in range(cnt):
                        buf[j] = hist[start + j]
                    # Insertion sort over <= 14 elements
                    for a in range(1, cnt):
                        key = buf[a]
                        b = a - 1
                        while b >= 0 and buf[b] > key:
                            buf[b + 1] = buf[b]
                            b -= 1
                        buf[b + 1] = key
                    if cnt % 2 == 1:
                        cur_med = buf[cnt // 2]
                    else:
                        cur_med = 0.5 * (buf[cnt // 2 - 1] + buf[cnt // 2])
            if np.isfinite(cur_med):
                med_out[i] = cur_med

    return med_out


@njit(cache=True)
def _causal_prior_cash_nr_kernel(
    h: np.ndarray,
    l: np.ndarray,
    o_hr: np.ndarray,
    day_id: np.ndarray,
    open_hr: int,
    close_hr: int,
    lunch_hr: int,
    tf_min: int,
    med_window: int = 14,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Strictly causal NR4 / NR7 / median-range tracker over COMPLETED prior cash days (`IX_31`).
    Never inspects or leaks the current incomplete cash day's high, low, or range.
    Returns `(last_cash_h, last_cash_l, last_cash_rng, med_cash_rng, nr4_ok, nr7_ok)`.
    """
    n = len(h)
    last_h = np.full(n, np.nan, dtype=np.float64)
    last_l = np.full(n, np.nan, dtype=np.float64)
    last_rng = np.full(n, np.nan, dtype=np.float64)
    med_rng = np.full(n, np.nan, dtype=np.float64)
    nr4_ok = np.zeros(n, dtype=np.bool_)
    nr7_ok = np.zeros(n, dtype=np.bool_)
    if n == 0:
        return last_h, last_l, last_rng, med_rng, nr4_ok, nr7_ok

    tf_hr = float(tf_min) / 60.0
    open_f = float(open_hr)
    close_f = float(close_hr)
    has_lunch = lunch_hr >= 0

    hist_rng = np.empty(n, dtype=np.float64)
    buf = np.empty(med_window, dtype=np.float64)
    hist_cnt = 0

    cur_cash_day = -999999999
    cur_cash_cnt = 0
    cur_ch = -1e18
    cur_cl = 1e18

    has_last = False
    froz_h = np.nan
    froz_l = np.nan
    froz_rng = np.nan
    froz_med = np.nan
    froz_nr4 = False
    froz_nr7 = False

    for i in range(n):
        d = day_id[i]
        hr = o_hr[i]
        hr_f = float(hr)

        is_lunch = has_lunch and (tf_min <= 60) and (hr == lunch_hr)
        if tf_min <= 60:
            in_cash_span = (hr >= open_hr) and (hr < close_hr)
        else:
            in_cash_span = (hr_f < close_f) and ((hr_f + tf_hr) > open_f)
        is_cash = in_cash_span and (not is_lunch)

        # Finalize prior completed cash day ONLY after it ends (new day or >= close_hr)
        if cur_cash_cnt > 0 and ((d != cur_cash_day) or (hr >= close_hr)):
            fin_rng = cur_ch - cur_cl
            if np.isfinite(fin_rng) and fin_rng > 0.0:
                froz_h = cur_ch
                froz_l = cur_cl
                froz_rng = fin_rng
                has_last = True

                # Compare completed cash day strictly against prior completed days
                if hist_cnt >= 3:
                    min3 = hist_rng[hist_cnt - 1]
                    for j in range(hist_cnt - 3, hist_cnt):
                        if hist_rng[j] < min3:
                            min3 = hist_rng[j]
                    froz_nr4 = fin_rng <= min3
                else:
                    froz_nr4 = False

                if hist_cnt >= 6:
                    min6 = hist_rng[hist_cnt - 1]
                    for j in range(hist_cnt - 6, hist_cnt):
                        if hist_rng[j] < min6:
                            min6 = hist_rng[j]
                    froz_nr7 = fin_rng <= min6
                else:
                    froz_nr7 = False

                if hist_cnt >= 3:
                    start = hist_cnt - med_window
                    if start < 0:
                        start = 0
                    cnt = hist_cnt - start
                    for j in range(cnt):
                        buf[j] = hist_rng[start + j]
                    for a in range(1, cnt):
                        key = buf[a]
                        b = a - 1
                        while b >= 0 and buf[b] > key:
                            buf[b + 1] = buf[b]
                            b -= 1
                        buf[b + 1] = key
                    if cnt % 2 == 1:
                        froz_med = buf[cnt // 2]
                    else:
                        froz_med = 0.5 * (buf[cnt // 2 - 1] + buf[cnt // 2])
                else:
                    froz_med = np.nan

                hist_rng[hist_cnt] = fin_rng
                hist_cnt += 1
            cur_cash_cnt = 0

        if is_cash:
            if cur_cash_cnt == 0 or d != cur_cash_day:
                cur_cash_day = d
                cur_ch = h[i]
                cur_cl = l[i]
                cur_cash_cnt = 1
            else:
                if h[i] > cur_ch:
                    cur_ch = h[i]
                if l[i] < cur_cl:
                    cur_cl = l[i]
                cur_cash_cnt += 1

        if has_last:
            last_h[i] = froz_h
            last_l[i] = froz_l
            last_rng[i] = froz_rng
            med_rng[i] = froz_med
            nr4_ok[i] = froz_nr4
            nr7_ok[i] = froz_nr7

    return last_h, last_l, last_rng, med_rng, nr4_ok, nr7_ok


# ==============================================================================
# 3. Low-DOF Parameter Grids (`IX_26..IX_32`, <= 3 Structural Params Each)
# ==============================================================================
def _expand_wave6_grid(
    risk_exits: Tuple[Tuple[int, float, str, float, float, int, int], ...],
    ix_sessions: Tuple[str, ...],
    dir_opts: Tuple[str, ...],
    atr_max: float = 1.95,
    **axes: Any,
) -> List[Dict[str, Any]]:
    """Crosses <= 3 structural axes with `ix_sess`, `dir_mode`, and 3-exit bundle."""
    if len(axes) > 3:
        raise ValueError(f"Wave 6 structural DOF exceeded (> 3): {list(axes.keys())}")
    grid: List[Dict[str, Any]] = []
    for row in cartesian_grid(**axes):
        for ix_sess in ix_sessions:
            for dm in dir_opts:
                for loss_cd, adv_cut, ex_m, sl_m, tp_m, mh, rf in risk_exits:
                    grid.append({
                        **row,
                        "ix_sess": str(ix_sess),
                        "dir_mode": str(dm),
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


def build_wave6_family_grid(
    family: str,
    symbol: str = "SPXUSD",
    dir_modes: Optional[Sequence[str]] = None,
) -> List[Dict[str, Any]]:
    """
    Builds low-DOF (`<= 3` structural parameters each + standardized 3-exit set)
    parameter grids for `IX_26..IX_32`.
    """
    _ism().validate_index_symbol(symbol)
    fam = _validate_wave6_family(family)
    dm_override = _normalize_dir_modes(dir_modes) if dir_modes else None

    if fam == "IX_26":
        # 2 * 2 * 2 * 2 * 2 * 3 = 96 configs (3 structural params)
        return _expand_wave6_grid(
            _W6_STD_RISK_EXITS,
            ix_sessions=("cash_full", "all"),
            dir_opts=dm_override or ("both", "long_only"),
            atr_max=1.95,
            mode=("mon_tue_pb", "midweek_drift"),
            pull_atr=(0.35, 0.75),
            htf_flt=("guard", "strict"),
        )

    if fam == "IX_27":
        # 2 * 2 * 2 * 2 * 3 * 3 = 144 configs (3 structural params)
        return _expand_wave6_grid(
            _W6_STD_RISK_EXITS,
            ix_sessions=("cash_open", "cash_full"),
            dir_opts=dm_override or _VALID_DIR_MODES,
            atr_max=1.95,
            gap_th=(0.25, 0.55),
            adx_chop=(20.0, 26.0),
            er_trend=(0.28, 0.38),
        )

    if fam == "IX_28":
        # 2 * 2 * 2 * 3 * 1 * 3 = 72 configs (3 structural params, long_only panic buying)
        return _expand_wave6_grid(
            _W6_STD_RISK_EXITS,
            ix_sessions=("cash_open", "cash_full", "all"),
            dir_opts=dm_override or ("long_only",),
            atr_max=2.35,
            rsi_p=_IX28_RSI_PERIODS,
            flush_th=("mod", "deep"),
            reg_flt=("guard", "d1_bull"),
        )

    if fam == "IX_29":
        # 2 * 2 * 2 * 2 * 3 * 3 = 144 configs (3 structural params)
        return _expand_wave6_grid(
            _W6_STD_RISK_EXITS,
            ix_sessions=("cash_open", "cash_full"),
            dir_opts=dm_override or _VALID_DIR_MODES,
            atr_max=1.95,
            comp_k=(0.90, 1.25),
            brk_buf=(0.0, 0.15),
            htf_flt=("guard", "strict"),
        )

    if fam == "IX_30":
        # 2 * 2 * 2 * 2 * 2 * 3 = 96 configs (3 structural params + wide swing exits)
        return _expand_wave6_grid(
            _W6_SWING_RISK_EXITS,
            ix_sessions=("cash_full", "all"),
            dir_opts=dm_override or ("long_only", "both"),
            atr_max=1.95,
            don_p=_IX30_DON_PERIODS,
            kc_m=_IX30_KC_MULTS,
            adx_min=(14.0, 20.0),
        )

    if fam == "IX_31":
        # 2 * 2 * 2 * 2 * 3 * 3 = 144 configs (3 structural params)
        return _expand_wave6_grid(
            _W6_STD_RISK_EXITS,
            ix_sessions=("cash_open", "cash_full"),
            dir_opts=dm_override or _VALID_DIR_MODES,
            atr_max=1.95,
            nr_mode=("nr4", "nr7"),
            rng_k=(0.95, 0.78),
            htf_flt=("guard", "strict"),
        )

    # IX_32: 2 * 2 * 2 * 2 * 3 * 3 = 144 configs (3 structural params)
    return _expand_wave6_grid(
        _W6_STD_RISK_EXITS,
        ix_sessions=("cash_full", "all"),
        dir_opts=dm_override or _VALID_DIR_MODES,
        atr_max=2.60,
        rv_w=_IX32_RV_WINDOWS,
        vol_mult=(1.35, 1.75),
        climax_rsi=(35.0, 25.0),
    )


# ==============================================================================
# 4. Strictly Causal Indicator Precomputation (`IX_26..IX_32`)
# ==============================================================================
def precompute_wave6_indicators(family: str, ctx: Dict[str, Any]) -> Dict[str, Any]:
    """
    Precomputes strictly causal indicators for `IX_26..IX_32`. Every array is
    prefix-invariant (`ind_cut[k] == ind_full[k][:n_cut]`, `equal_nan=True`).
    """
    fam = _validate_wave6_family(family)
    ism = _ism()
    sym = ism.validate_index_symbol(str(ctx.get("symbol", "SPXUSD")))

    c_raw = ctx.get("c")
    bars_raw = ctx.get("bars")
    if "n" in ctx:
        n_raw = int(ctx["n"])
    elif c_raw is not None:
        n_raw = len(c_raw)
    elif bars_raw is not None:
        n_raw = len(bars_raw)
    else:
        n_raw = 0

    if n_raw == 0:
        empty_f = np.empty(0, dtype=np.float64)
        empty_b = np.zeros(0, dtype=bool)
        empty_i8 = np.empty(0, dtype=np.int8)
        empty_u8 = np.empty(0, dtype=np.uint8)
        ps_val = float(ctx["ps"]) if "ps" in ctx else float(ism.get_index_asset_spec(sym)["pip_size"])
        return {
            "symbol": sym,
            "family": fam,
            "n": 0,
            "tf": int(ctx.get("tf", 180)),
            "ps": ps_val,
            "o": empty_f, "h": empty_f, "l": empty_f, "c": empty_f,
            "bo": empty_f, "bh": empty_f, "bl": empty_f, "bc": empty_f,
            "ao": empty_f, "ah": empty_f, "al": empty_f, "ac": empty_f,
            "sp": empty_f, "atr14": empty_f, "atr14_pips": empty_f,
            "o_hr": empty_i8, "c_hr": empty_i8, "c_dow": empty_i8,
            "fri_close": empty_u8, "week_end": empty_u8,
            "atr_rel": empty_f, "er20": empty_f, "ibs": empty_f, "body_ratio": empty_f,
            "prev_c": empty_f, "prev_h": empty_f, "prev_l": empty_f,
            "h4_adx14": empty_f,
            "h4_bull": empty_b, "h4_bear": empty_b,
            "h4_not_strong_bear": empty_b, "h4_not_strong_bull": empty_b,
            "d1_bull": empty_b, "d1_bear": empty_b,
            "d1_not_runaway_bear": empty_b, "d1_not_runaway_bull": empty_b,
        }

    safe_ctx = _build_safe_ctx(ctx)
    n = int(safe_ctx["n"])

    ind = precompute_family_indicators("TA_03", safe_ctx)
    o, h, l, c = ind["o"], ind["h"], ind["l"], ind["c"]
    ind["family"] = fam
    ind["c_dow"] = np.asarray(safe_ctx["c_dow"], dtype=np.int8)
    if "cm" in safe_ctx:
        ind["cm"] = safe_ctx["cm"]
    for k in ("d1_bull", "d1_bear", "d1_not_runaway_bear", "d1_not_runaway_bull"):
        ind[k] = np.asarray(safe_ctx[k], dtype=bool)

    anchor = ism.INDEX_SESSION_ANCHORS[sym]
    open_hr = int(anchor["open_hr"])
    close_hr = int(anchor["close_hr"])
    lunch_hr = anchor.get("lunch_hr")
    lvl = ism.compute_anchored_session_levels(
        safe_ctx,
        open_hr=open_hr,
        close_hr=close_hr,
        lunch_hr=lunch_hr,
    )
    ind.update(lvl)

    day_id, open_dow, wk_ids = _resolve_causal_day_week_ids(safe_ctx)

    if fam == "IX_26":
        wk_open, mon_o, mon_c, mon_ok, prev_fri_c = _causal_turn_of_week_kernel(
            np.ascontiguousarray(o, dtype=np.float64),
            np.ascontiguousarray(c, dtype=np.float64),
            np.ascontiguousarray(day_id, dtype=np.int64),
            np.ascontiguousarray(open_dow, dtype=np.int8),
            np.ascontiguousarray(wk_ids, dtype=np.int64),
        )
        r3 = ism.causal_wilder_rsi(c, 3)
        ind["ix26_wk_open"] = wk_open
        ind["ix26_mon_o"] = mon_o
        ind["ix26_mon_c"] = mon_c
        ind["ix26_mon_valid"] = mon_ok
        ind["ix26_prev_fri_c"] = prev_fri_c
        ind["ix26_open_dow"] = open_dow
        ind["ix26_e20"] = ema(c, 20)
        ind["ix26_wrsi_3"] = r3
        ind["ix26_pwrsi_3"] = shift_past(r3, 1)

    elif fam == "IX_27":
        ind["ix27_adx14"] = adx(h, l, c, 14)
        er_raw = er(c, 16)
        ind["ix27_er16"] = np.where(np.isfinite(shift_past(c, 16)), er_raw, np.nan)
        ind["ix27_e16"] = ema(c, 16)

    elif fam == "IX_28":
        e20 = ema(c, 20)
        z20 = zscore(c, 20)
        ind["ix28_e20"] = e20
        ind["ix28_z20"] = z20
        o_c = np.ascontiguousarray(o, dtype=np.float64)
        h_c = np.ascontiguousarray(h, dtype=np.float64)
        l_c = np.ascontiguousarray(l, dtype=np.float64)
        c_c = np.ascontiguousarray(c, dtype=np.float64)
        a_c = np.ascontiguousarray(ind["atr14"], dtype=np.float64)
        ibs_c = np.ascontiguousarray(ind["ibs"], dtype=np.float64)
        e20_c = np.ascontiguousarray(e20, dtype=np.float64)
        z20_c = np.ascontiguousarray(z20, dtype=np.float64)
        for rp in _IX28_RSI_PERIODS:
            wrsi = ism.causal_wilder_rsi(c, rp)
            wrsi_c = np.ascontiguousarray(wrsi, dtype=np.float64)
            ind[f"ix28_wrsi_{rp}"] = wrsi
            for fkey, (r_th, z_th) in _IX28_FLUSH_PRESETS.items():
                ind[f"ix28_dd_{rp}_{fkey}"] = _causal_double_dip_kernel(
                    o_c, h_c, l_c, c_c, a_c, ibs_c, e20_c, wrsi_c, z20_c,
                    float(r_th), float(z_th), 16,
                )

    elif fam == "IX_29":
        ind["ix29_med_on_rng"] = _causal_overnight_median_kernel(
            np.ascontiguousarray(ind["on_h"], dtype=np.float64),
            np.ascontiguousarray(ind["on_l"], dtype=np.float64),
            np.ascontiguousarray(ind["on_ok"], dtype=np.bool_),
            np.ascontiguousarray(day_id, dtype=np.int64),
            14,
            3,
        )
        ind["ix29_e16"] = ema(c, 16)

    elif fam == "IX_30":
        ind["ix30_adx14"] = adx(h, l, c, 14)
        ind["ix30_e50"] = ema(c, 50)
        for dp in _IX30_DON_PERIODS:
            dh, dl = donchian_prev(h, l, dp)
            ind[f"ix30_dmid_{dp}"] = 0.5 * (dh + dl)
        for km in _IX30_KC_MULTS:
            ktag = f"{km:.1f}"
            kc_mid, kc_up, kc_dn = keltner(h, l, c, ema_p=21, atr_p=14, mult=float(km))
            ind[f"ix30_kmid_{ktag}"] = kc_mid
            ind[f"ix30_pkmid_{ktag}"] = shift_past(kc_mid, 1)
            ind[f"ix30_kmid3_{ktag}"] = shift_past(kc_mid, 3)
            ind[f"ix30_kup_{ktag}"] = kc_up
            ind[f"ix30_kdn_{ktag}"] = kc_dn

    elif fam == "IX_31":
        l_hr = -1 if lunch_hr is None else int(lunch_hr)
        lc_h, lc_l, lc_rng, med_rng, nr4_ok, nr7_ok = _causal_prior_cash_nr_kernel(
            np.ascontiguousarray(h, dtype=np.float64),
            np.ascontiguousarray(l, dtype=np.float64),
            np.ascontiguousarray(ind["o_hr"], dtype=np.int32),
            np.ascontiguousarray(day_id, dtype=np.int64),
            open_hr,
            close_hr,
            l_hr,
            int(safe_ctx["tf"]),
            14,
        )
        ind["ix31_last_cash_h"] = lc_h
        ind["ix31_last_cash_l"] = lc_l
        ind["ix31_last_cash_rng"] = lc_rng
        ind["ix31_med_cash_rng"] = med_rng
        ind["ix31_nr4_ok"] = nr4_ok
        ind["ix31_nr7_ok"] = nr7_ok
        ind["ix31_e16"] = ema(c, 16)

    elif fam == "IX_32":
        r1 = causal_log_return(c, 1)
        r2 = r1 * r1
        rv_slow_var = sma(r2, 48)
        rv_slow = np.where(np.isfinite(rv_slow_var), np.sqrt(np.maximum(rv_slow_var, 0.0)), np.nan)
        ind["ix32_rv_slow"] = rv_slow
        for rw in _IX32_RV_WINDOWS:
            rv_fast_var = sma(r2, rw)
            rv_fast = np.where(np.isfinite(rv_fast_var), np.sqrt(np.maximum(rv_fast_var, 0.0)), np.nan)
            rv_rat = np.where(
                np.isfinite(rv_fast) & np.isfinite(rv_slow) & (rv_slow > 1e-12),
                rv_fast / np.maximum(rv_slow, 1e-12),
                np.nan,
            )
            ind[f"ix32_rvrat_{rw}"] = rv_rat
            ind[f"ix32_prvrat_{rw}"] = shift_past(rv_rat, 1)
            ind[f"ix32_prvpeak_{rw}"] = shift_past(rolling_max(rv_rat, 6), 1)

        if "h4_ema50" in safe_ctx and safe_ctx["h4_ema50"] is not None and len(safe_ctx["h4_ema50"]) == n:
            h4_e50 = np.asarray(safe_ctx["h4_ema50"], dtype=np.float64)
        else:
            span_eq = max(20, min(200, int(round(50.0 * 240.0 / max(int(safe_ctx["tf"]), 15)))))
            h4_e50 = ema(c, span_eq)
        ind["ix32_h4_e50"] = h4_e50
        _, dl10 = donchian_prev(h, l, 10)
        ind["ix32_dl10"] = dl10
        ind["ix32_e10"] = ema(c, 10)
        ind["ix32_e20"] = ema(c, 20)
        wrsi3 = ism.causal_wilder_rsi(c, 3)
        ind["ix32_wrsi_3"] = wrsi3
        ind["ix32_pwrsi_3"] = shift_past(wrsi3, 1)

    return ind


# ==============================================================================
# 5. Strictly Causal Signal Generators (`IX_26..IX_32`)
# ==============================================================================
def _signals_ix26(
    ind: Dict[str, Any], params: Dict[str, Any], base: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    ism = _ism()
    o, l, h, c, ibs = ind["o"], ind["l"], ind["h"], ind["c"], ind["ibs"]
    atr14 = ind["atr14"]
    wk_open = ind["ix26_wk_open"]
    mon_o, mon_c, mon_ok = ind["ix26_mon_o"], ind["ix26_mon_c"], ind["ix26_mon_valid"]
    prev_fri_c = ind["ix26_prev_fri_c"]
    open_dow = ind["ix26_open_dow"]
    e20 = ind["ix26_e20"]
    r3, pr3 = ind["ix26_wrsi_3"], ind["ix26_pwrsi_3"]

    sym = str(ind.get("symbol", "SPXUSD")).upper()
    tf_min = int(ind["tf"])
    sess_key = str(params.get("ix_sess", params.get("sess", "cash_full")))
    sess_ok = ism.index_session_mask(ind["o_hr"], sym, sess_key, tf_min)

    mode = str(params.get("mode", "mon_tue_pb"))
    pull_atr = float(params.get("pull_atr", 0.35))
    strict_htf = str(params.get("htf_flt", "guard")) == "strict"

    htf_l = (ind["h4_bull"] & ind["d1_bull"]) if strict_htf else (ind["h4_not_strong_bear"] & ind["d1_not_runaway_bear"])
    htf_s = (ind["h4_bear"] & ind["d1_bear"]) if strict_htf else (ind["h4_not_strong_bull"] & ind["d1_not_runaway_bull"])

    atr_safe = np.maximum(atr14, 1e-12)
    rsi_ok = np.isfinite(r3) & np.isfinite(pr3) & np.isfinite(e20)

    if mode == "midweek_drift":
        midweek = (open_dow == 1) | (open_dow == 2) | (open_dow == 3)
        mon_ret_atr = (mon_c - mon_o) / atr_safe
        wk_disp_atr = (c - wk_open) / atr_safe
        setup_l = (mon_ok & np.isfinite(mon_ret_atr) & (mon_ret_atr <= -pull_atr)) | (
            np.isfinite(wk_disp_atr) & (l < wk_open - 0.5 * pull_atr * atr14)
        )
        setup_s = (mon_ok & np.isfinite(mon_ret_atr) & (mon_ret_atr >= pull_atr)) | (
            np.isfinite(wk_disp_atr) & (h > wk_open + 0.5 * pull_atr * atr14)
        )
        sig_l = (
            base & sess_ok & rsi_ok & midweek & setup_l & htf_l
            & np.isfinite(wk_open) & (c > e20) & (c > o) & (ibs >= 0.54) & (r3 > pr3)
        )
        sig_s = (
            base & sess_ok & rsi_ok & midweek & setup_s & htf_s
            & np.isfinite(wk_open) & (c < e20) & (c < o) & (ibs <= 0.46) & (r3 < pr3)
        )
        el = (np.isfinite(e20) & (c < e20)).astype(np.uint8)
        exs = (np.isfinite(e20) & (c > e20)).astype(np.uint8)
    else:
        mon_tue = (open_dow == 0) | (open_dow == 1) | (open_dow == 6)
        anchor_px = np.where(np.isfinite(prev_fri_c), prev_fri_c, wk_open)
        disp_atr = (c - anchor_px) / atr_safe
        sig_l = (
            base & sess_ok & rsi_ok & mon_tue & htf_l
            & np.isfinite(anchor_px)
            & (disp_atr <= -pull_atr)
            & (pr3 <= 38.0) & (r3 > pr3)
            & (c > o) & (ibs >= 0.54)
        )
        sig_s = (
            base & sess_ok & rsi_ok & mon_tue & htf_s
            & np.isfinite(anchor_px)
            & (disp_atr >= pull_atr)
            & (pr3 >= 62.0) & (r3 < pr3)
            & (c < o) & (ibs <= 0.46)
        )
        el = ((np.isfinite(e20) & (c >= e20)) | (np.isfinite(r3) & (r3 >= 72.0))).astype(np.uint8)
        exs = ((np.isfinite(e20) & (c <= e20)) | (np.isfinite(r3) & (r3 <= 28.0))).astype(np.uint8)

    return sig_l, sig_s, el, exs


def _signals_ix27(
    ind: Dict[str, Any], params: Dict[str, Any], base: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    ism = _ism()
    o, c, ibs, br = ind["o"], ind["c"], ind["ibs"], ind["body_ratio"]
    atr14 = ind["atr14"]
    adx14, er16, e16 = ind["ix27_adx14"], ind["ix27_er16"], ind["ix27_e16"]
    p_cc, p_ok, c_open = ind["prev_cash_c"], ind["prev_cash_valid"], ind["cash_day_open"]

    sym = str(ind.get("symbol", "SPXUSD")).upper()
    tf_min = int(ind["tf"])
    sess_key = str(params.get("ix_sess", params.get("sess", "cash_open")))
    sess_ok = ism.index_session_mask(ind["o_hr"], sym, sess_key, tf_min)

    gap_th = float(params.get("gap_th", 0.25))
    adx_chop = float(params.get("adx_chop", 24.0))
    er_trend = float(params.get("er_trend", 0.30))

    gap_atr = (c_open - p_cc) / np.maximum(atr14, 1e-12)
    valid_gap = (
        p_ok & ind["is_cash"] & np.isfinite(c_open) & np.isfinite(p_cc) & np.isfinite(gap_atr)
    )
    reg_ok = np.isfinite(adx14) & np.isfinite(er16)
    chop_reg = reg_ok & (adx14 <= adx_chop) & (er16 < er_trend)
    trend_reg = reg_ok & (er16 >= er_trend)

    fade_l = (
        valid_gap & chop_reg & (gap_atr <= -gap_th) & (gap_atr >= -2.50)
        & (c < p_cc) & (c > o) & (ibs >= 0.54)
        & ind["h4_not_strong_bear"] & ind["d1_not_runaway_bear"]
    )
    fade_s = (
        valid_gap & chop_reg & (gap_atr >= gap_th) & (gap_atr <= 2.50)
        & (c > p_cc) & (c < o) & (ibs <= 0.46)
        & ind["h4_not_strong_bull"] & ind["d1_not_runaway_bull"]
    )

    go_l = (
        valid_gap & trend_reg & (gap_atr >= gap_th)
        & (c > c_open) & (c > p_cc) & (c > o) & (ibs >= 0.55) & (br >= 0.35)
        & ind["h4_bull"]
    )
    go_s = (
        valid_gap & trend_reg & (gap_atr <= -gap_th)
        & (c < c_open) & (c < p_cc) & (c < o) & (ibs <= 0.45) & (br >= 0.35)
        & ind["h4_bear"]
    )

    sig_l = base & sess_ok & (fade_l | go_l)
    sig_s = base & sess_ok & (fade_s | go_s)

    el_fade = np.isfinite(p_cc) & (c >= p_cc)
    exs_fade = np.isfinite(p_cc) & (c <= p_cc)
    el_go = np.isfinite(e16) & (c < e16)
    exs_go = np.isfinite(e16) & (c > e16)
    el = np.where(trend_reg, el_go, el_fade).astype(np.uint8)
    exs = np.where(trend_reg, exs_go, exs_fade).astype(np.uint8)
    return sig_l, sig_s, el, exs


def _signals_ix28(
    ind: Dict[str, Any], params: Dict[str, Any], base: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    ism = _ism()
    c = ind["c"]
    e20 = ind["ix28_e20"]
    sym = str(ind.get("symbol", "SPXUSD")).upper()
    tf_min = int(ind["tf"])
    sess_key = str(params.get("ix_sess", params.get("sess", "cash_full")))
    sess_ok = ism.index_session_mask(ind["o_hr"], sym, sess_key, tf_min)

    rp = int(params.get("rsi_p", 3))
    fkey = str(params.get("flush_th", "mod"))
    reg_flt = str(params.get("reg_flt", "guard"))

    wrsi = ind.get(f"ix28_wrsi_{rp}")
    if wrsi is None:
        wrsi = ism.causal_wilder_rsi(c, rp)
    dd_key = f"ix28_dd_{rp}_{fkey}"
    if dd_key in ind:
        dd_ok = ind[dd_key]
    else:
        r_th, z_th = _IX28_FLUSH_PRESETS.get(fkey, (32.0, 1.10))
        dd_ok = _causal_double_dip_kernel(
            np.ascontiguousarray(ind["o"], dtype=np.float64),
            np.ascontiguousarray(ind["h"], dtype=np.float64),
            np.ascontiguousarray(ind["l"], dtype=np.float64),
            np.ascontiguousarray(c, dtype=np.float64),
            np.ascontiguousarray(ind["atr14"], dtype=np.float64),
            np.ascontiguousarray(ind["ibs"], dtype=np.float64),
            np.ascontiguousarray(e20, dtype=np.float64),
            np.ascontiguousarray(wrsi, dtype=np.float64),
            np.ascontiguousarray(ind["ix28_z20"], dtype=np.float64),
            float(r_th),
            float(z_th),
            16,
        )

    if reg_flt == "d1_bull":
        trend_guard = ind["d1_bull"] & ind["h4_not_strong_bear"]
    else:
        trend_guard = ind["d1_not_runaway_bear"] & ind["h4_not_strong_bear"]

    sig_l = base & sess_ok & dd_ok & trend_guard
    sig_s = np.zeros(len(c), dtype=bool)
    el = ((np.isfinite(e20) & (c >= e20)) | (np.isfinite(wrsi) & (wrsi >= 72.0))).astype(np.uint8)
    exs = np.zeros(len(c), dtype=np.uint8)
    return sig_l, sig_s, el, exs


def _signals_ix29(
    ind: Dict[str, Any], params: Dict[str, Any], base: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    ism = _ism()
    o, c, ibs, pc = ind["o"], ind["c"], ind["ibs"], ind["prev_c"]
    atr14, br = ind["atr14"], ind["body_ratio"]
    on_h, on_l, on_ok = ind["on_h"], ind["on_l"], ind["on_ok"]
    med_on_rng, e16 = ind["ix29_med_on_rng"], ind["ix29_e16"]

    sym = str(ind.get("symbol", "SPXUSD")).upper()
    tf_min = int(ind["tf"])
    sess_key = str(params.get("ix_sess", params.get("sess", "cash_open")))
    sess_ok = ism.index_session_mask(ind["o_hr"], sym, sess_key, tf_min)

    comp_k = float(params.get("comp_k", 1.15))
    brk_buf = float(params.get("brk_buf", 0.0))
    strict_htf = str(params.get("htf_flt", "guard")) == "strict"

    on_rng = on_h - on_l
    comp_ok = (
        on_ok
        & ind["is_cash"]
        & np.isfinite(on_rng)
        & np.isfinite(med_on_rng)
        & (med_on_rng > 0.0)
        & (on_rng >= 0.15 * atr14)
        & (on_rng <= comp_k * med_on_rng)
    )
    up_lvl = on_h + brk_buf * atr14
    dn_lvl = on_l - brk_buf * atr14

    htf_l = (ind["h4_bull"] & ind["d1_bull"]) if strict_htf else (ind["h4_not_strong_bear"] & ind["d1_not_runaway_bear"])
    htf_s = (ind["h4_bear"] & ind["d1_bear"]) if strict_htf else (ind["h4_not_strong_bull"] & ind["d1_not_runaway_bull"])

    sig_l = (
        base & sess_ok & comp_ok & htf_l
        & np.isfinite(pc) & (pc <= up_lvl) & (c > up_lvl)
        & (c > o) & (ibs >= 0.55) & (br >= 0.35)
    )
    sig_s = (
        base & sess_ok & comp_ok & htf_s
        & np.isfinite(pc) & (pc >= dn_lvl) & (c < dn_lvl)
        & (c < o) & (ibs <= 0.45) & (br >= 0.35)
    )
    el = (np.isfinite(e16) & (c < e16)).astype(np.uint8)
    exs = (np.isfinite(e16) & (c > e16)).astype(np.uint8)
    return sig_l, sig_s, el, exs


def _signals_ix30(
    ind: Dict[str, Any], params: Dict[str, Any], base: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    ism = _ism()
    o, h, l, c, ibs = ind["o"], ind["h"], ind["l"], ind["c"], ind["ibs"]
    ph, pl, pc = ind["prev_h"], ind["prev_l"], ind["prev_c"]
    atr14, br = ind["atr14"], ind["body_ratio"]
    adx14, e50 = ind["ix30_adx14"], ind["ix30_e50"]

    sym = str(ind.get("symbol", "SPXUSD")).upper()
    tf_min = int(ind["tf"])
    sess_key = str(params.get("ix_sess", params.get("sess", "cash_full")))
    sess_ok = ism.index_session_mask(ind["o_hr"], sym, sess_key, tf_min)

    dp = int(params.get("don_p", 20))
    km = float(params.get("kc_m", 1.5))
    adx_min = float(params.get("adx_min", 14.0))

    don_mid = ind.get(f"ix30_dmid_{dp}")
    if don_mid is None:
        dh, dl = donchian_prev(h, l, dp)
        don_mid = 0.5 * (dh + dl)

    ktag = f"{km:.1f}"
    if f"ix30_kmid_{ktag}" in ind:
        kmid = ind[f"ix30_kmid_{ktag}"]
        pkmid = ind[f"ix30_pkmid_{ktag}"]
        kmid3 = ind[f"ix30_kmid3_{ktag}"]
        kup = ind[f"ix30_kup_{ktag}"]
        kdn = ind[f"ix30_kdn_{ktag}"]
    else:
        kmid, kup, kdn = keltner(h, l, c, ema_p=21, atr_p=14, mult=km)
        pkmid = shift_past(kmid, 1)
        kmid3 = shift_past(kmid, 3)

    ok_vals = (
        np.isfinite(kmid) & np.isfinite(pkmid) & np.isfinite(kmid3)
        & np.isfinite(kup) & np.isfinite(kdn) & np.isfinite(don_mid)
        & np.isfinite(e50) & np.isfinite(adx14) & (adx14 >= adx_min)
    )

    pb_touch_l = (l <= kmid + 0.15 * atr14) | (np.isfinite(pl) & (pl <= pkmid + 0.15 * atr14))
    pb_touch_s = (h >= kmid - 0.15 * atr14) | (np.isfinite(ph) & (ph >= pkmid - 0.15 * atr14))
    low_turn_l = (np.isfinite(pc) & (pc <= pkmid)) | (l <= kmid + 0.10 * atr14)
    low_turn_s = (np.isfinite(pc) & (pc >= pkmid)) | (h >= kmid - 0.10 * atr14)

    sig_l = (
        base & sess_ok & ok_vals
        & ind["d1_bull"] & ind["h4_bull"]
        & (kmid > kmid3) & (c > e50) & (c > don_mid - 0.25 * atr14)
        & pb_touch_l & low_turn_l & (l >= kdn - 0.25 * atr14) & (c > kmid)
        & (c > o) & (ibs >= 0.54) & (br >= 0.25)
    )
    sig_s = (
        base & sess_ok & ok_vals
        & ind["d1_bear"] & ind["h4_bear"]
        & (kmid < kmid3) & (c < e50) & (c < don_mid + 0.25 * atr14)
        & pb_touch_s & low_turn_s & (h <= kup + 0.25 * atr14) & (c < kmid)
        & (c < o) & (ibs <= 0.46) & (br >= 0.25)
    )

    el = ((np.isfinite(kdn) & (c < kdn)) | (np.isfinite(don_mid) & np.isfinite(kmid) & (c < don_mid) & (c < kmid))).astype(np.uint8)
    exs = ((np.isfinite(kup) & (c > kup)) | (np.isfinite(don_mid) & np.isfinite(kmid) & (c > don_mid) & (c > kmid))).astype(np.uint8)
    return sig_l, sig_s, el, exs


def _signals_ix31(
    ind: Dict[str, Any], params: Dict[str, Any], base: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    ism = _ism()
    o, c, ibs, pc = ind["o"], ind["c"], ind["ibs"], ind["prev_c"]
    br = ind["body_ratio"]
    lc_h, lc_l = ind["ix31_last_cash_h"], ind["ix31_last_cash_l"]
    lc_rng, med_rng = ind["ix31_last_cash_rng"], ind["ix31_med_cash_rng"]
    nr4_ok, nr7_ok = ind["ix31_nr4_ok"], ind["ix31_nr7_ok"]
    e16 = ind["ix31_e16"]

    sym = str(ind.get("symbol", "SPXUSD")).upper()
    tf_min = int(ind["tf"])
    sess_key = str(params.get("ix_sess", params.get("sess", "cash_open")))
    sess_ok = ism.index_session_mask(ind["o_hr"], sym, sess_key, tf_min)

    nr_mode = str(params.get("nr_mode", "nr4"))
    rng_k = float(params.get("rng_k", 0.95))
    strict_htf = str(params.get("htf_flt", "guard")) == "strict"

    nr_flag = nr7_ok if nr_mode == "nr7" else nr4_ok
    comp_ok = (
        ind["is_cash"]
        & nr_flag
        & np.isfinite(lc_h) & np.isfinite(lc_l)
        & np.isfinite(lc_rng) & np.isfinite(med_rng) & (med_rng > 0.0)
        & (lc_rng < rng_k * med_rng)
    )
    htf_l = (ind["h4_bull"] & ind["d1_bull"]) if strict_htf else (ind["h4_not_strong_bear"] & ind["d1_not_runaway_bear"])
    htf_s = (ind["h4_bear"] & ind["d1_bear"]) if strict_htf else (ind["h4_not_strong_bull"] & ind["d1_not_runaway_bull"])

    sig_l = (
        base & sess_ok & comp_ok & htf_l
        & np.isfinite(pc) & (pc <= lc_h) & (c > lc_h)
        & (c > o) & (ibs >= 0.54) & (br >= 0.35)
    )
    sig_s = (
        base & sess_ok & comp_ok & htf_s
        & np.isfinite(pc) & (pc >= lc_l) & (c < lc_l)
        & (c < o) & (ibs <= 0.46) & (br >= 0.35)
    )
    el = (np.isfinite(e16) & (c < e16)).astype(np.uint8)
    exs = (np.isfinite(e16) & (c > e16)).astype(np.uint8)
    return sig_l, sig_s, el, exs


def _signals_ix32(
    ind: Dict[str, Any], params: Dict[str, Any], base: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    ism = _ism()
    o, h, l, c, ibs = ind["o"], ind["h"], ind["l"], ind["c"], ind["ibs"]
    ph, pl, pc = ind["prev_h"], ind["prev_l"], ind["prev_c"]
    br = ind["body_ratio"]
    h4_e50, dl10 = ind["ix32_h4_e50"], ind["ix32_dl10"]
    e10, e20 = ind["ix32_e10"], ind["ix32_e20"]
    r3, pr3 = ind["ix32_wrsi_3"], ind["ix32_pwrsi_3"]

    sym = str(ind.get("symbol", "SPXUSD")).upper()
    tf_min = int(ind["tf"])
    sess_key = str(params.get("ix_sess", params.get("sess", "cash_full")))
    sess_ok = ism.index_session_mask(ind["o_hr"], sym, sess_key, tf_min)

    rw = int(params.get("rv_w", 4))
    vol_mult = float(params.get("vol_mult", 1.35))
    climax_rsi = float(params.get("climax_rsi", 35.0))

    if f"ix32_rvrat_{rw}" in ind:
        rv_rat = ind[f"ix32_rvrat_{rw}"]
        prv_rat = ind[f"ix32_prvrat_{rw}"]
        prv_peak = ind[f"ix32_prvpeak_{rw}"]
    else:
        r1 = causal_log_return(c, 1)
        rv_slow = ind["ix32_rv_slow"]
        rv_fast_var = sma(r1 * r1, rw)
        rv_fast = np.where(np.isfinite(rv_fast_var), np.sqrt(np.maximum(rv_fast_var, 0.0)), np.nan)
        rv_rat = np.where(
            np.isfinite(rv_fast) & np.isfinite(rv_slow) & (rv_slow > 1e-12),
            rv_fast / np.maximum(rv_slow, 1e-12),
            np.nan,
        )
        prv_rat = shift_past(rv_rat, 1)
        prv_peak = shift_past(rolling_max(rv_rat, 6), 1)

    vol_ok = np.isfinite(rv_rat) & np.isfinite(prv_rat) & np.isfinite(prv_peak) & np.isfinite(e20) & np.isfinite(e10)
    rsi_ok = np.isfinite(r3) & np.isfinite(pr3)

    # Crash vol spike breakdown short below H4 EMA50
    brk_dn = (
        (np.isfinite(dl10) & np.isfinite(pc) & (pc >= dl10) & (c < dl10))
        | (np.isfinite(pl) & (c < e20) & (c < pl))
    )
    sig_s = (
        base & sess_ok & vol_ok
        & (rv_rat >= vol_mult)
        & np.isfinite(h4_e50) & (c < h4_e50) & ind["h4_bear"]
        & brk_dn & (c < o) & (ibs <= 0.45) & (br >= 0.35)
    )

    # V-recovery reclaim long after vol climax
    climax_seen = (prv_peak >= vol_mult) | (rv_rat >= vol_mult)
    vol_inflect = (rv_rat < prv_rat) | (pr3 <= climax_rsi)
    stretched = (np.isfinite(pc) & (pc < e20)) | (l < e20)
    reclaim = (np.isfinite(ph) & (c > ph)) | (c >= e10)
    sig_l = (
        base & sess_ok & vol_ok & rsi_ok
        & climax_seen & vol_inflect & stretched & reclaim
        & (c > o) & (ibs >= 0.56) & (br >= 0.35) & (r3 > pr3)
        & ind["d1_not_runaway_bear"]
    )

    el = (np.isfinite(e10) & (c < e10)).astype(np.uint8)
    exs = (np.isfinite(e20) & (c > e20)).astype(np.uint8)
    return sig_l, sig_s, el, exs


_WAVE6_SIGNAL_MAP: Dict[
    str,
    Callable[
        [Dict[str, Any], Dict[str, Any], np.ndarray],
        Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    ],
] = {
    "IX_26": _signals_ix26,
    "IX_27": _signals_ix27,
    "IX_28": _signals_ix28,
    "IX_29": _signals_ix29,
    "IX_30": _signals_ix30,
    "IX_31": _signals_ix31,
    "IX_32": _signals_ix32,
}


def compute_wave6_raw_entries(
    family: str,
    ind: Dict[str, Any],
    params: Dict[str, Any],
    max_spread: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """
    Computes strictly causal raw entry signals `(es, el, ex_s, cnt)` for `IX_26..IX_32`,
    returning `es` (`int8` in `{-1, 0, 1}`), `el`/`ex_s` (`uint8` in `{0, 1}`),
    and non-zero entry count.
    """
    fam = _validate_wave6_family(family)
    ism = _ism()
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

    default_dm = "long_only" if fam == "IX_28" else "both"
    dir_mode = str(params.get("dir_mode", default_dm)).strip().lower()
    if dir_mode not in _VALID_DIR_MODES:
        raise ValueError(f"Invalid dir_mode={dir_mode!r}; expected {_VALID_DIR_MODES}")

    sp = ind["sp"]
    atr14_p = ind["atr14_pips"]
    default_amax = 2.60 if fam == "IX_32" else (2.35 if fam == "IX_28" else 1.95)
    amax = float(params.get("atr_max", default_amax))
    sl_m_f = float(params.get("sl_m", 1.5))
    base_ok = (
        np.isfinite(atr14_p)
        & (ind["atr_rel"] <= amax)
        & (atr14_p * sl_m_f <= max_sl_p * 1.85)
        & (sp <= float(max_spread))
    )

    sig_l, sig_s, el, ex_s = dispatch_family_signals(
        fam, ind, params, base_ok, _WAVE6_SIGNAL_MAP
    )
    sig_l, sig_s = ism._apply_dir_mode(sig_l, sig_s, dir_mode)

    es = np.zeros(n, dtype=np.int8)
    es[sig_l & ~sig_s] = 1
    es[sig_s & ~sig_l] = -1
    el_u = np.asarray(el, dtype=np.uint8)
    exs_u = np.asarray(ex_s, dtype=np.uint8)
    return es, el_u, exs_u, int(np.count_nonzero(es))


__all__ = [
    "WAVE6_SPECIALIST_FAMILIES",
    "WAVE6_FAMILY_NAMES",
    "build_wave6_family_grid",
    "precompute_wave6_indicators",
    "compute_wave6_raw_entries",
]
