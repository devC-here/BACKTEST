#!/usr/bin/env python3
"""
Wave 7 Adaptive Institutional Equity Index Specialist Families
(`ta_edge_sop/four_frontiers/index_wave7_families.py`)
==============================================================
Strictly-causal plugin exporting 6 low-DOF (`<= 3` structural parameters each +
standardized 3-exit ATR set), prefix-invariant adaptive Equity Index specialist
families (`IX_33..IX_38`) across the 4 allowed global index CFDs (`SPXUSD`,
`UKXGBP`, `FRXEUR`, `HKXHKD`) with zero lookahead:

  - `IX_33`: `CASH_CLOSE_AUCTION_MOMENTUM_FADE` — final cash hours before exchange
             close (per `INDEX_SESSION_ANCHORS`) directional breakout (`mom_brk`)
             or overextended fade (`ext_fade`) with H4/D1 regime guard.
  - `IX_34`: `VOL_TERM_STRUCTURE_BREAKOUT` — `ATR(10) / ATR(50)` volatility
             term-structure regime breakout when short-term vol expands from a
             compressed regime over a Donchian/EMA20 trigger.
  - `IX_35`: `MULTI_TF_TREND_PULLBACK_REVERSION` — H4 & D1 aligned pullback to
             causal fast EMA (`8` / `13`) + bullish/bearish reversal close trigger
             (`both` / `long_only`).
  - `IX_36`: `PRIOR_WEEK_RANGE_EXPANSION_CONT` — breakout/continuation beyond
             strictly completed prior week high/low (`_causal_prior_week_range_kernel`,
             ZERO current-week future range!).
  - `IX_37`: `ASIAN_TO_EU_US_MEAN_REVERSION_PIVOT` — causal completed Asian-session
             range midpoint/pivot mean-reversion during EU/US cash hours via
             `INDEX_SESSION_ANCHORS`.
  - `IX_38`: `ASYMMETRIC_LIQUIDITY_SWEEP_SWING` — sweep below prior swing/day low
             followed by strong close reclaim long (and asymmetric breakdown short
             below reference low when `dir_mode` is `"both"` or `"short_only"`).

Note: Lazy-imports `index_specialist_miner` inside `_ism()` so
`index_specialist_miner` can import this plugin at top level without circular imports.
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

from ta_edge_sop.four_frontiers.index_wave4_families import (  # noqa: E402
    compute_causal_swing_fractals,
)
from ta_edge_sop.four_frontiers.index_wave5_families import (  # noqa: E402
    _build_safe_ctx,
    _normalize_dir_modes,
)
from ta_edge_sop.four_frontiers.index_wave6_families import (  # noqa: E402
    _resolve_causal_day_week_ids,
)
from ta_edge_sop.intraday_families_10yr import precompute_family_indicators  # noqa: E402
from ta_edge_sop.lib import (  # noqa: E402
    cartesian_grid,
    dispatch_family_signals,
    shift_past,
)
from ta_edge_sop.ta_core import (  # noqa: E402
    atr,
    donchian_prev,
    ema,
    rolling_min,
)


# ==============================================================================
# 1. Required Plugin Exports & Constants
# ==============================================================================
WAVE7_SPECIALIST_FAMILIES: Tuple[str, ...] = (
    "IX_33",
    "IX_34",
    "IX_35",
    "IX_36",
    "IX_37",
    "IX_38",
)

WAVE7_FAMILY_NAMES: Dict[str, str] = {
    "IX_33": "CASH_CLOSE_AUCTION_MOMENTUM_FADE",
    "IX_34": "VOL_TERM_STRUCTURE_BREAKOUT",
    "IX_35": "MULTI_TF_TREND_PULLBACK_REVERSION",
    "IX_36": "PRIOR_WEEK_RANGE_EXPANSION_CONT",
    "IX_37": "ASIAN_TO_EU_US_MEAN_REVERSION_PIVOT",
    "IX_38": "ASYMMETRIC_LIQUIDITY_SWEEP_SWING",
}

_VALID_DIR_MODES: Tuple[str, ...] = ("both", "long_only", "short_only")

# Standardized 3-exit sets covering loss_cd in (0, 3, 5), adv_cut in (0.0, 0.75),
# indicator exit, ATR break-even ratchet, and ATR chandelier trailing stop.
_W7_STD_RISK_EXITS: Tuple[Tuple[int, float, str, float, float, int, int], ...] = (
    (0, 0.0, "ind_exit", 1.5, 3.2, 20, 0),
    (3, 0.75, "be_ratchet", 1.6, 3.6, 26, -1),
    (5, 0.75, "chandelier_15", 1.7, 4.0, 30, -1),
)

# Close-auction entries execute near cash close; roll_flat=0 prevents immediate rollover cut.
_W7_CLOSE_RISK_EXITS: Tuple[Tuple[int, float, str, float, float, int, int], ...] = (
    (0, 0.0, "ind_exit", 1.4, 3.0, 16, 0),
    (3, 0.75, "be_ratchet", 1.5, 3.4, 20, 0),
    (5, 0.75, "chandelier_15", 1.6, 3.8, 24, 0),
)

_W7_SWING_RISK_EXITS: Tuple[Tuple[int, float, str, float, float, int, int], ...] = (
    (0, 0.0, "ind_exit", 1.8, 4.2, 36, -1),
    (3, 0.75, "be_ratchet", 2.0, 4.6, 42, -1),
    (5, 0.75, "chandelier_22", 2.2, 5.2, 48, -1),
)

_IX34_DON_PERIODS: Tuple[int, ...] = (12, 20)
_IX35_EMA_PERIODS: Tuple[int, ...] = (8, 13)


def _ism():
    """Lazy accessor for `index_specialist_miner` to prevent circular imports."""
    from ta_edge_sop.four_frontiers import index_specialist_miner as ism

    return ism


def _validate_wave7_family(family: str) -> str:
    fam = str(family).strip().upper()
    if fam not in WAVE7_SPECIALIST_FAMILIES:
        raise ValueError(
            f"Unsupported Wave 7 family {family!r}; expected {WAVE7_SPECIALIST_FAMILIES}"
        )
    return fam


# ==============================================================================
# 2. Strictly Causal Wave 7 Quantitative Kernels
# ==============================================================================
@njit(cache=True)
def _causal_prior_week_range_kernel(
    o: np.ndarray,
    h: np.ndarray,
    l: np.ndarray,
    c: np.ndarray,
    wk_ids: np.ndarray,
    min_wk_bars: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Streams OHLC bar-by-bar and latches strictly COMPLETED prior trading week
    `(prev_wk_h, prev_wk_l, prev_wk_c, prev_wk_rng, prev_wk_valid, wk_open)`
    only when `wk_ids[i]` advances onto a new week. Current-week high/low are
    NEVER exposed in the current week (ZERO current-week future range).
    """
    n = len(c)
    prev_wk_h = np.full(n, np.nan, dtype=np.float64)
    prev_wk_l = np.full(n, np.nan, dtype=np.float64)
    prev_wk_c = np.full(n, np.nan, dtype=np.float64)
    prev_wk_rng = np.full(n, np.nan, dtype=np.float64)
    prev_wk_valid = np.zeros(n, dtype=np.bool_)
    wk_open = np.full(n, np.nan, dtype=np.float64)
    if n == 0:
        return prev_wk_h, prev_wk_l, prev_wk_c, prev_wk_rng, prev_wk_valid, wk_open

    has_prev = False
    p_wh = np.nan
    p_wl = np.nan
    p_wc = np.nan
    p_wrng = np.nan

    cur_wk = wk_ids[0]
    cur_wo = o[0]
    cur_wh = h[0]
    cur_wl = l[0]
    cur_wc = c[0]
    cur_cnt = 1
    wk_open[0] = cur_wo

    for i in range(1, n):
        wk = wk_ids[i]
        if wk != cur_wk:
            rng_fin = cur_wh - cur_wl
            if (
                cur_cnt >= min_wk_bars
                and np.isfinite(cur_wh)
                and np.isfinite(cur_wl)
                and np.isfinite(rng_fin)
                and rng_fin > 0.0
            ):
                p_wh = cur_wh
                p_wl = cur_wl
                p_wc = cur_wc
                p_wrng = rng_fin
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

        wk_open[i] = cur_wo
        if has_prev:
            prev_wk_h[i] = p_wh
            prev_wk_l[i] = p_wl
            prev_wk_c[i] = p_wc
            prev_wk_rng[i] = p_wrng
            prev_wk_valid[i] = True

    return prev_wk_h, prev_wk_l, prev_wk_c, prev_wk_rng, prev_wk_valid, wk_open


@njit(cache=True)
def _causal_completed_asian_box_kernel(
    h: np.ndarray,
    l: np.ndarray,
    o_hr: np.ndarray,
    day_id: np.ndarray,
    asia_end_hr: int,
    tf_min: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Strictly causal tracker for the completed Asian-session range (`IX_37`).

    A bar `i` contributes to day `d`'s Asian box ONLY when its full interval lies
    inside `[0, asia_end_hr]`. While inside that build window, `asia_ok[i]` stays
    `False`. Once day `d` moves past the Asian window, `(asia_h, asia_l, asia_mid)`
    freeze for the remainder of day `d` and never incorporate later EU/US bars.
    """
    n = len(h)
    asia_h = np.full(n, np.nan, dtype=np.float64)
    asia_l = np.full(n, np.nan, dtype=np.float64)
    asia_mid = np.full(n, np.nan, dtype=np.float64)
    asia_ok = np.zeros(n, dtype=np.bool_)
    if n == 0:
        return asia_h, asia_l, asia_mid, asia_ok

    tf_hr = float(tf_min) / 60.0
    end_f = float(asia_end_hr)

    has_cur = False
    cur_day = -999999999
    cur_h = -1e18
    cur_l = 1e18
    cur_cnt = 0

    has_froz = False
    froz_day = -999999999
    froz_h = np.nan
    froz_l = np.nan
    froz_mid = np.nan

    for i in range(n):
        d = day_id[i]
        hr = o_hr[i]
        hr_f = float(hr)

        if tf_min <= 60:
            in_build = (hr >= 0) and (hr < asia_end_hr)
        else:
            in_build = (hr >= 0) and ((hr_f + tf_hr) <= end_f)

        if in_build:
            if (not has_cur) or (d != cur_day):
                has_cur = True
                cur_day = d
                cur_h = h[i]
                cur_l = l[i]
                cur_cnt = 1
            else:
                if h[i] > cur_h:
                    cur_h = h[i]
                if l[i] < cur_l:
                    cur_l = l[i]
                cur_cnt += 1
        else:
            if has_cur and (cur_day == d) and (cur_cnt >= 1):
                if np.isfinite(cur_h) and np.isfinite(cur_l) and (cur_h >= cur_l):
                    froz_day = d
                    froz_h = cur_h
                    froz_l = cur_l
                    froz_mid = 0.5 * (cur_h + cur_l)
                    has_froz = True
                has_cur = False
            elif has_cur and (cur_day != d):
                has_cur = False

            if has_froz and (froz_day == d):
                asia_h[i] = froz_h
                asia_l[i] = froz_l
                asia_mid[i] = froz_mid
                asia_ok[i] = True

    return asia_h, asia_l, asia_mid, asia_ok


def _build_close_auction_mask(
    o_hr: np.ndarray,
    close_hr: int,
    lunch_hr: Optional[int],
    tf_min: int,
) -> np.ndarray:
    """
    Returns strictly causal boolean mask for the final 3 UTC hours before exchange
    cash close (`[close_hr - 3, close_hr)`), accounting for HTF bar span and
    optional lunch exclusion (`HKXHKD`).
    """
    hr = np.asarray(o_hr, dtype=np.float64)
    if len(hr) == 0:
        return np.zeros(0, dtype=bool)
    lo = float(close_hr - 3)
    hi = float(close_hr)
    if tf_min <= 60:
        mask = (hr >= lo) & (hr < hi)
        if lunch_hr is not None:
            mask &= (hr != float(lunch_hr))
        return mask
    tf_hr = float(max(1, int(tf_min))) / 60.0
    return (hr < hi) & ((hr + tf_hr) > lo)


# ==============================================================================
# 3. Low-DOF Parameter Grids (`IX_33..IX_38`, <= 3 Structural Params Each)
# ==============================================================================
def _expand_wave7_grid(
    risk_exits: Tuple[Tuple[int, float, str, float, float, int, int], ...],
    ix_sessions: Tuple[str, ...],
    dir_opts: Tuple[str, ...],
    atr_max: float = 1.95,
    **axes: Any,
) -> List[Dict[str, Any]]:
    """Crosses <= 3 structural axes with `ix_sess`, `dir_mode`, and 3-exit bundle."""
    if len(axes) > 3:
        raise ValueError(f"Wave 7 structural DOF exceeded (> 3): {list(axes.keys())}")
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


def build_wave7_family_grid(
    family: str,
    symbol: str = "SPXUSD",
    dir_modes: Optional[Sequence[str]] = None,
) -> List[Dict[str, Any]]:
    """
    Builds low-DOF (`<= 3` structural parameters each + standardized 3-exit set)
    parameter grids for `IX_33..IX_38`.
    """
    _ism().validate_index_symbol(symbol)
    fam = _validate_wave7_family(family)
    dm_override = _normalize_dir_modes(dir_modes) if dir_modes else None

    if fam == "IX_33":
        # 2 * 2 * 2 * 2 * 3 * 3 = 144 configs (3 structural params)
        return _expand_wave7_grid(
            _W7_CLOSE_RISK_EXITS,
            ix_sessions=("cash_pm", "cash_full"),
            dir_opts=dm_override or _VALID_DIR_MODES,
            atr_max=1.95,
            auc_mode=("mom_brk", "ext_fade"),
            ext_atr=(0.65, 1.15),
            htf_flt=("guard", "strict"),
        )

    if fam == "IX_34":
        # 2 * 2 * 2 * 2 * 3 * 3 = 144 configs (3 structural params)
        return _expand_wave7_grid(
            _W7_STD_RISK_EXITS,
            ix_sessions=("cash_full", "all"),
            dir_opts=dm_override or _VALID_DIR_MODES,
            atr_max=2.10,
            comp_th=(0.82, 0.94),
            don_p=_IX34_DON_PERIODS,
            htf_flt=("guard", "strict"),
        )

    if fam == "IX_35":
        # 2 * 2 * 2 * 2 * 2 * 3 = 96 configs (3 structural params, both / long_only)
        return _expand_wave7_grid(
            _W7_STD_RISK_EXITS,
            ix_sessions=("cash_full", "all"),
            dir_opts=dm_override or ("both", "long_only"),
            atr_max=1.95,
            ema_p=_IX35_EMA_PERIODS,
            pb_atr=(0.15, 0.40),
            adx_min=(12.0, 18.0),
        )

    if fam == "IX_36":
        # 2 * 2 * 2 * 2 * 3 * 3 = 144 configs (3 structural params)
        return _expand_wave7_grid(
            _W7_STD_RISK_EXITS,
            ix_sessions=("cash_full", "all"),
            dir_opts=dm_override or _VALID_DIR_MODES,
            atr_max=1.95,
            cont_mode=("brk_cross", "retest_cont"),
            buf_atr=(0.0, 0.20),
            htf_flt=("guard", "strict"),
        )

    if fam == "IX_37":
        # 2 * 2 * 2 * 2 * 3 * 3 = 144 configs (3 structural params)
        return _expand_wave7_grid(
            _W7_STD_RISK_EXITS,
            ix_sessions=("cash_open", "cash_full"),
            dir_opts=dm_override or _VALID_DIR_MODES,
            atr_max=1.95,
            pivot_ref=("asia_mid", "asia_hl"),
            dev_atr=(0.55, 1.05),
            htf_flt=("guard", "chop"),
        )

    # IX_38: 2 * 2 * 2 * 2 * 3 * 3 = 144 configs (3 structural params + wide swing exits)
    return _expand_wave7_grid(
        _W7_SWING_RISK_EXITS,
        ix_sessions=("cash_full", "all"),
        dir_opts=dm_override or _VALID_DIR_MODES,
        atr_max=2.10,
        ref_kind=("swing_fractal", "prior_cash_hl"),
        sweep_atr=(0.05, 0.25),
        htf_flt=("guard", "strict"),
    )


# ==============================================================================
# 4. Strictly Causal Indicator Precomputation (`IX_33..IX_38`)
# ==============================================================================
def precompute_wave7_indicators(family: str, ctx: Dict[str, Any]) -> Dict[str, Any]:
    """
    Precomputes strictly causal indicators for `IX_33..IX_38`. Every array is
    prefix-invariant (`ind_cut[k] == ind_full[k][:n_cut]`, `equal_nan=True`).
    """
    fam = _validate_wave7_family(family)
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
    tf_min = int(safe_ctx["tf"])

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

    day_id, _, wk_ids = _resolve_causal_day_week_ids(safe_ctx)

    if fam == "IX_33":
        dh6, dl6 = donchian_prev(h, l, 6)
        r3 = ism.causal_wilder_rsi(c, 3)
        ind["ix33_dh6"] = dh6
        ind["ix33_dl6"] = dl6
        ind["ix33_e16"] = ema(c, 16)
        ind["ix33_e20"] = ema(c, 20)
        ind["ix33_wrsi_3"] = r3
        ind["ix33_pwrsi_3"] = shift_past(r3, 1)
        ind["ix33_close_mask"] = _build_close_auction_mask(
            ind["o_hr"], close_hr=close_hr, lunch_hr=lunch_hr, tf_min=tf_min
        )

    elif fam == "IX_34":
        a10 = atr(h, l, c, 10)
        a50 = atr(h, l, c, 50)
        vts = np.where(
            np.isfinite(a10) & np.isfinite(a50) & (a50 > 1e-12),
            a10 / np.maximum(a50, 1e-12),
            np.nan,
        )
        ind["ix34_vts"] = vts
        ind["ix34_pvts"] = shift_past(vts, 1)
        ind["ix34_vts_min8"] = shift_past(rolling_min(vts, 8), 1)
        ind["ix34_e20"] = ema(c, 20)
        for dp in _IX34_DON_PERIODS:
            dh, dl = donchian_prev(h, l, dp)
            ind[f"ix34_dh_{dp}"] = dh
            ind[f"ix34_dl_{dp}"] = dl

    elif fam == "IX_35":
        for ep in _IX35_EMA_PERIODS:
            ef = ema(c, ep)
            ind[f"ix35_ef_{ep}"] = ef
            ind[f"ix35_pef_{ep}"] = shift_past(ef, 1)
        ind["ix35_e34"] = ema(c, 34)
        r3 = ism.causal_wilder_rsi(c, 3)
        ind["ix35_wrsi_3"] = r3
        ind["ix35_pwrsi_3"] = shift_past(r3, 1)

    elif fam == "IX_36":
        min_wk_bars = max(2, 240 // max(1, tf_min))
        pw_h, pw_l, pw_c, pw_rng, pw_ok, wk_open = _causal_prior_week_range_kernel(
            np.ascontiguousarray(o, dtype=np.float64),
            np.ascontiguousarray(h, dtype=np.float64),
            np.ascontiguousarray(l, dtype=np.float64),
            np.ascontiguousarray(c, dtype=np.float64),
            np.ascontiguousarray(wk_ids, dtype=np.int64),
            int(min_wk_bars),
        )
        ind["ix36_prev_wk_h"] = pw_h
        ind["ix36_prev_wk_l"] = pw_l
        ind["ix36_prev_wk_c"] = pw_c
        ind["ix36_prev_wk_rng"] = pw_rng
        ind["ix36_prev_wk_valid"] = pw_ok
        ind["ix36_wk_open"] = wk_open
        ind["ix36_e16"] = ema(c, 16)

    elif fam == "IX_37":
        # Asian build spans [0, 4) for HKXHKD (prior to lunch/PM/EU) and [0, 7) for SPX/UKX/FRX
        asia_end_hr = 4 if open_hr < 5 else 7
        a_h, a_l, a_mid, a_ok = _causal_completed_asian_box_kernel(
            np.ascontiguousarray(h, dtype=np.float64),
            np.ascontiguousarray(l, dtype=np.float64),
            np.ascontiguousarray(ind["o_hr"], dtype=np.int32),
            np.ascontiguousarray(day_id, dtype=np.int64),
            int(asia_end_hr),
            int(tf_min),
        )
        r3 = ism.causal_wilder_rsi(c, 3)
        ind["ix37_asia_h"] = a_h
        ind["ix37_asia_l"] = a_l
        ind["ix37_asia_mid"] = a_mid
        ind["ix37_asia_ok"] = a_ok
        ind["ix37_wrsi_3"] = r3
        ind["ix37_pwrsi_3"] = shift_past(r3, 1)

    elif fam == "IX_38":
        sw_h, sw_l, _, _ = compute_causal_swing_fractals(h, l, left=3, right=2)
        ind["ix38_sw_h"] = sw_h
        ind["ix38_sw_l"] = sw_l
        ind["ix38_e21"] = ema(c, 21)

    return ind


# ==============================================================================
# 5. Strictly Causal Signal Generators (`IX_33..IX_38`)
# ==============================================================================
def _signals_ix33(
    ind: Dict[str, Any], params: Dict[str, Any], base: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    ism = _ism()
    o, c, ibs, pc = ind["o"], ind["c"], ind["ibs"], ind["prev_c"]
    atr14, br = ind["atr14"], ind["body_ratio"]
    dh6, dl6 = ind["ix33_dh6"], ind["ix33_dl6"]
    e16, e20 = ind["ix33_e16"], ind["ix33_e20"]
    r3, pr3 = ind["ix33_wrsi_3"], ind["ix33_pwrsi_3"]

    sym = str(ind.get("symbol", "SPXUSD")).upper()
    tf_min = int(ind["tf"])
    sess_key = str(params.get("ix_sess", params.get("sess", "cash_pm")))
    sess_ok = (
        ism.index_session_mask(ind["o_hr"], sym, sess_key, tf_min)
        & ind["ix33_close_mask"]
        & ind["is_cash"]
    )

    auc_mode = str(params.get("auc_mode", "mom_brk"))
    ext_atr = float(params.get("ext_atr", 0.65))
    strict_htf = str(params.get("htf_flt", "guard")) == "strict"

    vw = ind["cash_vwap"]
    c_open = ind["cash_day_open"]
    ref_anchor = np.where(np.isfinite(vw), vw, c_open)
    atr_safe = np.maximum(atr14, 1e-12)
    disp_atr = (c - ref_anchor) / atr_safe

    if auc_mode == "ext_fade":
        htf_l = (
            (ind["d1_bull"] & ind["h4_not_strong_bear"])
            if strict_htf
            else (ind["h4_not_strong_bear"] & ind["d1_not_runaway_bear"])
        )
        htf_s = (
            (ind["d1_bear"] & ind["h4_not_strong_bull"])
            if strict_htf
            else (ind["h4_not_strong_bull"] & ind["d1_not_runaway_bull"])
        )
        e_disp = (c - e20) / atr_safe
        rsi_ok = np.isfinite(r3) & np.isfinite(pr3)
        stretched_l = (
            (np.isfinite(disp_atr) & (disp_atr <= -ext_atr))
            | (np.isfinite(e_disp) & (e_disp <= -ext_atr))
        )
        stretched_s = (
            (np.isfinite(disp_atr) & (disp_atr >= ext_atr))
            | (np.isfinite(e_disp) & (e_disp >= ext_atr))
        )
        sig_l = (
            base & sess_ok & htf_l & rsi_ok & stretched_l
            & (pr3 <= 40.0) & (r3 > pr3) & (c > o) & (ibs >= 0.54)
        )
        sig_s = (
            base & sess_ok & htf_s & rsi_ok & stretched_s
            & (pr3 >= 60.0) & (r3 < pr3) & (c < o) & (ibs <= 0.46)
        )
        el = (np.isfinite(ref_anchor) & (c >= ref_anchor)).astype(np.uint8)
        exs = (np.isfinite(ref_anchor) & (c <= ref_anchor)).astype(np.uint8)
    else:
        htf_l = (
            (ind["h4_bull"] & ind["d1_bull"])
            if strict_htf
            else (ind["h4_not_strong_bear"] & ind["d1_not_runaway_bear"])
        )
        htf_s = (
            (ind["h4_bear"] & ind["d1_bear"])
            if strict_htf
            else (ind["h4_not_strong_bull"] & ind["d1_not_runaway_bull"])
        )
        sig_l = (
            base & sess_ok & htf_l
            & np.isfinite(dh6) & np.isfinite(pc) & np.isfinite(disp_atr)
            & (pc <= dh6) & (c > dh6) & (disp_atr >= 0.20 * ext_atr)
            & (c > o) & (ibs >= 0.54) & (br >= 0.28)
        )
        sig_s = (
            base & sess_ok & htf_s
            & np.isfinite(dl6) & np.isfinite(pc) & np.isfinite(disp_atr)
            & (pc >= dl6) & (c < dl6) & (disp_atr <= -0.20 * ext_atr)
            & (c < o) & (ibs <= 0.46) & (br >= 0.28)
        )
        el = (np.isfinite(e16) & (c < e16)).astype(np.uint8)
        exs = (np.isfinite(e16) & (c > e16)).astype(np.uint8)

    return sig_l, sig_s, el, exs


def _signals_ix34(
    ind: Dict[str, Any], params: Dict[str, Any], base: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    ism = _ism()
    o, h, l, c, ibs, pc = ind["o"], ind["h"], ind["l"], ind["c"], ind["ibs"], ind["prev_c"]
    br = ind["body_ratio"]
    vts, pvts, vts_min8 = ind["ix34_vts"], ind["ix34_pvts"], ind["ix34_vts_min8"]
    e20 = ind["ix34_e20"]

    sym = str(ind.get("symbol", "SPXUSD")).upper()
    tf_min = int(ind["tf"])
    sess_key = str(params.get("ix_sess", params.get("sess", "cash_full")))
    sess_ok = ism.index_session_mask(ind["o_hr"], sym, sess_key, tf_min)

    comp_th = float(params.get("comp_th", 0.82))
    dp = int(params.get("don_p", 12))
    strict_htf = str(params.get("htf_flt", "guard")) == "strict"

    if f"ix34_dh_{dp}" in ind:
        dh, dl = ind[f"ix34_dh_{dp}"], ind[f"ix34_dl_{dp}"]
    else:
        dh, dl = donchian_prev(h, l, dp)

    vts_ok = np.isfinite(vts) & np.isfinite(pvts) & np.isfinite(vts_min8) & np.isfinite(e20)
    reg_exp = vts_ok & (vts_min8 <= comp_th) & (vts > pvts) & (vts >= comp_th * 1.01)
    htf_l = (ind["h4_bull"] & ind["d1_bull"]) if strict_htf else (ind["h4_not_strong_bear"] & ind["d1_not_runaway_bear"])
    htf_s = (ind["h4_bear"] & ind["d1_bear"]) if strict_htf else (ind["h4_not_strong_bull"] & ind["d1_not_runaway_bull"])

    sig_l = (
        base & sess_ok & reg_exp & htf_l
        & np.isfinite(dh) & np.isfinite(pc) & (pc <= dh) & (c > dh) & (c > e20)
        & (c > o) & (ibs >= 0.54) & (br >= 0.28)
    )
    sig_s = (
        base & sess_ok & reg_exp & htf_s
        & np.isfinite(dl) & np.isfinite(pc) & (pc >= dl) & (c < dl) & (c < e20)
        & (c < o) & (ibs <= 0.46) & (br >= 0.28)
    )
    el = (np.isfinite(e20) & (c < e20)).astype(np.uint8)
    exs = (np.isfinite(e20) & (c > e20)).astype(np.uint8)
    return sig_l, sig_s, el, exs


def _signals_ix35(
    ind: Dict[str, Any], params: Dict[str, Any], base: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    ism = _ism()
    o, h, l, c, ibs, pc = ind["o"], ind["h"], ind["l"], ind["c"], ind["ibs"], ind["prev_c"]
    atr14 = ind["atr14"]
    e34 = ind["ix35_e34"]
    r3, pr3 = ind["ix35_wrsi_3"], ind["ix35_pwrsi_3"]

    sym = str(ind.get("symbol", "SPXUSD")).upper()
    tf_min = int(ind["tf"])
    sess_key = str(params.get("ix_sess", params.get("sess", "cash_full")))
    sess_ok = ism.index_session_mask(ind["o_hr"], sym, sess_key, tf_min)

    ep = int(params.get("ema_p", 8))
    pb_atr = float(params.get("pb_atr", 0.15))
    adx_min = float(params.get("adx_min", 12.0))

    if f"ix35_ef_{ep}" in ind:
        ef, pef = ind[f"ix35_ef_{ep}"], ind[f"ix35_pef_{ep}"]
    else:
        ef = ema(c, ep)
        pef = shift_past(ef, 1)

    adx_ok = np.isfinite(ind["h4_adx14"]) & (ind["h4_adx14"] >= adx_min)
    ok_vals = (
        np.isfinite(ef) & np.isfinite(pef) & np.isfinite(e34)
        & np.isfinite(r3) & np.isfinite(pr3) & np.isfinite(pc)
    )

    pb_l = (l <= ef + pb_atr * atr14) & ((pc <= pef) | (l < ef) | (pr3 <= 44.0))
    pb_s = (h >= ef - pb_atr * atr14) & ((pc >= pef) | (h > ef) | (pr3 >= 56.0))

    sig_l = (
        base & sess_ok & ok_vals & adx_ok
        & ind["h4_bull"] & ind["d1_bull"] & (ef > e34)
        & pb_l & (c > ef) & (c > o) & (c > pc) & (ibs >= 0.54) & (r3 > pr3)
    )
    sig_s = (
        base & sess_ok & ok_vals & adx_ok
        & ind["h4_bear"] & ind["d1_bear"] & (ef < e34)
        & pb_s & (c < ef) & (c < o) & (c < pc) & (ibs <= 0.46) & (r3 < pr3)
    )
    el = (np.isfinite(e34) & (c < e34)).astype(np.uint8)
    exs = (np.isfinite(e34) & (c > e34)).astype(np.uint8)
    return sig_l, sig_s, el, exs


def _signals_ix36(
    ind: Dict[str, Any], params: Dict[str, Any], base: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    ism = _ism()
    o, h, l, c, ibs, pc = ind["o"], ind["h"], ind["l"], ind["c"], ind["ibs"], ind["prev_c"]
    atr14, br = ind["atr14"], ind["body_ratio"]
    pw_h, pw_l = ind["ix36_prev_wk_h"], ind["ix36_prev_wk_l"]
    pw_rng, pw_ok = ind["ix36_prev_wk_rng"], ind["ix36_prev_wk_valid"]
    wk_open, e16 = ind["ix36_wk_open"], ind["ix36_e16"]

    sym = str(ind.get("symbol", "SPXUSD")).upper()
    tf_min = int(ind["tf"])
    sess_key = str(params.get("ix_sess", params.get("sess", "cash_full")))
    sess_ok = ism.index_session_mask(ind["o_hr"], sym, sess_key, tf_min)

    cont_mode = str(params.get("cont_mode", "brk_cross"))
    buf_atr = float(params.get("buf_atr", 0.0))
    strict_htf = str(params.get("htf_flt", "guard")) == "strict"

    lvl_ok = (
        pw_ok
        & np.isfinite(pw_h) & np.isfinite(pw_l) & np.isfinite(pw_rng)
        & (pw_rng >= 0.40 * atr14)
        & np.isfinite(wk_open) & np.isfinite(e16)
    )
    up_lvl = pw_h + buf_atr * atr14
    dn_lvl = pw_l - buf_atr * atr14

    htf_l = (ind["h4_bull"] & ind["d1_bull"]) if strict_htf else (ind["h4_not_strong_bear"] & ind["d1_not_runaway_bear"])
    htf_s = (ind["h4_bear"] & ind["d1_bear"]) if strict_htf else (ind["h4_not_strong_bull"] & ind["d1_not_runaway_bull"])

    if cont_mode == "retest_cont":
        sig_l = (
            base & sess_ok & lvl_ok & htf_l
            & (c > up_lvl)
            & ((l <= up_lvl + 0.35 * atr14) | (l <= e16 + 0.15 * atr14))
            & (c > e16) & (c > o) & (ibs >= 0.54) & (ind["er20"] >= 0.15)
        )
        sig_s = (
            base & sess_ok & lvl_ok & htf_s
            & (c < dn_lvl)
            & ((h >= dn_lvl - 0.35 * atr14) | (h >= e16 - 0.15 * atr14))
            & (c < e16) & (c < o) & (ibs <= 0.46) & (ind["er20"] >= 0.15)
        )
    else:
        sig_l = (
            base & sess_ok & lvl_ok & htf_l
            & np.isfinite(pc) & (pc <= up_lvl) & (c > up_lvl)
            & (c > wk_open) & (c > o) & (ibs >= 0.54) & (br >= 0.28)
        )
        sig_s = (
            base & sess_ok & lvl_ok & htf_s
            & np.isfinite(pc) & (pc >= dn_lvl) & (c < dn_lvl)
            & (c < wk_open) & (c < o) & (ibs <= 0.46) & (br >= 0.28)
        )

    el = (np.isfinite(e16) & (c < e16)).astype(np.uint8)
    exs = (np.isfinite(e16) & (c > e16)).astype(np.uint8)
    return sig_l, sig_s, el, exs


def _signals_ix37(
    ind: Dict[str, Any], params: Dict[str, Any], base: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    ism = _ism()
    o, h, l, c, ibs = ind["o"], ind["h"], ind["l"], ind["c"], ind["ibs"]
    atr14 = ind["atr14"]
    a_h, a_l, a_mid, a_ok = (
        ind["ix37_asia_h"], ind["ix37_asia_l"], ind["ix37_asia_mid"], ind["ix37_asia_ok"]
    )
    r3, pr3 = ind["ix37_wrsi_3"], ind["ix37_pwrsi_3"]

    sym = str(ind.get("symbol", "SPXUSD")).upper()
    tf_min = int(ind["tf"])
    sess_key = str(params.get("ix_sess", params.get("sess", "cash_full")))
    sess_ok = ism.index_session_mask(ind["o_hr"], sym, sess_key, tf_min)

    pivot_ref = str(params.get("pivot_ref", "asia_mid"))
    dev_atr = float(params.get("dev_atr", 0.55))
    chop_flt = str(params.get("htf_flt", "guard")) == "chop"

    a_rng = a_h - a_l
    box_ok = (
        a_ok
        & np.isfinite(a_mid) & np.isfinite(a_rng) & (a_rng >= 0.15 * atr14)
        & np.isfinite(r3) & np.isfinite(pr3)
    )
    chop_ok = (
        (np.isfinite(ind["h4_adx14"]) & (ind["h4_adx14"] <= 28.0))
        if chop_flt
        else np.ones(len(c), dtype=bool)
    )
    guard_l = chop_ok & ind["h4_not_strong_bear"] & ind["d1_not_runaway_bear"]
    guard_s = chop_ok & ind["h4_not_strong_bull"] & ind["d1_not_runaway_bull"]

    if pivot_ref == "asia_hl":
        sig_l = (
            base & sess_ok & box_ok & guard_l
            & (l <= a_l - 0.15 * dev_atr * atr14)
            & (c < a_mid) & (c > o) & (ibs >= 0.54) & (r3 > pr3)
        )
        sig_s = (
            base & sess_ok & box_ok & guard_s
            & (h >= a_h + 0.15 * dev_atr * atr14)
            & (c > a_mid) & (c < o) & (ibs <= 0.46) & (r3 < pr3)
        )
    else:
        dist_atr = (c - a_mid) / np.maximum(atr14, 1e-12)
        sig_l = (
            base & sess_ok & box_ok & guard_l
            & (dist_atr <= -dev_atr) & (c > o) & (ibs >= 0.54) & (r3 > pr3)
        )
        sig_s = (
            base & sess_ok & box_ok & guard_s
            & (dist_atr >= dev_atr) & (c < o) & (ibs <= 0.46) & (r3 < pr3)
        )

    el = (np.isfinite(a_mid) & (c >= a_mid)).astype(np.uint8)
    exs = (np.isfinite(a_mid) & (c <= a_mid)).astype(np.uint8)
    return sig_l, sig_s, el, exs


def _signals_ix38(
    ind: Dict[str, Any], params: Dict[str, Any], base: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    ism = _ism()
    o, l, c, ibs = ind["o"], ind["l"], ind["c"], ind["ibs"]
    pl, pc = ind["prev_l"], ind["prev_c"]
    atr14, br = ind["atr14"], ind["body_ratio"]
    e21 = ind["ix38_e21"]

    sym = str(ind.get("symbol", "SPXUSD")).upper()
    tf_min = int(ind["tf"])
    sess_key = str(params.get("ix_sess", params.get("sess", "cash_full")))
    sess_ok = ism.index_session_mask(ind["o_hr"], sym, sess_key, tf_min)

    ref_kind = str(params.get("ref_kind", "swing_fractal"))
    sweep_atr = float(params.get("sweep_atr", 0.05))
    strict_htf = str(params.get("htf_flt", "guard")) == "strict"

    if ref_kind == "prior_cash_hl":
        ref_l = ind["prev_cash_l"]
        ref_h = ind["prev_cash_h"]
        ref_ok = ind["prev_cash_valid"] & np.isfinite(ref_l) & np.isfinite(ref_h)
    else:
        ref_l = ind["ix38_sw_l"]
        ref_h = ind["ix38_sw_h"]
        ref_ok = np.isfinite(ref_l) & np.isfinite(ref_h)

    htf_l = (
        (ind["h4_bull"] & ind["d1_bull"])
        if strict_htf
        else (ind["h4_not_strong_bear"] & ind["d1_not_runaway_bear"])
    )
    htf_s = (
        (ind["h4_bear"] & ind["d1_bear"])
        if strict_htf
        else (ind["h4_bear"] & ind["d1_not_runaway_bull"])
    )

    # Long: sweep below prior swing/day low followed by strong close reclaim
    swept_l = (l < ref_l - sweep_atr * atr14) | (
        np.isfinite(pl) & (pl < ref_l - sweep_atr * atr14) & np.isfinite(pc) & (pc <= ref_l)
    )
    sig_l = (
        base & sess_ok & ref_ok & htf_l & swept_l
        & (c > ref_l) & (c > o) & (ibs >= 0.56) & (br >= 0.28)
    )

    # Short: asymmetric structural breakdown below reference low
    brk_dn = np.isfinite(pc) & (pc >= ref_l - sweep_atr * atr14) & (c < ref_l - sweep_atr * atr14)
    sig_s = (
        base & sess_ok & ref_ok & htf_s & brk_dn
        & (c < o) & (ibs <= 0.44) & (br >= 0.30)
    )

    el = (np.isfinite(e21) & (c < e21)).astype(np.uint8)
    exs = (np.isfinite(e21) & (c > e21)).astype(np.uint8)
    return sig_l, sig_s, el, exs


_WAVE7_SIGNAL_MAP: Dict[
    str,
    Callable[
        [Dict[str, Any], Dict[str, Any], np.ndarray],
        Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    ],
] = {
    "IX_33": _signals_ix33,
    "IX_34": _signals_ix34,
    "IX_35": _signals_ix35,
    "IX_36": _signals_ix36,
    "IX_37": _signals_ix37,
    "IX_38": _signals_ix38,
}


def compute_wave7_raw_entries(
    family: str,
    ind: Dict[str, Any],
    params: Dict[str, Any],
    max_spread: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """
    Computes strictly causal raw entry signals `(es, el, ex_s, cnt)` for `IX_33..IX_38`,
    returning `es` (`int8` in `{-1, 0, 1}`), `el`/`ex_s` (`uint8` in `{0, 1}`),
    and non-zero entry count.
    """
    fam = _validate_wave7_family(family)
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

    dir_mode = str(params.get("dir_mode", "both")).strip().lower()
    if dir_mode not in _VALID_DIR_MODES:
        raise ValueError(f"Invalid dir_mode={dir_mode!r}; expected {_VALID_DIR_MODES}")

    sp = ind["sp"]
    atr14_p = ind["atr14_pips"]
    default_amax = 2.10 if fam in ("IX_34", "IX_38") else 1.95
    amax = float(params.get("atr_max", default_amax))
    sl_m_f = float(params.get("sl_m", 1.5))
    base_ok = (
        np.isfinite(atr14_p)
        & (ind["atr_rel"] <= amax)
        & (atr14_p * sl_m_f <= max_sl_p * 1.85)
        & (sp <= float(max_spread))
    )

    sig_l, sig_s, el, ex_s = dispatch_family_signals(
        fam, ind, params, base_ok, _WAVE7_SIGNAL_MAP
    )
    sig_l, sig_s = ism._apply_dir_mode(sig_l, sig_s, dir_mode)

    es = np.zeros(n, dtype=np.int8)
    es[sig_l & ~sig_s] = 1
    es[sig_s & ~sig_l] = -1
    el_u = np.asarray(el, dtype=np.uint8)
    exs_u = np.asarray(ex_s, dtype=np.uint8)
    return es, el_u, exs_u, int(np.count_nonzero(es))


__all__ = [
    "WAVE7_SPECIALIST_FAMILIES",
    "WAVE7_FAMILY_NAMES",
    "build_wave7_family_grid",
    "precompute_wave7_indicators",
    "compute_wave7_raw_entries",
]
