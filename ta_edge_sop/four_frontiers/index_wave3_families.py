#!/usr/bin/env python3
"""
Wave 3 Equity Index Specialist & HTF Asymmetric Families (`index_wave3_families.py`)
=====================================================================================
Provides 5 strictly-causal Equity Index specialist families (`IX_11..IX_15`) plus
Index-anchored asymmetric parameter grids and signal adapters for 20 proven HTF /
structural families (`CX_01..HX_03` and `SW_01..VX_02`) across the 4 allowed index CFDs
(`SPXUSD`, `UKXGBP`, `FRXEUR`, `HKXHKD`).

Zero-lookahead guarantees:
  - Every indicator (`causal_wilder_rsi`, `compute_anchored_session_levels`, causal
    BB/KC squeeze, causal UTC day-of-month, and causal completed-Monday tracking) uses
    only current or strictly past bars (`0..i` at bar `i`) and is prefix-invariant.
  - All `IX_11..IX_15` and HTF grids expose `dir_mode` (`both`, `long_only`,
    `short_only`), `ix_sess` cash presets, `loss_cd` (`0, 3, 5`), `adv_cut` (`0.0, 0.75`),
    `exit_mode`, `sl_m`, `tp_m`, `max_hold`, and `roll_flat`.
"""
from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

try:
    from numba import njit
except ImportError:
    def njit(*args, **kwargs):
        if len(args) == 1 and callable(args[0]) and not kwargs:
            return args[0]
        return lambda fn: fn

from tick_engine.core.causal_bars import get_session_hours  # noqa: E402
from ta_edge_sop.intraday_families_10yr import (  # noqa: E402
    FAMILY_NAMES as BASE_FAMILY_NAMES,
    precompute_family_indicators,
)
from ta_edge_sop.lib import (  # noqa: E402
    bollinger,
    cartesian_grid,
    dispatch_family_signals,
    donchian_prev,
    ema,
    keltner,
    shift_past,
    sma,
)
from ta_edge_sop.ta_core import er  # noqa: E402
from ta_edge_sop.four_frontiers.plan3_multiasset_miner import (  # noqa: E402
    build_multiasset_family_grid,
    compute_multiasset_raw_entries,
    precompute_multiasset_indicators,
)


# ==============================================================================
# 1. Wave 3 Family Registry & Constants
# ==============================================================================
WAVE3_SPECIALIST_FAMILIES: Tuple[str, ...] = (
    "IX_11",
    "IX_12",
    "IX_13",
    "IX_14",
    "IX_15",
)

WAVE3_SPECIALIST_NAMES: Dict[str, str] = {
    "IX_11": "IBS_MULTI_BAR_PULLBACK_SWING",
    "IX_12": "TOM_EQUITY_INFLOW_BIAS",
    "IX_13": "DOW_TURNAROUND_TUE_MON_REVERSAL",
    "IX_14": "OVERNIGHT_CASH_GAP_REGIME_SWITCH",
    "IX_15": "BB_KC_SQUEEZE_RELEASE",
}

WAVE3_HTF_PROVEN_FAMILIES: Tuple[str, ...] = (
    "CX_01",
    "CX_02",
    "CX_03",
    "QX_01",
    "QX_02",
    "OX_01",
    "OX_02",
    "HX_01",
    "HX_02",
    "HX_03",
)

WAVE3_HTF_STRUCT_FAMILIES: Tuple[str, ...] = (
    "SW_01",
    "SW_03",
    "SW_04",
    "SE_01",
    "SE_02",
    "MX_01",
    "MX_02",
    "AX_01",
    "RX_01",
    "VX_02",
)

WAVE3_HTF_ALL_FAMILIES: Tuple[str, ...] = (
    WAVE3_HTF_PROVEN_FAMILIES + WAVE3_HTF_STRUCT_FAMILIES
)

WAVE3_FAMILY_NAMES: Dict[str, str] = {
    **WAVE3_SPECIALIST_NAMES,
    **{fam: BASE_FAMILY_NAMES.get(fam, fam) for fam in WAVE3_HTF_ALL_FAMILIES},
}

_VALID_DIR_MODES: Tuple[str, ...] = ("both", "long_only", "short_only")
_IX11_RSI_PERIODS: Tuple[int, ...] = (2, 3, 5)
_IX13_RSI_PERIODS: Tuple[int, ...] = (3, 5)
_IX15_BB_KC_PAIRS: Tuple[Tuple[float, float], ...] = ((2.0, 1.5), (1.8, 1.85))

# Paired (loss_cd, adv_cut, exit_mode, sl_m, tp_m, max_hold, roll_flat) bundles keep
# grids compact (~144-216 configs) while covering loss_cd in (0,3,5) and adv_cut in (0.0,0.75).
_W3_SPEC_RISK_EXITS: Tuple[Tuple[int, float, str, float, float, int, int], ...] = (
    (0, 0.0, "ind_exit", 1.5, 3.2, 18, 0),
    (3, 0.75, "be_ratchet", 1.5, 3.4, 22, -1),
    (5, 0.75, "chandelier_15", 1.6, 3.8, 28, -1),
    (3, 0.0, "tp_time", 1.4, 3.0, 16, 0),
)

_W3_HTF_SWING_RISK_EXITS_3: Tuple[Tuple[int, float, str, float, float, int, int], ...] = (
    (0, 0.0, "chandelier_22", 1.7, 4.2, 36, -1),
    (3, 0.75, "be_ratchet", 1.6, 3.6, 30, -1),
    (5, 0.75, "tp_time", 1.8, 4.2, 34, 0),
)

_W3_HTF_SWING_RISK_EXITS_4: Tuple[Tuple[int, float, str, float, float, int, int], ...] = (
    (0, 0.0, "chandelier_22", 1.7, 4.2, 36, -1),
    (3, 0.75, "be_ratchet", 1.6, 3.6, 30, -1),
    (5, 0.75, "ind_exit", 1.6, 3.4, 28, -1),
    (3, 0.0, "tp_time", 1.8, 4.2, 34, 0),
)

_W3_HTF_MR_RISK_EXITS_3: Tuple[Tuple[int, float, str, float, float, int, int], ...] = (
    (0, 0.0, "ind_exit", 1.4, 3.0, 20, 0),
    (3, 0.75, "be_ratchet", 1.5, 3.2, 24, -1),
    (5, 0.75, "tp_time", 1.4, 3.0, 18, 0),
)

_W3_HTF_MR_RISK_EXITS_4: Tuple[Tuple[int, float, str, float, float, int, int], ...] = (
    (0, 0.0, "ind_exit", 1.4, 3.0, 20, 0),
    (3, 0.75, "be_ratchet", 1.5, 3.2, 24, -1),
    (5, 0.75, "ratchet_stale", 1.5, 3.0, 20, -1),
    (3, 0.0, "tp_time", 1.4, 2.8, 16, 0),
)

_W3_SWING_HTF_SET = frozenset({
    "CX_03", "QX_02", "OX_01", "OX_02", "HX_01", "HX_02", "HX_03",
    "SW_01", "SW_03", "SW_04", "RX_01", "VX_02",
})


def _ism():
    """Lazy accessor for `index_specialist_miner` to prevent circular imports at load time."""
    from ta_edge_sop.four_frontiers import index_specialist_miner as ism

    return ism


# ==============================================================================
# 2. Strictly Causal Helpers (UTC Day-of-Month & Prior-Monday State)
# ==============================================================================
def _resolve_utc_dom(ctx: Dict[str, Any], ind: Dict[str, Any], n: int) -> np.ndarray:
    """Resolves causal UTC day-of-month (`1..31`, `int8`) strictly from `cm` or `bars.index`."""
    if n <= 0:
        return np.empty(0, dtype=np.int8)
    for src in (ind, ctx):
        if "dom" in src and src["dom"] is not None and len(src["dom"]) == n:
            return np.asarray(src["dom"], dtype=np.int8)

    for src in (ind, ctx):
        for key in ("cm", "close_time_ms"):
            val = src.get(key)
            if val is not None and len(val) == n:
                dt = pd.to_datetime(np.asarray(val, dtype=np.int64), unit="ms", utc=True)
                return dt.day.to_numpy(dtype=np.int8)

    bars = ctx.get("bars")
    if bars is not None and len(bars) == n and isinstance(bars.index, pd.DatetimeIndex):
        idx = bars.index.tz_convert("UTC") if bars.index.tz is not None else bars.index
        return idx.day.to_numpy(dtype=np.int8)
    return np.ones(n, dtype=np.int8)


def _resolve_cm_and_dow(ctx: Dict[str, Any], ind: Dict[str, Any], n: int) -> Tuple[Optional[np.ndarray], np.ndarray]:
    """Resolves causal close-timestamp array `cm` and close day-of-week `c_dow` (`0=Mon..6=Sun`)."""
    cm: Optional[np.ndarray] = None
    for src in (ind, ctx):
        for key in ("cm", "close_time_ms"):
            val = src.get(key)
            if val is not None and len(val) == n:
                cm = np.asarray(val, dtype=np.int64)
                break
        if cm is not None:
            break

    bars = ctx.get("bars")
    if cm is None and bars is not None and len(bars) == n:
        if "close_time_ms" in bars:
            cm = bars["close_time_ms"].to_numpy(np.int64)
        elif isinstance(bars.index, pd.DatetimeIndex):
            idx = bars.index.tz_convert("UTC") if bars.index.tz is not None else bars.index.tz_localize(None)
            cm = idx.as_unit("ms").asi8.astype(np.int64)

    c_dow: Optional[np.ndarray] = None
    for src in (ind, ctx):
        val = src.get("c_dow")
        if val is not None and len(val) == n:
            c_dow = np.asarray(val, dtype=np.int8)
            break
    if c_dow is None:
        if bars is not None and len(bars) == n and isinstance(bars.index, pd.DatetimeIndex):
            idx = bars.index.tz_convert("UTC") if bars.index.tz is not None else bars.index
            c_dow = idx.dayofweek.to_numpy(np.int8)
        elif cm is not None and n > 0:
            c_dow = pd.to_datetime(cm, unit="ms", utc=True).dayofweek.to_numpy(np.int8)
        else:
            c_dow = np.zeros(n, dtype=np.int8)
    return cm, c_dow


@njit(cache=True)
def _causal_dow_levels_kernel(
    o: np.ndarray,
    c: np.ndarray,
    day_id: np.ndarray,
    dow: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Tracks strictly causal intraday open and completed prior-Monday return:
      - `day_open[i]`: running open of the current UTC day `day_id[i]`.
      - `mon_open[i]`, `mon_close[i]`, `mon_valid[i]`: frozen from the most recently
        completed Monday (`dow == 0`) strictly in the past, valid only on Tue/Wed
        (`1 <= day_id[i] - mon_day_id <= 2`).
    """
    n = len(c)
    day_open = np.full(n, np.nan, dtype=np.float64)
    mon_open = np.full(n, np.nan, dtype=np.float64)
    mon_close = np.full(n, np.nan, dtype=np.float64)
    mon_valid = np.zeros(n, dtype=np.bool_)
    if n == 0:
        return day_open, mon_open, mon_close, mon_valid

    cur_d = -999999999
    cur_dow = -1
    cur_open = np.nan
    cur_close = np.nan

    has_mon = False
    froz_mon_d = -999999999
    froz_mon_o = np.nan
    froz_mon_c = np.nan

    for i in range(n):
        d = day_id[i]
        dw = dow[i]
        if i == 0 or d != cur_d or dw != cur_dow:
            if i > 0 and cur_dow == 0 and np.isfinite(cur_open) and np.isfinite(cur_close):
                has_mon = True
                froz_mon_d = cur_d
                froz_mon_o = cur_open
                froz_mon_c = cur_close
            cur_d = d
            cur_dow = dw
            cur_open = o[i]
            cur_close = c[i]
        else:
            cur_close = c[i]

        day_open[i] = cur_open
        if has_mon and (1 <= (d - froz_mon_d) <= 2):
            mon_open[i] = froz_mon_o
            mon_close[i] = froz_mon_c
            mon_valid[i] = True

    return day_open, mon_open, mon_close, mon_valid


def _build_safe_ctx(ctx: Dict[str, Any]) -> Dict[str, Any]:
    """Ensures optional HTF/session/spread keys exist on `ctx` without mutating caller's dict."""
    bars = ctx.get("bars")
    o = np.asarray(ctx["o"] if "o" in ctx else bars["open"], dtype=np.float64)
    h = np.asarray(ctx["h"] if "h" in ctx else bars["high"], dtype=np.float64)
    l = np.asarray(ctx["l"] if "l" in ctx else bars["low"], dtype=np.float64)
    c = np.asarray(ctx["c"] if "c" in ctx else bars["close"], dtype=np.float64)
    n = len(c)
    tf_min = int(ctx.get("tf", 60))
    sym = str(ctx.get("symbol", "SPXUSD")).strip().upper()

    out = dict(ctx)
    out["symbol"] = sym
    out["n"] = int(ctx.get("n", n))
    out["tf"] = tf_min
    out["o"] = o
    out["h"] = h
    out["l"] = l
    out["c"] = c
    if "ps" not in out:
        out["ps"] = float(_ism().get_index_asset_spec(sym)["pip_size"])

    cm, c_dow = _resolve_cm_and_dow(ctx, {}, n)
    if cm is not None and "cm" not in out:
        out["cm"] = cm
    if "c_dow" not in out:
        out["c_dow"] = c_dow

    if "sp" not in out or out["sp"] is None:
        if bars is not None and "spread_pips" in bars.columns and len(bars) == n:
            out["sp"] = np.maximum(bars["spread_pips"].to_numpy(np.float64), 0.1)
        else:
            out["sp"] = np.ones(n, dtype=np.float64)

    if "o_hr" not in out or out["o_hr"] is None:
        if bars is not None and len(bars) == n and isinstance(bars.index, pd.DatetimeIndex):
            out["o_hr"] = get_session_hours(bars, tf_min).astype(np.int8)
        elif cm is not None and n > 0:
            open_dt = pd.to_datetime(cm - tf_min * 60_000, unit="ms", utc=True)
            out["o_hr"] = open_dt.hour.to_numpy(np.int8)
        else:
            out["o_hr"] = np.zeros(n, dtype=np.int8)

    if "c_hr" not in out or out["c_hr"] is None:
        if bars is not None and len(bars) == n and isinstance(bars.index, pd.DatetimeIndex):
            out["c_hr"] = bars.index.hour.to_numpy(np.int8)
        elif cm is not None and n > 0:
            out["c_hr"] = pd.to_datetime(cm, unit="ms", utc=True).hour.to_numpy(np.int8)
        else:
            out["c_hr"] = np.zeros(n, dtype=np.int8)

    if "week_end" not in out:
        out["week_end"] = np.zeros(n, dtype=np.uint8)
    if "fri_close" not in out:
        out["fri_close"] = np.zeros(n, dtype=np.uint8)
    if "atr_rel" not in out:
        out["atr_rel"] = np.ones(n, dtype=np.float64)
    if "er20" not in out:
        out["er20"] = er(c, 20) if n > 0 else np.empty(0, dtype=np.float64)
    for k in (
        "h4_bull", "h4_bear", "h4_not_strong_bear", "h4_not_strong_bull",
        "d1_bull", "d1_bear", "d1_not_runaway_bear", "d1_not_runaway_bull",
    ):
        if k not in out:
            out[k] = np.ones(n, dtype=bool)
    if "h4_adx14" not in out:
        out["h4_adx14"] = np.full(n, 20.0, dtype=np.float64)
    return out


# ==============================================================================
# 3. Bounded Asymmetric Grids (`IX_11..IX_15` + 20 Proven/Struct HTF Families)
# ==============================================================================
def _normalize_dir_modes(dir_modes: Optional[Sequence[str]]) -> Tuple[str, ...]:
    if not dir_modes:
        return _VALID_DIR_MODES
    cleaned: List[str] = []
    for d in dir_modes:
        dm = str(d).strip().lower()
        if dm not in _VALID_DIR_MODES:
            raise ValueError(f"Invalid dir_mode={d!r}; expected subset of {_VALID_DIR_MODES}")
        if dm not in cleaned:
            cleaned.append(dm)
    return tuple(cleaned)


def _expand_wave3_grid(
    risk_exits: Tuple[Tuple[int, float, str, float, float, int, int], ...],
    ix_sessions: Tuple[str, ...],
    dir_opts: Tuple[str, ...],
    **axes: Any,
) -> List[Dict[str, Any]]:
    """Crosses entry parameter axes with `ix_sess`, `dir_mode`, and paired risk/exit presets."""
    grid: List[Dict[str, Any]] = []
    for row in cartesian_grid(**axes):
        for ix_sess in ix_sessions:
            for dir_mode in dir_opts:
                for loss_cd, adv_cut, ex_m, sl_m, tp_m, mh, rf in risk_exits:
                    grid.append({
                        **row,
                        "ix_sess": ix_sess,
                        "dir_mode": dir_mode,
                        "loss_cd": int(loss_cd),
                        "adv_cut": float(adv_cut),
                        "exit_mode": ex_m,
                        "sl_m": float(sl_m),
                        "tp_m": float(tp_m),
                        "max_hold": int(mh),
                        "atr_max": 1.95,
                        "roll_flat": int(rf),
                    })
    return grid


def _extract_htf_core_entries(fam: str, max_core: int = 12) -> List[Dict[str, Any]]:
    """
    Extracts deduplicated base entry parameter dicts from `build_multiasset_family_grid(fam)`
    preserving every required signal key while clearing hardcoded FX session filters where safe.
    """
    base_grid = build_multiasset_family_grid(fam)
    if not base_grid:
        return []

    seen: set[str] = set()
    cores: List[Dict[str, Any]] = []
    drop_keys = {"exit_mode", "sl_m", "tp_m", "max_hold", "roll_flat"}
    if fam not in ("SE_01", "MX_01"):
        drop_keys.add("sess")

    for row in base_grid:
        ck = json.dumps({k: v for k, v in row.items() if k not in drop_keys}, sort_keys=True)
        if ck in seen:
            continue
        seen.add(ck)
        clean = {k: v for k, v in row.items() if k not in ("exit_mode", "sl_m", "tp_m", "max_hold", "roll_flat")}
        if "sess" in clean and fam not in ("SE_01", "MX_01"):
            clean["sess"] = "all_clean"
        cores.append(clean)

    if len(cores) <= max_core:
        return cores

    # Strided selection preserves diversity across all modes/thresholds without exceeding cap
    step = len(cores) / float(max_core)
    idxs = [min(int(i * step), len(cores) - 1) for i in range(max_core)]
    return [cores[i] for i in dict.fromkeys(idxs)]


def build_wave3_family_grid(
    family: str,
    symbol: str = "SPXUSD",
    dir_modes: Optional[Sequence[str]] = None,
) -> List[Dict[str, Any]]:
    """
    Builds bounded (~144-216 config) asymmetric parameter grids for `IX_11..IX_15`
    and the 20 Wave 3 HTF Proven/Structural families (`CX_01..VX_02`).
    """
    _ism().validate_index_symbol(symbol)
    fam = str(family).strip().upper()
    dm_opts = _normalize_dir_modes(dir_modes)

    if fam == "IX_11":
        return _expand_wave3_grid(
            _W3_SPEC_RISK_EXITS,
            ix_sessions=("cash_full", "all"),
            dir_opts=dm_opts,
            ibs_th=(0.22, 0.30),
            flush_bars=(2, 3),
            reg_flt=("d1_guard", "ema50_100"),
            rsi_p=(3,),
            rsi_th=(32.0,),
        )

    if fam == "IX_12":
        return _expand_wave3_grid(
            _W3_SPEC_RISK_EXITS,
            ix_sessions=("cash_open", "cash_full"),
            dir_opts=dm_opts,
            mode=("cash_pullback", "cash_trend"),
            tom_win=("tom_27_04", "tom_28_03"),
            htf_flt=(0, 1),
        )

    if fam == "IX_13":
        return _expand_wave3_grid(
            _W3_SPEC_RISK_EXITS,
            ix_sessions=("cash_open", "cash_full"),
            dir_opts=dm_opts,
            mode=("turnaround_tue", "fri_drift_mon_rev"),
            wash_k=(0.35, 0.80),
            rsi_p=_IX13_RSI_PERIODS,
        )

    if fam == "IX_14":
        return _expand_wave3_grid(
            _W3_SPEC_RISK_EXITS,
            ix_sessions=("cash_open", "cash_full"),
            dir_opts=dm_opts,
            mode=("regime_switch", "gap_fill"),
            gap_th=(0.35, 0.65),
            er_min=(0.12, 0.22),
        )

    if fam == "IX_15":
        grid: List[Dict[str, Any]] = []
        for bb_k, kc_k in _IX15_BB_KC_PAIRS:
            for htf_flt in ("h4_align", "h4_d1_strict"):
                for trig in ("bb_break", "don10_break"):
                    for ix_sess in ("cash_full", "all"):
                        for dm in dm_opts:
                            for loss_cd, adv_cut, ex_m, sl_m, tp_m, mh, rf in _W3_SPEC_RISK_EXITS:
                                grid.append({
                                    "bb_k": float(bb_k),
                                    "kc_k": float(kc_k),
                                    "htf_flt": htf_flt,
                                    "trig": trig,
                                    "ix_sess": ix_sess,
                                    "dir_mode": dm,
                                    "loss_cd": int(loss_cd),
                                    "adv_cut": float(adv_cut),
                                    "exit_mode": ex_m,
                                    "sl_m": float(sl_m),
                                    "tp_m": float(tp_m),
                                    "max_hold": int(mh),
                                    "atr_max": 1.95,
                                    "roll_flat": int(rf),
                                })
        return grid

    if fam in WAVE3_HTF_ALL_FAMILIES:
        # Cap core variations at 12 (or 8 for 16-core sets) so total <= 216 configs/family
        cores = _extract_htf_core_entries(fam, max_core=12)
        n_c = len(cores)
        if n_c > 12:
            cores = cores[:12]
        elif n_c == 16:
            cores = cores[::2]

        is_swing = fam in _W3_SWING_HTF_SET
        if len(cores) <= 3:
            ix_sessions: Tuple[str, ...] = ("cash_full", "cash_open", "cash_pm", "all")
            risk_exits = _W3_HTF_SWING_RISK_EXITS_4 if is_swing else _W3_HTF_MR_RISK_EXITS_4
        elif len(cores) <= 4:
            ix_sessions = ("cash_full", "cash_open", "all")
            risk_exits = _W3_HTF_SWING_RISK_EXITS_4 if is_swing else _W3_HTF_MR_RISK_EXITS_4
        elif len(cores) <= 8:
            ix_sessions = ("cash_full", "all")
            risk_exits = _W3_HTF_SWING_RISK_EXITS_4 if is_swing else _W3_HTF_MR_RISK_EXITS_4
        else:
            ix_sessions = ("cash_full", "all")
            risk_exits = _W3_HTF_SWING_RISK_EXITS_3 if is_swing else _W3_HTF_MR_RISK_EXITS_3

        grid_htf: List[Dict[str, Any]] = []
        for core in cores:
            for ix_sess in ix_sessions:
                for dm in dm_opts:
                    for loss_cd, adv_cut, ex_m, sl_m, tp_m, mh, rf in risk_exits:
                        grid_htf.append({
                            **core,
                            "ix_sess": ix_sess,
                            "dir_mode": dm,
                            "loss_cd": int(loss_cd),
                            "adv_cut": float(adv_cut),
                            "exit_mode": ex_m,
                            "sl_m": float(sl_m),
                            "tp_m": float(tp_m),
                            "max_hold": int(mh),
                            "atr_max": float(core.get("atr_max", 1.85)),
                            "roll_flat": int(rf),
                        })
        return grid_htf

    raise ValueError(f"Unsupported Wave 3 family {family!r}; valid: {WAVE3_SPECIALIST_FAMILIES + WAVE3_HTF_ALL_FAMILIES}")


# ==============================================================================
# 4. Strictly Causal Indicator Precomputation (`IX_11..IX_15` + HTF Wave 3)
# ==============================================================================
def precompute_wave3_indicators(family: str, ctx: Dict[str, Any]) -> Dict[str, Any]:
    """
    Precomputes strictly causal indicators for `IX_11..IX_15` and the 20 Wave 3 HTF
    families (`CX_01..VX_02`). All computations are prefix-invariant (zero lookahead).
    """
    fam = str(family).strip().upper()
    if fam not in WAVE3_FAMILY_NAMES:
        raise ValueError(f"Unsupported Wave 3 family {family!r}")

    ism = _ism()
    safe_ctx = _build_safe_ctx(ctx)
    sym = ism.validate_index_symbol(safe_ctx["symbol"])
    n = int(safe_ctx["n"])

    if n == 0:
        empty_f = np.empty(0, dtype=np.float64)
        empty_b = np.zeros(0, dtype=bool)
        empty_i8 = np.empty(0, dtype=np.int8)
        empty_u8 = np.empty(0, dtype=np.uint8)
        return {
            "symbol": sym,
            "n": 0,
            "tf": int(safe_ctx["tf"]),
            "ps": float(safe_ctx["ps"]),
            "o": empty_f, "h": empty_f, "l": empty_f, "c": empty_f,
            "bo": empty_f, "bh": empty_f, "bl": empty_f, "bc": empty_f,
            "ao": empty_f, "ah": empty_f, "al": empty_f, "ac": empty_f,
            "sp": empty_f, "atr14": empty_f, "atr14_pips": empty_f,
            "o_hr": empty_i8, "c_hr": empty_i8, "c_dow": empty_i8, "dom": empty_i8,
            "fri_close": empty_u8, "week_end": empty_u8,
            "atr_rel": empty_f, "er20": empty_f, "h4_adx14": empty_f,
            "h4_bull": empty_b, "h4_bear": empty_b,
            "h4_not_strong_bear": empty_b, "h4_not_strong_bull": empty_b,
            "d1_bull": empty_b, "d1_bear": empty_b,
            "d1_not_runaway_bear": empty_b, "d1_not_runaway_bull": empty_b,
        }

    if fam in WAVE3_HTF_ALL_FAMILIES:
        ind = precompute_multiasset_indicators(fam, safe_ctx)
        for k in ("d1_bull", "d1_bear", "d1_not_runaway_bear", "d1_not_runaway_bull"):
            if k not in ind:
                ind[k] = np.asarray(safe_ctx[k], dtype=bool)
        if "cm" in safe_ctx and "cm" not in ind:
            ind["cm"] = safe_ctx["cm"]
        if "c_dow" not in ind:
            ind["c_dow"] = safe_ctx["c_dow"]
        if "dom" not in ind:
            ind["dom"] = _resolve_utc_dom(safe_ctx, ind, n)
        return ind

    # Specialist IX_11..IX_15 share canonical base arrays via TA_03 + causal session anchors
    ind = precompute_family_indicators("TA_03", safe_ctx)
    o, h, l, c = ind["o"], ind["h"], ind["l"], ind["c"]
    ind["c_dow"] = np.asarray(safe_ctx["c_dow"], dtype=np.int8)
    if "cm" in safe_ctx:
        ind["cm"] = safe_ctx["cm"]
    ind["dom"] = _resolve_utc_dom(safe_ctx, ind, n)
    for k in ("d1_bull", "d1_bear", "d1_not_runaway_bear", "d1_not_runaway_bull"):
        ind[k] = np.asarray(safe_ctx[k], dtype=bool)

    anchor = ism.INDEX_SESSION_ANCHORS[sym]
    lvl = ism.compute_anchored_session_levels(
        safe_ctx,
        open_hr=int(anchor["open_hr"]),
        close_hr=int(anchor["close_hr"]),
        lunch_hr=anchor.get("lunch_hr"),
    )
    ind.update(lvl)

    if fam == "IX_11":
        ibs = ind["ibs"]
        ind["ix11_ibs_ma2"] = sma(ibs, 2)
        ind["ix11_ibs_ma3"] = sma(ibs, 3)
        ind["ix11_pibs1"] = shift_past(ibs, 1)
        ind["ix11_e10"] = ema(c, 10)
        ind["ix11_e50"] = ema(c, 50)
        ind["ix11_e100"] = ema(c, 100)
        for rp in _IX11_RSI_PERIODS:
            ind[f"ix11_wrsi_{rp}"] = ism.causal_wilder_rsi(c, rp)

    elif fam == "IX_12":
        ind["ix12_e10"] = ema(c, 10)
        ind["ix12_e21"] = ema(c, 21)
        ind["ix12_e50"] = ema(c, 50)
        r3 = ism.causal_wilder_rsi(c, 3)
        ind["ix12_wrsi_3"] = r3
        ind["ix12_pwrsi_3"] = shift_past(r3, 1)

    elif fam == "IX_13":
        tf_min = int(safe_ctx["tf"])
        cm = safe_ctx.get("cm")
        if cm is not None and len(cm) == n:
            open_ms = np.asarray(cm, dtype=np.int64) - int(max(1, tf_min)) * 60_000
            day_id = (open_ms // 86_400_000).astype(np.int64)
            # Unix epoch 1970-01-01 was Thursday (dow=3)
            open_dow = ((day_id + 3) % 7).astype(np.int8)
        else:
            open_dow = np.asarray(ind["c_dow"], dtype=np.int8)
            day_id = np.zeros(n, dtype=np.int64)
            cur_d = 0
            for i in range(1, n):
                if open_dow[i] != open_dow[i - 1] or ind["o_hr"][i] < ind["o_hr"][i - 1]:
                    cur_d += 1
                day_id[i] = cur_d

        d_open, mon_o, mon_c, mon_ok = _causal_dow_levels_kernel(
            np.ascontiguousarray(o, dtype=np.float64),
            np.ascontiguousarray(c, dtype=np.float64),
            np.ascontiguousarray(day_id, dtype=np.int64),
            np.ascontiguousarray(open_dow, dtype=np.int8),
        )
        ind["ix13_day_open"] = d_open
        ind["ix13_mon_open"] = mon_o
        ind["ix13_mon_close"] = mon_c
        ind["ix13_mon_valid"] = mon_ok
        ind["ix13_e20"] = ema(c, 20)
        for rp in _IX13_RSI_PERIODS:
            rv = ism.causal_wilder_rsi(c, rp)
            ind[f"ix13_wrsi_{rp}"] = rv
            ind[f"ix13_pwrsi_{rp}"] = shift_past(rv, 1)

    elif fam == "IX_14":
        ind["ix14_e16"] = ema(c, 16)

    elif fam == "IX_15":
        for bb_k, kc_k in _IX15_BB_KC_PAIRS:
            tag = f"{bb_k:.2f}_{kc_k:.2f}"
            bb_mid, bb_up, bb_dn = bollinger(c, p=20, k=float(bb_k))
            kc_mid, kc_up, kc_dn = keltner(h, l, c, ema_p=20, atr_p=14, mult=float(kc_k))
            sqz = np.isfinite(bb_up) & np.isfinite(kc_up) & (bb_up <= kc_up) & (bb_dn >= kc_dn)
            sqz_f = sqz.astype(np.float64)
            sqz_was = (
                (shift_past(sqz_f, 1) == 1.0)
                | (shift_past(sqz_f, 2) == 1.0)
                | (shift_past(sqz_f, 3) == 1.0)
            )
            ind[f"ix15_bb_up_{tag}"] = bb_up
            ind[f"ix15_bb_dn_{tag}"] = bb_dn
            ind[f"ix15_kc_mid_{tag}"] = kc_mid
            ind[f"ix15_sqz_rel_{tag}"] = (~sqz) & sqz_was
        dh10, dl10 = donchian_prev(h, l, 10)
        ind["ix15_dh10"] = dh10
        ind["ix15_dl10"] = dl10
        ind["ix15_pc3"] = shift_past(c, 3)

    return ind


# ==============================================================================
# 5. Signal Generators (`IX_11..IX_15`) & Unified Raw Entry Dispatcher
# ==============================================================================
def _signals_ix11(
    ind: Dict[str, Any], params: Dict[str, Any], base: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    c, ibs = ind["c"], ind["ibs"]
    ph, pl = ind["prev_h"], ind["prev_l"]
    e10, e50, e100 = ind["ix11_e10"], ind["ix11_e50"], ind["ix11_e100"]

    sym = str(ind.get("symbol", "SPXUSD")).upper()
    tf_min = int(ind["tf"])
    sess_key = str(params.get("ix_sess", params.get("sess", "cash_full")))
    sess_ok = _ism().index_session_mask(ind["o_hr"], sym, sess_key, tf_min)

    ibs_th = float(params.get("ibs_th", 0.25))
    fb = int(params.get("flush_bars", 2))
    rp = int(params.get("rsi_p", 3))
    r_th = float(params.get("rsi_th", 32.0))
    r_val = ind.get(f"ix11_wrsi_{rp}")
    if r_val is None:
        r_val = _ism().causal_wilder_rsi(c, rp)

    if fb >= 3:
        ibs_ma = ind["ix11_ibs_ma3"]
        flush_l = np.isfinite(ibs_ma) & (ibs_ma <= ibs_th + 0.06) & np.isfinite(ibs) & (ibs <= ibs_th + 0.14)
        flush_s = np.isfinite(ibs_ma) & (ibs_ma >= 1.0 - ibs_th - 0.06) & np.isfinite(ibs) & (ibs >= 1.0 - ibs_th - 0.14)
    else:
        ibs_ma = ind["ix11_ibs_ma2"]
        flush_l = np.isfinite(ibs_ma) & (ibs_ma <= ibs_th) & np.isfinite(ibs) & (ibs <= ibs_th + 0.10)
        flush_s = np.isfinite(ibs_ma) & (ibs_ma >= 1.0 - ibs_th) & np.isfinite(ibs) & (ibs >= 1.0 - ibs_th - 0.10)

    if str(params.get("reg_flt", "d1_guard")) == "ema50_100":
        reg_l = np.isfinite(e100) & np.isfinite(e50) & (e50 > e100) & (c > e100)
        reg_s = np.isfinite(e100) & np.isfinite(e50) & (e50 < e100) & (c < e100)
    else:
        reg_l = ind["d1_not_runaway_bear"] & ind["h4_not_strong_bear"]
        reg_s = ind["d1_not_runaway_bull"] & ind["h4_not_strong_bull"]

    valid_l = np.isfinite(e10) & (c < e10) & np.isfinite(r_val) & (r_val <= r_th)
    valid_s = np.isfinite(e10) & (c > e10) & np.isfinite(r_val) & (r_val >= 100.0 - r_th)

    sig_l = base & sess_ok & reg_l & flush_l & valid_l
    sig_s = base & sess_ok & reg_s & flush_s & valid_s

    el = (
        (np.isfinite(ph) & (c > ph))
        | (np.isfinite(e10) & (c >= e10) & (ibs >= 0.60))
        | (np.isfinite(r_val) & (r_val >= 72.0))
    ).astype(np.uint8)
    exs = (
        (np.isfinite(pl) & (c < pl))
        | (np.isfinite(e10) & (c <= e10) & (ibs <= 0.40))
        | (np.isfinite(r_val) & (r_val <= 28.0))
    ).astype(np.uint8)
    return sig_l, sig_s, el, exs


def _signals_ix12(
    ind: Dict[str, Any], params: Dict[str, Any], base: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    o, l, h, c, ibs = ind["o"], ind["l"], ind["h"], ind["c"], ind["ibs"]
    atr14, dom = ind["atr14"], ind["dom"]
    e10, e21, e50 = ind["ix12_e10"], ind["ix12_e21"], ind["ix12_e50"]
    r3, vw = ind["ix12_wrsi_3"], ind["cash_vwap"]

    sym = str(ind.get("symbol", "SPXUSD")).upper()
    tf_min = int(ind["tf"])
    sess_key = str(params.get("ix_sess", params.get("sess", "cash_full")))
    sess_ok = _ism().index_session_mask(ind["o_hr"], sym, sess_key, tf_min)

    if str(params.get("tom_win", "tom_27_04")) == "tom_28_03":
        cal_ok = (dom >= 28) | (dom <= 3)
    else:
        cal_ok = (dom >= 27) | (dom <= 4)

    if int(params.get("htf_flt", 0)) == 1:
        htf_l = ind["h4_bull"] & ind["d1_not_runaway_bear"]
        htf_s = ind["h4_bear"] & ind["d1_not_runaway_bull"]
    else:
        htf_l = ind["h4_not_strong_bear"] & ind["d1_not_runaway_bear"]
        htf_s = ind["h4_not_strong_bull"] & ind["d1_not_runaway_bull"]

    if str(params.get("mode", "cash_pullback")) == "cash_trend":
        ref_px = np.where(np.isfinite(vw), vw, e50)
        sig_l = (
            base & sess_ok & cal_ok & htf_l
            & np.isfinite(ref_px) & np.isfinite(e10) & np.isfinite(e21)
            & (c > ref_px) & (c > e21) & (e10 > e21) & (c > o) & (ibs >= 0.55)
        )
        sig_s = (
            base & sess_ok & cal_ok & htf_s
            & np.isfinite(ref_px) & np.isfinite(e10) & np.isfinite(e21)
            & (c < ref_px) & (c < e21) & (e10 < e21) & (c < o) & (ibs <= 0.45)
        )
    else:
        pb_l = np.isfinite(e21) & np.isfinite(atr14) & ((l <= e21 + 0.30 * atr14) | (np.isfinite(r3) & (r3 <= 40.0)))
        pb_s = np.isfinite(e21) & np.isfinite(atr14) & ((h >= e21 - 0.30 * atr14) | (np.isfinite(r3) & (r3 >= 60.0)))
        sig_l = base & sess_ok & cal_ok & htf_l & pb_l & np.isfinite(e50) & (c > e50) & (c > o) & (ibs >= 0.54)
        sig_s = base & sess_ok & cal_ok & htf_s & pb_s & np.isfinite(e50) & (c < e50) & (c < o) & (ibs <= 0.46)

    el = (np.isfinite(e21) & (c < e21)).astype(np.uint8)
    exs = (np.isfinite(e21) & (c > e21)).astype(np.uint8)
    return sig_l, sig_s, el, exs


def _signals_ix13(
    ind: Dict[str, Any], params: Dict[str, Any], base: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    o, c, ibs = ind["o"], ind["c"], ind["ibs"]
    atr14, c_dow = ind["atr14"], ind["c_dow"]
    d_open = ind["ix13_day_open"]
    mon_o, mon_c, mon_ok = ind["ix13_mon_open"], ind["ix13_mon_close"], ind["ix13_mon_valid"]
    e20 = ind["ix13_e20"]

    sym = str(ind.get("symbol", "SPXUSD")).upper()
    tf_min = int(ind["tf"])
    sess_key = str(params.get("ix_sess", params.get("sess", "cash_full")))
    sess_ok = _ism().index_session_mask(ind["o_hr"], sym, sess_key, tf_min)

    wash_k = float(params.get("wash_k", 0.50))
    rp = int(params.get("rsi_p", 3))
    r_val = ind.get(f"ix13_wrsi_{rp}")
    pr_val = ind.get(f"ix13_pwrsi_{rp}")
    if r_val is None:
        r_val = _ism().causal_wilder_rsi(c, rp)
        pr_val = shift_past(r_val, 1)

    atr_safe = np.maximum(atr14, 1e-12)
    rsi_turn_l = np.isfinite(r_val) & np.isfinite(pr_val) & (pr_val <= 45.0) & (r_val > pr_val)
    rsi_turn_s = np.isfinite(r_val) & np.isfinite(pr_val) & (pr_val >= 55.0) & (r_val < pr_val)

    if str(params.get("mode", "turnaround_tue")) == "turnaround_tue":
        tue_wed = (c_dow == 1) | (c_dow == 2)
        mon_ret_atr = (mon_c - mon_o) / atr_safe
        wash_l = mon_ok & np.isfinite(mon_ret_atr) & (mon_ret_atr <= -wash_k)
        wash_s = mon_ok & np.isfinite(mon_ret_atr) & (mon_ret_atr >= wash_k)
        sig_l = base & sess_ok & tue_wed & wash_l & rsi_turn_l & (c > o) & (ibs >= 0.54) & ind["h4_not_strong_bear"]
        sig_s = base & sess_ok & tue_wed & wash_s & rsi_turn_s & (c < o) & (ibs <= 0.46) & ind["h4_not_strong_bull"]
        el = (np.isfinite(r_val) & (r_val >= 75.0)).astype(np.uint8)
        exs = (np.isfinite(r_val) & (r_val <= 25.0)).astype(np.uint8)
    else:
        day_ret_atr = (c - d_open) / atr_safe
        mon_rev_l = (c_dow == 0) & np.isfinite(day_ret_atr) & (day_ret_atr <= -wash_k) & np.isfinite(r_val) & (r_val <= 40.0) & (c > o) & (ibs >= 0.54) & ind["h4_not_strong_bear"]
        mon_rev_s = (c_dow == 0) & np.isfinite(day_ret_atr) & (day_ret_atr >= wash_k) & np.isfinite(r_val) & (r_val >= 60.0) & (c < o) & (ibs <= 0.46) & ind["h4_not_strong_bull"]
        fri_l = (c_dow == 4) & np.isfinite(e20) & (c > e20) & (c > o) & (ibs >= 0.56) & ind["h4_bull"]
        fri_s = (c_dow == 4) & np.isfinite(e20) & (c < e20) & (c < o) & (ibs <= 0.44) & ind["h4_bear"]
        sig_l = base & sess_ok & (mon_rev_l | fri_l)
        sig_s = base & sess_ok & (mon_rev_s | fri_s)
        el = ((np.isfinite(r_val) & (r_val >= 78.0)) | (np.isfinite(e20) & (c < e20) & (c < o))).astype(np.uint8)
        exs = ((np.isfinite(r_val) & (r_val <= 22.0)) | (np.isfinite(e20) & (c > e20) & (c > o))).astype(np.uint8)
    return sig_l, sig_s, el, exs


def _signals_ix14(
    ind: Dict[str, Any], params: Dict[str, Any], base: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    o, c, ibs = ind["o"], ind["c"], ind["ibs"]
    atr14, br = ind["atr14"], ind["body_ratio"]
    p_cc, p_ok, c_open = ind["prev_cash_c"], ind["prev_cash_valid"], ind["cash_day_open"]
    e16 = ind["ix14_e16"]

    sym = str(ind.get("symbol", "SPXUSD")).upper()
    tf_min = int(ind["tf"])
    sess_key = str(params.get("ix_sess", params.get("sess", "cash_open")))
    sess_ok = _ism().index_session_mask(ind["o_hr"], sym, sess_key, tf_min)

    gap_th = float(params.get("gap_th", 0.45))
    er_min = float(params.get("er_min", 0.14))
    gap_atr = (c_open - p_cc) / np.maximum(atr14, 1e-12)
    valid_gap = p_ok & np.isfinite(c_open) & np.isfinite(p_cc) & np.isfinite(gap_atr)

    # Small stretched gaps fade toward prior completed cash close
    fade_l = valid_gap & (gap_atr <= -0.15) & (gap_atr > -gap_th) & (c < p_cc) & (c > o) & (ibs >= 0.54) & ind["h4_not_strong_bear"]
    fade_s = valid_gap & (gap_atr >= 0.15) & (gap_atr < gap_th) & (c > p_cc) & (c < o) & (ibs <= 0.46) & ind["h4_not_strong_bull"]

    if str(params.get("mode", "regime_switch")) == "gap_fill":
        hi_cap = max(gap_th + 0.45, 0.85)
        sig_l = base & sess_ok & valid_gap & (gap_atr <= -0.15) & (gap_atr >= -hi_cap) & (c < p_cc) & (c > o) & (ibs >= 0.54) & ind["h4_not_strong_bear"]
        sig_s = base & sess_ok & valid_gap & (gap_atr >= 0.15) & (gap_atr <= hi_cap) & (c > p_cc) & (c < o) & (ibs <= 0.46) & ind["h4_not_strong_bull"]
        el = (np.isfinite(p_cc) & (c >= p_cc)).astype(np.uint8)
        exs = (np.isfinite(p_cc) & (c <= p_cc)).astype(np.uint8)
    else:
        er_ok = ind["er20"] >= er_min
        go_l = valid_gap & er_ok & (gap_atr >= gap_th) & (c > c_open) & (c > p_cc) & (c > o) & (ibs >= 0.56) & (br >= 0.35) & ind["h4_bull"]
        go_s = valid_gap & er_ok & (gap_atr <= -gap_th) & (c < c_open) & (c < p_cc) & (c < o) & (ibs <= 0.44) & (br >= 0.35) & ind["h4_bear"]
        sig_l = base & sess_ok & (fade_l | go_l)
        sig_s = base & sess_ok & (fade_s | go_s)
        is_large = valid_gap & (np.abs(gap_atr) >= gap_th)
        el = np.where(is_large, np.isfinite(e16) & (c < e16), np.isfinite(p_cc) & (c >= p_cc)).astype(np.uint8)
        exs = np.where(is_large, np.isfinite(e16) & (c > e16), np.isfinite(p_cc) & (c <= p_cc)).astype(np.uint8)
    return sig_l, sig_s, el, exs


def _signals_ix15(
    ind: Dict[str, Any], params: Dict[str, Any], base: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    o, h, l, c, ibs = ind["o"], ind["h"], ind["l"], ind["c"], ind["ibs"]
    dh10, dl10, pc3 = ind["ix15_dh10"], ind["ix15_dl10"], ind["ix15_pc3"]

    sym = str(ind.get("symbol", "SPXUSD")).upper()
    tf_min = int(ind["tf"])
    sess_key = str(params.get("ix_sess", params.get("sess", "cash_full")))
    sess_ok = _ism().index_session_mask(ind["o_hr"], sym, sess_key, tf_min)

    bb_k = float(params.get("bb_k", 2.0))
    kc_k = float(params.get("kc_k", 1.5))
    tag = f"{bb_k:.2f}_{kc_k:.2f}"
    if f"ix15_sqz_rel_{tag}" in ind:
        bb_up = ind[f"ix15_bb_up_{tag}"]
        bb_dn = ind[f"ix15_bb_dn_{tag}"]
        kc_mid = ind[f"ix15_kc_mid_{tag}"]
        sqz_rel = ind[f"ix15_sqz_rel_{tag}"]
    else:
        _, bb_up, bb_dn = bollinger(c, p=20, k=bb_k)
        kc_mid, kc_up, kc_dn = keltner(h, l, c, ema_p=20, atr_p=14, mult=kc_k)
        sqz = np.isfinite(bb_up) & np.isfinite(kc_up) & (bb_up <= kc_up) & (bb_dn >= kc_dn)
        sqz_f = sqz.astype(np.float64)
        sqz_was = (shift_past(sqz_f, 1) == 1.0) | (shift_past(sqz_f, 2) == 1.0) | (shift_past(sqz_f, 3) == 1.0)
        sqz_rel = (~sqz) & sqz_was

    if str(params.get("htf_flt", "h4_align")) == "h4_d1_strict":
        htf_l = ind["h4_bull"] & ind["d1_bull"]
        htf_s = ind["h4_bear"] & ind["d1_bear"]
    else:
        htf_l = ind["h4_bull"] & ind["d1_not_runaway_bear"]
        htf_s = ind["h4_bear"] & ind["d1_not_runaway_bull"]

    if str(params.get("trig", "bb_break")) == "don10_break":
        brk_l = np.isfinite(dh10) & (c > dh10)
        brk_s = np.isfinite(dl10) & (c < dl10)
    else:
        brk_l = np.isfinite(bb_up) & (c > bb_up)
        brk_s = np.isfinite(bb_dn) & (c < bb_dn)

    mom_l = np.isfinite(kc_mid) & np.isfinite(pc3) & (c > kc_mid) & (c > pc3) & (c > o) & (ibs >= 0.54)
    mom_s = np.isfinite(kc_mid) & np.isfinite(pc3) & (c < kc_mid) & (c < pc3) & (c < o) & (ibs <= 0.46)

    sig_l = base & sess_ok & sqz_rel & brk_l & mom_l & htf_l
    sig_s = base & sess_ok & sqz_rel & brk_s & mom_s & htf_s
    el = (np.isfinite(kc_mid) & (c < kc_mid)).astype(np.uint8)
    exs = (np.isfinite(kc_mid) & (c > kc_mid)).astype(np.uint8)
    return sig_l, sig_s, el, exs


_WAVE3_SIGNAL_MAP = {
    "IX_11": _signals_ix11,
    "IX_12": _signals_ix12,
    "IX_13": _signals_ix13,
    "IX_14": _signals_ix14,
    "IX_15": _signals_ix15,
}


def compute_wave3_raw_entries(
    family: str,
    ind: Dict[str, Any],
    params: Dict[str, Any],
    max_sp: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """
    Computes strictly causal raw entry signals `(es, el, ex_s, cnt)` for `IX_11..IX_15`
    and the 20 Wave 3 HTF Proven/Structural families (`CX_01..VX_02`), returning
    `es` (`int8` in `{-1, 0, 1}`), `el`/`ex_s` (`uint8` in `{0, 1}`), and non-zero count.
    """
    ism = _ism()
    fam = str(family).strip().upper()
    if fam not in WAVE3_FAMILY_NAMES:
        raise ValueError(f"Unsupported Wave 3 family {family!r}")

    sym = ism.validate_index_symbol(str(ind.get("symbol", "SPXUSD")))
    spec = ism.get_index_asset_spec(sym)
    max_sl_p = float(spec["max_sl_pips"])
    n = int(ind["n"])

    if n <= 0:
        return (
            np.zeros(0, dtype=np.int8),
            np.zeros(0, dtype=np.uint8),
            np.zeros(0, dtype=np.uint8),
            0,
        )

    dir_mode = str(params.get("dir_mode", "both")).strip().lower()
    if dir_mode not in _VALID_DIR_MODES:
        raise ValueError(f"Invalid dir_mode={dir_mode!r}; expected {_VALID_DIR_MODES}")

    if fam in _WAVE3_SIGNAL_MAP:
        sp = ind["sp"]
        atr14_p = ind["atr14_pips"]
        amax = float(params.get("atr_max", 1.95))
        sl_m_f = float(params.get("sl_m", 1.4))
        base_ok = (
            np.isfinite(atr14_p)
            & (ind["atr_rel"] <= amax)
            & (atr14_p * sl_m_f <= max_sl_p * 1.85)
            & (sp <= float(max_sp))
        )
        sig_l, sig_s, el, ex_s = dispatch_family_signals(fam, ind, params, base_ok, _WAVE3_SIGNAL_MAP)
        sig_l, sig_s = ism._apply_dir_mode(sig_l, sig_s, dir_mode)
        es = np.zeros(n, dtype=np.int8)
        es[sig_l & ~sig_s] = 1
        es[sig_s & ~sig_l] = -1
        return es, np.asarray(el, dtype=np.uint8), np.asarray(ex_s, dtype=np.uint8), int(np.count_nonzero(es))

    # Proven / Structural HTF families: compute via Plan 3 adapter then enforce Index cash & dir_mode
    es, el, ex_s, _ = compute_multiasset_raw_entries(fam, ind, params, max_sp)
    if "ix_sess" in params:
        s_mask = ism.index_session_mask(ind["o_hr"], sym, str(params["ix_sess"]), int(ind["tf"]))
        es = np.where(s_mask, es, np.int8(0)).astype(np.int8)
    if dir_mode == "long_only":
        es = np.where(es == 1, es, np.int8(0)).astype(np.int8)
    elif dir_mode == "short_only":
        es = np.where(es == -1, es, np.int8(0)).astype(np.int8)
    return es, np.asarray(el, dtype=np.uint8), np.asarray(ex_s, dtype=np.uint8), int(np.count_nonzero(es))


__all__ = [
    "WAVE3_SPECIALIST_FAMILIES",
    "WAVE3_SPECIALIST_NAMES",
    "WAVE3_HTF_PROVEN_FAMILIES",
    "WAVE3_HTF_STRUCT_FAMILIES",
    "WAVE3_HTF_ALL_FAMILIES",
    "WAVE3_FAMILY_NAMES",
    "build_wave3_family_grid",
    "precompute_wave3_indicators",
    "compute_wave3_raw_entries",
]
