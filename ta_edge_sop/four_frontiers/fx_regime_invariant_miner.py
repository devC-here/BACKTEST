#!/usr/bin/env python3
"""
Self-Normalized & Cross-FX Universal Regime-Invariant Structural Miner
(`ta_edge_sop/four_frontiers/fx_regime_invariant_miner.py`)
==============================================================================
Strictly-causal, regime-invariant Discovery and blind raw-tick Dual-Era Holdout
certifier targeting the 5 new FX pairs (`EURGBP`, `EURCHF`, `GBPNZD`, `AUDNZD`,
`NZDCHF`) via Dual-Era Holdout `grade_dual_era_viability(..., stage="HOLDOUT")`
(`>= 5.00%` combined annual return).

Design guarantees:
  - Every entry threshold uses rolling causal 200-bar percentile ranks, volatility
    ratios (Garman-Klass `vol20 / vol100`, Kaufman ER, ATR ratios), or
    self-normalized spread-to-ATR gating (`spread / ATR <= rolling_median(200)`)
    so signals survive both low-vol 2015-2019 and high-vol 2021-2026 regimes.
  - All rolling percentiles, weekly opens, 5-day midpoints, Asian boxes, and
    FX clock anchors are strictly causal (`rolling(...).rank(pct=True)` /
    `shift_past` / bar-by-bar state; zero centering, zero whole-segment quantiles).
  - Two-layer anti-overfit pipeline:
      Layer 1: Cross-FX Universal Screen across target FX pairs (`Seg 0..3`,
               `rollover_flat=0`, `target_risk_usd=85.0`), tracking
               `cross_fx_pass_count` (`seg_a["net"] > 0`, `seg_b["net"] > 0`,
               `pos_halves >= 3`) and strongly rewarding `cross_fx_pass_count >= 3`.
      Layer 2: Per-symbol 8-profile Hope Refiner (`target_risk_usd in (85,95,105)`)
               -> `2X`/`3X` M15 composites (`_merge_composite_m15_kernel_v2`) across
               `trail in (False, True)` and `(loss_cd, adv_cut) in ((0,0.0),(3,0.75))`
               with `pos_halves >= 3`, `rollover_flat=-1`, worst-era ranking,
               `< 25%` overlap vs existing strategies -> Gate-0
               `smoke_test_rendered_strategy` (`0` violations) -> Sequential
               (`workers=1`) Blind Dual-Era Raw-Tick Holdout (`1.0x` + `1.35x`
               spread + `0.35p` slip) -> standalone `.py` & JSON reports.
"""
from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import ast
from collections import defaultdict
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ta_edge_sop.four_frontiers.new5_fx_specialist_miner import (  # noqa: E402
    _evaluate_fxs_holdout,  # noqa: F401
    _find_week_file,  # noqa: F401
    _load_chunk_ticks,
    _load_existing_seeds_safe,
    _safe_load_ticks,
    _sym_overlap_pct,
    _widen_spread,
    load_symbol_discovery_tf_segments,
    resolve_fx_disc_m15_paths as _base_resolve_fx_disc_m15_paths,
    resolve_fx_vault_dirs as _base_resolve_fx_vault_dirs,
)
from ta_edge_sop.intraday_families_10yr import (  # noqa: E402
    _exit_flags_from_mode,
    _get_symbol_exec_params,
    _merge_composite_m15_kernel_v2,
)
from ta_edge_sop.lib import (  # noqa: E402
    DEFAULT_SPREAD_LIMITS,
    atr,
    body_ratio,
    calc_ibs,
    cartesian_grid,
    donchian_prev,
    efficiency_ratio,
    ema,
    garman_klass_vol,
    rsi,
    shift_past,
    zscore,
)
from ta_edge_sop.ta_core import (  # noqa: E402
    CERTIFIED_TIERS,
    build_dynamic_exit_signals_v3,
    compute_account_metrics,
    compute_causal_week_end,
    evaluate_ta_candidate,
    grade_dual_era_viability,
    max_same_symbol_seed_overlap_pct,
    smoke_test_rendered_strategy,
)
from tick_engine.core.causal_bars import (  # noqa: E402
    align_htf_to_ltf,
    build_causal_time_bars,
    get_session_dates,
    get_session_hours,
    resample_causal_bars,
)
from tick_engine.core.config import PIP_SIZES, PIP_VALUES_USD  # noqa: E402
from tick_engine.core.engine import TICK_DTYPE, run_matching_loop  # noqa: E402

TARGET_5_NEW_FX: Tuple[str, ...] = ("EURGBP", "EURCHF", "GBPNZD", "AUDNZD", "NZDCHF")
FORBIDDEN_SYMBOLS = frozenset({"USDJPY", "USATECHIDXUSD", "NSXUSD", "AUDCAD", "EURNZD", "GBPCHF", "NZDCAD"})

FRI_FAMILIES: Tuple[str, ...] = (
    "FRI_01", "FRI_02", "FRI_03", "FRI_04",
    "FRI_05", "FRI_06", "FRI_07", "FRI_08",
)

FRI_FAMILY_NAMES: Dict[str, str] = {
    "FRI_01": "PCT_DONCHIAN_BREAK_VOL_PULLBACK",
    "FRI_02": "GK_VOL_RATIO_ER_REGIME_SWITCH",
    "FRI_03": "CAUSAL_WEEK_OPEN_5D_MID_PCT_REV",
    "FRI_04": "FX_CLOCK_EURO_OPEN_16_FIX",
    "FRI_05": "RANGE_EXPANSION_EXHAUSTION_SNAP",
    "FRI_06": "MTF_ANTICHA_SPREAD_ATR_PULLBACK",
    "FRI_07": "CAUSAL_ASIAN_BOX_LONDON_SWEEP",
    "FRI_08": "DOW_FLOW_ATR_PCT_CLAMPED_PB",
}

FRI_FAMILY_TFS: Dict[str, Tuple[int, ...]] = {
    "FRI_01": (60, 120, 180, 240),
    "FRI_02": (60, 120, 180, 240),
    "FRI_03": (60, 120, 180, 240),
    "FRI_04": (30, 60, 120),
    "FRI_05": (60, 120, 180, 240),
    "FRI_06": (60, 120, 180, 240),
    "FRI_07": (30, 60, 120),
    "FRI_08": (30, 60, 120, 180),
}

VALID_EXIT_MODES: Tuple[str, ...] = ("tp_time", "be_ratchet", "chandelier_22", "ind_exit", "tp_stale")
VALID_EXIT_SET = frozenset(VALID_EXIT_MODES)

HOPE_PROFILES: Tuple[Tuple[str, float, float, int, float, str], ...] = (
    ("be_ratchet", 1.3, 3.0, 22, 85.0, "base"),
    ("be_ratchet", 1.5, 3.6, 28, 95.0, "candle_confirm"),
    ("chandelier_22", 1.5, 4.2, 32, 105.0, "base"),
    ("chandelier_22", 1.6, 4.6, 36, 95.0, "wick_or_body"),
    ("ind_exit", 1.4, 3.2, 24, 85.0, "candle_confirm"),
    ("ind_exit", 1.5, 3.6, 28, 105.0, "sp_atr_tight"),
    ("tp_stale", 1.4, 3.0, 22, 95.0, "wick_or_body"),
    ("tp_time", 1.5, 3.4, 24, 85.0, "sp_atr_tight"),
)

WARMUP_PREV_WEEKS = 8
HOLDOUT_CHUNK_WEEKS = 20
ROLL_PCT_WINDOW = 200
ROLL_PCT_MIN_P = 40


def _validate_target_symbols(symbols: Sequence[str]) -> List[str]:
    out: List[str] = []
    for raw in symbols:
        sym = str(raw).strip().upper()
        if not sym:
            continue
        if sym in FORBIDDEN_SYMBOLS:
            raise ValueError(f"Forbidden symbol requested: {sym}")
        out.append(sym)
    return out


def resolve_fx_vault_dirs(input_root: Path = Path("/kaggle/input")) -> Dict[str, Path]:
    """Symlink-safe vault resolver raising `RuntimeError` if 0 target FX vaults are found."""
    found = _base_resolve_fx_vault_dirs(input_root)
    clean = {k: v for k, v in found.items() if k not in FORBIDDEN_SYMBOLS}
    if not clean:
        raise RuntimeError(f"Found 0 FX vault directories under {input_root}")
    return clean


def resolve_fx_disc_m15_paths(input_root: Path = Path("/kaggle/input")) -> Dict[str, Path]:
    """Symlink-safe Discovery M15 parquet resolver excluding forbidden symbols."""
    found = _base_resolve_fx_disc_m15_paths(input_root)
    return {k: v for k, v in found.items() if k not in FORBIDDEN_SYMBOLS}


def _detect_accelerator() -> Tuple[str, str]:
    n_cpus = os.cpu_count() or 4
    try:
        import torch  # noqa: WPS433
        if torch.cuda.is_available():
            return "CUDA", f"{torch.cuda.get_device_name(0)} ({n_cpus} host vCPUs)"
    except Exception:
        pass
    try:
        import jax  # noqa: WPS433
        devs = jax.devices()
        if any("tpu" in str(d).lower() for d in devs):
            return "TPU", f"JAX TPU ({len(devs)} cores, {n_cpus} host vCPUs)"
    except Exception:
        pass
    return "CPU", f"CPU ({n_cpus} vCPUs)"


# ==============================================================================
# 1. Strictly Causal Self-Normalized Indicator & Session Primitives
# ==============================================================================
def _rolling_pct_rank(arr: np.ndarray, window: int = ROLL_PCT_WINDOW, min_p: int = ROLL_PCT_MIN_P) -> np.ndarray:
    """Strictly causal trailing percentile rank in `(0, 1]` using past/current window only."""
    s = pd.Series(np.asarray(arr, dtype=np.float64), dtype=np.float64)
    return s.rolling(int(window), min_periods=int(min_p)).rank(pct=True).to_numpy(np.float64)


def _rolling_median(arr: np.ndarray, window: int = ROLL_PCT_WINDOW, min_p: int = ROLL_PCT_MIN_P) -> np.ndarray:
    """Strictly causal trailing rolling median."""
    s = pd.Series(np.asarray(arr, dtype=np.float64), dtype=np.float64)
    return s.rolling(int(window), min_periods=int(min_p)).median().to_numpy(np.float64)


def _causal_open_dow(cm: np.ndarray, tf_min: int) -> np.ndarray:
    """Bar-open UTC day-of-week (`0=Mon..6=Sun`) computed causally from bar close ms."""
    if len(cm) == 0:
        return np.empty(0, dtype=np.int8)
    open_ms = np.asarray(cm, dtype=np.int64) - int(tf_min) * 60_000
    return pd.to_datetime(open_ms, unit="ms").dayofweek.to_numpy(np.int8)


def _causal_weekly_open(o: np.ndarray, cm: np.ndarray, tf_min: int) -> np.ndarray:
    """
    Strictly causal FX weekly open price using bar-open day-of-week (merging
    Sunday evening open bars `dow == 6` into Monday trading week `0`) and
    weekend gap boundaries (`> 18h`) without future peeking.
    """
    n = len(o)
    if n == 0:
        return np.empty(0, dtype=np.float64)
    o_arr = np.asarray(o, dtype=np.float64)
    cm_arr = np.asarray(cm, dtype=np.int64)
    o_dow = _causal_open_dow(cm_arr, tf_min)
    fx_dow = np.where(o_dow == 6, 0, o_dow).astype(np.int8)

    wk_open = np.empty(n, dtype=np.float64)
    cur_open = float(o_arr[0])
    wk_open[0] = cur_open
    gap_ms = 18 * 3600_000
    for i in range(1, n):
        if (fx_dow[i] < fx_dow[i - 1]) or ((cm_arr[i] - cm_arr[i - 1]) > gap_ms):
            cur_open = float(o_arr[i])
        wk_open[i] = cur_open
    return wk_open


def _compute_causal_session_hlc(
    bars: pd.DataFrame,
    tf_min: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Strictly causal prior-day and prior-5-day completed-session High/Low/Close."""
    n = len(bars)
    prev_h = np.full(n, np.nan, dtype=np.float64)
    prev_l = np.full(n, np.nan, dtype=np.float64)
    prev_c = np.full(n, np.nan, dtype=np.float64)
    prev5_h = np.full(n, np.nan, dtype=np.float64)
    prev5_l = np.full(n, np.nan, dtype=np.float64)
    if n == 0:
        return prev_h, prev_l, prev_c, prev5_h, prev5_l

    dates = get_session_dates(bars, timeframe_min=tf_min)
    h = bars["high"].to_numpy(np.float64)
    l = bars["low"].to_numpy(np.float64)
    c = bars["close"].to_numpy(np.float64)

    cur_d = dates[0]
    cur_h = float(h[0])
    cur_l = float(l[0])
    cur_c = float(c[0])
    cur_cnt = 1
    history: List[Tuple[float, float, float]] = []

    for i in range(1, n):
        d = dates[i]
        if d != cur_d:
            if cur_cnt >= 2:
                history.append((cur_h, cur_l, cur_c))
                if len(history) > 5:
                    history.pop(0)
            cur_d = d
            cur_h = float(h[i])
            cur_l = float(l[i])
            cur_c = float(c[i])
            cur_cnt = 1
        else:
            if h[i] > cur_h:
                cur_h = float(h[i])
            if l[i] < cur_l:
                cur_l = float(l[i])
            cur_c = float(c[i])
            cur_cnt += 1

        if history:
            prev_h[i] = history[-1][0]
            prev_l[i] = history[-1][1]
            prev_c[i] = history[-1][2]
            prev5_h[i] = max(x[0] for x in history)
            prev5_l[i] = min(x[1] for x in history)

    return prev_h, prev_l, prev_c, prev5_h, prev5_l


def _compute_causal_asian_box(
    h: np.ndarray,
    l: np.ndarray,
    o_hr: np.ndarray,
    session_dates: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Strictly causal Asian session box (`00:00-06:00 UTC`, bars with `0 <= o_hr <= 5`).
    Freezes `(asia_h, asia_l)` once the session passes `06:00 UTC` (`o_hr >= 6`).
    """
    n = len(h)
    box_h = np.full(n, np.nan, dtype=np.float64)
    box_l = np.full(n, np.nan, dtype=np.float64)
    box_valid = np.zeros(n, dtype=bool)
    if n == 0:
        return box_h, box_l, box_valid

    cur_d = session_dates[0]
    ah = -1e18
    al = 1e18
    cnt = 0

    for i in range(n):
        d = session_dates[i]
        if d != cur_d:
            cur_d = d
            ah = -1e18
            al = 1e18
            cnt = 0
        hr = int(o_hr[i])
        if 0 <= hr <= 5:
            hi = float(h[i])
            lo = float(l[i])
            if hi > ah:
                ah = hi
            if lo < al:
                al = lo
            cnt += 1
        elif cnt >= 2 and ah > al and hr >= 6:
            box_h[i] = ah
            box_l[i] = al
            box_valid[i] = True

    return box_h, box_l, box_valid


def _compute_causal_day_open_drift(
    o: np.ndarray,
    c: np.ndarray,
    a14: np.ndarray,
    o_hr: np.ndarray,
    session_dates: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Strictly causal intraday open price, normalized drift `(c - day_o)/a14`, and pre-fix drift."""
    n = len(o)
    day_o = np.full(n, np.nan, dtype=np.float64)
    day_drift = np.full(n, np.nan, dtype=np.float64)
    pre_fix_drift = np.full(n, np.nan, dtype=np.float64)
    if n == 0:
        return day_o, day_drift, pre_fix_drift

    cur_d = session_dates[0]
    cur_open = float(o[0])
    cur_prefix = np.nan

    for i in range(n):
        d = session_dates[i]
        if d != cur_d:
            cur_d = d
            cur_open = float(o[i])
            cur_prefix = np.nan
        day_o[i] = cur_open
        ai = float(a14[i])
        if np.isfinite(ai) and ai > 1e-12:
            drift = (float(c[i]) - cur_open) / ai
            day_drift[i] = drift
            if int(o_hr[i]) < 16:
                cur_prefix = drift
            pre_fix_drift[i] = cur_prefix

    return day_o, day_drift, pre_fix_drift


def precompute_fri_indicators(ctx: Dict[str, Any]) -> Dict[str, Any]:
    """Precomputes all strictly-causal self-normalized arrays across `FRI_01..FRI_08`."""
    o = ctx["o"]
    h = ctx["h"]
    l = ctx["l"]
    c = ctx["c"]
    sp = ctx["sp"]
    ps = float(ctx["ps"])
    n = int(ctx["n"])
    tf = int(ctx["tf"])
    cm = ctx["cm"]
    o_hr = ctx["o_hr"]
    bars = ctx["bars"]

    a14 = atr(h, l, c, 14)
    a14_p = np.maximum(a14 / ps, 1.5)
    atr_pct200 = _rolling_pct_rank(a14, ROLL_PCT_WINDOW, ROLL_PCT_MIN_P)

    bar_rng = np.maximum(h - l, 0.0)
    rng_pct200 = _rolling_pct_rank(bar_rng, ROLL_PCT_WINDOW, ROLL_PCT_MIN_P)
    h3 = pd.Series(h, dtype=np.float64).rolling(3, min_periods=3).max().to_numpy(np.float64)
    l3 = pd.Series(l, dtype=np.float64).rolling(3, min_periods=3).min().to_numpy(np.float64)
    rng3 = np.maximum(h3 - l3, 0.0)
    rng3_pct200 = _rolling_pct_rank(rng3, ROLL_PCT_WINDOW, ROLL_PCT_MIN_P)
    move3 = c - shift_past(c, 3)

    ibs = calc_ibs(h, l, c)
    br = body_ratio(o, h, l, c)
    rng_safe = np.maximum(bar_rng, 1e-12)
    up_wick = (h - np.maximum(o, c)) / rng_safe
    dn_wick = (np.minimum(o, c) - l) / rng_safe

    sp_atr = sp / np.maximum(a14_p, 1.0)
    sp_atr_med200 = _rolling_median(sp_atr, ROLL_PCT_WINDOW, ROLL_PCT_MIN_P)
    sp_atr_pct200 = _rolling_pct_rank(sp_atr, ROLL_PCT_WINDOW, ROLL_PCT_MIN_P)

    gk20 = garman_klass_vol(o, h, l, c, 20)
    gk100 = garman_klass_vol(o, h, l, c, 100)
    valid_gk = np.isfinite(gk20) & np.isfinite(gk100) & (gk100 > 1e-12)
    gk_ratio = np.where(valid_gk, gk20 / np.where(valid_gk, gk100, 1.0), np.nan)
    gk_ratio_pct200 = _rolling_pct_rank(gk_ratio, ROLL_PCT_WINDOW, ROLL_PCT_MIN_P)

    er14 = efficiency_ratio(c, 14)
    er24 = efficiency_ratio(c, 24)
    er24_pct200 = _rolling_pct_rank(er24, ROLL_PCT_WINDOW, ROLL_PCT_MIN_P)

    e8 = ema(c, 8)
    e20 = ema(c, 20)
    e34 = ema(c, 34)
    e50 = ema(c, 50)
    e96 = ema(c, 96)

    dist_e20_atr = np.where(np.isfinite(e20) & np.isfinite(a14) & (a14 > 1e-12), (c - e20) / np.maximum(a14, 1e-12), np.nan)
    dist_e20_pct200 = _rolling_pct_rank(dist_e20_atr, ROLL_PCT_WINDOW, ROLL_PCT_MIN_P)

    z20 = zscore(c, 20)
    pz20 = shift_past(z20, 1)
    r7 = rsi(c, 7)
    pr7 = shift_past(r7, 1)
    r14 = rsi(c, 14)

    dh12, dl12 = donchian_prev(h, l, 12)
    dh20, dl20 = donchian_prev(h, l, 20)
    don20_w_atr = np.where(
        np.isfinite(dh20) & np.isfinite(dl20) & np.isfinite(a14) & (a14 > 1e-12),
        (dh20 - dl20) / np.maximum(a14, 1e-12),
        np.nan,
    )
    don20_w_pct200 = _rolling_pct_rank(don20_w_atr, ROLL_PCT_WINDOW, ROLL_PCT_MIN_P)
    prev_don20_w_pct200 = shift_past(don20_w_pct200, 1)

    wk_open = _causal_weekly_open(o, cm, tf)
    wk_dev = np.where(np.isfinite(wk_open) & np.isfinite(a14) & (a14 > 1e-12), (c - wk_open) / np.maximum(a14, 1e-12), np.nan)
    wk_dev_pct200 = _rolling_pct_rank(wk_dev, ROLL_PCT_WINDOW, ROLL_PCT_MIN_P)

    prev_dh, prev_dl, prev_dc, prev5_dh, prev5_dl = _compute_causal_session_hlc(bars, tf)
    prev_dmid = 0.5 * (prev_dh + prev_dl)
    prev5_dmid = 0.5 * (prev5_dh + prev5_dl)
    p5_dev = np.where(
        np.isfinite(prev5_dmid) & np.isfinite(a14) & (a14 > 1e-12),
        (c - prev5_dmid) / np.maximum(a14, 1e-12),
        np.nan,
    )
    p5_dev_pct200 = _rolling_pct_rank(p5_dev, ROLL_PCT_WINDOW, ROLL_PCT_MIN_P)

    session_dates = get_session_dates(bars, timeframe_min=tf)
    asia_h, asia_l, asia_valid = _compute_causal_asian_box(h, l, o_hr, session_dates)
    asia_mid = 0.5 * (asia_h + asia_l)
    asia_w_atr = np.where(asia_valid & np.isfinite(a14) & (a14 > 1e-12), (asia_h - asia_l) / np.maximum(a14, 1e-12), np.nan)
    asia_w_pct200 = _rolling_pct_rank(asia_w_atr, ROLL_PCT_WINDOW, min_p=25)

    day_o, day_drift, pre_fix_drift = _compute_causal_day_open_drift(o, c, a14, o_hr, session_dates)
    day_drift_pct200 = _rolling_pct_rank(day_drift, ROLL_PCT_WINDOW, ROLL_PCT_MIN_P)
    o_dow = _causal_open_dow(cm, tf)

    return {
        "symbol": str(ctx["symbol"]).upper(),
        "tf": tf,
        "ps": ps,
        "n": n,
        "o": o, "h": h, "l": l, "c": c,
        "bo": ctx["bo"], "bh": ctx["bh"], "bl": ctx["bl"], "bc": ctx["bc"],
        "ao": ctx["ao"], "ah": ctx["ah"], "al": ctx["al"], "ac": ctx["ac"],
        "sp": sp,
        "o_hr": o_hr,
        "c_hr": ctx["c_hr"],
        "c_dow": ctx["c_dow"],
        "o_dow": o_dow,
        "fri_close": ctx["fri_close"],
        "week_end": ctx["week_end"],
        "atr_rel": ctx["atr_rel"],
        "h4_bull": ctx["h4_bull"],
        "h4_bear": ctx["h4_bear"],
        "h4_not_strong_bear": ctx["h4_not_strong_bear"],
        "h4_not_strong_bull": ctx["h4_not_strong_bull"],
        "d1_bull": ctx["d1_bull"],
        "d1_bear": ctx["d1_bear"],
        "d1_not_runaway_bear": ctx["d1_not_runaway_bear"],
        "d1_not_runaway_bull": ctx["d1_not_runaway_bull"],
        "atr14": a14,
        "atr14_pips": a14_p,
        "atr_pct200": atr_pct200,
        "rng_pct200": rng_pct200,
        "prng_pct200": shift_past(rng_pct200, 1),
        "rng3_pct200": rng3_pct200,
        "move3": move3,
        "ibs": ibs,
        "br": br,
        "up_wick": up_wick,
        "dn_wick": dn_wick,
        "sp_atr": sp_atr,
        "sp_atr_med200": sp_atr_med200,
        "sp_atr_pct200": sp_atr_pct200,
        "gk_ratio": gk_ratio,
        "gk_ratio_pct200": gk_ratio_pct200,
        "er14": er14,
        "er24": er24,
        "er24_pct200": er24_pct200,
        "e8": e8,
        "e20": e20,
        "e34": e34,
        "e50": e50,
        "e96": e96,
        "dist_e20_pct200": dist_e20_pct200,
        "z20": z20,
        "pz20": pz20,
        "r7": r7,
        "pr7": pr7,
        "r14": r14,
        "dh12": dh12, "dl12": dl12,
        "dh20": dh20, "dl20": dl20,
        "don20_w_pct200": don20_w_pct200,
        "prev_don20_w_pct200": prev_don20_w_pct200,
        "wk_open": wk_open,
        "wk_dev_pct200": wk_dev_pct200,
        "prev_dmid": prev_dmid,
        "prev5_dh": prev5_dh,
        "prev5_dl": prev5_dl,
        "prev5_dmid": prev5_dmid,
        "p5_dev_pct200": p5_dev_pct200,
        "asia_h": asia_h,
        "asia_l": asia_l,
        "asia_mid": asia_mid,
        "asia_valid": asia_valid,
        "asia_w_pct200": asia_w_pct200,
        "day_o": day_o,
        "day_drift": day_drift,
        "pre_fix_drift": pre_fix_drift,
        "day_drift_pct200": day_drift_pct200,
        "pc": shift_past(c, 1),
        "po": shift_past(o, 1),
    }


# ==============================================================================
# 2. 8 Strictly-Causal Regime-Invariant Families (`FRI_01..FRI_08`)
# ==============================================================================
def build_fri_family_grid(fam: str) -> List[Dict[str, Any]]:
    f = str(fam).strip().upper()
    if f == "FRI_01":
        base = cartesian_grid(
            mode=("brk_pct", "pb_retest"),
            comp_pct=(0.35, 0.55),
            dir_mode=("both", "long_only", "short_only"),
            ex=(("be_ratchet", 1.4, 3.2, 24), ("chandelier_22", 1.5, 3.8, 28), ("ind_exit", 1.4, 3.0, 22)),
        )
    elif f == "FRI_02":
        base = cartesian_grid(
            er_mr=(0.24, 0.32),
            er_tr=(0.36, 0.46),
            gk_band=("tight", "wide"),
            dir_mode=("both", "long_only", "short_only"),
            ex=(("be_ratchet", 1.4, 3.2, 24), ("chandelier_22", 1.5, 3.8, 28)),
        )
    elif f == "FRI_03":
        base = cartesian_grid(
            mode=("wk_fade", "p5_mid_rev", "both_anchors"),
            pct_th=(0.10, 0.16),
            dir_mode=("both", "long_only", "short_only"),
            ex=(("ind_exit", 1.3, 2.8, 20), ("be_ratchet", 1.4, 3.2, 24)),
        )
    elif f == "FRI_04":
        base = cartesian_grid(
            clock_mode=("euro_cont", "fix_snap", "both_clocks"),
            pct_th=(0.72, 0.84),
            dir_mode=("both", "long_only", "short_only"),
            ex=(("be_ratchet", 1.3, 2.8, 20), ("ind_exit", 1.3, 2.6, 18), ("tp_stale", 1.3, 2.8, 20)),
        )
    elif f == "FRI_05":
        base = cartesian_grid(
            bar_span=(1, 3),
            rng_pct=(0.92, 0.95),
            htf_guard=(True, False),
            dir_mode=("both", "long_only", "short_only"),
            ex=(("ind_exit", 1.3, 2.8, 18), ("be_ratchet", 1.4, 3.0, 22)),
        )
    elif f == "FRI_06":
        base = cartesian_grid(
            sp_gate=("med200", "p65"),
            pb_pct=(0.35, 0.48),
            rsi_th=(36.0, 44.0),
            dir_mode=("both", "long_only", "short_only"),
            ex=(("be_ratchet", 1.4, 3.2, 24), ("chandelier_22", 1.5, 4.0, 30)),
        )
    elif f == "FRI_07":
        base = cartesian_grid(
            mode=("asia_brk", "lon_sweep"),
            box_pct=(0.55, 0.78),
            dir_mode=("both", "long_only", "short_only"),
            ex=(("ind_exit", 1.2, 2.6, 18), ("be_ratchet", 1.3, 3.0, 22), ("tp_time", 1.2, 2.4, 16)),
        )
    elif f == "FRI_08":
        base = cartesian_grid(
            flow_mode=("tue_thu_cont", "mon_fri_fade", "flow_switch"),
            atr_cap=(0.80, 0.92),
            dir_mode=("both", "long_only", "short_only"),
            ex=(("be_ratchet", 1.3, 3.0, 22), ("chandelier_22", 1.5, 3.6, 26)),
        )
    else:
        raise ValueError(f"Unknown FRI family: {f}")

    out: List[Dict[str, Any]] = []
    for raw in base:
        ex_mode, sl_m, tp_m, mh = raw.pop("ex")
        if ex_mode not in VALID_EXIT_SET:
            raise AssertionError(f"Invalid exit_mode={ex_mode}")
        raw["exit_mode"] = ex_mode
        raw["sl_m"] = float(sl_m)
        raw["tp_m"] = float(tp_m)
        raw["max_hold"] = int(mh)
        out.append(raw)
    return out


def compute_fri_raw_entries(
    family: str,
    ind: Dict[str, Any],
    params: Dict[str, Any],
    max_sp: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    fam = str(family).strip().upper()
    n = int(ind["n"])
    o, h, l, c = ind["o"], ind["h"], ind["l"], ind["c"]
    sp, o_hr = ind["sp"], ind["o_hr"]
    ibs, br = ind["ibs"], ind["br"]
    a14 = ind["atr14"]

    clean_hr = ~np.isin(o_hr, (21, 22, 23))
    sp_med_ok = np.isfinite(ind["sp_atr_med200"]) & (ind["sp_atr"] <= ind["sp_atr_med200"])
    sp_p65_ok = np.isfinite(ind["sp_atr_pct200"]) & (ind["sp_atr_pct200"] <= 0.65)
    sp_p80_ok = np.isfinite(ind["sp_atr_pct200"]) & (ind["sp_atr_pct200"] <= 0.80)
    base_ok = (sp <= max_sp) & clean_hr & np.isfinite(a14) & (a14 > 0.0) & np.isfinite(ind["atr_pct200"])

    sig_l = np.zeros(n, dtype=bool)
    sig_s = np.zeros(n, dtype=bool)
    el = np.zeros(n, dtype=np.uint8)
    exs = np.zeros(n, dtype=np.uint8)

    if fam == "FRI_01":
        mode = str(params.get("mode", "brk_pct"))
        comp_pct = float(params.get("comp_pct", 0.45))
        if mode == "brk_pct":
            ok = (
                base_ok
                & sp_p80_ok
                & np.isfinite(ind["prev_don20_w_pct200"])
                & (ind["prev_don20_w_pct200"] <= comp_pct)
                & (ind["er14"] >= 0.20)
                & np.isfinite(ind["dh20"])
            )
            sig_l = ok & (c > ind["dh20"]) & (c > o) & (ibs >= 0.56)
            sig_s = ok & (c < ind["dl20"]) & (c < o) & (ibs <= 0.44)
        else:
            ok = (
                base_ok
                & sp_p80_ok
                & (ind["atr_pct200"] <= 0.88)
                & (ind["er24"] >= 0.18)
                & np.isfinite(ind["e50"])
                & np.isfinite(ind["dl12"])
            )
            sig_l = ok & (ind["e20"] > ind["e50"]) & (l <= np.minimum(ind["e20"], ind["dl12"] + 0.35 * a14) + 0.15 * a14) & (c > ind["e20"]) & (c > o) & (ibs >= 0.52)
            sig_s = ok & (ind["e20"] < ind["e50"]) & (h >= np.maximum(ind["e20"], ind["dh12"] - 0.35 * a14) - 0.15 * a14) & (c < ind["e20"]) & (c < o) & (ibs <= 0.48)
        el = (np.isfinite(ind["e20"]) & (c < ind["e20"])).astype(np.uint8)
        exs = (np.isfinite(ind["e20"]) & (c > ind["e20"])).astype(np.uint8)

    elif fam == "FRI_02":
        er_mr = float(params.get("er_mr", 0.28))
        er_tr = float(params.get("er_tr", 0.40))
        gk_band = str(params.get("gk_band", "tight"))
        gk_mr_hi = 1.15 if gk_band == "tight" else 1.35
        gk_tr_lo = 0.85 if gk_band == "tight" else 0.72
        ok = base_ok & np.isfinite(ind["gk_ratio"]) & np.isfinite(ind["dist_e20_pct200"]) & np.isfinite(ind["pr7"])

        mr_ok = ok & (ind["er24"] <= er_mr) & (ind["gk_ratio"] <= gk_mr_hi) & sp_p80_ok
        tr_ok = ok & (ind["er24"] >= er_tr) & (ind["gk_ratio"] >= gk_tr_lo) & np.isfinite(ind["e50"]) & sp_p80_ok

        sig_l = (
            (mr_ok & (ind["dist_e20_pct200"] <= 0.12) & (ind["z20"] <= -1.4) & (c > o) & (ibs >= 0.52) & ind["h4_not_strong_bear"])
            | (tr_ok & (ind["e20"] > ind["e50"]) & (l <= ind["e20"] + 0.20 * a14) & (c > ind["e20"]) & (ind["pr7"] <= 44.0) & (ind["r7"] > ind["pr7"]) & (c > o))
        )
        sig_s = (
            (mr_ok & (ind["dist_e20_pct200"] >= 0.88) & (ind["z20"] >= 1.4) & (c < o) & (ibs <= 0.48) & ind["h4_not_strong_bull"])
            | (tr_ok & (ind["e20"] < ind["e50"]) & (h >= ind["e20"] - 0.20 * a14) & (c < ind["e20"]) & (ind["pr7"] >= 56.0) & (ind["r7"] < ind["pr7"]) & (c < o))
        )
        el = (np.isfinite(ind["e20"]) & (c < ind["e20"])).astype(np.uint8)
        exs = (np.isfinite(ind["e20"]) & (c > ind["e20"])).astype(np.uint8)

    elif fam == "FRI_03":
        mode = str(params.get("mode", "wk_fade"))
        pct_th = float(params.get("pct_th", 0.12))
        ok = base_ok & sp_p80_ok & np.isfinite(ind["wk_dev_pct200"]) & np.isfinite(ind["p5_dev_pct200"])
        if mode == "wk_fade":
            sig_l = ok & (ind["wk_dev_pct200"] <= pct_th) & (c < ind["wk_open"]) & (c > o) & (ibs >= 0.52) & ind["h4_not_strong_bear"]
            sig_s = ok & (ind["wk_dev_pct200"] >= 1.0 - pct_th) & (c > ind["wk_open"]) & (c < o) & (ibs <= 0.48) & ind["h4_not_strong_bull"]
            anc = ind["wk_open"]
        elif mode == "p5_mid_rev":
            sig_l = ok & (ind["p5_dev_pct200"] <= pct_th) & (c < ind["prev5_dmid"]) & (c > o) & (ibs >= 0.52) & ind["h4_not_strong_bear"]
            sig_s = ok & (ind["p5_dev_pct200"] >= 1.0 - pct_th) & (c > ind["prev5_dmid"]) & (c < o) & (ibs <= 0.48) & ind["h4_not_strong_bull"]
            anc = ind["prev5_dmid"]
        else:
            sig_l = ok & (ind["wk_dev_pct200"] <= pct_th + 0.04) & (ind["p5_dev_pct200"] <= pct_th + 0.04) & (c > o) & (ibs >= 0.52) & ind["h4_not_strong_bear"]
            sig_s = ok & (ind["wk_dev_pct200"] >= 1.0 - pct_th - 0.04) & (ind["p5_dev_pct200"] >= 1.0 - pct_th - 0.04) & (c < o) & (ibs <= 0.48) & ind["h4_not_strong_bull"]
            anc = 0.5 * (ind["wk_open"] + ind["prev5_dmid"])
        el = (np.isfinite(anc) & (c >= anc)).astype(np.uint8)
        exs = (np.isfinite(anc) & (c <= anc)).astype(np.uint8)

    elif fam == "FRI_04":
        cmode = str(params.get("clock_mode", "both_clocks"))
        pct_th = float(params.get("pct_th", 0.78))
        ok = base_ok & sp_p80_ok & np.isfinite(ind["day_drift_pct200"]) & (ind["atr_pct200"] <= 0.92)
        euro_w = (o_hr >= 7) & (o_hr <= 9)
        fix_w = (o_hr >= 14) & (o_hr <= 17)
        post_fix_w = (o_hr >= 16) & (o_hr <= 17)
        pre_fix_w = (o_hr >= 14) & (o_hr <= 15)

        euro_l = ok & euro_w & (ind["day_drift_pct200"] >= pct_th) & (ind["er14"] >= 0.18) & (c > o) & (ibs >= 0.55)
        euro_s = ok & euro_w & (ind["day_drift_pct200"] <= 1.0 - pct_th) & (ind["er14"] >= 0.18) & (c < o) & (ibs <= 0.45)

        fix_l = (
            ok
            & (
                (post_fix_w & (ind["day_drift_pct200"] <= 1.0 - pct_th) & (c > o) & (ibs >= 0.52))
                | (pre_fix_w & np.isfinite(ind["e20"]) & (c > ind["e20"]) & (ind["day_drift_pct200"] >= pct_th - 0.10) & (c > o))
            )
        )
        fix_s = (
            ok
            & (
                (post_fix_w & (ind["day_drift_pct200"] >= pct_th) & (c < o) & (ibs <= 0.48))
                | (pre_fix_w & np.isfinite(ind["e20"]) & (c < ind["e20"]) & (ind["day_drift_pct200"] <= 1.0 - pct_th + 0.10) & (c < o))
            )
        )
        if cmode == "euro_cont":
            sig_l, sig_s = euro_l, euro_s
        elif cmode == "fix_snap":
            sig_l, sig_s = fix_l & fix_w, fix_s & fix_w
        else:
            sig_l, sig_s = euro_l | fix_l, euro_s | fix_s
        el = (np.isfinite(ind["e20"]) & (c >= ind["e20"]) & (o_hr >= 17)).astype(np.uint8)
        exs = (np.isfinite(ind["e20"]) & (c <= ind["e20"]) & (o_hr >= 17)).astype(np.uint8)

    elif fam == "FRI_05":
        bar_span = int(params.get("bar_span", 1))
        rng_pct = float(params.get("rng_pct", 0.92))
        htf_guard = bool(params.get("htf_guard", True))
        ok = base_ok & sp_p80_ok & np.isfinite(ind["e20"])
        if bar_span == 1:
            prev_bear = np.isfinite(ind["pc"]) & np.isfinite(ind["po"]) & (ind["pc"] < ind["po"])
            prev_bull = np.isfinite(ind["pc"]) & np.isfinite(ind["po"]) & (ind["pc"] > ind["po"])
            ok1 = ok & np.isfinite(ind["prng_pct200"]) & (ind["prng_pct200"] >= rng_pct)
            sig_l = ok1 & prev_bear & (c < ind["e20"]) & (c > o) & (ibs >= 0.54)
            sig_s = ok1 & prev_bull & (c > ind["e20"]) & (c < o) & (ibs <= 0.46)
        else:
            ok3 = ok & np.isfinite(ind["rng3_pct200"]) & (ind["rng3_pct200"] >= rng_pct) & np.isfinite(ind["move3"])
            sig_l = ok3 & (ind["move3"] < -0.60 * a14) & (c < ind["e20"]) & ((c > o) & (ibs >= 0.52) | (ind["dn_wick"] >= 0.40))
            sig_s = ok3 & (ind["move3"] > 0.60 * a14) & (c > ind["e20"]) & ((c < o) & (ibs <= 0.48) | (ind["up_wick"] >= 0.40))
        if htf_guard:
            sig_l &= ind["h4_not_strong_bear"]
            sig_s &= ind["h4_not_strong_bull"]
        el = (np.isfinite(ind["e20"]) & (c >= ind["e20"])).astype(np.uint8)
        exs = (np.isfinite(ind["e20"]) & (c <= ind["e20"])).astype(np.uint8)

    elif fam == "FRI_06":
        sp_gate = str(params.get("sp_gate", "med200"))
        pb_pct = float(params.get("pb_pct", 0.42))
        r_th = float(params.get("rsi_th", 40.0))
        sp_ok = sp_med_ok if sp_gate == "med200" else sp_p65_ok
        ok = base_ok & sp_ok & (ind["atr_pct200"] <= 0.90) & np.isfinite(ind["dist_e20_pct200"]) & np.isfinite(ind["e34"]) & np.isfinite(ind["pr7"])
        sig_l = (
            ok
            & ind["h4_bull"] & ind["d1_bull"]
            & (ind["dist_e20_pct200"] <= pb_pct)
            & (ind["pr7"] <= r_th) & (ind["r7"] > ind["pr7"])
            & (c > o) & (ibs >= 0.52)
        )
        sig_s = (
            ok
            & ind["h4_bear"] & ind["d1_bear"]
            & (ind["dist_e20_pct200"] >= 1.0 - pb_pct)
            & (ind["pr7"] >= 100.0 - r_th) & (ind["r7"] < ind["pr7"])
            & (c < o) & (ibs <= 0.48)
        )
        el = (np.isfinite(ind["e34"]) & (c < ind["e34"])).astype(np.uint8)
        exs = (np.isfinite(ind["e34"]) & (c > ind["e34"])).astype(np.uint8)

    elif fam == "FRI_07":
        mode = str(params.get("mode", "asia_brk"))
        box_pct = float(params.get("box_pct", 0.65))
        lon_w = (o_hr >= 7) & (o_hr <= 13)
        ok = base_ok & sp_p80_ok & lon_w & ind["asia_valid"] & np.isfinite(ind["asia_w_pct200"])
        if mode == "asia_brk":
            ok_b = ok & (ind["asia_w_pct200"] <= box_pct)
            sig_l = ok_b & (c > ind["asia_h"]) & (l <= ind["asia_h"] + 0.35 * a14) & (c > o) & (ibs >= 0.56)
            sig_s = ok_b & (c < ind["asia_l"]) & (h >= ind["asia_l"] - 0.35 * a14) & (c < o) & (ibs <= 0.44)
            el = (np.isfinite(ind["e20"]) & (c < ind["e20"])).astype(np.uint8)
            exs = (np.isfinite(ind["e20"]) & (c > ind["e20"])).astype(np.uint8)
        else:
            ok_s = ok & (ind["asia_w_pct200"] >= 1.0 - box_pct)
            sig_l = ok_s & (l < ind["asia_l"]) & (c > ind["asia_l"]) & ((ind["dn_wick"] >= 0.30) | (ibs >= 0.56))
            sig_s = ok_s & (h > ind["asia_h"]) & (c < ind["asia_h"]) & ((ind["up_wick"] >= 0.30) | (ibs <= 0.44))
            el = (np.isfinite(ind["asia_mid"]) & (c >= ind["asia_mid"])).astype(np.uint8)
            exs = (np.isfinite(ind["asia_mid"]) & (c <= ind["asia_mid"])).astype(np.uint8)

    elif fam == "FRI_08":
        fmode = str(params.get("flow_mode", "flow_switch"))
        atr_cap = float(params.get("atr_cap", 0.85))
        o_dow = ind["o_dow"]
        is_tue_thu = (o_dow >= 1) & (o_dow <= 3)
        is_mon_fri = (o_dow == 0) | (o_dow == 6) | (o_dow == 4)
        ok = base_ok & sp_p80_ok & (ind["atr_pct200"] <= atr_cap) & np.isfinite(ind["e50"]) & np.isfinite(ind["dist_e20_pct200"])

        tt_l = ok & is_tue_thu & (ind["atr_pct200"] >= 0.15) & (ind["e20"] > ind["e50"]) & (l <= ind["e20"] + 0.22 * a14) & (c > ind["e20"]) & (c > o) & (ibs >= 0.52)
        tt_s = ok & is_tue_thu & (ind["atr_pct200"] >= 0.15) & (ind["e20"] < ind["e50"]) & (h >= ind["e20"] - 0.22 * a14) & (c < ind["e20"]) & (c < o) & (ibs <= 0.48)

        mf_l = ok & is_mon_fri & (ind["dist_e20_pct200"] <= 0.14) & (c < ind["e20"]) & (c > o) & (ibs >= 0.54) & ind["h4_not_strong_bear"]
        mf_s = ok & is_mon_fri & (ind["dist_e20_pct200"] >= 0.86) & (c > ind["e20"]) & (c < o) & (ibs <= 0.46) & ind["h4_not_strong_bull"]

        if fmode == "tue_thu_cont":
            sig_l, sig_s = tt_l, tt_s
        elif fmode == "mon_fri_fade":
            sig_l, sig_s = mf_l, mf_s
        else:
            sig_l, sig_s = tt_l | mf_l, tt_s | mf_s
        el = (np.isfinite(ind["e20"]) & (c < ind["e20"])).astype(np.uint8)
        exs = (np.isfinite(ind["e20"]) & (c > ind["e20"])).astype(np.uint8)

    d_mode = str(params.get("dir_mode", "both"))
    if d_mode == "long_only":
        sig_s = np.zeros(n, dtype=bool)
    elif d_mode == "short_only":
        sig_l = np.zeros(n, dtype=bool)

    entry_ref = str(params.get("entry_ref", "base"))
    if entry_ref == "candle_confirm":
        sig_l &= (c > o) & (ibs >= 0.56)
        sig_s &= (c < o) & (ibs <= 0.44)
    elif entry_ref == "wick_or_body":
        sig_l &= (ind["dn_wick"] >= 0.35) | ((c > o) & (br >= 0.50))
        sig_s &= (ind["up_wick"] >= 0.35) | ((c < o) & (br >= 0.50))
    elif entry_ref == "sp_atr_tight":
        tight = sp_med_ok & (~((ind["c_dow"] == 4) & (o_hr >= 14)))
        sig_l &= tight
        sig_s &= tight

    es = np.zeros(n, dtype=np.int8)
    es[sig_l & ~sig_s] = 1
    es[sig_s & ~sig_l] = -1
    return es, el, exs, int(np.count_nonzero(es))


def compute_fri_signals(
    family: str,
    ind: Dict[str, Any],
    params: Dict[str, Any],
    max_sp: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    es, el, exs, cnt = compute_fri_raw_entries(family, ind, params, max_sp)
    n = int(ind["n"])
    ex_mode = str(params.get("exit_mode", "tp_time"))
    if ex_mode not in VALID_EXIT_SET:
        raise ValueError(f"Unsupported FRI exit_mode={ex_mode!r}")
    el_use, ex_use, stale, ratchet, trail_m, be_trig = _exit_flags_from_mode(ex_mode, el, exs, n)

    sym = str(ind.get("symbol", "")).strip().upper()
    comm_p, slip_p = _get_symbol_exec_params(sym)[:2] if sym else (0.40, 0.20)
    min_sl = 5.0 if int(ind["tf"]) <= 15 else 7.0
    atr_safe = np.nan_to_num(ind["atr14_pips"], nan=12.0)
    sl_a = np.clip(atr_safe * float(params.get("sl_m", 1.4)), min_sl, 220.0)
    tp_a = np.clip(atr_safe * float(params.get("tp_m", 3.2)), min_sl * 1.5, 640.0)
    roll_flat = int(params.get("roll_flat", 0))

    sigs = build_dynamic_exit_signals_v3(
        es, el_use, ex_use, sl_a, tp_a,
        max(5, int(params.get("max_hold", 24))),
        ind["fri_close"], ind["week_end"], ind["c_hr"],
        ind["bo"], ind["bh"], ind["bl"], ind["bc"],
        ind["ao"], ind["ah"], ind["al"], ind["ac"],
        ind["atr14"], float(ind["ps"]), float(comm_p), float(slip_p),
        stale, ratchet, roll_flat, trail_m, be_trig,
        int(params.get("loss_cd", 0)),
        float(params.get("adv_cut", 0.0)),
        int(params.get("prog_lock", 0)),
    )
    return sigs, sl_a, tp_a, cnt


# ==============================================================================
# 3. Context Builders & M15 Composite Kernel V2 Integration
# ==============================================================================
def _build_fri_tf_ctx(m15_ctx: Dict[str, Any], tf_min: int) -> Dict[str, Any]:
    ps = float(m15_ctx["ps"])
    m15_bars = m15_ctx["bars"]
    if tf_min == 15:
        return m15_ctx
    bars_k = resample_causal_bars(m15_bars, timeframe_min=tf_min, pip_size=ps)
    o_k = bars_k["open"].to_numpy(np.float64)
    h_k = bars_k["high"].to_numpy(np.float64)
    l_k = bars_k["low"].to_numpy(np.float64)
    c_k = bars_k["close"].to_numpy(np.float64)
    sp_k = np.maximum(bars_k["spread_pips"].to_numpy(np.float64), 0.1)
    o_hr_k = get_session_hours(bars_k, tf_min).astype(np.int8)
    c_hr_k = bars_k.index.hour.to_numpy(np.int8)
    c_dow_k = bars_k.index.dayofweek.to_numpy(np.int8)
    bms_k = bars_k["close_time_ms"].to_numpy(np.int64)
    fri_close_k, week_end_k = compute_causal_week_end(bms_k, c_dow_k, c_hr_k)

    htf_df = pd.DataFrame(
        {
            "atr_rel": m15_ctx["atr_rel"],
            "h4_bull": m15_ctx["h4_bull"].astype(np.float64),
            "h4_bear": m15_ctx["h4_bear"].astype(np.float64),
            "h4_nsb": m15_ctx["h4_not_strong_bear"].astype(np.float64),
            "h4_nsu": m15_ctx["h4_not_strong_bull"].astype(np.float64),
            "d1_bull": m15_ctx.get("d1_bull", m15_ctx["h4_bull"]).astype(np.float64),
            "d1_bear": m15_ctx.get("d1_bear", m15_ctx["h4_bear"]).astype(np.float64),
            "d1_nrb": m15_ctx.get("d1_not_runaway_bear", m15_ctx["h4_not_strong_bear"]).astype(np.float64),
            "d1_nru": m15_ctx.get("d1_not_runaway_bull", m15_ctx["h4_not_strong_bull"]).astype(np.float64),
        },
        index=m15_bars.index,
    )
    htf_al = align_htf_to_ltf(bars_k, htf_df)
    half_sp = 0.5 * sp_k * ps
    wick_pad = 0.20 * sp_k * ps
    return {
        "symbol": str(m15_ctx.get("symbol", "")),
        "n": len(bars_k), "tf": tf_min, "ps": ps, "bars": bars_k,
        "o": o_k, "h": h_k, "l": l_k, "c": c_k, "sp": sp_k,
        "bo": o_k - half_sp, "bh": h_k - half_sp, "bl": l_k - half_sp - wick_pad, "bc": c_k - half_sp,
        "ao": o_k + half_sp, "ah": h_k + half_sp + wick_pad, "al": l_k + half_sp, "ac": c_k + half_sp,
        "o_hr": o_hr_k, "c_hr": c_hr_k, "c_dow": c_dow_k, "cm": bms_k,
        "fri_close": fri_close_k, "week_end": week_end_k,
        "atr_rel": htf_al["atr_rel"].fillna(1.0).to_numpy(np.float64),
        "er20": efficiency_ratio(c_k, 20),
        "h4_bull": htf_al["h4_bull"].fillna(0.0).to_numpy(np.float64) > 0.5,
        "h4_bear": htf_al["h4_bear"].fillna(0.0).to_numpy(np.float64) > 0.5,
        "h4_not_strong_bear": htf_al["h4_nsb"].fillna(1.0).to_numpy(np.float64) > 0.5,
        "h4_not_strong_bull": htf_al["h4_nsu"].fillna(1.0).to_numpy(np.float64) > 0.5,
        "d1_bull": htf_al["d1_bull"].fillna(0.0).to_numpy(np.float64) > 0.5,
        "d1_bear": htf_al["d1_bear"].fillna(0.0).to_numpy(np.float64) > 0.5,
        "d1_not_runaway_bear": htf_al["d1_nrb"].fillna(1.0).to_numpy(np.float64) > 0.5,
        "d1_not_runaway_bull": htf_al["d1_nru"].fillna(1.0).to_numpy(np.float64) > 0.5,
    }


def build_fri_ctx_from_ticks(ticks: np.ndarray, symbol: str, tf_min: int, ps: float) -> Optional[Dict[str, Any]]:
    """Builds strictly causal segment-compatible `ctx` from raw `TICK_DTYPE` array."""
    base_bars = build_causal_time_bars(ticks, timeframe_min=15, pip_size=ps)
    if base_bars.empty:
        return None
    bars = base_bars if tf_min == 15 else resample_causal_bars(base_bars, timeframe_min=tf_min, pip_size=ps)
    if bars.empty or len(bars) < 25:
        return None

    o = bars["open"].to_numpy(np.float64)
    h = bars["high"].to_numpy(np.float64)
    l = bars["low"].to_numpy(np.float64)
    c = bars["close"].to_numpy(np.float64)
    sp = np.maximum(bars["spread_pips"].to_numpy(np.float64), 0.1)
    o_hr = get_session_hours(bars, tf_min).astype(np.int8)
    c_hr = bars.index.hour.to_numpy(np.int8)
    c_dow = bars.index.dayofweek.to_numpy(np.int8)
    bms = bars["close_time_ms"].to_numpy(np.int64)
    fri_close, week_end = compute_causal_week_end(bms, c_dow, c_hr)

    h1 = bars if tf_min == 60 else resample_causal_bars(base_bars, timeframe_min=60, pip_size=ps)
    if h1.empty:
        return None
    h1_h, h1_l, h1_c = h1["high"].to_numpy(np.float64), h1["low"].to_numpy(np.float64), h1["close"].to_numpy(np.float64)
    h1_df = pd.DataFrame({"atr_rel": atr(h1_h, h1_l, h1_c, 14) / np.maximum(atr(h1_h, h1_l, h1_c, 50), 1e-9)}, index=h1.index)
    atr_rel = (h1_df if tf_min == 60 else align_htf_to_ltf(bars, h1_df))["atr_rel"].fillna(1.0).to_numpy(np.float64)

    h4 = bars if tf_min == 240 else resample_causal_bars(base_bars, timeframe_min=240, pip_size=ps)
    if h4.empty:
        return None
    h4_h, h4_l, h4_c = h4["high"].to_numpy(np.float64), h4["low"].to_numpy(np.float64), h4["close"].to_numpy(np.float64)
    h4_df = pd.DataFrame(
        {
            "h4_e20": ema(h4_c, 20),
            "h4_e50": ema(h4_c, 50),
            "h4_e90": ema(h4_c, 90),
            "h4_atr": np.maximum(atr(h4_h, h4_l, h4_c, 14) / ps, 3.0),
        },
        index=h4.index,
    )
    h4_al = h4_df if tf_min == 240 else align_htf_to_ltf(bars, h4_df)
    h4_e20 = h4_al["h4_e20"].to_numpy(np.float64)
    h4_e50 = h4_al["h4_e50"].to_numpy(np.float64)
    h4_e90 = h4_al["h4_e90"].to_numpy(np.float64)
    h4_atr = h4_al["h4_atr"].to_numpy(np.float64)
    h4_slope = (h4_e20 - h4_e50) / np.maximum(h4_atr * ps, 1e-9)
    d1_slope = (h4_e20 - h4_e90) / np.maximum(h4_atr * ps, 1e-9)

    half_sp = 0.5 * sp * ps
    wick_pad = 0.20 * sp * ps
    return {
        "symbol": symbol.upper(), "n": len(bars), "tf": tf_min, "ps": ps, "bars": bars,
        "o": o, "h": h, "l": l, "c": c, "sp": sp, "cm": bms,
        "bo": o - half_sp, "bh": h - half_sp, "bl": l - half_sp - wick_pad, "bc": c - half_sp,
        "ao": o + half_sp, "ah": h + half_sp + wick_pad, "al": l + half_sp, "ac": c + half_sp,
        "o_hr": o_hr, "c_hr": c_hr, "c_dow": c_dow, "fri_close": fri_close, "week_end": week_end,
        "atr_rel": atr_rel,
        "h4_bull": np.isfinite(h4_e50) & (h4_e20 > h4_e50),
        "h4_bear": np.isfinite(h4_e50) & (h4_e20 < h4_e50),
        "h4_not_strong_bear": np.isfinite(h4_slope) & (h4_slope >= -0.7),
        "h4_not_strong_bull": np.isfinite(h4_slope) & (h4_slope <= 0.7),
        "d1_bull": np.isfinite(h4_e90) & (h4_e20 > h4_e90),
        "d1_bear": np.isfinite(h4_e90) & (h4_e20 < h4_e90),
        "d1_not_runaway_bear": np.isfinite(d1_slope) & (d1_slope >= -1.1),
        "d1_not_runaway_bull": np.isfinite(d1_slope) & (d1_slope <= 1.1),
    }


def build_fri_m15_component_arrays(
    m15_ctx: Dict[str, Any],
    comp_spec: Dict[str, Any],
    max_sp: float,
    tf_map: Optional[Dict[int, Tuple[Dict[str, Any], Dict[str, Any]]]] = None,
    roll_flat: int = -1,
) -> Dict[str, Any]:
    tf_min = int(comp_spec["tf"])
    fam = str(comp_spec["family"]).upper()
    params = dict(comp_spec["params"])
    ps = float(m15_ctx["ps"])
    n15 = int(m15_ctx["n"])
    bms15 = m15_ctx["cm"]

    if tf_map is not None and tf_min in tf_map:
        ctx_k, ind_k = tf_map[tf_min]
    else:
        ctx_k = _build_fri_tf_ctx(m15_ctx, tf_min)
        ind_k = precompute_fri_indicators(ctx_k)
        if tf_map is not None:
            tf_map[tf_min] = (ctx_k, ind_k)

    es_k, el_k, exs_k, _ = compute_fri_raw_entries(fam, ind_k, params, max_sp)
    el_use, ex_use, stale, ratchet, trail_m, be_trig = _exit_flags_from_mode(
        str(params.get("exit_mode", "tp_time")), el_k, exs_k, int(ctx_k["n"])
    )
    min_sl = 5.0 if tf_min <= 15 else 7.0
    atr_safe_p = np.nan_to_num(ind_k["atr14_pips"], nan=12.0)
    sl_k = np.clip(atr_safe_p * float(params.get("sl_m", 1.4)), min_sl, 220.0)
    tp_k = np.clip(atr_safe_p * float(params.get("tp_m", 3.2)), min_sl * 1.5, 640.0)
    atr_px_k = np.nan_to_num(ind_k["atr14"], nan=12.0 * ps)

    if tf_min == 15:
        es15, el15, exs15, sl15, tp15, atr15 = es_k, el_use, ex_use, sl_k, tp_k, atr_px_k
    else:
        es15 = np.zeros(n15, dtype=np.int8)
        el15 = np.zeros(n15, dtype=np.uint8)
        exs15 = np.zeros(n15, dtype=np.uint8)
        sl15 = np.full(n15, 15.0, dtype=np.float64)
        tp15 = np.full(n15, 30.0, dtype=np.float64)
        atr15 = np.zeros(n15, dtype=np.float64)
        bms_k = ctx_k["cm"]
        pos = np.searchsorted(bms15, bms_k)
        valid_m = (pos < n15) & (bms15[np.minimum(pos, max(n15 - 1, 0))] == bms_k)
        idx15 = pos[valid_m]
        es15[idx15] = es_k[valid_m]
        el15[idx15] = el_use[valid_m]
        exs15[idx15] = ex_use[valid_m]
        sl15[idx15] = sl_k[valid_m]
        tp15[idx15] = tp_k[valid_m]
        atr15[idx15] = atr_px_k[valid_m]

    scale = max(1, tf_min // 15)
    return {
        "es": es15, "el": el15, "exs": exs15,
        "sl": sl15, "tp": tp15, "atr": atr15,
        "mh": int(max(5, int(params.get("max_hold", 24))) * scale),
        "stale": int(stale * scale),
        "ratchet": int(ratchet),
        "roll_flat": int(params.get("roll_flat", roll_flat)),
        "trail": float(trail_m),
        "be_trig": float(be_trig),
        "adv_cut": float(params.get("adv_cut", 0.0)),
        "prog_lock": int(params.get("prog_lock", 0)),
    }


def compute_fri_composite_signals(
    m15_ctx: Dict[str, Any],
    comp_specs: List[Dict[str, Any]],
    max_sp: float,
    precomp_list: Optional[List[Dict[str, Any]]] = None,
    enable_trail: bool = False,
    loss_cd: int = 0,
    adv_cut: float = 0.0,
    roll_flat: int = -1,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if precomp_list is None:
        tf_map: Dict[int, Tuple[Dict[str, Any], Dict[str, Any]]] = {}
        precomp_list = [
            build_fri_m15_component_arrays(m15_ctx, sp, max_sp, tf_map=tf_map, roll_flat=roll_flat)
            for sp in comp_specs
        ]

    k_cnt = len(precomp_list)
    es_mat = np.vstack([p["es"] for p in precomp_list]).astype(np.int8)
    el_mat = np.vstack([p["el"] for p in precomp_list]).astype(np.uint8)
    exs_mat = np.vstack([p["exs"] for p in precomp_list]).astype(np.uint8)
    sl_mat = np.vstack([p["sl"] for p in precomp_list]).astype(np.float64)
    tp_mat = np.vstack([p["tp"] for p in precomp_list]).astype(np.float64)
    atr_mat = np.vstack([p["atr"] for p in precomp_list]).astype(np.float64)
    mh_arr = np.asarray([p["mh"] for p in precomp_list], dtype=np.int32)
    stale_arr = np.asarray([p["stale"] for p in precomp_list], dtype=np.int32)
    ratch_arr = np.asarray([p["ratchet"] for p in precomp_list], dtype=np.int8)
    roll_arr = np.full(k_cnt, int(roll_flat), dtype=np.int8)

    if enable_trail:
        trail_arr = np.asarray(
            [float(p["trail"]) if float(p["trail"]) > 0.0 else 2.2 for p in precomp_list],
            dtype=np.float64,
        )
    else:
        trail_arr = np.zeros(k_cnt, dtype=np.float64)

    be_trig_arr = np.asarray([p["be_trig"] for p in precomp_list], dtype=np.float64)
    adv_cut_arr = np.asarray([p.get("adv_cut", 0.0) for p in precomp_list], dtype=np.float64)
    prog_lock_arr = np.asarray([p.get("prog_lock", 0) for p in precomp_list], dtype=np.int8)

    ps = float(m15_ctx["ps"])
    sym = str(m15_ctx.get("symbol", "")).strip().upper()
    comm_p, slip_p = _get_symbol_exec_params(sym)[:2] if sym else (0.40, 0.20)
    c_dow15 = m15_ctx["c_dow"] if "c_dow" in m15_ctx else m15_ctx["bars"].index.dayofweek.to_numpy(np.int8)

    return _merge_composite_m15_kernel_v2(
        es_mat, el_mat, exs_mat, sl_mat, tp_mat, atr_mat,
        mh_arr, stale_arr, ratch_arr, roll_arr,
        trail_arr, be_trig_arr, adv_cut_arr, prog_lock_arr,
        m15_ctx["fri_close"], m15_ctx["week_end"], m15_ctx["c_hr"], c_dow15,
        m15_ctx["bo"], m15_ctx["bh"], m15_ctx["bl"], m15_ctx["bc"],
        m15_ctx["ao"], m15_ctx["ah"], m15_ctx["al"], m15_ctx["ac"],
        ps, float(comm_p), float(slip_p),
        int(loss_cd),
        float(adv_cut),
        0,
        0,
    )


# ==============================================================================
# 4. Standalone Strategy Code Renderer & Overlap / Holdout Evaluator
# ==============================================================================
def render_fri_strategy(cand: Dict[str, Any]) -> str:
    symbol = str(cand["symbol"]).upper()
    if symbol in FORBIDDEN_SYMBOLS:
        raise ValueError(f"Cannot render forbidden symbol: {symbol}")
    cid = str(cand["candidate_id"])
    max_sp = float(cand.get("max_spread", DEFAULT_SPREAD_LIMITS.get(symbol, 3.5)))
    t_risk = float(cand.get("target_risk_usd", 85.0))
    min_lot = float(cand.get("min_lot", 0.04))
    max_lot = float(cand.get("max_lot", 0.50))
    is_comp = str(cand.get("family", "")).upper() == "FRI_COMP"

    if is_comp:
        specs = [{"family": str(c["family"]).upper(), "tf": int(c["tf"]), "params": dict(c["params"])} for c in cand["components"]]
        enable_trail = bool(cand.get("enable_trail", False))
        loss_cd = int(cand.get("loss_cd", 0))
        adv_cut = float(cand.get("adv_cut", 0.0))
        roll_flat = int(cand.get("roll_flat", -1))
        payload_def = (
            f"COMPONENTS: List[Dict[str, Any]] = {specs!r}\n"
            f"ENABLE_TRAIL = {enable_trail!r}\n"
            f"LOSS_CD = {loss_cd!r}\n"
            f"ADV_CUT = {adv_cut!r}\n"
            f"ROLL_FLAT = {roll_flat!r}"
        )
        sig_call = (
            "bar_sigs, bar_sl, bar_tp = compute_fri_composite_signals("
            "ctx, COMPONENTS, self.max_spread, enable_trail=ENABLE_TRAIL, "
            "loss_cd=LOSS_CD, adv_cut=ADV_CUT, roll_flat=ROLL_FLAT)"
        )
        tf_val = 15
    else:
        fam = str(cand["family"]).upper()
        tf_val = int(cand["tf"])
        params = dict(cand["params"])
        payload_def = f"FAMILY = {fam!r}\nPARAMS: Dict[str, Any] = {params!r}"
        sig_call = (
            "ind = precompute_fri_indicators(ctx)\n"
            "        bar_sigs, bar_sl, bar_tp, _ = compute_fri_signals(FAMILY, ind, PARAMS, self.max_spread)"
        )

    return f'''#!/usr/bin/env python3
"""Standalone Causal FX Regime-Invariant Strategy: {cid} ({symbol})"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from tick_engine.core.config import PIP_SIZES, PIP_VALUES_USD
from ta_edge_sop.four_frontiers.fx_regime_invariant_miner import (
    build_fri_ctx_from_ticks,
    compute_fri_composite_signals,
    compute_fri_signals,
    precompute_fri_indicators,
)

{payload_def}


class FxRegimeInvariantStrategy:
    name = {cid!r}
    tf_min = {tf_val}
    max_spread = {max_sp}
    sizing_mode = "atr_norm"
    target_risk_usd = {t_risk}
    min_lot = {min_lot}
    max_lot = {max_lot}

    def __init__(self, symbol: str = "{symbol}", asset: Optional[str] = None, pip_size: Optional[float] = None, **kwargs):
        self.symbol = (asset or symbol or "{symbol}").upper()
        self.pip_size = float(pip_size if pip_size is not None else PIP_SIZES.get(self.symbol, 0.0001))

    def compute_lots(self, sl_pips: float) -> float:
        pv = float(PIP_VALUES_USD.get(self.symbol, 10.0))
        return float(np.round(np.clip(self.target_risk_usd / (max(float(sl_pips), 5.0) * pv), self.min_lot, self.max_lot), 2))

    def generate_signals(self, ticks: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        n_ticks = len(ticks)
        sigs = np.zeros(n_ticks, dtype=np.int8)
        sl_arr = np.zeros(n_ticks, dtype=np.float64)
        tp_arr = np.zeros(n_ticks, dtype=np.float64)
        if n_ticks == 0:
            return sigs, sl_arr, tp_arr
        ps = self.pip_size
        ctx = build_fri_ctx_from_ticks(ticks, self.symbol, self.tf_min, ps)
        if ctx is None:
            return sigs, sl_arr, tp_arr
        bms = ctx["cm"]
        {sig_call}
        tick_ts = ticks["timestamp"]
        t_bid = ticks["bid"]
        t_ask = ticks["ask"]
        for bi in np.where(bar_sigs != 0)[0]:
            ti = int(np.searchsorted(tick_ts, bms[bi], side="left"))
            if 0 <= ti < n_ticks:
                bs = bar_sigs[bi]
                if bs == 2 or ((t_ask[ti] - t_bid[ti]) / ps <= self.max_spread):
                    sigs[ti] = bs
                    sl_arr[ti] = bar_sl[bi]
                    tp_arr[ti] = bar_tp[bi]
        return sigs, sl_arr, tp_arr


Strategy = FxRegimeInvariantStrategy
'''


def _load_existing_seeds_normalized(
    sym: str,
    strat_dir: Optional[Path],
    input_root: Path,
    m15_segs: List[Dict[str, Any]],
) -> Dict[str, List[Dict[str, Any]]]:
    """Reuses `_load_existing_seeds_safe` and ensures `entry_ts` is populated for overlap screening."""
    seeds_map = _load_existing_seeds_safe(sym, strat_dir, input_root, m15_segs)
    for _k, entries in seeds_map.items():
        for entry in entries:
            if isinstance(entry, dict) and not entry.get("entry_ts") and entry.get("disc_ts"):
                entry["entry_ts"] = entry["disc_ts"]
    return seeds_map


def _evaluate_fri_holdout(
    sym: str,
    sym_dir: Path,
    finalists: List[Dict[str, Any]],
) -> None:
    """
    Strictly sequential (`workers=1`) Blind Dual-Era Raw-Tick Holdout evaluator
    with `1.0x` baseline & `1.35x` spread stress + `0.35p` slip and `HOLDOUT` grading.
    """
    if not finalists:
        return
    ps = float(PIP_SIZES[sym])
    pip_val = float(PIP_VALUES_USD[sym])
    comm_p, slip_p, stress_slip_p, _, _ = _get_symbol_exec_params(sym)

    sp_file = sym_dir / "split_10yr_100_100.json"
    if sp_file.is_file():
        raw_sp = json.loads(sp_file.read_text(encoding="utf-8"))
        era_items = [(k, v) for k, v in raw_sp.items() if str(k).startswith("era_") and isinstance(v, dict)]
        if not era_items and isinstance(raw_sp.get("eras"), dict):
            era_items = [(k, v) for k, v in raw_sp["eras"].items() if isinstance(v, dict)]
        era_items.sort(key=lambda kv: (str((kv[1].get("date_range") or [""])[0]), kv[0]))
        era_tuples = (
            ("holdout_15_19", era_items[0][0], sorted(int(w) for w in era_items[0][1]["holdout_weeks"])),
            ("holdout_21_26", era_items[1][0], sorted(int(w) for w in era_items[1][1]["holdout_weeks"])),
        )
    else:
        era_tuples = (
            ("holdout_15_19", "era_2015_2019", list(range(81, 181))),
            ("holdout_21_26", "era_2021_2026", list(range(101, 201))),
        )

    compiled: List[Tuple[Dict[str, Any], Any]] = []
    for f in finalists:
        cid = str(f["candidate_id"])
        ns: Dict[str, Any] = {"__name__": f"fri_ho_{cid}", "__file__": str(ROOT_DIR / "v5.2" / f"{cid}.py")}
        exec(compile(f["code_str"], f"<{cid}>", "exec"), ns)
        compiled.append((f, ns["Strategy"](symbol=sym, asset=sym, pip_size=ps)))

    for era_key, era_sub, weeks in era_tuples:
        era_dir = sym_dir / era_sub
        chunks = [weeks[i : i + HOLDOUT_CHUNK_WEEKS] for i in range(0, len(weeks), HOLDOUT_CHUNK_WEEKS)]
        agg: Dict[str, Dict[str, Any]] = {
            str(f["candidate_id"]): {
                "p_base": [], "ts_base": [], "ex_base": [], "sl_base": [],
                "p_st": [], "ex_st": [], "sl_st": [],
                "t_risk": float(f.get("target_risk_usd", 85.0)),
                "min_lot": float(f.get("min_lot", 0.04)),
                "max_lot": float(f.get("max_lot", 0.50)),
            }
            for f in finalists
        }

        for ch in chunks:
            ticks, w_cnt = _load_chunk_ticks(era_dir, ch, warmup_weeks=WARMUP_PREV_WEEKS)
            if len(ticks) <= 500 or len(ticks) <= w_cnt:
                continue
            min_entry_ts = int(ticks["timestamp"][w_cnt]) if 0 < w_cnt < len(ticks) else 0

            for f, inst in compiled:
                cid = str(f["candidate_id"])
                sigs, sl_a, tp_a = inst.generate_signals(ticks)
                if np.any(sigs != 0):
                    tr = run_matching_loop(
                        ticks=ticks, signals=sigs, pip_size=ps, sl_pips=sl_a, tp_pips=tp_a,
                        use_slippage=True, close_at_end=True, commission_pips=comm_p,
                        entry_slippage_pips=slip_p, min_entry_timestamp=min_entry_ts,
                        enforce_subsequent_tick=True,
                    )
                    if len(tr) > 0:
                        agg[cid]["p_base"].extend(tr["pips"].astype(np.float64).tolist())
                        agg[cid]["ts_base"].extend(tr["signal_time"].astype(np.int64).tolist())
                        agg[cid]["ex_base"].extend(tr["exit_time"].astype(np.int64).tolist())
                        sig_m = (sigs == 1) | (sigs == -1)
                        sl_map = dict(zip(ticks["timestamp"][sig_m].tolist(), sl_a[sig_m].tolist()))
                        agg[cid]["sl_base"].extend([float(sl_map.get(int(st), 30.0)) for st in tr["signal_time"]])

            ticks_st = _widen_spread(ticks, 1.35)
            del ticks
            gc.collect()

            for f, inst in compiled:
                cid = str(f["candidate_id"])
                orig_ms = float(getattr(inst, "max_spread", DEFAULT_SPREAD_LIMITS.get(sym, 3.5)))
                inst.max_spread = orig_ms * 1.35
                try:
                    sigs_st, sl_st, tp_st = inst.generate_signals(ticks_st)
                finally:
                    inst.max_spread = orig_ms
                if np.any(sigs_st != 0):
                    tr_st = run_matching_loop(
                        ticks=ticks_st, signals=sigs_st, pip_size=ps, sl_pips=sl_st, tp_pips=tp_st,
                        use_slippage=True, close_at_end=True, commission_pips=comm_p,
                        entry_slippage_pips=stress_slip_p, min_entry_timestamp=min_entry_ts,
                        enforce_subsequent_tick=True,
                    )
                    if len(tr_st) > 0:
                        agg[cid]["p_st"].extend(tr_st["pips"].astype(np.float64).tolist())
                        agg[cid]["ex_st"].extend(tr_st["exit_time"].astype(np.int64).tolist())
                        sig_ms = (sigs_st == 1) | (sigs_st == -1)
                        sl_maps = dict(zip(ticks_st["timestamp"][sig_ms].tolist(), sl_st[sig_ms].tolist()))
                        agg[cid]["sl_st"].extend([float(sl_maps.get(int(st), 30.0)) for st in tr_st["signal_time"]])

            del ticks_st
            gc.collect()

        yrs = max(len(weeks) / 52.0, 0.25)
        for f in finalists:
            cid = str(f["candidate_id"])
            rec = agg[cid]
            p_arr = np.asarray(rec["p_base"], dtype=np.float64)
            st_arr = np.asarray(rec["p_st"], dtype=np.float64)
            sl_arr = np.asarray(rec["sl_base"], dtype=np.float64)
            sl_st_arr = np.asarray(rec["sl_st"], dtype=np.float64)
            f[era_key] = compute_account_metrics(
                p_arr, sym, years=yrs, entry_sl_pips=sl_arr,
                target_risk_usd=rec["t_risk"], min_lot=rec["min_lot"], max_lot=rec["max_lot"],
            )
            f[f"{era_key}_stress"] = compute_account_metrics(
                st_arr, sym, years=yrs, entry_sl_pips=sl_st_arr,
                target_risk_usd=rec["t_risk"], min_lot=rec["min_lot"], max_lot=rec["max_lot"],
            )
            lots_b = np.round(np.clip(rec["t_risk"] / (np.maximum(sl_arr, 5.0) * pip_val), rec["min_lot"], rec["max_lot"]), 2) if len(p_arr) > 0 else np.empty(0)
            lots_s = np.round(np.clip(rec["t_risk"] / (np.maximum(sl_st_arr, 5.0) * pip_val), rec["min_lot"], rec["max_lot"]), 2) if len(st_arr) > 0 else np.empty(0)
            ret_pct = (p_arr * lots_b * pip_val) / 100.0 if len(p_arr) > 0 else np.empty(0)
            st_ret_pct = (st_arr * lots_s * pip_val) / 100.0 if len(st_arr) > 0 else np.empty(0)
            f[f"{era_key}_ts"] = sorted(int(x) for x in rec["ts_base"])
            f[f"{era_key}_tr"] = [[int(tx), round(float(r), 4)] for tx, r in sorted(zip(rec["ex_base"], ret_pct.tolist()))]
            f[f"{era_key}_stress_tr"] = [[int(tx), round(float(r), 4)] for tx, r in sorted(zip(rec["ex_st"], st_ret_pct.tolist()))]

    for f in finalists:
        tier, viab = grade_dual_era_viability(
            f["holdout_15_19"], f["holdout_21_26"], f["holdout_15_19_stress"], f["holdout_21_26_stress"], stage="HOLDOUT"
        )
        f["holdout_tier"] = tier
        f["holdout_viability"] = viab


# ==============================================================================
# 5. Scoring Helpers & Two-Layer Anti-Overfit Pipeline
# ==============================================================================
def _count_pos_halves(ev: Dict[str, Any]) -> int:
    return sum(
        1
        for sk in ("sub1", "sub2", "sub3", "sub4")
        if float(ev.get(sk, {}).get("net", 0.0)) > 0.0 and float(ev.get(sk, {}).get("pf", 0.0)) >= 1.0
    )


def _worst_era_rank_score(ev: Dict[str, Any]) -> float:
    sa = ev["seg_a"]
    sb = ev["seg_b"]
    st_a = ev["stress_15_19"]
    st_b = ev["stress_21_26"]
    worst_ann = min(float(sa["ann_return_pct"]), float(sb["ann_return_pct"]))
    worst_cal = min(float(sa["calmar"]), float(sb["calmar"]))
    worst_pf = min(float(sa["pf"]), float(sb["pf"]))
    comb_ann = float(ev["viability"].get("comb_ann_return_pct", 0.0))
    stress_bonus = 2.0 if (float(st_a["net"]) > 0.0 and float(st_b["net"]) > 0.0) else 0.0
    pos_halves = _count_pos_halves(ev)
    return round(
        worst_ann * max(min(worst_cal, 3.0), 0.1)
        + 0.35 * comb_ann
        + 2.5 * min(max(worst_pf - 1.0, -0.5), 1.0)
        + 0.75 * pos_halves
        + stress_bonus,
        4,
    )


def _make_candidate_record(
    cid: str,
    sym_u: str,
    fam: str,
    tf_min: int,
    params: Dict[str, Any],
    max_sp: float,
    t_risk: float,
    min_lot: float,
    max_lot: float,
    ev: Dict[str, Any],
    cross_fx_pass_count: int = 0,
    cross_fx_tier_count: int = 0,
    passing_symbols: Optional[List[str]] = None,
) -> Dict[str, Any]:
    return {
        "candidate_id": cid,
        "symbol": sym_u,
        "family": fam,
        "family_name": FRI_FAMILY_NAMES.get(fam, fam),
        "tf": int(tf_min),
        "params": params,
        "max_spread": max_sp,
        "sizing_mode": "atr_norm",
        "target_risk_usd": float(t_risk),
        "min_lot": float(min_lot),
        "max_lot": float(max_lot),
        "pos_halves": _count_pos_halves(ev),
        "cross_fx_pass_count": int(cross_fx_pass_count),
        "cross_fx_tier_count": int(cross_fx_tier_count),
        "passing_symbols": list(passing_symbols or []),
        "worst_era_score": _worst_era_rank_score(ev),
        "disc_tier": ev["tier"],
        "disc_score": ev["score"],
        "diag_score": ev["diag_score"],
        "disc_viability": ev["viability"],
        "disc_15_19": ev["seg_a"],
        "disc_21_26": ev["seg_b"],
        "disc_combined": ev["combined"],
    }


def _run_layer1_cross_fx_screen(
    screen_syms: Sequence[str],
    m15_paths: Dict[str, Path],
    fam_list: Sequence[str],
    needed_tfs: Sequence[int],
) -> Tuple[
    Dict[Tuple[str, int, int], Dict[str, Any]],
    Dict[str, Dict[int, List[Dict[str, Any]]]],
    Dict[str, Dict[int, List[Dict[str, Any]]]],
    int,
]:
    """
    Layer 1: Cross-FX Universal Screen across all available target FX symbols.
    Returns `(universal_grid_stats, sym_tf_segments, sym_tf_inds, eval_count)`.
    """
    sym_tf_segments: Dict[str, Dict[int, List[Dict[str, Any]]]] = {}
    sym_tf_inds: Dict[str, Dict[int, List[Dict[str, Any]]]] = {}
    sym_max_sp: Dict[str, float] = {}
    sym_exec: Dict[str, Tuple[float, float]] = {}

    for sym in screen_syms:
        if sym not in m15_paths:
            continue
        tf_segs = load_symbol_discovery_tf_segments(sym, m15_paths[sym], needed_tfs)
        tf_inds = {tf: [precompute_fri_indicators(ctx) for ctx in segs] for tf, segs in tf_segs.items()}
        sym_tf_segments[sym] = tf_segs
        sym_tf_inds[sym] = tf_inds
        sym_max_sp[sym] = float(DEFAULT_SPREAD_LIMITS.get(sym, 3.5))
        _, _, _, min_l, max_l = _get_symbol_exec_params(sym)
        sym_exec[sym] = (min_l, max_l)

    active_syms = [s for s in screen_syms if s in sym_tf_segments]
    universal_stats: Dict[Tuple[str, int, int], Dict[str, Any]] = {}
    eval_count = 0

    for fam in fam_list:
        grid = build_fri_family_grid(fam)
        for tf_min in FRI_FAMILY_TFS[fam]:
            for gi, base_p in enumerate(grid):
                params = {**base_p, "sizing_mode": "atr_norm", "target_risk_usd": 85.0}
                per_sym_rec: Dict[str, Dict[str, Any]] = {}
                pass_syms: List[str] = []
                tier_syms: List[str] = []
                worst_scores: List[float] = []

                for sym in active_syms:
                    eval_count += 1
                    segs = sym_tf_segments[sym][tf_min]
                    inds = sym_tf_inds[sym][tf_min]
                    max_sp = sym_max_sp[sym]
                    min_l, max_l = sym_exec[sym]
                    seg_sigs = []
                    tot_cnt = 0
                    for ind in inds:
                        s, sl_a, tp_a, cnt = compute_fri_signals(fam, ind, params, max_sp)
                        seg_sigs.append((s, sl_a, tp_a))
                        tot_cnt += cnt
                    if tot_cnt < 35:
                        continue
                    ev = evaluate_ta_candidate(
                        segs, seg_sigs, max_spread=max_sp, rollover_flat=0,
                        target_risk_usd=85.0, min_lot=min_l, max_lot=max_l,
                    )
                    ph = _count_pos_halves(ev)
                    passed_uni = bool(ev["seg_a"]["net"] > 0.0 and ev["seg_b"]["net"] > 0.0 and ph >= 3)
                    if passed_uni:
                        pass_syms.append(sym)
                    if ev["tier"] != "REJECTED":
                        tier_syms.append(sym)
                    w_sc = _worst_era_rank_score(ev)
                    worst_scores.append(w_sc)
                    per_sym_rec[sym] = {"ev": ev, "worst_era_score": w_sc, "pos_halves": ph}

                if not per_sym_rec:
                    continue

                cfx_pass = len(pass_syms)
                cfx_tier = len(tier_syms)
                uni_bonus = (100.0 if cfx_pass >= 3 else 0.0) + 25.0 * cfx_pass + 15.0 * cfx_tier
                med_worst = float(np.median(worst_scores)) if worst_scores else -10.0
                universal_stats[(fam, tf_min, gi)] = {
                    "family": fam,
                    "tf": int(tf_min),
                    "gi": int(gi),
                    "params": params,
                    "cross_fx_pass_count": cfx_pass,
                    "cross_fx_tier_count": cfx_tier,
                    "passing_symbols": pass_syms,
                    "tier_symbols": tier_syms,
                    "universal_score": round(uni_bonus + med_worst, 4),
                    "per_sym": per_sym_rec,
                }

    return universal_stats, sym_tf_segments, sym_tf_inds, eval_count


def _run_layer2_symbol(
    sym_u: str,
    sym_dir: Path,
    tf_segments: Dict[int, List[Dict[str, Any]]],
    tf_inds: Dict[int, List[Dict[str, Any]]],
    universal_stats: Dict[Tuple[str, int, int], Dict[str, Any]],
    fam_list: Sequence[str],
    needed_tfs: Sequence[int],
    input_root: Path,
    out_dir: Path,
    strat_dir: Optional[Path],
    max_holdout_finalists: int,
    skip_holdout: bool,
    layer1_evals: int,
) -> Dict[str, Any]:
    t0 = time.time()
    accel_type, accel_name = _detect_accelerator()
    max_sp = float(DEFAULT_SPREAD_LIMITS.get(sym_u, 3.5))
    _, _, _, min_lot, max_lot = _get_symbol_exec_params(sym_u)

    tested_configs = 0
    disc_survivors: List[Dict[str, Any]] = []
    near_misses: List[Dict[str, Any]] = []
    diag_pool: List[Dict[str, Any]] = []

    for fam in fam_list:
        fam_entries = [v for k, v in universal_stats.items() if k[0] == fam and sym_u in v["per_sym"]]
        fam_hope_seeds: List[Dict[str, Any]] = []
        for entry in fam_entries:
            tf_min = int(entry["tf"])
            gi = int(entry["gi"])
            params = dict(entry["params"])
            ps_data = entry["per_sym"][sym_u]
            ev = ps_data["ev"]
            cfx_pass = int(entry["cross_fx_pass_count"])
            cfx_tier = int(entry["cross_fx_tier_count"])
            rec = _make_candidate_record(
                f"{sym_u}_{fam}_M{tf_min}_{gi:04d}",
                sym_u, fam, tf_min, params, max_sp, 85.0, min_lot, max_lot, ev,
                cross_fx_pass_count=cfx_pass,
                cross_fx_tier_count=cfx_tier,
                passing_symbols=entry["passing_symbols"],
            )
            diag_pool.append(rec)
            if ev["tier"] != "REJECTED":
                disc_survivors.append({**rec, "disc_ts": ev["trade_ts"]})
            elif ev["seg_a"]["net"] > 0.0 and ev["seg_b"]["net"] > 0.0 and ps_data["pos_halves"] >= 3:
                near_misses.append({**rec, "disc_ts": ev["trade_ts"]})

            if ev["combined"]["trades"] >= 35 and min(float(ev["seg_a"]["pf"]), float(ev["seg_b"]["pf"])) >= 1.00:
                fam_hope_seeds.append(rec)

        # Strongly reward cross_fx_pass_count >= 3 and worst-era performance for Hope Refiner
        fam_hope_seeds.sort(
            key=lambda x: (
                1 if int(x["cross_fx_pass_count"]) >= 3 else 0,
                int(x["cross_fx_pass_count"]),
                1 if x["disc_tier"] != "REJECTED" else 0,
                float(x["worst_era_score"]),
                float(x["diag_score"]),
            ),
            reverse=True,
        )

        ri = 0
        for seed in fam_hope_seeds[:3]:
            tf_i = int(seed["tf"])
            segs_h = tf_segments[tf_i]
            inds_h = tf_inds[tf_i]
            for ex_m, sl_m, tp_m, mh, r_usd, eref in HOPE_PROFILES:
                ri += 1
                tested_configs += 1
                rp = {
                    **seed["params"],
                    "exit_mode": ex_m,
                    "sl_m": float(sl_m),
                    "tp_m": float(tp_m),
                    "max_hold": int(mh),
                    "entry_ref": eref,
                    "sizing_mode": "atr_norm",
                    "target_risk_usd": float(r_usd),
                }
                seg_sigs_h = []
                tot_h = 0
                for ind_h in inds_h:
                    sh, sl_h, tp_h, cnth = compute_fri_signals(fam, ind_h, rp, max_sp)
                    seg_sigs_h.append((sh, sl_h, tp_h))
                    tot_h += cnth
                if tot_h < 35:
                    continue
                ev_h = evaluate_ta_candidate(
                    segs_h, seg_sigs_h, max_spread=max_sp, rollover_flat=0,
                    target_risk_usd=float(r_usd), min_lot=min_lot, max_lot=max_lot,
                )
                ph_h = _count_pos_halves(ev_h)
                rec_h = _make_candidate_record(
                    f"{sym_u}_{fam}_M{tf_i}_REF{ri:02d}",
                    sym_u, fam, tf_i, rp, max_sp, float(r_usd), min_lot, max_lot, ev_h,
                    cross_fx_pass_count=int(seed["cross_fx_pass_count"]),
                    cross_fx_tier_count=int(seed["cross_fx_tier_count"]),
                    passing_symbols=seed["passing_symbols"],
                )
                diag_pool.append(rec_h)
                if ev_h["tier"] != "REJECTED":
                    disc_survivors.append({**rec_h, "disc_ts": ev_h["trade_ts"]})
                elif ev_h["seg_a"]["net"] > 0.0 and ev_h["seg_b"]["net"] > 0.0 and ph_h >= 3:
                    near_misses.append({**rec_h, "disc_ts": ev_h["trade_ts"]})

    # Layer 2 Composites: 2X/3X M15 across trail in (False, True) & (loss_cd, adv_cut) in ((0,0.0),(3,0.75))
    pool_raw = sorted(
        disc_survivors + near_misses,
        key=lambda x: (
            1 if x["disc_tier"] != "REJECTED" else 0,
            1 if int(x["cross_fx_pass_count"]) >= 3 else 0,
            float(x["worst_era_score"]),
            float(x["disc_score"]),
            float(x["diag_score"]),
        ),
        reverse=True,
    )
    ortho: List[Dict[str, Any]] = []
    for c in pool_raw:
        if any(_sym_overlap_pct(c.get("disc_ts", []), s.get("disc_ts", [])) >= 25.0 for s in ortho):
            continue
        ortho.append(c)
        if len(ortho) >= 18:
            break

    m15_segs = tf_segments[15]
    pre_by_seg: List[List[Dict[str, Any]]] = [[] for _ in range(len(m15_segs))]
    for si in range(len(m15_segs)):
        tf_map = {tf_k: (tf_segments[tf_k][si], tf_inds[tf_k][si]) for tf_k in needed_tfs if tf_k in tf_segments}
        for sp_c in ortho:
            pre_by_seg[si].append(
                build_fri_m15_component_arrays(m15_segs[si], sp_c, max_sp, tf_map=tf_map, roll_flat=-1)
            )

    comp_survivors: List[Dict[str, Any]] = []
    comp_diag: List[Dict[str, Any]] = []
    n_o = len(ortho)
    if n_o >= 2:
        combos: List[Tuple[int, ...]] = []
        for i in range(n_o):
            for j in range(i + 1, n_o):
                combos.append((i, j))
        triple_cnt = 0
        for i in range(min(n_o, 8)):
            for j in range(i + 1, min(n_o, 10)):
                for k in range(j + 1, min(n_o, 12)):
                    combos.append((i, j, k))
                    triple_cnt += 1
                    if triple_cnt >= 90:
                        break
                if triple_cnt >= 90:
                    break
            if triple_cnt >= 90:
                break

        for trail_flag in (False, True):
            tag = "TR" if trail_flag else "NT"
            for loss_cd, adv_cut in ((0, 0.0), (3, 0.75)):
                cb_tag = "CB" if loss_cd > 0 else "STD"
                for idxs in combos:
                    specs = [ortho[x] for x in idxs]
                    seg_sigs_c = [
                        compute_fri_composite_signals(
                            m15_segs[si], specs, max_sp,
                            precomp_list=[pre_by_seg[si][x] for x in idxs],
                            enable_trail=trail_flag,
                            loss_cd=loss_cd,
                            adv_cut=adv_cut,
                            roll_flat=-1,
                        )
                        for si in range(len(m15_segs))
                    ]
                    tested_configs += 1
                    ev_base = evaluate_ta_candidate(
                        m15_segs, seg_sigs_c, max_spread=max_sp, rollover_flat=-1,
                        target_risk_usd=95.0, min_lot=min_lot, max_lot=max_lot,
                    )
                    if int(ev_base["combined"]["trades"]) < 40:
                        continue
                    pos_halves = _count_pos_halves(ev_base)
                    if pos_halves < 3:
                        continue
                    if ev_base["seg_a"]["net"] <= 0.0 and ev_base["seg_b"]["net"] <= 0.0:
                        continue

                    risk_grid = (85.0, 95.0, 105.0)
                    for r_usd in risk_grid:
                        if r_usd == 95.0:
                            ev_c = ev_base
                        else:
                            tested_configs += 1
                            ev_c = evaluate_ta_candidate(
                                m15_segs, seg_sigs_c, max_spread=max_sp, rollover_flat=-1,
                                target_risk_usd=r_usd, min_lot=min_lot, max_lot=max_lot,
                            )
                        ph_c = _count_pos_halves(ev_c)
                        if ph_c < 3:
                            continue
                        cfx_min = min(int(ortho[x]["cross_fx_pass_count"]) for x in idxs)
                        cid_c = (
                            f"{sym_u}_FRIC_{tag}_{cb_tag}_{len(idxs)}X_"
                            + "_".join(f"{ortho[x]['family']}M{ortho[x]['tf']}" for x in idxs)
                            + f"_R{int(r_usd)}_"
                            + "".join(f"{x:02d}" for x in idxs)
                        )[:64]
                        c_rec = {
                            "candidate_id": cid_c,
                            "symbol": sym_u,
                            "family": "FRI_COMP",
                            "family_name": f"FRI_COMPOSITE_{len(idxs)}X_{tag}_{cb_tag}",
                            "tf": 15,
                            "enable_trail": trail_flag,
                            "loss_cd": int(loss_cd),
                            "adv_cut": float(adv_cut),
                            "roll_flat": -1,
                            "components": [
                                {"family": ortho[x]["family"], "tf": ortho[x]["tf"], "params": ortho[x]["params"]}
                                for x in idxs
                            ],
                            "max_spread": max_sp,
                            "target_risk_usd": float(r_usd),
                            "min_lot": min_lot,
                            "max_lot": max_lot,
                            "pos_halves": ph_c,
                            "cross_fx_pass_count": cfx_min,
                            "cross_fx_tier_count": min(int(ortho[x]["cross_fx_tier_count"]) for x in idxs),
                            "passing_symbols": [],
                            "worst_era_score": _worst_era_rank_score(ev_c),
                            "disc_tier": ev_c["tier"],
                            "disc_score": ev_c["score"],
                            "diag_score": ev_c["diag_score"],
                            "disc_viability": ev_c["viability"],
                            "disc_15_19": ev_c["seg_a"],
                            "disc_21_26": ev_c["seg_b"],
                            "disc_combined": ev_c["combined"],
                        }
                        comp_diag.append(c_rec)
                        if ev_c["tier"] != "REJECTED":
                            comp_survivors.append({**c_rec, "disc_ts": ev_c["trade_ts"]})
                        elif ev_c["seg_a"]["net"] > 0.0 and ev_c["seg_b"]["net"] > 0.0:
                            near_misses.append({**c_rec, "disc_ts": ev_c["trade_ts"]})

    # Gate-0 Smoke Audit & <25% Overlap Selection -> Sequential Holdout
    existing_seeds = _load_existing_seeds_normalized(sym_u, strat_dir, input_root, m15_segs)
    finalists: List[Dict[str, Any]] = []
    selected_ts: List[List[int]] = []
    per_fam: Dict[str, int] = defaultdict(int)

    all_cands = sorted(
        comp_survivors + disc_survivors,
        key=lambda x: (
            1 if x["disc_tier"] != "REJECTED" else 0,
            float(x["worst_era_score"]),
            1 if int(x.get("cross_fx_pass_count", 0)) >= 3 else 0,
            float(x["disc_score"]),
            float(x["diag_score"]),
        ),
        reverse=True,
    )
    if len(all_cands) < 6:
        seen_cids = {c["candidate_id"] for c in all_cands}
        for c in sorted(
            near_misses,
            key=lambda x: (float(x["worst_era_score"]), float(x["diag_score"])),
            reverse=True,
        ):
            if c["candidate_id"] not in seen_cids:
                all_cands.append(c)
                seen_cids.add(c["candidate_id"])
                if len(all_cands) >= 14:
                    break

    for cand in all_cands:
        if len(finalists) >= max_holdout_finalists:
            break
        fk = str(cand["family"])
        cap = 8 if fk == "FRI_COMP" else 3
        if per_fam[fk] >= cap:
            continue
        ts_c = cand.get("disc_ts", [])
        if any(_sym_overlap_pct(ts_c, pts) >= 25.0 for pts in selected_ts):
            continue
        ov_ex, _ = max_same_symbol_seed_overlap_pct(sym_u, ts_c, existing_seeds, tol_ms=15 * 60_000)
        if ov_ex >= 25.0:
            continue
        code_str = render_fri_strategy(cand)
        ast.parse(code_str)
        smoke = smoke_test_rendered_strategy(code_str, symbol=sym_u)
        if not smoke["ok"] or smoke["violations"] != 0:
            print(f"  [GATE-0 FAIL] {cand['candidate_id']} smoke={smoke}", flush=True)
            continue
        cand["code_str"] = code_str
        cand["smoke"] = smoke
        finalists.append(cand)
        selected_ts.append(ts_c)
        per_fam[fk] += 1

    print(
        f"[FRI {sym_u} DISC] l1_evals={layer1_evals} l2_tested={tested_configs} "
        f"disc={len(disc_survivors)} comp={len(comp_survivors)} gate0_finalists={len(finalists)}",
        flush=True,
    )

    if not skip_holdout and finalists:
        _evaluate_fri_holdout(sym_u, sym_dir, finalists)

    certified = [f for f in finalists if f.get("holdout_tier") in CERTIFIED_TIERS]
    out_dir.mkdir(parents=True, exist_ok=True)
    for f in finalists:
        f.pop("disc_ts", None)
        if f.get("holdout_tier") in CERTIFIED_TIERS and "code_str" in f:
            s_sub = out_dir / sym_u
            s_sub.mkdir(parents=True, exist_ok=True)
            (s_sub / f"{f['candidate_id']}.py").write_text(f["code_str"], encoding="utf-8")
        elif not skip_holdout:
            f.pop("code_str", None)
            for tk in ("holdout_15_19_tr", "holdout_21_26_tr", "holdout_15_19_stress_tr", "holdout_21_26_stress_tr"):
                f.pop(tk, None)

    diag_pool.sort(key=lambda x: (1 if x["disc_tier"] != "REJECTED" else 0, float(x["worst_era_score"])), reverse=True)
    comp_diag.sort(key=lambda x: (1 if x["disc_tier"] != "REJECTED" else 0, float(x["worst_era_score"])), reverse=True)
    top_pos_comps = [{k: v for k, v in o.items() if k != "code_str"} for o in ortho[:18]]

    report = {
        "symbol": sym_u,
        "mode": "fx_regime_invariant",
        "accelerator": f"{accel_type}:{accel_name}",
        "families": list(fam_list),
        "timeframes": list(needed_tfs),
        "layer1_evals": int(layer1_evals),
        "layer2_tested_configs": int(tested_configs),
        "disc_survivors_count": len(disc_survivors),
        "comp_survivors_count": len(comp_survivors),
        "holdout_finalists_count": len(finalists),
        "certified_count": len(certified),
        "elapsed_s": round(time.time() - t0, 1),
        "top_disc_diagnostic": [{k: v for k, v in d.items() if k != "disc_ts"} for d in diag_pool[:10]],
        "top_comp_diagnostic": [{k: v for k, v in c.items() if k != "disc_ts"} for c in comp_diag[:5]],
        "top_positive_components": top_pos_comps,
        "finalists": finalists,
    }
    rp = out_dir / f"fx_regime_inv_{sym_u}_report.json"
    rp.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"[FRI DONE {sym_u}] cert={len(certified)}/{len(finalists)} | elapsed={report['elapsed_s']}s | saved={rp}",
        flush=True,
    )
    return report


# ==============================================================================
# 6. Offline Synthetic Multi-Regime Gate-0 Self-Test (`--self-test`)
# ==============================================================================
def _build_synthetic_multi_regime_fx_stream(symbol: str = "EURGBP") -> np.ndarray:
    """
    Deterministic multi-regime synthetic FX stream spanning Asian/Euro/Fix/Weekly
    calendar sessions across ~9 weeks with alternating quiet/volatile/trend/
    exhaustion regimes so ALL 8/8 `FRI_01..FRI_08` families + composites fire >= 3 signals.
    """
    ps = float(PIP_SIZES.get(symbol.upper(), 0.0001))
    ts0 = int(pd.Timestamp("2025-01-05T22:00:00Z").timestamp() * 1000)  # Sunday 22:00 UTC FX open
    step_ms = 300_000  # 5-min ticks
    ts_list: List[int] = []
    cur_ts = ts0
    target_ticks = 18000
    while len(ts_list) < target_ticks:
        dt = pd.Timestamp(cur_ts, unit="ms", tz="UTC")
        dow = int(dt.dayofweek)
        hr = int(dt.hour)
        # Skip realistic FX weekend closure (Fri 22:00 -> Sun 22:00 UTC)
        in_weekend = (dow == 5) or (dow == 4 and hr >= 22) or (dow == 6 and hr < 22)
        if not in_weekend:
            ts_list.append(cur_ts)
        cur_ts += step_ms

    ts_arr = np.asarray(ts_list, dtype=np.int64)
    n = len(ts_arr)
    idx = np.arange(n, dtype=np.float64)
    dts = pd.to_datetime(ts_arr, unit="ms")
    hrs = dts.hour.to_numpy(np.int32)
    dows = dts.dayofweek.to_numpy(np.int32)

    # Multi-regime deterministic wave: slow weekly swings + compression/expansion bursts + intraday clock pulses
    wk_wave = 0.0110 * np.sin(2.0 * np.pi * idx / 1400.0) + 0.0065 * np.cos(2.0 * np.pi * idx / 3200.0)
    reg_block = (np.arange(n) // 480) % 4
    amp_env = np.where(reg_block == 0, 0.30, np.where(reg_block == 1, 1.35, np.where(reg_block == 2, 0.85, 1.85)))
    fast_osc = amp_env * (0.0042 * np.sin(2.0 * np.pi * idx / 110.0) + 0.0020 * np.cos(2.0 * np.pi * idx / 43.0))

    # Add session-clock impulses & periodic exhaustion spikes (deterministic)
    asian_quiet = np.where((hrs >= 0) & (hrs <= 5), 0.35, 1.0)
    lon_break = np.where((hrs >= 7) & (hrs <= 10), 0.0018 * np.sin(2.0 * np.pi * idx / 280.0), 0.0)
    fix_pulse = np.where((hrs >= 14) & (hrs <= 15), 0.0022 * np.sin(2.0 * np.pi * idx / 360.0), 0.0)
    spike_bar = np.where((np.arange(n) % 210) == 100, 0.0055, 0.0) - np.where((np.arange(n) % 210) == 195, 0.0055, 0.0)
    tue_thu_trend = np.where((dows >= 1) & (dows <= 3), 0.0015 * np.sin(2.0 * np.pi * idx / 600.0), 0.0)

    mid = 0.8550 + wk_wave + asian_quiet * fast_osc + lon_break + fix_pulse + spike_bar + tue_thu_trend
    sp_pips = np.where((hrs >= 21) | (hrs <= 1), 1.4, np.where((np.arange(n) % 37) == 0, 1.3, 0.85))
    half_sp = 0.5 * sp_pips * ps

    ticks = np.zeros(n, dtype=TICK_DTYPE)
    ticks["timestamp"] = ts_arr
    ticks["bid"] = mid - half_sp
    ticks["ask"] = mid + half_sp
    return ticks


def run_self_test() -> None:
    """Offline synthetic Gate-0 prefix-truncation & exit-mode parity self-test across FRI_01..FRI_08 + composites."""
    print("=== FX REGIME-INVARIANT MINER OFFLINE GATE-0 SELF-TEST ===", flush=True)

    # 1. Verify runtime guard if 0 vaults exist and zero forbidden symbols in targets
    try:
        resolve_fx_vault_dirs(Path("/nonexistent_fri_vault_root_check"))
        raise AssertionError("Expected RuntimeError when 0 vaults exist")
    except RuntimeError:
        print("[PASS] resolve_fx_vault_dirs raises RuntimeError when 0 vaults exist.", flush=True)

    for s in TARGET_5_NEW_FX:
        assert s not in FORBIDDEN_SYMBOLS, f"Target {s} in FORBIDDEN_SYMBOLS"

    # 2. Verify all 5 valid exit modes produce distinct flag signatures
    dummy_el = np.zeros(10, dtype=np.uint8)
    dummy_el[3] = 1
    dummy_ex = np.zeros(10, dtype=np.uint8)
    dummy_ex[7] = 1
    sigs_seen = set()
    for em in VALID_EXIT_MODES:
        el_u, ex_u, st, rat, tr_m, be_t = _exit_flags_from_mode(em, dummy_el, dummy_ex, 10)
        sig = (int(np.any(el_u)), int(np.any(ex_u)), int(st), int(rat), round(float(tr_m), 2), round(float(be_t), 2))
        sigs_seen.add(sig)
    assert len(sigs_seen) == len(VALID_EXIT_MODES), f"Duplicate exit signatures: {sigs_seen}"
    print(f"[PASS] All {len(VALID_EXIT_MODES)} exit_modes produce distinct flags.", flush=True)

    # 3. Deterministic multi-regime synthetic FX stream
    sym = "EURGBP"
    ps = float(PIP_SIZES[sym])
    ticks = _build_synthetic_multi_regime_fx_stream(sym)
    n_ticks = len(ticks)
    pref_cut = int(0.70 * n_ticks)

    def _custom_gate0_check(code_s: str, label: str) -> Dict[str, Any]:
        ns_g: Dict[str, Any] = {"__name__": f"fri_g0_{label}", "__file__": str(ROOT_DIR / "v5.2" / f"{label}.py")}
        exec(compile(code_s, f"<g0_{label}>", "exec"), ns_g)
        inst_f = ns_g["Strategy"](symbol=sym, asset=sym, pip_size=ps)
        sigs_f, sl_f, tp_f = inst_f.generate_signals(ticks)
        nz = np.where((sigs_f == 1) | (sigs_f == -1))[0]
        checked = 0
        viol = 0
        for si_idx in nz[:4]:
            cut = min(n_ticks, int(si_idx) + 1)
            inst_p = ns_g["Strategy"](symbol=sym, asset=sym, pip_size=ps)
            sigs_p, sl_p, tp_p = inst_p.generate_signals(ticks[:cut])
            checked += 1
            if int(np.count_nonzero(sigs_f[:cut] != sigs_p)) > 0:
                viol += 1
            if abs(float(sl_f[si_idx]) - float(sl_p[si_idx])) > 1e-9:
                viol += 1
            if abs(float(tp_f[si_idx]) - float(tp_p[si_idx])) > 1e-9:
                viol += 1
        return {"ok": viol == 0, "emitted_entries": int(len(nz)), "tested_signals": checked, "violations": viol}

    comp_specs: List[Dict[str, Any]] = []
    for fam in FRI_FAMILIES:
        tf_min = 60 if 60 in FRI_FAMILY_TFS[fam] else FRI_FAMILY_TFS[fam][0]
        grid = build_fri_family_grid(fam)
        assert grid, f"Empty grid for {fam}"

        ctx_full = build_fri_ctx_from_ticks(ticks, sym, tf_min, ps)
        ctx_pref = build_fri_ctx_from_ticks(ticks[:pref_cut], sym, tf_min, ps)
        assert ctx_full is not None and ctx_pref is not None
        ind_f = precompute_fri_indicators(ctx_full)
        ind_p = precompute_fri_indicators(ctx_pref)

        chosen_params = None
        chosen_sigs = None
        best_cnt = -1
        for cand_p in grid:
            p_try = {**cand_p, "sizing_mode": "atr_norm", "target_risk_usd": 85.0}
            sf, _, _, raw_cnt = compute_fri_signals(fam, ind_f, p_try, 5.0)
            ent_cnt = int(np.count_nonzero((sf == 1) | (sf == -1)))
            if ent_cnt > best_cnt:
                best_cnt = ent_cnt
                chosen_params = p_try
                chosen_sigs = sf
            if ent_cnt >= 6:
                break

        assert chosen_params is not None and chosen_sigs is not None
        assert best_cnt >= 3, f"{fam} M{tf_min} emitted only {best_cnt} entry signals (< 3)"
        if fam in ("FRI_01", "FRI_03", "FRI_05"):
            comp_specs.append({"family": fam, "tf": tf_min, "params": chosen_params})

        sig_p, _, _, _ = compute_fri_signals(fam, ind_p, chosen_params, 5.0)
        n_cmp = len(sig_p) - 1
        mism = int(np.count_nonzero(chosen_sigs[:n_cmp] != sig_p[:n_cmp]))
        assert mism == 0, f"Ctx-level truncation mismatch in {fam}: mism={mism}"

        cand = {
            "candidate_id": f"{sym}_{fam}_M{tf_min}_TEST",
            "symbol": sym,
            "family": fam,
            "tf": tf_min,
            "params": chosen_params,
            "max_spread": 5.0,
            "target_risk_usd": 85.0,
        }
        code_str = render_fri_strategy(cand)
        for bad in FORBIDDEN_SYMBOLS:
            assert bad not in code_str.upper(), f"Forbidden symbol {bad} found in rendered {fam}"
        ast.parse(code_str)
        smoke = smoke_test_rendered_strategy(code_str, symbol=sym)
        cg0 = _custom_gate0_check(code_str, fam)
        assert smoke["ok"] and smoke["violations"] == 0, f"Smoke fail {fam}: {smoke}"
        assert cg0["ok"] and cg0["violations"] == 0 and cg0["emitted_entries"] >= 3, f"Custom Gate-0 fail {fam}: {cg0}"
        print(
            f"[PASS] {fam} M{tf_min} | entries={cg0['emitted_entries']} | "
            f"direct_ctx_mism={mism} | smoke_viol={smoke['violations']} | g0_viol={cg0['violations']}",
            flush=True,
        )

    # 4. Composites across trail in (False, True) and (loss_cd, adv_cut) in ((0,0.0), (3,0.75))
    m15_full = build_fri_ctx_from_ticks(ticks, sym, 15, ps)
    m15_pref = build_fri_ctx_from_ticks(ticks[:pref_cut], sym, 15, ps)
    assert m15_full is not None and m15_pref is not None

    for trail_flag in (False, True):
        for loss_cd, adv_cut in ((0, 0.0), (3, 0.75)):
            tag = ("TR" if trail_flag else "NT") + "_" + ("CB" if loss_cd > 0 else "STD")
            csig_f, _, _ = compute_fri_composite_signals(
                m15_full, comp_specs, 5.0, enable_trail=trail_flag, loss_cd=loss_cd, adv_cut=adv_cut, roll_flat=-1
            )
            csig_p, _, _ = compute_fri_composite_signals(
                m15_pref, comp_specs, 5.0, enable_trail=trail_flag, loss_cd=loss_cd, adv_cut=adv_cut, roll_flat=-1
            )
            n_cmp_c = len(csig_p) - 1
            mism_c = int(np.count_nonzero(csig_f[:n_cmp_c] != csig_p[:n_cmp_c]))
            assert mism_c == 0, f"Composite ctx truncation mismatch ({tag}): mism={mism_c}"

            cand_c = {
                "candidate_id": f"{sym}_FRIC_{tag}_3X_TEST",
                "symbol": sym,
                "family": "FRI_COMP",
                "tf": 15,
                "enable_trail": trail_flag,
                "loss_cd": loss_cd,
                "adv_cut": adv_cut,
                "roll_flat": -1,
                "components": comp_specs,
                "max_spread": 5.0,
                "target_risk_usd": 95.0,
            }
            code_c = render_fri_strategy(cand_c)
            for bad in FORBIDDEN_SYMBOLS:
                assert bad not in code_c.upper(), f"Forbidden symbol {bad} found in rendered {tag}"
            ast.parse(code_c)
            smoke_c = smoke_test_rendered_strategy(code_c, symbol=sym)
            cg0_c = _custom_gate0_check(code_c, f"COMP_{tag}")
            assert smoke_c["ok"] and smoke_c["violations"] == 0, f"Composite smoke fail {tag}: {smoke_c}"
            assert cg0_c["ok"] and cg0_c["violations"] == 0 and cg0_c["emitted_entries"] >= 3, (
                f"Composite Gate-0 fail {tag}: {cg0_c}"
            )
            print(
                f"[PASS] FRI_COMP {tag} (trail={trail_flag}, loss_cd={loss_cd}, adv_cut={adv_cut}) | "
                f"entries={cg0_c['emitted_entries']} | direct_ctx_mism={mism_c} | "
                f"smoke_viol={smoke_c['violations']} | g0_viol={cg0_c['violations']}",
                flush=True,
            )

    print("=== ALL FX REGIME-INVARIANT SELF-TESTS PASSED (8/8 FAMILIES + 4 COMPOSITES, 0 VIOLATIONS) ===", flush=True)


# ==============================================================================
# 7. CLI Entrypoint
# ==============================================================================
def main() -> None:
    parser = argparse.ArgumentParser(description="Self-Normalized & Cross-FX Universal Regime-Invariant Miner (FRI_01..FRI_08)")
    parser.add_argument("--symbols", default=",".join(TARGET_5_NEW_FX), help="Comma-separated target FX symbols")
    parser.add_argument("--families", default=",".join(FRI_FAMILIES), help="Comma-separated FRI_01..FRI_08")
    parser.add_argument("--input-root", default="/kaggle/input", help="Input root containing ticks and *_disc_m15.parquet")
    parser.add_argument("--out-dir", default="/kaggle/working/fx_regime_inv", help="Output directory")
    parser.add_argument("--strat-dir", default=str(ROOT_DIR / "v5.2" / "strategies"), help="Existing certified strategies dir")
    parser.add_argument("--workers", type=int, default=1, help="Worker count (Holdout enforces sequential workers=1)")
    parser.add_argument("--max-holdout-finalists", type=int, default=18, help="Max finalists per symbol")
    parser.add_argument("--time-budget-sec", type=float, default=25200.0, help="Soft time budget across pipeline (s)")
    parser.add_argument("--skip-holdout", action="store_true", help="Skip Holdout phase (Discovery only)")
    parser.add_argument("--self-test", action="store_true", help="Run offline synthetic Gate-0 self-test and exit")
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

    t_start = time.time()
    in_root = Path(args.input_root)
    out_dir = Path(args.out_dir)
    strat_dir = Path(args.strat_dir) if args.strat_dir else None
    symbols = _validate_target_symbols(args.symbols.split(","))
    families = [f.strip().upper() for f in args.families.split(",") if f.strip().upper() in FRI_FAMILY_NAMES]
    if not symbols or not families:
        raise ValueError(f"Invalid symbols={symbols} or families={families}")

    vaults = resolve_fx_vault_dirs(in_root)
    m15_paths = resolve_fx_disc_m15_paths(in_root)
    needed_tfs = sorted({tf for f in families for tf in FRI_FAMILY_TFS[f]} | {15})
    print(f"[FRI INIT] vaults={sorted(vaults.keys())} m15={sorted(m15_paths.keys())} workers={int(args.workers)}", flush=True)

    # Layer 1: Cross-FX Universal Screen across all available target FX pairs
    screen_syms = [s for s in TARGET_5_NEW_FX if s in m15_paths]
    for s in symbols:
        if s in m15_paths and s not in screen_syms:
            screen_syms.append(s)
    universal_stats, sym_tf_segments, sym_tf_inds, l1_evals = _run_layer1_cross_fx_screen(
        screen_syms=screen_syms,
        m15_paths=m15_paths,
        fam_list=families,
        needed_tfs=needed_tfs,
    )
    cfx3_cnt = sum(1 for v in universal_stats.values() if int(v["cross_fx_pass_count"]) >= 3)
    print(
        f"[FRI LAYER-1 DONE] screen_syms={screen_syms} | l1_evals={l1_evals} | "
        f"configs={len(universal_stats)} | cross_fx_pass>=3: {cfx3_cnt}",
        flush=True,
    )

    top_universal = sorted(
        [
            {
                "family": v["family"],
                "tf": v["tf"],
                "params": v["params"],
                "cross_fx_pass_count": v["cross_fx_pass_count"],
                "cross_fx_tier_count": v["cross_fx_tier_count"],
                "passing_symbols": v["passing_symbols"],
                "universal_score": v["universal_score"],
            }
            for v in universal_stats.values()
        ],
        key=lambda x: (x["cross_fx_pass_count"] >= 3, x["cross_fx_pass_count"], x["universal_score"]),
        reverse=True,
    )[:25]

    reports = []
    for sym in symbols:
        elapsed_tot = time.time() - t_start
        if elapsed_tot >= float(args.time_budget_sec):
            print(f"[FRI BUDGET] Stopping cleanly before {sym} ({elapsed_tot:.0f}s >= {args.time_budget_sec:.0f}s)", flush=True)
            break
        if sym not in vaults or sym not in sym_tf_segments:
            print(f"[FRI SKIP] {sym}: vault={sym in vaults} m15={sym in sym_tf_segments}", flush=True)
            continue

        rep = _run_layer2_symbol(
            sym_u=sym,
            sym_dir=vaults[sym],
            tf_segments=sym_tf_segments[sym],
            tf_inds=sym_tf_inds[sym],
            universal_stats=universal_stats,
            fam_list=families,
            needed_tfs=needed_tfs,
            input_root=in_root,
            out_dir=out_dir,
            strat_dir=strat_dir,
            max_holdout_finalists=int(args.max_holdout_finalists),
            skip_holdout=bool(args.skip_holdout),
            layer1_evals=l1_evals,
        )
        sym_tf_segments.pop(sym, None)
        sym_tf_inds.pop(sym, None)
        gc.collect()
        reports.append({
            "symbol": sym,
            "certified": rep["certified_count"],
            "finalists": rep["holdout_finalists_count"],
            "elapsed_s": rep["elapsed_s"],
        })

    if not reports:
        raise RuntimeError(f"FRI ran 0/{len(symbols)} symbols (vaults={sorted(vaults.keys())}, m15={sorted(m15_paths.keys())})")

    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "mode": "fx_regime_invariant",
        "screen_symbols": screen_syms,
        "layer1_evals": int(l1_evals),
        "cross_fx_3plus_count": int(cfx3_cnt),
        "top_universal_configs": top_universal,
        "runs": reports,
        "total_elapsed_s": round(time.time() - t_start, 1),
    }
    (out_dir / "fx_regime_inv_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
