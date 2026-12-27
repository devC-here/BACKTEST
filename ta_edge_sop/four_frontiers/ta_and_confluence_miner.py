#!/usr/bin/env python3
"""
Systematic Entry-Level AND-Confluence & 2-of-3 Voting TA Combo Miner
(`ta_edge_sop/four_frontiers/ta_and_confluence_miner.py`)
======================================================================
Strictly-causal Discovery and blind raw-tick Dual-Era Holdout certifier
supporting BOTH the 5 FX crosses (`EURGBP`, `EURCHF`, `GBPNZD`, `AUDNZD`,
`NZDCHF`) AND `DJI30` across exact integer-hour timeframes `120, 180, 240,
360, 480` (`H2, H3, H4, H6, H8` — strictly `<= 480m`).

Architecture:
  1. 10 strictly-causal atomic TA signals (`-1 / 0 / +1` int8 per closed bar):
       - `SIG_EMA_TREND`, `SIG_DONCHIAN_BO`, `SIG_RSI_REV`, `SIG_BB_BAND`,
         `SIG_KC_BREAK`, `SIG_MACD_MOM`, `SIG_STOCH_TURN`, `SIG_CCI_EXT`,
         `SIG_IBS_PA`, `SIG_ADX_DI`
  2. 4 causal regime AND-gates:
       - `GATE_NONE`, `GATE_VOL_EXP`, `GATE_SPREAD_OK`, `GATE_HTF_ALIGN`
  3. Systematic Confluence Screening:
       - `AND2`: All `C(10, 2) = 45` pairs x `w_sync in (0, 1)` x `4` gates
         (`360` combos/TF) with fast vectorized exit default (`be_ratchet`,
         `sl_m=1.4`, `tp_m=3.2`, `max_hold=20`, `roll_flat=-1`).
       - `VOTE3`: Top-6 best individual/pairwise atomic signals -> all
         `C(6, 3) = 20` triads where `>= 2` of 3 fire in direction `d` within
         `w_sync=1` (at least one at bar `t`) x `4` gates (`80` combos/TF).
  4. Per-Symbol 8-Profile Hope Refiner across all 5 `VALID_EXIT_MODES`
     (`tp_time`, `be_ratchet`, `chandelier_22`, `ind_exit`, `tp_stale`) and
     `target_risk_usd` `(85, 95, 105)` for FX / `(75, 90, 105)` for `DJI30`.
  5. Orthogonal (`< 25%` overlap) `2X`/`3X` M15 composites via
     `_merge_composite_m15_kernel_v2` across `trail in (False, True)` and
     `(loss_cd, adv_cut) in ((0, 0.0), (3, 0.75))`, `rollover_flat=-1`,
     `pos_halves >= 3`, worst-era robustness ranking.
  6. `< 25%` overlap vs existing `--strat-dir/<SYM>/*.py`, Gate-0 audit
     (`smoke_test_rendered_strategy` with `0` violations), and sequential
     (`workers=1`) Blind Dual-Era Raw-Tick Holdout with `WARMUP_PREV_WEEKS = 8`,
     `1.0x` & `1.35x` widened spread, corrupt-parquet skip guard, and `>= 5.00%`
     combined annual return certification (`HOLDOUT`).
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
import hashlib
import itertools
import json
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from tick_engine.core.causal_bars import (  # noqa: E402
    align_htf_to_ltf,
    build_causal_time_bars,
    get_session_hours,
    resample_causal_bars,
)
from tick_engine.core.config import PIP_SIZES, PIP_VALUES_USD  # noqa: E402
from tick_engine.core.engine import TICK_DTYPE, run_matching_loop  # noqa: E402
from ta_edge_sop.ta_core import (  # noqa: E402
    CERTIFIED_TIERS,
    DEFAULT_SPREAD_LIMITS,
    MACRO_13_SYMBOLS,
    adx,
    adx_di,
    atr,
    build_dynamic_exit_signals_v3,
    compute_account_metrics,
    compute_causal_week_end,
    donchian_prev,
    ema,
    er,
    evaluate_ta_candidate,
    grade_dual_era_viability,
    macd,
    rsi,
    sma,
    smoke_test_rendered_strategy,
    stoch_kd,
)
from ta_edge_sop.lib import (  # noqa: E402
    bollinger,
    keltner,
    shift_past,
)
from ta_edge_sop.intraday_families_10yr import (  # noqa: E402
    _exit_flags_from_mode,
    _get_symbol_exec_params,
    _merge_composite_m15_kernel_v2,
)
from ta_edge_sop.four_frontiers.new5_fx_specialist_miner import (  # noqa: E402
    _find_week_file,
    _load_chunk_ticks,
    _load_existing_seeds_safe,
    _safe_load_ticks,
    _sym_overlap_pct,
    _widen_spread,
    load_symbol_discovery_tf_segments,
    resolve_fx_disc_m15_paths,
    resolve_fx_vault_dirs,
)
from ta_edge_sop.four_frontiers.dukascopy_macro_miner import (  # noqa: E402
    _load_era_holdout_chunk_with_warmup,  # noqa: F401
    _resolve_week_parquet,
    build_discovery_m15_cache,
    get_macro_asset_spec,
    load_dual_era_split,
    register_macro_miner_specs,
)
from ta_edge_sop.four_frontiers.dji30_cash_session_miner import (  # noqa: E402
    _build_disc_m15_cache_safe,
    _resolve_dji30_manifest_root,
)
from ta_edge_sop.four_frontiers.plan3_multiasset_miner import (  # noqa: E402
    _build_multiasset_segment_context,
    compute_multiasset_week_end,
    evaluate_multiasset_candidate,
)

# Register DJI30 and macro asset specs immediately on import
register_macro_miner_specs()

FX_5_CROSSES: Tuple[str, ...] = ("EURGBP", "EURCHF", "GBPNZD", "AUDNZD", "NZDCHF")
DJI30_SYMBOL: str = "DJI30"
ALL_TARGET_SYMBOLS: Tuple[str, ...] = FX_5_CROSSES + (DJI30_SYMBOL,)
FORBIDDEN_SYMBOLS: frozenset[str] = frozenset({
    "USDJPY",
    "USATECHIDXUSD",
    "NSXUSD",
    "AUDCAD",
    "EURNZD",
    "GBPCHF",
    "NZDCAD",
})

VALID_TIMEFRAMES: Tuple[int, ...] = (120, 180, 240, 360, 480)
VALID_TIMEFRAME_SET: frozenset[int] = frozenset(VALID_TIMEFRAMES)
VALID_EXIT_MODES: Tuple[str, ...] = (
    "tp_time",
    "be_ratchet",
    "chandelier_22",
    "ind_exit",
    "tp_stale",
)
VALID_EXIT_SET: frozenset[str] = frozenset(VALID_EXIT_MODES)

ATOMIC_SIGNALS: Tuple[str, ...] = (
    "SIG_EMA_TREND",
    "SIG_DONCHIAN_BO",
    "SIG_RSI_REV",
    "SIG_BB_BAND",
    "SIG_KC_BREAK",
    "SIG_MACD_MOM",
    "SIG_STOCH_TURN",
    "SIG_CCI_EXT",
    "SIG_IBS_PA",
    "SIG_ADX_DI",
)
ATOMIC_SIGNAL_SET: frozenset[str] = frozenset(ATOMIC_SIGNALS)
ATOMIC_SHORT_CODES: Dict[str, str] = {
    "SIG_EMA_TREND": "EMA",
    "SIG_DONCHIAN_BO": "DON",
    "SIG_RSI_REV": "RSI",
    "SIG_BB_BAND": "BB",
    "SIG_KC_BREAK": "KC",
    "SIG_MACD_MOM": "MACD",
    "SIG_STOCH_TURN": "STO",
    "SIG_CCI_EXT": "CCI",
    "SIG_IBS_PA": "IBS",
    "SIG_ADX_DI": "ADX",
}
MR_ATOMIC_SET: frozenset[str] = frozenset({
    "SIG_RSI_REV",
    "SIG_BB_BAND",
    "SIG_STOCH_TURN",
    "SIG_CCI_EXT",
    "SIG_IBS_PA",
})

REGIME_GATES: Tuple[str, ...] = (
    "GATE_NONE",
    "GATE_VOL_EXP",
    "GATE_SPREAD_OK",
    "GATE_HTF_ALIGN",
)
REGIME_GATE_SET: frozenset[str] = frozenset(REGIME_GATES)
GATE_SHORT_CODES: Dict[str, str] = {
    "GATE_NONE": "GN",
    "GATE_VOL_EXP": "GVE",
    "GATE_SPREAD_OK": "GSP",
    "GATE_HTF_ALIGN": "GH",
}

FX_RISK_LEVELS: Tuple[float, ...] = (85.0, 95.0, 105.0)
DJI30_RISK_LEVELS: Tuple[float, ...] = (75.0, 90.0, 105.0)

FX_HOPE_PROFILES: Tuple[Tuple[str, float, float, int, float, int], ...] = (
    ("be_ratchet", 1.3, 3.0, 18, 85.0, -1),
    ("be_ratchet", 1.5, 3.6, 24, 95.0, 0),
    ("chandelier_22", 1.5, 4.0, 26, 95.0, -1),
    ("chandelier_22", 1.7, 4.4, 30, 105.0, -1),
    ("ind_exit", 1.4, 3.2, 20, 85.0, 0),
    ("ind_exit", 1.5, 3.6, 24, 105.0, -1),
    ("tp_stale", 1.4, 3.0, 18, 95.0, 0),
    ("tp_time", 1.6, 3.6, 24, 95.0, -1),
)
DJI30_HOPE_PROFILES: Tuple[Tuple[str, float, float, int, float, int], ...] = (
    ("be_ratchet", 1.4, 3.0, 18, 75.0, -1),
    ("be_ratchet", 1.6, 3.6, 24, 90.0, 0),
    ("chandelier_22", 1.5, 4.0, 26, 90.0, -1),
    ("chandelier_22", 1.7, 4.4, 30, 105.0, -1),
    ("ind_exit", 1.4, 3.2, 20, 75.0, 0),
    ("ind_exit", 1.6, 3.6, 24, 105.0, -1),
    ("tp_stale", 1.4, 3.0, 18, 90.0, 0),
    ("tp_time", 1.7, 3.8, 24, 90.0, -1),
)

WARMUP_PREV_WEEKS = 8
FX_HOLDOUT_CHUNK_WEEKS = 20
DJI30_HOLDOUT_CHUNK_WEEKS = 10
EXISTING_OVERLAP_MAX_PCT = 25.0
PEER_OVERLAP_MAX_PCT = 25.0
CERT_MIN_COMB_ANN_PCT = 5.00


# ==============================================================================
# 1. Input Validators, ID Formatting & Execution Parameter Helpers
# ==============================================================================
def validate_target_symbol(symbol: str) -> str:
    sym = str(symbol).strip().upper()
    if not sym:
        raise ValueError("Empty symbol provided")
    if sym in FORBIDDEN_SYMBOLS:
        raise ValueError(f"Forbidden symbol {sym!r} is strictly excluded.")
    if sym not in ALL_TARGET_SYMBOLS:
        raise ValueError(f"Unsupported target symbol {sym!r}; expected one of {ALL_TARGET_SYMBOLS}")
    if sym == DJI30_SYMBOL:
        register_macro_miner_specs()
    return sym


def validate_target_symbols(symbols: Sequence[str]) -> List[str]:
    out: List[str] = []
    seen: set[str] = set()
    for raw in symbols:
        if not str(raw).strip():
            continue
        sym = validate_target_symbol(raw)
        if sym not in seen:
            seen.add(sym)
            out.append(sym)
    if not out:
        raise ValueError("No valid target symbols specified.")
    return out


def validate_timeframes(timeframes: Sequence[int]) -> List[int]:
    out: List[int] = []
    seen: set[int] = set()
    for raw in timeframes:
        tf = int(raw)
        if tf > 480 or tf not in VALID_TIMEFRAME_SET:
            raise ValueError(
                f"Invalid timeframe {tf}; strictly allowed exact integer-hour timeframes "
                f"<= 480m are {VALID_TIMEFRAMES}."
            )
        if tf not in seen:
            seen.add(tf)
            out.append(tf)
    if not out:
        raise ValueError("No valid timeframes specified.")
    return out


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


def _symbol_exec_meta(symbol: str) -> Dict[str, Any]:
    sym = validate_target_symbol(symbol)
    comm_p, base_slip, stress_slip, min_lot, max_lot = _get_symbol_exec_params(sym)
    if sym == DJI30_SYMBOL:
        spec = get_macro_asset_spec(sym)
        return {
            "symbol": sym,
            "pip_size": float(spec["pip_size"]),
            "pip_val_usd": float(spec["pip_val_usd"]),
            "max_spread": float(spec["max_spread"]),
            "spread_floor_pips": float(spec["spread_floor_pips"]),
            "comm_pips": float(comm_p),
            "base_slip": float(base_slip),
            "stress_slip": float(stress_slip),
            "min_lot": float(min_lot),
            "max_lot": float(max_lot),
            "max_sl_pips": float(spec["max_sl_pips"]),
            "default_risk_usd": float(spec["target_risk_usd"]),
            "risk_levels": DJI30_RISK_LEVELS,
            "hope_profiles": DJI30_HOPE_PROFILES,
            "is_macro": True,
        }
    return {
        "symbol": sym,
        "pip_size": float(PIP_SIZES[sym]),
        "pip_val_usd": float(PIP_VALUES_USD[sym]),
        "max_spread": float(DEFAULT_SPREAD_LIMITS.get(sym, 3.5)),
        "spread_floor_pips": 0.1,
        "comm_pips": float(comm_p),
        "base_slip": float(base_slip),
        "stress_slip": float(stress_slip),
        "min_lot": float(min_lot),
        "max_lot": float(max_lot),
        "max_sl_pips": 220.0,
        "default_risk_usd": 85.0,
        "risk_levels": FX_RISK_LEVELS,
        "hope_profiles": FX_HOPE_PROFILES,
        "is_macro": False,
    }


def _short_cid(prefix: str, unique_seed: str) -> str:
    clean = "".join(ch if (ch.isalnum() or ch == "_") else "_" for ch in prefix)
    if len(clean) <= 64:
        return clean
    h_sfx = hashlib.sha1(unique_seed.encode("utf-8")).hexdigest()[:6]
    return f"{clean[:57]}_{h_sfx}"


def _make_combo_cid(
    sym: str,
    combo_mode: str,
    signals: Sequence[str],
    w_sync: int,
    gate: str,
    tf_min: int,
    tag: str,
) -> str:
    s_codes = "_".join(ATOMIC_SHORT_CODES.get(s, s) for s in signals)
    g_code = GATE_SHORT_CODES.get(gate, gate)
    m_code = "A2" if combo_mode == "AND2" else ("V3" if combo_mode == "VOTE3" else "AT")
    w_tag = f"W{int(w_sync)}" if combo_mode == "AND2" else "W1"
    raw = f"{sym}_TAC_{m_code}_{s_codes}_{w_tag}_{g_code}_M{int(tf_min)}_{tag}"
    return _short_cid(raw, f"{sym}|{combo_mode}|{signals}|{w_sync}|{gate}|{tf_min}|{tag}")


# ==============================================================================
# 2. Fast Strictly-Causal TA Indicators & 10 Atomic Signals + 4 Regime Gates
# ==============================================================================
def _fast_cci(h: np.ndarray, l: np.ndarray, c: np.ndarray, p: int = 20) -> np.ndarray:
    """Exact strictly-causal CCI(p) matching `ta_core.cci` without Python `.apply` overhead."""
    n = len(c)
    out = np.full(n, np.nan, dtype=np.float64)
    if n < p or p < 2:
        return out
    tp = (h + l + c) / 3.0
    ma = sma(tp, p)
    win = np.lib.stride_tricks.sliding_window_view(tp, p)
    mu_w = np.mean(win, axis=1, keepdims=True)
    mad_v = np.mean(np.abs(win - mu_w), axis=1)
    mad = np.full(n, np.nan, dtype=np.float64)
    mad[p - 1 :] = mad_v
    valid = np.isfinite(ma) & np.isfinite(mad) & (mad > 1e-12)
    out[valid] = (tp[valid] - ma[valid]) / (0.015 * mad[valid])
    return out


def _compute_fx_swing_week_end(
    bms: np.ndarray,
    c_dow: np.ndarray,
    c_hr: np.ndarray,
    tf_min: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Strictly causal Friday-close & weekend/gap-boundary detector for integer-hour
    FX timeframes (`120..480m`). Uses `max(18, 2 * tf_hours + 2)` hours so
    normal H4/H6/H8 bar spacing never triggers false `week_end = 1`.
    """
    fri_close = (((c_dow == 4) & (c_hr >= 20)) | (c_dow >= 5)).astype(np.uint8)
    gap_hrs = max(18, (int(tf_min) // 60) * 2 + 2) if int(tf_min) >= 120 else 6
    gap_reset = np.zeros(len(bms), dtype=np.uint8)
    if len(bms) > 1:
        gap_reset[1:] = ((bms[1:] - bms[:-1]) > gap_hrs * 3600_000).astype(np.uint8)
    week_end = np.maximum(fri_close, gap_reset).astype(np.uint8)
    return fri_close, week_end


def _ensure_ctx_swing_week_end(ctx: Dict[str, Any]) -> Dict[str, Any]:
    """Ensures `ctx['week_end']` never fires false `> 6h` gaps on H4/H6/H8 FX contexts."""
    sym = str(ctx.get("symbol", "")).upper()
    tf_min = int(ctx.get("tf", 15))
    bms = ctx["cm"]
    c_dow = ctx["c_dow"]
    c_hr = ctx["c_hr"]
    if sym == DJI30_SYMBOL or sym in MACRO_13_SYMBOLS:
        fri_close, week_end = compute_multiasset_week_end(bms, c_dow, c_hr)
    elif tf_min >= 120:
        fri_close, week_end = _compute_fx_swing_week_end(bms, c_dow, c_hr, tf_min)
    else:
        fri_close, week_end = compute_causal_week_end(bms, c_dow, c_hr)
    ctx["fri_close"] = fri_close
    ctx["week_end"] = week_end
    return ctx


def precompute_tac_features(ctx: Dict[str, Any]) -> Dict[str, Any]:
    """
    Precomputes ALL indicators, the 10 strictly-causal atomic TA signals (`int8`
    `-1 / 0 / +1`), their 1-bar causal sync masks, and the 4 causal regime gates
    once per `(symbol, tf, segment)` context.
    """
    _ensure_ctx_swing_week_end(ctx)
    sym = str(ctx["symbol"]).upper()
    tf_min = int(ctx["tf"])
    ps = float(ctx["ps"])
    n = int(ctx["n"])

    o = np.asarray(ctx["o"], dtype=np.float64)
    h = np.asarray(ctx["h"], dtype=np.float64)
    l = np.asarray(ctx["l"], dtype=np.float64)
    c = np.asarray(ctx["c"], dtype=np.float64)
    sp = np.asarray(ctx["sp"], dtype=np.float64)

    if "bo" in ctx and "ac" in ctx:
        bo, bh, bl, bc = ctx["bo"], ctx["bh"], ctx["bl"], ctx["bc"]
        ao, ah, al, ac = ctx["ao"], ctx["ah"], ctx["al"], ctx["ac"]
    else:
        half_sp = 0.5 * sp * ps
        wick_pad = 0.20 * sp * ps
        bo, bh, bl, bc = o - half_sp, h - half_sp, l - half_sp - wick_pad, c - half_sp
        ao, ah, al, ac = o + half_sp, h + half_sp + wick_pad, l + half_sp, c + half_sp

    atr14 = atr(h, l, c, 14)
    atr50 = atr(h, l, c, 50)
    atr14_pips = np.maximum(atr14 / ps, 1.5)
    atr_safe = np.where(np.isfinite(atr14), atr14, ps * 15.0)
    pc = shift_past(c, 1)

    e10 = ema(c, 10)
    e20 = ema(c, 20)
    e50 = ema(c, 50)
    pe10 = shift_past(e10, 1)
    pe20 = shift_past(e20, 1)

    prev_hh20, prev_ll20 = donchian_prev(h, l, 20)

    r14 = rsi(c, 14)
    pr14 = shift_past(r14, 1)

    bb_mid, bb_up, bb_lo = bollinger(c, 20, 2.0)
    pbb_up = shift_past(bb_up, 1)
    pbb_lo = shift_past(bb_lo, 1)

    _, kc_up, kc_lo = keltner(h, l, c, ema_p=20, atr_p=14, mult=1.5)

    _, _, macd_hist = macd(c, 12, 26, 9)
    pmacd_h1 = shift_past(macd_hist, 1)
    pmacd_h2 = shift_past(macd_hist, 2)

    stoch_k, stoch_d = stoch_kd(h, l, c, k_p=14, smooth=3, d_p=3)
    pstoch_k = shift_past(stoch_k, 1)
    pstoch_d = shift_past(stoch_d, 1)

    cci20 = _fast_cci(h, l, c, 20)
    pcci20 = shift_past(cci20, 1)

    rng = h - l
    eps = max(ps, 1e-12)
    rng_safe = np.maximum(rng, eps)
    ibs = (c - l) / rng_safe
    br = np.abs(c - o) / rng_safe

    adx14, pdi14, ndi14 = adx_di(h, l, c, 14)

    def _emit_int8(l_mask: np.ndarray, s_mask: np.ndarray) -> np.ndarray:
        arr = np.zeros(n, dtype=np.int8)
        arr[l_mask & ~s_mask] = 1
        arr[s_mask & ~l_mask] = -1
        return arr

    # 1. SIG_EMA_TREND: EMA(20) vs EMA(50) alignment + close cross back above/below EMA(10)/EMA(20)
    s1_l = (
        np.isfinite(e50) & np.isfinite(e20) & np.isfinite(e10)
        & np.isfinite(pe10) & np.isfinite(pe20) & np.isfinite(pc)
        & (e20 > e50)
        & (((pc <= pe10) & (c > e10)) | ((pc <= pe20) & (c > e20)))
    )
    s1_s = (
        np.isfinite(e50) & np.isfinite(e20) & np.isfinite(e10)
        & np.isfinite(pe10) & np.isfinite(pe20) & np.isfinite(pc)
        & (e20 < e50)
        & (((pc >= pe10) & (c < e10)) | ((pc >= pe20) & (c < e20)))
    )

    # 2. SIG_DONCHIAN_BO: Causal shifted Donchian(20) breakout
    s2_l = np.isfinite(prev_hh20) & (c > prev_hh20)
    s2_s = np.isfinite(prev_ll20) & (c < prev_ll20)

    # 3. SIG_RSI_REV: RSI(14) extreme snapback
    s3_l = np.isfinite(r14) & np.isfinite(pr14) & (pr14 <= 32.0) & (r14 > pr14)
    s3_s = np.isfinite(r14) & np.isfinite(pr14) & (pr14 >= 68.0) & (r14 < pr14)

    # 4. SIG_BB_BAND: Bollinger(20, 2.0) band re-entry reversion
    s4_l = np.isfinite(pc) & np.isfinite(pbb_lo) & np.isfinite(bb_lo) & (pc < pbb_lo) & (c >= bb_lo)
    s4_s = np.isfinite(pc) & np.isfinite(pbb_up) & np.isfinite(bb_up) & (pc > pbb_up) & (c <= bb_up)

    # 5. SIG_KC_BREAK: Keltner(20, 1.5) breakout
    s5_l = np.isfinite(kc_up) & (c > kc_up)
    s5_s = np.isfinite(kc_lo) & (c < kc_lo)

    # 6. SIG_MACD_MOM: MACD(12, 26, 9) histogram turn / zero-line cross
    s6_l = (
        np.isfinite(macd_hist) & np.isfinite(pmacd_h1)
        & (
            ((macd_hist > 0.0) & (pmacd_h1 <= 0.0))
            | (np.isfinite(pmacd_h2) & (macd_hist > pmacd_h1) & (pmacd_h1 <= pmacd_h2) & (pmacd_h1 < 0.0))
        )
    )
    s6_s = (
        np.isfinite(macd_hist) & np.isfinite(pmacd_h1)
        & (
            ((macd_hist < 0.0) & (pmacd_h1 >= 0.0))
            | (np.isfinite(pmacd_h2) & (macd_hist < pmacd_h1) & (pmacd_h1 >= pmacd_h2) & (pmacd_h1 > 0.0))
        )
    )

    # 7. SIG_STOCH_TURN: Stochastic(14, 3) %K/%D cross from < 25 / > 75
    s7_l = (
        np.isfinite(stoch_k) & np.isfinite(stoch_d) & np.isfinite(pstoch_k) & np.isfinite(pstoch_d)
        & (stoch_k > stoch_d) & (pstoch_k <= pstoch_d) & (np.minimum(pstoch_k, pstoch_d) < 25.0)
    )
    s7_s = (
        np.isfinite(stoch_k) & np.isfinite(stoch_d) & np.isfinite(pstoch_k) & np.isfinite(pstoch_d)
        & (stoch_k < stoch_d) & (pstoch_k >= pstoch_d) & (np.maximum(pstoch_k, pstoch_d) > 75.0)
    )

    # 8. SIG_CCI_EXT: CCI(20) extreme snapback
    s8_l = np.isfinite(cci20) & np.isfinite(pcci20) & (pcci20 <= -120.0) & (cci20 > pcci20)
    s8_s = np.isfinite(cci20) & np.isfinite(pcci20) & (pcci20 >= 120.0) & (cci20 < pcci20)

    # 9. SIG_IBS_PA: Internal Bar Strength <= 0.20 / >= 0.80 with body sanity
    ibs_rng_ok = np.isfinite(atr14) & (rng >= np.maximum(2.0 * ps, 0.20 * atr_safe)) & (br >= 0.15)
    s9_l = ibs_rng_ok & (ibs <= 0.20)
    s9_s = ibs_rng_ok & (ibs >= 0.80)

    # 10. SIG_ADX_DI: ADX(14) >= 20 directional +DI > -DI / -DI > +DI impulse
    s10_l = np.isfinite(adx14) & np.isfinite(pdi14) & np.isfinite(ndi14) & (adx14 >= 20.0) & (pdi14 > ndi14)
    s10_s = np.isfinite(adx14) & np.isfinite(pdi14) & np.isfinite(ndi14) & (adx14 >= 20.0) & (ndi14 > pdi14)

    atomic_sigs: Dict[str, np.ndarray] = {
        "SIG_EMA_TREND": _emit_int8(s1_l, s1_s),
        "SIG_DONCHIAN_BO": _emit_int8(s2_l, s2_s),
        "SIG_RSI_REV": _emit_int8(s3_l, s3_s),
        "SIG_BB_BAND": _emit_int8(s4_l, s4_s),
        "SIG_KC_BREAK": _emit_int8(s5_l, s5_s),
        "SIG_MACD_MOM": _emit_int8(s6_l, s6_s),
        "SIG_STOCH_TURN": _emit_int8(s7_l, s7_s),
        "SIG_CCI_EXT": _emit_int8(s8_l, s8_s),
        "SIG_IBS_PA": _emit_int8(s9_l, s9_s),
        "SIG_ADX_DI": _emit_int8(s10_l, s10_s),
    }

    l_now: Dict[str, np.ndarray] = {}
    s_now: Dict[str, np.ndarray] = {}
    l_win1: Dict[str, np.ndarray] = {}
    s_win1: Dict[str, np.ndarray] = {}
    for k, arr in atomic_sigs.items():
        ln = arr == 1
        sn = arr == -1
        lp = np.zeros(n, dtype=bool)
        sp_m = np.zeros(n, dtype=bool)
        if n > 1:
            lp[1:] = ln[:-1]
            sp_m[1:] = sn[:-1]
        l_now[k] = ln
        s_now[k] = sn
        l_win1[k] = ln | lp
        s_win1[k] = sn | sp_m

    # 4 Causal Regime AND-Gates
    ones = np.ones(n, dtype=bool)
    vol_ratio = atr14 / np.maximum(atr50, max(ps * 1e-6, 1e-12))
    gate_vol = np.isfinite(vol_ratio) & (vol_ratio >= 0.95)

    sp_atr = sp / np.maximum(atr14_pips, 1.0)
    med150 = pd.Series(sp_atr).rolling(150, min_periods=30).median().shift(1).to_numpy(np.float64)
    gate_sp = np.isfinite(med150) & (sp_atr <= med150)

    htf_l = np.asarray(ctx["h4_not_strong_bear"], dtype=bool)
    htf_s = np.asarray(ctx["h4_not_strong_bull"], dtype=bool)

    gates: Dict[str, Tuple[np.ndarray, np.ndarray]] = {
        "GATE_NONE": (ones, ones),
        "GATE_VOL_EXP": (gate_vol, gate_vol),
        "GATE_SPREAD_OK": (gate_sp, gate_sp),
        "GATE_HTF_ALIGN": (htf_l, htf_s),
    }

    return {
        "symbol": sym,
        "tf": tf_min,
        "ps": ps,
        "n": n,
        "o": o, "h": h, "l": l, "c": c, "sp": sp, "cm": ctx["cm"],
        "bo": bo, "bh": bh, "bl": bl, "bc": bc,
        "ao": ao, "ah": ah, "al": al, "ac": ac,
        "o_hr": ctx["o_hr"], "c_hr": ctx["c_hr"], "c_dow": ctx["c_dow"],
        "fri_close": ctx["fri_close"], "week_end": ctx["week_end"],
        "atr14": atr14,
        "atr14_pips": atr14_pips,
        "e20": e20,
        "bb_mid": bb_mid,
        "atomic_sigs": atomic_sigs,
        "l_now": l_now,
        "s_now": s_now,
        "l_win1": l_win1,
        "s_win1": s_win1,
        "gates": gates,
    }


def compute_tac_raw_entries(
    ind: Dict[str, Any],
    params: Dict[str, Any],
    max_sp: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """
    Computes strictly-causal `AND2`, `VOTE3`, or `ATOMIC` raw entry signals,
    causal indicator exit flags `(el, ex_s)`, and raw signal count.
    """
    n = int(ind["n"])
    combo_mode = str(params.get("combo_mode", "AND2")).strip().upper()
    sigs_req = [str(s).strip().upper() for s in params.get("signals", ())]
    gate_name = str(params.get("gate", "GATE_NONE")).strip().upper()
    w_sync = int(params.get("w_sync", 0))

    if gate_name not in REGIME_GATE_SET:
        raise ValueError(f"Unsupported regime gate {gate_name!r}; expected {REGIME_GATES}")
    for s in sigs_req:
        if s not in ATOMIC_SIGNAL_SET:
            raise ValueError(f"Unsupported atomic signal {s!r}; expected {ATOMIC_SIGNALS}")

    l_now = ind["l_now"]
    s_now = ind["s_now"]
    l_win1 = ind["l_win1"]
    s_win1 = ind["s_win1"]

    if combo_mode == "ATOMIC":
        if len(sigs_req) != 1:
            raise ValueError(f"ATOMIC mode requires 1 signal, got {sigs_req}")
        sk = sigs_req[0]
        raw_l = l_now[sk]
        raw_s = s_now[sk]
    elif combo_mode == "AND2":
        if len(sigs_req) != 2:
            raise ValueError(f"AND2 mode requires 2 signals, got {sigs_req}")
        a, b = sigs_req[0], sigs_req[1]
        if w_sync == 0:
            raw_l = l_now[a] & l_now[b]
            raw_s = s_now[a] & s_now[b]
        elif w_sync == 1:
            raw_l = l_win1[a] & l_win1[b] & (l_now[a] | l_now[b])
            raw_s = s_win1[a] & s_win1[b] & (s_now[a] | s_now[b])
        else:
            raise ValueError(f"AND2 w_sync must be 0 or 1, got {w_sync}")
    elif combo_mode == "VOTE3":
        if len(sigs_req) != 3:
            raise ValueError(f"VOTE3 mode requires 3 signals, got {sigs_req}")
        a, b, c_sig = sigs_req[0], sigs_req[1], sigs_req[2]
        cnt_l = (
            l_win1[a].astype(np.int8)
            + l_win1[b].astype(np.int8)
            + l_win1[c_sig].astype(np.int8)
        )
        cnt_s = (
            s_win1[a].astype(np.int8)
            + s_win1[b].astype(np.int8)
            + s_win1[c_sig].astype(np.int8)
        )
        raw_l = (cnt_l >= 2) & (l_now[a] | l_now[b] | l_now[c_sig])
        raw_s = (cnt_s >= 2) & (s_now[a] | s_now[b] | s_now[c_sig])
    else:
        raise ValueError(f"Unsupported combo_mode {combo_mode!r}")

    sym = str(ind.get("symbol", "")).upper()
    meta = _symbol_exec_meta(sym) if sym else {"max_sl_pips": 220.0}
    max_sl_p = float(meta["max_sl_pips"])
    sl_m = float(params.get("sl_m", 1.4))

    base_ok = (
        (np.arange(n) >= 25)
        & (ind["sp"] <= float(max_sp))
        & np.isfinite(ind["atr14"])
        & (ind["atr14"] > 0.0)
        & (ind["atr14_pips"] * sl_m <= max_sl_p * 2.0)
    )
    gate_l, gate_s = ind["gates"][gate_name]

    sig_l = raw_l & ~raw_s & gate_l & base_ok
    sig_s = raw_s & ~raw_l & gate_s & base_ok

    d_mode = str(params.get("dir_mode", "both")).strip().lower()
    if d_mode == "long_only":
        sig_s = np.zeros(n, dtype=bool)
    elif d_mode == "short_only":
        sig_l = np.zeros(n, dtype=bool)

    es = np.zeros(n, dtype=np.int8)
    es[sig_l] = 1
    es[sig_s] = -1

    # Strictly-causal indicator exit flags for `ind_exit` mode
    c_arr = ind["c"]
    e20 = ind["e20"]
    mr_cnt = sum(1 for s in sigs_req if s in MR_ATOMIC_SET)
    if mr_cnt * 2 >= len(sigs_req):
        el = (np.isfinite(e20) & ((c_arr >= e20) | raw_s)).astype(np.uint8)
        ex_s = (np.isfinite(e20) & ((c_arr <= e20) | raw_l)).astype(np.uint8)
    else:
        el = (np.isfinite(e20) & ((c_arr < e20) | raw_s)).astype(np.uint8)
        ex_s = (np.isfinite(e20) & ((c_arr > e20) | raw_l)).astype(np.uint8)

    return es, el, ex_s, int(np.count_nonzero(es))


def compute_tac_signals(
    ind: Dict[str, Any],
    params: Dict[str, Any],
    max_sp: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Finalizes causal Bid/Ask exit-lifecycle signals for a combo configuration."""
    es, el, ex_s, cnt = compute_tac_raw_entries(ind, params, max_sp)
    n = int(ind["n"])
    ex_mode = str(params.get("exit_mode", "be_ratchet"))
    if ex_mode not in VALID_EXIT_SET:
        raise ValueError(f"Unsupported exit_mode {ex_mode!r}; valid: {VALID_EXIT_MODES}")

    el_use, ex_use, stale, ratchet, trail_m, be_trig = _exit_flags_from_mode(ex_mode, el, ex_s, n)
    sym = str(ind.get("symbol", "")).upper()
    meta = _symbol_exec_meta(sym) if sym else {
        "comm_pips": 0.40, "base_slip": 0.20, "max_sl_pips": 220.0,
    }
    max_sl_p = float(meta["max_sl_pips"])
    atr_def = 25.0 if sym == DJI30_SYMBOL else 12.0
    atr_safe = np.nan_to_num(ind["atr14_pips"], nan=atr_def)
    sl_a = np.clip(atr_safe * float(params.get("sl_m", 1.4)), 7.0, max_sl_p)
    tp_a = np.clip(atr_safe * float(params.get("tp_m", 3.2)), 10.5, max_sl_p * 3.2)

    roll_flat = int(params.get("roll_flat", -1))
    if roll_flat not in (0, -1):
        roll_flat = -1

    sigs = build_dynamic_exit_signals_v3(
        es, el_use, ex_use, sl_a, tp_a,
        max(5, int(params.get("max_hold", 20))),
        ind["fri_close"], ind["week_end"], ind["c_hr"],
        ind["bo"], ind["bh"], ind["bl"], ind["bc"],
        ind["ao"], ind["ah"], ind["al"], ind["ac"],
        ind["atr14"], float(ind["ps"]), float(meta["comm_pips"]), float(meta["base_slip"]),
        stale, ratchet, roll_flat, trail_m, be_trig,
        int(params.get("loss_cd", 0)),
        float(params.get("adv_cut", 0.0)),
        int(params.get("prog_lock", 0)),
    )
    return sigs, sl_a, tp_a, cnt


# ==============================================================================
# 3. Unified M15 Context Resampling & `_merge_composite_m15_kernel_v2` Composites
# ==============================================================================
def _build_tac_tf_ctx(m15_ctx: Dict[str, Any], tf_min: int) -> Dict[str, Any]:
    if tf_min == 15:
        return _ensure_ctx_swing_week_end(m15_ctx)
    sym = str(m15_ctx.get("symbol", "")).upper()
    meta = _symbol_exec_meta(sym) if sym else {"pip_size": float(m15_ctx["ps"]), "spread_floor_pips": 0.1}
    ps = float(m15_ctx["ps"])
    sp_floor = float(meta["spread_floor_pips"])
    m15_bars = m15_ctx["bars"]
    bars_k = resample_causal_bars(m15_bars, timeframe_min=int(tf_min), pip_size=ps)
    o_k = bars_k["open"].to_numpy(np.float64)
    h_k = bars_k["high"].to_numpy(np.float64)
    l_k = bars_k["low"].to_numpy(np.float64)
    c_k = bars_k["close"].to_numpy(np.float64)
    sp_k = np.maximum(bars_k["spread_pips"].to_numpy(np.float64), sp_floor)
    o_hr_k = get_session_hours(bars_k, int(tf_min)).astype(np.int8)
    c_hr_k = bars_k.index.hour.to_numpy(np.int8)
    c_dow_k = bars_k.index.dayofweek.to_numpy(np.int8)
    bms_k = bars_k["close_time_ms"].to_numpy(np.int64)

    htf_df = pd.DataFrame(
        {
            "atr_rel": m15_ctx["atr_rel"],
            "h4_bull": m15_ctx["h4_bull"].astype(np.float64),
            "h4_bear": m15_ctx["h4_bear"].astype(np.float64),
            "h4_nsb": m15_ctx["h4_not_strong_bear"].astype(np.float64),
            "h4_nsu": m15_ctx["h4_not_strong_bull"].astype(np.float64),
        },
        index=m15_bars.index,
    )
    htf_al = align_htf_to_ltf(bars_k, htf_df)
    half_sp = 0.5 * sp_k * ps
    wick_pad = 0.20 * sp_k * ps
    ctx_k: Dict[str, Any] = {
        "symbol": sym,
        "n": len(bars_k),
        "tf": int(tf_min),
        "ps": ps,
        "bars": bars_k,
        "o": o_k, "h": h_k, "l": l_k, "c": c_k, "sp": sp_k,
        "bo": o_k - half_sp, "bh": h_k - half_sp, "bl": l_k - half_sp - wick_pad, "bc": c_k - half_sp,
        "ao": o_k + half_sp, "ah": h_k + half_sp + wick_pad, "al": l_k + half_sp, "ac": c_k + half_sp,
        "o_hr": o_hr_k, "c_hr": c_hr_k, "c_dow": c_dow_k, "cm": bms_k,
        "atr_rel": htf_al["atr_rel"].fillna(1.0).to_numpy(np.float64),
        "er20": er(c_k, 20),
        "h4_bull": htf_al["h4_bull"].fillna(0.0).to_numpy(np.float64) > 0.5,
        "h4_bear": htf_al["h4_bear"].fillna(0.0).to_numpy(np.float64) > 0.5,
        "h4_not_strong_bear": htf_al["h4_nsb"].fillna(0.0).to_numpy(np.float64) > 0.5,
        "h4_not_strong_bull": htf_al["h4_nsu"].fillna(0.0).to_numpy(np.float64) > 0.5,
    }
    return _ensure_ctx_swing_week_end(ctx_k)


def build_tac_m15_component_arrays(
    m15_ctx: Dict[str, Any],
    comp_spec: Dict[str, Any],
    max_sp: float,
    tf_map: Optional[Dict[int, Tuple[Dict[str, Any], Dict[str, Any]]]] = None,
    roll_flat: int = -1,
) -> Dict[str, Any]:
    """Maps a `120..480m` TA combo component causally onto M15 composite arrays."""
    tf_min = int(comp_spec["tf"])
    params = dict(comp_spec["params"])
    sym = str(m15_ctx.get("symbol", "")).upper()
    meta = _symbol_exec_meta(sym) if sym else {"max_sl_pips": 220.0}
    max_sl_p = float(meta["max_sl_pips"])
    ps = float(m15_ctx["ps"])
    n15 = int(m15_ctx["n"])
    bms15 = m15_ctx["cm"]

    if tf_map is not None and tf_min in tf_map:
        ctx_k, ind_k = tf_map[tf_min]
    else:
        ctx_k = _build_tac_tf_ctx(m15_ctx, tf_min)
        ind_k = precompute_tac_features(ctx_k)
        if tf_map is not None:
            tf_map[tf_min] = (ctx_k, ind_k)

    es_k, el_k, exs_k, _ = compute_tac_raw_entries(ind_k, params, max_sp)
    el_use, ex_use, stale, ratchet, trail_m, be_trig = _exit_flags_from_mode(
        str(params.get("exit_mode", "be_ratchet")), el_k, exs_k, int(ctx_k["n"])
    )
    atr_def = 25.0 if sym == DJI30_SYMBOL else 12.0
    atr_safe_p = np.nan_to_num(ind_k["atr14_pips"], nan=atr_def)
    sl_k = np.clip(atr_safe_p * float(params.get("sl_m", 1.4)), 7.0, max_sl_p)
    tp_k = np.clip(atr_safe_p * float(params.get("tp_m", 3.2)), 10.5, max_sl_p * 3.2)
    atr_px_k = np.nan_to_num(ind_k["atr14"], nan=atr_def * ps)

    es15 = np.zeros(n15, dtype=np.int8)
    el15 = np.zeros(n15, dtype=np.uint8)
    exs15 = np.zeros(n15, dtype=np.uint8)
    sl15 = np.full(n15, atr_def, dtype=np.float64)
    tp15 = np.full(n15, atr_def * 2.2, dtype=np.float64)
    atr15 = np.zeros(n15, dtype=np.float64)

    if tf_min == 15:
        es15, el15, exs15, sl15, tp15, atr15 = es_k, el_use, ex_use, sl_k, tp_k, atr_px_k
    elif n15 > 0 and len(ctx_k["cm"]) > 0:
        bms_k = ctx_k["cm"]
        pos = np.searchsorted(bms15, bms_k, side="left")
        pos_clamped = np.minimum(pos, n15 - 1)
        # Exact M15 bar match OR first M15 bar within 60m after HTF bar close (for daily index breaks)
        diff_ms = bms15[pos_clamped] - bms_k
        valid_m = (pos < n15) & ((diff_ms == 0) | ((diff_ms > 0) & (diff_ms <= 60 * 60_000)))
        idx15 = pos[valid_m]
        if len(idx15) > 1:
            # Ensure monotonic first mapping if two HTF bars ever map to same M15 bar
            keep = np.concatenate(([True], idx15[1:] > idx15[:-1]))
            idx15 = idx15[keep]
            src_idx = np.where(valid_m)[0][keep]
        else:
            src_idx = np.where(valid_m)[0]
        es15[idx15] = es_k[src_idx]
        el15[idx15] = el_use[src_idx]
        exs15[idx15] = ex_use[src_idx]
        sl15[idx15] = sl_k[src_idx]
        tp15[idx15] = tp_k[src_idx]
        atr15[idx15] = atr_px_k[src_idx]

    scale = max(1, tf_min // 15)
    return {
        "es": es15,
        "el": el15,
        "exs": exs15,
        "sl": sl15,
        "tp": tp15,
        "atr": atr15,
        "mh": int(max(5, int(params.get("max_hold", 20))) * scale),
        "stale": int(stale * scale),
        "ratchet": int(ratchet),
        "roll_flat": int(roll_flat),
        "trail": float(trail_m),
        "be_trig": float(be_trig),
        "adv_cut": float(params.get("adv_cut", 0.0)),
        "prog_lock": int(params.get("prog_lock", 0)),
    }


def compute_tac_composite_m15_signals(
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
            build_tac_m15_component_arrays(m15_ctx, sp_c, max_sp, tf_map=tf_map, roll_flat=roll_flat)
            for sp_c in comp_specs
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
            [float(p.get("trail", 0.0)) if float(p.get("trail", 0.0)) > 0.0 else 2.2 for p in precomp_list],
            dtype=np.float64,
        )
    else:
        trail_arr = np.zeros(k_cnt, dtype=np.float64)

    be_trig_arr = np.asarray([p.get("be_trig", 1.25) for p in precomp_list], dtype=np.float64)
    adv_cut_arr = np.asarray([p.get("adv_cut", 0.0) for p in precomp_list], dtype=np.float64)
    prog_lock_arr = np.asarray([p.get("prog_lock", 0) for p in precomp_list], dtype=np.int8)

    sym = str(m15_ctx.get("symbol", "")).upper()
    meta = _symbol_exec_meta(sym) if sym else {"comm_pips": 0.40, "base_slip": 0.20, "spread_floor_pips": 0.1}
    ps = float(m15_ctx["ps"])

    if "bo" in m15_ctx and "ac" in m15_ctx:
        bo15, bh15, bl15, bc15 = m15_ctx["bo"], m15_ctx["bh"], m15_ctx["bl"], m15_ctx["bc"]
        ao15, ah15, al15, ac15 = m15_ctx["ao"], m15_ctx["ah"], m15_ctx["al"], m15_ctx["ac"]
    else:
        sp15 = np.maximum(np.asarray(m15_ctx["sp"], dtype=np.float64), float(meta["spread_floor_pips"]))
        half_sp = 0.5 * sp15 * ps
        wick_pad = 0.20 * sp15 * ps
        o15, h15, l15, c15 = m15_ctx["o"], m15_ctx["h"], m15_ctx["l"], m15_ctx["c"]
        bo15, bh15, bl15, bc15 = o15 - half_sp, h15 - half_sp, l15 - half_sp - wick_pad, c15 - half_sp
        ao15, ah15, al15, ac15 = o15 + half_sp, h15 + half_sp + wick_pad, l15 + half_sp, c15 + half_sp

    fri_close = m15_ctx.get("fri_close", np.zeros(int(m15_ctx["n"]), dtype=np.uint8))
    c_dow15 = m15_ctx["c_dow"] if "c_dow" in m15_ctx else m15_ctx["bars"].index.dayofweek.to_numpy(np.int8)

    return _merge_composite_m15_kernel_v2(
        es_mat, el_mat, exs_mat, sl_mat, tp_mat, atr_mat,
        mh_arr, stale_arr, ratch_arr, roll_arr,
        trail_arr, be_trig_arr, adv_cut_arr, prog_lock_arr,
        fri_close, m15_ctx["week_end"], m15_ctx["c_hr"], c_dow15,
        bo15, bh15, bl15, bc15, ao15, ah15, al15, ac15,
        ps, float(meta["comm_pips"]), float(meta["base_slip"]),
        int(loss_cd),
        float(adv_cut),
        0,
        0,
    )


# ==============================================================================
# 4. Live Tick-to-Context Builder, Standalone Renderer & Gate-0 Audit
# ==============================================================================
def build_tac_live_context(
    ticks: np.ndarray,
    tf_min: int,
    symbol: str,
    pip_size: Optional[float] = None,
) -> Optional[Dict[str, Any]]:
    """
    Strictly-causal live tick-to-context builder supporting BOTH the 5 FX crosses
    and `DJI30` across `M15` (for composites) and `120, 180, 240, 360, 480`.
    """
    sym = validate_target_symbol(symbol)
    meta = _symbol_exec_meta(sym)
    ps = float(pip_size if pip_size is not None else meta["pip_size"])
    sp_floor = float(meta["spread_floor_pips"])

    base_bars = build_causal_time_bars(ticks, timeframe_min=15, pip_size=ps)
    if base_bars.empty:
        return None
    base_bars["spread_pips"] = np.maximum(base_bars["spread_pips"].to_numpy(np.float64), sp_floor)

    bars = base_bars if int(tf_min) == 15 else resample_causal_bars(base_bars, timeframe_min=int(tf_min), pip_size=ps)
    if bars.empty or len(bars) < 25:
        return None

    h1 = bars if int(tf_min) == 60 else resample_causal_bars(base_bars, timeframe_min=60, pip_size=ps)
    if h1.empty:
        return None
    h1_h, h1_l, h1_c = h1["high"].to_numpy(np.float64), h1["low"].to_numpy(np.float64), h1["close"].to_numpy(np.float64)
    h1_df = pd.DataFrame(
        {"atr_rel": atr(h1_h, h1_l, h1_c, 14) / np.maximum(atr(h1_h, h1_l, h1_c, 50), 1e-9)},
        index=h1.index,
    )
    atr_rel = (h1_df if int(tf_min) == 60 else align_htf_to_ltf(bars, h1_df))["atr_rel"].fillna(1.0).to_numpy(np.float64)

    h4 = bars if int(tf_min) == 240 else resample_causal_bars(base_bars, timeframe_min=240, pip_size=ps)
    if h4.empty:
        return None
    h4_h, h4_l, h4_c = h4["high"].to_numpy(np.float64), h4["low"].to_numpy(np.float64), h4["close"].to_numpy(np.float64)
    h4_df = pd.DataFrame(
        {
            "h4_e20": ema(h4_c, 20),
            "h4_e50": ema(h4_c, 50),
            "h4_e90": ema(h4_c, 90),
            "h4_adx14": adx(h4_h, h4_l, h4_c, 14),
            "h4_atr": np.maximum(atr(h4_h, h4_l, h4_c, 14) / ps, 3.0),
        },
        index=h4.index,
    )
    h4_al = h4_df if int(tf_min) == 240 else align_htf_to_ltf(bars, h4_df)

    o = bars["open"].to_numpy(np.float64)
    h = bars["high"].to_numpy(np.float64)
    l = bars["low"].to_numpy(np.float64)
    c = bars["close"].to_numpy(np.float64)
    sp = np.maximum(bars["spread_pips"].to_numpy(np.float64), sp_floor)
    half_sp = 0.5 * sp * ps
    wick_pad = 0.20 * sp * ps
    bo, bh, bl, bc = o - half_sp, h - half_sp, l - half_sp - wick_pad, c - half_sp
    ao, ah, al, ac = o + half_sp, h + half_sp + wick_pad, l + half_sp, c + half_sp

    o_hr = get_session_hours(bars, int(tf_min)).astype(np.int8)
    c_hr = bars.index.hour.to_numpy(np.int8)
    c_dow = bars.index.dayofweek.to_numpy(np.int8)
    bms = bars["close_time_ms"].to_numpy(np.int64)

    h4_e20 = h4_al["h4_e20"].to_numpy(np.float64)
    h4_e50 = h4_al["h4_e50"].to_numpy(np.float64)
    h4_e90 = h4_al["h4_e90"].to_numpy(np.float64)
    h4_adx14 = h4_al["h4_adx14"].to_numpy(np.float64)
    h4_atr = h4_al["h4_atr"].to_numpy(np.float64)
    h4_slope = (h4_e20 - h4_e50) / np.maximum(h4_atr * ps, 1e-9)
    d1_slope = (h4_e20 - h4_e90) / np.maximum(h4_atr * ps, 1e-9)

    ctx: Dict[str, Any] = {
        "symbol": sym,
        "n": len(bars),
        "tf": int(tf_min),
        "ps": ps,
        "bars": bars,
        "o": o, "h": h, "l": l, "c": c, "sp": sp, "cm": bms,
        "bo": bo, "bh": bh, "bl": bl, "bc": bc,
        "ao": ao, "ah": ah, "al": al, "ac": ac,
        "o_hr": o_hr, "c_hr": c_hr, "c_dow": c_dow,
        "atr_rel": atr_rel,
        "er20": er(c, 20),
        "h4_adx14": h4_adx14,
        "h4_bull": np.isfinite(h4_e50) & (h4_e20 > h4_e50),
        "h4_bear": np.isfinite(h4_e50) & (h4_e20 < h4_e50),
        "h4_not_strong_bear": np.isfinite(h4_slope) & (h4_slope >= -0.7),
        "h4_not_strong_bull": np.isfinite(h4_slope) & (h4_slope <= 0.7),
        "d1_bull": np.isfinite(h4_e90) & (h4_e20 > h4_e90),
        "d1_bear": np.isfinite(h4_e90) & (h4_e20 < h4_e90),
        "d1_not_runaway_bear": np.isfinite(d1_slope) & (d1_slope >= -1.1),
        "d1_not_runaway_bull": np.isfinite(d1_slope) & (d1_slope <= 1.1),
    }
    return _ensure_ctx_swing_week_end(ctx)


def _map_bar_signals_to_ticks(
    ticks: np.ndarray,
    bms: np.ndarray,
    bar_sigs: np.ndarray,
    bar_sl: np.ndarray,
    bar_tp: np.ndarray,
    ps: float,
    max_spread: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_ticks = len(ticks)
    sigs = np.zeros(n_ticks, dtype=np.int8)
    sl_arr = np.zeros(n_ticks, dtype=np.float64)
    tp_arr = np.zeros(n_ticks, dtype=np.float64)
    tick_ts = ticks["timestamp"]
    t_bid = ticks["bid"]
    t_ask = ticks["ask"]
    for bi in np.where(bar_sigs != 0)[0]:
        ti = int(np.searchsorted(tick_ts, bms[bi], side="left"))
        if 0 <= ti < n_ticks:
            bs = bar_sigs[bi]
            if bs == 2 or ((t_ask[ti] - t_bid[ti]) / ps <= max_spread):
                sigs[ti] = bs
                sl_arr[ti] = bar_sl[bi]
                tp_arr[ti] = bar_tp[bi]
    return sigs, sl_arr, tp_arr


def render_tac_strategy(cand: Dict[str, Any]) -> str:
    """
    Renders a standalone `.py` strategy file for either standalone (`AND2`/`VOTE3`/`ATOMIC`)
    or `M15` composite (`TAC_COMP`) candidates. Automatically injects
    `register_macro_miner_specs()` at module import whenever `symbol == "DJI30"`.
    """
    sym = validate_target_symbol(str(cand["symbol"]))
    meta = _symbol_exec_meta(sym)
    cid = str(cand["candidate_id"])
    max_sp = float(cand.get("max_spread", meta["max_spread"]))
    t_risk = float(cand.get("target_risk_usd", meta["default_risk_usd"]))
    min_lot = float(cand.get("min_lot", meta["min_lot"]))
    max_lot = float(cand.get("max_lot", meta["max_lot"]))
    is_comp = "components" in cand

    macro_import_block = (
        "from ta_edge_sop.four_frontiers.dukascopy_macro_miner import register_macro_miner_specs\n"
        "register_macro_miner_specs()\n"
        if sym == DJI30_SYMBOL
        else ""
    )
    macro_init_call = "        register_macro_miner_specs()\n" if sym == DJI30_SYMBOL else ""

    if is_comp:
        specs = [
            {
                "family": str(c.get("family", "")),
                "tf": int(c["tf"]),
                "params": dict(c["params"]),
            }
            for c in cand["components"]
        ]
        enable_trail = bool(cand.get("enable_trail", False))
        loss_cd = int(cand.get("loss_cd", 0))
        adv_cut = float(cand.get("adv_cut", 0.0))
        roll_flat = int(cand.get("roll_flat", -1))
        tf_val = 15
        payload_def = (
            f"COMPONENTS: List[Dict[str, Any]] = {specs!r}\n"
            f"ENABLE_TRAIL = {enable_trail!r}\n"
            f"LOSS_CD = {loss_cd!r}\n"
            f"ADV_CUT = {adv_cut!r}\n"
            f"ROLL_FLAT = {roll_flat!r}"
        )
        sig_call = (
            "bar_sigs, bar_sl, bar_tp = compute_tac_composite_m15_signals(\n"
            "            ctx, COMPONENTS, self.max_spread,\n"
            "            enable_trail=ENABLE_TRAIL, loss_cd=LOSS_CD, adv_cut=ADV_CUT, roll_flat=ROLL_FLAT,\n"
            "        )"
        )
    else:
        tf_val = int(cand["tf"])
        params = dict(cand["params"])
        payload_def = f"PARAMS: Dict[str, Any] = {params!r}"
        sig_call = (
            "ind = precompute_tac_features(ctx)\n"
            "        bar_sigs, bar_sl, bar_tp, _ = compute_tac_signals(ind, PARAMS, self.max_spread)"
        )

    code_str = f'''#!/usr/bin/env python3
"""Standalone Causal TA & Confluence Strategy: {cid} ({sym})"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from tick_engine.core.config import PIP_SIZES, PIP_VALUES_USD
{macro_import_block}from ta_edge_sop.four_frontiers.ta_and_confluence_miner import (
    _map_bar_signals_to_ticks,
    build_tac_live_context,
    compute_tac_composite_m15_signals,
    compute_tac_signals,
    precompute_tac_features,
)

{payload_def}


class TaAndConfluenceStrategy:
    name = {cid!r}
    tf_min = {tf_val}
    max_spread = {max_sp}
    sizing_mode = "atr_norm"
    target_risk_usd = {t_risk}
    min_lot = {min_lot}
    max_lot = {max_lot}

    def __init__(self, symbol: str = "{sym}", asset: Optional[str] = None, pip_size: Optional[float] = None, **kwargs):
{macro_init_call}        self.symbol = (asset or symbol or "{sym}").upper()
        self.pip_size = float(pip_size if pip_size is not None else PIP_SIZES.get(self.symbol, {meta["pip_size"]}))

    def compute_lots(self, sl_pips: float) -> float:
        pv = float(PIP_VALUES_USD.get(self.symbol, {meta["pip_val_usd"]}))
        return float(np.round(np.clip(self.target_risk_usd / (max(float(sl_pips), 5.0) * pv), self.min_lot, self.max_lot), 2))

    def generate_signals(self, ticks: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        n_ticks = len(ticks)
        if n_ticks == 0:
            return np.zeros(0, dtype=np.int8), np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
        ctx = build_tac_live_context(ticks, tf_min=self.tf_min, symbol=self.symbol, pip_size=self.pip_size)
        if ctx is None:
            return np.zeros(n_ticks, dtype=np.int8), np.zeros(n_ticks, dtype=np.float64), np.zeros(n_ticks, dtype=np.float64)
        {sig_call}
        return _map_bar_signals_to_ticks(ticks, ctx["cm"], bar_sigs, bar_sl, bar_tp, self.pip_size, self.max_spread)


Strategy = TaAndConfluenceStrategy
'''
    for bad in FORBIDDEN_SYMBOLS:
        if bad in code_str.upper():
            raise AssertionError(f"Forbidden symbol {bad!r} leaked into rendered strategy!")
    return code_str


def verify_tac_strategy(
    code_str: str,
    symbol: str,
    extra_ticks: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """
    Gate-0 verification:
      1. Forbidden-symbol scan + `ast.parse`
      2. `smoke_test_rendered_strategy(code_str, symbol=sym)` (`0` violations required)
      3. Optional `extra_ticks` multi-regime prefix-truncation & `compute_lots` check
    """
    sym = validate_target_symbol(symbol)
    for bad in FORBIDDEN_SYMBOLS:
        if bad in code_str.upper():
            raise AssertionError(f"Forbidden symbol {bad!r} present in rendered strategy!")
    if sym == DJI30_SYMBOL and "register_macro_miner_specs()" not in code_str:
        raise AssertionError("DJI30 rendered strategy missing register_macro_miner_specs() call!")

    ast.parse(code_str)
    smoke = smoke_test_rendered_strategy(code_str, symbol=sym)
    if not smoke.get("ok") or int(smoke.get("violations", 1)) != 0:
        return smoke

    meta = _symbol_exec_meta(sym)
    ps = float(meta["pip_size"])
    ns: Dict[str, Any] = {"__name__": f"tac_g0_{sym}", "__file__": str(ROOT_DIR / "v5.2" / f"tac_g0_{sym}.py")}
    exec(compile(code_str, f"<tac_g0_{sym}>", "exec"), ns)
    inst = ns["Strategy"](symbol=sym, asset=sym, pip_size=ps)
    lot_val = float(inst.compute_lots(50.0))
    if not (float(meta["min_lot"]) <= lot_val <= float(meta["max_lot"])):
        return {
            "ok": False,
            "emitted_signals": int(smoke["emitted_signals"]),
            "tested_signals": int(smoke["tested_signals"]),
            "violations": int(smoke["violations"]) + 1,
            "error": f"Invalid compute_lots(50.0)={lot_val}",
        }

    violations = int(smoke["violations"])
    tested = int(smoke["tested_signals"])
    emitted = int(smoke["emitted_signals"])

    if extra_ticks is not None and len(extra_ticks) > 0:
        sigs, sl_a, tp_a = inst.generate_signals(extra_ticks)
        nz = np.where((sigs == 1) | (sigs == -1))[0]
        emitted = max(emitted, int(len(nz)))
        for idx in nz[:3]:
            cut = int(idx) + 1
            tested += 1
            inst_p = ns["Strategy"](symbol=sym, asset=sym, pip_size=ps)
            tr_sigs, tr_sl, tr_tp = inst_p.generate_signals(extra_ticks[:cut].copy())
            if int(np.count_nonzero(sigs[:cut] != tr_sigs)) > 0:
                violations += 1
            if abs(float(tr_sl[idx]) - float(sl_a[idx])) > 1e-6:
                violations += 1
            if abs(float(tr_tp[idx]) - float(tp_a[idx])) > 1e-6:
                violations += 1

    return {
        "ok": violations == 0,
        "emitted_signals": emitted,
        "tested_signals": tested,
        "violations": violations,
    }


# ==============================================================================
# 5. Discovery Loading (FX + DJI30), Existing Overlap & Holdout Evaluator
# ==============================================================================
def _resolve_dji30_vault_root(input_root: Path) -> Path:
    cands: List[Path] = []
    env_dir = os.environ.get("TRD_10YR_VAULT_DIR", "").strip()
    if env_dir:
        cands.append(Path(env_dir))
    for r in (Path(input_root), Path("/tmp/ticks_10yr"), Path("/kaggle/input")):
        if r not in cands:
            cands.append(r)
    for r in cands:
        if not r.exists():
            continue
        res = _resolve_dji30_manifest_root(r)
        if (res / "split_10yr_100_100.json").is_file() or (res / "audit_DJI30.json").is_file() or len(list(res.glob("era_*"))) >= 2:
            return res
    return _resolve_dji30_manifest_root(Path(input_root))


def _load_symbol_discovery_segments(
    sym: str,
    input_root: Path,
    out_dir: Path,
    needed_tfs: Sequence[int],
    fx_m15_paths: Dict[str, Path],
    workers: int = 2,
) -> Tuple[Dict[int, List[Dict[str, Any]]], Optional[Dict[str, Any]]]:
    """
    Loads isolated 4-segment Discovery contexts (`Seg 0..3`) for `needed_tfs` + `15`.
    Returns `(tf_segments, dji30_split_info)`.
    """
    all_tfs = sorted(set(int(t) for t in needed_tfs) | {15})
    if sym == DJI30_SYMBOL:
        register_macro_miner_specs()
        spec = get_macro_asset_spec(DJI30_SYMBOL)
        ps = float(spec["pip_size"])
        split_root = _resolve_dji30_vault_root(input_root)
        split_info = load_dual_era_split(DJI30_SYMBOL, split_root)
        cache_pq = out_dir / "_cache" / f"{DJI30_SYMBOL}_disc_macro28_m15.parquet"
        try:
            disc_pq = build_discovery_m15_cache(split_info, ps, mode="macro28", cache_pq=cache_pq, workers=workers)
        except Exception as exc:
            warnings.warn(f"[DJI30 DISC M15 FALLBACK] {exc}; using corrupt-parquet-safe reader.", RuntimeWarning)
            disc_pq = _build_disc_m15_cache_safe(split_info, ps, cache_pq)
        disc_df = pd.read_parquet(disc_pq)
        hold_wk_nums = {
            int(era["era_id"]) * 1000 + int(w)
            for era in split_info["eras"]
            for w in era["holdout_weeks"]
        }
        if "week_num" in disc_df.columns and hold_wk_nums:
            if bool(disc_df["week_num"].astype(np.int64).isin(hold_wk_nums).any()):
                raise AssertionError("Holdout week leakage detected in DJI30 Discovery M15 dataframe!")

        tf_segments: Dict[int, List[Dict[str, Any]]] = {}
        for tf_min in all_tfs:
            segs: List[Dict[str, Any]] = []
            for seg_id in (0, 1, 2, 3):
                era_id = 0 if seg_id < 2 else 1
                sub = disc_df[disc_df["seg_id"] == seg_id]
                if sub.empty:
                    continue
                seg_yrs = max(float(len(split_info["seg_files"][seg_id])) / 52.0, 0.05)
                ctx = _build_multiasset_segment_context(
                    sub, DJI30_SYMBOL, int(tf_min), int(seg_id), int(era_id), seg_yrs, base_tf=15
                )
                segs.append(_ensure_ctx_swing_week_end(ctx))
            if len(segs) != 4:
                raise RuntimeError(f"Expected 4 Discovery segments for DJI30 M{tf_min}, got {len(segs)}")
            tf_segments[tf_min] = segs
        del disc_df
        gc.collect()
        return tf_segments, split_info

    if sym not in fx_m15_paths:
        raise FileNotFoundError(f"Discovery M15 parquet not found for {sym}")
    tf_segments = load_symbol_discovery_tf_segments(sym, fx_m15_paths[sym], all_tfs)
    for tf_min, segs in tf_segments.items():
        for ctx in segs:
            _ensure_ctx_swing_week_end(ctx)
    return tf_segments, None


def _m15_seg_to_ohlc_ticks(ctx: Dict[str, Any], ps: float) -> np.ndarray:
    """Converts an isolated Discovery M15 segment into a 4-tick/bar OHLC tick stream."""
    n = int(ctx["n"])
    if n == 0:
        return np.empty(0, dtype=TICK_DTYPE)
    cm = np.asarray(ctx["cm"], dtype=np.int64)
    o = np.asarray(ctx["o"], dtype=np.float64)
    h = np.asarray(ctx["h"], dtype=np.float64)
    l = np.asarray(ctx["l"], dtype=np.float64)
    c = np.asarray(ctx["c"], dtype=np.float64)
    half_sp = 0.5 * np.asarray(ctx["sp"], dtype=np.float64) * float(ps)

    ts = np.empty(n * 4, dtype=np.int64)
    mid = np.empty(n * 4, dtype=np.float64)
    hs = np.repeat(half_sp, 4)

    ts[0::4] = cm - 14 * 60_000
    ts[1::4] = cm - 10 * 60_000
    ts[2::4] = cm - 5 * 60_000
    ts[3::4] = cm - 1000
    mid[0::4] = o
    mid[1::4] = h
    mid[2::4] = l
    mid[3::4] = c

    t_arr = np.zeros(n * 4, dtype=TICK_DTYPE)
    t_arr["timestamp"] = ts
    t_arr["bid"] = mid - hs
    t_arr["ask"] = mid + hs
    return t_arr


def _load_existing_disc_ts(
    sym: str,
    strat_dir: Optional[Path],
    input_root: Path,
    m15_segs: List[Dict[str, Any]],
) -> List[Tuple[str, List[int]]]:
    """
    Loads Discovery trade timestamps (`Seg 0..3`) for existing `--strat-dir/<SYM>/*.py`
    strategies (with `register_macro_miner_specs()` called first so `DJI30` files load
    cleanly) and `existing_verified_discovery_ts.json` seeds for `< 25%` overlap checks.
    """
    register_macro_miner_specs()
    out: List[Tuple[str, List[int]]] = []
    seen_names: set[str] = set()
    meta = _symbol_exec_meta(sym)
    ps = float(meta["pip_size"])

    if strat_dir is not None and m15_segs:
        base = Path(strat_dir)
        sym_dir = base / sym if (base / sym).is_dir() else (base if base.name.upper() == sym else None)
        if sym_dir is not None and sym_dir.is_dir():
            py_files = sorted(sym_dir.glob("*.py"))
            if py_files:
                seg_ticks = [_m15_seg_to_ohlc_ticks(ctx, ps) for ctx in m15_segs]
                for py_path in py_files:
                    try:
                        ns: Dict[str, Any] = {"__name__": f"tac_ex_{py_path.stem}", "__file__": str(py_path)}
                        exec(compile(py_path.read_text(encoding="utf-8"), str(py_path), "exec"), ns)
                        scls = ns.get("Strategy")
                        if scls is None:
                            continue
                        inst = scls(symbol=sym, asset=sym, pip_size=ps)
                        ts_list: List[int] = []
                        for t_arr in seg_ticks:
                            if len(t_arr) == 0:
                                continue
                            sigs, _, _ = inst.generate_signals(t_arr)
                            en_m = (sigs == 1) | (sigs == -1)
                            if np.any(en_m):
                                ts_list.extend(int(x) for x in t_arr["timestamp"][en_m])
                        if ts_list:
                            out.append((py_path.stem, ts_list))
                            seen_names.add(py_path.stem)
                    except Exception as exc:
                        print(f"  [EXISTING OVERLAP SKIP] {py_path.name}: {exc}", flush=True)

    # Also check pre-computed seed cache (`existing_verified_discovery_ts.json`), avoiding duplicate names
    seeds_map = _load_existing_seeds_safe(sym, None, input_root, m15_segs)
    for entry in seeds_map.get(sym, []):
        if not isinstance(entry, dict):
            continue
        sid = str(entry.get("strategy_id") or entry.get("candidate_id") or "seed")
        if sid in seen_names:
            continue
        ts_e = entry.get("entry_ts") or entry.get("disc_ts") or []
        if ts_e:
            out.append((sid, [int(x) for x in ts_e]))
            seen_names.add(sid)

    return out


def _find_any_week_parquet(era_dir: Path, week: int) -> Optional[Path]:
    p = _find_week_file(era_dir, int(week))
    if p is not None:
        return p
    return _resolve_week_parquet(era_dir, int(week))


def _load_holdout_chunk_8w_safe(
    era_dir: Path,
    chunk_weeks: List[int],
    warmup_weeks: int = WARMUP_PREV_WEEKS,
) -> Tuple[np.ndarray, int]:
    """
    Corrupt-parquet-safe Holdout tick loader with `WARMUP_PREV_WEEKS = 8` prior-week
    warmup (critical for `H6` and `H8` indicator/rolling-median warmup).
    """
    if not chunk_weeks:
        return np.empty(0, dtype=TICK_DTYPE), 0
    first_w = int(chunk_weeks[0])
    parts: List[np.ndarray] = []
    warmup_cnt = 0
    for w in range(max(1, first_w - int(warmup_weeks)), first_w):
        wp = _find_any_week_parquet(era_dir, w)
        if wp is not None:
            arr = _safe_load_ticks(wp)
            if len(arr) > 0:
                parts.append(arr)
                warmup_cnt += len(arr)
    target_cnt = 0
    for w in chunk_weeks:
        tp = _find_any_week_parquet(era_dir, int(w))
        if tp is not None:
            arr = _safe_load_ticks(tp)
            if len(arr) > 0:
                parts.append(arr)
                target_cnt += len(arr)
    if target_cnt == 0 or not parts:
        return np.empty(0, dtype=TICK_DTYPE), 0
    return (parts[0] if len(parts) == 1 else np.concatenate(parts)), warmup_cnt


def evaluate_tac_holdout(
    sym: str,
    finalists: List[Dict[str, Any]],
    *,
    fx_sym_dir: Optional[Path] = None,
    dji30_split_info: Optional[Dict[str, Any]] = None,
) -> None:
    """
    Strictly sequential (`workers=1`) Blind Dual-Era Raw-Tick Holdout evaluator:
      - `WARMUP_PREV_WEEKS = 8`
      - `1.0x` baseline spread (`base_slip`: `0.20p` FX, `1.0p` `DJI30`)
      - `1.35x` widened spread (`_widen_spread(ticks, 1.35)`, `inst.max_spread = orig * 1.35`,
        `stress_slip`: `0.35p` FX, `2.0p` `DJI30`)
      - `run_matching_loop(..., enforce_subsequent_tick=True)`
      - Corrupt-parquet skip guard via `_safe_load_ticks`
      - Graded via `grade_dual_era_viability(..., stage="HOLDOUT")`
    """
    if not finalists:
        return
    sym_u = validate_target_symbol(sym)
    meta = _symbol_exec_meta(sym_u)
    ps = float(meta["pip_size"])
    pip_val = float(meta["pip_val_usd"])
    comm_p = float(meta["comm_pips"])
    base_slip = float(meta["base_slip"])
    stress_slip = float(meta["stress_slip"])
    chunk_size = DJI30_HOLDOUT_CHUNK_WEEKS if sym_u == DJI30_SYMBOL else FX_HOLDOUT_CHUNK_WEEKS

    era_specs: List[Tuple[str, Path, List[int]]] = []
    if sym_u == DJI30_SYMBOL:
        if dji30_split_info is None:
            raise ValueError("dji30_split_info is required for DJI30 Holdout.")
        for era_key, era_info in (("holdout_era_a", dji30_split_info["eras"][0]), ("holdout_era_b", dji30_split_info["eras"][1])):
            era_specs.append((era_key, Path(era_info["era_dir"]), sorted(int(w) for w in era_info["holdout_weeks"])))
    else:
        if fx_sym_dir is None:
            raise ValueError(f"fx_sym_dir is required for FX Holdout ({sym_u}).")
        sp_file = fx_sym_dir / "split_10yr_100_100.json"
        if sp_file.is_file():
            raw_sp = json.loads(sp_file.read_text(encoding="utf-8"))
            era_items = [(k, v) for k, v in raw_sp.items() if str(k).startswith("era_") and isinstance(v, dict)]
            if not era_items and isinstance(raw_sp.get("eras"), dict):
                era_items = [(k, v) for k, v in raw_sp["eras"].items() if isinstance(v, dict)]
            era_items.sort(key=lambda kv: (str((kv[1].get("date_range") or [""])[0]), kv[0]))
            era_specs.append(("holdout_15_19", fx_sym_dir / era_items[0][0], sorted(int(w) for w in era_items[0][1]["holdout_weeks"])))
            era_specs.append(("holdout_21_26", fx_sym_dir / era_items[1][0], sorted(int(w) for w in era_items[1][1]["holdout_weeks"])))
        else:
            era_specs.append(("holdout_15_19", fx_sym_dir / "era_2015_2019", list(range(81, 181))))
            era_specs.append(("holdout_21_26", fx_sym_dir / "era_2021_2026", list(range(101, 201))))

    compiled: List[Tuple[Dict[str, Any], Any]] = []
    for f in finalists:
        cid = str(f["candidate_id"])
        ns: Dict[str, Any] = {"__name__": f"tac_ho_{cid}", "__file__": str(ROOT_DIR / "v5.2" / f"{cid}.py")}
        exec(compile(f["code_str"], f"<{cid}>", "exec"), ns)
        compiled.append((f, ns["Strategy"](symbol=sym_u, asset=sym_u, pip_size=ps)))

    for era_key, era_dir, weeks in era_specs:
        chunks = [weeks[i : i + chunk_size] for i in range(0, len(weeks), chunk_size)]
        agg: Dict[str, Dict[str, Any]] = {
            str(f["candidate_id"]): {
                "p_base": [], "ts_base": [], "ex_base": [], "sl_base": [],
                "p_st": [], "ex_st": [], "sl_st": [],
                "t_risk": float(f.get("target_risk_usd", meta["default_risk_usd"])),
                "min_lot": float(f.get("min_lot", meta["min_lot"])),
                "max_lot": float(f.get("max_lot", meta["max_lot"])),
            }
            for f in finalists
        }

        for ch in chunks:
            if sym_u != DJI30_SYMBOL and _find_week_file(era_dir, ch[0]) is not None:
                ticks, w_cnt = _load_chunk_ticks(era_dir, ch, warmup_weeks=WARMUP_PREV_WEEKS)
            else:
                ticks, w_cnt = _load_holdout_chunk_8w_safe(era_dir, ch, warmup_weeks=WARMUP_PREV_WEEKS)
            if len(ticks) <= 500 or len(ticks) <= w_cnt:
                continue
            min_entry_ts = int(ticks["timestamp"][w_cnt]) if 0 < w_cnt < len(ticks) else 0

            for f, inst in compiled:
                cid = str(f["candidate_id"])
                sigs, sl_a, tp_a = inst.generate_signals(ticks)
                if np.any(sigs != 0):
                    tr = run_matching_loop(
                        ticks=ticks,
                        signals=sigs,
                        pip_size=ps,
                        sl_pips=sl_a,
                        tp_pips=tp_a,
                        use_slippage=True,
                        close_at_end=True,
                        commission_pips=comm_p,
                        entry_slippage_pips=base_slip,
                        min_entry_timestamp=min_entry_ts,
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
                orig_ms = float(getattr(inst, "max_spread", meta["max_spread"]))
                inst.max_spread = orig_ms * 1.35
                try:
                    sigs_st, sl_st, tp_st = inst.generate_signals(ticks_st)
                finally:
                    inst.max_spread = orig_ms
                if np.any(sigs_st != 0):
                    tr_st = run_matching_loop(
                        ticks=ticks_st,
                        signals=sigs_st,
                        pip_size=ps,
                        sl_pips=sl_st,
                        tp_pips=tp_st,
                        use_slippage=True,
                        close_at_end=True,
                        commission_pips=comm_p,
                        entry_slippage_pips=stress_slip,
                        min_entry_timestamp=min_entry_ts,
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

        era_yrs = max(float(len(weeks)) / 52.0, 0.25)
        for f in finalists:
            cid = str(f["candidate_id"])
            rec = agg[cid]
            p_arr = np.asarray(rec["p_base"], dtype=np.float64)
            st_arr = np.asarray(rec["p_st"], dtype=np.float64)
            sl_arr = np.asarray(rec["sl_base"], dtype=np.float64)
            sl_st_arr = np.asarray(rec["sl_st"], dtype=np.float64)
            f[era_key] = compute_account_metrics(
                p_arr, sym_u, years=era_yrs, entry_sl_pips=sl_arr,
                target_risk_usd=rec["t_risk"], min_lot=rec["min_lot"], max_lot=rec["max_lot"],
            )
            f[f"{era_key}_stress"] = compute_account_metrics(
                st_arr, sym_u, years=era_yrs, entry_sl_pips=sl_st_arr,
                target_risk_usd=rec["t_risk"], min_lot=rec["min_lot"], max_lot=rec["max_lot"],
            )
            lots_b = (
                np.round(np.clip(rec["t_risk"] / (np.maximum(sl_arr, 5.0) * pip_val), rec["min_lot"], rec["max_lot"]), 2)
                if len(p_arr) > 0 else np.empty(0, dtype=np.float64)
            )
            lots_s = (
                np.round(np.clip(rec["t_risk"] / (np.maximum(sl_st_arr, 5.0) * pip_val), rec["min_lot"], rec["max_lot"]), 2)
                if len(st_arr) > 0 else np.empty(0, dtype=np.float64)
            )
            ret_pct = (p_arr * lots_b * pip_val) / 100.0 if len(p_arr) > 0 else np.empty(0, dtype=np.float64)
            st_ret_pct = (st_arr * lots_s * pip_val) / 100.0 if len(st_arr) > 0 else np.empty(0, dtype=np.float64)
            f[f"{era_key}_ts"] = sorted(int(x) for x in rec["ts_base"])
            f[f"{era_key}_tr"] = [[int(tx), round(float(r), 4)] for tx, r in sorted(zip(rec["ex_base"], ret_pct.tolist()))]
            f[f"{era_key}_stress_tr"] = [[int(tx), round(float(r), 4)] for tx, r in sorted(zip(rec["ex_st"], st_ret_pct.tolist()))]

    era_a_key, era_b_key = ("holdout_era_a", "holdout_era_b") if sym_u == DJI30_SYMBOL else ("holdout_15_19", "holdout_21_26")
    for f in finalists:
        tier, viab = grade_dual_era_viability(
            f[era_a_key],
            f[era_b_key],
            f[f"{era_a_key}_stress"],
            f[f"{era_b_key}_stress"],
            stage="HOLDOUT",
        )
        f["holdout_tier"] = tier
        f["holdout_viability"] = viab


# ==============================================================================
# 6. Discovery Screening, Hope Refinement, Composite Search & Pipeline
# ==============================================================================
def _count_pos_halves(ev: Dict[str, Any]) -> int:
    return sum(
        1
        for sk in ("sub1", "sub2", "sub3", "sub4")
        if float(ev.get(sk, {}).get("net", 0.0)) > 0.0 and float(ev.get(sk, {}).get("pf", 0.0)) >= 1.00
    )


def _worst_era_rank_score(ev: Dict[str, Any]) -> float:
    sa = ev["seg_a"]
    sb = ev["seg_b"]
    st_a = ev.get("stress_15_19", ev.get("stress_era_a", {}))
    st_b = ev.get("stress_21_26", ev.get("stress_era_b", {}))
    worst_ann = min(float(sa["ann_return_pct"]), float(sb["ann_return_pct"]))
    worst_cal = min(float(sa["calmar"]), float(sb["calmar"]))
    worst_pf = min(float(sa["pf"]), float(sb["pf"]))
    comb_ann = float(ev["viability"].get("comb_ann_return_pct", 0.0))
    stress_bonus = 2.0 if (float(st_a.get("net", 0.0)) > 0.0 and float(st_b.get("net", 0.0)) > 0.0) else 0.0
    pos_h = _count_pos_halves(ev)
    return round(
        worst_ann * max(min(worst_cal, 3.0), 0.1)
        + 0.35 * comb_ann
        + 2.5 * min(max(worst_pf - 1.0, -0.5), 1.0)
        + 0.75 * pos_h
        + stress_bonus,
        4,
    )


def _worst_era_product(seg_a: Dict[str, Any], seg_b: Dict[str, Any]) -> float:
    min_cal = min(float(seg_a.get("calmar", 0.0)), float(seg_b.get("calmar", 0.0)))
    min_ann = min(float(seg_a.get("ann_return_pct", 0.0)), float(seg_b.get("ann_return_pct", 0.0)))
    if min_cal <= 0.0 or min_ann <= 0.0:
        return round(min(min_ann, 0.0), 4)
    return round(min_cal * min_ann, 4)


def _eval_disc_candidate(
    sym: str,
    segs: List[Dict[str, Any]],
    seg_sigs: List[Tuple[np.ndarray, np.ndarray, np.ndarray]],
    *,
    max_sp: float,
    roll_flat: int,
    target_risk_usd: float,
    min_lot: float,
    max_lot: float,
) -> Dict[str, Any]:
    if sym == DJI30_SYMBOL:
        return evaluate_multiasset_candidate(
            segs, seg_sigs, max_spread=max_sp, rollover_flat=roll_flat,
            target_risk_usd=target_risk_usd, min_lot=min_lot, max_lot=max_lot,
        )
    return evaluate_ta_candidate(
        segs, seg_sigs, max_spread=max_sp, rollover_flat=roll_flat,
        target_risk_usd=target_risk_usd, min_lot=min_lot, max_lot=max_lot,
    )


def _make_record(
    cid: str,
    sym: str,
    family: str,
    tf_min: int,
    params: Dict[str, Any],
    meta: Dict[str, Any],
    t_risk: float,
    ev: Dict[str, Any],
) -> Dict[str, Any]:
    return {
        "candidate_id": cid,
        "symbol": sym,
        "family": family,
        "tf": int(tf_min),
        "params": dict(params),
        "max_spread": float(meta["max_spread"]),
        "sizing_mode": "atr_norm",
        "target_risk_usd": float(t_risk),
        "min_lot": float(meta["min_lot"]),
        "max_lot": float(meta["max_lot"]),
        "pos_halves": _count_pos_halves(ev),
        "worst_era_score": _worst_era_rank_score(ev),
        "worst_era_prod": _worst_era_product(ev["seg_a"], ev["seg_b"]),
        "disc_tier": ev["tier"],
        "disc_score": ev["score"],
        "diag_score": ev["diag_score"],
        "disc_viability": ev["viability"],
        "disc_era_a": ev["seg_a"],
        "disc_era_b": ev["seg_b"],
        "disc_combined": ev["combined"],
    }


def _is_near_miss_pool(ev: Dict[str, Any], min_trades: int = 24) -> bool:
    if ev.get("tier", "REJECTED") != "REJECTED":
        return True
    if _count_pos_halves(ev) < 3:
        return False
    sa, sb, comb = ev["seg_a"], ev["seg_b"], ev["combined"]
    if float(sa["net"]) <= 0.0 or float(sb["net"]) <= 0.0:
        return False
    if int(comb["trades"]) < min_trades or float(comb["pf"]) < 1.03:
        return False
    if min(float(sa["pf"]), float(sb["pf"])) < 1.00:
        return False
    return True


def _rank_top6_atomics(
    indiv_scores: Dict[str, float],
    pair_scores: Dict[str, List[float]],
) -> List[str]:
    ranked: List[Tuple[float, str]] = []
    for sig in ATOMIC_SIGNALS:
        i_sc = float(indiv_scores.get(sig, -5.0))
        p_list = sorted(pair_scores.get(sig, []), reverse=True)
        p_top = float(np.mean(p_list[:3])) if p_list else -5.0
        p_best = p_list[0] if p_list else -5.0
        comb_sc = max(i_sc, p_best) + 0.50 * p_top + 0.25 * i_sc
        ranked.append((comb_sc, sig))
    ranked.sort(key=lambda x: (x[0], x[1]), reverse=True)
    return [s for _, s in ranked[:6]]


def run_tac_symbol(
    sym: str,
    input_root: Path,
    out_dir: Path,
    strat_dir: Optional[Path],
    timeframes: Sequence[int],
    workers: int,
    max_holdout_finalists: int,
    skip_holdout: bool,
    fx_vaults: Dict[str, Path],
    fx_m15_paths: Dict[str, Path],
) -> Dict[str, Any]:
    t0 = time.time()
    sym_u = validate_target_symbol(sym)
    tfs = validate_timeframes(timeframes)
    meta = _symbol_exec_meta(sym_u)
    max_sp = float(meta["max_spread"])
    min_lot = float(meta["min_lot"])
    max_lot = float(meta["max_lot"])
    base_risk = float(meta["default_risk_usd"])
    accel_type, accel_name = _detect_accelerator()

    tf_segments, dji30_split = _load_symbol_discovery_segments(
        sym_u, input_root, out_dir, tfs, fx_m15_paths, workers=workers,
    )
    tf_inds: Dict[int, List[Dict[str, Any]]] = {
        tf_min: [precompute_tac_features(ctx) for ctx in tf_segments[tf_min]]
        for tf_min in tfs
    }
    m15_segs = tf_segments[15]
    existing_disc_ts = _load_existing_disc_ts(sym_u, strat_dir, input_root, m15_segs)
    print(
        f"[TAC START {sym_u}] accel={accel_type}:{accel_name} | tfs={tfs} | existing_strats={len(existing_disc_ts)}",
        flush=True,
    )

    tested_configs = 0
    and2_count = 0
    vote3_count = 0
    refined_count = 0
    disc_survivors: List[Dict[str, Any]] = []
    near_misses: List[Dict[str, Any]] = []
    diag_pool: List[Dict[str, Any]] = []
    hope_seeds_pool: List[Dict[str, Any]] = []
    atomic_diag: Dict[str, List[float]] = defaultdict(list)

    def _run_combo_eval(
        cid: str,
        family: str,
        tf_min: int,
        params: Dict[str, Any],
        r_usd: float,
        min_raw_cnt: int,
    ) -> Optional[Tuple[Dict[str, Any], Dict[str, Any]]]:
        segs = tf_segments[tf_min]
        inds = tf_inds[tf_min]
        seg_sigs: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        tot_cnt = 0
        for ind in inds:
            s_a, sl_a, tp_a, cnt = compute_tac_signals(ind, params, max_sp)
            seg_sigs.append((s_a, sl_a, tp_a))
            tot_cnt += cnt
        if tot_cnt < min_raw_cnt:
            return None
        rf = int(params.get("roll_flat", -1))
        ev = _eval_disc_candidate(
            sym_u, segs, seg_sigs, max_sp=max_sp, roll_flat=rf,
            target_risk_usd=r_usd, min_lot=min_lot, max_lot=max_lot,
        )
        rec = _make_record(cid, sym_u, family, tf_min, params, meta, r_usd, ev)
        diag_pool.append(rec)
        if ev["tier"] != "REJECTED":
            disc_survivors.append({**rec, "disc_ts": ev["trade_ts"]})
        elif _is_near_miss_pool(ev):
            near_misses.append({**rec, "disc_ts": ev["trade_ts"]})
        return rec, ev

    # Stage 1 & 2: Per-TF Atomic Benchmark -> AND2 (45 * 2 * 4 = 360) -> Top-6 VOTE3 (20 * 4 = 80)
    for tf_min in tfs:
        segs = tf_segments[tf_min]
        inds = tf_inds[tf_min]
        tot_bars = sum(int(ctx["n"]) for ctx in segs)
        min_raw = 24 if tot_bars >= 4000 else max(3, tot_bars // 150)

        indiv_scores: Dict[str, float] = {}
        for sig_name in ATOMIC_SIGNALS:
            best_i_sc = -5.0
            for gate in ("GATE_NONE", "GATE_HTF_ALIGN"):
                p_at = {
                    "combo_mode": "ATOMIC",
                    "signals": [sig_name],
                    "w_sync": 0,
                    "gate": gate,
                    "exit_mode": "be_ratchet",
                    "sl_m": 1.4,
                    "tp_m": 3.2,
                    "max_hold": 20,
                    "roll_flat": -1,
                    "sizing_mode": "atr_norm",
                    "target_risk_usd": base_risk,
                }
                tot_c = 0
                ss_at: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
                for ind in inds:
                    sa, sla, tpa, cnt = compute_tac_signals(ind, p_at, max_sp)
                    ss_at.append((sa, sla, tpa))
                    tot_c += cnt
                if tot_c < min_raw:
                    continue
                ev_at = _eval_disc_candidate(
                    sym_u, segs, ss_at, max_sp=max_sp, roll_flat=-1,
                    target_risk_usd=base_risk, min_lot=min_lot, max_lot=max_lot,
                )
                sc_at = _worst_era_rank_score(ev_at)
                if sc_at > best_i_sc:
                    best_i_sc = sc_at
            indiv_scores[sig_name] = best_i_sc
            atomic_diag[sig_name].append(best_i_sc)

        pair_scores: Dict[str, List[float]] = defaultdict(list)
        # AND2: all C(10, 2) = 45 pairs x w_sync in (0, 1) x 4 gates = 360 combos/TF
        for sig_a, sig_b in itertools.combinations(ATOMIC_SIGNALS, 2):
            for w_sync in (0, 1):
                for gate in REGIME_GATES:
                    tested_configs += 1
                    and2_count += 1
                    params = {
                        "combo_mode": "AND2",
                        "signals": [sig_a, sig_b],
                        "w_sync": int(w_sync),
                        "gate": gate,
                        "exit_mode": "be_ratchet",
                        "sl_m": 1.4,
                        "tp_m": 3.2,
                        "max_hold": 20,
                        "roll_flat": -1,
                        "sizing_mode": "atr_norm",
                        "target_risk_usd": base_risk,
                    }
                    cid = _make_combo_cid(sym_u, "AND2", [sig_a, sig_b], w_sync, gate, tf_min, "SCR")
                    res = _run_combo_eval(cid, "TAC_AND2", tf_min, params, base_risk, min_raw)
                    if res is not None:
                        rec, ev = res
                        sc_p = float(rec["worst_era_score"])
                        pair_scores[sig_a].append(sc_p)
                        pair_scores[sig_b].append(sc_p)
                        if int(ev["combined"]["trades"]) >= 25 and min(float(ev["seg_a"]["pf"]), float(ev["seg_b"]["pf"])) >= 1.00:
                            hope_seeds_pool.append({**rec, "disc_ts": ev["trade_ts"]})

        # VOTE3: Top-6 best individual/pairwise atomic signals -> C(6, 3) = 20 triads x 4 gates
        top6 = _rank_top6_atomics(indiv_scores, pair_scores)
        for sig_a, sig_b, sig_c in itertools.combinations(top6, 3):
            for gate in REGIME_GATES:
                tested_configs += 1
                vote3_count += 1
                params = {
                    "combo_mode": "VOTE3",
                    "signals": [sig_a, sig_b, sig_c],
                    "w_sync": 1,
                    "gate": gate,
                    "exit_mode": "be_ratchet",
                    "sl_m": 1.4,
                    "tp_m": 3.2,
                    "max_hold": 20,
                    "roll_flat": -1,
                    "sizing_mode": "atr_norm",
                    "target_risk_usd": base_risk,
                }
                cid = _make_combo_cid(sym_u, "VOTE3", [sig_a, sig_b, sig_c], 1, gate, tf_min, "SCR")
                res = _run_combo_eval(cid, "TAC_VOTE3", tf_min, params, base_risk, min_raw)
                if res is not None:
                    rec, ev = res
                    if int(ev["combined"]["trades"]) >= 25 and min(float(ev["seg_a"]["pf"]), float(ev["seg_b"]["pf"])) >= 1.00:
                        hope_seeds_pool.append({**rec, "disc_ts": ev["trade_ts"]})

    # Stage 3: Per-Symbol Hope Refiner (Top 8 diverse Discovery seeds -> 8-profile exit refiner)
    hope_seeds_pool.sort(
        key=lambda x: (
            1 if x["disc_tier"] != "REJECTED" else 0,
            int(x["pos_halves"]),
            float(x["worst_era_score"]),
            float(x["diag_score"]),
        ),
        reverse=True,
    )
    top8_seeds: List[Dict[str, Any]] = []
    seen_combo_sigs: set[Tuple[Any, ...]] = set()
    for s in hope_seeds_pool:
        sp_p = s["params"]
        csig = (
            sp_p["combo_mode"],
            tuple(sp_p["signals"]),
            int(sp_p.get("w_sync", 0)),
            sp_p["gate"],
            int(s["tf"]),
        )
        if csig in seen_combo_sigs:
            continue
        if any(_sym_overlap_pct(s.get("disc_ts", []), sel.get("disc_ts", [])) >= 65.0 for sel in top8_seeds):
            continue
        seen_combo_sigs.add(csig)
        top8_seeds.append(s)
        if len(top8_seeds) >= 8:
            break

    hope_profiles = meta["hope_profiles"]
    for si_idx, seed in enumerate(top8_seeds):
        tf_i = int(seed["tf"])
        tot_b = sum(int(ctx["n"]) for ctx in tf_segments[tf_i])
        min_r_h = 22 if tot_b >= 4000 else max(3, tot_b // 160)
        for pi_idx, (ex_m, sl_m, tp_m, mh, r_usd, rf_h) in enumerate(hope_profiles):
            tested_configs += 1
            refined_count += 1
            rp = {
                **seed["params"],
                "exit_mode": ex_m,
                "sl_m": float(sl_m),
                "tp_m": float(tp_m),
                "max_hold": int(mh),
                "roll_flat": int(rf_h),
                "sizing_mode": "atr_norm",
                "target_risk_usd": float(r_usd),
            }
            cid_h = _make_combo_cid(
                sym_u,
                rp["combo_mode"],
                rp["signals"],
                int(rp.get("w_sync", 1)),
                rp["gate"],
                tf_i,
                f"R{si_idx + 1}{pi_idx + 1}",
            )
            _run_combo_eval(cid_h, seed["family"], tf_i, rp, float(r_usd), min_r_h)

    # Stage 4: Orthogonal (< 25% overlap) 2X/3X M15 Composites via `_merge_composite_m15_kernel_v2`
    raw_pool = sorted(
        disc_survivors + near_misses,
        key=lambda x: (
            1 if x["disc_tier"] != "REJECTED" else 0,
            int(x.get("pos_halves", 0)),
            float(x.get("worst_era_prod", 0.0)),
            float(x.get("worst_era_score", 0.0)),
            float(x.get("diag_score", 0.0)),
        ),
        reverse=True,
    )
    ortho_ex = [
        c for c in raw_pool
        if not any(_sym_overlap_pct(c.get("disc_ts", []), ex_ts) >= EXISTING_OVERLAP_MAX_PCT for _, ex_ts in existing_disc_ts)
    ]
    pool_src = ortho_ex if len(ortho_ex) >= 4 else raw_pool
    ortho: List[Dict[str, Any]] = []
    for c in pool_src:
        if any(_sym_overlap_pct(c.get("disc_ts", []), sel.get("disc_ts", [])) >= EXISTING_OVERLAP_MAX_PCT for sel in ortho):
            continue
        ortho.append(c)
        if len(ortho) >= 18:
            break

    comp_survivors: List[Dict[str, Any]] = []
    comp_diag: List[Dict[str, Any]] = []
    comp_count = 0
    if len(ortho) >= 2:
        n_o = len(ortho)
        pair_ok = [[False] * n_o for _ in range(n_o)]
        for i in range(n_o):
            for j in range(i + 1, n_o):
                if _sym_overlap_pct(ortho[i].get("disc_ts", []), ortho[j].get("disc_ts", [])) < EXISTING_OVERLAP_MAX_PCT:
                    pair_ok[i][j] = pair_ok[j][i] = True

        pre_by_seg: List[List[Dict[str, Any]]] = [[] for _ in range(len(m15_segs))]
        for si in range(len(m15_segs)):
            tf_map = {tf_k: (tf_segments[tf_k][si], tf_inds[tf_k][si]) for tf_k in tfs}
            for sp_c in ortho:
                pre_by_seg[si].append(
                    build_tac_m15_component_arrays(m15_segs[si], sp_c, max_sp, tf_map=tf_map, roll_flat=-1)
                )

        pairs_2x = [(i, j) for i in range(n_o) for j in range(i + 1, n_o) if pair_ok[i][j]]
        risk_levels = meta["risk_levels"]
        mid_risk = float(risk_levels[1])

        def _eval_comp_tuple(
            idxs: Tuple[int, ...],
            trail_flag: bool,
            loss_cd: int,
            adv_cut: float,
        ) -> Optional[Dict[str, Any]]:
            nonlocal tested_configs, comp_count
            specs = [ortho[x] for x in idxs]
            seg_sigs_c = [
                compute_tac_composite_m15_signals(
                    m15_segs[si], specs, max_sp,
                    precomp_list=[pre_by_seg[si][x] for x in idxs],
                    enable_trail=trail_flag, loss_cd=loss_cd, adv_cut=adv_cut, roll_flat=-1,
                )
                for si in range(len(m15_segs))
            ]
            tested_configs += 1
            comp_count += 1
            ev_mid = _eval_disc_candidate(
                sym_u, m15_segs, seg_sigs_c, max_sp=max_sp, roll_flat=-1,
                target_risk_usd=mid_risk, min_lot=min_lot, max_lot=max_lot,
            )
            if int(ev_mid["combined"]["trades"]) < 30 or _count_pos_halves(ev_mid) < 3:
                return None

            best_cand: Optional[Dict[str, Any]] = None
            tag = ("TR" if trail_flag else "NT") + "_" + ("CB" if loss_cd > 0 else "STD")
            legs_tag = "_".join(f"M{ortho[x]['tf']}" for x in idxs)
            idx_tag = "".join(f"{x:02d}" for x in idxs)
            for r_usd in risk_levels:
                if r_usd == mid_risk:
                    ev_r = ev_mid
                else:
                    tested_configs += 1
                    comp_count += 1
                    ev_r = _eval_disc_candidate(
                        sym_u, m15_segs, seg_sigs_c, max_sp=max_sp, roll_flat=-1,
                        target_risk_usd=float(r_usd), min_lot=min_lot, max_lot=max_lot,
                    )
                ph_r = _count_pos_halves(ev_r)
                if ph_r < 3:
                    continue
                cid_c = _short_cid(
                    f"{sym_u}_TACC_{tag}_{len(idxs)}X_{legs_tag}_R{int(r_usd)}_{idx_tag}",
                    f"{sym_u}|{tag}|{idxs}|{r_usd}|{[ortho[x]['candidate_id'] for x in idxs]}",
                )
                c_rec = {
                    "candidate_id": cid_c,
                    "symbol": sym_u,
                    "family": f"TAC_COMP_{tag}",
                    "tf": 15,
                    "enable_trail": bool(trail_flag),
                    "loss_cd": int(loss_cd),
                    "adv_cut": float(adv_cut),
                    "roll_flat": -1,
                    "components": [
                        {"family": ortho[x]["family"], "tf": int(ortho[x]["tf"]), "params": dict(ortho[x]["params"])}
                        for x in idxs
                    ],
                    "max_spread": max_sp,
                    "sizing_mode": "atr_norm",
                    "target_risk_usd": float(r_usd),
                    "min_lot": min_lot,
                    "max_lot": max_lot,
                    "pos_halves": ph_r,
                    "worst_era_score": _worst_era_rank_score(ev_r),
                    "worst_era_prod": _worst_era_product(ev_r["seg_a"], ev_r["seg_b"]),
                    "disc_tier": ev_r["tier"],
                    "disc_score": ev_r["score"],
                    "diag_score": ev_r["diag_score"],
                    "disc_viability": ev_r["viability"],
                    "disc_era_a": ev_r["seg_a"],
                    "disc_era_b": ev_r["seg_b"],
                    "disc_combined": ev_r["combined"],
                    "disc_ts": ev_r["trade_ts"],
                }
                comp_diag.append({k: v for k, v in c_rec.items() if k != "disc_ts"})
                if ev_r["tier"] != "REJECTED":
                    comp_survivors.append(c_rec)
                elif ev_r["seg_a"]["net"] > 0.0 and ev_r["seg_b"]["net"] > 0.0:
                    near_misses.append(c_rec)
                if best_cand is None or (c_rec["worst_era_prod"], c_rec["disc_score"]) > (best_cand["worst_era_prod"], best_cand["disc_score"]):
                    best_cand = c_rec
            return best_cand

        for trail_flag in (False, True):
            for loss_cd, adv_cut in ((0, 0.0), (3, 0.75)):
                res_2x: List[Tuple[Tuple[int, int], Dict[str, Any]]] = []
                for tup2 in pairs_2x:
                    bc = _eval_comp_tuple(tup2, trail_flag, loss_cd, adv_cut)
                    if bc is not None:
                        res_2x.append((tup2, bc))

                res_2x.sort(
                    key=lambda item: (
                        1 if item[1]["disc_tier"] != "REJECTED" else 0,
                        int(item[1]["pos_halves"] == 4),
                        float(item[1]["worst_era_prod"]),
                        float(item[1]["worst_era_score"]),
                    ),
                    reverse=True,
                )
                seen_3x: set[Tuple[int, ...]] = set()
                for (a, b), _ in res_2x[:10]:
                    for k in range(n_o):
                        if k in (a, b) or not (pair_ok[a][k] and pair_ok[b][k]):
                            continue
                        tup3 = tuple(sorted((a, b, k)))
                        if tup3 not in seen_3x:
                            seen_3x.add(tup3)
                            _eval_comp_tuple(tup3, trail_flag, loss_cd, adv_cut)
                            if len(seen_3x) >= 36:
                                break
                    if len(seen_3x) >= 36:
                        break

    # Stage 5: Worst-Era Robustness Ranking, < 25% Overlap Filter & Gate-0 Audit
    def _rank_final_key(cand: Dict[str, Any]) -> Tuple[int, int, int, float, float, float]:
        return (
            1 if cand.get("disc_tier", "REJECTED") != "REJECTED" else 0,
            1 if int(cand.get("pos_halves", 0)) == 4 else 0,
            1 if int(cand.get("pos_halves", 0)) >= 3 else 0,
            float(cand.get("worst_era_prod", 0.0)),
            float(cand.get("worst_era_score", 0.0)),
            float(cand.get("disc_score", 0.0)),
        )

    ranked_comps = sorted(comp_survivors, key=_rank_final_key, reverse=True)
    ranked_standalones = sorted(disc_survivors, key=_rank_final_key, reverse=True)
    combined_pool = sorted(comp_survivors + disc_survivors, key=_rank_final_key, reverse=True)
    if len(combined_pool) < 6:
        seen_ids = {c["candidate_id"] for c in combined_pool}
        for nm in sorted(near_misses, key=_rank_final_key, reverse=True):
            if nm["candidate_id"] not in seen_ids:
                combined_pool.append(nm)
                seen_ids.add(nm["candidate_id"])
                if len(combined_pool) >= 14:
                    break

    finalists: List[Dict[str, Any]] = []
    picked_ids: set[str] = set()
    selected_ts: List[List[int]] = []
    per_mode: Dict[str, int] = defaultdict(int)

    def _try_select(cand: Dict[str, Any], mode_cap: int = 8) -> bool:
        cid = str(cand["candidate_id"])
        if cid in picked_ids:
            return False
        mkey = "COMP" if "components" in cand else str(cand["params"].get("combo_mode", cand["family"]))
        if mode_cap > 0 and per_mode[mkey] >= mode_cap:
            return False
        c_ts = cand.get("disc_ts", [])
        if any(_sym_overlap_pct(c_ts, ex_ts) >= EXISTING_OVERLAP_MAX_PCT for _, ex_ts in existing_disc_ts):
            return False
        if any(_sym_overlap_pct(c_ts, pts) >= PEER_OVERLAP_MAX_PCT for pts in selected_ts):
            return False
        code_str = render_tac_strategy(cand)
        gate0 = verify_tac_strategy(code_str, symbol=sym_u)
        if not gate0.get("ok") or int(gate0.get("violations", 1)) != 0:
            print(f"  [GATE-0 FAIL] {cid} smoke={gate0}", flush=True)
            return False
        c_copy = dict(cand)
        c_copy["code_str"] = code_str
        c_copy["smoke"] = gate0
        finalists.append(c_copy)
        picked_ids.add(cid)
        selected_ts.append(c_ts)
        per_mode[mkey] += 1
        return True

    # Interleave top composites + top standalone AND2/VOTE3 before filling remaining finalists
    comp_cap = max(1, max_holdout_finalists // 2) if ranked_standalones else max_holdout_finalists
    for c in ranked_comps:
        if len(finalists) >= comp_cap:
            break
        _try_select(c, mode_cap=comp_cap)
    for c in combined_pool:
        if len(finalists) >= max_holdout_finalists:
            break
        _try_select(c, mode_cap=max(4, max_holdout_finalists // 2))

    print(
        f"[TAC {sym_u} DISC] tested={tested_configs} (and2={and2_count}, vote3={vote3_count}, ref={refined_count}, comp={comp_count}) | "
        f"disc={len(disc_survivors)} | comp_surv={len(comp_survivors)} | gate0_finalists={len(finalists)}",
        flush=True,
    )

    tf_segments.clear()
    tf_inds.clear()
    del tf_segments, tf_inds
    gc.collect()

    # Stage 6: Sequential (workers=1) Blind Dual-Era Raw-Tick Holdout (WARMUP_PREV_WEEKS = 8)
    if not skip_holdout and finalists:
        evaluate_tac_holdout(
            sym_u,
            finalists,
            fx_sym_dir=fx_vaults.get(sym_u),
            dji30_split_info=dji30_split,
        )

    certified: List[Dict[str, Any]] = []
    out_dir.mkdir(parents=True, exist_ok=True)
    for f in finalists:
        f.pop("disc_ts", None)
        comb_ann = float(f.get("holdout_viability", {}).get("comb_ann_return_pct", 0.0))
        is_cert = (f.get("holdout_tier") in CERTIFIED_TIERS) and (comb_ann >= CERT_MIN_COMB_ANN_PCT)
        if is_cert:
            certified.append(f)
            if "code_str" in f:
                s_sub = out_dir / sym_u
                s_sub.mkdir(parents=True, exist_ok=True)
                (s_sub / f"{f['candidate_id']}.py").write_text(f["code_str"], encoding="utf-8")
        elif not skip_holdout:
            for tk in (
                "holdout_15_19_tr", "holdout_21_26_tr",
                "holdout_15_19_stress_tr", "holdout_21_26_stress_tr",
                "holdout_era_a_tr", "holdout_era_b_tr",
                "holdout_era_a_stress_tr", "holdout_era_b_stress_tr",
            ):
                f.pop(tk, None)

    diag_pool.sort(key=_rank_final_key, reverse=True)
    comp_diag.sort(key=_rank_final_key, reverse=True)
    top_atomics = sorted(
        [
            {"signal": s, "best_worst_era_score": round(max(vals), 4) if vals else -5.0}
            for s, vals in atomic_diag.items()
        ],
        key=lambda x: x["best_worst_era_score"],
        reverse=True,
    )

    best_ho_ann = max(
        [float(f.get("holdout_viability", {}).get("comb_ann_return_pct", 0.0)) for f in finalists],
        default=0.0,
    )
    report = {
        "symbol": sym_u,
        "mode": "ta_and_confluence",
        "accelerator": f"{accel_type}:{accel_name}",
        "timeframes": tfs,
        "warmup_prev_weeks": WARMUP_PREV_WEEKS,
        "existing_strategies_checked": [name for name, _ in existing_disc_ts],
        "tested_configs": int(tested_configs),
        "and2_screened": int(and2_count),
        "vote3_screened": int(vote3_count),
        "hope_refined": int(refined_count),
        "composites_evaluated": int(comp_count),
        "disc_survivors_count": len(disc_survivors),
        "near_misses_count": len(near_misses),
        "comp_survivors_count": len(comp_survivors),
        "holdout_finalists_count": len(finalists),
        "certified_count": len(certified),
        "best_holdout_comb_ann_pct": round(best_ho_ann, 2),
        "elapsed_s": round(time.time() - t0, 1),
        "top_atomic_signals": top_atomics,
        "top_disc_diagnostic": [{k: v for k, v in d.items() if k != "disc_ts"} for d in diag_pool[:12]],
        "top_comp_diagnostic": comp_diag[:8],
        "finalists": finalists,
    }
    rp = out_dir / f"ta_and_conf_{sym_u}_report.json"
    rp.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"[TAC DONE {sym_u}] cert={len(certified)}/{len(finalists)} (best_ho_ann={best_ho_ann:.2f}%) | "
        f"elapsed={report['elapsed_s']}s | saved={rp}",
        flush=True,
    )
    return report


# ==============================================================================
# 7. Deterministic Multi-Regime Synthetic Self-Test (`EURGBP` & `DJI30`)
# ==============================================================================
def _synthesize_multi_regime_ticks(symbol: str, n_days: int = 85) -> np.ndarray:
    """
    Deterministic multi-regime synthetic `TICK_DTYPE` stream across `n_days` trading
    days (~255 H8 bars) with alternating low-vol compression, directional trends,
    sharp oversold/overbought snapbacks, varying spread regimes, and high/low IBS
    exhaustion bars so ALL 10/10 atomic signals, ALL 4 regime gates, AND2 (`w_sync=0/1`),
    VOTE3, and 2X composites fire cleanly across `120, 240, 360, 480` minutes.
    """
    sym = validate_target_symbol(symbol)
    meta = _symbol_exec_meta(sym)
    ps = float(meta["pip_size"])

    start_ts = int(pd.Timestamp("2025-01-06T00:00:00Z").timestamp() * 1000)
    step_ms = 15 * 60_000  # 15-min ticks -> 96 ticks/day -> 4/8/16/24/32 per H1..H8
    day_ms = 86_400_000

    ts_list: List[int] = []
    bid_list: List[float] = []
    ask_list: List[float] = []

    is_dji = (sym == DJI30_SYMBOL)
    base_px = 39000.0 if is_dji else 0.8550
    step_scale = 28.0 * ps if is_dji else 5.5 * ps
    sp_tight = 2.0 * ps if is_dji else 0.7 * ps
    sp_wide = 9.0 * ps if is_dji else 2.2 * ps

    px = base_px
    cur_day_ts = start_ts
    gen_days = 0
    step_global = 0
    while gen_days < n_days:
        dt = pd.Timestamp(cur_day_ts, unit="ms", tz="UTC")
        if dt.dayofweek >= 5:
            cur_day_ts += day_ms
            continue

        # Multi-week cycle alternating quiet range -> bull impulse -> sharp pullback -> bear impulse
        reg = (gen_days // 5) % 4
        for sub in range(96):
            ts_ms = cur_day_ts + sub * step_ms
            if reg == 0:
                # Quiet oscillation + periodic tight range coil
                dpx = step_scale * (0.45 * np.sin(0.32 * step_global) + 0.25 * np.cos(0.71 * step_global))
            elif reg == 1:
                # Bullish expansion with sharp pullbacks and strong IBS closes
                dpx = step_scale * (0.32 + 1.15 * np.sin(0.22 * step_global) + 0.55 * np.sin(0.83 * step_global))
            elif reg == 2:
                # High-vol mean-reversion whipsaw (hits BB/RSI/CCI/Stoch extremes cleanly)
                dpx = step_scale * (1.85 * np.sin(0.19 * step_global) - 0.85 * np.cos(0.67 * step_global))
            else:
                # Bearish expansion with counter-trend snapbacks
                dpx = step_scale * (-0.34 + 1.10 * np.sin(0.24 * step_global) - 0.60 * np.sin(0.79 * step_global))

            # Deterministic 4-hour asymmetric bar-body exhaustion impulses for IBS/Pin/Breakout
            bar4_phase = step_global % 16
            if bar4_phase in (12, 13, 14):
                dpx += (1.9 if (gen_days % 2 == 0) else -1.9) * step_scale

            px = max(base_px * 0.5, px + float(dpx))
            # Alternate tight and wide spread regimes for GATE_SPREAD_OK filtering
            cur_sp = sp_tight if ((step_global // 8) % 3 != 0) else sp_wide
            half_sp = 0.5 * cur_sp
            ts_list.append(ts_ms)
            bid_list.append(px - half_sp)
            ask_list.append(px + half_sp)
            step_global += 1

        cur_day_ts += day_ms
        gen_days += 1

    ticks = np.zeros(len(ts_list), dtype=TICK_DTYPE)
    ticks["timestamp"] = np.asarray(ts_list, dtype=np.int64)
    ticks["bid"] = np.asarray(bid_list, dtype=np.float64)
    ticks["ask"] = np.asarray(ask_list, dtype=np.float64)
    return ticks


def run_self_test() -> Dict[str, Any]:
    """
    Comprehensive offline Gate-0 & causality self-test across BOTH `EURGBP` and `DJI30`
    and timeframes `120, 240, 360, 480`:
      1. Confirms timeframe guard rejects `720` and `1440`, symbol guard rejects excluded symbols,
         and all 5 `VALID_EXIT_MODES` produce distinct flags.
      2. Verifies `10/10` atomic signals fire cleanly (`> 0` signals) and `4/4` regime gates
         filter (`0 < active < n`) cleanly.
      3. Verifies `AND2` (`w_sync=0` and `w_sync=1`), `VOTE3`, and `2X` M15 composites
         (`trail=False/True`, `loss_cd=0/3`) render standalone `.py` strategies passing
         `ast.parse`, direct `ctx` prefix-truncation (`mism == 0`), AND
         `smoke_test_rendered_strategy(..., symbol=sym)` (`0` violations).
    """
    print("=== TA & CONFLUENCE MINER OFFLINE GATE-0 SELF-TEST ===", flush=True)

    # 1. Guardrails & exit-mode parity
    for bad_tf in (720, 1440, 60, 15):
        try:
            validate_timeframes([bad_tf])
            raise AssertionError(f"Expected ValueError for invalid timeframe {bad_tf}")
        except ValueError:
            pass
    for bad_sym in FORBIDDEN_SYMBOLS:
        try:
            validate_target_symbol(bad_sym)
            raise AssertionError(f"Expected ValueError for forbidden symbol {bad_sym}")
        except ValueError:
            pass
    dummy_el = np.zeros(10, dtype=np.uint8)
    dummy_el[3] = 1
    dummy_ex = np.zeros(10, dtype=np.uint8)
    dummy_ex[7] = 1
    exit_sigs = {
        (
            int(np.any(el_u)), int(np.any(ex_u)), int(st), int(rat),
            round(float(tr_m), 2), round(float(be_t), 2),
        )
        for em in VALID_EXIT_MODES
        for el_u, ex_u, st, rat, tr_m, be_t in [_exit_flags_from_mode(em, dummy_el, dummy_ex, 10)]
    }
    assert len(exit_sigs) == len(VALID_EXIT_MODES), f"Duplicate exit signatures: {exit_sigs}"
    print(f"[PASS] Guardrails (no 720/1440, forbidden blocked) & {len(VALID_EXIT_MODES)}/5 exit modes distinct.", flush=True)

    summary: Dict[str, Any] = {"symbols": {}, "total_violations": 0}
    test_tfs = (120, 240, 360, 480)

    for sym in ("EURGBP", DJI30_SYMBOL):
        meta = _symbol_exec_meta(sym)
        ps = float(meta["pip_size"])
        max_sp = float(meta["max_spread"])
        ticks = _synthesize_multi_regime_ticks(sym, n_days=85)
        n_ticks = len(ticks)
        pref_cut = int(0.72 * n_ticks)

        sym_res: Dict[str, Any] = {"timeframes": {}, "combos": {}, "composites": {}}
        comp_components: List[Dict[str, Any]] = []

        for tf_min in test_tfs:
            ctx_full = build_tac_live_context(ticks, tf_min=tf_min, symbol=sym, pip_size=ps)
            ctx_pref = build_tac_live_context(ticks[:pref_cut].copy(), tf_min=tf_min, symbol=sym, pip_size=ps)
            assert ctx_full is not None and ctx_pref is not None, f"Failed ctx build {sym} M{tf_min}"
            ind_f = precompute_tac_features(ctx_full)
            ind_p = precompute_tac_features(ctx_pref)

            atomic_counts: Dict[str, int] = {}
            for s_name in ATOMIC_SIGNALS:
                cnt_f = int(np.count_nonzero(ind_f["atomic_sigs"][s_name]))
                n_cmp = int(ind_p["n"]) - 1
                mism_a = int(np.count_nonzero(ind_f["atomic_sigs"][s_name][:n_cmp] != ind_p["atomic_sigs"][s_name][:n_cmp]))
                assert cnt_f >= 3, f"{sym} M{tf_min} atomic {s_name} fired only {cnt_f} (< 3)"
                assert mism_a == 0, f"{sym} M{tf_min} atomic {s_name} truncation mismatch={mism_a}"
                atomic_counts[s_name] = cnt_f

            gate_counts: Dict[str, int] = {}
            for g_name in REGIME_GATES:
                gl_f, gs_f = ind_f["gates"][g_name]
                gl_p, gs_p = ind_p["gates"][g_name]
                n_cmp = int(ind_p["n"]) - 1
                mism_g = int(np.count_nonzero(gl_f[:n_cmp] != gl_p[:n_cmp])) + int(np.count_nonzero(gs_f[:n_cmp] != gs_p[:n_cmp]))
                assert mism_g == 0, f"{sym} M{tf_min} gate {g_name} truncation mismatch={mism_g}"
                cnt_g = int(np.count_nonzero(gl_f | gs_f))
                assert cnt_g > 0, f"{sym} M{tf_min} gate {g_name} never true"
                if g_name != "GATE_NONE":
                    assert cnt_g < int(ind_f["n"]), f"{sym} M{tf_min} gate {g_name} failed to filter any bar ({cnt_g}/{ind_f['n']})"
                gate_counts[g_name] = cnt_g

            sym_res["timeframes"][f"M{tf_min}"] = {
                "bars": int(ind_f["n"]),
                "atomic_10_counts": atomic_counts,
                "gate_4_counts": gate_counts,
            }
            print(
                f"[PASS] {sym} M{tf_min} (bars={ind_f['n']}) | 10/10 atomics min={min(atomic_counts.values())} | "
                f"4/4 gates={gate_counts} | mism=0",
                flush=True,
            )

        # Find active firing AND2 (w_sync=0, w_sync=1) and VOTE3 combos across timeframes
        combo_configs: List[Tuple[str, int, Dict[str, Any]]] = []
        # Select AND2 w_sync=0 at M120, AND2 w_sync=1 at M360, VOTE3 at M240, AND2 w_sync=1 at M480
        combo_targets = (
            ("AND2_W0_M120", 120, "AND2", 0, "GATE_HTF_ALIGN", "be_ratchet"),
            ("AND2_W1_M360", 360, "AND2", 1, "GATE_VOL_EXP", "chandelier_22"),
            ("AND2_W1_M480", 480, "AND2", 1, "GATE_SPREAD_OK", "ind_exit"),
            ("VOTE3_M240", 240, "VOTE3", 1, "GATE_NONE", "tp_stale"),
        )
        for label, tf_c, cmode, ws, gname, emode in combo_targets:
            ctx_f = build_tac_live_context(ticks, tf_min=tf_c, symbol=sym, pip_size=ps)
            ctx_p = build_tac_live_context(ticks[:pref_cut].copy(), tf_min=tf_c, symbol=sym, pip_size=ps)
            assert ctx_f is not None and ctx_p is not None
            ind_f = precompute_tac_features(ctx_f)
            ind_p = precompute_tac_features(ctx_p)

            k_size = 2 if cmode == "AND2" else 3
            best_p: Optional[Dict[str, Any]] = None
            best_cnt = -1
            for sig_tuple in itertools.combinations(ATOMIC_SIGNALS, k_size):
                p_try = {
                    "combo_mode": cmode,
                    "signals": list(sig_tuple),
                    "w_sync": ws,
                    "gate": gname,
                    "exit_mode": emode,
                    "sl_m": 1.4,
                    "tp_m": 3.2,
                    "max_hold": 20,
                    "roll_flat": -1,
                    "sizing_mode": "atr_norm",
                    "target_risk_usd": float(meta["default_risk_usd"]),
                }
                sf, _, _, _ = compute_tac_signals(ind_f, p_try, max_sp)
                ec = int(np.count_nonzero((sf == 1) | (sf == -1)))
                if ec > best_cnt:
                    best_cnt = ec
                    best_p = p_try
                if ec >= 5:
                    break

            assert best_p is not None and best_cnt >= 3, f"{sym} {label} emitted only {best_cnt} entries (< 3)"
            sf_f, _, _, _ = compute_tac_signals(ind_f, best_p, max_sp)
            sf_p, _, _, _ = compute_tac_signals(ind_p, best_p, max_sp)
            n_cmp = len(sf_p) - 1
            mism = int(np.count_nonzero(sf_f[:n_cmp] != sf_p[:n_cmp]))
            assert mism == 0, f"{sym} {label} ctx prefix-truncation mismatch={mism}"

            cid = _make_combo_cid(sym, cmode, best_p["signals"], ws, gname, tf_c, "ST")
            cand = {
                "candidate_id": cid,
                "symbol": sym,
                "family": f"TAC_{cmode}",
                "tf": tf_c,
                "params": best_p,
                "max_spread": max_sp,
                "target_risk_usd": float(meta["default_risk_usd"]),
                "min_lot": float(meta["min_lot"]),
                "max_lot": float(meta["max_lot"]),
            }
            code_str = render_tac_strategy(cand)
            gate0 = verify_tac_strategy(code_str, symbol=sym, extra_ticks=ticks)
            assert gate0["ok"] and gate0["violations"] == 0, f"{sym} {label} Gate-0 fail: {gate0}"
            summary["total_violations"] += int(gate0["violations"])
            sym_res["combos"][label] = {"tf": tf_c, "ctx_mism": mism, "gate0": gate0}
            combo_configs.append((label, tf_c, best_p))
            if len(comp_components) < 2 and tf_c in (120, 240, 360):
                comp_components.append({"family": cand["family"], "tf": tf_c, "params": best_p})
            print(
                f"[PASS] {sym} {label} | direct_ctx_mism={mism} | gate0={gate0}",
                flush=True,
            )

        # 2X M15 Composites across trail in (False, True) and (loss_cd, adv_cut) in ((0, 0.0), (3, 0.75))
        m15_f = build_tac_live_context(ticks, tf_min=15, symbol=sym, pip_size=ps)
        m15_p = build_tac_live_context(ticks[:pref_cut].copy(), tf_min=15, symbol=sym, pip_size=ps)
        assert m15_f is not None and m15_p is not None
        for trail_flag in (False, True):
            for loss_cd, adv_cut in ((0, 0.0), (3, 0.75)):
                tag = ("TR" if trail_flag else "NT") + "_" + ("CB" if loss_cd > 0 else "STD")
                cs_f, _, _ = compute_tac_composite_m15_signals(
                    m15_f, comp_components, max_sp,
                    enable_trail=trail_flag, loss_cd=loss_cd, adv_cut=adv_cut, roll_flat=-1,
                )
                cs_p, _, _ = compute_tac_composite_m15_signals(
                    m15_p, comp_components, max_sp,
                    enable_trail=trail_flag, loss_cd=loss_cd, adv_cut=adv_cut, roll_flat=-1,
                )
                n_cmp_c = len(cs_p) - 1
                mism_c = int(np.count_nonzero(cs_f[:n_cmp_c] != cs_p[:n_cmp_c]))
                assert mism_c == 0, f"{sym} COMP_{tag} ctx truncation mismatch={mism_c}"

                ccand = {
                    "candidate_id": f"{sym}_TACC_{tag}_2X_ST",
                    "symbol": sym,
                    "family": f"TAC_COMP_{tag}",
                    "tf": 15,
                    "enable_trail": trail_flag,
                    "loss_cd": loss_cd,
                    "adv_cut": adv_cut,
                    "roll_flat": -1,
                    "components": comp_components,
                    "max_spread": max_sp,
                    "target_risk_usd": float(meta["risk_levels"][1]),
                    "min_lot": float(meta["min_lot"]),
                    "max_lot": float(meta["max_lot"]),
                }
                code_c = render_tac_strategy(ccand)
                gate0_c = verify_tac_strategy(code_c, symbol=sym, extra_ticks=ticks)
                assert gate0_c["ok"] and gate0_c["violations"] == 0 and gate0_c["emitted_signals"] >= 3, (
                    f"{sym} COMP_{tag} Gate-0 fail: {gate0_c}"
                )
                summary["total_violations"] += int(gate0_c["violations"])
                sym_res["composites"][tag] = {"ctx_mism": mism_c, "gate0": gate0_c}
                print(
                    f"[PASS] {sym} COMP_{tag} (trail={trail_flag}, loss_cd={loss_cd}, adv_cut={adv_cut}) | "
                    f"direct_ctx_mism={mism_c} | gate0={gate0_c}",
                    flush=True,
                )

        summary["symbols"][sym] = sym_res

    assert summary["total_violations"] == 0, f"Self-test found {summary['total_violations']} violations!"
    print("=== ALL TA & CONFLUENCE SELF-TESTS PASSED (0 VIOLATIONS) ===", flush=True)
    return summary


# ==============================================================================
# 8. CLI Entrypoint
# ==============================================================================
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Systematic Entry-Level AND-Confluence & 2-of-3 Voting TA Combo Miner"
    )
    parser.add_argument("--symbols", default=",".join(ALL_TARGET_SYMBOLS), help="Comma-separated target symbols (5 FX crosses + DJI30)")
    parser.add_argument("--timeframes", default="120,180,240,360,480", help="Comma-separated exact integer-hour TFs <= 480m")
    parser.add_argument("--input-root", default="/kaggle/input", help="Input root containing ticks & *_disc_m15.parquet")
    parser.add_argument("--out-dir", default="/kaggle/working/ta_and_confluence", help="Output directory")
    parser.add_argument("--strat-dir", default=str(ROOT_DIR / "v5.2" / "strategies"), help="Existing strategies dir for < 25%% overlap check")
    parser.add_argument("--workers", type=int, default=1, help="Discovery cache worker count (Holdout always runs sequentially workers=1)")
    parser.add_argument("--max-holdout-finalists", type=int, default=20, help="Max finalists per symbol passed to Holdout")
    parser.add_argument("--time-budget-sec", type=float, default=25200.0, help="Soft total time budget in seconds")
    parser.add_argument("--skip-holdout", action="store_true", help="Skip blind Holdout evaluation")
    parser.add_argument("--self-test", action="store_true", help="Run deterministic offline self-test and exit")
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

    t_start = time.time()
    in_root = Path(args.input_root)
    out_dir = Path(args.out_dir)
    strat_dir = Path(args.strat_dir) if str(args.strat_dir).strip() else None
    symbols = validate_target_symbols([s.strip() for s in str(args.symbols).split(",")])
    timeframes = validate_timeframes([int(t.strip()) for t in str(args.timeframes).split(",") if t.strip()])

    need_fx = any(s in FX_5_CROSSES for s in symbols)
    fx_vaults = resolve_fx_vault_dirs(in_root) if need_fx else {}
    fx_m15_paths = resolve_fx_disc_m15_paths(in_root) if need_fx else {}
    if need_fx and (not fx_vaults and not fx_m15_paths):
        raise RuntimeError(f"Requested FX symbols {[s for s in symbols if s in FX_5_CROSSES]} but found 0 FX vaults/M15 paths under {in_root}")

    reports_meta: List[Dict[str, Any]] = []
    for sym in symbols:
        elapsed = time.time() - t_start
        if elapsed >= float(args.time_budget_sec):
            print(f"[TAC BUDGET] Stopping cleanly before {sym} ({elapsed:.0f}s >= {args.time_budget_sec:.0f}s)", flush=True)
            break
        if sym != DJI30_SYMBOL and (sym not in fx_m15_paths or (not args.skip_holdout and sym not in fx_vaults)):
            print(f"[TAC SKIP] {sym}: m15={sym in fx_m15_paths} vault={sym in fx_vaults}", flush=True)
            continue

        rep = run_tac_symbol(
            sym=sym,
            input_root=in_root,
            out_dir=out_dir,
            strat_dir=strat_dir,
            timeframes=timeframes,
            workers=int(args.workers),
            max_holdout_finalists=int(args.max_holdout_finalists),
            skip_holdout=bool(args.skip_holdout),
            fx_vaults=fx_vaults,
            fx_m15_paths=fx_m15_paths,
        )
        reports_meta.append({
            "symbol": sym,
            "certified": rep["certified_count"],
            "finalists": rep["holdout_finalists_count"],
            "best_holdout_comb_ann_pct": rep["best_holdout_comb_ann_pct"],
            "elapsed_s": rep["elapsed_s"],
        })

    if not reports_meta:
        raise RuntimeError(f"TAC miner ran 0/{len(symbols)} symbols under {in_root}")

    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "mode": "ta_and_confluence",
        "timeframes": timeframes,
        "warmup_prev_weeks": WARMUP_PREV_WEEKS,
        "runs": reports_meta,
        "total_elapsed_s": round(time.time() - t_start, 1),
    }
    (out_dir / "ta_and_conf_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
