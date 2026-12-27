#!/usr/bin/env python3
"""
Numba-Accelerated Tick-Exact Multi-Tranche Payoff Engineering Engine
====================================================================
Implements 10 strictly 1R-initial-risk-conserved payoff architectures (`ARCH_00`..`ARCH_09`)
with bit-for-bit `ARCH_00_BASELINE` parity against `tick_engine.core.engine.run_matching_loop_signals`,
exact `dispatch_v51_full10yr_backtest.py` sizing/R-math (`lot_1x`, `eff_sl`, `pure_sl_r`, `realized_r`),
and deterministic largest-remainder `0.01`-lot quantization (`lot_quantized_r`).
"""
from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import math
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple, Union

try:
    from numba import njit
except ImportError:
    def njit(*args, **kwargs):
        if len(args) == 1 and callable(args[0]) and not kwargs:
            return args[0]
        return lambda fn: fn

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from tick_engine.core.engine import (  # noqa: E402
    DEFAULT_COMMISSION_PIPS,
    DEFAULT_ENTRY_SLIPPAGE_PIPS,
    EXIT_REASON_SIGNAL,
    EXIT_REASON_SL,
    EXIT_REASON_TP,
    SIGNAL_FORCE_EXIT,
    SIGNAL_HOLD,
    SIGNAL_LONG,
    SIGNAL_SHORT,
    TICK_DTYPE,
)

# Extended exit reason codes (keeping 1=SL, 2=TP, 3=Signal parity with tick_engine.core.engine)
EXIT_REASON_TRAIL_BE = 4
EXIT_REASON_TIME = 5
EXIT_REASON_STALL = 6

MS_PER_HOUR = 3_600_000
STALL_CUT_MS = 4 * MS_PER_HOUR
AUTOTRAIL_MAX_HOLD_MS = 72 * MS_PER_HOUR

ARCH_NAMES: Tuple[str, ...] = (
    "ARCH_00_BASELINE",
    "ARCH_01_SPLIT_50_50_BE",
    "ARCH_02_SPLIT_50_50_TRAIL_EXT",
    "ARCH_03_LADDER_3T_40_35_25",
    "ARCH_04_PROP_SMOOTH_60_40",
    "ARCH_05_FAT_TAIL_25_75_AUTOTRAIL",
    "ARCH_06_ASYM_LEFT_TAIL_CUT",
    "ARCH_07_FREEROLL_PYRAMID",
    "ARCH_08_PROGRESSIVE_R_RATCHET",
    "ARCH_09_LIMIT_RETRACE_2T",
)

ARCH_ID_TO_IDX: Dict[str, int] = {name: idx for idx, name in enumerate(ARCH_NAMES)}

ARCH_SPECS: Tuple[Dict[str, Any], ...] = (
    {
        "idx": 0,
        "arch_id": "ARCH_00_BASELINE",
        "n_tranches": 1,
        "weights": (1.0,),
        "entry_mode": "market",
        "description": "100% weight baseline matching run_matching_loop_signals bit-for-bit.",
    },
    {
        "idx": 1,
        "arch_id": "ARCH_01_SPLIT_50_50_BE",
        "n_tranches": 2,
        "weights": (0.50, 0.50),
        "entry_mode": "market",
        "description": "50/50 split: T1 TP=+1.0R (or <1R signal TP) moves T2 SL to BE+fee; T2 aims signal TP or +2.4R.",
    },
    {
        "idx": 2,
        "arch_id": "ARCH_02_SPLIT_50_50_TRAIL_EXT",
        "n_tranches": 2,
        "weights": (0.50, 0.50),
        "entry_mode": "market",
        "description": "50/50 split: T1 TP=+1.0R moves T2 SL to BE+fee, extends cap to +5.0R, trails MFE-0.85R.",
    },
    {
        "idx": 3,
        "arch_id": "ARCH_03_LADDER_3T_40_35_25",
        "n_tranches": 3,
        "weights": (0.40, 0.35, 0.25),
        "entry_mode": "market",
        "description": "40/35/25 3-tranche ladder: TP1=+1R -> BE+fee, TP2=+2R -> +1R, T3 trails MFE-1.0R up to +5.0R.",
    },
    {
        "idx": 4,
        "arch_id": "ARCH_04_PROP_SMOOTH_60_40",
        "n_tranches": 2,
        "weights": (0.60, 0.40),
        "entry_mode": "market",
        "description": "60/40 prop smoother: +0.5R MFE -> -0.5R SL, T1 TP=+0.75R -> BE+fee, T2 targets +1.75R & trails MFE-0.65R >= +1.25R.",
    },
    {
        "idx": 5,
        "arch_id": "ARCH_05_FAT_TAIL_25_75_AUTOTRAIL",
        "n_tranches": 2,
        "weights": (0.25, 0.75),
        "entry_mode": "market",
        "description": "25/75 fat-tail autotrail: +0.75R -> BE+fee, TP1=+1.0R locks +0.25R, extends +6.0R, trails 0.90R/0.75R, ignores sig==2 after lock.",
    },
    {
        "idx": 6,
        "arch_id": "ARCH_06_ASYM_LEFT_TAIL_CUT",
        "n_tranches": 1,
        "weights": (1.0,),
        "entry_mode": "market",
        "description": "100% asymmetric left-tail cut: +0.5R -> -0.35R, +0.8R -> BE+fee, plus >=4h stall cut when MFE<+0.25R & PnL<=-0.50R.",
    },
    {
        "idx": 7,
        "arch_id": "ARCH_07_FREEROLL_PYRAMID",
        "n_tranches": 2,
        "weights": (0.60, 0.40),
        "entry_mode": "pyramid_1r",
        "description": "60% initial market + 40% pyramid at +1.0R (T1 SL->+0.35R, T2 SL=T2_entry-0.50R); trails MFE-0.75R >= +2.0R.",
    },
    {
        "idx": 8,
        "arch_id": "ARCH_08_PROGRESSIVE_R_RATCHET",
        "n_tranches": 1,
        "weights": (1.0,),
        "entry_mode": "market",
        "description": "100% progressive R step-ratchet: +0.75->-0.25, +1.10->BE+fee, +1.60->+0.75, +2.20->+1.35, +2.50->trail MFE-0.85R.",
    },
    {
        "idx": 9,
        "arch_id": "ARCH_09_LIMIT_RETRACE_2T",
        "n_tranches": 2,
        "weights": (0.50, 0.50),
        "entry_mode": "market_plus_limit_retrace",
        "description": "50% market + 50% limit at -0.35R (cancels at +0.75R MFE or exit); T1 moves SL to BE+fee at +1.0R MFE.",
    },
)

PAYOFF_PARENT_DTYPE = np.dtype([
    ("arch_idx", "i1"),
    ("signal_time", "i8"),
    ("entry_time", "i8"),
    ("exit_time", "i8"),
    ("direction", "i1"),
    ("sl_pips", "f8"),
    ("tp_pips", "f8"),
    ("lot_1x", "f8"),
    ("weighted_pips", "f8"),
    ("pure_sl_r", "f8"),
    ("realized_r", "f8"),
    ("lot_quantized_r", "f8"),
    ("mfe_r", "f4"),
    ("mae_r", "f4"),
    ("tranches_filled", "i1"),
    ("tp1_hit", "u1"),
    ("runner_hit", "u1"),
    ("exit_reason", "i1"),
])


def resolve_arch_idx(arch: Union[int, str]) -> int:
    """Resolve architecture index (0..9) from an integer index or architecture ID string."""
    if isinstance(arch, (int, np.integer)):
        idx = int(arch)
        if not (0 <= idx < len(ARCH_NAMES)):
            raise ValueError(f"arch index out of range 0..{len(ARCH_NAMES) - 1}: {idx}")
        return idx
    key = str(arch).strip().upper()
    if key not in ARCH_ID_TO_IDX:
        raise ValueError(f"Unknown arch_id {arch!r}; expected one of {ARCH_NAMES}")
    return ARCH_ID_TO_IDX[key]


@njit(cache=True)
def _compute_lot_1x(
    eff_sl: float,
    pip_value: float,
    target_risk_usd: float,
    min_lot: float,
    max_lot: float,
    fixed_lot: float,
) -> float:
    """Match dispatch_v51_full10yr_backtest.py exact lot_1x rounding & clipping."""
    if target_risk_usd > 0.0 and pip_value > 0.0:
        raw = target_risk_usd / (eff_sl * pip_value)
        if raw < min_lot:
            raw = min_lot
        elif raw > max_lot:
            raw = max_lot
        return round(raw, 2)
    return round(fixed_lot, 2)


@njit(cache=True)
def _quantize_lots_3(
    lot_1x: float,
    n_tranches: int,
    w0: float,
    w1: float,
    w2: float,
) -> Tuple[float, float, float]:
    """
    Deterministic largest-remainder (Hamilton) quantization to 0.01-lot increments
    capped at round(lot_1x, 2) so quantized total lots never exceed lot_1x.
    """
    lot_cap = round(lot_1x, 2)
    total_units = int(round(lot_cap * 100.0))
    if total_units <= 0:
        return 0.0, 0.0, 0.0
    if n_tranches <= 1:
        return total_units * 0.01, 0.0, 0.0

    if n_tranches == 2:
        ex0 = total_units * w0
        ex1 = total_units * w1
        u0 = int(math.floor(ex0 + 1e-12))
        u1 = int(math.floor(ex1 + 1e-12))
        if u0 + u1 > total_units:
            if (ex0 - u0) <= (ex1 - u1):
                u0 = max(0, total_units - u1)
            else:
                u1 = max(0, total_units - u0)
        rem = total_units - (u0 + u1)
        if rem > 0:
            r0 = ex0 - u0
            r1 = ex1 - u1
            if r0 > r1 + 1e-12 or (abs(r0 - r1) <= 1e-12 and w0 >= w1):
                u0 += 1
            else:
                u1 += 1
        return u0 * 0.01, u1 * 0.01, 0.0

    ex0 = total_units * w0
    ex1 = total_units * w1
    ex2 = total_units * w2
    u0 = int(math.floor(ex0 + 1e-12))
    u1 = int(math.floor(ex1 + 1e-12))
    u2 = int(math.floor(ex2 + 1e-12))
    while u0 + u1 + u2 > total_units:
        if u2 > 0:
            u2 -= 1
        elif u1 > 0:
            u1 -= 1
        else:
            u0 -= 1
    rem = total_units - (u0 + u1 + u2)
    r0 = ex0 - u0
    r1 = ex1 - u1
    r2 = ex2 - u2
    while rem > 0:
        best_k = 0
        best_r = r0
        best_w = w0
        if r1 > best_r + 1e-12 or (abs(r1 - best_r) <= 1e-12 and w1 > best_w + 1e-12):
            best_k = 1
            best_r = r1
            best_w = w1
        if r2 > best_r + 1e-12 or (abs(r2 - best_r) <= 1e-12 and w2 > best_w + 1e-12):
            best_k = 2
        if best_k == 0:
            u0 += 1
            r0 = -1.0
        elif best_k == 1:
            u1 += 1
            r1 = -1.0
        else:
            u2 += 1
            r2 = -1.0
        rem -= 1
    return u0 * 0.01, u1 * 0.01, u2 * 0.01


@njit(cache=True)
def _is_friday_cut_utc(ts_ms: np.int64) -> bool:
    """
    Checks Friday >= 19:00 UTC (or Saturday) using Unix epoch ms.
    Note: 1970-01-01 00:00:00 UTC was Thursday, so in (ts // 1000) % 604800:
    Thursday=[0, 86400), Friday=[86400, 172800), Saturday=[172800, 259200).
    Friday 19:00 UTC = 86400 + 19 * 3600 = 154800.
    """
    if ts_ms < 0:
        return False
    sec_of_week = (ts_ms // 1000) % 604800
    return (sec_of_week >= 154800) and (sec_of_week < 259200)


@njit(cache=True)
def _tighten_sl(pos_dir: int, cur_sl: float, cand_sl: float) -> float:
    """Monotonically tighten SL toward profit without ever loosening it."""
    if cand_sl <= 0.0:
        return cur_sl
    if cur_sl <= 0.0:
        return cand_sl
    if pos_dir == 1:
        return cand_sl if cand_sl > cur_sl else cur_sl
    return cand_sl if cand_sl < cur_sl else cur_sl


@njit(cache=True)
def _check_sl_hit(pos_dir: int, b: float, a: float, sl_px: float, use_slippage: bool) -> Tuple[bool, float]:
    """Exact tick_engine SL trigger and gap-slippage pricing."""
    if sl_px <= 0.0:
        return False, 0.0
    if pos_dir == 1:
        if b <= (sl_px + 1e-9):
            xp = b if (use_slippage and b < sl_px) else sl_px
            return True, xp
    else:
        if a >= (sl_px - 1e-9):
            xp = a if (use_slippage and a > sl_px) else sl_px
            return True, xp
    return False, 0.0


@njit(cache=True)
def _check_tp_hit(pos_dir: int, b: float, a: float, tp_px: float, use_slippage: bool) -> Tuple[bool, float]:
    """Exact tick_engine TP trigger and favorable-gap pricing."""
    if tp_px <= 0.0:
        return False, 0.0
    if pos_dir == 1:
        if b >= (tp_px - 1e-9):
            xp = b if (use_slippage and b > tp_px) else tp_px
            return True, xp
    else:
        if a <= (tp_px + 1e-9):
            xp = a if (use_slippage and a < tp_px) else tp_px
            return True, xp
    return False, 0.0


@njit(cache=True)
def _init_position_state(
    arch_idx: int,
    pos_dir: int,
    b: float,
    a: float,
    cur_sl: float,
    cur_tp: float,
    pip_size: float,
    pip_value: float,
    commission_pips: float,
    entry_slippage_pips: float,
    target_risk_usd: float,
    min_lot: float,
    max_lot: float,
    fixed_lot: float,
):
    """Initialize all entry pricing, sizing, quantized lots, and initial tranche SL/TP levels."""
    if pos_dir == 1:
        entry_price = a + (entry_slippage_pips * pip_size)
    else:
        entry_price = b - (entry_slippage_pips * pip_size)

    eff_sl = cur_sl if cur_sl > 5.0 else 5.0
    sl_dist = eff_sl * pip_size
    base_sl_price = (entry_price - pos_dir * (cur_sl * pip_size)) if cur_sl > 0.0 else 0.0
    base_tp_price = (entry_price + pos_dir * (cur_tp * pip_size)) if cur_tp > 0.0 else 0.0
    be_fee_price = entry_price + pos_dir * (commission_pips * pip_size)
    lot_1x = _compute_lot_1x(eff_sl, pip_value, target_risk_usd, min_lot, max_lot, fixed_lot)

    w0 = 1.0
    w1 = 0.0
    w2 = 0.0
    open0 = 1
    open1 = 0
    open2 = 0
    filled0 = 1
    filled1 = 0
    filled2 = 0
    ep0 = entry_price
    ep1 = 0.0
    ep2 = 0.0
    sl0 = base_sl_price
    sl1 = 0.0
    sl2 = 0.0
    tp0 = base_tp_price
    tp1 = 0.0
    tp2 = 0.0
    t2_resting = 0
    limit_px = 0.0

    if arch_idx == 0 or arch_idx == 6 or arch_idx == 8:
        q0, q1, q2 = _quantize_lots_3(lot_1x, 1, w0, w1, w2)
    elif arch_idx == 1:
        w0 = 0.50
        w1 = 0.50
        open1 = 1
        filled1 = 1
        ep1 = entry_price
        sl1 = base_sl_price
        if cur_tp > 0.0:
            tp0 = base_tp_price if (cur_tp * pip_size) < sl_dist else (entry_price + pos_dir * sl_dist)
            tp1 = base_tp_price
        else:
            tp0 = entry_price + pos_dir * sl_dist
            tp1 = entry_price + pos_dir * (2.4 * sl_dist)
        q0, q1, q2 = _quantize_lots_3(lot_1x, 2, w0, w1, w2)
    elif arch_idx == 2:
        w0 = 0.50
        w1 = 0.50
        open1 = 1
        filled1 = 1
        ep1 = entry_price
        sl1 = base_sl_price
        tp0 = entry_price + pos_dir * sl_dist
        tp1 = base_tp_price if cur_tp > 0.0 else (entry_price + pos_dir * (5.0 * sl_dist))
        q0, q1, q2 = _quantize_lots_3(lot_1x, 2, w0, w1, w2)
    elif arch_idx == 3:
        w0 = 0.40
        w1 = 0.35
        w2 = 0.25
        open1 = 1
        open2 = 1
        filled1 = 1
        filled2 = 1
        ep1 = entry_price
        ep2 = entry_price
        sl1 = base_sl_price
        sl2 = base_sl_price
        tp0 = entry_price + pos_dir * (1.0 * sl_dist)
        tp1 = entry_price + pos_dir * (2.0 * sl_dist)
        tp2 = entry_price + pos_dir * (5.0 * sl_dist)
        q0, q1, q2 = _quantize_lots_3(lot_1x, 3, w0, w1, w2)
    elif arch_idx == 4:
        w0 = 0.60
        w1 = 0.40
        open1 = 1
        filled1 = 1
        ep1 = entry_price
        sl1 = base_sl_price
        tp0 = entry_price + pos_dir * (0.75 * sl_dist)
        tp1 = entry_price + pos_dir * (1.75 * sl_dist)
        q0, q1, q2 = _quantize_lots_3(lot_1x, 2, w0, w1, w2)
    elif arch_idx == 5:
        w0 = 0.25
        w1 = 0.75
        open1 = 1
        filled1 = 1
        ep1 = entry_price
        sl1 = base_sl_price
        tp0 = entry_price + pos_dir * (1.0 * sl_dist)
        tp1 = base_tp_price if cur_tp > 0.0 else (entry_price + pos_dir * (6.0 * sl_dist))
        q0, q1, q2 = _quantize_lots_3(lot_1x, 2, w0, w1, w2)
    elif arch_idx == 7:
        w0 = 0.60
        w1 = 0.40
        tp0 = base_tp_price if cur_tp > 0.0 else (entry_price + pos_dir * (2.5 * sl_dist))
        tp1 = tp0
        q0, q1, q2 = _quantize_lots_3(lot_1x, 2, w0, w1, w2)
    else:  # arch_idx == 9
        w0 = 0.50
        w1 = 0.50
        t2_resting = 1
        limit_px = entry_price - pos_dir * (0.35 * sl_dist)
        sl1 = base_sl_price
        tp0 = base_tp_price if cur_tp > 0.0 else (entry_price + pos_dir * (2.0 * sl_dist))
        tp1 = tp0
        q0, q1, q2 = _quantize_lots_3(lot_1x, 2, w0, w1, w2)

    return (
        entry_price, eff_sl, sl_dist, be_fee_price, lot_1x,
        w0, w1, w2, q0, q1, q2,
        open0, open1, open2, filled0, filled1, filled2,
        ep0, ep1, ep2, sl0, sl1, sl2, tp0, tp1, tp2,
        t2_resting, limit_px,
    )


@njit(cache=True)
def _record_parent_trade(
    trades_buffer: np.ndarray,
    trade_count: int,
    max_trades: int,
    arch_idx: int,
    signal_time: np.int64,
    entry_time: np.int64,
    exit_time: np.int64,
    pos_dir: int,
    cur_sl: float,
    cur_tp: float,
    eff_sl: float,
    lot_1x: float,
    pip_size: float,
    pip_value: float,
    commission_pips: float,
    filled0: int,
    filled1: int,
    filled2: int,
    w0: float,
    w1: float,
    w2: float,
    q0: float,
    q1: float,
    q2: float,
    ep0: float,
    ep1: float,
    ep2: float,
    xp0: float,
    xp1: float,
    xp2: float,
    mfe_r: float,
    mae_r: float,
    tp1_hit: int,
    exit_reason: int,
) -> int:
    """Compute weighted pips, R-multiples, quantized R, flags, and append to trades_buffer."""
    weighted_pips = 0.0
    q_pip_sum = 0.0
    tranches_filled = 0
    any_tranche_gt_15 = False

    if filled0 == 1:
        if pos_dir == 1:
            net0 = ((xp0 - ep0) / pip_size) - commission_pips
        else:
            net0 = ((ep0 - xp0) / pip_size) - commission_pips
        weighted_pips += net0 if w0 == 1.0 else (w0 * net0)
        q_pip_sum += q0 * net0
        tranches_filled += 1
        if (net0 / eff_sl) > 1.5:
            any_tranche_gt_15 = True

    if filled1 == 1:
        if pos_dir == 1:
            net1 = ((xp1 - ep1) / pip_size) - commission_pips
        else:
            net1 = ((ep1 - xp1) / pip_size) - commission_pips
        weighted_pips += w1 * net1
        q_pip_sum += q1 * net1
        tranches_filled += 1
        if (net1 / eff_sl) > 1.5:
            any_tranche_gt_15 = True

    if filled2 == 1:
        if pos_dir == 1:
            net2 = ((xp2 - ep2) / pip_size) - commission_pips
        else:
            net2 = ((ep2 - xp2) / pip_size) - commission_pips
        weighted_pips += w2 * net2
        q_pip_sum += q2 * net2
        tranches_filled += 1
        if (net2 / eff_sl) > 1.5:
            any_tranche_gt_15 = True

    pure_sl_r = weighted_pips / eff_sl
    realized_r = (weighted_pips * pip_value * lot_1x) / 75.0
    lot_quantized_r = (q_pip_sum * pip_value) / 75.0
    runner_hit = 1 if (any_tranche_gt_15 or (mfe_r >= 1.5 - 1e-9 and weighted_pips > 0.0)) else 0

    if trade_count < max_trades:
        trades_buffer[trade_count]["arch_idx"] = arch_idx
        trades_buffer[trade_count]["signal_time"] = signal_time
        trades_buffer[trade_count]["entry_time"] = entry_time
        trades_buffer[trade_count]["exit_time"] = exit_time
        trades_buffer[trade_count]["direction"] = pos_dir
        trades_buffer[trade_count]["sl_pips"] = cur_sl
        trades_buffer[trade_count]["tp_pips"] = cur_tp
        trades_buffer[trade_count]["lot_1x"] = lot_1x
        trades_buffer[trade_count]["weighted_pips"] = weighted_pips
        trades_buffer[trade_count]["pure_sl_r"] = pure_sl_r
        trades_buffer[trade_count]["realized_r"] = realized_r
        trades_buffer[trade_count]["lot_quantized_r"] = lot_quantized_r
        trades_buffer[trade_count]["mfe_r"] = np.float32(mfe_r)
        trades_buffer[trade_count]["mae_r"] = np.float32(mae_r)
        trades_buffer[trade_count]["tranches_filled"] = tranches_filled
        trades_buffer[trade_count]["tp1_hit"] = tp1_hit
        trades_buffer[trade_count]["runner_hit"] = runner_hit
        trades_buffer[trade_count]["exit_reason"] = exit_reason
        trade_count += 1
    return trade_count


@njit(cache=True)
def run_payoff_engine_signals(
    timestamps: np.ndarray,
    bids: np.ndarray,
    asks: np.ndarray,
    signals: np.ndarray,
    sl_pips_arr: np.ndarray,
    tp_pips_arr: np.ndarray,
    pip_size: float,
    pip_value: float,
    arch_idx: int,
    use_slippage: bool,
    close_at_end: bool,
    trades_buffer: np.ndarray,
    commission_pips: float = 0.0,
    entry_slippage_pips: float = 0.0,
    signal_timestamps: np.ndarray = np.empty(0, dtype=np.int64),
    min_entry_timestamp: np.int64 = 0,
    enforce_subsequent_tick: bool = False,
    target_risk_usd: float = 75.0,
    min_lot: float = 0.04,
    max_lot: float = 0.50,
    fixed_lot: float = 0.20,
    is_weekend_cut: bool = True,
) -> int:
    """
    Numba JIT tick-exact multi-tranche / payoff-distribution matching loop.
    Supports ARCH_00..ARCH_09 with bit-for-bit run_matching_loop_signals parity on ARCH_00.
    """
    n = len(timestamps)
    max_trades = len(trades_buffer)
    trade_count = 0

    pos_dir = 0
    entry_time = np.int64(0)
    signal_time = np.int64(0)
    entry_price = 0.0
    cur_sl = 0.0
    cur_tp = 0.0
    eff_sl = 5.0
    sl_dist = 0.0
    be_fee_price = 0.0
    lot_1x = 0.0

    w0 = 0.0
    w1 = 0.0
    w2 = 0.0
    q0 = 0.0
    q1 = 0.0
    q2 = 0.0
    open0 = 0
    open1 = 0
    open2 = 0
    filled0 = 0
    filled1 = 0
    filled2 = 0
    ep0 = 0.0
    ep1 = 0.0
    ep2 = 0.0
    sl0 = 0.0
    sl1 = 0.0
    sl2 = 0.0
    tp0 = 0.0
    tp1 = 0.0
    tp2 = 0.0
    xp0 = 0.0
    xp1 = 0.0
    xp2 = 0.0

    mfe_r = 0.0
    mae_r = 0.0
    mfe_price = 0.0
    tp1_hit = 0
    tp2_hit = 0
    is_runner_active = 0
    t2_resting = 0
    limit_px = 0.0
    pyramid_done = 0

    pending_dir = 0
    pending_sig_time = np.int64(0)
    pending_sl_pips = 0.0
    pending_tp_pips = 0.0

    has_sig_ts = len(signal_timestamps) == n

    for i in range(n):
        ts = timestamps[i]
        b = bids[i]
        a = asks[i]

        # 0. Execute pending orders waiting for a subsequent executable tick
        if pending_dir != 0:
            if ts > pending_sig_time and ts >= min_entry_timestamp:
                pos_dir = pending_dir
                signal_time = pending_sig_time
                entry_time = ts
                cur_sl = pending_sl_pips
                cur_tp = pending_tp_pips
                pending_dir = 0
                (
                    entry_price, eff_sl, sl_dist, be_fee_price, lot_1x,
                    w0, w1, w2, q0, q1, q2,
                    open0, open1, open2, filled0, filled1, filled2,
                    ep0, ep1, ep2, sl0, sl1, sl2, tp0, tp1, tp2,
                    t2_resting, limit_px,
                ) = _init_position_state(
                    arch_idx, pos_dir, b, a, cur_sl, cur_tp,
                    pip_size, pip_value, commission_pips, entry_slippage_pips,
                    target_risk_usd, min_lot, max_lot, fixed_lot,
                )
                xp0 = 0.0
                xp1 = 0.0
                xp2 = 0.0
                mfe_r = 0.0
                mae_r = 0.0
                mfe_price = entry_price
                tp1_hit = 0
                tp2_hit = 0
                is_runner_active = 0
                pyramid_done = 0

        # 1. Manage open position against current tick Bid/Ask
        if pos_dir != 0:
            mark_px = b if pos_dir == 1 else a

            if arch_idx == 0:
                sl_hit, sl_xp = _check_sl_hit(pos_dir, b, a, sl0, use_slippage)
                if sl_hit:
                    xp0 = sl_xp
                    ex_r = ((xp0 - entry_price) * pos_dir) / sl_dist
                    if ex_r > mfe_r:
                        mfe_r = ex_r
                    if ex_r < mae_r:
                        mae_r = ex_r
                    trade_count = _record_parent_trade(
                        trades_buffer, trade_count, max_trades, arch_idx,
                        signal_time, entry_time, ts, pos_dir, cur_sl, cur_tp, eff_sl, lot_1x,
                        pip_size, pip_value, commission_pips,
                        1, 0, 0, w0, 0.0, 0.0, q0, 0.0, 0.0,
                        ep0, 0.0, 0.0, xp0, 0.0, 0.0, mfe_r, mae_r, 0, EXIT_REASON_SL,
                    )
                    pos_dir = 0
                else:
                    tp_hit, tp_xp = _check_tp_hit(pos_dir, b, a, tp0, use_slippage)
                    if tp_hit:
                        xp0 = tp_xp
                        ex_r = ((xp0 - entry_price) * pos_dir) / sl_dist
                        if ex_r > mfe_r:
                            mfe_r = ex_r
                        if ex_r < mae_r:
                            mae_r = ex_r
                        trade_count = _record_parent_trade(
                            trades_buffer, trade_count, max_trades, arch_idx,
                            signal_time, entry_time, ts, pos_dir, cur_sl, cur_tp, eff_sl, lot_1x,
                            pip_size, pip_value, commission_pips,
                            1, 0, 0, w0, 0.0, 0.0, q0, 0.0, 0.0,
                            ep0, 0.0, 0.0, xp0, 0.0, 0.0, mfe_r, mae_r, 1, EXIT_REASON_TP,
                        )
                        pos_dir = 0
                    else:
                        cur_r = ((mark_px - entry_price) * pos_dir) / sl_dist
                        if cur_r > mfe_r:
                            mfe_r = cur_r
                            mfe_price = mark_px
                        if cur_r < mae_r:
                            mae_r = cur_r

            else:
                # 1A. Check active SL hits against current SL levels
                if open0 == 1:
                    hit0, hx0 = _check_sl_hit(pos_dir, b, a, sl0, use_slippage)
                    if hit0:
                        xp0 = hx0
                        open0 = 0
                        ex_r = ((xp0 - entry_price) * pos_dir) / sl_dist
                        if ex_r > mfe_r:
                            mfe_r = ex_r
                        if ex_r < mae_r:
                            mae_r = ex_r
                        if arch_idx == 9 and t2_resting == 1:
                            t2_resting = 0
                if open1 == 1:
                    hit1, hx1 = _check_sl_hit(pos_dir, b, a, sl1, use_slippage)
                    if hit1:
                        xp1 = hx1
                        open1 = 0
                        ex_r = ((xp1 - entry_price) * pos_dir) / sl_dist
                        if ex_r > mfe_r:
                            mfe_r = ex_r
                        if ex_r < mae_r:
                            mae_r = ex_r
                if open2 == 1:
                    hit2, hx2 = _check_sl_hit(pos_dir, b, a, sl2, use_slippage)
                    if hit2:
                        xp2 = hx2
                        open2 = 0
                        ex_r = ((xp2 - entry_price) * pos_dir) / sl_dist
                        if ex_r > mfe_r:
                            mfe_r = ex_r
                        if ex_r < mae_r:
                            mae_r = ex_r

                if open0 == 0 and open1 == 0 and open2 == 0:
                    net_est = 0.0
                    if filled0 == 1:
                        n0_est = (((xp0 - ep0) / pip_size) - commission_pips) if pos_dir == 1 else (((ep0 - xp0) / pip_size) - commission_pips)
                        net_est += w0 * n0_est
                    if filled1 == 1:
                        n1_est = (((xp1 - ep1) / pip_size) - commission_pips) if pos_dir == 1 else (((ep1 - xp1) / pip_size) - commission_pips)
                        net_est += w1 * n1_est
                    if filled2 == 1:
                        n2_est = (((xp2 - ep2) / pip_size) - commission_pips) if pos_dir == 1 else (((ep2 - xp2) / pip_size) - commission_pips)
                        net_est += w2 * n2_est
                    final_reason = EXIT_REASON_TRAIL_BE if net_est >= -1e-9 else EXIT_REASON_SL
                    trade_count = _record_parent_trade(
                        trades_buffer, trade_count, max_trades, arch_idx,
                        signal_time, entry_time, ts, pos_dir, cur_sl, cur_tp, eff_sl, lot_1x,
                        pip_size, pip_value, commission_pips,
                        filled0, filled1, filled2, w0, w1, w2, q0, q1, q2,
                        ep0, ep1, ep2, xp0, xp1, xp2, mfe_r, mae_r, tp1_hit, final_reason,
                    )
                    pos_dir = 0

                else:
                    # 1B. Check TP hits (in tranche order so TP1/TP2 extend/lock remaining tranches)
                    if open0 == 1:
                        hit0, tx0 = _check_tp_hit(pos_dir, b, a, tp0, use_slippage)
                        if hit0:
                            xp0 = tx0
                            open0 = 0
                            ex_r = ((xp0 - entry_price) * pos_dir) / sl_dist
                            if ex_r > mfe_r:
                                mfe_r = ex_r
                            if ex_r < mae_r:
                                mae_r = ex_r

                            if arch_idx in (1, 2, 3, 4, 5, 6, 8, 9):
                                tp1_hit = 1
                            if arch_idx == 9 and t2_resting == 1:
                                t2_resting = 0

                            if arch_idx == 1 and open1 == 1:
                                sl1 = _tighten_sl(pos_dir, sl1, be_fee_price)
                            elif arch_idx == 2 and open1 == 1:
                                sl1 = _tighten_sl(pos_dir, sl1, be_fee_price)
                                tp1 = entry_price + pos_dir * (5.0 * sl_dist)
                            elif arch_idx == 3:
                                if open1 == 1:
                                    sl1 = _tighten_sl(pos_dir, sl1, be_fee_price)
                                if open2 == 1:
                                    sl2 = _tighten_sl(pos_dir, sl2, be_fee_price)
                            elif arch_idx == 4 and open1 == 1:
                                sl1 = _tighten_sl(pos_dir, sl1, be_fee_price)
                            elif arch_idx == 5 and open1 == 1:
                                sl1 = _tighten_sl(pos_dir, sl1, entry_price + pos_dir * (0.25 * sl_dist))
                                tp1 = entry_price + pos_dir * (6.0 * sl_dist)
                                is_runner_active = 1

                    if open1 == 1:
                        hit1, tx1 = _check_tp_hit(pos_dir, b, a, tp1, use_slippage)
                        if hit1:
                            xp1 = tx1
                            open1 = 0
                            ex_r = ((xp1 - entry_price) * pos_dir) / sl_dist
                            if ex_r > mfe_r:
                                mfe_r = ex_r
                            if ex_r < mae_r:
                                mae_r = ex_r
                            if arch_idx == 3 and open2 == 1:
                                tp2_hit = 1
                                sl2 = _tighten_sl(pos_dir, sl2, entry_price + pos_dir * (1.0 * sl_dist))

                    if open2 == 1:
                        hit2, tx2 = _check_tp_hit(pos_dir, b, a, tp2, use_slippage)
                        if hit2:
                            xp2 = tx2
                            open2 = 0
                            ex_r = ((xp2 - entry_price) * pos_dir) / sl_dist
                            if ex_r > mfe_r:
                                mfe_r = ex_r
                            if ex_r < mae_r:
                                mae_r = ex_r

                    if open0 == 0 and open1 == 0 and open2 == 0:
                        trade_count = _record_parent_trade(
                            trades_buffer, trade_count, max_trades, arch_idx,
                            signal_time, entry_time, ts, pos_dir, cur_sl, cur_tp, eff_sl, lot_1x,
                            pip_size, pip_value, commission_pips,
                            filled0, filled1, filled2, w0, w1, w2, q0, q1, q2,
                            ep0, ep1, ep2, xp0, xp1, xp2, mfe_r, mae_r, tp1_hit, EXIT_REASON_TP,
                        )
                        pos_dir = 0

                    else:
                        # 1C. Update MFE / MAE, ratchets, trailing SL, time/weekend cut, stall cut, pyramid, limit
                        cur_r = ((mark_px - entry_price) * pos_dir) / sl_dist
                        if cur_r > mfe_r:
                            mfe_r = cur_r
                            mfe_price = mark_px
                        if cur_r < mae_r:
                            mae_r = cur_r

                        if arch_idx == 2:
                            if tp1_hit == 1 and open1 == 1:
                                sl1 = _tighten_sl(pos_dir, sl1, mfe_price - pos_dir * (0.85 * sl_dist))

                        elif arch_idx == 3:
                            if tp2_hit == 1 and open2 == 1:
                                sl2 = _tighten_sl(pos_dir, sl2, mfe_price - pos_dir * (1.0 * sl_dist))

                        elif arch_idx == 4:
                            if mfe_r >= 0.50 - 1e-9:
                                r_50 = entry_price - pos_dir * (0.50 * sl_dist)
                                if open0 == 1:
                                    sl0 = _tighten_sl(pos_dir, sl0, r_50)
                                if open1 == 1:
                                    sl1 = _tighten_sl(pos_dir, sl1, r_50)
                            if mfe_r >= 1.25 - 1e-9 and open1 == 1:
                                sl1 = _tighten_sl(pos_dir, sl1, mfe_price - pos_dir * (0.65 * sl_dist))

                        elif arch_idx == 5:
                            if mfe_r >= 0.75 - 1e-9 and open1 == 1:
                                sl1 = _tighten_sl(pos_dir, sl1, be_fee_price)
                            if tp1_hit == 1 and open1 == 1:
                                trail_mult = 0.75 if (mfe_r >= 2.0 - 1e-9) else 0.90
                                sl1 = _tighten_sl(pos_dir, sl1, mfe_price - pos_dir * (trail_mult * sl_dist))

                            if is_runner_active == 1 and open1 == 1:
                                if (ts - entry_time) >= AUTOTRAIL_MAX_HOLD_MS or (is_weekend_cut and _is_friday_cut_utc(ts)):
                                    xp1 = mark_px
                                    open1 = 0
                                    trade_count = _record_parent_trade(
                                        trades_buffer, trade_count, max_trades, arch_idx,
                                        signal_time, entry_time, ts, pos_dir, cur_sl, cur_tp, eff_sl, lot_1x,
                                        pip_size, pip_value, commission_pips,
                                        filled0, filled1, filled2, w0, w1, w2, q0, q1, q2,
                                        ep0, ep1, ep2, xp0, xp1, xp2, mfe_r, mae_r, tp1_hit, EXIT_REASON_TIME,
                                    )
                                    pos_dir = 0

                        elif arch_idx == 6:
                            if mfe_r >= 0.50 - 1e-9:
                                sl0 = _tighten_sl(pos_dir, sl0, entry_price - pos_dir * (0.35 * sl_dist))
                            if mfe_r >= 0.80 - 1e-9:
                                sl0 = _tighten_sl(pos_dir, sl0, be_fee_price)
                            if (ts - entry_time) >= STALL_CUT_MS and mfe_r < (0.25 - 1e-9) and cur_r <= (-0.50 + 1e-9):
                                xp0 = mark_px
                                open0 = 0
                                trade_count = _record_parent_trade(
                                    trades_buffer, trade_count, max_trades, arch_idx,
                                    signal_time, entry_time, ts, pos_dir, cur_sl, cur_tp, eff_sl, lot_1x,
                                    pip_size, pip_value, commission_pips,
                                    filled0, 0, 0, w0, 0.0, 0.0, q0, 0.0, 0.0,
                                    ep0, 0.0, 0.0, xp0, 0.0, 0.0, mfe_r, mae_r, tp1_hit, EXIT_REASON_STALL,
                                )
                                pos_dir = 0

                        elif arch_idx == 7:
                            if pyramid_done == 0 and open0 == 1 and cur_r >= (1.0 - 1e-9):
                                sl0 = _tighten_sl(pos_dir, sl0, entry_price + pos_dir * (0.35 * sl_dist))
                                t2_ep = (a + entry_slippage_pips * pip_size) if pos_dir == 1 else (b - entry_slippage_pips * pip_size)
                                can_open_t2 = (tp0 <= 0.0) or (pos_dir == 1 and t2_ep < tp0 - 1e-9) or (pos_dir == -1 and t2_ep > tp0 + 1e-9)
                                if can_open_t2:
                                    ep1 = t2_ep
                                    sl1 = ep1 - pos_dir * (0.50 * sl_dist)
                                    tp1 = tp0
                                    open1 = 1
                                    filled1 = 1
                                pyramid_done = 1
                                tp1_hit = 1
                            if mfe_r >= 2.0 - 1e-9:
                                trail_px = mfe_price - pos_dir * (0.75 * sl_dist)
                                if open0 == 1:
                                    sl0 = _tighten_sl(pos_dir, sl0, trail_px)
                                if open1 == 1:
                                    sl1 = _tighten_sl(pos_dir, sl1, trail_px)

                        elif arch_idx == 8:
                            if mfe_r >= 0.75 - 1e-9:
                                sl0 = _tighten_sl(pos_dir, sl0, entry_price - pos_dir * (0.25 * sl_dist))
                            if mfe_r >= 1.10 - 1e-9:
                                sl0 = _tighten_sl(pos_dir, sl0, be_fee_price)
                            if mfe_r >= 1.60 - 1e-9:
                                sl0 = _tighten_sl(pos_dir, sl0, entry_price + pos_dir * (0.75 * sl_dist))
                            if mfe_r >= 2.20 - 1e-9:
                                sl0 = _tighten_sl(pos_dir, sl0, entry_price + pos_dir * (1.35 * sl_dist))
                            if mfe_r >= 2.50 - 1e-9:
                                sl0 = _tighten_sl(pos_dir, sl0, mfe_price - pos_dir * (0.85 * sl_dist))

                        elif arch_idx == 9:
                            if t2_resting == 1 and mfe_r >= (0.75 - 1e-9):
                                t2_resting = 0
                            if mfe_r >= (1.0 - 1e-9) and open0 == 1:
                                sl0 = _tighten_sl(pos_dir, sl0, be_fee_price)
                            if t2_resting == 1 and ts > entry_time:
                                if (pos_dir == 1 and a <= limit_px + 1e-9) or (pos_dir == -1 and b >= limit_px - 1e-9):
                                    ep1 = limit_px
                                    open1 = 1
                                    filled1 = 1
                                    t2_resting = 0

        # 2. Invoke Strategy Signal (Hold / Long / Short / Force Exit)
        sig = signals[i]
        if sig != 0:
            sig_ts = signal_timestamps[i] if has_sig_ts else ts
            if sig_ts < min_entry_timestamp and sig != SIGNAL_FORCE_EXIT:
                sig = 0

        if sig != 0:
            if pos_dir != 0:
                if sig == SIGNAL_FORCE_EXIT:
                    # ARCH_05 CRITICAL RULE: once T2 SL >= +0.25R, ignore soft SIGNAL_FORCE_EXIT
                    if not (arch_idx == 5 and is_runner_active == 1):
                        exit_px = b if pos_dir == 1 else a
                        if open0 == 1:
                            xp0 = exit_px
                            open0 = 0
                        if open1 == 1:
                            xp1 = exit_px
                            open1 = 0
                        if open2 == 1:
                            xp2 = exit_px
                            open2 = 0
                        t2_resting = 0
                        trade_count = _record_parent_trade(
                            trades_buffer, trade_count, max_trades, arch_idx,
                            signal_time, entry_time, ts, pos_dir, cur_sl, cur_tp, eff_sl, lot_1x,
                            pip_size, pip_value, commission_pips,
                            filled0, filled1, filled2, w0, w1, w2, q0, q1, q2,
                            ep0, ep1, ep2, xp0, xp1, xp2, mfe_r, mae_r, tp1_hit, EXIT_REASON_SIGNAL,
                        )
                        pos_dir = 0

                elif (sig == SIGNAL_SHORT and pos_dir == 1) or (sig == SIGNAL_LONG and pos_dir == -1):
                    exit_px = b if pos_dir == 1 else a
                    if open0 == 1:
                        xp0 = exit_px
                        open0 = 0
                    if open1 == 1:
                        xp1 = exit_px
                        open1 = 0
                    if open2 == 1:
                        xp2 = exit_px
                        open2 = 0
                    t2_resting = 0
                    trade_count = _record_parent_trade(
                        trades_buffer, trade_count, max_trades, arch_idx,
                        signal_time, entry_time, ts, pos_dir, cur_sl, cur_tp, eff_sl, lot_1x,
                        pip_size, pip_value, commission_pips,
                        filled0, filled1, filled2, w0, w1, w2, q0, q1, q2,
                        ep0, ep1, ep2, xp0, xp1, xp2, mfe_r, mae_r, tp1_hit, EXIT_REASON_SIGNAL,
                    )
                    pos_dir = 0

                    can_fill_now = (not enforce_subsequent_tick) and ((not has_sig_ts) or (ts > sig_ts)) and (ts >= min_entry_timestamp)
                    if can_fill_now:
                        pos_dir = -1 if sig == SIGNAL_SHORT else 1
                        signal_time = sig_ts
                        entry_time = ts
                        cur_sl = sl_pips_arr[i]
                        cur_tp = tp_pips_arr[i]
                        (
                            entry_price, eff_sl, sl_dist, be_fee_price, lot_1x,
                            w0, w1, w2, q0, q1, q2,
                            open0, open1, open2, filled0, filled1, filled2,
                            ep0, ep1, ep2, sl0, sl1, sl2, tp0, tp1, tp2,
                            t2_resting, limit_px,
                        ) = _init_position_state(
                            arch_idx, pos_dir, b, a, cur_sl, cur_tp,
                            pip_size, pip_value, commission_pips, entry_slippage_pips,
                            target_risk_usd, min_lot, max_lot, fixed_lot,
                        )
                        xp0 = 0.0
                        xp1 = 0.0
                        xp2 = 0.0
                        mfe_r = 0.0
                        mae_r = 0.0
                        mfe_price = entry_price
                        tp1_hit = 0
                        tp2_hit = 0
                        is_runner_active = 0
                        pyramid_done = 0
                    else:
                        pending_dir = -1 if sig == SIGNAL_SHORT else 1
                        pending_sig_time = sig_ts
                        pending_sl_pips = sl_pips_arr[i]
                        pending_tp_pips = tp_pips_arr[i]

            elif pos_dir == 0 and pending_dir == 0:
                if sig == SIGNAL_LONG or sig == SIGNAL_SHORT:
                    can_fill_now = (not enforce_subsequent_tick) and ((not has_sig_ts) or (ts > sig_ts)) and (ts >= min_entry_timestamp)
                    if can_fill_now:
                        pos_dir = 1 if sig == SIGNAL_LONG else -1
                        signal_time = sig_ts
                        entry_time = ts
                        cur_sl = sl_pips_arr[i]
                        cur_tp = tp_pips_arr[i]
                        (
                            entry_price, eff_sl, sl_dist, be_fee_price, lot_1x,
                            w0, w1, w2, q0, q1, q2,
                            open0, open1, open2, filled0, filled1, filled2,
                            ep0, ep1, ep2, sl0, sl1, sl2, tp0, tp1, tp2,
                            t2_resting, limit_px,
                        ) = _init_position_state(
                            arch_idx, pos_dir, b, a, cur_sl, cur_tp,
                            pip_size, pip_value, commission_pips, entry_slippage_pips,
                            target_risk_usd, min_lot, max_lot, fixed_lot,
                        )
                        xp0 = 0.0
                        xp1 = 0.0
                        xp2 = 0.0
                        mfe_r = 0.0
                        mae_r = 0.0
                        mfe_price = entry_price
                        tp1_hit = 0
                        tp2_hit = 0
                        is_runner_active = 0
                        pyramid_done = 0
                    else:
                        pending_dir = sig
                        pending_sig_time = sig_ts
                        pending_sl_pips = sl_pips_arr[i]
                        pending_tp_pips = tp_pips_arr[i]

    # 3. Clean close-out at dataset end if configured
    if close_at_end and pos_dir != 0 and n > 0:
        last_ts = timestamps[n - 1]
        end_px = bids[n - 1] if pos_dir == 1 else asks[n - 1]
        if open0 == 1:
            xp0 = end_px
        if open1 == 1:
            xp1 = end_px
        if open2 == 1:
            xp2 = end_px
        t2_resting = 0
        trade_count = _record_parent_trade(
            trades_buffer, trade_count, max_trades, arch_idx,
            signal_time, entry_time, last_ts, pos_dir, cur_sl, cur_tp, eff_sl, lot_1x,
            pip_size, pip_value, commission_pips,
            filled0, filled1, filled2, w0, w1, w2, q0, q1, q2,
            ep0, ep1, ep2, xp0, xp1, xp2, mfe_r, mae_r, tp1_hit, EXIT_REASON_SIGNAL,
        )

    return trade_count


def _prepare_engine_arrays(
    ticks: np.ndarray,
    signals: np.ndarray,
    pip_size: float,
    sl_pips: Any,
    tp_pips: Any,
    spread_pips: Optional[float],
    signal_timestamps: Optional[np.ndarray],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Normalize tick, signal, SL/TP, and timestamp arrays once for single or multi-arch sweeps."""
    n = len(ticks)
    timestamps = np.ascontiguousarray(ticks["timestamp"], dtype=np.int64)
    if spread_pips is not None and spread_pips > 0.0:
        spread_val = float(spread_pips) * float(pip_size)
        mid = 0.5 * (ticks["bid"] + ticks["ask"])
        bids = np.ascontiguousarray(mid - 0.5 * spread_val, dtype=np.float64)
        asks = np.ascontiguousarray(mid + 0.5 * spread_val, dtype=np.float64)
    else:
        bids = np.ascontiguousarray(ticks["bid"], dtype=np.float64)
        asks = np.ascontiguousarray(ticks["ask"], dtype=np.float64)

    sig_arr = np.ascontiguousarray(signals, dtype=np.int8)
    if isinstance(sl_pips, np.ndarray) and len(sl_pips) == n:
        sl_pips_arr = np.ascontiguousarray(sl_pips, dtype=np.float64)
    else:
        sl_pips_arr = np.full(n, float(sl_pips), dtype=np.float64)

    if isinstance(tp_pips, np.ndarray) and len(tp_pips) == n:
        tp_pips_arr = np.ascontiguousarray(tp_pips, dtype=np.float64)
    else:
        tp_pips_arr = np.full(n, float(tp_pips), dtype=np.float64)

    if signal_timestamps is not None and len(signal_timestamps) == n:
        sig_ts_arr = np.ascontiguousarray(signal_timestamps, dtype=np.int64)
    else:
        sig_ts_arr = np.empty(0, dtype=np.int64)

    n_entry_sigs = int(np.count_nonzero((sig_arr == SIGNAL_LONG) | (sig_arr == SIGNAL_SHORT)))
    return timestamps, bids, asks, sig_arr, sl_pips_arr, tp_pips_arr, sig_ts_arr, n_entry_sigs


def run_payoff_engine(
    ticks: np.ndarray,
    signals: np.ndarray,
    arch: Union[int, str] = 0,
    pip_size: float = 0.0001,
    pip_value: float = 10.0,
    sl_pips: Any = 20.0,
    tp_pips: Any = 40.0,
    use_slippage: bool = True,
    close_at_end: bool = True,
    max_trades: Optional[int] = None,
    commission_pips: float = DEFAULT_COMMISSION_PIPS,
    entry_slippage_pips: float = DEFAULT_ENTRY_SLIPPAGE_PIPS,
    spread_pips: Optional[float] = None,
    signal_timestamps: Optional[np.ndarray] = None,
    min_entry_timestamp: int = 0,
    enforce_subsequent_tick: bool = False,
    target_risk_usd: float = 75.0,
    min_lot: float = 0.04,
    max_lot: float = 0.50,
    fixed_lot: float = 0.20,
    sizing_mode: str = "atr_norm",
    is_weekend_cut: bool = True,
) -> np.ndarray:
    """
    Python wrapper running a single payoff architecture (ARCH_00..ARCH_09)
    and returning a contiguous PAYOFF_PARENT_DTYPE structured array.
    """
    arch_idx = resolve_arch_idx(arch)
    if len(ticks) == 0:
        return np.empty(0, dtype=PAYOFF_PARENT_DTYPE)

    timestamps, bids, asks, sig_arr, sl_pips_arr, tp_pips_arr, sig_ts_arr, n_entry_sigs = _prepare_engine_arrays(
        ticks, signals, pip_size, sl_pips, tp_pips, spread_pips, signal_timestamps
    )
    if n_entry_sigs == 0:
        return np.empty(0, dtype=PAYOFF_PARENT_DTYPE)

    cap = int(max_trades) if max_trades is not None else (n_entry_sigs + 4)
    trades_buffer = np.zeros(cap, dtype=PAYOFF_PARENT_DTYPE)
    eff_risk = float(target_risk_usd) if str(sizing_mode or "").strip().lower() == "atr_norm" else 0.0

    count = run_payoff_engine_signals(
        timestamps=timestamps,
        bids=bids,
        asks=asks,
        signals=sig_arr,
        sl_pips_arr=sl_pips_arr,
        tp_pips_arr=tp_pips_arr,
        pip_size=float(pip_size),
        pip_value=float(pip_value),
        arch_idx=int(arch_idx),
        use_slippage=bool(use_slippage),
        close_at_end=bool(close_at_end),
        trades_buffer=trades_buffer,
        commission_pips=float(commission_pips),
        entry_slippage_pips=float(entry_slippage_pips),
        signal_timestamps=sig_ts_arr,
        min_entry_timestamp=np.int64(min_entry_timestamp),
        enforce_subsequent_tick=bool(enforce_subsequent_tick),
        target_risk_usd=eff_risk,
        min_lot=float(min_lot),
        max_lot=float(max_lot),
        fixed_lot=float(fixed_lot),
        is_weekend_cut=bool(is_weekend_cut),
    )
    return trades_buffer[:count].copy()


def run_all_payoff_architectures(
    ticks: np.ndarray,
    signals: np.ndarray,
    pip_size: float = 0.0001,
    pip_value: float = 10.0,
    sl_pips: Any = 20.0,
    tp_pips: Any = 40.0,
    use_slippage: bool = True,
    close_at_end: bool = True,
    max_trades_per_arch: Optional[int] = None,
    commission_pips: float = DEFAULT_COMMISSION_PIPS,
    entry_slippage_pips: float = DEFAULT_ENTRY_SLIPPAGE_PIPS,
    spread_pips: Optional[float] = None,
    signal_timestamps: Optional[np.ndarray] = None,
    min_entry_timestamp: int = 0,
    enforce_subsequent_tick: bool = False,
    target_risk_usd: float = 75.0,
    min_lot: float = 0.04,
    max_lot: float = 0.50,
    fixed_lot: float = 0.20,
    sizing_mode: str = "atr_norm",
    is_weekend_cut: bool = True,
    arch_indices: Optional[Sequence[int]] = None,
) -> Tuple[np.ndarray, int]:
    """
    Execute a single pre-computed signal stream across all 10 payoff architectures
    (or an optional subset) and return `(concatenated_trades, total_count)`.
    """
    indices = tuple(range(len(ARCH_NAMES))) if arch_indices is None else tuple(resolve_arch_idx(a) for a in arch_indices)
    if len(ticks) == 0 or not indices:
        return np.empty(0, dtype=PAYOFF_PARENT_DTYPE), 0

    timestamps, bids, asks, sig_arr, sl_pips_arr, tp_pips_arr, sig_ts_arr, n_entry_sigs = _prepare_engine_arrays(
        ticks, signals, pip_size, sl_pips, tp_pips, spread_pips, signal_timestamps
    )
    if n_entry_sigs == 0:
        return np.empty(0, dtype=PAYOFF_PARENT_DTYPE), 0

    cap = int(max_trades_per_arch) if max_trades_per_arch is not None else (n_entry_sigs + 4)
    buf = np.zeros(cap, dtype=PAYOFF_PARENT_DTYPE)
    eff_risk = float(target_risk_usd) if str(sizing_mode or "").strip().lower() == "atr_norm" else 0.0

    chunks = []
    total = 0
    for a_idx in indices:
        cnt = run_payoff_engine_signals(
            timestamps=timestamps,
            bids=bids,
            asks=asks,
            signals=sig_arr,
            sl_pips_arr=sl_pips_arr,
            tp_pips_arr=tp_pips_arr,
            pip_size=float(pip_size),
            pip_value=float(pip_value),
            arch_idx=int(a_idx),
            use_slippage=bool(use_slippage),
            close_at_end=bool(close_at_end),
            trades_buffer=buf,
            commission_pips=float(commission_pips),
            entry_slippage_pips=float(entry_slippage_pips),
            signal_timestamps=sig_ts_arr,
            min_entry_timestamp=np.int64(min_entry_timestamp),
            enforce_subsequent_tick=bool(enforce_subsequent_tick),
            target_risk_usd=eff_risk,
            min_lot=float(min_lot),
            max_lot=float(max_lot),
            fixed_lot=float(fixed_lot),
            is_weekend_cut=bool(is_weekend_cut),
        )
        if cnt > 0:
            chunks.append(buf[:cnt].copy())
            total += int(cnt)

    if total == 0:
        return np.empty(0, dtype=PAYOFF_PARENT_DTYPE), 0
    out = chunks[0] if len(chunks) == 1 else np.concatenate(chunks)
    return out, total


# ==============================================================================
# Self-Test Suites (4 Deterministic Validation Suites)
# ==============================================================================
def _make_ticks(
    ts_list: Sequence[int],
    bid_list: Sequence[float],
    spread_pips: Union[float, Sequence[float]] = 1.0,
    pip_size: float = 0.0001,
) -> np.ndarray:
    n = len(ts_list)
    ticks = np.zeros(n, dtype=TICK_DTYPE)
    ticks["timestamp"] = np.asarray(ts_list, dtype=np.int64)
    bids = np.asarray(bid_list, dtype=np.float64)
    sp = np.asarray(spread_pips, dtype=np.float64) if isinstance(spread_pips, (list, tuple, np.ndarray)) else np.full(n, float(spread_pips), dtype=np.float64)
    ticks["bid"] = bids
    ticks["ask"] = bids + sp * pip_size
    return ticks


def _run_suite_1_arch00_parity() -> None:
    from tick_engine.core.engine import run_matching_loop

    ps = 0.0001
    pv = 10.0
    base_ts = 1_704_067_200_000  # 2024-01-01 00:00:00 UTC

    n = 40
    ts = [base_ts + k * 60_000 for k in range(n)]
    bids = [
        1.1000, 1.1002, 1.1005, 1.1012, 1.1025, 1.1020,  # 0..5 (0-1 warmup; 2->3 Long TP +20p)
        1.1015, 1.1010, 1.1022, 1.1036, 1.1028, 1.1015,  # 6..11 (Short entry at 7, SL gap at 9)
        1.1015, 1.1018, 1.1021, 1.1019, 1.1010, 1.1005,  # 12..17 (Long entry, FORCE_EXIT at 15)
        1.1005, 1.1008, 1.1012, 1.1006, 1.0998, 1.0990,  # 18..23 (Long -> Short reversal at 20 -> Short -> Long at 23)
        1.0995, 1.1001, 1.1008, 1.1004, 1.1002, 1.1000,  # 24..29 (spread gate wide at 25 -> blocked)
        1.1000, 1.1003, 1.1006, 1.1004, 1.1001, 1.1005, 1.1008, 1.1010, 1.1011, 1.1012,
    ]
    spreads = [1.0] * n
    spreads[25] = 8.0
    ticks = _make_ticks(ts, bids, spreads, ps)

    sigs = np.zeros(n, dtype=np.int8)
    sl_a = np.full(n, 15.0, dtype=np.float64)
    tp_a = np.full(n, 20.0, dtype=np.float64)
    sigs[0] = SIGNAL_LONG          # before min_entry_timestamp -> ignored
    sigs[2] = SIGNAL_LONG          # fills at 3, TP at 4
    sigs[6] = SIGNAL_SHORT         # fills at 7, SL gap at 9
    sigs[12] = SIGNAL_LONG         # fills at 13
    sigs[15] = SIGNAL_FORCE_EXIT   # closes Long at 15
    sigs[18] = SIGNAL_LONG         # fills at 19
    sigs[20] = SIGNAL_SHORT        # reversal -> closes Long at 20, opens Short
    sigs[23] = SIGNAL_LONG         # reversal -> closes Short at 23, opens Long
    if (ticks["ask"][25] - ticks["bid"][25]) / ps <= 2.4:
        sigs[25] = SIGNAL_SHORT
    sigs[30] = SIGNAL_SHORT        # reversal at 30, stays open until end

    min_ts = ts[2]
    sig_ts = ticks["timestamp"].copy()

    for use_slip in (True, False):
        for enf_sub in (True, False):
            for close_end in (True, False):
                for spr in (None, 1.6):
                    for pass_sig_ts in (None, sig_ts):
                        ref = run_matching_loop(
                            ticks=ticks,
                            signals=sigs,
                            pip_size=ps,
                            sl_pips=sl_a,
                            tp_pips=tp_a,
                            use_slippage=use_slip,
                            close_at_end=close_end,
                            commission_pips=0.40,
                            entry_slippage_pips=0.20,
                            spread_pips=spr,
                            signal_timestamps=pass_sig_ts,
                            min_entry_timestamp=min_ts,
                            enforce_subsequent_tick=enf_sub,
                        )
                        got = run_payoff_engine(
                            ticks=ticks,
                            signals=sigs,
                            arch="ARCH_00_BASELINE",
                            pip_size=ps,
                            pip_value=pv,
                            sl_pips=sl_a,
                            tp_pips=tp_a,
                            use_slippage=use_slip,
                            close_at_end=close_end,
                            commission_pips=0.40,
                            entry_slippage_pips=0.20,
                            spread_pips=spr,
                            signal_timestamps=pass_sig_ts,
                            min_entry_timestamp=min_ts,
                            enforce_subsequent_tick=enf_sub,
                            target_risk_usd=75.0,
                            min_lot=0.04,
                            max_lot=0.50,
                        )
                        assert len(got) == len(ref) and len(got) > 0, (
                            f"Suite1 count mismatch ({len(got)} vs {len(ref)}) "
                            f"slip={use_slip} enf={enf_sub} close={close_end} spr={spr}"
                        )
                        assert np.array_equal(got["signal_time"], ref["signal_time"]), "signal_time mismatch"
                        assert np.array_equal(got["entry_time"], ref["entry_time"]), "entry_time mismatch"
                        assert np.array_equal(got["exit_time"], ref["exit_time"]), "exit_time mismatch"
                        assert np.array_equal(got["direction"], ref["direction"]), "direction mismatch"
                        assert np.array_equal(got["weighted_pips"], ref["pips"]), "weighted_pips mismatch"
                        assert np.array_equal(got["exit_reason"], ref["exit_reason"]), "exit_reason mismatch"
                        exp_lot = np.round(np.clip(75.0 / (np.maximum(got["sl_pips"], 5.0) * pv), 0.04, 0.50), 2)
                        assert np.array_equal(got["lot_1x"], exp_lot), "lot_1x mismatch"
                        assert np.array_equal(got["realized_r"], (got["weighted_pips"] * pv * exp_lot) / 75.0)
                        assert np.array_equal(got["pure_sl_r"], got["weighted_pips"] / np.maximum(got["sl_pips"], 5.0))

    # Fixed sizing_mode parity check (lot_1x = 0.20)
    got_fixed = run_payoff_engine(
        ticks=ticks, signals=sigs, arch=0, pip_size=ps, pip_value=pv,
        sl_pips=sl_a, tp_pips=tp_a, sizing_mode="fixed", fixed_lot=0.20,
        min_entry_timestamp=min_ts, enforce_subsequent_tick=True,
    )
    assert np.all(got_fixed["lot_1x"] == 0.20)


def _run_suite_2_risk_conservation() -> None:
    expected_names = (
        "ARCH_00_BASELINE",
        "ARCH_01_SPLIT_50_50_BE",
        "ARCH_02_SPLIT_50_50_TRAIL_EXT",
        "ARCH_03_LADDER_3T_40_35_25",
        "ARCH_04_PROP_SMOOTH_60_40",
        "ARCH_05_FAT_TAIL_25_75_AUTOTRAIL",
        "ARCH_06_ASYM_LEFT_TAIL_CUT",
        "ARCH_07_FREEROLL_PYRAMID",
        "ARCH_08_PROGRESSIVE_R_RATCHET",
        "ARCH_09_LIMIT_RETRACE_2T",
    )
    assert ARCH_NAMES == expected_names
    assert len(ARCH_SPECS) == 10
    for idx, spec in enumerate(ARCH_SPECS):
        assert spec["idx"] == idx and spec["arch_id"] == expected_names[idx]
        assert ARCH_ID_TO_IDX[spec["arch_id"]] == idx
        assert sum(spec["weights"]) <= 1.0 + 1e-12

    for lot in (0.01, 0.02, 0.03, 0.04, 0.05, 0.07, 0.10, 0.13, 0.50, 1.23):
        for spec in ARCH_SPECS:
            w = spec["weights"]
            w0 = w[0]
            w1 = w[1] if len(w) > 1 else 0.0
            w2 = w[2] if len(w) > 2 else 0.0
            q0, q1, q2 = _quantize_lots_3(lot, len(w), w0, w1, w2)
            q_sum = round(q0 + q1 + q2, 2)
            assert q0 >= 0.0 and q1 >= 0.0 and q2 >= 0.0
            assert q_sum <= round(lot, 2) + 1e-12
            assert q_sum == round(lot, 2)

    ps = 0.0001
    pv = 10.0
    t0 = 1_704_067_200_000
    for direction in (SIGNAL_LONG, SIGNAL_SHORT):
        bids = [1.1000, 1.1000, 1.0970] if direction == SIGNAL_LONG else [1.1000, 1.1000, 1.1030]
        ticks = _make_ticks([t0, t0 + 60_000, t0 + 120_000], bids, 0.0, ps)
        sigs = np.array([direction, 0, 0], dtype=np.int8)
        all_tr, total = run_all_payoff_architectures(
            ticks=ticks,
            signals=sigs,
            pip_size=ps,
            pip_value=pv,
            sl_pips=25.0,
            tp_pips=50.0,
            use_slippage=False,
            commission_pips=0.0,
            entry_slippage_pips=0.0,
            enforce_subsequent_tick=True,
            target_risk_usd=75.0,
            min_lot=0.01,
            max_lot=5.0,
        )
        assert total == 10 and len(all_tr) == 10
        for row in all_tr:
            assert row["pure_sl_r"] >= -1.0 - 1e-9, f"1R violated on arch {row['arch_idx']}: {row['pure_sl_r']}"
            assert row["realized_r"] >= -1.0 - 1e-9, f"realized_r 1R violated on arch {row['arch_idx']}: {row['realized_r']}"
            assert row["lot_quantized_r"] >= -1.0 - 1e-9, f"quantized_r 1R violated on arch {row['arch_idx']}: {row['lot_quantized_r']}"

    # ARCH_07 worst-case stopout AFTER +1.0R pyramid trigger (>= +0.01R before fees/slippage)
    t_pyr = _make_ticks(
        [t0, t0 + 60_000, t0 + 120_000, t0 + 180_000],
        [1.1000, 1.1000, 1.1020, 1.1000],
        0.0,
        ps,
    )
    tr_pyr = run_payoff_engine(
        t_pyr, np.array([1, 0, 0, 0], dtype=np.int8), arch=7,
        pip_size=ps, pip_value=pv, sl_pips=20.0, tp_pips=0.0,
        use_slippage=False, commission_pips=0.0, entry_slippage_pips=0.0,
        enforce_subsequent_tick=True, target_risk_usd=75.0, min_lot=0.01, max_lot=5.0,
    )
    assert len(tr_pyr) == 1 and tr_pyr[0]["tranches_filled"] == 2
    assert tr_pyr[0]["pure_sl_r"] >= 0.01 - 1e-9, f"ARCH_07 freeroll violated: {tr_pyr[0]['pure_sl_r']}"

    # ARCH_09 worst-case stopout AFTER -0.35R limit fill (exact -0.825R before fees/slippage)
    t_lim = _make_ticks(
        [t0, t0 + 60_000, t0 + 120_000, t0 + 180_000],
        [1.1000, 1.1000, 1.0993, 1.0975],
        0.0,
        ps,
    )
    tr_lim = run_payoff_engine(
        t_lim, np.array([1, 0, 0, 0], dtype=np.int8), arch=9,
        pip_size=ps, pip_value=pv, sl_pips=20.0, tp_pips=40.0,
        use_slippage=False, commission_pips=0.0, entry_slippage_pips=0.0,
        enforce_subsequent_tick=True, target_risk_usd=75.0, min_lot=0.01, max_lot=5.0,
    )
    assert len(tr_lim) == 1 and tr_lim[0]["tranches_filled"] == 2
    assert abs(tr_lim[0]["pure_sl_r"] - (-0.825)) < 1e-9, f"ARCH_09 worst-case stopout expected -0.825, got {tr_lim[0]['pure_sl_r']}"


def _run_suite_3_arch_01_to_09_behaviors() -> None:
    ps = 0.0001
    pv = 10.0
    mon_ts = 1_704_067_200_000  # 2024-01-01 00:00:00 UTC (Monday)
    sigs4 = np.array([1, 0, 0, 0], dtype=np.int8)
    sigs4_s = np.array([-1, 0, 0, 0], dtype=np.int8)

    def _run1(arch_id: str, ts_l: Sequence[int], bids_l: Sequence[float], sigs_arr: np.ndarray, sl: float = 20.0, tp: float = 0.0, wk_cut: bool = True, comm: float = 0.40) -> np.ndarray:
        ticks = _make_ticks(ts_l, bids_l, 0.0, ps)
        return run_payoff_engine(
            ticks=ticks, signals=sigs_arr, arch=arch_id, pip_size=ps, pip_value=pv,
            sl_pips=sl, tp_pips=tp, use_slippage=False, commission_pips=comm, entry_slippage_pips=0.0,
            enforce_subsequent_tick=True, target_risk_usd=75.0, min_lot=0.01, max_lot=5.0, is_weekend_cut=wk_cut,
        )

    # ARCH_01: T1=+1.0R TP, T2 moves to BE+fee and closes at 0 net pips (Long + Short)
    tr = _run1("ARCH_01_SPLIT_50_50_BE", [mon_ts + i * 60_000 for i in range(4)], [1.1000, 1.1000, 1.1020, 1.0999], sigs4)
    assert tr[0]["tp1_hit"] == 1 and tr[0]["tranches_filled"] == 2
    assert abs(tr[0]["weighted_pips"] - 0.5 * (20.0 - 0.40)) < 1e-9
    assert tr[0]["exit_reason"] == EXIT_REASON_TRAIL_BE

    tr_s = _run1("ARCH_01_SPLIT_50_50_BE", [mon_ts + i * 60_000 for i in range(4)], [1.1000, 1.1000, 1.0980, 1.1001], sigs4_s)
    assert tr_s[0]["tp1_hit"] == 1 and abs(tr_s[0]["weighted_pips"] - 0.5 * (20.0 - 0.40)) < 1e-9

    # ARCH_01 with 0 < tp_r < 1.0 (tp=16p, sl=20p -> 0.8R)
    tr = _run1("ARCH_01_SPLIT_50_50_BE", [mon_ts + i * 60_000 for i in range(4)], [1.1000, 1.1000, 1.1016, 1.1016], sigs4, sl=20.0, tp=16.0)
    assert abs(tr[0]["weighted_pips"] - (16.0 - 0.40)) < 1e-9 and tr[0]["exit_reason"] == EXIT_REASON_TP

    # ARCH_02: T1=+1.0R, T2 extends past original tp=40p (2.0R) to +3.0R, trails 3.0-0.85=+2.15R (43p); and +5.0R cap
    tr = _run1(
        "ARCH_02_SPLIT_50_50_TRAIL_EXT",
        [mon_ts + i * 60_000 for i in range(5)],
        [1.1000, 1.1000, 1.1020, 1.1060, 1.1042],
        np.array([1, 0, 0, 0, 0], dtype=np.int8),
        sl=20.0, tp=40.0,
    )
    assert tr[0]["tp1_hit"] == 1 and tr[0]["runner_hit"] == 1
    assert abs(tr[0]["weighted_pips"] - (0.5 * (20.0 - 0.40) + 0.5 * (43.0 - 0.40))) < 1e-9

    tr_02_cap = _run1("ARCH_02_SPLIT_50_50_TRAIL_EXT", [mon_ts + i * 60_000 for i in range(4)], [1.1000, 1.1000, 1.0980, 1.0900], sigs4_s, sl=20.0, tp=40.0)
    assert tr_02_cap[0]["exit_reason"] == EXIT_REASON_TP and abs(tr_02_cap[0]["weighted_pips"] - (0.5 * (20.0 - 0.40) + 0.5 * (100.0 - 0.40))) < 1e-9

    # ARCH_03: 40/35/25 ladder (+1R, +2R, MFE=4.0R -> T3 trail +3.0R = 60p) & +1.0R floor after TP2
    tr = _run1(
        "ARCH_03_LADDER_3T_40_35_25",
        [mon_ts + i * 60_000 for i in range(6)],
        [1.1000, 1.1000, 1.1020, 1.1040, 1.1080, 1.1059],
        np.array([1, 0, 0, 0, 0, 0], dtype=np.int8),
    )
    assert tr[0]["tranches_filled"] == 3 and tr[0]["tp1_hit"] == 1 and tr[0]["runner_hit"] == 1
    assert abs(tr[0]["weighted_pips"] - (0.40 * (20.0 - 0.40) + 0.35 * (40.0 - 0.40) + 0.25 * (60.0 - 0.40))) < 1e-9

    tr_03_floor = _run1(
        "ARCH_03_LADDER_3T_40_35_25",
        [mon_ts + i * 60_000 for i in range(5)],
        [1.1000, 1.1000, 1.0980, 1.0960, 1.0982],  # Short: TP1=+1R, TP2=+2R, reverses to +1R floor (20p)
        np.array([-1, 0, 0, 0, 0], dtype=np.int8),
    )
    assert abs(tr_03_floor[0]["weighted_pips"] - (0.40 * (20.0 - 0.40) + 0.35 * (40.0 - 0.40) + 0.25 * (20.0 - 0.40))) < 1e-9

    # ARCH_04: +0.50R compression -> -0.50R (-10p) SL; +0.75R T1 & +1.50R -> +0.85R trail
    tr_comp = _run1("ARCH_04_PROP_SMOOTH_60_40", [mon_ts + i * 60_000 for i in range(4)], [1.1000, 1.1000, 1.1011, 1.0985], sigs4)
    assert abs(tr_comp[0]["weighted_pips"] - (-10.0 - 0.40)) < 1e-9 and tr_comp[0]["exit_reason"] == EXIT_REASON_SL

    tr_trail = _run1(
        "ARCH_04_PROP_SMOOTH_60_40",
        [mon_ts + i * 60_000 for i in range(5)],
        [1.1000, 1.1000, 1.1015, 1.1030, 1.1016],
        np.array([1, 0, 0, 0, 0], dtype=np.int8),
    )
    assert tr_trail[0]["tp1_hit"] == 1
    assert abs(tr_trail[0]["weighted_pips"] - (0.60 * (15.0 - 0.40) + 0.40 * (17.0 - 0.40))) < 1e-9

    # ARCH_05:
    # 5a) Before +1.0R (MFE=+0.8R), sig==2 IS honored
    tr_5a = _run1(
        "ARCH_05_FAT_TAIL_25_75_AUTOTRAIL",
        [mon_ts + i * 60_000 for i in range(4)],
        [1.1000, 1.1000, 1.1016, 1.1012],
        np.array([1, 0, 0, SIGNAL_FORCE_EXIT], dtype=np.int8),
    )
    assert tr_5a[0]["tp1_hit"] == 0 and tr_5a[0]["exit_reason"] == EXIT_REASON_SIGNAL
    assert abs(tr_5a[0]["weighted_pips"] - (12.0 - 0.40)) < 1e-9

    # 5b) Once TP1 (+1.0R) hits -> sig==2 is IGNORED; MFE=3.0R -> 0.75R trail -> +2.25R (45p)
    tr_5b = _run1(
        "ARCH_05_FAT_TAIL_25_75_AUTOTRAIL",
        [mon_ts + i * 60_000 for i in range(6)],
        [1.1000, 1.1000, 1.1020, 1.1022, 1.1060, 1.1044],
        np.array([1, 0, 0, SIGNAL_FORCE_EXIT, 0, 0], dtype=np.int8),
    )
    assert tr_5b[0]["tp1_hit"] == 1 and tr_5b[0]["runner_hit"] == 1
    assert abs(tr_5b[0]["weighted_pips"] - (0.25 * (20.0 - 0.40) + 0.75 * (45.0 - 0.40))) < 1e-9

    # 5c) Friday >= 19:00 UTC cut when is_weekend_cut=True vs False (2024-01-05 is Friday)
    fri_1850 = 1_704_480_600_000
    fri_1855 = fri_1850 + 300_000
    fri_1858 = fri_1850 + 480_000
    fri_1900 = 1_704_481_200_000
    fri_1910 = fri_1900 + 600_000
    ts_fri = [fri_1850, fri_1855, fri_1858, fri_1900, fri_1910]
    bids_fri = [1.1000, 1.1000, 1.1020, 1.1030, 1.1040]
    sigs_fri = np.array([1, 0, 0, 0, 0], dtype=np.int8)
    tr_fri_on = _run1("ARCH_05_FAT_TAIL_25_75_AUTOTRAIL", ts_fri, bids_fri, sigs_fri, wk_cut=True)
    tr_fri_off = _run1("ARCH_05_FAT_TAIL_25_75_AUTOTRAIL", ts_fri, bids_fri, sigs_fri, wk_cut=False)
    assert tr_fri_on[0]["exit_time"] == fri_1900 and tr_fri_on[0]["exit_reason"] == EXIT_REASON_TIME
    assert tr_fri_off[0]["exit_time"] == fri_1910 and tr_fri_off[0]["exit_reason"] == EXIT_REASON_SIGNAL

    # 5d) 72h hold cap when is_weekend_cut=False & +6.0R extended cap hit
    ts_72h = [mon_ts, mon_ts + 60_000, mon_ts + 120_000, mon_ts + 60_000 + 72 * MS_PER_HOUR, mon_ts + 60_000 + 73 * MS_PER_HOUR]
    tr_72h = _run1("ARCH_05_FAT_TAIL_25_75_AUTOTRAIL", ts_72h, [1.1000, 1.1000, 1.1020, 1.1032, 1.1040], np.array([1, 0, 0, 0, 0], dtype=np.int8), wk_cut=False)
    assert tr_72h[0]["exit_time"] == ts_72h[3] and tr_72h[0]["exit_reason"] == EXIT_REASON_TIME

    tr_5_cap = _run1("ARCH_05_FAT_TAIL_25_75_AUTOTRAIL", [mon_ts + i * 60_000 for i in range(4)], [1.1000, 1.1000, 1.1020, 1.1120], sigs4, tp=40.0)
    assert tr_5_cap[0]["exit_reason"] == EXIT_REASON_TP and abs(tr_5_cap[0]["weighted_pips"] - (0.25 * (20.0 - 0.40) + 0.75 * (120.0 - 0.40))) < 1e-9

    # 5e) Opposite reversal closes runner and opens reverse trade
    tr_5e = _run1(
        "ARCH_05_FAT_TAIL_25_75_AUTOTRAIL",
        [mon_ts + i * 60_000 for i in range(5)],
        [1.1000, 1.1000, 1.1020, 1.1030, 1.1010],
        np.array([1, 0, 0, SIGNAL_SHORT, 0], dtype=np.int8),
    )
    assert len(tr_5e) == 2 and tr_5e[0]["exit_reason"] == EXIT_REASON_SIGNAL and tr_5e[1]["direction"] == -1

    # ARCH_06: -0.35R ratchet, BE+fee ratchet, and 4h stall cut
    tr_6a = _run1("ARCH_06_ASYM_LEFT_TAIL_CUT", [mon_ts + i * 60_000 for i in range(4)], [1.1000, 1.1000, 1.1010, 1.0980], sigs4)
    assert abs(tr_6a[0]["weighted_pips"] - (-7.0 - 0.40)) < 1e-9 and tr_6a[0]["exit_reason"] == EXIT_REASON_SL

    tr_6b = _run1("ARCH_06_ASYM_LEFT_TAIL_CUT", [mon_ts + i * 60_000 for i in range(4)], [1.1000, 1.1000, 1.1016, 1.0998], sigs4)
    assert abs(tr_6b[0]["weighted_pips"]) < 1e-9 and tr_6b[0]["exit_reason"] == EXIT_REASON_TRAIL_BE

    ts_6c = [mon_ts, mon_ts + 60_000, mon_ts + 60_000 + STALL_CUT_MS - 1_000, mon_ts + 60_000 + STALL_CUT_MS, mon_ts + 60_000 + STALL_CUT_MS + 60_000]
    tr_6c = _run1("ARCH_06_ASYM_LEFT_TAIL_CUT", ts_6c, [1.1000, 1.1000, 1.0989, 1.0989, 1.0980], np.array([1, 0, 0, 0, 0], dtype=np.int8))
    assert tr_6c[0]["exit_time"] == ts_6c[3] and tr_6c[0]["exit_reason"] == EXIT_REASON_STALL
    assert abs(tr_6c[0]["weighted_pips"] - (-11.0 - 0.40)) < 1e-9

    # ARCH_07: +1.0R pyramid + >= +2.0R trail MFE-0.75R (Long & Short) + stopout before +1.0R
    tr_7 = _run1(
        "ARCH_07_FREEROLL_PYRAMID",
        [mon_ts + i * 60_000 for i in range(5)],
        [1.1000, 1.1000, 1.1020, 1.1044, 1.1028],
        np.array([1, 0, 0, 0, 0], dtype=np.int8),
    )
    assert tr_7[0]["tranches_filled"] == 2 and tr_7[0]["tp1_hit"] == 1 and tr_7[0]["runner_hit"] == 1
    assert abs(tr_7[0]["weighted_pips"] - (0.60 * (29.0 - 0.40) + 0.40 * (9.0 - 0.40))) < 1e-9

    tr_7s = _run1(
        "ARCH_07_FREEROLL_PYRAMID",
        [mon_ts + i * 60_000 for i in range(5)],
        [1.1000, 1.1000, 1.0980, 1.0956, 1.0972],
        np.array([-1, 0, 0, 0, 0], dtype=np.int8),
    )
    assert tr_7s[0]["tranches_filled"] == 2 and abs(tr_7s[0]["weighted_pips"] - (0.60 * (29.0 - 0.40) + 0.40 * (9.0 - 0.40))) < 1e-9

    tr_7_pre = _run1("ARCH_07_FREEROLL_PYRAMID", [mon_ts + i * 60_000 for i in range(4)], [1.1000, 1.1000, 1.1010, 1.0975], sigs4)
    assert tr_7_pre[0]["tranches_filled"] == 1 and abs(tr_7_pre[0]["weighted_pips"] - 0.60 * (-20.0 - 0.40)) < 1e-9

    # ARCH_08: Progressive step ratchets (-0.25, BE, +0.75, +1.35, trail MFE-0.85R)
    for mfe_px, rev_px, exp_pips, exp_reason in (
        (1.1015, 1.0990, -5.0 - 0.40, EXIT_REASON_SL),
        (1.1022, 1.0999, 0.0, EXIT_REASON_TRAIL_BE),
        (1.1032, 1.1010, 15.0 - 0.40, EXIT_REASON_TRAIL_BE),
        (1.1044, 1.1025, 27.0 - 0.40, EXIT_REASON_TRAIL_BE),
        (1.1060, 1.1042, 43.0 - 0.40, EXIT_REASON_TRAIL_BE),
    ):
        tr_8 = _run1("ARCH_08_PROGRESSIVE_R_RATCHET", [mon_ts + i * 60_000 for i in range(4)], [1.1000, 1.1000, mfe_px, rev_px], sigs4)
        assert abs(tr_8[0]["weighted_pips"] - exp_pips) < 1e-9, f"ARCH_08 mfe={mfe_px} got {tr_8[0]['weighted_pips']} != {exp_pips}"
        assert tr_8[0]["exit_reason"] == exp_reason

    # ARCH_09: T2 fill (Long & Short), +0.75R MFE cancel, same-tick non-fill, and T1 BE+fee move at +1.0R
    tr_9a = _run1("ARCH_09_LIMIT_RETRACE_2T", [mon_ts + i * 60_000 for i in range(4)], [1.1000, 1.1000, 1.0993, 1.1040], sigs4)
    assert tr_9a[0]["tranches_filled"] == 2 and tr_9a[0]["exit_reason"] == EXIT_REASON_TP
    assert abs(tr_9a[0]["weighted_pips"] - (0.50 * (40.0 - 0.40) + 0.50 * (47.0 - 0.40))) < 1e-9

    tr_9s = _run1("ARCH_09_LIMIT_RETRACE_2T", [mon_ts + i * 60_000 for i in range(4)], [1.1000, 1.1000, 1.1007, 1.0960], sigs4_s)
    assert tr_9s[0]["tranches_filled"] == 2 and abs(tr_9s[0]["weighted_pips"] - (0.50 * (40.0 - 0.40) + 0.50 * (47.0 - 0.40))) < 1e-9

    tr_9b = _run1("ARCH_09_LIMIT_RETRACE_2T", [mon_ts + i * 60_000 for i in range(5)], [1.1000, 1.1000, 1.1016, 1.0992, 1.1040], np.array([1, 0, 0, 0, 0], dtype=np.int8))
    assert tr_9b[0]["tranches_filled"] == 1
    assert abs(tr_9b[0]["weighted_pips"] - 0.50 * (40.0 - 0.40)) < 1e-9

    ticks_9c = _make_ticks([mon_ts, mon_ts + 60_000, mon_ts + 120_000], [1.1000, 1.1000, 1.1040], [0.0, -8.0, 0.0], ps)
    tr_9c = run_payoff_engine(
        ticks_9c, np.array([1, 0, 0], dtype=np.int8), arch="ARCH_09_LIMIT_RETRACE_2T",
        pip_size=ps, pip_value=pv, sl_pips=20.0, tp_pips=0.0, use_slippage=False,
        commission_pips=0.40, entry_slippage_pips=0.0, enforce_subsequent_tick=True,
    )
    assert tr_9c[0]["tranches_filled"] == 1

    tr_9d = _run1(
        "ARCH_09_LIMIT_RETRACE_2T",
        [mon_ts + i * 60_000 for i in range(6)],
        [1.1000, 1.1000, 1.0993, 1.1020, 1.1000, 1.0979],  # T2 fills -7p, +20p moves T1 SL->BE, T1 exits 0 net, T2 stops at -13p
        np.array([1, 0, 0, 0, 0, 0], dtype=np.int8),
    )
    assert tr_9d[0]["tranches_filled"] == 2 and tr_9d[0]["exit_reason"] == EXIT_REASON_SL
    assert abs(tr_9d[0]["weighted_pips"] - 0.50 * (-13.0 - 0.40)) < 1e-9


def _run_suite_4_gate0_causality() -> None:
    rng = np.random.default_rng(20261217)
    n = 6000
    ps = 0.0001
    pv = 10.0
    ts0 = 1_704_067_200_000
    ts = ts0 + np.arange(n, dtype=np.int64) * 300_000
    steps = rng.normal(0.0, 3.2 * ps, n)
    bids = 1.1200 + np.cumsum(steps)
    ticks = _make_ticks(ts, bids, 1.1, ps)

    sigs = np.zeros(n, dtype=np.int8)
    sl_a = np.full(n, 22.0, dtype=np.float64)
    tp_a = np.where((np.arange(n) % 4) == 0, 0.0, 48.0).astype(np.float64)
    for idx in range(50, n - 10, 85):
        sigs[idx] = SIGNAL_LONG if (idx // 85) % 2 == 0 else SIGNAL_SHORT
        if idx + 35 < n:
            sigs[idx + 35] = SIGNAL_FORCE_EXIT

    full_tr, full_cnt = run_all_payoff_architectures(
        ticks=ticks,
        signals=sigs,
        pip_size=ps,
        pip_value=pv,
        sl_pips=sl_a,
        tp_pips=tp_a,
        use_slippage=True,
        close_at_end=True,
        commission_pips=0.40,
        entry_slippage_pips=0.20,
        enforce_subsequent_tick=True,
        target_risk_usd=75.0,
        min_lot=0.04,
        max_lot=0.50,
        is_weekend_cut=True,
    )
    assert full_cnt == len(full_tr) and full_cnt > 100
    assert full_tr.dtype == PAYOFF_PARENT_DTYPE

    for cut_frac in (0.30, 0.55, 0.80):
        cut_idx = int(n * cut_frac)
        t_cut = int(ts[cut_idx - 1])
        part_tr, part_cnt = run_all_payoff_architectures(
            ticks=ticks[:cut_idx],
            signals=sigs[:cut_idx],
            pip_size=ps,
            pip_value=pv,
            sl_pips=sl_a[:cut_idx],
            tp_pips=tp_a[:cut_idx],
            use_slippage=True,
            close_at_end=True,
            commission_pips=0.40,
            entry_slippage_pips=0.20,
            enforce_subsequent_tick=True,
            target_risk_usd=75.0,
            min_lot=0.04,
            max_lot=0.50,
            is_weekend_cut=True,
        )
        assert part_cnt == len(part_tr)
        for a_idx in range(len(ARCH_NAMES)):
            f_sub = full_tr[(full_tr["arch_idx"] == a_idx) & (full_tr["exit_time"] < t_cut)]
            p_sub = part_tr[(part_tr["arch_idx"] == a_idx) & (part_tr["exit_time"] < t_cut)]
            assert len(f_sub) == len(p_sub) and len(f_sub) > 0, (
                f"Gate-0 prefix count mismatch arch={a_idx} cut={cut_frac}: {len(f_sub)} vs {len(p_sub)}"
            )
            assert np.array_equal(f_sub, p_sub), f"Gate-0 prefix bit-for-bit mismatch on arch={a_idx} cut={cut_frac}"


def run_self_test() -> Dict[str, Any]:
    """Execute all 4 payoff engineering verification suites and return summary stats."""
    _run_suite_1_arch00_parity()
    _run_suite_2_risk_conservation()
    _run_suite_3_arch_01_to_09_behaviors()
    _run_suite_4_gate0_causality()
    return {
        "suite_1_arch00_parity": "PASS",
        "suite_2_risk_conservation": "PASS",
        "suite_3_arch_01_09_behaviors": "PASS",
        "suite_4_gate0_causality": "PASS",
        "architectures_verified": len(ARCH_NAMES),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="v5.2 Multi-Tranche Payoff Engineering Engine")
    parser.add_argument("--self-test", action="store_true", help="Run all 4 self-test verification suites")
    args = parser.parse_args()
    if args.self_test:
        res = run_self_test()
        print("PAYOFF_ENGINEERING_SELF_TEST_PASS", res)
        return 0
    print(f"Payoff Engineering Engine ready ({len(ARCH_NAMES)} architectures).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
