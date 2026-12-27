#!/usr/bin/env python3
"""
Isolated Numba Tick-Exact Giveback / Breakeven-Lock Engine (`v5.4_streak_lab`)
==============================================================================
Single-position execution kernel mirroring `ta_edge_sop.payoff_engineering`
`ARCH_00_BASELINE` bit-for-bit (`enforce_subsequent_tick`, `min_entry_timestamp`,
gap slippage, `commission_pips`, `entry_slippage_pips`, `close_at_end`,
`SIGNAL_FORCE_EXIT`, opposite-signal flip, `lot_1x`, `pure_sl_r`, `realized_r`,
`lot_quantized_r`, `mfe_r`, `mae_r`) while adding strictly causal next-tick
profit-giveback protection parameterized by `(trigger_r, lock_net_r)`.

Per-tick execution order while `pos_dir != 0`:
  a) Evaluate SL and TP FIRST against the `sl0` resting prior to tick `i`.
     If SL fires while `lock_active == 1`, record `EXIT_REASON_TRAIL_BE = 4`
     (otherwise `EXIT_REASON_SL = 1`).
  b) Only if neither SL nor TP fired on tick `i`: update `cur_r`, `mfe_r`,
     `mae_r` from `mark_px = b if pos_dir == 1 else a`. If `lock_active == 0`
     and `trigger_r < 900.0` and `mfe_r >= (trigger_r - 1e-9)`:
       `cand_sl = be_fee_price + pos_dir * (lock_net_r * sl_dist)`
       where `be_fee_price = entry_price + pos_dir * (commission_pips * pip_size)`.
     Tighten ONLY if current quote is strictly on the valid side of `cand_sl`:
       `(pos_dir == 1 and b > cand_sl + 1e-9) or (pos_dir == -1 and a < cand_sl - 1e-9)`
     then `sl0 = _tighten_sl(pos_dir, sl0, cand_sl)` and `lock_active = 1`
     so the tightened stop becomes active from tick `i + 1` onward.

Zero bare currency symbols and zero excluded-symbol literals anywhere in source.
"""
from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import math
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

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
    SIGNAL_LONG,
    SIGNAL_SHORT,
    TICK_DTYPE,
)

EXIT_REASON_TRAIL_BE = 4

# (variant_id, trigger_r, lock_net_r) — evaluated at 0.50x SL CAP2 (max_lot=2.0)
GIVEBACK_VARIANTS: Tuple[Tuple[str, float, float], ...] = (
    ("GB_00_NONE_BASE", 999.0, 0.00),
    ("GB_01_T15_BE", 1.50, 0.00),
    ("GB_02_T20_BE", 2.00, 0.00),
    ("GB_03_T20_LOCK025", 2.00, 0.25),
    ("GB_04_T25_BE", 2.50, 0.00),
    ("GB_05_T25_LOCK050", 2.50, 0.50),
    ("GB_06_T30_LOCK050", 3.00, 0.50),
)
GIVEBACK_VARIANT_IDS: Tuple[str, ...] = tuple(v[0] for v in GIVEBACK_VARIANTS)
BASE_VARIANT_ID: str = "GB_00_NONE_BASE"
VARIANT_ID_TO_SPEC: Dict[str, Tuple[int, float, float]] = {
    vid: (idx, float(trig), float(lock))
    for idx, (vid, trig, lock) in enumerate(GIVEBACK_VARIANTS)
}

# Exact structured dtype parity with ta_edge_sop.payoff_engineering.PAYOFF_PARENT_DTYPE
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


@njit(cache=True)
def _compute_lot_1x(
    eff_sl: float,
    pip_value: float,
    target_risk_amt: float,
    min_lot: float,
    max_lot: float,
    fixed_lot: float,
) -> float:
    """Exact ARCH_00_BASELINE lot_1x rounding & clipping."""
    if target_risk_amt > 0.0 and pip_value > 0.0:
        raw = target_risk_amt / (eff_sl * pip_value)
        if raw < min_lot:
            raw = min_lot
        elif raw > max_lot:
            raw = max_lot
        return round(raw, 2)
    return round(fixed_lot, 2)


@njit(cache=True)
def _quantize_single_lot(lot_1x: float) -> float:
    """Exact single-tranche 0.01-lot quantization matching _quantize_lots_3(n_tranches=1)."""
    lot_cap = round(lot_1x, 2)
    total_units = int(round(lot_cap * 100.0))
    if total_units <= 0:
        return 0.0
    return total_units * 0.01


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
def _init_single_position(
    pos_dir: int,
    b: float,
    a: float,
    cur_sl: float,
    cur_tp: float,
    pip_size: float,
    pip_value: float,
    commission_pips: float,
    entry_slippage_pips: float,
    target_risk_amt: float,
    min_lot: float,
    max_lot: float,
    fixed_lot: float,
) -> Tuple[float, float, float, float, float, float, float, float]:
    if pos_dir == 1:
        entry_price = a + (entry_slippage_pips * pip_size)
    else:
        entry_price = b - (entry_slippage_pips * pip_size)

    eff_sl = cur_sl if cur_sl > 5.0 else 5.0
    sl_dist = eff_sl * pip_size
    sl0 = (entry_price - pos_dir * (cur_sl * pip_size)) if cur_sl > 0.0 else 0.0
    tp0 = (entry_price + pos_dir * (cur_tp * pip_size)) if cur_tp > 0.0 else 0.0
    be_fee_price = entry_price + pos_dir * (commission_pips * pip_size)
    lot_1x = _compute_lot_1x(eff_sl, pip_value, target_risk_amt, min_lot, max_lot, fixed_lot)
    q0 = _quantize_single_lot(lot_1x)
    return entry_price, eff_sl, sl_dist, be_fee_price, lot_1x, q0, sl0, tp0


@njit(cache=True)
def _record_single_trade(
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
    q0: float,
    pip_size: float,
    pip_value: float,
    commission_pips: float,
    ep0: float,
    xp0: float,
    mfe_r: float,
    mae_r: float,
    tp1_hit: int,
    exit_reason: int,
) -> int:
    if pos_dir == 1:
        net0 = ((xp0 - ep0) / pip_size) - commission_pips
    else:
        net0 = ((ep0 - xp0) / pip_size) - commission_pips
    weighted_pips = net0
    q_pip_sum = q0 * net0
    pure_sl_r = weighted_pips / eff_sl
    realized_r = (weighted_pips * pip_value * lot_1x) / 75.0
    lot_quantized_r = (q_pip_sum * pip_value) / 75.0
    any_gt_15 = (net0 / eff_sl) > 1.5
    runner_hit = 1 if (any_gt_15 or (mfe_r >= 1.5 - 1e-9 and weighted_pips > 0.0)) else 0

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
        trades_buffer[trade_count]["tranches_filled"] = 1
        trades_buffer[trade_count]["tp1_hit"] = tp1_hit
        trades_buffer[trade_count]["runner_hit"] = runner_hit
        trades_buffer[trade_count]["exit_reason"] = exit_reason
        trade_count += 1
    return trade_count


@njit(cache=True)
def run_giveback_engine_signals(
    timestamps: np.ndarray,
    bids: np.ndarray,
    asks: np.ndarray,
    signals: np.ndarray,
    sl_pips_arr: np.ndarray,
    tp_pips_arr: np.ndarray,
    pip_size: float,
    pip_value: float,
    arch_idx: int,
    trigger_r: float,
    lock_net_r: float,
    use_slippage: bool,
    close_at_end: bool,
    trades_buffer: np.ndarray,
    commission_pips: float = 0.0,
    entry_slippage_pips: float = 0.0,
    signal_timestamps: np.ndarray = np.empty(0, dtype=np.int64),
    min_entry_timestamp: np.int64 = 0,
    enforce_subsequent_tick: bool = True,
    target_risk_amt: float = 75.0,
    min_lot: float = 0.01,
    max_lot: float = 2.0,
    fixed_lot: float = 0.20,
) -> int:
    """
    Numba JIT tick-exact single-position matching loop with causal next-tick
    `(trigger_r, lock_net_r)` profit-giveback stop tightening.
    When `trigger_r >= 900.0`, matches `ARCH_00_BASELINE` bit-for-bit.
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
    q0 = 0.0
    sl0 = 0.0
    tp0 = 0.0
    mfe_r = 0.0
    mae_r = 0.0
    lock_active = 0

    pending_dir = 0
    pending_sig_time = np.int64(0)
    pending_sl_pips = 0.0
    pending_tp_pips = 0.0

    has_sig_ts = len(signal_timestamps) == n

    for i in range(n):
        ts = timestamps[i]
        b = bids[i]
        a = asks[i]

        # 0. Execute pending order waiting for a subsequent executable tick
        if pending_dir != 0:
            if ts > pending_sig_time and ts >= min_entry_timestamp:
                pos_dir = pending_dir
                signal_time = pending_sig_time
                entry_time = ts
                cur_sl = pending_sl_pips
                cur_tp = pending_tp_pips
                pending_dir = 0
                (
                    entry_price, eff_sl, sl_dist, be_fee_price, lot_1x, q0, sl0, tp0
                ) = _init_single_position(
                    pos_dir, b, a, cur_sl, cur_tp,
                    pip_size, pip_value, commission_pips, entry_slippage_pips,
                    target_risk_amt, min_lot, max_lot, fixed_lot,
                )
                mfe_r = 0.0
                mae_r = 0.0
                lock_active = 0

        # 1. Manage open position against current tick Bid/Ask
        if pos_dir != 0:
            mark_px = b if pos_dir == 1 else a

            # a) Check SL and TP FIRST against sl0 resting before tick i
            sl_hit, sl_xp = _check_sl_hit(pos_dir, b, a, sl0, use_slippage)
            if sl_hit:
                ex_r = ((sl_xp - entry_price) * pos_dir) / sl_dist
                if ex_r > mfe_r:
                    mfe_r = ex_r
                if ex_r < mae_r:
                    mae_r = ex_r
                ex_reason = EXIT_REASON_TRAIL_BE if lock_active == 1 else EXIT_REASON_SL
                trade_count = _record_single_trade(
                    trades_buffer, trade_count, max_trades, arch_idx,
                    signal_time, entry_time, ts, pos_dir, cur_sl, cur_tp, eff_sl, lot_1x, q0,
                    pip_size, pip_value, commission_pips,
                    entry_price, sl_xp, mfe_r, mae_r, 0, ex_reason,
                )
                pos_dir = 0
                lock_active = 0
            else:
                tp_hit, tp_xp = _check_tp_hit(pos_dir, b, a, tp0, use_slippage)
                if tp_hit:
                    ex_r = ((tp_xp - entry_price) * pos_dir) / sl_dist
                    if ex_r > mfe_r:
                        mfe_r = ex_r
                    if ex_r < mae_r:
                        mae_r = ex_r
                    trade_count = _record_single_trade(
                        trades_buffer, trade_count, max_trades, arch_idx,
                        signal_time, entry_time, ts, pos_dir, cur_sl, cur_tp, eff_sl, lot_1x, q0,
                        pip_size, pip_value, commission_pips,
                        entry_price, tp_xp, mfe_r, mae_r, 1, EXIT_REASON_TP,
                    )
                    pos_dir = 0
                    lock_active = 0
                else:
                    # b) Neither SL nor TP hit on tick i: update MFE/MAE & maybe arm lock for tick i + 1
                    cur_r = ((mark_px - entry_price) * pos_dir) / sl_dist
                    if cur_r > mfe_r:
                        mfe_r = cur_r
                    if cur_r < mae_r:
                        mae_r = cur_r

                    if lock_active == 0 and trigger_r < 900.0 and mfe_r >= (trigger_r - 1e-9):
                        cand_sl = be_fee_price + pos_dir * (lock_net_r * sl_dist)
                        valid_side = (
                            (pos_dir == 1 and b > cand_sl + 1e-9)
                            or (pos_dir == -1 and a < cand_sl - 1e-9)
                        )
                        if valid_side:
                            sl0 = _tighten_sl(pos_dir, sl0, cand_sl)
                            lock_active = 1

        # 2. Invoke strategy signal (Hold / Long / Short / Force Exit)
        sig = signals[i]
        if sig != 0:
            sig_ts = signal_timestamps[i] if has_sig_ts else ts
            if sig_ts < min_entry_timestamp and sig != SIGNAL_FORCE_EXIT:
                sig = 0

        if sig != 0:
            if pos_dir != 0:
                if sig == SIGNAL_FORCE_EXIT:
                    exit_px = b if pos_dir == 1 else a
                    trade_count = _record_single_trade(
                        trades_buffer, trade_count, max_trades, arch_idx,
                        signal_time, entry_time, ts, pos_dir, cur_sl, cur_tp, eff_sl, lot_1x, q0,
                        pip_size, pip_value, commission_pips,
                        entry_price, exit_px, mfe_r, mae_r, 0, EXIT_REASON_SIGNAL,
                    )
                    pos_dir = 0
                    lock_active = 0
                elif (sig == SIGNAL_SHORT and pos_dir == 1) or (sig == SIGNAL_LONG and pos_dir == -1):
                    exit_px = b if pos_dir == 1 else a
                    trade_count = _record_single_trade(
                        trades_buffer, trade_count, max_trades, arch_idx,
                        signal_time, entry_time, ts, pos_dir, cur_sl, cur_tp, eff_sl, lot_1x, q0,
                        pip_size, pip_value, commission_pips,
                        entry_price, exit_px, mfe_r, mae_r, 0, EXIT_REASON_SIGNAL,
                    )
                    pos_dir = 0
                    lock_active = 0

                    can_fill_now = (
                        (not enforce_subsequent_tick)
                        and ((not has_sig_ts) or (ts > sig_ts))
                        and (ts >= min_entry_timestamp)
                    )
                    if can_fill_now:
                        pos_dir = -1 if sig == SIGNAL_SHORT else 1
                        signal_time = sig_ts
                        entry_time = ts
                        cur_sl = sl_pips_arr[i]
                        cur_tp = tp_pips_arr[i]
                        (
                            entry_price, eff_sl, sl_dist, be_fee_price, lot_1x, q0, sl0, tp0
                        ) = _init_single_position(
                            pos_dir, b, a, cur_sl, cur_tp,
                            pip_size, pip_value, commission_pips, entry_slippage_pips,
                            target_risk_amt, min_lot, max_lot, fixed_lot,
                        )
                        mfe_r = 0.0
                        mae_r = 0.0
                        lock_active = 0
                    else:
                        pending_dir = -1 if sig == SIGNAL_SHORT else 1
                        pending_sig_time = sig_ts
                        pending_sl_pips = sl_pips_arr[i]
                        pending_tp_pips = tp_pips_arr[i]

            elif pos_dir == 0 and pending_dir == 0:
                if sig == SIGNAL_LONG or sig == SIGNAL_SHORT:
                    can_fill_now = (
                        (not enforce_subsequent_tick)
                        and ((not has_sig_ts) or (ts > sig_ts))
                        and (ts >= min_entry_timestamp)
                    )
                    if can_fill_now:
                        pos_dir = 1 if sig == SIGNAL_LONG else -1
                        signal_time = sig_ts
                        entry_time = ts
                        cur_sl = sl_pips_arr[i]
                        cur_tp = tp_pips_arr[i]
                        (
                            entry_price, eff_sl, sl_dist, be_fee_price, lot_1x, q0, sl0, tp0
                        ) = _init_single_position(
                            pos_dir, b, a, cur_sl, cur_tp,
                            pip_size, pip_value, commission_pips, entry_slippage_pips,
                            target_risk_amt, min_lot, max_lot, fixed_lot,
                        )
                        mfe_r = 0.0
                        mae_r = 0.0
                        lock_active = 0
                    else:
                        pending_dir = sig
                        pending_sig_time = sig_ts
                        pending_sl_pips = sl_pips_arr[i]
                        pending_tp_pips = tp_pips_arr[i]

    # 3. Close out open position at chunk end if configured
    if close_at_end and pos_dir != 0 and n > 0:
        last_ts = timestamps[n - 1]
        end_px = bids[n - 1] if pos_dir == 1 else asks[n - 1]
        trade_count = _record_single_trade(
            trades_buffer, trade_count, max_trades, arch_idx,
            signal_time, entry_time, last_ts, pos_dir, cur_sl, cur_tp, eff_sl, lot_1x, q0,
            pip_size, pip_value, commission_pips,
            entry_price, end_px, mfe_r, mae_r, 0, EXIT_REASON_SIGNAL,
        )

    return trade_count


def _prepare_arrays(
    ticks: np.ndarray,
    signals: np.ndarray,
    pip_size: float,
    sl_pips: Any,
    tp_pips: Any,
    spread_pips: Optional[float],
    signal_timestamps: Optional[np.ndarray],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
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


def run_giveback_engine(
    ticks: np.ndarray,
    signals: np.ndarray,
    *,
    trigger_r: float = 999.0,
    lock_net_r: float = 0.0,
    arch_idx: int = 0,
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
    enforce_subsequent_tick: bool = True,
    target_risk_usd: float = 75.0,
    min_lot: float = 0.01,
    max_lot: float = 2.0,
    fixed_lot: float = 0.20,
    sizing_mode: str = "atr_norm",
    is_weekend_cut: bool = False,
) -> np.ndarray:
    """Python wrapper running one `(trigger_r, lock_net_r)` giveback variant."""
    _ = is_weekend_cut  # Reserved for ARCH_00 interface parity (always False for indices).
    if len(ticks) == 0:
        return np.empty(0, dtype=PAYOFF_PARENT_DTYPE)
    timestamps, bids, asks, sig_arr, sl_pips_arr, tp_pips_arr, sig_ts_arr, n_entry_sigs = _prepare_arrays(
        ticks, signals, pip_size, sl_pips, tp_pips, spread_pips, signal_timestamps
    )
    if n_entry_sigs == 0:
        return np.empty(0, dtype=PAYOFF_PARENT_DTYPE)

    cap = int(max_trades) if max_trades is not None else (n_entry_sigs + 4)
    buf = np.zeros(cap, dtype=PAYOFF_PARENT_DTYPE)
    eff_risk = float(target_risk_usd) if str(sizing_mode or "").strip().lower() == "atr_norm" else 0.0

    cnt = run_giveback_engine_signals(
        timestamps=timestamps,
        bids=bids,
        asks=asks,
        signals=sig_arr,
        sl_pips_arr=sl_pips_arr,
        tp_pips_arr=tp_pips_arr,
        pip_size=float(pip_size),
        pip_value=float(pip_value),
        arch_idx=int(arch_idx),
        trigger_r=float(trigger_r),
        lock_net_r=float(lock_net_r),
        use_slippage=bool(use_slippage),
        close_at_end=bool(close_at_end),
        trades_buffer=buf,
        commission_pips=float(commission_pips),
        entry_slippage_pips=float(entry_slippage_pips),
        signal_timestamps=sig_ts_arr,
        min_entry_timestamp=np.int64(min_entry_timestamp),
        enforce_subsequent_tick=bool(enforce_subsequent_tick),
        target_risk_amt=eff_risk,
        min_lot=float(min_lot),
        max_lot=float(max_lot),
        fixed_lot=float(fixed_lot),
    )
    return buf[:cnt].copy()


def run_all_giveback_variants(
    ticks: np.ndarray,
    signals: np.ndarray,
    *,
    pip_size: float = 0.0001,
    pip_value: float = 10.0,
    sl_pips: Any = 20.0,
    tp_pips: Any = 40.0,
    use_slippage: bool = True,
    close_at_end: bool = True,
    max_trades_per_variant: Optional[int] = None,
    commission_pips: float = DEFAULT_COMMISSION_PIPS,
    entry_slippage_pips: float = DEFAULT_ENTRY_SLIPPAGE_PIPS,
    spread_pips: Optional[float] = None,
    signal_timestamps: Optional[np.ndarray] = None,
    min_entry_timestamp: int = 0,
    enforce_subsequent_tick: bool = True,
    target_risk_usd: float = 75.0,
    min_lot: float = 0.01,
    max_lot: float = 2.0,
    fixed_lot: float = 0.20,
    sizing_mode: str = "atr_norm",
    is_weekend_cut: bool = False,
    variants: Optional[Sequence[Tuple[str, float, float]]] = None,
) -> Dict[str, np.ndarray]:
    """
    Runs a single pre-computed signal stream through all `GIVEBACK_VARIANTS`
    (preparing contiguous arrays once) and returns `{variant_id: trades_array}`.
    """
    _ = is_weekend_cut
    vlist = tuple(GIVEBACK_VARIANTS) if variants is None else tuple(variants)
    out: Dict[str, np.ndarray] = {vid: np.empty(0, dtype=PAYOFF_PARENT_DTYPE) for vid, _, _ in vlist}
    if len(ticks) == 0 or not vlist:
        return out

    timestamps, bids, asks, sig_arr, sl_pips_arr, tp_pips_arr, sig_ts_arr, n_entry_sigs = _prepare_arrays(
        ticks, signals, pip_size, sl_pips, tp_pips, spread_pips, signal_timestamps
    )
    if n_entry_sigs == 0:
        return out

    cap = int(max_trades_per_variant) if max_trades_per_variant is not None else (n_entry_sigs + 4)
    buf = np.zeros(cap, dtype=PAYOFF_PARENT_DTYPE)
    eff_risk = float(target_risk_usd) if str(sizing_mode or "").strip().lower() == "atr_norm" else 0.0

    for idx, (vid, trig_r, lock_r) in enumerate(vlist):
        cnt = run_giveback_engine_signals(
            timestamps=timestamps,
            bids=bids,
            asks=asks,
            signals=sig_arr,
            sl_pips_arr=sl_pips_arr,
            tp_pips_arr=tp_pips_arr,
            pip_size=float(pip_size),
            pip_value=float(pip_value),
            arch_idx=int(idx),
            trigger_r=float(trig_r),
            lock_net_r=float(lock_r),
            use_slippage=bool(use_slippage),
            close_at_end=bool(close_at_end),
            trades_buffer=buf,
            commission_pips=float(commission_pips),
            entry_slippage_pips=float(entry_slippage_pips),
            signal_timestamps=sig_ts_arr,
            min_entry_timestamp=np.int64(min_entry_timestamp),
            enforce_subsequent_tick=bool(enforce_subsequent_tick),
            target_risk_amt=eff_risk,
            min_lot=float(min_lot),
            max_lot=float(max_lot),
            fixed_lot=float(fixed_lot),
        )
        if cnt > 0:
            out[vid] = buf[:cnt].copy()
    return out


# ---------------------------------------------------------------------------
# Deterministic Self-Tests
# ---------------------------------------------------------------------------
def _make_ticks(
    ts_list: Sequence[int],
    bid_list: Sequence[float],
    spread_pips: Union[float, Sequence[float]] = 1.0,
    pip_size: float = 1.0,
) -> np.ndarray:
    n = len(ts_list)
    ticks = np.zeros(n, dtype=TICK_DTYPE)
    ticks["timestamp"] = np.asarray(ts_list, dtype=np.int64)
    bids = np.asarray(bid_list, dtype=np.float64)
    if isinstance(spread_pips, (list, tuple, np.ndarray)):
        sp = np.asarray(spread_pips, dtype=np.float64)
    else:
        sp = np.full(n, float(spread_pips), dtype=np.float64)
    ticks["bid"] = bids
    ticks["ask"] = bids + sp * pip_size
    return ticks


def run_self_test() -> Dict[str, Any]:
    from ta_edge_sop.payoff_engineering import run_all_payoff_architectures

    t0 = 1_704_067_200_000  # 2024-01-01 00:00:00 UTC
    ps = 1.0
    pv = 1.0
    comm = 1.0
    slip = 0.25

    # Suite 1: Bit-for-bit GB_00_NONE_BASE vs ARCH_00_BASELINE (slip, enforce, close, flips, force_exit)
    n = 45
    ts = [t0 + k * 60_000 for k in range(n)]
    bids = [
        1000.0, 1002.0, 1005.0, 1020.0, 1060.0, 1110.0,
        1080.0, 1040.0, 1000.0, 960.0, 990.0, 1030.0,
        1040.0, 1055.0, 1085.0, 1070.0, 1050.0, 1010.0,
        1010.0, 1025.0, 1065.0, 1030.0, 990.0, 950.0,
        960.0, 980.0, 1010.0, 1040.0, 1090.0, 1120.0,
        1120.0, 1100.0, 1070.0, 1050.0, 1060.0, 1075.0,
        1080.0, 1065.0, 1040.0, 1020.0, 1000.0, 1010.0,
        1020.0, 1030.0, 1040.0,
    ]
    ticks = _make_ticks(ts, bids, 1.5, ps)
    sigs = np.zeros(n, dtype=np.int8)
    sl_a = np.full(n, 25.0, dtype=np.float64)
    tp_a = np.full(n, 100.0, dtype=np.float64)
    sigs[0] = SIGNAL_LONG          # before min_entry_timestamp -> ignored
    sigs[2] = SIGNAL_LONG
    sigs[7] = SIGNAL_SHORT
    sigs[12] = SIGNAL_LONG
    sigs[15] = SIGNAL_FORCE_EXIT
    sigs[18] = SIGNAL_LONG
    sigs[21] = SIGNAL_SHORT
    sigs[26] = SIGNAL_LONG
    sigs[31] = SIGNAL_SHORT
    sigs[38] = SIGNAL_LONG
    min_ts = ts[2]

    for use_slip in (True, False):
        for enf_sub in (True, False):
            for close_end in (True, False):
                ref, ref_cnt = run_all_payoff_architectures(
                    ticks=ticks, signals=sigs, pip_size=ps, pip_value=pv,
                    sl_pips=sl_a, tp_pips=tp_a, use_slippage=use_slip,
                    close_at_end=close_end, commission_pips=comm,
                    entry_slippage_pips=slip, min_entry_timestamp=min_ts,
                    enforce_subsequent_tick=enf_sub, target_risk_usd=75.0,
                    min_lot=0.01, max_lot=2.0, fixed_lot=0.20,
                    sizing_mode="atr_norm", is_weekend_cut=False, arch_indices=(0,),
                )
                got = run_giveback_engine(
                    ticks=ticks, signals=sigs, trigger_r=999.0, lock_net_r=0.0, arch_idx=0,
                    pip_size=ps, pip_value=pv, sl_pips=sl_a, tp_pips=tp_a,
                    use_slippage=use_slip, close_at_end=close_end,
                    commission_pips=comm, entry_slippage_pips=slip,
                    min_entry_timestamp=min_ts, enforce_subsequent_tick=enf_sub,
                    target_risk_usd=75.0, min_lot=0.01, max_lot=2.0, fixed_lot=0.20,
                    sizing_mode="atr_norm", is_weekend_cut=False,
                )
                assert len(got) == ref_cnt and ref_cnt > 0
                assert np.array_equal(got, ref), f"GB_00 mismatch slip={use_slip} enf={enf_sub} close={close_end}"

    # Suite 2: Long & Short BE / positive-lock trigger, next-tick activation, gap slippage, EXIT_REASON_TRAIL_BE == 4
    # Long: entry@1 ask=1000.0 (spread=0, slip=0), sl=20.0 -> sl0=980.0, tp=80.0 (4.0R), comm=1.0 -> be_fee=1001.0
    # Tick 2: bid=1030.0 (+1.50R) -> arms lock for GB_01_T15_BE (cand_sl=1001.0) ONLY for tick 3+
    # Tick 3: bid=1000.5 (below 1001.0) -> GB_01 exits EXIT_REASON_TRAIL_BE=4 at 1000.5 (gap slip!) net=-0.5p!
    #   Meanwhile GB_02..GB_06 stay open!
    # Tick 4: bid=1040.0 (+2.00R) -> arms GB_02 (cand_sl=1001.0) and GB_03 (cand_sl=1006.0)
    # Tick 5: bid=1005.0 -> GB_03 exits TRAIL_BE at 1005.0 (net=+4.0p=+0.20R); GB_02 still open!
    # Tick 6: bid=1050.0 (+2.50R) -> arms GB_04 (1001.0) and GB_05 (1011.0)
    # Tick 7: bid=1011.0 -> GB_05 exits TRAIL_BE at 1011.0 (net=+10.0p=+0.50R)
    # Tick 8: bid=1060.0 (+3.00R) -> arms GB_06 (1011.0)
    # Tick 9: bid=1000.0 -> GB_02, GB_04, GB_06 exit TRAIL_BE; GB_00 still open!
    # Tick 10: bid=979.0 -> GB_00 exits SL=1 at 979.0
    bids_l = [1000.0, 1000.0, 1030.0, 1000.5, 1040.0, 1005.0, 1050.0, 1011.0, 1060.0, 1000.0, 979.0]
    ticks_l = _make_ticks([t0 + k * 60_000 for k in range(len(bids_l))], bids_l, 0.0, ps)
    sigs_l = np.zeros(len(bids_l), dtype=np.int8)
    sigs_l[0] = SIGNAL_LONG
    res_l = run_all_giveback_variants(
        ticks_l, sigs_l, pip_size=ps, pip_value=pv, sl_pips=20.0, tp_pips=80.0,
        use_slippage=True, close_at_end=True, commission_pips=1.0, entry_slippage_pips=0.0,
        enforce_subsequent_tick=True, target_risk_usd=75.0, min_lot=0.01, max_lot=2.0,
        sizing_mode="atr_norm", is_weekend_cut=False,
    )
    assert res_l["GB_00_NONE_BASE"][0]["exit_reason"] == EXIT_REASON_SL
    assert res_l["GB_00_NONE_BASE"][0]["exit_time"] == t0 + 10 * 60_000
    assert res_l["GB_01_T15_BE"][0]["exit_reason"] == EXIT_REASON_TRAIL_BE
    assert res_l["GB_01_T15_BE"][0]["exit_time"] == t0 + 3 * 60_000
    assert abs(float(res_l["GB_01_T15_BE"][0]["weighted_pips"]) - (-0.5)) < 1e-9  # gap 1000.5 - 1000.0 - 1.0
    assert res_l["GB_03_T20_LOCK025"][0]["exit_reason"] == EXIT_REASON_TRAIL_BE
    assert res_l["GB_03_T20_LOCK025"][0]["exit_time"] == t0 + 5 * 60_000
    assert abs(float(res_l["GB_03_T20_LOCK025"][0]["weighted_pips"]) - 4.0) < 1e-9
    assert res_l["GB_05_T25_LOCK050"][0]["exit_reason"] == EXIT_REASON_TRAIL_BE
    assert res_l["GB_05_T25_LOCK050"][0]["exit_time"] == t0 + 7 * 60_000
    assert abs(float(res_l["GB_05_T25_LOCK050"][0]["weighted_pips"]) - 10.0) < 1e-9
    assert res_l["GB_02_T20_BE"][0]["exit_reason"] == EXIT_REASON_TRAIL_BE
    assert res_l["GB_02_T20_BE"][0]["exit_time"] == t0 + 9 * 60_000
    assert res_l["GB_04_T25_BE"][0]["exit_reason"] == EXIT_REASON_TRAIL_BE
    assert res_l["GB_04_T25_BE"][0]["exit_time"] == t0 + 9 * 60_000
    assert res_l["GB_06_T30_LOCK050"][0]["exit_reason"] == EXIT_REASON_TRAIL_BE
    assert res_l["GB_06_T30_LOCK050"][0]["exit_time"] == t0 + 9 * 60_000

    # Suite 3: Mirror Short test (exact symmetric triggers, zero premature triggers below 1.50R)
    bids_s = [1000.0, 1000.0, 970.5, 1000.0, 960.0, 994.0, 950.0]  # tick2=+1.475R (<1.50R!) -> NO trigger!
    ticks_s = _make_ticks([t0 + k * 60_000 for k in range(len(bids_s))], bids_s, 0.0, ps)
    sigs_s = np.zeros(len(bids_s), dtype=np.int8)
    sigs_s[0] = SIGNAL_SHORT
    res_s = run_all_giveback_variants(
        ticks_s, sigs_s, pip_size=ps, pip_value=pv, sl_pips=20.0, tp_pips=80.0,
        use_slippage=False, close_at_end=True, commission_pips=1.0, entry_slippage_pips=0.0,
        enforce_subsequent_tick=True, target_risk_usd=75.0, min_lot=0.01, max_lot=2.0,
        sizing_mode="atr_norm", is_weekend_cut=False,
    )
    # Because tick 2 only hit +1.475R, GB_01 MUST NOT exit at tick 3 (1000.0)!
    # Tick 4 hits +2.00R -> arms GB_01/02/03; tick 5 hits 994.0 (<= 994.0 cand_sl for LOCK025, < 999.0 for BE)
    assert res_s["GB_01_T15_BE"][0]["exit_time"] == t0 + 6 * 60_000
    assert res_s["GB_01_T15_BE"][0]["exit_reason"] == EXIT_REASON_SIGNAL
    assert res_s["GB_03_T20_LOCK025"][0]["exit_time"] == t0 + 5 * 60_000
    assert res_s["GB_03_T20_LOCK025"][0]["exit_reason"] == EXIT_REASON_TRAIL_BE
    assert abs(float(res_s["GB_03_T20_LOCK025"][0]["weighted_pips"]) - 5.0) < 1e-9  # +0.25R exact net of 1p comm!

    # Suite 4: Non-lookahead & valid-side quote guard
    # Case 4a: Huge spread on trigger tick where bid reaches +1.50R? Impossible if mark_px=bid & comm small;
    #   use large commission (40p on sl=20p -> be_fee=1040.0 > b=1030.0) so valid_side is FALSE on tick 2!
    #   Ensure lock is NOT armed illegally on tick 2 (would otherwise trigger instant exit at tick 3 bid=1031!).
    ticks_vg = _make_ticks([t0, t0 + 60_000, t0 + 120_000, t0 + 180_000, t0 + 240_000], [1000.0, 1000.0, 1030.0, 1031.0, 1045.0], 0.0, ps)
    tr_vg = run_giveback_engine(
        ticks_vg, np.array([1, 0, 0, 0, 0], dtype=np.int8), trigger_r=1.50, lock_net_r=0.0,
        pip_size=ps, pip_value=pv, sl_pips=20.0, tp_pips=80.0,
        use_slippage=False, close_at_end=True, commission_pips=40.0, entry_slippage_pips=0.0,
        enforce_subsequent_tick=True,
    )
    # Lock waits until tick 4 (b=1045 > cand_sl=1040), so trade stays alive and exits at end (SIGNAL=3)
    assert tr_vg[0]["exit_reason"] == EXIT_REASON_SIGNAL and tr_vg[0]["exit_time"] == t0 + 240_000

    # Case 4b: Same-tick TP/SL precedes arming (if TP hits on trigger tick, exits EXIT_REASON_TP=2)
    ticks_tp = _make_ticks([t0, t0 + 60_000, t0 + 120_000], [1000.0, 1000.0, 1080.0], 0.0, ps)
    tr_tp = run_giveback_engine(
        ticks_tp, np.array([1, 0, 0], dtype=np.int8), trigger_r=1.50, lock_net_r=0.50,
        pip_size=ps, pip_value=pv, sl_pips=20.0, tp_pips=80.0,
        use_slippage=False, close_at_end=True, commission_pips=1.0, entry_slippage_pips=0.0,
        enforce_subsequent_tick=True,
    )
    assert tr_tp[0]["exit_reason"] == EXIT_REASON_TP

    # Case 4c: Next-tick non-lookahead check — prefix truncation bit-for-bit equality
    rng = np.random.default_rng(20261227)
    ns = 4000
    ts_r = t0 + np.arange(ns, dtype=np.int64) * 60_000
    b_r = 15000.0 + np.cumsum(rng.normal(0.0, 4.0, ns))
    ticks_r = _make_ticks(ts_r, b_r, 1.5, ps)
    sigs_r = np.zeros(ns, dtype=np.int8)
    for k in range(30, ns - 10, 90):
        sigs_r[k] = SIGNAL_LONG if ((k // 90) % 2 == 0) else SIGNAL_SHORT
    full_r = run_all_giveback_variants(
        ticks_r, sigs_r, pip_size=ps, pip_value=pv, sl_pips=25.0, tp_pips=100.0,
        use_slippage=True, close_at_end=True, commission_pips=1.0, entry_slippage_pips=0.2,
        enforce_subsequent_tick=True,
    )
    for frac in (0.35, 0.70):
        cut = int(ns * frac)
        t_cut = int(ts_r[cut - 1])
        part_r = run_all_giveback_variants(
            ticks_r[:cut], sigs_r[:cut], pip_size=ps, pip_value=pv, sl_pips=25.0, tp_pips=100.0,
            use_slippage=True, close_at_end=True, commission_pips=1.0, entry_slippage_pips=0.2,
            enforce_subsequent_tick=True,
        )
        for vid in GIVEBACK_VARIANT_IDS:
            f_sub = full_r[vid][full_r[vid]["exit_time"] < t_cut]
            p_sub = part_r[vid][part_r[vid]["exit_time"] < t_cut]
            assert np.array_equal(f_sub, p_sub), f"Causality mismatch on {vid} frac={frac}"

    # Verify early-exit slot release: GB_01 stops out at tick 3 -> admits new signal at tick 4!
    sigs_rel = np.zeros(len(bids_l), dtype=np.int8)
    sigs_rel[0] = SIGNAL_LONG
    sigs_rel[3] = SIGNAL_LONG  # fires on the exact tick GB_01 closes TRAIL_BE -> enters tick 4!
    res_rel = run_all_giveback_variants(
        ticks_l, sigs_rel, pip_size=ps, pip_value=pv, sl_pips=20.0, tp_pips=80.0,
        use_slippage=True, close_at_end=True, commission_pips=1.0, entry_slippage_pips=0.0,
        enforce_subsequent_tick=True,
    )
    assert len(res_rel["GB_00_NONE_BASE"]) == 1
    assert len(res_rel["GB_01_T15_BE"]) == 2
    assert res_rel["GB_01_T15_BE"][1]["entry_time"] == t0 + 4 * 60_000

    # Zero bare currency check on own source
    src = Path(__file__).read_text(encoding="utf-8")
    assert chr(36) not in src, "Forbidden bare currency char found in tick_giveback_engine.py"

    return {
        "suite_1_gb00_arch00_parity": "PASS",
        "suite_2_long_locks_trail_be_and_gap": "PASS",
        "suite_3_short_no_premature_trigger": "PASS",
        "suite_4_valid_side_tp_first_and_causality": "PASS",
        "variants": len(GIVEBACK_VARIANTS),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Isolated Tick-Exact Giveback Engine")
    parser.add_argument("--self-test", action="store_true", help="Run all giveback engine self-tests.")
    args = parser.parse_args()
    if args.self_test:
        print("TICK_GIVEBACK_ENGINE_SELF_TEST_PASS", run_self_test(), flush=True)
        return 0
    print(f"Tick Giveback Engine ready ({len(GIVEBACK_VARIANTS)} variants).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
