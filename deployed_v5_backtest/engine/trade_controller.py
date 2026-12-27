#!/usr/bin/env python3
"""
================================================================================
  INSTITUTIONAL TRADE CONTROLLER & CONCURRENCY RISK GOVERNOR (FLIPPED LOGIC)
================================================================================
Core Philosophy: "Cut Your Losses Early & Let Your Winners Run"

Rules Enforced:
1. Hard Capacity Cap: Maximum 20 simultaneous active trades at any point in time.
2. Signal Ingestion with Flipped Dynamic Room-Making:
   - When a new trade signal arrives and open positions < 20:
     -> Accept and execute the trade immediately (Direct Acceptance).
   - When open positions == 20 (Capacity Full):
     -> Check existing active trades:
        a) Max Holding Expiration (>= 24h):
           -> Any zombie trade exceeding 24 hours is closed immediately to prevent
              indefinite capital blockage.
        b) CUT LOSING TRADES TO MAKE ROOM (Flipped Mechanism):
           -> Tier 1: Check if any trade has TIMED OUT (>= 4 hours) AND is IN LOSS
              (unrealized PnL <= 0):
              -> Close that stagnant losing trade early at current market price!
              -> Free the slot and execute the fresh incoming high-expectancy trade!
           -> Tier 2: If no trade has timed out yet, but active trades are in loss
              (unrealized PnL < 0):
              -> Cut the worst performing losing trade (deepest drawdown) to make room!
              -> Free the slot and execute the fresh incoming trade!
        c) PROTECT RUNNING WINNERS (Let Winners Run):
           -> Active trades currently IN PROFIT (unrealized PnL > 0) are STRICTLY
              SHIELDED from early closure so they can reach full Take Profit.
        d) All Active Trades in Profit:
           -> If ALL 20 active trades are in profit, DO NOT interrupt any winner.
           -> QUASH (REJECT) the incoming trade signal!
3. Continuous Mark-to-Market & SL/TP Management:
   - Monitors live prices, tracks floating PnL, and expires trades on natural SL/TP hits.
================================================================================
"""

from __future__ import annotations
import sys
import time
import datetime
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass, field
import pandas as pd
import numpy as np

class TradeTrajectoryPredictor:
    """Self-contained trade trajectory probability estimator."""

    def __init__(self, default_base_winrate: float = 0.50):
        self.default_base_winrate = float(default_base_winrate)

    def predict(
        self,
        sl_pips: float,
        tp_pips: float,
        current_pips: float,
        base_winrate: Optional[float] = None,
        hold_hours: Optional[float] = None,
    ) -> Dict[str, Any]:
        sl = max(0.1, float(sl_pips))
        tp = max(0.1, float(tp_pips))
        pnl = float(current_pips)

        p0_tp = float(base_winrate) if base_winrate is not None else (sl / (sl + tp) if sl + tp > 0 else 0.50)
        p0_sl = 1.0 - p0_tp

        if pnl > 0:
            p = min(1.0, max(0.0, pnl / tp))
            prob_tp = p0_tp + (1.0 - p0_tp) * (p ** 0.72)
            prob_tp = min(0.999, max(0.001, prob_tp))
            prob_retrace_be = (1.0 - p) ** 0.88
            prob_collapse_sl = p0_sl * ((1.0 - p) ** 1.35)
            return {
                "regime": "PROFIT",
                "prob_hit_tp_pct": round(prob_tp * 100.0, 1),
                "prob_recover_be_pct": 100.0,
                "prob_retrace_be_pct": round(prob_retrace_be * 100.0, 1),
                "prob_collapse_sl_pct": round(prob_collapse_sl * 100.0, 1),
                "verdict": "LET_RUN_TO_TP",
            }

        d = min(1.0, max(0.0, abs(pnl) / sl))
        prob_be = (1.0 - d) ** 0.84
        prob_tp_from_d = p0_tp * ((1.0 - d) ** 1.45)
        return {
            "regime": "LOSS",
            "drawdown_depth_pct": round(d * 100.0, 1),
            "prob_recover_be_pct": round(prob_be * 100.0, 1),
            "prob_hit_tp_pct": round(prob_tp_from_d * 100.0, 1),
            "verdict": "CUT_FOR_ROOM" if d >= 0.50 else "HOLD_OR_CUT",
        }

    def predict_trade_object(
        self,
        trade: Any,
        current_price: Optional[float] = None,
        current_time_ms: Optional[int] = None,
    ) -> Dict[str, Any]:
        entry_p = float(getattr(trade, "entry_price", 0.0) or 0.0)
        curr_p_raw = current_price if current_price is not None else getattr(trade, "current_price", 0.0)
        curr_p = float(curr_p_raw) if curr_p_raw is not None else 0.0
        if curr_p <= 0.0:
            curr_p = entry_p

        sym_clean = str(getattr(trade, "symbol", "")).split(".")[0].upper()
        pip_size = PIP_SIZES.get(sym_clean, 0.0001) or 0.0001
        direction = int(getattr(trade, "direction", 1) or 1)

        if entry_p > 0.0 and curr_p > 0.0:
            cur_pips = ((curr_p - entry_p) / pip_size) if direction == 1 else ((entry_p - curr_p) / pip_size)
        else:
            cur_pips = float(getattr(trade, "unrealized_pips", 0.0) or 0.0)

        entry_ms = getattr(trade, "entry_time_ms", None)
        if current_time_ms is not None:
            now_ms = int(current_time_ms)
        elif getattr(trade, "exit_time_ms", 0):
            now_ms = int(trade.exit_time_ms)
        else:
            now_ms = int(time.time() * 1000)

        hold_hrs = max(0.0, (now_ms - int(entry_ms)) / 3_600_000.0) if entry_ms is not None else 1.0
        sl_pips = float(getattr(trade, "sl_pips", 20.0) or 20.0)
        tp_pips = float(getattr(trade, "tp_pips", 40.0) or 40.0)
        return self.predict(sl_pips, tp_pips, cur_pips, hold_hours=hold_hrs)

# Pip values in USD per standard 1.00 lot (100,000 units) matching tick_engine/core/config.py
PIP_VALUES_PER_LOT_USD: Dict[str, float] = {
    "EURUSD": 10.00,
    "GBPUSD": 10.00,
    "AUDUSD": 10.00,
    "NZDUSD": 10.00,
    "USDJPY": 6.34,
    "GBPJPY": 6.34,
    "EURJPY": 6.34,
    "AUDJPY": 6.34,
    "USDCAD": 7.12,
    "AUDCAD": 7.12,
    "NZDCAD": 7.12,
    "USDCHF": 12.25,
    "GBPCHF": 12.25,
    "EURGBP": 11.99,
    "EURNZD": 5.56,
    "AUDNZD": 5.56,
}

PIP_SIZES: Dict[str, float] = {
    "AUDJPY": 0.01,
    "EURJPY": 0.01,
    "GBPJPY": 0.01,
    "USDJPY": 0.01,
    "EURUSD": 0.0001,
    "GBPUSD": 0.0001,
    "USDCAD": 0.0001,
    "GBPCHF": 0.0001,
    "AUDCAD": 0.0001,
    "EURNZD": 0.0001,
    "AUDNZD": 0.0001,
    "EURGBP": 0.0001,
    "NZDCAD": 0.0001,
    "AUDUSD": 0.0001,
    "NZDUSD": 0.0001,
    "USDCHF": 0.0001,
}

@dataclass
class Trade:
    trade_id: str
    symbol: str
    strategy_name: str
    direction: int            # 1 for Long (Buy), -1 for Short (Sell)
    entry_price: float
    sl_price: float
    tp_price: float
    sl_pips: float
    tp_pips: float
    lot_size: float
    entry_time_ms: int
    timeout_duration_ms: int  # Max holding duration threshold before considered stagnant (e.g. 4 hours)
    magic: int = 0

    # Dynamic Mark-to-Market State
    current_bid: float = 0.0
    current_ask: float = 0.0
    current_price: float = 0.0
    unrealized_pips: float = 0.0
    unrealized_usd: float = 0.0
    is_closed: bool = False
    exit_time_ms: int = 0
    exit_price: float = 0.0
    exit_reason: str = ""
    realized_pips: float = 0.0
    realized_usd: float = 0.0

    @property
    def unrealized_pnl_usd(self) -> float:
        return self.unrealized_usd

    @unrealized_pnl_usd.setter
    def unrealized_pnl_usd(self, val: float) -> None:
        self.unrealized_usd = val

    @property
    def realized_pnl_usd(self) -> float:
        return self.realized_usd

    @realized_pnl_usd.setter
    def realized_pnl_usd(self, val: float) -> None:
        self.realized_usd = val

    @property
    def timeout_timestamp_ms(self) -> int:
        return self.entry_time_ms + self.timeout_duration_ms

    def is_timed_out(self, current_time_ms: int) -> bool:
        """Returns True if the trade has exceeded its designated holding duration."""
        if self.timeout_duration_ms <= 0:
            return False
        return current_time_ms >= self.timeout_timestamp_ms

    def is_in_profit(self) -> bool:
        """Returns True if current floating unrealized PnL is strictly positive."""
        return self.unrealized_pips > 0.0

    def is_in_loss(self) -> bool:
        """Returns True if current floating unrealized PnL is negative or zero."""
        return self.unrealized_pips <= 0.0

    @property
    def loss_depth_ratio(self) -> float:
        """Returns fraction (0.0 to 1.0+) of Stop Loss distance traversed in loss."""
        if self.unrealized_pips >= 0.0 or self.sl_pips <= 0.0:
            return 0.0
        return abs(self.unrealized_pips) / self.sl_pips

    @property
    def loss_depth_pct(self) -> float:
        """Returns percentage (0.0% to 100.0%+) of Stop Loss distance traversed in loss."""
        return round(self.loss_depth_ratio * 100.0, 1)

    @property
    def is_50pct_loss(self) -> bool:
        """Returns True if trade has traversed at least 50% on the path to Stop Loss."""
        return self.loss_depth_ratio >= (0.50 - 1e-9)

    def update_price(self, bid: float, ask: float) -> None:
        """Updates live mark-to-market prices and unrealized PnL."""
        self.current_bid = bid
        self.current_ask = ask
        sym_clean = str(self.symbol).split(".")[0].upper()
        pip_size = PIP_SIZES.get(sym_clean, 0.0001)
        pip_val_usd = PIP_VALUES_PER_LOT_USD.get(sym_clean, 10.00) * self.lot_size

        if self.direction == 1:
            self.current_price = bid
            self.unrealized_pips = (bid - self.entry_price) / pip_size
        else:
            self.current_price = ask
            self.unrealized_pips = (self.entry_price - ask) / pip_size

        self.unrealized_usd = self.unrealized_pips * pip_val_usd

    def check_sl_tp(self, bid: float, ask: float) -> Optional[Tuple[str, float]]:
        """Checks if current tick triggers Stop Loss or Take Profit."""
        if self.direction == 1:
            if self.sl_price > 0 and bid <= self.sl_price:
                return "SL_HIT", bid
            if self.tp_price > 0 and bid >= self.tp_price:
                return "TP_HIT", bid
        else:
            if self.sl_price > 0 and ask >= self.sl_price:
                return "SL_HIT", ask
            if self.tp_price > 0 and ask <= self.tp_price:
                return "TP_HIT", ask
        return None


class TradeController:
    """
    Institutional Trade Controller enforcing configurable concurrency cap (default 20 slots)
    and 50%-loss room-making rules: "Cut >=50% SL Losers for Room, Protect <50% Losers & Winners".

    Setting `default_timeout_hours=0.0` and `max_holding_hours=0.0` disables timer-based
    timeouts cleanly while keeping `enable_room_making_quash=True` capacity management active.
    """

    def __init__(
        self,
        max_concurrent_trades: int = 20,
        default_timeout_hours: float = 4.0,
        starting_equity: float = 5000.00,
        enable_active_loss_pruning: bool = True,
        max_holding_hours: float = 24.0,
        enable_room_making_quash: bool = True,
        verbose: bool = False,
        **kwargs
    ):
        self.max_concurrent_trades = int(max_concurrent_trades)
        self.default_timeout_ms = int(float(default_timeout_hours) * 3600 * 1000) if default_timeout_hours and default_timeout_hours > 0 else 0
        self.max_holding_ms = int(float(max_holding_hours) * 3600 * 1000) if max_holding_hours and max_holding_hours > 0 else 0
        self.starting_equity = float(starting_equity)
        self.current_equity = float(starting_equity)
        self.peak_equity = float(starting_equity)
        self.enable_active_loss_pruning = bool(enable_active_loss_pruning)
        self.enable_room_making_quash = bool(enable_room_making_quash)
        self.min_loss_cut_ratio = float(kwargs.get("min_loss_cut_ratio", 0.50))
        self.room_making_priority_fn = kwargs.get("room_making_priority_fn", None)
        self.verbose = verbose

        # Active trade registry: trade_id -> Trade
        self.active_trades: Dict[str, Trade] = {}
        # Closed trade ledger
        self.closed_trades: List[Trade] = []

        # Audit counters
        self.total_signals_received: int = 0
        self.trades_accepted_direct: int = 0
        self.trades_accepted_via_room_making: int = 0
        self.signals_quashed_capacity_full: int = 0
        self.loss_cuts_for_room_count: int = 0
        self.winning_trades_protected_count: int = 0
        self.max_holding_expired_count: int = 0

        # Backwards compatibility aliases
        self.early_profit_closes_count: int = 0
        self.salvage_loss_closes_count: int = 0
        self.losing_trades_protected_count: int = 0

        self.predictor = TradeTrajectoryPredictor()

    def set_room_making_priority_fn(self, fn: Any) -> None:
        """Sets an optional cluster-aware priority selector for >=50% loss room-making cuts."""
        self.room_making_priority_fn = fn

    def _select_loss_50_candidate(
        self,
        candidates: List[Trade],
        incoming_symbol: str = "",
        incoming_direction: int = 0,
    ) -> Trade:
        """Selects which >=50% losing trade to cut, using custom priority hook if provided."""
        default_pick = min(candidates, key=lambda t: (t.unrealized_pips, -t.loss_depth_ratio))
        if self.room_making_priority_fn is not None and len(candidates) >= 2:
            try:
                picked = self.room_making_priority_fn(candidates, incoming_symbol, incoming_direction)
                if picked in candidates:
                    return picked
            except Exception:
                pass
        return default_pick

    @property
    def open_trade_count(self) -> int:
        return len(self.active_trades)

    @property
    def has_free_slot(self) -> bool:
        return len(self.active_trades) < self.max_concurrent_trades

    # --------------------------------------------------------------------------
    # 1. LIVE TICK UPDATE & NATURAL SL/TP EVALUATION
    # --------------------------------------------------------------------------
    def on_tick(self, symbol: str, bid: float, ask: float, timestamp_ms: int) -> List[Trade]:
        """
        Updates mark-to-market prices for all open positions of this symbol.
        Automatically closes positions that hit SL or TP naturally.
        """
        closed_this_tick: List[Trade] = []
        trades_to_close: List[Tuple[str, str, float]] = []

        sym_clean = str(symbol).split(".")[0].upper()

        for trade_id, trade in list(self.active_trades.items()):
            if str(trade.symbol).split(".")[0].upper() != sym_clean:
                continue

            trade.update_price(bid, ask)
            sl_tp_res = trade.check_sl_tp(bid, ask)
            if sl_tp_res:
                reason, exit_price = sl_tp_res
                trades_to_close.append((trade_id, reason, exit_price))

        for trade_id, reason, exit_price in trades_to_close:
            closed_trade = self._close_position(trade_id, exit_price, reason, timestamp_ms)
            if closed_trade:
                closed_this_tick.append(closed_trade)

        return closed_this_tick

    # --------------------------------------------------------------------------
    # 2. SIGNAL INGESTION & FLIPPED DYNAMIC ROOM-MAKING LOGIC
    # --------------------------------------------------------------------------
    def on_new_signal(
        self,
        symbol: str,
        strategy_name: str,
        direction: int,
        entry_price: float,
        sl_pips: float,
        tp_pips: float,
        timestamp_ms: Optional[int] = None,
        lot_size: float = 0.03,
        timeout_hours: Optional[float] = None,
        magic: int = 0,
        trade_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Evaluates an incoming trade signal under the 20-slot Trade Control rules.
        """
        self.total_signals_received += 1
        sym_clean = str(symbol).split(".")[0].upper()
        pip_size = PIP_SIZES.get(sym_clean, 0.0001)
        ts_ms = int(timestamp_ms) if timestamp_ms is not None else int(time.time() * 1000)

        # Compute SL / TP prices
        if direction == 1:
            sl_price = entry_price - (sl_pips * pip_size) if sl_pips > 0 else 0.0
            tp_price = entry_price + (tp_pips * pip_size) if tp_pips > 0 else 0.0
        else:
            sl_price = entry_price + (sl_pips * pip_size) if sl_pips > 0 else 0.0
            tp_price = entry_price - (tp_pips * pip_size) if tp_pips > 0 else 0.0

        if timeout_hours is not None:
            timeout_ms = int(float(timeout_hours) * 3600 * 1000) if timeout_hours > 0 else 0
        else:
            timeout_ms = self.default_timeout_ms
        trade_id = trade_id or f"{symbol}_{strategy_name}_{ts_ms}_{self.total_signals_received}"

        new_trade = Trade(
            trade_id=trade_id,
            symbol=symbol,
            strategy_name=strategy_name,
            direction=direction,
            entry_price=entry_price,
            sl_price=sl_price,
            tp_price=tp_price,
            sl_pips=sl_pips,
            tp_pips=tp_pips,
            lot_size=lot_size,
            entry_time_ms=ts_ms,
            timeout_duration_ms=timeout_ms,
            magic=magic
        )

        # ----------------------------------------------------------------------
        # CASE 1: Open Trades < 20 (Room is Available)
        # ----------------------------------------------------------------------
        if len(self.active_trades) < self.max_concurrent_trades:
            self.active_trades[trade_id] = new_trade
            self.trades_accepted_direct += 1
            if self.verbose:
                print(f"[TRADE CONTROLLER] -> ACCEPTED (Direct): {symbol} {strategy_name} ({direction:+d}). Open: {self.open_trade_count}/{self.max_concurrent_trades}")
            return {
                "status": "ACCEPTED_DIRECT",
                "trade_id": trade_id,
                "message": f"Slot available. Trade placed directly ({self.open_trade_count}/{self.max_concurrent_trades} open).",
                "new_trade": new_trade,
                "closed_trade": None
            }

        # ----------------------------------------------------------------------
        # CASE 2: Capacity Full (>= max_concurrent_trades)
        # ----------------------------------------------------------------------
        if not self.enable_room_making_quash:
            self.winning_trades_protected_count += sum(1 for t in self.active_trades.values() if t.is_in_profit())
            self.losing_trades_protected_count += sum(1 for t in self.active_trades.values() if not t.is_in_profit())
            self.signals_quashed_capacity_full += 1
            if self.verbose:
                print(f"[TRADE CONTROLLER] -> QUEUED (Room-making quash disabled, capacity {self.open_trade_count}/{self.max_concurrent_trades}): {symbol} {strategy_name}.")
            return {
                "status": "QUEUED_UNDER_50PCT",
                "trade_id": trade_id,
                "message": f"Capacity {self.open_trade_count}/{self.max_concurrent_trades} full and room-making quash disabled. Signal held in queue.",
                "new_trade": None,
                "closed_trade": None,
            }

        # Step 2.1: Identify candidates that have fallen at least 50% on the path to Stop Loss
        # User Rule: Only trades that crossed >= 50% loss may be cut to make room.
        # Under 50% loss: Protect the trade, do NOT cut, and queue incoming signals instead!
        # Winning trades (> 0 pips) are strictly PROTECTED and can NEVER be quashed.
        loss_cut_threshold = self.min_loss_cut_ratio - 1e-9
        loss_50_candidates = [
            t for t in self.active_trades.values()
            if t.unrealized_pips < 0 and t.loss_depth_ratio >= loss_cut_threshold
        ]

        # Count protected trades
        self.winning_trades_protected_count += sum(1 for t in self.active_trades.values() if t.is_in_profit())
        self.losing_trades_protected_count += sum(
            1 for t in self.active_trades.values()
            if t.unrealized_pips <= 0 and t.loss_depth_ratio < loss_cut_threshold
        )

        # ----------------------------------------------------------------------
        # Subcase 2A: Found active trades with >= 50% loss -> CUT THE HIGHEST LOSS!
        # ----------------------------------------------------------------------
        if len(loss_50_candidates) > 0:
            # Pick candidate to cut (cluster-aware priority hook when >=2 candidates, else highest loss)
            candidate = self._select_loss_50_candidate(loss_50_candidates, symbol, direction)

            exit_price = candidate.current_price if candidate.current_price > 0 else candidate.entry_price
            closed_trade = self._close_position(
                trade_id=candidate.trade_id,
                exit_price=exit_price,
                reason="LOSS_50PCT_CUT_ROOM_MADE",
                timestamp_ms=ts_ms
            )

            # Slot freed! Place the new incoming high-expectancy trade
            self.active_trades[trade_id] = new_trade
            self.trades_accepted_via_room_making += 1
            self.loss_cuts_for_room_count += 1
            self.salvage_loss_closes_count += 1

            if self.verbose:
                print(f"[TRADE CONTROLLER] -> ROOM MADE (Highest Loss Cut)! Cut {candidate.loss_depth_pct:.1f}% losing trade on {candidate.symbol} ({candidate.strategy_name}) at {candidate.realized_pips:.1f}p (${candidate.realized_usd:.2f}) to execute fresh trade: {symbol} {strategy_name}. Open: {self.open_trade_count}/{self.max_concurrent_trades}")

            return {
                "status": "ACCEPTED_ROOM_MADE",
                "trade_id": trade_id,
                "message": f"Capacity was {self.max_concurrent_trades}/{self.max_concurrent_trades}. Highest-loss trade {candidate.trade_id} ({candidate.loss_depth_pct:.1f}% to SL) cut at {candidate.realized_pips:.1f}p to make room for fresh trade.",
                "new_trade": new_trade,
                "closed_trade": closed_trade
            }

        # ----------------------------------------------------------------------
        # Subcase 2B: ALL active trades are under 50% loss (or in profit)
        # Rule: DO NOT add new trade, but KEEP IN QUEUE!
        # ----------------------------------------------------------------------
        self.signals_quashed_capacity_full += 1
        if self.verbose:
            print(f"[TRADE CONTROLLER] -> QUEUED (All Active Positions < 50% Loss): {symbol} {strategy_name}. {self.max_concurrent_trades} slots full, active trades protected. Routed to pending signal queue.")

        return {
            "status": "QUEUED_UNDER_50PCT",
            "trade_id": trade_id,
            "message": f"Capacity {self.max_concurrent_trades}/{self.max_concurrent_trades} full. All active trades are in profit or under 50% loss threshold ({self.min_loss_cut_ratio*100:.0f}%). Signal held in queue.",
            "new_trade": None,
            "closed_trade": None
        }

    # --------------------------------------------------------------------------
    # 3. INTERNAL POSITION CLOSURE & LEDGER ACCOUNTING
    # --------------------------------------------------------------------------
    def _close_position(
        self,
        trade_id: str,
        exit_price: float,
        reason: str,
        timestamp_ms: int
    ) -> Optional[Trade]:
        """Closes an active position and registers realized cash to equity."""
        if trade_id not in self.active_trades:
            return None

        trade = self.active_trades.pop(trade_id)
        sym_clean = str(trade.symbol).split(".")[0].upper()
        pip_size = PIP_SIZES.get(sym_clean, 0.0001)
        pip_val_usd = PIP_VALUES_PER_LOT_USD.get(sym_clean, 10.00) * trade.lot_size

        if trade.direction == 1:
            realized_pips = (exit_price - trade.entry_price) / pip_size
        else:
            realized_pips = (trade.entry_price - exit_price) / pip_size

        realized_usd = realized_pips * pip_val_usd

        trade.is_closed = True
        trade.exit_time_ms = timestamp_ms
        trade.exit_price = exit_price
        trade.exit_reason = reason
        trade.realized_pips = realized_pips
        trade.realized_usd = realized_usd

        self.closed_trades.append(trade)
        self.current_equity += realized_usd
        if self.current_equity > self.peak_equity:
            self.peak_equity = self.current_equity

        return trade

    # --------------------------------------------------------------------------
    # 4. INSPECTION & REPORTING HELPERS
    # --------------------------------------------------------------------------
    def get_highest_loss_50pct_candidate(
        self,
        incoming_symbol: str = "",
        incoming_direction: int = 0,
    ) -> Optional[Trade]:
        """Returns the prioritized active trade among those that crossed >= 50% to SL."""
        if not self.enable_room_making_quash:
            return None
        candidates = [
            t for t in self.active_trades.values()
            if t.unrealized_pips < 0 and t.loss_depth_ratio >= (self.min_loss_cut_ratio - 1e-9)
        ]
        if not candidates:
            return None
        return self._select_loss_50_candidate(candidates, incoming_symbol, incoming_direction)

    def predict_active_trade(
        self,
        trade_id: str,
        current_price: Optional[float] = None,
        current_time_ms: Optional[int] = None,
    ) -> Optional[Dict[str, Any]]:
        """Predicts target-hit and breakeven recovery probabilities for an open position."""
        trade = self.active_trades.get(trade_id)
        if not trade:
            return None
        return self.predictor.predict_trade_object(
            trade, current_price=current_price, current_time_ms=current_time_ms
        )

    def get_open_trades_dataframe(self, current_time_ms: Optional[int] = None) -> pd.DataFrame:
        """Returns clean DataFrame of all currently active trades, their status, and predictive probabilities."""
        records = []
        now_ms = int(current_time_ms) if current_time_ms is not None else int(time.time() * 1000)

        for t in self.active_trades.values():
            hold_hours = (now_ms - t.entry_time_ms) / (3600 * 1000)
            max_hours = t.timeout_duration_ms / (3600 * 1000)
            timed_out = t.is_timed_out(now_ms)
            in_profit = t.is_in_profit()

            pred = self.predictor.predict_trade_object(t, t.current_price, current_time_ms=now_ms)

            if in_profit:
                elig = "NO (Protected Winner: Let Run to TP)"
            elif t.loss_depth_ratio >= (self.min_loss_cut_ratio - 1e-9):
                elig = f"YES (Highest Loss Candidate: {t.loss_depth_pct:.1f}% to SL)"
            else:
                elig = f"NO (Protected: Only {t.loss_depth_pct:.1f}% to SL < 50%)"

            records.append({
                "Trade ID": t.trade_id,
                "Symbol": t.symbol,
                "Strategy": t.strategy_name,
                "Dir": "BUY" if t.direction == 1 else "SELL",
                "Entry Price": t.entry_price,
                "Current Price": t.current_price,
                "Unrealized Pips": round(t.unrealized_pips, 1),
                "Unrealized USD": round(t.unrealized_usd, 2),
                "Hold Hours": round(hold_hours, 2),
                "Max Hours": round(max_hours, 2),
                "Timed Out?": "YES" if timed_out else "NO",
                "In Profit?": "YES" if in_profit else "NO",
                "Loss Depth %": f"{t.loss_depth_pct:.1f}%",
                "P(Hit TP)": f"{pred.get('prob_hit_tp_pct', 50.0):.1f}%",
                "P(Recover BE)": f"{pred.get('prob_recover_be_pct', 100.0):.1f}%",
                "Trajectory Verdict": pred.get("verdict", "HOLD"),
                "Eligible for Room-Making?": elig
            })

        return pd.DataFrame(records)

    def get_controller_metrics(self) -> Dict[str, Any]:
        """Returns comprehensive operational metrics of the controller."""
        n_closed = len(self.closed_trades)
        wins = [t.realized_usd for t in self.closed_trades if t.realized_usd > 0]
        losses = [t.realized_usd for t in self.closed_trades if t.realized_usd < 0]

        total_net = self.current_equity - self.starting_equity
        win_rate = (len(wins) / n_closed * 100.0) if n_closed > 0 else 0.0
        profit_factor = (sum(wins) / abs(sum(losses))) if len(losses) > 0 and sum(losses) != 0 else 0.0

        return {
            "starting_equity": self.starting_equity,
            "current_equity": round(self.current_equity, 2),
            "net_profit_usd": round(total_net, 2),
            "open_positions": self.open_trade_count,
            "max_capacity": self.max_concurrent_trades,
            "total_signals_received": self.total_signals_received,
            "trades_accepted_direct": self.trades_accepted_direct,
            "trades_accepted_via_room_making": self.trades_accepted_via_room_making,
            "loss_cuts_for_room_count": self.loss_cuts_for_room_count,
            "winning_trades_protected_count": self.winning_trades_protected_count,
            "max_holding_expired_count": self.max_holding_expired_count,
            "signals_quashed_capacity_full": self.signals_quashed_capacity_full,
            "closed_trades_total": n_closed,
            "win_rate_pct": round(win_rate, 1),
            "profit_factor": round(profit_factor, 2)
        }
