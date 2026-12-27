#!/usr/bin/env python3
"""
Plan 4: Live Multi-Pair Execution Engine & Broker Bridge Adapters
==================================================================
(`ta_edge_sop/four_frontiers/live_execution_bridge.py`)

Loads all 21 `non_overlapping_fleet` standalone `.py` strategies from
`v5.0/strategies/<SYM>/`, maintains rolling `TICK_DTYPE` ring buffers
(`max_ticks=250_000` per pair), evaluates strictly at closed `M15` bar
boundaries (`T_tick >= T_bar_close`), enforces tick spread guards, applies
`A7_INSTITUTIONAL_STACK` sizing and `A3` currency cluster caps, and routes
`OrderIntent` payloads through:
  1. `PaperTickReplayAdapter`
  2. `MT5JsonFileBridgeAdapter` (atomic `.tmp` -> `.json` spool)
  3. `RestWebhookExecutionAdapter` (JSON HTTP webhook payload matching H1-ONLINE / cTrader)
"""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field
import importlib.util
import json
import os
from pathlib import Path
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import urllib.request
import uuid

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent.parent

from tick_engine.core.config import PIP_SIZES, PIP_VALUES_USD, get_friction_pips  # noqa: E402
from tick_engine.core.engine import SIGNAL_FORCE_EXIT, SIGNAL_LONG, SIGNAL_SHORT, TICK_DTYPE  # noqa: E402
from ta_edge_sop.four_frontiers.plan4_portfolio_allocator import (  # noqa: E402
    ACCOUNT_BASIS_USD,
    CURRENCIES,
    FIXED_LOT_DEFAULT,
    _CausalVolTracker,
    load_fleet_data,
    select_portfolios,
)

M15_MS = 15 * 60_000


@dataclass
class OrderIntent:
    """Canonical order execution intent emitted by `LiveFleetEngine`."""

    intent_id: str
    timestamp_ms: int
    symbol: str
    strategy_id: str
    tier: str
    action: str  # OPEN_LONG, OPEN_SHORT, CLOSE_POSITION, REVERSE_TO_LONG, REVERSE_TO_SHORT
    signal: int  # 1, -1, 2
    direction: int  # 1, -1, 0
    lots: float
    base_lots: float
    a7_weight: float
    sl_pips: float
    tp_pips: float
    bid: float
    ask: float
    spread_pips: float
    max_spread: float
    open_positions_after: int
    currency_exposure: Dict[str, int]
    a2_weight: float = 1.0
    a1_weight: float = 1.0
    a4_weight: float = 1.0
    comment: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class RawSignalEvent:
    """Unfiltered raw bar-close signal emitted by a strategy (for parity verification)."""

    strategy_id: str
    symbol: str
    tick_index: int
    timestamp_ms: int
    signal: int
    sl_pips: float
    tp_pips: float
    spread_pips: float


@dataclass
class OpenPositionState:
    """Active position tracked by `LiveFleetEngine` for cluster/concurrency governance."""

    strategy_id: str
    symbol: str
    direction: int
    lots: float
    entry_ts_ms: int
    entry_price: float
    sl_pips: float
    tp_pips: float

    @property
    def base_ccy(self) -> str:
        return self.symbol[:3].upper()

    @property
    def quote_ccy(self) -> str:
        return self.symbol[3:6].upper()


class TickRingBuffer:
    """
    Preallocated double-buffered contiguous `TICK_DTYPE` ring buffer (`max_ticks=250_000`).
    Returns contiguous slices without per-tick array reallocation.
    """

    def __init__(self, max_ticks: int = 250_000) -> None:
        if max_ticks <= 0:
            raise ValueError("max_ticks must be positive")
        self.max_ticks = int(max_ticks)
        self._cap = 2 * self.max_ticks
        self._buf = np.zeros(self._cap, dtype=TICK_DTYPE)
        self._end = 0
        self.total_received = 0
        self.last_ts_ms: Optional[int] = None

    def _compact_if_needed(self, incoming: int = 1) -> None:
        if self._end + incoming > self._cap:
            keep = min(self._end, max(0, self.max_ticks - incoming))
            if keep > 0:
                self._buf[:keep] = self._buf[self._end - keep : self._end]
            self._end = keep

    def append(self, timestamp_ms: int, bid: float, ask: float) -> None:
        self._compact_if_needed(1)
        idx = self._end
        self._buf["timestamp"][idx] = int(timestamp_ms)
        self._buf["bid"][idx] = float(bid)
        self._buf["ask"][idx] = float(ask)
        self._end += 1
        self.total_received += 1
        self.last_ts_ms = int(timestamp_ms)

    def append_batch(self, ticks: np.ndarray) -> None:
        n = len(ticks)
        if n == 0:
            return
        if n >= self.max_ticks:
            tail = ticks[-self.max_ticks :]
            self._buf[: self.max_ticks] = tail
            self._end = self.max_ticks
        else:
            self._compact_if_needed(n)
            self._buf[self._end : self._end + n] = ticks
            self._end += n
        self.total_received += n
        self.last_ts_ms = int(ticks["timestamp"][-1])

    def view(self) -> np.ndarray:
        start = max(0, self._end - self.max_ticks)
        return self._buf[start : self._end]

    def __len__(self) -> int:
        return min(self._end, self.max_ticks)


@dataclass
class LoadedStrategySpec:
    """Loaded v5.0 strategy instance and structural metadata."""

    strategy_id: str
    symbol: str
    tier: str
    tf_min: int
    max_spread: float
    sizing_mode: str
    target_risk_usd: float
    pip_size: float
    file_path: Path
    instance: Any


def load_non_overlapping_strategies(
    root_dir: Path = ROOT_DIR,
) -> List[LoadedStrategySpec]:
    """Load all 21 `non_overlapping_fleet` `.py` strategies from `v5.0/strategies/<SYM>/`."""
    mf, rep, ts_cache = load_fleet_data(root_dir)
    strategies = mf.get("strategies", [])
    portfolios = select_portfolios(strategies, ts_cache, rep)
    non_ov = portfolios["non_overlapping_fleet"]

    specs: List[LoadedStrategySpec] = []
    for entry in non_ov:
        sym = str(entry["symbol"]).upper()
        sid = str(entry["strategy_id"])
        fp = root_dir / str(entry["file"])
        if not fp.exists():
            fp = root_dir / "v5.0" / "strategies" / sym / f"{sid}.py"
        if not fp.exists():
            raise FileNotFoundError(f"Strategy file not found for {sid}: {fp}")

        mod_name = f"v5_live_{sid}"
        spec = importlib.util.spec_from_file_location(mod_name, fp)
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot load spec from {fp}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        cls = getattr(mod, "Strategy", None)
        if cls is None:
            raise AttributeError(f"Missing Strategy alias in {fp}")

        ps = float(PIP_SIZES.get(sym, 0.0001))
        inst = cls(symbol=sym, asset=sym, pip_size=ps)
        specs.append(
            LoadedStrategySpec(
                strategy_id=sid,
                symbol=sym,
                tier=str(entry.get("tier", "UNKNOWN")),
                tf_min=int(getattr(inst, "tf_min", entry.get("tf", 15))),
                max_spread=float(getattr(inst, "max_spread", 2.5)),
                sizing_mode=str(getattr(inst, "sizing_mode", entry.get("sizing_mode", "fixed_lot"))),
                target_risk_usd=float(getattr(inst, "target_risk_usd", entry.get("target_risk_usd", 0.0)) or 0.0),
                pip_size=ps,
                file_path=fp,
                instance=inst,
            )
        )
    return specs


class BaseExecutionAdapter:
    """Abstract execution adapter accepting emitted `OrderIntent` payloads."""

    def execute_intent(self, intent: OrderIntent) -> Dict[str, Any]:
        raise NotImplementedError


class PaperTickReplayAdapter(BaseExecutionAdapter):
    """
    Causal paper-execution adapter with live Bid/Ask SL/TP monitoring,
    `$4/lot` commission + `0.20p` adverse entry slippage, and closed-trade
    feedback into `LiveFleetEngine`.
    """

    def __init__(
        self,
        account_usd: float = ACCOUNT_BASIS_USD,
        dollar_per_lot: float = 4.0,
        entry_slippage_pips: float = 0.20,
        on_trade_closed: Optional[Callable[[str, float], None]] = None,
    ) -> None:
        self.initial_account_usd = float(account_usd)
        self.equity_usd = float(account_usd)
        self.dollar_per_lot = float(dollar_per_lot)
        self.entry_slippage_pips = float(entry_slippage_pips)
        self.on_trade_closed = on_trade_closed
        self.positions: Dict[str, Dict[str, Any]] = {}
        self.closed_trades: List[Dict[str, Any]] = []
        self.intents_executed: List[OrderIntent] = []

    def _close_pos(
        self,
        strategy_id: str,
        exit_ts_ms: int,
        exit_price: float,
        exit_reason: str,
    ) -> Dict[str, Any]:
        pos = self.positions.pop(strategy_id)
        sym = pos["symbol"]
        ps = float(PIP_SIZES.get(sym, 0.0001))
        pv = float(PIP_VALUES_USD.get(sym, 10.0))
        comm_pips, _ = get_friction_pips(sym, dollar_per_lot=self.dollar_per_lot)
        if pos["direction"] == 1:
            raw_pips = (exit_price - pos["entry_price"]) / ps
        else:
            raw_pips = (pos["entry_price"] - exit_price) / ps
        net_pips = raw_pips - comm_pips
        pnl_usd = net_pips * pos["lots"] * pv
        ret_pct = 100.0 * pnl_usd / self.initial_account_usd
        self.equity_usd += pnl_usd
        rec = {
            "strategy_id": strategy_id,
            "symbol": sym,
            "direction": pos["direction"],
            "lots": pos["lots"],
            "entry_ts_ms": pos["entry_ts_ms"],
            "exit_ts_ms": int(exit_ts_ms),
            "entry_price": round(pos["entry_price"], 6),
            "exit_price": round(exit_price, 6),
            "pips": round(net_pips, 3),
            "pnl_usd": round(pnl_usd, 2),
            "ret_pct": round(ret_pct, 4),
            "exit_reason": exit_reason,
        }
        self.closed_trades.append(rec)
        if self.on_trade_closed is not None:
            try:
                self.on_trade_closed(strategy_id, ret_pct, pos["entry_ts_ms"])
            except TypeError:
                self.on_trade_closed(strategy_id, ret_pct)
        return rec

    def on_tick(self, symbol: str, ts_ms: int, bid: float, ask: float) -> List[Dict[str, Any]]:
        """Check active SL/TP triggers on incoming tick Bid/Ask prices."""
        closed: List[Dict[str, Any]] = []
        sym = symbol.upper()
        for sid in list(self.positions.keys()):
            pos = self.positions[sid]
            if pos["symbol"] != sym:
                continue
            if pos["direction"] == 1:
                if pos["sl_price"] > 0.0 and bid <= pos["sl_price"] + 1e-9:
                    closed.append(self._close_pos(sid, ts_ms, bid, "SL"))
                elif pos["tp_price"] > 0.0 and bid >= pos["tp_price"] - 1e-9:
                    closed.append(self._close_pos(sid, ts_ms, bid, "TP"))
            else:
                if pos["sl_price"] > 0.0 and ask >= pos["sl_price"] - 1e-9:
                    closed.append(self._close_pos(sid, ts_ms, ask, "SL"))
                elif pos["tp_price"] > 0.0 and ask <= pos["tp_price"] + 1e-9:
                    closed.append(self._close_pos(sid, ts_ms, ask, "TP"))
        return closed

    def execute_intent(self, intent: OrderIntent) -> Dict[str, Any]:
        self.intents_executed.append(intent)
        sid = intent.strategy_id
        ps = float(PIP_SIZES.get(intent.symbol, 0.0001))
        closed_rec = None

        if intent.action in ("CLOSE_POSITION", "REVERSE_TO_LONG", "REVERSE_TO_SHORT"):
            if sid in self.positions:
                ex_px = intent.bid if self.positions[sid]["direction"] == 1 else intent.ask
                closed_rec = self._close_pos(sid, intent.timestamp_ms, ex_px, "SIGNAL_EXIT")

        if intent.action in ("OPEN_LONG", "OPEN_SHORT", "REVERSE_TO_LONG", "REVERSE_TO_SHORT"):
            if intent.direction == 1:
                entry_px = intent.ask + self.entry_slippage_pips * ps
                sl_px = entry_px - intent.sl_pips * ps if intent.sl_pips > 0.0 else 0.0
                tp_px = entry_px + intent.tp_pips * ps if intent.tp_pips > 0.0 else 0.0
            else:
                entry_px = intent.bid - self.entry_slippage_pips * ps
                sl_px = entry_px + intent.sl_pips * ps if intent.sl_pips > 0.0 else 0.0
                tp_px = entry_px - intent.tp_pips * ps if intent.tp_pips > 0.0 else 0.0
            self.positions[sid] = {
                "strategy_id": sid,
                "symbol": intent.symbol,
                "direction": intent.direction,
                "lots": intent.lots,
                "entry_ts_ms": intent.timestamp_ms,
                "entry_price": entry_px,
                "sl_price": sl_px,
                "tp_price": tp_px,
            }
        return {"status": "FILLED", "intent_id": intent.intent_id, "closed_trade": closed_rec}


class MT5JsonFileBridgeAdapter(BaseExecutionAdapter):
    """
    Atomic `.tmp` -> `.json` spool file adapter for MetaTrader 5 Expert Advisor bridge.
    """

    def __init__(self, spool_dir: Path, magic_base: int = 50000) -> None:
        self.spool_dir = Path(spool_dir)
        self.spool_dir.mkdir(parents=True, exist_ok=True)
        self.magic_base = int(magic_base)
        self._seq = 0
        self.written_files: List[Path] = []

    def execute_intent(self, intent: OrderIntent) -> Dict[str, Any]:
        self._seq += 1
        mt5_cmd = {
            "CLOSE_POSITION": "CLOSE_BY_COMMENT",
            "OPEN_LONG": "ORDER_BUY",
            "OPEN_SHORT": "ORDER_SELL",
            "REVERSE_TO_LONG": "REVERSE_BUY",
            "REVERSE_TO_SHORT": "REVERSE_SELL",
        }.get(intent.action, "NOOP")
        payload = {
            "schema": "mt5_json_bridge_v1",
            "seq": self._seq,
            "intent_id": intent.intent_id,
            "timestamp_ms": intent.timestamp_ms,
            "symbol": intent.symbol,
            "command": mt5_cmd,
            "action": intent.action,
            "volume_lots": round(float(intent.lots), 2),
            "sl_pips": round(float(intent.sl_pips), 2),
            "tp_pips": round(float(intent.tp_pips), 2),
            "bid": intent.bid,
            "ask": intent.ask,
            "max_spread_pips": intent.max_spread,
            "magic_number": self.magic_base + (abs(hash(intent.strategy_id)) % 9000),
            "comment": intent.strategy_id[:31],
            "strategy_id": intent.strategy_id,
            "a7_weight": intent.a7_weight,
        }
        fname = f"{self._seq:06d}_{intent.timestamp_ms}_{intent.symbol}_{intent.intent_id[:8]}.json"
        final_path = self.spool_dir / fname
        tmp_path = self.spool_dir / f".{fname}.tmp"
        data = json.dumps(payload, indent=2)
        with open(tmp_path, "w", encoding="utf-8") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, final_path)
        self.written_files.append(final_path)
        return {"status": "SPOOLED", "path": str(final_path), "seq": self._seq}


class RestWebhookExecutionAdapter(BaseExecutionAdapter):
    """
    JSON HTTP webhook execution adapter matching the `H1-ONLINE` / cTrader bridge schema.
    Defaults to `dry_run=True` for safe offline verification and payload inspection.
    """

    def __init__(
        self,
        endpoint_url: str = "http://127.0.0.1:5001/bridge/v1/orders",
        api_key: str = "",
        account_id: str = "v5_a7_live",
        dry_run: bool = True,
        timeout_sec: float = 3.0,
    ) -> None:
        self.endpoint_url = endpoint_url
        self.api_key = api_key
        self.account_id = account_id
        self.dry_run = bool(dry_run)
        self.timeout_sec = float(timeout_sec)
        self.sent_payloads: List[Dict[str, Any]] = []

    def build_payload(self, intent: OrderIntent) -> Dict[str, Any]:
        side_map = {
            "OPEN_LONG": "BUY",
            "OPEN_SHORT": "SELL",
            "CLOSE_POSITION": "CLOSE",
            "REVERSE_TO_LONG": "BUY",
            "REVERSE_TO_SHORT": "SELL",
        }
        return {
            "schema": "h1_online_ctrader_webhook_v1",
            "account_id": self.account_id,
            "client_order_id": intent.intent_id,
            "idempotency_key": f"{intent.strategy_id}:{intent.timestamp_ms}:{intent.action}",
            "timestamp_ms": intent.timestamp_ms,
            "symbol": intent.symbol,
            "side": side_map.get(intent.action, "CLOSE"),
            "action": intent.action,
            "volume_lots": round(float(intent.lots), 2),
            "units": int(round(float(intent.lots) * 100_000.0)),
            "stop_loss_pips": round(float(intent.sl_pips), 2),
            "take_profit_pips": round(float(intent.tp_pips), 2),
            "quote": {
                "bid": intent.bid,
                "ask": intent.ask,
                "spread_pips": round(intent.spread_pips, 3),
                "max_spread_pips": intent.max_spread,
            },
            "label": intent.strategy_id,
            "tier": intent.tier,
            "risk_governance": {
                "scheme": "A7_INSTITUTIONAL_STACK",
                "base_lots": intent.base_lots,
                "a7_weight": intent.a7_weight,
                "a2_symbol_parity": intent.a2_weight,
                "a1_inv_vol": intent.a1_weight,
                "a4_dd_gov": intent.a4_weight,
                "open_positions_after": intent.open_positions_after,
                "currency_exposure": intent.currency_exposure,
            },
        }

    def execute_intent(self, intent: OrderIntent) -> Dict[str, Any]:
        payload = self.build_payload(intent)
        self.sent_payloads.append(payload)
        if self.dry_run:
            return {"status": "DRY_RUN_QUEUED", "payload": payload}
        body = json.dumps(payload).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["X-Bridge-Key"] = self.api_key
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(self.endpoint_url, data=body, headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
            return {"status": "HTTP_POSTED", "http_code": int(resp.status), "payload": payload}


class LiveFleetEngine:
    """
    Strictly causal real-time multi-pair execution engine for the 21 `non_overlapping_fleet`
    strategies, combining rolling `TICK_DTYPE` ring buffers, closed `M15` bar-boundary
    evaluation, spread guards, and `A7_INSTITUTIONAL_STACK` governance.
    """

    def __init__(
        self,
        root_dir: Path = ROOT_DIR,
        max_ticks: int = 250_000,
        account_usd: float = ACCOUNT_BASIS_USD,
        adapters: Optional[Sequence[BaseExecutionAdapter]] = None,
        max_open_total: int = 10,
        max_open_per_ccy: int = 3,
    ) -> None:
        self.root_dir = Path(root_dir)
        self.max_ticks = int(max_ticks)
        self.account_usd = float(account_usd)
        self.max_open_total = int(max_open_total)
        self.max_open_per_ccy = int(max_open_per_ccy)

        self.strategies: List[LoadedStrategySpec] = load_non_overlapping_strategies(self.root_dir)
        self.by_symbol: Dict[str, List[LoadedStrategySpec]] = {}
        for s in self.strategies:
            self.by_symbol.setdefault(s.symbol, []).append(s)

        self.buffers: Dict[str, TickRingBuffer] = {
            sym: TickRingBuffer(max_ticks=self.max_ticks) for sym in sorted(self.by_symbol)
        }

        # Structural A2 symbol risk-parity weights across the 21 strategies / 8 symbols
        sym_counts = Counter(s.symbol for s in self.strategies)
        mean_cnt = float(len(self.strategies)) / float(max(1, len(sym_counts)))
        self.a2_weights: Dict[str, float] = {
            sym: mean_cnt / float(cnt) for sym, cnt in sym_counts.items()
        }

        # Causal A1 + A4 + A3 governance state
        self.vol_tracker = _CausalVolTracker(span=20, min_closed=3)
        self.closed_cum_ret_pct = 0.0
        self.peak_cum_ret_pct = 0.0
        self.open_positions: Dict[str, OpenPositionState] = {}
        self.ccy_open: Dict[str, int] = {c: 0 for c in CURRENCIES}

        self.adapters: List[BaseExecutionAdapter] = list(adapters or [])
        self.raw_signals: List[RawSignalEvent] = []
        self.emitted_intents: List[OrderIntent] = []
        self.blocked_signals: List[Dict[str, Any]] = []
        self.bar_eval_latencies_ms: List[float] = []

    def record_closed_trade(
        self,
        strategy_id: str,
        ret_pct: float,
        entry_ts_ms: Optional[int] = None,
    ) -> None:
        """Update strictly causal A1 trailing vol, A4 closed DD, and free open slot."""
        existing = self.open_positions.get(strategy_id)
        if existing is not None and (entry_ts_ms is None or existing.entry_ts_ms == int(entry_ts_ms)):
            pos = self.open_positions.pop(strategy_id)
            self.ccy_open[pos.base_ccy] = max(0, self.ccy_open.get(pos.base_ccy, 0) - 1)
            self.ccy_open[pos.quote_ccy] = max(0, self.ccy_open.get(pos.quote_ccy, 0) - 1)
        self.closed_cum_ret_pct += float(ret_pct)
        if self.closed_cum_ret_pct > self.peak_cum_ret_pct:
            self.peak_cum_ret_pct = self.closed_cum_ret_pct
        self.vol_tracker.update(strategy_id, float(ret_pct))

    def _current_a4_weight(self) -> float:
        dd_frac = max(0.0, self.peak_cum_ret_pct - self.closed_cum_ret_pct) / 100.0
        return float(np.clip(1.0 - 2.0 * dd_frac, 0.40, 1.0))

    def _compute_base_lots(self, spec: LoadedStrategySpec, sl_pips: float) -> float:
        if hasattr(spec.instance, "compute_lots") and spec.sizing_mode == "atr_norm":
            return float(spec.instance.compute_lots(sl_pips))
        return FIXED_LOT_DEFAULT

    def _can_admit(self, sym: str) -> Tuple[bool, str]:
        if len(self.open_positions) >= self.max_open_total:
            return False, f"max_open_total({len(self.open_positions)}>={self.max_open_total})"
        b_ccy, q_ccy = sym[:3].upper(), sym[3:6].upper()
        if self.ccy_open.get(b_ccy, 0) >= self.max_open_per_ccy:
            return False, f"ccy_cap_{b_ccy}({self.ccy_open.get(b_ccy, 0)}>={self.max_open_per_ccy})"
        if self.ccy_open.get(q_ccy, 0) >= self.max_open_per_ccy:
            return False, f"ccy_cap_{q_ccy}({self.ccy_open.get(q_ccy, 0)}>={self.max_open_per_ccy})"
        return True, ""

    def load_warmup_ticks(self, symbol: str, ticks: np.ndarray) -> None:
        """Load historical warmup ticks into `symbol`'s ring buffer without signal emission."""
        sym = symbol.upper()
        if sym in self.buffers:
            self.buffers[sym].append_batch(ticks)

    def _evaluate_symbol_boundary(
        self,
        sym: str,
        prev_ts_ms: int,
        ts_ms: int,
        bid: float,
        ask: float,
    ) -> List[OrderIntent]:
        buf = self.buffers[sym]
        ticks_view = buf.view()
        tick_idx = len(ticks_view) - 1
        if tick_idx < 0:
            return []

        ps = float(PIP_SIZES.get(sym, 0.0001))
        spread_pips = (float(ask) - float(bid)) / ps
        intents: List[OrderIntent] = []

        t0 = time.perf_counter()
        for spec in self.by_symbol.get(sym, []):
            tf_ms = max(1, spec.tf_min) * 60_000
            if (prev_ts_ms // tf_ms) >= (ts_ms // tf_ms):
                continue

            sigs, sl_arr, tp_arr = spec.instance.generate_signals(ticks_view)
            if len(sigs) == 0:
                continue
            sig = int(sigs[-1])
            if sig == 0:
                continue

            sl_pips = float(sl_arr[-1])
            tp_pips = float(tp_arr[-1])
            self.raw_signals.append(
                RawSignalEvent(
                    strategy_id=spec.strategy_id,
                    symbol=sym,
                    tick_index=buf.total_received - 1,
                    timestamp_ms=int(ts_ms),
                    signal=sig,
                    sl_pips=sl_pips,
                    tp_pips=tp_pips,
                    spread_pips=spread_pips,
                )
            )

            # Enforce spread guard for entry signals (SIGNAL_FORCE_EXIT=2 always permitted)
            if sig in (SIGNAL_LONG, SIGNAL_SHORT) and spread_pips > spec.max_spread:
                self.blocked_signals.append(
                    {
                        "strategy_id": spec.strategy_id,
                        "symbol": sym,
                        "timestamp_ms": int(ts_ms),
                        "signal": sig,
                        "reason": f"spread_guard({spread_pips:.2f}>{spec.max_spread:.2f})",
                    }
                )
                continue

            existing = self.open_positions.get(spec.strategy_id)
            if sig == SIGNAL_FORCE_EXIT:
                if existing is None:
                    continue
                self.open_positions.pop(spec.strategy_id, None)
                self.ccy_open[existing.base_ccy] = max(0, self.ccy_open.get(existing.base_ccy, 0) - 1)
                self.ccy_open[existing.quote_ccy] = max(0, self.ccy_open.get(existing.quote_ccy, 0) - 1)
                intent = OrderIntent(
                    intent_id=uuid.uuid4().hex[:16],
                    timestamp_ms=int(ts_ms),
                    symbol=sym,
                    strategy_id=spec.strategy_id,
                    tier=spec.tier,
                    action="CLOSE_POSITION",
                    signal=sig,
                    direction=0,
                    lots=existing.lots,
                    base_lots=existing.lots,
                    a7_weight=1.0,
                    sl_pips=0.0,
                    tp_pips=0.0,
                    bid=float(bid),
                    ask=float(ask),
                    spread_pips=round(spread_pips, 3),
                    max_spread=spec.max_spread,
                    open_positions_after=len(self.open_positions),
                    currency_exposure={k: v for k, v in self.ccy_open.items() if v > 0},
                    comment=f"close:{spec.strategy_id[:24]}",
                )
                self._dispatch_intent(intent)
                intents.append(intent)
                continue

            # Entry or reversal (sig == 1 or -1)
            if existing is not None and existing.direction == sig:
                continue

            reversed_from = existing is not None and existing.direction == -sig
            if reversed_from and existing is not None:
                self.open_positions.pop(spec.strategy_id, None)
                self.ccy_open[existing.base_ccy] = max(0, self.ccy_open.get(existing.base_ccy, 0) - 1)
                self.ccy_open[existing.quote_ccy] = max(0, self.ccy_open.get(existing.quote_ccy, 0) - 1)

            admitted, reason = self._can_admit(sym)
            if not admitted:
                if reversed_from and existing is not None:
                    # Still emit close for the existing opposite position
                    close_intent = OrderIntent(
                        intent_id=uuid.uuid4().hex[:16],
                        timestamp_ms=int(ts_ms),
                        symbol=sym,
                        strategy_id=spec.strategy_id,
                        tier=spec.tier,
                        action="CLOSE_POSITION",
                        signal=SIGNAL_FORCE_EXIT,
                        direction=0,
                        lots=existing.lots,
                        base_lots=existing.lots,
                        a7_weight=1.0,
                        sl_pips=0.0,
                        tp_pips=0.0,
                        bid=float(bid),
                        ask=float(ask),
                        spread_pips=round(spread_pips, 3),
                        max_spread=spec.max_spread,
                        open_positions_after=len(self.open_positions),
                        currency_exposure={k: v for k, v in self.ccy_open.items() if v > 0},
                        comment=f"rev_close:{spec.strategy_id[:20]}",
                    )
                    self._dispatch_intent(close_intent)
                    intents.append(close_intent)
                self.blocked_signals.append(
                    {
                        "strategy_id": spec.strategy_id,
                        "symbol": sym,
                        "timestamp_ms": int(ts_ms),
                        "signal": sig,
                        "reason": reason,
                    }
                )
                continue

            w_a2 = self.a2_weights.get(sym, 1.0)
            w_a1 = self.vol_tracker.parity_weight(spec.strategy_id)
            w_a4 = self._current_a4_weight()
            a7_w = w_a2 * w_a1 * w_a4

            base_lots = self._compute_base_lots(spec, sl_pips)
            acct_scale = self.account_usd / ACCOUNT_BASIS_USD
            gov_lots = max(0.01, round(base_lots * a7_w * acct_scale, 2))

            pos = OpenPositionState(
                strategy_id=spec.strategy_id,
                symbol=sym,
                direction=sig,
                lots=gov_lots,
                entry_ts_ms=int(ts_ms),
                entry_price=float(ask if sig == 1 else bid),
                sl_pips=sl_pips,
                tp_pips=tp_pips,
            )
            self.open_positions[spec.strategy_id] = pos
            self.ccy_open[pos.base_ccy] = self.ccy_open.get(pos.base_ccy, 0) + 1
            self.ccy_open[pos.quote_ccy] = self.ccy_open.get(pos.quote_ccy, 0) + 1

            action = (
                ("REVERSE_TO_LONG" if sig == 1 else "REVERSE_TO_SHORT")
                if reversed_from
                else ("OPEN_LONG" if sig == 1 else "OPEN_SHORT")
            )
            intent = OrderIntent(
                intent_id=uuid.uuid4().hex[:16],
                timestamp_ms=int(ts_ms),
                symbol=sym,
                strategy_id=spec.strategy_id,
                tier=spec.tier,
                action=action,
                signal=sig,
                direction=sig,
                lots=gov_lots,
                base_lots=round(base_lots, 2),
                a7_weight=round(a7_w, 4),
                sl_pips=round(sl_pips, 2),
                tp_pips=round(tp_pips, 2),
                bid=float(bid),
                ask=float(ask),
                spread_pips=round(spread_pips, 3),
                max_spread=spec.max_spread,
                open_positions_after=len(self.open_positions),
                currency_exposure={k: v for k, v in self.ccy_open.items() if v > 0},
                a2_weight=round(w_a2, 4),
                a1_weight=round(w_a1, 4),
                a4_weight=round(w_a4, 4),
                comment=spec.strategy_id[:31],
            )
            self._dispatch_intent(intent)
            intents.append(intent)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.bar_eval_latencies_ms.append(elapsed_ms)
        return intents

    def _dispatch_intent(self, intent: OrderIntent) -> None:
        self.emitted_intents.append(intent)
        for adp in self.adapters:
            adp.execute_intent(intent)

    def on_tick(self, symbol: str, timestamp_ms: int, bid: float, ask: float) -> List[OrderIntent]:
        """
        Ingest one live tick for `symbol`. If an M15 bar boundary was crossed,
        evaluates all strategies on `symbol` strictly causally and dispatches any `OrderIntent`s.
        """
        sym = symbol.upper()
        buf = self.buffers.get(sym)
        if buf is None:
            return []
        prev_ts = buf.last_ts_ms

        # Notify paper adapters first on tick for SL/TP exits prior to new bar signal evaluation
        for adp in self.adapters:
            if isinstance(adp, PaperTickReplayAdapter):
                adp.on_tick(sym, timestamp_ms, bid, ask)

        buf.append(timestamp_ms, bid, ask)
        if prev_ts is not None and (prev_ts // M15_MS) < (int(timestamp_ms) // M15_MS):
            return self._evaluate_symbol_boundary(sym, prev_ts, int(timestamp_ms), bid, ask)
        return []

    def on_ticks(self, symbol: str, tick_batch: np.ndarray) -> List[OrderIntent]:
        """Process a chronological array of `TICK_DTYPE` ticks for `symbol`."""
        intents: List[OrderIntent] = []
        for row in tick_batch:
            intents.extend(
                self.on_tick(symbol, int(row["timestamp"]), float(row["bid"]), float(row["ask"]))
            )
        return intents

    def latency_summary(self) -> Dict[str, Any]:
        arr = np.asarray(self.bar_eval_latencies_ms, dtype=np.float64)
        if len(arr) == 0:
            return {"evaluations": 0, "mean_ms": 0.0, "p95_ms": 0.0, "max_ms": 0.0}
        return {
            "evaluations": int(len(arr)),
            "mean_ms": round(float(np.mean(arr)), 2),
            "p95_ms": round(float(np.percentile(arr, 95)), 2),
            "max_ms": round(float(np.max(arr)), 2),
        }
