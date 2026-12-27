#!/usr/bin/env python3
"""
v5.4 Strictly Causal Streak-Adaptive Portfolio Simulator & Scorecard Engine
(`v5.4_streak_lab/streak_portfolio_simulator.py`)
===========================================================================
Reproduces exact `v5.3` sweep-line semantics (`index_cap=6`, `GER40` cap=1,
`per_symbol_cap=2`, `concurrency_cap=24`, CCY `4/6`, Friday `19:00 UTC`
FX/metal cutoff, `30m` post-SL symbol cooldown, `0.01`-lot quantization,
exact discontinuous era span years) with `0.0` diff against
`v5.3/PORTFOLIO_10YR_REPORT.json` when `throttle_spec=None` and
`cluster_brake_spec=None`.

Adds strictly causal (retired-trades-only, `exit_time_ms <= entry_time_ms`,
era-reset) risk mitigation mechanisms:
  - 6 `M1` Causal Streak-Adaptive Risk Throttles (`TH_01`..`TH_06`)
  - 6 `M2` Causal Cluster / Asset-Class Post-SL Cooldown Brakes (`BR_01`..`BR_06`)
  - Exact Losing-Streak & Prop Scorecard on Pure 5-Index Slice & Full Fleet
    (`equity_loss_streak` `< -0.01R` AND `strict_nonwin_streak` `<= 0.0R`).

Zero bare currency symbols, zero forbidden JSON keys, zero literal excluded
symbol tokens anywhere in source or outputs.
"""
from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import bisect
from collections import defaultdict, deque
from dataclasses import dataclass
from datetime import datetime, timezone
import gc
import heapq
import json
import math
from pathlib import Path
import sys
from typing import Any, Deque, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts import evaluate_v52_indices_half_sl as w12  # noqa: E402
from scripts import evaluate_v52_whitebox_meta_v2 as wbv2  # noqa: E402
from scripts import simulate_v51_deployed_portfolio as sim_mod  # noqa: E402
from ta_edge_sop import cross_market_patterns as cmp  # noqa: E402

# ---------------------------------------------------------------------------
# Constants & Specifications
# ---------------------------------------------------------------------------
MS_PER_MIN: int = 60_000
MS_PER_HOUR: int = 60 * MS_PER_MIN
MS_PER_DAY: int = 24 * MS_PER_HOUR
LOT_STEP: float = 0.01
LOT_MIN_POS: float = 0.01
EXIT_REASON_SL: int = 1
EXIT_REASON_TP: int = 2
EXIT_REASON_SIGNAL: int = 3
EXIT_REASON_TRAIL_BE: int = 4

FIVE_1TO4_INDICES: Tuple[str, ...] = ("DJI30", "FRXEUR", "GER40", "HKXHKD", "SPXUSD")
FIVE_1TO4_SET: frozenset[str] = frozenset(FIVE_1TO4_INDICES)
ALL_6_INDICES: Tuple[str, ...] = ("DJI30", "FRXEUR", "GER40", "HKXHKD", "SPXUSD", "UKXGBP")
ALL_6_INDICES_SET: frozenset[str] = frozenset(ALL_6_INDICES)

DEFAULT_PER_SYMBOL_CAP_OVERRIDES: Dict[str, int] = {"GER40": 1}
DEFAULT_ASSET_CLASS_CAPS: Dict[str, int] = {
    "forex": 20,
    "stock": 6,
    "index": 6,
    "metal": 3,
}

# Reuses canonical peer cluster map from `cross_market_patterns`
SYMBOL_CLUSTER_MAP: Dict[str, str] = dict(cmp.SYMBOL_CLUSTER_MAP)

_FORBIDDEN_CHAR: str = chr(36)
_FORBIDDEN_KEY_TOKENS: Tuple[str, ...] = (_FORBIDDEN_CHAR, "usd", "dollar")


def _excluded_symbol_tokens() -> Tuple[str, ...]:
    """Dynamically obtains permanently excluded symbol tokens (zero literals)."""
    return tuple(str(t).strip().upper() for t in cmp._excluded_symbol_tokens())


@dataclass(frozen=True)
class ThrottleSpec:
    spec_id: str
    kind: str  # "idx_streak", "idx_dd", "sym_streak", "port_dd"
    description: str
    loss_streak_trigger: int = 0
    loss_raw_r_lt: float = -0.05
    win_raw_r_gt: float = 0.50
    tier1_dd_r: float = 0.0
    tier1_mult: float = 0.50
    tier2_dd_r: float = 0.0
    tier2_mult: float = 0.35
    recover_dd_lt_r: float = 0.0


@dataclass(frozen=True)
class ClusterBrakeSpec:
    spec_id: str
    scope: str  # "asset_class_index" or "peer_cluster"
    description: str
    sl_count_threshold: int
    window_hours: float
    cooldown_hours: float
    per_symbol_sl_cooldown_minutes: int = 30
    sl_raw_r_le: float = -0.85


# Exact 6 M1 Causal Streak-Adaptive Risk Throttles
THROTTLE_SPECS: Tuple[ThrottleSpec, ...] = (
    ThrottleSpec(
        spec_id="TH_01_IDX_STREAK4_HALF",
        kind="idx_streak",
        description=">= 4 consecutive closed Index losses (raw_r < -0.05) -> 0.50x Index risk until 1 closed Index win (raw_r > +0.50)",
        loss_streak_trigger=4,
        loss_raw_r_lt=-0.05,
        win_raw_r_gt=0.50,
        tier1_mult=0.50,
    ),
    ThrottleSpec(
        spec_id="TH_02_IDX_STREAK6_HALF",
        kind="idx_streak",
        description=">= 6 consecutive closed Index losses (raw_r < -0.05) -> 0.50x Index risk until 1 closed Index win (raw_r > +0.50)",
        loss_streak_trigger=6,
        loss_raw_r_lt=-0.05,
        win_raw_r_gt=0.50,
        tier1_mult=0.50,
    ),
    ThrottleSpec(
        spec_id="TH_03_IDX_DD5R_STEP",
        kind="idx_dd",
        description="Closed Index sleeve DD >= 5.0R (base-1R) -> 0.50x (>= 10.0R -> 0.35x), restoring 1.0x when DD < 2.5R",
        tier1_dd_r=5.0,
        tier1_mult=0.50,
        tier2_dd_r=10.0,
        tier2_mult=0.35,
        recover_dd_lt_r=2.5,
    ),
    ThrottleSpec(
        spec_id="TH_04_IDX_DD8R_STEP",
        kind="idx_dd",
        description="Closed Index sleeve DD >= 8.0R (base-1R) -> 0.50x (>= 14.0R -> 0.35x), restoring 1.0x when DD < 4.0R",
        tier1_dd_r=8.0,
        tier1_mult=0.50,
        tier2_dd_r=14.0,
        tier2_mult=0.35,
        recover_dd_lt_r=4.0,
    ),
    ThrottleSpec(
        spec_id="TH_05_SYM_STREAK3_HALF",
        kind="sym_streak",
        description=">= 3 consecutive closed losses on same symbol (raw_r < -0.05) -> 0.50x that symbol until 1 win (raw_r > +0.50)",
        loss_streak_trigger=3,
        loss_raw_r_lt=-0.05,
        win_raw_r_gt=0.50,
        tier1_mult=0.50,
    ),
    ThrottleSpec(
        spec_id="TH_06_PORT_DD15R_HALF",
        kind="port_dd",
        description="Closed portfolio cumulative weighted-R DD >= 15.0R -> 0.50x fleet risk until recovered within 7.5R of peak",
        tier1_dd_r=15.0,
        tier1_mult=0.50,
        tier2_dd_r=0.0,
        tier2_mult=0.50,
        recover_dd_lt_r=7.5,
    ),
)
THROTTLE_MAP: Dict[str, ThrottleSpec] = {s.spec_id: s for s in THROTTLE_SPECS}

# Exact 6 M2 Causal Cluster / Asset-Class Post-SL Cooldown Brakes
CLUSTER_BRAKE_SPECS: Tuple[ClusterBrakeSpec, ...] = (
    ClusterBrakeSpec(
        spec_id="BR_01_IDX2SL_4H_CD2H",
        scope="asset_class_index",
        description=">= 2 closed Index SLs within 4h -> block new Index entries for 2h from latest Index SL exit",
        sl_count_threshold=2,
        window_hours=4.0,
        cooldown_hours=2.0,
        per_symbol_sl_cooldown_minutes=30,
    ),
    ClusterBrakeSpec(
        spec_id="BR_02_IDX2SL_6H_CD4H",
        scope="asset_class_index",
        description=">= 2 closed Index SLs within 6h -> block new Index entries for 4h from latest Index SL exit",
        sl_count_threshold=2,
        window_hours=6.0,
        cooldown_hours=4.0,
        per_symbol_sl_cooldown_minutes=30,
    ),
    ClusterBrakeSpec(
        spec_id="BR_03_IDX3SL_8H_CD4H",
        scope="asset_class_index",
        description=">= 3 closed Index SLs within 8h -> block new Index entries for 4h from latest Index SL exit",
        sl_count_threshold=3,
        window_hours=8.0,
        cooldown_hours=4.0,
        per_symbol_sl_cooldown_minutes=30,
    ),
    ClusterBrakeSpec(
        spec_id="BR_04_CLUST2SL_4H_CD2H",
        scope="peer_cluster",
        description=">= 2 closed SLs within 4h in same macro peer cluster -> block that cluster for 2h",
        sl_count_threshold=2,
        window_hours=4.0,
        cooldown_hours=2.0,
        per_symbol_sl_cooldown_minutes=30,
    ),
    ClusterBrakeSpec(
        spec_id="BR_05_CLUST2SL_6H_CD4H",
        scope="peer_cluster",
        description=">= 2 closed SLs within 6h in same macro peer cluster -> block that cluster for 4h",
        sl_count_threshold=2,
        window_hours=6.0,
        cooldown_hours=4.0,
        per_symbol_sl_cooldown_minutes=30,
    ),
    ClusterBrakeSpec(
        spec_id="BR_06_SYM2H_CLUST2SL_4H",
        scope="peer_cluster",
        description="Per-symbol post-SL cooldown 120m (up from 30m) + BR_04 peer cluster brake (2 SLs / 4h -> 2h)",
        sl_count_threshold=2,
        window_hours=4.0,
        cooldown_hours=2.0,
        per_symbol_sl_cooldown_minutes=120,
    ),
)
CLUSTER_BRAKE_MAP: Dict[str, ClusterBrakeSpec] = {s.spec_id: s for s in CLUSTER_BRAKE_SPECS}


# ---------------------------------------------------------------------------
# Causal Sweep-Line Engine (Exact v5.3 Parity + M1 Throttle + M2 Brake)
# ---------------------------------------------------------------------------
def _is_true_sl_event(exit_reason: int, raw_realized_r: float, sl_raw_r_le: float = -0.85) -> bool:
    """
    True market SL event predicate. Note `EXIT_REASON_TRAIL_BE == 4` scratches
    with `raw_realized_r > -0.85` do NOT falsely trip the SL brake.
    """
    return (int(exit_reason) == EXIT_REASON_SL) or (float(raw_realized_r) <= float(sl_raw_r_le))


def _resolve_brake_scope(symbol: str, asset_class: str, spec: ClusterBrakeSpec) -> Optional[str]:
    if spec.scope == "asset_class_index":
        return "INDEX" if asset_class == "index" else None
    if spec.scope == "peer_cluster":
        return SYMBOL_CLUSTER_MAP.get(symbol, symbol)
    raise ValueError(f"Unknown ClusterBrakeSpec.scope: {spec.scope!r}")


class _CausalThrottleState:
    """Strictly causal retired-trades-only state machine for M1 throttles."""

    def __init__(self, spec: ThrottleSpec) -> None:
        self.spec = spec
        self.idx_loss_streak: int = 0
        self.idx_throttled: bool = False
        self.idx_cum_r: float = 0.0
        self.idx_peak_r: float = 0.0
        self.idx_dd_mult: float = 1.0
        self.sym_loss_streak: Dict[str, int] = {}
        self.sym_throttled: Dict[str, bool] = {}
        self.port_cum_r: float = 0.0
        self.port_peak_r: float = 0.0
        self.port_throttled: bool = False

    def on_retire(self, open_t: Mapping[str, Any]) -> None:
        sp = self.spec
        ac = str(open_t["asset_class"]).lower()
        sym = str(open_t["symbol"]).upper()
        raw_r = float(open_t["raw_realized_r"])
        eff_mult = float(open_t["eff_risk_mult"])

        if sp.kind == "idx_streak":
            if ac == "index":
                if raw_r < sp.loss_raw_r_lt:
                    self.idx_loss_streak += 1
                    if self.idx_loss_streak >= sp.loss_streak_trigger:
                        self.idx_throttled = True
                elif raw_r > sp.win_raw_r_gt:
                    self.idx_loss_streak = 0
                    self.idx_throttled = False
        elif sp.kind == "idx_dd":
            if ac == "index":
                self.idx_cum_r += raw_r
                if self.idx_cum_r > self.idx_peak_r:
                    self.idx_peak_r = self.idx_cum_r
                dd = self.idx_peak_r - self.idx_cum_r
                if dd < sp.recover_dd_lt_r:
                    self.idx_dd_mult = 1.0
                elif sp.tier2_dd_r > 0.0 and dd >= sp.tier2_dd_r:
                    self.idx_dd_mult = sp.tier2_mult
                elif dd >= sp.tier1_dd_r:
                    self.idx_dd_mult = min(self.idx_dd_mult, sp.tier1_mult)
        elif sp.kind == "sym_streak":
            if raw_r < sp.loss_raw_r_lt:
                st = self.sym_loss_streak.get(sym, 0) + 1
                self.sym_loss_streak[sym] = st
                if st >= sp.loss_streak_trigger:
                    self.sym_throttled[sym] = True
            elif raw_r > sp.win_raw_r_gt:
                self.sym_loss_streak[sym] = 0
                self.sym_throttled[sym] = False
        elif sp.kind == "port_dd":
            # Weighted realized R in base-0.25% R units (matches portfolio equity R)
            self.port_cum_r += raw_r * eff_mult
            if self.port_cum_r > self.port_peak_r:
                self.port_peak_r = self.port_cum_r
            dd = self.port_peak_r - self.port_cum_r
            if dd >= sp.tier1_dd_r:
                self.port_throttled = True
            elif dd < sp.recover_dd_lt_r:
                self.port_throttled = False
        else:
            raise ValueError(f"Unknown ThrottleSpec.kind: {sp.kind!r}")

    def query_multiplier(self, sym: str, ac: str) -> float:
        sp = self.spec
        if sp.kind == "idx_streak":
            return sp.tier1_mult if (ac == "index" and self.idx_throttled) else 1.0
        if sp.kind == "idx_dd":
            return self.idx_dd_mult if ac == "index" else 1.0
        if sp.kind == "sym_streak":
            return sp.tier1_mult if self.sym_throttled.get(sym, False) else 1.0
        if sp.kind == "port_dd":
            return sp.tier1_mult if self.port_throttled else 1.0
        raise ValueError(f"Unknown ThrottleSpec.kind: {sp.kind!r}")


def simulate_streak_portfolio_sweep(
    candidates: Sequence[Mapping[str, Any]],
    cfg: sim_mod.PortfolioExperimentConfig,
    span_info: Optional[Mapping[str, Any]] = None,
    per_symbol_caps: Optional[Mapping[str, int]] = None,
    throttle_spec: Optional[ThrottleSpec] = None,
    cluster_brake_spec: Optional[ClusterBrakeSpec] = None,
    record_trace: bool = True,
) -> Dict[str, Any]:
    """
    Runs causal sweep-line simulation across `era_2015_2019` then `era_2021_2026`.
    All open positions, currency counts, post-SL cooldowns, throttle states,
    and cluster brake states reset cleanly at the era boundary.

    When `throttle_spec=None` and `cluster_brake_spec=None`, matches
    `wbv2.simulate_portfolio_sweep_with_sym_caps` identically (`0.0` diff).
    """
    sym_caps_u = {str(k).upper(): int(v) for k, v in (per_symbol_caps or {}).items()}
    eff_sym_sl_cd_min = (
        int(cluster_brake_spec.per_symbol_sl_cooldown_minutes)
        if cluster_brake_spec is not None
        else int(cfg.post_sl_symbol_cooldown_minutes)
    )
    eff_sym_sl_cd_ms = eff_sym_sl_cd_min * MS_PER_MIN
    brake_window_ms = int(round(cluster_brake_spec.window_hours * MS_PER_HOUR)) if cluster_brake_spec is not None else 0
    brake_cd_ms = int(round(cluster_brake_spec.cooldown_hours * MS_PER_HOUR)) if cluster_brake_spec is not None else 0

    guard_blocks: Dict[str, int] = {
        "STRATEGY_UNIQUENESS": 0,
        "FRIDAY_CUTOFF": 0,
        "POST_SL_COOLDOWN": 0,
        "CLUSTER_BRAKE": 0,
        "CONCURRENCY_CAP": 0,
        "SYMBOL_CAP": 0,
        "ASSET_CLASS_CAP": 0,
        "CURRENCY_NET_CAP": 0,
        "CURRENCY_GROSS_CAP": 0,
    }
    admitted: List[Dict[str, Any]] = []
    peak_open_global = 0
    total_open_ms = 0
    throttle_active_trades = 0
    brake_trigger_events = 0
    decision_trace: List[Dict[str, Any]] = []

    for era_name in sim_mod.ERAS_ORDER:
        era_cands = [dict(t) for t in candidates if str(t["era"]) == era_name]
        if not era_cands:
            continue

        # Strictly causal sort (no exit_time_ms lookahead in tie-breaking)
        era_cands.sort(
            key=lambda t: (
                int(t["entry_time_ms"]),
                str(t["strategy_id"]),
                str(t["symbol"]),
                int(t["direction"]),
            )
        )

        open_heap: List[Tuple[int, int, Dict[str, Any]]] = []
        active_by_strategy: Dict[str, int] = {}
        active_by_symbol: Dict[str, int] = {}
        active_by_ac: Dict[str, int] = {}
        ccy_net: Dict[str, int] = defaultdict(int)
        ccy_gross: Dict[str, int] = defaultdict(int)
        last_sl_ms: Dict[str, int] = {}
        open_seq = 0
        conc_events: List[Tuple[int, int]] = []

        # Era-reset causal M1 & M2 states
        thr_state = _CausalThrottleState(throttle_spec) if throttle_spec is not None else None
        scope_sl_deques: Dict[str, Deque[int]] = defaultdict(deque)
        scope_blocked_until: Dict[str, int] = {}

        def _retire_one(open_t: Dict[str, Any]) -> None:
            nonlocal brake_trigger_events
            o_sid = open_t["strategy_id"]
            o_sym = open_t["symbol"]
            o_ac = open_t["asset_class"]
            active_by_strategy[o_sid] = max(0, active_by_strategy.get(o_sid, 0) - 1)
            active_by_symbol[o_sym] = max(0, active_by_symbol.get(o_sym, 0) - 1)
            active_by_ac[o_ac] = max(0, active_by_ac.get(o_ac, 0) - 1)

            pair = sim_mod.extract_currency_pair(o_sym, o_ac)
            if pair is not None:
                o_dir = int(open_t["direction"])
                base_c, quote_c = pair
                ccy_net[base_c] -= o_dir
                ccy_net[quote_c] += o_dir
                ccy_gross[base_c] = max(0, ccy_gross[base_c] - 1)
                ccy_gross[quote_c] = max(0, ccy_gross[quote_c] - 1)

            o_exit_reason = int(open_t["exit_reason"])
            o_raw_r = float(open_t["raw_realized_r"])
            sl_r_thr = cluster_brake_spec.sl_raw_r_le if cluster_brake_spec is not None else -0.85
            if _is_true_sl_event(o_exit_reason, o_raw_r, sl_r_thr):
                xt = int(open_t["exit_time_ms"])
                if xt > last_sl_ms.get(o_sym, -1):
                    last_sl_ms[o_sym] = xt
                if cluster_brake_spec is not None:
                    scope = _resolve_brake_scope(o_sym, o_ac, cluster_brake_spec)
                    if scope is not None:
                        dq = scope_sl_deques[scope]
                        dq.append(xt)
                        cutoff = xt - brake_window_ms
                        while dq and dq[0] < cutoff:
                            dq.popleft()
                        if len(dq) >= cluster_brake_spec.sl_count_threshold:
                            new_until = xt + brake_cd_ms
                            if new_until > scope_blocked_until.get(scope, -1):
                                scope_blocked_until[scope] = new_until
                            brake_trigger_events += 1

            if thr_state is not None:
                thr_state.on_retire(open_t)

        for cand in era_cands:
            entry_ms = int(cand["entry_time_ms"])
            exit_ms = max(entry_ms, int(cand["exit_time_ms"]))

            while open_heap and open_heap[0][0] <= entry_ms:
                _, _, closed_t = heapq.heappop(open_heap)
                _retire_one(closed_t)

            sid = str(cand["strategy_id"])
            sym = str(cand["symbol"]).upper()
            ac = str(cand["asset_class"]).lower()
            direction = int(cand["direction"])
            blocked_reason: Optional[str] = None

            # 1. Strategy uniqueness
            if cfg.strategy_uniqueness and active_by_strategy.get(sid, 0) >= 1:
                blocked_reason = "STRATEGY_UNIQUENESS"

            # 2. Friday 19:00 UTC cutoff for forex & metal
            if blocked_reason is None and cfg.friday_cutoff_hour_utc is not None and ac in ("forex", "metal"):
                wkday, hr = sim_mod._utc_weekday_and_hour(entry_ms)
                if wkday == 4 and hr >= int(cfg.friday_cutoff_hour_utc):
                    blocked_reason = "FRIDAY_CUTOFF"

            # 3. Per-symbol post-SL cooldown (30m default; 120m under BR_06)
            if blocked_reason is None and eff_sym_sl_cd_min > 0:
                prev_sl = last_sl_ms.get(sym)
                if prev_sl is not None and (entry_ms - prev_sl) < eff_sym_sl_cd_ms:
                    blocked_reason = "POST_SL_COOLDOWN"

            # 3b. M2 Causal Cluster / Asset-Class Post-SL Brake
            if blocked_reason is None and cluster_brake_spec is not None:
                scope = _resolve_brake_scope(sym, ac, cluster_brake_spec)
                if scope is not None:
                    b_until = scope_blocked_until.get(scope, -1)
                    if entry_ms < b_until:
                        blocked_reason = "CLUSTER_BRAKE"

            # 4. Portfolio concurrency cap
            if blocked_reason is None and len(open_heap) >= int(cfg.concurrency_cap):
                blocked_reason = "CONCURRENCY_CAP"

            # 5. Per-symbol concurrent cap (GER40 override = 1)
            if blocked_reason is None:
                eff_sym_cap = sym_caps_u.get(sym, int(cfg.symbol_max_concurrent))
                if active_by_symbol.get(sym, 0) >= eff_sym_cap:
                    blocked_reason = "SYMBOL_CAP"

            # 6. Asset-class concurrent cap (index = 6)
            if blocked_reason is None and cfg.asset_class_caps:
                ac_cap = cfg.asset_class_caps.get(ac)
                if ac_cap is not None and active_by_ac.get(ac, 0) >= int(ac_cap):
                    blocked_reason = "ASSET_CLASS_CAP"

            # 7. Currency net & gross exposure caps (4 / 6)
            pair = sim_mod.extract_currency_pair(sym, ac)
            if blocked_reason is None and pair is not None:
                base_c, quote_c = pair
                new_nb = ccy_net[base_c] + direction
                new_nq = ccy_net[quote_c] - direction
                new_gb = ccy_gross[base_c] + 1
                new_gq = ccy_gross[quote_c] + 1
                if cfg.currency_net_cap is not None and (
                    abs(new_nb) > int(cfg.currency_net_cap) or abs(new_nq) > int(cfg.currency_net_cap)
                ):
                    blocked_reason = "CURRENCY_NET_CAP"
                elif cfg.currency_gross_cap is not None and (
                    new_gb > int(cfg.currency_gross_cap) or new_gq > int(cfg.currency_gross_cap)
                ):
                    blocked_reason = "CURRENCY_GROSS_CAP"

            if blocked_reason is not None:
                guard_blocks[blocked_reason] += 1
                if record_trace:
                    decision_trace.append({
                        "era": era_name,
                        "entry_time_ms": entry_ms,
                        "strategy_id": sid,
                        "symbol": sym,
                        "blocked": True,
                        "reason": blocked_reason,
                        "throttle_mult": 0.0,
                    })
                continue

            base_mult = float(cand.get("risk_mult", 1.0))
            dyn_mult = thr_state.query_multiplier(sym, ac) if thr_state is not None else 1.0
            if dyn_mult < 0.999999:
                throttle_active_trades += 1
            eff_mult = base_mult * dyn_mult

            rec = dict(cand)
            rec["strategy_id"] = sid
            rec["symbol"] = sym
            rec["asset_class"] = ac
            rec["entry_time_ms"] = entry_ms
            rec["exit_time_ms"] = exit_ms
            rec["raw_realized_r"] = float(cand["realized_r"])
            rec["raw_lot_quantized_r"] = float(cand["lot_quantized_r"])
            rec["base_risk_mult"] = base_mult
            rec["throttle_mult"] = dyn_mult
            rec["eff_risk_mult"] = eff_mult
            rec["risk_mult"] = eff_mult

            open_seq += 1
            heapq.heappush(open_heap, (exit_ms, open_seq, rec))
            active_by_strategy[sid] = active_by_strategy.get(sid, 0) + 1
            active_by_symbol[sym] = active_by_symbol.get(sym, 0) + 1
            active_by_ac[ac] = active_by_ac.get(ac, 0) + 1
            if pair is not None:
                base_c, quote_c = pair
                ccy_net[base_c] += direction
                ccy_net[quote_c] -= direction
                ccy_gross[base_c] += 1
                ccy_gross[quote_c] += 1

            conc_events.append((entry_ms, 1))
            conc_events.append((exit_ms, -1))
            admitted.append(rec)
            if record_trace:
                decision_trace.append({
                    "era": era_name,
                    "entry_time_ms": entry_ms,
                    "strategy_id": sid,
                    "symbol": sym,
                    "blocked": False,
                    "reason": "",
                    "throttle_mult": dyn_mult,
                })

        # Flush remaining open trades at era boundary (never crosses 2019-2021 gap)
        while open_heap:
            _, _, closed_t = heapq.heappop(open_heap)
            _retire_one(closed_t)

        if conc_events:
            conc_events.sort(key=lambda ev: (ev[0], ev[1]))
            cur_o = 0
            prev_ts: Optional[int] = None
            idx_e = 0
            n_e = len(conc_events)
            while idx_e < n_e:
                ts_c = conc_events[idx_e][0]
                if prev_ts is not None and ts_c > prev_ts and cur_o > 0:
                    total_open_ms += cur_o * (ts_c - prev_ts)
                while idx_e < n_e and conc_events[idx_e][0] == ts_c:
                    cur_o += conc_events[idx_e][1]
                    idx_e += 1
                if cur_o > peak_open_global:
                    peak_open_global = cur_o
                prev_ts = ts_c

    full_ms = float((span_info or {}).get("era0_span_ms", 0) + (span_info or {}).get("era1_span_ms", 0))
    if full_ms <= 0.0 and admitted:
        e0_tr = [t for t in admitted if t["era"] == "era_2015_2019"]
        e1_tr = [t for t in admitted if t["era"] == "era_2021_2026"]
        ms0 = max(0, max(t["exit_time_ms"] for t in e0_tr) - min(t["entry_time_ms"] for t in e0_tr)) if e0_tr else 0
        ms1 = max(0, max(t["exit_time_ms"] for t in e1_tr) - min(t["entry_time_ms"] for t in e1_tr)) if e1_tr else 0
        full_ms = float(ms0 + ms1)

    avg_open = (float(total_open_ms) / full_ms) if full_ms > 0.0 else 0.0
    total_blocks = sum(guard_blocks.values())
    return {
        "admitted": admitted,
        "raw_candidates": len(candidates),
        "blocked_trades": total_blocks,
        "guard_blocks": guard_blocks,
        "peak_concurrent_open": int(peak_open_global),
        "avg_concurrent_open": round(avg_open, 4),
        "throttle_active_trades": int(throttle_active_trades),
        "throttle_active_pct": round(100.0 * throttle_active_trades / max(len(admitted), 1), 2),
        "brake_trigger_events": int(brake_trigger_events),
        "decision_trace": decision_trace,
    }


def _apply_risk_mult_and_001_quant(
    admitted_unscaled: Sequence[Mapping[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Matches `w12._evaluate_overlay_w12` exact continuous & `0.01`-lot quantization.
    """
    cont_list: List[Dict[str, Any]] = []
    quant_list: List[Dict[str, Any]] = []
    for t in admitted_unscaled:
        m = float(t["risk_mult"])
        rc = dict(t)
        rc["realized_r"] = float(t["realized_r"]) * m
        rc["pure_sl_r"] = float(t["pure_sl_r"]) * m
        rc["pips"] = float(t["pips"]) * m
        cont_list.append(rc)

        rq = dict(t)
        base_q_r = float(t["lot_quantized_r"]) * m
        lot_orig = float(t["lot_1x"])
        if abs(m - 1.0) > 1e-12 and lot_orig > 1e-12 and m > 0.0:
            lot_scaled = max(LOT_MIN_POS, round((lot_orig * m) / LOT_STEP) * LOT_STEP)
            ratio = (lot_scaled / lot_orig) / m
            rq["realized_r"] = base_q_r * ratio
            rq["pure_sl_r"] = float(t["pure_sl_r"]) * m * ratio
            rq["pips"] = float(t["pips"]) * m * ratio
        else:
            rq["realized_r"] = base_q_r
            rq["pure_sl_r"] = float(t["pure_sl_r"]) * m
            rq["pips"] = float(t["pips"]) * m
        quant_list.append(rq)
    return cont_list, quant_list


def evaluate_streak_overlay(
    base_records: Sequence[Mapping[str, Any]],
    base_risk_mults: np.ndarray,
    cfg: sim_mod.PortfolioExperimentConfig,
    per_symbol_caps: Mapping[str, int],
    era_spans: Sequence[Mapping[str, Any]],
    *,
    throttle_spec: Optional[ThrottleSpec] = None,
    cluster_brake_spec: Optional[ClusterBrakeSpec] = None,
    keep_trace: bool = False,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Drops pre-sweep vetoed rows (`base_risk_mults[i] <= 0.0`), runs the strictly
    causal streak/brake sweep, applies continuous + `0.01`-lot quantized scaling,
    and returns exact `v5.3`-parity payload + trade lists.
    """
    allowed_ac = {a.lower() for a in cfg.asset_classes}
    cands_active: List[Dict[str, Any]] = []
    for i, t in enumerate(base_records):
        m = float(base_risk_mults[i])
        if m <= 0.0:
            continue
        if str(t["asset_class"]).lower() not in allowed_ac:
            continue
        if cfg.subset == "non_overlapping" and int(t["in_non_overlapping"]) != 1:
            continue
        rec = dict(t)
        rec["risk_mult"] = m
        cands_active.append(rec)

    elig_syms = sorted({str(t["symbol"]).upper() for t in cands_active})
    span_info = sim_mod.compute_span_years_for_symbols(
        elig_syms, era_spans, cands_active if cands_active else base_records,
    )
    sim = simulate_streak_portfolio_sweep(
        cands_active,
        cfg,
        span_info=span_info,
        per_symbol_caps=per_symbol_caps,
        throttle_spec=throttle_spec,
        cluster_brake_spec=cluster_brake_spec,
        record_trace=keep_trace,
    )
    admitted_unscaled = sim["admitted"]
    cont_tr, quant_tr = _apply_risk_mult_and_001_quant(admitted_unscaled)

    m_vals = (
        np.array([float(t["risk_mult"]) for t in admitted_unscaled], dtype=np.float64)
        if admitted_unscaled
        else np.zeros(0, dtype=np.float64)
    )
    cont_scales: Dict[str, Any] = {}
    quant_scales: Dict[str, Any] = {}
    for scale_key, div, _, label in wbv2.RISK_SCALES:
        mc = wbv2._compute_scaled_metrics_with_dual_era(cont_tr, span_info, lot_divisor=div)
        mc["scale_label"] = label
        cont_scales[scale_key] = mc

        mq = wbv2._compute_scaled_metrics_with_dual_era(quant_tr, span_info, lot_divisor=div)
        mq["scale_label"] = label
        quant_scales[scale_key] = mq

    payload: Dict[str, Any] = {
        "exp_id": cfg.exp_id,
        "pass_type": cfg.pass_type,
        "throttle_id": throttle_spec.spec_id if throttle_spec is not None else "NONE",
        "cluster_brake_id": cluster_brake_spec.spec_id if cluster_brake_spec is not None else "NONE",
        "pre_sweep_vetoed_count": int(np.sum(base_risk_mults <= 0.0)),
        "admitted_trades": len(admitted_unscaled),
        "active_strategies": len({str(t["strategy_id"]) for t in admitted_unscaled}),
        "active_symbols": len({str(t["symbol"]) for t in admitted_unscaled}),
        "blocked_by_guards": int(sim["blocked_trades"]),
        "guard_blocks": dict(sim["guard_blocks"]),
        "peak_concurrent_open": int(sim["peak_concurrent_open"]),
        "avg_concurrent_open": float(sim["avg_concurrent_open"]),
        "throttle_active_trades": int(sim["throttle_active_trades"]),
        "throttle_active_pct": float(sim["throttle_active_pct"]),
        "brake_trigger_events": int(sim["brake_trigger_events"]),
        "mean_risk_mult_admitted": round(float(np.mean(m_vals)) if len(m_vals) else 0.0, 5),
        "continuous_realized_r": cont_scales,
        "lot_quantized_r": quant_scales,
    }
    if keep_trace:
        payload["decision_trace"] = sim["decision_trace"]
    return payload, cont_tr, quant_tr


# ---------------------------------------------------------------------------
# Fast Exact `div_3.0` Prop 10/5/10 Wrapper (0.0 Diff vs `sim_mod`)
# ---------------------------------------------------------------------------
def simulate_prop_10_5_10_div3(
    admitted_trades: Sequence[Mapping[str, Any]],
    *,
    base_risk_pct: float = 0.25,
    p1_target_pct: float = 10.0,
    p2_target_pct: float = 5.0,
    daily_dd_limit_pct: float = 5.0,
    static_max_dd_pct: float = 10.0,
    step_days: int = 5,
) -> Dict[str, Any]:
    """
    Matches `sim_mod.simulate_rolling_prop_challenges` `div_3.0` entry to `0.0`
    diff while avoiding running the other 5 unused prop profiles.
    """
    era_records: List[Tuple[List[Tuple[int, int, int, float]], List[int], List[int]]] = []
    for era_name in sim_mod.ERAS_ORDER:
        sub = sim_mod._ordered_closed_trades([t for t in admitted_trades if str(t["era"]) == era_name])
        if not sub:
            continue
        tuples = [
            (
                int(t["exit_time_ms"]),
                int(t["entry_time_ms"]),
                int(t["exit_time_ms"]) // MS_PER_DAY,
                float(t["realized_r"]),
            )
            for t in sub
        ]
        exit_arr = [x[0] for x in tuples]
        first_day_ms = (min(int(t["entry_time_ms"]) for t in sub) // MS_PER_DAY) * MS_PER_DAY
        last_ms = max(int(t["exit_time_ms"]) for t in sub)
        step_ms = int(step_days) * MS_PER_DAY
        starts: List[int] = []
        cur = first_day_ms
        min_runway = 14 * MS_PER_DAY if (last_ms - first_day_ms) > 21 * MS_PER_DAY else 0
        while cur <= last_ms - min_runway:
            starts.append(cur)
            cur += step_ms
        if not starts:
            starts = [first_day_ms]
        era_records.append((tuples, exit_arr, starts))

    total_starts = 0
    p1_pass = 0
    both_pass = 0
    fail_daily = 0
    fail_max = 0
    incomplete = 0
    p1_days_list: List[float] = []
    both_days_list: List[float] = []
    worst_dd_seen = 0.0

    for tuples, exit_arr, starts in era_records:
        for start_ms in starts:
            total_starts += 1
            idx0 = bisect.bisect_left(exit_arr, start_ms)
            st1, next_idx, p1_end_ms, dd1 = sim_mod._run_prop_phase(
                tuples,
                start_idx=idx0,
                min_entry_ms=start_ms,
                target_pct=p1_target_pct,
                base_risk_pct=base_risk_pct,
                half_risk_dd_pct=None,
                daily_stop_pct=None,
                daily_dd_limit_pct=daily_dd_limit_pct,
                static_max_dd_pct=static_max_dd_pct,
            )
            worst_dd_seen = max(worst_dd_seen, dd1)
            if st1 == "FAIL_DAILY_DD":
                fail_daily += 1
                continue
            if st1 == "FAIL_MAX_DD":
                fail_max += 1
                continue
            if st1 == "INCOMPLETE":
                incomplete += 1
                continue

            p1_pass += 1
            p1_days_list.append(max(0.0, float(p1_end_ms - start_ms) / float(MS_PER_DAY)))

            st2, _, p2_end_ms, dd2 = sim_mod._run_prop_phase(
                tuples,
                start_idx=next_idx,
                min_entry_ms=p1_end_ms + 1,
                target_pct=p2_target_pct,
                base_risk_pct=base_risk_pct,
                half_risk_dd_pct=None,
                daily_stop_pct=None,
                daily_dd_limit_pct=daily_dd_limit_pct,
                static_max_dd_pct=static_max_dd_pct,
            )
            worst_dd_seen = max(worst_dd_seen, dd2)
            if st2 == "FAIL_DAILY_DD":
                fail_daily += 1
            elif st2 == "FAIL_MAX_DD":
                fail_max += 1
            elif st2 == "INCOMPLETE":
                incomplete += 1
            else:
                both_pass += 1
                both_days_list.append(max(0.0, float(p2_end_ms - start_ms) / float(MS_PER_DAY)))

    completed = both_pass + fail_daily + fail_max
    blowups = fail_daily + fail_max
    return {
        "total_starts": int(total_starts),
        "p1_pass_count": int(p1_pass),
        "both_pass_count": int(both_pass),
        "fail_daily_dd_count": int(fail_daily),
        "fail_max_dd_count": int(fail_max),
        "blowup_count": int(blowups),
        "incomplete_count": int(incomplete),
        "p1_pass_rate_pct": round((100.0 * p1_pass / total_starts) if total_starts else 0.0, 2),
        "both_pass_rate_pct": round((100.0 * both_pass / total_starts) if total_starts else 0.0, 2),
        "completed_both_pass_rate_pct": round((100.0 * both_pass / completed) if completed else 0.0, 2),
        "blowup_rate_pct": round((100.0 * blowups / total_starts) if total_starts else 0.0, 2),
        "median_days_to_p1": round(float(np.median(p1_days_list)), 1) if p1_days_list else 0.0,
        "median_days_to_both": round(float(np.median(both_days_list)), 1) if both_days_list else 0.0,
        "worst_dd_pct_seen": round(worst_dd_seen, 2),
    }


# ---------------------------------------------------------------------------
# Losing-Streak & Prop Scorecard
# ---------------------------------------------------------------------------
def _compute_streak_distribution(
    ordered_trades: Sequence[Mapping[str, Any]],
    *,
    is_loss_fn,
    risk_pct_per_r: float,
) -> Dict[str, Any]:
    """
    Computes run-length and cumulative R / compounded % equity loss stats across
    consecutive runs matching `is_loss_fn(r)`. Resets run cleanly at era seam
    so discontinuous 2019 -> 2021 gap never fabricates artificial streaks.
    """
    rfrac = float(risk_pct_per_r) / 100.0
    lengths: List[int] = []
    r_losses: List[float] = []
    pct_losses: List[float] = []

    cur_len = 0
    cur_r_sum = 0.0
    cur_eq_factor = 1.0
    prev_era: Optional[str] = None

    def _flush() -> None:
        nonlocal cur_len, cur_r_sum, cur_eq_factor
        if cur_len > 0:
            lengths.append(cur_len)
            r_losses.append(max(0.0, -cur_r_sum))
            pct_losses.append(max(0.0, (1.0 - cur_eq_factor) * 100.0))
            cur_len = 0
            cur_r_sum = 0.0
            cur_eq_factor = 1.0

    for t in ordered_trades:
        era = str(t.get("era", ""))
        if prev_era is not None and era != prev_era:
            _flush()
        prev_era = era

        rv = float(t["realized_r"])
        if is_loss_fn(rv):
            cur_len += 1
            cur_r_sum += rv
            cur_eq_factor = max(1e-9, cur_eq_factor * (1.0 + rv * rfrac))
        else:
            _flush()
    _flush()

    if not lengths:
        return {
            "total_streaks": 0,
            "p50": 0.0,
            "p90": 0.0,
            "p95": 0.0,
            "p99": 0.0,
            "max": 0,
            "count_ge_10": 0,
            "count_ge_15": 0,
            "worst_streak_r_loss": 0.0,
            "worst_streak_pct_loss": 0.0,
            "p95_streak_pct_loss": 0.0,
            "p99_streak_pct_loss": 0.0,
        }

    la = np.asarray(lengths, dtype=np.float64)
    ra = np.asarray(r_losses, dtype=np.float64)
    pa = np.asarray(pct_losses, dtype=np.float64)
    return {
        "total_streaks": int(len(lengths)),
        "p50": round(float(np.percentile(la, 50)), 2),
        "p90": round(float(np.percentile(la, 90)), 2),
        "p95": round(float(np.percentile(la, 95)), 2),
        "p99": round(float(np.percentile(la, 99)), 2),
        "max": int(np.max(la)),
        "count_ge_10": int(np.sum(la >= 10)),
        "count_ge_15": int(np.sum(la >= 15)),
        "worst_streak_r_loss": round(float(np.max(ra)), 4),
        "worst_streak_pct_loss": round(float(np.max(pa)), 3),
        "p95_streak_pct_loss": round(float(np.percentile(pa, 95)), 3),
        "p99_streak_pct_loss": round(float(np.percentile(pa, 99)), 3),
    }


def _compute_calendar_and_underwater_stats(
    ordered_trades: Sequence[Mapping[str, Any]],
    *,
    risk_pct_per_r: float,
) -> Dict[str, Any]:
    """
    Computes era-aware calendar stats (red days, worst single day %, red weeks,
    % winning months) and underwater duration strictly excluding the 2020 gap
    between `era_2015_2019` and `era_2021_2026`.
    """
    if not ordered_trades:
        return {
            "max_consec_red_days": 0,
            "worst_day_pct": 0.0,
            "max_consec_red_weeks": 0,
            "winning_months_pct": 0.0,
            "active_months": 0,
            "max_underwater_days": 0.0,
        }

    rfrac = float(risk_pct_per_r) / 100.0
    day_eq_factor: Dict[Tuple[str, int], float] = {}
    week_eq_factor: Dict[Tuple[str, int, int], float] = {}
    month_eq_factor: Dict[Tuple[str, int, int], float] = {}

    eq = 1.0
    peak_eq = 1.0
    uw_days_accum = 0.0
    max_uw_days = 0.0
    seg_era: Optional[str] = None
    seg_anchor_ms: int = 0
    seg_last_ms: int = 0

    day_cal_cache: Dict[int, Tuple[int, int, int, int]] = {}
    for t in ordered_trades:
        era = str(t.get("era", ""))
        xt_ms = int(t["exit_time_ms"])
        rv = float(t["realized_r"])
        mult = max(1e-9, 1.0 + rv * rfrac)

        # Era-segmented underwater duration tracking (no artificial 2020 gap!)
        if seg_era is None:
            seg_era = era
            seg_anchor_ms = xt_ms
            seg_last_ms = xt_ms
        elif era != seg_era:
            if eq < peak_eq - 1e-12:
                uw_days_accum += max(0.0, float(seg_last_ms - seg_anchor_ms) / float(MS_PER_DAY))
                if uw_days_accum > max_uw_days:
                    max_uw_days = uw_days_accum
            seg_era = era
            seg_anchor_ms = xt_ms
            seg_last_ms = xt_ms

        eq = max(1e-9, eq * mult)
        if eq >= peak_eq - 1e-12:
            if peak_eq < eq:
                peak_eq = eq
            cur_uw = uw_days_accum + max(0.0, float(xt_ms - seg_anchor_ms) / float(MS_PER_DAY))
            if cur_uw > max_uw_days:
                max_uw_days = cur_uw
            uw_days_accum = 0.0
            seg_anchor_ms = xt_ms
        else:
            cur_uw = uw_days_accum + max(0.0, float(xt_ms - seg_anchor_ms) / float(MS_PER_DAY))
            if cur_uw > max_uw_days:
                max_uw_days = cur_uw
        seg_last_ms = xt_ms

        day_idx = xt_ms // MS_PER_DAY
        dk = (era, day_idx)
        day_eq_factor[dk] = day_eq_factor.get(dk, 1.0) * mult

        dinfo = day_cal_cache.get(day_idx)
        if dinfo is None:
            dt = datetime.fromtimestamp(day_idx * 86400, tz=timezone.utc)
            iso = dt.isocalendar()
            dinfo = (int(iso.year), int(iso.week), int(dt.year), int(dt.month))
            day_cal_cache[day_idx] = dinfo
        iso_y, iso_w, cal_y, cal_m = dinfo
        wk = (era, iso_y, iso_w)
        week_eq_factor[wk] = week_eq_factor.get(wk, 1.0) * mult

        mk = (era, cal_y, cal_m)
        month_eq_factor[mk] = month_eq_factor.get(mk, 1.0) * mult

    # Consecutive red days (reset at era seam)
    max_red_days = 0
    cur_red_days = 0
    worst_day_pct = 0.0
    prev_era_d: Optional[str] = None
    for (era, _), fac in sorted(day_eq_factor.items()):
        ret_pct = (fac - 1.0) * 100.0
        if ret_pct < worst_day_pct:
            worst_day_pct = ret_pct
        if prev_era_d is not None and era != prev_era_d:
            cur_red_days = 0
        prev_era_d = era
        if ret_pct < 0.0:
            cur_red_days += 1
            if cur_red_days > max_red_days:
                max_red_days = cur_red_days
        else:
            cur_red_days = 0

    # Consecutive red weeks (reset at era seam)
    max_red_weeks = 0
    cur_red_weeks = 0
    prev_era_w: Optional[str] = None
    for (era, _, _), fac in sorted(week_eq_factor.items()):
        ret_pct = (fac - 1.0) * 100.0
        if prev_era_w is not None and era != prev_era_w:
            cur_red_weeks = 0
        prev_era_w = era
        if ret_pct < 0.0:
            cur_red_weeks += 1
            if cur_red_weeks > max_red_weeks:
                max_red_weeks = cur_red_weeks
        else:
            cur_red_weeks = 0

    active_months = len(month_eq_factor)
    win_months = sum(1 for fac in month_eq_factor.values() if fac > 1.0)
    win_months_pct = (100.0 * win_months / active_months) if active_months else 0.0

    return {
        "max_consec_red_days": int(max_red_days),
        "worst_day_pct": round(float(worst_day_pct), 3),
        "max_consec_red_weeks": int(max_red_weeks),
        "winning_months_pct": round(float(win_months_pct), 2),
        "active_months": int(active_months),
        "max_underwater_days": round(float(max_uw_days), 1),
    }


def compute_slice_scorecard(
    trades: Sequence[Mapping[str, Any]],
    span_years: float,
    *,
    risk_pct_per_r: float = 0.25,
    include_prop: bool = True,
    already_ordered: bool = False,
) -> Dict[str, Any]:
    """
    Computes the full v5.4 Losing-Streak & Prop Scorecard for an arbitrary slice
    (e.g., Full 45-Strategy Portfolio or Pure 5-Index Slice).
    """
    ordered = trades if already_ordered else sim_mod._ordered_closed_trades(trades)
    lot_divisor = 0.75 / max(float(risk_pct_per_r), 1e-9)
    base_m = sim_mod.compute_r_curve_metrics(ordered, float(span_years), lot_divisor=lot_divisor)

    n = len(ordered)
    if n > 0:
        r_arr = np.array([float(t["realized_r"]) for t in ordered], dtype=np.float64)
        er_arr = np.array([int(t.get("exit_reason", 0)) for t in ordered], dtype=np.int32)
        be_lock_cnt = int(np.sum((r_arr >= -0.01) & (r_arr <= 0.55)))
        trail_be_4_cnt = int(np.sum(er_arr == EXIT_REASON_TRAIL_BE))
        sl_1_cnt = int(np.sum(er_arr == EXIT_REASON_SL))
        tp_2_cnt = int(np.sum(er_arr == EXIT_REASON_TP))
        sig_3_cnt = int(np.sum(er_arr == EXIT_REASON_SIGNAL))
    else:
        be_lock_cnt = 0
        trail_be_4_cnt = 0
        sl_1_cnt = 0
        tp_2_cnt = 0
        sig_3_cnt = 0

    eq_streak = _compute_streak_distribution(
        ordered, is_loss_fn=lambda r: r < -0.01, risk_pct_per_r=risk_pct_per_r,
    )
    strict_streak = _compute_streak_distribution(
        ordered, is_loss_fn=lambda r: r <= 0.0, risk_pct_per_r=risk_pct_per_r,
    )
    cal_stats = _compute_calendar_and_underwater_stats(ordered, risk_pct_per_r=risk_pct_per_r)

    out: Dict[str, Any] = {
        "trades": int(base_m["trades"]),
        "total_r": float(base_m["total_r"]),
        "cagr_pct": float(base_m["compounded_ann_return_pct"]),
        "max_dd_pct": float(base_m["compounded_max_dd_pct"]),
        "max_dd_r": float(base_m["max_dd_r"]),
        "calmar": float(base_m["compounded_calmar"]),
        "sharpe": float(base_m["sharpe"]),
        "profit_factor": float(base_m["profit_factor_r"]),
        "exp_r": float(base_m["exp_r"]),
        "win_rate_pct": float(base_m["win_rate_pct"]),
        "be_lock_scratch_pct": round((100.0 * be_lock_cnt / n) if n else 0.0, 2),
        "exit_reason_counts": {
            "sl_1": sl_1_cnt,
            "tp_2": tp_2_cnt,
            "signal_3": sig_3_cnt,
            "trail_be_4": trail_be_4_cnt,
            "trail_be_4_pct": round((100.0 * trail_be_4_cnt / n) if n else 0.0, 2),
        },
        "equity_loss_streak": eq_streak,
        "strict_nonwin_streak": strict_streak,
        "calendar_stats": cal_stats,
    }
    if include_prop:
        out["prop_10_5_10_div3"] = simulate_prop_10_5_10_div3(
            ordered,
            base_risk_pct=risk_pct_per_r,
            p1_target_pct=10.0,
            p2_target_pct=5.0,
            daily_dd_limit_pct=5.0,
            static_max_dd_pct=10.0,
        )
    return out


def compute_dual_slice_scorecards(
    trades: Sequence[Mapping[str, Any]],
    era_spans: Sequence[Mapping[str, Any]],
    *,
    risk_pct_per_r: float = 0.25,
    include_prop: bool = True,
    index_symbols: Sequence[str] = FIVE_1TO4_INDICES,
) -> Dict[str, Any]:
    """
    Computes the v5.4 Scorecard for BOTH Full Portfolio and Pure 5-Index Slice
    across `full_10yr`, `discovery` (`is_holdout == 0`), and `holdout` (`is_holdout == 1`).
    """
    idx_set = {s.upper() for s in index_symbols}
    all_syms = sorted({str(t["symbol"]).upper() for t in trades})
    idx_syms = sorted(idx_set & set(all_syms)) or sorted(idx_set)
    sp_full = sim_mod.compute_span_years_for_symbols(all_syms, era_spans, trades)
    sp_idx = sim_mod.compute_span_years_for_symbols(idx_syms, era_spans, trades)

    ordered_all = sim_mod._ordered_closed_trades(trades)
    idx_tr = [t for t in ordered_all if str(t["symbol"]).upper() in idx_set]
    disc_all = [t for t in ordered_all if int(t["is_holdout"]) == 0]
    ho_all = [t for t in ordered_all if int(t["is_holdout"]) == 1]
    disc_idx = [t for t in idx_tr if int(t["is_holdout"]) == 0]
    ho_idx = [t for t in idx_tr if int(t["is_holdout"]) == 1]

    return {
        "full_portfolio": {
            "full_10yr": compute_slice_scorecard(ordered_all, float(sp_full["full_years"]), risk_pct_per_r=risk_pct_per_r, include_prop=include_prop, already_ordered=True),
            "discovery": compute_slice_scorecard(disc_all, float(sp_full["discovery_years"]), risk_pct_per_r=risk_pct_per_r, include_prop=False, already_ordered=True),
            "holdout": compute_slice_scorecard(ho_all, float(sp_full["holdout_years"]), risk_pct_per_r=risk_pct_per_r, include_prop=include_prop, already_ordered=True),
        },
        "pure_5_index_slice": {
            "full_10yr": compute_slice_scorecard(idx_tr, float(sp_idx["full_years"]), risk_pct_per_r=risk_pct_per_r, include_prop=include_prop, already_ordered=True),
            "discovery": compute_slice_scorecard(disc_idx, float(sp_idx["discovery_years"]), risk_pct_per_r=risk_pct_per_r, include_prop=False, already_ordered=True),
            "holdout": compute_slice_scorecard(ho_idx, float(sp_idx["holdout_years"]), risk_pct_per_r=risk_pct_per_r, include_prop=include_prop, already_ordered=True),
        },
    }


# ---------------------------------------------------------------------------
# Hybrid Fleet Helper (Exact Match to v5.3)
# ---------------------------------------------------------------------------
def build_v53_cfg(
    exp_id: str,
    pass_type: str,
    subset: str = "non_overlapping",
    *,
    index_cap: int = 6,
) -> Tuple[sim_mod.PortfolioExperimentConfig, Dict[str, int]]:
    caps = dict(DEFAULT_ASSET_CLASS_CAPS)
    caps["index"] = int(index_cap)
    cfg = sim_mod.PortfolioExperimentConfig(
        exp_id=exp_id,
        description=exp_id,
        pass_type=pass_type,
        asset_classes=sim_mod.ALL_ASSET_CLASSES,
        subset=subset,
        concurrency_cap=24,
        symbol_max_concurrent=2,
        post_sl_symbol_cooldown_minutes=30,
        friday_cutoff_hour_utc=19,
        currency_net_cap=4,
        currency_gross_cap=6,
        asset_class_caps=caps,
    )
    return cfg, dict(DEFAULT_PER_SYMBOL_CAP_OVERRIDES)


# ---------------------------------------------------------------------------
# Self-Test (Causality, BE Scratch Immunity, Era Reset, Exact v5.3 Parity)
# ---------------------------------------------------------------------------
def _make_synth_trade(
    idx: int,
    *,
    era: str = "era_2015_2019",
    sym: str = "DJI30",
    ac: str = "index",
    entry_ms: int,
    exit_ms: int,
    realized_r: float,
    exit_reason: int = 1,
    direction: int = 1,
    lot_1x: float = 0.10,
) -> Dict[str, Any]:
    return {
        "strategy_id": f"{sym}_S{idx % 3}",
        "symbol": sym,
        "asset_class": ac,
        "tier": "STRICT_DEPLOYABLE",
        "in_non_overlapping": 1,
        "in_diversified": 0,
        "era": era,
        "week_num": 1 + (entry_ms // (7 * MS_PER_DAY)),
        "is_holdout": 0,
        "entry_time_ms": int(entry_ms),
        "exit_time_ms": int(exit_ms),
        "direction": int(direction),
        "pips": float(realized_r) * 10.0,
        "exit_reason": int(exit_reason),
        "lot_1x": float(lot_1x),
        "realized_r": float(realized_r),
        "lot_quantized_r": float(realized_r),
        "pure_sl_r": float(realized_r),
        "risk_mult": 1.0,
    }


def _test_causality_and_mechanisms() -> Dict[str, Any]:
    cfg, psc = build_v53_cfg("selftest", "1x", "non_overlapping", index_cap=6)
    base_ms = 1_500_000_000_000  # Monday-ish UTC timestamp
    # Pick a clean Tuesday 08:00 UTC start so Friday cutoff never triggers
    dt0 = datetime(2017, 6, 6, 8, 0, 0, tzinfo=timezone.utc)
    t0 = int(dt0.timestamp() * 1000)

    # Build 20 sequential non-overlapping index + FX trades with deep losses then win then losses
    # (exercises every throttle TH_01..TH_06 and every cluster brake BR_01..BR_06!)
    trades: List[Dict[str, Any]] = []
    for i in range(20):
        et = t0 + i * 3 * MS_PER_HOUR
        xt = et + 30 * MS_PER_MIN
        sym = "DJI30" if i % 2 == 0 else "SPXUSD"
        r = -1.0 if i < 16 else (2.5 if i == 16 else -1.0)
        er = EXIT_REASON_SL if r < 0 else EXIT_REASON_TP
        trades.append(_make_synth_trade(i, sym=sym, ac="index", entry_ms=et, exit_ms=xt, realized_r=r, exit_reason=er))
    # Add 2 FX trades during the same window
    for j in range(2):
        et = t0 + (j + 4) * 3 * MS_PER_HOUR + 10 * MS_PER_MIN
        xt = et + 20 * MS_PER_MIN
        trades.append(_make_synth_trade(100 + j, sym="EURUSD", ac="forex", entry_ms=et, exit_ms=xt, realized_r=-1.0, exit_reason=EXIT_REASON_SL))

    t_cut = t0 + 9 * 3 * MS_PER_HOUR

    # 1. Causality invariance test: perturb ALL future trades (entry_time_ms > t_cut)
    #    for EVERY throttle (TH_01..TH_06) and EVERY brake (BR_01..BR_06)
    perturbed = []
    for t in trades:
        tc = dict(t)
        if tc["entry_time_ms"] > t_cut:
            tc["realized_r"] = 50.0 if tc["realized_r"] < 0 else -50.0
            tc["exit_reason"] = EXIT_REASON_TP if tc["exit_reason"] == EXIT_REASON_SL else EXIT_REASON_SL
            tc["exit_time_ms"] = tc["entry_time_ms"] + 5 * MS_PER_MIN
        perturbed.append(tc)

    for th in THROTTLE_SPECS:
        s1 = simulate_streak_portfolio_sweep(trades, cfg, per_symbol_caps=psc, throttle_spec=th)
        s2 = simulate_streak_portfolio_sweep(perturbed, cfg, per_symbol_caps=psc, throttle_spec=th)
        tr1 = [d for d in s1["decision_trace"] if d["entry_time_ms"] <= t_cut]
        tr2 = [d for d in s2["decision_trace"] if d["entry_time_ms"] <= t_cut]
        assert tr1 == tr2, f"Causality violation in throttle {th.spec_id}!"
        assert s1["throttle_active_trades"] > 0, f"Throttle {th.spec_id} never fired on test sequence!"

    # Add a tight multi-symbol index SL burst at t0 + 60h to test EVERY brake BR_01..BR_06
    # (uses clean sibling UKXGBP / DJI30 so per-symbol POST_SL_COOLDOWN never masks CLUSTER_BRAKE!)
    tb = t0 + 60 * MS_PER_HOUR
    burst_trades = [
        _make_synth_trade(200, sym="GER40", ac="index", entry_ms=tb, exit_ms=tb + 20 * MS_PER_MIN, realized_r=-1.0, exit_reason=EXIT_REASON_SL),
        _make_synth_trade(201, sym="FRXEUR", ac="index", entry_ms=tb + 25 * MS_PER_MIN, exit_ms=tb + 45 * MS_PER_MIN, realized_r=-1.0, exit_reason=EXIT_REASON_SL),
        _make_synth_trade(202, sym="UKXGBP", ac="index", entry_ms=tb + 55 * MS_PER_MIN, exit_ms=tb + 75 * MS_PER_MIN, realized_r=-1.0, exit_reason=EXIT_REASON_SL),
        _make_synth_trade(203, sym="DJI30", ac="index", entry_ms=tb + 80 * MS_PER_MIN, exit_ms=tb + 100 * MS_PER_MIN, realized_r=-1.0, exit_reason=EXIT_REASON_SL),
        _make_synth_trade(204, sym="SPXUSD", ac="index", entry_ms=tb + 105 * MS_PER_MIN, exit_ms=tb + 125 * MS_PER_MIN, realized_r=-1.0, exit_reason=EXIT_REASON_SL),
        _make_synth_trade(205, sym="HKXHKD", ac="index", entry_ms=tb + 130 * MS_PER_MIN, exit_ms=tb + 150 * MS_PER_MIN, realized_r=-1.0, exit_reason=EXIT_REASON_SL),
    ]
    trades.extend(burst_trades)
    perturbed.extend([dict(x) for x in burst_trades])
    for br in CLUSTER_BRAKE_SPECS:
        s1 = simulate_streak_portfolio_sweep(trades, cfg, per_symbol_caps=psc, cluster_brake_spec=br)
        s2 = simulate_streak_portfolio_sweep(perturbed, cfg, per_symbol_caps=psc, cluster_brake_spec=br)
        tr1 = [d for d in s1["decision_trace"] if d["entry_time_ms"] <= t_cut]
        tr2 = [d for d in s2["decision_trace"] if d["entry_time_ms"] <= t_cut]
        assert tr1 == tr2, f"Causality violation in brake {br.spec_id}!"
        assert s1["guard_blocks"]["CLUSTER_BRAKE"] > 0, f"Brake {br.spec_id} never blocked on test cluster SL burst!"

    # 2. M3 EXIT_REASON_TRAIL_BE == 4 scratch immunity test: must NOT trip M2 SL brake
    be_trades = [
        _make_synth_trade(0, sym="DJI30", ac="index", entry_ms=t0, exit_ms=t0 + 15 * MS_PER_MIN, realized_r=0.0, exit_reason=EXIT_REASON_TRAIL_BE),
        _make_synth_trade(1, sym="SPXUSD", ac="index", entry_ms=t0 + 20 * MS_PER_MIN, exit_ms=t0 + 35 * MS_PER_MIN, realized_r=0.25, exit_reason=EXIT_REASON_TRAIL_BE),
        _make_synth_trade(2, sym="DJI30", ac="index", entry_ms=t0 + 45 * MS_PER_MIN, exit_ms=t0 + 60 * MS_PER_MIN, realized_r=1.0, exit_reason=EXIT_REASON_TP),
    ]
    for br in CLUSTER_BRAKE_SPECS:
        sb = simulate_streak_portfolio_sweep(be_trades, cfg, per_symbol_caps=psc, cluster_brake_spec=br)
        assert sb["guard_blocks"]["CLUSTER_BRAKE"] == 0, f"BE scratch falsely tripped {br.spec_id}!"
        assert sb["brake_trigger_events"] == 0, f"BE scratch falsely incremented brake trigger in {br.spec_id}!"

    # 3. Era reset test: 4 losses at end of era_2015_2019 must NOT throttle first trade of era_2021_2026
    dt1 = datetime(2022, 2, 1, 8, 0, 0, tzinfo=timezone.utc)
    t1 = int(dt1.timestamp() * 1000)
    era_trades = [
        _make_synth_trade(i, era="era_2015_2019", sym="DJI30", ac="index", entry_ms=t0 + i * MS_PER_HOUR, exit_ms=t0 + i * MS_PER_HOUR + 15 * MS_PER_MIN, realized_r=-1.0, exit_reason=EXIT_REASON_SL)
        for i in range(6)
    ] + [
        _make_synth_trade(99, era="era_2021_2026", sym="DJI30", ac="index", entry_ms=t1, exit_ms=t1 + 15 * MS_PER_MIN, realized_r=1.0, exit_reason=EXIT_REASON_TP),
    ]
    s_era = simulate_streak_portfolio_sweep(era_trades, cfg, per_symbol_caps=psc, throttle_spec=THROTTLE_MAP["TH_01_IDX_STREAK4_HALF"])
    e2_adm = [t for t in s_era["admitted"] if t["era"] == "era_2021_2026"]
    assert len(e2_adm) == 1 and abs(e2_adm[0]["throttle_mult"] - 1.0) < 1e-12, "Throttle leaked across era boundary!"

    # 4. Scorecard BE scratch distinction + era gap underwater test
    sc_tr = [
        _make_synth_trade(0, era="era_2015_2019", entry_ms=t0, exit_ms=t0 + MS_PER_DAY, realized_r=-1.0, exit_reason=EXIT_REASON_SL),
        _make_synth_trade(1, era="era_2015_2019", entry_ms=t0 + 2 * MS_PER_DAY, exit_ms=t0 + 3 * MS_PER_DAY, realized_r=0.0, exit_reason=EXIT_REASON_TRAIL_BE),
        _make_synth_trade(2, era="era_2015_2019", entry_ms=t0 + 4 * MS_PER_DAY, exit_ms=t0 + 5 * MS_PER_DAY, realized_r=-1.0, exit_reason=EXIT_REASON_SL),
        _make_synth_trade(3, era="era_2021_2026", entry_ms=t1, exit_ms=t1 + MS_PER_DAY, realized_r=3.0, exit_reason=EXIT_REASON_TP),
    ]
    sc = compute_slice_scorecard(sc_tr, span_years=2.0, risk_pct_per_r=0.25, include_prop=False)
    assert sc["equity_loss_streak"]["max"] == 1, f"Expected equity_loss_streak=1, got {sc['equity_loss_streak']['max']}"
    assert sc["strict_nonwin_streak"]["max"] == 3, f"Expected strict_nonwin_streak=3, got {sc['strict_nonwin_streak']['max']}"
    assert sc["calendar_stats"]["max_underwater_days"] < 10.0, f"Underwater leaked across 2020 gap: {sc['calendar_stats']['max_underwater_days']}"
    assert sc["exit_reason_counts"]["trail_be_4"] == 1

    # 5. Source hygiene: zero bare currency chars, zero literal excluded tokens
    src_text = Path(__file__).read_text(encoding="utf-8")
    assert _FORBIDDEN_CHAR not in src_text, "Forbidden currency char found in source!"
    for tok in _excluded_symbol_tokens():
        assert tok not in src_text.upper(), f"Forbidden excluded-symbol literal found in source: {tok}"

    return {
        "causality_throttles_checked": len(THROTTLE_SPECS),
        "causality_brakes_checked": len(CLUSTER_BRAKE_SPECS),
        "be_scratch_brake_immunity": True,
        "era_reset_verified": True,
        "scorecard_streak_distinction_verified": True,
        "zero_currency_char_and_excluded_literals": True,
    }


def _test_v53_baseline_parity() -> Dict[str, Any]:
    """Verifies exact `0.0` diff against `v5.3/PORTFOLIO_10YR_REPORT.json`."""
    rep_path = ROOT_DIR / "v5.3" / "PORTFOLIO_10YR_REPORT.json"
    trades_pq = ROOT_DIR / "v5.2" / "whitebox_meta" / "v52_60strat_10yr_features_trades.parquet"
    idx_vars_pq = ROOT_DIR / "v5.2" / "indices_half_sl" / "v52_19idx_10yr_sl_variants_trades.parquet"
    era_spans_p = ROOT_DIR / "v5.2" / "whitebox_meta" / "v52_60strat_era_spans.json"
    if not (rep_path.is_file() and trades_pq.is_file() and idx_vars_pq.is_file()):
        raise FileNotFoundError("Missing v5.3 report or v5.2 parquets for parity check")

    v53_rep = json.loads(rep_path.read_text(encoding="utf-8"))
    era_spans = wbv2.load_era_spans_flexible(era_spans_p)

    req_cols = list(wbv2.REQUIRED_PARQUET_COLUMNS) + ["ac_canon", "ac_v51"]
    parity: Dict[str, Any] = {}

    for pt in ("1x", "stress13x"):
        df_base, _ = wbv2.load_pass_dataframe_v2(trades_pq, pt)
        for col in w12.CATEGORY_COLS:
            if col in df_base.columns:
                df_base[col] = df_base[col].astype(str)
        df_nonidx = df_base.loc[df_base["ac_canon"] != "indices", req_cols].reset_index(drop=True)
        df_ukx = df_base.loc[df_base["symbol"] == "UKXGBP", req_cols].reset_index(drop=True)
        del df_base
        gc.collect()

        idx_cap2 = w12.load_idx_variant_df(idx_vars_pq, "IDX_SL_050_CAP2", pt, enforce_6_index_symbols=True)
        idx_5 = idx_cap2.loc[idx_cap2["symbol"].isin(FIVE_1TO4_INDICES), req_cols].copy()
        idx_6 = idx_cap2[req_cols].copy()
        del idx_cap2

        df_h5 = w12._sort_canonical_trades(pd.concat([df_nonidx, df_ukx, idx_5], ignore_index=True))
        df_h6 = w12._sort_canonical_trades(pd.concat([df_nonidx, idx_6], ignore_index=True))
        del df_nonidx, df_ukx, idx_5, idx_6
        gc.collect()

        recs_h5 = wbv2._df_to_base_records(df_h5)
        syms_h5 = df_h5["symbol"].astype(str).str.upper().to_numpy()
        ones_h5 = np.ones(len(df_h5), dtype=np.float64)
        m_050 = np.where(np.isin(syms_h5, list(FIVE_1TO4_INDICES)), 2.0, 1.0).astype(np.float64)
        m_0375 = np.where(np.isin(syms_h5, list(FIVE_1TO4_INDICES)), 1.5, 1.0).astype(np.float64)
        del df_h5

        recs_h6 = wbv2._df_to_base_records(df_h6)
        ones_h6 = np.ones(len(df_h6), dtype=np.float64)
        del df_h6
        gc.collect()

        checks = [
            ("v53_nonov_5idx14_ger40cap1_025pct", recs_h5, ones_h5),
            ("v53_personal_idx050pct_fx025pct", recs_h5, m_050),
            ("v53_personal_idx0375pct_fx025pct", recs_h5, m_0375),
            ("v53_prop_all6idx14_ger40cap1_025pct", recs_h6, ones_h6),
        ]
        for pid, recs, mults in checks:
            cfg, psc = build_v53_cfg(pid, pt, "non_overlapping", index_cap=6)
            pay, ct, _ = evaluate_streak_overlay(recs, mults, cfg, psc, era_spans)
            ref_p = v53_rep["profiles"][pid][f"pass_{pt}"]
            rc = ref_p["continuous_realized_r"]["scale_1x_025pct"]
            gc_m = pay["continuous_realized_r"]["scale_1x_025pct"]
            rq = ref_p["lot_quantized_r"]["scale_1x_025pct"]
            gq_m = pay["lot_quantized_r"]["scale_1x_025pct"]

            diffs = {
                "trades": abs(int(gc_m["trades"]) - int(rc["trades"])),
                "total_r": round(abs(float(gc_m["total_r"]) - float(rc["total_r"])), 8),
                "max_dd_pct": round(abs(float(gc_m["max_dd_pct"]) - float(rc["max_dd_pct"])), 8),
                "calmar": round(abs(float(gc_m["calmar"]) - float(rc["calmar"])), 8),
                "holdout_total_r": round(abs(float(gc_m["holdout_total_r"]) - float(rc["holdout_total_r"])), 8),
                "holdout_calmar": round(abs(float(gc_m["holdout_calmar"]) - float(rc["holdout_calmar"])), 8),
                "quant_total_r": round(abs(float(gq_m["total_r"]) - float(rq["total_r"])), 8),
                "quant_calmar": round(abs(float(gq_m["calmar"]) - float(rq["calmar"])), 8),
            }
            if pt == "1x" and pid == "v53_nonov_5idx14_ger40cap1_025pct":
                prop_ref = v53_rep["profiles"][pid]["summary_compact"]["prop_10_5_10_full_1x_div3"]
                prop_got = simulate_prop_10_5_10_div3(ct, base_risk_pct=0.25)
                diffs["prop_both_pass_pct"] = round(abs(prop_got["both_pass_rate_pct"] - prop_ref["both_pass_rate_pct"]), 8)
                diffs["prop_fail_daily"] = abs(prop_got["fail_daily_dd_count"] - prop_ref["fail_daily_dd_count"])
                diffs["prop_fail_max"] = abs(prop_got["fail_max_dd_count"] - prop_ref["fail_max_dd_count"])
                diffs["prop_median_days"] = round(abs(prop_got["median_days_to_both"] - prop_ref["median_days_to_both"]), 8)

            max_diff = max(float(v) for v in diffs.values())
            parity[f"{pid}__{pt}"] = {"max_diff": max_diff, "diffs": diffs}
            assert max_diff == 0.0, f"Parity diff != 0.0 for {pid} ({pt}): {diffs}"

        del recs_h5, recs_h6
        gc.collect()

    return parity


def run_self_test() -> int:
    mech = _test_causality_and_mechanisms()
    parity = _test_v53_baseline_parity()
    cur_rss, peak_rss = wbv2._process_memory_mb()
    out = {
        "status": "PASS",
        "mechanisms": mech,
        "v53_parity": parity,
        "rss_mb": round(cur_rss, 2),
        "peak_rss_mb": round(peak_rss, 2),
    }
    print(f"[SELF-TEST STREAK SIM PASS] {json.dumps(out)}", flush=True)
    assert peak_rss < 750.0, f"Peak RSS exceeded 750 MB: {peak_rss:.2f}"
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description="v5.4 causal streak-adaptive portfolio simulator.")
    p.add_argument("--self-test", action="store_true", help="Run causality, BE-scratch, era-reset, and 0.0 v5.3 parity tests.")
    args = p.parse_args(argv)
    if args.self_test:
        return run_self_test()
    print("Use --self-test or import from evaluate_streak_mechanisms.py", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
