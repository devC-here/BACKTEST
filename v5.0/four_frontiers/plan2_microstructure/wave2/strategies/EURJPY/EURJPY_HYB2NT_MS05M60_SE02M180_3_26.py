#!/usr/bin/env python3
"""Standalone Causal Microstructure Composite Strategy: EURJPY_HYB2NT_MS05M60_SE02M180_3_26 (EURJPY)"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from tick_engine.core.config import PIP_SIZES, PIP_VALUES_USD
from ta_edge_sop.four_frontiers.plan2_tick_microstructure import (
    _map_bar_signals_to_ticks,
    build_live_micro_context,
    compute_ms_composite_m15_signals,
)

COMPONENTS: List[Dict[str, Any]] = [{'family': 'MS_05', 'tf': 60, 'params': {'qa_th': 0.14, 'r_th': 44.0, 'sess': 'all_clean', 'exit_mode': 'be_ratchet', 'sl_m': 1.7, 'tp_m': 3.8, 'max_hold': 34, 'roll_flat': -1, 'atr_max': 1.8, 'sizing_mode': 'atr_norm', 'target_risk_usd': 78.0}}, {'family': 'SE_02', 'tf': 180, 'params': {'win': (12, 14), 'dow_set': 'mon_tue', 'dir_m': 'fade', 'exit_mode': 'be_ratchet', 'sl_m': 1.4, 'tp_m': 2.8, 'max_hold': 18, 'atr_max': 1.65, 'sizing_mode': 'atr_norm', 'target_risk_usd': 78.0}}]


class CompositeMicrostructure10YrStrategy:
    name = "EURJPY_HYB2NT_MS05M60_SE02M180_3_26"
    tf_min = 15
    max_spread = 3.2
    sizing_mode = "atr_norm"
    target_risk_usd = 78.0
    min_lot = 0.04
    max_lot = 0.5

    def __init__(self, symbol: str = "EURJPY", asset: Optional[str] = None, pip_size: Optional[float] = None, **kwargs):
        self.symbol = (asset or symbol or "EURJPY").upper()
        self.pip_size = float(pip_size if pip_size is not None else PIP_SIZES.get(self.symbol, 0.0001))

    def compute_lots(self, sl_pips: float) -> float:
        pv = float(PIP_VALUES_USD.get(self.symbol, 10.0))
        return float(np.round(np.clip(self.target_risk_usd / (max(float(sl_pips), 5.0) * pv), self.min_lot, self.max_lot), 2))

    def generate_signals(self, ticks: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        n_ticks = len(ticks)
        if n_ticks == 0:
            return (
                np.zeros(0, dtype=np.int8),
                np.zeros(0, dtype=np.float64),
                np.zeros(0, dtype=np.float64),
            )
        m15_ctx = build_live_micro_context(ticks, symbol=self.symbol, tf_min=15, pip_size=self.pip_size)
        if m15_ctx is None or m15_ctx["n"] == 0:
            return (
                np.zeros(n_ticks, dtype=np.int8),
                np.zeros(n_ticks, dtype=np.float64),
                np.zeros(n_ticks, dtype=np.float64),
            )
        bar_sigs, bar_sl, bar_tp = compute_ms_composite_m15_signals(
            m15_ctx, COMPONENTS, self.max_spread, enable_trail=False
        )
        return _map_bar_signals_to_ticks(
            ticks, m15_ctx["cm"], bar_sigs, bar_sl, bar_tp, self.pip_size, self.max_spread
        )


Strategy = CompositeMicrostructure10YrStrategy
