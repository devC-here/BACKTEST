#!/usr/bin/env python3
"""Standalone Causal Microstructure Composite Strategy: USDCHF_MC3_MS05M60_MS05M120_MS01M240_2_8_10 (USDCHF)"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from tick_engine.core.config import PIP_SIZES, PIP_VALUES_USD
from ta_edge_sop.four_frontiers.plan2_tick_microstructure import (
    _map_bar_signals_to_ticks,
    build_live_micro_context,
    compute_ms_composite_m15_signals,
)

COMPONENTS: List[Dict[str, Any]] = [{'family': 'MS_05', 'tf': 60, 'params': {'qa_th': 0.14, 'r_th': 56.0, 'sess': 'lon_ny', 'exit_mode': 'tp_time', 'sl_m': 1.9, 'tp_m': 4.6, 'max_hold': 48, 'roll_flat': -1, 'atr_max': 1.8, 'sizing_mode': 'atr_norm', 'target_risk_usd': 78.0}}, {'family': 'MS_05', 'tf': 120, 'params': {'qa_th': 0.14, 'r_th': 56.0, 'sess': 'all_clean', 'exit_mode': 'be_ratchet', 'sl_m': 1.7, 'tp_m': 3.8, 'max_hold': 34, 'roll_flat': -1, 'atr_max': 1.8, 'sizing_mode': 'atr_norm', 'target_risk_usd': 78.0}}, {'family': 'MS_01', 'tf': 240, 'params': {'mode': 'abs_rev', 'z_th': 1.1, 'sess': 'lon_ny', 'exit_mode': 'be_ratchet', 'sl_m': 1.5, 'tp_m': 3.2, 'max_hold': 26, 'roll_flat': -1, 'atr_max': 1.8, 'sizing_mode': 'atr_norm', 'target_risk_usd': 78.0}}]


class CompositeMicrostructure10YrStrategy:
    name = "USDCHF_MC3_MS05M60_MS05M120_MS01M240_2_8_10"
    tf_min = 15
    max_spread = 2.5
    sizing_mode = "atr_norm"
    target_risk_usd = 78.0
    min_lot = 0.04
    max_lot = 0.5

    def __init__(self, symbol: str = "USDCHF", asset: Optional[str] = None, pip_size: Optional[float] = None, **kwargs):
        self.symbol = (asset or symbol or "USDCHF").upper()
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
            m15_ctx, COMPONENTS, self.max_spread, enable_trail=True
        )
        return _map_bar_signals_to_ticks(
            ticks, m15_ctx["cm"], bar_sigs, bar_sl, bar_tp, self.pip_size, self.max_spread
        )


Strategy = CompositeMicrostructure10YrStrategy
