#!/usr/bin/env python3
"""Standalone Causal Microstructure Composite Strategy: AAPL_MS_HYB_NT_3X_MS_09M60_MS_09M120_TA_03M120 (AAPL)"""
from __future__ import annotations

from ta_edge_sop.four_frontiers.dukascopy_macro_miner import register_macro_miner_specs
register_macro_miner_specs()

from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from tick_engine.core.config import PIP_SIZES, PIP_VALUES_USD
from ta_edge_sop.four_frontiers.plan2_tick_microstructure import (
    _map_bar_signals_to_ticks,
    build_live_micro_context,
    compute_ms_composite_m15_signals,
)

COMPONENTS: List[Dict[str, Any]] = [{'family': 'MS_09', 'tf': 60, 'params': {'sm_p': 4, 'ja_z': 0.35, 'r_th': 44.0, 'exit_mode': 'tp_time', 'sl_m': 1.9, 'tp_m': 4.6, 'max_hold': 48, 'roll_flat': -1, 'atr_max': 1.8, 'sizing_mode': 'atr_norm', 'target_risk_usd': 75.0}}, {'family': 'MS_09', 'tf': 120, 'params': {'sm_p': 4, 'ja_z': -0.15, 'r_th': 44.0, 'exit_mode': 'chandelier_22', 'sl_m': 1.6, 'tp_m': 4.0, 'max_hold': 36, 'roll_flat': -1, 'atr_max': 1.8, 'sizing_mode': 'atr_norm', 'target_risk_usd': 75.0}}, {'family': 'TA_03', 'tf': 120, 'params': {'don_p': 18, 'er_min': 0.15, 'body_ratio': 0.4, 'atr_max': 1.4, 'h4_mode': 'h4_guard', 'sess': 'all_clean', 'exit_mode': 'tp_time', 'sl_m': 1.2, 'tp_m': 2.4, 'max_hold': 14, 'sizing_mode': 'atr_norm', 'target_risk_usd': 75.0}}]


class CompositeMicrostructure10YrStrategy:
    name = "AAPL_MS_HYB_NT_3X_MS_09M60_MS_09M120_TA_03M120"
    tf_min = 15
    max_spread = 15.0
    sizing_mode = "atr_norm"
    target_risk_usd = 75.0
    min_lot = 0.04
    max_lot = 2.0

    def __init__(self, symbol: str = "AAPL", asset: Optional[str] = None, pip_size: Optional[float] = None, **kwargs):
        self.symbol = (asset or symbol or "AAPL").upper()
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
