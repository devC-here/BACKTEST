#!/usr/bin/env python3
"""Standalone Causal Microstructure Composite Strategy: GBPUSD_MC3_MS04M60_MS04M120_MS01M120_2_5_12 (GBPUSD)"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from tick_engine.core.config import PIP_SIZES, PIP_VALUES_USD
from ta_edge_sop.four_frontiers.plan2_tick_microstructure import (
    _map_bar_signals_to_ticks,
    build_live_micro_context,
    compute_ms_composite_m15_signals,
)

COMPONENTS: List[Dict[str, Any]] = [{'family': 'MS_04', 'tf': 60, 'params': {'mode': 'prev_jump_reclaim', 'j_th': 0.15, 'sk_th': 0.1, 'exit_mode': 'tp_time', 'sl_m': 1.5, 'tp_m': 3.0, 'max_hold': 22, 'roll_flat': 0, 'atr_max': 1.8, 'sizing_mode': 'atr_norm', 'target_risk_usd': 78.0}}, {'family': 'MS_04', 'tf': 120, 'params': {'mode': 'prev_jump_reclaim', 'j_th': 0.15, 'sk_th': 0.1, 'exit_mode': 'ind_exit', 'sl_m': 1.6, 'tp_m': 3.4, 'max_hold': 28, 'roll_flat': -1, 'atr_max': 1.8, 'sizing_mode': 'atr_norm', 'target_risk_usd': 78.0}}, {'family': 'MS_01', 'tf': 120, 'params': {'mode': 'abs_rev', 'z_th': 1.5, 'sess': 'all_clean', 'exit_mode': 'tp_time', 'sl_m': 1.8, 'tp_m': 3.8, 'max_hold': 34, 'roll_flat': -1, 'atr_max': 1.8, 'sizing_mode': 'atr_norm', 'target_risk_usd': 78.0}}]


class CompositeMicrostructure10YrStrategy:
    name = "GBPUSD_MC3_MS04M60_MS04M120_MS01M120_2_5_12"
    tf_min = 15
    max_spread = 2.4
    sizing_mode = "atr_norm"
    target_risk_usd = 78.0
    min_lot = 0.04
    max_lot = 0.5
    fleet_version = "5.3.0"
    asset_class = "forex"
    sl_multiplier = 1.00
    rr_profile = "1_to_2_baseline"
    default_risk_pct = 0.25
    risk_weight_mult = 1.0

    def __init__(self, symbol: str = "GBPUSD", asset: Optional[str] = None, pip_size: Optional[float] = None, sl_multiplier: Optional[float] = None, max_lot: Optional[float] = None, risk_weight_mult: Optional[float] = None, **kwargs):
        self.symbol = (asset or symbol or "GBPUSD").upper()
        self.pip_size = float(pip_size if pip_size is not None else PIP_SIZES.get(self.symbol, 0.0001))
        eff_sl_mult = type(self).sl_multiplier if sl_multiplier is None else float(sl_multiplier)
        if not (0.10 <= eff_sl_mult <= 2.00):
            raise ValueError(f"sl_multiplier must be within [0.10, 2.00], got {eff_sl_mult}")
        self.sl_multiplier = float(eff_sl_mult)
        eff_rw_mult = type(self).risk_weight_mult if risk_weight_mult is None else float(risk_weight_mult)
        if not (np.isfinite(eff_rw_mult) and eff_rw_mult > 0.0):
            raise ValueError(f"risk_weight_mult must be finite and > 0.0, got {eff_rw_mult}")
        self.risk_weight_mult = float(eff_rw_mult)
        if max_lot is not None:
            eff_max_lot = float(max_lot)
            eff_min_lot = float(getattr(self, "min_lot", 0.01))
            if not (np.isfinite(eff_max_lot) and eff_max_lot >= eff_min_lot):
                raise ValueError(f"max_lot ({eff_max_lot}) must be finite and >= min_lot ({eff_min_lot})")
            self.max_lot = eff_max_lot

    def compute_lots(self, sl_pips: float, risk_mult: float = 1.0) -> float:
        pv = float(PIP_VALUES_USD.get(self.symbol, 10.0))
        eff_risk = self.target_risk_usd * float(risk_mult) * float(self.risk_weight_mult)
        return float(np.round(np.clip(eff_risk / (max(float(sl_pips), 5.0) * pv), self.min_lot, self.max_lot), 2))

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
        sigs, sl_arr, tp_arr = _map_bar_signals_to_ticks(
            ticks, m15_ctx["cm"], bar_sigs, bar_sl, bar_tp, self.pip_size, self.max_spread
        )
        if self.sl_multiplier != 1.0:
            if np.ndim(sl_arr) == 0:
                _sv = float(sl_arr)
                if _sv > 0.0:
                    sl_arr = _sv * self.sl_multiplier
            else:
                sl_arr = np.where(sl_arr > 0.0, sl_arr * self.sl_multiplier, sl_arr)
        return sigs, sl_arr, tp_arr


Strategy = CompositeMicrostructure10YrStrategy
