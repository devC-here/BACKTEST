#!/usr/bin/env python3
"""Index Robust Micro-Hybrid M15 Composite Strategy: SPXUSD_IXRC2_TR_3X_CM_01M240_IX_16M240_MS_09M120_011112 (SPXUSD, both)"""
from __future__ import annotations
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from tick_engine.core.config import PIP_SIZES, PIP_VALUES_USD
from ta_edge_sop.four_frontiers.dukascopy_macro_miner import register_macro_miner_specs
from ta_edge_sop.four_frontiers.plan2_tick_microstructure import _map_bar_signals_to_ticks
from ta_edge_sop.four_frontiers.index_micro_and_robust_miner import (
    build_live_index_micro_context,
    compute_robust_composite_m15_signals,
)

register_macro_miner_specs()

WARMUP_PREV_WEEKS = 4
COMPONENTS: List[Dict[str, Any]] = [{'family': 'CM_01', 'tf': 240, 'params': {'pit_win': [0, 23], 'lb': 8, 'er_min': 0.18, 'atr_max': 1.95, 'ix_sess': 'cash_pm', 'dir_mode': 'long_only', 'loss_cd': 0, 'adv_cut': 0.0, 'exit_mode': 'ind_exit', 'sl_m': 1.5, 'tp_m': 3.2, 'max_hold': 20, 'roll_flat': 0, 'sizing_mode': 'atr_norm', 'target_risk_usd': 75.0}}, {'family': 'IX_16', 'tf': 240, 'params': {'hv_mode': 'flush_rev', 'don_p': 20, 'sess': 'all', 'low_vol_th': 0.85, 'high_vol_th': 1.35, 'dir_mode': 'long_only', 'loss_cd': 4, 'adv_cut': 0.75, 'exit_mode': 'ind_exit', 'sl_m': 1.4, 'tp_m': 3.0, 'max_hold': 18, 'atr_max': 2.6, 'roll_flat': 0, 'sizing_mode': 'atr_norm', 'target_risk_usd': 75.0}}, {'family': 'MS_09', 'tf': 120, 'params': {'sm_p': 4, 'ja_z': 0.35, 'r_th': 44.0, 'ix_sess': 'cash_full', 'dir_mode': 'short_only', 'loss_cd': 0, 'adv_cut': 0.0, 'exit_mode': 'chandelier_15', 'sl_m': 1.6, 'tp_m': 3.8, 'max_hold': 30, 'roll_flat': -1, 'atr_max': 1.95, 'sizing_mode': 'atr_norm', 'target_risk_usd': 75.0}}]
COMP_META: Dict[str, Any] = {'enable_trail': True, 'loss_cd': 0, 'adv_cut': 0.0, 'dir_mode': 'both'}
DIR_MODE = 'both'
LOSS_CD = 0
ADV_CUT = 0.0
INDEX_SESSION_ANCHORS: Dict[str, Dict[str, Any]] = {'SPXUSD': {'open_hr': 13, 'close_hr': 21, 'lunch_hr': None, 'or_hours': (13, 15), 'pm_or_hours': None, 'windows': {'cash_open': ((13, 16),), 'cash_full': ((13, 21),), 'cash_pm': ((16, 21),), 'pre_to_cash': ((11, 21),), 'all': ((0, 24),)}, 'roll_flat_hr': 21}}


class IndexMicroCompositeStrategy:
    name = "SPXUSD_IXRC2_TR_3X_CM_01M240_IX_16M240_MS_09M120_011112"
    tf_min = 15
    max_spread = 8.0
    spread_floor_pips = 1.0
    sizing_mode = "atr_norm"
    target_risk_usd = 75.0
    min_lot = 0.01
    max_lot = 2.0
    warmup_prev_weeks = WARMUP_PREV_WEEKS
    dir_mode = DIR_MODE
    loss_cd = LOSS_CD
    adv_cut = ADV_CUT

    def __init__(self, symbol: str = "SPXUSD", asset: Optional[str] = None, pip_size: Optional[float] = None, **kwargs):
        register_macro_miner_specs()
        self.symbol = (asset or symbol or "SPXUSD").upper()
        self.pip_size = float(pip_size if pip_size is not None else PIP_SIZES[self.symbol])

    def compute_lots(self, sl_pips: float) -> float:
        pv = float(PIP_VALUES_USD[self.symbol])
        return float(np.round(np.clip(self.target_risk_usd / (max(float(sl_pips), 5.0) * pv), self.min_lot, self.max_lot), 2))

    def generate_signals(self, ticks: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        n_ticks = len(ticks)
        if n_ticks == 0:
            return (
                np.zeros(0, dtype=np.int8),
                np.zeros(0, dtype=np.float64),
                np.zeros(0, dtype=np.float64),
            )
        m15_ctx = build_live_index_micro_context(ticks, symbol=self.symbol, tf_min=15, pip_size=self.pip_size)
        if m15_ctx is None or m15_ctx["n"] == 0:
            return (
                np.zeros(n_ticks, dtype=np.int8),
                np.zeros(n_ticks, dtype=np.float64),
                np.zeros(n_ticks, dtype=np.float64),
            )
        bar_sigs, bar_sl, bar_tp = compute_robust_composite_m15_signals(
            m15_ctx, COMPONENTS, self.max_spread, comp_meta=COMP_META
        )
        return _map_bar_signals_to_ticks(
            ticks, m15_ctx["cm"], bar_sigs, bar_sl, bar_tp, self.pip_size, self.max_spread
        )


Strategy = IndexMicroCompositeStrategy
