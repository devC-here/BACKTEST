#!/usr/bin/env python3
"""Standalone Single-Position Multi-Regime Composite Strategy: GBPJPY_COMP_2X_TA_14M120_TA_23M120 (GBPJPY)"""
from __future__ import annotations
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from tick_engine.core.causal_bars import align_htf_to_ltf, build_causal_time_bars, get_session_hours, resample_causal_bars
from tick_engine.core.config import PIP_SIZES
from ta_edge_sop.intraday_families_10yr import compute_composite_m15_signals
from ta_edge_sop.ta_core import adx, atr, compute_causal_week_end, ema, er

COMPONENTS: List[Dict[str, Any]] = [{'family': 'TA_14', 'tf': 120, 'params': {'trip': [8, 21, 55], 'osc': 'rsi3', 'er_min': 0.15, 'sess': 'all_clean', 'atr_max': 1.7, 'exit_mode': 'ratchet_stale', 'sl_m': 1.2, 'tp_m': 2.6, 'max_hold': 18, 'entry_ref': 'tight_spread_er_trend', 'risk_usd': 90.0, 'roll_flat': 0}}, {'family': 'TA_23', 'tf': 120, 'params': {'win': [10, 13], 'dth': 1.6, 'rth': 30.0, 'exit_mode': 'be_ratchet', 'sl_m': 1.1, 'tp_m': 2.4, 'max_hold': 16, 'atr_max': 1.65, 'entry_ref': 'd1_mr_guard', 'risk_usd': 75.0, 'roll_flat': 0, 'loss_cd': 0, 'adv_cut': 0.0, 'prog_lock': 0}}]


class CompositeIntraday10YrStrategy:
    name = "GBPJPY_COMP_2X_TA_14M120_TA_23M120"
    tf_min = 15
    max_spread = 3.5

    def __init__(self, symbol: str = "GBPJPY", asset: Optional[str] = None, pip_size: Optional[float] = None, **kwargs):
        self.symbol = (asset or symbol or "GBPJPY").upper()
        self.pip_size = float(pip_size if pip_size is not None else PIP_SIZES.get(self.symbol, 0.0001))

    def generate_signals(self, ticks: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        n_ticks = len(ticks)
        sigs = np.zeros(n_ticks, dtype=np.int8)
        sl_arr = np.zeros(n_ticks, dtype=np.float64)
        tp_arr = np.zeros(n_ticks, dtype=np.float64)
        if n_ticks == 0:
            return sigs, sl_arr, tp_arr

        ps = self.pip_size
        bars = build_causal_time_bars(ticks, timeframe_min=15, pip_size=ps)
        if bars.empty or len(bars) < 25:
            return sigs, sl_arr, tp_arr

        n_bars = len(bars)
        o = bars["open"].to_numpy(np.float64)
        h = bars["high"].to_numpy(np.float64)
        l = bars["low"].to_numpy(np.float64)
        c = bars["close"].to_numpy(np.float64)
        sp = np.maximum(bars["spread_pips"].to_numpy(np.float64), 0.1)
        o_hr = get_session_hours(bars, 15).astype(np.int8)
        c_hr = bars.index.hour.to_numpy(np.int8)
        c_dow = bars.index.dayofweek.to_numpy(np.int8)
        bms = bars["close_time_ms"].to_numpy(np.int64)
        fri_close, week_end = compute_causal_week_end(bms, c_dow, c_hr)

        h1 = resample_causal_bars(bars, timeframe_min=60, pip_size=ps)
        if h1.empty:
            return sigs, sl_arr, tp_arr
        h1_h, h1_l, h1_c = h1["high"].to_numpy(np.float64), h1["low"].to_numpy(np.float64), h1["close"].to_numpy(np.float64)
        h1_df = pd.DataFrame({"atr_rel": atr(h1_h, h1_l, h1_c, 14) / np.maximum(atr(h1_h, h1_l, h1_c, 50), 1e-9)}, index=h1.index)
        atr_rel = align_htf_to_ltf(bars, h1_df)["atr_rel"].fillna(1.0).to_numpy(np.float64)

        h4 = resample_causal_bars(bars, timeframe_min=240, pip_size=ps)
        if h4.empty:
            return sigs, sl_arr, tp_arr
        h4_h, h4_l_a, h4_c = h4["high"].to_numpy(np.float64), h4["low"].to_numpy(np.float64), h4["close"].to_numpy(np.float64)
        h4_df = pd.DataFrame(
            {
                "h4_e20": ema(h4_c, 20),
                "h4_e50": ema(h4_c, 50),
                "h4_adx14": adx(h4_h, h4_l_a, h4_c, 14),
                "h4_atr": np.maximum(atr(h4_h, h4_l_a, h4_c, 14) / ps, 3.0),
            },
            index=h4.index,
        )
        h4_al = align_htf_to_ltf(bars, h4_df)
        h4_e20 = h4_al["h4_e20"].to_numpy(np.float64)
        h4_e50 = h4_al["h4_e50"].to_numpy(np.float64)
        h4_adx14 = h4_al["h4_adx14"].to_numpy(np.float64)
        h4_atr = h4_al["h4_atr"].to_numpy(np.float64)
        h4_slope = (h4_e20 - h4_e50) / np.maximum(h4_atr * ps, 1e-9)

        m15_ctx = {
            "symbol": self.symbol, "n": n_bars, "tf": 15, "ps": ps, "bars": bars, "cm": bms,
            "o": o, "h": h, "l": l, "c": c, "sp": sp, "o_hr": o_hr, "c_hr": c_hr,
            "fri_close": fri_close, "week_end": week_end,
            "atr_rel": atr_rel, "er20": er(c, 20), "h4_adx14": h4_adx14,
            "h4_bull": np.isfinite(h4_e50) & (h4_e20 > h4_e50),
            "h4_bear": np.isfinite(h4_e50) & (h4_e20 < h4_e50),
            "h4_not_strong_bear": np.isfinite(h4_slope) & (h4_slope >= -0.7),
            "h4_not_strong_bull": np.isfinite(h4_slope) & (h4_slope <= 0.7),
        }
        bar_sigs, bar_sl, bar_tp = compute_composite_m15_signals(m15_ctx, COMPONENTS, self.max_spread)

        tick_ts = ticks["timestamp"]
        t_bid = ticks["bid"]
        t_ask = ticks["ask"]
        for bi in np.where(bar_sigs != 0)[0]:
            ti = int(np.searchsorted(tick_ts, bms[bi], side="left"))
            if 0 <= ti < n_ticks:
                bs = bar_sigs[bi]
                if bs == 2 or ((t_ask[ti] - t_bid[ti]) / ps <= self.max_spread):
                    sigs[ti] = bs
                    sl_arr[ti] = bar_sl[bi]
                    tp_arr[ti] = bar_tp[bi]
        return sigs, sl_arr, tp_arr


Strategy = CompositeIntraday10YrStrategy
