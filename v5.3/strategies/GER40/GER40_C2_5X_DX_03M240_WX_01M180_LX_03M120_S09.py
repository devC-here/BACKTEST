#!/usr/bin/env python3
"""Standalone Single-Position Multi-Regime Composite V2 Strategy: GER40_C2_5X_DX_03M240_WX_01M180_LX_03M120_S09 (GER40)"""
from __future__ import annotations
from ta_edge_sop.four_frontiers.dukascopy_macro_miner import register_macro_miner_specs
register_macro_miner_specs()
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from tick_engine.core.causal_bars import align_htf_to_ltf, build_causal_time_bars, get_session_hours, resample_causal_bars
from tick_engine.core.config import PIP_SIZES, PIP_VALUES_USD
from ta_edge_sop.intraday_families_10yr import compute_composite_m15_signals_v2
from ta_edge_sop.ta_core import adx, atr, compute_causal_week_end, ema, er

COMPONENTS: List[Dict[str, Any]] = [{'family': 'DX_03', 'tf': 240, 'params': {'br_th': 0.28, 'sess': 'all_clean', 'exit_mode': 'chandelier_22', 'sl_m': 2.0, 'tp_m': 5.4, 'max_hold': 60, 'atr_max': 1.8, 'roll_flat': -1, 'af_step': 0.015, 'af_max': 0.15, 'entry_ref': 'wick_or_body', 'risk_usd': 72.0}}, {'family': 'WX_01', 'tf': 180, 'params': {'band_k': 0.8, 'ibs_th': 0.52, 'sess': 'lon_ny', 'exit_mode': 'be_ratchet', 'sl_m': 1.7, 'tp_m': 3.4, 'max_hold': 34, 'atr_max': 1.8, 'roll_flat': -1, 'entry_ref': 'd1_mr_guard', 'risk_usd': 72.0}}, {'family': 'LX_03', 'tf': 120, 'params': {'mfi_p': 10, 'mfi_th': 55.0, 'pb_k': 0.35, 'sess': 'lon_ny', 'exit_mode': 'be_ratchet', 'sl_m': 1.4, 'tp_m': 2.8, 'max_hold': 22, 'atr_max': 1.8, 'roll_flat': 0, 'entry_ref': 'prime_lon_ny', 'risk_usd': 72.0}}, {'family': 'SW_03', 'tf': 60, 'params': {'z_len': 40, 'z_th': 2.2, 'adx_max': 34.0, 'exit_mode': 'tp_time', 'sl_m': 1.6, 'tp_m': 3.8, 'max_hold': 38, 'atr_max': 1.75, 'roll_flat': -1, 'entry_ref': 'prime_lon_ny', 'risk_usd': 72.0}}, {'family': 'QX_01', 'tf': 120, 'params': {'lb': 24, 'drift_th': 2.2, 'sess': 'lon_ny', 'exit_mode': 'chandelier_15', 'sl_m': 1.5, 'tp_m': 3.4, 'max_hold': 28, 'atr_max': 1.8, 'roll_flat': -1, 'entry_ref': 'no_runaway_adx', 'risk_usd': 72.0}}]
COMP_META: Dict[str, Any] = {'loss_cd': 4, 'adv_cut': 0.0, 'prog_lock': 0, 'fri_cut': 1}


class CompositeV2Intraday10YrStrategy:
    name = "GER40_C2_5X_DX_03M240_WX_01M180_LX_03M120_S09"
    tf_min = 15
    max_spread = 50.0
    sizing_mode = "atr_norm"
    target_risk_usd = 75.0
    min_lot = 0.01
    max_lot = 2.0
    fleet_version = "5.3.0"
    asset_class = "index"
    sl_multiplier = 0.50
    rr_profile = "1_to_4_half_sl"
    default_risk_pct = 0.25
    risk_weight_mult = 1.0

    def __init__(self, symbol: str = "GER40", asset: Optional[str] = None, pip_size: Optional[float] = None, sl_multiplier: Optional[float] = None, max_lot: Optional[float] = None, risk_weight_mult: Optional[float] = None, **kwargs):
        self.symbol = (asset or symbol or "GER40").upper()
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
                "h4_e90": ema(h4_c, 90),
                "h4_adx14": adx(h4_h, h4_l_a, h4_c, 14),
                "h4_atr": np.maximum(atr(h4_h, h4_l_a, h4_c, 14) / ps, 3.0),
            },
            index=h4.index,
        )
        h4_al = align_htf_to_ltf(bars, h4_df)
        h4_e20 = h4_al["h4_e20"].to_numpy(np.float64)
        h4_e50 = h4_al["h4_e50"].to_numpy(np.float64)
        h4_e90 = h4_al["h4_e90"].to_numpy(np.float64)
        h4_adx14 = h4_al["h4_adx14"].to_numpy(np.float64)
        h4_atr = h4_al["h4_atr"].to_numpy(np.float64)
        h4_slope = (h4_e20 - h4_e50) / np.maximum(h4_atr * ps, 1e-9)
        d1_slope = (h4_e20 - h4_e90) / np.maximum(h4_atr * ps, 1e-9)

        m15_ctx = {
            "symbol": self.symbol, "n": n_bars, "tf": 15, "ps": ps, "bars": bars, "cm": bms,
            "o": o, "h": h, "l": l, "c": c, "sp": sp, "o_hr": o_hr, "c_hr": c_hr, "c_dow": c_dow,
            "fri_close": fri_close, "week_end": week_end,
            "atr_rel": atr_rel, "er20": er(c, 20), "h4_adx14": h4_adx14,
            "h4_bull": np.isfinite(h4_e50) & (h4_e20 > h4_e50),
            "h4_bear": np.isfinite(h4_e50) & (h4_e20 < h4_e50),
            "h4_not_strong_bear": np.isfinite(h4_slope) & (h4_slope >= -0.7),
            "h4_not_strong_bull": np.isfinite(h4_slope) & (h4_slope <= 0.7),
            "d1_bull": np.isfinite(h4_e90) & (h4_e20 > h4_e90),
            "d1_bear": np.isfinite(h4_e90) & (h4_e20 < h4_e90),
            "d1_not_runaway_bear": np.isfinite(d1_slope) & (d1_slope >= -1.1),
            "d1_not_runaway_bull": np.isfinite(d1_slope) & (d1_slope <= 1.1),
        }
        bar_sigs, bar_sl, bar_tp = compute_composite_m15_signals_v2(m15_ctx, COMPONENTS, self.max_spread, comp_meta=COMP_META)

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
        if self.sl_multiplier != 1.0:
            if np.ndim(sl_arr) == 0:
                _sv = float(sl_arr)
                if _sv > 0.0:
                    sl_arr = _sv * self.sl_multiplier
            else:
                sl_arr = np.where(sl_arr > 0.0, sl_arr * self.sl_multiplier, sl_arr)
        return sigs, sl_arr, tp_arr


Strategy = CompositeV2Intraday10YrStrategy
