#!/usr/bin/env python3
"""
Plan 1: Multi-Pair Relative Value, Currency-Strength Baskets & Lead-Lag Miner
(`ta_edge_sop/four_frontiers/plan1_multipair_rv.py`)
===============================================================================
Strictly-causal multi-currency discovery, composite search, Gate-0 truncation
auditor, standalone strategy renderer, and dual-era raw-tick Holdout certifier
across all 14 active FX pairs (`USDJPY` & `USATECHIDXUSD` permanently excluded).

Architecture:
  1. Segment-isolated cross-sectional M15 loader (`Seg 0: <=80`, `Seg 1: 181..261`,
     `Seg 2: 1001..1100`, `Seg 3: >=1201`) with zero Holdout leakage (`81..180`, `1101..1200`).
  2. Strict causal peer alignment via `resample_causal_bars(..., closed='right', label='right')`
     and `pd.merge_asof(..., direction='backward') + .ffill()` (zero `.bfill()`).
  3. Five multi-pair feature groups:
       (a) 8-currency strength factors (`F_USD..F_CHF`) across `L in (4,12,24)`,
           z-scored over `W in (48,96)` (`ddof=0`), plus Currency Breadth.
       (b) Synthetic triangular/cross-implied log-price residual + `kalman_1d`
           innovation z-score & rolling z-score for all 14 symbols (crosses + majors).
       (c) Bloc rolling-OLS cointegration residual with 1-bar lagged `beta[t-1]`
           (`shift_past`) & `rolling_ou_halflife`.
       (d) Liquid-major impulse vs cross-lag differential (`lead_z` vs `target_z`).
       (e) Global FX Risk-On/Risk-Off index `risk_idx` & dispersion `fx_disp`.
  4. Six families `RV_01..RV_06` (~60 configs/family/TF) evaluated at `target_risk_usd=78.0`,
     plus `2X`/`3X` single-position M15 composite search over `<20%`-overlap survivors
     (up to 10 standalone + 8 composite = 18 Holdout finalists/symbol).
  5. Standalone `.py` strategy renderer exposing `generate_signals_multipair(self, ticks,
     peer_m15_panel, target_symbol)` + Multi-Pair Gate-0 Truncation Audit (0 violations).
  6. Raw-tick Holdout verifier (`era_2015_2019` W81..180 & `era_2021_2026` W101..200 in
     20-week chunks + 4 warmup weeks) via `run_matching_loop(..., enforce_subsequent_tick=True)`
     at 1.0x (`0.20p` slip) and 1.30x (`0.35p` slip), graded with `grade_dual_era_viability(..., stage='HOLDOUT')`.
"""
from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

try:
    from numba import njit
except ImportError:
    def njit(*args, **kwargs):
        if len(args) == 1 and callable(args[0]) and not kwargs:
            return args[0]
        return lambda fn: fn

from ta_edge_sop.intraday_families_10yr import (  # noqa: E402
    _exit_flags_from_mode,
    _merge_composite_m15_kernel,
    _merge_composite_m15_kernel_trail,
)
from ta_edge_sop.lib import (  # noqa: E402
    DEFAULT_SPREAD_LIMITS,
    adx,
    apply_exit_profile,
    atr,
    cartesian_grid,
    donchian_prev,
    efficiency_ratio,
    ema,
    ensure_base_ind,
    finalize_signals,
    kalman_1d,
    rolling_ou_halflife,
    rolling_std,
    session_mask,
    shift_past,
    zscore,
)
from ta_edge_sop.ta_core import (  # noqa: E402
    CERTIFIED_TIERS,
    _build_segment_context,
    _resolve_disc_m15_dir,
    build_dynamic_exit_signals_v3,
    compute_account_metrics,
    compute_causal_week_end,
    evaluate_ta_candidate,
    grade_dual_era_viability,
    load_existing_fleet_seeds,
    max_same_symbol_seed_overlap_pct,
    max_sl_pips_for_symbol,
    resolve_symbol_vault_dir,
    sma,
)
from tick_engine.core.causal_bars import (  # noqa: E402
    align_htf_to_ltf,
    build_causal_time_bars,
    get_session_hours,
    resample_causal_bars,
)
from tick_engine.core.config import PIP_SIZES, PIP_VALUES_USD, get_friction_pips  # noqa: E402
from tick_engine.core.dataloader import load_ticks  # noqa: E402
from tick_engine.core.engine import TICK_DTYPE, run_matching_loop  # noqa: E402
from tick_engine.core.multipair import ACTIVE_14_SYMBOLS  # noqa: E402

EXCLUDED_SYMBOLS = frozenset({"USDJPY", "USATECHIDXUSD", "NSXUSD"})
CURRENCIES: Tuple[str, ...] = ("USD", "EUR", "GBP", "AUD", "JPY", "CAD", "NZD", "CHF")
DEFAULT_TFS: Tuple[int, ...] = (60, 120, 240)
WAVE2_TFS: Tuple[int, ...] = (60, 120, 180, 240)
FACTOR_LOOKBACKS: Tuple[int, ...] = (4, 12, 24)
Z_WINDOWS: Tuple[int, ...] = (48, 96)
KALMAN_Q_SCALES: Tuple[float, ...] = (0.005, 0.020, 0.050)
KALMAN_2D_Q_SCALES: Tuple[float, ...] = (0.005, 0.025, 0.080)
WARMUP_PREV_WEEKS = 4
HOLDOUT_CHUNK_WEEKS = 20

RV_FAMILY_NAMES: Dict[str, str] = {
    "RV_01": "CURRENCY_STRENGTH_BREADTH_IMPULSE",
    "RV_02": "SYNTHETIC_ANCHOR_KALMAN_SNAPBACK",
    "RV_03": "BLOC_COINTEGRATION_OU_REVERSION",
    "RV_04": "MAJOR_IMPULSE_CROSS_LAG_CATCHUP",
    "RV_05": "FX_DISPERSION_RISK_REGIME_SWITCH",
    "RV_06": "CARRY_DRIFT_RANK_PULLBACK",
    "RV_07": "PCA_EIGENFACTOR_IDIOSYNCRATIC_OU",
    "RV_08": "MAJOR_VOL_SPILLOVER_CROSS_IGNITION",
    "RV_09": "TRIANGULAR_FIX_WINDOW_DISLOCATION",
    "RV_10": "DUAL_TF_CURRENCY_BREADTH_SWING",
    "RV_11": "KALMAN_DYNAMIC_BETA_PAIR_SPREAD",
    "RV_12": "DISPERSION_CONTRACTION_EXTREME_FADE",
}
WAVE1_FAMILIES: Tuple[str, ...] = ("RV_01", "RV_02", "RV_03", "RV_04", "RV_05", "RV_06")
WAVE2_FAMILIES: Tuple[str, ...] = ("RV_07", "RV_08", "RV_09", "RV_10", "RV_11", "RV_12")
RV_FAMILIES: Tuple[str, ...] = WAVE1_FAMILIES + WAVE2_FAMILIES

# Currency exposure table derived strictly from ACTIVE_14_SYMBOLS (USDJPY excluded)
CURRENCY_EXPOSURES: Dict[str, Tuple[Tuple[str, float], ...]] = {
    "USD": (("EURUSD", -1.0), ("GBPUSD", -1.0), ("AUDUSD", -1.0), ("USDCAD", 1.0), ("USDCHF", 1.0)),
    "EUR": (("EURUSD", 1.0), ("EURGBP", 1.0), ("EURJPY", 1.0), ("EURNZD", 1.0)),
    "GBP": (("GBPUSD", 1.0), ("EURGBP", -1.0), ("GBPJPY", 1.0), ("GBPCHF", 1.0)),
    "AUD": (("AUDUSD", 1.0), ("AUDCAD", 1.0), ("AUDNZD", 1.0), ("AUDJPY", 1.0)),
    "JPY": (("AUDJPY", -1.0), ("EURJPY", -1.0), ("GBPJPY", -1.0)),
    "CAD": (("USDCAD", -1.0), ("AUDCAD", -1.0), ("NZDCAD", -1.0)),
    "NZD": (("AUDNZD", -1.0), ("EURNZD", -1.0), ("NZDCAD", 1.0)),
    "CHF": (("USDCHF", -1.0), ("GBPCHF", -1.0)),
}

# Exact no-arbitrage triangular/cross-implied log-price paths for all 14 symbols
# (each path excludes the target symbol itself and never references USDJPY)
TRIANGULAR_PATHS: Dict[str, Tuple[Tuple[Tuple[str, float], ...], ...]] = {
    "AUDCAD": (
        (("AUDUSD", 1.0), ("USDCAD", 1.0)),
        (("AUDNZD", 1.0), ("NZDCAD", 1.0)),
    ),
    "AUDJPY": (
        (("EURJPY", 1.0), ("EURUSD", -1.0), ("AUDUSD", 1.0)),
        (("GBPJPY", 1.0), ("GBPUSD", -1.0), ("AUDUSD", 1.0)),
        (("EURJPY", 1.0), ("EURNZD", -1.0), ("AUDNZD", 1.0)),
    ),
    "AUDNZD": (
        (("AUDCAD", 1.0), ("NZDCAD", -1.0)),
        (("AUDUSD", 1.0), ("EURUSD", -1.0), ("EURNZD", 1.0)),
    ),
    "AUDUSD": (
        (("AUDNZD", 1.0), ("EURNZD", -1.0), ("EURUSD", 1.0)),
        (("AUDCAD", 1.0), ("USDCAD", -1.0)),
        (("AUDJPY", 1.0), ("EURJPY", -1.0), ("EURUSD", 1.0)),
        (("AUDJPY", 1.0), ("GBPJPY", -1.0), ("GBPUSD", 1.0)),
    ),
    "EURGBP": (
        (("EURUSD", 1.0), ("GBPUSD", -1.0)),
        (("EURJPY", 1.0), ("GBPJPY", -1.0)),
    ),
    "EURJPY": (
        (("EURGBP", 1.0), ("GBPJPY", 1.0)),
        (("EURUSD", 1.0), ("AUDUSD", -1.0), ("AUDJPY", 1.0)),
        (("EURNZD", 1.0), ("AUDNZD", -1.0), ("AUDJPY", 1.0)),
    ),
    "EURNZD": (
        (("EURUSD", 1.0), ("AUDUSD", -1.0), ("AUDNZD", 1.0)),
        (("EURJPY", 1.0), ("AUDJPY", -1.0), ("AUDNZD", 1.0)),
    ),
    "EURUSD": (
        (("EURGBP", 1.0), ("GBPUSD", 1.0)),
        (("EURNZD", 1.0), ("AUDNZD", -1.0), ("AUDUSD", 1.0)),
        (("EURJPY", 1.0), ("AUDJPY", -1.0), ("AUDUSD", 1.0)),
        (("EURJPY", 1.0), ("GBPJPY", -1.0), ("GBPUSD", 1.0)),
    ),
    "GBPCHF": (
        (("GBPUSD", 1.0), ("USDCHF", 1.0)),
        (("EURUSD", 1.0), ("EURGBP", -1.0), ("USDCHF", 1.0)),
    ),
    "GBPJPY": (
        (("EURJPY", 1.0), ("EURGBP", -1.0)),
        (("GBPUSD", 1.0), ("AUDUSD", -1.0), ("AUDJPY", 1.0)),
    ),
    "GBPUSD": (
        (("EURUSD", 1.0), ("EURGBP", -1.0)),
        (("GBPCHF", 1.0), ("USDCHF", -1.0)),
        (("GBPJPY", 1.0), ("EURJPY", -1.0), ("EURUSD", 1.0)),
        (("GBPJPY", 1.0), ("AUDJPY", -1.0), ("AUDUSD", 1.0)),
    ),
    "NZDCAD": (
        (("AUDCAD", 1.0), ("AUDNZD", -1.0)),
        (("EURUSD", 1.0), ("EURNZD", -1.0), ("USDCAD", 1.0)),
    ),
    "USDCAD": (
        (("AUDCAD", 1.0), ("AUDUSD", -1.0)),
        (("NZDCAD", 1.0), ("EURNZD", 1.0), ("EURUSD", -1.0)),
        (("NZDCAD", 1.0), ("AUDNZD", 1.0), ("AUDUSD", -1.0)),
    ),
    "USDCHF": (
        (("GBPCHF", 1.0), ("GBPUSD", -1.0)),
        (("GBPCHF", 1.0), ("EURGBP", 1.0), ("EURUSD", -1.0)),
        (("GBPCHF", 1.0), ("GBPJPY", -1.0), ("EURJPY", 1.0), ("EURUSD", -1.0)),
    ),
}

# Two peer bloc anchors per target symbol for causal Rolling-OLS cointegration
BLOC_ANCHORS: Dict[str, Tuple[str, str]] = {
    "AUDCAD": ("NZDCAD", "AUDUSD"),
    "AUDJPY": ("EURJPY", "AUDUSD"),
    "AUDNZD": ("AUDCAD", "NZDCAD"),
    "AUDUSD": ("AUDCAD", "EURUSD"),
    "EURGBP": ("EURUSD", "GBPUSD"),
    "EURJPY": ("GBPJPY", "EURUSD"),
    "EURNZD": ("AUDNZD", "EURUSD"),
    "EURUSD": ("GBPUSD", "USDCHF"),
    "GBPCHF": ("GBPUSD", "USDCHF"),
    "GBPJPY": ("EURJPY", "GBPUSD"),
    "GBPUSD": ("EURUSD", "GBPCHF"),
    "NZDCAD": ("AUDCAD", "USDCAD"),
    "USDCAD": ("AUDCAD", "AUDUSD"),
    "USDCHF": ("EURUSD", "GBPCHF"),
}

# Liquid-major impulse basket per target symbol (excludes target itself)
LEAD_MAJOR_LEGS: Dict[str, Tuple[Tuple[str, float], ...]] = {
    "AUDCAD": (("AUDUSD", 1.0), ("USDCAD", 1.0)),
    "AUDJPY": (("AUDUSD", 1.0), ("EURJPY", 1.0), ("EURUSD", -1.0)),
    "AUDNZD": (("AUDUSD", 1.0), ("EURUSD", -1.0), ("EURNZD", 1.0)),
    "AUDUSD": (("EURUSD", 0.5), ("GBPUSD", 0.5), ("USDCAD", -0.5), ("USDCHF", -0.5)),
    "EURGBP": (("EURUSD", 1.0), ("GBPUSD", -1.0)),
    "EURJPY": (("EURUSD", 1.0), ("GBPJPY", 1.0), ("GBPUSD", -1.0)),
    "EURNZD": (("EURUSD", 1.0), ("AUDUSD", -1.0), ("AUDNZD", 1.0)),
    "EURUSD": (("GBPUSD", 0.5), ("AUDUSD", 0.5), ("USDCAD", -0.5), ("USDCHF", -0.5)),
    "GBPCHF": (("GBPUSD", 1.0), ("USDCHF", 1.0)),
    "GBPJPY": (("GBPUSD", 1.0), ("EURJPY", 1.0), ("EURUSD", -1.0)),
    "GBPUSD": (("EURUSD", 0.5), ("AUDUSD", 0.5), ("USDCAD", -0.5), ("USDCHF", -0.5)),
    "NZDCAD": (("AUDCAD", 0.5), ("USDCAD", 0.5), ("AUDNZD", -0.5)),
    "USDCAD": (("EURUSD", -0.5), ("GBPUSD", -0.5), ("AUDUSD", -0.5), ("USDCHF", 0.5)),
    "USDCHF": (("EURUSD", -0.5), ("GBPUSD", -0.5), ("AUDUSD", -0.5), ("USDCAD", 0.5)),
}

_CCY_RISK_TIER: Dict[str, int] = {
    "AUD": 1, "NZD": 1, "CAD": 1,
    "EUR": 0, "GBP": 0,
    "JPY": -1, "CHF": -1, "USD": -1,
}


def _pair_risk_beta(symbol: str) -> int:
    s = symbol.upper()
    diff = _CCY_RISK_TIER.get(s[:3], 0) - _CCY_RISK_TIER.get(s[3:], 0)
    return 1 if diff > 0 else (-1 if diff < 0 else 0)


def _detect_accelerator() -> Tuple[str, str]:
    n_cpus = os.cpu_count() or 4
    try:
        import torch  # noqa: WPS433
        if torch.cuda.is_available():
            return "CUDA", f"{torch.cuda.get_device_name(0)} ({n_cpus} host vCPUs)"
    except Exception:
        pass
    return "CPU", f"CPU ({n_cpus} vCPUs)"


def _normalize_dt_index(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if not isinstance(out.index, pd.DatetimeIndex):
        if "close_time_ms" in out.columns:
            out.index = pd.to_datetime(out["close_time_ms"], unit="ms")
        else:
            out.index = pd.to_datetime(out.index, unit="ms")
    idx = out.index
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    out.index = idx.as_unit("ms")
    out = out.sort_index()
    if out.index.has_duplicates:
        out = out[~out.index.duplicated(keep="last")]
    return out


# ==============================================================================
# 1. Segment-Isolated Cross-Sectional Discovery Loader & Causal Alignment
# ==============================================================================
def load_multipair_discovery_segments(
    disc_m15_dir: Optional[Path] = None,
) -> Dict[int, Dict[str, pd.DataFrame]]:
    """
    Loads all 14 active FX pairs (`USDJPY` excluded) from `<SYM>_disc_m15.parquet`,
    strictly asserts zero Holdout weeks (`81..180`, `1101..1200`), and splits each
    symbol into 4 isolated Discovery segments (`0..3`) BEFORE any resampling/indicator.
    """
    base_dir = Path(disc_m15_dir) if disc_m15_dir is not None else _resolve_disc_m15_dir()
    seg_panels: Dict[int, Dict[str, pd.DataFrame]] = {0: {}, 1: {}, 2: {}, 3: {}}

    for sym in ACTIVE_14_SYMBOLS:
        s = sym.upper()
        if s in EXCLUDED_SYMBOLS:
            raise AssertionError(f"Excluded symbol encountered in ACTIVE_14_SYMBOLS: {s}")
        pq = base_dir / f"{s}_disc_m15.parquet"
        if not pq.exists():
            raise FileNotFoundError(f"Missing Discovery M15 parquet for {s}: {pq}")
        df = _normalize_dt_index(pd.read_parquet(pq))
        if "week_num" not in df.columns:
            raise ValueError(f"Missing 'week_num' column in {pq}")
        wk = df["week_num"]
        if wk.between(81, 180).any():
            raise AssertionError(f"Holdout leakage detected in {pq}: 2015-19 weeks 81..180 present!")
        if wk.between(1101, 1200).any():
            raise AssertionError(f"Holdout leakage detected in {pq}: 2021-26 weeks 101..200 present!")
        if int(wk.max()) <= 300 and wk.between(101, 200).any():
            raise AssertionError(f"Holdout leakage detected in {pq}: weeks 101..200 present!")

        seg_panels[0][s] = df[wk <= 80].copy()
        seg_panels[1][s] = df[(wk >= 181) & (wk <= 261)].copy()
        seg_panels[2][s] = df[(wk >= 1001) & (wk <= 1100)].copy()
        seg_panels[3][s] = df[wk >= 1201].copy()

    return seg_panels


def _resample_peer_series_to_tf(
    peer_src: pd.DataFrame | pd.Series,
    sym: str,
    tf_min: int,
) -> pd.Series:
    """Resamples a peer M15 frame or close Series causally via `resample_causal_bars`."""
    ps = float(PIP_SIZES.get(sym, 0.0001))
    if isinstance(peer_src, pd.Series):
        ser = peer_src.dropna()
        if ser.empty:
            return pd.Series(dtype=np.float64)
        idx = pd.to_datetime(ser.index)
        if idx.tz is not None:
            idx = idx.tz_localize(None)
        ser_df = pd.DataFrame(
            {
                "open": ser.to_numpy(np.float64),
                "high": ser.to_numpy(np.float64),
                "low": ser.to_numpy(np.float64),
                "close": ser.to_numpy(np.float64),
            },
            index=idx.as_unit("ms"),
        )
    else:
        ser_df = _normalize_dt_index(peer_src)
    if ser_df.empty:
        return pd.Series(dtype=np.float64)
    if tf_min == 15:
        out = ser_df["close"].astype(np.float64)
    else:
        res = resample_causal_bars(ser_df, timeframe_min=tf_min, pip_size=ps)
        if res.empty:
            return pd.Series(dtype=np.float64)
        out = res["close"].astype(np.float64)
    out = out.sort_index()
    if out.index.has_duplicates:
        out = out[~out.index.duplicated(keep="last")]
    return out


def align_peer_closes_to_bars(
    bars: pd.DataFrame,
    peer_m15_source: Any,
    tf_min: int,
    target_symbol: str,
    peer_tf_cache: Optional[Dict[str, pd.Series]] = None,
) -> Tuple[pd.DataFrame, int]:
    """
    Strictly causally resamples all 14 peer M15 closes (`closed='right', label='right'`)
    and aligns backward onto target `bars.index` via `pd.merge_asof(..., direction='backward')`
    + `.ffill()` (ZERO `.bfill()`). Prepends strictly earlier peer bars `< bars.index[0]`
    if available in `peer_m15_source` so Holdout chunks/windows warm up without lookahead.
    """
    t_sym = target_symbol.upper()
    bars_idx = pd.to_datetime(bars.index)
    if bars_idx.tz is not None:
        bars_idx = bars_idx.tz_localize(None)
    bars_idx = bars_idx.as_unit("ms")

    peer_tf: Dict[str, pd.Series] = {}
    if isinstance(peer_m15_source, pd.DataFrame):
        panel = _normalize_dt_index(peer_m15_source)
        for s in ACTIVE_14_SYMBOLS:
            if s in panel.columns:
                if peer_tf_cache is not None and s in peer_tf_cache:
                    peer_tf[s] = peer_tf_cache[s]
                else:
                    ps_ser = _resample_peer_series_to_tf(panel[s], s, tf_min)
                    if not ps_ser.empty:
                        peer_tf[s] = ps_ser
                        if peer_tf_cache is not None:
                            peer_tf_cache[s] = ps_ser
    elif isinstance(peer_m15_source, dict):
        for s in ACTIVE_14_SYMBOLS:
            if s in peer_m15_source:
                if peer_tf_cache is not None and s in peer_tf_cache:
                    peer_tf[s] = peer_tf_cache[s]
                else:
                    ps_ser = _resample_peer_series_to_tf(peer_m15_source[s], s, tf_min)
                    if not ps_ser.empty:
                        peer_tf[s] = ps_ser
                        if peer_tf_cache is not None:
                            peer_tf_cache[s] = ps_ser

    first_bar_ts = bars_idx[0]
    pre_idx = pd.DatetimeIndex([], dtype="datetime64[ms]")
    if t_sym in peer_tf and not peer_tf[t_sym].empty:
        p_t = peer_tf[t_sym].index
        pre_idx = p_t[p_t < first_bar_ts]
    elif peer_tf:
        cand_idx = pd.DatetimeIndex(sorted({ts for ser in peer_tf.values() for ts in ser.index[ser.index < first_bar_ts]}))
        if len(cand_idx) > 0:
            pre_idx = cand_idx.as_unit("ms")

    n_pre = int(len(pre_idx))
    ext_idx = pre_idx.append(bars_idx) if n_pre > 0 else bars_idx
    ext_base = pd.DataFrame(index=ext_idx)
    ext_base.index.name = "ts"

    aligned_cols: Dict[str, np.ndarray] = {}
    t_close_bars = bars["close"].to_numpy(dtype=np.float64)
    if n_pre > 0 and t_sym in peer_tf and not peer_tf[t_sym].empty:
        pre_df = peer_tf[t_sym].loc[peer_tf[t_sym].index < first_bar_ts].rename(t_sym).to_frame()
        pre_al = pd.merge_asof(
            pd.DataFrame(index=pre_idx),
            pre_df,
            left_index=True,
            right_index=True,
            direction="backward",
        )[t_sym].ffill().to_numpy(dtype=np.float64)
        aligned_cols[t_sym] = np.concatenate([pre_al, t_close_bars])
    elif n_pre > 0:
        aligned_cols[t_sym] = np.concatenate([np.full(n_pre, np.nan, dtype=np.float64), t_close_bars])
    else:
        aligned_cols[t_sym] = t_close_bars

    for s in ACTIVE_14_SYMBOLS:
        if s == t_sym:
            continue
        ser = peer_tf.get(s)
        if ser is None or ser.empty:
            aligned_cols[s] = np.full(len(ext_idx), np.nan, dtype=np.float64)
            continue
        right_df = ser.rename(s).to_frame()
        merged = pd.merge_asof(
            ext_base,
            right_df,
            left_index=True,
            right_index=True,
            direction="backward",
        )
        aligned_cols[s] = merged[s].ffill().to_numpy(dtype=np.float64)

    return pd.DataFrame(aligned_cols, index=ext_idx), n_pre


# ==============================================================================
# 2. Strictly Causal Multi-Pair Feature Engineering (Groups a..e)
# ==============================================================================
def _rolling_mean_std_causal(arr: np.ndarray, w: int) -> Tuple[np.ndarray, np.ndarray]:
    s = pd.Series(arr, dtype=np.float64)
    mp_req = max(16, w // 3)
    mu = s.rolling(w, min_periods=mp_req).mean().to_numpy(np.float64)
    sd = np.maximum(s.rolling(w, min_periods=mp_req).std(ddof=0).to_numpy(np.float64), 1e-9)
    return mu, sd


def _causal_log_ret_z(close_arr: np.ndarray, lookback: int, win: int) -> np.ndarray:
    n = len(close_arr)
    ret = np.full(n, np.nan, dtype=np.float64)
    valid_c = np.isfinite(close_arr) & (close_arr > 0.0)
    lc = np.full(n, np.nan, dtype=np.float64)
    lc[valid_c] = np.log(close_arr[valid_c])
    if n > lookback:
        ret[lookback:] = lc[lookback:] - lc[:-lookback]
    mu, sd = _rolling_mean_std_causal(ret, win)
    return (ret - mu) / sd


def _causal_rolling_bloc_ols(
    y: np.ndarray,
    x1: np.ndarray,
    x2: np.ndarray,
    window: int,
) -> np.ndarray:
    """
    Strictly causal trailing 2-factor OLS residual:
      1. Fits `(alpha[t], b1[t], b2[t])` over `[t - window + 1 .. t]` (ridge 1e-10).
      2. Lags coefficients by 1 bar (`shift_past(..., 1)`) so bar `t` uses `beta[t-1]`.
      3. Computes out-of-sample residual `y[t] - (alpha[t-1] + b1[t-1]*x1[t] + b2[t-1]*x2[t])`.
    """
    n = len(y)
    w = int(window)
    resid = np.full(n, np.nan, dtype=np.float64)
    if n <= w or w < 4:
        return resid

    alpha = np.full(n, np.nan, dtype=np.float64)
    b1 = np.full(n, np.nan, dtype=np.float64)
    b2 = np.full(n, np.nan, dtype=np.float64)

    yw_v = np.lib.stride_tricks.sliding_window_view(y, w)
    x1w_v = np.lib.stride_tricks.sliding_window_view(x1, w)
    x2w_v = np.lib.stride_tricks.sliding_window_view(x2, w)
    m = len(yw_v)
    chunk = 4096

    with np.errstate(invalid="ignore", divide="ignore"):
        for start in range(0, m, chunk):
            end = min(start + chunk, m)
            yw = yw_v[start:end]
            x1w = x1w_v[start:end]
            x2w = x2w_v[start:end]
            ok = np.isfinite(yw).all(axis=1) & np.isfinite(x1w).all(axis=1) & np.isfinite(x2w).all(axis=1)
            if not np.any(ok):
                continue
            yw_s = np.where(ok[:, None], yw, 0.0)
            x1_s = np.where(ok[:, None], x1w, 0.0)
            x2_s = np.where(ok[:, None], x2w, 0.0)

            ym = yw_s.mean(axis=1)
            x1m = x1_s.mean(axis=1)
            x2m = x2_s.mean(axis=1)

            yc = yw_s - ym[:, None]
            x1c = x1_s - x1m[:, None]
            x2c = x2_s - x2m[:, None]

            s11 = np.einsum("ij,ij->i", x1c, x1c) + 1e-10
            s22 = np.einsum("ij,ij->i", x2c, x2c) + 1e-10
            s12 = np.einsum("ij,ij->i", x1c, x2c)
            s1y = np.einsum("ij,ij->i", x1c, yc)
            s2y = np.einsum("ij,ij->i", x2c, yc)

            det = np.maximum(s11 * s22 - s12 * s12, 1e-18)
            b1_c = (s22 * s1y - s12 * s2y) / det
            b2_c = (s11 * s2y - s12 * s1y) / det
            a_c = ym - b1_c * x1m - b2_c * x2m

            sl = slice(w - 1 + start, w - 1 + end)
            alpha[sl] = np.where(ok, a_c, np.nan)
            b1[sl] = np.where(ok, b1_c, np.nan)
            b2[sl] = np.where(ok, b2_c, np.nan)

    a_lag = shift_past(alpha, 1)
    b1_lag = shift_past(b1, 1)
    b2_lag = shift_past(b2, 1)
    valid_r = np.isfinite(y) & np.isfinite(x1) & np.isfinite(x2) & np.isfinite(a_lag) & np.isfinite(b1_lag) & np.isfinite(b2_lag)
    resid[valid_r] = y[valid_r] - (a_lag[valid_r] + b1_lag[valid_r] * x1[valid_r] + b2_lag[valid_r] * x2[valid_r])
    return resid


@njit(cache=True)
def _kalman_pair_2d_kernel(
    y: np.ndarray,
    x: np.ndarray,
    q_scale: float,
) -> np.ndarray:
    """
    Strictly causal 2D state-space Kalman filter tracking `y[t] = alpha[t] + beta[t] * x[t]`.
    Uses ONLY prior state prediction `(alpha_{t-1}, beta_{t-1}, P_{t|t-1})` before observing
    `y[t]` to compute innovation z-score `z_innov[t]`, then updates state.
    """
    n = len(y)
    z_innov = np.full(n, np.nan, dtype=np.float64)
    initialized = False
    alpha = 0.0
    beta = 1.0
    p00 = 1e-4
    p01 = 0.0
    p11 = 0.05
    r_ewm = 1e-7
    r_cnt = 0
    prev_y = 0.0
    prev_x = 0.0
    qs = q_scale if q_scale > 0.0 else 0.005

    for t in range(n):
        yt = y[t]
        xt = x[t]
        if not (np.isfinite(yt) and np.isfinite(xt)):
            continue
        if not initialized:
            alpha = yt - xt
            beta = 1.0
            prev_y = yt
            prev_x = xt
            z_innov[t] = 0.0
            initialized = True
            continue

        dy = yt - prev_y
        dx = xt - prev_x
        d_res = dy - beta * dx
        d_res2 = d_res * d_res
        if r_cnt == 0 or r_ewm <= 1e-18:
            r_cur = d_res2 if d_res2 > 1e-12 else 1e-12
        else:
            r_cur = r_ewm if r_ewm > 1e-12 else 1e-12

        # Prior prediction using t-1 state (strictly causal)
        q0 = qs * r_cur * 0.25
        q1 = qs * r_cur * 2.0
        p00_p = p00 + q0
        p01_p = p01
        p11_p = p11 + q1

        innov = yt - (alpha + beta * xt)
        s_var = p00_p + 2.0 * xt * p01_p + xt * xt * p11_p + r_cur
        if s_var < 1e-15:
            s_var = 1e-15
        z_innov[t] = innov / np.sqrt(s_var)

        # Measurement update
        h0 = p00_p + xt * p01_p
        h1 = p01_p + xt * p11_p
        k0 = h0 / s_var
        k1 = h1 / s_var
        alpha = alpha + k0 * innov
        beta = beta + k1 * innov
        p00 = p00_p - k0 * h0
        p01 = p01_p - k0 * h1
        p11 = p11_p - k1 * h1

        prev_y = yt
        prev_x = xt
        r_cnt += 1
        a_ewm = 1.0 / float(r_cnt) if r_cnt < 20 else 0.05
        r_ewm = (1.0 - a_ewm) * r_ewm + a_ewm * d_res2

    return z_innov


def _causal_rolling_pca_spread(
    log_p_mat: np.ndarray,
    target_idx: int,
    window: int,
    k_components_list: Sequence[int] = (2, 3),
) -> Dict[int, np.ndarray]:
    """
    Strictly causal trailing 14-pair return PCA (`shift_past(1)` eigenvectors & standardization):
      - Estimates `14x14` standardized return correlation over `[t - window + 1 .. t]`.
      - Uses lagged `(mu[t-1], sd[t-1], P_top[t-1])` where `P_top = V_k @ V_k^T` (sign-invariant!)
        to compute idiosyncratic return `eps[t] = z[t][target] - (P_top[t-1] @ z[t])[target]`.
      - Accumulates stationary leaky OU spread `X[t] = (1 - 1/window) * X[t-1] + eps[t]`.
    """
    n_ext, n_assets = log_p_mat.shape
    w = int(window)
    out_spreads = {int(k): np.full(n_ext, np.nan, dtype=np.float64) for k in k_components_list}
    if n_ext <= w + 2 or w < 8:
        return out_spreads

    ret = np.full((n_ext, n_assets), np.nan, dtype=np.float64)
    ret[1:] = log_p_mat[1:] - log_p_mat[:-1]

    mu_arr = np.full((n_ext, n_assets), np.nan, dtype=np.float64)
    sd_arr = np.full((n_ext, n_assets), np.nan, dtype=np.float64)
    p_mats: Dict[int, np.ndarray] = {int(k): np.full((n_ext, n_assets, n_assets), np.nan, dtype=np.float64) for k in k_components_list}

    r_win = np.lib.stride_tricks.sliding_window_view(ret, w, axis=0)  # (n_ext - w + 1, n_assets, w)
    m = len(r_win)
    chunk = 1024

    with np.errstate(invalid="ignore", divide="ignore"):
        for start in range(0, m, chunk):
            end = min(start + chunk, m)
            rw = np.swapaxes(r_win[start:end], 1, 2)  # (b, w, 14)
            ok = np.isfinite(rw).all(axis=(1, 2))
            if not np.any(ok):
                continue
            rw_ok = rw[ok]
            mu_c = rw_ok.mean(axis=1)
            xc = rw_ok - mu_c[:, None, :]
            sd_c = np.maximum(np.sqrt((xc * xc).mean(axis=1)), 1e-8)
            xz = xc / sd_c[:, None, :]
            cov = np.einsum("bwi,bwj->bij", xz, xz) / float(w)
            # Small diagonal ridge for numerical stability
            cov[:, np.arange(n_assets), np.arange(n_assets)] += 1e-6
            _, eigvecs = np.linalg.eigh(cov)

            idx_out = np.where(ok)[0] + (w - 1 + start)
            mu_arr[idx_out] = mu_c
            sd_arr[idx_out] = sd_c
            for k in k_components_list:
                k_i = int(k)
                vk = eigvecs[:, :, -k_i:]
                p_mats[k_i][idx_out] = np.einsum("bik,bjk->bij", vk, vk)

    # Strictly lag (mu, sd, P_top) by 1 bar (`shift_past`) before projecting ret[t]
    rho = 1.0 - 1.0 / float(w)
    for k in k_components_list:
        k_i = int(k)
        spread = np.full(n_ext, np.nan, dtype=np.float64)
        x_val = 0.0
        started = False
        pm = p_mats[k_i]
        for t in range(w + 1, n_ext):
            if not (np.isfinite(ret[t]).all() and np.isfinite(mu_arr[t - 1]).all() and np.isfinite(pm[t - 1, target_idx]).all()):
                continue
            z_t = (ret[t] - mu_arr[t - 1]) / sd_arr[t - 1]
            eps_t = z_t[target_idx] - float(np.dot(pm[t - 1, target_idx], z_t))
            x_val = (rho * x_val + eps_t) if started else eps_t
            started = True
            spread[t] = x_val
        out_spreads[k_i] = spread

    return out_spreads


def compute_multipair_feature_bundle(
    aligned_closes: pd.DataFrame,
    target_symbol: str,
    n_pre: int = 0,
) -> Dict[str, np.ndarray]:
    """
    Computes strictly causal multi-pair features (a..e) on `aligned_closes`
    and slices `[n_pre:]` to match the target bar context length.
    """
    t_sym = target_symbol.upper()
    base_ccy, quote_ccy = t_sym[:3], t_sym[3:]
    n_ext = len(aligned_closes)
    n_out = max(0, n_ext - int(n_pre))
    if n_out == 0:
        return {}

    closes_np: Dict[str, np.ndarray] = {}
    log_p: Dict[str, np.ndarray] = {}
    for s in ACTIVE_14_SYMBOLS:
        if s in aligned_closes.columns:
            arr = aligned_closes[s].to_numpy(dtype=np.float64)
        else:
            arr = np.full(n_ext, np.nan, dtype=np.float64)
        closes_np[s] = arr
        lp = np.full(n_ext, np.nan, dtype=np.float64)
        ok_p = np.isfinite(arr) & (arr > 0.0)
        lp[ok_p] = np.log(arr[ok_p])
        log_p[s] = lp

    feats: Dict[str, np.ndarray] = {}

    def _keep(arr: np.ndarray) -> np.ndarray:
        return np.ascontiguousarray(arr[n_pre:], dtype=np.float64)

    # (a) 8-Currency Strength Factors + Breadth, (d) Lead-Lag, (e) Risk-On/Off + Dispersion
    for lb in FACTOR_LOOKBACKS:
        for win in Z_WINDOWS:
            z_map = {s: _causal_log_ret_z(closes_np[s], lb, win) for s in ACTIVE_14_SYMBOLS}
            f_ccy: Dict[str, np.ndarray] = {}
            b_ccy: Dict[str, np.ndarray] = {}
            for ccy in CURRENCIES:
                terms = CURRENCY_EXPOSURES[ccy]
                acc = np.zeros(n_ext, dtype=np.float64)
                cnt = np.zeros(n_ext, dtype=np.float64)
                pos_c = np.zeros(n_ext, dtype=np.float64)
                neg_c = np.zeros(n_ext, dtype=np.float64)
                for s_p, sgn in terms:
                    v = z_map[s_p] * sgn
                    fin = np.isfinite(v)
                    acc[fin] += v[fin]
                    cnt[fin] += 1.0
                    pos_c[fin & (v > 0.0)] += 1.0
                    neg_c[fin & (v < 0.0)] += 1.0
                f_arr = np.where(cnt > 0.0, acc / np.maximum(cnt, 1.0), np.nan)
                b_arr = np.where(cnt > 0.0, (pos_c - neg_c) / np.maximum(cnt, 1.0), np.nan)
                f_ccy[ccy] = f_arr
                b_ccy[ccy] = b_arr
                feats[f"F_{ccy}_{lb}_{win}"] = _keep(f_arr)

            f_diff = f_ccy[base_ccy] - f_ccy[quote_ccy]
            b_diff = 0.5 * (b_ccy[base_ccy] - b_ccy[quote_ccy])
            feats[f"f_diff_{lb}_{win}"] = _keep(f_diff)
            feats[f"pf_diff_{lb}_{win}"] = _keep(shift_past(f_diff, 1))
            feats[f"b_diff_{lb}_{win}"] = _keep(b_diff)
            fz_diff = zscore(f_diff, win)
            feats[f"fz_diff_{lb}_{win}"] = _keep(fz_diff)
            feats[f"pfz_diff_{lb}_{win}"] = _keep(shift_past(fz_diff, 1))

            # Explicit positive/negative leg-breadth fractions for RV_10 (>=75% breadth check)
            for c_role, c_name in (("base", base_ccy), ("quote", quote_ccy)):
                terms_c = CURRENCY_EXPOSURES[c_name]
                p_c = np.zeros(n_ext, dtype=np.float64)
                n_c = np.zeros(n_ext, dtype=np.float64)
                v_c = np.zeros(n_ext, dtype=np.float64)
                for s_p, sgn in terms_c:
                    val = z_map[s_p] * sgn
                    fin = np.isfinite(val)
                    v_c[fin] += 1.0
                    p_c[fin & (val > 0.0)] += 1.0
                    n_c[fin & (val < 0.0)] += 1.0
                feats[f"pos_frac_{c_role}_{lb}_{win}"] = _keep(np.where(v_c > 0.0, p_c / np.maximum(v_c, 1.0), np.nan))
                feats[f"neg_frac_{c_role}_{lb}_{win}"] = _keep(np.where(v_c > 0.0, n_c / np.maximum(v_c, 1.0), np.nan))

            # Cross-sectional rank of 8 currencies normalized to [-1, +1]
            f_mat = np.vstack([f_ccy[c] for c in CURRENCIES])  # (8, n_ext)
            rank_diff = np.full(n_ext, np.nan, dtype=np.float64)
            bi_idx = CURRENCIES.index(base_ccy)
            qi_idx = CURRENCIES.index(quote_ccy)
            finite_all = np.isfinite(f_mat).all(axis=0)
            if np.any(finite_all):
                sub = f_mat[:, finite_all]
                order = np.argsort(sub, axis=0)
                ranks = np.empty_like(sub)
                cols_i = np.arange(sub.shape[1])[None, :]
                ranks[order, cols_i] = np.arange(8, dtype=np.float64)[:, None] / 7.0 * 2.0 - 1.0
                rank_diff[finite_all] = 0.5 * (ranks[bi_idx] - ranks[qi_idx])
            feats[f"rank_diff_{lb}_{win}"] = _keep(rank_diff)
            feats[f"prank_diff_{lb}_{win}"] = _keep(shift_past(rank_diff, 1))

            # (d) Liquid-Major Impulse vs Target Z-score
            legs = LEAD_MAJOR_LEGS[t_sym]
            lead_acc = np.zeros(n_ext, dtype=np.float64)
            lead_w = np.zeros(n_ext, dtype=np.float64)
            for m_sym, w_sgn in legs:
                zm = z_map[m_sym]
                fin = np.isfinite(zm)
                lead_acc[fin] += zm[fin] * w_sgn
                lead_w[fin] += abs(w_sgn)
            lead_z = np.where(lead_w > 0.0, lead_acc / np.maximum(lead_w, 1e-9), np.nan)
            target_z = z_map[t_sym]
            lag_diff = lead_z - target_z
            feats[f"lead_z_{lb}_{win}"] = _keep(lead_z)
            feats[f"target_z_{lb}_{win}"] = _keep(target_z)
            feats[f"ptarget_z_{lb}_{win}"] = _keep(shift_past(target_z, 1))
            feats[f"lag_diff_{lb}_{win}"] = _keep(lag_diff)
            feats[f"plag_diff_{lb}_{win}"] = _keep(shift_past(lag_diff, 1))

            # (e) Global FX Risk-On/Risk-Off Index & Cross-Sectional Dispersion
            risk_idx = (f_ccy["AUD"] + f_ccy["NZD"] + f_ccy["CAD"]) / 3.0 - (f_ccy["JPY"] + f_ccy["CHF"] + f_ccy["USD"]) / 3.0
            fx_disp = np.full(n_ext, np.nan, dtype=np.float64)
            ok_disp = np.sum(np.isfinite(f_mat), axis=0) >= 4
            if np.any(ok_disp):
                fx_disp[ok_disp] = np.nanstd(f_mat[:, ok_disp], axis=0, ddof=0)
            fx_disp_ma = sma(fx_disp, 24)
            fx_disp_ma12 = sma(fx_disp, 12)
            feats[f"risk_idx_{lb}_{win}"] = _keep(risk_idx)
            feats[f"prisk_idx_{lb}_{win}"] = _keep(shift_past(risk_idx, 1))
            feats[f"fx_disp_{lb}_{win}"] = _keep(fx_disp)
            feats[f"pfx_disp_{lb}_{win}"] = _keep(shift_past(fx_disp, 1))
            feats[f"fx_disp_ma_{lb}_{win}"] = _keep(fx_disp_ma)
            feats[f"fx_disp_ma12_{lb}_{win}"] = _keep(fx_disp_ma12)

    # (b) Synthetic / Triangular Implied Log-Price Residual + Kalman + Rolling Z
    paths = TRIANGULAR_PATHS[t_sym]
    path_vals = []
    for p_legs in paths:
        acc = np.zeros(n_ext, dtype=np.float64)
        valid_p = np.ones(n_ext, dtype=bool)
        for p_sym, p_sgn in p_legs:
            lp_s = log_p[p_sym]
            valid_p &= np.isfinite(lp_s)
            acc += p_sgn * lp_s
        path_vals.append(np.where(valid_p, acc, np.nan))
    p_mat = np.vstack(path_vals)
    cnt_p = np.sum(np.isfinite(p_mat), axis=0)
    sum_p = np.nansum(p_mat, axis=0)
    log_implied = np.where(cnt_p > 0, sum_p / np.maximum(cnt_p, 1), np.nan)
    resid_imp = log_p[t_sym] - log_implied
    feats["imp_resid"] = _keep(resid_imp)
    for qs in KALMAN_Q_SCALES:
        tag = f"{qs:.3f}"
        _, kz = kalman_1d(resid_imp, qs)
        feats[f"imp_kz_{tag}"] = _keep(kz)
        feats[f"imp_pkz_{tag}"] = _keep(shift_past(kz, 1))
    for win in Z_WINDOWS:
        rz = zscore(resid_imp, win)
        feats[f"imp_rz_{win}"] = _keep(rz)
        feats[f"imp_prz_{win}"] = _keep(shift_past(rz, 1))

    # (c) Bloc Rolling-OLS Cointegration Residual & OU Halflife
    anc1, anc2 = BLOC_ANCHORS[t_sym]
    y_arr, x1_arr, x2_arr = log_p[t_sym], log_p[anc1], log_p[anc2]
    for win in Z_WINDOWS:
        coint_res = _causal_rolling_bloc_ols(y_arr, x1_arr, x2_arr, win)
        cz = zscore(coint_res, win)
        _, hl = rolling_ou_halflife(coint_res, win)
        feats[f"coint_z_{win}"] = _keep(cz)
        feats[f"coint_pz_{win}"] = _keep(shift_past(cz, 1))
        feats[f"coint_hl_{win}"] = _keep(hl)

    # Wave 2 (RV_07): Causal Rolling 14-Pair PCA Eigenfactor Idiosyncratic OU Spread
    log_p_mat = np.column_stack([log_p[s] for s in ACTIVE_14_SYMBOLS])
    t_idx = ACTIVE_14_SYMBOLS.index(t_sym)
    for win in Z_WINDOWS:
        pca_spreads = _causal_rolling_pca_spread(log_p_mat, target_idx=t_idx, window=win, k_components_list=(2, 3))
        for k_c, sp_arr in pca_spreads.items():
            pz = zscore(sp_arr, win)
            _, phl = rolling_ou_halflife(sp_arr, win)
            feats[f"pca_z_{k_c}_{win}"] = _keep(pz)
            feats[f"pca_pz_{k_c}_{win}"] = _keep(shift_past(pz, 1))
            feats[f"pca_hl_{k_c}_{win}"] = _keep(phl)

    # Wave 2 (RV_08): Liquid-Major Vol Expansion Ratio (close-based atr_rel proxy)
    maj_vol_list = []
    for m_sym, _ in LEAD_MAJOR_LEGS[t_sym]:
        lp_m = log_p[m_sym]
        ar = np.full(n_ext, np.nan, dtype=np.float64)
        ar[1:] = np.abs(lp_m[1:] - lp_m[:-1])
        v_rel = ema(ar, 14) / np.maximum(ema(ar, 50), 1e-12)
        maj_vol_list.append(v_rel)
    if maj_vol_list:
        mv_mat = np.vstack(maj_vol_list)
        mv_ok = np.sum(np.isfinite(mv_mat), axis=0) > 0
        maj_vol_rel = np.full(n_ext, np.nan, dtype=np.float64)
        if np.any(mv_ok):
            maj_vol_rel[mv_ok] = np.nanmax(mv_mat[:, mv_ok], axis=0)
    else:
        maj_vol_rel = np.ones(n_ext, dtype=np.float64)
    feats["maj_vol_rel"] = _keep(maj_vol_rel)

    # Wave 2 (RV_11): Causal 2D Dynamic-Beta Kalman Pair Spread vs Top Bloc Anchors
    for a_idx, a_sym in enumerate((anc1, anc2)):
        x_anc = log_p[a_sym]
        for qs2 in KALMAN_2D_Q_SCALES:
            tag2 = f"{qs2:.3f}"
            kz2 = _kalman_pair_2d_kernel(y_arr, x_anc, float(qs2))
            feats[f"k2d_z_{a_idx}_{tag2}"] = _keep(kz2)
            feats[f"k2d_pz_{a_idx}_{tag2}"] = _keep(shift_past(kz2, 1))

    return feats


def build_multipair_segment_context(
    seg_panel: Dict[str, pd.DataFrame],
    target_symbol: str,
    tf_min: int,
    seg_id: int,
    peer_tf_cache: Optional[Dict[Tuple[int, int, str], pd.Series]] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Builds target context + strictly causal multi-pair indicators for one Discovery segment."""
    t_sym = target_symbol.upper()
    ctx = _build_segment_context(seg_panel[t_sym], symbol=t_sym, tf_min=tf_min, seg_id=seg_id, base_tf=15)
    local_cache: Optional[Dict[str, pd.Series]] = None
    if peer_tf_cache is not None:
        local_cache = {}
        for s in ACTIVE_14_SYMBOLS:
            if (seg_id, tf_min, s) in peer_tf_cache:
                local_cache[s] = peer_tf_cache[(seg_id, tf_min, s)]
    aligned_closes, n_pre = align_peer_closes_to_bars(
        ctx["bars"], seg_panel, tf_min=tf_min, target_symbol=t_sym, peer_tf_cache=local_cache
    )
    if peer_tf_cache is not None and local_cache is not None:
        for s, ser in local_cache.items():
            peer_tf_cache[(seg_id, tf_min, s)] = ser
    mp_feats = compute_multipair_feature_bundle(aligned_closes, t_sym, n_pre=n_pre)
    ind = precompute_rv_indicators(ctx, mp_feats)
    return ctx, ind


def precompute_rv_indicators(
    ctx: Dict[str, Any],
    mp_feats: Dict[str, np.ndarray],
) -> Dict[str, Any]:
    """Combines base strictly-causal OHLC indicators (`ensure_base_ind`) with multi-pair features."""
    ind: Dict[str, Any] = {}
    ensure_base_ind(ctx, ind)
    n = int(ind["n"])
    ps = float(ctx["ps"])
    ind["symbol"] = str(ctx.get("symbol", "")).upper()
    ind["ps"] = ps
    ind["tf"] = int(ctx.get("tf", 60))
    ind["c_hr"] = np.asarray(ctx["c_hr"], dtype=np.int8)
    ind["sp"] = np.asarray(ctx["sp"], dtype=np.float64)
    ind["cm"] = np.asarray(ctx["cm"], dtype=np.int64)
    ind["fri_close"] = np.asarray(ctx["fri_close"], dtype=np.uint8)
    ind["week_end"] = np.asarray(ctx["week_end"], dtype=np.uint8)
    ind["er20"] = np.asarray(ctx["er20"], dtype=np.float64) if "er20" in ctx else efficiency_ratio(ind["c"], 20)
    ind["atr_rel"] = np.asarray(ctx["atr_rel"], dtype=np.float64) if "atr_rel" in ctx else np.ones(n, dtype=np.float64)
    for k in ("bo", "bh", "bl", "bc", "ao", "ah", "al", "ac"):
        if k in ctx:
            ind[k] = np.asarray(ctx[k], dtype=np.float64)
    o, h, l, c = ind["o"], ind["h"], ind["l"], ind["c"]
    rng = np.maximum(h - l, 1e-12)
    ind["atr14_pips"] = ind["atr14"] / ps
    ind["body_ratio"] = np.abs(c - o) / rng
    ind["up_wick"] = (h - np.maximum(o, c)) / rng
    ind["dn_wick"] = (np.minimum(o, c) - l) / rng
    ind["adx14"] = adx(h, l, c, 14)
    ind["e20"] = ema(c, 20)
    ind["prev_c"] = shift_past(c, 1)
    for dp in (12, 20):
        dh_d, dl_d = donchian_prev(h, l, dp)
        ind[f"dh_{dp}"] = dh_d
        ind[f"dl_{dp}"] = dl_d
    ind["risk_beta"] = _pair_risk_beta(ind["symbol"])
    ind.update(mp_feats)
    return ind


# ==============================================================================
# 3. Twelve Multi-Pair Strategy Families (RV_01..RV_12)
# ==============================================================================
def build_rv_family_grid(fam: str) -> List[Dict[str, Any]]:
    """Builds ~48-64 configs/family/TF for `RV_01..RV_12` using `cartesian_grid`."""
    code = str(fam).upper()
    if code == "RV_01":
        rows = cartesian_grid(
            lb=(4, 12),
            win=(48, 96),
            f_th=(0.65, 1.05),
            b_th=(0.35, 0.60),
            sess=("lon_ny", "all_clean"),
            ex_prof=(("chandelier_22", 1.7, 4.2, 36), ("be_ratchet", 1.5, 3.4, 28)),
        )
    elif code == "RV_02":
        rows = cartesian_grid(
            q_scale=KALMAN_Q_SCALES,
            win=Z_WINDOWS,
            z_th=(1.25, 1.65, 2.05),
            ex_prof=(("ind_exit", 1.5, 3.0, 26), ("be_ratchet", 1.6, 3.4, 30), ("tp_time", 1.8, 3.8, 36)),
        )
    elif code == "RV_03":
        rows = cartesian_grid(
            win=Z_WINDOWS,
            hl_max=(24.0, 40.0, 60.0),
            z_th=(1.35, 1.75, 2.15),
            ex_prof=(("ind_exit", 1.5, 3.0, 26), ("be_ratchet", 1.6, 3.4, 30), ("tp_time", 1.8, 3.8, 36)),
        )
    elif code == "RV_04":
        rows = cartesian_grid(
            lb=(4, 12),
            win=Z_WINDOWS,
            lead_th=(0.70, 1.15),
            diff_th=(0.45, 0.85),
            sess=("lon_ny", "all_clean"),
            ex_prof=(("tp_time", 1.4, 2.8, 22), ("be_ratchet", 1.5, 3.2, 28)),
        )
    elif code == "RV_05":
        rows = cartesian_grid(
            lb=(4, 12),
            win=Z_WINDOWS,
            disp_pair=((0.92, 1.10), (0.85, 1.20)),
            r_th=(0.35, 0.70),
            z_fade=(1.35, 1.75),
            ex_prof=(("chandelier_22", 1.7, 4.0, 34), ("be_ratchet", 1.5, 3.2, 26)),
        )
    elif code == "RV_06":
        rows = cartesian_grid(
            lb=(12, 24),
            win=Z_WINDOWS,
            rank_th=(0.25, 0.50),
            pb_th=(0.25, 0.65),
            sess=("lon_ny", "all_clean"),
            ex_prof=(("be_ratchet", 1.6, 3.6, 32), ("chandelier_22", 1.8, 4.4, 42)),
        )
    elif code == "RV_07":
        rows = cartesian_grid(
            k_pca=(2, 3),
            win=Z_WINDOWS,
            hl_max=(28.0, 48.0),
            z_th=(1.30, 1.75),
            ex_prof=(("ind_exit", 1.5, 3.0, 26), ("be_ratchet", 1.6, 3.4, 30), ("tp_time", 1.8, 3.8, 36)),
        )
    elif code == "RV_08":
        rows = cartesian_grid(
            vol_th=(1.20, 1.35),
            comp_max=(1.05, 1.25),
            don_p=(12, 20),
            l_th=(0.35, 0.75),
            ex_prof=(("chandelier_22", 1.7, 4.2, 36), ("be_ratchet", 1.5, 3.4, 28), ("ind_exit", 1.6, 3.6, 32)),
        )
    elif code == "RV_09":
        rows = cartesian_grid(
            fix_win=("tokyo_close", "london_open", "wmr_fix", "all_fixes"),
            mode=("fade", "catchup"),
            q_scale=(0.005, 0.020),
            z_th=(1.10, 1.50),
            ex_prof=(("ind_exit", 1.4, 2.8, 22), ("be_ratchet", 1.5, 3.2, 28)),
        )
    elif code == "RV_10":
        rows = cartesian_grid(
            lb=(12, 24),
            win=Z_WINDOWS,
            f_th=(0.45, 0.85),
            breadth_min=(0.75, 0.99),
            ex_prof=(("chandelier_22", 1.8, 4.6, 44), ("be_ratchet", 1.6, 3.8, 36), ("ind_exit", 1.7, 4.0, 40)),
        )
    elif code == "RV_11":
        rows = cartesian_grid(
            anchor_idx=(0, 1),
            q_scale=KALMAN_2D_Q_SCALES,
            z_th=(1.25, 1.65, 2.05),
            ex_prof=(("ind_exit", 1.5, 3.0, 26), ("be_ratchet", 1.6, 3.4, 30), ("tp_time", 1.8, 3.8, 36)),
        )
    elif code == "RV_12":
        rows = cartesian_grid(
            lb=(4, 12),
            win=Z_WINDOWS,
            fz_th=(1.35, 1.80),
            disp_win=(12, 24),
            ex_prof=(("ind_exit", 1.5, 3.0, 26), ("be_ratchet", 1.6, 3.4, 30), ("tp_time", 1.8, 3.8, 36)),
        )
    else:
        return []

    grid: List[Dict[str, Any]] = []
    for r in rows:
        ex_m, sl_m, tp_m, mh = r.pop("ex_prof")
        if "disp_pair" in r:
            d_lo, d_hi = r.pop("disp_pair")
            r["disp_lo"] = d_lo
            r["disp_hi"] = d_hi
        r["exit_mode"] = ex_m
        r["sl_m"] = sl_m
        r["tp_m"] = tp_m
        r["max_hold"] = mh
        r["atr_max"] = 1.85
        r["roll_flat"] = -1
        r["entry_ref"] = "base"
        r["sizing_mode"] = "atr_norm"
        r["target_risk_usd"] = 78.0
        grid.append(r)
    return grid


def compute_rv_raw_entries(
    family: str,
    ind: Dict[str, Any],
    params: Dict[str, Any],
    max_sp: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Computes strictly causal entry & indicator-exit arrays `(es, el, ex_s, cnt)` for `RV_01..RV_06`."""
    fam = str(family).upper()
    n = int(ind["n"])
    if n == 0:
        return np.empty(0, dtype=np.int8), np.empty(0, dtype=np.uint8), np.empty(0, dtype=np.uint8), 0

    o, c = ind["o"], ind["c"]
    ibs = ind["ibs"]
    o_hr = ind["o_hr"]
    c_hr = ind["c_hr"]
    sp = ind["sp"]
    atr14_p = ind["atr14_pips"]
    amax = float(params.get("atr_max", 1.85))
    max_sl_p = 220.0 if params.get("sizing_mode") == "atr_norm" else max_sl_pips_for_symbol(
        ind.get("symbol", ""), max_risk_usd=float(params.get("risk_usd", 78.0))
    )
    sl_m_f = float(params.get("sl_m", 1.5))

    base_ok = (
        np.isfinite(atr14_p)
        & (ind["atr_rel"] <= amax)
        & (atr14_p * sl_m_f <= max_sl_p * 1.85)
        & (c_hr < 20) & (o_hr < 20) & (sp <= max_sp)
    )
    sig_l = np.zeros(n, dtype=bool)
    sig_s = np.zeros(n, dtype=bool)
    el = np.zeros(n, dtype=np.uint8)
    ex_s = np.zeros(n, dtype=np.uint8)

    if fam == "RV_01":
        lb, win = int(params["lb"]), int(params["win"])
        f_th, b_th = float(params["f_th"]), float(params["b_th"])
        fd, pfd, bd = ind[f"f_diff_{lb}_{win}"], ind[f"pf_diff_{lb}_{win}"], ind[f"b_diff_{lb}_{win}"]
        sess_ok = session_mask(o_hr, str(params.get("sess", "all_clean")))
        ok = base_ok & sess_ok & np.isfinite(fd) & np.isfinite(pfd) & np.isfinite(bd)
        sig_l = ok & (fd >= f_th) & (fd > pfd) & (bd >= b_th) & (c > o) & (ibs >= 0.50) & ind["h4_not_strong_bear"]
        sig_s = ok & (fd <= -f_th) & (fd < pfd) & (bd <= -b_th) & (c < o) & (ibs <= 0.50) & ind["h4_not_strong_bull"]
        el = (np.isfinite(fd) & (fd <= 0.0)).astype(np.uint8)
        ex_s = (np.isfinite(fd) & (fd >= 0.0)).astype(np.uint8)

    elif fam == "RV_02":
        qs = float(params["q_scale"])
        win = int(params["win"])
        z_th = float(params["z_th"])
        tag = f"{qs:.3f}"
        kz, pkz = ind[f"imp_kz_{tag}"], ind[f"imp_pkz_{tag}"]
        rz, prz = ind[f"imp_rz_{win}"], ind[f"imp_prz_{win}"]
        ok = base_ok & np.isfinite(kz) & np.isfinite(pkz) & np.isfinite(rz) & np.isfinite(prz) & (ind["er20"] <= 0.55)
        sig_l = ok & (pkz <= -z_th) & (kz > pkz) & (prz <= -0.5 * z_th) & (ibs >= 0.45) & ind["h4_not_strong_bear"]
        sig_s = ok & (pkz >= z_th) & (kz < pkz) & (prz >= 0.5 * z_th) & (ibs <= 0.55) & ind["h4_not_strong_bull"]
        el = (np.isfinite(rz) & (rz >= 0.15)).astype(np.uint8)
        ex_s = (np.isfinite(rz) & (rz <= -0.15)).astype(np.uint8)

    elif fam == "RV_03":
        win = int(params["win"])
        hl_max = float(params["hl_max"])
        z_th = float(params["z_th"])
        cz, cpz, hl = ind[f"coint_z_{win}"], ind[f"coint_pz_{win}"], ind[f"coint_hl_{win}"]
        ok = base_ok & np.isfinite(cz) & np.isfinite(cpz) & np.isfinite(hl) & (hl >= 4.0) & (hl <= hl_max)
        sig_l = ok & (cpz <= -z_th) & (cz > cpz) & (c > o) & (ibs >= 0.50) & ind["h4_not_strong_bear"]
        sig_s = ok & (cpz >= z_th) & (cz < cpz) & (c < o) & (ibs <= 0.50) & ind["h4_not_strong_bull"]
        el = (np.isfinite(cz) & (cz >= 0.20)).astype(np.uint8)
        ex_s = (np.isfinite(cz) & (cz <= -0.20)).astype(np.uint8)

    elif fam == "RV_04":
        lb, win = int(params["lb"]), int(params["win"])
        lead_th, diff_th = float(params["lead_th"]), float(params["diff_th"])
        lz = ind[f"lead_z_{lb}_{win}"]
        ld = ind[f"lag_diff_{lb}_{win}"]
        sess_ok = session_mask(o_hr, str(params.get("sess", "all_clean")))
        ok = base_ok & sess_ok & np.isfinite(lz) & np.isfinite(ld)
        sig_l = ok & (lz >= lead_th) & (ld >= diff_th) & (ibs >= 0.48) & ind["h4_not_strong_bear"]
        sig_s = ok & (lz <= -lead_th) & (ld <= -diff_th) & (ibs <= 0.52) & ind["h4_not_strong_bull"]
        el = (np.isfinite(ld) & (ld <= 0.0)).astype(np.uint8)
        ex_s = (np.isfinite(ld) & (ld >= 0.0)).astype(np.uint8)

    elif fam == "RV_05":
        lb, win = int(params["lb"]), int(params["win"])
        d_lo, d_hi = float(params["disp_lo"]), float(params["disp_hi"])
        r_th, z_fade = float(params["r_th"]), float(params["z_fade"])
        disp = ind[f"fx_disp_{lb}_{win}"]
        disp_ma = ind[f"fx_disp_ma_{lb}_{win}"]
        risk = ind[f"risk_idx_{lb}_{win}"]
        fd = ind[f"f_diff_{lb}_{win}"]
        tz, ptz = ind[f"target_z_{lb}_{win}"], ind[f"ptarget_z_{lb}_{win}"]
        rb = int(ind.get("risk_beta", 0))

        ok = base_ok & np.isfinite(disp) & np.isfinite(disp_ma) & np.isfinite(risk) & np.isfinite(fd) & np.isfinite(tz) & np.isfinite(ptz)
        hi_reg = ok & (disp >= d_hi * disp_ma)
        lo_reg = ok & (disp <= d_lo * disp_ma)

        if rb > 0:
            tr_l = hi_reg & (risk >= r_th) & (fd > 0.0) & (c > o) & ind["h4_not_strong_bear"]
            tr_s = hi_reg & (risk <= -r_th) & (fd < 0.0) & (c < o) & ind["h4_not_strong_bull"]
        elif rb < 0:
            tr_l = hi_reg & (risk <= -r_th) & (fd > 0.0) & (c > o) & ind["h4_not_strong_bear"]
            tr_s = hi_reg & (risk >= r_th) & (fd < 0.0) & (c < o) & ind["h4_not_strong_bull"]
        else:
            tr_l = hi_reg & (fd >= r_th) & (c > o) & ind["h4_bull"]
            tr_s = hi_reg & (fd <= -r_th) & (c < o) & ind["h4_bear"]

        mr_l = lo_reg & (ptz <= -z_fade) & (tz > ptz) & (ibs >= 0.50) & ind["h4_not_strong_bear"]
        mr_s = lo_reg & (ptz >= z_fade) & (tz < ptz) & (ibs <= 0.50) & ind["h4_not_strong_bull"]
        sig_l = tr_l | mr_l
        sig_s = tr_s | mr_s
        el = ((hi_reg & (fd <= 0.0)) | (lo_reg & (tz >= 0.1))).astype(np.uint8)
        ex_s = ((hi_reg & (fd >= 0.0)) | (lo_reg & (tz <= -0.1))).astype(np.uint8)

    elif fam == "RV_06":
        lb, win = int(params["lb"]), int(params["win"])
        rank_th, pb_th = float(params["rank_th"]), float(params["pb_th"])
        rd = ind[f"rank_diff_{lb}_{win}"]
        fd = ind[f"f_diff_{lb}_{win}"]
        tz_fast = ind[f"target_z_4_{win}"]
        ptz_fast = ind[f"ptarget_z_4_{win}"]
        sess_ok = session_mask(o_hr, str(params.get("sess", "all_clean")))
        ok = base_ok & sess_ok & np.isfinite(rd) & np.isfinite(fd) & np.isfinite(tz_fast) & np.isfinite(ptz_fast)
        sig_l = ok & (rd >= rank_th) & (fd >= 0.25) & (ptz_fast <= -pb_th) & (tz_fast > ptz_fast) & (c > o) & (ibs >= 0.50)
        sig_s = ok & (rd <= -rank_th) & (fd <= -0.25) & (ptz_fast >= pb_th) & (tz_fast < ptz_fast) & (c < o) & (ibs <= 0.50)
        el = (np.isfinite(rd) & (rd <= 0.0)).astype(np.uint8)
        ex_s = (np.isfinite(rd) & (rd >= 0.0)).astype(np.uint8)

    elif fam == "RV_07":
        k_pca = int(params["k_pca"])
        win = int(params["win"])
        hl_max = float(params["hl_max"])
        z_th = float(params["z_th"])
        pz = ind[f"pca_z_{k_pca}_{win}"]
        ppz = ind[f"pca_pz_{k_pca}_{win}"]
        phl = ind[f"pca_hl_{k_pca}_{win}"]
        ok = base_ok & np.isfinite(pz) & np.isfinite(ppz) & np.isfinite(phl) & (phl >= 4.0) & (phl <= hl_max)
        sig_l = ok & (ppz <= -z_th) & (pz > ppz) & (c > o) & (ibs >= 0.50) & ind["h4_not_strong_bear"]
        sig_s = ok & (ppz >= z_th) & (pz < ppz) & (c < o) & (ibs <= 0.50) & ind["h4_not_strong_bull"]
        el = (np.isfinite(pz) & (pz >= 0.15)).astype(np.uint8)
        ex_s = (np.isfinite(pz) & (pz <= -0.15)).astype(np.uint8)

    elif fam == "RV_08":
        vol_th = float(params["vol_th"])
        comp_max = float(params["comp_max"])
        don_p = int(params["don_p"])
        l_th = float(params["l_th"])
        mv = ind["maj_vol_rel"]
        lz = ind["lead_z_4_48"]
        pc = ind["prev_c"]
        dh, dl = ind[f"dh_{don_p}"], ind[f"dl_{don_p}"]
        e20 = ind["e20"]
        ok = base_ok & np.isfinite(mv) & np.isfinite(lz) & (mv >= vol_th) & (ind["atr_rel"] <= comp_max)
        sig_l = ok & np.isfinite(dh) & np.isfinite(pc) & (pc <= dh) & (c > dh) & (lz >= l_th) & (ibs >= 0.52) & ind["h4_not_strong_bear"]
        sig_s = ok & np.isfinite(dl) & np.isfinite(pc) & (pc >= dl) & (c < dl) & (lz <= -l_th) & (ibs <= 0.48) & ind["h4_not_strong_bull"]
        el = (np.isfinite(e20) & (c < e20)).astype(np.uint8)
        ex_s = (np.isfinite(e20) & (c > e20)).astype(np.uint8)

    elif fam == "RV_09":
        fix_win = str(params["fix_win"])
        mode = str(params["mode"])
        qs = float(params["q_scale"])
        z_th = float(params["z_th"])
        tag = f"{qs:.3f}"
        kz, pkz = ind[f"imp_kz_{tag}"], ind[f"imp_pkz_{tag}"]
        rz = ind["imp_rz_48"]
        fd = ind["f_diff_4_48"]
        if fix_win == "tokyo_close":
            win_ok = (o_hr >= 6) & (o_hr <= 8)
        elif fix_win == "london_open":
            win_ok = (o_hr >= 7) & (o_hr <= 10)
        elif fix_win == "wmr_fix":
            win_ok = (o_hr >= 15) & (o_hr <= 17)
        else:
            win_ok = ((o_hr >= 6) & (o_hr <= 10)) | ((o_hr >= 15) & (o_hr <= 17))
        ok = base_ok & win_ok & np.isfinite(kz) & np.isfinite(pkz) & np.isfinite(rz)
        if mode == "fade":
            sig_l = ok & (pkz <= -z_th) & (kz > pkz) & (ibs >= 0.45) & ind["h4_not_strong_bear"]
            sig_s = ok & (pkz >= z_th) & (kz < pkz) & (ibs <= 0.55) & ind["h4_not_strong_bull"]
        else:
            sig_l = ok & np.isfinite(fd) & (kz <= -z_th) & (fd >= 0.15) & (ibs >= 0.50) & ind["h4_not_strong_bear"]
            sig_s = ok & np.isfinite(fd) & (kz >= z_th) & (fd <= -0.15) & (ibs <= 0.50) & ind["h4_not_strong_bull"]
        el = (np.isfinite(rz) & (rz >= 0.15)).astype(np.uint8)
        ex_s = (np.isfinite(rz) & (rz <= -0.15)).astype(np.uint8)

    elif fam == "RV_10":
        lb, win = int(params["lb"]), int(params["win"])
        f_th = float(params["f_th"])
        b_min = float(params["breadth_min"])
        fd = ind[f"f_diff_{lb}_{win}"]
        p_b = ind[f"pos_frac_base_{lb}_{win}"]
        n_b = ind[f"neg_frac_base_{lb}_{win}"]
        p_q = ind[f"pos_frac_quote_{lb}_{win}"]
        n_q = ind[f"neg_frac_quote_{lb}_{win}"]
        ok = base_ok & np.isfinite(fd) & np.isfinite(p_b) & np.isfinite(n_q)
        sig_l = ok & (fd >= f_th) & (p_b >= b_min) & (n_q >= b_min) & ind["h4_bull"] & (c > o) & (ibs >= 0.50)
        sig_s = ok & (fd <= -f_th) & (n_b >= b_min) & (p_q >= b_min) & ind["h4_bear"] & (c < o) & (ibs <= 0.50)
        el = (np.isfinite(fd) & ((fd <= 0.0) | (~ind["h4_bull"]))).astype(np.uint8)
        ex_s = (np.isfinite(fd) & ((fd >= 0.0) | (~ind["h4_bear"]))).astype(np.uint8)

    elif fam == "RV_11":
        a_idx = int(params["anchor_idx"])
        qs2 = float(params["q_scale"])
        z_th = float(params["z_th"])
        tag2 = f"{qs2:.3f}"
        kz = ind[f"k2d_z_{a_idx}_{tag2}"]
        pkz = ind[f"k2d_pz_{a_idx}_{tag2}"]
        ok = base_ok & np.isfinite(kz) & np.isfinite(pkz) & (ind["er20"] <= 0.55)
        sig_l = ok & (pkz <= -z_th) & (kz > pkz) & (c > o) & (ibs >= 0.48) & ind["h4_not_strong_bear"]
        sig_s = ok & (pkz >= z_th) & (kz < pkz) & (c < o) & (ibs <= 0.52) & ind["h4_not_strong_bull"]
        el = (np.isfinite(kz) & (kz >= 0.20)).astype(np.uint8)
        ex_s = (np.isfinite(kz) & (kz <= -0.20)).astype(np.uint8)

    elif fam == "RV_12":
        lb, win = int(params["lb"]), int(params["win"])
        fz_th = float(params["fz_th"])
        disp_win = int(params["disp_win"])
        fz = ind[f"fz_diff_{lb}_{win}"]
        pfz = ind[f"pfz_diff_{lb}_{win}"]
        disp = ind[f"fx_disp_{lb}_{win}"]
        pdisp = ind[f"pfx_disp_{lb}_{win}"]
        dma = ind[f"fx_disp_ma12_{lb}_{win}"] if disp_win == 12 else ind[f"fx_disp_ma_{lb}_{win}"]
        ok = base_ok & np.isfinite(fz) & np.isfinite(pfz) & np.isfinite(disp) & np.isfinite(pdisp) & np.isfinite(dma)
        contract = (disp < pdisp) & (disp <= 1.05 * dma)
        sig_l = ok & contract & (pfz <= -fz_th) & (fz > pfz) & (c > o) & (ibs >= 0.50) & ind["h4_not_strong_bear"]
        sig_s = ok & contract & (pfz >= fz_th) & (fz < pfz) & (c < o) & (ibs <= 0.50) & ind["h4_not_strong_bull"]
        el = (np.isfinite(fz) & (fz >= 0.15)).astype(np.uint8)
        ex_s = (np.isfinite(fz) & (fz <= -0.15)).astype(np.uint8)

    entry_ref = str(params.get("entry_ref", "base"))
    if entry_ref == "candle_confirm":
        sig_l &= (c > o) & (ibs >= 0.56)
        sig_s &= (c < o) & (ibs <= 0.44)
    elif entry_ref == "prime_lon_ny":
        w_ok = (o_hr >= 6) & (o_hr <= 15)
        sig_l &= w_ok
        sig_s &= w_ok
    elif entry_ref == "h4_strict":
        sig_l &= ind["h4_bull"]
        sig_s &= ind["h4_bear"]
    elif entry_ref == "no_runaway_adx":
        adx_ok = ind["h4_adx14"] <= 30.0
        sig_l &= adx_ok
        sig_s &= adx_ok
    elif entry_ref == "fri_cutoff_13":
        ok_t = ~(((ind["c_dow"] == 4) & (o_hr >= 13)) | ((ind["c_dow"] == 0) & (o_hr < 6)))
        sig_l &= ok_t
        sig_s &= ok_t

    sl_f, ss_f, el_f, ex_f = finalize_signals(sig_l, sig_s, el, ex_s)
    es = np.zeros(n, dtype=np.int8)
    es[sl_f] = 1
    es[ss_f] = -1
    return es, el_f, ex_f, int(np.count_nonzero(es))


def compute_rv_signals(
    family: str,
    ind: Dict[str, Any],
    params: Dict[str, Any],
    max_sp: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Builds causal entry + Bid/Ask dynamic exit signal vector `(sigs, sl_a, tp_a, cnt)`."""
    es, el, ex_s, cnt = compute_rv_raw_entries(family, ind, params, max_sp)
    n = int(ind["n"])
    if n == 0:
        return np.empty(0, dtype=np.int8), np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64), 0

    prof = apply_exit_profile(params, default_sl=1.6, default_tp=3.4, default_hold=32, default_roll_flat=-1, default_cooldown=0)
    el_use, ex_use, stale, ratchet, trail_m, be_trig = _exit_flags_from_mode(prof["exit_mode"], el, ex_s, n)

    sym = str(ind.get("symbol", ""))
    max_sl_p = 220.0 if params.get("sizing_mode") == "atr_norm" else max_sl_pips_for_symbol(sym, max_risk_usd=prof["risk_usd"])
    min_sl = 7.0
    atr_safe = np.nan_to_num(ind["atr14_pips"], nan=12.0)
    sl_a = np.clip(atr_safe * prof["sl_m"], min_sl, max_sl_p)
    tp_a = np.clip(atr_safe * prof["tp_m"], min_sl * 1.5, max_sl_p * 3.2)

    comm_p, slip_p = get_friction_pips(sym) if sym else (0.40, 0.20)
    roll_flat = int(params["roll_flat"]) if "roll_flat" in params else prof["roll_flat"]
    sigs = build_dynamic_exit_signals_v3(
        es, el_use, ex_use, sl_a, tp_a,
        max(5, prof["max_hold"]),
        ind["fri_close"], ind["week_end"], ind["c_hr"],
        ind["bo"], ind["bh"], ind["bl"], ind["bc"],
        ind["ao"], ind["ah"], ind["al"], ind["ac"],
        ind["atr14"], float(ind["ps"]), float(comm_p), float(slip_p),
        stale, ratchet, roll_flat, trail_m, be_trig,
        int(params.get("loss_cd", 0)),
        float(params.get("adv_cut", 0.0)),
        int(params.get("prog_lock", 0)),
    )
    return sigs, sl_a, tp_a, cnt


# ==============================================================================
# 4. Multi-Pair 2X & 3X Single-Position M15 Composite Engine
# ==============================================================================
def build_multipair_m15_component_arrays(
    m15_ctx: Dict[str, Any],
    comp_spec: Dict[str, Any],
    max_sp: float,
    tf_ind_map: Dict[int, Tuple[Dict[str, Any], Dict[str, Any]]],
) -> Dict[str, Any]:
    """Maps an `RV_*` component (`tf in (60,120,240)`) causally onto M15 bar-close indices."""
    tf_min = int(comp_spec["tf"])
    fam = str(comp_spec["family"]).upper()
    params = dict(comp_spec["params"])
    ctx_k, ind_k = tf_ind_map[tf_min]

    es_k, el_k, exs_k, _ = compute_rv_raw_entries(fam, ind_k, params, max_sp)
    prof = apply_exit_profile(params, default_sl=1.6, default_tp=3.4, default_hold=32, default_roll_flat=-1, default_cooldown=0)
    el_use, ex_use, stale, ratchet, trail_m, be_trig = _exit_flags_from_mode(prof["exit_mode"], el_k, exs_k, int(ctx_k["n"]))

    sym = str(m15_ctx.get("symbol", ""))
    ps = float(m15_ctx["ps"])
    max_sl_p = 220.0 if params.get("sizing_mode") == "atr_norm" else max_sl_pips_for_symbol(sym, max_risk_usd=prof["risk_usd"])
    atr_safe_p = np.nan_to_num(ind_k["atr14_pips"], nan=12.0)
    sl_k = np.clip(atr_safe_p * prof["sl_m"], 7.0, max_sl_p)
    tp_k = np.clip(atr_safe_p * prof["tp_m"], 10.5, max_sl_p * 3.2)
    atr_px_k = np.nan_to_num(ind_k["atr14"], nan=12.0 * ps)

    n15 = int(m15_ctx["n"])
    bms15 = m15_ctx["cm"]
    es15 = np.zeros(n15, dtype=np.int8)
    el15 = np.zeros(n15, dtype=np.uint8)
    exs15 = np.zeros(n15, dtype=np.uint8)
    sl15 = np.full(n15, 15.0, dtype=np.float64)
    tp15 = np.full(n15, 30.0, dtype=np.float64)
    atr15 = np.zeros(n15, dtype=np.float64)

    if tf_min == 15:
        es15, el15, exs15, sl15, tp15, atr15 = es_k, el_use, ex_use, sl_k, tp_k, atr_px_k
    else:
        bms_k = ctx_k["cm"]
        if n15 > 0 and len(bms_k) > 0:
            pos = np.searchsorted(bms15, bms_k)
            valid_m = (pos < n15) & (bms15[np.minimum(pos, max(n15 - 1, 0))] == bms_k)
            idx15 = pos[valid_m]
            es15[idx15] = es_k[valid_m]
            el15[idx15] = el_use[valid_m]
            exs15[idx15] = ex_use[valid_m]
            sl15[idx15] = sl_k[valid_m]
            tp15[idx15] = tp_k[valid_m]
            atr15[idx15] = atr_px_k[valid_m]

    scale = max(1, tf_min // 15)
    return {
        "es": es15, "el": el15, "exs": exs15,
        "sl": sl15, "tp": tp15, "atr": atr15,
        "mh": int(max(5, prof["max_hold"]) * scale),
        "stale": int(stale * scale),
        "ratchet": int(ratchet),
        "roll_flat": int(params.get("roll_flat", prof["roll_flat"])),
        "trail_m": float(trail_m),
        "be_trig": float(be_trig),
    }


def compute_multipair_composite_m15_signals(
    m15_ctx: Dict[str, Any],
    comp_specs: List[Dict[str, Any]],
    max_sp: float,
    tf_ind_map: Dict[int, Tuple[Dict[str, Any], Dict[str, Any]]],
    precomp_list: Optional[List[Dict[str, Any]]] = None,
    enable_trail: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Merges 2X/3X multi-pair `RV_*` components onto M15 bars via `_merge_composite_m15_kernel*`."""
    if precomp_list is None:
        precomp_list = [build_multipair_m15_component_arrays(m15_ctx, sp, max_sp, tf_ind_map) for sp in comp_specs]
    if not precomp_list or int(m15_ctx["n"]) == 0:
        n15 = int(m15_ctx["n"])
        return np.zeros(n15, dtype=np.int8), np.zeros(n15, dtype=np.float64), np.zeros(n15, dtype=np.float64)

    es_mat = np.vstack([p["es"] for p in precomp_list]).astype(np.int8)
    el_mat = np.vstack([p["el"] for p in precomp_list]).astype(np.uint8)
    exs_mat = np.vstack([p["exs"] for p in precomp_list]).astype(np.uint8)
    sl_mat = np.vstack([p["sl"] for p in precomp_list]).astype(np.float64)
    tp_mat = np.vstack([p["tp"] for p in precomp_list]).astype(np.float64)
    atr_mat = np.vstack([p["atr"] for p in precomp_list]).astype(np.float64)
    mh_arr = np.asarray([p["mh"] for p in precomp_list], dtype=np.int32)
    stale_arr = np.asarray([p["stale"] for p in precomp_list], dtype=np.int32)
    ratch_arr = np.asarray([p["ratchet"] for p in precomp_list], dtype=np.int8)
    roll_arr = np.asarray([p.get("roll_flat", -1) for p in precomp_list], dtype=np.int8)

    ps = float(m15_ctx["ps"])
    if "bo" in m15_ctx and "ac" in m15_ctx:
        bo15, bh15, bl15, bc15 = m15_ctx["bo"], m15_ctx["bh"], m15_ctx["bl"], m15_ctx["bc"]
        ao15, ah15, al15, ac15 = m15_ctx["ao"], m15_ctx["ah"], m15_ctx["al"], m15_ctx["ac"]
    else:
        sp15 = np.asarray(m15_ctx["sp"], dtype=np.float64)
        half_sp = 0.5 * sp15 * ps
        wick_pad = 0.20 * sp15 * ps
        o15, h15, l15, c15 = m15_ctx["o"], m15_ctx["h"], m15_ctx["l"], m15_ctx["c"]
        bo15, bh15, bl15, bc15 = o15 - half_sp, h15 - half_sp, l15 - half_sp - wick_pad, c15 - half_sp
        ao15, ah15, al15, ac15 = o15 + half_sp, h15 + half_sp + wick_pad, l15 + half_sp, c15 + half_sp

    sym = str(m15_ctx.get("symbol", ""))
    comm_p, slip_p = get_friction_pips(sym) if sym else (0.40, 0.20)
    fri_close = m15_ctx.get("fri_close", np.zeros(int(m15_ctx["n"]), dtype=np.uint8))

    if enable_trail:
        trail_arr = np.asarray([p.get("trail_m", 0.0) for p in precomp_list], dtype=np.float64)
        be_trig_arr = np.asarray([p.get("be_trig", 1.25) for p in precomp_list], dtype=np.float64)
        return _merge_composite_m15_kernel_trail(
            es_mat, el_mat, exs_mat, sl_mat, tp_mat, atr_mat,
            mh_arr, stale_arr, ratch_arr, roll_arr,
            fri_close, m15_ctx["week_end"], m15_ctx["c_hr"],
            bo15, bh15, bl15, bc15, ao15, ah15, al15, ac15,
            ps, float(comm_p), float(slip_p),
            trail_arr, be_trig_arr,
        )
    return _merge_composite_m15_kernel(
        es_mat, el_mat, exs_mat, sl_mat, tp_mat, atr_mat,
        mh_arr, stale_arr, ratch_arr, roll_arr,
        fri_close, m15_ctx["week_end"], m15_ctx["c_hr"],
        bo15, bh15, bl15, bc15, ao15, ah15, al15, ac15,
        ps, float(comm_p), float(slip_p),
    )


# ==============================================================================
# 5. Runtime Execution Helpers for Rendered Standalone & Composite Strategies
# ==============================================================================
def _build_tick_ctx_for_tf(
    base_bars: pd.DataFrame,
    target_symbol: str,
    tf_min: int,
    ps: float,
) -> Dict[str, Any]:
    """Constructs strictly causal OHLC + H1/H4 regime context dict from M15 `base_bars`."""
    bars = base_bars if tf_min == 15 else resample_causal_bars(base_bars, timeframe_min=tf_min, pip_size=ps)
    if bars.empty:
        return {"n": 0, "tf": tf_min, "ps": ps, "symbol": target_symbol, "bars": bars}

    n_bars = len(bars)
    o = bars["open"].to_numpy(np.float64)
    h = bars["high"].to_numpy(np.float64)
    l = bars["low"].to_numpy(np.float64)
    c = bars["close"].to_numpy(np.float64)
    sp = np.maximum(bars["spread_pips"].to_numpy(np.float64), 0.1)
    o_hr = get_session_hours(bars, tf_min).astype(np.int8)
    c_hr = bars.index.hour.to_numpy(np.int8)
    c_dow = bars.index.dayofweek.to_numpy(np.int8)
    bms = bars["close_time_ms"].to_numpy(np.int64)
    fri_close, week_end = compute_causal_week_end(bms, c_dow, c_hr)

    half_sp = 0.5 * sp * ps
    wick_pad = 0.20 * sp * ps
    bo, bh, bl, bc = o - half_sp, h - half_sp, l - half_sp - wick_pad, c - half_sp
    ao, ah, al, ac = o + half_sp, h + half_sp + wick_pad, l + half_sp, c + half_sp

    h1 = bars if tf_min == 60 else resample_causal_bars(base_bars, timeframe_min=60, pip_size=ps)
    if h1.empty:
        atr_rel = np.ones(n_bars, dtype=np.float64)
    else:
        h1_h, h1_l, h1_c = h1["high"].to_numpy(np.float64), h1["low"].to_numpy(np.float64), h1["close"].to_numpy(np.float64)
        h1_df = pd.DataFrame({"atr_rel": atr(h1_h, h1_l, h1_c, 14) / np.maximum(atr(h1_h, h1_l, h1_c, 50), 1e-9)}, index=h1.index)
        atr_rel = (h1_df if tf_min == 60 else align_htf_to_ltf(bars, h1_df))["atr_rel"].fillna(1.0).to_numpy(np.float64)

    h4 = bars if tf_min == 240 else resample_causal_bars(base_bars, timeframe_min=240, pip_size=ps)
    if h4.empty:
        h4_e20 = np.full(n_bars, np.nan)
        h4_e50 = np.full(n_bars, np.nan)
        h4_e90 = np.full(n_bars, np.nan)
        h4_adx14 = np.full(n_bars, 20.0)
        h4_atr = np.full(n_bars, 10.0)
    else:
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
        h4_al = h4_df if tf_min == 240 else align_htf_to_ltf(bars, h4_df)
        h4_e20 = h4_al["h4_e20"].to_numpy(np.float64)
        h4_e50 = h4_al["h4_e50"].to_numpy(np.float64)
        h4_e90 = h4_al["h4_e90"].to_numpy(np.float64)
        h4_adx14 = h4_al["h4_adx14"].to_numpy(np.float64)
        h4_atr = h4_al["h4_atr"].to_numpy(np.float64)

    h4_slope = (h4_e20 - h4_e50) / np.maximum(h4_atr * ps, 1e-9)
    d1_slope = (h4_e20 - h4_e90) / np.maximum(h4_atr * ps, 1e-9)
    return {
        "symbol": target_symbol, "n": n_bars, "tf": tf_min, "ps": ps, "bars": bars, "cm": bms,
        "o": o, "h": h, "l": l, "c": c, "sp": sp,
        "bo": bo, "bh": bh, "bl": bl, "bc": bc,
        "ao": ao, "ah": ah, "al": al, "ac": ac,
        "o_hr": o_hr, "c_hr": c_hr, "c_dow": c_dow,
        "fri_close": fri_close, "week_end": week_end,
        "atr_rel": atr_rel, "er20": efficiency_ratio(c, 20), "h4_adx14": h4_adx14,
        "h4_bull": np.isfinite(h4_e50) & (h4_e20 > h4_e50),
        "h4_bear": np.isfinite(h4_e50) & (h4_e20 < h4_e50),
        "h4_not_strong_bear": np.isfinite(h4_slope) & (h4_slope >= -0.7),
        "h4_not_strong_bull": np.isfinite(h4_slope) & (h4_slope <= 0.7),
        "d1_bull": np.isfinite(h4_e90) & (h4_e20 > h4_e90),
        "d1_bear": np.isfinite(h4_e90) & (h4_e20 < h4_e90),
        "d1_not_runaway_bear": np.isfinite(d1_slope) & (d1_slope >= -1.1),
        "d1_not_runaway_bull": np.isfinite(d1_slope) & (d1_slope <= 1.1),
    }


def _map_bars_to_ticks(
    ticks: np.ndarray,
    bms: np.ndarray,
    bar_sigs: np.ndarray,
    bar_sl: np.ndarray,
    bar_tp: np.ndarray,
    ps: float,
    max_spread: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_ticks = len(ticks)
    sigs = np.zeros(n_ticks, dtype=np.int8)
    sl_arr = np.zeros(n_ticks, dtype=np.float64)
    tp_arr = np.zeros(n_ticks, dtype=np.float64)
    if n_ticks == 0 or len(bar_sigs) == 0:
        return sigs, sl_arr, tp_arr
    tick_ts = ticks["timestamp"]
    t_bid = ticks["bid"]
    t_ask = ticks["ask"]
    for bi in np.where(bar_sigs != 0)[0]:
        ti = int(np.searchsorted(tick_ts, bms[bi], side="left"))
        if 0 <= ti < n_ticks:
            bs = int(bar_sigs[bi])
            if bs == 2 or ((t_ask[ti] - t_bid[ti]) / ps <= max_spread):
                sigs[ti] = bs
                sl_arr[ti] = bar_sl[bi]
                tp_arr[ti] = bar_tp[bi]
    return sigs, sl_arr, tp_arr


def run_standalone_rv_multipair(
    ticks: np.ndarray,
    peer_m15_panel: pd.DataFrame,
    target_symbol: str,
    family: str,
    tf_min: int,
    params: Dict[str, Any],
    max_spread: float,
    pip_size: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Executes a standalone `RV_01..RV_06` strategy causally over `(ticks, peer_m15_panel)`."""
    n_ticks = len(ticks)
    if n_ticks == 0 or peer_m15_panel is None or len(peer_m15_panel) == 0:
        return np.zeros(n_ticks, dtype=np.int8), np.zeros(n_ticks, dtype=np.float64), np.zeros(n_ticks, dtype=np.float64)

    t_sym = target_symbol.upper()
    if t_sym in EXCLUDED_SYMBOLS:
        raise ValueError(f"Excluded symbol: {t_sym}")

    base_bars = build_causal_time_bars(ticks, timeframe_min=15, pip_size=pip_size)
    if base_bars.empty:
        return np.zeros(n_ticks, dtype=np.int8), np.zeros(n_ticks, dtype=np.float64), np.zeros(n_ticks, dtype=np.float64)

    ctx = _build_tick_ctx_for_tf(base_bars, t_sym, tf_min, pip_size)
    if int(ctx["n"]) < 25:
        return np.zeros(n_ticks, dtype=np.int8), np.zeros(n_ticks, dtype=np.float64), np.zeros(n_ticks, dtype=np.float64)

    aligned_closes, n_pre = align_peer_closes_to_bars(
        ctx["bars"], peer_m15_panel, tf_min=tf_min, target_symbol=t_sym
    )
    mp_feats = compute_multipair_feature_bundle(aligned_closes, t_sym, n_pre=n_pre)
    ind = precompute_rv_indicators(ctx, mp_feats)
    bar_sigs, bar_sl, bar_tp, _ = compute_rv_signals(family, ind, params, max_spread)
    return _map_bars_to_ticks(ticks, ctx["cm"], bar_sigs, bar_sl, bar_tp, pip_size, max_spread)


def run_composite_rv_multipair(
    ticks: np.ndarray,
    peer_m15_panel: pd.DataFrame,
    target_symbol: str,
    components: List[Dict[str, Any]],
    max_spread: float,
    pip_size: float,
    enable_trail: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Executes a `2X`/`3X` single-position M15 multi-pair composite strategy causally."""
    n_ticks = len(ticks)
    if n_ticks == 0 or peer_m15_panel is None or len(peer_m15_panel) == 0 or not components:
        return np.zeros(n_ticks, dtype=np.int8), np.zeros(n_ticks, dtype=np.float64), np.zeros(n_ticks, dtype=np.float64)

    t_sym = target_symbol.upper()
    if t_sym in EXCLUDED_SYMBOLS:
        raise ValueError(f"Excluded symbol: {t_sym}")

    base_bars = build_causal_time_bars(ticks, timeframe_min=15, pip_size=pip_size)
    if base_bars.empty or len(base_bars) < 25:
        return np.zeros(n_ticks, dtype=np.int8), np.zeros(n_ticks, dtype=np.float64), np.zeros(n_ticks, dtype=np.float64)

    m15_ctx = _build_tick_ctx_for_tf(base_bars, t_sym, 15, pip_size)
    tf_ind_map: Dict[int, Tuple[Dict[str, Any], Dict[str, Any]]] = {}
    for comp in components:
        tf_k = int(comp["tf"])
        if tf_k in tf_ind_map:
            continue
        ctx_k = m15_ctx if tf_k == 15 else _build_tick_ctx_for_tf(base_bars, t_sym, tf_k, pip_size)
        if int(ctx_k["n"]) == 0:
            return np.zeros(n_ticks, dtype=np.int8), np.zeros(n_ticks, dtype=np.float64), np.zeros(n_ticks, dtype=np.float64)
        aligned_k, n_pre_k = align_peer_closes_to_bars(
            ctx_k["bars"], peer_m15_panel, tf_min=tf_k, target_symbol=t_sym
        )
        feats_k = compute_multipair_feature_bundle(aligned_k, t_sym, n_pre=n_pre_k)
        ind_k = precompute_rv_indicators(ctx_k, feats_k)
        tf_ind_map[tf_k] = (ctx_k, ind_k)

    bar_sigs, bar_sl, bar_tp = compute_multipair_composite_m15_signals(
        m15_ctx, components, max_spread, tf_ind_map=tf_ind_map, enable_trail=enable_trail
    )
    return _map_bars_to_ticks(ticks, m15_ctx["cm"], bar_sigs, bar_sl, bar_tp, pip_size, max_spread)


# ==============================================================================
# 6. Standalone .py Strategy Renderer & Multi-Pair Gate-0 Truncation Audit
# ==============================================================================
def render_multipair_strategy(cand: Dict[str, Any]) -> str:
    """Renders standalone `.py` implementing `generate_signals_multipair(self, ticks, peer_m15_panel, target_symbol)`."""
    symbol = str(cand["symbol"]).upper()
    cid = str(cand["candidate_id"])
    family = str(cand["family"]).upper()
    tf_min = int(cand["tf"])
    max_sp = float(cand.get("max_spread", DEFAULT_SPREAD_LIMITS.get(symbol, 2.5)))
    t_risk = float(cand.get("target_risk_usd", 78.0))
    max_lot_val = float(cand.get("max_lot", 0.50))
    is_comp = bool(family == "RV_COMP" or "components" in cand)
    fam_name = str(cand.get("family_name", RV_FAMILY_NAMES.get(family, family)))

    if is_comp:
        specs = [{"family": c["family"], "tf": int(c["tf"]), "params": dict(c["params"])} for c in cand["components"]]
        enable_trail = bool(cand.get("enable_trail", True))
        meta_block = f"COMPONENTS: List[Dict[str, Any]] = {specs!r}\nENABLE_TRAIL: bool = {enable_trail!r}"
        body_call = (
            "        return run_composite_rv_multipair(\n"
            "            ticks=ticks,\n"
            "            peer_m15_panel=peer_m15_panel,\n"
            "            target_symbol=sym,\n"
            "            components=COMPONENTS,\n"
            "            max_spread=self.max_spread,\n"
            "            pip_size=ps,\n"
            "            enable_trail=ENABLE_TRAIL,\n"
            "        )"
        )
        run_import = "run_composite_rv_multipair"
    else:
        params = dict(cand["params"])
        meta_block = f"PARAMS: Dict[str, Any] = {params!r}"
        body_call = (
            "        return run_standalone_rv_multipair(\n"
            "            ticks=ticks,\n"
            "            peer_m15_panel=peer_m15_panel,\n"
            "            target_symbol=sym,\n"
            "            family=FAMILY,\n"
            "            tf_min=self.tf_min,\n"
            "            params=PARAMS,\n"
            "            max_spread=self.max_spread,\n"
            "            pip_size=ps,\n"
            "        )"
        )
        run_import = "run_standalone_rv_multipair"

    return f'''#!/usr/bin/env python3
"""Standalone Causal Multi-Pair Strategy: {cid} ({symbol} {family} M{tf_min})"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

from tick_engine.core.config import PIP_SIZES, PIP_VALUES_USD
from tick_engine.core.multipair import ACTIVE_14_SYMBOLS
from ta_edge_sop.four_frontiers.plan1_multipair_rv import {run_import}

STRATEGY_TYPE = "MULTIPAIR_RV"
FAMILY = {family!r}
FAMILY_NAME = {fam_name!r}
ACTIVE_PEERS = list(ACTIVE_14_SYMBOLS)
{meta_block}


class Plan1MultiPairStrategy:
    name = "{cid}"
    tf_min = {tf_min}
    max_spread = {max_sp}
    is_multipair = True
    sizing_mode = "atr_norm"
    target_risk_usd = {t_risk}
    min_lot = 0.04
    max_lot = {max_lot_val}

    def __init__(
        self,
        symbol: str = "{symbol}",
        asset: Optional[str] = None,
        pip_size: Optional[float] = None,
        **kwargs: Any,
    ) -> None:
        self.symbol = (asset or symbol or "{symbol}").upper()
        self.pip_size = float(pip_size if pip_size is not None else PIP_SIZES.get(self.symbol, 0.0001))

    def compute_lots(self, sl_pips: float) -> float:
        pv = float(PIP_VALUES_USD.get(self.symbol, 10.0))
        return float(np.round(np.clip(self.target_risk_usd / (max(float(sl_pips), 5.0) * pv), self.min_lot, self.max_lot), 2))

    def generate_signals_multipair(
        self,
        ticks: np.ndarray,
        peer_m15_panel: pd.DataFrame,
        target_symbol: Optional[str] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        sym = (target_symbol or self.symbol).upper()
        ps = float(PIP_SIZES.get(sym, self.pip_size))
{body_call}

    def generate_signals(
        self,
        ticks: np.ndarray,
        peer_m15_panel: Optional[pd.DataFrame] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        if peer_m15_panel is None:
            n = len(ticks)
            return np.zeros(n, dtype=np.int8), np.zeros(n, dtype=np.float64), np.zeros(n, dtype=np.float64)
        return self.generate_signals_multipair(ticks, peer_m15_panel, self.symbol)


Strategy = Plan1MultiPairStrategy
'''


def synthesize_14pair_test_streams(
    n_ticks: int = 8000,
    step_ms: int = 300_000,
    seed: int = 2026,
    start_ts_iso: str = "2025-01-06T00:00:00Z",
) -> Tuple[Dict[str, np.ndarray], pd.DataFrame]:
    """
    Synthesizes 14-symbol `TICK_DTYPE` streams (`ACTIVE_14_SYMBOLS`, `USDJPY` excluded)
    plus their causal M15 close panel for local verification & Gate-0 truncation audits.
    Driven by 8 latent currency factor waves, phase-shifted lead-lag cycles across M60..M240,
    staggered major-vs-cross volatility envelopes, dispersion regime shifts, cointegration
    reversions, and fix-window triangular dislocations so RV_01..RV_12 emit causal signals.
    """
    rng = np.random.default_rng(seed)
    ts0 = int(pd.Timestamp(start_ts_iso).timestamp() * 1000)
    ts = ts0 + np.arange(n_ticks, dtype=np.int64) * int(step_ms)
    t = np.linspace(0.0, 28.0 * np.pi, n_ticks)
    hrs_utc = ((ts // 3_600_000) % 24).astype(np.int64)
    fix_win_mask = (((hrs_utc >= 6) & (hrs_utc <= 10)) | ((hrs_utc >= 15) & (hrs_utc <= 17))).astype(np.float64)

    # 8 latent currency log-levels with distinct frequencies + regime-modulated amplitudes
    disp_env = 1.0 + 0.55 * np.sin(0.35 * t)
    maj_vol_env = 1.0 + 0.90 * np.maximum(0.0, np.sin(2.4 * t))
    ccy_log: Dict[str, np.ndarray] = {}
    freqs = {"USD": 1.0, "EUR": 1.37, "GBP": 1.73, "AUD": 2.11, "JPY": 0.83, "CAD": 1.59, "NZD": 2.41, "CHF": 1.19}
    phases = {"USD": 0.2, "EUR": 1.1, "GBP": 2.3, "AUD": 0.7, "JPY": 3.1, "CAD": 1.9, "NZD": 2.8, "CHF": 0.5}
    for ci, ccy in enumerate(CURRENCIES):
        f = freqs[ccy]
        ph = phases[ccy]
        rw = np.cumsum(rng.normal(0.0, 0.00018, n_ticks))
        env = disp_env * (maj_vol_env if ccy in ("USD", "EUR", "GBP", "JPY") else (1.0 + 0.40 * np.cos(2.4 * t + ci)))
        wave = 0.012 * env * np.sin(f * t + ph) + 0.004 * np.cos(2.3 * f * t + 0.5 * ph)
        ccy_log[ccy] = rw + wave

    base_levels: Dict[str, float] = {
        "AUDCAD": 0.90, "AUDJPY": 97.0, "AUDNZD": 1.10, "AUDUSD": 0.66,
        "EURGBP": 0.85, "EURJPY": 162.0, "EURNZD": 1.80, "EURUSD": 1.09,
        "GBPCHF": 1.13, "GBPJPY": 191.0, "GBPUSD": 1.28, "NZDCAD": 0.82,
        "USDCAD": 1.36, "USDCHF": 0.88,
    }

    ticks_map: Dict[str, np.ndarray] = {}
    m15_closes: Dict[str, pd.Series] = {}

    # Multi-timescale tick lags (covering M60..M240 bar horizons) so liquid majors
    # cleanly lead/diverge from targets and crosses across all timeframes.
    sym_lag_ticks = (0, 28, 56, 12, 44, 68, 84, 4, 52, 64, 8, 76, 20, 96)

    for i_s, sym in enumerate(ACTIVE_14_SYMBOLS):
        b_ccy, q_ccy = sym[:3], sym[3:]
        ps = float(PIP_SIZES[sym])
        lag_bars = min(sym_lag_ticks[i_s % len(sym_lag_ticks)], max(0, n_ticks // 20))
        b_arr = np.roll(ccy_log[b_ccy], lag_bars)
        q_arr = np.roll(ccy_log[q_ccy], lag_bars)
        if lag_bars > 0:
            b_arr[:lag_bars] = ccy_log[b_ccy][:lag_bars]
            q_arr[:lag_bars] = ccy_log[q_ccy][:lag_bars]

        # Phase-shifted pair wave + fix-window dislocation + quiet/active vol offset
        pair_div = (
            0.0055 * np.sin(1.45 * t + 1.15 * i_s)
            + 0.0032 * np.cos(3.10 * t + 0.70 * i_s)
            + 0.0028 * fix_win_mask * np.sin(6.5 * t + 1.7 * i_s)
        )
        vol_comp = (1.0 - 0.35 * np.maximum(0.0, np.sin(2.4 * t))) if sym not in ("EURUSD", "GBPUSD", "AUDUSD") else np.ones(n_ticks, dtype=np.float64)
        idio = np.zeros(n_ticks, dtype=np.float64)
        eps = rng.normal(0.0, 0.00034 * vol_comp, n_ticks)
        for k in range(1, n_ticks):
            idio[k] = 0.88 * idio[k - 1] + eps[k] + 0.00060 * vol_comp[k] * np.sin(5.5 * t[k] + i_s)
        mid = base_levels[sym] * np.exp((b_arr - q_arr) + pair_div + idio)
        sp_pips = 0.75 + 0.30 * np.abs(np.sin(3.7 * t + i_s))
        half_sp = 0.5 * sp_pips * ps

        tk = np.empty(n_ticks, dtype=TICK_DTYPE)
        tk["timestamp"] = ts
        tk["bid"] = mid - half_sp
        tk["ask"] = mid + half_sp
        ticks_map[sym] = tk

        bars = build_causal_time_bars(tk, timeframe_min=15, pip_size=ps)
        m15_closes[sym] = bars["close"]

    panel = pd.DataFrame(m15_closes).sort_index().ffill()
    panel.index = pd.to_datetime(panel.index).as_unit("ms")
    return ticks_map, panel


def smoke_test_multipair_strategy(
    code_str: str,
    symbol: str,
    ticks_map: Optional[Dict[str, np.ndarray]] = None,
    peer_m15_panel: Optional[pd.DataFrame] = None,
    max_signals: int = 4,
    require_nonzero: bool = False,
) -> Dict[str, Any]:
    """
    Multi-Pair Gate-0 Truncation Audit:
      - Compiles rendered strategy code in memory.
      - Runs full `(ticks, peer_m15_panel)` to find emitted signals.
      - Truncates BOTH `ticks[:idx+1]` and `peer_m15_panel.loc[:t_cut]` at each signal
        and verifies `0` violations across signal, SL, and TP.
      - Follows `ta_core.smoke_test_rendered_strategy`: `ok = (violations == 0)` by default
        (`require_nonzero=False`) so sparse HTF rules with `0` synthetic hits are not killed.
    """
    sym = symbol.upper()
    ns: Dict[str, Any] = {"__name__": "plan1_gate0_mod", "__file__": str(ROOT_DIR / "v5.0" / "plan1_gate0.py")}
    exec(compile(code_str, "<plan1_gate0>", "exec"), ns)
    strat_cls = ns.get("Strategy")
    if strat_cls is None:
        raise ValueError("Rendered strategy missing `Strategy` alias")

    ps = float(PIP_SIZES.get(sym, 0.0001))
    inst = strat_cls(symbol=sym, asset=sym, pip_size=ps)

    if ticks_map is None or peer_m15_panel is None:
        ticks_map, peer_m15_panel = synthesize_14pair_test_streams(n_ticks=18000, step_ms=300_000, seed=2026)

    ticks = ticks_map[sym]
    res = inst.generate_signals_multipair(ticks, peer_m15_panel, sym)
    sigs, sl_a, tp_a = res[0], res[1], res[2]
    nz = np.where(sigs != 0)[0]

    tested = 0
    violations = 0
    details: List[str] = []
    for idx in nz[:max_signals]:
        t_cut = pd.to_datetime(int(ticks["timestamp"][idx]), unit="ms")
        t_sub = ticks[: idx + 1].copy()
        p_sub = peer_m15_panel.loc[peer_m15_panel.index <= t_cut].copy()
        r2 = inst.generate_signals_multipair(t_sub, p_sub, sym)
        tested += 1
        if (
            int(r2[0][idx]) != int(sigs[idx])
            or abs(float(r2[1][idx]) - float(sl_a[idx])) > 1e-6
            or abs(float(r2[2][idx]) - float(tp_a[idx])) > 1e-6
        ):
            violations += 1
            details.append(
                f"idx={idx} full=({sigs[idx]},{sl_a[idx]:.2f},{tp_a[idx]:.2f}) "
                f"trunc=({r2[0][idx]},{r2[1][idx]:.2f},{r2[2][idx]:.2f})"
            )

    return {
        "ok": bool(violations == 0 and (tested >= 1 if require_nonzero else True)),
        "emitted_signals": int(len(nz)),
        "tested_signals": tested,
        "violations": violations,
        "details": details,
    }


# ==============================================================================
# 7. Discovery Selection, Composite Search & Raw-Tick Holdout Evaluation
# ==============================================================================
def _sym_overlap_pct(ts_a: List[int], ts_b: List[int], tol_ms: int = 15 * 60_000) -> float:
    if not ts_a or not ts_b:
        return 0.0
    a = np.sort(np.asarray(ts_a, dtype=np.int64))
    b = np.sort(np.asarray(ts_b, dtype=np.int64))
    small, large = (a, b) if len(a) <= len(b) else (b, a)
    idx = np.searchsorted(large, small)
    matched = 0
    for i, pos in enumerate(idx):
        best_diff = tol_ms + 1
        if pos < len(large):
            best_diff = min(best_diff, abs(int(large[pos]) - int(small[i])))
        if pos > 0:
            best_diff = min(best_diff, abs(int(large[pos - 1]) - int(small[i])))
        if best_diff <= tol_ms:
            matched += 1
    return round(100.0 * float(matched) / float(len(small)), 1)


def _find_week_file(era_dir: Path, week_num: int) -> Optional[Path]:
    for pat in (f"week_{week_num:03d}.parquet", f"week_{week_num:02d}.parquet", f"week_{week_num}.parquet"):
        p = era_dir / pat
        if p.exists():
            return p
    return None


def _load_chunk_with_warmup(
    era_dir: Path,
    chunk_weeks: List[int],
    warmup_prev_weeks: int = WARMUP_PREV_WEEKS,
) -> Tuple[np.ndarray, int]:
    if not chunk_weeks:
        return np.empty(0, dtype=TICK_DTYPE), 0
    first_w = int(chunk_weeks[0])
    parts = []
    warmup_cnt = 0
    for w in range(max(1, first_w - warmup_prev_weeks), first_w):
        wp = _find_week_file(era_dir, w)
        if wp is not None:
            arr = load_ticks(wp)
            if len(arr) > 0:
                parts.append(arr)
                warmup_cnt += len(arr)
    target_cnt = 0
    for w in chunk_weeks:
        tp = _find_week_file(era_dir, int(w))
        if tp is not None:
            arr = load_ticks(tp)
            if len(arr) > 0:
                parts.append(arr)
                target_cnt += len(arr)
    if target_cnt == 0 or not parts:
        return np.empty(0, dtype=TICK_DTYPE), 0
    if len(parts) == 1:
        return parts[0], warmup_cnt
    return np.concatenate(parts), warmup_cnt


def _widen_spread(ticks: np.ndarray, mult: float) -> np.ndarray:
    out = ticks.copy()
    mid = 0.5 * (ticks["bid"] + ticks["ask"])
    half_sp = 0.5 * (ticks["ask"] - ticks["bid"]) * float(mult)
    out["bid"] = mid - half_sp
    out["ask"] = mid + half_sp
    return out


def _build_peer_week_m15_task(args: Tuple[str, str, int, str]) -> Tuple[str, int, Optional[pd.Series]]:
    sym, pq_str, week_num, _ = args
    ticks = load_ticks(Path(pq_str))
    if len(ticks) == 0:
        return sym, week_num, None
    bars = build_causal_time_bars(ticks, timeframe_min=15, pip_size=float(PIP_SIZES[sym]))
    if bars.empty:
        return sym, week_num, None
    return sym, week_num, bars["close"].astype(np.float64)


def _build_era_peer_week_cache(
    era_sub: str,
    weeks_needed: List[int],
    workers: int = 4,
) -> Dict[Tuple[str, int], pd.Series]:
    """
    Builds causal M15 close Series per `(peer, week)` strictly for `weeks_needed`
    (warmup + Holdout chunks) from `/tmp/ticks_10yr/<PEER>/<era_sub>/week_*.parquet`.
    """
    tasks: List[Tuple[str, str, int, str]] = []
    for peer in ACTIVE_14_SYMBOLS:
        p_dir = resolve_symbol_vault_dir(peer)
        if p_dir is None:
            raise FileNotFoundError(f"Cannot locate raw 10yr ticks for peer {peer}")
        era_dir = p_dir / era_sub
        for w in weeks_needed:
            wp = _find_week_file(era_dir, int(w))
            if wp is not None:
                tasks.append((peer, str(wp), int(w), era_sub))

    week_cache: Dict[Tuple[str, int], pd.Series] = {}
    n_w = min(max(1, int(workers)), os.cpu_count() or 4, 8)
    if n_w > 1 and len(tasks) > 8:
        with ProcessPoolExecutor(max_workers=n_w, mp_context=mp.get_context("spawn")) as pool:
            for sym, w_num, ser in pool.map(_build_peer_week_m15_task, tasks, chunksize=8):
                if ser is not None and not ser.empty:
                    week_cache[(sym, w_num)] = ser
    else:
        for t_arg in tasks:
            sym, w_num, ser = _build_peer_week_m15_task(t_arg)
            if ser is not None and not ser.empty:
                week_cache[(sym, w_num)] = ser
    return week_cache


def _assemble_chunk_peer_panel(
    week_cache: Dict[Tuple[str, int], pd.Series],
    chunk_weeks: List[int],
    warmup_prev_weeks: int = WARMUP_PREV_WEEKS,
) -> pd.DataFrame:
    first_w = int(chunk_weeks[0])
    req_weeks = list(range(max(1, first_w - warmup_prev_weeks), first_w)) + [int(w) for w in chunk_weeks]
    cols: Dict[str, pd.Series] = {}
    for peer in ACTIVE_14_SYMBOLS:
        parts = [week_cache[(peer, w)] for w in req_weeks if (peer, w) in week_cache]
        if parts:
            ser = pd.concat(parts).sort_index()
            if ser.index.has_duplicates:
                ser = ser[~ser.index.duplicated(keep="last")]
            cols[peer] = ser
    if not cols:
        return pd.DataFrame()
    panel = pd.DataFrame(cols).sort_index().ffill()
    idx = pd.to_datetime(panel.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    panel.index = idx.as_unit("ms")
    return panel


def evaluate_finalists_raw_holdout_multipair(
    symbol: str,
    finalists: List[Dict[str, Any]],
    era_peer_caches: Optional[Dict[str, Dict[Tuple[str, int], pd.Series]]] = None,
    workers: int = 4,
    target_risk_usd: float = 78.0,
) -> None:
    """
    Runs blind raw-tick Holdout on `era_2015_2019` W81..180 and `era_2021_2026` W101..200
    in 20-week chunks + 4 warmup weeks at 1.0x (`0.20p` slip) and 1.30x (`0.35p` slip),
    enforcing `run_matching_loop(..., enforce_subsequent_tick=True)` and grading via
    `grade_dual_era_viability(..., stage='HOLDOUT')`.
    """
    if not finalists:
        return
    sym = symbol.upper()
    sym_dir = resolve_symbol_vault_dir(sym)
    if sym_dir is None:
        raise FileNotFoundError(f"Cannot locate raw 10yr ticks for {sym}")

    ps = float(PIP_SIZES[sym])
    pip_val = float(PIP_VALUES_USD.get(sym, 10.0))
    comm_p, _ = get_friction_pips(sym)

    compiled_insts: List[Tuple[Dict[str, Any], Any]] = []
    for f in finalists:
        cid = str(f["candidate_id"])
        ns: Dict[str, Any] = {"__name__": f"holdout_{cid}", "__file__": str(ROOT_DIR / "v5.0" / f"{cid}.py")}
        exec(compile(f["code_str"], f"<{cid}>", "exec"), ns)
        inst = ns["Strategy"](symbol=sym, asset=sym, pip_size=ps)
        compiled_insts.append((f, inst))

    era_specs = (
        ("holdout_15_19", "era_2015_2019", list(range(81, 181))),
        ("holdout_21_26", "era_2021_2026", list(range(101, 201))),
    )
    for era_key, era_sub, weeks in era_specs:
        era_dir = sym_dir / era_sub
        req_all_weeks = sorted({
            w
            for ch in [weeks[i : i + HOLDOUT_CHUNK_WEEKS] for i in range(0, len(weeks), HOLDOUT_CHUNK_WEEKS)]
            for w in (list(range(max(1, ch[0] - WARMUP_PREV_WEEKS), ch[0])) + ch)
        })
        if era_peer_caches is not None and era_sub in era_peer_caches:
            week_cache = era_peer_caches[era_sub]
        else:
            week_cache = _build_era_peer_week_cache(era_sub, req_all_weeks, workers=workers)
            if era_peer_caches is not None:
                era_peer_caches[era_sub] = week_cache

        agg: Dict[str, Dict[str, Any]] = {
            f["candidate_id"]: {
                "p_base": [], "ts_base": [], "ex_base": [], "sl_base": [],
                "p_st": [], "ex_st": [], "sl_st": [],
                "t_risk": float(target_risk_usd), "min_lot": 0.04, "max_lot": 0.50,
            }
            for f in finalists
        }

        chunks = [weeks[i : i + HOLDOUT_CHUNK_WEEKS] for i in range(0, len(weeks), HOLDOUT_CHUNK_WEEKS)]
        for ch in chunks:
            ticks, w_cnt = _load_chunk_with_warmup(era_dir, ch, warmup_prev_weeks=WARMUP_PREV_WEEKS)
            if len(ticks) <= 500 or len(ticks) <= w_cnt:
                continue
            ticks_st = _widen_spread(ticks, 1.30)
            min_entry_ts = int(ticks["timestamp"][w_cnt]) if 0 < w_cnt < len(ticks) else 0
            peer_panel = _assemble_chunk_peer_panel(week_cache, ch, warmup_prev_weeks=WARMUP_PREV_WEEKS)

            for f, inst in compiled_insts:
                cid = str(f["candidate_id"])
                sigs, sl_a, tp_a = inst.generate_signals_multipair(ticks, peer_panel, sym)
                if np.any(sigs != 0):
                    tr = run_matching_loop(
                        ticks=ticks, signals=sigs, pip_size=ps, sl_pips=sl_a, tp_pips=tp_a,
                        use_slippage=True, close_at_end=True, commission_pips=comm_p,
                        entry_slippage_pips=0.20, min_entry_timestamp=min_entry_ts,
                        enforce_subsequent_tick=True,
                    )
                    if len(tr) > 0:
                        agg[cid]["p_base"].extend(tr["pips"].astype(np.float64).tolist())
                        agg[cid]["ts_base"].extend(tr["entry_time"].astype(np.int64).tolist())
                        agg[cid]["ex_base"].extend(tr["exit_time"].astype(np.int64).tolist())
                        sig_mask = (sigs == 1) | (sigs == -1)
                        sl_by_ts = dict(zip(ticks["timestamp"][sig_mask].tolist(), sl_a[sig_mask].tolist()))
                        agg[cid]["sl_base"].extend([float(sl_by_ts.get(int(st), 30.0)) for st in tr["signal_time"]])

                sigs_st, sl_st, tp_st = inst.generate_signals_multipair(ticks_st, peer_panel, sym)
                if np.any(sigs_st != 0):
                    tr_st = run_matching_loop(
                        ticks=ticks_st, signals=sigs_st, pip_size=ps, sl_pips=sl_st, tp_pips=tp_st,
                        use_slippage=True, close_at_end=True, commission_pips=comm_p,
                        entry_slippage_pips=0.35, min_entry_timestamp=min_entry_ts,
                        enforce_subsequent_tick=True,
                    )
                    if len(tr_st) > 0:
                        agg[cid]["p_st"].extend(tr_st["pips"].astype(np.float64).tolist())
                        agg[cid]["ex_st"].extend(tr_st["exit_time"].astype(np.int64).tolist())
                        sig_mask_st = (sigs_st == 1) | (sigs_st == -1)
                        sl_by_ts_st = dict(zip(ticks_st["timestamp"][sig_mask_st].tolist(), sl_st[sig_mask_st].tolist()))
                        agg[cid]["sl_st"].extend([float(sl_by_ts_st.get(int(st), 30.0)) for st in tr_st["signal_time"]])

        yrs = len(weeks) / 52.0
        for f in finalists:
            cid = str(f["candidate_id"])
            rec = agg[cid]
            p_arr = np.asarray(rec["p_base"], dtype=np.float64)
            st_arr = np.asarray(rec["p_st"], dtype=np.float64)
            sl_arr = np.asarray(rec["sl_base"], dtype=np.float64)
            sl_st_arr = np.asarray(rec["sl_st"], dtype=np.float64)
            t_risk = float(rec["t_risk"])
            min_l, max_l = float(rec["min_lot"]), float(rec["max_lot"])

            f[era_key] = compute_account_metrics(
                p_arr, sym, years=yrs, entry_sl_pips=sl_arr,
                target_risk_usd=t_risk, min_lot=min_l, max_lot=max_l,
            )
            f[f"{era_key}_stress"] = compute_account_metrics(
                st_arr, sym, years=yrs, entry_sl_pips=sl_st_arr,
                target_risk_usd=t_risk, min_lot=min_l, max_lot=max_l,
            )
            lots_b = np.round(np.clip(t_risk / (np.maximum(sl_arr, 5.0) * pip_val), min_l, max_l), 2) if len(p_arr) > 0 else np.empty(0)
            lots_s = np.round(np.clip(t_risk / (np.maximum(sl_st_arr, 5.0) * pip_val), min_l, max_l), 2) if len(st_arr) > 0 else np.empty(0)
            ret_pct = (p_arr * lots_b * pip_val) / 100.0 if len(p_arr) > 0 else np.empty(0)
            st_ret_pct = (st_arr * lots_s * pip_val) / 100.0 if len(st_arr) > 0 else np.empty(0)
            f[f"{era_key}_ts"] = sorted(int(x) for x in rec["ts_base"])
            f[f"{era_key}_tr"] = [[int(ts_x), round(float(r), 4)] for ts_x, r in sorted(zip(rec["ex_base"], ret_pct.tolist()))]
            f[f"{era_key}_stress_tr"] = [[int(ts_x), round(float(r), 4)] for ts_x, r in sorted(zip(rec["ex_st"], st_ret_pct.tolist()))]

    for f in finalists:
        h_tier, h_viab = grade_dual_era_viability(
            f["holdout_15_19"], f["holdout_21_26"],
            f["holdout_15_19_stress"], f["holdout_21_26_stress"],
            stage="HOLDOUT",
        )
        f["holdout_tier"] = h_tier
        f["holdout_viability"] = h_viab


def _select_standalone_finalists(
    sym: str,
    disc_survivors: List[Dict[str, Any]],
    existing_seeds: Dict[str, List[Dict[str, Any]]],
    max_standalone: int,
    smoke_ticks_map: Dict[str, np.ndarray],
    smoke_panel: pd.DataFrame,
    per_fam_cap: int = 2,
) -> List[Dict[str, Any]]:
    if max_standalone <= 0 or not disc_survivors:
        return []
    finalists: List[Dict[str, Any]] = []
    per_fam_cnt: Dict[str, int] = {}
    picked: set = set()
    rejected: set = set()

    for enforce_cap in (True, False):
        if len(finalists) >= max_standalone:
            break
        for idx, cand in enumerate(disc_survivors):
            if idx in picked or idx in rejected:
                continue
            fk = str(cand["family"]).upper()
            if enforce_cap and per_fam_cnt.get(fk, 0) >= per_fam_cap:
                continue
            ov_ex, _ = max_same_symbol_seed_overlap_pct(sym, cand.get("disc_ts", []), existing_seeds, tol_ms=15 * 60_000)
            if ov_ex >= 42.0:
                rejected.add(idx)
                continue
            if any(_sym_overlap_pct(cand["disc_ts"], sel["disc_ts"]) >= 35.0 for sel in finalists):
                rejected.add(idx)
                continue
            code_str = render_multipair_strategy(cand)
            smoke = smoke_test_multipair_strategy(code_str, sym, ticks_map=smoke_ticks_map, peer_m15_panel=smoke_panel)
            if not smoke["ok"]:
                print(f"  [GATE-0 FAIL] {cand['candidate_id']} smoke={smoke}", flush=True)
                rejected.add(idx)
                continue
            cand["code_str"] = code_str
            cand["smoke"] = smoke
            finalists.append(cand)
            picked.add(idx)
            per_fam_cnt[fk] = per_fam_cnt.get(fk, 0) + 1
            if len(finalists) >= max_standalone:
                break
    return finalists


def _build_orthogonal_comp_pool(
    strict_survivors: Sequence[Dict[str, Any]],
    all_diag: Sequence[Dict[str, Any]],
    max_orth: int = 28,
    overlap_pct: float = 25.0,
) -> List[Dict[str, Any]]:
    """
    Builds an orthogonal (`<_sym_overlap_pct < overlap_pct`) component pool of up to
    `max_orth` entries for `2X/3X` M15 composition, preserving any formal survivors and
    admitting `diag_score`-ranked candidates with positive returns in BOTH Discovery eras
    (`disc_15_19["net"] > 0` and `disc_21_26["net"] > 0`) when `< 8` strict survivors exist.
    """
    by_id: Dict[str, Dict[str, Any]] = {}
    for c in list(strict_survivors) + list(all_diag):
        cid = str(c.get("candidate_id", ""))
        ts = c.get("disc_ts")
        if not cid or not ts:
            continue
        is_surv = c.get("disc_tier", "REJECTED") != "REJECTED"
        both_pos = (
            float(c.get("disc_15_19", {}).get("net", 0.0)) > 0.0
            and float(c.get("disc_21_26", {}).get("net", 0.0)) > 0.0
        )
        if not (is_surv or both_pos):
            continue
        if cid not in by_id:
            by_id[cid] = c

    ranked = sorted(
        by_id.values(),
        key=lambda x: (
            2 if x.get("disc_tier") in ("STRICT_DISC", "HIGH_FREQ_DISC") else (1 if x.get("disc_tier", "REJECTED") != "REJECTED" else 0),
            float(x.get("diag_score", 0.0)),
            float(x.get("disc_score", 0.0)),
            float(x.get("disc_15_19", {}).get("net", 0.0)) + float(x.get("disc_21_26", {}).get("net", 0.0)),
        ),
        reverse=True,
    )
    out: List[Dict[str, Any]] = []
    for c in ranked:
        if any(_sym_overlap_pct(c["disc_ts"], sel["disc_ts"]) >= overlap_pct for sel in out):
            continue
        out.append(c)
        if len(out) >= max_orth:
            break
    return out


def _run_multipair_composite_search(
    sym: str,
    m15_segments: List[Dict[str, Any]],
    seg_tf_ind_maps: List[Dict[int, Tuple[Dict[str, Any], Dict[str, Any]]]],
    candidate_pool: List[Dict[str, Any]],
    max_sp: float,
    target_risk_usd: float,
    max_composite: int,
    existing_seeds: Dict[str, List[Dict[str, Any]]],
    standalone_finalists: List[Dict[str, Any]],
    smoke_ticks_map: Dict[str, np.ndarray],
    smoke_panel: pd.DataFrame,
    enable_trail: bool = True,
    cid_prefix: str = "RVCOMP",
    comp_overlap_pct: float = 20.0,
    max_comp_pool: int = 24,
) -> Tuple[List[Dict[str, Any]], int, int]:
    """Runs 2X & 3X single-position M15 composite search over orthogonal RV_* components."""
    if max_composite <= 0:
        return [], 0, 0
    sorted_pool = sorted(
        candidate_pool,
        key=lambda x: (
            2 if x.get("disc_tier") in ("STRICT_DISC", "HIGH_FREQ_DISC") else (1 if x.get("disc_tier", "REJECTED") != "REJECTED" else 0),
            float(x.get("disc_score", 0.0)),
            float(x.get("diag_score", 0.0)),
            float(x.get("disc_15_19", {}).get("net", 0.0)) + float(x.get("disc_21_26", {}).get("net", 0.0)),
        ),
        reverse=True,
    )
    comps: List[Dict[str, Any]] = []
    for c in sorted_pool:
        if "disc_ts" not in c or not c["disc_ts"]:
            continue
        if any(_sym_overlap_pct(c["disc_ts"], sel["disc_ts"]) >= comp_overlap_pct for sel in comps):
            continue
        comps.append(c)
        if len(comps) >= max_comp_pool:
            break

    if len(comps) < 2:
        return [], 0, 0

    comp_seg_arrays = [
        [
            build_multipair_m15_component_arrays(m15_segments[si], c, max_sp, seg_tf_ind_maps[si])
            for si in range(len(m15_segments))
        ]
        for c in comps
    ]
    n_c = len(comps)
    pair_ok = [[False] * n_c for _ in range(n_c)]
    for i in range(n_c):
        for j in range(i + 1, n_c):
            if _sym_overlap_pct(comps[i]["disc_ts"], comps[j]["disc_ts"]) < comp_overlap_pct:
                pair_ok[i][j] = pair_ok[j][i] = True

    def _eval_tuple(idxs: Tuple[int, ...]) -> Dict[str, Any]:
        sub_specs = [comps[i] for i in idxs]
        seg_sigs = [
            compute_multipair_composite_m15_signals(
                m15_segments[si],
                sub_specs,
                max_sp,
                tf_ind_map=seg_tf_ind_maps[si],
                precomp_list=[comp_seg_arrays[i][si] for i in idxs],
                enable_trail=enable_trail,
            )
            for si in range(len(m15_segments))
        ]
        ev = evaluate_ta_candidate(
            m15_segments, seg_sigs, max_spread=max_sp, rollover_flat=-1, target_risk_usd=target_risk_usd
        )
        cid = f"{sym}_{cid_prefix}_{len(idxs)}X_" + "_".join(f"{comps[i]['family']}M{comps[i]['tf']}" for i in idxs)
        return {
            "candidate_id": cid[:64],
            "symbol": sym,
            "family": "RV_COMP",
            "family_name": "MULTIPAIR_SINGLE_POS_COMPOSITE" if enable_trail else "MULTIPAIR_SINGLE_POS_COMPOSITE_NOTRAIL",
            "tf": 15,
            "idxs": list(idxs),
            "components": [
                {"candidate_id": comps[i]["candidate_id"], "family": comps[i]["family"], "tf": comps[i]["tf"], "params": comps[i]["params"]}
                for i in idxs
            ],
            "enable_trail": bool(enable_trail),
            "max_spread": max_sp,
            "sizing_mode": "atr_norm",
            "target_risk_usd": float(target_risk_usd),
            "disc_tier": ev["tier"],
            "disc_score": ev["score"],
            "diag_score": ev["diag_score"],
            "disc_viability": ev["viability"],
            "disc_15_19": ev["seg_a"],
            "disc_21_26": ev["seg_b"],
            "disc_combined": ev["combined"],
            "disc_ts": ev["trade_ts"],
        }

    evaluated: List[Dict[str, Any]] = []
    for i in range(n_c):
        for j in range(i + 1, n_c):
            if pair_ok[i][j]:
                evaluated.append(_eval_tuple((i, j)))

    evaluated.sort(key=lambda x: (1 if x["disc_tier"] != "REJECTED" else 0, x["disc_score"], x["diag_score"]), reverse=True)
    top_2x = [tuple(e["idxs"]) for e in evaluated[:20]]
    seen = set(top_2x)
    for a, b in top_2x:
        for k in range(n_c):
            if k in (a, b) or not (pair_ok[a][k] and pair_ok[b][k]):
                continue
            tup = tuple(sorted((a, b, k)))
            if tup not in seen:
                seen.add(tup)
                evaluated.append(_eval_tuple(tup))

    comp_survivors = [e for e in evaluated if e["disc_tier"] != "REJECTED"]
    comp_survivors.sort(
        key=lambda x: (2 if x["disc_tier"] in ("STRICT_DISC", "HIGH_FREQ_DISC") else 1, x["disc_score"], x["diag_score"]),
        reverse=True,
    )

    comp_finalists: List[Dict[str, Any]] = []
    prior_ts = [s["disc_ts"] for s in standalone_finalists]
    for cand in comp_survivors:
        if len(comp_finalists) >= max_composite:
            break
        ov_ex, _ = max_same_symbol_seed_overlap_pct(sym, cand["disc_ts"], existing_seeds, tol_ms=15 * 60_000)
        if ov_ex >= 42.0:
            continue
        if any(_sym_overlap_pct(cand["disc_ts"], pts) >= 35.0 for pts in prior_ts):
            continue
        code_str = render_multipair_strategy(cand)
        smoke = smoke_test_multipair_strategy(code_str, sym, ticks_map=smoke_ticks_map, peer_m15_panel=smoke_panel)
        if not smoke["ok"]:
            print(f"  [COMP GATE-0 FAIL] {cand['candidate_id']} smoke={smoke}", flush=True)
            continue
        cand["code_str"] = code_str
        cand["smoke"] = smoke
        comp_finalists.append(cand)
        prior_ts.append(cand["disc_ts"])

    return comp_finalists, len(evaluated), len(comp_survivors)


def _evaluate_family_discovery(
    sym: str,
    fam_u: str,
    tfs: Sequence[int],
    seg_tf_ind_maps: List[Dict[int, Tuple[Dict[str, Any], Dict[str, Any]]]],
    max_sp: float,
    target_risk_usd: float,
    refine_hope: bool = True,
    log_prefix: str = "DISC",
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], int, int, int, int]:
    """Runs Discovery grid + optional Hope Refiner for one `RV_*` family across `tfs`."""
    grid = build_rv_family_grid(fam_u)
    if not grid:
        return [], [], 0, 0, 0, 0

    tested_configs = 0
    hope_seeds_total = 0
    refined_survivors_count = 0
    fam_diag: List[Dict[str, Any]] = []
    fam_survivors: List[Dict[str, Any]] = []

    for tf_min in tfs:
        tf_i = int(tf_min)
        segments = [seg_tf_ind_maps[si][tf_i][0] for si in range(4)]
        inds = [seg_tf_ind_maps[si][tf_i][1] for si in range(4)]
        tf_hits = 0

        for gi, base_p in enumerate(grid):
            params = dict(base_p)
            params["sizing_mode"] = "atr_norm"
            params["target_risk_usd"] = float(target_risk_usd)
            tested_configs += 1
            seg_sigs = []
            tot_cnt = 0
            for ind in inds:
                s, sl_a, tp_a, cnt = compute_rv_signals(fam_u, ind, params, max_sp)
                seg_sigs.append((s, sl_a, tp_a))
                tot_cnt += cnt
            if tot_cnt < 40:
                continue
            ev = evaluate_ta_candidate(
                segments, seg_sigs, max_spread=max_sp,
                rollover_flat=int(params.get("roll_flat", -1)),
                target_risk_usd=float(target_risk_usd),
            )
            rec: Dict[str, Any] = {
                "candidate_id": f"{sym}_{fam_u}_M{tf_i}_{gi:04d}",
                "symbol": sym,
                "family": fam_u,
                "family_name": RV_FAMILY_NAMES.get(fam_u, fam_u),
                "tf": tf_i,
                "params": params,
                "max_spread": max_sp,
                "sizing_mode": "atr_norm",
                "target_risk_usd": float(target_risk_usd),
                "disc_tier": ev["tier"],
                "disc_score": ev["score"],
                "diag_score": ev["diag_score"],
                "disc_viability": ev["viability"],
                "disc_15_19": ev["seg_a"],
                "disc_21_26": ev["seg_b"],
                "disc_combined": ev["combined"],
            }
            if ev["tier"] != "REJECTED" or (ev["seg_a"]["net"] > 0.0 and ev["seg_b"]["net"] > 0.0):
                rec["disc_ts"] = ev["trade_ts"]
            fam_diag.append(rec)
            if ev["tier"] != "REJECTED":
                tf_hits += 1
                rec_s = dict(rec)
                rec_s["disc_ts"] = ev["trade_ts"]
                fam_survivors.append(rec_s)
        print(f"  [{log_prefix} {sym} {fam_u} M{tf_i}] grid={len(grid)} surv={tf_hits}", flush=True)

    if refine_hope:
        hope_cands = [
            d for d in fam_diag
            if d["disc_15_19"]["net"] > 0.0 and d["disc_21_26"]["net"] > 0.0
            and min(d["disc_15_19"]["pf"], d["disc_21_26"]["pf"]) >= 1.04
            and d["disc_combined"]["trades"] >= 40
        ]
        hope_cands.sort(key=lambda x: (1 if x["disc_tier"] != "REJECTED" else 0, x["diag_score"]), reverse=True)
        hope_seeds = hope_cands[:2]
        hope_seeds_total += len(hope_seeds)
        ref_exits = (
            ("be_ratchet", 1.5, 3.2, 28, -1),
            ("chandelier_22", 1.8, 4.4, 38, -1),
            ("ind_exit", 1.6, 3.6, 32, -1),
        )
        for hs in hope_seeds:
            tf_i = int(hs["tf"])
            segments = [seg_tf_ind_maps[si][tf_i][0] for si in range(4)]
            inds = [seg_tf_ind_maps[si][tf_i][1] for si in range(4)]
            ri = 0
            for eref in ("candle_confirm", "prime_lon_ny", "no_runaway_adx", "fri_cutoff_13"):
                for ex_m, sl_m, tp_m, mh, rf in ref_exits:
                    ri += 1
                    tested_configs += 1
                    rp = dict(hs["params"])
                    rp.update({
                        "entry_ref": eref, "exit_mode": ex_m, "sl_m": sl_m,
                        "tp_m": tp_m, "max_hold": mh, "roll_flat": rf,
                        "sizing_mode": "atr_norm", "target_risk_usd": float(target_risk_usd),
                    })
                    seg_sigs = []
                    tot_cnt = 0
                    for ind in inds:
                        s, sl_a, tp_a, cnt = compute_rv_signals(fam_u, ind, rp, max_sp)
                        seg_sigs.append((s, sl_a, tp_a))
                        tot_cnt += cnt
                    if tot_cnt < 38:
                        continue
                    ev = evaluate_ta_candidate(segments, seg_sigs, max_spread=max_sp, rollover_flat=rf, target_risk_usd=float(target_risk_usd))
                    rec = {
                        "candidate_id": f"{sym}_{fam_u}_M{tf_i}_REF{ri:02d}",
                        "symbol": sym, "family": fam_u, "family_name": RV_FAMILY_NAMES.get(fam_u, fam_u),
                        "tf": tf_i, "params": rp, "max_spread": max_sp,
                        "sizing_mode": "atr_norm", "target_risk_usd": float(target_risk_usd),
                        "disc_tier": ev["tier"], "disc_score": ev["score"], "diag_score": ev["diag_score"],
                        "disc_viability": ev["viability"], "disc_15_19": ev["seg_a"],
                        "disc_21_26": ev["seg_b"], "disc_combined": ev["combined"],
                    }
                    if ev["tier"] != "REJECTED" or (ev["seg_a"]["net"] > 0.0 and ev["seg_b"]["net"] > 0.0):
                        rec["disc_ts"] = ev["trade_ts"]
                    fam_diag.append(rec)
                    if ev["tier"] != "REJECTED":
                        refined_survivors_count += 1
                        rec_s = dict(rec)
                        rec_s["disc_ts"] = ev["trade_ts"]
                        fam_survivors.append(rec_s)

    return fam_diag, fam_survivors, len(grid), tested_configs, hope_seeds_total, refined_survivors_count


def run_symbol_plan1(
    sym: str,
    seg_panels: Dict[int, Dict[str, pd.DataFrame]],
    families: Optional[Sequence[str]] = None,
    tfs: Optional[Sequence[int]] = None,
    wave: str = "wave1",
    target_risk_usd: float = 78.0,
    max_standalone: int = 10,
    max_composite: int = 8,
    workers: int = 4,
    out_dir: Path = Path("/kaggle/working"),
    peer_tf_cache: Optional[Dict[Tuple[int, int, str], pd.Series]] = None,
    era_peer_caches: Optional[Dict[str, Dict[Tuple[str, int], pd.Series]]] = None,
    existing_seeds: Optional[Dict[str, List[Dict[str, Any]]]] = None,
    smoke_streams: Optional[Tuple[Dict[str, np.ndarray], pd.DataFrame]] = None,
    skip_holdout: bool = False,
    extra_comp_families: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Runs full Plan 1 (Wave 1 or Wave 2) Discovery + Composite + Gate-0 + Raw Holdout pipeline for 1 symbol."""
    t0 = time.time()
    sym = sym.upper()
    if sym in EXCLUDED_SYMBOLS or sym not in ACTIVE_14_SYMBOLS:
        raise ValueError(f"Unsupported or excluded target symbol: {sym}")

    wave_l = str(wave).strip().lower()
    if wave_l not in ("wave1", "wave2"):
        raise ValueError(f"Unsupported wave: {wave!r} (expected 'wave1' or 'wave2')")

    active_families = list(families) if families else list(WAVE2_FAMILIES if wave_l == "wave2" else WAVE1_FAMILIES)
    active_tfs = [int(x) for x in tfs] if tfs else list(WAVE2_TFS if wave_l == "wave2" else DEFAULT_TFS)
    if extra_comp_families is not None:
        pool_extra = [f.upper() for f in extra_comp_families if f.upper() not in set(active_families)]
    elif wave_l == "wave2":
        pool_extra = [f for f in WAVE1_FAMILIES if f not in set(active_families)]
    else:
        pool_extra = []

    accel_type, accel_name = _detect_accelerator()
    max_sp = float(DEFAULT_SPREAD_LIMITS.get(sym, 2.5))
    print(
        f"[PLAN1 {wave_l.upper()} START] {sym} | fams={active_families} | extra_comp={pool_extra} | "
        f"TFs={active_tfs} | risk=${target_risk_usd} | {accel_type}",
        flush=True,
    )

    m15_segments: List[Dict[str, Any]] = [
        _build_segment_context(seg_panels[si][sym], symbol=sym, tf_min=15, seg_id=si, base_tf=15)
        for si in range(4)
    ]
    seg_tf_ind_maps: List[Dict[int, Tuple[Dict[str, Any], Dict[str, Any]]]] = [{} for _ in range(4)]
    for tf_min in active_tfs:
        for si in range(4):
            seg_tf_ind_maps[si][tf_min] = build_multipair_segment_context(
                seg_panels[si], sym, tf_min=tf_min, seg_id=si, peer_tf_cache=peer_tf_cache
            )

    tested_configs = 0
    hope_seeds_total = 0
    refined_survivors_count = 0
    diag_pool: List[Dict[str, Any]] = []
    disc_survivors: List[Dict[str, Any]] = []
    grid_sizes: List[int] = []

    for fam in active_families:
        fam_u = fam.upper()
        f_diag, f_surv, g_sz, tc, hs, rs = _evaluate_family_discovery(
            sym, fam_u, active_tfs, seg_tf_ind_maps, max_sp, float(target_risk_usd), refine_hope=True, log_prefix="DISC"
        )
        if g_sz > 0:
            grid_sizes.append(g_sz)
        tested_configs += tc
        hope_seeds_total += hs
        refined_survivors_count += rs
        diag_pool.extend(f_diag)
        disc_survivors.extend(f_surv)

    extra_pool_survivors: List[Dict[str, Any]] = []
    extra_pool_diag: List[Dict[str, Any]] = []
    for fam in pool_extra:
        fam_u = fam.upper()
        f_diag, f_surv, _, tc, _, _ = _evaluate_family_discovery(
            sym, fam_u, active_tfs, seg_tf_ind_maps, max_sp, float(target_risk_usd), refine_hope=False, log_prefix="POOL"
        )
        tested_configs += tc
        extra_pool_diag.extend(f_diag)
        extra_pool_survivors.extend(f_surv)

    if smoke_streams is None:
        smoke_ticks_map, smoke_panel = synthesize_14pair_test_streams(n_ticks=18000, step_ms=300_000, seed=2026)
    else:
        smoke_ticks_map, smoke_panel = smoke_streams

    seeds = existing_seeds if existing_seeds is not None else load_existing_fleet_seeds()
    disc_survivors.sort(key=lambda x: x["disc_score"], reverse=True)
    standalone_finalists = _select_standalone_finalists(
        sym, disc_survivors, seeds, max_standalone, smoke_ticks_map, smoke_panel, per_fam_cap=2
    )

    all_surv_pool = disc_survivors + extra_pool_survivors
    strict_surv_cnt = sum(1 for d in all_surv_pool if d.get("disc_tier") in ("STRICT_DISC", "HIGH_FREQ_DISC"))
    if strict_surv_cnt < 8:
        comp_overlap_pct = 25.0
        max_comp_pool = 28
        comp_pool = _build_orthogonal_comp_pool(
            all_surv_pool, diag_pool + extra_pool_diag, max_orth=28, overlap_pct=25.0
        )
    else:
        comp_overlap_pct = 20.0
        max_comp_pool = 24
        comp_pool = all_surv_pool

    if wave_l == "wave2":
        q_trail = max(1, max_composite // 2)
        comp_trail, ct_tr, cs_tr = _run_multipair_composite_search(
            sym, m15_segments, seg_tf_ind_maps, comp_pool, max_sp,
            float(target_risk_usd), q_trail, seeds, standalone_finalists,
            smoke_ticks_map, smoke_panel, enable_trail=True, cid_prefix="RVW2_TRAIL",
            comp_overlap_pct=comp_overlap_pct, max_comp_pool=max_comp_pool,
        )
        q_notrail = max(0, max_composite - len(comp_trail))
        comp_notrail, ct_nt, cs_nt = _run_multipair_composite_search(
            sym, m15_segments, seg_tf_ind_maps, comp_pool, max_sp,
            float(target_risk_usd), q_notrail, seeds, standalone_finalists + comp_trail,
            smoke_ticks_map, smoke_panel, enable_trail=False, cid_prefix="RVW2_NOTRAIL",
            comp_overlap_pct=comp_overlap_pct, max_comp_pool=max_comp_pool,
        )
        comp_finalists = comp_trail + comp_notrail
        comp_tested = ct_tr + ct_nt
        comp_surv = cs_tr + cs_nt
    else:
        comp_finalists, comp_tested, comp_surv = _run_multipair_composite_search(
            sym, m15_segments, seg_tf_ind_maps, comp_pool, max_sp,
            float(target_risk_usd), max_composite, seeds, standalone_finalists,
            smoke_ticks_map, smoke_panel, enable_trail=True, cid_prefix="RVCOMP",
            comp_overlap_pct=comp_overlap_pct, max_comp_pool=max_comp_pool,
        )

    finalists = standalone_finalists + comp_finalists
    print(
        f"[PLAN1 {wave_l.upper()} HOLDOUT] {sym} | tested={tested_configs} disc_surv={len(disc_survivors)} "
        f"pool_surv={len(all_surv_pool)} comp_surv={comp_surv}/{comp_tested} | gate0_finalists={len(finalists)} "
        f"(standalone={len(standalone_finalists)}, comp={len(comp_finalists)})",
        flush=True,
    )

    if not skip_holdout and finalists:
        evaluate_finalists_raw_holdout_multipair(
            sym, finalists, era_peer_caches=era_peer_caches,
            workers=workers, target_risk_usd=float(target_risk_usd),
        )

    certified = [f for f in finalists if f.get("holdout_tier") in CERTIFIED_TIERS]
    for f in finalists:
        if f.get("holdout_tier") not in CERTIFIED_TIERS:
            f.pop("code_str", None)
            for tk in ("holdout_15_19_tr", "holdout_21_26_tr", "holdout_15_19_stress_tr", "holdout_21_26_stress_tr"):
                f.pop(tk, None)

    diag_pool.sort(key=lambda x: (1 if x.get("disc_tier", "REJECTED") != "REJECTED" else 0, x["diag_score"]), reverse=True)
    top_diag = [{k: v for k, v in d.items() if k != "disc_ts"} for d in diag_pool[:5]]
    top_pos_comps: List[Dict[str, Any]] = []
    for d in diag_pool:
        if "disc_ts" not in d:
            continue
        if any(_sym_overlap_pct(d["disc_ts"], sel["disc_ts"]) >= 22.0 for sel in top_pos_comps):
            continue
        top_pos_comps.append(d)
        if len(top_pos_comps) >= 12:
            break

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rep_fname = f"{sym.lower()}_plan1_w2_rv_report.json" if wave_l == "wave2" else f"{sym.lower()}_plan1_rv_report.json"
    out_path = out_dir / rep_fname
    report = {
        "symbol": sym,
        "wave": wave_l,
        "family": "PLAN1_W2_RV" if wave_l == "wave2" else "PLAN1_RV",
        "family_name": "MULTIPAIR_W2_PCA_KALMAN_FIX_DISP" if wave_l == "wave2" else "MULTIPAIR_RV_STRENGTH_BASKET_LEADLAG",
        "accel_type": accel_type,
        "accel_name": accel_name,
        "host_cpus": os.cpu_count() or 4,
        "grid_size_per_tf": int(sum(grid_sizes)),
        "tested_configs": tested_configs,
        "hope_seeds_count": hope_seeds_total,
        "refined_survivors_count": refined_survivors_count,
        "disc_survivors_count": len(disc_survivors),
        "composite_tested_count": comp_tested,
        "composite_survivors_count": comp_surv,
        "holdout_finalists_count": len(finalists),
        "certified_count": len(certified),
        "elapsed_s": round(time.time() - t0, 1),
        "top_disc_diagnostic": top_diag,
        "top_positive_components": top_pos_comps,
        "backfill_fleet_tr": {},
        "finalists": finalists,
    }
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[PLAN1 {wave_l.upper()} DONE] {sym} | certified={len(certified)}/{len(finalists)} | elapsed={report['elapsed_s']}s | saved={out_path}", flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Plan 1 Multi-Pair Relative Value Miner & Holdout Certifier.")
    parser.add_argument("--symbols", default=",".join(ACTIVE_14_SYMBOLS), help="Comma-separated target symbols (USDJPY excluded)")
    parser.add_argument("--wave", default="wave1", choices=("wave1", "wave2"), help="wave1=RV_01..RV_06, wave2=RV_07..RV_12 + RV_01..RV_12 trail/notrail composites")
    parser.add_argument("--families", default="", help="Optional comma-separated family override")
    parser.add_argument("--timeframes", default="", help="Optional comma-separated TF override (default 60,120,240 for wave1; 60,120,180,240 for wave2)")
    parser.add_argument("--target-risk-usd", type=float, default=78.0)
    parser.add_argument("--max-standalone-finalists", type=int, default=10)
    parser.add_argument("--max-composite-finalists", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out-dir", default="/kaggle/working")
    parser.add_argument("--disc-m15-dir", default="")
    parser.add_argument("--skip-holdout", action="store_true")
    args = parser.parse_args()

    symbols = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
    for s in symbols:
        if s in EXCLUDED_SYMBOLS:
            raise ValueError(f"Forbidden symbol in --symbols: {s}")
    wave_l = str(args.wave).strip().lower()
    families = [f.strip().upper() for f in args.families.split(",") if f.strip()] if args.families.strip() else None
    tfs = [int(x.strip()) for x in args.timeframes.split(",") if x.strip()] if args.timeframes.strip() else None

    disc_dir = Path(args.disc_m15_dir) if args.disc_m15_dir.strip() else None
    seg_panels = load_multipair_discovery_segments(disc_dir)
    peer_tf_cache: Dict[Tuple[int, int, str], pd.Series] = {}
    era_peer_caches: Dict[str, Dict[Tuple[str, int], pd.Series]] = {}
    existing_seeds = load_existing_fleet_seeds()
    smoke_streams = synthesize_14pair_test_streams(n_ticks=12000, step_ms=300_000, seed=2026)

    for sym in symbols:
        run_symbol_plan1(
            sym=sym,
            seg_panels=seg_panels,
            families=families,
            tfs=tfs,
            wave=wave_l,
            target_risk_usd=float(args.target_risk_usd),
            max_standalone=int(args.max_standalone_finalists),
            max_composite=int(args.max_composite_finalists),
            workers=int(args.workers),
            out_dir=Path(args.out_dir),
            peer_tf_cache=peer_tf_cache,
            era_peer_caches=era_peer_caches,
            existing_seeds=existing_seeds,
            smoke_streams=smoke_streams,
            skip_holdout=bool(args.skip_holdout),
        )


if __name__ == "__main__":
    main()
