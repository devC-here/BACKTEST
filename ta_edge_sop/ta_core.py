#!/usr/bin/env python3
"""
Shared Strictly-Causal Technical Analysis Core Engine (`ta_edge_sop/ta_core.py`).
================================================================================
Designed for the centered 100 / 100 / 100 dataset split:
  - Discovery : Weeks 1..100 (SegA) + Weeks 201..300 (SegB)  [200 weeks, 66.67%]
  - Holdout   : Weeks 101..200 (QUARANTINED — NEVER READ HERE) [100 weeks, 33.33%]

Enforces:
  1. Segment-isolated multi-TF loading (`SegA` and `SegB` processed separately so
     indicators never bridge across the 2-year Holdout gap).
  2. Zero-lookahead TA math library with lookbacks capped to fit 2-week raw-tick
     warmup (`H4 <= 52`, `H1 <= 120`, `M30/M15 <= 200`).
  3. Cached Numba Bid/Ask bar simulator (`@njit(cache=True)`) matching
     `tick_engine/core/engine.py` friction (`$4/lot` comm + `0.20p` slip).
  4. 4-subwindow cross-era Discovery grading (`STRICT`, `QUALIFIED`, `REJECTED`).
  5. Synthetic 6,000-tick Gate 0 truncation causality smoke tester for rendered
     standalone `.py` strategies.
"""
from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing as mp
import sys
import tempfile
import types
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    from numba import njit
except ImportError:
    def njit(*args, **kwargs):
        if len(args) == 1 and callable(args[0]) and not kwargs:
            return args[0]
        return lambda fn: fn
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from tick_engine.core.causal_bars import (  # noqa: E402
    align_htf_to_ltf,
    build_causal_time_bars,
    compute_prior_day_pivots,
    compute_prior_week_pivots,
    get_session_dates,
    get_session_hours,
    resample_causal_bars,
)
from tick_engine.core.config import PIP_SIZES, PIP_VALUES_USD, get_friction_pips  # noqa: E402
from tick_engine.core.dataloader import load_ticks  # noqa: E402
from tick_engine.core.engine import TICK_DTYPE  # noqa: E402
from tick_engine.core.multipair import ACTIVE_14_SYMBOLS  # noqa: E402

SIGNAL_HOLD = 0
SIGNAL_LONG = 1
SIGNAL_SHORT = -1
SIGNAL_FORCE_EXIT = 2

UNCOVERED_9_SYMBOLS = {
    "GBPUSD", "AUDJPY", "AUDUSD", "EURJPY",
    "AUDNZD", "EURGBP", "EURNZD", "GBPCHF", "NZDCAD",
}

MACRO_13_SYMBOLS: Tuple[str, ...] = (
    "BCOUSD", "WTIUSD", "NGASUSD",
    "XAUUSD", "XAGUSD",
    "UKXGBP", "FRXEUR", "HKXHKD", "SPXUSD", "DJI30",
    "GER40", "STX50", "JP225",
    "AAPL", "MSFT", "NVDA", "TSLA",
)

NEW_FX_SYMBOLS: Tuple[str, ...] = ("EURCHF", "GBPNZD", "NZDCHF")


def _get_symbol_exec_params(symbol: str) -> Tuple[float, float, float, float, float]:
    """
    Returns `(comm_pips, base_slip, stress_slip, min_lot, max_lot)` for `symbol`.
    Preserves exact institutional FX defaults for `ACTIVE_14_SYMBOLS` and loads
    macro/equity specs from `dukascopy_macro_miner` for `MACRO_13_SYMBOLS`.
    """
    sym = str(symbol).strip().upper()
    if sym not in MACRO_13_SYMBOLS:
        return (*get_friction_pips(sym), 0.35, 0.04, 0.50)
    from ta_edge_sop.four_frontiers.dukascopy_macro_miner import (
        get_macro_asset_spec,
        register_macro_miner_specs,
    )
    register_macro_miner_specs()
    spec = get_macro_asset_spec(sym)
    return (
        round(float(spec["comm_usd"]) / float(spec["pip_val_usd"]), 4),
        float(spec["base_slip"]),
        float(spec["stress_slip"]),
        float(spec["min_lot"]),
        float(spec["max_lot"]),
    )

DEFAULT_SPREAD_LIMITS: Dict[str, float] = {
    "EURUSD": 2.2, "GBPUSD": 2.4, "AUDUSD": 2.4, "USDCAD": 2.5, "USDCHF": 2.5, "EURGBP": 2.4,
    "AUDCAD": 4.6, "NZDCAD": 5.4, "AUDJPY": 3.2, "EURJPY": 3.2,
    "GBPJPY": 4.5, "GBPCHF": 5.2, "AUDNZD": 5.2, "EURNZD": 6.5,
    "EURCHF": 2.8, "NZDCHF": 3.5, "GBPNZD": 6.0, "DJI30": 15.0,
    "GER40": 50.0, "STX50": 45.0, "JP225": 25.0,
}


# ==============================================================================
# 1. Zero-Lookahead TA Math Library
# ==============================================================================
def ema(x: np.ndarray, span: int) -> np.ndarray:
    return pd.Series(x, dtype=np.float64).ewm(span=span, adjust=False, min_periods=span).mean().to_numpy(np.float64)


def er(c: np.ndarray, p: int = 20) -> np.ndarray:
    """Kaufman Efficiency Ratio in [0, 1] (0=chop, 1=pure trend)."""
    s = pd.Series(c, dtype=np.float64)
    net = (s - s.shift(p)).abs()
    path = s.diff().abs().rolling(p, min_periods=p).sum()
    return (net / path.replace(0.0, np.nan)).fillna(0.0).to_numpy(np.float64)


def sma(x: np.ndarray, p: int) -> np.ndarray:
    return pd.Series(x, dtype=np.float64).rolling(p, min_periods=p).mean().to_numpy(np.float64)


def rolling_std(x: np.ndarray, p: int) -> np.ndarray:
    return pd.Series(x, dtype=np.float64).rolling(p, min_periods=p).std(ddof=0).to_numpy(np.float64)


def rolling_max(x: np.ndarray, p: int) -> np.ndarray:
    return pd.Series(x, dtype=np.float64).rolling(p, min_periods=p).max().to_numpy(np.float64)


def rolling_min(x: np.ndarray, p: int) -> np.ndarray:
    return pd.Series(x, dtype=np.float64).rolling(p, min_periods=p).min().to_numpy(np.float64)


def atr(h: np.ndarray, l: np.ndarray, c: np.ndarray, p: int = 14) -> np.ndarray:
    pc = np.empty_like(c, dtype=np.float64)
    pc[0] = c[0]
    pc[1:] = c[:-1]
    tr = np.maximum(h - l, np.maximum(np.abs(h - pc), np.abs(l - pc)))
    return pd.Series(tr).ewm(alpha=1.0 / float(p), adjust=False, min_periods=p).mean().to_numpy(np.float64)


def rsi(c: np.ndarray, p: int = 14) -> np.ndarray:
    d = np.diff(c, prepend=c[0])
    g = np.where(d > 0.0, d, 0.0)
    ls = np.where(d < 0.0, -d, 0.0)
    a = 1.0 / float(p)
    ag = pd.Series(g).ewm(alpha=a, adjust=False, min_periods=p).mean().to_numpy(np.float64)
    al = pd.Series(ls).ewm(alpha=a, adjust=False, min_periods=p).mean().to_numpy(np.float64)
    return 100.0 - (100.0 / (1.0 + ag / np.maximum(al, 1e-12)))


def adx_di(h: np.ndarray, l: np.ndarray, c: np.ndarray, p: int = 14) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    up = np.diff(h, prepend=h[0])
    dn = -np.diff(l, prepend=l[0])
    pdm = np.where((up > dn) & (up > 0.0), up, 0.0)
    ndm = np.where((dn > up) & (dn > 0.0), dn, 0.0)
    pc = np.empty_like(c, dtype=np.float64)
    pc[0] = c[0]
    pc[1:] = c[:-1]
    tr = np.maximum(h - l, np.maximum(np.abs(h - pc), np.abs(l - pc)))
    a = 1.0 / float(p)
    atr_v = np.maximum(pd.Series(tr).ewm(alpha=a, adjust=False, min_periods=p).mean().to_numpy(np.float64), 1e-12)
    pdi = 100.0 * pd.Series(pdm).ewm(alpha=a, adjust=False, min_periods=p).mean().to_numpy(np.float64) / atr_v
    ndi = 100.0 * pd.Series(ndm).ewm(alpha=a, adjust=False, min_periods=p).mean().to_numpy(np.float64) / atr_v
    dx = 100.0 * np.abs(pdi - ndi) / np.maximum(pdi + ndi, 1e-12)
    adx_v = pd.Series(dx).ewm(alpha=a, adjust=False, min_periods=p).mean().to_numpy(np.float64)
    return adx_v, pdi, ndi


def adx(h: np.ndarray, l: np.ndarray, c: np.ndarray, p: int = 14) -> np.ndarray:
    return adx_di(h, l, c, p)[0]


def stoch_kd(h: np.ndarray, l: np.ndarray, c: np.ndarray, k_p: int = 14, smooth: int = 3, d_p: int = 3) -> Tuple[np.ndarray, np.ndarray]:
    hh = rolling_max(h, k_p)
    ll = rolling_min(l, k_p)
    raw = 100.0 * (c - ll) / np.maximum(hh - ll, 1e-12)
    k = pd.Series(raw).rolling(smooth, min_periods=1).mean().to_numpy(np.float64)
    d = pd.Series(k).rolling(d_p, min_periods=1).mean().to_numpy(np.float64)
    return k, d


def macd(c: np.ndarray, fast: int = 12, slow: int = 26, sig: int = 9) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    line = ema(c, fast) - ema(c, slow)
    signal = pd.Series(line).ewm(span=sig, adjust=False, min_periods=sig).mean().to_numpy(np.float64)
    hist = line - signal
    return line, signal, hist


def cci(h: np.ndarray, l: np.ndarray, c: np.ndarray, p: int = 20) -> np.ndarray:
    tp = (h + l + c) / 3.0
    s = pd.Series(tp)
    ma = s.rolling(p, min_periods=p).mean()
    mad = s.rolling(p, min_periods=p).apply(lambda x: np.mean(np.abs(x - np.mean(x))), raw=True)
    return ((s - ma) / (0.015 * mad.replace(0.0, np.nan))).to_numpy(np.float64)


def williams_r(h: np.ndarray, l: np.ndarray, c: np.ndarray, p: int = 14) -> np.ndarray:
    hh = rolling_max(h, p)
    ll = rolling_min(l, p)
    return -100.0 * (hh - c) / np.maximum(hh - ll, 1e-12)


def donchian_prev(h: np.ndarray, l: np.ndarray, p: int = 20) -> Tuple[np.ndarray, np.ndarray]:
    """Shifted 1 bar so upper[i] = max(h[i-p:i]) — zero current-bar lookahead."""
    up = pd.Series(h).rolling(p, min_periods=p).max().shift(1).to_numpy(np.float64)
    dn = pd.Series(l).rolling(p, min_periods=p).min().shift(1).to_numpy(np.float64)
    return up, dn


def supertrend(h: np.ndarray, l: np.ndarray, c: np.ndarray, atr_p: int = 10, mult: float = 3.0) -> Tuple[np.ndarray, np.ndarray]:
    """Strictly causal bar-by-bar Supertrend returning (trend_dir [+1/-1], st_line)."""
    n = len(c)
    atr_v = atr(h, l, c, atr_p)
    hl2 = 0.5 * (h + l)
    up_basic = hl2 + mult * atr_v
    dn_basic = hl2 - mult * atr_v
    f_up = np.full(n, np.nan, dtype=np.float64)
    f_dn = np.full(n, np.nan, dtype=np.float64)
    trend = np.zeros(n, dtype=np.int8)
    st_line = np.full(n, np.nan, dtype=np.float64)

    start = atr_p
    if start >= n:
        return trend, st_line

    f_up[start] = up_basic[start]
    f_dn[start] = dn_basic[start]
    trend[start] = 1 if c[start] >= f_dn[start] else -1
    st_line[start] = f_dn[start] if trend[start] == 1 else f_up[start]

    for i in range(start + 1, n):
        ub = up_basic[i]
        db = dn_basic[i]
        pu = f_up[i - 1]
        pd_ = f_dn[i - 1]
        f_up[i] = ub if (not np.isfinite(pu) or ub < pu or c[i - 1] > pu) else pu
        f_dn[i] = db if (not np.isfinite(pd_) or db > pd_ or c[i - 1] < pd_) else pd_
        prev_t = trend[i - 1]
        if prev_t == 1:
            trend[i] = -1 if c[i] < f_dn[i] else 1
        else:
            trend[i] = 1 if c[i] > f_up[i] else -1
        st_line[i] = f_dn[i] if trend[i] == 1 else f_up[i]

    return trend, st_line


def ichimoku_causal(
    h: np.ndarray, l: np.ndarray, tenkan: int = 9, kijun: int = 26, senkou_b: int = 52
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Causal Ichimoku (Tenkan, Kijun, Senkou Span A/B shifted forward by kijun bars)."""
    tk = 0.5 * (rolling_max(h, tenkan) + rolling_min(l, tenkan))
    kj = 0.5 * (rolling_max(h, kijun) + rolling_min(l, kijun))
    sa_raw = 0.5 * (tk + kj)
    sb_raw = 0.5 * (rolling_max(h, senkou_b) + rolling_min(l, senkou_b))
    sa = pd.Series(sa_raw).shift(kijun).to_numpy(np.float64)
    sb = pd.Series(sb_raw).shift(kijun).to_numpy(np.float64)
    return tk, kj, sa, sb


# ==============================================================================
# 2. Segment-Isolated Discovery Bar Loader (Weeks 1..100 & 201..300)
# ==============================================================================
def compute_causal_week_end(
    bms: np.ndarray, c_dow: np.ndarray, c_hr: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Strictly causal Friday-close (`fri_close`) and weekend/gap-boundary (`week_end`) flags.
    Uses only current bar close time and backward bar-to-bar gap (`bms[i] - bms[i-1] > 6h`).
    """
    fri_close = (((c_dow == 4) & (c_hr >= 20)) | (c_dow >= 5)).astype(np.uint8)
    gap_reset = np.zeros(len(bms), dtype=np.uint8)
    if len(bms) > 1:
        gap_reset[1:] = ((bms[1:] - bms[:-1]) > 6 * 3600_000).astype(np.uint8)
    week_end = np.maximum(fri_close, gap_reset).astype(np.uint8)
    return fri_close, week_end


def max_sl_pips_for_symbol(symbol: str, max_risk_usd: float = 70.0, lot_size: float = 0.20) -> float:
    """Caps stop-loss in pips so 1 full SL hit <= max_risk_usd (~0.70% of $10k at 0.20 lot)."""
    sym = str(symbol).strip().upper()
    if sym in MACRO_13_SYMBOLS:
        from ta_edge_sop.four_frontiers.dukascopy_macro_miner import (
            get_macro_asset_spec,
            register_macro_miner_specs,
        )
        register_macro_miner_specs()
        return float(get_macro_asset_spec(sym)["max_sl_pips"])
    pip_val = float(PIP_VALUES_USD.get(sym, 10.0))
    return round(float(max_risk_usd) / max(float(lot_size) * pip_val, 0.5), 1)


def _build_segment_context(
    seg_bars: pd.DataFrame,
    symbol: str,
    tf_min: int,
    seg_id: int,
    base_tf: int = 15,
) -> Dict[str, Any]:
    ps = PIP_SIZES[symbol]
    seg = seg_bars.copy()
    if not isinstance(seg.index, pd.DatetimeIndex):
        seg.index = pd.to_datetime(seg["close_time_ms"], unit="ms")
    seg.index = seg.index.as_unit("ms")
    seg = seg.sort_index()

    if tf_min == base_tf:
        bars = seg.copy()
    else:
        bars = resample_causal_bars(seg, timeframe_min=tf_min, pip_size=ps)
        wk_aligned = align_htf_to_ltf(bars, seg[["week_num"]])
        bars["week_num"] = wk_aligned["week_num"].ffill().fillna(0).to_numpy(np.int16)

    # Causal H1 volatility-ratio regime (h1_atr14 / h1_atr50) aligned onto target TF
    if tf_min == 60:
        h1_src = bars
    else:
        h1_src = resample_causal_bars(seg, timeframe_min=60, pip_size=ps)
    h1_h = h1_src["high"].to_numpy(np.float64)
    h1_l = h1_src["low"].to_numpy(np.float64)
    h1_c = h1_src["close"].to_numpy(np.float64)
    h1_a14 = atr(h1_h, h1_l, h1_c, 14)
    h1_a50 = atr(h1_h, h1_l, h1_c, 50)
    h1_rel_df = pd.DataFrame(
        {"atr_rel": h1_a14 / np.maximum(h1_a50, 1e-9)},
        index=h1_src.index,
    )
    if tf_min == 60:
        atr_rel_arr = h1_rel_df["atr_rel"].fillna(1.0).to_numpy(np.float64)
    else:
        atr_rel_arr = align_htf_to_ltf(bars, h1_rel_df)["atr_rel"].fillna(1.0).to_numpy(np.float64)

    # Causal H4 context
    if tf_min == 240:
        h4 = bars
    else:
        h4 = resample_causal_bars(seg, timeframe_min=240, pip_size=ps)

    h4_h = h4["high"].to_numpy(np.float64)
    h4_l = h4["low"].to_numpy(np.float64)
    h4_c = h4["close"].to_numpy(np.float64)
    h4_df = pd.DataFrame(
        {
            "h4_ema20": ema(h4_c, 20),
            "h4_ema50": ema(h4_c, 50),
            "h4_ema90": ema(h4_c, 90),
            "h4_adx14": adx(h4_h, h4_l, h4_c, 14),
            "h4_atr14": np.maximum(atr(h4_h, h4_l, h4_c, 14) / ps, 3.0),
        },
        index=h4.index,
    )
    if tf_min == 240:
        h4_al = h4_df
    else:
        h4_al = align_htf_to_ltf(bars, h4_df)

    o = bars["open"].to_numpy(np.float64)
    h = bars["high"].to_numpy(np.float64)
    l = bars["low"].to_numpy(np.float64)
    c = bars["close"].to_numpy(np.float64)
    sp = np.maximum(bars["spread_pips"].to_numpy(np.float64), 0.1)
    cm = bars["close_time_ms"].to_numpy(np.int64)
    wks = bars["week_num"].to_numpy(np.int16)

    # Conservative Bid/Ask OHLC with 1.20x wick spread cushion
    half_sp = 0.5 * sp * ps
    wick_pad = 0.20 * sp * ps
    bo, bh, bl, bc = o - half_sp, h - half_sp, l - half_sp - wick_pad, c - half_sp
    ao, ah, al, ac = o + half_sp, h + half_sp + wick_pad, l + half_sp, c + half_sp

    o_hr = get_session_hours(bars, tf_min).astype(np.int8)
    c_hr = bars.index.hour.to_numpy(np.int8)
    c_dow = bars.index.dayofweek.to_numpy(np.int8)

    n = len(bars)
    fri_close, week_end = compute_causal_week_end(cm, c_dow, c_hr)

    h4_e20 = h4_al["h4_ema20"].to_numpy(np.float64)
    h4_e50 = h4_al["h4_ema50"].to_numpy(np.float64)
    h4_e90 = h4_al["h4_ema90"].to_numpy(np.float64)
    h4_adx = h4_al["h4_adx14"].to_numpy(np.float64)
    h4_atr = h4_al["h4_atr14"].to_numpy(np.float64)
    h4_slope = (h4_e20 - h4_e50) / np.maximum(h4_atr * ps, 1e-9)
    d1_slope = (h4_e20 - h4_e90) / np.maximum(h4_atr * ps, 1e-9)

    return {
        "seg_id": seg_id,
        "symbol": symbol,
        "tf": tf_min,
        "ps": ps,
        "n": n,
        "bars": bars,
        "o": o, "h": h, "l": l, "c": c,
        "bo": bo, "bh": bh, "bl": bl, "bc": bc,
        "ao": ao, "ah": ah, "al": al, "ac": ac,
        "sp": sp, "cm": cm, "wks": wks,
        "o_hr": o_hr, "c_hr": c_hr, "c_dow": c_dow,
        "fri_close": fri_close,
        "week_end": week_end,
        "h4_ema20": h4_e20,
        "h4_ema50": h4_e50,
        "h4_ema90": h4_e90,
        "h4_adx14": h4_adx,
        "h4_atr14": h4_atr,
        "h4_bull": np.isfinite(h4_e50) & (h4_e20 > h4_e50),
        "h4_bear": np.isfinite(h4_e50) & (h4_e20 < h4_e50),
        "h4_not_strong_bear": np.isfinite(h4_slope) & (h4_slope >= -0.7),
        "h4_not_strong_bull": np.isfinite(h4_slope) & (h4_slope <= 0.7),
        "d1_bull": np.isfinite(h4_e90) & (h4_e20 > h4_e90),
        "d1_bear": np.isfinite(h4_e90) & (h4_e20 < h4_e90),
        "d1_not_runaway_bear": np.isfinite(d1_slope) & (d1_slope >= -1.1),
        "d1_not_runaway_bull": np.isfinite(d1_slope) & (d1_slope <= 1.1),
        "atr_rel": atr_rel_arr,
        "er20": er(c, 20),
    }


def _resolve_disc_m15_dir() -> Path:
    env_dir = os.environ.get("TA_DISC_M15_DIR", "").strip()
    if env_dir:
        p = Path(env_dir)
        if p.exists():
            return p
    for cand in (
        ROOT_DIR / "scratch" / "disc_10yr_m15",
        ROOT_DIR / "scratch" / "kaggle_bundle",
        Path("/kaggle/input/trd-10yr-discovery-m15"),
        Path("/kaggle/input/datasets/devchaudharyyy2/trd-10yr-discovery-m15"),
        Path("/kaggle/input/trd-v5-discovery-m15"),
        Path("/kaggle/input/datasets/devchaudharyyyy/trd-v5-discovery-m15"),
    ):
        if cand.exists() and any(cand.glob("*_disc_m15.parquet")):
            return cand
    k_in = Path("/kaggle/input")
    if k_in.exists():
        for match in k_in.rglob("*_disc_m15.parquet"):
            return match.parent
    return ROOT_DIR / "scratch" / "kaggle_bundle"


def _is_valid_macro_vault_dir(c: Path) -> bool:
    try:
        if not c.is_dir():
            return False
        if (c / "split_10yr_100_100.json").is_file():
            return True
        era_dirs = [d for d in c.iterdir() if d.is_dir() and d.name.startswith("era_")]
        return len(era_dirs) >= 2
    except OSError:
        return False


def _parse_split_era_items(split_path: Path) -> List[Tuple[str, Dict[str, Any]]]:
    raw = json.loads(split_path.read_text(encoding="utf-8"))
    era_items = [
        (k, v)
        for k, v in raw.items()
        if str(k).startswith("era_") and isinstance(v, dict)
    ]
    if not era_items and isinstance(raw.get("eras"), dict):
        era_items = [
            (k, v)
            for k, v in raw["eras"].items()
            if isinstance(v, dict)
        ]
    era_items.sort(key=lambda kv: (str((kv[1].get("date_range") or [""])[0]), kv[0]))
    return era_items


def _load_macro_split_info(sym: str, sym_dir: Path) -> Dict[str, Any]:
    from ta_edge_sop.four_frontiers.dukascopy_macro_miner import (
        _extract_week_num,
        _split_era_discovery_files,
        load_dual_era_split,
    )

    try:
        return load_dual_era_split(sym, sym_dir)
    except FileNotFoundError:
        try:
            return load_dual_era_split(sym, sym_dir.parent)
        except ValueError:
            pass
    except ValueError:
        pass

    manifest_path: Optional[Path] = None
    for cand in (sym_dir / "split_10yr_100_100.json", sym_dir.parent / "split_10yr_100_100.json"):
        if cand.is_file():
            manifest_path = cand
            break
    if manifest_path is None:
        raise FileNotFoundError(f"Cannot locate split_10yr_100_100.json for {sym} under {sym_dir}")

    base_dir = manifest_path.parent
    era_items = _parse_split_era_items(manifest_path)
    if len(era_items) != 2:
        raise ValueError(f"Expected 2 era blocks in {manifest_path}, found {[k for k, _ in era_items]}")

    eras_out: List[Dict[str, Any]] = []
    seg_files: Dict[int, List[Path]] = {}
    seg_weeks: Dict[int, List[int]] = {}
    holdout_all_set: set[Path] = set()
    for era_idx, (era_key, era_dict) in enumerate(era_items):
        disc_rel = list(era_dict.get("discovery_files", []))
        hold_rel = list(era_dict.get("holdout_files", []))
        if not disc_rel or not hold_rel:
            raise ValueError(f"Era {era_key} missing discovery_files or holdout_files in {manifest_path}")
        if not set(disc_rel).isdisjoint(set(hold_rel)):
            raise AssertionError(f"Holdout leakage in manifest {manifest_path} for {era_key}!")
        hold_wks = [int(w) for w in era_dict.get("holdout_weeks", [_extract_week_num(f) for f in hold_rel])]
        part_a_rel, part_b_rel = _split_era_discovery_files(disc_rel, hold_wks)
        s0_id, s1_id = era_idx * 2, era_idx * 2 + 1
        seg_files[s0_id] = [base_dir / p for p in part_a_rel]
        seg_files[s1_id] = [base_dir / p for p in part_b_rel]
        seg_weeks[s0_id] = [_extract_week_num(p) + era_idx * 1000 for p in part_a_rel]
        seg_weeks[s1_id] = [_extract_week_num(p) + era_idx * 1000 for p in part_b_rel]
        hold_paths = [base_dir / p for p in hold_rel]
        holdout_all_set.update(p.resolve() for p in hold_paths)
        eras_out.append({
            "era_id": era_idx,
            "era_key": era_key,
            "era_dir": base_dir / era_key,
            "date_range": era_dict.get("date_range", []),
            "holdout_weeks": hold_wks,
            "holdout_files": hold_paths,
            "discovery_count": len(disc_rel),
        })
    return {
        "symbol": sym,
        "manifest_path": manifest_path,
        "base_dir": base_dir,
        "eras": eras_out,
        "seg_files": seg_files,
        "seg_weeks": seg_weeks,
        "holdout_resolved": holdout_all_set,
    }


def resolve_symbol_vault_dir(symbol: str) -> Optional[Path]:
    sym = symbol.upper()
    candidates: List[Path] = []
    env_dir = os.environ.get("TRD_10YR_VAULT_DIR", "").strip()
    if env_dir:
        candidates.append(Path(env_dir) / sym)
    candidates.append(Path("/tmp/ticks_10yr") / sym)
    k_in = Path("/kaggle/input")
    if k_in.exists():
        for shard in sorted(k_in.glob("trd-10yr-ticks-shard-*")):
            candidates.append(shard / sym)
        ds_dir = k_in / "datasets" / "devchaudharyyy2"
        if ds_dir.exists():
            for shard in sorted(ds_dir.glob("trd-10yr-ticks-shard-*")):
                candidates.append(shard / sym)
    for c in candidates:
        if (c / "era_2015_2019").exists() and (c / "era_2021_2026").exists():
            return c

    if sym in ACTIVE_14_SYMBOLS or sym in NEW_FX_SYMBOLS:
        return None

    macro_bases: List[Path] = []
    if env_dir:
        macro_bases.append(Path(env_dir))
    macro_bases.extend([
        Path("/tmp/ticks_10yr"),
        Path("/kaggle/input"),
        Path("/kaggle/input/datasets/devchaudharyyy2"),
    ])
    ds_root = k_in / "datasets"
    try:
        if ds_root.is_dir():
            for owner_dir in sorted(ds_root.iterdir()):
                if owner_dir.is_dir() and owner_dir not in macro_bases:
                    macro_bases.append(owner_dir)
    except OSError:
        pass

    sym_l = sym.lower()
    macro_cands: List[Path] = []
    if env_dir:
        env_p = Path(env_dir)
        sp_env = env_p / "split_10yr_100_100.json"
        try:
            if sp_env.is_file():
                sp_data = json.loads(sp_env.read_text(encoding="utf-8"))
                if str(sp_data.get("symbol", "")).upper() == sym:
                    macro_cands.append(env_p)
        except OSError:
            pass
    for base in macro_bases:
        try:
            if not base.is_dir():
                continue
        except OSError:
            continue
        macro_cands.extend([
            base / sym,
            base / f"trd-10yr-macro-{sym_l}",
            base / f"trd-10yr-macro-{sym_l}" / sym,
        ])
        try:
            for sub in sorted(base.glob(f"*macro-{sym_l}*")):
                macro_cands.append(sub)
                macro_cands.append(sub / sym)
        except OSError:
            pass

    seen: set[Path] = set()
    for c in macro_cands:
        if c in seen:
            continue
        seen.add(c)
        if _is_valid_macro_vault_dir(c):
            return c
    return None


def _find_week_file(era_dir: Path, week_num: int) -> Optional[Path]:
    for pat in (f"week_{week_num:03d}.parquet", f"week_{week_num:02d}.parquet", f"week_{week_num}.parquet"):
        p = era_dir / pat
        if p.exists():
            return p
    return None


def _build_week_m5_task(args: Tuple[str, float, int, int]) -> Optional[pd.DataFrame]:
    pq_str, ps, raw_wk, stored_wk = args
    # Hard Holdout isolation assertion
    if stored_wk < 1000 and 81 <= raw_wk <= 180:
        raise AssertionError(f"Holdout leakage blocked in M5 builder: 15-19 week {raw_wk}")
    if stored_wk >= 1000 and 101 <= raw_wk <= 200:
        raise AssertionError(f"Holdout leakage blocked in M5 builder: 21-26 week {raw_wk}")
    ticks = load_ticks(Path(pq_str))
    if len(ticks) == 0:
        return None
    bars = build_causal_time_bars(ticks, timeframe_min=5, pip_size=ps)
    if bars.empty:
        return None
    bars["week_num"] = np.int16(stored_wk)
    return bars


def ensure_disc_m5_cache(symbol: str, workers: int = 4) -> Path:
    """
    Builds or returns `/tmp/{SYM}_disc_m5.parquet` strictly from Discovery weeks:
      - era_2015_2019: W1..80 (week_num 1..80) + W181..261 (week_num 181..261)
      - era_2021_2026: W1..100 (week_num 1001..1100) + W201..300 (week_num 1201..1300)
    Never reads Holdout weeks (15-19 W81..180 or 21-26 W101..200).
    """
    sym = symbol.upper()
    out_dir = Path("/tmp") if Path("/tmp").exists() else Path(tempfile.gettempdir())
    out_pq = out_dir / f"{sym}_disc_m5.parquet"
    if out_pq.exists():
        return out_pq

    sym_dir = resolve_symbol_vault_dir(sym)
    if sym_dir is None:
        raise FileNotFoundError(f"Cannot locate raw 10yr ticks for {sym} to build Discovery M5 cache")

    ps = float(PIP_SIZES[sym])
    tasks: List[Tuple[str, float, int, int]] = []
    era15 = sym_dir / "era_2015_2019"
    for w in list(range(1, 81)) + list(range(181, 262)):
        wp = _find_week_file(era15, w)
        if wp is not None:
            tasks.append((str(wp), ps, w, w))
    era21 = sym_dir / "era_2021_2026"
    for w in list(range(1, 101)) + list(range(201, 301)):
        wp = _find_week_file(era21, w)
        if wp is not None:
            tasks.append((str(wp), ps, w, 1000 + w))

    parts: List[pd.DataFrame] = []
    with ProcessPoolExecutor(
        max_workers=min(max(1, int(workers)), 12),
        mp_context=mp.get_context("spawn"),
    ) as pool:
        for res in pool.map(_build_week_m5_task, tasks, chunksize=8):
            if res is not None and not res.empty:
                parts.append(res)

    if not parts:
        raise RuntimeError(f"No M5 Discovery bars built for {sym}")
    full = pd.concat(parts).sort_index()
    tmp_pq = out_pq.with_suffix(".parquet.tmp")
    full.to_parquet(tmp_pq)
    tmp_pq.replace(out_pq)
    return out_pq


def load_symbol_tf_segments(symbol: str, tf_min: int) -> List[Dict[str, Any]]:
    """
    Loads `<SYM>_disc_m5.parquet` (for M5/M10) or `<SYM>_disc_m15.parquet` (for M15+)
    and returns strictly isolated contiguous segment contexts:
      - 10yr 4-segment cache (`week_num > 1000`):
          Seg 0: era_2015_2019 W1..80
          Seg 1: era_2015_2019 W181..261
          Seg 2: era_2021_2026 W1..100  (week_num 1001..1100)
          Seg 3: era_2021_2026 W201..300 (week_num 1201..1300)
      - Legacy 2-segment cache (`week_num <= 300`):
          Seg 0: W1..100, Seg 1: W201..300
    Strictly asserts zero Holdout weeks (`81..180` or `1101..1200` / `101..200`).
    """
    sym = symbol.upper()
    if sym not in ACTIVE_14_SYMBOLS and sym not in NEW_FX_SYMBOLS and sym not in MACRO_13_SYMBOLS:
        raise ValueError(f"Symbol {sym} is not in ACTIVE_14_SYMBOLS, NEW_FX_SYMBOLS, or MACRO_13_SYMBOLS")

    if sym in MACRO_13_SYMBOLS:
        from ta_edge_sop.four_frontiers.dukascopy_macro_miner import (
            build_discovery_m15_cache,
            get_macro_asset_spec,
            register_macro_miner_specs,
        )

        register_macro_miner_specs()
        sym_dir = resolve_symbol_vault_dir(sym)
        if sym_dir is None:
            raise FileNotFoundError(f"Cannot locate macro vault dir for {sym}")

        pq: Optional[Path] = None
        for cand_pq in (
            sym_dir / f"{sym}_disc_m15.parquet",
            sym_dir.parent / f"{sym}_disc_m15.parquet",
        ):
            if cand_pq.is_file():
                pq = cand_pq
                break

        if pq is None:
            tmp_dir = Path("/tmp") if Path("/tmp").exists() else Path(tempfile.gettempdir())
            cache_tag = hashlib.md5(str(sym_dir.resolve()).encode("utf-8")).hexdigest()[:10]
            cache_pq = tmp_dir / f"{sym}_{cache_tag}_disc_m15.parquet"
            if cache_pq.is_file():
                pq = cache_pq
            else:
                split_info = _load_macro_split_info(sym, sym_dir)
                ps = float(get_macro_asset_spec(sym)["pip_size"])
                pq = build_discovery_m15_cache(
                    split_info,
                    pip_size=ps,
                    mode="macro28",
                    cache_pq=cache_pq,
                    workers=1,
                )

        df = pd.read_parquet(pq)
        split_file: Optional[Path] = None
        for sp_cand in (sym_dir / "split_10yr_100_100.json", sym_dir.parent / "split_10yr_100_100.json"):
            if sp_cand.is_file():
                try:
                    sp_head = json.loads(sp_cand.read_text(encoding="utf-8"))
                    if str(sp_head.get("symbol", "")).upper() in ("", sym):
                        split_file = sp_cand
                        break
                except Exception:
                    continue
        if split_file is not None:
            era_items = _parse_split_era_items(split_file)
            hold_wk_nums = {
                int(era_idx) * 1000 + int(w)
                for era_idx, (_, era_d) in enumerate(era_items)
                for w in era_d.get("holdout_weeks", [])
            }
            if hold_wk_nums and bool(df["week_num"].astype(np.int64).isin(hold_wk_nums).any()):
                raise AssertionError(f"Holdout leakage detected in {pq}: holdout weeks present for {sym}!")

        if "seg_id" not in df.columns:
            raise AssertionError(f"Expected 'seg_id' column in macro Discovery M15 parquet: {pq}")

        segments: List[Dict[str, Any]] = []
        for seg_id in (0, 1, 2, 3):
            era_id = 0 if seg_id < 2 else 1
            sub = df[df["seg_id"] == seg_id]
            if sub.empty:
                raise AssertionError(f"Empty Discovery segment {seg_id} for {sym} in {pq}")
            ctx = _build_segment_context(sub, sym, tf_min, seg_id=seg_id, base_tf=15)
            ctx["era_id"] = era_id
            ctx["seg_id"] = seg_id
            ctx["years"] = max(float(sub["week_num"].nunique()) / 52.0, 0.05)
            if int(ctx["n"]) <= 0:
                raise AssertionError(f"Empty resampled M{tf_min} segment {seg_id} for {sym}")
            segments.append(ctx)
        if len(segments) != 4:
            raise AssertionError(f"Expected 4 non-empty segments for {sym}, got {len(segments)}")
        return segments

    base_tf = 15
    if tf_min < 15:
        pq = ensure_disc_m5_cache(sym)
        base_tf = 5
    else:
        tmp_m5 = (Path("/tmp") if Path("/tmp").exists() else Path(tempfile.gettempdir())) / f"{sym}_disc_m5.parquet"
        if tmp_m5.exists():
            pq = tmp_m5
            base_tf = 5
        else:
            sym_dir = resolve_symbol_vault_dir(sym)
            vault_m15 = (sym_dir / f"{sym}_disc_m15.parquet") if sym_dir is not None else None
            if vault_m15 is not None and vault_m15.is_file():
                pq = vault_m15
            else:
                pq = _resolve_disc_m15_dir() / f"{sym}_disc_m15.parquet"

    df = pd.read_parquet(pq)

    if int(df["week_num"].max()) > 1000:
        if df["week_num"].between(81, 180).any():
            raise AssertionError(f"Holdout leakage detected in {pq}: 2015-19 weeks 81..180 present!")
        if df["week_num"].between(1101, 1200).any():
            raise AssertionError(f"Holdout leakage detected in {pq}: 2021-26 weeks 101..200 present!")
        return [
            _build_segment_context(df[df["week_num"] <= 80], sym, tf_min, seg_id=0, base_tf=base_tf),
            _build_segment_context(df[(df["week_num"] >= 181) & (df["week_num"] <= 261)], sym, tf_min, seg_id=1, base_tf=base_tf),
            _build_segment_context(df[(df["week_num"] >= 1001) & (df["week_num"] <= 1100)], sym, tf_min, seg_id=2, base_tf=base_tf),
            _build_segment_context(df[df["week_num"] >= 1201], sym, tf_min, seg_id=3, base_tf=base_tf),
        ]

    if df["week_num"].between(101, 200).any():
        raise AssertionError(f"Holdout leakage detected in {pq}: weeks 101..200 present!")

    seg_a = df[df["week_num"] <= 100]
    seg_b = df[df["week_num"] >= 201]
    return [
        _build_segment_context(seg_a, sym, tf_min, seg_id=0, base_tf=base_tf),
        _build_segment_context(seg_b, sym, tf_min, seg_id=1, base_tf=base_tf),
    ]


# ==============================================================================
# 3. Cached Numba Bar Simulator & 4-Subwindow Discovery Grader
# ==============================================================================
@njit(cache=True)
def build_dynamic_exit_signals(
    entry_sigs: np.ndarray,
    exit_long: np.ndarray,
    exit_short: np.ndarray,
    max_hold_bars: int,
    week_end: np.ndarray,
) -> np.ndarray:
    """
    Converts raw entry signals (+1/-1) + causal indicator exit flags (uint8/bool)
    and max_hold_bars into a non-overlapping int8 stream containing SIGNAL_LONG (1),
    SIGNAL_SHORT (-1), and SIGNAL_FORCE_EXIT (2) matching raw-tick execution.
    """
    n = len(entry_sigs)
    out = np.zeros(n, dtype=np.int8)
    sim_pos = 0
    bars_held = 0
    for i in range(n):
        if week_end[i] == 1:
            if sim_pos != 0:
                out[i] = 2
            sim_pos = 0
            bars_held = 0
            continue
        if sim_pos != 0:
            bars_held += 1
            need_exit = False
            if sim_pos == 1 and exit_long[i] == 1:
                need_exit = True
            elif sim_pos == -1 and exit_short[i] == 1:
                need_exit = True
            elif max_hold_bars > 0 and bars_held >= max_hold_bars:
                need_exit = True
            if need_exit:
                out[i] = 2
                sim_pos = 0
                bars_held = 0
            continue
        s = entry_sigs[i]
        if s == 1 or s == -1:
            out[i] = s
            sim_pos = s
            bars_held = 0
    return out


@njit(cache=True)
def build_dynamic_exit_signals_v2(
    entry_sigs: np.ndarray,
    exit_long: np.ndarray,
    exit_short: np.ndarray,
    max_hold_bars: int,
    week_end: np.ndarray,
    h: np.ndarray,
    l: np.ndarray,
    c: np.ndarray,
    atr_arr: np.ndarray,
    stale_bars: int,
    ratchet_mode: int = 0,
) -> np.ndarray:
    """
    Strictly causal dynamic exit builder with optional breakeven/profit ratchet
    (`ratchet_mode == 1`) and early stale-loser cut (`stale_bars > 0`).
    """
    n = len(entry_sigs)
    out = np.zeros(n, dtype=np.int8)
    sim_pos = 0
    bars_held = 0
    ent_c = 0.0
    ent_atr = 0.0
    best_fav = 0.0
    for i in range(n):
        if week_end[i] == 1:
            if sim_pos != 0:
                out[i] = 2
            sim_pos = 0
            bars_held = 0
            best_fav = 0.0
            continue
        if sim_pos != 0:
            bars_held += 1
            fav_now = (h[i] - ent_c) if sim_pos == 1 else (ent_c - l[i])
            if fav_now > best_fav:
                best_fav = fav_now
            need_exit = False
            if sim_pos == 1 and exit_long[i] == 1:
                need_exit = True
            elif sim_pos == -1 and exit_short[i] == 1:
                need_exit = True
            elif ratchet_mode == 1 and ent_atr > 0.0:
                if best_fav >= 2.00 * ent_atr:
                    floor = 0.55 * best_fav
                    if (sim_pos == 1 and c[i] <= ent_c + floor) or (sim_pos == -1 and c[i] >= ent_c - floor):
                        need_exit = True
                elif best_fav >= 1.25 * ent_atr:
                    floor = 0.15 * ent_atr
                    if (sim_pos == 1 and c[i] <= ent_c + floor) or (sim_pos == -1 and c[i] >= ent_c - floor):
                        need_exit = True
            if not need_exit and stale_bars > 0 and bars_held == stale_bars and ent_atr > 0.0 and best_fav < 0.30 * ent_atr:
                if sim_pos == 1 and c[i] <= ent_c - 0.15 * ent_atr:
                    need_exit = True
                elif sim_pos == -1 and c[i] >= ent_c + 0.15 * ent_atr:
                    need_exit = True
            if not need_exit and max_hold_bars > 0 and bars_held >= max_hold_bars:
                need_exit = True
            if need_exit:
                out[i] = 2
                sim_pos = 0
                bars_held = 0
                best_fav = 0.0
            continue
        s = entry_sigs[i]
        if s == 1 or s == -1:
            out[i] = s
            sim_pos = s
            bars_held = 0
            ent_c = c[i]
            ent_atr = atr_arr[i] if np.isfinite(atr_arr[i]) else 0.0
            best_fav = 0.0
    return out


@njit(cache=True)
def build_dynamic_exit_signals_v3(
    entry_sigs: np.ndarray,
    exit_long: np.ndarray,
    exit_short: np.ndarray,
    sl_arr: np.ndarray,
    tp_arr: np.ndarray,
    max_hold_bars: int,
    fri_close: np.ndarray,
    week_end: np.ndarray,
    c_hr: np.ndarray,
    bo: np.ndarray,
    bh: np.ndarray,
    bl: np.ndarray,
    bc: np.ndarray,
    ao: np.ndarray,
    ah: np.ndarray,
    al: np.ndarray,
    ac: np.ndarray,
    atr_arr: np.ndarray,
    ps: float,
    comm_pips: float,
    slip_pips: float,
    stale_bars: int,
    ratchet_mode: int = 0,
    rollover_flat: int = 0,
    trail_atr_mult: float = 0.0,
    be_trigger_atr: float = 1.25,
    loss_cooldown: int = 0,
    adv_cut_atr: float = 0.0,
    prog_lock: int = 0,
) -> np.ndarray:
    """
    Causal Bid/Ask lifecycle-aware exit builder matching `_sim_segment_bars` and
    `run_matching_loop`:
      - Tracks pending next-bar open fills (`ao[i] + slip` / `bo[i] - slip`).
      - Resets `sim_pos = 0` when intrabar SL/TP (`bl/bh` or `al/ah`) closes the trade.
      - Emits `out[i] = 2` (`SIGNAL_FORCE_EXIT`) on `fri_close`, `week_end`, or
        `rollover_flat` (`c_hr >= 20`) whenever `sim_pos != 0`.
      - Evaluates net Bid/Ask (`bc - ent_px` / `ent_px - ac`) minus `comm_pips` for
        `ratchet_mode == 1` and `stale_bars > 0`.
    """
    n = len(entry_sigs)
    out = np.zeros(n, dtype=np.int8)
    sim_pos = 0
    bars_held = 0
    ent_px = 0.0
    sl_px = 0.0
    tp_px = 0.0
    ent_atr = 0.0
    best_fav = 0.0

    pend_dir = 0
    pend_sl = 0.0
    pend_tp = 0.0
    pend_atr = 0.0
    comm_px = comm_pips * ps
    cd_rem = 0

    for i in range(n):
        if cd_rem > 0:
            cd_rem -= 1
        if pend_dir != 0:
            if (rollover_flat == -1 or week_end[i] == 0) and not (rollover_flat == 1 and c_hr[i] >= 20):
                if pend_dir == 1:
                    sim_pos = 1
                    ent_px = ao[i] + slip_pips * ps
                    sl_px = ent_px - pend_sl * ps if pend_sl > 0.0 else 0.0
                    tp_px = ent_px + pend_tp * ps if pend_tp > 0.0 else 0.0
                else:
                    sim_pos = -1
                    ent_px = bo[i] - slip_pips * ps
                    sl_px = ent_px + pend_sl * ps if pend_sl > 0.0 else 0.0
                    tp_px = ent_px - pend_tp * ps if pend_tp > 0.0 else 0.0
                bars_held = 0
                ent_atr = pend_atr
                best_fav = 0.0
            pend_dir = 0

        if sim_pos == 1:
            if sl_px > 0.0 and bl[i] <= sl_px:
                sim_pos = 0
                bars_held = 0
                best_fav = 0.0
                if loss_cooldown > 0:
                    cd_rem = loss_cooldown
            elif tp_px > 0.0 and bh[i] >= tp_px:
                sim_pos = 0
                bars_held = 0
                best_fav = 0.0
        elif sim_pos == -1:
            if sl_px > 0.0 and ah[i] >= sl_px:
                sim_pos = 0
                bars_held = 0
                best_fav = 0.0
                if loss_cooldown > 0:
                    cd_rem = loss_cooldown
            elif tp_px > 0.0 and al[i] <= tp_px:
                sim_pos = 0
                bars_held = 0
                best_fav = 0.0

        if (rollover_flat >= 0 and (fri_close[i] == 1 or week_end[i] == 1)) or (rollover_flat == 1 and c_hr[i] >= 20):
            if sim_pos != 0:
                out[i] = 2
                sim_pos = 0
                bars_held = 0
                best_fav = 0.0
            pend_dir = 0
            if week_end[i] == 1:
                cd_rem = 0
            continue

        if sim_pos != 0:
            bars_held += 1
            fav_now = (bh[i] - ent_px) if sim_pos == 1 else (ent_px - al[i])
            if fav_now > best_fav:
                best_fav = fav_now
            net_now = (bc[i] - ent_px - comm_px) if sim_pos == 1 else (ent_px - ac[i] - comm_px)
            need_exit = False
            if sim_pos == 1 and exit_long[i] == 1:
                need_exit = True
            elif sim_pos == -1 and exit_short[i] == 1:
                need_exit = True
            elif trail_atr_mult > 0.0 and ent_atr > 0.0 and best_fav >= 1.00 * ent_atr:
                trail_floor = best_fav - trail_atr_mult * ent_atr
                if net_now <= trail_floor:
                    need_exit = True
            if not need_exit and ratchet_mode == 1 and ent_atr > 0.0:
                if best_fav >= 2.00 * ent_atr:
                    floor = 0.55 * best_fav
                    if net_now <= floor:
                        need_exit = True
                elif best_fav >= be_trigger_atr * ent_atr:
                    floor = 0.12 * ent_atr
                    if net_now <= floor:
                        need_exit = True
            if not need_exit and prog_lock == 1 and ent_atr > 0.0:
                if best_fav >= 2.40 * ent_atr and net_now <= 0.68 * best_fav:
                    need_exit = True
                elif best_fav >= 1.50 * ent_atr and net_now <= 0.45 * best_fav:
                    need_exit = True
                elif best_fav >= 0.85 * ent_atr and net_now <= 0.10 * ent_atr:
                    need_exit = True
            if not need_exit and adv_cut_atr > 0.0 and ent_atr > 0.0 and bars_held >= 1:
                opp_bar = (bc[i] < bo[i]) if sim_pos == 1 else (ac[i] > ao[i])
                if opp_bar and net_now <= -adv_cut_atr * ent_atr:
                    need_exit = True
            if not need_exit and stale_bars > 0 and bars_held == stale_bars and ent_atr > 0.0 and best_fav < 0.30 * ent_atr:
                if net_now <= -0.15 * ent_atr:
                    need_exit = True
            if not need_exit and max_hold_bars > 0 and bars_held >= max_hold_bars:
                need_exit = True
            if need_exit:
                out[i] = 2
                sim_pos = 0
                bars_held = 0
                best_fav = 0.0
                if loss_cooldown > 0 and net_now < 0.0:
                    cd_rem = loss_cooldown
            continue

        s = entry_sigs[i]
        if (s == 1 or s == -1) and cd_rem == 0 and i < n - 1:
            out[i] = s
            pend_dir = s
            pend_sl = sl_arr[i]
            pend_tp = tp_arr[i]
            pend_atr = atr_arr[i] if np.isfinite(atr_arr[i]) else 0.0
    return out


@njit(cache=True)
def _sim_segment_bars(
    sigs: np.ndarray,
    sl_arr: np.ndarray,
    tp_arr: np.ndarray,
    bo: np.ndarray,
    bh: np.ndarray,
    bl: np.ndarray,
    bc: np.ndarray,
    ao: np.ndarray,
    ah: np.ndarray,
    al: np.ndarray,
    ac: np.ndarray,
    sp: np.ndarray,
    c_hr: np.ndarray,
    week_end: np.ndarray,
    wks: np.ndarray,
    ps: float,
    comm_pips: float,
    slip_pips: float,
    max_spread: float,
    spread_mult: float,
    rollover_flat: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = len(bc)
    max_tr = n // 2 + 2
    out_p = np.empty(max_tr, dtype=np.float64)
    out_w = np.empty(max_tr, dtype=np.int16)
    out_d = np.empty(max_tr, dtype=np.int8)
    out_b = np.empty(max_tr, dtype=np.int32)
    nt = 0

    pos = 0
    ent_px = 0.0
    sl_px = 0.0
    tp_px = 0.0
    tr_wk = 0
    tr_bar = 0

    pend_dir = 0
    pend_sl = 0.0
    pend_tp = 0.0
    extra_half = 0.5 * (spread_mult - 1.0)

    for i in range(n):
        sp_i = sp[i] * spread_mult
        pad = extra_half * sp[i] * ps
        bo_i, bh_i, bl_i, bc_i = bo[i] - pad, bh[i] - pad, bl[i] - pad, bc[i] - pad
        ao_i, ah_i, al_i, ac_i = ao[i] + pad, ah[i] + pad, al[i] + pad, ac[i] + pad

        # Execute pending entry at bar open (subsequent-bar causal execution)
        if pend_dir != 0:
            if (rollover_flat == -1 or week_end[i] == 0) and sp_i <= max_spread and not (rollover_flat == 1 and c_hr[i] >= 20):
                if pend_dir == 1:
                    pos = 1
                    ent_px = ao_i + slip_pips * ps
                    sl_px = ent_px - pend_sl * ps if pend_sl > 0.0 else 0.0
                    tp_px = ent_px + pend_tp * ps if pend_tp > 0.0 else 0.0
                else:
                    pos = -1
                    ent_px = bo_i - slip_pips * ps
                    sl_px = ent_px + pend_sl * ps if pend_sl > 0.0 else 0.0
                    tp_px = ent_px - pend_tp * ps if pend_tp > 0.0 else 0.0
                tr_wk = wks[i]
                tr_bar = i
            pend_dir = 0

        # Intrabar SL-first then TP
        if pos == 1:
            if sl_px > 0.0 and bl_i <= sl_px:
                ex_px = bo_i if bo_i < sl_px else sl_px
                out_p[nt] = ((ex_px - ent_px) / ps) - comm_pips
                out_w[nt], out_d[nt], out_b[nt] = tr_wk, 1, tr_bar
                nt += 1
                pos = 0
            elif tp_px > 0.0 and bh_i >= tp_px:
                out_p[nt] = ((tp_px - ent_px) / ps) - comm_pips
                out_w[nt], out_d[nt], out_b[nt] = tr_wk, 1, tr_bar
                nt += 1
                pos = 0
        elif pos == -1:
            if sl_px > 0.0 and ah_i >= sl_px:
                ex_px = ao_i if ao_i > sl_px else sl_px
                out_p[nt] = ((ent_px - ex_px) / ps) - comm_pips
                out_w[nt], out_d[nt], out_b[nt] = tr_wk, -1, tr_bar
                nt += 1
                pos = 0
            elif tp_px > 0.0 and al_i <= tp_px:
                out_p[nt] = ((ent_px - tp_px) / ps) - comm_pips
                out_w[nt], out_d[nt], out_b[nt] = tr_wk, -1, tr_bar
                nt += 1
                pos = 0

        # Force exit at week end or rollover flat
        if pos != 0 and ((rollover_flat >= 0 and week_end[i] == 1) or (rollover_flat == 1 and c_hr[i] >= 20)):
            ex_px = bc_i if pos == 1 else ac_i
            pips = ((ex_px - ent_px) / ps if pos == 1 else (ent_px - ex_px) / ps) - comm_pips
            out_p[nt] = pips
            out_w[nt], out_d[nt], out_b[nt] = tr_wk, pos, tr_bar
            nt += 1
            pos = 0

        # Signal evaluation at bar close
        s = sigs[i]
        if s != 0 and i < n - 1:
            if pos != 0:
                if s == 2 or s == -pos:
                    ex_px = bc_i if pos == 1 else ac_i
                    pips = ((ex_px - ent_px) / ps if pos == 1 else (ent_px - ex_px) / ps) - comm_pips
                    out_p[nt] = pips
                    out_w[nt], out_d[nt], out_b[nt] = tr_wk, pos, tr_bar
                    nt += 1
                    pos = 0
                    if s == 1 or s == -1:
                        pend_dir = s
                        pend_sl = sl_arr[i]
                        pend_tp = tp_arr[i]
            elif s == 1 or s == -1:
                pend_dir = s
                pend_sl = sl_arr[i]
                pend_tp = tp_arr[i]

    if pos != 0 and n > 0:
        ex_px = (bc[n - 1] - extra_half * sp[n - 1] * ps) if pos == 1 else (ac[n - 1] + extra_half * sp[n - 1] * ps)
        pips = ((ex_px - ent_px) / ps if pos == 1 else (ent_px - ex_px) / ps) - comm_pips
        out_p[nt] = pips
        out_w[nt], out_d[nt], out_b[nt] = tr_wk, pos, tr_bar
        nt += 1

    return out_p[:nt], out_w[:nt], out_d[:nt], out_b[:nt]


@njit(cache=True)
def _sim_segment_bars_with_sl(
    sigs: np.ndarray,
    sl_arr: np.ndarray,
    tp_arr: np.ndarray,
    bo: np.ndarray,
    bh: np.ndarray,
    bl: np.ndarray,
    bc: np.ndarray,
    ao: np.ndarray,
    ah: np.ndarray,
    al: np.ndarray,
    ac: np.ndarray,
    sp: np.ndarray,
    c_hr: np.ndarray,
    week_end: np.ndarray,
    wks: np.ndarray,
    ps: float,
    comm_pips: float,
    slip_pips: float,
    max_spread: float,
    spread_mult: float,
    rollover_flat: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = len(bc)
    max_tr = n // 2 + 2
    out_p = np.empty(max_tr, dtype=np.float64)
    out_w = np.empty(max_tr, dtype=np.int16)
    out_d = np.empty(max_tr, dtype=np.int8)
    out_b = np.empty(max_tr, dtype=np.int32)
    out_sl = np.empty(max_tr, dtype=np.float64)
    nt = 0

    pos = 0
    ent_px = 0.0
    sl_px = 0.0
    tp_px = 0.0
    tr_wk = 0
    tr_bar = 0
    tr_sl = 0.0

    pend_dir = 0
    pend_sl = 0.0
    pend_tp = 0.0
    extra_half = 0.5 * (spread_mult - 1.0)

    for i in range(n):
        sp_i = sp[i] * spread_mult
        pad = extra_half * sp[i] * ps
        bo_i, bh_i, bl_i, bc_i = bo[i] - pad, bh[i] - pad, bl[i] - pad, bc[i] - pad
        ao_i, ah_i, al_i, ac_i = ao[i] + pad, ah[i] + pad, al[i] + pad, ac[i] + pad

        if pend_dir != 0:
            if (rollover_flat == -1 or week_end[i] == 0) and sp_i <= max_spread and not (rollover_flat == 1 and c_hr[i] >= 20):
                if pend_dir == 1:
                    pos = 1
                    ent_px = ao_i + slip_pips * ps
                    sl_px = ent_px - pend_sl * ps if pend_sl > 0.0 else 0.0
                    tp_px = ent_px + pend_tp * ps if pend_tp > 0.0 else 0.0
                else:
                    pos = -1
                    ent_px = bo_i - slip_pips * ps
                    sl_px = ent_px + pend_sl * ps if pend_sl > 0.0 else 0.0
                    tp_px = ent_px - pend_tp * ps if pend_tp > 0.0 else 0.0
                tr_wk = wks[i]
                tr_bar = i
                tr_sl = pend_sl
            pend_dir = 0

        if pos == 1:
            if sl_px > 0.0 and bl_i <= sl_px:
                ex_px = bo_i if bo_i < sl_px else sl_px
                out_p[nt] = ((ex_px - ent_px) / ps) - comm_pips
                out_w[nt], out_d[nt], out_b[nt], out_sl[nt] = tr_wk, 1, tr_bar, tr_sl
                nt += 1
                pos = 0
            elif tp_px > 0.0 and bh_i >= tp_px:
                out_p[nt] = ((tp_px - ent_px) / ps) - comm_pips
                out_w[nt], out_d[nt], out_b[nt], out_sl[nt] = tr_wk, 1, tr_bar, tr_sl
                nt += 1
                pos = 0
        elif pos == -1:
            if sl_px > 0.0 and ah_i >= sl_px:
                ex_px = ao_i if ao_i > sl_px else sl_px
                out_p[nt] = ((ent_px - ex_px) / ps) - comm_pips
                out_w[nt], out_d[nt], out_b[nt], out_sl[nt] = tr_wk, -1, tr_bar, tr_sl
                nt += 1
                pos = 0
            elif tp_px > 0.0 and al_i <= tp_px:
                out_p[nt] = ((ent_px - tp_px) / ps) - comm_pips
                out_w[nt], out_d[nt], out_b[nt], out_sl[nt] = tr_wk, -1, tr_bar, tr_sl
                nt += 1
                pos = 0

        if pos != 0 and ((rollover_flat >= 0 and week_end[i] == 1) or (rollover_flat == 1 and c_hr[i] >= 20)):
            ex_px = bc_i if pos == 1 else ac_i
            pips = ((ex_px - ent_px) / ps if pos == 1 else (ent_px - ex_px) / ps) - comm_pips
            out_p[nt] = pips
            out_w[nt], out_d[nt], out_b[nt], out_sl[nt] = tr_wk, pos, tr_bar, tr_sl
            nt += 1
            pos = 0

        s = sigs[i]
        if s != 0 and i < n - 1:
            if pos != 0:
                if s == 2 or s == -pos:
                    ex_px = bc_i if pos == 1 else ac_i
                    pips = ((ex_px - ent_px) / ps if pos == 1 else (ent_px - ex_px) / ps) - comm_pips
                    out_p[nt] = pips
                    out_w[nt], out_d[nt], out_b[nt], out_sl[nt] = tr_wk, pos, tr_bar, tr_sl
                    nt += 1
                    pos = 0
                    if s == 1 or s == -1:
                        pend_dir = s
                        pend_sl = sl_arr[i]
                        pend_tp = tp_arr[i]
            elif s == 1 or s == -1:
                pend_dir = s
                pend_sl = sl_arr[i]
                pend_tp = tp_arr[i]

    if pos != 0 and n > 0:
        ex_px = (bc[n - 1] - extra_half * sp[n - 1] * ps) if pos == 1 else (ac[n - 1] + extra_half * sp[n - 1] * ps)
        pips = ((ex_px - ent_px) / ps if pos == 1 else (ent_px - ex_px) / ps) - comm_pips
        out_p[nt] = pips
        out_w[nt], out_d[nt], out_b[nt], out_sl[nt] = tr_wk, pos, tr_bar, tr_sl
        nt += 1

    return out_p[:nt], out_w[:nt], out_d[:nt], out_b[:nt], out_sl[:nt]


def compute_account_metrics(
    pips: np.ndarray,
    symbol: str,
    years: float,
    lot_size: float = 0.20,
    account_usd: float = 10000.0,
    override_max_dd_pips: Optional[float] = None,
    entry_sl_pips: Optional[np.ndarray] = None,
    target_risk_usd: float = 0.0,
    min_lot: float = 0.04,
    max_lot: float = 0.50,
    override_max_dd_pct: Optional[float] = None,
) -> Dict[str, Any]:
    arr = np.asarray(pips, dtype=np.float64)
    n = len(arr)
    yrs = max(float(years), 0.1)
    pip_val = float(PIP_VALUES_USD.get(symbol.upper(), 10.0))

    if target_risk_usd > 0.0 and entry_sl_pips is not None:
        if n == 0:
            return {
                "years": round(yrs, 4),
                "trades": 0,
                "trades_per_yr": 0.0,
                "wr": 0.0,
                "pf": 0.0,
                "net": 0.0,
                "ann_pips": 0.0,
                "max_dd": 0.0,
                "t": 0.0,
                "ex3": 0.0,
                "ann_return_pct": 0.0,
                "total_return_pct": 0.0,
                "max_dd_pct": 0.0,
                "calmar": 0.0,
                "avg_lot": 0.0,
                "max_lot_used": 0.0,
            }
        sl_safe = np.maximum(np.asarray(entry_sl_pips, dtype=np.float64), 5.0)
        lots = np.round(np.clip(float(target_risk_usd) / (sl_safe * pip_val), float(min_lot), float(max_lot)), 2)
        ret_pct = (arr * lots * pip_val) / float(account_usd) * 100.0
        pct_per_020_pip = (pip_val * 0.20) / float(account_usd) * 100.0
        tot_ret_val = float(np.sum(ret_pct))
        tot_ret_pct = round(tot_ret_val, 2)
        ann_ret_pct = round(tot_ret_val / yrs, 2)
        wr = round(float(np.mean(ret_pct > 0.0) * 100.0), 1)
        gp = float(np.sum(ret_pct[ret_pct > 0.0]))
        gl = float(np.abs(np.sum(ret_pct[ret_pct < 0.0])))
        pf = round(gp / gl, 2) if gl > 0 else (99.0 if gp > 0 else 0.0)
        sd = float(np.std(ret_pct, ddof=1)) if n > 1 else 0.0
        t_stat = round((float(np.mean(ret_pct)) / sd) * np.sqrt(n), 2) if sd > 1e-9 else 0.0
        ex3_pct = float(np.sum(np.sort(ret_pct)[:-3])) if n > 3 else tot_ret_val
        raw_dd_pct = _max_dd_pct(ret_pct)
        dd_pct_val = float(override_max_dd_pct) if override_max_dd_pct is not None else raw_dd_pct
        max_dd_pct = round(dd_pct_val, 2)
        calmar = round(ann_ret_pct / max(max_dd_pct, 0.20), 2) if tot_ret_val > 0.0 else 0.0
        net_eq_pips = tot_ret_val / pct_per_020_pip
        dd_eq_pips = dd_pct_val / pct_per_020_pip
        ex3_eq_pips = ex3_pct / pct_per_020_pip
        return {
            "years": round(yrs, 4),
            "trades": int(n),
            "trades_per_yr": round(n / yrs, 1),
            "wr": wr,
            "pf": pf,
            "net": round(net_eq_pips, 1),
            "ann_pips": round(net_eq_pips / yrs, 1),
            "max_dd": round(dd_eq_pips, 1),
            "t": t_stat,
            "ex3": round(ex3_eq_pips, 1),
            "ann_return_pct": ann_ret_pct,
            "total_return_pct": tot_ret_pct,
            "max_dd_pct": max_dd_pct,
            "calmar": calmar,
            "avg_lot": round(float(np.mean(lots)), 3),
            "max_lot_used": round(float(np.max(lots)), 2),
        }

    pct_per_pip = (pip_val * float(lot_size)) / float(account_usd) * 100.0
    if n == 0:
        return {
            "years": round(yrs, 4),
            "trades": 0,
            "trades_per_yr": 0.0,
            "wr": 0.0,
            "pf": 0.0,
            "net": 0.0,
            "ann_pips": 0.0,
            "max_dd": 0.0,
            "t": 0.0,
            "ex3": 0.0,
            "ann_return_pct": 0.0,
            "total_return_pct": 0.0,
            "max_dd_pct": 0.0,
            "calmar": 0.0,
        }
    net = float(np.sum(arr))
    wr = round(float(np.mean(arr > 0.0) * 100.0), 1)
    gp = float(np.sum(arr[arr > 0.0]))
    gl = float(np.abs(np.sum(arr[arr < 0.0])))
    pf = round(gp / gl, 2) if gl > 0 else (99.0 if gp > 0 else 0.0)
    sd = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    t_stat = round((float(np.mean(arr)) / sd) * np.sqrt(n), 2) if sd > 1e-9 else 0.0
    ex3 = round(float(np.sum(np.sort(arr)[:-3])), 1) if n > 3 else round(net, 1)
    eq = np.cumsum(arr)
    peak = np.maximum.accumulate(np.insert(eq, 0, 0.0))[1:]
    raw_dd = float(np.max(peak - eq)) if len(eq) > 0 else 0.0
    max_dd = float(override_max_dd_pips) if override_max_dd_pips is not None else raw_dd
    ann_pips = net / yrs
    ann_ret_pct = round(ann_pips * pct_per_pip, 2)
    tot_ret_pct = round(net * pct_per_pip, 2)
    max_dd_pct = round(max_dd * pct_per_pip, 2)
    calmar = round(ann_ret_pct / max(max_dd_pct, 0.20), 2) if net > 0 else 0.0
    return {
        "years": round(yrs, 4),
        "trades": int(n),
        "trades_per_yr": round(n / yrs, 1),
        "wr": wr,
        "pf": pf,
        "net": round(net, 1),
        "ann_pips": round(ann_pips, 1),
        "max_dd": round(max_dd, 1),
        "t": t_stat,
        "ex3": ex3,
        "ann_return_pct": ann_ret_pct,
        "total_return_pct": tot_ret_pct,
        "max_dd_pct": max_dd_pct,
        "calmar": calmar,
    }


CERTIFIED_TIERS = ("STRICT_DEPLOYABLE", "HIGH_FREQ_EXCEPTION", "PORTFOLIO_COMPONENT")


def grade_dual_era_viability(
    era15: Dict[str, Any],
    era21: Dict[str, Any],
    stress15: Dict[str, Any],
    stress21: Dict[str, Any],
    stage: str = "HOLDOUT",
) -> Tuple[str, Dict[str, Any]]:
    tot_yrs = max(float(era15["years"]) + float(era21["years"]), 0.1)
    comb_ann_pct = round((float(era15["total_return_pct"]) + float(era21["total_return_pct"])) / tot_yrs, 2)
    worst_dd_pct = round(max(float(era15["max_dd_pct"]), float(era21["max_dd_pct"])), 2)
    worst_calmar = round(comb_ann_pct / max(worst_dd_pct, 0.20), 2) if comb_ann_pct > 0 else 0.0
    min_tpy = round(min(float(era15["trades_per_yr"]), float(era21["trades_per_yr"])), 1)
    avg_tpy = round(0.5 * (float(era15["trades_per_yr"]) + float(era21["trades_per_yr"])), 1)
    comb_stress_gp = max(float(stress15["net"]), 0.0) + max(float(stress21["net"]), 0.0)

    tier = "REJECTED"
    fail_reasons: List[str] = []
    if stage.upper() == "HOLDOUT":
        is_strict = bool(
            comb_ann_pct >= 5.00
            and era15["ann_return_pct"] >= 3.00 and era21["ann_return_pct"] >= 3.00
            and era15["calmar"] >= 0.80 and era21["calmar"] >= 0.80 and worst_calmar >= 0.80
            and era15["pf"] >= 1.12 and era21["pf"] >= 1.12
            and era15["trades"] >= 30 and era21["trades"] >= 30
            and stress15["net"] > 0.0 and stress21["net"] > 0.0
        )
        is_hf = bool(
            not is_strict
            and avg_tpy >= 75.0
            and era15["trades_per_yr"] >= 55.0 and era21["trades_per_yr"] >= 55.0
            and comb_ann_pct >= 5.00
            and era15["ann_return_pct"] >= 2.75 and era21["ann_return_pct"] >= 2.75
            and era15["calmar"] >= 0.70 and era21["calmar"] >= 0.70 and worst_calmar >= 0.75
            and era15["pf"] >= 1.10 and era21["pf"] >= 1.10
            and stress15["net"] > 0.0 and stress21["net"] > 0.0
        )
        is_port_comp = bool(
            not is_strict
            and not is_hf
            and comb_ann_pct >= 5.00
            and era15["ann_return_pct"] >= 2.00 and era21["ann_return_pct"] >= 2.00
            and era15["calmar"] >= 0.55 and era21["calmar"] >= 0.55 and worst_calmar >= 0.52
            and era15["pf"] >= 1.10 and era21["pf"] >= 1.10
            and era15["trades"] >= 20 and era21["trades"] >= 20 and (era15["trades"] + era21["trades"]) >= 45
            and stress15["net"] > 0.0 and stress21["net"] > 0.0
        )
        if is_strict:
            tier = "STRICT_DEPLOYABLE"
        elif is_hf:
            tier = "HIGH_FREQ_EXCEPTION"
        elif is_port_comp:
            tier = "PORTFOLIO_COMPONENT"
        else:
            if comb_ann_pct < 5.00:
                fail_reasons.append(f"comb_ann={comb_ann_pct:.2f}%<5.00%")
            if min(era15["ann_return_pct"], era21["ann_return_pct"]) < 3.00:
                fail_reasons.append(f"min_era_ann={min(era15['ann_return_pct'], era21['ann_return_pct']):.2f}%<3.00%")
            if min(era15["calmar"], era21["calmar"], worst_calmar) < 0.80:
                fail_reasons.append(f"min_calmar={min(era15['calmar'], era21['calmar'], worst_calmar):.2f}<0.80")
            if min(era15["pf"], era21["pf"]) < 1.12:
                fail_reasons.append(f"min_pf={min(era15['pf'], era21['pf']):.2f}<1.12")
            if min(era15["trades"], era21["trades"]) < 30:
                fail_reasons.append(f"min_tr={min(era15['trades'], era21['trades'])}<30")
            if stress15["net"] <= 0.0 or stress21["net"] <= 0.0:
                fail_reasons.append("stress_13x_neg")
    else:
        is_strict_d = bool(
            comb_ann_pct >= 4.00
            and era15["ann_return_pct"] >= 2.50 and era21["ann_return_pct"] >= 2.50
            and era15["calmar"] >= 0.70 and era21["calmar"] >= 0.70
            and era15["pf"] >= 1.12 and era21["pf"] >= 1.12
            and era15["trades_per_yr"] >= 9.5 and era21["trades_per_yr"] >= 9.5
            and stress15["net"] > 0.0 and stress21["net"] > 0.0
        )
        is_hf_d = bool(
            not is_strict_d
            and avg_tpy >= 65.0
            and era15["trades_per_yr"] >= 50.0 and era21["trades_per_yr"] >= 50.0
            and comb_ann_pct >= 4.00
            and era15["ann_return_pct"] >= 2.25 and era21["ann_return_pct"] >= 2.25
            and era15["calmar"] >= 0.65 and era21["calmar"] >= 0.65
            and era15["pf"] >= 1.09 and era21["pf"] >= 1.09
            and stress15["net"] > 0.0 and stress21["net"] > 0.0
        )
        is_port_comp_d = bool(
            not is_strict_d
            and not is_hf_d
            and comb_ann_pct >= 3.50
            and era15["ann_return_pct"] >= 1.50 and era21["ann_return_pct"] >= 1.50
            and era15["calmar"] >= 0.50 and era21["calmar"] >= 0.50
            and era15["pf"] >= 1.08 and era21["pf"] >= 1.08
            and era15["trades_per_yr"] >= 5.5 and era21["trades_per_yr"] >= 5.5
            and stress15["net"] > 0.0 and stress21["net"] > 0.0
        )
        if is_strict_d:
            tier = "STRICT_DISC"
        elif is_hf_d:
            tier = "HIGH_FREQ_DISC"
        elif is_port_comp_d:
            tier = "PORTFOLIO_COMPONENT_DISC"
        else:
            if comb_ann_pct < 4.00:
                fail_reasons.append(f"comb_ann={comb_ann_pct:.2f}%<4.00%")
            if min(era15["ann_return_pct"], era21["ann_return_pct"]) < 2.50:
                fail_reasons.append(f"min_era_ann={min(era15['ann_return_pct'], era21['ann_return_pct']):.2f}%<2.50%")
            if min(era15["calmar"], era21["calmar"]) < 0.70:
                fail_reasons.append(f"min_cal={min(era15['calmar'], era21['calmar']):.2f}<0.70")
            if min(era15["pf"], era21["pf"]) < 1.12:
                fail_reasons.append(f"min_pf={min(era15['pf'], era21['pf']):.2f}<1.12")
            if min_tpy < 9.5:
                fail_reasons.append(f"min_tpy={min_tpy:.1f}<9.5")
            if stress15["net"] <= 0.0 or stress21["net"] <= 0.0:
                fail_reasons.append("stress_13x_neg")

    summary: Dict[str, Any] = {
        "comb_ann_return_pct": comb_ann_pct,
        "worst_dd_pct": worst_dd_pct,
        "worst_calmar": worst_calmar,
        "min_trades_per_yr": min_tpy,
        "avg_trades_per_yr": avg_tpy,
        "stress_both_pos": bool(stress15["net"] > 0.0 and stress21["net"] > 0.0 and comb_stress_gp > 0.0),
    }
    if tier == "REJECTED":
        summary["fail_reasons"] = fail_reasons
    return tier, summary


def _calc_stats(pips: np.ndarray, years: float = 1.0) -> Dict[str, Any]:
    n = len(pips)
    if n == 0:
        return {"trades": 0, "wr": 0.0, "pf": 0.0, "net": 0.0, "t": 0.0, "ex3": 0.0, "max_dd": 0.0, "calmar": 0.0}
    net = float(np.sum(pips))
    wr = round(float(np.mean(pips > 0.0) * 100.0), 1)
    gp = float(np.sum(pips[pips > 0.0]))
    gl = float(np.abs(np.sum(pips[pips < 0.0])))
    pf = round(gp / gl, 2) if gl > 0 else (99.0 if gp > 0 else 0.0)
    sd = float(np.std(pips, ddof=1)) if n > 1 else 0.0
    t_stat = round((float(np.mean(pips)) / sd) * np.sqrt(n), 2) if sd > 1e-9 else 0.0
    ex3 = round(float(np.sum(np.sort(pips)[:-3])), 1) if n > 3 else round(net, 1)
    eq = np.cumsum(pips)
    peak = np.maximum.accumulate(np.insert(eq, 0, 0.0))[1:]
    max_dd = float(np.max(peak - eq)) if len(eq) > 0 else 0.0
    ann_net = net / max(years, 0.1)
    calmar = round(ann_net / max(max_dd, 1.0), 2) if max_dd > 0 else (99.0 if net > 0 else 0.0)
    return {"trades": int(n), "wr": wr, "pf": pf, "net": round(net, 1), "t": t_stat, "ex3": ex3, "max_dd": round(max_dd, 1), "calmar": calmar}


def _max_dd_pips(pips: np.ndarray) -> float:
    if len(pips) == 0:
        return 0.0
    eq = np.cumsum(pips)
    peak = np.maximum.accumulate(np.insert(eq, 0, 0.0))[1:]
    return float(np.max(peak - eq))


def _max_dd_pct(ret_pct: np.ndarray) -> float:
    if len(ret_pct) == 0:
        return 0.0
    eq = np.cumsum(ret_pct)
    peak = np.maximum.accumulate(np.insert(eq, 0, 0.0))[1:]
    return float(np.max(peak - eq))


def evaluate_ta_candidate(
    segments: List[Dict[str, Any]],
    seg_signals: List[Tuple[np.ndarray, np.ndarray, np.ndarray]],
    max_spread: Optional[float] = None,
    rollover_flat: int = 0,
    target_risk_usd: float = 0.0,
    min_lot: float = 0.04,
    max_lot: float = 0.50,
) -> Dict[str, Any]:
    """
    Evaluates a candidate across isolated Discovery segments at 1.0x and 1.3x
    spread stress, returning 4-subwindow stats, account % return & Calmar,
    viability tier ('STRICT_DISC'/'HIGH_FREQ_DISC'/'REJECTED'), score, and
    trade timestamps for orthogonal deduplication.
    """
    sym = segments[0]["symbol"]
    sym_u = str(sym).upper()
    is_macro = sym_u in MACRO_13_SYMBOLS
    ps = segments[0]["ps"]
    comm_p, slip_p, stress_slip_p, def_min_lot, def_max_lot = _get_symbol_exec_params(sym)
    effective_stress_slip = stress_slip_p if is_macro else 0.35
    if is_macro and float(min_lot) == 0.04 and float(max_lot) == 0.50:
        min_lot = def_min_lot
        max_lot = def_max_lot
    ms = float(max_spread if max_spread is not None else DEFAULT_SPREAD_LIMITS.get(sym, DEFAULT_SPREAD_LIMITS.get(sym_u, 2.5)))

    p_all, w_all, d_all, ts_all, sl_all, seg_ids_list = [], [], [], [], [], []
    p_stress, w_stress, sl_stress, seg_ids_st_list = [], [], [], []
    for seg_idx, (ctx, (sigs, sl_a, tp_a)) in enumerate(zip(segments, seg_signals)):
        p, w, d, b, sl_t = _sim_segment_bars_with_sl(
            sigs, sl_a, tp_a,
            ctx["bo"], ctx["bh"], ctx["bl"], ctx["bc"],
            ctx["ao"], ctx["ah"], ctx["al"], ctx["ac"],
            ctx["sp"], ctx["c_hr"], ctx["week_end"], ctx["wks"],
            ps, comm_p, slip_p, ms, 1.0, int(rollover_flat),
        )
        p_all.append(p)
        w_all.append(w)
        d_all.append(d)
        sl_all.append(sl_t)
        seg_ids_list.append(np.full(len(p), seg_idx, dtype=np.int8))
        if len(b) > 0:
            ts_all.append(ctx["cm"][b])

        ps_st, ws_st, _, _, sl_st_t = _sim_segment_bars_with_sl(
            sigs, sl_a, tp_a,
            ctx["bo"], ctx["bh"], ctx["bl"], ctx["bc"],
            ctx["ao"], ctx["ah"], ctx["al"], ctx["ac"],
            ctx["sp"], ctx["c_hr"], ctx["week_end"], ctx["wks"],
            ps, comm_p, effective_stress_slip, ms * 1.30, 1.30, int(rollover_flat),
        )
        p_stress.append(ps_st)
        w_stress.append(ws_st)
        sl_stress.append(sl_st_t)
        seg_ids_st_list.append(np.full(len(ps_st), seg_idx, dtype=np.int8))

    pips = np.concatenate(p_all) if p_all else np.empty(0, dtype=np.float64)
    wks = np.concatenate(w_all) if w_all else np.empty(0, dtype=np.int16)
    dirs = np.concatenate(d_all) if d_all else np.empty(0, dtype=np.int8)
    sl_pips = np.concatenate(sl_all) if sl_all else np.empty(0, dtype=np.float64)
    trade_ts = np.concatenate(ts_all) if ts_all else np.empty(0, dtype=np.int64)
    seg_arr = np.concatenate(seg_ids_list) if seg_ids_list else np.empty(0, dtype=np.int8)
    pips_st = np.concatenate(p_stress) if p_stress else np.empty(0, dtype=np.float64)
    wks_st = np.concatenate(w_stress) if w_stress else np.empty(0, dtype=np.int16)
    sl_pips_st = np.concatenate(sl_stress) if sl_stress else np.empty(0, dtype=np.float64)
    seg_arr_st = np.concatenate(seg_ids_st_list) if seg_ids_st_list else np.empty(0, dtype=np.int8)

    if is_macro:
        if len(segments) != 4:
            raise ValueError(f"Expected 4 segments for macro symbol {sym_u}, got {len(segments)}")
        yrs_s = [max(float(ctx.get("years", 1.5)), 0.05) for ctx in segments]
        yrs_a = max(yrs_s[0] + yrs_s[1], 0.1)
        yrs_b = max(yrs_s[2] + yrs_s[3], 0.1)
        yrs_comb = max(yrs_a + yrs_b, 0.1)

    is_10yr = (len(segments) == 4) or bool(np.any(wks > 1000))
    if target_risk_usd > 0.0:
        pip_val = float(PIP_VALUES_USD.get(sym.upper(), 10.0))
        sl_safe = np.maximum(sl_pips, 5.0)
        lots = np.round(np.clip(float(target_risk_usd) / (sl_safe * pip_val), float(min_lot), float(max_lot)), 2)
        ret_pct = (pips * lots * pip_val) / 10000.0 * 100.0
        if is_macro:
            m15 = seg_arr < 2
            m21 = seg_arr >= 2
            ms0 = seg_arr == 0
            ms1 = seg_arr == 1
            ms2 = seg_arr == 2
            ms3 = seg_arr == 3
            dd15_pct = max(_max_dd_pct(ret_pct[ms0]), _max_dd_pct(ret_pct[ms1]))
            dd21_pct = max(_max_dd_pct(ret_pct[ms2]), _max_dd_pct(ret_pct[ms3]))
            dd_comb_pct = max(dd15_pct, dd21_pct)
            comb = compute_account_metrics(pips, sym, years=yrs_comb, entry_sl_pips=sl_pips, target_risk_usd=target_risk_usd, min_lot=min_lot, max_lot=max_lot, override_max_dd_pct=dd_comb_pct)
            st_res = compute_account_metrics(pips_st, sym, years=yrs_comb, entry_sl_pips=sl_pips_st, target_risk_usd=target_risk_usd, min_lot=min_lot, max_lot=max_lot)
            seg_a = compute_account_metrics(pips[m15], sym, years=yrs_a, entry_sl_pips=sl_pips[m15], target_risk_usd=target_risk_usd, min_lot=min_lot, max_lot=max_lot, override_max_dd_pct=dd15_pct)
            seg_b = compute_account_metrics(pips[m21], sym, years=yrs_b, entry_sl_pips=sl_pips[m21], target_risk_usd=target_risk_usd, min_lot=min_lot, max_lot=max_lot, override_max_dd_pct=dd21_pct)
            mst15 = seg_arr_st < 2
            mst21 = seg_arr_st >= 2
            st15 = compute_account_metrics(pips_st[mst15], sym, years=yrs_a, entry_sl_pips=sl_pips_st[mst15], target_risk_usd=target_risk_usd, min_lot=min_lot, max_lot=max_lot)
            st21 = compute_account_metrics(pips_st[mst21], sym, years=yrs_b, entry_sl_pips=sl_pips_st[mst21], target_risk_usd=target_risk_usd, min_lot=min_lot, max_lot=max_lot)
            sub1 = _calc_stats(ret_pct[ms0], years=yrs_s[0])
            sub2 = _calc_stats(ret_pct[ms1], years=yrs_s[1])
            sub3 = _calc_stats(ret_pct[ms2], years=yrs_s[2])
            sub4 = _calc_stats(ret_pct[ms3], years=yrs_s[3])
        elif is_10yr:
            m15 = wks < 1000
            m21 = wks >= 1000
            ms0 = wks <= 80
            ms1 = (wks >= 181) & (wks <= 261)
            ms2 = (wks >= 1001) & (wks <= 1100)
            ms3 = wks >= 1201
            dd15_pct = max(_max_dd_pct(ret_pct[ms0]), _max_dd_pct(ret_pct[ms1]))
            dd21_pct = max(_max_dd_pct(ret_pct[ms2]), _max_dd_pct(ret_pct[ms3]))
            dd_comb_pct = max(dd15_pct, dd21_pct)
            comb = compute_account_metrics(pips, sym, years=361.0 / 52.0, entry_sl_pips=sl_pips, target_risk_usd=target_risk_usd, min_lot=min_lot, max_lot=max_lot, override_max_dd_pct=dd_comb_pct)
            st_res = compute_account_metrics(pips_st, sym, years=361.0 / 52.0, entry_sl_pips=sl_pips_st, target_risk_usd=target_risk_usd, min_lot=min_lot, max_lot=max_lot)
            seg_a = compute_account_metrics(pips[m15], sym, years=161.0 / 52.0, entry_sl_pips=sl_pips[m15], target_risk_usd=target_risk_usd, min_lot=min_lot, max_lot=max_lot, override_max_dd_pct=dd15_pct)
            seg_b = compute_account_metrics(pips[m21], sym, years=200.0 / 52.0, entry_sl_pips=sl_pips[m21], target_risk_usd=target_risk_usd, min_lot=min_lot, max_lot=max_lot, override_max_dd_pct=dd21_pct)
            mst15 = wks_st < 1000
            mst21 = wks_st >= 1000
            st15 = compute_account_metrics(pips_st[mst15], sym, years=161.0 / 52.0, entry_sl_pips=sl_pips_st[mst15], target_risk_usd=target_risk_usd, min_lot=min_lot, max_lot=max_lot)
            st21 = compute_account_metrics(pips_st[mst21], sym, years=200.0 / 52.0, entry_sl_pips=sl_pips_st[mst21], target_risk_usd=target_risk_usd, min_lot=min_lot, max_lot=max_lot)
            sub1 = _calc_stats(ret_pct[ms0], years=80.0 / 52.0)
            sub2 = _calc_stats(ret_pct[ms1], years=81.0 / 52.0)
            sub3 = _calc_stats(ret_pct[ms2], years=100.0 / 52.0)
            sub4 = _calc_stats(ret_pct[ms3], years=100.0 / 52.0)
        else:
            ma = wks <= 100
            mb = wks >= 201
            dd_a_pct = _max_dd_pct(ret_pct[ma])
            dd_b_pct = _max_dd_pct(ret_pct[mb])
            comb = compute_account_metrics(pips, sym, years=200.0 / 52.0, entry_sl_pips=sl_pips, target_risk_usd=target_risk_usd, min_lot=min_lot, max_lot=max_lot, override_max_dd_pct=max(dd_a_pct, dd_b_pct))
            st_res = compute_account_metrics(pips_st, sym, years=200.0 / 52.0, entry_sl_pips=sl_pips_st, target_risk_usd=target_risk_usd, min_lot=min_lot, max_lot=max_lot)
            seg_a = compute_account_metrics(pips[ma], sym, years=100.0 / 52.0, entry_sl_pips=sl_pips[ma], target_risk_usd=target_risk_usd, min_lot=min_lot, max_lot=max_lot, override_max_dd_pct=dd_a_pct)
            seg_b = compute_account_metrics(pips[mb], sym, years=100.0 / 52.0, entry_sl_pips=sl_pips[mb], target_risk_usd=target_risk_usd, min_lot=min_lot, max_lot=max_lot, override_max_dd_pct=dd_b_pct)
            mst_a = wks_st <= 100
            mst_b = wks_st >= 201
            st15 = compute_account_metrics(pips_st[mst_a], sym, years=100.0 / 52.0, entry_sl_pips=sl_pips_st[mst_a], target_risk_usd=target_risk_usd, min_lot=min_lot, max_lot=max_lot)
            st21 = compute_account_metrics(pips_st[mst_b], sym, years=100.0 / 52.0, entry_sl_pips=sl_pips_st[mst_b], target_risk_usd=target_risk_usd, min_lot=min_lot, max_lot=max_lot)
            sub1 = _calc_stats(ret_pct[(wks >= 1) & (wks <= 50)], years=50.0 / 52.0)
            sub2 = _calc_stats(ret_pct[(wks >= 51) & (wks <= 100)], years=50.0 / 52.0)
            sub3 = _calc_stats(ret_pct[(wks >= 201) & (wks <= 250)], years=50.0 / 52.0)
            sub4 = _calc_stats(ret_pct[(wks >= 251) & (wks <= 300)], years=50.0 / 52.0)
        long_s = _calc_stats(ret_pct[dirs == 1])
        short_s = _calc_stats(ret_pct[dirs == -1])
    else:
        if is_macro:
            p15 = pips[seg_arr < 2]
            p21 = pips[seg_arr >= 2]
            p_s0 = pips[seg_arr == 0]
            p_s1 = pips[seg_arr == 1]
            p_s2 = pips[seg_arr == 2]
            p_s3 = pips[seg_arr == 3]

            dd15 = max(_max_dd_pips(p_s0), _max_dd_pips(p_s1))
            dd21 = max(_max_dd_pips(p_s2), _max_dd_pips(p_s3))
            dd_comb = max(dd15, dd21)

            comb = compute_account_metrics(pips, sym, years=yrs_comb, override_max_dd_pips=dd_comb)
            st_res = compute_account_metrics(pips_st, sym, years=yrs_comb)
            seg_a = compute_account_metrics(p15, sym, years=yrs_a, override_max_dd_pips=dd15)
            seg_b = compute_account_metrics(p21, sym, years=yrs_b, override_max_dd_pips=dd21)
            st15 = compute_account_metrics(pips_st[seg_arr_st < 2], sym, years=yrs_a)
            st21 = compute_account_metrics(pips_st[seg_arr_st >= 2], sym, years=yrs_b)

            sub1 = _calc_stats(p_s0, years=yrs_s[0])
            sub2 = _calc_stats(p_s1, years=yrs_s[1])
            sub3 = _calc_stats(p_s2, years=yrs_s[2])
            sub4 = _calc_stats(p_s3, years=yrs_s[3])
        elif is_10yr:
            p15 = pips[wks < 1000]
            p21 = pips[wks >= 1000]
            p_s0 = pips[wks <= 80]
            p_s1 = pips[(wks >= 181) & (wks <= 261)]
            p_s2 = pips[(wks >= 1001) & (wks <= 1100)]
            p_s3 = pips[wks >= 1201]

            dd15 = max(_max_dd_pips(p_s0), _max_dd_pips(p_s1))
            dd21 = max(_max_dd_pips(p_s2), _max_dd_pips(p_s3))
            dd_comb = max(dd15, dd21)

            comb = compute_account_metrics(pips, sym, years=361.0 / 52.0, override_max_dd_pips=dd_comb)
            st_res = compute_account_metrics(pips_st, sym, years=361.0 / 52.0)
            seg_a = compute_account_metrics(p15, sym, years=161.0 / 52.0, override_max_dd_pips=dd15)
            seg_b = compute_account_metrics(p21, sym, years=200.0 / 52.0, override_max_dd_pips=dd21)
            st15 = compute_account_metrics(pips_st[wks_st < 1000], sym, years=161.0 / 52.0)
            st21 = compute_account_metrics(pips_st[wks_st >= 1000], sym, years=200.0 / 52.0)

            sub1 = _calc_stats(p_s0, years=80.0 / 52.0)
            sub2 = _calc_stats(p_s1, years=81.0 / 52.0)
            sub3 = _calc_stats(p_s2, years=100.0 / 52.0)
            sub4 = _calc_stats(p_s3, years=100.0 / 52.0)
        else:
            p_a = pips[wks <= 100]
            p_b = pips[wks >= 201]
            dd_a = _max_dd_pips(p_a)
            dd_b = _max_dd_pips(p_b)
            comb = compute_account_metrics(pips, sym, years=200.0 / 52.0, override_max_dd_pips=max(dd_a, dd_b))
            st_res = compute_account_metrics(pips_st, sym, years=200.0 / 52.0)
            seg_a = compute_account_metrics(p_a, sym, years=100.0 / 52.0, override_max_dd_pips=dd_a)
            seg_b = compute_account_metrics(p_b, sym, years=100.0 / 52.0, override_max_dd_pips=dd_b)
            st15 = compute_account_metrics(pips_st[wks_st <= 100], sym, years=100.0 / 52.0)
            st21 = compute_account_metrics(pips_st[wks_st >= 201], sym, years=100.0 / 52.0)
            sub1 = _calc_stats(pips[(wks >= 1) & (wks <= 50)], years=50.0 / 52.0)
            sub2 = _calc_stats(pips[(wks >= 51) & (wks <= 100)], years=50.0 / 52.0)
            sub3 = _calc_stats(pips[(wks >= 201) & (wks <= 250)], years=50.0 / 52.0)
            sub4 = _calc_stats(pips[(wks >= 251) & (wks <= 300)], years=50.0 / 52.0)

        long_s = _calc_stats(pips[dirs == 1])
        short_s = _calc_stats(pips[dirs == -1])
    sub_pfs = [sub1["pf"], sub2["pf"], sub3["pf"], sub4["pf"]]
    subs_ok_102 = sum(1 for x in sub_pfs if x >= 1.02)

    tier_raw, viability = grade_dual_era_viability(seg_a, seg_b, st15, st21, stage="DISCOVERY")
    struct_ok_strict = bool(
        subs_ok_102 >= 3 and min(sub_pfs) >= 0.68
        and comb["ex3"] > 0.0 and comb["t"] >= 1.72
        and seg_a["t"] >= 0.95 and seg_b["t"] >= 0.95
        and long_s["trades"] >= 10 and short_s["trades"] >= 10
        and long_s["pf"] >= 0.80 and short_s["pf"] >= 0.80
        and st_res["net"] > 0.0
    )
    struct_ok_pc = bool(
        subs_ok_102 >= 3 and min(sub_pfs) >= 0.58
        and comb["ex3"] > 0.0 and comb["t"] >= 1.45
        and seg_a["t"] >= 0.75 and seg_b["t"] >= 0.75
        and long_s["trades"] >= 7 and short_s["trades"] >= 7
        and long_s["pf"] >= 0.75 and short_s["pf"] >= 0.75
        and st_res["net"] > 0.0
    )
    if tier_raw in ("STRICT_DISC", "HIGH_FREQ_DISC") and struct_ok_strict:
        tier = tier_raw
    elif tier_raw != "REJECTED" and struct_ok_pc:
        tier = "PORTFOLIO_COMPONENT_DISC"
    else:
        tier = "REJECTED"
        if not struct_ok_pc:
            fr = list(viability.get("fail_reasons", []))
            if subs_ok_102 < 3 or min(sub_pfs) < 0.58:
                fr.append(f"subs={subs_ok_102}/4(min={min(sub_pfs):.2f})")
            if comb["ex3"] <= 0.0:
                fr.append("ex3<=0")
            if comb["t"] < 1.45 or seg_a["t"] < 0.75 or seg_b["t"] < 0.75:
                fr.append(f"t={comb['t']:.2f}(15:{seg_a['t']:.2f},21:{seg_b['t']:.2f})")
            if long_s["trades"] < 7 or short_s["trades"] < 7 or long_s["pf"] < 0.75 or short_s["pf"] < 0.75:
                fr.append(f"dir(L:{long_s['trades']}t/{long_s['pf']:.2f},S:{short_s['trades']}t/{short_s['pf']:.2f})")
            viability["fail_reasons"] = fr
    diag_score = round(
        min(seg_a["ann_return_pct"], seg_b["ann_return_pct"])
        * max(min(seg_a["calmar"], seg_b["calmar"]), 0.05),
        2,
    )

    if tier != "REJECTED":
        score = round(
            min(seg_a["calmar"], seg_b["calmar"])
            * min(seg_a["ann_return_pct"], seg_b["ann_return_pct"])
            * np.sqrt(max(comb["t"], 1.0)),
            2,
        )
    else:
        score = 0.0

    return {
        "tier": tier,
        "score": score,
        "diag_score": diag_score,
        "viability": viability,
        "combined": comb,
        "seg_a": seg_a,
        "seg_b": seg_b,
        "sub1": sub1,
        "sub2": sub2,
        "sub3": sub3,
        "sub4": sub4,
        "stress_13x": st_res,
        "stress_15_19": st15,
        "stress_21_26": st21,
        "long": long_s,
        "short": short_s,
        "trade_ts": [int(x) for x in trade_ts],
    }


def smoke_test_rendered_strategy(code_str: str, symbol: str = "GBPUSD") -> Dict[str, Any]:
    """
    Compiles rendered standalone strategy code in memory, executes it on a 6,000-tick
    oscillating TICK_DTYPE stream, and verifies prefix-truncation causality on up to
    3 emitted signals (0 violations required).
    """
    sym = symbol.upper()
    if sym in MACRO_13_SYMBOLS:
        from ta_edge_sop.four_frontiers.dukascopy_macro_miner import register_macro_miner_specs
        register_macro_miner_specs()

    ns: Dict[str, Any] = {"__name__": "ta_smoke_mod", "__file__": str(ROOT_DIR / "v5.0" / "ta_smoke.py")}
    exec(compile(code_str, "<ta_smoke>", "exec"), ns)
    strat_cls = ns.get("Strategy")
    if strat_cls is None:
        raise ValueError("Rendered strategy missing `Strategy` alias")

    ps = PIP_SIZES.get(sym, 0.0001)
    inst = strat_cls(symbol=sym, asset=sym, pip_size=ps)

    ts0 = int(pd.Timestamp("2025-01-20T00:00:00Z").timestamp() * 1000)
    n = 12000
    ticks = np.zeros(n, dtype=TICK_DTYPE)
    ticks["timestamp"] = ts0 + np.arange(n, dtype=np.int64) * 300_000  # 5-min spacing (~41.7 days)
    if ps == 0.01:
        base, amp = 150.0, 3.2
    elif ps >= 0.05:
        base = max(150.0, 15000.0 * ps)
        amp = base * 0.022
    elif 0.0005 < ps <= 0.002:
        base, amp = 3.5, 0.08
    else:
        base, amp = 1.25, 0.032
    mid = (
        base
        + amp * np.sin(np.linspace(0.0, 22.0 * np.pi, n))
        + 0.35 * amp * np.cos(np.linspace(0.0, 47.0 * np.pi, n))
        + 0.45 * amp * (np.sin(np.linspace(0.0, 95.0 * np.pi, n)) ** 3)
    )
    half_sp = (1.0 * ps) * 0.5
    ticks["bid"] = mid - half_sp
    ticks["ask"] = mid + half_sp

    res = inst.generate_signals(ticks)
    sigs = res[0]
    sl_a = res[1]
    tp_a = res[2]
    nz = np.where(sigs != 0)[0]

    violations = 0
    tested = 0
    for idx in nz[:3]:
        tested += 1
        tr_res = inst.generate_signals(ticks[: idx + 1].copy())
        if int(tr_res[0][idx]) != int(sigs[idx]):
            violations += 1
        if abs(float(tr_res[1][idx]) - float(sl_a[idx])) > 1e-9:
            violations += 1
        if abs(float(tr_res[2][idx]) - float(tp_a[idx])) > 1e-9:
            violations += 1

    return {
        "ok": violations == 0,
        "emitted_signals": int(len(nz)),
        "tested_signals": tested,
        "violations": violations,
    }


def load_existing_fleet_seeds(path: Optional[Path] = None) -> Dict[str, List[Dict[str, Any]]]:
    """
    Loads Discovery trade timestamps of existing certified strategies so miners and
    pipelines can filter out >=50% same-symbol clones before Holdout verification.
    """
    import json

    candidates: List[Path] = []
    if path is not None:
        candidates.append(Path(path))
    env_p = os.environ.get("TA_FLEET_SEEDS_JSON", "").strip()
    if env_p:
        candidates.append(Path(env_p))
    candidates.extend([
        ROOT_DIR / "results" / "ta_edge_sop" / "existing_verified_discovery_ts.json",
        _resolve_disc_m15_dir() / "existing_verified_discovery_ts.json",
    ])
    for p in candidates:
        if p.exists():
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                by_sym = data.get("by_symbol", data)
                if isinstance(by_sym, dict):
                    return {str(k).upper(): list(v) for k, v in by_sym.items() if isinstance(v, list)}
            except Exception:
                continue
    return {}


def max_same_symbol_seed_overlap_pct(
    symbol: str,
    trade_ts: List[int],
    seeds: Dict[str, List[Dict[str, Any]]],
    tol_ms: int = 30 * 60_000,
) -> Tuple[float, str]:
    """
    Returns `(max_symmetric_overlap_pct, closest_strategy_id)` against existing
    verified strategies on the same symbol (Discovery Weeks 1..100 + 201..300).
    """
    sym_seeds = seeds.get(symbol.upper(), [])
    if not trade_ts or not sym_seeds:
        return 0.0, ""
    a = np.sort(np.asarray(trade_ts, dtype=np.int64))
    best_ov = 0.0
    best_id = ""
    for entry in sym_seeds:
        ts_b = entry.get("entry_ts", [])
        if not ts_b:
            continue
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
        ov = 100.0 * float(matched) / float(len(small))
        if ov > best_ov:
            best_ov = ov
            best_id = str(entry.get("strategy_id", ""))
    return round(best_ov, 1), best_id
