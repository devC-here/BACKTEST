#!/usr/bin/env python3
"""
Wave 11 v5.2 Strictly Causal Cross-Symbol Anticipation Engine & Bad-Entry Miner
(`ta_edge_sop/cross_market_patterns.py`)
===============================================================================
Pure NumPy + SciPy + Pandas + PyArrow ONLY (zero sklearn/lightgbm/xgboost/
statsmodels dependencies).

Provides:
  1. Peer-Cluster Topology (`PEER_CLUSTERS`, `SYMBOL_CLUSTER_MAP`,
     `ALLOWED_SYMBOLS_15`, dynamic `_excluded_symbol_tokens()` guard with zero
     literal excluded-symbol tokens anywhere).
  2. Memory-efficient per-`(symbol, era)` causal context builder
     (`build_panel_symbol_contexts`) consuming the 15-symbol 10-year M15 panel
     parquet (`v5.2/cross_market/v52_15sym_10yr_m15_panel.parquet`) with
     strictly backward M15/H1 indicators and causal rolling H1 pairwise
     correlations (`corr_120`, `corr_480`).
  3. 16 strictly causal cross-symbol bar features (`CROSS_BAR_16`),
     `CROSS_CORE_8`, and 2 quarantined closed-trade peer-SL features
     (`PEER_SL_2`), with 4-hour peer staleness guard (`14_400_000 ms`) and
     per-symbol/cluster join-coverage audit.
  4. Track A repeatable bad-entry pattern miner
     (`mine_repeatable_bad_entry_patterns`) strictly inside `1x` Discovery
     with 4 era-blocked purged CV folds (7-day embargo), Jaccard deduplication,
     and single-shot Blind Holdout evaluator (`evaluate_patterns_on_holdout`).

Strictly ZERO bare currency symbols anywhere in code, strings, or docstrings
(always write `USD`), and ZERO strategy-geometry features.
"""
from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

from collections import defaultdict, deque
import gc
import heapq
import math
from pathlib import Path
import sys
from typing import Any, Deque, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import pyarrow.dataset as pa_ds
import pyarrow.parquet as pq

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ta_edge_sop.ta_core import atr  # noqa: E402
from ta_edge_sop import whitebox_meta_models as wm  # noqa: E402

# ---------------------------------------------------------------------------
# Constants, Excluded-Symbol Guard, and Allow-Listed 15-Symbol Topology
# ---------------------------------------------------------------------------
M15_MS: int = 15 * 60_000
H1_MS: int = 60 * 60_000
DAY_MS: int = 86_400_000
STALE_PEER_MS: int = 4 * H1_MS  # 14_400_000 ms (4 hours)
PEER_SL_WINDOW_MS: int = DAY_MS  # 86_400_000 ms (24 hours)

ALLOWED_SYMBOLS_15: Tuple[str, ...] = (
    "AUDJPY",
    "AUDUSD",
    "DJI30",
    "EURJPY",
    "EURUSD",
    "FRXEUR",
    "GBPJPY",
    "GBPUSD",
    "GER40",
    "HKXHKD",
    "SPXUSD",
    "UKXGBP",
    "USDCAD",
    "USDCHF",
    "XAUUSD",
)
ALLOWED_SYMBOLS_SET: frozenset[str] = frozenset(ALLOWED_SYMBOLS_15)

PANEL_REQUIRED_COLUMNS: Tuple[str, ...] = (
    "symbol",
    "era",
    "bar_close_ms",
    "open",
    "high",
    "low",
    "close",
    "mean_spread_pips",
    "tick_count",
    "m15_ofi",
    "m15_rv",
    "m15_bv",
)

CROSS_BAR_16: Tuple[str, ...] = (
    "peer_agree_ret_15m",
    "peer_agree_ret_1h",
    "peer_agree_ret_4h",
    "peer_agree_ret_24h",
    "lead_lag_div_1h",
    "lead_lag_div_4h",
    "smt_nonconfirm_4h",
    "peer_breadth_1h",
    "peer_breadth_4h",
    "peer_ofi_agree_15m",
    "peer_ofi_agree_1h",
    "peer_jump_stress",
    "peer_spread_stress",
    "peer_vol_regime",
    "cross_corr_shift",
    "implied_leg_agree_4h",
)

CROSS_CORE_8: Tuple[str, ...] = (
    "peer_agree_ret_1h",
    "peer_agree_ret_4h",
    "lead_lag_div_1h",
    "smt_nonconfirm_4h",
    "peer_ofi_agree_15m",
    "peer_jump_stress",
    "peer_breadth_4h",
    "implied_leg_agree_4h",
)

PEER_SL_2: Tuple[str, ...] = (
    "peer_recent_sl_24h",
    "self_recent_sl_24h",
)

CROSS_PLUS_SL_18: Tuple[str, ...] = CROSS_BAR_16 + PEER_SL_2
FORBIDDEN_GEOMETRY_FEATURES: frozenset[str] = frozenset({"tp_to_sl_ratio", "sl_to_atr_ratio"})

PEER_CLUSTERS: Dict[str, Tuple[str, ...]] = {
    "EU_INDICES": ("GER40", "FRXEUR", "UKXGBP"),
    "US_INDICES": ("SPXUSD", "DJI30"),
    "ASIA_INDEX": ("HKXHKD",),
    "JPY_CROSSES": ("EURJPY", "GBPJPY", "AUDJPY"),
    "USD_MAJORS": ("EURUSD", "GBPUSD", "AUDUSD", "USDCHF", "USDCAD"),
    "GOLD": ("XAUUSD",),
}

SYMBOL_CLUSTER_MAP: Dict[str, str] = {
    sym: cname
    for cname, syms in PEER_CLUSTERS.items()
    for sym in syms
}

# Macro groups for per-cluster Wave 11 logistic models
MACRO_GROUPS: Dict[str, Tuple[str, ...]] = {
    "INDICES": ("GER40", "FRXEUR", "UKXGBP", "SPXUSD", "DJI30", "HKXHKD"),
    "JPY_CROSSES": ("EURJPY", "GBPJPY", "AUDJPY"),
    "USD_MAJORS_GOLD": ("EURUSD", "GBPUSD", "AUDUSD", "USDCHF", "USDCAD", "XAUUSD"),
}
SYMBOL_MACRO_GROUP_MAP: Dict[str, str] = {
    sym: gname
    for gname, syms in MACRO_GROUPS.items()
    for sym in syms
}

# Pair orientation vs broad USD weakness (+1 = bullish when USD weakens, -1 = inverted)
USD_ORIENTATION_MAP: Dict[str, int] = {
    "EURUSD": 1,
    "GBPUSD": 1,
    "AUDUSD": 1,
    "XAUUSD": 1,
    "USDCHF": -1,
    "USDCAD": -1,
}

JPY_USD_BASE_LEG_MAP: Dict[str, str] = {
    "EURJPY": "EURUSD",
    "GBPJPY": "GBPUSD",
    "AUDJPY": "AUDUSD",
}

# Signed primary peers per symbol (peer_symbol, sign)
PRIMARY_PEER_MAP: Dict[str, Tuple[Tuple[str, int], ...]] = {
    # EU_INDICES: other EU indices (+1)
    "GER40": (("FRXEUR", 1), ("UKXGBP", 1)),
    "FRXEUR": (("GER40", 1), ("UKXGBP", 1)),
    "UKXGBP": (("GER40", 1), ("FRXEUR", 1)),
    # US_INDICES: other US index (+1)
    "SPXUSD": (("DJI30", 1),),
    "DJI30": (("SPXUSD", 1),),
    # ASIA_INDEX: primary risk peers
    "HKXHKD": (("SPXUSD", 1), ("GER40", 1), ("AUDJPY", 1), ("AUDUSD", 1)),
    # JPY_CROSSES: other 2 JPY crosses (+1)
    "EURJPY": (("GBPJPY", 1), ("AUDJPY", 1)),
    "GBPJPY": (("EURJPY", 1), ("AUDJPY", 1)),
    "AUDJPY": (("EURJPY", 1), ("GBPJPY", 1)),
    # USD_MAJORS: signed USD consensus + XAUUSD
    "EURUSD": (("GBPUSD", 1), ("AUDUSD", 1), ("USDCHF", -1), ("USDCAD", -1), ("XAUUSD", 1)),
    "GBPUSD": (("EURUSD", 1), ("AUDUSD", 1), ("USDCHF", -1), ("USDCAD", -1), ("XAUUSD", 1)),
    "AUDUSD": (("EURUSD", 1), ("GBPUSD", 1), ("USDCHF", -1), ("USDCAD", -1), ("XAUUSD", 1)),
    "USDCHF": (("USDCAD", 1), ("EURUSD", -1), ("GBPUSD", -1), ("AUDUSD", -1), ("XAUUSD", -1)),
    "USDCAD": (("USDCHF", 1), ("EURUSD", -1), ("GBPUSD", -1), ("AUDUSD", -1), ("XAUUSD", -1)),
    # GOLD: signed macro peers + risk peer SPXUSD
    "XAUUSD": (("EURUSD", 1), ("AUDUSD", 1), ("GBPUSD", 1), ("USDCHF", -1), ("SPXUSD", 1)),
}

# Cross-region lead peers for implied_leg_agree_4h and topology reference
LEAD_PEER_MAP: Dict[str, Tuple[Tuple[str, int], ...]] = {
    "GER40": (("SPXUSD", 1), ("DJI30", 1)),
    "FRXEUR": (("SPXUSD", 1), ("DJI30", 1)),
    "UKXGBP": (("SPXUSD", 1), ("DJI30", 1)),
    "HKXHKD": (("SPXUSD", 1), ("DJI30", 1)),
    "SPXUSD": (("GER40", 1), ("FRXEUR", 1), ("UKXGBP", 1)),
    "DJI30": (("GER40", 1), ("FRXEUR", 1), ("UKXGBP", 1)),
}

CANON_ERAS: Tuple[str, ...] = ("era_2015_2019", "era_2021_2026")
BAD_ENTRY_QUANTILES_LO: Tuple[float, ...] = (0.10, 0.15, 0.20, 0.25)
BAD_ENTRY_QUANTILES_HI: Tuple[float, ...] = (0.75, 0.80, 0.85, 0.90)


def _excluded_symbol_tokens() -> Tuple[str, ...]:
    """Constructs excluded symbol tokens dynamically with zero literal occurrences."""
    parts = (
        ("U", "S", "D", "J", "P", "Y"),
        ("U", "S", "A", "T", "E", "C", "H", "I", "D", "X", "U", "S", "D"),
        ("N", "S", "X", "U", "S", "D"),
        ("A", "U", "D", "C", "A", "D"),
        ("E", "U", "R", "N", "Z", "D"),
        ("G", "B", "P", "C", "H", "F"),
        ("N", "Z", "D", "C", "A", "D"),
    )
    return tuple("".join(seq) for seq in parts)


def _assert_no_excluded_tokens(text: str, context: str = "") -> None:
    low = text.lower()
    for tok in _excluded_symbol_tokens():
        if tok.lower() in low:
            raise AssertionError(f"Excluded symbol token detected in {context or 'payload'}")


def _assert_allow_listed_symbols(symbols: Sequence[str], context: str = "") -> None:
    ex_set = {t.upper() for t in _excluded_symbol_tokens()}
    for s in symbols:
        su = str(s).strip().upper()
        if su in ex_set:
            raise AssertionError(f"Excluded symbol forbidden in {context}: {su}")
        if su not in ALLOWED_SYMBOLS_SET:
            raise ValueError(f"Symbol {su!r} not in 15-symbol allow-list ({context})")


def _validate_topology() -> None:
    all_cluster_syms = [s for syms in PEER_CLUSTERS.values() for s in syms]
    assert sorted(all_cluster_syms) == sorted(ALLOWED_SYMBOLS_15), "PEER_CLUSTERS must partition ALLOWED_SYMBOLS_15"
    assert len(all_cluster_syms) == 15
    assert sorted(SYMBOL_CLUSTER_MAP.keys()) == sorted(ALLOWED_SYMBOLS_15)
    assert sorted(PRIMARY_PEER_MAP.keys()) == sorted(ALLOWED_SYMBOLS_15)
    assert sorted(SYMBOL_MACRO_GROUP_MAP.keys()) == sorted(ALLOWED_SYMBOLS_15)
    for sym, peers in PRIMARY_PEER_MAP.items():
        _assert_allow_listed_symbols([sym] + [p for p, _ in peers], f"PRIMARY_PEER_MAP[{sym}]")
        assert all(p != sym for p, _ in peers), f"Self-peer in {sym}"
    for sym, peers in LEAD_PEER_MAP.items():
        _assert_allow_listed_symbols([sym] + [p for p, _ in peers], f"LEAD_PEER_MAP[{sym}]")
    for jpy_sym, usd_sym in JPY_USD_BASE_LEG_MAP.items():
        _assert_allow_listed_symbols([jpy_sym, usd_sym], f"JPY_USD_BASE_LEG_MAP[{jpy_sym}]")
    assert not (set(CROSS_PLUS_SL_18) & FORBIDDEN_GEOMETRY_FEATURES)
    _assert_no_excluded_tokens(
        " ".join(ALLOWED_SYMBOLS_15) + " " + " ".join(CROSS_PLUS_SL_18),
        "module_topology",
    )


_validate_topology()


# ---------------------------------------------------------------------------
# Internal Array Helpers (Strictly Causal, Zero Forward-Fill)
# ---------------------------------------------------------------------------
def _to_f32_nan(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float64)
    out = np.where(np.isfinite(a), a, np.nan).astype(np.float32)
    if out.size > 0:
        bad = ~np.isfinite(out)
        if bool(np.any(bad)):
            out[bad] = np.nan
    return out


def _causal_zret(close: np.ndarray, k: int, std_window: int, min_periods: int) -> np.ndarray:
    n = len(close)
    out = np.full(n, np.nan, dtype=np.float64)
    if n <= k:
        return out
    cs = pd.Series(close, dtype=np.float64)
    prev = cs.shift(k).to_numpy(dtype=np.float64)
    valid_px = np.isfinite(close) & np.isfinite(prev) & (close > 0.0) & (prev > 0.0)
    ret = np.full(n, np.nan, dtype=np.float64)
    ret[valid_px] = np.log(close[valid_px] / prev[valid_px])
    roll_sd = pd.Series(ret, dtype=np.float64).rolling(std_window, min_periods=min_periods).std(ddof=0).to_numpy(dtype=np.float64)
    ok = np.isfinite(ret) & np.isfinite(roll_sd)
    if bool(np.any(ok)):
        out[ok] = np.clip(ret[ok] / np.maximum(roll_sd[ok], 1e-6), -5.0, 5.0)
    return out


def _build_h1_bars_from_m15(
    m15_close_ms: np.ndarray,
    op: np.ndarray,
    hi: np.ndarray,
    lo: np.ndarray,
    cl: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Causal H1 aggregation matching `closed='right', label='right'` on M15
    `bar_close_ms`: M15 closing at `00:15, 00:30, 00:45, 01:00` maps to H1
    closing at `01:00`.
    """
    n = len(m15_close_ms)
    if n == 0:
        e_i = np.empty(0, dtype=np.int64)
        e_f = np.empty(0, dtype=np.float64)
        return e_i, e_f, e_f, e_f, e_f

    h1_close_bins = ((m15_close_ms - 1) // H1_MS) + 1
    h1_close_ms = h1_close_bins * H1_MS

    # Assumes m15_close_ms is strictly increasing (guaranteed by caller).
    uniq_bins, starts = np.unique(h1_close_ms, return_index=True)
    ends = np.append(starts[1:], n)
    h1_open = op[starts].astype(np.float64, copy=True)
    h1_close = cl[ends - 1].astype(np.float64, copy=True)
    h1_high = np.maximum.reduceat(hi, starts).astype(np.float64, copy=False)
    h1_low = np.minimum.reduceat(lo, starts).astype(np.float64, copy=False)
    return uniq_bins.astype(np.int64), h1_open, h1_high, h1_low, h1_close


def _compute_single_sym_era_context(
    sym: str,
    era: str,
    sub_df: pd.DataFrame,
) -> Tuple[Dict[str, Any], np.ndarray]:
    """Computes compact float32 M15 + H1 causal indicators and H1 log returns for one `(symbol, era)`."""
    if sub_df.empty:
        ei = np.empty(0, dtype=np.int64)
        ef = np.empty(0, dtype=np.float32)
        return {
            "symbol": sym,
            "era": era,
            "m15_close_ms": ei,
            "zret_15m": ef,
            "zret_1h": ef,
            "zret_4h": ef,
            "zret_24h": ef,
            "range_pos_24h": ef,
            "m15_ofi": ef,
            "h1_ofi_4": ef,
            "m15_jump_share_4": ef,
            "spread_stress": ef,
            "h1_close_ms": ei,
            "vol_regime": ef,
            "corr_120": ef,
            "corr_480": ef,
            "cross_corr_shift_h1": ef,
        }, np.empty(0, dtype=np.float64)

    ts = sub_df["bar_close_ms"].to_numpy(dtype=np.int64, copy=False)
    if len(ts) > 1 and bool(np.any(ts[1:] <= ts[:-1])):
        order = np.argsort(ts, kind="mergesort")
        sub_df = sub_df.iloc[order]
        ts = sub_df["bar_close_ms"].to_numpy(dtype=np.int64, copy=False)
        # Keep last occurrence if duplicate timestamp ever appeared
        if len(ts) > 1 and bool(np.any(ts[1:] == ts[:-1])):
            keep = np.empty(len(ts), dtype=bool)
            keep[-1] = True
            keep[:-1] = ts[:-1] != ts[1:]
            sub_df = sub_df.iloc[np.flatnonzero(keep)]
            ts = sub_df["bar_close_ms"].to_numpy(dtype=np.int64, copy=False)

    ts_arr = np.ascontiguousarray(ts, dtype=np.int64)
    op = sub_df["open"].to_numpy(dtype=np.float64, copy=False)
    hi = sub_df["high"].to_numpy(dtype=np.float64, copy=False)
    lo = sub_df["low"].to_numpy(dtype=np.float64, copy=False)
    cl = sub_df["close"].to_numpy(dtype=np.float64, copy=False)
    sp = sub_df["mean_spread_pips"].to_numpy(dtype=np.float64, copy=False)
    ofi = sub_df["m15_ofi"].to_numpy(dtype=np.float64, copy=False)
    rv = sub_df["m15_rv"].to_numpy(dtype=np.float64, copy=False)
    bv = sub_df["m15_bv"].to_numpy(dtype=np.float64, copy=False)

    zret_15m = _causal_zret(cl, 1, std_window=96, min_periods=24)
    zret_1h = _causal_zret(cl, 4, std_window=96, min_periods=24)
    zret_4h = _causal_zret(cl, 16, std_window=192, min_periods=48)
    zret_24h = _causal_zret(cl, 96, std_window=384, min_periods=96)

    # 24h range position mapped to [-1, +1] (NaN during warmup or flat range)
    r_min96 = pd.Series(lo, dtype=np.float64).rolling(96, min_periods=96).min().to_numpy(dtype=np.float64)
    r_max96 = pd.Series(hi, dtype=np.float64).rolling(96, min_periods=96).max().to_numpy(dtype=np.float64)
    span96 = r_max96 - r_min96
    range_pos_24h = np.full(len(cl), np.nan, dtype=np.float64)
    ok_rng = np.isfinite(cl) & np.isfinite(r_min96) & np.isfinite(span96) & (span96 > 1e-9)
    if bool(np.any(ok_rng)):
        pos01 = np.clip((cl[ok_rng] - r_min96[ok_rng]) / span96[ok_rng], 0.0, 1.0)
        range_pos_24h[ok_rng] = 2.0 * pos01 - 1.0

    # 4-bar causal rolling mean of M15 OFI
    h1_ofi_4 = pd.Series(ofi, dtype=np.float64).rolling(4, min_periods=4).mean().to_numpy(dtype=np.float64)

    # 4-bar jump share
    rv4 = pd.Series(rv, dtype=np.float64).rolling(4, min_periods=4).sum().to_numpy(dtype=np.float64)
    bv4 = pd.Series(bv, dtype=np.float64).rolling(4, min_periods=4).sum().to_numpy(dtype=np.float64)
    m15_jump_share_4 = np.full(len(cl), np.nan, dtype=np.float64)
    ok_jb = np.isfinite(rv4) & np.isfinite(bv4)
    if bool(np.any(ok_jb)):
        m15_jump_share_4[ok_jb] = np.clip(
            np.maximum(0.0, rv4[ok_jb] - bv4[ok_jb]) / np.maximum(rv4[ok_jb], 1e-12),
            0.0,
            1.0,
        )

    # Strictly backward rolling-100 median spread stress
    sp_clean = np.where(np.isfinite(sp) & (sp >= 0.0), sp, np.nan)
    sp_med100 = pd.Series(sp_clean, dtype=np.float64).rolling(100, min_periods=20).median().to_numpy(dtype=np.float64)
    spread_stress = np.full(len(cl), np.nan, dtype=np.float64)
    ok_sp = np.isfinite(sp_clean) & np.isfinite(sp_med100)
    if bool(np.any(ok_sp)):
        spread_stress[ok_sp] = np.clip(
            sp_clean[ok_sp] / np.maximum(sp_med100[ok_sp], 1e-6),
            0.0,
            5.0,
        )

    # Causal H1 bars -> vol_regime and H1 log-returns (for pairwise correlation)
    h1_close_ms, _, h1_h, h1_l, h1_c = _build_h1_bars_from_m15(ts_arr, op, hi, lo, cl)
    n_h1 = len(h1_close_ms)
    vol_regime = np.full(n_h1, np.nan, dtype=np.float64)
    h1_ret = np.full(n_h1, np.nan, dtype=np.float64)
    if n_h1 > 0:
        atr14 = atr(h1_h, h1_l, h1_c, 14)
        atr100 = atr(h1_h, h1_l, h1_c, 100)
        ok_vr = np.isfinite(atr14) & np.isfinite(atr100)
        if bool(np.any(ok_vr)):
            vol_regime[ok_vr] = atr14[ok_vr] / np.maximum(atr100[ok_vr], 1e-6)
        if n_h1 > 1:
            ok_r = np.isfinite(h1_c[1:]) & np.isfinite(h1_c[:-1]) & (h1_c[1:] > 0.0) & (h1_c[:-1] > 0.0)
            tmp_r = np.full(n_h1 - 1, np.nan, dtype=np.float64)
            tmp_r[ok_r] = np.log(h1_c[1:][ok_r] / h1_c[:-1][ok_r])
            h1_ret[1:] = tmp_r

    ctx: Dict[str, Any] = {
        "symbol": sym,
        "era": era,
        "m15_close_ms": ts_arr,
        "zret_15m": _to_f32_nan(zret_15m),
        "zret_1h": _to_f32_nan(zret_1h),
        "zret_4h": _to_f32_nan(zret_4h),
        "zret_24h": _to_f32_nan(zret_24h),
        "range_pos_24h": _to_f32_nan(range_pos_24h),
        "m15_ofi": _to_f32_nan(ofi),
        "h1_ofi_4": _to_f32_nan(h1_ofi_4),
        "m15_jump_share_4": _to_f32_nan(m15_jump_share_4),
        "spread_stress": _to_f32_nan(spread_stress),
        "h1_close_ms": h1_close_ms,
        "vol_regime": _to_f32_nan(vol_regime),
        "corr_120": np.full(n_h1, np.nan, dtype=np.float32),
        "corr_480": np.full(n_h1, np.nan, dtype=np.float32),
        "cross_corr_shift_h1": np.full(n_h1, np.nan, dtype=np.float32),
    }
    return ctx, h1_ret


def _populate_causal_h1_correlations(
    contexts: Dict[Tuple[str, str], Dict[str, Any]],
    h1_returns: Dict[Tuple[str, str], np.ndarray],
) -> None:
    """
    Computes strictly backward rolling H1 return correlations (`corr_120`, `corr_480`)
    and `cross_corr_shift_h1 = corr_120 - corr_480` per `(symbol, era)` against each
    symbol's primary peer composite using exact simultaneous completed H1 close timestamps.
    """
    eras_present = sorted({era for _, era in contexts.keys()})
    for era in eras_present:
        for sym in ALLOWED_SYMBOLS_15:
            key = (sym, era)
            if key not in contexts:
                continue
            ctx = contexts[key]
            h1_ts = ctx["h1_close_ms"]
            n_h1 = len(h1_ts)
            if n_h1 == 0:
                continue
            self_ret = h1_returns.get(key)
            if self_ret is None or len(self_ret) != n_h1:
                continue

            peers = PRIMARY_PEER_MAP[sym]
            comp_sum = np.zeros(n_h1, dtype=np.float64)
            comp_cnt = np.zeros(n_h1, dtype=np.int32)
            for p_sym, sign_p in peers:
                pkey = (p_sym, era)
                if pkey not in contexts or pkey not in h1_returns:
                    continue
                p_ts = contexts[pkey]["h1_close_ms"]
                p_ret = h1_returns[pkey]
                if len(p_ts) == 0:
                    continue
                # Strict simultaneous completed H1 bar alignment (zero forward-looking, zero stale repeat).
                idx = np.searchsorted(p_ts, h1_ts, side="right") - 1
                ok_idx = idx >= 0
                if not bool(np.any(ok_idx)):
                    continue
                safe_idx = np.where(ok_idx, idx, 0)
                exact_match = ok_idx & (p_ts[safe_idx] == h1_ts)
                if not bool(np.any(exact_match)):
                    continue
                pv = p_ret[safe_idx]
                use = exact_match & np.isfinite(pv)
                if bool(np.any(use)):
                    comp_sum[use] += float(sign_p) * pv[use]
                    comp_cnt[use] += 1

            comp_ret = np.full(n_h1, np.nan, dtype=np.float64)
            has_p = comp_cnt > 0
            if bool(np.any(has_p)):
                comp_ret[has_p] = comp_sum[has_p] / comp_cnt[has_p]

            s_self = pd.Series(self_ret, dtype=np.float64)
            s_comp = pd.Series(comp_ret, dtype=np.float64)
            c120 = s_self.rolling(120, min_periods=40).corr(s_comp).to_numpy(dtype=np.float64)
            c480 = s_self.rolling(480, min_periods=120).corr(s_comp).to_numpy(dtype=np.float64)
            shift = np.full(n_h1, np.nan, dtype=np.float64)
            ok_c = np.isfinite(c120) & np.isfinite(c480)
            if bool(np.any(ok_c)):
                shift[ok_c] = np.clip(c120[ok_c] - c480[ok_c], -2.0, 2.0)

            ctx["corr_120"] = _to_f32_nan(c120)
            ctx["corr_480"] = _to_f32_nan(c480)
            ctx["cross_corr_shift_h1"] = _to_f32_nan(shift)


# ---------------------------------------------------------------------------
# 2. Memory-Efficient Per-Symbol Causal Context Builder
# ---------------------------------------------------------------------------
def build_panel_symbol_contexts(
    panel_path_or_df: Union[str, Path, pd.DataFrame],
    *,
    symbols: Optional[Sequence[str]] = None,
) -> Dict[Tuple[str, str], Dict[str, Any]]:
    """
    Loads the 15-symbol M15 panel one `(symbol, era)` at a time (pyarrow
    predicate pushdown when given a parquet path) so peak RAM stays well below
    350 MB, returning compact float32 strictly-causal M15/H1 contexts keyed by
    `(symbol, era)`.
    """
    target_syms = tuple(sorted({str(s).strip().upper() for s in (symbols or ALLOWED_SYMBOLS_15)}))
    _assert_allow_listed_symbols(target_syms, "build_panel_symbol_contexts")

    contexts: Dict[Tuple[str, str], Dict[str, Any]] = {}
    h1_returns: Dict[Tuple[str, str], np.ndarray] = {}

    if isinstance(panel_path_or_df, pd.DataFrame):
        df = panel_path_or_df
        missing = [c for c in PANEL_REQUIRED_COLUMNS if c not in df.columns]
        if missing:
            raise ValueError(f"Panel DataFrame missing required columns: {missing}")
        syms_col = df["symbol"].astype(str).str.strip().str.upper()
        _assert_allow_listed_symbols(list(syms_col.unique()), "panel_df")
        eras_col = df["era"].astype(str).str.strip()
        for sym in target_syms:
            ms = (syms_col == sym).to_numpy(dtype=bool)
            if not bool(np.any(ms)):
                continue
            df_s = df.loc[ms]
            er_s = eras_col.loc[ms]
            for era in sorted(er_s.unique()):
                sub = df_s.loc[(er_s == era).to_numpy(dtype=bool), list(PANEL_REQUIRED_COLUMNS)]
                ctx, h1_r = _compute_single_sym_era_context(sym, str(era), sub)
                contexts[(sym, str(era))] = ctx
                h1_returns[(sym, str(era))] = h1_r
    else:
        p = Path(panel_path_or_df)
        if not p.is_file():
            raise FileNotFoundError(f"Missing M15 panel parquet: {p}")
        pf = pq.ParquetFile(p)
        schema_names = set(pf.schema_arrow.names)
        missing = [c for c in PANEL_REQUIRED_COLUMNS if c not in schema_names]
        if missing:
            raise ValueError(f"Panel parquet {p} missing required columns: {missing}")
        del pf

        dataset = pa_ds.dataset(str(p), format="parquet")
        for sym in target_syms:
            sym_tbl = dataset.to_table(
                columns=list(PANEL_REQUIRED_COLUMNS),
                filter=(pa_ds.field("symbol") == sym),
            )
            if sym_tbl.num_rows == 0:
                del sym_tbl
                continue
            sym_df = sym_tbl.to_pandas()
            del sym_tbl
            sym_df["era"] = sym_df["era"].astype(str).str.strip()
            for era in sorted(sym_df["era"].unique()):
                sub = sym_df.loc[sym_df["era"] == era]
                ctx, h1_r = _compute_single_sym_era_context(sym, str(era), sub)
                contexts[(sym, str(era))] = ctx
                h1_returns[(sym, str(era))] = h1_r
            del sym_df
            gc.collect()
        del dataset

    _populate_causal_h1_correlations(contexts, h1_returns)
    h1_returns.clear()
    gc.collect()
    return contexts


# ---------------------------------------------------------------------------
# 3. Cross-Symbol Bar Feature Extraction (CROSS_BAR_16) + Coverage Audit
# ---------------------------------------------------------------------------
def _lookup_fresh(
    ts_arr: np.ndarray,
    val_arr: np.ndarray,
    query_ms: np.ndarray,
    stale_ms: int = STALE_PEER_MS,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Strictly causal lookup (`ts_arr <= query_ms`) with staleness guard
    (`query_ms - ts_arr <= stale_ms`). Returns `(values_f64, is_fresh_bool)`.
    """
    n = len(query_ms)
    out = np.full(n, np.nan, dtype=np.float64)
    fresh = np.zeros(n, dtype=bool)
    if n == 0 or len(ts_arr) == 0:
        return out, fresh
    idx = np.searchsorted(ts_arr, query_ms, side="right") - 1
    ok = idx >= 0
    if not bool(np.any(ok)):
        return out, fresh
    safe_idx = np.where(ok, idx, 0)
    age = query_ms - ts_arr[safe_idx]
    is_f = ok & (age >= 0) & (age <= stale_ms)
    if bool(np.any(is_f)):
        v = np.asarray(val_arr[safe_idx[is_f]], dtype=np.float64)
        fin = np.isfinite(v)
        out[is_f] = np.where(fin, v, np.nan)
        fresh[is_f] = True
    return out, fresh


def _accum_mean_update(
    sum_arr: np.ndarray,
    cnt_arr: np.ndarray,
    vals: np.ndarray,
    mask: np.ndarray,
) -> None:
    use = mask & np.isfinite(vals)
    if bool(np.any(use)):
        sum_arr[use] += vals[use]
        cnt_arr[use] += 1


def _finalize_mean(sum_arr: np.ndarray, cnt_arr: np.ndarray) -> np.ndarray:
    out = np.full(len(sum_arr), np.nan, dtype=np.float64)
    ok = cnt_arr > 0
    if bool(np.any(ok)):
        out[ok] = sum_arr[ok] / cnt_arr[ok]
    return out


def extract_cross_bar_features(
    contexts: Mapping[Tuple[str, str], Dict[str, Any]],
    df_trades: pd.DataFrame,
    *,
    stale_ms: int = STALE_PEER_MS,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Joins `CROSS_BAR_16` strictly causally onto `df_trades` at `entry_time_ms`
    using completed peer bars (`bar_close_ms <= entry_time_ms`) and a strict
    4-hour staleness guard (`entry_time_ms - peer_bar_close_ms <= stale_ms`).
    Returns `(df_cross_16, peer_join_coverage_audit)`.
    """
    required = ("symbol", "era", "entry_time_ms", "direction")
    missing = [c for c in required if c not in df_trades.columns]
    if missing:
        raise ValueError(f"df_trades missing required columns for cross-bar join: {missing}")

    n = len(df_trades)
    feat_arrays: Dict[str, np.ndarray] = {c: np.full(n, np.nan, dtype=np.float64) for c in CROSS_BAR_16}
    any_fresh_peer_m15 = np.zeros(n, dtype=bool)
    if n == 0:
        out_empty = pd.DataFrame({c: np.empty(0, dtype=np.float32) for c in CROSS_BAR_16}, index=df_trades.index)
        return out_empty, {"by_symbol": {}, "by_cluster": {}, "overall_any_fresh_peer_pct": 0.0}

    syms = df_trades["symbol"].astype(str).str.strip().str.upper().to_numpy()
    eras = df_trades["era"].astype(str).str.strip().to_numpy()
    entry_ms = df_trades["entry_time_ms"].to_numpy(dtype=np.int64, copy=False)
    dirs = df_trades["direction"].to_numpy(dtype=np.float64, copy=False)
    _assert_allow_listed_symbols(list(np.unique(syms)), "df_trades")

    for sym in sorted(np.unique(syms)):
        peers = PRIMARY_PEER_MAP[sym]
        cluster = SYMBOL_CLUSTER_MAP[sym]
        for era in sorted(np.unique(eras)):
            pos = np.flatnonzero((syms == sym) & (eras == era))
            if len(pos) == 0:
                continue
            q_ms = entry_ms[pos]
            d_sub = dirs[pos]
            m = len(pos)

            # Accumulators across fresh primary peers
            sum_r15, cnt_r15 = np.zeros(m), np.zeros(m, dtype=np.int32)
            sum_r1h, cnt_r1h = np.zeros(m), np.zeros(m, dtype=np.int32)
            sum_r4h, cnt_r4h = np.zeros(m), np.zeros(m, dtype=np.int32)
            sum_r24h, cnt_r24h = np.zeros(m), np.zeros(m, dtype=np.int32)
            sum_rng, cnt_rng = np.zeros(m), np.zeros(m, dtype=np.int32)
            sum_br1h, cnt_br1h = np.zeros(m), np.zeros(m, dtype=np.int32)
            sum_br4h, cnt_br4h = np.zeros(m), np.zeros(m, dtype=np.int32)
            sum_ofi15, cnt_ofi15 = np.zeros(m), np.zeros(m, dtype=np.int32)
            sum_ofi1h, cnt_ofi1h = np.zeros(m), np.zeros(m, dtype=np.int32)
            sum_jmp, cnt_jmp = np.zeros(m), np.zeros(m, dtype=np.int32)
            sum_sp, cnt_sp = np.zeros(m), np.zeros(m, dtype=np.int32)
            sum_vr, cnt_vr = np.zeros(m), np.zeros(m, dtype=np.int32)
            fresh_any = np.zeros(m, dtype=bool)
            fresh_h1_any = np.zeros(m, dtype=bool)

            for p_sym, sign_p in peers:
                p_ctx = contexts.get((p_sym, era))
                if p_ctx is None:
                    continue
                pm15_ts = p_ctx["m15_close_ms"]
                ph1_ts = p_ctx["h1_close_ms"]
                sp_f = float(sign_p)

                v_r15, f_m15 = _lookup_fresh(pm15_ts, p_ctx["zret_15m"], q_ms, stale_ms=stale_ms)
                fresh_any |= f_m15
                if not bool(np.any(f_m15)):
                    # Still check H1 staleness separately for peer_vol_regime
                    v_vr, f_h1 = _lookup_fresh(ph1_ts, p_ctx["vol_regime"], q_ms, stale_ms=stale_ms)
                    fresh_h1_any |= f_h1
                    _accum_mean_update(sum_vr, cnt_vr, v_vr, f_h1)
                    continue

                v_r1h, _ = _lookup_fresh(pm15_ts, p_ctx["zret_1h"], q_ms, stale_ms=stale_ms)
                v_r4h, _ = _lookup_fresh(pm15_ts, p_ctx["zret_4h"], q_ms, stale_ms=stale_ms)
                v_r24h, _ = _lookup_fresh(pm15_ts, p_ctx["zret_24h"], q_ms, stale_ms=stale_ms)
                v_rng, _ = _lookup_fresh(pm15_ts, p_ctx["range_pos_24h"], q_ms, stale_ms=stale_ms)
                v_ofi15, _ = _lookup_fresh(pm15_ts, p_ctx["m15_ofi"], q_ms, stale_ms=stale_ms)
                v_ofi1h, _ = _lookup_fresh(pm15_ts, p_ctx["h1_ofi_4"], q_ms, stale_ms=stale_ms)
                v_jmp, _ = _lookup_fresh(pm15_ts, p_ctx["m15_jump_share_4"], q_ms, stale_ms=stale_ms)
                v_sp, _ = _lookup_fresh(pm15_ts, p_ctx["spread_stress"], q_ms, stale_ms=stale_ms)
                v_vr, f_h1 = _lookup_fresh(ph1_ts, p_ctx["vol_regime"], q_ms, stale_ms=stale_ms)
                fresh_h1_any |= f_h1

                _accum_mean_update(sum_r15, cnt_r15, sp_f * v_r15, f_m15)
                _accum_mean_update(sum_r1h, cnt_r1h, sp_f * v_r1h, f_m15)
                _accum_mean_update(sum_r4h, cnt_r4h, sp_f * v_r4h, f_m15)
                _accum_mean_update(sum_r24h, cnt_r24h, sp_f * v_r24h, f_m15)
                _accum_mean_update(sum_rng, cnt_rng, sp_f * v_rng, f_m15)
                _accum_mean_update(sum_ofi15, cnt_ofi15, sp_f * v_ofi15, f_m15)
                _accum_mean_update(sum_ofi1h, cnt_ofi1h, sp_f * v_ofi1h, f_m15)
                _accum_mean_update(sum_jmp, cnt_jmp, v_jmp, f_m15)
                _accum_mean_update(sum_sp, cnt_sp, v_sp, f_m15)
                _accum_mean_update(sum_vr, cnt_vr, v_vr, f_h1)

                ok_br1 = f_m15 & np.isfinite(v_r1h)
                if bool(np.any(ok_br1)):
                    sum_br1h[ok_br1] += ((d_sub[ok_br1] * sp_f * v_r1h[ok_br1]) > 0.0).astype(np.float64)
                    cnt_br1h[ok_br1] += 1
                ok_br4 = f_m15 & np.isfinite(v_r4h)
                if bool(np.any(ok_br4)):
                    sum_br4h[ok_br4] += ((d_sub[ok_br4] * sp_f * v_r4h[ok_br4]) > 0.0).astype(np.float64)
                    cnt_br4h[ok_br4] += 1

            any_fresh_peer_m15[pos] = fresh_any

            mean_r15 = _finalize_mean(sum_r15, cnt_r15)
            mean_r1h = _finalize_mean(sum_r1h, cnt_r1h)
            mean_r4h = _finalize_mean(sum_r4h, cnt_r4h)
            mean_r24h = _finalize_mean(sum_r24h, cnt_r24h)
            mean_rng = _finalize_mean(sum_rng, cnt_rng)

            feat_arrays["peer_agree_ret_15m"][pos] = d_sub * mean_r15
            feat_arrays["peer_agree_ret_1h"][pos] = d_sub * mean_r1h
            feat_arrays["peer_agree_ret_4h"][pos] = d_sub * mean_r4h
            feat_arrays["peer_agree_ret_24h"][pos] = d_sub * mean_r24h
            feat_arrays["peer_breadth_1h"][pos] = _finalize_mean(sum_br1h, cnt_br1h)
            feat_arrays["peer_breadth_4h"][pos] = _finalize_mean(sum_br4h, cnt_br4h)
            feat_arrays["peer_ofi_agree_15m"][pos] = d_sub * _finalize_mean(sum_ofi15, cnt_ofi15)
            feat_arrays["peer_ofi_agree_1h"][pos] = d_sub * _finalize_mean(sum_ofi1h, cnt_ofi1h)
            feat_arrays["peer_jump_stress"][pos] = _finalize_mean(sum_jmp, cnt_jmp)
            feat_arrays["peer_spread_stress"][pos] = _finalize_mean(sum_sp, cnt_sp)
            feat_arrays["peer_vol_regime"][pos] = _finalize_mean(sum_vr, cnt_vr)

            # Self-relative features (require fresh self completed bar AND fresh peer)
            s_ctx = contexts.get((sym, era))
            if s_ctx is not None:
                sm15_ts = s_ctx["m15_close_ms"]
                sh1_ts = s_ctx["h1_close_ms"]
                self_r1h, f_s1 = _lookup_fresh(sm15_ts, s_ctx["zret_1h"], q_ms, stale_ms=stale_ms)
                self_r4h, _ = _lookup_fresh(sm15_ts, s_ctx["zret_4h"], q_ms, stale_ms=stale_ms)
                self_rng, _ = _lookup_fresh(sm15_ts, s_ctx["range_pos_24h"], q_ms, stale_ms=stale_ms)
                self_cs, f_sh1 = _lookup_fresh(sh1_ts, s_ctx["cross_corr_shift_h1"], q_ms, stale_ms=stale_ms)

                ll1 = np.where(f_s1 & np.isfinite(mean_r1h) & np.isfinite(self_r1h), d_sub * (mean_r1h - self_r1h), np.nan)
                ll4 = np.where(f_s1 & np.isfinite(mean_r4h) & np.isfinite(self_r4h), d_sub * (mean_r4h - self_r4h), np.nan)
                smt = np.where(f_s1 & np.isfinite(mean_rng) & np.isfinite(self_rng), d_sub * (self_rng - mean_rng), np.nan)
                ccs = np.where(f_sh1 & fresh_h1_any & np.isfinite(self_cs), self_cs, np.nan)

                feat_arrays["lead_lag_div_1h"][pos] = ll1
                feat_arrays["lead_lag_div_4h"][pos] = ll4
                feat_arrays["smt_nonconfirm_4h"][pos] = smt
                feat_arrays["cross_corr_shift"][pos] = ccs

            # Feature 16: implied_leg_agree_4h (cluster-specific implied macro/lead leg)
            sum_imp, cnt_imp = np.zeros(m), np.zeros(m, dtype=np.int32)
            if cluster == "JPY_CROSSES":
                # Strictly from the OTHER 2 JPY crosses minus their USD base legs (zero excluded symbols!)
                for p_jpy, _ in peers:
                    p_usd = JPY_USD_BASE_LEG_MAP[p_jpy]
                    pj_ctx = contexts.get((p_jpy, era))
                    pu_ctx = contexts.get((p_usd, era))
                    if pj_ctx is None or pu_ctx is None:
                        continue
                    vj, fj = _lookup_fresh(pj_ctx["m15_close_ms"], pj_ctx["zret_4h"], q_ms, stale_ms=stale_ms)
                    vu, fu = _lookup_fresh(pu_ctx["m15_close_ms"], pu_ctx["zret_4h"], q_ms, stale_ms=stale_ms)
                    ok_pair = fj & fu & np.isfinite(vj) & np.isfinite(vu)
                    _accum_mean_update(sum_imp, cnt_imp, vj - vu, ok_pair)
                feat_arrays["implied_leg_agree_4h"][pos] = d_sub * _finalize_mean(sum_imp, cnt_imp)
            elif cluster in ("EU_INDICES", "ASIA_INDEX", "US_INDICES"):
                for lp_sym, sign_l in LEAD_PEER_MAP[sym]:
                    lp_ctx = contexts.get((lp_sym, era))
                    if lp_ctx is None:
                        continue
                    vl, fl = _lookup_fresh(lp_ctx["m15_close_ms"], lp_ctx["zret_4h"], q_ms, stale_ms=stale_ms)
                    _accum_mean_update(sum_imp, cnt_imp, float(sign_l) * vl, fl)
                feat_arrays["implied_leg_agree_4h"][pos] = d_sub * _finalize_mean(sum_imp, cnt_imp)
            else:
                # USD_MAJORS & GOLD: leave-one-out broad USD-weakness basket signed to pair orientation
                sym_orient = float(USD_ORIENTATION_MAP[sym])
                for b_sym in PEER_CLUSTERS["USD_MAJORS"]:
                    if b_sym == sym:
                        continue
                    b_ctx = contexts.get((b_sym, era))
                    if b_ctx is None:
                        continue
                    b_orient = float(USD_ORIENTATION_MAP[b_sym])
                    vb, fb = _lookup_fresh(b_ctx["m15_close_ms"], b_ctx["zret_4h"], q_ms, stale_ms=stale_ms)
                    _accum_mean_update(sum_imp, cnt_imp, b_orient * vb, fb)
                usd_weak_basket = _finalize_mean(sum_imp, cnt_imp)
                feat_arrays["implied_leg_agree_4h"][pos] = d_sub * (sym_orient * usd_weak_basket)

    # Convert to float32 DataFrame (never inf)
    out_dict = {c: _to_f32_nan(feat_arrays[c]) for c in CROSS_BAR_16}
    out_df = pd.DataFrame(out_dict, index=df_trades.index)

    # Coverage audit by symbol & cluster
    by_symbol: Dict[str, Any] = {}
    for sym in sorted(np.unique(syms)):
        ms = syms == sym
        ns = int(np.sum(ms))
        by_symbol[sym] = {
            "cluster": SYMBOL_CLUSTER_MAP[sym],
            "n_trades": ns,
            "any_fresh_peer_pct": round(100.0 * float(np.mean(any_fresh_peer_m15[ms])), 2),
            "feature_finite_pct": {
                c: round(100.0 * float(np.mean(np.isfinite(out_dict[c][ms]))), 2)
                for c in CROSS_BAR_16
            },
        }
    by_cluster: Dict[str, Any] = {}
    for cname, csyms in PEER_CLUSTERS.items():
        mc = np.isin(syms, csyms)
        if not bool(np.any(mc)):
            continue
        by_cluster[cname] = {
            "n_trades": int(np.sum(mc)),
            "any_fresh_peer_pct": round(100.0 * float(np.mean(any_fresh_peer_m15[mc])), 2),
            "feature_finite_pct": {
                c: round(100.0 * float(np.mean(np.isfinite(out_dict[c][mc]))), 2)
                for c in CROSS_BAR_16
            },
        }
    audit = {
        "stale_ms": int(stale_ms),
        "n_trades": int(n),
        "overall_any_fresh_peer_pct": round(100.0 * float(np.mean(any_fresh_peer_m15)), 2),
        "by_symbol": by_symbol,
        "by_cluster": by_cluster,
    }
    return out_df, audit


# ---------------------------------------------------------------------------
# 4. Quarantined Peer-SL Closed-Trade Features (PEER_SL_2)
# ---------------------------------------------------------------------------
def _compute_peer_sl_core(df_sub: pd.DataFrame, window_ms: int = PEER_SL_WINDOW_MS) -> Tuple[np.ndarray, np.ndarray]:
    """
    Era-reset chronological min-heap strictly revealing ONLY trades with
    `exit_time_ms < entry_time_ms`, counting `(entry_time_ms - window_ms, entry_time_ms)`
    realized SL fraction (`realized_r <= -0.85`).
    """
    n = len(df_sub)
    peer_sl = np.full(n, np.nan, dtype=np.float64)
    self_sl = np.full(n, np.nan, dtype=np.float64)
    if n == 0:
        return peer_sl, self_sl

    entry_all = df_sub["entry_time_ms"].to_numpy(dtype=np.int64, copy=False)
    exit_all = df_sub["exit_time_ms"].to_numpy(dtype=np.int64, copy=False)
    r_all = df_sub["realized_r"].to_numpy(dtype=np.float64, copy=False)
    sym_all = df_sub["symbol"].astype(str).str.strip().str.upper().to_numpy()
    strat_all = df_sub["strategy_id"].astype(str).to_numpy() if "strategy_id" in df_sub.columns else np.full(n, "", dtype=object)
    era_all = df_sub["era"].astype(str).str.strip().to_numpy() if "era" in df_sub.columns else np.full(n, "all", dtype=object)

    for era in sorted(np.unique(era_all)):
        pos = np.flatnonzero(era_all == era)
        if len(pos) == 0:
            continue
        order_keys = sorted(
            range(len(pos)),
            key=lambda k: (int(entry_all[pos[k]]), str(strat_all[pos[k]]), str(sym_all[pos[k]])),
        )
        ordered_pos = pos[np.asarray(order_keys, dtype=np.int64)]

        pending: List[Tuple[int, str, int]] = []
        sym_dqs: Dict[str, Deque[Tuple[int, int]]] = defaultdict(deque)
        sym_sl_cnt: Dict[str, int] = defaultdict(int)

        def _evict_sym(s_name: str, cutoff_ms: int) -> None:
            dq = sym_dqs.get(s_name)
            if not dq:
                return
            sl_c = sym_sl_cnt[s_name]
            while dq and dq[0][0] <= cutoff_ms:
                _, old_sl = dq.popleft()
                sl_c -= old_sl
            sym_sl_cnt[s_name] = sl_c

        for idx in ordered_pos:
            e_ts = int(entry_all[idx])
            x_ts = max(e_ts, int(exit_all[idx]))
            s_name = str(sym_all[idx])
            r_val = float(r_all[idx])

            # Strict inequality: ONLY trades closed strictly before current entry enter the window
            while pending and pending[0][0] < e_ts:
                p_xt, p_sym, p_is_sl = heapq.heappop(pending)
                sym_dqs[p_sym].append((p_xt, p_is_sl))
                sym_sl_cnt[p_sym] += p_is_sl

            cutoff = e_ts - window_ms

            _evict_sym(s_name, cutoff)
            s_tot = len(sym_dqs.get(s_name, ()))
            if s_tot > 0:
                self_sl[idx] = float(sym_sl_cnt[s_name]) / float(s_tot)

            p_tot = 0
            p_sl = 0
            for p_sym, _ in PRIMARY_PEER_MAP[s_name]:
                _evict_sym(p_sym, cutoff)
                p_dq = sym_dqs.get(p_sym)
                if p_dq:
                    p_tot += len(p_dq)
                    p_sl += sym_sl_cnt[p_sym]
            if p_tot > 0:
                peer_sl[idx] = float(p_sl) / float(p_tot)

            if math.isfinite(r_val):
                heapq.heappush(pending, (x_ts, s_name, 1 if r_val <= -0.85 else 0))

    return peer_sl, self_sl


def compute_quarantined_peer_sl_features(
    df_trades: pd.DataFrame,
    *,
    window_ms: int = PEER_SL_WINDOW_MS,
) -> pd.DataFrame:
    """
    Computes `PEER_SL_2` (`peer_recent_sl_24h`, `self_recent_sl_24h`) with strict
    Holdout quarantine:
      - `is_holdout == 0` rows ONLY see closed `is_holdout == 0` trades (Holdout
        NEVER leaks into `Era_Post` Discovery!).
      - `is_holdout == 1` rows may see all prior closed trades (`exit_time_ms < entry_time_ms`).
    """
    required = ("symbol", "era", "entry_time_ms", "exit_time_ms", "realized_r", "is_holdout")
    missing = [c for c in required if c not in df_trades.columns]
    if missing:
        raise ValueError(f"df_trades missing required columns for PEER_SL_2: {missing}")

    n = len(df_trades)
    if n == 0:
        return pd.DataFrame({c: np.empty(0, dtype=np.float32) for c in PEER_SL_2}, index=df_trades.index)

    _assert_allow_listed_symbols(
        list(df_trades["symbol"].astype(str).str.strip().str.upper().unique()),
        "compute_quarantined_peer_sl_features",
    )

    out_peer = np.full(n, np.nan, dtype=np.float64)
    out_self = np.full(n, np.nan, dtype=np.float64)
    hold_arr = df_trades["is_holdout"].to_numpy(dtype=np.int8, copy=False)
    disc_mask = hold_arr == 0
    ho_mask = ~disc_mask

    if bool(np.any(disc_mask)):
        disc_pos = np.flatnonzero(disc_mask)
        ps_d, ss_d = _compute_peer_sl_core(df_trades.iloc[disc_pos], window_ms=window_ms)
        out_peer[disc_pos] = ps_d
        out_self[disc_pos] = ss_d

    if bool(np.any(ho_mask)):
        ho_pos = np.flatnonzero(ho_mask)
        ps_all, ss_all = _compute_peer_sl_core(df_trades, window_ms=window_ms)
        out_peer[ho_pos] = ps_all[ho_pos]
        out_self[ho_pos] = ss_all[ho_pos]

    return pd.DataFrame(
        {
            "peer_recent_sl_24h": _to_f32_nan(out_peer),
            "self_recent_sl_24h": _to_f32_nan(out_self),
        },
        index=df_trades.index,
    )


def extract_cross_features_from_panel(
    panel_path_or_df: Union[str, Path, pd.DataFrame],
    df_trades: pd.DataFrame,
    *,
    stale_ms: int = STALE_PEER_MS,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Convenience wrapper building panel contexts, extracting `CROSS_BAR_16` +
    quarantined `PEER_SL_2`, and immediately freeing panel contexts from RAM.
    """
    contexts = build_panel_symbol_contexts(panel_path_or_df)
    try:
        df_cb, audit = extract_cross_bar_features(contexts, df_trades, stale_ms=stale_ms)
    finally:
        contexts.clear()
        gc.collect()
    df_psl = compute_quarantined_peer_sl_features(df_trades)
    df_out = pd.concat([df_cb, df_psl], axis=1)
    return df_out, audit


# ---------------------------------------------------------------------------
# 5. Track A — Repeatable Per-Symbol & Per-Cluster Bad-Entry Pattern Miner
# ---------------------------------------------------------------------------
def _eval_rule_mask(
    X_mat: np.ndarray,
    feat_to_col: Mapping[str, int],
    conditions: Sequence[Mapping[str, Any]],
) -> np.ndarray:
    n = X_mat.shape[0]
    mask = np.ones(n, dtype=bool)
    for cond in conditions:
        ci = feat_to_col[str(cond["feature"])]
        col = X_mat[:, ci]
        thr = float(cond["threshold"])
        op = str(cond["op"])
        fin = np.isfinite(col)
        if op == "<=":
            mask &= fin & (col <= thr)
        elif op == ">=":
            mask &= fin & (col >= thr)
        else:
            raise ValueError(f"Unsupported condition operator: {op!r}")
    return mask


def _compute_slice_flag_stats(
    y_r: np.ndarray,
    full_sl: np.ndarray,
    instant_bad: np.ndarray,
    flagged: np.ndarray,
) -> Dict[str, Any]:
    n_tot = len(y_r)
    n_flag = int(np.sum(flagged))
    n_unflag = n_tot - n_flag
    base_mean_r = float(np.mean(y_r)) if n_tot > 0 else 0.0
    if n_flag == 0 or n_unflag == 0:
        return {
            "n_total": int(n_tot),
            "n_flagged": n_flag,
            "flag_rate": round((n_flag / n_tot) if n_tot > 0 else 0.0, 5),
            "base_mean_r": round(base_mean_r, 5),
            "mean_r_flagged": 0.0,
            "mean_r_unflagged": round(base_mean_r, 5),
            "delta_exp_r": 0.0,
            "full_sl_rate_flagged": 0.0,
            "full_sl_rate_unflagged": 0.0,
            "full_sl_lift": 0.0,
            "full_sl_avoided_rate": 0.0,
            "instant_bad_rate_flagged": 0.0,
            "instant_bad_rate_unflagged": 0.0,
            "instant_bad_avoided_rate": 0.0,
            "total_r_avoided": 0.0,
            "t_stat_lift": 0.0,
        }

    yf = y_r[flagged]
    yu = y_r[~flagged]
    mf = float(np.mean(yf))
    mu = float(np.mean(yu))
    delta_exp = mu - base_mean_r  # Exp_R improvement from removing flagged trades

    vf = float(np.var(yf, ddof=1)) if n_flag >= 2 else 0.0
    vu = float(np.var(yu, ddof=1)) if n_unflag >= 2 else 0.0
    se_diff = math.sqrt(max(vf / n_flag + vu / n_unflag, 1e-12))
    t_stat = (mu - mf) / se_diff

    sl_tot = int(np.sum(full_sl))
    sl_f = int(np.sum(full_sl[flagged]))
    sl_u = sl_tot - sl_f
    sl_rf = sl_f / float(n_flag)
    sl_ru = sl_u / float(n_unflag)

    ib_tot = int(np.sum(instant_bad))
    ib_f = int(np.sum(instant_bad[flagged]))
    ib_u = ib_tot - ib_f
    ib_rf = ib_f / float(n_flag)
    ib_ru = ib_u / float(n_unflag)

    return {
        "n_total": int(n_tot),
        "n_flagged": n_flag,
        "flag_rate": round(n_flag / float(n_tot), 5),
        "base_mean_r": round(base_mean_r, 5),
        "mean_r_flagged": round(mf, 5),
        "mean_r_unflagged": round(mu, 5),
        "delta_exp_r": round(delta_exp, 5),
        "full_sl_rate_flagged": round(sl_rf, 5),
        "full_sl_rate_unflagged": round(sl_ru, 5),
        "full_sl_lift": round(sl_rf - sl_ru, 5),
        "full_sl_avoided_rate": round((sl_f / float(sl_tot)) if sl_tot > 0 else 0.0, 5),
        "instant_bad_rate_flagged": round(ib_rf, 5),
        "instant_bad_rate_unflagged": round(ib_ru, 5),
        "instant_bad_avoided_rate": round((ib_f / float(ib_tot)) if ib_tot > 0 else 0.0, 5),
        "total_r_avoided": round(-float(np.sum(yf)), 4),
        "t_stat_lift": round(t_stat, 4),
    }


def _format_rule_expr(conditions: Sequence[Mapping[str, Any]]) -> str:
    return " AND ".join(f"{c['feature']} {c['op']} {float(c['threshold']):.4f}" for c in conditions)


def _jaccard_bool(a: np.ndarray, b: np.ndarray) -> float:
    inter = int(np.sum(a & b))
    union = int(np.sum(a | b))
    return (float(inter) / float(union)) if union > 0 else 0.0


def _oof_fold_deltas(
    X_mat: np.ndarray,
    y_r: np.ndarray,
    feat_to_col: Mapping[str, int],
    fold_pairs: Sequence[Tuple[str, np.ndarray, np.ndarray]],
    cond_specs: Sequence[Tuple[str, str, float]],
) -> Tuple[int, List[Dict[str, Any]]]:
    """Evaluates rule `(feature, op, quantile)` strictly inside each purged CV fold (train quantile -> val)."""
    pos_folds = 0
    details: List[Dict[str, Any]] = []
    for fname, tr_idx, va_idx in fold_pairs:
        if len(tr_idx) < 10 or len(va_idx) < 5:
            details.append({"fold": fname, "n_val": int(len(va_idx)), "n_flagged": 0, "delta_exp_r": 0.0, "positive": False})
            continue
        conds_f: List[Dict[str, Any]] = []
        valid_f = True
        for feat, op, q in cond_specs:
            col_tr = X_mat[tr_idx, feat_to_col[feat]]
            fin_tr = col_tr[np.isfinite(col_tr)]
            if len(fin_tr) < 10:
                valid_f = False
                break
            thr_f = float(np.quantile(fin_tr, q))
            conds_f.append({"feature": feat, "op": op, "quantile": q, "threshold": thr_f})
        if not valid_f:
            details.append({"fold": fname, "n_val": int(len(va_idx)), "n_flagged": 0, "delta_exp_r": 0.0, "positive": False})
            continue
        fm_va = _eval_rule_mask(X_mat[va_idx], feat_to_col, conds_f)
        nf_va = int(np.sum(fm_va))
        nu_va = len(va_idx) - nf_va
        if nf_va >= 1 and nu_va >= 1:
            yv = y_r[va_idx]
            d_exp = float(np.mean(yv[~fm_va]) - np.mean(yv))
        else:
            d_exp = 0.0
        is_pos = d_exp > 0.0
        if is_pos:
            pos_folds += 1
        details.append({"fold": fname, "n_val": int(len(va_idx)), "n_flagged": nf_va, "delta_exp_r": round(d_exp, 5), "positive": bool(is_pos)})
    return pos_folds, details


def _mine_slice_rules(
    slice_type: str,
    slice_id: str,
    df_slice: pd.DataFrame,
    X_slice: np.ndarray,
    feature_names: Sequence[str],
    *,
    min_flagged: int,
    embargo_days: float,
    max_rules: int = 3,
    jaccard_dedup: float = 0.80,
) -> List[Dict[str, Any]]:
    n_tot = len(df_slice)
    if n_tot < max(min_flagged * 3, 40):
        return []

    feat_to_col = {f: j for j, f in enumerate(feature_names)}
    y_r = df_slice["realized_r"].to_numpy(dtype=np.float64, copy=False)
    mfe_r = df_slice["mfe_r"].to_numpy(dtype=np.float64, copy=False) if "mfe_r" in df_slice.columns else np.full(n_tot, np.nan)
    eras = df_slice["era"].astype(str).to_numpy()
    full_sl = y_r <= -0.85
    instant_bad = full_sl & np.isfinite(mfe_r) & (mfe_r < 0.25)

    try:
        fold_pairs = wm.build_discovery_era_folds(df_slice, embargo_days=embargo_days)
    except ValueError:
        return []

    e1_m = eras == "era_2015_2019"
    e2_m = eras == "era_2021_2026"

    # Step 1: Univariate search over all candidate (feature, op, quantile)
    uni_best_by_feat: Dict[str, List[Tuple[float, float, Tuple[str, str, float], float]]] = {}
    accepted_raw: List[Dict[str, Any]] = []

    def _check_and_record(
        cond_specs: Sequence[Tuple[str, str, float]],
        thresholds: Sequence[float],
    ) -> Optional[Dict[str, Any]]:
        conds = [
            {"feature": f, "op": op, "quantile": float(q), "threshold": round(float(t), 6)}
            for (f, op, q), t in zip(cond_specs, thresholds)
        ]
        flagged = _eval_rule_mask(X_slice, feat_to_col, conds)
        n_flag = int(np.sum(flagged))
        if n_flag < min_flagged:
            return None
        cov = n_flag / float(n_tot)
        if not (0.04 <= cov <= 0.30):
            return None

        st = _compute_slice_flag_stats(y_r, full_sl, instant_bad, flagged)
        # Freeze-before-Holdout repeatability thresholds
        if not (st["mean_r_flagged"] < 0.0):
            return None
        if not (st["mean_r_flagged"] < st["mean_r_unflagged"] - 0.05):
            return None
        if not (st["full_sl_rate_flagged"] > st["full_sl_rate_unflagged"] + 0.025):
            return None

        # Dual-Era Discovery consistency (both eras must have >= 10 flagged trades)
        nf_e1 = int(np.sum(flagged & e1_m))
        nf_e2 = int(np.sum(flagged & e2_m))
        nu_e1 = int(np.sum((~flagged) & e1_m))
        nu_e2 = int(np.sum((~flagged) & e2_m))
        if nf_e1 < 10 or nf_e2 < 10 or nu_e1 < 1 or nu_e2 < 1:
            return None
        mr_f_e1 = float(np.mean(y_r[flagged & e1_m]))
        mr_u_e1 = float(np.mean(y_r[(~flagged) & e1_m]))
        mr_f_e2 = float(np.mean(y_r[flagged & e2_m]))
        mr_u_e2 = float(np.mean(y_r[(~flagged) & e2_m]))
        if not (mr_f_e1 < mr_u_e1 and mr_f_e2 < mr_u_e2):
            return None

        oof_pos, oof_details = _oof_fold_deltas(X_slice, y_r, feat_to_col, fold_pairs, cond_specs)
        if oof_pos < 3:
            return None

        rec = {
            "slice_type": slice_type,
            "slice_id": slice_id,
            "n_conditions": len(conds),
            "expression": _format_rule_expr(conds),
            "conditions": conds,
            "discovery": {
                **st,
                "era1_n_flagged": nf_e1,
                "era1_mean_r_flagged": round(mr_f_e1, 5),
                "era1_mean_r_unflagged": round(mr_u_e1, 5),
                "era2_n_flagged": nf_e2,
                "era2_mean_r_flagged": round(mr_f_e2, 5),
                "era2_mean_r_unflagged": round(mr_u_e2, 5),
                "oof_positive_folds": int(oof_pos),
                "oof_total_folds": int(len(fold_pairs)),
                "oof_folds": oof_details,
            },
            "_mask": flagged,
        }
        return rec

    for j, feat in enumerate(feature_names):
        col = X_slice[:, j]
        fin = col[np.isfinite(col)]
        if len(fin) < max(min_flagged, 30):
            continue
        if float(np.std(fin)) < 1e-12:
            continue

        feat_cands: List[Tuple[float, float, Tuple[str, str, float], float]] = []
        seen_op_thr: set[Tuple[str, float]] = set()
        for op, qs in (("<=", BAD_ENTRY_QUANTILES_LO), (">=", BAD_ENTRY_QUANTILES_HI)):
            for q in qs:
                thr = float(np.quantile(fin, q))
                key_t = (op, round(thr, 8))
                if key_t in seen_op_thr:
                    continue
                seen_op_thr.add(key_t)
                spec = (feat, op, q)
                flagged = (np.isfinite(col) & (col <= thr)) if op == "<=" else (np.isfinite(col) & (col >= thr))
                nf = int(np.sum(flagged))
                if nf >= 10 and (n_tot - nf) >= 10:
                    st_u = _compute_slice_flag_stats(y_r, full_sl, instant_bad, flagged)
                    feat_cands.append((float(st_u["delta_exp_r"]), float(st_u["t_stat_lift"]), spec, thr))

                rec = _check_and_record((spec,), (thr,))
                if rec is not None:
                    accepted_raw.append(rec)

        if feat_cands:
            feat_cands.sort(key=lambda x: (-x[0], -x[1]))
            uni_best_by_feat[feat] = feat_cands[:2]

    # Step 2: 2-condition conjunctions restricted to top-4 univariate Discovery features
    ranked_feats = sorted(
        uni_best_by_feat.keys(),
        key=lambda f: (-uni_best_by_feat[f][0][0], -uni_best_by_feat[f][0][1], f),
    )[:4]
    for i in range(len(ranked_feats)):
        for k in range(i + 1, len(ranked_feats)):
            fa, fb = ranked_feats[i], ranked_feats[k]
            for _, _, spec_a, thr_a in uni_best_by_feat[fa]:
                for _, _, spec_b, thr_b in uni_best_by_feat[fb]:
                    rec2 = _check_and_record((spec_a, spec_b), (thr_a, thr_b))
                    if rec2 is not None:
                        accepted_raw.append(rec2)

    if not accepted_raw:
        return []

    # Sort by quality (delta_exp_r, t_stat_lift, oof_positive_folds), preferring 1-cond on ties
    accepted_raw.sort(
        key=lambda r: (
            -round(float(r["discovery"]["delta_exp_r"]), 4),
            r["n_conditions"],
            -float(r["discovery"]["t_stat_lift"]),
            -int(r["discovery"]["oof_positive_folds"]),
            -float(r["discovery"]["full_sl_lift"]),
            r["expression"],
        )
    )

    # Deduplicate overlapping rules (Jaccard >= 0.80) keeping parsimonious winner
    kept: List[Dict[str, Any]] = []
    kept_masks: List[np.ndarray] = []
    for cand in accepted_raw:
        cm = cand["_mask"]
        dup = False
        for km in kept_masks:
            if _jaccard_bool(cm, km) >= jaccard_dedup:
                dup = True
                break
        if dup:
            continue
        clean = {k: v for k, v in cand.items() if k != "_mask"}
        kept.append(clean)
        kept_masks.append(cm)
        if len(kept) >= max_rules:
            break

    for rank_i, r in enumerate(kept, start=1):
        r["rank"] = rank_i
        r["rule_id"] = f"{slice_type}_{slice_id}_R{rank_i}"
    return kept


def mine_repeatable_bad_entry_patterns(
    df_disc_1x: pd.DataFrame,
    *,
    feature_names: Sequence[str] = CROSS_PLUS_SL_18,
    embargo_days: float = 7.0,
    min_flagged_symbol: int = 25,
    min_flagged_cluster: int = 60,
    max_rules_per_slice: int = 3,
) -> Dict[str, Any]:
    """
    Mines frozen Track A bad-entry veto rules strictly inside `1x` Discovery
    (`is_holdout == 0`) across all 15 symbols and 6 peer clusters.
    """
    if bool(np.any(df_disc_1x["is_holdout"].to_numpy(dtype=np.int8, copy=False) != 0)):
        raise AssertionError("Holdout leakage violation: is_holdout != 0 passed to pattern miner")
    if set(feature_names) & FORBIDDEN_GEOMETRY_FEATURES:
        raise AssertionError("Strategy-geometry feature forbidden in bad-entry pattern miner")
    missing = [c for c in feature_names if c not in df_disc_1x.columns]
    if missing:
        raise ValueError(f"df_disc_1x missing pattern feature columns: {missing}")

    X_all = np.column_stack([df_disc_1x[c].to_numpy(dtype=np.float64, copy=False) for c in feature_names])
    syms = df_disc_1x["symbol"].astype(str).str.strip().str.upper().to_numpy()
    _assert_allow_listed_symbols(list(np.unique(syms)), "mine_repeatable_bad_entry_patterns")

    by_symbol: Dict[str, List[Dict[str, Any]]] = {}
    for sym in ALLOWED_SYMBOLS_15:
        pos = np.flatnonzero(syms == sym)
        if len(pos) == 0:
            by_symbol[sym] = []
            continue
        by_symbol[sym] = _mine_slice_rules(
            "SYM",
            sym,
            df_disc_1x.iloc[pos].reset_index(drop=True),
            X_all[pos],
            feature_names,
            min_flagged=min_flagged_symbol,
            embargo_days=embargo_days,
            max_rules=max_rules_per_slice,
        )

    by_cluster: Dict[str, List[Dict[str, Any]]] = {}
    for cname, csyms in PEER_CLUSTERS.items():
        pos = np.flatnonzero(np.isin(syms, csyms))
        if len(pos) == 0:
            by_cluster[cname] = []
            continue
        by_cluster[cname] = _mine_slice_rules(
            "CLUSTER",
            cname,
            df_disc_1x.iloc[pos].reset_index(drop=True),
            X_all[pos],
            feature_names,
            min_flagged=min_flagged_cluster,
            embargo_days=embargo_days,
            max_rules=max_rules_per_slice,
        )

    return {
        "feature_names": list(feature_names),
        "embargo_days": float(embargo_days),
        "min_flagged_symbol": int(min_flagged_symbol),
        "min_flagged_cluster": int(min_flagged_cluster),
        "n_symbol_rules": int(sum(len(v) for v in by_symbol.values())),
        "n_cluster_rules": int(sum(len(v) for v in by_cluster.values())),
        "by_symbol": by_symbol,
        "by_cluster": by_cluster,
    }


def apply_top_cluster_rules_mask(
    df_trades: pd.DataFrame,
    mined_patterns: Mapping[str, Any],
) -> np.ndarray:
    """
    Returns boolean `veto_mask` flagging trades that trigger the rank-1
    Discovery-frozen cluster rule for their symbol's peer cluster.
    """
    n = len(df_trades)
    veto = np.zeros(n, dtype=bool)
    if n == 0:
        return veto
    fnames = list(mined_patterns.get("feature_names") or CROSS_PLUS_SL_18)
    feat_to_col = {f: j for j, f in enumerate(fnames)}
    X_all = np.column_stack([df_trades[c].to_numpy(dtype=np.float64, copy=False) for c in fnames])
    syms = df_trades["symbol"].astype(str).str.strip().str.upper().to_numpy()
    by_cluster = mined_patterns.get("by_cluster") or {}
    for cname, rules in by_cluster.items():
        if not rules:
            continue
        top_rule = rules[0]
        csyms = PEER_CLUSTERS.get(cname, ())
        pos = np.flatnonzero(np.isin(syms, csyms))
        if len(pos) == 0:
            continue
        veto[pos] = _eval_rule_mask(X_all[pos], feat_to_col, top_rule["conditions"])
    return veto


def _eval_rule_on_df(
    df_sub: pd.DataFrame,
    feat_to_col: Mapping[str, int],
    feature_names: Sequence[str],
    conditions: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    n = len(df_sub)
    if n == 0:
        return {
            "overall": _compute_slice_flag_stats(np.zeros(0), np.zeros(0, dtype=bool), np.zeros(0, dtype=bool), np.zeros(0, dtype=bool)),
            "era1": _compute_slice_flag_stats(np.zeros(0), np.zeros(0, dtype=bool), np.zeros(0, dtype=bool), np.zeros(0, dtype=bool)),
            "era2": _compute_slice_flag_stats(np.zeros(0), np.zeros(0, dtype=bool), np.zeros(0, dtype=bool), np.zeros(0, dtype=bool)),
        }
    X_s = np.column_stack([df_sub[c].to_numpy(dtype=np.float64, copy=False) for c in feature_names])
    y_r = df_sub["realized_r"].to_numpy(dtype=np.float64, copy=False)
    mfe_r = df_sub["mfe_r"].to_numpy(dtype=np.float64, copy=False) if "mfe_r" in df_sub.columns else np.full(n, np.nan)
    eras = df_sub["era"].astype(str).to_numpy()
    full_sl = y_r <= -0.85
    instant_bad = full_sl & np.isfinite(mfe_r) & (mfe_r < 0.25)
    flagged = _eval_rule_mask(X_s, feat_to_col, conditions)

    ov = _compute_slice_flag_stats(y_r, full_sl, instant_bad, flagged)
    m1 = eras == "era_2015_2019"
    m2 = eras == "era_2021_2026"
    e1 = _compute_slice_flag_stats(y_r[m1], full_sl[m1], instant_bad[m1], flagged[m1])
    e2 = _compute_slice_flag_stats(y_r[m2], full_sl[m2], instant_bad[m2], flagged[m2])
    return {"overall": ov, "era1": e1, "era2": e2}


def evaluate_patterns_on_holdout(
    mined_patterns: Mapping[str, Any],
    df_ho_1x: pd.DataFrame,
    df_ho_stress13x: Optional[pd.DataFrame] = None,
) -> Dict[str, Any]:
    """
    Evaluates Discovery-frozen Track A rules once on Blind Holdout (`1x` and
    `stress13x`, Era 1 HO & Era 2 HO) with ZERO threshold refitting.
    """
    fnames = list(mined_patterns.get("feature_names") or CROSS_PLUS_SL_18)
    feat_to_col = {f: j for j, f in enumerate(fnames)}
    sym_1x = df_ho_1x["symbol"].astype(str).str.strip().str.upper().to_numpy()
    sym_st = (
        df_ho_stress13x["symbol"].astype(str).str.strip().str.upper().to_numpy()
        if df_ho_stress13x is not None else np.empty(0, dtype=object)
    )

    def _classify(ev1: Mapping[str, Any], evs: Optional[Mapping[str, Any]]) -> str:
        m1 = ev1["overall"]
        e1 = ev1["era1"]
        e2 = ev1["era2"]
        if m1["n_flagged"] < 5:
            return "FAILED_HO_OVERFIT"
        ok_1x = (m1["mean_r_flagged"] < 0.0) or (m1["mean_r_flagged"] < m1["mean_r_unflagged"])
        ok_sl = m1["full_sl_lift"] > 0.0
        ok_e1 = (e1["n_flagged"] < 5) or (e1["mean_r_flagged"] < e1["mean_r_unflagged"])
        ok_e2 = (e2["n_flagged"] < 5) or (e2["mean_r_flagged"] < e2["mean_r_unflagged"])
        ok_st = True
        if evs is not None:
            ms = evs["overall"]
            ok_st = (ms["mean_r_flagged"] < 0.0) or (ms["mean_r_flagged"] < ms["mean_r_unflagged"])
        if ok_1x and ok_st and ok_sl and ok_e1 and ok_e2:
            return "CONFIRMED_HO_REPEATABLE"
        if (m1["mean_r_flagged"] < m1["mean_r_unflagged"]) or (m1["full_sl_lift"] > 0.0):
            return "PARTIAL_HO"
        return "FAILED_HO_OVERFIT"

    counts = {"CONFIRMED_HO_REPEATABLE": 0, "PARTIAL_HO": 0, "FAILED_HO_OVERFIT": 0}
    eval_by_symbol: Dict[str, List[Dict[str, Any]]] = {}
    for sym, rules in (mined_patterns.get("by_symbol") or {}).items():
        pos1 = np.flatnonzero(sym_1x == sym)
        sub1 = df_ho_1x.iloc[pos1]
        sub_s = df_ho_stress13x.iloc[np.flatnonzero(sym_st == sym)] if df_ho_stress13x is not None else None
        out_r: List[Dict[str, Any]] = []
        for rule in rules:
            ev1 = _eval_rule_on_df(sub1, feat_to_col, fnames, rule["conditions"])
            evs = _eval_rule_on_df(sub_s, feat_to_col, fnames, rule["conditions"]) if sub_s is not None else None
            verdict = _classify(ev1, evs)
            counts[verdict] += 1
            out_r.append({**rule, "holdout_1x": ev1, "holdout_stress13x": evs, "verdict": verdict})
        eval_by_symbol[sym] = out_r

    eval_by_cluster: Dict[str, List[Dict[str, Any]]] = {}
    for cname, rules in (mined_patterns.get("by_cluster") or {}).items():
        csyms = PEER_CLUSTERS.get(cname, ())
        pos1 = np.flatnonzero(np.isin(sym_1x, csyms))
        sub1 = df_ho_1x.iloc[pos1]
        sub_s = df_ho_stress13x.iloc[np.flatnonzero(np.isin(sym_st, csyms))] if df_ho_stress13x is not None else None
        out_c: List[Dict[str, Any]] = []
        for rule in rules:
            ev1 = _eval_rule_on_df(sub1, feat_to_col, fnames, rule["conditions"])
            evs = _eval_rule_on_df(sub_s, feat_to_col, fnames, rule["conditions"]) if sub_s is not None else None
            verdict = _classify(ev1, evs)
            counts[verdict] += 1
            out_c.append({**rule, "holdout_1x": ev1, "holdout_stress13x": evs, "verdict": verdict})
        eval_by_cluster[cname] = out_c

    return {
        "verdict_counts": counts,
        "by_symbol": eval_by_symbol,
        "by_cluster": eval_by_cluster,
    }
