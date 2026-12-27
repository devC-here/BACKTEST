#!/usr/bin/env python3
"""
DJI30 Cross-Index & Macro Peer Miner (`ta_edge_sop/four_frontiers/dji30_cross_index_miner.py`)
===============================================================================================
Strictly-causal multi-index & cross-asset strategy miner for `DJI30` using ONLY the
5 live macro datasets (`DJI30`, `SPXUSD`, `XAUUSD`, `UKXGBP`, `FRXEUR`).
Zero reference to `USATECHIDXUSD`, `NSXUSD`, or `USDJPY`.

Key Guarantees:
  1. Strict UTC timestamp (`close_time_ms`) alignment via `pd.merge_asof(..., direction='backward')`
     + `.ffill()` + `shift_past` (never `.bfill()`, never integer week-number joins across
     assets with differing era week numbering).
  2. Strict Discovery / Holdout separation: Discovery peer M15 bars are loaded strictly
     within `DJI30`'s Discovery `Seg 0..3` timestamp bounds `[seg_min_ms, seg_max_ms]`;
     blind Holdout chunks load overlapping peer weeks `[chunk_start_ms - 35d, chunk_end_ms]`
     and run `run_matching_loop(..., enforce_subsequent_tick=True)` with `workers=1`
     to prevent `BrokenProcessPool` OOM.
  3. Graded via `grade_dual_era_viability(..., stage='HOLDOUT')` (>= 5.00% combined ann floor)
     with `target_risk_usd=75.0` and Gate-0 truncation audit (`0` violations required).
"""
from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ta_edge_sop.intraday_families_10yr import (  # noqa: E402
    _exit_flags_from_mode,
    _merge_composite_m15_kernel,
    _merge_composite_m15_kernel_trail,
)
from ta_edge_sop.lib import (  # noqa: E402
    apply_exit_profile,
    atr,
    cartesian_grid,
    donchian_prev,
    efficiency_ratio,
    ema,
    finalize_signals,
    kalman_1d,
    rolling_std,
    rsi,
    shift_past,
)
from ta_edge_sop.ta_core import (  # noqa: E402
    CERTIFIED_TIERS,
    _build_segment_context,
    _max_dd_pct,
    _sim_segment_bars_with_sl,
    build_dynamic_exit_signals_v3,
    compute_account_metrics,
    compute_causal_week_end,
    evaluate_ta_candidate,
    grade_dual_era_viability,
    max_same_symbol_seed_overlap_pct,
)
from ta_edge_sop.four_frontiers.dukascopy_macro_miner import (  # noqa: E402
    _load_era_holdout_chunk_with_warmup,
    _widen_spread,
    build_discovery_m15_cache,
    get_macro_asset_spec,
    load_dual_era_split,
    register_macro_miner_specs,
)
from tick_engine.core.causal_bars import (  # noqa: E402
    align_htf_to_ltf,
    build_causal_time_bars,
    get_session_hours,
    resample_causal_bars,
)
from tick_engine.core.config import PIP_SIZES, PIP_VALUES_USD  # noqa: E402
from tick_engine.core.dataloader import load_ticks  # noqa: E402
from tick_engine.core.engine import TICK_DTYPE, run_matching_loop  # noqa: E402

TARGET_SYMBOL = "DJI30"
PEER_MACRO_SYMBOLS: Tuple[str, ...] = ("SPXUSD", "XAUUSD", "UKXGBP", "FRXEUR")
INDEX_5_SYMBOLS: Tuple[str, ...] = ("DJI30", "SPXUSD", "XAUUSD", "UKXGBP", "FRXEUR")
EXCLUDED_SYMBOLS = frozenset({"USDJPY", "USATECHIDXUSD", "NSXUSD"})

DEFAULT_TIMEFRAMES: Tuple[int, ...] = (60, 120, 180, 240)
DJX_FAMILIES: Tuple[str, ...] = (
    "DJX_01", "DJX_02", "DJX_03", "DJX_04",
    "DJX_05", "DJX_06", "DJX_07", "DJX_08",
)
DJX_FAMILY_NAMES: Dict[str, str] = {
    "DJX_01": "DJI_SPX_RATIO_MEAN_REVERSION",
    "DJX_02": "SPX_LEAD_BREAKOUT_CONFIRMATION",
    "DJX_03": "EURO_TO_US_OPEN_HANDOVER",
    "DJX_04": "XAU_DJI_FLIGHT_TO_SAFETY_DIVERGENCE",
    "DJX_05": "GLOBAL_EQUITY_BREADTH_PULLBACK",
    "DJX_06": "ASYM_US_CASH_DIP_BUY_UPTREND",
    "DJX_07": "DJI_SPX_VOL_RATIO_COMP_BREAKOUT",
    "DJX_08": "POWER_HOUR_CROSS_INDEX_DRIFT",
}
DAY_MS = 86_400_000


def _roll_mean_std_causal(arr: np.ndarray, w: int) -> Tuple[np.ndarray, np.ndarray]:
    s = pd.Series(np.asarray(arr, dtype=np.float64))
    mp_req = max(8, w // 3)
    mu = s.rolling(w, min_periods=mp_req).mean().to_numpy(np.float64)
    sd = np.maximum(s.rolling(w, min_periods=mp_req).std(ddof=0).to_numpy(np.float64), 1e-9)
    return mu, sd


def _causal_log_ret(arr: np.ndarray, lb: int) -> np.ndarray:
    n = len(arr)
    out = np.full(n, np.nan, dtype=np.float64)
    ok = np.isfinite(arr) & (arr > 0.0)
    lc = np.full(n, np.nan, dtype=np.float64)
    lc[ok] = np.log(arr[ok])
    if n > lb:
        out[lb:] = lc[lb:] - lc[:-lb]
    return out


def _causal_log_ret_z(arr: np.ndarray, lb: int, win: int) -> np.ndarray:
    ret = _causal_log_ret(arr, lb)
    mu, sd = _roll_mean_std_causal(ret, win)
    return (ret - mu) / sd


def _norm_dt_df(df: pd.DataFrame) -> pd.DataFrame:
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


def _resample_peer_close(src: pd.DataFrame | pd.Series, sym: str, tf_min: int) -> pd.Series:
    ps = float(get_macro_asset_spec(sym)["pip_size"]) if sym in INDEX_5_SYMBOLS else float(PIP_SIZES.get(sym, 0.1))
    if isinstance(src, pd.Series):
        ser = src.dropna()
        if ser.empty:
            return pd.Series(dtype=np.float64)
        idx = pd.to_datetime(ser.index)
        if idx.tz is not None:
            idx = idx.tz_localize(None)
        df = pd.DataFrame(
            {
                "open": ser.to_numpy(np.float64),
                "high": ser.to_numpy(np.float64),
                "low": ser.to_numpy(np.float64),
                "close": ser.to_numpy(np.float64),
            },
            index=idx.as_unit("ms"),
        )
    else:
        df = _norm_dt_df(src)
    if df.empty or "close" not in df.columns:
        return pd.Series(dtype=np.float64)
    if tf_min == 15:
        out = df["close"].astype(np.float64)
    else:
        for col in ("open", "high", "low"):
            if col not in df.columns:
                df[col] = df["close"]
        res = resample_causal_bars(df, timeframe_min=int(tf_min), pip_size=ps)
        if res.empty:
            return pd.Series(dtype=np.float64)
        out = res["close"].astype(np.float64)
    out = out.sort_index()
    if out.index.has_duplicates:
        out = out[~out.index.duplicated(keep="last")]
    return out


# ==============================================================================
# 1. Causal Peer File Index & Timestamp-Bounded Panel Builders
# ==============================================================================
def locate_macro_base_dir(symbol: str, input_root: Path) -> Path:
    sym = str(symbol).strip().upper()
    if sym in EXCLUDED_SYMBOLS:
        raise ValueError(f"Excluded symbol requested: {sym}")
    sym_l = sym.lower()
    root = Path(input_root)
    cands = [
        root / f"trd-10yr-macro-{sym_l}",
        root / f"trd-10yr-macro-{sym_l}" / sym,
        root / sym,
        root / sym_l,
        root / "datasets" / "devchaudharyyy2" / f"trd-10yr-macro-{sym_l}",
        root / "datasets" / "devchaudharyyy2" / f"trd-10yr-macro-{sym_l}" / sym,
        root,
    ]
    for c in cands:
        if c.is_dir() and len(list(c.glob("era_*"))) >= 2:
            return c
    for m_json in sorted(root.rglob("split_10yr_100_100.json")):
        try:
            d = json.loads(m_json.read_text(encoding="utf-8"))
            if str(d.get("symbol", "")).upper() == sym:
                return m_json.parent
        except Exception:
            continue
    for a_json in sorted(root.rglob(f"audit_{sym}.json")):
        return a_json.parent
    raise FileNotFoundError(f"Cannot locate macro directory for {sym} under {input_root}")


def _parquet_ts_bounds(wp: Path) -> Optional[Tuple[int, int]]:
    try:
        import pyarrow.parquet as pq
        pf = pq.ParquetFile(wp)
        schema = pf.schema_arrow
        names = set(schema.names)
        meta = schema.metadata or {}
        if {"dt", "b", "sp"}.issubset(names) and b"ts0" in meta:
            ts0 = int(meta[b"ts0"].decode("ascii"))
            dt_arr = pf.read(columns=["dt"])["dt"].to_numpy()
            if len(dt_arr) == 0:
                return None
            return ts0 + int(dt_arr[0]), ts0 + int(np.sum(dt_arr, dtype=np.int64))
        md = pf.metadata
        if md is not None and md.num_row_groups > 0 and "timestamp" in names:
            c_idx = schema.names.index("timestamp")
            mins: List[int] = []
            maxs: List[int] = []
            for rg in range(md.num_row_groups):
                st = md.row_group(rg).column(c_idx).statistics
                if st is not None and st.has_min_max:
                    mins.append(int(st.min))
                    maxs.append(int(st.max))
            if mins and maxs:
                return min(mins), max(maxs)
    except Exception:
        pass
    try:
        ticks = load_ticks(wp, mmap=True)
        if len(ticks) == 0:
            return None
        return int(ticks["timestamp"][0]), int(ticks["timestamp"][-1])
    except Exception:
        return None


def index_peer_week_parquets(peer: str, input_root: Path) -> List[Tuple[int, int, Path]]:
    base = locate_macro_base_dir(peer, input_root)
    rows: List[Tuple[int, int, Path]] = []
    for era_d in sorted(base.glob("era_*")):
        if not era_d.is_dir():
            continue
        for wp in sorted(era_d.glob("week_*.parquet")):
            bounds = _parquet_ts_bounds(wp)
            if bounds is not None:
                rows.append((bounds[0], bounds[1], wp))
    rows.sort(key=lambda x: (x[0], x[1]))
    return rows


def build_peer_m15_for_span(
    peer_symbol: str,
    week_index: Sequence[Tuple[int, int, Path]],
    start_ms: int,
    end_ms: int,
    pip_size: float,
) -> pd.Series:
    """Loads peer tick parquets overlapping `[start_ms, end_ms]` and builds causal M15 closes."""
    sel_paths = [wp for mn, mx, wp in week_index if mx >= int(start_ms) and mn <= int(end_ms)]
    if not sel_paths:
        return pd.Series(dtype=np.float64)
    parts: List[pd.Series] = []
    for wp in sel_paths:
        try:
            ticks = load_ticks(wp, mmap=True)
        except Exception:
            continue
        if len(ticks) == 0:
            continue
        bars = build_causal_time_bars(ticks, timeframe_min=15, pip_size=float(pip_size))
        if not bars.empty:
            s = bars["close"].astype(np.float64)
            parts.append(s)
    if not parts:
        return pd.Series(dtype=np.float64)
    merged = pd.concat(parts).sort_index()
    idx = pd.to_datetime(merged.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    merged.index = idx.as_unit("ms")
    if merged.index.has_duplicates:
        merged = merged[~merged.index.duplicated(keep="last")]
    t0 = pd.to_datetime(int(start_ms), unit="ms")
    t1 = pd.to_datetime(int(end_ms), unit="ms")
    return merged.loc[(merged.index >= t0) & (merged.index <= t1)].copy()


def build_peer_panel_for_span(
    peer_indices: Dict[str, List[Tuple[int, int, Path]]],
    start_ms: int,
    end_ms: int,
) -> pd.DataFrame:
    cols: Dict[str, pd.Series] = {}
    for peer in PEER_MACRO_SYMBOLS:
        ps = float(get_macro_asset_spec(peer)["pip_size"])
        ser = build_peer_m15_for_span(peer, peer_indices.get(peer, ()), start_ms, end_ms, ps)
        if not ser.empty:
            cols[peer] = ser
    if not cols:
        return pd.DataFrame()
    panel = pd.DataFrame(cols).sort_index().ffill()
    idx = pd.to_datetime(panel.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    panel.index = idx.as_unit("ms")
    return panel


# ==============================================================================
# 2. Strictly Causal Peer Close Alignment & Cross-Asset Features
# ==============================================================================
def align_macro_peers_to_bars(
    bars: pd.DataFrame,
    peer_m15_source: Any,
    tf_min: int,
    target_symbol: str = TARGET_SYMBOL,
    peer_tf_cache: Optional[Dict[str, pd.Series]] = None,
) -> Tuple[pd.DataFrame, int]:
    """
    Strictly causal alignment of `(SPXUSD, XAUUSD, UKXGBP, FRXEUR)` M15 closes onto
    target `bars.index` via `resample_causal_bars(..., closed='right', label='right')`
    and `pd.merge_asof(..., direction='backward')` + `.ffill()` (ZERO `.bfill()`).
    """
    t_sym = str(target_symbol).upper()
    bars_idx = pd.to_datetime(bars.index)
    if bars_idx.tz is not None:
        bars_idx = bars_idx.tz_localize(None)
    bars_idx = bars_idx.as_unit("ms")

    peer_tf: Dict[str, pd.Series] = {}
    if isinstance(peer_m15_source, pd.DataFrame):
        norm_p = _norm_dt_df(peer_m15_source)
        for s in INDEX_5_SYMBOLS:
            if s in norm_p.columns:
                if peer_tf_cache is not None and s in peer_tf_cache:
                    peer_tf[s] = peer_tf_cache[s]
                else:
                    ser = _resample_peer_close(norm_p[s], s, tf_min)
                    if not ser.empty:
                        peer_tf[s] = ser
                        if peer_tf_cache is not None:
                            peer_tf_cache[s] = ser
    elif isinstance(peer_m15_source, dict):
        for s in INDEX_5_SYMBOLS:
            if s in peer_m15_source:
                if peer_tf_cache is not None and s in peer_tf_cache:
                    peer_tf[s] = peer_tf_cache[s]
                else:
                    ser = _resample_peer_close(peer_m15_source[s], s, tf_min)
                    if not ser.empty:
                        peer_tf[s] = ser
                        if peer_tf_cache is not None:
                            peer_tf_cache[s] = ser

    first_bar_ts = bars_idx[0]
    pre_idx = pd.DatetimeIndex([], dtype="datetime64[ms]")
    if t_sym in peer_tf and not peer_tf[t_sym].empty:
        p_t = peer_tf[t_sym].index
        pre_idx = p_t[p_t < first_bar_ts]
    n_pre = int(len(pre_idx))
    ext_idx = pre_idx.append(bars_idx) if n_pre > 0 else bars_idx
    ext_base = pd.DataFrame(index=ext_idx)
    ext_base.index.name = "ts"

    aligned: Dict[str, np.ndarray] = {}
    t_close = bars["close"].to_numpy(dtype=np.float64)
    if n_pre > 0 and t_sym in peer_tf and not peer_tf[t_sym].empty:
        pre_df = peer_tf[t_sym].loc[peer_tf[t_sym].index < first_bar_ts].rename(t_sym).to_frame()
        pre_al = pd.merge_asof(
            pd.DataFrame(index=pre_idx), pre_df, left_index=True, right_index=True, direction="backward"
        )[t_sym].ffill().to_numpy(dtype=np.float64)
        aligned[t_sym] = np.concatenate([pre_al, t_close])
    elif n_pre > 0:
        aligned[t_sym] = np.concatenate([np.full(n_pre, np.nan, dtype=np.float64), t_close])
    else:
        aligned[t_sym] = t_close

    for s in PEER_MACRO_SYMBOLS:
        ser = peer_tf.get(s)
        if ser is None or ser.empty:
            aligned[s] = np.full(len(ext_idx), np.nan, dtype=np.float64)
            continue
        merged = pd.merge_asof(
            ext_base, ser.rename(s).to_frame(), left_index=True, right_index=True, direction="backward"
        )
        aligned[s] = merged[s].ffill().to_numpy(dtype=np.float64)

    return pd.DataFrame(aligned, index=ext_idx), n_pre


def compute_djx_feature_bundle(
    aligned: pd.DataFrame,
    target_symbol: str = TARGET_SYMBOL,
    n_pre: int = 0,
) -> Dict[str, np.ndarray]:
    """Computes strictly causal cross-index / gold / euro peer features on `aligned`."""
    t_sym = str(target_symbol).upper()
    n_ext = len(aligned)
    n_out = max(0, n_ext - int(n_pre))
    if n_out == 0:
        return {}

    def _keep(arr: np.ndarray) -> np.ndarray:
        return np.ascontiguousarray(arr[n_pre:], dtype=np.float64)

    c_dji = aligned[t_sym].to_numpy(np.float64) if t_sym in aligned.columns else np.full(n_ext, np.nan)
    c_spx = aligned["SPXUSD"].to_numpy(np.float64) if "SPXUSD" in aligned.columns else np.full(n_ext, np.nan)
    c_xau = aligned["XAUUSD"].to_numpy(np.float64) if "XAUUSD" in aligned.columns else np.full(n_ext, np.nan)
    c_ukx = aligned["UKXGBP"].to_numpy(np.float64) if "UKXGBP" in aligned.columns else np.full(n_ext, np.nan)
    c_frx = aligned["FRXEUR"].to_numpy(np.float64) if "FRXEUR" in aligned.columns else np.full(n_ext, np.nan)

    lp_dji = np.where(np.isfinite(c_dji) & (c_dji > 0.0), np.log(np.maximum(c_dji, 1e-9)), np.nan)
    lp_spx = np.where(np.isfinite(c_spx) & (c_spx > 0.0), np.log(np.maximum(c_spx, 1e-9)), np.nan)
    lp_xau = np.where(np.isfinite(c_xau) & (c_xau > 0.0), np.log(np.maximum(c_xau, 1e-9)), np.nan)

    feats: Dict[str, np.ndarray] = {}

    # 1. DJI / SPX ratio z-scores & Kalman 1D innovation z-score
    ratio = lp_dji - lp_spx
    for w in (32, 64, 96):
        mu, sd = _roll_mean_std_causal(ratio, w)
        feats[f"ratio_z_{w}"] = _keep((ratio - mu) / sd)
    _, k_innov = kalman_1d(np.nan_to_num(ratio, nan=0.0), q_scale=0.02)
    valid_r = np.isfinite(ratio)
    k_innov = np.where(valid_r, k_innov, np.nan)
    feats["ratio_kal_z"] = _keep(k_innov)

    # 2. Peer rolling log returns & z-scores
    for lb in (1, 2, 4, 8, 12, 24):
        d_ret = _causal_log_ret(c_dji, lb)
        s_ret = _causal_log_ret(c_spx, lb)
        x_ret = _causal_log_ret(c_xau, lb)
        u_ret = _causal_log_ret(c_ukx, lb)
        f_ret = _causal_log_ret(c_frx, lb)

        feats[f"dji_ret_{lb}"] = _keep(d_ret)
        feats[f"spx_ret_{lb}"] = _keep(s_ret)
        feats[f"xau_ret_{lb}"] = _keep(x_ret)
        feats[f"euro_ret_{lb}"] = _keep(0.5 * (np.nan_to_num(u_ret, nan=0.0) + np.nan_to_num(f_ret, nan=0.0)))
        feats[f"eq_breadth_{lb}"] = _keep(
            (np.nan_to_num(s_ret, nan=0.0) + np.nan_to_num(u_ret, nan=0.0) + np.nan_to_num(f_ret, nan=0.0)) / 3.0
        )

        # Spread return differentials
        sp_diff = s_ret - d_ret
        mu_sd, sd_sd = _roll_mean_std_causal(sp_diff, 64)
        feats[f"spx_lead_z_{lb}"] = _keep((sp_diff - mu_sd) / sd_sd)

        xa_diff = x_ret - d_ret
        mu_xa, sd_xa = _roll_mean_std_causal(xa_diff, 64)
        feats[f"xau_div_z_{lb}"] = _keep((xa_diff - mu_xa) / sd_xa)

    # 3. Peer z-scores over 48/64 bars
    feats["spx_z2"] = _keep(_causal_log_ret_z(c_spx, 2, 48))
    feats["spx_z4"] = _keep(_causal_log_ret_z(c_spx, 4, 48))
    feats["dji_z2"] = _keep(_causal_log_ret_z(c_dji, 2, 48))
    feats["dji_z4"] = _keep(_causal_log_ret_z(c_dji, 4, 48))
    feats["xau_z4"] = _keep(_causal_log_ret_z(c_xau, 4, 48))
    feats["euro_z4"] = _keep(0.5 * (_causal_log_ret_z(c_ukx, 4, 48) + _causal_log_ret_z(c_frx, 4, 48)))

    # 4. SPXUSD structural EMA trend + SPXUSD Donchian breakout (shifted by 1 bar!)
    spx_safe = np.nan_to_num(c_spx, nan=0.0)
    spx_e20 = ema(spx_safe, 20)
    spx_e50 = ema(spx_safe, 50)
    feats["spx_bull"] = _keep((np.isfinite(c_spx) & (spx_e20 > spx_e50)).astype(np.float64))
    feats["spx_bear"] = _keep((np.isfinite(c_spx) & (spx_e20 < spx_e50)).astype(np.float64))

    spx_hi20, spx_lo20 = donchian_prev(spx_safe, spx_safe, 20)
    feats["spx_brk_up"] = _keep((np.isfinite(c_spx) & np.isfinite(spx_hi20) & (c_spx > spx_hi20)).astype(np.float64))
    feats["spx_brk_dn"] = _keep((np.isfinite(c_spx) & np.isfinite(spx_lo20) & (c_spx < spx_lo20)).astype(np.float64))

    # 5. XAU calm volatility & DJI/SPX vol ratio
    r1_dji = _causal_log_ret(c_dji, 1)
    r1_spx = _causal_log_ret(c_spx, 1)
    r1_xau = _causal_log_ret(c_xau, 1)
    v_dji_12 = rolling_std(np.nan_to_num(r1_dji, nan=0.0), 12)
    v_dji_48 = np.maximum(rolling_std(np.nan_to_num(r1_dji, nan=0.0), 48), 1e-8)
    v_spx_12 = np.maximum(rolling_std(np.nan_to_num(r1_spx, nan=0.0), 12), 1e-8)
    v_xau_12 = rolling_std(np.nan_to_num(r1_xau, nan=0.0), 12)
    v_xau_48 = np.maximum(rolling_std(np.nan_to_num(r1_xau, nan=0.0), 48), 1e-8)

    feats["xau_vol_rel"] = _keep(v_xau_12 / v_xau_48)
    feats["dji_vol_comp"] = _keep(v_dji_12 / v_dji_48)
    vol_rat = np.log(np.maximum(v_dji_12, 1e-8) / v_spx_12)
    mu_vr, sd_vr = _roll_mean_std_causal(vol_rat, 48)
    feats["vol_ratio_z"] = _keep((vol_rat - mu_vr) / sd_vr)

    # 6. Global Equity Breadth Score (-3 to +3 causal sign sum of 4-bar / 12-bar returns)
    ukx_safe = np.nan_to_num(c_ukx, nan=0.0)
    frx_safe = np.nan_to_num(c_frx, nan=0.0)
    br_12 = (
        np.sign(np.nan_to_num(_causal_log_ret(spx_safe, 12), nan=0.0))
        + np.sign(np.nan_to_num(_causal_log_ret(ukx_safe, 12), nan=0.0))
        + np.sign(np.nan_to_num(_causal_log_ret(frx_safe, 12), nan=0.0))
    )
    feats["breadth_12"] = _keep(br_12)
    # Also lagged by 1 bar of SPX trend confirmation
    feats["xau_spx_anti"] = _keep(_causal_log_ret(c_xau, 4) - _causal_log_ret(c_spx, 4))
    _ = lp_xau
    return feats


def precompute_djx_indicators(ctx: Dict[str, Any], djx_feats: Dict[str, np.ndarray]) -> Dict[str, Any]:
    h = np.asarray(ctx["h"], dtype=np.float64)
    l = np.asarray(ctx["l"], dtype=np.float64)
    c = np.asarray(ctx["c"], dtype=np.float64)
    o = np.asarray(ctx["o"], dtype=np.float64)
    ps = float(ctx["ps"])
    n = int(ctx["n"])

    atr14 = atr(h, l, c, 14)
    atr14_pips = np.maximum(atr14 / ps, 5.0)
    ind: Dict[str, Any] = {
        **ctx,
        **djx_feats,
        "o": o,
        "h": h,
        "l": l,
        "c": c,
        "atr14": atr14,
        "atr14_pips": atr14_pips,
        "rsi2": rsi(c, 2),
        "rsi6": rsi(c, 6),
        "e20": ema(c, 20),
        "e50": ema(c, 50),
        "er20": efficiency_ratio(c, 20),
        "sp_ok_cache": {},
    }
    return ind


# ==============================================================================
# 3. 8 Strictly-Causal Cross-Index & Macro Families (`DJX_01..DJX_08`)
# ==============================================================================
def build_djx_family_grid(family: str) -> List[Dict[str, Any]]:
    f = str(family).strip().upper()
    if f == "DJX_01":
        return cartesian_grid(
            win=[32, 64, 96],
            z_th=[1.5, 2.0],
            use_kal=[0, 1],
            sess=["us_cash", "all"],
            sl_m=[1.8, 2.5],
            tp_m=[3.2, 4.5],
            max_hold=[24],
            exit_mode=["tp_time", "ind_exit"],
        )
    if f == "DJX_02":
        return cartesian_grid(
            lb=[2, 4, 8],
            lead_th=[0.8, 1.4],
            req_brk=[0, 1],
            sl_m=[1.8, 2.5],
            tp_m=[3.5, 5.0],
            max_hold=[20],
            exit_mode=["tp_time", "be_ratchet", "chandelier_22"],
        )
    if f == "DJX_03":
        return cartesian_grid(
            lb=[4, 8, 12],
            euro_th=[0.002, 0.004],
            fade=[0, 1],
            sl_m=[1.8, 2.6],
            tp_m=[3.2, 4.8],
            max_hold=[18],
            exit_mode=["tp_time", "be_ratchet"],
        )
    if f == "DJX_04":
        return cartesian_grid(
            lb=[4, 8],
            div_th=[1.3, 1.8],
            rsi_cap=[35.0, 45.0],
            sl_m=[1.8, 2.5],
            tp_m=[3.2, 4.8],
            max_hold=[24],
            exit_mode=["tp_time", "ind_exit"],
        )
    if f == "DJX_05":
        return cartesian_grid(
            br_min=[2.0, 3.0],
            rsi_th=[30.0, 40.0],
            asym=[0, 1],
            sl_m=[1.8, 2.5],
            tp_m=[3.4, 5.0],
            max_hold=[24],
            exit_mode=["tp_time", "be_ratchet", "chandelier_22"],
        )
    if f == "DJX_06":
        return cartesian_grid(
            dip_z=[0.9, 1.4],
            xau_cap=[1.25, 1.60],
            rsi_th=[38.0, 48.0],
            sl_m=[1.8, 2.6],
            tp_m=[3.5, 5.2],
            max_hold=[24],
            exit_mode=["tp_time", "be_ratchet", "chandelier_22"],
        )
    if f == "DJX_07":
        return cartesian_grid(
            comp_cap=[0.75, 0.90],
            vr_z=[0.5, 1.0],
            spx_th=[0.8, 1.3],
            sl_m=[1.6, 2.4],
            tp_m=[3.4, 5.0],
            max_hold=[24],
            exit_mode=["tp_time", "be_ratchet", "chandelier_22"],
        )
    if f == "DJX_08":
        return cartesian_grid(
            lb=[2, 4],
            lead_th=[0.9, 1.5],
            h_start=[16, 17],
            sl_m=[1.6, 2.4],
            tp_m=[3.0, 4.5],
            max_hold=[16],
            roll_flat=[21, -1],
            exit_mode=["tp_time"],
        )
    raise ValueError(f"Unknown DJX family: {family!r}")


def compute_djx_raw_entries(
    family: str,
    ind: Dict[str, Any],
    params: Dict[str, Any],
    max_sp: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    f = str(family).strip().upper()
    n = int(ind["n"])
    if n < 30:
        z = np.zeros(n, dtype=np.int8)
        u = np.zeros(n, dtype=np.uint8)
        return z, u, u, 0

    sp_ok = ind["sp_ok_cache"].get(max_sp)
    if sp_ok is None:
        sp_ok = np.asarray(ind["sp"], dtype=np.float64) <= float(max_sp)
        ind["sp_ok_cache"][max_sp] = sp_ok

    o_hr = np.asarray(ind["o_hr"], dtype=np.int8)
    us_cash = (o_hr >= 13) & (o_hr <= 20)
    us_open = (o_hr >= 13) & (o_hr <= 16)
    c = ind["c"]
    rsi6 = ind["rsi6"]
    e20 = ind["e20"]
    e50 = ind["e50"]

    sig_l = np.zeros(n, dtype=bool)
    sig_s = np.zeros(n, dtype=bool)
    el = np.zeros(n, dtype=bool)
    ex_s = np.zeros(n, dtype=bool)

    if f == "DJX_01":
        rz = ind[f"ratio_z_{int(params['win'])}"]
        z_th = float(params["z_th"])
        use_kal = int(params.get("use_kal", 0))
        kz = ind["ratio_kal_z"]
        spx_up = ind["spx_bull"] > 0.5
        spx_dn = ind["spx_bear"] > 0.5
        win_ok = us_cash if params.get("sess", "us_cash") == "us_cash" else np.ones(n, dtype=bool)
        if use_kal:
            sig_l = win_ok & np.isfinite(rz) & np.isfinite(kz) & (rz <= -z_th) & (kz <= -0.8) & (~spx_dn | (rsi6 < 45.0))
            sig_s = win_ok & np.isfinite(rz) & np.isfinite(kz) & (rz >= z_th) & (kz >= 0.8) & (~spx_up | (rsi6 > 55.0))
        else:
            sig_l = win_ok & np.isfinite(rz) & (rz <= -z_th)
            sig_s = win_ok & np.isfinite(rz) & (rz >= z_th)
        el = np.isfinite(rz) & (rz >= 0.1)
        ex_s = np.isfinite(rz) & (rz <= -0.1)

    elif f == "DJX_02":
        lb = int(params["lb"])
        lz = ind[f"spx_lead_z_{lb}"]
        spx_r = ind[f"spx_ret_{lb}"]
        th = float(params["lead_th"])
        req_brk = int(params.get("req_brk", 0))
        brk_l = (ind["spx_brk_up"] > 0.5) if req_brk else (spx_r > 0.0)
        brk_s = (ind["spx_brk_dn"] > 0.5) if req_brk else (spx_r < 0.0)
        sig_l = us_cash & np.isfinite(lz) & (lz >= th) & brk_l & (ind["atr_rel"] >= 0.75)
        sig_s = us_cash & np.isfinite(lz) & (lz <= -th) & brk_s & (ind["atr_rel"] >= 0.75)
        el = np.isfinite(lz) & (lz <= -0.2)
        ex_s = np.isfinite(lz) & (lz >= 0.2)

    elif f == "DJX_03":
        lb = int(params["lb"])
        e_ret = ind[f"euro_ret_{lb}"]
        d_ret = ind[f"dji_ret_{lb}"]
        eth = float(params["euro_th"])
        fade = int(params.get("fade", 0))
        if fade:
            sig_l = us_open & np.isfinite(e_ret) & (e_ret <= -eth) & (d_ret < 0.0) & (rsi6 < 48.0)
            sig_s = us_open & np.isfinite(e_ret) & (e_ret >= eth) & (d_ret > 0.0) & (rsi6 > 52.0)
        else:
            sig_l = us_open & np.isfinite(e_ret) & (e_ret >= eth) & (ind["spx_ret_2"] >= 0.0)
            sig_s = us_open & np.isfinite(e_ret) & (e_ret <= -eth) & (ind["spx_ret_2"] <= 0.0)
        el = np.isfinite(ind["dji_z2"]) & (ind["dji_z2"] >= 1.5)
        ex_s = np.isfinite(ind["dji_z2"]) & (ind["dji_z2"] <= -1.5)

    elif f == "DJX_04":
        lb = int(params["lb"])
        xz = ind[f"xau_div_z_{lb}"]
        th = float(params["div_th"])
        rc = float(params["rsi_cap"])
        sig_l = us_cash & np.isfinite(xz) & (xz >= th) & np.isfinite(rsi6) & (rsi6 <= rc) & (ind["spx_bull"] > 0.5)
        sig_s = us_cash & np.isfinite(xz) & (xz <= -th) & np.isfinite(rsi6) & (rsi6 >= (100.0 - rc)) & (ind["spx_bear"] > 0.5)
        el = np.isfinite(xz) & (xz <= 0.0)
        ex_s = np.isfinite(xz) & (xz >= 0.0)

    elif f == "DJX_05":
        br = ind["breadth_12"]
        bmin = float(params["br_min"])
        rth = float(params["rsi_th"])
        asym = int(params.get("asym", 1))
        sig_l = us_cash & np.isfinite(br) & (br >= bmin) & np.isfinite(rsi6) & (rsi6 <= rth) & (c > e50)
        if asym == 0:
            sig_s = us_cash & np.isfinite(br) & (br <= -bmin) & np.isfinite(rsi6) & (rsi6 >= (100.0 - rth)) & (c < e50)
        el = np.isfinite(rsi6) & (rsi6 >= 65.0)
        ex_s = np.isfinite(rsi6) & (rsi6 <= 35.0)

    elif f == "DJX_06":
        dz = float(params["dip_z"])
        xcap = float(params["xau_cap"])
        rth = float(params["rsi_th"])
        spx_up = (ind["spx_bull"] > 0.5) & (ind["spx_ret_8"] > 0.0)
        spx_dn = (ind["spx_bear"] > 0.5) & (ind["spx_ret_8"] < 0.0)
        xau_calm = np.isfinite(ind["xau_vol_rel"]) & (ind["xau_vol_rel"] <= xcap)
        dip = np.isfinite(ind["dji_z4"]) & (ind["dji_z4"] <= -dz) & np.isfinite(rsi6) & (rsi6 <= rth)
        rip = np.isfinite(ind["dji_z4"]) & (ind["dji_z4"] >= dz * 1.25) & np.isfinite(rsi6) & (rsi6 >= (100.0 - rth * 0.7))
        sig_l = us_cash & spx_up & xau_calm & dip
        sig_s = us_cash & spx_dn & xau_calm & rip
        el = np.isfinite(ind["dji_z4"]) & (ind["dji_z4"] >= 1.2)
        ex_s = np.isfinite(ind["dji_z4"]) & (ind["dji_z4"] <= -1.2)

    elif f == "DJX_07":
        comp = np.isfinite(ind["dji_vol_comp"]) & (ind["dji_vol_comp"] <= float(params["comp_cap"]))
        vr_low = np.isfinite(ind["vol_ratio_z"]) & (ind["vol_ratio_z"] <= -float(params["vr_z"]))
        sz = ind["spx_z2"]
        sth = float(params["spx_th"])
        sig_l = us_cash & (comp | vr_low) & np.isfinite(sz) & (sz >= sth) & (ind["spx_bull"] > 0.5)
        sig_s = us_cash & (comp | vr_low) & np.isfinite(sz) & (sz <= -sth) & (ind["spx_bear"] > 0.5)
        el = np.isfinite(sz) & (sz <= -0.5)
        ex_s = np.isfinite(sz) & (sz >= 0.5)

    elif f == "DJX_08":
        lb = int(params["lb"])
        hs = int(params["h_start"])
        pw_win = (o_hr >= hs) & (o_hr <= 20)
        lz = ind[f"spx_lead_z_{lb}"]
        eq_b = ind[f"eq_breadth_{lb}"]
        th = float(params["lead_th"])
        sig_l = pw_win & np.isfinite(lz) & (lz >= th) & (eq_b > 0.0) & (c >= e20)
        sig_s = pw_win & np.isfinite(lz) & (lz <= -th) & (eq_b < 0.0) & (c <= e20)
        el = o_hr >= 21
        ex_s = o_hr >= 21

    sig_l &= sp_ok
    sig_s &= sp_ok
    warm = min(n, 32)
    sig_l[:warm] = False
    sig_s[:warm] = False
    sl_f, ss_f, el_f, ex_f = finalize_signals(sig_l, sig_s, el, ex_s)
    es = np.zeros(n, dtype=np.int8)
    es[sl_f] = 1
    es[ss_f] = -1
    return es, el_f, ex_f, int(np.count_nonzero(es))


def compute_djx_signals(
    family: str,
    ind: Dict[str, Any],
    params: Dict[str, Any],
    max_sp: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    es, el, ex_s, cnt = compute_djx_raw_entries(family, ind, params, max_sp)
    n = int(ind["n"])
    if n == 0:
        return np.empty(0, dtype=np.int8), np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64), 0

    spec = get_macro_asset_spec(TARGET_SYMBOL)
    ps = float(spec["pip_size"])
    comm_p = round(float(spec["comm_usd"]) / max(float(spec["pip_val_usd"]), 1e-9), 4)
    base_slip = float(spec["base_slip"])
    max_sl_p = float(spec["max_sl_pips"])

    prof = apply_exit_profile(params, default_sl=2.0, default_tp=4.0, default_hold=24, default_roll_flat=-1, default_cooldown=0)
    el_use, ex_use, stale, ratchet, trail_m, be_trig = _exit_flags_from_mode(prof["exit_mode"], el, ex_s, n)
    atr_safe = np.nan_to_num(ind["atr14_pips"], nan=25.0)
    sl_a = np.clip(atr_safe * prof["sl_m"], 7.0, max_sl_p)
    tp_a = np.clip(atr_safe * prof["tp_m"], 10.5, max_sl_p * 3.2)

    roll_flat = int(params.get("roll_flat", prof["roll_flat"]))
    sigs = build_dynamic_exit_signals_v3(
        es, el_use, ex_use, sl_a, tp_a,
        max(5, prof["max_hold"]),
        ind["fri_close"], ind["week_end"], ind["c_hr"],
        ind["bo"], ind["bh"], ind["bl"], ind["bc"],
        ind["ao"], ind["ah"], ind["al"], ind["ac"],
        ind["atr14"], ps, float(comm_p), float(base_slip),
        stale, ratchet, roll_flat, trail_m, be_trig,
        int(params.get("loss_cd", 0)),
        float(params.get("adv_cut", 0.0)),
        int(params.get("prog_lock", 0)),
    )
    return sigs, sl_a, tp_a, cnt


# ==============================================================================
# 4. M15 Single-Position Composite Builder (`2X` / `3X`)
# ==============================================================================
def build_djx_m15_component_arrays(
    m15_ctx: Dict[str, Any],
    comp_spec: Dict[str, Any],
    max_sp: float,
    tf_ind_map: Dict[int, Tuple[Dict[str, Any], Dict[str, Any]]],
) -> Dict[str, Any]:
    tf_min = int(comp_spec["tf"])
    fam = str(comp_spec["family"]).upper()
    params = dict(comp_spec["params"])
    ctx_k, ind_k = tf_ind_map[tf_min]

    es_k, el_k, exs_k, _ = compute_djx_raw_entries(fam, ind_k, params, max_sp)
    prof = apply_exit_profile(params, default_sl=2.0, default_tp=4.0, default_hold=24, default_roll_flat=-1, default_cooldown=0)
    el_use, ex_use, stale, ratchet, trail_m, be_trig = _exit_flags_from_mode(prof["exit_mode"], el_k, exs_k, int(ctx_k["n"]))

    spec = get_macro_asset_spec(TARGET_SYMBOL)
    max_sl_p = float(spec["max_sl_pips"])
    ps = float(spec["pip_size"])
    atr_safe = np.nan_to_num(ind_k["atr14_pips"], nan=25.0)
    sl_k = np.clip(atr_safe * prof["sl_m"], 7.0, max_sl_p)
    tp_k = np.clip(atr_safe * prof["tp_m"], 10.5, max_sl_p * 3.2)
    atr_px_k = np.nan_to_num(ind_k["atr14"], nan=25.0 * ps)

    n15 = int(m15_ctx["n"])
    bms15 = m15_ctx["cm"]
    es15 = np.zeros(n15, dtype=np.int8)
    el15 = np.zeros(n15, dtype=np.uint8)
    exs15 = np.zeros(n15, dtype=np.uint8)
    sl15 = np.full(n15, 25.0, dtype=np.float64)
    tp15 = np.full(n15, 50.0, dtype=np.float64)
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


def compute_djx_composite_m15_signals(
    m15_ctx: Dict[str, Any],
    comp_specs: List[Dict[str, Any]],
    max_sp: float,
    tf_ind_map: Dict[int, Tuple[Dict[str, Any], Dict[str, Any]]],
    precomp_list: Optional[List[Dict[str, Any]]] = None,
    enable_trail: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if precomp_list is None:
        precomp_list = [build_djx_m15_component_arrays(m15_ctx, sp, max_sp, tf_ind_map) for sp in comp_specs]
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

    spec = get_macro_asset_spec(TARGET_SYMBOL)
    ps = float(spec["pip_size"])
    comm_p = round(float(spec["comm_usd"]) / max(float(spec["pip_val_usd"]), 1e-9), 4)
    base_slip = float(spec["base_slip"])
    bo15, bh15, bl15, bc15 = m15_ctx["bo"], m15_ctx["bh"], m15_ctx["bl"], m15_ctx["bc"]
    ao15, ah15, al15, ac15 = m15_ctx["ao"], m15_ctx["ah"], m15_ctx["al"], m15_ctx["ac"]
    fri_close = m15_ctx.get("fri_close", np.zeros(int(m15_ctx["n"]), dtype=np.uint8))

    if enable_trail:
        trail_arr = np.asarray([p.get("trail_m", 0.0) for p in precomp_list], dtype=np.float64)
        be_trig_arr = np.asarray([p.get("be_trig", 1.25) for p in precomp_list], dtype=np.float64)
        return _merge_composite_m15_kernel_trail(
            es_mat, el_mat, exs_mat, sl_mat, tp_mat, atr_mat,
            mh_arr, stale_arr, ratch_arr, roll_arr,
            fri_close, m15_ctx["week_end"], m15_ctx["c_hr"],
            bo15, bh15, bl15, bc15, ao15, ah15, al15, ac15,
            ps, float(comm_p), float(base_slip),
            trail_arr, be_trig_arr,
        )
    return _merge_composite_m15_kernel(
        es_mat, el_mat, exs_mat, sl_mat, tp_mat, atr_mat,
        mh_arr, stale_arr, ratch_arr, roll_arr,
        fri_close, m15_ctx["week_end"], m15_ctx["c_hr"],
        bo15, bh15, bl15, bc15, ao15, ah15, al15, ac15,
        ps, float(comm_p), float(base_slip),
    )


# ==============================================================================
# 5. Runtime Execution & Standalone Renderer + Gate-0 Truncation Audit
# ==============================================================================
def _build_tick_ctx_for_tf(
    base_bars: pd.DataFrame,
    target_symbol: str,
    tf_min: int,
    ps: float,
) -> Dict[str, Any]:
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

    return {
        "symbol": target_symbol, "n": n_bars, "tf": tf_min, "ps": ps, "bars": bars, "cm": bms,
        "o": o, "h": h, "l": l, "c": c, "sp": sp,
        "bo": bo, "bh": bh, "bl": bl, "bc": bc,
        "ao": ao, "ah": ah, "al": al, "ac": ac,
        "o_hr": o_hr, "c_hr": c_hr, "c_dow": c_dow,
        "fri_close": fri_close, "week_end": week_end,
        "atr_rel": atr_rel,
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


def run_standalone_djx_multipair(
    ticks: np.ndarray,
    peer_m15_panel: pd.DataFrame,
    target_symbol: str,
    family: str,
    tf_min: int,
    params: Dict[str, Any],
    max_spread: float,
    pip_size: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_ticks = len(ticks)
    if n_ticks == 0 or peer_m15_panel is None or len(peer_m15_panel) == 0:
        return np.zeros(n_ticks, dtype=np.int8), np.zeros(n_ticks, dtype=np.float64), np.zeros(n_ticks, dtype=np.float64)
    t_sym = str(target_symbol).upper()
    if t_sym in EXCLUDED_SYMBOLS:
        raise ValueError(f"Excluded symbol: {t_sym}")

    base_bars = build_causal_time_bars(ticks, timeframe_min=15, pip_size=pip_size)
    if base_bars.empty:
        return np.zeros(n_ticks, dtype=np.int8), np.zeros(n_ticks, dtype=np.float64), np.zeros(n_ticks, dtype=np.float64)

    ctx = _build_tick_ctx_for_tf(base_bars, t_sym, tf_min, pip_size)
    if int(ctx["n"]) <= 32:
        return np.zeros(n_ticks, dtype=np.int8), np.zeros(n_ticks, dtype=np.float64), np.zeros(n_ticks, dtype=np.float64)

    aligned, n_pre = align_macro_peers_to_bars(ctx["bars"], peer_m15_panel, tf_min=tf_min, target_symbol=t_sym)
    feats = compute_djx_feature_bundle(aligned, t_sym, n_pre=n_pre)
    ind = precompute_djx_indicators(ctx, feats)
    bar_sigs, bar_sl, bar_tp, _ = compute_djx_signals(family, ind, params, max_spread)
    return _map_bars_to_ticks(ticks, ctx["cm"], bar_sigs, bar_sl, bar_tp, pip_size, max_spread)


def run_composite_djx_multipair(
    ticks: np.ndarray,
    peer_m15_panel: pd.DataFrame,
    target_symbol: str,
    components: List[Dict[str, Any]],
    max_spread: float,
    pip_size: float,
    enable_trail: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_ticks = len(ticks)
    if n_ticks == 0 or peer_m15_panel is None or len(peer_m15_panel) == 0 or not components:
        return np.zeros(n_ticks, dtype=np.int8), np.zeros(n_ticks, dtype=np.float64), np.zeros(n_ticks, dtype=np.float64)
    t_sym = str(target_symbol).upper()
    if t_sym in EXCLUDED_SYMBOLS:
        raise ValueError(f"Excluded symbol: {t_sym}")

    base_bars = build_causal_time_bars(ticks, timeframe_min=15, pip_size=pip_size)
    if base_bars.empty or len(base_bars) <= 32:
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
        aligned_k, n_pre_k = align_macro_peers_to_bars(ctx_k["bars"], peer_m15_panel, tf_min=tf_k, target_symbol=t_sym)
        feats_k = compute_djx_feature_bundle(aligned_k, t_sym, n_pre=n_pre_k)
        ind_k = precompute_djx_indicators(ctx_k, feats_k)
        tf_ind_map[tf_k] = (ctx_k, ind_k)

    bar_sigs, bar_sl, bar_tp = compute_djx_composite_m15_signals(
        m15_ctx, components, max_sp=max_spread, tf_ind_map=tf_ind_map, enable_trail=enable_trail
    )
    return _map_bars_to_ticks(ticks, m15_ctx["cm"], bar_sigs, bar_sl, bar_tp, pip_size, max_spread)


def render_djx_strategy(cand: Dict[str, Any]) -> str:
    symbol = str(cand.get("symbol", TARGET_SYMBOL)).upper()
    cid = str(cand["candidate_id"])
    family = str(cand["family"]).upper()
    tf_min = int(cand["tf"])
    spec = get_macro_asset_spec(symbol)
    max_sp = float(cand.get("max_spread", spec["max_spread"]))
    t_risk = float(cand.get("target_risk_usd", spec["target_risk_usd"]))
    min_lot_v = float(spec["min_lot"])
    max_lot_v = float(spec["max_lot"])
    is_comp = bool(family == "DJX_COMP" or "components" in cand)
    fam_name = str(cand.get("family_name", DJX_FAMILY_NAMES.get(family, family)))

    if is_comp:
        specs = [{"family": c["family"], "tf": int(c["tf"]), "params": dict(c["params"])} for c in cand["components"]]
        enable_trail = bool(cand.get("enable_trail", True))
        meta_block = f"COMPONENTS: List[Dict[str, Any]] = {specs!r}\nENABLE_TRAIL: bool = {enable_trail!r}"
        body_call = (
            "        return run_composite_djx_multipair(\n"
            "            ticks=ticks,\n"
            "            peer_m15_panel=peer_m15_panel,\n"
            "            target_symbol=sym,\n"
            "            components=COMPONENTS,\n"
            "            max_spread=self.max_spread,\n"
            "            pip_size=ps,\n"
            "            enable_trail=ENABLE_TRAIL,\n"
            "        )"
        )
        run_import = "run_composite_djx_multipair"
    else:
        params = dict(cand["params"])
        meta_block = f"PARAMS: Dict[str, Any] = {params!r}"
        body_call = (
            "        return run_standalone_djx_multipair(\n"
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
        run_import = "run_standalone_djx_multipair"

    return f'''#!/usr/bin/env python3
"""Standalone Causal Cross-Index Strategy: {cid} ({symbol} {family} M{tf_min})"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

from ta_edge_sop.four_frontiers.dukascopy_macro_miner import get_macro_asset_spec, register_macro_miner_specs
from ta_edge_sop.four_frontiers.dji30_cross_index_miner import (
    INDEX_5_SYMBOLS,
    {run_import},
)
from tick_engine.core.config import PIP_SIZES, PIP_VALUES_USD

register_macro_miner_specs()

STRATEGY_TYPE = "DJI30_CROSS_INDEX"
FAMILY = {family!r}
FAMILY_NAME = {fam_name!r}
ACTIVE_PEERS = list(INDEX_5_SYMBOLS)
{meta_block}


class Dji30CrossIndexStrategy:
    name = "{cid}"
    tf_min = {tf_min}
    max_spread = {max_sp}
    is_multipair = True
    sizing_mode = "atr_norm"
    target_risk_usd = {t_risk}
    min_lot = {min_lot_v}
    max_lot = {max_lot_v}

    def __init__(
        self,
        symbol: str = "{symbol}",
        asset: Optional[str] = None,
        pip_size: Optional[float] = None,
        **kwargs: Any,
    ) -> None:
        self.symbol = (asset or symbol or "{symbol}").upper()
        spec = get_macro_asset_spec(self.symbol)
        self.pip_size = float(pip_size if pip_size is not None else spec.get("pip_size", PIP_SIZES.get(self.symbol, 1.0)))

    def compute_lots(self, sl_pips: float) -> float:
        spec = get_macro_asset_spec(self.symbol)
        pv = float(spec.get("pip_val_usd", PIP_VALUES_USD.get(self.symbol, 1.0)))
        return float(np.round(np.clip(self.target_risk_usd / (max(float(sl_pips), 5.0) * pv), self.min_lot, self.max_lot), 2))

    def generate_signals_multipair(
        self,
        ticks: np.ndarray,
        peer_m15_panel: pd.DataFrame,
        target_symbol: Optional[str] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        sym = (target_symbol or self.symbol).upper()
        ps = float(get_macro_asset_spec(sym).get("pip_size", self.pip_size))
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


Strategy = Dji30CrossIndexStrategy
'''


def synthesize_5asset_test_streams(
    n_ticks: int = 2400,
    step_ms: int = 900_000,
    seed: int = 2026,
    start_ts_iso: str = "2024-01-02T00:00:00Z",
) -> Tuple[Dict[str, np.ndarray], pd.DataFrame]:
    """Synthesizes `DJI30, SPXUSD, XAUUSD, UKXGBP, FRXEUR` streams (`n <= 2400`) for Gate-0 checks."""
    rng = np.random.default_rng(seed)
    ts0 = int(pd.Timestamp(start_ts_iso).timestamp() * 1000)
    ts = ts0 + np.arange(n_ticks, dtype=np.int64) * int(step_ms)
    t = np.linspace(0.0, 22.0 * np.pi, n_ticks)

    global_eq = np.cumsum(rng.normal(0.00005, 0.0009, n_ticks)) + 0.025 * np.sin(t)
    gold_wave = np.cumsum(rng.normal(0.00002, 0.0008, n_ticks)) - 0.018 * np.sin(1.2 * t + 0.4)

    bases = {"DJI30": 38000.0, "SPXUSD": 5000.0, "XAUUSD": 2150.0, "UKXGBP": 7700.0, "FRXEUR": 7900.0}
    sp_vals = {"DJI30": 3.0, "SPXUSD": 0.6, "XAUUSD": 0.4, "UKXGBP": 2.0, "FRXEUR": 1.8}
    ticks_map: Dict[str, np.ndarray] = {}
    m15_cols: Dict[str, pd.Series] = {}

    for i_s, sym in enumerate(INDEX_5_SYMBOLS):
        ps = float(get_macro_asset_spec(sym)["pip_size"])
        if sym == "XAUUSD":
            drv = gold_wave + 0.012 * np.cos(2.7 * t)
        elif sym == "SPXUSD":
            drv = global_eq + 0.014 * np.sin(1.9 * t)
        elif sym == "DJI30":
            lag = np.roll(global_eq, 3)
            lag[:3] = global_eq[:3]
            drv = lag + 0.016 * np.sin(2.5 * t + 1.1)
        else:
            drv = 0.85 * global_eq + 0.014 * np.sin(1.5 * t + 0.8 * i_s)
        idio = np.cumsum(rng.normal(0.0, 0.00045, n_ticks))
        mid = bases[sym] * np.exp(drv + idio)
        sp = float(sp_vals[sym])
        tk = np.empty(n_ticks, dtype=TICK_DTYPE)
        tk["timestamp"] = ts
        tk["bid"] = mid - 0.5 * sp
        tk["ask"] = mid + 0.5 * sp
        ticks_map[sym] = tk
        bars = build_causal_time_bars(tk, timeframe_min=15, pip_size=ps)
        m15_cols[sym] = bars["close"]

    panel = pd.DataFrame(m15_cols).sort_index().ffill()
    panel.index = pd.to_datetime(panel.index).as_unit("ms")
    return ticks_map, panel


def smoke_test_dji30_cross_strategy(
    code_str: str,
    symbol: str = TARGET_SYMBOL,
    ticks_map: Optional[Dict[str, np.ndarray]] = None,
    peer_m15_panel: Optional[pd.DataFrame] = None,
    max_signals: int = 4,
    require_nonzero: bool = False,
) -> Dict[str, Any]:
    sym = str(symbol).upper()
    ns: Dict[str, Any] = {"__name__": "djx_gate0_mod", "__file__": str(ROOT_DIR / "v5.2" / "djx_gate0.py")}
    exec(compile(code_str, "<djx_gate0>", "exec"), ns)
    strat_cls = ns.get("Strategy")
    if strat_cls is None:
        raise ValueError("Rendered strategy missing `Strategy` alias")
    ps = float(get_macro_asset_spec(sym)["pip_size"])
    inst = strat_cls(symbol=sym, asset=sym, pip_size=ps)

    if ticks_map is None or peer_m15_panel is None:
        ticks_map, peer_m15_panel = synthesize_5asset_test_streams(n_ticks=2400, step_ms=900_000, seed=2026)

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
            details.append(f"idx={idx} full=({sigs[idx]},{sl_a[idx]:.2f},{tp_a[idx]:.2f}) trunc=({r2[0][idx]},{r2[1][idx]:.2f},{r2[2][idx]:.2f})")

    return {
        "ok": bool(violations == 0 and (tested >= 1 if require_nonzero else True)),
        "emitted_signals": int(len(nz)),
        "tested_signals": tested,
        "violations": violations,
        "details": details,
    }


# ==============================================================================
# 6. End-to-End Discovery, Composite Search & Raw-Tick Holdout Pipeline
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
        best = tol_ms + 1
        if pos < len(large):
            best = min(best, abs(int(large[pos]) - int(small[i])))
        if pos > 0:
            best = min(best, abs(int(large[pos - 1]) - int(small[i])))
        if best <= tol_ms:
            matched += 1
    return round(100.0 * float(matched) / float(len(small)), 1)


def _load_existing_seeds_safe(input_root: Path) -> Dict[str, List[Dict[str, Any]]]:
    """Safely loads existing fleet discovery timestamps without failing when M15 datasets are absent."""
    candidates: List[Path] = [ROOT_DIR / "results" / "ta_edge_sop" / "existing_verified_discovery_ts.json"]
    env_p = os.environ.get("TA_FLEET_SEEDS_JSON", "").strip()
    if env_p:
        candidates.insert(0, Path(env_p))
    try:
        in_p = Path(input_root)
        if in_p.exists():
            candidates.extend(sorted(in_p.rglob("existing_verified_discovery_ts.json")))
    except Exception:
        pass
    for p in candidates:
        try:
            if p.exists() and p.is_file():
                data = json.loads(p.read_text(encoding="utf-8"))
                by_sym = data.get("by_symbol", data) if isinstance(data, dict) else {}
                if isinstance(by_sym, dict):
                    return {str(k).upper(): list(v) for k, v in by_sym.items() if isinstance(v, list)}
        except Exception:
            continue
    return {}


def _evaluate_djx_holdout(
    symbol: str,
    split_info: Dict[str, Any],
    peer_indices: Dict[str, List[Tuple[int, int, Path]]],
    finalists: List[Dict[str, Any]],
    target_risk_usd: float = 75.0,
) -> None:
    """Evaluates finalists strictly sequentially (workers=1) on blind raw Holdout ticks."""
    if not finalists:
        return
    spec = get_macro_asset_spec(symbol)
    sym = str(spec["symbol"]).upper()
    ps = float(spec["pip_size"])
    pip_val = float(spec["pip_val_usd"])
    t_risk = float(target_risk_usd)
    min_lot = float(spec["min_lot"])
    max_lot = float(spec["max_lot"])
    comm_p = round(float(spec["comm_usd"]) / max(pip_val, 1e-9), 4)
    base_slip = float(spec["base_slip"])
    stress_slip = float(spec["stress_slip"])

    compiled: List[Tuple[Dict[str, Any], Any]] = []
    for f in finalists:
        cid = str(f["candidate_id"])
        ns: Dict[str, Any] = {"__name__": f"djx_ho_{cid}", "__file__": str(ROOT_DIR / "v5.2" / f"{cid}.py")}
        exec(compile(f["code_str"], f"<{cid}>", "exec"), ns)
        compiled.append((f, ns["Strategy"](symbol=sym, asset=sym, pip_size=ps)))

    for era_key, era_info in (("holdout_era_a", split_info["eras"][0]), ("holdout_era_b", split_info["eras"][1])):
        weeks = sorted(int(w) for w in era_info["holdout_weeks"])
        chunks = [weeks[i : i + 10] for i in range(0, len(weeks), 10)]
        agg: Dict[str, Dict[str, List[Any]]] = {
            f["candidate_id"]: {"p_base": [], "sl_base": [], "ts_base": [], "ex_base": [], "p_st": [], "sl_st": [], "ex_st": []}
            for f in finalists
        }

        for ch in chunks:
            ticks, w_cnt = _load_era_holdout_chunk_with_warmup(Path(era_info["era_dir"]), ch)
            if len(ticks) <= 500 or len(ticks) <= w_cnt:
                continue
            min_entry_ts = int(ticks["timestamp"][w_cnt]) if 0 < w_cnt < len(ticks) else 0
            span_start = int(ticks["timestamp"][0]) - 35 * DAY_MS
            span_end = int(ticks["timestamp"][-1])
            peer_panel = build_peer_panel_for_span(peer_indices, span_start, span_end)
            if peer_panel.empty:
                del ticks
                gc.collect()
                continue

            for f, inst in compiled:
                cid = str(f["candidate_id"])
                sigs, sl_a, tp_a = inst.generate_signals_multipair(ticks, peer_panel, sym)
                if np.any(sigs != 0):
                    tr = run_matching_loop(
                        ticks=ticks, signals=sigs, pip_size=ps, sl_pips=sl_a, tp_pips=tp_a,
                        use_slippage=True, close_at_end=True, commission_pips=comm_p,
                        entry_slippage_pips=base_slip, min_entry_timestamp=min_entry_ts,
                        enforce_subsequent_tick=True,
                    )
                    if len(tr) > 0:
                        agg[cid]["p_base"].extend(tr["pips"].astype(np.float64).tolist())
                        agg[cid]["ts_base"].extend(tr["entry_time"].astype(np.int64).tolist())
                        agg[cid]["ex_base"].extend(tr["exit_time"].astype(np.int64).tolist())
                        sig_m = (sigs == 1) | (sigs == -1)
                        sl_map = dict(zip(ticks["timestamp"][sig_m].tolist(), sl_a[sig_m].tolist()))
                        agg[cid]["sl_base"].extend([float(sl_map.get(int(st), 30.0)) for st in tr["signal_time"]])

            ticks_st = _widen_spread(ticks, 1.30)
            del ticks
            gc.collect()

            for f, inst in compiled:
                cid = str(f["candidate_id"])
                orig_ms = float(getattr(inst, "max_spread", spec["max_spread"]))
                inst.max_spread = orig_ms * 1.35
                try:
                    sigs_st, sl_st, tp_st = inst.generate_signals_multipair(ticks_st, peer_panel, sym)
                finally:
                    inst.max_spread = orig_ms
                if np.any(sigs_st != 0):
                    tr_st = run_matching_loop(
                        ticks=ticks_st, signals=sigs_st, pip_size=ps, sl_pips=sl_st, tp_pips=tp_st,
                        use_slippage=True, close_at_end=True, commission_pips=comm_p,
                        entry_slippage_pips=stress_slip, min_entry_timestamp=min_entry_ts,
                        enforce_subsequent_tick=True,
                    )
                    if len(tr_st) > 0:
                        agg[cid]["p_st"].extend(tr_st["pips"].astype(np.float64).tolist())
                        agg[cid]["ex_st"].extend(tr_st["exit_time"].astype(np.int64).tolist())
                        sig_ms = (sigs_st == 1) | (sigs_st == -1)
                        sl_maps = dict(zip(ticks_st["timestamp"][sig_ms].tolist(), sl_st[sig_ms].tolist()))
                        agg[cid]["sl_st"].extend([float(sl_maps.get(int(st), 30.0)) for st in tr_st["signal_time"]])

            del ticks_st, peer_panel
            gc.collect()

        era_yrs = max(float(len(weeks)) / 52.0, 0.25)
        for f in finalists:
            cid = str(f["candidate_id"])
            p_arr = np.asarray(agg[cid]["p_base"], dtype=np.float64)
            sl_arr = np.asarray(agg[cid]["sl_base"], dtype=np.float64)
            st_arr = np.asarray(agg[cid]["p_st"], dtype=np.float64)
            sl_s_arr = np.asarray(agg[cid]["sl_st"], dtype=np.float64)
            f[era_key] = compute_account_metrics(p_arr, sym, era_yrs, entry_sl_pips=sl_arr, target_risk_usd=t_risk, min_lot=min_lot, max_lot=max_lot)
            f[f"{era_key}_stress"] = compute_account_metrics(st_arr, sym, era_yrs, entry_sl_pips=sl_s_arr, target_risk_usd=t_risk, min_lot=min_lot, max_lot=max_lot)
            lots_b = np.round(np.clip(t_risk / (np.maximum(sl_arr, 5.0) * pip_val), min_lot, max_lot), 2) if len(p_arr) > 0 else np.empty(0)
            lots_s = np.round(np.clip(t_risk / (np.maximum(sl_s_arr, 5.0) * pip_val), min_lot, max_lot), 2) if len(st_arr) > 0 else np.empty(0)
            ret_pct = (p_arr * lots_b * pip_val) / 100.0 if len(p_arr) > 0 else np.empty(0)
            st_ret_pct = (st_arr * lots_s * pip_val) / 100.0 if len(st_arr) > 0 else np.empty(0)
            f[f"{era_key}_ts"] = sorted(int(x) for x in agg[cid]["ts_base"])
            f[f"{era_key}_tr"] = [[int(ts_x), round(float(r), 4)] for ts_x, r in sorted(zip(agg[cid]["ex_base"], ret_pct.tolist()))]
            f[f"{era_key}_stress_tr"] = [[int(ts_x), round(float(r), 4)] for ts_x, r in sorted(zip(agg[cid]["ex_st"], st_ret_pct.tolist()))]

    for f in finalists:
        tier, viab = grade_dual_era_viability(
            f["holdout_era_a"], f["holdout_era_b"], f["holdout_era_a_stress"], f["holdout_era_b_stress"], stage="HOLDOUT"
        )
        f["holdout_tier"] = tier
        f["holdout_viability"] = viab


def run_dji30_cross_index_miner(
    families: Sequence[str] = DJX_FAMILIES,
    input_root: Path = Path("/kaggle/input"),
    out_dir: Path = Path("/kaggle/working"),
    work_dir: Optional[Path] = None,
    timeframes: Sequence[int] = DEFAULT_TIMEFRAMES,
    target_risk_usd: float = 75.0,
    max_standalone: int = 12,
    max_composites: int = 8,
    report_key: str = "djx",
    skip_holdout: bool = False,
) -> Dict[str, Any]:
    t0 = time.time()
    register_macro_miner_specs()
    spec = get_macro_asset_spec(TARGET_SYMBOL)
    ps = float(spec["pip_size"])
    pip_val = float(spec["pip_val_usd"])
    max_sp = float(spec["max_spread"])
    min_lot = float(spec["min_lot"])
    max_lot = float(spec["max_lot"])
    comm_p = round(float(spec["comm_usd"]) / max(pip_val, 1e-9), 4)
    base_slip = float(spec["base_slip"])
    stress_slip = float(spec["stress_slip"])

    cache_dir = Path(work_dir) if work_dir is not None else (Path(out_dir) / "_cache")
    cache_dir.mkdir(parents=True, exist_ok=True)
    in_root = Path(input_root)

    dji_split = load_dual_era_split(TARGET_SYMBOL, in_root)
    dji_disc_pq = build_discovery_m15_cache(
        dji_split, pip_size=ps, mode="macro28", cache_pq=cache_dir / "DJI30_disc_m15.parquet", workers=2
    )
    disc_df = pd.read_parquet(dji_disc_pq)

    print("[DJX] Indexing 4 macro peer parquet timestamp bounds...", flush=True)
    peer_indices = {peer: index_peer_week_parquets(peer, in_root) for peer in PEER_MACRO_SYMBOLS}
    for peer, idx_rows in peer_indices.items():
        print(f"  peer {peer}: {len(idx_rows)} week files indexed", flush=True)

    # Strictly bound peer Discovery loading within each DJI30 Discovery segment [seg_min_ms, seg_max_ms]
    seg_peer_panels: Dict[int, pd.DataFrame] = {}
    for seg_id in (0, 1, 2, 3):
        sub = disc_df[disc_df["seg_id"] == seg_id]
        if sub.empty:
            raise RuntimeError(f"Empty Discovery segment {seg_id} in {dji_disc_pq}")
        s_min = int(sub["close_time_ms"].min())
        s_max = int(sub["close_time_ms"].max())
        seg_peer_panels[seg_id] = build_peer_panel_for_span(peer_indices, s_min, s_max)
        print(f"  seg {seg_id}: rows={len(sub)} peer_panel_rows={len(seg_peer_panels[seg_id])}", flush=True)

    tfs = sorted(set(int(tf) for tf in timeframes) | {15})
    tf_segments: Dict[int, List[Dict[str, Any]]] = {}
    tf_inds: Dict[int, List[Dict[str, Any]]] = {}
    for tf_min in tfs:
        segs: List[Dict[str, Any]] = []
        inds: List[Dict[str, Any]] = []
        for seg_id in (0, 1, 2, 3):
            sub = disc_df[disc_df["seg_id"] == seg_id]
            ctx = _build_segment_context(sub, TARGET_SYMBOL, tf_min=tf_min, seg_id=seg_id, base_tf=15)
            ctx["era_id"] = 0 if seg_id < 2 else 1
            ctx["years"] = max(float(len(dji_split["seg_files"][seg_id])) / 52.0, 0.05)
            bars_seg = pd.DataFrame({"close": ctx["c"]}, index=pd.to_datetime(ctx["cm"], unit="ms"))
            aligned_p, n_pre = align_macro_peers_to_bars(bars_seg, seg_peer_panels[seg_id], tf_min=tf_min, target_symbol=TARGET_SYMBOL)
            feats = compute_djx_feature_bundle(aligned_p, TARGET_SYMBOL, n_pre=n_pre)
            ind = precompute_djx_indicators(ctx, feats)
            segs.append(ctx)
            inds.append(ind)
        tf_segments[tf_min] = segs
        tf_inds[tf_min] = inds

    tested_configs = 0
    disc_survivors: List[Dict[str, Any]] = []
    near_misses: List[Dict[str, Any]] = []
    diag_pool: List[Dict[str, Any]] = []

    fam_list = [str(f).strip().upper() for f in families if str(f).strip()]
    search_tfs = [int(tf) for tf in timeframes]
    for fam in fam_list:
        grid = build_djx_family_grid(fam)
        for tf_min in search_tfs:
            segs = tf_segments[tf_min]
            inds = tf_inds[tf_min]
            for gi, base_p in enumerate(grid):
                params = dict(base_p)
                params["sizing_mode"] = "atr_norm"
                params["target_risk_usd"] = target_risk_usd
                tested_configs += 1
                seg_sigs = []
                tot_cnt = 0
                for ind in inds:
                    s, sl_a, tp_a, cnt = compute_djx_signals(fam, ind, params, max_sp)
                    seg_sigs.append((s, sl_a, tp_a))
                    tot_cnt += cnt
                if tot_cnt < 35:
                    continue
                ev = evaluate_ta_candidate(
                    segs, seg_sigs, max_spread=max_sp, rollover_flat=int(params.get("roll_flat", -1)),
                    target_risk_usd=target_risk_usd, min_lot=min_lot, max_lot=max_lot,
                )
                rec = {
                    "candidate_id": f"{TARGET_SYMBOL}_{fam}_M{tf_min}_{gi:04d}",
                    "symbol": TARGET_SYMBOL,
                    "family": fam,
                    "family_name": DJX_FAMILY_NAMES.get(fam, fam),
                    "tf": int(tf_min),
                    "params": params,
                    "max_spread": max_sp,
                    "sizing_mode": "atr_norm",
                    "target_risk_usd": target_risk_usd,
                    "min_lot": min_lot,
                    "max_lot": max_lot,
                    "disc_tier": ev["tier"],
                    "disc_score": ev["score"],
                    "diag_score": ev["diag_score"],
                    "disc_viability": ev["viability"],
                    "disc_era_a": ev["seg_a"],
                    "disc_era_b": ev["seg_b"],
                    "disc_combined": ev["combined"],
                }
                diag_pool.append(rec)
                if ev["tier"] != "REJECTED":
                    rs = dict(rec)
                    rs["disc_ts"] = ev["trade_ts"]
                    disc_survivors.append(rs)
                elif ev["seg_a"]["net"] > 0.0 and ev["seg_b"]["net"] > 0.0:
                    nm = dict(rec)
                    nm["disc_ts"] = ev["trade_ts"]
                    near_misses.append(nm)

    # 2X / 3X Composites over orthogonal components
    comp_pool = sorted(
        disc_survivors if len(disc_survivors) >= 4 else (disc_survivors + near_misses),
        key=lambda x: (1 if x["disc_tier"] != "REJECTED" else 0, float(x.get("disc_score", 0.0)), float(x.get("diag_score", 0.0))),
        reverse=True,
    )
    ortho: List[Dict[str, Any]] = []
    for c in comp_pool:
        if any(_sym_overlap_pct(c.get("disc_ts", []), s.get("disc_ts", [])) >= 20.0 for s in ortho):
            continue
        ortho.append(c)
        if len(ortho) >= 14:
            break

    m15_segs = tf_segments[15]
    pre_by_seg: List[List[Dict[str, Any]]] = [[] for _ in range(4)]
    for seg_i in range(4):
        tf_map = {tf_k: (tf_segments[tf_k][seg_i], tf_inds[tf_k][seg_i]) for tf_k in tfs}
        for sp_c in ortho:
            pre_by_seg[seg_i].append(build_djx_m15_component_arrays(m15_segs[seg_i], sp_c, max_sp, tf_map))

    comp_survivors: List[Dict[str, Any]] = []
    comp_diag: List[Dict[str, Any]] = []
    n_o = len(ortho)
    if n_o >= 2:
        combos: List[Tuple[int, ...]] = []
        for i in range(n_o):
            for j in range(i + 1, n_o):
                combos.append((i, j))
        for i in range(min(n_o, 10)):
            for j in range(i + 1, min(n_o, 10)):
                for k in range(j + 1, min(n_o, 12)):
                    combos.append((i, j, k))

        yrs_s = [float(s["years"]) for s in m15_segs]
        yrs_a = max(yrs_s[0] + yrs_s[1], 0.1)
        yrs_b = max(yrs_s[2] + yrs_s[3], 0.1)
        yrs_comb = max(yrs_a + yrs_b, 0.1)

        for trail_flag in (True, False):
            tag = "TR" if trail_flag else "NT"
            found_c: List[Dict[str, Any]] = []
            for idxs in combos:
                specs = [ortho[x] for x in idxs]
                p_all, sl_all, ts_all, seg_id_l = [], [], [], []
                p_st, sl_st_l, seg_id_st = [], [], []
                for seg_i in range(4):
                    ctx = m15_segs[seg_i]
                    pre_list = [pre_by_seg[seg_i][x] for x in idxs]
                    sigs, sl_a, tp_a = compute_djx_composite_m15_signals(ctx, specs, max_sp, {}, precomp_list=pre_list, enable_trail=trail_flag)
                    p, _, _, b, sl_t = _sim_segment_bars_with_sl(
                        sigs, sl_a, tp_a, ctx["bo"], ctx["bh"], ctx["bl"], ctx["bc"],
                        ctx["ao"], ctx["ah"], ctx["al"], ctx["ac"], ctx["sp"], ctx["c_hr"],
                        ctx["week_end"], ctx["wks"], ps, comm_p, base_slip, max_sp, 1.0, -1,
                    )
                    p_all.append(p)
                    sl_all.append(sl_t)
                    seg_id_l.append(np.full(len(p), seg_i, dtype=np.int8))
                    if len(b) > 0:
                        ts_all.append(ctx["cm"][b])
                    pst, _, _, _, slt_st = _sim_segment_bars_with_sl(
                        sigs, sl_a, tp_a, ctx["bo"], ctx["bh"], ctx["bl"], ctx["bc"],
                        ctx["ao"], ctx["ah"], ctx["al"], ctx["ac"], ctx["sp"], ctx["c_hr"],
                        ctx["week_end"], ctx["wks"], ps, comm_p, stress_slip, max_sp * 1.30, 1.30, -1,
                    )
                    p_st.append(pst)
                    sl_st_l.append(slt_st)
                    seg_id_st.append(np.full(len(pst), seg_i, dtype=np.int8))

                p_arr = np.concatenate(p_all) if p_all else np.empty(0)
                sl_arr = np.concatenate(sl_all) if sl_all else np.empty(0)
                seg_arr = np.concatenate(seg_id_l) if seg_id_l else np.empty(0, dtype=np.int8)
                pst_arr = np.concatenate(p_st) if p_st else np.empty(0)
                slst_arr = np.concatenate(sl_st_l) if sl_st_l else np.empty(0)
                seg_st = np.concatenate(seg_id_st) if seg_id_st else np.empty(0, dtype=np.int8)
                tr_ts = np.concatenate(ts_all) if ts_all else np.empty(0, dtype=np.int64)
                if len(p_arr) < 40:
                    continue

                lots = np.round(np.clip(target_risk_usd / (np.maximum(sl_arr, 5.0) * pip_val), min_lot, max_lot), 2)
                rp = (p_arr * lots * pip_val) / 100.0
                dd15 = max(_max_dd_pct(rp[seg_arr == 0]), _max_dd_pct(rp[seg_arr == 1]))
                dd21 = max(_max_dd_pct(rp[seg_arr == 2]), _max_dd_pct(rp[seg_arr == 3]))
                m_a = compute_account_metrics(
                    p_arr[seg_arr < 2], TARGET_SYMBOL, years=yrs_a,
                    entry_sl_pips=sl_arr[seg_arr < 2], target_risk_usd=target_risk_usd,
                    min_lot=min_lot, max_lot=max_lot, override_max_dd_pct=dd15,
                )
                m_b = compute_account_metrics(
                    p_arr[seg_arr >= 2], TARGET_SYMBOL, years=yrs_b,
                    entry_sl_pips=sl_arr[seg_arr >= 2], target_risk_usd=target_risk_usd,
                    min_lot=min_lot, max_lot=max_lot, override_max_dd_pct=dd21,
                )
                m_comb = compute_account_metrics(
                    p_arr, TARGET_SYMBOL, years=yrs_comb,
                    entry_sl_pips=sl_arr, target_risk_usd=target_risk_usd,
                    min_lot=min_lot, max_lot=max_lot, override_max_dd_pct=max(dd15, dd21),
                )
                st_a = compute_account_metrics(
                    pst_arr[seg_st < 2], TARGET_SYMBOL, years=yrs_a,
                    entry_sl_pips=slst_arr[seg_st < 2], target_risk_usd=target_risk_usd,
                    min_lot=min_lot, max_lot=max_lot,
                )
                st_b = compute_account_metrics(
                    pst_arr[seg_st >= 2], TARGET_SYMBOL, years=yrs_b,
                    entry_sl_pips=slst_arr[seg_st >= 2], target_risk_usd=target_risk_usd,
                    min_lot=min_lot, max_lot=max_lot,
                )
                c_tier, c_viab = grade_dual_era_viability(m_a, m_b, st_a, st_b, stage="DISCOVERY")
                c_score = round(float(c_viab["comb_ann_return_pct"]) * max(float(c_viab["worst_calmar"]), 0.1), 3) if c_tier != "REJECTED" else 0.0
                c_diag = round(float(c_viab["comb_ann_return_pct"]) * max(float(c_viab["worst_calmar"]), 0.05), 3)
                cid_c = f"{TARGET_SYMBOL}_DJXC_{tag}_{len(idxs)}X_" + "_".join(f"{c['family']}M{c['tf']}" for c in specs) + "_" + "".join(f"{x:02d}" for x in idxs)
                c_rec = {
                    "candidate_id": cid_c,
                    "symbol": TARGET_SYMBOL,
                    "family": "DJX_COMP",
                    "family_name": f"DJX_COMPOSITE_{len(idxs)}X_{tag}",
                    "tf": 15,
                    "enable_trail": trail_flag,
                    "components": [{"family": c["family"], "tf": c["tf"], "params": c["params"]} for c in specs],
                    "max_spread": max_sp,
                    "target_risk_usd": target_risk_usd,
                    "min_lot": min_lot,
                    "max_lot": max_lot,
                    "disc_tier": c_tier,
                    "disc_score": c_score,
                    "diag_score": c_diag,
                    "disc_viability": c_viab,
                    "disc_era_a": m_a,
                    "disc_era_b": m_b,
                    "disc_combined": m_comb,
                }
                comp_diag.append(c_rec)
                if c_tier == "REJECTED":
                    continue
                found_c.append({
                    **c_rec,
                    "disc_ts": sorted(int(z) for z in tr_ts.tolist()),
                })
            found_c.sort(key=lambda x: x["disc_score"], reverse=True)
            comp_survivors.extend(found_c[:max_composites])

    comp_diag.sort(
        key=lambda x: (1 if x["disc_tier"] != "REJECTED" else 0, float(x.get("disc_score", 0.0)), float(x.get("diag_score", 0.0))),
        reverse=True,
    )
    print(
        f"[DJX {report_key} DISC] tested={tested_configs} disc_surv={len(disc_survivors)} "
        f"near_miss={len(near_misses)} comp_surv={len(comp_survivors)}",
        flush=True,
    )

    # Finalist Selection & Gate-0 Truncation Audit
    existing_seeds = _load_existing_seeds_safe(in_root)
    smoke_ticks_map, smoke_panel = synthesize_5asset_test_streams(n_ticks=2400, step_ms=900_000, seed=2026)
    finalists: List[Dict[str, Any]] = []
    per_fam: Dict[str, int] = {}
    selected_ts: List[List[int]] = []

    def _try_add(c: Dict[str, Any], fam_cap: int) -> bool:
        fk = str(c["family"])
        if fam_cap > 0 and per_fam.get(fk, 0) >= fam_cap:
            return False
        ts_c = c.get("disc_ts", [])
        if any(_sym_overlap_pct(ts_c, pts) >= 40.0 for pts in selected_ts):
            return False
        ov_ex, _ = max_same_symbol_seed_overlap_pct(TARGET_SYMBOL, ts_c, existing_seeds, tol_ms=15 * 60_000)
        if ov_ex >= 35.0:
            return False
        code_str = render_djx_strategy(c)
        smoke = smoke_test_dji30_cross_strategy(
            code_str, TARGET_SYMBOL, ticks_map=smoke_ticks_map, peer_m15_panel=smoke_panel
        )
        if not smoke["ok"] or smoke["violations"] != 0:
            print(f"  [GATE-0 FAIL] {c['candidate_id']} smoke={smoke}", flush=True)
            return False
        c["code_str"] = code_str
        c["smoke"] = smoke
        finalists.append(c)
        selected_ts.append(ts_c)
        per_fam[fk] = per_fam.get(fk, 0) + 1
        return True

    for c in sorted(disc_survivors, key=lambda x: float(x.get("disc_score", 0.0)), reverse=True):
        if len(finalists) >= max_standalone:
            break
        _try_add(c, fam_cap=2)
    comp_added = 0
    for c in sorted(comp_survivors, key=lambda x: float(x.get("disc_score", 0.0)), reverse=True):
        if comp_added >= max_composites:
            break
        if _try_add(c, fam_cap=0):
            comp_added += 1

    print(f"[DJX {report_key} FINALISTS] selected={len(finalists)}", flush=True)

    tf_segments.clear()
    tf_inds.clear()
    seg_peer_panels.clear()
    gc.collect()

    if not skip_holdout and finalists:
        _evaluate_djx_holdout(TARGET_SYMBOL, dji_split, peer_indices, finalists, target_risk_usd=target_risk_usd)

    certified = [f for f in finalists if f.get("holdout_tier") in CERTIFIED_TIERS]
    out_path_dir = Path(out_dir)
    out_path_dir.mkdir(parents=True, exist_ok=True)
    for f in finalists:
        f.pop("disc_ts", None)
        if f.get("holdout_tier") in CERTIFIED_TIERS and "code_str" in f:
            (out_path_dir / f"{f['candidate_id']}.py").write_text(f["code_str"], encoding="utf-8")
        elif not skip_holdout:
            f.pop("code_str", None)
            for tk in ("holdout_era_a_tr", "holdout_era_b_tr", "holdout_era_a_stress_tr", "holdout_era_b_stress_tr"):
                f.pop(tk, None)

    diag_pool.sort(key=lambda x: (1 if x["disc_tier"] != "REJECTED" else 0, float(x["diag_score"])), reverse=True)
    report = {
        "symbol": TARGET_SYMBOL,
        "mode": report_key,
        "families": fam_list,
        "timeframes": search_tfs,
        "tested_configs": int(tested_configs),
        "disc_survivors_count": len(disc_survivors),
        "comp_survivors_count": len(comp_survivors),
        "holdout_finalists_count": len(finalists),
        "certified_count": len(certified),
        "elapsed_s": round(time.time() - t0, 1),
        "top_disc_diagnostic": diag_pool[:10],
        "top_comp_diagnostic": comp_diag[:5],
        "finalists": finalists,
    }
    rp = out_path_dir / f"DJI30_{report_key}_report.json"
    rp.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"[DONE DJX {report_key}] tested={tested_configs} disc={len(disc_survivors)} "
        f"comp={len(comp_survivors)} cert={len(certified)}/{len(finalists)} elapsed={report['elapsed_s']}s",
        flush=True,
    )
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="DJI30 Cross-Index & Macro Peer Causal Edge Miner")
    ap.add_argument("--families", default=",".join(DJX_FAMILIES))
    ap.add_argument("--timeframes", default="60,120,180,240")
    ap.add_argument("--input-root", default="/kaggle/input")
    ap.add_argument("--out-dir", default="/kaggle/working")
    ap.add_argument("--work-dir", default="/tmp/djx_cache")
    ap.add_argument("--target-risk-usd", type=float, default=75.0)
    ap.add_argument("--max-standalone", type=int, default=12)
    ap.add_argument("--max-composites", type=int, default=8)
    ap.add_argument("--report-key", default="djx")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--skip-holdout", action="store_true")
    args = ap.parse_args()

    _ = int(args.workers)  # Retained for CLI compatibility; Holdout runs workers=1 for OOM safety
    fams = [f.strip().upper() for f in args.families.split(",") if f.strip()]
    tfs = [int(t.strip()) for t in args.timeframes.split(",") if t.strip()]
    run_dji30_cross_index_miner(
        families=fams,
        input_root=Path(args.input_root),
        out_dir=Path(args.out_dir),
        work_dir=Path(args.work_dir),
        timeframes=tfs,
        target_risk_usd=float(args.target_risk_usd),
        max_standalone=int(args.max_standalone),
        max_composites=int(args.max_composites),
        report_key=str(args.report_key),
        skip_holdout=bool(args.skip_holdout),
    )


if __name__ == "__main__":
    main()
