#!/usr/bin/env python3
"""
13-Live-Pair Cross-FX Relative-Value Miner (`ta_edge_sop/four_frontiers/new6_cross_rv_miner.py`)
================================================================================================
Strictly-causal multi-currency relative-value miner for the 5 newly added FX symbols
(`AUDNZD`, `EURGBP`, `EURCHF`, `GBPNZD`, `NZDCHF`) using ONLY the 13 live FX pairs
(`EURUSD, GBPUSD, AUDUSD, USDCHF, USDCAD, EURJPY, GBPJPY, AUDJPY, AUDNZD, EURGBP, EURCHF, GBPNZD, NZDCHF`).

Zero references to deleted shards/symbols. Includes:
  - Corrupt-parquet skip guard around `load_ticks` (for `AUDNZD` week 79)
  - Universal `/kaggle/input` `*_disc_m15.parquet` + `era_2015_2019`/`era_2021_2026` discovery
  - 8 strictly-causal families `XRV_01..XRV_08` across `M60, M120, M180, M240`
  - `2X`/`3X` trailing & non-trailing M15 composites (`target_risk_usd=80.0`)
  - Standalone `.py` renderer (`generate_signals_multipair`) + Gate-0 truncation audit (`0` violations)
  - Blind dual-era raw-tick Holdout certifier via `run_matching_loop(..., enforce_subsequent_tick=True)`
    and `grade_dual_era_viability(..., stage='HOLDOUT')` (`>= 5.00%` combined ann floor).
"""
from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
from concurrent.futures import ProcessPoolExecutor
import gc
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

from ta_edge_sop.four_frontiers.plan1_multipair_rv import (  # noqa: E402
    _build_tick_ctx_for_tf,
    _causal_log_ret_z,
    _causal_rolling_bloc_ols,
    _detect_accelerator,
    _find_week_file,
    _map_bars_to_ticks,
    _normalize_dt_index,
    _resample_peer_series_to_tf,
    _rolling_mean_std_causal,
    _sym_overlap_pct,
    _widen_spread,
)
from ta_edge_sop.intraday_families_10yr import (  # noqa: E402
    _exit_flags_from_mode,
    _merge_composite_m15_kernel,
    _merge_composite_m15_kernel_trail,
)
from ta_edge_sop.lib import (  # noqa: E402
    DEFAULT_SPREAD_LIMITS,
    apply_exit_profile,
    cartesian_grid,
    finalize_signals,
    kalman_1d,
    rolling_ou_halflife,
    rsi,
    shift_past,
    sma,
    zscore,
)
from ta_edge_sop.ta_core import (  # noqa: E402
    CERTIFIED_TIERS,
    _build_segment_context,
    build_dynamic_exit_signals_v3,
    compute_account_metrics,
    evaluate_ta_candidate,
    grade_dual_era_viability,
    max_same_symbol_seed_overlap_pct,
    max_sl_pips_for_symbol,
)
from tick_engine.core.causal_bars import build_causal_time_bars  # noqa: E402
from tick_engine.core.config import PIP_SIZES, PIP_VALUES_USD, get_friction_pips  # noqa: E402
from tick_engine.core.dataloader import load_ticks  # noqa: E402
from tick_engine.core.engine import TICK_DTYPE, run_matching_loop  # noqa: E402

LIVE_13_FX: Tuple[str, ...] = (
    "EURUSD", "GBPUSD", "AUDUSD", "USDCHF", "USDCAD",
    "EURJPY", "GBPJPY", "AUDJPY",
    "AUDNZD", "EURGBP", "EURCHF", "GBPNZD", "NZDCHF",
)
TARGET_5_NEW_FX: Tuple[str, ...] = ("AUDNZD", "EURGBP", "EURCHF", "GBPNZD", "NZDCHF")
CURRENCIES: Tuple[str, ...] = ("USD", "EUR", "GBP", "AUD", "JPY", "CAD", "NZD", "CHF")
DEFAULT_TFS: Tuple[int, ...] = (60, 120, 180, 240)
XRV_FAMILIES: Tuple[str, ...] = (
    "XRV_01", "XRV_02", "XRV_03", "XRV_04",
    "XRV_05", "XRV_06", "XRV_07", "XRV_08",
)
XRV_FAMILY_NAMES: Dict[str, str] = {
    "XRV_01": "LIVE_TRIANGULAR_SYNTHETIC_SNAPBACK",
    "XRV_02": "LIVE_8CCY_STRENGTH_BREADTH_FLOW",
    "XRV_03": "LIVE_BLOC_COINTEGRATION_OU_REVERSION",
    "XRV_04": "MAJOR_IMPULSE_CROSS_LEAD_LAG",
    "XRV_05": "SESSION_FIX_ASYM_MEAN_REVERSION",
    "XRV_06": "CHF_RISK_REGIME_MACRO_FILTER",
    "XRV_07": "KALMAN_ANCHOR_VOL_COMP_SNAPBACK",
    "XRV_08": "HIGH_FREQ_CROSS_VOL_BREAK_RETEST",
}

LIVE_CCY_EXPOSURES: Dict[str, Tuple[Tuple[str, float], ...]] = {
    "USD": (("EURUSD", -1.0), ("GBPUSD", -1.0), ("AUDUSD", -1.0), ("USDCAD", 1.0), ("USDCHF", 1.0)),
    "EUR": (("EURUSD", 1.0), ("EURGBP", 1.0), ("EURJPY", 1.0), ("EURCHF", 1.0)),
    "GBP": (("GBPUSD", 1.0), ("EURGBP", -1.0), ("GBPJPY", 1.0), ("GBPNZD", 1.0)),
    "AUD": (("AUDUSD", 1.0), ("AUDNZD", 1.0), ("AUDJPY", 1.0)),
    "JPY": (("AUDJPY", -1.0), ("EURJPY", -1.0), ("GBPJPY", -1.0)),
    "CAD": (("USDCAD", -1.0),),
    "NZD": (("AUDNZD", -1.0), ("GBPNZD", -1.0), ("NZDCHF", 1.0)),
    "CHF": (("USDCHF", -1.0), ("EURCHF", -1.0), ("NZDCHF", -1.0)),
}

LIVE_TRIANGULAR_PATHS: Dict[str, Tuple[Tuple[Tuple[str, float], ...], ...]] = {
    "AUDNZD": (
        (("AUDUSD", 1.0), ("USDCHF", 1.0), ("NZDCHF", -1.0)),
        (("AUDUSD", 1.0), ("GBPUSD", -1.0), ("GBPNZD", 1.0)),
        (("AUDJPY", 1.0), ("GBPJPY", -1.0), ("GBPNZD", 1.0)),
    ),
    "EURGBP": (
        (("EURUSD", 1.0), ("GBPUSD", -1.0)),
        (("EURJPY", 1.0), ("GBPJPY", -1.0)),
        (("EURCHF", 1.0), ("USDCHF", -1.0), ("GBPUSD", -1.0)),
    ),
    "EURCHF": (
        (("EURUSD", 1.0), ("USDCHF", 1.0)),
        (("EURGBP", 1.0), ("GBPUSD", 1.0), ("USDCHF", 1.0)),
    ),
    "GBPNZD": (
        (("GBPUSD", 1.0), ("AUDUSD", -1.0), ("AUDNZD", 1.0)),
        (("GBPUSD", 1.0), ("USDCHF", 1.0), ("NZDCHF", -1.0)),
        (("GBPJPY", 1.0), ("AUDJPY", -1.0), ("AUDNZD", 1.0)),
    ),
    "NZDCHF": (
        (("AUDUSD", 1.0), ("AUDNZD", -1.0), ("USDCHF", 1.0)),
        (("GBPUSD", 1.0), ("GBPNZD", -1.0), ("USDCHF", 1.0)),
        (("EURCHF", 1.0), ("EURUSD", -1.0), ("AUDUSD", 1.0), ("AUDNZD", -1.0)),
    ),
}

LIVE_BLOC_ANCHORS: Dict[str, Tuple[str, str]] = {
    "AUDNZD": ("AUDUSD", "NZDCHF"),
    "EURGBP": ("EURUSD", "GBPUSD"),
    "EURCHF": ("EURUSD", "USDCHF"),
    "GBPNZD": ("GBPUSD", "AUDNZD"),
    "NZDCHF": ("AUDNZD", "USDCHF"),
}

LIVE_LEAD_LEGS: Dict[str, Tuple[Tuple[str, float], ...]] = {
    "AUDNZD": (("AUDUSD", 1.0), ("AUDJPY", 0.5), ("GBPUSD", -0.5)),
    "EURGBP": (("EURUSD", 1.0), ("GBPUSD", -1.0)),
    "EURCHF": (("EURUSD", 1.0), ("USDCHF", 1.0)),
    "GBPNZD": (("GBPUSD", 1.0), ("AUDUSD", -1.0), ("AUDNZD", 1.0)),
    "NZDCHF": (("AUDUSD", 1.0), ("USDCHF", 1.0), ("AUDNZD", -1.0)),
}

WARMUP_PREV_WEEKS = 4
HOLDOUT_CHUNK_WEEKS = 20
FACTOR_LOOKBACKS: Tuple[int, ...] = (4, 12, 24)
Z_WINDOWS: Tuple[int, ...] = (48, 96)
KALMAN_Q_SCALES: Tuple[float, ...] = (0.005, 0.020, 0.050)


def _safe_load_ticks(pq_path: Path) -> np.ndarray:
    try:
        return load_ticks(pq_path)
    except Exception as exc:
        print(f"[WARN] Skipping corrupt tick file {pq_path}: {exc}", flush=True)
        return np.empty(0, dtype=TICK_DTYPE)


def _infer_fx_symbol_from_dir(sym_dir: Path, allowed: set) -> Optional[str]:
    """Infers a canonical `LIVE_13_FX` symbol from sharded `<SYM>/` or root dataset dirs (`trd-10yr-fx-<sym>/`)."""
    name_u = sym_dir.name.upper()
    if name_u in allowed:
        return name_u
    tail = name_u.split("-")[-1]
    if tail in allowed:
        return tail
    sp_json = sym_dir / "split_10yr_100_100.json"
    if sp_json.is_file():
        try:
            data = json.loads(sp_json.read_text(encoding="utf-8"))
            cand = str(data.get("symbol", "")).strip().upper()
            if cand in allowed:
                return cand
        except Exception:
            pass
    hits = [
        p.name.replace("_disc_m15.parquet", "").upper()
        for p in sorted(sym_dir.glob("*_disc_m15.parquet"))
        if p.name.replace("_disc_m15.parquet", "").upper() in allowed
    ]
    if len(hits) == 1:
        return hits[0]
    return None


def resolve_fx_vault_dirs(input_root: Path = Path("/kaggle/input")) -> Dict[str, Path]:
    """Discovers raw tick root dirs (`era_2015_2019` + `era_2021_2026`) for `LIVE_13_FX`."""
    found: Dict[str, Path] = {}
    search_roots = [Path("/tmp/ticks_10yr"), Path(input_root)]
    env_dir = os.environ.get("TRD_10YR_VAULT_DIR", "").strip()
    if env_dir:
        search_roots.insert(0, Path(env_dir))

    allowed = set(LIVE_13_FX)
    for base in search_roots:
        if not base.exists():
            continue
        for era15 in sorted(base.rglob("era_2015_2019")):
            if not era15.is_dir():
                continue
            sym_dir = era15.parent
            if not (sym_dir / "era_2021_2026").is_dir():
                continue
            sym = _infer_fx_symbol_from_dir(sym_dir, allowed)
            if sym and sym not in found:
                found[sym] = sym_dir
    return found


def _load_existing_seeds_safe(input_root: Path) -> Dict[str, List[Dict[str, Any]]]:
    """Safely loads existing fleet discovery timestamps without failing when seed files are absent."""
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


def resolve_fx_disc_m15_paths(input_root: Path = Path("/kaggle/input")) -> Dict[str, Path]:
    """Discovers `<SYM>_disc_m15.parquet` across `/kaggle/input` for `LIVE_13_FX`."""
    found: Dict[str, Path] = {}
    allowed = set(LIVE_13_FX)
    root = Path(input_root)
    cands = sorted(root.rglob("*_disc_m15.parquet")) if root.exists() else []
    for p in cands:
        sym = p.name.replace("_disc_m15.parquet", "").upper()
        if sym in allowed and sym not in found:
            found[sym] = p
    return found


def load_live13_discovery_segments(input_root: Path = Path("/kaggle/input")) -> Dict[int, Dict[str, pd.DataFrame]]:
    m15_map = resolve_fx_disc_m15_paths(input_root)
    seg_panels: Dict[int, Dict[str, pd.DataFrame]] = {0: {}, 1: {}, 2: {}, 3: {}}
    for sym in LIVE_13_FX:
        if sym not in m15_map:
            raise FileNotFoundError(f"Missing {sym}_disc_m15.parquet under {input_root}")
        pq = m15_map[sym]
        df = _normalize_dt_index(pd.read_parquet(pq))
        if "week_num" not in df.columns:
            raise ValueError(f"Missing 'week_num' column in {pq}")
        wk = df["week_num"]
        if wk.between(81, 180).any() or wk.between(1101, 1200).any():
            raise AssertionError(f"Holdout leakage detected in {pq} for {sym}!")
        seg_panels[0][sym] = df[wk <= 80].copy()
        seg_panels[1][sym] = df[(wk >= 181) & (wk <= 261)].copy()
        seg_panels[2][sym] = df[(wk >= 1001) & (wk <= 1100)].copy()
        seg_panels[3][sym] = df[wk >= 1201].copy()
    return seg_panels


# ==============================================================================
# 1. Strictly Causal 13-Pair Alignment & Feature Engineering
# ==============================================================================
def align_live13_peers_to_bars(
    bars: pd.DataFrame,
    peer_m15_source: Any,
    tf_min: int,
    target_symbol: str,
    peer_tf_cache: Optional[Dict[str, pd.Series]] = None,
) -> Tuple[pd.DataFrame, int]:
    t_sym = str(target_symbol).upper()
    bars_idx = pd.to_datetime(bars.index)
    if bars_idx.tz is not None:
        bars_idx = bars_idx.tz_localize(None)
    bars_idx = bars_idx.as_unit("ms")

    peer_tf: Dict[str, pd.Series] = {}
    if isinstance(peer_m15_source, pd.DataFrame):
        norm_p = _normalize_dt_index(peer_m15_source)
        for s in LIVE_13_FX:
            if s in norm_p.columns:
                if peer_tf_cache is not None and s in peer_tf_cache:
                    peer_tf[s] = peer_tf_cache[s]
                else:
                    ser = _resample_peer_series_to_tf(norm_p[s], s, tf_min)
                    if not ser.empty:
                        peer_tf[s] = ser
                        if peer_tf_cache is not None:
                            peer_tf_cache[s] = ser
    elif isinstance(peer_m15_source, dict):
        for s in LIVE_13_FX:
            if s in peer_m15_source:
                if peer_tf_cache is not None and s in peer_tf_cache:
                    peer_tf[s] = peer_tf_cache[s]
                else:
                    ser = _resample_peer_series_to_tf(peer_m15_source[s], s, tf_min)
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

    for s in LIVE_13_FX:
        if s == t_sym:
            continue
        ser = peer_tf.get(s)
        if ser is None or ser.empty:
            aligned[s] = np.full(len(ext_idx), np.nan, dtype=np.float64)
            continue
        merged = pd.merge_asof(
            ext_base, ser.rename(s).to_frame(), left_index=True, right_index=True, direction="backward"
        )
        aligned[s] = merged[s].ffill().to_numpy(dtype=np.float64)

    return pd.DataFrame(aligned, index=ext_idx), n_pre


def compute_xrv_feature_bundle(
    aligned_closes: pd.DataFrame,
    target_symbol: str,
    n_pre: int = 0,
) -> Dict[str, np.ndarray]:
    t_sym = str(target_symbol).upper()
    base_ccy, quote_ccy = t_sym[:3], t_sym[3:]
    n_ext = len(aligned_closes)
    n_out = max(0, n_ext - int(n_pre))
    if n_out == 0:
        return {}

    closes_np: Dict[str, np.ndarray] = {}
    log_p: Dict[str, np.ndarray] = {}
    for s in LIVE_13_FX:
        arr = aligned_closes[s].to_numpy(dtype=np.float64) if s in aligned_closes.columns else np.full(n_ext, np.nan)
        closes_np[s] = arr
        lp = np.full(n_ext, np.nan, dtype=np.float64)
        ok = np.isfinite(arr) & (arr > 0.0)
        lp[ok] = np.log(arr[ok])
        log_p[s] = lp

    feats: Dict[str, np.ndarray] = {}

    def _keep(arr: np.ndarray) -> np.ndarray:
        return np.ascontiguousarray(arr[n_pre:], dtype=np.float64)

    for lb in FACTOR_LOOKBACKS:
        for win in Z_WINDOWS:
            z_map = {s: _causal_log_ret_z(closes_np[s], lb, win) for s in LIVE_13_FX}
            f_ccy: Dict[str, np.ndarray] = {}
            b_ccy: Dict[str, np.ndarray] = {}
            for ccy in CURRENCIES:
                terms = LIVE_CCY_EXPOSURES[ccy]
                acc = np.zeros(n_ext, dtype=np.float64)
                cnt = np.zeros(n_ext, dtype=np.float64)
                pos_c = np.zeros(n_ext, dtype=np.float64)
                neg_c = np.zeros(n_ext, dtype=np.float64)
                for sp, sgn in terms:
                    v = z_map[sp] * sgn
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
            feats[f"b_diff_{lb}_{win}"] = _keep(b_diff)
            feats[f"fz_diff_{lb}_{win}"] = _keep(zscore(f_diff, win))

            legs = LIVE_LEAD_LEGS[t_sym]
            lead_acc = np.zeros(n_ext, dtype=np.float64)
            lead_w = np.zeros(n_ext, dtype=np.float64)
            for m_sym, w_sgn in legs:
                zm = z_map[m_sym]
                fin = np.isfinite(zm)
                lead_acc[fin] += zm[fin] * w_sgn
                lead_w[fin] += abs(w_sgn)
            lead_z = np.where(lead_w > 0.0, lead_acc / np.maximum(lead_w, 1e-9), np.nan)
            target_z = z_map[t_sym]
            feats[f"lead_z_{lb}_{win}"] = _keep(lead_z)
            feats[f"target_z_{lb}_{win}"] = _keep(target_z)
            feats[f"lag_diff_{lb}_{win}"] = _keep(lead_z - target_z)
            feats[f"plag_diff_{lb}_{win}"] = _keep(shift_past(lead_z - target_z, 1))

            risk_idx = (f_ccy["AUD"] + f_ccy["NZD"]) / 2.0 - (f_ccy["CHF"] + f_ccy["JPY"] + f_ccy["USD"]) / 3.0
            f_mat = np.vstack([f_ccy[c] for c in CURRENCIES])
            fx_disp = np.full(n_ext, np.nan, dtype=np.float64)
            ok_disp = np.sum(np.isfinite(f_mat), axis=0) >= 4
            if np.any(ok_disp):
                fx_disp[ok_disp] = np.nanstd(f_mat[:, ok_disp], axis=0, ddof=0)
            feats[f"risk_idx_{lb}_{win}"] = _keep(risk_idx)
            feats[f"fx_disp_{lb}_{win}"] = _keep(fx_disp)
            feats[f"fx_disp_ma_{lb}_{win}"] = _keep(sma(fx_disp, 24))

    paths = LIVE_TRIANGULAR_PATHS[t_sym]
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
    for qs in KALMAN_Q_SCALES:
        tag = f"{qs:.3f}"
        _, kz = kalman_1d(resid_imp, qs)
        feats[f"imp_kz_{tag}"] = _keep(kz)
        feats[f"imp_pkz_{tag}"] = _keep(shift_past(kz, 1))
    for win in Z_WINDOWS:
        rz = zscore(resid_imp, win)
        feats[f"imp_rz_{win}"] = _keep(rz)
        feats[f"imp_prz_{win}"] = _keep(shift_past(rz, 1))

    anc1, anc2 = LIVE_BLOC_ANCHORS[t_sym]
    for win in Z_WINDOWS:
        coint_res = _causal_rolling_bloc_ols(log_p[t_sym], log_p[anc1], log_p[anc2], win)
        cz = zscore(coint_res, win)
        _, hl = rolling_ou_halflife(coint_res, win)
        feats[f"coint_z_{win}"] = _keep(cz)
        feats[f"coint_pz_{win}"] = _keep(shift_past(cz, 1))
        feats[f"coint_hl_{win}"] = _keep(hl)

    return feats


def precompute_xrv_indicators(ctx: Dict[str, Any], xrv_feats: Dict[str, np.ndarray]) -> Dict[str, Any]:
    from ta_edge_sop.lib import atr, ema
    h = np.asarray(ctx["h"], dtype=np.float64)
    l = np.asarray(ctx["l"], dtype=np.float64)
    c = np.asarray(ctx["c"], dtype=np.float64)
    ps = float(ctx["ps"])
    atr14 = atr(h, l, c, 14)
    atr14_pips = np.maximum(atr14 / ps, 3.0)
    return {
        **ctx,
        **xrv_feats,
        "c": c,
        "atr14": atr14,
        "atr14_pips": atr14_pips,
        "rsi2": rsi(c, 2),
        "rsi6": rsi(c, 6),
        "e20": ema(c, 20),
        "e50": ema(c, 50),
        "sp_ok_cache": {},
    }


# ==============================================================================
# 2. 8 Strictly-Causal Cross-FX Families (`XRV_01..XRV_08`)
# ==============================================================================
def build_xrv_family_grid(family: str) -> List[Dict[str, Any]]:
    f = str(family).strip().upper()
    if f == "XRV_01":
        return cartesian_grid(
            win=[48, 96],
            rz_th=[1.6, 2.2],
            qs=[0.005, 0.020],
            trend_ok=[0, 1],
            sl_m=[1.5, 2.2],
            tp_m=[3.0, 4.2],
            max_hold=[24],
            exit_mode=["tp_time", "ind_exit"],
        )
    if f == "XRV_02":
        return cartesian_grid(
            lb=[4, 12],
            win=[48, 96],
            fz_th=[1.2, 1.8],
            b_th=[0.35, 0.60],
            sl_m=[1.6, 2.4],
            tp_m=[3.2, 4.8],
            max_hold=[28],
            exit_mode=["tp_time", "be_ratchet", "chandelier_22"],
        )
    if f == "XRV_03":
        return cartesian_grid(
            win=[48, 96],
            cz_th=[1.6, 2.2],
            hl_max=[18.0, 32.0],
            sl_m=[1.5, 2.2],
            tp_m=[3.0, 4.4],
            max_hold=[24],
            exit_mode=["tp_time", "ind_exit"],
        )
    if f == "XRV_04":
        return cartesian_grid(
            lb=[4, 12],
            win=[48, 96],
            ld_th=[1.2, 1.8],
            lz_min=[0.6, 1.1],
            sl_m=[1.6, 2.3],
            tp_m=[3.2, 4.6],
            max_hold=[24],
            exit_mode=["tp_time", "be_ratchet", "chandelier_22"],
        )
    if f == "XRV_05":
        return cartesian_grid(
            win=[48, 96],
            rz_th=[1.3, 1.8],
            rsi_cap=[38.0, 48.0],
            sl_m=[1.5, 2.1],
            tp_m=[2.8, 4.0],
            max_hold=[20],
            exit_mode=["tp_time", "ind_exit"],
        )
    if f == "XRV_06":
        return cartesian_grid(
            lb=[4, 12],
            win=[48],
            r_th=[0.6, 1.1],
            fz_th=[0.8, 1.4],
            sl_m=[1.6, 2.4],
            tp_m=[3.2, 4.8],
            max_hold=[28],
            exit_mode=["tp_time", "be_ratchet", "chandelier_22"],
        )
    if f == "XRV_07":
        return cartesian_grid(
            qs=[0.005, 0.020, 0.050],
            kz_th=[1.8, 2.4],
            atr_cap=[1.10, 1.40],
            sl_m=[1.4, 2.0],
            tp_m=[2.8, 4.2],
            max_hold=[24],
            exit_mode=["tp_time", "ind_exit"],
        )
    if f == "XRV_08":
        return cartesian_grid(
            lb=[4, 12],
            win=[48],
            b_th=[0.30, 0.55],
            atr_min=[0.95, 1.20],
            sl_m=[1.5, 2.2],
            tp_m=[3.0, 4.5],
            max_hold=[20],
            exit_mode=["tp_time", "be_ratchet", "chandelier_22"],
        )
    raise ValueError(f"Unknown XRV family: {family!r}")


def _session_mask_for_xrv05(o_hr: np.ndarray, sym: str) -> np.ndarray:
    s = str(sym).upper()
    if s in ("AUDNZD", "NZDCHF"):
        return (o_hr >= 22) | (o_hr <= 6)
    if s in ("EURCHF", "EURGBP"):
        return (o_hr >= 7) & (o_hr <= 15)
    return (o_hr >= 7) & (o_hr <= 17)


def compute_xrv_raw_entries(
    family: str,
    ind: Dict[str, Any],
    params: Dict[str, Any],
    max_sp: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    f = str(family).strip().upper()
    n = int(ind["n"])
    if n <= 32:
        z = np.zeros(n, dtype=np.int8)
        u = np.zeros(n, dtype=np.uint8)
        return z, u, u, 0

    sp_ok = ind["sp_ok_cache"].get(max_sp)
    if sp_ok is None:
        sp_ok = np.asarray(ind["sp"], dtype=np.float64) <= float(max_sp)
        ind["sp_ok_cache"][max_sp] = sp_ok

    sym = str(ind.get("symbol", "")).upper()
    o_hr = np.asarray(ind["o_hr"], dtype=np.int8)
    rsi6 = ind["rsi6"]
    c = ind["c"]
    e20 = ind["e20"]
    e50 = ind["e50"]

    sig_l = np.zeros(n, dtype=bool)
    sig_s = np.zeros(n, dtype=bool)
    el = np.zeros(n, dtype=bool)
    ex_s = np.zeros(n, dtype=bool)

    if f == "XRV_01":
        win = int(params["win"])
        qs = f"{float(params['qs']):.3f}"
        rz = ind[f"imp_rz_{win}"]
        kz = ind[f"imp_kz_{qs}"]
        th = float(params["rz_th"])
        l_cond = np.isfinite(rz) & np.isfinite(kz) & (rz <= -th) & (kz <= -1.2)
        s_cond = np.isfinite(rz) & np.isfinite(kz) & (rz >= th) & (kz >= 1.2)
        if int(params.get("trend_ok", 0)):
            l_cond &= ind["h4_not_strong_bear"]
            s_cond &= ind["h4_not_strong_bull"]
        sig_l, sig_s = l_cond, s_cond
        el = np.isfinite(rz) & (rz >= 0.0)
        ex_s = np.isfinite(rz) & (rz <= 0.0)

    elif f == "XRV_02":
        lb = int(params["lb"])
        win = int(params["win"])
        fz = ind[f"fz_diff_{lb}_{win}"]
        bd = ind[f"b_diff_{lb}_{win}"]
        fz_th = float(params["fz_th"])
        b_th = float(params["b_th"])
        sig_l = np.isfinite(fz) & np.isfinite(bd) & (fz >= fz_th) & (bd >= b_th) & ind["h4_bull"]
        sig_s = np.isfinite(fz) & np.isfinite(bd) & (fz <= -fz_th) & (bd <= -b_th) & ind["h4_bear"]
        el = np.isfinite(fz) & (fz <= -0.2)
        ex_s = np.isfinite(fz) & (fz >= 0.2)

    elif f == "XRV_03":
        win = int(params["win"])
        cz = ind[f"coint_z_{win}"]
        cpz = ind[f"coint_pz_{win}"]
        hl = ind[f"coint_hl_{win}"]
        th = float(params["cz_th"])
        hl_m = float(params["hl_max"])
        mr_ok = np.isfinite(hl) & (hl >= 2.0) & (hl <= hl_m)
        sig_l = mr_ok & np.isfinite(cz) & np.isfinite(cpz) & (cz <= -th) & (cz > cpz)
        sig_s = mr_ok & np.isfinite(cz) & np.isfinite(cpz) & (cz >= th) & (cz < cpz)
        el = np.isfinite(cz) & (cz >= 0.0)
        ex_s = np.isfinite(cz) & (cz <= 0.0)

    elif f == "XRV_04":
        lb = int(params["lb"])
        win = int(params["win"])
        ld = ind[f"lag_diff_{lb}_{win}"]
        lz = ind[f"lead_z_{lb}_{win}"]
        ld_th = float(params["ld_th"])
        lz_min = float(params["lz_min"])
        sig_l = np.isfinite(ld) & np.isfinite(lz) & (ld >= ld_th) & (lz >= lz_min) & ind["d1_not_runaway_bear"]
        sig_s = np.isfinite(ld) & np.isfinite(lz) & (ld <= -ld_th) & (lz <= -lz_min) & ind["d1_not_runaway_bull"]
        el = np.isfinite(ld) & (ld <= -0.2)
        ex_s = np.isfinite(ld) & (ld >= 0.2)

    elif f == "XRV_05":
        win = int(params["win"])
        rz = ind[f"imp_rz_{win}"]
        th = float(params["rz_th"])
        rc = float(params["rsi_cap"])
        sm = _session_mask_for_xrv05(o_hr, sym)
        sig_l = sm & np.isfinite(rz) & (rz <= -th) & np.isfinite(rsi6) & (rsi6 <= rc)
        sig_s = sm & np.isfinite(rz) & (rz >= th) & np.isfinite(rsi6) & (rsi6 >= (100.0 - rc))
        el = np.isfinite(rz) & (rz >= 0.1)
        ex_s = np.isfinite(rz) & (rz <= -0.1)

    elif f == "XRV_06":
        lb = int(params["lb"])
        win = int(params["win"])
        rk = ind[f"risk_idx_{lb}_{win}"]
        fz = ind[f"fz_diff_{lb}_{win}"]
        disp = ind[f"fx_disp_{lb}_{win}"]
        disp_ma = ind[f"fx_disp_ma_{lb}_{win}"]
        rth = float(params["r_th"])
        fth = float(params["fz_th"])
        beta = 1 if sym in ("AUDNZD", "GBPNZD", "NZDCHF") else -1
        disp_ok = np.isfinite(disp) & np.isfinite(disp_ma) & (disp >= disp_ma * 0.90)
        if beta > 0:
            sig_l = disp_ok & np.isfinite(rk) & np.isfinite(fz) & (rk >= rth) & (fz >= fth)
            sig_s = disp_ok & np.isfinite(rk) & np.isfinite(fz) & (rk <= -rth) & (fz <= -fth)
        else:
            sig_l = disp_ok & np.isfinite(rk) & np.isfinite(fz) & (rk <= -rth) & (fz >= fth)
            sig_s = disp_ok & np.isfinite(rk) & np.isfinite(fz) & (rk >= rth) & (fz <= -fth)
        el = np.isfinite(fz) & (fz <= 0.0)
        ex_s = np.isfinite(fz) & (fz >= 0.0)

    elif f == "XRV_07":
        qs = f"{float(params['qs']):.3f}"
        kz = ind[f"imp_kz_{qs}"]
        pkz = ind[f"imp_pkz_{qs}"]
        th = float(params["kz_th"])
        acap = float(params["atr_cap"])
        v_ok = np.isfinite(ind["atr_rel"]) & (ind["atr_rel"] <= acap)
        sig_l = v_ok & np.isfinite(kz) & np.isfinite(pkz) & (kz <= -th) & (kz > pkz)
        sig_s = v_ok & np.isfinite(kz) & np.isfinite(pkz) & (kz >= th) & (kz < pkz)
        el = np.isfinite(kz) & (kz >= 0.0)
        ex_s = np.isfinite(kz) & (kz <= 0.0)

    elif f == "XRV_08":
        lb = int(params["lb"])
        win = int(params["win"])
        bd = ind[f"b_diff_{lb}_{win}"]
        tz = ind[f"target_z_{lb}_{win}"]
        bth = float(params["b_th"])
        amin = float(params["atr_min"])
        v_exp = np.isfinite(ind["atr_rel"]) & (ind["atr_rel"] >= amin)
        sig_l = v_exp & np.isfinite(bd) & np.isfinite(tz) & (bd >= bth) & (tz >= 0.6) & (c > e20) & (e20 > e50)
        sig_s = v_exp & np.isfinite(bd) & np.isfinite(tz) & (bd <= -bth) & (tz <= -0.6) & (c < e20) & (e20 < e50)
        el = np.isfinite(tz) & (tz <= -0.4)
        ex_s = np.isfinite(tz) & (tz >= 0.4)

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


def compute_xrv_signals(
    family: str,
    ind: Dict[str, Any],
    params: Dict[str, Any],
    max_sp: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    es, el, ex_s, cnt = compute_xrv_raw_entries(family, ind, params, max_sp)
    n = int(ind["n"])
    if n == 0:
        return np.empty(0, dtype=np.int8), np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64), 0

    prof = apply_exit_profile(params, default_sl=1.6, default_tp=3.4, default_hold=24, default_roll_flat=-1, default_cooldown=0)
    el_use, ex_use, stale, ratchet, trail_m, be_trig = _exit_flags_from_mode(prof["exit_mode"], el, ex_s, n)
    sym = str(ind.get("symbol", ""))
    max_sl_p = 220.0 if params.get("sizing_mode") == "atr_norm" else max_sl_pips_for_symbol(sym, max_risk_usd=prof["risk_usd"])
    atr_safe = np.nan_to_num(ind["atr14_pips"], nan=12.0)
    sl_a = np.clip(atr_safe * prof["sl_m"], 7.0, max_sl_p)
    tp_a = np.clip(atr_safe * prof["tp_m"], 10.5, max_sl_p * 3.2)

    comm_p, slip_p = get_friction_pips(sym) if sym else (0.40, 0.20)
    roll_flat = int(params.get("roll_flat", prof["roll_flat"]))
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


def build_xrv_m15_component_arrays(
    m15_ctx: Dict[str, Any],
    comp_spec: Dict[str, Any],
    max_sp: float,
    tf_ind_map: Dict[int, Tuple[Dict[str, Any], Dict[str, Any]]],
) -> Dict[str, Any]:
    tf_min = int(comp_spec["tf"])
    fam = str(comp_spec["family"]).upper()
    params = dict(comp_spec["params"])
    ctx_k, ind_k = tf_ind_map[tf_min]

    es_k, el_k, exs_k, _ = compute_xrv_raw_entries(fam, ind_k, params, max_sp)
    prof = apply_exit_profile(params, default_sl=1.6, default_tp=3.4, default_hold=24, default_roll_flat=-1, default_cooldown=0)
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


def compute_xrv_composite_m15_signals(
    m15_ctx: Dict[str, Any],
    comp_specs: List[Dict[str, Any]],
    max_sp: float,
    tf_ind_map: Dict[int, Tuple[Dict[str, Any], Dict[str, Any]]],
    precomp_list: Optional[List[Dict[str, Any]]] = None,
    enable_trail: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if precomp_list is None:
        precomp_list = [build_xrv_m15_component_arrays(m15_ctx, sp, max_sp, tf_ind_map) for sp in comp_specs]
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
    sym = str(m15_ctx.get("symbol", ""))
    comm_p, slip_p = get_friction_pips(sym) if sym else (0.40, 0.20)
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
# 3. Runtime Runners, Standalone Renderer & Gate-0 Audit
# ==============================================================================
def run_standalone_xrv_multipair(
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
    if t_sym not in LIVE_13_FX:
        raise ValueError(f"Symbol {t_sym} not in LIVE_13_FX")

    base_bars = build_causal_time_bars(ticks, timeframe_min=15, pip_size=pip_size)
    if base_bars.empty:
        return np.zeros(n_ticks, dtype=np.int8), np.zeros(n_ticks, dtype=np.float64), np.zeros(n_ticks, dtype=np.float64)

    ctx = _build_tick_ctx_for_tf(base_bars, t_sym, tf_min, pip_size)
    if int(ctx["n"]) <= 32:
        return np.zeros(n_ticks, dtype=np.int8), np.zeros(n_ticks, dtype=np.float64), np.zeros(n_ticks, dtype=np.float64)

    aligned, n_pre = align_live13_peers_to_bars(ctx["bars"], peer_m15_panel, tf_min=tf_min, target_symbol=t_sym)
    feats = compute_xrv_feature_bundle(aligned, t_sym, n_pre=n_pre)
    ind = precompute_xrv_indicators(ctx, feats)
    bar_sigs, bar_sl, bar_tp, _ = compute_xrv_signals(family, ind, params, max_spread)
    return _map_bars_to_ticks(ticks, ctx["cm"], bar_sigs, bar_sl, bar_tp, pip_size, max_spread)


def run_composite_xrv_multipair(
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
    if t_sym not in LIVE_13_FX:
        raise ValueError(f"Symbol {t_sym} not in LIVE_13_FX")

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
        aligned_k, n_pre_k = align_live13_peers_to_bars(ctx_k["bars"], peer_m15_panel, tf_min=tf_k, target_symbol=t_sym)
        feats_k = compute_xrv_feature_bundle(aligned_k, t_sym, n_pre=n_pre_k)
        ind_k = precompute_xrv_indicators(ctx_k, feats_k)
        tf_ind_map[tf_k] = (ctx_k, ind_k)

    bar_sigs, bar_sl, bar_tp = compute_xrv_composite_m15_signals(
        m15_ctx, components, max_spread, tf_ind_map=tf_ind_map, enable_trail=enable_trail
    )
    return _map_bars_to_ticks(ticks, m15_ctx["cm"], bar_sigs, bar_sl, bar_tp, pip_size, max_spread)


def render_xrv_strategy(cand: Dict[str, Any]) -> str:
    symbol = str(cand["symbol"]).upper()
    cid = str(cand["candidate_id"])
    family = str(cand["family"]).upper()
    tf_min = int(cand["tf"])
    max_sp = float(cand.get("max_spread", DEFAULT_SPREAD_LIMITS.get(symbol, 3.0)))
    t_risk = float(cand.get("target_risk_usd", 80.0))
    max_lot_v = float(cand.get("max_lot", 0.50))
    is_comp = bool(family == "XRV_COMP" or "components" in cand)
    fam_name = str(cand.get("family_name", XRV_FAMILY_NAMES.get(family, family)))

    if is_comp:
        specs = [{"family": c["family"], "tf": int(c["tf"]), "params": dict(c["params"])} for c in cand["components"]]
        enable_trail = bool(cand.get("enable_trail", True))
        meta_block = f"COMPONENTS: List[Dict[str, Any]] = {specs!r}\nENABLE_TRAIL: bool = {enable_trail!r}"
        body_call = (
            "        return run_composite_xrv_multipair(\n"
            "            ticks=ticks,\n"
            "            peer_m15_panel=peer_m15_panel,\n"
            "            target_symbol=sym,\n"
            "            components=COMPONENTS,\n"
            "            max_spread=self.max_spread,\n"
            "            pip_size=ps,\n"
            "            enable_trail=ENABLE_TRAIL,\n"
            "        )"
        )
        run_import = "run_composite_xrv_multipair"
    else:
        params = dict(cand["params"])
        meta_block = f"PARAMS: Dict[str, Any] = {params!r}"
        body_call = (
            "        return run_standalone_xrv_multipair(\n"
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
        run_import = "run_standalone_xrv_multipair"

    return f'''#!/usr/bin/env python3
"""Standalone Causal 13-Pair Cross-FX Strategy: {cid} ({symbol} {family} M{tf_min})"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

from tick_engine.core.config import PIP_SIZES, PIP_VALUES_USD
from ta_edge_sop.four_frontiers.new6_cross_rv_miner import LIVE_13_FX, {run_import}

STRATEGY_TYPE = "MULTIPAIR_CROSS_RV"
FAMILY = {family!r}
FAMILY_NAME = {fam_name!r}
ACTIVE_PEERS = list(LIVE_13_FX)
{meta_block}


class CrossFxRvStrategy:
    name = "{cid}"
    tf_min = {tf_min}
    max_spread = {max_sp}
    is_multipair = True
    sizing_mode = "atr_norm"
    target_risk_usd = {t_risk}
    min_lot = 0.04
    max_lot = {max_lot_v}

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


Strategy = CrossFxRvStrategy
'''


def synthesize_13pair_test_streams(
    n_ticks: int = 2400,
    step_ms: int = 900_000,
    seed: int = 2026,
    start_ts_iso: str = "2025-01-06T00:00:00Z",
) -> Tuple[Dict[str, np.ndarray], pd.DataFrame]:
    """Synthesizes `LIVE_13_FX` streams (`n_ticks <= 2400`) and M15 close panel for Gate-0 checks."""
    rng = np.random.default_rng(seed)
    ts0 = int(pd.Timestamp(start_ts_iso).timestamp() * 1000)
    ts = ts0 + np.arange(n_ticks, dtype=np.int64) * int(step_ms)
    t = np.linspace(0.0, 24.0 * np.pi, n_ticks)
    hrs_utc = ((ts // 3_600_000) % 24).astype(np.int64)
    fix_win = (((hrs_utc >= 6) & (hrs_utc <= 10)) | ((hrs_utc >= 22) | (hrs_utc <= 5))).astype(np.float64)

    ccy_log: Dict[str, np.ndarray] = {}
    freqs = {"USD": 1.0, "EUR": 1.37, "GBP": 1.73, "AUD": 2.11, "JPY": 0.83, "CAD": 1.59, "NZD": 2.41, "CHF": 1.19}
    phases = {"USD": 0.2, "EUR": 1.1, "GBP": 2.3, "AUD": 0.7, "JPY": 3.1, "CAD": 1.9, "NZD": 2.8, "CHF": 0.5}
    for ccy in CURRENCIES:
        rw = np.cumsum(rng.normal(0.0, 0.00025, n_ticks))
        wave = 0.015 * np.sin(freqs[ccy] * t + phases[ccy]) + 0.006 * np.cos(2.1 * freqs[ccy] * t)
        ccy_log[ccy] = rw + wave

    bases = {
        "EURUSD": 1.09, "GBPUSD": 1.28, "AUDUSD": 0.66, "USDCHF": 0.88, "USDCAD": 1.36,
        "EURJPY": 162.0, "GBPJPY": 191.0, "AUDJPY": 97.0,
        "AUDNZD": 1.10, "EURGBP": 0.85, "EURCHF": 0.94, "GBPNZD": 2.08, "NZDCHF": 0.54,
    }
    ticks_map: Dict[str, np.ndarray] = {}
    m15_closes: Dict[str, pd.Series] = {}

    for idx_s, sym in enumerate(LIVE_13_FX):
        b_c, q_c = sym[:3], sym[3:]
        ps = float(PIP_SIZES[sym])
        lag = min((idx_s % 5) * 4, max(0, n_ticks // 25))
        b_arr = np.roll(ccy_log[b_c], lag)
        q_arr = np.roll(ccy_log[q_c], lag)
        if lag > 0:
            b_arr[:lag] = ccy_log[b_c][:lag]
            q_arr[:lag] = ccy_log[q_c][:lag]
        pair_div = 0.007 * np.sin(1.7 * t + idx_s) + 0.004 * fix_win * np.cos(4.3 * t + idx_s)
        idio = np.cumsum(rng.normal(0.0, 0.00035, n_ticks))
        mid = bases[sym] * np.exp((b_arr - q_arr) + pair_div + 0.35 * idio)
        half_sp = 0.5 * 0.9 * ps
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


def smoke_test_xrv_strategy(
    code_str: str,
    symbol: str,
    ticks_map: Optional[Dict[str, np.ndarray]] = None,
    peer_m15_panel: Optional[pd.DataFrame] = None,
    max_signals: int = 4,
    require_nonzero: bool = False,
) -> Dict[str, Any]:
    sym = str(symbol).upper()
    ns: Dict[str, Any] = {"__name__": "xrv_gate0_mod", "__file__": str(ROOT_DIR / "v5.2" / "xrv_gate0.py")}
    exec(compile(code_str, "<xrv_gate0>", "exec"), ns)
    inst = ns["Strategy"](symbol=sym, asset=sym, pip_size=float(PIP_SIZES.get(sym, 0.0001)))

    if ticks_map is None or peer_m15_panel is None:
        ticks_map, peer_m15_panel = synthesize_13pair_test_streams(n_ticks=2400, step_ms=900_000, seed=2026)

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
# 4. Blind Raw-Tick Holdout Evaluation Across 13 Live FX Peers
# ==============================================================================
def _load_chunk_safe(era_dir: Path, chunk_weeks: List[int]) -> Tuple[np.ndarray, int]:
    first_w = int(chunk_weeks[0])
    parts: List[np.ndarray] = []
    warmup_cnt = 0
    for w in range(max(1, first_w - WARMUP_PREV_WEEKS), first_w):
        wp = _find_week_file(era_dir, w)
        if wp is not None:
            arr = _safe_load_ticks(wp)
            if len(arr) > 0:
                parts.append(arr)
                warmup_cnt += len(arr)
    target_cnt = 0
    for w in chunk_weeks:
        tp = _find_week_file(era_dir, int(w))
        if tp is not None:
            arr = _safe_load_ticks(tp)
            if len(arr) > 0:
                parts.append(arr)
                target_cnt += len(arr)
    if target_cnt == 0 or not parts:
        return np.empty(0, dtype=TICK_DTYPE), 0
    if len(parts) == 1:
        return parts[0], warmup_cnt
    return np.concatenate(parts), warmup_cnt


def _peer_week_m15_task(args: Tuple[str, str, int]) -> Tuple[str, int, Optional[pd.Series]]:
    sym, pq_str, week_num = args
    ticks = _safe_load_ticks(Path(pq_str))
    if len(ticks) == 0:
        return sym, week_num, None
    bars = build_causal_time_bars(ticks, timeframe_min=15, pip_size=float(PIP_SIZES[sym]))
    if bars.empty:
        return sym, week_num, None
    return sym, week_num, bars["close"].astype(np.float64)


def _build_era_peer_cache_live13(
    vault_dirs: Dict[str, Path],
    era_sub: str,
    weeks_needed: List[int],
    workers: int = 4,
) -> Dict[Tuple[str, int], pd.Series]:
    tasks: List[Tuple[str, str, int]] = []
    for peer in LIVE_13_FX:
        p_dir = vault_dirs.get(peer)
        if p_dir is None:
            raise FileNotFoundError(f"Cannot locate raw 10yr ticks for peer {peer}")
        era_dir = p_dir / era_sub
        for w in weeks_needed:
            wp = _find_week_file(era_dir, int(w))
            if wp is not None:
                tasks.append((peer, str(wp), int(w)))

    week_cache: Dict[Tuple[str, int], pd.Series] = {}
    n_w = min(max(1, int(workers)), os.cpu_count() or 4, 8)
    if n_w > 1 and len(tasks) > 8:
        with ProcessPoolExecutor(max_workers=n_w, mp_context=mp.get_context("spawn")) as pool:
            for sym, w_num, ser in pool.map(_peer_week_m15_task, tasks, chunksize=8):
                if ser is not None and not ser.empty:
                    week_cache[(sym, w_num)] = ser
    else:
        for t in tasks:
            sym, w_num, ser = _peer_week_m15_task(t)
            if ser is not None and not ser.empty:
                week_cache[(sym, w_num)] = ser
    return week_cache


def _assemble_chunk_panel_live13(week_cache: Dict[Tuple[str, int], pd.Series], chunk_weeks: List[int]) -> pd.DataFrame:
    first_w = int(chunk_weeks[0])
    req_weeks = list(range(max(1, first_w - WARMUP_PREV_WEEKS), first_w)) + [int(w) for w in chunk_weeks]
    cols: Dict[str, pd.Series] = {}
    for peer in LIVE_13_FX:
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


def _evaluate_xrv_holdout(
    symbol: str,
    finalists: List[Dict[str, Any]],
    vault_dirs: Dict[str, Path],
    workers: int = 4,
    target_risk_usd: float = 80.0,
) -> None:
    if not finalists:
        return
    sym = str(symbol).upper()
    sym_dir = vault_dirs[sym]
    ps = float(PIP_SIZES[sym])
    pip_val = float(PIP_VALUES_USD[sym])
    comm_p, _ = get_friction_pips(sym)

    compiled: List[Tuple[Dict[str, Any], Any]] = []
    for f in finalists:
        cid = str(f["candidate_id"])
        ns: Dict[str, Any] = {"__name__": f"xrv_ho_{cid}", "__file__": str(ROOT_DIR / "v5.2" / f"{cid}.py")}
        exec(compile(f["code_str"], f"<{cid}>", "exec"), ns)
        compiled.append((f, ns["Strategy"](symbol=sym, asset=sym, pip_size=ps)))

    for era_key, era_sub, weeks in (
        ("holdout_15_19", "era_2015_2019", list(range(81, 181))),
        ("holdout_21_26", "era_2021_2026", list(range(101, 201))),
    ):
        era_dir = sym_dir / era_sub
        chunks = [weeks[i : i + HOLDOUT_CHUNK_WEEKS] for i in range(0, len(weeks), HOLDOUT_CHUNK_WEEKS)]
        req_all = sorted({
            w for ch in chunks for w in (list(range(max(1, ch[0] - WARMUP_PREV_WEEKS), ch[0])) + ch)
        })
        week_cache = _build_era_peer_cache_live13(vault_dirs, era_sub, req_all, workers=workers)
        agg: Dict[str, Dict[str, Any]] = {
            f["candidate_id"]: {
                "p_base": [], "ts_base": [], "ex_base": [], "sl_base": [],
                "p_st": [], "ex_st": [], "sl_st": [],
                "t_risk": float(target_risk_usd), "min_lot": 0.04, "max_lot": 0.50,
            }
            for f in finalists
        }

        for ch in chunks:
            ticks, w_cnt = _load_chunk_safe(era_dir, ch)
            if len(ticks) <= 500 or len(ticks) <= w_cnt:
                continue
            min_entry_ts = int(ticks["timestamp"][w_cnt]) if 0 < w_cnt < len(ticks) else 0
            peer_panel = _assemble_chunk_panel_live13(week_cache, ch)
            for f, inst in compiled:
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
                        sig_m = (sigs == 1) | (sigs == -1)
                        sl_map = dict(zip(ticks["timestamp"][sig_m].tolist(), sl_a[sig_m].tolist()))
                        agg[cid]["sl_base"].extend([float(sl_map.get(int(st), 30.0)) for st in tr["signal_time"]])

            ticks_st = _widen_spread(ticks, 1.30)
            del ticks
            gc.collect()

            for f, inst in compiled:
                cid = str(f["candidate_id"])
                orig_ms = float(getattr(inst, "max_spread", DEFAULT_SPREAD_LIMITS.get(sym, 3.5)))
                inst.max_spread = orig_ms * 1.35
                try:
                    sigs_st, sl_st, tp_st = inst.generate_signals_multipair(ticks_st, peer_panel, sym)
                finally:
                    inst.max_spread = orig_ms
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
                        sig_ms = (sigs_st == 1) | (sigs_st == -1)
                        sl_maps = dict(zip(ticks_st["timestamp"][sig_ms].tolist(), sl_st[sig_ms].tolist()))
                        agg[cid]["sl_st"].extend([float(sl_maps.get(int(st), 30.0)) for st in tr_st["signal_time"]])

            del ticks_st
            gc.collect()

        del week_cache
        gc.collect()

        yrs = len(weeks) / 52.0
        for f in finalists:
            cid = str(f["candidate_id"])
            rec = agg[cid]
            p_arr = np.asarray(rec["p_base"], dtype=np.float64)
            st_arr = np.asarray(rec["p_st"], dtype=np.float64)
            sl_arr = np.asarray(rec["sl_base"], dtype=np.float64)
            sl_st_arr = np.asarray(rec["sl_st"], dtype=np.float64)
            f[era_key] = compute_account_metrics(p_arr, sym, years=yrs, entry_sl_pips=sl_arr, target_risk_usd=rec["t_risk"], min_lot=rec["min_lot"], max_lot=rec["max_lot"])
            f[f"{era_key}_stress"] = compute_account_metrics(st_arr, sym, years=yrs, entry_sl_pips=sl_st_arr, target_risk_usd=rec["t_risk"], min_lot=rec["min_lot"], max_lot=rec["max_lot"])
            lots_b = np.round(np.clip(rec["t_risk"] / (np.maximum(sl_arr, 5.0) * pip_val), rec["min_lot"], rec["max_lot"]), 2) if len(p_arr) > 0 else np.empty(0)
            lots_s = np.round(np.clip(rec["t_risk"] / (np.maximum(sl_st_arr, 5.0) * pip_val), rec["min_lot"], rec["max_lot"]), 2) if len(st_arr) > 0 else np.empty(0)
            ret_pct = (p_arr * lots_b * pip_val) / 100.0 if len(p_arr) > 0 else np.empty(0)
            st_ret_pct = (st_arr * lots_s * pip_val) / 100.0 if len(st_arr) > 0 else np.empty(0)
            f[f"{era_key}_ts"] = sorted(int(x) for x in rec["ts_base"])
            f[f"{era_key}_tr"] = [[int(tx), round(float(r), 4)] for tx, r in sorted(zip(rec["ex_base"], ret_pct.tolist()))]
            f[f"{era_key}_stress_tr"] = [[int(tx), round(float(r), 4)] for tx, r in sorted(zip(rec["ex_st"], st_ret_pct.tolist()))]

    for f in finalists:
        tier, viab = grade_dual_era_viability(
            f["holdout_15_19"], f["holdout_21_26"], f["holdout_15_19_stress"], f["holdout_21_26_stress"], stage="HOLDOUT"
        )
        f["holdout_tier"] = tier
        f["holdout_viability"] = viab


def run_xrv_miner(
    symbol: str,
    families: Sequence[str] = XRV_FAMILIES,
    input_root: Path = Path("/kaggle/input"),
    out_dir: Path = Path("/kaggle/working"),
    timeframes: Sequence[int] = DEFAULT_TFS,
    target_risk_usd: float = 80.0,
    max_standalone: int = 12,
    max_composites: int = 8,
    workers: int = 4,
    skip_holdout: bool = False,
) -> Dict[str, Any]:
    t0 = time.time()
    sym = str(symbol).strip().upper()
    if sym not in TARGET_5_NEW_FX:
        raise ValueError(f"Unsupported XRV target symbol: {sym}; expected one of {TARGET_5_NEW_FX}")

    accel_type, accel_name = _detect_accelerator()
    in_root = Path(input_root)
    seg_panels = load_live13_discovery_segments(in_root)
    vault_dirs = resolve_fx_vault_dirs(in_root)
    print(f"[XRV VAULT] resolved={len(vault_dirs)}/{len(LIVE_13_FX)} missing={sorted(set(LIVE_13_FX) - set(vault_dirs))}", flush=True)

    ps = float(PIP_SIZES[sym])
    pip_val = float(PIP_VALUES_USD[sym])
    max_sp = float(DEFAULT_SPREAD_LIMITS.get(sym, 3.5))
    comm_p, slip_p = get_friction_pips(sym)

    tfs = sorted(set(int(tf) for tf in timeframes) | {15})
    tf_segments: Dict[int, List[Dict[str, Any]]] = {}
    tf_inds: Dict[int, List[Dict[str, Any]]] = {}
    for tf_min in tfs:
        segs: List[Dict[str, Any]] = []
        inds: List[Dict[str, Any]] = []
        for seg_id in (0, 1, 2, 3):
            ctx = _build_segment_context(seg_panels[seg_id][sym], symbol=sym, tf_min=tf_min, seg_id=seg_id, base_tf=15)
            aligned_c, n_pre = align_live13_peers_to_bars(ctx["bars"], seg_panels[seg_id], tf_min=tf_min, target_symbol=sym)
            feats = compute_xrv_feature_bundle(aligned_c, sym, n_pre=n_pre)
            ind = precompute_xrv_indicators(ctx, feats)
            segs.append(ctx)
            inds.append(ind)
        tf_segments[tf_min] = segs
        tf_inds[tf_min] = inds

    tested_configs = 0
    disc_survivors: List[Dict[str, Any]] = []
    near_misses: List[Dict[str, Any]] = []
    diag_pool: List[Dict[str, Any]] = []

    hope_exits = (
        ("be_ratchet", 1.5, 3.2, 28, -1),
        ("be_ratchet", 2.0, 4.0, 32, -1),
        ("chandelier_22", 1.8, 4.4, 36, -1),
        ("chandelier_15", 1.6, 3.8, 30, -1),
        ("ind_exit", 1.6, 3.6, 32, -1),
        ("fast_cut_ratchet", 1.6, 3.6, 28, -1),
        ("trail_fast_cut", 1.8, 4.2, 32, -1),
        ("tp_stale", 1.8, 3.6, 28, -1),
    )

    fam_list = [str(f).strip().upper() for f in families if str(f).strip()]
    search_tfs = [int(tf) for tf in timeframes]
    for fam in fam_list:
        grid = build_xrv_family_grid(fam)
        fam_hope_pool: List[Dict[str, Any]] = []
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
                    s, sl_a, tp_a, cnt = compute_xrv_signals(fam, ind, params, max_sp)
                    seg_sigs.append((s, sl_a, tp_a))
                    tot_cnt += cnt
                if tot_cnt < 40:
                    continue
                ev = evaluate_ta_candidate(
                    segs, seg_sigs, max_spread=max_sp, rollover_flat=int(params.get("roll_flat", -1)),
                    target_risk_usd=target_risk_usd, min_lot=0.04, max_lot=0.50,
                )
                rec = {
                    "candidate_id": f"{sym}_{fam}_M{tf_min}_{gi:04d}",
                    "symbol": sym,
                    "family": fam,
                    "family_name": XRV_FAMILY_NAMES.get(fam, fam),
                    "tf": int(tf_min),
                    "params": params,
                    "max_spread": max_sp,
                    "sizing_mode": "atr_norm",
                    "target_risk_usd": target_risk_usd,
                    "min_lot": 0.04,
                    "max_lot": 0.50,
                    "disc_tier": ev["tier"],
                    "disc_score": ev["score"],
                    "diag_score": ev["diag_score"],
                    "disc_viability": ev["viability"],
                    "disc_15_19": ev["seg_a"],
                    "disc_21_26": ev["seg_b"],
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
                if (
                    ev["seg_a"]["net"] > 0.0
                    and ev["seg_b"]["net"] > 0.0
                    and min(float(ev["seg_a"]["pf"]), float(ev["seg_b"]["pf"])) >= 1.05
                    and int(ev["combined"]["trades"]) >= 40
                ):
                    fam_hope_pool.append(rec)

        fam_hope_pool.sort(
            key=lambda x: (1 if x["disc_tier"] != "REJECTED" else 0, float(x.get("diag_score", 0.0))),
            reverse=True,
        )
        ri = 0
        for seed_c in fam_hope_pool[:2]:
            tf_i = int(seed_c["tf"])
            segs_h = tf_segments[tf_i]
            inds_h = tf_inds[tf_i]
            for ex_m, sl_m, tp_m, mh, rf in hope_exits:
                ri += 1
                tested_configs += 1
                rp = dict(seed_c["params"])
                rp.update({
                    "exit_mode": ex_m,
                    "sl_m": float(sl_m),
                    "tp_m": float(tp_m),
                    "max_hold": int(mh),
                    "roll_flat": int(rf),
                    "sizing_mode": "atr_norm",
                    "target_risk_usd": target_risk_usd,
                })
                seg_sigs_h = []
                tot_cnt_h = 0
                for ind_h in inds_h:
                    sh, sl_h, tp_h, cnth = compute_xrv_signals(fam, ind_h, rp, max_sp)
                    seg_sigs_h.append((sh, sl_h, tp_h))
                    tot_cnt_h += cnth
                if tot_cnt_h < 38:
                    continue
                ev_h = evaluate_ta_candidate(
                    segs_h, seg_sigs_h, max_spread=max_sp, rollover_flat=int(rf),
                    target_risk_usd=target_risk_usd, min_lot=0.04, max_lot=0.50,
                )
                rec_h = {
                    "candidate_id": f"{sym}_{fam}_M{tf_i}_REF{ri:02d}",
                    "symbol": sym,
                    "family": fam,
                    "family_name": XRV_FAMILY_NAMES.get(fam, fam),
                    "tf": tf_i,
                    "params": rp,
                    "max_spread": max_sp,
                    "sizing_mode": "atr_norm",
                    "target_risk_usd": target_risk_usd,
                    "min_lot": 0.04,
                    "max_lot": 0.50,
                    "disc_tier": ev_h["tier"],
                    "disc_score": ev_h["score"],
                    "diag_score": ev_h["diag_score"],
                    "disc_viability": ev_h["viability"],
                    "disc_15_19": ev_h["seg_a"],
                    "disc_21_26": ev_h["seg_b"],
                    "disc_combined": ev_h["combined"],
                }
                diag_pool.append(rec_h)
                if ev_h["tier"] != "REJECTED":
                    rsh = dict(rec_h)
                    rsh["disc_ts"] = ev_h["trade_ts"]
                    disc_survivors.append(rsh)
                elif ev_h["seg_a"]["net"] > 0.0 and ev_h["seg_b"]["net"] > 0.0:
                    nmh = dict(rec_h)
                    nmh["disc_ts"] = ev_h["trade_ts"]
                    near_misses.append(nmh)

    # 2X / 3X Composites
    overlap_pct = 25.0 if len(disc_survivors) < 8 else 20.0
    max_orth = 20 if len(disc_survivors) < 8 else 14
    comp_pool = sorted(
        disc_survivors if len(disc_survivors) >= 4 else (disc_survivors + near_misses),
        key=lambda x: (1 if x["disc_tier"] != "REJECTED" else 0, float(x.get("disc_score", 0.0)), float(x.get("diag_score", 0.0))),
        reverse=True,
    )
    ortho: List[Dict[str, Any]] = []
    for c in comp_pool:
        if any(_sym_overlap_pct(c.get("disc_ts", []), s.get("disc_ts", [])) >= overlap_pct for s in ortho):
            continue
        ortho.append(c)
        if len(ortho) >= max_orth:
            break

    m15_segs = tf_segments[15]
    pre_by_seg: List[List[Dict[str, Any]]] = [[] for _ in range(4)]
    for seg_i in range(4):
        tf_map = {tf_k: (tf_segments[tf_k][seg_i], tf_inds[tf_k][seg_i]) for tf_k in tfs}
        for sp_c in ortho:
            pre_by_seg[seg_i].append(build_xrv_m15_component_arrays(m15_segs[seg_i], sp_c, max_sp, tf_map))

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

        for trail_flag in (True, False):
            tag = "TR" if trail_flag else "NT"
            found_c: List[Dict[str, Any]] = []
            for idxs in combos:
                specs = [ortho[x] for x in idxs]
                seg_sigs_c = [
                    compute_xrv_composite_m15_signals(
                        m15_segs[seg_i], specs, max_sp, {},
                        precomp_list=[pre_by_seg[seg_i][x] for x in idxs],
                        enable_trail=trail_flag,
                    )
                    for seg_i in range(4)
                ]
                ev_c = evaluate_ta_candidate(
                    m15_segs, seg_sigs_c, max_spread=max_sp, rollover_flat=-1,
                    target_risk_usd=target_risk_usd, min_lot=0.04, max_lot=0.50,
                )
                if int(ev_c["combined"]["trades"]) < 40:
                    continue
                cid_c = f"{sym}_XRVC_{tag}_{len(idxs)}X_" + "_".join(f"{c['family']}M{c['tf']}" for c in specs) + "_" + "".join(f"{x:02d}" for x in idxs)
                c_rec = {
                    "candidate_id": cid_c,
                    "symbol": sym,
                    "family": "XRV_COMP",
                    "family_name": f"XRV_COMPOSITE_{len(idxs)}X_{tag}",
                    "tf": 15,
                    "enable_trail": trail_flag,
                    "components": [{"family": c["family"], "tf": c["tf"], "params": c["params"]} for c in specs],
                    "max_spread": max_sp,
                    "target_risk_usd": target_risk_usd,
                    "min_lot": 0.04,
                    "max_lot": 0.50,
                    "disc_tier": ev_c["tier"],
                    "disc_score": ev_c["score"],
                    "diag_score": ev_c["diag_score"],
                    "disc_viability": ev_c["viability"],
                    "disc_15_19": ev_c["seg_a"],
                    "disc_21_26": ev_c["seg_b"],
                    "disc_combined": ev_c["combined"],
                }
                comp_diag.append(c_rec)
                if ev_c["tier"] == "REJECTED":
                    continue
                found_c.append({**c_rec, "disc_ts": ev_c["trade_ts"]})
            found_c.sort(key=lambda x: x["disc_score"], reverse=True)
            comp_survivors.extend(found_c[:max_composites])

    comp_diag.sort(
        key=lambda x: (1 if x["disc_tier"] != "REJECTED" else 0, float(x.get("disc_score", 0.0)), float(x.get("diag_score", 0.0))),
        reverse=True,
    )
    print(
        f"[XRV {sym} DISC] tested={tested_configs} disc_surv={len(disc_survivors)} "
        f"near_miss={len(near_misses)} comp_surv={len(comp_survivors)}",
        flush=True,
    )

    # Finalist selection + Gate-0 truncation audit
    existing_seeds = _load_existing_seeds_safe(in_root)
    smoke_ticks_map, smoke_panel = synthesize_13pair_test_streams(n_ticks=2400, step_ms=900_000, seed=2026)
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
        ov_ex, _ = max_same_symbol_seed_overlap_pct(sym, ts_c, existing_seeds, tol_ms=15 * 60_000)
        if ov_ex >= 35.0:
            return False
        code_str = render_xrv_strategy(c)
        smoke = smoke_test_xrv_strategy(
            code_str, sym, ticks_map=smoke_ticks_map, peer_m15_panel=smoke_panel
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

    print(f"[XRV {sym} FINALISTS] selected={len(finalists)}", flush=True)

    tf_segments.clear()
    tf_inds.clear()
    seg_panels.clear()
    gc.collect()

    if not skip_holdout and finalists:
        _evaluate_xrv_holdout(sym, finalists, vault_dirs, workers=workers, target_risk_usd=target_risk_usd)

    certified = [f for f in finalists if f.get("holdout_tier") in CERTIFIED_TIERS]
    out_path_dir = Path(out_dir)
    out_path_dir.mkdir(parents=True, exist_ok=True)
    for f in finalists:
        f.pop("disc_ts", None)
        if f.get("holdout_tier") in CERTIFIED_TIERS and "code_str" in f:
            (out_path_dir / f"{f['candidate_id']}.py").write_text(f["code_str"], encoding="utf-8")
        elif not skip_holdout:
            f.pop("code_str", None)
            for tk in ("holdout_15_19_tr", "holdout_21_26_tr", "holdout_15_19_stress_tr", "holdout_21_26_stress_tr"):
                f.pop(tk, None)

    diag_pool.sort(key=lambda x: (1 if x["disc_tier"] != "REJECTED" else 0, float(x["diag_score"])), reverse=True)
    report = {
        "symbol": sym,
        "mode": "cross_rv",
        "accelerator": f"{accel_type}:{accel_name}",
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
    rp = out_path_dir / f"{sym}_cross_rv_report.json"
    rp.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"[DONE XRV {sym}] tested={tested_configs} disc={len(disc_survivors)} "
        f"comp={len(comp_survivors)} cert={len(certified)}/{len(finalists)} elapsed={report['elapsed_s']}s",
        flush=True,
    )
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="13-Live-Pair Cross-FX Relative-Value Miner")
    ap.add_argument("--symbol", required=True, choices=list(TARGET_5_NEW_FX))
    ap.add_argument("--families", default=",".join(XRV_FAMILIES))
    ap.add_argument("--timeframes", default="60,120,180,240")
    ap.add_argument("--input-root", default="/kaggle/input")
    ap.add_argument("--out-dir", default="/kaggle/working")
    ap.add_argument("--target-risk-usd", type=float, default=80.0)
    ap.add_argument("--max-standalone", type=int, default=12)
    ap.add_argument("--max-composites", type=int, default=8)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--skip-holdout", action="store_true")
    args = ap.parse_args()

    fams = [f.strip().upper() for f in args.families.split(",") if f.strip()]
    tfs = [int(t.strip()) for t in args.timeframes.split(",") if t.strip()]
    run_xrv_miner(
        symbol=args.symbol,
        families=fams,
        input_root=Path(args.input_root),
        out_dir=Path(args.out_dir),
        timeframes=tfs,
        target_risk_usd=float(args.target_risk_usd),
        max_standalone=int(args.max_standalone),
        max_composites=int(args.max_composites),
        workers=int(args.workers),
        skip_holdout=bool(args.skip_holdout),
    )


if __name__ == "__main__":
    main()
