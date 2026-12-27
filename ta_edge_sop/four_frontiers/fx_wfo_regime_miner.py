#!/usr/bin/env python3
"""
Method #1: Strictly Causal Rolling Walk-Forward & Regime-Switching FX Miner
==========================================================================
File: `ta_edge_sop/four_frontiers/fx_wfo_regime_miner.py`
Target Universe: `TARGET_5_NEW_FX = ("EURGBP", "EURCHF", "AUDNZD", "GBPNZD", "NZDCHF")`

Design Guarantees:
  1. Dedicated full-timeline M15 cache stored strictly in `/tmp/wfo_m15_cache/<SYM>_wfo_m15.parquet`
     (never touches `TA_DISC_M15_DIR` and never names files `*_disc_m15.parquet`), with
     `week_num = w` (1..261) in `era_2015_2019` and `1000 + w` (1001..1300) in `era_2021_2026`.
  2. Contiguous era isolation: `era_2015_2019` and `era_2021_2026` contexts are built and
     evaluated independently so indicators and rolling windows never bridge the 2019->2021 gap.
  3. Fixed pre-registered canonical catalog (`WFO_CATALOG`: 180 strategies across 18 diverse
     families from `FAMILY_NAMES` + `FXS_FAMILIES`, 5 TFs `(60, 120, 180, 240, 360)`, 2 canonical
     param variants per `(family, tf)` matching exact `build_family_grid` / `build_fxs_family_grid`
     schemas).
  4. Causal Trade Extraction + Strict Exit-Week Lock (`_sim_wfo_bars_with_exit_wk`):
     When scoring any candidate on rolling train window `[t_start - L, t_start)`, trades are
     included ONLY IF `entry_wk >= t_start - L` AND `exit_wk < t_start`, enforced with
     `assert np.all(exit_wk < t_start)`.
  5. Evaluates 8 pre-registered WFO policies + ablations (`WFO_L52_S13_K1_CASH`,
     `WFO_L52_S26_K1_CASH`, `WFO_L78_S13_K1_CASH`, `WFO_L78_S26_K1_CASH`,
     `WFO_L52_S13_K3_CASH`, `WFO_L78_S26_K3_CASH`, `WFO_L78_S26_K1_ALWAYSON`,
     `STATIC_BEST_TRAIN_W1_80`) on:
       - Gate-0 `smoke_test_rendered_strategy(..., sym)` (`0` violations per unique selected item)
       - True raw-tick Dual-Era Holdout (`era_2015_2019 W81..180` + `era_2021_2026 W101..200`)
         via `run_matching_loop` with `WARMUP_PREV_WEEKS=6`, `min_entry_timestamp`,
         `enforce_subsequent_tick=True`, `1.0x` and `1.35x` spread stress
       - Full-Timeline Bar-Sim OOS (`era_2015_2019 W81..261` + `era_2021_2026 W101..300`)
"""
from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import ast
from concurrent.futures import ProcessPoolExecutor
import gc
import json
import math
import multiprocessing as mp
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

try:
    from numba import njit
except ImportError:
    def njit(*args, **kwargs):
        if len(args) == 1 and callable(args[0]) and not kwargs:
            return args[0]
        return lambda fn: fn

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ta_edge_sop.intraday_families_10yr import (  # noqa: E402
    FAMILY_NAMES,
    build_family_grid,
    compute_family_signals,
    precompute_family_indicators,
    render_standalone_strategy,
)
from ta_edge_sop.four_frontiers.new5_fx_specialist_miner import (  # noqa: E402
    FXS_FAMILIES,
    FXS_FAMILY_NAMES,
    build_fxs_family_grid,
    compute_fxs_signals,
    precompute_fxs_indicators,
    render_fxs_strategy,
)
from ta_edge_sop.ta_core import (  # noqa: E402
    CERTIFIED_TIERS,
    DEFAULT_SPREAD_LIMITS,
    _build_segment_context,
    compute_account_metrics,
    grade_dual_era_viability,
    smoke_test_rendered_strategy,
)
from tick_engine.core.causal_bars import build_causal_time_bars  # noqa: E402
from tick_engine.core.config import PIP_SIZES, PIP_VALUES_USD, get_friction_pips  # noqa: E402
from tick_engine.core.dataloader import load_ticks  # noqa: E402
from tick_engine.core.engine import TICK_DTYPE, run_matching_loop  # noqa: E402


TARGET_5_NEW_FX: Tuple[str, ...] = ("EURGBP", "EURCHF", "AUDNZD", "GBPNZD", "NZDCHF")
ALLOWED_SYMBOLS = frozenset(TARGET_5_NEW_FX)

WFO_TFS: Tuple[int, ...] = (60, 120, 180, 240, 360)
WFO_FAMILIES: Tuple[str, ...] = (
    "T01",
    "TA_15",
    "DX_01",
    "PX_01",
    "MR_01",
    "MR_02",
    "UX_02",
    "WX_01",
    "OX_01",
    "SE_08",
    "SE_09",
    "SW_03",
    "SW_04",
    "LX_01",
    "ZX_03",
    "FXS_01",
    "FXS_03",
    "FXS_05",
)

WARMUP_PREV_WEEKS = 6
ERA1_TOTAL_WEEKS = 261
ERA2_TOTAL_WEEKS = 300
ERA1_HOLDOUT_WEEKS: List[int] = list(range(81, 181))
ERA2_HOLDOUT_WEEKS: List[int] = list(range(101, 201))
OVERLAP_MAX_PCT = 35.0
STRESS_SPREAD_MULT = 1.35
STRESS_SLIP_PIPS = 0.35

WFO_POLICIES: Tuple[Dict[str, Any], ...] = (
    {"policy_id": "WFO_L52_S13_K1_CASH", "L": 52, "S": 13, "K": 1, "cash_gate": True, "static": False},
    {"policy_id": "WFO_L52_S26_K1_CASH", "L": 52, "S": 26, "K": 1, "cash_gate": True, "static": False},
    {"policy_id": "WFO_L78_S13_K1_CASH", "L": 78, "S": 13, "K": 1, "cash_gate": True, "static": False},
    {"policy_id": "WFO_L78_S26_K1_CASH", "L": 78, "S": 26, "K": 1, "cash_gate": True, "static": False},
    {"policy_id": "WFO_L52_S13_K3_CASH", "L": 52, "S": 13, "K": 3, "cash_gate": True, "static": False},
    {"policy_id": "WFO_L78_S26_K3_CASH", "L": 78, "S": 26, "K": 3, "cash_gate": True, "static": False},
    {"policy_id": "WFO_L78_S26_K1_ALWAYSON", "L": 78, "S": 26, "K": 1, "cash_gate": False, "static": False},
    {"policy_id": "STATIC_BEST_TRAIN_W1_80", "L": 80, "S": 26, "K": 1, "cash_gate": False, "static": True},
)


# ==============================================================================
# 1. Vault Discovery & Dedicated Chronological M15 Cache (W1..261, W1001..1300)
# ==============================================================================
def _validate_symbol(sym: str) -> str:
    sym_u = str(sym).strip().upper()
    if sym_u not in ALLOWED_SYMBOLS:
        raise ValueError(f"Unsupported symbol {sym_u!r}; allowed symbols: {TARGET_5_NEW_FX}")
    return sym_u


def _safe_load_ticks(pq_path: Path) -> np.ndarray:
    try:
        return load_ticks(pq_path)
    except Exception as exc:
        print(f"[WARN] Skipping corrupt tick file {pq_path}: {exc}", flush=True)
        return np.empty(0, dtype=TICK_DTYPE)


def _find_week_file(era_dir: Path, w: int) -> Optional[Path]:
    for pat in (f"week_{w:03d}.parquet", f"week_{w:04d}.parquet", f"week_{w:02d}.parquet", f"week_{w}.parquet"):
        p = era_dir / pat
        if p.is_file():
            return p
    return None


def _infer_fx_symbol_from_dir(sym_dir: Path) -> Optional[str]:
    name_u = sym_dir.name.upper()
    if name_u in ALLOWED_SYMBOLS:
        return name_u
    tail = name_u.split("-")[-1]
    if tail in ALLOWED_SYMBOLS:
        return tail
    sp_json = sym_dir / "split_10yr_100_100.json"
    if sp_json.is_file():
        try:
            data = json.loads(sp_json.read_text(encoding="utf-8"))
            cand = str(data.get("symbol", "")).strip().upper()
            if cand in ALLOWED_SYMBOLS:
                return cand
        except Exception:
            pass
    return None


def resolve_wfo_vault_dirs(input_root: Path = Path("/kaggle/input")) -> Dict[str, Path]:
    """Resolves `era_2015_2019` + `era_2021_2026` raw tick dirs for `TARGET_5_NEW_FX`."""
    found: Dict[str, Path] = {}
    search_roots: List[Path] = []
    env_dir = os.environ.get("TRD_10YR_VAULT_DIR", "").strip()
    if env_dir:
        search_roots.append(Path(env_dir))
    for cand_r in (Path("/tmp/ticks_10yr"), Path(input_root), Path("/kaggle/input")):
        if cand_r not in search_roots:
            search_roots.append(cand_r)

    for base in search_roots:
        if not base.exists():
            continue
        for sym in TARGET_5_NEW_FX:
            if sym in found:
                continue
            direct = base / sym
            if (direct / "era_2015_2019").exists() and (direct / "era_2021_2026").exists():
                found[sym] = direct
        for dirpath, dirnames, _filenames in os.walk(base, followlinks=True):
            if "era_2015_2019" in dirnames and "era_2021_2026" in dirnames:
                sym_dir = Path(dirpath)
                sym = _infer_fx_symbol_from_dir(sym_dir)
                if sym and sym not in found:
                    found[sym] = sym_dir
    return found


def _wfo_cache_dir() -> Path:
    """Returns `/tmp/wfo_m15_cache` on POSIX or `<tempdir>/wfo_m15_cache` on Windows."""
    base = Path("/tmp") if Path("/tmp").exists() else Path(tempfile.gettempdir())
    return base / "wfo_m15_cache"


def _build_week_m15_task(args: Tuple[str, float, int]) -> Optional[pd.DataFrame]:
    pq_str, ps, stored_wk = args
    ticks = _safe_load_ticks(Path(pq_str))
    if len(ticks) == 0:
        return None
    bars = build_causal_time_bars(ticks, timeframe_min=15, pip_size=ps)
    if bars.empty:
        return None
    bars["week_num"] = np.int16(stored_wk)
    return bars


def ensure_wfo_m15_cache(
    sym: str,
    sym_dir: Path,
    workers: int = 4,
    force_rebuild: bool = False,
) -> Path:
    """
    Builds or reuses `<tmp>/wfo_m15_cache/<SYM>_wfo_m15.parquet` containing chronological
    M15 bars across `era_2015_2019` (week_num 1..261) and `era_2021_2026` (1001..1300).
    Never writes into `TA_DISC_M15_DIR` and never uses `*_disc_m15.parquet`.
    """
    sym_u = _validate_symbol(sym)
    cache_dir = _wfo_cache_dir()
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_pq = cache_dir / f"{sym_u}_wfo_m15.parquet"

    if out_pq.exists() and not force_rebuild:
        try:
            chk = pd.read_parquet(out_pq, columns=["week_num"])
            wks = chk["week_num"].to_numpy(np.int32)
            if np.any((wks >= 1) & (wks <= 261)) and np.any((wks >= 1001) & (wks <= 1300)):
                return out_pq
        except Exception:
            pass

    ps = float(PIP_SIZES[sym_u])
    tasks: List[Tuple[str, float, int]] = []
    era15 = sym_dir / "era_2015_2019"
    for w in range(1, ERA1_TOTAL_WEEKS + 1):
        wp = _find_week_file(era15, w)
        if wp is not None:
            tasks.append((str(wp), ps, w))
    era21 = sym_dir / "era_2021_2026"
    for w in range(1, ERA2_TOTAL_WEEKS + 1):
        wp = _find_week_file(era21, w)
        if wp is not None:
            tasks.append((str(wp), ps, 1000 + w))

    if not tasks:
        raise FileNotFoundError(f"No raw week parquet files found under {sym_dir}")

    parts: List[pd.DataFrame] = []
    if int(workers) <= 1:
        for t in tasks:
            res = _build_week_m15_task(t)
            if res is not None and not res.empty:
                parts.append(res)
    else:
        with ProcessPoolExecutor(
            max_workers=min(max(1, int(workers)), 8),
            mp_context=mp.get_context("spawn"),
        ) as pool:
            for res in pool.map(_build_week_m15_task, tasks, chunksize=8):
                if res is not None and not res.empty:
                    parts.append(res)

    if not parts:
        raise RuntimeError(f"Failed to build chronological WFO M15 cache for {sym_u}")

    full = pd.concat(parts).sort_index()
    full = full[~full.index.duplicated(keep="first")]
    tmp_pq = out_pq.with_suffix(".parquet.tmp")
    full.to_parquet(tmp_pq)
    tmp_pq.replace(out_pq)
    return out_pq


def load_wfo_era_contexts(
    sym: str,
    cache_pq: Path,
    timeframes: Sequence[int] = WFO_TFS,
) -> Dict[str, Dict[int, Dict[str, Any]]]:
    """
    Loads `<SYM>_wfo_m15.parquet` and builds strictly isolated era contexts:
      - `era1`: `week_num <= 261` (`era_2015_2019`)
      - `era2`: `week_num >= 1001` (`era_2021_2026`)
    """
    sym_u = _validate_symbol(sym)
    df = pd.read_parquet(cache_pq)
    if not isinstance(df.index, pd.DatetimeIndex):
        if "close_time_ms" in df.columns:
            df.index = pd.to_datetime(df["close_time_ms"], unit="ms")
        else:
            df.index = pd.to_datetime(df.index)
    df.index = df.index.as_unit("ms")
    df = df.sort_index()
    if "week_num" not in df.columns:
        raise ValueError(f"Missing 'week_num' column in {cache_pq}")

    wk = df["week_num"].to_numpy(np.int32)
    era1_df = df[wk <= 261].copy()
    era2_df = df[wk >= 1001].copy()
    if era1_df.empty or era2_df.empty:
        raise ValueError(f"Incomplete dual-era M15 data in {cache_pq}: era1={len(era1_df)} era2={len(era2_df)}")

    out: Dict[str, Dict[int, Dict[str, Any]]] = {"era1": {}, "era2": {}}
    for tf_min in sorted({int(t) for t in timeframes}):
        out["era1"][tf_min] = _build_segment_context(era1_df, sym_u, tf_min, seg_id=0, base_tf=15)
        out["era2"][tf_min] = _build_segment_context(era2_df, sym_u, tf_min, seg_id=1, base_tf=15)
    return out


# ==============================================================================
# 2. Pre-Registered Canonical WFO Catalog (`WFO_CATALOG`, 180 Strategies)
# ==============================================================================
_VARIANT_SELECTORS: Dict[str, Tuple[Callable[[Dict[str, Any]], bool], Callable[[Dict[str, Any]], bool]]] = {
    "T01": (
        lambda x: x["sw"] == 8 and x["wick"] == 0.45 and x["vr"] == 1.1 and x["sess"] == "all_clean" and x["exit_mode"] == "be_ratchet" and x["sl_m"] == 1.4,
        lambda x: x["sw"] == 16 and x["wick"] == 0.45 and x["vr"] == 1.1 and x["sess"] == "london_ny" and x["exit_mode"] == "ind_exit" and x["sl_m"] == 1.4,
    ),
    "TA_15": (
        lambda x: x["sp_p"] == 7 and x["mult"] == 1.8 and x["adx_min"] == 14.0 and x["exit_mode"] == "be_ratchet" and x["sl_m"] == 1.5,
        lambda x: x["sp_p"] == 10 and x["mult"] == 2.4 and x["adx_min"] == 22.0 and x["exit_mode"] == "ind_exit" and x["sl_m"] == 1.5,
    ),
    "DX_01": (
        lambda x: x["hma_p"] == 16 and x["chop_th"] == 50.0 and x["sess"] == "all_clean" and x["exit_mode"] == "chandelier_22",
        lambda x: x["hma_p"] == 25 and x["chop_th"] == 56.0 and x["sess"] == "lon_ny" and x["exit_mode"] == "be_ratchet",
    ),
    "PX_01": (
        lambda x: x["vi_p"] == 14 and x["chop_th"] == 42.0 and x["sess"] == "all_clean" and x["exit_mode"] == "chandelier_22",
        lambda x: x["vi_p"] == 21 and x["chop_th"] == 50.0 and x["sess"] == "lon_ny" and x["exit_mode"] == "be_ratchet",
    ),
    "MR_01": (
        lambda x: x["z_len"] == 24 and x["z_th"] == 1.55 and x["er_max"] == 0.32 and x["guard"] == "h4_guard" and x["exit_mode"] == "ind_exit" and x["roll_flat"] == -1,
        lambda x: x["z_len"] == 48 and x["z_th"] == 1.95 and x["er_max"] == 0.42 and x["guard"] == "none" and x["exit_mode"] == "be_ratchet" and x["roll_flat"] == -1,
    ),
    "MR_02": (
        lambda x: x["mode"] == "kc_fade" and x["kc_k"] == 1.65 and x["adx_max"] == 28.0 and x["exit_mode"] == "ind_exit" and x["roll_flat"] == -1,
        lambda x: x["mode"] == "stoch_pullback" and x["kc_k"] == 2.05 and x["adx_max"] == 38.0 and x["exit_mode"] == "be_ratchet" and x["roll_flat"] == 0,
    ),
    "UX_02": (
        lambda x: x["trix_p"] == 7 and x["cross_mode"] == "sig" and x["roc_th"] == 0.06 and x["exit_mode"] == "chandelier_22",
        lambda x: x["trix_p"] == 10 and x["cross_mode"] == "zero" and x["roc_th"] == 0.16 and x["exit_mode"] == "be_ratchet",
    ),
    "WX_01": (
        lambda x: x["band_k"] == 0.80 and x["ibs_th"] == 0.52 and x["sess"] == "all_clean" and x["exit_mode"] == "ind_exit",
        lambda x: x["band_k"] == 1.25 and x["ibs_th"] == 0.60 and x["sess"] == "lon_ny" and x["exit_mode"] == "be_ratchet",
    ),
    "OX_01": (
        lambda x: x["z_len"] == 20 and x["z_th"] == 1.45 and x["adx_max"] == 30.0 and x["exit_mode"] == "be_ratchet",
        lambda x: x["z_len"] == 36 and x["z_th"] == 1.75 and x["adx_max"] == 38.0 and x["exit_mode"] == "chandelier_22",
    ),
    "SE_08": (
        lambda x: x["mode"] == "ext_fade" and x["ext_th"] == 1.8 and x["exit_mode"] == "be_ratchet" and x["sl_m"] == 1.4,
        lambda x: x["mode"] == "break_follow" and x["ext_th"] == 1.8 and x["exit_mode"] == "tp_time" and x["sl_m"] == 1.4,
    ),
    "SE_09": (
        lambda x: x["mode"] == "midweek_fade" and x["ext_th"] == 2.2 and x["exit_mode"] == "be_ratchet" and x["sl_m"] == 1.5,
        lambda x: x["mode"] == "mon_tue_break" and x["ext_th"] == 2.2 and x["exit_mode"] == "chandelier_15" and x["sl_m"] == 1.5,
    ),
    "SW_03": (
        lambda x: x["z_len"] == 40 and x["z_th"] == 1.75 and x["adx_max"] == 26.0 and x["exit_mode"] == "ind_exit" and x["sl_m"] == 1.6,
        lambda x: x["z_len"] == 72 and x["z_th"] == 2.20 and x["adx_max"] == 34.0 and x["exit_mode"] == "be_ratchet" and x["sl_m"] == 2.0,
    ),
    "SW_04": (
        lambda x: x["comp_th"] == 0.80 and x["don_p"] == 20 and x["adx_min"] == 14.0 and x["exit_mode"] == "chandelier_22" and x["sl_m"] == 1.6,
        lambda x: x["comp_th"] == 0.92 and x["don_p"] == 36 and x["adx_min"] == 20.0 and x["exit_mode"] == "be_ratchet" and x["sl_m"] == 2.1,
    ),
    "LX_01": (
        lambda x: x["don_p"] == 12 and x["pb_k"] == 0.25 and x["window"] == 4 and x["sess"] == "all_clean" and x["exit_mode"] == "chandelier_22",
        lambda x: x["don_p"] == 20 and x["pb_k"] == 0.45 and x["window"] == 6 and x["sess"] == "lon_ny" and x["exit_mode"] == "be_ratchet",
    ),
    "ZX_03": (
        lambda x: x["ao_mode"] == "saucer" and x["window"] == 3 and x["sess"] == "all_clean" and x["exit_mode"] == "trail_fast_cut",
        lambda x: x["ao_mode"] == "zero_cross" and x["window"] == 5 and x["sess"] == "lon_ny" and x["exit_mode"] == "chandelier_22",
    ),
    "FXS_01": (
        lambda x: x["z_w"] == 20 and x["z_th"] == 1.75 and x["sess"] == "all_clean" and x["dir_mode"] == "both" and x["exit_mode"] == "be_ratchet",
        lambda x: x["z_w"] == 34 and x["z_th"] == 2.15 and x["sess"] == "lon_ny" and x["dir_mode"] == "both" and x["exit_mode"] == "ind_exit",
    ),
    "FXS_03": (
        lambda x: x["mode"] == "fade_ext" and x["anchor"] == "prev_day" and x["ext_k"] == 0.25 and x["sess"] == "all_clean" and x["dir_mode"] == "both" and x["exit_mode"] == "ind_exit",
        lambda x: x["mode"] == "fade_ext" and x["anchor"] == "prev5_day" and x["ext_k"] == 0.55 and x["sess"] == "lon_ny" and x["dir_mode"] == "both" and x["exit_mode"] == "be_ratchet",
    ),
    "FXS_05": (
        lambda x: x["z_w"] == 20 and x["z_th"] == 1.7 and x["er_mr"] == 0.24 and x["er_tr"] == 0.35 and x["sess"] == "all_clean" and x["exit_mode"] == "be_ratchet",
        lambda x: x["z_w"] == 34 and x["z_th"] == 2.1 and x["er_mr"] == 0.32 and x["er_tr"] == 0.44 and x["sess"] == "lon_ny" and x["exit_mode"] == "chandelier_22",
    ),
}


def build_wfo_catalog(target_risk_usd: float = 95.0) -> List[Dict[str, Any]]:
    """
    Constructs the deterministic pre-registered 180-strategy `WFO_CATALOG` across
    18 diverse families x 5 TFs `(60, 120, 180, 240, 360)` x 2 canonical variants,
    verifying exact schema membership in `build_family_grid` / `build_fxs_family_grid`.
    """
    fxs_set = set(FXS_FAMILIES)
    catalog: List[Dict[str, Any]] = []
    idx = 0
    for fam in WFO_FAMILIES:
        is_fxs = fam in fxs_set
        grid = build_fxs_family_grid(fam) if is_fxs else build_family_grid(fam)
        if not grid:
            raise ValueError(f"Empty grid for catalog family {fam}")
        fam_name = FXS_FAMILY_NAMES[fam] if is_fxs else FAMILY_NAMES[fam]
        preds = _VARIANT_SELECTORS[fam]
        variants: List[Dict[str, Any]] = []
        for vi, pred in enumerate(preds):
            matched = [row for row in grid if pred(row)]
            if not matched:
                raise ValueError(f"No grid match for {fam} variant V{vi}")
            base_p = dict(matched[0])
            assert base_p in grid, f"Schema mismatch for {fam} V{vi}"
            variants.append(base_p)

        for tf_min in WFO_TFS:
            for vi, base_p in enumerate(variants):
                params = {
                    **base_p,
                    "sizing_mode": "atr_norm",
                    "target_risk_usd": float(target_risk_usd),
                }
                catalog.append({
                    "catalog_idx": idx,
                    "catalog_id": f"{fam}_M{tf_min}_V{vi}",
                    "family": fam,
                    "family_name": fam_name,
                    "is_fxs": is_fxs,
                    "tf": int(tf_min),
                    "variant": int(vi),
                    "base_params": dict(base_p),
                    "params": params,
                    "roll_flat": int(base_p.get("roll_flat", 0)),
                })
                idx += 1
    return catalog


def render_catalog_strategy(
    item: Dict[str, Any],
    sym: str,
    max_spread: float,
    target_risk_usd: float,
    min_lot: float = 0.04,
    max_lot: float = 0.50,
) -> str:
    """Renders standalone strategy code for any catalog item via canonical renderers."""
    sym_u = _validate_symbol(sym)
    cand = {
        "candidate_id": f"{sym_u}_{item['catalog_id']}",
        "symbol": sym_u,
        "family": item["family"],
        "tf": int(item["tf"]),
        "params": dict(item["params"]),
        "max_spread": float(max_spread),
        "target_risk_usd": float(target_risk_usd),
        "min_lot": float(min_lot),
        "max_lot": float(max_lot),
    }
    if item["is_fxs"]:
        return render_fxs_strategy(cand)
    return render_standalone_strategy(cand)


def compute_catalog_signals(
    item: Dict[str, Any],
    ind: Dict[str, Any],
    max_sp: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Executes signal generation for either `FAMILY_NAMES` or `FXS_FAMILIES` items."""
    if item["is_fxs"]:
        return compute_fxs_signals(item["family"], ind, item["params"], max_sp)
    return compute_family_signals(item["family"], ind, item["params"], max_sp)


# ==============================================================================
# 3. Causal Bar Simulator With Exit-Week Lock & Rolling WFO Scoring
# ==============================================================================
@njit(cache=True)
def _sim_wfo_bars_with_exit_wk(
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
    cm: np.ndarray,
    ps: float,
    comm_pips: float,
    slip_pips: float,
    max_spread: float,
    spread_mult: float,
    rollover_flat: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Mirrors `ta_core._sim_segment_bars_with_sl` and records exact `entry_wk`, `exit_wk`,
    `entry_ts`, and `sl_pips` per trade so WFO scoring can enforce `exit_wk < t_start`.
    """
    n = len(bc)
    max_tr = n // 2 + 2
    out_p = np.empty(max_tr, dtype=np.float64)
    out_ewk = np.empty(max_tr, dtype=np.int32)
    out_xwk = np.empty(max_tr, dtype=np.int32)
    out_ets = np.empty(max_tr, dtype=np.int64)
    out_sl = np.empty(max_tr, dtype=np.float64)
    nt = 0

    pos = 0
    ent_px = 0.0
    sl_px = 0.0
    tp_px = 0.0
    tr_ewk = 0
    tr_ets = 0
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
                tr_ewk = int(wks[i])
                tr_ets = int(cm[i])
                tr_sl = pend_sl
            pend_dir = 0

        if pos == 1:
            if sl_px > 0.0 and bl_i <= sl_px:
                ex_px = bo_i if bo_i < sl_px else sl_px
                out_p[nt] = ((ex_px - ent_px) / ps) - comm_pips
                out_ewk[nt], out_xwk[nt], out_ets[nt], out_sl[nt] = tr_ewk, int(wks[i]), tr_ets, tr_sl
                nt += 1
                pos = 0
            elif tp_px > 0.0 and bh_i >= tp_px:
                out_p[nt] = ((tp_px - ent_px) / ps) - comm_pips
                out_ewk[nt], out_xwk[nt], out_ets[nt], out_sl[nt] = tr_ewk, int(wks[i]), tr_ets, tr_sl
                nt += 1
                pos = 0
        elif pos == -1:
            if sl_px > 0.0 and ah_i >= sl_px:
                ex_px = ao_i if ao_i > sl_px else sl_px
                out_p[nt] = ((ent_px - ex_px) / ps) - comm_pips
                out_ewk[nt], out_xwk[nt], out_ets[nt], out_sl[nt] = tr_ewk, int(wks[i]), tr_ets, tr_sl
                nt += 1
                pos = 0
            elif tp_px > 0.0 and al_i <= tp_px:
                out_p[nt] = ((ent_px - tp_px) / ps) - comm_pips
                out_ewk[nt], out_xwk[nt], out_ets[nt], out_sl[nt] = tr_ewk, int(wks[i]), tr_ets, tr_sl
                nt += 1
                pos = 0

        if pos != 0 and ((rollover_flat >= 0 and week_end[i] == 1) or (rollover_flat == 1 and c_hr[i] >= 20)):
            ex_px = bc_i if pos == 1 else ac_i
            pips = ((ex_px - ent_px) / ps if pos == 1 else (ent_px - ex_px) / ps) - comm_pips
            out_p[nt] = pips
            out_ewk[nt], out_xwk[nt], out_ets[nt], out_sl[nt] = tr_ewk, int(wks[i]), tr_ets, tr_sl
            nt += 1
            pos = 0

        s = sigs[i]
        if s != 0 and i < n - 1:
            if pos != 0:
                if s == 2 or s == -pos:
                    ex_px = bc_i if pos == 1 else ac_i
                    pips = ((ex_px - ent_px) / ps if pos == 1 else (ent_px - ex_px) / ps) - comm_pips
                    out_p[nt] = pips
                    out_ewk[nt], out_xwk[nt], out_ets[nt], out_sl[nt] = tr_ewk, int(wks[i]), tr_ets, tr_sl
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
        out_ewk[nt], out_xwk[nt], out_ets[nt], out_sl[nt] = tr_ewk, int(wks[n - 1]), tr_ets, tr_sl
        nt += 1

    return out_p[:nt], out_ewk[:nt], out_xwk[:nt], out_ets[:nt], out_sl[:nt]


def _sym_overlap_pct(ts_a: Sequence[int], ts_b: Sequence[int], tol_ms: int = 15 * 60_000) -> float:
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


def _extract_catalog_ledgers(
    sym: str,
    catalog: List[Dict[str, Any]],
    era_ctxs: Dict[str, Dict[int, Dict[str, Any]]],
    max_sp: float,
    comm_p: float,
    slip_p: float,
) -> Dict[str, Dict[str, Dict[str, np.ndarray]]]:
    """
    Extracts causal trade ledgers (`1.0x` and `1.30x`) for every catalog item across
    contiguous Era 1 (`era1`) and Era 2 (`era2`).
    """
    ps = float(PIP_SIZES[_validate_symbol(sym)])
    ledgers: Dict[str, Dict[str, Dict[str, np.ndarray]]] = {"era1": {}, "era2": {}}

    for era_key in ("era1", "era2"):
        ind_cache: Dict[Tuple[int, str], Dict[str, Any]] = {}
        fxs_ind_cache: Dict[int, Dict[str, Any]] = {}

        for tf_min in WFO_TFS:
            ctx = era_ctxs[era_key][tf_min]
            fxs_ind_cache[tf_min] = precompute_fxs_indicators(ctx)
            for fam in WFO_FAMILIES:
                if fam not in FXS_FAMILIES:
                    ind_cache[(tf_min, fam)] = precompute_family_indicators(fam, ctx)

        for item in catalog:
            tf_min = int(item["tf"])
            ctx = era_ctxs[era_key][tf_min]
            ind = fxs_ind_cache[tf_min] if item["is_fxs"] else ind_cache[(tf_min, item["family"])]
            sigs, sl_a, tp_a, _ = compute_catalog_signals(item, ind, max_sp)
            roll_flat = int(item["roll_flat"])

            p_b, ewk_b, xwk_b, ets_b, sl_b = _sim_wfo_bars_with_exit_wk(
                sigs, sl_a, tp_a,
                ctx["bo"], ctx["bh"], ctx["bl"], ctx["bc"],
                ctx["ao"], ctx["ah"], ctx["al"], ctx["ac"],
                ctx["sp"], ctx["c_hr"], ctx["week_end"], ctx["wks"], ctx["cm"],
                ps, comm_p, slip_p, max_sp, 1.0, roll_flat,
            )
            p_s, ewk_s, xwk_s, ets_s, sl_s = _sim_wfo_bars_with_exit_wk(
                sigs, sl_a, tp_a,
                ctx["bo"], ctx["bh"], ctx["bl"], ctx["bc"],
                ctx["ao"], ctx["ah"], ctx["al"], ctx["ac"],
                ctx["sp"], ctx["c_hr"], ctx["week_end"], ctx["wks"], ctx["cm"],
                ps, comm_p, STRESS_SLIP_PIPS, max_sp * 1.30, 1.30, roll_flat,
            )
            ledgers[era_key][item["catalog_id"]] = {
                "pips_base": p_b,
                "ewk_base": ewk_b,
                "xwk_base": xwk_b,
                "ets_base": ets_b,
                "sl_base": sl_b,
                "pips_st": p_s,
                "ewk_st": ewk_s,
                "xwk_st": xwk_s,
                "ets_st": ets_s,
                "sl_st": sl_s,
            }
    return ledgers


def _score_wfo_window(
    ledger: Dict[str, np.ndarray],
    sym: str,
    train_start_wk: int,
    t_start: int,
    lookback_weeks: int,
    target_risk_usd: float,
    min_trades: int,
    min_lot: float = 0.04,
    max_lot: float = 0.50,
) -> Dict[str, Any]:
    """
    Scores a single catalog strategy strictly on closed trades in `[t_start - L, t_start)`.
    CRITICAL INVARIANT: Include a trade ONLY IF `entry_wk >= train_start_wk` AND `exit_wk < t_start`.
    """
    ewk_b = ledger["ewk_base"]
    xwk_b = ledger["xwk_base"]
    m_b = (ewk_b >= int(train_start_wk)) & (xwk_b < int(t_start))
    assert np.all(xwk_b[m_b] < int(t_start)), f"Causal leak in base window t_start={t_start}"
    assert np.all(ewk_b[m_b] >= int(train_start_wk))

    ewk_s = ledger["ewk_st"]
    xwk_s = ledger["xwk_st"]
    m_s = (ewk_s >= int(train_start_wk)) & (xwk_s < int(t_start))
    assert np.all(xwk_s[m_s] < int(t_start)), f"Causal leak in stress window t_start={t_start}"
    assert np.all(ewk_s[m_s] >= int(train_start_wk))

    yrs = max(float(lookback_weeks) / 52.0, 0.1)
    m_base = compute_account_metrics(
        ledger["pips_base"][m_b],
        sym,
        years=yrs,
        entry_sl_pips=ledger["sl_base"][m_b],
        target_risk_usd=float(target_risk_usd),
        min_lot=float(min_lot),
        max_lot=float(max_lot),
    )
    m_st = compute_account_metrics(
        ledger["pips_st"][m_s],
        sym,
        years=yrs,
        entry_sl_pips=ledger["sl_st"][m_s],
        target_risk_usd=float(target_risk_usd),
        min_lot=float(min_lot),
        max_lot=float(max_lot),
    )

    passed_gate = bool(
        int(m_base["trades"]) >= int(min_trades)
        and float(m_base["pf"]) >= 1.15
        and float(m_st["net"]) > 0.0
        and float(m_base["ann_return_pct"]) >= 2.0
    )
    cal_c = min(float(m_base["calmar"]), 5.0)
    ann_r = float(m_base["ann_return_pct"])
    t_eff = max(float(m_base["t"]), 0.5)
    raw_score = cal_c * ann_r * math.sqrt(t_eff)
    return {
        "passed_gate": passed_gate,
        "score": float(raw_score),
        "metrics_base": m_base,
        "metrics_stress": m_st,
        "entry_ts": ledger["ets_base"][m_b].tolist(),
    }


def _select_step_components(
    sym: str,
    catalog: List[Dict[str, Any]],
    era_ledgers: Dict[str, Dict[str, np.ndarray]],
    train_start_wk: int,
    t_start: int,
    lookback_weeks: int,
    policy: Dict[str, Any],
    target_risk_usd: float,
) -> Tuple[List[Dict[str, Any]], bool]:
    """
    Selects `0..K` catalog components for `[t_start, t_start + S)` using only closed trades
    in `[t_start - L, t_start)`. Returns `(selected_items_with_scores, is_cash)`.
    """
    k_cap = int(policy["K"])
    cash_gate = bool(policy["cash_gate"])
    min_tr = 8 if int(lookback_weeks) <= 52 else 10
    comp_risk = float(target_risk_usd) / float(k_cap)
    comp_min_lot = 0.01 if k_cap > 1 else 0.04

    scored: List[Dict[str, Any]] = []
    for item in catalog:
        cid = item["catalog_id"]
        res = _score_wfo_window(
            era_ledgers[cid],
            sym,
            train_start_wk=train_start_wk,
            t_start=t_start,
            lookback_weeks=lookback_weeks,
            target_risk_usd=comp_risk if k_cap == 1 else target_risk_usd,
            min_trades=min_tr,
            min_lot=0.04 if k_cap == 1 else comp_min_lot,
            max_lot=0.50,
        )
        scored.append({
            "catalog_idx": int(item["catalog_idx"]),
            "catalog_id": cid,
            "family": item["family"],
            "tf": int(item["tf"]),
            **res,
        })

    if cash_gate:
        pool = [s for s in scored if s["passed_gate"]]
        if not pool:
            return [], True
        pool.sort(
            key=lambda s: (
                float(s["score"]),
                float(s["metrics_base"]["ann_return_pct"]),
                float(s["metrics_base"]["pf"]),
                -int(s["catalog_idx"]),
            ),
            reverse=True,
        )
    else:
        pool = [s for s in scored if int(s["metrics_base"]["trades"]) >= min_tr]
        if not pool:
            pool = [s for s in scored if int(s["metrics_base"]["trades"]) >= 5]
        if not pool:
            pool = [s for s in scored if int(s["metrics_base"]["trades"]) >= 1]
        if not pool:
            return [], True
        pool.sort(
            key=lambda s: (
                1 if s["passed_gate"] else 0,
                1 if float(s["score"]) > 0.0 else 0,
                float(s["score"]),
                float(s["metrics_base"]["ann_return_pct"]),
                float(s["metrics_base"]["pf"]),
                -int(s["catalog_idx"]),
            ),
            reverse=True,
        )

    if k_cap == 1:
        return [pool[0]], False

    selected: List[Dict[str, Any]] = []
    for cand in pool:
        if any(_sym_overlap_pct(cand["entry_ts"], prev["entry_ts"]) >= OVERLAP_MAX_PCT for prev in selected):
            continue
        selected.append(cand)
        if len(selected) >= k_cap:
            break
    if not selected:
        return [], True
    return selected, False


def _collect_bar_oos_trades(
    era_ledgers: Dict[str, Dict[str, np.ndarray]],
    selected_ids: Sequence[str],
    c_start: int,
    c_end: int,
    is_stress: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extracts bar-sim OOS trades entering within `[c_start, c_end]`."""
    p_key = "pips_st" if is_stress else "pips_base"
    ewk_key = "ewk_st" if is_stress else "ewk_base"
    ets_key = "ets_st" if is_stress else "ets_base"
    sl_key = "sl_st" if is_stress else "sl_base"

    p_parts, ts_parts, sl_parts = [], [], []
    for cid in selected_ids:
        lg = era_ledgers[cid]
        m = (lg[ewk_key] >= int(c_start)) & (lg[ewk_key] <= int(c_end))
        if np.any(m):
            p_parts.append(lg[p_key][m])
            ts_parts.append(lg[ets_key][m])
            sl_parts.append(lg[sl_key][m])
    if not p_parts:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)
    p_all = np.concatenate(p_parts)
    ts_all = np.concatenate(ts_parts)
    sl_all = np.concatenate(sl_parts)
    order = np.argsort(ts_all, kind="mergesort")
    return p_all[order], ts_all[order], sl_all[order]


def _run_policy_schedule(
    sym: str,
    catalog: List[Dict[str, Any]],
    ledgers: Dict[str, Dict[str, Dict[str, np.ndarray]]],
    policy: Dict[str, Any],
    target_risk_usd: float,
) -> Dict[str, Any]:
    """
    Runs a WFO policy across:
      1) Holdout schedule (`era1 W81..180` + `era2 W1101..1200`)
      2) Full-Timeline Bar-Sim OOS (`era1 W81..261` + `era2 W1101..1300`)
    """
    stride = int(policy["S"])
    k_cap = int(policy["K"])
    is_static = bool(policy["static"])
    comp_risk = float(target_risk_usd) / float(k_cap)
    comp_min_lot = 0.01 if k_cap > 1 else 0.04

    holdout_chunks: Dict[str, List[Dict[str, Any]]] = {"era1": [], "era2": []}
    full_oos_era_metrics: Dict[str, Dict[str, Any]] = {}
    step_log: List[Dict[str, Any]] = []
    active_steps = 0
    cash_steps = 0
    holdout_active_steps = 0
    holdout_cash_steps = 0

    era_configs = (
        ("era1", 81, 180, 261, 1, 80),
        ("era2", 1101, 1200, 1300, 1001, 100),
    )
    for era_key, ho_start, ho_end, oos_end, era_min_wk, static_lb in era_configs:
        era_lg = ledgers[era_key]
        lb_w = int(static_lb if is_static else policy["L"])
        static_sel: Optional[Tuple[List[Dict[str, Any]], bool]] = None
        if is_static:
            static_sel = _select_step_components(
                sym, catalog, era_lg,
                train_start_wk=era_min_wk,
                t_start=ho_start,
                lookback_weeks=lb_w,
                policy=policy,
                target_risk_usd=target_risk_usd,
            )

        p_oos_b, ts_oos_b, sl_oos_b = [], [], []
        p_oos_s, ts_oos_s, sl_oos_s = [], [], []

        t_cur = ho_start
        while t_cur <= oos_end:
            c_end = min(t_cur + stride - 1, oos_end)
            if is_static and static_sel is not None:
                sel_items, is_cash = static_sel
                tr_start = era_min_wk
            else:
                tr_start = max(era_min_wk, t_cur - lb_w)
                sel_items, is_cash = _select_step_components(
                    sym, catalog, era_lg,
                    train_start_wk=tr_start,
                    t_start=t_cur,
                    lookback_weeks=t_cur - tr_start,
                    policy=policy,
                    target_risk_usd=target_risk_usd,
                )

            if is_cash:
                cash_steps += 1
            else:
                active_steps += 1

            sel_ids = [s["catalog_id"] for s in sel_items]
            step_rec = {
                "era": era_key,
                "t_start": int(t_cur),
                "chunk_end": int(c_end),
                "train_start": int(tr_start),
                "in_holdout": bool(t_cur <= ho_end),
                "is_cash": bool(is_cash),
                "selected_ids": sel_ids,
                "train_scores": [round(float(s["score"]), 3) for s in sel_items],
                "train_pf": [float(s["metrics_base"]["pf"]) for s in sel_items],
                "train_trades": [int(s["metrics_base"]["trades"]) for s in sel_items],
                "train_ann_pct": [float(s["metrics_base"]["ann_return_pct"]) for s in sel_items],
            }
            step_log.append(step_rec)

            if t_cur <= ho_end:
                ho_chunk_end = min(c_end, ho_end)
                raw_weeks = (
                    list(range(t_cur, ho_chunk_end + 1))
                    if era_key == "era1"
                    else [w - 1000 for w in range(t_cur, ho_chunk_end + 1)]
                )
                if is_cash:
                    holdout_cash_steps += 1
                else:
                    holdout_active_steps += 1
                holdout_chunks[era_key].append({
                    "t_start": int(t_cur),
                    "raw_weeks": raw_weeks,
                    "is_cash": bool(is_cash),
                    "selected_ids": sel_ids,
                })

            if not is_cash and sel_ids:
                pb, tb, slb = _collect_bar_oos_trades(era_lg, sel_ids, t_cur, c_end, is_stress=False)
                ps_, ts_, sls_ = _collect_bar_oos_trades(era_lg, sel_ids, t_cur, c_end, is_stress=True)
                if len(pb) > 0:
                    p_oos_b.append(pb); ts_oos_b.append(tb); sl_oos_b.append(slb)
                if len(ps_) > 0:
                    p_oos_s.append(ps_); ts_oos_s.append(ts_); sl_oos_s.append(sls_)

            t_cur += stride

        era_yrs = float(oos_end - ho_start + 1) / 52.0
        if p_oos_b:
            pb_arr = np.concatenate(p_oos_b)
            tb_arr = np.concatenate(ts_oos_b)
            slb_arr = np.concatenate(sl_oos_b)
            ord_b = np.argsort(tb_arr, kind="mergesort")
            pb_arr, slb_arr = pb_arr[ord_b], slb_arr[ord_b]
        else:
            pb_arr = np.empty(0, dtype=np.float64)
            slb_arr = np.empty(0, dtype=np.float64)

        if p_oos_s:
            ps_arr = np.concatenate(p_oos_s)
            ts_arr = np.concatenate(ts_oos_s)
            sls_arr = np.concatenate(sl_oos_s)
            ord_s = np.argsort(ts_arr, kind="mergesort")
            ps_arr, sls_arr = ps_arr[ord_s], sls_arr[ord_s]
        else:
            ps_arr = np.empty(0, dtype=np.float64)
            sls_arr = np.empty(0, dtype=np.float64)

        m_b = compute_account_metrics(
            pb_arr, sym, years=era_yrs, entry_sl_pips=slb_arr,
            target_risk_usd=comp_risk, min_lot=comp_min_lot, max_lot=0.50,
        )
        m_s = compute_account_metrics(
            ps_arr, sym, years=era_yrs, entry_sl_pips=sls_arr,
            target_risk_usd=comp_risk, min_lot=comp_min_lot, max_lot=0.50,
        )
        full_oos_era_metrics[era_key] = {"base": m_b, "stress": m_s}

    bar_tier, bar_viab = grade_dual_era_viability(
        full_oos_era_metrics["era1"]["base"],
        full_oos_era_metrics["era2"]["base"],
        full_oos_era_metrics["era1"]["stress"],
        full_oos_era_metrics["era2"]["stress"],
        stage="HOLDOUT",
    )
    return {
        "policy": policy,
        "comp_risk_usd": comp_risk,
        "min_lot": comp_min_lot,
        "max_lot": 0.50,
        "active_steps": active_steps,
        "cash_steps": cash_steps,
        "total_steps": active_steps + cash_steps,
        "holdout_active_steps": holdout_active_steps,
        "holdout_cash_steps": holdout_cash_steps,
        "holdout_chunks": holdout_chunks,
        "full_oos_bar_sim": {
            "era_2015_2019_W81_261": full_oos_era_metrics["era1"]["base"],
            "era_2021_2026_W101_300": full_oos_era_metrics["era2"]["base"],
            "era_2015_2019_stress": full_oos_era_metrics["era1"]["stress"],
            "era_2021_2026_stress": full_oos_era_metrics["era2"]["stress"],
            "tier": bar_tier,
            "viability": bar_viab,
        },
        "step_log": step_log,
    }


# ==============================================================================
# 4. Gate-0 Causality Verification & True Raw-Tick Dual-Era Holdout
# ==============================================================================
def _verify_unique_selected_gate0(
    selected_ids: Sequence[str],
    catalog_map: Dict[str, Dict[str, Any]],
    sym: str,
    max_sp: float,
    target_risk_usd: float,
) -> Dict[str, Tuple[str, Dict[str, Any]]]:
    """
    Renders each unique selected catalog item once and asserts Gate-0
    `smoke_test_rendered_strategy(..., sym)` passes with `0` violations.
    """
    verified: Dict[str, Tuple[str, Dict[str, Any]]] = {}
    for cid in sorted(set(selected_ids)):
        item = catalog_map[cid]
        code_str = render_catalog_strategy(
            item, sym=sym, max_spread=max_sp, target_risk_usd=target_risk_usd,
            min_lot=0.04, max_lot=0.50,
        )
        ast.parse(code_str)
        smoke = smoke_test_rendered_strategy(code_str, symbol=sym)
        if not smoke.get("ok") or int(smoke.get("violations", 1)) != 0:
            raise AssertionError(f"Gate-0 failure on {sym} {cid}: {smoke}")
        verified[cid] = (code_str, smoke)
    return verified


def _widen_spread(ticks: np.ndarray, mult: float) -> np.ndarray:
    out = ticks.copy()
    mid = 0.5 * (ticks["bid"] + ticks["ask"])
    half_sp = 0.5 * (ticks["ask"] - ticks["bid"]) * float(mult)
    out["bid"] = mid - half_sp
    out["ask"] = mid + half_sp
    return out


def _load_chunk_ticks(
    era_dir: Path,
    chunk_weeks: Sequence[int],
    warmup_weeks: int = WARMUP_PREV_WEEKS,
) -> Tuple[np.ndarray, int]:
    if not chunk_weeks:
        return np.empty(0, dtype=TICK_DTYPE), 0
    first_w = int(chunk_weeks[0])
    parts: List[np.ndarray] = []
    warmup_cnt = 0
    for w in range(max(1, first_w - int(warmup_weeks)), first_w):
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
    return (parts[0] if len(parts) == 1 else np.concatenate(parts)), warmup_cnt


def _eval_wfo_holdout_chunk_task(
    args: Tuple[str, Tuple[int, ...], str, float, float, float, float, List[Tuple[str, str]]],
) -> Tuple[Tuple[int, ...], Dict[str, Dict[str, List[Any]]]]:
    """
    Evaluates all unique selected catalog items for one raw-tick Holdout chunk
    (`WARMUP_PREV_WEEKS=6`, `min_entry_timestamp=chunk_start_ms`, `enforce_subsequent_tick=True`,
    `1.0x` and `1.35x` spread stress) and frees chunk RAM before returning.
    """
    era_dir_str, chunk_weeks, sym, ps, comm_p, slip_p, max_sp, code_items = args
    era_dir = Path(era_dir_str)
    ticks, w_cnt = _load_chunk_ticks(era_dir, chunk_weeks, warmup_weeks=WARMUP_PREV_WEEKS)
    if len(ticks) <= 500 or len(ticks) <= w_cnt:
        return chunk_weeks, {}

    chunk_start_ms = int(ticks["timestamp"][w_cnt]) if 0 < w_cnt < len(ticks) else 0
    ticks_st = _widen_spread(ticks, STRESS_SPREAD_MULT)
    out: Dict[str, Dict[str, List[Any]]] = {}

    for cid, code_str in code_items:
        ns: Dict[str, Any] = {"__name__": f"wfo_ho_{cid}", "__file__": str(ROOT_DIR / "v5.2" / f"{cid}.py")}
        exec(compile(code_str, f"<{cid}>", "exec"), ns)
        inst = ns["Strategy"](symbol=sym, asset=sym, pip_size=ps)
        rec: Dict[str, List[Any]] = {
            "p_base": [], "ts_base": [], "ex_base": [], "sl_base": [],
            "p_st": [], "ex_st": [], "sl_st": [],
        }

        sigs, sl_a, tp_a = inst.generate_signals(ticks)
        if np.any(sigs != 0):
            tr = run_matching_loop(
                ticks=ticks,
                signals=sigs,
                pip_size=ps,
                sl_pips=sl_a,
                tp_pips=tp_a,
                use_slippage=True,
                close_at_end=True,
                commission_pips=comm_p,
                entry_slippage_pips=slip_p,
                min_entry_timestamp=chunk_start_ms,
                enforce_subsequent_tick=True,
            )
            if len(tr) > 0:
                rec["p_base"] = tr["pips"].astype(np.float64).tolist()
                rec["ts_base"] = tr["signal_time"].astype(np.int64).tolist()
                rec["ex_base"] = tr["exit_time"].astype(np.int64).tolist()
                sig_m = (sigs == 1) | (sigs == -1)
                sl_map = dict(zip(ticks["timestamp"][sig_m].tolist(), sl_a[sig_m].tolist()))
                rec["sl_base"] = [float(sl_map.get(int(st), 30.0)) for st in tr["signal_time"]]

        orig_ms = float(getattr(inst, "max_spread", max_sp))
        inst.max_spread = orig_ms * STRESS_SPREAD_MULT
        try:
            sigs_st, sl_st, tp_st = inst.generate_signals(ticks_st)
        finally:
            inst.max_spread = orig_ms
        if np.any(sigs_st != 0):
            tr_st = run_matching_loop(
                ticks=ticks_st,
                signals=sigs_st,
                pip_size=ps,
                sl_pips=sl_st,
                tp_pips=tp_st,
                use_slippage=True,
                close_at_end=True,
                commission_pips=comm_p,
                entry_slippage_pips=STRESS_SLIP_PIPS,
                min_entry_timestamp=chunk_start_ms,
                enforce_subsequent_tick=True,
            )
            if len(tr_st) > 0:
                rec["p_st"] = tr_st["pips"].astype(np.float64).tolist()
                rec["ex_st"] = tr_st["exit_time"].astype(np.int64).tolist()
                sig_ms = (sigs_st == 1) | (sigs_st == -1)
                sl_maps = dict(zip(ticks_st["timestamp"][sig_ms].tolist(), sl_st[sig_ms].tolist()))
                rec["sl_st"] = [float(sl_maps.get(int(st), 30.0)) for st in tr_st["signal_time"]]

        out[cid] = rec

    del ticks, ticks_st
    gc.collect()
    return chunk_weeks, out


def _evaluate_wfo_holdout(
    sym: str,
    sym_dir: Path,
    policy_runs: List[Dict[str, Any]],
    verified_code: Dict[str, Tuple[str, Dict[str, Any]]],
    max_sp: float,
    workers: int,
) -> None:
    """
    Runs true raw-tick Dual-Era Holdout across unique `(era, chunk_weeks, catalog_id)` tasks,
    aggregates pooled chronological trades per policy, and grades via `grade_dual_era_viability`.
    """
    ps = float(PIP_SIZES[sym])
    pip_val = float(PIP_VALUES_USD[sym])
    comm_p, slip_p = get_friction_pips(sym)

    era_meta = (
        ("era1", "holdout_15_19", sym_dir / "era_2015_2019", len(ERA1_HOLDOUT_WEEKS) / 52.0),
        ("era2", "holdout_21_26", sym_dir / "era_2021_2026", len(ERA2_HOLDOUT_WEEKS) / 52.0),
    )

    for era_key, ho_key, era_dir, era_yrs in era_meta:
        chunk_reqs: Dict[Tuple[int, ...], set[str]] = {}
        for pr in policy_runs:
            for ch in pr["holdout_chunks"][era_key]:
                if ch["is_cash"] or not ch["selected_ids"]:
                    continue
                cw = tuple(int(w) for w in ch["raw_weeks"])
                chunk_reqs.setdefault(cw, set()).update(ch["selected_ids"])

        tasks = [
            (
                str(era_dir),
                cw,
                sym,
                ps,
                comm_p,
                slip_p,
                max_sp,
                [(cid, verified_code[cid][0]) for cid in sorted(cids)],
            )
            for cw, cids in sorted(chunk_reqs.items())
            if cids
        ]

        chunk_results: Dict[Tuple[int, ...], Dict[str, Dict[str, List[Any]]]] = {}
        if tasks:
            if int(workers) <= 1:
                for t in tasks:
                    cw, res = _eval_wfo_holdout_chunk_task(t)
                    chunk_results[cw] = res
                    gc.collect()
            else:
                with ProcessPoolExecutor(
                    max_workers=min(max(1, int(workers)), 4),
                    mp_context=mp.get_context("spawn"),
                ) as pool:
                    for cw, res in pool.map(_eval_wfo_holdout_chunk_task, tasks, chunksize=1):
                        chunk_results[cw] = res
                gc.collect()

        for pr in policy_runs:
            p_b, ts_b, ex_b, sl_b = [], [], [], []
            p_s, ex_s, sl_s = [], [], []
            for ch in pr["holdout_chunks"][era_key]:
                if ch["is_cash"] or not ch["selected_ids"]:
                    continue
                cw = tuple(int(w) for w in ch["raw_weeks"])
                cres = chunk_results.get(cw, {})
                for cid in ch["selected_ids"]:
                    rec = cres.get(cid)
                    if not rec:
                        continue
                    p_b.extend(rec["p_base"])
                    ts_b.extend(rec["ts_base"])
                    ex_b.extend(rec["ex_base"])
                    sl_b.extend(rec["sl_base"])
                    p_s.extend(rec["p_st"])
                    ex_s.extend(rec["ex_st"])
                    sl_s.extend(rec["sl_st"])

            if p_b:
                ord_b = sorted(range(len(p_b)), key=lambda i: (ex_b[i], ts_b[i]))
                p_arr = np.asarray([p_b[i] for i in ord_b], dtype=np.float64)
                ts_arr = [int(ts_b[i]) for i in ord_b]
                ex_arr = [int(ex_b[i]) for i in ord_b]
                sl_arr = np.asarray([sl_b[i] for i in ord_b], dtype=np.float64)
            else:
                p_arr = np.empty(0, dtype=np.float64)
                ts_arr, ex_arr = [], []
                sl_arr = np.empty(0, dtype=np.float64)

            if p_s:
                ord_s = sorted(range(len(p_s)), key=lambda i: ex_s[i])
                st_arr = np.asarray([p_s[i] for i in ord_s], dtype=np.float64)
                ex_st_arr = [int(ex_s[i]) for i in ord_s]
                sl_st_arr = np.asarray([sl_s[i] for i in ord_s], dtype=np.float64)
            else:
                st_arr = np.empty(0, dtype=np.float64)
                ex_st_arr = []
                sl_st_arr = np.empty(0, dtype=np.float64)

            comp_risk = float(pr["comp_risk_usd"])
            min_l = float(pr["min_lot"])
            max_l = float(pr["max_lot"])

            pr[ho_key] = compute_account_metrics(
                p_arr, sym, years=era_yrs, entry_sl_pips=sl_arr,
                target_risk_usd=comp_risk, min_lot=min_l, max_lot=max_l,
            )
            pr[f"{ho_key}_stress"] = compute_account_metrics(
                st_arr, sym, years=era_yrs, entry_sl_pips=sl_st_arr,
                target_risk_usd=comp_risk, min_lot=min_l, max_lot=max_l,
            )

            lots_b = np.round(np.clip(comp_risk / (np.maximum(sl_arr, 5.0) * pip_val), min_l, max_l), 2) if len(p_arr) > 0 else np.empty(0)
            lots_s = np.round(np.clip(comp_risk / (np.maximum(sl_st_arr, 5.0) * pip_val), min_l, max_l), 2) if len(st_arr) > 0 else np.empty(0)
            ret_pct = (p_arr * lots_b * pip_val) / 100.0 if len(p_arr) > 0 else np.empty(0)
            st_ret_pct = (st_arr * lots_s * pip_val) / 100.0 if len(st_arr) > 0 else np.empty(0)

            pr[f"{ho_key}_ts"] = sorted(ts_arr)
            pr[f"{ho_key}_tr"] = [[int(tx), round(float(r), 4)] for tx, r in zip(ex_arr, ret_pct.tolist())]
            pr[f"{ho_key}_stress_tr"] = [[int(tx), round(float(r), 4)] for tx, r in zip(ex_st_arr, st_ret_pct.tolist())]

    for pr in policy_runs:
        tier, viab = grade_dual_era_viability(
            pr["holdout_15_19"],
            pr["holdout_21_26"],
            pr["holdout_15_19_stress"],
            pr["holdout_21_26_stress"],
            stage="HOLDOUT",
        )
        pr["holdout_tier"] = tier
        pr["holdout_viability"] = viab


# ==============================================================================
# 5. Per-Symbol WFO Pipeline & Report Serialization
# ==============================================================================
def run_wfo_symbol(
    sym: str,
    sym_dir: Path,
    out_dir: Path,
    target_risk_usd: float = 95.0,
    workers: int = 4,
    skip_holdout: bool = False,
    force_rebuild_cache: bool = False,
) -> Dict[str, Any]:
    t0 = time.time()
    sym_u = _validate_symbol(sym)
    max_sp = float(DEFAULT_SPREAD_LIMITS.get(sym_u, 3.5))
    comm_p, slip_p = get_friction_pips(sym_u)

    catalog = build_wfo_catalog(target_risk_usd=target_risk_usd)
    catalog_map = {item["catalog_id"]: item for item in catalog}
    print(f"[WFO START {sym_u}] catalog={len(catalog)} | risk=${target_risk_usd:.1f} | workers={workers}", flush=True)

    cache_pq = ensure_wfo_m15_cache(sym_u, sym_dir, workers=workers, force_rebuild=force_rebuild_cache)
    era_ctxs = load_wfo_era_contexts(sym_u, cache_pq, timeframes=WFO_TFS)

    ledgers = _extract_catalog_ledgers(sym_u, catalog, era_ctxs, max_sp=max_sp, comm_p=comm_p, slip_p=slip_p)
    era_ctxs.clear()
    gc.collect()

    policy_runs: List[Dict[str, Any]] = [
        _run_policy_schedule(sym_u, catalog, ledgers, pol, target_risk_usd=target_risk_usd)
        for pol in WFO_POLICIES
    ]
    ledgers.clear()
    gc.collect()

    unique_selected = sorted({
        cid
        for pr in policy_runs
        for era_k in ("era1", "era2")
        for ch in pr["holdout_chunks"][era_k]
        if not ch["is_cash"]
        for cid in ch["selected_ids"]
    })
    verified_code = _verify_unique_selected_gate0(
        unique_selected, catalog_map, sym=sym_u, max_sp=max_sp, target_risk_usd=target_risk_usd,
    )
    print(f"[WFO {sym_u} GATE-0] unique_selected={len(verified_code)}/{len(catalog)} | violations=0", flush=True)

    if not skip_holdout:
        _evaluate_wfo_holdout(sym_u, sym_dir, policy_runs, verified_code, max_sp=max_sp, workers=workers)
    else:
        empty_m = compute_account_metrics(np.empty(0, dtype=np.float64), sym_u, years=100.0 / 52.0)
        for pr in policy_runs:
            for k in ("holdout_15_19", "holdout_21_26", "holdout_15_19_stress", "holdout_21_26_stress"):
                pr[k] = dict(empty_m)
                pr[f"{k}_tr"] = []
            pr["holdout_15_19_ts"] = []
            pr["holdout_21_26_ts"] = []
            pr["holdout_tier"] = "SKIPPED"
            pr["holdout_viability"] = {"comb_ann_return_pct": 0.0, "worst_calmar": 0.0}

    finalists: List[Dict[str, Any]] = []
    policies_summary: Dict[str, Any] = {}
    static_baseline: Dict[str, Any] = {}

    for pr in policy_runs:
        pol = pr["policy"]
        pid = str(pol["policy_id"])
        rec = {
            "candidate_id": f"{sym_u}_{pid}",
            "policy_id": pid,
            "symbol": sym_u,
            "family": "WFO_STATIC" if pol["static"] else "WFO_REGIME",
            "family_name": f"WFO L={pol['L']} S={pol['S']} K={pol['K']} cash={pol['cash_gate']}",
            "tf": 0,
            "L": int(pol["L"]),
            "S": int(pol["S"]),
            "K": int(pol["K"]),
            "cash_gate": bool(pol["cash_gate"]),
            "static": bool(pol["static"]),
            "target_risk_usd": float(pr["comp_risk_usd"]),
            "portfolio_risk_usd": float(target_risk_usd),
            "min_lot": float(pr["min_lot"]),
            "max_lot": float(pr["max_lot"]),
            "max_spread": max_sp,
            "active_steps": int(pr["active_steps"]),
            "cash_steps": int(pr["cash_steps"]),
            "total_steps": int(pr["total_steps"]),
            "holdout_active_steps": int(pr["holdout_active_steps"]),
            "holdout_cash_steps": int(pr["holdout_cash_steps"]),
            "gate0_unique_checked": len(verified_code),
            "gate0_violations": 0,
            "holdout_tier": pr["holdout_tier"],
            "holdout_viability": pr["holdout_viability"],
            "holdout_15_19": pr["holdout_15_19"],
            "holdout_21_26": pr["holdout_21_26"],
            "holdout_15_19_stress": pr["holdout_15_19_stress"],
            "holdout_21_26_stress": pr["holdout_21_26_stress"],
            "holdout_15_19_ts": pr["holdout_15_19_ts"],
            "holdout_21_26_ts": pr["holdout_21_26_ts"],
            "holdout_15_19_tr": pr["holdout_15_19_tr"],
            "holdout_21_26_tr": pr["holdout_21_26_tr"],
            "holdout_15_19_stress_tr": pr["holdout_15_19_stress_tr"],
            "holdout_21_26_stress_tr": pr["holdout_21_26_stress_tr"],
            "full_oos_bar_sim": pr["full_oos_bar_sim"],
            "step_log": pr["step_log"],
        }
        finalists.append(rec)
        summary_entry = {
            "policy_id": pid,
            "L": int(pol["L"]),
            "S": int(pol["S"]),
            "K": int(pol["K"]),
            "cash_gate": bool(pol["cash_gate"]),
            "active_steps": int(pr["active_steps"]),
            "cash_steps": int(pr["cash_steps"]),
            "holdout_active_steps": int(pr["holdout_active_steps"]),
            "holdout_cash_steps": int(pr["holdout_cash_steps"]),
            "holdout_tier": pr["holdout_tier"],
            "holdout_viability": pr["holdout_viability"],
            "holdout_15_19": pr["holdout_15_19"],
            "holdout_21_26": pr["holdout_21_26"],
            "holdout_15_19_stress": pr["holdout_15_19_stress"],
            "holdout_21_26_stress": pr["holdout_21_26_stress"],
            "full_oos_bar_sim": pr["full_oos_bar_sim"],
        }
        policies_summary[pid] = summary_entry
        if pol["static"]:
            static_baseline = summary_entry

    certified = [f for f in finalists if f["holdout_tier"] in CERTIFIED_TIERS]
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "symbol": sym_u,
        "mode": "fx_wfo_regime",
        "catalog_size": len(catalog),
        "tested_configs": len(catalog),
        "unique_selected_count": len(verified_code),
        "certified_count": len(certified),
        "holdout_finalists_count": len(finalists),
        "elapsed_s": round(time.time() - t0, 1),
        "cache_parquet": str(cache_pq),
        "policies": policies_summary,
        "static_baseline": static_baseline,
        "finalists": finalists,
    }
    rp = out_dir / f"wfo_{sym_u}_report.json"
    rp.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"[WFO DONE {sym_u}] cert={len(certified)}/{len(finalists)} | unique_sel={len(verified_code)} "
        f"| elapsed={report['elapsed_s']}s | saved={rp}",
        flush=True,
    )
    return report


# ==============================================================================
# 6. Offline Self-Test (Catalog Schemas, n=0 Safety, Exit-Week Lock, Gate-0)
# ==============================================================================
def run_self_test() -> None:
    """Offline synthetic verification of catalog schemas, exit-week lock, and Gate-0 causality."""
    print("=== FX WFO REGIME MINER SELF-TEST ===", flush=True)

    # 1. Verify catalog size, diversity, and exact schema membership
    catalog = build_wfo_catalog(target_risk_usd=95.0)
    assert 140 <= len(catalog) <= 180, f"Catalog size {len(catalog)} outside [140, 180]"
    fams_seen = {item["family"] for item in catalog}
    tfs_seen = {item["tf"] for item in catalog}
    assert len(fams_seen) == len(WFO_FAMILIES) == 18
    assert tfs_seen == set(WFO_TFS)
    print(f"[PASS] Catalog verified: {len(catalog)} strategies across {len(fams_seen)} families and TFs={sorted(tfs_seen)}.", flush=True)

    # 2. Build synthetic multi-week tick stream (90 days at 10-min spacing) & verify execution + n=0 safety
    sym = "EURGBP"
    ps = float(PIP_SIZES[sym])
    n_ticks = 12960  # 90 days * 144 ticks/day
    ts0 = int(pd.Timestamp("2025-01-06T00:00:00Z").timestamp() * 1000)
    ticks = np.zeros(n_ticks, dtype=TICK_DTYPE)
    ticks["timestamp"] = ts0 + np.arange(n_ticks, dtype=np.int64) * 600_000
    t_lin = np.linspace(0.0, 28.0 * np.pi, n_ticks)
    mid = 0.8550 + 0.014 * np.sin(t_lin) + 0.004 * np.cos(2.7 * t_lin) + 0.002 * (np.sin(5.1 * t_lin) ** 3)
    ticks["bid"] = mid - 0.6 * ps
    ticks["ask"] = mid + 0.6 * ps

    m15 = build_causal_time_bars(ticks, timeframe_min=15, pip_size=ps)
    m15["week_num"] = np.int16(1)
    ctxs = {tf: _build_segment_context(m15, sym, tf, seg_id=0, base_tf=15) for tf in WFO_TFS}

    ind_ta: Dict[Tuple[int, str], Dict[str, Any]] = {}
    ind_fxs = {tf: precompute_fxs_indicators(ctxs[tf]) for tf in WFO_TFS}
    for tf in WFO_TFS:
        for fam in WFO_FAMILIES:
            if fam not in FXS_FAMILIES:
                ind_ta[(tf, fam)] = precompute_family_indicators(fam, ctxs[tf])

    total_emitted = 0
    empty_ticks = np.empty(0, dtype=TICK_DTYPE)
    checked_n0 = 0
    for item in catalog:
        tf_min = int(item["tf"])
        ind = ind_fxs[tf_min] if item["is_fxs"] else ind_ta[(tf_min, item["family"])]
        sigs, sl_a, tp_a, _ = compute_catalog_signals(item, ind, 3.0)
        assert len(sigs) == len(sl_a) == len(tp_a) == ctxs[tf_min]["n"]
        total_emitted += int(np.count_nonzero(sigs != 0))
        code_str = render_catalog_strategy(item, sym=sym, max_spread=3.0, target_risk_usd=95.0)
        ast.parse(code_str)
        if item["tf"] == 60 and item["variant"] == 0:
            ns_e: Dict[str, Any] = {"__name__": "wfo_n0", "__file__": str(ROOT_DIR / "v5.2" / "n0.py")}
            exec(compile(code_str, "<n0>", "exec"), ns_e)
            inst_e = ns_e["Strategy"](symbol=sym, asset=sym, pip_size=ps)
            s0, sl0, tp0 = inst_e.generate_signals(empty_ticks)
            assert len(s0) == 0 and len(sl0) == 0 and len(tp0) == 0
            checked_n0 += 1
    assert total_emitted > 0
    print(f"[PASS] All {len(catalog)} catalog configs executed & rendered cleanly (signals={total_emitted}, n=0 checks={checked_n0}).", flush=True)

    # 3. Verify exact exit_wk < t_start boundary lock with explicit multi-bar synthetic trades crossing t_start
    n_b = 12
    wks_b = np.array([50, 50, 50, 51, 51, 51, 52, 52, 52, 53, 53, 53], dtype=np.int32)
    sigs_b = np.zeros(n_b, dtype=np.int8)
    sigs_b[0] = 1   # signal W50 -> fills bar 1 (W50)
    sigs_b[3] = 2   # exit W51 (bar 3, wks=51 < 52 -> INCLUDED at t_start=52)
    sigs_b[4] = 1   # signal W51 -> fills bar 5 (W51)
    sigs_b[8] = 2   # exit W52 (bar 8, wks=52 >= t_start=52 -> EXCLUDED at t_start=52)

    sl_b = np.full(n_b, 80.0, dtype=np.float64)
    tp_b = np.full(n_b, 200.0, dtype=np.float64)
    mid_b = np.full(n_b, 0.8500, dtype=np.float64)
    mid_b[3] = 0.8540   # Trade 1 profitable (+40p)
    mid_b[8] = 0.8580   # Trade 2 profitable (+80p, exits in W52!)
    bo = mid_b - 0.5 * ps
    bh = bo + 1.0 * ps
    bl = bo - 1.0 * ps
    bc = bo
    ao = mid_b + 0.5 * ps
    ah = ao + 1.0 * ps
    al = ao - 1.0 * ps
    ac = ao
    sp = np.full(n_b, 1.0, dtype=np.float64)
    c_hr = np.full(n_b, 12, dtype=np.int8)
    week_end = np.zeros(n_b, dtype=np.uint8)
    cm = ts0 + np.arange(n_b, dtype=np.int64) * 3_600_000

    p_ex, ewk_ex, xwk_ex, ets_ex, sl_ex = _sim_wfo_bars_with_exit_wk(
        sigs_b, sl_b, tp_b, bo, bh, bl, bc, ao, ah, al, ac,
        sp, c_hr, week_end, wks_b, cm, ps, 0.33, 0.20, 3.0, 1.0, -1,
    )
    assert len(p_ex) == 2, f"Expected 2 synthetic trades, got {len(p_ex)}"
    assert int(ewk_ex[0]) == 50 and int(xwk_ex[0]) == 51
    assert int(ewk_ex[1]) == 51 and int(xwk_ex[1]) == 52

    syn_ledger = {
        "pips_base": p_ex, "ewk_base": ewk_ex, "xwk_base": xwk_ex, "ets_base": ets_ex, "sl_base": sl_ex,
        "pips_st": p_ex - 1.0, "ewk_st": ewk_ex, "xwk_st": xwk_ex, "ets_st": ets_ex, "sl_st": sl_ex,
    }
    sc_52 = _score_wfo_window(syn_ledger, sym, train_start_wk=1, t_start=52, lookback_weeks=52, target_risk_usd=95.0, min_trades=1)
    assert sc_52["metrics_base"]["trades"] == 1, f"Cross-boundary trade leaked into t_start=52: {sc_52}"
    sc_53 = _score_wfo_window(syn_ledger, sym, train_start_wk=1, t_start=53, lookback_weeks=52, target_risk_usd=95.0, min_trades=1)
    assert sc_53["metrics_base"]["trades"] == 2, f"Closed trade missing at t_start=53: {sc_53}"
    print("[PASS] Exact exit_wk < t_start boundary lock verified (trade exiting at W52 excluded at t_start=52, included at t_start=53).", flush=True)

    # 4. Verify Cash Gate (0 passing -> FLAT cash) & K=3 overlap deduplication
    all_fail = _select_step_components(
        sym, catalog[:1], {catalog[0]["catalog_id"]: {
            "pips_base": np.array([-20.0, -15.0], dtype=np.float64),
            "ewk_base": np.array([10, 20], dtype=np.int32),
            "xwk_base": np.array([10, 20], dtype=np.int32),
            "ets_base": np.array([ts0 + 10_000, ts0 + 20_000], dtype=np.int64),
            "sl_base": np.array([30.0, 30.0], dtype=np.float64),
            "pips_st": np.array([-22.0, -17.0], dtype=np.float64),
            "ewk_st": np.array([10, 20], dtype=np.int32),
            "xwk_st": np.array([10, 20], dtype=np.int32),
            "ets_st": np.array([ts0 + 10_000, ts0 + 20_000], dtype=np.int64),
            "sl_st": np.array([30.0, 30.0], dtype=np.float64),
        }},
        train_start_wk=1, t_start=53, lookback_weeks=52,
        policy=WFO_POLICIES[0], target_risk_usd=95.0,
    )
    assert all_fail == ([], True), f"Expected FLAT cash on negative window, got {all_fail}"
    assert _sym_overlap_pct([1000, 2000, 3000], [1000, 2000, 999_999_999]) > 60.0
    assert _sym_overlap_pct([1000, 2000, 3000], [50_000_000, 60_000_000, 70_000_000]) == 0.0
    print("[PASS] Cash Gate (0 passing -> FLAT) and K=3 symmetric overlap checks verified.", flush=True)

    # 5. Verify Gate-0 smoke_test_rendered_strategy (0 violations) across representative FAMILY_NAMES + FXS_FAMILIES
    rep_fams = ("TA_15", "DX_01", "MR_01", "MR_02", "WX_01", "OX_01", "SE_08", "SW_03", "ZX_03", "FXS_01", "FXS_03", "FXS_05")
    catalog_by_fam = {}
    for item in catalog:
        if item["family"] in rep_fams and item["tf"] == 120 and item["variant"] == 0:
            catalog_by_fam[item["family"]] = item
    verified = _verify_unique_selected_gate0(
        list(catalog_by_fam.keys()),
        catalog_by_fam,
        sym=sym,
        max_sp=3.0,
        target_risk_usd=95.0,
    )
    assert len(verified) == len(rep_fams)
    print(f"[PASS] Gate-0 smoke_test_rendered_strategy passed across {len(verified)} representative families (0 violations).", flush=True)
    print("=== ALL FX WFO SELF-TESTS PASSED ===", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Method #1: Strictly Causal Rolling WFO & Regime-Switching FX Miner")
    parser.add_argument("--symbols", default=",".join(TARGET_5_NEW_FX), help="Comma-separated target FX symbols")
    parser.add_argument("--input-root", default="/kaggle/input", help="Input root containing raw 10yr tick directories")
    parser.add_argument("--out-dir", default="/kaggle/working/fx_wfo", help="Output directory for WFO reports")
    parser.add_argument("--target-risk-usd", type=float, default=95.0, help="Portfolio risk budget per trade/slot sum")
    parser.add_argument("--workers", type=int, default=4, help="Parallel worker count for cache & Holdout chunks")
    parser.add_argument("--skip-holdout", action="store_true", help="Skip raw-tick Holdout evaluation")
    parser.add_argument("--force-rebuild-cache", action="store_true", help="Force rebuild of /tmp/wfo_m15_cache")
    parser.add_argument("--self-test", action="store_true", help="Run offline synthetic self-test and exit")
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

    t_start = time.time()
    in_root = Path(args.input_root)
    out_dir = Path(args.out_dir)
    symbols = [_validate_symbol(s) for s in args.symbols.split(",") if s.strip()]

    vaults = resolve_wfo_vault_dirs(in_root)
    print(f"[WFO INIT] symbols={symbols} | vaults={sorted(vaults.keys())}", flush=True)

    runs: List[Dict[str, Any]] = []
    for sym in symbols:
        if sym not in vaults:
            print(f"[WFO SKIP] {sym}: raw vault directory not found under {in_root}", flush=True)
            continue
        rep = run_wfo_symbol(
            sym=sym,
            sym_dir=vaults[sym],
            out_dir=out_dir,
            target_risk_usd=float(args.target_risk_usd),
            workers=int(args.workers),
            skip_holdout=bool(args.skip_holdout),
            force_rebuild_cache=bool(args.force_rebuild_cache),
        )
        best_pol = max(
            rep["finalists"],
            key=lambda x: (
                1 if x["holdout_tier"] in CERTIFIED_TIERS else 0,
                float(x["holdout_viability"].get("worst_calmar", 0.0)),
                float(x["holdout_viability"].get("comb_ann_return_pct", 0.0)),
            ),
        )
        runs.append({
            "symbol": sym,
            "certified_count": rep["certified_count"],
            "holdout_finalists_count": rep["holdout_finalists_count"],
            "best_policy_id": best_pol["policy_id"],
            "best_holdout_tier": best_pol["holdout_tier"],
            "best_comb_ann_pct": best_pol["holdout_viability"].get("comb_ann_return_pct", 0.0),
            "best_worst_calmar": best_pol["holdout_viability"].get("worst_calmar", 0.0),
            "static_baseline": rep["static_baseline"],
            "policies": rep["policies"],
            "elapsed_s": rep["elapsed_s"],
        })

    if not runs:
        raise RuntimeError(f"WFO ran 0/{len(symbols)} symbols (vaults={sorted(vaults.keys())})")

    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "fx_wfo_summary.json"
    summary_path.write_text(
        json.dumps({"runs": runs, "total_elapsed_s": round(time.time() - t_start, 1)}, indent=2),
        encoding="utf-8",
    )
    print(f"[WFO ALL DONE] summary saved -> {summary_path}", flush=True)


if __name__ == "__main__":
    main()
