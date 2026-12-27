#!/usr/bin/env python3
"""
Major-Leg Multi-Pair TA Miner (`ta_edge_sop/four_frontiers/major_leg_ta_miner.py`)
==================================================================================
Strictly-causal multi-pair Technical Analysis miner and Blind Dual-Era Raw-Tick
Holdout certifier for the 5 FX crosses (`EURGBP`, `EURCHF`, `AUDNZD`, `GBPNZD`,
`NZDCHF`) driven exclusively by the 4 major USD legs (`EURUSD`, `GBPUSD`,
`USDCHF`, `AUDUSD`) and implied `NZDUSD` cross legs across exact integer-hour
timeframes `<= H8 (480m)`: `120, 180, 240, 360, 480` (CLI allows `{60,120,180,240,360,480}`).

Leg Architecture (Target 5 FX Crosses & Allowed Major USD Legs Only):
  - `EURGBP`: `EURUSD` (`+1`) vs `GBPUSD` (`-1`)
  - `EURCHF`: `EURUSD` (`+1`) vs `USDCHF` (`+1`)
  - `AUDNZD`: `AUDUSD` (`+1`) vs implied `NZDUSD = AUDUSD / AUDNZD` (`-1`)
  - `GBPNZD`: `GBPUSD` (`+1`) vs implied `NZDUSD = GBPUSD / GBPNZD` (`-1`)
  - `NZDCHF`: implied `NZDUSD = NZDCHF / USDCHF` (`+1`) vs `USDCHF` (`+1`)

Six Multi-Pair TA Families (`MLTA_01..MLTA_06`) using `ta_edge_sop.lib`:
  - `MLTA_01`: `LEG_HMA_VORTEX_CONFLUENCE`
  - `MLTA_02`: `IMPLIED_FAIR_FISHER_SNAPBACK`
  - `MLTA_03`: `LEG_CHOP_LINREG_BREAKOUT`
  - `MLTA_04`: `MAJOR_AVWAP_PULLBACK_LIMIT`
  - `MLTA_05`: `LEG_RENKO_DIVERGENCE_SWING`
  - `MLTA_06`: `ASYM_LEG_STRENGTH_RUNNER`
"""
from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import ast
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import gc
import hashlib
import json
import multiprocessing as mp
import sys
import tempfile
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
    _merge_composite_m15_kernel_v2,
)
from ta_edge_sop.lib import (  # noqa: E402
    DEFAULT_SPREAD_LIMITS,
    adx,
    anchored_vwap_weekly,
    apply_exit_profile,
    apply_side_filter,
    arm_pullback_limit_entries,
    atr,
    calc_ibs,
    cartesian_grid,
    causal_atr_renko,
    choppiness_index,
    compute_account_metrics,
    efficiency_ratio,
    ehlers_fisher,
    ehlers_supersmoother,
    ema,
    evaluate_ta_candidate,
    finalize_signals,
    grade_dual_era_viability,
    hma,
    kama,
    linreg_channel,
    roc,
    shift_past,
    vortex,
    zscore,
)
from ta_edge_sop.ta_core import (  # noqa: E402
    CERTIFIED_TIERS,
    _build_segment_context,
    build_dynamic_exit_signals_v3,
    compute_causal_week_end,
    max_same_symbol_seed_overlap_pct,
    max_sl_pips_for_symbol,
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

# ==============================================================================
# 0. Strict Allow-Lists, Leg Specs & Constants
# ==============================================================================
TARGET_5_NEW_FX: Tuple[str, ...] = ("EURGBP", "EURCHF", "AUDNZD", "GBPNZD", "NZDCHF")
TARGET_5_SET: frozenset[str] = frozenset(TARGET_5_NEW_FX)
MAJOR_USD_LEGS: Tuple[str, ...] = ("EURUSD", "GBPUSD", "USDCHF", "AUDUSD")
ALLOWED_9_FX: Tuple[str, ...] = TARGET_5_NEW_FX + MAJOR_USD_LEGS
ALLOWED_9_SET: frozenset[str] = frozenset(ALLOWED_9_FX)

VALID_TIMEFRAMES: Tuple[int, ...] = (120, 180, 240, 360, 480)
CLI_ALLOWED_TIMEFRAMES: frozenset[int] = frozenset({60, 120, 180, 240, 360, 480})

MLTA_FAMILIES: Tuple[str, ...] = (
    "MLTA_01",
    "MLTA_02",
    "MLTA_03",
    "MLTA_04",
    "MLTA_05",
    "MLTA_06",
)
MLTA_FAMILY_NAMES: Dict[str, str] = {
    "MLTA_01": "LEG_HMA_VORTEX_CONFLUENCE",
    "MLTA_02": "IMPLIED_FAIR_FISHER_SNAPBACK",
    "MLTA_03": "LEG_CHOP_LINREG_BREAKOUT",
    "MLTA_04": "MAJOR_AVWAP_PULLBACK_LIMIT",
    "MLTA_05": "LEG_RENKO_DIVERGENCE_SWING",
    "MLTA_06": "ASYM_LEG_STRENGTH_RUNNER",
}

# Exact 2-leg definition per target:
#   leg1: (leg_key, sign1)
#   leg2: (leg_key, sign2)
#   implied_nzd: None or (numerator_sym, denominator_sym) -> IMP_NZDUSD = num / den
#   direct_peers: tuple of real symbols in ALLOWED_9_FX needed besides target itself
TARGET_LEG_SPECS: Dict[str, Dict[str, Any]] = {
    "EURGBP": {
        "leg1": ("EURUSD", 1.0),
        "leg2": ("GBPUSD", -1.0),
        "implied_nzd": None,
        "direct_peers": ("EURUSD", "GBPUSD"),
        "lead_idx": 0,
    },
    "EURCHF": {
        "leg1": ("EURUSD", 1.0),
        "leg2": ("USDCHF", 1.0),
        "implied_nzd": None,
        "direct_peers": ("EURUSD", "USDCHF"),
        "lead_idx": 0,
    },
    "AUDNZD": {
        "leg1": ("AUDUSD", 1.0),
        "leg2": ("IMP_NZDUSD", -1.0),
        "implied_nzd": ("AUDUSD", "AUDNZD"),
        "direct_peers": ("AUDUSD",),
        "lead_idx": 0,
    },
    "GBPNZD": {
        "leg1": ("GBPUSD", 1.0),
        "leg2": ("IMP_NZDUSD", -1.0),
        "implied_nzd": ("GBPUSD", "GBPNZD"),
        "direct_peers": ("GBPUSD",),
        "lead_idx": 0,
    },
    "NZDCHF": {
        "leg1": ("IMP_NZDUSD", 1.0),
        "leg2": ("USDCHF", 1.0),
        "implied_nzd": ("NZDCHF", "USDCHF"),
        "direct_peers": ("USDCHF",),
        "lead_idx": 1,
    },
}

DEFAULT_TARGET_RISK_USD = 95.0
WARMUP_PREV_WEEKS = 8
HOLDOUT_CHUNK_WEEKS = 20
EXISTING_OVERLAP_MAX_PCT = 25.0
PEER_OVERLAP_MAX_PCT = 25.0
CERT_MIN_COMB_ANN_PCT = 5.00

_HMA_PERIODS: Tuple[int, ...] = (14, 24)
_KAMA_ER_PERIODS: Tuple[int, ...] = (10, 20)
_VORTEX_PERIODS: Tuple[int, ...] = (10, 14)
_FISHER_PERIODS: Tuple[int, ...] = (8, 12)
_LINREG_SPECS: Tuple[Tuple[int, float], ...] = ((16, 1.4), (24, 1.8))
_RENKO_MULTS: Tuple[float, ...] = (0.70, 1.00)
_SS_PERIODS: Tuple[int, ...] = (8, 14)
_ROC_PERIODS: Tuple[int, ...] = (6, 12)


# ==============================================================================
# 1. Input Validators & Small Utilities
# ==============================================================================
def validate_target_symbol(symbol: str) -> str:
    sym = str(symbol).strip().upper()
    if sym not in TARGET_5_SET:
        raise ValueError(f"Unsupported target symbol {sym!r}; allowed={TARGET_5_NEW_FX}")
    return sym


def validate_target_symbols(symbols: Sequence[str]) -> List[str]:
    out: List[str] = []
    seen: set[str] = set()
    for raw in symbols:
        s = str(raw).strip()
        if not s:
            continue
        sym = validate_target_symbol(s)
        if sym not in seen:
            seen.add(sym)
            out.append(sym)
    if not out:
        raise ValueError("No valid target symbols provided.")
    return out


def validate_timeframes(timeframes: Sequence[int]) -> List[int]:
    out: List[int] = []
    seen: set[int] = set()
    for raw in timeframes:
        tf = int(raw)
        if tf not in CLI_ALLOWED_TIMEFRAMES:
            raise ValueError(
                f"Invalid timeframe {tf}; strictly required in {sorted(CLI_ALLOWED_TIMEFRAMES)} (<= 480m)."
            )
        if tf not in seen:
            seen.add(tf)
            out.append(tf)
    if not out:
        raise ValueError("No valid timeframes provided.")
    return out


def required_symbols_for_targets(targets: Sequence[str]) -> List[str]:
    req: set[str] = set()
    for t in targets:
        sym = validate_target_symbol(t)
        req.add(sym)
        req.update(TARGET_LEG_SPECS[sym]["direct_peers"])
    return sorted(req)


def _safe_log(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float64)
    out = np.full(len(a), np.nan, dtype=np.float64)
    ok = np.isfinite(a) & (a > 0.0)
    if np.any(ok):
        out[ok] = np.log(a[ok])
    return out


def _safe_load_ticks(pq_path: Path) -> np.ndarray:
    try:
        return load_ticks(pq_path)
    except Exception as exc:
        print(f"[WARN] Skipping corrupt tick file {pq_path}: {exc}", flush=True)
        return np.empty(0, dtype=TICK_DTYPE)


def _find_week_file(era_dir: Path, week_num: int) -> Optional[Path]:
    w = int(week_num)
    for pat in (f"week_{w:03d}.parquet", f"week_{w:04d}.parquet", f"week_{w:02d}.parquet", f"week_{w}.parquet"):
        p = era_dir / pat
        if p.is_file():
            return p
    return None


def _widen_spread(ticks: np.ndarray, mult: float) -> np.ndarray:
    out = ticks.copy()
    mid = 0.5 * (ticks["bid"] + ticks["ask"])
    half_sp = 0.5 * (ticks["ask"] - ticks["bid"]) * float(mult)
    out["bid"] = mid - half_sp
    out["ask"] = mid + half_sp
    return out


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


def _detect_accelerator() -> Tuple[str, str]:
    n_cpus = os.cpu_count() or 4
    try:
        import torch  # noqa: WPS433

        if torch.cuda.is_available():
            return "CUDA", f"{torch.cuda.get_device_name(0)} ({n_cpus} host vCPUs)"
    except Exception:
        pass
    try:
        import jax  # noqa: WPS433

        devs = jax.devices()
        if any("tpu" in str(d).lower() for d in devs):
            return "TPU", f"JAX TPU ({len(devs)} cores, {n_cpus} host vCPUs)"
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


def _short_cid(prefix: str, unique_seed: str) -> str:
    clean = "".join(ch if (ch.isalnum() or ch == "_") else "_" for ch in prefix)
    if len(clean) <= 64:
        return clean
    sfx = hashlib.sha1(unique_seed.encode("utf-8")).hexdigest()[:6]
    return f"{clean[:57]}_{sfx}"


def _compute_fx_swing_week_end(
    bms: np.ndarray,
    c_dow: np.ndarray,
    c_hr: np.ndarray,
    tf_min: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Strictly causal Friday-close & weekend/gap-boundary detector for H1..H8 FX bars.
    Uses `max(18, 2 * tf_hours + 2)` hours so regular H6/H8 bar spacing never
    triggers false `week_end = 1`.
    """
    fri_close = (((c_dow == 4) & (c_hr >= 20)) | (c_dow >= 5)).astype(np.uint8)
    gap_hrs = max(18, (int(tf_min) // 60) * 2 + 2) if int(tf_min) >= 120 else 6
    gap_reset = np.zeros(len(bms), dtype=np.uint8)
    if len(bms) > 1:
        gap_reset[1:] = ((bms[1:] - bms[:-1]) > gap_hrs * 3600_000).astype(np.uint8)
    week_end = np.maximum(fri_close, gap_reset).astype(np.uint8)
    return fri_close, week_end


def _ensure_ctx_swing_week_end(ctx: Dict[str, Any]) -> Dict[str, Any]:
    tf_min = int(ctx.get("tf", 15))
    bms = ctx["cm"]
    c_dow = ctx["c_dow"]
    c_hr = ctx["c_hr"]
    if tf_min >= 120:
        fri_close, week_end = _compute_fx_swing_week_end(bms, c_dow, c_hr, tf_min)
    else:
        fri_close, week_end = compute_causal_week_end(bms, c_dow, c_hr)
    ctx["fri_close"] = fri_close
    ctx["week_end"] = week_end
    return ctx


# ==============================================================================
# 2. Strict Causal Discovery Vault / M15 Loader & `/tmp/mlta_disc_cache/`
# ==============================================================================
def _resolve_mlta_cache_dir(cache_dir: Optional[Path] = None) -> Path:
    if cache_dir is not None:
        p = Path(cache_dir)
        p.mkdir(parents=True, exist_ok=True)
        return p
    base = Path("/tmp") if Path("/tmp").exists() else Path(tempfile.gettempdir())
    p = base / "mlta_disc_cache"
    p.mkdir(parents=True, exist_ok=True)
    return p


def _infer_allowed_symbol_from_dir(sym_dir: Path, allowed: frozenset[str]) -> Optional[str]:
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
    """Resolves raw 10yr tick directories (`era_2015_2019` + `era_2021_2026`) for `ALLOWED_9_FX` only."""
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
        for sym in ALLOWED_9_FX:
            if sym in found:
                continue
            direct = base / sym
            if (direct / "era_2015_2019").is_dir() and (direct / "era_2021_2026").is_dir():
                found[sym] = direct
        for dirpath, dirnames, _filenames in os.walk(base, followlinks=True):
            if "era_2015_2019" in dirnames and "era_2021_2026" in dirnames:
                sym_dir = Path(dirpath)
                sym = _infer_allowed_symbol_from_dir(sym_dir, ALLOWED_9_SET)
                if sym and sym not in found:
                    found[sym] = sym_dir
            dirnames[:] = [d for d in dirnames if not d.startswith("era_")]
    return found


def resolve_fx_disc_m15_paths(
    input_root: Path = Path("/kaggle/input"),
    cache_dir: Optional[Path] = None,
) -> Dict[str, Path]:
    """Discovers `<SYM>_disc_m15.parquet` across env/cache/input roots for `ALLOWED_9_FX` only."""
    found: Dict[str, Path] = {}
    roots: List[Path] = []
    for ev in ("TA_DISC_M15_DIR", "TRD_10YR_VAULT_DIR"):
        v = os.environ.get(ev, "").strip()
        if v:
            roots.append(Path(v))
    c_dir = _resolve_mlta_cache_dir(cache_dir)
    for cand_r in (Path(input_root), Path("/tmp/ticks_10yr"), Path("/tmp/disc_m15"), c_dir, Path("/kaggle/input")):
        if cand_r not in roots:
            roots.append(cand_r)

    for r in roots:
        if not r.exists():
            continue
        for sym in ALLOWED_9_FX:
            if sym in found:
                continue
            for cand in (r / f"{sym}_disc_m15.parquet", r / sym / f"{sym}_disc_m15.parquet"):
                if cand.is_file():
                    found[sym] = cand
                    break
        for dirpath, dirnames, filenames in os.walk(r, followlinks=True):
            for fn in sorted(filenames):
                if fn.endswith("_disc_m15.parquet"):
                    sym = fn.replace("_disc_m15.parquet", "").upper()
                    if sym in ALLOWED_9_SET and sym not in found:
                        found[sym] = Path(dirpath) / fn
            dirnames[:] = [d for d in dirnames if not d.startswith("era_")]
    return found


def _build_disc_week_m15_task(args: Tuple[str, float, int, int]) -> Optional[pd.DataFrame]:
    pq_str, ps, raw_w, encoded_w = args
    ticks = _safe_load_ticks(Path(pq_str))
    if len(ticks) == 0:
        return None
    bars = build_causal_time_bars(ticks, timeframe_min=15, pip_size=ps)
    if bars.empty:
        return None
    bars["week_num"] = np.int16(encoded_w)
    bars["raw_week"] = np.int16(raw_w)
    return bars


def _assert_no_holdout_week_nums(df: pd.DataFrame, source_label: str, sym: str) -> None:
    if "week_num" not in df.columns:
        raise ValueError(f"Missing 'week_num' column in {source_label} for {sym}")
    wk = df["week_num"].astype(np.int64)
    if wk.between(81, 180).any():
        raise AssertionError(f"Holdout leakage detected in {source_label} ({sym}): 2015-19 weeks 81..180 present!")
    if wk.between(1101, 1200).any():
        raise AssertionError(f"Holdout leakage detected in {source_label} ({sym}): 2021-26 weeks 101..200 present!")
    if len(wk) > 0 and int(wk.max()) <= 300 and wk.between(101, 200).any():
        raise AssertionError(f"Holdout leakage detected in {source_label} ({sym}): legacy weeks 101..200 present!")


def build_disc_m15_from_ticks(
    sym: str,
    sym_dir: Path,
    cache_dir: Optional[Path] = None,
    workers: int = 1,
) -> Path:
    """
    Strictly builds `<SYM>_disc_m15.parquet` under `/tmp/mlta_disc_cache/` using ONLY
    Discovery weeks:
      - `era_2015_2019`: W1..80 (`week_num 1..80`) + W181..261 (`week_num 181..261`)
      - `era_2021_2026`: W1..100 (`week_num 1001..1100`) + W201..300 (`week_num 1201..1300`)
    Strictly asserts zero Holdout weeks (`81..180`, `1101..1200`) before and after build.
    """
    sym_u = str(sym).strip().upper()
    if sym_u not in ALLOWED_9_SET:
        raise ValueError(f"Symbol {sym_u!r} is not in ALLOWED_9_FX")

    out_dir = _resolve_mlta_cache_dir(cache_dir)
    out_pq = out_dir / f"{sym_u}_disc_m15.parquet"
    if out_pq.is_file():
        df_chk = pd.read_parquet(out_pq)
        _assert_no_holdout_week_nums(df_chk, str(out_pq), sym_u)
        return out_pq

    ps = float(PIP_SIZES[sym_u])
    era15_weeks = list(range(1, 81)) + list(range(181, 262))
    era21_weeks = list(range(1, 101)) + list(range(201, 301))

    # Strict Holdout-exclusion assertion prior to opening any file
    assert not any(81 <= w <= 180 for w in era15_weeks), "Era 15-19 Holdout weeks leaked into task list!"
    assert not any(101 <= w <= 200 for w in era21_weeks), "Era 21-26 Holdout weeks leaked into task list!"

    tasks: List[Tuple[str, float, int, int]] = []
    era15_dir = sym_dir / "era_2015_2019"
    for w in era15_weeks:
        assert not (81 <= w <= 180)
        wp = _find_week_file(era15_dir, w)
        if wp is not None:
            tasks.append((str(wp), ps, w, w))

    era21_dir = sym_dir / "era_2021_2026"
    for w in era21_weeks:
        assert not (101 <= w <= 200)
        enc_w = 1000 + w
        assert not (1101 <= enc_w <= 1200)
        wp = _find_week_file(era21_dir, w)
        if wp is not None:
            tasks.append((str(wp), ps, w, enc_w))

    if not tasks:
        raise FileNotFoundError(f"No Discovery week parquets found under {sym_dir} for {sym_u}")

    parts: List[pd.DataFrame] = []
    n_w = min(max(1, int(workers)), 4)
    if n_w > 1 and len(tasks) > 8:
        with ProcessPoolExecutor(max_workers=n_w, mp_context=mp.get_context("spawn")) as pool:
            for res in pool.map(_build_disc_week_m15_task, tasks, chunksize=8):
                if res is not None and not res.empty:
                    parts.append(res)
    else:
        for t_arg in tasks:
            res = _build_disc_week_m15_task(t_arg)
            if res is not None and not res.empty:
                parts.append(res)

    if not parts:
        raise RuntimeError(f"Built 0 M15 Discovery bars for {sym_u} from {sym_dir}")

    full = pd.concat(parts).sort_index()
    if full.index.has_duplicates:
        full = full[~full.index.duplicated(keep="last")]
    _assert_no_holdout_week_nums(full, f"built:{sym_u}", sym_u)

    tmp_pq = out_pq.with_suffix(".parquet.tmp")
    full.to_parquet(tmp_pq)
    tmp_pq.replace(out_pq)
    print(f"[MLTA CACHE] Built Discovery M15 cache for {sym_u}: {len(full)} bars -> {out_pq}", flush=True)
    return out_pq


def load_mlta_discovery_segments(
    required_symbols: Sequence[str],
    input_root: Path = Path("/kaggle/input"),
    vault_dirs: Optional[Dict[str, Path]] = None,
    cache_dir: Optional[Path] = None,
    workers: int = 1,
) -> Dict[int, Dict[str, pd.DataFrame]]:
    """
    Loads or builds `<SYM>_disc_m15.parquet` for every symbol in `required_symbols`
    (`ALLOWED_9_FX` only), strictly asserts zero Holdout weeks (`81..180`, `1101..1200`),
    and splits into 4 isolated Discovery segments (`0, 1, 2, 3`).
    """
    req = sorted({str(s).strip().upper() for s in required_symbols if str(s).strip()})
    for s in req:
        if s not in ALLOWED_9_SET:
            raise ValueError(f"Symbol {s!r} not allowed; expected subset of {ALLOWED_9_FX}")

    m15_map = resolve_fx_disc_m15_paths(input_root, cache_dir=cache_dir)
    v_map = vault_dirs if vault_dirs is not None else resolve_fx_vault_dirs(input_root)
    seg_panels: Dict[int, Dict[str, pd.DataFrame]] = {0: {}, 1: {}, 2: {}, 3: {}}

    for sym in req:
        pq = m15_map.get(sym)
        if pq is None:
            if sym not in v_map:
                raise FileNotFoundError(
                    f"Missing {sym}_disc_m15.parquet under {input_root} and no raw vault dir found for {sym}"
                )
            pq = build_disc_m15_from_ticks(sym, v_map[sym], cache_dir=cache_dir, workers=workers)
            m15_map[sym] = pq

        df = _normalize_dt_index(pd.read_parquet(pq))
        _assert_no_holdout_week_nums(df, str(pq), sym)
        wk = df["week_num"]
        seg_panels[0][sym] = df[wk <= 80].copy()
        seg_panels[1][sym] = df[(wk >= 181) & (wk <= 261)].copy()
        seg_panels[2][sym] = df[(wk >= 1001) & (wk <= 1100)].copy()
        seg_panels[3][sym] = df[wk >= 1201].copy()

    return seg_panels


# ==============================================================================
# 3. Strictly Causal Multi-Pair Alignment & Leg TA Feature Bundle
# ==============================================================================
def _resample_peer_ohlc_to_tf(
    peer_src: pd.DataFrame | pd.Series,
    sym: str,
    tf_min: int,
) -> pd.DataFrame:
    """
    Resamples a peer M15 close Series (or DataFrame) strictly causally via
    `resample_causal_bars(..., closed='right', label='right')`, yielding `(open, high, low, close)`.
    """
    ps = float(PIP_SIZES.get(sym, 0.0001))
    if isinstance(peer_src, pd.Series):
        ser = peer_src.dropna()
        if ser.empty:
            return pd.DataFrame()
        idx = pd.to_datetime(ser.index)
        if idx.tz is not None:
            idx = idx.tz_localize(None)
        vals = ser.to_numpy(dtype=np.float64)
        ser_df = pd.DataFrame(
            {"open": vals, "high": vals, "low": vals, "close": vals},
            index=idx.as_unit("ms"),
        )
    else:
        raw_df = _normalize_dt_index(peer_src)
        if raw_df.empty or "close" not in raw_df.columns:
            return pd.DataFrame()
        vals = raw_df["close"].to_numpy(dtype=np.float64)
        ser_df = pd.DataFrame(
            {"open": vals, "high": vals, "low": vals, "close": vals},
            index=raw_df.index,
        ).dropna()

    ser_df = ser_df.sort_index()
    if ser_df.index.has_duplicates:
        ser_df = ser_df[~ser_df.index.duplicated(keep="last")]
    if ser_df.empty:
        return pd.DataFrame()

    if int(tf_min) == 15:
        out = ser_df[["open", "high", "low", "close"]].astype(np.float64)
    else:
        res = resample_causal_bars(ser_df, timeframe_min=int(tf_min), pip_size=ps)
        if res.empty:
            return pd.DataFrame()
        out = res[["open", "high", "low", "close"]].astype(np.float64)

    out = out.sort_index()
    if out.index.has_duplicates:
        out = out[~out.index.duplicated(keep="last")]
    return out


def _extract_close_series(peer_m15_source: Any, sym: str) -> pd.Series:
    if isinstance(peer_m15_source, pd.DataFrame):
        if sym not in peer_m15_source.columns:
            return pd.Series(dtype=np.float64)
        idx = pd.to_datetime(peer_m15_source.index)
        if idx.tz is not None:
            idx = idx.tz_localize(None)
        ser = pd.Series(peer_m15_source[sym].to_numpy(dtype=np.float64), index=idx.as_unit("ms")).dropna()
        ser = ser.sort_index()
        if ser.index.has_duplicates:
            ser = ser[~ser.index.duplicated(keep="last")]
        return ser
    if isinstance(peer_m15_source, dict):
        if sym not in peer_m15_source:
            return pd.Series(dtype=np.float64)
        obj = peer_m15_source[sym]
        if isinstance(obj, pd.Series):
            return _extract_close_series(obj.rename(sym).to_frame(), sym)
        df = _normalize_dt_index(obj)
        if df.empty or "close" not in df.columns:
            return pd.Series(dtype=np.float64)
        return df["close"].dropna().astype(np.float64)
    return pd.Series(dtype=np.float64)


def _derive_implied_nzd_m15_series(
    num_ser: pd.Series,
    den_ser: pd.Series,
) -> pd.Series:
    """Strictly causal M15 implied `NZDUSD = num / den` using backward `ffill()` only (zero `.bfill()`)."""
    if num_ser.empty or den_ser.empty:
        return pd.Series(dtype=np.float64)
    joined = pd.concat({"num": num_ser, "den": den_ser}, axis=1).sort_index().ffill()
    num = joined["num"].to_numpy(dtype=np.float64)
    den = joined["den"].to_numpy(dtype=np.float64)
    ok = np.isfinite(num) & np.isfinite(den) & (num > 0.0) & (den > 0.0)
    if not np.any(ok):
        return pd.Series(dtype=np.float64)
    vals = np.full(len(joined), np.nan, dtype=np.float64)
    vals[ok] = num[ok] / den[ok]
    return pd.Series(vals, index=joined.index, dtype=np.float64).dropna()


def align_legs_to_bars(
    bars: pd.DataFrame,
    peer_m15_source: Any,
    tf_min: int,
    target_symbol: str,
    peer_tf_cache: Optional[Dict[str, pd.DataFrame]] = None,
) -> Tuple[Dict[str, np.ndarray], pd.DatetimeIndex, int]:
    """
    Strictly causally aligns `leg1`, `leg2` (including implied `NZDUSD` if applicable),
    and `target` OHLC onto `ext_idx` (`pre_idx` + `bars.index`) via `resample_causal_bars`
    and `pd.merge_asof(..., direction='backward') + .ffill()` (ZERO `.bfill()`).
    """
    t_sym = validate_target_symbol(target_symbol)
    spec = TARGET_LEG_SPECS[t_sym]
    leg1_key, _ = spec["leg1"]
    leg2_key, _ = spec["leg2"]
    imp_pair = spec["implied_nzd"]

    bars_idx = pd.to_datetime(bars.index)
    if bars_idx.tz is not None:
        bars_idx = bars_idx.tz_localize(None)
    bars_idx = bars_idx.as_unit("ms")

    # Resolve/resample required peer OHLC DataFrames at tf_min
    peer_tf: Dict[str, pd.DataFrame] = {}
    needed_syms = [t_sym] + list(spec["direct_peers"])
    for s in needed_syms:
        if peer_tf_cache is not None and s in peer_tf_cache:
            peer_tf[s] = peer_tf_cache[s]
        else:
            ser = _extract_close_series(peer_m15_source, s)
            df_tf = _resample_peer_ohlc_to_tf(ser, s, tf_min) if not ser.empty else pd.DataFrame()
            if not df_tf.empty:
                peer_tf[s] = df_tf
                if peer_tf_cache is not None:
                    peer_tf_cache[s] = df_tf

    if imp_pair is not None:
        cache_imp_key = f"IMP_NZDUSD_{t_sym}"
        if peer_tf_cache is not None and cache_imp_key in peer_tf_cache:
            peer_tf["IMP_NZDUSD"] = peer_tf_cache[cache_imp_key]
        else:
            num_s, den_s = imp_pair
            num_ser = _extract_close_series(peer_m15_source, num_s)
            den_ser = _extract_close_series(peer_m15_source, den_s)
            imp_m15 = _derive_implied_nzd_m15_series(num_ser, den_ser)
            imp_tf = _resample_peer_ohlc_to_tf(imp_m15, "AUDUSD", tf_min) if not imp_m15.empty else pd.DataFrame()
            if not imp_tf.empty:
                peer_tf["IMP_NZDUSD"] = imp_tf
                if peer_tf_cache is not None:
                    peer_tf_cache[cache_imp_key] = imp_tf

    first_bar_ts = bars_idx[0]
    pre_idx = pd.DatetimeIndex([], dtype="datetime64[ms]")
    if t_sym in peer_tf and not peer_tf[t_sym].empty:
        p_t = peer_tf[t_sym].index
        pre_idx = p_t[p_t < first_bar_ts]

    n_pre = int(len(pre_idx))
    ext_idx = pre_idx.append(bars_idx) if n_pre > 0 else bars_idx
    ext_base = pd.DataFrame(index=ext_idx)
    ext_base.index.name = "ts"
    n_ext = len(ext_idx)

    out: Dict[str, np.ndarray] = {}
    # Target OHLC (`pre_idx` from peer_tf[t_sym] if n_pre > 0, `bars` for target span)
    for col, short_k in (("open", "t_o"), ("high", "t_h"), ("low", "t_l"), ("close", "t_c")):
        t_arr = bars[col].to_numpy(dtype=np.float64)
        if n_pre > 0 and t_sym in peer_tf and not peer_tf[t_sym].empty:
            pre_df = peer_tf[t_sym].loc[peer_tf[t_sym].index < first_bar_ts, [col]]
            pre_al = (
                pd.merge_asof(pd.DataFrame(index=pre_idx), pre_df, left_index=True, right_index=True, direction="backward")[col]
                .ffill()
                .to_numpy(dtype=np.float64)
            )
            out[short_k] = np.concatenate([pre_al, t_arr])
        elif n_pre > 0:
            out[short_k] = np.concatenate([np.full(n_pre, np.nan, dtype=np.float64), t_arr])
        else:
            out[short_k] = t_arr

    # Leg 1 & Leg 2 OHLC aligned strictly backward onto `ext_idx`
    for leg_prefix, leg_key in (("l1", leg1_key), ("l2", leg2_key)):
        leg_df = peer_tf.get(leg_key)
        if leg_df is None or leg_df.empty:
            for short_k in ("o", "h", "l", "c"):
                out[f"{leg_prefix}_{short_k}"] = np.full(n_ext, np.nan, dtype=np.float64)
            continue
        renamed = leg_df[["open", "high", "low", "close"]].rename(
            columns={"open": f"{leg_prefix}_o", "high": f"{leg_prefix}_h", "low": f"{leg_prefix}_l", "close": f"{leg_prefix}_c"}
        )
        merged = pd.merge_asof(ext_base, renamed, left_index=True, right_index=True, direction="backward").ffill()
        for short_k in ("o", "h", "l", "c"):
            out[f"{leg_prefix}_{short_k}"] = merged[f"{leg_prefix}_{short_k}"].to_numpy(dtype=np.float64)

    return out, ext_idx, n_pre


def compute_mlta_feature_bundle(
    aligned: Dict[str, np.ndarray],
    ext_idx: pd.DatetimeIndex,
    target_symbol: str,
    n_pre: int = 0,
) -> Dict[str, np.ndarray]:
    """
    Computes strictly causal Stage 1 `ta_edge_sop.lib` indicators across both
    USD legs, synthetic leg-implied fair levels, and extended target series,
    slicing `[n_pre:]` to match target bar context length.
    """
    t_sym = validate_target_symbol(target_symbol)
    spec = TARGET_LEG_SPECS[t_sym]
    _, s1 = spec["leg1"]
    _, s2 = spec["leg2"]

    t_c = aligned["t_c"]
    n_ext = len(t_c)
    n_out = max(0, n_ext - int(n_pre))
    if n_out == 0:
        return {}

    l1_o, l1_h, l1_l, l1_c = aligned["l1_o"], aligned["l1_h"], aligned["l1_l"], aligned["l1_c"]
    l2_o, l2_h, l2_l, l2_c = aligned["l2_o"], aligned["l2_h"], aligned["l2_l"], aligned["l2_c"]
    t_h, t_l = aligned["t_h"], aligned["t_l"]

    def _keep(arr: np.ndarray) -> np.ndarray:
        return np.ascontiguousarray(arr[n_pre:])

    feats: Dict[str, np.ndarray] = {}

    l1_atr14 = atr(l1_h, l1_l, l1_c, 14)
    l2_atr14 = atr(l2_h, l2_l, l2_c, 14)
    t_atr14_ext = atr(t_h, t_l, t_c, 14)
    log_tc = _safe_log(t_c)

    # 1. HMA on both legs + fair implied HMA cross level & deviation z-score
    for p in _HMA_PERIODS:
        h1 = hma(l1_c, p)
        h2 = hma(l2_c, p)
        slp1 = (h1 - shift_past(h1, 1)) / np.maximum(l1_atr14, 1e-12)
        slp2 = (h2 - shift_past(h2, 1)) / np.maximum(l2_atr14, 1e-12)
        eff1 = s1 * slp1
        eff2 = s2 * slp2
        comb_slp = 0.5 * (eff1 + eff2)
        feats[f"l1_hslp_{p}"] = _keep(eff1).astype(np.float64)
        feats[f"l2_hslp_{p}"] = _keep(eff2).astype(np.float64)
        feats[f"comb_hslp_{p}"] = _keep(comb_slp).astype(np.float64)
        feats[f"pcomb_hslp_{p}"] = _keep(shift_past(comb_slp, 1)).astype(np.float64)

        log_fair_h = s1 * _safe_log(h1) + s2 * _safe_log(h2)
        dev_h = log_tc - log_fair_h
        dz_h = zscore(dev_h, 32)
        feats[f"devz_hma_{p}"] = _keep(dz_h).astype(np.float64)
        feats[f"pdevz_hma_{p}"] = _keep(shift_past(dz_h, 1)).astype(np.float64)

    # 2. KAMA on both legs + fair implied KAMA cross level & deviation z-score
    for er_p in _KAMA_ER_PERIODS:
        k1 = kama(l1_c, er_p=er_p, fast=2, slow=30)
        k2 = kama(l2_c, er_p=er_p, fast=2, slow=30)
        feats[f"l1_kama_{er_p}"] = _keep(k1).astype(np.float64)
        feats[f"l2_kama_{er_p}"] = _keep(k2).astype(np.float64)
        log_fair_k = s1 * _safe_log(k1) + s2 * _safe_log(k2)
        dev_k = log_tc - log_fair_k
        dz_k = zscore(dev_k, 32)
        feats[f"devz_kama_{er_p}"] = _keep(dz_k).astype(np.float64)
        feats[f"pdevz_kama_{er_p}"] = _keep(shift_past(dz_k, 1)).astype(np.float64)

    # 3. Vortex on both legs (signed toward target cross direction)
    for vp in _VORTEX_PERIODS:
        vp1, vm1 = vortex(l1_h, l1_l, l1_c, vp)
        vp2, vm2 = vortex(l2_h, l2_l, l2_c, vp)
        feats[f"l1_vdiff_{vp}"] = _keep(s1 * (vp1 - vm1)).astype(np.float64)
        feats[f"l2_vdiff_{vp}"] = _keep(s2 * (vp2 - vm2)).astype(np.float64)

    # 4. Linear Regression Channel + R2 on both legs (causal breakout vs shift_past(upper/lower, 1))
    lead_idx = int(spec["lead_idx"])
    for lr_p, lr_k in _LINREG_SPECS:
        tag = f"{lr_p}_{lr_k:.1f}"
        _, u1, lo1, r2_1 = linreg_channel(l1_c, p=lr_p, k=lr_k)
        _, u2, lo2, r2_2 = linreg_channel(l2_c, p=lr_p, k=lr_k)
        pu1, plo1 = shift_past(u1, 1), shift_past(lo1, 1)
        pu2, plo2 = shift_past(u2, 1), shift_past(lo2, 1)

        l1_up = np.isfinite(l1_c) & np.isfinite(pu1) & (l1_c > pu1)
        l1_dn = np.isfinite(l1_c) & np.isfinite(plo1) & (l1_c < plo1)
        l2_up = np.isfinite(l2_c) & np.isfinite(pu2) & (l2_c > pu2)
        l2_dn = np.isfinite(l2_c) & np.isfinite(plo2) & (l2_c < plo2)

        l1_dir = np.where(l1_up, int(s1), np.where(l1_dn, -int(s1), 0)).astype(np.int8)
        l2_dir = np.where(l2_up, int(s2), np.where(l2_dn, -int(s2), 0)).astype(np.int8)

        feats[f"l1_lrdir_{tag}"] = _keep(l1_dir).astype(np.int8)
        feats[f"l1_lrr2_{tag}"] = _keep(r2_1).astype(np.float64)
        feats[f"l2_lrdir_{tag}"] = _keep(l2_dir).astype(np.int8)
        feats[f"l2_lrr2_{tag}"] = _keep(r2_2).astype(np.float64)
        feats[f"lead_lrdir_{tag}"] = _keep(l1_dir if lead_idx == 0 else l2_dir).astype(np.int8)
        feats[f"lead_lrr2_{tag}"] = _keep(r2_1 if lead_idx == 0 else r2_2).astype(np.float64)

    # 5. Weekly Anchored VWAP on both legs
    ext_ts_ms = ext_idx.as_unit("ms").asi8.astype(np.int64)
    ext_c_dow = ext_idx.dayofweek.to_numpy(np.int8)
    leg_vol = np.ones(n_ext, dtype=np.float64)
    av1 = anchored_vwap_weekly(l1_h, l1_l, l1_c, leg_vol, ext_c_dow, ext_ts_ms)
    av2 = anchored_vwap_weekly(l2_h, l2_l, l2_c, leg_vol, ext_c_dow, ext_ts_ms)
    z_av1 = s1 * (l1_c - av1) / np.maximum(l1_atr14, 1e-12)
    z_av2 = s2 * (l2_c - av2) / np.maximum(l2_atr14, 1e-12)
    feats["leg_av_bias"] = _keep(0.5 * (z_av1 + z_av2)).astype(np.float64)
    feats["lead_av_z"] = _keep(z_av1 if lead_idx == 0 else z_av2).astype(np.float64)
    feats["l1_av_z"] = _keep(z_av1).astype(np.float64)
    feats["l2_av_z"] = _keep(z_av2).astype(np.float64)

    # 6. Causal ATR Renko on both legs (signed toward target cross direction)
    for bm in _RENKO_MULTS:
        btag = f"{bm:.2f}"
        rd1, rs1, _, rf1 = causal_atr_renko(l1_c, l1_atr14, brick_mult=bm)
        rd2, rs2, _, rf2 = causal_atr_renko(l2_c, l2_atr14, brick_mult=bm)
        rdt, rst, _, rft = causal_atr_renko(t_c, t_atr14_ext, brick_mult=bm)
        feats[f"l1_rdir_{btag}"] = _keep(int(s1) * rd1).astype(np.int8)
        feats[f"l2_rdir_{btag}"] = _keep(int(s2) * rd2).astype(np.int8)
        feats[f"l1_rflip_{btag}"] = _keep(int(s1) * rf1).astype(np.int8)
        feats[f"l2_rflip_{btag}"] = _keep(int(s2) * rf2).astype(np.int8)
        feats[f"l1_rstrk_{btag}"] = _keep(int(s1) * rs1).astype(np.int32)
        feats[f"l2_rstrk_{btag}"] = _keep(int(s2) * rs2).astype(np.int32)
        feats[f"t_rdir_{btag}"] = _keep(rdt).astype(np.int8)
        feats[f"t_rflip_{btag}"] = _keep(rft).astype(np.int8)
        feats[f"t_rstrk_{btag}"] = _keep(rst).astype(np.int32)

    # 7. Ehlers SuperSmoother + ROC on both legs (for MLTA_06 runner)
    k1_10 = kama(l1_c, er_p=10, fast=2, slow=30)
    k2_10 = kama(l2_c, er_p=10, fast=2, slow=30)
    for ss_p in _SS_PERIODS:
        ss1 = ehlers_supersmoother(l1_c, p=ss_p)
        ss2 = ehlers_supersmoother(l2_c, p=ss_p)
        feats[f"l1_ss_{ss_p}"] = _keep(ss1).astype(np.float64)
        feats[f"l2_ss_{ss_p}"] = _keep(ss2).astype(np.float64)
        d1 = np.where(np.isfinite(ss1) & np.isfinite(k1_10), np.where(ss1 > k1_10, int(s1), np.where(ss1 < k1_10, -int(s1), 0)), 0).astype(np.int8)
        d2 = np.where(np.isfinite(ss2) & np.isfinite(k2_10), np.where(ss2 > k2_10, int(s2), np.where(ss2 < k2_10, -int(s2), 0)), 0).astype(np.int8)
        feats[f"l1_ss_kama_dir_{ss_p}"] = _keep(d1).astype(np.int8)
        feats[f"l2_ss_kama_dir_{ss_p}"] = _keep(d2).astype(np.int8)

    for rp in _ROC_PERIODS:
        r1 = roc(l1_c, p=rp)
        r2 = roc(l2_c, p=rp)
        leg_roc = 0.5 * (s1 * r1 + s2 * r2)
        feats[f"leg_roc_{rp}"] = _keep(leg_roc).astype(np.float64)

    return feats


def precompute_mlta_indicators(
    ctx: Dict[str, Any],
    mlta_feats: Dict[str, np.ndarray],
) -> Dict[str, Any]:
    """Combines target OHLC + Stage 1 target TA indicators with multi-pair leg features."""
    _ensure_ctx_swing_week_end(ctx)
    n = int(ctx["n"])
    if n == 0:
        return {**ctx, **mlta_feats, "sp_ok_cache": {}}

    o = np.asarray(ctx["o"], dtype=np.float64)
    h = np.asarray(ctx["h"], dtype=np.float64)
    l = np.asarray(ctx["l"], dtype=np.float64)
    c = np.asarray(ctx["c"], dtype=np.float64)
    ps = float(ctx["ps"])

    atr14 = atr(h, l, c, 14)
    atr14_pips = np.maximum(atr14 / ps, 3.0)
    ibs = calc_ibs(h, l, c)
    bars = ctx.get("bars")
    if "vol" in ctx:
        vol = np.asarray(ctx["vol"], dtype=np.float64)
    elif bars is not None and "vol" in bars:
        vol = bars["vol"].to_numpy(dtype=np.float64)
    else:
        vol = np.ones(n, dtype=np.float64)
    if not np.any(np.isfinite(vol) & (vol > 0.0)):
        vol = np.ones(n, dtype=np.float64)

    ts_ms = np.asarray(ctx["cm"], dtype=np.int64)
    c_dow = np.asarray(ctx["c_dow"], dtype=np.int8)
    t_avwap = anchored_vwap_weekly(h, l, c, vol, c_dow, ts_ms)
    t_z_av = (c - t_avwap) / np.maximum(atr14, 1e-12)

    out: Dict[str, Any] = {
        **ctx,
        **mlta_feats,
        "o": o,
        "h": h,
        "l": l,
        "c": c,
        "ibs": ibs,
        "vol": vol,
        "atr14": atr14,
        "atr14_pips": atr14_pips,
        "e20": ema(c, 20),
        "t_chop14": choppiness_index(h, l, c, 14),
        "t_avwap": t_avwap,
        "t_z_av": t_z_av,
        "t_kama10": kama(c, er_p=10, fast=2, slow=30),
        "sp_ok_cache": {},
    }
    for fp in _FISHER_PERIODS:
        f_line, f_sig = ehlers_fisher(h, l, p=fp)
        out[f"t_fish_{fp}"] = f_line
        out[f"t_fish_sig_{fp}"] = f_sig
    for ss_p in _SS_PERIODS:
        out[f"t_ss_{ss_p}"] = ehlers_supersmoother(c, p=ss_p)
    return out


# ==============================================================================
# 4. 6 Multi-Pair TA Families (`MLTA_01..MLTA_06`)
# ==============================================================================
def build_mlta_family_grid(family: str) -> List[Dict[str, Any]]:
    """Builds ~48-72 configs/family for `MLTA_01..MLTA_06` using `cartesian_grid`."""
    f = str(family).strip().upper()
    if f == "MLTA_01":
        rows = cartesian_grid(
            hma_p=_HMA_PERIODS,
            vi_p=_VORTEX_PERIODS,
            slp_th=(0.010, 0.030),
            vi_th=(0.02,),
            side=("both", "long_only", "short_only"),
            ex_prof=(("chandelier_22", 1.6, 4.2, 32), ("be_ratchet", 1.5, 3.4, 24)),
        )
    elif f == "MLTA_02":
        rows = cartesian_grid(
            ma_spec=(("hma", 14), ("hma", 24), ("kama", 10), ("kama", 20)),
            fish_p=_FISHER_PERIODS,
            dev_th=(0.9, 1.4),
            fish_th=(0.7, 1.1),
            side=("both",),
            ex_prof=(("ind_exit", 1.4, 3.0, 22), ("be_ratchet", 1.5, 3.2, 24)),
        )
    elif f == "MLTA_03":
        rows = cartesian_grid(
            lr_spec=_LINREG_SPECS,
            r2_th=(0.20, 0.40),
            chop_th=(46.0, 52.0),
            lead_mode=("direct", "either"),
            side=("both",),
            ex_prof=(("chandelier_22", 1.6, 4.2, 30), ("be_ratchet", 1.5, 3.4, 24), ("ind_exit", 1.5, 3.2, 24)),
        )
    elif f == "MLTA_04":
        rows = cartesian_grid(
            av_th=(0.25, 0.60),
            div_th=(0.20, 0.50),
            pb_k=(0.10, 0.30),
            pb_win=(6,),
            inval_k=(1.3,),
            side=("both",),
            ex_prof=(("be_ratchet", 1.4, 3.2, 22), ("chandelier_22", 1.6, 4.0, 28), ("tp_time", 1.5, 3.2, 22)),
        )
    elif f == "MLTA_05":
        rows = cartesian_grid(
            brick_mult=_RENKO_MULTS,
            mode=("flip_catchup", "streak_div"),
            ibs_th=(0.45, 0.60),
            side=("both",),
            ex_prof=(("ind_exit", 1.5, 3.2, 24), ("be_ratchet", 1.5, 3.4, 26), ("chandelier_22", 1.6, 4.2, 32)),
        )
    elif f == "MLTA_06":
        rows = cartesian_grid(
            ss_p=_SS_PERIODS,
            roc_p=_ROC_PERIODS,
            roc_th=(0.04, 0.12),
            side=("long_only", "short_only"),
            ex_prof=(("chandelier_22", 1.8, 4.8, 40), ("be_ratchet", 1.6, 4.2, 34), ("trail_fast_cut", 1.7, 4.4, 36)),
        )
    else:
        raise ValueError(f"Unknown MLTA family: {family!r}")

    grid: List[Dict[str, Any]] = []
    for r in rows:
        ex_m, sl_m, tp_m, mh = r.pop("ex_prof")
        if "ma_spec" in r:
            ma_kind, ma_p = r.pop("ma_spec")
            r["ma_kind"] = ma_kind
            r["ma_p"] = int(ma_p)
        if "lr_spec" in r:
            lr_p, lr_k = r.pop("lr_spec")
            r["lr_p"] = int(lr_p)
            r["lr_k"] = float(lr_k)
        r["exit_mode"] = ex_m
        r["sl_m"] = float(sl_m)
        r["tp_m"] = float(tp_m)
        r["max_hold"] = int(mh)
        r["atr_max"] = 1.85
        r["roll_flat"] = -1
        r["prog_lock"] = 1 if f == "MLTA_06" else 0
        r["sizing_mode"] = "atr_norm"
        r["target_risk_usd"] = float(DEFAULT_TARGET_RISK_USD)
        grid.append(r)
    return grid


def compute_mlta_raw_entries(
    family: str,
    ind: Dict[str, Any],
    params: Dict[str, Any],
    max_sp: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Computes strictly causal entry & indicator-exit arrays `(es, el, ex_s, cnt)` for `MLTA_01..MLTA_06`."""
    f = str(family).strip().upper()
    n = int(ind["n"])
    if n <= 32:
        return np.zeros(n, dtype=np.int8), np.zeros(n, dtype=np.uint8), np.zeros(n, dtype=np.uint8), 0

    sp_ok = ind["sp_ok_cache"].get(max_sp)
    if sp_ok is None:
        sp_ok = np.asarray(ind["sp"], dtype=np.float64) <= float(max_sp)
        ind["sp_ok_cache"][max_sp] = sp_ok

    o, h, l, c = ind["o"], ind["h"], ind["l"], ind["c"]
    ibs = ind["ibs"]
    atr14 = ind["atr14"]
    atr14_p = ind["atr14_pips"]
    o_hr = np.asarray(ind["o_hr"], dtype=np.int8)
    c_hr = np.asarray(ind["c_hr"], dtype=np.int8)
    amax = float(params.get("atr_max", 1.85))
    sl_m = float(params.get("sl_m", 1.5))
    max_sl_p = 220.0 if params.get("sizing_mode", "atr_norm") == "atr_norm" else max_sl_pips_for_symbol(
        str(ind.get("symbol", "")), max_risk_usd=float(params.get("target_risk_usd", DEFAULT_TARGET_RISK_USD))
    )

    base_ok = (
        np.isfinite(atr14)
        & (atr14 > 0.0)
        & np.isfinite(ind["atr_rel"])
        & (ind["atr_rel"] <= amax)
        & (atr14_p * sl_m <= max_sl_p * 2.0)
        & (c_hr < 20)
        & (o_hr < 20)
        & sp_ok
    )

    sig_l = np.zeros(n, dtype=bool)
    sig_s = np.zeros(n, dtype=bool)
    el = np.zeros(n, dtype=bool)
    ex_s = np.zeros(n, dtype=bool)

    if f == "MLTA_01":
        hp = int(params["hma_p"])
        vp = int(params["vi_p"])
        slp_th = float(params["slp_th"])
        vi_th = float(params["vi_th"])
        hs1 = ind[f"l1_hslp_{hp}"]
        hs2 = ind[f"l2_hslp_{hp}"]
        chs = ind[f"comb_hslp_{hp}"]
        pchs = ind[f"pcomb_hslp_{hp}"]
        vd1 = ind[f"l1_vdiff_{vp}"]
        vd2 = ind[f"l2_vdiff_{vp}"]
        fin = np.isfinite(hs1) & np.isfinite(hs2) & np.isfinite(chs) & np.isfinite(pchs) & np.isfinite(vd1) & np.isfinite(vd2)
        sig_l = (
            base_ok & fin
            & (hs1 > slp_th) & (hs2 > slp_th)
            & (vd1 > vi_th) & (vd2 > vi_th)
            & (chs > pchs)
            & (c > o)
            & ind["h4_not_strong_bear"]
        )
        sig_s = (
            base_ok & fin
            & (hs1 < -slp_th) & (hs2 < -slp_th)
            & (vd1 < -vi_th) & (vd2 < -vi_th)
            & (chs < pchs)
            & (c < o)
            & ind["h4_not_strong_bull"]
        )
        el = np.isfinite(chs) & np.isfinite(vd1) & np.isfinite(vd2) & ((chs <= 0.0) | ((vd1 + vd2) <= 0.0))
        ex_s = np.isfinite(chs) & np.isfinite(vd1) & np.isfinite(vd2) & ((chs >= 0.0) | ((vd1 + vd2) >= 0.0))

    elif f == "MLTA_02":
        ma_kind = str(params["ma_kind"]).lower()
        ma_p = int(params["ma_p"])
        fp = int(params["fish_p"])
        dev_th = float(params["dev_th"])
        fish_th = float(params["fish_th"])
        dev_z = ind[f"devz_{ma_kind}_{ma_p}"]
        p_dev_z = ind[f"pdevz_{ma_kind}_{ma_p}"]
        fish = ind[f"t_fish_{fp}"]
        fsig = ind[f"t_fish_sig_{fp}"]
        fin = np.isfinite(dev_z) & np.isfinite(p_dev_z) & np.isfinite(fish) & np.isfinite(fsig)
        ext_l = np.minimum(dev_z, p_dev_z) <= -dev_th
        ext_s = np.maximum(dev_z, p_dev_z) >= dev_th
        sig_l = base_ok & fin & ext_l & (fsig <= -fish_th) & (fish > fsig) & ind["h4_not_strong_bear"]
        sig_s = base_ok & fin & ext_s & (fsig >= fish_th) & (fish < fsig) & ind["h4_not_strong_bull"]
        el = np.isfinite(dev_z) & np.isfinite(fish) & ((dev_z >= 0.0) | (fish >= 0.5))
        ex_s = np.isfinite(dev_z) & np.isfinite(fish) & ((dev_z <= 0.0) | (fish <= -0.5))

    elif f == "MLTA_03":
        lr_p = int(params["lr_p"])
        lr_k = float(params["lr_k"])
        r2_th = float(params["r2_th"])
        chop_th = float(params["chop_th"])
        lead_mode = str(params.get("lead_mode", "direct"))
        tag = f"{lr_p}_{lr_k:.1f}"
        chop = ind["t_chop14"]
        e20 = ind["e20"]
        chop_ok = np.isfinite(chop) & (chop >= chop_th)

        if lead_mode == "direct":
            ldir = ind[f"lead_lrdir_{tag}"]
            lr2 = ind[f"lead_lrr2_{tag}"]
            brk_l = np.isfinite(lr2) & (lr2 >= r2_th) & (ldir == 1)
            brk_s = np.isfinite(lr2) & (lr2 >= r2_th) & (ldir == -1)
        else:
            d1, r21 = ind[f"l1_lrdir_{tag}"], ind[f"l1_lrr2_{tag}"]
            d2, r22 = ind[f"l2_lrdir_{tag}"], ind[f"l2_lrr2_{tag}"]
            ok1 = np.isfinite(r21) & (r21 >= r2_th)
            ok2 = np.isfinite(r22) & (r22 >= r2_th)
            brk_l = ((ok1 & (d1 == 1)) | (ok2 & (d2 == 1))) & ~(ok1 & (d1 == -1)) & ~(ok2 & (d2 == -1))
            brk_s = ((ok1 & (d1 == -1)) | (ok2 & (d2 == -1))) & ~(ok1 & (d1 == 1)) & ~(ok2 & (d2 == 1))

        sig_l = base_ok & chop_ok & brk_l & (c >= o) & ind["h4_not_strong_bear"]
        sig_s = base_ok & chop_ok & brk_s & (c <= o) & ind["h4_not_strong_bull"]
        el = (np.isfinite(e20) & (c < e20)) | (np.isfinite(chop) & (chop <= 36.0) & (c < o))
        ex_s = (np.isfinite(e20) & (c > e20)) | (np.isfinite(chop) & (chop <= 36.0) & (c > o))

    elif f == "MLTA_04":
        av_th = float(params["av_th"])
        div_th = float(params["div_th"])
        pb_k = float(params["pb_k"])
        inval_k = float(params["inval_k"])
        pb_win = int(params["pb_win"])
        leg_av = ind["leg_av_bias"]
        lead_av = ind["lead_av_z"]
        t_z_av = ind["t_z_av"]
        fin = np.isfinite(leg_av) & np.isfinite(lead_av) & np.isfinite(t_z_av) & np.isfinite(atr14) & (atr14 > 0.0)
        av_div = lead_av - t_z_av
        setup_l = fin & (leg_av >= av_th) & ((av_div >= div_th) | (t_z_av <= av_th)) & ind["h4_not_strong_bear"]
        setup_s = fin & (leg_av <= -av_th) & ((av_div <= -div_th) | (t_z_av >= -av_th)) & ind["h4_not_strong_bull"]
        trig_l, trig_s = arm_pullback_limit_entries(
            setup_l, setup_s, o, h, l, c, atr14, pb_k=pb_k, inval_k=inval_k, window=pb_win
        )
        sig_l = base_ok & trig_l
        sig_s = base_ok & trig_s
        el = np.isfinite(leg_av) & np.isfinite(t_z_av) & ((leg_av <= 0.0) | (t_z_av >= leg_av + 0.35))
        ex_s = np.isfinite(leg_av) & np.isfinite(t_z_av) & ((leg_av >= 0.0) | (t_z_av <= leg_av - 0.35))

    elif f == "MLTA_05":
        btag = f"{float(params['brick_mult']):.2f}"
        mode = str(params["mode"])
        ibs_th = float(params["ibs_th"])
        rd1, rd2 = ind[f"l1_rdir_{btag}"], ind[f"l2_rdir_{btag}"]
        rf1, rf2 = ind[f"l1_rflip_{btag}"], ind[f"l2_rflip_{btag}"]
        trd = ind[f"t_rdir_{btag}"]
        both_bull = (rd1 == 1) & (rd2 == 1)
        both_bear = (rd1 == -1) & (rd2 == -1)

        if mode == "flip_catchup":
            prf1 = np.zeros(n, dtype=np.int8)
            prf2 = np.zeros(n, dtype=np.int8)
            if n > 1:
                prf1[1:] = rf1[:-1]
                prf2[1:] = rf2[:-1]
            fresh_bull = (rf1 == 1) | (rf2 == 1) | (prf1 == 1) | (prf2 == 1)
            fresh_bear = (rf1 == -1) | (rf2 == -1) | (prf1 == -1) | (prf2 == -1)
            div_l = (trd != 1) | (np.isfinite(ibs) & (ibs <= ibs_th))
            div_s = (trd != -1) | (np.isfinite(ibs) & (ibs >= (1.0 - ibs_th)))
            sig_l = base_ok & both_bull & fresh_bull & div_l & ind["h4_not_strong_bear"]
            sig_s = base_ok & both_bear & fresh_bear & div_s & ind["h4_not_strong_bull"]
        else:
            sig_l = base_ok & both_bull & ((trd == -1) | (np.isfinite(ibs) & (ibs <= ibs_th))) & (c > o) & ind["h4_not_strong_bear"]
            sig_s = base_ok & both_bear & ((trd == 1) | (np.isfinite(ibs) & (ibs >= (1.0 - ibs_th)))) & (c < o) & ind["h4_not_strong_bull"]

        el = (rd1 == -1) & (rd2 == -1)
        ex_s = (rd1 == 1) & (rd2 == 1)

    elif f == "MLTA_06":
        ss_p = int(params["ss_p"])
        roc_p = int(params["roc_p"])
        roc_th = float(params["roc_th"])
        d1 = ind[f"l1_ss_kama_dir_{ss_p}"]
        d2 = ind[f"l2_ss_kama_dir_{ss_p}"]
        l_roc = ind[f"leg_roc_{roc_p}"]
        t_ss = ind[f"t_ss_{ss_p}"]
        t_kama = ind["t_kama10"]
        fin = np.isfinite(l_roc) & np.isfinite(t_ss) & np.isfinite(t_kama)
        sig_l = base_ok & fin & (d1 == 1) & (d2 == 1) & (l_roc >= roc_th) & (t_ss > t_kama) & (c > o) & ind["h4_bull"]
        sig_s = base_ok & fin & (d1 == -1) & (d2 == -1) & (l_roc <= -roc_th) & (t_ss < t_kama) & (c < o) & ind["h4_bear"]
        el = (np.isfinite(l_roc) & (l_roc <= -0.05)) | (np.isfinite(t_kama) & (c < t_kama))
        ex_s = (np.isfinite(l_roc) & (l_roc >= 0.05)) | (np.isfinite(t_kama) & (c > t_kama))

    else:
        raise ValueError(f"Unknown MLTA family: {family!r}")

    side = str(params.get("side", "both")).strip().lower()
    sig_l, sig_s = apply_side_filter(sig_l, sig_s, side)

    warm = min(n, 32)
    sig_l[:warm] = False
    sig_s[:warm] = False
    sl_f, ss_f, el_f, ex_f = finalize_signals(sig_l, sig_s, el, ex_s)
    es = np.zeros(n, dtype=np.int8)
    es[sl_f] = 1
    es[ss_f] = -1
    return es, el_f, ex_f, int(np.count_nonzero(es))


def compute_mlta_signals(
    family: str,
    ind: Dict[str, Any],
    params: Dict[str, Any],
    max_sp: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    es, el, ex_s, cnt = compute_mlta_raw_entries(family, ind, params, max_sp)
    n = int(ind["n"])
    if n == 0:
        return np.empty(0, dtype=np.int8), np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64), 0

    prof = apply_exit_profile(
        params,
        default_sl=1.5,
        default_tp=3.4,
        default_hold=26,
        default_roll_flat=-1,
        default_cooldown=0,
    )
    el_use, ex_use, stale, ratchet, trail_m, be_trig = _exit_flags_from_mode(prof["exit_mode"], el, ex_s, n)
    sym = str(ind.get("symbol", "")).upper()
    max_sl_p = 220.0 if params.get("sizing_mode", "atr_norm") == "atr_norm" else max_sl_pips_for_symbol(
        sym, max_risk_usd=prof["risk_usd"]
    )
    atr_safe = np.nan_to_num(ind["atr14_pips"], nan=12.0)
    sl_a = np.clip(atr_safe * prof["sl_m"], 7.0, max_sl_p)
    tp_a = np.clip(atr_safe * prof["tp_m"], 10.5, max_sl_p * 3.2)

    comm_p, _ = get_friction_pips(sym) if sym else (0.40, 0.20)
    slip_p = 0.20
    roll_flat = int(params.get("roll_flat", prof["roll_flat"]))
    sigs = build_dynamic_exit_signals_v3(
        es,
        el_use,
        ex_use,
        sl_a,
        tp_a,
        max(5, prof["max_hold"]),
        ind["fri_close"],
        ind["week_end"],
        ind["c_hr"],
        ind["bo"],
        ind["bh"],
        ind["bl"],
        ind["bc"],
        ind["ao"],
        ind["ah"],
        ind["al"],
        ind["ac"],
        ind["atr14"],
        float(ind["ps"]),
        float(comm_p),
        float(slip_p),
        stale,
        ratchet,
        roll_flat,
        trail_m,
        be_trig,
        int(params.get("loss_cd", 0)),
        float(params.get("adv_cut", 0.0)),
        int(params.get("prog_lock", 0)),
    )
    return sigs, sl_a, tp_a, cnt


# ==============================================================================
# 5. M15 Composite Engine (`_merge_composite_m15_kernel_v2`)
# ==============================================================================
def build_mlta_m15_component_arrays(
    m15_ctx: Dict[str, Any],
    comp_spec: Dict[str, Any],
    max_sp: float,
    tf_ind_map: Dict[int, Tuple[Dict[str, Any], Dict[str, Any]]],
    roll_flat: int = -1,
) -> Dict[str, Any]:
    """Maps an `MLTA_*` component (`tf <= 480m`) causally onto M15 bar-close timestamps."""
    tf_min = int(comp_spec["tf"])
    fam = str(comp_spec["family"]).upper()
    params = dict(comp_spec["params"])
    ctx_k, ind_k = tf_ind_map[tf_min]

    es_k, el_k, exs_k, _ = compute_mlta_raw_entries(fam, ind_k, params, max_sp)
    prof = apply_exit_profile(
        params,
        default_sl=1.5,
        default_tp=3.4,
        default_hold=26,
        default_roll_flat=roll_flat,
        default_cooldown=0,
    )
    el_use, ex_use, stale, ratchet, trail_m, be_trig = _exit_flags_from_mode(
        prof["exit_mode"], el_k, exs_k, int(ctx_k["n"])
    )

    sym = str(m15_ctx.get("symbol", "")).upper()
    ps = float(m15_ctx["ps"])
    max_sl_p = 220.0 if params.get("sizing_mode", "atr_norm") == "atr_norm" else max_sl_pips_for_symbol(
        sym, max_risk_usd=prof["risk_usd"]
    )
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
    elif n15 > 0 and len(ctx_k["cm"]) > 0:
        bms_k = ctx_k["cm"]
        pos = np.searchsorted(bms15, bms_k, side="left")
        pos_clamped = np.minimum(pos, n15 - 1)
        diff_ms = bms15[pos_clamped] - bms_k
        valid_m = (pos < n15) & ((diff_ms == 0) | ((diff_ms > 0) & (diff_ms <= 60 * 60_000)))
        idx15 = pos[valid_m]
        if len(idx15) > 1:
            keep = np.concatenate(([True], idx15[1:] > idx15[:-1]))
            idx15 = idx15[keep]
            src_idx = np.where(valid_m)[0][keep]
        else:
            src_idx = np.where(valid_m)[0]
        es15[idx15] = es_k[src_idx]
        el15[idx15] = el_use[src_idx]
        exs15[idx15] = ex_use[src_idx]
        sl15[idx15] = sl_k[src_idx]
        tp15[idx15] = tp_k[src_idx]
        atr15[idx15] = atr_px_k[src_idx]

    scale = max(1, tf_min // 15)
    return {
        "es": es15,
        "el": el15,
        "exs": exs15,
        "sl": sl15,
        "tp": tp15,
        "atr": atr15,
        "mh": int(max(5, prof["max_hold"]) * scale),
        "stale": int(stale * scale),
        "ratchet": int(ratchet),
        "roll_flat": int(roll_flat),
        "trail": float(trail_m),
        "be_trig": float(be_trig),
        "adv_cut": float(params.get("adv_cut", 0.0)),
        "prog_lock": int(params.get("prog_lock", 0)),
    }


def compute_mlta_composite_m15_signals(
    m15_ctx: Dict[str, Any],
    comp_specs: List[Dict[str, Any]],
    max_sp: float,
    tf_ind_map: Dict[int, Tuple[Dict[str, Any], Dict[str, Any]]],
    precomp_list: Optional[List[Dict[str, Any]]] = None,
    enable_trail: bool = True,
    loss_cd: int = 0,
    adv_cut: float = 0.0,
    roll_flat: int = -1,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if precomp_list is None:
        precomp_list = [
            build_mlta_m15_component_arrays(m15_ctx, sp, max_sp, tf_ind_map, roll_flat=roll_flat)
            for sp in comp_specs
        ]
    n15 = int(m15_ctx["n"])
    if not precomp_list or n15 == 0:
        return np.zeros(n15, dtype=np.int8), np.zeros(n15, dtype=np.float64), np.zeros(n15, dtype=np.float64)

    k_cnt = len(precomp_list)
    es_mat = np.vstack([p["es"] for p in precomp_list]).astype(np.int8)
    el_mat = np.vstack([p["el"] for p in precomp_list]).astype(np.uint8)
    exs_mat = np.vstack([p["exs"] for p in precomp_list]).astype(np.uint8)
    sl_mat = np.vstack([p["sl"] for p in precomp_list]).astype(np.float64)
    tp_mat = np.vstack([p["tp"] for p in precomp_list]).astype(np.float64)
    atr_mat = np.vstack([p["atr"] for p in precomp_list]).astype(np.float64)
    mh_arr = np.asarray([p["mh"] for p in precomp_list], dtype=np.int32)
    stale_arr = np.asarray([p["stale"] for p in precomp_list], dtype=np.int32)
    ratch_arr = np.asarray([p["ratchet"] for p in precomp_list], dtype=np.int8)
    roll_arr = np.full(k_cnt, int(roll_flat), dtype=np.int8)

    if enable_trail:
        trail_arr = np.asarray(
            [float(p.get("trail", 0.0)) if float(p.get("trail", 0.0)) > 0.0 else 2.2 for p in precomp_list],
            dtype=np.float64,
        )
    else:
        trail_arr = np.zeros(k_cnt, dtype=np.float64)

    be_trig_arr = np.asarray([p.get("be_trig", 1.25) for p in precomp_list], dtype=np.float64)
    adv_cut_arr = np.asarray([p.get("adv_cut", 0.0) for p in precomp_list], dtype=np.float64)
    prog_lock_arr = np.asarray([p.get("prog_lock", 0) for p in precomp_list], dtype=np.int8)

    ps = float(m15_ctx["ps"])
    sym = str(m15_ctx.get("symbol", "")).upper()
    comm_p, _ = get_friction_pips(sym) if sym else (0.40, 0.20)
    slip_p = 0.20
    bo15, bh15, bl15, bc15 = m15_ctx["bo"], m15_ctx["bh"], m15_ctx["bl"], m15_ctx["bc"]
    ao15, ah15, al15, ac15 = m15_ctx["ao"], m15_ctx["ah"], m15_ctx["al"], m15_ctx["ac"]
    fri_close = m15_ctx.get("fri_close", np.zeros(n15, dtype=np.uint8))
    c_dow15 = m15_ctx["c_dow"] if "c_dow" in m15_ctx else m15_ctx["bars"].index.dayofweek.to_numpy(np.int8)

    return _merge_composite_m15_kernel_v2(
        es_mat,
        el_mat,
        exs_mat,
        sl_mat,
        tp_mat,
        atr_mat,
        mh_arr,
        stale_arr,
        ratch_arr,
        roll_arr,
        trail_arr,
        be_trig_arr,
        adv_cut_arr,
        prog_lock_arr,
        fri_close,
        m15_ctx["week_end"],
        m15_ctx["c_hr"],
        c_dow15,
        bo15,
        bh15,
        bl15,
        bc15,
        ao15,
        ah15,
        al15,
        ac15,
        ps,
        float(comm_p),
        float(slip_p),
        int(loss_cd),
        float(adv_cut),
        0,
        0,
    )


# ==============================================================================
# 6. Runtime Tick Context, Standalone & Composite Execution, Renderer, Gate-0
# ==============================================================================
def _build_tick_ctx_for_tf(
    base_bars: pd.DataFrame,
    target_symbol: str,
    tf_min: int,
    ps: float,
) -> Dict[str, Any]:
    """Constructs strictly causal OHLC + H1/H4 regime context dict from M15 `base_bars`."""
    bars = base_bars if int(tf_min) == 15 else resample_causal_bars(base_bars, timeframe_min=int(tf_min), pip_size=ps)
    if bars.empty:
        return {"n": 0, "tf": int(tf_min), "ps": ps, "symbol": target_symbol, "bars": bars}

    n_bars = len(bars)
    o = bars["open"].to_numpy(np.float64)
    h = bars["high"].to_numpy(np.float64)
    l = bars["low"].to_numpy(np.float64)
    c = bars["close"].to_numpy(np.float64)
    sp = np.maximum(bars["spread_pips"].to_numpy(np.float64), 0.1)
    vol = bars["vol"].to_numpy(np.float64) if "vol" in bars.columns else np.ones(n_bars, dtype=np.float64)
    o_hr = get_session_hours(bars, int(tf_min)).astype(np.int8)
    c_hr = bars.index.hour.to_numpy(np.int8)
    c_dow = bars.index.dayofweek.to_numpy(np.int8)
    bms = bars["close_time_ms"].to_numpy(np.int64)
    if int(tf_min) >= 120:
        fri_close, week_end = _compute_fx_swing_week_end(bms, c_dow, c_hr, int(tf_min))
    else:
        fri_close, week_end = compute_causal_week_end(bms, c_dow, c_hr)

    half_sp = 0.5 * sp * ps
    wick_pad = 0.20 * sp * ps
    bo, bh, bl, bc = o - half_sp, h - half_sp, l - half_sp - wick_pad, c - half_sp
    ao, ah, al, ac = o + half_sp, h + half_sp + wick_pad, l + half_sp, c + half_sp

    h1 = bars if int(tf_min) == 60 else resample_causal_bars(base_bars, timeframe_min=60, pip_size=ps)
    if h1.empty:
        atr_rel = np.ones(n_bars, dtype=np.float64)
    else:
        h1_h, h1_l, h1_c = h1["high"].to_numpy(np.float64), h1["low"].to_numpy(np.float64), h1["close"].to_numpy(np.float64)
        h1_df = pd.DataFrame(
            {"atr_rel": atr(h1_h, h1_l, h1_c, 14) / np.maximum(atr(h1_h, h1_l, h1_c, 50), 1e-9)},
            index=h1.index,
        )
        atr_rel = (h1_df if int(tf_min) == 60 else align_htf_to_ltf(bars, h1_df))["atr_rel"].fillna(1.0).to_numpy(np.float64)

    h4 = bars if int(tf_min) == 240 else resample_causal_bars(base_bars, timeframe_min=240, pip_size=ps)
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
        h4_al = h4_df if int(tf_min) == 240 else align_htf_to_ltf(bars, h4_df)
        h4_e20 = h4_al["h4_e20"].to_numpy(np.float64)
        h4_e50 = h4_al["h4_e50"].to_numpy(np.float64)
        h4_e90 = h4_al["h4_e90"].to_numpy(np.float64)
        h4_adx14 = h4_al["h4_adx14"].to_numpy(np.float64)
        h4_atr = h4_al["h4_atr"].to_numpy(np.float64)

    h4_slope = (h4_e20 - h4_e50) / np.maximum(h4_atr * ps, 1e-9)
    d1_slope = (h4_e20 - h4_e90) / np.maximum(h4_atr * ps, 1e-9)
    return {
        "symbol": target_symbol,
        "n": n_bars,
        "tf": int(tf_min),
        "ps": ps,
        "bars": bars,
        "cm": bms,
        "o": o,
        "h": h,
        "l": l,
        "c": c,
        "sp": sp,
        "vol": vol,
        "bo": bo,
        "bh": bh,
        "bl": bl,
        "bc": bc,
        "ao": ao,
        "ah": ah,
        "al": al,
        "ac": ac,
        "o_hr": o_hr,
        "c_hr": c_hr,
        "c_dow": c_dow,
        "fri_close": fri_close,
        "week_end": week_end,
        "atr_rel": atr_rel,
        "er20": efficiency_ratio(c, 20),
        "h4_adx14": h4_adx14,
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


def run_standalone_mlta_multipair(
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

    t_sym = validate_target_symbol(target_symbol)
    base_bars = build_causal_time_bars(ticks, timeframe_min=15, pip_size=pip_size)
    if base_bars.empty:
        return np.zeros(n_ticks, dtype=np.int8), np.zeros(n_ticks, dtype=np.float64), np.zeros(n_ticks, dtype=np.float64)

    ctx = _build_tick_ctx_for_tf(base_bars, t_sym, int(tf_min), pip_size)
    if int(ctx["n"]) <= 32:
        return np.zeros(n_ticks, dtype=np.int8), np.zeros(n_ticks, dtype=np.float64), np.zeros(n_ticks, dtype=np.float64)

    aligned, ext_idx, n_pre = align_legs_to_bars(ctx["bars"], peer_m15_panel, tf_min=int(tf_min), target_symbol=t_sym)
    feats = compute_mlta_feature_bundle(aligned, ext_idx, t_sym, n_pre=n_pre)
    ind = precompute_mlta_indicators(ctx, feats)
    bar_sigs, bar_sl, bar_tp, _ = compute_mlta_signals(family, ind, params, max_spread)
    return _map_bars_to_ticks(ticks, ctx["cm"], bar_sigs, bar_sl, bar_tp, pip_size, max_spread)


def run_composite_mlta_multipair(
    ticks: np.ndarray,
    peer_m15_panel: pd.DataFrame,
    target_symbol: str,
    components: List[Dict[str, Any]],
    max_spread: float,
    pip_size: float,
    enable_trail: bool = True,
    loss_cd: int = 0,
    adv_cut: float = 0.0,
    roll_flat: int = -1,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_ticks = len(ticks)
    if n_ticks == 0 or peer_m15_panel is None or len(peer_m15_panel) == 0 or not components:
        return np.zeros(n_ticks, dtype=np.int8), np.zeros(n_ticks, dtype=np.float64), np.zeros(n_ticks, dtype=np.float64)

    t_sym = validate_target_symbol(target_symbol)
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
        aligned_k, ext_idx_k, n_pre_k = align_legs_to_bars(ctx_k["bars"], peer_m15_panel, tf_min=tf_k, target_symbol=t_sym)
        feats_k = compute_mlta_feature_bundle(aligned_k, ext_idx_k, t_sym, n_pre=n_pre_k)
        ind_k = precompute_mlta_indicators(ctx_k, feats_k)
        tf_ind_map[tf_k] = (ctx_k, ind_k)

    bar_sigs, bar_sl, bar_tp = compute_mlta_composite_m15_signals(
        m15_ctx,
        components,
        max_spread,
        tf_ind_map=tf_ind_map,
        enable_trail=enable_trail,
        loss_cd=loss_cd,
        adv_cut=adv_cut,
        roll_flat=roll_flat,
    )
    return _map_bars_to_ticks(ticks, m15_ctx["cm"], bar_sigs, bar_sl, bar_tp, pip_size, max_spread)


def render_mlta_strategy(cand: Dict[str, Any]) -> str:
    """Renders standalone or composite `.py` implementing `Strategy.generate_signals_multipair`."""
    symbol = validate_target_symbol(str(cand["symbol"]))
    cid = str(cand["candidate_id"])
    family = str(cand["family"]).upper()
    tf_min = int(cand["tf"])
    max_sp = float(cand.get("max_spread", DEFAULT_SPREAD_LIMITS.get(symbol, 3.5)))
    t_risk = float(cand.get("target_risk_usd", DEFAULT_TARGET_RISK_USD))
    min_lot_v = float(cand.get("min_lot", 0.04))
    max_lot_v = float(cand.get("max_lot", 0.50))
    is_comp = bool(family.startswith("MLTA_COMP") or "components" in cand)
    fam_name = str(cand.get("family_name", MLTA_FAMILY_NAMES.get(family, family)))
    req_peers = [symbol] + list(TARGET_LEG_SPECS[symbol]["direct_peers"])

    if is_comp:
        specs = [{"family": c["family"], "tf": int(c["tf"]), "params": dict(c["params"])} for c in cand["components"]]
        enable_trail = bool(cand.get("enable_trail", True))
        loss_cd = int(cand.get("loss_cd", 0))
        adv_cut = float(cand.get("adv_cut", 0.0))
        roll_flat = int(cand.get("roll_flat", -1))
        meta_block = (
            f"COMPONENTS: List[Dict[str, Any]] = {specs!r}\n"
            f"ENABLE_TRAIL: bool = {enable_trail!r}\n"
            f"LOSS_CD: int = {loss_cd!r}\n"
            f"ADV_CUT: float = {adv_cut!r}\n"
            f"ROLL_FLAT: int = {roll_flat!r}"
        )
        body_call = (
            "        return run_composite_mlta_multipair(\n"
            "            ticks=ticks,\n"
            "            peer_m15_panel=peer_m15_panel,\n"
            "            target_symbol=sym,\n"
            "            components=COMPONENTS,\n"
            "            max_spread=self.max_spread,\n"
            "            pip_size=ps,\n"
            "            enable_trail=ENABLE_TRAIL,\n"
            "            loss_cd=LOSS_CD,\n"
            "            adv_cut=ADV_CUT,\n"
            "            roll_flat=ROLL_FLAT,\n"
            "        )"
        )
        run_import = "run_composite_mlta_multipair"
    else:
        params = dict(cand["params"])
        meta_block = f"PARAMS: Dict[str, Any] = {params!r}"
        body_call = (
            "        return run_standalone_mlta_multipair(\n"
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
        run_import = "run_standalone_mlta_multipair"

    return f'''#!/usr/bin/env python3
"""Standalone Causal Major-Leg Multi-Pair TA Strategy: {cid} ({symbol} {family} M{tf_min})"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

from tick_engine.core.config import PIP_SIZES, PIP_VALUES_USD
from ta_edge_sop.four_frontiers.major_leg_ta_miner import {run_import}

STRATEGY_TYPE = "MULTIPAIR_MAJOR_LEG_TA"
FAMILY = {family!r}
FAMILY_NAME = {fam_name!r}
REQUIRED_PEERS = {req_peers!r}
{meta_block}


class MajorLegTaStrategy:
    name = {cid!r}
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


Strategy = MajorLegTaStrategy
'''


def synthesize_mlta_test_streams(
    n_ticks: int = 8640,
    step_ms: int = 900_000,
    seed: int = 2026,
    start_ts_iso: str = "2025-01-06T00:00:00Z",
) -> Tuple[Dict[str, np.ndarray], pd.DataFrame]:
    """
    Synthesizes deterministic weekday-paced `ALLOWED_9_FX` tick streams and M15 close panel
    covering trends, compressions, exhaustion snapbacks, pullbacks, and Renko flips so
    every `MLTA_01..MLTA_06` family emits valid causal signals across `120..480m`.
    """
    rng = np.random.default_rng(seed)
    ts_list: List[int] = []
    cur_ts = int(pd.Timestamp(start_ts_iso).timestamp() * 1000)
    while len(ts_list) < n_ticks:
        dt = pd.Timestamp(cur_ts, unit="ms", tz="UTC")
        if dt.dayofweek < 5:
            ts_list.append(cur_ts)
        cur_ts += int(step_ms)
    ts = np.asarray(ts_list, dtype=np.int64)
    t = np.linspace(0.0, 26.0 * np.pi, n_ticks)
    idx_ar = np.arange(n_ticks, dtype=np.float64)

    # Alternating compression + directional burst envelopes so CHOP, LinReg, AVWAP, Renko, Fisher all fire
    burst_env = np.where((idx_ar % 640) < 220, 0.35, 1.35)
    pb_wave = 0.0022 * np.sin(0.95 * t) * np.where((idx_ar % 32) < 6, -1.0, 1.0)

    majors_cfg = {
        "EURUSD": (1.09, 1.00, 0.2),
        "GBPUSD": (1.28, 1.43, 1.8),
        "USDCHF": (0.88, 1.17, 0.9),
        "AUDUSD": (0.66, 1.71, 2.5),
    }
    nzdusd_wave = 0.60 * np.exp(
        0.022 * burst_env * np.sin(1.29 * t + 3.1)
        + 0.009 * np.cos(3.3 * t + 0.7)
        + pb_wave
        + np.cumsum(rng.normal(0.0, 0.00028, n_ticks))
    )

    mid_map: Dict[str, np.ndarray] = {}
    for sym, (base_p, freq, ph) in majors_cfg.items():
        rw = np.cumsum(rng.normal(0.0, 0.00030, n_ticks))
        wave = (
            0.024 * burst_env * np.sin(freq * t + ph)
            + 0.008 * np.cos(2.7 * freq * t + 0.5 * ph)
            + pb_wave
        )
        mid_map[sym] = base_p * np.exp(rw + wave)

    # Crosses track triangular USD legs with realistic lag, compression phases, and exhaustion spikes
    def _lag(arr: np.ndarray, k: int) -> np.ndarray:
        if k <= 0:
            return arr
        out = np.empty_like(arr)
        out[:k] = arr[0]
        out[k:] = arr[:-k]
        return out

    cross_jitter = {
        "EURGBP": 0.0055 * np.sin(2.9 * t + 0.4) + 0.0028 * np.cos(7.5 * t) + np.cumsum(rng.normal(0.0, 0.00022, n_ticks)),
        "EURCHF": 0.0055 * np.sin(3.1 * t + 1.1) + 0.0028 * np.cos(7.1 * t) + np.cumsum(rng.normal(0.0, 0.00022, n_ticks)),
        "AUDNZD": 0.0060 * np.sin(3.3 * t + 1.9) + 0.0030 * np.cos(6.7 * t) + np.cumsum(rng.normal(0.0, 0.00024, n_ticks)),
        "GBPNZD": 0.0065 * np.sin(2.7 * t + 2.4) + 0.0032 * np.cos(6.9 * t) + np.cumsum(rng.normal(0.0, 0.00025, n_ticks)),
        "NZDCHF": 0.0060 * np.sin(3.5 * t + 0.8) + 0.0030 * np.cos(7.3 * t) + np.cumsum(rng.normal(0.0, 0.00024, n_ticks)),
    }
    mid_map["EURGBP"] = (_lag(mid_map["EURUSD"], 4) / _lag(mid_map["GBPUSD"], 2)) * np.exp(cross_jitter["EURGBP"])
    mid_map["EURCHF"] = (_lag(mid_map["EURUSD"], 4) * _lag(mid_map["USDCHF"], 2)) * np.exp(cross_jitter["EURCHF"])
    mid_map["AUDNZD"] = (_lag(mid_map["AUDUSD"], 4) / _lag(nzdusd_wave, 2)) * np.exp(cross_jitter["AUDNZD"])
    mid_map["GBPNZD"] = (_lag(mid_map["GBPUSD"], 4) / _lag(nzdusd_wave, 2)) * np.exp(cross_jitter["GBPNZD"])
    mid_map["NZDCHF"] = (_lag(nzdusd_wave, 4) * _lag(mid_map["USDCHF"], 2)) * np.exp(cross_jitter["NZDCHF"])

    ticks_map: Dict[str, np.ndarray] = {}
    m15_closes: Dict[str, pd.Series] = {}
    for sym in ALLOWED_9_FX:
        ps = float(PIP_SIZES[sym])
        mid = mid_map[sym]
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


def smoke_test_mlta_strategy(
    code_str: str,
    symbol: str,
    ticks_map: Optional[Dict[str, np.ndarray]] = None,
    peer_m15_panel: Optional[pd.DataFrame] = None,
    max_signals: int = 4,
    require_nonzero: bool = False,
) -> Dict[str, Any]:
    """
    Multi-Pair Gate-0 Prefix-Truncation Audit:
      - `ast.parse` + in-memory compile
      - Verifies `compute_lots` & `generate_signals(ticks, None)` zero-fallback
      - Truncates BOTH `ticks[:idx+1]` and `peer_m15_panel.loc[<= t_cut]` and checks 0 violations.
    """
    sym = validate_target_symbol(symbol)
    ast.parse(code_str)
    ns: Dict[str, Any] = {"__name__": f"mlta_gate0_{sym}", "__file__": str(ROOT_DIR / "v5.2" / f"mlta_g0_{sym}.py")}
    exec(compile(code_str, f"<mlta_g0_{sym}>", "exec"), ns)
    strat_cls = ns.get("Strategy")
    if strat_cls is None:
        raise ValueError("Rendered strategy missing `Strategy` alias")

    ps = float(PIP_SIZES[sym])
    inst = strat_cls(symbol=sym, asset=sym, pip_size=ps)
    lots_chk = float(inst.compute_lots(40.0))
    if not (float(inst.min_lot) <= lots_chk <= float(inst.max_lot)):
        return {"ok": False, "emitted_signals": 0, "tested_signals": 0, "violations": 1, "details": [f"bad_lots={lots_chk}"]}

    if ticks_map is None or peer_m15_panel is None:
        ticks_map, peer_m15_panel = synthesize_mlta_test_streams()

    ticks = ticks_map[sym]
    z0, z1, z2 = inst.generate_signals(ticks[: min(32, len(ticks))], None)
    if np.any(z0 != 0) or np.any(z1 != 0) or np.any(z2 != 0):
        return {"ok": False, "emitted_signals": 0, "tested_signals": 0, "violations": 1, "details": ["non_zero_without_peers"]}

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
        inst_p = strat_cls(symbol=sym, asset=sym, pip_size=ps)
        r2 = inst_p.generate_signals_multipair(t_sub, p_sub, sym)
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
# 7. Existing Strategy Overlap & Sequential Blind Dual-Era Raw-Tick Holdout
# ==============================================================================
def _m15_seg_to_ohlc_ticks(ctx: Dict[str, Any], ps: float) -> np.ndarray:
    n = int(ctx["n"])
    if n == 0:
        return np.empty(0, dtype=TICK_DTYPE)
    cm = np.asarray(ctx["cm"], dtype=np.int64)
    o = np.asarray(ctx["o"], dtype=np.float64)
    h = np.asarray(ctx["h"], dtype=np.float64)
    l = np.asarray(ctx["l"], dtype=np.float64)
    c = np.asarray(ctx["c"], dtype=np.float64)
    half_sp = 0.5 * np.asarray(ctx["sp"], dtype=np.float64) * float(ps)

    ts = np.empty(n * 4, dtype=np.int64)
    mid = np.empty(n * 4, dtype=np.float64)
    hs = np.repeat(half_sp, 4)

    ts[0::4] = cm - 14 * 60_000
    ts[1::4] = cm - 10 * 60_000
    ts[2::4] = cm - 5 * 60_000
    ts[3::4] = cm - 1000
    mid[0::4] = o
    mid[1::4] = h
    mid[2::4] = l
    mid[3::4] = c

    t_arr = np.zeros(n * 4, dtype=TICK_DTYPE)
    t_arr["timestamp"] = ts
    t_arr["bid"] = mid - hs
    t_arr["ask"] = mid + hs
    return t_arr


def _load_existing_seeds_safe(
    sym: str,
    strat_dir: Optional[Path],
    input_root: Path,
    m15_segs: List[Dict[str, Any]],
    seg_panels: Dict[int, Dict[str, pd.DataFrame]],
) -> Dict[str, List[Dict[str, Any]]]:
    seeds_map: Dict[str, List[Dict[str, Any]]] = {}
    candidates: List[Path] = [ROOT_DIR / "results" / "ta_edge_sop" / "existing_verified_discovery_ts.json"]
    env_p = os.environ.get("TA_FLEET_SEEDS_JSON", "").strip()
    if env_p:
        candidates.insert(0, Path(env_p))
    if input_root.exists():
        try:
            for dirpath, _dirnames, filenames in os.walk(input_root, followlinks=True):
                if "existing_verified_discovery_ts.json" in filenames:
                    candidates.append(Path(dirpath) / "existing_verified_discovery_ts.json")
        except Exception:
            pass
    for p in candidates:
        try:
            if p.is_file():
                data = json.loads(p.read_text(encoding="utf-8"))
                by_sym = data.get("by_symbol", data) if isinstance(data, dict) else {}
                if isinstance(by_sym, dict):
                    for k, v in by_sym.items():
                        if isinstance(v, list):
                            seeds_map.setdefault(str(k).upper(), []).extend(v)
                    break
        except Exception:
            continue

    if strat_dir is not None and m15_segs:
        sym_u = sym.upper()
        sym_dir = strat_dir / sym_u
        if sym_dir.is_dir():
            ps = float(PIP_SIZES[sym_u])
            seg_ticks = [_m15_seg_to_ohlc_ticks(ctx, ps) for ctx in m15_segs]
            seg_close_panels: List[pd.DataFrame] = []
            for si in range(len(m15_segs)):
                cols = {s: df["close"] for s, df in seg_panels[si].items() if "close" in df.columns}
                p_df = pd.DataFrame(cols).sort_index().ffill()
                p_df.index = pd.to_datetime(p_df.index).as_unit("ms")
                seg_close_panels.append(p_df)

            for py_file in sorted(sym_dir.glob("*.py")):
                try:
                    code_str = py_file.read_text(encoding="utf-8")
                    ns: Dict[str, Any] = {"__name__": f"mlta_ex_{py_file.stem}", "__file__": str(py_file)}
                    exec(compile(code_str, str(py_file), "exec"), ns)
                    scls = ns.get("Strategy")
                    if scls is None:
                        continue
                    inst = scls(symbol=sym_u, asset=sym_u, pip_size=ps)
                    ts_list: List[int] = []
                    is_mp = bool(getattr(inst, "is_multipair", False) and hasattr(inst, "generate_signals_multipair"))
                    for si, t_arr in enumerate(seg_ticks):
                        if len(t_arr) == 0:
                            continue
                        if is_mp:
                            sigs, _, _ = inst.generate_signals_multipair(t_arr, seg_close_panels[si], sym_u)
                        else:
                            sigs, _, _ = inst.generate_signals(t_arr)
                        en_m = (sigs == 1) | (sigs == -1)
                        if np.any(en_m):
                            ts_list.extend(t_arr["timestamp"][en_m].astype(np.int64).tolist())
                    if ts_list:
                        seeds_map.setdefault(sym_u, []).append(
                            {"strategy_id": py_file.stem, "entry_ts": ts_list}
                        )
                except Exception as exc:
                    print(f"  [EXISTING OVERLAP SKIP] {py_file.name}: {exc}", flush=True)

    return seeds_map


def _load_chunk_ticks_safe(era_dir: Path, chunk_weeks: List[int], warmup_weeks: int = WARMUP_PREV_WEEKS) -> Tuple[np.ndarray, int]:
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


def _build_era_peer_cache_seq(
    peers: Sequence[str],
    vault_dirs: Dict[str, Path],
    era_sub: str,
    weeks_needed: List[int],
) -> Dict[Tuple[str, int], pd.Series]:
    week_cache: Dict[Tuple[str, int], pd.Series] = {}
    for peer in peers:
        p_dir = vault_dirs.get(peer)
        if p_dir is None:
            raise FileNotFoundError(f"Cannot locate raw 10yr ticks for peer {peer}")
        era_dir = p_dir / era_sub
        ps = float(PIP_SIZES[peer])
        for w in weeks_needed:
            wp = _find_week_file(era_dir, int(w))
            if wp is None:
                continue
            ticks = _safe_load_ticks(wp)
            if len(ticks) == 0:
                continue
            bars = build_causal_time_bars(ticks, timeframe_min=15, pip_size=ps)
            if not bars.empty:
                week_cache[(peer, int(w))] = bars["close"].astype(np.float64)
    return week_cache


def _assemble_chunk_panel(
    peers: Sequence[str],
    week_cache: Dict[Tuple[str, int], pd.Series],
    chunk_weeks: List[int],
    warmup_weeks: int = WARMUP_PREV_WEEKS,
) -> pd.DataFrame:
    first_w = int(chunk_weeks[0])
    req_weeks = list(range(max(1, first_w - int(warmup_weeks)), first_w)) + [int(w) for w in chunk_weeks]
    cols: Dict[str, pd.Series] = {}
    for peer in peers:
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


def evaluate_mlta_holdout(
    symbol: str,
    finalists: List[Dict[str, Any]],
    vault_dirs: Dict[str, Path],
    target_risk_usd: float = DEFAULT_TARGET_RISK_USD,
) -> None:
    """
    Strictly sequential (`workers=1`) Blind Dual-Era Raw-Tick Holdout:
      - `WARMUP_PREV_WEEKS = 8`, `HOLDOUT_CHUNK_WEEKS = 20`
      - `1.0x` baseline spread (`0.20p` slip) + `1.35x` widened spread (`0.35p` slip)
      - `_safe_load_ticks`, `run_matching_loop(..., enforce_subsequent_tick=True)`
      - Graded via `grade_dual_era_viability(..., stage='HOLDOUT')`.
    """
    if not finalists:
        return
    sym = validate_target_symbol(symbol)
    sym_dir = vault_dirs[sym]
    ps = float(PIP_SIZES[sym])
    pip_val = float(PIP_VALUES_USD[sym])
    comm_p, _ = get_friction_pips(sym)
    needed_peers = [sym] + list(TARGET_LEG_SPECS[sym]["direct_peers"])

    sp_file = sym_dir / "split_10yr_100_100.json"
    if sp_file.is_file():
        raw_sp = json.loads(sp_file.read_text(encoding="utf-8"))
        era_items = [(k, v) for k, v in raw_sp.items() if str(k).startswith("era_") and isinstance(v, dict)]
        if not era_items and isinstance(raw_sp.get("eras"), dict):
            era_items = [(k, v) for k, v in raw_sp["eras"].items() if isinstance(v, dict)]
        era_items.sort(key=lambda kv: (str((kv[1].get("date_range") or [""])[0]), kv[0]))
        era_specs = (
            ("holdout_15_19", era_items[0][0], sorted(int(w) for w in era_items[0][1]["holdout_weeks"])),
            ("holdout_21_26", era_items[1][0], sorted(int(w) for w in era_items[1][1]["holdout_weeks"])),
        )
    else:
        era_specs = (
            ("holdout_15_19", "era_2015_2019", list(range(81, 181))),
            ("holdout_21_26", "era_2021_2026", list(range(101, 201))),
        )

    compiled: List[Tuple[Dict[str, Any], Any]] = []
    for f in finalists:
        cid = str(f["candidate_id"])
        ns: Dict[str, Any] = {"__name__": f"mlta_ho_{cid}", "__file__": str(ROOT_DIR / "v5.2" / f"{cid}.py")}
        exec(compile(f["code_str"], f"<{cid}>", "exec"), ns)
        compiled.append((f, ns["Strategy"](symbol=sym, asset=sym, pip_size=ps)))

    for era_key, era_sub, weeks in era_specs:
        era_dir = sym_dir / era_sub
        chunks = [weeks[i : i + HOLDOUT_CHUNK_WEEKS] for i in range(0, len(weeks), HOLDOUT_CHUNK_WEEKS)]
        req_all = sorted({
            w for ch in chunks for w in (list(range(max(1, ch[0] - WARMUP_PREV_WEEKS), ch[0])) + ch)
        })
        week_cache = _build_era_peer_cache_seq(needed_peers, vault_dirs, era_sub, req_all)

        agg: Dict[str, Dict[str, Any]] = {
            str(f["candidate_id"]): {
                "p_base": [],
                "ts_base": [],
                "ex_base": [],
                "sl_base": [],
                "p_st": [],
                "ex_st": [],
                "sl_st": [],
                "t_risk": float(f.get("target_risk_usd", target_risk_usd)),
                "min_lot": float(f.get("min_lot", 0.04)),
                "max_lot": float(f.get("max_lot", 0.50)),
            }
            for f in finalists
        }

        for ch in chunks:
            ticks, w_cnt = _load_chunk_ticks_safe(era_dir, ch, warmup_weeks=WARMUP_PREV_WEEKS)
            if len(ticks) <= 500 or len(ticks) <= w_cnt:
                continue
            min_entry_ts = int(ticks["timestamp"][w_cnt]) if 0 < w_cnt < len(ticks) else 0
            peer_panel = _assemble_chunk_panel(needed_peers, week_cache, ch, warmup_weeks=WARMUP_PREV_WEEKS)

            for f, inst in compiled:
                cid = str(f["candidate_id"])
                sigs, sl_a, tp_a = inst.generate_signals_multipair(ticks, peer_panel, sym)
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
                        entry_slippage_pips=0.20,
                        min_entry_timestamp=min_entry_ts,
                        enforce_subsequent_tick=True,
                    )
                    if len(tr) > 0:
                        agg[cid]["p_base"].extend(tr["pips"].astype(np.float64).tolist())
                        agg[cid]["ts_base"].extend(tr["entry_time"].astype(np.int64).tolist())
                        agg[cid]["ex_base"].extend(tr["exit_time"].astype(np.int64).tolist())
                        sig_m = (sigs == 1) | (sigs == -1)
                        sl_map = dict(zip(ticks["timestamp"][sig_m].tolist(), sl_a[sig_m].tolist()))
                        agg[cid]["sl_base"].extend([float(sl_map.get(int(st), 30.0)) for st in tr["signal_time"]])

            ticks_st = _widen_spread(ticks, 1.35)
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
                        ticks=ticks_st,
                        signals=sigs_st,
                        pip_size=ps,
                        sl_pips=sl_st,
                        tp_pips=tp_st,
                        use_slippage=True,
                        close_at_end=True,
                        commission_pips=comm_p,
                        entry_slippage_pips=0.35,
                        min_entry_timestamp=min_entry_ts,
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

        yrs = max(len(weeks) / 52.0, 0.25)
        for f in finalists:
            cid = str(f["candidate_id"])
            rec = agg[cid]
            p_arr = np.asarray(rec["p_base"], dtype=np.float64)
            st_arr = np.asarray(rec["p_st"], dtype=np.float64)
            sl_arr = np.asarray(rec["sl_base"], dtype=np.float64)
            sl_st_arr = np.asarray(rec["sl_st"], dtype=np.float64)
            f[era_key] = compute_account_metrics(
                p_arr,
                sym,
                years=yrs,
                entry_sl_pips=sl_arr,
                target_risk_usd=rec["t_risk"],
                min_lot=rec["min_lot"],
                max_lot=rec["max_lot"],
            )
            f[f"{era_key}_stress"] = compute_account_metrics(
                st_arr,
                sym,
                years=yrs,
                entry_sl_pips=sl_st_arr,
                target_risk_usd=rec["t_risk"],
                min_lot=rec["min_lot"],
                max_lot=rec["max_lot"],
            )
            lots_b = (
                np.round(np.clip(rec["t_risk"] / (np.maximum(sl_arr, 5.0) * pip_val), rec["min_lot"], rec["max_lot"]), 2)
                if len(p_arr) > 0
                else np.empty(0)
            )
            lots_s = (
                np.round(np.clip(rec["t_risk"] / (np.maximum(sl_st_arr, 5.0) * pip_val), rec["min_lot"], rec["max_lot"]), 2)
                if len(st_arr) > 0
                else np.empty(0)
            )
            ret_pct = (p_arr * lots_b * pip_val) / 100.0 if len(p_arr) > 0 else np.empty(0)
            st_ret_pct = (st_arr * lots_s * pip_val) / 100.0 if len(st_arr) > 0 else np.empty(0)
            f[f"{era_key}_ts"] = sorted(int(x) for x in rec["ts_base"])
            f[f"{era_key}_tr"] = [[int(tx), round(float(r), 4)] for tx, r in sorted(zip(rec["ex_base"], ret_pct.tolist()))]
            f[f"{era_key}_stress_tr"] = [[int(tx), round(float(r), 4)] for tx, r in sorted(zip(rec["ex_st"], st_ret_pct.tolist()))]

    for f in finalists:
        tier, viab = grade_dual_era_viability(
            f["holdout_15_19"],
            f["holdout_21_26"],
            f["holdout_15_19_stress"],
            f["holdout_21_26_stress"],
            stage="HOLDOUT",
        )
        f["holdout_tier"] = tier
        f["holdout_viability"] = viab


# ==============================================================================
# 8. Discovery Screening, Asymmetric Seed Pairing, Composites & Symbol Runner
# ==============================================================================
def _count_pos_halves(ev: Dict[str, Any]) -> int:
    return sum(
        1
        for sk in ("sub1", "sub2", "sub3", "sub4")
        if float(ev.get(sk, {}).get("net", 0.0)) > 0.0 and float(ev.get(sk, {}).get("pf", 0.0)) >= 1.00
    )


def _check_asym_disc_ok(ev: Dict[str, Any], side: str) -> Tuple[bool, float]:
    """
    Checks one-way (`long_only` / `short_only`) viability in Discovery. Because
    `evaluate_ta_candidate` mandates >=7 trades on BOTH sides, strong one-way
    strategies are scored separately here for standalone runner selection and
    `long_only + short_only` composite pairing.
    """
    side_l = str(side).strip().lower()
    if side_l not in ("long_only", "short_only"):
        return False, 0.0
    act = ev["long"] if side_l == "long_only" else ev["short"]
    sa, sb = ev["seg_a"], ev["seg_b"]
    st_a, st_b = ev["stress_15_19"], ev["stress_21_26"]
    comb = ev["combined"]
    sub_pfs = [float(ev[sk]["pf"]) for sk in ("sub1", "sub2", "sub3", "sub4")]
    subs_ok = sum(1 for x in sub_pfs if x >= 1.02)
    comb_ann = float(ev["viability"].get("comb_ann_return_pct", 0.0))
    ok = bool(
        comb_ann >= 3.50
        and float(sa["net"]) > 0.0
        and float(sb["net"]) > 0.0
        and float(st_a["net"]) > 0.0
        and float(st_b["net"]) > 0.0
        and subs_ok >= 3
        and min(sub_pfs) >= 0.58
        and float(comb["ex3"]) > 0.0
        and float(comb["t"]) >= 1.45
        and float(sa["t"]) >= 0.75
        and float(sb["t"]) >= 0.75
        and int(act["trades"]) >= 15
        and float(act["pf"]) >= 1.12
    )
    if not ok:
        return False, 0.0
    sc = round(
        min(float(sa["calmar"]), float(sb["calmar"]))
        * min(float(sa["ann_return_pct"]), float(sb["ann_return_pct"]))
        * np.sqrt(max(float(comb["t"]), 1.0)),
        2,
    )
    return True, float(sc)


def run_mlta_symbol(
    sym: str,
    seg_panels: Dict[int, Dict[str, pd.DataFrame]],
    vault_dirs: Dict[str, Path],
    families: Sequence[str] = MLTA_FAMILIES,
    timeframes: Sequence[int] = VALID_TIMEFRAMES,
    input_root: Path = Path("/kaggle/input"),
    out_dir: Path = Path("/kaggle/working/major_leg_ta"),
    strat_dir: Optional[Path] = None,
    target_risk_usd: float = DEFAULT_TARGET_RISK_USD,
    max_holdout_finalists: int = 18,
    skip_holdout: bool = False,
) -> Dict[str, Any]:
    t0 = time.time()
    sym_u = validate_target_symbol(sym)
    search_tfs = validate_timeframes(timeframes)
    fam_list = [str(f).strip().upper() for f in families if str(f).strip().upper() in MLTA_FAMILY_NAMES]
    if not fam_list:
        raise ValueError(f"No valid MLTA families requested: {families}")

    accel_type, accel_name = _detect_accelerator()
    ps = float(PIP_SIZES[sym_u])
    max_sp = float(DEFAULT_SPREAD_LIMITS.get(sym_u, 3.5))
    print(
        f"[MLTA START {sym_u}] accel={accel_type}:{accel_name} | fams={fam_list} | tfs={search_tfs} | risk=${target_risk_usd}",
        flush=True,
    )

    m15_segs: List[Dict[str, Any]] = [
        _ensure_ctx_swing_week_end(_build_segment_context(seg_panels[si][sym_u], symbol=sym_u, tf_min=15, seg_id=si, base_tf=15))
        for si in range(4)
    ]

    tf_segments: Dict[int, List[Dict[str, Any]]] = {}
    tf_inds: Dict[int, List[Dict[str, Any]]] = {}
    for tf_min in search_tfs:
        segs: List[Dict[str, Any]] = []
        inds: List[Dict[str, Any]] = []
        for si in range(4):
            ctx = _ensure_ctx_swing_week_end(
                _build_segment_context(seg_panels[si][sym_u], symbol=sym_u, tf_min=tf_min, seg_id=si, base_tf=15)
            )
            aligned, ext_idx, n_pre = align_legs_to_bars(ctx["bars"], seg_panels[si], tf_min=tf_min, target_symbol=sym_u)
            feats = compute_mlta_feature_bundle(aligned, ext_idx, sym_u, n_pre=n_pre)
            ind = precompute_mlta_indicators(ctx, feats)
            segs.append(ctx)
            inds.append(ind)
        tf_segments[tf_min] = segs
        tf_inds[tf_min] = inds

    existing_seeds = _load_existing_seeds_safe(sym_u, strat_dir, input_root, m15_segs, seg_panels)
    tested_configs = 0
    disc_survivors: List[Dict[str, Any]] = []
    asym_survivors: List[Dict[str, Any]] = []
    near_misses: List[Dict[str, Any]] = []
    single_dir_misses: List[Dict[str, Any]] = []
    diag_pool: List[Dict[str, Any]] = []

    hope_profiles: Tuple[Tuple[str, float, float, int, float], ...] = (
        ("be_ratchet", 1.4, 3.2, 24, 85.0),
        ("be_ratchet", 1.5, 3.6, 28, 95.0),
        ("chandelier_22", 1.6, 4.2, 32, 95.0),
        ("chandelier_22", 1.8, 4.8, 38, 105.0),
        ("ind_exit", 1.4, 3.2, 24, 95.0),
        ("trail_fast_cut", 1.7, 4.4, 34, 95.0),
    )

    def _record_eval(cid: str, fam: str, tf_min: int, params: Dict[str, Any], r_usd: float, ev: Dict[str, Any]) -> Dict[str, Any]:
        side = str(params.get("side", "both")).strip().lower()
        asym_ok, asym_sc = _check_asym_disc_ok(ev, side)
        rec = {
            "candidate_id": cid,
            "symbol": sym_u,
            "family": fam,
            "family_name": MLTA_FAMILY_NAMES[fam],
            "tf": int(tf_min),
            "params": dict(params),
            "max_spread": max_sp,
            "sizing_mode": "atr_norm",
            "target_risk_usd": float(r_usd),
            "min_lot": 0.04,
            "max_lot": 0.50,
            "pos_halves": _count_pos_halves(ev),
            "asym_disc_ok": bool(asym_ok),
            "asym_disc_score": float(asym_sc),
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
            disc_survivors.append({**rec, "disc_ts": ev["trade_ts"]})
        elif asym_ok:
            asym_survivors.append({**rec, "disc_ts": ev["trade_ts"]})
        elif ev["seg_a"]["net"] > 0.0 and ev["seg_b"]["net"] > 0.0:
            if side != "both":
                if min(float(ev["seg_a"]["pf"]), float(ev["seg_b"]["pf"])) >= 1.03 and int(ev["combined"]["trades"]) >= 16:
                    single_dir_misses.append({**rec, "disc_ts": ev["trade_ts"]})
            elif int(ev["combined"]["trades"]) >= 25 and _count_pos_halves(ev) >= 3:
                near_misses.append({**rec, "disc_ts": ev["trade_ts"]})
        return rec

    for fam in fam_list:
        grid = build_mlta_family_grid(fam)
        fam_hope_seeds: List[Dict[str, Any]] = []
        for tf_min in search_tfs:
            segs = tf_segments[tf_min]
            inds = tf_inds[tf_min]
            for gi, base_p in enumerate(grid):
                tested_configs += 1
                params = {**base_p, "sizing_mode": "atr_norm", "target_risk_usd": float(target_risk_usd)}
                seg_sigs = []
                tot_cnt = 0
                for ind in inds:
                    s, sl_a, tp_a, cnt = compute_mlta_signals(fam, ind, params, max_sp)
                    seg_sigs.append((s, sl_a, tp_a))
                    tot_cnt += cnt
                min_req = 18 if str(params.get("side", "both")) != "both" else 28
                if tot_cnt < min_req:
                    continue
                ev = evaluate_ta_candidate(
                    segs,
                    seg_sigs,
                    max_spread=max_sp,
                    rollover_flat=-1,
                    target_risk_usd=float(target_risk_usd),
                    min_lot=0.04,
                    max_lot=0.50,
                )
                cid = f"{sym_u}_{fam}_M{tf_min}_{gi:04d}"
                rec = _record_eval(cid, fam, tf_min, params, float(target_risk_usd), ev)
                if (
                    float(ev["seg_a"]["net"]) > 0.0
                    and float(ev["seg_b"]["net"]) > 0.0
                    and min(float(ev["seg_a"]["pf"]), float(ev["seg_b"]["pf"])) >= 1.03
                    and int(ev["combined"]["trades"]) >= min_req
                ):
                    fam_hope_seeds.append(rec)

        fam_hope_seeds.sort(
            key=lambda x: (
                1 if (x["disc_tier"] != "REJECTED" or x["asym_disc_ok"]) else 0,
                float(x["diag_score"]),
            ),
            reverse=True,
        )
        ri = 0
        for seed in fam_hope_seeds[:2]:
            tf_i = int(seed["tf"])
            segs_h = tf_segments[tf_i]
            inds_h = tf_inds[tf_i]
            for ex_m, sl_m, tp_m, mh, r_usd in hope_profiles:
                ri += 1
                tested_configs += 1
                rp = {
                    **seed["params"],
                    "exit_mode": ex_m,
                    "sl_m": float(sl_m),
                    "tp_m": float(tp_m),
                    "max_hold": int(mh),
                    "roll_flat": -1,
                    "sizing_mode": "atr_norm",
                    "target_risk_usd": float(r_usd),
                }
                seg_sigs_h = []
                tot_h = 0
                for ind_h in inds_h:
                    sh, sl_h, tp_h, cnth = compute_mlta_signals(fam, ind_h, rp, max_sp)
                    seg_sigs_h.append((sh, sl_h, tp_h))
                    tot_h += cnth
                min_req_h = 16 if str(rp.get("side", "both")) != "both" else 26
                if tot_h < min_req_h:
                    continue
                ev_h = evaluate_ta_candidate(
                    segs_h,
                    seg_sigs_h,
                    max_spread=max_sp,
                    rollover_flat=-1,
                    target_risk_usd=float(r_usd),
                    min_lot=0.04,
                    max_lot=0.50,
                )
                cid_h = f"{sym_u}_{fam}_M{tf_i}_REF{ri:02d}"
                _record_eval(cid_h, fam, tf_i, rp, float(r_usd), ev_h)

    # 2X / 3X M15 Composites (`_merge_composite_m15_kernel_v2`, roll_flat=-1, <25% overlap)
    ranked_bal = sorted(
        disc_survivors + near_misses,
        key=lambda x: (1 if x["disc_tier"] != "REJECTED" else 0, float(x["disc_score"]), float(x["diag_score"])),
        reverse=True,
    )
    ortho: List[Dict[str, Any]] = []
    for c in ranked_bal:
        if any(_sym_overlap_pct(c.get("disc_ts", []), s.get("disc_ts", [])) >= PEER_OVERLAP_MAX_PCT for s in ortho):
            continue
        ortho.append(c)
        if len(ortho) >= 16:
            break

    # Inject top asymmetric `long_only` and `short_only` seeds for complementary composite pairing
    for d_tag in ("long_only", "short_only"):
        dir_pool = sorted(
            [c for c in (asym_survivors + single_dir_misses) if str(c["params"].get("side", "")) == d_tag],
            key=lambda x: (
                1 if x.get("asym_disc_ok") else 0,
                float(x.get("asym_disc_score", 0.0)),
                float(x["diag_score"]),
            ),
            reverse=True,
        )
        added_d = 0
        for c in dir_pool:
            if any(_sym_overlap_pct(c.get("disc_ts", []), s.get("disc_ts", [])) >= PEER_OVERLAP_MAX_PCT for s in ortho):
                continue
            ortho.append(c)
            added_d += 1
            if added_d >= 3 or len(ortho) >= 22:
                break
        if len(ortho) >= 22:
            break

    pre_by_seg: List[List[Dict[str, Any]]] = [[] for _ in range(4)]
    for si in range(4):
        tf_map = {tf_k: (tf_segments[tf_k][si], tf_inds[tf_k][si]) for tf_k in search_tfs}
        for sp_c in ortho:
            pre_by_seg[si].append(build_mlta_m15_component_arrays(m15_segs[si], sp_c, max_sp, tf_map, roll_flat=-1))

    comp_survivors: List[Dict[str, Any]] = []
    comp_diag: List[Dict[str, Any]] = []
    n_o = len(ortho)
    if n_o >= 2:
        pair_ok = [[False] * n_o for _ in range(n_o)]
        for i in range(n_o):
            for j in range(i + 1, n_o):
                if _sym_overlap_pct(ortho[i].get("disc_ts", []), ortho[j].get("disc_ts", [])) < PEER_OVERLAP_MAX_PCT:
                    pair_ok[i][j] = pair_ok[j][i] = True

        combos: List[Tuple[int, ...]] = [(i, j) for i in range(n_o) for j in range(i + 1, n_o) if pair_ok[i][j]]
        seen_3x: set[Tuple[int, ...]] = set()
        for i in range(min(n_o, 8)):
            for j in range(i + 1, min(n_o, 10)):
                if not pair_ok[i][j]:
                    continue
                for k in range(j + 1, min(n_o, 14)):
                    if pair_ok[i][k] and pair_ok[j][k]:
                        tup3 = (i, j, k)
                        if tup3 not in seen_3x:
                            seen_3x.add(tup3)
                            combos.append(tup3)
                            if len(seen_3x) >= 36:
                                break
                if len(seen_3x) >= 36:
                    break
            if len(seen_3x) >= 36:
                break

        for trail_flag in (True, False):
            tag = "TR" if trail_flag else "NT"
            for idxs in combos:
                specs = [ortho[x] for x in idxs]
                seg_sigs_c = [
                    compute_mlta_composite_m15_signals(
                        m15_segs[si],
                        specs,
                        max_sp,
                        {},
                        precomp_list=[pre_by_seg[si][x] for x in idxs],
                        enable_trail=trail_flag,
                        roll_flat=-1,
                    )
                    for si in range(4)
                ]
                if sum(int(np.count_nonzero((s == 1) | (s == -1))) for s, _, _ in seg_sigs_c) < 30:
                    continue
                tested_configs += 1
                ev_c = evaluate_ta_candidate(
                    m15_segs,
                    seg_sigs_c,
                    max_spread=max_sp,
                    rollover_flat=-1,
                    target_risk_usd=float(target_risk_usd),
                    min_lot=0.04,
                    max_lot=0.50,
                )
                if int(ev_c["combined"]["trades"]) < 35:
                    continue
                ph_c = _count_pos_halves(ev_c)
                cid_raw = f"{sym_u}_MLTAC_{tag}_{len(idxs)}X_" + "_".join(f"{ortho[x]['family'][-2:]}M{ortho[x]['tf']}" for x in idxs) + "_" + "".join(f"{x:02d}" for x in idxs)
                cid_c = _short_cid(cid_raw, f"{sym_u}|{tag}|{idxs}|{[ortho[x]['candidate_id'] for x in idxs]}")
                c_rec = {
                    "candidate_id": cid_c,
                    "symbol": sym_u,
                    "family": "MLTA_COMP",
                    "family_name": f"MLTA_COMPOSITE_{len(idxs)}X_{tag}",
                    "tf": 15,
                    "enable_trail": bool(trail_flag),
                    "loss_cd": 0,
                    "adv_cut": 0.0,
                    "roll_flat": -1,
                    "components": [{"family": ortho[x]["family"], "tf": int(ortho[x]["tf"]), "params": dict(ortho[x]["params"])} for x in idxs],
                    "max_spread": max_sp,
                    "sizing_mode": "atr_norm",
                    "target_risk_usd": float(target_risk_usd),
                    "min_lot": 0.04,
                    "max_lot": 0.50,
                    "pos_halves": ph_c,
                    "disc_tier": ev_c["tier"],
                    "disc_score": ev_c["score"],
                    "diag_score": ev_c["diag_score"],
                    "disc_viability": ev_c["viability"],
                    "disc_15_19": ev_c["seg_a"],
                    "disc_21_26": ev_c["seg_b"],
                    "disc_combined": ev_c["combined"],
                }
                comp_diag.append(c_rec)
                if ev_c["tier"] != "REJECTED" and ph_c >= 3:
                    comp_survivors.append({**c_rec, "disc_ts": ev_c["trade_ts"]})
                elif float(ev_c["seg_a"]["net"]) > 0.0 and float(ev_c["seg_b"]["net"]) > 0.0 and ph_c >= 3:
                    near_misses.append({**c_rec, "disc_ts": ev_c["trade_ts"]})

    comp_diag.sort(
        key=lambda x: (1 if x["disc_tier"] != "REJECTED" else 0, float(x["disc_score"]), float(x["diag_score"])),
        reverse=True,
    )

    # Finalist selection (<25% overlap vs existing & peers) + Gate-0 truncation audit
    smoke_ticks_map, smoke_panel = synthesize_mlta_test_streams(n_ticks=4800, step_ms=900_000, seed=2026)
    finalists: List[Dict[str, Any]] = []
    selected_ts: List[List[int]] = []
    per_fam: Dict[str, int] = defaultdict(int)
    seen_cids: set[str] = set()

    def _try_add(c: Dict[str, Any], fam_cap: int) -> bool:
        cid = str(c["candidate_id"])
        if cid in seen_cids:
            return False
        fk = str(c["family"])
        if fam_cap > 0 and per_fam[fk] >= fam_cap:
            return False
        ts_c = c.get("disc_ts", [])
        if any(_sym_overlap_pct(ts_c, pts) >= PEER_OVERLAP_MAX_PCT for pts in selected_ts):
            return False
        ov_ex, _ = max_same_symbol_seed_overlap_pct(sym_u, ts_c, existing_seeds, tol_ms=15 * 60_000)
        if ov_ex >= EXISTING_OVERLAP_MAX_PCT:
            return False
        code_str = render_mlta_strategy(c)
        smoke = smoke_test_mlta_strategy(code_str, sym_u, ticks_map=smoke_ticks_map, peer_m15_panel=smoke_panel)
        if not smoke["ok"] or int(smoke["violations"]) != 0:
            print(f"  [GATE-0 FAIL] {cid} smoke={smoke}", flush=True)
            return False
        c_copy = dict(c)
        c_copy["code_str"] = code_str
        c_copy["smoke"] = smoke
        finalists.append(c_copy)
        seen_cids.add(cid)
        selected_ts.append(ts_c)
        per_fam[fk] += 1
        return True

    max_comp_fin = max(1, max_holdout_finalists // 2)
    for c in sorted(comp_survivors, key=lambda x: (float(x.get("disc_score", 0.0)), float(x.get("diag_score", 0.0))), reverse=True):
        if len(finalists) >= max_comp_fin:
            break
        _try_add(c, fam_cap=max_comp_fin)

    standalone_pool = sorted(
        disc_survivors + asym_survivors,
        key=lambda x: (
            1 if x["disc_tier"] != "REJECTED" else 0,
            max(float(x.get("disc_score", 0.0)), float(x.get("asym_disc_score", 0.0))),
            float(x.get("diag_score", 0.0)),
        ),
        reverse=True,
    )
    for c in standalone_pool:
        if len(finalists) >= max_holdout_finalists:
            break
        _try_add(c, fam_cap=2)

    if len(finalists) < min(6, max_holdout_finalists):
        for c in sorted(near_misses + single_dir_misses, key=lambda x: float(x.get("diag_score", 0.0)), reverse=True):
            if len(finalists) >= min(10, max_holdout_finalists):
                break
            _try_add(c, fam_cap=3)

    print(
        f"[MLTA {sym_u} DISC] tested={tested_configs} disc_surv={len(disc_survivors)} "
        f"asym_surv={len(asym_survivors)} comp_surv={len(comp_survivors)} finalists={len(finalists)}",
        flush=True,
    )

    tf_segments.clear()
    tf_inds.clear()
    gc.collect()

    if not skip_holdout and finalists:
        evaluate_mlta_holdout(sym_u, finalists, vault_dirs=vault_dirs, target_risk_usd=float(target_risk_usd))

    out_path_dir = Path(out_dir)
    out_path_dir.mkdir(parents=True, exist_ok=True)
    certified: List[Dict[str, Any]] = []
    for f in finalists:
        f.pop("disc_ts", None)
        comb_ann = float(f.get("holdout_viability", {}).get("comb_ann_return_pct", 0.0))
        is_cert = (f.get("holdout_tier") in CERTIFIED_TIERS) and (comb_ann >= CERT_MIN_COMB_ANN_PCT)
        if is_cert:
            certified.append(f)
            if "code_str" in f:
                sym_sub = out_path_dir / sym_u
                sym_sub.mkdir(parents=True, exist_ok=True)
                sp_py = sym_sub / f"{f['candidate_id']}.py"
                sp_py.write_text(f["code_str"], encoding="utf-8")
                f["strategy_file"] = str(sp_py)
        elif not skip_holdout:
            f.pop("code_str", None)
            for tk in ("holdout_15_19_tr", "holdout_21_26_tr", "holdout_15_19_stress_tr", "holdout_21_26_stress_tr"):
                f.pop(tk, None)

    diag_pool.sort(key=lambda x: (1 if x["disc_tier"] != "REJECTED" else 0, float(x["diag_score"])), reverse=True)
    best_ho_ann = max(
        [float(f.get("holdout_viability", {}).get("comb_ann_return_pct", 0.0)) for f in finalists],
        default=0.0,
    )
    report = {
        "symbol": sym_u,
        "mode": "major_leg_ta",
        "accelerator": f"{accel_type}:{accel_name}",
        "families": fam_list,
        "timeframes": search_tfs,
        "warmup_prev_weeks": WARMUP_PREV_WEEKS,
        "tested_configs": int(tested_configs),
        "disc_survivors_count": len(disc_survivors),
        "asym_survivors_count": len(asym_survivors),
        "comp_survivors_count": len(comp_survivors),
        "holdout_finalists_count": len(finalists),
        "certified_count": len(certified),
        "best_holdout_comb_ann_pct": round(best_ho_ann, 2),
        "elapsed_s": round(time.time() - t0, 1),
        "top_disc_diagnostic": diag_pool[:10],
        "top_comp_diagnostic": comp_diag[:5],
        "finalists": finalists,
    }
    rp = out_path_dir / f"major_leg_ta_{sym_u}_report.json"
    rp.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"[MLTA DONE {sym_u}] tested={tested_configs} disc={len(disc_survivors)} asym={len(asym_survivors)} "
        f"comp={len(comp_survivors)} cert={len(certified)}/{len(finalists)} (best_ho_ann={best_ho_ann:.2f}%) | saved={rp}",
        flush=True,
    )
    return report


# ==============================================================================
# 9. Deterministic Offline Self-Test (`--self-test`)
# ==============================================================================
def run_self_test() -> Dict[str, Any]:
    """
    Deterministic multi-pair offline Gate-0 & causality self-test:
      1. Validates timeframe guard (`{60,120,180,240,360,480}` only, rejecting `720/1440/15`)
         and symbol allow-list guard (`TARGET_5_NEW_FX` only).
      2. Exercises ALL 6 families `MLTA_01..MLTA_06` + `2X` & `3X` M15 composites
         (`_merge_composite_m15_kernel_v2`, `trail=False/True`, `roll_flat=-1`) +
         standalone `.py` renderer across `EURGBP` (direct USD legs) and `AUDNZD`
         (implied `NZDUSD` leg) and all 5 targets.
      3. Verifies `0` Gate-0 prefix-truncation violations on BOTH raw bar signals AND
         rendered `Strategy.generate_signals_multipair` with non-zero signals!
      4. Verifies Holdout-leakage assertion inside Discovery M15 cache builder.
    """
    print("=== MAJOR-LEG TA MINER OFFLINE GATE-0 SELF-TEST ===", flush=True)

    for bad_tf in (15, 30, 720, 1440):
        try:
            validate_timeframes([bad_tf])
            raise AssertionError(f"Expected ValueError for invalid timeframe {bad_tf}")
        except ValueError:
            pass
    assert validate_timeframes([120, 180, 240, 360, 480]) == [120, 180, 240, 360, 480]
    assert validate_timeframes([60]) == [60]

    for bad_sym in ("EURUSD", "INVALID", ""):
        try:
            validate_target_symbol(bad_sym)
            raise AssertionError(f"Expected ValueError for non-target symbol {bad_sym!r}")
        except ValueError:
            pass

    # Leakage assertion sanity test on synthetic parquet
    with tempfile.TemporaryDirectory() as td:
        bad_pq = Path(td) / "EURGBP_disc_m15.parquet"
        bad_df = pd.DataFrame(
            {"open": [1.0], "high": [1.0], "low": [1.0], "close": [1.0], "week_num": [85]},
            index=pd.date_range("2025-01-06", periods=1, freq="15min").as_unit("ms"),
        )
        bad_df.to_parquet(bad_pq)
        try:
            _assert_no_holdout_week_nums(pd.read_parquet(bad_pq), str(bad_pq), "EURGBP")
            raise AssertionError("Expected AssertionError for Holdout week 85")
        except AssertionError:
            pass
    print("[PASS] Timeframe, symbol allow-list & Holdout-leakage guards verified.", flush=True)

    ticks_map, peer_panel = synthesize_mlta_test_streams(n_ticks=11520, step_ms=900_000, seed=2026)
    n_ticks = len(ticks_map["EURGBP"])
    pref_cut = int(0.72 * n_ticks)

    summary: Dict[str, Any] = {"symbols": {}, "total_violations": 0}
    test_tfs = (120, 180, 240, 360, 480)

    # Exercise all 6 families + composites on EURGBP (direct legs) and AUDNZD (implied NZDUSD),
    # plus verify MLTA_01..06 emit causal non-zero signals on EURCHF, GBPNZD, NZDCHF.
    for sym in TARGET_5_NEW_FX:
        ps = float(PIP_SIZES[sym])
        max_sp = float(DEFAULT_SPREAD_LIMITS.get(sym, 3.5))
        ticks = ticks_map[sym]
        base_f = build_causal_time_bars(ticks, timeframe_min=15, pip_size=ps)
        base_p = build_causal_time_bars(ticks[:pref_cut].copy(), timeframe_min=15, pip_size=ps)
        t_cut = pd.to_datetime(int(ticks["timestamp"][pref_cut - 1]), unit="ms")
        panel_p = peer_panel.loc[peer_panel.index <= t_cut].copy()

        sym_res: Dict[str, Any] = {"families": {}, "composites": {}}
        comp_specs: List[Dict[str, Any]] = []

        fams_tfs = zip(MLTA_FAMILIES, (120, 180, 240, 360, 480, 120))
        if sym not in ("EURGBP", "AUDNZD"):
            fams_tfs = zip(MLTA_FAMILIES, (120, 120, 120, 120, 120, 120))

        for fam, tf_c in fams_tfs:
            assert tf_c in test_tfs
            ctx_f = _build_tick_ctx_for_tf(base_f, sym, tf_c, ps)
            ctx_p = _build_tick_ctx_for_tf(base_p, sym, tf_c, ps)
            al_f, ex_f, np_f = align_legs_to_bars(ctx_f["bars"], peer_panel, tf_min=tf_c, target_symbol=sym)
            al_p, ex_p, np_p = align_legs_to_bars(ctx_p["bars"], panel_p, tf_min=tf_c, target_symbol=sym)
            ind_f = precompute_mlta_indicators(ctx_f, compute_mlta_feature_bundle(al_f, ex_f, sym, n_pre=np_f))
            ind_p = precompute_mlta_indicators(ctx_p, compute_mlta_feature_bundle(al_p, ex_p, sym, n_pre=np_p))

            grid = build_mlta_family_grid(fam)
            assert len(grid) >= 24, f"{fam} grid too small: {len(grid)}"
            best_p: Optional[Dict[str, Any]] = None
            best_cnt = -1
            for p_try in grid:
                sf, _, _, _ = compute_mlta_signals(fam, ind_f, p_try, max_sp)
                ec = int(np.count_nonzero((sf == 1) | (sf == -1)))
                if ec > best_cnt:
                    best_cnt = ec
                    best_p = p_try
                if ec >= 5:
                    break

            assert best_p is not None and best_cnt >= 2, f"{sym} {fam} M{tf_c} emitted only {best_cnt} signals"
            sf_f, _, _, _ = compute_mlta_signals(fam, ind_f, best_p, max_sp)
            sf_p, _, _, _ = compute_mlta_signals(fam, ind_p, best_p, max_sp)
            n_cmp = len(sf_p) - 1
            mism = int(np.count_nonzero(sf_f[:n_cmp] != sf_p[:n_cmp]))
            assert mism == 0, f"{sym} {fam} M{tf_c} raw truncation mismatch={mism}"

            cand = {
                "candidate_id": f"{sym}_{fam}_M{tf_c}_ST",
                "symbol": sym,
                "family": fam,
                "tf": tf_c,
                "params": best_p,
                "max_spread": max_sp,
                "target_risk_usd": DEFAULT_TARGET_RISK_USD,
            }
            code_str = render_mlta_strategy(cand)
            gate0 = smoke_test_mlta_strategy(
                code_str, sym, ticks_map=ticks_map, peer_m15_panel=peer_panel, require_nonzero=True
            )
            assert gate0["ok"] and gate0["violations"] == 0, f"{sym} {fam} Gate-0 fail: {gate0}"
            summary["total_violations"] += int(gate0["violations"])
            sym_res["families"][fam] = {"tf": tf_c, "raw_cnt": best_cnt, "ctx_mism": mism, "gate0": gate0}
            if len(comp_specs) < 3:
                comp_specs.append({"family": fam, "tf": tf_c, "params": best_p})
            print(
                f"[PASS] {sym} {fam} M{tf_c} | raw_entries={best_cnt} | ctx_mism={mism} | gate0={gate0}",
                flush=True,
            )

        if sym in ("EURGBP", "AUDNZD"):
            m15_f = _build_tick_ctx_for_tf(base_f, sym, 15, ps)
            m15_p = _build_tick_ctx_for_tf(base_p, sym, 15, ps)
            tf_map_f: Dict[int, Tuple[Dict[str, Any], Dict[str, Any]]] = {}
            tf_map_p: Dict[int, Tuple[Dict[str, Any], Dict[str, Any]]] = {}
            for c_sp in comp_specs:
                tf_k = int(c_sp["tf"])
                if tf_k not in tf_map_f:
                    cf = _build_tick_ctx_for_tf(base_f, sym, tf_k, ps)
                    cp = _build_tick_ctx_for_tf(base_p, sym, tf_k, ps)
                    af, exf, npf = align_legs_to_bars(cf["bars"], peer_panel, tf_min=tf_k, target_symbol=sym)
                    ap, exp, npp = align_legs_to_bars(cp["bars"], panel_p, tf_min=tf_k, target_symbol=sym)
                    tf_map_f[tf_k] = (cf, precompute_mlta_indicators(cf, compute_mlta_feature_bundle(af, exf, sym, n_pre=npf)))
                    tf_map_p[tf_k] = (cp, precompute_mlta_indicators(cp, compute_mlta_feature_bundle(ap, exp, sym, n_pre=npp)))

            for trail_flag in (True, False):
                specs_use = comp_specs[:2] if trail_flag else comp_specs[:3]
                tag = f"{len(specs_use)}X_{'TR' if trail_flag else 'NT'}"
                cs_f, _, _ = compute_mlta_composite_m15_signals(
                    m15_f, specs_use, max_sp, tf_ind_map=tf_map_f, enable_trail=trail_flag, roll_flat=-1
                )
                cs_p, _, _ = compute_mlta_composite_m15_signals(
                    m15_p, specs_use, max_sp, tf_ind_map=tf_map_p, enable_trail=trail_flag, roll_flat=-1
                )
                n_cmp_c = len(cs_p) - 1
                mism_c = int(np.count_nonzero(cs_f[:n_cmp_c] != cs_p[:n_cmp_c]))
                assert mism_c == 0, f"{sym} COMP_{tag} ctx truncation mismatch={mism_c}"

                ccand = {
                    "candidate_id": f"{sym}_MLTAC_{tag}_ST",
                    "symbol": sym,
                    "family": "MLTA_COMP",
                    "tf": 15,
                    "enable_trail": trail_flag,
                    "roll_flat": -1,
                    "components": specs_use,
                    "max_spread": max_sp,
                    "target_risk_usd": DEFAULT_TARGET_RISK_USD,
                }
                code_c = render_mlta_strategy(ccand)
                gate0_c = smoke_test_mlta_strategy(
                    code_c, sym, ticks_map=ticks_map, peer_m15_panel=peer_panel, require_nonzero=True
                )
                assert gate0_c["ok"] and gate0_c["violations"] == 0, f"{sym} COMP_{tag} Gate-0 fail: {gate0_c}"
                summary["total_violations"] += int(gate0_c["violations"])
                sym_res["composites"][tag] = {"ctx_mism": mism_c, "gate0": gate0_c}
                print(
                    f"[PASS] {sym} COMP_{tag} | ctx_mism={mism_c} | gate0={gate0_c}",
                    flush=True,
                )

        summary["symbols"][sym] = sym_res

    assert summary["total_violations"] == 0, f"Self-test found {summary['total_violations']} violations!"
    print("=== ALL MAJOR-LEG TA SELF-TESTS PASSED (0 VIOLATIONS) ===", flush=True)
    return summary


# ==============================================================================
# 10. CLI Entrypoint
# ==============================================================================
def main() -> None:
    parser = argparse.ArgumentParser(description="Major-Leg Multi-Pair TA Miner & Dual-Era Holdout Certifier")
    parser.add_argument("--symbols", default=",".join(TARGET_5_NEW_FX), help="Comma-separated target FX crosses")
    parser.add_argument("--families", default=",".join(MLTA_FAMILIES), help="Comma-separated MLTA_01..MLTA_06")
    parser.add_argument("--timeframes", default="120,180,240,360,480", help="Comma-separated TFs in {60,120,180,240,360,480}")
    parser.add_argument("--input-root", default="/kaggle/input", help="Input root for ticks & *_disc_m15.parquet")
    parser.add_argument("--strat-dir", default=str(ROOT_DIR / "v5.2" / "strategies"), help="Existing certified strategies dir")
    parser.add_argument("--out-dir", default="/kaggle/working/major_leg_ta", help="Output directory")
    parser.add_argument("--workers", type=int, default=1, help="Discovery cache worker count (Holdout enforces sequential workers=1)")
    parser.add_argument("--max-holdout-finalists", type=int, default=18, help="Max finalists per symbol")
    parser.add_argument("--time-budget-sec", type=float, default=25200.0, help="Soft time budget across symbols (s)")
    parser.add_argument("--skip-holdout", action="store_true", help="Skip blind Holdout evaluation")
    parser.add_argument("--self-test", action="store_true", help="Run deterministic offline Gate-0 self-test and exit")
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

    t_start = time.time()
    symbols = validate_target_symbols([s.strip() for s in str(args.symbols).split(",")])
    timeframes = validate_timeframes([int(t.strip()) for t in str(args.timeframes).split(",") if t.strip()])
    families = [f.strip().upper() for f in str(args.families).split(",") if f.strip()]

    in_root = Path(args.input_root)
    out_dir = Path(args.out_dir)
    strat_dir = Path(args.strat_dir) if str(args.strat_dir).strip() else None

    req_syms = required_symbols_for_targets(symbols)
    vault_dirs = resolve_fx_vault_dirs(in_root)
    seg_panels = load_mlta_discovery_segments(
        required_symbols=req_syms,
        input_root=in_root,
        vault_dirs=vault_dirs,
        workers=int(args.workers),
    )

    runs: List[Dict[str, Any]] = []
    for sym in symbols:
        elapsed = time.time() - t_start
        if elapsed >= float(args.time_budget_sec):
            print(f"[MLTA BUDGET] Stopping cleanly before {sym} ({elapsed:.0f}s >= {args.time_budget_sec:.0f}s)", flush=True)
            break
        if not args.skip_holdout and sym not in vault_dirs:
            print(f"[MLTA SKIP] {sym}: raw vault missing under {in_root}", flush=True)
            continue

        rep = run_mlta_symbol(
            sym=sym,
            seg_panels=seg_panels,
            vault_dirs=vault_dirs,
            families=families,
            timeframes=timeframes,
            input_root=in_root,
            out_dir=out_dir,
            strat_dir=strat_dir,
            target_risk_usd=DEFAULT_TARGET_RISK_USD,
            max_holdout_finalists=int(args.max_holdout_finalists),
            skip_holdout=bool(args.skip_holdout),
        )
        runs.append({
            "symbol": sym,
            "tested_configs": rep["tested_configs"],
            "disc_survivors": rep["disc_survivors_count"],
            "asym_survivors": rep["asym_survivors_count"],
            "comp_survivors": rep["comp_survivors_count"],
            "finalists": rep["holdout_finalists_count"],
            "certified": rep["certified_count"],
            "best_holdout_comb_ann_pct": rep["best_holdout_comb_ann_pct"],
            "elapsed_s": rep["elapsed_s"],
        })

    if not runs:
        raise RuntimeError(f"MLTA miner ran 0/{len(symbols)} symbols under {in_root}")

    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "mode": "major_leg_ta",
        "timeframes": timeframes,
        "warmup_prev_weeks": WARMUP_PREV_WEEKS,
        "runs": runs,
        "total_elapsed_s": round(time.time() - t_start, 1),
    }
    (out_dir / "major_leg_ta_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
