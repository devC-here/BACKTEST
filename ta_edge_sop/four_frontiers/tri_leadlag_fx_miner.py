#!/usr/bin/env python3
"""
Triangular & USD-Leg Fast M15-H1 Lead-Lag / Relative-Value Miner
(`ta_edge_sop/four_frontiers/tri_leadlag_fx_miner.py`)
=================================================================
Strictly-causal multi-pair `M15-H1` miner and Blind Dual-Era Raw-Tick Holdout
certifier for `TARGET_5_NEW_FX = ("EURGBP", "EURCHF", "AUDNZD", "GBPNZD", "NZDCHF")`
driven strictly by `ALLOWED_9_FX` via zero-circular independent triangular paths.

True Independent Triangular Synthetic Map (`ALLOWED_9_FX` only):
  - `EURGBP`: `peers=("EURUSD", "GBPUSD")`, `synth = EURUSD / GBPUSD`,
              `leg1=("EURUSD", +1)`, `leg2=("GBPUSD", -1)`
  - `EURCHF`: `peers=("EURUSD", "USDCHF")`, `synth = EURUSD * USDCHF`,
              `leg1=("EURUSD", +1)`, `leg2=("USDCHF", +1)`
  - `AUDNZD`: `peers=("AUDUSD", "GBPUSD", "GBPNZD")`, `synth = AUDUSD * GBPNZD / GBPUSD`,
              `leg1=("AUDUSD", +1)`, `leg2=("GBPNZD_OVER_GBPUSD", +1)`
  - `GBPNZD`: `peers=("GBPUSD", "AUDUSD", "AUDNZD")`, `synth = GBPUSD * AUDNZD / AUDUSD`,
              `leg1=("GBPUSD", +1)`, `leg2=("AUDNZD_OVER_AUDUSD", +1)`
  - `NZDCHF`: `peers=("AUDUSD", "USDCHF", "AUDNZD")`, `synth = AUDUSD * USDCHF / AUDNZD`,
              `leg1=("AUDUSD_OVER_AUDNZD", +1)`, `leg2=("USDCHF", +1)`

Six Fast `M15-H1` Families (`TLL_01..TLL_06`):
  - `TLL_01`: `SYNTH_CROSS_DISLOCATION_FADE`
  - `TLL_02`: `MAJOR_LEG_IMPULSE_LEADLAG`
  - `TLL_03`: `ROLLING_COINT_RESID_ZSCORE`
  - `TLL_04`: `SESSION_FIX_TRIANGULAR_FLOW`
  - `TLL_05`: `CROSS_SQUEEZE_SYNTH_BREAKOUT`
  - `TLL_06`: `TRIANGULAR_ASYM_PULLBACK`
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
    apply_exit_profile,
    apply_side_filter,
    atr,
    bollinger,
    calc_ibs,
    cartesian_grid,
    compute_account_metrics,
    efficiency_ratio,
    ema,
    evaluate_ta_candidate,
    finalize_signals,
    grade_dual_era_viability,
    keltner,
    rsi,
    shift_past,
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
# 0. Strict Allow-Lists, Independent Triangular Specs & Constants
# ==============================================================================
TARGET_5_NEW_FX: Tuple[str, ...] = ("EURGBP", "EURCHF", "AUDNZD", "GBPNZD", "NZDCHF")
TARGET_5_SET: frozenset[str] = frozenset(TARGET_5_NEW_FX)
MAJOR_USD_LEGS: Tuple[str, ...] = ("EURUSD", "GBPUSD", "USDCHF", "AUDUSD")
ALLOWED_9_FX: Tuple[str, ...] = TARGET_5_NEW_FX + MAJOR_USD_LEGS
ALLOWED_9_SET: frozenset[str] = frozenset(ALLOWED_9_FX)

VALID_TIMEFRAMES: Tuple[int, ...] = (15, 30, 60)
CLI_ALLOWED_TIMEFRAMES: frozenset[int] = frozenset({15, 30, 60})

TLL_FAMILIES: Tuple[str, ...] = (
    "TLL_01",
    "TLL_02",
    "TLL_03",
    "TLL_04",
    "TLL_05",
    "TLL_06",
)
TLL_FAMILY_NAMES: Dict[str, str] = {
    "TLL_01": "SYNTH_CROSS_DISLOCATION_FADE",
    "TLL_02": "MAJOR_LEG_IMPULSE_LEADLAG",
    "TLL_03": "ROLLING_COINT_RESID_ZSCORE",
    "TLL_04": "SESSION_FIX_TRIANGULAR_FLOW",
    "TLL_05": "CROSS_SQUEEZE_SYNTH_BREAKOUT",
    "TLL_06": "TRIANGULAR_ASYM_PULLBACK",
}

# True independent triangular map (`ALLOWED_9_FX` only, zero circular self-division).
# Each leg tuple `(num_sym, den_sym_or_None)` represents `num_sym` if `den is None`,
# else ratio `num_sym / den_sym`.
TRI_SPECS: Dict[str, Dict[str, Any]] = {
    "EURGBP": {
        "peers": ("EURUSD", "GBPUSD"),
        "leg1_name": "EURUSD",
        "leg1_expr": ("EURUSD", None),
        "leg1_sign": 1.0,
        "leg2_name": "GBPUSD",
        "leg2_expr": ("GBPUSD", None),
        "leg2_sign": -1.0,
        "synth_desc": "EURUSD / GBPUSD",
    },
    "EURCHF": {
        "peers": ("EURUSD", "USDCHF"),
        "leg1_name": "EURUSD",
        "leg1_expr": ("EURUSD", None),
        "leg1_sign": 1.0,
        "leg2_name": "USDCHF",
        "leg2_expr": ("USDCHF", None),
        "leg2_sign": 1.0,
        "synth_desc": "EURUSD * USDCHF",
    },
    "AUDNZD": {
        "peers": ("AUDUSD", "GBPUSD", "GBPNZD"),
        "leg1_name": "AUDUSD",
        "leg1_expr": ("AUDUSD", None),
        "leg1_sign": 1.0,
        "leg2_name": "GBPNZD_OVER_GBPUSD",
        "leg2_expr": ("GBPNZD", "GBPUSD"),
        "leg2_sign": 1.0,
        "synth_desc": "AUDUSD * GBPNZD / GBPUSD",
    },
    "GBPNZD": {
        "peers": ("GBPUSD", "AUDUSD", "AUDNZD"),
        "leg1_name": "GBPUSD",
        "leg1_expr": ("GBPUSD", None),
        "leg1_sign": 1.0,
        "leg2_name": "AUDNZD_OVER_AUDUSD",
        "leg2_expr": ("AUDNZD", "AUDUSD"),
        "leg2_sign": 1.0,
        "synth_desc": "GBPUSD * AUDNZD / AUDUSD",
    },
    "NZDCHF": {
        "peers": ("AUDUSD", "USDCHF", "AUDNZD"),
        "leg1_name": "AUDUSD_OVER_AUDNZD",
        "leg1_expr": ("AUDUSD", "AUDNZD"),
        "leg1_sign": 1.0,
        "leg2_name": "USDCHF",
        "leg2_expr": ("USDCHF", None),
        "leg2_sign": 1.0,
        "synth_desc": "AUDUSD * USDCHF / AUDNZD",
    },
}

DEFAULT_TARGET_RISK_USD = 95.0
WARMUP_PREV_WEEKS = 4
HOLDOUT_CHUNK_WEEKS = 20
EXISTING_OVERLAP_MAX_PCT = 25.0
PEER_OVERLAP_MAX_PCT = 25.0
CERT_MIN_COMB_ANN_PCT = 5.00
MAX_COMPOSITES = 350

_Z_WINDOWS: Tuple[int, ...] = (48, 96)
_BURST_KS: Tuple[int, ...] = (1, 2, 3)
_OLS_WINDOWS: Tuple[int, ...] = (48, 96)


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
                f"Invalid timeframe {tf}; strictly allow-listed in {sorted(CLI_ALLOWED_TIMEFRAMES)}."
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
        req.update(TRI_SPECS[sym]["peers"])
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


# ==============================================================================
# 2. Quarantined Discovery Vault / M15 Loader & `/tmp/tll_disc_cache/`
# ==============================================================================
def _resolve_tll_cache_dir(cache_dir: Optional[Path] = None) -> Path:
    if cache_dir is not None:
        p = Path(cache_dir)
        p.mkdir(parents=True, exist_ok=True)
        return p
    base = Path("/tmp") if Path("/tmp").exists() else Path(tempfile.gettempdir())
    p = base / "tll_disc_cache"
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
    c_dir = _resolve_tll_cache_dir(cache_dir)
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
    Strictly builds `<SYM>_disc_m15.parquet` under `/tmp/tll_disc_cache/` using ONLY
    quarantined Discovery weeks:
      - `era_2015_2019`: W1..80 (`week_num 1..80`) + W181..261 (`week_num 181..261`)
      - `era_2021_2026`: W1..100 (`week_num 1001..1100`) + W201..300 (`week_num 1201..1300`)
    """
    sym_u = str(sym).strip().upper()
    if sym_u not in ALLOWED_9_SET:
        raise ValueError(f"Symbol {sym_u!r} is not in ALLOWED_9_FX")

    out_dir = _resolve_tll_cache_dir(cache_dir)
    out_pq = out_dir / f"{sym_u}_disc_m15.parquet"
    if out_pq.is_file():
        df_chk = pd.read_parquet(out_pq)
        _assert_no_holdout_week_nums(df_chk, str(out_pq), sym_u)
        return out_pq

    ps = float(PIP_SIZES[sym_u])
    era15_weeks = list(range(1, 81)) + list(range(181, 262))
    era21_weeks = list(range(1, 101)) + list(range(201, 301))

    assert not any(81 <= w <= 180 for w in era15_weeks), "Era 15-19 Holdout weeks leaked into task list!"
    assert not any(101 <= w <= 200 for w in era21_weeks), "Era 21-26 Holdout weeks leaked into task list!"

    tasks: List[Tuple[str, float, int, int]] = []
    era15_dir = sym_dir / "era_2015_2019"
    for w in era15_weeks:
        wp = _find_week_file(era15_dir, w)
        if wp is not None:
            tasks.append((str(wp), ps, w, w))

    era21_dir = sym_dir / "era_2021_2026"
    for w in era21_weeks:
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
    print(f"[TLL CACHE] Built Discovery M15 cache for {sym_u}: {len(full)} bars -> {out_pq}", flush=True)
    return out_pq


def load_tll_discovery_segments(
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
# 3. Strictly Causal Independent Triangular Alignment & Feature Engineering
# ==============================================================================
def _extract_m15_close_series(peer_m15_source: Any, sym: str) -> pd.Series:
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
            return _extract_m15_close_series(obj.rename(sym).to_frame(), sym)
        df = _normalize_dt_index(obj)
        if df.empty or "close" not in df.columns:
            return pd.Series(dtype=np.float64)
        return df["close"].dropna().astype(np.float64)
    return pd.Series(dtype=np.float64)


def _resample_close_to_tf(ser: pd.Series, sym: str, tf_min: int) -> pd.DataFrame:
    if ser.empty:
        return pd.DataFrame()
    idx = pd.to_datetime(ser.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    vals = ser.to_numpy(dtype=np.float64)
    df = pd.DataFrame({"open": vals, "high": vals, "low": vals, "close": vals}, index=idx.as_unit("ms")).dropna()
    df = df.sort_index()
    if df.index.has_duplicates:
        df = df[~df.index.duplicated(keep="last")]
    if df.empty:
        return pd.DataFrame()
    if int(tf_min) == 15:
        return df
    ps = float(PIP_SIZES.get(sym, 0.0001))
    res = resample_causal_bars(df, timeframe_min=int(tf_min), pip_size=ps)
    if res.empty:
        return pd.DataFrame()
    return res[["open", "high", "low", "close"]].astype(np.float64)


def align_triangular_peers_to_bars(
    bars: pd.DataFrame,
    peer_m15_source: Any,
    tf_min: int,
    target_symbol: str,
) -> Tuple[Dict[str, np.ndarray], pd.DatetimeIndex, int]:
    """
    Strictly causally aligns every peer M15 close backward onto target `bars`
    via `align_htf_to_ltf(..., direction="backward")` (`T_peer_close <= T_target_close`,
    ZERO `.bfill()`). Prepends strictly prior target warmup bars `< bars.index[0]`
    only if present in `peer_m15_source`.
    """
    t_sym = validate_target_symbol(target_symbol)
    spec = TRI_SPECS[t_sym]
    peers: Tuple[str, ...] = spec["peers"]

    bars_idx = pd.to_datetime(bars.index)
    if bars_idx.tz is not None:
        bars_idx = bars_idx.tz_localize(None)
    bars_idx = bars_idx.as_unit("ms")

    if len(bars_idx) == 0:
        return {}, bars_idx, 0

    first_bar_ts = bars_idx[0]
    pre_idx = pd.DatetimeIndex([], dtype="datetime64[ms]")
    t_pre_df = pd.DataFrame()
    t_m15_ser = _extract_m15_close_series(peer_m15_source, t_sym)
    if not t_m15_ser.empty:
        t_tf_df = _resample_close_to_tf(t_m15_ser, t_sym, int(tf_min))
        if not t_tf_df.empty:
            t_pre_df = t_tf_df.loc[t_tf_df.index < first_bar_ts]
            if not t_pre_df.empty:
                pre_idx = t_pre_df.index

    n_pre = int(len(pre_idx))
    ext_idx = pre_idx.append(bars_idx) if n_pre > 0 else bars_idx
    ext_base = pd.DataFrame(index=ext_idx)
    ext_base.index.name = "ts"
    n_ext = len(ext_idx)

    out: Dict[str, np.ndarray] = {}
    for col, short_k in (("open", "t_o"), ("high", "t_h"), ("low", "t_l"), ("close", "t_c")):
        t_arr = bars[col].to_numpy(dtype=np.float64)
        if n_pre > 0 and not t_pre_df.empty:
            pre_al = align_htf_to_ltf(pd.DataFrame(index=pre_idx), t_pre_df[[col]])[col].to_numpy(dtype=np.float64)
            out[short_k] = np.concatenate([pre_al, t_arr])
        else:
            out[short_k] = t_arr

    for p_sym in peers:
        p_ser = _extract_m15_close_series(peer_m15_source, p_sym)
        if p_ser.empty:
            out[p_sym] = np.full(n_ext, np.nan, dtype=np.float64)
            continue
        p_df = p_ser.rename(p_sym).to_frame()
        aligned_df = align_htf_to_ltf(ext_base, p_df)
        out[p_sym] = aligned_df[p_sym].to_numpy(dtype=np.float64)

    return out, ext_idx, n_pre


def _causal_lagged_ols_resid_and_ar1(
    y: np.ndarray,
    x: np.ndarray,
    ols_w: int,
    z_w: int = 48,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Strictly causal lagged rolling OLS residual (`beta_{t-1}`, `alpha_{t-1}` from
    rolling cov/var shifted by 1 bar) + causal z-score + rolling lag-1 autocorrelation `ar1`.
    Uses chunked `sliding_window_view` so truncated prefixes produce zero float drift.
    """
    n = len(y)
    w = int(ols_w)
    beta_raw = np.full(n, np.nan, dtype=np.float64)
    alpha_raw = np.full(n, np.nan, dtype=np.float64)
    resid = np.full(n, np.nan, dtype=np.float64)
    resid_z = np.full(n, np.nan, dtype=np.float64)
    ar1 = np.full(n, np.nan, dtype=np.float64)

    if n <= w + 2 or w < 4:
        return resid, resid_z, ar1, beta_raw

    yw_all = np.lib.stride_tricks.sliding_window_view(y, w)
    xw_all = np.lib.stride_tricks.sliding_window_view(x, w)
    m = len(yw_all)
    chunk = 8192
    with np.errstate(invalid="ignore", divide="ignore"):
        for start in range(0, m, chunk):
            end = min(start + chunk, m)
            yw = yw_all[start:end]
            xw = xw_all[start:end]
            fin = np.isfinite(yw).all(axis=1) & np.isfinite(xw).all(axis=1)
            safe_y = np.where(fin[:, None], yw, 0.0)
            safe_x = np.where(fin[:, None], xw, 0.0)
            ym = safe_y.mean(axis=1)
            xm = safe_x.mean(axis=1)
            yc = safe_y - ym[:, None]
            xc = safe_x - xm[:, None]
            sxx = np.einsum("ij,ij->i", xc, xc)
            sxy = np.einsum("ij,ij->i", xc, yc)
            ok = fin & (sxx > 1e-12)
            b_c = np.where(ok, sxy / np.where(ok, sxx, 1.0), np.nan)
            a_c = np.where(ok, ym - b_c * xm, np.nan)
            sl = slice(w - 1 + start, w - 1 + end)
            beta_raw[sl] = b_c
            alpha_raw[sl] = a_c

    beta_lag = shift_past(beta_raw, 1)
    alpha_lag = shift_past(alpha_raw, 1)
    ok_res = np.isfinite(y) & np.isfinite(x) & np.isfinite(beta_lag) & np.isfinite(alpha_lag)
    resid[ok_res] = y[ok_res] - (alpha_lag[ok_res] + beta_lag[ok_res] * x[ok_res])
    resid_z = zscore(resid, int(z_w))

    r_lag = shift_past(resid, 1)
    if n >= w + 2:
        w0_all = np.lib.stride_tricks.sliding_window_view(resid, w)
        w1_all = np.lib.stride_tricks.sliding_window_view(r_lag, w)
        m2 = len(w0_all)
        with np.errstate(invalid="ignore", divide="ignore"):
            for start in range(0, m2, chunk):
                end = min(start + chunk, m2)
                w0 = w0_all[start:end]
                w1 = w1_all[start:end]
                fin = np.isfinite(w0).all(axis=1) & np.isfinite(w1).all(axis=1)
                s0 = np.where(fin[:, None], w0, 0.0)
                s1 = np.where(fin[:, None], w1, 0.0)
                c0 = s0 - s0.mean(axis=1)[:, None]
                c1 = s1 - s1.mean(axis=1)[:, None]
                v0 = np.einsum("ij,ij->i", c0, c0)
                v1 = np.einsum("ij,ij->i", c1, c1)
                cov = np.einsum("ij,ij->i", c0, c1)
                den = np.sqrt(np.maximum(v0 * v1, 0.0))
                ok = fin & (den > 1e-15)
                ar1[w - 1 + start : w - 1 + end] = np.where(ok, cov / np.where(ok, den, 1.0), np.nan)

    return resid, resid_z, ar1, beta_lag


def _eval_leg_log(aligned: Dict[str, np.ndarray], expr: Tuple[str, Optional[str]], sign: float) -> np.ndarray:
    num_s, den_s = expr
    lp = _safe_log(aligned[num_s])
    if den_s is not None:
        lp = lp - _safe_log(aligned[den_s])
    return float(sign) * lp


def compute_tll_feature_bundle(
    aligned: Dict[str, np.ndarray],
    target_symbol: str,
    n_pre: int = 0,
) -> Dict[str, np.ndarray]:
    """
    Computes strictly causal triangular relative-value & lead-lag features from
    backward-aligned peer M15 closes and target spot closes, slicing `[n_pre:]`.
    """
    t_sym = validate_target_symbol(target_symbol)
    if not aligned or "t_c" not in aligned:
        return {}
    t_c = aligned["t_c"]
    n_ext = len(t_c)
    if n_ext - int(n_pre) <= 0:
        return {}

    spec = TRI_SPECS[t_sym]
    log_spot = _safe_log(t_c)
    log_l1 = _eval_leg_log(aligned, spec["leg1_expr"], float(spec["leg1_sign"]))
    log_l2 = _eval_leg_log(aligned, spec["leg2_expr"], float(spec["leg2_sign"]))
    log_synth = log_l1 + log_l2

    def _keep(arr: np.ndarray) -> np.ndarray:
        return np.ascontiguousarray(arr[n_pre:], dtype=np.float64)

    feats: Dict[str, np.ndarray] = {}
    basis = log_spot - log_synth
    feats["basis"] = _keep(basis)
    feats["log_synth"] = _keep(log_synth)

    for zw in _Z_WINDOWS:
        bz = zscore(basis, zw)
        feats[f"basis_z_{zw}"] = _keep(bz)
        feats[f"pbasis_z_{zw}"] = _keep(shift_past(bz, 1))

    tr_s = np.abs(log_synth - shift_past(log_synth, 1))
    synth_atr14 = (
        pd.Series(tr_s, dtype=np.float64)
        .ewm(alpha=1.0 / 14.0, adjust=False, min_periods=14)
        .mean()
        .to_numpy(dtype=np.float64)
    )
    feats["synth_atr14"] = _keep(synth_atr14)

    for k in _BURST_KS:
        sr = log_synth - shift_past(log_synth, k)
        spr = log_spot - shift_past(log_spot, k)
        l1r = log_l1 - shift_past(log_l1, k)
        l2r = log_l2 - shift_past(log_l2, k)
        simp = sr / np.maximum(synth_atr14, 1e-8)
        feats[f"synth_ret_{k}"] = _keep(sr)
        feats[f"spot_ret_{k}"] = _keep(spr)
        feats[f"leg1_ret_{k}"] = _keep(l1r)
        feats[f"leg2_ret_{k}"] = _keep(l2r)
        feats[f"synth_imp_{k}"] = _keep(simp)

    s_ema_f = ema(log_synth, 12)
    s_ema_s = ema(log_synth, 36)
    synth_trend = (s_ema_f - s_ema_s) / np.maximum(synth_atr14, 1e-8)
    feats["synth_trend"] = _keep(synth_trend)

    for ow in _OLS_WINDOWS:
        _, rz, ar1, _ = _causal_lagged_ols_resid_and_ar1(log_spot, log_synth, ols_w=ow, z_w=48)
        feats[f"coint_rz_{ow}"] = _keep(rz)
        feats[f"pcoint_rz_{ow}"] = _keep(shift_past(rz, 1))
        feats[f"coint_ar1_{ow}"] = _keep(ar1)

    return feats


def precompute_tll_indicators(
    ctx: Dict[str, Any],
    tll_feats: Dict[str, np.ndarray],
) -> Dict[str, Any]:
    """Combines target OHLC + `ta_edge_sop.lib` indicators with triangular lead-lag features."""
    n = int(ctx["n"])
    if n == 0:
        return {**ctx, **tll_feats, "sp_ok_cache": {}}

    h = np.asarray(ctx["h"], dtype=np.float64)
    l = np.asarray(ctx["l"], dtype=np.float64)
    c = np.asarray(ctx["c"], dtype=np.float64)
    ps = float(ctx["ps"])

    atr14 = atr(h, l, c, 14)
    atr14_pips = np.maximum(atr14 / ps, 3.0)
    ibs = calc_ibs(h, l, c)
    rsi5 = rsi(c, 5)
    bb_mid, bb_up, bb_lo = bollinger(c, p=20, k=2.0)
    kc_mid, kc_up, kc_lo = keltner(h, l, c, ema_p=20, atr_p=14, mult=1.5)
    sqz_ratio = (bb_up - bb_lo) / np.maximum(kc_up - kc_lo, 1e-12)

    return {
        **ctx,
        **tll_feats,
        "h": h,
        "l": l,
        "c": c,
        "ibs": ibs,
        "atr14": atr14,
        "atr14_pips": atr14_pips,
        "e20": ema(c, 20),
        "rsi5": rsi5,
        "p_rsi5": shift_past(rsi5, 1),
        "bb_mid": bb_mid,
        "kc_mid": kc_mid,
        "sqz_ratio": sqz_ratio,
        "sp_ok_cache": {},
    }


# ==============================================================================
# 4. 6 Fast `M15-H1` Families (`TLL_01..TLL_06`)
# ==============================================================================
def build_tll_family_grid(family: str) -> List[Dict[str, Any]]:
    """Builds compact `M15-H1` grid (~24-36 configs/family/TF => ~468 configs/symbol)."""
    f = str(family).strip().upper()
    if f == "TLL_01":
        rows = cartesian_grid(
            z_w=_Z_WINDOWS,
            z_th=(1.8, 2.3),
            tight_frac=(0.65, 0.85),
            er_max=(0.45,),
            side=("both",),
            ex_prof=(("ind_exit", 1.4, 2.8, 16), ("be_ratchet", 1.5, 3.0, 20), ("tp_stale", 1.4, 2.8, 18)),
        )
    elif f == "TLL_02":
        rows = cartesian_grid(
            burst_k=_BURST_KS,
            imp_th=(1.4, 2.0),
            lag_ratio=(0.45, 0.65),
            side=("both",),
            ex_prof=(("be_ratchet", 1.4, 2.8, 16), ("fast_cut_ratchet", 1.3, 2.6, 14)),
        )
    elif f == "TLL_03":
        rows = cartesian_grid(
            ols_w=_OLS_WINDOWS,
            z_th=(1.7, 2.2),
            ar1_max=(0.90, 0.96),
            side=("both",),
            ex_prof=(("ind_exit", 1.4, 2.8, 16), ("be_ratchet", 1.5, 3.0, 20), ("tp_stale", 1.4, 2.8, 18)),
        )
    elif f == "TLL_04":
        rows = cartesian_grid(
            sess_win=("07_10", "14_17", "22_02"),
            flow_mode=("fade", "burst"),
            th_lvl=(1.5, 2.0),
            side=("both",),
            ex_prof=(("be_ratchet", 1.4, 2.8, 14), ("ind_exit", 1.3, 2.6, 12)),
        )
    elif f == "TLL_05":
        rows = cartesian_grid(
            sqz_ratio=(1.00, 1.20),
            imp_th=(1.1, 1.6),
            leg_sync=("synth", "both"),
            side=("both",),
            ex_prof=(("chandelier_22", 1.5, 3.6, 24), ("be_ratchet", 1.4, 3.2, 20), ("ind_exit", 1.4, 3.0, 20)),
        )
    elif f == "TLL_06":
        rows = cartesian_grid(
            trend_th=(0.8, 1.5, 2.2),
            rsi_th=(35.0, 45.0),
            side=("long_only", "short_only"),
            ex_prof=(("be_ratchet", 1.5, 3.6, 26), ("chandelier_22", 1.6, 4.2, 32), ("chandelier_15", 1.5, 3.8, 28)),
        )
    else:
        raise ValueError(f"Unknown TLL family: {family!r}")

    grid: List[Dict[str, Any]] = []
    for r in rows:
        ex_m, sl_m, tp_m, mh = r.pop("ex_prof")
        r["exit_mode"] = ex_m
        r["sl_m"] = float(sl_m)
        r["tp_m"] = float(tp_m)
        r["max_hold"] = int(mh)
        r["atr_max"] = 1.85
        r["roll_flat"] = -1
        r["prog_lock"] = 1 if f == "TLL_06" else 0
        r["sizing_mode"] = "atr_norm"
        r["target_risk_usd"] = float(DEFAULT_TARGET_RISK_USD)
        grid.append(r)
    return grid


def _session_window_mask(o_hr: np.ndarray, sess_win: str) -> np.ndarray:
    if sess_win == "07_10":
        return (o_hr >= 7) & (o_hr <= 10)
    if sess_win == "14_17":
        return (o_hr >= 14) & (o_hr <= 17)
    if sess_win == "22_02":
        return (o_hr >= 22) | (o_hr <= 2)
    raise ValueError(f"Unknown TLL_04 session window: {sess_win!r}")


def compute_tll_raw_entries(
    family: str,
    ind: Dict[str, Any],
    params: Dict[str, Any],
    max_sp: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Computes strictly causal `(es, el, ex_s, cnt)` for `TLL_01..TLL_06`."""
    f = str(family).strip().upper()
    n = int(ind["n"])
    if n <= 48:
        return np.zeros(n, dtype=np.int8), np.zeros(n, dtype=np.uint8), np.zeros(n, dtype=np.uint8), 0

    sp = np.asarray(ind["sp"], dtype=np.float64)
    sp_ok = ind["sp_ok_cache"].get(max_sp)
    if sp_ok is None:
        sp_ok = sp <= float(max_sp)
        ind["sp_ok_cache"][max_sp] = sp_ok

    o, c = ind["o"], ind["c"]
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

    sess_base_ok = (
        np.isfinite(atr14)
        & (atr14 > 0.0)
        & np.isfinite(ind["atr_rel"])
        & (ind["atr_rel"] <= amax)
        & (atr14_p * sl_m <= max_sl_p * 2.0)
        & sp_ok
    )
    base_ok = sess_base_ok & (c_hr < 20) & (o_hr < 20)

    sig_l = np.zeros(n, dtype=bool)
    sig_s = np.zeros(n, dtype=bool)
    el = np.zeros(n, dtype=bool)
    ex_s = np.zeros(n, dtype=bool)

    if f == "TLL_01":
        zw = int(params["z_w"])
        z_th = float(params["z_th"])
        tight_frac = float(params["tight_frac"])
        er_max = float(params["er_max"])
        bz = ind[f"basis_z_{zw}"]
        pbz = ind[f"pbasis_z_{zw}"]
        er_v = ind["er20"]
        tight_sp = sp <= (tight_frac * float(max_sp))
        fin = np.isfinite(bz) & np.isfinite(pbz) & np.isfinite(er_v)
        sig_l = (
            base_ok & tight_sp & fin & (er_v <= er_max)
            & ((bz <= -z_th) | (pbz <= -z_th))
            & ((bz > pbz) | (c > o))
            & (bz <= -0.5 * z_th)
            & ind["h4_not_strong_bear"]
        )
        sig_s = (
            base_ok & tight_sp & fin & (er_v <= er_max)
            & ((bz >= z_th) | (pbz >= z_th))
            & ((bz < pbz) | (c < o))
            & (bz >= 0.5 * z_th)
            & ind["h4_not_strong_bull"]
        )
        el = np.isfinite(bz) & (bz >= 0.0)
        ex_s = np.isfinite(bz) & (bz <= 0.0)

    elif f == "TLL_02":
        bk = int(params["burst_k"])
        imp_th = float(params["imp_th"])
        lag_ratio = float(params["lag_ratio"])
        sr = ind[f"synth_ret_{bk}"]
        spr = ind[f"spot_ret_{bk}"]
        simp = ind[f"synth_imp_{bk}"]
        fin = np.isfinite(sr) & np.isfinite(spr) & np.isfinite(simp)
        lag_ok = np.abs(spr) < (lag_ratio * np.abs(sr))
        sig_l = base_ok & fin & (simp >= imp_th) & lag_ok & ((sr - spr) > 0.0) & ind["h4_not_strong_bear"]
        sig_s = base_ok & fin & (simp <= -imp_th) & lag_ok & ((sr - spr) < 0.0) & ind["h4_not_strong_bull"]
        si1 = ind["synth_imp_1"]
        el = np.isfinite(si1) & (si1 <= -0.6)
        ex_s = np.isfinite(si1) & (si1 >= 0.6)

    elif f == "TLL_03":
        ow = int(params["ols_w"])
        z_th = float(params["z_th"])
        ar1_max = min(float(params["ar1_max"]), 0.96)
        rz = ind[f"coint_rz_{ow}"]
        prz = ind[f"pcoint_rz_{ow}"]
        ar1 = ind[f"coint_ar1_{ow}"]
        fin = np.isfinite(rz) & np.isfinite(prz) & np.isfinite(ar1)
        coint_ok = fin & (ar1 < ar1_max)
        sig_l = (
            base_ok & coint_ok
            & ((rz <= -z_th) | (prz <= -z_th))
            & ((rz > prz) | (ibs >= 0.45))
            & (rz <= -0.5 * z_th)
            & ind["h4_not_strong_bear"]
        )
        sig_s = (
            base_ok & coint_ok
            & ((rz >= z_th) | (prz >= z_th))
            & ((rz < prz) | (ibs <= 0.55))
            & (rz >= 0.5 * z_th)
            & ind["h4_not_strong_bull"]
        )
        el = np.isfinite(rz) & (rz >= 0.0)
        ex_s = np.isfinite(rz) & (rz <= 0.0)

    elif f == "TLL_04":
        sess_win = str(params["sess_win"])
        flow_mode = str(params["flow_mode"])
        th_lvl = float(params["th_lvl"])
        sess_m = _session_window_mask(o_hr, sess_win)
        if flow_mode == "fade":
            bz = ind["basis_z_48"]
            pbz = ind["pbasis_z_48"]
            fin = np.isfinite(bz) & np.isfinite(pbz)
            sig_l = sess_base_ok & sess_m & fin & (bz <= -th_lvl) & ((bz > pbz) | (ibs >= 0.40)) & ind["h4_not_strong_bear"]
            sig_s = sess_base_ok & sess_m & fin & (bz >= th_lvl) & ((bz < pbz) | (ibs <= 0.60)) & ind["h4_not_strong_bull"]
            el = np.isfinite(bz) & (bz >= 0.0)
            ex_s = np.isfinite(bz) & (bz <= 0.0)
        else:
            simp = ind["synth_imp_2"]
            sr = ind["synth_ret_2"]
            spr = ind["spot_ret_2"]
            fin = np.isfinite(simp) & np.isfinite(sr) & np.isfinite(spr)
            sig_l = sess_base_ok & sess_m & fin & (simp >= th_lvl) & ((sr - spr) > 0.0) & ind["h4_not_strong_bear"]
            sig_s = sess_base_ok & sess_m & fin & (simp <= -th_lvl) & ((sr - spr) < 0.0) & ind["h4_not_strong_bull"]
            si1 = ind["synth_imp_1"]
            el = np.isfinite(si1) & (si1 <= -0.5)
            ex_s = np.isfinite(si1) & (si1 >= 0.5)

    elif f == "TLL_05":
        sqz_th = float(params["sqz_ratio"])
        imp_th = float(params["imp_th"])
        leg_sync = str(params["leg_sync"])
        sqz_v = ind["sqz_ratio"]
        in_sqz = np.isfinite(sqz_v) & (sqz_v <= sqz_th)
        in_sqz_f = in_sqz.astype(np.float64)
        sqz_recent = in_sqz | (shift_past(in_sqz_f, 1) > 0.5) | (shift_past(in_sqz_f, 2) > 0.5)
        simp = ind["synth_imp_2"]
        l1r = ind["leg1_ret_2"]
        l2r = ind["leg2_ret_2"]
        bb_mid = ind["bb_mid"]
        kc_mid = ind["kc_mid"]
        fin = np.isfinite(simp) & np.isfinite(l1r) & np.isfinite(l2r) & np.isfinite(bb_mid) & np.isfinite(kc_mid)
        if leg_sync == "both":
            leg_l = (l1r > 0.0) & (l2r > 0.0)
            leg_s = (l1r < 0.0) & (l2r < 0.0)
        else:
            leg_l = np.ones(n, dtype=bool)
            leg_s = np.ones(n, dtype=bool)
        sig_l = base_ok & fin & sqz_recent & (c > bb_mid) & (c > o) & (simp >= imp_th) & leg_l & ind["h4_not_strong_bear"]
        sig_s = base_ok & fin & sqz_recent & (c < bb_mid) & (c < o) & (simp <= -imp_th) & leg_s & ind["h4_not_strong_bull"]
        si1 = ind["synth_imp_1"]
        el = (np.isfinite(kc_mid) & (c < kc_mid)) | (np.isfinite(si1) & (si1 <= -0.8))
        ex_s = (np.isfinite(kc_mid) & (c > kc_mid)) | (np.isfinite(si1) & (si1 >= 0.8))

    elif f == "TLL_06":
        trend_th = float(params["trend_th"])
        rsi_th = float(params["rsi_th"])
        strend = ind["synth_trend"]
        l1r3 = ind["leg1_ret_3"]
        l2r3 = ind["leg2_ret_3"]
        r5 = ind["rsi5"]
        pr5 = ind["p_rsi5"]
        e20 = ind["e20"]
        fin = np.isfinite(strend) & np.isfinite(l1r3) & np.isfinite(l2r3) & np.isfinite(r5) & np.isfinite(pr5) & np.isfinite(e20)
        pb_l = ((r5 <= rsi_th) | (pr5 <= rsi_th)) & (c > o) & (c <= e20 + 0.5 * atr14)
        pb_s = ((r5 >= (100.0 - rsi_th)) | (pr5 >= (100.0 - rsi_th))) & (c < o) & (c >= e20 - 0.5 * atr14)
        sig_l = base_ok & fin & (strend >= trend_th) & ((l1r3 + l2r3) > 0.0) & pb_l & ind["h4_bull"]
        sig_s = base_ok & fin & (strend <= -trend_th) & ((l1r3 + l2r3) < 0.0) & pb_s & ind["h4_bear"]
        el = (np.isfinite(strend) & (strend <= -0.5)) | (np.isfinite(e20) & (c < e20 - 0.5 * atr14))
        ex_s = (np.isfinite(strend) & (strend >= 0.5)) | (np.isfinite(e20) & (c > e20 + 0.5 * atr14))

    else:
        raise ValueError(f"Unknown TLL family: {family!r}")

    side = str(params.get("side", "both")).strip().lower()
    sig_l, sig_s = apply_side_filter(sig_l, sig_s, side)

    warm = min(n, 48)
    sig_l[:warm] = False
    sig_s[:warm] = False
    sl_f, ss_f, el_f, ex_f = finalize_signals(sig_l, sig_s, el, ex_s)
    es = np.zeros(n, dtype=np.int8)
    es[sl_f] = 1
    es[ss_f] = -1
    return es, el_f, ex_f, int(np.count_nonzero(es))


def compute_tll_signals(
    family: str,
    ind: Dict[str, Any],
    params: Dict[str, Any],
    max_sp: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    es, el, ex_s, cnt = compute_tll_raw_entries(family, ind, params, max_sp)
    n = int(ind["n"])
    if n == 0:
        return np.empty(0, dtype=np.int8), np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64), 0

    prof = apply_exit_profile(
        params,
        default_sl=1.5,
        default_tp=3.0,
        default_hold=20,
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
def build_tll_m15_component_arrays(
    m15_ctx: Dict[str, Any],
    comp_spec: Dict[str, Any],
    max_sp: float,
    tf_ind_map: Dict[int, Tuple[Dict[str, Any], Dict[str, Any]]],
    roll_flat: int = -1,
) -> Dict[str, Any]:
    """Maps a `TLL_*` component (`tf in {15, 30, 60}`) causally onto M15 bar-close timestamps."""
    tf_min = int(comp_spec["tf"])
    fam = str(comp_spec["family"]).upper()
    params = dict(comp_spec["params"])
    ctx_k, ind_k = tf_ind_map[tf_min]

    es_k, el_k, exs_k, _ = compute_tll_raw_entries(fam, ind_k, params, max_sp)
    prof = apply_exit_profile(
        params,
        default_sl=1.5,
        default_tp=3.0,
        default_hold=20,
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


def compute_tll_composite_m15_signals(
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
            build_tll_m15_component_arrays(m15_ctx, sp, max_sp, tf_ind_map, roll_flat=roll_flat)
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
    fri_close, week_end = compute_causal_week_end(bms, c_dow, c_hr)

    half_sp = 0.5 * sp * ps
    wick_pad = 0.20 * sp * ps
    bo, bh, bl, bc = o - half_sp, h - half_sp, l - half_sp - wick_pad, c - half_sp
    ao, ah, al, ac = o + half_sp, h + half_sp + wick_pad, l + half_sp, c + half_sp

    h1 = bars if int(tf_min) == 60 else resample_causal_bars(base_bars, timeframe_min=60, pip_size=ps)
    if h1.empty:
        atr_rel = np.ones(n_bars, dtype=np.float64)
    else:
        h1_h = h1["high"].to_numpy(np.float64)
        h1_l = h1["low"].to_numpy(np.float64)
        h1_c = h1["close"].to_numpy(np.float64)
        h1_df = pd.DataFrame(
            {"atr_rel": atr(h1_h, h1_l, h1_c, 14) / np.maximum(atr(h1_h, h1_l, h1_c, 50), 1e-9)},
            index=h1.index,
        )
        atr_rel = (h1_df if int(tf_min) == 60 else align_htf_to_ltf(bars, h1_df))["atr_rel"].fillna(1.0).to_numpy(np.float64)

    h4 = resample_causal_bars(base_bars, timeframe_min=240, pip_size=ps)
    if h4.empty:
        h4_e20 = np.full(n_bars, np.nan)
        h4_e50 = np.full(n_bars, np.nan)
        h4_e90 = np.full(n_bars, np.nan)
        h4_adx14 = np.full(n_bars, 20.0)
        h4_atr = np.full(n_bars, 10.0)
    else:
        h4_h = h4["high"].to_numpy(np.float64)
        h4_l_a = h4["low"].to_numpy(np.float64)
        h4_c = h4["close"].to_numpy(np.float64)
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


def run_standalone_tll_multipair(
    ticks: np.ndarray,
    peer_panel: pd.DataFrame,
    symbol: str,
    family: str,
    tf_min: int,
    params: Dict[str, Any],
    max_spread: float,
    pip_size: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_ticks = len(ticks)
    if n_ticks == 0 or peer_panel is None or len(peer_panel) == 0:
        return np.zeros(n_ticks, dtype=np.int8), np.zeros(n_ticks, dtype=np.float64), np.zeros(n_ticks, dtype=np.float64)

    t_sym = validate_target_symbol(symbol)
    base_bars = build_causal_time_bars(ticks, timeframe_min=15, pip_size=pip_size)
    if base_bars.empty:
        return np.zeros(n_ticks, dtype=np.int8), np.zeros(n_ticks, dtype=np.float64), np.zeros(n_ticks, dtype=np.float64)

    ctx = _build_tick_ctx_for_tf(base_bars, t_sym, int(tf_min), pip_size)
    if int(ctx["n"]) <= 48:
        return np.zeros(n_ticks, dtype=np.int8), np.zeros(n_ticks, dtype=np.float64), np.zeros(n_ticks, dtype=np.float64)

    aligned, _, n_pre = align_triangular_peers_to_bars(ctx["bars"], peer_panel, tf_min=int(tf_min), target_symbol=t_sym)
    feats = compute_tll_feature_bundle(aligned, t_sym, n_pre=n_pre)
    ind = precompute_tll_indicators(ctx, feats)
    bar_sigs, bar_sl, bar_tp, _ = compute_tll_signals(family, ind, params, max_spread)
    return _map_bars_to_ticks(ticks, ctx["cm"], bar_sigs, bar_sl, bar_tp, pip_size, max_spread)


def run_composite_tll_multipair(
    ticks: np.ndarray,
    peer_panel: pd.DataFrame,
    symbol: str,
    components: List[Dict[str, Any]],
    max_spread: float,
    pip_size: float,
    enable_trail: bool = True,
    loss_cd: int = 0,
    adv_cut: float = 0.0,
    roll_flat: int = -1,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_ticks = len(ticks)
    if n_ticks == 0 or peer_panel is None or len(peer_panel) == 0 or not components:
        return np.zeros(n_ticks, dtype=np.int8), np.zeros(n_ticks, dtype=np.float64), np.zeros(n_ticks, dtype=np.float64)

    t_sym = validate_target_symbol(symbol)
    base_bars = build_causal_time_bars(ticks, timeframe_min=15, pip_size=pip_size)
    if base_bars.empty or len(base_bars) <= 48:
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
        aligned_k, _, n_pre_k = align_triangular_peers_to_bars(ctx_k["bars"], peer_panel, tf_min=tf_k, target_symbol=t_sym)
        feats_k = compute_tll_feature_bundle(aligned_k, t_sym, n_pre=n_pre_k)
        ind_k = precompute_tll_indicators(ctx_k, feats_k)
        tf_ind_map[tf_k] = (ctx_k, ind_k)

    bar_sigs, bar_sl, bar_tp = compute_tll_composite_m15_signals(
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


def render_tll_strategy(cand: Dict[str, Any]) -> str:
    """Renders standalone or composite `.py` implementing `Strategy.generate_signals_multipair(ticks, peer_panel, symbol)`."""
    symbol = validate_target_symbol(str(cand["symbol"]))
    cid = str(cand["candidate_id"])
    family = str(cand["family"]).upper()
    tf_min = int(cand["tf"])
    max_sp = float(cand.get("max_spread", DEFAULT_SPREAD_LIMITS.get(symbol, 3.5)))
    t_risk = float(cand.get("target_risk_usd", DEFAULT_TARGET_RISK_USD))
    min_lot_v = float(cand.get("min_lot", 0.04))
    max_lot_v = float(cand.get("max_lot", 0.50))
    is_comp = bool(family.startswith("TLL_COMP") or "components" in cand)
    fam_name = str(cand.get("family_name", TLL_FAMILY_NAMES.get(family, family)))
    req_peers = [symbol] + list(TRI_SPECS[symbol]["peers"])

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
            "        return run_composite_tll_multipair(\n"
            "            ticks=ticks,\n"
            "            peer_panel=panel,\n"
            "            symbol=sym,\n"
            "            components=COMPONENTS,\n"
            "            max_spread=self.max_spread,\n"
            "            pip_size=ps,\n"
            "            enable_trail=ENABLE_TRAIL,\n"
            "            loss_cd=LOSS_CD,\n"
            "            adv_cut=ADV_CUT,\n"
            "            roll_flat=ROLL_FLAT,\n"
            "        )"
        )
        run_import = "run_composite_tll_multipair"
    else:
        params = dict(cand["params"])
        meta_block = f"PARAMS: Dict[str, Any] = {params!r}"
        body_call = (
            "        return run_standalone_tll_multipair(\n"
            "            ticks=ticks,\n"
            "            peer_panel=panel,\n"
            "            symbol=sym,\n"
            "            family=FAMILY,\n"
            "            tf_min=self.tf_min,\n"
            "            params=PARAMS,\n"
            "            max_spread=self.max_spread,\n"
            "            pip_size=ps,\n"
            "        )"
        )
        run_import = "run_standalone_tll_multipair"

    return f'''#!/usr/bin/env python3
"""Standalone Causal Triangular Lead-Lag Strategy: {cid} ({symbol} {family} M{tf_min})"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

from tick_engine.core.config import PIP_SIZES, PIP_VALUES_USD
from ta_edge_sop.four_frontiers.tri_leadlag_fx_miner import {run_import}

STRATEGY_TYPE = "MULTIPAIR_TRI_LEADLAG"
FAMILY = {family!r}
FAMILY_NAME = {fam_name!r}
REQUIRED_PEERS = {req_peers!r}
{meta_block}


class TriLeadLagStrategy:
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
        peer_panel: Optional[pd.DataFrame] = None,
        symbol: Optional[str] = None,
        *,
        peer_m15_panel: Optional[pd.DataFrame] = None,
        target_symbol: Optional[str] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        panel = peer_panel if peer_panel is not None else peer_m15_panel
        if panel is None:
            n = len(ticks)
            return np.zeros(n, dtype=np.int8), np.zeros(n, dtype=np.float64), np.zeros(n, dtype=np.float64)
        sym = (symbol or target_symbol or self.symbol).upper()
        ps = float(PIP_SIZES.get(sym, self.pip_size))
{body_call}

    def generate_signals(
        self,
        ticks: np.ndarray,
        peer_panel: Optional[pd.DataFrame] = None,
        **kwargs: Any,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        panel = peer_panel if peer_panel is not None else kwargs.get("peer_m15_panel")
        if panel is None:
            n = len(ticks)
            return np.zeros(n, dtype=np.int8), np.zeros(n, dtype=np.float64), np.zeros(n, dtype=np.float64)
        return self.generate_signals_multipair(ticks, panel, self.symbol)


Strategy = TriLeadLagStrategy
'''


def _ou_process(rng: np.random.Generator, n: int, phi: float, sigma: float) -> np.ndarray:
    out = np.zeros(n, dtype=np.float64)
    eps = rng.normal(0.0, sigma, n)
    cur = 0.0
    for i in range(n):
        cur = phi * cur + eps[i]
        out[i] = cur
    return out


def synthesize_tll_test_streams(
    target_symbol: Optional[str] = None,
    n_ticks: int = 17280,
    step_ms: int = 300_000,
    seed: int = 2026,
    start_ts_iso: str = "2025-01-06T00:00:00Z",
) -> Tuple[Dict[str, np.ndarray], pd.DataFrame]:
    """
    Synthesizes deterministic aligned multi-pair tick streams (~2.8 months of 5-min ticks ->
    5,760 dense M15 bars on weekdays) and M15 close panel.
    When `target_symbol` is provided, returns 4 aligned streams (`target + 3 peers` from
    `ALLOWED_9_FX`). Covers stationary OU cointegration, lead-lag bursts, UTC session
    windows (`07-10`, `14-17`, `22-02`), BB/KC squeezes, and multi-day H4 trends so
    ALL 6 families `TLL_01..TLL_06` emit valid causal signals across `M15..H1`.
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

    # Alternating compression (squeeze) + expansion (impulse) envelope + micro-bar swings
    sqz_env = np.where((idx_ar % 960) < 340, 0.20, 1.40)
    micro_osc = 0.0016 * np.sin(0.55 * idx_ar)
    burst_pulse = 0.0042 * np.tanh(3.5 * np.sin(1.9 * t + 0.4))

    def _make_driver(freq: float, phase: float, drift_amp: float = 0.022) -> np.ndarray:
        rw = np.cumsum(rng.normal(0.0, 0.00022, n_ticks))
        macro_trend = drift_amp * np.sin(0.28 * t + phase)
        wave = sqz_env * (0.015 * np.sin(freq * t + phase) + 0.005 * np.cos(2.3 * freq * t + phase))
        return rw + macro_trend + wave + burst_pulse * np.cos(phase) + micro_osc

    log_drv: Dict[str, np.ndarray] = {
        "EURUSD": np.log(1.09) + _make_driver(1.05, 0.2),
        "GBPUSD": np.log(1.28) + _make_driver(1.39, 1.7),
        "USDCHF": np.log(0.88) + _make_driver(1.17, 0.9),
        "AUDUSD": np.log(0.66) + _make_driver(1.63, 2.4),
        "NZDUSD": np.log(0.60) + _make_driver(1.81, 3.3),
    }

    def _lag(arr: np.ndarray, k: int) -> np.ndarray:
        if k <= 0:
            return arr
        out = np.empty_like(arr)
        out[:k] = arr[0]
        out[k:] = arr[:-k]
        return out

    # Crosses track true triangular parity with realistic 2-bar M15 lag + stationary OU basis (`ar1 < 0.90`)
    cross_true = {
        "EURGBP": log_drv["EURUSD"] - log_drv["GBPUSD"],
        "EURCHF": log_drv["EURUSD"] + log_drv["USDCHF"],
        "AUDNZD": log_drv["AUDUSD"] - log_drv["NZDUSD"],
        "GBPNZD": log_drv["GBPUSD"] - log_drv["NZDUSD"],
        "NZDCHF": log_drv["NZDUSD"] + log_drv["USDCHF"],
    }
    log_cross: Dict[str, np.ndarray] = {}
    for ci, (sym, true_lp) in enumerate(cross_true.items()):
        lag_lp = 0.35 * true_lp + 0.65 * _lag(true_lp, 6)
        ou_dev = _ou_process(rng, n_ticks, phi=0.80, sigma=0.0014) + 0.0038 * np.sin(3.4 * t + ci * 0.9)
        log_cross[sym] = lag_lp + ou_dev

    all_log: Dict[str, np.ndarray] = {**{k: v for k, v in log_drv.items() if k in ALLOWED_9_SET}, **log_cross}

    if target_symbol is not None:
        t_sym = validate_target_symbol(target_symbol)
        peers = list(TRI_SPECS[t_sym]["peers"])
        extra = [p for p in MAJOR_USD_LEGS if p != t_sym and p not in peers]
        chosen: List[str] = [t_sym] + peers
        while len(chosen) < 4 and extra:
            chosen.append(extra.pop(0))
        syms_to_build = chosen[:4]
    else:
        syms_to_build = list(ALLOWED_9_FX)

    ticks_map: Dict[str, np.ndarray] = {}
    m15_closes: Dict[str, pd.Series] = {}
    for sym in syms_to_build:
        ps = float(PIP_SIZES[sym])
        mid = np.exp(all_log[sym])
        half_sp = 0.5 * 0.85 * ps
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


def smoke_test_tll_strategy(
    code_str: str,
    symbol: str,
    ticks_map: Optional[Dict[str, np.ndarray]] = None,
    peer_panel: Optional[pd.DataFrame] = None,
    max_signals: int = 4,
    require_nonzero: bool = False,
) -> Dict[str, Any]:
    """
    Multi-Pair Gate-0 Prefix-Truncation Audit:
      - `ast.parse` + in-memory compile
      - Verifies `compute_lots` & `generate_signals(ticks, None)` zero-fallback
      - Truncates BOTH `ticks[:idx+1]` and `peer_panel.loc[<= t_cut]` and checks 0 violations.
    """
    sym = validate_target_symbol(symbol)
    ast.parse(code_str)
    ns: Dict[str, Any] = {"__name__": f"tll_gate0_{sym}", "__file__": str(ROOT_DIR / "v5.2" / f"tll_g0_{sym}.py")}
    exec(compile(code_str, f"<tll_g0_{sym}>", "exec"), ns)
    strat_cls = ns.get("Strategy")
    if strat_cls is None:
        raise ValueError("Rendered strategy missing `Strategy` alias")

    ps = float(PIP_SIZES[sym])
    inst = strat_cls(symbol=sym, asset=sym, pip_size=ps)
    lots_chk = float(inst.compute_lots(40.0))
    if not (float(inst.min_lot) <= lots_chk <= float(inst.max_lot)):
        return {"ok": False, "emitted_signals": 0, "tested_signals": 0, "violations": 1, "details": [f"bad_lots={lots_chk}"]}

    if ticks_map is None or peer_panel is None:
        ticks_map, peer_panel = synthesize_tll_test_streams(target_symbol=sym)

    ticks = ticks_map[sym]
    z0, z1, z2 = inst.generate_signals(ticks[: min(32, len(ticks))], None)
    if np.any(z0 != 0) or np.any(z1 != 0) or np.any(z2 != 0):
        return {"ok": False, "emitted_signals": 0, "tested_signals": 0, "violations": 1, "details": ["non_zero_without_peers"]}

    res = inst.generate_signals_multipair(ticks, peer_panel, sym)
    sigs, sl_a, tp_a = res[0], res[1], res[2]
    nz = np.where(sigs != 0)[0]

    tested = 0
    violations = 0
    details: List[str] = []
    for idx in nz[:max_signals]:
        t_cut = pd.to_datetime(int(ticks["timestamp"][idx]), unit="ms")
        t_sub = ticks[: idx + 1].copy()
        p_sub = peer_panel.loc[peer_panel.index <= t_cut].copy()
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
                    ns: Dict[str, Any] = {"__name__": f"tll_ex_{py_file.stem}", "__file__": str(py_file)}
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


def _load_chunk_ticks_safe(
    era_dir: Path,
    chunk_weeks: List[int],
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
            del ticks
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


def evaluate_tll_holdout(
    symbol: str,
    finalists: List[Dict[str, Any]],
    vault_dirs: Dict[str, Path],
    target_risk_usd: float = DEFAULT_TARGET_RISK_USD,
) -> None:
    """
    Strictly sequential (`workers=1`) Blind Dual-Era Raw-Tick Holdout:
      - `WARMUP_PREV_WEEKS = 4`, `HOLDOUT_CHUNK_WEEKS = 20`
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
    needed_peers = [sym] + list(TRI_SPECS[sym]["peers"])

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
        code = f.get("rendered_code") or f.get("code_str") or ""
        ns: Dict[str, Any] = {"__name__": f"tll_ho_{cid}", "__file__": str(ROOT_DIR / "v5.2" / f"{cid}.py")}
        exec(compile(code, f"<{cid}>", "exec"), ns)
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
            del peer_panel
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


def _persist_certified_outputs(
    finalists: List[Dict[str, Any]],
    sym_u: str,
    out_path_dir: Path,
    strat_dir: Optional[Path],
    skip_holdout: bool,
) -> List[Dict[str, Any]]:
    """
    Persists `.py` into `--strat-dir/<SYM>/` (and `--out-dir/<SYM>/`) ONLY when
    `holdout_tier in CERTIFIED_TIERS` and `comb_ann >= 5.00%`. Keeps `rendered_code`
    on finalists (all certified + top finalists).
    """
    certified: List[Dict[str, Any]] = []
    for idx_f, f in enumerate(finalists):
        f.pop("disc_ts", None)
        code = str(f.get("rendered_code") or f.get("code_str") or "")
        if code:
            f["rendered_code"] = code
        comb_ann = float(f.get("holdout_viability", {}).get("comb_ann_return_pct", 0.0))
        is_cert = (f.get("holdout_tier") in CERTIFIED_TIERS) and (comb_ann >= CERT_MIN_COMB_ANN_PCT)
        if is_cert and code:
            certified.append(f)
            f["code_str"] = code
            sym_sub = out_path_dir / sym_u
            sym_sub.mkdir(parents=True, exist_ok=True)
            sp_py = sym_sub / f"{f['candidate_id']}.py"
            sp_py.write_text(code, encoding="utf-8")
            f["strategy_file"] = str(sp_py)
            if strat_dir is not None:
                sd_sym = Path(strat_dir) / sym_u
                sd_sym.mkdir(parents=True, exist_ok=True)
                sd_py = sd_sym / f"{f['candidate_id']}.py"
                sd_py.write_text(code, encoding="utf-8")
                f["strat_dir_file"] = str(sd_py)
        elif not skip_holdout:
            f.pop("code_str", None)
            if idx_f >= 6 and (f.get("holdout_tier") not in CERTIFIED_TIERS):
                f.pop("rendered_code", None)
            for tk in ("holdout_15_19_tr", "holdout_21_26_tr", "holdout_15_19_stress_tr", "holdout_21_26_stress_tr"):
                f.pop(tk, None)
    return certified


def run_tll_symbol(
    sym: str,
    seg_panels: Dict[int, Dict[str, pd.DataFrame]],
    vault_dirs: Dict[str, Path],
    families: Sequence[str] = TLL_FAMILIES,
    timeframes: Sequence[int] = VALID_TIMEFRAMES,
    input_root: Path = Path("/kaggle/input"),
    out_dir: Path = Path("/kaggle/working/tri_leadlag"),
    strat_dir: Optional[Path] = None,
    target_risk_usd: float = DEFAULT_TARGET_RISK_USD,
    max_holdout_finalists: int = 12,
    skip_holdout: bool = False,
) -> Dict[str, Any]:
    t0 = time.time()
    sym_u = validate_target_symbol(sym)
    search_tfs = validate_timeframes(timeframes)
    fam_list = [str(f).strip().upper() for f in families if str(f).strip().upper() in TLL_FAMILY_NAMES]
    if not fam_list:
        raise ValueError(f"No valid TLL families requested: {families}")

    accel_type, accel_name = _detect_accelerator()
    max_sp = float(DEFAULT_SPREAD_LIMITS.get(sym_u, 3.5))
    print(
        f"[TLL START {sym_u}] accel={accel_type}:{accel_name} | fams={fam_list} | tfs={search_tfs} | risk=${target_risk_usd}",
        flush=True,
    )

    tf_segments: Dict[int, List[Dict[str, Any]]] = {}
    tf_inds: Dict[int, List[Dict[str, Any]]] = {}
    needed_tfs = sorted(set(search_tfs) | {15})
    for tf_min in needed_tfs:
        segs: List[Dict[str, Any]] = []
        inds: List[Dict[str, Any]] = []
        for si in range(4):
            ctx = _build_segment_context(seg_panels[si][sym_u], symbol=sym_u, tf_min=tf_min, seg_id=si, base_tf=15)
            aligned, _, n_pre = align_triangular_peers_to_bars(ctx["bars"], seg_panels[si], tf_min=tf_min, target_symbol=sym_u)
            feats = compute_tll_feature_bundle(aligned, sym_u, n_pre=n_pre)
            ind = precompute_tll_indicators(ctx, feats)
            segs.append(ctx)
            inds.append(ind)
        tf_segments[tf_min] = segs
        tf_inds[tf_min] = inds

    m15_segs = tf_segments[15]
    existing_seeds = _load_existing_seeds_safe(sym_u, strat_dir, input_root, m15_segs, seg_panels)
    tested_configs = 0
    disc_survivors: List[Dict[str, Any]] = []
    asym_survivors: List[Dict[str, Any]] = []
    near_misses: List[Dict[str, Any]] = []
    single_dir_misses: List[Dict[str, Any]] = []
    diag_pool: List[Dict[str, Any]] = []

    hope_profiles: Tuple[Tuple[str, float, float, int], ...] = (
        ("be_ratchet", 1.4, 2.8, 16),
        ("be_ratchet", 1.5, 3.4, 24),
        ("chandelier_22", 1.6, 4.0, 28),
        ("chandelier_15", 1.5, 3.6, 24),
        ("ind_exit", 1.4, 2.8, 18),
        ("fast_cut_ratchet", 1.3, 2.8, 16),
    )

    def _record_eval(cid: str, fam: str, tf_min: int, params: Dict[str, Any], r_usd: float, ev: Dict[str, Any]) -> Dict[str, Any]:
        side = str(params.get("side", "both")).strip().lower()
        asym_ok, asym_sc = _check_asym_disc_ok(ev, side)
        rec = {
            "candidate_id": cid,
            "symbol": sym_u,
            "family": fam,
            "family_name": TLL_FAMILY_NAMES[fam],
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
        grid = build_tll_family_grid(fam)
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
                    s, sl_a, tp_a, cnt = compute_tll_signals(fam, ind, params, max_sp)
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
            for ex_m, sl_m, tp_m, mh in hope_profiles:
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
                    "target_risk_usd": float(target_risk_usd),
                }
                seg_sigs_h = []
                tot_h = 0
                for ind_h in inds_h:
                    sh, sl_h, tp_h, cnth = compute_tll_signals(fam, ind_h, rp, max_sp)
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
                    target_risk_usd=float(target_risk_usd),
                    min_lot=0.04,
                    max_lot=0.50,
                )
                cid_h = f"{sym_u}_{fam}_M{tf_i}_REF{ri:02d}"
                _record_eval(cid_h, fam, tf_i, rp, float(target_risk_usd), ev_h)

    # Up to ~350 M15 `2X/3X` Composites (`_merge_composite_m15_kernel_v2`, roll_flat=-1, <25% overlap)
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
        if len(ortho) >= 12:
            break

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
            if added_d >= 2 or len(ortho) >= 16:
                break
        if len(ortho) >= 16:
            break

    pre_by_seg: List[List[Dict[str, Any]]] = [[] for _ in range(4)]
    for si in range(4):
        tf_map = {tf_k: (tf_segments[tf_k][si], tf_inds[tf_k][si]) for tf_k in needed_tfs}
        for sp_c in ortho:
            pre_by_seg[si].append(build_tll_m15_component_arrays(m15_segs[si], sp_c, max_sp, tf_map, roll_flat=-1))

    comp_survivors: List[Dict[str, Any]] = []
    comp_diag: List[Dict[str, Any]] = []
    comp_evals = 0
    n_o = len(ortho)
    if n_o >= 2:
        pair_ok = [[False] * n_o for _ in range(n_o)]
        for i in range(n_o):
            for j in range(i + 1, n_o):
                if _sym_overlap_pct(ortho[i].get("disc_ts", []), ortho[j].get("disc_ts", [])) < PEER_OVERLAP_MAX_PCT:
                    pair_ok[i][j] = pair_ok[j][i] = True

        combos: List[Tuple[int, ...]] = [(i, j) for i in range(n_o) for j in range(i + 1, n_o) if pair_ok[i][j]]
        max_3x = max(0, (MAX_COMPOSITES // 2) - len(combos))
        seen_3x: set[Tuple[int, ...]] = set()
        if max_3x > 0:
            for i in range(min(n_o, 10)):
                for j in range(i + 1, min(n_o, 12)):
                    if not pair_ok[i][j]:
                        continue
                    for k in range(j + 1, min(n_o, 16)):
                        if pair_ok[i][k] and pair_ok[j][k]:
                            tup3 = (i, j, k)
                            if tup3 not in seen_3x:
                                seen_3x.add(tup3)
                                combos.append(tup3)
                                if len(seen_3x) >= max_3x:
                                    break
                    if len(seen_3x) >= max_3x:
                        break
                if len(seen_3x) >= max_3x:
                    break

        for trail_flag in (True, False):
            tag = "TR" if trail_flag else "NT"
            for idxs in combos:
                if comp_evals >= MAX_COMPOSITES:
                    break
                specs = [ortho[x] for x in idxs]
                seg_sigs_c = [
                    compute_tll_composite_m15_signals(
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
                comp_evals += 1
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
                cid_raw = f"{sym_u}_TLLC_{tag}_{len(idxs)}X_" + "_".join(f"{ortho[x]['family'][-2:]}M{ortho[x]['tf']}" for x in idxs) + "_" + "".join(f"{x:02d}" for x in idxs)
                cid_c = _short_cid(cid_raw, f"{sym_u}|{tag}|{idxs}|{[ortho[x]['candidate_id'] for x in idxs]}")
                c_rec = {
                    "candidate_id": cid_c,
                    "symbol": sym_u,
                    "family": "TLL_COMP",
                    "family_name": f"TLL_COMPOSITE_{len(idxs)}X_{tag}",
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
            if comp_evals >= MAX_COMPOSITES:
                break

    comp_diag.sort(
        key=lambda x: (1 if x["disc_tier"] != "REJECTED" else 0, float(x["disc_score"]), float(x["diag_score"])),
        reverse=True,
    )

    # Finalist selection (<25% overlap vs existing & peers) + Gate-0 truncation audit
    smoke_ticks_map, smoke_panel = synthesize_tll_test_streams(target_symbol=sym_u, n_ticks=17280, step_ms=300_000, seed=2026)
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
        code_str = render_tll_strategy(c)
        smoke = smoke_test_tll_strategy(code_str, sym_u, ticks_map=smoke_ticks_map, peer_panel=smoke_panel)
        if not smoke["ok"] or int(smoke["violations"]) != 0:
            print(f"  [GATE-0 FAIL] {cid} smoke={smoke}", flush=True)
            return False
        c_copy = dict(c)
        c_copy["rendered_code"] = code_str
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
            if len(finalists) >= min(8, max_holdout_finalists):
                break
            _try_add(c, fam_cap=3)

    print(
        f"[TLL {sym_u} DISC] tested={tested_configs} comp_evals={comp_evals} disc_surv={len(disc_survivors)} "
        f"asym_surv={len(asym_survivors)} comp_surv={len(comp_survivors)} finalists={len(finalists)}",
        flush=True,
    )

    tf_segments.clear()
    tf_inds.clear()
    gc.collect()

    if not skip_holdout and finalists:
        evaluate_tll_holdout(sym_u, finalists, vault_dirs=vault_dirs, target_risk_usd=float(target_risk_usd))

    out_path_dir = Path(out_dir)
    out_path_dir.mkdir(parents=True, exist_ok=True)
    certified = _persist_certified_outputs(finalists, sym_u, out_path_dir, strat_dir, skip_holdout)

    diag_pool.sort(key=lambda x: (1 if x["disc_tier"] != "REJECTED" else 0, float(x["diag_score"])), reverse=True)
    best_ho_ann = max(
        [float(f.get("holdout_viability", {}).get("comb_ann_return_pct", 0.0)) for f in finalists],
        default=0.0,
    )
    report = {
        "symbol": sym_u,
        "mode": "tri_leadlag",
        "synth_formula": TRI_SPECS[sym_u]["synth_desc"],
        "accelerator": f"{accel_type}:{accel_name}",
        "families": fam_list,
        "timeframes": search_tfs,
        "warmup_prev_weeks": WARMUP_PREV_WEEKS,
        "tested_configs": int(tested_configs),
        "comp_evals": int(comp_evals),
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
    rp = out_path_dir / f"tri_leadlag_{sym_u}_report.json"
    rp.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"[TLL DONE {sym_u}] tested={tested_configs} disc={len(disc_survivors)} asym={len(asym_survivors)} "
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
      1. Validates `{15, 30, 60}` timeframe allow-list (rejecting `5, 120, 240, 480, 720, 1440`),
         `TARGET_5_NEW_FX` allow-list, Holdout leakage guard, and independent non-circular
         triangular math (`AUDNZD`, `GBPNZD`, `NZDCHF` algebra).
      2. Synthesizes 4 aligned multi-pair tick streams (target + 3 peers, ~2.8 months dense M15).
      3. Verifies ALL 6 families `TLL_01..TLL_06` emit nonzero signals and `0` Gate-0 truncation
         violations on ALL 6 rendered standalone strategies + rendered 2X composite across direct
         (`EURGBP`) and independent-NZD (`AUDNZD`) targets, plus signal emission & Gate-0 across
         `EURCHF`, `GBPNZD`, `NZDCHF`.
      4. Verifies `n=0` safety, `generate_signals(ticks, None)` zero-fallback, and conditional
         `--strat-dir` persistence rule (`holdout_tier in CERTIFIED_TIERS and comb_ann >= 5.00%`).
    """
    print("=== TRIANGULAR LEAD-LAG MINER OFFLINE GATE-0 SELF-TEST ===", flush=True)

    for bad_tf in (5, 10, 120, 180, 240, 360, 480, 720, 1440):
        try:
            validate_timeframes([bad_tf])
            raise AssertionError(f"Expected ValueError for invalid timeframe {bad_tf}")
        except ValueError:
            pass
    assert validate_timeframes([15, 30, 60]) == [15, 30, 60]

    for bad_sym in ("EURUSD", "INVALID", ""):
        try:
            validate_target_symbol(bad_sym)
            raise AssertionError(f"Expected ValueError for non-target symbol {bad_sym!r}")
        except ValueError:
            pass

    # Verify independent non-circular triangular map
    for t_sym, spec in TRI_SPECS.items():
        assert t_sym not in spec["peers"], f"Circular self-reference in {t_sym}"
        assert set(spec["peers"]).issubset(ALLOWED_9_SET), f"Disallowed peer in {t_sym}"

    # Verify Holdout leakage assertion & conditional --strat-dir writer
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        bad_pq = td_p / "EURGBP_disc_m15.parquet"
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

        # Verify conditional --strat-dir writer: ONLY certified + >= 5.00% writes .py
        strat_chk_dir = td_p / "strats"
        out_chk_dir = td_p / "out"
        mock_fins = [
            {
                "candidate_id": "CERT_PASS",
                "holdout_tier": "STRICT_DEPLOYABLE",
                "holdout_viability": {"comb_ann_return_pct": 5.50},
                "rendered_code": "# cert pass\n",
            },
            {
                "candidate_id": "CERT_LOW_ANN",
                "holdout_tier": "PORTFOLIO_COMPONENT",
                "holdout_viability": {"comb_ann_return_pct": 4.99},
                "rendered_code": "# low ann\n",
            },
            {
                "candidate_id": "REJECTED_HIGH_ANN",
                "holdout_tier": "REJECTED",
                "holdout_viability": {"comb_ann_return_pct": 8.00},
                "rendered_code": "# rejected\n",
            },
        ]
        cert_list = _persist_certified_outputs(mock_fins, "EURGBP", out_chk_dir, strat_chk_dir, skip_holdout=False)
        assert len(cert_list) == 1 and cert_list[0]["candidate_id"] == "CERT_PASS"
        assert (strat_chk_dir / "EURGBP" / "CERT_PASS.py").is_file()
        assert not (strat_chk_dir / "EURGBP" / "CERT_LOW_ANN.py").exists()
        assert not (strat_chk_dir / "EURGBP" / "REJECTED_HIGH_ANN.py").exists()

    print("[PASS] Guards, non-circular triangular map & --strat-dir rules verified.", flush=True)

    summary: Dict[str, Any] = {"symbols": {}, "total_violations": 0}
    gate0_targets = ("EURGBP", "AUDNZD")

    for sym in TARGET_5_NEW_FX:
        ticks_map, peer_panel = synthesize_tll_test_streams(target_symbol=sym, n_ticks=17280, step_ms=300_000, seed=2026)
        assert len(ticks_map) == 4 and peer_panel.shape[1] == 4, f"Expected 4 aligned streams for {sym}"
        ps = float(PIP_SIZES[sym])
        max_sp = float(DEFAULT_SPREAD_LIMITS.get(sym, 3.5))
        ticks = ticks_map[sym]
        n_ticks = len(ticks)
        pref_cut = int(0.72 * n_ticks)

        base_f = build_causal_time_bars(ticks, timeframe_min=15, pip_size=ps)
        base_p = build_causal_time_bars(ticks[:pref_cut].copy(), timeframe_min=15, pip_size=ps)
        t_cut = pd.to_datetime(int(ticks["timestamp"][pref_cut - 1]), unit="ms")
        panel_p = peer_panel.loc[peer_panel.index <= t_cut].copy()

        # Empty input safety check
        es_empty, sl_empty, tp_empty = run_standalone_tll_multipair(
            np.empty(0, dtype=TICK_DTYPE), peer_panel, sym, "TLL_01", 15, build_tll_family_grid("TLL_01")[0], max_sp, ps
        )
        assert len(es_empty) == 0 and len(sl_empty) == 0 and len(tp_empty) == 0

        sym_res: Dict[str, Any] = {"families": {}, "composites": {}}
        comp_specs: List[Dict[str, Any]] = []
        fams_tfs = list(zip(TLL_FAMILIES, (15, 30, 60, 15, 30, 60))) if sym in gate0_targets else [(f, 15) for f in TLL_FAMILIES]

        for fam, tf_c in fams_tfs:
            assert tf_c in VALID_TIMEFRAMES
            ctx_f = _build_tick_ctx_for_tf(base_f, sym, tf_c, ps)
            ctx_p = _build_tick_ctx_for_tf(base_p, sym, tf_c, ps)
            al_f, _, np_f = align_triangular_peers_to_bars(ctx_f["bars"], peer_panel, tf_min=tf_c, target_symbol=sym)
            al_p, _, np_p = align_triangular_peers_to_bars(ctx_p["bars"], panel_p, tf_min=tf_c, target_symbol=sym)
            ind_f = precompute_tll_indicators(ctx_f, compute_tll_feature_bundle(al_f, sym, n_pre=np_f))
            ind_p = precompute_tll_indicators(ctx_p, compute_tll_feature_bundle(al_p, sym, n_pre=np_p))

            grid = build_tll_family_grid(fam)
            assert 20 <= len(grid) <= 48, f"{fam} grid unexpected size: {len(grid)}"
            best_p: Optional[Dict[str, Any]] = None
            best_cnt = -1
            for p_try in grid:
                sf, _, _, _ = compute_tll_signals(fam, ind_f, p_try, max_sp)
                ec = int(np.count_nonzero((sf == 1) | (sf == -1)))
                if ec > best_cnt:
                    best_cnt = ec
                    best_p = p_try
                if ec >= 5:
                    break

            assert best_p is not None and best_cnt >= 2, f"{sym} {fam} M{tf_c} emitted only {best_cnt} signals"
            sf_f, _, _, _ = compute_tll_signals(fam, ind_f, best_p, max_sp)
            sf_p, _, _, _ = compute_tll_signals(fam, ind_p, best_p, max_sp)
            n_cmp = len(sf_p) - 1
            mism = int(np.count_nonzero(sf_f[:n_cmp] != sf_p[:n_cmp]))
            assert mism == 0, f"{sym} {fam} M{tf_c} raw truncation mismatch={mism}"

            fam_info: Dict[str, Any] = {"tf": tf_c, "raw_cnt": best_cnt, "ctx_mism": mism}
            if sym in gate0_targets:
                cand = {
                    "candidate_id": f"{sym}_{fam}_M{tf_c}_ST",
                    "symbol": sym,
                    "family": fam,
                    "tf": tf_c,
                    "params": best_p,
                    "max_spread": max_sp,
                    "target_risk_usd": DEFAULT_TARGET_RISK_USD,
                }
                code_str = render_tll_strategy(cand)
                gate0 = smoke_test_tll_strategy(
                    code_str, sym, ticks_map=ticks_map, peer_panel=peer_panel, require_nonzero=True
                )
                assert gate0["ok"] and gate0["violations"] == 0, f"{sym} {fam} Gate-0 fail: {gate0}"
                summary["total_violations"] += int(gate0["violations"])
                fam_info["gate0"] = gate0
                if len(comp_specs) < 2:
                    comp_specs.append({"family": fam, "tf": tf_c, "params": best_p})
                print(
                    f"[PASS] {sym} {fam} M{tf_c} | raw_entries={best_cnt} | ctx_mism={mism} | gate0={gate0}",
                    flush=True,
                )
            else:
                print(
                    f"[PASS] {sym} {fam} M{tf_c} | raw_entries={best_cnt} | ctx_mism={mism}",
                    flush=True,
                )
            sym_res["families"][fam] = fam_info

        if sym in gate0_targets:
            assert len(comp_specs) == 2
            m15_f = _build_tick_ctx_for_tf(base_f, sym, 15, ps)
            m15_p = _build_tick_ctx_for_tf(base_p, sym, 15, ps)
            tf_map_f: Dict[int, Tuple[Dict[str, Any], Dict[str, Any]]] = {}
            tf_map_p: Dict[int, Tuple[Dict[str, Any], Dict[str, Any]]] = {}
            for c_sp in comp_specs:
                tf_k = int(c_sp["tf"])
                if tf_k not in tf_map_f:
                    cf = _build_tick_ctx_for_tf(base_f, sym, tf_k, ps)
                    cp = _build_tick_ctx_for_tf(base_p, sym, tf_k, ps)
                    af, _, npf = align_triangular_peers_to_bars(cf["bars"], peer_panel, tf_min=tf_k, target_symbol=sym)
                    ap, _, npp = align_triangular_peers_to_bars(cp["bars"], panel_p, tf_min=tf_k, target_symbol=sym)
                    tf_map_f[tf_k] = (cf, precompute_tll_indicators(cf, compute_tll_feature_bundle(af, sym, n_pre=npf)))
                    tf_map_p[tf_k] = (cp, precompute_tll_indicators(cp, compute_tll_feature_bundle(ap, sym, n_pre=npp)))

            cs_f, _, _ = compute_tll_composite_m15_signals(
                m15_f, comp_specs, max_sp, tf_ind_map=tf_map_f, enable_trail=True, roll_flat=-1
            )
            cs_p, _, _ = compute_tll_composite_m15_signals(
                m15_p, comp_specs, max_sp, tf_ind_map=tf_map_p, enable_trail=True, roll_flat=-1
            )
            n_cmp_c = len(cs_p) - 1
            mism_c = int(np.count_nonzero(cs_f[:n_cmp_c] != cs_p[:n_cmp_c]))
            assert mism_c == 0, f"{sym} COMP_2X ctx truncation mismatch={mism_c}"

            ccand = {
                "candidate_id": f"{sym}_TLLC_TR_2X_ST",
                "symbol": sym,
                "family": "TLL_COMP",
                "tf": 15,
                "enable_trail": True,
                "roll_flat": -1,
                "components": comp_specs,
                "max_spread": max_sp,
                "target_risk_usd": DEFAULT_TARGET_RISK_USD,
            }
            code_c = render_tll_strategy(ccand)
            gate0_c = smoke_test_tll_strategy(
                code_c, sym, ticks_map=ticks_map, peer_panel=peer_panel, require_nonzero=True
            )
            assert gate0_c["ok"] and gate0_c["violations"] == 0, f"{sym} COMP_2X Gate-0 fail: {gate0_c}"
            summary["total_violations"] += int(gate0_c["violations"])
            sym_res["composites"]["2X_TR"] = {"ctx_mism": mism_c, "gate0": gate0_c}
            print(
                f"[PASS] {sym} COMP_2X_TR | ctx_mism={mism_c} | gate0={gate0_c}",
                flush=True,
            )

        summary["symbols"][sym] = sym_res

    assert summary["total_violations"] == 0, f"Self-test found {summary['total_violations']} violations!"
    print("=== ALL TRIANGULAR LEAD-LAG SELF-TESTS PASSED (0 VIOLATIONS) ===", flush=True)
    return summary


# ==============================================================================
# 10. CLI Entrypoint
# ==============================================================================
def main() -> None:
    parser = argparse.ArgumentParser(description="Triangular / USD-Leg M15-H1 Lead-Lag & RV Miner")
    parser.add_argument("--symbols", default=",".join(TARGET_5_NEW_FX), help="Comma-separated target FX crosses")
    parser.add_argument("--families", default=",".join(TLL_FAMILIES), help="Comma-separated TLL_01..TLL_06")
    parser.add_argument("--timeframes", default="15,30,60", help="Comma-separated TFs strictly in {15,30,60}")
    parser.add_argument("--input-root", default="/kaggle/input", help="Input root for ticks & *_disc_m15.parquet")
    parser.add_argument("--out-dir", default="/kaggle/working/tri_leadlag", help="Output directory")
    parser.add_argument("--strat-dir", default=str(ROOT_DIR / "v5.2" / "strategies"), help="Certified strategies dir")
    parser.add_argument("--target-risk-usd", type=float, default=DEFAULT_TARGET_RISK_USD, help="Target USD risk per trade")
    parser.add_argument("--max-holdout-finalists", type=int, default=12, help="Max finalists per symbol")
    parser.add_argument("--workers", type=int, default=1, help="Discovery cache worker count (Holdout enforces sequential workers=1)")
    parser.add_argument("--time-budget-sec", type=float, default=7200.0, help="Soft time budget across symbols (s)")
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
    seg_panels = load_tll_discovery_segments(
        required_symbols=req_syms,
        input_root=in_root,
        vault_dirs=vault_dirs,
        workers=int(args.workers),
    )

    runs: List[Dict[str, Any]] = []
    for sym in symbols:
        elapsed = time.time() - t_start
        if elapsed >= float(args.time_budget_sec):
            print(f"[TLL BUDGET] Stopping cleanly before {sym} ({elapsed:.0f}s >= {args.time_budget_sec:.0f}s)", flush=True)
            break
        if not args.skip_holdout and sym not in vault_dirs:
            print(f"[TLL SKIP] {sym}: raw vault missing under {in_root}", flush=True)
            continue

        rep = run_tll_symbol(
            sym=sym,
            seg_panels=seg_panels,
            vault_dirs=vault_dirs,
            families=families,
            timeframes=timeframes,
            input_root=in_root,
            out_dir=out_dir,
            strat_dir=strat_dir,
            target_risk_usd=float(args.target_risk_usd),
            max_holdout_finalists=int(args.max_holdout_finalists),
            skip_holdout=bool(args.skip_holdout),
        )
        runs.append({
            "symbol": sym,
            "tested_configs": rep["tested_configs"],
            "comp_evals": rep["comp_evals"],
            "disc_survivors": rep["disc_survivors_count"],
            "asym_survivors": rep["asym_survivors_count"],
            "comp_survivors": rep["comp_survivors_count"],
            "finalists": rep["holdout_finalists_count"],
            "certified": rep["certified_count"],
            "best_holdout_comb_ann_pct": rep["best_holdout_comb_ann_pct"],
            "elapsed_s": rep["elapsed_s"],
        })

    if not runs:
        raise RuntimeError(f"TLL miner ran 0/{len(symbols)} symbols under {in_root}")

    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "mode": "tri_leadlag",
        "timeframes": timeframes,
        "target_risk_usd": float(args.target_risk_usd),
        "warmup_prev_weeks": WARMUP_PREV_WEEKS,
        "runs": runs,
        "total_elapsed_s": round(time.time() - t_start, 1),
    }
    (out_dir / "tri_leadlag_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
