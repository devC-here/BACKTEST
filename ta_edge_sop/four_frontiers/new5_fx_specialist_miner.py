#!/usr/bin/env python3
"""
Wave 3 Cross-FX Specialist Miner (`ta_edge_sop/four_frontiers/new5_fx_specialist_miner.py`)
============================================================================================
Strictly-causal Discovery and blind raw-tick Dual-Era Holdout certifier targeting
the 5 newly added FX pairs (`AUDNZD`, `EURGBP`, `EURCHF`, `GBPNZD`, `NZDCHF`).

Features:
  - 8 strictly-causal single-pair specialist families (`FXS_01..FXS_08`) covering
    MTF equilibrium fade, BB/KC squeeze breakout-retest, causal prior-day/5-day
    pivot levels, directional drift asymmetry, Kaufman ER dual-regime routing,
    liquidity-sweep wick rejections, momentum exhaustion divergence, and high-freq
    M15-M60 volatility-clamped micro-trends.
  - Strictly valid `_exit_flags_from_mode` modes (`tp_time`, `be_ratchet`,
    `chandelier_22`, `ind_exit`, `tp_stale`).
  - 4-stage pipeline:
      1) Multi-TF Discovery (`15,30,45,60,120,180,240`) with `evaluate_ta_candidate`
      2) 8-profile Hope Refiner over top per-family Discovery seeds
      3) 2X/3X M15 Composites (`trail=False` & `trail=True`) at `target_risk_usd=85/95`
      4) Gate-0 prefix-truncation causality audit -> blind raw-tick Holdout -> `.py` export
  - Handles both sharded `<SYM>/` and root-level (`trd-10yr-fx-gbpnzd`,
    `trd-10yr-fx-nzdchf`) layouts + corrupt-parquet skip guard (`AUDNZD` week 79).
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

from ta_edge_sop.intraday_families_10yr import (  # noqa: E402
    _exit_flags_from_mode,
    _merge_composite_m15_kernel,
    _merge_composite_m15_kernel_trail,
)
from ta_edge_sop.lib import (  # noqa: E402
    DEFAULT_SPREAD_LIMITS,
    adx,
    atr,
    body_ratio,
    bollinger,
    calc_ibs,
    cartesian_grid,
    donchian_prev,
    efficiency_ratio,
    ema,
    keltner,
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
    compute_causal_week_end,
    evaluate_ta_candidate,
    grade_dual_era_viability,
    max_same_symbol_seed_overlap_pct,
    smoke_test_rendered_strategy,
)
from tick_engine.core.causal_bars import (  # noqa: E402
    align_htf_to_ltf,
    build_causal_time_bars,
    get_session_dates,
    get_session_hours,
    resample_causal_bars,
)
from tick_engine.core.config import PIP_SIZES, PIP_VALUES_USD, get_friction_pips  # noqa: E402
from tick_engine.core.dataloader import load_ticks  # noqa: E402
from tick_engine.core.engine import TICK_DTYPE, run_matching_loop  # noqa: E402

TARGET_5_NEW_FX: Tuple[str, ...] = ("EURGBP", "EURCHF", "GBPNZD", "AUDNZD", "NZDCHF")
FORBIDDEN_SYMBOLS = frozenset({"USDJPY", "USATECHIDXUSD", "NSXUSD", "AUDCAD", "EURNZD", "GBPCHF", "NZDCAD"})

FXS_FAMILIES: Tuple[str, ...] = (
    "FXS_01", "FXS_02", "FXS_03", "FXS_04",
    "FXS_05", "FXS_06", "FXS_07", "FXS_08",
)

FXS_FAMILY_NAMES: Dict[str, str] = {
    "FXS_01": "MTF_EQUILIBRIUM_SESSION_FADE",
    "FXS_02": "SQUEEZE_BREAK_RETEST_CONT",
    "FXS_03": "CAUSAL_DAY_WEEK_PIVOT_ASYM",
    "FXS_04": "ASYMMETRIC_DRIFT_PULLBACK",
    "FXS_05": "KAUFMAN_ER_REGIME_ADAPTIVE",
    "FXS_06": "LIQUIDITY_SWEEP_WICK_REJECTION",
    "FXS_07": "MTF_MOMENTUM_EXHAUSTION_SNAPBACK",
    "FXS_08": "HIGH_FREQ_VOL_CLAMPED_MICRO_TREND",
}

FXS_FAMILY_TFS: Dict[str, Tuple[int, ...]] = {
    "FXS_01": (60, 120, 180, 240),
    "FXS_02": (60, 120, 180, 240),
    "FXS_03": (30, 60, 120, 180),
    "FXS_04": (60, 120, 180, 240),
    "FXS_05": (60, 120, 180, 240),
    "FXS_06": (30, 60, 120, 180),
    "FXS_07": (60, 120, 180, 240),
    "FXS_08": (15, 30, 45, 60),
}

WARMUP_PREV_WEEKS = 4
HOLDOUT_CHUNK_WEEKS = 20
VALID_EXIT_MODES = frozenset({"tp_time", "be_ratchet", "chandelier_22", "ind_exit", "tp_stale"})


def _safe_load_ticks(pq_path: Path) -> np.ndarray:
    try:
        return load_ticks(pq_path)
    except Exception as exc:
        print(f"[WARN] Skipping corrupt tick file {pq_path}: {exc}", flush=True)
        return np.empty(0, dtype=TICK_DTYPE)


def _find_week_file(era_dir: Path, w: int) -> Optional[Path]:
    for pat in (f"week_{w:03d}.parquet", f"week_{w:04d}.parquet", f"week_{w}.parquet"):
        p = era_dir / pat
        if p.is_file():
            return p
    return None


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


def _infer_fx_symbol_from_dir(sym_dir: Path, allowed: set) -> Optional[str]:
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
    """Resolves `era_2015_2019` + `era_2021_2026` dirs for target 5 FX pairs (symlink-safe)."""
    found: Dict[str, Path] = {}
    search_roots: List[Path] = []
    env_dir = os.environ.get("TRD_10YR_VAULT_DIR", "").strip()
    if env_dir:
        search_roots.append(Path(env_dir))
    for cand_r in (Path("/tmp/ticks_10yr"), Path(input_root), Path("/kaggle/input")):
        if cand_r not in search_roots:
            search_roots.append(cand_r)

    allowed = set(TARGET_5_NEW_FX)
    for base in search_roots:
        if not base.exists():
            continue
        # 1. Direct symlinked/flat `<base>/<SYM>` lookup (follows symlinks cleanly)
        for sym in TARGET_5_NEW_FX:
            if sym in found:
                continue
            direct = base / sym
            if (direct / "era_2015_2019").exists() and (direct / "era_2021_2026").exists():
                found[sym] = direct
        # 2. Recursive walk with followlinks=True for nested/root-level dataset layouts
        for dirpath, dirnames, _filenames in os.walk(base, followlinks=True):
            if "era_2015_2019" in dirnames and "era_2021_2026" in dirnames:
                sym_dir = Path(dirpath)
                sym = _infer_fx_symbol_from_dir(sym_dir, allowed)
                if sym and sym not in found:
                    found[sym] = sym_dir
    return found


def resolve_fx_disc_m15_paths(input_root: Path = Path("/kaggle/input")) -> Dict[str, Path]:
    """Discovers `<SYM>_disc_m15.parquet` across env/temp/input roots (symlink-safe)."""
    found: Dict[str, Path] = {}
    allowed = set(TARGET_5_NEW_FX)
    roots: List[Path] = []
    for ev in ("TA_DISC_M15_DIR", "TRD_10YR_VAULT_DIR"):
        v = os.environ.get(ev, "").strip()
        if v:
            roots.append(Path(v))
    for cand_r in (Path("/tmp/disc_m15"), Path("/tmp/ticks_10yr"), Path(input_root), Path("/kaggle/input")):
        if cand_r not in roots:
            roots.append(cand_r)
    for r in roots:
        if not r.exists():
            continue
        for sym in TARGET_5_NEW_FX:
            if sym in found:
                continue
            for cand in (r / f"{sym}_disc_m15.parquet", r / sym / f"{sym}_disc_m15.parquet"):
                if cand.exists():
                    found[sym] = cand
                    break
        for dirpath, _dirnames, filenames in os.walk(r, followlinks=True):
            for fn in sorted(filenames):
                if fn.endswith("_disc_m15.parquet"):
                    sym = fn.replace("_disc_m15.parquet", "").upper()
                    if sym in allowed and sym not in found:
                        found[sym] = Path(dirpath) / fn
    return found


def load_symbol_discovery_tf_segments(
    sym: str,
    m15_pq: Path,
    timeframes: Sequence[int],
) -> Dict[int, List[Dict[str, Any]]]:
    """Loads isolated 4-segment M15 Discovery DataFrames & resamples strictly causally per TF."""
    df = pd.read_parquet(m15_pq)
    if not isinstance(df.index, pd.DatetimeIndex):
        if "close_time_ms" in df.columns:
            df.index = pd.to_datetime(df["close_time_ms"], unit="ms")
        else:
            df.index = pd.to_datetime(df.index)
    df.index = df.index.as_unit("ms")
    df = df.sort_index()
    if "week_num" not in df.columns:
        raise ValueError(f"Missing 'week_num' in {m15_pq}")

    wk = df["week_num"]
    if wk.between(81, 180).any() or wk.between(1101, 1200).any():
        raise AssertionError(f"Holdout leakage detected in {m15_pq} for {sym}!")

    if int(wk.max()) > 1000:
        seg_dfs = [
            df[wk <= 80].copy(),
            df[(wk >= 181) & (wk <= 261)].copy(),
            df[(wk >= 1001) & (wk <= 1100)].copy(),
            df[wk >= 1201].copy(),
        ]
    else:
        if wk.between(101, 200).any():
            raise AssertionError(f"Holdout leakage detected in {m15_pq} for {sym}!")
        seg_dfs = [
            df[wk <= 100].copy(),
            df[wk >= 201].copy(),
        ]

    tfs = sorted({int(tf) for tf in timeframes} | {15})
    out: Dict[int, List[Dict[str, Any]]] = {}
    for tf_min in tfs:
        out[tf_min] = [
            _build_segment_context(sdf, sym, tf_min, seg_id=si, base_tf=15)
            for si, sdf in enumerate(seg_dfs)
        ]
    return out


def _compute_causal_session_hlc(
    bars: pd.DataFrame,
    tf_min: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Strictly causal O(N) prior-completed-session H/L/C and 5-session rolling H/L.
    Only commits a day's OHLC when `session_dates[i]` strictly advances to a new day,
    guaranteeing zero future-bar or prefix-truncation leakage.
    """
    n = len(bars)
    prev_h = np.full(n, np.nan, dtype=np.float64)
    prev_l = np.full(n, np.nan, dtype=np.float64)
    prev_c = np.full(n, np.nan, dtype=np.float64)
    prev5_h = np.full(n, np.nan, dtype=np.float64)
    prev5_l = np.full(n, np.nan, dtype=np.float64)
    if n == 0:
        return prev_h, prev_l, prev_c, prev5_h, prev5_l

    dates = get_session_dates(bars, timeframe_min=tf_min)
    h = bars["high"].to_numpy(np.float64)
    l = bars["low"].to_numpy(np.float64)
    c = bars["close"].to_numpy(np.float64)

    cur_d = dates[0]
    cur_h = float(h[0])
    cur_l = float(l[0])
    cur_c = float(c[0])
    cur_cnt = 1
    history: List[Tuple[float, float, float]] = []

    for i in range(1, n):
        d = dates[i]
        if d != cur_d:
            if cur_cnt >= 2:
                history.append((cur_h, cur_l, cur_c))
                if len(history) > 5:
                    history.pop(0)
            cur_d = d
            cur_h = float(h[i])
            cur_l = float(l[i])
            cur_c = float(c[i])
            cur_cnt = 1
        else:
            if h[i] > cur_h:
                cur_h = float(h[i])
            if l[i] < cur_l:
                cur_l = float(l[i])
            cur_c = float(c[i])
            cur_cnt += 1

        if history:
            prev_h[i] = history[-1][0]
            prev_l[i] = history[-1][1]
            prev_c[i] = history[-1][2]
            prev5_h[i] = max(x[0] for x in history)
            prev5_l[i] = min(x[1] for x in history)

    return prev_h, prev_l, prev_c, prev5_h, prev5_l


def precompute_fxs_indicators(ctx: Dict[str, Any]) -> Dict[str, Any]:
    """Precomputes all strictly-causal indicator arrays needed across `FXS_01..FXS_08`."""
    o = ctx["o"]
    h = ctx["h"]
    l = ctx["l"]
    c = ctx["c"]
    ps = float(ctx["ps"])
    n = int(ctx["n"])
    tf = int(ctx["tf"])

    a14 = atr(h, l, c, 14)
    a14_p = np.maximum(a14 / ps, 1.5)
    rng = np.maximum(h - l, 1e-12)
    ibs = calc_ibs(h, l, c)
    br = body_ratio(o, h, l, c)
    up_wick = (h - np.maximum(o, c)) / rng
    dn_wick = (np.minimum(o, c) - l) / rng

    e8 = ema(c, 8)
    e20 = ema(c, 20)
    e34 = ema(c, 34)
    e60 = ema(c, 60)
    e96 = ema(c, 96)

    z20 = zscore(c, 20)
    z34 = zscore(c, 34)
    z48 = zscore(c, 48)
    r7 = rsi(c, 7)
    r14 = rsi(c, 14)
    pr7 = shift_past(r7, 1)
    pr14 = shift_past(r14, 1)

    er12 = efficiency_ratio(c, 12)
    er24 = efficiency_ratio(c, 24)

    bb_mid, bb_up, bb_dn = bollinger(c, 20, 2.0)
    _, kc_up, kc_dn = keltner(h, l, c, 20, 14, 1.5)
    sqz_on = np.isfinite(bb_up) & np.isfinite(kc_up) & (bb_up < kc_up) & (bb_dn > kc_dn)
    sqf = sqz_on.astype(np.float64)
    psqz1 = shift_past(sqf, 1) > 0.5
    psqz2 = shift_past(sqf, 2) > 0.5
    psqz3 = shift_past(sqf, 3) > 0.5

    dh8, dl8 = donchian_prev(h, l, 8)
    dh12, dl12 = donchian_prev(h, l, 12)
    dh20, dl20 = donchian_prev(h, l, 20)
    dh32, dl32 = donchian_prev(h, l, 32)

    prev_dh, prev_dl, prev_dc, prev5_dh, prev5_dl = _compute_causal_session_hlc(ctx["bars"], tf)
    prev_dmid = 0.5 * (prev_dh + prev_dl)
    prev5_dmid = 0.5 * (prev5_dh + prev5_dl)

    return {
        "symbol": str(ctx["symbol"]).upper(),
        "tf": tf,
        "ps": ps,
        "n": n,
        "o": o, "h": h, "l": l, "c": c,
        "bo": ctx["bo"], "bh": ctx["bh"], "bl": ctx["bl"], "bc": ctx["bc"],
        "ao": ctx["ao"], "ah": ctx["ah"], "al": ctx["al"], "ac": ctx["ac"],
        "sp": ctx["sp"],
        "o_hr": ctx["o_hr"],
        "c_hr": ctx["c_hr"],
        "c_dow": ctx["c_dow"],
        "fri_close": ctx["fri_close"],
        "week_end": ctx["week_end"],
        "atr_rel": ctx["atr_rel"],
        "h4_bull": ctx["h4_bull"],
        "h4_bear": ctx["h4_bear"],
        "h4_not_strong_bear": ctx["h4_not_strong_bear"],
        "h4_not_strong_bull": ctx["h4_not_strong_bull"],
        "d1_bull": ctx["d1_bull"],
        "d1_bear": ctx["d1_bear"],
        "d1_not_runaway_bear": ctx["d1_not_runaway_bear"],
        "d1_not_runaway_bull": ctx["d1_not_runaway_bull"],
        "atr14": a14,
        "atr14_pips": a14_p,
        "ibs": ibs,
        "br": br,
        "up_wick": up_wick,
        "dn_wick": dn_wick,
        "e8": e8,
        "e20": e20,
        "e34": e34,
        "e60": e60,
        "e96": e96,
        "z20": z20,
        "z34": z34,
        "z48": z48,
        "pz20": shift_past(z20, 1),
        "pz34": shift_past(z34, 1),
        "r7": r7,
        "r14": r14,
        "pr7": pr7,
        "pr14": pr14,
        "er12": er12,
        "er24": er24,
        "bb_mid": bb_mid,
        "bb_up": bb_up,
        "bb_dn": bb_dn,
        "psqz_recent": psqz1 | psqz2 | psqz3,
        "dh8": dh8, "dl8": dl8,
        "dh12": dh12, "dl12": dl12,
        "dh20": dh20, "dl20": dl20,
        "dh32": dh32, "dl32": dl32,
        "prev_dh": prev_dh,
        "prev_dl": prev_dl,
        "prev_dc": prev_dc,
        "prev_dmid": prev_dmid,
        "prev5_dh": prev5_dh,
        "prev5_dl": prev5_dl,
        "prev5_dmid": prev5_dmid,
    }


def build_fxs_family_grid(fam: str) -> List[Dict[str, Any]]:
    f = str(fam).strip().upper()
    if f == "FXS_01":
        base = cartesian_grid(
            z_w=(20, 34),
            z_th=(1.75, 2.15),
            sess=("asia_lon", "lon_ny", "all_clean"),
            dir_mode=("both", "long_only", "short_only"),
            ex=(("be_ratchet", 1.4, 3.0, 22), ("ind_exit", 1.5, 3.4, 24), ("chandelier_22", 1.5, 3.8, 28)),
        )
        vol_cap = 1.30
    elif f == "FXS_02":
        base = cartesian_grid(
            mode=("sqz_break", "sqz_retest"),
            er_min=(0.18, 0.30),
            htf_bias=(True, False),
            sess=("lon_ny", "all_clean"),
            dir_mode=("both", "long_only", "short_only"),
            ex=(("chandelier_22", 1.4, 3.8, 28), ("be_ratchet", 1.3, 3.0, 22), ("ind_exit", 1.4, 3.2, 24)),
        )
    elif f == "FXS_03":
        base = cartesian_grid(
            mode=("fade_ext", "break_accept"),
            anchor=("prev_day", "prev5_day"),
            ext_k=(0.25, 0.55),
            sess=("lon_ny", "asia_lon", "all_clean"),
            dir_mode=("both", "long_only", "short_only"),
            ex=(("ind_exit", 1.3, 2.8, 20), ("be_ratchet", 1.4, 3.2, 24)),
        )
    elif f == "FXS_04":
        base = cartesian_grid(
            pb_zone=("e20", "e8"),
            rsi_th=(34.0, 42.0),
            dir_mode=("long_only", "short_only", "both"),
            sess=("lon_ny", "asia_lon", "all_clean"),
            ex=(("be_ratchet", 1.3, 3.0, 24), ("chandelier_22", 1.5, 4.0, 30), ("tp_stale", 1.4, 3.0, 22)),
        )
    elif f == "FXS_05":
        base = cartesian_grid(
            z_w=(20, 34),
            z_th=(1.7, 2.1),
            er_mr=(0.24, 0.32),
            er_tr=(0.35, 0.44),
            sess=("lon_ny", "all_clean"),
            ex=(("be_ratchet", 1.4, 3.2, 24), ("chandelier_22", 1.5, 3.8, 28)),
        )
    elif f == "FXS_06":
        base = cartesian_grid(
            don_p=(12, 20, 32),
            wick_th=(0.35, 0.48),
            dir_mode=("both", "long_only", "short_only"),
            sess=("lon_ny", "asia_lon", "all_clean"),
            ex=(("ind_exit", 1.2, 2.6, 18), ("be_ratchet", 1.3, 3.0, 22)),
        )
    elif f == "FXS_07":
        base = cartesian_grid(
            don_p=(12, 20),
            rsi_th=(30.0, 38.0),
            vol_cap=(1.20, 1.45),
            dir_mode=("both", "long_only", "short_only"),
            sess=("lon_ny", "all_clean"),
            ex=(("ind_exit", 1.3, 2.8, 20), ("be_ratchet", 1.4, 3.2, 24)),
        )
    elif f == "FXS_08":
        base = cartesian_grid(
            mode=("ema_pb", "don_brk"),
            er_min=(0.20, 0.32),
            vol_lo=(0.72, 0.88),
            sess=("lon_ny", "all_clean"),
            dir_mode=("both", "long_only", "short_only"),
            ex=(("be_ratchet", 1.2, 2.4, 16), ("tp_time", 1.2, 2.2, 14)),
        )
    else:
        raise ValueError(f"Unknown FXS family: {f}")

    out: List[Dict[str, Any]] = []
    for raw in base:
        ex_mode, sl_m, tp_m, mh = raw.pop("ex")
        if ex_mode not in VALID_EXIT_MODES:
            raise AssertionError(f"Invalid exit_mode={ex_mode}")
        raw["exit_mode"] = ex_mode
        raw["sl_m"] = float(sl_m)
        raw["tp_m"] = float(tp_m)
        raw["max_hold"] = int(mh)
        if f == "FXS_01":
            raw["vol_cap"] = vol_cap
        out.append(raw)
    return out


def _fxs_session_ok(o_hr: np.ndarray, sess: str) -> np.ndarray:
    if sess == "lon_ny":
        return (o_hr >= 6) & (o_hr <= 16)
    if sess == "asia_lon":
        return ((o_hr >= 0) & (o_hr <= 11)) | (o_hr == 23)
    return ~np.isin(o_hr, (21, 22, 23))


def compute_fxs_raw_entries(
    family: str,
    ind: Dict[str, Any],
    params: Dict[str, Any],
    max_sp: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    fam = str(family).strip().upper()
    n = int(ind["n"])
    o, h, l, c = ind["o"], ind["h"], ind["l"], ind["c"]
    sp, o_hr = ind["sp"], ind["o_hr"]
    ibs, br = ind["ibs"], ind["br"]
    atr_rel = ind["atr_rel"]
    a14 = ind["atr14"]

    sess_ok = _fxs_session_ok(o_hr, str(params.get("sess", "all_clean")))
    base_ok = (sp <= max_sp) & sess_ok & np.isfinite(a14) & (a14 > 0.0)

    sig_l = np.zeros(n, dtype=bool)
    sig_s = np.zeros(n, dtype=bool)
    el = np.zeros(n, dtype=np.uint8)
    exs = np.zeros(n, dtype=np.uint8)

    if fam == "FXS_01":
        z_w = int(params.get("z_w", 20))
        z_th = float(params.get("z_th", 2.0))
        vc = float(params.get("vol_cap", 1.30))
        z = ind[f"z{z_w}"]
        pz = ind.get(f"pz{z_w}", shift_past(z, 1))
        ok = base_ok & (atr_rel <= vc) & np.isfinite(pz) & np.isfinite(z)
        sig_l = ok & (pz <= -z_th) & (z > pz) & (c > o) & (ibs >= 0.50) & ind["h4_not_strong_bear"]
        sig_s = ok & (pz >= z_th) & (z < pz) & (c < o) & (ibs <= 0.50) & ind["h4_not_strong_bull"]
        eq = ind["e34"]
        el = (np.isfinite(eq) & (c >= eq)).astype(np.uint8)
        exs = (np.isfinite(eq) & (c <= eq)).astype(np.uint8)

    elif fam == "FXS_02":
        mode = str(params.get("mode", "sqz_break"))
        er_min = float(params.get("er_min", 0.22))
        use_bias = bool(params.get("htf_bias", True))
        ok = base_ok & ind["psqz_recent"] & (ind["er24"] >= er_min)
        if mode == "sqz_break":
            sig_l = ok & np.isfinite(ind["bb_up"]) & (c > ind["bb_up"]) & (c > o) & (ibs >= 0.58)
            sig_s = ok & np.isfinite(ind["bb_dn"]) & (c < ind["bb_dn"]) & (c < o) & (ibs <= 0.42)
        else:
            sig_l = ok & np.isfinite(ind["e20"]) & (l <= ind["e20"] + 0.15 * a14) & (c > ind["e20"]) & (c > o)
            sig_s = ok & np.isfinite(ind["e20"]) & (h >= ind["e20"] - 0.15 * a14) & (c < ind["e20"]) & (c < o)
        if use_bias:
            sig_l &= np.isfinite(ind["e96"]) & (ind["e34"] > ind["e96"])
            sig_s &= np.isfinite(ind["e96"]) & (ind["e34"] < ind["e96"])
        el = (np.isfinite(ind["e20"]) & (c < ind["e20"])).astype(np.uint8)
        exs = (np.isfinite(ind["e20"]) & (c > ind["e20"])).astype(np.uint8)

    elif fam == "FXS_03":
        mode = str(params.get("mode", "fade_ext"))
        anc = str(params.get("anchor", "prev_day"))
        ext_k = float(params.get("ext_k", 0.35))
        if anc == "prev_day":
            lv_h, lv_l, lv_mid = ind["prev_dh"], ind["prev_dl"], ind["prev_dmid"]
        else:
            lv_h, lv_l, lv_mid = ind["prev5_dh"], ind["prev5_dl"], ind["prev5_dmid"]
        ok = base_ok & np.isfinite(lv_h) & np.isfinite(lv_l)
        if mode == "fade_ext":
            sig_l = ok & (l <= lv_l - ext_k * a14) & (c > o) & (ibs >= 0.52) & ind["h4_not_strong_bear"]
            sig_s = ok & (h >= lv_h + ext_k * a14) & (c < o) & (ibs <= 0.48) & ind["h4_not_strong_bull"]
            el = (np.isfinite(lv_mid) & (c >= lv_mid)).astype(np.uint8)
            exs = (np.isfinite(lv_mid) & (c <= lv_mid)).astype(np.uint8)
        else:
            ok_tr = ok & (ind["er12"] >= 0.25) & (atr_rel >= 0.85)
            sig_l = ok_tr & (c > lv_h + 0.10 * ext_k * a14) & (ibs >= 0.58)
            sig_s = ok_tr & (c < lv_l - 0.10 * ext_k * a14) & (ibs <= 0.42)
            el = (np.isfinite(ind["e20"]) & (c < ind["e20"])).astype(np.uint8)
            exs = (np.isfinite(ind["e20"]) & (c > ind["e20"])).astype(np.uint8)

    elif fam == "FXS_04":
        pb_line = ind["e20"] if str(params.get("pb_zone", "e20")) == "e20" else ind["e8"]
        r_th = float(params.get("rsi_th", 38.0))
        ok = base_ok & np.isfinite(ind["e96"]) & np.isfinite(pb_line) & np.isfinite(ind["pr7"])
        sig_l = (
            ok & (ind["e34"] > ind["e96"]) & (l <= pb_line + 0.20 * a14)
            & (ind["pr7"] <= r_th) & (ind["r7"] > ind["pr7"]) & (c > o)
        )
        sig_s = (
            ok & (ind["e34"] < ind["e96"]) & (h >= pb_line - 0.20 * a14)
            & (ind["pr7"] >= 100.0 - r_th) & (ind["r7"] < ind["pr7"]) & (c < o)
        )
        el = (np.isfinite(ind["e60"]) & (c < ind["e60"])).astype(np.uint8)
        exs = (np.isfinite(ind["e60"]) & (c > ind["e60"])).astype(np.uint8)

    elif fam == "FXS_05":
        z_w = int(params.get("z_w", 20))
        z_th = float(params.get("z_th", 1.8))
        er_mr = float(params.get("er_mr", 0.28))
        er_tr = float(params.get("er_tr", 0.40))
        z = ind[f"z{z_w}"]
        er24 = ind["er24"]
        mr_ok = base_ok & (er24 <= er_mr) & np.isfinite(z)
        tr_ok = base_ok & (er24 >= er_tr) & np.isfinite(ind["e60"]) & np.isfinite(ind["dl8"])
        sig_l = (
            (mr_ok & (z <= -z_th) & (c > o) & ind["h4_not_strong_bear"])
            | (tr_ok & (ind["e20"] > ind["e60"]) & (l <= ind["dl8"] + 0.30 * a14) & (c > o))
        )
        sig_s = (
            (mr_ok & (z >= z_th) & (c < o) & ind["h4_not_strong_bull"])
            | (tr_ok & (ind["e20"] < ind["e60"]) & (h >= ind["dh8"] - 0.30 * a14) & (c < o))
        )
        el = (np.isfinite(ind["e20"]) & (c < ind["e20"])).astype(np.uint8)
        exs = (np.isfinite(ind["e20"]) & (c > ind["e20"])).astype(np.uint8)

    elif fam == "FXS_06":
        don_p = int(params.get("don_p", 20))
        wk_th = float(params.get("wick_th", 0.42))
        dh_a = ind[f"dh{don_p}"]
        dl_a = ind[f"dl{don_p}"]
        mid = 0.5 * (dh_a + dl_a)
        ok = base_ok & np.isfinite(dh_a) & np.isfinite(dl_a)
        sig_l = ok & (l < dl_a) & (c > dl_a) & (ind["dn_wick"] >= wk_th) & (c >= o)
        sig_s = ok & (h > dh_a) & (c < dh_a) & (ind["up_wick"] >= wk_th) & (c <= o)
        el = (np.isfinite(mid) & (c >= mid)).astype(np.uint8)
        exs = (np.isfinite(mid) & (c <= mid)).astype(np.uint8)

    elif fam == "FXS_07":
        don_p = int(params.get("don_p", 12))
        r_th = float(params.get("rsi_th", 34.0))
        vc = float(params.get("vol_cap", 1.35))
        dh_a = ind[f"dh{don_p}"]
        dl_a = ind[f"dl{don_p}"]
        ok = base_ok & (atr_rel <= vc) & np.isfinite(dl_a) & np.isfinite(ind["r14"]) & np.isfinite(ind["pr7"])
        sig_l = ok & (l <= dl_a) & (ind["r14"] <= r_th) & (ind["r7"] > ind["pr7"]) & (c > o)
        sig_s = ok & (h >= dh_a) & (ind["r14"] >= 100.0 - r_th) & (ind["r7"] < ind["pr7"]) & (c < o)
        el = (np.isfinite(ind["e20"]) & (c >= ind["e20"])).astype(np.uint8)
        exs = (np.isfinite(ind["e20"]) & (c <= ind["e20"])).astype(np.uint8)

    elif fam == "FXS_08":
        mode = str(params.get("mode", "ema_pb"))
        er_min = float(params.get("er_min", 0.25))
        vol_lo = float(params.get("vol_lo", 0.80))
        ok = base_ok & (sp <= 0.85 * max_sp) & (atr_rel >= vol_lo) & (atr_rel <= 1.50) & (ind["er24"] >= er_min)
        if mode == "ema_pb":
            sig_l = ok & np.isfinite(ind["e34"]) & (ind["e8"] > ind["e34"]) & (l <= ind["e8"]) & (c > ind["e8"]) & (c > o)
            sig_s = ok & np.isfinite(ind["e34"]) & (ind["e8"] < ind["e34"]) & (h >= ind["e8"]) & (c < ind["e8"]) & (c < o)
        else:
            sig_l = ok & np.isfinite(ind["dh12"]) & (c > ind["dh12"]) & (ibs >= 0.55)
            sig_s = ok & np.isfinite(ind["dl12"]) & (c < ind["dl12"]) & (ibs <= 0.45)
        el = (np.isfinite(ind["e20"]) & (c < ind["e20"])).astype(np.uint8)
        exs = (np.isfinite(ind["e20"]) & (c > ind["e20"])).astype(np.uint8)

    # Optional directional asymmetry & Hope confirmation gates
    d_mode = str(params.get("dir_mode", "both"))
    if d_mode == "long_only":
        sig_s = np.zeros(n, dtype=bool)
    elif d_mode == "short_only":
        sig_l = np.zeros(n, dtype=bool)

    entry_ref = str(params.get("entry_ref", "base"))
    if entry_ref == "candle_confirm":
        sig_l &= (c > o) & (ibs >= 0.56)
        sig_s &= (c < o) & (ibs <= 0.44)
    elif entry_ref == "wick_or_body":
        sig_l &= (ind["dn_wick"] >= 0.35) | ((c > o) & (br >= 0.50))
        sig_s &= (ind["up_wick"] >= 0.35) | ((c < o) & (br >= 0.50))
    elif entry_ref == "session_tight":
        tight = (sp <= 0.80 * max_sp) & (~((ind["c_dow"] == 4) & (o_hr >= 14)))
        sig_l &= tight
        sig_s &= tight

    es = np.zeros(n, dtype=np.int8)
    es[sig_l & ~sig_s] = 1
    es[sig_s & ~sig_l] = -1
    return es, el, exs, int(np.count_nonzero(es))


def compute_fxs_signals(
    family: str,
    ind: Dict[str, Any],
    params: Dict[str, Any],
    max_sp: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    es, el, exs, cnt = compute_fxs_raw_entries(family, ind, params, max_sp)
    n = int(ind["n"])
    ex_mode = str(params.get("exit_mode", "tp_time"))
    if ex_mode not in VALID_EXIT_MODES:
        raise ValueError(f"Unsupported FXS exit_mode={ex_mode!r}")
    el_use, ex_use, stale, ratchet, trail_m, be_trig = _exit_flags_from_mode(ex_mode, el, exs, n)

    sym = str(ind.get("symbol", "")).strip().upper()
    comm_p, slip_p = get_friction_pips(sym) if sym else (0.40, 0.20)
    min_sl = 5.0 if int(ind["tf"]) <= 15 else 7.0
    atr_safe = np.nan_to_num(ind["atr14_pips"], nan=12.0)
    sl_a = np.clip(atr_safe * float(params.get("sl_m", 1.4)), min_sl, 220.0)
    tp_a = np.clip(atr_safe * float(params.get("tp_m", 3.2)), min_sl * 1.5, 640.0)
    roll_flat = int(params.get("roll_flat", 0))

    sigs = build_dynamic_exit_signals_v3(
        es, el_use, ex_use, sl_a, tp_a,
        max(5, int(params.get("max_hold", 24))),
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


def _build_fxs_tf_ctx(m15_ctx: Dict[str, Any], tf_min: int) -> Dict[str, Any]:
    ps = float(m15_ctx["ps"])
    m15_bars = m15_ctx["bars"]
    n15 = int(m15_ctx["n"])
    if tf_min == 15:
        return m15_ctx
    bars_k = resample_causal_bars(m15_bars, timeframe_min=tf_min, pip_size=ps)
    o_k = bars_k["open"].to_numpy(np.float64)
    h_k = bars_k["high"].to_numpy(np.float64)
    l_k = bars_k["low"].to_numpy(np.float64)
    c_k = bars_k["close"].to_numpy(np.float64)
    sp_k = np.maximum(bars_k["spread_pips"].to_numpy(np.float64), 0.1)
    o_hr_k = get_session_hours(bars_k, tf_min).astype(np.int8)
    c_hr_k = bars_k.index.hour.to_numpy(np.int8)
    c_dow_k = bars_k.index.dayofweek.to_numpy(np.int8)
    bms_k = bars_k["close_time_ms"].to_numpy(np.int64)
    fri_close_k, week_end_k = compute_causal_week_end(bms_k, c_dow_k, c_hr_k)

    htf_df = pd.DataFrame(
        {
            "atr_rel": m15_ctx["atr_rel"],
            "h4_bull": m15_ctx["h4_bull"].astype(np.float64),
            "h4_bear": m15_ctx["h4_bear"].astype(np.float64),
            "h4_nsb": m15_ctx["h4_not_strong_bear"].astype(np.float64),
            "h4_nsu": m15_ctx["h4_not_strong_bull"].astype(np.float64),
            "d1_bull": m15_ctx.get("d1_bull", m15_ctx["h4_bull"]).astype(np.float64),
            "d1_bear": m15_ctx.get("d1_bear", m15_ctx["h4_bear"]).astype(np.float64),
            "d1_nrb": m15_ctx.get("d1_not_runaway_bear", m15_ctx["h4_not_strong_bear"]).astype(np.float64),
            "d1_nru": m15_ctx.get("d1_not_runaway_bull", m15_ctx["h4_not_strong_bull"]).astype(np.float64),
        },
        index=m15_bars.index,
    )
    htf_al = align_htf_to_ltf(bars_k, htf_df)
    half_sp = 0.5 * sp_k * ps
    wick_pad = 0.20 * sp_k * ps
    return {
        "symbol": str(m15_ctx.get("symbol", "")),
        "n": len(bars_k), "tf": tf_min, "ps": ps, "bars": bars_k,
        "o": o_k, "h": h_k, "l": l_k, "c": c_k, "sp": sp_k,
        "bo": o_k - half_sp, "bh": h_k - half_sp, "bl": l_k - half_sp - wick_pad, "bc": c_k - half_sp,
        "ao": o_k + half_sp, "ah": h_k + half_sp + wick_pad, "al": l_k + half_sp, "ac": c_k + half_sp,
        "o_hr": o_hr_k, "c_hr": c_hr_k, "c_dow": c_dow_k, "cm": bms_k,
        "fri_close": fri_close_k, "week_end": week_end_k,
        "atr_rel": htf_al["atr_rel"].fillna(1.0).to_numpy(np.float64),
        "er20": efficiency_ratio(c_k, 20),
        "h4_bull": htf_al["h4_bull"].fillna(0.0).to_numpy(np.float64) > 0.5,
        "h4_bear": htf_al["h4_bear"].fillna(0.0).to_numpy(np.float64) > 0.5,
        "h4_not_strong_bear": htf_al["h4_nsb"].fillna(1.0).to_numpy(np.float64) > 0.5,
        "h4_not_strong_bull": htf_al["h4_nsu"].fillna(1.0).to_numpy(np.float64) > 0.5,
        "d1_bull": htf_al["d1_bull"].fillna(0.0).to_numpy(np.float64) > 0.5,
        "d1_bear": htf_al["d1_bear"].fillna(0.0).to_numpy(np.float64) > 0.5,
        "d1_not_runaway_bear": htf_al["d1_nrb"].fillna(1.0).to_numpy(np.float64) > 0.5,
        "d1_not_runaway_bull": htf_al["d1_nru"].fillna(1.0).to_numpy(np.float64) > 0.5,
    }


def build_fxs_m15_component_arrays(
    m15_ctx: Dict[str, Any],
    comp_spec: Dict[str, Any],
    max_sp: float,
    tf_map: Optional[Dict[int, Tuple[Dict[str, Any], Dict[str, Any]]]] = None,
) -> Dict[str, Any]:
    tf_min = int(comp_spec["tf"])
    fam = str(comp_spec["family"]).upper()
    params = dict(comp_spec["params"])
    ps = float(m15_ctx["ps"])
    n15 = int(m15_ctx["n"])
    bms15 = m15_ctx["cm"]

    if tf_map is not None and tf_min in tf_map:
        ctx_k, ind_k = tf_map[tf_min]
    else:
        ctx_k = _build_fxs_tf_ctx(m15_ctx, tf_min)
        ind_k = precompute_fxs_indicators(ctx_k)
        if tf_map is not None:
            tf_map[tf_min] = (ctx_k, ind_k)

    es_k, el_k, exs_k, _ = compute_fxs_raw_entries(fam, ind_k, params, max_sp)
    el_use, ex_use, stale, ratchet, trail_m, be_trig = _exit_flags_from_mode(
        str(params.get("exit_mode", "tp_time")), el_k, exs_k, int(ctx_k["n"])
    )
    atr_safe_p = np.nan_to_num(ind_k["atr14_pips"], nan=12.0)
    sl_k = np.clip(atr_safe_p * float(params.get("sl_m", 1.4)), 7.0, 220.0)
    tp_k = np.clip(atr_safe_p * float(params.get("tp_m", 3.2)), 10.5, 640.0)
    atr_px_k = np.nan_to_num(ind_k["atr14"], nan=12.0 * ps)

    if tf_min == 15:
        es15, el15, exs15, sl15, tp15, atr15 = es_k, el_use, ex_use, sl_k, tp_k, atr_px_k
    else:
        es15 = np.zeros(n15, dtype=np.int8)
        el15 = np.zeros(n15, dtype=np.uint8)
        exs15 = np.zeros(n15, dtype=np.uint8)
        sl15 = np.full(n15, 15.0, dtype=np.float64)
        tp15 = np.full(n15, 30.0, dtype=np.float64)
        atr15 = np.zeros(n15, dtype=np.float64)
        bms_k = ctx_k["cm"]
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
        "mh": int(max(5, int(params.get("max_hold", 24))) * scale),
        "stale": int(stale * scale),
        "ratchet": int(ratchet),
        "roll_flat": int(params.get("roll_flat", 0)),
        "trail_m": float(trail_m),
        "be_trig": float(be_trig),
    }


def compute_fxs_composite_signals(
    m15_ctx: Dict[str, Any],
    comp_specs: List[Dict[str, Any]],
    max_sp: float,
    precomp_list: Optional[List[Dict[str, Any]]] = None,
    enable_trail: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if precomp_list is None:
        tf_map: Dict[int, Tuple[Dict[str, Any], Dict[str, Any]]] = {}
        precomp_list = [build_fxs_m15_component_arrays(m15_ctx, sp, max_sp, tf_map) for sp in comp_specs]

    es_mat = np.vstack([p["es"] for p in precomp_list]).astype(np.int8)
    el_mat = np.vstack([p["el"] for p in precomp_list]).astype(np.uint8)
    exs_mat = np.vstack([p["exs"] for p in precomp_list]).astype(np.uint8)
    sl_mat = np.vstack([p["sl"] for p in precomp_list]).astype(np.float64)
    tp_mat = np.vstack([p["tp"] for p in precomp_list]).astype(np.float64)
    atr_mat = np.vstack([p["atr"] for p in precomp_list]).astype(np.float64)
    mh_arr = np.asarray([p["mh"] for p in precomp_list], dtype=np.int32)
    stale_arr = np.asarray([p["stale"] for p in precomp_list], dtype=np.int32)
    ratch_arr = np.asarray([p["ratchet"] for p in precomp_list], dtype=np.int8)
    roll_arr = np.asarray([p["roll_flat"] for p in precomp_list], dtype=np.int8)

    ps = float(m15_ctx["ps"])
    sym = str(m15_ctx.get("symbol", "")).strip().upper()
    comm_p, slip_p = get_friction_pips(sym) if sym else (0.40, 0.20)
    if enable_trail:
        trail_arr = np.asarray([p["trail_m"] for p in precomp_list], dtype=np.float64)
        be_arr = np.asarray([p["be_trig"] for p in precomp_list], dtype=np.float64)
        return _merge_composite_m15_kernel_trail(
            es_mat, el_mat, exs_mat, sl_mat, tp_mat, atr_mat,
            mh_arr, stale_arr, ratch_arr, roll_arr,
            m15_ctx["fri_close"], m15_ctx["week_end"], m15_ctx["c_hr"],
            m15_ctx["bo"], m15_ctx["bh"], m15_ctx["bl"], m15_ctx["bc"],
            m15_ctx["ao"], m15_ctx["ah"], m15_ctx["al"], m15_ctx["ac"],
            ps, float(comm_p), float(slip_p), trail_arr, be_arr,
        )
    return _merge_composite_m15_kernel(
        es_mat, el_mat, exs_mat, sl_mat, tp_mat, atr_mat,
        mh_arr, stale_arr, ratch_arr, roll_arr,
        m15_ctx["fri_close"], m15_ctx["week_end"], m15_ctx["c_hr"],
        m15_ctx["bo"], m15_ctx["bh"], m15_ctx["bl"], m15_ctx["bc"],
        m15_ctx["ao"], m15_ctx["ah"], m15_ctx["al"], m15_ctx["ac"],
        ps, float(comm_p), float(slip_p),
    )


def build_fxs_ctx_from_ticks(ticks: np.ndarray, symbol: str, tf_min: int, ps: float) -> Optional[Dict[str, Any]]:
    """Builds strictly causal segment-compatible `ctx` from raw `TICK_DTYPE` array."""
    base_bars = build_causal_time_bars(ticks, timeframe_min=15, pip_size=ps)
    if base_bars.empty:
        return None
    bars = base_bars if tf_min == 15 else resample_causal_bars(base_bars, timeframe_min=tf_min, pip_size=ps)
    if bars.empty or len(bars) < 25:
        return None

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

    h1 = bars if tf_min == 60 else resample_causal_bars(base_bars, timeframe_min=60, pip_size=ps)
    if h1.empty:
        return None
    h1_h, h1_l, h1_c = h1["high"].to_numpy(np.float64), h1["low"].to_numpy(np.float64), h1["close"].to_numpy(np.float64)
    h1_df = pd.DataFrame({"atr_rel": atr(h1_h, h1_l, h1_c, 14) / np.maximum(atr(h1_h, h1_l, h1_c, 50), 1e-9)}, index=h1.index)
    atr_rel = (h1_df if tf_min == 60 else align_htf_to_ltf(bars, h1_df))["atr_rel"].fillna(1.0).to_numpy(np.float64)

    h4 = bars if tf_min == 240 else resample_causal_bars(base_bars, timeframe_min=240, pip_size=ps)
    if h4.empty:
        return None
    h4_h, h4_l, h4_c = h4["high"].to_numpy(np.float64), h4["low"].to_numpy(np.float64), h4["close"].to_numpy(np.float64)
    h4_df = pd.DataFrame(
        {
            "h4_e20": ema(h4_c, 20),
            "h4_e50": ema(h4_c, 50),
            "h4_e90": ema(h4_c, 90),
            "h4_atr": np.maximum(atr(h4_h, h4_l, h4_c, 14) / ps, 3.0),
        },
        index=h4.index,
    )
    h4_al = h4_df if tf_min == 240 else align_htf_to_ltf(bars, h4_df)
    h4_e20 = h4_al["h4_e20"].to_numpy(np.float64)
    h4_e50 = h4_al["h4_e50"].to_numpy(np.float64)
    h4_e90 = h4_al["h4_e90"].to_numpy(np.float64)
    h4_atr = h4_al["h4_atr"].to_numpy(np.float64)
    h4_slope = (h4_e20 - h4_e50) / np.maximum(h4_atr * ps, 1e-9)
    d1_slope = (h4_e20 - h4_e90) / np.maximum(h4_atr * ps, 1e-9)

    half_sp = 0.5 * sp * ps
    wick_pad = 0.20 * sp * ps
    return {
        "symbol": symbol.upper(), "n": len(bars), "tf": tf_min, "ps": ps, "bars": bars,
        "o": o, "h": h, "l": l, "c": c, "sp": sp, "cm": bms,
        "bo": o - half_sp, "bh": h - half_sp, "bl": l - half_sp - wick_pad, "bc": c - half_sp,
        "ao": o + half_sp, "ah": h + half_sp + wick_pad, "al": l + half_sp, "ac": c + half_sp,
        "o_hr": o_hr, "c_hr": c_hr, "c_dow": c_dow, "fri_close": fri_close, "week_end": week_end,
        "atr_rel": atr_rel,
        "h4_bull": np.isfinite(h4_e50) & (h4_e20 > h4_e50),
        "h4_bear": np.isfinite(h4_e50) & (h4_e20 < h4_e50),
        "h4_not_strong_bear": np.isfinite(h4_slope) & (h4_slope >= -0.7),
        "h4_not_strong_bull": np.isfinite(h4_slope) & (h4_slope <= 0.7),
        "d1_bull": np.isfinite(h4_e90) & (h4_e20 > h4_e90),
        "d1_bear": np.isfinite(h4_e90) & (h4_e20 < h4_e90),
        "d1_not_runaway_bear": np.isfinite(d1_slope) & (d1_slope >= -1.1),
        "d1_not_runaway_bull": np.isfinite(d1_slope) & (d1_slope <= 1.1),
    }


def render_fxs_strategy(cand: Dict[str, Any]) -> str:
    symbol = str(cand["symbol"]).upper()
    cid = str(cand["candidate_id"])
    max_sp = float(cand.get("max_spread", DEFAULT_SPREAD_LIMITS.get(symbol, 3.5)))
    t_risk = float(cand.get("target_risk_usd", 85.0))
    min_lot = float(cand.get("min_lot", 0.04))
    max_lot = float(cand.get("max_lot", 0.50))
    is_comp = str(cand.get("family", "")).upper() == "FXS_COMP"

    if is_comp:
        specs = [{"family": str(c["family"]).upper(), "tf": int(c["tf"]), "params": dict(c["params"])} for c in cand["components"]]
        enable_trail = bool(cand.get("enable_trail", False))
        payload_def = f"COMPONENTS: List[Dict[str, Any]] = {specs!r}\nENABLE_TRAIL = {enable_trail!r}"
        sig_call = (
            "bar_sigs, bar_sl, bar_tp = compute_fxs_composite_signals("
            "ctx, COMPONENTS, self.max_spread, enable_trail=ENABLE_TRAIL)"
        )
        tf_val = 15
    else:
        fam = str(cand["family"]).upper()
        tf_val = int(cand["tf"])
        params = dict(cand["params"])
        payload_def = f"FAMILY = {fam!r}\nPARAMS: Dict[str, Any] = {params!r}"
        sig_call = (
            "ind = precompute_fxs_indicators(ctx)\n"
            "        bar_sigs, bar_sl, bar_tp, _ = compute_fxs_signals(FAMILY, ind, PARAMS, self.max_spread)"
        )

    return f'''#!/usr/bin/env python3
"""Standalone Causal FX Specialist Strategy: {cid} ({symbol})"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from tick_engine.core.config import PIP_SIZES, PIP_VALUES_USD
from ta_edge_sop.four_frontiers.new5_fx_specialist_miner import (
    build_fxs_ctx_from_ticks,
    compute_fxs_composite_signals,
    compute_fxs_signals,
    precompute_fxs_indicators,
)

{payload_def}


class FxsSpecialistStrategy:
    name = {cid!r}
    tf_min = {tf_val}
    max_spread = {max_sp}
    sizing_mode = "atr_norm"
    target_risk_usd = {t_risk}
    min_lot = {min_lot}
    max_lot = {max_lot}

    def __init__(self, symbol: str = "{symbol}", asset: Optional[str] = None, pip_size: Optional[float] = None, **kwargs):
        self.symbol = (asset or symbol or "{symbol}").upper()
        self.pip_size = float(pip_size if pip_size is not None else PIP_SIZES.get(self.symbol, 0.0001))

    def compute_lots(self, sl_pips: float) -> float:
        pv = float(PIP_VALUES_USD.get(self.symbol, 10.0))
        return float(np.round(np.clip(self.target_risk_usd / (max(float(sl_pips), 5.0) * pv), self.min_lot, self.max_lot), 2))

    def generate_signals(self, ticks: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        n_ticks = len(ticks)
        sigs = np.zeros(n_ticks, dtype=np.int8)
        sl_arr = np.zeros(n_ticks, dtype=np.float64)
        tp_arr = np.zeros(n_ticks, dtype=np.float64)
        if n_ticks == 0:
            return sigs, sl_arr, tp_arr
        ps = self.pip_size
        ctx = build_fxs_ctx_from_ticks(ticks, self.symbol, self.tf_min, ps)
        if ctx is None:
            return sigs, sl_arr, tp_arr
        bms = ctx["cm"]
        {sig_call}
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


Strategy = FxsSpecialistStrategy
'''


def _load_existing_seeds_safe(
    sym: str,
    strat_dir: Optional[Path],
    input_root: Path,
    m15_segs: List[Dict[str, Any]],
) -> Dict[str, List[Dict[str, Any]]]:
    """Safely collects same-symbol discovery seed timestamps from file cache + live strategy files."""
    seeds_map: Dict[str, List[Dict[str, Any]]] = {}
    candidates: List[Path] = [ROOT_DIR / "results" / "ta_edge_sop" / "existing_verified_discovery_ts.json"]
    env_p = os.environ.get("TA_FLEET_SEEDS_JSON", "").strip()
    if env_p:
        candidates.insert(0, Path(env_p))
    if input_root.exists():
        try:
            candidates.extend(sorted(input_root.rglob("existing_verified_discovery_ts.json")))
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

    if strat_dir is not None:
        sym_dir = strat_dir / sym.upper()
        if sym_dir.is_dir():
            ps = float(PIP_SIZES.get(sym.upper(), 0.0001))
            max_sp = float(DEFAULT_SPREAD_LIMITS.get(sym.upper(), 3.5))
            for sp_file in sorted(sym_dir.glob("*.py")):
                try:
                    code_str = sp_file.read_text(encoding="utf-8")
                    ns: Dict[str, Any] = {"__name__": f"ex_{sp_file.stem}", "__file__": str(sp_file)}
                    exec(compile(code_str, str(sp_file), "exec"), ns)
                    scls = ns.get("Strategy")
                    if scls is None or not m15_segs:
                        continue
                    inst = scls(symbol=sym.upper(), asset=sym.upper(), pip_size=ps)
                    ts_list: List[int] = []
                    for ctx in m15_segs:
                        bars = ctx["bars"]
                        t_arr = np.zeros(len(bars), dtype=TICK_DTYPE)
                        t_arr["timestamp"] = ctx["cm"]
                        half_s = 0.5 * ctx["sp"] * ps
                        t_arr["bid"] = ctx["c"] - half_s
                        t_arr["ask"] = ctx["c"] + half_s
                        sigs, _, _ = inst.generate_signals(t_arr)
                        en_m = (sigs == 1) | (sigs == -1)
                        ts_list.extend(t_arr["timestamp"][en_m].astype(np.int64).tolist())
                    if ts_list:
                        seeds_map.setdefault(sym.upper(), []).append(
                            {"candidate_id": sp_file.stem, "disc_ts": ts_list[:400]}
                        )
                except Exception:
                    continue
    return seeds_map


def _widen_spread(ticks: np.ndarray, mult: float) -> np.ndarray:
    out = ticks.copy()
    mid = 0.5 * (ticks["bid"] + ticks["ask"])
    half_sp = 0.5 * (ticks["ask"] - ticks["bid"]) * float(mult)
    out["bid"] = mid - half_sp
    out["ask"] = mid + half_sp
    return out


def _load_chunk_ticks(era_dir: Path, chunk_weeks: List[int], warmup_weeks: int = WARMUP_PREV_WEEKS) -> Tuple[np.ndarray, int]:
    if not chunk_weeks:
        return np.empty(0, dtype=TICK_DTYPE), 0
    first_w = int(chunk_weeks[0])
    parts: List[np.ndarray] = []
    warmup_cnt = 0
    for w in range(max(1, first_w - warmup_weeks), first_w):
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


def _eval_fxs_holdout_chunk_task(
    args: Tuple[str, List[int], str, float, float, float, List[Tuple[str, str, float, float, float]]]
) -> Dict[str, Any]:
    era_dir_str, chunk_weeks, sym, ps, comm_p, slip_p, code_specs = args
    era_dir = Path(era_dir_str)
    ticks, w_cnt = _load_chunk_ticks(era_dir, chunk_weeks, warmup_weeks=WARMUP_PREV_WEEKS)
    if len(ticks) <= 500 or len(ticks) <= w_cnt:
        return {"chunk": chunk_weeks[0], "results": {}}
    min_entry_ts = int(ticks["timestamp"][w_cnt]) if 0 < w_cnt < len(ticks) else 0
    ticks_st = _widen_spread(ticks, 1.30)

    out_res: Dict[str, Any] = {}
    for cid, code_str, t_risk, min_l, max_l in code_specs:
        ns: Dict[str, Any] = {"__name__": f"fxs_ho_{cid}", "__file__": str(ROOT_DIR / "v5.2" / f"{cid}.py")}
        exec(compile(code_str, f"<{cid}>", "exec"), ns)
        inst = ns["Strategy"](symbol=sym, asset=sym, pip_size=ps)
        rec = {"p_base": [], "ts_base": [], "ex_base": [], "sl_base": [], "p_st": [], "ex_st": [], "sl_st": [], "t_risk": t_risk, "min_lot": min_l, "max_lot": max_l}

        sigs, sl_a, tp_a = inst.generate_signals(ticks)
        if np.any(sigs != 0):
            tr = run_matching_loop(
                ticks=ticks, signals=sigs, pip_size=ps, sl_pips=sl_a, tp_pips=tp_a,
                use_slippage=True, close_at_end=True, commission_pips=comm_p,
                entry_slippage_pips=slip_p, min_entry_timestamp=min_entry_ts,
                enforce_subsequent_tick=True,
            )
            if len(tr) > 0:
                rec["p_base"] = tr["pips"].astype(np.float64).tolist()
                rec["ts_base"] = tr["signal_time"].astype(np.int64).tolist()
                rec["ex_base"] = tr["exit_time"].astype(np.int64).tolist()
                sig_m = (sigs == 1) | (sigs == -1)
                sl_map = dict(zip(ticks["timestamp"][sig_m].tolist(), sl_a[sig_m].tolist()))
                rec["sl_base"] = [float(sl_map.get(int(st), 30.0)) for st in tr["signal_time"]]

        orig_ms = float(getattr(inst, "max_spread", DEFAULT_SPREAD_LIMITS.get(sym, 3.5)))
        inst.max_spread = orig_ms * 1.35
        try:
            sigs_st, sl_st, tp_st = inst.generate_signals(ticks_st)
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
                rec["p_st"] = tr_st["pips"].astype(np.float64).tolist()
                rec["ex_st"] = tr_st["exit_time"].astype(np.int64).tolist()
                sig_ms = (sigs_st == 1) | (sigs_st == -1)
                sl_maps = dict(zip(ticks_st["timestamp"][sig_ms].tolist(), sl_st[sig_ms].tolist()))
                rec["sl_st"] = [float(sl_maps.get(int(st), 30.0)) for st in tr_st["signal_time"]]

        out_res[cid] = rec
    return {"chunk": chunk_weeks[0], "results": out_res}


def _evaluate_fxs_holdout(
    sym: str,
    sym_dir: Path,
    finalists: List[Dict[str, Any]],
    workers: int,
) -> None:
    if not finalists:
        return
    ps = float(PIP_SIZES[sym])
    pip_val = float(PIP_VALUES_USD[sym])
    comm_p, slip_p = get_friction_pips(sym)

    sp_file = sym_dir / "split_10yr_100_100.json"
    if sp_file.is_file():
        raw_sp = json.loads(sp_file.read_text(encoding="utf-8"))
        era_items = [(k, v) for k, v in raw_sp.items() if str(k).startswith("era_") and isinstance(v, dict)]
        if not era_items and isinstance(raw_sp.get("eras"), dict):
            era_items = [(k, v) for k, v in raw_sp["eras"].items() if isinstance(v, dict)]
        era_items.sort(key=lambda kv: (str((kv[1].get("date_range") or [""])[0]), kv[0]))
        era_tuples = (
            ("holdout_15_19", era_items[0][0], sorted(int(w) for w in era_items[0][1]["holdout_weeks"])),
            ("holdout_21_26", era_items[1][0], sorted(int(w) for w in era_items[1][1]["holdout_weeks"])),
        )
    else:
        era_tuples = (
            ("holdout_15_19", "era_2015_2019", list(range(81, 181))),
            ("holdout_21_26", "era_2021_2026", list(range(101, 201))),
        )

    code_specs = [
        (str(f["candidate_id"]), str(f["code_str"]), float(f.get("target_risk_usd", 85.0)), float(f.get("min_lot", 0.04)), float(f.get("max_lot", 0.50)))
        for f in finalists
    ]

    for era_key, era_sub, weeks in era_tuples:
        era_dir = sym_dir / era_sub
        chunks = [weeks[i : i + HOLDOUT_CHUNK_WEEKS] for i in range(0, len(weeks), HOLDOUT_CHUNK_WEEKS)]
        tasks = [(str(era_dir), ch, sym, ps, comm_p, slip_p, code_specs) for ch in chunks]
        agg: Dict[str, Dict[str, Any]] = {
            cid: {"p_base": [], "ts_base": [], "ex_base": [], "sl_base": [], "p_st": [], "ex_st": [], "sl_st": [], "t_risk": tr, "min_lot": ml, "max_lot": xl}
            for cid, _, tr, ml, xl in code_specs
        }
        if workers <= 1:
            outs = [_eval_fxs_holdout_chunk_task(t) for t in tasks]
        else:
            with ProcessPoolExecutor(max_workers=min(max(1, int(workers)), 6), mp_context=mp.get_context("spawn")) as pool:
                outs = list(pool.map(_eval_fxs_holdout_chunk_task, tasks, chunksize=1))
        for out in outs:
            for cid, rec in out["results"].items():
                for k in ("p_base", "ts_base", "ex_base", "sl_base", "p_st", "ex_st", "sl_st"):
                    agg[cid][k].extend(rec[k])

        yrs = len(weeks) / 52.0
        for f in finalists:
            cid = str(f["candidate_id"])
            rec = agg[cid]
            p_arr = np.asarray(rec["p_base"], dtype=np.float64)
            st_arr = np.asarray(rec["p_st"], dtype=np.float64)
            sl_arr = np.asarray(rec["sl_base"], dtype=np.float64)
            sl_st_arr = np.asarray(rec["sl_st"], dtype=np.float64)
            f[era_key] = compute_account_metrics(
                p_arr, sym, years=yrs, entry_sl_pips=sl_arr,
                target_risk_usd=rec["t_risk"], min_lot=rec["min_lot"], max_lot=rec["max_lot"],
            )
            f[f"{era_key}_stress"] = compute_account_metrics(
                st_arr, sym, years=yrs, entry_sl_pips=sl_st_arr,
                target_risk_usd=rec["t_risk"], min_lot=rec["min_lot"], max_lot=rec["max_lot"],
            )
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


def run_fxs_symbol(
    sym: str,
    sym_dir: Path,
    m15_pq: Path,
    families: Sequence[str],
    input_root: Path,
    out_dir: Path,
    strat_dir: Optional[Path],
    workers: int = 4,
    max_holdout_finalists: int = 18,
    skip_holdout: bool = False,
) -> Dict[str, Any]:
    t0 = time.time()
    sym_u = sym.upper()
    if sym_u in FORBIDDEN_SYMBOLS:
        raise ValueError(f"Forbidden symbol: {sym_u}")
    accel_type, accel_name = _detect_accelerator()
    max_sp = float(DEFAULT_SPREAD_LIMITS.get(sym_u, 3.5))

    fam_list = [str(f).strip().upper() for f in families if str(f).strip().upper() in FXS_FAMILY_NAMES]
    needed_tfs = sorted({tf for f in fam_list for tf in FXS_FAMILY_TFS[f]} | {15})
    print(f"\n[FXS START {sym_u}] accel={accel_type} ({accel_name}) | fams={fam_list} | tfs={needed_tfs}", flush=True)

    tf_segments = load_symbol_discovery_tf_segments(sym_u, m15_pq, needed_tfs)
    tf_inds = {tf: [precompute_fxs_indicators(ctx) for ctx in segs] for tf, segs in tf_segments.items()}

    tested_configs = 0
    disc_survivors: List[Dict[str, Any]] = []
    near_misses: List[Dict[str, Any]] = []
    diag_pool: List[Dict[str, Any]] = []

    hope_profiles: Tuple[Tuple[str, float, float, int, float, str], ...] = (
        ("be_ratchet", 1.3, 3.0, 22, 85.0, "base"),
        ("be_ratchet", 1.5, 3.6, 28, 95.0, "candle_confirm"),
        ("chandelier_22", 1.5, 4.2, 32, 85.0, "base"),
        ("chandelier_22", 1.6, 4.6, 36, 95.0, "wick_or_body"),
        ("ind_exit", 1.4, 3.2, 24, 85.0, "candle_confirm"),
        ("ind_exit", 1.5, 3.6, 28, 95.0, "session_tight"),
        ("tp_stale", 1.4, 3.0, 22, 85.0, "wick_or_body"),
        ("tp_time", 1.5, 3.4, 24, 95.0, "session_tight"),
    )

    for fam in fam_list:
        grid = build_fxs_family_grid(fam)
        search_tfs = FXS_FAMILY_TFS[fam]
        fam_hope_seeds: List[Dict[str, Any]] = []
        for tf_min in search_tfs:
            segs = tf_segments[tf_min]
            inds = tf_inds[tf_min]
            for gi, base_p in enumerate(grid):
                tested_configs += 1
                params = {**base_p, "sizing_mode": "atr_norm", "target_risk_usd": 85.0}
                seg_sigs = []
                tot_cnt = 0
                for ind in inds:
                    s, sl_a, tp_a, cnt = compute_fxs_signals(fam, ind, params, max_sp)
                    seg_sigs.append((s, sl_a, tp_a))
                    tot_cnt += cnt
                if tot_cnt < 40:
                    continue
                ev = evaluate_ta_candidate(
                    segs, seg_sigs, max_spread=max_sp, rollover_flat=0,
                    target_risk_usd=85.0, min_lot=0.04, max_lot=0.50,
                )
                rec = {
                    "candidate_id": f"{sym_u}_{fam}_M{tf_min}_{gi:04d}",
                    "symbol": sym_u,
                    "family": fam,
                    "family_name": FXS_FAMILY_NAMES[fam],
                    "tf": int(tf_min),
                    "params": params,
                    "max_spread": max_sp,
                    "sizing_mode": "atr_norm",
                    "target_risk_usd": 85.0,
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
                    disc_survivors.append({**rec, "disc_ts": ev["trade_ts"]})
                elif ev["seg_a"]["net"] > 0.0 and ev["seg_b"]["net"] > 0.0:
                    near_misses.append({**rec, "disc_ts": ev["trade_ts"]})
                if ev["combined"]["trades"] >= 40 and min(float(ev["seg_a"]["pf"]), float(ev["seg_b"]["pf"])) >= 1.02:
                    fam_hope_seeds.append(rec)

        fam_hope_seeds.sort(
            key=lambda x: (1 if x["disc_tier"] != "REJECTED" else 0, float(x["diag_score"])),
            reverse=True,
        )
        ri = 0
        for seed in fam_hope_seeds[:3]:
            tf_i = int(seed["tf"])
            segs_h = tf_segments[tf_i]
            inds_h = tf_inds[tf_i]
            for ex_m, sl_m, tp_m, mh, r_usd, eref in hope_profiles:
                ri += 1
                tested_configs += 1
                rp = {
                    **seed["params"],
                    "exit_mode": ex_m,
                    "sl_m": float(sl_m),
                    "tp_m": float(tp_m),
                    "max_hold": int(mh),
                    "entry_ref": eref,
                    "sizing_mode": "atr_norm",
                    "target_risk_usd": float(r_usd),
                }
                seg_sigs_h = []
                tot_h = 0
                for ind_h in inds_h:
                    sh, sl_h, tp_h, cnth = compute_fxs_signals(fam, ind_h, rp, max_sp)
                    seg_sigs_h.append((sh, sl_h, tp_h))
                    tot_h += cnth
                if tot_h < 38:
                    continue
                ev_h = evaluate_ta_candidate(
                    segs_h, seg_sigs_h, max_spread=max_sp, rollover_flat=0,
                    target_risk_usd=float(r_usd), min_lot=0.04, max_lot=0.50,
                )
                rec_h = {
                    "candidate_id": f"{sym_u}_{fam}_M{tf_i}_REF{ri:02d}",
                    "symbol": sym_u,
                    "family": fam,
                    "family_name": FXS_FAMILY_NAMES[fam],
                    "tf": tf_i,
                    "params": rp,
                    "max_spread": max_sp,
                    "sizing_mode": "atr_norm",
                    "target_risk_usd": float(r_usd),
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
                    disc_survivors.append({**rec_h, "disc_ts": ev_h["trade_ts"]})
                elif ev_h["seg_a"]["net"] > 0.0 and ev_h["seg_b"]["net"] > 0.0:
                    near_misses.append({**rec_h, "disc_ts": ev_h["trade_ts"]})

    # Phase 3: 2X & 3X M15 Composites (trail=False and trail=True)
    pool_raw = sorted(
        disc_survivors + near_misses,
        key=lambda x: (1 if x["disc_tier"] != "REJECTED" else 0, float(x["disc_score"]), float(x["diag_score"])),
        reverse=True,
    )
    ortho: List[Dict[str, Any]] = []
    for c in pool_raw:
        if any(_sym_overlap_pct(c.get("disc_ts", []), s.get("disc_ts", [])) >= 25.0 for s in ortho):
            continue
        ortho.append(c)
        if len(ortho) >= 24:
            break

    m15_segs = tf_segments[15]
    pre_by_seg: List[List[Dict[str, Any]]] = [[] for _ in range(len(m15_segs))]
    for si in range(len(m15_segs)):
        tf_map = {tf_k: (tf_segments[tf_k][si], tf_inds[tf_k][si]) for tf_k in needed_tfs}
        for sp_c in ortho:
            pre_by_seg[si].append(build_fxs_m15_component_arrays(m15_segs[si], sp_c, max_sp, tf_map))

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
                for k in range(j + 1, min(n_o, 14)):
                    combos.append((i, j, k))

        for trail_flag in (False, True):
            tag = "TR" if trail_flag else "NT"
            for idxs in combos:
                specs = [ortho[x] for x in idxs]
                seg_sigs_c = [
                    compute_fxs_composite_signals(
                        m15_segs[si], specs, max_sp,
                        precomp_list=[pre_by_seg[si][x] for x in idxs],
                        enable_trail=trail_flag,
                    )
                    for si in range(len(m15_segs))
                ]
                for r_usd in (85.0, 95.0):
                    ev_c = evaluate_ta_candidate(
                        m15_segs, seg_sigs_c, max_spread=max_sp, rollover_flat=-1,
                        target_risk_usd=r_usd, min_lot=0.04, max_lot=0.50,
                    )
                    tested_configs += 1
                    if int(ev_c["combined"]["trades"]) < 40:
                        continue
                    pos_halves = sum(
                        1 for sk in ("sub1", "sub2", "sub3", "sub4")
                        if float(ev_c.get(sk, {}).get("pf", 0.0)) >= 1.0
                    )
                    cid_c = f"{sym_u}_FXSC_{tag}_{len(idxs)}X_" + "_".join(f"{ortho[x]['family']}M{ortho[x]['tf']}" for x in idxs) + f"_R{int(r_usd)}_" + "".join(f"{x:02d}" for x in idxs)
                    c_rec = {
                        "candidate_id": cid_c[:64],
                        "symbol": sym_u,
                        "family": "FXS_COMP",
                        "family_name": f"FXS_COMPOSITE_{len(idxs)}X_{tag}",
                        "tf": 15,
                        "enable_trail": trail_flag,
                        "components": [{"family": ortho[x]["family"], "tf": ortho[x]["tf"], "params": ortho[x]["params"]} for x in idxs],
                        "max_spread": max_sp,
                        "target_risk_usd": r_usd,
                        "min_lot": 0.04,
                        "max_lot": 0.50,
                        "pos_halves": pos_halves,
                        "disc_tier": ev_c["tier"],
                        "disc_score": ev_c["score"],
                        "diag_score": ev_c["diag_score"],
                        "disc_viability": ev_c["viability"],
                        "disc_15_19": ev_c["seg_a"],
                        "disc_21_26": ev_c["seg_b"],
                        "disc_combined": ev_c["combined"],
                    }
                    comp_diag.append(c_rec)
                    if ev_c["tier"] != "REJECTED" and pos_halves >= 3:
                        comp_survivors.append({**c_rec, "disc_ts": ev_c["trade_ts"]})
                    elif ev_c["seg_a"]["net"] > 0.0 and ev_c["seg_b"]["net"] > 0.0 and pos_halves >= 3:
                        near_misses.append({**c_rec, "disc_ts": ev_c["trade_ts"]})

    # Phase 4: Gate-0 Audit & Orthogonal Selection -> Holdout -> .py export
    existing_seeds = _load_existing_seeds_safe(sym_u, strat_dir, input_root, m15_segs)
    finalists: List[Dict[str, Any]] = []
    selected_ts: List[List[int]] = []
    per_fam: Dict[str, int] = defaultdict(int)

    all_cands = sorted(
        comp_survivors + disc_survivors,
        key=lambda x: (1 if x["disc_tier"] != "REJECTED" else 0, float(x["disc_score"]), float(x["diag_score"])),
        reverse=True,
    )
    if len(all_cands) < 6:
        seen_cids = {c["candidate_id"] for c in all_cands}
        for c in sorted(near_misses, key=lambda x: float(x["diag_score"]), reverse=True):
            if c["candidate_id"] not in seen_cids:
                all_cands.append(c)
                seen_cids.add(c["candidate_id"])
                if len(all_cands) >= 12:
                    break

    for cand in all_cands:
        if len(finalists) >= max_holdout_finalists:
            break
        fk = str(cand["family"])
        cap = 6 if fk == "FXS_COMP" else 3
        if per_fam[fk] >= cap:
            continue
        ts_c = cand.get("disc_ts", [])
        if any(_sym_overlap_pct(ts_c, pts) >= 25.0 for pts in selected_ts):
            continue
        ov_ex, _ = max_same_symbol_seed_overlap_pct(sym_u, ts_c, existing_seeds, tol_ms=15 * 60_000)
        if ov_ex >= 25.0:
            continue
        code_str = render_fxs_strategy(cand)
        ast.parse(code_str)
        smoke = smoke_test_rendered_strategy(code_str, symbol=sym_u)
        if not smoke["ok"] or smoke["violations"] != 0:
            print(f"  [GATE-0 FAIL] {cand['candidate_id']} smoke={smoke}", flush=True)
            continue
        cand["code_str"] = code_str
        cand["smoke"] = smoke
        finalists.append(cand)
        selected_ts.append(ts_c)
        per_fam[fk] += 1

    print(
        f"[FXS {sym_u} DISC] tested={tested_configs} disc={len(disc_survivors)} "
        f"comp={len(comp_survivors)} gate0_finalists={len(finalists)}",
        flush=True,
    )
    tf_segments.clear()
    tf_inds.clear()
    gc.collect()

    if not skip_holdout and finalists:
        _evaluate_fxs_holdout(sym_u, sym_dir, finalists, workers=workers)

    certified = [f for f in finalists if f.get("holdout_tier") in CERTIFIED_TIERS]
    out_dir.mkdir(parents=True, exist_ok=True)
    for f in finalists:
        f.pop("disc_ts", None)
        if f.get("holdout_tier") in CERTIFIED_TIERS and "code_str" in f:
            s_sub = out_dir / sym_u
            s_sub.mkdir(parents=True, exist_ok=True)
            (s_sub / f"{f['candidate_id']}.py").write_text(f["code_str"], encoding="utf-8")
        elif not skip_holdout:
            f.pop("code_str", None)
            for tk in ("holdout_15_19_tr", "holdout_21_26_tr", "holdout_15_19_stress_tr", "holdout_21_26_stress_tr"):
                f.pop(tk, None)

    diag_pool.sort(key=lambda x: (1 if x["disc_tier"] != "REJECTED" else 0, float(x["diag_score"])), reverse=True)
    comp_diag.sort(key=lambda x: (1 if x["disc_tier"] != "REJECTED" else 0, float(x["diag_score"])), reverse=True)
    top_pos_comps = [{k: v for k, v in o.items() if k != "code_str"} for o in ortho[:18]]

    report = {
        "symbol": sym_u,
        "mode": "fxs_specialist",
        "accelerator": f"{accel_type}:{accel_name}",
        "families": fam_list,
        "timeframes": needed_tfs,
        "tested_configs": int(tested_configs),
        "disc_survivors_count": len(disc_survivors),
        "comp_survivors_count": len(comp_survivors),
        "holdout_finalists_count": len(finalists),
        "certified_count": len(certified),
        "elapsed_s": round(time.time() - t0, 1),
        "top_disc_diagnostic": [{k: v for k, v in d.items() if k != "disc_ts"} for d in diag_pool[:10]],
        "top_comp_diagnostic": [{k: v for k, v in c.items() if k != "disc_ts"} for c in comp_diag[:5]],
        "top_positive_components": top_pos_comps,
        "finalists": finalists,
    }
    rp = out_dir / f"new5_fxs_{sym_u}_report.json"
    rp.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"[FXS DONE {sym_u}] cert={len(certified)}/{len(finalists)} | tested={tested_configs} | elapsed={report['elapsed_s']}s | saved={rp}",
        flush=True,
    )
    return report


def run_self_test() -> None:
    """Offline synthetic Gate-0 prefix-truncation & exit-mode parity self-test across all 8 FXS families + composites."""
    print("=== FXS MINER OFFLINE GATE-0 SELF-TEST ===", flush=True)
    # 1. Verify distinct _exit_flags_from_mode signatures across all 5 valid exit modes
    dummy_el = np.zeros(10, dtype=np.uint8)
    dummy_el[3] = 1
    dummy_ex = np.zeros(10, dtype=np.uint8)
    dummy_ex[7] = 1
    sigs_seen = set()
    for em in sorted(VALID_EXIT_MODES):
        el_u, ex_u, st, rat, tr_m, be_t = _exit_flags_from_mode(em, dummy_el, dummy_ex, 10)
        sig = (int(np.any(el_u)), int(np.any(ex_u)), int(st), int(rat), round(float(tr_m), 2), round(float(be_t), 2))
        sigs_seen.add(sig)
    assert len(sigs_seen) == len(VALID_EXIT_MODES), f"Duplicate exit signatures: {sigs_seen}"
    print(f"[PASS] All {len(VALID_EXIT_MODES)} exit_modes produce distinct flags.", flush=True)

    # 2. Synthetic stream for Gate-0 truncation audit on each family FXS_01..FXS_08 + trail=False/True composites
    sym = "EURGBP"
    ps = float(PIP_SIZES[sym])
    n_ticks = 12000
    ts0 = int(pd.Timestamp("2025-01-20T00:00:00Z").timestamp() * 1000)
    ticks = np.zeros(n_ticks, dtype=TICK_DTYPE)
    ticks["timestamp"] = ts0 + np.arange(n_ticks, dtype=np.int64) * 300_000
    # Construct synthetic stream with alternating squeeze/chop regimes and intra-bar wicks
    # so EVERY family FXS_01..FXS_08 emits signals and undergoes real Gate-0 truncation checks.
    t_arr = np.linspace(0.0, 26.0 * np.pi, n_ticks)
    regime_env = np.where((np.arange(n_ticks) % 1600) < 600, 0.15, 1.0)
    wick_pulse = np.where((np.arange(n_ticks) % 12) == 4, 0.0028, 0.0) - np.where((np.arange(n_ticks) % 12) == 9, 0.0028, 0.0)
    mid = 0.8550 + regime_env * (0.014 * np.sin(t_arr) + 0.005 * np.cos(2.7 * t_arr)) + wick_pulse
    ticks["bid"] = mid - 0.6 * ps
    ticks["ask"] = mid + 0.6 * ps

    def _custom_gate0_check(code_s: str, label: str) -> Dict[str, Any]:
        ns_g: Dict[str, Any] = {"__name__": "fxs_g0", "__file__": str(ROOT_DIR / "v5.2" / "g0.py")}
        exec(compile(code_s, f"<g0_{label}>", "exec"), ns_g)
        inst_f = ns_g["Strategy"](symbol=sym, asset=sym, pip_size=ps)
        sigs_f, sl_f, tp_f = inst_f.generate_signals(ticks)
        nz = np.where(sigs_f != 0)[0]
        checked = 0
        viol = 0
        for si_idx in nz[:3]:
            cut = min(n_ticks, int(si_idx) + 1)
            inst_p = ns_g["Strategy"](symbol=sym, asset=sym, pip_size=ps)
            sigs_p, sl_p, tp_p = inst_p.generate_signals(ticks[:cut])
            checked += 1
            if int(np.count_nonzero(sigs_f[:cut] != sigs_p)) > 0:
                viol += 1
        return {"ok": viol == 0, "emitted_signals": int(len(nz)), "tested_signals": checked, "violations": viol}

    comp_specs: List[Dict[str, Any]] = []
    for fam in FXS_FAMILIES:
        tf_min = FXS_FAMILY_TFS[fam][0]
        grid = build_fxs_family_grid(fam)
        assert grid, f"Empty grid for {fam}"
        params = {**grid[0], "sizing_mode": "atr_norm", "target_risk_usd": 85.0}
        if fam in ("FXS_01", "FXS_04"):
            comp_specs.append({"family": fam, "tf": tf_min, "params": params})

        # Direct ctx-level Gate-0 prefix-truncation check
        ctx_full = build_fxs_ctx_from_ticks(ticks, sym, tf_min, ps)
        ctx_pref = build_fxs_ctx_from_ticks(ticks[:8400], sym, tf_min, ps)
        assert ctx_full is not None and ctx_pref is not None
        ind_f = precompute_fxs_indicators(ctx_full)
        ind_p = precompute_fxs_indicators(ctx_pref)
        sig_f, _, _, _ = compute_fxs_signals(fam, ind_f, params, 5.0)
        sig_p, _, _, _ = compute_fxs_signals(fam, ind_p, params, 5.0)
        n_cmp = len(sig_p) - 1
        mism = int(np.count_nonzero(sig_f[:n_cmp] != sig_p[:n_cmp]))
        assert mism == 0, f"Ctx-level truncation mismatch in {fam}: mism={mism}"

        # Standalone .py renderer + smoke_test_rendered_strategy Gate-0 audit
        cand = {
            "candidate_id": f"{sym}_{fam}_M{tf_min}_TEST",
            "symbol": sym,
            "family": fam,
            "tf": tf_min,
            "params": params,
            "max_spread": 5.0,
            "target_risk_usd": 85.0,
        }
        code_str = render_fxs_strategy(cand)
        ast.parse(code_str)
        smoke = smoke_test_rendered_strategy(code_str, symbol=sym)
        cg0 = _custom_gate0_check(code_str, fam)
        assert smoke["ok"] and smoke["violations"] == 0, f"Smoke fail {fam}: {smoke}"
        assert cg0["ok"] and cg0["violations"] == 0, f"Custom Gate-0 fail {fam}: {cg0}"
        print(f"[PASS] {fam} M{tf_min} | direct_ctx_mism={mism} | rendered_smoke={smoke} | custom_g0={cg0}", flush=True)

    for trail_flag in (False, True):
        tag = "TR" if trail_flag else "NT"
        cand_c = {
            "candidate_id": f"{sym}_FXSC_{tag}_2X_TEST",
            "symbol": sym,
            "family": "FXS_COMP",
            "tf": 15,
            "enable_trail": trail_flag,
            "components": comp_specs,
            "max_spread": 5.0,
            "target_risk_usd": 85.0,
        }
        code_c = render_fxs_strategy(cand_c)
        ast.parse(code_c)
        smoke_c = smoke_test_rendered_strategy(code_c, symbol=sym)
        assert smoke_c["ok"] and smoke_c["violations"] == 0, f"Composite smoke fail trail={trail_flag}: {smoke_c}"
        print(f"[PASS] FXS_COMP trail={trail_flag} | rendered_smoke={smoke_c}", flush=True)

    print("=== ALL FXS SELF-TESTS PASSED (0 VIOLATIONS) ===", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Wave 3 Cross-FX Specialist Miner (FXS_01..FXS_08)")
    parser.add_argument("--symbols", default=",".join(TARGET_5_NEW_FX), help="Comma-separated target FX symbols")
    parser.add_argument("--families", default=",".join(FXS_FAMILIES), help="Comma-separated FXS_01..FXS_08")
    parser.add_argument("--input-root", default="/kaggle/input", help="Input root containing ticks and *_disc_m15.parquet")
    parser.add_argument("--out-dir", default="/kaggle/working/fx_specialist", help="Output directory")
    parser.add_argument("--strat-dir", default=str(ROOT_DIR / "v5.2" / "strategies"), help="Existing certified strategies dir")
    parser.add_argument("--workers", type=int, default=4, help="Holdout worker count")
    parser.add_argument("--max-holdout-finalists", type=int, default=18, help="Max finalists per symbol")
    parser.add_argument("--time-budget-sec", type=float, default=25200.0, help="Soft time budget across symbols (s)")
    parser.add_argument("--skip-holdout", action="store_true", help="Skip Holdout phase (Discovery only)")
    parser.add_argument("--self-test", action="store_true", help="Run offline synthetic Gate-0 self-test and exit")
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

    t_start = time.time()
    in_root = Path(args.input_root)
    out_dir = Path(args.out_dir)
    strat_dir = Path(args.strat_dir) if args.strat_dir else None
    symbols = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
    families = [f.strip().upper() for f in args.families.split(",") if f.strip()]

    vaults = resolve_fx_vault_dirs(in_root)
    m15_paths = resolve_fx_disc_m15_paths(in_root)
    print(f"[FXS INIT] vaults={sorted(vaults.keys())} m15={sorted(m15_paths.keys())}", flush=True)

    reports = []
    for sym in symbols:
        elapsed_tot = time.time() - t_start
        if elapsed_tot >= float(args.time_budget_sec):
            print(f"[FXS BUDGET] Stopping cleanly before {sym} ({elapsed_tot:.0f}s >= {args.time_budget_sec:.0f}s)", flush=True)
            break
        if sym not in vaults or sym not in m15_paths:
            print(f"[FXS SKIP] {sym}: vault={sym in vaults} m15={sym in m15_paths}", flush=True)
            continue
        rep = run_fxs_symbol(
            sym=sym,
            sym_dir=vaults[sym],
            m15_pq=m15_paths[sym],
            families=families,
            input_root=in_root,
            out_dir=out_dir,
            strat_dir=strat_dir,
            workers=int(args.workers),
            max_holdout_finalists=int(args.max_holdout_finalists),
            skip_holdout=bool(args.skip_holdout),
        )
        reports.append({"symbol": sym, "certified": rep["certified_count"], "finalists": rep["holdout_finalists_count"], "elapsed_s": rep["elapsed_s"]})

    if not reports:
        raise RuntimeError(f"FXS ran 0/{len(symbols)} symbols (vaults={sorted(vaults.keys())}, m15={sorted(m15_paths.keys())})")

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "fxs_summary.json").write_text(json.dumps({"runs": reports, "total_elapsed_s": round(time.time() - t_start, 1)}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
