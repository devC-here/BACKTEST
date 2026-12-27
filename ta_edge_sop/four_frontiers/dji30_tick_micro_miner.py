#!/usr/bin/env python3
"""
DJI30 Raw-Tick Intra-Bar Microstructure Miner (`ta_edge_sop/four_frontiers/dji30_tick_micro_miner.py`)
====================================================================================================
Dedicated causal microstructure alpha miner & blind dual-era raw-tick Holdout certifier
for `DJI30`, built directly on top of `plan2_tick_microstructure.py` (`MS_01..MS_12`),
`dukascopy_macro_miner.py` (`split_10yr_100_100.json`), and `plan3_multiasset_miner.py`
(`evaluate_multiasset_candidate`).

Pipeline:
  1. Symlink-safe `split_10yr_100_100.json` resolution & Discovery-only Micro-M15 cache
     (`/tmp/dji30_micro_cache/DJI30_disc_micro_m15.parquet`, `Seg 0..3` ONLY, zero Holdout weeks).
  2. Multi-timeframe `MS_01..MS_12` Discovery across `M30, M60, M120, M180, M240` (with US NY
     cash-window `sess="ny"` augmentation) evaluated at `target_risk_usd=75.0` & `90.0`.
  3. 8-profile causal Hope Refinement over top per-family Discovery seeds.
  4. Representative Classic OHLC mining + `2X`/`3X` Pure-MS & Hybrid (`MS x Classic`) M15
     composites (`trail=False` & `trail=True`, `rollover_flat=-1`, `pos_halves >= 3`).
  5. `< 25%` overlap filter against `v5.2/strategies/DJI30/*.py`, Gate-0 prefix-truncation
     audit (`0` violations), and sequential (`workers=1`) dual-era raw-tick Holdout at `1.0x`
     and `1.35x` widened spread (`grade_dual_era_viability(..., stage="HOLDOUT")`).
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
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from tick_engine.core.dataloader import load_ticks  # noqa: E402
from tick_engine.core.engine import TICK_DTYPE, run_matching_loop  # noqa: E402
from ta_edge_sop.intraday_families_10yr import (  # noqa: E402
    build_family_grid,
    compute_composite_m15_signals,
    compute_composite_m15_signals_v2,
    compute_family_signals,
    precompute_family_indicators,
)
from ta_edge_sop.ta_core import (  # noqa: E402
    CERTIFIED_TIERS,
    compute_account_metrics,
    grade_dual_era_viability,
    smoke_test_rendered_strategy,
)
from ta_edge_sop.four_frontiers.dukascopy_macro_miner import (  # noqa: E402
    WARMUP_PREV_WEEKS,
    _inject_macro_spec_registration,
    _load_era_holdout_chunk_with_warmup,
    _resolve_week_parquet,
    find_split_manifest,
    get_macro_asset_spec,
    load_dual_era_split,
    register_macro_miner_specs,
)
from ta_edge_sop.four_frontiers.plan2_tick_microstructure import (  # noqa: E402
    CLASSIC_HYBRID_FAMILIES,
    MICRO_ALL_COLS,
    MS_ALL_FAMILIES,
    MS_FAMILY_NAMES,
    _attach_micro_ratios,
    _build_micro_segment_context,
    _comp_pool_rank_key,
    _map_bar_signals_to_ticks,
    _prescreen_classic_indices,
    _select_orthogonal_comp_pool,
    _sym_overlap_pct,
    _widen_spread,
    build_causal_micro_bars,
    build_live_micro_context,
    build_ms_family_grid,
    build_ms_m15_component_arrays,
    compute_ms_composite_m15_signals,
    compute_ms_signals,
    precompute_ms_indicators,
    render_ms_strategy,
    resample_micro_bars,
)
from ta_edge_sop.four_frontiers.plan3_multiasset_miner import (  # noqa: E402
    _detect_accelerator,
    evaluate_multiasset_candidate,
)

TARGET_SYMBOL: str = "DJI30"
FORBIDDEN_SYMBOLS: frozenset[str] = frozenset({
    "USDJPY",
    "USATECHIDXUSD",
    "NSXUSD",
    "AUDCAD",
    "EURNZD",
    "GBPCHF",
    "NZDCAD",
})
DEFAULT_TIMEFRAMES: Tuple[int, ...] = (30, 60, 120, 180, 240)
TARGET_RISK_TIERS: Tuple[float, ...] = (75.0, 90.0)
HOPE_PROFILES_8: Tuple[Tuple[str, float, float, int, int, int, float, int, float], ...] = (
    # (exit_mode, sl_m, tp_m, max_hold, roll_flat, loss_cd, adv_cut, prog_lock, atr_max)
    ("be_ratchet",     1.4, 3.2, 24, -1, 2, 0.00, 0, 1.80),
    ("be_ratchet",     1.7, 3.8, 36, -1, 3, 0.75, 1, 2.00),
    ("ratchet_stale",  1.5, 3.0, 22,  0, 2, 0.75, 0, 1.75),
    ("ind_exit",       1.6, 3.4, 28, -1, 2, 0.00, 1, 1.85),
    ("chandelier_15",  1.6, 4.0, 34, -1, 3, 0.85, 0, 2.00),
    ("chandelier_22",  1.9, 5.0, 48, -1, 2, 0.00, 1, 2.10),
    ("trail_fast_cut", 1.4, 3.8, 28, -1, 3, 0.80, 1, 1.80),
    ("tp_time",        1.8, 4.2, 38, -1, 2, 0.00, 1, 2.00),
)

register_macro_miner_specs()


def _validate_target_symbol(symbol: str) -> str:
    sym = str(symbol).strip().upper()
    if sym in FORBIDDEN_SYMBOLS or sym != TARGET_SYMBOL:
        raise ValueError(f"Unsupported or forbidden symbol {sym!r}; only {TARGET_SYMBOL!r} is allowed.")
    return sym


def _default_micro_cache_path() -> Path:
    env_dir = os.environ.get("TA_DISC_MICRO_M15_DIR", "").strip()
    if env_dir:
        base = Path(env_dir)
    elif os.name != "nt" or Path("/tmp").exists():
        base = Path("/tmp/dji30_micro_cache")
    else:
        base = Path(tempfile.gettempdir()) / "dji30_micro_cache"
    return base / f"{TARGET_SYMBOL}_disc_micro_m15.parquet"


# ==============================================================================
# 1. Symlink-Safe Split Resolution & Isolated Discovery Micro-M15 Cache
# ==============================================================================
def _resolve_dji30_split_info(input_root: Path) -> Dict[str, Any]:
    """Resolves `DJI30` dual-era split manifest cleanly across symlinked roots."""
    register_macro_miner_specs()
    search_roots: List[Path] = []
    for cand in (input_root, input_root.resolve()):
        if cand not in search_roots:
            search_roots.append(cand)
    vault_env = os.environ.get("TRD_10YR_VAULT_DIR", "").strip()
    if vault_env:
        vp = Path(vault_env)
        if vp not in search_roots:
            search_roots.append(vp)

    for root in search_roots:
        if not root.exists():
            continue
        try:
            find_split_manifest(TARGET_SYMBOL, root)
            return load_dual_era_split(TARGET_SYMBOL, root)
        except FileNotFoundError:
            pass
        try:
            return load_dual_era_split(TARGET_SYMBOL, root)
        except FileNotFoundError:
            pass

        visited_real: set[str] = set()
        for dirpath, dirnames, filenames in os.walk(root, followlinks=True):
            real_p = os.path.realpath(dirpath)
            if real_p in visited_real:
                dirnames[:] = []
                continue
            visited_real.add(real_p)
            d_path = Path(dirpath)
            if "split_10yr_100_100.json" in filenames:
                try:
                    data = json.loads((d_path / "split_10yr_100_100.json").read_text(encoding="utf-8"))
                    if str(data.get("symbol", "")).strip().upper() == TARGET_SYMBOL:
                        return load_dual_era_split(TARGET_SYMBOL, d_path)
                except Exception:
                    pass
            if f"audit_{TARGET_SYMBOL}.json" in filenames:
                try:
                    return load_dual_era_split(TARGET_SYMBOL, d_path)
                except Exception:
                    pass
            era_subs = [d for d in dirnames if d.startswith("era_")]
            if len(era_subs) >= 2 and TARGET_SYMBOL.lower() in d_path.as_posix().lower():
                try:
                    return load_dual_era_split(TARGET_SYMBOL, d_path)
                except Exception:
                    pass

    raise FileNotFoundError(f"Could not locate {TARGET_SYMBOL} dual-era split under {input_root}")


def _build_dji30_disc_micro_task(
    args: Tuple[str, int, int, int, float, Tuple[int, ...]]
) -> Optional[pd.DataFrame]:
    path_str, seg_id, era_id, stored_wk, pip_size, era_hold_wks = args
    raw_wk = int(stored_wk) - int(era_id) * 1000 if int(era_id) > 0 and int(stored_wk) >= 1000 else int(stored_wk)
    if raw_wk in era_hold_wks:
        raise AssertionError(
            f"Holdout leakage blocked in {TARGET_SYMBOL} Discovery builder: era={era_id} week={raw_wk}"
        )
    try:
        ticks = load_ticks(Path(path_str), mmap=True)
    except Exception as exc:
        print(f"[WARN {TARGET_SYMBOL} DISC] Skipping corrupt tick file {path_str}: {exc}", flush=True)
        return None
    if len(ticks) == 0:
        return None
    bars = build_causal_micro_bars(ticks, timeframe_min=15, pip_size=float(pip_size))
    if bars.empty:
        return None
    bars["seg_id"] = np.int8(seg_id)
    bars["era_id"] = np.int8(era_id)
    bars["week_num"] = np.int32(stored_wk)
    return bars


def _validate_disc_micro_cache(pq_path: Path, split_info: Dict[str, Any]) -> bool:
    """Validates schema, 4-segment coverage, and zero Holdout week leakage on cached parquet."""
    if not pq_path.is_file():
        return False
    hold_wk_nums = {
        int(era["era_id"]) * 1000 + int(w)
        for era in split_info["eras"]
        for w in era["holdout_weeks"]
    }
    try:
        import pyarrow.parquet as pq
        cols = set(pq.read_schema(pq_path).names)
    except Exception:
        cols = set()
    req_cols = {"seg_id", "era_id", "week_num", "ofi_ratio", "sp_shock", "up_ticks", "dn_ticks", "close_time_ms"}
    if cols and not req_cols.issubset(cols):
        return False
    chk_cols = ["week_num", "seg_id"] if not cols or {"week_num", "seg_id"}.issubset(cols) else ["week_num"]
    chk = pd.read_parquet(pq_path, columns=chk_cols)
    if chk.empty:
        return False
    if hold_wk_nums and bool(chk["week_num"].astype(np.int64).isin(hold_wk_nums).any()):
        raise AssertionError(f"Holdout week leakage detected in Discovery cache: {pq_path}")
    if "seg_id" in chk.columns and int(chk["seg_id"].nunique()) != 4:
        return False
    return True


def build_dji30_disc_micro_m15_cache(
    split_info: Dict[str, Any],
    pip_size: float,
    cache_pq: Optional[Path] = None,
    workers: int = 4,
) -> Path:
    """
    Builds or validates `DJI30` Discovery-only Micro-M15 parquet (`Seg 0..3` ONLY)
    at `/tmp/dji30_micro_cache/DJI30_disc_micro_m15.parquet` with hard Holdout assertions
    and corrupt-parquet skip guards.
    """
    out_pq = Path(cache_pq) if cache_pq is not None else _default_micro_cache_path()
    base_dir = Path(split_info["base_dir"])
    for cand_name in (f"{TARGET_SYMBOL}_disc_micro_m15.parquet", f"{TARGET_SYMBOL}_disc_micro12_m15.parquet"):
        prebuilt = base_dir / cand_name
        if _validate_disc_micro_cache(prebuilt, split_info):
            print(f"[CACHE FAST-PATH {TARGET_SYMBOL}] using prebuilt {prebuilt}", flush=True)
            return prebuilt

    if _validate_disc_micro_cache(out_pq, split_info):
        print(f"[CACHE HIT {TARGET_SYMBOL}] using validated {out_pq}", flush=True)
        return out_pq

    hold_set = split_info["holdout_resolved"]
    hold_by_era = {
        int(era["era_id"]): tuple(int(w) for w in era["holdout_weeks"])
        for era in split_info["eras"]
    }
    tasks: List[Tuple[str, int, int, int, float, Tuple[int, ...]]] = []
    for seg_id in (0, 1, 2, 3):
        era_id = 0 if seg_id < 2 else 1
        era_hold = hold_by_era[era_id]
        for p, wk in zip(split_info["seg_files"][seg_id], split_info["seg_weeks"][seg_id]):
            if p.resolve() in hold_set:
                raise AssertionError(f"Holdout leakage blocked in {TARGET_SYMBOL} Discovery task: {p}")
            tasks.append((str(p), seg_id, era_id, int(wk), float(pip_size), era_hold))

    parts: List[pd.DataFrame] = []
    n_workers = min(max(1, int(workers)), 4)
    if n_workers <= 1:
        for t in tasks:
            df = _build_dji30_disc_micro_task(t)
            if df is not None and not df.empty:
                parts.append(df)
    else:
        with ProcessPoolExecutor(
            max_workers=n_workers,
            mp_context=mp.get_context("spawn"),
        ) as pool:
            for df in pool.map(_build_dji30_disc_micro_task, tasks, chunksize=8):
                if df is not None and not df.empty:
                    parts.append(df)

    if not parts:
        raise RuntimeError(f"No Discovery Micro-M15 bars built for {TARGET_SYMBOL}")

    full = pd.concat(parts).sort_index()
    hold_wk_nums = {
        int(era["era_id"]) * 1000 + int(w)
        for era in split_info["eras"]
        for w in era["holdout_weeks"]
    }
    if hold_wk_nums and bool(full["week_num"].astype(np.int64).isin(hold_wk_nums).any()):
        raise AssertionError(f"Holdout week leakage detected before writing {out_pq}!")
    if int(full["seg_id"].nunique()) != 4:
        raise RuntimeError(f"Expected 4 Discovery segments for {TARGET_SYMBOL}, got {full['seg_id'].nunique()}")

    out_pq.parent.mkdir(parents=True, exist_ok=True)
    tmp_pq = out_pq.with_suffix(".parquet.tmp")
    full.to_parquet(tmp_pq, compression="zstd")
    tmp_pq.replace(out_pq)
    print(f"[CACHE BUILT {TARGET_SYMBOL}] rows={len(full):,} -> {out_pq}", flush=True)
    return out_pq


def load_dji30_micro_tf_segments(
    disc_pq: Path,
    split_info: Dict[str, Any],
    tf_min: int,
) -> List[Dict[str, Any]]:
    """
    Loads Discovery Micro-M15 parquet, asserts zero Holdout weeks, splits strictly into
    `Seg 0..3` BEFORE resampling/indicator math, and attaches `era_id` & `years`.
    """
    register_macro_miner_specs()
    df = pd.read_parquet(disc_pq)
    hold_wk_nums = {
        int(era["era_id"]) * 1000 + int(w)
        for era in split_info["eras"]
        for w in era["holdout_weeks"]
    }
    if hold_wk_nums and bool(df["week_num"].astype(np.int64).isin(hold_wk_nums).any()):
        raise AssertionError(f"Holdout leakage detected in {disc_pq}!")

    segments: List[Dict[str, Any]] = []
    for seg_id in (0, 1, 2, 3):
        era_id = 0 if seg_id < 2 else 1
        sub = df[df["seg_id"] == seg_id]
        if sub.empty:
            continue
        seg_yrs = max(float(len(split_info["seg_files"][seg_id])) / 52.0, 0.05)
        ctx = _build_micro_segment_context(sub, TARGET_SYMBOL, tf_min=int(tf_min), seg_id=seg_id)
        ctx["era_id"] = int(era_id)
        ctx["years"] = float(seg_yrs)
        segments.append(ctx)

    if len(segments) != 4:
        raise RuntimeError(f"Expected 4 Discovery micro segments for {TARGET_SYMBOL} M{tf_min}, got {len(segments)}")
    return segments


# ==============================================================================
# 2. Candidate Evaluation Helpers, Grids, Hope Refiner & Composites
# ==============================================================================
def _compute_pos_halves(ev: Dict[str, Any]) -> Tuple[int, List[float]]:
    sub_pfs: List[float] = []
    pos_halves = 0
    for k in (1, 2, 3, 4):
        sub = ev.get(f"sub{k}", {})
        sub_pfs.append(float(sub.get("pf", 0.0)))
        if float(sub.get("net", 0.0)) > 0.0 and int(sub.get("trades", 0)) > 0:
            pos_halves += 1
    return pos_halves, sub_pfs


def _safe_candidate_id(cid: str, max_len: int = 64) -> str:
    if len(cid) <= max_len:
        return cid
    digest = hashlib.sha1(cid.encode("utf-8")).hexdigest()[:6]
    return f"{cid[: max_len - 7]}_{digest}"


def _make_record(
    cid: str,
    family: str,
    family_name: str,
    tf_min: int,
    max_sp: float,
    t_risk: float,
    min_lot: float,
    max_lot: float,
    ev: Dict[str, Any],
    *,
    params: Optional[Dict[str, Any]] = None,
    components: Optional[List[Dict[str, Any]]] = None,
    enable_trail: Optional[bool] = None,
    keep_ts: bool = False,
) -> Dict[str, Any]:
    pos_halves, sub_pfs = _compute_pos_halves(ev)
    tier = str(ev["tier"])
    if pos_halves < 3:
        tier = "REJECTED"
    score = float(ev["score"]) if tier != "REJECTED" else 0.0

    rec: Dict[str, Any] = {
        "candidate_id": _safe_candidate_id(cid, 64),
        "symbol": TARGET_SYMBOL,
        "family": family,
        "family_name": family_name,
        "tf": int(tf_min),
        "max_spread": float(max_sp),
        "sizing_mode": "atr_norm",
        "target_risk_usd": float(t_risk),
        "min_lot": float(min_lot),
        "max_lot": float(max_lot),
        "disc_tier": tier,
        "disc_score": score,
        "diag_score": float(ev["diag_score"]),
        "pos_halves": int(pos_halves),
        "sub_pfs": [round(x, 2) for x in sub_pfs],
        "disc_viability": ev["viability"],
        "disc_era_a": ev["seg_a"],
        "disc_era_b": ev["seg_b"],
        "disc_15_19": ev["seg_a"],
        "disc_21_26": ev["seg_b"],
        "disc_combined": ev["combined"],
        "sub1": ev["sub1"],
        "sub2": ev["sub2"],
        "sub3": ev["sub3"],
        "sub4": ev["sub4"],
    }
    if params is not None:
        rec["params"] = params
    if components is not None:
        rec["components"] = components
    if enable_trail is not None:
        rec["enable_trail"] = bool(enable_trail)
    if keep_ts:
        rec["disc_ts"] = ev["trade_ts"]
    return rec


def _build_dji30_ms_grid(family: str) -> List[Dict[str, Any]]:
    """Reuses `build_ms_family_grid` and adds `sess='ny'` (`12..20 UTC`) for session-aware MS families."""
    base_grid = build_ms_family_grid(family)
    if not base_grid or "sess" not in base_grid[0]:
        return [dict(r) for r in base_grid]

    expanded: List[Dict[str, Any]] = []
    seen: set[str] = set()
    for row in base_grid:
        for sess_opt in (row["sess"], "ny"):
            item = dict(row)
            item["sess"] = sess_opt
            key = json.dumps(item, sort_keys=True)
            if key not in seen:
                seen.add(key)
                expanded.append(item)
    return expanded


def _evaluate_risk_tiers(
    segments: List[Dict[str, Any]],
    seg_sigs: List[Tuple[np.ndarray, np.ndarray, np.ndarray]],
    *,
    max_sp: float,
    rollover_flat: int,
    min_lot: float,
    max_lot: float,
    risk_tiers: Sequence[float] = TARGET_RISK_TIERS,
) -> List[Tuple[float, Dict[str, Any]]]:
    """
    Evaluates `seg_sigs` at `target_risk_usd=75.0` and, whenever viable or near-positive
    (`pf >= 0.95` both eras), also at `target_risk_usd=90.0`.
    """
    results: List[Tuple[float, Dict[str, Any]]] = []
    tiers = [float(r) for r in risk_tiers]
    first_r = tiers[0]
    ev_first = evaluate_multiasset_candidate(
        segments,
        seg_sigs,
        max_spread=max_sp,
        rollover_flat=rollover_flat,
        target_risk_usd=first_r,
        min_lot=min_lot,
        max_lot=max_lot,
    )
    results.append((first_r, ev_first))

    if len(tiers) > 1:
        promising = (
            ev_first["tier"] != "REJECTED"
            or (
                float(ev_first["seg_a"].get("pf", 0.0)) >= 0.95
                and float(ev_first["seg_b"].get("pf", 0.0)) >= 0.95
            )
        )
        if promising:
            for r_usd in tiers[1:]:
                ev_next = evaluate_multiasset_candidate(
                    segments,
                    seg_sigs,
                    max_spread=max_sp,
                    rollover_flat=rollover_flat,
                    target_risk_usd=r_usd,
                    min_lot=min_lot,
                    max_lot=max_lot,
                )
                results.append((r_usd, ev_next))
    return results


def _select_hope_seeds(
    fam_records: Sequence[Dict[str, Any]],
    min_trades: int = 32,
    max_seeds: int = 3,
) -> List[Dict[str, Any]]:
    eligible = [
        r for r in fam_records
        if float(r["disc_era_a"].get("net", 0.0)) > 0.0
        and float(r["disc_era_b"].get("net", 0.0)) > 0.0
        and min(float(r["disc_era_a"].get("pf", 0.0)), float(r["disc_era_b"].get("pf", 0.0))) >= 1.02
        and int(r["disc_combined"].get("trades", 0)) >= min_trades
    ]
    eligible.sort(
        key=lambda x: (
            1 if x["disc_tier"] != "REJECTED" else 0,
            int(x.get("pos_halves", 0)),
            float(x["diag_score"]),
            float(x["disc_combined"].get("t", 0.0)),
        ),
        reverse=True,
    )
    seeds: List[Dict[str, Any]] = []
    seen_keys: set[Tuple[Any, ...]] = set()
    for r in eligible:
        p = r.get("params", {})
        sk = (int(r["tf"]), str(p.get("mode", "")), str(p.get("sess", "")), str(p.get("win_set", "")))
        if sk in seen_keys:
            continue
        seen_keys.add(sk)
        seeds.append(r)
        if len(seeds) >= max_seeds:
            break
    return seeds


def _build_dji30_micro_composites(
    m15_segments: List[Dict[str, Any]],
    ms_pool: List[Dict[str, Any]],
    classic_pool: List[Dict[str, Any]],
    *,
    max_sp: float,
    min_lot: float,
    max_lot: float,
    hybrid: bool,
    max_composites: int = 16,
    time_deadline: Optional[float] = None,
) -> List[Dict[str, Any]]:
    """
    Builds `2X` and `3X` M15 composites (`trail=False` & `trail=True`, `rollover_flat=-1`)
    strictly from `pos_halves >= 3` orthogonal legs (`< 22%` pairwise overlap).
    """
    ms_filt = [c for c in ms_pool if int(c.get("pos_halves", 0)) >= 3]
    cl_filt = [c for c in classic_pool if int(c.get("pos_halves", 0)) >= 3]
    pool = (ms_filt + cl_filt) if hybrid else ms_filt
    n_ms = len(ms_filt)
    if len(pool) < 2 or n_ms == 0 or not m15_segments:
        return []

    tf_caches: List[Dict[int, Dict[str, Any]]] = [{} for _ in m15_segments]
    comp_seg_arrays: List[List[Dict[str, Any]]] = [
        [build_ms_m15_component_arrays(seg_ctx, c, max_sp, tf_caches[si]) for si, seg_ctx in enumerate(m15_segments)]
        for c in pool
    ]

    n_all = len(pool)
    pair_ok = [[False] * n_all for _ in range(n_all)]
    for i in range(n_all):
        for j in range(i + 1, n_all):
            if _sym_overlap_pct(pool[i].get("disc_ts", []), pool[j].get("disc_ts", [])) < 22.0:
                pair_ok[i][j] = pair_ok[j][i] = True

    def _is_valid_tuple(idxs: Tuple[int, ...]) -> bool:
        if not hybrid:
            return True
        return any(i < n_ms for i in idxs) and any(i >= n_ms for i in idxs)

    def _eval_comp_tuple(idxs: Tuple[int, ...], tr_flag: bool) -> List[Dict[str, Any]]:
        sub_specs = [pool[k] for k in idxs]
        seg_sigs = [
            compute_ms_composite_m15_signals(
                m15_segments[si],
                sub_specs,
                max_sp,
                precomp_list=[comp_seg_arrays[k][si] for k in idxs],
                enable_trail=tr_flag,
            )
            for si in range(len(m15_segments))
        ]
        tr_tag = "TR" if tr_flag else "NT"
        fam_code = f"MS_HYB_{tr_tag}" if hybrid else f"MS_COMP_{tr_tag}"
        fam_name = "HYBRID_MICRO_CLASSIC_COMPOSITE" if hybrid else "PURE_MICRO_COMPOSITE"
        arity_tag = f"{len(idxs)}X"
        leg_tag = "_".join(f"{pool[k]['family'].replace('_', '')}M{pool[k]['tf']}" for k in idxs)
        idx_tag = "_".join(str(k) for k in idxs)
        comp_defs = [
            {
                "candidate_id": pool[k]["candidate_id"],
                "family": pool[k]["family"],
                "tf": int(pool[k]["tf"]),
                "params": dict(pool[k]["params"]),
            }
            for k in idxs
        ]

        out_recs: List[Dict[str, Any]] = []
        for r_usd, ev in _evaluate_risk_tiers(
            m15_segments,
            seg_sigs,
            max_sp=max_sp,
            rollover_flat=-1,
            min_lot=min_lot,
            max_lot=max_lot,
        ):
            r_tag = f"R{int(round(r_usd))}"
            cid = f"{TARGET_SYMBOL}_{fam_code}_{arity_tag}_{leg_tag}_{idx_tag}_{r_tag}"
            out_recs.append(
                _make_record(
                    cid,
                    fam_code,
                    fam_name,
                    15,
                    max_sp,
                    r_usd,
                    min_lot,
                    max_lot,
                    ev,
                    components=comp_defs,
                    enable_trail=tr_flag,
                    keep_ts=True,
                )
            )
        return out_recs

    evaluated: List[Dict[str, Any]] = []
    seen_2x_tuples: List[Tuple[Tuple[int, ...], Dict[str, Any]]] = []
    for i in range(n_all):
        if time_deadline is not None and time.time() >= time_deadline:
            break
        for j in range(i + 1, n_all):
            if not pair_ok[i][j] or not _is_valid_tuple((i, j)):
                continue
            for tr_flag in (False, True):
                recs = _eval_comp_tuple((i, j), tr_flag)
                evaluated.extend(recs)
                best_r = max(recs, key=lambda x: (1 if x["disc_tier"] != "REJECTED" else 0, x["disc_score"], x["diag_score"]))
                seen_2x_tuples.append(((i, j), best_r))

    seen_2x_tuples.sort(
        key=lambda kv: (
            1 if kv[1]["disc_tier"] != "REJECTED" else 0,
            float(kv[1]["disc_score"]),
            float(kv[1]["diag_score"]),
        ),
        reverse=True,
    )
    seed_2x: List[Tuple[int, int]] = []
    seen_pairs: set[Tuple[int, int]] = set()
    for tup, _ in seen_2x_tuples:
        if tup not in seen_pairs:
            seen_pairs.add((tup[0], tup[1]))
            seed_2x.append((tup[0], tup[1]))
            if len(seed_2x) >= 12:
                break

    seen_3x: set[Tuple[int, ...]] = set()
    for a, b in seed_2x:
        if time_deadline is not None and time.time() >= time_deadline:
            break
        for k in range(n_all):
            if k in (a, b) or not (pair_ok[a][k] and pair_ok[b][k]):
                continue
            tup = tuple(sorted((a, b, k)))
            if tup in seen_3x or not _is_valid_tuple(tup):
                continue
            seen_3x.add(tup)
            for tr_flag in (False, True):
                evaluated.extend(_eval_comp_tuple(tup, tr_flag))

    survivors = [c for c in evaluated if c["disc_tier"] != "REJECTED" and int(c.get("pos_halves", 0)) >= 3]
    survivors.sort(
        key=lambda x: (
            2 if x["disc_tier"] in ("STRICT_DISC", "HIGH_FREQ_DISC") else 1,
            float(x["disc_score"]),
            float(x["diag_score"]),
        ),
        reverse=True,
    )
    deduped: List[Dict[str, Any]] = []
    for c in survivors:
        if any(_sym_overlap_pct(c["disc_ts"], sel["disc_ts"]) >= 35.0 for sel in deduped):
            continue
        deduped.append(c)
        if len(deduped) >= max_composites:
            break
    return deduped


# ==============================================================================
# 3. Existing `v5.2/strategies/DJI30` Overlap Loader & Gate-0 Renderer
# ==============================================================================
def _resolve_existing_dji30_strat_dir(strat_dir: Optional[Path]) -> Optional[Path]:
    if strat_dir is None:
        return None
    p = Path(strat_dir)
    if (p / TARGET_SYMBOL).is_dir():
        return p / TARGET_SYMBOL
    if p.name.upper() == TARGET_SYMBOL and p.is_dir():
        return p
    return None


def _load_existing_dji30_disc_ts(
    strat_dir: Optional[Path],
    disc_pq: Path,
    split_info: Dict[str, Any],
    tf_seg_cache: Dict[int, List[Dict[str, Any]]],
) -> List[Tuple[str, List[int]]]:
    """
    Loads Discovery trade timestamps for all existing `v5.2/strategies/DJI30/*.py`
    files (supporting `MS_*`, classic `TA/SE/SW`, and `index_specialist_miner` `CM/IX`
    strategies) with `register_macro_miner_specs()` called first.
    """
    register_macro_miner_specs()
    sdir = _resolve_existing_dji30_strat_dir(strat_dir)
    if sdir is None:
        return []
    py_files = sorted(sdir.glob("*.py"))
    if not py_files:
        return []

    spec = get_macro_asset_spec(TARGET_SYMBOL)
    ism_mod: Any = None
    out: List[Tuple[str, List[int]]] = []

    def _get_segs(tf_min: int) -> List[Dict[str, Any]]:
        tf_k = int(tf_min)
        if tf_k not in tf_seg_cache:
            tf_seg_cache[tf_k] = load_dji30_micro_tf_segments(disc_pq, split_info, tf_k)
        return tf_seg_cache[tf_k]

    for py_path in py_files:
        try:
            code_txt = py_path.read_text(encoding="utf-8")
            ns: Dict[str, Any] = {"__name__": f"dji30_existing_{py_path.stem}", "__file__": str(py_path)}
            exec(compile(code_txt, str(py_path), "exec"), ns)
            strat_cls = ns.get("Strategy")
            if strat_cls is None:
                continue

            ms = float(getattr(strat_cls, "max_spread", spec["max_spread"]))
            t_risk = float(getattr(strat_cls, "target_risk_usd", spec["target_risk_usd"]))
            min_l = float(getattr(strat_cls, "min_lot", spec["min_lot"]))
            max_l = float(getattr(strat_cls, "max_lot", spec["max_lot"]))

            if "COMPONENTS" in ns:
                comps = list(ns["COMPONENTS"])
                m15_segs = _get_segs(15)
                uses_ms = any(str(c.get("family", "")).upper() in MS_FAMILY_NAMES for c in comps)
                if uses_ms:
                    comp_meta = dict(ns.get("COMP_META", {}))
                    en_tr = bool(comp_meta.get("enable_trail", "enable_trail=True" in code_txt))
                    seg_sigs = [
                        compute_ms_composite_m15_signals(ctx, comps, ms, enable_trail=en_tr)
                        for ctx in m15_segs
                    ]
                    ev = evaluate_multiasset_candidate(
                        m15_segs, seg_sigs, max_spread=ms, rollover_flat=-1,
                        target_risk_usd=t_risk, min_lot=min_l, max_lot=max_l,
                    )
                elif "index_specialist_miner" in code_txt:
                    if ism_mod is None:
                        import ta_edge_sop.four_frontiers.index_specialist_miner as ism_mod  # noqa: E402
                    comp_meta = dict(ns.get("COMP_META", {}))
                    dm = str(comp_meta.get("dir_mode", ism_mod._infer_composite_dir_mode(comps))).lower()
                    seg_sigs = [
                        ism_mod.compute_index_composite_m15_signals(ctx, comps, ms, comp_meta=comp_meta)
                        for ctx in m15_segs
                    ]
                    ev = ism_mod.evaluate_index_candidate(
                        m15_segs, seg_sigs, dir_mode=dm, max_spread=ms, rollover_flat=-1,
                        target_risk_usd=t_risk, min_lot=min_l, max_lot=max_l,
                    )
                else:
                    if "COMP_META" in ns:
                        seg_sigs = [
                            compute_composite_m15_signals_v2(ctx, comps, ms, comp_meta=dict(ns["COMP_META"]))
                            for ctx in m15_segs
                        ]
                    else:
                        seg_sigs = [compute_composite_m15_signals(ctx, comps, ms) for ctx in m15_segs]
                    ev = evaluate_multiasset_candidate(
                        m15_segs, seg_sigs, max_spread=ms, rollover_flat=-1,
                        target_risk_usd=t_risk, min_lot=min_l, max_lot=max_l,
                    )
                if ev.get("trade_ts"):
                    out.append((py_path.stem, list(ev["trade_ts"])))
            elif "FAMILY" in ns and "PARAMS" in ns:
                fam = str(ns["FAMILY"]).strip().upper()
                tf_min = int(getattr(strat_cls, "tf_min", 60))
                params = dict(ns["PARAMS"])
                segs = _get_segs(tf_min)
                if fam in MS_FAMILY_NAMES:
                    seg_sigs = []
                    for ctx in segs:
                        ind = precompute_ms_indicators(fam, ctx)
                        s_a, sl_a, tp_a, _ = compute_ms_signals(fam, ind, params, ms)
                        seg_sigs.append((s_a, sl_a, tp_a))
                    rf = int(params.get("roll_flat", -1))
                    ev = evaluate_multiasset_candidate(
                        segs, seg_sigs, max_spread=ms, rollover_flat=rf,
                        target_risk_usd=t_risk, min_lot=min_l, max_lot=max_l,
                    )
                elif "index_specialist_miner" in code_txt or fam.startswith("IX_") or "ix_sess" in params:
                    if ism_mod is None:
                        import ta_edge_sop.four_frontiers.index_specialist_miner as ism_mod  # noqa: E402
                    dm = str(params.get("dir_mode", "both")).lower()
                    seg_sigs = []
                    for ctx in segs:
                        ind = ism_mod.precompute_index_indicators(fam, ctx)
                        s_a, sl_a, tp_a, _ = ism_mod.compute_index_signals(fam, ind, params, ms)
                        seg_sigs.append((s_a, sl_a, tp_a))
                    rf = int(params.get("roll_flat", 0))
                    ev = ism_mod.evaluate_index_candidate(
                        segs, seg_sigs, dir_mode=dm, max_spread=ms, rollover_flat=rf,
                        target_risk_usd=t_risk, min_lot=min_l, max_lot=max_l,
                    )
                else:
                    seg_sigs = []
                    for ctx in segs:
                        ind = precompute_family_indicators(fam, ctx)
                        s_a, sl_a, tp_a, _ = compute_family_signals(fam, ind, params, ms)
                        seg_sigs.append((s_a, sl_a, tp_a))
                    rf = int(params["roll_flat"]) if "roll_flat" in params else (1 if tf_min <= 30 else 0)
                    ev = evaluate_multiasset_candidate(
                        segs, seg_sigs, max_spread=ms, rollover_flat=rf,
                        target_risk_usd=t_risk, min_lot=min_l, max_lot=max_l,
                    )
                if ev.get("trade_ts"):
                    out.append((py_path.stem, list(ev["trade_ts"])))
        except Exception as exc:
            print(f"  [EXISTING OVERLAP SKIP {TARGET_SYMBOL}] {py_path.name}: {exc}", flush=True)
    return out


def render_dji30_ms_strategy(cand: Dict[str, Any]) -> str:
    """
    Renders a standalone or composite `DJI30` strategy via `render_ms_strategy`, wraps it
    with `_inject_macro_spec_registration`, and patches `min_lot`/`max_lot` to `0.01..2.00`.
    """
    register_macro_miner_specs()
    spec = get_macro_asset_spec(TARGET_SYMBOL)
    c_mod = dict(cand)
    c_mod["symbol"] = TARGET_SYMBOL
    c_mod["max_spread"] = float(cand.get("max_spread", spec["max_spread"]))
    c_mod["target_risk_usd"] = float(cand.get("target_risk_usd", spec["target_risk_usd"]))
    c_mod["min_lot"] = float(spec["min_lot"])
    c_mod["max_lot"] = float(spec["max_lot"])
    if "params" in c_mod and isinstance(c_mod["params"], dict):
        p_copy = dict(c_mod["params"])
        p_copy["sizing_mode"] = "atr_norm"
        p_copy["target_risk_usd"] = c_mod["target_risk_usd"]
        c_mod["params"] = p_copy

    code_str = render_ms_strategy(c_mod)
    code_str = _inject_macro_spec_registration(code_str)
    code_str = code_str.replace("    min_lot = 0.04\n", f"    min_lot = {float(spec['min_lot'])}\n", 1)
    return code_str


def verify_dji30_strategy_gate0(code_str: str) -> Dict[str, Any]:
    """
    Verifies AST validity, `DJI30` spec lot sizing (`0.01..2.00`), and canonical
    `smoke_test_rendered_strategy(code_str, symbol='DJI30')` (`0` violations required).
    """
    register_macro_miner_specs()
    ast.parse(code_str)
    ns: Dict[str, Any] = {"__name__": "dji30_gate0_chk", "__file__": str(ROOT_DIR / "v5.2" / "dji30_g0.py")}
    exec(compile(code_str, "<dji30_gate0>", "exec"), ns)
    strat_cls = ns.get("Strategy")
    if strat_cls is None:
        return {"ok": False, "emitted_signals": 0, "tested_signals": 0, "violations": 1, "error": "missing Strategy"}

    inst = strat_cls(symbol=TARGET_SYMBOL, asset=TARGET_SYMBOL, pip_size=1.0)
    if abs(float(inst.min_lot) - 0.01) > 1e-9 or abs(float(inst.max_lot) - 2.00) > 1e-9:
        return {
            "ok": False, "emitted_signals": 0, "tested_signals": 0, "violations": 1,
            "error": f"lot bounds mismatch: {inst.min_lot}..{inst.max_lot}",
        }
    lot_mid = inst.compute_lots(50.0)
    expected_mid = round(min(max(float(inst.target_risk_usd) / 50.0, 0.01), 2.00), 2)
    if abs(lot_mid - expected_mid) > 1e-9 or abs(inst.compute_lots(5.0) - 2.00) > 1e-9 or abs(inst.compute_lots(50000.0) - 0.01) > 1e-9:
        return {
            "ok": False, "emitted_signals": 0, "tested_signals": 0, "violations": 1,
            "error": f"compute_lots mismatch: mid={lot_mid} vs {expected_mid}",
        }

    smoke = smoke_test_rendered_strategy(code_str, symbol=TARGET_SYMBOL)
    return smoke


# ==============================================================================
# 4. Blind Dual-Era Raw-Tick Holdout (`workers=1`, `1.0x` + `1.35x` Stress)
# ==============================================================================
def _safe_load_era_holdout_chunk_with_warmup(
    era_dir: Path,
    chunk_weeks: List[int],
) -> Tuple[np.ndarray, int]:
    """Reuses `_load_era_holdout_chunk_with_warmup` with per-file corrupt-parquet skip resilience."""
    try:
        return _load_era_holdout_chunk_with_warmup(era_dir, chunk_weeks)
    except Exception as exc:
        print(f"[WARN {TARGET_SYMBOL} HOLDOUT] Fast loader hit corrupt file in {era_dir.name} {chunk_weeks[0]}: {exc}", flush=True)
        if not chunk_weeks:
            return np.empty(0, dtype=TICK_DTYPE), 0
        first_w = int(chunk_weeks[0])
        parts: List[np.ndarray] = []
        warmup_cnt = 0
        for w in range(max(1, first_w - WARMUP_PREV_WEEKS), first_w):
            wp = _resolve_week_parquet(era_dir, w)
            if wp is not None:
                try:
                    arr = load_ticks(wp, mmap=True)
                    if len(arr) > 0:
                        parts.append(arr)
                        warmup_cnt += len(arr)
                except Exception as w_exc:
                    print(f"[WARN {TARGET_SYMBOL} HOLDOUT] Skipping corrupt warmup {wp}: {w_exc}", flush=True)
        target_cnt = 0
        for w in chunk_weeks:
            tp = _resolve_week_parquet(era_dir, int(w))
            if tp is not None:
                try:
                    arr = load_ticks(tp, mmap=True)
                    if len(arr) > 0:
                        parts.append(arr)
                        target_cnt += len(arr)
                except Exception as t_exc:
                    print(f"[WARN {TARGET_SYMBOL} HOLDOUT] Skipping corrupt holdout {tp}: {t_exc}", flush=True)
        if target_cnt == 0 or not parts:
            return np.empty(0, dtype=TICK_DTYPE), 0
        if len(parts) == 1:
            return parts[0], warmup_cnt
        return np.concatenate(parts), warmup_cnt


def _run_holdout_match_and_collect(
    ticks: np.ndarray,
    inst: Any,
    *,
    pip_size: float,
    comm_pips: float,
    slip_pips: float,
    min_entry_ts: int,
    bucket_p: List[float],
    bucket_sl: List[float],
    bucket_ex: List[int],
    bucket_ts: Optional[List[int]] = None,
) -> None:
    sigs, sl_a, tp_a = inst.generate_signals(ticks)
    if not np.any(sigs != 0):
        return
    tr = run_matching_loop(
        ticks=ticks,
        signals=sigs,
        pip_size=pip_size,
        sl_pips=sl_a,
        tp_pips=tp_a,
        use_slippage=True,
        close_at_end=True,
        commission_pips=comm_pips,
        entry_slippage_pips=slip_pips,
        min_entry_timestamp=min_entry_ts,
        enforce_subsequent_tick=True,
    )
    if len(tr) == 0:
        return
    bucket_p.extend(tr["pips"].astype(np.float64).tolist())
    bucket_ex.extend(tr["exit_time"].astype(np.int64).tolist())
    if bucket_ts is not None:
        bucket_ts.extend(tr["entry_time"].astype(np.int64).tolist())
    sig_mask = (sigs == 1) | (sigs == -1)
    sl_by_ts = dict(zip(ticks["timestamp"][sig_mask].tolist(), sl_a[sig_mask].tolist()))
    bucket_sl.extend(float(sl_by_ts.get(int(st), 30.0)) for st in tr["signal_time"])


def evaluate_dji30_holdout(
    split_info: Dict[str, Any],
    finalists: List[Dict[str, Any]],
) -> None:
    """
    Evaluates Gate-0 finalists strictly sequentially (`workers=1`) on isolated Dual-Era
    raw Holdout ticks (`1.0x` baseline `base_slip=1.0`, `1.35x` widened spread + `stress_slip=2.0`)
    and grades via `grade_dual_era_viability(..., stage='HOLDOUT')`.
    """
    if not finalists:
        return
    register_macro_miner_specs()
    spec = get_macro_asset_spec(TARGET_SYMBOL)
    ps = float(spec["pip_size"])
    pip_val = float(spec["pip_val_usd"])
    min_lot = float(spec["min_lot"])
    max_lot = float(spec["max_lot"])
    comm_p = round(float(spec.get("comm_usd", 1.0)) / max(pip_val, 1e-9), 4)
    base_slip = float(spec.get("base_slip", 1.0))
    stress_slip = float(spec.get("stress_slip", 2.0))

    compiled: List[Tuple[Dict[str, Any], Any]] = []
    for f in finalists:
        cid = str(f["candidate_id"])
        ns: Dict[str, Any] = {"__name__": f"dji30_ho_{cid}", "__file__": str(ROOT_DIR / "v5.2" / f"{cid}.py")}
        exec(compile(f["code_str"], f"<{cid}>", "exec"), ns)
        inst = ns["Strategy"](symbol=TARGET_SYMBOL, asset=TARGET_SYMBOL, pip_size=ps)
        compiled.append((f, inst))

    for era_key, era_info in (("holdout_era_a", split_info["eras"][0]), ("holdout_era_b", split_info["eras"][1])):
        era_dir = Path(era_info["era_dir"])
        weeks = sorted(int(w) for w in era_info["holdout_weeks"])
        chunks = [weeks[i : i + 10] for i in range(0, len(weeks), 10)]
        agg: Dict[str, Dict[str, List[Any]]] = {
            f["candidate_id"]: {"p_base": [], "sl_base": [], "ts_base": [], "ex_base": [], "p_st": [], "sl_st": [], "ex_st": []}
            for f in finalists
        }

        for ch in chunks:
            ticks, w_cnt = _safe_load_era_holdout_chunk_with_warmup(era_dir, ch)
            if len(ticks) <= 500 or len(ticks) <= w_cnt:
                continue
            min_entry_ts = int(ticks["timestamp"][w_cnt]) if 0 < w_cnt < len(ticks) else 0

            for f, inst in compiled:
                cid = str(f["candidate_id"])
                _run_holdout_match_and_collect(
                    ticks,
                    inst,
                    pip_size=ps,
                    comm_pips=comm_p,
                    slip_pips=base_slip,
                    min_entry_ts=min_entry_ts,
                    bucket_p=agg[cid]["p_base"],
                    bucket_sl=agg[cid]["sl_base"],
                    bucket_ex=agg[cid]["ex_base"],
                    bucket_ts=agg[cid]["ts_base"],
                )

            ticks_st = _widen_spread(ticks, 1.35)
            del ticks
            gc.collect()

            for f, inst in compiled:
                cid = str(f["candidate_id"])
                orig_ms = float(getattr(inst, "max_spread", spec["max_spread"]))
                inst.max_spread = orig_ms * 1.35
                try:
                    _run_holdout_match_and_collect(
                        ticks_st,
                        inst,
                        pip_size=ps,
                        comm_pips=comm_p,
                        slip_pips=stress_slip,
                        min_entry_ts=min_entry_ts,
                        bucket_p=agg[cid]["p_st"],
                        bucket_sl=agg[cid]["sl_st"],
                        bucket_ex=agg[cid]["ex_st"],
                    )
                finally:
                    inst.max_spread = orig_ms

            del ticks_st
            gc.collect()

        era_yrs = max(float(len(weeks)) / 52.0, 0.25)
        for f, inst in compiled:
            cid = str(f["candidate_id"])
            t_risk = float(f.get("target_risk_usd", getattr(inst, "target_risk_usd", spec["target_risk_usd"])))
            p_arr = np.asarray(agg[cid]["p_base"], dtype=np.float64)
            sl_arr = np.asarray(agg[cid]["sl_base"], dtype=np.float64)
            st_arr = np.asarray(agg[cid]["p_st"], dtype=np.float64)
            sl_s_arr = np.asarray(agg[cid]["sl_st"], dtype=np.float64)

            f[era_key] = compute_account_metrics(
                p_arr, TARGET_SYMBOL, era_yrs,
                entry_sl_pips=sl_arr, target_risk_usd=t_risk, min_lot=min_lot, max_lot=max_lot,
            )
            f[f"{era_key}_stress"] = compute_account_metrics(
                st_arr, TARGET_SYMBOL, era_yrs,
                entry_sl_pips=sl_s_arr, target_risk_usd=t_risk, min_lot=min_lot, max_lot=max_lot,
            )
            lots_b = (
                np.round(np.clip(t_risk / (np.maximum(sl_arr, 5.0) * pip_val), min_lot, max_lot), 2)
                if len(p_arr) > 0 else np.empty(0, dtype=np.float64)
            )
            lots_s = (
                np.round(np.clip(t_risk / (np.maximum(sl_s_arr, 5.0) * pip_val), min_lot, max_lot), 2)
                if len(st_arr) > 0 else np.empty(0, dtype=np.float64)
            )
            ret_pct = (p_arr * lots_b * pip_val) / 100.0 if len(p_arr) > 0 else np.empty(0, dtype=np.float64)
            st_ret_pct = (st_arr * lots_s * pip_val) / 100.0 if len(st_arr) > 0 else np.empty(0, dtype=np.float64)

            f[f"{era_key}_ts"] = sorted(int(x) for x in agg[cid]["ts_base"])
            f[f"{era_key}_tr"] = [[int(ts), round(float(r), 4)] for ts, r in sorted(zip(agg[cid]["ex_base"], ret_pct.tolist()))]
            f[f"{era_key}_stress_tr"] = [[int(ts), round(float(r), 4)] for ts, r in sorted(zip(agg[cid]["ex_st"], st_ret_pct.tolist()))]

    for f in finalists:
        h_tier, h_viab = grade_dual_era_viability(
            f["holdout_era_a"],
            f["holdout_era_b"],
            f["holdout_era_a_stress"],
            f["holdout_era_b_stress"],
            stage="HOLDOUT",
        )
        f["holdout_tier"] = h_tier
        f["holdout_viability"] = h_viab


# ==============================================================================
# 5. End-to-End DJI30 Microstructure Miner
# ==============================================================================
def run_dji30_tick_micro_miner(
    input_root: Path = Path("/kaggle/input"),
    out_dir: Path = Path("/kaggle/working"),
    strat_dir: Optional[Path] = ROOT_DIR / "v5.2" / "strategies",
    timeframes: Sequence[int] = DEFAULT_TIMEFRAMES,
    families: Sequence[str] = MS_ALL_FAMILIES,
    workers: int = 4,
    max_holdout_finalists: int = 20,
    time_budget_sec: float = 25200.0,
    skip_holdout: bool = False,
    cache_pq: Optional[Path] = None,
) -> Dict[str, Any]:
    t0 = time.time()
    register_macro_miner_specs()
    spec = get_macro_asset_spec(TARGET_SYMBOL)
    ps = float(spec["pip_size"])
    max_sp = float(spec["max_spread"])
    min_lot = float(spec["min_lot"])
    max_lot = float(spec["max_lot"])
    tfs = [int(tf) for tf in timeframes]
    fam_list = [str(f).strip().upper() for f in families if str(f).strip().upper() in MS_ALL_FAMILIES]
    if not fam_list:
        raise ValueError(f"No valid MS families selected from {families!r}")

    accel_type, accel_name = _detect_accelerator()
    split_info = _resolve_dji30_split_info(Path(input_root))
    disc_pq = build_dji30_disc_micro_m15_cache(
        split_info,
        pip_size=ps,
        cache_pq=cache_pq,
        workers=workers,
    )

    needed_tfs = sorted(set(tfs) | {15})
    tf_segments: Dict[int, List[Dict[str, Any]]] = {
        tf: load_dji30_micro_tf_segments(disc_pq, split_info, tf)
        for tf in needed_tfs
    }

    print(
        f"[DJI30 MICRO START] accel={accel_type}:{accel_name} | fams={len(fam_list)} | "
        f"tfs={tfs} | eras={[e['era_key'] for e in split_info['eras']]} | budget={time_budget_sec:.0f}s",
        flush=True,
    )

    tested_configs = 0
    disc_survivors: List[Dict[str, Any]] = []
    ms_near_misses: List[Dict[str, Any]] = []
    diag_pool: List[Dict[str, Any]] = []
    family_summary: Dict[str, Dict[str, int]] = {}
    hope_seeds_total = 0
    hope_refined_survivors = 0

    for fam in fam_list:
        grid = _build_dji30_ms_grid(fam)
        fam_tested = 0
        fam_surv = 0
        fam_records: List[Dict[str, Any]] = []

        for tf_min in tfs:
            segments = tf_segments[tf_min]
            inds = [precompute_ms_indicators(fam, ctx) for ctx in segments]
            tot_bars = sum(int(ctx["n"]) for ctx in segments)
            min_sig = 30 if tot_bars >= 5000 else max(3, tot_bars // 150)
            tf_hits = 0

            for gi, base_p in enumerate(grid):
                params = dict(base_p)
                params["sizing_mode"] = "atr_norm"
                params["target_risk_usd"] = TARGET_RISK_TIERS[0]
                tested_configs += 1
                fam_tested += 1

                seg_sigs = []
                tot_cnt = 0
                for ind in inds:
                    s, sl_a, tp_a, cnt = compute_ms_signals(fam, ind, params, max_sp)
                    seg_sigs.append((s, sl_a, tp_a))
                    tot_cnt += cnt
                if tot_cnt < min_sig:
                    continue

                rf = int(params.get("roll_flat", -1))
                for r_usd, ev in _evaluate_risk_tiers(
                    segments, seg_sigs, max_sp=max_sp, rollover_flat=rf, min_lot=min_lot, max_lot=max_lot
                ):
                    p_tier = dict(params)
                    p_tier["target_risk_usd"] = r_usd
                    cid = f"{TARGET_SYMBOL}_{fam}_M{tf_min}_{gi:04d}_R{int(round(r_usd))}"
                    rec = _make_record(
                        cid, fam, MS_FAMILY_NAMES.get(fam, fam), tf_min, max_sp, r_usd, min_lot, max_lot,
                        ev, params=p_tier, keep_ts=False,
                    )
                    diag_pool.append(rec)
                    fam_records.append(rec)
                    if rec["disc_tier"] != "REJECTED":
                        fam_surv += 1
                        tf_hits += 1
                        disc_survivors.append({**rec, "disc_ts": ev["trade_ts"]})
                    elif (
                        rec["pos_halves"] >= 3
                        and float(ev["seg_a"].get("net", 0.0)) > 0.0
                        and float(ev["seg_b"].get("net", 0.0)) > 0.0
                    ):
                        ms_near_misses.append({**rec, "disc_ts": ev["trade_ts"]})

            print(f"  [MS DISC {TARGET_SYMBOL} {fam} M{tf_min}] grid={len(grid)} | survivors={tf_hits}", flush=True)

        # Hope Refinement (8 profiles over top per-family seeds)
        if (time.time() - t0) < 0.65 * float(time_budget_sec):
            seeds = _select_hope_seeds(fam_records, min_trades=28, max_seeds=3)
            hope_seeds_total += len(seeds)
            ri = 0
            for seed in seeds:
                tf_h = int(seed["tf"])
                segs_h = tf_segments[tf_h]
                inds_h = [precompute_ms_indicators(fam, ctx) for ctx in segs_h]
                tot_bars_h = sum(int(ctx["n"]) for ctx in segs_h)
                min_sig_h = 28 if tot_bars_h >= 5000 else max(3, tot_bars_h // 150)

                for ex_m, sl_m, tp_m, mh, rf, l_cd, a_cut, p_lock, a_max in HOPE_PROFILES_8:
                    ri += 1
                    tested_configs += 1
                    fam_tested += 1
                    rp = {
                        **seed["params"],
                        "exit_mode": ex_m,
                        "sl_m": float(sl_m),
                        "tp_m": float(tp_m),
                        "max_hold": int(mh),
                        "roll_flat": int(rf),
                        "loss_cd": int(l_cd),
                        "adv_cut": float(a_cut),
                        "prog_lock": int(p_lock),
                        "atr_max": float(a_max),
                        "sizing_mode": "atr_norm",
                        "target_risk_usd": TARGET_RISK_TIERS[0],
                    }
                    seg_sigs_h = []
                    tot_h = 0
                    for ind_h in inds_h:
                        sh, sl_h, tp_h, cnth = compute_ms_signals(fam, ind_h, rp, max_sp)
                        seg_sigs_h.append((sh, sl_h, tp_h))
                        tot_h += cnth
                    if tot_h < min_sig_h:
                        continue

                    for r_usd, ev_h in _evaluate_risk_tiers(
                        segs_h, seg_sigs_h, max_sp=max_sp, rollover_flat=int(rf), min_lot=min_lot, max_lot=max_lot
                    ):
                        rp_tier = dict(rp)
                        rp_tier["target_risk_usd"] = r_usd
                        cid_h = f"{TARGET_SYMBOL}_{fam}_M{tf_h}_REF{ri:02d}_R{int(round(r_usd))}"
                        rec_h = _make_record(
                            cid_h, fam, MS_FAMILY_NAMES.get(fam, fam), tf_h, max_sp, r_usd, min_lot, max_lot,
                            ev_h, params=rp_tier, keep_ts=False,
                        )
                        diag_pool.append(rec_h)
                        if rec_h["disc_tier"] != "REJECTED":
                            fam_surv += 1
                            hope_refined_survivors += 1
                            disc_survivors.append({**rec_h, "disc_ts": ev_h["trade_ts"]})
                        elif (
                            rec_h["pos_halves"] >= 3
                            and float(ev_h["seg_a"].get("net", 0.0)) > 0.0
                            and float(ev_h["seg_b"].get("net", 0.0)) > 0.0
                        ):
                            ms_near_misses.append({**rec_h, "disc_ts": ev_h["trade_ts"]})

        family_summary[fam] = {"tested": fam_tested, "disc_survivors": fam_surv}

    # Classic Hybrid OHLC legs
    classic_survivors: List[Dict[str, Any]] = []
    classic_near_misses: List[Dict[str, Any]] = []
    if (time.time() - t0) < 0.72 * float(time_budget_sec):
        for fam in CLASSIC_HYBRID_FAMILIES:
            grid = build_family_grid(fam)
            fam_tested = 0
            fam_surv = 0
            for tf_min in tfs:
                segments = tf_segments[tf_min]
                inds = [precompute_family_indicators(fam, ctx) for ctx in segments]
                eval_idxs = _prescreen_classic_indices(fam, segments, inds, grid, max_sp, TARGET_SYMBOL, top_k=48)
                for gi in eval_idxs:
                    params = dict(grid[gi])
                    params["sizing_mode"] = "atr_norm"
                    params["target_risk_usd"] = TARGET_RISK_TIERS[0]
                    tested_configs += 1
                    fam_tested += 1
                    seg_sigs = []
                    tot_cnt = 0
                    for ind in inds:
                        s, sl_a, tp_a, cnt = compute_family_signals(fam, ind, params, max_sp)
                        seg_sigs.append((s, sl_a, tp_a))
                        tot_cnt += cnt
                    if tot_cnt < 30:
                        continue
                    rf = int(params["roll_flat"]) if "roll_flat" in params else (1 if tf_min <= 30 else 0)
                    for r_usd, ev in _evaluate_risk_tiers(
                        segments, seg_sigs, max_sp=max_sp, rollover_flat=rf, min_lot=min_lot, max_lot=max_lot
                    ):
                        p_tier = dict(params)
                        p_tier["target_risk_usd"] = r_usd
                        cid = f"{TARGET_SYMBOL}_{fam}_M{tf_min}_{gi:04d}_R{int(round(r_usd))}"
                        rec = _make_record(
                            cid, fam, fam, tf_min, max_sp, r_usd, min_lot, max_lot,
                            ev, params=p_tier, keep_ts=False,
                        )
                        if rec["disc_tier"] != "REJECTED":
                            fam_surv += 1
                            classic_survivors.append({**rec, "disc_ts": ev["trade_ts"]})
                        elif (
                            rec["pos_halves"] >= 3
                            and float(ev["seg_a"].get("net", 0.0)) > 0.0
                            and float(ev["seg_b"].get("net", 0.0)) > 0.0
                        ):
                            classic_near_misses.append({**rec, "disc_ts": ev["trade_ts"]})
            family_summary[fam] = {"tested": fam_tested, "disc_survivors": fam_surv}
            print(f"  [CLASSIC HYBRID {TARGET_SYMBOL} {fam}] tested={fam_tested} | survivors={fam_surv}", flush=True)

    # 2X/3X Composites (Pure MS & Hybrid MS x Classic, trail=False & trail=True)
    ms_pool = _select_orthogonal_comp_pool(
        [c for c in disc_survivors if int(c.get("pos_halves", 0)) >= 3],
        [c for c in ms_near_misses if int(c.get("pos_halves", 0)) >= 3],
        limit=16,
        min_formal=8,
        ov_pct=25.0,
    )
    cl_pool = _select_orthogonal_comp_pool(
        [c for c in classic_survivors if int(c.get("pos_halves", 0)) >= 3],
        [c for c in classic_near_misses if int(c.get("pos_halves", 0)) >= 3],
        limit=18,
        min_formal=18,
        ov_pct=25.0,
    )
    comp_deadline = t0 + 0.82 * float(time_budget_sec)
    hybrid_comps = _build_dji30_micro_composites(
        tf_segments[15], ms_pool, cl_pool,
        max_sp=max_sp, min_lot=min_lot, max_lot=max_lot,
        hybrid=True, max_composites=16, time_deadline=comp_deadline,
    )
    pure_ms_comps = _build_dji30_micro_composites(
        tf_segments[15], ms_pool, [],
        max_sp=max_sp, min_lot=min_lot, max_lot=max_lot,
        hybrid=False, max_composites=14, time_deadline=comp_deadline,
    )
    comp_survivors = hybrid_comps + pure_ms_comps
    print(
        f"[DJI30 COMP] ms_surv={len(disc_survivors)} (hope_ref={hope_refined_survivors}/{hope_seeds_total}) | "
        f"ms_pool={len(ms_pool)} | cl_pool={len(cl_pool)} | hybrid_comp={len(hybrid_comps)} | pure_comp={len(pure_ms_comps)}",
        flush=True,
    )

    # Existing v5.2/strategies/DJI30/*.py < 25% overlap screen + Gate-0 Verification
    existing_disc_ts = _load_existing_dji30_disc_ts(strat_dir, disc_pq, split_info, tf_segments)
    print(f"[DJI30 EXISTING] loaded {len(existing_disc_ts)} existing strategies from {strat_dir}", flush=True)

    tf_segments.clear()
    del tf_segments
    gc.collect()

    disc_sorted = sorted(disc_survivors, key=_comp_pool_rank_key, reverse=True)
    hyb_sorted = sorted(hybrid_comps, key=_comp_pool_rank_key, reverse=True)
    pure_sorted = sorted(pure_ms_comps, key=_comp_pool_rank_key, reverse=True)

    finalists: List[Dict[str, Any]] = []
    seen_ids: set[str] = set()
    per_fam_counts: Dict[str, int] = {}

    def _try_add_finalist(cand: Dict[str, Any], fam_cap: int) -> bool:
        cid = str(cand["candidate_id"])
        if cid in seen_ids:
            return False
        fkey = str(cand["family"]).upper()
        if fam_cap > 0 and per_fam_counts.get(fkey, 0) >= fam_cap:
            return False
        cand_ts = cand.get("disc_ts", [])
        if any(_sym_overlap_pct(cand_ts, ex_ts) >= 25.0 for _, ex_ts in existing_disc_ts):
            return False
        if any(_sym_overlap_pct(cand_ts, sel.get("disc_ts", [])) >= 35.0 for sel in finalists):
            return False
        code_str = render_dji30_ms_strategy(cand)
        smoke = verify_dji30_strategy_gate0(code_str)
        if not smoke.get("ok") or int(smoke.get("violations", 1)) != 0:
            print(f"  [GATE-0 FAIL] {cid} smoke={smoke}", flush=True)
            return False
        max_ex_ov = max((_sym_overlap_pct(cand_ts, ex_ts) for _, ex_ts in existing_disc_ts), default=0.0)
        cand["existing_max_overlap_pct"] = round(float(max_ex_ov), 1)
        cand["code_str"] = code_str
        cand["smoke"] = smoke
        finalists.append(cand)
        seen_ids.add(cid)
        per_fam_counts[fkey] = per_fam_counts.get(fkey, 0) + 1
        return True

    standalone_quota = max(2, min(8, int(max_holdout_finalists) // 2))
    for c in disc_sorted:
        if len(finalists) >= standalone_quota:
            break
        _try_add_finalist(c, fam_cap=2)

    hyb_tr = [c for c in hyb_sorted if c.get("enable_trail", True)]
    hyb_nt = [c for c in hyb_sorted if not c.get("enable_trail", True)]
    for c_tr, c_nt in zip(hyb_tr, hyb_nt):
        if len(finalists) >= int(max_holdout_finalists):
            break
        _try_add_finalist(c_tr, fam_cap=6)
        if len(finalists) >= int(max_holdout_finalists):
            break
        _try_add_finalist(c_nt, fam_cap=6)

    for c in hyb_sorted + pure_sorted + disc_sorted:
        if len(finalists) >= int(max_holdout_finalists):
            break
        _try_add_finalist(c, fam_cap=0)

    if not skip_holdout and finalists and (time.time() - t0) < float(time_budget_sec):
        print(f"[DJI30 HOLDOUT] gate0_finalists={len(finalists)} | workers=1", flush=True)
        evaluate_dji30_holdout(split_info, finalists)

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

    diag_pool.sort(
        key=lambda x: (1 if x["disc_tier"] != "REJECTED" else 0, int(x.get("pos_halves", 0)), float(x["diag_score"])),
        reverse=True,
    )
    report = {
        "symbol": TARGET_SYMBOL,
        "mode": "dji30_tick_micro",
        "accelerator": f"{accel_type}:{accel_name}",
        "eras": [e["era_key"] for e in split_info["eras"]],
        "timeframes": tfs,
        "families": fam_list,
        "tested_configs": int(tested_configs),
        "hope_seeds_total": int(hope_seeds_total),
        "hope_refined_survivors": int(hope_refined_survivors),
        "family_summary": family_summary,
        "disc_survivors_count": len(disc_survivors),
        "classic_disc_survivors_count": len(classic_survivors),
        "hybrid_comp_survivors_count": len(hybrid_comps),
        "pure_ms_comp_survivors_count": len(pure_ms_comps),
        "comp_survivors_count": len(comp_survivors),
        "existing_strategies_checked": len(existing_disc_ts),
        "holdout_finalists_count": len(finalists),
        "certified_count": len(certified),
        "elapsed_s": round(time.time() - t0, 1),
        "top_disc_diagnostic": diag_pool[:10],
        "finalists": finalists,
    }
    report_path = out_path_dir / "dji30_tick_micro_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"[DONE {TARGET_SYMBOL} MICRO] tested={tested_configs} | disc={len(disc_survivors)} | "
        f"comp={len(comp_survivors)} | cert={len(certified)}/{len(finalists)} | "
        f"elapsed={report['elapsed_s']}s | saved={report_path}",
        flush=True,
    )
    return report


# ==============================================================================
# 6. Synthetic Offline Gate-0 & Causality Self-Test
# ==============================================================================
def _synthesize_dji30_test_ticks(n_ticks: int = 11520, seed: int = 2026) -> np.ndarray:
    """
    Deterministic multi-tick-per-bar `DJI30` `TICK_DTYPE` stream (~40 days, ~3 ticks/M15,
    ~6 ticks/M30, ~12 ticks/H1) featuring spread shocks/healing, `100ms` tick bursts,
    quote-initiation asymmetry, return jumps, and volatility compression/expansion cycles.
    """
    rng = np.random.default_rng(seed)
    ts0 = int(pd.Timestamp("2025-01-20T00:00:00Z").timestamp() * 1000)
    idx = np.arange(n_ticks, dtype=np.int64)

    # Regular 5-min grid interspersed with 100ms burst packets inside alternating bars
    dt = np.full(n_ticks, 300_000, dtype=np.int64)
    burst_mask = (idx % 18) >= 13
    dt[burst_mask] = 100
    ts = ts0 + np.cumsum(dt) - dt[0]

    # Alternating volatility compression (500 ticks) and directional swing expansion (700 ticks)
    t = np.linspace(0.0, 28.0 * np.pi, n_ticks)
    env = np.where((idx % 1200) < 420, 0.25, 1.0)
    jumps = np.zeros(n_ticks, dtype=np.float64)
    jumps[(idx % 97) == 15] = 45.0
    jumps[(idx % 97) == 52] = -48.0
    mid = (
        38000.0
        + env * (580.0 * np.sin(t) + 210.0 * np.cos(2.4 * t) + 140.0 * np.sin(5.3 * t))
        + rng.normal(0.0, 4.5, size=n_ticks)
        + np.cumsum(jumps) * 0.08
    )

    # Asymmetric bid/ask leadership & periodic spread shock -> heal inside bars
    half_sp = np.full(n_ticks, 1.0, dtype=np.float64)
    shock_pos = (idx % 12) == 2
    heal_pos = (idx % 12) == 10
    half_sp[shock_pos] = 5.5
    half_sp[heal_pos] = 0.7

    slope = np.gradient(mid)
    bid = mid - half_sp + np.where(slope < 0.0, -0.45, 0.10)
    ask = mid + half_sp + np.where(slope > 0.0, 0.45, -0.10)
    ask = np.maximum(ask, bid + 1.0)

    ticks = np.zeros(n_ticks, dtype=TICK_DTYPE)
    ticks["timestamp"] = ts
    ticks["bid"] = bid
    ticks["ask"] = ask
    return ticks


def _check_strategy_prefix_truncation(code_str: str, ticks: np.ndarray, label: str) -> Dict[str, Any]:
    ns: Dict[str, Any] = {"__name__": f"g0_{label}", "__file__": str(ROOT_DIR / "v5.2" / f"{label}.py")}
    exec(compile(code_str, f"<{label}>", "exec"), ns)
    inst_full = ns["Strategy"](symbol=TARGET_SYMBOL, asset=TARGET_SYMBOL, pip_size=1.0)
    sigs_f, sl_f, tp_f = inst_full.generate_signals(ticks)
    nz = np.where(sigs_f != 0)[0]

    tested = 0
    violations = 0
    for sig_idx in nz[:3]:
        cut = min(len(ticks), int(sig_idx) + 1)
        inst_pref = ns["Strategy"](symbol=TARGET_SYMBOL, asset=TARGET_SYMBOL, pip_size=1.0)
        sigs_p, sl_p, tp_p = inst_pref.generate_signals(ticks[:cut].copy())
        tested += 1
        if (
            int(sigs_p[sig_idx]) != int(sigs_f[sig_idx])
            or abs(float(sl_p[sig_idx]) - float(sl_f[sig_idx])) > 1e-9
            or abs(float(tp_p[sig_idx]) - float(tp_f[sig_idx])) > 1e-9
        ):
            violations += 1
    return {
        "ok": violations == 0,
        "emitted_signals": int(len(nz)),
        "tested_signals": tested,
        "violations": violations,
    }


def run_self_test() -> None:
    """Offline synthetic Gate-0 & causality self-test for `DJI30` `MS_01..MS_12` + `2X` composites."""
    print(f"=== {TARGET_SYMBOL} TICK MICROSTRUCTURE MINER SELF-TEST ===", flush=True)
    register_macro_miner_specs()
    spec = get_macro_asset_spec(TARGET_SYMBOL)
    ps = float(spec["pip_size"])
    max_sp = float(spec["max_spread"])

    # 1. Verify forbidden symbol guard
    for bad_sym in sorted(FORBIDDEN_SYMBOLS)[:2]:
        try:
            _validate_target_symbol(bad_sym)
            raise AssertionError(f"Guard failed to block forbidden symbol {bad_sym!r}")
        except ValueError:
            pass
    assert _validate_target_symbol("dji30") == TARGET_SYMBOL

    # 2. Synthetic multi-tick DJI30 stream -> M15 & M30 causal micro bars + context parity
    ticks = _synthesize_dji30_test_ticks(n_ticks=11520, seed=2026)
    m15_bars = build_causal_micro_bars(ticks, timeframe_min=15, pip_size=ps)
    assert not m15_bars.empty, "Synthetic M15 micro bars empty"
    for col in MICRO_ALL_COLS:
        assert col in m15_bars.columns, f"Missing micro column {col}"
    m30_resamp = resample_micro_bars(m15_bars, tf_min=30, pip_size=ps)
    assert not m30_resamp.empty
    _attach_micro_ratios(m30_resamp.copy(), ps)

    m15_live = build_live_micro_context(ticks, symbol=TARGET_SYMBOL, tf_min=15, pip_size=ps)
    m30_live = build_live_micro_context(ticks, symbol=TARGET_SYMBOL, tf_min=30, pip_size=ps)
    assert m15_live is not None and m15_live["n"] > 100
    assert m30_live is not None and m30_live["n"] > 50

    # 3. 4-segment synthetic evaluation parity (M30 + M15) at 75.0 & 90.0 + Hope profiles
    m15_bars["week_num"] = np.int32(1)
    q = len(m15_bars) // 4
    syn_segs_m30: List[Dict[str, Any]] = []
    syn_segs_m15: List[Dict[str, Any]] = []
    for seg_id in range(4):
        sub = m15_bars.iloc[seg_id * q : (seg_id + 1) * q].copy()
        sub["week_num"] = np.int32((1000 if seg_id >= 2 else 0) + seg_id * 10 + 1)
        c30 = _build_micro_segment_context(sub, TARGET_SYMBOL, tf_min=30, seg_id=seg_id)
        c30["era_id"] = 0 if seg_id < 2 else 1
        c30["years"] = 1.0
        syn_segs_m30.append(c30)

        c15 = _build_micro_segment_context(sub, TARGET_SYMBOL, tf_min=15, seg_id=seg_id)
        c15["era_id"] = 0 if seg_id < 2 else 1
        c15["years"] = 1.0
        syn_segs_m15.append(c15)

    # 4. Verify MS_01..MS_12 indicator precompute, real signal generation, rendering & Gate-0 truncation
    comp_ms_legs: List[Dict[str, Any]] = []
    families_with_signals = 0
    for fam in MS_ALL_FAMILIES:
        grid = _build_dji30_ms_grid(fam)
        assert grid, f"Empty grid for {fam}"
        ind = precompute_ms_indicators(fam, m30_live)

        best_params = None
        best_cnt = 0
        for row in grid:
            s_a, sl_a, tp_a, cnt = compute_ms_signals(fam, ind, row, max_sp)
            nz_cnt = int(np.count_nonzero(s_a))
            if nz_cnt > best_cnt:
                best_cnt = nz_cnt
                best_params = dict(row)
                t_sigs, t_sl, t_tp = _map_bar_signals_to_ticks(ticks, m30_live["cm"], s_a, sl_a, tp_a, ps, max_sp)
                assert len(t_sigs) == len(ticks) and len(t_sl) == len(ticks) and len(t_tp) == len(ticks)
            if nz_cnt >= 4:
                break

        if best_cnt > 0:
            families_with_signals += 1
        chosen_p = dict(best_params if best_params is not None else grid[0])
        chosen_p["sizing_mode"] = "atr_norm"
        chosen_p["target_risk_usd"] = 90.0 if fam in ("MS_01", "MS_03") else 75.0
        if len(comp_ms_legs) < 2 and best_cnt > 0:
            comp_ms_legs.append({"candidate_id": f"SYN_{fam}", "family": fam, "tf": 30, "params": chosen_p})

        cand = {
            "candidate_id": f"{TARGET_SYMBOL}_{fam}_M30_SELFTEST",
            "symbol": TARGET_SYMBOL,
            "family": fam,
            "tf": 30,
            "params": chosen_p,
            "max_spread": max_sp,
            "target_risk_usd": chosen_p["target_risk_usd"],
            "min_lot": float(spec["min_lot"]),
            "max_lot": float(spec["max_lot"]),
        }
        code_str = render_dji30_ms_strategy(cand)
        smoke = verify_dji30_strategy_gate0(code_str)
        trunc_chk = _check_strategy_prefix_truncation(code_str, ticks, fam)
        assert smoke["ok"] and smoke["violations"] == 0, f"Gate-0 smoke failed for {fam}: {smoke}"
        assert trunc_chk["ok"] and trunc_chk["violations"] == 0, f"Multi-tick truncation failed for {fam}: {trunc_chk}"
        print(
            f"[PASS] {fam} M30 | synth_sigs={best_cnt} | smoke={smoke['emitted_signals']}t/0v | "
            f"multi_tick={trunc_chk['emitted_signals']}t/0v",
            flush=True,
        )

    assert families_with_signals >= 8, f"Expected real signals across MS_01..MS_12, got {families_with_signals}/12"

    # Evaluate multiasset evaluator at 75.0 & 90.0 + Hope profile count check
    assert len(HOPE_PROFILES_8) == 8
    eval_params_75 = {**comp_ms_legs[0]["params"], "target_risk_usd": 75.0}
    eval_sigs = [
        compute_ms_signals("MS_01", precompute_ms_indicators("MS_01", seg), eval_params_75, max_sp)[:3]
        for seg in syn_segs_m30
    ]
    risk_outs = _evaluate_risk_tiers(
        syn_segs_m30, eval_sigs, max_sp=max_sp, rollover_flat=-1,
        min_lot=float(spec["min_lot"]), max_lot=float(spec["max_lot"]),
    )
    assert risk_outs[0][0] == 75.0

    # 5. Verify 2X Pure-MS & Hybrid MS x Classic composites (trail=False & trail=True)
    classic_leg = {"candidate_id": "SYN_TA14", "family": "TA_14", "tf": 30, "params": {**build_family_grid("TA_14")[0], "sizing_mode": "atr_norm", "target_risk_usd": 75.0}}
    if len(comp_ms_legs) < 2:
        comp_ms_legs = [
            {"candidate_id": "SYN_MS01", "family": "MS_01", "tf": 30, "params": build_ms_family_grid("MS_01")[0]},
            {"candidate_id": "SYN_MS03", "family": "MS_03", "tf": 30, "params": build_ms_family_grid("MS_03")[0]},
        ]

    for label, legs in (
        ("PURE_2X", comp_ms_legs[:2]),
        ("HYB_2X", [comp_ms_legs[0], classic_leg]),
    ):
        arrs = [build_ms_m15_component_arrays(m15_live, leg, max_sp) for leg in legs]
        for trail_flag in (False, True):
            tag = "TR" if trail_flag else "NT"
            b_sig, b_sl, b_tp = compute_ms_composite_m15_signals(
                m15_live, legs, max_sp, precomp_list=arrs, enable_trail=trail_flag
            )
            assert len(b_sig) == m15_live["n"]
            cand_c = {
                "candidate_id": f"{TARGET_SYMBOL}_{label}_{tag}_SELFTEST",
                "symbol": TARGET_SYMBOL,
                "family": f"MS_{label}_{tag}",
                "tf": 15,
                "enable_trail": trail_flag,
                "components": legs,
                "max_spread": max_sp,
                "target_risk_usd": 90.0 if trail_flag else 75.0,
                "min_lot": float(spec["min_lot"]),
                "max_lot": float(spec["max_lot"]),
            }
            code_c = render_dji30_ms_strategy(cand_c)
            smoke_c = verify_dji30_strategy_gate0(code_c)
            trunc_c = _check_strategy_prefix_truncation(code_c, ticks, f"{label}_{tag}")
            assert smoke_c["ok"] and smoke_c["violations"] == 0, f"Composite smoke fail {label}_{tag}: {smoke_c}"
            assert trunc_c["ok"] and trunc_c["violations"] == 0, f"Composite trunc fail {label}_{tag}: {trunc_c}"
            print(
                f"[PASS] {label} trail={trail_flag} | smoke={smoke_c['emitted_signals']}t/0v | "
                f"multi_tick={trunc_c['emitted_signals']}t/0v",
                flush=True,
            )

    # 6. Verify 1.35x spread widening & Holdout grader API
    widened = _widen_spread(ticks[:200], 1.35)
    sp_orig = ticks["ask"][:200] - ticks["bid"][:200]
    sp_wide = widened["ask"] - widened["bid"]
    assert np.allclose(sp_wide, sp_orig * 1.35, atol=1e-9)
    st_m = compute_account_metrics(np.array([120.0, -40.0, 95.0, 80.0]), TARGET_SYMBOL, 1.5, entry_sl_pips=np.array([60.0, 60.0, 60.0, 60.0]), target_risk_usd=75.0, min_lot=0.01, max_lot=2.0)
    h_tier, _ = grade_dual_era_viability(st_m, st_m, st_m, st_m, stage="HOLDOUT")
    assert isinstance(h_tier, str)

    print(f"=== ALL {TARGET_SYMBOL} MICRO SELF-TESTS PASSED (0 VIOLATIONS, {families_with_signals}/12 FAMILIES ACTIVE) ===", flush=True)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="DJI30 Raw-Tick Intra-Bar Microstructure Miner (MS_01..MS_12 + Hope + 2X/3X Composites + Holdout)"
    )
    parser.add_argument("--input-root", type=Path, default=Path("/kaggle/input"), help="Input dataset root")
    parser.add_argument("--timeframes", default="30,60,120,180,240", help="Comma-separated timeframes in minutes")
    parser.add_argument("--families", default="", help="Optional comma-separated MS families (default: MS_01..MS_12)")
    parser.add_argument("--workers", type=int, default=4, help="Parallel worker count for Discovery M15 cache")
    parser.add_argument("--out-dir", type=Path, default=Path("/kaggle/working"), help="Output directory")
    parser.add_argument("--strat-dir", default=str(ROOT_DIR / "v5.2" / "strategies"), help="Existing certified strategies dir")
    parser.add_argument("--max-holdout-finalists", type=int, default=20, help="Maximum finalists evaluated on blind Holdout")
    parser.add_argument("--time-budget-sec", type=float, default=25200.0, help="Soft runtime budget in seconds")
    parser.add_argument("--skip-holdout", action="store_true", help="Skip blind Holdout evaluation")
    parser.add_argument("--self-test", action="store_true", help="Run offline synthetic Gate-0 causality self-test")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.self_test:
        run_self_test()
        return

    tfs = [int(t.strip()) for t in str(args.timeframes).split(",") if t.strip()]
    fams = (
        [f.strip().upper() for f in str(args.families).split(",") if f.strip()]
        if str(args.families).strip()
        else list(MS_ALL_FAMILIES)
    )
    strat_path = Path(args.strat_dir) if str(args.strat_dir or "").strip() else None

    run_dji30_tick_micro_miner(
        input_root=Path(args.input_root),
        out_dir=Path(args.out_dir),
        strat_dir=strat_path,
        timeframes=tfs,
        families=fams,
        workers=int(args.workers),
        max_holdout_finalists=int(args.max_holdout_finalists),
        time_budget_sec=float(args.time_budget_sec),
        skip_holdout=bool(args.skip_holdout),
    )


if __name__ == "__main__":
    main()
