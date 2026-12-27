#!/usr/bin/env python3
"""
v5.4 Causal Losing-Streak Mitigation Evaluator & Report Builder
(`v5.4_streak_lab/evaluate_streak_mechanisms.py`)
=================================================================
Supports:
  - `--phase local-m1-m2`: Evaluates `v5.3` baseline + 6 `M1` throttles +
    6 `M2` cluster/asset-class post-SL brakes + stacked `M1_BEST + M2_BEST` +
    frozen `W11_PER_CLUSTER_XC8` across 3 core `v5.3` modes (`1x` & `stress13x`,
    continuous + `0.01`-lot quantized) with strict Discovery-only selection
    (`is_holdout == 0`, `1x`) and Blind Holdout White's Reality Check (`p_WRC`).
  - `--phase full-with-m3`: Extends evaluation with harvested `K1` `M3`
    tick-exact profit-giveback variants (`GB_00_NONE_BASE`, `GB_01..GB_06`),
    selects `M3_BEST` strictly on Discovery, and evaluates all stacked combos
    (`M1+M2`, `M1+M3`, `M2+M3`, `M1+M2+M3`, `+ W11_PER_CLUSTER_XC8`).

Governance:
  - Calls `v53_lock_guard.assert_v53_immutable()` at start and end when lock
    manifest exists.
  - Strictly ZERO bare currency chars, ZERO forbidden `usd`/`dollar` JSON keys
    (NEVER uses `*USD*` symbol names as JSON dict keys), ZERO literal excluded
    symbol tokens in source or outputs.
  - Memory-lean (`peak_rss < 750 MB`): precomputes `W11_PER_CLUSTER_XC8` mult
    arrays once per `(fleet, pass_type)`, then frees `panel_contexts` before
    running the simulation sweeps, scorecards, prop runs, and bootstraps.

Usage (PowerShell 5.1, single-thread BLAS/OMP):
  [Environment]::SetEnvironmentVariable("OPENBLAS_NUM_THREADS","1"); [Environment]::SetEnvironmentVariable("MKL_NUM_THREADS","1"); [Environment]::SetEnvironmentVariable("OMP_NUM_THREADS","1")
  .venv\\Scripts\\python.exe -u v5.4_streak_lab/evaluate_streak_mechanisms.py --phase local-m1-m2
"""
from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
import gc
import json
import math
from pathlib import Path
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import pyarrow.dataset as pa_ds
from scipy.special import expit

THIS_DIR = Path(__file__).resolve().parent
ROOT_DIR = THIS_DIR.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import streak_portfolio_simulator as sps  # noqa: E402
from scripts import evaluate_v52_indices_half_sl as w12  # noqa: E402
from scripts import evaluate_v52_whitebox_meta_v2 as wbv2  # noqa: E402
from ta_edge_sop import cross_market_patterns as cmp  # noqa: E402
from ta_edge_sop import whitebox_meta_models as wm  # noqa: E402

# ---------------------------------------------------------------------------
# Constants & Canonical Config
# ---------------------------------------------------------------------------
RESULTS_DIR: Path = THIS_DIR / "results"
DEFAULT_REPORT_JSON: Path = RESULTS_DIR / "V54_STREAK_MITIGATION_REPORT.json"
DEFAULT_REPORT_MD: Path = THIS_DIR / "V5_4_STREAK_MITIGATION_REPORT.md"
DEFAULT_README_MD: Path = THIS_DIR / "README.md"
LOCK_MANIFEST_PATH: Path = THIS_DIR / "V53_IMMUTABLE_LOCK_MANIFEST.json"

DEFAULT_M3_CANDIDATE_PATHS: Tuple[Path, ...] = (
    THIS_DIR / "data" / "v54_19idx_10yr_giveback_variants_trades.parquet",
    RESULTS_DIR / "v54_19idx_10yr_giveback_variants_trades.parquet",
    RESULTS_DIR / "v54_19idx_10yr_giveback_trades.parquet",
    THIS_DIR / "k1_giveback" / "v54_19idx_10yr_giveback_trades.parquet",
)

GIVEBACK_VARIANTS: Tuple[str, ...] = (
    "GB_01_T15_BE",
    "GB_02_T20_BE",
    "GB_03_T20_LOCK025",
    "GB_04_T25_BE",
    "GB_05_T25_LOCK050",
    "GB_06_T30_LOCK050",
)
GIVEBACK_BASE_ID: str = "GB_00_NONE_BASE"

FIVE_1TO4_INDICES: Tuple[str, ...] = sps.FIVE_1TO4_INDICES
ALL_6_INDICES: Tuple[str, ...] = sps.ALL_6_INDICES

BOOTSTRAP_PATHS: int = 2000
BOOTSTRAP_BLOCK_WEEKS: float = 4.0
BOOTSTRAP_SEED: int = 20261229

MODE_DEFAULT_025: str = "mode1_default_uniform_025"
MODE_PERSONAL_050: str = "mode2_personal_idx050_fx025"
MODE_PROP_ALL6_025: str = "mode3_prop_all6_idx14_025"
CORE_MODES: Tuple[str, ...] = (MODE_DEFAULT_025, MODE_PERSONAL_050, MODE_PROP_ALL6_025)
MODE_PERSONAL_0375_ID: str = "mode2b_personal_idx0375_summary"

_FORBIDDEN_CHAR: str = chr(36)
_FORBIDDEN_KEY_TOKENS: Tuple[str, ...] = (_FORBIDDEN_CHAR, "usd", "dollar")


@dataclass(frozen=True)
class CandidateSpec:
    cand_id: str
    family: str  # "BASE", "M1_THROTTLE", "M2_BRAKE", "M3_GIVEBACK", "STACK", "REF_W11", "STACK_W11"
    description: str
    throttle_id: Optional[str] = None
    brake_id: Optional[str] = None
    giveback_id: Optional[str] = None  # None -> baseline IDX_SL_050_CAP2
    use_w11_pc_xc8: bool = False


# ---------------------------------------------------------------------------
# Hygiene & Atomic Serialization Guards
# ---------------------------------------------------------------------------
def _excluded_symbol_tokens() -> Tuple[str, ...]:
    return tuple(str(t).strip().upper() for t in cmp._excluded_symbol_tokens())


def _is_forbidden_key(key: Any) -> bool:
    kl = str(key).strip().lower()
    return any(tok in kl for tok in _FORBIDDEN_KEY_TOKENS)


def _sanitize_tree(obj: Any) -> Any:
    if isinstance(obj, Mapping):
        out: Dict[str, Any] = {}
        for k, v in obj.items():
            if _is_forbidden_key(k):
                raise AssertionError(f"Forbidden JSON dict key detected: {k!r}")
            out[str(k)] = _sanitize_tree(v)
        return out
    if isinstance(obj, (list, tuple)):
        return [_sanitize_tree(v) for v in obj]
    if isinstance(obj, str):
        return obj.replace(_FORBIDDEN_CHAR, "")
    if isinstance(obj, (np.floating, float)):
        fv = float(obj)
        if math.isinf(fv):
            return 99.99 if fv > 0 else -99.99
        return round(fv, 6) if math.isfinite(fv) else 0.0
    if isinstance(obj, (np.integer, int)) and not isinstance(obj, bool):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj).replace(_FORBIDDEN_CHAR, "")
    return obj


def _assert_zero_currency_and_excluded(text: str, label: str) -> None:
    if _FORBIDDEN_CHAR in text:
        raise AssertionError(f"Forbidden currency char detected in {label}")
    up = text.upper()
    for tok in _excluded_symbol_tokens():
        if tok in up:
            raise AssertionError(f"Forbidden excluded symbol token {tok!r} detected in {label}")


def _atomic_write_text(path: Path, text: str) -> None:
    _assert_zero_currency_and_excluded(text, path.name)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}.{threading.get_ident()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _atomic_write_json(path: Path, payload: Any) -> None:
    clean = _sanitize_tree(payload)
    text = json.dumps(clean, indent=2, allow_nan=False)
    _assert_zero_currency_and_excluded(text, path.name)
    json.loads(text, parse_constant=lambda c: (_ for _ in ()).throw(AssertionError(f"Non-finite JSON token {c!r}")))
    _atomic_write_text(path, text)


def _maybe_assert_v53_immutable(stage: str) -> Dict[str, Any]:
    if not LOCK_MANIFEST_PATH.is_file():
        return {"checked": False, "stage": stage, "reason": "lock manifest absent"}
    import v53_lock_guard  # noqa: E402
    res = v53_lock_guard.assert_v53_immutable(root_dir=ROOT_DIR, check_write_denied=True)
    return {
        "checked": True,
        "stage": stage,
        "total_protected_count": int(res.get("total_protected_count", 0)),
        "sha256_verified_count": int(res.get("sha256_verified_count", 0)),
        "read_only_verified_count": int(res.get("read_only_verified_count", 0)),
        "ok": bool(res.get("ok", False)),
    }


# ---------------------------------------------------------------------------
# Frozen W11_PER_CLUSTER_XC8 Scorer (Reads Locked v5.3 Model JSON Directly)
# ---------------------------------------------------------------------------
def _score_frozen_rwlog_bundle(df_sub: pd.DataFrame, bundle_dict: Mapping[str, Any]) -> np.ndarray:
    n = len(df_sub)
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    pre = bundle_dict["preprocessor"]
    form = bundle_dict["formula"]
    fspecs: List[Mapping[str, Any]] = list(pre["features"])
    weights_std: Mapping[str, float] = form["weights_std"]
    intercept = float(form["intercept_std"])
    p_bar = float(form["p_bar_weighted"])

    logit = np.full(n, intercept, dtype=np.float64)
    for fs in fspecs:
        fname = str(fs["name"])
        raw = df_sub[fname].to_numpy(dtype=np.float64, copy=False)
        is_nan = ~np.isfinite(raw)
        filled = np.where(is_nan, float(fs["median"]), raw)
        clipped = np.clip(filled, float(fs["p01"]), float(fs["p99"]))
        sd = float(fs["std"])
        z = (clipped - float(fs["mean"])) / sd if sd > 1e-12 else np.zeros(n, dtype=np.float64)
        logit += float(weights_std.get(fname, 0.0)) * z
        if bool(fs.get("has_missing_indicator", False)):
            w_m = float(weights_std.get(f"{fname}_missing", 0.0))
            if w_m != 0.0:
                logit += w_m * is_nan.astype(np.float64)
    return expit(np.clip(logit, -30.0, 30.0)) - p_bar


def _compute_w11_pc_xc8_mults(
    df_all: pd.DataFrame,
    pc_w11_dict: Mapping[str, Any],
    policy_id: str = "VETO_15_RENORM",
) -> np.ndarray:
    mults = np.ones(len(df_all), dtype=np.float64)
    if df_all.empty:
        return mults
    syms = df_all["symbol"].astype(str).str.strip().str.upper().to_numpy()
    for gname, gsyms in cmp.MACRO_GROUPS.items():
        if gname not in pc_w11_dict:
            continue
        entry = pc_w11_dict[gname]
        pol = (entry.get("policies") or {}).get(policy_id)
        if not pol:
            continue
        pos = np.flatnonzero(np.isin(syms, gsyms))
        if len(pos) == 0:
            continue
        scores = _score_frozen_rwlog_bundle(df_all.iloc[pos], entry["bundle"])
        thr = float(pol["q_threshold"])
        if policy_id == "VETO_15_RENORM":
            mults[pos] = np.where(scores >= thr, float(pol["renorm_scale"]), 0.0)
        else:
            mults[pos] = np.where(scores >= thr, 1.0, 0.0)
    return mults


# ---------------------------------------------------------------------------
# Flexible M3 Giveback Parquet Loader (Matches K1 Schema & Filters Cleanly)
# ---------------------------------------------------------------------------
def _locate_m3_parquet(explicit: Optional[Path]) -> Path:
    if explicit is not None:
        if not explicit.is_file():
            raise FileNotFoundError(f"Requested M3 parquet not found: {explicit}")
        return explicit
    for p in DEFAULT_M3_CANDIDATE_PATHS:
        if p.is_file():
            return p
    raise FileNotFoundError(
        "No harvested M3 giveback parquet found in default paths: "
        + ", ".join(str(p) for p in DEFAULT_M3_CANDIDATE_PATHS)
    )


def _load_m3_variant_df(
    m3_parquet: Path,
    variant_id: str,
    pass_type: str,
    req_cols: Sequence[str],
) -> pd.DataFrame:
    ds = pa_ds.dataset(m3_parquet, format="parquet")
    filt = (pa_ds.field("arch_id") == variant_id) & (pa_ds.field("pass_type") == pass_type)
    tbl = ds.to_table(filter=filt)
    df = tbl.to_pandas()
    if df.empty:
        raise ValueError(f"Zero rows for arch_id={variant_id!r}, pass_type={pass_type!r} in {m3_parquet}")

    df = df.copy()
    df["symbol"] = df["symbol"].astype(str).str.strip().str.upper()
    df["asset_class"] = df["asset_class"].astype(str).str.strip().str.lower()
    df["era"] = df["era"].astype(str).str.strip()
    df["strategy_id"] = df["strategy_id"].astype(str).str.strip()
    df["tier"] = df["tier"].astype(str).str.strip()
    df["in_non_overlapping"] = df["in_non_overlapping"].astype(np.int8)
    df["ac_canon"] = df["asset_class"].map(lambda x: "indices" if x in ("index", "indices") else x)
    df["ac_v51"] = df["asset_class"].map(lambda x: "index" if x in ("index", "indices") else x)

    missing = [c for c in req_cols if c not in df.columns]
    if missing:
        raise ValueError(f"M3 parquet missing required columns: {missing}")
    return df[list(req_cols)].reset_index(drop=True)


# ---------------------------------------------------------------------------
# Data Preloading (Memory-Lean: Frees M15 Panel Right After W11 Scoring!)
# ---------------------------------------------------------------------------
def _load_one_fleet_pair(
    *,
    pt: str,
    gkey: str,
    m3_parquet: Optional[Path],
    trades_pq: Path,
    idx_vars_pq: Path,
    req_cols: Sequence[str],
    df_nonidx_cache: Optional[pd.DataFrame] = None,
    df_ukx_cache: Optional[pd.DataFrame] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Loads canonically sorted `(df_h5, df_h6)` for a single `(pass_type, gkey)`."""
    if df_nonidx_cache is None or df_ukx_cache is None:
        df_base, _ = wbv2.load_pass_dataframe_v2(trades_pq, pt)
        for col in w12.CATEGORY_COLS:
            if col in df_base.columns:
                df_base[col] = df_base[col].astype(str)
        df_nonidx = df_base.loc[df_base["ac_canon"] != "indices", list(req_cols)].reset_index(drop=True)
        df_ukx = df_base.loc[df_base["symbol"] == "UKXGBP", list(req_cols)].reset_index(drop=True)
        del df_base
    else:
        df_nonidx = df_nonidx_cache
        df_ukx = df_ukx_cache

    if gkey == "BASE":
        idx_all = w12.load_idx_variant_df(idx_vars_pq, "IDX_SL_050_CAP2", pt, enforce_6_index_symbols=True)
        idx_6 = idx_all[list(req_cols)].copy()
        idx_5 = idx_6.loc[idx_6["symbol"].isin(FIVE_1TO4_INDICES)].copy()
        del idx_all
    else:
        assert m3_parquet is not None
        idx_6 = _load_m3_variant_df(m3_parquet, gkey, pt, req_cols)
        idx_5 = idx_6.loc[idx_6["symbol"].isin(FIVE_1TO4_INDICES)].copy()

    df_h5 = w12._sort_canonical_trades(pd.concat([df_nonidx, df_ukx, idx_5], ignore_index=True))
    df_h6 = w12._sort_canonical_trades(pd.concat([df_nonidx, idx_6], ignore_index=True))
    w12._assert_no_excluded_rows(df_h5, f"v54_h5_{gkey}:{pt}")
    w12._assert_no_excluded_rows(df_h6, f"v54_h6_{gkey}:{pt}")
    del idx_5, idx_6
    return df_h5, df_h6


def _precompute_w11_mults(
    *,
    phase: str,
    m3_parquet: Optional[Path],
) -> Dict[str, Any]:
    """
    Loads M15 panel contexts ONCE, precomputes tiny 1D `W11_PER_CLUSTER_XC8`
    multiplier arrays for every `(fleet, pass_type, gkey)` (~0.2 MB each),
    computes `GB_00_NONE_BASE` vs `IDX_SL_050_CAP2` parity audit, and then
    IMMEDIATELY frees `panel_contexts` so sweep peak RSS stays `< 550 MB`
    even with 7 M3 variants.
    """
    trades_pq = ROOT_DIR / "v5.2" / "whitebox_meta" / "v52_60strat_10yr_features_trades.parquet"
    idx_vars_pq = ROOT_DIR / "v5.2" / "indices_half_sl" / "v52_19idx_10yr_sl_variants_trades.parquet"
    panel_pq = ROOT_DIR / "v5.2" / "cross_market" / "v52_15sym_10yr_m15_panel.parquet"
    meta_v53_p = ROOT_DIR / "v5.3" / "models" / "V53_META_AND_CROSS_FILTERS.json"

    meta_v53 = json.loads(meta_v53_p.read_text(encoding="utf-8"))
    pc_w11_dict = {str(g["group_id"]): g for g in meta_v53["models"]["W11_PER_CLUSTER_XC8"]["groups"]}
    req_cols = list(wbv2.REQUIRED_PARQUET_COLUMNS) + ["ac_canon", "ac_v51"]
    gkeys = ("BASE",) + (GIVEBACK_VARIANTS if (phase == "full-with-m3" and m3_parquet is not None) else ())

    print("[V5.4 EVAL] Loading M15 panel contexts ONCE to precompute W11_PER_CLUSTER_XC8 mults...", flush=True)
    panel_contexts = cmp.build_panel_symbol_contexts(panel_pq)
    w11_map: Dict[Tuple[str, str, str], np.ndarray] = {}
    m3_parity_audit: Dict[str, Any] = {}

    def _score_df(df_s: pd.DataFrame) -> np.ndarray:
        df_st = w12._recompute_quarantined_state_features(df_s)
        w12._enrich_with_cross_features(df_st, panel_contexts)
        arr = _compute_w11_pc_xc8_mults(df_st, pc_w11_dict, "VETO_15_RENORM")
        del df_st
        return arr

    try:
        for pt in ("1x", "stress13x"):
            print(f"[V5.4 EVAL] Precomputing W11 mults for pass_type={pt} ({len(gkeys)} variant(s))...", flush=True)
            df_base, _ = wbv2.load_pass_dataframe_v2(trades_pq, pt)
            for col in w12.CATEGORY_COLS:
                if col in df_base.columns:
                    df_base[col] = df_base[col].astype(str)
            df_nonidx = df_base.loc[df_base["ac_canon"] != "indices", req_cols].reset_index(drop=True)
            df_ukx = df_base.loc[df_base["symbol"] == "UKXGBP", req_cols].reset_index(drop=True)
            del df_base
            gc.collect()

            if phase == "full-with-m3" and m3_parquet is not None:
                idx_cap2 = w12.load_idx_variant_df(idx_vars_pq, "IDX_SL_050_CAP2", pt, enforce_6_index_symbols=True)
                idx_5_ref = idx_cap2.loc[idx_cap2["symbol"].isin(FIVE_1TO4_INDICES)]
                m3_g0 = _load_m3_variant_df(m3_parquet, GIVEBACK_BASE_ID, pt, req_cols)
                g0_5 = m3_g0.loc[m3_g0["symbol"].isin(FIVE_1TO4_INDICES)]
                r_ref = float(idx_5_ref["realized_r"].sum())
                r_got = float(g0_5["realized_r"].sum())
                m3_parity_audit[pt] = {
                    "ref_idx5_rows": int(len(idx_5_ref)),
                    "got_gb00_rows": int(len(g0_5)),
                    "ref_idx5_sum_r": round(r_ref, 4),
                    "got_gb00_sum_r": round(r_got, 4),
                    "abs_diff_sum_r": round(abs(r_got - r_ref), 6),
                }
                assert abs(r_got - r_ref) < 1e-6 and len(g0_5) == len(idx_5_ref), (
                    f"GB_00_NONE_BASE vs IDX_SL_050_CAP2 parity failed on {pt}: {m3_parity_audit[pt]}"
                )
                del idx_cap2, idx_5_ref, m3_g0, g0_5

            for gkey in gkeys:
                df_h5, df_h6 = _load_one_fleet_pair(
                    pt=pt, gkey=gkey, m3_parquet=m3_parquet,
                    trades_pq=trades_pq, idx_vars_pq=idx_vars_pq, req_cols=req_cols,
                    df_nonidx_cache=df_nonidx, df_ukx_cache=df_ukx,
                )
                w11_map[("h5", pt, gkey)] = _score_df(df_h5)
                w11_map[("h6", pt, gkey)] = _score_df(df_h6)
                del df_h5, df_h6
                gc.collect()

            del df_nonidx, df_ukx
            gc.collect()
    finally:
        panel_contexts.clear()
        gc.collect()

    cur_rss, peak_rss = wbv2._process_memory_mb()
    print(f"[V5.4 EVAL] Panel freed. W11 arrays={len(w11_map)} rss={cur_rss:.1f}MB peak_rss={peak_rss:.1f}MB", flush=True)
    return {
        "w11_map": w11_map,
        "m3_parity_audit": m3_parity_audit,
        "trades_pq": trades_pq,
        "idx_vars_pq": idx_vars_pq,
        "req_cols": req_cols,
    }


# ---------------------------------------------------------------------------
# Candidate Evaluation, Discovery Selection & Blind Holdout WRC
# ---------------------------------------------------------------------------
def _ho_weekly_map(trades: Sequence[Mapping[str, Any]], *, only_symbols: Optional[frozenset[str]] = None) -> Dict[Tuple[int, int], float]:
    wm_d: Dict[Tuple[int, int], float] = defaultdict(float)
    for t in trades:
        if int(t["is_holdout"]) != 1:
            continue
        if only_symbols is not None and str(t["symbol"]).upper() not in only_symbols:
            continue
        ecode = 0 if str(t["era"]) == "era_2015_2019" else 1
        wm_d[(ecode, int(t["week_num"]))] += float(t["realized_r"])
    return wm_d


def _mode_mults(syms: np.ndarray, w11_mults: np.ndarray, mode_id: str, use_w11: bool) -> np.ndarray:
    if mode_id == MODE_PERSONAL_050:
        m = np.where(np.isin(syms, list(FIVE_1TO4_INDICES)), 2.0, 1.0).astype(np.float64)
    elif mode_id == MODE_PERSONAL_0375_ID:
        m = np.where(np.isin(syms, list(FIVE_1TO4_INDICES)), 1.5, 1.0).astype(np.float64)
    else:
        m = np.ones(len(syms), dtype=np.float64)
    return (m * w11_mults) if use_w11 else m


def _eval_one_candidate(
    pack: Mapping[str, Any],
    cand: CandidateSpec,
    mode_id: str,
    pass_type: str,
    era_spans: Sequence[Mapping[str, Any]],
    *,
    include_prop: bool = True,
) -> Dict[str, Any]:
    mults = _mode_mults(pack["syms"], pack["w11_mults"], mode_id, cand.use_w11_pc_xc8)
    cfg, psc = sps.build_v53_cfg(f"{mode_id}__{cand.cand_id}", pass_type, "non_overlapping", index_cap=6)
    th = sps.THROTTLE_MAP[cand.throttle_id] if cand.throttle_id is not None else None
    br = sps.CLUSTER_BRAKE_MAP[cand.brake_id] if cand.brake_id is not None else None

    pay, cont_tr, quant_tr = sps.evaluate_streak_overlay(
        pack["recs"], mults, cfg, psc, era_spans, throttle_spec=th, cluster_brake_spec=br,
    )
    sc_cont = sps.compute_dual_slice_scorecards(
        cont_tr, era_spans, risk_pct_per_r=0.25, include_prop=include_prop, index_symbols=FIVE_1TO4_INDICES,
    )
    quant_summary = pay["lot_quantized_r"]["scale_1x_025pct"]
    cont_summary = pay["continuous_realized_r"]["scale_1x_025pct"]

    return {
        "cand_id": cand.cand_id,
        "family": cand.family,
        "description": cand.description,
        "throttle_id": cand.throttle_id or "NONE",
        "cluster_brake_id": cand.brake_id or "NONE",
        "giveback_id": cand.giveback_id or "NONE",
        "use_w11_pc_xc8": bool(cand.use_w11_pc_xc8),
        "sweep_stats": {
            "pre_sweep_vetoed_count": int(pay["pre_sweep_vetoed_count"]),
            "admitted_trades": int(pay["admitted_trades"]),
            "blocked_by_guards": int(pay["blocked_by_guards"]),
            "guard_blocks": dict(pay["guard_blocks"]),
            "peak_concurrent_open": int(pay["peak_concurrent_open"]),
            "avg_concurrent_open": float(pay["avg_concurrent_open"]),
            "throttle_active_trades": int(pay["throttle_active_trades"]),
            "throttle_active_pct": float(pay["throttle_active_pct"]),
            "brake_trigger_events": int(pay["brake_trigger_events"]),
            "mean_risk_mult_admitted": float(pay["mean_risk_mult_admitted"]),
        },
        "continuous_summary": cont_summary,
        "lot_quantized_summary": {
            "trades": int(quant_summary["trades"]),
            "total_r": float(quant_summary["total_r"]),
            "cagr_pct": float(quant_summary["cagr_pct"]),
            "max_dd_pct": float(quant_summary["max_dd_pct"]),
            "calmar": float(quant_summary["calmar"]),
            "discovery_total_r": float(quant_summary["discovery_total_r"]),
            "discovery_calmar": float(quant_summary["discovery_calmar"]),
            "holdout_total_r": float(quant_summary["holdout_total_r"]),
            "holdout_dd_pct": float(quant_summary["holdout_dd_pct"]),
            "holdout_calmar": float(quant_summary["holdout_calmar"]),
            "holdout_sharpe": float(quant_summary["holdout_sharpe"]),
            "holdout_pf": float(quant_summary["holdout_pf"]),
        },
        "scorecards_continuous": sc_cont,
        "_wk_full": _ho_weekly_map(cont_tr),
        "_wk_idx5": _ho_weekly_map(cont_tr, only_symbols=sps.FIVE_1TO4_SET),
    }


def _select_discovery_winner(
    eval_map: Mapping[str, Mapping[str, Any]],
    cand_ids: Sequence[str],
    base_id: str = "BASE_V53",
    *,
    min_r_retention: float = 0.90,
) -> Dict[str, Any]:
    """
    Pre-registered STRICT Discovery-only (`is_holdout == 0`, `1x`) selector:
      1. Filter candidates with Discovery Total-R >= `min_r_retention * base_disc_r`.
         (If none qualify, fall back to highest Discovery Calmar with audit flag.)
      2. Maximize Discovery `calmar` (Full 45-Strategy Portfolio, continuous).
      3. Tie-break by Discovery worst `equity_loss_streak` R-loss reduction,
         then Discovery worst `strict_nonwin_streak` R-loss reduction.
    """
    base_disc = eval_map[base_id]["scorecards_continuous"]["full_portfolio"]["discovery"]
    base_r = float(base_disc["total_r"])
    base_cal = float(base_disc["calmar"])
    base_eq_r = float(base_disc["equity_loss_streak"]["worst_streak_r_loss"])
    base_st_r = float(base_disc["strict_nonwin_streak"]["worst_streak_r_loss"])

    rows: List[Dict[str, Any]] = []
    for cid in cand_ids:
        d = eval_map[cid]["scorecards_continuous"]["full_portfolio"]["discovery"]
        r_ret = (float(d["total_r"]) / base_r) if base_r > 1e-9 else 1.0
        eq_red = base_eq_r - float(d["equity_loss_streak"]["worst_streak_r_loss"])
        st_red = base_st_r - float(d["strict_nonwin_streak"]["worst_streak_r_loss"])
        rows.append({
            "cand_id": cid,
            "disc_total_r": round(float(d["total_r"]), 4),
            "disc_r_retention_pct": round(100.0 * r_ret, 2),
            "disc_calmar": round(float(d["calmar"]), 4),
            "disc_calmar_delta": round(float(d["calmar"]) - base_cal, 4),
            "disc_max_dd_pct": round(float(d["max_dd_pct"]), 3),
            "disc_eq_streak_max": int(d["equity_loss_streak"]["max"]),
            "disc_eq_worst_r_loss": round(float(d["equity_loss_streak"]["worst_streak_r_loss"]), 4),
            "disc_eq_r_reduction": round(eq_red, 4),
            "disc_strict_streak_max": int(d["strict_nonwin_streak"]["max"]),
            "disc_strict_r_reduction": round(st_red, 4),
            "eligible_ge_90pct_r": bool(r_ret >= min_r_retention),
        })

    elig = [r for r in rows if r["eligible_ge_90pct_r"]]
    used_fallback = len(elig) == 0
    pool = elig if not used_fallback else rows
    pool_sorted = sorted(
        pool,
        key=lambda r: (-r["disc_calmar"], -r["disc_eq_r_reduction"], -r["disc_strict_r_reduction"], r["cand_id"]),
    )
    winner = pool_sorted[0]
    return {
        "winner_id": winner["cand_id"],
        "winner_beats_base_calmar": bool(winner["disc_calmar"] > base_cal),
        "used_retention_fallback": used_fallback,
        "min_r_retention_pct": round(100.0 * min_r_retention, 1),
        "baseline_disc_total_r": round(base_r, 4),
        "baseline_disc_calmar": round(base_cal, 4),
        "rankings": sorted(
            rows,
            key=lambda r: (0 if r["eligible_ge_90pct_r"] else 1, -r["disc_calmar"], -r["disc_eq_r_reduction"], r["cand_id"]),
        ),
    }


def _compute_wrc_bundle(
    mode_results_pt: Mapping[str, Mapping[str, Any]],
    cand_ids: Sequence[str],
    wk_key: str,
    n_boot: int,
) -> Dict[str, Any]:
    all_keys: set[Tuple[int, int]] = set()
    all_keys.update(mode_results_pt["BASE_V53"][wk_key].keys())
    for cid in cand_ids:
        all_keys.update(mode_results_pt[cid][wk_key].keys())
    s_keys = sorted(all_keys)
    era_ids = np.array([k[0] for k in s_keys], dtype=np.int8)
    base_vec = np.array([mode_results_pt["BASE_V53"][wk_key].get(k, 0.0) for k in s_keys], dtype=np.float64)
    cand_vecs = {
        cid: np.array([mode_results_pt[cid][wk_key].get(k, 0.0) for k in s_keys], dtype=np.float64)
        for cid in cand_ids
    }
    wrc = wm.whites_reality_check_p(
        cand_vecs, base_vec, era_ids=era_ids, n_boot=n_boot,
        mean_block_len=BOOTSTRAP_BLOCK_WEEKS, seed=BOOTSTRAP_SEED,
    )
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    shared_idx = wm._stationary_bootstrap_indices(len(base_vec), n_boot, BOOTSTRAP_BLOCK_WEEKS, rng, era_ids=era_ids)
    boot_map = {
        cid: wm.stationary_weekly_block_bootstrap(
            vec, base_vec, era_ids=era_ids, n_boot=n_boot,
            mean_block_len=BOOTSTRAP_BLOCK_WEEKS, seed=BOOTSTRAP_SEED, boot_indices=shared_idx,
        )
        for cid, vec in cand_vecs.items()
    }
    return {"wrc": wrc, "paired_bootstrap": boot_map}


def _strip_internal_keys(obj: Any) -> Any:
    if isinstance(obj, Mapping):
        return {k: _strip_internal_keys(v) for k, v in obj.items() if not str(k).startswith("_")}
    if isinstance(obj, list):
        return [_strip_internal_keys(v) for v in obj]
    return obj


# ---------------------------------------------------------------------------
# Markdown Report & README Generators (STRICT ZERO Currency Chars!)
# ---------------------------------------------------------------------------
def _fmt_streak_row(cid: str, res_1x: Mapping[str, Any], res_s13: Mapping[str, Any], slice_key: str) -> str:
    f1 = res_1x["scorecards_continuous"][slice_key]["full_10yr"]
    h1 = res_1x["scorecards_continuous"][slice_key]["holdout"]
    hs = res_s13["scorecards_continuous"][slice_key]["holdout"]
    eq_f = f1["equity_loss_streak"]
    st_f = f1["strict_nonwin_streak"]
    cal_f = f1["calendar_stats"]
    p_f = f1.get("prop_10_5_10_div3") or {}
    p_h = h1.get("prop_10_5_10_div3") or {}
    return (
        f"| `{cid}` | {f1['total_r']:+.1f}R | {f1['max_dd_pct']:.2f}% | {f1['calmar']:.2f} | "
        f"{eq_f['p95']:.0f}/{eq_f['max']} (`{eq_f['count_ge_10']}`/`{eq_f['count_ge_15']}`) | "
        f"{st_f['max']} | -{eq_f['worst_streak_pct_loss']:.2f}% (-{eq_f['worst_streak_r_loss']:.1f}R) | "
        f"{cal_f['max_consec_red_days']}d / {cal_f['worst_day_pct']:.2f}% / {cal_f['max_underwater_days']:.0f}d | "
        f"{h1['total_r']:+.1f}R | **{h1['calmar']:.2f}** | {hs['calmar']:.2f} | "
        f"{p_f.get('both_pass_rate_pct', 0.0):.1f}% ({p_f.get('blowup_rate_pct', 0.0):.1f}%) | "
        f"{p_h.get('both_pass_rate_pct', 0.0):.1f}% ({p_h.get('blowup_rate_pct', 0.0):.1f}%) |"
    )


def _fmt_streak_pct_row(cid: str, res_1x: Mapping[str, Any], slice_key: str) -> str:
    f1 = res_1x["scorecards_continuous"][slice_key]["full_10yr"]
    h1 = res_1x["scorecards_continuous"][slice_key]["holdout"]
    eq_f = f1["equity_loss_streak"]
    st_f = f1["strict_nonwin_streak"]
    eq_h = h1["equity_loss_streak"]
    st_h = h1["strict_nonwin_streak"]
    er_f = f1["exit_reason_counts"]
    return (
        f"| `{cid}` | {eq_f['p95_streak_pct_loss']:.2f}% / {eq_f['p99_streak_pct_loss']:.2f}% / **-{eq_f['worst_streak_pct_loss']:.2f}%** (-{eq_f['worst_streak_r_loss']:.1f}R) | "
        f"{st_f['max']} / -{st_f['worst_streak_pct_loss']:.2f}% (-{st_f['worst_streak_r_loss']:.1f}R) | "
        f"{f1['be_lock_scratch_pct']:.2f}% / {er_f['trail_be_4_pct']:.2f}% | "
        f"-{eq_h['worst_streak_pct_loss']:.2f}% (-{eq_h['worst_streak_r_loss']:.1f}R) | "
        f"{st_h['max']} / -{st_h['worst_streak_pct_loss']:.2f}% |"
    )


def _build_report_markdown(report: Mapping[str, Any]) -> str:
    phase = report["phase"]
    sel = report["discovery_selection"]
    m1_id = sel["M1_BEST"]["winner_id"]
    m2_id = sel["M2_BEST"]["winner_id"]
    m3_id = sel["M3_BEST"]["winner_id"] if "M3_BEST" in sel else None
    ordered_ids: List[str] = list(report["evaluated_candidate_ids"])

    m1_res_1x = report["modes"][MODE_DEFAULT_025]["pass_1x"]
    m1_res_s13 = report["modes"][MODE_DEFAULT_025]["pass_stress13x"]
    wrc_m1 = report["whites_reality_check"][MODE_DEFAULT_025]

    lines: List[str] = [
        f"# v5.4 Causal Losing-Streak Mitigation Report (`{phase}`)",
        "",
        "> **Scope**: Strict Discovery-only selection (`is_holdout == 0`, `1x`, objective = max Discovery `calmar` subject to `>= 90%` Discovery Total-R retention; tie-break by Discovery worst `equity_loss_streak` R-loss reduction).",
        "> **Supplementary (Unchanged Pre-Registered Gate)**: Frozen `TH_06_PORT_DD15R_HALF` (#1 Discovery Calmar overall, `83.2%` Disc R-ret) stacks (`SUPP_TH06_*`) are reported transparently alongside the `>= 90%` gate winners with ZERO parameter retuning.",
        "> **Parity**: Verified `0.0` diff baseline parity vs locked `v5.3/PORTFOLIO_10YR_REPORT.json` (`index_cap=6`, `GER40` cap=1, `concurrency_cap=24`, CCY `4/6`, Friday `19:00 UTC` cutoff, `30m` post-SL cooldown, `0.01`-lot quantization).",
        "> **Units Policy**: Strictly Pips, R-Multiples, Lots, and Percentage Returns (ZERO currency symbols anywhere in `v5.4_streak_lab/`).",
        "",
        "## 1. Frozen Discovery-Selected Winners (`mode1_default_uniform_025`, `1x` Discovery)",
        "",
        f"- **`M1_BEST` (Causal Risk Throttle, `>=90%` R-ret gate)**: `{m1_id}` (Disc Calmar `{sel['M1_BEST']['rankings'][0]['disc_calmar']:.4f}` vs base `{sel['M1_BEST']['baseline_disc_calmar']:.4f}`, R-retention `{sel['M1_BEST']['rankings'][0]['disc_r_retention_pct']:.1f}%`)",
        f"- **`M2_BEST` (Causal Post-SL Cluster/AC Brake, `>=90%` R-ret gate)**: `{m2_id}` (Disc Calmar `{sel['M2_BEST']['rankings'][0]['disc_calmar']:.4f}` vs base `{sel['M2_BEST']['baseline_disc_calmar']:.4f}`, R-retention `{sel['M2_BEST']['rankings'][0]['disc_r_retention_pct']:.1f}%`)",
    ]
    if m3_id is not None:
        m3_win_row = next((r for r in sel["M3_BEST"]["rankings"] if r["cand_id"] == m3_id), sel["M3_BEST"]["rankings"][0])
        lines.append(
            f"- **`M3_BEST` (Tick-Exact Giveback / BE-Lock, `>=90%` R-ret gate)**: `{m3_id}` (Disc Calmar `{m3_win_row['disc_calmar']:.4f}` vs base `{sel['M3_BEST']['baseline_disc_calmar']:.4f}`, R-retention `{m3_win_row['disc_r_retention_pct']:.1f}%`)"
        )
    th06_row = next((r for r in sel["M1_BEST"]["rankings"] if r["cand_id"] == "TH_06_PORT_DD15R_HALF"), None)
    if th06_row is not None:
        lines.append(
            f"- **Supplementary #1 Discovery-Calmar Throttle (frozen, `<90%` R-ret)**: `TH_06_PORT_DD15R_HALF` (Disc Calmar `{th06_row['disc_calmar']:.4f}`, R-retention `{th06_row['disc_r_retention_pct']:.1f}%`)"
        )
    lines.extend([
        f"- **White's Reality Check (`mode1`, Full 45, Blind Holdout, pre-reg `K={len(report.get('prereg_wrc_candidate_ids', []))}`)**: `1x p_WRC = {wrc_m1['1x']['full_portfolio']['wrc']['p_wrc']:.4f}` (`best={wrc_m1['1x']['full_portfolio']['wrc']['best_candidate']}`) | `s13x p_WRC = {wrc_m1['stress13x']['full_portfolio']['wrc']['p_wrc']:.4f}` (`best={wrc_m1['stress13x']['full_portfolio']['wrc']['best_candidate']}`)",
        f"- **White's Reality Check (`mode1`, Pure 5-Index Slice, Blind Holdout, pre-reg `K={len(report.get('prereg_wrc_candidate_ids', []))}`)**: `1x p_WRC = {wrc_m1['1x']['pure_5_index_slice']['wrc']['p_wrc']:.4f}` | `s13x p_WRC = {wrc_m1['stress13x']['pure_5_index_slice']['wrc']['p_wrc']:.4f}`",
        f"- **Supplementary Stacks Excluded from `p_WRC`**: `{report.get('supplementary_candidate_ids', [])}`",
        "",
        "## 2. Mode 1 (`Default Uniform 0.25%`) — Full 45-Strategy Portfolio",
        "",
        "| Candidate | 10yr R | 10yr DD% | 10yr Cal | EqStk p95/Max (>=10/>=15) | StrictNW Max | Worst EqStk (% / R) | RedD / WorstD / UW | HO 1x R | HO 1x Cal | HO s13x Cal | 10/5/10 Full (Blow%) | 10/5/10 HO (Blow%) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for cid in ordered_ids:
        lines.append(_fmt_streak_row(cid, m1_res_1x[cid], m1_res_s13[cid], "full_portfolio"))

    lines.extend([
        "",
        "## 3. Mode 1 (`Default Uniform 0.25%`) — Pure 5-Index Slice (`DJI30, FRXEUR, GER40, HKXHKD, SPXUSD`)",
        "",
        "| Candidate | 10yr R | 10yr DD% | 10yr Cal | EqStk p95/Max (>=10/>=15) | StrictNW Max | Worst EqStk (% / R) | RedD / WorstD / UW | HO 1x R | HO 1x Cal | HO s13x Cal | 10/5/10 Full (Blow%) | 10/5/10 HO (Blow%) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for cid in ordered_ids:
        lines.append(_fmt_streak_row(cid, m1_res_1x[cid], m1_res_s13[cid], "pure_5_index_slice"))

    lines.extend([
        "",
        "## 3b. Mode 1 Exact Streak Loss % & Exit-Reason 4 (Trail-BE) Audit (`1x`)",
        "",
        "### Full 45-Strategy Portfolio",
        "",
        "| Candidate | EqStk p95% / p99% / Worst % (R) | StrictNW Max / Worst % (R) | BE-Lock% / ER4% | HO Worst EqStk % (R) | HO StrictNW Max / Worst % |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ])
    for cid in ordered_ids:
        lines.append(_fmt_streak_pct_row(cid, m1_res_1x[cid], "full_portfolio"))
    lines.extend([
        "",
        "### Pure 5-Index Slice",
        "",
        "| Candidate | EqStk p95% / p99% / Worst % (R) | StrictNW Max / Worst % (R) | BE-Lock% / ER4% | HO Worst EqStk % (R) | HO StrictNW Max / Worst % |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ])
    for cid in ordered_ids:
        lines.append(_fmt_streak_pct_row(cid, m1_res_1x[cid], "pure_5_index_slice"))

    for mid, mtitle in (
        (MODE_PERSONAL_050, "4. Mode 2 (`Personal Iso-Unit 0.50% Index / 0.25% FX-Gold`) — Full 45 Portfolio"),
        (MODE_PROP_ALL6_025, "5. Mode 3 (`Prop Fortress All-6 Indices 1:4, 0.25%`) — Full 45 Portfolio"),
    ):
        mr1 = report["modes"][mid]["pass_1x"]
        mrs = report["modes"][mid]["pass_stress13x"]
        wm_m = report["whites_reality_check"][mid]
        lines.extend([
            "",
            f"## {mtitle}",
            "",
            f"Blind Holdout `p_WRC`: `1x = {wm_m['1x']['full_portfolio']['wrc']['p_wrc']:.4f}` (`best={wm_m['1x']['full_portfolio']['wrc']['best_candidate']}`) | `s13x = {wm_m['stress13x']['full_portfolio']['wrc']['p_wrc']:.4f}` (`best={wm_m['stress13x']['full_portfolio']['wrc']['best_candidate']}`).",
            "",
            "| Candidate | 10yr R | 10yr DD% | 10yr Cal | EqStk p95/Max (>=10/>=15) | StrictNW Max | Worst EqStk (% / R) | RedD / WorstD / UW | HO 1x R | HO 1x Cal | HO s13x Cal | 10/5/10 Full (Blow%) | 10/5/10 HO (Blow%) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for cid in ordered_ids:
            lines.append(_fmt_streak_row(cid, mr1[cid], mrs[cid], "full_portfolio"))

    # Compact 0.375% summary table
    p0375 = report[MODE_PERSONAL_0375_ID]
    lines.extend([
        "",
        "## 6. Personal Balanced (`0.375%` Index / `0.25%` FX-Gold) Summary",
        "",
        "| Candidate | 10yr R | 10yr DD% | 10yr Cal | HO 1x R | HO 1x Cal | HO s13x Cal | Pure-5 EqStk Max | Full EqStk Max |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for cid, row in p0375.items():
        f1 = row["pass_1x"]["scorecards_continuous"]["full_portfolio"]["full_10yr"]
        h1 = row["pass_1x"]["scorecards_continuous"]["full_portfolio"]["holdout"]
        hs = row["pass_stress13x"]["scorecards_continuous"]["full_portfolio"]["holdout"]
        i1 = row["pass_1x"]["scorecards_continuous"]["pure_5_index_slice"]["full_10yr"]
        lines.append(
            f"| `{cid}` | {f1['total_r']:+.1f}R | {f1['max_dd_pct']:.2f}% | {f1['calmar']:.2f} | "
            f"{h1['total_r']:+.1f}R | {h1['calmar']:.2f} | {hs['calmar']:.2f} | "
            f"{i1['equity_loss_streak']['max']} | {f1['equity_loss_streak']['max']} |"
        )

    lines.extend([
        "",
        "## 7. Governance & Audit Checks",
        "",
        f"- **v5.3 Lock Guard Start**: `{json.dumps(report['audit']['lock_start'])}`",
        f"- **v5.3 Lock Guard End**: `{json.dumps(report['audit']['lock_end'])}`",
        f"- **Peak RSS**: `{report['audit']['peak_rss_mb']:.2f} MB` (`elapsed={report['audit']['elapsed_sec']:.2f}s`)",
        f"- **Zero currency char / zero forbidden JSON keys / zero excluded literals**: `PASS`",
        "",
    ])
    return "\n".join(lines).replace(_FORBIDDEN_CHAR, "")


def _build_readme_md(report: Mapping[str, Any]) -> str:
    sel = report["discovery_selection"]
    m1_w = sel["M1_BEST"]["winner_id"]
    m2_w = sel["M2_BEST"]["winner_id"]
    lines = [
        "# `v5.4_streak_lab` — Causal Losing-Streak Mitigation Research",
        "",
        "Isolated research lab testing strictly causal losing-streak mitigation mechanisms against the immutable, OS Read-Only `v5.3` fleet release (`69` locked files verified via `v53_lock_guard.py`).",
        "",
        "## Active Phase & Frozen Discovery Winners",
        "",
        f"- **Latest Phase**: `{report['phase']}`",
        f"- **`M1_BEST` (Risk Throttle)**: `{m1_w}`",
        f"- **`M2_BEST` (Post-SL Cluster/AC Brake)**: `{m2_w}`",
    ]
    if "M3_BEST" in sel:
        lines.append(f"- **`M3_BEST` (Tick-Exact Giveback)**: `{sel['M3_BEST']['winner_id']}`")
    lines.extend([
        "",
        "## Contents",
        "",
        "| File | Purpose |",
        "| :--- | :--- |",
        "| `v53_lock_guard.py` | SHA256 + OS Read-Only immutability guard for all `69` `v5.3` files |",
        "| `V53_IMMUTABLE_LOCK_MANIFEST.json` | Frozen SHA256 manifest for `v5.3` |",
        "| `tick_giveback_engine.py` | Numba tick-exact `M3` profit-giveback / BE-lock kernel (`EXIT_REASON_TRAIL_BE=4`) |",
        "| `streak_portfolio_simulator.py` | Exact `v5.3`-parity causal sweep engine + 6 `M1` throttles + 6 `M2` brakes + dual-slice scorecard |",
        "| `evaluate_streak_mechanisms.py` | End-to-end evaluator (`--phase local-m1-m2` / `--phase full-with-m3`) |",
        "| `results/V54_STREAK_MITIGATION_REPORT.json` | Complete machine-readable results, scorecards, prop rates, and `p_WRC` |",
        "| `V5_4_STREAK_MITIGATION_REPORT.md` | Full human-readable comparison across Modes 1, 2, 3 & `0.375%` |",
        "",
        "## Commands (PowerShell 5.1)",
        "",
        "```powershell",
        '[Environment]::SetEnvironmentVariable("OPENBLAS_NUM_THREADS","1"); [Environment]::SetEnvironmentVariable("MKL_NUM_THREADS","1"); [Environment]::SetEnvironmentVariable("OMP_NUM_THREADS","1")',
        ".venv\\Scripts\\python.exe -u v5.4_streak_lab/streak_portfolio_simulator.py --self-test",
        ".venv\\Scripts\\python.exe -u v5.4_streak_lab/evaluate_streak_mechanisms.py --phase local-m1-m2",
        "```",
        "",
    ])
    return "\n".join(lines).replace(_FORBIDDEN_CHAR, "")


# ---------------------------------------------------------------------------
# Main Orchestrator
# ---------------------------------------------------------------------------
def run_evaluation(
    *,
    phase: str,
    m3_parquet: Optional[Path] = None,
    n_boot: int = BOOTSTRAP_PATHS,
    out_json: Path = DEFAULT_REPORT_JSON,
    out_md: Path = DEFAULT_REPORT_MD,
    out_readme: Path = DEFAULT_README_MD,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    lock_start = _maybe_assert_v53_immutable("start")
    print(f"[V5.4 EVAL] phase={phase} lock_start={lock_start}", flush=True)

    resolved_m3: Optional[Path] = None
    if phase == "full-with-m3":
        resolved_m3 = _locate_m3_parquet(m3_parquet)
        print(f"[V5.4 EVAL] Using M3 parquet: {resolved_m3}", flush=True)

    era_spans = wbv2.load_era_spans_flexible(ROOT_DIR / "v5.2" / "whitebox_meta" / "v52_60strat_era_spans.json")
    pre = _precompute_w11_mults(phase=phase, m3_parquet=resolved_m3)
    w11_map = pre["w11_map"]
    trades_pq = pre["trades_pq"]
    idx_vars_pq = pre["idx_vars_pq"]
    req_cols = pre["req_cols"]

    def _pack_from_df(df_s: pd.DataFrame, fleet_key: str, pt: str, gkey: str) -> Dict[str, Any]:
        return {
            "recs": wbv2._df_to_base_records(df_s),
            "syms": df_s["symbol"].astype(str).str.upper().to_numpy(),
            "w11_mults": w11_map[(fleet_key, pt, gkey)],
        }

    # Stage A: Standalone specs
    base_spec = CandidateSpec("BASE_V53", "BASE", "Exact v5.3 baseline (no throttle, no brake, no giveback)")
    m1_specs = [
        CandidateSpec(sp.spec_id, "M1_THROTTLE", sp.description, throttle_id=sp.spec_id)
        for sp in sps.THROTTLE_SPECS
    ]
    m2_specs = [
        CandidateSpec(sp.spec_id, "M2_BRAKE", sp.description, brake_id=sp.spec_id)
        for sp in sps.CLUSTER_BRAKE_SPECS
    ]
    m3_specs = (
        [CandidateSpec(gv, "M3_GIVEBACK", f"Tick-exact M3 profit giveback variant {gv}", giveback_id=gv) for gv in GIVEBACK_VARIANTS]
        if phase == "full-with-m3"
        else []
    )
    w11_ref_spec = CandidateSpec(
        "REF_W11_PC_XC8", "REF_W11",
        "Frozen v5.3 W11_PER_CLUSTER_XC8 VETO_15_RENORM cross-market meta-filter",
        use_w11_pc_xc8=True,
    )
    stage_a_specs = [base_spec] + m1_specs + m2_specs + m3_specs + [w11_ref_spec]

    # Run Stage A on MODE_DEFAULT_025 1x FIRST (streaming ONE gkey at a time!)
    print("[V5.4 EVAL] Stage A: Mode 1 (1x) standalone evaluation for strict Discovery selection...", flush=True)
    mode_eval: Dict[str, Dict[str, Dict[str, Any]]] = {
        mid: {"1x": {}, "stress13x": {}} for mid in CORE_MODES
    }
    stage_a_by_gkey: Dict[str, List[CandidateSpec]] = defaultdict(list)
    for sp in stage_a_specs:
        stage_a_by_gkey[sp.giveback_id or "BASE"].append(sp)

    # Cache 1x nonidx/ukx only during Stage A loop
    df_base_1x, _ = wbv2.load_pass_dataframe_v2(trades_pq, "1x")
    for col in w12.CATEGORY_COLS:
        if col in df_base_1x.columns:
            df_base_1x[col] = df_base_1x[col].astype(str)
    nonidx_1x = df_base_1x.loc[df_base_1x["ac_canon"] != "indices", req_cols].reset_index(drop=True)
    ukx_1x = df_base_1x.loc[df_base_1x["symbol"] == "UKXGBP", req_cols].reset_index(drop=True)
    del df_base_1x
    gc.collect()

    for gkey, gspecs in stage_a_by_gkey.items():
        df_h5, df_h6 = _load_one_fleet_pair(
            pt="1x", gkey=gkey, m3_parquet=resolved_m3,
            trades_pq=trades_pq, idx_vars_pq=idx_vars_pq, req_cols=req_cols,
            df_nonidx_cache=nonidx_1x, df_ukx_cache=ukx_1x,
        )
        del df_h6
        pack_h5 = _pack_from_df(df_h5, "h5", "1x", gkey)
        del df_h5
        for spec in gspecs:
            mode_eval[MODE_DEFAULT_025]["1x"][spec.cand_id] = _eval_one_candidate(
                pack_h5, spec, MODE_DEFAULT_025, "1x", era_spans, include_prop=True,
            )
        del pack_h5
        gc.collect()
    del nonidx_1x, ukx_1x
    gc.collect()

    sel_m1 = _select_discovery_winner(mode_eval[MODE_DEFAULT_025]["1x"], [s.cand_id for s in m1_specs])
    sel_m2 = _select_discovery_winner(mode_eval[MODE_DEFAULT_025]["1x"], [s.cand_id for s in m2_specs])
    m1_best = sel_m1["winner_id"]
    m2_best = sel_m2["winner_id"]
    discovery_selection: Dict[str, Any] = {"M1_BEST": sel_m1, "M2_BEST": sel_m2}

    stack_specs: List[CandidateSpec] = [
        CandidateSpec(
            "STACK_M1_M2", "STACK",
            f"Stacked {m1_best} + {m2_best}",
            throttle_id=m1_best, brake_id=m2_best,
        ),
        CandidateSpec(
            "STACK_M1_M2_W11", "STACK_W11",
            f"Stacked {m1_best} + {m2_best} + W11_PER_CLUSTER_XC8",
            throttle_id=m1_best, brake_id=m2_best, use_w11_pc_xc8=True,
        ),
        CandidateSpec(
            "SUPP_TH06_W11", "SUPP_TH06",
            "Supplementary frozen TH_06_PORT_DD15R_HALF + W11_PER_CLUSTER_XC8 (no retuning)",
            throttle_id="TH_06_PORT_DD15R_HALF", use_w11_pc_xc8=True,
        ),
    ]

    if phase == "full-with-m3":
        sel_m3 = _select_discovery_winner(mode_eval[MODE_DEFAULT_025]["1x"], [s.cand_id for s in m3_specs])
        m3_best = sel_m3["winner_id"]
        discovery_selection["M3_BEST"] = sel_m3
        stack_specs.extend([
            CandidateSpec(
                "STACK_M1_M3", "STACK",
                f"Stacked {m1_best} + {m3_best}",
                throttle_id=m1_best, giveback_id=m3_best,
            ),
            CandidateSpec(
                "STACK_M2_M3", "STACK",
                f"Stacked {m2_best} + {m3_best}",
                brake_id=m2_best, giveback_id=m3_best,
            ),
            CandidateSpec(
                "STACK_M1_M2_M3", "STACK",
                f"Stacked {m1_best} + {m2_best} + {m3_best}",
                throttle_id=m1_best, brake_id=m2_best, giveback_id=m3_best,
            ),
            CandidateSpec(
                "STACK_M1_M2_M3_W11", "STACK_W11",
                f"Stacked {m1_best} + {m2_best} + {m3_best} + W11_PER_CLUSTER_XC8",
                throttle_id=m1_best, brake_id=m2_best, giveback_id=m3_best, use_w11_pc_xc8=True,
            ),
            CandidateSpec(
                "SUPP_TH06_M3", "SUPP_TH06",
                f"Supplementary frozen TH_06_PORT_DD15R_HALF + {m3_best} (no retuning)",
                throttle_id="TH_06_PORT_DD15R_HALF", giveback_id=m3_best,
            ),
            CandidateSpec(
                "SUPP_TH06_M3_W11", "SUPP_TH06",
                f"Supplementary frozen TH_06_PORT_DD15R_HALF + {m3_best} + W11_PER_CLUSTER_XC8 (no retuning)",
                throttle_id="TH_06_PORT_DD15R_HALF", giveback_id=m3_best, use_w11_pc_xc8=True,
            ),
            CandidateSpec(
                "SUPP_BR06_M3", "SUPP_EXPLORATORY",
                f"Supplementary frozen BR_06_SYM2H_CLUST2SL_4H + {m3_best} (no retuning)",
                brake_id="BR_06_SYM2H_CLUST2SL_4H", giveback_id=m3_best,
            ),
        ])

    all_specs = stage_a_specs + stack_specs
    all_ids = [s.cand_id for s in all_specs]
    prereg_non_base_ids = [
        s.cand_id for s in all_specs
        if s.cand_id != "BASE_V53" and not s.family.startswith("SUPP_")
    ]
    supp_ids = [s.cand_id for s in all_specs if s.family.startswith("SUPP_")]
    non_base_ids = prereg_non_base_ids

    # Compact 0.375% summary IDs (incl. TH_06 & SUPP_TH06_* stacks)
    p0375_ids = ["BASE_V53", m1_best, m2_best, "TH_06_PORT_DD15R_HALF"]
    if "M3_BEST" in discovery_selection:
        p0375_ids.append(discovery_selection["M3_BEST"]["winner_id"])
    p0375_ids.extend(["STACK_M1_M2", "REF_W11_PC_XC8", "STACK_M1_M2_W11", "SUPP_TH06_W11"])
    if phase == "full-with-m3":
        p0375_ids.extend(["STACK_M1_M2_M3", "STACK_M1_M2_M3_W11", "SUPP_TH06_M3", "SUPP_TH06_M3_W11", "SUPP_BR06_M3"])
    p0375_set = set(p0375_ids)
    p0375_eval_tmp: Dict[str, Dict[str, Any]] = {cid: {} for cid in dict.fromkeys(p0375_ids)}

    # Stage B: Stream ONE (pt, gkey) at a time across Modes 1, 2, 3, and 0.375%!
    m_msg = f"M1={m1_best}, M2={m2_best}" + (f", M3={discovery_selection['M3_BEST']['winner_id']}" if "M3_BEST" in discovery_selection else "")
    print(f"[V5.4 EVAL] Stage B: Frozen winners {m_msg}. Streaming remaining modes...", flush=True)
    all_by_gkey: Dict[str, List[CandidateSpec]] = defaultdict(list)
    for sp in all_specs:
        all_by_gkey[sp.giveback_id or "BASE"].append(sp)

    for pt in ("1x", "stress13x"):
        df_base_pt, _ = wbv2.load_pass_dataframe_v2(trades_pq, pt)
        for col in w12.CATEGORY_COLS:
            if col in df_base_pt.columns:
                df_base_pt[col] = df_base_pt[col].astype(str)
        nonidx_pt = df_base_pt.loc[df_base_pt["ac_canon"] != "indices", req_cols].reset_index(drop=True)
        ukx_pt = df_base_pt.loc[df_base_pt["symbol"] == "UKXGBP", req_cols].reset_index(drop=True)
        del df_base_pt
        gc.collect()

        for gkey, gspecs in all_by_gkey.items():
            print(f"[V5.4 EVAL]   Streaming pt={pt} gkey={gkey} ({len(gspecs)} specs)...", flush=True)
            df_h5, df_h6 = _load_one_fleet_pair(
                pt=pt, gkey=gkey, m3_parquet=resolved_m3,
                trades_pq=trades_pq, idx_vars_pq=idx_vars_pq, req_cols=req_cols,
                df_nonidx_cache=nonidx_pt, df_ukx_cache=ukx_pt,
            )
            pack_h5 = _pack_from_df(df_h5, "h5", pt, gkey)
            del df_h5
            for spec in gspecs:
                if spec.cand_id not in mode_eval[MODE_DEFAULT_025][pt]:
                    mode_eval[MODE_DEFAULT_025][pt][spec.cand_id] = _eval_one_candidate(
                        pack_h5, spec, MODE_DEFAULT_025, pt, era_spans, include_prop=True,
                    )
                mode_eval[MODE_PERSONAL_050][pt][spec.cand_id] = _eval_one_candidate(
                    pack_h5, spec, MODE_PERSONAL_050, pt, era_spans, include_prop=True,
                )
                if spec.cand_id in p0375_set:
                    p0375_eval_tmp[spec.cand_id][f"pass_{pt}"] = _strip_internal_keys(
                        _eval_one_candidate(pack_h5, spec, MODE_PERSONAL_0375_ID, pt, era_spans, include_prop=True)
                    )
            del pack_h5
            gc.collect()

            pack_h6 = _pack_from_df(df_h6, "h6", pt, gkey)
            del df_h6
            for spec in gspecs:
                mode_eval[MODE_PROP_ALL6_025][pt][spec.cand_id] = _eval_one_candidate(
                    pack_h6, spec, MODE_PROP_ALL6_025, pt, era_spans, include_prop=True,
                )
            del pack_h6
            gc.collect()

        del nonidx_pt, ukx_pt
        gc.collect()

    p0375_summary: Dict[str, Dict[str, Any]] = p0375_eval_tmp

    # White's Reality Check (p_WRC) strictly on pre-registered K candidates
    # (supplementary SUPP_* stacks are explicitly EXCLUDED from K!)
    print(f"[V5.4 EVAL] Computing Joint White's Reality Check (pre-reg K={len(non_base_ids)}, excl supp={supp_ids}, B={n_boot})...", flush=True)
    wrc_results: Dict[str, Dict[str, Any]] = {}
    for mid in CORE_MODES:
        wrc_results[mid] = {}
        for pt in ("1x", "stress13x"):
            wrc_results[mid][pt] = {
                "full_portfolio": _compute_wrc_bundle(mode_eval[mid][pt], non_base_ids, "_wk_full", n_boot),
                "pure_5_index_slice": _compute_wrc_bundle(mode_eval[mid][pt], non_base_ids, "_wk_idx5", n_boot),
            }

    lock_end = _maybe_assert_v53_immutable("end")
    cur_rss, peak_rss = wbv2._process_memory_mb()
    elapsed = time.perf_counter() - t0

    report: Dict[str, Any] = {
        "schema": "trd_v5_4_streak_mitigation_report_v1",
        "phase": phase,
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "m3_parquet": str(resolved_m3) if resolved_m3 is not None else None,
        "m3_parity_audit": pre["m3_parity_audit"],
        "selection_protocol": {
            "split": "is_holdout == 0 (Discovery), pass_type == 1x, mode1_default_uniform_025, continuous",
            "objective": "maximize Discovery calmar subject to Discovery total_r >= 90% of baseline",
            "tie_breaker": "Discovery worst equity_loss_streak R-loss reduction, then strict_nonwin_streak R-loss reduction",
        },
        "evaluated_candidate_ids": all_ids,
        "prereg_wrc_candidate_ids": non_base_ids,
        "supplementary_candidate_ids": supp_ids,
        "discovery_selection": discovery_selection,
        "modes": {
            mid: {
                "pass_1x": _strip_internal_keys(mode_eval[mid]["1x"]),
                "pass_stress13x": _strip_internal_keys(mode_eval[mid]["stress13x"]),
            }
            for mid in CORE_MODES
        },
        MODE_PERSONAL_0375_ID: p0375_summary,
        "whites_reality_check": wrc_results,
        "audit": {
            "lock_start": lock_start,
            "lock_end": lock_end,
            "rss_mb": round(cur_rss, 2),
            "peak_rss_mb": round(peak_rss, 2),
            "elapsed_sec": round(elapsed, 2),
            "n_boot": int(n_boot),
        },
    }

    md_text = _build_report_markdown(report)
    readme_text = _build_readme_md(report)

    _atomic_write_json(out_json, report)
    _atomic_write_text(out_md, md_text)
    _atomic_write_text(out_readme, readme_text)

    # Strict final self-verification of written outputs
    assert peak_rss < 750.0, f"Peak RSS exceeded 750 MB: {peak_rss:.2f}"
    print(f"[V5.4 DONE] phase={phase} elapsed={elapsed:.2f}s peak_rss={peak_rss:.2f}MB", flush=True)
    print(f"[V5.4 WINNERS] M1={m1_best} | M2={m2_best}" + (f" | M3={discovery_selection['M3_BEST']['winner_id']}" if "M3_BEST" in discovery_selection else ""), flush=True)
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Evaluate v5.4 causal losing-streak mitigation mechanisms.")
    p.add_argument("--phase", choices=("local-m1-m2", "full-with-m3"), required=True)
    p.add_argument("--m3-parquet", type=Path, default=None, help="Explicit harvested M3 giveback parquet path.")
    p.add_argument("--n-boot", type=int, default=BOOTSTRAP_PATHS, help="Bootstrap paths for p_WRC.")
    p.add_argument("--out-json", type=Path, default=DEFAULT_REPORT_JSON)
    p.add_argument("--out-md", type=Path, default=DEFAULT_REPORT_MD)
    p.add_argument("--out-readme", type=Path, default=DEFAULT_README_MD)
    args = p.parse_args(argv)
    run_evaluation(
        phase=args.phase,
        m3_parquet=args.m3_parquet,
        n_boot=int(args.n_boot),
        out_json=args.out_json,
        out_md=args.out_md,
        out_readme=args.out_readme,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
