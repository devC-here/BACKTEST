#!/usr/bin/env python3
"""
v5.3 Production Deployment Config, Manifests, 10-Yr Report & Handoff Builder
(`scripts/build_v53_deployment_handoff.py`)
=============================================================================
Builds and verifies the 6 canonical `v5.3` deployment artifacts strictly from
verified local Wave 10 v2 / Wave 11 / Wave 12 trade datasets and manifests
(zero approximations, zero hand-typed estimates, zero Kaggle dispatches):

  1. `v5.3/deployed_config.json`
  2. `v5.3/DEPLOYED_FLEET_MANIFEST.json`
  3. `v5.3/FLEET_MANIFEST.json`
  4. `v5.3/PORTFOLIO_10YR_REPORT.json`
  5. `v5.3/V5_3_DEPLOYMENT_HANDOFF.md`
  6. `v5.3/README.md`

Governance & Strict Contracts:
  - ZERO bare currency symbols anywhere across all 6 emitted files.
  - ZERO dictionary keys containing currency/unit tokens (bare currency char,
    `usd`, `dollar`, case-insensitive) anywhere in any emitted JSON tree (`drop_forbidden_keys=False`).
  - Symbol names are NEVER used as JSON dictionary keys: all per-symbol
    collections (`per_symbol_counts`, `index_sl_policy`,
    `broker_symbol_presets[].mappings`, per-symbol breakdowns) are stored as
    lists of objects `[{"symbol": sym, ...}]`, preserving all 15 active symbols.
  - Dynamic excluded-symbol lockout construction via `_excluded_symbol_tokens()`
    with ZERO literal excluded-symbol tokens in source code.
  - Memory-lean execution (`< 750 MB` peak RSS): streams Index SL variants via
    PyArrow predicate pushdown and frees the M15 panel context immediately after
    evaluating the stacked cross-market profile.

Usage (PowerShell 5.1, single-thread BLAS/OMP):
  [Environment]::SetEnvironmentVariable("OPENBLAS_NUM_THREADS","1"); [Environment]::SetEnvironmentVariable("MKL_NUM_THREADS","1"); [Environment]::SetEnvironmentVariable("OMP_NUM_THREADS","1")
  .venv\\Scripts\\python.exe -u scripts/build_v53_deployment_handoff.py
  .venv\\Scripts\\python.exe -u scripts/build_v53_deployment_handoff.py --verify-only
"""
from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import ast
import bisect
from collections import Counter, defaultdict
from collections.abc import Mapping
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
from scipy.special import expit

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts import evaluate_v52_indices_half_sl as w12  # noqa: E402
from scripts import evaluate_v52_whitebox_meta_v2 as wbv2  # noqa: E402
from scripts import simulate_v51_deployed_portfolio as sim_mod  # noqa: E402
from ta_edge_sop import cross_market_patterns as cmp  # noqa: E402

# ---------------------------------------------------------------------------
# Constants & Canonical v5.3 Policy
# ---------------------------------------------------------------------------
ASSET_CLASS_ORDER: Tuple[str, ...] = ("forex", "metal", "index", "stock")
FIVE_1TO4_INDICES: Tuple[str, ...] = ("DJI30", "FRXEUR", "GER40", "HKXHKD", "SPXUSD")
ALL_6_INDICES: Tuple[str, ...] = ("DJI30", "FRXEUR", "GER40", "HKXHKD", "SPXUSD", "UKXGBP")
ACTIVE_SYMBOLS_15: Tuple[str, ...] = (
    "AUDJPY", "AUDUSD", "DJI30", "EURJPY", "EURUSD",
    "FRXEUR", "GBPJPY", "GBPUSD", "GER40", "HKXHKD",
    "SPXUSD", "UKXGBP", "USDCAD", "USDCHF", "XAUUSD",
)

DEFAULT_CONCURRENCY_CAP: int = 24
DEFAULT_LOT_DIVISOR: float = 3.0
DEFAULT_RISK_PCT_PER_R: float = 0.25
DEFAULT_PER_SYMBOL_CAP: int = 2
DEFAULT_PER_SYMBOL_CAP_OVERRIDES: Dict[str, int] = {"GER40": 1}
DEFAULT_ASSET_CLASS_CAPS: Dict[str, int] = {
    "forex": 20,
    "stock": 6,
    "index": 6,
    "metal": 3,
}
ACCOUNT_BASIS_UNITS: float = 10000.0
LOT_BASIS: float = 0.2
PROP_REF_EQUITY: float = 30000.0

PROFILE_IDS_ORDER: Tuple[str, ...] = (
    "v53_nonov_5idx14_ger40cap1_025pct",
    "v53_all60_5idx14_ger40cap1_025pct",
    "v53_prop_all6idx14_ger40cap1_025pct",
    "v53_personal_idx0375pct_fx025pct",
    "v53_personal_idx050pct_fx025pct",
    "v53_stacked_5idx14_xc8_renorm_025pct",
)
BASELINE_PROFILE_ID: str = "v52_baseline_nonov_100sl_ger40cap1_025pct"
SUPPLEMENT_W12_STACK_ID: str = "v53_supp_w12_sl050_pc_xc8_renorm_025pct"

FORBIDDEN_KEY_TOKENS: Tuple[str, ...] = (chr(36), "usd", "dollar")


def _excluded_symbol_tokens() -> Tuple[str, ...]:
    """Dynamically delegates to `cross_market_patterns._excluded_symbol_tokens()`."""
    return tuple(str(t).strip().upper() for t in cmp._excluded_symbol_tokens())


def _v51_lockout_symbols() -> List[str]:
    """Matches the 3 permanently locked-out symbols in `v5.1/deployed_config.json` dynamically."""
    all_toks = _excluded_symbol_tokens()
    # First 3 entries of cmp._excluded_symbol_tokens() are the v5.1 lockout trio
    return list(all_toks[:3])


def _assert_no_excluded_in_active_symbols(symbols: Sequence[str], context: str) -> None:
    excl = set(_excluded_symbol_tokens())
    for sym in symbols:
        su = str(sym).strip().upper().split(".", 1)[0]
        if su in excl:
            raise AssertionError(f"Permanently excluded symbol {su!r} found in {context}")


# ---------------------------------------------------------------------------
# Strict Zero-Dollar & Zero-Forbidden-Key Helpers
# ---------------------------------------------------------------------------
def is_forbidden_key(key: Any) -> bool:
    kl = str(key).strip().lower()
    return any(tok in kl for tok in FORBIDDEN_KEY_TOKENS)


def sanitize_zero_dollar_tree(obj: Any, *, drop_forbidden_keys: bool = True) -> Any:
    """
    Recursively normalizes floats/Paths, strips bare currency characters from
    string values, and drops or rejects dictionary keys containing forbidden tokens.
    """
    if isinstance(obj, Mapping):
        out: Dict[str, Any] = {}
        for k, v in obj.items():
            if is_forbidden_key(k):
                if drop_forbidden_keys:
                    continue
                raise AssertionError(f"Forbidden key detected: {k!r}")
            out[str(k)] = sanitize_zero_dollar_tree(v, drop_forbidden_keys=drop_forbidden_keys)
        return out
    if isinstance(obj, (list, tuple)):
        return [sanitize_zero_dollar_tree(v, drop_forbidden_keys=drop_forbidden_keys) for v in obj]
    if isinstance(obj, str):
        return obj.replace(chr(36), "") if chr(36) in obj else obj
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
        return str(obj).replace(chr(36), "")
    return obj


def assert_zero_dollar_tree(obj: Any, ctx: str = "root") -> None:
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            if is_forbidden_key(k):
                raise AssertionError(f"Forbidden key {k!r} at {ctx}")
            assert_zero_dollar_tree(v, f"{ctx}.{k}")
    elif isinstance(obj, (list, tuple)):
        for idx, item in enumerate(obj):
            assert_zero_dollar_tree(item, f"{ctx}[{idx}]")
    elif isinstance(obj, str) and chr(36) in obj:
        raise AssertionError(f"Forbidden currency char in string at {ctx}: {obj[:80]!r}")


def _assert_no_nonfinite_json(text: str, label: str) -> None:
    def _reject(tok: str) -> Any:
        raise AssertionError(f"Non-finite JSON constant {tok!r} in {label}")
    json.loads(text, parse_constant=_reject)


def _atomic_write_text(path: Path, text: str) -> None:
    if chr(36) in text:
        raise AssertionError(f"Forbidden currency char detected before writing {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}.{threading.get_ident()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _atomic_write_json(path: Path, payload: Any) -> None:
    clean = sanitize_zero_dollar_tree(payload, drop_forbidden_keys=False)
    assert_zero_dollar_tree(clean, path.name)
    text = json.dumps(clean, indent=2, allow_nan=False)
    if chr(36) in text:
        raise AssertionError(f"Forbidden currency char in serialized {path}")
    _assert_no_nonfinite_json(text, path.name)
    _atomic_write_text(path, text)


def _read_json_required(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Required input file not found: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return data


def _extract_symbol_values(obj: Any) -> set[str]:
    found: set[str] = set()
    if isinstance(obj, Mapping):
        if "symbol" in obj and isinstance(obj["symbol"], str):
            found.add(obj["symbol"].strip().upper())
        for v in obj.values():
            found.update(_extract_symbol_values(v))
    elif isinstance(obj, list):
        for item in obj:
            found.update(_extract_symbol_values(item))
    return found


# ---------------------------------------------------------------------------
# Timestamp Overlap & AST Metadata Helpers
# ---------------------------------------------------------------------------
def _sym_ts_overlap_pct(ts_a: Sequence[int], ts_b: Sequence[int], tol_ms: int = 15 * 60_000) -> float:
    if not ts_a or not ts_b:
        return 0.0
    a = sorted(int(x) for x in ts_a)
    b = sorted(int(x) for x in ts_b)
    small, large = (a, b) if len(a) <= len(b) else (b, a)
    n_large = len(large)
    matched = 0
    for val in small:
        pos = bisect.bisect_left(large, val)
        best = tol_ms + 1
        if pos < n_large:
            best = min(best, abs(large[pos] - val))
        if pos > 0:
            best = min(best, abs(large[pos - 1] - val))
        if best <= tol_ms:
            matched += 1
    return 100.0 * float(matched) / float(len(small))


def _find_strategy_record_in_json(obj: Any, sid: str) -> Optional[Dict[str, Any]]:
    if isinstance(obj, Mapping):
        if (
            obj.get("strategy_id") == sid
            or obj.get("candidate_id") == sid
            or obj.get("name") == sid
        ):
            return dict(obj)
        for v in obj.values():
            hit = _find_strategy_record_in_json(v, sid)
            if hit is not None:
                return hit
    elif isinstance(obj, list):
        for item in obj:
            hit = _find_strategy_record_in_json(item, sid)
            if hit is not None:
                return hit
    return None


def _extract_py_strategy_attrs(py_path: Path) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    if not py_path.is_file():
        return out
    tree = ast.parse(py_path.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id in ("COMPONENTS", "PARAMS", "PARAM_GRID"):
                    try:
                        out[t.id] = ast.literal_eval(node.value)
                    except Exception:
                        pass
        elif isinstance(node, ast.ClassDef):
            for item in node.body:
                if isinstance(item, ast.Assign):
                    for t in item.targets:
                        if isinstance(t, ast.Name) and t.id in (
                            "sizing_mode", "min_lot", "max_lot", "fixed_lot",
                            "sl_multiplier", "rr_profile", "default_risk_pct", "risk_weight_mult",
                        ):
                            try:
                                out[t.id] = ast.literal_eval(item.value)
                            except Exception:
                                pass
    return out


def _strip_params_strict(raw_params: Any) -> Any:
    return sanitize_zero_dollar_tree(raw_params, drop_forbidden_keys=True)


# ---------------------------------------------------------------------------
# Frozen RWLOG Bundle Scoring (Matches Wave 11 / Wave 12 Formula Contract)
# ---------------------------------------------------------------------------
def _score_frozen_rwlog_bundle(df_sub: pd.DataFrame, bundle_dict: Mapping[str, Any]) -> np.ndarray:
    """
    Scores a frozen `V2_M1_RWLOG` bundle exported in `CROSS_MARKET_VETO_RULES.json`
    or `INDICES_HALF_SL_FORMULAS.json` with exact preprocessor replication:
      median impute -> p01/p99 clip -> optional missing indicator -> standardize ->
      sigmoid(intercept_std + Xt @ weights_std) - p_bar_weighted.
    """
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
        med = float(fs["median"])
        p01 = float(fs["p01"])
        p99 = float(fs["p99"])
        mu = float(fs["mean"])
        sd = float(fs["std"])
        filled = np.where(is_nan, med, raw)
        clipped = np.clip(filled, p01, p99)
        z = (clipped - mu) / sd if sd > 1e-12 else np.zeros(n, dtype=np.float64)
        logit += float(weights_std.get(fname, 0.0)) * z
        if bool(fs.get("has_missing_indicator", False)):
            m_col = f"{fname}_missing"
            w_m = float(weights_std.get(m_col, 0.0))
            if w_m != 0.0:
                logit += w_m * is_nan.astype(np.float64)

    p_win = expit(np.clip(logit, -30.0, 30.0))
    return p_win - p_bar


def _apply_frozen_per_cluster_policy(
    df_all: pd.DataFrame,
    pc_dict: Mapping[str, Any],
    policy_id: str = "VETO_15_RENORM",
) -> np.ndarray:
    mults = np.ones(len(df_all), dtype=np.float64)
    if df_all.empty:
        return mults
    syms = df_all["symbol"].astype(str).str.strip().str.upper().to_numpy()
    for gname, gsyms in cmp.MACRO_GROUPS.items():
        if gname not in pc_dict:
            continue
        entry = pc_dict[gname]
        pol = (entry.get("policies") or {}).get(policy_id)
        if not pol:
            continue
        pos = np.flatnonzero(np.isin(syms, gsyms))
        if len(pos) == 0:
            continue
        scores = _score_frozen_rwlog_bundle(df_all.iloc[pos], entry["bundle"])
        thr = float(pol["q_threshold"])
        if policy_id == "VETO_15_RENORM":
            scale = float(pol["renorm_scale"])
            mults[pos] = np.where(scores >= thr, scale, 0.0)
        else:
            mults[pos] = np.where(scores >= thr, 1.0, 0.0)
    return mults


# ---------------------------------------------------------------------------
# Broker Symbol Presets (Stored Strictly as Lists of Objects!)
# ---------------------------------------------------------------------------
def build_broker_symbol_presets() -> List[Dict[str, Any]]:
    deriv_map = [
        {"symbol": "AUDJPY", "broker_symbol": "AUDJPY.0"},
        {"symbol": "AUDUSD", "broker_symbol": "AUDUSD.0"},
        {"symbol": "DJI30", "broker_symbol": "Wall Street 30.0"},
        {"symbol": "EURJPY", "broker_symbol": "EURJPY.0"},
        {"symbol": "EURUSD", "broker_symbol": "EURUSD.0"},
        {"symbol": "FRXEUR", "broker_symbol": "France 40.0"},
        {"symbol": "GBPJPY", "broker_symbol": "GBPJPY.0"},
        {"symbol": "GBPUSD", "broker_symbol": "GBPUSD.0"},
        {"symbol": "GER40", "broker_symbol": "Germany 40.0"},
        {"symbol": "HKXHKD", "broker_symbol": "Hong Kong 50.0"},
        {"symbol": "SPXUSD", "broker_symbol": "US SP 500.0"},
        {"symbol": "UKXGBP", "broker_symbol": "UK 100.0"},
        {"symbol": "USDCAD", "broker_symbol": "USDCAD.0"},
        {"symbol": "USDCHF", "broker_symbol": "USDCHF.0"},
        {"symbol": "XAUUSD", "broker_symbol": "XAUUSD.0"},
    ]
    ftmo_map = [
        {"symbol": "AUDJPY", "broker_symbol": "AUDJPY"},
        {"symbol": "AUDUSD", "broker_symbol": "AUDUSD"},
        {"symbol": "DJI30", "broker_symbol": "US30.cash"},
        {"symbol": "EURJPY", "broker_symbol": "EURJPY"},
        {"symbol": "EURUSD", "broker_symbol": "EURUSD"},
        {"symbol": "FRXEUR", "broker_symbol": "FRA40.cash"},
        {"symbol": "GBPJPY", "broker_symbol": "GBPJPY"},
        {"symbol": "GBPUSD", "broker_symbol": "GBPUSD"},
        {"symbol": "GER40", "broker_symbol": "GER40.cash"},
        {"symbol": "HKXHKD", "broker_symbol": "HK50.cash"},
        {"symbol": "SPXUSD", "broker_symbol": "US500.cash"},
        {"symbol": "UKXGBP", "broker_symbol": "UK100.cash"},
        {"symbol": "USDCAD", "broker_symbol": "USDCAD"},
        {"symbol": "USDCHF", "broker_symbol": "USDCHF"},
        {"symbol": "XAUUSD", "broker_symbol": "XAUUSD"},
    ]
    the5ers_map = [
        {"symbol": "AUDJPY", "broker_symbol": "AUDJPY"},
        {"symbol": "AUDUSD", "broker_symbol": "AUDUSD"},
        {"symbol": "DJI30", "broker_symbol": "WS30"},
        {"symbol": "EURJPY", "broker_symbol": "EURJPY"},
        {"symbol": "EURUSD", "broker_symbol": "EURUSD"},
        {"symbol": "FRXEUR", "broker_symbol": "FRA40"},
        {"symbol": "GBPJPY", "broker_symbol": "GBPJPY"},
        {"symbol": "GBPUSD", "broker_symbol": "GBPUSD"},
        {"symbol": "GER40", "broker_symbol": "GER40"},
        {"symbol": "HKXHKD", "broker_symbol": "HK50"},
        {"symbol": "SPXUSD", "broker_symbol": "SPX500"},
        {"symbol": "UKXGBP", "broker_symbol": "UK100"},
        {"symbol": "USDCAD", "broker_symbol": "USDCAD"},
        {"symbol": "USDCHF", "broker_symbol": "USDCHF"},
        {"symbol": "XAUUSD", "broker_symbol": "XAUUSD"},
    ]
    canonical_map = [{"symbol": s, "broker_symbol": s} for s in ACTIVE_SYMBOLS_15]
    return [
        {"broker_id": "deriv_mt5", "description": "Deriv MT5 live/demo suffix .0 naming", "mappings": deriv_map},
        {"broker_id": "ftmo_mt5", "description": "FTMO MT5 cash-index naming", "mappings": ftmo_map},
        {"broker_id": "the5ers_mt5", "description": "The5ers MT5 index naming", "mappings": the5ers_map},
        {"broker_id": "canonical_raw", "description": "Canonical Dukascopy / research symbol naming", "mappings": canonical_map},
    ]


# ---------------------------------------------------------------------------
# Per-Strategy Exact 10.73yr & Dual-Era Holdout Metric Computation
# ---------------------------------------------------------------------------
def _compute_r_slice_stats(r_arr: np.ndarray, years: float) -> Dict[str, Any]:
    n = int(len(r_arr))
    if n == 0:
        return {
            "trades": 0,
            "win_rate_pct": 0.0,
            "total_r": 0.0,
            "ann_r": 0.0,
            "exp_r": 0.0,
            "pf_r": 0.0,
            "max_dd_r": 0.0,
            "calmar_r": 0.0,
            "trades_per_yr": 0.0,
        }
    wins = r_arr[r_arr > 0.0]
    losses = r_arr[r_arr < 0.0]
    pos_sum = float(np.sum(wins)) if len(wins) else 0.0
    neg_sum = abs(float(np.sum(losses))) if len(losses) else 0.0
    tot_r = float(np.sum(r_arr))
    wr = 100.0 * float(len(wins)) / float(n)
    pf = (pos_sum / neg_sum) if neg_sum > 1e-12 else (99.99 if pos_sum > 0.0 else 0.0)
    cum = 0.0
    peak = 0.0
    max_dd = 0.0
    for rv in r_arr:
        cum += float(rv)
        if cum > peak:
            peak = cum
        dd = peak - cum
        if dd > max_dd:
            max_dd = dd
    yr_safe = max(float(years), 1e-6)
    ann_r = tot_r / yr_safe
    cal = (ann_r / max_dd) if max_dd > 1e-12 else (99.99 if ann_r > 0.0 else 0.0)
    return {
        "trades": n,
        "win_rate_pct": round(wr, 2),
        "total_r": round(tot_r, 4),
        "ann_r": round(ann_r, 4),
        "exp_r": round(tot_r / float(n), 5),
        "pf_r": round(pf, 4),
        "max_dd_r": round(max_dd, 4),
        "calmar_r": round(cal, 4),
        "trades_per_yr": round(float(n) / yr_safe, 2),
    }


def _compute_per_strategy_parquet_metrics(
    df_1x: pd.DataFrame,
    df_s13: pd.DataFrame,
    era_spans: Sequence[Mapping[str, Any]],
) -> Dict[str, Dict[str, Any]]:
    """
    Computes exact standalone 10.73yr & Dual-Era Blind Holdout (`era_2015_2019`,
    `era_2021_2026`, combined) metrics under `v5.3` (`5` Indices @ `0.50x SL CAP2`,
    `UKXGBP`/FX/Gold @ `1.00x SL`) for every strategy in both `1x` and `stress13x`.
    """
    out: Dict[str, Dict[str, Any]] = {}
    span_cache: Dict[str, Dict[str, float]] = {}

    def _get_span(sym: str) -> Dict[str, float]:
        if sym not in span_cache:
            span_cache[sym] = sim_mod.compute_span_years_for_symbols([sym], era_spans, [])
        return span_cache[sym]

    def _sort_chrono(g: pd.DataFrame) -> pd.DataFrame:
        return g.sort_values(["era", "exit_time_ms", "entry_time_ms"], kind="mergesort")

    g1_map = {str(sid): _sort_chrono(g) for sid, g in df_1x.groupby("strategy_id", observed=True)}
    gs_map = {str(sid): _sort_chrono(g) for sid, g in df_s13.groupby("strategy_id", observed=True)}

    for sid in sorted(set(g1_map.keys()) | set(gs_map.keys())):
        g1 = g1_map.get(sid)
        gs = gs_map.get(sid)
        ref_g = g1 if g1 is not None and not g1.empty else gs
        if ref_g is None or ref_g.empty:
            continue
        sym = str(ref_g["symbol"].iloc[0]).upper()
        sp = _get_span(sym)

        def _extract_pass(g: Optional[pd.DataFrame]) -> Dict[str, Any]:
            if g is None or g.empty:
                return {
                    "full_10yr": _compute_r_slice_stats(np.zeros(0), sp["full_years"]),
                    "discovery": _compute_r_slice_stats(np.zeros(0), sp["discovery_years"]),
                    "holdout_combined": _compute_r_slice_stats(np.zeros(0), sp["holdout_years"]),
                    "holdout_era_2015_2019": _compute_r_slice_stats(np.zeros(0), sp["holdout_era0_years"]),
                    "holdout_era_2021_2026": _compute_r_slice_stats(np.zeros(0), sp["holdout_era1_years"]),
                    "min_sl_pips": 0.0,
                    "max_lot_seen": 0.0,
                }
            r_all = g["realized_r"].to_numpy(dtype=np.float64)
            ho = g["is_holdout"].to_numpy(dtype=np.int8)
            era = g["era"].astype(str).to_numpy()
            sl = g["sl_pips"].to_numpy(dtype=np.float64)
            lot = g["lot_1x"].to_numpy(dtype=np.float64)
            return {
                "full_10yr": _compute_r_slice_stats(r_all, sp["full_years"]),
                "discovery": _compute_r_slice_stats(r_all[ho == 0], sp["discovery_years"]),
                "holdout_combined": _compute_r_slice_stats(r_all[ho == 1], sp["holdout_years"]),
                "holdout_era_2015_2019": _compute_r_slice_stats(r_all[(ho == 1) & (era == "era_2015_2019")], sp["holdout_era0_years"]),
                "holdout_era_2021_2026": _compute_r_slice_stats(r_all[(ho == 1) & (era == "era_2021_2026")], sp["holdout_era1_years"]),
                "min_sl_pips": round(float(np.min(sl)) if len(sl) else 0.0, 2),
                "max_lot_seen": round(float(np.max(lot)) if len(lot) else 0.0, 4),
            }

        p1 = _extract_pass(g1)
        ps = _extract_pass(gs)
        out[sid] = {
            "pass_1x": p1,
            "pass_stress13x": ps,
            "stress_both_eras_pos": bool(
                ps["holdout_era_2015_2019"]["total_r"] > 0.0
                and ps["holdout_era_2021_2026"]["total_r"] > 0.0
            ),
        }
    return out


def _aggregate_sim_trades_by_strategy(admitted_trades: Sequence[Mapping[str, Any]]) -> Dict[str, Dict[str, Any]]:
    by_sid: Dict[str, List[Tuple[int, float]]] = defaultdict(list)
    for t in admitted_trades:
        by_sid[str(t["strategy_id"])].append((int(t["is_holdout"]), float(t["realized_r"])))
    out: Dict[str, Dict[str, Any]] = {}
    for sid, items in by_sid.items():
        all_r = [r for _, r in items]
        ho_r = [r for h, r in items if h == 1]
        pos_a = sum(r for r in all_r if r > 0.0)
        neg_a = abs(sum(r for r in all_r if r < 0.0))
        pos_h = sum(r for r in ho_r if r > 0.0)
        neg_h = abs(sum(r for r in ho_r if r < 0.0))
        out[sid] = {
            "sim_trades": len(all_r),
            "sim_total_r": round(sum(all_r), 4),
            "sim_pf_r": round(pos_a / neg_a, 4) if neg_a > 1e-12 else (99.99 if pos_a > 0.0 else 0.0),
            "sim_holdout_trades": len(ho_r),
            "sim_holdout_r": round(sum(ho_r), 4),
            "sim_holdout_pf_r": round(pos_h / neg_h, 4) if neg_h > 1e-12 else (99.99 if pos_h > 0.0 else 0.0),
        }
    return out


def _aggregate_sim_trades_by_symbol(
    admitted_trades: Sequence[Mapping[str, Any]],
    era_spans: Sequence[Mapping[str, Any]],
) -> List[Dict[str, Any]]:
    by_sym: Dict[str, List[Mapping[str, Any]]] = defaultdict(list)
    for t in admitted_trades:
        by_sym[str(t["symbol"]).upper()].append(t)
    rows: List[Dict[str, Any]] = []
    for sym in ACTIVE_SYMBOLS_15:
        ts = by_sym.get(sym, [])
        sp = sim_mod.compute_span_years_for_symbols([sym], era_spans, [])
        r_all = np.array([float(t["realized_r"]) for t in ts], dtype=np.float64)
        r_ho = np.array([float(t["realized_r"]) for t in ts if int(t["is_holdout"]) == 1], dtype=np.float64)
        rows.append({
            "symbol": sym,
            "sl_mode": "0.50x_CAP2" if sym in FIVE_1TO4_INDICES else "1.00x_BASE",
            "full_10yr": _compute_r_slice_stats(r_all, sp["full_years"]),
            "holdout": _compute_r_slice_stats(r_ho, sp["holdout_years"]),
        })
    return rows


# ---------------------------------------------------------------------------
# Portfolio Evaluation Helper (Reuses Wave 12 Exact Sweep & Metrics)
# ---------------------------------------------------------------------------
def _make_cfg(
    exp_id: str,
    pass_type: str,
    subset: str,
    *,
    index_cap: int = 6,
    description: str = "",
) -> Tuple[sim_mod.PortfolioExperimentConfig, Dict[str, int]]:
    caps = dict(DEFAULT_ASSET_CLASS_CAPS)
    caps["index"] = int(index_cap)
    cfg = sim_mod.PortfolioExperimentConfig(
        exp_id=exp_id,
        description=description or exp_id,
        pass_type=pass_type,
        asset_classes=sim_mod.ALL_ASSET_CLASSES,
        subset=subset,
        concurrency_cap=DEFAULT_CONCURRENCY_CAP,
        symbol_max_concurrent=DEFAULT_PER_SYMBOL_CAP,
        post_sl_symbol_cooldown_minutes=30,
        friday_cutoff_hour_utc=19,
        currency_net_cap=4,
        currency_gross_cap=6,
        asset_class_caps=caps,
    )
    return cfg, dict(DEFAULT_PER_SYMBOL_CAP_OVERRIDES)


def _compute_idx_risk_mult_vec(df: pd.DataFrame, target_symbols: Sequence[str], mult: float) -> np.ndarray:
    syms = df["symbol"].astype(str).str.strip().str.upper().to_numpy()
    return np.where(np.isin(syms, list(target_symbols)), float(mult), 1.0).astype(np.float64)


def _run_prop_pair(
    cont_tr: Sequence[Mapping[str, Any]],
    quant_tr: Sequence[Mapping[str, Any]],
    *,
    p1_target_pct: float,
    p2_target_pct: float,
    daily_dd_limit_pct: float = 5.0,
    static_max_dd_pct: float = 10.0,
) -> Dict[str, Any]:
    ho_cont = [t for t in cont_tr if int(t["is_holdout"]) == 1]
    ho_quant = [t for t in quant_tr if int(t["is_holdout"]) == 1]
    kw = dict(
        step_days=5,
        p1_target_pct=p1_target_pct,
        p2_target_pct=p2_target_pct,
        daily_dd_limit_pct=daily_dd_limit_pct,
        static_max_dd_pct=static_max_dd_pct,
    )
    return {
        "rule": {
            "p1_target_pct": p1_target_pct,
            "p2_target_pct": p2_target_pct,
            "daily_dd_limit_pct": daily_dd_limit_pct,
            "static_max_dd_pct": static_max_dd_pct,
            "step_days": 5,
        },
        "full_10yr": {
            "continuous_realized_r": sim_mod.simulate_rolling_prop_challenges(cont_tr, **kw),
            "lot_quantized_r": sim_mod.simulate_rolling_prop_challenges(quant_tr, **kw),
        },
        "holdout_only": {
            "continuous_realized_r": sim_mod.simulate_rolling_prop_challenges(ho_cont, **kw),
            "lot_quantized_r": sim_mod.simulate_rolling_prop_challenges(ho_quant, **kw),
        },
    }


def _compact_profile_verified_metrics(
    sim_1x: Mapping[str, Any],
    sim_s13: Mapping[str, Any],
    prop_10_5_10_1x: Mapping[str, Any],
    prop_10_5_10_s13: Mapping[str, Any],
) -> Dict[str, Any]:
    c1 = sim_1x["continuous_realized_r"]["scale_1x_025pct"]
    q1 = sim_1x["lot_quantized_r"]["scale_1x_025pct"]
    cs = sim_s13["continuous_realized_r"]["scale_1x_025pct"]
    qs = sim_s13["lot_quantized_r"]["scale_1x_025pct"]

    def _pick_div3(prop_obj: Mapping[str, Any], win: str) -> Dict[str, Any]:
        rows = prop_obj[win]["continuous_realized_r"]
        r3 = next((r for r in rows if r["profile_id"] == "div_3.0"), rows[0])
        return {
            "total_starts": int(r3["total_starts"]),
            "p1_pass_rate_pct": float(r3["p1_pass_rate_pct"]),
            "both_pass_rate_pct": float(r3["both_pass_rate_pct"]),
            "completed_both_pass_rate_pct": float(r3["completed_both_pass_rate_pct"]),
            "fail_daily_dd_count": int(r3["fail_daily_dd_count"]),
            "fail_max_dd_count": int(r3["fail_max_dd_count"]),
            "median_days_to_p1": float(r3["median_days_to_p1"]),
            "median_days_to_both": float(r3["median_days_to_both"]),
            "worst_dd_pct_seen": float(r3["worst_dd_pct_seen"]),
        }

    return {
        "trades_1x": int(c1["trades"]),
        "total_r": float(c1["total_r"]),
        "cagr_pct": float(c1["cagr_pct"]),
        "max_dd_pct": float(c1["max_dd_pct"]),
        "max_dd_r": float(c1["max_dd_r"]),
        "calmar_r": float(c1["calmar"]),
        "sharpe_trade": float(c1["sharpe"]),
        "profit_factor_r": float(c1["profit_factor"]),
        "win_rate_pct": float(c1["win_rate_pct"]),
        "exp_r": float(c1["exp_r"]),
        "lot_quantized_total_r": float(q1["total_r"]),
        "lot_quantized_calmar": float(q1["calmar"]),
        "discovery_trades": int(c1["discovery_trades"]),
        "discovery_total_r": float(c1["discovery_total_r"]),
        "discovery_calmar": float(c1["discovery_calmar"]),
        "holdout_trades": int(c1["holdout_trades"]),
        "holdout_total_r": float(c1["holdout_total_r"]),
        "holdout_cagr_pct": float(c1["holdout_cagr_pct"]),
        "holdout_dd_pct": float(c1["holdout_dd_pct"]),
        "holdout_max_dd_r": float(c1["holdout_max_dd_r"]),
        "holdout_calmar_r": float(c1["holdout_calmar"]),
        "holdout_sharpe": float(c1["holdout_sharpe"]),
        "holdout_pf_r": float(c1["holdout_pf"]),
        "holdout_era1_calmar": float(c1["holdout_era1"]["calmar"]),
        "holdout_era2_calmar": float(c1["holdout_era2"]["calmar"]),
        "stress13x_total_r": float(cs["total_r"]),
        "stress13x_cagr_pct": float(cs["cagr_pct"]),
        "stress13x_max_dd_pct": float(cs["max_dd_pct"]),
        "stress13x_calmar_r": float(cs["calmar"]),
        "stress13x_pf_r": float(cs["profit_factor"]),
        "stress13x_holdout_total_r": float(cs["holdout_total_r"]),
        "stress13x_holdout_dd_pct": float(cs["holdout_dd_pct"]),
        "stress13x_holdout_calmar_r": float(cs["holdout_calmar"]),
        "stress13x_holdout_sharpe": float(cs["holdout_sharpe"]),
        "stress13x_holdout_pf_r": float(cs["holdout_pf"]),
        "stress13x_holdout_era1_calmar": float(cs["holdout_era1"]["calmar"]),
        "stress13x_holdout_era2_calmar": float(cs["holdout_era2"]["calmar"]),
        "stress13x_quant_holdout_calmar": float(qs["holdout_calmar"]),
        "prop_10_5_10_full_1x_div3": _pick_div3(prop_10_5_10_1x, "full_10yr"),
        "prop_10_5_10_holdout_1x_div3": _pick_div3(prop_10_5_10_1x, "holdout_only"),
        "prop_10_5_10_full_stress13x_div3": _pick_div3(prop_10_5_10_s13, "full_10yr"),
        "prop_10_5_10_holdout_stress13x_div3": _pick_div3(prop_10_5_10_s13, "holdout_only"),
    }


def _build_hybrid_5idx14_ukx100(
    df_nonidx: pd.DataFrame,
    df_ukx_base: pd.DataFrame,
    idx_variants_parquet: Path,
    pass_type: str,
    panel_contexts: Mapping[Tuple[str, str], Dict[str, Any]],
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Assembles the canonical `v5.3` hybrid fleet:
      - 41 FX/Gold strategies @ `1.00x SL` (untouched from `trades60`)
      - 3 `UKXGBP` strategies @ `1.00x SL` (untouched from `trades60`)
      - 16 `1:4` Index strategies (`DJI30, FRXEUR, GER40, HKXHKD, SPXUSD`) @ `IDX_SL_050_CAP2`
    Canonically sorts and recomputes quarantined `STATE_FEATURE_NAMES`, `CROSS_BAR_16`,
    and quarantined `PEER_SL_2` strictly after assembly.
    """
    req_cols = list(wbv2.REQUIRED_PARQUET_COLUMNS) + ["ac_canon", "ac_v51"]
    non_part = df_nonidx[req_cols].copy()
    ukx_part = df_ukx_base[req_cols].copy()
    for part in (non_part, ukx_part):
        for col in w12.CATEGORY_COLS:
            if col in part.columns:
                part[col] = part[col].astype(str)

    idx_cap2 = w12.load_idx_variant_df(
        idx_variants_parquet, "IDX_SL_050_CAP2", pass_type, enforce_6_index_symbols=True,
    )
    idx_5 = idx_cap2.loc[idx_cap2["symbol"].isin(FIVE_1TO4_INDICES), req_cols].copy()
    del idx_cap2

    df_hyb = pd.concat([non_part, ukx_part, idx_5], ignore_index=True)
    del non_part, ukx_part, idx_5

    df_hyb = w12._sort_canonical_trades(df_hyb)
    w12._assert_no_excluded_rows(df_hyb, f"v53_5idx14_ukx100:{pass_type}")
    df_hyb = w12._recompute_quarantined_state_features(df_hyb)
    cov = w12._enrich_with_cross_features(df_hyb, panel_contexts)
    df_hyb = w12._cast_category_cols(df_hyb)
    return df_hyb, cov


def run_all_exact_simulations(root_dir: Path) -> Dict[str, Any]:
    """Runs exact Wave 10 v2 / 11 / 12 simulations for all 6 v5.3 profiles + baseline + parity check."""
    trades_pq = root_dir / "v5.2" / "whitebox_meta" / "v52_60strat_10yr_features_trades.parquet"
    idx_vars_pq = root_dir / "v5.2" / "indices_half_sl" / "v52_19idx_10yr_sl_variants_trades.parquet"
    panel_pq = root_dir / "v5.2" / "cross_market" / "v52_15sym_10yr_m15_panel.parquet"
    era_spans_p = root_dir / "v5.2" / "whitebox_meta" / "v52_60strat_era_spans.json"
    meta_v53_p = root_dir / "v5.3" / "models" / "V53_META_AND_CROSS_FILTERS.json"
    w12_rep_p = root_dir / "v5.2" / "indices_half_sl" / "V52_INDICES_HALF_SL_REPORT.json"

    era_spans = wbv2.load_era_spans_flexible(era_spans_p)
    meta_v53 = _read_json_required(meta_v53_p)
    w12_ref_rep = _read_json_required(w12_rep_p)
    pc_w11_dict = {
        str(g["group_id"]): g for g in meta_v53["models"]["W11_PER_CLUSTER_XC8"]["groups"]
    }
    pc_w12_dict = {
        str(g["group_id"]): g for g in meta_v53["models"]["W12_STACK_SL050_PER_CLUSTER_XC8"]["groups"]
    }
    assert set(pc_w11_dict.keys()) == {"INDICES", "JPY_CROSSES", "USD_MAJORS_GOLD"}
    assert set(pc_w12_dict.keys()) == {"INDICES", "JPY_CROSSES", "USD_MAJORS_GOLD"}

    print("[V5.3 SIM] Loading M15 panel contexts ONCE...", flush=True)
    panel_contexts = cmp.build_panel_symbol_contexts(panel_pq)
    results: Dict[str, Dict[str, Any]] = {
        pid: {} for pid in (BASELINE_PROFILE_ID,) + PROFILE_IDS_ORDER + (SUPPLEMENT_W12_STACK_ID,)
    }
    props_10: Dict[str, Dict[str, Any]] = {k: {} for k in results}
    props_8: Dict[str, Dict[str, Any]] = {k: {} for k in results}
    parity_checks: Dict[str, Any] = {}
    per_strat_frames: Dict[str, pd.DataFrame] = {}
    nonov_sim_stats: Dict[str, Any] = {}
    all60_sim_stats: Dict[str, Any] = {}
    nonov_sym_breakdown: Dict[str, List[Dict[str, Any]]] = {}
    all60_sym_breakdown: Dict[str, List[Dict[str, Any]]] = {}
    cov_audits: Dict[str, Any] = {}
    idx_cap_sensitivity: Dict[str, Any] = {}

    try:
        for pt in ("1x", "stress13x"):
            print(f"[V5.3 SIM] Processing pass_type={pt}...", flush=True)
            df_base, norm_audit, cov_base = w12.load_base_pass_with_cross(
                trades_pq, pt, panel_contexts, enforce_15_symbols_p05=(pt == "1x"),
            )
            cov_audits[f"base_{pt}"] = {"overall_any_fresh_peer_pct": cov_base.get("overall_any_fresh_peer_pct")}
            for col in w12.CATEGORY_COLS:
                if col in df_base.columns:
                    df_base[col] = df_base[col].astype(str)

            # 0. Baseline v5.2 (45 nonov, 1.00x SL everywhere, GER40 cap=1, index cap=6)
            recs_base = wbv2._df_to_base_records(df_base)
            ones_b = np.ones(len(df_base), dtype=np.float64)
            cfg_b, psc_b = _make_cfg(BASELINE_PROFILE_ID, pt, "non_overlapping", index_cap=6)
            pay_b, ct_b, qt_b = w12._evaluate_overlay_w12(recs_base, ones_b, cfg_b, psc_b, era_spans)
            results[BASELINE_PROFILE_ID][pt] = pay_b
            props_10[BASELINE_PROFILE_ID][pt] = _run_prop_pair(ct_b, qt_b, p1_target_pct=10.0, p2_target_pct=5.0)
            props_8[BASELINE_PROFILE_ID][pt] = _run_prop_pair(ct_b, qt_b, p1_target_pct=8.0, p2_target_pct=5.0)

            # Parity check: baseline @ index_cap=4 vs frozen W12_REF_ALL_100SL_BASE
            cfg_b4, psc_b4 = _make_cfg("w12_parity_base", pt, "non_overlapping", index_cap=4)
            pay_b4, _, _ = w12._evaluate_overlay_w12(recs_base, ones_b, cfg_b4, psc_b4, era_spans)
            w12_ref_b = w12_ref_rep["portfolio_simulations"][wbv2.GER40CAP1_OVERLAY_ID][pt]["W12_REF_ALL_100SL_BASE"]["continuous_realized_r"]["scale_1x_025pct"]
            got_b4 = pay_b4["continuous_realized_r"]["scale_1x_025pct"]
            parity_checks[f"base_idxcap4_{pt}"] = {
                "ref_ho_calmar": float(w12_ref_b["holdout_calmar"]),
                "got_ho_calmar": float(got_b4["holdout_calmar"]),
                "abs_diff_ho_calmar": round(abs(float(got_b4["holdout_calmar"]) - float(w12_ref_b["holdout_calmar"])), 6),
                "ref_ho_total_r": float(w12_ref_b["holdout_total_r"]),
                "got_ho_total_r": float(got_b4["holdout_total_r"]),
                "abs_diff_ho_total_r": round(abs(float(got_b4["holdout_total_r"]) - float(w12_ref_b["holdout_total_r"])), 6),
                "passed": abs(float(got_b4["holdout_calmar"]) - float(w12_ref_b["holdout_calmar"])) <= 1e-4,
            }
            if not parity_checks[f"base_idxcap4_{pt}"]["passed"]:
                raise AssertionError(f"Wave 12 baseline parity failed on {pt}: {parity_checks[f'base_idxcap4_{pt}']}")

            # Extract non-index (41 FX/Gold) and UKXGBP (3) once per pass
            df_nonidx = df_base.loc[df_base["ac_canon"] != "indices"].reset_index(drop=True)
            df_ukx_base = df_base.loc[df_base["symbol"] == "UKXGBP"].reset_index(drop=True)
            del df_base, recs_base
            gc.collect()

            # 1. Hybrid v5.3 canonical fleet (5 1:4 Indices @ 0.50x CAP2, UKXGBP/FX/Gold @ 1.00x SL)
            df_h5, cov_h5 = _build_hybrid_5idx14_ukx100(df_nonidx, df_ukx_base, idx_vars_pq, pt, panel_contexts)
            cov_audits[f"h5_{pt}"] = {"overall_any_fresh_peer_pct": cov_h5.get("overall_any_fresh_peer_pct")}
            per_strat_frames[pt] = df_h5[[
                "strategy_id", "symbol", "era", "is_holdout", "entry_time_ms", "exit_time_ms",
                "realized_r", "sl_pips", "lot_1x",
            ]].copy()

            recs_h5 = wbv2._df_to_base_records(df_h5)
            ones_h5 = np.ones(len(df_h5), dtype=np.float64)

            # Profile 1: v53_nonov_5idx14_ger40cap1_025pct
            p1_id = "v53_nonov_5idx14_ger40cap1_025pct"
            cfg_1, psc_1 = _make_cfg(p1_id, pt, "non_overlapping", index_cap=6)
            pay_1, ct_1, qt_1 = w12._evaluate_overlay_w12(recs_h5, ones_h5, cfg_1, psc_1, era_spans)
            results[p1_id][pt] = pay_1
            props_10[p1_id][pt] = _run_prop_pair(ct_1, qt_1, p1_target_pct=10.0, p2_target_pct=5.0)
            props_8[p1_id][pt] = _run_prop_pair(ct_1, qt_1, p1_target_pct=8.0, p2_target_pct=5.0)
            if pt == "1x":
                nonov_sim_stats = _aggregate_sim_trades_by_strategy(ct_1)
                nonov_sym_breakdown["1x"] = _aggregate_sim_trades_by_symbol(ct_1, era_spans)
            else:
                nonov_sym_breakdown["stress13x"] = _aggregate_sim_trades_by_symbol(ct_1, era_spans)

            # Sensitivity check: Profile 1 at index_cap=4 vs index_cap=6
            cfg_1c4, psc_1c4 = _make_cfg(f"{p1_id}_idxcap4", pt, "non_overlapping", index_cap=4)
            pay_1c4, _, _ = w12._evaluate_overlay_w12(recs_h5, ones_h5, cfg_1c4, psc_1c4, era_spans)
            idx_cap_sensitivity[pt] = {
                "profile_id": p1_id,
                "idx_cap_4_ho_r": float(pay_1c4["continuous_realized_r"]["scale_1x_025pct"]["holdout_total_r"]),
                "idx_cap_4_ho_calmar": float(pay_1c4["continuous_realized_r"]["scale_1x_025pct"]["holdout_calmar"]),
                "idx_cap_6_ho_r": float(pay_1["continuous_realized_r"]["scale_1x_025pct"]["holdout_total_r"]),
                "idx_cap_6_ho_calmar": float(pay_1["continuous_realized_r"]["scale_1x_025pct"]["holdout_calmar"]),
            }

            # Profile 2: v53_all60_5idx14_ger40cap1_025pct
            p2_id = "v53_all60_5idx14_ger40cap1_025pct"
            cfg_2, psc_2 = _make_cfg(p2_id, pt, "all", index_cap=6)
            pay_2, ct_2, qt_2 = w12._evaluate_overlay_w12(recs_h5, ones_h5, cfg_2, psc_2, era_spans)
            results[p2_id][pt] = pay_2
            props_10[p2_id][pt] = _run_prop_pair(ct_2, qt_2, p1_target_pct=10.0, p2_target_pct=5.0)
            props_8[p2_id][pt] = _run_prop_pair(ct_2, qt_2, p1_target_pct=8.0, p2_target_pct=5.0)
            if pt == "1x":
                all60_sim_stats = _aggregate_sim_trades_by_strategy(ct_2)
                all60_sym_breakdown["1x"] = _aggregate_sim_trades_by_symbol(ct_2, era_spans)
            else:
                all60_sym_breakdown["stress13x"] = _aggregate_sim_trades_by_symbol(ct_2, era_spans)

            # Profile 4: v53_personal_idx0375pct_fx025pct (1.50x on 5 1:4 Indices)
            p4_id = "v53_personal_idx0375pct_fx025pct"
            m_0375 = _compute_idx_risk_mult_vec(df_h5, FIVE_1TO4_INDICES, 1.50)
            cfg_4, psc_4 = _make_cfg(p4_id, pt, "non_overlapping", index_cap=6)
            pay_4, ct_4, qt_4 = w12._evaluate_overlay_w12(recs_h5, m_0375, cfg_4, psc_4, era_spans)
            results[p4_id][pt] = pay_4
            props_10[p4_id][pt] = _run_prop_pair(ct_4, qt_4, p1_target_pct=10.0, p2_target_pct=5.0)
            props_8[p4_id][pt] = _run_prop_pair(ct_4, qt_4, p1_target_pct=8.0, p2_target_pct=5.0)

            # Profile 5: v53_personal_idx050pct_fx025pct (2.00x on 5 1:4 Indices)
            p5_id = "v53_personal_idx050pct_fx025pct"
            m_050 = _compute_idx_risk_mult_vec(df_h5, FIVE_1TO4_INDICES, 2.00)
            cfg_5, psc_5 = _make_cfg(p5_id, pt, "non_overlapping", index_cap=6)
            pay_5, ct_5, qt_5 = w12._evaluate_overlay_w12(recs_h5, m_050, cfg_5, psc_5, era_spans)
            results[p5_id][pt] = pay_5
            props_10[p5_id][pt] = _run_prop_pair(ct_5, qt_5, p1_target_pct=10.0, p2_target_pct=5.0)
            props_8[p5_id][pt] = _run_prop_pair(ct_5, qt_5, p1_target_pct=8.0, p2_target_pct=5.0)

            # Profile 6: v53_stacked_5idx14_xc8_renorm_025pct (frozen W11_PER_CLUSTER_RWLOG_XC8 VETO_15_RENORM)
            p6_id = "v53_stacked_5idx14_xc8_renorm_025pct"
            m_w11_pc = _apply_frozen_per_cluster_policy(df_h5, pc_w11_dict, "VETO_15_RENORM")
            cfg_6, psc_6 = _make_cfg(p6_id, pt, "non_overlapping", index_cap=6)
            pay_6, ct_6, qt_6 = w12._evaluate_overlay_w12(recs_h5, m_w11_pc, cfg_6, psc_6, era_spans)
            results[p6_id][pt] = pay_6
            props_10[p6_id][pt] = _run_prop_pair(ct_6, qt_6, p1_target_pct=10.0, p2_target_pct=5.0)
            props_8[p6_id][pt] = _run_prop_pair(ct_6, qt_6, p1_target_pct=8.0, p2_target_pct=5.0)

            # Supplementary comparison: W12 SL050-retrained PER_CLUSTER_XC8 VETO_15_RENORM on same v5.3 fleet
            m_w12_pc = _apply_frozen_per_cluster_policy(df_h5, pc_w12_dict, "VETO_15_RENORM")
            cfg_s, psc_s = _make_cfg(SUPPLEMENT_W12_STACK_ID, pt, "non_overlapping", index_cap=6)
            pay_s, ct_s, qt_s = w12._evaluate_overlay_w12(recs_h5, m_w12_pc, cfg_s, psc_s, era_spans)
            results[SUPPLEMENT_W12_STACK_ID][pt] = pay_s
            props_10[SUPPLEMENT_W12_STACK_ID][pt] = _run_prop_pair(ct_s, qt_s, p1_target_pct=10.0, p2_target_pct=5.0)
            props_8[SUPPLEMENT_W12_STACK_ID][pt] = _run_prop_pair(ct_s, qt_s, p1_target_pct=8.0, p2_target_pct=5.0)

            del df_h5, recs_h5, df_ukx_base
            gc.collect()

            # Profile 3: v53_prop_all6idx14_ger40cap1_025pct (ALL 6 Indices incl. UKXGBP @ 0.50x CAP2)
            p3_id = "v53_prop_all6idx14_ger40cap1_025pct"
            df_h6, cov_h6 = w12.build_hybrid_pass_dataframe(
                df_nonidx, idx_vars_pq, "IDX_SL_050_CAP2", pt, panel_contexts, enforce_6_index_symbols=True,
            )
            cov_audits[f"h6_{pt}"] = {"overall_any_fresh_peer_pct": cov_h6.get("overall_any_fresh_peer_pct")}
            recs_h6 = wbv2._df_to_base_records(df_h6)
            ones_h6 = np.ones(len(df_h6), dtype=np.float64)
            cfg_3, psc_3 = _make_cfg(p3_id, pt, "non_overlapping", index_cap=6)
            pay_3, ct_3, qt_3 = w12._evaluate_overlay_w12(recs_h6, ones_h6, cfg_3, psc_3, era_spans)
            results[p3_id][pt] = pay_3
            props_10[p3_id][pt] = _run_prop_pair(ct_3, qt_3, p1_target_pct=10.0, p2_target_pct=5.0)
            props_8[p3_id][pt] = _run_prop_pair(ct_3, qt_3, p1_target_pct=8.0, p2_target_pct=5.0)

            # Parity check: all6 @ index_cap=4 vs frozen W12_HYB_IDX_SL050_CAP2
            cfg_3c4, psc_3c4 = _make_cfg("w12_parity_cap2", pt, "non_overlapping", index_cap=4)
            pay_3c4, _, _ = w12._evaluate_overlay_w12(recs_h6, ones_h6, cfg_3c4, psc_3c4, era_spans)
            w12_ref_c2 = w12_ref_rep["portfolio_simulations"][wbv2.GER40CAP1_OVERLAY_ID][pt]["W12_HYB_IDX_SL050_CAP2"]["continuous_realized_r"]["scale_1x_025pct"]
            got_c2 = pay_3c4["continuous_realized_r"]["scale_1x_025pct"]
            parity_checks[f"all6_cap2_idxcap4_{pt}"] = {
                "ref_ho_calmar": float(w12_ref_c2["holdout_calmar"]),
                "got_ho_calmar": float(got_c2["holdout_calmar"]),
                "abs_diff_ho_calmar": round(abs(float(got_c2["holdout_calmar"]) - float(w12_ref_c2["holdout_calmar"])), 6),
                "ref_ho_total_r": float(w12_ref_c2["holdout_total_r"]),
                "got_ho_total_r": float(got_c2["holdout_total_r"]),
                "abs_diff_ho_total_r": round(abs(float(got_c2["holdout_total_r"]) - float(w12_ref_c2["holdout_total_r"])), 6),
                "passed": abs(float(got_c2["holdout_calmar"]) - float(w12_ref_c2["holdout_calmar"])) <= 1e-4,
            }
            if not parity_checks[f"all6_cap2_idxcap4_{pt}"]["passed"]:
                raise AssertionError(f"Wave 12 CAP2 parity failed on {pt}: {parity_checks[f'all6_cap2_idxcap4_{pt}']}")

            del df_h6, recs_h6, df_nonidx
            gc.collect()
    finally:
        panel_contexts.clear()
        gc.collect()

    print("[V5.3 SIM] Computing exact per-strategy 10.73yr & Dual-Era Blind Holdout metrics...", flush=True)
    per_strat_metrics = _compute_per_strategy_parquet_metrics(
        per_strat_frames["1x"], per_strat_frames["stress13x"], era_spans,
    )
    # Build exact holdout entry_time_ms overlap map (used for GER40 / fallback linkage)
    ho_ts_map: Dict[Tuple[str, str], List[int]] = {}
    ho_df1 = per_strat_frames["1x"]
    ho_df1 = ho_df1.loc[ho_df1["is_holdout"] == 1]
    for (sid, era), g in ho_df1.groupby(["strategy_id", "era"], observed=True):
        ho_ts_map[(str(sid), str(era))] = g["entry_time_ms"].astype(int).tolist()
    per_strat_frames.clear()
    gc.collect()

    return {
        "results": results,
        "props_10": props_10,
        "props_8": props_8,
        "parity_checks": parity_checks,
        "per_strat_metrics": per_strat_metrics,
        "nonov_sim_stats": nonov_sim_stats,
        "all60_sim_stats": all60_sim_stats,
        "nonov_sym_breakdown": nonov_sym_breakdown,
        "all60_sym_breakdown": all60_sym_breakdown,
        "cov_audits": cov_audits,
        "idx_cap_sensitivity": idx_cap_sensitivity,
        "era_spans": era_spans,
        "ho_ts_map": ho_ts_map,
    }


# ---------------------------------------------------------------------------
# Artifact Builders
# ---------------------------------------------------------------------------
def build_strategy_records(
    *,
    root_dir: Path,
    sim_bundle: Mapping[str, Any],
) -> List[Dict[str, Any]]:
    mf60 = _read_json_required(root_dir / "v5.2" / "whitebox_meta" / "v52_60strat_manifest.json")
    v52_dep = _read_json_required(root_dir / "v5.2" / "DEPLOYED_FLEET_MANIFEST.json")
    v52_full = _read_json_required(root_dir / "v5.2" / "FLEET_MANIFEST.json")

    v52_dep_by_id = {str(s["strategy_id"]): s for s in (v52_dep.get("strategies") or [])}
    v52_full_by_id = {str(s["strategy_id"]): s for s in (v52_full.get("strategies") or [])}
    per_strat_m = sim_bundle["per_strat_metrics"]
    nonov_sim = sim_bundle["nonov_sim_stats"]
    all60_sim = sim_bundle["all60_sim_stats"]
    ho_ts_map = sim_bundle["ho_ts_map"]

    # Map primary non-overlapping strategy IDs per symbol
    prim_by_sym: Dict[str, List[str]] = defaultdict(list)
    for item in mf60["strategies"]:
        if bool(item.get("in_non_overlapping", False)):
            prim_by_sym[str(item["symbol"]).upper()].append(str(item["strategy_id"]))

    # Order: 45 primary non-overlapping first (ranked by v5.3 holdout_combined total_r desc),
    # then 15 optional overlapping peers (ranked by v5.3 holdout_combined total_r desc).
    raw_items = list(mf60["strategies"])
    def _sort_key(item: Mapping[str, Any]) -> Tuple[int, float, str, str]:
        sid = str(item["strategy_id"])
        is_core = 0 if bool(item.get("in_non_overlapping", False)) else 1
        ho_r = float((per_strat_m.get(sid) or {}).get("pass_1x", {}).get("holdout_combined", {}).get("total_r", 0.0))
        return (is_core, -ho_r, str(item["symbol"]).upper(), sid)

    raw_items.sort(key=_sort_key)

    wave_json_cache: Dict[Path, Dict[str, Any]] = {}
    records: List[Dict[str, Any]] = []

    for rank_idx, item in enumerate(raw_items, start=1):
        sid = str(item["strategy_id"]).strip()
        sym = str(item["symbol"]).strip().upper()
        _assert_no_excluded_in_active_symbols([sym], f"strategy:{sid}")
        ac = str(item["asset_class"]).strip().lower()
        tier = str(item["tier"]).strip()
        is_core = bool(item.get("in_non_overlapping", False))
        overlap_status = str(item.get("overlap_status") or ("PRIMARY_NON_OVERLAPPING" if is_core else "OVERLAPPING_OPTIONAL"))
        max_ov_pct = float(item.get("max_overlap_pct") or 0.0)

        v52_d = v52_dep_by_id.get(sid)
        v52_f = v52_full_by_id.get(sid)

        # Compute exact overlaps_with_primary_id across all 15 symbols (incl. GER40 & DJI30!)
        best_peer: Optional[str] = None
        if not is_core:
            if v52_d is not None and v52_d.get("overlaps_with_primary_id"):
                best_peer = str(v52_d["overlaps_with_primary_id"])
            else:
                best_calc = -1.0
                for pid in prim_by_sym[sym]:
                    o1 = _sym_ts_overlap_pct(ho_ts_map.get((sid, "era_2015_2019"), []), ho_ts_map.get((pid, "era_2015_2019"), []))
                    o2 = _sym_ts_overlap_pct(ho_ts_map.get((sid, "era_2021_2026"), []), ho_ts_map.get((pid, "era_2021_2026"), []))
                    om = max(o1, o2)
                    if om > best_calc:
                        best_calc = om
                        best_peer = pid

        # Metadata & stripped params (prefer finalized v5.3/strategies/ attrs when present)
        v53_py = root_dir / "v5.3" / "strategies" / sym / f"{sid}.py"
        v52_py = root_dir / "v5.2" / "strategies" / sym / f"{sid}.py"
        py_attrs = _extract_py_strategy_attrs(v53_py if v53_py.is_file() else v52_py)
        if v52_d is not None:
            ta_id = str(v52_d.get("ta_id") or v52_d.get("family") or "")
            family = str(v52_d.get("family") or "")
            family_name = str(v52_d.get("family_name") or "")
            tf = int(v52_d.get("tf") or 15)
            sizing_mode = str(py_attrs.get("sizing_mode") or v52_d.get("sizing_mode") or "atr_norm")
            raw_params = v52_d.get("params") if v52_d.get("params") is not None else (v52_f or {}).get("params")
        else:
            src_rel = str(item.get("metadata_source") or "")
            rp = root_dir / "v5.2" / src_rel
            wrec = None
            if rp.is_file():
                if rp not in wave_json_cache:
                    wave_json_cache[rp] = _read_json_required(rp)
                wrec = _find_strategy_record_in_json(wave_json_cache[rp], sid)
            family = str((wrec or {}).get("family") or "")
            ta_id = family
            family_name = str((wrec or {}).get("family_name") or "")
            tf = int((wrec or {}).get("tf") or 15)
            sizing_mode = str(py_attrs.get("sizing_mode") or (wrec or {}).get("sizing_mode") or "atr_norm")
            raw_params = (
                py_attrs.get("COMPONENTS")
                or (wrec or {}).get("components")
                or py_attrs.get("PARAMS")
                or (wrec or {}).get("params")
                or []
            )

        clean_params = _strip_params_strict(raw_params)

        # Max/min lot directly from finalized v5.3/strategies/ file (2.0 for indices, metals, and 3 legacy fixed_lot FX)
        raw_max_lot = py_attrs.get("max_lot")
        if raw_max_lot is None:
            raw_max_lot = 2.0 if ac in ("index", "metal") else 0.5
        raw_min_lot = py_attrs.get("min_lot")
        if raw_min_lot is None:
            raw_min_lot = 0.01 if ac in ("index", "metal") else 0.04

        is_1to4 = sym in FIVE_1TO4_INDICES
        sl_mult = 0.50 if is_1to4 else 1.00
        rr_prof = "1_to_4_half_sl" if is_1to4 else "1_to_2_baseline"

        pm = per_strat_m.get(sid) or {}
        p1 = pm.get("pass_1x") or {}
        ps = pm.get("pass_stress13x") or {}
        h1_c = p1.get("holdout_combined") or {}
        h1_e1 = p1.get("holdout_era_2015_2019") or {}
        h1_e2 = p1.get("holdout_era_2021_2026") or {}
        hs_c = ps.get("holdout_combined") or {}
        hs_e1 = ps.get("holdout_era_2015_2019") or {}
        hs_e2 = ps.get("holdout_era_2021_2026") or {}
        f1 = p1.get("full_10yr") or {}
        fs = ps.get("full_10yr") or {}
        d1 = p1.get("discovery") or {}

        ns_row = nonov_sim.get(sid) or {}
        as_row = all60_sim.get(sid) or {}

        holdout_metrics: Dict[str, Any] = {
            "v53_sl_multiplier": sl_mult,
            "v53_max_lot_cap": "CAP2" if is_1to4 else "BASELINE",
            "full_10yr_trades_1x": int(f1.get("trades", 0)),
            "full_10yr_win_rate_pct_1x": float(f1.get("win_rate_pct", 0.0)),
            "full_10yr_total_r_1x": float(f1.get("total_r", 0.0)),
            "full_10yr_ann_r_1x": float(f1.get("ann_r", 0.0)),
            "full_10yr_exp_r_1x": float(f1.get("exp_r", 0.0)),
            "full_10yr_pf_r_1x": float(f1.get("pf_r", 0.0)),
            "full_10yr_max_dd_r_1x": float(f1.get("max_dd_r", 0.0)),
            "full_10yr_calmar_r_1x": float(f1.get("calmar_r", 0.0)),
            "discovery_trades_1x": int(d1.get("trades", 0)),
            "discovery_total_r_1x": float(d1.get("total_r", 0.0)),
            "discovery_pf_r_1x": float(d1.get("pf_r", 0.0)),
            "comb_holdout_trades_1x": int(h1_c.get("trades", 0)),
            "comb_holdout_r_1x": float(h1_c.get("total_r", 0.0)),
            "comb_holdout_ann_r_1x": float(h1_c.get("ann_r", 0.0)),
            "comb_holdout_exp_r_1x": float(h1_c.get("exp_r", 0.0)),
            "comb_holdout_pf_1x": float(h1_c.get("pf_r", 0.0)),
            "comb_holdout_calmar_1x": float(h1_c.get("calmar_r", 0.0)),
            "holdout_15_19_trades_1x": int(h1_e1.get("trades", 0)),
            "holdout_15_19_r_1x": float(h1_e1.get("total_r", 0.0)),
            "holdout_15_19_pf_1x": float(h1_e1.get("pf_r", 0.0)),
            "holdout_15_19_calmar_1x": float(h1_e1.get("calmar_r", 0.0)),
            "holdout_21_26_trades_1x": int(h1_e2.get("trades", 0)),
            "holdout_21_26_r_1x": float(h1_e2.get("total_r", 0.0)),
            "holdout_21_26_pf_1x": float(h1_e2.get("pf_r", 0.0)),
            "holdout_21_26_calmar_1x": float(h1_e2.get("calmar_r", 0.0)),
            "full_10yr_total_r_stress13x": float(fs.get("total_r", 0.0)),
            "full_10yr_pf_r_stress13x": float(fs.get("pf_r", 0.0)),
            "comb_holdout_r_stress13x": float(hs_c.get("total_r", 0.0)),
            "comb_holdout_pf_stress13x": float(hs_c.get("pf_r", 0.0)),
            "holdout_15_19_r_stress13x": float(hs_e1.get("total_r", 0.0)),
            "holdout_15_19_pf_stress13x": float(hs_e1.get("pf_r", 0.0)),
            "holdout_21_26_r_stress13x": float(hs_e2.get("total_r", 0.0)),
            "holdout_21_26_pf_stress13x": float(hs_e2.get("pf_r", 0.0)),
            "stress_both_pos": bool(pm.get("stress_both_eras_pos", False)),
            "min_sl_pips_seen_1x": float(p1.get("min_sl_pips", 0.0)),
            "max_lot_seen_1x": float(p1.get("max_lot_seen", 0.0)),
            "avg_trades_per_yr": float(f1.get("trades_per_yr", 0.0)),
            "sim_trades": int(ns_row.get("sim_trades", 0)),
            "sim_total_r": float(ns_row.get("sim_total_r", 0.0)),
            "sim_pf_r": float(ns_row.get("sim_pf_r", 0.0)),
            "sim_holdout_trades": int(ns_row.get("sim_holdout_trades", 0)),
            "sim_holdout_r": float(ns_row.get("sim_holdout_r", 0.0)),
            "sim_holdout_pf_r": float(ns_row.get("sim_holdout_pf_r", 0.0)),
            "all_fleet_sim_trades": int(as_row.get("sim_trades", 0)),
            "all_fleet_sim_total_r": float(as_row.get("sim_total_r", 0.0)),
            "all_fleet_sim_pf_r": float(as_row.get("sim_pf_r", 0.0)),
            "all_fleet_sim_holdout_trades": int(as_row.get("sim_holdout_trades", 0)),
            "all_fleet_sim_holdout_r": float(as_row.get("sim_holdout_r", 0.0)),
            "all_fleet_sim_holdout_pf_r": float(as_row.get("sim_holdout_pf_r", 0.0)),
        }

        records.append({
            "rank": rank_idx,
            "strategy_id": sid,
            "symbol": sym,
            "asset_class": ac,
            "tier": tier,
            "enabled": is_core,
            "enabled_by_default": is_core,
            "is_non_overlapping_core": is_core,
            "overlap_status": overlap_status,
            "max_overlap_pct_with_primary": round(max_ov_pct, 2),
            "overlaps_with_primary_id": best_peer,
            "ta_id": ta_id,
            "family": family,
            "family_name": family_name,
            "tf": tf,
            "sizing_mode": sizing_mode,
            "min_lot": float(raw_min_lot),
            "max_lot": float(raw_max_lot),
            "sl_multiplier": sl_mult,
            "prop_all6_sl_multiplier": 0.50 if sym in ALL_6_INDICES else 1.00,
            "rr_profile": rr_prof,
            "default_risk_pct": DEFAULT_RISK_PCT_PER_R,
            "risk_pct_per_r": DEFAULT_RISK_PCT_PER_R,
            "risk_weight_mult": 1.0,
            "lot_divisor": DEFAULT_LOT_DIVISOR,
            "file": f"v5.3/strategies/{sym}/{sid}.py",
            "params": clean_params,
            "holdout_metrics": holdout_metrics,
            "v53_metrics_1x": p1,
            "v53_metrics_stress13x": ps,
        })
    return records


def _build_per_symbol_counts(strategies: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    by_sym = Counter(str(s["symbol"]).upper() for s in strategies)
    en_by_sym = Counter(str(s["symbol"]).upper() for s in strategies if bool(s["enabled_by_default"]))
    return [
        {
            "symbol": sym,
            "asset_class": next(str(s["asset_class"]) for s in strategies if str(s["symbol"]).upper() == sym),
            "sl_multiplier_default": 0.50 if sym in FIVE_1TO4_INDICES else 1.00,
            "sl_multiplier_prop_all6": 0.50 if sym in ALL_6_INDICES else 1.00,
            "strategy_count": int(by_sym[sym]),
            "total_strategy_count": int(by_sym[sym]),
            "default_enabled_count": int(en_by_sym.get(sym, 0)),
            "optional_overlapping_count": int(by_sym[sym] - en_by_sym.get(sym, 0)),
        }
        for sym in sorted(by_sym.keys())
    ]


def build_deployed_config(
    *,
    strategies: Sequence[Mapping[str, Any]],
    sim_bundle: Mapping[str, Any],
    generated_utc: str,
) -> Dict[str, Any]:
    active_symbols = sorted({str(s["symbol"]).upper() for s in strategies})
    _assert_no_excluded_in_active_symbols(active_symbols, "deployed_config.symbols")
    default_strats = [s for s in strategies if bool(s["enabled_by_default"])]
    strict_strats = [s for s in strategies if str(s["tier"]) == "STRICT_DEPLOYABLE"]

    by_ac_all = Counter(str(s["asset_class"]).lower() for s in strategies)
    by_ac_def = Counter(str(s["asset_class"]).lower() for s in default_strats)
    by_sym_all = Counter(str(s["symbol"]).upper() for s in strategies)
    by_sym_def = Counter(str(s["symbol"]).upper() for s in default_strats)

    models_summary: List[str] = []
    for sym in sorted(by_sym_all, key=lambda x: (-by_sym_all[x], x)):
        tot_n = int(by_sym_all[sym])
        def_n = int(by_sym_def.get(sym, 0))
        opt_n = tot_n - def_n
        tag = " [1:4 0.50x SL]" if sym in FIVE_1TO4_INDICES else (" [1:2 default / 1:4 prop_all6]" if sym == "UKXGBP" else "")
        noun = "Model" if tot_n == 1 else "Models"
        if opt_n > 0:
            models_summary.append(f"{sym}{tag} ({tot_n} {noun}: {def_n} Default Active + {opt_n} Optional Overlap)")
        else:
            models_summary.append(f"{sym}{tag} ({tot_n} {noun}: {def_n} Default Active)")

    index_sl_policy = [
        {
            "symbol": sym,
            "default_sl_multiplier": 0.50 if sym in FIVE_1TO4_INDICES else 1.00,
            "prop_all6_sl_multiplier": 0.50,
            "rr_label": "1:4 (0.50x SL)" if sym in FIVE_1TO4_INDICES else "1:2 default (1:4 in prop_all6)",
            "max_lot_cap2": 2.0,
            "strategy_count": int(by_sym_all[sym]),
        }
        for sym in ALL_6_INDICES
    ]

    risk_scaling_tiers = [
        {
            "tier_id": "prop_uniform_025pct",
            "label": "Uniform 0.25% (Prop-Safe)",
            "profile_id": "v53_nonov_5idx14_ger40cap1_025pct",
            "index_1to4_risk_pct": 0.25,
            "fx_metal_ukxgbp_risk_pct": 0.25,
            "index_1to4_risk_mult": 1.0,
            "use_case": "Funded/evaluation prop challenges with 5% daily / 10% static drawdown limits.",
        },
        {
            "tier_id": "personal_balanced_0375pct",
            "label": "Balanced Personal (0.375% on 1:4 Indices / 0.25% FX+Gold+UKXGBP)",
            "profile_id": "v53_personal_idx0375pct_fx025pct",
            "index_1to4_risk_pct": 0.375,
            "fx_metal_ukxgbp_risk_pct": 0.25,
            "index_1to4_risk_mult": 1.5,
            "use_case": "Personal compounding accounts balancing higher Index CAGR against controlled DD.",
        },
        {
            "tier_id": "personal_iso_unit_050pct",
            "label": "Iso-Unit-Risk Personal (0.50% on 1:4 Indices / 0.25% FX+Gold+UKXGBP)",
            "profile_id": "v53_personal_idx050pct_fx025pct",
            "index_1to4_risk_pct": 0.50,
            "fx_metal_ukxgbp_risk_pct": 0.25,
            "index_1to4_risk_mult": 2.0,
            "use_case": "Personal accounts matching full 1.00x-SL unit risk budget on halved-SL 1:4 Indices.",
        },
    ]

    ccy46_guardrails = {
        "enabled": True,
        "corr_timeframe_minutes": 60,
        "corr_lookback_bars": 72,
        "min_overlap_bars": 24,
        "max_bar_cache": 500,
        "max_net_currency_slots": 4,
        "max_gross_currency_slots": 6,
        "corr_timing_threshold": 0.7,
        "corr_timing_cooldown_minutes": 0,
        "corr_adverse_threshold": 0.65,
        "corr_adverse_loss_pct": 50.0,
        "corr_cluster_threshold": 0.75,
        "max_correlated_cluster_slots": 2,
        "conflict_alert_threshold": 0.65,
        "enable_signal_ranking": True,
        "enable_lot_tapering": False,
        "enable_cluster_room_making": False,
    }

    res = sim_bundle["results"]
    p10 = sim_bundle["props_10"]

    profile_specs = (
        ("v53_nonov_5idx14_ger40cap1_025pct", "Default Recommended (45 Non-Overlapping, 5 Indices 1:4 CAP2, GER40 Cap=1, 0.25%)", "non_overlapping_default", 0.25, "five_1to4", 1.00, "CAP2", "none"),
        ("v53_all60_5idx14_ger40cap1_025pct", "All 60 Certified (5 Indices 1:4 CAP2, GER40 Cap=1, 0.25%)", "all_certified", 0.25, "five_1to4", 1.00, "CAP2", "none"),
        ("v53_prop_all6idx14_ger40cap1_025pct", "Prop Fortress (45 Non-Overlapping, All 6 Indices incl. UKXGBP 1:4 CAP2, GER40 Cap=1, 0.25%)", "non_overlapping_default", 0.25, "all_6_1to4", 0.50, "CAP2", "none"),
        ("v53_personal_idx0375pct_fx025pct", "Personal Balanced (45 Non-Overlapping, 5 Indices 1:4 @ 0.375%, FX/Gold/UKXGBP @ 0.25%)", "non_overlapping_default", 0.375, "five_1to4", 1.00, "CAP2", "none"),
        ("v53_personal_idx050pct_fx025pct", "Personal Iso-Unit-Risk (45 Non-Overlapping, 5 Indices 1:4 @ 0.50%, FX/Gold/UKXGBP @ 0.25%)", "non_overlapping_default", 0.50, "five_1to4", 1.00, "CAP2", "none"),
        ("v53_stacked_5idx14_xc8_renorm_025pct", "Stacked Cross-Market (45 Non-Overlapping, 5 Indices 1:4 + W11 Per-Cluster XC8 VETO_15_RENORM, 0.25%)", "non_overlapping_default", 0.25, "five_1to4", 1.00, "CAP2", "w11_per_cluster_xc8_veto15"),
    )

    verified_profiles: Dict[str, Any] = {}
    for pid, label, rmode, idx_rp, sl_mode, ukx_sl, max_lot_mode, veto_mode in profile_specs:
        verified_profiles[pid] = {
            "label": label,
            "roster_mode": rmode,
            "concurrency_cap": DEFAULT_CONCURRENCY_CAP,
            "lot_divisor": DEFAULT_LOT_DIVISOR,
            "risk_pct_per_r": DEFAULT_RISK_PCT_PER_R,
            "index_half_sl_risk_pct": idx_rp,
            "per_symbol_cap": DEFAULT_PER_SYMBOL_CAP,
            "per_symbol_cap_overrides": dict(DEFAULT_PER_SYMBOL_CAP_OVERRIDES),
            "per_asset_class_caps": dict(DEFAULT_ASSET_CLASS_CAPS),
            "index_sl_mode": sl_mode,
            "ukxgbp_sl_multiplier": ukx_sl,
            "max_lot_mode": max_lot_mode,
            "pretrade_veto_mode": veto_mode,
            "guards_1_to_8_enabled": True,
            "correlation_guardrails": dict(ccy46_guardrails),
            "verified_metrics": _compact_profile_verified_metrics(
                res[pid]["1x"], res[pid]["stress13x"], p10[pid]["1x"], p10[pid]["stress13x"],
            ),
        }

    lockout = _v51_lockout_symbols()
    cfg: Dict[str, Any] = {
        "active_version": "v5.3.0",
        "version_major": 5,
        "version_minor": 3,
        "version_patch": 0,
        "recommended_profile": "v53_nonov_5idx14_ger40cap1_025pct",
        "trade_prefix": "V53_",
        "strategy_engine": "v5.3",
        "strategies_manifest": "v5.3/DEPLOYED_FLEET_MANIFEST.json",
        "full_strategies_manifest": "v5.3/FLEET_MANIFEST.json",
        "meta_filters_manifest": "v5.3/models/V53_META_AND_CROSS_FILTERS.json",
        "deploy_engine_module": "ta_edge_sop.v53_deploy_engine",
        "runner_script": "production_deploy/mt5_live_runner.py",
        "runner_module": "mt5_live_runner",
        "symbols": active_symbols,
        "excluded_symbols_lockout": lockout,
        "deployed_at": generated_utc,
        "patch_description": (
            f"v5.3 Unified {len(strategies)}-Strategy / {len(active_symbols)}-Symbol Multi-Asset Fleet "
            f"({len(default_strats)} non-overlapping default active + {len(strategies) - len(default_strats)} "
            "optional overlapping peers toggleable in dashboard): 5 Equity Indices (DJI30, FRXEUR, GER40, HKXHKD, "
            "SPXUSD) upgraded to 0.50x SL CAP2 (1:4 R:R), UKXGBP/FX/Gold retained at 1.00x SL (1:2 R:R; UKXGBP "
            "optional 0.50x SL in prop_all6 profile), GER40 per_symbol_cap_override=1, concurrency_cap=24, "
            "per_asset_class_caps index=6, frozen Wave 11/12 cross-market meta-filters, and permanent lockout "
            f"for {', '.join(lockout)}."
        ),
        "champions_count": len(strategies),
        "default_enabled_champions_count": len(default_strats),
        "optional_overlapping_champions_count": len(strategies) - len(default_strats),
        "asset_class_strategy_counts": {ac: int(by_ac_all.get(ac, 0)) for ac in ASSET_CLASS_ORDER},
        "default_enabled_asset_class_counts": {ac: int(by_ac_def.get(ac, 0)) for ac in ASSET_CLASS_ORDER},
        "lot_divisor": DEFAULT_LOT_DIVISOR,
        "risk_pct_per_r": DEFAULT_RISK_PCT_PER_R,
        "concurrency_cap": DEFAULT_CONCURRENCY_CAP,
        "per_symbol_cap": DEFAULT_PER_SYMBOL_CAP,
        "per_symbol_cap_overrides": dict(DEFAULT_PER_SYMBOL_CAP_OVERRIDES),
        "per_asset_class_caps": dict(DEFAULT_ASSET_CLASS_CAPS),
        "index_sl_policy": index_sl_policy,
        "risk_scaling_tiers": risk_scaling_tiers,
        "broker_symbol_presets": build_broker_symbol_presets(),
        "dashboard_controls": {
            "allow_per_strategy_toggle": True,
            "allow_overlap_mode_switch": True,
            "active_roster_mode": "non_overlapping_default",
            "overlap_threshold_pct": 35.0,
            "roster_modes": {
                "non_overlapping_default": {
                    "description": "Recommended default: 45 <35% non-overlapping strategies active.",
                    "filter_rule": "strategy.enabled_by_default == true",
                    "active_count": len(default_strats),
                },
                "all_certified": {
                    "description": "All 60 certified strategies active concurrently under concurrency & symbol caps.",
                    "filter_rule": "all",
                    "active_count": len(strategies),
                },
                "strict_only": {
                    "description": "Conservative subset enabling only STRICT_DEPLOYABLE strategies.",
                    "filter_rule": "strategy.tier == 'STRICT_DEPLOYABLE'",
                    "active_count": len(strict_strats),
                },
                "custom_dashboard_selection": {
                    "description": "Operator-discretion mode honoring individual per-strategy toggles.",
                    "filter_rule": "dashboard_override",
                    "active_count": None,
                },
            },
            "strategy_enabled_overrides": [],
        },
        "risk_model": {
            "calibration_mode": (
                "v5.3 Equal-1R Calibration (0.25% Equity / Trade default | 5 Indices @ 0.50x SL CAP2 "
                "1:4 R:R | UKXGBP+FX+Gold @ 1.00x SL 1:2 R:R | GER40 Cap=1 | 24 Slots | CCY 4/6)"
            ),
            "target_portfolio_risk_pct": round(DEFAULT_RISK_PCT_PER_R * DEFAULT_CONCURRENCY_CAP, 2),
            "concurrency_cap": DEFAULT_CONCURRENCY_CAP,
            "risk_pct_per_r": DEFAULT_RISK_PCT_PER_R,
            "lot_divisor": DEFAULT_LOT_DIVISOR,
            "min_lot_size": 0.01,
            "per_symbol_cap": DEFAULT_PER_SYMBOL_CAP,
            "symbol_max_concurrent": DEFAULT_PER_SYMBOL_CAP,
            "per_symbol_cap_overrides": dict(DEFAULT_PER_SYMBOL_CAP_OVERRIDES),
            "per_asset_class_caps": dict(DEFAULT_ASSET_CLASS_CAPS),
            "asset_class_caps": dict(DEFAULT_ASSET_CLASS_CAPS),
            "strategy_uniqueness": True,
            "daily_max_trades_per_strategy": 1,
            "candle_cooldown_bars": 1,
            "symbol_candle_cooldown_bars": 1,
            "symbol_anti_clustering": True,
            "post_sl_symbol_cooldown_minutes": 30,
            "friday_cutoff_hour_utc": 19,
            "friday_cutoff_asset_classes": ["forex", "metal"],
            "clone_thesis_guard": True,
            "room_making_loss_50pct": True,
            "dynamic_scaling": True,
            "excluded_symbols_lockout": lockout,
            "correlation_guardrails": ccy46_guardrails,
        },
        "verified_profiles": verified_profiles,
        "models": models_summary,
    }
    return sanitize_zero_dollar_tree(cfg, drop_forbidden_keys=False)


def build_deployed_fleet_manifest(
    *,
    strategies: Sequence[Mapping[str, Any]],
    sim_bundle: Mapping[str, Any],
    generated_utc: str,
) -> Dict[str, Any]:
    default_strats = [s for s in strategies if bool(s["enabled_by_default"])]
    by_ac = Counter(str(s["asset_class"]).lower() for s in strategies)
    en_by_ac = Counter(str(s["asset_class"]).lower() for s in default_strats)
    by_tier = Counter(str(s["tier"]) for s in strategies)
    en_by_tier = Counter(str(s["tier"]) for s in default_strats)
    active_symbols = sorted({str(s["symbol"]).upper() for s in strategies})

    def _compact_port(pay_1x: Mapping[str, Any]) -> Dict[str, Any]:
        c = pay_1x["continuous_realized_r"]["scale_1x_025pct"]
        return {
            "full_total_r": float(c["total_r"]),
            "full_cagr_pct": float(c["cagr_pct"]),
            "full_max_dd_r": float(c["max_dd_r"]),
            "full_max_dd_pct": float(c["max_dd_pct"]),
            "full_calmar_r": float(c["calmar"]),
            "full_pf_r": float(c["profit_factor"]),
            "holdout_total_r": float(c["holdout_total_r"]),
            "holdout_calmar_r": float(c["holdout_calmar"]),
            "holdout_pf_r": float(c["holdout_pf"]),
        }

    # Drop verbose v53_metrics_* in DEPLOYED manifest to keep it lean (full detail in FLEET_MANIFEST)
    deployed_entries = [
        {k: v for k, v in s.items() if k not in ("v53_metrics_1x", "v53_metrics_stress13x")}
        for s in strategies
    ]

    out = {
        "schema": "trd_v5_3_deployed_fleet_dashboard_v1",
        "fleet_version": "5.3",
        "selection_policy": "dashboard_discretion",
        "active_roster_mode_default": "non_overlapping_default",
        "recommended_profile": "v53_nonov_5idx14_ger40cap1_025pct",
        "overlap_threshold_pct": 35.0,
        "generated_utc": generated_utc,
        "lot_divisor": DEFAULT_LOT_DIVISOR,
        "risk_pct_per_r": DEFAULT_RISK_PCT_PER_R,
        "concurrency_cap": DEFAULT_CONCURRENCY_CAP,
        "per_symbol_cap": DEFAULT_PER_SYMBOL_CAP,
        "per_symbol_cap_overrides": dict(DEFAULT_PER_SYMBOL_CAP_OVERRIDES),
        "per_asset_class_caps": dict(DEFAULT_ASSET_CLASS_CAPS),
        "total_certified_strategy_count": len(deployed_entries),
        "deployed_strategy_count": len(deployed_entries),
        "default_enabled_strategy_count": len(default_strats),
        "optional_overlapping_strategy_count": len(deployed_entries) - len(default_strats),
        "active_symbols_count": len(active_symbols),
        "active_symbols": active_symbols,
        "per_asset_class_counts": {ac: int(by_ac.get(ac, 0)) for ac in ASSET_CLASS_ORDER},
        "default_enabled_per_asset_class_counts": {ac: int(en_by_ac.get(ac, 0)) for ac in ASSET_CLASS_ORDER},
        "per_tier_counts": dict(sorted(by_tier.items())),
        "default_enabled_per_tier_counts": dict(sorted(en_by_tier.items())),
        "per_symbol_counts": _build_per_symbol_counts(strategies),
        "portfolio_metrics_v53_nonov_default": _compact_port(sim_bundle["results"]["v53_nonov_5idx14_ger40cap1_025pct"]["1x"]),
        "portfolio_metrics_v53_all60": _compact_port(sim_bundle["results"]["v53_all60_5idx14_ger40cap1_025pct"]["1x"]),
        "strategies": deployed_entries,
    }
    return sanitize_zero_dollar_tree(out, drop_forbidden_keys=False)


def build_full_fleet_manifest(
    *,
    strategies: Sequence[Mapping[str, Any]],
    generated_utc: str,
) -> Dict[str, Any]:
    by_ac = Counter(str(s["asset_class"]).lower() for s in strategies)
    by_tier = Counter(str(s["tier"]) for s in strategies)
    active_symbols = sorted({str(s["symbol"]).upper() for s in strategies})

    def _ac_block(ac: str, status: str) -> Dict[str, Any]:
        syms = sorted({str(s["symbol"]).upper() for s in strategies if str(s["asset_class"]).lower() == ac})
        return {
            "status": status,
            "strategy_count": int(by_ac.get(ac, 0)),
            "symbols_active": syms,
        }

    out = {
        "schema": "trd_v5_3_multiasset_deployable",
        "fleet_version": "5.3",
        "updated_utc": generated_utc,
        "account_basis_units": ACCOUNT_BASIS_UNITS,
        "lot_basis": LOT_BASIS,
        "excluded_symbols_lockout": _v51_lockout_symbols(),
        "asset_classes": {
            "forex": _ac_block("forex", "CERTIFIED_BASELINE_1TO2"),
            "metal": _ac_block("metal", "CERTIFIED_BASELINE_1TO2"),
            "index": _ac_block("index", "CERTIFIED_HYBRID_5X_1TO4_UKX_1TO2"),
            "stock": _ac_block("stock", "NO_ACTIVE_STRATEGIES"),
        },
        "summary": {
            "total_strategies": len(strategies),
            "default_enabled_strategies": sum(1 for s in strategies if bool(s["enabled_by_default"])),
            "optional_overlapping_strategies": sum(1 for s in strategies if not bool(s["enabled_by_default"])),
            "active_symbols_count": len(active_symbols),
            "active_symbols": active_symbols,
            "by_asset_class": {ac: int(by_ac.get(ac, 0)) for ac in ASSET_CLASS_ORDER},
            "by_tier": dict(sorted(by_tier.items())),
        },
        "per_symbol_counts": _build_per_symbol_counts(strategies),
        "strategies": list(strategies),
    }
    return sanitize_zero_dollar_tree(out, drop_forbidden_keys=False)


def build_portfolio_10yr_report(
    *,
    strategies: Sequence[Mapping[str, Any]],
    sim_bundle: Mapping[str, Any],
    generated_utc: str,
) -> Dict[str, Any]:
    res = sim_bundle["results"]
    p10 = sim_bundle["props_10"]
    p8 = sim_bundle["props_8"]

    def _profile_block(pid: str) -> Dict[str, Any]:
        return {
            "profile_id": pid,
            "pass_1x": res[pid]["1x"],
            "pass_stress13x": res[pid]["stress13x"],
            "prop_challenge_10_5_10": {
                "pass_1x": p10[pid]["1x"],
                "pass_stress13x": p10[pid]["stress13x"],
            },
            "prop_challenge_8_5_10": {
                "pass_1x": p8[pid]["1x"],
                "pass_stress13x": p8[pid]["stress13x"],
            },
            "summary_compact": _compact_profile_verified_metrics(
                res[pid]["1x"], res[pid]["stress13x"], p10[pid]["1x"], p10[pid]["stress13x"],
            ),
        }

    ladder_ids = (
        "v53_nonov_5idx14_ger40cap1_025pct",
        "v53_personal_idx0375pct_fx025pct",
        "v53_personal_idx050pct_fx025pct",
    )
    risk_ladder = [
        {
            "profile_id": pid,
            "index_1to4_risk_pct": rp,
            "fx_metal_ukxgbp_risk_pct": 0.25,
            "index_1to4_risk_mult": round(rp / 0.25, 2),
            "metrics": _compact_profile_verified_metrics(
                res[pid]["1x"], res[pid]["stress13x"], p10[pid]["1x"], p10[pid]["stress13x"],
            ),
        }
        for pid, rp in zip(ladder_ids, (0.25, 0.375, 0.50))
    ]

    report = {
        "schema": "trd_v5_3_portfolio_10yr_report_v1",
        "fleet_version": "5.3",
        "generated_utc": generated_utc,
        "recommended_profile": "v53_nonov_5idx14_ger40cap1_025pct",
        "split_definition": "Centered 100/100/100 Dual-Era (era_2015_2019 + era_2021_2026; Weeks 1..100 + 201..300 Discovery, Weeks 101..200 Quarantined Blind Holdout)",
        "risk_model_defaults": {
            "lot_divisor": DEFAULT_LOT_DIVISOR,
            "risk_pct_per_r": DEFAULT_RISK_PCT_PER_R,
            "concurrency_cap": DEFAULT_CONCURRENCY_CAP,
            "per_symbol_cap": DEFAULT_PER_SYMBOL_CAP,
            "per_symbol_cap_overrides": dict(DEFAULT_PER_SYMBOL_CAP_OVERRIDES),
            "per_asset_class_caps": dict(DEFAULT_ASSET_CLASS_CAPS),
            "currency_net_cap": 4,
            "currency_gross_cap": 6,
            "post_sl_symbol_cooldown_minutes": 30,
            "friday_cutoff_hour_utc": 19,
            "lot_quantization_note": (
                "Fractional and tiered risk multipliers (1.50x = 0.375%, 2.00x = 0.50%, RENORM) "
                "are re-quantized to 0.01-lot increments post-sweep assuming live max_lot scales "
                "proportionally with equity and risk_pct."
            ),
        },
        "active_symbols": list(ACTIVE_SYMBOLS_15),
        "excluded_symbols_lockout": _v51_lockout_symbols(),
        "per_symbol_counts": _build_per_symbol_counts(strategies),
        "parity_audits_vs_wave12": sim_bundle["parity_checks"],
        "index_cap_4_vs_6_sensitivity": sim_bundle["idx_cap_sensitivity"],
        "peer_join_coverage_summary": sim_bundle["cov_audits"],
        "baseline_v52_1to2_comparison": _profile_block(BASELINE_PROFILE_ID),
        "profiles": {pid: _profile_block(pid) for pid in PROFILE_IDS_ORDER},
        "supplementary_comparisons": {
            SUPPLEMENT_W12_STACK_ID: _profile_block(SUPPLEMENT_W12_STACK_ID),
        },
        "index_risk_scaling_ladder": risk_ladder,
        "per_symbol_breakdown_nonov_default": {
            "pass_1x": sim_bundle["nonov_sym_breakdown"]["1x"],
            "pass_stress13x": sim_bundle["nonov_sym_breakdown"]["stress13x"],
        },
        "per_symbol_breakdown_all60": {
            "pass_1x": sim_bundle["all60_sym_breakdown"]["1x"],
            "pass_stress13x": sim_bundle["all60_sym_breakdown"]["stress13x"],
        },
    }
    return sanitize_zero_dollar_tree(report, drop_forbidden_keys=False)


# ---------------------------------------------------------------------------
# Markdown Builders (STRICT ZERO Currency Characters!)
# ---------------------------------------------------------------------------
def _fmt_profile_row(pid: str, sm: Mapping[str, Any]) -> str:
    p_full = sm["prop_10_5_10_full_1x_div3"]
    p_ho = sm["prop_10_5_10_holdout_1x_div3"]
    return (
        f"| `{pid}` | {sm['trades_1x']:,} | {sm['total_r']:+.1f}R | {sm['max_dd_pct']:.2f}% | "
        f"{sm['calmar_r']:.2f} | {sm['profit_factor_r']:.3f} | "
        f"{sm['holdout_total_r']:+.1f}R | {sm['holdout_dd_pct']:.2f}% | **{sm['holdout_calmar_r']:.2f}** | "
        f"{sm['holdout_era1_calmar']:.2f}/{sm['holdout_era2_calmar']:.2f} | "
        f"{sm['stress13x_holdout_total_r']:+.1f}R | {sm['stress13x_holdout_calmar_r']:.2f} | "
        f"{p_full['both_pass_rate_pct']:.1f}% ({p_full['median_days_to_both']:.0f}d) | "
        f"{p_ho['both_pass_rate_pct']:.1f}% ({p_ho['median_days_to_both']:.0f}d) |"
    )


def build_handoff_markdown(
    *,
    deployed_config: Mapping[str, Any],
    deployed_manifest: Mapping[str, Any],
    portfolio_report: Mapping[str, Any],
) -> str:
    base_sm = portfolio_report["baseline_v52_1to2_comparison"]["summary_compact"]
    profs = portfolio_report["profiles"]
    rec_id = "v53_nonov_5idx14_ger40cap1_025pct"
    rec_sm = profs[rec_id]["summary_compact"]
    lockout_str = ", ".join(deployed_config["excluded_symbols_lockout"])

    lines: List[str] = [
        "# TRD `v5.3` Production Deployment Handoff & Change Specification",
        "",
        "> **Purpose**: Operator & `H1-ONLINE` / `production_deploy/mt5_live_runner.py` integration guide for the verified **`v5.3`** hybrid multi-asset fleet (`60` certified strategies, `45` non-overlapping default active, `15` symbols).",
        "> **Artifacts**: [`deployed_config.json`](deployed_config.json) | [`DEPLOYED_FLEET_MANIFEST.json`](DEPLOYED_FLEET_MANIFEST.json) | [`FLEET_MANIFEST.json`](FLEET_MANIFEST.json) | [`PORTFOLIO_10YR_REPORT.json`](PORTFOLIO_10YR_REPORT.json) | [`models/V53_META_AND_CROSS_FILTERS.json`](models/V53_META_AND_CROSS_FILTERS.json)",
        "> **Units Policy**: Strictly **Pips, R-Multiples, Lots, and Percentage Returns** (ZERO currency symbols anywhere in `v5.3/`).",
        "",
        "---",
        "",
        "## 1. Executive Upgrade Summary (`v5.2` `1:2` Baseline -> `v5.3` Hybrid `1:4` Indices)",
        "",
        f"- **Default Recommended Profile**: `{rec_id}` (`45` `<35%` non-overlapping strategies active, `5` Indices `DJI30, FRXEUR, GER40, HKXHKD, SPXUSD` at `0.50x SL CAP2`, `UKXGBP` + FX + Gold at `1.00x SL`, `GER40` `per_symbol_cap=1`, `per_asset_class_caps index=6`, `concurrency_cap=24`, `0.25%` uniform risk).",
        f"- **Full 10.73yr Improvement vs `v5.2` `1:2` Baseline**: `{base_sm['total_r']:+.1f}R` (Calmar `{base_sm['calmar_r']:.2f}`) -> **`{rec_sm['total_r']:+.1f}R`** (Calmar **`{rec_sm['calmar_r']:.2f}`**, Max DD `{rec_sm['max_dd_pct']:.2f}%`, PF `{rec_sm['profit_factor_r']:.3f}`).",
        f"- **Quarantined Blind Holdout (`1x`)**: `{base_sm['holdout_total_r']:+.1f}R` (Calmar `{base_sm['holdout_calmar_r']:.2f}`) -> **`{rec_sm['holdout_total_r']:+.1f}R`** (Calmar **`{rec_sm['holdout_calmar_r']:.2f}`**, E1/E2 `{rec_sm['holdout_era1_calmar']:.2f}/{rec_sm['holdout_era2_calmar']:.2f}`).",
        f"- **`1.30x` Stress Spread Blind Holdout**: `{base_sm['stress13x_holdout_total_r']:+.1f}R` (Calmar `{base_sm['stress13x_holdout_calmar_r']:.2f}`) -> **`{rec_sm['stress13x_holdout_total_r']:+.1f}R`** (Calmar **`{rec_sm['stress13x_holdout_calmar_r']:.2f}`**).",
        f"- **Permanent Lockout**: `{lockout_str}` enforced in config, manifests, and `V53DeploymentEngine`.",
        "",
        "---",
        "",
        "## 2. Verified Profile Matrix (All Metrics Computed by Exact Simulation, `0.25%` Base Risk)",
        "",
        "| Profile | 10yr Trades | 10yr R | 10yr DD% | 10yr Cal | 10yr PF | HO 1x R | HO 1x DD% | HO 1x Cal | E1/E2 Cal | HO s13x R | HO s13x Cal | 2-Step 10/5/10 Full | 2-Step 10/5/10 HO |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        _fmt_profile_row(BASELINE_PROFILE_ID, base_sm),
    ]
    for pid in PROFILE_IDS_ORDER:
        lines.append(_fmt_profile_row(pid, profs[pid]["summary_compact"]))

    supp_sm = portfolio_report["supplementary_comparisons"][SUPPLEMENT_W12_STACK_ID]["summary_compact"]
    lines.extend([
        "",
        f"*Supplementary Wave 12 SL050-retrained comparison*: `{SUPPLEMENT_W12_STACK_ID}` -> Full `{supp_sm['total_r']:+.1f}R` (Calmar `{supp_sm['calmar_r']:.2f}`), HO `1x` `{supp_sm['holdout_total_r']:+.1f}R` (Calmar `{supp_sm['holdout_calmar_r']:.2f}`, E1/E2 `{supp_sm['holdout_era1_calmar']:.2f}/{supp_sm['holdout_era2_calmar']:.2f}`), HO `s13x` `{supp_sm['stress13x_holdout_total_r']:+.1f}R` (Calmar `{supp_sm['stress13x_holdout_calmar_r']:.2f}`).",
        "",
        "### Prop vs Personal Risk Ladder (`1:4` Indices Tiering)",
        "",
        "| Tier Profile | 1:4 Index Risk | FX/Gold/UKXGBP Risk | 10yr R | 10yr DD% | HO 1x R | HO 1x DD% | HO 1x Cal | 10/5/10 Full Pass (Days) | 10/5/10 HO Pass (Days) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for row in portfolio_report["index_risk_scaling_ladder"]:
        m = row["metrics"]
        pf = m["prop_10_5_10_full_1x_div3"]
        ph = m["prop_10_5_10_holdout_1x_div3"]
        lines.append(
            f"| `{row['profile_id']}` | `{row['index_1to4_risk_pct']:.3f}%` | `{row['fx_metal_ukxgbp_risk_pct']:.2f}%` | "
            f"{m['total_r']:+.1f}R | {m['max_dd_pct']:.2f}% | {m['holdout_total_r']:+.1f}R | "
            f"{m['holdout_dd_pct']:.2f}% | {m['holdout_calmar_r']:.2f} | "
            f"{pf['both_pass_rate_pct']:.1f}% ({pf['median_days_to_both']:.0f}d) | "
            f"{ph['both_pass_rate_pct']:.1f}% ({ph['median_days_to_both']:.0f}d) |"
        )

    lines.extend([
        "",
        "### Parity Audit vs Frozen Wave 12 Report (`index_cap=4`)",
        "",
        "| Check | Ref HO Calmar | Got HO Calmar | Abs Diff Calmar | Abs Diff R | Passed |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ])
    for k, v in portfolio_report["parity_audits_vs_wave12"].items():
        lines.append(
            f"| `{k}` | {v['ref_ho_calmar']:.4f} | {v['got_ho_calmar']:.4f} | "
            f"{v['abs_diff_ho_calmar']:.6f} | {v['abs_diff_ho_total_r']:.6f} | `{v['passed']}` |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 3. Fleet Composition & Index SL Policy (`15` Active Symbols)",
        "",
        "| Symbol | Asset Class | Total | Default Active | Optional Overlap | Default SL Mult | Prop All-6 SL Mult |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
    ])
    for sc in deployed_manifest["per_symbol_counts"]:
        lines.append(
            f"| `{sc['symbol']}` | `{sc['asset_class']}` | {sc['total_strategy_count']} | "
            f"{sc['default_enabled_count']} | {sc['optional_overlapping_count']} | "
            f"`{sc['sl_multiplier_default']:.2f}x` | `{sc['sl_multiplier_prop_all6']:.2f}x` |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 4. Broker Symbol Mapping Reference (`deployed_config.json -> broker_symbol_presets`)",
        "",
        "| Canonical | `deriv_mt5` | `ftmo_mt5` | `the5ers_mt5` | `canonical_raw` |",
        "| :--- | :--- | :--- | :--- | :--- |",
    ])
    bmap: Dict[str, Dict[str, str]] = {}
    for preset in deployed_config["broker_symbol_presets"]:
        bid = preset["broker_id"]
        bmap[bid] = {m["symbol"]: m["broker_symbol"] for m in preset["mappings"]}
    for sym in ACTIVE_SYMBOLS_15:
        lines.append(
            f"| `{sym}` | `{bmap['deriv_mt5'][sym]}` | `{bmap['ftmo_mt5'][sym]}` | "
            f"`{bmap['the5ers_mt5'][sym]}` | `{bmap['canonical_raw'][sym]}` |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 5. `ta_edge_sop.v53_deploy_engine` & `mt5_live_runner.py` Integration",
        "",
        "```python",
        "from ta_edge_sop.v53_deploy_engine import V53DeploymentEngine",
        "",
        "engine = V53DeploymentEngine(",
        "    config_path='v5.3/deployed_config.json',",
        "    manifest_path='v5.3/DEPLOYED_FLEET_MANIFEST.json',",
        "    meta_filters_path='v5.3/models/V53_META_AND_CROSS_FILTERS.json',",
        "    profile_id='v53_nonov_5idx14_ger40cap1_025pct',",
        "    broker_preset='deriv_mt5',",
        ")",
        "strategies = engine.load_active_strategies()",
        "# sl_pips returned by strategy.generate_signals(ticks) is ALREADY scaled by sl_multiplier.",
        "# NEVER multiply sl_pips by 0.50 a second time inside compute_order_plan!",
        "```",
        "",
        "### Important Live Execution Guardrails",
        "1. **No Double-Halving of SL**: `v5.3/strategies/` multiplies positive `sl_arr` at the final return of `generate_signals(ticks)` by `self.sl_multiplier` (`0.50` on the 5 `1:4` Indices). Pass `sl_is_already_scaled=True` (default) to `compute_order_plan`.",
        "2. **`GER40` Cap Override**: Always enforce `per_symbol_cap_overrides: {\"GER40\": 1}` (all other symbols allow `2` concurrent open trades).",
        "3. **Portfolio Caps**: `concurrency_cap=24`, `per_asset_class_caps={\"forex\": 20, \"index\": 6, \"metal\": 3, \"stock\": 6}`, `max_net_currency_slots=4`, `max_gross_currency_slots=6`, `post_sl_symbol_cooldown_minutes=30`, Friday `19:00 UTC` cutoff for `forex` and `metal`.",
        "4. **Equity-Scaled `max_lot`**: For compounding live accounts (`> 30,000` units) or personal tiered risk (`0.375%` / `0.50%`), set `scale_max_lot_with_equity=True` so lot sizing is not artificially clamped at `2.00` lots.",
        "",
        "---",
        "",
        "## 6. Operator Pre-Flight Verification Checklist",
        "",
        "1. Run `.venv\\Scripts\\python.exe -u scripts/build_v53_deployment_handoff.py --verify-only` (confirm exit `0`, zero currency symbols, zero forbidden JSON keys, all `15` symbols present, `60/60` strategy files resolved).",
        "2. Run `.venv\\Scripts\\python.exe -u -m ta_edge_sop.v53_deploy_engine --self-test` (confirm lot quantization, non-double-halving SL, `GER40` cap=1, CCY 4/6, lockout, and meta-filter parity).",
        "3. Verify MT5 broker symbol mapping (`deriv_mt5` / `ftmo_mt5` / `the5ers_mt5`) against live `MarketWatch` before routing orders.",
        "4. Confirm account currency tick-value conversion on the broker terminal for all `6` Indices (`DJI30, FRXEUR, GER40, HKXHKD, SPXUSD, UKXGBP`) and `XAUUSD`.",
        "5. Confirm `mt5_live_runner.py` reads `v5.3/deployed_config.json` with `active_version: \"v5.3.0\"` and `trade_prefix: \"V53_\"` and starts cleanly in shadow/dry-run mode first.",
        "",
    ])
    return "\n".join(lines).replace(chr(36), "")


def build_readme_markdown(
    *,
    deployed_manifest: Mapping[str, Any],
    portfolio_report: Mapping[str, Any],
) -> str:
    rec = portfolio_report["profiles"]["v53_nonov_5idx14_ger40cap1_025pct"]["summary_compact"]
    p3 = portfolio_report["profiles"]["v53_prop_all6idx14_ger40cap1_025pct"]["summary_compact"]
    p5 = portfolio_report["profiles"]["v53_personal_idx050pct_fx025pct"]["summary_compact"]
    lines = [
        "# TRD `v5.3` Multi-Asset Deployment Bundle",
        "",
        "Production-ready `v5.3` fleet containing **`60` certified strategies** (`45` `<35%` non-overlapping default active + `15` optional overlapping peers) across **`15` active symbols** (`38` Forex, `19` Equity Index, `3` Gold).",
        "",
        "## Key Headline Numbers (Simulated Exact, `0.25%` Base Risk)",
        "",
        f"- **Default (`v53_nonov_5idx14_ger40cap1_025pct`)**: 10.73yr **`{rec['total_r']:+.1f}R`** (Calmar `{rec['calmar_r']:.2f}`, DD `{rec['max_dd_pct']:.2f}%`) | Blind Holdout `1x` **`{rec['holdout_total_r']:+.1f}R`** (Calmar **`{rec['holdout_calmar_r']:.2f}`**) | `1.30x` Stress HO `{rec['stress13x_holdout_total_r']:+.1f}R` (Calmar `{rec['stress13x_holdout_calmar_r']:.2f}`)",
        f"- **Prop Fortress (`v53_prop_all6idx14_ger40cap1_025pct`)**: Blind Holdout `1x` **`{p3['holdout_total_r']:+.1f}R`** (Calmar **`{p3['holdout_calmar_r']:.2f}`**, DD `{p3['holdout_dd_pct']:.2f}%`)",
        f"- **Personal Iso-Unit (`v53_personal_idx050pct_fx025pct`)**: 10.73yr **`{p5['total_r']:+.1f}R`** | Blind Holdout `1x` **`{p5['holdout_total_r']:+.1f}R`** (Calmar `{p5['holdout_calmar_r']:.2f}`, DD `{p5['holdout_dd_pct']:.2f}%`)",
        "",
        "## Bundle Contents",
        "",
        "| File | Purpose |",
        "| :--- | :--- |",
        "| [`deployed_config.json`](deployed_config.json) | Live config for `mt5_live_runner.py` & `V53DeploymentEngine` (`6` verified profiles, broker presets, risk tiers, caps, lockouts) |",
        "| [`DEPLOYED_FLEET_MANIFEST.json`](DEPLOYED_FLEET_MANIFEST.json) | Dashboard-discretion manifest (`45` default active + `15` optional overlapping peers with exact overlap links) |",
        "| [`FLEET_MANIFEST.json`](FLEET_MANIFEST.json) | Full `60`-strategy manifest with per-strategy 10.73yr & Dual-Era Blind Holdout `1x` / `stress13x` metrics |",
        "| [`PORTFOLIO_10YR_REPORT.json`](PORTFOLIO_10YR_REPORT.json) | Complete simulated metrics for all `6` profiles, `v5.2` `1:2` baseline, risk ladder, and 2-Step `10/5/10` prop challenges |",
        "| [`V5_3_DEPLOYMENT_HANDOFF.md`](V5_3_DEPLOYMENT_HANDOFF.md) | Operator & live deployment handoff specification and pre-flight checklist |",
        "| `strategies/<SYMBOL>/<STRATEGY_ID>.py` | `60` standalone Python strategies (`16` at `sl_multiplier=0.50`, `44` at `1.00`) |",
        "| `models/V53_META_AND_CROSS_FILTERS.json` | Frozen Discovery-trained Wave 10/11/12 cross-market meta-filter models and rules |",
        "",
        "## Quick Verification",
        "",
        "```powershell",
        '[Environment]::SetEnvironmentVariable("OPENBLAS_NUM_THREADS","1"); [Environment]::SetEnvironmentVariable("MKL_NUM_THREADS","1"); [Environment]::SetEnvironmentVariable("OMP_NUM_THREADS","1")',
        ".venv\\Scripts\\python.exe -u scripts/build_v53_deployment_handoff.py --verify-only",
        "```",
        "",
        f"Active Symbols ({deployed_manifest['active_symbols_count']}): `" + "`, `".join(deployed_manifest["active_symbols"]) + "`.",
        "",
    ]
    return "\n".join(lines).replace(chr(36), "")


# ---------------------------------------------------------------------------
# Verifier (`--verify-only`)
# ---------------------------------------------------------------------------
def verify_v53_artifacts(
    v53_dir: Path,
    *,
    root_dir: Path = ROOT_DIR,
    require_strategies: bool = False,
) -> Dict[str, Any]:
    required_files = (
        v53_dir / "deployed_config.json",
        v53_dir / "DEPLOYED_FLEET_MANIFEST.json",
        v53_dir / "FLEET_MANIFEST.json",
        v53_dir / "PORTFOLIO_10YR_REPORT.json",
        v53_dir / "V5_3_DEPLOYMENT_HANDOFF.md",
        v53_dir / "README.md",
    )
    for fp in required_files:
        if not fp.is_file():
            raise FileNotFoundError(f"Missing required v5.3 artifact: {fp}")
        raw = fp.read_text(encoding="utf-8")
        if chr(36) in raw:
            raise AssertionError(f"Forbidden currency char found in {fp}")
        if fp.suffix == ".json":
            _assert_no_nonfinite_json(raw, fp.name)
            parsed = json.loads(raw)
            assert_zero_dollar_tree(parsed, fp.name)

    cfg = _read_json_required(v53_dir / "deployed_config.json")
    dep = _read_json_required(v53_dir / "DEPLOYED_FLEET_MANIFEST.json")
    full = _read_json_required(v53_dir / "FLEET_MANIFEST.json")
    rep = _read_json_required(v53_dir / "PORTFOLIO_10YR_REPORT.json")

    expected_syms = set(ACTIVE_SYMBOLS_15)
    for label, obj in (
        ("deployed_config", cfg),
        ("DEPLOYED_FLEET_MANIFEST", dep),
        ("FLEET_MANIFEST", full),
        ("PORTFOLIO_10YR_REPORT", rep),
    ):
        found_syms = _extract_symbol_values(obj)
        # Also include list fields named symbols/active_symbols
        for k in ("symbols", "active_symbols"):
            if isinstance(obj.get(k), list):
                found_syms.update(str(x).upper() for x in obj[k])
        missing = sorted(expected_syms - found_syms)
        if missing:
            raise AssertionError(f"{label} missing active symbols after serialization: {missing}")

    # Verify exact counts & profile keys
    strats = dep.get("strategies") or []
    assert len(strats) == 60, f"Expected 60 strategies, got {len(strats)}"
    assert len(full.get("strategies") or []) == 60
    assert sum(1 for s in strats if s.get("enabled_by_default")) == 45
    assert sum(1 for s in strats if not s.get("enabled_by_default")) == 15
    assert sum(1 for s in strats if s.get("tier") == "STRICT_DEPLOYABLE") == 23
    assert sum(1 for s in strats if abs(float(s.get("sl_multiplier", 0.0)) - 0.50) < 1e-9) == 16
    assert sum(1 for s in strats if abs(float(s.get("sl_multiplier", 0.0)) - 1.00) < 1e-9) == 44
    assert sum(1 for s in strats if s.get("asset_class") == "index") == 19
    assert sum(1 for s in strats if s.get("asset_class") == "metal") == 3
    assert sum(1 for s in strats if s.get("asset_class") == "forex") == 38
    assert cfg["per_symbol_cap_overrides"] == {"GER40": 1}
    assert cfg["per_asset_class_caps"] == {"forex": 20, "stock": 6, "index": 6, "metal": 3}
    for pid in PROFILE_IDS_ORDER:
        assert pid in cfg["verified_profiles"], f"Missing profile in deployed_config: {pid}"
        assert pid in rep["profiles"], f"Missing profile in PORTFOLIO_10YR_REPORT: {pid}"

    # Verify optional overlap linkage across all 15 optional peers
    for s in strats:
        if not s.get("enabled_by_default"):
            assert s.get("overlaps_with_primary_id"), f"Missing overlaps_with_primary_id on {s['strategy_id']}"

    # Verify strategy files on disk if v5.3/strategies/ exists
    strat_dir = v53_dir / "strategies"
    disk_checked = False
    disk_missing: List[str] = []
    if strat_dir.is_dir():
        disk_checked = True
        for s in strats:
            rel = str(s["file"])
            if not (root_dir / rel).is_file():
                disk_missing.append(rel)
        if disk_missing:
            raise AssertionError(f"Strategy file(s) missing on disk ({len(disk_missing)}): {disk_missing[:5]}")
    elif require_strategies:
        raise FileNotFoundError(f"Missing strategies directory: {strat_dir}")

    return {
        "files_verified": len(required_files),
        "zero_currency_char": True,
        "zero_forbidden_keys": True,
        "active_symbols_verified": len(expected_syms),
        "strategy_count": len(strats),
        "default_enabled": 45,
        "optional_overlap": 15,
        "strict_only": 23,
        "profiles_verified": len(PROFILE_IDS_ORDER),
        "strategies_disk_checked": disk_checked,
        "strategies_disk_note": "60/60 matched on disk" if disk_checked else "skipped (v5.3/strategies/ not present yet)",
    }


# ---------------------------------------------------------------------------
# Main Build Orchestrator
# ---------------------------------------------------------------------------
def build_v53_deployment_handoff(
    *,
    root_dir: Path = ROOT_DIR,
    v53_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    target_dir = Path(v53_dir) if v53_dir is not None else (Path(root_dir) / "v5.3")
    generated_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    sim_bundle = run_all_exact_simulations(Path(root_dir))
    strategies = build_strategy_records(root_dir=Path(root_dir), sim_bundle=sim_bundle)
    deployed_config = build_deployed_config(
        strategies=strategies, sim_bundle=sim_bundle, generated_utc=generated_utc,
    )
    deployed_manifest = build_deployed_fleet_manifest(
        strategies=strategies, sim_bundle=sim_bundle, generated_utc=generated_utc,
    )
    full_manifest = build_full_fleet_manifest(
        strategies=strategies, generated_utc=generated_utc,
    )
    portfolio_report = build_portfolio_10yr_report(
        strategies=strategies, sim_bundle=sim_bundle, generated_utc=generated_utc,
    )
    handoff_md = build_handoff_markdown(
        deployed_config=deployed_config,
        deployed_manifest=deployed_manifest,
        portfolio_report=portfolio_report,
    )
    readme_md = build_readme_markdown(
        deployed_manifest=deployed_manifest,
        portfolio_report=portfolio_report,
    )

    _atomic_write_json(target_dir / "deployed_config.json", deployed_config)
    _atomic_write_json(target_dir / "DEPLOYED_FLEET_MANIFEST.json", deployed_manifest)
    _atomic_write_json(target_dir / "FLEET_MANIFEST.json", full_manifest)
    _atomic_write_json(target_dir / "PORTFOLIO_10YR_REPORT.json", portfolio_report)
    _atomic_write_text(target_dir / "V5_3_DEPLOYMENT_HANDOFF.md", handoff_md)
    _atomic_write_text(target_dir / "README.md", readme_md)

    ver = verify_v53_artifacts(target_dir, root_dir=Path(root_dir), require_strategies=False)
    cur_rss, peak_rss = wbv2._process_memory_mb()
    elapsed = time.perf_counter() - t0
    return {
        "verification": ver,
        "parity_audits": sim_bundle["parity_checks"],
        "idx_cap_sensitivity": sim_bundle["idx_cap_sensitivity"],
        "profiles_compact": {
            pid: deployed_config["verified_profiles"][pid]["verified_metrics"]
            for pid in PROFILE_IDS_ORDER
        },
        "baseline_compact": portfolio_report["baseline_v52_1to2_comparison"]["summary_compact"],
        "supp_w12_compact": portfolio_report["supplementary_comparisons"][SUPPLEMENT_W12_STACK_ID]["summary_compact"],
        "elapsed_sec": round(elapsed, 2),
        "rss_mb": round(cur_rss, 2),
        "peak_rss_mb": round(peak_rss, 2),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Build and verify v5.3 zero-currency deployment artifacts.")
    p.add_argument("--root-dir", type=Path, default=ROOT_DIR)
    p.add_argument("--v53-dir", type=Path, default=None)
    p.add_argument("--verify-only", action="store_true", help="Verify existing v5.3 artifacts without rebuilding.")
    p.add_argument("--require-strategies", action="store_true", help="Fail --verify-only if v5.3/strategies/ is missing.")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    v53_dir = Path(args.v53_dir) if args.v53_dir is not None else (Path(args.root_dir) / "v5.3")
    if args.verify_only:
        ver = verify_v53_artifacts(v53_dir, root_dir=Path(args.root_dir), require_strategies=bool(args.require_strategies))
        print(f"[V5.3 VERIFY PASS] {json.dumps(ver)}", flush=True)
        return 0

    out = build_v53_deployment_handoff(root_dir=Path(args.root_dir), v53_dir=v53_dir)
    print(f"[V5.3 BUILT] elapsed={out['elapsed_sec']}s rss={out['rss_mb']}MB peak_rss={out['peak_rss_mb']}MB", flush=True)
    print(f"[V5.3 VERIFY] {json.dumps(out['verification'])}", flush=True)
    print(f"[V5.3 PARITY] {json.dumps(out['parity_audits'])}", flush=True)
    print(f"[V5.3 IDX_CAP] {json.dumps(out['idx_cap_sensitivity'])}", flush=True)
    print("[V5.3 BASELINE v5.2 1:2]", flush=True)
    b = out["baseline_compact"]
    print(f"  {BASELINE_PROFILE_ID}: 10yrR={b['total_r']:+.1f} DD={b['max_dd_pct']:.2f}% Cal={b['calmar_r']:.2f} | HO1xR={b['holdout_total_r']:+.1f} HO1xCal={b['holdout_calmar_r']:.2f} | HOs13R={b['stress13x_holdout_total_r']:+.1f} HOs13Cal={b['stress13x_holdout_calmar_r']:.2f} | 10/5/10_F={b['prop_10_5_10_full_1x_div3']['both_pass_rate_pct']:.1f}% HO={b['prop_10_5_10_holdout_1x_div3']['both_pass_rate_pct']:.1f}%", flush=True)
    print("[V5.3 PROFILES]", flush=True)
    for pid, sm in out["profiles_compact"].items():
        print(f"  {pid}: 10yrR={sm['total_r']:+.1f} DD={sm['max_dd_pct']:.2f}% Cal={sm['calmar_r']:.2f} | HO1xR={sm['holdout_total_r']:+.1f} HO1xCal={sm['holdout_calmar_r']:.2f} | HOs13R={sm['stress13x_holdout_total_r']:+.1f} HOs13Cal={sm['stress13x_holdout_calmar_r']:.2f} | 10/5/10_F={sm['prop_10_5_10_full_1x_div3']['both_pass_rate_pct']:.1f}% HO={sm['prop_10_5_10_holdout_1x_div3']['both_pass_rate_pct']:.1f}%", flush=True)
    s = out["supp_w12_compact"]
    print(f"  {SUPPLEMENT_W12_STACK_ID}: 10yrR={s['total_r']:+.1f} DD={s['max_dd_pct']:.2f}% Cal={s['calmar_r']:.2f} | HO1xR={s['holdout_total_r']:+.1f} HO1xCal={s['holdout_calmar_r']:.2f} | HOs13R={s['stress13x_holdout_total_r']:+.1f} HOs13Cal={s['stress13x_holdout_calmar_r']:.2f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
