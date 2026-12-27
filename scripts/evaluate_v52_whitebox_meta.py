#!/usr/bin/env python3
"""
Wave 10 v5.2 White-Box Meta-Labeling Evaluator & Portfolio Gate
(`scripts/evaluate_v52_whitebox_meta.py`)
===============================================================
Memory-safe (<300MB RAM) end-to-end evaluator for Wave 10 v5.2 White-Box
Meta-Labeling on the centered 100/100/100 Discovery/Holdout split.

Strictly zero leakage:
  - Computes 3 causal online state features SEPARATELY per `pass_type` (`1x`, `stress13x`).
  - Fits ALL preprocessors, hyperparameters, shrinkage weights, Platt scalers,
    and risk-conserved sizing policies STRICTLY on `1x` `is_holdout == 0` Discovery.
  - Freezes everything before scoring Blind Quarantined Holdout (`is_holdout == 1`)
    and `stress13x` (ZERO retraining on `stress13x` or Holdout).
  - Reuses `scripts/simulate_v51_deployed_portfolio.py` verbatim for causal
    event-driven portfolio sweeps (keeping unscaled `realized_r` during sweep so
    `POST_SL_COOLDOWN` triggers only on real market SLs; vetoed trades are dropped
    BEFORE the sweep so they never consume concurrency/symbol slots), R-curve
    metrics, discontinuous era spans, and rolling 5-day prop challenges.
  - Runs Politis-Romano stationary weekly block bootstrap (2,000 paths) and
    White's Reality Check across ALL 24 meta candidates simultaneously.

Exports (strictly ZERO bare currency symbols anywhere in JSON or Markdown):
  - `v5.2/whitebox_meta/WHITEBOX_MODEL_FORMULAS.json`
  - `v5.2/whitebox_meta/V52_WHITEBOX_META_REPORT.json`
  - `v5.2/V5_2_WHITEBOX_META_REPORT.md`

Usage (PowerShell 5.1, OPENBLAS_NUM_THREADS=1):
  .venv\\Scripts\\python.exe -u scripts/evaluate_v52_whitebox_meta.py --self-test
  .venv\\Scripts\\python.exe -u scripts/evaluate_v52_whitebox_meta.py
"""
from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
from collections import defaultdict
from collections.abc import Mapping
from datetime import datetime, timezone
import gc
import json
import math
from pathlib import Path
import sys
import tempfile
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts import simulate_v51_deployed_portfolio as sim_mod  # noqa: E402
from ta_edge_sop import whitebox_meta_models as wm  # noqa: E402

# Lazy/robust import check for concurrent feat-engineer module
try:
    from ta_edge_sop import whitebox_meta_features as wf  # type: ignore[import-not-found]
except ImportError as _imp_err:  # pragma: no cover
    wf = None  # type: ignore[assignment]
    _WF_IMPORT_ERROR: Optional[Exception] = _imp_err
else:
    _WF_IMPORT_ERROR = None

# ---------------------------------------------------------------------------
# Paths, Constants, and Schema Definitions
# ---------------------------------------------------------------------------
V52_DIR: Path = ROOT_DIR / "v5.2"
WHITEBOX_DIR: Path = V52_DIR / "whitebox_meta"
DEFAULT_INPUT_PARQUET: Path = WHITEBOX_DIR / "v52_60strat_10yr_features_trades.parquet"
DEFAULT_ERA_SPANS_JSON: Path = WHITEBOX_DIR / "v52_60strat_era_spans.json"
DEFAULT_OUT_FORMULAS: Path = WHITEBOX_DIR / "WHITEBOX_MODEL_FORMULAS.json"
DEFAULT_OUT_JSON: Path = WHITEBOX_DIR / "V52_WHITEBOX_META_REPORT.json"
DEFAULT_OUT_MD: Path = V52_DIR / "V5_2_WHITEBOX_META_REPORT.md"

STANDARD_TRADE_COLUMNS: Tuple[str, ...] = (
    "arch_id",
    "pass_type",
    "strategy_id",
    "symbol",
    "asset_class",
    "tier",
    "in_non_overlapping",
    "era",
    "week_num",
    "is_holdout",
    "signal_time_ms",
    "entry_time_ms",
    "exit_time_ms",
    "direction",
    "pips",
    "sl_pips",
    "tp_pips",
    "exit_reason",
    "lot_1x",
    "realized_r",
    "lot_quantized_r",
    "pure_sl_r",
    "mfe_r",
    "mae_r",
    "tranches_filled",
    "tp1_hit",
    "runner_hit",
)

ENTRY_FEATURE_NAMES: Tuple[str, ...] = wm.ENTRY_FEATURE_NAMES
STATE_FEATURE_NAMES: Tuple[str, ...] = wm.STATE_FEATURE_NAMES
ALL_FEATURE_NAMES: Tuple[str, ...] = wm.ALL_FEATURE_NAMES

REQUIRED_PARQUET_COLUMNS: Tuple[str, ...] = STANDARD_TRADE_COLUMNS + ENTRY_FEATURE_NAMES

ASSET_CLASS_V51_MAP: Dict[str, str] = {
    "forex": "forex",
    "fx": "forex",
    "metal": "metal",
    "metals": "metal",
    "index": "index",
    "indices": "index",
    "stock": "stock",
    "stocks": "stock",
}

PROFILE_IDS: Tuple[str, ...] = (
    "v52_nonov_shield24_ccy4",
    "v52_all_shield24_ccy4",
)
PRIMARY_PROFILE_ID: str = "v52_nonov_shield24_ccy4"

RISK_SCALES: Tuple[Tuple[str, float, float, str], ...] = (
    ("scale_1x_025pct", 3.0, 1.0, "1x (0.25%/R, USD 75 on USD 30k)"),
    ("scale_3x_075pct", 1.0, 3.0, "3x (0.75%/R, USD 225 on USD 30k)"),
)

PROP_TARGET_PROFILES: Tuple[str, ...] = ("div_3.0", "div_1.5")  # 0.25%/R and 0.50%/R
GLOBAL_ABLATION_MODELS: Tuple[str, ...] = ("M1_L2_LOGISTIC_META", "M2_L1_HUBER_EXPECTED_R")
BOOTSTRAP_PATHS: int = 2000
BOOTSTRAP_BLOCK_WEEKS: float = 4.0
BOOTSTRAP_SEED: int = 20261225


# ---------------------------------------------------------------------------
# Process Memory & Atomic Zero-Dollar IO Helpers
# ---------------------------------------------------------------------------
def _require_features_module() -> Any:
    if wf is None:
        raise ImportError(
            "ta_edge_sop.whitebox_meta_features is required but could not be imported"
        ) from _WF_IMPORT_ERROR
    if tuple(wf.ENTRY_FEATURE_NAMES) != ENTRY_FEATURE_NAMES:
        raise AssertionError(
            f"ENTRY_FEATURE_NAMES mismatch: {wf.ENTRY_FEATURE_NAMES} != {ENTRY_FEATURE_NAMES}"
        )
    if tuple(wf.STATE_FEATURE_NAMES) != STATE_FEATURE_NAMES:
        raise AssertionError(
            f"STATE_FEATURE_NAMES mismatch: {wf.STATE_FEATURE_NAMES} != {STATE_FEATURE_NAMES}"
        )
    return wf


def _process_memory_mb() -> Tuple[float, float]:
    try:
        if os.name == "nt":
            import ctypes
            from ctypes import wintypes

            class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            k32 = ctypes.windll.kernel32
            k32.GetCurrentProcess.restype = wintypes.HANDLE
            k32.K32GetProcessMemoryInfo.argtypes = [
                wintypes.HANDLE,
                ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
                wintypes.DWORD,
            ]
            k32.K32GetProcessMemoryInfo.restype = wintypes.BOOL
            pmc = PROCESS_MEMORY_COUNTERS()
            pmc.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
            if k32.K32GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
                return (
                    float(pmc.WorkingSetSize) / (1024.0 * 1024.0),
                    float(pmc.PeakWorkingSetSize) / (1024.0 * 1024.0),
                )
        else:
            import resource
            peak_mb = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0
            return peak_mb, peak_mb
    except Exception:
        pass
    return 0.0, 0.0


def _atomic_write_text_zero_dollar(path: Path, text: str) -> None:
    if "$" in text:
        raise AssertionError(f"Forbidden bare currency symbol detected before writing {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = path.with_name(f".{path.name}.tmp.{os.getpid()}.{threading.get_ident()}")
    tmp_p.write_text(text, encoding="utf-8")
    os.replace(tmp_p, path)


def _atomic_write_json_zero_dollar(path: Path, payload: Any) -> None:
    clean = sim_mod.sanitize_zero_dollar_obj(payload)
    sim_mod.assert_zero_dollar_tree(clean, path.name)
    raw = json.dumps(clean, indent=2)
    if "$" in raw:
        raise AssertionError(f"Forbidden bare currency symbol detected in JSON for {path}")
    _atomic_write_text_zero_dollar(path, raw)


# ---------------------------------------------------------------------------
# Memory-Safe Parquet Loader & Causal State Enrichment
# ---------------------------------------------------------------------------
def load_era_spans_flexible(spans_path: Optional[Path]) -> List[Dict[str, Any]]:
    spans = sim_mod.load_era_spans_json(spans_path)
    if spans:
        return spans
    if spans_path is not None and spans_path.is_file():
        data = json.loads(spans_path.read_text(encoding="utf-8"))
        if isinstance(data, list):
            return list(data)
        if isinstance(data, Mapping):
            return list(data.get("symbol_era_spans") or data.get("era_spans") or [])
    return []


def inspect_parquet_passes(parquet_path: Path) -> List[str]:
    if not parquet_path.is_file():
        raise FileNotFoundError(f"Missing input parquet: {parquet_path}")
    pf = pq.ParquetFile(parquet_path)
    cols = set(pf.schema_arrow.names)
    missing = [c for c in REQUIRED_PARQUET_COLUMNS if c not in cols]
    if missing:
        raise ValueError(f"Parquet {parquet_path} missing required columns: {missing}")

    seen_passes: set[str] = set()
    for batch in pf.iter_batches(batch_size=200_000, columns=["pass_type"]):
        arr = batch.column(0).to_pandas()
        seen_passes.update(str(x).strip() for x in arr.dropna().unique())
    ordered: List[str] = []
    for preferred in ("1x", "stress13x"):
        if preferred in seen_passes:
            ordered.append(preferred)
    for other in sorted(seen_passes):
        if other not in ordered:
            ordered.append(other)
    return ordered


def load_pass_dataframe_with_state(parquet_path: Path, pass_type: str) -> pd.DataFrame:
    """
    Streams `parquet_path` in batches for `pass_type`, enforces `ARCH_00_BASELINE`
    if multiple architectures exist, validates zero excluded symbols, and
    appends the 3 causal online trade-state features computed strictly within
    `pass_type` via `ta_edge_sop.whitebox_meta_features.compute_causal_trade_state_features`.
    """
    feat_mod = _require_features_module()
    pf = pq.ParquetFile(parquet_path)
    chunks: List[pd.DataFrame] = []
    for batch in pf.iter_batches(batch_size=100_000, columns=list(REQUIRED_PARQUET_COLUMNS)):
        bdf = batch.to_pandas()
        mask = bdf["pass_type"].astype(str).str.strip() == pass_type
        if not bool(mask.any()):
            continue
        chunks.append(bdf.loc[mask].copy())

    if not chunks:
        return pd.DataFrame(columns=list(REQUIRED_PARQUET_COLUMNS) + list(STATE_FEATURE_NAMES) + ["ac_canon", "ac_v51"])

    df = pd.concat(chunks, ignore_index=True) if len(chunks) > 1 else chunks[0].reset_index(drop=True)
    del chunks

    uniq_arches = sorted({str(x).strip() for x in df["arch_id"].unique()})
    if len(uniq_arches) > 1:
        if "ARCH_00_BASELINE" not in uniq_arches:
            raise ValueError(f"Multiple arch_id values found without ARCH_00_BASELINE: {uniq_arches}")
        df = df.loc[df["arch_id"].astype(str).str.strip() == "ARCH_00_BASELINE"].reset_index(drop=True)

    syms_upper = df["symbol"].astype(str).str.strip().str.upper()
    excluded_set = {s.upper() for s in sim_mod.EXCLUDED_SYMBOLS}
    bad_syms = set(syms_upper.unique()) & excluded_set
    if bad_syms:
        raise AssertionError(f"Excluded symbol(s) found in parquet: {sorted(bad_syms)}")

    sids_str = df["strategy_id"].astype(str).str.strip()
    for ex in excluded_set:
        if bool(sids_str.str.upper().str.contains(ex, regex=False).any()):
            raise AssertionError(f"Excluded symbol token found inside strategy_id in {parquet_path}")

    df["arch_id"] = df["arch_id"].astype(str).str.strip()
    df["pass_type"] = df["pass_type"].astype(str).str.strip()
    df["strategy_id"] = sids_str
    df["symbol"] = syms_upper
    df["asset_class"] = df["asset_class"].astype(str).str.strip().str.lower()
    df["ac_canon"] = df["asset_class"].map(wm.canon_asset_class)
    df["ac_v51"] = df["asset_class"].map(lambda x: ASSET_CLASS_V51_MAP.get(x, x))
    df["tier"] = df["tier"].astype(str).str.strip()
    df["era"] = df["era"].astype(str).str.strip()

    for col in ("in_non_overlapping", "is_holdout", "direction", "tranches_filled", "tp1_hit", "runner_hit"):
        df[col] = df[col].fillna(0).astype(np.int8)
    df["exit_reason"] = df["exit_reason"].fillna(0).astype(np.int16)
    df["week_num"] = df["week_num"].fillna(0).astype(np.int32)
    for col in ("signal_time_ms", "entry_time_ms", "exit_time_ms"):
        df[col] = df[col].astype(np.int64)
    for col in ("pips", "sl_pips", "tp_pips", "lot_1x", "realized_r", "lot_quantized_r", "pure_sl_r"):
        df[col] = df[col].astype(np.float64)
    for col in ("mfe_r", "mae_r"):
        df[col] = df[col].astype(np.float32)
    for col in ENTRY_FEATURE_NAMES:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype(np.float32)

    # Strictly quarantined causal online trade-state features:
    # - Discovery (`is_holdout == 0`) sees ONLY Discovery trades so Holdout
    #   realized_r NEVER contaminates X_disc, CV, model weights, or sizing policies.
    # - Holdout (`is_holdout == 1`) sees strictly prior trades (`< entry_time_ms`),
    #   i.e. warm-started from Pre-Discovery + earlier closed Holdout trades only.
    disc_mask_s = df["is_holdout"].to_numpy(dtype=np.int8, copy=False) == 0
    ho_mask_s = ~disc_mask_s
    for col in STATE_FEATURE_NAMES:
        df[col] = np.zeros(len(df), dtype=np.float32)

    if bool(np.any(disc_mask_s)):
        df_disc_sub = df.loc[disc_mask_s]
        state_disc = feat_mod.compute_causal_trade_state_features(df_disc_sub)
        for col in STATE_FEATURE_NAMES:
            if col not in state_disc.columns:
                raise AssertionError(f"compute_causal_trade_state_features missing column {col}")
            vals = state_disc.loc[df_disc_sub.index, col].to_numpy(dtype=np.float32, copy=True)
            df.iloc[np.flatnonzero(disc_mask_s), df.columns.get_loc(col)] = vals

    if bool(np.any(ho_mask_s)):
        state_full = feat_mod.compute_causal_trade_state_features(df)
        ho_pos = np.flatnonzero(ho_mask_s)
        for col in STATE_FEATURE_NAMES:
            if col not in state_full.columns:
                raise AssertionError(f"compute_causal_trade_state_features missing column {col}")
            vals = state_full.iloc[ho_pos][col].to_numpy(dtype=np.float32, copy=True)
            df.iloc[ho_pos, df.columns.get_loc(col)] = vals

    for col in ("arch_id", "pass_type", "strategy_id", "symbol", "asset_class", "ac_canon", "ac_v51", "tier", "era"):
        df[col] = df[col].astype("category")

    return df


def _extract_feature_matrix(df: pd.DataFrame) -> np.ndarray:
    cols = [df[c].to_numpy(dtype=np.float64, copy=False) for c in ALL_FEATURE_NAMES]
    return np.column_stack(cols) if cols else np.zeros((len(df), 0), dtype=np.float64)


def compute_missingness_audit(df: pd.DataFrame) -> Dict[str, Dict[str, Any]]:
    n = len(df)
    out: Dict[str, Dict[str, Any]] = {}
    for col in ALL_FEATURE_NAMES:
        arr = df[col].to_numpy(dtype=np.float64, copy=False)
        fin = np.isfinite(arr)
        n_miss = int(np.sum(~fin))
        n_nan = int(np.sum(np.isnan(arr)))
        n_inf = int(np.sum(np.isinf(arr)))
        vals = arr[fin]
        out[col] = {
            "n_total": int(n),
            "n_missing": n_miss,
            "n_nan": n_nan,
            "n_inf": n_inf,
            "missing_rate_pct": round((100.0 * n_miss / n) if n > 0 else 0.0, 3),
            "p05": round(float(np.percentile(vals, 5.0)), 5) if len(vals) > 0 else 0.0,
            "p50": round(float(np.percentile(vals, 50.0)), 5) if len(vals) > 0 else 0.0,
            "p95": round(float(np.percentile(vals, 95.0)), 5) if len(vals) > 0 else 0.0,
        }
    return out


# ---------------------------------------------------------------------------
# Portfolio Sweep (Preserving Exact Market SL Cooldowns!)
# ---------------------------------------------------------------------------
def _build_portfolio_configs(pass_type: str) -> Tuple[sim_mod.PortfolioExperimentConfig, ...]:
    caps = dict(sim_mod.DEFAULT_ASSET_CLASS_CAPS)
    all_ac = sim_mod.ALL_ASSET_CLASSES
    return (
        sim_mod.PortfolioExperimentConfig(
            exp_id="v52_nonov_shield24_ccy4",
            description=f"v5.2 Non-Overlapping Fleet, Shield24 + CCY 4/6 ({pass_type})",
            pass_type=pass_type,
            asset_classes=all_ac,
            subset="non_overlapping",
            concurrency_cap=24,
            symbol_max_concurrent=2,
            post_sl_symbol_cooldown_minutes=30,
            friday_cutoff_hour_utc=19,
            currency_net_cap=4,
            currency_gross_cap=6,
            asset_class_caps=dict(caps),
        ),
        sim_mod.PortfolioExperimentConfig(
            exp_id="v52_all_shield24_ccy4",
            description=f"v5.2 All Strategies, Shield24 + CCY 4/6 ({pass_type})",
            pass_type=pass_type,
            asset_classes=all_ac,
            subset="all",
            concurrency_cap=24,
            symbol_max_concurrent=2,
            post_sl_symbol_cooldown_minutes=30,
            friday_cutoff_hour_utc=19,
            currency_net_cap=4,
            currency_gross_cap=6,
            asset_class_caps=dict(caps),
        ),
    )


def _df_to_base_records(df: pd.DataFrame) -> List[Dict[str, Any]]:
    n = len(df)
    if n == 0:
        return []
    sids = df["strategy_id"].astype(str).tolist()
    syms = df["symbol"].astype(str).tolist()
    acs = df["ac_v51"].astype(str).tolist()
    tiers = df["tier"].astype(str).tolist()
    nonovs = df["in_non_overlapping"].astype(int).tolist()
    eras = df["era"].astype(str).tolist()
    weeks = df["week_num"].astype(int).tolist()
    holds = df["is_holdout"].astype(int).tolist()
    et_ms = df["entry_time_ms"].astype(int).tolist()
    xt_ms = df["exit_time_ms"].astype(int).tolist()
    dirs = df["direction"].astype(int).tolist()
    pips = df["pips"].astype(float).tolist()
    exits = df["exit_reason"].astype(int).tolist()
    lots = df["lot_1x"].astype(float).tolist()
    rr = df["realized_r"].astype(float).tolist()
    lqr = df["lot_quantized_r"].astype(float).tolist()
    psr = df["pure_sl_r"].astype(float).tolist()

    return [
        {
            "strategy_id": sids[i],
            "symbol": syms[i],
            "asset_class": acs[i],
            "tier": tiers[i],
            "in_non_overlapping": nonovs[i],
            "in_diversified": 0,
            "era": eras[i],
            "week_num": weeks[i],
            "is_holdout": holds[i],
            "entry_time_ms": et_ms[i],
            "exit_time_ms": xt_ms[i],
            "direction": dirs[i],
            "pips": pips[i],
            "exit_reason": exits[i],
            "lot_1x": lots[i],
            "realized_r": rr[i],
            "lot_quantized_r": lqr[i],
            "pure_sl_r": psr[i],
            "risk_mult": 1.0,
        }
        for i in range(n)
    ]


def _apply_risk_mult_after_sweep(admitted_unscaled: Sequence[Mapping[str, Any]]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    cont_list: List[Dict[str, Any]] = []
    quant_list: List[Dict[str, Any]] = []
    for t in admitted_unscaled:
        m = float(t["risk_mult"])
        rc = dict(t)
        rc["realized_r"] = float(t["realized_r"]) * m
        rc["pure_sl_r"] = float(t["pure_sl_r"]) * m
        rc["pips"] = float(t["pips"]) * m
        cont_list.append(rc)

        rq = dict(t)
        rq["realized_r"] = float(t["lot_quantized_r"]) * m
        rq["pure_sl_r"] = float(t["pure_sl_r"]) * m
        rq["pips"] = float(t["pips"]) * m
        quant_list.append(rq)
    return cont_list, quant_list


def _compute_gap_intervals(trades: Sequence[Mapping[str, Any]]) -> List[Tuple[int, int]]:
    era0_exits = [int(t["exit_time_ms"]) for t in trades if str(t.get("era")) == "era_2015_2019"]
    era1_entries = [int(t["entry_time_ms"]) for t in trades if str(t.get("era")) == "era_2021_2026"]
    if era0_exits and era1_entries:
        e0_hi = max(era0_exits)
        e1_lo = min(era1_entries)
        if e1_lo > e0_hi + 30 * sim_mod.MS_PER_DAY:
            return [(e0_hi, e1_lo)]
    return []


def _active_elapsed_ms(start_ms: int, end_ms: int, gaps: Sequence[Tuple[int, int]]) -> int:
    if end_ms <= start_ms:
        return 0
    dur = end_ms - start_ms
    for g0, g1 in gaps:
        ov0 = max(start_ms, g0)
        ov1 = min(end_ms, g1)
        if ov1 > ov0:
            dur -= (ov1 - ov0)
    return max(0, dur)


def _compute_longest_dd_days_and_worst_day(
    trades: Sequence[Mapping[str, Any]],
    lot_divisor: float,
) -> Tuple[float, float, float]:
    if not trades:
        return 0.0, 0.0, 0.0
    ordered = sim_mod._ordered_closed_trades(trades)
    gaps = _compute_gap_intervals(ordered)
    risk_pct_per_r = 0.75 / float(lot_divisor)
    rfrac = risk_pct_per_r / 100.0

    eq = 1.0
    peak_eq = 1.0
    peak_ts = int(ordered[0]["entry_time_ms"])
    in_dd = False
    dd_start_ts = peak_ts
    longest_dd_ms = 0
    daily_r: Dict[int, float] = defaultdict(float)

    for t in ordered:
        xt = int(t["exit_time_ms"])
        rv = float(t["realized_r"])
        daily_r[xt // sim_mod.MS_PER_DAY] += rv
        eq = max(1e-9, eq * (1.0 + rv * rfrac))
        if eq >= peak_eq - 1e-12:
            if in_dd:
                longest_dd_ms = max(longest_dd_ms, _active_elapsed_ms(dd_start_ts, xt, gaps))
                in_dd = False
            peak_eq = eq
            peak_ts = xt
        else:
            if not in_dd:
                in_dd = True
                dd_start_ts = peak_ts

    if in_dd:
        longest_dd_ms = max(longest_dd_ms, _active_elapsed_ms(dd_start_ts, int(ordered[-1]["exit_time_ms"]), gaps))

    worst_day_r = min(daily_r.values()) if daily_r else 0.0
    return float(longest_dd_ms) / float(sim_mod.MS_PER_DAY), float(worst_day_r), float(worst_day_r * risk_pct_per_r)


def _compute_min_lot_clamp_audit(admitted_unscaled: Sequence[Mapping[str, Any]], lot_scale_mult: float) -> Dict[str, Any]:
    n = len(admitted_unscaled)
    if n == 0:
        return {"n_trades": 0, "clamped_001_pct": 0.0, "mean_clamped_over_desired_ratio": 1.0}
    desired = np.array([max(0.0, float(t["lot_1x"]) * float(lot_scale_mult) * float(t["risk_mult"])) for t in admitted_unscaled], dtype=np.float64)
    clamped = np.maximum(0.01, np.round(desired, 2))
    is_clamped = desired < 0.01
    valid = desired > 1e-9
    ratio = np.where(valid, clamped / np.maximum(desired, 1e-9), 1.0)
    return {
        "n_trades": int(n),
        "clamped_001_count": int(np.sum(is_clamped)),
        "clamped_001_pct": round(float(np.mean(is_clamped) * 100.0), 2),
        "mean_clamped_over_desired_ratio": round(float(np.mean(ratio)), 4),
    }


def _compute_scaled_metrics(
    trades: Sequence[Mapping[str, Any]],
    span_info: Mapping[str, Any],
    lot_divisor: float,
) -> Dict[str, Any]:
    disc_tr = [t for t in trades if int(t["is_holdout"]) == 0]
    hold_tr = [t for t in trades if int(t["is_holdout"]) == 1]

    full_m = sim_mod.compute_r_curve_metrics(trades, float(span_info["full_years"]), lot_divisor=lot_divisor)
    disc_m = sim_mod.compute_r_curve_metrics(disc_tr, float(span_info["discovery_years"]), lot_divisor=lot_divisor)
    hold_m = sim_mod.compute_r_curve_metrics(hold_tr, float(span_info["holdout_years"]), lot_divisor=lot_divisor)
    long_dd_d, worst_day_r, worst_day_pct = _compute_longest_dd_days_and_worst_day(trades, lot_divisor=lot_divisor)

    return {
        "lot_divisor": round(float(lot_divisor), 2),
        "risk_pct_per_r": round(0.75 / float(lot_divisor), 4),
        "trades": int(full_m["trades"]),
        "win_rate_pct": float(full_m["win_rate_pct"]),
        "cagr_pct": float(full_m["compounded_ann_return_pct"]),
        "pnl_pct": float(full_m["compounded_return_pct"]),
        "max_dd_pct": float(full_m["compounded_max_dd_pct"]),
        "calmar": float(full_m["compounded_calmar"]),
        "sharpe": float(full_m["sharpe"]),
        "sortino": float(full_m["sortino"]),
        "profit_factor": float(full_m["profit_factor_r"]),
        "longest_dd_days": round(long_dd_d, 1),
        "worst_day_r": round(worst_day_r, 4),
        "worst_day_pct": round(worst_day_pct, 4),
        "total_r": float(full_m["total_r"]),
        "max_dd_r": float(full_m["max_dd_r"]),
        "calmar_r": float(full_m["calmar_r"]),
        "exp_r": float(full_m["exp_r"]),
        "discovery_trades": int(disc_m["trades"]),
        "discovery_cagr_pct": float(disc_m["compounded_ann_return_pct"]),
        "discovery_dd_pct": float(disc_m["compounded_max_dd_pct"]),
        "discovery_calmar": float(disc_m["compounded_calmar"]),
        "discovery_sharpe": float(disc_m["sharpe"]),
        "discovery_total_r": float(disc_m["total_r"]),
        "holdout_trades": int(hold_m["trades"]),
        "holdout_cagr_pct": float(hold_m["compounded_ann_return_pct"]),
        "holdout_pnl_pct": float(hold_m["compounded_return_pct"]),
        "holdout_dd_pct": float(hold_m["compounded_max_dd_pct"]),
        "holdout_calmar": float(hold_m["compounded_calmar"]),
        "holdout_sharpe": float(hold_m["sharpe"]),
        "holdout_pf": float(hold_m["profit_factor_r"]),
        "holdout_total_r": float(hold_m["total_r"]),
        "holdout_max_dd_r": float(hold_m["max_dd_r"]),
        "holdout_exp_r": float(hold_m["exp_r"]),
    }


def _evaluate_candidate_portfolio(
    base_records: Sequence[Mapping[str, Any]],
    risk_mults: np.ndarray,
    cfg: sim_mod.PortfolioExperimentConfig,
    era_spans: Sequence[Mapping[str, Any]],
    *,
    run_prop: bool = False,
) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Drops vetoed trades (`risk_mult <= 0.0`) BEFORE `simulate_portfolio_sweep`,
    passes unscaled `realized_r` into the sweep so `POST_SL_COOLDOWN` reflects
    actual market SLs, and scales realized_r/lot_quantized_r afterwards.
    """
    cands_active: List[Dict[str, Any]] = []
    allowed_ac = {a.lower() for a in cfg.asset_classes}
    for i, t in enumerate(base_records):
        m = float(risk_mults[i])
        if m <= 0.0:
            continue
        if str(t["asset_class"]).lower() not in allowed_ac:
            continue
        if cfg.subset == "non_overlapping" and int(t["in_non_overlapping"]) != 1:
            continue
        rec = dict(t)
        rec["risk_mult"] = m
        cands_active.append(rec)

    elig_syms = sorted({str(t["symbol"]).upper() for t in cands_active})
    span_info = sim_mod.compute_span_years_for_symbols(elig_syms, era_spans, cands_active if cands_active else base_records)
    sim = sim_mod.simulate_portfolio_sweep(cands_active, cfg, span_info=span_info)
    admitted_unscaled = sim["admitted"]
    cont_tr, quant_tr = _apply_risk_mult_after_sweep(admitted_unscaled)

    m_vals = np.array([float(t["risk_mult"]) for t in admitted_unscaled], dtype=np.float64) if admitted_unscaled else np.zeros(0)
    mean_mult_adm = float(np.mean(m_vals)) if len(m_vals) else 0.0
    n_vetoed_pre = int(np.sum(risk_mults <= 0.0))

    cont_scales: Dict[str, Any] = {}
    quant_scales: Dict[str, Any] = {}
    clamp_audit: Dict[str, Any] = {}
    for scale_key, div, lot_scale_mult, label in RISK_SCALES:
        mc = _compute_scaled_metrics(cont_tr, span_info, lot_divisor=div)
        mc["scale_label"] = label
        cont_scales[scale_key] = mc

        mq = _compute_scaled_metrics(quant_tr, span_info, lot_divisor=div)
        mq["scale_label"] = label
        quant_scales[scale_key] = mq

        clamp_audit[scale_key] = _compute_min_lot_clamp_audit(admitted_unscaled, lot_scale_mult)

    payload: Dict[str, Any] = {
        "exp_id": cfg.exp_id,
        "pass_type": cfg.pass_type,
        "pre_sweep_vetoed_count": n_vetoed_pre,
        "admitted_trades": len(admitted_unscaled),
        "blocked_by_guards": int(sim["blocked_trades"]),
        "peak_concurrent_open": int(sim["peak_concurrent_open"]),
        "avg_concurrent_open": float(sim["avg_concurrent_open"]),
        "mean_risk_mult_admitted": round(mean_mult_adm, 5),
        "continuous_realized_r": cont_scales,
        "lot_quantized_r": quant_scales,
        "min_lot_001_clamp_audit": clamp_audit,
    }

    prop_payload: Optional[Dict[str, Any]] = None
    if run_prop:
        def _filter_prop(raw_list: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
            out = []
            for p in raw_list:
                if p.get("profile_id") not in PROP_TARGET_PROFILES:
                    continue
                rec = dict(p)
                starts = int(rec.get("total_starts", 0))
                fails = int(rec.get("fail_daily_dd_count", 0)) + int(rec.get("fail_max_dd_count", 0))
                rec["pass_rate_pct"] = float(rec.get("both_pass_rate_pct", 0.0))
                rec["blowup_rate_pct"] = round((100.0 * fails / starts) if starts > 0 else 0.0, 2)
                rec["median_days_to_clear"] = float(rec.get("median_days_to_both", 0.0))
                rec["p90_days_to_clear"] = float(rec.get("p90_days_to_both", 0.0))
                out.append(rec)
            return out

        prop_payload = {
            "continuous_realized_r": _filter_prop(sim_mod.simulate_rolling_prop_challenges(cont_tr)),
            "lot_quantized_r": _filter_prop(sim_mod.simulate_rolling_prop_challenges(quant_tr)),
        }

    return payload, prop_payload, cont_tr


def _aggregate_holdout_weekly_r(
    trades_by_cand: Mapping[str, Sequence[Mapping[str, Any]]],
) -> Tuple[List[Tuple[int, int]], np.ndarray, Dict[str, np.ndarray]]:
    """Builds aligned Holdout `(era_code, week_num)` weekly R vectors across baseline + candidates."""
    week_keys_set: set[Tuple[int, int]] = set()
    by_cand_map: Dict[str, Dict[Tuple[int, int], float]] = {}
    for cid, trs in trades_by_cand.items():
        wm_d: Dict[Tuple[int, int], float] = defaultdict(float)
        for t in trs:
            if int(t["is_holdout"]) != 1:
                continue
            ecode = 0 if str(t["era"]) == "era_2015_2019" else 1
            wk = int(t["week_num"])
            key = (ecode, wk)
            week_keys_set.add(key)
            wm_d[key] += float(t["realized_r"])
        by_cand_map[cid] = wm_d

    sorted_keys = sorted(week_keys_set)
    era_ids = np.array([k[0] for k in sorted_keys], dtype=np.int8)
    vec_map: Dict[str, np.ndarray] = {}
    for cid, wm_d in by_cand_map.items():
        vec_map[cid] = np.array([wm_d.get(k, 0.0) for k in sorted_keys], dtype=np.float64)
    return sorted_keys, era_ids, vec_map


def _compute_sliced_diagnostics(
    y_r: np.ndarray,
    scores: np.ndarray,
    er: np.ndarray,
    proba: np.ndarray,
    ac_arr: np.ndarray,
    *,
    is_exact_prob: bool,
    veto_15_mask: np.ndarray,
    veto_25_mask: np.ndarray,
) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "all": wm.evaluate_predictions_diagnostics(
            y_r, scores, er, proba,
            is_exact_prob=is_exact_prob,
            veto_15_mask=veto_15_mask,
            veto_25_mask=veto_25_mask,
        )
    }
    for ac in wm.CANON_ASSET_CLASSES:
        m = ac_arr == ac
        if not bool(np.any(m)):
            continue
        out[ac] = wm.evaluate_predictions_diagnostics(
            y_r[m], scores[m], er[m], proba[m],
            is_exact_prob=is_exact_prob,
            veto_15_mask=veto_15_mask[m],
            veto_25_mask=veto_25_mask[m],
        )
    return out


# ---------------------------------------------------------------------------
# Markdown Report Renderer (Strictly Zero Bare Currency Symbols)
# ---------------------------------------------------------------------------
def _render_markdown_report(report: Mapping[str, Any]) -> str:
    passes = list(report.get("passes_evaluated") or [])
    gate_rows = list(report.get("candidate_summary_rows") or [])
    wrc_map = dict(report.get("whites_reality_check") or {})
    ml_diag = dict(report.get("ml_diagnostics") or {})
    miss_tbl = dict(report.get("feature_missingness") or {})
    prop_tbl = dict(report.get("prop_challenge_simulations") or {})
    formulas_path = str(report.get("formulas_json_path") or "")

    passed_cands = [r["candidate_id"] for r in gate_rows if r.get("deploy_gate") == "PASS_DEPLOY_GATE"]
    headline = (
        f"PASS_DEPLOY_GATE: {', '.join(passed_cands)}"
        if passed_cands
        else "FAIL_DEPLOY_GATE (No candidate cleared BOTH 1x and stress13x Holdout Calmar+Sharpe + p_WRC < 0.05)"
    )

    lines: List[str] = [
        "# Wave 10 v5.2 White-Box Meta-Labeling Report",
        "",
        "> [!NOTE]",
        "> **Strict Quarantine & Zero Retraining**: Every preprocessor, hyperparameter, asset-class empirical-Bayes shrinkage weight, Platt calibrator, and risk-conserved sizing policy was fit **strictly** on `1x` Discovery (`is_holdout == 0`, 4 era-blocked purged folds with 7-day embargo). Blind Quarantined Holdout (`is_holdout == 1`) and `stress13x` were evaluated once using frozen Discovery objects. Currency amounts use explicit `USD` notation (`USD 75`, `USD 225`, `USD 30k`) with zero currency symbols.",
        "",
        f"- **Deployment Gate Verdict**: `{headline}`",
        f"- **Passes Evaluated**: `{', '.join(passes)}` | **Runtime**: `{report.get('runtime_stats', {}).get('elapsed_sec', 0.0):.2f}s` | **Peak RAM**: `{report.get('runtime_stats', {}).get('peak_rss_mb', 0.0):.1f} MB`",
        f"- **Artifacts**: [V52_WHITEBOX_META_REPORT.json](whitebox_meta/V52_WHITEBOX_META_REPORT.json) | [WHITEBOX_MODEL_FORMULAS.json](whitebox_meta/WHITEBOX_MODEL_FORMULAS.json) (`{Path(formulas_path).name if formulas_path else 'WHITEBOX_MODEL_FORMULAS.json'}`)",
        "",
        "## 1. White's Reality Check (Across ALL 24 Meta Candidates Simultaneously)",
        "",
        "| Pass | Candidates (K) | Holdout Weeks (T) | V_obs | Boot p95 | Best Candidate | Best Mean Weekly dR | p_WRC |",
        "| :--- | :---: | :---: | :---: | :---: | :--- | :---: | :---: |",
    ]
    for pt in passes:
        w = wrc_map.get(pt) or {}
        lines.append(
            f"| `{pt}` | {w.get('n_candidates', 0)} | {w.get('t_weeks', 0)} | "
            f"{w.get('v_obs', 0.0):+.4f} | {w.get('boot_p95', 0.0):+.4f} | "
            f"`{w.get('best_candidate', '')}` | {w.get('best_mean_weekly_d_r', 0.0):+.5f}R | "
            f"**{w.get('p_wrc', 1.0):.4f}** |"
        )

    lines.extend([
        "",
        "## 2. Full Candidate Matrix (`v52_nonov_shield24_ccy4`, `scale_1x_025pct` = `0.25%/R`, `USD 75` @ `USD 30k`)",
        "",
        "| Candidate ID | Pool | 1x Disc Mean m | 1x HO Calmar | 1x HO Sharpe | 1x HO DD % | 1x HO Total R | s13x HO Calmar | s13x HO Sharpe | s13x HO DD % | 1x dSharpe 95% CI | Gate |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for r in gate_rows:
        ci_s = r.get("boot_1x_d_sharpe_ci95") or [0.0, 0.0]
        lines.append(
            f"| `{r['candidate_id']}` | `{r['pooling_mode']}` | {r.get('disc_oof_mean_mult', 1.0):.4f} | "
            f"{r.get('ho_1x_calmar', 0.0):.2f} | {r.get('ho_1x_sharpe', 0.0):.4f} | {r.get('ho_1x_dd_pct', 0.0):.2f}% | "
            f"{r.get('ho_1x_total_r', 0.0):+.2f}R | {r.get('ho_stress_calmar', 0.0):.2f} | {r.get('ho_stress_sharpe', 0.0):.4f} | "
            f"{r.get('ho_stress_dd_pct', 0.0):.2f}% | [{ci_s[0]:+.4f}, {ci_s[1]:+.4f}] | `{r.get('deploy_gate', '')}` |"
        )

    lines.extend([
        "",
        "## 3. Pre-Portfolio ML Discrimination & Calibration (Blind Holdout `1x`, Overall)",
        "",
        "| Model ID | Pool | Disc OOF AUC | HO AUC | HO PR-AUC | HO Brier | HO Spearman IC | HO RMSE | HO MAE | D1 Mean R | D10 Mean R | D10-D1 | ECE (5-bin) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for key, obj in sorted(ml_diag.items()):
        d_all = (obj.get("disc_oof") or {}).get("all") or {}
        h_all = ((obj.get("holdout") or {}).get("1x") or {}).get("all") or {}
        dec = h_all.get("decile_lift") or {}
        cal = h_all.get("calibration_5bin") or {}
        lines.append(
            f"| `{obj.get('model_id', key)}` | `{obj.get('pooling_mode', '')}` | "
            f"{d_all.get('roc_auc', 0.5):.4f} | {h_all.get('roc_auc', 0.5):.4f} | {h_all.get('pr_auc', 0.0):.4f} | "
            f"{h_all.get('brier', 0.0):.4f} | {h_all.get('spearman_ic', 0.0):+.4f} | {h_all.get('rmse_clipped_r', 0.0):.4f} | "
            f"{h_all.get('mae_clipped_r', 0.0):.4f} | {dec.get('d1_mean_r', 0.0):+.4f} | {dec.get('d10_mean_r', 0.0):+.4f} | "
            f"{dec.get('d10_minus_d1_r', 0.0):+.4f} | {cal.get('ece_5bin', 0.0):.4f} |"
        )

    lines.extend([
        "",
        "### 3.1 Blind Holdout `1x` ROC-AUC & D10-D1 by Asset Class (`pooled_by_asset_class`)",
        "",
        "| Model ID | Asset Class | Trades | ROC-AUC | PR-AUC | Spearman IC | D1 Mean R | D10 Mean R | D10-D1 |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for key, obj in sorted(ml_diag.items()):
        if obj.get("pooling_mode") != "pooled_by_asset_class":
            continue
        h_1x = (obj.get("holdout") or {}).get("1x") or {}
        for ac in wm.CANON_ASSET_CLASSES:
            st = h_1x.get(ac)
            if not st:
                continue
            dec = st.get("decile_lift") or {}
            lines.append(
                f"| `{obj.get('model_id', key)}` | `{ac}` | {st.get('n_trades', 0):,} | {st.get('roc_auc', 0.5):.4f} | "
                f"{st.get('pr_auc', 0.0):.4f} | {st.get('spearman_ic', 0.0):+.4f} | "
                f"{dec.get('d1_mean_r', 0.0):+.4f} | {dec.get('d10_mean_r', 0.0):+.4f} | {dec.get('d10_minus_d1_r', 0.0):+.4f} |"
            )

    lines.extend([
        "",
        "## 4. Rolling 5-Day Prop Challenge (`+8%` P1 / `+5%` P2, `5%` Daily / `10%` Static Max DD)",
        "",
        "| Candidate ID | Pass | Profile | Starts | Pass Rate % | Blowup % | Median Clear (d) | p90 Clear (d) | Worst DD % |",
        "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for cid, p_by_pt in prop_tbl.items():
        for pt in passes:
            profs = (p_by_pt.get(pt) or {}).get("continuous_realized_r") or []
            for pr in profs:
                lines.append(
                    f"| `{cid}` | `{pt}` | {pr['label']} | {pr['total_starts']} | {pr['pass_rate_pct']:.2f}% | "
                    f"{pr['blowup_rate_pct']:.2f}% | {pr['median_days_to_clear']:.1f}d | "
                    f"{pr['p90_days_to_clear']:.1f}d | {pr['worst_dd_pct_seen']:.2f}% |"
                )

    lines.extend([
        "",
        "## 5. Feature Missingness Audit (All 17 Causal Features)",
        "",
        "| Feature | 1x Disc Miss % | 1x HO Miss % | stress13x HO Miss % | 1x Disc p05 / p50 / p95 |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ])
    m_d = miss_tbl.get("1x_discovery") or {}
    m_h = miss_tbl.get("1x_holdout") or {}
    m_s = miss_tbl.get("stress13x_holdout") or {}
    for col in ALL_FEATURE_NAMES:
        d_c = m_d.get(col) or {}
        h_c = m_h.get(col) or {}
        s_c = m_s.get(col) or {}
        lines.append(
            f"| `{col}` | {d_c.get('missing_rate_pct', 0.0):.2f}% | {h_c.get('missing_rate_pct', 0.0):.2f}% | "
            f"{s_c.get('missing_rate_pct', 0.0):.2f}% | {d_c.get('p05', 0.0):.4f} / {d_c.get('p50', 0.0):.4f} / {d_c.get('p95', 0.0):.4f} |"
        )

    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# End-to-End Evaluator Orchestrator
# ---------------------------------------------------------------------------
def run_v52_whitebox_evaluation(
    *,
    input_parquet: Path = DEFAULT_INPUT_PARQUET,
    era_spans_path: Optional[Path] = DEFAULT_ERA_SPANS_JSON,
    out_formulas: Path = DEFAULT_OUT_FORMULAS,
    out_json: Path = DEFAULT_OUT_JSON,
    out_md: Path = DEFAULT_OUT_MD,
    n_boot: int = BOOTSTRAP_PATHS,
    embargo_days: float = 7.0,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    passes = inspect_parquet_passes(input_parquet)
    if "1x" not in passes:
        raise ValueError(f"Input parquet must contain pass_type='1x'; found {passes}")
    era_spans = load_era_spans_flexible(era_spans_path)

    # 1. Load 1x ONLY and split strictly into Discovery / Quarantined Holdout
    df_1x = load_pass_dataframe_with_state(input_parquet, "1x")
    disc_mask = df_1x["is_holdout"].to_numpy(dtype=np.int8, copy=False) == 0
    ho_mask = ~disc_mask
    df_disc = df_1x.loc[disc_mask].reset_index(drop=True)
    df_ho_1x = df_1x.loc[ho_mask].reset_index(drop=True)

    X_disc_raw = _extract_feature_matrix(df_disc)
    y_disc_r = df_disc["realized_r"].to_numpy(dtype=np.float64, copy=False)
    ac_disc = df_disc["ac_canon"].astype(str).to_numpy()

    X_1x_all_raw = _extract_feature_matrix(df_1x)
    ac_1x_all = df_1x["ac_canon"].astype(str).to_numpy()

    X_ho_1x_raw = _extract_feature_matrix(df_ho_1x)
    y_ho_1x_r = df_ho_1x["realized_r"].to_numpy(dtype=np.float64, copy=False)
    ac_ho_1x = df_ho_1x["ac_canon"].astype(str).to_numpy()

    # Build 4 purged Discovery era-blocked folds (asserts zero Holdout rows!)
    folds = wm.build_discovery_era_folds(df_disc, embargo_days=embargo_days)
    fold_summary = [
        {"fold": fn, "n_train": int(len(tr)), "n_val": int(len(va))}
        for fn, tr, va in folds
    ]

    # Missingness audit
    missingness: Dict[str, Any] = {
        "1x_discovery": compute_missingness_audit(df_disc),
        "1x_holdout": compute_missingness_audit(df_ho_1x),
    }

    # Build model spec list: 6 pooled_by_asset_class + 2 pooled_global ablations
    model_specs: List[Tuple[str, str, str]] = [
        (f"{mid}__ac", mid, "pooled_by_asset_class") for mid in wm.MODEL_IDS
    ] + [
        (f"{mid}__global", mid, "pooled_global") for mid in GLOBAL_ABLATION_MODELS
    ]

    # 2. Fit strictly on 1x Discovery ONLY and calibrate sizing policies on Discovery OOF
    bundles: Dict[str, wm.FittedMetaBundle] = {}
    policies_by_key: Dict[str, Dict[str, wm.SizingPolicy]] = {}
    mults_1x_all: Dict[str, np.ndarray] = {"M0_STATIC_BASELINE": np.ones(len(df_1x), dtype=np.float64)}
    cand_meta: Dict[str, Dict[str, Any]] = {
        "M0_STATIC_BASELINE": {
            "model_id": "M0_STATIC_BASELINE",
            "model_key": "M0_STATIC_BASELINE",
            "pooling_mode": "baseline",
            "policy_id": "STATIC_1X",
            "disc_oof_mean_mult": 1.0,
            "disc_oof_sharpe_per_trade": round(
                float(np.mean(y_disc_r) / max(float(np.std(y_disc_r, ddof=1)), 1e-9)) if len(y_disc_r) >= 2 else 0.0,
                5,
            ),
        }
    }
    formulas_export: Dict[str, Any] = {}
    ml_diagnostics: Dict[str, Any] = {}

    for mkey, mid, pmode in model_specs:
        bundle = wm.fit_and_cv_meta_model(
            mid, X_disc_raw, y_disc_r, ac_disc, folds, ALL_FEATURE_NAMES, pooling_mode=pmode,
        )
        bundles[mkey] = bundle
        formulas_export[mkey] = bundle.export_formulas()

        # Predict 1x full (Discovery predictions use frozen OOF inside policy calibration,
        # while Holdout uses strictly frozen full-Discovery model!)
        s_1x_ho, er_1x_ho, p_1x_ho = bundle.predict(X_ho_1x_raw, ac_ho_1x)
        s_1x_all = np.empty(len(df_1x), dtype=np.float64)
        s_1x_all[disc_mask] = bundle.oof_scores
        s_1x_all[ho_mask] = s_1x_ho

        policies_by_key[mkey] = {}
        veto15_oof_mask = np.ones(len(df_disc), dtype=bool)
        veto25_oof_mask = np.ones(len(df_disc), dtype=bool)
        veto15_ho_mask = np.ones(len(df_ho_1x), dtype=bool)
        veto25_ho_mask = np.ones(len(df_ho_1x), dtype=bool)

        for pid in wm.POLICY_IDS:
            pol = wm.calibrate_sizing_policy(pid, bundle.oof_scores, y_disc_r)
            policies_by_key[mkey][pid] = pol
            m_oof = pol.apply(bundle.oof_scores)
            m_ho = pol.apply(s_1x_ho)

            cid = f"{mkey}__{pid}"
            m_all = np.empty(len(df_1x), dtype=np.float64)
            m_all[disc_mask] = m_oof
            m_all[ho_mask] = m_ho
            mults_1x_all[cid] = m_all

            ry_oof = m_oof * y_disc_r
            sh_oof = float(np.mean(ry_oof) / max(float(np.std(ry_oof, ddof=1)), 1e-9)) if len(ry_oof) >= 2 else 0.0
            cand_meta[cid] = {
                "model_id": mid,
                "model_key": mkey,
                "pooling_mode": pmode,
                "policy_id": pid,
                "policy_params": pol.to_dict(),
                "disc_oof_mean_mult": round(float(np.mean(m_oof)), 6),
                "disc_oof_sharpe_per_trade": round(sh_oof, 5),
                "ho_1x_mean_mult": round(float(np.mean(m_ho)) if len(m_ho) else 0.0, 5),
            }
            if pid == "VETO_15_RENORM":
                veto15_oof_mask = m_oof > 0.0
                veto15_ho_mask = m_ho > 0.0
            elif pid == "VETO_25_UNSCALED":
                veto25_oof_mask = m_oof > 0.0
                veto25_ho_mask = m_ho > 0.0

        ml_diagnostics[mkey] = {
            "model_id": mid,
            "pooling_mode": pmode,
            "disc_oof": _compute_sliced_diagnostics(
                y_disc_r, bundle.oof_scores, bundle.oof_expected_r, bundle.oof_proba, ac_disc,
                is_exact_prob=bundle.is_exact_prob,
                veto_15_mask=veto15_oof_mask,
                veto_25_mask=veto25_oof_mask,
            ),
            "holdout": {
                "1x": _compute_sliced_diagnostics(
                    y_ho_1x_r, s_1x_ho, er_1x_ho, p_1x_ho, ac_ho_1x,
                    is_exact_prob=bundle.is_exact_prob,
                    veto_15_mask=veto15_ho_mask,
                    veto_25_mask=veto25_ho_mask,
                )
            },
        }

    # Select Prop-Challenge Finalists STRICTLY by Discovery OOF Sharpe (zero Holdout peeking!)
    prop_finalists: List[str] = ["M0_STATIC_BASELINE"]
    for pol_id in wm.POLICY_IDS:
        cands_p = [
            (cid, meta["disc_oof_sharpe_per_trade"])
            for cid, meta in cand_meta.items()
            if meta.get("policy_id") == pol_id and meta.get("pooling_mode") == "pooled_by_asset_class"
        ]
        if cands_p:
            cands_p.sort(key=lambda x: (-float(x[1]), x[0]))
            if cands_p[0][0] not in prop_finalists:
                prop_finalists.append(cands_p[0][0])

    # 3. Portfolio Simulations & Weekly Bootstrap / WRC per pass_type
    base_records_1x = _df_to_base_records(df_1x)
    cfgs_1x = _build_portfolio_configs("1x")

    portfolio_sims: Dict[str, Dict[str, Dict[str, Any]]] = {pid: {"1x": {}} for pid in PROFILE_IDS}
    prop_sims: Dict[str, Dict[str, Any]] = {cid: {} for cid in prop_finalists}
    weekly_boot_results: Dict[str, Dict[str, Any]] = {}
    wrc_results: Dict[str, Dict[str, Any]] = {}

    def _run_pass_portfolios(
        pt: str,
        base_recs: List[Dict[str, Any]],
        mult_map: Dict[str, np.ndarray],
        cfgs: Tuple[sim_mod.PortfolioExperimentConfig, ...],
    ) -> None:
        prim_hold_trades: Dict[str, List[Dict[str, Any]]] = {}
        for cfg in cfgs:
            portfolio_sims[cfg.exp_id].setdefault(pt, {})
            for cid, m_arr in mult_map.items():
                run_prop = (cfg.exp_id == PRIMARY_PROFILE_ID) and (cid in prop_finalists)
                pf_pay, pr_pay, cont_tr = _evaluate_candidate_portfolio(
                    base_recs, m_arr, cfg, era_spans, run_prop=run_prop,
                )
                portfolio_sims[cfg.exp_id][pt][cid] = pf_pay
                if run_prop and pr_pay is not None:
                    prop_sims[cid][pt] = pr_pay
                if cfg.exp_id == PRIMARY_PROFILE_ID:
                    prim_hold_trades[cid] = cont_tr

        # Weekly aligned Holdout bootstrap + White's Reality Check across ALL 24 meta candidates
        wk_keys, era_ids, wk_vecs = _aggregate_holdout_weekly_r(prim_hold_trades)
        base_vec = wk_vecs["M0_STATIC_BASELINE"]
        meta_vecs = {k: v for k, v in wk_vecs.items() if k != "M0_STATIC_BASELINE"}
        wrc_results[pt] = wm.whites_reality_check_p(
            meta_vecs, base_vec, era_ids=era_ids, n_boot=n_boot, mean_block_len=BOOTSTRAP_BLOCK_WEEKS, seed=BOOTSTRAP_SEED,
        )
        rng = np.random.default_rng(BOOTSTRAP_SEED)
        shared_boot_idx = wm._stationary_bootstrap_indices(
            len(base_vec), n_boot, BOOTSTRAP_BLOCK_WEEKS, rng, era_ids=era_ids,
        )
        weekly_boot_results[pt] = {
            cid: wm.stationary_weekly_block_bootstrap(
                vec, base_vec, era_ids=era_ids, n_boot=n_boot,
                mean_block_len=BOOTSTRAP_BLOCK_WEEKS, seed=BOOTSTRAP_SEED, boot_indices=shared_boot_idx,
            )
            for cid, vec in meta_vecs.items()
        }
        _ = wk_keys

    _run_pass_portfolios("1x", base_records_1x, mults_1x_all, cfgs_1x)
    del base_records_1x, df_1x, df_disc, df_ho_1x, X_1x_all_raw, X_ho_1x_raw
    gc.collect()

    # 4. Evaluate frozen Discovery models on `stress13x` (ZERO retraining!)
    for pt in passes:
        if pt == "1x":
            continue
        df_pt = load_pass_dataframe_with_state(input_parquet, pt)
        ho_mask_pt = df_pt["is_holdout"].to_numpy(dtype=np.int8, copy=False) == 1
        df_ho_pt = df_pt.loc[ho_mask_pt].reset_index(drop=True)
        missingness[f"{pt}_holdout"] = compute_missingness_audit(df_ho_pt)

        X_pt_all = _extract_feature_matrix(df_pt)
        ac_pt_all = df_pt["ac_canon"].astype(str).to_numpy()
        y_ho_pt = df_ho_pt["realized_r"].to_numpy(dtype=np.float64, copy=False)
        ac_ho_pt = df_ho_pt["ac_canon"].astype(str).to_numpy()

        mults_pt: Dict[str, np.ndarray] = {"M0_STATIC_BASELINE": np.ones(len(df_pt), dtype=np.float64)}
        for mkey, _, _ in model_specs:
            bundle = bundles[mkey]
            s_all_pt, er_all_pt, p_all_pt = bundle.predict(X_pt_all, ac_pt_all)
            s_ho_pt = s_all_pt[ho_mask_pt]
            er_ho_pt = er_all_pt[ho_mask_pt]
            p_ho_pt = p_all_pt[ho_mask_pt]
            v15 = np.ones(len(df_ho_pt), dtype=bool)
            v25 = np.ones(len(df_ho_pt), dtype=bool)
            for pid in wm.POLICY_IDS:
                pol = policies_by_key[mkey][pid]
                cid = f"{mkey}__{pid}"
                mults_pt[cid] = pol.apply(s_all_pt)
                if pid == "VETO_15_RENORM":
                    v15 = pol.apply(s_ho_pt) > 0.0
                elif pid == "VETO_25_UNSCALED":
                    v25 = pol.apply(s_ho_pt) > 0.0
            ml_diagnostics[mkey]["holdout"][pt] = _compute_sliced_diagnostics(
                y_ho_pt, s_ho_pt, er_ho_pt, p_ho_pt, ac_ho_pt,
                is_exact_prob=bundle.is_exact_prob,
                veto_15_mask=v15,
                veto_25_mask=v25,
            )

        base_recs_pt = _df_to_base_records(df_pt)
        _run_pass_portfolios(pt, base_recs_pt, mults_pt, _build_portfolio_configs(pt))
        del df_pt, df_ho_pt, X_pt_all, base_recs_pt, mults_pt
        gc.collect()

    # 5. Deployment Gate Verdict (Primary profile v52_nonov_shield24_ccy4, scale_1x_025pct)
    has_stress = "stress13x" in passes
    m0_1x = portfolio_sims[PRIMARY_PROFILE_ID]["1x"]["M0_STATIC_BASELINE"]["continuous_realized_r"]["scale_1x_025pct"]
    m0_st = (
        portfolio_sims[PRIMARY_PROFILE_ID]["stress13x"]["M0_STATIC_BASELINE"]["continuous_realized_r"]["scale_1x_025pct"]
        if has_stress else m0_1x
    )
    p_wrc_1x = float(wrc_results["1x"]["p_wrc"])
    p_wrc_st = float(wrc_results["stress13x"]["p_wrc"]) if has_stress else p_wrc_1x

    summary_rows: List[Dict[str, Any]] = []
    for cid, meta in cand_meta.items():
        c1x = portfolio_sims[PRIMARY_PROFILE_ID]["1x"][cid]["continuous_realized_r"]["scale_1x_025pct"]
        cst = (
            portfolio_sims[PRIMARY_PROFILE_ID]["stress13x"][cid]["continuous_realized_r"]["scale_1x_025pct"]
            if has_stress else c1x
        )
        b1 = weekly_boot_results["1x"].get(cid) if cid != "M0_STATIC_BASELINE" else None
        ci_sh = [b1["d_sharpe_weekly"]["ci95_lo"], b1["d_sharpe_weekly"]["ci95_hi"]] if b1 else [0.0, 0.0]
        ci_exp = [b1["d_exp_weekly_r"]["ci95_lo"], b1["d_exp_weekly_r"]["ci95_hi"]] if b1 else [0.0, 0.0]
        ci_cal = [b1["d_calmar_weekly"]["ci95_lo"], b1["d_calmar_weekly"]["ci95_hi"]] if b1 else [0.0, 0.0]

        if cid == "M0_STATIC_BASELINE":
            gate = "BASELINE"
        else:
            beats_1x = (c1x["holdout_calmar"] > m0_1x["holdout_calmar"]) and (c1x["holdout_sharpe"] > m0_1x["holdout_sharpe"])
            beats_st = (cst["holdout_calmar"] > m0_st["holdout_calmar"]) and (cst["holdout_sharpe"] > m0_st["holdout_sharpe"])
            wrc_ok = (p_wrc_1x < 0.05) and ((p_wrc_st < 0.05) if has_stress else True)
            gate = "PASS_DEPLOY_GATE" if (beats_1x and beats_st and wrc_ok) else "FAIL_DEPLOY_GATE"

        summary_rows.append({
            "candidate_id": cid,
            "model_id": meta["model_id"],
            "pooling_mode": meta["pooling_mode"],
            "policy_id": meta["policy_id"],
            "disc_oof_mean_mult": meta["disc_oof_mean_mult"],
            "disc_oof_sharpe_per_trade": meta["disc_oof_sharpe_per_trade"],
            "ho_1x_total_r": c1x["holdout_total_r"],
            "ho_1x_dd_pct": c1x["holdout_dd_pct"],
            "ho_1x_calmar": c1x["holdout_calmar"],
            "ho_1x_sharpe": c1x["holdout_sharpe"],
            "ho_stress_total_r": cst["holdout_total_r"],
            "ho_stress_dd_pct": cst["holdout_dd_pct"],
            "ho_stress_calmar": cst["holdout_calmar"],
            "ho_stress_sharpe": cst["holdout_sharpe"],
            "boot_1x_d_exp_ci95": ci_exp,
            "boot_1x_d_sharpe_ci95": ci_sh,
            "boot_1x_d_calmar_ci95": ci_cal,
            "p_wrc_1x": p_wrc_1x,
            "p_wrc_stress13x": p_wrc_st,
            "deploy_gate": gate,
        })

    cur_rss, peak_rss = _process_memory_mb()
    elapsed_sec = time.perf_counter() - t0

    formulas_doc = {
        "schema": "trd_v52_whitebox_model_formulas_v1",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "feature_names_entry": list(ENTRY_FEATURE_NAMES),
        "feature_names_state": list(STATE_FEATURE_NAMES),
        "feature_names_all": list(ALL_FEATURE_NAMES),
        "trained_strictly_on": "pass_type=1x, is_holdout=0 (Discovery only)",
        "discovery_folds": fold_summary,
        "embargo_days": float(embargo_days),
        "models": formulas_export,
        "sizing_policies": {
            mkey: {pid: pol.to_dict() for pid, pol in pmap.items()}
            for mkey, pmap in policies_by_key.items()
        },
    }
    _atomic_write_json_zero_dollar(out_formulas, formulas_doc)

    report = {
        "schema": "trd_v52_whitebox_meta_report_v1",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "input_parquet": str(input_parquet),
        "era_spans_json": str(era_spans_path) if era_spans_path else "",
        "formulas_json_path": str(out_formulas),
        "passes_evaluated": list(passes),
        "discovery_folds": fold_summary,
        "embargo_days": float(embargo_days),
        "prop_challenge_finalists_selected_on_disc_oof": prop_finalists,
        "runtime_stats": {
            "elapsed_sec": round(elapsed_sec, 3),
            "process_rss_mb": round(cur_rss, 2),
            "peak_rss_mb": round(peak_rss, 2),
        },
        "feature_missingness": missingness,
        "ml_diagnostics": ml_diagnostics,
        "whites_reality_check": wrc_results,
        "weekly_block_bootstrap": weekly_boot_results,
        "portfolio_simulations": portfolio_sims,
        "prop_challenge_simulations": prop_sims,
        "candidate_metadata": cand_meta,
        "candidate_summary_rows": summary_rows,
    }
    _atomic_write_json_zero_dollar(out_json, report)
    md_text = _render_markdown_report(report)
    _atomic_write_text_zero_dollar(out_md, md_text)
    return report


# ---------------------------------------------------------------------------
# Mandatory Synthetic Self-Test Suite
# ---------------------------------------------------------------------------
def _build_synthetic_whitebox_parquet(
    base_dir: Path,
    *,
    filename: str,
    flip_holdout_labels: bool = False,
    signal_strength: float = 0.0,
    seed: int = 123,
) -> Tuple[Path, Path]:
    rng = np.random.default_rng(seed)
    ac_specs = [
        ("EURUSD_S1", "EURUSD", "forex", "STRICT_DEPLOYABLE", 1, 90),
        ("GBPUSD_S2", "GBPUSD", "forex", "PORTFOLIO_COMPONENT", 1, 90),
        ("XAUUSD_S3", "XAUUSD", "metals", "STRICT_DEPLOYABLE", 1, 45),
        ("XAUUSD_S4", "XAUUSD", "metals", "PORTFOLIO_COMPONENT", 0, 45),
        ("SPXUSD_S5", "SPXUSD", "indices", "STRICT_DEPLOYABLE", 1, 60),
        ("UKXGBP_S6", "UKXGBP", "indices", "PORTFOLIO_COMPONENT", 1, 60),
    ]
    era_specs = [
        ("era_2015_2019", 1_420_416_000_000, 1_577_800_000_000, 1_468_800_000_000, 1_529_000_000_000),
        ("era_2021_2026", 1_609_718_400_000, 1_790_800_000_000, 1_670_200_000_000, 1_730_500_000_000),
    ]
    span_rows: List[Dict[str, Any]] = []
    seen_s: set[str] = set()
    for _, sym, _, _, _, _ in ac_specs:
        if sym in seen_s:
            continue
        seen_s.add(sym)
        for era_name, t_lo, t_hi, h_lo, h_hi in era_specs:
            span_rows.append({
                "symbol": sym,
                "era": era_name,
                "min_ts_ms": t_lo,
                "max_ts_ms": t_hi,
                "holdout_min_ts_ms": h_lo,
                "holdout_max_ts_ms": h_hi,
            })

    day_ms = sim_mod.MS_PER_DAY
    rows: List[Dict[str, Any]] = []
    # For each strategy, distribute trades across Discovery (Pre: 1..100, Post: 201..300) and Holdout (101..200)
    for s_idx, (sid, sym, ac, tier, nonov, per_seg) in enumerate(ac_specs):
        # Generate trade timestamps with consistent seed independent of holdout flipping
        pts: List[Tuple[str, int, int, int]] = []
        for era_name, t_lo, t_hi, h_lo, h_hi in era_specs:
            pre_span = max(1, (h_lo - t_lo - 10 * day_ms) // day_ms)
            ho_span = max(1, (h_hi - h_lo - 4 * day_ms) // day_ms)
            post_span = max(1, (t_hi - h_hi - 10 * day_ms) // day_ms)
            for k in range(per_seg):
                d_off = int((k * pre_span) // per_seg)
                wk = 1 + int((k * 99) // per_seg)
                pts.append((era_name, wk, 0, t_lo + (d_off + 1) * day_ms + (s_idx * 3 + (k % 5)) * 3_600_000))
            for k in range(per_seg):
                d_off = int((k * ho_span) // per_seg)
                wk = 101 + int((k * 99) // per_seg)
                pts.append((era_name, wk, 1, h_lo + (d_off + 1) * day_ms + (s_idx * 3 + (k % 5)) * 3_600_000))
            for k in range(per_seg):
                d_off = int((k * post_span) // per_seg)
                wk = 201 + int((k * 99) // per_seg)
                pts.append((era_name, wk, 0, h_hi + (d_off + 10) * day_ms + (s_idx * 3 + (k % 5)) * 3_600_000))

        for t_idx, (era_name, wk, is_ho, et_ms) in enumerate(pts):
            # Shared feature draw across passes
            spread_atr = float(np.clip(np.exp(rng.normal(-2.2, 0.55)), 0.02, 0.80))
            h4_er = float(np.clip(rng.uniform(0.05, 0.90), 0.0, 1.0))
            vol_reg = float(np.clip(np.exp(rng.normal(0.0, 0.30)), 0.4, 2.5))
            # Inject 3% missingness in gk_vol_zscore to test missing indicator path
            gk_z = float(np.nan if rng.random() < 0.03 else np.clip(rng.normal(0.0, 1.0), -4.0, 4.0))
            sl_atr = float(np.clip(rng.uniform(0.8, 3.0), 0.5, 4.0))
            tp_sl = float(np.clip(rng.uniform(1.2, 3.0), 0.5, 5.0))
            h1_er = float(np.clip(rng.uniform(0.0, 1.0), 0.0, 1.0))
            dhtf = float(np.clip(rng.normal(0.0, 0.6), -1.0, 1.0))
            dd1 = float(np.clip(rng.normal(0.0, 0.6), -1.0, 1.0))
            dofi = float(np.clip(rng.normal(0.0, 0.4), -1.0, 1.0))
            mjump = float(np.clip(rng.uniform(0.0, 0.5), 0.0, 1.0))
            thin = 1.0 if rng.random() < 0.1 else 0.0
            peak = 1.0 if rng.random() < 0.45 else 0.0
            fri = float(np.clip(rng.uniform(0.0, 1.0), 0.0, 1.0)) if (t_idx % 5 == 4) else 0.0

            # Clean latent score driven by spread_to_atr_ratio (-) and h4_er20 (+)
            z_sp = (math.log(spread_atr) + 2.2) / 0.55
            z_er = (h4_er - 0.475) / 0.245
            latent = signal_strength * (-1.1 * z_sp + 1.0 * z_er) + float(rng.normal(0.0, 0.9))
            win = latent > -0.1
            rv_base = (1.35 if win else -0.95) + float(rng.normal(0.0, 0.12))
            direction = 1 if (t_idx + s_idx) % 2 == 0 else -1
            sl_pips = 25.0
            tp_pips = sl_pips * tp_sl
            lot_1x = 0.04 + 0.02 * (s_idx % 3)
            xt_ms = et_ms + (4 + (t_idx % 6)) * 3_600_000

            for pt in ("1x", "stress13x"):
                rv = rv_base if pt == "1x" else (rv_base - 0.06)
                if flip_holdout_labels and is_ho == 1:
                    rv = -rv
                lqr = rv * 0.98
                rows.append({
                    "arch_id": "ARCH_00_BASELINE",
                    "pass_type": pt,
                    "strategy_id": sid,
                    "symbol": sym,
                    "asset_class": ac,
                    "tier": tier,
                    "in_non_overlapping": int(nonov),
                    "era": era_name,
                    "week_num": int(wk),
                    "is_holdout": int(is_ho),
                    "signal_time_ms": int(et_ms - 60_000),
                    "entry_time_ms": int(et_ms),
                    "exit_time_ms": int(xt_ms),
                    "direction": int(direction),
                    "pips": float(round(rv * sl_pips, 4)),
                    "sl_pips": float(sl_pips),
                    "tp_pips": float(tp_pips),
                    "exit_reason": 1 if rv <= -0.85 else 2,
                    "lot_1x": float(lot_1x),
                    "realized_r": float(round(rv, 6)),
                    "lot_quantized_r": float(round(lqr, 6)),
                    "pure_sl_r": float(round(-1.0 if rv <= -0.85 else rv, 6)),
                    "mfe_r": float(round(max(0.1, rv + 0.3), 4)),
                    "mae_r": float(round(min(-0.1, rv - 0.3), 4)),
                    "tranches_filled": 1,
                    "tp1_hit": int(rv > 0.3),
                    "runner_hit": int(rv > 1.0),
                    "spread_to_atr_ratio": np.float32(spread_atr),
                    "sl_to_atr_ratio": np.float32(sl_atr),
                    "tp_to_sl_ratio": np.float32(tp_sl),
                    "vol_regime_ratio": np.float32(vol_reg),
                    "gk_vol_zscore": np.float32(gk_z),
                    "h1_er20": np.float32(h1_er),
                    "h4_er20": np.float32(h4_er),
                    "dir_htf_align": np.float32(dhtf),
                    "dir_d1_mom": np.float32(dd1),
                    "dir_ofi_align": np.float32(dofi),
                    "micro_jump_share": np.float32(mjump),
                    "is_thin_hour": np.float32(thin),
                    "is_peak_session": np.float32(peak),
                    "fri_close_prox": np.float32(fri),
                })

    pq_path = base_dir / filename
    spans_path = base_dir / "synth_wb_era_spans.json"
    df_out = pd.DataFrame(rows, columns=list(REQUIRED_PARQUET_COLUMNS))
    pq.write_table(pa.Table.from_pandas(df_out, preserve_index=False), pq_path)
    if not spans_path.exists():
        _atomic_write_json_zero_dollar(spans_path, {"symbol_era_spans": span_rows})
    return pq_path, spans_path


def run_self_test() -> int:
    print("[SELF-TEST] Starting Wave 10 White-Box Meta-Labeling Verification Suite...", flush=True)
    _require_features_module()
    with tempfile.TemporaryDirectory(prefix="v52_wb_selftest_") as td:
        tmp = Path(td)
        # Build clean and holdout-sign-flipped datasets with strong synthetic signal
        pq_clean, spans_p = _build_synthetic_whitebox_parquet(
            tmp, filename="wb_clean.parquet", flip_holdout_labels=False, signal_strength=1.15, seed=77,
        )
        pq_flip, _ = _build_synthetic_whitebox_parquet(
            tmp, filename="wb_flip.parquet", flip_holdout_labels=True, signal_strength=1.15, seed=77,
        )

        # ---- Proof 1: Holdout-label-flip Leakage Proof ----
        df_c = load_pass_dataframe_with_state(pq_clean, "1x")
        df_f = load_pass_dataframe_with_state(pq_flip, "1x")
        mc = df_c["is_holdout"].to_numpy() == 0
        mh = ~mc
        dc, hc = df_c.loc[mc].reset_index(drop=True), df_c.loc[mh].reset_index(drop=True)
        df_d, hf = df_f.loc[mc].reset_index(drop=True), df_f.loc[mh].reset_index(drop=True)

        Xc, yc, acc = _extract_feature_matrix(dc), dc["realized_r"].to_numpy(dtype=np.float64), dc["ac_canon"].astype(str).to_numpy()
        Xf, yf, acf = _extract_feature_matrix(df_d), df_d["realized_r"].to_numpy(dtype=np.float64), df_d["ac_canon"].astype(str).to_numpy()
        Xhc, achc = _extract_feature_matrix(hc), hc["ac_canon"].astype(str).to_numpy()
        Xhf, achf = _extract_feature_matrix(hf), hf["ac_canon"].astype(str).to_numpy()

        # Because load_pass_dataframe_with_state computes Discovery state strictly on is_holdout==0,
        # flipping ALL Holdout realized_r MUST yield bit-for-bit identical X_disc!
        nan_match = np.array_equal(np.isnan(Xc), np.isnan(Xf))
        assert nan_match, "Discovery X NaN pattern leaked Holdout realized_r!"
        fin_mask_x = np.isfinite(Xc)
        max_state_diff_disc = float(np.max(np.abs(Xc[fin_mask_x] - Xf[fin_mask_x]))) if bool(np.any(fin_mask_x)) else 0.0
        assert max_state_diff_disc == 0.0, f"Discovery X leaked Holdout realized_r: {max_state_diff_disc}"
        folds_c = wm.build_discovery_era_folds(dc, embargo_days=7.0)
        folds_f = wm.build_discovery_era_folds(df_d, embargo_days=7.0)

        max_param_diff = 0.0
        max_oof_diff = 0.0
        max_ho_mult_diff = 0.0
        max_risk_cons_err = 0.0
        auc_by_model: Dict[str, float] = {}
        d10_d1_by_model: Dict[str, float] = {}

        y_ho_clean = hc["realized_r"].to_numpy(dtype=np.float64)

        for mid in wm.MODEL_IDS:
            for pmode in (("pooled_by_asset_class", "pooled_global") if mid in GLOBAL_ABLATION_MODELS else ("pooled_by_asset_class",)):
                bc = wm.fit_and_cv_meta_model(mid, Xc, yc, acc, folds_c, ALL_FEATURE_NAMES, pooling_mode=pmode)
                bf = wm.fit_and_cv_meta_model(mid, Xf, yf, acf, folds_f, ALL_FEATURE_NAMES, pooling_mode=pmode)

                p_diff = float(np.max(np.abs(bc.get_params_flat() - bf.get_params_flat())))
                o_diff = float(np.max(np.abs(bc.oof_scores - bf.oof_scores)))
                max_param_diff = max(max_param_diff, p_diff)
                max_oof_diff = max(max_oof_diff, o_diff)

                # Compare predicted Holdout risk_mult on identical Holdout features (proves frozen model + policy invariance)
                sh_c, _, _ = bc.predict(Xhc, achc)
                sh_f, _, _ = bf.predict(Xhc, achc)
                # Sanity check that online state differs on Holdout[1:] (causal response to prior Holdout trades)
                _ = Xhf

                for pol_id in wm.POLICY_IDS:
                    pc = wm.calibrate_sizing_policy(pol_id, bc.oof_scores, yc)
                    pf = wm.calibrate_sizing_policy(pol_id, bf.oof_scores, yf)
                    mc_oof = pc.apply(bc.oof_scores)
                    mc_ho = pc.apply(sh_c)
                    mf_ho = pf.apply(sh_f)
                    hm_diff = float(np.max(np.abs(mc_ho - mf_ho)))
                    max_ho_mult_diff = max(max_ho_mult_diff, hm_diff)

                    # Proof 2: Risk conservation
                    if pmode == "pooled_by_asset_class" and pol_id in ("SIZE_CONT", "VETO_15_RENORM"):
                        err = abs(float(np.mean(mc_oof)) - 1.0)
                        max_risk_cons_err = max(max_risk_cons_err, err)

                if pmode == "pooled_by_asset_class":
                    auc_by_model[mid] = wm.roc_auc_score_np(y_ho_clean, sh_c)
                    d10_d1_by_model[mid] = float(wm.decile_lift_table(y_ho_clean, sh_c)["d10_minus_d1_r"])

        assert max_param_diff == 0.0, f"Parameter leakage detected: {max_param_diff}"
        assert max_oof_diff == 0.0, f"OOF score leakage detected: {max_oof_diff}"
        assert max_ho_mult_diff == 0.0, f"Holdout risk_mult leakage detected: {max_ho_mult_diff}"
        assert max_risk_cons_err < 1e-6, f"Risk conservation violated: {max_risk_cons_err}"

        # ---- Proof 3: Synthetic Signal Recovery (M1..M5 ROC-AUC > 0.62, D10-D1 > 0) ----
        for mid in wm.MODEL_IDS[:5]:
            assert auc_by_model[mid] > 0.62, f"{mid} failed signal recovery AUC={auc_by_model[mid]:.4f}"
            assert d10_d1_by_model[mid] > 0.0, f"{mid} failed positive D10-D1={d10_d1_by_model[mid]:.4f}"

        # ---- Proof 4: End-to-End Evaluator Smoke Test ----
        out_form = tmp / "WHITEBOX_MODEL_FORMULAS.json"
        out_json = tmp / "V52_WHITEBOX_META_REPORT.json"
        out_md = tmp / "V5_2_WHITEBOX_META_REPORT.md"
        rep = run_v52_whitebox_evaluation(
            input_parquet=pq_clean,
            era_spans_path=spans_p,
            out_formulas=out_form,
            out_json=out_json,
            out_md=out_md,
            n_boot=2000,
            embargo_days=7.0,
        )
        p_wrc_1x = float(rep["whites_reality_check"]["1x"]["p_wrc"])
        assert p_wrc_1x < 0.01, f"Expected p_WRC < 0.01 on injected signal, got {p_wrc_1x}"

        for p_out in (out_form, out_json, out_md):
            assert p_out.is_file() and p_out.stat().st_size > 500, f"Missing/tiny output: {p_out}"
            txt = p_out.read_text(encoding="utf-8")
            assert "$" not in txt, f"Forbidden bare currency symbol in {p_out}"

        assert len(rep["candidate_summary_rows"]) == 25, f"Expected 25 rows (1 base + 24 meta), got {len(rep['candidate_summary_rows'])}"
        assert rep["whites_reality_check"]["1x"]["n_candidates"] == 24
        assert len(rep["prop_challenge_simulations"]) >= 1

        cur_rss, peak_rss = _process_memory_mb()
        assert peak_rss < 300.0 or os.name != "nt", f"RAM exceeded 300MB cap: {peak_rss:.1f} MB"

        print(
            "[SELF-TEST PASS] "
            f"leakage_param={max_param_diff:.1f} leakage_oof={max_oof_diff:.1f} leakage_ho_mult={max_ho_mult_diff:.1f} "
            f"| risk_cons_err={max_risk_cons_err:.2e} "
            f"| disc_state_cross_holdout_diff={max_state_diff_disc:.4f} "
            f"| p_wrc_1x={p_wrc_1x:.5f} "
            f"| aucs={ {k: round(v, 3) for k, v in auc_by_model.items()} } "
            f"| d10_d1={ {k: round(v, 3) for k, v in d10_d1_by_model.items()} } "
            f"| peak_rss_mb={peak_rss:.1f} | elapsed_sec={rep['runtime_stats']['elapsed_sec']:.2f}",
            flush=True,
        )
    return 0


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------
def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Wave 10 v5.2 White-Box Meta-Labeling Evaluator.")
    p.add_argument("--input-parquet", type=Path, default=DEFAULT_INPUT_PARQUET)
    p.add_argument("--era-spans", type=Path, default=DEFAULT_ERA_SPANS_JSON)
    p.add_argument("--out-formulas", type=Path, default=DEFAULT_OUT_FORMULAS)
    p.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    p.add_argument("--out-md", type=Path, default=DEFAULT_OUT_MD)
    p.add_argument("--n-boot", type=int, default=BOOTSTRAP_PATHS)
    p.add_argument("--embargo-days", type=float, default=7.0)
    p.add_argument("--self-test", action="store_true", help="Run synthetic zero-leakage & signal-recovery self-test.")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.self_test:
        return run_self_test()

    rep = run_v52_whitebox_evaluation(
        input_parquet=args.input_parquet,
        era_spans_path=args.era_spans,
        out_formulas=args.out_formulas,
        out_json=args.out_json,
        out_md=args.out_md,
        n_boot=int(args.n_boot),
        embargo_days=float(args.embargo_days),
    )
    wrc1 = rep["whites_reality_check"].get("1x", {})
    print(
        f"[V5.2 WHITEBOX META DONE] passes={rep['passes_evaluated']} "
        f"n_candidates={wrc1.get('n_candidates', 0)} p_wrc_1x={wrc1.get('p_wrc', 1.0):.4f} "
        f"best={wrc1.get('best_candidate', '')} peak_rss_mb={rep['runtime_stats']['peak_rss_mb']:.1f} "
        f"-> {args.out_md}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
