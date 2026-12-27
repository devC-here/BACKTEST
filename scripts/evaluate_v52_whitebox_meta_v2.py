#!/usr/bin/env python3
"""
Wave 10 v5.2 White-Box Meta-Labeling Evaluator v2
(`scripts/evaluate_v52_whitebox_meta_v2.py`)
=================================================
Confound-free, 1R-normalized, pure-NumPy/SciPy white-box meta-labeling
evaluator on the centered 100/100/100 Discovery/Holdout split.

Key upgrades over v1 (`scripts/evaluate_v52_whitebox_meta.py`):
  1. Exact 1R normalization on load for the 4 fixed-lot `GER40` strategies
     (both `1x` and `stress13x`), matching `GER40_P3C_NT_3X` atr_norm sizing
     (`USD 75`, `pip_val_usd = 1.10`, `0.01`-lot rounding, `[0.01, 2.00]` clamp)
     while keeping `pure_sl_r` untouched (already pure 1R).
  2. Strict Discovery-only quarantine for recomputed online trade-state
     features (`compute_causal_trade_state_features` runs AFTER 1R
     normalization, on `is_holdout == 0` rows separately so Holdout never
     contaminates `Era_Post` Discovery state).
  3. Three clean confound-free feature sets with ZERO `tp_to_sl_ratio` /
     `sl_to_atr_ratio` strategy-geometry leakage:
       - `MARKET_ONLY_12`
       - `MARKET_CORE_7`
       - `MARKET_PLUS_STATE_15`
  4. Expected-R-aligned white-box models (10 model-scope fits x 3 sizing
     policies = 30 meta candidates + 2 static baselines):
       - `V2_M0_BASELINE_60` (static 1.0x across 1R-normalized fleet)
       - `V2_M0_BASELINE_55_NOGER40` (static 1.0x excluding `GER40`)
       - `V2_M1_RWLOG` (payoff-weighted L2 logistic regression)
       - `V2_M2_HUBER` (reuses `M2L1HuberExpectedR` verbatim)
       - `V2_M3_MONOGAM` (reuses `M3MonotonicGamEbm` verbatim with non-positive
         constraints on `spread_to_atr_ratio` and `micro_jump_share`)
     Scopes: `ALL_60` (global pooled) and `INDICES_ONLY` (trained and applied
     strictly on `indices`; `forex` and `metals` stay untouched at 1.0x).
     Policies: `SIZE_CONT` (`[0.50, 1.50]`, `mean == 1.000` on routed Disc OOF),
     `VETO_15_RENORM` (`mean == 1.000`), and `VETO_20_UNSCALED`.
  5. Dual portfolio overlays on `1x` and `stress13x` (`0.25%/R` and `0.75%/R`,
     continuous and `0.01`-lot quantized):
       - `v52_60_nonov_shield24_ccy4`
       - `v52_60_ger40cap1_shield24_ccy4` (`GER40` capped at 1 concurrent open)
  6. Deep Blind Holdout diagnostics: Dual-era Holdout stability (Era 1 vs
     Era 2), `forex`/`indices`/`metals`/`GER40` slices, 2,000-path stationary
     weekly block bootstrap, White's Reality Check across all 30 candidates
     simultaneously, and rolling 5-day prop challenges on BOTH Full-10.7yr and
     Holdout-only starts.

Exports (strictly ZERO bare currency symbols anywhere in JSON or Markdown):
  - `v5.2/whitebox_meta/WHITEBOX_V2_FORMULAS.json`
  - `v5.2/whitebox_meta/V52_WHITEBOX_META_V2_REPORT.json`
  - `v5.2/V5_2_WHITEBOX_META_V2_REPORT.md`

Usage (PowerShell 5.1, OPENBLAS_NUM_THREADS=1):
  .venv\\Scripts\\python.exe -u scripts/evaluate_v52_whitebox_meta_v2.py --self-test
  .venv\\Scripts\\python.exe -u scripts/evaluate_v52_whitebox_meta_v2.py
"""
from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
import gc
import heapq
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
from scipy.optimize import minimize
from scipy.special import expit

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts import simulate_v51_deployed_portfolio as sim_mod  # noqa: E402
from ta_edge_sop import whitebox_meta_features as wf  # noqa: E402
from ta_edge_sop import whitebox_meta_models as wm  # noqa: E402

# ---------------------------------------------------------------------------
# Paths, Constants, and Clean Feature Contracts
# ---------------------------------------------------------------------------
V52_DIR: Path = ROOT_DIR / "v5.2"
WHITEBOX_DIR: Path = V52_DIR / "whitebox_meta"
DEFAULT_INPUT_PARQUET: Path = WHITEBOX_DIR / "v52_60strat_10yr_features_trades.parquet"
DEFAULT_ERA_SPANS_JSON: Path = WHITEBOX_DIR / "v52_60strat_era_spans.json"
DEFAULT_OUT_FORMULAS: Path = WHITEBOX_DIR / "WHITEBOX_V2_FORMULAS.json"
DEFAULT_OUT_JSON: Path = WHITEBOX_DIR / "V52_WHITEBOX_META_V2_REPORT.json"
DEFAULT_OUT_MD: Path = V52_DIR / "V5_2_WHITEBOX_META_V2_REPORT.md"

GER40_FIXED_LOT_4: frozenset[str] = frozenset({
    "GER40_C2_4X_WX_01M180_PX_02M60_SE_07M180",
    "GER40_C2_5X_DX_03M240_WX_01M180_LX_03M120_S09",
    "GER40_COMP_2X_WX_01M180_SW_03M60",
    "GER40_WX_01_M180_REF060",
})
GER40_REF_PREFIX: str = "GER40_P3C_NT_3X"
GER40_RISK_BUDGET: float = 75.0
GER40_PIP_VAL: float = 1.10
GER40_LOT_STEP: float = 0.01
GER40_LOT_MIN: float = 0.01
GER40_LOT_MAX: float = 2.00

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
REQUIRED_PARQUET_COLUMNS: Tuple[str, ...] = STANDARD_TRADE_COLUMNS + ENTRY_FEATURE_NAMES

# 3 Clean Confound-Free Feature Sets (ZERO tp_to_sl_ratio / sl_to_atr_ratio!)
MARKET_ONLY_12: Tuple[str, ...] = (
    "spread_to_atr_ratio",
    "vol_regime_ratio",
    "gk_vol_zscore",
    "h1_er20",
    "h4_er20",
    "dir_htf_align",
    "dir_d1_mom",
    "dir_ofi_align",
    "micro_jump_share",
    "is_thin_hour",
    "is_peak_session",
    "fri_close_prox",
)
MARKET_CORE_7: Tuple[str, ...] = (
    "spread_to_atr_ratio",
    "vol_regime_ratio",
    "gk_vol_zscore",
    "h4_er20",
    "dir_d1_mom",
    "dir_ofi_align",
    "micro_jump_share",
)
MARKET_PLUS_STATE_15: Tuple[str, ...] = MARKET_ONLY_12 + (
    "strat_roll20_exp_r",
    "ac_roll50_exp_r",
    "port_dd_state",
)
FORBIDDEN_LEAKAGE_FEATURES: frozenset[str] = frozenset({"tp_to_sl_ratio", "sl_to_atr_ratio"})

FEATURE_SETS: Dict[str, Tuple[str, ...]] = {
    "M12": MARKET_ONLY_12,
    "C7": MARKET_CORE_7,
    "MS15": MARKET_PLUS_STATE_15,
}
for _fs_name, _fs_cols in FEATURE_SETS.items():
    assert not (set(_fs_cols) & FORBIDDEN_LEAKAGE_FEATURES), f"Forbidden geometry feature in {_fs_name}"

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

V2_POLICY_IDS: Tuple[str, ...] = (
    "SIZE_CONT",
    "VETO_15_RENORM",
    "VETO_20_UNSCALED",
)

OVERLAY_IDS: Tuple[str, ...] = (
    "v52_60_nonov_shield24_ccy4",
    "v52_60_ger40cap1_shield24_ccy4",
)
PRIMARY_OVERLAY_ID: str = "v52_60_nonov_shield24_ccy4"
GER40CAP1_OVERLAY_ID: str = "v52_60_ger40cap1_shield24_ccy4"

BASELINE_60_ID: str = "V2_M0_BASELINE_60"
BASELINE_55_NOGER40_ID: str = "V2_M0_BASELINE_55_NOGER40"

RISK_SCALES: Tuple[Tuple[str, float, float, str], ...] = (
    ("scale_1x_025pct", 3.0, 1.0, "1x (0.25%/R, USD 75 on USD 30k)"),
    ("scale_3x_075pct", 1.0, 3.0, "3x (0.75%/R, USD 225 on USD 30k)"),
)

PROP_TARGET_PROFILES: Tuple[str, ...] = ("div_3.0", "div_1.5")
BOOTSTRAP_PATHS: int = 2000
BOOTSTRAP_BLOCK_WEEKS: float = 4.0
BOOTSTRAP_SEED: int = 20261226
DUAL_ERA_GATE_RULE: str = (
    "Candidate must beat V2_M0_BASELINE_60 on Blind Holdout in BOTH 1x and stress13x "
    "on Calmar AND Sharpe (scale_1x_025pct, continuous_realized_r), improve Holdout Calmar "
    "in BOTH Era 1 (era_2015_2019) and Era 2 (era_2021_2026) on BOTH 1x and stress13x, "
    "AND achieve White's Reality Check p_WRC < 0.05 on BOTH 1x and stress13x across all 30 candidates."
)

# 10 Exact Model-Scope Fits (x 3 Policies = 30 Meta Candidates)
V2_MODEL_SPECS: Tuple[Tuple[str, str, str, str], ...] = (
    # (spec_key, arch_kind, feature_set_key, scope)
    ("V2_M1_RWLOG_M12__ALL_60", "RWLOG", "M12", "ALL_60"),
    ("V2_M1_RWLOG_C7__ALL_60", "RWLOG", "C7", "ALL_60"),
    ("V2_M1_RWLOG_C7__INDICES_ONLY", "RWLOG", "C7", "INDICES_ONLY"),
    ("V2_M2_HUBER_M12__ALL_60", "HUBER", "M12", "ALL_60"),
    ("V2_M2_HUBER_M12__INDICES_ONLY", "HUBER", "M12", "INDICES_ONLY"),
    ("V2_M2_HUBER_C7__ALL_60", "HUBER", "C7", "ALL_60"),
    ("V2_M2_HUBER_C7__INDICES_ONLY", "HUBER", "C7", "INDICES_ONLY"),
    ("V2_M2_HUBER_MS15__ALL_60", "HUBER", "MS15", "ALL_60"),
    ("V2_M3_MONOGAM_C7__ALL_60", "MONOGAM", "C7", "ALL_60"),
    ("V2_M3_MONOGAM_C7__INDICES_ONLY", "MONOGAM", "C7", "INDICES_ONLY"),
)


# ---------------------------------------------------------------------------
# Process Memory & Atomic Zero-Dollar IO Helpers
# ---------------------------------------------------------------------------
def _assert_contracts() -> None:
    if tuple(wf.ENTRY_FEATURE_NAMES) != ENTRY_FEATURE_NAMES:
        raise AssertionError("ENTRY_FEATURE_NAMES mismatch between features and models modules")
    if tuple(wf.STATE_FEATURE_NAMES) != STATE_FEATURE_NAMES:
        raise AssertionError("STATE_FEATURE_NAMES mismatch between features and models modules")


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
    wf._assert_no_excluded_tokens(text, str(path))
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
# 1. Exact GER40 1R Reconstruction & Quarantined Parquet Loader
# ---------------------------------------------------------------------------
def reconstruct_ger40_atr_norm(
    sl_pips: np.ndarray,
    pips: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact local atr_norm reconstruction matching `GER40_P3C_NT_3X` to machine precision."""
    sl = np.asarray(sl_pips, dtype=np.float64)
    pp = np.asarray(pips, dtype=np.float64)
    lot_rd = np.clip(
        np.round((GER40_RISK_BUDGET / np.maximum(sl * GER40_PIP_VAL, 1e-9)) / GER40_LOT_STEP) * GER40_LOT_STEP,
        GER40_LOT_MIN,
        GER40_LOT_MAX,
    )
    realized_r = (pp * GER40_PIP_VAL * lot_rd) / GER40_RISK_BUDGET
    return lot_rd, realized_r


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


def load_pass_dataframe_v2(
    parquet_path: Path,
    pass_type: str,
    *,
    enforce_15_symbols_p05: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Streams `parquet_path` for `pass_type`, enforces `ARCH_00_BASELINE`, rejects
    excluded symbols, applies exact 1R reconstruction to `GER40_FIXED_LOT_4`
    (keeping `pure_sl_r` untouched), verifies symbol `p05(realized_r)` bounds
    on `1x` Discovery, and recomputes strictly quarantined online trade-state
    features AFTER 1R normalization.
    """
    _assert_contracts()
    pf = pq.ParquetFile(parquet_path)
    chunks: List[pd.DataFrame] = []
    for batch in pf.iter_batches(batch_size=100_000, columns=list(REQUIRED_PARQUET_COLUMNS)):
        bdf = batch.to_pandas()
        mask = bdf["pass_type"].astype(str).str.strip() == pass_type
        if not bool(mask.any()):
            continue
        chunks.append(bdf.loc[mask].copy())

    if not chunks:
        empty_cols = list(REQUIRED_PARQUET_COLUMNS) + list(STATE_FEATURE_NAMES) + ["ac_canon", "ac_v51"]
        return pd.DataFrame(columns=empty_cols), {"pass_type": pass_type, "rows_normalized": 0}

    df = pd.concat(chunks, ignore_index=True) if len(chunks) > 1 else chunks[0].reset_index(drop=True)
    del chunks

    uniq_arches = sorted({str(x).strip() for x in df["arch_id"].unique()})
    if len(uniq_arches) > 1:
        if "ARCH_00_BASELINE" not in uniq_arches:
            raise ValueError(f"Multiple arch_id values found without ARCH_00_BASELINE: {uniq_arches}")
        df = df.loc[df["arch_id"].astype(str).str.strip() == "ARCH_00_BASELINE"].reset_index(drop=True)

    syms_upper = df["symbol"].astype(str).str.strip().str.upper()
    sids_str = df["strategy_id"].astype(str).str.strip()
    excluded_set = {s.upper() for s in wf._excluded_symbol_tokens()}
    bad_syms = set(syms_upper.unique()) & excluded_set
    if bad_syms:
        raise AssertionError(f"Excluded symbol(s) found in parquet: {sorted(bad_syms)}")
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

    # --- 1. Exact 1R Normalization of the 4 GER40 Fixed-Lot Strategies ---
    g4_mask = df["strategy_id"].isin(GER40_FIXED_LOT_4).to_numpy(dtype=bool)
    norm_audit: Dict[str, Any] = {
        "pass_type": pass_type,
        "rows_total": int(len(df)),
        "rows_normalized": int(np.sum(g4_mask)),
        "strategies": {},
        "ger40_ref_check": None,
        "disc_1x_symbol_p05": {},
    }

    # Verify GER40_P3C_NT_3X reference match BEFORE modifying anything
    ref_mask = df["strategy_id"].str.startswith(GER40_REF_PREFIX, na=False).to_numpy(dtype=bool)
    if bool(np.any(ref_mask)):
        ref_sl = df.loc[ref_mask, "sl_pips"].to_numpy(dtype=np.float64, copy=False)
        ref_pp = df.loc[ref_mask, "pips"].to_numpy(dtype=np.float64, copy=False)
        ref_lot_rec, ref_rr_rec = reconstruct_ger40_atr_norm(ref_sl, ref_pp)
        ref_lot_orig = df.loc[ref_mask, "lot_1x"].to_numpy(dtype=np.float64, copy=False)
        ref_rr_orig = df.loc[ref_mask, "realized_r"].to_numpy(dtype=np.float64, copy=False)
        ref_lqr_orig = df.loc[ref_mask, "lot_quantized_r"].to_numpy(dtype=np.float64, copy=False)
        lot_diff = float(np.max(np.abs(ref_lot_rec - ref_lot_orig)))
        rr_diff = float(np.max(np.abs(ref_rr_rec - ref_rr_orig)))
        lqr_diff = float(np.max(np.abs(ref_rr_rec - ref_lqr_orig)))
        norm_audit["ger40_ref_check"] = {
            "n_rows": int(np.sum(ref_mask)),
            "lot_1x_max_diff": lot_diff,
            "realized_r_max_diff": rr_diff,
            "lot_quantized_r_max_diff": lqr_diff,
        }
        if rr_diff >= 1e-6 or lqr_diff >= 1e-6 or lot_diff >= 1e-6:
            raise AssertionError(
                f"GER40 reference reconstruction drift on {pass_type}: "
                f"lot={lot_diff:.2e} rr={rr_diff:.2e} lqr={lqr_diff:.2e}"
            )

    if bool(np.any(g4_mask)):
        g4_pos = np.flatnonzero(g4_mask)
        old_rr_all = df["realized_r"].to_numpy(dtype=np.float64, copy=True)
        old_lot_all = df["lot_1x"].to_numpy(dtype=np.float64, copy=True)
        sl_g4 = df["sl_pips"].to_numpy(dtype=np.float64, copy=False)[g4_pos]
        pp_g4 = df["pips"].to_numpy(dtype=np.float64, copy=False)[g4_pos]
        lot_new, rr_new = reconstruct_ger40_atr_norm(sl_g4, pp_g4)

        df.iloc[g4_pos, df.columns.get_loc("lot_1x")] = lot_new
        df.iloc[g4_pos, df.columns.get_loc("realized_r")] = rr_new
        df.iloc[g4_pos, df.columns.get_loc("lot_quantized_r")] = rr_new
        # Keep pure_sl_r untouched (already pure 1R) — verify median on SL trades
        for sid in sorted(GER40_FIXED_LOT_4):
            sm = df["strategy_id"].to_numpy() == sid
            if not bool(np.any(sm)):
                continue
            psl = df.loc[sm, "pure_sl_r"].to_numpy(dtype=np.float64, copy=False)
            exr = df.loc[sm, "exit_reason"].to_numpy(dtype=np.int16, copy=False)
            psl_sl_med = float(np.median(psl[exr == 1])) if bool(np.any(exr == 1)) else 0.0
            new_rr_s = df.loc[sm, "realized_r"].to_numpy(dtype=np.float64, copy=False)
            new_lot_s = df.loc[sm, "lot_1x"].to_numpy(dtype=np.float64, copy=False)
            norm_audit["strategies"][sid] = {
                "n_rows": int(np.sum(sm)),
                "old_lot_min": round(float(np.min(old_lot_all[sm])), 4),
                "old_lot_max": round(float(np.max(old_lot_all[sm])), 4),
                "new_lot_min": round(float(np.min(new_lot_s)), 4),
                "new_lot_max": round(float(np.max(new_lot_s)), 4),
                "old_p05_r": round(float(np.percentile(old_rr_all[sm], 5.0)), 4),
                "new_p05_r": round(float(np.percentile(new_rr_s, 5.0)), 4),
                "pure_sl_r_p05": round(float(np.percentile(psl, 5.0)), 4),
                "pure_sl_r_sl_median": round(psl_sl_med, 4),
            }
            if bool(np.any(exr == 1)) and not (-1.30 <= psl_sl_med <= -0.80):
                raise AssertionError(
                    f"pure_sl_r on SL exits for {sid} ({pass_type}) outside [-1.30, -0.80]: {psl_sl_med:.4f}"
                )

    # Assert post-normalization p05(realized_r) in [-1.30, -0.80] for every symbol in 1x Discovery
    if pass_type == "1x":
        disc_only = df.loc[df["is_holdout"].to_numpy(dtype=np.int8, copy=False) == 0]
        uniq_syms = sorted(disc_only["symbol"].unique())
        if enforce_15_symbols_p05 and len(uniq_syms) != 15:
            raise AssertionError(f"Expected 15 symbols in 1x Discovery, got {len(uniq_syms)}: {uniq_syms}")
        for sym in uniq_syms:
            r_sym = disc_only.loc[disc_only["symbol"] == sym, "realized_r"].to_numpy(dtype=np.float64, copy=False)
            p05 = float(np.percentile(r_sym, 5.0))
            norm_audit["disc_1x_symbol_p05"][str(sym)] = round(p05, 4)
            if not (-1.30 <= p05 <= -0.80):
                raise AssertionError(
                    f"1x Discovery p05(realized_r) out of [-1.30, -0.80] for {sym}: {p05:.4f}"
                )

    # --- 2. Recompute Online State Features Strictly AFTER 1R Normalization ---
    # Discovery (`is_holdout == 0`) sees ONLY Discovery rows so Holdout NEVER contaminates Era_Post state!
    # Holdout (`is_holdout == 1`) sees strictly prior closed trades (`exit_time_ms < entry_time_ms`).
    disc_mask_s = df["is_holdout"].to_numpy(dtype=np.int8, copy=False) == 0
    ho_mask_s = ~disc_mask_s
    for col in STATE_FEATURE_NAMES:
        df[col] = np.zeros(len(df), dtype=np.float32)

    if bool(np.any(disc_mask_s)):
        df_disc_sub = df.loc[disc_mask_s]
        state_disc = wf.compute_causal_trade_state_features(df_disc_sub)
        disc_pos = np.flatnonzero(disc_mask_s)
        for col in STATE_FEATURE_NAMES:
            vals = state_disc.loc[df_disc_sub.index, col].to_numpy(dtype=np.float32, copy=True)
            df.iloc[disc_pos, df.columns.get_loc(col)] = vals

    if bool(np.any(ho_mask_s)):
        state_full = wf.compute_causal_trade_state_features(df)
        ho_pos = np.flatnonzero(ho_mask_s)
        for col in STATE_FEATURE_NAMES:
            vals = state_full.iloc[ho_pos][col].to_numpy(dtype=np.float32, copy=True)
            df.iloc[ho_pos, df.columns.get_loc(col)] = vals

    for col in ("arch_id", "pass_type", "strategy_id", "symbol", "asset_class", "ac_canon", "ac_v51", "tier", "era"):
        df[col] = df[col].astype("category")

    return df, norm_audit


def _extract_feature_matrix_cols(df: pd.DataFrame, feature_names: Sequence[str]) -> np.ndarray:
    cols = [df[c].to_numpy(dtype=np.float64, copy=False) for c in feature_names]
    return np.column_stack(cols) if cols else np.zeros((len(df), 0), dtype=np.float64)


# ---------------------------------------------------------------------------
# 2. v2 White-Box Models (Payoff-Weighted Logistic, Huber, Monotonic GAM)
# ---------------------------------------------------------------------------
class V2M1PayoffWeightedLogistic(wm.BaseWhiteBoxModel):
    """
    Payoff-weighted L2 logistic regression directly weighting binary win/loss
    cross-entropy by `sample_weight = clip(|realized_r|, 0.25, 3.0)` so small
    scratches cannot distort probabilities away from expected-R direction.
    """
    model_id = "V2_M1_RWLOG"
    hyperparam_grid = tuple({"lam": l} for l in (10.0, 50.0, 200.0, 500.0))

    def __init__(self, lam: float = 50.0) -> None:
        super().__init__(lam=float(lam))
        self.lam = float(lam)
        self.weights_: np.ndarray = np.zeros(0, dtype=np.float64)
        self.intercept_: float = 0.0
        self.p_bar_: float = 0.5
        self.mu_win_: float = 1.0
        self.mu_loss_: float = -1.0

    @staticmethod
    def _sample_weights(y_r: np.ndarray) -> np.ndarray:
        return np.clip(np.abs(np.asarray(y_r, dtype=np.float64)), 0.25, 3.0)

    def fit(
        self,
        X: np.ndarray,
        y_r: np.ndarray,
        feature_names: Optional[Sequence[str]] = None,
    ) -> "V2M1PayoffWeightedLogistic":
        X = np.asarray(X, dtype=np.float64)
        y_r = np.asarray(y_r, dtype=np.float64)
        n, d = X.shape
        self.feature_names_ = tuple(feature_names) if feature_names is not None else tuple(f"f{j}" for j in range(d))
        y_bin = (y_r > 0.0).astype(np.float64)
        sw = self._sample_weights(y_r)
        sw_sum = float(np.sum(sw)) if n > 0 else 0.0
        p_bar = float(np.sum(sw * y_bin) / sw_sum) if sw_sum > 0.0 else 0.5
        p_bar = float(np.clip(p_bar, 1e-4, 1.0 - 1e-4))
        self.p_bar_ = p_bar
        self.mu_win_, self.mu_loss_ = wm._safe_win_loss_means(np.clip(y_r, -2.0, 4.0))

        b0 = math.log(p_bar / (1.0 - p_bar))
        if n == 0 or d == 0:
            self.weights_ = np.zeros(d, dtype=np.float64)
            self.intercept_ = b0
            return self

        lam = self.lam
        x0 = np.zeros(d + 1, dtype=np.float64)
        x0[-1] = b0

        def _obj(params: np.ndarray) -> Tuple[float, np.ndarray]:
            w = params[:-1]
            b = float(params[-1])
            z = np.clip(X @ w + b, -30.0, 30.0)
            nll = float(np.sum(sw * (np.logaddexp(0.0, z) - y_bin * z)))
            reg = 0.5 * lam * float(np.dot(w, w))
            p = expit(z)
            diff = sw * (p - y_bin)
            grad = np.empty(d + 1, dtype=np.float64)
            grad[:-1] = X.T @ diff + lam * w
            grad[-1] = float(np.sum(diff))
            return nll + reg, grad

        res = minimize(_obj, x0, method="L-BFGS-B", jac=True, options={"maxiter": 250, "ftol": 1e-10})
        self.weights_ = res.x[:-1].copy()
        self.intercept_ = float(res.x[-1])
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        if len(X) == 0:
            return np.zeros(0, dtype=np.float64)
        return expit(np.clip(X @ self.weights_ + self.intercept_, -30.0, 30.0))

    def predict_score(self, X: np.ndarray) -> np.ndarray:
        return self.predict_proba(X) - self.p_bar_

    def predict_expected_r(self, X: np.ndarray) -> np.ndarray:
        p = self.predict_proba(X)
        return p * self.mu_win_ + (1.0 - p) * self.mu_loss_

    def cv_loss(self, y_r_val: np.ndarray, X_val: np.ndarray) -> float:
        yv = np.asarray(y_r_val, dtype=np.float64)
        y_bin = (yv > 0.0).astype(np.float64)
        sw = self._sample_weights(yv)
        p = np.clip(self.predict_proba(X_val), 1e-6, 1.0 - 1e-6)
        nll = -(y_bin * np.log(p) + (1.0 - y_bin) * np.log(1.0 - p))
        sw_sum = float(np.sum(sw))
        return float(np.sum(sw * nll) / sw_sum) if sw_sum > 0.0 else float(np.mean(nll))

    def export_formula(
        self,
        feature_names: Sequence[str],
        preprocessor: Optional[wm.WhiteBoxPreprocessor] = None,
    ) -> Dict[str, Any]:
        names = tuple(feature_names) if feature_names else self.feature_names_
        return {
            "model_id": self.model_id,
            "type": "payoff_weighted_l2_logistic",
            "sample_weight": "clip(|realized_r|, 0.25, 3.0)",
            "lam": self.lam,
            "p_bar_weighted": round(self.p_bar_, 6),
            "mu_win_r": round(self.mu_win_, 6),
            "mu_loss_r": round(self.mu_loss_, 6),
            "intercept_std": round(self.intercept_, 6),
            "weights_std": {names[j]: round(float(self.weights_[j]), 6) for j in range(len(self.weights_))},
            "equation_std": wm._format_linear_equation(self.intercept_, self.weights_, names, lhs="logit_p_win_rw"),
            "score_definition": "p_win_rw - p_bar_weighted",
            "raw_scale": wm._unstd_linear_terms(self.weights_, self.intercept_, names, preprocessor),
        }

    def get_params_flat(self) -> np.ndarray:
        return np.concatenate((
            self.weights_,
            np.array([self.intercept_, self.p_bar_, self.mu_win_, self.mu_loss_], dtype=np.float64),
        ))


class V2M3MonotonicGamC7(wm.M3MonotonicGamEbm):
    """Reuses `M3MonotonicGamEbm` verbatim with 5 knots and non-positive friction/jump slopes."""
    model_id = "V2_M3_MONOGAM"

    def __init__(
        self,
        smooth_alpha: float = 0.02,
        ridge_alpha: float = 0.002,
        n_knots: int = 5,
        nonpos_features: Tuple[str, ...] = ("spread_to_atr_ratio", "micro_jump_share"),
    ) -> None:
        super().__init__(
            smooth_alpha=smooth_alpha,
            ridge_alpha=ridge_alpha,
            n_knots=n_knots,
            nonpos_features=nonpos_features,
        )


def _model_cls_for_arch(arch_kind: str) -> type[wm.BaseWhiteBoxModel]:
    if arch_kind == "RWLOG":
        return V2M1PayoffWeightedLogistic
    if arch_kind == "HUBER":
        return wm.M2L1HuberExpectedR
    if arch_kind == "MONOGAM":
        return V2M3MonotonicGamC7
    raise ValueError(f"Unknown v2 arch_kind: {arch_kind}")


# ---------------------------------------------------------------------------
# 3. v2 Sizing Policies (Routed Rows Only; Risk Conservation Exact)
# ---------------------------------------------------------------------------
@dataclass
class V2SizingPolicy:
    policy_id: str
    params: Dict[str, Any]

    def apply(self, scores: np.ndarray) -> np.ndarray:
        s = np.asarray(scores, dtype=np.float64)
        if len(s) == 0:
            return np.zeros(0, dtype=np.float64)
        if self.policy_id == "SIZE_CONT":
            mu = float(self.params["mu_disc"])
            sd = float(self.params["sd_disc"])
            k = float(self.params["gain_k"])
            lo = float(self.params["clip_lo"])
            hi = float(self.params["clip_hi"])
            norm = float(self.params["norm_factor"])
            z = (s - mu) / sd
            m_raw = np.clip(1.0 + k * z, lo, hi)
            return m_raw / norm
        if self.policy_id == "VETO_15_RENORM":
            thr = float(self.params["q_threshold"])
            scale = float(self.params["renorm_scale"])
            return np.where(s >= thr, scale, 0.0)
        if self.policy_id == "VETO_20_UNSCALED":
            thr = float(self.params["q_threshold"])
            return np.where(s >= thr, 1.0, 0.0)
        raise ValueError(f"Unknown v2 policy_id: {self.policy_id}")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "policy_id": self.policy_id,
            **{k: (round(float(v), 6) if isinstance(v, (int, float)) else v) for k, v in self.params.items()},
        }


def calibrate_v2_sizing_policy(
    policy_id: str,
    s_disc_oof: np.ndarray,
    y_disc_r: np.ndarray,
) -> V2SizingPolicy:
    s = np.asarray(s_disc_oof, dtype=np.float64)
    y = np.asarray(y_disc_r, dtype=np.float64)
    if len(s) == 0:
        raise ValueError("Cannot calibrate v2 sizing policy on empty Discovery OOF scores")

    if policy_id == "SIZE_CONT":
        mu = float(np.mean(s))
        sd = float(np.std(s, ddof=0))
        sd_safe = sd if sd >= 1e-8 else 1.0
        z = (s - mu) / sd_safe
        lo, hi = 0.50, 1.50
        best_k = 0.20
        best_norm = 1.0
        best_obj = -1e18
        for k in (0.20, 0.35, 0.50):
            m_raw = np.clip(1.0 + k * z, lo, hi)
            norm = float(np.mean(m_raw))
            if norm <= 1e-12:
                norm = 1.0
            m = m_raw / norm
            ry = m * y
            ry_sd = float(np.std(ry, ddof=1)) if len(ry) >= 2 else 0.0
            obj = (float(np.mean(ry)) / ry_sd) if ry_sd > 1e-9 else float(np.mean(ry))
            if obj > best_obj + 1e-12:
                best_obj = obj
                best_k = float(k)
                best_norm = norm
        return V2SizingPolicy(
            policy_id="SIZE_CONT",
            params={
                "mu_disc": mu,
                "sd_disc": sd_safe,
                "gain_k": best_k,
                "clip_lo": lo,
                "clip_hi": hi,
                "norm_factor": best_norm,
                "disc_oof_sharpe_per_trade": best_obj,
            },
        )

    if policy_id == "VETO_15_RENORM":
        q15 = float(np.percentile(s, 15.0))
        kept = s >= q15
        kept_frac = float(np.mean(kept))
        if kept_frac <= 0.05:
            q15 = float(np.min(s)) - 1.0
            kept_frac = 1.0
        scale = 1.0 / kept_frac
        return V2SizingPolicy(
            policy_id="VETO_15_RENORM",
            params={
                "quantile": 0.15,
                "q_threshold": q15,
                "disc_kept_frac": kept_frac,
                "renorm_scale": scale,
            },
        )

    if policy_id == "VETO_20_UNSCALED":
        q20 = float(np.percentile(s, 20.0))
        kept = s >= q20
        kept_frac = float(np.mean(kept))
        if kept_frac <= 0.05:
            q20 = float(np.min(s)) - 1.0
            kept_frac = 1.0
        return V2SizingPolicy(
            policy_id="VETO_20_UNSCALED",
            params={
                "quantile": 0.20,
                "q_threshold": q20,
                "disc_kept_frac": kept_frac,
            },
        )

    raise ValueError(f"Unknown v2 policy_id: {policy_id}")


# ---------------------------------------------------------------------------
# 4. Scoped Fit + Purged Era-Blocked CV Bundle
# ---------------------------------------------------------------------------
@dataclass
class V2FittedBundle:
    spec_key: str
    arch_kind: str
    feature_set_key: str
    scope: str  # "ALL_60" | "INDICES_ONLY"
    feature_names: Tuple[str, ...]
    best_params: Dict[str, Any]
    preprocessor: wm.WhiteBoxPreprocessor
    model: wm.BaseWhiteBoxModel
    platt_a: float
    platt_b: float
    is_exact_prob: bool
    oof_scores_routed: np.ndarray
    oof_expected_r_routed: np.ndarray
    oof_proba_routed: np.ndarray
    fold_summary: List[Dict[str, Any]] = field(default_factory=list)
    cv_metrics_by_hp: List[Dict[str, Any]] = field(default_factory=list)

    def predict_routed(self, X_raw: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        X_raw = np.asarray(X_raw, dtype=np.float64)
        if len(X_raw) == 0:
            z = np.zeros(0, dtype=np.float64)
            return z, z, z
        Xt = self.preprocessor.transform(X_raw)
        s = self.model.predict_score(Xt)
        er = self.model.predict_expected_r(Xt)
        if self.is_exact_prob and hasattr(self.model, "predict_proba"):
            p = self.model.predict_proba(Xt)  # type: ignore[attr-defined]
        else:
            p = expit(np.clip(self.platt_a * s + self.platt_b, -30.0, 30.0))
        return s, er, p

    def get_params_flat(self) -> np.ndarray:
        return np.concatenate((self.model.get_params_flat(), np.array([self.platt_a, self.platt_b], dtype=np.float64)))

    def export_formula(self) -> Dict[str, Any]:
        return {
            "spec_key": self.spec_key,
            "arch_kind": self.arch_kind,
            "feature_set_key": self.feature_set_key,
            "feature_names": list(self.feature_names),
            "scope": self.scope,
            "is_exact_probability": self.is_exact_prob,
            "best_hyperparams": self.best_params,
            "fold_summary": self.fold_summary,
            "preprocessor": self.preprocessor.to_dict(),
            "formula": self.model.export_formula(
                self.preprocessor.output_feature_names,
                preprocessor=self.preprocessor,
            ),
            "platt_calibration": None if self.is_exact_prob else {
                "a": round(self.platt_a, 6),
                "b": round(self.platt_b, 6),
            },
            "cv_metrics_by_hp": self.cv_metrics_by_hp,
        }


def fit_and_cv_v2_spec(
    spec_key: str,
    arch_kind: str,
    feature_set_key: str,
    scope: str,
    df_disc_routed: pd.DataFrame,
    folds_routed: Sequence[Tuple[str, np.ndarray, np.ndarray]],
) -> V2FittedBundle:
    feat_names = FEATURE_SETS[feature_set_key]
    cls = _model_cls_for_arch(arch_kind)
    is_exact_prob = arch_kind == "RWLOG"

    X_raw = _extract_feature_matrix_cols(df_disc_routed, feat_names)
    y_r = df_disc_routed["realized_r"].to_numpy(dtype=np.float64, copy=False)
    n = len(y_r)

    fold_prep: List[Tuple[str, np.ndarray, np.ndarray, wm.WhiteBoxPreprocessor, np.ndarray, np.ndarray]] = []
    for fname, tr_idx, va_idx in folds_routed:
        prep = wm.WhiteBoxPreprocessor().fit(X_raw[tr_idx], feature_names=feat_names)
        fold_prep.append((fname, tr_idx, va_idx, prep, prep.transform(X_raw[tr_idx]), prep.transform(X_raw[va_idx])))

    best_hp: Dict[str, Any] = dict(cls.hyperparam_grid[0])
    best_loss = float("inf")
    best_oof_s = np.zeros(n, dtype=np.float64)
    best_oof_er = np.zeros(n, dtype=np.float64)
    best_oof_p = np.zeros(n, dtype=np.float64)
    hp_log: List[Dict[str, Any]] = []

    for hp in cls.hyperparam_grid:
        oof_s = np.zeros(n, dtype=np.float64)
        oof_er = np.zeros(n, dtype=np.float64)
        oof_p = np.zeros(n, dtype=np.float64)
        losses: List[float] = []
        weights_f: List[float] = []
        for _, tr_idx, va_idx, prep, X_tr, X_va in fold_prep:
            mod = cls(**hp).fit(X_tr, y_r[tr_idx], feature_names=prep.output_feature_names)
            oof_s[va_idx] = mod.predict_score(X_va)
            oof_er[va_idx] = mod.predict_expected_r(X_va)
            if is_exact_prob and hasattr(mod, "predict_proba"):
                oof_p[va_idx] = mod.predict_proba(X_va)  # type: ignore[attr-defined]
            losses.append(mod.cv_loss(y_r[va_idx], X_va))
            weights_f.append(float(len(va_idx)))
        ml = float(np.average(losses, weights=weights_f)) if weights_f else float("inf")
        hp_log.append({"params": dict(hp), "cv_loss": round(ml, 6)})
        if ml < best_loss - 1e-12:
            best_loss = ml
            best_hp = dict(hp)
            best_oof_s = oof_s
            best_oof_er = oof_er
            best_oof_p = oof_p

    prep_full = wm.WhiteBoxPreprocessor().fit(X_raw, feature_names=feat_names)
    X_full = prep_full.transform(X_raw)
    mod_full = cls(**best_hp).fit(X_full, y_r, feature_names=prep_full.output_feature_names)

    platt_a = 0.0
    platt_b = 0.0
    if not is_exact_prob:
        platt_a, platt_b = wm._fit_platt_1d(best_oof_s, (y_r > 0.0).astype(np.float64))
        best_oof_p = expit(np.clip(platt_a * best_oof_s + platt_b, -30.0, 30.0))

    fold_sum = [{"fold": fn, "n_train": int(len(tr)), "n_val": int(len(va))} for fn, tr, va in folds_routed]
    return V2FittedBundle(
        spec_key=spec_key,
        arch_kind=arch_kind,
        feature_set_key=feature_set_key,
        scope=scope,
        feature_names=feat_names,
        best_params=best_hp,
        preprocessor=prep_full,
        model=mod_full,
        platt_a=platt_a,
        platt_b=platt_b,
        is_exact_prob=is_exact_prob,
        oof_scores_routed=best_oof_s,
        oof_expected_r_routed=best_oof_er,
        oof_proba_routed=best_oof_p,
        fold_summary=fold_sum,
        cv_metrics_by_hp=hp_log,
    )


def _scope_mask(ac_canon_arr: np.ndarray, scope: str) -> np.ndarray:
    if scope == "ALL_60":
        return np.ones(len(ac_canon_arr), dtype=bool)
    if scope == "INDICES_ONLY":
        return ac_canon_arr == "indices"
    raise ValueError(f"Unknown scope: {scope}")


# ---------------------------------------------------------------------------
# 5. Portfolio Overlays (Exact Mirror of simulate_v51 + Per-Symbol Cap Wrapper)
# ---------------------------------------------------------------------------
def _build_overlay_configs(pass_type: str) -> Tuple[Tuple[sim_mod.PortfolioExperimentConfig, Dict[str, int]], ...]:
    caps = dict(sim_mod.DEFAULT_ASSET_CLASS_CAPS)
    all_ac = sim_mod.ALL_ASSET_CLASSES
    cfg_nonov = sim_mod.PortfolioExperimentConfig(
        exp_id=PRIMARY_OVERLAY_ID,
        description=f"v5.2-60 Non-Overlapping Fleet, Shield24 + CCY 4/6, sym_max=2 ({pass_type})",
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
    )
    cfg_g1 = sim_mod.PortfolioExperimentConfig(
        exp_id=GER40CAP1_OVERLAY_ID,
        description=f"v5.2-60 Non-Overlapping Fleet, Shield24 + CCY 4/6, GER40 cap=1 ({pass_type})",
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
    )
    return ((cfg_nonov, {}), (cfg_g1, {"GER40": 1}))


def simulate_portfolio_sweep_with_sym_caps(
    candidates: Sequence[Mapping[str, Any]],
    cfg: sim_mod.PortfolioExperimentConfig,
    span_info: Optional[Mapping[str, Any]] = None,
    per_symbol_caps: Optional[Mapping[str, int]] = None,
) -> Dict[str, Any]:
    """
    Delegates directly to `sim_mod.simulate_portfolio_sweep` when `per_symbol_caps`
    is empty; otherwise enforces the exact same causal sweep-line guards with
    per-symbol overrides (e.g., `{'GER40': 1}`) without editing `simulate_v51`.
    """
    if not per_symbol_caps:
        return sim_mod.simulate_portfolio_sweep(candidates, cfg, span_info=span_info)

    sym_caps_u = {str(k).upper(): int(v) for k, v in per_symbol_caps.items()}
    guard_blocks: Dict[str, int] = {
        "STRATEGY_UNIQUENESS": 0,
        "FRIDAY_CUTOFF": 0,
        "POST_SL_COOLDOWN": 0,
        "CONCURRENCY_CAP": 0,
        "SYMBOL_CAP": 0,
        "ASSET_CLASS_CAP": 0,
        "CURRENCY_NET_CAP": 0,
        "CURRENCY_GROSS_CAP": 0,
    }
    admitted: List[Dict[str, Any]] = []
    peak_open_global = 0
    total_open_ms = 0

    for era_name in sim_mod.ERAS_ORDER:
        era_cands = [dict(t) for t in candidates if str(t["era"]) == era_name]
        if not era_cands:
            continue
        era_cands.sort(
            key=lambda t: (
                int(t["entry_time_ms"]),
                str(t["strategy_id"]),
                str(t["symbol"]),
                int(t["direction"]),
            )
        )
        open_heap: List[Tuple[int, int, Dict[str, Any]]] = []
        active_by_strategy: Dict[str, int] = {}
        active_by_symbol: Dict[str, int] = {}
        active_by_ac: Dict[str, int] = {}
        ccy_net: Dict[str, int] = defaultdict(int)
        ccy_gross: Dict[str, int] = defaultdict(int)
        last_sl_ms: Dict[str, int] = {}
        open_seq = 0
        conc_events: List[Tuple[int, int]] = []

        def _retire_one(open_t: Dict[str, Any]) -> None:
            o_sid = open_t["strategy_id"]
            o_sym = open_t["symbol"]
            o_ac = open_t["asset_class"]
            active_by_strategy[o_sid] = max(0, active_by_strategy.get(o_sid, 0) - 1)
            active_by_symbol[o_sym] = max(0, active_by_symbol.get(o_sym, 0) - 1)
            active_by_ac[o_ac] = max(0, active_by_ac.get(o_ac, 0) - 1)
            pair = sim_mod.extract_currency_pair(o_sym, o_ac)
            if pair is not None:
                o_dir = int(open_t["direction"])
                base_c, quote_c = pair
                ccy_net[base_c] -= o_dir
                ccy_net[quote_c] += o_dir
                ccy_gross[base_c] = max(0, ccy_gross[base_c] - 1)
                ccy_gross[quote_c] = max(0, ccy_gross[quote_c] - 1)
            if int(open_t["exit_reason"]) == 1 or float(open_t["realized_r"]) <= -0.85:
                xt = int(open_t["exit_time_ms"])
                if xt > last_sl_ms.get(o_sym, -1):
                    last_sl_ms[o_sym] = xt

        for cand in era_cands:
            entry_ms = int(cand["entry_time_ms"])
            exit_ms = max(entry_ms, int(cand["exit_time_ms"]))
            while open_heap and open_heap[0][0] <= entry_ms:
                _, _, closed_t = heapq.heappop(open_heap)
                _retire_one(closed_t)

            sid = str(cand["strategy_id"])
            sym = str(cand["symbol"]).upper()
            ac = str(cand["asset_class"]).lower()
            direction = int(cand["direction"])
            blocked_reason: Optional[str] = None

            if cfg.strategy_uniqueness and active_by_strategy.get(sid, 0) >= 1:
                blocked_reason = "STRATEGY_UNIQUENESS"
            if blocked_reason is None and cfg.friday_cutoff_hour_utc is not None and ac in ("forex", "metal"):
                wkday, hr = sim_mod._utc_weekday_and_hour(entry_ms)
                if wkday == 4 and hr >= int(cfg.friday_cutoff_hour_utc):
                    blocked_reason = "FRIDAY_CUTOFF"
            if blocked_reason is None and cfg.post_sl_symbol_cooldown_minutes > 0:
                prev_sl = last_sl_ms.get(sym)
                if prev_sl is not None and (entry_ms - prev_sl) < int(cfg.post_sl_symbol_cooldown_minutes) * 60_000:
                    blocked_reason = "POST_SL_COOLDOWN"
            if blocked_reason is None and len(open_heap) >= int(cfg.concurrency_cap):
                blocked_reason = "CONCURRENCY_CAP"
            if blocked_reason is None:
                eff_sym_cap = sym_caps_u.get(sym, int(cfg.symbol_max_concurrent))
                if active_by_symbol.get(sym, 0) >= eff_sym_cap:
                    blocked_reason = "SYMBOL_CAP"
            if blocked_reason is None and cfg.asset_class_caps:
                ac_cap = cfg.asset_class_caps.get(ac)
                if ac_cap is not None and active_by_ac.get(ac, 0) >= int(ac_cap):
                    blocked_reason = "ASSET_CLASS_CAP"
            if blocked_reason is None and (cfg.currency_net_cap is not None or cfg.currency_gross_cap is not None):
                pair = sim_mod.extract_currency_pair(sym, ac)
                if pair is not None:
                    effects = ((pair[0], direction), (pair[1], -direction))
                    if cfg.currency_net_cap is not None:
                        max_net = int(cfg.currency_net_cap)
                        for ccy, delta in effects:
                            cur_n = ccy_net.get(ccy, 0)
                            new_n = cur_n + delta
                            if abs(new_n) > max_net and abs(new_n) > abs(cur_n):
                                blocked_reason = "CURRENCY_NET_CAP"
                                break
                    if blocked_reason is None and cfg.currency_gross_cap is not None:
                        max_gross = int(cfg.currency_gross_cap)
                        for ccy, _ in effects:
                            if ccy_gross.get(ccy, 0) + 1 > max_gross:
                                blocked_reason = "CURRENCY_GROSS_CAP"
                                break

            if blocked_reason is not None:
                guard_blocks[blocked_reason] = guard_blocks.get(blocked_reason, 0) + 1
                continue

            open_seq += 1
            active_by_strategy[sid] = active_by_strategy.get(sid, 0) + 1
            active_by_symbol[sym] = active_by_symbol.get(sym, 0) + 1
            active_by_ac[ac] = active_by_ac.get(ac, 0) + 1
            pair = sim_mod.extract_currency_pair(sym, ac)
            if pair is not None:
                ccy_net[pair[0]] += direction
                ccy_net[pair[1]] -= direction
                ccy_gross[pair[0]] += 1
                ccy_gross[pair[1]] += 1
            rec = dict(cand)
            rec["exp_id"] = cfg.exp_id
            admitted.append(rec)
            heapq.heappush(open_heap, (exit_ms, open_seq, rec))
            if len(open_heap) > peak_open_global:
                peak_open_global = len(open_heap)
            if exit_ms > entry_ms:
                conc_events.append((entry_ms, 1))
                conc_events.append((exit_ms, -1))

        while open_heap:
            _, _, closed_t = heapq.heappop(open_heap)
            _retire_one(closed_t)

        if conc_events:
            conc_events.sort(key=lambda ev: (ev[0], ev[1]))
            cur_o = 0
            prev_ts: Optional[int] = None
            idx_e = 0
            n_e = len(conc_events)
            while idx_e < n_e:
                ts_c = conc_events[idx_e][0]
                if prev_ts is not None and ts_c > prev_ts and cur_o > 0:
                    total_open_ms += cur_o * (ts_c - prev_ts)
                while idx_e < n_e and conc_events[idx_e][0] == ts_c:
                    cur_o += conc_events[idx_e][1]
                    idx_e += 1
                if cur_o > peak_open_global:
                    peak_open_global = cur_o
                prev_ts = ts_c

    full_ms = float((span_info or {}).get("era0_span_ms", 0) + (span_info or {}).get("era1_span_ms", 0))
    if full_ms <= 0.0 and admitted:
        e0_tr = [t for t in admitted if t["era"] == "era_2015_2019"]
        e1_tr = [t for t in admitted if t["era"] == "era_2021_2026"]
        ms0 = max(0, max(t["exit_time_ms"] for t in e0_tr) - min(t["entry_time_ms"] for t in e0_tr)) if e0_tr else 0
        ms1 = max(0, max(t["exit_time_ms"] for t in e1_tr) - min(t["entry_time_ms"] for t in e1_tr)) if e1_tr else 0
        full_ms = float(ms0 + ms1)

    return {
        "admitted": admitted,
        "raw_candidates": len(candidates),
        "blocked_trades": sum(guard_blocks.values()),
        "guard_blocks": guard_blocks,
        "peak_concurrent_open": int(peak_open_global),
        "avg_concurrent_open": round((float(total_open_ms) / full_ms) if full_ms > 0.0 else 0.0, 4),
    }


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


def _apply_risk_mult_after_sweep(
    admitted_unscaled: Sequence[Mapping[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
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


def _compute_scaled_metrics_with_dual_era(
    trades: Sequence[Mapping[str, Any]],
    span_info: Mapping[str, Any],
    lot_divisor: float,
) -> Dict[str, Any]:
    disc_tr = [t for t in trades if int(t["is_holdout"]) == 0]
    hold_tr = [t for t in trades if int(t["is_holdout"]) == 1]
    ho_e1 = [t for t in hold_tr if str(t["era"]) == "era_2015_2019"]
    ho_e2 = [t for t in hold_tr if str(t["era"]) == "era_2021_2026"]

    full_m = sim_mod.compute_r_curve_metrics(trades, float(span_info["full_years"]), lot_divisor=lot_divisor)
    disc_m = sim_mod.compute_r_curve_metrics(disc_tr, float(span_info["discovery_years"]), lot_divisor=lot_divisor)
    hold_m = sim_mod.compute_r_curve_metrics(hold_tr, float(span_info["holdout_years"]), lot_divisor=lot_divisor)
    e1_m = sim_mod.compute_r_curve_metrics(ho_e1, float(span_info["holdout_era0_years"]), lot_divisor=lot_divisor)
    e2_m = sim_mod.compute_r_curve_metrics(ho_e2, float(span_info["holdout_era1_years"]), lot_divisor=lot_divisor)

    def _compact_era(m: Mapping[str, Any]) -> Dict[str, Any]:
        return {
            "trades": int(m["trades"]),
            "win_rate_pct": float(m["win_rate_pct"]),
            "total_r": float(m["total_r"]),
            "cagr_pct": float(m["compounded_ann_return_pct"]),
            "pnl_pct": float(m["compounded_return_pct"]),
            "max_dd_pct": float(m["compounded_max_dd_pct"]),
            "max_dd_r": float(m["max_dd_r"]),
            "calmar": float(m["compounded_calmar"]),
            "sharpe": float(m["sharpe"]),
            "pf": float(m["profit_factor_r"]),
        }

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
        "profit_factor": float(full_m["profit_factor_r"]),
        "total_r": float(full_m["total_r"]),
        "max_dd_r": float(full_m["max_dd_r"]),
        "exp_r": float(full_m["exp_r"]),
        "discovery_trades": int(disc_m["trades"]),
        "discovery_total_r": float(disc_m["total_r"]),
        "discovery_cagr_pct": float(disc_m["compounded_ann_return_pct"]),
        "discovery_dd_pct": float(disc_m["compounded_max_dd_pct"]),
        "discovery_calmar": float(disc_m["compounded_calmar"]),
        "discovery_sharpe": float(disc_m["sharpe"]),
        "holdout_trades": int(hold_m["trades"]),
        "holdout_win_rate_pct": float(hold_m["win_rate_pct"]),
        "holdout_total_r": float(hold_m["total_r"]),
        "holdout_cagr_pct": float(hold_m["compounded_ann_return_pct"]),
        "holdout_pnl_pct": float(hold_m["compounded_return_pct"]),
        "holdout_dd_pct": float(hold_m["compounded_max_dd_pct"]),
        "holdout_max_dd_r": float(hold_m["max_dd_r"]),
        "holdout_calmar": float(hold_m["compounded_calmar"]),
        "holdout_sharpe": float(hold_m["sharpe"]),
        "holdout_pf": float(hold_m["profit_factor_r"]),
        "holdout_exp_r": float(hold_m["exp_r"]),
        "holdout_era1": _compact_era(e1_m),
        "holdout_era2": _compact_era(e2_m),
    }


def _evaluate_overlay_candidate(
    base_records: Sequence[Mapping[str, Any]],
    risk_mults: np.ndarray,
    cfg: sim_mod.PortfolioExperimentConfig,
    per_symbol_caps: Mapping[str, int],
    era_spans: Sequence[Mapping[str, Any]],
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Drops vetoed rows (`risk_mult <= 0.0`) before sweep, keeps unscaled
    `realized_r` during sweep so `POST_SL_COOLDOWN` triggers only on real market
    SLs, and scales `realized_r`/`lot_quantized_r` after sweep.
    """
    allowed_ac = {a.lower() for a in cfg.asset_classes}
    cands_active: List[Dict[str, Any]] = []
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
    sim = simulate_portfolio_sweep_with_sym_caps(
        cands_active, cfg, span_info=span_info, per_symbol_caps=per_symbol_caps,
    )
    admitted_unscaled = sim["admitted"]
    cont_tr, quant_tr = _apply_risk_mult_after_sweep(admitted_unscaled)

    m_vals = np.array([float(t["risk_mult"]) for t in admitted_unscaled], dtype=np.float64) if admitted_unscaled else np.zeros(0)
    active_strats = len({str(t["strategy_id"]) for t in admitted_unscaled})
    active_syms = len({str(t["symbol"]) for t in admitted_unscaled})

    cont_scales: Dict[str, Any] = {}
    quant_scales: Dict[str, Any] = {}
    for scale_key, div, _, label in RISK_SCALES:
        mc = _compute_scaled_metrics_with_dual_era(cont_tr, span_info, lot_divisor=div)
        mc["scale_label"] = label
        cont_scales[scale_key] = mc

        mq = _compute_scaled_metrics_with_dual_era(quant_tr, span_info, lot_divisor=div)
        mq["scale_label"] = label
        quant_scales[scale_key] = mq

    payload: Dict[str, Any] = {
        "exp_id": cfg.exp_id,
        "pass_type": cfg.pass_type,
        "pre_sweep_vetoed_count": int(np.sum(risk_mults <= 0.0)),
        "admitted_trades": len(admitted_unscaled),
        "active_strategies": active_strats,
        "active_symbols": active_syms,
        "blocked_by_guards": int(sim["blocked_trades"]),
        "guard_blocks": dict(sim["guard_blocks"]),
        "peak_concurrent_open": int(sim["peak_concurrent_open"]),
        "avg_concurrent_open": float(sim["avg_concurrent_open"]),
        "mean_risk_mult_admitted": round(float(np.mean(m_vals)) if len(m_vals) else 0.0, 5),
        "continuous_realized_r": cont_scales,
        "lot_quantized_r": quant_scales,
    }
    return payload, cont_tr, quant_tr


def _run_prop_subset(trades: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    raw = sim_mod.simulate_rolling_prop_challenges(trades)
    out: List[Dict[str, Any]] = []
    for p in raw:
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


def _evaluate_prop_full_and_holdout(
    cont_tr: Sequence[Mapping[str, Any]],
    quant_tr: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    ho_cont = [t for t in cont_tr if int(t["is_holdout"]) == 1]
    ho_quant = [t for t in quant_tr if int(t["is_holdout"]) == 1]
    return {
        "full_10yr": {
            "continuous_realized_r": _run_prop_subset(cont_tr),
            "lot_quantized_r": _run_prop_subset(quant_tr),
        },
        "holdout_only": {
            "continuous_realized_r": _run_prop_subset(ho_cont),
            "lot_quantized_r": _run_prop_subset(ho_quant),
        },
    }


def _aggregate_holdout_weekly_r(
    trades_by_cid: Mapping[str, Sequence[Mapping[str, Any]]],
) -> Tuple[List[Tuple[int, int]], np.ndarray, Dict[str, np.ndarray]]:
    week_keys_set: set[Tuple[int, int]] = set()
    by_cid_map: Dict[str, Dict[Tuple[int, int], float]] = {}
    for cid, trs in trades_by_cid.items():
        wm_d: Dict[Tuple[int, int], float] = defaultdict(float)
        for t in trs:
            if int(t["is_holdout"]) != 1:
                continue
            ecode = 0 if str(t["era"]) == "era_2015_2019" else 1
            key = (ecode, int(t["week_num"]))
            week_keys_set.add(key)
            wm_d[key] += float(t["realized_r"])
        by_cid_map[cid] = wm_d
    sorted_keys = sorted(week_keys_set)
    era_ids = np.array([k[0] for k in sorted_keys], dtype=np.int8)
    vec_map = {
        cid: np.array([wm_d.get(k, 0.0) for k in sorted_keys], dtype=np.float64)
        for cid, wm_d in by_cid_map.items()
    }
    return sorted_keys, era_ids, vec_map


def _compute_slice_metrics_compact(
    y_r: np.ndarray,
    scores: np.ndarray,
    er: np.ndarray,
    proba: np.ndarray,
    *,
    is_exact_prob: bool,
) -> Dict[str, Any]:
    if len(y_r) == 0:
        return {"n_trades": 0, "roc_auc": 0.5, "spearman_ic": 0.0, "d1_mean_r": 0.0, "d10_mean_r": 0.0, "d10_minus_d1_r": 0.0}
    d = wm.evaluate_predictions_diagnostics(y_r, scores, er, proba, is_exact_prob=is_exact_prob)
    dec = d.get("decile_lift") or {}
    return {
        "n_trades": int(d.get("n_trades", 0)),
        "mean_r": float(d.get("mean_r", 0.0)),
        "win_rate_pct": float(d.get("win_rate_pct", 0.0)),
        "roc_auc": float(d.get("roc_auc", 0.5)),
        "pr_auc": float(d.get("pr_auc", 0.0)),
        "brier": float(d.get("brier", 0.0)),
        "spearman_ic": float(d.get("spearman_ic", 0.0)),
        "spearman_p": float(d.get("spearman_p", 1.0)),
        "d1_mean_r": float(dec.get("d1_mean_r", 0.0)),
        "d10_mean_r": float(dec.get("d10_mean_r", 0.0)),
        "d10_minus_d1_r": float(dec.get("d10_minus_d1_r", 0.0)),
        "decile_monotonic_spearman": float(dec.get("decile_monotonic_spearman", 0.0)),
    }


def _compute_ac_and_ger40_slices(
    y_r: np.ndarray,
    scores: np.ndarray,
    er: np.ndarray,
    proba: np.ndarray,
    ac_canon_arr: np.ndarray,
    sym_arr: np.ndarray,
    scope: str,
    *,
    is_exact_prob: bool,
) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    rmask = _scope_mask(ac_canon_arr, scope)
    out["routed_all"] = _compute_slice_metrics_compact(
        y_r[rmask], scores[rmask], er[rmask], proba[rmask], is_exact_prob=is_exact_prob,
    )
    for ac in ("forex", "indices", "metals"):
        m = ac_canon_arr == ac
        if not bool(np.any(m)):
            continue
        if scope == "INDICES_ONLY" and ac != "indices":
            out[ac] = {
                "routed": False,
                "n_trades": int(np.sum(m)),
                "mean_r": round(float(np.mean(y_r[m])), 5),
                "win_rate_pct": round(float(np.mean(y_r[m] > 0.0) * 100.0), 2),
                "roc_auc": None,
                "spearman_ic": None,
                "d1_mean_r": None,
                "d10_mean_r": None,
                "d10_minus_d1_r": None,
            }
        else:
            rec = _compute_slice_metrics_compact(
                y_r[m], scores[m], er[m], proba[m], is_exact_prob=is_exact_prob,
            )
            rec["routed"] = True
            out[ac] = rec

    mg = sym_arr == "GER40"
    if bool(np.any(mg)):
        rec_g = _compute_slice_metrics_compact(
            y_r[mg], scores[mg], er[mg], proba[mg], is_exact_prob=is_exact_prob,
        )
        rec_g["routed"] = True
        out["GER40"] = rec_g
    return out


# ---------------------------------------------------------------------------
# 6. Markdown Renderer (Strictly Zero Bare Currency Symbols)
# ---------------------------------------------------------------------------
def _render_markdown_report(report: Mapping[str, Any]) -> str:
    passes = list(report.get("passes_evaluated") or [])
    norm_1x = (report.get("ger40_normalization_audit") or {}).get("1x") or {}
    wrc_prim = (report.get("whites_reality_check") or {}).get(PRIMARY_OVERLAY_ID) or {}
    wrc_g1 = (report.get("whites_reality_check") or {}).get(GER40CAP1_OVERLAY_ID) or {}
    rows_prim = list(report.get("candidate_summary_rows") or [])
    rows_g1 = list(report.get("ger40cap1_summary_rows") or [])
    ml_diag = dict(report.get("ml_diagnostics") or {})
    prop_tbl = dict(report.get("prop_challenge_simulations") or {})

    passed_prim = [r["candidate_id"] for r in rows_prim if r.get("deploy_gate") == "PASS_DEPLOY_GATE"]
    headline = (
        f"PASS_DEPLOY_GATE: {', '.join(passed_prim)}"
        if passed_prim
        else "FAIL_DEPLOY_GATE (No candidate cleared 1x + stress13x Calmar/Sharpe + Dual-Era HO Calmar + p_WRC < 0.05)"
    )

    lines: List[str] = [
        "# Wave 10 v5.2 White-Box Meta-Labeling Report (v2: 1R-Normalized & Confound-Free)",
        "",
        "> [!NOTE]",
        "> **Strict 1R Fix, Zero Geometry Leakage, & Quarantine**: The 4 fixed-lot `GER40` strategies were reconstructed to exact `atr_norm` `1R` (`USD 75`, `pip_val = 1.10`, `0.01`-lot rounding, `[0.01, 2.00]` clamp; `pure_sl_r` untouched) on both `1x` and `stress13x` BEFORE recomputing online state features. `tp_to_sl_ratio` and `sl_to_atr_ratio` are excluded from every v2 model. All fits, CV folds (4 era-blocked purged folds, 7-day embargo), Platt calibrators, and sizing policies were trained strictly on `1x` Discovery (`is_holdout == 0`). Zero bare currency symbols appear anywhere in exported JSON/MD.",
        "",
        f"- **Deployment Gate Verdict (`{PRIMARY_OVERLAY_ID}`)**: `{headline}`",
        f"- **Dual-Era Gate Rule**: {DUAL_ERA_GATE_RULE}",
        f"- **Passes**: `{', '.join(passes)}` | **Runtime**: `{report.get('runtime_stats', {}).get('elapsed_sec', 0.0):.2f}s` | **Peak RAM**: `{report.get('runtime_stats', {}).get('peak_rss_mb', 0.0):.1f} MB`",
        f"- **Artifacts**: [V52_WHITEBOX_META_V2_REPORT.json](whitebox_meta/V52_WHITEBOX_META_V2_REPORT.json) | [WHITEBOX_V2_FORMULAS.json](whitebox_meta/WHITEBOX_V2_FORMULAS.json)",
        "",
        "## 1. Exact `GER40` 1R Normalization Audit (`1x`)",
        "",
        "| Strategy | Rows | Old Lot Range | New Lot Range | Old p05 R | New p05 R | `pure_sl_r` SL Med |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for sid, st in sorted((norm_1x.get("strategies") or {}).items()):
        lines.append(
            f"| `{sid}` | {st['n_rows']} | [{st['old_lot_min']:.2f}, {st['old_lot_max']:.2f}] | "
            f"[{st['new_lot_min']:.2f}, {st['new_lot_max']:.2f}] | {st['old_p05_r']:+.3f}R | "
            f"**{st['new_p05_r']:+.3f}R** | {st['pure_sl_r_sl_median']:+.3f}R |"
        )
    ref_chk = norm_1x.get("ger40_ref_check") or {}
    if ref_chk:
        lines.append(
            f"\n- Reference `{GER40_REF_PREFIX}` (`n={ref_chk.get('n_rows', 0)}`): "
            f"`lot_1x` max diff `{ref_chk.get('lot_1x_max_diff', 0.0):.2e}`, "
            f"`realized_r` max diff `{ref_chk.get('realized_r_max_diff', 0.0):.2e}`, "
            f"`lot_quantized_r` max diff `{ref_chk.get('lot_quantized_r_max_diff', 0.0):.2e}`."
        )

    lines.extend([
        "",
        "## 2. White's Reality Check (Across ALL 30 Meta Candidates Simultaneously)",
        "",
        "| Overlay | Pass | K | T (wk) | V_obs | Boot p95 | Best Candidate | Best Weekly dR | p_WRC |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :--- | :---: | :---: |",
    ])
    for oid, wmap in ((PRIMARY_OVERLAY_ID, wrc_prim), (GER40CAP1_OVERLAY_ID, wrc_g1)):
        for pt in passes:
            w = wmap.get(pt) or {}
            lines.append(
                f"| `{oid}` | `{pt}` | {w.get('n_candidates', 0)} | {w.get('t_weeks', 0)} | "
                f"{w.get('v_obs', 0.0):+.4f} | {w.get('boot_p95', 0.0):+.4f} | "
                f"`{w.get('best_candidate', '')}` | {w.get('best_mean_weekly_d_r', 0.0):+.5f}R | **{w.get('p_wrc', 1.0):.4f}** |"
            )

    lines.extend([
        "",
        f"## 3. Full Candidate Matrix (`{PRIMARY_OVERLAY_ID}`, `scale_1x_025pct` = `0.25%/R`, `USD 75` @ `USD 30k`)",
        "",
        "| Candidate ID | Scope | 1x Routed m | 1x HO R | 1x HO CAGR | 1x HO DD | 1x HO Calmar | 1x HO Sh | 1x E1 HO R / Cal | 1x E2 HO R / Cal | s13x HO Cal | s13x HO Sh | s13x E1 / E2 Cal | 1x dSh CI95 | Gate |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for r in rows_prim:
        ci_s = r.get("boot_1x_d_sharpe_ci95") or [0.0, 0.0]
        lines.append(
            f"| `{r['candidate_id']}` | `{r['scope']}` | {r['disc_oof_mean_mult_routed']:.4f} | "
            f"{r['ho_1x_total_r']:+.1f}R | {r['ho_1x_cagr_pct']:+.1f}% | {r['ho_1x_dd_pct']:.2f}% | "
            f"{r['ho_1x_calmar']:.2f} | {r['ho_1x_sharpe']:.4f} | "
            f"{r['ho_1x_e1_total_r']:+.1f}R/{r['ho_1x_e1_calmar']:.2f} | "
            f"{r['ho_1x_e2_total_r']:+.1f}R/{r['ho_1x_e2_calmar']:.2f} | "
            f"{r['ho_stress_calmar']:.2f} | {r['ho_stress_sharpe']:.4f} | "
            f"{r['ho_stress_e1_calmar']:.2f}/{r['ho_stress_e2_calmar']:.2f} | "
            f"[{ci_s[0]:+.4f},{ci_s[1]:+.4f}] | `{r['deploy_gate']}` |"
        )

    lines.extend([
        "",
        f"## 4. `GER40` Cap=1 Overlay Headline & Top Candidates (`{GER40CAP1_OVERLAY_ID}`, `scale_1x_025pct`)",
        "",
        "| Candidate ID | 1x HO R | 1x HO DD | 1x HO Calmar | 1x HO Sh | 1x E1 / E2 Cal | s13x HO Cal | s13x HO Sh | s13x E1 / E2 Cal | Gate |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    g1_show = [r for r in rows_g1 if r["candidate_id"] in (BASELINE_55_NOGER40_ID, BASELINE_60_ID)]
    g1_meta = sorted([r for r in rows_g1 if r["candidate_id"] not in (BASELINE_55_NOGER40_ID, BASELINE_60_ID)], key=lambda x: -float(x["ho_1x_calmar"]))[:8]
    for r in g1_show + g1_meta:
        lines.append(
            f"| `{r['candidate_id']}` | {r['ho_1x_total_r']:+.1f}R | {r['ho_1x_dd_pct']:.2f}% | "
            f"{r['ho_1x_calmar']:.2f} | {r['ho_1x_sharpe']:.4f} | "
            f"{r['ho_1x_e1_calmar']:.2f}/{r['ho_1x_e2_calmar']:.2f} | "
            f"{r['ho_stress_calmar']:.2f} | {r['ho_stress_sharpe']:.4f} | "
            f"{r['ho_stress_e1_calmar']:.2f}/{r['ho_stress_e2_calmar']:.2f} | `{r['deploy_gate']}` |"
        )

    lines.extend([
        "",
        "## 5. Blind Holdout `1x` Discrimination by Asset Class & `GER40` Alone",
        "",
        "| Model Spec Key | Slice | Trades | ROC-AUC | Spearman IC | D1 Mean R | D10 Mean R | D10-D1 |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for mkey, obj in sorted(ml_diag.items()):
        sl_1x = (obj.get("holdout") or {}).get("1x") or {}
        for sname in ("routed_all", "forex", "indices", "metals", "GER40"):
            st = sl_1x.get(sname)
            if not st or st.get("roc_auc") is None:
                continue
            lines.append(
                f"| `{mkey}` | `{sname}` | {st['n_trades']:,} | {st['roc_auc']:.4f} | "
                f"{st['spearman_ic']:+.4f} | {st['d1_mean_r']:+.4f} | {st['d10_mean_r']:+.4f} | {st['d10_minus_d1_r']:+.4f} |"
            )

    lines.extend([
        "",
        "## 6. Rolling 5-Day Prop Challenge (`+8%` P1 / `+5%` P2, `5%` Daily / `10%` Static Max DD)",
        "",
        "| Label | Pass | Window | Profile | Starts | Pass % | Blowup % | Med Days | p90 Days | Worst DD % |",
        "| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for entry_key, entry in prop_tbl.items():
        tag = entry.get("tag", "")
        disp = f"{entry_key} ({tag})" if tag else entry_key
        for pt in passes:
            pobj = (entry.get("passes") or {}).get(pt) or {}
            for win_k in ("full_10yr", "holdout_only"):
                profs = (pobj.get(win_k) or {}).get("continuous_realized_r") or []
                for pr in profs:
                    lines.append(
                        f"| `{disp}` | `{pt}` | `{win_k}` | {pr['label']} | {pr['total_starts']} | "
                        f"{pr['pass_rate_pct']:.2f}% | {pr['blowup_rate_pct']:.2f}% | "
                        f"{pr['median_days_to_clear']:.1f}d | {pr['p90_days_to_clear']:.1f}d | {pr['worst_dd_pct_seen']:.2f}% |"
                    )

    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 7. End-to-End Orchestrator
# ---------------------------------------------------------------------------
def run_v52_whitebox_v2_evaluation(
    *,
    input_parquet: Path = DEFAULT_INPUT_PARQUET,
    era_spans_path: Optional[Path] = DEFAULT_ERA_SPANS_JSON,
    out_formulas: Path = DEFAULT_OUT_FORMULAS,
    out_json: Path = DEFAULT_OUT_JSON,
    out_md: Path = DEFAULT_OUT_MD,
    n_boot: int = BOOTSTRAP_PATHS,
    embargo_days: float = 7.0,
    enforce_15_symbols_p05: bool = True,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    passes = inspect_parquet_passes(input_parquet)
    if "1x" not in passes:
        raise ValueError(f"Input parquet must contain pass_type='1x'; found {passes}")
    era_spans = load_era_spans_flexible(era_spans_path)

    # 1. Load 1x, apply exact GER40 1R normalization, recompute strictly quarantined online state
    df_1x, norm_audit_1x = load_pass_dataframe_v2(
        input_parquet, "1x", enforce_15_symbols_p05=enforce_15_symbols_p05,
    )
    disc_mask = df_1x["is_holdout"].to_numpy(dtype=np.int8, copy=False) == 0
    ho_mask = ~disc_mask
    df_disc = df_1x.loc[disc_mask].reset_index(drop=True)
    df_ho_1x = df_1x.loc[ho_mask].reset_index(drop=True)

    ac_disc = df_disc["ac_canon"].astype(str).to_numpy()
    ac_ho_1x = df_ho_1x["ac_canon"].astype(str).to_numpy()
    sym_disc = df_disc["symbol"].astype(str).to_numpy()
    sym_ho_1x = df_ho_1x["symbol"].astype(str).to_numpy()
    y_disc_r = df_disc["realized_r"].to_numpy(dtype=np.float64, copy=False)
    y_ho_1x_r = df_ho_1x["realized_r"].to_numpy(dtype=np.float64, copy=False)

    # Era-blocked purged CV folds strictly on Discovery rows (once per scope)
    folds_all60 = wm.build_discovery_era_folds(df_disc, embargo_days=embargo_days)
    idx_disc_mask = ac_disc == "indices"
    df_disc_idx = df_disc.loc[idx_disc_mask].reset_index(drop=True)
    folds_idx = wm.build_discovery_era_folds(df_disc_idx, embargo_days=embargo_days)

    # 2. Fit all 10 model-scope bundles strictly on 1x Discovery and calibrate 30 policies
    bundles: Dict[str, V2FittedBundle] = {}
    policies_by_key: Dict[str, Dict[str, V2SizingPolicy]] = {}
    formulas_export: Dict[str, Any] = {}
    ml_diagnostics: Dict[str, Any] = {}

    is_ger40_1x = df_1x["symbol"].astype(str).to_numpy() == "GER40"
    mults_1x_all: Dict[str, np.ndarray] = {
        BASELINE_60_ID: np.ones(len(df_1x), dtype=np.float64),
        BASELINE_55_NOGER40_ID: np.where(is_ger40_1x, 0.0, 1.0).astype(np.float64),
    }

    disc_idx_y = df_disc_idx["realized_r"].to_numpy(dtype=np.float64, copy=False)
    cand_meta: Dict[str, Dict[str, Any]] = {
        BASELINE_60_ID: {
            "spec_key": BASELINE_60_ID,
            "arch_kind": "BASELINE",
            "feature_set_key": "NONE",
            "scope": "ALL_60",
            "policy_id": "STATIC_1X",
            "disc_oof_mean_mult_routed": 1.0,
            "disc_oof_sharpe_routed": round(float(np.mean(y_disc_r) / max(float(np.std(y_disc_r, ddof=1)), 1e-9)), 5),
            "disc_oof_sharpe_all": round(float(np.mean(y_disc_r) / max(float(np.std(y_disc_r, ddof=1)), 1e-9)), 5),
        },
        BASELINE_55_NOGER40_ID: {
            "spec_key": BASELINE_55_NOGER40_ID,
            "arch_kind": "BASELINE",
            "feature_set_key": "NONE",
            "scope": "NO_GER40",
            "policy_id": "STATIC_1X_NOGER40",
            "disc_oof_mean_mult_routed": 1.0,
            "disc_oof_sharpe_routed": 0.0,
            "disc_oof_sharpe_all": 0.0,
        },
    }
    nog40_disc = sym_disc != "GER40"
    if bool(np.any(nog40_disc)):
        yd_ng = y_disc_r[nog40_disc]
        sh_ng = float(np.mean(yd_ng) / max(float(np.std(yd_ng, ddof=1)), 1e-9))
        cand_meta[BASELINE_55_NOGER40_ID]["disc_oof_sharpe_routed"] = round(sh_ng, 5)
        cand_meta[BASELINE_55_NOGER40_ID]["disc_oof_sharpe_all"] = round(sh_ng, 5)

    for spec_key, arch_kind, fs_key, scope in V2_MODEL_SPECS:
        df_r_disc = df_disc if scope == "ALL_60" else df_disc_idx
        folds_r = folds_all60 if scope == "ALL_60" else folds_idx
        y_r_disc = y_disc_r if scope == "ALL_60" else disc_idx_y

        bundle = fit_and_cv_v2_spec(spec_key, arch_kind, fs_key, scope, df_r_disc, folds_r)
        bundles[spec_key] = bundle
        formulas_export[spec_key] = bundle.export_formula()

        # Predict strictly on routed Holdout rows (non-routed stay 0.0 score / 1.0x mult)
        ho_rmask = _scope_mask(ac_ho_1x, scope)
        s_ho_full = np.zeros(len(df_ho_1x), dtype=np.float64)
        er_ho_full = np.zeros(len(df_ho_1x), dtype=np.float64)
        p_ho_full = np.full(len(df_ho_1x), 0.5, dtype=np.float64)
        s_ho_r, er_ho_r, p_ho_r = bundle.predict_routed(_extract_feature_matrix_cols(df_ho_1x.loc[ho_rmask], bundle.feature_names))
        s_ho_full[ho_rmask] = s_ho_r
        er_ho_full[ho_rmask] = er_ho_r
        p_ho_full[ho_rmask] = p_ho_r

        disc_rmask = _scope_mask(ac_disc, scope)
        s_disc_full = np.zeros(len(df_disc), dtype=np.float64)
        er_disc_full = np.zeros(len(df_disc), dtype=np.float64)
        p_disc_full = np.full(len(df_disc), 0.5, dtype=np.float64)
        s_disc_full[disc_rmask] = bundle.oof_scores_routed
        er_disc_full[disc_rmask] = bundle.oof_expected_r_routed
        p_disc_full[disc_rmask] = bundle.oof_proba_routed

        policies_by_key[spec_key] = {}
        for pid in V2_POLICY_IDS:
            pol = calibrate_v2_sizing_policy(pid, bundle.oof_scores_routed, y_r_disc)
            policies_by_key[spec_key][pid] = pol

            m_oof_r = pol.apply(bundle.oof_scores_routed)
            m_ho_r = pol.apply(s_ho_r)

            if pid in ("SIZE_CONT", "VETO_15_RENORM"):
                cons_err = abs(float(np.mean(m_oof_r)) - 1.0)
                if cons_err > 1e-6:
                    raise AssertionError(f"Risk conservation violated for {spec_key}__{pid}: {cons_err}")

            m_disc_full = np.ones(len(df_disc), dtype=np.float64)
            m_disc_full[disc_rmask] = m_oof_r
            m_ho_full = np.ones(len(df_ho_1x), dtype=np.float64)
            m_ho_full[ho_rmask] = m_ho_r

            m_all = np.empty(len(df_1x), dtype=np.float64)
            m_all[disc_mask] = m_disc_full
            m_all[ho_mask] = m_ho_full

            cid = f"{spec_key}__{pid}"
            mults_1x_all[cid] = m_all

            ry_r = m_oof_r * y_r_disc
            ry_a = m_disc_full * y_disc_r
            sh_r = float(np.mean(ry_r) / max(float(np.std(ry_r, ddof=1)), 1e-9)) if len(ry_r) >= 2 else 0.0
            sh_a = float(np.mean(ry_a) / max(float(np.std(ry_a, ddof=1)), 1e-9)) if len(ry_a) >= 2 else 0.0

            cand_meta[cid] = {
                "spec_key": spec_key,
                "arch_kind": arch_kind,
                "feature_set_key": fs_key,
                "scope": scope,
                "policy_id": pid,
                "policy_params": pol.to_dict(),
                "disc_oof_mean_mult_routed": round(float(np.mean(m_oof_r)), 6),
                "disc_oof_sharpe_routed": round(sh_r, 5),
                "disc_oof_sharpe_all": round(sh_a, 5),
                "ho_1x_mean_mult_routed": round(float(np.mean(m_ho_r)) if len(m_ho_r) else 1.0, 5),
            }

        ml_diagnostics[spec_key] = {
            "arch_kind": arch_kind,
            "feature_set_key": fs_key,
            "scope": scope,
            "disc_oof": _compute_ac_and_ger40_slices(
                y_disc_r, s_disc_full, er_disc_full, p_disc_full, ac_disc, sym_disc, scope,
                is_exact_prob=bundle.is_exact_prob,
            ),
            "holdout": {
                "1x": _compute_ac_and_ger40_slices(
                    y_ho_1x_r, s_ho_full, er_ho_full, p_ho_full, ac_ho_1x, sym_ho_1x, scope,
                    is_exact_prob=bundle.is_exact_prob,
                )
            },
        }

    # 3. Portfolio Simulations, Weekly Block Bootstrap & White's Reality Check
    norm_audits: Dict[str, Any] = {"1x": norm_audit_1x}
    portfolio_sims: Dict[str, Dict[str, Dict[str, Any]]] = {oid: {} for oid in OVERLAY_IDS}
    weekly_boot_results: Dict[str, Dict[str, Dict[str, Any]]] = {oid: {} for oid in OVERLAY_IDS}
    wrc_results: Dict[str, Dict[str, Any]] = {oid: {} for oid in OVERLAY_IDS}

    def _holdout_weekly_map(trades: Sequence[Mapping[str, Any]]) -> Dict[Tuple[int, int], float]:
        wm_d: Dict[Tuple[int, int], float] = defaultdict(float)
        for t in trades:
            if int(t["is_holdout"]) != 1:
                continue
            ecode = 0 if str(t["era"]) == "era_2015_2019" else 1
            wm_d[(ecode, int(t["week_num"]))] += float(t["realized_r"])
        return wm_d

    def _run_pass_overlays(
        pt: str,
        base_recs: List[Dict[str, Any]],
        mult_map: Dict[str, np.ndarray],
    ) -> None:
        for cfg, psc in _build_overlay_configs(pt):
            oid = cfg.exp_id
            portfolio_sims[oid][pt] = {}
            wk_maps_by_cid: Dict[str, Dict[Tuple[int, int], float]] = {}
            wk_keys_set: set[Tuple[int, int]] = set()
            for cid, m_arr in mult_map.items():
                pay, cont_tr, _ = _evaluate_overlay_candidate(base_recs, m_arr, cfg, psc, era_spans)
                portfolio_sims[oid][pt][cid] = pay
                wm_d = _holdout_weekly_map(cont_tr)
                wk_maps_by_cid[cid] = wm_d
                wk_keys_set.update(wm_d.keys())

            sorted_keys = sorted(wk_keys_set)
            era_ids = np.array([k[0] for k in sorted_keys], dtype=np.int8)
            wk_vecs = {
                cid: np.array([wm_d.get(k, 0.0) for k in sorted_keys], dtype=np.float64)
                for cid, wm_d in wk_maps_by_cid.items()
            }
            base_vec = wk_vecs[BASELINE_60_ID]
            meta_vecs = {k: v for k, v in wk_vecs.items() if k not in (BASELINE_60_ID, BASELINE_55_NOGER40_ID)}
            wrc_results[oid][pt] = wm.whites_reality_check_p(
                meta_vecs, base_vec, era_ids=era_ids, n_boot=n_boot,
                mean_block_len=BOOTSTRAP_BLOCK_WEEKS, seed=BOOTSTRAP_SEED,
            )
            rng = np.random.default_rng(BOOTSTRAP_SEED)
            shared_idx = wm._stationary_bootstrap_indices(
                len(base_vec), n_boot, BOOTSTRAP_BLOCK_WEEKS, rng, era_ids=era_ids,
            )
            weekly_boot_results[oid][pt] = {
                cid: wm.stationary_weekly_block_bootstrap(
                    vec, base_vec, era_ids=era_ids, n_boot=n_boot,
                    mean_block_len=BOOTSTRAP_BLOCK_WEEKS, seed=BOOTSTRAP_SEED, boot_indices=shared_idx,
                )
                for cid, vec in meta_vecs.items()
            }

    base_recs_1x = _df_to_base_records(df_1x)
    _run_pass_overlays("1x", base_recs_1x, mults_1x_all)
    del base_recs_1x, df_1x, df_disc, df_disc_idx, df_ho_1x
    gc.collect()

    # 4. Evaluate frozen Discovery models on stress13x (ZERO retraining!)
    for pt in passes:
        if pt == "1x":
            continue
        df_pt, norm_audit_pt = load_pass_dataframe_v2(input_parquet, pt, enforce_15_symbols_p05=False)
        norm_audits[pt] = norm_audit_pt

        ho_mask_pt = df_pt["is_holdout"].to_numpy(dtype=np.int8, copy=False) == 1
        df_ho_pt = df_pt.loc[ho_mask_pt].reset_index(drop=True)
        ac_pt_all = df_pt["ac_canon"].astype(str).to_numpy()
        ac_ho_pt = df_ho_pt["ac_canon"].astype(str).to_numpy()
        sym_ho_pt = df_ho_pt["symbol"].astype(str).to_numpy()
        y_ho_pt = df_ho_pt["realized_r"].to_numpy(dtype=np.float64, copy=False)
        is_g4_pt = df_pt["symbol"].astype(str).to_numpy() == "GER40"

        mults_pt: Dict[str, np.ndarray] = {
            BASELINE_60_ID: np.ones(len(df_pt), dtype=np.float64),
            BASELINE_55_NOGER40_ID: np.where(is_g4_pt, 0.0, 1.0).astype(np.float64),
        }
        for spec_key, _, _, scope in V2_MODEL_SPECS:
            bundle = bundles[spec_key]
            all_rmask = _scope_mask(ac_pt_all, scope)
            s_all = np.zeros(len(df_pt), dtype=np.float64)
            er_all = np.zeros(len(df_pt), dtype=np.float64)
            p_all = np.full(len(df_pt), 0.5, dtype=np.float64)
            s_r, er_r, p_r = bundle.predict_routed(_extract_feature_matrix_cols(df_pt.loc[all_rmask], bundle.feature_names))
            s_all[all_rmask] = s_r
            er_all[all_rmask] = er_r
            p_all[all_rmask] = p_r

            for pid in V2_POLICY_IDS:
                pol = policies_by_key[spec_key][pid]
                m_all = np.ones(len(df_pt), dtype=np.float64)
                m_all[all_rmask] = pol.apply(s_r)
                mults_pt[f"{spec_key}__{pid}"] = m_all

            ml_diagnostics[spec_key]["holdout"][pt] = _compute_ac_and_ger40_slices(
                y_ho_pt, s_all[ho_mask_pt], er_all[ho_mask_pt], p_all[ho_mask_pt],
                ac_ho_pt, sym_ho_pt, scope, is_exact_prob=bundle.is_exact_prob,
            )

        base_recs_pt = _df_to_base_records(df_pt)
        _run_pass_overlays(pt, base_recs_pt, mults_pt)
        del df_pt, df_ho_pt, base_recs_pt, mults_pt
        gc.collect()

    # 5. Summary Tables & Strict Dual-Era Deployment Gate
    has_stress = "stress13x" in passes

    def _build_overlay_summary_rows(oid: str) -> List[Dict[str, Any]]:
        m0_1x = portfolio_sims[oid]["1x"][BASELINE_60_ID]["continuous_realized_r"]["scale_1x_025pct"]
        m0_st = (
            portfolio_sims[oid]["stress13x"][BASELINE_60_ID]["continuous_realized_r"]["scale_1x_025pct"]
            if has_stress else m0_1x
        )
        p_wrc_1x = float(wrc_results[oid]["1x"]["p_wrc"])
        p_wrc_st = float(wrc_results[oid]["stress13x"]["p_wrc"]) if has_stress else p_wrc_1x
        rows: List[Dict[str, Any]] = []
        for cid, meta in cand_meta.items():
            c1x = portfolio_sims[oid]["1x"][cid]["continuous_realized_r"]["scale_1x_025pct"]
            cst = (
                portfolio_sims[oid]["stress13x"][cid]["continuous_realized_r"]["scale_1x_025pct"]
                if has_stress else c1x
            )
            b1 = weekly_boot_results[oid]["1x"].get(cid)
            ci_sh = [b1["d_sharpe_weekly"]["ci95_lo"], b1["d_sharpe_weekly"]["ci95_hi"]] if b1 else [0.0, 0.0]
            ci_exp = [b1["d_exp_weekly_r"]["ci95_lo"], b1["d_exp_weekly_r"]["ci95_hi"]] if b1 else [0.0, 0.0]
            ci_cal = [b1["d_calmar_weekly"]["ci95_lo"], b1["d_calmar_weekly"]["ci95_hi"]] if b1 else [0.0, 0.0]

            e1_1x, e2_1x = c1x["holdout_era1"], c1x["holdout_era2"]
            e1_st, e2_st = cst["holdout_era1"], cst["holdout_era2"]
            m0_e1_1x, m0_e2_1x = m0_1x["holdout_era1"], m0_1x["holdout_era2"]
            m0_e1_st, m0_e2_st = m0_st["holdout_era1"], m0_st["holdout_era2"]

            both_e_cal_1x = (e1_1x["calmar"] > m0_e1_1x["calmar"]) and (e2_1x["calmar"] > m0_e2_1x["calmar"])
            both_e_cal_st = (e1_st["calmar"] > m0_e1_st["calmar"]) and (e2_st["calmar"] > m0_e2_st["calmar"])
            both_e_r_1x = (e1_1x["total_r"] > m0_e1_1x["total_r"]) and (e2_1x["total_r"] > m0_e2_1x["total_r"])
            both_e_r_st = (e1_st["total_r"] > m0_e1_st["total_r"]) and (e2_st["total_r"] > m0_e2_st["total_r"])

            if cid in (BASELINE_60_ID, BASELINE_55_NOGER40_ID):
                gate = "BASELINE"
            else:
                beats_1x = (c1x["holdout_calmar"] > m0_1x["holdout_calmar"]) and (c1x["holdout_sharpe"] > m0_1x["holdout_sharpe"])
                beats_st = (cst["holdout_calmar"] > m0_st["holdout_calmar"]) and (cst["holdout_sharpe"] > m0_st["holdout_sharpe"])
                wrc_ok = (p_wrc_1x < 0.05) and ((p_wrc_st < 0.05) if has_stress else True)
                gate = "PASS_DEPLOY_GATE" if (beats_1x and beats_st and both_e_cal_1x and both_e_cal_st and wrc_ok) else "FAIL_DEPLOY_GATE"

            rows.append({
                "candidate_id": cid,
                "spec_key": meta["spec_key"],
                "arch_kind": meta["arch_kind"],
                "feature_set_key": meta["feature_set_key"],
                "scope": meta["scope"],
                "policy_id": meta["policy_id"],
                "active_strategies": int(portfolio_sims[oid]["1x"][cid]["active_strategies"]),
                "disc_oof_mean_mult_routed": meta["disc_oof_mean_mult_routed"],
                "disc_oof_sharpe_all": meta["disc_oof_sharpe_all"],
                "ho_1x_trades": c1x["holdout_trades"],
                "ho_1x_win_pct": c1x["holdout_win_rate_pct"],
                "ho_1x_total_r": c1x["holdout_total_r"],
                "ho_1x_cagr_pct": c1x["holdout_cagr_pct"],
                "ho_1x_dd_pct": c1x["holdout_dd_pct"],
                "ho_1x_calmar": c1x["holdout_calmar"],
                "ho_1x_sharpe": c1x["holdout_sharpe"],
                "ho_1x_pf": c1x["holdout_pf"],
                "ho_1x_e1_total_r": e1_1x["total_r"],
                "ho_1x_e1_calmar": e1_1x["calmar"],
                "ho_1x_e2_total_r": e2_1x["total_r"],
                "ho_1x_e2_calmar": e2_1x["calmar"],
                "ho_stress_trades": cst["holdout_trades"],
                "ho_stress_total_r": cst["holdout_total_r"],
                "ho_stress_cagr_pct": cst["holdout_cagr_pct"],
                "ho_stress_dd_pct": cst["holdout_dd_pct"],
                "ho_stress_calmar": cst["holdout_calmar"],
                "ho_stress_sharpe": cst["holdout_sharpe"],
                "ho_stress_pf": cst["holdout_pf"],
                "ho_stress_e1_total_r": e1_st["total_r"],
                "ho_stress_e1_calmar": e1_st["calmar"],
                "ho_stress_e2_total_r": e2_st["total_r"],
                "ho_stress_e2_calmar": e2_st["calmar"],
                "both_eras_calmar_up_1x": bool(both_e_cal_1x),
                "both_eras_calmar_up_stress13x": bool(both_e_cal_st),
                "both_eras_total_r_up_1x": bool(both_e_r_1x),
                "both_eras_total_r_up_stress13x": bool(both_e_r_st),
                "boot_1x_d_exp_ci95": ci_exp,
                "boot_1x_d_sharpe_ci95": ci_sh,
                "boot_1x_d_calmar_ci95": ci_cal,
                "p_wrc_1x": p_wrc_1x,
                "p_wrc_stress13x": p_wrc_st,
                "deploy_gate": gate,
            })
        return rows

    summary_rows_prim = _build_overlay_summary_rows(PRIMARY_OVERLAY_ID)
    summary_rows_g1 = _build_overlay_summary_rows(GER40CAP1_OVERLAY_ID)

    # 6. Rolling 5-Day Prop Challenges (BOTH Full-10.7yr AND Holdout-only!)
    # Select baselines + top Discovery-selected ALL_60 & INDICES_ONLY + top Holdout post-hoc diagnostic
    prop_selection: List[Tuple[str, str, str, str]] = [
        (f"{PRIMARY_OVERLAY_ID}::{BASELINE_55_NOGER40_ID}", PRIMARY_OVERLAY_ID, BASELINE_55_NOGER40_ID, "baseline"),
        (f"{PRIMARY_OVERLAY_ID}::{BASELINE_60_ID}", PRIMARY_OVERLAY_ID, BASELINE_60_ID, "baseline"),
        (f"{GER40CAP1_OVERLAY_ID}::{BASELINE_60_ID}", GER40CAP1_OVERLAY_ID, BASELINE_60_ID, "baseline_ger40cap1"),
    ]
    seen_prop_keys = {x[0] for x in prop_selection}

    for scope_t in ("ALL_60", "INDICES_ONLY"):
        cands_disc = [
            (cid, meta["disc_oof_sharpe_all"])
            for cid, meta in cand_meta.items()
            if meta.get("scope") == scope_t and meta.get("arch_kind") != "BASELINE"
        ]
        if cands_disc:
            cands_disc.sort(key=lambda x: (-float(x[1]), x[0]))
            best_cid = cands_disc[0][0]
            pk = f"{PRIMARY_OVERLAY_ID}::{best_cid}"
            if pk not in seen_prop_keys:
                prop_selection.append((pk, PRIMARY_OVERLAY_ID, best_cid, f"disc_top_{scope_t}"))
                seen_prop_keys.add(pk)

    meta_prim_sorted = sorted(
        [r for r in summary_rows_prim if r["arch_kind"] != "BASELINE"],
        key=lambda r: (-float(r["ho_1x_calmar"]), -float(r["ho_1x_sharpe"]), r["candidate_id"]),
    )
    if meta_prim_sorted:
        top_ho_cid = meta_prim_sorted[0]["candidate_id"]
        pk_ho = f"{PRIMARY_OVERLAY_ID}::{top_ho_cid}"
        if pk_ho not in seen_prop_keys:
            prop_selection.append((pk_ho, PRIMARY_OVERLAY_ID, top_ho_cid, "post_hoc_holdout_top_calmar"))
            seen_prop_keys.add(pk_ho)

    prop_results: Dict[str, Any] = {}
    for pk, oid, cid, tag in prop_selection:
        prop_results[pk] = {"overlay_id": oid, "candidate_id": cid, "tag": tag, "passes": {}}

    # Re-run ONLY the 6 prop-selected candidates per pass to keep peak RAM < 300 MB
    def _score_selected_prop_for_pass(pt: str) -> None:
        if pt == "1x":
            df_p, _ = load_pass_dataframe_v2(input_parquet, "1x", enforce_15_symbols_p05=enforce_15_symbols_p05)
            mult_lookup = mults_1x_all
        else:
            df_p, _ = load_pass_dataframe_v2(input_parquet, pt, enforce_15_symbols_p05=False)
            ac_p = df_p["ac_canon"].astype(str).to_numpy()
            is_g4_p = df_p["symbol"].astype(str).to_numpy() == "GER40"
            needed_cids = {cid for _, _, cid, _ in prop_selection}
            mult_lookup = {
                BASELINE_60_ID: np.ones(len(df_p), dtype=np.float64),
                BASELINE_55_NOGER40_ID: np.where(is_g4_p, 0.0, 1.0).astype(np.float64),
            }
            for spec_key, _, _, scope in V2_MODEL_SPECS:
                matching = [cid for cid in needed_cids if cid.startswith(f"{spec_key}__")]
                if not matching:
                    continue
                bundle = bundles[spec_key]
                rm = _scope_mask(ac_p, scope)
                s_r, _, _ = bundle.predict_routed(_extract_feature_matrix_cols(df_p.loc[rm], bundle.feature_names))
                for cid in matching:
                    pid = cid.split("__")[-1]
                    m_all = np.ones(len(df_p), dtype=np.float64)
                    m_all[rm] = policies_by_key[spec_key][pid].apply(s_r)
                    mult_lookup[cid] = m_all

        base_p = _df_to_base_records(df_p)
        cfg_map_p = {cfg.exp_id: (cfg, psc) for cfg, psc in _build_overlay_configs(pt)}
        for pk, oid, cid, _ in prop_selection:
            cfg_o, psc_o = cfg_map_p[oid]
            _, ct, qt = _evaluate_overlay_candidate(base_p, mult_lookup[cid], cfg_o, psc_o, era_spans)
            prop_results[pk]["passes"][pt] = _evaluate_prop_full_and_holdout(ct, qt)
        del df_p, base_p
        gc.collect()

    for pt in passes:
        _score_selected_prop_for_pass(pt)

    cur_rss, peak_rss = _process_memory_mb()
    elapsed_sec = time.perf_counter() - t0

    formulas_doc = {
        "schema": "trd_v52_whitebox_v2_formulas_v1",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "feature_sets": {k: list(v) for k, v in FEATURE_SETS.items()},
        "excluded_geometry_features": sorted(FORBIDDEN_LEAKAGE_FEATURES),
        "ger40_fixed_lot_4_normalized": sorted(GER40_FIXED_LOT_4),
        "ger40_atr_norm_formula": {
            "risk_budget_units": GER40_RISK_BUDGET,
            "pip_val_units": GER40_PIP_VAL,
            "lot_step": GER40_LOT_STEP,
            "lot_min": GER40_LOT_MIN,
            "lot_max": GER40_LOT_MAX,
        },
        "trained_strictly_on": "pass_type=1x, is_holdout=0 (1R-normalized Discovery only)",
        "embargo_days": float(embargo_days),
        "models": formulas_export,
        "sizing_policies": {
            mk: {pid: pol.to_dict() for pid, pol in pmap.items()}
            for mk, pmap in policies_by_key.items()
        },
    }
    _atomic_write_json_zero_dollar(out_formulas, formulas_doc)

    report = {
        "schema": "trd_v52_whitebox_meta_v2_report_v1",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "input_parquet": str(input_parquet),
        "era_spans_json": str(era_spans_path) if era_spans_path else "",
        "formulas_json_path": str(out_formulas),
        "passes_evaluated": list(passes),
        "dual_era_gate_rule": DUAL_ERA_GATE_RULE,
        "feature_sets": {k: list(v) for k, v in FEATURE_SETS.items()},
        "embargo_days": float(embargo_days),
        "runtime_stats": {
            "elapsed_sec": round(elapsed_sec, 3),
            "process_rss_mb": round(cur_rss, 2),
            "peak_rss_mb": round(peak_rss, 2),
        },
        "ger40_normalization_audit": norm_audits,
        "ml_diagnostics": ml_diagnostics,
        "whites_reality_check": wrc_results,
        "weekly_block_bootstrap": weekly_boot_results,
        "portfolio_simulations": portfolio_sims,
        "prop_challenge_simulations": prop_results,
        "candidate_metadata": cand_meta,
        "candidate_summary_rows": summary_rows_prim,
        "ger40cap1_summary_rows": summary_rows_g1,
    }
    _atomic_write_json_zero_dollar(out_json, report)
    _atomic_write_text_zero_dollar(out_md, _render_markdown_report(report))
    return report


# ---------------------------------------------------------------------------
# 8. Mandatory Self-Test Suite
# ---------------------------------------------------------------------------
def _build_synthetic_v2_parquet(
    base_dir: Path,
    *,
    filename: str,
    flip_holdout_labels: bool = False,
    signal_strength: float = 1.15,
    seed: int = 99,
) -> Tuple[Path, Path]:
    rng = np.random.default_rng(seed)
    g4_list = sorted(GER40_FIXED_LOT_4)
    specs = [
        ("EURUSD_S1", "EURUSD", "forex", "STRICT_DEPLOYABLE", 1, 75, False),
        ("GBPUSD_S2", "GBPUSD", "forex", "PORTFOLIO_COMPONENT", 1, 75, False),
        ("XAUUSD_S3", "XAUUSD", "metals", "STRICT_DEPLOYABLE", 1, 45, False),
        ("SPXUSD_S4", "SPXUSD", "indices", "STRICT_DEPLOYABLE", 1, 60, False),
        ("UKXGBP_S5", "UKXGBP", "indices", "PORTFOLIO_COMPONENT", 1, 60, False),
        (g4_list[0], "GER40", "indices", "STRICT_DEPLOYABLE", 1, 55, True),
        (g4_list[1], "GER40", "indices", "PORTFOLIO_COMPONENT", 1, 55, True),
        ("GER40_P3C_NT_3X_SYN", "GER40", "indices", "STRICT_DEPLOYABLE", 1, 55, False),
    ]
    era_specs = [
        ("era_2015_2019", 1_420_416_000_000, 1_577_800_000_000, 1_468_800_000_000, 1_529_000_000_000),
        ("era_2021_2026", 1_609_718_400_000, 1_790_800_000_000, 1_670_200_000_000, 1_730_500_000_000),
    ]
    span_rows: List[Dict[str, Any]] = []
    seen_s: set[str] = set()
    for _, sym, _, _, _, _, _ in specs:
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
    for s_idx, (sid, sym, ac, tier, nonov, per_seg, is_buggy_g4) in enumerate(specs):
        pts: List[Tuple[str, int, int, int]] = []
        for era_name, t_lo, t_hi, h_lo, h_hi in era_specs:
            pre_span = max(1, (h_lo - t_lo - 10 * day_ms) // day_ms)
            ho_span = max(1, (h_hi - h_lo - 4 * day_ms) // day_ms)
            post_span = max(1, (t_hi - h_hi - 10 * day_ms) // day_ms)
            for k in range(per_seg):
                d_off = int((k * pre_span) // per_seg)
                pts.append((era_name, 1 + int((k * 99) // per_seg), 0, t_lo + (d_off + 1) * day_ms + (s_idx * 2 + (k % 3)) * 3_600_000))
            for k in range(per_seg):
                d_off = int((k * ho_span) // per_seg)
                pts.append((era_name, 101 + int((k * 99) // per_seg), 1, h_lo + (d_off + 1) * day_ms + (s_idx * 2 + (k % 3)) * 3_600_000))
            for k in range(per_seg):
                d_off = int((k * post_span) // per_seg)
                pts.append((era_name, 201 + int((k * 99) // per_seg), 0, h_hi + (d_off + 10) * day_ms + (s_idx * 2 + (k % 3)) * 3_600_000))

        for t_idx, (era_name, wk, is_ho, et_ms) in enumerate(pts):
            spread_atr = float(np.clip(np.exp(rng.normal(-2.2, 0.55)), 0.02, 0.80))
            mjump = float(np.clip(rng.uniform(0.0, 0.6), 0.0, 1.0))
            h4_er = float(np.clip(rng.uniform(0.05, 0.90), 0.0, 1.0))
            vol_reg = float(np.clip(np.exp(rng.normal(0.0, 0.30)), 0.4, 2.5))
            gk_z = float(np.nan if rng.random() < 0.03 else np.clip(rng.normal(0.0, 1.0), -4.0, 4.0))
            latent = signal_strength * (-1.1 * ((math.log(spread_atr) + 2.2) / 0.55) + 0.9 * ((h4_er - 0.475) / 0.245) - 0.4 * ((mjump - 0.3) / 0.17)) + float(rng.normal(0.0, 0.85))
            rv_base = (1.35 if latent > -0.1 else -1.00) + float(rng.normal(0.0, 0.08))
            sl_pips = 400.0 if sym == "GER40" else 25.0
            tp_pips = sl_pips * 2.0
            direction = 1 if (t_idx + s_idx) % 2 == 0 else -1
            xt_ms = et_ms + (6 + (t_idx % 8)) * 3_600_000

            for pt in ("1x", "stress13x"):
                rv = rv_base if pt == "1x" else (rv_base - 0.05)
                if flip_holdout_labels and is_ho == 1:
                    rv = -rv
                pips = rv * sl_pips
                if sym == "GER40":
                    lot_true = float(np.clip(np.round((75.0 / (sl_pips * 1.10)) / 0.01) * 0.01, 0.01, 2.00))
                    rr_true = float((pips * 1.10 * lot_true) / 75.0)
                    if is_buggy_g4:
                        lot_stored = 0.20
                        rr_stored = float((pips * 1.10 * 0.20) / 75.0)
                    else:
                        lot_stored = lot_true
                        rr_stored = rr_true
                    pure_sl = float(max(-1.02, min(2.5, rv)))
                else:
                    lot_stored = 0.05
                    rr_stored = rv
                    pure_sl = float(-1.0 if rv <= -0.85 else rv)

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
                    "pips": float(round(pips, 4)),
                    "sl_pips": float(sl_pips),
                    "tp_pips": float(tp_pips),
                    "exit_reason": 1 if rv <= -0.85 else 2,
                    "lot_1x": float(lot_stored),
                    "realized_r": float(round(rr_stored, 6)),
                    "lot_quantized_r": float(round(rr_stored, 6)),
                    "pure_sl_r": float(round(pure_sl, 6)),
                    "mfe_r": np.float32(max(0.1, rv + 0.2)),
                    "mae_r": np.float32(min(-0.1, rv - 0.2)),
                    "tranches_filled": 1,
                    "tp1_hit": int(rv > 0.3),
                    "runner_hit": int(rv > 1.0),
                    "spread_to_atr_ratio": np.float32(spread_atr),
                    "sl_to_atr_ratio": np.float32(1.5),
                    "tp_to_sl_ratio": np.float32(2.0),
                    "vol_regime_ratio": np.float32(vol_reg),
                    "gk_vol_zscore": np.float32(gk_z),
                    "h1_er20": np.float32(rng.uniform(0.0, 1.0)),
                    "h4_er20": np.float32(h4_er),
                    "dir_htf_align": np.float32(rng.normal(0.0, 0.5)),
                    "dir_d1_mom": np.float32(rng.normal(0.0, 0.5)),
                    "dir_ofi_align": np.float32(rng.normal(0.0, 0.4)),
                    "micro_jump_share": np.float32(mjump),
                    "is_thin_hour": np.float32(1.0 if rng.random() < 0.1 else 0.0),
                    "is_peak_session": np.float32(1.0 if rng.random() < 0.5 else 0.0),
                    "fri_close_prox": np.float32(0.5 if t_idx % 5 == 4 else 0.0),
                })

    pq_path = base_dir / filename
    spans_path = base_dir / "synth_v2_era_spans.json"
    df_out = pd.DataFrame(rows, columns=list(REQUIRED_PARQUET_COLUMNS))
    pq.write_table(pa.Table.from_pandas(df_out, preserve_index=False), pq_path)
    if not spans_path.exists():
        _atomic_write_json_zero_dollar(spans_path, {"symbol_era_spans": span_rows})
    return pq_path, spans_path


def run_self_test() -> int:
    print("[SELF-TEST v2] Starting Wave 10 v5.2 White-Box v2 Verification Suite...", flush=True)
    _assert_contracts()

    # Check 1: Real GER40_P3C_NT_3X machine-precision match on live parquet if present
    real_ref_info = "skipped"
    if DEFAULT_INPUT_PARQUET.is_file():
        _, audit_real = load_pass_dataframe_v2(DEFAULT_INPUT_PARQUET, "1x", enforce_15_symbols_p05=True)
        rc = audit_real["ger40_ref_check"]
        assert rc is not None and rc["realized_r_max_diff"] < 1e-6 and rc["lot_quantized_r_max_diff"] < 1e-6
        assert len(audit_real["disc_1x_symbol_p05"]) == 15
        for sym, p05 in audit_real["disc_1x_symbol_p05"].items():
            assert -1.30 <= p05 <= -0.80, f"{sym} p05={p05}"
        real_ref_info = (
            f"lot_diff={rc['lot_1x_max_diff']:.2e},rr_diff={rc['realized_r_max_diff']:.2e},"
            f"lqr_diff={rc['lot_quantized_r_max_diff']:.2e},15sym_p05_ok=True"
        )

    # Check 2: Synthetic Holdout-label-flip Leakage, Risk Conservation, GER40 Cap=1, End-to-End Export
    with tempfile.TemporaryDirectory(prefix="v52_wb_v2_selftest_") as td:
        tmp = Path(td)
        pq_c, sp_p = _build_synthetic_v2_parquet(tmp, filename="v2_clean.parquet", flip_holdout_labels=False, seed=41)
        pq_f, _ = _build_synthetic_v2_parquet(tmp, filename="v2_flip.parquet", flip_holdout_labels=True, seed=41)

        df_c, _ = load_pass_dataframe_v2(pq_c, "1x", enforce_15_symbols_p05=False)
        df_f, _ = load_pass_dataframe_v2(pq_f, "1x", enforce_15_symbols_p05=False)
        mc = df_c["is_holdout"].to_numpy() == 0
        mh = ~mc
        dc, hc = df_c.loc[mc].reset_index(drop=True), df_c.loc[mh].reset_index(drop=True)
        dd_f = df_f.loc[mc].reset_index(drop=True)

        # Verify Discovery features (including recomputed online state!) are bit-for-bit identical under Holdout flip
        Xc_all = _extract_feature_matrix_cols(dc, MARKET_PLUS_STATE_15)
        Xf_all = _extract_feature_matrix_cols(dd_f, MARKET_PLUS_STATE_15)
        assert np.array_equal(np.isnan(Xc_all), np.isnan(Xf_all)), "NaN pattern leaked Holdout!"
        fin = np.isfinite(Xc_all)
        assert float(np.max(np.abs(Xc_all[fin] - Xf_all[fin]))) == 0.0, "Discovery state leaked Holdout!"

        # Verify wrapper exact parity with simulate_v51 when per_symbol_caps is empty
        recs_c = _df_to_base_records(df_c)
        cfg_p, _ = _build_overlay_configs("1x")
        s_ref = sim_mod.simulate_portfolio_sweep(recs_c, cfg_p[0])
        s_wrp = simulate_portfolio_sweep_with_sym_caps(recs_c, cfg_p[0], per_symbol_caps={})
        assert len(s_ref["admitted"]) == len(s_wrp["admitted"])
        assert s_ref["guard_blocks"] == s_wrp["guard_blocks"]
        assert s_ref["peak_concurrent_open"] == s_wrp["peak_concurrent_open"]

        # Verify GER40 cap=1 actually prevents >1 concurrent GER40 open positions
        _, cfg_g1_pair = _build_overlay_configs("1x")
        s_g1 = simulate_portfolio_sweep_with_sym_caps(recs_c, cfg_g1_pair[0], per_symbol_caps=cfg_g1_pair[1])
        evs_g: List[Tuple[int, int]] = []
        for t in s_g1["admitted"]:
            if t["symbol"] == "GER40" and t["exit_time_ms"] > t["entry_time_ms"]:
                evs_g.append((int(t["entry_time_ms"]), 1))
                evs_g.append((int(t["exit_time_ms"]), -1))
        evs_g.sort(key=lambda x: (x[0], x[1]))
        cur_g = 0
        max_g = 0
        for _, dv in evs_g:
            cur_g += dv
            max_g = max(max_g, cur_g)
        assert max_g <= 1, f"GER40 cap=1 violated: max_g={max_g}"

        # Leakage & Risk Conservation across ALL 10 v2 model-scope specs
        ac_dc = dc["ac_canon"].astype(str).to_numpy()
        ac_hc = hc["ac_canon"].astype(str).to_numpy()
        folds_a_c = wm.build_discovery_era_folds(dc, embargo_days=7.0)
        folds_a_f = wm.build_discovery_era_folds(dd_f, embargo_days=7.0)
        dc_idx = dc.loc[ac_dc == "indices"].reset_index(drop=True)
        df_idx = dd_f.loc[ac_dc == "indices"].reset_index(drop=True)
        folds_i_c = wm.build_discovery_era_folds(dc_idx, embargo_days=7.0)
        folds_i_f = wm.build_discovery_era_folds(df_idx, embargo_days=7.0)

        max_p_diff = 0.0
        max_o_diff = 0.0
        max_hm_diff = 0.0
        max_cons_err = 0.0
        for spec_key, arch_kind, fs_key, scope in V2_MODEL_SPECS:
            d_rc = dc if scope == "ALL_60" else dc_idx
            d_rf = dd_f if scope == "ALL_60" else df_idx
            f_rc = folds_a_c if scope == "ALL_60" else folds_i_c
            f_rf = folds_a_f if scope == "ALL_60" else folds_i_f
            yr_c = d_rc["realized_r"].to_numpy(dtype=np.float64)
            yr_f = d_rf["realized_r"].to_numpy(dtype=np.float64)

            bc = fit_and_cv_v2_spec(spec_key, arch_kind, fs_key, scope, d_rc, f_rc)
            bf = fit_and_cv_v2_spec(spec_key, arch_kind, fs_key, scope, d_rf, f_rf)
            max_p_diff = max(max_p_diff, float(np.max(np.abs(bc.get_params_flat() - bf.get_params_flat()))))
            max_o_diff = max(max_o_diff, float(np.max(np.abs(bc.oof_scores_routed - bf.oof_scores_routed))))

            hrm = _scope_mask(ac_hc, scope)
            Xh_r = _extract_feature_matrix_cols(hc.loc[hrm], bc.feature_names)
            sh_c, _, _ = bc.predict_routed(Xh_r)
            sh_f, _, _ = bf.predict_routed(Xh_r)
            for pid in V2_POLICY_IDS:
                pc = calibrate_v2_sizing_policy(pid, bc.oof_scores_routed, yr_c)
                pf = calibrate_v2_sizing_policy(pid, bf.oof_scores_routed, yr_f)
                m_oof_c = pc.apply(bc.oof_scores_routed)
                max_hm_diff = max(max_hm_diff, float(np.max(np.abs(pc.apply(sh_c) - pf.apply(sh_f)))))
                if pid in ("SIZE_CONT", "VETO_15_RENORM"):
                    max_cons_err = max(max_cons_err, abs(float(np.mean(m_oof_c)) - 1.0))

        assert max_p_diff == 0.0, f"Param leakage: {max_p_diff}"
        assert max_o_diff == 0.0, f"OOF leakage: {max_o_diff}"
        assert max_hm_diff == 0.0, f"Holdout mult leakage: {max_hm_diff}"
        assert max_cons_err < 1e-6, f"Risk conservation err: {max_cons_err}"

        del df_c, df_f, dc, hc, dd_f, dc_idx, df_idx, recs_c, s_ref, s_wrp, s_g1
        gc.collect()

        # End-to-end synthetic run & zero-dollar / count assertions
        out_f = tmp / "WHITEBOX_V2_FORMULAS.json"
        out_j = tmp / "V52_WHITEBOX_META_V2_REPORT.json"
        out_m = tmp / "V5_2_WHITEBOX_META_V2_REPORT.md"
        rep = run_v52_whitebox_v2_evaluation(
            input_parquet=pq_c,
            era_spans_path=sp_p,
            out_formulas=out_f,
            out_json=out_j,
            out_md=out_m,
            n_boot=2000,
            embargo_days=7.0,
            enforce_15_symbols_p05=False,
        )
        assert len(rep["candidate_summary_rows"]) == 32, f"Expected 32 rows (2 base + 30 meta), got {len(rep['candidate_summary_rows'])}"
        assert rep["whites_reality_check"][PRIMARY_OVERLAY_ID]["1x"]["n_candidates"] == 30
        for p_out in (out_f, out_j, out_m):
            txt = p_out.read_text(encoding="utf-8")
            assert "$" not in txt, f"Forbidden bare currency symbol in {p_out}"

        _, peak_rss = _process_memory_mb()
        assert peak_rss < 400.0 or os.name != "nt", f"RAM exceeded 400MB: {peak_rss:.1f} MB"

        print(
            "[SELF-TEST v2 PASS] "
            f"real_ger40_ref=({real_ref_info}) "
            f"| leakage_param={max_p_diff:.1f} leakage_oof={max_o_diff:.1f} leakage_ho_mult={max_hm_diff:.1f} "
            f"| risk_cons_err={max_cons_err:.2e} "
            f"| ger40cap1_max_open={max_g} "
            f"| n_meta=30 peak_rss_mb={peak_rss:.1f}",
            flush=True,
        )
    return 0


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------
def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Wave 10 v5.2 White-Box Meta-Labeling Evaluator v2.")
    p.add_argument("--input-parquet", type=Path, default=DEFAULT_INPUT_PARQUET)
    p.add_argument("--era-spans", type=Path, default=DEFAULT_ERA_SPANS_JSON)
    p.add_argument("--out-formulas", type=Path, default=DEFAULT_OUT_FORMULAS)
    p.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    p.add_argument("--out-md", type=Path, default=DEFAULT_OUT_MD)
    p.add_argument("--n-boot", type=int, default=BOOTSTRAP_PATHS)
    p.add_argument("--embargo-days", type=float, default=7.0)
    p.add_argument("--self-test", action="store_true", help="Run synthetic zero-leakage & 1R-normalization self-test.")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.self_test:
        return run_self_test()

    rep = run_v52_whitebox_v2_evaluation(
        input_parquet=args.input_parquet,
        era_spans_path=args.era_spans,
        out_formulas=args.out_formulas,
        out_json=args.out_json,
        out_md=args.out_md,
        n_boot=int(args.n_boot),
        embargo_days=float(args.embargo_days),
    )
    wp = rep["whites_reality_check"][PRIMARY_OVERLAY_ID]
    print(
        f"[V5.2 WHITEBOX META v2 DONE] passes={rep['passes_evaluated']} "
        f"p_wrc_1x={wp.get('1x', {}).get('p_wrc', 1.0):.4f} "
        f"p_wrc_s13x={wp.get('stress13x', {}).get('p_wrc', 1.0):.4f} "
        f"peak_rss_mb={rep['runtime_stats']['peak_rss_mb']:.1f} "
        f"elapsed_sec={rep['runtime_stats']['elapsed_sec']:.2f} "
        f"-> {args.out_md}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
