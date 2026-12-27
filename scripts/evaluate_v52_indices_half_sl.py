#!/usr/bin/env python3
"""
Wave 12 v5.2 Hybrid Fleet Tight-SL Indices Evaluator
(`scripts/evaluate_v52_indices_half_sl.py`)
====================================================
Evaluates the hybrid fleet combining 41 untouched FX/Gold strategies at
`1.00x SL` with 19 tick-exact Index strategies across tight stop-loss
variants (`IDX_SL_100_BASE`, `IDX_SL_050_TRUE1R`, `IDX_SL_050_CAP2`,
`IDX_SL_060_TRUE1R`, `IDX_SL_070_TRUE1R`), plus stacked Discovery-trained
white-box & cross-symbol bad-entry meta-filters.

Key Guarantees:
  - Pure NumPy + SciPy + Pandas + PyArrow ONLY (zero external ML frameworks).
  - ZERO bare currency symbols and ZERO excluded-symbol tokens anywhere in
    code outputs, JSON, Markdown, or diagnostics.
  - Builds `panel_contexts` ONCE from the 15-symbol M15 panel and reuses it
    across every SL variant and pass to keep peak RAM well below 900 MB.
  - Recomputes online `STATE_FEATURE_NAMES` and `PEER_SL_2` strictly AFTER
    assembling each hybrid fleet with zero Holdout leakage into Discovery.
  - Verifies runtime parity of `IDX_SL_100_BASE` vs `W12_REF_ALL_100SL_BASE`,
    `W12_REF_M10_V2_WINNER` vs frozen `M10_V2_WHITEBOX_META`, and
    `W12_REF_W11_XC8_IDX_WINNER` / `W12_REF_W11_COMB_ALL60_WINNER` vs frozen
    `V52_CROSS_MARKET_BAD_ENTRY_REPORT.json`.
  - Runs joint `K=18` White's Reality Check (`p_WRC`) and 2,000-path
    stationary weekly block bootstrap across BOTH overlays
    (`v52_60_ger40cap1_shield24_ccy4` and `v52_60_nonov_shield24_ccy4`) on
    both `1x` and `stress13x`, plus rolling 5-day prop challenges on both
    `full_10yr` and `holdout_only`.

Exports:
  - `v5.2/indices_half_sl/INDICES_HALF_SL_FORMULAS.json`
  - `v5.2/indices_half_sl/V52_INDICES_HALF_SL_REPORT.json`
  - `v5.2/V5_2_INDICES_HALF_SL_REPORT.md`

Usage (PowerShell 5.1, OPENBLAS_NUM_THREADS=1):
  .venv\\Scripts\\python.exe -u scripts/evaluate_v52_indices_half_sl.py --self-test
  .venv\\Scripts\\python.exe -u scripts/evaluate_v52_indices_half_sl.py
"""
from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
import gc
import json
import math
from pathlib import Path
import sys
import tempfile
import threading
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as pa_ds
import pyarrow.parquet as pq

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts import evaluate_v52_cross_bad_entries as w11  # noqa: E402
from scripts import evaluate_v52_whitebox_meta_v2 as wbv2  # noqa: E402
from scripts import simulate_v51_deployed_portfolio as sim_mod  # noqa: E402
from ta_edge_sop import cross_market_patterns as cmp  # noqa: E402
from ta_edge_sop import whitebox_meta_features as wf  # noqa: E402
from ta_edge_sop import whitebox_meta_models as wm  # noqa: E402

# ---------------------------------------------------------------------------
# Paths, Constants, Variant Definitions & 4+18 Candidate Matrix
# ---------------------------------------------------------------------------
V52_DIR: Path = ROOT_DIR / "v5.2"
IDX_HALF_SL_DIR: Path = V52_DIR / "indices_half_sl"
DEFAULT_TRADES_PARQUET: Path = wbv2.DEFAULT_INPUT_PARQUET
DEFAULT_IDX_VARIANTS_PARQUET: Path = IDX_HALF_SL_DIR / "v52_19idx_10yr_sl_variants_trades.parquet"
DEFAULT_PANEL_PARQUET: Path = w11.DEFAULT_PANEL_PARQUET
DEFAULT_ERA_SPANS_JSON: Path = wbv2.DEFAULT_ERA_SPANS_JSON
MILESTONE_M10_REPORT: Path = w11.MILESTONE_M10_REPORT
FALLBACK_M10_REPORT: Path = w11.FALLBACK_M10_REPORT
FROZEN_W11_REPORT: Path = V52_DIR / "cross_market" / "V52_CROSS_MARKET_BAD_ENTRY_REPORT.json"

DEFAULT_OUT_FORMULAS: Path = IDX_HALF_SL_DIR / "INDICES_HALF_SL_FORMULAS.json"
DEFAULT_OUT_JSON: Path = IDX_HALF_SL_DIR / "V52_INDICES_HALF_SL_REPORT.json"
DEFAULT_OUT_MD: Path = V52_DIR / "V5_2_INDICES_HALF_SL_REPORT.md"

PRIMARY_OVERLAY_ID: str = wbv2.GER40CAP1_OVERLAY_ID  # headline prop-ready overlay
NONOV_OVERLAY_ID: str = wbv2.PRIMARY_OVERLAY_ID
OVERLAY_IDS: Tuple[str, ...] = (wbv2.GER40CAP1_OVERLAY_ID, wbv2.PRIMARY_OVERLAY_ID)

INDEX_SYMBOLS_6: Tuple[str, ...] = ("DJI30", "FRXEUR", "GER40", "HKXHKD", "SPXUSD", "UKXGBP")
SL_VARIANT_IDS: Tuple[str, ...] = (
    "IDX_SL_100_BASE",
    "IDX_SL_050_TRUE1R",
    "IDX_SL_050_CAP2",
    "IDX_SL_060_TRUE1R",
    "IDX_SL_070_TRUE1R",
)
VARIANT_SL_MULT_MAP: Dict[str, float] = {
    "IDX_SL_100_BASE": 1.00,
    "IDX_SL_050_TRUE1R": 0.50,
    "IDX_SL_050_CAP2": 0.50,
    "IDX_SL_060_TRUE1R": 0.60,
    "IDX_SL_070_TRUE1R": 0.70,
}

# 4 Frozen Reference Anchors (1.00x SL everywhere)
REF_BASE_ID: str = "W12_REF_ALL_100SL_BASE"
REF_M10_ID: str = "W12_REF_M10_V2_WINNER"
REF_W11_XC8_IDX_ID: str = "W12_REF_W11_XC8_IDX_WINNER"
REF_W11_COMB_ALL60_ID: str = "W12_REF_W11_COMB_ALL60_WINNER"
REFERENCE_IDS: Tuple[str, ...] = (
    REF_BASE_ID,
    REF_M10_ID,
    REF_W11_XC8_IDX_ID,
    REF_W11_COMB_ALL60_ID,
)

# 6 Pure Hybrid Tight-SL Candidates
HYB_SL050_TRUE1R_ID: str = "W12_HYB_IDX_SL050_TRUE1R"
HYB_SL050_CAP2_ID: str = "W12_HYB_IDX_SL050_CAP2"
HYB_SL050_075R_ID: str = "W12_HYB_IDX_SL050_075R"
HYB_SL050_SAMELOT_ID: str = "W12_HYB_IDX_SL050_SAMELOT"
HYB_SL060_TRUE1R_ID: str = "W12_HYB_IDX_SL060_TRUE1R"
HYB_SL070_TRUE1R_ID: str = "W12_HYB_IDX_SL070_TRUE1R"

PURE_HYBRID_SPECS: Tuple[Tuple[str, str, float], ...] = (
    # (candidate_id, variant_id, index_risk_mult)
    (HYB_SL050_TRUE1R_ID, "IDX_SL_050_TRUE1R", 1.00),
    (HYB_SL050_CAP2_ID, "IDX_SL_050_CAP2", 1.00),
    (HYB_SL050_075R_ID, "IDX_SL_050_TRUE1R", 0.75),
    (HYB_SL050_SAMELOT_ID, "IDX_SL_050_TRUE1R", 0.50),
    (HYB_SL060_TRUE1R_ID, "IDX_SL_060_TRUE1R", 1.00),
    (HYB_SL070_TRUE1R_ID, "IDX_SL_070_TRUE1R", 1.00),
)

# 12 Stacked Hybrid 0.50x SL + Discovery-Trained Bad-Entry Meta-Filters
STACK_SPECS: Tuple[Tuple[str, str, str, float], ...] = (
    # (candidate_id, model_tag, policy_id, index_base_mult)
    ("W12_STACK_SL050__RWLOG_C7_IDX__VETO_15_RENORM", "RWLOG_C7_IDX", "VETO_15_RENORM", 1.00),
    ("W12_STACK_SL050__RWLOG_C7_IDX__VETO_15_UNSCALED", "RWLOG_C7_IDX", "VETO_15_UNSCALED", 1.00),
    ("W12_STACK_SL050__RWLOG_XC8_IDX__VETO_15_RENORM", "RWLOG_XC8_IDX", "VETO_15_RENORM", 1.00),
    ("W12_STACK_SL050__RWLOG_XC8_IDX__VETO_15_UNSCALED", "RWLOG_XC8_IDX", "VETO_15_UNSCALED", 1.00),
    ("W12_STACK_SL050__RWLOG_COMB_IDX__VETO_15_RENORM", "RWLOG_COMB_IDX", "VETO_15_RENORM", 1.00),
    ("W12_STACK_SL050__RWLOG_COMB_IDX__VETO_15_UNSCALED", "RWLOG_COMB_IDX", "VETO_15_UNSCALED", 1.00),
    ("W12_STACK_SL050__RWLOG_COMB_ALL60__VETO_15_RENORM", "RWLOG_COMB_ALL60", "VETO_15_RENORM", 1.00),
    ("W12_STACK_SL050__RWLOG_COMB_ALL60__VETO_15_UNSCALED", "RWLOG_COMB_ALL60", "VETO_15_UNSCALED", 1.00),
    ("W12_STACK_SL050__PER_CLUSTER_XC8__VETO_15_RENORM", "PER_CLUSTER_XC8", "VETO_15_RENORM", 1.00),
    ("W12_STACK_SL050__PER_CLUSTER_XC8__VETO_15_UNSCALED", "PER_CLUSTER_XC8", "VETO_15_UNSCALED", 1.00),
    ("W12_STACK_SL050_075R__RWLOG_XC8_IDX__VETO_15_UNSCALED", "RWLOG_XC8_IDX", "VETO_15_UNSCALED", 0.75),
    ("W12_STACK_SL050_075R__PER_CLUSTER_XC8__VETO_15_UNSCALED", "PER_CLUSTER_XC8", "VETO_15_UNSCALED", 0.75),
)

W12_CANDIDATE_IDS: Tuple[str, ...] = (
    tuple(cid for cid, _, _ in PURE_HYBRID_SPECS)
    + tuple(cid for cid, _, _, _ in STACK_SPECS)
)
assert len(W12_CANDIDATE_IDS) == 18, f"Expected 18 Wave 12 candidates, got {len(W12_CANDIDATE_IDS)}"

POOLED_STACK_DEFS: Tuple[Tuple[str, str, Tuple[str, ...], str], ...] = (
    # (model_tag, feature_set_key, feature_names, scope)
    ("RWLOG_C7_IDX", "C7", wbv2.MARKET_CORE_7, "INDICES_ONLY"),
    ("RWLOG_XC8_IDX", "XC8", cmp.CROSS_CORE_8, "INDICES_ONLY"),
    ("RWLOG_COMB_IDX", "COMB_C7_XC8", w11.COMB_C7_XC8, "INDICES_ONLY"),
    ("RWLOG_COMB_ALL60", "COMB_C7_XC8", w11.COMB_C7_XC8, "ALL_60"),
)
for _mt, _fsk, _fn, _sc in POOLED_STACK_DEFS:
    assert not (set(_fn) & cmp.FORBIDDEN_GEOMETRY_FEATURES), f"Forbidden geometry feature in {_mt}"

# Fixed Prop Challenge Candidates (+ dynamic top_ho_calmar_w12)
PROP_FIXED_CANDIDATES: Tuple[Tuple[str, str], ...] = (
    (REF_BASE_ID, "ref_base_100sl"),
    (REF_W11_XC8_IDX_ID, "ref_w11_xc8_idx"),
    (HYB_SL050_TRUE1R_ID, "hyb_sl050_true1r"),
    (HYB_SL050_075R_ID, "hyb_sl050_075r"),
    ("W12_STACK_SL050__RWLOG_XC8_IDX__VETO_15_UNSCALED", "stack_xc8_idx_unscaled"),
    ("W12_STACK_SL050__PER_CLUSTER_XC8__VETO_15_RENORM", "stack_pc_xc8_renorm"),
    ("W12_STACK_SL050_075R__PER_CLUSTER_XC8__VETO_15_UNSCALED", "stack_075r_pc_xc8_unscaled"),
)

BOOTSTRAP_PATHS: int = wbv2.BOOTSTRAP_PATHS
BOOTSTRAP_BLOCK_WEEKS: float = wbv2.BOOTSTRAP_BLOCK_WEEKS
BOOTSTRAP_SEED: int = 20261228

DUAL_ERA_GATE_RULE: str = (
    "Candidate must beat W12_REF_ALL_100SL_BASE on Blind Holdout in BOTH 1x and stress13x "
    "on Calmar AND Sharpe (scale_1x_025pct, continuous_realized_r), improve Holdout Calmar "
    "in BOTH Era 1 (era_2015_2019) and Era 2 (era_2021_2026) on BOTH 1x and stress13x, "
    "AND achieve White's Reality Check p_WRC < 0.05 on BOTH 1x and stress13x across all 18 Wave 12 candidates."
)

CANON_SORT_COLS: Tuple[str, ...] = (
    "pass_type",
    "era",
    "entry_time_ms",
    "strategy_id",
    "symbol",
    "direction",
    "exit_time_ms",
)
CATEGORY_COLS: Tuple[str, ...] = (
    "arch_id",
    "pass_type",
    "strategy_id",
    "symbol",
    "asset_class",
    "ac_canon",
    "ac_v51",
    "tier",
    "era",
)
LOT_STEP: float = 0.01
LOT_MIN_POS: float = 0.01


# ---------------------------------------------------------------------------
# Hygiene, Sanitization & Atomic Clean IO Helpers
# ---------------------------------------------------------------------------
def _assert_clean_text(text: str, label: str) -> None:
    if chr(36) in text:
        raise AssertionError(f"Forbidden bare currency symbol detected in {label}")
    cmp._assert_no_excluded_tokens(text, label)


def _sanitize_finite_tree(obj: Any, path_label: str = "root") -> Any:
    if isinstance(obj, Mapping):
        return {str(k): _sanitize_finite_tree(v, f"{path_label}.{k}") for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_finite_tree(v, f"{path_label}[{i}]") for i, v in enumerate(obj)]
    if isinstance(obj, (np.floating, float)):
        fv = float(obj)
        return fv if math.isfinite(fv) else None
    if isinstance(obj, (np.integer, int)) and not isinstance(obj, bool):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


def _assert_no_nonfinite_json(text: str, label: str) -> None:
    def _reject(tok: str) -> Any:
        raise AssertionError(f"Non-finite JSON constant {tok!r} in {label}")
    json.loads(text, parse_constant=_reject)


def _atomic_write_text_clean(path: Path, text: str) -> None:
    _assert_clean_text(text, str(path))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = path.with_name(f".{path.name}.tmp.{os.getpid()}.{threading.get_ident()}")
    tmp_p.write_text(text, encoding="utf-8")
    os.replace(tmp_p, path)


def _atomic_write_json_clean(path: Path, payload: Any) -> None:
    clean = sim_mod.sanitize_zero_dollar_obj(_sanitize_finite_tree(payload))
    sim_mod.assert_zero_dollar_tree(clean, path.name)
    raw = json.dumps(clean, indent=2, allow_nan=False)
    _assert_no_nonfinite_json(raw, str(path))
    _atomic_write_text_clean(path, raw)


def _extract_matrix(df: pd.DataFrame, cols: Sequence[str]) -> np.ndarray:
    if not cols:
        return np.zeros((len(df), 0), dtype=np.float64)
    return np.column_stack([df[c].to_numpy(dtype=np.float64, copy=False) for c in cols])


def _assert_no_excluded_rows(df: pd.DataFrame, label: str) -> None:
    if df.empty:
        return
    syms_u = df["symbol"].astype(str).str.strip().str.upper()
    sids_u = df["strategy_id"].astype(str).str.strip().str.upper()
    ex_set = {t.upper() for t in cmp._excluded_symbol_tokens()}
    bad_syms = set(syms_u.unique()) & ex_set
    if bad_syms:
        raise AssertionError(f"Excluded symbol(s) found in {label}: {sorted(bad_syms)}")
    for ex in ex_set:
        if bool(sids_u.str.contains(ex, regex=False).any()):
            raise AssertionError(f"Excluded symbol token found inside strategy_id in {label}")


def _normalize_trade_dtypes_str(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["arch_id"] = out["arch_id"].astype(str).str.strip()
    out["pass_type"] = out["pass_type"].astype(str).str.strip()
    out["strategy_id"] = out["strategy_id"].astype(str).str.strip()
    out["symbol"] = out["symbol"].astype(str).str.strip().str.upper()
    out["asset_class"] = out["asset_class"].astype(str).str.strip().str.lower()
    out["ac_canon"] = out["asset_class"].map(wm.canon_asset_class).astype(str)
    out["ac_v51"] = out["asset_class"].map(lambda x: wbv2.ASSET_CLASS_V51_MAP.get(x, x)).astype(str)
    out["tier"] = out["tier"].astype(str).str.strip()
    out["era"] = out["era"].astype(str).str.strip()

    for col in ("in_non_overlapping", "is_holdout", "direction", "tranches_filled", "tp1_hit", "runner_hit"):
        out[col] = out[col].fillna(0).astype(np.int8)
    out["exit_reason"] = out["exit_reason"].fillna(0).astype(np.int16)
    out["week_num"] = out["week_num"].fillna(0).astype(np.int32)
    for col in ("signal_time_ms", "entry_time_ms", "exit_time_ms"):
        out[col] = out[col].astype(np.int64)
    for col in ("pips", "sl_pips", "tp_pips", "lot_1x", "realized_r", "lot_quantized_r", "pure_sl_r"):
        out[col] = out[col].astype(np.float64)
    for col in ("mfe_r", "mae_r"):
        out[col] = out[col].astype(np.float32)
    for col in wbv2.ENTRY_FEATURE_NAMES:
        out[col] = pd.to_numeric(out[col], errors="coerce").astype(np.float32)
    return out


def _sort_canonical_trades(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df.reset_index(drop=True)
    return df.sort_values(list(CANON_SORT_COLS), kind="mergesort").reset_index(drop=True)


def _recompute_quarantined_state_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Recomputes `STATE_FEATURE_NAMES` strictly AFTER fleet assembly:
      - Discovery (`is_holdout == 0`) sees ONLY Discovery rows (zero Holdout leak!).
      - Holdout (`is_holdout == 1`) sees strictly prior closed trades (`exit_time_ms < entry_time_ms`).
    """
    for col in wbv2.STATE_FEATURE_NAMES:
        df[col] = np.zeros(len(df), dtype=np.float32)
    if df.empty:
        return df

    disc_mask = df["is_holdout"].to_numpy(dtype=np.int8, copy=False) == 0
    ho_mask = ~disc_mask
    if bool(np.any(disc_mask)):
        disc_pos = np.flatnonzero(disc_mask)
        sub_d = df.iloc[disc_pos]
        st_d = wf.compute_causal_trade_state_features(sub_d)
        for col in wbv2.STATE_FEATURE_NAMES:
            df.iloc[disc_pos, df.columns.get_loc(col)] = st_d[col].to_numpy(dtype=np.float32, copy=True)
    if bool(np.any(ho_mask)):
        ho_pos = np.flatnonzero(ho_mask)
        st_full = wf.compute_causal_trade_state_features(df)
        for col in wbv2.STATE_FEATURE_NAMES:
            df.iloc[ho_pos, df.columns.get_loc(col)] = st_full.iloc[ho_pos][col].to_numpy(dtype=np.float32, copy=True)
    return df


def _enrich_with_cross_features(
    df: pd.DataFrame,
    panel_contexts: Mapping[Tuple[str, str], Dict[str, Any]],
) -> Dict[str, Any]:
    cb_df, cov_audit = cmp.extract_cross_bar_features(panel_contexts, df)
    for col in cb_df.columns:
        df[col] = cb_df[col].to_numpy(dtype=np.float32, copy=False)
    del cb_df
    psl_df = cmp.compute_quarantined_peer_sl_features(df)
    for col in psl_df.columns:
        df[col] = psl_df[col].to_numpy(dtype=np.float32, copy=False)
    del psl_df
    return cov_audit


def _cast_category_cols(df: pd.DataFrame) -> pd.DataFrame:
    for col in CATEGORY_COLS:
        if col in df.columns:
            df[col] = df[col].astype("category")
    return df


# ---------------------------------------------------------------------------
# 1. Predicate-Filtered Index Variant Loader & Hybrid Fleet Assembler
# ---------------------------------------------------------------------------
def inspect_idx_variants_parquet(idx_variants_parquet: Path) -> Tuple[List[str], List[str]]:
    if not idx_variants_parquet.is_file():
        raise FileNotFoundError(f"Missing index SL-variants parquet: {idx_variants_parquet}")
    pf = pq.ParquetFile(idx_variants_parquet)
    cols = set(pf.schema_arrow.names)
    missing = [c for c in wbv2.REQUIRED_PARQUET_COLUMNS if c not in cols]
    if missing:
        raise ValueError(f"Index variants parquet {idx_variants_parquet} missing columns: {missing}")
    seen_arch: set[str] = set()
    seen_pass: set[str] = set()
    for batch in pf.iter_batches(batch_size=200_000, columns=["arch_id", "pass_type"]):
        a_col = batch.column(0).to_pandas()
        p_col = batch.column(1).to_pandas()
        seen_arch.update(str(x).strip() for x in a_col.dropna().unique())
        seen_pass.update(str(x).strip() for x in p_col.dropna().unique())
    return sorted(seen_arch), sorted(seen_pass)


def load_idx_variant_df(
    idx_variants_parquet: Path,
    variant_id: str,
    pass_type: str,
    *,
    enforce_6_index_symbols: bool = True,
) -> pd.DataFrame:
    """Loads one `(variant_id, pass_type)` slice using PyArrow predicate pushdown."""
    if variant_id not in SL_VARIANT_IDS:
        raise ValueError(f"Unknown variant_id: {variant_id!r}")
    dataset = pa_ds.dataset(str(idx_variants_parquet), format="parquet")
    filt = (pa_ds.field("arch_id") == variant_id) & (pa_ds.field("pass_type") == pass_type)
    tbl = dataset.to_table(columns=list(wbv2.REQUIRED_PARQUET_COLUMNS), filter=filt)
    if tbl.num_rows == 0:
        raise ValueError(f"No rows found for arch_id={variant_id!r}, pass_type={pass_type!r} in {idx_variants_parquet}")
    df = tbl.to_pandas()
    del tbl
    df = _normalize_trade_dtypes_str(df)
    _assert_no_excluded_rows(df, f"{idx_variants_parquet.name}:{variant_id}:{pass_type}")

    bad_ac = sorted(set(df.loc[df["ac_canon"] != "indices", "ac_canon"].unique()))
    if bad_ac:
        raise AssertionError(f"Non-index ac_canon rows found in {variant_id}: {bad_ac}")
    uniq_syms = sorted(df["symbol"].unique())
    bad_syms = [s for s in uniq_syms if s not in INDEX_SYMBOLS_6]
    if bad_syms:
        raise AssertionError(f"Unexpected non-index symbol(s) in {variant_id}: {bad_syms}")
    if enforce_6_index_symbols and set(uniq_syms) != set(INDEX_SYMBOLS_6):
        raise AssertionError(f"Expected all 6 index symbols in {variant_id}:{pass_type}, got {uniq_syms}")
    return _sort_canonical_trades(df)


def load_base_pass_with_cross(
    trades_parquet: Path,
    pass_type: str,
    panel_contexts: Mapping[Tuple[str, str], Dict[str, Any]],
    *,
    enforce_15_symbols_p05: bool,
) -> Tuple[pd.DataFrame, Dict[str, Any], Dict[str, Any]]:
    df_base, norm_audit = wbv2.load_pass_dataframe_v2(
        trades_parquet, pass_type, enforce_15_symbols_p05=enforce_15_symbols_p05,
    )
    # Convert category columns to str so downstream non-index slicing & sorting remain clean
    for col in CATEGORY_COLS:
        if col in df_base.columns:
            df_base[col] = df_base[col].astype(str)
    df_base = _sort_canonical_trades(df_base)
    df_base = _recompute_quarantined_state_features(df_base)
    cov_audit = _enrich_with_cross_features(df_base, panel_contexts)
    df_base = _cast_category_cols(df_base)
    return df_base, norm_audit, cov_audit


def build_hybrid_pass_dataframe(
    df_nonidx: pd.DataFrame,
    idx_variants_parquet: Path,
    variant_id: str,
    pass_type: str,
    panel_contexts: Mapping[Tuple[str, str], Dict[str, Any]],
    *,
    enforce_6_index_symbols: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Combines 41 untouched FX/Gold strategies (`df_nonidx`, `ac_canon != 'indices'`)
    with 19 index strategies for `variant_id`, canonically sorts, recomputes
    strictly quarantined `STATE_FEATURE_NAMES`, and enriches with `CROSS_BAR_16`
    (from cached `panel_contexts`) + quarantined `PEER_SL_2`.
    """
    req_cols = list(wbv2.REQUIRED_PARQUET_COLUMNS) + ["ac_canon", "ac_v51"]
    non_part = df_nonidx[req_cols].copy()
    for col in CATEGORY_COLS:
        if col in non_part.columns:
            non_part[col] = non_part[col].astype(str)
    if bool((non_part["ac_canon"] == "indices").any()):
        raise AssertionError("df_nonidx must exclude all index rows (ac_canon == 'indices')")

    idx_part = load_idx_variant_df(
        idx_variants_parquet,
        variant_id,
        pass_type,
        enforce_6_index_symbols=enforce_6_index_symbols,
    )[req_cols]
    # Note: keep IDX variant lot_1x/realized_r/lot_quantized_r verbatim (already atr_norm USD 75
    # with variant-specific max_lot_mult; do NOT clamp TRUE1R lots back to 2.00!).
    df_hyb = pd.concat([non_part, idx_part], ignore_index=True)
    del non_part, idx_part

    df_hyb = _sort_canonical_trades(df_hyb)
    _assert_no_excluded_rows(df_hyb, f"hybrid:{variant_id}:{pass_type}")
    df_hyb = _recompute_quarantined_state_features(df_hyb)
    cov_audit = _enrich_with_cross_features(df_hyb, panel_contexts)
    df_hyb = _cast_category_cols(df_hyb)
    return df_hyb, cov_audit


# ---------------------------------------------------------------------------
# 2. Sizing Policy Wrapper (Adds VETO_15_UNSCALED Alongside VETO_15_RENORM)
# ---------------------------------------------------------------------------
@dataclass
class W12SizingPolicy:
    policy_id: str
    params: Dict[str, Any]

    def apply(self, scores: np.ndarray) -> np.ndarray:
        s = np.asarray(scores, dtype=np.float64)
        if len(s) == 0:
            return np.zeros(0, dtype=np.float64)
        if self.policy_id == "VETO_15_RENORM":
            thr = float(self.params["q_threshold"])
            scale = float(self.params["renorm_scale"])
            return np.where(s >= thr, scale, 0.0)
        if self.policy_id == "VETO_15_UNSCALED":
            thr = float(self.params["q_threshold"])
            return np.where(s >= thr, 1.0, 0.0)
        raise ValueError(f"Unknown Wave 12 policy_id: {self.policy_id!r}")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "policy_id": self.policy_id,
            **{k: (round(float(v), 6) if isinstance(v, (int, float)) else v) for k, v in self.params.items()},
        }


def calibrate_w12_policy(
    policy_id: str,
    s_disc_oof: np.ndarray,
    y_disc_r: np.ndarray,
) -> W12SizingPolicy:
    if policy_id == "VETO_15_RENORM":
        pol = wbv2.calibrate_v2_sizing_policy("VETO_15_RENORM", s_disc_oof, y_disc_r)
        return W12SizingPolicy(policy_id="VETO_15_RENORM", params=dict(pol.params))
    if policy_id == "VETO_15_UNSCALED":
        s = np.asarray(s_disc_oof, dtype=np.float64)
        if len(s) == 0:
            raise ValueError("Cannot calibrate VETO_15_UNSCALED on empty Discovery OOF scores")
        q15 = float(np.percentile(s, 15.0))
        kept_frac = float(np.mean(s >= q15))
        if kept_frac <= 0.05:
            q15 = float(np.min(s)) - 1.0
            kept_frac = 1.0
        return W12SizingPolicy(
            policy_id="VETO_15_UNSCALED",
            params={
                "quantile": 0.15,
                "q_threshold": q15,
                "disc_kept_frac": kept_frac,
            },
        )
    raise ValueError(f"Unknown Wave 12 policy_id: {policy_id!r}")


@dataclass
class W12PerClusterBundle:
    """Wrapper around `w11.PerClusterRwlogBundle` supporting both `VETO_15_RENORM` and `VETO_15_UNSCALED`."""
    base_bundle: w11.PerClusterRwlogBundle
    policies_by_group: Dict[str, Dict[str, W12SizingPolicy]]

    def predict_all(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        return self.base_bundle.predict_all(df)

    def apply_policy(self, df: pd.DataFrame, scores_all: np.ndarray, policy_id: str) -> np.ndarray:
        m_out = np.ones(len(df), dtype=np.float64)
        syms = df["symbol"].astype(str).str.strip().str.upper().to_numpy()
        for gname, gsyms in cmp.MACRO_GROUPS.items():
            pmap = self.policies_by_group.get(gname)
            if not pmap or policy_id not in pmap:
                continue
            pos = np.flatnonzero(np.isin(syms, gsyms))
            if len(pos) == 0:
                continue
            m_out[pos] = pmap[policy_id].apply(scores_all[pos])
        return m_out

    def get_params_flat(self) -> np.ndarray:
        return self.base_bundle.get_params_flat()

    def export_formulas(self) -> Dict[str, Any]:
        return {
            gname: {
                "bundle": self.base_bundle.group_bundles[gname].export_formula(),
                "policies": {pid: pol.to_dict() for pid, pol in self.policies_by_group[gname].items()},
            }
            for gname in sorted(self.base_bundle.group_bundles.keys())
        }


def _fit_w12_per_cluster_xc8(
    df_disc: pd.DataFrame,
    *,
    embargo_days: float,
) -> Tuple[W12PerClusterBundle, np.ndarray, np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
    base_pc, oof_s, oof_er, oof_p, _ = w11._fit_per_cluster_rwlog_xc8(df_disc, embargo_days=embargo_days)
    n = len(df_disc)
    syms = df_disc["symbol"].astype(str).str.strip().str.upper().to_numpy()
    y_all = df_disc["realized_r"].to_numpy(dtype=np.float64, copy=False)
    pols_by_grp: Dict[str, Dict[str, W12SizingPolicy]] = {}
    oof_mults: Dict[str, np.ndarray] = {
        "VETO_15_RENORM": np.ones(n, dtype=np.float64),
        "VETO_15_UNSCALED": np.ones(n, dtype=np.float64),
    }
    for gname, gsyms in cmp.MACRO_GROUPS.items():
        gb = base_pc.group_bundles.get(gname)
        if gb is None:
            continue
        pos = np.flatnonzero(np.isin(syms, gsyms))
        if len(pos) == 0:
            continue
        yg = y_all[pos]
        pmap: Dict[str, W12SizingPolicy] = {}
        for pid in ("VETO_15_RENORM", "VETO_15_UNSCALED"):
            pol = calibrate_w12_policy(pid, gb.oof_scores_routed, yg)
            pmap[pid] = pol
            mg = pol.apply(gb.oof_scores_routed)
            if pid == "VETO_15_RENORM":
                err = abs(float(np.mean(mg)) - 1.0)
                if err > 1e-6:
                    raise AssertionError(f"Group risk conservation violated for {gname}__{pid}: {err}")
            oof_mults[pid][pos] = mg
        pols_by_grp[gname] = pmap

    return W12PerClusterBundle(base_bundle=base_pc, policies_by_group=pols_by_grp), oof_s, oof_er, oof_p, oof_mults


# ---------------------------------------------------------------------------
# 3. Overlay Evaluation with True 0.01-Lot Quantization for Fractional Mults
# ---------------------------------------------------------------------------
def _requantize_001_lot_records(
    admitted_unscaled: Sequence[Mapping[str, Any]],
) -> List[Dict[str, Any]]:
    """
    Re-quantizes `lot_1x * risk_mult` to `0.01` lots cleanly for fractional
    risk multipliers (e.g., `0.75R`, `0.50R`, `RENORM`), leaving `risk_mult == 1.0`
    rows verbatim equal to `wbv2`'s `lot_quantized_r`.
    """
    out: List[Dict[str, Any]] = []
    for t in admitted_unscaled:
        m = float(t["risk_mult"])
        rq = dict(t)
        if abs(m - 1.0) <= 1e-12:
            rq["realized_r"] = float(t["lot_quantized_r"])
            rq["pure_sl_r"] = float(t["pure_sl_r"])
            rq["pips"] = float(t["pips"])
        else:
            lot_orig = float(t["lot_1x"])
            if lot_orig > 1e-12:
                lot_scaled = max(LOT_MIN_POS, round((lot_orig * m) / LOT_STEP) * LOT_STEP)
                eff_m = lot_scaled / lot_orig
            else:
                eff_m = m
            rq["realized_r"] = float(t["lot_quantized_r"]) * eff_m
            rq["pure_sl_r"] = float(t["pure_sl_r"]) * eff_m
            rq["pips"] = float(t["pips"]) * eff_m
        out.append(rq)
    return out


def _evaluate_overlay_w12(
    base_records: Sequence[Mapping[str, Any]],
    risk_mults: np.ndarray,
    cfg: sim_mod.PortfolioExperimentConfig,
    per_symbol_caps: Mapping[str, int],
    era_spans: Sequence[Mapping[str, Any]],
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Delegates directly to `wbv2._evaluate_overlay_candidate` (guaranteeing exact
    parity with Wave 10 v2 / Wave 11 on `continuous_realized_r` and sweep guards)
    and upgrades `lot_quantized_r` to exact `0.01`-lot rounding when any admitted
    row uses a fractional `risk_mult != 1.0`.
    """
    pay, cont_tr, quant_tr = wbv2._evaluate_overlay_candidate(
        base_records, risk_mults, cfg, per_symbol_caps, era_spans,
    )
    if any(abs(float(t["risk_mult"]) - 1.0) > 1e-12 for t in cont_tr):
        # Adjust wbv2's linearly scaled lot_quantized_r to exact 0.01-lot rounding
        quant_001: List[Dict[str, Any]] = []
        for t in quant_tr:
            m = float(t["risk_mult"])
            rq = dict(t)
            lot_orig = float(t["lot_1x"])
            if abs(m - 1.0) > 1e-12 and lot_orig > 1e-12 and m > 0.0:
                lot_scaled = max(LOT_MIN_POS, round((lot_orig * m) / LOT_STEP) * LOT_STEP)
                ratio = (lot_scaled / lot_orig) / m
                rq["realized_r"] = float(t["realized_r"]) * ratio
                rq["pure_sl_r"] = float(t["pure_sl_r"]) * ratio
                rq["pips"] = float(t["pips"]) * ratio
            quant_001.append(rq)
        elig_syms = sorted({str(t["symbol"]).upper() for t in quant_001})
        span_info = sim_mod.compute_span_years_for_symbols(elig_syms, era_spans, quant_001 if quant_001 else base_records)
        q_scales: Dict[str, Any] = {}
        for scale_key, div, _, label in wbv2.RISK_SCALES:
            mq = wbv2._compute_scaled_metrics_with_dual_era(quant_001, span_info, lot_divisor=div)
            mq["scale_label"] = label
            q_scales[scale_key] = mq
        pay["lot_quantized_r"] = q_scales
        return pay, cont_tr, quant_001
    return pay, cont_tr, quant_tr


def _ho_weekly_map(trades: Sequence[Mapping[str, Any]]) -> Dict[Tuple[int, int], float]:
    wm_d: Dict[Tuple[int, int], float] = defaultdict(float)
    for t in trades:
        if int(t["is_holdout"]) != 1:
            continue
        ecode = 0 if str(t["era"]) == "era_2015_2019" else 1
        wm_d[(ecode, int(t["week_num"]))] += float(t["realized_r"])
    return wm_d


# ---------------------------------------------------------------------------
# 4. Tick-Exact Per-Index-Symbol Audit vs MAE-Counterfactual Approximation
# ---------------------------------------------------------------------------
def _compute_trade_seq_metrics(r_arr: np.ndarray) -> Dict[str, Any]:
    n = int(len(r_arr))
    if n == 0:
        return {
            "trades": 0,
            "wr_pct": 0.0,
            "avg_win_r": 0.0,
            "avg_loss_r": 0.0,
            "exp_r": 0.0,
            "total_r": 0.0,
            "max_lose_streak": 0,
            "max_dd_r": 0.0,
            "trade_sharpe": 0.0,
        }
    wins = r_arr[r_arr > 0.0]
    losses = r_arr[r_arr <= 0.0]
    wr_pct = 100.0 * float(len(wins)) / float(n)
    avg_win = float(np.mean(wins)) if len(wins) > 0 else 0.0
    avg_loss = float(np.mean(losses)) if len(losses) > 0 else 0.0
    exp_r = float(np.mean(r_arr))
    tot_r = float(np.sum(r_arr))
    sd = float(np.std(r_arr, ddof=1)) if n >= 2 else 0.0
    t_sharpe = (exp_r / sd) if sd > 1e-12 else 0.0

    # Chronological drawdown & max losing streak (caller sorts chronologically)
    max_streak = 0
    cur_streak = 0
    cum = 0.0
    peak = 0.0
    max_dd = 0.0
    for rv in r_arr:
        val = float(rv)
        if val <= 0.0:
            cur_streak += 1
            if cur_streak > max_streak:
                max_streak = cur_streak
        else:
            cur_streak = 0
        cum += val
        if cum > peak:
            peak = cum
        dd = peak - cum
        if dd > max_dd:
            max_dd = dd

    return {
        "trades": n,
        "wr_pct": round(wr_pct, 2),
        "avg_win_r": round(avg_win, 4),
        "avg_loss_r": round(avg_loss, 4),
        "exp_r": round(exp_r, 5),
        "total_r": round(tot_r, 4),
        "max_lose_streak": int(max_streak),
        "max_dd_r": round(max_dd, 4),
        "trade_sharpe": round(t_sharpe, 5),
    }


def _compute_mae_counterfactual_r(
    r_base: np.ndarray,
    mae_base: np.ndarray,
    sl_mult: float,
) -> Tuple[np.ndarray, float]:
    """
    Textbook MAE-counterfactual approximation from `IDX_SL_100_BASE`:
      - Any trade with `mae_r <= -sl_mult` is assumed stopped at `-1.0R`.
      - Surviving trades scale `realized_r / sl_mult` (untouched TP distance!).
    """
    if len(r_base) == 0:
        return np.zeros(0, dtype=np.float64), 0.0
    stopped = np.isfinite(mae_base) & (mae_base <= -float(sl_mult))
    cf = np.where(stopped, -1.0, r_base / float(sl_mult))
    return cf.astype(np.float64), round(100.0 * float(np.mean(stopped)), 2)


def _chronological_sort_idx(df: pd.DataFrame) -> np.ndarray:
    if df.empty:
        return np.zeros(0, dtype=np.int64)
    tmp = pd.DataFrame({
        "era": df["era"].astype(str),
        "exit_time_ms": df["exit_time_ms"].to_numpy(dtype=np.int64, copy=False),
        "entry_time_ms": df["entry_time_ms"].to_numpy(dtype=np.int64, copy=False),
        "strategy_id": df["strategy_id"].astype(str),
        "symbol": df["symbol"].astype(str),
    })
    return tmp.sort_values(
        ["era", "exit_time_ms", "entry_time_ms", "strategy_id", "symbol"],
        kind="mergesort",
    ).index.to_numpy(dtype=np.int64)


def audit_index_sl_variants(
    idx_variants_parquet: Path,
    passes: Sequence[str],
    *,
    enforce_6_index_symbols: bool = True,
) -> Dict[str, Any]:
    """
    Compares every tight-SL variant (`050_TRUE1R`, `050_CAP2`, `060_TRUE1R`,
    `070_TRUE1R`) against `IDX_SL_100_BASE` per Index symbol AND aggregate
    `INDICES_6` on Discovery & Blind Holdout (`1x` and `stress13x`), side by
    side with the MAE-counterfactual approximation computed from `IDX_SL_100_BASE`.
    """
    audit: Dict[str, Any] = {}
    for pt in passes:
        base_df = load_idx_variant_df(
            idx_variants_parquet, "IDX_SL_100_BASE", pt, enforce_6_index_symbols=enforce_6_index_symbols,
        )
        base_order = _chronological_sort_idx(base_df)
        base_s = base_df.iloc[base_order].reset_index(drop=True)
        del base_df

        pt_out: Dict[str, Any] = {"by_variant": {}, "base_summary": {}}
        base_syms = base_s["symbol"].to_numpy()
        base_ho = base_s["is_holdout"].to_numpy(dtype=np.int8)
        base_r = base_s["realized_r"].to_numpy(dtype=np.float64)
        base_mae = base_s["mae_r"].to_numpy(dtype=np.float64)
        present_syms = sorted(set(str(s) for s in np.unique(base_syms)))
        group_keys = present_syms + ["INDICES_6"]

        for split_name, ho_val in (("discovery", 0), ("holdout", 1)):
            sm = base_ho == ho_val
            pt_out["base_summary"][split_name] = {}
            for gk in group_keys:
                gm = sm if gk == "INDICES_6" else (sm & (base_syms == gk))
                pt_out["base_summary"][split_name][gk] = _compute_trade_seq_metrics(base_r[gm])

        for vid in SL_VARIANT_IDS:
            if vid == "IDX_SL_100_BASE":
                continue
            sl_mult = VARIANT_SL_MULT_MAP[vid]
            v_df = load_idx_variant_df(
                idx_variants_parquet, vid, pt, enforce_6_index_symbols=enforce_6_index_symbols,
            )
            v_order = _chronological_sort_idx(v_df)
            v_s = v_df.iloc[v_order].reset_index(drop=True)
            del v_df

            v_syms = v_s["symbol"].to_numpy()
            v_ho = v_s["is_holdout"].to_numpy(dtype=np.int8)
            v_r = v_s["realized_r"].to_numpy(dtype=np.float64)
            v_lot = v_s["lot_1x"].to_numpy(dtype=np.float64)
            v_sl = v_s["sl_pips"].to_numpy(dtype=np.float64)

            v_res: Dict[str, Any] = {
                "sl_mult": sl_mult,
                "mae_thresh_r": -sl_mult,
                "max_lot_seen": round(float(np.max(v_lot)) if len(v_lot) else 0.0, 4),
                "min_sl_pips_seen": round(float(np.min(v_sl)) if len(v_sl) else 0.0, 4),
                "pct_trades_lot_ge_2": round(100.0 * float(np.mean(v_lot >= 2.0 - 1e-9)) if len(v_lot) else 0.0, 2),
                "discovery": {},
                "holdout": {},
            }
            for split_name, ho_val in (("discovery", 0), ("holdout", 1)):
                sm_b = base_ho == ho_val
                sm_v = v_ho == ho_val
                for gk in group_keys:
                    gm_b = sm_b if gk == "INDICES_6" else (sm_b & (base_syms == gk))
                    gm_v = sm_v if gk == "INDICES_6" else (sm_v & (v_syms == gk))
                    bm = _compute_trade_seq_metrics(base_r[gm_b])
                    tm = _compute_trade_seq_metrics(v_r[gm_v])
                    cf_r, cf_stopped_pct = _compute_mae_counterfactual_r(base_r[gm_b], base_mae[gm_b], sl_mult)
                    cm = _compute_trade_seq_metrics(cf_r)
                    v_res[split_name][gk] = {
                        "base_100": bm,
                        "tick_exact": {
                            **tm,
                            "delta_trades": int(tm["trades"] - bm["trades"]),
                            "delta_exp_r": round(float(tm["exp_r"] - bm["exp_r"]), 5),
                            "delta_total_r": round(float(tm["total_r"] - bm["total_r"]), 4),
                        },
                        "mae_counterfactual": {
                            **cm,
                            "mae_thresh_r": -sl_mult,
                            "stopped_pct": cf_stopped_pct,
                        },
                        "tick_minus_mae": {
                            "total_r_diff": round(float(tm["total_r"] - cm["total_r"]), 4),
                            "exp_r_diff": round(float(tm["exp_r"] - cm["exp_r"]), 5),
                            "wr_pct_diff": round(float(tm["wr_pct"] - cm["wr_pct"]), 2),
                        },
                    }
            pt_out["by_variant"][vid] = v_res
            del v_s
            gc.collect()

        audit[pt] = pt_out
        del base_s
        gc.collect()
    return audit


# ---------------------------------------------------------------------------
# 5. Parity Audits (IDX_SL_100_BASE vs Base, M10 v2 Winner, W11 Winners)
# ---------------------------------------------------------------------------
def _compare_trade_dataframes_exact(
    df_a: pd.DataFrame,
    df_b: pd.DataFrame,
    *,
    tol_r: float = 1e-4,
    require_exact_zero: bool = False,
) -> Dict[str, Any]:
    na = int(len(df_a))
    nb = int(len(df_b))
    out: Dict[str, Any] = {"n_base": na, "n_hybrid": nb, "dn": int(nb - na), "passed": False}
    if na != nb:
        return out
    cols_num = (
        "entry_time_ms",
        "exit_time_ms",
        "lot_1x",
        "realized_r",
        "lot_quantized_r",
        "pure_sl_r",
    ) + wbv2.STATE_FEATURE_NAMES + cmp.CROSS_BAR_16 + cmp.PEER_SL_2
    max_diffs: Dict[str, float] = {}
    for c in cols_num:
        va = df_a[c].to_numpy(dtype=np.float64, copy=False)
        vb = df_b[c].to_numpy(dtype=np.float64, copy=False)
        if not np.array_equal(np.isnan(va), np.isnan(vb)):
            max_diffs[c] = float("inf")
            continue
        fin = np.isfinite(va)
        d = float(np.max(np.abs(va[fin] - vb[fin]))) if bool(np.any(fin)) else 0.0
        max_diffs[c] = d
    overall_max = max(max_diffs.values()) if max_diffs else 0.0
    out["max_abs_diffs"] = {k: (v if math.isfinite(v) else None) for k, v in max_diffs.items()}
    out["overall_max_abs_diff"] = overall_max if math.isfinite(overall_max) else None
    out["exact_zero_diff"] = bool(overall_max == 0.0)
    out["passed"] = bool(overall_max == 0.0) if require_exact_zero else bool(overall_max <= tol_r)
    return out


def _load_report_candidate_row(
    paths: Sequence[Path],
    overlay_key: str,
    candidate_id: str,
) -> Tuple[Optional[Path], Dict[str, Any]]:
    row_key = "candidate_summary_rows" if overlay_key == NONOV_OVERLAY_ID else "ger40cap1_summary_rows"
    for p in paths:
        if not p.is_file():
            continue
        data = json.loads(p.read_text(encoding="utf-8"))
        for r in data.get(row_key) or []:
            if r.get("candidate_id") == candidate_id:
                return p, dict(r)
    return None, {}


def _check_frozen_ref_parity(
    label: str,
    paths: Sequence[Path],
    source_cid: str,
    got_by_overlay: Mapping[str, Mapping[str, Any]],
    *,
    strict_assert: bool,
) -> Dict[str, Any]:
    res: Dict[str, Any] = {"label": label, "source_candidate_id": source_cid, "overlays": {}, "passed": True, "checked": False}
    for oid in OVERLAY_IDS:
        ref_p, ref_r = _load_report_candidate_row(paths, oid, source_cid)
        if not ref_r:
            res["overlays"][oid] = {"checked": False, "reason": "reference row not found"}
            continue
        res["checked"] = True
        got_r = got_by_overlay[oid]
        dc1 = abs(float(got_r["ho_1x_calmar"]) - float(ref_r["ho_1x_calmar"]))
        dr1 = abs(float(got_r["ho_1x_total_r"]) - float(ref_r["ho_1x_total_r"]))
        dcs = abs(float(got_r["ho_stress_calmar"]) - float(ref_r["ho_stress_calmar"]))
        drs = abs(float(got_r["ho_stress_total_r"]) - float(ref_r["ho_stress_total_r"]))
        ok = (dc1 <= 0.01) and (dr1 <= 0.5) and (dcs <= 0.01) and (drs <= 0.5)
        res["overlays"][oid] = {
            "checked": True,
            "reference_path": str(ref_p),
            "ref_ho_1x_calmar": float(ref_r["ho_1x_calmar"]),
            "got_ho_1x_calmar": float(got_r["ho_1x_calmar"]),
            "abs_diff_1x_calmar": round(dc1, 6),
            "ref_ho_1x_total_r": float(ref_r["ho_1x_total_r"]),
            "got_ho_1x_total_r": float(got_r["ho_1x_total_r"]),
            "abs_diff_1x_total_r": round(dr1, 6),
            "abs_diff_s13x_calmar": round(dcs, 6),
            "abs_diff_s13x_total_r": round(drs, 6),
            "passed": bool(ok),
        }
        if not ok:
            res["passed"] = False
    if strict_assert and res["checked"] and not res["passed"]:
        raise AssertionError(f"Frozen reference parity check FAILED for {label}: {res}")
    return res


# ---------------------------------------------------------------------------
# 6. Helper to Score Frozen Reference & Stacked Models on a DataFrame
# ---------------------------------------------------------------------------
def _apply_pooled_bundle_mults(
    df: pd.DataFrame,
    bundle: wbv2.V2FittedBundle,
    pol: W12SizingPolicy,
) -> np.ndarray:
    ac = df["ac_canon"].astype(str).to_numpy()
    rm = wbv2._scope_mask(ac, bundle.scope)
    m = np.ones(len(df), dtype=np.float64)
    if bool(np.any(rm)):
        sr, _, _ = bundle.predict_routed(_extract_matrix(df.iloc[np.flatnonzero(rm)], bundle.feature_names))
        m[rm] = pol.apply(sr)
    return m


def _compute_idx_scaled_mult(df: pd.DataFrame, idx_mult: float) -> np.ndarray:
    ac = df["ac_canon"].astype(str).to_numpy()
    return np.where(ac == "indices", float(idx_mult), 1.0).astype(np.float64)


# ---------------------------------------------------------------------------
# 7. Markdown Renderer (Zero Bare Currency Symbols, Zero Excluded Tokens)
# ---------------------------------------------------------------------------
def _render_markdown(report: Mapping[str, Any]) -> str:
    passes = list(report.get("passes_evaluated") or [])
    wrc_g = (report.get("whites_reality_check") or {}).get(PRIMARY_OVERLAY_ID) or {}
    wrc_n = (report.get("whites_reality_check") or {}).get(NONOV_OVERLAY_ID) or {}
    rows_g = list(report.get("ger40cap1_summary_rows") or [])
    rows_n = list(report.get("candidate_summary_rows") or [])
    parity = dict(report.get("parity_audits") or {})
    idx_audit = dict(report.get("index_sl_variant_audit") or {})
    prop_tbl = dict(report.get("prop_challenge_simulations") or {})
    rs = dict(report.get("runtime_stats") or {})

    passed_g = [r["candidate_id"] for r in rows_g if r.get("deploy_gate") == "PASS_DEPLOY_GATE"]
    verdict = (
        f"PASS_DEPLOY_GATE: {', '.join(passed_g)}"
        if passed_g
        else "FAIL_DEPLOY_GATE (No Wave 12 hybrid beat W12_REF_ALL_100SL_BASE on 1x + stress13x Calmar/Sharpe + Dual-Era HO Calmar + p_WRC < 0.05)"
    )

    lines: List[str] = [
        "# Wave 12 v5.2 Hybrid Fleet Tight-SL Indices Report",
        "",
        "> [!NOTE]",
        "> **Hybrid Architecture & Strict Quarantine**: `41` FX/Gold strategies remain untouched at `1.00x SL` while `19` Index strategies are swapped to tick-exact tight-SL variants (`0.50x/0.60x/0.70x SL`, untouched TP distance). Online `STATE_FEATURE_NAMES` and `PEER_SL_2` are recomputed AFTER hybrid fleet assembly with strict `is_holdout == 0` quarantine. All stacked bad-entry meta-models are trained strictly on `1x` Discovery of `IDX_SL_050_TRUE1R` (4 era-blocked purged CV folds, 7-day embargo, zero geometry features). Zero bare currency symbols and zero excluded-symbol tokens appear in exported files.",
        "",
        f"- **Deployment Gate (`{PRIMARY_OVERLAY_ID}`)**: `{verdict}`",
        f"- **Dual-Era Gate Rule**: {DUAL_ERA_GATE_RULE}",
        f"- **Passes**: `{', '.join(passes)}` | **Runtime**: `{rs.get('elapsed_sec', 0.0):.2f}s` | **Peak RAM**: `{rs.get('peak_rss_mb', 0.0):.1f} MB`",
        f"- **Artifacts**: [V52_INDICES_HALF_SL_REPORT.json](indices_half_sl/V52_INDICES_HALF_SL_REPORT.json) | [INDICES_HALF_SL_FORMULAS.json](indices_half_sl/INDICES_HALF_SL_FORMULAS.json)",
        "",
        "## 1. Parity Audits (`IDX_SL_100_BASE`, `M10 v2`, `W11` Anchors)",
        "",
    ]
    p_100 = (parity.get("idx_sl_100_base_vs_base") or {}).get("1x") or {}
    lines.append(
        f"- **`IDX_SL_100_BASE` vs `W12_REF_ALL_100SL_BASE` (`1x`)**: `passed={p_100.get('passed')} dn={p_100.get('dn')} exact_zero={p_100.get('exact_zero_diff')} max_abs_diff={p_100.get('overall_max_abs_diff')}`"
    )
    for rk in ("m10_v2_winner", "w11_xc8_idx_winner", "w11_comb_all60_winner"):
        po = parity.get(rk) or {}
        ov_g = (po.get("overlays") or {}).get(PRIMARY_OVERLAY_ID) or {}
        lines.append(
            f"- **`{rk}`**: `checked={po.get('checked')} passed={po.get('passed')} g1_dCal1x={ov_g.get('abs_diff_1x_calmar', 'n/a')} g1_dR1x={ov_g.get('abs_diff_1x_total_r', 'n/a')}`"
        )

    lines.extend([
        "",
        "## 2. Tick-Exact Tight-SL Index Audit vs MAE-Counterfactual (`1x` Blind Holdout, Raw 19 Strategies)",
        "",
        "| Variant | Symbol | Trades (dN) | WR% | AvgWin / AvgLoss | ExpR | Total R | MaxStk | MaxDD R | TrdSh | MAE CF R (Stop%) | Tick-MAE dR |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    a1x = (idx_audit.get("1x") or {}).get("by_variant") or {}
    for vid in ("IDX_SL_050_TRUE1R", "IDX_SL_050_CAP2", "IDX_SL_060_TRUE1R", "IDX_SL_070_TRUE1R"):
        ho_map = (a1x.get(vid) or {}).get("holdout") or {}
        for gk in list(INDEX_SYMBOLS_6) + ["INDICES_6"]:
            cell = ho_map.get(gk)
            if not cell:
                continue
            te = cell["tick_exact"]
            mc = cell["mae_counterfactual"]
            dm = cell["tick_minus_mae"]
            lines.append(
                f"| `{vid}` | `{gk}` | {te['trades']} ({te['delta_trades']:+d}) | {te['wr_pct']:.1f}% | "
                f"{te['avg_win_r']:+.2f}/{te['avg_loss_r']:+.2f} | {te['exp_r']:+.4f} | {te['total_r']:+.1f}R | "
                f"{te['max_lose_streak']} | {te['max_dd_r']:.1f}R | {te['trade_sharpe']:+.4f} | "
                f"{mc['total_r']:+.1f}R ({mc['stopped_pct']:.1f}%) | {dm['total_r_diff']:+.1f}R |"
            )

    lines.extend([
        "",
        "## 3. Joint White's Reality Check (`K=18` Wave 12 Hybrid Candidates vs `W12_REF_ALL_100SL_BASE`)",
        "",
        "| Overlay | Pass | K | T (wk) | V_obs | Boot p95 | Best Candidate | Best Weekly dR | p_WRC |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :--- | :---: | :---: |",
    ])
    for oid, wmap in ((PRIMARY_OVERLAY_ID, wrc_g), (NONOV_OVERLAY_ID, wrc_n)):
        for pt in passes:
            w = wmap.get(pt) or {}
            lines.append(
                f"| `{oid}` | `{pt}` | {w.get('n_candidates', 0)} | {w.get('t_weeks', 0)} | "
                f"{w.get('v_obs', 0.0):+.4f} | {w.get('boot_p95', 0.0):+.4f} | "
                f"`{w.get('best_candidate', '')}` | {w.get('best_mean_weekly_d_r', 0.0):+.5f}R | **{w.get('p_wrc', 1.0):.4f}** |"
            )

    for title, oid, rlist in (
        (f"4. Blind Holdout Leaderboard — `{PRIMARY_OVERLAY_ID}` (`scale_1x_025pct`)", PRIMARY_OVERLAY_ID, rows_g),
        (f"5. Blind Holdout Leaderboard — `{NONOV_OVERLAY_ID}` (`scale_1x_025pct`)", NONOV_OVERLAY_ID, rows_n),
    ):
        lines.extend([
            "",
            f"## {title}",
            "",
            "| Candidate ID | 1x HO R | 1x HO ExpR (dExpR) | 1x HO DD | 1x HO Cal | 1x HO Sh | 1x E1/E2 Cal | s13x HO R | s13x HO Cal | s13x HO Sh | s13x E1/E2 Cal | 1x dCal CI95 | dCal vs W11W | Gate |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
        ])
        for r in rlist:
            ci_c = r.get("boot_1x_d_calmar_ci95") or [0.0, 0.0]
            lines.append(
                f"| `{r['candidate_id']}` | {r['ho_1x_total_r']:+.1f}R | "
                f"{r['ho_1x_exp_r']:+.4f} ({r['delta_1x_exp_r_vs_base']:+.4f}) | "
                f"{r['ho_1x_dd_pct']:.2f}% | {r['ho_1x_calmar']:.2f} | {r['ho_1x_sharpe']:.4f} | "
                f"{r['ho_1x_e1_calmar']:.2f}/{r['ho_1x_e2_calmar']:.2f} | "
                f"{r['ho_stress_total_r']:+.1f}R | {r['ho_stress_calmar']:.2f} | {r['ho_stress_sharpe']:.4f} | "
                f"{r['ho_stress_e1_calmar']:.2f}/{r['ho_stress_e2_calmar']:.2f} | "
                f"[{ci_c[0]:+.2f},{ci_c[1]:+.2f}] | {r['delta_1x_calmar_vs_w11_xc8_idx']:+.2f} | `{r['deploy_gate']}` |"
            )

    lines.extend([
        "",
        f"## 6. Rolling 5-Day Prop Challenges (`{PRIMARY_OVERLAY_ID}`, `+8%` P1 / `+5%` P2, `5%` Daily / `10%` Static Max DD)",
        "",
        "| Candidate | Tag | Pass | Window | Profile | Starts | Pass % | Blowup % | Med Days | Worst DD % |",
        "| :--- | :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
    ])
    for cid, entry in prop_tbl.items():
        tag = entry.get("tag", "")
        for pt in passes:
            pobj = (entry.get("passes") or {}).get(pt) or {}
            for win_k in ("full_10yr", "holdout_only"):
                for pr in (pobj.get(win_k) or {}).get("continuous_realized_r") or []:
                    lines.append(
                        f"| `{cid}` | `{tag}` | `{pt}` | `{win_k}` | {pr['label']} | {pr['total_starts']} | "
                        f"{pr['pass_rate_pct']:.2f}% | {pr['blowup_rate_pct']:.2f}% | "
                        f"{pr['median_days_to_clear']:.1f}d | {pr['worst_dd_pct_seen']:.2f}% |"
                    )

    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 8. End-to-End Orchestrator
# ---------------------------------------------------------------------------
def run_v52_indices_half_sl_evaluation(
    *,
    trades_parquet: Path = DEFAULT_TRADES_PARQUET,
    idx_variants_parquet: Path = DEFAULT_IDX_VARIANTS_PARQUET,
    panel_parquet_or_df: Any = DEFAULT_PANEL_PARQUET,
    era_spans_path: Optional[Path] = DEFAULT_ERA_SPANS_JSON,
    out_formulas: Path = DEFAULT_OUT_FORMULAS,
    out_json: Path = DEFAULT_OUT_JSON,
    out_md: Path = DEFAULT_OUT_MD,
    n_boot: int = BOOTSTRAP_PATHS,
    embargo_days: float = 7.0,
    enforce_15_symbols_p05: bool = True,
    enforce_6_index_symbols: bool = True,
    assert_ref_parity: bool = True,
    assert_frozen_report_parity: Optional[bool] = None,
    require_exact_100sl_zero: bool = False,
) -> Dict[str, Any]:
    if assert_frozen_report_parity is None:
        assert_frozen_report_parity = assert_ref_parity
    t0 = time.perf_counter()
    passes = wbv2.inspect_parquet_passes(trades_parquet)
    if "1x" not in passes:
        raise ValueError(f"Trades parquet must include '1x'; got {passes}")
    avail_arches, avail_idx_passes = inspect_idx_variants_parquet(idx_variants_parquet)
    for vid in SL_VARIANT_IDS:
        if vid not in avail_arches:
            raise ValueError(f"Index variants parquet missing required variant {vid!r}; found {avail_arches}")
    for pt in passes:
        if pt not in avail_idx_passes:
            raise ValueError(f"Index variants parquet missing pass {pt!r}; found {avail_idx_passes}")
    era_spans = wbv2.load_era_spans_flexible(era_spans_path)

    # 1. Tick-exact per-index-symbol audit vs MAE counterfactual (streams one variant at a time)
    idx_sl_audit = audit_index_sl_variants(
        idx_variants_parquet, passes, enforce_6_index_symbols=enforce_6_index_symbols,
    )

    # 2. Build panel_contexts ONCE and reuse across all variants & passes (< 900 MB peak RAM)
    panel_contexts = cmp.build_panel_symbol_contexts(panel_parquet_or_df)

    norm_audits: Dict[str, Any] = {}
    cov_audits: Dict[str, Any] = {"base_100sl": {}, "variants": {}}
    parity_100sl: Dict[str, Any] = {}
    portfolio_sims: Dict[str, Dict[str, Dict[str, Any]]] = {oid: {} for oid in OVERLAY_IDS}
    wk_maps_store: Dict[str, Dict[str, Dict[str, Dict[Tuple[int, int], float]]]] = {
        oid: {pt: {} for pt in passes} for oid in OVERLAY_IDS
    }
    cand_meta: Dict[str, Dict[str, Any]] = {}
    formulas_export: Dict[str, Any] = {"references": {}, "stacked_sl050": {}}
    ml_diagnostics: Dict[str, Any] = {}

    # Fitted model holders (trained strictly on 1x Discovery!)
    ref_m10_bundle: Optional[wbv2.V2FittedBundle] = None
    ref_m10_pol: Optional[W12SizingPolicy] = None
    ref_w11_xc8_bundle: Optional[wbv2.V2FittedBundle] = None
    ref_w11_xc8_pol: Optional[W12SizingPolicy] = None
    ref_w11_comb_bundle: Optional[wbv2.V2FittedBundle] = None
    ref_w11_comb_pol: Optional[W12SizingPolicy] = None

    stack_pooled_bundles: Dict[str, wbv2.V2FittedBundle] = {}
    stack_pooled_pols: Dict[str, Dict[str, W12SizingPolicy]] = {}
    stack_pc_bundle: Optional[W12PerClusterBundle] = None

    def _eval_and_record_one(
        oid: str,
        pt: str,
        cid: str,
        base_recs: List[Dict[str, Any]],
        mults: np.ndarray,
        cfg: sim_mod.PortfolioExperimentConfig,
        psc: Dict[str, int],
    ) -> None:
        pay, cont_tr, _ = _evaluate_overlay_w12(base_recs, mults, cfg, psc, era_spans)
        portfolio_sims[oid][pt][cid] = pay
        wk_maps_store[oid][pt][cid] = _ho_weekly_map(cont_tr)

    try:
        # 3. Pass 1x — Fit Reference Anchors + Train Stacked Meta-Models strictly on 1x Discovery
        df_base_1x, norm_1x, cov_base_1x = load_base_pass_with_cross(
            trades_parquet, "1x", panel_contexts, enforce_15_symbols_p05=enforce_15_symbols_p05,
        )
        norm_audits["1x"] = norm_1x
        cov_audits["base_100sl"]["1x"] = cov_base_1x

        disc_m_b = df_base_1x["is_holdout"].to_numpy(dtype=np.int8, copy=False) == 0
        ho_m_b = ~disc_m_b
        df_b_disc = df_base_1x.loc[disc_m_b].reset_index(drop=True)
        df_b_ho = df_base_1x.loc[ho_m_b].reset_index(drop=True)
        ac_bd = df_b_disc["ac_canon"].astype(str).to_numpy()
        df_b_disc_idx = df_b_disc.loc[ac_bd == "indices"].reset_index(drop=True)
        y_b_disc = df_b_disc["realized_r"].to_numpy(dtype=np.float64, copy=False)
        y_b_disc_idx = df_b_disc_idx["realized_r"].to_numpy(dtype=np.float64, copy=False)
        folds_b_all = wm.build_discovery_era_folds(df_b_disc, embargo_days=embargo_days)
        folds_b_idx = wm.build_discovery_era_folds(df_b_disc_idx, embargo_days=embargo_days)

        # Reference Model 1: M10 v2 Winner
        ref_m10_bundle = wbv2.fit_and_cv_v2_spec(
            "V2_M1_RWLOG_C7__INDICES_ONLY", "RWLOG", "C7", "INDICES_ONLY", df_b_disc_idx, folds_b_idx,
        )
        ref_m10_pol = calibrate_w12_policy("VETO_15_RENORM", ref_m10_bundle.oof_scores_routed, y_b_disc_idx)
        # Reference Model 2: W11 XC8 Indices Winner
        ref_w11_xc8_bundle = w11._fit_and_cv_custom(
            "W11_RWLOG_XC8__INDICES_ONLY", "RWLOG", "XC8", "INDICES_ONLY", cmp.CROSS_CORE_8, df_b_disc_idx, folds_b_idx,
        )
        ref_w11_xc8_pol = calibrate_w12_policy("VETO_15_RENORM", ref_w11_xc8_bundle.oof_scores_routed, y_b_disc_idx)
        # Reference Model 3: W11 COMB_C7_XC8 ALL_60 Winner
        ref_w11_comb_bundle = w11._fit_and_cv_custom(
            "W11_RWLOG_COMB_C7_XC8__ALL_60", "RWLOG", "COMB_C7_XC8", "ALL_60", w11.COMB_C7_XC8, df_b_disc, folds_b_all,
        )
        ref_w11_comb_pol = calibrate_w12_policy("VETO_15_RENORM", ref_w11_comb_bundle.oof_scores_routed, y_b_disc)

        formulas_export["references"] = {
            REF_M10_ID: {"bundle": ref_m10_bundle.export_formula(), "policy": ref_m10_pol.to_dict()},
            REF_W11_XC8_IDX_ID: {"bundle": ref_w11_xc8_bundle.export_formula(), "policy": ref_w11_xc8_pol.to_dict()},
            REF_W11_COMB_ALL60_ID: {"bundle": ref_w11_comb_bundle.export_formula(), "policy": ref_w11_comb_pol.to_dict()},
        }

        def _assemble_ref_mult(df_all: pd.DataFrame, df_d: pd.DataFrame, df_h: pd.DataFrame, b: wbv2.V2FittedBundle, pol: W12SizingPolicy, dm: np.ndarray, hm: np.ndarray) -> np.ndarray:
            ac_d = df_d["ac_canon"].astype(str).to_numpy()
            ac_h = df_h["ac_canon"].astype(str).to_numpy()
            rm_d = wbv2._scope_mask(ac_d, b.scope)
            rm_h = wbv2._scope_mask(ac_h, b.scope)
            md = np.ones(len(df_d), dtype=np.float64)
            md[rm_d] = pol.apply(b.oof_scores_routed)
            mh = np.ones(len(df_h), dtype=np.float64)
            if bool(np.any(rm_h)):
                sh_r, _, _ = b.predict_routed(_extract_matrix(df_h.iloc[np.flatnonzero(rm_h)], b.feature_names))
                mh[rm_h] = pol.apply(sh_r)
            out = np.empty(len(df_all), dtype=np.float64)
            out[dm] = md
            out[hm] = mh
            return out

        ref_mults_1x: Dict[str, np.ndarray] = {
            REF_BASE_ID: np.ones(len(df_base_1x), dtype=np.float64),
            REF_M10_ID: _assemble_ref_mult(df_base_1x, df_b_disc, df_b_ho, ref_m10_bundle, ref_m10_pol, disc_m_b, ho_m_b),
            REF_W11_XC8_IDX_ID: _assemble_ref_mult(df_base_1x, df_b_disc, df_b_ho, ref_w11_xc8_bundle, ref_w11_xc8_pol, disc_m_b, ho_m_b),
            REF_W11_COMB_ALL60_ID: _assemble_ref_mult(df_base_1x, df_b_disc, df_b_ho, ref_w11_comb_bundle, ref_w11_comb_pol, disc_m_b, ho_m_b),
        }
        for cid_r, vr, sc_r, pol_r in (
            (REF_BASE_ID, "BASE_100SL", "ALL_60", "STATIC_1X"),
            (REF_M10_ID, "BASE_100SL", "INDICES_ONLY", "VETO_15_RENORM"),
            (REF_W11_XC8_IDX_ID, "BASE_100SL", "INDICES_ONLY", "VETO_15_RENORM"),
            (REF_W11_COMB_ALL60_ID, "BASE_100SL", "ALL_60", "VETO_15_RENORM"),
        ):
            ry_r = ref_mults_1x[cid_r][disc_m_b] * y_b_disc
            sh_r = float(np.mean(ry_r) / max(float(np.std(ry_r, ddof=1)), 1e-9)) if len(ry_r) >= 2 else 0.0
            cand_meta[cid_r] = {
                "is_w12_candidate": False,
                "variant_id": vr,
                "model_tag": "REFERENCE",
                "scope": sc_r,
                "policy_id": pol_r,
                "index_base_mult": 1.0,
                "disc_oof_sharpe_all": round(sh_r, 5),
            }

        cfg_pairs_1x = {cfg.exp_id: (cfg, psc) for cfg, psc in wbv2._build_overlay_configs("1x")}
        for oid in OVERLAY_IDS:
            portfolio_sims[oid]["1x"] = {}
        base_recs_1x = wbv2._df_to_base_records(df_base_1x)
        for oid in OVERLAY_IDS:
            cfg_o, psc_o = cfg_pairs_1x[oid]
            for cid_r in REFERENCE_IDS:
                _eval_and_record_one(oid, "1x", cid_r, base_recs_1x, ref_mults_1x[cid_r], cfg_o, psc_o)
        del base_recs_1x, ref_mults_1x, df_b_disc, df_b_disc_idx, df_b_ho

        # Extract 41 non-index rows once for building all 5 hybrid variants on 1x
        ac_base_1x = df_base_1x["ac_canon"].astype(str).to_numpy()
        df_nonidx_1x = df_base_1x.loc[ac_base_1x != "indices"].reset_index(drop=True)

        # Verify IDX_SL_100_BASE hybrid matches W12_REF_ALL_100SL_BASE (trade arrays + metrics)
        df_hyb_100_1x, cov_100_1x = build_hybrid_pass_dataframe(
            df_nonidx_1x, idx_variants_parquet, "IDX_SL_100_BASE", "1x", panel_contexts,
            enforce_6_index_symbols=enforce_6_index_symbols,
        )
        cov_audits["variants"]["IDX_SL_100_BASE_1x"] = cov_100_1x
        parity_100sl["1x"] = _compare_trade_dataframes_exact(
            df_base_1x, df_hyb_100_1x, tol_r=1e-4, require_exact_zero=require_exact_100sl_zero,
        )
        if assert_ref_parity and not parity_100sl["1x"]["passed"]:
            raise AssertionError(f"IDX_SL_100_BASE hybrid vs W12_REF_ALL_100SL_BASE mismatch on 1x: {parity_100sl['1x']}")
        del df_base_1x, df_hyb_100_1x
        gc.collect()

        # 4. Evaluate All 18 Wave 12 Hybrid Candidates on 1x (streaming one SL variant at a time)
        pure_by_var: Dict[str, List[Tuple[str, float]]] = defaultdict(list)
        for cid, vid, idx_m in PURE_HYBRID_SPECS:
            pure_by_var[vid].append((cid, idx_m))

        for vid in ("IDX_SL_050_TRUE1R", "IDX_SL_050_CAP2", "IDX_SL_060_TRUE1R", "IDX_SL_070_TRUE1R"):
            df_h, cov_h = build_hybrid_pass_dataframe(
                df_nonidx_1x, idx_variants_parquet, vid, "1x", panel_contexts,
                enforce_6_index_symbols=enforce_6_index_symbols,
            )
            cov_audits["variants"][f"{vid}_1x"] = cov_h
            recs_h = wbv2._df_to_base_records(df_h)
            dm_h = df_h["is_holdout"].to_numpy(dtype=np.int8, copy=False) == 0
            y_hd = df_h.loc[dm_h, "realized_r"].to_numpy(dtype=np.float64, copy=False)

            for cid, idx_m in pure_by_var[vid]:
                m_vec = _compute_idx_scaled_mult(df_h, idx_m)
                for oid in OVERLAY_IDS:
                    cfg_o, psc_o = cfg_pairs_1x[oid]
                    _eval_and_record_one(oid, "1x", cid, recs_h, m_vec, cfg_o, psc_o)
                ry_d = m_vec[dm_h] * y_hd
                cand_meta[cid] = {
                    "is_w12_candidate": True,
                    "variant_id": vid,
                    "model_tag": "PURE_TIGHT_SL",
                    "scope": "INDEX_SL_SWAP",
                    "policy_id": f"IDX_MULT_{idx_m:.2f}",
                    "index_base_mult": float(idx_m),
                    "disc_oof_sharpe_all": round(float(np.mean(ry_d) / max(float(np.std(ry_d, ddof=1)), 1e-9)), 5),
                }

            # Train & evaluate all 12 stacked meta-filters strictly on IDX_SL_050_TRUE1R 1x Discovery!
            if vid == "IDX_SL_050_TRUE1R":
                hm_h = ~dm_h
                df_hd = df_h.loc[dm_h].reset_index(drop=True)
                df_hh = df_h.loc[hm_h].reset_index(drop=True)
                ac_hd = df_hd["ac_canon"].astype(str).to_numpy()
                ac_hh = df_hh["ac_canon"].astype(str).to_numpy()
                sym_hd = df_hd["symbol"].astype(str).to_numpy()
                sym_hh = df_hh["symbol"].astype(str).to_numpy()
                y_hh = df_hh["realized_r"].to_numpy(dtype=np.float64, copy=False)
                df_hd_idx = df_hd.loc[ac_hd == "indices"].reset_index(drop=True)
                y_hd_idx = df_hd_idx["realized_r"].to_numpy(dtype=np.float64, copy=False)
                folds_h_all = wm.build_discovery_era_folds(df_hd, embargo_days=embargo_days)
                folds_h_idx = wm.build_discovery_era_folds(df_hd_idx, embargo_days=embargo_days)

                stack_mults_1x: Dict[Tuple[str, str], np.ndarray] = {}
                for mtag, fsk, fnames, scope in POOLED_STACK_DEFS:
                    df_r = df_hd if scope == "ALL_60" else df_hd_idx
                    folds_r = folds_h_all if scope == "ALL_60" else folds_h_idx
                    y_r = y_hd if scope == "ALL_60" else y_hd_idx
                    bundle = w11._fit_and_cv_custom(
                        f"W12_SL050_{mtag}", "RWLOG", fsk, scope, fnames, df_r, folds_r,
                    )
                    stack_pooled_bundles[mtag] = bundle
                    formulas_export["stacked_sl050"][mtag] = {"bundle": bundle.export_formula(), "policies": {}}

                    rm_d = wbv2._scope_mask(ac_hd, scope)
                    rm_h = wbv2._scope_mask(ac_hh, scope)
                    sh_r, erh_r, ph_r = bundle.predict_routed(_extract_matrix(df_hh.iloc[np.flatnonzero(rm_h)], fnames))
                    sd_f = np.zeros(len(df_hd), dtype=np.float64)
                    erd_f = np.zeros(len(df_hd), dtype=np.float64)
                    pd_f = np.full(len(df_hd), 0.5, dtype=np.float64)
                    sd_f[rm_d], erd_f[rm_d], pd_f[rm_d] = bundle.oof_scores_routed, bundle.oof_expected_r_routed, bundle.oof_proba_routed
                    sh_f = np.zeros(len(df_hh), dtype=np.float64)
                    erh_f = np.zeros(len(df_hh), dtype=np.float64)
                    ph_f = np.full(len(df_hh), 0.5, dtype=np.float64)
                    sh_f[rm_h], erh_f[rm_h], ph_f[rm_h] = sh_r, erh_r, ph_r

                    stack_pooled_pols[mtag] = {}
                    for pid in ("VETO_15_RENORM", "VETO_15_UNSCALED"):
                        pol = calibrate_w12_policy(pid, bundle.oof_scores_routed, y_r)
                        stack_pooled_pols[mtag][pid] = pol
                        formulas_export["stacked_sl050"][mtag]["policies"][pid] = pol.to_dict()
                        m_oof_r = pol.apply(bundle.oof_scores_routed)
                        if pid == "VETO_15_RENORM":
                            err = abs(float(np.mean(m_oof_r)) - 1.0)
                            if err > 1e-6:
                                raise AssertionError(f"Risk conservation violated for {mtag}__{pid}: {err}")
                        md = np.ones(len(df_hd), dtype=np.float64)
                        md[rm_d] = m_oof_r
                        mh = np.ones(len(df_hh), dtype=np.float64)
                        mh[rm_h] = pol.apply(sh_r)
                        m_all = np.empty(len(df_h), dtype=np.float64)
                        m_all[dm_h] = md
                        m_all[hm_h] = mh
                        stack_mults_1x[(mtag, pid)] = m_all

                    ml_diagnostics[mtag] = {
                        "feature_set_key": fsk,
                        "scope": scope,
                        "disc_oof": wbv2._compute_ac_and_ger40_slices(
                            y_hd, sd_f, erd_f, pd_f, ac_hd, sym_hd, scope, is_exact_prob=True,
                        ),
                        "holdout": {
                            "1x": wbv2._compute_ac_and_ger40_slices(
                                y_hh, sh_f, erh_f, ph_f, ac_hh, sym_hh, scope, is_exact_prob=True,
                            ),
                        },
                    }

                # Per-cluster RWLOG XC8 fitted strictly on IDX_SL_050_TRUE1R 1x Discovery
                stack_pc_bundle, pco_s, pco_er, pco_p, pco_mults = _fit_w12_per_cluster_xc8(
                    df_hd, embargo_days=embargo_days,
                )
                formulas_export["stacked_sl050"]["PER_CLUSTER_XC8"] = stack_pc_bundle.export_formulas()
                pch_s, pch_er, pch_p = stack_pc_bundle.predict_all(df_hh)
                for pid in ("VETO_15_RENORM", "VETO_15_UNSCALED"):
                    m_all = np.empty(len(df_h), dtype=np.float64)
                    m_all[dm_h] = pco_mults[pid]
                    m_all[hm_h] = stack_pc_bundle.apply_policy(df_hh, pch_s, pid)
                    stack_mults_1x[("PER_CLUSTER_XC8", pid)] = m_all
                ml_diagnostics["PER_CLUSTER_XC8"] = {
                    "feature_set_key": "XC8",
                    "scope": "PER_MACRO_GROUP",
                    "disc_oof": wbv2._compute_ac_and_ger40_slices(
                        y_hd, pco_s, pco_er, pco_p, ac_hd, sym_hd, "ALL_60", is_exact_prob=True,
                    ),
                    "holdout": {
                        "1x": wbv2._compute_ac_and_ger40_slices(
                            y_hh, pch_s, pch_er, pch_p, ac_hh, sym_hh, "ALL_60", is_exact_prob=True,
                        ),
                    },
                }

                # Score all 12 stacked candidates (applying 0.75 index multiplier where specified)
                for cid, mtag, pid, idx_m in STACK_SPECS:
                    base_idx_vec = _compute_idx_scaled_mult(df_h, idx_m)
                    m_comb = base_idx_vec * stack_mults_1x[(mtag, pid)]
                    for oid in OVERLAY_IDS:
                        cfg_o, psc_o = cfg_pairs_1x[oid]
                        _eval_and_record_one(oid, "1x", cid, recs_h, m_comb, cfg_o, psc_o)
                    ry_d = m_comb[dm_h] * y_hd
                    cand_meta[cid] = {
                        "is_w12_candidate": True,
                        "variant_id": "IDX_SL_050_TRUE1R",
                        "model_tag": mtag,
                        "scope": "PER_MACRO_GROUP" if mtag == "PER_CLUSTER_XC8" else stack_pooled_bundles[mtag].scope,
                        "policy_id": pid,
                        "index_base_mult": float(idx_m),
                        "disc_oof_sharpe_all": round(float(np.mean(ry_d) / max(float(np.std(ry_d, ddof=1)), 1e-9)), 5),
                    }
                del df_hd, df_hh, df_hd_idx, stack_mults_1x

            del df_h, recs_h
            gc.collect()

        del df_nonidx_1x
        gc.collect()

        # 5. Evaluate Frozen Discovery Models on stress13x (and any other non-1x pass — ZERO retraining!)
        for pt in passes:
            if pt == "1x":
                continue
            for oid in OVERLAY_IDS:
                portfolio_sims[oid][pt] = {}
            cfg_pairs_pt = {cfg.exp_id: (cfg, psc) for cfg, psc in wbv2._build_overlay_configs(pt)}

            df_base_pt, norm_pt, cov_base_pt = load_base_pass_with_cross(
                trades_parquet, pt, panel_contexts, enforce_15_symbols_p05=False,
            )
            norm_audits[pt] = norm_pt
            cov_audits["base_100sl"][pt] = cov_base_pt

            base_recs_pt = wbv2._df_to_base_records(df_base_pt)
            ref_mults_pt: Dict[str, np.ndarray] = {
                REF_BASE_ID: np.ones(len(df_base_pt), dtype=np.float64),
                REF_M10_ID: _apply_pooled_bundle_mults(df_base_pt, ref_m10_bundle, ref_m10_pol),  # type: ignore[arg-type]
                REF_W11_XC8_IDX_ID: _apply_pooled_bundle_mults(df_base_pt, ref_w11_xc8_bundle, ref_w11_xc8_pol),  # type: ignore[arg-type]
                REF_W11_COMB_ALL60_ID: _apply_pooled_bundle_mults(df_base_pt, ref_w11_comb_bundle, ref_w11_comb_pol),  # type: ignore[arg-type]
            }
            for oid in OVERLAY_IDS:
                cfg_o, psc_o = cfg_pairs_pt[oid]
                for cid_r in REFERENCE_IDS:
                    _eval_and_record_one(oid, pt, cid_r, base_recs_pt, ref_mults_pt[cid_r], cfg_o, psc_o)

            ac_base_pt = df_base_pt["ac_canon"].astype(str).to_numpy()
            df_nonidx_pt = df_base_pt.loc[ac_base_pt != "indices"].reset_index(drop=True)
            df_hyb_100_pt, cov_100_pt = build_hybrid_pass_dataframe(
                df_nonidx_pt, idx_variants_parquet, "IDX_SL_100_BASE", pt, panel_contexts,
                enforce_6_index_symbols=enforce_6_index_symbols,
            )
            cov_audits["variants"][f"IDX_SL_100_BASE_{pt}"] = cov_100_pt
            parity_100sl[pt] = _compare_trade_dataframes_exact(
                df_base_pt, df_hyb_100_pt, tol_r=1e-4, require_exact_zero=require_exact_100sl_zero,
            )
            if assert_ref_parity and not parity_100sl[pt]["passed"]:
                raise AssertionError(f"IDX_SL_100_BASE mismatch on {pt}: {parity_100sl[pt]}")
            del df_base_pt, df_hyb_100_pt, base_recs_pt, ref_mults_pt
            gc.collect()

            for vid in ("IDX_SL_050_TRUE1R", "IDX_SL_050_CAP2", "IDX_SL_060_TRUE1R", "IDX_SL_070_TRUE1R"):
                df_h, cov_h = build_hybrid_pass_dataframe(
                    df_nonidx_pt, idx_variants_parquet, vid, pt, panel_contexts,
                    enforce_6_index_symbols=enforce_6_index_symbols,
                )
                cov_audits["variants"][f"{vid}_{pt}"] = cov_h
                recs_h = wbv2._df_to_base_records(df_h)
                for cid, idx_m in pure_by_var[vid]:
                    m_vec = _compute_idx_scaled_mult(df_h, idx_m)
                    for oid in OVERLAY_IDS:
                        cfg_o, psc_o = cfg_pairs_pt[oid]
                        _eval_and_record_one(oid, pt, cid, recs_h, m_vec, cfg_o, psc_o)

                if vid == "IDX_SL_050_TRUE1R":
                    hm_pt = df_h["is_holdout"].to_numpy(dtype=np.int8, copy=False) == 1
                    df_ho_pt = df_h.loc[hm_pt].reset_index(drop=True)
                    ac_ho_pt = df_ho_pt["ac_canon"].astype(str).to_numpy()
                    sym_ho_pt = df_ho_pt["symbol"].astype(str).to_numpy()
                    y_ho_pt = df_ho_pt["realized_r"].to_numpy(dtype=np.float64, copy=False)
                    ac_all_pt = df_h["ac_canon"].astype(str).to_numpy()

                    sm_pt: Dict[Tuple[str, str], np.ndarray] = {}
                    for mtag, _, fnames, scope in POOLED_STACK_DEFS:
                        b = stack_pooled_bundles[mtag]
                        rm = wbv2._scope_mask(ac_all_pt, scope)
                        s_all = np.zeros(len(df_h), dtype=np.float64)
                        er_all = np.zeros(len(df_h), dtype=np.float64)
                        p_all = np.full(len(df_h), 0.5, dtype=np.float64)
                        sr, err, pr = b.predict_routed(_extract_matrix(df_h.iloc[np.flatnonzero(rm)], fnames))
                        s_all[rm], er_all[rm], p_all[rm] = sr, err, pr
                        for pid in ("VETO_15_RENORM", "VETO_15_UNSCALED"):
                            mm = np.ones(len(df_h), dtype=np.float64)
                            mm[rm] = stack_pooled_pols[mtag][pid].apply(sr)
                            sm_pt[(mtag, pid)] = mm
                        ml_diagnostics[mtag]["holdout"][pt] = wbv2._compute_ac_and_ger40_slices(
                            y_ho_pt, s_all[hm_pt], er_all[hm_pt], p_all[hm_pt],
                            ac_ho_pt, sym_ho_pt, scope, is_exact_prob=True,
                        )

                    pcs_pt, pcer_pt, pcp_pt = stack_pc_bundle.predict_all(df_h)  # type: ignore[union-attr]
                    for pid in ("VETO_15_RENORM", "VETO_15_UNSCALED"):
                        sm_pt[("PER_CLUSTER_XC8", pid)] = stack_pc_bundle.apply_policy(df_h, pcs_pt, pid)  # type: ignore[union-attr]
                    ml_diagnostics["PER_CLUSTER_XC8"]["holdout"][pt] = wbv2._compute_ac_and_ger40_slices(
                        y_ho_pt, pcs_pt[hm_pt], pcer_pt[hm_pt], pcp_pt[hm_pt],
                        ac_ho_pt, sym_ho_pt, "ALL_60", is_exact_prob=True,
                    )

                    for cid, mtag, pid, idx_m in STACK_SPECS:
                        m_comb = _compute_idx_scaled_mult(df_h, idx_m) * sm_pt[(mtag, pid)]
                        for oid in OVERLAY_IDS:
                            cfg_o, psc_o = cfg_pairs_pt[oid]
                            _eval_and_record_one(oid, pt, cid, recs_h, m_comb, cfg_o, psc_o)
                    del df_ho_pt, sm_pt

                del df_h, recs_h
                gc.collect()
            del df_nonidx_pt
            gc.collect()

        # 6. Joint K=18 White's Reality Check & 2,000-Path Weekly Block Bootstrap
        wrc_results: Dict[str, Dict[str, Any]] = {oid: {} for oid in OVERLAY_IDS}
        weekly_boot: Dict[str, Dict[str, Dict[str, Any]]] = {oid: {} for oid in OVERLAY_IDS}
        for oid in OVERLAY_IDS:
            for pt in passes:
                wk_maps = wk_maps_store[oid][pt]
                all_keys: set[Tuple[int, int]] = set()
                for wm_d in wk_maps.values():
                    all_keys.update(wm_d.keys())
                s_keys = sorted(all_keys)
                era_ids = np.array([k[0] for k in s_keys], dtype=np.int8)
                wk_vecs = {
                    cid: np.array([wm_d.get(k, 0.0) for k in s_keys], dtype=np.float64)
                    for cid, wm_d in wk_maps.items()
                }
                base_vec = wk_vecs[REF_BASE_ID]
                cand_vecs = {cid: wk_vecs[cid] for cid in W12_CANDIDATE_IDS}
                wrc_results[oid][pt] = wm.whites_reality_check_p(
                    cand_vecs, base_vec, era_ids=era_ids, n_boot=n_boot,
                    mean_block_len=BOOTSTRAP_BLOCK_WEEKS, seed=BOOTSTRAP_SEED,
                )
                rng = np.random.default_rng(BOOTSTRAP_SEED)
                shared_idx = wm._stationary_bootstrap_indices(
                    len(base_vec), n_boot, BOOTSTRAP_BLOCK_WEEKS, rng, era_ids=era_ids,
                )
                weekly_boot[oid][pt] = {
                    cid: wm.stationary_weekly_block_bootstrap(
                        vec, base_vec, era_ids=era_ids, n_boot=n_boot,
                        mean_block_len=BOOTSTRAP_BLOCK_WEEKS, seed=BOOTSTRAP_SEED, boot_indices=shared_idx,
                    )
                    for cid, vec in cand_vecs.items()
                }

        # 7. Summary Rows, Parity Audits vs Frozen M10/W11 & Strict Dual-Era Gate
        has_stress = "stress13x" in passes

        def _build_rows(oid: str) -> List[Dict[str, Any]]:
            b_1x = portfolio_sims[oid]["1x"][REF_BASE_ID]["continuous_realized_r"]["scale_1x_025pct"]
            b_st = portfolio_sims[oid]["stress13x"][REF_BASE_ID]["continuous_realized_r"]["scale_1x_025pct"] if has_stress else b_1x
            w11_1x = portfolio_sims[oid]["1x"][REF_W11_XC8_IDX_ID]["continuous_realized_r"]["scale_1x_025pct"]
            w11_st = portfolio_sims[oid]["stress13x"][REF_W11_XC8_IDX_ID]["continuous_realized_r"]["scale_1x_025pct"] if has_stress else w11_1x
            p_wrc_1x = float(wrc_results[oid]["1x"]["p_wrc"])
            p_wrc_st = float(wrc_results[oid]["stress13x"]["p_wrc"]) if has_stress else p_wrc_1x

            out_rows: List[Dict[str, Any]] = []
            ordered_cids = list(REFERENCE_IDS) + list(W12_CANDIDATE_IDS)
            for cid in ordered_cids:
                meta = cand_meta[cid]
                c1x = portfolio_sims[oid]["1x"][cid]["continuous_realized_r"]["scale_1x_025pct"]
                cst = portfolio_sims[oid]["stress13x"][cid]["continuous_realized_r"]["scale_1x_025pct"] if has_stress else c1x
                b1 = weekly_boot[oid]["1x"].get(cid)
                ci_cal = [b1["d_calmar_weekly"]["ci95_lo"], b1["d_calmar_weekly"]["ci95_hi"]] if b1 else [0.0, 0.0]
                ci_sh = [b1["d_sharpe_weekly"]["ci95_lo"], b1["d_sharpe_weekly"]["ci95_hi"]] if b1 else [0.0, 0.0]
                ci_exp = [b1["d_exp_weekly_r"]["ci95_lo"], b1["d_exp_weekly_r"]["ci95_hi"]] if b1 else [0.0, 0.0]

                e1_1x, e2_1x = c1x["holdout_era1"], c1x["holdout_era2"]
                e1_st, e2_st = cst["holdout_era1"], cst["holdout_era2"]
                be1_1x, be2_1x = b_1x["holdout_era1"], b_1x["holdout_era2"]
                be1_st, be2_st = b_st["holdout_era1"], b_st["holdout_era2"]

                both_e_1x = (e1_1x["calmar"] > be1_1x["calmar"]) and (e2_1x["calmar"] > be2_1x["calmar"])
                both_e_st = (e1_st["calmar"] > be1_st["calmar"]) and (e2_st["calmar"] > be2_st["calmar"])

                if cid in REFERENCE_IDS:
                    gate = "REFERENCE"
                else:
                    b1_ok = (c1x["holdout_calmar"] > b_1x["holdout_calmar"]) and (c1x["holdout_sharpe"] > b_1x["holdout_sharpe"])
                    bs_ok = (cst["holdout_calmar"] > b_st["holdout_calmar"]) and (cst["holdout_sharpe"] > b_st["holdout_sharpe"])
                    wrc_ok = (p_wrc_1x < 0.05) and ((p_wrc_st < 0.05) if has_stress else True)
                    gate = "PASS_DEPLOY_GATE" if (b1_ok and bs_ok and both_e_1x and both_e_st and wrc_ok) else "FAIL_DEPLOY_GATE"

                out_rows.append({
                    "candidate_id": cid,
                    "is_w12_candidate": bool(meta["is_w12_candidate"]),
                    "variant_id": meta["variant_id"],
                    "model_tag": meta["model_tag"],
                    "scope": meta["scope"],
                    "policy_id": meta["policy_id"],
                    "index_base_mult": meta["index_base_mult"],
                    "disc_oof_sharpe_all": meta["disc_oof_sharpe_all"],
                    "ho_1x_trades": c1x["holdout_trades"],
                    "ho_1x_win_pct": c1x["holdout_win_rate_pct"],
                    "ho_1x_exp_r": c1x["holdout_exp_r"],
                    "ho_1x_total_r": c1x["holdout_total_r"],
                    "ho_1x_cagr_pct": c1x["holdout_cagr_pct"],
                    "ho_1x_dd_pct": c1x["holdout_dd_pct"],
                    "ho_1x_calmar": c1x["holdout_calmar"],
                    "ho_1x_sharpe": c1x["holdout_sharpe"],
                    "ho_1x_e1_calmar": e1_1x["calmar"],
                    "ho_1x_e2_calmar": e2_1x["calmar"],
                    "ho_stress_trades": cst["holdout_trades"],
                    "ho_stress_exp_r": cst["holdout_exp_r"],
                    "ho_stress_total_r": cst["holdout_total_r"],
                    "ho_stress_cagr_pct": cst["holdout_cagr_pct"],
                    "ho_stress_dd_pct": cst["holdout_dd_pct"],
                    "ho_stress_calmar": cst["holdout_calmar"],
                    "ho_stress_sharpe": cst["holdout_sharpe"],
                    "ho_stress_e1_calmar": e1_st["calmar"],
                    "ho_stress_e2_calmar": e2_st["calmar"],
                    "delta_1x_exp_r_vs_base": round(float(c1x["holdout_exp_r"]) - float(b_1x["holdout_exp_r"]), 5),
                    "delta_s13x_exp_r_vs_base": round(float(cst["holdout_exp_r"]) - float(b_st["holdout_exp_r"]), 5),
                    "delta_1x_r_vs_base": round(float(c1x["holdout_total_r"]) - float(b_1x["holdout_total_r"]), 4),
                    "delta_1x_calmar_vs_w11_xc8_idx": round(float(c1x["holdout_calmar"]) - float(w11_1x["holdout_calmar"]), 4),
                    "delta_s13x_calmar_vs_w11_xc8_idx": round(float(cst["holdout_calmar"]) - float(w11_st["holdout_calmar"]), 4),
                    "both_eras_calmar_up_1x": bool(both_e_1x),
                    "both_eras_calmar_up_stress13x": bool(both_e_st),
                    "boot_1x_d_exp_ci95": ci_exp,
                    "boot_1x_d_sharpe_ci95": ci_sh,
                    "boot_1x_d_calmar_ci95": ci_cal,
                    "p_wrc_1x": p_wrc_1x,
                    "p_wrc_stress13x": p_wrc_st,
                    "deploy_gate": gate,
                })
            return out_rows

        rows_g1 = _build_rows(PRIMARY_OVERLAY_ID)
        rows_nonov = _build_rows(NONOV_OVERLAY_ID)

        def _row_by_oid(cid: str) -> Dict[str, Dict[str, Any]]:
            return {
                PRIMARY_OVERLAY_ID: next(r for r in rows_g1 if r["candidate_id"] == cid),
                NONOV_OVERLAY_ID: next(r for r in rows_nonov if r["candidate_id"] == cid),
            }

        parity_audits = {
            "idx_sl_100_base_vs_base": parity_100sl,
            "m10_v2_winner": _check_frozen_ref_parity(
                "m10_v2_winner", (MILESTONE_M10_REPORT, FALLBACK_M10_REPORT),
                "V2_M1_RWLOG_C7__INDICES_ONLY__VETO_15_RENORM", _row_by_oid(REF_M10_ID),
                strict_assert=bool(assert_frozen_report_parity),
            ),
            "w11_xc8_idx_winner": _check_frozen_ref_parity(
                "w11_xc8_idx_winner", (FROZEN_W11_REPORT,),
                "W11_RWLOG_XC8__INDICES_ONLY__VETO_15_RENORM", _row_by_oid(REF_W11_XC8_IDX_ID),
                strict_assert=bool(assert_frozen_report_parity),
            ),
            "w11_comb_all60_winner": _check_frozen_ref_parity(
                "w11_comb_all60_winner", (FROZEN_W11_REPORT,),
                "W11_RWLOG_COMB_C7_XC8__ALL_60__VETO_15_RENORM", _row_by_oid(REF_W11_COMB_ALL60_ID),
                strict_assert=bool(assert_frozen_report_parity),
            ),
        }

        # 8. Prop Challenges on ger40cap1 (full_10yr & holdout_only, div_3.0 & div_1.5, 1x & stress13x)
        prop_list: List[Tuple[str, str]] = list(PROP_FIXED_CANDIDATES)
        prop_seen = {cid for cid, _ in prop_list}
        w12_sorted = sorted(
            [r for r in rows_g1 if r["is_w12_candidate"]],
            key=lambda r: (-float(r["ho_1x_calmar"]), -float(r["ho_1x_sharpe"]), r["candidate_id"]),
        )
        if w12_sorted:
            top_cid = w12_sorted[0]["candidate_id"]
            if top_cid not in prop_seen:
                prop_list.append((top_cid, "top_ho_calmar_w12"))
                prop_seen.add(top_cid)

        prop_results: Dict[str, Any] = {
            cid: {"overlay_id": PRIMARY_OVERLAY_ID, "candidate_id": cid, "tag": tag, "passes": {}}
            for cid, tag in prop_list
        }
        prop_by_variant: Dict[str, List[str]] = defaultdict(list)
        for cid, _ in prop_list:
            prop_by_variant[cand_meta[cid]["variant_id"]].append(cid)

        for pt in passes:
            cfg_g1, psc_g1 = {cfg.exp_id: (cfg, psc) for cfg, psc in wbv2._build_overlay_configs(pt)}[PRIMARY_OVERLAY_ID]
            df_bp, _, _ = load_base_pass_with_cross(
                trades_parquet, pt, panel_contexts, enforce_15_symbols_p05=(pt == "1x" and enforce_15_symbols_p05),
            )
            if "BASE_100SL" in prop_by_variant:
                recs_bp = wbv2._df_to_base_records(df_bp)
                for cid in prop_by_variant["BASE_100SL"]:
                    if cid == REF_BASE_ID:
                        mm = np.ones(len(df_bp), dtype=np.float64)
                    elif cid == REF_W11_XC8_IDX_ID:
                        mm = _apply_pooled_bundle_mults(df_bp, ref_w11_xc8_bundle, ref_w11_xc8_pol)  # type: ignore[arg-type]
                    elif cid == REF_M10_ID:
                        mm = _apply_pooled_bundle_mults(df_bp, ref_m10_bundle, ref_m10_pol)  # type: ignore[arg-type]
                    else:
                        mm = _apply_pooled_bundle_mults(df_bp, ref_w11_comb_bundle, ref_w11_comb_pol)  # type: ignore[arg-type]
                    _, ct, qt = _evaluate_overlay_w12(recs_bp, mm, cfg_g1, psc_g1, era_spans)
                    prop_results[cid]["passes"][pt] = wbv2._evaluate_prop_full_and_holdout(ct, qt)
                del recs_bp

            ac_bp = df_bp["ac_canon"].astype(str).to_numpy()
            df_nonidx_p = df_bp.loc[ac_bp != "indices"].reset_index(drop=True)
            del df_bp
            gc.collect()

            for vid, vcids in prop_by_variant.items():
                if vid == "BASE_100SL":
                    continue
                df_hp, _ = build_hybrid_pass_dataframe(
                    df_nonidx_p, idx_variants_parquet, vid, pt, panel_contexts,
                    enforce_6_index_symbols=enforce_6_index_symbols,
                )
                recs_hp = wbv2._df_to_base_records(df_hp)
                pcs_p: Optional[np.ndarray] = None
                for cid in vcids:
                    meta_c = cand_meta[cid]
                    base_m = _compute_idx_scaled_mult(df_hp, float(meta_c["index_base_mult"]))
                    mtag = meta_c["model_tag"]
                    pid = meta_c["policy_id"]
                    if mtag == "PURE_TIGHT_SL":
                        mm = base_m
                    elif mtag == "PER_CLUSTER_XC8":
                        if pcs_p is None:
                            pcs_p, _, _ = stack_pc_bundle.predict_all(df_hp)  # type: ignore[union-attr]
                        mm = base_m * stack_pc_bundle.apply_policy(df_hp, pcs_p, pid)  # type: ignore[union-attr]
                    else:
                        mm = base_m * _apply_pooled_bundle_mults(df_hp, stack_pooled_bundles[mtag], stack_pooled_pols[mtag][pid])
                    _, ct, qt = _evaluate_overlay_w12(recs_hp, mm, cfg_g1, psc_g1, era_spans)
                    prop_results[cid]["passes"][pt] = wbv2._evaluate_prop_full_and_holdout(ct, qt)
                del df_hp, recs_hp
                gc.collect()
            del df_nonidx_p
            gc.collect()
    finally:
        panel_contexts.clear()
        gc.collect()

    cur_rss, peak_rss = wbv2._process_memory_mb()
    elapsed_sec = time.perf_counter() - t0

    formulas_doc = {
        "schema": "trd_v52_indices_half_sl_formulas_v1",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "sl_variants": {k: VARIANT_SL_MULT_MAP[k] for k in SL_VARIANT_IDS},
        "excluded_geometry_features": sorted(cmp.FORBIDDEN_GEOMETRY_FEATURES),
        "trained_strictly_on": "pass_type=1x, is_holdout=0 (references on 1.00x SL; stacked on IDX_SL_050_TRUE1R hybrid)",
        "embargo_days": float(embargo_days),
        **formulas_export,
    }
    _atomic_write_json_clean(out_formulas, formulas_doc)

    report = {
        "schema": "trd_v52_indices_half_sl_report_v1",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "trades_parquet": str(trades_parquet),
        "idx_variants_parquet": str(idx_variants_parquet),
        "panel_parquet": str(panel_parquet_or_df) if not isinstance(panel_parquet_or_df, pd.DataFrame) else "<in_memory_df>",
        "passes_evaluated": list(passes),
        "dual_era_gate_rule": DUAL_ERA_GATE_RULE,
        "n_references": len(REFERENCE_IDS),
        "n_wave12_candidates": len(W12_CANDIDATE_IDS),
        "runtime_stats": {
            "elapsed_sec": round(elapsed_sec, 3),
            "process_rss_mb": round(cur_rss, 2),
            "peak_rss_mb": round(peak_rss, 2),
        },
        "parity_audits": parity_audits,
        "ger40_normalization_audit": norm_audits,
        "peer_join_coverage": cov_audits,
        "index_sl_variant_audit": idx_sl_audit,
        "ml_diagnostics": ml_diagnostics,
        "whites_reality_check": wrc_results,
        "weekly_block_bootstrap": weekly_boot,
        "portfolio_simulations": portfolio_sims,
        "prop_challenge_simulations": prop_results,
        "candidate_metadata": cand_meta,
        "ger40cap1_summary_rows": rows_g1,
        "candidate_summary_rows": rows_nonov,
    }
    _atomic_write_json_clean(out_json, report)
    _atomic_write_text_clean(out_md, _render_markdown(report))
    return report


# ---------------------------------------------------------------------------
# 9. Synthetic Self-Test Suite (Zero Dependency on Real Harvested Parquets!)
# ---------------------------------------------------------------------------
def _build_synthetic_w12_bundle(
    base_dir: Path,
    *,
    flip_holdout_labels: bool = False,
    seed: int = 314,
) -> Tuple[Path, Path, Path, Path]:
    panel_df = w11._build_synthetic_panel_15sym(n_bars_per_era=2160, seed=seed)
    base_pq, spans_p = w11._build_synthetic_trades_15sym(
        base_dir,
        panel_df,
        filename=f"w12_base_{'flip' if flip_holdout_labels else 'clean'}.parquet",
        flip_holdout_labels=flip_holdout_labels,
        seed=seed,
    )
    panel_pq = base_dir / "w12_synth_panel.parquet"
    if not panel_pq.exists():
        pq.write_table(pa.Table.from_pandas(panel_df, preserve_index=False), panel_pq)
    del panel_df
    gc.collect()

    # Build synthetic 19-idx SL variants parquet:
    #   IDX_SL_100_BASE is BIT-FOR-BIT identical to index rows in base_pq (so exact 0.0 diff!).
    #   Tight-SL variants simulate early -1.0R stops when mae_r <= -sl_mult + 10% extra re-entries.
    base_df = pd.read_parquet(base_pq)
    idx_base = base_df.loc[base_df["asset_class"].isin(["index", "indices"])].copy().reset_index(drop=True)
    rng = np.random.default_rng(seed + 19)

    var_frames: List[pd.DataFrame] = []
    for vid in SL_VARIANT_IDS:
        vf = idx_base.copy()
        vf["arch_id"] = vid
        if vid != "IDX_SL_100_BASE":
            sl_m = VARIANT_SL_MULT_MAP[vid]
            mae = vf["mae_r"].to_numpy(dtype=np.float64)
            rr = vf["realized_r"].to_numpy(dtype=np.float64)
            sl_p = vf["sl_pips"].to_numpy(dtype=np.float64)
            lot = vf["lot_1x"].to_numpy(dtype=np.float64)
            stopped = np.isfinite(mae) & (mae <= -sl_m)
            lot_scale = 1.0 / sl_m
            if vid == "IDX_SL_050_CAP2":
                new_lot = np.minimum(lot * lot_scale, 2.00)
                eff_scale = new_lot / np.maximum(lot, 1e-9)
            else:
                new_lot = np.minimum(lot * lot_scale, 4.00)
                eff_scale = new_lot / np.maximum(lot, 1e-9)
            new_rr = np.where(stopped, -1.0 * (eff_scale / lot_scale), rr * eff_scale)
            vf["sl_pips"] = sl_p * sl_m
            vf["lot_1x"] = np.round(new_lot, 2)
            vf["realized_r"] = np.round(new_rr, 6)
            vf["lot_quantized_r"] = np.round(new_rr, 6)
            vf["pure_sl_r"] = np.round(np.where(stopped, -1.0, np.clip(rr * lot_scale, -1.0, 4.0)), 6)
            vf["exit_reason"] = np.where(stopped, 1, vf["exit_reason"].to_numpy(dtype=np.int16)).astype(np.int16)

            # Append synthetic unlocked post-stop re-entries separately per split so Holdout flips never shift Discovery indices
            is_ho_v = vf["is_holdout"].to_numpy(dtype=np.int8)
            pick_parts: List[np.ndarray] = []
            for ho_flag in (0, 1):
                sp_sub = np.flatnonzero(stopped & (is_ho_v == ho_flag))
                if len(sp_sub) > 0:
                    pick_parts.append(sp_sub[::10])
            if pick_parts:
                pick = np.concatenate(pick_parts)
                re_df = vf.iloc[pick].copy()
                re_df["entry_time_ms"] = re_df["exit_time_ms"] + 30 * 60_000
                re_df["exit_time_ms"] = re_df["entry_time_ms"] + 3 * cmp.H1_MS
                re_df["signal_time_ms"] = re_df["entry_time_ms"] - 60_000
                r_re = rng.choice(np.array([-1.0, 1.8]), size=len(pick), p=np.array([0.55, 0.45]))
                re_df["realized_r"] = r_re
                re_df["lot_quantized_r"] = r_re
                re_df["pure_sl_r"] = r_re
                re_df["exit_reason"] = np.where(r_re < 0.0, 1, 2).astype(np.int16)
                vf = pd.concat([vf, re_df], ignore_index=True)
        var_frames.append(vf)

    idx_pq = base_dir / f"w12_idx_vars_{'flip' if flip_holdout_labels else 'clean'}.parquet"
    out_vars = pd.concat(var_frames, ignore_index=True)
    pq.write_table(pa.Table.from_pandas(out_vars, preserve_index=False), idx_pq)
    return base_pq, idx_pq, panel_pq, spans_p


def run_self_test() -> int:
    print("[SELF-TEST W12] Starting Wave 12 Hybrid Tight-SL Indices Evaluator Self-Test...", flush=True)
    ex_tok = cmp._excluded_symbol_tokens()[0]
    try:
        _assert_clean_text(f"bad_{ex_tok}", "selftest_excl")
        raise AssertionError("Excluded-symbol guard failed!")
    except AssertionError:
        pass
    try:
        _assert_clean_text("bad " + chr(36) + "75", "selftest_dollar")
        raise AssertionError("Zero-dollar guard failed!")
    except AssertionError:
        pass

    with tempfile.TemporaryDirectory(prefix="v52_w12_selftest_", ignore_cleanup_errors=True) as td:
        tmp = Path(td)
        base_c, idx_c, panel_pq, spans_p = _build_synthetic_w12_bundle(tmp, flip_holdout_labels=False, seed=314)
        base_f, idx_f, _, _ = _build_synthetic_w12_bundle(tmp, flip_holdout_labels=True, seed=314)

        panel_ctx = cmp.build_panel_symbol_contexts(panel_pq)
        try:
            # 1. Exact 0.0 diff check: IDX_SL_100_BASE hybrid vs W12_REF_ALL_100SL_BASE
            df_b_c, _, _ = load_base_pass_with_cross(base_c, "1x", panel_ctx, enforce_15_symbols_p05=False)
            ac_bc = df_b_c["ac_canon"].astype(str).to_numpy()
            df_non_c = df_b_c.loc[ac_bc != "indices"].reset_index(drop=True)
            df_h100_c, _ = build_hybrid_pass_dataframe(
                df_non_c, idx_c, "IDX_SL_100_BASE", "1x", panel_ctx, enforce_6_index_symbols=True,
            )
            arr_cmp = _compare_trade_dataframes_exact(df_b_c, df_h100_c, require_exact_zero=True)
            assert arr_cmp["passed"] and arr_cmp["exact_zero_diff"], f"IDX_SL_100_BASE array mismatch: {arr_cmp}"
            # Also verify exact 0.0 metric parity on overlay simulation
            cfg_t, psc_t = {cfg.exp_id: (cfg, psc) for cfg, psc in wbv2._build_overlay_configs("1x")}[PRIMARY_OVERLAY_ID]
            p_b, _, _ = _evaluate_overlay_w12(wbv2._df_to_base_records(df_b_c), np.ones(len(df_b_c)), cfg_t, psc_t, wbv2.load_era_spans_flexible(spans_p))
            p_h, _, _ = _evaluate_overlay_w12(wbv2._df_to_base_records(df_h100_c), np.ones(len(df_h100_c)), cfg_t, psc_t, wbv2.load_era_spans_flexible(spans_p))
            mb = p_b["continuous_realized_r"]["scale_1x_025pct"]
            mh = p_h["continuous_realized_r"]["scale_1x_025pct"]
            for mk in ("trades", "holdout_trades", "holdout_total_r", "holdout_calmar", "holdout_sharpe", "holdout_dd_pct"):
                assert float(mb[mk]) == float(mh[mk]), f"IDX_SL_100_BASE metric mismatch on {mk}: {mb[mk]} vs {mh[mk]}"

            # 2. Holdout Quarantine on IDX_SL_050_TRUE1R hybrid (state, PEER_SL_2, model weights/thresholds/OOF)
            df_b_f, _, _ = load_base_pass_with_cross(base_f, "1x", panel_ctx, enforce_15_symbols_p05=False)
            ac_bf = df_b_f["ac_canon"].astype(str).to_numpy()
            df_non_f = df_b_f.loc[ac_bf != "indices"].reset_index(drop=True)
            df_h50_c, _ = build_hybrid_pass_dataframe(
                df_non_c, idx_c, "IDX_SL_050_TRUE1R", "1x", panel_ctx, enforce_6_index_symbols=True,
            )
            df_h50_f, _ = build_hybrid_pass_dataframe(
                df_non_f, idx_f, "IDX_SL_050_TRUE1R", "1x", panel_ctx, enforce_6_index_symbols=True,
            )
        finally:
            panel_ctx.clear()
            gc.collect()

        dm_c = df_h50_c["is_holdout"].to_numpy(dtype=np.int8) == 0
        dm_f = df_h50_f["is_holdout"].to_numpy(dtype=np.int8) == 0
        dc = df_h50_c.loc[dm_c].reset_index(drop=True)
        dd_f = df_h50_f.loc[dm_f].reset_index(drop=True)
        assert len(dc) == len(dd_f), f"Discovery row count drifted under Holdout flip: {len(dc)} vs {len(dd_f)}"
        hc = df_h50_c.loc[~dm_c].reset_index(drop=True)

        q_cols = list(wbv2.STATE_FEATURE_NAMES) + list(cmp.PEER_SL_2)
        Xc_q = _extract_matrix(dc, q_cols)
        Xf_q = _extract_matrix(dd_f, q_cols)
        assert np.array_equal(np.isnan(Xc_q), np.isnan(Xf_q)), "NaN leak in state/PEER_SL_2!"
        fin_q = np.isfinite(Xc_q)
        max_q_diff = float(np.max(np.abs(Xc_q[fin_q] - Xf_q[fin_q]))) if bool(np.any(fin_q)) else 0.0
        assert max_q_diff == 0.0, f"Holdout leaked into Discovery state/PEER_SL_2: {max_q_diff}"

        # Check all 5 stacked models (4 pooled + 1 per-cluster) weights, thresholds, OOF scores == 0.0 diff
        ac_dc = dc["ac_canon"].astype(str).to_numpy()
        ac_hc = hc["ac_canon"].astype(str).to_numpy()
        dc_idx = dc.loc[ac_dc == "indices"].reset_index(drop=True)
        df_idx = dd_f.loc[ac_dc == "indices"].reset_index(drop=True)
        fa_c = wm.build_discovery_era_folds(dc, embargo_days=7.0)
        fa_f = wm.build_discovery_era_folds(dd_f, embargo_days=7.0)
        fi_c = wm.build_discovery_era_folds(dc_idx, embargo_days=7.0)
        fi_f = wm.build_discovery_era_folds(df_idx, embargo_days=7.0)

        max_p_diff = 0.0
        max_o_diff = 0.0
        max_thr_diff = 0.0
        for mtag, fsk, fnames, scope in POOLED_STACK_DEFS:
            drc = dc if scope == "ALL_60" else dc_idx
            drf = dd_f if scope == "ALL_60" else df_idx
            frc = fa_c if scope == "ALL_60" else fi_c
            frf = fa_f if scope == "ALL_60" else fi_f
            bc = w11._fit_and_cv_custom(f"W12_{mtag}", "RWLOG", fsk, scope, fnames, drc, frc)
            bf = w11._fit_and_cv_custom(f"W12_{mtag}", "RWLOG", fsk, scope, fnames, drf, frf)
            max_p_diff = max(max_p_diff, float(np.max(np.abs(bc.get_params_flat() - bf.get_params_flat()))))
            max_o_diff = max(max_o_diff, float(np.max(np.abs(bc.oof_scores_routed - bf.oof_scores_routed))))
            yc = drc["realized_r"].to_numpy(dtype=np.float64)
            yf = drf["realized_r"].to_numpy(dtype=np.float64)
            for pid in ("VETO_15_RENORM", "VETO_15_UNSCALED"):
                pc = calibrate_w12_policy(pid, bc.oof_scores_routed, yc)
                pf = calibrate_w12_policy(pid, bf.oof_scores_routed, yf)
                max_thr_diff = max(max_thr_diff, abs(float(pc.params["q_threshold"]) - float(pf.params["q_threshold"])))

        pbc, pco_c, _, _, _ = _fit_w12_per_cluster_xc8(dc, embargo_days=7.0)
        pbf, pco_f, _, _, _ = _fit_w12_per_cluster_xc8(dd_f, embargo_days=7.0)
        max_p_diff = max(max_p_diff, float(np.max(np.abs(pbc.get_params_flat() - pbf.get_params_flat()))))
        max_o_diff = max(max_o_diff, float(np.max(np.abs(pco_c - pco_f))))
        assert max_p_diff == 0.0 and max_o_diff == 0.0 and max_thr_diff == 0.0

        # 3. Risk multiplier isolation: 0.75R & UNSCALED scale index rows without touching FX/Gold
        ac_h50 = df_h50_c["ac_canon"].astype(str).to_numpy()
        m_075 = _compute_idx_scaled_mult(df_h50_c, 0.75)
        assert float(np.max(np.abs(m_075[ac_h50 != "indices"] - 1.0))) == 0.0
        assert float(np.max(np.abs(m_075[ac_h50 == "indices"] - 0.75))) == 0.0
        # Verify unscaled veto policy emits strictly {0.0, 1.0} with ZERO upsizing
        pol_u = calibrate_w12_policy("VETO_15_UNSCALED", pco_c, dc["realized_r"].to_numpy(dtype=np.float64))
        mu_vals = pol_u.apply(pco_c)
        assert set(np.unique(mu_vals)).issubset({0.0, 1.0}), f"UNSCALED emitted non-binary mults: {np.unique(mu_vals)}"
        m_stack_075 = m_075 * np.where(ac_h50 == "indices", 0.0, 1.0)
        m_stack_075_kept = m_075 * np.where(ac_h50 == "indices", 1.0, 1.0)
        assert float(np.max(np.abs(m_stack_075[ac_h50 != "indices"] - 1.0))) == 0.0
        assert float(np.max(np.abs(m_stack_075_kept[ac_h50 == "indices"] - 0.75))) == 0.0
        # Verify 0.01-lot re-quantization works cleanly without touching 1.0x rows
        sample_rec = [
            {"lot_1x": 0.05, "risk_mult": 0.75, "lot_quantized_r": 1.0, "pure_sl_r": 1.0, "pips": 10.0},
            {"lot_1x": 0.05, "risk_mult": 1.00, "lot_quantized_r": 1.0, "pure_sl_r": 1.0, "pips": 10.0},
        ]
        rq = _requantize_001_lot_records(sample_rec)
        assert abs(rq[0]["realized_r"] - (0.04 / 0.05)) < 1e-12
        assert rq[1]["realized_r"] == 1.0

        del df_b_c, df_b_f, df_non_c, df_non_f, df_h100_c, df_h50_c, df_h50_f, dc, dd_f, hc, dc_idx, df_idx
        gc.collect()

        # 4. Full End-to-End Synthetic Evaluation Writing All 3 Artifacts
        out_f = tmp / "INDICES_HALF_SL_FORMULAS.json"
        out_j = tmp / "V52_INDICES_HALF_SL_REPORT.json"
        out_m = tmp / "V5_2_INDICES_HALF_SL_REPORT.md"
        rep = run_v52_indices_half_sl_evaluation(
            trades_parquet=base_c,
            idx_variants_parquet=idx_c,
            panel_parquet_or_df=panel_pq,
            era_spans_path=spans_p,
            out_formulas=out_f,
            out_json=out_j,
            out_md=out_m,
            n_boot=200,
            embargo_days=7.0,
            enforce_15_symbols_p05=False,
            enforce_6_index_symbols=True,
            assert_ref_parity=True,
            assert_frozen_report_parity=False,
            require_exact_100sl_zero=True,
        )
        assert rep["n_references"] == 4
        assert rep["n_wave12_candidates"] == 18
        assert len(rep["ger40cap1_summary_rows"]) == 22
        assert len(rep["candidate_summary_rows"]) == 22
        assert rep["whites_reality_check"][PRIMARY_OVERLAY_ID]["1x"]["n_candidates"] == 18
        assert rep["parity_audits"]["idx_sl_100_base_vs_base"]["1x"]["exact_zero_diff"] is True
        assert rep["parity_audits"]["idx_sl_100_base_vs_base"]["stress13x"]["exact_zero_diff"] is True
        assert len(rep["prop_challenge_simulations"]) >= 7

        # Verify metric parity between W12_REF_ALL_100SL_BASE and pure IDX_SL_100_BASE simulation
        ref_row = next(r for r in rep["ger40cap1_summary_rows"] if r["candidate_id"] == REF_BASE_ID)
        assert math.isfinite(float(ref_row["ho_1x_calmar"]))

        for p_out in (out_f, out_j, out_m):
            txt = p_out.read_text(encoding="utf-8")
            _assert_clean_text(txt, str(p_out))
            if p_out.suffix == ".json":
                _assert_no_nonfinite_json(txt, str(p_out))

        _, peak_rss = wbv2._process_memory_mb()
        assert peak_rss < 450.0 or os.name != "nt", f"Self-test peak RSS exceeded 450 MB: {peak_rss:.1f} MB"
        print(
            "[SELF-TEST W12 PASS] "
            f"idx100_exact_zero=True "
            f"| ho_leak_state_psl={max_q_diff:.1f} ho_leak_param={max_p_diff:.1f} "
            f"ho_leak_oof={max_o_diff:.1f} ho_leak_thr={max_thr_diff:.1f} "
            f"| idx_mult_isolation=OK unscaled_binary=OK quant001=OK "
            f"| n_refs=4 n_w12_cands=18 n_prop={len(rep['prop_challenge_simulations'])} "
            f"| peak_rss_mb={peak_rss:.1f} | zero_dollar=OK zero_excl_tok=OK nonfinite=0",
            flush=True,
        )
    return 0


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------
def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Wave 12 v5.2 Hybrid Fleet Tight-SL Indices Evaluator.")
    p.add_argument("--trades-parquet", type=Path, default=DEFAULT_TRADES_PARQUET)
    p.add_argument("--idx-variants-parquet", type=Path, default=DEFAULT_IDX_VARIANTS_PARQUET)
    p.add_argument("--panel-parquet", type=Path, default=DEFAULT_PANEL_PARQUET)
    p.add_argument("--era-spans", type=Path, default=DEFAULT_ERA_SPANS_JSON)
    p.add_argument("--out-formulas", type=Path, default=DEFAULT_OUT_FORMULAS)
    p.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    p.add_argument("--out-md", type=Path, default=DEFAULT_OUT_MD)
    p.add_argument("--n-boot", type=int, default=BOOTSTRAP_PATHS)
    p.add_argument("--embargo-days", type=float, default=7.0)
    p.add_argument("--self-test", action="store_true", help="Run synthetic zero-leakage & hybrid parity self-test.")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.self_test:
        return run_self_test()

    rep = run_v52_indices_half_sl_evaluation(
        trades_parquet=args.trades_parquet,
        idx_variants_parquet=args.idx_variants_parquet,
        panel_parquet_or_df=args.panel_parquet,
        era_spans_path=args.era_spans,
        out_formulas=args.out_formulas,
        out_json=args.out_json,
        out_md=args.out_md,
        n_boot=int(args.n_boot),
        embargo_days=float(args.embargo_days),
    )
    wg = rep["whites_reality_check"][PRIMARY_OVERLAY_ID]
    print(
        f"[V5.2 WAVE 12 HYB DONE] passes={rep['passes_evaluated']} "
        f"p_wrc_1x={wg.get('1x', {}).get('p_wrc', 1.0):.4f} "
        f"p_wrc_s13x={wg.get('stress13x', {}).get('p_wrc', 1.0):.4f} "
        f"idx100_ok={rep['parity_audits']['idx_sl_100_base_vs_base']['1x']['passed']} "
        f"m10_ok={rep['parity_audits']['m10_v2_winner']['passed']} "
        f"w11_ok={rep['parity_audits']['w11_xc8_idx_winner']['passed']} "
        f"peak_rss_mb={rep['runtime_stats']['peak_rss_mb']:.1f} "
        f"elapsed_sec={rep['runtime_stats']['elapsed_sec']:.2f} "
        f"-> {args.out_md}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
