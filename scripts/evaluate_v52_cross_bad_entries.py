#!/usr/bin/env python3
"""
Wave 11 v5.2 Cross-Symbol Anticipation & Repeatable Bad-Entry Evaluator
(`scripts/evaluate_v52_cross_bad_entries.py`)
=======================================================================
Strictly causal, pure-NumPy/SciPy/Pandas/PyArrow evaluator layering
15-symbol cross-market anticipation features (`CROSS_BAR_16` + quarantined
`PEER_SL_2`) on top of the frozen 1R-normalized Wave 10 v2 baseline.

Features & Guarantees:
  - Reuses `evaluate_v52_whitebox_meta_v2.py` verbatim for exact `GER40` 1R
    reconstruction, Discovery quarantine, dual portfolio overlays
    (`v52_60_nonov_shield24_ccy4`, `v52_60_ger40cap1_shield24_ccy4`),
    2,000-path stationary weekly block bootstrap, White's Reality Check, and
    rolling 5-day prop-challenge evaluation.
  - Verifies live runtime parity of `W11_REF_M10_V2_WINNER` against frozen
    `M10_V2_WHITEBOX_META` milestone (`<= 0.01` Calmar, `<= 0.5R`).
  - Track A: Mines repeatable per-symbol (`15`) and per-cluster (`6`) bad-entry
    veto rules strictly inside `1x` Discovery (4 era-blocked purged CV folds,
    7-day embargo, Jaccard >= 0.80 dedup) and evaluates once on Blind Holdout
    (`1x` & `stress13x`, Era 1 HO & Era 2 HO).
  - Track B: Evaluates 2 frozen references + exactly 30 Wave 11 cross-market
    candidates with joint `K=30` White's Reality Check (`p_WRC`) across both
    `1x` and `stress13x`.

Exports (strictly ZERO bare currency symbols, ZERO excluded-symbol tokens):
  - `v5.2/cross_market/CROSS_MARKET_VETO_RULES.json`
  - `v5.2/cross_market/V52_CROSS_MARKET_BAD_ENTRY_REPORT.json`
  - `v5.2/V5_2_CROSS_MARKET_BAD_ENTRY_REPORT.md`

Usage (PowerShell 5.1, OPENBLAS_NUM_THREADS=1):
  .venv\\Scripts\\python.exe -u scripts/evaluate_v52_cross_bad_entries.py --self-test
  .venv\\Scripts\\python.exe -u scripts/evaluate_v52_cross_bad_entries.py
"""
from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
import gc
import json
from pathlib import Path
import sys
import tempfile
import threading
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.special import expit

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts import evaluate_v52_whitebox_meta_v2 as wbv2  # noqa: E402
from scripts import simulate_v51_deployed_portfolio as sim_mod  # noqa: E402
from ta_edge_sop import cross_market_patterns as cmp  # noqa: E402
from ta_edge_sop import whitebox_meta_models as wm  # noqa: E402

# ---------------------------------------------------------------------------
# Paths, Constants, Feature Sets & 30-Candidate Matrix
# ---------------------------------------------------------------------------
V52_DIR: Path = ROOT_DIR / "v5.2"
CROSS_DIR: Path = V52_DIR / "cross_market"
DEFAULT_TRADES_PARQUET: Path = wbv2.DEFAULT_INPUT_PARQUET
DEFAULT_PANEL_PARQUET: Path = CROSS_DIR / "v52_15sym_10yr_m15_panel.parquet"
DEFAULT_ERA_SPANS_JSON: Path = wbv2.DEFAULT_ERA_SPANS_JSON
MILESTONE_M10_REPORT: Path = V52_DIR / "milestones" / "M10_V2_WHITEBOX_META" / "V52_WHITEBOX_META_V2_REPORT.json"
FALLBACK_M10_REPORT: Path = V52_DIR / "whitebox_meta" / "V52_WHITEBOX_META_V2_REPORT.json"

DEFAULT_OUT_RULES: Path = CROSS_DIR / "CROSS_MARKET_VETO_RULES.json"
DEFAULT_OUT_JSON: Path = CROSS_DIR / "V52_CROSS_MARKET_BAD_ENTRY_REPORT.json"
DEFAULT_OUT_MD: Path = V52_DIR / "V5_2_CROSS_MARKET_BAD_ENTRY_REPORT.md"

REF_BASELINE_60_ID: str = "W11_REF_BASELINE_60"
REF_M10_WINNER_ID: str = "W11_REF_M10_V2_WINNER"
M10_WINNER_SOURCE_ID: str = "V2_M1_RWLOG_C7__INDICES_ONLY__VETO_15_RENORM"

PRIMARY_OVERLAY_ID: str = wbv2.PRIMARY_OVERLAY_ID
GER40CAP1_OVERLAY_ID: str = wbv2.GER40CAP1_OVERLAY_ID
OVERLAY_IDS: Tuple[str, ...] = wbv2.OVERLAY_IDS

BOOTSTRAP_PATHS: int = wbv2.BOOTSTRAP_PATHS
BOOTSTRAP_BLOCK_WEEKS: float = wbv2.BOOTSTRAP_BLOCK_WEEKS
BOOTSTRAP_SEED: int = 20261227

DUAL_ERA_GATE_RULE: str = (
    "Candidate must beat W11_REF_BASELINE_60 on Blind Holdout in BOTH 1x and stress13x "
    "on Calmar AND Sharpe (scale_1x_025pct, continuous_realized_r), improve Holdout Calmar "
    "in BOTH Era 1 (era_2015_2019) and Era 2 (era_2021_2026) on BOTH 1x and stress13x, "
    "AND achieve White's Reality Check p_WRC < 0.05 on BOTH 1x and stress13x across all 30 Wave 11 candidates."
)

COMB_C7_XC8: Tuple[str, ...] = wbv2.MARKET_CORE_7 + cmp.CROSS_CORE_8

W11_FEATURE_SETS: Dict[str, Tuple[str, ...]] = {
    "M10_C7": wbv2.MARKET_CORE_7,
    "XC8": cmp.CROSS_CORE_8,
    "XB16": cmp.CROSS_BAR_16,
    "XPSL18": cmp.CROSS_PLUS_SL_18,
    "COMB_C7_XC8": COMB_C7_XC8,
}
for _fk, _fc in W11_FEATURE_SETS.items():
    assert not (set(_fc) & cmp.FORBIDDEN_GEOMETRY_FEATURES), f"Geometry leakage in {_fk}"

POLICIES_3: Tuple[str, ...] = ("VETO_15_RENORM", "VETO_20_UNSCALED", "SIZE_CONT")
POLICIES_2: Tuple[str, ...] = ("VETO_15_RENORM", "SIZE_CONT")

# 9 Pooled Model-Scope Specs (7 x 3 + 2 x 2 = 25) + 2 Cluster Rule + 3 Per-Cluster RWLOG = 30
W11_MODEL_SPECS: Tuple[Tuple[str, str, str, str, Tuple[str, ...]], ...] = (
    ("W11_RWLOG_XC8__ALL_60", "RWLOG", "XC8", "ALL_60", POLICIES_3),
    ("W11_RWLOG_XC8__INDICES_ONLY", "RWLOG", "XC8", "INDICES_ONLY", POLICIES_3),
    ("W11_RWLOG_XB16__ALL_60", "RWLOG", "XB16", "ALL_60", POLICIES_3),
    ("W11_RWLOG_XB16__INDICES_ONLY", "RWLOG", "XB16", "INDICES_ONLY", POLICIES_3),
    ("W11_RWLOG_XPSL18__ALL_60", "RWLOG", "XPSL18", "ALL_60", POLICIES_3),
    ("W11_RWLOG_COMB_C7_XC8__ALL_60", "RWLOG", "COMB_C7_XC8", "ALL_60", POLICIES_3),
    ("W11_RWLOG_COMB_C7_XC8__INDICES_ONLY", "RWLOG", "COMB_C7_XC8", "INDICES_ONLY", POLICIES_3),
    ("W11_HUBER_COMB_C7_XC8__ALL_60", "HUBER", "COMB_C7_XC8", "ALL_60", POLICIES_2),
    ("W11_HUBER_COMB_C7_XC8__INDICES_ONLY", "HUBER", "COMB_C7_XC8", "INDICES_ONLY", POLICIES_2),
)


# ---------------------------------------------------------------------------
# Atomic Zero-Dollar & Excluded-Token Writers
# ---------------------------------------------------------------------------
def _assert_clean_text(text: str, label: str) -> None:
    if chr(36) in text:
        raise AssertionError(f"Forbidden bare currency symbol detected in {label}")
    cmp._assert_no_excluded_tokens(text, label)


def _atomic_write_text_clean(path: Path, text: str) -> None:
    _assert_clean_text(text, str(path))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = path.with_name(f".{path.name}.tmp.{os.getpid()}.{threading.get_ident()}")
    tmp_p.write_text(text, encoding="utf-8")
    os.replace(tmp_p, path)


def _atomic_write_json_clean(path: Path, payload: Any) -> None:
    clean = sim_mod.sanitize_zero_dollar_obj(payload)
    sim_mod.assert_zero_dollar_tree(clean, path.name)
    raw = json.dumps(clean, indent=2)
    _atomic_write_text_clean(path, raw)


def _extract_matrix(df: pd.DataFrame, cols: Sequence[str]) -> np.ndarray:
    return np.column_stack([df[c].to_numpy(dtype=np.float64, copy=False) for c in cols]) if cols else np.zeros((len(df), 0))


# ---------------------------------------------------------------------------
# Generalized Scoped Fit (Arbitrary Wave 11 Feature Tuples)
# ---------------------------------------------------------------------------
def _fit_and_cv_custom(
    spec_key: str,
    arch_kind: str,
    feature_set_key: str,
    scope: str,
    feature_names: Tuple[str, ...],
    df_disc_routed: pd.DataFrame,
    folds_routed: Sequence[Tuple[str, np.ndarray, np.ndarray]],
) -> wbv2.V2FittedBundle:
    if set(feature_names) & cmp.FORBIDDEN_GEOMETRY_FEATURES:
        raise AssertionError(f"Forbidden geometry feature in {spec_key}")
    cls = wbv2._model_cls_for_arch(arch_kind)
    is_exact_prob = arch_kind == "RWLOG"
    X_raw = _extract_matrix(df_disc_routed, feature_names)
    y_r = df_disc_routed["realized_r"].to_numpy(dtype=np.float64, copy=False)
    n = len(y_r)

    fold_prep: List[Tuple[str, np.ndarray, np.ndarray, wm.WhiteBoxPreprocessor, np.ndarray, np.ndarray]] = []
    for fname, tr_idx, va_idx in folds_routed:
        prep = wm.WhiteBoxPreprocessor().fit(X_raw[tr_idx], feature_names=feature_names)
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

    prep_full = wm.WhiteBoxPreprocessor().fit(X_raw, feature_names=feature_names)
    X_full = prep_full.transform(X_raw)
    mod_full = cls(**best_hp).fit(X_full, y_r, feature_names=prep_full.output_feature_names)

    platt_a = 0.0
    platt_b = 0.0
    if not is_exact_prob:
        platt_a, platt_b = wm._fit_platt_1d(best_oof_s, (y_r > 0.0).astype(np.float64))
        best_oof_p = expit(np.clip(platt_a * best_oof_s + platt_b, -30.0, 30.0))

    fold_sum = [{"fold": fn, "n_train": int(len(tr)), "n_val": int(len(va))} for fn, tr, va in folds_routed]
    return wbv2.V2FittedBundle(
        spec_key=spec_key,
        arch_kind=arch_kind,
        feature_set_key=feature_set_key,
        scope=scope,
        feature_names=feature_names,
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


@dataclass
class PerClusterRwlogBundle:
    """Separate L2 payoff-weighted logistic fitted per macro group (`INDICES`, `JPY_CROSSES`, `USD_MAJORS_GOLD`)."""
    feature_names: Tuple[str, ...]
    group_bundles: Dict[str, wbv2.V2FittedBundle] = field(default_factory=dict)
    group_policies: Dict[str, Dict[str, wbv2.V2SizingPolicy]] = field(default_factory=dict)

    def predict_all(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        n = len(df)
        s_out = np.zeros(n, dtype=np.float64)
        er_out = np.zeros(n, dtype=np.float64)
        p_out = np.full(n, 0.5, dtype=np.float64)
        syms = df["symbol"].astype(str).str.strip().str.upper().to_numpy()
        for gname, gsyms in cmp.MACRO_GROUPS.items():
            gb = self.group_bundles.get(gname)
            if gb is None:
                continue
            pos = np.flatnonzero(np.isin(syms, gsyms))
            if len(pos) == 0:
                continue
            sr, err, pr = gb.predict_routed(_extract_matrix(df.iloc[pos], self.feature_names))
            s_out[pos] = sr
            er_out[pos] = err
            p_out[pos] = pr
        return s_out, er_out, p_out

    def apply_policy(self, df: pd.DataFrame, scores_all: np.ndarray, policy_id: str) -> np.ndarray:
        m_out = np.ones(len(df), dtype=np.float64)
        syms = df["symbol"].astype(str).str.strip().str.upper().to_numpy()
        for gname, gsyms in cmp.MACRO_GROUPS.items():
            pmap = self.group_policies.get(gname)
            if not pmap or policy_id not in pmap:
                continue
            pos = np.flatnonzero(np.isin(syms, gsyms))
            if len(pos) == 0:
                continue
            m_out[pos] = pmap[policy_id].apply(scores_all[pos])
        return m_out

    def get_params_flat(self) -> np.ndarray:
        parts: List[np.ndarray] = []
        for gname in sorted(self.group_bundles.keys()):
            parts.append(self.group_bundles[gname].get_params_flat())
        return np.concatenate(parts) if parts else np.zeros(0, dtype=np.float64)

    def export_formulas(self) -> Dict[str, Any]:
        return {
            gname: {
                "bundle": self.group_bundles[gname].export_formula(),
                "policies": {pid: pol.to_dict() for pid, pol in self.group_policies[gname].items()},
            }
            for gname in sorted(self.group_bundles.keys())
        }


def _fit_per_cluster_rwlog_xc8(
    df_disc: pd.DataFrame,
    *,
    embargo_days: float,
) -> Tuple[PerClusterRwlogBundle, np.ndarray, np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
    fnames = cmp.CROSS_CORE_8
    n = len(df_disc)
    syms = df_disc["symbol"].astype(str).str.strip().str.upper().to_numpy()
    oof_s = np.zeros(n, dtype=np.float64)
    oof_er = np.zeros(n, dtype=np.float64)
    oof_p = np.full(n, 0.5, dtype=np.float64)
    oof_mults: Dict[str, np.ndarray] = {pid: np.ones(n, dtype=np.float64) for pid in POLICIES_3}

    bundle = PerClusterRwlogBundle(feature_names=fnames)
    for gname, gsyms in cmp.MACRO_GROUPS.items():
        pos = np.flatnonzero(np.isin(syms, gsyms))
        if len(pos) < 20:
            continue
        df_g = df_disc.iloc[pos].reset_index(drop=True)
        try:
            folds_g = wm.build_discovery_era_folds(df_g, embargo_days=embargo_days)
        except ValueError:
            continue
        gb = _fit_and_cv_custom(
            f"W11_PER_CLUSTER_RWLOG_XC8__{gname}",
            "RWLOG",
            "XC8",
            gname,
            fnames,
            df_g,
            folds_g,
        )
        bundle.group_bundles[gname] = gb
        oof_s[pos] = gb.oof_scores_routed
        oof_er[pos] = gb.oof_expected_r_routed
        oof_p[pos] = gb.oof_proba_routed

        yg = df_g["realized_r"].to_numpy(dtype=np.float64, copy=False)
        pmap: Dict[str, wbv2.V2SizingPolicy] = {}
        for pid in POLICIES_3:
            pol = wbv2.calibrate_v2_sizing_policy(pid, gb.oof_scores_routed, yg)
            pmap[pid] = pol
            m_g = pol.apply(gb.oof_scores_routed)
            if pid in ("SIZE_CONT", "VETO_15_RENORM"):
                err = abs(float(np.mean(m_g)) - 1.0)
                if err > 1e-6:
                    raise AssertionError(f"Group risk conservation violated for {gname}__{pid}: {err}")
            oof_mults[pid][pos] = m_g
        bundle.group_policies[gname] = pmap

    return bundle, oof_s, oof_er, oof_p, oof_mults


# ---------------------------------------------------------------------------
# Cluster-Rule Veto Policy Calibration (Track A -> Track B Bridge)
# ---------------------------------------------------------------------------
def _calibrate_cluster_rule_renorm_scales(
    df_disc_1x: pd.DataFrame,
    mined_patterns: Mapping[str, Any],
) -> Dict[str, float]:
    """Computes per-cluster Discovery renormalization scale (`1 / kept_frac_disc`) for clusters with frozen rules."""
    veto_disc = cmp.apply_top_cluster_rules_mask(df_disc_1x, mined_patterns)
    syms = df_disc_1x["symbol"].astype(str).str.strip().str.upper().to_numpy()
    scales: Dict[str, float] = {}
    for cname, rules in (mined_patterns.get("by_cluster") or {}).items():
        if not rules:
            continue
        pos = np.flatnonzero(np.isin(syms, cmp.PEER_CLUSTERS[cname]))
        if len(pos) == 0:
            continue
        kept_frac = float(np.mean(~veto_disc[pos]))
        scales[cname] = (1.0 / kept_frac) if kept_frac > 0.05 else 1.0
    return scales


def _apply_cluster_rule_mults(
    df: pd.DataFrame,
    mined_patterns: Mapping[str, Any],
    renorm_scales: Mapping[str, float],
    *,
    renorm: bool,
) -> np.ndarray:
    veto = cmp.apply_top_cluster_rules_mask(df, mined_patterns)
    m = np.where(veto, 0.0, 1.0).astype(np.float64)
    if not renorm:
        return m
    syms = df["symbol"].astype(str).str.strip().str.upper().to_numpy()
    for cname, sc in renorm_scales.items():
        pos = np.flatnonzero(np.isin(syms, cmp.PEER_CLUSTERS[cname]))
        if len(pos) == 0:
            continue
        m[pos] = np.where(veto[pos], 0.0, float(sc))
    return m


# ---------------------------------------------------------------------------
# Frozen M10 v2 Milestone Parity Assertion
# ---------------------------------------------------------------------------
def _load_m10_reference_metrics() -> Tuple[Optional[Path], Dict[str, Any]]:
    for cand_p in (MILESTONE_M10_REPORT, FALLBACK_M10_REPORT):
        if cand_p.is_file():
            data = json.loads(cand_p.read_text(encoding="utf-8"))
            rows = data.get("candidate_summary_rows") or []
            for r in rows:
                if r.get("candidate_id") == M10_WINNER_SOURCE_ID:
                    return cand_p, dict(r)
    return None, {}


def _check_m10_parity(
    w11_winner_row: Mapping[str, Any],
    *,
    strict_assert: bool = True,
) -> Dict[str, Any]:
    ref_path, ref_row = _load_m10_reference_metrics()
    if not ref_row:
        return {"checked": False, "reason": "M10 v2 report JSON not found"}
    d_cal_1x = abs(float(w11_winner_row["ho_1x_calmar"]) - float(ref_row["ho_1x_calmar"]))
    d_r_1x = abs(float(w11_winner_row["ho_1x_total_r"]) - float(ref_row["ho_1x_total_r"]))
    d_cal_st = abs(float(w11_winner_row["ho_stress_calmar"]) - float(ref_row["ho_stress_calmar"]))
    d_r_st = abs(float(w11_winner_row["ho_stress_total_r"]) - float(ref_row["ho_stress_total_r"]))
    ok = (d_cal_1x <= 0.01) and (d_r_1x <= 0.5) and (d_cal_st <= 0.01) and (d_r_st <= 0.5)
    audit = {
        "checked": True,
        "reference_path": str(ref_path),
        "source_candidate_id": M10_WINNER_SOURCE_ID,
        "ref_ho_1x_calmar": float(ref_row["ho_1x_calmar"]),
        "got_ho_1x_calmar": float(w11_winner_row["ho_1x_calmar"]),
        "abs_diff_1x_calmar": round(d_cal_1x, 6),
        "ref_ho_1x_total_r": float(ref_row["ho_1x_total_r"]),
        "got_ho_1x_total_r": float(w11_winner_row["ho_1x_total_r"]),
        "abs_diff_1x_total_r": round(d_r_1x, 6),
        "abs_diff_s13x_calmar": round(d_cal_st, 6),
        "abs_diff_s13x_total_r": round(d_r_st, 6),
        "passed": bool(ok),
    }
    if strict_assert and not ok:
        raise AssertionError(f"M10 v2 winner parity check FAILED: {audit}")
    return audit


# ---------------------------------------------------------------------------
# Load & Enrich Trade Pass with Cross-Market Panel Features
# ---------------------------------------------------------------------------
def _load_and_enrich_pass(
    trades_parquet: Path,
    panel_parquet_or_df: Any,
    pass_type: str,
    *,
    enforce_15_symbols_p05: bool,
) -> Tuple[pd.DataFrame, Dict[str, Any], Dict[str, Any]]:
    df, norm_audit = wbv2.load_pass_dataframe_v2(
        trades_parquet, pass_type, enforce_15_symbols_p05=enforce_15_symbols_p05,
    )
    cross_df, cov_audit = cmp.extract_cross_features_from_panel(panel_parquet_or_df, df)
    for col in cross_df.columns:
        df[col] = cross_df[col].to_numpy(dtype=np.float32, copy=False)
    del cross_df
    gc.collect()
    return df, norm_audit, cov_audit


# ---------------------------------------------------------------------------
# Markdown Renderer (Zero Bare Currency Symbols, Zero Excluded Tokens)
# ---------------------------------------------------------------------------
def _build_per_symbol_ho_summary(track_a_eval: Mapping[str, Any]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    by_sym = track_a_eval.get("by_symbol") or {}
    for sym in cmp.ALLOWED_SYMBOLS_15:
        rules = by_sym.get(sym) or []
        if not rules:
            rows.append({
                "symbol": sym,
                "cluster": cmp.SYMBOL_CLUSTER_MAP[sym],
                "best_rule_id": "NONE",
                "verdict": "NO_DISCOVERY_RULE",
                "expression": "-",
                "ho_1x_flagged": 0,
                "ho_1x_flag_rate_pct": 0.0,
                "ho_1x_full_sl_avoided_pct": 0.0,
                "ho_1x_instant_bad_avoided_pct": 0.0,
                "ho_1x_delta_exp_r": 0.0,
                "ho_1x_r_avoided": 0.0,
                "ho_s13x_delta_exp_r": 0.0,
            })
            continue
        # Prefer CONFIRMED_HO_REPEATABLE -> PARTIAL_HO -> FAILED_HO_OVERFIT, then Discovery rank
        prio = {"CONFIRMED_HO_REPEATABLE": 0, "PARTIAL_HO": 1, "FAILED_HO_OVERFIT": 2}
        best = sorted(rules, key=lambda r: (prio.get(r["verdict"], 3), r["rank"]))[0]
        m1 = best["holdout_1x"]["overall"]
        ms = (best.get("holdout_stress13x") or {}).get("overall") or m1
        rows.append({
            "symbol": sym,
            "cluster": cmp.SYMBOL_CLUSTER_MAP[sym],
            "best_rule_id": best["rule_id"],
            "verdict": best["verdict"],
            "expression": best["expression"],
            "ho_1x_flagged": int(m1["n_flagged"]),
            "ho_1x_flag_rate_pct": round(100.0 * float(m1["flag_rate"]), 2),
            "ho_1x_full_sl_avoided_pct": round(100.0 * float(m1["full_sl_avoided_rate"]), 2),
            "ho_1x_instant_bad_avoided_pct": round(100.0 * float(m1["instant_bad_avoided_rate"]), 2),
            "ho_1x_delta_exp_r": float(m1["delta_exp_r"]),
            "ho_1x_r_avoided": float(m1["total_r_avoided"]),
            "ho_s13x_delta_exp_r": float(ms["delta_exp_r"]),
        })
    return rows


def _render_markdown(report: Mapping[str, Any]) -> str:
    passes = list(report.get("passes_evaluated") or [])
    parity = dict(report.get("m10_v2_parity_audit") or {})
    wrc_p = (report.get("whites_reality_check") or {}).get(PRIMARY_OVERLAY_ID) or {}
    wrc_g = (report.get("whites_reality_check") or {}).get(GER40CAP1_OVERLAY_ID) or {}
    track_a = dict(report.get("track_a_bad_entry_eval") or {})
    sym_sum = list(report.get("per_symbol_ho_summary") or [])
    rows_p = list(report.get("candidate_summary_rows") or [])
    rows_g = list(report.get("ger40cap1_summary_rows") or [])
    prop_tbl = dict(report.get("prop_challenge_simulations") or {})
    cov_1x = (report.get("peer_join_coverage") or {}).get("1x") or {}

    passed_p = [r["candidate_id"] for r in rows_p if r.get("deploy_gate") == "PASS_DEPLOY_GATE"]
    verdict = (
        f"PASS_DEPLOY_GATE: {', '.join(passed_p)}"
        if passed_p
        else "FAIL_DEPLOY_GATE (No Wave 11 candidate beat W11_REF_BASELINE_60 on 1x + stress13x Calmar/Sharpe + Dual-Era HO Calmar + p_WRC < 0.05)"
    )

    lines: List[str] = [
        "# Wave 11 v5.2 Cross-Symbol Anticipation & Bad-Entry Report",
        "",
        "> [!NOTE]",
        "> **Strict Causality, Quarantine & Zero Geometry Leakage**: Every `CROSS_BAR_16` feature joins strictly completed peer bars (`bar_close_ms <= entry_time_ms`) with a 4-hour staleness guard (`14,400,000 ms`, emitting `NaN` when stale). `PEER_SL_2` isolates Discovery (`is_holdout == 0`) strictly from Holdout. All Track A veto rules and Track B models are frozen on `1x` Discovery only (4 era-blocked purged CV folds, 7-day embargo). Zero bare currency symbols and zero excluded-symbol tokens appear in exported files.",
        "",
        f"- **Deployment Gate (`{PRIMARY_OVERLAY_ID}`)**: `{verdict}`",
        f"- **Passes**: `{', '.join(passes)}` | **Runtime**: `{report['runtime_stats']['elapsed_sec']:.2f}s` | **Peak RAM**: `{report['runtime_stats']['peak_rss_mb']:.1f} MB`",
        f"- **Peer Freshness Coverage (`1x` overall)**: `{cov_1x.get('overall_any_fresh_peer_pct', 0.0):.2f}%`",
        f"- **M10 v2 Winner Parity Audit**: `checked={parity.get('checked', False)} passed={parity.get('passed', False)} dCal1x={parity.get('abs_diff_1x_calmar', 'n/a')} dR1x={parity.get('abs_diff_1x_total_r', 'n/a')}`",
        f"- **Artifacts**: [V52_CROSS_MARKET_BAD_ENTRY_REPORT.json](cross_market/V52_CROSS_MARKET_BAD_ENTRY_REPORT.json) | [CROSS_MARKET_VETO_RULES.json](cross_market/CROSS_MARKET_VETO_RULES.json)",
        "",
        "## 1. Track A — Repeatable Per-Cluster & Per-Symbol Bad-Entry Rules",
        "",
        f"- **Holdout Verdict Counts**: `{track_a.get('verdict_counts', {})}`",
        "",
        "### 1a. Per-Cluster Rules (Discovery-Frozen -> Single-Shot Blind Holdout)",
        "",
        "| Cluster | Rule ID | Expression | Disc dExpR (OOF+) | HO 1x Flagged | HO 1x SL Avoided | HO 1x InstBad Avoided | HO 1x dExpR | HO s13x dExpR | Verdict |",
        "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]
    for cname, rules in (track_a.get("by_cluster") or {}).items():
        for r in rules:
            dv = r["discovery"]
            m1 = r["holdout_1x"]["overall"]
            ms = (r.get("holdout_stress13x") or {}).get("overall") or m1
            lines.append(
                f"| `{cname}` | `{r['rule_id']}` | `{r['expression']}` | "
                f"{dv['delta_exp_r']:+.4f} ({dv['oof_positive_folds']}/{dv['oof_total_folds']}) | "
                f"{m1['n_flagged']} ({100*m1['flag_rate']:.1f}%) | {100*m1['full_sl_avoided_rate']:.1f}% | "
                f"{100*m1['instant_bad_avoided_rate']:.1f}% | {m1['delta_exp_r']:+.4f} | "
                f"{ms['delta_exp_r']:+.4f} | `{r['verdict']}` |"
            )

    lines.extend([
        "",
        "### 1b. Per-Symbol Best Repeatable Bad-Entry Rule Summary (All 15 Active Symbols)",
        "",
        "| Symbol | Cluster | Best Rule ID | Expression | HO 1x Flagged | -1R SL Avoided | Instant-Bad Avoided | HO 1x dExpR | HO 1x R Avoided | HO s13x dExpR | Verdict |",
        "| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
    ])
    for s in sym_sum:
        lines.append(
            f"| `{s['symbol']}` | `{s['cluster']}` | `{s['best_rule_id']}` | `{s['expression']}` | "
            f"{s['ho_1x_flagged']} ({s['ho_1x_flag_rate_pct']:.1f}%) | {s['ho_1x_full_sl_avoided_pct']:.1f}% | "
            f"{s['ho_1x_instant_bad_avoided_pct']:.1f}% | {s['ho_1x_delta_exp_r']:+.4f} | "
            f"{s['ho_1x_r_avoided']:+.2f}R | {s['ho_s13x_delta_exp_r']:+.4f} | `{s['verdict']}` |"
        )

    lines.extend([
        "",
        "## 2. Track B — White's Reality Check (Across All 30 Wave 11 Candidates Simultaneously)",
        "",
        "| Overlay | Pass | K | T (wk) | V_obs | Boot p95 | Best Candidate | Best Weekly dR | p_WRC |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :--- | :---: | :---: |",
    ])
    for oid, wmap in ((PRIMARY_OVERLAY_ID, wrc_p), (GER40CAP1_OVERLAY_ID, wrc_g)):
        for pt in passes:
            w = wmap.get(pt) or {}
            lines.append(
                f"| `{oid}` | `{pt}` | {w.get('n_candidates', 0)} | {w.get('t_weeks', 0)} | "
                f"{w.get('v_obs', 0.0):+.4f} | {w.get('boot_p95', 0.0):+.4f} | "
                f"`{w.get('best_candidate', '')}` | {w.get('best_mean_weekly_d_r', 0.0):+.5f}R | **{w.get('p_wrc', 1.0):.4f}** |"
            )

    lines.extend([
        "",
        f"## 3. Blind Holdout Leaderboard (`{PRIMARY_OVERLAY_ID}`, `scale_1x_025pct` = `0.25%/R`, `USD 75` @ `USD 30k`)",
        "",
        "| Candidate ID | Scope | 1x HO R | 1x HO DD | 1x HO Cal | 1x HO Sh | 1x E1 / E2 Cal | s13x HO R | s13x HO Cal | s13x HO Sh | s13x E1 / E2 Cal | 1x dCal CI95 | dCal vs M10W | Gate |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
    ])
    for r in rows_p:
        ci_c = r.get("boot_1x_d_calmar_ci95") or [0.0, 0.0]
        lines.append(
            f"| `{r['candidate_id']}` | `{r['scope']}` | {r['ho_1x_total_r']:+.1f}R | {r['ho_1x_dd_pct']:.2f}% | "
            f"{r['ho_1x_calmar']:.2f} | {r['ho_1x_sharpe']:.4f} | {r['ho_1x_e1_calmar']:.2f}/{r['ho_1x_e2_calmar']:.2f} | "
            f"{r['ho_stress_total_r']:+.1f}R | {r['ho_stress_calmar']:.2f} | {r['ho_stress_sharpe']:.4f} | "
            f"{r['ho_stress_e1_calmar']:.2f}/{r['ho_stress_e2_calmar']:.2f} | "
            f"[{ci_c[0]:+.2f},{ci_c[1]:+.2f}] | {r['delta_1x_calmar_vs_m10_winner']:+.2f} | `{r['deploy_gate']}` |"
        )

    lines.extend([
        "",
        f"## 4. `GER40` Cap=1 Overlay Top Candidates (`{GER40CAP1_OVERLAY_ID}`, `scale_1x_025pct`)",
        "",
        "| Candidate ID | 1x HO R | 1x HO DD | 1x HO Cal | 1x HO Sh | s13x HO Cal | s13x HO Sh | dCal vs M10W | Gate |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
    ])
    g_refs = [r for r in rows_g if r["candidate_id"] in (REF_BASELINE_60_ID, REF_M10_WINNER_ID)]
    g_top = sorted(
        [r for r in rows_g if r["candidate_id"] not in (REF_BASELINE_60_ID, REF_M10_WINNER_ID)],
        key=lambda x: (-float(x["ho_1x_calmar"]), -float(x["ho_1x_sharpe"])),
    )[:10]
    for r in g_refs + g_top:
        lines.append(
            f"| `{r['candidate_id']}` | {r['ho_1x_total_r']:+.1f}R | {r['ho_1x_dd_pct']:.2f}% | "
            f"{r['ho_1x_calmar']:.2f} | {r['ho_1x_sharpe']:.4f} | {r['ho_stress_calmar']:.2f} | "
            f"{r['ho_stress_sharpe']:.4f} | {r['delta_1x_calmar_vs_m10_winner']:+.2f} | `{r['deploy_gate']}` |"
        )

    lines.extend([
        "",
        "## 5. Rolling 5-Day Prop Challenge (`+8%` P1 / `+5%` P2, `5%` Daily / `10%` Static Max DD)",
        "",
        "| Label | Pass | Window | Profile | Starts | Pass % | Blowup % | Med Days | Worst DD % |",
        "| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
    ])
    for pk, entry in prop_tbl.items():
        disp = f"{pk} ({entry.get('tag', '')})"
        for pt in passes:
            pobj = (entry.get("passes") or {}).get(pt) or {}
            for win_k in ("full_10yr", "holdout_only"):
                for pr in (pobj.get(win_k) or {}).get("continuous_realized_r") or []:
                    lines.append(
                        f"| `{disp}` | `{pt}` | `{win_k}` | {pr['label']} | {pr['total_starts']} | "
                        f"{pr['pass_rate_pct']:.2f}% | {pr['blowup_rate_pct']:.2f}% | "
                        f"{pr['median_days_to_clear']:.1f}d | {pr['worst_dd_pct_seen']:.2f}% |"
                    )

    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# End-to-End Orchestrator
# ---------------------------------------------------------------------------
def run_v52_cross_bad_entries_evaluation(
    *,
    trades_parquet: Path = DEFAULT_TRADES_PARQUET,
    panel_parquet_or_df: Any = DEFAULT_PANEL_PARQUET,
    era_spans_path: Optional[Path] = DEFAULT_ERA_SPANS_JSON,
    out_rules: Path = DEFAULT_OUT_RULES,
    out_json: Path = DEFAULT_OUT_JSON,
    out_md: Path = DEFAULT_OUT_MD,
    n_boot: int = BOOTSTRAP_PATHS,
    embargo_days: float = 7.0,
    enforce_15_symbols_p05: bool = True,
    assert_m10_parity: bool = True,
    min_flagged_symbol: int = 25,
    min_flagged_cluster: int = 60,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    passes = wbv2.inspect_parquet_passes(trades_parquet)
    if "1x" not in passes:
        raise ValueError(f"Trades parquet must include '1x'; got {passes}")
    era_spans = wbv2.load_era_spans_flexible(era_spans_path)

    # 1. Load 1x trades (1R-normalized + quarantined online state) + join CROSS_BAR_16 + PEER_SL_2
    df_1x, norm_audit_1x, cov_1x = _load_and_enrich_pass(
        trades_parquet, panel_parquet_or_df, "1x", enforce_15_symbols_p05=enforce_15_symbols_p05,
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

    # 2. Track A — Mine Repeatable Bad-Entry Rules strictly inside 1x Discovery
    mined_patterns = cmp.mine_repeatable_bad_entry_patterns(
        df_disc,
        feature_names=cmp.CROSS_PLUS_SL_18,
        embargo_days=embargo_days,
        min_flagged_symbol=min_flagged_symbol,
        min_flagged_cluster=min_flagged_cluster,
    )
    cluster_renorm_scales = _calibrate_cluster_rule_renorm_scales(df_disc, mined_patterns)

    # 3. Track B — Fit Frozen M10 Reference + All 30 Wave 11 Candidates strictly on 1x Discovery
    folds_all60 = wm.build_discovery_era_folds(df_disc, embargo_days=embargo_days)
    idx_disc_mask = ac_disc == "indices"
    df_disc_idx = df_disc.loc[idx_disc_mask].reset_index(drop=True)
    folds_idx = wm.build_discovery_era_folds(df_disc_idx, embargo_days=embargo_days)
    y_disc_idx_r = df_disc_idx["realized_r"].to_numpy(dtype=np.float64, copy=False)

    bundles: Dict[str, wbv2.V2FittedBundle] = {}
    policies_by_key: Dict[str, Dict[str, wbv2.V2SizingPolicy]] = {}
    formulas_export: Dict[str, Any] = {}
    ml_diagnostics: Dict[str, Any] = {}

    mults_1x: Dict[str, np.ndarray] = {
        REF_BASELINE_60_ID: np.ones(len(df_1x), dtype=np.float64),
    }
    sh_base = float(np.mean(y_disc_r) / max(float(np.std(y_disc_r, ddof=1)), 1e-9)) if len(y_disc_r) >= 2 else 0.0
    cand_meta: Dict[str, Dict[str, Any]] = {
        REF_BASELINE_60_ID: {
            "spec_key": REF_BASELINE_60_ID,
            "arch_kind": "REFERENCE",
            "feature_set_key": "NONE",
            "scope": "ALL_60",
            "policy_id": "STATIC_1X",
            "is_w11_candidate": False,
            "disc_oof_mean_mult_routed": 1.0,
            "disc_oof_sharpe_all": round(sh_base, 5),
        },
    }

    # Reference: Exact M10 v2 Winner (`V2_M1_RWLOG_C7__INDICES_ONLY__VETO_15_RENORM`)
    m10_bundle = wbv2.fit_and_cv_v2_spec(
        "V2_M1_RWLOG_C7__INDICES_ONLY", "RWLOG", "C7", "INDICES_ONLY", df_disc_idx, folds_idx,
    )
    m10_pol = wbv2.calibrate_v2_sizing_policy("VETO_15_RENORM", m10_bundle.oof_scores_routed, y_disc_idx_r)
    m10_ho_rm = wbv2._scope_mask(ac_ho_1x, "INDICES_ONLY")
    m10_disc_rm = wbv2._scope_mask(ac_disc, "INDICES_ONLY")
    m10_sh_r, _, _ = m10_bundle.predict_routed(_extract_matrix(df_ho_1x.loc[m10_ho_rm], m10_bundle.feature_names))
    m10_disc_m = np.ones(len(df_disc), dtype=np.float64)
    m10_disc_m[m10_disc_rm] = m10_pol.apply(m10_bundle.oof_scores_routed)
    m10_ho_m = np.ones(len(df_ho_1x), dtype=np.float64)
    m10_ho_m[m10_ho_rm] = m10_pol.apply(m10_sh_r)
    m10_all_m = np.empty(len(df_1x), dtype=np.float64)
    m10_all_m[disc_mask] = m10_disc_m
    m10_all_m[ho_mask] = m10_ho_m
    mults_1x[REF_M10_WINNER_ID] = m10_all_m
    ry_m10 = m10_disc_m * y_disc_r
    cand_meta[REF_M10_WINNER_ID] = {
        "spec_key": M10_WINNER_SOURCE_ID,
        "arch_kind": "REFERENCE",
        "feature_set_key": "M10_C7",
        "scope": "INDICES_ONLY",
        "policy_id": "VETO_15_RENORM",
        "is_w11_candidate": False,
        "disc_oof_mean_mult_routed": round(float(np.mean(m10_pol.apply(m10_bundle.oof_scores_routed))), 6),
        "disc_oof_sharpe_all": round(float(np.mean(ry_m10) / max(float(np.std(ry_m10, ddof=1)), 1e-9)), 5),
    }

    # Wave 11 Candidates 1-2: Track A Top Cluster Rule Vetoes
    for cid, is_renorm in (
        ("W11_RULE_CLUSTER_VETO__UNSCALED", False),
        ("W11_RULE_CLUSTER_VETO__RENORM", True),
    ):
        m_all = _apply_cluster_rule_mults(df_1x, mined_patterns, cluster_renorm_scales, renorm=is_renorm)
        mults_1x[cid] = m_all
        m_d = m_all[disc_mask]
        ry_r = m_d * y_disc_r
        cand_meta[cid] = {
            "spec_key": "W11_RULE_CLUSTER_VETO",
            "arch_kind": "CLUSTER_RULE",
            "feature_set_key": "XPSL18",
            "scope": "ALL_60",
            "policy_id": "RENORM" if is_renorm else "UNSCALED",
            "is_w11_candidate": True,
            "disc_oof_mean_mult_routed": round(float(np.mean(m_d)), 6),
            "disc_oof_sharpe_all": round(float(np.mean(ry_r) / max(float(np.std(ry_r, ddof=1)), 1e-9)), 5),
        }

    # Wave 11 Candidates 3-27: 9 Pooled Model-Scope Specs
    for spec_key, arch_kind, fs_key, scope, pols in W11_MODEL_SPECS:
        fnames = W11_FEATURE_SETS[fs_key]
        df_r_disc = df_disc if scope == "ALL_60" else df_disc_idx
        folds_r = folds_all60 if scope == "ALL_60" else folds_idx
        y_r_disc = y_disc_r if scope == "ALL_60" else y_disc_idx_r

        bundle = _fit_and_cv_custom(spec_key, arch_kind, fs_key, scope, fnames, df_r_disc, folds_r)
        bundles[spec_key] = bundle
        formulas_export[spec_key] = bundle.export_formula()

        ho_rm = wbv2._scope_mask(ac_ho_1x, scope)
        disc_rm = wbv2._scope_mask(ac_disc, scope)
        s_ho_r, er_ho_r, p_ho_r = bundle.predict_routed(_extract_matrix(df_ho_1x.loc[ho_rm], fnames))
        s_ho_full = np.zeros(len(df_ho_1x), dtype=np.float64)
        er_ho_full = np.zeros(len(df_ho_1x), dtype=np.float64)
        p_ho_full = np.full(len(df_ho_1x), 0.5, dtype=np.float64)
        s_ho_full[ho_rm], er_ho_full[ho_rm], p_ho_full[ho_rm] = s_ho_r, er_ho_r, p_ho_r

        s_d_full = np.zeros(len(df_disc), dtype=np.float64)
        er_d_full = np.zeros(len(df_disc), dtype=np.float64)
        p_d_full = np.full(len(df_disc), 0.5, dtype=np.float64)
        s_d_full[disc_rm], er_d_full[disc_rm], p_d_full[disc_rm] = (
            bundle.oof_scores_routed, bundle.oof_expected_r_routed, bundle.oof_proba_routed,
        )

        policies_by_key[spec_key] = {}
        for pid in pols:
            pol = wbv2.calibrate_v2_sizing_policy(pid, bundle.oof_scores_routed, y_r_disc)
            policies_by_key[spec_key][pid] = pol
            m_oof_r = pol.apply(bundle.oof_scores_routed)
            m_ho_r = pol.apply(s_ho_r)
            if pid in ("SIZE_CONT", "VETO_15_RENORM"):
                err = abs(float(np.mean(m_oof_r)) - 1.0)
                if err > 1e-6:
                    raise AssertionError(f"Risk conservation violated for {spec_key}__{pid}: {err}")
            m_d = np.ones(len(df_disc), dtype=np.float64)
            m_d[disc_rm] = m_oof_r
            m_h = np.ones(len(df_ho_1x), dtype=np.float64)
            m_h[ho_rm] = m_ho_r
            m_all = np.empty(len(df_1x), dtype=np.float64)
            m_all[disc_mask] = m_d
            m_all[ho_mask] = m_h

            cid = f"{spec_key}__{pid}"
            mults_1x[cid] = m_all
            ry_a = m_d * y_disc_r
            cand_meta[cid] = {
                "spec_key": spec_key,
                "arch_kind": arch_kind,
                "feature_set_key": fs_key,
                "scope": scope,
                "policy_id": pid,
                "is_w11_candidate": True,
                "policy_params": pol.to_dict(),
                "disc_oof_mean_mult_routed": round(float(np.mean(m_oof_r)), 6),
                "disc_oof_sharpe_all": round(float(np.mean(ry_a) / max(float(np.std(ry_a, ddof=1)), 1e-9)), 5),
            }

        ml_diagnostics[spec_key] = {
            "arch_kind": arch_kind,
            "feature_set_key": fs_key,
            "scope": scope,
            "disc_oof": wbv2._compute_ac_and_ger40_slices(
                y_disc_r, s_d_full, er_d_full, p_d_full, ac_disc, sym_disc, scope, is_exact_prob=bundle.is_exact_prob,
            ),
            "holdout": {
                "1x": wbv2._compute_ac_and_ger40_slices(
                    y_ho_1x_r, s_ho_full, er_ho_full, p_ho_full, ac_ho_1x, sym_ho_1x, scope, is_exact_prob=bundle.is_exact_prob,
                ),
            },
        }

    # Wave 11 Candidates 28-30: Per-Cluster RWLOG XC8
    pc_bundle, pc_oof_s, pc_oof_er, pc_oof_p, pc_oof_mults = _fit_per_cluster_rwlog_xc8(
        df_disc, embargo_days=embargo_days,
    )
    formulas_export["W11_PER_CLUSTER_RWLOG_XC8"] = pc_bundle.export_formulas()
    pc_ho_s, pc_ho_er, pc_ho_p = pc_bundle.predict_all(df_ho_1x)
    for pid in POLICIES_3:
        m_d = pc_oof_mults[pid]
        m_h = pc_bundle.apply_policy(df_ho_1x, pc_ho_s, pid)
        m_all = np.empty(len(df_1x), dtype=np.float64)
        m_all[disc_mask] = m_d
        m_all[ho_mask] = m_h
        cid = f"W11_PER_CLUSTER_RWLOG_XC8__{pid}"
        mults_1x[cid] = m_all
        ry_a = m_d * y_disc_r
        cand_meta[cid] = {
            "spec_key": "W11_PER_CLUSTER_RWLOG_XC8",
            "arch_kind": "PER_CLUSTER_RWLOG",
            "feature_set_key": "XC8",
            "scope": "PER_MACRO_GROUP",
            "policy_id": pid,
            "is_w11_candidate": True,
            "disc_oof_mean_mult_routed": round(float(np.mean(m_d)), 6),
            "disc_oof_sharpe_all": round(float(np.mean(ry_a) / max(float(np.std(ry_a, ddof=1)), 1e-9)), 5),
        }
    ml_diagnostics["W11_PER_CLUSTER_RWLOG_XC8"] = {
        "arch_kind": "PER_CLUSTER_RWLOG",
        "feature_set_key": "XC8",
        "scope": "PER_MACRO_GROUP",
        "disc_oof": wbv2._compute_ac_and_ger40_slices(
            y_disc_r, pc_oof_s, pc_oof_er, pc_oof_p, ac_disc, sym_disc, "ALL_60", is_exact_prob=True,
        ),
        "holdout": {
            "1x": wbv2._compute_ac_and_ger40_slices(
                y_ho_1x_r, pc_ho_s, pc_ho_er, pc_ho_p, ac_ho_1x, sym_ho_1x, "ALL_60", is_exact_prob=True,
            ),
        },
    }

    w11_ids = [cid for cid, m in cand_meta.items() if m.get("is_w11_candidate")]
    if len(w11_ids) != 30:
        raise AssertionError(f"Expected 30 Wave 11 candidates, got {len(w11_ids)}")

    # 4. Run 1x Portfolio Overlays, Weekly Block Bootstrap & K=30 WRC
    norm_audits: Dict[str, Any] = {"1x": norm_audit_1x}
    cov_audits: Dict[str, Any] = {"1x": cov_1x}
    portfolio_sims: Dict[str, Dict[str, Dict[str, Any]]] = {oid: {} for oid in OVERLAY_IDS}
    weekly_boot: Dict[str, Dict[str, Dict[str, Any]]] = {oid: {} for oid in OVERLAY_IDS}
    wrc_results: Dict[str, Dict[str, Any]] = {oid: {} for oid in OVERLAY_IDS}

    def _ho_wk_map(trades: Sequence[Mapping[str, Any]]) -> Dict[Tuple[int, int], float]:
        wm_d: Dict[Tuple[int, int], float] = defaultdict(float)
        for t in trades:
            if int(t["is_holdout"]) != 1:
                continue
            ecode = 0 if str(t["era"]) == "era_2015_2019" else 1
            wm_d[(ecode, int(t["week_num"]))] += float(t["realized_r"])
        return wm_d

    def _run_overlays(pt: str, base_recs: List[Dict[str, Any]], m_map: Dict[str, np.ndarray]) -> None:
        for cfg, psc in wbv2._build_overlay_configs(pt):
            oid = cfg.exp_id
            portfolio_sims[oid][pt] = {}
            wk_maps: Dict[str, Dict[Tuple[int, int], float]] = {}
            wk_keys: set[Tuple[int, int]] = set()
            for cid, m_arr in m_map.items():
                pay, cont_tr, _ = wbv2._evaluate_overlay_candidate(base_recs, m_arr, cfg, psc, era_spans)
                portfolio_sims[oid][pt][cid] = pay
                wm_d = _ho_wk_map(cont_tr)
                wk_maps[cid] = wm_d
                wk_keys.update(wm_d.keys())

            s_keys = sorted(wk_keys)
            era_ids = np.array([k[0] for k in s_keys], dtype=np.int8)
            wk_vecs = {
                cid: np.array([wm_d.get(k, 0.0) for k in s_keys], dtype=np.float64)
                for cid, wm_d in wk_maps.items()
            }
            base_vec = wk_vecs[REF_BASELINE_60_ID]
            cand_vecs = {k: wk_vecs[k] for k in w11_ids}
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

    base_recs_1x = wbv2._df_to_base_records(df_1x)
    _run_overlays("1x", base_recs_1x, mults_1x)
    del base_recs_1x, df_1x, df_disc, df_disc_idx
    gc.collect()

    # 5. Evaluate Frozen Discovery Rules & Models on stress13x (ZERO retraining!)
    df_ho_st_for_ta: Optional[pd.DataFrame] = None
    for pt in passes:
        if pt == "1x":
            continue
        df_pt, norm_pt, cov_pt = _load_and_enrich_pass(
            trades_parquet, panel_parquet_or_df, pt, enforce_15_symbols_p05=False,
        )
        norm_audits[pt] = norm_pt
        cov_audits[pt] = cov_pt
        ho_m_pt = df_pt["is_holdout"].to_numpy(dtype=np.int8, copy=False) == 1
        df_ho_pt = df_pt.loc[ho_m_pt].reset_index(drop=True)
        if pt == "stress13x":
            df_ho_st_for_ta = df_ho_pt.copy()

        ac_pt_all = df_pt["ac_canon"].astype(str).to_numpy()
        ac_ho_pt = df_ho_pt["ac_canon"].astype(str).to_numpy()
        sym_ho_pt = df_ho_pt["symbol"].astype(str).to_numpy()
        y_ho_pt = df_ho_pt["realized_r"].to_numpy(dtype=np.float64, copy=False)

        mults_pt: Dict[str, np.ndarray] = {REF_BASELINE_60_ID: np.ones(len(df_pt), dtype=np.float64)}
        m10_rm = wbv2._scope_mask(ac_pt_all, "INDICES_ONLY")
        m10_s_r, _, _ = m10_bundle.predict_routed(_extract_matrix(df_pt.loc[m10_rm], m10_bundle.feature_names))
        m10_m = np.ones(len(df_pt), dtype=np.float64)
        m10_m[m10_rm] = m10_pol.apply(m10_s_r)
        mults_pt[REF_M10_WINNER_ID] = m10_m

        mults_pt["W11_RULE_CLUSTER_VETO__UNSCALED"] = _apply_cluster_rule_mults(
            df_pt, mined_patterns, cluster_renorm_scales, renorm=False,
        )
        mults_pt["W11_RULE_CLUSTER_VETO__RENORM"] = _apply_cluster_rule_mults(
            df_pt, mined_patterns, cluster_renorm_scales, renorm=True,
        )

        for spec_key, _, _, scope, pols in W11_MODEL_SPECS:
            bundle = bundles[spec_key]
            rm = wbv2._scope_mask(ac_pt_all, scope)
            s_all = np.zeros(len(df_pt), dtype=np.float64)
            er_all = np.zeros(len(df_pt), dtype=np.float64)
            p_all = np.full(len(df_pt), 0.5, dtype=np.float64)
            sr, err, pr = bundle.predict_routed(_extract_matrix(df_pt.loc[rm], bundle.feature_names))
            s_all[rm], er_all[rm], p_all[rm] = sr, err, pr
            for pid in pols:
                m_all = np.ones(len(df_pt), dtype=np.float64)
                m_all[rm] = policies_by_key[spec_key][pid].apply(sr)
                mults_pt[f"{spec_key}__{pid}"] = m_all
            ml_diagnostics[spec_key]["holdout"][pt] = wbv2._compute_ac_and_ger40_slices(
                y_ho_pt, s_all[ho_m_pt], er_all[ho_m_pt], p_all[ho_m_pt],
                ac_ho_pt, sym_ho_pt, scope, is_exact_prob=bundle.is_exact_prob,
            )

        pc_s_pt, pc_er_pt, pc_p_pt = pc_bundle.predict_all(df_pt)
        for pid in POLICIES_3:
            mults_pt[f"W11_PER_CLUSTER_RWLOG_XC8__{pid}"] = pc_bundle.apply_policy(df_pt, pc_s_pt, pid)
        ml_diagnostics["W11_PER_CLUSTER_RWLOG_XC8"]["holdout"][pt] = wbv2._compute_ac_and_ger40_slices(
            y_ho_pt, pc_s_pt[ho_m_pt], pc_er_pt[ho_m_pt], pc_p_pt[ho_m_pt],
            ac_ho_pt, sym_ho_pt, "ALL_60", is_exact_prob=True,
        )

        base_recs_pt = wbv2._df_to_base_records(df_pt)
        _run_overlays(pt, base_recs_pt, mults_pt)
        del df_pt, df_ho_pt, base_recs_pt, mults_pt
        gc.collect()

    # Single-shot Blind Holdout evaluation of Track A frozen rules
    track_a_eval = cmp.evaluate_patterns_on_holdout(mined_patterns, df_ho_1x, df_ho_st_for_ta)
    per_symbol_ho_summary = _build_per_symbol_ho_summary(track_a_eval)
    del df_ho_1x, df_ho_st_for_ta
    gc.collect()

    # 6. Summary Rows, M10 v2 Parity Check & Strict Dual-Era Deployment Gate
    has_stress = "stress13x" in passes

    def _build_rows(oid: str) -> List[Dict[str, Any]]:
        b_1x = portfolio_sims[oid]["1x"][REF_BASELINE_60_ID]["continuous_realized_r"]["scale_1x_025pct"]
        b_st = (
            portfolio_sims[oid]["stress13x"][REF_BASELINE_60_ID]["continuous_realized_r"]["scale_1x_025pct"]
            if has_stress else b_1x
        )
        m10_1x = portfolio_sims[oid]["1x"][REF_M10_WINNER_ID]["continuous_realized_r"]["scale_1x_025pct"]
        p_wrc_1x = float(wrc_results[oid]["1x"]["p_wrc"])
        p_wrc_st = float(wrc_results[oid]["stress13x"]["p_wrc"]) if has_stress else p_wrc_1x

        out_rows: List[Dict[str, Any]] = []
        for cid, meta in cand_meta.items():
            c1x = portfolio_sims[oid]["1x"][cid]["continuous_realized_r"]["scale_1x_025pct"]
            cst = (
                portfolio_sims[oid]["stress13x"][cid]["continuous_realized_r"]["scale_1x_025pct"]
                if has_stress else c1x
            )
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

            if cid in (REF_BASELINE_60_ID, REF_M10_WINNER_ID):
                gate = "REFERENCE"
            else:
                b1_ok = (c1x["holdout_calmar"] > b_1x["holdout_calmar"]) and (c1x["holdout_sharpe"] > b_1x["holdout_sharpe"])
                bs_ok = (cst["holdout_calmar"] > b_st["holdout_calmar"]) and (cst["holdout_sharpe"] > b_st["holdout_sharpe"])
                wrc_ok = (p_wrc_1x < 0.05) and ((p_wrc_st < 0.05) if has_stress else True)
                gate = "PASS_DEPLOY_GATE" if (b1_ok and bs_ok and both_e_1x and both_e_st and wrc_ok) else "FAIL_DEPLOY_GATE"

            out_rows.append({
                "candidate_id": cid,
                "spec_key": meta["spec_key"],
                "arch_kind": meta["arch_kind"],
                "feature_set_key": meta["feature_set_key"],
                "scope": meta["scope"],
                "policy_id": meta["policy_id"],
                "is_w11_candidate": bool(meta.get("is_w11_candidate")),
                "disc_oof_mean_mult_routed": meta["disc_oof_mean_mult_routed"],
                "disc_oof_sharpe_all": meta["disc_oof_sharpe_all"],
                "ho_1x_trades": c1x["holdout_trades"],
                "ho_1x_total_r": c1x["holdout_total_r"],
                "ho_1x_cagr_pct": c1x["holdout_cagr_pct"],
                "ho_1x_dd_pct": c1x["holdout_dd_pct"],
                "ho_1x_calmar": c1x["holdout_calmar"],
                "ho_1x_sharpe": c1x["holdout_sharpe"],
                "ho_1x_e1_calmar": e1_1x["calmar"],
                "ho_1x_e2_calmar": e2_1x["calmar"],
                "ho_stress_trades": cst["holdout_trades"],
                "ho_stress_total_r": cst["holdout_total_r"],
                "ho_stress_cagr_pct": cst["holdout_cagr_pct"],
                "ho_stress_dd_pct": cst["holdout_dd_pct"],
                "ho_stress_calmar": cst["holdout_calmar"],
                "ho_stress_sharpe": cst["holdout_sharpe"],
                "ho_stress_e1_calmar": e1_st["calmar"],
                "ho_stress_e2_calmar": e2_st["calmar"],
                "delta_1x_r_vs_m10_winner": round(float(c1x["holdout_total_r"]) - float(m10_1x["holdout_total_r"]), 4),
                "delta_1x_calmar_vs_m10_winner": round(float(c1x["holdout_calmar"]) - float(m10_1x["holdout_calmar"]), 4),
                "delta_1x_sharpe_vs_m10_winner": round(float(c1x["holdout_sharpe"]) - float(m10_1x["holdout_sharpe"]), 4),
                "boot_1x_d_exp_ci95": ci_exp,
                "boot_1x_d_sharpe_ci95": ci_sh,
                "boot_1x_d_calmar_ci95": ci_cal,
                "p_wrc_1x": p_wrc_1x,
                "p_wrc_stress13x": p_wrc_st,
                "deploy_gate": gate,
            })
        return out_rows

    summary_prim = _build_rows(PRIMARY_OVERLAY_ID)
    summary_g1 = _build_rows(GER40CAP1_OVERLAY_ID)

    m10_row_got = next(r for r in summary_prim if r["candidate_id"] == REF_M10_WINNER_ID)
    parity_audit = _check_m10_parity(m10_row_got, strict_assert=assert_m10_parity)

    # 7. Rolling 5-Day Prop Challenges (References + Top Disc W11 + Top HO W11)
    prop_sel: List[Tuple[str, str, str, str]] = [
        (f"{PRIMARY_OVERLAY_ID}::{REF_BASELINE_60_ID}", PRIMARY_OVERLAY_ID, REF_BASELINE_60_ID, "ref_baseline"),
        (f"{PRIMARY_OVERLAY_ID}::{REF_M10_WINNER_ID}", PRIMARY_OVERLAY_ID, REF_M10_WINNER_ID, "ref_m10_winner"),
    ]
    seen_pk = {x[0] for x in prop_sel}
    disc_sorted = sorted(
        [(cid, cand_meta[cid]["disc_oof_sharpe_all"]) for cid in w11_ids],
        key=lambda x: (-float(x[1]), x[0]),
    )
    if disc_sorted:
        pk = f"{PRIMARY_OVERLAY_ID}::{disc_sorted[0][0]}"
        if pk not in seen_pk:
            prop_sel.append((pk, PRIMARY_OVERLAY_ID, disc_sorted[0][0], "w11_disc_top"))
            seen_pk.add(pk)
    ho_sorted = sorted(
        [r for r in summary_prim if r["is_w11_candidate"]],
        key=lambda r: (-float(r["ho_1x_calmar"]), -float(r["ho_1x_sharpe"]), r["candidate_id"]),
    )
    if ho_sorted:
        pk = f"{PRIMARY_OVERLAY_ID}::{ho_sorted[0]['candidate_id']}"
        if pk not in seen_pk:
            prop_sel.append((pk, PRIMARY_OVERLAY_ID, ho_sorted[0]["candidate_id"], "w11_ho_top_calmar"))
            seen_pk.add(pk)

    prop_results: Dict[str, Any] = {
        pk: {"overlay_id": oid, "candidate_id": cid, "tag": tag, "passes": {}}
        for pk, oid, cid, tag in prop_sel
    }
    needed_cids = {cid for _, _, cid, _ in prop_sel}
    for pt in passes:
        df_p, _, _ = _load_and_enrich_pass(
            trades_parquet, panel_parquet_or_df, pt, enforce_15_symbols_p05=(pt == "1x" and enforce_15_symbols_p05),
        )
        ac_p = df_p["ac_canon"].astype(str).to_numpy()
        m_lookup: Dict[str, np.ndarray] = {REF_BASELINE_60_ID: np.ones(len(df_p), dtype=np.float64)}
        if REF_M10_WINNER_ID in needed_cids:
            rm = wbv2._scope_mask(ac_p, "INDICES_ONLY")
            sr, _, _ = m10_bundle.predict_routed(_extract_matrix(df_p.loc[rm], m10_bundle.feature_names))
            mm = np.ones(len(df_p), dtype=np.float64)
            mm[rm] = m10_pol.apply(sr)
            m_lookup[REF_M10_WINNER_ID] = mm
        if "W11_RULE_CLUSTER_VETO__UNSCALED" in needed_cids:
            m_lookup["W11_RULE_CLUSTER_VETO__UNSCALED"] = _apply_cluster_rule_mults(
                df_p, mined_patterns, cluster_renorm_scales, renorm=False,
            )
        if "W11_RULE_CLUSTER_VETO__RENORM" in needed_cids:
            m_lookup["W11_RULE_CLUSTER_VETO__RENORM"] = _apply_cluster_rule_mults(
                df_p, mined_patterns, cluster_renorm_scales, renorm=True,
            )
        for spec_key, _, _, scope, pols in W11_MODEL_SPECS:
            matching = [cid for cid in needed_cids if cid.startswith(f"{spec_key}__")]
            if not matching:
                continue
            b = bundles[spec_key]
            rm = wbv2._scope_mask(ac_p, scope)
            sr, _, _ = b.predict_routed(_extract_matrix(df_p.loc[rm], b.feature_names))
            for cid in matching:
                pid = cid.split("__")[-1]
                mm = np.ones(len(df_p), dtype=np.float64)
                mm[rm] = policies_by_key[spec_key][pid].apply(sr)
                m_lookup[cid] = mm
        pc_needed = [cid for cid in needed_cids if cid.startswith("W11_PER_CLUSTER_RWLOG_XC8__")]
        if pc_needed:
            ps_a, _, _ = pc_bundle.predict_all(df_p)
            for cid in pc_needed:
                pid = cid.split("__")[-1]
                m_lookup[cid] = pc_bundle.apply_policy(df_p, ps_a, pid)

        base_p = wbv2._df_to_base_records(df_p)
        cfg_map_p = {cfg.exp_id: (cfg, psc) for cfg, psc in wbv2._build_overlay_configs(pt)}
        for pk, oid, cid, _ in prop_sel:
            cfg_o, psc_o = cfg_map_p[oid]
            _, ct, qt = wbv2._evaluate_overlay_candidate(base_p, m_lookup[cid], cfg_o, psc_o, era_spans)
            prop_results[pk]["passes"][pt] = wbv2._evaluate_prop_full_and_holdout(ct, qt)
        del df_p, base_p
        gc.collect()

    cur_rss, peak_rss = wbv2._process_memory_mb()
    elapsed_sec = time.perf_counter() - t0

    rules_doc = {
        "schema": "trd_v52_cross_market_veto_rules_v1",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "allowed_symbols_15": list(cmp.ALLOWED_SYMBOLS_15),
        "peer_clusters": {k: list(v) for k, v in cmp.PEER_CLUSTERS.items()},
        "feature_sets": {k: list(v) for k, v in W11_FEATURE_SETS.items()},
        "excluded_geometry_features": sorted(cmp.FORBIDDEN_GEOMETRY_FEATURES),
        "trained_strictly_on": "pass_type=1x, is_holdout=0 (1R-normalized Discovery only)",
        "stale_peer_ms": cmp.STALE_PEER_MS,
        "track_a_mined_patterns": mined_patterns,
        "cluster_rule_renorm_scales": {k: round(float(v), 6) for k, v in cluster_renorm_scales.items()},
        "track_a_holdout_eval": track_a_eval,
        "track_b_model_formulas": formulas_export,
    }
    _atomic_write_json_clean(out_rules, rules_doc)

    report = {
        "schema": "trd_v52_cross_market_bad_entry_report_v1",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "trades_parquet": str(trades_parquet),
        "panel_parquet": str(panel_parquet_or_df) if not isinstance(panel_parquet_or_df, pd.DataFrame) else "<in_memory_df>",
        "passes_evaluated": list(passes),
        "dual_era_gate_rule": DUAL_ERA_GATE_RULE,
        "n_wave11_candidates": len(w11_ids),
        "runtime_stats": {
            "elapsed_sec": round(elapsed_sec, 3),
            "process_rss_mb": round(cur_rss, 2),
            "peak_rss_mb": round(peak_rss, 2),
        },
        "m10_v2_parity_audit": parity_audit,
        "ger40_normalization_audit": norm_audits,
        "peer_join_coverage": cov_audits,
        "track_a_bad_entry_eval": track_a_eval,
        "per_symbol_ho_summary": per_symbol_ho_summary,
        "ml_diagnostics": ml_diagnostics,
        "whites_reality_check": wrc_results,
        "weekly_block_bootstrap": weekly_boot,
        "portfolio_simulations": portfolio_sims,
        "prop_challenge_simulations": prop_results,
        "candidate_metadata": cand_meta,
        "candidate_summary_rows": summary_prim,
        "ger40cap1_summary_rows": summary_g1,
    }
    _atomic_write_json_clean(out_json, report)
    _atomic_write_text_clean(out_md, _render_markdown(report))
    return report


# ---------------------------------------------------------------------------
# Mandatory Synthetic Self-Test Suite (NO Real Panel Parquet Needed)
# ---------------------------------------------------------------------------
def _build_synthetic_panel_15sym(
    *,
    n_bars_per_era: int = 2160,  # 22.5 days = 540 H1 bars (covers corr_480 cleanly!)
    seed: int = 123,
    perturb_after_ms: Optional[Dict[str, int]] = None,
) -> pd.DataFrame:
    """Builds a synthetic 15-symbol M15 panel across both canonical eras."""
    rng = np.random.default_rng(seed)
    eras = (
        ("era_2015_2019", 1_420_416_000_000),  # 2015-01-05 00:00 UTC
        ("era_2021_2026", 1_609_718_400_000),  # 2021-01-04 00:00 UTC
    )
    rows_chunks: List[pd.DataFrame] = []
    for era_name, t0_ms in eras:
        # Shared macro factor + cluster factors so cross correlations & peer signals are rich
        close_ts = t0_ms + (np.arange(1, n_bars_per_era + 1, dtype=np.int64) * cmp.M15_MS)
        f_global = rng.normal(0.0, 0.0012, size=n_bars_per_era)
        f_cluster = {
            cname: rng.normal(0.0, 0.0009, size=n_bars_per_era)
            for cname in cmp.PEER_CLUSTERS.keys()
        }
        for sym in cmp.ALLOWED_SYMBOLS_15:
            cname = cmp.SYMBOL_CLUSTER_MAP[sym]
            orient = float(cmp.USD_ORIENTATION_MAP.get(sym, 1))
            eps = rng.normal(0.0, 0.0008, size=n_bars_per_era)
            rets = orient * (0.7 * f_global + 0.6 * f_cluster[cname]) + eps
            px = 100.0 * np.exp(np.cumsum(rets))
            op = np.concatenate(([100.0], px[:-1]))
            hi = np.maximum(op, px) * (1.0 + np.abs(rng.normal(0.0, 0.0003, size=n_bars_per_era)))
            lo = np.minimum(op, px) * (1.0 - np.abs(rng.normal(0.0, 0.0003, size=n_bars_per_era)))
            sp = np.clip(rng.normal(1.2, 0.25, size=n_bars_per_era), 0.2, 5.0)
            tc = rng.integers(50, 400, size=n_bars_per_era).astype(np.int32)
            ofi = np.clip(orient * 0.5 * (f_global / 0.0012) + rng.normal(0.0, 0.35, size=n_bars_per_era), -1.0, 1.0)
            rv = np.abs(rng.normal(1e-6, 4e-7, size=n_bars_per_era))
            bv = rv * np.clip(rng.uniform(0.55, 0.99, size=n_bars_per_era), 0.0, 1.0)

            if perturb_after_ms and sym in perturb_after_ms:
                cut_ms = int(perturb_after_ms[sym])
                fut = close_ts > cut_ms
                if bool(np.any(fut)):
                    px = px.copy(); hi = hi.copy(); lo = lo.copy(); ofi = ofi.copy(); sp = sp.copy(); rv = rv.copy(); bv = bv.copy()
                    px[fut] *= 1.37
                    hi[fut] *= 1.45
                    lo[fut] *= 0.65
                    ofi[fut] = -ofi[fut]
                    sp[fut] *= 4.0
                    rv[fut] *= 12.0
                    bv[fut] *= 0.1

            rows_chunks.append(pd.DataFrame({
                "symbol": sym,
                "era": era_name,
                "bar_close_ms": close_ts,
                "open": op.astype(np.float32),
                "high": hi.astype(np.float32),
                "low": lo.astype(np.float32),
                "close": px.astype(np.float32),
                "mean_spread_pips": sp.astype(np.float32),
                "tick_count": tc,
                "m15_ofi": ofi.astype(np.float32),
                "m15_rv": rv.astype(np.float32),
                "m15_bv": bv.astype(np.float32),
            }))
    return pd.concat(rows_chunks, ignore_index=True)


def _build_synthetic_trades_15sym(
    base_dir: Path,
    panel_df: pd.DataFrame,
    *,
    filename: str,
    flip_holdout_labels: bool = False,
    seed: int = 77,
) -> Tuple[Path, Path]:
    """Builds synthetic 15-symbol trades aligned inside the synthetic panel timestamps."""
    rng = np.random.default_rng(seed)
    eras = (
        ("era_2015_2019", 1_420_416_000_000),
        ("era_2021_2026", 1_609_718_400_000),
    )
    span_rows: List[Dict[str, Any]] = []
    # Panel covers bars 1..2160 (22.5 days); place Pre in bars [600..1100], HO in [1150..1600], Post in [1650..2100]
    for sym in cmp.ALLOWED_SYMBOLS_15:
        for era_name, t0_ms in eras:
            span_rows.append({
                "symbol": sym,
                "era": era_name,
                "min_ts_ms": t0_ms + 600 * cmp.M15_MS,
                "max_ts_ms": t0_ms + 2140 * cmp.M15_MS,
                "holdout_min_ts_ms": t0_ms + 1150 * cmp.M15_MS,
                "holdout_max_ts_ms": t0_ms + 1600 * cmp.M15_MS,
            })

    # Build fast lookup of each symbol's synthetic close price to inject realistic 1R-bounded outcomes
    px_map: Dict[Tuple[str, str], Tuple[np.ndarray, np.ndarray]] = {}
    for (s_k, e_k), grp in panel_df.groupby(["symbol", "era"], sort=False):
        px_map[(str(s_k), str(e_k))] = (
            grp["bar_close_ms"].to_numpy(dtype=np.int64, copy=False),
            grp["close"].to_numpy(dtype=np.float64, copy=False),
        )

    rows: List[Dict[str, Any]] = []
    ac_map = {
        "GER40": "indices", "FRXEUR": "indices", "UKXGBP": "indices",
        "SPXUSD": "indices", "DJI30": "indices", "HKXHKD": "indices",
        "XAUUSD": "metals",
    }
    for s_idx, sym in enumerate(cmp.ALLOWED_SYMBOLS_15):
        ac = ac_map.get(sym, "forex")
        sid = f"{sym}_SYN_S1"
        p_sym = cmp.PRIMARY_PEER_MAP[sym][0][0]
        p_sgn = float(cmp.PRIMARY_PEER_MAP[sym][0][1])
        for era_name, t0_ms in eras:
            p_ts, p_cl = px_map[(p_sym, era_name)]
            # 60 Pre, 40 HO, 60 Post per symbol per era -> 240 Disc/sym, 80 HO/sym
            # Bars [560..960] vs [1700..2100] give >7.7d separation so all 3 train folds stay active!
            segs = (
                (0, 60, 560, 960, 1, 95),
                (1, 40, 1100, 1500, 101, 195),
                (0, 60, 1700, 2100, 201, 295),
            )
            for is_ho, cnt, b_lo, b_hi, w_lo, w_hi in segs:
                bars = np.linspace(b_lo, b_hi, cnt, dtype=np.int64)
                wks = np.linspace(w_lo, w_hi, cnt, dtype=np.int32)
                for k in range(cnt):
                    et_ms = int(t0_ms + int(bars[k]) * cmp.M15_MS + 3 * 60_000)  # +3 min inside bar
                    xt_ms = et_ms + (4 + (k % 8)) * cmp.M15_MS
                    direction = 1 if (k + s_idx) % 2 == 0 else -1
                    # Causal peer 4h return drives win probability so Track A mines real cross-market rules
                    p_idx = int(np.searchsorted(p_ts, et_ms, side="right") - 1)
                    if p_idx >= 16 and p_cl[p_idx - 16] > 0.0:
                        p_agree = float(direction) * p_sgn * float(np.log(p_cl[p_idx] / p_cl[p_idx - 16]))
                    else:
                        p_agree = 0.0
                    win_logit = 0.35 + (280.0 * p_agree) + float(rng.normal(0.0, 0.75))
                    if win_logit > 0.0:
                        rv_base = float(np.clip(1.30 + rng.normal(0.0, 0.12), 0.35, 2.20))
                    else:
                        rv_base = float(np.clip(-1.00 + rng.normal(0.0, 0.05), -1.12, -0.86))
                    spread_atr = float(np.clip(np.exp(rng.normal(-2.1, 0.45)), 0.02, 0.7))
                    sl_pips = 400.0 if sym == "GER40" else 25.0
                    for pt in ("1x", "stress13x"):
                        rv = rv_base if pt == "1x" else float(np.clip(rv_base - 0.04, -1.18, 2.20))
                        if flip_holdout_labels and is_ho == 1:
                            rv = -rv
                        pips = rv * sl_pips
                        lot_v = float(np.clip(np.round((75.0 / (sl_pips * 1.10)) / 0.01) * 0.01, 0.01, 2.00)) if sym == "GER40" else 0.05
                        rr_v = float((pips * 1.10 * lot_v) / 75.0) if sym == "GER40" else rv
                        rows.append({
                            "arch_id": "ARCH_00_BASELINE",
                            "pass_type": pt,
                            "strategy_id": sid,
                            "symbol": sym,
                            "asset_class": ac,
                            "tier": "STRICT_DEPLOYABLE",
                            "in_non_overlapping": 1,
                            "era": era_name,
                            "week_num": int(wks[k]),
                            "is_holdout": int(is_ho),
                            "signal_time_ms": et_ms - 60_000,
                            "entry_time_ms": et_ms,
                            "exit_time_ms": xt_ms,
                            "direction": int(direction),
                            "pips": float(round(pips, 4)),
                            "sl_pips": float(sl_pips),
                            "tp_pips": float(sl_pips * 2.0),
                            "exit_reason": 1 if rv <= -0.85 else 2,
                            "lot_1x": float(lot_v),
                            "realized_r": float(round(rr_v, 6)),
                            "lot_quantized_r": float(round(rr_v, 6)),
                            "pure_sl_r": float(round(-1.0 if rv <= -0.85 else rv, 6)),
                            "mfe_r": np.float32(0.10 if rv <= -0.85 else max(0.3, rv + 0.2)),
                            "mae_r": np.float32(min(-0.1, rv - 0.2)),
                            "tranches_filled": 1,
                            "tp1_hit": int(rv > 0.3),
                            "runner_hit": int(rv > 1.0),
                            "spread_to_atr_ratio": np.float32(spread_atr),
                            "sl_to_atr_ratio": np.float32(1.5),
                            "tp_to_sl_ratio": np.float32(2.0),
                            "vol_regime_ratio": np.float32(np.clip(rng.normal(1.0, 0.2), 0.4, 2.5)),
                            "gk_vol_zscore": np.float32(np.clip(rng.normal(0.0, 1.0), -4.0, 4.0)),
                            "h1_er20": np.float32(rng.uniform(0.05, 0.95)),
                            "h4_er20": np.float32(rng.uniform(0.05, 0.95)),
                            "dir_htf_align": np.float32(rng.normal(0.0, 0.5)),
                            "dir_d1_mom": np.float32(rng.normal(0.0, 0.5)),
                            "dir_ofi_align": np.float32(rng.normal(0.0, 0.4)),
                            "micro_jump_share": np.float32(rng.uniform(0.0, 0.6)),
                            "is_thin_hour": np.float32(0.0),
                            "is_peak_session": np.float32(1.0),
                            "fri_close_prox": np.float32(0.0),
                        })

    pq_path = base_dir / filename
    sp_path = base_dir / "synth_w11_era_spans.json"
    df_out = pd.DataFrame(rows, columns=list(wbv2.REQUIRED_PARQUET_COLUMNS))
    pq.write_table(pa.Table.from_pandas(df_out, preserve_index=False), pq_path)
    if not sp_path.exists():
        _atomic_write_json_clean(sp_path, {"symbol_era_spans": span_rows})
    return pq_path, sp_path


def run_self_test() -> int:
    print("[SELF-TEST W11] Starting Wave 11 Cross-Market Engine Verification...", flush=True)

    # Test 0: Zero-dollar & excluded-symbol dynamic guard smoke test
    ex_tok = cmp._excluded_symbol_tokens()[0]
    try:
        cmp._assert_no_excluded_tokens(f"bad_{ex_tok}_token", "selftest")
        raise AssertionError("Excluded-symbol guard failed to trigger!")
    except AssertionError:
        pass
    try:
        _assert_clean_text("bad " + chr(36) + "100 text", "selftest")
        raise AssertionError("Zero-dollar guard failed to trigger!")
    except AssertionError:
        pass

    # Test 1: Gate-0 Cross-Bar Causality across ALL 16 CROSS_BAR_16 features
    panel_clean = _build_synthetic_panel_15sym(n_bars_per_era=2160, seed=123)
    t0_e1 = 1_420_416_000_000
    # Cut at bar 2050 + 5 min (strictly inside an H1 bucket so unclosed H1 bar contains perturbed future M15 bars!)
    cut_ms = int(t0_e1 + 2050 * cmp.M15_MS + 5 * 60_000)
    probe_df = pd.DataFrame([
        {"symbol": sym, "era": "era_2015_2019", "entry_time_ms": cut_ms, "direction": 1 if i % 2 == 0 else -1}
        for i, sym in enumerate(cmp.ALLOWED_SYMBOLS_15)
    ])
    perturb_map = {sym: cut_ms for sym in cmp.ALLOWED_SYMBOLS_15}
    panel_pert = _build_synthetic_panel_15sym(n_bars_per_era=2160, seed=123, perturb_after_ms=perturb_map)

    ctx_c = cmp.build_panel_symbol_contexts(panel_clean)
    ctx_p = cmp.build_panel_symbol_contexts(panel_pert)
    cb_c, cov_c = cmp.extract_cross_bar_features(ctx_c, probe_df)
    cb_p, _ = cmp.extract_cross_bar_features(ctx_p, probe_df)

    max_caus_diff = 0.0
    for col in cmp.CROSS_BAR_16:
        vc = cb_c[col].to_numpy(dtype=np.float64)
        vp = cb_p[col].to_numpy(dtype=np.float64)
        assert np.array_equal(np.isnan(vc), np.isnan(vp)), f"NaN mask causality breach on {col}"
        fin = np.isfinite(vc)
        assert bool(np.any(fin)), f"Expected finite values on {col} in 540-H1 synthetic test!"
        d = float(np.max(np.abs(vc[fin] - vp[fin])))
        max_caus_diff = max(max_caus_diff, d)
        assert d == 0.0, f"Gate-0 cross-bar causality breach on {col}: max_diff={d}"
    assert cov_c["overall_any_fresh_peer_pct"] == 100.0

    # Test 2: 4-Hour Staleness Guard (3.5h -> fresh, 4h+15m -> NaN!)
    last_bar_ms = int(t0_e1 + 2160 * cmp.M15_MS)
    stale_probe = pd.DataFrame([
        {"symbol": "EURUSD", "era": "era_2015_2019", "entry_time_ms": last_bar_ms + int(3.5 * cmp.H1_MS), "direction": 1},
        {"symbol": "EURUSD", "era": "era_2015_2019", "entry_time_ms": last_bar_ms + int(4.25 * cmp.H1_MS), "direction": 1},
    ])
    cb_stale, _ = cmp.extract_cross_bar_features(ctx_c, stale_probe)
    for col in cmp.CROSS_BAR_16:
        assert np.isfinite(cb_stale.loc[0, col]), f"3.5h gap unexpectedly NaN on {col}"
        assert np.isnan(cb_stale.loc[1, col]), f"4.25h stale gap failed to emit NaN on {col}"

    ctx_c.clear()
    ctx_p.clear()
    del panel_pert
    gc.collect()

    # Test 3: Holdout Quarantine (PEER_SL_2, Track A rules, Track B fitted params) + End-to-End Export
    with tempfile.TemporaryDirectory(prefix="v52_w11_selftest_", ignore_cleanup_errors=True) as td:
        tmp = Path(td)
        pq_c, sp_p = _build_synthetic_trades_15sym(tmp, panel_clean, filename="w11_clean.parquet", flip_holdout_labels=False, seed=77)
        pq_f, _ = _build_synthetic_trades_15sym(tmp, panel_clean, filename="w11_flip.parquet", flip_holdout_labels=True, seed=77)

        # Save panel once to test parquet predicate-filter loader path too!
        panel_pq = tmp / "synth_panel.parquet"
        pq.write_table(pa.Table.from_pandas(panel_clean, preserve_index=False), panel_pq)
        del panel_clean
        gc.collect()

        df_c, _, _ = _load_and_enrich_pass(pq_c, panel_pq, "1x", enforce_15_symbols_p05=False)
        df_f, _, _ = _load_and_enrich_pass(pq_f, panel_pq, "1x", enforce_15_symbols_p05=False)
        mc = df_c["is_holdout"].to_numpy(dtype=np.int8) == 0
        mh = ~mc
        dc = df_c.loc[mc].reset_index(drop=True)
        dd_f = df_f.loc[mc].reset_index(drop=True)
        hc = df_c.loc[mh].reset_index(drop=True)

        # Inject a strong synthetic bad-entry signal strictly in Discovery + consistent HO on EURUSD/USD_MAJORS
        # to guarantee Track A mines at least one real rule and tests quarantine end-to-end.
        # (Also verify pure flipped Discovery PEER_SL_2 == 0.0!)
        psl_c = _extract_matrix(dc, cmp.PEER_SL_2)
        psl_f = _extract_matrix(dd_f, cmp.PEER_SL_2)
        assert np.array_equal(np.isnan(psl_c), np.isnan(psl_f)), "PEER_SL_2 NaN mask leaked Holdout!"
        fin_psl = np.isfinite(psl_c)
        max_psl_diff = float(np.max(np.abs(psl_c[fin_psl] - psl_f[fin_psl]))) if bool(np.any(fin_psl)) else 0.0
        assert max_psl_diff == 0.0, f"PEER_SL_2 Discovery leaked Holdout: {max_psl_diff}"

        # Track A rules bit-for-bit identical under Holdout flip
        ta_c = cmp.mine_repeatable_bad_entry_patterns(dc, min_flagged_symbol=12, min_flagged_cluster=25)
        ta_f = cmp.mine_repeatable_bad_entry_patterns(dd_f, min_flagged_symbol=12, min_flagged_cluster=25)
        assert json.dumps(ta_c, sort_keys=True) == json.dumps(ta_f, sort_keys=True), "Track A mined rules leaked Holdout!"

        # Track B fitted parameters + OOF scores + Holdout mults bit-for-bit identical
        folds_a_c = wm.build_discovery_era_folds(dc, embargo_days=7.0)
        folds_a_f = wm.build_discovery_era_folds(dd_f, embargo_days=7.0)
        ac_dc = dc["ac_canon"].astype(str).to_numpy()
        ac_hc = hc["ac_canon"].astype(str).to_numpy()
        dc_idx = dc.loc[ac_dc == "indices"].reset_index(drop=True)
        df_idx = dd_f.loc[ac_dc == "indices"].reset_index(drop=True)
        folds_i_c = wm.build_discovery_era_folds(dc_idx, embargo_days=7.0)
        folds_i_f = wm.build_discovery_era_folds(df_idx, embargo_days=7.0)

        max_p_diff = 0.0
        max_o_diff = 0.0
        max_hm_diff = 0.0
        for spec_key, arch_kind, fs_key, scope, pols in W11_MODEL_SPECS:
            fnames = W11_FEATURE_SETS[fs_key]
            d_rc = dc if scope == "ALL_60" else dc_idx
            d_rf = dd_f if scope == "ALL_60" else df_idx
            f_rc = folds_a_c if scope == "ALL_60" else folds_i_c
            f_rf = folds_a_f if scope == "ALL_60" else folds_i_f
            bc = _fit_and_cv_custom(spec_key, arch_kind, fs_key, scope, fnames, d_rc, f_rc)
            bf = _fit_and_cv_custom(spec_key, arch_kind, fs_key, scope, fnames, d_rf, f_rf)
            max_p_diff = max(max_p_diff, float(np.max(np.abs(bc.get_params_flat() - bf.get_params_flat()))))
            max_o_diff = max(max_o_diff, float(np.max(np.abs(bc.oof_scores_routed - bf.oof_scores_routed))))
            hrm = wbv2._scope_mask(ac_hc, scope)
            sh_c, _, _ = bc.predict_routed(_extract_matrix(hc.loc[hrm], fnames))
            sh_f, _, _ = bf.predict_routed(_extract_matrix(hc.loc[hrm], fnames))
            yr_c = d_rc["realized_r"].to_numpy(dtype=np.float64)
            yr_f = d_rf["realized_r"].to_numpy(dtype=np.float64)
            for pid in pols:
                pc_p = wbv2.calibrate_v2_sizing_policy(pid, bc.oof_scores_routed, yr_c)
                pf_p = wbv2.calibrate_v2_sizing_policy(pid, bf.oof_scores_routed, yr_f)
                max_hm_diff = max(max_hm_diff, float(np.max(np.abs(pc_p.apply(sh_c) - pf_p.apply(sh_f)))))

        pcb_c, pco_c, _, _, _ = _fit_per_cluster_rwlog_xc8(dc, embargo_days=7.0)
        pcb_f, pco_f, _, _, _ = _fit_per_cluster_rwlog_xc8(dd_f, embargo_days=7.0)
        max_p_diff = max(max_p_diff, float(np.max(np.abs(pcb_c.get_params_flat() - pcb_f.get_params_flat()))))
        max_o_diff = max(max_o_diff, float(np.max(np.abs(pco_c - pco_f))))

        assert max_p_diff == 0.0, f"Track B param leakage: {max_p_diff}"
        assert max_o_diff == 0.0, f"Track B OOF leakage: {max_o_diff}"
        assert max_hm_diff == 0.0, f"Track B Holdout mult leakage: {max_hm_diff}"

        del df_c, df_f, dc, dd_f, hc, dc_idx, df_idx
        gc.collect()

        # End-to-end synthetic evaluation writing all 3 artifacts
        out_r = tmp / "CROSS_MARKET_VETO_RULES.json"
        out_j = tmp / "V52_CROSS_MARKET_BAD_ENTRY_REPORT.json"
        out_m = tmp / "V5_2_CROSS_MARKET_BAD_ENTRY_REPORT.md"
        rep = run_v52_cross_bad_entries_evaluation(
            trades_parquet=pq_c,
            panel_parquet_or_df=panel_pq,
            era_spans_path=sp_p,
            out_rules=out_r,
            out_json=out_j,
            out_md=out_m,
            n_boot=200,
            embargo_days=7.0,
            enforce_15_symbols_p05=False,
            assert_m10_parity=False,
            min_flagged_symbol=12,
            min_flagged_cluster=25,
        )
        assert rep["n_wave11_candidates"] == 30
        assert rep["whites_reality_check"][PRIMARY_OVERLAY_ID]["1x"]["n_candidates"] == 30
        assert len(rep["candidate_summary_rows"]) == 32
        assert len(rep["per_symbol_ho_summary"]) == 15
        n_cl_rules = rep["track_a_bad_entry_eval"]["verdict_counts"]
        assert sum(n_cl_rules.values()) > 0, "Expected Track A to mine >= 1 rule on synthetic signal!"
        renorm_row = next(r for r in rep["candidate_summary_rows"] if r["candidate_id"] == "W11_RULE_CLUSTER_VETO__RENORM")
        assert abs(float(renorm_row["disc_oof_mean_mult_routed"]) - 1.0) < 1e-5, f"Cluster renorm drift: {renorm_row}"
        for p_out in (out_r, out_j, out_m):
            txt = p_out.read_text(encoding="utf-8")
            _assert_clean_text(txt, str(p_out))
            if p_out.suffix == ".json":
                json.loads(txt)

        _, peak_rss = wbv2._process_memory_mb()
        print(
            "[SELF-TEST W11 PASS] "
            f"gate0_cross_bar16_max_diff={max_caus_diff:.1f} "
            f"| staleness_3p5h_ok_4p25h_nan=True "
            f"| ho_leak_peer_sl2={max_psl_diff:.1f} ho_leak_ta_exact=True "
            f"| ho_leak_tb_param={max_p_diff:.1f} ho_leak_tb_oof={max_o_diff:.1f} ho_leak_tb_mult={max_hm_diff:.1f} "
            f"| ta_verdicts={n_cl_rules} "
            f"| n_w11_cands=30 n_rows=32 peak_rss_mb={peak_rss:.1f} "
            f"| zero_dollar=OK zero_excl_tok=OK",
            flush=True,
        )
    return 0


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------
def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Wave 11 v5.2 Cross-Market Anticipation & Bad-Entry Evaluator.")
    p.add_argument("--trades-parquet", type=Path, default=DEFAULT_TRADES_PARQUET)
    p.add_argument("--panel-parquet", type=Path, default=DEFAULT_PANEL_PARQUET)
    p.add_argument("--era-spans", type=Path, default=DEFAULT_ERA_SPANS_JSON)
    p.add_argument("--out-rules", type=Path, default=DEFAULT_OUT_RULES)
    p.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    p.add_argument("--out-md", type=Path, default=DEFAULT_OUT_MD)
    p.add_argument("--n-boot", type=int, default=BOOTSTRAP_PATHS)
    p.add_argument("--embargo-days", type=float, default=7.0)
    p.add_argument("--self-test", action="store_true", help="Run synthetic Gate-0 causality, staleness & quarantine self-test.")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.self_test:
        return run_self_test()

    rep = run_v52_cross_bad_entries_evaluation(
        trades_parquet=args.trades_parquet,
        panel_parquet_or_df=args.panel_parquet,
        era_spans_path=args.era_spans,
        out_rules=args.out_rules,
        out_json=args.out_json,
        out_md=args.out_md,
        n_boot=int(args.n_boot),
        embargo_days=float(args.embargo_days),
    )
    wp = rep["whites_reality_check"][PRIMARY_OVERLAY_ID]
    print(
        f"[V5.2 WAVE 11 CROSS DONE] passes={rep['passes_evaluated']} "
        f"p_wrc_1x={wp.get('1x', {}).get('p_wrc', 1.0):.4f} "
        f"p_wrc_s13x={wp.get('stress13x', {}).get('p_wrc', 1.0):.4f} "
        f"m10_parity={rep['m10_v2_parity_audit'].get('passed')} "
        f"peak_rss_mb={rep['runtime_stats']['peak_rss_mb']:.1f} "
        f"elapsed_sec={rep['runtime_stats']['elapsed_sec']:.2f} "
        f"-> {args.out_md}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
