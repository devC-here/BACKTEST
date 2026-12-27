#!/usr/bin/env python3
"""
Wave 10 v5.2 Pure-NumPy/SciPy White-Box Meta-Labeling Models
(`ta_edge_sop/whitebox_meta_models.py`)
============================================================
Glass-box, strictly causal meta-models implemented purely in NumPy + SciPy
(zero sklearn/lightgbm/xgboost/statsmodels dependencies) for trade-level
meta-labeling, risk-conserved sizing, and statistical inference on the
centered 100/100/100 Discovery/Holdout split.

Includes:
  - `WhiteBoxPreprocessor`: fold-local median imputation, missingness flags
    (only if missing rate > 1%), [p01, p99] winsorization, z-score scaling.
  - `build_discovery_era_folds`: 4 chronological era-blocked folds
    (`Era1_Pre`, `Era1_Post`, `Era2_Pre`, `Era2_Post`) with strict interval
    purging + embargo days and zero Holdout contamination assertions.
  - 6 White-Box Models:
      M1_L2_LOGISTIC_META
      M2_L1_HUBER_EXPECTED_R
      M3_MONOTONIC_GAM_EBM
      M4_SHALLOW_INTERPRETABLE_TREE
      M5_RULEFIT_SPARSE
      M6_FRICTION_VOL_HEURISTIC
  - Pooling Modes: `pooled_by_asset_class` (empirical-Bayes shrinkage for
    `n_disc < 1500` toward global model) and `pooled_global`.
  - Risk-Conserved Sizing Policies: `SIZE_CONT`, `VETO_15_RENORM`,
    `VETO_25_UNSCALED` (calibrated strictly on Discovery OOF scores).
  - Pure-NumPy ML Diagnostics & Inference: ROC-AUC, PR-AUC, Brier, 5-bin
    calibration, veto confusion matrix, Spearman IC, D1..D10 decile lift,
    stationary weekly block bootstrap (2,000 paths), White's Reality Check.
"""
from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

from dataclasses import dataclass, field
import math
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear, minimize
from scipy.special import expit
from scipy.stats import rankdata, spearmanr

# ---------------------------------------------------------------------------
# Shared Feature & Pooling Constants
# ---------------------------------------------------------------------------
ENTRY_FEATURE_NAMES: Tuple[str, ...] = (
    "spread_to_atr_ratio",
    "sl_to_atr_ratio",
    "tp_to_sl_ratio",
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
STATE_FEATURE_NAMES: Tuple[str, ...] = (
    "strat_roll20_exp_r",
    "ac_roll50_exp_r",
    "port_dd_state",
)
ALL_FEATURE_NAMES: Tuple[str, ...] = ENTRY_FEATURE_NAMES + STATE_FEATURE_NAMES

CANON_ASSET_CLASSES: Tuple[str, ...] = ("forex", "metals", "indices")
MODEL_IDS: Tuple[str, ...] = (
    "M1_L2_LOGISTIC_META",
    "M2_L1_HUBER_EXPECTED_R",
    "M3_MONOTONIC_GAM_EBM",
    "M4_SHALLOW_INTERPRETABLE_TREE",
    "M5_RULEFIT_SPARSE",
    "M6_FRICTION_VOL_HEURISTIC",
)
POLICY_IDS: Tuple[str, ...] = (
    "SIZE_CONT",
    "VETO_15_RENORM",
    "VETO_25_UNSCALED",
)
MS_PER_DAY: int = 86_400_000

_AC_CANON_MAP: Dict[str, str] = {
    "forex": "forex",
    "fx": "forex",
    "metal": "metals",
    "metals": "metals",
    "index": "indices",
    "indices": "indices",
    "stock": "stocks",
    "stocks": "stocks",
}


def canon_asset_class(value: Any) -> str:
    low = str(value).strip().lower()
    return _AC_CANON_MAP.get(low, low)


# ---------------------------------------------------------------------------
# 1. WhiteBoxPreprocessor (Fold-Local Only)
# ---------------------------------------------------------------------------
class WhiteBoxPreprocessor:
    """
    Strictly training-fold preprocessor:
      - Computes per-feature missingness rate (non-finite = NaN or +-Inf).
      - Imputes missing values with training median (0.0 if column all-missing).
      - Adds binary `<feat>_missing` indicator column ONLY if miss_rate > 0.01.
      - Winsorizes continuous features to training [p01, p99] bounds.
      - Z-score standardizes continuous features (std < 1e-8 -> 1.0).
      - Leaves binary `<feat>_missing` indicators as {0.0, 1.0} for readability.
    """

    def __init__(self, missing_rate_threshold: float = 0.01) -> None:
        self.missing_rate_threshold: float = float(missing_rate_threshold)
        self.feature_names: Tuple[str, ...] = ()
        self.output_feature_names: Tuple[str, ...] = ()
        self.missing_rates: np.ndarray = np.zeros(0, dtype=np.float64)
        self.medians: np.ndarray = np.zeros(0, dtype=np.float64)
        self.p01: np.ndarray = np.zeros(0, dtype=np.float64)
        self.p99: np.ndarray = np.zeros(0, dtype=np.float64)
        self.means: np.ndarray = np.zeros(0, dtype=np.float64)
        self.stds: np.ndarray = np.ones(0, dtype=np.float64)
        self.missing_indicator_indices: Tuple[int, ...] = ()
        self.fitted: bool = False

    def fit(self, X_raw: np.ndarray, feature_names: Optional[Sequence[str]] = None) -> "WhiteBoxPreprocessor":
        X = np.asarray(X_raw, dtype=np.float64)
        if X.ndim != 2:
            raise ValueError(f"Expected 2D matrix, got shape {X.shape}")
        n, d = X.shape
        if feature_names is None:
            names = tuple(f"f{j}" for j in range(d))
        else:
            if len(feature_names) != d:
                raise ValueError(f"feature_names length {len(feature_names)} != n_cols {d}")
            names = tuple(str(c) for c in feature_names)

        miss_rates = np.zeros(d, dtype=np.float64)
        medians = np.zeros(d, dtype=np.float64)
        p01 = np.zeros(d, dtype=np.float64)
        p99 = np.zeros(d, dtype=np.float64)
        means = np.zeros(d, dtype=np.float64)
        stds = np.ones(d, dtype=np.float64)
        miss_ind_idx: List[int] = []

        for j in range(d):
            col = X[:, j]
            fin = np.isfinite(col)
            if n == 0:
                miss_rates[j] = 1.0
                continue
            mr = float(np.mean(~fin))
            miss_rates[j] = mr
            if mr > self.missing_rate_threshold:
                miss_ind_idx.append(j)
            if bool(np.any(fin)):
                med = float(np.median(col[fin]))
            else:
                med = 0.0
            medians[j] = med
            imp = np.where(fin, col, med)
            lo = float(np.percentile(imp, 1.0))
            hi = float(np.percentile(imp, 99.0))
            if hi < lo:
                hi = lo
            p01[j] = lo
            p99[j] = hi
            clipped = np.clip(imp, lo, hi)
            mu = float(np.mean(clipped))
            sd = float(np.std(clipped, ddof=0))
            means[j] = mu
            stds[j] = sd if sd >= 1e-8 else 1.0

        self.feature_names = names
        self.missing_rates = miss_rates
        self.medians = medians
        self.p01 = p01
        self.p99 = p99
        self.means = means
        self.stds = stds
        self.missing_indicator_indices = tuple(miss_ind_idx)
        self.output_feature_names = names + tuple(f"{names[j]}_missing" for j in miss_ind_idx)
        self.fitted = True
        return self

    def transform(self, X_raw: np.ndarray) -> np.ndarray:
        if not self.fitted:
            raise RuntimeError("WhiteBoxPreprocessor must be fit before transform()")
        X = np.asarray(X_raw, dtype=np.float64)
        if X.ndim != 2 or X.shape[1] != len(self.feature_names):
            raise ValueError(f"Expected shape (n, {len(self.feature_names)}), got {X.shape}")
        n, d = X.shape
        n_ind = len(self.missing_indicator_indices)
        out = np.empty((n, d + n_ind), dtype=np.float64)
        if n == 0:
            return out

        fin_mask = np.isfinite(X)
        for j in range(d):
            col = X[:, j]
            imp = np.where(fin_mask[:, j], col, self.medians[j])
            clipped = np.clip(imp, self.p01[j], self.p99[j])
            out[:, j] = (clipped - self.means[j]) / self.stds[j]

        for k, j in enumerate(self.missing_indicator_indices):
            out[:, d + k] = (~fin_mask[:, j]).astype(np.float64)
        return out

    def fit_transform(
        self,
        X_raw: np.ndarray,
        feature_names: Optional[Sequence[str]] = None,
    ) -> np.ndarray:
        self.fit(X_raw, feature_names=feature_names)
        return self.transform(X_raw)

    def raw_from_z(self, col_idx: int, z_val: float) -> float:
        """Converts standardized value back to raw clipped feature scale."""
        if col_idx < len(self.feature_names):
            raw = float(z_val) * float(self.stds[col_idx]) + float(self.means[col_idx])
            return float(np.clip(raw, self.p01[col_idx], self.p99[col_idx]))
        return float(z_val)

    def to_dict(self) -> Dict[str, Any]:
        if not self.fitted:
            return {"fitted": False}
        feats: List[Dict[str, Any]] = []
        miss_set = set(self.missing_indicator_indices)
        for j, name in enumerate(self.feature_names):
            feats.append({
                "name": name,
                "missing_rate": round(float(self.missing_rates[j]), 6),
                "has_missing_indicator": bool(j in miss_set),
                "median": round(float(self.medians[j]), 6),
                "p01": round(float(self.p01[j]), 6),
                "p99": round(float(self.p99[j]), 6),
                "mean": round(float(self.means[j]), 6),
                "std": round(float(self.stds[j]), 6),
            })
        return {
            "fitted": True,
            "missing_rate_threshold": self.missing_rate_threshold,
            "n_input_features": len(self.feature_names),
            "n_output_features": len(self.output_feature_names),
            "missing_indicators_added": [f"{self.feature_names[j]}_missing" for j in self.missing_indicator_indices],
            "features": feats,
        }


# ---------------------------------------------------------------------------
# 2. Chronological Era-Blocked Purged Discovery Folds
# ---------------------------------------------------------------------------
def build_discovery_era_folds(
    df_disc: pd.DataFrame,
    embargo_days: float = 7.0,
) -> List[Tuple[str, np.ndarray, np.ndarray]]:
    """
    Splits Discovery rows (`is_holdout == 0`) chronologically into 4 era-blocked
    folds (`Era1_Pre`, `Era1_Post`, `Era2_Pre`, `Era2_Post`), purging any
    training row whose `[entry_time_ms, exit_time_ms]` overlaps
    `[val_min_ts - embargo_ms, val_max_ts + embargo_ms]`.

    Returns positional integer indices into `df_disc`.
    """
    if len(df_disc) == 0:
        raise ValueError("df_disc is empty")
    hold_arr = df_disc["is_holdout"].to_numpy(dtype=np.int64, copy=False)
    if bool(np.any(hold_arr != 0)):
        raise AssertionError("Holdout leakage violation: is_holdout != 0 passed to build_discovery_era_folds")

    eras = df_disc["era"].astype(str).to_numpy()
    syms = df_disc["symbol"].astype(str).to_numpy()
    weeks = df_disc["week_num"].to_numpy(dtype=np.int64, copy=False)
    entry_ms = df_disc["entry_time_ms"].to_numpy(dtype=np.int64, copy=False)
    exit_ms = df_disc["exit_time_ms"].to_numpy(dtype=np.int64, copy=False)
    exit_ms = np.maximum(entry_ms, exit_ms)
    n = len(df_disc)

    fold_labels = np.full(n, "", dtype=object)
    era_specs = (
        ("era_2015_2019", "Era1_Pre", "Era1_Post"),
        ("era_2021_2026", "Era2_Pre", "Era2_Post"),
    )

    for era_name, pre_name, post_name in era_specs:
        era_idx = np.flatnonzero(eras == era_name)
        if len(era_idx) == 0:
            continue

        # Detect holdout week gap per symbol (gap >= 10 weeks between Discovery chunks);
        # fall back to era-level gap or median week_num / entry_time_ms if no gap exists.
        uniq_syms = np.unique(syms[era_idx])
        assigned_era = np.zeros(len(era_idx), dtype=np.int8)  # 1 = Pre, 2 = Post

        # Precompute era-level fallback threshold
        era_uniq_w = np.unique(weeks[era_idx])
        era_gap_mid: Optional[float] = None
        if len(era_uniq_w) >= 2:
            diffs = np.diff(era_uniq_w)
            max_i = int(np.argmax(diffs))
            if int(diffs[max_i]) >= 10:
                era_gap_mid = 0.5 * float(era_uniq_w[max_i] + era_uniq_w[max_i + 1])
            else:
                era_gap_mid = float(np.median(weeks[era_idx]))
        era_ts_med = float(np.median(entry_ms[era_idx]))

        for sym in uniq_syms:
            local_m = syms[era_idx] == sym
            local_idx = np.flatnonzero(local_m)
            sw = weeks[era_idx[local_idx]]
            uw = np.unique(sw)
            split_mid: Optional[float] = None
            if len(uw) >= 2:
                sdiffs = np.diff(uw)
                smi = int(np.argmax(sdiffs))
                if int(sdiffs[smi]) >= 10:
                    split_mid = 0.5 * float(uw[smi] + uw[smi + 1])
            if split_mid is not None:
                assigned_era[local_idx] = np.where(sw < split_mid, 1, 2)
            elif era_gap_mid is not None and len(era_uniq_w) >= 2:
                assigned_era[local_idx] = np.where(sw <= era_gap_mid, 1, 2)
            else:
                st = entry_ms[era_idx[local_idx]]
                assigned_era[local_idx] = np.where(st <= era_ts_med, 1, 2)

        for pos, code in enumerate(assigned_era):
            fold_labels[era_idx[pos]] = pre_name if code == 1 else post_name

    # If any non-standard era name appeared, guard loudly
    unassigned = np.flatnonzero(fold_labels == "")
    if len(unassigned) > 0:
        raise ValueError(f"Unrecognized era label(s) in df_disc: {sorted(set(eras[unassigned]))}")

    embargo_ms = int(round(max(0.0, float(embargo_days)) * MS_PER_DAY))
    folds: List[Tuple[str, np.ndarray, np.ndarray]] = []
    for fname in ("Era1_Pre", "Era1_Post", "Era2_Pre", "Era2_Post"):
        val_idx = np.flatnonzero(fold_labels == fname)
        if len(val_idx) == 0:
            continue
        val_min_ts = int(np.min(entry_ms[val_idx]))
        val_max_ts = int(np.max(exit_ms[val_idx]))
        lo_bound = val_min_ts - embargo_ms
        hi_bound = val_max_ts + embargo_ms

        is_val = fold_labels == fname
        overlaps = (entry_ms <= hi_bound) & (exit_ms >= lo_bound)
        train_idx = np.flatnonzero((~is_val) & (~overlaps))

        # Safety assertions
        assert len(np.intersect1d(train_idx, val_idx)) == 0, f"Overlap detected in fold {fname}"
        assert not bool(np.any(hold_arr[train_idx] != 0)), f"Holdout row in train fold {fname}"
        assert not bool(np.any(hold_arr[val_idx] != 0)), f"Holdout row in val fold {fname}"

        if len(train_idx) == 0:
            raise ValueError(
                f"Purging with embargo_days={embargo_days} emptied training fold {fname}"
            )
        folds.append((fname, train_idx.astype(np.int64), val_idx.astype(np.int64)))

    if len(folds) < 2:
        raise ValueError(f"Need >= 2 non-empty Discovery era folds, got {len(folds)}")
    return folds


# ---------------------------------------------------------------------------
# Internal Loss / Optimization Helpers
# ---------------------------------------------------------------------------
def _smooth_huber_loss_and_grad(
    w: np.ndarray,
    b: float,
    X: np.ndarray,
    y: np.ndarray,
    delta: float,
    alpha_l1: float,
    alpha_l2: float,
    eps_l1: float = 1e-8,
) -> Tuple[float, np.ndarray]:
    n = float(X.shape[0])
    resid = (X @ w + b) - y
    abs_r = np.abs(resid)
    quad = abs_r <= delta
    loss_vec = np.where(quad, 0.5 * resid * resid, delta * (abs_r - 0.5 * delta))
    grad_r = np.clip(resid, -delta, delta) / max(n, 1.0)

    data_loss = float(np.mean(loss_vec))
    l1_term = alpha_l1 * float(np.sum(np.sqrt(w * w + eps_l1))) if alpha_l1 > 0.0 else 0.0
    l2_term = 0.5 * alpha_l2 * float(np.dot(w, w)) if alpha_l2 > 0.0 else 0.0
    loss = data_loss + l1_term + l2_term

    grad_w = X.T @ grad_r
    if alpha_l1 > 0.0:
        grad_w = grad_w + alpha_l1 * (w / np.sqrt(w * w + eps_l1))
    if alpha_l2 > 0.0:
        grad_w = grad_w + alpha_l2 * w
    grad_b = float(np.sum(grad_r))

    grad = np.empty(w.shape[0] + 1, dtype=np.float64)
    grad[:-1] = grad_w
    grad[-1] = grad_b
    return loss, grad


def _fit_huber_elasticnet(
    X: np.ndarray,
    y: np.ndarray,
    *,
    delta: float = 1.0,
    alpha_l1: float = 0.0,
    alpha_l2: float = 0.1,
    soft_thresh: float = 1e-3,
    maxiter: int = 250,
) -> Tuple[np.ndarray, float]:
    n, d = X.shape
    y_mean = float(np.mean(y)) if n > 0 else 0.0
    if n == 0 or d == 0:
        return np.zeros(d, dtype=np.float64), y_mean

    x0 = np.zeros(d + 1, dtype=np.float64)
    x0[-1] = y_mean

    def _obj(params: np.ndarray) -> Tuple[float, np.ndarray]:
        return _smooth_huber_loss_and_grad(
            params[:-1], float(params[-1]), X, y,
            delta=delta, alpha_l1=alpha_l1, alpha_l2=alpha_l2,
        )

    res = minimize(_obj, x0, method="L-BFGS-B", jac=True, options={"maxiter": maxiter, "ftol": 1e-10})
    w = res.x[:-1].copy()
    b = float(res.x[-1])
    if alpha_l1 > 0.0 and soft_thresh > 0.0:
        tiny = np.abs(w) < soft_thresh
        if bool(np.any(tiny)):
            w[tiny] = 0.0
            b = float(np.median(y - X @ w)) if n > 0 else b
    return w, b


def _fit_l2_logistic(
    X: np.ndarray,
    y_bin: np.ndarray,
    lam: float = 10.0,
    maxiter: int = 250,
) -> Tuple[np.ndarray, float]:
    n, d = X.shape
    p_bar = float(np.mean(y_bin)) if n > 0 else 0.5
    p_bar = float(np.clip(p_bar, 1e-4, 1.0 - 1e-4))
    b0 = math.log(p_bar / (1.0 - p_bar))
    if n == 0 or d == 0:
        return np.zeros(d, dtype=np.float64), b0

    x0 = np.zeros(d + 1, dtype=np.float64)
    x0[-1] = b0

    def _obj(params: np.ndarray) -> Tuple[float, np.ndarray]:
        w = params[:-1]
        b = float(params[-1])
        z = X @ w + b
        nll = float(np.sum(np.logaddexp(0.0, z) - y_bin * z))
        reg = 0.5 * lam * float(np.dot(w, w))
        p = expit(z)
        diff = p - y_bin
        grad = np.empty(d + 1, dtype=np.float64)
        grad[:-1] = X.T @ diff + lam * w
        grad[-1] = float(np.sum(diff))
        return nll + reg, grad

    res = minimize(_obj, x0, method="L-BFGS-B", jac=True, options={"maxiter": maxiter, "ftol": 1e-10})
    return res.x[:-1].copy(), float(res.x[-1])


def _format_linear_equation(
    intercept: float,
    weights: np.ndarray,
    names: Sequence[str],
    *,
    lhs: str = "score",
    max_terms: int = 24,
) -> str:
    terms = [(abs(float(weights[j])), float(weights[j]), str(names[j])) for j in range(len(weights)) if abs(float(weights[j])) > 1e-9]
    terms.sort(key=lambda t: -t[0])
    parts = [f"{lhs} = {intercept:+.5f}"]
    for _, wv, nm in terms[:max_terms]:
        parts.append(f"{wv:+.5f} * {nm}")
    if len(terms) > max_terms:
        parts.append(f"... (+{len(terms) - max_terms} more)")
    return " ".join(parts)


def _unstd_linear_terms(
    weights: np.ndarray,
    intercept: float,
    feature_names: Sequence[str],
    preprocessor: Optional[WhiteBoxPreprocessor],
) -> Optional[Dict[str, Any]]:
    if preprocessor is None or not preprocessor.fitted:
        return None
    if len(weights) != len(preprocessor.output_feature_names):
        return None
    d_raw = len(preprocessor.feature_names)
    raw_w = np.zeros(len(weights), dtype=np.float64)
    raw_b = float(intercept)
    for j in range(len(weights)):
        wj = float(weights[j])
        if j < d_raw:
            sd = float(preprocessor.stds[j])
            mu = float(preprocessor.means[j])
            rw = wj / sd
            raw_w[j] = rw
            raw_b -= rw * mu
        else:
            raw_w[j] = wj
    return {
        "intercept_raw": round(raw_b, 6),
        "weights_raw": {str(feature_names[j]): round(float(raw_w[j]), 6) for j in range(len(raw_w)) if abs(raw_w[j]) > 1e-9},
        "equation_raw_clipped_p01_p99": _format_linear_equation(raw_b, raw_w, feature_names, lhs="pred"),
    }


def _safe_win_loss_means(y_r: np.ndarray) -> Tuple[float, float]:
    wins = y_r[y_r > 0.0]
    losses = y_r[y_r <= 0.0]
    mu_w = float(np.mean(wins)) if len(wins) > 0 else 1.0
    mu_l = float(np.mean(losses)) if len(losses) > 0 else -1.0
    return mu_w, mu_l


# ---------------------------------------------------------------------------
# Base Class & 6 White-Box Models
# ---------------------------------------------------------------------------
class BaseWhiteBoxModel:
    model_id: str = "BASE"
    hyperparam_grid: Tuple[Dict[str, Any], ...] = ({},)

    def __init__(self, **params: Any) -> None:
        self.params: Dict[str, Any] = dict(params)
        self.feature_names_: Tuple[str, ...] = ()

    def clone_with(self, params: Mapping[str, Any]) -> "BaseWhiteBoxModel":
        return self.__class__(**dict(params))

    def fit(
        self,
        X: np.ndarray,
        y_r: np.ndarray,
        feature_names: Optional[Sequence[str]] = None,
    ) -> "BaseWhiteBoxModel":
        raise NotImplementedError

    def predict_score(self, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def predict_expected_r(self, X: np.ndarray) -> np.ndarray:
        return self.predict_score(X)

    def cv_loss(self, y_r_val: np.ndarray, X_val: np.ndarray) -> float:
        y_clip = np.clip(y_r_val, -2.0, 4.0)
        pred = self.predict_expected_r(X_val)
        return float(np.mean((pred - y_clip) ** 2))

    def export_formula(
        self,
        feature_names: Sequence[str],
        preprocessor: Optional[WhiteBoxPreprocessor] = None,
    ) -> Dict[str, Any]:
        raise NotImplementedError

    def get_params_flat(self) -> np.ndarray:
        raise NotImplementedError


# --- M1: L2 Logistic Meta ---
class M1L2LogisticMeta(BaseWhiteBoxModel):
    model_id = "M1_L2_LOGISTIC_META"
    hyperparam_grid = tuple({"lam": l} for l in (1.0, 10.0, 50.0, 200.0))

    def __init__(self, lam: float = 10.0) -> None:
        super().__init__(lam=float(lam))
        self.lam = float(lam)
        self.weights_: np.ndarray = np.zeros(0, dtype=np.float64)
        self.intercept_: float = 0.0
        self.p_bar_: float = 0.5
        self.mu_win_: float = 1.0
        self.mu_loss_: float = -1.0

    def fit(
        self,
        X: np.ndarray,
        y_r: np.ndarray,
        feature_names: Optional[Sequence[str]] = None,
    ) -> "M1L2LogisticMeta":
        X = np.asarray(X, dtype=np.float64)
        y_r = np.asarray(y_r, dtype=np.float64)
        self.feature_names_ = tuple(feature_names) if feature_names is not None else tuple(f"f{j}" for j in range(X.shape[1]))
        y_bin = (y_r > 0.0).astype(np.float64)
        self.p_bar_ = float(np.mean(y_bin)) if len(y_bin) else 0.5
        self.mu_win_, self.mu_loss_ = _safe_win_loss_means(np.clip(y_r, -2.0, 4.0))
        self.weights_, self.intercept_ = _fit_l2_logistic(X, y_bin, lam=self.lam)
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
        y_bin = (np.asarray(y_r_val, dtype=np.float64) > 0.0).astype(np.float64)
        p = np.clip(self.predict_proba(X_val), 1e-6, 1.0 - 1e-6)
        return float(-np.mean(y_bin * np.log(p) + (1.0 - y_bin) * np.log(1.0 - p)))

    def export_formula(
        self,
        feature_names: Sequence[str],
        preprocessor: Optional[WhiteBoxPreprocessor] = None,
    ) -> Dict[str, Any]:
        names = tuple(feature_names) if feature_names else self.feature_names_
        return {
            "model_id": self.model_id,
            "type": "l2_logistic",
            "lam": self.lam,
            "p_bar": round(self.p_bar_, 6),
            "mu_win_r": round(self.mu_win_, 6),
            "mu_loss_r": round(self.mu_loss_, 6),
            "intercept_std": round(self.intercept_, 6),
            "weights_std": {names[j]: round(float(self.weights_[j]), 6) for j in range(len(self.weights_))},
            "equation_std": _format_linear_equation(self.intercept_, self.weights_, names, lhs="logit_p_win"),
            "score_definition": "p_win - p_bar",
            "raw_scale": _unstd_linear_terms(self.weights_, self.intercept_, names, preprocessor),
        }

    def get_params_flat(self) -> np.ndarray:
        return np.concatenate((self.weights_, np.array([self.intercept_, self.p_bar_, self.mu_win_, self.mu_loss_], dtype=np.float64)))


# --- M2: L1/L2 Huber Expected R ---
class M2L1HuberExpectedR(BaseWhiteBoxModel):
    model_id = "M2_L1_HUBER_EXPECTED_R"
    hyperparam_grid = tuple(
        {"alpha_l1": a1, "alpha_l2": a2}
        for a1 in (0.002, 0.01, 0.03, 0.08)
        for a2 in (0.01, 0.1, 1.0)
    )

    def __init__(self, alpha_l1: float = 0.01, alpha_l2: float = 0.1, delta: float = 1.0) -> None:
        super().__init__(alpha_l1=float(alpha_l1), alpha_l2=float(alpha_l2), delta=float(delta))
        self.alpha_l1 = float(alpha_l1)
        self.alpha_l2 = float(alpha_l2)
        self.delta = float(delta)
        self.weights_: np.ndarray = np.zeros(0, dtype=np.float64)
        self.intercept_: float = 0.0

    def fit(
        self,
        X: np.ndarray,
        y_r: np.ndarray,
        feature_names: Optional[Sequence[str]] = None,
    ) -> "M2L1HuberExpectedR":
        X = np.asarray(X, dtype=np.float64)
        y = np.clip(np.asarray(y_r, dtype=np.float64), -2.0, 4.0)
        self.feature_names_ = tuple(feature_names) if feature_names is not None else tuple(f"f{j}" for j in range(X.shape[1]))
        self.weights_, self.intercept_ = _fit_huber_elasticnet(
            X, y, delta=self.delta, alpha_l1=self.alpha_l1, alpha_l2=self.alpha_l2, soft_thresh=1e-3,
        )
        return self

    def predict_score(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        if len(X) == 0:
            return np.zeros(0, dtype=np.float64)
        return X @ self.weights_ + self.intercept_

    def cv_loss(self, y_r_val: np.ndarray, X_val: np.ndarray) -> float:
        y = np.clip(np.asarray(y_r_val, dtype=np.float64), -2.0, 4.0)
        r = self.predict_score(X_val) - y
        ar = np.abs(r)
        return float(np.mean(np.where(ar <= self.delta, 0.5 * r * r, self.delta * (ar - 0.5 * self.delta))))

    def export_formula(
        self,
        feature_names: Sequence[str],
        preprocessor: Optional[WhiteBoxPreprocessor] = None,
    ) -> Dict[str, Any]:
        names = tuple(feature_names) if feature_names else self.feature_names_
        active = {names[j]: round(float(self.weights_[j]), 6) for j in range(len(self.weights_)) if abs(self.weights_[j]) > 0.0}
        return {
            "model_id": self.model_id,
            "type": "huber_elasticnet",
            "alpha_l1": self.alpha_l1,
            "alpha_l2": self.alpha_l2,
            "delta": self.delta,
            "n_active_terms": len(active),
            "intercept_std": round(self.intercept_, 6),
            "weights_std": active,
            "equation_std": _format_linear_equation(self.intercept_, self.weights_, names, lhs="expected_r"),
            "raw_scale": _unstd_linear_terms(self.weights_, self.intercept_, names, preprocessor),
        }

    def get_params_flat(self) -> np.ndarray:
        return np.concatenate((self.weights_, np.array([self.intercept_], dtype=np.float64)))


# --- M3: Monotonic Piecewise-Linear GAM (EBM-style) ---
class M3MonotonicGamEbm(BaseWhiteBoxModel):
    model_id = "M3_MONOTONIC_GAM_EBM"
    hyperparam_grid = tuple({"smooth_alpha": a} for a in (0.005, 0.02, 0.1, 0.5))

    def __init__(
        self,
        smooth_alpha: float = 0.02,
        ridge_alpha: float = 0.002,
        n_knots: int = 5,
        nonpos_features: Tuple[str, ...] = ("spread_to_atr_ratio",),
    ) -> None:
        super().__init__(
            smooth_alpha=float(smooth_alpha),
            ridge_alpha=float(ridge_alpha),
            n_knots=int(n_knots),
            nonpos_features=tuple(nonpos_features),
        )
        self.smooth_alpha = float(smooth_alpha)
        self.ridge_alpha = float(ridge_alpha)
        self.n_knots = int(n_knots)
        self.nonpos_features = tuple(nonpos_features)
        self.b0_: float = 0.0
        self.curves_: List[Dict[str, Any]] = []

    def fit(
        self,
        X: np.ndarray,
        y_r: np.ndarray,
        feature_names: Optional[Sequence[str]] = None,
    ) -> "M3MonotonicGamEbm":
        X = np.asarray(X, dtype=np.float64)
        y = np.clip(np.asarray(y_r, dtype=np.float64), -2.0, 4.0)
        n, d = X.shape
        names = tuple(feature_names) if feature_names is not None else tuple(f"f{j}" for j in range(d))
        self.feature_names_ = names

        y_mean = float(np.mean(y)) if n > 0 else 0.0
        if n == 0 or d == 0:
            self.b0_ = y_mean
            self.curves_ = []
            return self

        q_grid = np.linspace(0.0, 1.0, self.n_knots)
        nonpos_set = set(self.nonpos_features)

        # Build increment basis columns: delta_{j,m} = y_{j,m+1} - y_{j,m}
        # h_{j,m}(x) = clip((x - t_m) / (t_{m+1} - t_m), 0, 1)
        basis_cols: List[np.ndarray] = []
        lb_list: List[float] = []
        ub_list: List[float] = []
        feat_slices: List[Tuple[int, str, np.ndarray, int, int, bool]] = []
        pen_rows: List[Tuple[np.ndarray, float]] = []

        col_cursor = 0
        for j in range(d):
            col = X[:, j]
            knots = np.unique(np.quantile(col, q_grid))
            if len(knots) < 2:
                continue
            n_seg = len(knots) - 1
            is_nonpos = names[j] in nonpos_set
            start = col_cursor
            for m in range(n_seg):
                width = float(knots[m + 1] - knots[m])
                if width <= 1e-12:
                    continue
                h_col = np.clip((col - knots[m]) / width, 0.0, 1.0)
                basis_cols.append(h_col)
                lb_list.append(-np.inf)
                ub_list.append(0.0 if is_nonpos else np.inf)
                col_cursor += 1
            end = col_cursor
            if end > start:
                feat_slices.append((j, names[j], knots, start, end, is_nonpos))

        n_theta = col_cursor
        if n_theta == 0:
            self.b0_ = y_mean
            self.curves_ = []
            return self

        # Build curvature (2nd-difference) and small ridge penalty matrices
        scale_n = math.sqrt(max(float(n), 1.0))
        smooth_w = math.sqrt(max(self.smooth_alpha, 0.0)) * scale_n
        ridge_w = math.sqrt(max(self.ridge_alpha, 1e-8)) * scale_n

        n_curv = sum(max(0, (end - start) - 1) for _, _, _, start, end, _ in feat_slices)
        n_aug = n + n_curv + n_theta

        A = np.zeros((n_aug, n_theta), dtype=np.float64)
        b_vec = np.zeros(n_aug, dtype=np.float64)

        for c_idx, h_col in enumerate(basis_cols):
            A[:n, c_idx] = h_col
        b_vec[:n] = y - y_mean

        row_cur = n
        if smooth_w > 0.0:
            for _, _, _, start, end, _ in feat_slices:
                for k in range(start, end - 1):
                    A[row_cur, k] = -smooth_w
                    A[row_cur, k + 1] = smooth_w
                    row_cur += 1

        for k in range(n_theta):
            A[row_cur, k] = ridge_w
            row_cur += 1

        lb = np.asarray(lb_list, dtype=np.float64)
        ub = np.asarray(ub_list, dtype=np.float64)
        sol = lsq_linear(A, b_vec, bounds=(lb, ub), method="trf", lsmr_tol="auto")
        theta = sol.x

        # Reconstruct zero-centered (knot_x, knot_y) curves and fold means into b0_
        curves: List[Dict[str, Any]] = []
        b0 = y_mean
        for j, nm, knots, start, end, is_nonpos in feat_slices:
            deltas = theta[start:end]
            knot_y = np.concatenate(([0.0], np.cumsum(deltas)))
            # Evaluate training contribution using exact hat basis = np.interp
            g_train = np.interp(X[:, j], knots, knot_y)
            g_mean = float(np.mean(g_train))
            knot_y = knot_y - g_mean
            b0 += g_mean
            curves.append({
                "col_idx": int(j),
                "feature": str(nm),
                "monotonic_nonpos": bool(is_nonpos),
                "knot_x": knots.astype(np.float64),
                "knot_y": knot_y.astype(np.float64),
                "range_y": float(np.max(knot_y) - np.min(knot_y)),
            })

        self.b0_ = float(b0)
        self.curves_ = curves
        return self

    def predict_score(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        n = len(X)
        if n == 0:
            return np.zeros(0, dtype=np.float64)
        pred = np.full(n, self.b0_, dtype=np.float64)
        for c in self.curves_:
            pred += np.interp(X[:, c["col_idx"]], c["knot_x"], c["knot_y"])
        return pred

    def cv_loss(self, y_r_val: np.ndarray, X_val: np.ndarray) -> float:
        y = np.clip(np.asarray(y_r_val, dtype=np.float64), -2.0, 4.0)
        pred = self.predict_score(X_val)
        return float(np.mean((pred - y) ** 2))

    def export_formula(
        self,
        feature_names: Sequence[str],
        preprocessor: Optional[WhiteBoxPreprocessor] = None,
    ) -> Dict[str, Any]:
        names = tuple(feature_names) if feature_names else self.feature_names_
        sorted_curves = sorted(self.curves_, key=lambda c: -float(c["range_y"]))
        exported = []
        for c in sorted_curves:
            j = int(c["col_idx"])
            kx = [round(float(v), 6) for v in c["knot_x"]]
            ky = [round(float(v), 6) for v in c["knot_y"]]
            item: Dict[str, Any] = {
                "feature": str(names[j]) if j < len(names) else c["feature"],
                "monotonic_nonpos": bool(c["monotonic_nonpos"]),
                "range_y": round(float(c["range_y"]), 6),
                "knot_x_std": kx,
                "knot_y": ky,
            }
            if preprocessor is not None and preprocessor.fitted:
                item["knot_x_raw"] = [round(preprocessor.raw_from_z(j, float(v)), 6) for v in c["knot_x"]]
            exported.append(item)
        return {
            "model_id": self.model_id,
            "type": "piecewise_linear_gam",
            "smooth_alpha": self.smooth_alpha,
            "ridge_alpha": self.ridge_alpha,
            "b0": round(self.b0_, 6),
            "nonpos_features": list(self.nonpos_features),
            "curves": exported,
        }

    def get_params_flat(self) -> np.ndarray:
        parts = [np.array([self.b0_], dtype=np.float64)]
        for c in self.curves_:
            parts.append(c["knot_x"])
            parts.append(c["knot_y"])
        return np.concatenate(parts)


# --- Internal Greedy Regression Tree (Shared by M4 & M5) ---
@dataclass
class _TreeNode:
    node_id: int
    depth: int
    indices: np.ndarray
    pred: float
    sse: float
    is_leaf: bool = True
    feat_idx: int = -1
    threshold: float = 0.0
    left: Optional["_TreeNode"] = None
    right: Optional["_TreeNode"] = None
    gain: float = 0.0


def _best_split_for_node(
    X: np.ndarray,
    y: np.ndarray,
    indices: np.ndarray,
    min_samples_leaf: int,
    max_thresholds: int = 31,
) -> Tuple[float, int, float, np.ndarray, np.ndarray]:
    n = len(indices)
    if n < 2 * min_samples_leaf:
        return 0.0, -1, 0.0, np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)

    ys = y[indices]
    total_sum = float(np.sum(ys))
    total_sq = float(np.sum(ys * ys))
    parent_sse = max(0.0, total_sq - (total_sum * total_sum) / float(n))

    best_gain = 0.0
    best_feat = -1
    best_thr = 0.0
    d = X.shape[1]
    q_pts = np.linspace(0.03, 0.97, max_thresholds)

    for j in range(d):
        xj = X[indices, j]
        thrs = np.unique(np.quantile(xj, q_pts))
        if len(thrs) == 0:
            continue
        # Vectorized threshold scan using sorted order
        order = np.argsort(xj, kind="mergesort")
        x_sorted = xj[order]
        y_sorted = ys[order]
        csum = np.cumsum(y_sorted)

        # Last index with x_sorted <= thr
        pos = np.searchsorted(x_sorted, thrs, side="right") - 1
        valid = (pos >= min_samples_leaf - 1) & (pos < n - min_samples_leaf)
        if not bool(np.any(valid)):
            continue
        pos_v = pos[valid]
        thrs_v = thrs[valid]

        n_left = (pos_v + 1).astype(np.float64)
        n_right = float(n) - n_left
        s_left = csum[pos_v]
        s_right = total_sum - s_left

        # Exact gain = (s_left^2 / n_left + s_right^2 / n_right) - total_sum^2 / n
        gains = (s_left * s_left / n_left) + (s_right * s_right / n_right) - (total_sum * total_sum / float(n))
        g_idx = int(np.argmax(gains))
        g_val = float(gains[g_idx])
        if g_val > best_gain + 1e-12:
            best_gain = g_val
            best_feat = j
            best_thr = float(thrs_v[g_idx])

    if best_feat < 0 or best_gain <= 0.0:
        return 0.0, -1, 0.0, np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)

    mask_l = X[indices, best_feat] <= best_thr
    left_idx = indices[mask_l]
    right_idx = indices[~mask_l]
    if len(left_idx) < min_samples_leaf or len(right_idx) < min_samples_leaf:
        return 0.0, -1, 0.0, np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    _ = parent_sse
    return best_gain, best_feat, best_thr, left_idx, right_idx


def _fit_greedy_reg_tree(
    X: np.ndarray,
    y: np.ndarray,
    *,
    max_depth: int = 3,
    max_leaf_nodes: int = 6,
    min_samples_leaf: int = 150,
    min_r2_gain: float = 0.002,
    max_thresholds: int = 31,
) -> _TreeNode:
    n = len(y)
    if n == 0:
        return _TreeNode(0, 0, np.empty(0, dtype=np.int64), 0.0, 0.0, is_leaf=True)

    root_idx = np.arange(n, dtype=np.int64)
    root_pred = float(np.mean(y))
    root_sse = float(np.sum((y - root_pred) ** 2))
    root = _TreeNode(0, 0, root_idx, root_pred, root_sse, is_leaf=True)
    if n < 2 * min_samples_leaf or root_sse <= 1e-12:
        return root

    min_abs_gain = max(0.0, float(min_r2_gain)) * root_sse
    next_id = 1
    leaves: List[_TreeNode] = [root]
    split_cache: Dict[int, Tuple[float, int, float, np.ndarray, np.ndarray]] = {}

    while len(leaves) < max_leaf_nodes:
        best_leaf: Optional[_TreeNode] = None
        best_payload: Optional[Tuple[float, int, float, np.ndarray, np.ndarray]] = None

        for lf in leaves:
            if lf.depth >= max_depth:
                continue
            if lf.node_id not in split_cache:
                split_cache[lf.node_id] = _best_split_for_node(
                    X, y, lf.indices, min_samples_leaf=min_samples_leaf, max_thresholds=max_thresholds,
                )
            cand = split_cache[lf.node_id]
            if cand[0] >= min_abs_gain and cand[1] >= 0:
                if best_payload is None or cand[0] > best_payload[0] + 1e-12:
                    best_payload = cand
                    best_leaf = lf

        if best_leaf is None or best_payload is None:
            break

        gain, feat_idx, thr, l_idx, r_idx = best_payload
        yl = y[l_idx]
        yr = y[r_idx]
        pl = float(np.mean(yl))
        pr = float(np.mean(yr))
        ssel = float(np.sum((yl - pl) ** 2))
        sser = float(np.sum((yr - pr) ** 2))

        left_node = _TreeNode(next_id, best_leaf.depth + 1, l_idx, pl, ssel, is_leaf=True)
        next_id += 1
        right_node = _TreeNode(next_id, best_leaf.depth + 1, r_idx, pr, sser, is_leaf=True)
        next_id += 1

        best_leaf.is_leaf = False
        best_leaf.feat_idx = int(feat_idx)
        best_leaf.threshold = float(thr)
        best_leaf.gain = float(gain)
        best_leaf.left = left_node
        best_leaf.right = right_node

        leaves.remove(best_leaf)
        leaves.append(left_node)
        leaves.append(right_node)

    return root


def _predict_tree(node: _TreeNode, X: np.ndarray) -> np.ndarray:
    n = len(X)
    out = np.empty(n, dtype=np.float64)
    if n == 0:
        return out

    def _fill(cur: _TreeNode, idx: np.ndarray) -> None:
        if len(idx) == 0:
            return
        if cur.is_leaf or cur.left is None or cur.right is None:
            out[idx] = cur.pred
            return
        ml = X[idx, cur.feat_idx] <= cur.threshold
        _fill(cur.left, idx[ml])
        _fill(cur.right, idx[~ml])

    _fill(node, np.arange(n, dtype=np.int64))
    return out


def _extract_tree_rules(
    node: _TreeNode,
    path: Tuple[Tuple[int, str, float], ...] = (),
) -> List[Tuple[Tuple[Tuple[int, str, float], ...], float, int]]:
    if node.is_leaf or node.left is None or node.right is None:
        return [(path, float(node.pred), int(len(node.indices)))]
    left_path = path + ((int(node.feat_idx), "<=", float(node.threshold)),)
    right_path = path + ((int(node.feat_idx), ">", float(node.threshold)),)
    return _extract_tree_rules(node.left, left_path) + _extract_tree_rules(node.right, right_path)


def _format_rule_conditions(
    conds: Tuple[Tuple[int, str, float], ...],
    feature_names: Sequence[str],
    preprocessor: Optional[WhiteBoxPreprocessor] = None,
) -> str:
    if not conds:
        return "ALL"
    parts = []
    for f_idx, op, thr in conds:
        nm = str(feature_names[f_idx]) if f_idx < len(feature_names) else f"f{f_idx}"
        val = preprocessor.raw_from_z(f_idx, thr) if (preprocessor is not None and preprocessor.fitted) else thr
        parts.append(f"{nm} {op} {val:.4f}")
    return " AND ".join(parts)


# --- M4: Shallow Interpretable Regression Tree ---
class M4ShallowInterpretableTree(BaseWhiteBoxModel):
    model_id = "M4_SHALLOW_INTERPRETABLE_TREE"
    hyperparam_grid = tuple(
        {"max_depth": d, "min_r2_gain": g}
        for d in (2, 3)
        for g in (0.001, 0.003, 0.008, 0.02)
    )

    def __init__(
        self,
        max_depth: int = 3,
        max_leaf_nodes: int = 6,
        min_samples_leaf: int = 150,
        min_r2_gain: float = 0.003,
    ) -> None:
        super().__init__(
            max_depth=int(max_depth),
            max_leaf_nodes=min(6, int(max_leaf_nodes)),
            min_samples_leaf=int(min_samples_leaf),
            min_r2_gain=float(min_r2_gain),
        )
        self.max_depth = int(max_depth)
        self.max_leaf_nodes = min(6, int(max_leaf_nodes))
        self.min_samples_leaf = int(min_samples_leaf)
        self.min_r2_gain = float(min_r2_gain)
        self.root_: Optional[_TreeNode] = None

    def fit(
        self,
        X: np.ndarray,
        y_r: np.ndarray,
        feature_names: Optional[Sequence[str]] = None,
    ) -> "M4ShallowInterpretableTree":
        X = np.asarray(X, dtype=np.float64)
        y = np.clip(np.asarray(y_r, dtype=np.float64), -2.0, 4.0)
        self.feature_names_ = tuple(feature_names) if feature_names is not None else tuple(f"f{j}" for j in range(X.shape[1]))
        self.root_ = _fit_greedy_reg_tree(
            X, y,
            max_depth=self.max_depth,
            max_leaf_nodes=self.max_leaf_nodes,
            min_samples_leaf=self.min_samples_leaf,
            min_r2_gain=self.min_r2_gain,
        )
        return self

    def predict_score(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        if self.root_ is None or len(X) == 0:
            return np.zeros(len(X), dtype=np.float64)
        return _predict_tree(self.root_, X)

    def export_formula(
        self,
        feature_names: Sequence[str],
        preprocessor: Optional[WhiteBoxPreprocessor] = None,
    ) -> Dict[str, Any]:
        names = tuple(feature_names) if feature_names else self.feature_names_
        if self.root_ is None:
            return {"model_id": self.model_id, "rules": []}
        raw_rules = _extract_tree_rules(self.root_)
        rules_out = []
        for conds, pred, cnt in raw_rules:
            cond_txt_std = _format_rule_conditions(conds, names, preprocessor=None)
            cond_txt_raw = _format_rule_conditions(conds, names, preprocessor=preprocessor)
            rules_out.append({
                "if_raw": cond_txt_raw,
                "if_std": cond_txt_std,
                "then_expected_r": round(pred, 6),
                "n_train": int(cnt),
                "readable": f"IF {cond_txt_raw} THEN expected_r = {pred:+.4f} (n={cnt})",
            })
        return {
            "model_id": self.model_id,
            "type": "shallow_regression_tree",
            "max_depth": self.max_depth,
            "max_leaf_nodes": self.max_leaf_nodes,
            "min_samples_leaf": self.min_samples_leaf,
            "min_r2_gain": self.min_r2_gain,
            "n_leaves": len(rules_out),
            "rules": rules_out,
        }

    def get_params_flat(self) -> np.ndarray:
        if self.root_ is None:
            return np.zeros(0, dtype=np.float64)
        vals: List[float] = []
        for conds, pred, cnt in _extract_tree_rules(self.root_):
            vals.extend([float(pred), float(cnt)])
            for f_idx, op, thr in conds:
                vals.extend([float(f_idx), 0.0 if op == "<=" else 1.0, float(thr)])
        return np.asarray(vals, dtype=np.float64)


# --- M5: Sparse RuleFit (12 Depth-2 Trees <= 30 Rules + Linear -> <= 8 Terms) ---
def _eval_rule(X: np.ndarray, conds: Tuple[Tuple[int, str, float], ...]) -> np.ndarray:
    mask = np.ones(X.shape[0], dtype=bool)
    for f_idx, op, thr in conds:
        if op == "<=":
            mask &= X[:, f_idx] <= thr
        else:
            mask &= X[:, f_idx] > thr
    return mask.astype(np.float64)


class M5RuleFitSparse(BaseWhiteBoxModel):
    model_id = "M5_RULEFIT_SPARSE"
    hyperparam_grid = tuple(
        {"alpha_l1": a1, "alpha_l2": a2}
        for a1 in (0.01, 0.03, 0.08)
        for a2 in (0.05, 0.25)
    )

    def __init__(
        self,
        alpha_l1: float = 0.03,
        alpha_l2: float = 0.05,
        n_trees: int = 12,
        max_rules: int = 30,
        max_active_terms: int = 8,
        seed: int = 42,
    ) -> None:
        super().__init__(
            alpha_l1=float(alpha_l1),
            alpha_l2=float(alpha_l2),
            n_trees=int(n_trees),
            max_rules=int(max_rules),
            max_active_terms=int(max_active_terms),
            seed=int(seed),
        )
        self.alpha_l1 = float(alpha_l1)
        self.alpha_l2 = float(alpha_l2)
        self.n_trees = int(n_trees)
        self.max_rules = int(max_rules)
        self.max_active_terms = int(max_active_terms)
        self.seed = int(seed)
        self.rules_: List[Tuple[Tuple[int, str, float], ...]] = []
        self.rule_means_: np.ndarray = np.zeros(0, dtype=np.float64)
        self.rule_stds_: np.ndarray = np.ones(0, dtype=np.float64)
        self.linear_indices_: np.ndarray = np.zeros(0, dtype=np.int64)
        self.selected_terms_: List[Tuple[str, int, float]] = []  # ("lin"|"rule", idx, weight)
        self.intercept_: float = 0.0
        self.d_lin_: int = 0

    def fit(
        self,
        X: np.ndarray,
        y_r: np.ndarray,
        feature_names: Optional[Sequence[str]] = None,
    ) -> "M5RuleFitSparse":
        X = np.asarray(X, dtype=np.float64)
        y = np.clip(np.asarray(y_r, dtype=np.float64), -2.0, 4.0)
        n, d = X.shape
        self.d_lin_ = d
        self.feature_names_ = tuple(feature_names) if feature_names is not None else tuple(f"f{j}" for j in range(d))
        self.intercept_ = float(np.mean(y)) if n > 0 else 0.0
        self.rules_ = []
        self.selected_terms_ = []
        if n < 60 or d == 0:
            return self

        rng = np.random.default_rng(self.seed)
        min_leaf = min(150, max(25, n // 20))
        cand_rules: Dict[Tuple[Tuple[int, str, float], ...], Tuple[Tuple[Tuple[int, str, float], ...], float]] = {}

        for t_i in range(self.n_trees):
            boot_idx = rng.integers(0, n, size=n)
            tree = _fit_greedy_reg_tree(
                X[boot_idx], y[boot_idx],
                max_depth=2,
                max_leaf_nodes=4,
                min_samples_leaf=min_leaf,
                min_r2_gain=0.001,
                max_thresholds=19,
            )
            for conds, pred, cnt in _extract_tree_rules(tree):
                if not conds:
                    continue
                norm_conds = tuple(sorted((int(f), op, round(float(thr), 3)) for f, op, thr in conds))
                score_prio = abs(pred - self.intercept_) * math.sqrt(max(float(cnt), 1.0))
                if norm_conds not in cand_rules or score_prio > cand_rules[norm_conds][1]:
                    cand_rules[norm_conds] = (conds, score_prio)

        # Keep up to max_rules=30 unique rules with balanced support [0.03, 0.97]
        ranked = sorted(cand_rules.values(), key=lambda kv: -kv[1])
        kept_rules: List[Tuple[Tuple[int, str, float], ...]] = []
        rule_cols: List[np.ndarray] = []
        r_means: List[float] = []
        r_stds: List[float] = []

        for conds, _ in ranked:
            rv = _eval_rule(X, conds)
            supp = float(np.mean(rv))
            if supp < 0.03 or supp > 0.97:
                continue
            sd = float(np.std(rv, ddof=0))
            if sd < 1e-8:
                continue
            kept_rules.append(conds)
            rule_cols.append((rv - supp) / sd)
            r_means.append(supp)
            r_stds.append(sd)
            if len(kept_rules) >= self.max_rules:
                break

        self.rules_ = kept_rules
        self.rule_means_ = np.asarray(r_means, dtype=np.float64)
        self.rule_stds_ = np.asarray(r_stds, dtype=np.float64)

        if rule_cols:
            Z_rules = np.column_stack(rule_cols)
            Z = np.hstack((X, Z_rules))
        else:
            Z = X

        w_full, b_full = _fit_huber_elasticnet(
            Z, y, delta=1.0, alpha_l1=self.alpha_l1, alpha_l2=self.alpha_l2, soft_thresh=1e-3,
        )
        nz_idx = np.flatnonzero(np.abs(w_full) > 0.0)
        if len(nz_idx) == 0:
            # Fallback: pick top 3 highest-magnitude correlated features so model stays non-trivial
            yc = y - np.mean(y)
            corrs = np.abs((Z.T @ yc) / np.maximum(np.linalg.norm(Z, axis=0) * max(np.linalg.norm(yc), 1e-9), 1e-9))
            nz_idx = np.argsort(-corrs)[:min(3, Z.shape[1])]
        elif len(nz_idx) > self.max_active_terms:
            order = np.argsort(-np.abs(w_full[nz_idx]))[: self.max_active_terms]
            nz_idx = np.sort(nz_idx[order])

        # Refit strictly L2 Huber on <= max_active_terms selected terms (eliminates L1 shrinkage bias!)
        Z_sel = Z[:, nz_idx]
        w_refit, b_refit = _fit_huber_elasticnet(
            Z_sel, y, delta=1.0, alpha_l1=0.0, alpha_l2=self.alpha_l2, soft_thresh=0.0,
        )
        self.intercept_ = float(b_refit)
        terms: List[Tuple[str, int, float]] = []
        for k, col_i in enumerate(nz_idx):
            ci = int(col_i)
            wk = float(w_refit[k])
            if ci < d:
                terms.append(("lin", ci, wk))
            else:
                terms.append(("rule", ci - d, wk))
        self.selected_terms_ = terms
        return self

    def predict_score(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        n = len(X)
        if n == 0:
            return np.zeros(0, dtype=np.float64)
        pred = np.full(n, self.intercept_, dtype=np.float64)
        for kind, idx, wv in self.selected_terms_:
            if kind == "lin":
                pred += wv * X[:, idx]
            else:
                rv = _eval_rule(X, self.rules_[idx])
                pred += wv * ((rv - self.rule_means_[idx]) / self.rule_stds_[idx])
        return pred

    def cv_loss(self, y_r_val: np.ndarray, X_val: np.ndarray) -> float:
        y = np.clip(np.asarray(y_r_val, dtype=np.float64), -2.0, 4.0)
        r = self.predict_score(X_val) - y
        ar = np.abs(r)
        return float(np.mean(np.where(ar <= 1.0, 0.5 * r * r, ar - 0.5)))

    def export_formula(
        self,
        feature_names: Sequence[str],
        preprocessor: Optional[WhiteBoxPreprocessor] = None,
    ) -> Dict[str, Any]:
        names = tuple(feature_names) if feature_names else self.feature_names_
        terms_out = []
        for kind, idx, wv in sorted(self.selected_terms_, key=lambda t: -abs(t[2])):
            if kind == "lin":
                nm = str(names[idx]) if idx < len(names) else f"f{idx}"
                terms_out.append({
                    "kind": "linear",
                    "term": nm,
                    "weight_std": round(float(wv), 6),
                })
            else:
                cond_raw = _format_rule_conditions(self.rules_[idx], names, preprocessor=preprocessor)
                cond_std = _format_rule_conditions(self.rules_[idx], names, preprocessor=None)
                terms_out.append({
                    "kind": "rule",
                    "if_raw": cond_raw,
                    "if_std": cond_std,
                    "support_train": round(float(self.rule_means_[idx]), 4),
                    "weight_std": round(float(wv), 6),
                })
        return {
            "model_id": self.model_id,
            "type": "rulefit_sparse_huber",
            "alpha_l1": self.alpha_l1,
            "alpha_l2": self.alpha_l2,
            "n_trees_bootstrapped": self.n_trees,
            "n_candidate_rules": len(self.rules_),
            "n_active_terms": len(terms_out),
            "intercept": round(self.intercept_, 6),
            "terms": terms_out,
        }

    def get_params_flat(self) -> np.ndarray:
        vals: List[float] = [float(self.intercept_)]
        for kind, idx, wv in self.selected_terms_:
            vals.extend([0.0 if kind == "lin" else 1.0, float(idx), float(wv)])
            if kind == "rule":
                vals.extend([float(self.rule_means_[idx]), float(self.rule_stds_[idx])])
                for f_idx, op, thr in self.rules_[idx]:
                    vals.extend([float(f_idx), 0.0 if op == "<=" else 1.0, float(thr)])
        return np.asarray(vals, dtype=np.float64)


# --- M6: 2-Feature Friction & Volatility Domain Baseline ---
class M6FrictionVolHeuristic(BaseWhiteBoxModel):
    model_id = "M6_FRICTION_VOL_HEURISTIC"
    target_features: Tuple[str, str] = ("spread_to_atr_ratio", "vol_regime_ratio")
    hyperparam_grid = tuple({"alpha_l2": a2} for a2 in (0.001, 0.01, 0.1, 1.0, 10.0))

    def __init__(self, alpha_l2: float = 0.1) -> None:
        super().__init__(alpha_l2=float(alpha_l2))
        self.alpha_l2 = float(alpha_l2)
        self.col_indices_: Tuple[int, ...] = ()
        self.col_names_: Tuple[str, ...] = ()
        self.weights_: np.ndarray = np.zeros(0, dtype=np.float64)
        self.intercept_: float = 0.0

    def fit(
        self,
        X: np.ndarray,
        y_r: np.ndarray,
        feature_names: Optional[Sequence[str]] = None,
    ) -> "M6FrictionVolHeuristic":
        X = np.asarray(X, dtype=np.float64)
        y = np.clip(np.asarray(y_r, dtype=np.float64), -2.0, 4.0)
        names = tuple(feature_names) if feature_names is not None else tuple(f"f{j}" for j in range(X.shape[1]))
        self.feature_names_ = names
        name_to_idx = {nm: j for j, nm in enumerate(names)}
        idx_list = [name_to_idx[t] for t in self.target_features if t in name_to_idx]
        if not idx_list:
            idx_list = list(range(min(2, X.shape[1])))
        self.col_indices_ = tuple(idx_list)
        self.col_names_ = tuple(names[j] for j in idx_list)
        Xs = X[:, list(self.col_indices_)]
        self.weights_, self.intercept_ = _fit_huber_elasticnet(
            Xs, y, delta=1.0, alpha_l1=0.0, alpha_l2=self.alpha_l2, soft_thresh=0.0,
        )
        return self

    def predict_score(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        if len(X) == 0 or not self.col_indices_:
            return np.full(len(X), self.intercept_, dtype=np.float64)
        return X[:, list(self.col_indices_)] @ self.weights_ + self.intercept_

    def cv_loss(self, y_r_val: np.ndarray, X_val: np.ndarray) -> float:
        y = np.clip(np.asarray(y_r_val, dtype=np.float64), -2.0, 4.0)
        r = self.predict_score(X_val) - y
        ar = np.abs(r)
        return float(np.mean(np.where(ar <= 1.0, 0.5 * r * r, ar - 0.5)))

    def export_formula(
        self,
        feature_names: Sequence[str],
        preprocessor: Optional[WhiteBoxPreprocessor] = None,
    ) -> Dict[str, Any]:
        _ = feature_names
        raw_part = None
        if preprocessor is not None and preprocessor.fitted:
            rw = {}
            rb = float(self.intercept_)
            for k, ci in enumerate(self.col_indices_):
                if ci < len(preprocessor.feature_names):
                    w_raw = float(self.weights_[k]) / float(preprocessor.stds[ci])
                    rw[self.col_names_[k]] = round(w_raw, 6)
                    rb -= w_raw * float(preprocessor.means[ci])
            raw_part = {"intercept_raw": round(rb, 6), "weights_raw": rw}
        return {
            "model_id": self.model_id,
            "type": "heuristic_2feat_huber",
            "alpha_l2": self.alpha_l2,
            "features": list(self.col_names_),
            "intercept_std": round(self.intercept_, 6),
            "weights_std": {self.col_names_[k]: round(float(self.weights_[k]), 6) for k in range(len(self.weights_))},
            "equation_std": _format_linear_equation(self.intercept_, self.weights_, self.col_names_, lhs="expected_r"),
            "raw_scale": raw_part,
        }

    def get_params_flat(self) -> np.ndarray:
        return np.concatenate((self.weights_, np.array([self.intercept_], dtype=np.float64)))


MODEL_REGISTRY: Dict[str, type[BaseWhiteBoxModel]] = {
    "M1_L2_LOGISTIC_META": M1L2LogisticMeta,
    "M2_L1_HUBER_EXPECTED_R": M2L1HuberExpectedR,
    "M3_MONOTONIC_GAM_EBM": M3MonotonicGamEbm,
    "M4_SHALLOW_INTERPRETABLE_TREE": M4ShallowInterpretableTree,
    "M5_RULEFIT_SPARSE": M5RuleFitSparse,
    "M6_FRICTION_VOL_HEURISTIC": M6FrictionVolHeuristic,
}


# ---------------------------------------------------------------------------
# 4. Pooled / Asset-Class Empirical-Bayes Fit + Era-Blocked CV
# ---------------------------------------------------------------------------
def _fit_platt_1d(scores: np.ndarray, y_bin: np.ndarray) -> Tuple[float, float]:
    """Fits strictly 1D logistic calibration `p = expit(a * s + b)` with mild L2."""
    n = len(scores)
    p_bar = float(np.clip(np.mean(y_bin) if n > 0 else 0.5, 1e-4, 1.0 - 1e-4))
    b0 = math.log(p_bar / (1.0 - p_bar))
    if n < 20 or float(np.std(scores)) < 1e-8:
        return 0.0, b0
    Xs = scores.reshape(-1, 1)
    sd = max(float(np.std(scores)), 1e-8)
    mu = float(np.mean(scores))
    Z = (Xs - mu) / sd
    w, b = _fit_l2_logistic(Z, y_bin, lam=1.0, maxiter=100)
    a_raw = float(w[0]) / sd
    b_raw = float(b) - a_raw * mu
    return a_raw, b_raw


@dataclass
class FittedMetaBundle:
    model_id: str
    pooling_mode: str  # "pooled_by_asset_class" | "pooled_global"
    feature_names: Tuple[str, ...]
    global_params: Dict[str, Any]
    global_preprocessor: WhiteBoxPreprocessor
    global_model: BaseWhiteBoxModel
    ac_params: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    ac_preprocessors: Dict[str, WhiteBoxPreprocessor] = field(default_factory=dict)
    ac_models: Dict[str, BaseWhiteBoxModel] = field(default_factory=dict)
    ac_shrinkage_weights: Dict[str, float] = field(default_factory=dict)
    ac_disc_counts: Dict[str, int] = field(default_factory=dict)
    platt_a: float = 0.0
    platt_b: float = 0.0
    is_exact_prob: bool = False
    oof_scores: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    oof_expected_r: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    oof_proba: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    cv_metrics_by_hp: List[Dict[str, Any]] = field(default_factory=list)

    def predict(self, X_raw: np.ndarray, asset_classes: Sequence[str]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Returns `(score, expected_r, proba)` using frozen Discovery models."""
        X_raw = np.asarray(X_raw, dtype=np.float64)
        n = len(X_raw)
        if n == 0:
            z = np.zeros(0, dtype=np.float64)
            return z, z, z

        Xg = self.global_preprocessor.transform(X_raw)
        s_glob = self.global_model.predict_score(Xg)
        er_glob = self.global_model.predict_expected_r(Xg)
        if self.is_exact_prob and hasattr(self.global_model, "predict_proba"):
            p_glob = self.global_model.predict_proba(Xg)  # type: ignore[attr-defined]
        else:
            p_glob = expit(np.clip(self.platt_a * s_glob + self.platt_b, -30.0, 30.0))

        if self.pooling_mode != "pooled_by_asset_class" or not self.ac_models:
            return s_glob, er_glob, p_glob

        s_out = s_glob.copy()
        er_out = er_glob.copy()
        p_out = p_glob.copy()
        ac_arr = np.asarray([canon_asset_class(a) for a in asset_classes], dtype=object)

        for ac, ac_mod in self.ac_models.items():
            w_ac = float(self.ac_shrinkage_weights.get(ac, 0.0))
            if w_ac <= 0.0:
                continue
            mask = ac_arr == ac
            if not bool(np.any(mask)):
                continue
            Xa = self.ac_preprocessors[ac].transform(X_raw[mask])
            sa = ac_mod.predict_score(Xa)
            era = ac_mod.predict_expected_r(Xa)
            if self.is_exact_prob and hasattr(ac_mod, "predict_proba"):
                pa = ac_mod.predict_proba(Xa)  # type: ignore[attr-defined]
            else:
                pa = expit(np.clip(self.platt_a * sa + self.platt_b, -30.0, 30.0))
            s_out[mask] = w_ac * sa + (1.0 - w_ac) * s_glob[mask]
            er_out[mask] = w_ac * era + (1.0 - w_ac) * er_glob[mask]
            p_out[mask] = w_ac * pa + (1.0 - w_ac) * p_glob[mask]

        return s_out, er_out, p_out

    def get_params_flat(self) -> np.ndarray:
        parts = [self.global_model.get_params_flat(), np.array([self.platt_a, self.platt_b], dtype=np.float64)]
        for ac in sorted(self.ac_models.keys()):
            parts.append(np.array([self.ac_shrinkage_weights.get(ac, 0.0)], dtype=np.float64))
            parts.append(self.ac_models[ac].get_params_flat())
        return np.concatenate(parts)

    def export_formulas(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "model_id": self.model_id,
            "pooling_mode": self.pooling_mode,
            "is_exact_probability": self.is_exact_prob,
            "global_preprocessor": self.global_preprocessor.to_dict(),
            "global_hyperparams": self.global_params,
            "global_formula": self.global_model.export_formula(
                self.global_preprocessor.output_feature_names,
                preprocessor=self.global_preprocessor,
            ),
            "platt_calibration": None if self.is_exact_prob else {
                "a": round(self.platt_a, 6),
                "b": round(self.platt_b, 6),
            },
            "asset_class_models": {},
        }
        for ac in sorted(self.ac_models.keys()):
            out["asset_class_models"][ac] = {
                "n_disc": int(self.ac_disc_counts.get(ac, 0)),
                "shrinkage_weight_ac": round(float(self.ac_shrinkage_weights.get(ac, 0.0)), 6),
                "hyperparams": self.ac_params.get(ac, {}),
                "preprocessor": self.ac_preprocessors[ac].to_dict(),
                "formula": self.ac_models[ac].export_formula(
                    self.ac_preprocessors[ac].output_feature_names,
                    preprocessor=self.ac_preprocessors[ac],
                ),
            }
        return out


def _shrinkage_weight(n_ac: int, threshold: int = 1500, prior_strength: float = 1200.0, min_n: int = 80) -> float:
    if n_ac < min_n:
        return 0.0
    if n_ac < threshold:
        return float(n_ac) / (float(n_ac) + float(prior_strength))
    return 1.0


def fit_and_cv_meta_model(
    model_id: str,
    X_disc_raw: np.ndarray,
    y_disc_r: np.ndarray,
    ac_disc: Sequence[str],
    folds: Sequence[Tuple[str, np.ndarray, np.ndarray]],
    feature_names: Sequence[str],
    *,
    pooling_mode: str = "pooled_by_asset_class",
    min_ac_train_for_specific: int = 80,
) -> FittedMetaBundle:
    """
    Runs strict 4-fold era-blocked CV on Discovery ONLY (fold-local preprocessing
    on every train split!), tunes hyperparameters per global and per asset class,
    collects leak-free Discovery OOF predictions, and refits frozen final models
    on full Discovery (`is_holdout == 0`).
    """
    if model_id not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model_id: {model_id}")
    if pooling_mode not in ("pooled_by_asset_class", "pooled_global"):
        raise ValueError(f"Unknown pooling_mode: {pooling_mode}")

    cls = MODEL_REGISTRY[model_id]
    X_disc_raw = np.asarray(X_disc_raw, dtype=np.float64)
    y_disc_r = np.asarray(y_disc_r, dtype=np.float64)
    ac_arr = np.asarray([canon_asset_class(a) for a in ac_disc], dtype=object)
    feat_names = tuple(str(c) for c in feature_names)
    n = len(y_disc_r)
    is_exact_prob = model_id == "M1_L2_LOGISTIC_META"

    # Precompute fold-local global preprocessors once (saves time across HP grid)
    fold_glob_prep: List[Tuple[str, np.ndarray, np.ndarray, WhiteBoxPreprocessor, np.ndarray, np.ndarray]] = []
    for fname, tr_idx, va_idx in folds:
        prep = WhiteBoxPreprocessor().fit(X_disc_raw[tr_idx], feature_names=feat_names)
        X_tr = prep.transform(X_disc_raw[tr_idx])
        X_va = prep.transform(X_disc_raw[va_idx])
        fold_glob_prep.append((fname, tr_idx, va_idx, prep, X_tr, X_va))

    # 1. Tune GLOBAL hyperparameters strictly on Discovery era folds
    best_glob_hp: Dict[str, Any] = dict(cls.hyperparam_grid[0])
    best_glob_loss = float("inf")
    best_glob_oof_s = np.zeros(n, dtype=np.float64)
    best_glob_oof_er = np.zeros(n, dtype=np.float64)
    best_glob_oof_p = np.zeros(n, dtype=np.float64)
    hp_log: List[Dict[str, Any]] = []

    for hp in cls.hyperparam_grid:
        oof_s = np.zeros(n, dtype=np.float64)
        oof_er = np.zeros(n, dtype=np.float64)
        oof_p = np.zeros(n, dtype=np.float64)
        losses: List[float] = []
        weights_f: List[float] = []
        for _, tr_idx, va_idx, prep, X_tr, X_va in fold_glob_prep:
            mod = cls(**hp).fit(X_tr, y_disc_r[tr_idx], feature_names=prep.output_feature_names)
            oof_s[va_idx] = mod.predict_score(X_va)
            oof_er[va_idx] = mod.predict_expected_r(X_va)
            if is_exact_prob and hasattr(mod, "predict_proba"):
                oof_p[va_idx] = mod.predict_proba(X_va)  # type: ignore[attr-defined]
            losses.append(mod.cv_loss(y_disc_r[va_idx], X_va))
            weights_f.append(float(len(va_idx)))
        mean_loss = float(np.average(losses, weights=weights_f)) if weights_f else float("inf")
        hp_log.append({"scope": "global", "params": dict(hp), "cv_loss": round(mean_loss, 6)})
        if mean_loss < best_glob_loss - 1e-12:
            best_glob_loss = mean_loss
            best_glob_hp = dict(hp)
            best_glob_oof_s = oof_s
            best_glob_oof_er = oof_er
            best_glob_oof_p = oof_p

    # Refit final frozen GLOBAL model on full Discovery
    glob_prep_full = WhiteBoxPreprocessor().fit(X_disc_raw, feature_names=feat_names)
    Xg_full = glob_prep_full.transform(X_disc_raw)
    glob_mod_full = cls(**best_glob_hp).fit(Xg_full, y_disc_r, feature_names=glob_prep_full.output_feature_names)

    oof_s_final = best_glob_oof_s.copy()
    oof_er_final = best_glob_oof_er.copy()
    oof_p_final = best_glob_oof_p.copy()

    ac_params: Dict[str, Dict[str, Any]] = {}
    ac_preps_full: Dict[str, WhiteBoxPreprocessor] = {}
    ac_mods_full: Dict[str, BaseWhiteBoxModel] = {}
    ac_shrink_w: Dict[str, float] = {}
    ac_counts: Dict[str, int] = {}

    # 2. Asset-class-specific models + empirical-Bayes shrinkage
    if pooling_mode == "pooled_by_asset_class":
        present_acs = sorted({str(a) for a in ac_arr})
        for ac in present_acs:
            ac_mask_all = ac_arr == ac
            n_ac_all = int(np.sum(ac_mask_all))
            ac_counts[ac] = n_ac_all
            w_full = _shrinkage_weight(n_ac_all, threshold=1500, prior_strength=1200.0, min_n=min_ac_train_for_specific)
            if w_full <= 0.0:
                ac_shrink_w[ac] = 0.0
                continue

            # Precompute fold-local AC splits
            ac_fold_data = []
            for fname, tr_idx, va_idx in folds:
                tr_ac = tr_idx[ac_arr[tr_idx] == ac]
                va_ac = va_idx[ac_arr[va_idx] == ac]
                if len(tr_ac) < min_ac_train_for_specific or len(va_ac) == 0:
                    continue
                prep_a = WhiteBoxPreprocessor().fit(X_disc_raw[tr_ac], feature_names=feat_names)
                X_tr_a = prep_a.transform(X_disc_raw[tr_ac])
                X_va_a = prep_a.transform(X_disc_raw[va_ac])
                w_fold = _shrinkage_weight(len(tr_ac), threshold=1500, prior_strength=1200.0, min_n=min_ac_train_for_specific)
                ac_fold_data.append((fname, tr_ac, va_ac, prep_a, X_tr_a, X_va_a, w_fold))

            if not ac_fold_data:
                ac_shrink_w[ac] = 0.0
                continue

            best_ac_hp = dict(best_glob_hp)
            best_ac_loss = float("inf")
            best_ac_updates: List[Tuple[np.ndarray, float, np.ndarray, np.ndarray, np.ndarray]] = []

            for hp in cls.hyperparam_grid:
                losses_a: List[float] = []
                wt_a: List[float] = []
                updates: List[Tuple[np.ndarray, float, np.ndarray, np.ndarray, np.ndarray]] = []
                for _, tr_ac, va_ac, prep_a, X_tr_a, X_va_a, w_fold in ac_fold_data:
                    mod_a = cls(**hp).fit(X_tr_a, y_disc_r[tr_ac], feature_names=prep_a.output_feature_names)
                    sa = mod_a.predict_score(X_va_a)
                    era = mod_a.predict_expected_r(X_va_a)
                    pa = mod_a.predict_proba(X_va_a) if (is_exact_prob and hasattr(mod_a, "predict_proba")) else np.zeros(len(va_ac))  # type: ignore[attr-defined]
                    losses_a.append(mod_a.cv_loss(y_disc_r[va_ac], X_va_a))
                    wt_a.append(float(len(va_ac)))
                    updates.append((va_ac, w_fold, sa, era, pa))
                ml = float(np.average(losses_a, weights=wt_a)) if wt_a else float("inf")
                hp_log.append({"scope": f"ac:{ac}", "params": dict(hp), "cv_loss": round(ml, 6)})
                if ml < best_ac_loss - 1e-12:
                    best_ac_loss = ml
                    best_ac_hp = dict(hp)
                    best_ac_updates = updates

            # Blend AC OOF with Global OOF using fold-local shrinkage weight
            for va_ac, w_fold, sa, era, pa in best_ac_updates:
                oof_s_final[va_ac] = w_fold * sa + (1.0 - w_fold) * best_glob_oof_s[va_ac]
                oof_er_final[va_ac] = w_fold * era + (1.0 - w_fold) * best_glob_oof_er[va_ac]
                if is_exact_prob:
                    oof_p_final[va_ac] = w_fold * pa + (1.0 - w_fold) * best_glob_oof_p[va_ac]

            # Refit frozen AC model on full Discovery AC rows
            ac_idx_all = np.flatnonzero(ac_mask_all)
            prep_ac_full = WhiteBoxPreprocessor().fit(X_disc_raw[ac_idx_all], feature_names=feat_names)
            Xa_full = prep_ac_full.transform(X_disc_raw[ac_idx_all])
            mod_ac_full = cls(**best_ac_hp).fit(Xa_full, y_disc_r[ac_idx_all], feature_names=prep_ac_full.output_feature_names)

            ac_params[ac] = best_ac_hp
            ac_preps_full[ac] = prep_ac_full
            ac_mods_full[ac] = mod_ac_full
            ac_shrink_w[ac] = w_full

    # Fit 1D Platt calibration strictly on Discovery OOF scores for non-logistic models
    platt_a = 0.0
    platt_b = 0.0
    if not is_exact_prob:
        y_bin_disc = (y_disc_r > 0.0).astype(np.float64)
        platt_a, platt_b = _fit_platt_1d(oof_s_final, y_bin_disc)
        oof_p_final = expit(np.clip(platt_a * oof_s_final + platt_b, -30.0, 30.0))

    return FittedMetaBundle(
        model_id=model_id,
        pooling_mode=pooling_mode,
        feature_names=feat_names,
        global_params=best_glob_hp,
        global_preprocessor=glob_prep_full,
        global_model=glob_mod_full,
        ac_params=ac_params,
        ac_preprocessors=ac_preps_full,
        ac_models=ac_mods_full,
        ac_shrinkage_weights=ac_shrink_w,
        ac_disc_counts=ac_counts,
        platt_a=platt_a,
        platt_b=platt_b,
        is_exact_prob=is_exact_prob,
        oof_scores=oof_s_final,
        oof_expected_r=oof_er_final,
        oof_proba=oof_p_final,
        cv_metrics_by_hp=hp_log,
    )


# ---------------------------------------------------------------------------
# 5. Risk-Conserved Sizing Policies (Calibrated Strictly on Discovery OOF)
# ---------------------------------------------------------------------------
@dataclass
class SizingPolicy:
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
            norm = float(self.params["norm_factor"])
            z = (s - mu) / sd
            m_raw = np.clip(1.0 + k * z, 0.40, 1.60)
            return m_raw / norm
        if self.policy_id == "VETO_15_RENORM":
            thr = float(self.params["q_threshold"])
            scale = float(self.params["renorm_scale"])
            return np.where(s >= thr, scale, 0.0)
        if self.policy_id == "VETO_25_UNSCALED":
            thr = float(self.params["q_threshold"])
            return np.where(s >= thr, 1.0, 0.0)
        raise ValueError(f"Unknown policy_id: {self.policy_id}")

    def to_dict(self) -> Dict[str, Any]:
        return {"policy_id": self.policy_id, **{k: (round(float(v), 6) if isinstance(v, (int, float)) else v) for k, v in self.params.items()}}


def calibrate_sizing_policy(
    policy_id: str,
    s_disc_oof: np.ndarray,
    y_disc_r: np.ndarray,
) -> SizingPolicy:
    s = np.asarray(s_disc_oof, dtype=np.float64)
    y = np.asarray(y_disc_r, dtype=np.float64)
    if len(s) == 0:
        raise ValueError("Cannot calibrate sizing policy on empty Discovery OOF scores")

    if policy_id == "SIZE_CONT":
        mu = float(np.mean(s))
        sd = float(np.std(s, ddof=0))
        sd_safe = sd if sd >= 1e-8 else 1.0
        z = (s - mu) / sd_safe

        best_k = 0.20
        best_norm = 1.0
        best_obj = -1e18
        for k in (0.20, 0.35, 0.50):
            m_raw = np.clip(1.0 + k * z, 0.40, 1.60)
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
        return SizingPolicy(
            policy_id="SIZE_CONT",
            params={
                "mu_disc": mu,
                "sd_disc": sd_safe,
                "gain_k": best_k,
                "clip_lo": 0.40,
                "clip_hi": 1.60,
                "norm_factor": best_norm,
                "disc_oof_sharpe_per_trade": best_obj,
            },
        )

    if policy_id == "VETO_15_RENORM":
        q15 = float(np.percentile(s, 15.0))
        kept = s >= q15
        kept_frac = float(np.mean(kept))
        if kept_frac <= 0.05:
            # Degenerate constant scores fallback -> keep all
            q15 = float(np.min(s)) - 1.0
            kept = np.ones(len(s), dtype=bool)
            kept_frac = 1.0
        scale = 1.0 / kept_frac
        return SizingPolicy(
            policy_id="VETO_15_RENORM",
            params={
                "quantile": 0.15,
                "q_threshold": q15,
                "disc_kept_frac": kept_frac,
                "renorm_scale": scale,
            },
        )

    if policy_id == "VETO_25_UNSCALED":
        q25 = float(np.percentile(s, 25.0))
        kept = s >= q25
        kept_frac = float(np.mean(kept))
        if kept_frac <= 0.05:
            q25 = float(np.min(s)) - 1.0
            kept_frac = 1.0
        return SizingPolicy(
            policy_id="VETO_25_UNSCALED",
            params={
                "quantile": 0.25,
                "q_threshold": q25,
                "disc_kept_frac": kept_frac,
            },
        )

    raise ValueError(f"Unknown policy_id: {policy_id}")


# ---------------------------------------------------------------------------
# 6. Pure-NumPy ML Diagnostics & Statistical Inference
# ---------------------------------------------------------------------------
def roc_auc_score_np(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y = (np.asarray(y_true, dtype=np.float64) > 0.0).astype(np.int8)
    s = np.asarray(y_score, dtype=np.float64)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return 0.5
    ranks = rankdata(s, method="average")
    sum_pos_ranks = float(np.sum(ranks[y == 1]))
    auc = (sum_pos_ranks - n_pos * (n_pos + 1.0) * 0.5) / float(n_pos * n_neg)
    return float(np.clip(auc, 0.0, 1.0))


def pr_auc_score_np(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Average-precision PR-AUC handling tied scores cleanly."""
    y = (np.asarray(y_true, dtype=np.float64) > 0.0).astype(np.int8)
    s = np.asarray(y_score, dtype=np.float64)
    n_pos = int(np.sum(y == 1))
    if n_pos == 0 or len(y) == 0:
        return 0.0
    order = np.argsort(-s, kind="mergesort")
    y_sorted = y[order]
    s_sorted = s[order]
    distinct = np.flatnonzero(np.diff(s_sorted) != 0)
    thr_idx = np.concatenate((distinct, np.array([len(y_sorted) - 1], dtype=np.int64)))

    tps = np.cumsum(y_sorted)[thr_idx].astype(np.float64)
    fps = (thr_idx + 1).astype(np.float64) - tps
    prec = tps / np.maximum(tps + fps, 1e-12)
    rec = tps / float(n_pos)
    rec_prev = np.concatenate(([0.0], rec[:-1]))
    return float(np.clip(np.sum((rec - rec_prev) * prec), 0.0, 1.0))


def brier_score_np(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    y = (np.asarray(y_true, dtype=np.float64) > 0.0).astype(np.float64)
    p = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    if len(y) == 0:
        return 0.0
    return float(np.mean((p - y) ** 2))


def calibration_table_5bin(y_true: np.ndarray, y_prob: np.ndarray) -> Dict[str, Any]:
    y = (np.asarray(y_true, dtype=np.float64) > 0.0).astype(np.float64)
    p = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    n = len(y)
    if n == 0:
        return {"ece_5bin": 0.0, "bins": []}
    ranks = rankdata(p, method="ordinal")
    edges = np.linspace(0, n, 6, dtype=np.int64)
    bins_out: List[Dict[str, Any]] = []
    ece = 0.0
    for b in range(5):
        lo = int(edges[b])
        hi = int(edges[b + 1])
        mask = (ranks > lo) & (ranks <= hi)
        nb = int(np.sum(mask))
        if nb == 0:
            continue
        mp = float(np.mean(p[mask]))
        ew = float(np.mean(y[mask]))
        gap = ew - mp
        ece += (nb / float(n)) * abs(gap)
        bins_out.append({
            "bin": b + 1,
            "n": nb,
            "mean_pred_p": round(mp, 4),
            "emp_win_rate": round(ew, 4),
            "gap": round(gap, 4),
            "brier_bin": round(float(np.mean((p[mask] - y[mask]) ** 2)), 5),
        })
    return {"ece_5bin": round(ece, 5), "bins": bins_out}


def confusion_matrix_veto(y_r: np.ndarray, kept_mask: np.ndarray) -> Dict[str, Any]:
    y = np.asarray(y_r, dtype=np.float64)
    keep = np.asarray(kept_mask, dtype=bool)
    veto = ~keep
    win = y > 0.0
    loss = ~win
    n = len(y)
    tp = int(np.sum(keep & win))
    fp = int(np.sum(keep & loss))
    fn = int(np.sum(veto & win))
    tn = int(np.sum(veto & loss))
    tot_loss = tn + fp
    tot_win = tp + fn
    return {
        "n_total": int(n),
        "n_kept": int(tp + fp),
        "n_vetoed": int(tn + fn),
        "veto_rate_pct": round((100.0 * (tn + fn) / n) if n > 0 else 0.0, 2),
        "tp_kept_win": tp,
        "fp_kept_loss": fp,
        "fn_vetoed_win": fn,
        "tn_vetoed_loss": tn,
        "kept_mean_r": round(float(np.mean(y[keep])) if bool(np.any(keep)) else 0.0, 5),
        "vetoed_mean_r": round(float(np.mean(y[veto])) if bool(np.any(veto)) else 0.0, 5),
        "loss_recall_of_veto_pct": round((100.0 * tn / tot_loss) if tot_loss > 0 else 0.0, 2),
        "win_retention_pct": round((100.0 * tp / tot_win) if tot_win > 0 else 0.0, 2),
    }


def spearman_ic_np(y_r: np.ndarray, y_score: np.ndarray) -> Tuple[float, float]:
    y = np.asarray(y_r, dtype=np.float64)
    s = np.asarray(y_score, dtype=np.float64)
    if len(y) < 3 or float(np.std(s)) < 1e-12 or float(np.std(y)) < 1e-12:
        return 0.0, 1.0
    res = spearmanr(s, y)
    rho = float(res.statistic) if np.isfinite(res.statistic) else 0.0
    pval = float(res.pvalue) if np.isfinite(res.pvalue) else 1.0
    return rho, pval


def decile_lift_table(y_r: np.ndarray, y_score: np.ndarray) -> Dict[str, Any]:
    y = np.asarray(y_r, dtype=np.float64)
    s = np.asarray(y_score, dtype=np.float64)
    n = len(y)
    if n < 10:
        return {"d1_mean_r": 0.0, "d10_mean_r": 0.0, "d10_minus_d1_r": 0.0, "deciles": []}
    ranks = rankdata(s, method="ordinal")
    edges = np.linspace(0, n, 11, dtype=np.int64)
    rows: List[Dict[str, Any]] = []
    d_means: List[float] = []
    for d_idx in range(10):
        lo = int(edges[d_idx])
        hi = int(edges[d_idx + 1])
        mask = (ranks > lo) & (ranks <= hi)
        if not bool(np.any(mask)):
            continue
        mr = float(np.mean(y[mask]))
        d_means.append(mr)
        rows.append({
            "decile": f"D{d_idx + 1}",
            "n": int(np.sum(mask)),
            "mean_score": round(float(np.mean(s[mask])), 5),
            "mean_r": round(mr, 5),
            "win_rate_pct": round(float(np.mean(y[mask] > 0.0) * 100.0), 2),
        })
    d1 = d_means[0] if d_means else 0.0
    d10 = d_means[-1] if d_means else 0.0
    mono_rho, _ = spearman_ic_np(np.asarray(d_means, dtype=np.float64), np.arange(len(d_means), dtype=np.float64))
    return {
        "d1_mean_r": round(d1, 5),
        "d10_mean_r": round(d10, 5),
        "d10_minus_d1_r": round(d10 - d1, 5),
        "decile_monotonic_spearman": round(mono_rho, 4),
        "deciles": rows,
    }


def _stationary_bootstrap_indices(
    t_len: int,
    n_boot: int,
    mean_block_len: float,
    rng: np.random.Generator,
    era_ids: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Politis-Romano (1994) stationary bootstrap index matrix `(n_boot, t_len)`.
    If `era_ids` is provided, geometric continuation wraps within each era block
    instead of bridging across discontinuous eras.
    """
    p_restart = 1.0 / max(float(mean_block_len), 1.0)
    idx_mat = np.empty((n_boot, t_len), dtype=np.int64)
    if t_len == 0:
        return idx_mat

    # Precompute next-index map that wraps cleanly within each era segment
    next_idx = np.arange(t_len, dtype=np.int64) + 1
    if era_ids is not None and len(era_ids) == t_len:
        ea = np.asarray(era_ids)
        seg_start = 0
        for i in range(t_len):
            is_end = (i == t_len - 1) or (ea[i + 1] != ea[i])
            if is_end:
                next_idx[i] = seg_start
                seg_start = i + 1
    else:
        next_idx[-1] = 0

    starts = rng.integers(0, t_len, size=(n_boot, t_len))
    restarts = rng.random(size=(n_boot, t_len)) < p_restart
    idx_mat[:, 0] = starts[:, 0]
    for t in range(1, t_len):
        cont = next_idx[idx_mat[:, t - 1]]
        idx_mat[:, t] = np.where(restarts[:, t], starts[:, t], cont)
    return idx_mat


def _weekly_series_metrics(r_mat: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized `(exp_w, sharpe_w, calmar_w)` along axis=1 for `(B, T)` weekly R."""
    mean_w = np.mean(r_mat, axis=1)
    sd_w = np.std(r_mat, axis=1, ddof=1) if r_mat.shape[1] >= 2 else np.ones(r_mat.shape[0])
    sharpe_w = np.where(sd_w > 1e-12, mean_w / np.maximum(sd_w, 1e-12), 0.0)
    cum = np.cumsum(r_mat, axis=1)
    peaks = np.maximum.accumulate(np.concatenate((np.zeros((r_mat.shape[0], 1)), cum), axis=1), axis=1)[:, 1:]
    max_dd = np.max(peaks - cum, axis=1)
    tot_r = cum[:, -1]
    calmar_w = np.where(max_dd > 1e-9, tot_r / np.maximum(max_dd, 1e-9), np.where(tot_r > 0.0, 99.99, 0.0))
    return mean_w, sharpe_w, calmar_w


def stationary_weekly_block_bootstrap(
    weekly_r_cand: np.ndarray,
    weekly_r_base: np.ndarray,
    *,
    era_ids: Optional[np.ndarray] = None,
    n_boot: int = 2000,
    mean_block_len: float = 4.0,
    seed: int = 42,
    boot_indices: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """
    Paired Politis-Romano stationary block bootstrap (2,000 paths by default)
    comparing Holdout weekly R series of candidate vs M0 baseline.
    """
    rc = np.asarray(weekly_r_cand, dtype=np.float64)
    rb = np.asarray(weekly_r_base, dtype=np.float64)
    t_len = len(rb)
    if t_len == 0 or len(rc) != t_len:
        return {"t_weeks": 0, "n_boot": 0}

    obs_mc, obs_sc, obs_cc = _weekly_series_metrics(rc.reshape(1, -1))
    obs_mb, obs_sb, obs_cb = _weekly_series_metrics(rb.reshape(1, -1))
    d_exp_obs = float(obs_mc[0] - obs_mb[0])
    d_sh_obs = float(obs_sc[0] - obs_sb[0])
    d_cal_obs = float(obs_cc[0] - obs_cb[0])

    if boot_indices is None:
        rng = np.random.default_rng(seed)
        boot_indices = _stationary_bootstrap_indices(t_len, n_boot, mean_block_len, rng, era_ids=era_ids)

    rc_b = rc[boot_indices]
    rb_b = rb[boot_indices]
    mc, sc, cc = _weekly_series_metrics(rc_b)
    mb, sb, cb = _weekly_series_metrics(rb_b)

    d_exp = mc - mb
    d_sh = sc - sb
    d_cal = cc - cb

    def _ci_block(obs: float, arr: np.ndarray) -> Dict[str, float]:
        lo, hi = np.percentile(arr, [2.5, 97.5])
        p_one = float(np.mean(arr <= 0.0))
        return {
            "obs": round(obs, 5),
            "ci95_lo": round(float(lo), 5),
            "ci95_hi": round(float(hi), 5),
            "p_one_sided_le_0": round(p_one, 5),
        }

    return {
        "t_weeks": int(t_len),
        "n_boot": int(boot_indices.shape[0]),
        "mean_block_len_weeks": float(mean_block_len),
        "d_exp_weekly_r": _ci_block(d_exp_obs, d_exp),
        "d_sharpe_weekly": _ci_block(d_sh_obs, d_sh),
        "d_calmar_weekly": _ci_block(d_cal_obs, d_cal),
    }


def whites_reality_check_p(
    weekly_r_candidates: Mapping[str, np.ndarray],
    weekly_r_base: np.ndarray,
    *,
    era_ids: Optional[np.ndarray] = None,
    n_boot: int = 2000,
    mean_block_len: float = 4.0,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    White's (2000) Reality Check controlling for data-snooping across ALL K
    tested `(model, policy)` candidates simultaneously on Holdout weekly R.
    """
    rb = np.asarray(weekly_r_base, dtype=np.float64)
    t_len = len(rb)
    keys = sorted(weekly_r_candidates.keys())
    if t_len == 0 or not keys:
        return {"p_wrc": 1.0, "n_candidates": 0, "t_weeks": 0, "v_obs": 0.0, "best_candidate": ""}

    D = np.vstack([np.asarray(weekly_r_candidates[k], dtype=np.float64) - rb for k in keys])  # (K, T)
    if D.shape[1] != t_len:
        raise ValueError("All candidate weekly R arrays must match baseline length")

    d_bar = np.mean(D, axis=1)  # (K,)
    sqrt_t = math.sqrt(float(t_len))
    v_obs_vec = sqrt_t * d_bar
    best_i = int(np.argmax(v_obs_vec))
    v_obs = float(v_obs_vec[best_i])

    rng = np.random.default_rng(seed)
    idx_mat = _stationary_bootstrap_indices(t_len, n_boot, mean_block_len, rng, era_ids=era_ids)

    # Chunked over B to stay super low RAM (<25 MB)
    v_boot_max = np.full(n_boot, -1e18, dtype=np.float64)
    k_count = D.shape[0]
    chunk = 250
    for b0 in range(0, n_boot, chunk):
        b1 = min(n_boot, b0 + chunk)
        bi = idx_mat[b0:b1]  # (bc, T)
        local_max = np.full(b1 - b0, -1e18, dtype=np.float64)
        for ki in range(k_count):
            dk = D[ki]
            stat_k = sqrt_t * (np.mean(dk[bi], axis=1) - d_bar[ki])
            local_max = np.maximum(local_max, stat_k)
        v_boot_max[b0:b1] = local_max

    p_wrc = float((np.sum(v_boot_max >= v_obs) + 1.0) / (float(n_boot) + 1.0))
    return {
        "p_wrc": round(p_wrc, 6),
        "n_candidates": int(k_count),
        "t_weeks": int(t_len),
        "n_boot": int(n_boot),
        "mean_block_len_weeks": float(mean_block_len),
        "v_obs": round(v_obs, 6),
        "boot_p95": round(float(np.percentile(v_boot_max, 95.0)), 6),
        "best_candidate": str(keys[best_i]),
        "best_mean_weekly_d_r": round(float(d_bar[best_i]), 6),
    }


def evaluate_predictions_diagnostics(
    y_r: np.ndarray,
    scores: np.ndarray,
    expected_r: np.ndarray,
    proba: np.ndarray,
    *,
    is_exact_prob: bool,
    veto_15_mask: Optional[np.ndarray] = None,
    veto_25_mask: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    y = np.asarray(y_r, dtype=np.float64)
    s = np.asarray(scores, dtype=np.float64)
    er = np.asarray(expected_r, dtype=np.float64)
    p = np.asarray(proba, dtype=np.float64)
    n = len(y)
    if n == 0:
        return {"n_trades": 0}
    y_clip = np.clip(y, -2.0, 4.0)
    rho, rho_p = spearman_ic_np(y, s)
    rmse = float(np.sqrt(np.mean((er - y_clip) ** 2)))
    mae = float(np.mean(np.abs(er - y_clip)))
    out: Dict[str, Any] = {
        "n_trades": int(n),
        "win_rate_pct": round(float(np.mean(y > 0.0) * 100.0), 2),
        "mean_r": round(float(np.mean(y)), 5),
        "roc_auc": round(roc_auc_score_np(y, s), 5),
        "pr_auc": round(pr_auc_score_np(y, s), 5),
        "brier": round(brier_score_np(y, p), 5),
        "brier_source": "exact_logistic" if is_exact_prob else "platt_calibrated_from_disc_oof",
        "spearman_ic": round(rho, 5),
        "spearman_p": round(rho_p, 6),
        "rmse_clipped_r": round(rmse, 5),
        "mae_clipped_r": round(mae, 5),
        "decile_lift": decile_lift_table(y, s),
        "calibration_5bin": calibration_table_5bin(y, p),
    }
    if veto_15_mask is not None:
        out["veto_15_confusion"] = confusion_matrix_veto(y, veto_15_mask)
    if veto_25_mask is not None:
        out["veto_25_confusion"] = confusion_matrix_veto(y, veto_25_mask)
    return out
