#!/usr/bin/env python3
"""
v5.2 Payoff-Engineered Multi-Asset Portfolio & Prop-Challenge Evaluator
(`scripts/simulate_v52_payoff_portfolio.py`)
=======================================================================
Evaluates all 10 static payoff architectures (`ARCH_00_BASELINE` through
`ARCH_09_LIMIT_RETRACE_2T`) plus 2 strictly Discovery-only routed portfolios
(`ARCH_AC_ROUTED` and `ARCH_STRAT_ROUTED`) across `1x` and `stress13x` passes,
continuous `realized_r` vs `0.01`-lot quantized `lot_quantized_r`, and both
`v52_nonov_shield24_ccy4` and `v52_all_shield24_ccy4` risk overlays.

Reuses `scripts/simulate_v51_deployed_portfolio.py` verbatim for causal
portfolio sweeps (`simulate_portfolio_sweep`), R-curve metrics
(`compute_r_curve_metrics`), discontinuous era spans
(`load_era_spans_json`, `compute_span_years_for_symbols`), and rolling 5-day
prop challenges (`simulate_rolling_prop_challenges`).

Operates under <300MB RAM locally via batch-filtered PyArrow streaming by
`(pass_type, arch_id)`. Strictly ZERO bare `$` characters anywhere in
exported JSON or Markdown reports (written as `USD 75`, `USD 225`, `USD 100k`).

Usage (PowerShell 5.1, OPENBLAS_NUM_THREADS=1):
  .venv\\Scripts\\python.exe -u scripts/simulate_v52_payoff_portfolio.py --self-test
  .venv\\Scripts\\python.exe -u scripts/simulate_v52_payoff_portfolio.py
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
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts import simulate_v51_deployed_portfolio as sim_mod  # noqa: E402

# ---------------------------------------------------------------------------
# Paths, Constants, and Schema Definitions
# ---------------------------------------------------------------------------
V52_DIR: Path = ROOT_DIR / "v5.2"
PAYOFF_RESULTS_DIR: Path = V52_DIR / "payoff_results"
DEFAULT_INPUT_PARQUET: Path = PAYOFF_RESULTS_DIR / "v52_payoff_10yr_trades.parquet"
DEFAULT_ERA_SPANS_JSON: Path = PAYOFF_RESULTS_DIR / "v52_payoff_era_spans.json"
DEFAULT_OUT_JSON: Path = PAYOFF_RESULTS_DIR / "V52_PAYOFF_ENGINEERING_REPORT.json"
DEFAULT_OUT_MD: Path = V52_DIR / "V5_2_PAYOFF_ENGINEERING_REPORT.md"

STATIC_ARCH_IDS: Tuple[str, ...] = (
    "ARCH_00_BASELINE",
    "ARCH_01_SPLIT_50_50_BE",
    "ARCH_02_SPLIT_50_50_TRAIL_EXT",
    "ARCH_03_LADDER_3T_40_35_25",
    "ARCH_04_PROP_SMOOTH_60_40",
    "ARCH_05_FAT_TAIL_25_75_AUTOTRAIL",
    "ARCH_06_ASYM_LEFT_TAIL_CUT",
    "ARCH_07_FREEROLL_PYRAMID",
    "ARCH_08_PROGRESSIVE_R_RATCHET",
    "ARCH_09_LIMIT_RETRACE_2T",
)
ROUTED_ARCH_IDS: Tuple[str, ...] = (
    "ARCH_AC_ROUTED",
    "ARCH_STRAT_ROUTED",
)
ALL_ARCH_IDS: Tuple[str, ...] = STATIC_ARCH_IDS + ROUTED_ARCH_IDS

REQUIRED_COLUMNS: Tuple[str, ...] = (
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

ASSET_CLASS_CANON_MAP: Dict[str, str] = {
    "forex": "forex",
    "fx": "forex",
    "metal": "metals",
    "metals": "metals",
    "index": "indices",
    "indices": "indices",
    "stock": "stocks",
    "stocks": "stocks",
}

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

PAYOFF_ASSET_CLASS_ORDER: Tuple[str, ...] = ("forex", "metals", "indices", "all")
ROUTED_AC_ORDER: Tuple[str, ...] = ("forex", "metals", "indices")

PROFILE_IDS: Tuple[str, ...] = (
    "v52_nonov_shield24_ccy4",
    "v52_all_shield24_ccy4",
)

RISK_SCALES: Tuple[Tuple[str, float, str], ...] = (
    ("scale_1x_025pct", 3.0, "1x (0.25%/R, USD 75 on USD 30k)"),
    ("scale_3x_075pct", 1.0, "3x (0.75%/R, USD 225 on USD 30k)"),
)

MIN_AC_DISC_TRADES: int = 20
MIN_STRAT_DISC_TRADES: int = 20
MIN_STRAT_LIFT_MULT: float = 1.10


# ---------------------------------------------------------------------------
# Process Memory & Atomic Zero-Dollar IO Helpers
# ---------------------------------------------------------------------------
def _process_memory_mb() -> Tuple[float, float]:
    """Returns `(current_rss_mb, peak_rss_mb)` via Windows K32GetProcessMemoryInfo or POSIX rusage."""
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
            h_proc = k32.GetCurrentProcess()
            if k32.K32GetProcessMemoryInfo(h_proc, ctypes.byref(pmc), pmc.cb):
                cur_mb = float(pmc.WorkingSetSize) / (1024.0 * 1024.0)
                peak_mb = float(pmc.PeakWorkingSetSize) / (1024.0 * 1024.0)
                return cur_mb, peak_mb
        else:
            import resource
            peak_mb = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0
            return peak_mb, peak_mb
    except Exception:
        pass
    return 0.0, 0.0


def _atomic_write_text_zero_dollar(path: Path, text: str) -> None:
    if "$" in text:
        raise AssertionError(f"Forbidden '$' character detected before writing {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = path.with_name(f".{path.name}.tmp.{os.getpid()}.{threading.get_ident()}")
    tmp_p.write_text(text, encoding="utf-8")
    os.replace(tmp_p, path)


def _atomic_write_json_zero_dollar(path: Path, payload: Any) -> None:
    clean = sim_mod.sanitize_zero_dollar_obj(payload)
    sim_mod.assert_zero_dollar_tree(clean, path.name)
    raw = json.dumps(clean, indent=2)
    if "$" in raw:
        raise AssertionError(f"Forbidden '$' character detected in JSON payload for {path}")
    _atomic_write_text_zero_dollar(path, raw)


def _canon_ac(raw: str) -> str:
    low = str(raw).strip().lower()
    return ASSET_CLASS_CANON_MAP.get(low, low)


def _v51_ac(raw: str) -> str:
    low = str(raw).strip().lower()
    return ASSET_CLASS_V51_MAP.get(low, low)


# ---------------------------------------------------------------------------
# Streaming Parquet Ingestion & Era Spans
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
    missing = [c for c in REQUIRED_COLUMNS if c not in cols]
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


def load_pass_dataframe(parquet_path: Path, pass_type: str) -> pd.DataFrame:
    """
    Streams `parquet_path` in batches and retains only rows for `pass_type`,
    keeping RAM well below 300MB with compact numeric & categorical dtypes.
    """
    pf = pq.ParquetFile(parquet_path)
    chunks: List[pd.DataFrame] = []
    for batch in pf.iter_batches(batch_size=120_000, columns=list(REQUIRED_COLUMNS)):
        bdf = batch.to_pandas()
        pt_series = bdf["pass_type"].astype(str).str.strip()
        mask = pt_series == pass_type
        if not bool(mask.any()):
            continue
        sub = bdf.loc[mask].copy()
        chunks.append(sub)

    if not chunks:
        return pd.DataFrame(columns=list(REQUIRED_COLUMNS) + ["ac_canon", "ac_v51"])

    df = pd.concat(chunks, ignore_index=True) if len(chunks) > 1 else chunks[0].reset_index(drop=True)
    del chunks

    # Guard against excluded symbols via imported EXCLUDED_SYMBOLS (zero literals)
    syms_upper = df["symbol"].astype(str).str.strip().str.upper()
    excluded_set = {s.upper() for s in sim_mod.EXCLUDED_SYMBOLS}
    bad_syms = set(syms_upper.unique()) & excluded_set
    if bad_syms:
        raise AssertionError(f"Excluded symbol(s) found in parquet: {sorted(bad_syms)}")

    df["arch_id"] = df["arch_id"].astype(str).str.strip()
    df["pass_type"] = df["pass_type"].astype(str).str.strip()
    df["strategy_id"] = df["strategy_id"].astype(str).str.strip()
    df["symbol"] = syms_upper
    df["asset_class"] = df["asset_class"].astype(str).str.strip().str.lower()
    df["ac_canon"] = df["asset_class"].map(lambda x: ASSET_CLASS_CANON_MAP.get(x, x))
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

    for col in ("arch_id", "pass_type", "strategy_id", "symbol", "asset_class", "ac_canon", "ac_v51", "tier", "era"):
        df[col] = df[col].astype("category")

    return df


def _df_to_sweep_records(df: pd.DataFrame) -> List[Dict[str, Any]]:
    """Fast vectorized conversion of a single-architecture DataFrame to sweep dicts."""
    n = len(df)
    if n == 0:
        return []
    sids = df["strategy_id"].astype(str).tolist()
    syms = df["symbol"].astype(str).tolist()
    acs = df["ac_v51"].astype(str).tolist()
    tiers = df["tier"].astype(str).tolist()
    nonovs = df["in_non_overlapping"].astype(int).tolist()
    eras = df["era"].astype(str).tolist()
    holds = df["is_holdout"].astype(int).tolist()
    et_ms = df["entry_time_ms"].astype(int).tolist()
    xt_ms = df["exit_time_ms"].astype(int).tolist()
    dirs = df["direction"].astype(int).tolist()
    pips = df["pips"].astype(float).tolist()
    exits = df["exit_reason"].astype(int).tolist()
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
            "is_holdout": holds[i],
            "entry_time_ms": et_ms[i],
            "exit_time_ms": xt_ms[i],
            "direction": dirs[i],
            "pips": pips[i],
            "exit_reason": exits[i],
            "realized_r": rr[i],
            "lot_quantized_r": lqr[i],
            "pure_sl_r": psr[i],
        }
        for i in range(n)
    ]


# ---------------------------------------------------------------------------
# Raw Payoff Distribution Metrics (Vectorized NumPy)
# ---------------------------------------------------------------------------
def compute_raw_payoff_stats(df: pd.DataFrame) -> Dict[str, Any]:
    n = int(len(df))
    if n == 0:
        return {
            "n_trades": 0,
            "win_rate_pct": 0.0,
            "profit_factor": 0.0,
            "expectancy_r": 0.0,
            "skewness": 0.0,
            "p50_r": 0.0,
            "p75_r": 0.0,
            "p90_r": 0.0,
            "p95_r": 0.0,
            "p99_r": 0.0,
            "full_sl_loss_rate_pct": 0.0,
            "tp1_hit_pct": 0.0,
            "runner_hit_pct": 0.0,
            "mean_mfe_r": 0.0,
            "mean_mae_r": 0.0,
            "mfe_capture_ratio": 0.0,
            "winner_mfe_capture_ratio": 0.0,
        }

    r = df["realized_r"].to_numpy(dtype=np.float64, copy=False)
    pure_sl = df["pure_sl_r"].to_numpy(dtype=np.float64, copy=False)
    mfe = df["mfe_r"].to_numpy(dtype=np.float64, copy=False)
    mae = df["mae_r"].to_numpy(dtype=np.float64, copy=False)
    tp1 = df["tp1_hit"].to_numpy(dtype=np.int8, copy=False)
    runner = df["runner_hit"].to_numpy(dtype=np.int8, copy=False)

    win_mask = r > 0.0
    loss_mask = r < 0.0
    win_rate_pct = float(np.mean(win_mask) * 100.0)
    gp = float(np.sum(r[win_mask]))
    gl = float(np.sum(np.abs(r[loss_mask])))
    pf = (gp / gl) if gl > 1e-9 else (99.99 if gp > 0.0 else 0.0)

    exp_r = float(np.mean(r))
    skew = 0.0
    if n >= 3:
        centered = r - exp_r
        m2 = float(np.mean(centered * centered))
        if m2 > 1e-18:
            m3 = float(np.mean(centered * centered * centered))
            pop_skew = m3 / (m2 ** 1.5)
            skew = float(math.sqrt(n * (n - 1)) / (n - 2) * pop_skew)

    p50, p75, p90, p95, p99 = [float(x) for x in np.percentile(r, [50.0, 75.0, 90.0, 95.0, 99.0])]
    full_sl_rate = float(np.mean(pure_sl <= -0.95) * 100.0)
    tp1_pct = float(np.mean(tp1 > 0) * 100.0)
    runner_pct = float(np.mean(runner > 0) * 100.0)
    mean_mfe = float(np.mean(mfe))
    mean_mae = float(np.mean(mae))
    mfe_cap = (exp_r / mean_mfe) if mean_mfe > 1e-9 else 0.0

    win_mfe_cap = 0.0
    if np.any(win_mask):
        wm = float(np.mean(mfe[win_mask]))
        if wm > 1e-9:
            win_mfe_cap = float(np.mean(r[win_mask])) / wm

    return {
        "n_trades": n,
        "win_rate_pct": round(win_rate_pct, 2),
        "profit_factor": round(pf, 4),
        "expectancy_r": round(exp_r, 5),
        "skewness": round(skew, 4),
        "p50_r": round(p50, 4),
        "p75_r": round(p75, 4),
        "p90_r": round(p90, 4),
        "p95_r": round(p95, 4),
        "p99_r": round(p99, 4),
        "full_sl_loss_rate_pct": round(full_sl_rate, 2),
        "tp1_hit_pct": round(tp1_pct, 2),
        "runner_hit_pct": round(runner_pct, 2),
        "mean_mfe_r": round(mean_mfe, 4),
        "mean_mae_r": round(mean_mae, 4),
        "mfe_capture_ratio": round(mfe_cap, 4),
        "winner_mfe_capture_ratio": round(win_mfe_cap, 4),
    }


def evaluate_raw_distributions(
    arch_frames: Mapping[str, pd.DataFrame],
) -> Dict[str, Dict[str, Dict[str, Any]]]:
    splits_out: Dict[str, Dict[str, Dict[str, Any]]] = {
        "full": {},
        "discovery": {},
        "holdout": {},
    }
    for arch_id in ALL_ARCH_IDS:
        adf = arch_frames.get(arch_id)
        if adf is None:
            adf = pd.DataFrame(columns=list(REQUIRED_COLUMNS) + ["ac_canon", "ac_v51"])
        split_slices = {
            "full": adf,
            "discovery": adf.loc[adf["is_holdout"] == 0],
            "holdout": adf.loc[adf["is_holdout"] == 1],
        }
        for s_name, sdf in split_slices.items():
            ac_map: Dict[str, Any] = {}
            for ac in PAYOFF_ASSET_CLASS_ORDER:
                sub = sdf if ac == "all" else sdf.loc[sdf["ac_canon"] == ac]
                ac_map[ac] = compute_raw_payoff_stats(sub)
            splits_out[s_name][arch_id] = ac_map
    return splits_out


# ---------------------------------------------------------------------------
# Strictly Discovery-Only Routing (`ARCH_AC_ROUTED` & `ARCH_STRAT_ROUTED`)
# ---------------------------------------------------------------------------
def _compute_raw_series_score(df_sub: pd.DataFrame, years: float) -> Dict[str, Any]:
    n = int(len(df_sub))
    if n == 0:
        return {
            "n_trades": 0,
            "exp_r": 0.0,
            "sharpe": 0.0,
            "total_r": 0.0,
            "max_dd_r": 0.0,
            "calmar_r": 0.0,
            "pf_r": 0.0,
        }
    ordered = df_sub.sort_values(["era", "exit_time_ms", "entry_time_ms", "strategy_id", "symbol"], kind="mergesort")
    r = ordered["realized_r"].to_numpy(dtype=np.float64, copy=False)
    total_r = float(np.sum(r))
    exp_r = total_r / float(n)
    sharpe = 0.0
    if n >= 2:
        sd = float(np.std(r, ddof=1))
        if sd > 1e-9:
            sharpe = exp_r / sd
    cum = np.cumsum(r)
    peaks = np.maximum.accumulate(np.concatenate(([0.0], cum)))[1:]
    max_dd_r = float(np.max(peaks - cum))
    eff_y = max(float(years), 1.0 / 365.25)
    ann_r = total_r / eff_y
    calmar_r = (ann_r / max_dd_r) if max_dd_r > 1e-9 else (min(99.99, ann_r) if ann_r > 0.0 else 0.0)
    gp = float(np.sum(r[r > 0.0]))
    gl = float(np.sum(np.abs(r[r < 0.0])))
    pf_r = (gp / gl) if gl > 1e-9 else (99.99 if gp > 0.0 else 0.0)
    return {
        "n_trades": n,
        "exp_r": exp_r,
        "sharpe": sharpe,
        "total_r": total_r,
        "max_dd_r": max_dd_r,
        "calmar_r": calmar_r,
        "pf_r": pf_r,
    }


def select_discovery_routing_maps(
    disc_1x_df: pd.DataFrame,
    era_spans: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    """
    Strictly Discovery-only routing selector: receives ONLY `is_holdout == 0` rows
    from `pass_type == "1x"` so holdout weeks 101..200 can NEVER influence choices.
    """
    if len(disc_1x_df) == 0:
        raise ValueError("Cannot perform Discovery routing on empty Discovery 1x dataframe.")
    if not bool((disc_1x_df["is_holdout"] == 0).all()):
        raise AssertionError("Holdout leakage guard violated: is_holdout != 0 passed to router!")
    if not bool((disc_1x_df["pass_type"].astype(str) == "1x").all()):
        raise AssertionError("Pass guard violated: non-1x pass passed to Discovery router!")

    caps = dict(sim_mod.DEFAULT_ASSET_CLASS_CAPS)

    # 1. ARCH_AC_ROUTED (per asset_class: forex, metals, indices)
    ac_selected: Dict[str, str] = {}
    ac_candidates: Dict[str, List[Dict[str, Any]]] = {}

    present_ac = sorted({str(x) for x in disc_1x_df["ac_canon"].unique()})
    ac_list = list(ROUTED_AC_ORDER) + [a for a in present_ac if a not in ROUTED_AC_ORDER]

    for ac in ac_list:
        ac_df = disc_1x_df.loc[disc_1x_df["ac_canon"] == ac]
        if len(ac_df) == 0:
            ac_selected[ac] = "ARCH_00_BASELINE"
            ac_candidates[ac] = []
            continue

        v51_ac_name = _v51_ac(ac)
        use_nonov = int((ac_df["in_non_overlapping"] == 1).sum()) >= MIN_AC_DISC_TRADES
        subset_mode = "non_overlapping" if use_nonov else "all"
        cfg_ac = sim_mod.PortfolioExperimentConfig(
            exp_id=f"disc_ac_select_{ac}",
            description=f"Discovery AC selection for {ac}",
            pass_type="1x",
            asset_classes=(v51_ac_name,),
            subset=subset_mode,
            concurrency_cap=24,
            symbol_max_concurrent=2,
            post_sl_symbol_cooldown_minutes=30,
            friday_cutoff_hour_utc=19,
            currency_net_cap=4,
            currency_gross_cap=6,
            asset_class_caps=dict(caps),
        )

        # Evaluate ARCH_00..ARCH_09 strictly on Discovery trades
        base_arch = "ARCH_00_BASELINE"
        cand_rows: List[Dict[str, Any]] = []
        by_arch: Dict[str, Dict[str, Any]] = {}

        for arch_idx, aid in enumerate(STATIC_ARCH_IDS):
            adf = ac_df.loc[ac_df["arch_id"].astype(str) == aid]
            if len(adf) == 0:
                continue
            recs = _df_to_sweep_records(adf)
            cands = sim_mod._filter_candidates_for_config(recs, cfg_ac)
            syms = sorted({str(t["symbol"]).upper() for t in cands}) or sorted({str(x) for x in adf["symbol"].unique()})
            span = sim_mod.compute_span_years_for_symbols(syms, era_spans, cands if cands else recs)
            disc_years = max(float(span["discovery_years"]), 1.0 / 365.25)

            sim = sim_mod.simulate_portfolio_sweep(cands, cfg_ac, span_info=span)
            pf_m = sim_mod.compute_r_curve_metrics(sim["admitted"], disc_years, lot_divisor=3.0)
            raw_m = _compute_raw_series_score(adf, disc_years)

            row = {
                "arch_idx": arch_idx,
                "arch_id": aid,
                "raw_n_disc": raw_m["n_trades"],
                "pf_n_disc": int(pf_m["trades"]),
                "pf_exp_r": float(pf_m["exp_r"]),
                "pf_sharpe": float(pf_m["sharpe"]),
                "pf_calmar_r": float(pf_m["calmar_r"]),
                "pf_comp_calmar": float(pf_m["compounded_calmar"]),
                "pf_total_r": float(pf_m["total_r"]),
                "pf_max_dd_r": float(pf_m["max_dd_r"]),
                "pf_profit_factor": float(pf_m["profit_factor_r"]),
                "raw_exp_r": float(raw_m["exp_r"]),
                "raw_sharpe": float(raw_m["sharpe"]),
                "raw_calmar_r": float(raw_m["calmar_r"]),
            }
            by_arch[aid] = row
            cand_rows.append(row)

        base_row = by_arch.get(base_arch)
        if base_row is None:
            ac_selected[ac] = base_arch
            ac_candidates[ac] = cand_rows
            continue

        best_arch = base_arch
        best_score = -1e9
        best_tie: Tuple[float, float, float, int] = (-1e9, -1e9, -1e9, -999)

        base_calmar = max(float(base_row["pf_calmar_r"]), 1e-6)
        base_sharpe = max(float(base_row["pf_sharpe"]), 1e-6)
        base_exp = max(float(base_row["pf_exp_r"]), 1e-6)

        for row in cand_rows:
            aid = row["arch_id"]
            if aid == base_arch:
                row["eligible"] = True
                row["composite_score"] = 3.0
                continue
            base_pf_sh = float(base_row["pf_sharpe"])
            sharpe_ok = (row["pf_sharpe"] >= base_pf_sh * 0.95) if base_pf_sh > 0.0 else (row["pf_sharpe"] > 0.0)
            eligible = (
                row["pf_n_disc"] >= MIN_AC_DISC_TRADES
                and row["pf_exp_r"] > 0.0
                and row["raw_exp_r"] > 0.0
                and row["pf_profit_factor"] > 1.0
                and row["pf_calmar_r"] > float(base_row["pf_calmar_r"])
                and sharpe_ok
            )
            score = (
                (float(row["pf_calmar_r"]) / base_calmar)
                + (float(row["pf_sharpe"]) / base_sharpe)
                + (float(row["pf_exp_r"]) / base_exp)
            )
            row["eligible"] = bool(eligible)
            row["composite_score"] = round(score, 4)
            if eligible:
                tie = (float(row["pf_calmar_r"]), float(row["pf_sharpe"]), float(row["pf_exp_r"]), -int(row["arch_idx"]))
                if (score > best_score + 1e-12) or (abs(score - best_score) <= 1e-12 and tie > best_tie):
                    best_score = score
                    best_tie = tie
                    best_arch = aid

        cand_rows.sort(key=lambda r: (0 if r["arch_id"] == best_arch else 1, -float(r.get("composite_score", 0.0)), int(r["arch_idx"])))
        ac_selected[ac] = best_arch
        ac_candidates[ac] = cand_rows

    # 2. ARCH_STRAT_ROUTED (per strategy_id with n_disc >= 20 and >= 10% Sharpe/Exp lift)
    strat_selected: Dict[str, str] = {}
    strat_disc_details: Dict[str, Dict[str, Any]] = {}

    all_syms = sorted({str(x) for x in disc_1x_df["symbol"].unique()})
    global_span = sim_mod.compute_span_years_for_symbols(all_syms, era_spans, _df_to_sweep_records(disc_1x_df.loc[disc_1x_df["arch_id"].astype(str) == "ARCH_00_BASELINE"]))
    disc_years_global = max(float(global_span["discovery_years"]), 1.0 / 365.25)

    all_sids = sorted({str(x) for x in disc_1x_df["strategy_id"].unique()})
    for sid in all_sids:
        sdf = disc_1x_df.loc[disc_1x_df["strategy_id"].astype(str) == sid]
        by_arch_s: Dict[str, Dict[str, Any]] = {}
        for arch_idx, aid in enumerate(STATIC_ARCH_IDS):
            adf = sdf.loc[sdf["arch_id"].astype(str) == aid]
            if len(adf) == 0:
                continue
            m = _compute_raw_series_score(adf, disc_years_global)
            m["arch_idx"] = arch_idx
            m["arch_id"] = aid
            by_arch_s[aid] = m

        base_m = by_arch_s.get("ARCH_00_BASELINE")
        if base_m is None:
            strat_selected[sid] = "ARCH_00_BASELINE"
            continue

        chosen = "ARCH_00_BASELINE"
        best_score = -1e9
        best_tie_s: Tuple[float, float, float, int] = (-1e9, -1e9, -1e9, -999)

        b_n = int(base_m["n_trades"])
        b_exp = float(base_m["exp_r"])
        b_sh = float(base_m["sharpe"])

        if b_n >= MIN_STRAT_DISC_TRADES:
            req_exp = (MIN_STRAT_LIFT_MULT * b_exp) if b_exp > 0.0 else 0.05
            req_sh = (MIN_STRAT_LIFT_MULT * b_sh) if b_sh > 0.0 else 0.05
            denom_exp = max(b_exp, 1e-6)
            denom_sh = max(b_sh, 1e-6)

            for aid, m in by_arch_s.items():
                if aid == "ARCH_00_BASELINE":
                    continue
                if (
                    int(m["n_trades"]) >= MIN_STRAT_DISC_TRADES
                    and float(m["exp_r"]) > 0.0
                    and float(m["sharpe"]) > 0.0
                    and float(m["exp_r"]) >= req_exp
                    and float(m["sharpe"]) >= req_sh
                ):
                    score = (float(m["sharpe"]) / denom_sh) + (float(m["exp_r"]) / denom_exp)
                    tie = (float(m["sharpe"]), float(m["exp_r"]), float(m["calmar_r"]), -int(m["arch_idx"]))
                    if (score > best_score + 1e-12) or (abs(score - best_score) <= 1e-12 and tie > best_tie_s):
                        best_score = score
                        best_tie_s = tie
                        chosen = aid

        sel_m = by_arch_s.get(chosen, base_m)
        strat_selected[sid] = chosen
        strat_disc_details[sid] = {
            "strategy_id": sid,
            "symbol": str(sdf["symbol"].iloc[0]),
            "asset_class": str(sdf["ac_canon"].iloc[0]),
            "selected_arch_id": chosen,
            "switched_from_baseline": bool(chosen != "ARCH_00_BASELINE"),
            "n_disc": int(sel_m["n_trades"]),
            "disc_base_exp_r": round(b_exp, 5),
            "disc_sel_exp_r": round(float(sel_m["exp_r"]), 5),
            "disc_base_sharpe": round(b_sh, 4),
            "disc_sel_sharpe": round(float(sel_m["sharpe"]), 4),
        }

    return {
        "ac_route_map": ac_selected,
        "ac_candidates": ac_candidates,
        "strat_route_map": strat_selected,
        "strat_disc_details": strat_disc_details,
    }


def compute_strat_routing_audit(
    df_1x: pd.DataFrame,
    routing_info: Mapping[str, Any],
) -> Dict[str, Any]:
    """
    Logs BOTH Discovery lift AND Quarantined Holdout OOS decay/lift for every
    strategy in `ARCH_STRAT_ROUTED` vs `ARCH_00_BASELINE`.
    """
    strat_map: Mapping[str, str] = routing_info["strat_route_map"]
    disc_details: Mapping[str, Dict[str, Any]] = routing_info["strat_disc_details"]
    rows: List[Dict[str, Any]] = []

    base_1x = df_1x.loc[df_1x["arch_id"].astype(str) == "ARCH_00_BASELINE"]
    routed_1x = apply_routing_map(df_1x, strat_map, key_col="strategy_id")

    def _stats_by_sid(sub_df: pd.DataFrame) -> Dict[str, Tuple[int, float, float]]:
        out: Dict[str, Tuple[int, float, float]] = {}
        for sid, grp in sub_df.groupby("strategy_id", observed=True):
            r = grp["realized_r"].to_numpy(dtype=np.float64, copy=False)
            n = int(len(r))
            exp_r = float(np.mean(r)) if n > 0 else 0.0
            sh = (exp_r / float(np.std(r, ddof=1))) if n >= 2 and float(np.std(r, ddof=1)) > 1e-9 else 0.0
            out[str(sid)] = (n, exp_r, sh)
        return out

    base_disc = _stats_by_sid(base_1x.loc[base_1x["is_holdout"] == 0])
    sel_disc = _stats_by_sid(routed_1x.loc[routed_1x["is_holdout"] == 0])
    base_ho = _stats_by_sid(base_1x.loc[base_1x["is_holdout"] == 1])
    sel_ho = _stats_by_sid(routed_1x.loc[routed_1x["is_holdout"] == 1])

    def _lift_pct(sel_v: float, base_v: float) -> float:
        if abs(base_v) > 1e-9:
            return ((sel_v - base_v) / abs(base_v)) * 100.0
        return 0.0 if abs(sel_v) <= 1e-9 else (100.0 if sel_v > 0 else -100.0)

    switched_disc_lifts: List[float] = []
    switched_ho_lifts: List[float] = []

    for sid in sorted(strat_map.keys()):
        dd = disc_details.get(sid) or {}
        chosen = strat_map[sid]
        switched = bool(chosen != "ARCH_00_BASELINE")

        n_d, b_d_exp, b_d_sh = base_disc.get(sid, (0, 0.0, 0.0))
        _, s_d_exp, s_d_sh = sel_disc.get(sid, (0, 0.0, 0.0))
        n_h, b_h_exp, b_h_sh = base_ho.get(sid, (0, 0.0, 0.0))
        _, s_h_exp, s_h_sh = sel_ho.get(sid, (0, 0.0, 0.0))

        d_exp_lift = _lift_pct(s_d_exp, b_d_exp)
        d_sh_lift = _lift_pct(s_d_sh, b_d_sh)
        h_exp_lift = _lift_pct(s_h_exp, b_h_exp)
        h_sh_lift = _lift_pct(s_h_sh, b_h_sh)
        oos_decay = h_exp_lift - d_exp_lift

        if switched:
            switched_disc_lifts.append(d_exp_lift)
            switched_ho_lifts.append(h_exp_lift)

        rows.append({
            "strategy_id": sid,
            "symbol": dd.get("symbol", ""),
            "asset_class": dd.get("asset_class", ""),
            "selected_arch_id": chosen,
            "switched_from_baseline": switched,
            "n_disc": n_d,
            "disc_base_exp_r": round(b_d_exp, 5),
            "disc_sel_exp_r": round(s_d_exp, 5),
            "disc_exp_lift_pct": round(d_exp_lift, 2),
            "disc_base_sharpe": round(b_d_sh, 4),
            "disc_sel_sharpe": round(s_d_sh, 4),
            "disc_sharpe_lift_pct": round(d_sh_lift, 2),
            "n_holdout": n_h,
            "holdout_base_exp_r": round(b_h_exp, 5),
            "holdout_sel_exp_r": round(s_h_exp, 5),
            "holdout_exp_lift_pct": round(h_exp_lift, 2),
            "holdout_base_sharpe": round(b_h_sh, 4),
            "holdout_sel_sharpe": round(s_h_sh, 4),
            "holdout_sharpe_lift_pct": round(h_sh_lift, 2),
            "oos_lift_minus_disc_lift_pct": round(oos_decay, 2),
        })

    # Fleet-wide raw expectancy lift
    b_d_all = base_1x.loc[base_1x["is_holdout"] == 0, "realized_r"].to_numpy(dtype=np.float64, copy=False)
    s_d_all = routed_1x.loc[routed_1x["is_holdout"] == 0, "realized_r"].to_numpy(dtype=np.float64, copy=False)
    b_h_all = base_1x.loc[base_1x["is_holdout"] == 1, "realized_r"].to_numpy(dtype=np.float64, copy=False)
    s_h_all = routed_1x.loc[routed_1x["is_holdout"] == 1, "realized_r"].to_numpy(dtype=np.float64, copy=False)

    fleet_disc_base = float(np.mean(b_d_all)) if len(b_d_all) else 0.0
    fleet_disc_sel = float(np.mean(s_d_all)) if len(s_d_all) else 0.0
    fleet_ho_base = float(np.mean(b_h_all)) if len(b_h_all) else 0.0
    fleet_ho_sel = float(np.mean(s_h_all)) if len(s_h_all) else 0.0

    fleet_disc_lift = _lift_pct(fleet_disc_sel, fleet_disc_base)
    fleet_ho_lift = _lift_pct(fleet_ho_sel, fleet_ho_base)

    return {
        "min_disc_trades": MIN_STRAT_DISC_TRADES,
        "min_lift_margin_pct": round((MIN_STRAT_LIFT_MULT - 1.0) * 100.0, 1),
        "strategies_total": len(rows),
        "strategies_switched_count": len(switched_disc_lifts),
        "switched_mean_disc_exp_lift_pct": round(float(np.mean(switched_disc_lifts)), 2) if switched_disc_lifts else 0.0,
        "switched_mean_holdout_exp_lift_pct": round(float(np.mean(switched_ho_lifts)), 2) if switched_ho_lifts else 0.0,
        "fleet_raw_disc_exp_lift_pct": round(fleet_disc_lift, 2),
        "fleet_raw_holdout_exp_lift_pct": round(fleet_ho_lift, 2),
        "fleet_oos_retention_vs_disc_diff_pct": round(fleet_ho_lift - fleet_disc_lift, 2),
        "strategy_rows": rows,
    }


def apply_routing_map(
    df_pass: pd.DataFrame,
    route_map: Mapping[str, str],
    *,
    key_col: str,
) -> pd.DataFrame:
    keys = df_pass[key_col].astype(str)
    target_arch = keys.map(lambda k: route_map.get(k, "ARCH_00_BASELINE"))
    mask = df_pass["arch_id"].astype(str) == target_arch
    return df_pass.loc[mask].copy()


# ---------------------------------------------------------------------------
# Portfolio Risk-Overlay & Extended Risk Metrics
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
            description=f"v5.2 All 55 Strategies, Shield24 + CCY 4/6 ({pass_type})",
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

    longest_dd_days = float(longest_dd_ms) / float(sim_mod.MS_PER_DAY)
    worst_day_r = min(daily_r.values()) if daily_r else 0.0
    worst_day_pct = worst_day_r * risk_pct_per_r
    return longest_dd_days, worst_day_r, worst_day_pct


def _swap_r_view(trades: Sequence[Mapping[str, Any]], r_field: str) -> List[Dict[str, Any]]:
    if r_field == "realized_r":
        return list(trades)  # type: ignore[arg-type]
    out: List[Dict[str, Any]] = []
    for t in trades:
        rec = dict(t)
        rec["realized_r"] = float(t[r_field])
        out.append(rec)
    return out


def _compute_scaled_metrics(
    admitted: Sequence[Mapping[str, Any]],
    span_info: Mapping[str, Any],
    lot_divisor: float,
) -> Dict[str, Any]:
    disc_tr = [t for t in admitted if int(t["is_holdout"]) == 0]
    hold_tr = [t for t in admitted if int(t["is_holdout"]) == 1]

    full_m = sim_mod.compute_r_curve_metrics(admitted, float(span_info["full_years"]), lot_divisor=lot_divisor)
    disc_m = sim_mod.compute_r_curve_metrics(disc_tr, float(span_info["discovery_years"]), lot_divisor=lot_divisor)
    hold_m = sim_mod.compute_r_curve_metrics(hold_tr, float(span_info["holdout_years"]), lot_divisor=lot_divisor)
    long_dd_d, worst_day_r, worst_day_pct = _compute_longest_dd_days_and_worst_day(admitted, lot_divisor=lot_divisor)

    return {
        "lot_divisor": round(float(lot_divisor), 2),
        "risk_pct_per_r": round(0.75 / float(lot_divisor), 4),
        "trades": int(full_m["trades"]),
        "win_rate_pct": float(full_m["win_rate_pct"]),
        "years": float(full_m["years"]),
        "cagr_pct": float(full_m["compounded_ann_return_pct"]),
        "pnl_pct": float(full_m["compounded_return_pct"]),
        "fixed_pnl_pct": float(full_m["implied_fixed_return_pct"]),
        "max_dd_pct": float(full_m["compounded_max_dd_pct"]),
        "fixed_dd_pct": float(full_m["implied_fixed_max_dd_pct"]),
        "calmar": float(full_m["compounded_calmar"]),
        "sharpe": float(full_m["sharpe"]),
        "sortino": float(full_m["sortino"]),
        "profit_factor": float(full_m["profit_factor_r"]),
        "longest_dd_days": round(long_dd_d, 1),
        "worst_day_r": round(worst_day_r, 4),
        "worst_day_pct": round(worst_day_pct, 4),
        "total_r": float(full_m["total_r"]),
        "ann_r": float(full_m["ann_r"]),
        "max_dd_r": float(full_m["max_dd_r"]),
        "calmar_r": float(full_m["calmar_r"]),
        "exp_r": float(full_m["exp_r"]),
        "discovery_trades": int(disc_m["trades"]),
        "discovery_cagr_pct": float(disc_m["compounded_ann_return_pct"]),
        "discovery_pnl_pct": float(disc_m["compounded_return_pct"]),
        "discovery_dd_pct": float(disc_m["compounded_max_dd_pct"]),
        "discovery_calmar": float(disc_m["compounded_calmar"]),
        "discovery_total_r": float(disc_m["total_r"]),
        "discovery_calmar_r": float(disc_m["calmar_r"]),
        "discovery_pf": float(disc_m["profit_factor_r"]),
        "holdout_trades": int(hold_m["trades"]),
        "holdout_years": float(hold_m["years"]),
        "holdout_cagr_pct": float(hold_m["compounded_ann_return_pct"]),
        "holdout_pnl_pct": float(hold_m["compounded_return_pct"]),
        "holdout_fixed_pnl_pct": float(hold_m["implied_fixed_return_pct"]),
        "holdout_dd_pct": float(hold_m["compounded_max_dd_pct"]),
        "holdout_calmar": float(hold_m["compounded_calmar"]),
        "holdout_total_r": float(hold_m["total_r"]),
        "holdout_max_dd_r": float(hold_m["max_dd_r"]),
        "holdout_calmar_r": float(hold_m["calmar_r"]),
        "holdout_pf": float(hold_m["profit_factor_r"]),
    }


def _enrich_prop_results(raw_prop: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for p in raw_prop:
        rec = dict(p)
        starts = int(rec.get("total_starts", 0))
        fails = int(rec.get("fail_daily_dd_count", 0)) + int(rec.get("fail_max_dd_count", 0))
        rec["pass_rate_pct"] = float(rec.get("both_pass_rate_pct", 0.0))
        rec["median_days_to_clear"] = float(rec.get("median_days_to_both", 0.0))
        rec["p90_days_to_clear"] = float(rec.get("p90_days_to_both", 0.0))
        rec["blowup_rate_pct"] = round((100.0 * fails / starts) if starts > 0 else 0.0, 2)
        out.append(rec)
    return out


def evaluate_portfolio_for_arch(
    records: Sequence[Mapping[str, Any]],
    cfg: sim_mod.PortfolioExperimentConfig,
    era_spans: Sequence[Mapping[str, Any]],
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    candidates = sim_mod._filter_candidates_for_config(records, cfg)
    elig_syms = sorted({str(t["symbol"]).upper() for t in candidates})
    span_info = sim_mod.compute_span_years_for_symbols(elig_syms, era_spans, candidates)
    sim = sim_mod.simulate_portfolio_sweep(candidates, cfg, span_info=span_info)
    admitted = sim["admitted"]

    quant_admitted = _swap_r_view(admitted, "lot_quantized_r")

    cont_scales: Dict[str, Any] = {}
    quant_scales: Dict[str, Any] = {}
    for scale_key, div, label in RISK_SCALES:
        m_c = _compute_scaled_metrics(admitted, span_info, lot_divisor=div)
        m_c["scale_label"] = label
        cont_scales[scale_key] = m_c

        m_q = _compute_scaled_metrics(quant_admitted, span_info, lot_divisor=div)
        m_q["scale_label"] = label
        quant_scales[scale_key] = m_q

    realized_tot = sum(float(t["realized_r"]) for t in admitted)
    quant_tot = sum(float(t["lot_quantized_r"]) for t in admitted)
    affected = sum(1 for t in admitted if abs(float(t["lot_quantized_r"]) - float(t["realized_r"])) > 1e-4)
    n_adm = len(admitted)

    portfolio_payload = {
        "exp_id": cfg.exp_id,
        "pass_type": cfg.pass_type,
        "subset": cfg.subset,
        "span_info": span_info,
        "concurrency": {
            "active_strategies_count": len({str(t["strategy_id"]) for t in admitted}),
            "active_symbols_count": len({str(t["symbol"]) for t in admitted}),
            "peak_concurrent_open": sim["peak_concurrent_open"],
            "avg_concurrent_open": sim["avg_concurrent_open"],
        },
        "guard_audit": {
            "raw_candidates": sim["raw_candidates"],
            "admitted_trades": n_adm,
            "blocked_trades": sim["blocked_trades"],
            "guard_blocks": sim["guard_blocks"],
        },
        "continuous_realized_r": cont_scales,
        "lot_quantized_r": quant_scales,
        "quantization_audit": {
            "realized_total_r": round(realized_tot, 4),
            "quantized_1x_total_r": round(quant_tot, 4),
            "quantization_drag_r": round(quant_tot - realized_tot, 4),
            "quantization_retention_pct": round((100.0 * quant_tot / realized_tot) if abs(realized_tot) > 1e-9 else 100.0, 2),
            "affected_trades_pct": round((100.0 * affected / n_adm) if n_adm > 0 else 0.0, 2),
        },
    }

    prop_cont = _enrich_prop_results(
        sim_mod.simulate_rolling_prop_challenges(
            admitted,
            step_days=5,
            p1_target_pct=8.0,
            p2_target_pct=5.0,
            daily_dd_limit_pct=5.0,
            static_max_dd_pct=10.0,
        )
    )
    prop_quant = _enrich_prop_results(
        sim_mod.simulate_rolling_prop_challenges(
            quant_admitted,
            step_days=5,
            p1_target_pct=8.0,
            p2_target_pct=5.0,
            daily_dd_limit_pct=5.0,
            static_max_dd_pct=10.0,
        )
    )
    prop_payload = {
        "continuous_realized_r": prop_cont,
        "lot_quantized_r": prop_quant,
    }
    return portfolio_payload, prop_payload


# ---------------------------------------------------------------------------
# Markdown Report Renderer (Strictly Zero `$`)
# ---------------------------------------------------------------------------
def _fmt_pf_row(arch_id: str, pf_obj: Mapping[str, Any], r_mode: str, scale_key: str) -> str:
    m = (pf_obj.get(r_mode) or {}).get(scale_key) or {}
    return (
        f"| `{arch_id}` | {m.get('trades', 0):,} | {m.get('win_rate_pct', 0.0):.2f}% | "
        f"{m.get('total_r', 0.0):+.2f}R | {m.get('cagr_pct', 0.0):+.2f}% | {m.get('max_dd_pct', 0.0):.2f}% | "
        f"{m.get('calmar', 0.0):.2f} | {m.get('sharpe', 0.0):.4f} | {m.get('profit_factor', 0.0):.3f} | "
        f"{m.get('longest_dd_days', 0.0):.1f}d | {m.get('worst_day_r', 0.0):+.2f}R | "
        f"{m.get('holdout_cagr_pct', 0.0):+.2f}% | {m.get('holdout_pnl_pct', 0.0):+,.2f}% | "
        f"{m.get('holdout_dd_pct', 0.0):.2f}% | {m.get('holdout_calmar', 0.0):.2f} |"
    )


def render_v52_report_markdown(report: Mapping[str, Any]) -> str:
    routing = report.get("discovery_routing") or {}
    ac_routing = routing.get("arch_ac_routed") or {}
    strat_routing = routing.get("arch_strat_routed") or {}
    pf_sims = report.get("portfolio_simulations") or {}
    prop_sims = report.get("prop_challenge_simulations") or {}
    raw_dist = report.get("raw_payoff_distributions") or {}

    lines: List[str] = [
        "# v5.2 Payoff & Multi-Tranche Portfolio Engineering Report",
        "",
        "> [!NOTE]",
        "> **Strictly Causal Evaluation & Quarantine**: All 10 static architectures (`ARCH_00_BASELINE` .. `ARCH_09_LIMIT_RETRACE_2T`) and both Discovery-routed portfolios (`ARCH_AC_ROUTED`, `ARCH_STRAT_ROUTED`) were selected strictly using `is_holdout == 0` (`1x`) Discovery trades (`Weeks 1..100 + 201..300`) and evaluated out-of-sample on Quarantined Holdout (`Weeks 101..200`, `is_holdout == 1`) plus `stress13x`. All currency figures use explicit `USD` notation (`USD 75` 1x risk vs `USD 225` 3x scaling) with zero currency symbols.",
        "",
        "- **Full JSON Report**: [V52_PAYOFF_ENGINEERING_REPORT.json](payoff_results/V52_PAYOFF_ENGINEERING_REPORT.json)",
        "- **Fleet Manifest & Config**: [DEPLOYED_FLEET_MANIFEST.json](DEPLOYED_FLEET_MANIFEST.json) | [deployed_config.json](deployed_config.json)",
        f"- **Generated UTC**: `{report.get('generated_utc', '')}` | **Passes Evaluated**: `{', '.join(report.get('passes_evaluated') or [])}`",
        "",
        "## 1. Strictly Discovery-Only Routing Audit (`1x` `is_holdout == 0` Only)",
        "",
        "### 1.1 `ARCH_AC_ROUTED` Asset-Class Architecture Selection",
        "",
        "| Asset Class | Selected Architecture | Discovery Candidates Qualified |",
        "| :--- | :--- | :---: |",
    ]
    sel_by_ac = ac_routing.get("selected_by_asset_class") or {}
    cands_by_ac = ac_routing.get("candidates_by_asset_class") or {}
    for ac in ROUTED_AC_ORDER:
        c_list = cands_by_ac.get(ac) or []
        qual_cnt = sum(1 for r in c_list if r.get("eligible") and r.get("arch_id") != "ARCH_00_BASELINE")
        lines.append(f"| `{ac}` | `{sel_by_ac.get(ac, 'ARCH_00_BASELINE')}` | {qual_cnt} / {max(0, len(c_list) - 1)} |")

    lines.extend([
        "",
        "### 1.2 `ARCH_STRAT_ROUTED` Discovery Lift vs Quarantined Holdout OOS Audit",
        "",
        f"- **Selection Gate**: `n_disc >= {strat_routing.get('min_disc_trades', 20)}` AND Discovery Sharpe & Expectancy lift `>= {strat_routing.get('min_lift_margin_pct', 10.0):.1f}%` over `ARCH_00_BASELINE`",
        f"- **Switched Strategies**: `{strat_routing.get('strategies_switched_count', 0)}` / `{strat_routing.get('strategies_total', 0)}`",
        f"- **Switched Mean Discovery Exp Lift**: `{strat_routing.get('switched_mean_disc_exp_lift_pct', 0.0):+.2f}%` | **Switched Mean Holdout OOS Exp Lift**: `{strat_routing.get('switched_mean_holdout_exp_lift_pct', 0.0):+.2f}%`",
        f"- **Fleet Raw Discovery Exp Lift**: `{strat_routing.get('fleet_raw_disc_exp_lift_pct', 0.0):+.2f}%` | **Fleet Raw Holdout OOS Exp Lift**: `{strat_routing.get('fleet_raw_holdout_exp_lift_pct', 0.0):+.2f}%`",
        "",
    ])

    switched_rows = [r for r in (strat_routing.get("strategy_rows") or []) if r.get("switched_from_baseline")]
    if switched_rows:
        lines.extend([
            "| Strategy | Asset Class | Selected Arch | Disc N | Disc Exp Lift | Disc Sharpe Lift | HO N | HO Exp Lift | HO Sharpe Lift | OOS - Disc Diff |",
            "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for r in switched_rows[:30]:
            lines.append(
                f"| `{r['strategy_id']}` | `{r['asset_class']}` | `{r['selected_arch_id']}` | {r['n_disc']} | "
                f"{r['disc_exp_lift_pct']:+.2f}% | {r['disc_sharpe_lift_pct']:+.2f}% | {r['n_holdout']} | "
                f"{r['holdout_exp_lift_pct']:+.2f}% | {r['holdout_sharpe_lift_pct']:+.2f}% | "
                f"{r['oos_lift_minus_disc_lift_pct']:+.2f}% |"
            )
        lines.append("")

    # Portfolio Simulation Sections
    sec_idx = 2
    for pid in PROFILE_IDS:
        p_passes = pf_sims.get(pid) or {}
        for pt in (report.get("passes_evaluated") or []):
            arch_map = p_passes.get(pt) or {}
            if not arch_map:
                continue
            lines.extend([
                f"## {sec_idx}. Portfolio Risk-Overlay: `{pid}` (`{pt}`, Continuous `realized_r`, `1x` `0.25%/R` = `USD 75` @ `USD 30k`)",
                "",
                "| Arch ID | Trades | Win % | Total R | CAGR % | Max DD % | Calmar | Sharpe | PF | Longest DD | Worst Day R | HO CAGR % | HO PnL % | HO DD % | HO Calmar |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ])
            for aid in ALL_ARCH_IDS:
                if aid in arch_map:
                    lines.append(_fmt_pf_row(aid, arch_map[aid], "continuous_realized_r", "scale_1x_025pct"))
            lines.append("")

            lines.extend([
                f"### {sec_idx}.1 Broker `0.01`-Lot Quantized (`lot_quantized_r`) & `3x` (`0.75%/R` = `USD 225` @ `USD 30k`) Scaling (`{pid}`, `{pt}`)",
                "",
                "| Arch ID | Quant 1x Total R | Quant Retention % | Affected Trades % | Quant 1x CAGR % | Quant 1x DD % | Quant 1x Calmar | Cont 3x CAGR % | Cont 3x DD % | Cont 3x Calmar | Quant 3x CAGR % | Quant 3x DD % |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ])
            for aid in ALL_ARCH_IDS:
                if aid not in arch_map:
                    continue
                ao = arch_map[aid]
                qa = ao.get("quantization_audit") or {}
                q1 = (ao.get("lot_quantized_r") or {}).get("scale_1x_025pct") or {}
                c3 = (ao.get("continuous_realized_r") or {}).get("scale_3x_075pct") or {}
                q3 = (ao.get("lot_quantized_r") or {}).get("scale_3x_075pct") or {}
                lines.append(
                    f"| `{aid}` | {qa.get('quantized_1x_total_r', 0.0):+.2f}R | {qa.get('quantization_retention_pct', 0.0):.2f}% | "
                    f"{qa.get('affected_trades_pct', 0.0):.2f}% | {q1.get('cagr_pct', 0.0):+.2f}% | {q1.get('max_dd_pct', 0.0):.2f}% | "
                    f"{q1.get('calmar', 0.0):.2f} | {c3.get('cagr_pct', 0.0):+.2f}% | {c3.get('max_dd_pct', 0.0):.2f}% | "
                    f"{c3.get('calmar', 0.0):.2f} | {q3.get('cagr_pct', 0.0):+.2f}% | {q3.get('max_dd_pct', 0.0):.2f}% |"
                )
            lines.append("")
            sec_idx += 1

    # Raw Payoff Distribution Section (Full 10yr + Quarantined Holdout)
    for pt in (report.get("passes_evaluated") or []):
        for split_key, split_label in (("full", "Full 10yr"), ("holdout", "Quarantined Holdout")):
            split_raw = ((raw_dist.get(pt) or {}).get(split_key) or {})
            if not split_raw:
                continue
            lines.extend([
                f"## {sec_idx}. Per-Asset-Class Raw Payoff Distribution (`{pt}`, {split_label})",
                "",
            ])
            for ac in ("all", "forex", "metals", "indices"):
                lines.extend([
                    f"### {sec_idx}.{('all', 'forex', 'metals', 'indices').index(ac) + 1} Asset Class: `{ac}`",
                    "",
                    "| Arch ID | Trades | Win % | PF | Exp R | Skew | p50 R | p75 R | p90 R | p95 R | p99 R | Full SL % | TP1 % | Runner % | Mean MFE | Mean MAE | MFE Cap |",
                    "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
                ])
                for aid in ALL_ARCH_IDS:
                    st = (split_raw.get(aid) or {}).get(ac)
                    if not st:
                        continue
                    lines.append(
                        f"| `{aid}` | {st['n_trades']:,} | {st['win_rate_pct']:.2f}% | {st['profit_factor']:.3f} | "
                        f"{st['expectancy_r']:+.4f} | {st['skewness']:+.3f} | {st['p50_r']:+.3f} | {st['p75_r']:+.3f} | "
                        f"{st['p90_r']:+.3f} | {st['p95_r']:+.3f} | {st['p99_r']:+.3f} | {st['full_sl_loss_rate_pct']:.2f}% | "
                        f"{st['tp1_hit_pct']:.2f}% | {st['runner_hit_pct']:.2f}% | {st['mean_mfe_r']:.3f} | "
                        f"{st['mean_mae_r']:.3f} | {st['mfe_capture_ratio']:.3f} |"
                    )
                lines.append("")
            sec_idx += 1

    # Rolling 5-Day Prop Challenge Section (1x + stress13x)
    lines.extend([
        f"## {sec_idx}. Rolling 5-Day Prop Challenge Evaluation (`+8%` P1 / `+5%` P2, `5%` Daily DD, `10%` Static Max DD)",
        "",
    ])
    target_pids = ("div_3.0", "div_1.5", "div_1.0", "100pct_half_dd3_dstop3")
    sub_idx = 1
    for pt in (report.get("passes_evaluated") or []):
        for pid in PROFILE_IDS:
            p_prop = (prop_sims.get(pid) or {}).get(pt) or {}
            if not p_prop:
                continue
            lines.extend([
                f"### {sec_idx}.{sub_idx} `{pid}` (`{pt}`, Continuous `realized_r`)",
                "",
                "| Arch ID | Risk Profile | Starts | Pass Rate % | Blowup Rate % | Median Clear (d) | p90 Clear (d) | Worst DD % |",
                "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
            ])
            for aid in ALL_ARCH_IDS:
                prof_list = ((p_prop.get(aid) or {}).get("continuous_realized_r") or [])
                for pr in prof_list:
                    if pr.get("profile_id") not in target_pids:
                        continue
                    lines.append(
                        f"| `{aid}` | {pr['label']} | {pr['total_starts']} | {pr['pass_rate_pct']:.2f}% | "
                        f"{pr['blowup_rate_pct']:.2f}% | {pr['median_days_to_clear']:.1f}d | "
                        f"{pr['p90_days_to_clear']:.1f}d | {pr['worst_dd_pct_seen']:.2f}% |"
                    )
            lines.append("")
            sub_idx += 1

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# End-to-End Campaign Orchestrator
# ---------------------------------------------------------------------------
def run_v52_payoff_portfolio(
    *,
    input_parquet: Path = DEFAULT_INPUT_PARQUET,
    era_spans_path: Optional[Path] = DEFAULT_ERA_SPANS_JSON,
    out_json: Path = DEFAULT_OUT_JSON,
    out_md: Path = DEFAULT_OUT_MD,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    passes = inspect_parquet_passes(input_parquet)
    if "1x" not in passes:
        raise ValueError(f"Input parquet {input_parquet} must contain pass_type='1x'; found {passes}")
    era_spans = load_era_spans_flexible(era_spans_path)

    # Pass 1: Load 1x ONLY, lock strictly-Discovery routing, evaluate 1x
    df_1x = load_pass_dataframe(input_parquet, "1x")
    disc_1x_df = df_1x.loc[df_1x["is_holdout"] == 0].copy()
    routing_info = select_discovery_routing_maps(disc_1x_df, era_spans)
    del disc_1x_df
    gc.collect()

    strat_audit = compute_strat_routing_audit(df_1x, routing_info)

    raw_distributions: Dict[str, Any] = {}
    portfolio_simulations: Dict[str, Dict[str, Dict[str, Any]]] = {pid: {} for pid in PROFILE_IDS}
    prop_simulations: Dict[str, Dict[str, Dict[str, Any]]] = {pid: {} for pid in PROFILE_IDS}

    def _process_pass(pt: str, df_pass: pd.DataFrame) -> None:
        arch_frames: Dict[str, pd.DataFrame] = {}
        for aid in STATIC_ARCH_IDS:
            sub = df_pass.loc[df_pass["arch_id"].astype(str) == aid]
            if len(sub) > 0:
                arch_frames[aid] = sub
        arch_frames["ARCH_AC_ROUTED"] = apply_routing_map(df_pass, routing_info["ac_route_map"], key_col="ac_canon")
        arch_frames["ARCH_STRAT_ROUTED"] = apply_routing_map(df_pass, routing_info["strat_route_map"], key_col="strategy_id")

        raw_distributions[pt] = evaluate_raw_distributions(arch_frames)

        cfgs = _build_portfolio_configs(pt)
        for cfg in cfgs:
            portfolio_simulations[cfg.exp_id][pt] = {}
            prop_simulations[cfg.exp_id][pt] = {}

        for aid in ALL_ARCH_IDS:
            adf = arch_frames.get(aid)
            if adf is None or len(adf) == 0:
                continue
            recs = _df_to_sweep_records(adf)
            for cfg in cfgs:
                pf_res, pr_res = evaluate_portfolio_for_arch(recs, cfg, era_spans)
                portfolio_simulations[cfg.exp_id][pt][aid] = pf_res
                prop_simulations[cfg.exp_id][pt][aid] = pr_res
            del recs

    _process_pass("1x", df_1x)
    del df_1x
    gc.collect()

    for pt in passes:
        if pt == "1x":
            continue
        df_pt = load_pass_dataframe(input_parquet, pt)
        _process_pass(pt, df_pt)
        del df_pt
        gc.collect()

    # Headline flat summary rows for quick machine comparison
    comparison_rows: List[Dict[str, Any]] = []
    for pid in PROFILE_IDS:
        for pt in passes:
            arch_map = portfolio_simulations.get(pid, {}).get(pt, {})
            for aid in ALL_ARCH_IDS:
                if aid not in arch_map:
                    continue
                ao = arch_map[aid]
                c1 = ao["continuous_realized_r"]["scale_1x_025pct"]
                q1 = ao["lot_quantized_r"]["scale_1x_025pct"]
                c3 = ao["continuous_realized_r"]["scale_3x_075pct"]
                comparison_rows.append({
                    "profile_id": pid,
                    "pass_type": pt,
                    "arch_id": aid,
                    "trades": c1["trades"],
                    "win_rate_pct": c1["win_rate_pct"],
                    "total_r": c1["total_r"],
                    "cagr_pct": c1["cagr_pct"],
                    "max_dd_pct": c1["max_dd_pct"],
                    "calmar": c1["calmar"],
                    "sharpe": c1["sharpe"],
                    "profit_factor": c1["profit_factor"],
                    "longest_dd_days": c1["longest_dd_days"],
                    "worst_day_r": c1["worst_day_r"],
                    "holdout_cagr_pct": c1["holdout_cagr_pct"],
                    "holdout_pnl_pct": c1["holdout_pnl_pct"],
                    "holdout_dd_pct": c1["holdout_dd_pct"],
                    "holdout_calmar": c1["holdout_calmar"],
                    "quant_1x_total_r": q1["total_r"],
                    "quant_1x_cagr_pct": q1["cagr_pct"],
                    "quant_1x_calmar": q1["calmar"],
                    "cont_3x_cagr_pct": c3["cagr_pct"],
                    "cont_3x_dd_pct": c3["max_dd_pct"],
                    "cont_3x_calmar": c3["calmar"],
                })

    cur_rss, peak_rss = _process_memory_mb()
    elapsed_sec = time.perf_counter() - t0

    report: Dict[str, Any] = {
        "schema": "trd_v52_payoff_engineering_report_v1",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "input_parquet": str(input_parquet),
        "era_spans_json": str(era_spans_path) if era_spans_path else "",
        "passes_evaluated": list(passes),
        "architectures": list(ALL_ARCH_IDS),
        "runtime_stats": {
            "elapsed_sec": round(elapsed_sec, 3),
            "process_rss_mb": round(cur_rss, 2),
            "peak_rss_mb": round(peak_rss, 2),
        },
        "discovery_routing": {
            "strictly_discovery_only": True,
            "arch_ac_routed": {
                "selected_by_asset_class": routing_info["ac_route_map"],
                "candidates_by_asset_class": routing_info["ac_candidates"],
            },
            "arch_strat_routed": {
                **strat_audit,
                "selected_by_strategy": routing_info["strat_route_map"],
            },
        },
        "raw_payoff_distributions": raw_distributions,
        "portfolio_simulations": portfolio_simulations,
        "prop_challenge_simulations": prop_simulations,
        "comparison_summary_rows": comparison_rows,
    }

    _atomic_write_json_zero_dollar(out_json, report)
    md_text = render_v52_report_markdown(report)
    _atomic_write_text_zero_dollar(out_md, md_text)
    return report


# ---------------------------------------------------------------------------
# Synthetic Self-Test Suite (Zero Holdout Leakage + Zero-$ + <300MB RAM)
# ---------------------------------------------------------------------------
def _build_synthetic_test_dataset(
    base_dir: Path,
    *,
    perturb_holdout: bool = False,
    plural_ac_and_bool: bool = False,
) -> Tuple[Path, Path]:
    rng = np.random.default_rng(42)
    ac_metal = "metals" if plural_ac_and_bool else "metal"
    ac_index = "indices" if plural_ac_and_bool else "index"
    strategies = [
        ("EURUSD_S1", "EURUSD", "forex", "STRICT_DEPLOYABLE", True if plural_ac_and_bool else 1),
        ("EURJPY_S2", "EURJPY", "forex", "PORTFOLIO_COMPONENT", True if plural_ac_and_bool else 1),
        ("XAUUSD_S3", "XAUUSD", ac_metal, "STRICT_DEPLOYABLE", True if plural_ac_and_bool else 1),
        ("XAUUSD_S4", "XAUUSD", ac_metal, "PORTFOLIO_COMPONENT", False if plural_ac_and_bool else 0),
        ("SPXUSD_S5", "SPXUSD", ac_index, "STRICT_DEPLOYABLE", True if plural_ac_and_bool else 1),
        ("UKXGBP_S6", "UKXGBP", ac_index, "PORTFOLIO_COMPONENT", True if plural_ac_and_bool else 1),
    ]
    era_specs = [
        ("era_2015_2019", 1_420_416_000_000, 1_577_800_000_000, 1_468_800_000_000, 1_529_000_000_000),
        ("era_2021_2026", 1_609_718_400_000, 1_790_800_000_000, 1_670_200_000_000, 1_730_500_000_000),
    ]

    span_rows: List[Dict[str, Any]] = []
    for _, sym, _, _, _ in strategies:
        if any(r["symbol"] == sym for r in span_rows):
            continue
        for era_name, t_lo, t_hi, h_lo, h_hi in era_specs:
            span_rows.append({
                "symbol": sym,
                "era": era_name,
                "raw_era_name": era_name,
                "min_ts_ms": t_lo,
                "max_ts_ms": t_hi,
                "holdout_min_ts_ms": h_lo,
                "holdout_max_ts_ms": h_hi,
                "target_weeks_count": 261 if era_name == "era_2015_2019" else 300,
                "holdout_weeks_count": 100,
                "total_ticks": 1_000_000,
            })

    rows: List[Dict[str, Any]] = []
    day_ms = sim_mod.MS_PER_DAY
    # 24 Discovery trades + 12 Holdout trades per strategy across both eras
    for s_idx, (sid, sym, ac, tier, nonov) in enumerate(strategies):
        trade_points: List[Tuple[str, int, int, int]] = []
        for e_idx, (era_name, t_lo, t_hi, h_lo, h_hi) in enumerate(era_specs):
            # 6 early disc + 6 holdout + 6 late disc per era
            for k in range(6):
                et = t_lo + (k * 20 + s_idx * 3 + 1) * day_ms
                trade_points.append((era_name, 10 + k * 8, 0, et))
            for k in range(6):
                et = h_lo + (k * 25 + s_idx * 4 + 2) * day_ms
                trade_points.append((era_name, 110 + k * 12, 1, et))
            for k in range(6):
                et = h_hi + (k * 20 + s_idx * 3 + 5) * day_ms
                trade_points.append((era_name, 210 + k * 8, 0, et))

        for t_idx, (era_name, wk, is_ho, et_ms) in enumerate(trade_points):
            direction = 1 if (t_idx + s_idx) % 2 == 0 else -1
            base_win = (t_idx % 5 != 0)  # 80% win rate in synthetic path
            base_r_val = 0.85 if base_win else -0.95
            sl_pips = 25.0
            tp_pips = 50.0
            lot_1x = 0.03 + 0.02 * (s_idx % 3)

            for pt in ("1x", "stress13x"):
                pt_penalty = 0.0 if pt == "1x" else -0.05
                for a_idx, aid in enumerate(STATIC_ARCH_IDS):
                    # Shape distinct arch profiles cleanly:
                    # - Forex & EURUSD_S1 strongly boosted on ARCH_02_SPLIT_50_50_TRAIL_EXT
                    # - Indices boosted on ARCH_05_FAT_TAIL_25_75_AUTOTRAIL
                    # - Metals kept best on ARCH_00_BASELINE (tests fallback!)
                    boost = 0.0
                    if ac == "forex" and aid == "ARCH_02_SPLIT_50_50_TRAIL_EXT":
                        boost = 0.45 if base_win else 0.15
                    elif ac in ("index", "indices") and aid == "ARCH_05_FAT_TAIL_25_75_AUTOTRAIL":
                        boost = 0.40 if base_win else 0.10
                    elif ac in ("metal", "metals") and aid != "ARCH_00_BASELINE":
                        boost = -0.35
                    elif aid != "ARCH_00_BASELINE":
                        boost = -0.10 + 0.01 * a_idx

                    jitter = float(rng.normal(0.0, 0.03))
                    rv = base_r_val + boost + pt_penalty + jitter
                    if is_ho == 1 and perturb_holdout:
                        # Adversarial holdout perturbation: invert ARCH_00 vs ARCH_09!
                        if aid == "ARCH_00_BASELINE":
                            rv = -2.50
                        elif aid == "ARCH_09_LIMIT_RETRACE_2T":
                            rv = +4.50
                        else:
                            rv = -rv - 1.25

                    quant_rv = rv * (0.94 if (lot_1x < 0.05 and a_idx in (3, 5)) else 0.99)
                    pure_sl = -1.0 if rv <= -0.85 else rv
                    pips_v = rv * sl_pips
                    mfe_v = max(0.2, rv + 0.35)
                    mae_v = min(-0.1, rv - 0.30) if rv < 0 else -0.25
                    xt_ms = et_ms + (6 + (t_idx % 8)) * 3_600_000

                    rows.append({
                        "arch_id": aid,
                        "pass_type": pt,
                        "strategy_id": sid,
                        "symbol": sym,
                        "asset_class": ac,
                        "tier": tier,
                        "in_non_overlapping": bool(nonov) if plural_ac_and_bool else int(nonov),
                        "era": era_name,
                        "week_num": int(wk),
                        "is_holdout": int(is_ho),
                        "signal_time_ms": int(et_ms - 60_000),
                        "entry_time_ms": int(et_ms),
                        "exit_time_ms": int(xt_ms),
                        "direction": int(direction),
                        "pips": float(round(pips_v, 4)),
                        "sl_pips": float(sl_pips),
                        "tp_pips": float(tp_pips),
                        "exit_reason": 1 if rv <= -0.85 else 2,
                        "lot_1x": float(lot_1x),
                        "realized_r": float(round(rv, 6)),
                        "lot_quantized_r": float(round(quant_rv, 6)),
                        "pure_sl_r": float(round(pure_sl, 6)),
                        "mfe_r": float(round(mfe_v, 4)),
                        "mae_r": float(round(mae_v, 4)),
                        "tranches_filled": 2 if a_idx in (1, 2, 4, 5, 7, 9) else (3 if a_idx == 3 else 1),
                        "tp1_hit": int(rv > 0.4),
                        "runner_hit": int(rv >= 1.2),
                    })

    parquet_path = base_dir / ("synth_perturbed.parquet" if perturb_holdout else "synth_clean.parquet")
    spans_path = base_dir / "synth_era_spans.json"
    df_out = pd.DataFrame(rows, columns=list(REQUIRED_COLUMNS))
    table = pa.Table.from_pandas(df_out, preserve_index=False)
    pq.write_table(table, parquet_path)
    _atomic_write_json_zero_dollar(spans_path, {"symbol_era_spans": span_rows})
    return parquet_path, spans_path


def run_self_test() -> int:
    print("[SELF-TEST] Building synthetic 3-asset-class / 6-strategy / 10-arch dataset...", flush=True)
    with tempfile.TemporaryDirectory(prefix="v52_payoff_selftest_") as td:
        tmp_dir = Path(td)
        pq_clean, spans_p = _build_synthetic_test_dataset(tmp_dir, perturb_holdout=False, plural_ac_and_bool=False)
        pq_pert, _ = _build_synthetic_test_dataset(tmp_dir, perturb_holdout=True, plural_ac_and_bool=True)

        out_json_1 = tmp_dir / "report_clean.json"
        out_md_1 = tmp_dir / "report_clean.md"
        rep1 = run_v52_payoff_portfolio(
            input_parquet=pq_clean,
            era_spans_path=spans_p,
            out_json=out_json_1,
            out_md=out_md_1,
        )

        out_json_2 = tmp_dir / "report_perturbed.json"
        out_md_2 = tmp_dir / "report_perturbed.md"
        rep2 = run_v52_payoff_portfolio(
            input_parquet=pq_pert,
            era_spans_path=spans_p,
            out_json=out_json_2,
            out_md=out_md_2,
        )

        # 1. Zero holdout leakage check
        r1 = rep1["discovery_routing"]
        r2 = rep2["discovery_routing"]
        ac1 = r1["arch_ac_routed"]["selected_by_asset_class"]
        ac2 = r2["arch_ac_routed"]["selected_by_asset_class"]
        st1 = r1["arch_strat_routed"]["selected_by_strategy"]
        st2 = r2["arch_strat_routed"]["selected_by_strategy"]
        assert ac1 == ac2, f"Holdout leakage in ARCH_AC_ROUTED: {ac1} != {ac2}"
        assert st1 == st2, f"Holdout leakage in ARCH_STRAT_ROUTED: {st1} != {st2}"

        # 2. Verify router discrimination + fallback logic actually exercised
        assert ac1.get("forex") == "ARCH_02_SPLIT_50_50_TRAIL_EXT", f"Expected forex -> ARCH_02, got {ac1}"
        assert ac1.get("indices") == "ARCH_05_FAT_TAIL_25_75_AUTOTRAIL", f"Expected indices -> ARCH_05, got {ac1}"
        assert ac1.get("metals") == "ARCH_00_BASELINE", f"Expected metals fallback -> ARCH_00, got {ac1}"
        assert r1["arch_strat_routed"]["strategies_switched_count"] >= 2, "Expected >=2 strategy switches"
        assert st1.get("XAUUSD_S3") == "ARCH_00_BASELINE", f"Expected XAUUSD_S3 fallback -> ARCH_00, got {st1}"

        # 3. Verify report completeness & zero bare '$'
        assert out_json_1.is_file() and out_json_1.stat().st_size > 1000
        assert out_md_1.is_file() and out_md_1.stat().st_size > 1000
        json_text = out_json_1.read_text(encoding="utf-8")
        md_text = out_md_1.read_text(encoding="utf-8")
        assert "$" not in json_text, "Forbidden '$' found in JSON output"
        assert "$" not in md_text, "Forbidden '$' found in Markdown output"

        parsed = json.loads(json_text)
        assert parsed["architectures"] == list(ALL_ARCH_IDS)
        for pid in PROFILE_IDS:
            for pt in ("1x", "stress13x"):
                assert pt in parsed["portfolio_simulations"][pid], f"Missing {pt} in {pid}"
                assert len(parsed["portfolio_simulations"][pid][pt]) == len(ALL_ARCH_IDS)
                assert len(parsed["prop_challenge_simulations"][pid][pt]) == len(ALL_ARCH_IDS)
                for aid in ALL_ARCH_IDS:
                    ao = parsed["portfolio_simulations"][pid][pt][aid]
                    assert "continuous_realized_r" in ao and "lot_quantized_r" in ao
                    assert "scale_1x_025pct" in ao["continuous_realized_r"]
                    assert "scale_3x_075pct" in ao["continuous_realized_r"]
                    assert "longest_dd_days" in ao["continuous_realized_r"]["scale_1x_025pct"]
                    assert "worst_day_r" in ao["continuous_realized_r"]["scale_1x_025pct"]

        cur_rss_mb, peak_rss_mb = _process_memory_mb()
        assert peak_rss_mb > 0.0 or os.name != "nt", "Expected non-zero Windows WorkingSet RSS measurement"
        assert peak_rss_mb < 300.0, f"RAM exceeded 300MB cap: {peak_rss_mb:.2f} MB"
        print(
            f"[SELF-TEST PASS] ac_routed={ac1} | strat_switched={r1['arch_strat_routed']['strategies_switched_count']}/6 "
            f"| holdout_leakage=0 | json_bytes={out_json_1.stat().st_size} | md_bytes={out_md_1.stat().st_size} "
            f"| elapsed_sec={rep1['runtime_stats']['elapsed_sec']:.2f} | cur_rss_mb={cur_rss_mb:.1f} | peak_rss_mb={peak_rss_mb:.1f}",
            flush=True,
        )
    return 0


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------
def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="v5.2 Payoff-Engineered Multi-Asset Portfolio & Prop-Challenge Evaluator."
    )
    parser.add_argument("--input-parquet", type=Path, default=DEFAULT_INPUT_PARQUET)
    parser.add_argument("--era-spans", type=Path, default=DEFAULT_ERA_SPANS_JSON)
    parser.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    parser.add_argument("--out-md", type=Path, default=DEFAULT_OUT_MD)
    parser.add_argument("--self-test", action="store_true", help="Run synthetic zero-leakage end-to-end self-test.")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.self_test:
        return run_self_test()

    rep = run_v52_payoff_portfolio(
        input_parquet=args.input_parquet,
        era_spans_path=args.era_spans,
        out_json=args.out_json,
        out_md=args.out_md,
    )
    print(
        f"[V5.2 PAYOFF PORTFOLIO SIM DONE] passes={rep['passes_evaluated']} "
        f"ac_routed={rep['discovery_routing']['arch_ac_routed']['selected_by_asset_class']} "
        f"peak_rss_mb={rep['runtime_stats']['peak_rss_mb']:.1f} -> {args.out_md}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
