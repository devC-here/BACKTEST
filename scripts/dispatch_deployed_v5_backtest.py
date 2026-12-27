#!/usr/bin/env python3
"""
19-Experiment Cloud 10-Year Deployed v5.0.11/v5.0.12 Portfolio Campaign Dispatcher & Harvester
(`scripts/dispatch_deployed_v5_backtest.py`)
=============================================================================================
Dispatches and harvests the 19-experiment (11 Wave-1 + 8 Wave-2 v5.0.12) 10-year tick-exact
backtest campaign for the self-contained `deployed_v5_backtest` portfolio simulator across
Kaggle accounts K1..K6 (primary `TpuV5E8` TPU VMs with per-experiment `default_accel` and
automatic `CPU` fallback across valid accounts).

Safety & Governance:
  - Permanently excludes `USDJPY` and `USATECHIDXUSD` from symbols, datasets, and code.
  - Enforces `"is_private": true`, `"enable_internet": false`, and title/slug parity.
  - Uses `mp.get_context("spawn")` ProcessPoolExecutor for M15 bar decoding BEFORE
    constructing `DeployedFleetBacktester` (prevents Numba + fork hazards).
  - Exports official pure-Pip/R `deployed_backtest_*` artifacts plus extended R-curve,
    Holdout-vs-Discovery split, and sweep-line concurrency audits (`deployment_extended_audit.json`)
    with zero `$` characters anywhere in outputs.

Usage (PowerShell 5.1, OPENBLAS_NUM_THREADS=1):
  .venv\\Scripts\\python.exe -u scripts/dispatch_deployed_v5_backtest.py --dry-run
  .venv\\Scripts\\python.exe -u scripts/dispatch_deployed_v5_backtest.py --push
  .venv\\Scripts\\python.exe -u scripts/dispatch_deployed_v5_backtest.py --status
  .venv\\Scripts\\python.exe -u scripts/dispatch_deployed_v5_backtest.py --harvest
"""
from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import ast
import base64
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
import csv
import dataclasses
from datetime import datetime, timezone
import inspect
import json
import math
from pathlib import Path
import re
import sys
import threading
from typing import Any, Dict, List, Optional, Sequence, Tuple
import zlib

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ta_edge_sop.kaggle_accounts import (  # noqa: E402
    CODE_SYNC_SLUG,
    get_10yr_datasets,
    get_instance_info,
    run_kaggle_cli,
)
from ta_edge_sop.lib.kaggle_wave import sync_all_accounts  # noqa: E402

VALID_ACCOUNT_IIDS: Tuple[int, ...] = (2, 3, 4, 5, 6, 1)
VALID_ACCELS: Tuple[str, ...] = ("tpu", "cpu")
FX8_SYMBOLS: Tuple[str, ...] = (
    "AUDJPY",
    "AUDUSD",
    "EURJPY",
    "EURUSD",
    "GBPJPY",
    "GBPUSD",
    "USDCAD",
    "USDCHF",
)
EXCLUDED_SYMBOLS: Tuple[str, ...] = ("USDJPY", "USATECHIDXUSD")

CAMPAIGN_SCRATCH_DIR = ROOT_DIR / "scratch" / "deployed_v5_campaign"
DISPATCH_MANIFEST_PATH = CAMPAIGN_SCRATCH_DIR / "dispatch_manifest.json"
CAMPAIGN_RESULTS_DIR = ROOT_DIR / "deployed_v5_backtest" / "results" / "cloud_10yr_campaign"

HFE_PRUNE2_IDS: Tuple[str, ...] = (
    "EURJPY_COMP_3X_SE_01M60_TA_01M240_TA_12M120",
    "EURJPY_COMP_3X_TA_01M180_TA_03M240_TA_19M180",
)


def _load_non_ov18_exclude_ids() -> Tuple[str, ...]:
    """Returns deterministic sorted 12 strategy IDs outside non_overlapping_fleet."""
    manifest_path = ROOT_DIR / "deployed_v5_backtest" / "FLEET_MANIFEST.json"
    report_path = ROOT_DIR / "deployed_v5_backtest" / "PORTFOLIO_10YR_REPORT.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    report = json.loads(report_path.read_text(encoding="utf-8"))
    all_ids = {
        str(s["strategy_id"]).strip()
        for s in manifest.get("strategies", [])
        if isinstance(s, Mapping) and str(s.get("strategy_id", "")).strip()
    }
    non_ov_ids = {
        str(sid).strip()
        for sid in ((report.get("non_overlapping_fleet") or {}).get("strategy_ids") or [])
        if str(sid).strip()
    }
    if len(all_ids) != 30:
        raise ValueError(f"Expected 30 strategies in {manifest_path}, got {len(all_ids)}")
    if len(non_ov_ids) != 18:
        raise ValueError(f"Expected 18 non-overlapping strategies in {report_path}, got {len(non_ov_ids)}")
    if not non_ov_ids.issubset(all_ids):
        unknown = sorted(non_ov_ids - all_ids)
        raise ValueError(f"Unknown non_overlapping_fleet strategy_ids: {unknown}")
    excluded = tuple(sorted(all_ids - non_ov_ids))
    if len(excluded) != 12:
        raise ValueError(f"Expected 12 excluded strategies for non_overlapping_18, got {len(excluded)}")
    return excluded


NON_OV18_EXCLUDE_IDS: Tuple[str, ...] = _load_non_ov18_exclude_ids()

V512_EXPERIMENT_IDS: Tuple[str, ...] = (
    "v512_notaper_ccy4",
    "v512_notaper_ccy4_nocorrcd",
    "v512_notaper_ccy4_prune2",
    "v512_shield_rank",
    "v512_shield_prune2",
    "v512_shield_stress13x",
    "v512_notaper_ccy4_stress13x",
    "v512_nonov18_shield",
)

CAMPAIGN_EXPERIMENTS: Tuple[Dict[str, Any], ...] = (
    {
        "exp_id": "full10yr_deployed",
        "iid": 2,
        "scope": "full_10yr",
        "modes": ["deployed"],
        "warmup_bars": 300,
        "compounding": True,
        "spread_mult": 1.0,
        "overrides": {},
    },
    {
        "exp_id": "full10yr_v509_binary",
        "iid": 3,
        "scope": "full_10yr",
        "modes": ["v509-binary"],
        "warmup_bars": 300,
        "compounding": True,
        "spread_mult": 1.0,
        "overrides": {},
    },
    {
        "exp_id": "full10yr_v502_shield",
        "iid": 4,
        "scope": "full_10yr",
        "modes": ["v502-shield"],
        "warmup_bars": 300,
        "compounding": True,
        "spread_mult": 1.0,
        "overrides": {},
    },
    {
        "exp_id": "full10yr_v500_raw",
        "iid": 5,
        "scope": "full_10yr",
        "modes": ["v500-raw"],
        "warmup_bars": 300,
        "compounding": True,
        "spread_mult": 1.0,
        "overrides": {},
    },
    {
        "exp_id": "holdout_ablation_4mode",
        "iid": 6,
        "scope": "holdout_isolated",
        "modes": ["deployed", "v509-binary", "v502-shield", "v500-raw"],
        "warmup_bars": 960,
        "compounding": True,
        "spread_mult": 1.0,
        "overrides": {},
    },
    {
        "exp_id": "full10yr_deployed_nocomp",
        "iid": 1,
        "scope": "full_10yr",
        "modes": ["deployed"],
        "warmup_bars": 300,
        "compounding": False,
        "spread_mult": 1.0,
        "overrides": {},
    },
    {
        "exp_id": "full10yr_deployed_notaper",
        "iid": 2,
        "scope": "full_10yr",
        "modes": ["deployed"],
        "warmup_bars": 300,
        "compounding": True,
        "spread_mult": 1.0,
        "overrides": {"enable_lot_tapering": False},
    },
    {
        "exp_id": "full10yr_deployed_ccy4",
        "iid": 3,
        "scope": "full_10yr",
        "modes": ["deployed"],
        "warmup_bars": 300,
        "compounding": True,
        "spread_mult": 1.0,
        "overrides": {"max_net_currency_slots": 4, "max_gross_currency_slots": 6},
    },
    {
        "exp_id": "full10yr_deployed_nocorrcd",
        "iid": 4,
        "scope": "full_10yr",
        "modes": ["deployed"],
        "warmup_bars": 300,
        "compounding": True,
        "spread_mult": 1.0,
        "overrides": {"corr_timing_cooldown_minutes": 0, "corr_adverse_loss_pct": 50.0},
    },
    {
        "exp_id": "full10yr_deployed_stress13x",
        "iid": 5,
        "scope": "full_10yr",
        "modes": ["deployed"],
        "warmup_bars": 300,
        "compounding": True,
        "spread_mult": 1.3,
        "overrides": {},
    },
    {
        "exp_id": "full10yr_deployed_cap12",
        "iid": 6,
        "scope": "full_10yr",
        "modes": ["deployed"],
        "warmup_bars": 300,
        "compounding": True,
        "spread_mult": 1.0,
        "overrides": {"concurrency_cap": 12, "symbol_max_concurrent": 2},
    },
    # --- Wave-2 v5.0.12 Experiments ---
    {
        "exp_id": "v512_notaper_ccy4",
        "iid": 2,
        "default_accel": "tpu",
        "scope": "full_10yr",
        "modes": ["deployed"],
        "warmup_bars": 300,
        "compounding": True,
        "spread_mult": 1.0,
        "overrides": {
            "enable_lot_tapering": False,
            "max_net_currency_slots": 4,
            "max_gross_currency_slots": 6,
        },
        "exclude_strategies": (),
    },
    {
        "exp_id": "v512_notaper_ccy4_nocorrcd",
        "iid": 2,
        "default_accel": "tpu",
        "scope": "full_10yr",
        "modes": ["deployed"],
        "warmup_bars": 300,
        "compounding": True,
        "spread_mult": 1.0,
        "overrides": {
            "enable_lot_tapering": False,
            "max_net_currency_slots": 4,
            "max_gross_currency_slots": 6,
            "corr_timing_cooldown_minutes": 0,
            "corr_adverse_loss_pct": 50.0,
        },
        "exclude_strategies": (),
    },
    {
        "exp_id": "v512_notaper_ccy4_prune2",
        "iid": 6,
        "default_accel": "tpu",
        "scope": "full_10yr",
        "modes": ["deployed"],
        "warmup_bars": 300,
        "compounding": True,
        "spread_mult": 1.0,
        "overrides": {
            "enable_lot_tapering": False,
            "max_net_currency_slots": 4,
            "max_gross_currency_slots": 6,
        },
        "exclude_strategies": HFE_PRUNE2_IDS,
    },
    {
        "exp_id": "v512_shield_rank",
        "iid": 6,
        "default_accel": "tpu",
        "scope": "full_10yr",
        "modes": ["deployed"],
        "warmup_bars": 300,
        "compounding": True,
        "spread_mult": 1.0,
        "overrides": {
            "enabled": False,
            "enable_signal_ranking": True,
            "enable_lot_tapering": False,
            "enable_cluster_room_making": False,
        },
        "exclude_strategies": (),
    },
    {
        "exp_id": "v512_shield_prune2",
        "iid": 1,
        "default_accel": "tpu",
        "scope": "full_10yr",
        "modes": ["v502-shield"],
        "warmup_bars": 300,
        "compounding": True,
        "spread_mult": 1.0,
        "overrides": {},
        "exclude_strategies": HFE_PRUNE2_IDS,
    },
    {
        "exp_id": "v512_shield_stress13x",
        "iid": 5,
        "default_accel": "tpu",
        "scope": "full_10yr",
        "modes": ["v502-shield"],
        "warmup_bars": 300,
        "compounding": True,
        "spread_mult": 1.3,
        "overrides": {},
        "exclude_strategies": (),
    },
    {
        "exp_id": "v512_notaper_ccy4_stress13x",
        "iid": 2,
        "default_accel": "cpu",
        "scope": "full_10yr",
        "modes": ["deployed"],
        "warmup_bars": 300,
        "compounding": True,
        "spread_mult": 1.3,
        "overrides": {
            "enable_lot_tapering": False,
            "max_net_currency_slots": 4,
            "max_gross_currency_slots": 6,
        },
        "exclude_strategies": (),
    },
    {
        "exp_id": "v512_nonov18_shield",
        "iid": 6,
        "default_accel": "cpu",
        "scope": "full_10yr",
        "modes": ["v502-shield"],
        "warmup_bars": 300,
        "compounding": True,
        "spread_mult": 1.0,
        "overrides": {},
        "exclude_strategies": NON_OV18_EXCLUDE_IDS,
    },
)


# ---------------------------------------------------------------------------
# Reusable Pure Extended Audit Helpers (also embedded identically in Kaggle runner)
# ---------------------------------------------------------------------------
def _is_audit_forbidden_key(key: Any) -> bool:
    """Returns True when a key carries dollar or USD naming."""
    kl = str(key).strip().lower()
    return ("$" in kl) or ("usd" in kl) or ("dollar" in kl)


def _sanitize_audit_obj(obj: Any) -> Any:
    """Recursively converts objects into JSON-safe structures with zero '$' or USD keys."""
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return _sanitize_audit_obj(dataclasses.asdict(obj))
    if isinstance(obj, Mapping):
        out: Dict[str, Any] = {}
        for k, v in obj.items():
            if _is_audit_forbidden_key(k):
                continue
            out[str(k)] = _sanitize_audit_obj(v)
        return out
    if isinstance(obj, (list, tuple)):
        return [_sanitize_audit_obj(v) for v in obj]
    if isinstance(obj, str):
        return obj.replace("$", "") if "$" in obj else obj
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        fv = float(obj)
        if math.isinf(fv) and fv > 0.0:
            return 99.99
        return round(fv, 6) if math.isfinite(fv) else 0.0
    if isinstance(obj, Path):
        return str(obj).replace("$", "")
    return obj


def _extract_result_field(obj: Any, *names: str, default: Any = None) -> Any:
    """Safely extracts the first matching attribute or mapping key."""
    if obj is None:
        return default
    for name in names:
        if isinstance(obj, Mapping):
            if name in obj and obj[name] is not None:
                return obj[name]
        elif hasattr(obj, name):
            val = getattr(obj, name)
            if val is not None:
                return val
    return default


def _compute_r_curve_metrics(
    trades: Sequence[Mapping[str, Any]],
    years: float,
    risk_pct_per_r: float,
) -> Dict[str, Any]:
    """Computes pure R-multiple, Pip, fixed-1R %, and compounded % equity analytics."""
    n = len(trades)
    eff_years = max(float(years), 1.0 / 365.25) if n > 0 else max(0.0, float(years))
    if n == 0:
        return {
            "trades": 0,
            "wins": 0,
            "losses": 0,
            "win_rate_pct": 0.0,
            "years": round(eff_years, 6),
            "net_pips": 0.0,
            "gross_gain_pips": 0.0,
            "gross_loss_pips": 0.0,
            "exp_pips": 0.0,
            "profit_factor_pips": 0.0,
            "max_dd_pips": 0.0,
            "total_r": 0.0,
            "ann_r": 0.0,
            "max_dd_r": 0.0,
            "calmar_r": 0.0,
            "exp_r": 0.0,
            "profit_factor_r": 0.0,
            "sharpe": 0.0,
            "sortino": 0.0,
            "risk_pct_per_r": round(float(risk_pct_per_r), 4),
            "implied_fixed_return_pct": 0.0,
            "implied_fixed_max_dd_pct": 0.0,
            "compounded_return_pct": 0.0,
            "compounded_max_dd_pct": 0.0,
            "compounded_ann_return_pct": 0.0,
            "compounded_calmar": 0.0,
        }

    ordered = sorted(
        trades,
        key=lambda t: (
            int(t.get("exit_time_ms", 0)),
            int(t.get("entry_time_ms", 0)),
            str(t.get("trade_id", "")),
        ),
    )
    r_arr = np.array([float(t.get("r_multiple", 0.0)) for t in ordered], dtype=np.float64)
    pips_arr = np.array([float(t.get("net_pips", 0.0)) for t in ordered], dtype=np.float64)

    wins = int(np.sum(r_arr > 0.0))
    losses = int(np.sum(r_arr < 0.0))
    win_rate_pct = (wins / float(n)) * 100.0

    net_pips = float(np.sum(pips_arr))
    gross_gain_pips = float(np.sum(pips_arr[pips_arr > 0.0]))
    gross_loss_pips = float(np.sum(np.abs(pips_arr[pips_arr < 0.0])))
    exp_pips = net_pips / float(n)
    if gross_loss_pips > 1e-9:
        pf_pips = gross_gain_pips / gross_loss_pips
    elif gross_gain_pips > 0.0:
        pf_pips = 99.99
    else:
        pf_pips = 0.0

    cum_pips = np.cumsum(pips_arr)
    peaks_pips = np.maximum.accumulate(np.concatenate(([0.0], cum_pips)))[1:]
    max_dd_pips = float(np.max(peaks_pips - cum_pips))

    total_r = float(np.sum(r_arr))
    ann_r = total_r / eff_years
    cum_r = np.cumsum(r_arr)
    peaks_r = np.maximum.accumulate(np.concatenate(([0.0], cum_r)))[1:]
    max_dd_r = float(np.max(peaks_r - cum_r))

    if max_dd_r > 1e-9:
        calmar_r = ann_r / max_dd_r
    elif ann_r > 0.0:
        calmar_r = min(99.99, ann_r)
    else:
        calmar_r = 0.0

    exp_r = total_r / float(n)
    gross_gain_r = float(np.sum(r_arr[r_arr > 0.0]))
    gross_loss_r = float(np.sum(np.abs(r_arr[r_arr < 0.0])))
    if gross_loss_r > 1e-9:
        profit_factor_r = gross_gain_r / gross_loss_r
    elif gross_gain_r > 0.0:
        profit_factor_r = 99.99
    else:
        profit_factor_r = 0.0

    sharpe = 0.0
    sortino = 0.0
    if n >= 2:
        std_r = float(np.std(r_arr, ddof=1))
        if std_r > 1e-6:
            sharpe = exp_r / std_r
        down_r = np.minimum(0.0, r_arr)
        down_dev = float(np.sqrt(np.mean(down_r * down_r)))
        if down_dev > 1e-6:
            sortino = exp_r / down_dev
        elif exp_r > 0.0:
            sortino = min(99.99, exp_r / 0.05)

    rpct = float(risk_pct_per_r)
    rfrac = rpct / 100.0
    implied_fixed_return_pct = total_r * rpct
    implied_fixed_max_dd_pct = max_dd_r * rpct

    eq = 1.0
    peak_eq = 1.0
    max_dd_frac = 0.0
    for r_val in r_arr:
        eq = max(1e-9, eq * (1.0 + float(r_val) * rfrac))
        if eq > peak_eq:
            peak_eq = eq
        dd_frac = (peak_eq - eq) / peak_eq
        if dd_frac > max_dd_frac:
            max_dd_frac = dd_frac

    comp_ret_pct = (eq - 1.0) * 100.0
    comp_dd_pct = max_dd_frac * 100.0
    comp_ann_pct = ((eq ** (1.0 / eff_years)) - 1.0) * 100.0 if eq > 0.0 else -100.0
    if comp_dd_pct > 1e-9:
        comp_calmar = comp_ann_pct / comp_dd_pct
    elif comp_ann_pct > 0.0:
        comp_calmar = min(99.99, comp_ann_pct)
    else:
        comp_calmar = 0.0

    return {
        "trades": int(n),
        "wins": wins,
        "losses": losses,
        "win_rate_pct": round(win_rate_pct, 2),
        "years": round(eff_years, 6),
        "net_pips": round(net_pips, 4),
        "gross_gain_pips": round(gross_gain_pips, 4),
        "gross_loss_pips": round(gross_loss_pips, 4),
        "exp_pips": round(exp_pips, 4),
        "profit_factor_pips": round(pf_pips, 4),
        "max_dd_pips": round(max_dd_pips, 4),
        "total_r": round(total_r, 6),
        "ann_r": round(ann_r, 6),
        "max_dd_r": round(max_dd_r, 6),
        "calmar_r": round(calmar_r, 6),
        "exp_r": round(exp_r, 6),
        "profit_factor_r": round(profit_factor_r, 6),
        "sharpe": round(sharpe, 6),
        "sortino": round(sortino, 6),
        "risk_pct_per_r": round(rpct, 4),
        "implied_fixed_return_pct": round(implied_fixed_return_pct, 4),
        "implied_fixed_max_dd_pct": round(implied_fixed_max_dd_pct, 4),
        "compounded_return_pct": round(comp_ret_pct, 4),
        "compounded_max_dd_pct": round(comp_dd_pct, 4),
        "compounded_ann_return_pct": round(comp_ann_pct, 4),
        "compounded_calmar": round(comp_calmar, 6),
    }


def _compute_concurrency_metrics(
    trades: Sequence[Mapping[str, Any]],
    era_years_map: Optional[Mapping[str, float]],
    per_strategy_rows: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    """Computes strategy utilization, tapering stats, and exact sweep-line concurrency."""
    if per_strategy_rows:
        active_strategies_count = sum(1 for r in per_strategy_rows if int(r.get("trades", 0)) > 0)
        total_strategies_count = len(per_strategy_rows)
    else:
        active_ids = {str(t.get("strategy_id", "")) for t in trades if t.get("strategy_id")}
        active_strategies_count = len(active_ids)
        total_strategies_count = active_strategies_count

    if not trades:
        return {
            "active_strategies_count": int(active_strategies_count),
            "total_strategies_count": int(total_strategies_count),
            "avg_smart_lot_scale": 1.0,
            "tapered_entries_pct": 0.0,
            "peak_concurrent_open": 0,
            "avg_concurrent_open": 0.0,
        }

    scales = [float(t.get("smart_lot_scale", 1.0)) for t in trades]
    avg_smart_lot_scale = sum(scales) / float(len(scales))
    tapered_entries_pct = 100.0 * sum(1 for sc in scales if sc < 0.999) / float(len(scales))

    events: List[Tuple[int, int]] = []
    zero_dur_times: Dict[int, int] = {}
    min_e: Optional[int] = None
    max_x: Optional[int] = None

    for t in trades:
        e_ms = int(t.get("entry_time_ms", 0))
        x_ms = int(t.get("exit_time_ms", e_ms))
        if x_ms < e_ms:
            x_ms = e_ms
        if min_e is None or e_ms < min_e:
            min_e = e_ms
        if max_x is None or x_ms > max_x:
            max_x = x_ms
        if x_ms > e_ms:
            events.append((e_ms, 1))
            events.append((x_ms, -1))
        else:
            zero_dur_times[e_ms] = zero_dur_times.get(e_ms, 0) + 1

    # Process closes (-1) before opens (+1) at identical timestamps.
    events.sort(key=lambda ev: (ev[0], ev[1]))
    cur_open = 0
    peak_open = 0
    total_open_ms = 0
    prev_ts: Optional[int] = None
    idx_ev = 0
    n_ev = len(events)

    while idx_ev < n_ev:
        ts_cur = events[idx_ev][0]
        if prev_ts is not None and ts_cur > prev_ts and cur_open > 0:
            total_open_ms += cur_open * (ts_cur - prev_ts)
        while idx_ev < n_ev and events[idx_ev][0] == ts_cur:
            cur_open += events[idx_ev][1]
            idx_ev += 1
        z_here = zero_dur_times.pop(ts_cur, 0)
        if cur_open + z_here > peak_open:
            peak_open = cur_open + z_here
        prev_ts = ts_cur

    for z_cnt in zero_dur_times.values():
        if z_cnt > peak_open:
            peak_open = z_cnt

    era_span_ms = sum(max(0.0, float(v)) * 365.25 * 86_400_000.0 for v in (era_years_map or {}).values())
    if era_span_ms <= 0.0 and min_e is not None and max_x is not None and max_x > min_e:
        era_span_ms = float(max_x - min_e)
    avg_open = (float(total_open_ms) / era_span_ms) if era_span_ms > 0.0 else 0.0

    return {
        "active_strategies_count": int(active_strategies_count),
        "total_strategies_count": int(total_strategies_count),
        "avg_smart_lot_scale": round(avg_smart_lot_scale, 6),
        "tapered_entries_pct": round(tapered_entries_pct, 4),
        "peak_concurrent_open": int(peak_open),
        "avg_concurrent_open": round(avg_open, 6),
    }


def compute_extended_mode_audit(
    result: Any,
    holdout_bounds_by_era: Mapping[str, Any],
    era_years_map: Mapping[str, float],
    settings_meta: Mapping[str, Any],
) -> Dict[str, Any]:
    """
    Computes pure R-curve, Holdout-vs-Discovery split, exit-reason, and sweep-line
    concurrency analytics for a single simulation `BacktestResult` (zero `$` output).
    """
    mode = str(_extract_result_field(result, "mode", default=(settings_meta or {}).get("mode", "deployed")))
    mode_l = mode.strip().lower()
    if "risk_pct_per_r" in (settings_meta or {}):
        risk_pct_per_r = float(settings_meta["risk_pct_per_r"])
    else:
        risk_pct_per_r = 0.75 if mode_l == "v500-raw" else 0.25

    raw_trades = list(_extract_result_field(result, "trades", default=[]) or [])
    trades: List[Dict[str, Any]] = []
    for item in raw_trades:
        if dataclasses.is_dataclass(item) and not isinstance(item, type):
            trades.append(dataclasses.asdict(item))
        elif isinstance(item, Mapping):
            trades.append(dict(item))

    trades.sort(
        key=lambda t: (
            int(t.get("exit_time_ms", 0)),
            int(t.get("entry_time_ms", 0)),
            str(t.get("trade_id", "")),
        )
    )

    norm_bounds: Dict[str, Tuple[int, int]] = {}
    holdout_years_by_era: Dict[str, float] = {}
    for ename, bnd in (holdout_bounds_by_era or {}).items():
        if isinstance(bnd, Mapping):
            lo_ms = int(bnd.get("min_close_ms", bnd.get("min_ms", 0)))
            hi_ms = int(bnd.get("max_close_ms", bnd.get("max_ms", -1)))
        elif isinstance(bnd, (list, tuple)) and len(bnd) >= 2:
            lo_ms = int(bnd[0])
            hi_ms = int(bnd[1])
        else:
            continue
        if hi_ms >= lo_ms:
            norm_bounds[str(ename)] = (lo_ms, hi_ms)
            if hi_ms > lo_ms:
                holdout_years_by_era[str(ename)] = float(hi_ms - lo_ms) / (365.25 * 86_400_000.0)

    full_years = sum(max(0.0, float(v)) for v in (era_years_map or {}).values())
    if full_years <= 0.0 and trades:
        min_e = min(int(t.get("entry_time_ms", 0)) for t in trades)
        max_x = max(int(t.get("exit_time_ms", 0)) for t in trades)
        full_years = max(float(max_x - min_e) / (365.25 * 86_400_000.0), 1.0 / 365.25)

    holdout_years = sum(holdout_years_by_era.values())
    era15_trades: List[Dict[str, Any]] = []
    era21_trades: List[Dict[str, Any]] = []
    holdout_trades: List[Dict[str, Any]] = []
    holdout15_trades: List[Dict[str, Any]] = []
    holdout21_trades: List[Dict[str, Any]] = []
    disc_trades: List[Dict[str, Any]] = []

    for t in trades:
        era = str(t.get("era_name", ""))
        e_ms = int(t.get("entry_time_ms", -1))
        if era == "era_2015_2019":
            era15_trades.append(t)
        elif era == "era_2021_2026":
            era21_trades.append(t)

        bnd = norm_bounds.get(era)
        in_hold = (bnd is not None) and (bnd[0] <= e_ms <= bnd[1])
        if in_hold:
            holdout_trades.append(t)
            if era == "era_2015_2019":
                holdout15_trades.append(t)
            elif era == "era_2021_2026":
                holdout21_trades.append(t)
        else:
            disc_trades.append(t)

    def _fallback_span_years(sub: Sequence[Mapping[str, Any]]) -> float:
        if not sub:
            return 0.0
        lo = min(int(t.get("entry_time_ms", 0)) for t in sub)
        hi = max(int(t.get("exit_time_ms", 0)) for t in sub)
        return max(float(hi - lo) / (365.25 * 86_400_000.0), 1.0 / 365.25)

    era15_years = float((era_years_map or {}).get("era_2015_2019", 0.0)) or _fallback_span_years(era15_trades)
    era21_years = float((era_years_map or {}).get("era_2021_2026", 0.0)) or _fallback_span_years(era21_trades)
    eff_holdout_years = holdout_years if holdout_years > 0.0 else _fallback_span_years(holdout_trades)
    disc_years = max(0.0, full_years - holdout_years)
    if disc_trades and disc_years <= 1e-6:
        disc_years = _fallback_span_years(disc_trades)

    full_period_metrics = _compute_r_curve_metrics(trades, full_years, risk_pct_per_r)
    splits: Dict[str, Any] = {
        "full_period": full_period_metrics,
        "era_2015_2019": _compute_r_curve_metrics(era15_trades, era15_years, risk_pct_per_r),
        "era_2021_2026": _compute_r_curve_metrics(era21_trades, era21_years, risk_pct_per_r),
        "blind_holdout": _compute_r_curve_metrics(holdout_trades, eff_holdout_years, risk_pct_per_r),
        "discovery_only": _compute_r_curve_metrics(disc_trades, disc_years, risk_pct_per_r),
        "blind_holdout_2015_2019": _compute_r_curve_metrics(
            holdout15_trades,
            holdout_years_by_era.get("era_2015_2019", 0.0) or _fallback_span_years(holdout15_trades),
            risk_pct_per_r,
        ),
        "blind_holdout_2021_2026": _compute_r_curve_metrics(
            holdout21_trades,
            holdout_years_by_era.get("era_2021_2026", 0.0) or _fallback_span_years(holdout21_trades),
            risk_pct_per_r,
        ),
    }

    exit_counts: Dict[str, int] = {}
    for t in trades:
        reason = str(t.get("exit_reason") or "UNKNOWN")
        exit_counts[reason] = exit_counts.get(reason, 0) + 1
    exit_reasons = dict(sorted(exit_counts.items(), key=lambda kv: (-kv[1], kv[0])))

    per_strategy = list(_extract_result_field(result, "per_strategy", default=[]) or [])
    per_symbol = list(_extract_result_field(result, "per_symbol", default=[]) or [])
    groups = dict(_extract_result_field(result, "groups", default={}) or {})
    guard_audit = dict(_extract_result_field(result, "guard_audit", default={}) or {})

    concurrency = _compute_concurrency_metrics(trades, era_years_map, per_strategy)

    settings_out = dict(settings_meta or {})
    if "exclude_strategies" not in settings_out:
        res_cfg = _extract_result_field(result, "config", default=None)
        cfg_excl = _extract_result_field(res_cfg, "exclude_strategies", default=())
        settings_out["exclude_strategies"] = [
            str(x).strip() for x in (cfg_excl or ()) if str(x).strip()
        ]

    return _sanitize_audit_obj({
        "mode": mode,
        "settings": settings_out,
        "r_curve": full_period_metrics,
        "splits": splits,
        "exit_reasons": exit_reasons,
        "concurrency": concurrency,
        "guard_audit": guard_audit,
        "groups": groups,
        "per_symbol": per_symbol,
        "per_strategy": per_strategy,
    })


def _build_embedded_audit_helpers_source() -> str:
    """Returns exact single-source-of-truth Python source for the audit helpers."""
    funcs = (
        _is_audit_forbidden_key,
        _sanitize_audit_obj,
        _extract_result_field,
        _compute_r_curve_metrics,
        _compute_concurrency_metrics,
        compute_extended_mode_audit,
    )
    return "\n\n".join(inspect.getsource(fn).rstrip() for fn in funcs)


# ---------------------------------------------------------------------------
# Kaggle Inner & Outer Script Templates
# ---------------------------------------------------------------------------
INNER_RUNNER_TEMPLATE = r'''#!/usr/bin/env python3
"""
TRD Deployed v5.0.11/v5.0.12 Standalone Cloud Campaign Runner (__EXP_ID__)
"""
from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import sys
_PKG_ROOT = os.environ.get("TRD_DEPLOYED_PKG_ROOT", "/tmp/deployed_v5_backtest")
if not sys.path or sys.path[0] != _PKG_ROOT:
    if _PKG_ROOT in sys.path:
        sys.path.remove(_PKG_ROOT)
    sys.path.insert(0, _PKG_ROOT)

from collections.abc import Mapping
from concurrent.futures import ProcessPoolExecutor
import dataclasses
import json
import math
import multiprocessing as mp
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

EXP_CONFIG: Dict[str, Any] = __EXP_CONFIG_REPR__
FX8_SYMBOLS: Tuple[str, ...] = __FX8_SYMBOLS_REPR__
ERAS: Tuple[str, str] = ("era_2015_2019", "era_2021_2026")
_WEEK_RE = re.compile(r"^week[_-]?(\d+)(?:[._-]|$)", re.IGNORECASE)


def _extract_week_num(path: Path) -> Optional[int]:
    m = _WEEK_RE.match(path.stem)
    return int(m.group(1)) if m else None


def _is_holdout_week(era_name: str, wk: int) -> bool:
    if era_name == "era_2015_2019":
        return 81 <= wk <= 180
    if era_name == "era_2021_2026":
        return 101 <= wk <= 200
    return False


def _include_week_for_scope(scope: str, era_name: str, wk: int) -> bool:
    if scope == "full_10yr":
        return True
    if scope == "holdout_isolated":
        if era_name == "era_2015_2019":
            return 79 <= wk <= 180
        if era_name == "era_2021_2026":
            return 99 <= wk <= 200
    raise ValueError(f"Unsupported experiment scope={scope!r}")


def _locate_fx_symbol_dirs(k_in: Path, symbols: Sequence[str]) -> Dict[str, Path]:
    want = set(symbols)
    found: Dict[str, Path] = {}
    shard_roots: List[Path] = []
    if k_in.is_dir():
        for p in sorted(k_in.iterdir()):
            if p.is_dir() and "trd-10yr-ticks-shard" in p.name.lower():
                shard_roots.append(p)
        hub_dir = k_in / "datasets" / "devchaudharyyy2"
        if hub_dir.is_dir():
            for p in sorted(hub_dir.glob("trd-10yr-ticks-shard-*")):
                if p.is_dir():
                    shard_roots.append(p)
        ds_root = k_in / "datasets"
        if ds_root.is_dir():
            for p in sorted(ds_root.glob("*/*")):
                if p.is_dir() and "trd-10yr-ticks-shard" in p.name.lower():
                    shard_roots.append(p)

    for shard_dir in shard_roots:
        for sym_dir in sorted(shard_dir.iterdir()):
            if not sym_dir.is_dir():
                continue
            sym_u = sym_dir.name.strip().upper()
            if sym_u not in want or sym_u in found:
                continue
            if (sym_dir / "era_2015_2019").is_dir() and (sym_dir / "era_2021_2026").is_dir():
                found[sym_u] = sym_dir
            elif (sym_dir / sym_u / "era_2015_2019").is_dir() and (sym_dir / sym_u / "era_2021_2026").is_dir():
                found[sym_u] = sym_dir / sym_u

    if len(found) < len(want) and k_in.is_dir():
        for era15 in sorted(k_in.rglob("era_2015_2019")):
            if not era15.is_dir():
                continue
            parent = era15.parent
            sym_u = parent.name.strip().upper()
            if sym_u in want and sym_u not in found and (parent / "era_2021_2026").is_dir():
                found[sym_u] = parent

    missing = [s for s in symbols if s not in found]
    if missing:
        raise FileNotFoundError(f"Missing FX symbol vault dirs under {k_in}: {missing}")
    return found


__AUDIT_HELPERS_SOURCE__


def main() -> int:
    k_in = Path(os.environ.get("TRD_KAGGLE_INPUT_DIR", "/kaggle/input"))
    out_dir = Path(os.environ.get("TRD_KAGGLE_WORKING_DIR", "/kaggle/working"))
    out_dir.mkdir(parents=True, exist_ok=True)
    os.chdir(_PKG_ROOT)

    # Decode weekly parquets in parallel via spawn BEFORE importing Numba/simulator.
    from engine.data_loader import (
        SymbolEraDataset,
        _finalize_m15_bars,
        _resolve_pip_size,
        load_m15_bars_from_file,
    )

    sym_dirs = _locate_fx_symbol_dirs(k_in, FX8_SYMBOLS)
    scope = str(EXP_CONFIG["scope"])
    spread_mult = float(EXP_CONFIG.get("spread_mult", 1.0))

    tasks_meta: List[Tuple[str, str, int]] = []
    task_paths: List[Path] = []
    task_syms: List[str] = []
    task_pss: List[float] = []

    for sym in FX8_SYMBOLS:
        ps = float(_resolve_pip_size(sym))
        sdir = sym_dirs[sym]
        for era_name in ERAS:
            edir = sdir / era_name
            week_files: List[Tuple[int, Path]] = []
            for fp in sorted(edir.iterdir()):
                if not fp.is_file() or fp.suffix.lower() != ".parquet":
                    continue
                wk = _extract_week_num(fp)
                if wk is None:
                    continue
                if _include_week_for_scope(scope, era_name, wk):
                    week_files.append((wk, fp))
            week_files.sort(key=lambda item: item[0])
            if not week_files:
                raise FileNotFoundError(f"No matching weekly parquets for {sym}/{era_name} scope={scope}")
            for wk, fp in week_files:
                tasks_meta.append((sym, era_name, wk))
                task_paths.append(fp)
                task_syms.append(sym)
                task_pss.append(ps)

    max_workers = min(16, os.cpu_count() or 4)
    print(
        f"[{EXP_CONFIG['exp_id']}] Decoding {len(task_paths)} weekly parquets "
        f"across {len(FX8_SYMBOLS)} FX pairs (workers={max_workers}, spawn)...",
        flush=True,
    )
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=max_workers, mp_context=ctx) as pool:
        decoded_frames = list(pool.map(load_m15_bars_from_file, task_paths, task_syms, task_pss, chunksize=8))

    grouped_frames: Dict[Tuple[str, str], List[pd.DataFrame]] = {}
    holdout_bounds_by_era: Dict[str, List[int]] = {}
    for (sym, era_name, wk), df_part in zip(tasks_meta, decoded_frames):
        if df_part is None or df_part.empty:
            continue
        grouped_frames.setdefault((sym, era_name), []).append(df_part)
        if _is_holdout_week(era_name, wk):
            lo_ms = int(df_part["close_time_ms"].iloc[0])
            hi_ms = int(df_part["close_time_ms"].iloc[-1])
            if era_name not in holdout_bounds_by_era:
                holdout_bounds_by_era[era_name] = [lo_ms, hi_ms]
            else:
                holdout_bounds_by_era[era_name][0] = min(holdout_bounds_by_era[era_name][0], lo_ms)
                holdout_bounds_by_era[era_name][1] = max(holdout_bounds_by_era[era_name][1], hi_ms)

    datasets: Dict[str, List[SymbolEraDataset]] = {sym: [] for sym in FX8_SYMBOLS}
    era_span_ms: Dict[str, List[int]] = {}
    total_bars = 0

    for sym in FX8_SYMBOLS:
        ps = float(_resolve_pip_size(sym))
        for era_name in ERAS:
            parts = grouped_frames.get((sym, era_name), [])
            if not parts:
                raise RuntimeError(f"0 M15 bars decoded for {sym}/{era_name}")
            combined = parts[0].copy() if len(parts) == 1 else _finalize_m15_bars(pd.concat(parts), pip_size=ps)
            if abs(spread_mult - 1.0) > 1e-9:
                combined["spread_pips"] = combined["spread_pips"].to_numpy(dtype=np.float64) * spread_mult
            total_bars += len(combined)
            c_lo = int(combined["close_time_ms"].iloc[0])
            c_hi = int(combined["close_time_ms"].iloc[-1])
            if era_name not in era_span_ms:
                era_span_ms[era_name] = [c_lo, c_hi]
            else:
                era_span_ms[era_name][0] = min(era_span_ms[era_name][0], c_lo)
                era_span_ms[era_name][1] = max(era_span_ms[era_name][1], c_hi)

            datasets[sym].append(
                SymbolEraDataset(
                    symbol=sym,
                    era_name=era_name,
                    m15_bars=combined,
                    source_desc=f"kaggle-10yr:{sym}/{era_name} ({len(parts)} weeks)",
                    source_bars_count=len(combined),
                )
            )

    era_years_map: Dict[str, float] = {
        ename: max(float(bounds[1] - bounds[0]) / (365.25 * 86_400_000.0), 1.0 / 365.25)
        for ename, bounds in era_span_ms.items()
    }
    print(
        f"[{EXP_CONFIG['exp_id']}] M15 bars ready: total={total_bars} | "
        f"era_years={ {k: round(v, 3) for k, v in era_years_map.items()} }",
        flush=True,
    )

    from engine.portfolio_simulator import DeployedFleetBacktester, SimulationConfig, run_ablation
    import run_deployed_backtest as rdb

    modes: List[str] = list(EXP_CONFIG["modes"])
    warmup_bars = int(EXP_CONFIG["warmup_bars"])
    compounding = bool(EXP_CONFIG["compounding"])
    overrides = dict(EXP_CONFIG.get("overrides") or {})
    exclude_strategies = tuple(
        str(x).strip()
        for x in (EXP_CONFIG.get("exclude_strategies") or ())
        if str(x).strip()
    )

    meta: Dict[str, Any] = {
        "exp_id": EXP_CONFIG["exp_id"],
        "scope": scope,
        "source": "files",
        "era": "all",
        "symbols": list(FX8_SYMBOLS),
        "eval_kernel": "fast",
        "warmup_bars": warmup_bars,
        "compounding": compounding,
        "include_ecn_friction": True,
        "spread_mult": spread_mult,
        "overrides": overrides,
        "exclude_strategies": list(exclude_strategies),
        "mode": modes[0] if len(modes) == 1 else "ablation",
    }

    if len(modes) == 1:
        mode_name = modes[0]
        sim_cfg = SimulationConfig(
            mode=mode_name,
            eval_kernel="fast",
            warmup_bars=warmup_bars,
            compounding=compounding,
            include_ecn_friction=True,
            close_open_at_era_end=True,
            config_overrides=overrides,
            symbols=list(FX8_SYMBOLS),
            exclude_strategies=exclude_strategies,
        )
        backtester = DeployedFleetBacktester(sim_cfg)
        res = backtester.run(datasets, symbols=list(FX8_SYMBOLS))
        print(rdb.render_console_scorecard(res, {**meta, "mode": mode_name}, show_all_strategies=True), flush=True)
        rdb._export_single_mode_artifacts(res, out_dir, {**meta, "mode": mode_name})
        results_by_mode = {mode_name: res}
    else:
        results_by_mode = run_ablation(
            datasets,
            symbols=list(FX8_SYMBOLS),
            modes=modes,
            eval_kernel="fast",
            warmup_bars=warmup_bars,
            compounding=compounding,
            include_ecn_friction=True,
            close_open_at_era_end=True,
            config_overrides=overrides,
            exclude_strategies=exclude_strategies,
        )
        dep_res = results_by_mode.get("deployed") or next(iter(results_by_mode.values()))
        print(rdb.render_console_scorecard(dep_res, {**meta, "mode": dep_res.mode}, show_all_strategies=True), flush=True)
        print(rdb.render_ablation_matrix(results_by_mode, meta), flush=True)
        rdb.export_ablation_artifacts(results_by_mode, out_dir, meta)

    ext_modes = {
        m: compute_extended_mode_audit(res, holdout_bounds_by_era, era_years_map, {**meta, "mode": m})
        for m, res in results_by_mode.items()
    }
    ext_payload = _sanitize_audit_obj({
        "exp_id": EXP_CONFIG["exp_id"],
        "scope": scope,
        "warmup_bars": warmup_bars,
        "compounding": compounding,
        "spread_mult": spread_mult,
        "overrides": overrides,
        "exclude_strategies": list(exclude_strategies),
        "holdout_bounds_by_era": holdout_bounds_by_era,
        "era_years": era_years_map,
        "modes": ext_modes,
    })
    ext_json = json.dumps(ext_payload, indent=2)
    if "$" in ext_json:
        ext_json = ext_json.replace("$", "")
    ext_path = out_dir / "deployment_extended_audit.json"
    ext_path.write_text(ext_json, encoding="utf-8")
    print(f"[{EXP_CONFIG['exp_id']}] Extended audit written to {ext_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''


OUTER_KERNEL_TEMPLATE = r'''#!/usr/bin/env python3
"""TRD Deployed v5.0.11/v5.0.12 Campaign: __EXP_ID__ (K__IID__ __ACCEL__)"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import base64
import shutil
import subprocess
import sys
import zlib
from pathlib import Path

INNER_RUNNER_B64 = __INNER_RUNNER_B64__


def _locate_deployed_pkg(k_in: Path) -> Path:
    candidates = [p for p in sorted(k_in.iterdir()) if p.is_dir()]
    ds_root = k_in / "datasets"
    if ds_root.is_dir():
        candidates.extend([p for p in sorted(ds_root.glob("*/*")) if p.is_dir()])
    for p in candidates:
        sub = p / "deployed_v5_backtest"
        if (sub / "run_deployed_backtest.py").is_file() and (sub / "engine" / "portfolio_simulator.py").is_file():
            return sub
    for p in sorted(k_in.rglob("deployed_v5_backtest")):
        if p.is_dir() and (p / "run_deployed_backtest.py").is_file():
            return p
    raise FileNotFoundError("Could not find deployed_v5_backtest in trd-10yr-code-sync under /kaggle/input")


def main() -> None:
    k_in = Path(os.environ.get("TRD_KAGGLE_INPUT_DIR", "/kaggle/input"))
    pkg_src = _locate_deployed_pkg(k_in)

    pkg_dst = Path("/tmp/deployed_v5_backtest")
    if pkg_dst.exists():
        shutil.rmtree(pkg_dst, ignore_errors=True)
    shutil.copytree(pkg_src, pkg_dst)

    if not sys.path or sys.path[0] != str(pkg_dst):
        sys.path.insert(0, str(pkg_dst))

    inner_py = Path("/tmp/_depv5_campaign_runner.py")
    inner_src = zlib.decompress(base64.b64decode(INNER_RUNNER_B64.encode("ascii"))).decode("utf-8")
    inner_py.write_text(inner_src, encoding="utf-8")

    env = os.environ.copy()
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    env["NUMEXPR_NUM_THREADS"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONPATH"] = str(pkg_dst)
    env["TRD_DEPLOYED_PKG_ROOT"] = str(pkg_dst)
    subprocess.run([sys.executable, "-u", str(inner_py)], check=True, env=env)


if __name__ == "__main__":
    main()
'''


# ---------------------------------------------------------------------------
# Dispatcher Helpers, Bundle Builder & Validator
# ---------------------------------------------------------------------------
def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = path.with_name(f".{path.name}.tmp.{os.getpid()}.{threading.get_ident()}")
    tmp_p.write_text(text, encoding="utf-8")
    os.replace(tmp_p, path)


def _atomic_write_json(path: Path, payload: Any, indent: int = 2) -> None:
    _atomic_write_text(path, json.dumps(payload, indent=indent))


def _assert_valid_account_iid(iid: int, context: str = "") -> None:
    iid_i = int(iid)
    if iid_i not in VALID_ACCOUNT_IIDS:
        raise AssertionError(
            f"Campaign must run on K1..K6 ({VALID_ACCOUNT_IIDS}); got iid={iid_i}"
            + (f" [{context}]" if context else "")
        )


def _assert_safe_symbols(symbols: Sequence[str]) -> List[str]:
    cleaned: List[str] = []
    seen = set()
    for raw in symbols:
        sym = str(raw).strip().upper().split(".", 1)[0]
        if sym in EXCLUDED_SYMBOLS:
            raise AssertionError(f"Excluded symbol {sym!r} is permanently forbidden.")
        if sym not in FX8_SYMBOLS:
            raise ValueError(f"Unsupported FX symbol {sym!r}; expected subset of {FX8_SYMBOLS}.")
        if sym not in seen:
            seen.add(sym)
            cleaned.append(sym)
    if not cleaned:
        raise ValueError("No valid FX symbols provided.")
    return cleaned


def _exp_tokens(exp_id: str) -> List[str]:
    tokens = [tok.lower() for tok in str(exp_id).strip().split("_") if tok.strip()]
    if not tokens or any(not re.match(r"^[a-z0-9]+$", tok) for tok in tokens):
        raise ValueError(f"exp_id={exp_id!r} must decompose into pure alphanumeric tokens.")
    return tokens


def _exp_slug(user: str, exp_id: str) -> str:
    tokens = _exp_tokens(exp_id)
    return f"{user}/trd-depv5-{'-'.join(tokens)}"


def _exp_title(exp_id: str) -> str:
    tokens = _exp_tokens(exp_id)
    return "TRD DEPV5 " + " ".join(tok.upper() for tok in tokens)


def _parse_experiments(expr: str = "") -> List[Dict[str, Any]]:
    by_id = {e["exp_id"]: dict(e) for e in CAMPAIGN_EXPERIMENTS}
    if not expr or not str(expr).strip():
        return [dict(e) for e in CAMPAIGN_EXPERIMENTS]
    out: List[Dict[str, Any]] = []
    seen = set()
    for tok in str(expr).split(","):
        eid = tok.strip()
        if not eid:
            continue
        if eid not in by_id:
            raise ValueError(f"Unknown experiment {eid!r}; expected one of {list(by_id.keys())}")
        if eid not in seen:
            seen.add(eid)
            out.append(by_id[eid])
    if not out:
        raise ValueError("No valid experiments selected.")
    return out


def _parse_accounts(accounts: str = "") -> Tuple[int, ...]:
    if not accounts or not str(accounts).strip():
        return VALID_ACCOUNT_IIDS
    seen = set()
    out: List[int] = []
    for tok in str(accounts).split(","):
        raw = tok.strip()
        if not raw:
            continue
        iid = int(raw)
        _assert_valid_account_iid(iid, "_parse_accounts")
        if iid not in seen:
            seen.add(iid)
            out.append(iid)
    return tuple(out) if out else VALID_ACCOUNT_IIDS


def _normalize_exclude_strategies(raw: Any) -> Tuple[str, ...]:
    """Normalizes strategy exclusion inputs into a deduplicated, order-preserving tuple."""
    if raw is None:
        return ()
    if isinstance(raw, str):
        items = [tok.strip() for tok in raw.split(",") if tok.strip()]
    elif isinstance(raw, Sequence) and not isinstance(raw, (bytes, bytearray)):
        items = [str(tok).strip() for tok in raw if str(tok).strip()]
    else:
        items = [str(tok).strip() for tok in raw if str(tok).strip()]
    seen = set()
    out: List[str] = []
    for sid in items:
        if sid not in seen:
            seen.add(sid)
            out.append(sid)
    return tuple(out)


def build_inner_runner_source(exp_cfg: Mapping[str, Any]) -> str:
    """Renders the self-contained Kaggle campaign runner Python source for `exp_cfg`."""
    helpers_src = _build_embedded_audit_helpers_source()
    cfg_clean = dict(exp_cfg)
    cfg_clean["exclude_strategies"] = _normalize_exclude_strategies(cfg_clean.get("exclude_strategies", ()))
    code = (
        INNER_RUNNER_TEMPLATE
        .replace("__EXP_ID__", str(cfg_clean["exp_id"]))
        .replace("__EXP_CONFIG_REPR__", repr(cfg_clean))
        .replace("__FX8_SYMBOLS_REPR__", repr(FX8_SYMBOLS))
        .replace("__AUDIT_HELPERS_SOURCE__", helpers_src)
    )
    ast.parse(code)
    return code


def build_campaign_kernel_bundle(
    exp_cfg: Mapping[str, Any],
    iid: int,
    accel: str = "tpu",
    *,
    work_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Builds and validates one Kaggle kernel bundle (`script` + `kernel-metadata.json`)."""
    iid_i = int(iid)
    _assert_valid_account_iid(iid_i, f"build_campaign_kernel_bundle {exp_cfg['exp_id']}")
    accel_l = str(accel).strip().lower()
    if accel_l not in VALID_ACCELS:
        raise ValueError(f"Unsupported accel={accel!r}; expected one of {VALID_ACCELS}")

    syms = _assert_safe_symbols(FX8_SYMBOLS)
    exp_id = str(exp_cfg["exp_id"])
    info = get_instance_info(iid_i)
    user = str(info["username"]).strip()
    slug = _exp_slug(user, exp_id)
    title = _exp_title(exp_id)

    inner_code = build_inner_runner_source(exp_cfg)
    inner_b64 = base64.b64encode(zlib.compress(inner_code.encode("utf-8"), level=9)).decode("ascii")

    wroot = work_dir if work_dir is not None else CAMPAIGN_SCRATCH_DIR
    kdir = wroot / f"k_{exp_id}_k{iid_i}_{accel_l}"
    kdir.mkdir(parents=True, exist_ok=True)
    py_name = f"depv5_{exp_id}.py"

    outer_code = (
        OUTER_KERNEL_TEMPLATE
        .replace("__EXP_ID__", exp_id)
        .replace("__IID__", str(iid_i))
        .replace("__ACCEL__", accel_l.upper())
        .replace("__INNER_RUNNER_B64__", repr(inner_b64))
    )
    ast.parse(outer_code)
    _atomic_write_text(kdir / py_name, outer_code)

    dataset_sources = get_10yr_datasets(
        iid_i,
        include_code_sync=True,
        include_disc_m15=False,
        symbols=list(syms),
    )
    for ds in dataset_sources:
        low_ds = ds.lower()
        if any(ex.lower() in low_ds for ex in EXCLUDED_SYMBOLS):
            raise AssertionError(f"Excluded asset reference in dataset_sources: {ds}")

    meta: Dict[str, Any] = {
        "id": slug,
        "title": title,
        "code_file": py_name,
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": False,
        "enable_tpu": accel_l == "tpu",
        "enable_internet": False,
        "dataset_sources": dataset_sources,
        "competition_sources": [],
        "kernel_sources": [],
    }
    if accel_l == "tpu":
        meta["machine_shape"] = "TpuV5E8"

    _atomic_write_json(kdir / "kernel-metadata.json", meta)
    exclude_strategies = _normalize_exclude_strategies(exp_cfg.get("exclude_strategies", ()))
    bundle = {
        "exp_id": exp_id,
        "iid": iid_i,
        "username": user,
        "accel": accel_l,
        "scope": exp_cfg["scope"],
        "modes": list(exp_cfg["modes"]),
        "warmup_bars": int(exp_cfg["warmup_bars"]),
        "compounding": bool(exp_cfg["compounding"]),
        "spread_mult": float(exp_cfg["spread_mult"]),
        "overrides": dict(exp_cfg["overrides"]),
        "exclude_strategies": exclude_strategies,
        "symbols": syms,
        "slug": slug,
        "title": title,
        "kdir": str(kdir),
        "py_file": str(kdir / py_name),
        "inner_code": inner_code,
        "meta": meta,
    }
    validate_campaign_kernel_bundle(bundle)
    return bundle


def validate_campaign_kernel_bundle(bundle: Mapping[str, Any]) -> None:
    """Validates AST, privacy, internet-off, title/slug, shards, K1..K6, and excluded symbols."""
    meta = dict(bundle["meta"])
    iid_i = int(bundle["iid"])
    _assert_valid_account_iid(iid_i, "validate_campaign_kernel_bundle")

    syms = _assert_safe_symbols(bundle.get("symbols", FX8_SYMBOLS))
    assert tuple(syms) == FX8_SYMBOLS, f"Expected exact 8 FX symbols, got {syms}"

    outer_code = Path(bundle["py_file"]).read_text(encoding="utf-8")
    ast.parse(outer_code)
    inner_code = str(bundle.get("inner_code", ""))
    if inner_code:
        ast.parse(inner_code)

    assert meta.get("is_private") is True, "is_private must be True"
    assert meta.get("enable_internet") is False, "enable_internet must be False"
    assert meta.get("enable_gpu") is False, "enable_gpu must be False"

    accel = str(bundle["accel"]).lower()
    if accel == "tpu":
        assert meta.get("enable_tpu") is True
        assert meta.get("machine_shape") == "TpuV5E8"
    elif accel == "cpu":
        assert meta.get("enable_tpu") is False
        assert "machine_shape" not in meta
    else:
        raise AssertionError(f"Unexpected accel={accel!r}")

    slug_parts = str(meta["id"]).split("/", 1)
    assert len(slug_parts) == 2
    slug_tail = slug_parts[1]
    title_slug = "-".join(str(meta["title"]).lower().split())
    assert title_slug == slug_tail, f"Title/slug mismatch: {title_slug!r} vs {slug_tail!r}"

    user = str(bundle["username"])
    ds = list(meta.get("dataset_sources", []))
    expected_shards = {
        "devchaudharyyy2/trd-10yr-ticks-shard-1",
        "devchaudharyyy2/trd-10yr-ticks-shard-4",
        "devchaudharyyy2/trd-10yr-ticks-shard-5",
        "devchaudharyyy2/trd-10yr-ticks-shard-6",
    }
    expected_sync = f"{user}/{CODE_SYNC_SLUG}"
    assert expected_shards.issubset(set(ds)), f"Missing expected FX8 shards in {ds}"
    assert expected_sync in ds, f"Missing code-sync dataset {expected_sync} in {ds}"
    assert len(ds) == 5, f"Expected exact 4 shards + code-sync (5 datasets), got {ds}"

    excl = _normalize_exclude_strategies(bundle.get("exclude_strategies", ()))
    for sid in excl:
        for ex in EXCLUDED_SYMBOLS:
            assert ex.lower() not in sid.lower(), f"Excluded symbol {ex} in exclude_strategies: {sid}"

    full_blob = (json.dumps(meta) + "\n" + outer_code + "\n" + inner_code).lower()
    for ex in EXCLUDED_SYMBOLS:
        assert ex.lower() not in full_blob, f"Excluded symbol {ex} leaked into bundle"


# ---------------------------------------------------------------------------
# Dry-Run, Parallel Push (TPU -> CPU Fallback), Status, Harvest
# ---------------------------------------------------------------------------
def _resolve_plan_items(
    experiments: str = "",
    accounts: str = "",
    cpu_only: bool = False,
) -> List[Tuple[Dict[str, Any], int, str]]:
    exps = _parse_experiments(experiments)
    allowed_iids = _parse_accounts(accounts)
    use_override = bool(accounts and any(t.strip() for t in str(accounts).split(",")))
    plan: List[Tuple[Dict[str, Any], int, str]] = []
    for idx, exp in enumerate(exps):
        iid = allowed_iids[idx % len(allowed_iids)] if use_override else int(exp["iid"])
        _assert_valid_account_iid(iid, f"plan {exp['exp_id']}")
        accel = "cpu" if cpu_only else str(exp.get("default_accel", "tpu")).strip().lower()
        if accel not in VALID_ACCELS:
            raise ValueError(f"Unsupported default_accel={accel!r} for experiment {exp['exp_id']!r}")
        plan.append((exp, iid, accel))
    return plan


def dry_run_campaign(
    *,
    experiments: str = "",
    accounts: str = "",
    cpu_only: bool = False,
    work_dir: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    plan = _resolve_plan_items(experiments=experiments, accounts=accounts, cpu_only=cpu_only)
    bundles: List[Dict[str, Any]] = []
    for exp_cfg, iid, accel in plan:
        b = build_campaign_kernel_bundle(exp_cfg, iid=iid, accel=accel, work_dir=work_dir)
        bundles.append(b)
        print(
            f"[DRY-RUN OK] K{iid} {accel.upper():<3} {b['exp_id']:<28} | "
            f"scope={b['scope']:<16} | modes={b['modes']} | warmup={b['warmup_bars']} | "
            f"excl={len(b['exclude_strategies'])} | slug={b['slug']} | datasets={len(b['meta']['dataset_sources'])}",
            flush=True,
        )
    return bundles


def _run_kaggle_push(iid: int, kdir: Path) -> Tuple[bool, str]:
    _assert_valid_account_iid(iid, "_run_kaggle_push")
    res = run_kaggle_cli(iid, ["kernels", "push", "-p", str(kdir)], check=False, capture_output=True)
    combined = "\n".join(s.strip() for s in (res.stdout, res.stderr) if s and s.strip())
    out = (res.stdout or res.stderr or "").strip()
    low = combined.lower()
    ok = (
        (res.returncode == 0)
        and ("kernel push error" not in low)
        and ("error:" not in low)
        and ("not valid dataset sources" not in low)
        and ("could not be added to the kernel" not in low)
    )
    return ok, (out if ok else (combined or out))


def _save_dispatch_manifest(dispatched: List[Dict[str, Any]], partial: bool = False) -> Path:
    CAMPAIGN_SCRATCH_DIR.mkdir(parents=True, exist_ok=True)
    order_map = {e["exp_id"]: i for i, e in enumerate(CAMPAIGN_EXPERIMENTS)}
    if partial and DISPATCH_MANIFEST_PATH.is_file():
        try:
            existing = json.loads(DISPATCH_MANIFEST_PATH.read_text(encoding="utf-8"))
        except Exception:
            existing = []
        if isinstance(existing, list):
            by_id = {
                str(r["exp_id"]): r
                for r in existing
                if isinstance(r, dict) and r.get("exp_id")
            }
            for r in dispatched:
                by_id[str(r["exp_id"])] = r
            merged = sorted(by_id.values(), key=lambda r: order_map.get(str(r.get("exp_id", "")), 999))
            _atomic_write_json(DISPATCH_MANIFEST_PATH, merged)
            return DISPATCH_MANIFEST_PATH

    ordered = sorted(dispatched, key=lambda r: order_map.get(str(r.get("exp_id", "")), 999))
    _atomic_write_json(DISPATCH_MANIFEST_PATH, ordered)
    return DISPATCH_MANIFEST_PATH


def _load_dispatch_manifest(experiments: str = "") -> List[Dict[str, Any]]:
    want = {e["exp_id"] for e in _parse_experiments(experiments)} if experiments.strip() else None
    if DISPATCH_MANIFEST_PATH.is_file():
        items = json.loads(DISPATCH_MANIFEST_PATH.read_text(encoding="utf-8"))
    else:
        items = []
        for exp in CAMPAIGN_EXPERIMENTS:
            iid = int(exp["iid"])
            user = str(get_instance_info(iid)["username"]).strip()
            items.append({
                "exp_id": exp["exp_id"],
                "iid": iid,
                "username": user,
                "accel": str(exp.get("default_accel", "tpu")).strip().lower(),
                "slug": _exp_slug(user, exp["exp_id"]),
                "scope": exp["scope"],
                "modes": list(exp["modes"]),
                "exclude_strategies": list(_normalize_exclude_strategies(exp.get("exclude_strategies", ()))),
            })
    if want is not None:
        items = [it for it in items if str(it.get("exp_id")) in want]
    return items


def push_campaign(
    *,
    experiments: str = "",
    accounts: str = "",
    skip_sync: bool = False,
    cpu_only: bool = False,
) -> List[Dict[str, Any]]:
    plan = _resolve_plan_items(experiments=experiments, accounts=accounts, cpu_only=cpu_only)
    fb_iids = _parse_accounts(accounts)

    if not skip_sync:
        sync_iids = sorted(set(fb_iids) | {iid for _, iid, _ in plan})
        for iid in sync_iids:
            _assert_valid_account_iid(iid, "sync_all_accounts")
        rc = sync_all_accounts(sync_iids)
        if rc != 0:
            raise RuntimeError(f"sync_all_accounts({sync_iids}) failed with rc={rc}")

    by_iid: Dict[int, List[Tuple[Dict[str, Any], int, str]]] = {}
    for exp_cfg, iid, accel in plan:
        by_iid.setdefault(iid, []).append((exp_cfg, iid, accel))

    acct_locks = {iid: threading.Lock() for iid in (set(fb_iids) | set(by_iid.keys()))}
    dispatched: List[Dict[str, Any]] = []
    needs_fallback: List[Tuple[Dict[str, Any], int, str, str]] = []

    def _run_acct_primary(acct_items: List[Tuple[Dict[str, Any], int, str]]) -> Tuple[List[Dict[str, Any]], List[Tuple[Dict[str, Any], int, str, str]]]:
        ok_l: List[Dict[str, Any]] = []
        fail_l: List[Tuple[Dict[str, Any], int, str, str]] = []
        for exp_cfg, iid, accel in acct_items:
            bundle = build_campaign_kernel_bundle(exp_cfg, iid=iid, accel=accel)
            with acct_locks[iid]:
                ok, out = _run_kaggle_push(iid, Path(bundle["kdir"]))
            print(f"[PUSH K{iid} {accel.upper():<3} {bundle['exp_id']:<28}] ok={ok} | {out}", flush=True)
            if ok:
                ok_l.append({
                    "exp_id": bundle["exp_id"],
                    "iid": iid,
                    "username": bundle["username"],
                    "accel": accel,
                    "slug": bundle["slug"],
                    "scope": bundle["scope"],
                    "modes": bundle["modes"],
                    "warmup_bars": bundle["warmup_bars"],
                    "compounding": bundle["compounding"],
                    "spread_mult": bundle["spread_mult"],
                    "overrides": bundle["overrides"],
                    "exclude_strategies": list(bundle.get("exclude_strategies", ())),
                })
            else:
                fail_l.append((exp_cfg, iid, accel, out))
        return ok_l, fail_l

    with ThreadPoolExecutor(max_workers=max(1, len(by_iid))) as pool:
        futs = [pool.submit(_run_acct_primary, by_iid[k]) for k in sorted(by_iid)]
        for fut in futs:
            ok_l, fail_l = fut.result()
            dispatched.extend(ok_l)
            needs_fallback.extend(fail_l)

    errors: List[Tuple[str, Exception]] = []
    if needs_fallback:
        for exp_cfg, orig_iid, orig_accel, last_out in needs_fallback:
            candidates: List[Tuple[int, str]] = []
            if not cpu_only:
                if orig_accel == "tpu":
                    if orig_iid in fb_iids:
                        candidates.append((orig_iid, "cpu"))
                    for fb_iid in fb_iids:
                        if fb_iid != orig_iid:
                            candidates.append((fb_iid, "tpu"))
                    for fb_iid in fb_iids:
                        if fb_iid != orig_iid:
                            candidates.append((fb_iid, "cpu"))
                else:
                    for fb_iid in fb_iids:
                        if fb_iid != orig_iid:
                            candidates.append((fb_iid, "cpu"))
                    for fb_iid in fb_iids:
                        if fb_iid != orig_iid:
                            candidates.append((fb_iid, "tpu"))
            else:
                for fb_iid in fb_iids:
                    if fb_iid != orig_iid:
                        candidates.append((fb_iid, "cpu"))

            succeeded = False
            for fb_iid, fb_accel in candidates:
                bundle = build_campaign_kernel_bundle(exp_cfg, iid=fb_iid, accel=fb_accel)
                with acct_locks[fb_iid]:
                    ok, out = _run_kaggle_push(fb_iid, Path(bundle["kdir"]))
                last_out = out
                print(
                    f"  [FALLBACK K{fb_iid} {fb_accel.upper():<3} {bundle['exp_id']:<28}] ok={ok} | {out}",
                    flush=True,
                )
                if ok:
                    dispatched.append({
                        "exp_id": bundle["exp_id"],
                        "iid": fb_iid,
                        "username": bundle["username"],
                        "accel": fb_accel,
                        "slug": bundle["slug"],
                        "scope": bundle["scope"],
                        "modes": bundle["modes"],
                        "warmup_bars": bundle["warmup_bars"],
                        "compounding": bundle["compounding"],
                        "spread_mult": bundle["spread_mult"],
                        "overrides": bundle["overrides"],
                        "exclude_strategies": list(bundle.get("exclude_strategies", ())),
                    })
                    succeeded = True
                    break
            if not succeeded:
                errors.append((str(exp_cfg["exp_id"]), RuntimeError(f"Push failed: {last_out}")))

    if dispatched:
        mp_path = _save_dispatch_manifest(dispatched, partial=bool(experiments.strip()))
        print(f"[CAMPAIGN DISPATCHED] {len(dispatched)}/{len(plan)} experiments -> {mp_path}", flush=True)
    if errors:
        raise RuntimeError("; ".join(f"{eid}: {exc}" for eid, exc in errors))
    return dispatched


def status_campaign(*, experiments: str = "") -> Dict[str, str]:
    items = _load_dispatch_manifest(experiments=experiments)
    states: Dict[str, str] = {}

    def _one(it: Mapping[str, Any]) -> Tuple[int, str, str, str, str]:
        iid = int(it["iid"])
        _assert_valid_account_iid(iid, "status_campaign")
        eid = str(it["exp_id"])
        accel = str(it.get("accel", "tpu"))
        slug = str(it["slug"])
        res = run_kaggle_cli(iid, ["kernels", "status", slug], check=False, capture_output=True)
        return iid, eid, accel, slug, (res.stdout or res.stderr or "").strip()

    with ThreadPoolExecutor(max_workers=min(8, max(1, len(items)))) as pool:
        for iid, eid, accel, slug, msg in pool.map(_one, items):
            states[eid] = msg
            print(f"[STATUS K{iid} {accel.upper():<3} {eid:<28}] {slug} -> {msg}", flush=True)
    return states


def build_campaign_master_report(results_root: Optional[Path] = None) -> Dict[str, Any]:
    """Aggregates all harvested `deployment_extended_audit.json` files into JSON & CSV reports."""
    root = results_root if results_root is not None else CAMPAIGN_RESULTS_DIR
    root.mkdir(parents=True, exist_ok=True)

    comparison_rows: List[Dict[str, Any]] = []
    experiments_map: Dict[str, Any] = {}

    for exp_cfg in CAMPAIGN_EXPERIMENTS:
        eid = str(exp_cfg["exp_id"])
        exp_dir = root / eid
        audit_p = exp_dir / "deployment_extended_audit.json"
        if not audit_p.is_file() and exp_dir.is_dir():
            audit_p = next(exp_dir.rglob("deployment_extended_audit.json"), audit_p)
        if not audit_p.is_file():
            continue

        payload = json.loads(audit_p.read_text(encoding="utf-8"))
        experiments_map[eid] = payload
        modes_dict = payload.get("modes") or {}
        for mode_name, maudit in modes_dict.items():
            splits = maudit.get("splits") or {}
            full_m = splits.get("full_period") or maudit.get("r_curve") or {}
            hold_m = splits.get("blind_holdout") or {}
            disc_m = splits.get("discovery_only") or {}
            conc = maudit.get("concurrency") or {}
            groups = maudit.get("groups") or {}
            t15r = groups.get("top_15_realized") or {}
            t15c = groups.get("top_15_conviction") or {}
            ga = maudit.get("guard_audit") or {}
            smart = ga.get("smart_actions") or {}

            excl_raw = payload.get("exclude_strategies")
            if excl_raw is None:
                excl_raw = (maudit.get("settings") or {}).get("exclude_strategies")
            if excl_raw is None:
                excl_raw = exp_cfg.get("exclude_strategies", ())
            exclude_strategies_count = len(_normalize_exclude_strategies(excl_raw))

            row = _sanitize_audit_obj({
                "exp_id": eid,
                "scope": payload.get("scope", exp_cfg["scope"]),
                "mode": mode_name,
                "warmup_bars": payload.get("warmup_bars", exp_cfg["warmup_bars"]),
                "compounding": payload.get("compounding", exp_cfg["compounding"]),
                "spread_mult": payload.get("spread_mult", exp_cfg["spread_mult"]),
                "overrides_json": json.dumps(payload.get("overrides", exp_cfg["overrides"]), sort_keys=True),
                "exclude_strategies_count": exclude_strategies_count,
                "trades": full_m.get("trades", 0),
                "win_rate_pct": full_m.get("win_rate_pct", 0.0),
                "net_pips": full_m.get("net_pips", 0.0),
                "max_dd_pips": full_m.get("max_dd_pips", 0.0),
                "total_r": full_m.get("total_r", 0.0),
                "ann_r": full_m.get("ann_r", 0.0),
                "max_dd_r": full_m.get("max_dd_r", 0.0),
                "calmar_r": full_m.get("calmar_r", 0.0),
                "exp_r": full_m.get("exp_r", 0.0),
                "profit_factor_r": full_m.get("profit_factor_r", 0.0),
                "sharpe": full_m.get("sharpe", 0.0),
                "sortino": full_m.get("sortino", 0.0),
                "implied_fixed_return_pct": full_m.get("implied_fixed_return_pct", 0.0),
                "implied_fixed_max_dd_pct": full_m.get("implied_fixed_max_dd_pct", 0.0),
                "compounded_return_pct": full_m.get("compounded_return_pct", 0.0),
                "compounded_max_dd_pct": full_m.get("compounded_max_dd_pct", 0.0),
                "holdout_trades": hold_m.get("trades", 0),
                "holdout_years": hold_m.get("years", 0.0),
                "holdout_total_r": hold_m.get("total_r", 0.0),
                "holdout_ann_r": hold_m.get("ann_r", 0.0),
                "holdout_max_dd_r": hold_m.get("max_dd_r", 0.0),
                "holdout_calmar_r": hold_m.get("calmar_r", 0.0),
                "holdout_exp_r": hold_m.get("exp_r", 0.0),
                "holdout_pf_r": hold_m.get("profit_factor_r", 0.0),
                "holdout_sharpe": hold_m.get("sharpe", 0.0),
                "holdout_compounded_return_pct": hold_m.get("compounded_return_pct", 0.0),
                "holdout_compounded_max_dd_pct": hold_m.get("compounded_max_dd_pct", 0.0),
                "disc_trades": disc_m.get("trades", 0),
                "disc_total_r": disc_m.get("total_r", 0.0),
                "disc_ann_r": disc_m.get("ann_r", 0.0),
                "disc_calmar_r": disc_m.get("calmar_r", 0.0),
                "disc_pf_r": disc_m.get("profit_factor_r", 0.0),
                "active_strategies_count": conc.get("active_strategies_count", 0),
                "avg_smart_lot_scale": conc.get("avg_smart_lot_scale", 1.0),
                "tapered_entries_pct": conc.get("tapered_entries_pct", 0.0),
                "peak_concurrent_open": conc.get("peak_concurrent_open", 0),
                "avg_concurrent_open": conc.get("avg_concurrent_open", 0.0),
                "guard_blocks_total": ga.get("total_guard_blocks", 0),
                "smart_actions_total": sum(int(v) for v in smart.values()) if isinstance(smart, Mapping) else 0,
                "top15_realized_net_pips": t15r.get("net_pips", 0.0),
                "top15_realized_total_r": t15r.get("total_r", 0.0),
                "top15_conviction_net_pips": t15c.get("net_pips", 0.0),
                "top15_conviction_total_r": t15c.get("total_r", 0.0),
            })
            comparison_rows.append(row)

    report = _sanitize_audit_obj({
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "experiments_harvested": list(experiments_map.keys()),
        "comparison_rows": comparison_rows,
        "experiments": experiments_map,
    })

    json_text = json.dumps(report, indent=2).replace("$", "")
    _atomic_write_text(root / "CAMPAIGN_MASTER_REPORT.json", json_text)

    csv_path = root / "CAMPAIGN_MASTER_REPORT.csv"
    if comparison_rows:
        fieldnames = list(comparison_rows[0].keys())
        with open(csv_path, "w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            for r in comparison_rows:
                clean_r = {k: (str(v).replace("$", "") if isinstance(v, str) else v) for k, v in r.items()}
                writer.writerow(clean_r)
    else:
        _atomic_write_text(csv_path, "exp_id,scope,mode,exclude_strategies_count,trades,total_r\n")

    return report


def harvest_campaign(*, experiments: str = "") -> Dict[str, Any]:
    items = _load_dispatch_manifest(experiments=experiments)
    CAMPAIGN_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    acct_locks = {int(it["iid"]): threading.Lock() for it in items}

    def _fetch(it: Mapping[str, Any]) -> Tuple[Mapping[str, Any], Path, int, str]:
        iid = int(it["iid"])
        _assert_valid_account_iid(iid, "harvest_campaign")
        eid = str(it["exp_id"])
        slug = str(it["slug"])
        out_dir = CAMPAIGN_RESULTS_DIR / eid
        out_dir.mkdir(parents=True, exist_ok=True)
        with acct_locks[iid]:
            res = run_kaggle_cli(iid, ["kernels", "output", slug, "-p", str(out_dir)], check=False, capture_output=True)
        return it, out_dir, res.returncode, (res.stdout or res.stderr or "").strip()

    with ThreadPoolExecutor(max_workers=min(8, max(1, len(items)))) as pool:
        fetched = list(pool.map(_fetch, items))

    for it, out_dir, rc, msg in fetched:
        eid = str(it["exp_id"])
        audit_p = out_dir / "deployment_extended_audit.json"
        if not audit_p.is_file():
            audit_p = next(out_dir.rglob("deployment_extended_audit.json"), audit_p)
        if audit_p.is_file():
            print(f"[HARVEST OK]   K{it['iid']} {eid:<28} -> {audit_p}", flush=True)
        else:
            print(f"[HARVEST MISS] K{it['iid']} {eid:<28} rc={rc} | {msg}", flush=True)

    report = build_campaign_master_report(CAMPAIGN_RESULTS_DIR)
    print(
        f"[CAMPAIGN MASTER REPORT] {len(report['experiments_harvested'])}/{len(CAMPAIGN_EXPERIMENTS)} experiments -> "
        f"{CAMPAIGN_RESULTS_DIR / 'CAMPAIGN_MASTER_REPORT.json'}",
        flush=True,
    )
    return report


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            f"{len(CAMPAIGN_EXPERIMENTS)}-Experiment Cloud 10-Year Deployed v5.0.11/v5.0.12 "
            "Campaign Dispatcher & Harvester."
        )
    )
    parser.add_argument("--dry-run", action="store_true", help="Build and validate all kernel bundles without pushing.")
    parser.add_argument("--push", action="store_true", help="Sync code and push experiments across K1..K6 (TPU -> CPU fallback).")
    parser.add_argument("--skip-sync", action="store_true", help="Skip sync_all_accounts before --push.")
    parser.add_argument("--cpu-only", action="store_true", help="Force CPU execution instead of TPU-first.")
    parser.add_argument("--experiments", default="", help="Optional comma-separated experiment IDs to target.")
    parser.add_argument("--accounts", default="", help="Optional comma-separated K1..K6 account iids override (e.g. 2,3,4,5,6,1).")
    parser.add_argument("--status", action="store_true", help="Check live Kaggle kernel status.")
    parser.add_argument("--harvest", action="store_true", help="Harvest completed kernel outputs and build CAMPAIGN_MASTER_REPORT.")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    exps = args.experiments.strip()
    accts = args.accounts.strip()

    if args.dry_run:
        dry_run_campaign(experiments=exps, accounts=accts, cpu_only=bool(args.cpu_only))
        return 0
    if args.push:
        push_campaign(
            experiments=exps,
            accounts=accts,
            skip_sync=bool(args.skip_sync),
            cpu_only=bool(args.cpu_only),
        )
    if args.status:
        status_campaign(experiments=exps)
    if args.harvest:
        harvest_campaign(experiments=exps)
    if not (args.dry_run or args.push or args.status or args.harvest):
        status_campaign(experiments=exps)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
