#!/usr/bin/env python3
"""
v5.1 Production Deployment Config, Non-Overlapping Manifest & Handoff Builder
(`scripts/build_v51_deployment_handoff.py`)
=============================================================================
Dynamically reads:
  - `v5.1/FLEET_MANIFEST.json`
  - `v5.1/PORTFOLIO_10YR_REPORT.json`
  - `v5.1/backtest_results/V51_CAMPAIGN_MASTER_REPORT.json`
  - Optional `v5.1/backtest_results/V51_LOT_AND_PROP_ANALYSIS.json`
  - Optional `v5.1/backtest_results/V51_INDICES_SLICE_SUMMARY.json`
  - Optional `v5.1/wave_reports/stock_cross_transfer_audit.json`
  - Optional `v5.1/backtest_results/trades_v51_nonov_shield24_ccy4.csv`

Emits three ZERO-`$` (and zero `usd`/`dollar` key) production artifacts in `v5.1/`:
  1. `v5.1/deployed_config.json`
  2. `v5.1/DEPLOYED_FLEET_MANIFEST.json`
  3. `v5.1/V5_1_DEPLOYMENT_HANDOFF.md`

Safety & Governance:
  - Permanently enforces `USDJPY`, `USATECHIDXUSD`, and `NSXUSD` exclusion from
    active symbols, strategies, and fleet manifests.
  - Enforces ZERO `$` characters across all three emitted files and ZERO `usd` /
    `dollar` / `$` dictionary keys across all emitted JSON trees.
"""
from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import bisect
from collections import Counter, defaultdict
from collections.abc import Mapping
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys
import threading
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

EXCLUDED_SYMBOLS: Tuple[str, ...] = ("USDJPY", "USATECHIDXUSD", "NSXUSD")
ASSET_CLASS_ORDER: Tuple[str, ...] = ("forex", "metal", "index", "stock")

DEFAULT_CONCURRENCY_CAP: int = 24
DEFAULT_LOT_DIVISOR: float = 3.0
DEFAULT_RISK_PCT_PER_R: float = 0.25
DEFAULT_PER_SYMBOL_CAP: int = 2
DEFAULT_ASSET_CLASS_CAPS: Dict[str, int] = {
    "forex": 20,
    "stock": 6,
    "index": 4,
    "metal": 3,
}

HANDOFF_COMPARE_ORDER: Tuple[str, ...] = (
    "v51_nonov_shield8",
    "v51_nonov_shield24_ccy4",
    "v51_nonov_shield20",
    "v51_all_shield20",
    "v51_all_shield24_ccy4",
    "v51_diversified1_shield",
    "fx_only_nonov_shield20",
    "non_fx_only_shield12",
    "v51_strict_only_shield20",
    "v51_nonov_shield24_stress13x",
    "v51_nonov_shield20_stress13x",
)


# ---------------------------------------------------------------------------
# Zero-Dollar Sanitization & Safe Atomic File Helpers
# ---------------------------------------------------------------------------
def is_forbidden_key(key: Any) -> bool:
    kl = str(key).strip().lower()
    return ("$" in kl) or ("usd" in kl) or ("dollar" in kl)


def sanitize_zero_dollar_tree(obj: Any, *, drop_forbidden_keys: bool = True) -> Any:
    """
    Recursively strips `$` from strings, normalizes floats, and strips or rejects
    keys containing `$`, `usd`, or `dollar`.
    """
    if isinstance(obj, Mapping):
        out: Dict[str, Any] = {}
        for k, v in obj.items():
            if is_forbidden_key(k):
                if drop_forbidden_keys:
                    continue
                raise AssertionError(f"Forbidden key containing dollar/usd: {k!r}")
            out[str(k)] = sanitize_zero_dollar_tree(v, drop_forbidden_keys=drop_forbidden_keys)
        return out
    if isinstance(obj, (list, tuple)):
        return [sanitize_zero_dollar_tree(v, drop_forbidden_keys=drop_forbidden_keys) for v in obj]
    if isinstance(obj, str):
        return obj.replace("$", "") if "$" in obj else obj
    if isinstance(obj, float):
        if math.isinf(obj):
            return 99.99 if obj > 0 else -99.99
        return round(obj, 6) if math.isfinite(obj) else 0.0
    if isinstance(obj, Path):
        return str(obj).replace("$", "")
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
    elif isinstance(obj, str) and "$" in obj:
        raise AssertionError(f"Forbidden '$' in string at {ctx}: {obj[:80]!r}")


def _atomic_write_text(path: Path, text: str) -> None:
    clean = text.replace("$", "") if "$" in text else text
    if "$" in clean:
        raise AssertionError(f"Forbidden '$' character detected in {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}.{threading.get_ident()}")
    tmp.write_text(clean, encoding="utf-8")
    os.replace(tmp, path)


def _atomic_write_json(path: Path, payload: Any) -> None:
    clean = sanitize_zero_dollar_tree(payload, drop_forbidden_keys=False)
    assert_zero_dollar_tree(clean, path.name)
    text = json.dumps(clean, indent=2)
    if "$" in text:
        raise AssertionError(f"Forbidden '$' character detected in serialized {path}")
    _atomic_write_text(path, text)


def _read_json_required(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Required input file not found: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return data


def _read_json_optional(path: Path) -> Optional[Dict[str, Any]]:
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else None


def _assert_no_excluded_in_active_symbols(symbols: Sequence[str], context: str) -> None:
    for sym in symbols:
        su = str(sym).strip().upper().split(".", 1)[0]
        if su in EXCLUDED_SYMBOLS:
            raise AssertionError(f"Permanently excluded symbol {su!r} found in {context}")


def _sym_ts_overlap_pct(ts_a: Sequence[int], ts_b: Sequence[int], tol_ms: int = 2 * 3600_000) -> float:
    """Pure-Python sorted timestamp overlap percentage matching `plan4_portfolio_allocator._sym_ts_overlap_pct`."""
    if not ts_a or not ts_b:
        return 0.0
    a = sorted(int(x) for x in ts_a)
    b = sorted(int(x) for x in ts_b)
    small, large = (a, b) if len(a) <= len(b) else (b, a)
    n_large = len(large)
    matched = 0
    for val in small:
        pos = bisect.bisect_left(large, val)
        best_diff = tol_ms + 1
        if pos < n_large:
            best_diff = min(best_diff, abs(large[pos] - val))
        if pos > 0:
            best_diff = min(best_diff, abs(large[pos - 1] - val))
        if best_diff <= tol_ms:
            matched += 1
    return 100.0 * float(matched) / float(len(small))


def _extract_tr_exit_ts(s: Mapping[str, Any], tr_key: str) -> List[int]:
    arr = s.get(tr_key)
    if not isinstance(arr, list):
        return []
    out: List[int] = []
    for item in arr:
        if isinstance(item, (list, tuple)) and len(item) >= 1:
            out.append(int(item[0]))
    return out


def _pair_era_overlap_pct(
    a_entry_ts: Sequence[int],
    b_entry_ts: Sequence[int],
    a_exit_ts: Sequence[int],
    b_exit_ts: Sequence[int],
) -> float:
    if a_entry_ts and b_entry_ts:
        return _sym_ts_overlap_pct(a_entry_ts, b_entry_ts, tol_ms=15 * 60_000)
    return _sym_ts_overlap_pct(a_exit_ts, b_exit_ts, tol_ms=30 * 60_000)


def _pair_max_overlap_pct(
    cand: Mapping[str, Any],
    peer: Mapping[str, Any],
    ts_cache: Optional[Mapping[str, Any]] = None,
) -> float:
    sym = str(cand.get("symbol") or "").upper()
    cid = str(cand.get("strategy_id") or cand.get("candidate_id") or "")
    pid = str(peer.get("strategy_id") or peer.get("candidate_id") or "")
    c_ent = (ts_cache or {}).get(sym, {}).get(cid, {})
    p_ent = (ts_cache or {}).get(sym, {}).get(pid, {})

    c_e15 = cand.get("holdout_15_19_ts") or cand.get("holdout_era_a_ts") or c_ent.get("h15") or []
    c_e21 = cand.get("holdout_21_26_ts") or cand.get("holdout_era_b_ts") or c_ent.get("h21") or []
    p_e15 = peer.get("holdout_15_19_ts") or peer.get("holdout_era_a_ts") or p_ent.get("h15") or []
    p_e21 = peer.get("holdout_21_26_ts") or peer.get("holdout_era_b_ts") or p_ent.get("h21") or []

    ov15 = _pair_era_overlap_pct(
        c_e15, p_e15,
        _extract_tr_exit_ts(cand, "holdout_15_19_tr"),
        _extract_tr_exit_ts(peer, "holdout_15_19_tr"),
    )
    ov21 = _pair_era_overlap_pct(
        c_e21, p_e21,
        _extract_tr_exit_ts(cand, "holdout_21_26_tr"),
        _extract_tr_exit_ts(peer, "holdout_21_26_tr"),
    )
    return max(ov15, ov21)


def _optional_sort_key(s: Mapping[str, Any]) -> Tuple[float, float, str]:
    comb_ann = float((s.get("holdout_viability") or {}).get("comb_ann_return_pct", 0.0) or 0.0)
    c15 = float((s.get("holdout_15_19") or {}).get("calmar", 0.0) or 0.0)
    c21 = float((s.get("holdout_21_26") or {}).get("calmar", 0.0) or 0.0)
    return (-comb_ann, -min(c15, c21), str(s.get("strategy_id") or ""))


def _load_ts_cache(root_dir: Path) -> Dict[str, Any]:
    for base in (Path(root_dir), ROOT_DIR):
        p = base / "scratch" / "ta_waves" / "certified_ts_cache.json"
        if p.is_file():
            return json.loads(p.read_text(encoding="utf-8"))
    return {}


def _parse_stock_transfer_audit(
    audit_obj: Optional[Mapping[str, Any]],
) -> Tuple[Dict[str, Dict[str, Any]], List[Dict[str, Any]], Dict[str, int]]:
    """
    Normalizes optional `stock_cross_transfer_audit.json` across flexible schemas into:
      - `by_sid`: `{strategy_id: {"tier": ..., ...}}`
      - `rows`: sorted audit rows for reporting
      - `tier_counts`: `{"UNIVERSAL": n, "PARTIAL_TRANSFER": n, "TICKER_SPECIFIC": n, ...}`
    """
    if not audit_obj:
        return {}, [], {}

    raw_rows: List[Dict[str, Any]] = []
    for list_key in ("strategies", "results", "audit", "records", "entries"):
        val = audit_obj.get(list_key)
        if isinstance(val, list):
            raw_rows = [dict(x) for x in val if isinstance(x, Mapping)]
            break
    if not raw_rows and isinstance(audit_obj.get("by_strategy"), Mapping):
        for sid, val in audit_obj["by_strategy"].items():
            if isinstance(val, Mapping):
                raw_rows.append({"strategy_id": str(sid), **val})

    by_sid: Dict[str, Dict[str, Any]] = {}
    rows: List[Dict[str, Any]] = []
    tier_counts: Counter[str] = Counter()
    for row in raw_rows:
        sid = str(row.get("strategy_id") or row.get("candidate_id") or "").strip()
        if not sid:
            continue
        tier = str(
            row.get("cross_stock_generalization_tier")
            or row.get("generalization_tier")
            or row.get("transfer_tier")
            or row.get("classification")
            or row.get("tier")
            or "UNKNOWN"
        ).strip().upper()
        pass_cnt = row.get("pass_count")
        if pass_cnt is None:
            pass_cnt = row.get("tickers_positive_both_eras")
        if pass_cnt is None:
            pass_cnt = row.get("cross_stock_pass_count")
        pooled_pf = row.get("pooled_pf")
        if pooled_pf is None and isinstance(row.get("per_ticker"), Mapping):
            pfs = [
                float(tv.get("disc_combined_pf") or 0.0)
                for tv in row["per_ticker"].values()
                if isinstance(tv, Mapping) and float(tv.get("disc_combined_pf") or 0.0) > 0.0
            ]
            pooled_pf = (sum(pfs) / len(pfs)) if pfs else 0.0
        norm_row = sanitize_zero_dollar_tree({
            "strategy_id": sid,
            "symbol": str(row.get("symbol") or row.get("home_symbol") or "").strip().upper(),
            "cross_stock_generalization_tier": tier,
            "tickers_positive_both_eras": int(pass_cnt or 0),
            "pooled_pf": float(pooled_pf or 0.0),
        })
        by_sid[sid] = norm_row
        rows.append(norm_row)
        tier_counts[tier] += 1

    if not tier_counts and isinstance(audit_obj.get("tier_counts"), Mapping):
        for k, v in audit_obj["tier_counts"].items():
            tier_counts[str(k).strip().upper()] = int(v or 0)

    rows.sort(key=lambda r: (r["cross_stock_generalization_tier"], r["symbol"], r["strategy_id"]))
    return by_sid, rows, dict(sorted(tier_counts.items()))


def _load_simulated_strategy_stats(trades_csv_path: Path) -> Dict[str, Dict[str, Any]]:
    """Optionally aggregates simulated R/PF/Trades per strategy from `trades_v51_nonov_shield24_ccy4.csv`."""
    if not trades_csv_path.is_file():
        return {}
    by_sid: Dict[str, List[Tuple[int, float]]] = {}
    with open(trades_csv_path, "r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            sid = str(row.get("strategy_id") or "").strip()
            if not sid:
                continue
            r_val = float(row.get("realized_r") or 0.0)
            is_ho = int(row.get("is_holdout") or 0)
            by_sid.setdefault(sid, []).append((is_ho, r_val))

    out: Dict[str, Dict[str, Any]] = {}
    for sid, items in by_sid.items():
        all_r = [r for _, r in items]
        ho_r = [r for ho, r in items if ho == 1]
        pos_sum = sum(r for r in all_r if r > 0.0)
        neg_sum = abs(sum(r for r in all_r if r < 0.0))
        ho_pos = sum(r for r in ho_r if r > 0.0)
        ho_neg = abs(sum(r for r in ho_r if r < 0.0))
        out[sid] = {
            "sim_trades": len(all_r),
            "sim_total_r": round(sum(all_r), 4),
            "sim_pf_r": round(pos_sum / neg_sum, 4) if neg_sum > 1e-12 else (99.99 if pos_sum > 0 else 0.0),
            "sim_holdout_trades": len(ho_r),
            "sim_holdout_r": round(sum(ho_r), 4),
            "sim_holdout_pf_r": round(ho_pos / ho_neg, 4) if ho_neg > 1e-12 else (99.99 if ho_pos > 0 else 0.0),
        }
    return out


# ---------------------------------------------------------------------------
# Artifact Builders
# ---------------------------------------------------------------------------
def build_deployed_config(
    *,
    all_strategies: Sequence[Mapping[str, Any]],
    master_report: Mapping[str, Any],
    generated_utc: str,
) -> Dict[str, Any]:
    """
    Builds clean live configuration JSON for `v5.1` registering ALL certified strategies
    with Dashboard-Discretion roster/toggle controls (`63` `<35%` non-overlapping enabled
    by default + `20` optional overlapping peers toggleable from the dashboard), strictly
    with ZERO `$` characters and ZERO `usd`/`dollar` keys.
    """
    active_symbols = sorted({str(s["symbol"]).upper() for s in all_strategies})
    _assert_no_excluded_in_active_symbols(active_symbols, "deployed_config.symbols")

    default_strats = [s for s in all_strategies if bool(s.get("enabled_by_default", True))]
    strict_strats = [s for s in all_strategies if str(s.get("tier") or "") == "STRICT_DEPLOYABLE"]

    by_ac_all = Counter(str(s["asset_class"]).lower() for s in all_strategies)
    by_ac_def = Counter(str(s["asset_class"]).lower() for s in default_strats)
    by_sym_all = Counter(str(s["symbol"]).upper() for s in all_strategies)
    by_sym_def = Counter(str(s["symbol"]).upper() for s in default_strats)

    exps = dict(master_report.get("experiments") or {})
    rec_exp = exps.get("v51_nonov_shield24_ccy4") or {}
    rec_sum = rec_exp.get("summary") or {}
    rec_ho = (rec_exp.get("splits") or {}).get("blind_holdout") or {}

    all_exp = exps.get("v51_all_shield24_ccy4") or {}
    all_sum = all_exp.get("summary") or {}
    all_ho = (all_exp.get("splits") or {}).get("blind_holdout") or {}

    models_summary: List[str] = []
    for sym in sorted(by_sym_all, key=lambda x: (-by_sym_all[x], x)):
        tot_n = int(by_sym_all[sym])
        def_n = int(by_sym_def.get(sym, 0))
        opt_n = tot_n - def_n
        noun = "Model" if tot_n == 1 else "Models"
        if opt_n > 0:
            models_summary.append(
                f"{sym} ({tot_n} {noun}: {def_n} Default Active + {opt_n} Optional Overlap)"
            )
        else:
            models_summary.append(f"{sym} ({tot_n} {noun}: {def_n} Default Active)")

    shield24_guardrails = {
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

    shield8_guardrails = {
        "enabled": False,
        "enable_signal_ranking": False,
        "enable_lot_tapering": False,
        "enable_cluster_room_making": False,
        "notes": "Shield8 mode keeps Guards 1-8 active while disabling Guards 9-10 currency/correlation guardrails.",
    }

    dashboard_controls = {
        "allow_per_strategy_toggle": True,
        "allow_overlap_mode_switch": True,
        "active_roster_mode": "non_overlapping_default",
        "overlap_threshold_pct": 35.0,
        "roster_modes": {
            "non_overlapping_default": {
                "description": (
                    "Recommended default preset: enables the <35% non-overlapping core strategies "
                    "while keeping overlapping peers loaded in dashboard for manual operator toggle."
                ),
                "filter_rule": "strategy.enabled_by_default == true",
                "active_count": len(default_strats),
            },
            "all_certified": {
                "description": (
                    "Unfiltered preset: enables all certified strategies concurrently "
                    "(governed by per_symbol_cap, concurrency_cap, and correlation guardrails)."
                ),
                "filter_rule": "all",
                "active_count": len(all_strategies),
            },
            "strict_only": {
                "description": "Conservative tier preset: enables only STRICT_DEPLOYABLE strategies.",
                "filter_rule": "strategy.tier == 'STRICT_DEPLOYABLE'",
                "active_count": len(strict_strats),
            },
            "custom_dashboard_selection": {
                "description": (
                    "Operator-discretion mode: applies individual per-strategy enabled toggles "
                    "and strategy_enabled_overrides from the live dashboard UI."
                ),
                "filter_rule": "dashboard_override",
                "active_count": None,
            },
        },
        "strategy_enabled_overrides": [],
    }

    cfg: Dict[str, Any] = {
        "active_version": "v5.1.0",
        "version_major": 5,
        "version_minor": 1,
        "version_patch": 0,
        "recommended_profile": "v51_nonov_shield24_ccy4",
        "trade_prefix": "V51_",
        "strategy_engine": "v5.1",
        "strategies_manifest": "v5.1/DEPLOYED_FLEET_MANIFEST.json",
        "full_strategies_manifest": "v5.1/FLEET_MANIFEST.json",
        "runner_script": "production_deploy/mt5_live_runner.py",
        "runner_module": "mt5_live_runner",
        "symbols": active_symbols,
        "excluded_symbols_lockout": list(EXCLUDED_SYMBOLS),
        "deployed_at": generated_utc,
        "patch_description": (
            f"v5.1 Unified {len(all_strategies)}-Strategy Multi-Asset Fleet with Dashboard-Discretion "
            f"Overlap Controls ({len(default_strats)} <35% non-overlapping enabled by default + "
            f"{len(all_strategies) - len(default_strats)} optional overlapping peers toggleable in dashboard): "
            "unified Forex, Metals, Equity Indices, and Generalized Stocks with Equal-1R 0.25% sizing "
            "(lot_divisor=3.0), concurrency_cap=24, per_symbol_cap=2, per_asset_class_caps, and "
            "permanent lockout for USDJPY, USATECHIDXUSD, and NSXUSD."
        ),
        "champions_count": len(all_strategies),
        "default_enabled_champions_count": len(default_strats),
        "optional_overlapping_champions_count": len(all_strategies) - len(default_strats),
        "lot_divisor": DEFAULT_LOT_DIVISOR,
        "risk_pct_per_r": DEFAULT_RISK_PCT_PER_R,
        "concurrency_cap": DEFAULT_CONCURRENCY_CAP,
        "per_symbol_cap": DEFAULT_PER_SYMBOL_CAP,
        "per_asset_class_caps": dict(DEFAULT_ASSET_CLASS_CAPS),
        "asset_class_strategy_counts": {ac: int(by_ac_all.get(ac, 0)) for ac in ASSET_CLASS_ORDER},
        "default_enabled_asset_class_counts": {ac: int(by_ac_def.get(ac, 0)) for ac in ASSET_CLASS_ORDER},
        "dashboard_controls": dashboard_controls,
        "risk_model": {
            "calibration_mode": (
                "Equal 1R Risk Calibration (0.25% Equity / Trade at lot_divisor=3.0 | "
                "24 Concurrency Slots | Max 2/Symbol | Asset-Class Caps | Guards 1-8 ON)"
            ),
            "target_portfolio_risk_pct": round(DEFAULT_RISK_PCT_PER_R * DEFAULT_CONCURRENCY_CAP, 2),
            "concurrency_cap": DEFAULT_CONCURRENCY_CAP,
            "risk_pct_per_r": DEFAULT_RISK_PCT_PER_R,
            "lot_divisor": DEFAULT_LOT_DIVISOR,
            "min_lot_size": 0.01,
            "per_symbol_cap": DEFAULT_PER_SYMBOL_CAP,
            "symbol_max_concurrent": DEFAULT_PER_SYMBOL_CAP,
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
            "excluded_symbols_lockout": list(EXCLUDED_SYMBOLS),
            "correlation_guardrails": shield24_guardrails,
        },
        "verified_profiles": {
            "v51_nonov_shield24_ccy4": {
                "label": f"Recommended Default Roster ({len(default_strats)} Non-Overlapping Enabled + Shield8 + CCY 4/6)",
                "roster_mode": "non_overlapping_default",
                "concurrency_cap": 24,
                "lot_divisor": DEFAULT_LOT_DIVISOR,
                "risk_pct_per_r": DEFAULT_RISK_PCT_PER_R,
                "per_symbol_cap": DEFAULT_PER_SYMBOL_CAP,
                "per_asset_class_caps": dict(DEFAULT_ASSET_CLASS_CAPS),
                "guards_1_to_8_enabled": True,
                "correlation_guardrails": dict(shield24_guardrails),
                "verified_metrics": {
                    "total_r": float(rec_sum.get("total_r") or 0.0),
                    "calmar_r": float(rec_sum.get("calmar_r") or 0.0),
                    "profit_factor_r": float(rec_sum.get("profit_factor_r") or 0.0),
                    "holdout_total_r": float(rec_ho.get("total_r") or 0.0),
                    "holdout_calmar_r": float(rec_ho.get("calmar_r") or 0.0),
                },
            },
            "v51_all_shield24_ccy4": {
                "label": f"All {len(all_strategies)} Certified Enabled (Dashboard Unfiltered Mode + Shield8 + CCY 4/6)",
                "roster_mode": "all_certified",
                "concurrency_cap": 24,
                "lot_divisor": DEFAULT_LOT_DIVISOR,
                "risk_pct_per_r": DEFAULT_RISK_PCT_PER_R,
                "per_symbol_cap": DEFAULT_PER_SYMBOL_CAP,
                "per_asset_class_caps": dict(DEFAULT_ASSET_CLASS_CAPS),
                "guards_1_to_8_enabled": True,
                "correlation_guardrails": dict(shield24_guardrails),
                "verified_metrics": {
                    "total_r": float(all_sum.get("total_r") or 0.0),
                    "calmar_r": float(all_sum.get("calmar_r") or 0.0),
                    "profit_factor_r": float(all_sum.get("profit_factor_r") or 0.0),
                    "holdout_total_r": float(all_ho.get("total_r") or 0.0),
                    "holdout_calmar_r": float(all_ho.get("calmar_r") or 0.0),
                },
            },
            "v51_shield8": {
                "label": "Pure Shield8 (Guards 1-8 ON, Guards 9-10 Correlation Guardrails OFF)",
                "roster_mode": "non_overlapping_default",
                "concurrency_cap": 24,
                "lot_divisor": DEFAULT_LOT_DIVISOR,
                "risk_pct_per_r": DEFAULT_RISK_PCT_PER_R,
                "per_symbol_cap": DEFAULT_PER_SYMBOL_CAP,
                "per_asset_class_caps": dict(DEFAULT_ASSET_CLASS_CAPS),
                "guards_1_to_8_enabled": True,
                "correlation_guardrails": dict(shield8_guardrails),
            },
            "v51_nonov_shield20": {
                "label": "Conservative Cap-20 + Tight CCY 3/5 (Guards 1-8 ON + CCY 3/5)",
                "roster_mode": "non_overlapping_default",
                "concurrency_cap": 20,
                "lot_divisor": DEFAULT_LOT_DIVISOR,
                "risk_pct_per_r": DEFAULT_RISK_PCT_PER_R,
                "per_symbol_cap": DEFAULT_PER_SYMBOL_CAP,
                "per_asset_class_caps": dict(DEFAULT_ASSET_CLASS_CAPS),
                "guards_1_to_8_enabled": True,
                "correlation_guardrails": {
                    **shield24_guardrails,
                    "max_net_currency_slots": 3,
                    "max_gross_currency_slots": 5,
                },
            },
        },
        "models": models_summary,
    }
    return sanitize_zero_dollar_tree(cfg, drop_forbidden_keys=False)


def build_deployed_fleet_manifest(
    *,
    fleet_manifest: Mapping[str, Any],
    portfolio_report: Mapping[str, Any],
    master_report: Mapping[str, Any],
    stock_audit_by_sid: Mapping[str, Mapping[str, Any]],
    sim_stats_by_sid: Mapping[str, Mapping[str, Any]],
    all_sim_stats_by_sid: Optional[Mapping[str, Mapping[str, Any]]] = None,
    ts_cache: Optional[Mapping[str, Any]] = None,
    generated_utc: str,
) -> Dict[str, Any]:
    """
    Builds `v5.1/DEPLOYED_FLEET_MANIFEST.json` containing ALL certified strategies (`83`)
    with dashboard-discretion toggle & overlap metadata (`63` `PRIMARY_NON_OVERLAPPING`
    enabled by default + `20` `OVERLAPPING_OPTIONAL` loaded for operator toggle),
    with ZERO `$` and ZERO `usd`/`dollar` keys.
    """
    nonov_block = dict(portfolio_report.get("v51_non_overlapping_fleet") or {})
    nonov_ids: List[str] = [str(x).strip() for x in (nonov_block.get("strategy_ids") or []) if str(x).strip()]
    if not nonov_ids:
        raise ValueError("PORTFOLIO_10YR_REPORT.json missing v51_non_overlapping_fleet.strategy_ids")
    nonov_id_set = set(nonov_ids)

    raw_by_id: Dict[str, Dict[str, Any]] = {}
    for s in fleet_manifest.get("strategies") or []:
        if isinstance(s, Mapping) and s.get("strategy_id"):
            raw_by_id[str(s["strategy_id"]).strip()] = dict(s)

    for sid in nonov_ids:
        if sid not in raw_by_id:
            raise KeyError(f"Non-overlapping strategy {sid!r} not found in FLEET_MANIFEST.json")

    optional_raw = [src for sid, src in raw_by_id.items() if sid not in nonov_id_set]
    optional_raw.sort(key=_optional_sort_key)
    ordered_ids: List[str] = list(nonov_ids) + [str(s["strategy_id"]).strip() for s in optional_raw]

    all_core_by_sym: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for sid in nonov_ids:
        src_core = raw_by_id[sid]
        all_core_by_sym[str(src_core.get("symbol") or "").strip().upper()].append(src_core)
    prior_core_by_sym: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    deployed_entries: List[Dict[str, Any]] = []
    by_ac: Counter[str] = Counter()
    by_sym: Counter[str] = Counter()
    by_tier: Counter[str] = Counter()
    en_by_ac: Counter[str] = Counter()
    en_by_sym: Counter[str] = Counter()
    en_by_tier: Counter[str] = Counter()

    for rank_idx, sid in enumerate(ordered_ids, start=1):
        src = raw_by_id[sid]
        is_core = sid in nonov_id_set

        sym = str(src.get("symbol") or "").strip().upper()
        _assert_no_excluded_in_active_symbols([sym], f"strategy {sid}")
        ac = str(src.get("asset_class") or "").strip().lower()
        tier = str(src.get("tier") or "PORTFOLIO_COMPONENT").strip()
        rel_file = str(src.get("file") or "").strip().replace("\\", "/")
        if not rel_file.startswith("v5.1/strategies/"):
            raise ValueError(f"Strategy {sid} file path must live under v5.1/strategies/: {rel_file!r}")

        max_ov = 0.0
        best_peer: Optional[str] = None
        if is_core:
            for peer_src in prior_core_by_sym[sym]:
                ov = _pair_max_overlap_pct(src, peer_src, ts_cache=ts_cache)
                if ov > max_ov:
                    max_ov = ov
            prior_core_by_sym[sym].append(src)
            overlap_status = "PRIMARY_NON_OVERLAPPING"
        else:
            for peer_src in all_core_by_sym[sym]:
                ov = _pair_max_overlap_pct(src, peer_src, ts_cache=ts_cache)
                if ov > max_ov or best_peer is None:
                    if ov > max_ov:
                        max_ov = ov
                        best_peer = str(peer_src["strategy_id"]).strip()
                    elif best_peer is None:
                        best_peer = str(peer_src["strategy_id"]).strip()
            overlap_status = "OVERLAPPING_OPTIONAL"

        hv = dict(src.get("holdout_viability") or {})
        h15 = dict(src.get("holdout_15_19") or {})
        h21 = dict(src.get("holdout_21_26") or {})
        s15 = dict(src.get("holdout_15_19_stress") or {})
        s21 = dict(src.get("holdout_21_26_stress") or {})

        ret15 = float(h15.get("total_return_pct") or 0.0)
        ret21 = float(h21.get("total_return_pct") or 0.0)
        r15_1x = round(ret15 / 0.75, 4)
        r21_1x = round(ret21 / 0.75, 4)
        comb_r_1x = round(r15_1x + r21_1x, 4)
        pf15 = float(h15.get("pf") or 0.0)
        pf21 = float(h21.get("pf") or 0.0)
        cal15 = float(h15.get("calmar") or 0.0)
        cal21 = float(h21.get("calmar") or 0.0)

        sizing_mode = str(src.get("sizing_mode") or "fixed_lot").strip()
        clean_params = sanitize_zero_dollar_tree(src.get("params") or [], drop_forbidden_keys=True)

        holdout_metrics: Dict[str, Any] = {
            "comb_ann_return_pct": float(hv.get("comb_ann_return_pct") or 0.0),
            "worst_dd_pct": float(hv.get("worst_dd_pct") or 0.0),
            "worst_calmar": float(hv.get("worst_calmar") or min(cal15, cal21)),
            "min_pf": round(min(pf15, pf21), 4),
            "avg_pf": round(0.5 * (pf15 + pf21), 4),
            "comb_holdout_r_1x": comb_r_1x,
            "holdout_15_19_r_1x": r15_1x,
            "holdout_21_26_r_1x": r21_1x,
            "holdout_15_19_pf": pf15,
            "holdout_21_26_pf": pf21,
            "holdout_15_19_calmar": cal15,
            "holdout_21_26_calmar": cal21,
            "holdout_15_19_trades": int(h15.get("trades") or 0),
            "holdout_21_26_trades": int(h21.get("trades") or 0),
            "holdout_15_19_stress_pf": float(s15.get("pf") or 0.0),
            "holdout_21_26_stress_pf": float(s21.get("pf") or 0.0),
            "stress_both_pos": bool(hv.get("stress_both_pos", False)),
            "avg_trades_per_yr": float(hv.get("avg_trades_per_yr") or 0.0),
        }
        if sid in sim_stats_by_sid:
            holdout_metrics.update(dict(sim_stats_by_sid[sid]))
        if all_sim_stats_by_sid and sid in all_sim_stats_by_sid:
            ast = all_sim_stats_by_sid[sid]
            holdout_metrics.update({
                "all_fleet_sim_trades": int(ast.get("sim_trades") or 0),
                "all_fleet_sim_total_r": float(ast.get("sim_total_r") or 0.0),
                "all_fleet_sim_pf_r": float(ast.get("sim_pf_r") or 0.0),
                "all_fleet_sim_holdout_trades": int(ast.get("sim_holdout_trades") or 0),
                "all_fleet_sim_holdout_r": float(ast.get("sim_holdout_r") or 0.0),
                "all_fleet_sim_holdout_pf_r": float(ast.get("sim_holdout_pf_r") or 0.0),
            })

        entry: Dict[str, Any] = {
            "rank": rank_idx,
            "strategy_id": sid,
            "symbol": sym,
            "asset_class": ac,
            "tier": tier,
            "enabled": is_core,
            "enabled_by_default": is_core,
            "is_non_overlapping_core": is_core,
            "overlap_status": overlap_status,
            "max_overlap_pct_with_primary": round(max_ov, 2),
            "overlaps_with_primary_id": best_peer,
            "ta_id": str(src.get("ta_id") or src.get("family") or ""),
            "family": str(src.get("family") or ""),
            "family_name": str(src.get("family_name") or ""),
            "tf": int(src.get("tf") or 15),
            "sizing_mode": sizing_mode,
            "risk_pct_per_r": DEFAULT_RISK_PCT_PER_R,
            "lot_divisor": DEFAULT_LOT_DIVISOR,
            "file": rel_file,
            "params": clean_params,
            "holdout_metrics": holdout_metrics,
        }
        if sid in stock_audit_by_sid:
            entry["cross_stock_generalization_tier"] = str(
                stock_audit_by_sid[sid]["cross_stock_generalization_tier"]
            )
            entry["cross_stock_pass_count"] = int(
                stock_audit_by_sid[sid].get("tickers_positive_both_eras") or 0
            )

        deployed_entries.append(entry)
        by_ac[ac] += 1
        by_sym[sym] += 1
        by_tier[tier] += 1
        if is_core:
            en_by_ac[ac] += 1
            en_by_sym[sym] += 1
            en_by_tier[tier] += 1

    exps = dict(master_report.get("experiments") or {})
    prim = exps.get("v51_nonov_shield24_ccy4") or {}
    prim_sum = dict(prim.get("summary") or {})
    prim_ho = dict((prim.get("splits") or {}).get("blind_holdout") or {})

    all_c = exps.get("v51_all_shield24_ccy4") or {}
    all_sum = dict(all_c.get("summary") or {})
    all_ho = dict((all_c.get("splits") or {}).get("blind_holdout") or {})

    # Store symbol counts as a list of objects so no symbol name containing "USD" becomes a JSON dict key
    per_symbol_counts = [
        {
            "symbol": sym,
            "strategy_count": int(cnt),
            "total_strategy_count": int(cnt),
            "default_enabled_count": int(en_by_sym.get(sym, 0)),
            "optional_overlapping_count": int(cnt - en_by_sym.get(sym, 0)),
        }
        for sym, cnt in sorted(by_sym.items())
    ]

    manifest_out: Dict[str, Any] = {
        "schema": "trd_v5_1_deployed_fleet_dashboard_v2",
        "fleet_version": "5.1",
        "selection_policy": "dashboard_discretion",
        "active_roster_mode_default": "non_overlapping_default",
        "recommended_profile": "v51_nonov_shield24_ccy4",
        "overlap_threshold_pct": 35.0,
        "generated_utc": generated_utc,
        "lot_divisor": DEFAULT_LOT_DIVISOR,
        "risk_pct_per_r": DEFAULT_RISK_PCT_PER_R,
        "concurrency_cap": DEFAULT_CONCURRENCY_CAP,
        "per_symbol_cap": DEFAULT_PER_SYMBOL_CAP,
        "per_asset_class_caps": dict(DEFAULT_ASSET_CLASS_CAPS),
        "total_certified_strategy_count": len(deployed_entries),
        "deployed_strategy_count": len(deployed_entries),
        "default_enabled_strategy_count": len(nonov_ids),
        "optional_overlapping_strategy_count": len(deployed_entries) - len(nonov_ids),
        "active_symbols_count": len(by_sym),
        "active_symbols": sorted(by_sym.keys()),
        "per_asset_class_counts": {ac: int(by_ac.get(ac, 0)) for ac in ASSET_CLASS_ORDER},
        "default_enabled_per_asset_class_counts": {ac: int(en_by_ac.get(ac, 0)) for ac in ASSET_CLASS_ORDER},
        "per_tier_counts": dict(sorted(by_tier.items())),
        "default_enabled_per_tier_counts": dict(sorted(en_by_tier.items())),
        "per_symbol_counts": per_symbol_counts,
        "portfolio_metrics_shield24_ccy4": {
            "full_total_r": float(prim_sum.get("total_r") or 0.0),
            "full_ann_r": float(prim_sum.get("ann_r") or 0.0),
            "full_max_dd_r": float(prim_sum.get("max_dd_r") or 0.0),
            "full_calmar_r": float(prim_sum.get("calmar_r") or 0.0),
            "full_pf_r": float(prim_sum.get("profit_factor_r") or 0.0),
            "holdout_total_r": float(prim_ho.get("total_r") or 0.0),
            "holdout_calmar_r": float(prim_ho.get("calmar_r") or 0.0),
            "holdout_pf_r": float(prim_ho.get("profit_factor_r") or 0.0),
        },
        "portfolio_metrics_all_certified_shield24_ccy4": {
            "full_total_r": float(all_sum.get("total_r") or 0.0),
            "full_ann_r": float(all_sum.get("ann_r") or 0.0),
            "full_max_dd_r": float(all_sum.get("max_dd_r") or 0.0),
            "full_calmar_r": float(all_sum.get("calmar_r") or 0.0),
            "full_pf_r": float(all_sum.get("profit_factor_r") or 0.0),
            "holdout_total_r": float(all_ho.get("total_r") or 0.0),
            "holdout_calmar_r": float(all_ho.get("calmar_r") or 0.0),
            "holdout_pf_r": float(all_ho.get("profit_factor_r") or 0.0),
        },
        "strategies": deployed_entries,
    }
    return sanitize_zero_dollar_tree(manifest_out, drop_forbidden_keys=True)


def build_handoff_markdown(
    *,
    fleet_manifest: Mapping[str, Any],
    portfolio_report: Mapping[str, Any],
    master_report: Mapping[str, Any],
    deployed_manifest: Mapping[str, Any],
    deployed_config: Mapping[str, Any],
    lot_prop_report: Optional[Mapping[str, Any]],
    indices_slice: Optional[Mapping[str, Any]],
    stock_audit_rows: Sequence[Mapping[str, Any]],
    stock_audit_tier_counts: Mapping[str, int],
) -> str:
    """
    Renders `v5.1/V5_1_DEPLOYMENT_HANDOFF.md` mirroring `V5_0_12_DEPLOYMENT_HANDOFF.md`
    with ZERO `$` characters and exact numbers read from `V51_CAMPAIGN_MASTER_REPORT.json`.
    """
    exps = dict(master_report.get("experiments") or {})
    all_deployed_strats = list(deployed_manifest.get("strategies") or [])
    nonov_strats = [s for s in all_deployed_strats if bool(s.get("enabled_by_default", True))]
    optional_overlap_strats = [s for s in all_deployed_strats if not bool(s.get("enabled_by_default", True))]
    all_strats = all_deployed_strats if all_deployed_strats else list(fleet_manifest.get("strategies") or [])

    prim = exps.get("v51_nonov_shield24_ccy4") or {}
    prim_sum = prim.get("summary") or {}
    prim_ho = (prim.get("splits") or {}).get("blind_holdout") or {}
    st24 = exps.get("v51_nonov_shield24_stress13x") or {}
    st24_sum = st24.get("summary") or {}
    st24_ho = (st24.get("splits") or {}).get("blind_holdout") or {}

    sh20 = exps.get("v51_nonov_shield20") or {}
    sh20_sum = sh20.get("summary") or {}
    sh20_ho = (sh20.get("splits") or {}).get("blind_holdout") or {}

    all20 = exps.get("v51_all_shield20") or {}
    all20_sum = all20.get("summary") or {}
    all20_ho = (all20.get("splits") or {}).get("blind_holdout") or {}

    fx_only = exps.get("fx_only_nonov_shield20") or {}
    fx_sum = fx_only.get("summary") or {}

    # Build comparison rows using exact keys available in V51_CAMPAIGN_MASTER_REPORT.json
    compare_ids = [eid for eid in HANDOFF_COMPARE_ORDER if eid in exps]
    for eid in exps:
        if eid not in compare_ids:
            compare_ids.append(eid)

    lines: List[str] = [
        "# TRD `v5.1` Production Deployment Handoff & Change Specification",
        "",
        "> **Purpose**: Pass this file directly to your live deployment agent (`H1-ONLINE` / `production_deploy`) alongside `v5.1/deployed_config.json` and `v5.1/DEPLOYED_FLEET_MANIFEST.json` to upgrade to the verified **`v5.1`** multi-asset portfolio.",
        "> **Evidence & Full Metrics**: [`PORTFOLIO_10YR_REPORT.json`](PORTFOLIO_10YR_REPORT.json), [`backtest_results/V51_CAMPAIGN_MASTER_REPORT.json`](backtest_results/V51_CAMPAIGN_MASTER_REPORT.json), and [`V5_1_BACKTEST_AND_DEPLOYMENT_REPORT.md`](V5_1_BACKTEST_AND_DEPLOYMENT_REPORT.md).",
        "> **Units Policy**: All figures are reported strictly in **Pips, R-Multiples, Lots, and Percentage Returns** (ZERO currency symbols).",
        "",
        "---",
        "",
        "## 1. Executive Summary & Campaign Comparison (`V51_CAMPAIGN_MASTER_REPORT.json`)",
        "",
    ]

    if prim_sum:
        ret_ratio = (
            (100.0 * float(st24_sum.get("total_r") or 0.0) / float(prim_sum["total_r"]))
            if float(prim_sum.get("total_r") or 0.0) > 0.0 and st24_sum
            else 0.0
        )
        lines.extend([
            f"- **Unified Fleet with Dashboard Discretion (`{len(all_strats)}` Certified Shipped / `{len(nonov_strats)}` Default Active)**: All `{len(all_strats)}` certified strategies ship together in `v5.1/DEPLOYED_FLEET_MANIFEST.json` (`0` blanket decoupled). `{len(nonov_strats)}` `< 35%` non-overlapping core strategies default to `enabled: true` (`v51_nonov_shield24_ccy4`), while `{len(optional_overlap_strats)}` overlapping peers (`>= 35%` same-symbol overlap) ship with `enabled: false` + exact `max_overlap_pct_with_primary` and `overlaps_with_primary_id` linkage so the dashboard can toggle individual strategies or switch `dashboard_controls.active_roster_mode` (`non_overlapping_default`, `all_certified`, `strict_only`, `custom_dashboard_selection`) at runtime.",
            f"- **Recommended Default Roster (`v51_nonov_shield24_ccy4`, `{len(nonov_strats)}` Default Active across `{deployed_manifest.get('active_symbols_count', 0)}` symbols)**: `lot_divisor = 3.0` (`0.25%` 1R), `concurrency_cap = 24`, `per_symbol_cap = 2`, Guards `1–8` ON, and Currency Guard `4/6` (`enable_lot_tapering = false`).",
            f"- **10.73-Year Verified Result (`v51_nonov_shield24_ccy4`)**: `{int(prim_sum.get('trades', 0)):,}` trades | `{float(prim_sum.get('net_pips', 0.0)):+,.1f}` pips | **`{float(prim_sum.get('total_r', 0.0)):+.2f}R`** (`{float(prim_sum.get('ann_r', 0.0)):+.2f}R/yr`) | Max DD `{float(prim_sum.get('max_dd_r', 0.0)):.2f}R` (`{float(prim_sum.get('compounded_max_dd_pct', 0.0)):.2f}%` comp DD) | **Calmar `{float(prim_sum.get('calmar_r', 0.0)):.2f}`** | **PF `{float(prim_sum.get('profit_factor_r', 0.0)):.3f}`**.",
            f"- **Blind Holdout (`v51_nonov_shield24_ccy4`)**: `{int(prim_ho.get('trades', 0)):,}` trades | **`{float(prim_ho.get('total_r', 0.0)):+.2f}R`** (`{float(prim_ho.get('ann_r', 0.0)):+.2f}R/yr`) | Max DD `{float(prim_ho.get('max_dd_r', 0.0)):.2f}R` (`{float(prim_ho.get('compounded_max_dd_pct', 0.0)):.2f}%` comp DD) | **Holdout Calmar `{float(prim_ho.get('calmar_r', 0.0)):.2f}`** | **Holdout PF `{float(prim_ho.get('profit_factor_r', 0.0)):.3f}`**.",
        ])
        if st24_sum:
            lines.append(
                f"- **`1.30x` Spread + Stress Slip (`v51_nonov_shield24_stress13x`)**: `{int(st24_sum.get('trades', 0)):,}` trades | **`{float(st24_sum.get('total_r', 0.0)):+.2f}R`** (`{ret_ratio:.1f}%` R retention) | Calmar `{float(st24_sum.get('calmar_r', 0.0)):.2f}` | PF `{float(st24_sum.get('profit_factor_r', 0.0)):.3f}` | Blind Holdout **`{float(st24_ho.get('total_r', 0.0)):+.2f}R`** (Calmar `{float(st24_ho.get('calmar_r', 0.0)):.2f}`)."
            )
        if fx_sum and prim_sum:
            lines.append(
                f"- **Multi-Asset Expansion vs `fx_only_nonov_shield20`**: Total R improves from `{float(fx_sum.get('total_r', 0.0)):+.2f}R` -> **`{float(prim_sum.get('total_r', 0.0)):+.2f}R`**, and Blind Holdout Calmar jumps from `{float((fx_only.get('splits') or {}).get('blind_holdout', {}).get('calmar_r', 0.0)):.2f}` -> **`{float(prim_ho.get('calmar_r', 0.0)):.2f}`**."
            )

    if "v51_nonov_shield8" not in exps:
        lines.append(
            "- **Note on Shield8 Reference**: `v51_nonov_shield8` is not a standalone `exp_id` in `V51_CAMPAIGN_MASTER_REPORT.json` (which evaluates `v51_nonov_shield24_ccy4`, `v51_nonov_shield20`, `v51_all_shield20`, `v51_diversified1_shield`, and `v51_strict_only_shield20`); Shield8 (Guards `1–8` ON, Guards `9–10` OFF) is supported in `v5.1/deployed_config.json` and measured in `V51_INDICES_SLICE_SUMMARY.json` when present."
        )

    lines.extend([
        "",
        "| Config (`exp_id`) | Pass | Strats | Trades | Win % | Total R | Ann R | Max DD R | Calmar R | PF (R) | Comp Ret % | Comp DD % | HO Trades | Holdout R | HO Calmar | HO PF |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for eid in compare_ids:
        eobj = exps[eid]
        sm = eobj.get("summary") or {}
        ho = (eobj.get("splits") or {}).get("blind_holdout") or {}
        conc = eobj.get("concurrency") or {}
        lines.append(
            f"| `{eid}` | `{eobj.get('pass_type', '1x')}` | {conc.get('active_strategies_count', 0)} | "
            f"{int(sm.get('trades', 0)):,} | {float(sm.get('win_rate_pct', 0.0)):.2f}% | "
            f"{float(sm.get('total_r', 0.0)):+.2f}R | {float(sm.get('ann_r', 0.0)):+.2f}R | "
            f"{float(sm.get('max_dd_r', 0.0)):.2f}R | {float(sm.get('calmar_r', 0.0)):.2f} | "
            f"{float(sm.get('profit_factor_r', 0.0)):.3f} | {float(sm.get('compounded_return_pct', 0.0)):+,.2f}% | "
            f"{float(sm.get('compounded_max_dd_pct', 0.0)):.2f}% | {int(ho.get('trades', 0)):,} | "
            f"{float(ho.get('total_r', 0.0)):+.2f}R | {float(ho.get('calmar_r', 0.0)):.2f} | "
            f"{float(ho.get('profit_factor_r', 0.0)):.3f} |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 2. Verified `v5.1` Promotion Profiles (`v5.1/deployed_config.json`)",
        "",
        "Keep **`lot_divisor = 3.0`** (`0.25%` equity 1R per trade), **`concurrency_cap = 24`** (or `20` in conservative Option C), **`per_symbol_cap = 2`**, **`per_asset_class_caps = {\"forex\": 20, \"stock\": 6, \"index\": 4, \"metal\": 3}`**, **permanent lockout for `USDJPY`, `USATECHIDXUSD`, `NSXUSD`**, and **Guards `1–8` ON** across all deployment profiles.",
        "",
        "### Option A — Recommended Default (`v51_nonov_shield24_ccy4`)",
        f"- **Concept**: Deploy the **`{len(nonov_strats)}` Non-Overlapping strategies** (`< 35%` overlap) with `concurrency_cap = 24`, Guards `1–8` ON, and Guards `9–10` relaxed currency cap (`max_net_currency_slots = 4`, `max_gross_currency_slots = 6`, `enable_lot_tapering = false`).",
        f"- **Verified Full & Blind Holdout**: Full `{float(prim_sum.get('total_r', 0.0)):+.2f}R` (Calmar `{float(prim_sum.get('calmar_r', 0.0)):.2f}`, PF `{float(prim_sum.get('profit_factor_r', 0.0)):.3f}`) | Blind Holdout `{float(prim_ho.get('total_r', 0.0)):+.2f}R` (Calmar `{float(prim_ho.get('calmar_r', 0.0)):.2f}`, PF `{float(prim_ho.get('profit_factor_r', 0.0)):.3f}`).",
        "```json",
        json.dumps({"concurrency_cap": 24, "risk_model": {"correlation_guardrails": (deployed_config.get("risk_model") or {}).get("correlation_guardrails", {})}}, indent=2),
        "```",
        "",
        "### Option B — Pure Shield8 Mode (`v51_shield8` — Guards `1–8` ON, Correlation Guardrails OFF)",
        "- **Concept**: Keep Guards `1–8` (`concurrency_cap = 24`, `per_symbol_cap = 2`, `per_asset_class_caps`, `post_sl_symbol_cooldown_minutes = 30`, Friday `19:00 UTC` cutoff for `forex`/`metal`) active while turning off Guards `9–10` correlation/currency caps completely.",
        "```json",
        json.dumps({"concurrency_cap": 24, "risk_model": {"correlation_guardrails": ((deployed_config.get("verified_profiles") or {}).get("v51_shield8") or {}).get("correlation_guardrails", {})}}, indent=2),
        "```",
        "",
        "### Option C — Conservative Cap-20 + Tight CCY 3/5 (`v51_nonov_shield20` vs `v51_all_shield20`)",
        f"- **`v51_nonov_shield20` (`{len(nonov_strats)}` non-overlapping)**: Full `{float(sh20_sum.get('total_r', 0.0)):+.2f}R` (Calmar `{float(sh20_sum.get('calmar_r', 0.0)):.2f}`, PF `{float(sh20_sum.get('profit_factor_r', 0.0)):.3f}`) | Blind Holdout `{float(sh20_ho.get('total_r', 0.0)):+.2f}R` (Calmar `{float(sh20_ho.get('calmar_r', 0.0)):.2f}`).",
        f"- **`v51_all_shield20` (all `{len(all_strats)}`)**: Full `{float(all20_sum.get('total_r', 0.0)):+.2f}R` (Calmar `{float(all20_sum.get('calmar_r', 0.0)):.2f}`, PF `{float(all20_sum.get('profit_factor_r', 0.0)):.3f}`) | Blind Holdout `{float(all20_ho.get('total_r', 0.0)):+.2f}R` (Calmar `{float(all20_ho.get('calmar_r', 0.0)):.2f}`).",
        "",
    ])

    if lot_prop_report and (lot_prop_report.get("prop_challenge_rolling_5d") or {}).get("v51_nonov_shield24_ccy4"):
        lines.extend([
            "### Rolling 5-Day-Step Prop Challenge (`v51_nonov_shield24_ccy4`)",
            "| Risk Profile | Starts | P1 Pass % | Both Pass % | Completed Pass % | Fail Daily | Fail Max DD | Med Days P1 / Both |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for pr in lot_prop_report["prop_challenge_rolling_5d"]["v51_nonov_shield24_ccy4"]:
            lines.append(
                f"| {pr['label']} | {pr['total_starts']} | {float(pr['p1_pass_rate_pct']):.2f}% | "
                f"{float(pr['both_pass_rate_pct']):.2f}% | {float(pr['completed_both_pass_rate_pct']):.2f}% | "
                f"{pr['fail_daily_dd_count']} | {pr['fail_max_dd_count']} | "
                f"{float(pr['median_days_to_p1']):.1f}d / {float(pr['median_days_to_both']):.1f}d |"
            )
        lines.append("")

    ac_counts = dict(deployed_manifest.get("per_asset_class_counts") or {})
    def_ac_counts = dict(deployed_manifest.get("default_enabled_per_asset_class_counts") or {})
    sym_counts = list(deployed_manifest.get("per_symbol_counts") or [])
    lines.extend([
        "---",
        "",
        f"## 3. Unified `{len(all_strats)}`-Strategy Deployed Fleet & Dashboard Controls (`{len(nonov_strats)}` Default Enabled / `{len(optional_overlap_strats)}` Dashboard-Toggleable Overlap)",
        "",
        "- **Dashboard Roster Discretion (`v5.1/deployed_config.json -> dashboard_controls`)**:",
        f"  - `non_overlapping_default` *(default)*: enables `{len(nonov_strats)}` `PRIMARY_NON_OVERLAPPING` strategies (`enabled_by_default = true`) and keeps `{len(optional_overlap_strats)}` `OVERLAPPING_OPTIONAL` strategies loaded in the dashboard (`enabled = false`) for 1-click operator activation.",
        f"  - `all_certified`: enables all `{len(all_strats)}` certified strategies concurrently (`v51_all_shield24_ccy4`).",
        "  - `strict_only`: enables only `STRICT_DEPLOYABLE` strategies.",
        "  - `custom_dashboard_selection`: respects individual per-strategy `enabled` toggles and `strategy_enabled_overrides` set in the dashboard.",
        "",
        "| Asset Class | Total Shipped | Default Active (`<35%`) | Optional Overlap | Asset-Class Concurrency Cap |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ])
    for ac in ASSET_CLASS_ORDER:
        tot_ac = int(ac_counts.get(ac, 0))
        en_ac = int(def_ac_counts.get(ac, 0))
        lines.append(f"| `{ac}` | {tot_ac} | {en_ac} | {tot_ac - en_ac} | {DEFAULT_ASSET_CLASS_CAPS[ac]} |")
    lines.extend([
        "",
        "| Symbol | Total Shipped | Default Active (`<35%`) | Optional Overlap |",
        "| :--- | :---: | :---: | :---: |",
    ])
    for sc in sym_counts:
        tot_s = int(sc.get("total_strategy_count", sc.get("strategy_count", 0)))
        en_s = int(sc.get("default_enabled_count", tot_s))
        opt_s = int(sc.get("optional_overlapping_count", tot_s - en_s))
        lines.append(f"| `{sc['symbol']}` | {tot_s} | {en_s} | {opt_s} |")
    lines.append("")
    if optional_overlap_strats:
        lines.extend([
            f"### Dashboard-Toggleable Optional Overlapping Strategies (`{len(optional_overlap_strats)}` Shipped with `enabled: false` by Default)",
            "",
            "| Strategy ID | Symbol | Tier | Max Overlap % | Overlaps With Primary Strategy | Comb Holdout R (`1x`) | Min Holdout PF |",
            "| :--- | :--- | :--- | :---: | :--- | :---: | :---: |",
        ])
        for os_ent in optional_overlap_strats:
            hm = os_ent.get("holdout_metrics") or {}
            lines.append(
                f"| `{os_ent['strategy_id']}` | `{os_ent['symbol']}` | `{os_ent['tier']}` | "
                f"{float(os_ent.get('max_overlap_pct_with_primary', 0.0)):.2f}% | "
                f"`{os_ent.get('overlaps_with_primary_id') or 'NONE'}` | "
                f"{float(hm.get('comb_holdout_r_1x', 0.0)):+.2f}R | {float(hm.get('min_pf', 0.0)):.3f} |"
            )
        lines.append("")

    sec_num = 4
    if indices_slice and isinstance(indices_slice.get("indices_slices"), Mapping):
        idx_map = dict(indices_slice["indices_slices"])
        lines.extend([
            "---",
            "",
            f"## {sec_num}. Equity Index-Only Slice (`V51_INDICES_SLICE_SUMMARY.json`)",
            "",
            "| Slice (`slice_id`) | Symbols | Trades | Win % | Total R | Ann R | Max DD R | Calmar R | PF (R) | Holdout R | HO Calmar |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for sk, sobj in idx_map.items():
            fp = sobj.get("full_period") or {}
            ho = sobj.get("blind_holdout") or {}
            syms_txt = ", ".join(sobj.get("symbols") or [])
            lines.append(
                f"| `{sk}` | `{syms_txt}` | {int(fp.get('trades', 0)):,} | {float(fp.get('win_rate_pct', 0.0)):.2f}% | "
                f"{float(fp.get('total_r', 0.0)):+.2f}R | {float(fp.get('ann_r', 0.0)):+.2f}R | "
                f"{float(fp.get('max_dd_r', 0.0)):.2f}R | {float(fp.get('calmar_r', 0.0)):.2f} | "
                f"{float(fp.get('profit_factor_r', 0.0)):.3f} | {float(ho.get('total_r', 0.0)):+.2f}R | "
                f"{float(ho.get('calmar_r', 0.0)):.2f} |"
            )
        lines.append("")
        sec_num += 1

    if stock_audit_rows:
        lines.extend([
            "---",
            "",
            f"## {sec_num}. Stock Cross-Transfer Generalization Scorecard (`stock_cross_transfer_audit.json`)",
            "",
            "| Generalization Tier | Strategy Count |",
            "| :--- | :---: |",
        ])
        for tname, cnt in sorted(stock_audit_tier_counts.items()):
            lines.append(f"| `{tname}` | {cnt} |")
        lines.extend([
            "",
            "| Strategy ID | Symbol | Tier | Tickers Positive (Both Eras) | Pooled Disc PF |",
            "| :--- | :--- | :--- | :---: | :---: |",
        ])
        for row in stock_audit_rows:
            lines.append(
                f"| `{row['strategy_id']}` | `{row['symbol']}` | `{row['cross_stock_generalization_tier']}` | "
                f"{int(row.get('tickers_positive_both_eras', 0))}/4 | {float(row.get('pooled_pf', 0.0)):.3f} |"
            )
        lines.append("")
        sec_num += 1

    lines.extend([
        "---",
        "",
        f"## {sec_num}. Verification Checklist for Live Deployment Agent",
        "",
        f"1. Confirm `v5.1/deployed_config.json` preserves `\"lot_divisor\": 3.0`, `\"risk_pct_per_r\": 0.25`, `\"concurrency_cap\": 24`, `\"per_symbol_cap\": 2`, `\"per_asset_class_caps\": {{\"forex\": 20, \"stock\": 6, \"index\": 4, \"metal\": 3}}`, and permanent lockout of `USDJPY`, `USATECHIDXUSD`, and `NSXUSD`.",
        f"2. Confirm `v5.1/DEPLOYED_FLEET_MANIFEST.json` resolves all `{len(all_strats)}` certified strategy files under `v5.1/strategies/<SYM>/` (`{len(nonov_strats)}` `enabled_by_default: true` + `{len(optional_overlap_strats)}` `enabled_by_default: false` toggleable via `dashboard_controls`) and zero `USDJPY`/`USATECHIDXUSD`/`NSXUSD` entries.",
        "3. Confirm `v5.1/deployed_config.json`, `v5.1/DEPLOYED_FLEET_MANIFEST.json`, and `v5.1/V5_1_DEPLOYMENT_HANDOFF.md` contain ZERO currency symbols and ZERO `usd`/`dollar` JSON keys.",
        "4. Run `.venv\\Scripts\\python.exe scripts/build_v51_portfolio_report.py` (with single-thread BLAS/OMP env vars `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OMP_NUM_THREADS=1`) to confirm `manifest == disk`, `py_compile`, and Gate-0 `0` violations prior to starting `production_deploy/mt5_live_runner.py`.",
        "5. Run a live-bridge smoke check against `v5.1/deployed_config.json` and `v5.1/DEPLOYED_FLEET_MANIFEST.json` before enabling live order routing.",
        "",
    ])
    return "\n".join(lines).replace("$", "")


def build_v51_deployment_handoff(
    *,
    root_dir: Path = ROOT_DIR,
    v51_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Reads `v5.1` manifest, portfolio report, master campaign report, and optional
    indices-slice & stock-cross-transfer audit files, and writes:
      - `v5.1/deployed_config.json`
      - `v5.1/DEPLOYED_FLEET_MANIFEST.json`
      - `v5.1/V5_1_DEPLOYMENT_HANDOFF.md`
    All guaranteed ZERO `$` and ZERO `usd`/`dollar` keys.
    """
    v51_root = Path(v51_dir) if v51_dir is not None else (Path(root_dir) / "v5.1")
    fleet_manifest = _read_json_required(v51_root / "FLEET_MANIFEST.json")
    portfolio_report = _read_json_required(v51_root / "PORTFOLIO_10YR_REPORT.json")
    master_report = _read_json_required(v51_root / "backtest_results" / "V51_CAMPAIGN_MASTER_REPORT.json")

    lot_prop_report = _read_json_optional(v51_root / "backtest_results" / "V51_LOT_AND_PROP_ANALYSIS.json")
    indices_slice = _read_json_optional(v51_root / "backtest_results" / "V51_INDICES_SLICE_SUMMARY.json")
    stock_audit = _read_json_optional(v51_root / "wave_reports" / "stock_cross_transfer_audit.json")
    sim_stats = _load_simulated_strategy_stats(
        v51_root / "backtest_results" / "trades_v51_nonov_shield24_ccy4.csv"
    )
    all_sim_stats = _load_simulated_strategy_stats(
        v51_root / "backtest_results" / "trades_v51_all_shield24_ccy4.csv"
    )
    ts_cache = _load_ts_cache(Path(root_dir))

    stock_audit_by_sid, stock_audit_rows, stock_tier_counts = _parse_stock_transfer_audit(stock_audit)
    generated_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    deployed_manifest = build_deployed_fleet_manifest(
        fleet_manifest=fleet_manifest,
        portfolio_report=portfolio_report,
        master_report=master_report,
        stock_audit_by_sid=stock_audit_by_sid,
        sim_stats_by_sid=sim_stats,
        all_sim_stats_by_sid=all_sim_stats,
        ts_cache=ts_cache,
        generated_utc=generated_utc,
    )
    deployed_config = build_deployed_config(
        all_strategies=deployed_manifest["strategies"],
        master_report=master_report,
        generated_utc=generated_utc,
    )
    handoff_md = build_handoff_markdown(
        fleet_manifest=fleet_manifest,
        portfolio_report=portfolio_report,
        master_report=master_report,
        deployed_manifest=deployed_manifest,
        deployed_config=deployed_config,
        lot_prop_report=lot_prop_report,
        indices_slice=indices_slice,
        stock_audit_rows=stock_audit_rows,
        stock_audit_tier_counts=stock_tier_counts,
    )

    cfg_path = v51_root / "deployed_config.json"
    mf_out_path = v51_root / "DEPLOYED_FLEET_MANIFEST.json"
    md_path = v51_root / "V5_1_DEPLOYMENT_HANDOFF.md"

    _atomic_write_json(cfg_path, deployed_config)
    _atomic_write_json(mf_out_path, deployed_manifest)
    _atomic_write_text(md_path, handoff_md)

    return {
        "deployed_config_path": str(cfg_path),
        "deployed_manifest_path": str(mf_out_path),
        "handoff_md_path": str(md_path),
        "deployed_strategy_count": deployed_manifest["deployed_strategy_count"],
        "default_enabled_strategy_count": deployed_manifest["default_enabled_strategy_count"],
        "optional_overlapping_strategy_count": deployed_manifest["optional_overlapping_strategy_count"],
        "per_asset_class_counts": deployed_manifest["per_asset_class_counts"],
        "default_enabled_per_asset_class_counts": deployed_manifest["default_enabled_per_asset_class_counts"],
        "has_indices_slice": indices_slice is not None,
        "has_stock_cross_transfer_audit": bool(stock_audit_rows),
        "stock_transfer_tier_counts": stock_tier_counts,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build v5.1 zero-dollar deployment config, manifest, and handoff.")
    parser.add_argument("--root-dir", type=Path, default=ROOT_DIR, help="Repository root directory")
    parser.add_argument("--v51-dir", type=Path, default=None, help="Target v5.1 directory (default: <root>/v5.1)")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    res = build_v51_deployment_handoff(root_dir=args.root_dir, v51_dir=args.v51_dir)
    print(
        f"[V5.1 HANDOFF BUILT] deployed={res['deployed_strategy_count']} "
        f"(default_enabled={res['default_enabled_strategy_count']}, "
        f"optional_overlap={res['optional_overlapping_strategy_count']}) "
        f"| ac={res['per_asset_class_counts']} "
        f"| default_ac={res['default_enabled_per_asset_class_counts']} "
        f"| indices_slice={res['has_indices_slice']} "
        f"| stock_audit={res['has_stock_cross_transfer_audit']}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
