#!/usr/bin/env python3
"""
Four-Frontiers Master Experiment Report Compiler
=================================================
(`scripts/compile_four_frontiers_master_report.py`)

Scans all harvested Wave 1 & Wave 2 reports and certified `.py` strategies across:
  - Plan 1 (`v5.0/four_frontiers/plan1_multipair/`, including `wave2/`)
  - Plan 2 (`v5.0/four_frontiers/plan2_microstructure/`, including `wave2/`)
  - Plan 3 (`v5.0/four_frontiers/plan3_multiasset/`, including `wave2/`)
  - Plan 4 (`v5.0/four_frontiers/plan4_portfolio/PLAN4_REPORT.json`)
  - Baseline v5.0 (`v5.0/FLEET_MANIFEST.json` & `v5.0/PORTFOLIO_10YR_REPORT.json`, read-only)

Verifies Gate-0 causality across harvested `.py` strategies, aggregates per-symbol/asset
metrics & near-misses, runs 4-tier Multi-Frontier Combined Portfolio Simulations under
`A0`, `A2`, `A4`, `A7`, and saves `v5.0/FOUR_FRONTIERS_EXPERIMENT_REPORT.json`.
"""
from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import ast
from collections import Counter
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ta_edge_sop.ta_core import CERTIFIED_TIERS, smoke_test_rendered_strategy  # noqa: E402
from ta_edge_sop.four_frontiers.plan4_portfolio_allocator import (  # noqa: E402
    ERA_YEARS,
    TradeInterval,
    _build_scheme_block,
    load_fleet_data,
    reconstruct_era_intervals,
    select_portfolios,
)

COMBINED_SCHEMES: Tuple[str, ...] = (
    "A0_STATIC_EQUAL",
    "A2_SYMBOL_RISK_PARITY",
    "A4_CAUSAL_DD_GOVERNOR",
    "A7_INSTITUTIONAL_STACK",
)


def _rel_path(path: Path, root: Path = ROOT_DIR) -> str:
    try:
        return str(path.relative_to(root)).replace("\\", "/")
    except ValueError:
        return str(path).replace("\\", "/")


def _safe_read_json(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _detect_wave(path: Path, root: Path) -> str:
    rel = str(path.relative_to(root)).replace("\\", "/").lower()
    if "wave2" in rel or "_w2_" in path.name.lower():
        return "wave2"
    return "wave1"


def _discover_frontier_files(frontier_dir: Path) -> Dict[str, Any]:
    """Discover summary JSONs, per-symbol/asset report JSONs, and `.py` strategies."""
    if not frontier_dir.exists():
        return {"summaries": [], "reports": [], "strategy_files": []}

    summaries: List[Path] = []
    reports: List[Path] = []
    strategy_files: List[Path] = []

    for p in sorted(frontier_dir.rglob("*.json")):
        name_u = p.name.upper()
        if "SUMMARY" in name_u:
            summaries.append(p)
        elif p.name.lower().endswith("_report.json"):
            reports.append(p)

    for p in sorted(frontier_dir.rglob("*.py")):
        if p.name == "__init__.py" or "__pycache__" in p.parts:
            continue
        strategy_files.append(p)

    return {"summaries": summaries, "reports": reports, "strategy_files": strategy_files}


def _extract_best_holdout_near_miss(finalists: Sequence[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Return best non-certified Holdout finalist ranked by worst-era Calmar & return."""
    non_cert = [f for f in finalists if f.get("holdout_tier") not in CERTIFIED_TIERS]
    if not non_cert:
        return None

    def _score(f: Dict[str, Any]) -> Tuple[float, float, float]:
        hv = f.get("holdout_viability", {})
        h15 = f.get("holdout_15_19", f.get("holdout_era_a", {}))
        h21 = f.get("holdout_21_26", f.get("holdout_era_b", {}))
        cal = float(hv.get("worst_calmar", min(float(h15.get("calmar", 0.0)), float(h21.get("calmar", 0.0)))))
        min_pf = min(float(h15.get("pf", 0.0)), float(h21.get("pf", 0.0)))
        comb = float(hv.get("comb_ann_return_pct", 0.0))
        return (cal, min_pf, comb)

    best = max(non_cert, key=_score)
    hv = best.get("holdout_viability", {})
    h15 = best.get("holdout_15_19", best.get("holdout_era_a", {}))
    h21 = best.get("holdout_21_26", best.get("holdout_era_b", {}))
    return {
        "candidate_id": best.get("candidate_id"),
        "family": best.get("family"),
        "tf": best.get("tf"),
        "holdout_tier": best.get("holdout_tier", "REJECTED"),
        "comb_ann_return_pct": hv.get("comb_ann_return_pct", 0.0),
        "worst_dd_pct": hv.get("worst_dd_pct", 0.0),
        "worst_calmar": hv.get("worst_calmar", 0.0),
        "era_a_ann_pct": h15.get("ann_return_pct", 0.0),
        "era_a_pf": h15.get("pf", 0.0),
        "era_b_ann_pct": h21.get("ann_return_pct", 0.0),
        "era_b_pf": h21.get("pf", 0.0),
    }


def _extract_best_disc_diagnostic(rep: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    top_d = rep.get("top_disc_diagnostic", [])
    if not top_d:
        return None
    d = top_d[0]
    comb = d.get("disc_combined", {})
    ea = d.get("disc_era_a") or d.get("disc_15_19") or {}
    eb = d.get("disc_era_b") or d.get("disc_21_26") or {}
    return {
        "candidate_id": d.get("candidate_id"),
        "family": d.get("family"),
        "tf": d.get("tf"),
        "disc_tier": d.get("disc_tier"),
        "diag_score": d.get("diag_score"),
        "comb_ann_return_pct": comb.get("ann_return_pct"),
        "worst_dd_pct": comb.get("max_dd_pct"),
        "era_a_ann_pct": ea.get("ann_return_pct"),
        "era_b_ann_pct": eb.get("ann_return_pct"),
        "era_a_pf": ea.get("pf"),
        "era_b_pf": eb.get("pf"),
    }


def _verify_harvested_strategy_gate0(
    py_path: Path,
    frontier_key: str,
    symbol: str,
    fin_meta: Optional[Dict[str, Any]],
    verify_live: bool = True,
) -> Dict[str, Any]:
    """
    Verify Gate-0 status for a harvested `.py` strategy:
      - `plan1_multipair`: verifies AST + `generate_signals_multipair` + JSON multi-pair Gate-0 stats.
      - `plan2_microstructure`: checks JSON smoke stats AND runs `smoke_test_rendered_strategy`.
      - `plan3_multiasset`: checks JSON smoke stats AND runs `verify_rendered_multiasset_strategy`.
    """
    code_str = py_path.read_text(encoding="utf-8")
    ast_ok = False
    has_multipair_sig = False
    try:
        tree = ast.parse(code_str)
        ast_ok = True
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name == "generate_signals_multipair":
                has_multipair_sig = True
                break
    except Exception as exc:
        return {
            "strategy_id": py_path.stem,
            "symbol": symbol,
            "file": _rel_path(py_path),
            "ast_ok": False,
            "gate0_ok": False,
            "violations": 1,
            "error": str(exc),
        }

    smoke_json = (fin_meta or {}).get("smoke") or (fin_meta or {}).get("gate0") or {}
    if frontier_key == "plan1_multipair":
        violations = int(smoke_json.get("violations", 0))
        ok = bool(ast_ok and has_multipair_sig and smoke_json.get("ok", True) and violations == 0)
        return {
            "strategy_id": py_path.stem,
            "symbol": symbol,
            "file": _rel_path(py_path),
            "verification_mode": "multipair_ast_plus_json_gate0",
            "ast_ok": ast_ok,
            "has_generate_signals_multipair": has_multipair_sig,
            "emitted_signals": int(smoke_json.get("emitted_signals", 0)),
            "tested_signals": int(smoke_json.get("tested_signals", 0)),
            "violations": violations,
            "gate0_ok": ok,
        }

    if verify_live:
        try:
            if frontier_key == "plan3_multiasset":
                from ta_edge_sop.four_frontiers.plan3_multiasset_miner import verify_rendered_multiasset_strategy

                res = verify_rendered_multiasset_strategy(code_str, symbol)
            else:
                res = smoke_test_rendered_strategy(code_str, symbol=symbol)
            return {
                "strategy_id": py_path.stem,
                "symbol": symbol,
                "file": _rel_path(py_path),
                "verification_mode": "live_truncation_smoke_test",
                "ast_ok": ast_ok,
                "emitted_signals": int(res.get("emitted_signals", 0)),
                "tested_signals": int(res.get("tested_signals", 0)),
                "violations": int(res.get("violations", 0)),
                "gate0_ok": bool(res.get("ok", False) and int(res.get("violations", 1)) == 0),
            }
        except Exception as exc:
            return {
                "strategy_id": py_path.stem,
                "symbol": symbol,
                "file": _rel_path(py_path),
                "verification_mode": "live_truncation_smoke_test",
                "ast_ok": ast_ok,
                "violations": 1,
                "gate0_ok": False,
                "error": str(exc),
            }

    violations = int(smoke_json.get("violations", 0))
    return {
        "strategy_id": py_path.stem,
        "symbol": symbol,
        "file": _rel_path(py_path),
        "verification_mode": "json_smoke_only",
        "ast_ok": ast_ok,
        "emitted_signals": int(smoke_json.get("emitted_signals", 0)),
        "tested_signals": int(smoke_json.get("tested_signals", 0)),
        "violations": violations,
        "gate0_ok": bool(ast_ok and smoke_json.get("ok", True) and violations == 0),
    }


def _scan_frontier(
    frontier_key: str,
    frontier_dir: Path,
    verify_gate0_live: bool = True,
) -> Dict[str, Any]:
    """Scan all Wave 1 & Wave 2 reports and `.py` strategies for one frontier."""
    discovered = _discover_frontier_files(frontier_dir)
    summaries = []
    for sp in discovered["summaries"]:
        obj = _safe_read_json(sp)
        if obj is not None:
            summaries.append({
                "file": _rel_path(sp),
                "wave": _detect_wave(sp, frontier_dir),
                "data": obj,
            })

    per_wave_rows: Dict[str, List[Dict[str, Any]]] = {"wave1": [], "wave2": []}
    finalists_by_id: Dict[str, Dict[str, Any]] = {}
    certified_records: List[Dict[str, Any]] = []
    seen_cert_ids: set[str] = set()

    for rp in discovered["reports"]:
        rep = _safe_read_json(rp)
        if rep is None:
            continue
        wave = _detect_wave(rp, frontier_dir)
        sym = str(rep.get("symbol", "")).upper()
        if not sym:
            sym = rp.name.split("_")[0].upper()

        finalists = rep.get("finalists", [])
        tier_counts = Counter(
            f.get("holdout_tier")
            for f in finalists
            if f.get("holdout_tier") in CERTIFIED_TIERS
        )
        for f in finalists:
            cid = str(f.get("candidate_id", ""))
            if cid:
                finalists_by_id[cid] = {**f, "_wave": wave, "_symbol": sym}
            if f.get("holdout_tier") in CERTIFIED_TIERS and cid and cid not in seen_cert_ids:
                seen_cert_ids.add(cid)
                cert_rec = dict(f)
                cert_rec["_wave"] = wave
                cert_rec["_frontier"] = frontier_key
                cert_rec["symbol"] = str(cert_rec.get("symbol", sym)).upper()
                certified_records.append(cert_rec)

        row = {
            "symbol": sym,
            "wave": wave,
            "report_file": _rel_path(rp),
            "tested_configs": int(rep.get("tested_configs", 0)),
            "disc_survivors": int(rep.get("disc_survivors_count", 0)),
            "holdout_finalists": int(rep.get("holdout_finalists_count", len(finalists))),
            "certified_total": int(sum(tier_counts.values())),
            "certified_by_tier": {t: int(tier_counts.get(t, 0)) for t in CERTIFIED_TIERS},
            "elapsed_s": float(rep.get("elapsed_s", 0.0)),
            "best_disc_near_miss": _extract_best_disc_diagnostic(rep),
            "best_holdout_near_miss": _extract_best_holdout_near_miss(finalists),
        }
        if "modern_2023_2025_oos" in rep:
            row["modern_2023_2025_oos"] = rep["modern_2023_2025_oos"]
        per_wave_rows[wave].append(row)

    # Gate-0 verification across all `.py` strategy files on disk
    gate0_checks: List[Dict[str, Any]] = []
    for py_p in discovered["strategy_files"]:
        cid = py_p.stem
        fin_meta = finalists_by_id.get(cid)
        sym = str((fin_meta or {}).get("symbol", py_p.parent.name)).upper()
        gate0_checks.append(
            _verify_harvested_strategy_gate0(py_p, frontier_key, sym, fin_meta, verify_live=verify_gate0_live)
        )

    all_rows = per_wave_rows["wave1"] + per_wave_rows["wave2"]
    tot_tier_counts = Counter()
    for r in all_rows:
        for t, c in r["certified_by_tier"].items():
            tot_tier_counts[t] += c

    def _wave_agg(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        tc = Counter()
        for r in rows:
            for t, c in r["certified_by_tier"].items():
                tc[t] += c
        return {
            "symbols_reported": len(rows),
            "tested_configs": int(sum(r["tested_configs"] for r in rows)),
            "disc_survivors": int(sum(r["disc_survivors"] for r in rows)),
            "holdout_finalists": int(sum(r["holdout_finalists"] for r in rows)),
            "certified_total": int(sum(tc.values())),
            "certified_by_tier": {t: int(tc.get(t, 0)) for t in CERTIFIED_TIERS},
            "per_symbol": rows,
        }

    g0_pass = sum(1 for g in gate0_checks if g["gate0_ok"])
    g0_viol = sum(int(g.get("violations", 0)) for g in gate0_checks)

    return {
        "frontier": frontier_key,
        "status": "HARVESTED" if all_rows else "PENDING_HARVEST",
        "summaries_found": [s["file"] for s in summaries],
        "totals": {
            "symbols_reported": len(all_rows),
            "tested_configs": int(sum(r["tested_configs"] for r in all_rows)),
            "disc_survivors": int(sum(r["disc_survivors"] for r in all_rows)),
            "holdout_finalists": int(sum(r["holdout_finalists"] for r in all_rows)),
            "certified_total": int(sum(tot_tier_counts.values())),
            "certified_by_tier": {t: int(tot_tier_counts.get(t, 0)) for t in CERTIFIED_TIERS},
        },
        "waves": {
            "wave1": _wave_agg(per_wave_rows["wave1"]),
            "wave2": _wave_agg(per_wave_rows["wave2"]),
        },
        "gate0_verification": {
            "strategy_files_checked": len(gate0_checks),
            "passed_count": g0_pass,
            "total_violations": g0_viol,
            "all_passed": (g0_pass == len(gate0_checks) and g0_viol == 0),
            "checks": gate0_checks,
        },
        "certified_records": certified_records,
    }


def _normalize_harvested_strategy(rec: Dict[str, Any]) -> Dict[str, Any]:
    """
    Adapt a Plan 1 / Plan 2 / Plan 3 certified finalist record into a manifest-compatible
    strategy dict for `reconstruct_era_intervals` without touching any source files.
    """
    sym = str(rec["symbol"]).upper()
    cid = str(rec.get("strategy_id") or rec.get("candidate_id"))
    h15_meta = rec.get("holdout_15_19") or rec.get("holdout_era_a") or {}
    h21_meta = rec.get("holdout_21_26") or rec.get("holdout_era_b") or {}
    h15_tr = rec.get("holdout_15_19_tr") or rec.get("holdout_era_a_tr") or []
    h21_tr = rec.get("holdout_21_26_tr") or rec.get("holdout_era_b_tr") or []
    st15_tr = rec.get("holdout_15_19_stress_tr") or rec.get("holdout_era_a_stress_tr") or h15_tr
    st21_tr = rec.get("holdout_21_26_stress_tr") or rec.get("holdout_era_b_stress_tr") or h21_tr

    return {
        "strategy_id": cid,
        "symbol": sym,
        "tier": rec.get("holdout_tier") or rec.get("tier", "PORTFOLIO_COMPONENT"),
        "sizing_mode": rec.get("sizing_mode", "atr_norm"),
        "target_risk_usd": float(rec.get("target_risk_usd", 78.0) or 78.0),
        "holdout_15_19": h15_meta,
        "holdout_21_26": h21_meta,
        "holdout_15_19_tr": h15_tr,
        "holdout_21_26_tr": h21_tr,
        "holdout_15_19_stress_tr": st15_tr,
        "holdout_21_26_stress_tr": st21_tr,
        "_h15_ts": rec.get("holdout_15_19_ts") or rec.get("holdout_era_a_ts") or [],
        "_h21_ts": rec.get("holdout_21_26_ts") or rec.get("holdout_era_b_ts") or [],
    }


def _simulate_combined_sleeve(
    name: str,
    strats: List[Dict[str, Any]],
    ts_cache: Dict[str, Any],
    extra_ts_cache: Dict[str, Dict[str, Dict[str, List[int]]]],
    era_years_15: float = ERA_YEARS,
    era_years_21: float = ERA_YEARS,
) -> Dict[str, Any]:
    """Run `A0`, `A2`, `A4`, `A7` over a custom combined strategy sleeve."""
    if not strats:
        return {
            "sleeve_name": name,
            "status": "PENDING_HARVEST",
            "strategy_count": 0,
            "symbols": [],
            "schemes": {},
        }

    merged_ts = {k: dict(v) for k, v in ts_cache.items()}
    for sym, ent in extra_ts_cache.items():
        merged_ts.setdefault(sym, {}).update(ent)

    b15, st15 = reconstruct_era_intervals(strats, merged_ts, "era_2015_2019")
    b21, st21 = reconstruct_era_intervals(strats, merged_ts, "era_2021_2026")

    schemes_out: Dict[str, Any] = {}
    for sch in COMBINED_SCHEMES:
        blk, _, _, _, _ = _build_scheme_block(
            sch, b15, b21, st15, st21, strats, years_15=era_years_15, years_21=era_years_21
        )
        schemes_out[sch] = blk

    return {
        "sleeve_name": name,
        "status": "ACTIVE" if (b15 or b21) else "NO_TRADE_LOGS",
        "strategy_count": len(strats),
        "symbols": sorted({s["symbol"] for s in strats}),
        "strategy_ids": [s["strategy_id"] for s in strats],
        "era_years": {"era_a": round(era_years_15, 4), "era_b": round(era_years_21, 4)},
        "schemes": schemes_out,
    }


def compile_master_report(
    root_dir: Path = ROOT_DIR,
    out_path: Optional[Path] = None,
    verify_gate0_live: bool = True,
) -> Dict[str, Any]:
    """Compile `v5.0/FOUR_FRONTIERS_EXPERIMENT_REPORT.json` across Plans 1..4 and v5.0."""
    t0 = time.perf_counter()
    v5_dir = root_dir / "v5.0"
    ff_dir = v5_dir / "four_frontiers"

    mf, rep_10yr, ts_cache = load_fleet_data(root_dir)
    strategies_v5 = mf.get("strategies", [])
    portfolios_v5 = select_portfolios(strategies_v5, ts_cache, rep_10yr)
    v5_base_21 = portfolios_v5["non_overlapping_fleet"]

    plan1_scan = _scan_frontier("plan1_multipair", ff_dir / "plan1_multipair", verify_gate0_live=verify_gate0_live)
    plan2_scan = _scan_frontier("plan2_microstructure", ff_dir / "plan2_microstructure", verify_gate0_live=verify_gate0_live)
    plan3_scan = _scan_frontier("plan3_multiasset", ff_dir / "plan3_multiasset", verify_gate0_live=verify_gate0_live)
    plan4_rep = _safe_read_json(ff_dir / "plan4_portfolio" / "PLAN4_REPORT.json") or {}

    # Normalize certified additions for multi-frontier portfolio simulations
    extra_ts_cache: Dict[str, Dict[str, Dict[str, List[int]]]] = {}
    p12_additions: List[Dict[str, Any]] = []
    seen_ids = {s["strategy_id"] for s in v5_base_21}

    for rec in plan1_scan["certified_records"] + plan2_scan["certified_records"]:
        norm = _normalize_harvested_strategy(rec)
        sid = norm["strategy_id"]
        if sid in seen_ids:
            continue
        seen_ids.add(sid)
        if norm["_h15_ts"] or norm["_h21_ts"]:
            extra_ts_cache.setdefault(norm["symbol"], {})[sid] = {
                "h15": [int(x) for x in norm["_h15_ts"]],
                "h21": [int(x) for x in norm["_h21_ts"]],
            }
        p12_additions.append(norm)

    p3_sleeve: List[Dict[str, Any]] = []
    seen_p3: set[str] = set()
    p3_era_a_yrs = []
    p3_era_b_yrs = []
    for rec in plan3_scan["certified_records"]:
        norm = _normalize_harvested_strategy(rec)
        sid = norm["strategy_id"]
        if sid in seen_p3:
            continue
        seen_p3.add(sid)
        if norm["holdout_15_19"].get("years"):
            p3_era_a_yrs.append(float(norm["holdout_15_19"]["years"]))
        if norm["holdout_21_26"].get("years"):
            p3_era_b_yrs.append(float(norm["holdout_21_26"]["years"]))
        if norm["_h15_ts"] or norm["_h21_ts"]:
            extra_ts_cache.setdefault(norm["symbol"], {})[sid] = {
                "h15": [int(x) for x in norm["_h15_ts"]],
                "h21": [int(x) for x in norm["_h21_ts"]],
            }
        p3_sleeve.append(norm)

    # Multi-Frontier Combined Portfolio Simulations
    sim_v5 = _simulate_combined_sleeve("v5_baseline_21", v5_base_21, ts_cache, {})
    sim_v5_p12 = _simulate_combined_sleeve(
        "v5_plus_plan1_plan2",
        v5_base_21 + p12_additions,
        ts_cache,
        extra_ts_cache,
    )
    sim_v5_p12["plan1_plan2_added_count"] = len(p12_additions)
    if not p12_additions:
        sim_v5_p12["status"] = "PENDING_HARVEST_EQUALS_BASELINE"

    sim_p3 = _simulate_combined_sleeve(
        "plan3_non_fx_sleeve",
        p3_sleeve,
        ts_cache,
        extra_ts_cache,
        era_years_15=float(sum(p3_era_a_yrs) / len(p3_era_a_yrs)) if p3_era_a_yrs else ERA_YEARS,
        era_years_21=float(sum(p3_era_b_yrs) / len(p3_era_b_yrs)) if p3_era_b_yrs else ERA_YEARS,
    )
    sim_4f = _simulate_combined_sleeve(
        "four_frontier_multiasset_stack",
        v5_base_21 + p12_additions + p3_sleeve,
        ts_cache,
        extra_ts_cache,
    )
    sim_4f["component_counts"] = {
        "v5_baseline_21": len(v5_base_21),
        "plan1_plan2_additions": len(p12_additions),
        "plan3_non_fx": len(p3_sleeve),
    }

    # Aggregate Gate-0 summary across Plans 1..3 + v5.0 baseline
    v5_g0_cnt = int(rep_10yr.get("gate0_verified_count", 0))
    p13_checked = (
        plan1_scan["gate0_verification"]["strategy_files_checked"]
        + plan2_scan["gate0_verification"]["strategy_files_checked"]
        + plan3_scan["gate0_verification"]["strategy_files_checked"]
    )
    p13_passed = (
        plan1_scan["gate0_verification"]["passed_count"]
        + plan2_scan["gate0_verification"]["passed_count"]
        + plan3_scan["gate0_verification"]["passed_count"]
    )
    p13_viol = (
        plan1_scan["gate0_verification"]["total_violations"]
        + plan2_scan["gate0_verification"]["total_violations"]
        + plan3_scan["gate0_verification"]["total_violations"]
    )

    plan4_non_ov = (plan4_rep.get("portfolios") or {}).get("non_overlapping_fleet", {})
    plan4_mc_non_ov = (plan4_rep.get("monte_carlo_2000") or {}).get("non_overlapping_fleet", {})
    plan4_bridge = plan4_rep.get("live_execution_bridge_verification", {})

    # Strip large raw trade arrays from certified_records in final summary
    for scan in (plan1_scan, plan2_scan, plan3_scan):
        scan["certified_strategies"] = [
            {
                "strategy_id": r.get("strategy_id") or r.get("candidate_id"),
                "symbol": r.get("symbol"),
                "wave": r.get("_wave"),
                "family": r.get("family"),
                "tf": r.get("tf"),
                "tier": r.get("holdout_tier") or r.get("tier"),
                "holdout_viability": r.get("holdout_viability", {}),
            }
            for r in scan.pop("certified_records")
        ]

    report: Dict[str, Any] = {
        "schema": "trd_four_frontiers_experiment_report_v1",
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "compile_elapsed_s": round(time.perf_counter() - t0, 2),
        "v5_baseline": {
            "account_basis_usd": rep_10yr.get("account_basis_usd", 10000.0),
            "gate0_verified_count": v5_g0_cnt,
            "all_certified_fleet": {
                k: rep_10yr.get("all_certified_fleet", {}).get(k)
                for k in ("strategy_count", "symbols", "comb_ann_return_pct", "worst_dd_pct", "portfolio_calmar")
            },
            "non_overlapping_fleet": {
                k: rep_10yr.get("non_overlapping_fleet", {}).get(k)
                for k in ("strategy_count", "symbols", "comb_ann_return_pct", "worst_dd_pct", "portfolio_calmar")
            },
            "diversified_one_per_symbol": {
                k: rep_10yr.get("diversified_one_per_symbol", {}).get(k)
                for k in ("strategy_count", "symbols", "comb_ann_return_pct", "worst_dd_pct", "portfolio_calmar")
            },
        },
        "frontiers": {
            "plan1_multipair": plan1_scan,
            "plan2_microstructure": plan2_scan,
            "plan3_multiasset": plan3_scan,
            "plan4_portfolio": {
                "status": "VERIFIED" if plan4_rep else "MISSING",
                "non_overlapping_schemes_summary": {
                    sch: {
                        k: v
                        for k, v in sb.items()
                        if k
                        in (
                            "comb_ann_return_pct",
                            "worst_dd_pct",
                            "portfolio_calmar",
                            "stress_comb_ann_return_pct",
                            "stress_worst_dd_pct",
                            "stress_portfolio_calmar",
                        )
                    }
                    for sch, sb in (plan4_non_ov.get("schemes") or {}).items()
                },
                "non_overlapping_monte_carlo_2000": {
                    sch: {
                        k: mc.get(k)
                        for k in (
                            "n_paths",
                            "p05_ann_return_pct",
                            "median_ann_return_pct",
                            "p95_max_dd_pct",
                            "p05_calmar",
                            "prob_stress_13x_positive",
                        )
                    }
                    for sch, mc in plan4_mc_non_ov.items()
                },
                "live_execution_bridge_summary": {
                    "loaded_strategy_count": plan4_bridge.get("loaded_strategy_count", 0),
                    "causal_signal_parity": {
                        k: v
                        for k, v in (plan4_bridge.get("causal_signal_parity") or {}).items()
                        if k != "per_strategy"
                    },
                    "streaming_replay_latency": (
                        plan4_bridge.get("streaming_replay_16_m15_bars") or {}
                    ).get("per_symbol_bar_eval_latency"),
                },
            },
        },
        "global_gate0_audit": {
            "v5_baseline_verified": v5_g0_cnt,
            "frontiers_p1_to_p3_checked": p13_checked,
            "frontiers_p1_to_p3_passed": p13_passed,
            "frontiers_p1_to_p3_violations": p13_viol,
            "total_verified": v5_g0_cnt + p13_passed,
            "all_passed": (p13_passed == p13_checked and p13_viol == 0),
        },
        "multi_frontier_combined_simulations": {
            "schemes_evaluated": list(COMBINED_SCHEMES),
            "v5_baseline_21": sim_v5,
            "v5_plus_plan1_plan2": sim_v5_p12,
            "plan3_non_fx_sleeve": sim_p3,
            "four_frontier_multiasset_stack": sim_4f,
        },
    }

    target = out_path if out_path is not None else (v5_dir / "FOUR_FRONTIERS_EXPERIMENT_REPORT.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Compile Four-Frontiers Master Experiment Report.")
    parser.add_argument(
        "--out",
        default=str(ROOT_DIR / "v5.0" / "FOUR_FRONTIERS_EXPERIMENT_REPORT.json"),
        help="Output JSON report path.",
    )
    parser.add_argument(
        "--skip-live-gate0",
        action="store_true",
        help="Use JSON-reported Gate-0 status without re-executing .py smoke tests.",
    )
    args = parser.parse_args()

    rep = compile_master_report(
        root_dir=ROOT_DIR,
        out_path=Path(args.out),
        verify_gate0_live=not bool(args.skip_live_gate0),
    )

    print(f"[MASTER REPORT SAVED] {args.out} ({rep['compile_elapsed_s']}s)", flush=True)
    g0 = rep["global_gate0_audit"]
    print(
        f"  Global Gate-0 Audit: v5.0={g0['v5_baseline_verified']}, "
        f"Frontiers P1-P3={g0['frontiers_p1_to_p3_passed']}/{g0['frontiers_p1_to_p3_checked']} "
        f"(violations={g0['frontiers_p1_to_p3_violations']}, all_passed={g0['all_passed']})",
        flush=True,
    )
    for fk in ("plan1_multipair", "plan2_microstructure", "plan3_multiasset"):
        fd = rep["frontiers"][fk]
        t = fd["totals"]
        print(
            f"  {fk:<22} | status={fd['status']:<15} | syms={t['symbols_reported']} "
            f"tested={t['tested_configs']} disc_surv={t['disc_survivors']} "
            f"finalists={t['holdout_finalists']} cert={t['certified_total']}",
            flush=True,
        )
    mf = rep["multi_frontier_combined_simulations"]
    print("  Multi-Frontier Combined Simulations (A0 / A2 / A4 / A7):", flush=True)
    for sname in ("v5_baseline_21", "v5_plus_plan1_plan2", "plan3_non_fx_sleeve", "four_frontier_multiasset_stack"):
        sb = mf[sname]
        if not sb.get("schemes"):
            print(f"    {sname:<32} | status={sb['status']} (strats={sb['strategy_count']})", flush=True)
            continue
        parts = []
        for sch in COMBINED_SCHEMES:
            sc = sb["schemes"][sch]
            parts.append(f"{sch[:2]}={sc['comb_ann_return_pct']:+.1f}%/DD{sc['worst_dd_pct']:.1f}%/Cal{sc['portfolio_calmar']:.2f}")
        print(f"    {sname:<32} | strats={sb['strategy_count']:2d} | {' | '.join(parts)}", flush=True)


if __name__ == "__main__":
    main()
