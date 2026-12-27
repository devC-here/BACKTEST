#!/usr/bin/env python3
"""
Multi-Pair 10-Year Blind Holdout Portfolio Verifier (`scripts/build_10yr_portfolio_report.py`)
===============================================================================================
1. Verifies Gate-0 truncation causality (`0` violations) on every certified strategy in
   `deployable_10yr_fleet/FLEET_MANIFEST.json`.
2. Aggregates chronological `(exit_time_ms, ret_pct)` Holdout trade series per era
   (`era_2015_2019` and `era_2021_2026`, NEVER stitched across the 2019-2021 gap) for:
   - `all_certified_fleet`: all certified strategies in `FLEET_MANIFEST.json`.
   - `diversified_one_per_symbol`: top 1 certified strategy per unique symbol.
3. Saves `deployable_10yr_fleet/PORTFOLIO_10YR_REPORT.json`.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ta_edge_sop.ta_core import _max_dd_pct, smoke_test_rendered_strategy  # noqa: E402

ERA_YEARS = 100.0 / 52.0  # 1.9231 years per quarantined Holdout era


def _era_portfolio_stats(tr_pairs: List[List[float]], years: float = ERA_YEARS) -> Dict[str, Any]:
    if not tr_pairs:
        return {
            "years": round(years, 4),
            "trades": 0,
            "trades_per_yr": 0.0,
            "wr": 0.0,
            "pf": 0.0,
            "total_return_pct": 0.0,
            "ann_return_pct": 0.0,
            "max_dd_pct": 0.0,
            "calmar": 0.0,
        }
    ordered = sorted(tr_pairs, key=lambda x: int(x[0]))
    ret = np.asarray([float(x[1]) for x in ordered], dtype=np.float64)
    n = len(ret)
    tot_ret = float(np.sum(ret))
    ann_ret = tot_ret / max(years, 0.1)
    dd_pct = _max_dd_pct(ret)
    gp = float(np.sum(ret[ret > 0.0]))
    gl = float(np.abs(np.sum(ret[ret < 0.0])))
    pf = round(gp / gl, 2) if gl > 0 else (99.0 if gp > 0 else 0.0)
    wr = round(float(np.mean(ret > 0.0) * 100.0), 1)
    calmar = round(ann_ret / max(dd_pct, 0.20), 2) if tot_ret > 0.0 else 0.0
    return {
        "years": round(years, 4),
        "trades": int(n),
        "trades_per_yr": round(n / max(years, 0.1), 1),
        "wr": wr,
        "pf": pf,
        "total_return_pct": round(tot_ret, 2),
        "ann_return_pct": round(ann_ret, 2),
        "max_dd_pct": round(dd_pct, 2),
        "calmar": calmar,
    }


def _build_portfolio_block(name: str, strats: List[Dict[str, Any]]) -> Dict[str, Any]:
    tr15: List[List[float]] = []
    tr21: List[List[float]] = []
    st15: List[List[float]] = []
    st21: List[List[float]] = []
    for s in strats:
        tr15.extend(s.get("holdout_15_19_tr", []))
        tr21.extend(s.get("holdout_21_26_tr", []))
        st15.extend(s.get("holdout_15_19_stress_tr", []))
        st21.extend(s.get("holdout_21_26_stress_tr", []))

    e15 = _era_portfolio_stats(tr15)
    e21 = _era_portfolio_stats(tr21)
    s15 = _era_portfolio_stats(st15)
    s21 = _era_portfolio_stats(st21)
    comb_ann = round((e15["total_return_pct"] + e21["total_return_pct"]) / (2.0 * ERA_YEARS), 2)
    worst_dd = round(max(e15["max_dd_pct"], e21["max_dd_pct"]), 2)
    port_cal = round(comb_ann / max(worst_dd, 0.20), 2) if comb_ann > 0.0 else 0.0
    return {
        "portfolio_name": name,
        "strategy_count": len(strats),
        "symbols": sorted({s["symbol"] for s in strats}),
        "strategy_ids": [s["strategy_id"] for s in strats],
        "comb_ann_return_pct": comb_ann,
        "worst_dd_pct": worst_dd,
        "portfolio_calmar": port_cal,
        "era_2015_2019": e15,
        "era_2021_2026": e21,
        "era_2015_2019_stress_13x": s15,
        "era_2021_2026_stress_13x": s21,
    }


def _sym_ts_overlap_pct(ts_a: List[int], ts_b: List[int], tol_ms: int = 2 * 3600_000) -> float:
    if not ts_a or not ts_b:
        return 0.0
    a = np.sort(np.asarray(ts_a, dtype=np.int64))
    b = np.sort(np.asarray(ts_b, dtype=np.int64))
    small, large = (a, b) if len(a) <= len(b) else (b, a)
    idx = np.searchsorted(large, small)
    matched = 0
    for i, pos in enumerate(idx):
        best_diff = tol_ms + 1
        if pos < len(large):
            best_diff = min(best_diff, abs(int(large[pos]) - int(small[i])))
        if pos > 0:
            best_diff = min(best_diff, abs(int(large[pos - 1]) - int(small[i])))
        if best_diff <= tol_ms:
            matched += 1
    return 100.0 * float(matched) / float(len(small))


def _select_non_overlapping(
    strategies: List[Dict[str, Any]],
    max_ov_pct: float = 35.0,
) -> List[Dict[str, Any]]:
    ts_cache_p = ROOT_DIR / "scratch" / "ta_waves" / "certified_ts_cache.json"
    ts_cache: Dict[str, Dict[str, Dict[str, List[int]]]] = (
        json.loads(ts_cache_p.read_text(encoding="utf-8")) if ts_cache_p.exists() else {}
    )
    ranked = sorted(
        strategies,
        key=lambda x: float(x.get("holdout_viability", {}).get("comb_ann_return_pct", 0.0))
        * min(float(x.get("holdout_15_19", {}).get("calmar", 0.0)), float(x.get("holdout_21_26", {}).get("calmar", 0.0))),
        reverse=True,
    )
    kept: List[Dict[str, Any]] = []
    for s in ranked:
        sym = s["symbol"]
        sid = s["strategy_id"]
        s_ent = ts_cache.get(sym, {}).get(sid, {})
        dup = False
        for k in kept:
            if k["symbol"] != sym:
                continue
            k_ent = ts_cache.get(sym, {}).get(k["strategy_id"], {})
            if s_ent.get("h15") and k_ent.get("h15") and s_ent.get("h21") and k_ent.get("h21"):
                ov15 = _sym_ts_overlap_pct(s_ent["h15"], k_ent["h15"], tol_ms=15 * 60_000)
                ov21 = _sym_ts_overlap_pct(s_ent["h21"], k_ent["h21"], tol_ms=15 * 60_000)
            else:
                ov15 = _sym_ts_overlap_pct(
                    [int(x[0]) for x in s.get("holdout_15_19_tr", [])],
                    [int(x[0]) for x in k.get("holdout_15_19_tr", [])],
                    tol_ms=30 * 60_000,
                )
                ov21 = _sym_ts_overlap_pct(
                    [int(x[0]) for x in s.get("holdout_21_26_tr", [])],
                    [int(x[0]) for x in k.get("holdout_21_26_tr", [])],
                    tol_ms=30 * 60_000,
                )
            if max(ov15, ov21) >= max_ov_pct:
                dup = True
                break
        if not dup:
            kept.append(s)
    return kept


def _render_v5_readme(report: Dict[str, Any], strategies: List[Dict[str, Any]]) -> str:
    all_p = report["all_certified_fleet"]
    non_ov_p = report["non_overlapping_fleet"]
    div_p = report["diversified_one_per_symbol"]
    lines = [
        "# TRD v5.0 Certified 10-Year Institutional FX Fleet",
        "",
        "## Specification",
        f"- **Account Basis**: `${report.get('account_basis_usd', 10000.0):,.2f}` (max `1` open position per strategy)",
        "- **Validation**: Discontinuous 10-Year Raw-Tick Blind Holdouts (`era_2015_2019` Weeks 81–180 and `era_2021_2026` Weeks 101–200; never stitched)",
        "- **Gate-0 Causality**: Verified `0` truncation/lookahead violations across all certified strategies (`smoke_test_rendered_strategy`)",
        "",
        "## Multi-Pair Portfolio Summary",
        "| Portfolio | Strategies | Symbols | Comb Return | Worst DD | Portfolio Calmar | 2015–19 Holdout | 2021–26 Holdout | 1.30x Stress (15–19 / 21–26) |",
        "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |",
        f"| `all_certified_fleet` | {all_p['strategy_count']} | {', '.join(all_p['symbols'])} | **{all_p['comb_ann_return_pct']:+.2f}%/yr** | {all_p['worst_dd_pct']:.2f}% | **{all_p['portfolio_calmar']:.2f}** | {all_p['era_2015_2019']['ann_return_pct']:+.2f}%/yr (DD {all_p['era_2015_2019']['max_dd_pct']:.2f}%) | {all_p['era_2021_2026']['ann_return_pct']:+.2f}%/yr (DD {all_p['era_2021_2026']['max_dd_pct']:.2f}%) | {all_p['era_2015_2019_stress_13x']['ann_return_pct']:+.2f}% / {all_p['era_2021_2026_stress_13x']['ann_return_pct']:+.2f}%/yr |",
        f"| `non_overlapping_fleet` | {non_ov_p['strategy_count']} | {', '.join(non_ov_p['symbols'])} | **{non_ov_p['comb_ann_return_pct']:+.2f}%/yr** | {non_ov_p['worst_dd_pct']:.2f}% | **{non_ov_p['portfolio_calmar']:.2f}** | {non_ov_p['era_2015_2019']['ann_return_pct']:+.2f}%/yr (DD {non_ov_p['era_2015_2019']['max_dd_pct']:.2f}%) | {non_ov_p['era_2021_2026']['ann_return_pct']:+.2f}%/yr (DD {non_ov_p['era_2021_2026']['max_dd_pct']:.2f}%) | {non_ov_p['era_2015_2019_stress_13x']['ann_return_pct']:+.2f}% / {non_ov_p['era_2021_2026_stress_13x']['ann_return_pct']:+.2f}%/yr |",
        f"| `diversified_one_per_symbol` | {div_p['strategy_count']} | {', '.join(div_p['symbols'])} | **{div_p['comb_ann_return_pct']:+.2f}%/yr** | {div_p['worst_dd_pct']:.2f}% | **{div_p['portfolio_calmar']:.2f}** | {div_p['era_2015_2019']['ann_return_pct']:+.2f}%/yr (DD {div_p['era_2015_2019']['max_dd_pct']:.2f}%) | {div_p['era_2021_2026']['ann_return_pct']:+.2f}%/yr (DD {div_p['era_2021_2026']['max_dd_pct']:.2f}%) | {div_p['era_2015_2019_stress_13x']['ann_return_pct']:+.2f}% / {div_p['era_2021_2026_stress_13x']['ann_return_pct']:+.2f}%/yr |",
        "",
        "## Certified Strategies",
        "| Symbol | Strategy ID | Family | Sizing | Tier | Comb Return | 2015–19 Holdout | 2021–26 Holdout | File |",
        "| --- | --- | --- | --- | --- | ---: | --- | --- | --- |",
    ]
    for s in strategies:
        v = s["holdout_viability"]
        h15 = s["holdout_15_19"]
        h21 = s["holdout_21_26"]
        smode = s.get("sizing_mode", "fixed_lot")
        if smode == "atr_norm":
            smode = f"atr_norm (${float(s.get('target_risk_usd', 68.0)):.0f})"
        else:
            smode = "fixed 0.20"
        rel_file = str(s["file"]).replace("v5.0/", "")
        lines.append(
            f"| {s['symbol']} | `{s['strategy_id']}` | {s['family']} | {smode} | `{s['tier']}` | **{v['comb_ann_return_pct']:+.2f}%/yr** | "
            f"{h15['ann_return_pct']:+.2f}%/yr (DD {h15['max_dd_pct']:.2f}%, Cal {h15['calmar']:.2f}, PF {h15['pf']:.2f}, {h15['trades']}t) | "
            f"{h21['ann_return_pct']:+.2f}%/yr (DD {h21['max_dd_pct']:.2f}%, Cal {h21['calmar']:.2f}, PF {h21['pf']:.2f}, {h21['trades']}t) | `{rel_file}` |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    v5_dir = ROOT_DIR / "v5.0"
    v5_mf_path = v5_dir / "FLEET_MANIFEST.json"
    mf_path = v5_mf_path if v5_mf_path.exists() else (ROOT_DIR / "deployable_10yr_fleet" / "FLEET_MANIFEST.json")
    mf = json.loads(mf_path.read_text(encoding="utf-8"))
    strategies = mf.get("strategies", [])

    smoke_results: List[Dict[str, Any]] = []
    for s in strategies:
        fp = ROOT_DIR / str(s["file"])
        res = smoke_test_rendered_strategy(fp.read_text(encoding="utf-8"), symbol=s["symbol"])
        smoke_results.append({"strategy_id": s["strategy_id"], "symbol": s["symbol"], **res})
        assert res["ok"] and res["violations"] == 0, f"Gate-0 failed for {s['strategy_id']}: {res}"

    by_sym: Dict[str, List[Dict[str, Any]]] = {}
    for s in strategies:
        by_sym.setdefault(s["symbol"], []).append(s)
    div_strats: List[Dict[str, Any]] = []
    for sym in sorted(by_sym):
        best = max(
            by_sym[sym],
            key=lambda x: float(x.get("holdout_viability", {}).get("comb_ann_return_pct", 0.0))
            * min(float(x.get("holdout_15_19", {}).get("calmar", 0.0)), float(x.get("holdout_21_26", {}).get("calmar", 0.0))),
        )
        div_strats.append(best)

    non_ov_strats = _select_non_overlapping(strategies, max_ov_pct=35.0)
    report = {
        "schema": "trd_10yr_portfolio_v1",
        "account_basis_usd": mf.get("account_basis_usd", 10000.0),
        "gate0_verified_count": len(smoke_results),
        "smoke_checks": smoke_results,
        "all_certified_fleet": _build_portfolio_block("all_certified_fleet", strategies),
        "non_overlapping_fleet": _build_portfolio_block("non_overlapping_fleet", non_ov_strats),
        "diversified_one_per_symbol": _build_portfolio_block("diversified_one_per_symbol", div_strats),
    }

    v5_dir.mkdir(parents=True, exist_ok=True)
    v5_out_path = v5_dir / "PORTFOLIO_10YR_REPORT.json"
    v5_out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    (v5_dir / "README.md").write_text(_render_v5_readme(report, strategies), encoding="utf-8")
    out_path = ROOT_DIR / "deployable_10yr_fleet" / "PORTFOLIO_10YR_REPORT.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[PORTFOLIO REPORT SAVED] {v5_out_path} (+ {out_path})", flush=True)
    for k in ("all_certified_fleet", "non_overlapping_fleet", "diversified_one_per_symbol"):
        p = report[k]
        print(
            f"  {k:<26} | strats={p['strategy_count']} syms={len(p['symbols'])} | "
            f"Comb={p['comb_ann_return_pct']:+.2f}%/yr WorstDD={p['worst_dd_pct']:.2f}% PortCalmar={p['portfolio_calmar']:.2f} | "
            f"15-19={p['era_2015_2019']['ann_return_pct']:+.2f}% (DD={p['era_2015_2019']['max_dd_pct']:.2f}%) | "
            f"21-26={p['era_2021_2026']['ann_return_pct']:+.2f}% (DD={p['era_2021_2026']['max_dd_pct']:.2f}%)",
            flush=True,
        )


if __name__ == "__main__":
    main()
