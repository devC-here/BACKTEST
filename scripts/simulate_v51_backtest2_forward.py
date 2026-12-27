#!/usr/bin/env python3
"""
v5.1 Forward Out-of-Sample Portfolio Simulator (`backtest-2`: Oct 4 – Dec 11, 2026)
===================================================================================
Evaluates all `83` certified `v5.1` strategies (`63` default active + `20` optional
overlapping + `13`-symbol Deriv-compatible subset + standalone FX/Non-FX/Indices/Stocks
slices) across `era_2026_10_12` (`W1..W10`) on both `1.0x` base spread and `1.30x` stress,
emitting strictly ZERO-`$` JSON and Markdown reports under `v5.1/backtest_results_backtest2/`.

Usage:
  .venv\\Scripts\\python.exe -u scripts/simulate_v51_backtest2_forward.py
"""
from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts import simulate_v51_deployed_portfolio as sim_mod  # noqa: E402

FORWARD_ERA_NAME: str = "era_2026_10_12"
DEFAULT_RESULTS_DIR: Path = ROOT_DIR / "v5.1" / "backtest_results_backtest2"
DEFAULT_MANIFEST_PATH: Path = ROOT_DIR / "v5.1" / "FLEET_MANIFEST.json"

DERIV_13_SYMBOLS: Tuple[str, ...] = (
    "AUDJPY", "AUDUSD", "EURJPY", "EURUSD", "GBPJPY", "GBPUSD", "USDCAD", "USDCHF",
    "XAUUSD",
    "SPXUSD", "UKXGBP", "FRXEUR", "HKXHKD",
)

EXP_ORDER: Tuple[str, ...] = (
    "v51_nonov_shield24_ccy4",
    "v51_nonov_shield24_stress13x",
    "v51_all_shield24_ccy4",
    "v51_all_shield24_stress13x",
    "v51_nonov_shield20",
    "v51_shield8",
    "deriv_13sym_shield24_ccy4",
    "fx_only_nonov_shield20",
    "non_fx_only_shield12",
    "indices_only_nonov_shield8_1x",
    "stocks_only_nonov_shield8_1x",
    "v51_strict_only_shield20",
    "v51_all_raw",
)


def _build_bt2_configs() -> Tuple[Tuple[sim_mod.PortfolioExperimentConfig, Optional[Tuple[str, ...]]], ...]:
    caps = dict(sim_mod.DEFAULT_ASSET_CLASS_CAPS)
    all_ac = sim_mod.ALL_ASSET_CLASSES
    non_fx = sim_mod.NON_FX_ASSET_CLASSES
    return (
        (
            sim_mod.PortfolioExperimentConfig(
                exp_id="v51_nonov_shield24_ccy4",
                description="Recommended Default 63 Non-Ov, Shield24 + CCY 4/6 @ 1.0x",
                asset_classes=all_ac,
                subset="non_overlapping",
                concurrency_cap=24,
                symbol_max_concurrent=2,
                post_sl_symbol_cooldown_minutes=30,
                friday_cutoff_hour_utc=19,
                currency_net_cap=4,
                currency_gross_cap=6,
                asset_class_caps=dict(caps),
                pass_type="1x",
            ),
            None,
        ),
        (
            sim_mod.PortfolioExperimentConfig(
                exp_id="v51_nonov_shield24_stress13x",
                description="Recommended Default 63 Non-Ov, Shield24 + CCY 4/6 @ 1.30x stress",
                asset_classes=all_ac,
                subset="non_overlapping",
                concurrency_cap=24,
                symbol_max_concurrent=2,
                post_sl_symbol_cooldown_minutes=30,
                friday_cutoff_hour_utc=19,
                currency_net_cap=4,
                currency_gross_cap=6,
                asset_class_caps=dict(caps),
                pass_type="stress_1.3x",
            ),
            None,
        ),
        (
            sim_mod.PortfolioExperimentConfig(
                exp_id="v51_all_shield24_ccy4",
                description="Unified Dashboard All-83 Mode, Shield24 + CCY 4/6 @ 1.0x",
                asset_classes=all_ac,
                subset="all",
                concurrency_cap=24,
                symbol_max_concurrent=2,
                post_sl_symbol_cooldown_minutes=30,
                friday_cutoff_hour_utc=19,
                currency_net_cap=4,
                currency_gross_cap=6,
                asset_class_caps=dict(caps),
                pass_type="1x",
            ),
            None,
        ),
        (
            sim_mod.PortfolioExperimentConfig(
                exp_id="v51_all_shield24_stress13x",
                description="Unified Dashboard All-83 Mode, Shield24 + CCY 4/6 @ 1.30x stress",
                asset_classes=all_ac,
                subset="all",
                concurrency_cap=24,
                symbol_max_concurrent=2,
                post_sl_symbol_cooldown_minutes=30,
                friday_cutoff_hour_utc=19,
                currency_net_cap=4,
                currency_gross_cap=6,
                asset_class_caps=dict(caps),
                pass_type="stress_1.3x",
            ),
            None,
        ),
        (
            sim_mod.PortfolioExperimentConfig(
                exp_id="v51_nonov_shield20",
                description="Conservative 63 Non-Ov, Shield20 + CCY 3/5 @ 1.0x",
                asset_classes=all_ac,
                subset="non_overlapping",
                concurrency_cap=20,
                symbol_max_concurrent=2,
                post_sl_symbol_cooldown_minutes=30,
                friday_cutoff_hour_utc=19,
                currency_net_cap=3,
                currency_gross_cap=5,
                asset_class_caps=dict(caps),
                pass_type="1x",
            ),
            None,
        ),
        (
            sim_mod.PortfolioExperimentConfig(
                exp_id="v51_shield8",
                description="Pure Shield8 (63 Non-Ov, Guards 1-8 ON, Guards 9-10 OFF) @ 1.0x",
                asset_classes=all_ac,
                subset="non_overlapping",
                concurrency_cap=24,
                symbol_max_concurrent=2,
                post_sl_symbol_cooldown_minutes=30,
                friday_cutoff_hour_utc=19,
                currency_net_cap=None,
                currency_gross_cap=None,
                asset_class_caps=dict(caps),
                pass_type="1x",
            ),
            None,
        ),
        (
            sim_mod.PortfolioExperimentConfig(
                exp_id="deriv_13sym_shield24_ccy4",
                description="Local Deriv-Demo MT5 13-Symbol Subset (FX+XAUUSD+4 Indices), Shield24 + CCY 4/6 @ 1.0x",
                asset_classes=("forex", "metal", "index"),
                subset="non_overlapping",
                concurrency_cap=24,
                symbol_max_concurrent=2,
                post_sl_symbol_cooldown_minutes=30,
                friday_cutoff_hour_utc=19,
                currency_net_cap=4,
                currency_gross_cap=6,
                asset_class_caps=dict(caps),
                pass_type="1x",
            ),
            DERIV_13_SYMBOLS,
        ),
        (
            sim_mod.PortfolioExperimentConfig(
                exp_id="fx_only_nonov_shield20",
                description="FX-only 25 Non-Ov, Shield20 @ 1.0x",
                asset_classes=("forex",),
                subset="non_overlapping",
                concurrency_cap=20,
                symbol_max_concurrent=2,
                post_sl_symbol_cooldown_minutes=30,
                friday_cutoff_hour_utc=19,
                currency_net_cap=3,
                currency_gross_cap=5,
                asset_class_caps=None,
                pass_type="1x",
            ),
            None,
        ),
        (
            sim_mod.PortfolioExperimentConfig(
                exp_id="non_fx_only_shield12",
                description="Non-FX (Metals/Indices/Stocks), Shield12 @ 1.0x",
                asset_classes=non_fx,
                subset="all",
                concurrency_cap=12,
                symbol_max_concurrent=2,
                post_sl_symbol_cooldown_minutes=30,
                friday_cutoff_hour_utc=19,
                currency_net_cap=None,
                currency_gross_cap=None,
                asset_class_caps=dict(caps),
                pass_type="1x",
            ),
            None,
        ),
        (
            sim_mod.PortfolioExperimentConfig(
                exp_id="indices_only_nonov_shield8_1x",
                description="Equity Indices Only (11 strats, 4 syms), Shield8 cap=8 @ 1.0x",
                asset_classes=("index",),
                subset="non_overlapping",
                concurrency_cap=8,
                symbol_max_concurrent=2,
                post_sl_symbol_cooldown_minutes=30,
                friday_cutoff_hour_utc=19,
                currency_net_cap=None,
                currency_gross_cap=None,
                asset_class_caps=None,
                pass_type="1x",
            ),
            None,
        ),
        (
            sim_mod.PortfolioExperimentConfig(
                exp_id="stocks_only_nonov_shield8_1x",
                description="US Stocks Only (24 Non-Ov, 4 syms), Shield8 cap=6 @ 1.0x",
                asset_classes=("stock",),
                subset="non_overlapping",
                concurrency_cap=6,
                symbol_max_concurrent=2,
                post_sl_symbol_cooldown_minutes=30,
                friday_cutoff_hour_utc=19,
                currency_net_cap=None,
                currency_gross_cap=None,
                asset_class_caps=None,
                pass_type="1x",
            ),
            None,
        ),
        (
            sim_mod.PortfolioExperimentConfig(
                exp_id="v51_strict_only_shield20",
                description="STRICT_DEPLOYABLE Only, Shield20 + CCY 3/5 @ 1.0x",
                asset_classes=all_ac,
                subset="all",
                concurrency_cap=20,
                symbol_max_concurrent=2,
                post_sl_symbol_cooldown_minutes=30,
                friday_cutoff_hour_utc=19,
                currency_net_cap=3,
                currency_gross_cap=5,
                asset_class_caps=dict(caps),
                tiers=("STRICT_DEPLOYABLE",),
                pass_type="1x",
            ),
            None,
        ),
        (
            sim_mod.PortfolioExperimentConfig(
                exp_id="v51_all_raw",
                description="Unconstrained Baseline (All 83, No Guards) @ 1.0x",
                asset_classes=all_ac,
                subset="all",
                concurrency_cap=999,
                symbol_max_concurrent=999,
                post_sl_symbol_cooldown_minutes=0,
                friday_cutoff_hour_utc=None,
                currency_net_cap=None,
                currency_gross_cap=None,
                asset_class_caps=None,
                pass_type="1x",
            ),
            None,
        ),
    )


def _remap_forward_era(rows: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for r in rows:
        d = dict(r)
        if str(d.get("era")) == FORWARD_ERA_NAME:
            d["era"] = "era_2021_2026"
        out.append(d)
    return out


def _compute_weekly_breakdown(trades: Sequence[Mapping[str, Any]], lot_divisor: float = 3.0) -> List[Dict[str, Any]]:
    by_wk: Dict[int, List[Mapping[str, Any]]] = defaultdict(list)
    for t in trades:
        by_wk[int(t["week_num"])].append(t)
    wks = sorted(set(range(1, 11)) | set(by_wk.keys()))
    out: List[Dict[str, Any]] = []
    wk_years = 7.0 / 365.25
    for wk in wks:
        sub = by_wk.get(wk, [])
        m = sim_mod.compute_r_curve_metrics(sub, years=wk_years, lot_divisor=lot_divisor)
        out.append({
            "week_num": int(wk),
            "trades": m["trades"],
            "win_rate_pct": m["win_rate_pct"],
            "net_pips": m["net_pips"],
            "total_r": m["total_r"],
            "max_dd_r": m["max_dd_r"],
            "profit_factor_r": m["profit_factor_r"],
            "fixed_return_pct": m["implied_fixed_return_pct"],
            "compounded_return_pct": m["compounded_return_pct"],
            "compounded_max_dd_pct": m["compounded_max_dd_pct"],
        })
    return out


def _compute_per_strategy_list(
    trades: Sequence[Mapping[str, Any]],
    full_years: float,
    nonov_set: set[str],
    lot_divisor: float = 3.0,
) -> List[Dict[str, Any]]:
    by_sid: Dict[str, List[Mapping[str, Any]]] = defaultdict(list)
    for t in trades:
        by_sid[str(t["strategy_id"])].append(t)
    rows: List[Dict[str, Any]] = []
    for sid, sub in by_sid.items():
        m = sim_mod.compute_r_curve_metrics(sub, years=full_years, lot_divisor=lot_divisor)
        rows.append({
            "strategy_id": sid,
            "symbol": str(sub[0]["symbol"]).upper(),
            "asset_class": str(sub[0]["asset_class"]).lower(),
            "tier": str(sub[0]["tier"]),
            "in_non_overlapping": sid in nonov_set,
            "trades": m["trades"],
            "win_rate_pct": m["win_rate_pct"],
            "net_pips": m["net_pips"],
            "total_r": m["total_r"],
            "max_dd_r": m["max_dd_r"],
            "calmar_r": m["calmar_r"],
            "profit_factor_r": m["profit_factor_r"],
        })
    rows.sort(key=lambda r: (-float(r["total_r"]), str(r["strategy_id"])))
    return rows


def run_backtest2_forward_simulation(
    *,
    results_dir: Path = DEFAULT_RESULTS_DIR,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    lot_divisor: float = 3.0,
) -> Dict[str, Any]:
    rdir = Path(results_dir)
    raw_1x = sim_mod.load_raw_trades_csv(rdir / "v51_backtest2_raw_trades_1x.csv")
    raw_13x = sim_mod.load_raw_trades_csv(rdir / "v51_backtest2_raw_trades_stress13x.csv")
    spans_raw = sim_mod.load_era_spans_json(rdir / "raw_shards_era_spans.json")

    raw_1x_mapped = _remap_forward_era(raw_1x)
    raw_13x_mapped = _remap_forward_era(raw_13x)
    spans_mapped = _remap_forward_era(spans_raw)

    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    all_mf_sids = {str(s["strategy_id"]).strip() for s in (manifest.get("strategies") or []) if s.get("strategy_id")}
    nonov_set = {str(r["strategy_id"]) for r in raw_1x if int(r.get("in_non_overlapping", 0)) == 1}

    configs = _build_bt2_configs()
    experiments: Dict[str, Any] = {}
    comparison_rows: List[Dict[str, Any]] = []

    for cfg, sym_allow in configs:
        src = raw_13x_mapped if cfg.pass_type != "1x" else raw_1x_mapped
        cands = sim_mod._filter_candidates_for_config(src, cfg)
        if sym_allow is not None:
            allow_u = {s.upper() for s in sym_allow}
            cands = [c for c in cands if str(c["symbol"]).upper() in allow_u]

        elig_syms = sorted({str(t["symbol"]).upper() for t in cands})
        span_info = sim_mod.compute_span_years_for_symbols(elig_syms, spans_mapped, cands)
        full_years = max(float(span_info["full_years"]), 1.0 / 365.25)

        sim = sim_mod.simulate_portfolio_sweep(cands, cfg, span_info=span_info)
        admitted = sim["admitted"]

        sim_mod._write_trades_csv(rdir / f"trades_bt2_{cfg.exp_id}.csv", admitted)

        summary = sim_mod.compute_r_curve_metrics(admitted, full_years, lot_divisor=lot_divisor)
        weekly = _compute_weekly_breakdown(admitted, lot_divisor=lot_divisor)
        per_ac, per_sym = sim_mod._compute_group_breakdowns(admitted, span_info, lot_divisor=lot_divisor)
        per_strat = _compute_per_strategy_list(admitted, full_years, nonov_set, lot_divisor=lot_divisor)
        lot_scaling = [
            sim_mod.compute_r_curve_metrics(admitted, full_years, lot_divisor=ld)
            for ld in (3.0, 2.0, 1.5, 1.0)
        ]

        active_strats = len({str(t["strategy_id"]) for t in admitted})
        active_syms = len({str(t["symbol"]) for t in admitted})

        exp_obj = sim_mod.sanitize_zero_dollar_obj({
            "exp_id": cfg.exp_id,
            "description": cfg.description,
            "pass_type": cfg.pass_type,
            "subset": cfg.subset,
            "asset_classes": list(cfg.asset_classes),
            "span_info": span_info,
            "summary": summary,
            "weekly_breakdown": weekly,
            "per_asset_class": per_ac,
            "per_symbol": per_sym,
            "per_strategy": per_strat,
            "lot_divisor_scaling": lot_scaling,
            "concurrency": {
                "active_strategies_count": active_strats,
                "active_symbols_count": active_syms,
                "peak_concurrent_open": sim["peak_concurrent_open"],
                "avg_concurrent_open": sim["avg_concurrent_open"],
            },
            "guard_audit": {
                "raw_candidates": sim["raw_candidates"],
                "admitted_trades": len(admitted),
                "blocked_trades": sim["blocked_trades"],
                "guard_blocks": sim["guard_blocks"],
            },
        })
        experiments[cfg.exp_id] = exp_obj
        comparison_rows.append(sim_mod.sanitize_zero_dollar_obj({
            "exp_id": cfg.exp_id,
            "pass_type": cfg.pass_type,
            "active_strategies": active_strats,
            "active_symbols": active_syms,
            "trades": summary["trades"],
            "win_rate_pct": summary["win_rate_pct"],
            "net_pips": summary["net_pips"],
            "total_r": summary["total_r"],
            "ann_r": summary["ann_r"],
            "max_dd_r": summary["max_dd_r"],
            "calmar_r": summary["calmar_r"],
            "profit_factor_r": summary["profit_factor_r"],
            "implied_fixed_return_pct": summary["implied_fixed_return_pct"],
            "compounded_return_pct": summary["compounded_return_pct"],
            "compounded_max_dd_pct": summary["compounded_max_dd_pct"],
            "peak_concurrent_open": sim["peak_concurrent_open"],
        }))

    # Standalone raw per-strategy stats across ALL 83 strategies (1x and 1.30x)
    raw_by_sid_1x: Dict[str, List[Mapping[str, Any]]] = defaultdict(list)
    raw_by_sid_13x: Dict[str, List[Mapping[str, Any]]] = defaultdict(list)
    for t in raw_1x:
        raw_by_sid_1x[str(t["strategy_id"])].append(t)
    for t in raw_13x:
        raw_by_sid_13x[str(t["strategy_id"])].append(t)

    global_span = sim_mod.compute_span_years_for_symbols([], spans_mapped, raw_1x_mapped)
    fwd_years = max(float(global_span["full_years"]), 1.0 / 365.25)

    standalone_rows: List[Dict[str, Any]] = []
    for s in manifest.get("strategies") or []:
        sid = str(s["strategy_id"]).strip()
        sym = str(s["symbol"]).upper()
        ac = str(s["asset_class"]).lower()
        tier = str(s.get("tier") or "PORTFOLIO_COMPONENT")
        t1 = raw_by_sid_1x.get(sid, [])
        t13 = raw_by_sid_13x.get(sid, [])
        m1 = sim_mod.compute_r_curve_metrics(t1, years=fwd_years, lot_divisor=lot_divisor)
        m13 = sim_mod.compute_r_curve_metrics(t13, years=fwd_years, lot_divisor=lot_divisor)
        standalone_rows.append({
            "strategy_id": sid,
            "symbol": sym,
            "asset_class": ac,
            "tier": tier,
            "in_non_overlapping": sid in nonov_set,
            "trades_1x": m1["trades"],
            "win_rate_pct_1x": m1["win_rate_pct"],
            "total_r_1x": m1["total_r"],
            "max_dd_r_1x": m1["max_dd_r"],
            "pf_r_1x": m1["profit_factor_r"],
            "trades_13x": m13["trades"],
            "total_r_13x": m13["total_r"],
            "pf_r_13x": m13["profit_factor_r"],
        })
    standalone_rows.sort(key=lambda r: (-float(r["total_r_1x"]), str(r["strategy_id"])))

    raw_sids_seen = {r["strategy_id"] for r in standalone_rows if r["trades_1x"] > 0}
    pos_sids_1x = [r for r in standalone_rows if r["total_r_1x"] > 0]
    neg_sids_1x = [r for r in standalone_rows if r["total_r_1x"] < 0]
    zero_trade_sids = [r["strategy_id"] for r in standalone_rows if r["trades_1x"] == 0]

    report_payload = sim_mod.sanitize_zero_dollar_obj({
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "era": FORWARD_ERA_NAME,
        "window_utc": "2026-10-04 to 2026-12-11 (10 weeks)",
        "lot_divisor": lot_divisor,
        "risk_pct_per_r": round(0.75 / lot_divisor, 4),
        "span_years": round(fwd_years, 6),
        "manifest_strategy_count": len(all_mf_sids),
        "raw_trades_1x_count": len(raw_1x),
        "raw_trades_stress13x_count": len(raw_13x),
        "standalone_audit": {
            "total_strategies": len(standalone_rows),
            "active_trading_strategies_1x": len(raw_sids_seen),
            "zero_trade_strategies_1x": zero_trade_sids,
            "positive_r_strategies_1x": len(pos_sids_1x),
            "negative_r_strategies_1x": len(neg_sids_1x),
            "positive_r_strategies_13x": sum(1 for r in standalone_rows if r["total_r_13x"] > 0),
        },
        "comparison_rows": comparison_rows,
        "experiments": experiments,
        "standalone_strategies": standalone_rows,
    })
    sim_mod.assert_zero_dollar_tree(report_payload, "V51_BACKTEST2_FORWARD_REPORT")
    sim_mod._atomic_write_json(rdir / "V51_BACKTEST2_FORWARD_REPORT.json", report_payload)

    md_text = render_backtest2_markdown(report_payload)
    sim_mod._atomic_write_text(rdir / "V51_BACKTEST2_FORWARD_REPORT.md", md_text)
    return report_payload


def render_backtest2_markdown(rep: Mapping[str, Any]) -> str:
    exps = dict(rep.get("experiments") or {})
    rec = exps.get("v51_nonov_shield24_ccy4") or {}
    rec_sum = rec.get("summary") or {}
    rec_st = exps.get("v51_nonov_shield24_stress13x") or {}
    st_sum = rec_st.get("summary") or {}
    all83 = exps.get("v51_all_shield24_ccy4") or {}
    all83_sum = all83.get("summary") or {}
    deriv = exps.get("deriv_13sym_shield24_ccy4") or {}
    deriv_sum = deriv.get("summary") or {}
    sa = rep.get("standalone_audit") or {}

    lines: List[str] = [
        "# v5.1 Fresh Forward Out-of-Sample Report (`backtest-2`: Oct 4 – Dec 11, 2026)",
        "",
        "> [!NOTE]",
        "> Strictly causal raw-tick simulation (`tick_engine.core.engine.run_matching_loop`, `enforce_subsequent_tick=True`) across **10 unseen weeks (`2026-10-04` to `2026-12-11`, `devchaudharyyy2/trd-backtest-2`)** with causal historical warmup prepended strictly prior to Week 1 (`12` weeks for Stocks, `4` for Metals/Indices, `2` for FX). All metrics are strictly in **Pips, R-Multiples, Lots, and Percentage Returns** (ZERO currency symbols).",
        "",
        "## 1. Executive Forward OOS Summary",
        "",
        f"- **Default Non-Overlapping Fleet (`v51_nonov_shield24_ccy4`, `div = 3.0` / `0.25%/R`)**: `{int(rec_sum.get('trades', 0)):,}` trades | `Win % {float(rec_sum.get('win_rate_pct', 0.0)):.2f}%` | `{float(rec_sum.get('net_pips', 0.0)):+,.1f}` pips | **`{float(rec_sum.get('total_r', 0.0)):+.2f}R`** (`{float(rec_sum.get('ann_r', 0.0)):+.2f}R/yr` annualized) | Max DD `{float(rec_sum.get('max_dd_r', 0.0)):.2f}R` (`{float(rec_sum.get('compounded_max_dd_pct', 0.0)):.2f}%` comp DD) | **PF `{float(rec_sum.get('profit_factor_r', 0.0)):.3f}`** | Fixed Ret **`{float(rec_sum.get('implied_fixed_return_pct', 0.0)):+.2f}%`** | Comp Ret **`{float(rec_sum.get('compounded_return_pct', 0.0)):+.2f}%`**.",
        f"- **`1.30x` Spread + Slippage Stress (`v51_nonov_shield24_stress13x`)**: `{int(st_sum.get('trades', 0)):,}` trades | **`{float(st_sum.get('total_r', 0.0)):+.2f}R`** | Max DD `{float(st_sum.get('max_dd_r', 0.0)):.2f}R` (`{float(st_sum.get('compounded_max_dd_pct', 0.0)):.2f}%` comp DD) | PF `{float(st_sum.get('profit_factor_r', 0.0)):.3f}` | Comp Ret `{float(st_sum.get('compounded_return_pct', 0.0)):+.2f}%`.",
        f"- **Unified All-83 Dashboard Mode (`v51_all_shield24_ccy4`)**: `{int(all83_sum.get('trades', 0)):,}` trades | **`{float(all83_sum.get('total_r', 0.0)):+.2f}R`** | Max DD `{float(all83_sum.get('max_dd_r', 0.0)):.2f}R` (`{float(all83_sum.get('compounded_max_dd_pct', 0.0)):.2f}%` comp DD) | PF `{float(all83_sum.get('profit_factor_r', 0.0)):.3f}` | Comp Ret `{float(all83_sum.get('compounded_return_pct', 0.0)):+.2f}%`.",
        f"- **Local `Deriv-Demo` MT5 `13`-Symbol Subset (`deriv_13sym_shield24_ccy4`)**: `{int(deriv_sum.get('trades', 0)):,}` trades | **`{float(deriv_sum.get('total_r', 0.0)):+.2f}R`** | Max DD `{float(deriv_sum.get('max_dd_r', 0.0)):.2f}R` (`{float(deriv_sum.get('compounded_max_dd_pct', 0.0)):.2f}%` comp DD) | PF `{float(deriv_sum.get('profit_factor_r', 0.0)):.3f}` | Comp Ret `{float(deriv_sum.get('compounded_return_pct', 0.0)):+.2f}%`.",
        f"- **Standalone `83`-Strategy Breadth**: `{sa.get('active_trading_strategies_1x', 0)}/{sa.get('total_strategies', 0)}` active (`{len(sa.get('zero_trade_strategies_1x') or [])}` zero-trade) | **`{sa.get('positive_r_strategies_1x', 0)}` positive (`1.0x`)** | `{sa.get('positive_r_strategies_13x', 0)}` positive (`1.30x` stress).",
        "",
        "## 2. Portfolio Configuration Comparison (`backtest-2`: 10 Weeks)",
        "",
        "| Config (`exp_id`) | Pass | Active Strats | Syms | Trades | Win % | Net Pips | Total R | Ann R | Max DD R | Calmar R | PF (R) | Fixed Ret % | Comp Ret % | Comp DD % | Peak Open |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for row in rep.get("comparison_rows") or []:
        lines.append(
            f"| `{row['exp_id']}` | `{row['pass_type']}` | {row['active_strategies']} | {row['active_symbols']} | "
            f"{int(row['trades']):,} | {float(row['win_rate_pct']):.2f}% | {float(row['net_pips']):+,.1f} | "
            f"{float(row['total_r']):+.2f}R | {float(row['ann_r']):+.2f}R | {float(row['max_dd_r']):.2f}R | "
            f"{float(row['calmar_r']):.2f} | {float(row['profit_factor_r']):.3f} | "
            f"{float(row['implied_fixed_return_pct']):+.2f}% | {float(row['compounded_return_pct']):+.2f}% | "
            f"{float(row['compounded_max_dd_pct']):.2f}% | {row['peak_concurrent_open']} |"
        )

    lines.extend([
        "",
        "## 3. Week-by-Week Breakdown (`v51_nonov_shield24_ccy4`, `div = 3.0`)",
        "",
        "| Week | Trades | Win % | Net Pips | Total R | Max DD R | PF (R) | Fixed Ret % | Comp Ret % | Comp DD % |",
        "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for w in rec.get("weekly_breakdown") or []:
        lines.append(
            f"| W{int(w['week_num']):02d} | {int(w['trades']):,} | {float(w['win_rate_pct']):.2f}% | "
            f"{float(w['net_pips']):+,.1f} | {float(w['total_r']):+.2f}R | {float(w['max_dd_r']):.2f}R | "
            f"{float(w['profit_factor_r']):.3f} | {float(w['fixed_return_pct']):+.2f}% | "
            f"{float(w['compounded_return_pct']):+.2f}% | {float(w['compounded_max_dd_pct']):.2f}% |"
        )

    lines.extend([
        "",
        "## 4. Per-Asset-Class & Per-Symbol Contribution (`v51_nonov_shield24_ccy4`)",
        "",
        "| Asset Class | Active Strats | Trades | Win % | Net Pips | Total R | Max DD R | PF (R) | Share of R |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for ac in rec.get("per_asset_class") or []:
        lines.append(
            f"| `{ac['asset_class']}` | {ac['active_strategies']} | {int(ac['trades']):,} | {float(ac['win_rate_pct']):.2f}% | "
            f"{float(ac['net_pips']):+,.1f} | {float(ac['total_r']):+.2f}R | {float(ac['max_dd_r']):.2f}R | "
            f"{float(ac['profit_factor_r']):.3f} | {float(ac['share_of_total_r_pct']):.2f}% |"
        )

    lines.extend([
        "",
        "| Symbol | Asset Class | Active Strats | Trades | Win % | Net Pips | Total R | Max DD R | PF (R) | Share of R |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for sr in rec.get("per_symbol") or []:
        lines.append(
            f"| `{sr['symbol']}` | `{sr['asset_class']}` | {sr['active_strategies']} | {int(sr['trades']):,} | "
            f"{float(sr['win_rate_pct']):.2f}% | {float(sr['net_pips']):+,.1f} | {float(sr['total_r']):+.2f}R | "
            f"{float(sr['max_dd_r']):.2f}R | {float(sr['profit_factor_r']):.3f} | {float(sr['share_of_total_r_pct']):.2f}% |"
        )

    lines.extend([
        "",
        "## 5. Lot-Divisor Scaling (`v51_nonov_shield24_ccy4`, 10 Weeks)",
        "",
        "| Divisor | Risk / 1R % | Fixed Ret % | Fixed Max DD % | Comp Ret % | Comp Max DD % | Comp Calmar |",
        "| :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for ls in rec.get("lot_divisor_scaling") or []:
        lines.append(
            f"| {float(ls['lot_divisor']):.1f} | {float(ls['risk_pct_per_r']):.3f}% | "
            f"{float(ls['implied_fixed_return_pct']):+.2f}% | {float(ls['implied_fixed_max_dd_pct']):.2f}% | "
            f"{float(ls['compounded_return_pct']):+.2f}% | {float(ls['compounded_max_dd_pct']):.2f}% | "
            f"{float(ls['compounded_calmar']):.2f} |"
        )

    return "\n".join(lines).replace("$", "")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run v5.1 forward portfolio simulation on backtest-2.")
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--manifest-path", type=Path, default=DEFAULT_MANIFEST_PATH)
    parser.add_argument("--lot-divisor", type=float, default=3.0)
    args = parser.parse_args(argv)

    rep = run_backtest2_forward_simulation(
        results_dir=args.results_dir,
        manifest_path=args.manifest_path,
        lot_divisor=args.lot_divisor,
    )
    rec = rep["experiments"]["v51_nonov_shield24_ccy4"]["summary"]
    print(
        f"[BT2 SIM DONE] v51_nonov_shield24_ccy4: trades={rec['trades']} | total_r={rec['total_r']:+.2f}R | "
        f"dd={rec['max_dd_r']:.2f}R ({rec['compounded_max_dd_pct']:.2f}%) | pf={rec['profit_factor_r']:.3f} | "
        f"comp={rec['compounded_return_pct']:+.2f}%",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
