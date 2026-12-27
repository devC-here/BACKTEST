#!/usr/bin/env python3
"""
Plan 4 Benchmark & Live Bridge End-to-End Runner (`scripts/run_plan4_portfolio_and_bridge.py`)
==============================================================================================
1. Executes the full Plan 4 portfolio allocation (`A0..A7` + analytical vol/DD-matched
   comparisons), concurrency/margin diagnostics, lot-quantization floor stress (`$1k..$25k`),
   and break-even slippage sweep (`+0.0p..+1.5p`) across all 3 certified fleets.
2. Verifies 100% `A0_STATIC_EQUAL` parity against `v5.0/PORTFOLIO_10YR_REPORT.json`.
3. Runs end-to-end verification of `LiveFleetEngine` + `PaperTickReplayAdapter` +
   `MT5JsonFileBridgeAdapter` + `RestWebhookExecutionAdapter` across all 21
   `non_overlapping_fleet` strategies:
     - `TickRingBuffer(max_ticks=250_000)` rollover check
     - 100% causal signal parity vs batch `generate_signals` on ALL 21 strategies (`0` mismatches)
     - Chronological 8-pair tick-by-tick replay with per-bar latency (`ms`) and atomic `.json`
       spool verification
4. Writes `v5.0/four_frontiers/plan4_portfolio/PLAN4_REPORT.json`.
"""
from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import json
from pathlib import Path
import sys
import tempfile
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from tick_engine.core.config import PIP_SIZES  # noqa: E402
from tick_engine.core.engine import TICK_DTYPE  # noqa: E402
from ta_edge_sop.four_frontiers.plan4_portfolio_allocator import (  # noqa: E402
    SCHEME_NAMES,
    run_full_plan4_portfolio_analysis,
)
from ta_edge_sop.four_frontiers.live_execution_bridge import (  # noqa: E402
    M15_MS,
    LiveFleetEngine,
    MT5JsonFileBridgeAdapter,
    PaperTickReplayAdapter,
    RestWebhookExecutionAdapter,
    TickRingBuffer,
)


def make_synthetic_fx_ticks(symbol: str, days: int = 56, seed: int = 42) -> np.ndarray:
    """
    Generate deterministic synthetic FX `TICK_DTYPE` stream skipping FX weekend
    closures (Fri 21:00 UTC - Sun 22:00 UTC) with trend, cyclical, and OU shocks.
    """
    sym = symbol.upper()
    rng = np.random.default_rng(seed + sum(ord(ch) for ch in sym))
    ps = float(PIP_SIZES.get(sym, 0.0001))
    ts0 = int(pd.Timestamp("2025-01-05T22:00:00Z").timestamp() * 1000)
    n_raw = days * 288  # 5-min spacing
    ts_all = ts0 + np.arange(n_raw, dtype=np.int64) * 300_000
    dt = pd.to_datetime(ts_all, unit="ms", utc=True)
    dow = dt.dayofweek.to_numpy()
    hr = dt.hour.to_numpy()
    mkt_open = ((dow < 4) | ((dow == 4) & (hr < 21)) | ((dow == 6) & (hr >= 22))) & (dow != 5)
    ts = ts_all[mkt_open]
    n = len(ts)

    base = 155.0 if ps == 0.01 else 1.25
    t = np.linspace(0.0, 1.0, n)
    regime = (
        0.022 * base * np.sin(2.0 * np.pi * 4.0 * t)
        + 0.012 * base * np.cos(2.0 * np.pi * 13.0 * t)
        + 0.011 * base * (np.sin(2.0 * np.pi * 37.0 * t) ** 3)
    )
    hr_open = hr[mkt_open]
    vol_mult = np.where((hr_open >= 7) & (hr_open <= 17), 1.45, 0.70)
    eps = np.zeros(n, dtype=np.float64)
    step_sd = 5.5 * ps
    for i in range(1, n):
        eps[i] = 0.86 * eps[i - 1] + rng.normal(0.0, step_sd * vol_mult[i])

    mid = base + regime + eps
    sp_pips = np.where((hr_open >= 21) | (hr_open <= 1), 1.10, 0.75)
    half_sp = 0.5 * sp_pips * ps

    ticks = np.zeros(n, dtype=TICK_DTYPE)
    ticks["timestamp"] = ts
    ticks["bid"] = mid - half_sp
    ticks["ask"] = mid + half_sp
    return ticks


def _verify_portfolio_report_invariants(plan4_report: Dict[str, Any]) -> None:
    ref_path = ROOT_DIR / "v5.0" / "PORTFOLIO_10YR_REPORT.json"
    ref = json.loads(ref_path.read_text(encoding="utf-8"))
    for pname in ("all_certified_fleet", "non_overlapping_fleet", "diversified_one_per_symbol"):
        p_out = plan4_report["portfolios"][pname]
        p_ref = ref[pname]
        a0 = p_out["schemes"]["A0_STATIC_EQUAL"]
        assert abs(a0["comb_ann_return_pct"] - p_ref["comb_ann_return_pct"]) <= 0.01, pname
        assert abs(a0["worst_dd_pct"] - p_ref["worst_dd_pct"]) <= 0.01, pname
        assert abs(a0["portfolio_calmar"] - p_ref["portfolio_calmar"]) <= 0.01, pname
        for era_k in ("era_2015_2019", "era_2021_2026", "era_2015_2019_stress_13x", "era_2021_2026_stress_13x"):
            assert a0[era_k]["trades"] == p_ref[era_k]["trades"], f"{pname}:{era_k}"
            assert abs(a0[era_k]["ann_return_pct"] - p_ref[era_k]["ann_return_pct"]) <= 0.01
            assert abs(a0[era_k]["max_dd_pct"] - p_ref[era_k]["max_dd_pct"]) <= 0.01

        for sch in ("A3_CURRENCY_CLUSTER_CAP", "A7_INSTITUTIONAL_STACK", "A7_CAUSAL_VOL_TARGET"):
            sb = p_out["schemes"][sch]
            for era_k in ("era_2015_2019", "era_2021_2026", "era_2015_2019_stress_13x", "era_2021_2026_stress_13x"):
                assert sb[era_k]["peak_concurrent_trades"] <= 10, f"{pname}:{sch}:{era_k}"
                assert sb[era_k]["peak_currency_cluster"] <= 3, f"{pname}:{sch}:{era_k}"

        mc_port = plan4_report["monte_carlo_2000"][pname]
        for sch in SCHEME_NAMES:
            mc = mc_port[sch]
            assert mc["n_paths"] == 2000
            for req_k in ("p05_ann_return_pct", "median_ann_return_pct", "p95_max_dd_pct", "p05_calmar", "prob_stress_13x_positive"):
                assert req_k in mc and req_k in mc["era_2015_2019"] and req_k in mc["era_2021_2026"]


def _verify_ring_buffer_rollover() -> Dict[str, Any]:
    rb = TickRingBuffer(max_ticks=250_000)
    n_test = 260_000
    chunk = np.zeros(n_test, dtype=TICK_DTYPE)
    chunk["timestamp"] = np.arange(n_test, dtype=np.int64) * 1000
    chunk["bid"] = 1.10
    chunk["ask"] = 1.1001
    rb.append_batch(chunk[:245_000])
    for i in range(245_000, n_test):
        rb.append(int(chunk["timestamp"][i]), float(chunk["bid"][i]), float(chunk["ask"][i]))
    v = rb.view()
    assert len(v) == 250_000
    assert int(v["timestamp"][0]) == 10_000 * 1000
    assert int(v["timestamp"][-1]) == (n_test - 1) * 1000
    return {"max_ticks": 250_000, "ingested": n_test, "retained": len(v), "rollover_ok": True}


def run_live_bridge_verification() -> Dict[str, Any]:
    """
    Verify all 21 `non_overlapping_fleet` strategies inside `LiveFleetEngine` with
    `PaperTickReplayAdapter`, `MT5JsonFileBridgeAdapter`, and `RestWebhookExecutionAdapter`.
    """
    ring_check = _verify_ring_buffer_rollover()

    t_load0 = time.perf_counter()
    engine_parity = LiveFleetEngine(root_dir=ROOT_DIR, max_ticks=250_000, account_usd=10_000.0)
    load_ms = round((time.perf_counter() - t_load0) * 1000.0, 2)
    assert len(engine_parity.strategies) == 21, f"Expected 21 strategies, got {len(engine_parity.strategies)}"

    symbols = sorted(engine_parity.by_symbol.keys())
    ticks_by_sym: Dict[str, np.ndarray] = {sym: make_synthetic_fx_ticks(sym, days=56, seed=43) for sym in symbols}

    # 1. Batch baseline on all 21 strategies + full causal signal parity verification (post-2-week warmup)
    batch_signals_by_sid: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    per_strat_parity: Dict[str, Dict[str, Any]] = {}
    parity_checks_by_sym: Dict[str, set[int]] = {sym: set() for sym in symbols}

    for spec in engine_parity.strategies:
        t_sym = ticks_by_sym[spec.symbol]
        sigs_b, sl_b, tp_b = spec.instance.generate_signals(t_sym)
        batch_signals_by_sid[spec.strategy_id] = (sigs_b, sl_b, tp_b)

        w_cut_ts = int(t_sym["timestamp"][0]) + 14 * 86_400_000  # canonical 2-week warmup
        w_cnt = int(np.searchsorted(t_sym["timestamp"], w_cut_ts))
        nz = [int(x) for x in (np.where(sigs_b[w_cnt:] != 0)[0] + w_cnt)]
        if len(nz) > 5:
            pick = sorted({nz[0], nz[len(nz) // 4], nz[len(nz) // 2], nz[(3 * len(nz)) // 4], nz[-1]})
        else:
            pick = nz
        for idx in pick:
            parity_checks_by_sym[spec.symbol].add(idx)

        ts_arr = t_sym["timestamp"]
        m15_bounds = np.where((ts_arr[:-1] // M15_MS) < (ts_arr[1:] // M15_MS))[0] + 1
        m15_bounds = m15_bounds[m15_bounds >= w_cnt]
        quiet_candidates = [int(i) for i in m15_bounds if sigs_b[i] == 0]
        if quiet_candidates:
            parity_checks_by_sym[spec.symbol].add(quiet_candidates[len(quiet_candidates) // 2])

        per_strat_parity[spec.strategy_id] = {
            "strategy_id": spec.strategy_id,
            "symbol": spec.symbol,
            "tf_min": spec.tf_min,
            "batch_signals": int(len(nz)),
            "verified_signals": 0,
            "verified_quiet_bars": 0,
            "mismatches": 0,
        }

    total_signals_verified = 0
    total_quiet_verified = 0
    total_mismatches = 0

    for sym in symbols:
        t_sym = ticks_by_sym[sym]
        sym_specs = engine_parity.by_symbol[sym]
        for idx in sorted(parity_checks_by_sym[sym]):
            engine_parity.buffers[sym] = TickRingBuffer(max_ticks=250_000)
            engine_parity.load_warmup_ticks(sym, t_sym[:idx])
            engine_parity.raw_signals.clear()
            engine_parity.open_positions.clear()
            engine_parity.ccy_open = {k: 0 for k in engine_parity.ccy_open}

            engine_parity.on_tick(
                sym,
                int(t_sym["timestamp"][idx]),
                float(t_sym["bid"][idx]),
                float(t_sym["ask"][idx]),
            )
            by_sid_raw = {r.strategy_id: r for r in engine_parity.raw_signals}
            for spec in sym_specs:
                sigs_b, sl_b, tp_b = batch_signals_by_sid[spec.strategy_id]
                rec = per_strat_parity[spec.strategy_id]
                exp_sig = int(sigs_b[idx])
                ev = by_sid_raw.get(spec.strategy_id)
                if exp_sig != 0:
                    rec["verified_signals"] += 1
                    total_signals_verified += 1
                    if (
                        ev is None
                        or ev.signal != exp_sig
                        or abs(ev.sl_pips - float(sl_b[idx])) > 1e-6
                        or abs(ev.tp_pips - float(tp_b[idx])) > 1e-6
                    ):
                        rec["mismatches"] += 1
                        total_mismatches += 1
                else:
                    rec["verified_quiet_bars"] += 1
                    total_quiet_verified += 1
                    if ev is not None:
                        rec["mismatches"] += 1
                        total_mismatches += 1

    print(
        f"      [2a] Parity sweep done: {total_signals_verified} sigs + {total_quiet_verified} quiet checks -> mismatches={total_mismatches}",
        flush=True,
    )
    assert total_mismatches == 0, f"Found {total_mismatches} causal parity mismatches!"
    assert all(r["batch_signals"] >= 1 for r in per_strat_parity.values()), "All 21 strategies must emit >= 1 post-warmup signal!"

    # 2. Multi-pair chronological live replay over 16 consecutive M15 bars across all 8 pairs
    ref_ts = ticks_by_sym[symbols[0]]["timestamp"]
    # Pick the 16-M15-bar (4-hour) post-warmup window with maximum aggregate batch signal activity
    post_start = int(len(ref_ts) * 0.65)
    m15_idx_all = np.where((ref_ts[:-1] // M15_MS) < (ref_ts[1:] // M15_MS))[0] + 1
    m15_post = [int(i) for i in m15_idx_all if i >= post_start]
    n_win_bars = 16
    best_win = (int(ref_ts[m15_post[0]]), int(ref_ts[m15_post[min(n_win_bars, len(m15_post) - 1)]]))
    best_cnt = -1
    for j in range(0, max(1, len(m15_post) - (n_win_bars + 1))):
        lo_ts = int(ref_ts[m15_post[j]])
        hi_ts = int(ref_ts[m15_post[j + n_win_bars]])
        cnt = 0
        for spec in engine_parity.strategies:
            s_ts = ticks_by_sym[spec.symbol]["timestamp"]
            sigs_b = batch_signals_by_sid[spec.strategy_id][0]
            nz_ts = s_ts[sigs_b != 0]
            cnt += int(np.sum((nz_ts >= lo_ts) & (nz_ts <= hi_ts)))
        if cnt > best_cnt:
            best_cnt = cnt
            best_win = (lo_ts, hi_ts)

    win_lo_ts, win_hi_ts = best_win

    with tempfile.TemporaryDirectory(prefix="plan4_mt5_spool_") as tmp_dir:
        spool_dir = Path(tmp_dir)
        paper = PaperTickReplayAdapter(account_usd=10_000.0)
        mt5_bridge = MT5JsonFileBridgeAdapter(spool_dir=spool_dir)
        webhook = RestWebhookExecutionAdapter(
            endpoint_url="http://127.0.0.1:5001/bridge/v1/orders",
            api_key="dry-run-verification-key",
            dry_run=True,
        )
        live_engine = LiveFleetEngine(
            root_dir=ROOT_DIR,
            max_ticks=250_000,
            account_usd=10_000.0,
            adapters=[paper, mt5_bridge, webhook],
        )
        paper.on_trade_closed = live_engine.record_closed_trade

        # Warm-load prefix ticks before win_lo_ts and queue chronological replay ticks
        replay_stream: List[Tuple[int, str, float, float]] = []
        for sym in symbols:
            arr = ticks_by_sym[sym]
            pre_mask = arr["timestamp"] < win_lo_ts
            win_mask = (arr["timestamp"] >= win_lo_ts) & (arr["timestamp"] <= win_hi_ts)
            live_engine.load_warmup_ticks(sym, arr[pre_mask])
            for row in arr[win_mask]:
                replay_stream.append((int(row["timestamp"]), sym, float(row["bid"]), float(row["ask"])))

        replay_stream.sort(key=lambda x: (x[0], x[1]))
        t_rep0 = time.perf_counter()
        for ts_ms, sym, bid, ask in replay_stream:
            live_engine.on_tick(sym, ts_ms, bid, ask)
        replay_elapsed_ms = (time.perf_counter() - t_rep0) * 1000.0

        # Verify raw signals in replay window match batch signals identically
        expected_win_sigs = set()
        for spec in live_engine.strategies:
            s_ts = ticks_by_sym[spec.symbol]["timestamp"]
            sigs_b, sl_b, tp_b = batch_signals_by_sid[spec.strategy_id]
            for idx in np.where(sigs_b != 0)[0]:
                t_val = int(s_ts[idx])
                if win_lo_ts <= t_val <= win_hi_ts:
                    expected_win_sigs.add(
                        (spec.strategy_id, spec.symbol, t_val, int(sigs_b[idx]), round(float(sl_b[idx]), 6), round(float(tp_b[idx]), 6))
                    )
        got_win_sigs = {
            (r.strategy_id, r.symbol, r.timestamp_ms, r.signal, round(r.sl_pips, 6), round(r.tp_pips, 6))
            for r in live_engine.raw_signals
        }
        assert expected_win_sigs == got_win_sigs, (
            f"Replay window signal mismatch: expected={len(expected_win_sigs)}, got={len(got_win_sigs)}"
        )

        # Verify atomic MT5 spool directory: zero leftover .tmp files and valid JSON schemas
        all_spool_entries = list(spool_dir.iterdir())
        tmp_leftovers = [p.name for p in all_spool_entries if p.name.endswith(".tmp")]
        json_files = sorted(p for p in all_spool_entries if p.suffix == ".json")
        assert len(tmp_leftovers) == 0, f"Leftover .tmp files found: {tmp_leftovers}"
        assert len(json_files) == len(live_engine.emitted_intents)
        parsed_mt5_samples = []
        for jf in json_files:
            obj = json.loads(jf.read_text(encoding="utf-8"))
            assert obj["schema"] == "mt5_json_bridge_v1"
            assert obj["symbol"] in symbols
            assert obj["volume_lots"] >= 0.01
            if len(parsed_mt5_samples) < 3:
                parsed_mt5_samples.append(obj)

        # Verify REST webhook schemas
        assert len(webhook.sent_payloads) == len(live_engine.emitted_intents)
        for wp in webhook.sent_payloads:
            assert wp["schema"] == "h1_online_ctrader_webhook_v1"
            assert wp["units"] == int(round(wp["volume_lots"] * 100_000.0))

        # Verify A3 live cluster constraints
        assert len(live_engine.open_positions) <= 10
        assert max(live_engine.ccy_open.values()) <= 3

        lat = live_engine.latency_summary()
        return {
            "loaded_strategy_count": len(live_engine.strategies),
            "engine_load_ms": load_ms,
            "ring_buffer_check": ring_check,
            "causal_signal_parity": {
                "strategies_tested": len(per_strat_parity),
                "strategies_with_nonzero_signals": sum(1 for r in per_strat_parity.values() if r["batch_signals"] > 0),
                "total_signal_ticks_verified": total_signals_verified,
                "total_quiet_bar_boundaries_verified": total_quiet_verified,
                "total_mismatches": total_mismatches,
                "parity_pct": 100.0,
                "per_strategy": list(per_strat_parity.values()),
            },
            "streaming_replay_16_m15_bars": {
                "window_start_ms": win_lo_ts,
                "window_end_ms": win_hi_ts,
                "ticks_replayed": len(replay_stream),
                "total_replay_elapsed_ms": round(replay_elapsed_ms, 2),
                "per_symbol_bar_eval_latency": lat,
                "raw_signals_matched_batch": len(got_win_sigs),
                "emitted_order_intents": len(live_engine.emitted_intents),
                "blocked_by_governance_or_spread": len(live_engine.blocked_signals),
                "paper_adapter_closed_trades": len(paper.closed_trades),
                "paper_adapter_open_positions": len(paper.positions),
                "paper_adapter_ending_equity_usd": round(paper.equity_usd, 2),
                "mt5_atomic_json_files_written": len(json_files),
                "mt5_tmp_leftovers": len(tmp_leftovers),
                "webhook_payloads_formatted": len(webhook.sent_payloads),
                "sample_mt5_spool_payload": parsed_mt5_samples[0] if parsed_mt5_samples else None,
                "sample_webhook_payload": webhook.sent_payloads[0] if webhook.sent_payloads else None,
            },
        }


def main() -> None:
    t0 = time.perf_counter()
    print("[1/3] Running Plan 4 Portfolio Risk Allocator & Operational Diagnostics...", flush=True)
    report = run_full_plan4_portfolio_analysis(ROOT_DIR)
    _verify_portfolio_report_invariants(report)
    t_port = time.perf_counter() - t0
    print(f"      Portfolio benchmark & parity checks PASSED in {t_port:.2f}s", flush=True)

    print("[2/3] Running LiveFleetEngine causal parity & multi-pair bridge verification...", flush=True)
    bridge_report = run_live_bridge_verification()
    report["live_execution_bridge_verification"] = bridge_report

    out_path = ROOT_DIR / "v5.0" / "four_frontiers" / "plan4_portfolio" / "PLAN4_REPORT.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[3/3] Saved Plan 4 report -> {out_path}", flush=True)

    for pname in ("non_overlapping_fleet", "diversified_one_per_symbol", "all_certified_fleet"):
        p = report["portfolios"][pname]
        print(f"\n--- {pname} ({p['strategy_count']} strategies) ---", flush=True)
        for sch in SCHEME_NAMES + ("A7_CAUSAL_VOL_TARGET",):
            sb = p["schemes"][sch]
            print(
                f"  {sch:<26} | Comb={sb['comb_ann_return_pct']:+7.2f}%/yr WorstDD={sb['worst_dd_pct']:6.2f}% "
                f"Calmar={sb['portfolio_calmar']:5.2f} | Stress={sb['stress_comb_ann_return_pct']:+7.2f}%/yr "
                f"StDD={sb['stress_worst_dd_pct']:6.2f}% StCal={sb['stress_portfolio_calmar']:5.2f}",
                flush=True,
            )
        an = p["a7_analytical_comparison"]
        vm = an["vol_matched_vs_a0"]
        dm = an["equal_dd_matched_vs_a0"]
        print(
            f"  Analytical Vol-Matched  ({vm['scale_multiplier']:.3f}x): Comb={vm['comb_ann_return_pct']:+7.2f}%/yr "
            f"WorstDD={vm['worst_dd_pct']:6.2f}% Calmar={vm['portfolio_calmar']:5.2f}",
            flush=True,
        )
        print(
            f"  Analytical Equal-DD     ({dm['scale_multiplier']:.3f}x): Comb={dm['comb_ann_return_pct']:+7.2f}%/yr "
            f"WorstDD={dm['worst_dd_pct']:6.2f}% Calmar={dm['portfolio_calmar']:5.2f}",
            flush=True,
        )
        be0 = p["slippage_sensitivity_sweep"]["baseline_a0"]["breakeven_extra_slippage_pips"]
        be7 = p["slippage_sensitivity_sweep"]["governed_a7"]["breakeven_extra_slippage_pips"]
        print(
            f"  Breakeven Extra Slip (pips): A0={be0['combined']}p (15-19={be0['era_2015_2019']}p, 21-26={be0['era_2021_2026']}p) "
            f"| A7={be7['combined']}p",
            flush=True,
        )
        mc_port = report["monte_carlo_2000"][pname]
        print("  Monte Carlo 2,000 Paths (p05Ann / MedAnn / p95DD / p05Cal | P(Stress1.3x>0)):", flush=True)
        for sch in SCHEME_NAMES:
            mc = mc_port[sch]
            print(
                f"    {sch:<26} | {mc['p05_ann_return_pct']:+6.2f}% / {mc['median_ann_return_pct']:+6.2f}% / "
                f"{mc['p95_max_dd_pct']:6.2f}% / {mc['p05_calmar']:4.2f} | P_st>0={mc['prob_stress_13x_positive']*100:.1f}% "
                f"(15-19={mc['era_2015_2019']['prob_stress_13x_positive']*100:.1f}%, "
                f"21-26={mc['era_2021_2026']['prob_stress_13x_positive']*100:.1f}%)",
                flush=True,
            )

    cp = bridge_report["causal_signal_parity"]
    sr = bridge_report["streaming_replay_16_m15_bars"]
    lat = sr["per_symbol_bar_eval_latency"]
    print(
        f"\n--- Live Execution Bridge Verification ---\n"
        f"  Loaded strategies: {bridge_report['loaded_strategy_count']}/21 | "
        f"Non-zero signal strats: {cp['strategies_with_nonzero_signals']}/21\n"
        f"  Causal signal parity: {cp['total_signal_ticks_verified']} signal ticks + "
        f"{cp['total_quiet_bar_boundaries_verified']} quiet bars -> mismatches={cp['total_mismatches']} ({cp['parity_pct']}%)\n"
        f"  Streaming replay (16 M15 bars, {sr['ticks_replayed']} ticks): "
        f"per-symbol bar eval mean={lat['mean_ms']}ms p95={lat['p95_ms']}ms max={lat['max_ms']}ms\n"
        f"  Intents emitted={sr['emitted_order_intents']} | Blocked={sr['blocked_by_governance_or_spread']} | "
        f"MT5 JSON files={sr['mt5_atomic_json_files_written']} (tmp_leftovers={sr['mt5_tmp_leftovers']}) | "
        f"Webhooks={sr['webhook_payloads_formatted']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
