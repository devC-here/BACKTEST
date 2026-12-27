#!/usr/bin/env python3
"""
Unit & Gate-0 Verification Suite for `ta_edge_sop.four_frontiers.stock_generalized_miner`.

Covers:
  1. Allowed stock universe (`AAPL, MSFT, NVDA, TSLA`), strict exclusions
     (`USDJPY`, `USATECHIDXUSD`, `NSXUSD`), `WARMUP_PREV_WEEKS == 12`, `<= 3`
     structural parameters per family, and exact scale invariance.
  2. Prefix-truncation zero-lookahead Gate-0 causality (`violations == 0`) across
     ALL `SG_01..SG_10` families (direct bar/indicator truncation + rendered
     standalone `.py` strategy verification with emitted non-zero signals) as well
     as `SG_CLASSIC_FAMILIES` and `2x` composite `.py` files.
  3. `fri_flat = 1` causal Friday flattening: emits exit signal `2` on Friday
     `c_hr >= 19` UTC, blocks late-Friday entries, preserves prefix causality,
     and aligns `_sim_segment_bars_with_sl` with `run_matching_loop`.
  4. 3-Layer Discovery-Only Anti-Overfitting Pipeline: pooled viability,
     cross-stock consensus (`1/4`, `2/4`, single-ticker blowup -> rejected;
     `3/4`, `4/4` -> accepted), and parameter-plateau filter (isolated peak
     rejected vs smooth plateau accepted).
  5. `sg_audit_existing` cross-transfer classification (`UNIVERSAL`,
     `PARTIAL_TRANSFER`, `TICKER_SPECIFIC`), isolation of crashing/exotic `.py`
     files, ZERO-`$` / ZERO-`usd`/`dollar`-key audit JSON, and end-to-end
     `run_stock_generalized_miner` outputs (`stock_<mode>_report.json`,
     `<sym>_<mode>_disc_components.json`, certified `.py` export, overlap dedup).
"""
from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from tick_engine.core.causal_bars import align_htf_to_ltf, build_causal_time_bars, get_session_hours, resample_causal_bars
from tick_engine.core.engine import SIGNAL_FORCE_EXIT, TICK_DTYPE, run_matching_loop
from ta_edge_sop.ta_core import _sim_segment_bars_with_sl, adx, atr, ema, er
from ta_edge_sop.four_frontiers import stock_generalized_miner as sgm
from ta_edge_sop.four_frontiers.dukascopy_macro_miner import _build_multiasset_segment_context


_EXIT_PARAM_KEYS = frozenset({
    "exit_mode", "sl_m", "tp_m", "max_hold", "atr_max",
    "fri_flat", "roll_flat", "sizing_mode", "target_risk_usd",
})


def _make_equity_session_ticks(
    n_weeks: int = 16,
    base_px: float = 150.0,
    ps: float = 0.01,
    seed: int = 7,
    mode: str = "mixed",
) -> np.ndarray:
    """
    Creates synthetic 5-minute US-equity tick data spanning Mon..Fri 13:30..20:30 UTC
    (and overnight gaps between 20:30 UTC and next-day 13:30 UTC) so EVERY `SG_01..SG_10`
    family—including gap-fade `SG_04`, cash-open `SG_03`, flush `SG_05`, and
    bear breakdown `SG_09`—experiences realistic equity dynamics and emits signals.
    """
    rng = np.random.default_rng(seed)
    start_mon = pd.Timestamp("2024-01-08T13:30:00Z")
    ts_list: List[int] = []
    px_list: List[float] = []

    price = float(base_px)
    step = 0
    for wk in range(n_weeks):
        mon = start_mon + pd.Timedelta(days=7 * wk)
        for dow in range(5):
            day_start = mon + pd.Timedelta(days=dow)
            # Introduce realistic overnight gaps on alternating days so SG_04 triggers
            if mode == "mixed":
                gap_dir = 1.0 if ((wk + dow) % 2 == 0) else -1.0
                if dow > 0 or wk > 0:
                    price = max(25.0, price + gap_dir * base_px * 0.012)
            elif mode == "uptrend":
                price += base_px * 0.004
            elif mode == "downtrend":
                price = max(20.0, price - base_px * 0.004)

            # Every 5 minutes from 13:30 to 20:45 UTC (~87 ticks/day)
            for k in range(88):
                t = day_start + pd.Timedelta(minutes=5 * k)
                ts_ms = int(t.timestamp() * 1000)
                if mode == "mixed":
                    phase = (wk * 5 + dow) % 6
                    if phase < 2:
                        drift = 0.0018 * base_px
                    elif phase < 4:
                        drift = -0.0019 * base_px
                    else:
                        drift = 0.0005 * base_px * np.sin(0.35 * k)
                    wave = 0.0030 * base_px * np.sin(0.28 * step) + float(rng.normal(0.0, 0.0014 * base_px))
                elif mode == "uptrend":
                    drift = 0.0010 * base_px
                    wave = 0.0015 * base_px * np.sin(0.20 * step)
                else:
                    drift = -0.0012 * base_px
                    wave = 0.0015 * base_px * np.sin(0.20 * step)

                # Sharp temporary flush around bar 12..16 to ensure SG_05 RSI<=15 & SG_06 sweeps fire
                if mode == "mixed" and (wk % 3 == 1) and dow in (1, 3) and 10 <= k <= 18:
                    drift -= 0.0045 * base_px
                if mode == "mixed" and (wk % 3 == 2) and dow in (2, 4) and 10 <= k <= 18:
                    drift += 0.0045 * base_px

                price = max(15.0, price + drift * 0.12 + wave * 0.15)
                ts_list.append(ts_ms)
                px_list.append(price)
                step += 1

    n = len(ts_list)
    ticks = np.zeros(n, dtype=TICK_DTYPE)
    mid = np.asarray(px_list, dtype=np.float64)
    half_sp = 1.5 * ps  # 3.0 pips spread, comfortably within AAPL max_spread=15
    ticks["timestamp"] = np.asarray(ts_list, dtype=np.int64)
    ticks["bid"] = mid - half_sp
    ticks["ask"] = mid + half_sp
    return ticks


def _build_ctx_from_ticks(ticks: np.ndarray, symbol: str = "AAPL", tf_min: int = 60, fri_flat: int = 1) -> Dict[str, Any]:
    spec = sgm.get_stock_asset_spec(symbol)
    ps = float(spec["pip_size"])
    base_bars = build_causal_time_bars(ticks, timeframe_min=15, pip_size=ps)
    base_bars["spread_pips"] = np.maximum(base_bars["spread_pips"].to_numpy(np.float64), float(spec["spread_floor_pips"]))
    bars = base_bars if tf_min == 15 else resample_causal_bars(base_bars, timeframe_min=tf_min, pip_size=ps)

    o = bars["open"].to_numpy(np.float64)
    h = bars["high"].to_numpy(np.float64)
    l = bars["low"].to_numpy(np.float64)
    c = bars["close"].to_numpy(np.float64)
    sp = np.maximum(bars["spread_pips"].to_numpy(np.float64), float(spec["spread_floor_pips"]))
    o_hr = get_session_hours(bars, tf_min).astype(np.int8)
    c_hr = bars.index.hour.to_numpy(np.int8)
    c_dow = bars.index.dayofweek.to_numpy(np.int8)
    bms = bars["close_time_ms"].to_numpy(np.int64)
    fri_close, week_end = sgm.compute_stock_week_end(bms, c_dow, c_hr, fri_flat=fri_flat)

    h1 = bars if tf_min == 60 else resample_causal_bars(base_bars, timeframe_min=60, pip_size=ps)
    h1_h, h1_l, h1_c = h1["high"].to_numpy(np.float64), h1["low"].to_numpy(np.float64), h1["close"].to_numpy(np.float64)
    h1_atr = np.maximum(atr(h1_h, h1_l, h1_c, 14) / ps, 3.0)
    h1_base = np.maximum(pd.Series(h1_atr).rolling(96, min_periods=20).median().to_numpy(np.float64), 3.0)
    h1_df = pd.DataFrame({"atr_rel": np.nan_to_num(h1_atr / h1_base, nan=1.0)}, index=h1.index)
    atr_rel = align_htf_to_ltf(bars, h1_df)["atr_rel"].fillna(1.0).to_numpy(np.float64)

    h4 = bars if tf_min == 240 else resample_causal_bars(base_bars, timeframe_min=240, pip_size=ps)
    h4_h, h4_l, h4_c = h4["high"].to_numpy(np.float64), h4["low"].to_numpy(np.float64), h4["close"].to_numpy(np.float64)
    h4_df = pd.DataFrame(
        {
            "h4_e20": ema(h4_c, 20),
            "h4_e50": ema(h4_c, 50),
            "h4_e90": ema(h4_c, 90),
            "h4_adx14": adx(h4_h, h4_l, h4_c, 14),
            "h4_atr": np.maximum(atr(h4_h, h4_l, h4_c, 14) / ps, 3.0),
        },
        index=h4.index,
    )
    h4_al = align_htf_to_ltf(bars, h4_df)
    h4_e20 = h4_al["h4_e20"].to_numpy(np.float64)
    h4_e50 = h4_al["h4_e50"].to_numpy(np.float64)
    h4_e90 = h4_al["h4_e90"].to_numpy(np.float64)
    h4_adx14 = h4_al["h4_adx14"].fillna(20.0).to_numpy(np.float64)
    h4_atr = h4_al["h4_atr"].fillna(10.0).to_numpy(np.float64)
    h4_slope = (h4_e20 - h4_e50) / np.maximum(h4_atr * ps, 1e-9)
    d1_slope = (h4_e20 - h4_e90) / np.maximum(h4_atr * ps, 1e-9)

    return {
        "symbol": symbol,
        "n": len(bars),
        "tf": tf_min,
        "ps": ps,
        "bars": bars,
        "cm": bms,
        "o": o,
        "h": h,
        "l": l,
        "c": c,
        "sp": sp,
        "o_hr": o_hr,
        "c_hr": c_hr,
        "c_dow": c_dow,
        "fri_close": fri_close,
        "week_end": week_end,
        "atr_rel": atr_rel,
        "er20": er(c, 20),
        "h4_adx14": h4_adx14,
        "h4_ema90": h4_e90,
        "h4_bull": np.isfinite(h4_e50) & (h4_e20 > h4_e50),
        "h4_bear": np.isfinite(h4_e50) & (h4_e20 < h4_e50),
        "h4_not_strong_bear": np.isfinite(h4_slope) & (h4_slope >= -0.7),
        "h4_not_strong_bull": np.isfinite(h4_slope) & (h4_slope <= 0.7),
        "d1_bull": np.isfinite(h4_e90) & (h4_e20 > h4_e90),
        "d1_bear": np.isfinite(h4_e90) & (h4_e20 < h4_e90),
        "d1_not_runaway_bear": np.isfinite(d1_slope) & (d1_slope >= -1.1),
        "d1_not_runaway_bull": np.isfinite(d1_slope) & (d1_slope <= 1.1),
    }


def _check_strategy_truncation_with_ticks(code_str: str, symbol: str, ticks: np.ndarray) -> Tuple[int, int]:
    """
    Runs a strict prefix-truncation Gate-0 audit directly on the compiled `Strategy`
    using a caller-supplied tick array. Returns `(total_emitted, violations)`.
    """
    spec = sgm.get_stock_asset_spec(symbol)
    ns: Dict[str, Any] = {"__name__": f"test_trunc_{symbol}", "__file__": str(ROOT_DIR / "v5.1" / "test_trunc.py")}
    exec(compile(code_str, "<test_trunc>", "exec"), ns)
    inst = ns["Strategy"](symbol=symbol, asset=symbol, pip_size=float(spec["pip_size"]))
    sigs_full, sl_full, tp_full = inst.generate_signals(ticks)
    nz_idx = np.where(sigs_full != 0)[0]
    violations = 0
    # Sample up to 6 active indices across the second half (after warmup)
    sample_idx = [int(i) for i in nz_idx if i >= len(ticks) // 4]
    if len(sample_idx) > 6:
        pick = np.linspace(0, len(sample_idx) - 1, 6, dtype=int)
        sample_idx = [sample_idx[k] for k in pick]
    for ti in sample_idx:
        end = min(len(ticks), ti + 1)
        sigs_p, sl_p, tp_p = inst.generate_signals(ticks[:end])
        if (
            int(sigs_p[ti]) != int(sigs_full[ti])
            or not np.isclose(sl_p[ti], sl_full[ti], atol=1e-6, rtol=1e-6)
            or not np.isclose(tp_p[ti], tp_full[ti], atol=1e-6, rtol=1e-6)
        ):
            violations += 1
    return int(len(nz_idx)), violations


def _make_mock_stock_eval(
    sym: str,
    *,
    net_a: float,
    net_b: float,
    pf: float,
    calmar: float = 1.1,
    stress_a: float = 15.0,
    stress_b: float = 15.0,
    trades: int = 40,
    ann_ret: float = 12.0,
    max_dd: float = 8.0,
    trade_ts: Sequence[int] = (),
) -> Dict[str, Any]:
    gp = max(pf, 0.0) * 100.0
    gl = 100.0
    if not trade_ts:
        base = 1_650_000_000_000
        trade_ts = [base + 3_600_000 * k for k in range(trades)]
    ret_val = (net_a + net_b) / max(trades, 1) * 0.01
    return {
        "symbol": sym,
        "tier": "PASS_CLEAN" if (net_a > 0 and net_b > 0 and pf >= 1.1) else "FAIL_DISC",
        "score": round(calmar * pf, 3),
        "diag_score": round(max(calmar, 0.0) * ann_ret, 3),
        "viability": {"viable": net_a > 0 and net_b > 0 and stress_a > 0 and stress_b > 0},
        "seg_a": {
            "net": float(net_a),
            "pf": float(pf),
            "calmar": float(calmar),
            "total_return_pct": float(ann_ret),
            "ann_return_pct": float(ann_ret),
            "max_dd_pct": float(max_dd),
            "trades": trades // 2,
            "years": 1.0,
        },
        "seg_b": {
            "net": float(net_b),
            "pf": float(pf),
            "calmar": float(calmar),
            "total_return_pct": float(ann_ret),
            "ann_return_pct": float(ann_ret),
            "max_dd_pct": float(max_dd),
            "trades": trades - trades // 2,
            "years": 1.0,
        },
        "combined": {
            "net": float(net_a + net_b),
            "pf": float(pf),
            "calmar": float(calmar),
            "gp_pct": gp,
            "gl_pct": gl,
            "total_return_pct": float(ann_ret * 2.0),
            "ann_return_pct": float(ann_ret),
            "max_dd_pct": float(max_dd),
            "trades": int(trades),
            "years": 2.0,
        },
        "stress_era_a": {"net": float(stress_a)},
        "stress_era_b": {"net": float(stress_b)},
        "trade_ts": list(trade_ts),
        "_ret_pairs": [(int(ts), ret_val) for ts in trade_ts],
    }


def _build_synthetic_disc_parquet(path: Path, symbol: str, ticks: np.ndarray, *, offset_ms: int = 0) -> None:
    """
    Writes a valid Discovery M15 parquet with `seg_id in (0,1,2,3)` and `week_num`
    derived from synthetic ticks so `load_macro_tf_segments` produces all 4 segments.
    """
    spec = sgm.get_stock_asset_spec(symbol)
    ps = float(spec["pip_size"])
    t_arr = ticks.copy()
    if offset_ms != 0:
        t_arr["timestamp"] = t_arr["timestamp"] + int(offset_ms)
    bars = build_causal_time_bars(t_arr, timeframe_min=15, pip_size=ps)
    bars["spread_pips"] = np.maximum(bars["spread_pips"].to_numpy(np.float64), float(spec["spread_floor_pips"]))
    n = len(bars)
    q = n // 4
    seg_ids = np.empty(n, dtype=np.int64)
    seg_ids[:q] = 0
    seg_ids[q : 2 * q] = 1
    seg_ids[2 * q : 3 * q] = 2
    seg_ids[3 * q :] = 3
    era_ids = np.where(seg_ids < 2, 0, 1).astype(np.int64)
    wk_nums = era_ids * 1000 + (np.arange(n, dtype=np.int64) // 100) + 1
    bars["seg_id"] = seg_ids
    bars["era_id"] = era_ids
    bars["week_num"] = wk_nums
    path.parent.mkdir(parents=True, exist_ok=True)
    bars.to_parquet(path)


# ------------------------------------------------------------------------------
# 1. Universe, Exclusions, Warmup, Grid DOF & Scale Invariance
# ------------------------------------------------------------------------------
def test_universe_warmup_modes_and_grid_dof():
    sgm.register_stock_generalized_specs()
    assert sgm.STOCK_4_SYMBOLS == ("AAPL", "MSFT", "NVDA", "TSLA")
    assert sgm.WARMUP_PREV_WEEKS == 12
    assert set(sgm.VALID_STOCK_MODES) >= {
        "sg_universal_1_5",
        "sg_universal_6_10",
        "sg_universal_classic",
        "sg_universal_fri_flat",
        "sg_audit_existing",
        "sg_universal_2x",
    }

    for bad in ("USDJPY", "USATECHIDXUSD", "NSXUSD", "EURUSD", "usdjpy", "nsxusd"):
        with pytest.raises(ValueError):
            sgm.validate_stock_symbol(bad)
        with pytest.raises(ValueError):
            sgm.get_stock_asset_spec(bad)

    for fam in sgm.SG_ALL_FAMILIES:
        grid = sgm.build_stock_family_grid(fam)
        assert len(grid) > 0, f"Empty grid for {fam}"
        for row in grid:
            struct_keys = [k for k in row.keys() if k not in _EXIT_PARAM_KEYS]
            assert 1 <= len(struct_keys) <= 3, f"{fam} exceeded 3 structural params: {struct_keys}"
            assert row["fri_flat"] in (0, 1)
            assert row["roll_flat"] == (0 if row["fri_flat"] == 1 else -1)

    for fam in sgm.SG_CLASSIC_FAMILIES:
        cgrid = sgm.build_stock_family_grid(fam)
        assert len(cgrid) > 0, f"Empty classic grid for {fam}"
        if fam == "CM_01":
            assert all(tuple(r["pit_win"]) in ((12, 16), (13, 18)) for r in cgrid)


def test_sg_families_scale_invariant():
    """Multiplying tick prices AND pip_size by 10x produces identical entries for SG_01..SG_10."""
    ticks_1x = _make_equity_session_ticks(n_weeks=18, base_px=100.0, ps=0.01, seed=11, mode="mixed")
    ticks_10x = ticks_1x.copy()
    ticks_10x["bid"] *= 10.0
    ticks_10x["ask"] *= 10.0

    ctx_1x = _build_ctx_from_ticks(ticks_1x, symbol="AAPL", tf_min=60, fri_flat=1)
    ctx_10x = _build_ctx_from_ticks(ticks_10x, symbol="AAPL", tf_min=60, fri_flat=1)
    ctx_10x["ps"] = ctx_1x["ps"] * 10.0
    # Ensure h4_atr remains identical in pip terms across proportional scaling
    ctx_10x["sp"] = ctx_1x["sp"].copy()

    for fam in sgm.SG_ALL_FAMILIES:
        ind_1x = sgm.precompute_stock_indicators(fam, ctx_1x)
        ind_10x = sgm.precompute_stock_indicators(fam, ctx_10x)
        params = dict(sgm.build_stock_family_grid(fam, fri_flat_opts=(1,))[0])
        es_1, el_1, ex_1, cnt_1 = sgm.compute_stock_raw_entries(fam, ind_1x, params, max_sp=15.0)
        es_10, el_10, ex_10, cnt_10 = sgm.compute_stock_raw_entries(fam, ind_10x, params, max_sp=15.0)
        assert cnt_1 == cnt_10, f"{fam} entry count changed under 10x price scaling: {cnt_1} vs {cnt_10}"
        assert np.array_equal(es_1, es_10), f"{fam} raw entry signals broke scale invariance"
        assert np.array_equal(el_1, el_10) and np.array_equal(ex_1, ex_10)


# ------------------------------------------------------------------------------
# 2. Zero-Lookahead Gate-0 Prefix Truncation & WARMUP_PREV_WEEKS = 12
# ------------------------------------------------------------------------------
def test_sg_01_to_10_prefix_truncation_zero_lookahead():
    """
    Tests strict bar-level causality for ALL SG_01..SG_10: truncating after `cut`
    or corrupting future bars `[cut:]` must leave signals/SL/TP on `[:cut]` identical.
    """
    ticks_mix = _make_equity_session_ticks(n_weeks=20, base_px=180.0, ps=0.01, seed=21, mode="mixed")
    ticks_bear = _make_equity_session_ticks(n_weeks=20, base_px=180.0, ps=0.01, seed=22, mode="downtrend")
    ctx_mix = _build_ctx_from_ticks(ticks_mix, symbol="AAPL", tf_min=60, fri_flat=1)
    ctx_bear = _build_ctx_from_ticks(ticks_bear, symbol="AAPL", tf_min=60, fri_flat=1)

    for fam in sgm.SG_ALL_FAMILIES:
        ctx_full = ctx_bear if fam == "SG_09" else ctx_mix
        n = ctx_full["n"]
        cut = (n * 2) // 3
        assert cut > 80

        # Build strictly prefix-truncated ticks by filtering ticks <= cut bar close time
        cut_ms = int(ctx_full["cm"][cut - 1])
        ticks_src = ticks_bear if fam == "SG_09" else ticks_mix
        ticks_cut = ticks_src[ticks_src["timestamp"] < cut_ms]
        ctx_trunc = _build_ctx_from_ticks(ticks_cut, symbol="AAPL", tf_min=60, fri_flat=1)
        assert ctx_trunc["n"] == cut

        ind_full = sgm.precompute_stock_indicators(fam, ctx_full)
        ind_trunc = sgm.precompute_stock_indicators(fam, ctx_trunc)

        for ff in (0, 1):
            params = dict(sgm.build_stock_family_grid(fam, fri_flat_opts=(ff,))[0])
            es_f, el_f, ex_f, _ = sgm.compute_stock_raw_entries(fam, ind_full, params, max_sp=15.0)
            es_t, el_t, ex_t, _ = sgm.compute_stock_raw_entries(fam, ind_trunc, params, max_sp=15.0)
            assert np.array_equal(es_f[:cut], es_t), f"{fam} (fri_flat={ff}) raw entries leaked future bars!"
            assert np.array_equal(el_f[:cut], el_t) and np.array_equal(ex_f[:cut], ex_t)

            sig_f, sl_f, tp_f, _ = sgm.compute_stock_signals(fam, ind_full, params, max_sp=15.0)
            sig_t, sl_t, tp_t, _ = sgm.compute_stock_signals(fam, ind_trunc, params, max_sp=15.0)
            assert np.array_equal(sig_f[:cut], sig_t), f"{fam} (fri_flat={ff}) final signals leaked future bars!"
            assert np.allclose(sl_f[:cut], sl_t, equal_nan=True)
            assert np.allclose(tp_f[:cut], tp_t, equal_nan=True)


def test_sg_rendered_strategies_gate0_and_warmup():
    """
    Renders standalone strategies for ALL SG_01..SG_10 and SG_CLASSIC_FAMILIES,
    verifies `WARMUP_PREV_WEEKS = 12` in source and class attribute, checks
    `verify_stock_strategy` (`violations == 0`), and confirms every SG_01..SG_10
    emits `>= 1` signal with `0` truncation violations on US-session ticks.
    """
    sgm.register_stock_generalized_specs()
    ticks_mix = _make_equity_session_ticks(n_weeks=18, base_px=140.0, ps=0.01, seed=31, mode="mixed")
    ticks_bear = _make_equity_session_ticks(n_weeks=18, base_px=140.0, ps=0.01, seed=32, mode="downtrend")

    for fam in sgm.SG_ALL_FAMILIES:
        params = dict(sgm.build_stock_family_grid(fam, fri_flat_opts=(1,))[0])
        code = sgm.render_stock_standalone_strategy({
            "symbol": "AAPL",
            "family": fam,
            "tf": 60,
            "params": params,
            "candidate_id": f"AAPL_{fam}_M60_TEST",
        })
        assert "WARMUP_PREV_WEEKS = 12" in code
        assert "warmup_prev_weeks = WARMUP_PREV_WEEKS" in code

        res = sgm.verify_stock_strategy(code, "AAPL")
        assert res["ok"] is True, f"{fam} verify_stock_strategy failed: {res}"
        assert res["violations"] == 0, f"{fam} Gate-0 violations: {res}"

        # Also test with realistic US-session gap ticks so even SG_04/SG_09 emit real signals
        t_use = ticks_bear if fam == "SG_09" else ticks_mix
        emitted, viol = _check_strategy_truncation_with_ticks(code, "AAPL", t_use)
        assert emitted > 0, f"{fam} emitted 0 signals on synthetic US equity tick stream"
        assert viol == 0, f"{fam} had {viol} prefix-truncation violations on synthetic US equity ticks"

        ns: Dict[str, Any] = {}
        exec(compile(code, f"<{fam}>", "exec"), ns)
        assert ns["Strategy"].warmup_prev_weeks == 12
        assert ns["Strategy"].fri_flat == 1

    # Spot-check Classic Universal family rendering & Gate-0
    for cfam in ("CM_01", "SW_01", "HX_01", "RX_01"):
        cparams = dict(sgm.build_stock_family_grid(cfam, fri_flat_opts=(1,))[0])
        ccode = sgm.render_stock_standalone_strategy({
            "symbol": "MSFT",
            "family": cfam,
            "tf": 60,
            "params": cparams,
        })
        assert "WARMUP_PREV_WEEKS = 12" in ccode
        cres = sgm.verify_stock_strategy(ccode, "MSFT")
        assert cres["ok"] is True and cres["violations"] == 0


def test_sg_composite_rendered_gate0_and_warmup():
    sgm.register_stock_generalized_specs()
    p1 = dict(sgm.build_stock_family_grid("SG_01", fri_flat_opts=(1,))[0])
    p2 = dict(sgm.build_stock_family_grid("SG_05", fri_flat_opts=(1,))[0])
    code = sgm.render_stock_composite_strategy({
        "symbol": "NVDA",
        "candidate_id": "NVDA_SG_COMP_TEST_2X",
        "components": [
            {"family": "SG_01", "tf": 60, "params": p1},
            {"family": "SG_05", "tf": 60, "params": p2},
        ],
        "comp_meta": {"fri_flat": 1, "enable_trail": False},
    })
    assert "WARMUP_PREV_WEEKS = 12" in code
    res = sgm.verify_stock_strategy(code, "NVDA")
    assert res["ok"] is True and res["violations"] == 0
    ns: Dict[str, Any] = {}
    exec(compile(code, "<sg_comp>", "exec"), ns)
    assert ns["Strategy"].warmup_prev_weeks == 12
    assert ns["Strategy"].fri_flat == 1


# ------------------------------------------------------------------------------
# 3. Friday Flatten (`fri_flat = 1`) Exit Signal `2` & Engine Alignment
# ------------------------------------------------------------------------------
def test_fri_flat_emits_exit_signal_2_and_blocks_late_entries():
    """
    Constructs Mon..Fri hourly equity bars explicitly covering Friday 18:00, 19:00,
    20:00, 21:00 UTC and verifies:
      - `fri_close == 1` iff `c_dow == 4 and c_hr >= 19` (or `c_dow >= 5`) under `fri_flat=1`
      - `fri_flat = 1` produces exit signal `2` on Friday `c_hr >= 19` and blocks new entries
      - `fri_flat = 0` gives `fri_close == 0` and does NOT emit forced Friday exits
      - Causal prefix truncation on `compute_stock_week_end` does not leak Monday bars
    """
    # 5 weeks Mon..Fri 14:00..21:00 UTC hourly bars so ATR/RSI warm up cleanly
    rows: List[Tuple[pd.Timestamp, float]] = []
    start = pd.Timestamp("2024-02-05T14:00:00Z")
    px = 120.0
    for wk in range(5):
        for dow in range(5):
            for k, hr in enumerate((14, 15, 16, 17, 18, 19, 20, 21)):
                ts = start + pd.Timedelta(days=7 * wk + dow, hours=hr - 14)
                px += 0.25 if (wk % 2 == 0) else -0.10
                rows.append((ts, px + 0.15 * np.sin(k)))

    idx = pd.DatetimeIndex([r[0] for r in rows])
    c = np.asarray([r[1] for r in rows], dtype=np.float64)
    o = c - 0.10
    h = np.maximum(o, c) + 0.25
    l = np.minimum(o, c) - 0.25
    bms = idx.as_unit("ms").asi8.astype(np.int64)
    c_hr = idx.hour.to_numpy(np.int8)
    c_dow = idx.dayofweek.to_numpy(np.int8)

    fri_on, w_on = sgm.compute_stock_week_end(bms, c_dow, c_hr, fri_flat=1)
    fri_off, w_off = sgm.compute_stock_week_end(bms, c_dow, c_hr, fri_flat=0)

    expected_on = ((c_dow == 4) & (c_hr >= 19)) | (c_dow >= 5)
    assert np.array_equal(fri_on == 1, expected_on)
    assert not np.any(fri_off != 0)
    expected_gaps = np.zeros_like(w_off)
    expected_gaps[1:] = ((bms[1:] - bms[:-1]) > 36 * 3600_000).astype(np.uint8)
    assert np.array_equal(w_off, expected_gaps)

    # Prefix truncation across Friday 19:00 UTC boundary must match
    fri_19_idx = int(np.where((c_dow == 4) & (c_hr == 19))[0][0])
    fri_cut, w_cut = sgm.compute_stock_week_end(bms[: fri_19_idx + 1], c_dow[: fri_19_idx + 1], c_hr[: fri_19_idx + 1], fri_flat=1)
    assert np.array_equal(fri_cut, fri_on[: fri_19_idx + 1])
    assert np.array_equal(w_cut, w_on[: fri_19_idx + 1])

    # Build minimal ctx with an active entry well before Friday 19:00 and check signal == 2 output
    n = len(c)
    bars = pd.DataFrame(
        {"open": o, "high": h, "low": l, "close": c, "spread_pips": np.full(n, 2.0), "close_time_ms": bms},
        index=idx,
    )
    ctx = _build_ctx_from_ticks(sgm._bars_to_synthetic_ticks(bars, ps=0.01), symbol="AAPL", tf_min=60, fri_flat=1)
    # Use the direct hourly grid arrays so c_dow/c_hr include exact 19/20/21 UTC bars
    ctx_direct = {
        **ctx,
        "n": n,
        "bars": bars,
        "cm": bms,
        "o": o,
        "h": h,
        "l": l,
        "c": c,
        "sp": np.full(n, 2.0),
        "o_hr": ((c_hr - 1) % 24).astype(np.int8),
        "c_hr": c_hr,
        "c_dow": c_dow,
        "fri_close": fri_on,
        "week_end": w_on,
        "atr_rel": np.ones(n, dtype=np.float64),
        "er20": er(c, 20),
        "h4_adx14": np.full(n, 22.0),
        "h4_ema90": ema(c, 30),
        "h4_bull": np.ones(n, dtype=np.bool_),
        "h4_bear": np.zeros(n, dtype=np.bool_),
        "h4_not_strong_bear": np.ones(n, dtype=np.bool_),
        "h4_not_strong_bull": np.ones(n, dtype=np.bool_),
        "d1_bull": np.ones(n, dtype=np.bool_),
        "d1_bear": np.zeros(n, dtype=np.bool_),
        "d1_not_runaway_bear": np.ones(n, dtype=np.bool_),
        "d1_not_runaway_bull": np.ones(n, dtype=np.bool_),
    }
    ind_direct = sgm.precompute_stock_indicators("SG_01", ctx_direct)
    params_ff1 = {
        **sgm.build_stock_family_grid("SG_01", fri_flat_opts=(1,))[0],
        "exit_mode": "ind_exit",
        "sl_m": 2.0,
        "tp_m": 5.0,
        "max_hold": 40,
    }
    es1, _, _, _ = sgm.compute_stock_raw_entries("SG_01", ind_direct, params_ff1, max_sp=15.0)
    assert not np.any(es1[(c_dow == 4) & (c_hr >= 19)] != 0), "fri_flat=1 must block new entries on Friday c_hr>=19"

    sigs1, sl1, tp1, _ = sgm.compute_stock_signals("SG_01", ind_direct, params_ff1, max_sp=15.0)
    # Inject a long entry on Friday 16:00 UTC directly through build_dynamic_exit_signals_v3 to test open position flattening
    fri16_idx = int(np.where((c_dow == 4) & (c_hr == 16))[0][-1])
    fake_entry = np.zeros(n, dtype=np.int8)
    fake_entry[fri16_idx] = 1
    zero_u8 = np.zeros(n, dtype=np.uint8)
    sl_p = np.full(n, 80.0, dtype=np.float64)
    tp_p = np.full(n, 240.0, dtype=np.float64)
    sigs_ff = sgm.build_dynamic_exit_signals_v3(
        fake_entry, zero_u8, zero_u8, sl_p, tp_p, 40,
        fri_on, w_on, c_hr,
        ind_direct["bo"], ind_direct["bh"], ind_direct["bl"], ind_direct["bc"],
        ind_direct["ao"], ind_direct["ah"], ind_direct["al"], ind_direct["ac"],
        ind_direct["atr14"], 0.01, 0.0, 0.0,
        0, 0, 0, 0.0, 0.0, 0, 0.0, 0,
    )
    sigs_no_ff = sgm.build_dynamic_exit_signals_v3(
        fake_entry, zero_u8, zero_u8, sl_p, tp_p, 40,
        fri_off, w_off, c_hr,
        ind_direct["bo"], ind_direct["bh"], ind_direct["bl"], ind_direct["bc"],
        ind_direct["ao"], ind_direct["ah"], ind_direct["al"], ind_direct["ac"],
        ind_direct["atr14"], 0.01, 0.0, 0.0,
        0, 0, -1, 0.0, 0.0, 0, 0.0, 0,
    )
    assert sigs_ff[fri16_idx] == 1
    fri19_after = int(np.where((c_dow == 4) & (c_hr >= 19) & (np.arange(n) > fri16_idx))[0][0])
    assert int(sigs_ff[fri19_after]) == SIGNAL_FORCE_EXIT, "Expected exit signal 2 on Friday c_hr>=19"
    assert int(sigs_no_ff[fri19_after]) == 0, "fri_flat=0 must hold open position past Friday 19:00 UTC"
    assert sigs_ff.dtype == sigs1.dtype

    # Verify engine execution consistency: force-exit closes Friday trade BEFORE next week in both _sim_segment_bars_with_sl & run_matching_loop
    wks = np.zeros(n, dtype=np.int64)
    pips_bar, reasons_bar, _, _, _ = _sim_segment_bars_with_sl(
        sigs_ff, sl_p, tp_p,
        ind_direct["bo"], ind_direct["bh"], ind_direct["bl"], ind_direct["bc"],
        ind_direct["ao"], ind_direct["ah"], ind_direct["al"], ind_direct["ac"],
        ind_direct["sp"], c_hr, w_on, wks,
        0.01, 0.0, 0.0, 15.0, 1.0, 0,
    )
    ticks_sim = sgm._bars_to_synthetic_ticks(bars, ps=0.01)
    ticks_sig = np.zeros(len(ticks_sim), dtype=np.int8)
    ticks_sl = np.zeros(len(ticks_sim), dtype=np.float64)
    ticks_tp = np.zeros(len(ticks_sim), dtype=np.float64)
    for bi in np.where(sigs_ff != 0)[0]:
        ti = int(np.searchsorted(ticks_sim["timestamp"], bms[bi] - 1_000, side="left"))
        if 0 <= ti < len(ticks_sim):
            ticks_sig[ti] = sigs_ff[bi]
            ticks_sl[ti] = sl_p[bi]
            ticks_tp[ti] = tp_p[bi]
    tr = run_matching_loop(
        ticks=ticks_sim, signals=ticks_sig, pip_size=0.01, sl_pips=ticks_sl, tp_pips=ticks_tp,
        use_slippage=False, close_at_end=True, commission_pips=0.0, entry_slippage_pips=0.0, enforce_subsequent_tick=True,
    )
    assert len(pips_bar) == 1
    assert len(tr) == 1
    assert int(tr["exit_time"][0]) < int(bms[fri19_after] + 24 * 3600_000)


# ------------------------------------------------------------------------------
# 4. 3-Layer Anti-Overfitting Discovery Gates
# ------------------------------------------------------------------------------
def test_layer1_pooled_viability_gate():
    good = {
        "pooled_pf": 1.22,
        "pooled_calmar": 0.95,
        "stress_both_pos": True,
    }
    ok, reasons = sgm.check_pooled_viability_gate(good)
    assert ok and reasons == []

    for bad_key, bad_val in (("pooled_pf", 1.10), ("pooled_calmar", 0.55), ("stress_both_pos", False)):
        bad = {**good, bad_key: bad_val}
        ok_b, reasons_b = sgm.check_pooled_viability_gate(bad)
        assert not ok_b and len(reasons_b) == 1


def test_layer2_cross_stock_consensus_rejects_overfit_and_blowup():
    # Single-ticker overfit: AAPL huge, other 3 negative -> REJECTED (1/4)
    overfit_1_of_4 = {
        "AAPL": _make_mock_stock_eval("AAPL", net_a=900.0, net_b=850.0, pf=2.40, calmar=2.1),
        "MSFT": _make_mock_stock_eval("MSFT", net_a=-40.0, net_b=15.0, pf=0.92, calmar=0.1),
        "NVDA": _make_mock_stock_eval("NVDA", net_a=12.0, net_b=-55.0, pf=0.91, calmar=0.1),
        "TSLA": _make_mock_stock_eval("TSLA", net_a=-60.0, net_b=-30.0, pf=0.80, calmar=-0.2),
    }
    ok1, m1 = sgm.check_cross_stock_consensus(overfit_1_of_4)
    assert not ok1 and m1["cross_stock_pass_count"] == 1

    # 2/4 positive -> REJECTED
    partial_2_of_4 = {
        "AAPL": _make_mock_stock_eval("AAPL", net_a=200.0, net_b=180.0, pf=1.40),
        "MSFT": _make_mock_stock_eval("MSFT", net_a=150.0, net_b=140.0, pf=1.30),
        "NVDA": _make_mock_stock_eval("NVDA", net_a=-30.0, net_b=10.0, pf=0.92),
        "TSLA": _make_mock_stock_eval("TSLA", net_a=10.0, net_b=-20.0, pf=0.90),
    }
    ok2, m2 = sgm.check_cross_stock_consensus(partial_2_of_4)
    assert not ok2 and m2["cross_stock_pass_count"] == 2

    # 3/4 positive BOTH eras, BUT 4th stock has PF 0.72 < 0.85 blowup -> REJECTED
    blowup_3_of_4 = {
        "AAPL": _make_mock_stock_eval("AAPL", net_a=200.0, net_b=180.0, pf=1.45),
        "MSFT": _make_mock_stock_eval("MSFT", net_a=160.0, net_b=150.0, pf=1.35),
        "NVDA": _make_mock_stock_eval("NVDA", net_a=140.0, net_b=130.0, pf=1.25),
        "TSLA": _make_mock_stock_eval("TSLA", net_a=-150.0, net_b=-120.0, pf=0.72),
    }
    ok3, m3 = sgm.check_cross_stock_consensus(blowup_3_of_4)
    assert not ok3 and m3["cross_stock_pass_count"] == 3 and m3["min_ticker_disc_pf"] == 0.72

    # 3/4 positive BOTH eras AND 4th stock PF = 0.90 >= 0.85 -> ACCEPTED
    univ_3_of_4 = {
        **blowup_3_of_4,
        "TSLA": _make_mock_stock_eval("TSLA", net_a=-15.0, net_b=20.0, pf=0.90),
    }
    ok4, m4 = sgm.check_cross_stock_consensus(univ_3_of_4)
    assert ok4 and m4["cross_stock_pass_count"] == 3 and m4["min_ticker_disc_pf"] == 0.90

    # 4/4 positive BOTH eras -> ACCEPTED
    univ_4_of_4 = {s: _make_mock_stock_eval(s, net_a=150.0, net_b=140.0, pf=1.30) for s in sgm.STOCK_4_SYMBOLS}
    ok5, m5 = sgm.check_cross_stock_consensus(univ_4_of_4)
    assert ok5 and m5["cross_stock_pass_count"] == 4


def test_layer3_parameter_plateau_rejects_sharp_peak_accepts_smooth():
    grid = sgm.build_stock_family_grid("SG_01", fri_flat_opts=(1,))
    center = dict(grid[len(grid) // 2])
    neighbors = sgm.build_plateau_neighbor_params("SG_01", center, grid=grid)
    assert 3 <= len(neighbors) <= 6
    assert all(n["fri_flat"] == center["fri_flat"] for n in neighbors)

    # Sharp peak: only 2/6 neighbors profitable (< 60%) -> REJECTED
    sharp_evals = [{"pooled_pf": 1.10}, {"pooled_pf": 1.05}, {"pooled_pf": 0.91}, {"pooled_pf": 0.88}, {"pooled_pf": 0.95}, {"pooled_pf": 0.84}]
    ok_sharp, meta_sharp = sgm.check_parameter_plateau(sharp_evals)
    assert not ok_sharp and meta_sharp["plateau_pass_pct"] < 60.0

    # Profitable majority (4/6 = 66.7%) but weak median PF 1.03 < 1.06 -> REJECTED
    weak_med = [{"pooled_pf": 1.07}, {"pooled_pf": 1.05}, {"pooled_pf": 1.03}, {"pooled_pf": 1.03}, {"pooled_pf": 0.98}, {"pooled_pf": 0.96}]
    ok_med, meta_med = sgm.check_parameter_plateau(weak_med)
    assert not ok_med and meta_med["plateau_pass_pct"] >= 60.0 and meta_med["plateau_median_pf"] < 1.06

    # Smooth plateau: 5/6 profitable (83.3% >= 60%), median PF 1.13 >= 1.06 -> ACCEPTED
    smooth = [{"pooled_pf": 1.18}, {"pooled_pf": 1.15}, {"pooled_pf": 1.14}, {"pooled_pf": 1.12}, {"pooled_pf": 1.09}, {"pooled_pf": 0.98}]
    ok_smooth, meta_smooth = sgm.check_parameter_plateau(smooth)
    assert ok_smooth and meta_smooth["plateau_pass_pct"] == 83.3 and meta_smooth["plateau_median_pf"] == 1.13

    # Full 3-Layer helper short-circuits when consensus fails, passes on smooth 4/4
    per_stock_good = {s: _make_mock_stock_eval(s, net_a=180.0, net_b=175.0, pf=1.38, calmar=1.15) for s in sgm.STOCK_4_SYMBOLS}
    gate_ok = sgm.screen_3layer_universal_candidate(
        "SG_01", center, per_stock_good,
        neighbor_eval_fn=lambda _: {"pooled_pf": 1.15}, grid=grid,
    )
    assert gate_ok["passed"] and gate_ok["layer1_ok"] and gate_ok["layer2_ok"] and gate_ok["layer3_ok"]

    gate_peak = sgm.screen_3layer_universal_candidate(
        "SG_01", center, per_stock_good,
        neighbor_eval_fn=lambda _: {"pooled_pf": 0.90}, grid=grid,
    )
    assert not gate_peak["passed"] and gate_peak["layer1_ok"] and gate_peak["layer2_ok"] and not gate_peak["layer3_ok"]


# ------------------------------------------------------------------------------
# 5. `sg_audit_existing` Classification, Exception Isolation & Zero-`$` Check
# ------------------------------------------------------------------------------
def test_sg_audit_existing_classification_and_zero_dollar_json(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    assert sgm.classify_cross_transfer_tier(4) == "UNIVERSAL"
    assert sgm.classify_cross_transfer_tier(3) == "UNIVERSAL"
    assert sgm.classify_cross_transfer_tier(2) == "PARTIAL_TRANSFER"
    assert sgm.classify_cross_transfer_tier(1) == "TICKER_SPECIFIC"
    assert sgm.classify_cross_transfer_tier(0) == "TICKER_SPECIFIC"

    cleaned = sgm.sanitize_zero_dollar_and_usd_keys({
        "note": "costs $75 per trade ($100k)",
        "net_usd": 999.0,
        "dollar_risk": 75.0,
        "safe": [{"label": "$10 -> 10", "target_risk_usd": 75.0, "pf": 1.4}],
    })
    dumped = json.dumps(cleaned)
    assert "$" not in dumped
    assert "net_usd" not in dumped and "dollar_risk" not in dumped and "target_risk_usd" not in dumped
    assert cleaned["safe"][0]["pf"] == 1.4

    # Prepare synthetic 4-stock Discovery parquets + mock loader
    input_root = tmp_path / "input"
    out_dir = tmp_path / "out"
    strat_dir = tmp_path / "strats"
    ticks = _make_equity_session_ticks(n_weeks=12, base_px=150.0, ps=0.01, seed=41, mode="mixed")
    pqs: Dict[str, Path] = {}
    splits: Dict[str, Dict[str, Any]] = {}
    for sym in sgm.STOCK_4_SYMBOLS:
        pq = input_root / f"{sym}_disc_m15.parquet"
        _build_synthetic_disc_parquet(pq, sym, ticks)
        pqs[sym] = pq
        splits[sym] = {
            "symbol": sym,
            "base_dir": str(input_root),
            "holdout_resolved": set(),
            "seg_files": [[Path(f"f{i}.pq") for i in range(26)] for _ in range(4)],
            "seg_weeks": [list(range(1, 27)) for _ in range(4)],
            "eras": [],
        }

    # Create 4 existing strategy files covering standalone, composite, raw exotic, and failing crash isolation
    for s in sgm.STOCK_4_SYMBOLS:
        (strat_dir / s).mkdir(parents=True, exist_ok=True)
    sg1_p = dict(sgm.build_stock_family_grid("SG_01", fri_flat_opts=(1,))[0])
    (strat_dir / "AAPL" / "AAPL_SG_01_TEST.py").write_text(
        sgm.render_stock_standalone_strategy({"symbol": "AAPL", "family": "SG_01", "tf": 60, "params": sg1_p}),
        encoding="utf-8",
    )
    sg5_p = dict(sgm.build_stock_family_grid("SG_05", fri_flat_opts=(1,))[0])
    (strat_dir / "MSFT" / "MSFT_SG_COMP_TEST.py").write_text(
        sgm.render_stock_composite_strategy({
            "symbol": "MSFT",
            "candidate_id": "MSFT_SG_COMP_TEST",
            "components": [{"family": "SG_01", "tf": 60, "params": sg1_p}, {"family": "SG_05", "tf": 60, "params": sg5_p}],
            "comp_meta": {"fri_flat": 1},
        }),
        encoding="utf-8",
    )
    (strat_dir / "NVDA" / "NVDA_RAW_EXOTIC.py").write_text(
        'class Strategy:\n    max_spread = 30.0\n    def __init__(self, symbol="NVDA", **kw): self.symbol = symbol\n'
        '    def generate_signals(self, ticks):\n'
        '        import numpy as np\n        return np.zeros(len(ticks), dtype=np.int8)\n',
        encoding="utf-8",
    )
    (strat_dir / "TSLA" / "TSLA_BROKEN_CRASHER.py").write_text(
        'raise RuntimeError("broken strategy with $50 fee error!")\n',
        encoding="utf-8",
    )

    monkeypatch.setattr(sgm, "load_dual_era_split", lambda sym, root: splits[sym])
    monkeypatch.setattr(sgm, "build_discovery_m15_cache", lambda sp, pip_size, mode, cache_pq, workers=1: pqs[sp["symbol"]])

    # Stub evaluate_existing_strategy_on_stock outcomes deterministically per strategy stem + target sym
    # while still executing real evaluation on AAPL/AAPL_SG_01_TEST and TSLA/TSLA_BROKEN_CRASHER!
    real_eval = sgm.evaluate_existing_strategy_on_stock

    def _patched_eval(py_path: Path, target_sym: str, disc_pq: Path, split_info: Dict[str, Any], tf_segments=None, work_dir=None, home_sym=None):
        stem = py_path.stem
        if stem == "TSLA_BROKEN_CRASHER":
            return real_eval(py_path, target_sym, disc_pq, split_info, tf_segments=tf_segments, work_dir=work_dir, home_sym=home_sym)
        if stem == "AAPL_SG_01_TEST":
            # Verify real evaluation succeeds without raising on all 4 stocks, then return deterministic Universal result
            _ = real_eval(py_path, target_sym, disc_pq, split_info, tf_segments=tf_segments, work_dir=work_dir, home_sym=home_sym)
            return _make_mock_stock_eval(target_sym, net_a=120.0, net_b=110.0, pf=1.35)
        if stem == "MSFT_SG_COMP_TEST":
            _ = real_eval(py_path, target_sym, disc_pq, split_info, tf_segments=tf_segments, work_dir=work_dir, home_sym=home_sym)
            if target_sym in ("AAPL", "MSFT"):
                return _make_mock_stock_eval(target_sym, net_a=90.0, net_b=80.0, pf=1.25)
            return _make_mock_stock_eval(target_sym, net_a=-40.0, net_b=10.0, pf=0.92)
        if stem == "NVDA_RAW_EXOTIC":
            _ = real_eval(py_path, target_sym, disc_pq, split_info, tf_segments=tf_segments, work_dir=work_dir, home_sym=home_sym)
            if target_sym == "NVDA":
                return _make_mock_stock_eval(target_sym, net_a=80.0, net_b=75.0, pf=1.22)
            return _make_mock_stock_eval(target_sym, net_a=-30.0, net_b=-20.0, pf=0.82)
        raise AssertionError(f"Unexpected strategy {stem}")

    monkeypatch.setattr(sgm, "evaluate_existing_strategy_on_stock", _patched_eval)

    audit = sgm.run_stock_cross_transfer_audit(
        strat_dir=strat_dir,
        input_root=input_root,
        out_dir=out_dir,
        work_dir=tmp_path / "cache",
        workers=1,
    )
    audit_file = out_dir / "stock_cross_transfer_audit.json"
    assert audit_file.is_file()
    raw_json = audit_file.read_text(encoding="utf-8")
    assert "$" not in raw_json, "Audit JSON must contain ZERO '$' characters!"
    for forbidden in ('"net_usd"', '"dollar', '_usd"'):
        assert forbidden not in raw_json.lower()

    assert audit["classification_counts"] == {
        "UNIVERSAL": 1,
        "PARTIAL_TRANSFER": 1,
        "TICKER_SPECIFIC": 2,
    }
    by_id = {rec["strategy_id"]: rec for rec in audit["strategies"]}
    assert by_id["AAPL_SG_01_TEST"]["classification"] == "UNIVERSAL"
    assert by_id["MSFT_SG_COMP_TEST"]["classification"] == "PARTIAL_TRANSFER"
    assert by_id["NVDA_RAW_EXOTIC"]["classification"] == "TICKER_SPECIFIC"
    assert by_id["TSLA_BROKEN_CRASHER"]["classification"] == "TICKER_SPECIFIC"
    assert by_id["TSLA_BROKEN_CRASHER"]["per_ticker"]["AAPL"]["status"] == "error"


# ------------------------------------------------------------------------------
# 6. End-to-End `run_stock_generalized_miner` (Report, Components, Holdout Export, Overlap)
# ------------------------------------------------------------------------------
def test_run_stock_generalized_miner_end_to_end_and_overlap(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    input_root = tmp_path / "input"
    out_dir = tmp_path / "out"
    strat_dir = tmp_path / "strats"
    ticks = _make_equity_session_ticks(n_weeks=28, base_px=150.0, ps=0.01, seed=51, mode="mixed")
    pqs: Dict[str, Path] = {}
    splits: Dict[str, Dict[str, Any]] = {}
    for sym in sgm.STOCK_4_SYMBOLS:
        pq = input_root / f"{sym}_disc_m15.parquet"
        _build_synthetic_disc_parquet(pq, sym, ticks)
        pqs[sym] = pq
        splits[sym] = {
            "symbol": sym,
            "base_dir": str(input_root),
            "holdout_resolved": set(),
            "seg_files": [[Path(f"f{i}.pq") for i in range(26)] for _ in range(4)],
            "seg_weeks": [list(range(1, 27)) for _ in range(4)],
            "eras": [],
        }

    # Test select_stock_finalists overlap exclusion directly first
    shared_ts = [1_650_000_000_000 + 3_600_000 * k for k in range(40)]
    distinct_ts = [1_700_000_000_000 + 3_600_000 * k for k in range(40)]
    p_cand = dict(sgm.build_stock_family_grid("SG_01", fri_flat_opts=(1,))[0])
    cand_overlap = {
        "universal_id": "UNIV_SG_01_M60_0001",
        "family": "SG_01",
        "tf": 60,
        "grid_idx": 1,
        "params": p_cand,
        "fri_flat": 1,
        "pooled_pf": 1.50,
        "pooled_calmar": 1.20,
        "cross_stock_pass_count": 4,
        "min_ticker_disc_pf": 1.15,
        "plateau_pass_pct": 83.3,
        "plateau_median_pf": 1.22,
        "disc_score": 18.0,
        "per_stock": {s: _make_mock_stock_eval(s, net_a=150.0, net_b=150.0, pf=1.40, trade_ts=shared_ts) for s in sgm.STOCK_4_SYMBOLS},
        "per_stock_ts": {s: list(shared_ts) for s in sgm.STOCK_4_SYMBOLS},
    }
    cand_fresh = {
        **cand_overlap,
        "universal_id": "UNIV_SG_05_M60_0002",
        "family": "SG_05",
        "params": dict(sgm.build_stock_family_grid("SG_05", fri_flat_opts=(1,))[0]),
        "disc_score": 16.0,
        "per_stock": {s: _make_mock_stock_eval(s, net_a=140.0, net_b=140.0, pf=1.35, trade_ts=distinct_ts) for s in sgm.STOCK_4_SYMBOLS},
        "per_stock_ts": {s: list(distinct_ts) for s in sgm.STOCK_4_SYMBOLS},
    }
    selected = sgm.select_stock_finalists(
        "AAPL",
        [cand_overlap, cand_fresh],
        mode="sg_universal_fri_flat",
        n_finalists=8,
        max_overlap=0.35,
        existing_disc_ts=[("EXISTING_HIGH_OV", shared_ts)],
    )
    assert len(selected) == 1
    assert selected[0]["family"] == "SG_05"
    assert selected[0]["candidate_id"].startswith("AAPL_SG_05_FF_M60_")
    assert selected[0]["warmup_prev_weeks"] == 12
    assert selected[0]["smoke"]["violations"] == 0

    # End-to-end mocked run_stock_generalized_miner producing 1 certified .py + disc_components + report
    monkeypatch.setattr(sgm, "load_dual_era_split", lambda sym, root: splits[sym])
    monkeypatch.setattr(sgm, "build_discovery_m15_cache", lambda sp, pip_size, mode, cache_pq, workers=1: pqs[sp["symbol"]])
    monkeypatch.setattr(sgm, "evaluate_stock_candidate", lambda segments, seg_signals, max_spread=None, fri_flat=0, **kw: _make_mock_stock_eval("AAPL", net_a=120.0, net_b=115.0, pf=1.36, calmar=1.12, trade_ts=distinct_ts))
    monkeypatch.setattr(sgm, "build_stock_family_grid", lambda fam, fri_flat_opts=None: [dict(sgm._expand_sg_grid((1,), rsi_th=(48.0,), htf_flt=(0,), dir_mode=("both",))[0])] if fam == "SG_01" else [])

    def _mock_holdout(sym: str, split_info: Dict[str, Any], sym_finalists: List[Dict[str, Any]], workers: int = 2) -> None:
        for f in sym_finalists:
            f["holdout_tier"] = "STRICT_DEPLOYABLE"
            f["holdout_viability"] = {"comb_ann_return_pct": 14.0, "fail_reasons": []}
            f["holdout_era_a"] = {"calmar": 1.1, "net": 95.0, "pf": 1.32}
            f["holdout_era_b"] = {"calmar": 1.0, "net": 85.0, "pf": 1.28}
            f["holdout_era_a_ts"] = [1_800_000_000_000 + 3_600_000 * k for k in range(20)]
            f["holdout_era_b_ts"] = [1_850_000_000_000 + 3_600_000 * k for k in range(20)]

    monkeypatch.setattr(sgm, "evaluate_macro_holdout", _mock_holdout)

    rep = sgm.run_stock_generalized_miner(
        mode="sg_universal_1_5",
        input_root=input_root,
        out_dir=out_dir,
        strat_dir=strat_dir,
        target_symbols=("AAPL", "MSFT"),
        work_dir=tmp_path / "cache",
        timeframes=(60,),
        workers=1,
        max_overlap=0.35,
        n_finalists=2,
        skip_holdout=False,
    )
    assert rep["warmup_prev_weeks"] == 12
    assert rep["certified_count"] == 2
    assert (out_dir / "stock_sg_universal_1_5_report.json").is_file()
    for sym in ("AAPL", "MSFT"):
        comp_fp = out_dir / f"{sym.lower()}_sg_universal_1_5_disc_components.json"
        assert comp_fp.is_file()
        comps = json.loads(comp_fp.read_text(encoding="utf-8"))
        assert len(comps) >= 1
        c0 = comps[0]
        assert "plateau_pass_pct" in c0 and "plateau_median_pf" in c0
        assert "cross_stock_pass_count" in c0 and "disc_ts" in c0
        py_files = list(out_dir.glob(f"{sym}_SG_01_*.py"))
        assert len(py_files) == 1
        assert "WARMUP_PREV_WEEKS = 12" in py_files[0].read_text(encoding="utf-8")

    # Seed an orthogonal SG_05 component into comp_dir so sg_universal_2x executes full pair merge + Gate-0
    p_sg5 = dict(sgm._expand_sg_grid((1,), rsi_th=(25.0,), rsi_p=(3,), flush_bars=(1,))[0])
    alt_ts = [1_760_000_000_000 + 3_600_000 * k for k in range(30)]
    (out_dir / "nvda_sg_universal_6_10_disc_components.json").write_text(
        json.dumps([
            {
                "candidate_id": "NVDA_SG_05_FF_M60_0099",
                "universal_id": "UNIV_SG_05_M60_0099",
                "symbol": "NVDA",
                "family": "SG_05",
                "tf": 60,
                "params": p_sg5,
                "fri_flat": 1,
                "source_mode": "sg_universal_6_10",
                "disc_score": 14.0,
                "plateau_pass_pct": 83.3,
                "plateau_median_pf": 1.18,
                "cross_stock_pass_count": 4,
                "disc_ts": alt_ts,
            }
        ], indent=2),
        encoding="utf-8",
    )

    loaded_comps = sgm.load_stock_stage1_components([out_dir])
    assert len(loaded_comps) >= 2
    assert any(c.get("plateau_pass_pct", 0) >= 60.0 for c in loaded_comps)
    rep_2x = sgm.run_stock_generalized_miner(
        mode="sg_universal_2x",
        input_root=input_root,
        out_dir=out_dir,
        strat_dir=strat_dir,
        target_symbols=("AAPL",),
        comp_dirs=(out_dir,),
        work_dir=tmp_path / "cache",
        workers=1,
        max_overlap=0.35,
        n_finalists=2,
        skip_holdout=True,
    )
    assert rep_2x["mode"] == "sg_universal_2x"
    assert rep_2x["tested_configs"] == 4
    assert rep_2x["layer2_pass_count"] >= 1
    assert rep_2x["disc_survivors_count"] >= 1
    assert rep_2x["by_symbol"]["AAPL"]["holdout_finalists_count"] >= 1
    assert all(len(f["components"]) == 2 for f in rep_2x["finalists"])
    assert (out_dir / "stock_sg_universal_2x_aapl_report.json").is_file()


# ------------------------------------------------------------------------------
# 7. Wave 2 `sg_universal_2x` Contracts, Anti-Overfit, `fri_flat`, CLI & Harvester
# ------------------------------------------------------------------------------
def test_wave2_load_stage1_components_filters_and_formats(tmp_path: Path):
    p_sg1 = dict(sgm.build_stock_family_grid("SG_01", fri_flat_opts=(0,))[0])
    p_sg5 = dict(sgm.build_stock_family_grid("SG_05", fri_flat_opts=(0,))[0])
    p_cm1 = dict(sgm.build_stock_family_grid("CM_01", fri_flat_opts=(0,))[0])

    comp_root = tmp_path / "payload" / "components" / "w1_sg"
    comp_root.mkdir(parents=True, exist_ok=True)

    # 1. Per-ticker Wave 1 file (AAPL + MSFT) matching *_sg_*_disc_components.json
    ts_aapl = [1_650_000_000_000 + 3_600_000 * k for k in range(25)]
    ts_msft = [1_660_000_000_000 + 3_600_000 * k for k in range(25)]
    base_sg1 = {
        "candidate_id": "AAPL_SG_01_M60_0001",
        "universal_id": "UNIV_SG_01_M60_0001",
        "symbol": "AAPL",
        "family": "SG_01",
        "tf": 60,
        "params": p_sg1,
        "source_mode": "sg_universal_1_5",
        "pooled_pf": 1.32,
        "pooled_calmar": 0.95,
        "stress_both_pos": True,
        "cross_stock_pass_count": 4,
        "min_ticker_disc_pf": 1.05,
        "plateau_pass_pct": 83.3,
        "plateau_median_pf": 1.21,
        "disc_score": 15.0,
        "disc_ts": ts_aapl,
    }
    (comp_root / "aapl_sg_universal_1_5_disc_components.json").write_text(
        json.dumps([
            base_sg1,
            # Reject: non-plateau (< 60% neighbors profitable)
            {**base_sg1, "candidate_id": "BAD_PLATEAU", "tf": 120, "plateau_pass_pct": 33.3},
            # Reject: weak plateau median PF (< 1.06)
            {**base_sg1, "candidate_id": "BAD_MEDPF", "tf": 180, "plateau_median_pf": 1.01},
            # Reject: failed cross-stock consensus (< 3/4)
            {**base_sg1, "candidate_id": "BAD_CONS", "tf": 240, "cross_stock_pass_count": 2},
            # Reject: single-ticker blowup (min_ticker_disc_pf < 0.85)
            {**base_sg1, "candidate_id": "BAD_BLOWUP", "params": {**p_sg1, "rsi_th": 35.0}, "min_ticker_disc_pf": 0.74},
            # Reject: excluded symbol
            {**base_sg1, "candidate_id": "BAD_EXCL", "symbol": "USDJPY"},
        ], indent=2),
        encoding="utf-8",
    )
    (comp_root / "msft_sg_universal_1_5_disc_components.json").write_text(
        json.dumps([{**base_sg1, "candidate_id": "MSFT_SG_01_M60_0001", "symbol": "MSFT", "disc_ts": ts_msft}], indent=2),
        encoding="utf-8",
    )

    # 2. Shared universal component list (`symbol="ALL"`, dict `{"components": [...]}` wrapper)
    (comp_root / "stock_sg_universal_6_10_disc_components.json").write_text(
        json.dumps({
            "components": [
                {
                    "universal_id": "UNIV_SG_05_M120_SHARED",
                    "symbol": "ALL",
                    "family": "SG_05",
                    "tf": 120,
                    "params": p_sg5,
                    "source_mode": "sg_universal_6_10",
                    "pooled_pf": 1.28,
                    "pooled_calmar": 0.88,
                    "stress_both_pos": True,
                    "cross_stock_pass_count": 3,
                    "min_ticker_disc_pf": 0.92,
                    "plateau_pass_pct": 66.7,
                    "plateau_median_pf": 1.14,
                    "disc_score": 12.0,
                    "per_stock_ts": {"AAPL": ts_aapl, "MSFT": ts_msft},
                }
            ]
        }, indent=2),
        encoding="utf-8",
    )

    # 3. Ignore index CM_01 and Wave 2 files even if in the same scan directory
    (comp_root / "spxusd_ix_cross_universal_disc_components.json").write_text(
        json.dumps([{
            "candidate_id": "SPXUSD_CM01_IX",
            "symbol": "SPXUSD",
            "family": "CM_01",
            "tf": 120,
            "params": p_cm1,
            "source_mode": "ix_cross_universal",
            "cross_stock_pass_count": 4,
            "plateau_pass_pct": 80.0,
            "plateau_median_pf": 1.20,
            "disc_ts": ts_aapl,
        }], indent=2),
        encoding="utf-8",
    )
    (comp_root / "aapl_sg_universal_2x_disc_components.json").write_text(
        json.dumps([{"candidate_id": "IGNORE_2X", "symbol": "AAPL", "family": "SG_01", "tf": 60, "params": p_sg1, "cross_stock_pass_count": 4, "plateau_pass_pct": 90.0, "plateau_median_pf": 1.30}], indent=2),
        encoding="utf-8",
    )

    loaded_all = sgm.load_stock_stage1_components([tmp_path / "payload" / "components"])
    assert len(loaded_all) == 2
    fams = {c["family"]: c for c in loaded_all}
    assert set(fams.keys()) == {"SG_01", "SG_05"}
    # Merged per_stock_ts from both aapl_ and msft_ files
    assert set(fams["SG_01"]["per_stock_ts"].keys()) == {"AAPL", "MSFT"}
    assert fams["SG_05"]["candidate_id"] == "UNIV_SG_05_M120_SHARED"
    assert len(fams["SG_05"]["disc_ts"]) == len(ts_aapl)

    # target_symbol filter includes both matching symbol AND shared ALL components
    loaded_nvda = sgm.load_stock_stage1_components([tmp_path / "payload" / "components"], target_symbol="NVDA")
    assert [c["family"] for c in loaded_nvda] == ["SG_05"]


def test_wave2_2x_search_4stock_consensus_fri_flat_and_strict_2x(monkeypatch: pytest.MonkeyPatch):
    sgm.register_stock_generalized_specs()
    # Build 5 weeks of Mon..Fri 14..21 UTC hourly bars (and synthetic M15 via ticks) covering Friday >= 19 UTC
    ticks = _make_equity_session_ticks(n_weeks=18, base_px=150.0, ps=0.01, seed=71, mode="mixed")
    m15_segs_by_sym: Dict[str, List[Dict[str, Any]]] = {}
    for sym in sgm.STOCK_4_SYMBOLS:
        m15_ctx = _build_ctx_from_ticks(ticks, symbol=sym, tf_min=15, fri_flat=0)
        # Attach dummy Seg 0/1 (era 0) and Seg 2/3 (era 1) metadata for evaluate_stock_candidate
        n_b = m15_ctx["n"]
        q = n_b // 4
        segs = []
        for sid, (s0, s1) in enumerate(((0, q), (q, 2 * q), (2 * q, 3 * q), (3 * q, n_b))):
            sub_bars = m15_ctx["bars"].iloc[s0:s1].copy()
            sub_bars["seg_id"] = sid
            sub_bars["era_id"] = 0 if sid < 2 else 1
            sub_bars["week_num"] = np.arange(len(sub_bars), dtype=np.int32) // 40 + 1
            segs.append({
                "seg_id": sid,
                "era_id": 0 if sid < 2 else 1,
                "years": 0.5,
                "symbol": sym,
                "tf": 15,
                "ps": m15_ctx["ps"],
                "n": len(sub_bars),
                "bars": sub_bars,
                "o": m15_ctx["o"][s0:s1], "h": m15_ctx["h"][s0:s1],
                "l": m15_ctx["l"][s0:s1], "c": m15_ctx["c"][s0:s1],
                "bo": m15_ctx["o"][s0:s1], "bh": m15_ctx["h"][s0:s1],
                "bl": m15_ctx["l"][s0:s1], "bc": m15_ctx["c"][s0:s1],
                "ao": m15_ctx["o"][s0:s1], "ah": m15_ctx["h"][s0:s1],
                "al": m15_ctx["l"][s0:s1], "ac": m15_ctx["c"][s0:s1],
                "sp": m15_ctx["sp"][s0:s1], "cm": m15_ctx["cm"][s0:s1],
                "wks": sub_bars["week_num"].to_numpy(np.int32),
                "o_hr": m15_ctx["o_hr"][s0:s1], "c_hr": m15_ctx["c_hr"][s0:s1],
                "c_dow": m15_ctx["c_dow"][s0:s1],
                "fri_close": m15_ctx["fri_close"][s0:s1],
                "week_end": m15_ctx["week_end"][s0:s1],
                "atr_rel": m15_ctx["atr_rel"][s0:s1],
                "er20": m15_ctx["er20"][s0:s1],
                "h4_adx14": m15_ctx["h4_adx14"][s0:s1],
                "h4_ema90": m15_ctx["h4_ema90"][s0:s1],
                "h4_bull": m15_ctx["h4_bull"][s0:s1],
                "h4_bear": m15_ctx["h4_bear"][s0:s1],
                "h4_not_strong_bear": m15_ctx["h4_not_strong_bear"][s0:s1],
                "h4_not_strong_bull": m15_ctx["h4_not_strong_bull"][s0:s1],
                "d1_bull": m15_ctx["d1_bull"][s0:s1],
                "d1_bear": m15_ctx["d1_bear"][s0:s1],
                "d1_not_runaway_bear": m15_ctx["d1_not_runaway_bear"][s0:s1],
                "d1_not_runaway_bull": m15_ctx["d1_not_runaway_bull"][s0:s1],
            })
        m15_segs_by_sym[sym] = segs

    # Must refuse < 4 stocks
    with pytest.raises(ValueError):
        sgm.run_stock_universal_2x_search({"AAPL": m15_segs_by_sym["AAPL"]}, [])

    # Strict 2X enforcement in render_stock_universal_2x_strategy
    p_sg1 = dict(sgm.build_stock_family_grid("SG_01", fri_flat_opts=(0,))[0])
    p_sg5 = dict(sgm.build_stock_family_grid("SG_05", fri_flat_opts=(0,))[0])
    p_sg2 = dict(sgm.build_stock_family_grid("SG_02", fri_flat_opts=(0,))[0])
    with pytest.raises(ValueError):
        sgm.render_stock_universal_2x_strategy({
            "symbol": "AAPL",
            "candidate_id": "BAD_3X",
            "components": [
                {"family": "SG_01", "tf": 60, "params": p_sg1},
                {"family": "SG_05", "tf": 60, "params": p_sg5},
                {"family": "SG_02", "tf": 60, "params": p_sg2},
            ],
        })

    # Verify fri_flat=1 composite flattens open position on Friday >= 19 UTC even when legs had fri_flat=0!
    rows_fri: List[Tuple[pd.Timestamp, float]] = []
    start_f = pd.Timestamp("2024-02-05T14:00:00Z")
    px = 130.0
    for wk in range(4):
        for dow in range(5):
            for hr in (14, 15, 16, 17, 18, 19, 20, 21):
                rows_fri.append((start_f + pd.Timedelta(days=7 * wk + dow, hours=hr - 14), px + 0.1 * dow))
                px += 0.2
    idx_f = pd.DatetimeIndex([r[0] for r in rows_fri])
    c_f = np.asarray([r[1] for r in rows_fri], dtype=np.float64)
    o_f = c_f - 0.05
    h_f = np.maximum(o_f, c_f) + 0.2
    l_f = np.minimum(o_f, c_f) - 0.2
    bms_f = idx_f.as_unit("ms").asi8.astype(np.int64)
    c_hr_f = idx_f.hour.to_numpy(np.int8)
    c_dow_f = idx_f.dayofweek.to_numpy(np.int8)
    bars_f = pd.DataFrame(
        {"open": o_f, "high": h_f, "low": l_f, "close": c_f, "spread_pips": np.full(len(c_f), 2.0), "close_time_ms": bms_f},
        index=idx_f,
    )
    m15_f = _build_ctx_from_ticks(sgm._bars_to_synthetic_ticks(bars_f, ps=0.01), symbol="AAPL", tf_min=15, fri_flat=0)
    n_f = m15_f["n"]
    # Inject a long entry right before Friday 19:00 UTC in precomp_list with roll_flat=-1 (fri_flat=0 leg!)
    fri17_idx = int(np.where((m15_f["c_dow"] == 4) & (m15_f["c_hr"] == 17))[0][-1])
    fri19_idx = int(np.where((m15_f["c_dow"] == 4) & (m15_f["c_hr"] >= 19) & (np.arange(n_f) > fri17_idx))[0][0])
    fake_es = np.zeros(n_f, dtype=np.int8)
    fake_es[fri17_idx] = 1
    fake_leg_0 = {
        "es": fake_es,
        "el": np.zeros(n_f, dtype=np.uint8),
        "exs": np.zeros(n_f, dtype=np.uint8),
        "sl": np.full(n_f, 150.0),
        "tp": np.full(n_f, 350.0),
        "atr": np.full(n_f, 0.5),
        "mh": 80, "stale": 0, "ratchet": 0, "roll_flat": -1, "trail": 0.0, "be_trig": 1.25, "adv_cut": 0.0, "prog_lock": 0,
    }
    fake_leg_1 = {**fake_leg_0, "es": np.zeros(n_f, dtype=np.int8)}
    sig_c_ff1, _, _ = sgm.compute_sg_composite_m15_signals(
        m15_f, [], 15.0, precomp_list=[fake_leg_0, fake_leg_1], comp_meta={"enable_trail": False, "fri_flat": 1}
    )
    sig_c_ff0, _, _ = sgm.compute_sg_composite_m15_signals(
        m15_f, [], 15.0, precomp_list=[fake_leg_0, fake_leg_1], comp_meta={"enable_trail": False, "fri_flat": 0}
    )
    assert int(sig_c_ff1[fri17_idx]) == 1
    assert int(sig_c_ff1[fri19_idx]) == SIGNAL_FORCE_EXIT
    assert int(sig_c_ff0[fri19_idx]) == 0

    # Rendered SG_04 x SG_09 composite (gap/bear families) also passes verify_stock_strategy with non-zero signals
    p_sg4 = dict(sgm.build_stock_family_grid("SG_04", fri_flat_opts=(1,))[0])
    p_sg9 = dict(sgm.build_stock_family_grid("SG_09", fri_flat_opts=(1,))[0])
    code_2x = sgm.render_stock_universal_2x_strategy({
        "symbol": "MSFT",
        "candidate_id": "MSFT_SG2X_TR_FF_SG_04M60_SG_09M60_0001",
        "components": [
            {"family": "SG_04", "tf": 60, "params": p_sg4},
            {"family": "SG_09", "tf": 60, "params": p_sg9},
        ],
        "comp_meta": {"enable_trail": True, "fri_flat": 1},
    })
    assert "WARMUP_PREV_WEEKS = 12" in code_2x
    v_res = sgm.verify_stock_strategy(code_2x, "MSFT")
    assert v_res["ok"] is True and v_res["violations"] == 0 and v_res["emitted_signals"] > 0

    # Cross-stock 2X search: verify all 4 stocks evaluated & fri_flat in (0, 1) searched; reject 2/4 or blowup
    seen_syms_per_cfg: Dict[Tuple[int, bool], set[str]] = {}
    t_a = [1_650_000_000_000 + 3_600_000 * k for k in range(25)]
    t_b = [1_720_000_000_000 + 3_600_000 * k for k in range(25)]
    comp_pool = [
        {"candidate_id": "C1", "family": "SG_01", "tf": 60, "params": p_sg1, "plateau_pass_pct": 83.3, "plateau_median_pf": 1.20, "cross_stock_pass_count": 4, "disc_score": 15.0, "disc_ts": t_a},
        {"candidate_id": "C2", "family": "SG_05", "tf": 60, "params": p_sg5, "plateau_pass_pct": 83.3, "plateau_median_pf": 1.18, "cross_stock_pass_count": 4, "disc_score": 14.0, "disc_ts": t_b},
    ]

    def _mock_eval_2x(segments, seg_signals, max_spread=None, fri_flat=0, **kw):
        sym = segments[0]["symbol"]
        # Record every stock evaluated across fri_flat=(0, 1)
        seen_syms_per_cfg.setdefault((int(fri_flat), False), set()).add(sym)
        if int(fri_flat) == 1:
            # Make fri_flat=1 pass 3/4 with TSLA PF=0.90 >= 0.85
            if sym == "TSLA":
                return _make_mock_stock_eval(sym, net_a=-10.0, net_b=20.0, pf=0.90, calmar=0.1, trade_ts=t_b)
            return _make_mock_stock_eval(sym, net_a=150.0, net_b=140.0, pf=1.40, calmar=1.15, trade_ts=t_b)
        # Make fri_flat=0 fail due to TSLA blowup (PF 0.70 < 0.85) even though 3/4 positive
        if sym == "TSLA":
            return _make_mock_stock_eval(sym, net_a=-140.0, net_b=-120.0, pf=0.70, calmar=-0.2, trade_ts=t_a)
        return _make_mock_stock_eval(sym, net_a=150.0, net_b=140.0, pf=1.40, calmar=1.15, trade_ts=t_a)

    monkeypatch.setattr(sgm, "evaluate_stock_candidate", _mock_eval_2x)
    survs, diags, tested = sgm.run_stock_universal_2x_search(m15_segs_by_sym, comp_pool)
    assert tested == 4  # 1 pair * 2 fri_flat * 2 enable_trail
    assert seen_syms_per_cfg[(0, False)] == set(sgm.STOCK_4_SYMBOLS)
    assert seen_syms_per_cfg[(1, False)] == set(sgm.STOCK_4_SYMBOLS)
    assert len(diags) == 4
    assert len(survs) == 2  # Only fri_flat=1 TR & NT passed
    assert all(s["fri_flat"] == 1 and len(s["components"]) == 2 for s in survs)
    assert {s["universal_id"] for s in survs} == {
        "UNIV_SG2X_TR_FF_SG_01M60_SG_05M60_0001",
        "UNIV_SG2X_NT_FF_SG_01M60_SG_05M60_0001",
    }


def test_wave2_cli_and_dispatcher_harvester_compatibility(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import scripts.dispatch_v51_ix_and_gen_stocks as dix

    input_root = tmp_path / "input"
    out_dir_sharded = tmp_path / "out_aapl"
    out_dir_multi = tmp_path / "out_multi"
    strat_dir = tmp_path / "payload" / "existing_strategies"
    comp_dir = tmp_path / "payload" / "components" / "w1_sg"
    comp_dir.mkdir(parents=True, exist_ok=True)
    for sym in sgm.STOCK_4_SYMBOLS:
        (strat_dir / sym).mkdir(parents=True, exist_ok=True)

    ticks = _make_equity_session_ticks(n_weeks=18, base_px=150.0, ps=0.01, seed=81, mode="mixed")
    pqs: Dict[str, Path] = {}
    splits: Dict[str, Dict[str, Any]] = {}
    for sym in sgm.STOCK_4_SYMBOLS:
        pq = input_root / f"{sym}_disc_m15.parquet"
        _build_synthetic_disc_parquet(pq, sym, ticks)
        pqs[sym] = pq
        splits[sym] = {
            "symbol": sym,
            "base_dir": str(input_root),
            "holdout_resolved": set(),
            "seg_files": [[Path(f"f{i}.pq") for i in range(26)] for _ in range(4)],
            "seg_weeks": [list(range(1, 27)) for _ in range(4)],
            "eras": [],
        }

    p_sg1 = dict(sgm._expand_sg_grid((1,), rsi_th=(48.0,), htf_flt=(0,), dir_mode=("both",))[0])
    p_sg5 = dict(sgm._expand_sg_grid((1,), rsi_th=(25.0,), rsi_p=(3,), flush_bars=(1,))[0])
    ts_1 = [1_650_000_000_000 + 3_600_000 * k for k in range(25)]
    ts_2 = [1_730_000_000_000 + 3_600_000 * k for k in range(25)]
    (comp_dir / "aapl_sg_universal_1_5_disc_components.json").write_text(json.dumps([{
        "candidate_id": "AAPL_SG_01_FF_M60_0001", "universal_id": "UNIV_SG_01_M60_0001",
        "symbol": "AAPL", "family": "SG_01", "tf": 60, "params": p_sg1,
        "plateau_pass_pct": 83.3, "plateau_median_pf": 1.20, "cross_stock_pass_count": 4,
        "min_ticker_disc_pf": 1.05, "pooled_pf": 1.30, "disc_score": 15.0, "disc_ts": ts_1,
    }], indent=2), encoding="utf-8")
    (comp_dir / "nvda_sg_universal_6_10_disc_components.json").write_text(json.dumps([{
        "candidate_id": "NVDA_SG_05_FF_M60_0002", "universal_id": "UNIV_SG_05_M60_0002",
        "symbol": "NVDA", "family": "SG_05", "tf": 60, "params": p_sg5,
        "plateau_pass_pct": 83.3, "plateau_median_pf": 1.18, "cross_stock_pass_count": 4,
        "min_ticker_disc_pf": 1.02, "pooled_pf": 1.28, "disc_score": 14.0, "disc_ts": ts_2,
    }], indent=2), encoding="utf-8")

    monkeypatch.setattr(sgm, "load_dual_era_split", lambda sym, root: splits[sym])
    monkeypatch.setattr(sgm, "build_discovery_m15_cache", lambda sp, pip_size, mode, cache_pq, workers=1: pqs[sp["symbol"]])
    monkeypatch.setattr(
        sgm,
        "evaluate_stock_candidate",
        lambda segments, seg_signals, max_spread=None, fri_flat=0, **kw: _make_mock_stock_eval(
            segments[0]["symbol"], net_a=120.0, net_b=115.0, pf=1.35, calmar=1.10, trade_ts=ts_2
        ),
    )

    # Verify Wave 1 *_sg_*_disc_components.json pattern matches collect_components_payload(stock_wave2)
    comp_payload, comp_names = dix.collect_components_payload(
        component_source="stock_wave2",
        symbol="AAPL",
        wave1_components_dir=comp_dir,
    )
    assert sorted(comp_names) == [
        "w1_sg/aapl_sg_universal_1_5_disc_components.json",
        "w1_sg/nvda_sg_universal_6_10_disc_components.json",
    ]
    assert len(comp_payload) == 2

    # Mock Holdout and verify it runs ONLY on --target-symbols ("AAPL"), AFTER 4-stock Discovery
    holdout_calls: List[str] = []

    def _mock_holdout(sym: str, split_info: Dict[str, Any], sym_finalists: List[Dict[str, Any]], workers: int = 2) -> None:
        holdout_calls.append(sym)
        for f in sym_finalists:
            f["holdout_tier"] = "STRICT_DEPLOYABLE"
            f["holdout_viability"] = {"comb_ann_return_pct": 14.0, "fail_reasons": []}
            f["holdout_era_a"] = {"calmar": 1.1, "net": 95.0, "pf": 1.32}
            f["holdout_era_b"] = {"calmar": 1.0, "net": 85.0, "pf": 1.28}
            f["holdout_era_a_ts"] = [1_800_000_000_000 + 3_600_000 * k for k in range(20)]
            f["holdout_era_b_ts"] = [1_850_000_000_000 + 3_600_000 * k for k in range(20)]

    monkeypatch.setattr(sgm, "evaluate_macro_holdout", _mock_holdout)

    # Exact Wave 2 CLI invocation from dispatch_v51_ix_and_gen_stocks.py
    sgm.main([
        "--mode", "sg_universal_2x",
        "--input-root", str(input_root),
        "--out-dir", str(out_dir_sharded),
        "--strat-dir", str(strat_dir),
        "--workers", "1",
        "--target-symbols", "AAPL",
        "--max-overlap", "0.3500",
        "--n-finalists", "8",
        "--comp-dirs", str(tmp_path / "payload" / "components"),
    ])
    assert holdout_calls == ["AAPL"]
    sharded_rep = out_dir_sharded / "stock_sg_universal_2x_aapl_report.json"
    assert sharded_rep.is_file()
    found_rep = dix._find_harvest_report_path(out_dir_sharded, "AAPL", "sg_universal_2x", "stock")
    assert found_rep is not None and found_rep.resolve() == sharded_rep.resolve()

    # Confirm _find_harvest_report_path resolves stock_sg_universal_2x_<sym>_report.json for all 4 stocks
    for sym in sgm.STOCK_4_SYMBOLS:
        probe_dir = tmp_path / f"probe_{sym.lower()}"
        probe_dir.mkdir(parents=True, exist_ok=True)
        exp_p = probe_dir / f"stock_sg_universal_2x_{sym.lower()}_report.json"
        exp_p.write_text("{}", encoding="utf-8")
        got_p = dix._find_harvest_report_path(probe_dir, sym, "sg_universal_2x", "stock")
        assert got_p is not None and got_p.resolve() == exp_p.resolve()

    cert_pys = list(out_dir_sharded.glob("AAPL_SG2X_*.py"))
    assert len(cert_pys) >= 1
    for cp in cert_pys:
        code_txt = cp.read_text(encoding="utf-8")
        assert "WARMUP_PREV_WEEKS = 12" in code_txt
        v_chk = sgm.verify_stock_strategy(code_txt, "AAPL")
        assert v_chk["ok"] is True and v_chk["violations"] == 0 and v_chk["emitted_signals"] > 0

    # Multi-symbol >1 target_symbols writes stock_sg_universal_2x_report.json
    sgm.main([
        "--mode", "sg_universal_2x",
        "--input-root", str(input_root),
        "--out-dir", str(out_dir_multi),
        "--strat-dir", str(strat_dir),
        "--workers", "1",
        "--target-symbols", "AAPL,MSFT",
        "--max-overlap", "0.3500",
        "--n-finalists", "8",
        "--comp-dirs", str(tmp_path / "payload" / "components"),
        "--skip-holdout",
    ])
    multi_rep = out_dir_multi / "stock_sg_universal_2x_report.json"
    assert multi_rep.is_file()
    assert "$" not in sharded_rep.read_text(encoding="utf-8")
