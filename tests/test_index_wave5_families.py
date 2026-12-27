from __future__ import annotations

import ast
import json
from pathlib import Path
import subprocess
import sys
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import pytest

import ta_edge_sop.four_frontiers.index_specialist_miner as ism
import ta_edge_sop.four_frontiers.index_wave5_families as w5
from ta_edge_sop.four_frontiers.plan3_multiasset_miner import (
    _build_multiasset_segment_context,
)
from ta_edge_sop.intraday_families_10yr import _exit_flags_from_mode
from ta_edge_sop.ta_core import _sim_segment_bars_with_sl, build_dynamic_exit_signals_v3


def _make_wave5_m15_bars(
    n_bars: int = 5760,
    *,
    symbol: str = "SPXUSD",
    start_utc: str = "2025-01-06T00:00:00Z",
    seed: int = 42,
) -> pd.DataFrame:
    """
    Deterministic multi-week M15 OHLC bars (~60 days -> ~480 M180 / ~360 M240 bars)
    containing trend drives, chop ranges, sharp selloffs/rallies, and NR7 compressions.
    """
    ism.validate_index_symbol(symbol)
    spec = ism.get_index_asset_spec(symbol)
    ps = float(spec["pip_size"])
    base_px = {
        "SPXUSD": 4800.0,
        "UKXGBP": 7700.0,
        "FRXEUR": 7600.0,
        "HKXHKD": 17500.0,
    }[symbol]

    rng = np.random.default_rng(seed)
    ts_open = pd.date_range(start_utc, periods=n_bars, freq="15min", tz="UTC")
    t = np.arange(n_bars, dtype=np.float64)

    # Multi-regime envelope: quiet compression pockets + trending waves + sharp dips
    comp_env = 0.25 + 1.45 * (0.5 - 0.5 * np.cos(2.0 * np.pi * t / 768.0))
    wave = base_px * 0.012 * comp_env * (
        0.60 * np.sin(2.0 * np.pi * t / 192.0)
        + 0.40 * np.cos(2.0 * np.pi * t / 53.0)
    )
    rw = np.cumsum(rng.normal(0.0, base_px * 0.00045, size=n_bars))
    close = np.maximum(base_px + wave + rw, base_px * 0.25)

    open_px = np.empty(n_bars, dtype=np.float64)
    open_px[0] = close[0]
    open_px[1:] = close[:-1] + rng.normal(0.0, ps * 1.2, size=n_bars - 1)

    # Periodic volatility compression pockets so NR7 setups occur reliably on HTF bars
    wick_scale = np.where((t % 128.0) < 24.0, 0.25, 1.0)
    wick = (
        np.abs(rng.normal(0.0, base_px * 0.0011, size=n_bars)) * wick_scale
        + 2.0 * ps
    )
    high = np.maximum(open_px, close) + wick
    low = np.minimum(open_px, close) - wick

    spread_val = max(
        float(spec["spread_floor_pips"]),
        min(float(spec["max_spread"]) * 0.30, 3.0),
    )
    spread_pips = np.full(n_bars, spread_val, dtype=np.float64)
    vol = rng.integers(80, 500, size=n_bars).astype(np.float64)

    close_dt = ts_open + pd.Timedelta(minutes=15)
    close_ms = close_dt.as_unit("ms").asi8.astype(np.int64)
    iso_week = ts_open.isocalendar().week.to_numpy(dtype=np.int32)
    week_num = (ts_open.year.to_numpy(dtype=np.int32) - ts_open.year[0]) * 52 + iso_week

    return pd.DataFrame(
        {
            "open": open_px,
            "high": high,
            "low": low,
            "close": close,
            "spread_pips": spread_pips,
            "close_time_ms": close_ms,
            "week_num": week_num,
            "vol": vol,
        },
        index=close_dt.tz_localize(None).as_unit("ms"),
    )


def _build_htf_ctx(
    bars: pd.DataFrame,
    symbol: str = "SPXUSD",
    tf_min: int = 120,
) -> Dict[str, Any]:
    return _build_multiasset_segment_context(
        bars,
        symbol,
        tf_min=tf_min,
        seg_id=0,
        era_id=0,
        seg_years=0.25,
        base_tf=15,
    )


def _slice_ctx(ctx: Dict[str, Any], n_cut: int) -> Dict[str, Any]:
    n_full = int(ctx["n"])
    sliced: Dict[str, Any] = {}
    for k, v in ctx.items():
        if k == "n":
            sliced["n"] = int(n_cut)
        elif k == "bars" and isinstance(v, pd.DataFrame):
            sliced["bars"] = v.iloc[:n_cut].copy()
        elif isinstance(v, np.ndarray) and len(v) == n_full:
            sliced[k] = v[:n_cut].copy()
        else:
            sliced[k] = v
    return sliced


# ==============================================================================
# 1. Exports, Lazy Import Safety, Guardrails & Empty/Minimal Context Handling
# ==============================================================================
def test_wave5_exports_guardrails_and_zero_circular_imports() -> None:
    assert w5.WAVE5_SPECIALIST_FAMILIES == ("IX_21", "IX_22", "IX_23", "IX_24", "IX_25")
    assert set(w5.WAVE5_FAMILY_NAMES.keys()) == set(w5.WAVE5_SPECIALIST_FAMILIES)
    for fam in w5.WAVE5_SPECIALIST_FAMILIES:
        assert isinstance(w5.WAVE5_FAMILY_NAMES[fam], str)
        assert len(w5.WAVE5_FAMILY_NAMES[fam]) > 0

    # Both import orders must succeed cleanly in isolated processes
    for stmt in (
        "import ta_edge_sop.four_frontiers.index_wave5_families as w5; import ta_edge_sop.four_frontiers.index_specialist_miner as ism",
        "import ta_edge_sop.four_frontiers.index_specialist_miner as ism; import ta_edge_sop.four_frontiers.index_wave5_families as w5",
    ):
        proc = subprocess.run(
            [sys.executable, "-c", stmt],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"Import order failed ({stmt}): {proc.stderr}"

    with pytest.raises(ValueError):
        w5.build_wave5_family_grid("IX_99", symbol="SPXUSD")
    with pytest.raises(ValueError):
        w5.precompute_wave5_indicators("IX_01", {"symbol": "SPXUSD", "n": 0})
    with pytest.raises(ValueError):
        w5.compute_wave5_raw_entries("IX_20", {"symbol": "SPXUSD", "n": 0}, {}, 8.0)
    with pytest.raises(ValueError):
        w5.build_wave5_family_grid("IX_21", symbol="SPXUSD", dir_modes=("invalid_dm",))

    for bad_sym in ("USDJPY", "USATECHIDXUSD", "NSXUSD", "EURUSD"):
        with pytest.raises(ValueError):
            w5.build_wave5_family_grid("IX_21", symbol=bad_sym)
        with pytest.raises(ValueError):
            w5.precompute_wave5_indicators("IX_21", {"symbol": bad_sym, "n": 0})
        with pytest.raises(ValueError):
            w5.compute_wave5_raw_entries("IX_21", {"symbol": bad_sym, "n": 0}, {}, 8.0)

    # Empty n=0 context degrades gracefully
    for fam in w5.WAVE5_SPECIALIST_FAMILIES:
        empty_ind = w5.precompute_wave5_indicators(fam, {"symbol": "SPXUSD", "n": 0, "tf": 180})
        assert int(empty_ind["n"]) == 0
        es, el, exs, cnt = w5.compute_wave5_raw_entries(fam, empty_ind, {"dir_mode": "both"}, 8.0)
        assert len(es) == 0 and len(el) == 0 and len(exs) == 0 and cnt == 0

    # Minimal array-only context (omitting DataFrame `bars`) also succeeds
    n_min = 90
    c_arr = 4800.0 + np.cumsum(np.sin(np.arange(n_min) * 0.25) * 4.0)
    min_ctx = {
        "symbol": "SPXUSD",
        "tf": 180,
        "o": c_arr - 1.0,
        "h": c_arr + 3.0,
        "l": c_arr - 3.0,
        "c": c_arr,
    }
    for fam in w5.WAVE5_SPECIALIST_FAMILIES:
        ind_m = w5.precompute_wave5_indicators(fam, min_ctx)
        assert int(ind_m["n"]) == n_min
        es_m, el_m, exs_m, cnt_m = w5.compute_wave5_raw_entries(
            fam, ind_m, w5.build_wave5_family_grid(fam, "SPXUSD")[0], 8.0
        )
        assert es_m.shape == (n_min,) and cnt_m == int(np.count_nonzero(es_m))
        assert el_m.shape == (n_min,) and exs_m.shape == (n_min,)


# ==============================================================================
# 2. Grid Schema, Bounds, Signal Generation & Dynamic Exit Parity Across 4 Indices
# ==============================================================================
@pytest.mark.parametrize("symbol", ism.INDEX_4_SYMBOLS)
def test_wave5_grids_signals_and_exit_parity_across_4_indices(symbol: str) -> None:
    bars_m15 = _make_wave5_m15_bars(n_bars=5760, symbol=symbol, seed=101)
    # Test across HTF timeframes M120, M180, M240
    tf_min = {"SPXUSD": 120, "UKXGBP": 180, "FRXEUR": 240, "HKXHKD": 120}[symbol]
    ctx = _build_htf_ctx(bars_m15, symbol=symbol, tf_min=tf_min)
    spec = ism.get_index_asset_spec(symbol)
    max_sp = float(spec["max_spread"])
    max_sl_p = float(spec["max_sl_pips"])
    comm_p, slip_p, _ = ism.get_asset_friction(symbol)
    n = int(ctx["n"])
    valid_windows = set(ism.INDEX_SESSION_ANCHORS[symbol]["windows"].keys())

    required_keys = {
        "dir_mode",
        "ix_sess",
        "loss_cd",
        "adv_cut",
        "exit_mode",
        "sl_m",
        "tp_m",
        "max_hold",
        "atr_max",
        "roll_flat",
    }

    for fam in w5.WAVE5_SPECIALIST_FAMILIES:
        grid = w5.build_wave5_family_grid(fam, symbol=symbol)
        assert 140 <= len(grid) <= 220, f"{fam} {symbol} grid len={len(grid)} outside [140, 220]"
        assert {p["dir_mode"] for p in grid} == {"both", "long_only", "short_only"}
        assert {p["loss_cd"] for p in grid} == {0, 3, 5}
        assert {p["adv_cut"] for p in grid} == {0.0, 0.75}
        assert {p["roll_flat"] for p in grid} <= {-1, 0}

        for p in grid:
            assert required_keys <= set(p.keys())
            assert p["ix_sess"] in valid_windows
            assert float(p["sl_m"]) > 0.0 and float(p["tp_m"]) > float(p["sl_m"])
            assert int(p["max_hold"]) >= 10
            json.dumps(p)  # Must remain JSON-serializable for tensor prescreen cache keys

        ind = w5.precompute_wave5_indicators(fam, ctx)
        assert int(ind["n"]) == n

        total_fam_entries = 0
        # Evaluate every grid config to ensure 0 exceptions & strict invariants
        for gi, params in enumerate(grid):
            es, el, exs, cnt = w5.compute_wave5_raw_entries(fam, ind, params, max_sp)
            assert es.shape == (n,) and es.dtype == np.int8, f"{fam} {symbol} #{gi} bad es"
            assert el.shape == (n,) and el.dtype == np.uint8, f"{fam} {symbol} #{gi} bad el"
            assert exs.shape == (n,) and exs.dtype == np.uint8, f"{fam} {symbol} #{gi} bad exs"
            assert set(np.unique(es).tolist()) <= {-1, 0, 1}
            assert set(np.unique(el).tolist()) <= {0, 1}
            assert set(np.unique(exs).tolist()) <= {0, 1}
            assert isinstance(cnt, int) and cnt == int(np.count_nonzero(es))
            total_fam_entries += cnt

            dm = params["dir_mode"]
            if dm == "long_only":
                assert int(np.count_nonzero(es == -1)) == 0
            elif dm == "short_only":
                assert int(np.count_nonzero(es == 1)) == 0

            # IX_25 must strictly fire within exchange cash sessions
            if fam == "IX_25" and cnt > 0:
                cash_mask = ism.index_session_mask(ind["o_hr"], symbol, params["ix_sess"], tf_min)
                assert np.all(cash_mask[es != 0])

        assert total_fam_entries > 0, f"{fam} emitted 0 entries on {symbol} M{tf_min}"

        # Parity check with build_dynamic_exit_signals_v3 and _sim_segment_bars_with_sl
        p0 = dict(grid[0])
        es0, el0, exs0, _ = w5.compute_wave5_raw_entries(fam, ind, p0, max_sp)
        el_u, ex_u, stale, ratch, trail_m, be_tr = _exit_flags_from_mode(
            p0["exit_mode"], el0, exs0, n
        )
        atr_safe = np.nan_to_num(ind["atr14_pips"], nan=20.0)
        sl_a = np.clip(atr_safe * float(p0["sl_m"]), 7.0, max_sl_p)
        tp_a = np.clip(atr_safe * float(p0["tp_m"]), 10.5, max_sl_p * 3.2)
        sigs = build_dynamic_exit_signals_v3(
            es0, el_u, ex_u, sl_a, tp_a,
            max(5, int(p0["max_hold"])),
            ind["fri_close"], ind["week_end"], ind["c_hr"],
            ind["bo"], ind["bh"], ind["bl"], ind["bc"],
            ind["ao"], ind["ah"], ind["al"], ind["ac"],
            ind["atr14"], float(ind["ps"]), float(comm_p), float(slip_p),
            stale, ratch, int(p0["roll_flat"]), trail_m, be_tr,
            int(p0["loss_cd"]), float(p0["adv_cut"]), 0,
        )
        assert sigs.shape == (n,) and sigs.dtype == np.int8
        pips, _, _, _, _ = _sim_segment_bars_with_sl(
            sigs, sl_a, tp_a,
            ind["bo"], ind["bh"], ind["bl"], ind["bc"],
            ind["ao"], ind["ah"], ind["al"], ind["ac"],
            ind["sp"], ind["c_hr"], ind["week_end"], ctx["wks"],
            float(ind["ps"]), float(comm_p), float(slip_p),
            max_sp, 1.0, int(p0["roll_flat"]),
        )
        assert pips.ndim == 1

    # Verify dir_modes override filters cleanly
    lo_grid = w5.build_wave5_family_grid("IX_21", symbol=symbol, dir_modes=("long_only",))
    assert len(lo_grid) > 0 and all(p["dir_mode"] == "long_only" for p in lo_grid)


# ==============================================================================
# 3. Strict Prefix-Invariance & Future-Poisoned Bar Causality (`IX_21..IX_25`)
# ==============================================================================
@pytest.mark.parametrize("tf_min", (120, 180, 240))
@pytest.mark.parametrize("family", w5.WAVE5_SPECIALIST_FAMILIES)
def test_wave5_strict_prefix_invariance_and_future_poison(family: str, tf_min: int) -> None:
    bars_full = _make_wave5_m15_bars(n_bars=5760, symbol="SPXUSD", seed=77)
    ctx_full = _build_htf_ctx(bars_full, symbol="SPXUSD", tf_min=tf_min)
    ind_full = w5.precompute_wave5_indicators(family, ctx_full)
    grid = w5.build_wave5_family_grid(family, symbol="SPXUSD")
    max_sp = float(ism.get_index_asset_spec("SPXUSD")["max_spread"])

    sample_params: List[Dict[str, Any]] = [
        dict(grid[0]),
        dict(grid[len(grid) // 3]),
        dict(grid[(2 * len(grid)) // 3]),
        dict(grid[-1]),
    ]
    full_outputs = [
        w5.compute_wave5_raw_entries(family, ind_full, p, max_sp) for p in sample_params
    ]

    n_full = int(ctx_full["n"])
    m15_per_htf = tf_min // 15

    # Prefix truncation across multiple M15 boundaries (aligning cleanly to bar closes)
    for m15_cut in (1440, 2400, 3600, 4800):
        bars_cut = bars_full.iloc[:m15_cut].copy()
        ctx_cut = _build_htf_ctx(bars_cut, symbol="SPXUSD", tf_min=tf_min)
        n_cut = int(ctx_cut["n"])
        ind_cut = w5.precompute_wave5_indicators(family, ctx_cut)

        for key, arr_full in ind_full.items():
            if isinstance(arr_full, np.ndarray) and arr_full.shape == (n_full,):
                np.testing.assert_array_equal(
                    ind_cut[key],
                    arr_full[:n_cut],
                    err_msg=f"Indicator lookahead leak in {family} M{tf_min} key={key} at n_cut={n_cut}",
                )

        for p_idx, p in enumerate(sample_params):
            es_c, el_c, exs_c, cnt_c = w5.compute_wave5_raw_entries(family, ind_cut, p, max_sp)
            es_f, el_f, exs_f, _ = full_outputs[p_idx]
            np.testing.assert_array_equal(es_c, es_f[:n_cut])
            np.testing.assert_array_equal(el_c, el_f[:n_cut])
            np.testing.assert_array_equal(exs_c, exs_f[:n_cut])
            assert cnt_c == int(np.count_nonzero(es_c))

        # Also test direct context slicing via _slice_ctx on odd HTF cut
        odd_cut = max(10, n_cut - 7)
        ctx_s = _slice_ctx(ctx_full, odd_cut)
        ind_s = w5.precompute_wave5_indicators(family, ctx_s)
        for p_idx, p in enumerate(sample_params):
            es_s, el_s, exs_s, _ = w5.compute_wave5_raw_entries(family, ind_s, p, max_sp)
            es_f, el_f, exs_f, _ = full_outputs[p_idx]
            np.testing.assert_array_equal(es_s, es_f[:odd_cut])
            np.testing.assert_array_equal(el_s, el_f[:odd_cut])
            np.testing.assert_array_equal(exs_s, exs_f[:odd_cut])

    # Future-shock poison test: violently corrupt all M15 bars after cut_m15
    cut_m15 = 2880
    cut_htf = cut_m15 // m15_per_htf
    bars_poison = bars_full.copy()
    bars_poison.iloc[cut_m15:, bars_poison.columns.get_loc("open")] *= 3.5
    bars_poison.iloc[cut_m15:, bars_poison.columns.get_loc("high")] *= 4.0
    bars_poison.iloc[cut_m15:, bars_poison.columns.get_loc("low")] *= 0.25
    bars_poison.iloc[cut_m15:, bars_poison.columns.get_loc("close")] *= 3.2
    bars_poison.iloc[cut_m15:, bars_poison.columns.get_loc("vol")] *= 10.0

    ctx_poison = _build_htf_ctx(bars_poison, symbol="SPXUSD", tf_min=tf_min)
    ind_poison = w5.precompute_wave5_indicators(family, ctx_poison)
    for key, arr_full in ind_full.items():
        if isinstance(arr_full, np.ndarray) and arr_full.shape == (n_full,):
            np.testing.assert_array_equal(
                ind_poison[key][:cut_htf],
                arr_full[:cut_htf],
                err_msg=f"Future poison leak in {family} M{tf_min} key={key}",
            )
    for p_idx, p in enumerate(sample_params):
        es_p, el_p, exs_p, _ = w5.compute_wave5_raw_entries(family, ind_poison, p, max_sp)
        es_f, el_f, exs_f, _ = full_outputs[p_idx]
        np.testing.assert_array_equal(es_p[:cut_htf], es_f[:cut_htf])
        np.testing.assert_array_equal(el_p[:cut_htf], el_f[:cut_htf])
        np.testing.assert_array_equal(exs_p[:cut_htf], exs_f[:cut_htf])


# ==============================================================================
# 4. Family-Specific Domain & Adversarial Causality Tests
# ==============================================================================
def test_ix21_rolling_pct_rank_exact_causality() -> None:
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 0.5, 6.0, 3.0], dtype=np.float64)
    r = w5.causal_rolling_pct_rank(x, window=4)
    assert np.all(np.isnan(r[:4]))
    # i=4: x[4]=5.0 vs strictly past [1, 2, 3, 4] -> all 4 strictly smaller -> 1.0
    assert r[4] == pytest.approx(1.0)
    # i=5: x[5]=0.5 vs strictly past [2, 3, 4, 5] -> 0 smaller -> 0.0
    assert r[5] == pytest.approx(0.0)
    # i=6: x[6]=6.0 vs strictly past [3, 4, 5, 0.5] -> all 4 smaller -> 1.0
    assert r[6] == pytest.approx(1.0)
    # i=7: x[7]=3.0 vs strictly past [4, 5, 0.5, 6.0] -> 1 smaller (0.5) -> 0.25
    assert r[7] == pytest.approx(0.25)

    # Constant array returns exact midpoint 0.5 (never false 0.0 or 1.0 extremes)
    const = np.full(12, 0.0, dtype=np.float64)
    rc = w5.causal_rolling_pct_rank(const, window=5)
    assert np.all(rc[5:] == pytest.approx(0.5))

    # Mutating x[5:] must NOT affect r[:5]
    x_mut = x.copy()
    x_mut[5:] = 999.0
    np.testing.assert_array_equal(w5.causal_rolling_pct_rank(x_mut, window=4)[:5], r[:5])


def test_ix22_er_regime_warmup_guard_and_disjoint_switch() -> None:
    bars_m15 = _make_wave5_m15_bars(n_bars=3200, symbol="SPXUSD", seed=22)
    ctx = _build_htf_ctx(bars_m15, symbol="SPXUSD", tf_min=120)
    ind = w5.precompute_wave5_indicators("IX_22", ctx)

    # First er_p bars must stay NaN (not 0.0) so low-ER MR never fires during warmup
    assert np.all(np.isnan(ind["ix22_er_14"][:14]))
    assert np.all(np.isnan(ind["ix22_er_24"][:24]))

    # High-ER (>= 0.30) and low-ER (<= 0.18) are strictly mutually exclusive
    er14 = ind["ix22_er_14"]
    hi = np.isfinite(er14) & (er14 >= 0.30)
    lo = np.isfinite(er14) & (er14 <= 0.18)
    assert not bool(np.any(hi & lo))

    # In dead mid-zone (0.24), neither high-ER trend nor low-ER fade may fire
    ind_mid = dict(ind)
    ind_mid["ix22_er_14"] = np.full(int(ind["n"]), 0.24, dtype=np.float64)
    p = {
        "er_p": 14, "er_hi": 0.30, "er_lo": 0.18, "don_p": 16,
        "z_th": 1.10, "anchor": "vwap20", "ix_sess": "all",
        "dir_mode": "both", "sl_m": 1.5, "atr_max": 1.95,
    }
    _, _, _, cnt_mid = w5.compute_wave5_raw_entries("IX_22", ind_mid, p, 8.0)
    assert cnt_mid == 0


def test_ix23_vol_norm_oscillator_and_ix24_semivar_skew_gating() -> None:
    bars_m15 = _make_wave5_m15_bars(n_bars=4800, symbol="SPXUSD", seed=23)
    ctx = _build_htf_ctx(bars_m15, symbol="SPXUSD", tf_min=120)
    max_sp = float(ism.get_index_asset_spec("SPXUSD")["max_spread"])

    # IX_23: verify oscillator uses strictly prior donchian_prev midpoint
    ind23 = w5.precompute_wave5_indicators("IX_23", ctx)
    p23 = {
        "don_p": 14, "osc_th": 1.05, "rsi_p": 3, "rsi_th": 38.0,
        "ix_sess": "all", "dir_mode": "both", "sl_m": 1.5, "atr_max": 1.95,
    }
    es23, _, _, cnt23 = w5.compute_wave5_raw_entries("IX_23", ind23, p23, max_sp)
    assert cnt23 > 0
    # Every long snapback has posc <= -1.05 and osc > posc; every short has posc >= 1.05 and osc < posc
    posc = ind23["ix23_posc_14"]
    osc = ind23["ix23_osc_14"]
    assert np.all(posc[es23 == 1] <= -1.05) and np.all(osc[es23 == 1] > posc[es23 == 1])
    assert np.all(posc[es23 == -1] >= 1.05) and np.all(osc[es23 == -1] < posc[es23 == -1])

    # IX_24: verify downside semivariance skew gates capitulation dips vs bear breakdowns
    ctx24 = dict(ctx)
    n = int(ctx24["n"])
    # Disable bear HTF in first half, disable runaway-bear guard in second half
    ctx24["h4_bear"] = np.zeros(n, dtype=bool)
    ctx24["d1_bear"] = np.zeros(n, dtype=bool)
    ctx24["h4_bear"][n // 2 :] = True
    ctx24["d1_bear"][n // 2 :] = True
    ind24 = w5.precompute_wave5_indicators("IX_24", ctx24)
    p24 = {
        "sv_w": 20, "skew_th": 0.18, "mode": "capitulation_dip",
        "ix_sess": "all", "dir_mode": "both", "sl_m": 1.5, "atr_max": 2.35,
    }
    es24, _, _, _ = w5.compute_wave5_raw_entries("IX_24", ind24, p24, max_sp)
    # First half has h4_bear=False & d1_bear=False -> 0 short breakdowns in [:n//2]
    assert int(np.count_nonzero(es24[: n // 2] == -1)) == 0


def test_ix25_nr7_exact_lag_and_cash_hours_across_symbols() -> None:
    # 1. Exact NR7 lag test: bars 0..9 strictly widen (no prior NR7), bar 10 has
    #    smallest TR of bars [4..10], so nr7_setup is False at bar 10 and True ONLY at bar 11!
    n = 20
    o = np.full(n, 100.0, dtype=np.float64)
    c = np.full(n, 100.0, dtype=np.float64)
    half_rng = 5.0 + 0.5 * np.arange(n, dtype=np.float64)
    h = 100.0 + half_rng
    l = 100.0 - half_rng
    # Bar 10 compressed to TR = 2.0 (narrowest of bars 4..10)
    h[10], l[10] = 101.0, 99.0
    tr = w5.tr_series(h, l, c)
    assert tr[10] == pytest.approx(2.0)

    ctx_nr = {
        "symbol": "SPXUSD",
        "tf": 120,
        "o": o,
        "h": h,
        "l": l,
        "c": c,
        "o_hr": np.full(n, 14, dtype=np.int8),  # SPXUSD cash hours
    }
    ind_nr = w5.precompute_wave5_indicators("IX_25", ctx_nr)
    setup = ind_nr["ix25_nr7_setup"]
    assert not bool(np.any(setup[:11]))
    assert bool(setup[11]) is True

    # Adversarial future mutation at bar 11 must NOT alter setup[:12]
    h_mut = h.copy()
    h_mut[11] = 150.0
    ind_mut = w5.precompute_wave5_indicators("IX_25", {**ctx_nr, "h": h_mut})
    np.testing.assert_array_equal(ind_mut["ix25_nr7_setup"][:12], setup[:12])

    # 2. Cash-hours-only enforcement across all 4 symbols on M120
    for sym in ism.INDEX_4_SYMBOLS:
        bars_m15 = _make_wave5_m15_bars(n_bars=4800, symbol=sym, seed=25)
        ctx_s = _build_htf_ctx(bars_m15, symbol=sym, tf_min=120)
        ind_s = w5.precompute_wave5_indicators("IX_25", ctx_s)
        max_sp = float(ism.get_index_asset_spec(sym)["max_spread"])
        tot_cash_hits = 0
        for p in w5.build_wave5_family_grid("IX_25", symbol=sym):
            assert p["ix_sess"] in ("cash_open", "cash_full")
            es_s, _, _, cnt_s = w5.compute_wave5_raw_entries("IX_25", ind_s, p, max_sp)
            tot_cash_hits += cnt_s
            if cnt_s > 0:
                allowed = ism.index_session_mask(ind_s["o_hr"], sym, p["ix_sess"], 120)
                assert np.all(allowed[es_s != 0])
                assert np.all(ind_s["ix25_nr7_setup"][es_s != 0])
        assert tot_cash_hits > 0


# ==============================================================================
# 5. AST Static Causality Audit
# ==============================================================================
def test_wave5_source_ast_has_zero_future_shifts_or_bfill() -> None:
    src_path = (
        Path(__file__).resolve().parent.parent
        / "ta_edge_sop"
        / "four_frontiers"
        / "index_wave5_families.py"
    )
    src = src_path.read_text(encoding="utf-8")
    tree = ast.parse(src)
    assert "bfill" not in src
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn = node.func
            name = fn.attr if isinstance(fn, ast.Attribute) else (fn.id if isinstance(fn, ast.Name) else "")
            if name in ("shift", "shift_past"):
                for arg in node.args[1:]:
                    if isinstance(arg, ast.UnaryOp) and isinstance(arg.op, ast.USub):
                        raise AssertionError("Negative shift detected in index_wave5_families.py")
            for kw in node.keywords:
                if kw.arg == "center" and isinstance(kw.value, ast.Constant) and kw.value.value is True:
                    raise AssertionError("center=True detected in index_wave5_families.py")
