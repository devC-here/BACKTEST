from __future__ import annotations

import ast
import json
from pathlib import Path
import py_compile
import subprocess
import sys
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import pytest

import ta_edge_sop.four_frontiers.index_specialist_miner as ism
import ta_edge_sop.four_frontiers.index_wave7_families as w7
from ta_edge_sop.four_frontiers.plan3_multiasset_miner import (
    _build_multiasset_segment_context,
)
from ta_edge_sop.intraday_families_10yr import _exit_flags_from_mode
from ta_edge_sop.ta_core import _sim_segment_bars_with_sl, build_dynamic_exit_signals_v3


STANDARD_CONTROL_KEYS = frozenset({
    "ix_sess",
    "dir_mode",
    "loss_cd",
    "adv_cut",
    "exit_mode",
    "sl_m",
    "tp_m",
    "max_hold",
    "atr_max",
    "roll_flat",
})


def _make_wave7_m15_bars(
    n_bars: int = 5760,
    *,
    symbol: str = "SPXUSD",
    start_utc: str = "2025-01-06T00:00:00Z",
    seed: int = 70,
) -> pd.DataFrame:
    """
    Deterministic multi-week M15 OHLC bars (~60 days) with multi-regime volatility
    pockets, trend waves, weekly breakouts, Asian swings, and liquidity sweeps.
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

    vol_env = 0.25 + 1.65 * (0.5 - 0.5 * np.cos(2.0 * np.pi * t / 768.0))
    wave = base_px * 0.014 * vol_env * (
        0.55 * np.sin(2.0 * np.pi * t / 210.0)
        + 0.45 * (np.cos(2.0 * np.pi * t / 57.0) ** 3)
    )
    rw = np.cumsum(rng.normal(0.0, base_px * 0.0005, size=n_bars))
    close = np.maximum(base_px + wave + rw, base_px * 0.25)

    open_px = np.empty(n_bars, dtype=np.float64)
    open_px[0] = close[0]
    open_px[1:] = close[:-1] + rng.normal(0.0, ps * 1.5, size=n_bars - 1)

    wick = np.abs(rng.normal(0.0, base_px * 0.0013, size=n_bars)) + 2.0 * ps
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
    tf_min: int = 180,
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
def test_wave7_exports_wiring_guardrails_and_zero_circular_imports() -> None:
    assert w7.WAVE7_SPECIALIST_FAMILIES == (
        "IX_33", "IX_34", "IX_35", "IX_36", "IX_37", "IX_38"
    )
    assert set(w7.WAVE7_FAMILY_NAMES.keys()) == set(w7.WAVE7_SPECIALIST_FAMILIES)
    for fam in w7.WAVE7_SPECIALIST_FAMILIES:
        assert isinstance(w7.WAVE7_FAMILY_NAMES[fam], str)
        assert len(w7.WAVE7_FAMILY_NAMES[fam]) > 0
        assert ism.INDEX_FAMILY_NAMES[fam] == w7.WAVE7_FAMILY_NAMES[fam]
        assert ism._is_supported_component_family(fam)

    assert ism.INDEX_WAVE7_FAMILIES == w7.WAVE7_SPECIALIST_FAMILIES
    assert len(ism.INDEX_SPECIALIST_FAMILIES) >= 38
    assert set(w7.WAVE7_SPECIALIST_FAMILIES) <= set(ism.INDEX_SPECIALIST_FAMILIES)
    assert ism.INDEX_SPECIALIST_FAMILIES[:38] == tuple(f"IX_{i:02d}" for i in range(1, 39))
    assert "ix_wave7_adaptive_33_38" in ism.VALID_INDEX_MODES
    assert ism.DEFAULT_MODE_TIMEFRAMES["ix_wave7_adaptive_33_38"] == (60, 120, 180, 240)

    # Both import orders must succeed cleanly in isolated processes
    for stmt in (
        "import ta_edge_sop.four_frontiers.index_wave7_families as w7; import ta_edge_sop.four_frontiers.index_specialist_miner as ism",
        "import ta_edge_sop.four_frontiers.index_specialist_miner as ism; import ta_edge_sop.four_frontiers.index_wave7_families as w7",
    ):
        proc = subprocess.run(
            [sys.executable, "-c", stmt],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"Import order failed ({stmt}): {proc.stderr}"

    with pytest.raises(ValueError):
        w7.build_wave7_family_grid("IX_99", symbol="SPXUSD")
    with pytest.raises(ValueError):
        w7.precompute_wave7_indicators("IX_32", {"symbol": "SPXUSD", "n": 0})
    with pytest.raises(ValueError):
        w7.compute_wave7_raw_entries("IX_26", {"symbol": "SPXUSD", "n": 0}, {}, 8.0)
    with pytest.raises(ValueError):
        w7.build_wave7_family_grid("IX_33", symbol="SPXUSD", dir_modes=("invalid_dm",))

    for bad_sym in ("USDJPY", "USATECHIDXUSD", "NSXUSD", "EURUSD"):
        with pytest.raises(ValueError):
            w7.build_wave7_family_grid("IX_33", symbol=bad_sym)
        with pytest.raises(ValueError):
            w7.precompute_wave7_indicators("IX_33", {"symbol": bad_sym, "n": 0})
        with pytest.raises(ValueError):
            w7.compute_wave7_raw_entries("IX_33", {"symbol": bad_sym, "n": 0}, {}, 8.0)

    # Empty n=0 context degrades gracefully
    for fam in w7.WAVE7_SPECIALIST_FAMILIES:
        empty_ind = w7.precompute_wave7_indicators(fam, {"symbol": "SPXUSD", "n": 0, "tf": 180})
        assert int(empty_ind["n"]) == 0
        es, el, exs, cnt = w7.compute_wave7_raw_entries(
            fam, empty_ind, {"dir_mode": "both"}, max_spread=8.0
        )
        assert len(es) == 0 and len(el) == 0 and len(exs) == 0 and cnt == 0

    # Minimal array-only context (omitting DataFrame `bars`) also succeeds
    n_min = 120
    c_arr = 4800.0 + np.cumsum(np.sin(np.arange(n_min) * 0.25) * 4.0)
    min_ctx = {
        "symbol": "SPXUSD",
        "tf": 180,
        "o": c_arr - 1.0,
        "h": c_arr + 3.0,
        "l": c_arr - 3.0,
        "c": c_arr,
    }
    for fam in w7.WAVE7_SPECIALIST_FAMILIES:
        ind_m = w7.precompute_wave7_indicators(fam, min_ctx)
        assert int(ind_m["n"]) == n_min
        es_m, el_m, exs_m, cnt_m = w7.compute_wave7_raw_entries(
            fam, ind_m, w7.build_wave7_family_grid(fam, "SPXUSD")[0], max_spread=8.0
        )
        assert es_m.shape == (n_min,) and cnt_m == int(np.count_nonzero(es_m))
        assert el_m.shape == (n_min,) and exs_m.shape == (n_min,)


# ==============================================================================
# 2. Grid Validity (<= 3 Structural Params), Signal Shapes & Exit Parity
# ==============================================================================
@pytest.mark.parametrize("symbol", ism.INDEX_4_SYMBOLS)
def test_wave7_grids_low_dof_signals_and_exit_parity(symbol: str) -> None:
    bars_m15 = _make_wave7_m15_bars(n_bars=5760, symbol=symbol, seed=107)
    tf_min = {"SPXUSD": 120, "UKXGBP": 180, "FRXEUR": 240, "HKXHKD": 60}[symbol]
    ctx = _build_htf_ctx(bars_m15, symbol=symbol, tf_min=tf_min)
    spec = ism.get_index_asset_spec(symbol)
    max_sp = float(spec["max_spread"])
    max_sl_p = float(spec["max_sl_pips"])
    comm_p, slip_p, _ = ism.get_asset_friction(symbol)
    n = int(ctx["n"])
    valid_windows = set(ism.INDEX_SESSION_ANCHORS[symbol]["windows"].keys())

    for fam in w7.WAVE7_SPECIALIST_FAMILIES:
        grid = w7.build_wave7_family_grid(fam, symbol=symbol)
        assert 48 <= len(grid) <= 180, f"{fam} {symbol} grid len={len(grid)} out of bounds"
        assert {p["loss_cd"] for p in grid} == {0, 3, 5}
        assert {p["adv_cut"] for p in grid} == {0.0, 0.75}
        assert {p["roll_flat"] for p in grid} <= {-1, 0}
        assert len({p["exit_mode"] for p in grid}) == 3

        if fam == "IX_35":
            assert {p["dir_mode"] for p in grid} == {"both", "long_only"}
        else:
            assert {p["dir_mode"] for p in grid} == {"both", "long_only", "short_only"}

        if fam == "IX_38":
            assert all(float(p["sl_m"]) >= 1.8 and float(p["tp_m"]) >= 4.2 for p in grid)

        for p in grid:
            assert STANDARD_CONTROL_KEYS <= set(p.keys())
            structural_keys = set(p.keys()) - STANDARD_CONTROL_KEYS
            assert 1 <= len(structural_keys) <= 3, (
                f"{fam} exceeded <= 3 structural params: {structural_keys}"
            )
            assert p["ix_sess"] in valid_windows
            assert float(p["sl_m"]) > 0.0 and float(p["tp_m"]) > float(p["sl_m"])
            assert int(p["max_hold"]) >= 15
            json.dumps(p)

        ind = ism.precompute_index_indicators(fam, ctx)
        assert int(ind["n"]) == n

        total_fam_entries = 0
        for gi, params in enumerate(grid):
            es, el, exs, cnt = ism.compute_index_raw_entries(fam, ind, params, max_sp)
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

            if fam == "IX_33" and cnt > 0:
                sess_m = ism.index_session_mask(ind["o_hr"], symbol, params["ix_sess"], tf_min)
                assert np.all(sess_m[es != 0])
                assert np.all(ind["ix33_close_mask"][es != 0])
                assert np.all(ind["is_cash"][es != 0])
            if fam == "IX_37" and cnt > 0:
                sess_m = ism.index_session_mask(ind["o_hr"], symbol, params["ix_sess"], tf_min)
                assert np.all(sess_m[es != 0])
                assert np.all(ind["ix37_asia_ok"][es != 0])

        assert total_fam_entries > 0, f"{fam} emitted 0 entries on {symbol} M{tf_min}"

        # Parity check with build_dynamic_exit_signals_v3 and _sim_segment_bars_with_sl
        p0 = dict(grid[0])
        es0, el0, exs0, _ = w7.compute_wave7_raw_entries(fam, ind, p0, max_spread=max_sp)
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


# ==============================================================================
# 3. Prefix-Truncation Zero-Lookahead & Future Poison Causality (`IX_33..IX_38`)
# ==============================================================================
@pytest.mark.parametrize("tf_min", (60, 180, 240))
@pytest.mark.parametrize("family", w7.WAVE7_SPECIALIST_FAMILIES)
def test_wave7_strict_prefix_invariance_and_future_poison(family: str, tf_min: int) -> None:
    bars_full = _make_wave7_m15_bars(n_bars=5760, symbol="SPXUSD", seed=87)
    ctx_full = _build_htf_ctx(bars_full, symbol="SPXUSD", tf_min=tf_min)
    ind_full = w7.precompute_wave7_indicators(family, ctx_full)
    grid = w7.build_wave7_family_grid(family, symbol="SPXUSD")
    max_sp = float(ism.get_index_asset_spec("SPXUSD")["max_spread"])

    sample_params: List[Dict[str, Any]] = [
        dict(grid[0]),
        dict(grid[len(grid) // 3]),
        dict(grid[(2 * len(grid)) // 3]),
        dict(grid[-1]),
    ]
    full_outputs = [
        w7.compute_wave7_raw_entries(family, ind_full, p, max_spread=max_sp)
        for p in sample_params
    ]

    n_full = int(ctx_full["n"])
    m15_per_htf = tf_min // 15

    for m15_cut in (1440, 2400, 3600, 4800):
        bars_cut = bars_full.iloc[:m15_cut].copy()
        ctx_cut = _build_htf_ctx(bars_cut, symbol="SPXUSD", tf_min=tf_min)
        n_cut = int(ctx_cut["n"])
        ind_cut = w7.precompute_wave7_indicators(family, ctx_cut)

        for key, arr_full in ind_full.items():
            if isinstance(arr_full, np.ndarray) and arr_full.shape == (n_full,):
                np.testing.assert_array_equal(
                    ind_cut[key],
                    arr_full[:n_cut],
                    err_msg=f"Indicator lookahead leak in {family} M{tf_min} key={key} at n_cut={n_cut}",
                )

        for p_idx, p in enumerate(sample_params):
            es_c, el_c, exs_c, cnt_c = w7.compute_wave7_raw_entries(
                family, ind_cut, p, max_spread=max_sp
            )
            es_f, el_f, exs_f, _ = full_outputs[p_idx]
            np.testing.assert_array_equal(es_c, es_f[:n_cut])
            np.testing.assert_array_equal(el_c, el_f[:n_cut])
            np.testing.assert_array_equal(exs_c, exs_f[:n_cut])
            assert cnt_c == int(np.count_nonzero(es_c))

        odd_cut = max(10, n_cut - 7)
        ctx_s = _slice_ctx(ctx_full, odd_cut)
        ind_s = w7.precompute_wave7_indicators(family, ctx_s)
        for p_idx, p in enumerate(sample_params):
            es_s, el_s, exs_s, _ = w7.compute_wave7_raw_entries(
                family, ind_s, p, max_spread=max_sp
            )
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
    ind_poison = w7.precompute_wave7_indicators(family, ctx_poison)
    for key, arr_full in ind_full.items():
        if isinstance(arr_full, np.ndarray) and arr_full.shape == (n_full,):
            np.testing.assert_array_equal(
                ind_poison[key][:cut_htf],
                arr_full[:cut_htf],
                err_msg=f"Future poison leak in {family} M{tf_min} key={key}",
            )
    for p_idx, p in enumerate(sample_params):
        es_p, el_p, exs_p, _ = w7.compute_wave7_raw_entries(
            family, ind_poison, p, max_spread=max_sp
        )
        es_f, el_f, exs_f, _ = full_outputs[p_idx]
        np.testing.assert_array_equal(es_p[:cut_htf], es_f[:cut_htf])
        np.testing.assert_array_equal(el_p[:cut_htf], el_f[:cut_htf])
        np.testing.assert_array_equal(exs_p[:cut_htf], exs_f[:cut_htf])


# ==============================================================================
# 4. Family-Specific Adversarial Causality & Domain Guarantees
# ==============================================================================
def test_ix36_zero_current_week_future_range_leak() -> None:
    # Build 21 days of M180 bars (168 bars starting Monday 2025-01-06).
    # _resolve_causal_day_week_ids merges Sunday (open_dow == 6) into Monday's week:
    # Week 1 = bars 0..47 (Mon-Sat), Week 2 = bars 48..103 (Sun-Sat), Week 3 = bars 104..167.
    n = 168
    ts_open = pd.date_range("2025-01-06T00:00:00Z", periods=n, freq="180min", tz="UTC")
    close_dt = ts_open + pd.Timedelta(minutes=180)
    close_ms = close_dt.as_unit("ms").asi8.astype(np.int64)
    o = np.full(n, 4800.0, dtype=np.float64)
    h = np.full(n, 4820.0, dtype=np.float64)
    l = np.full(n, 4780.0, dtype=np.float64)
    c = np.full(n, 4805.0, dtype=np.float64)

    # Week 1 (bars 0..47) has distinct range [4750, 4860]
    h[:48] = 4860.0
    l[:48] = 4750.0
    # Week 2 (bars 48..103) starts normal, then explodes in the FINAL bars (85..103)
    h_mut = h.copy()
    l_mut = l.copy()
    h_mut[85:104] = 5400.0
    l_mut[85:104] = 4200.0

    ctx_base = {
        "symbol": "SPXUSD",
        "tf": 180,
        "o": o,
        "h": h,
        "l": l,
        "c": c,
        "cm": close_ms,
    }
    ctx_mut = {**ctx_base, "h": h_mut, "l": l_mut}
    ind_base = w7.precompute_wave7_indicators("IX_36", ctx_base)
    ind_mut = w7.precompute_wave7_indicators("IX_36", ctx_mut)

    # Week 1 must have prev_wk_valid == False
    assert not bool(np.any(ind_base["ix36_prev_wk_valid"][:48]))
    # Week 2 early bars (48..84) must match Week 1 [4750, 4860] and remain 100% invariant to late Week 2 spikes!
    assert bool(np.all(ind_base["ix36_prev_wk_valid"][48:104]))
    assert np.all(ind_base["ix36_prev_wk_h"][48:104] == pytest.approx(4860.0))
    assert np.all(ind_base["ix36_prev_wk_l"][48:104] == pytest.approx(4750.0))
    for k in (
        "ix36_prev_wk_h",
        "ix36_prev_wk_l",
        "ix36_prev_wk_c",
        "ix36_prev_wk_rng",
        "ix36_prev_wk_valid",
        "ix36_wk_open",
    ):
        np.testing.assert_array_equal(ind_mut[k][:85], ind_base[k][:85])

    # Week 3 (bars 104..159) latches completed Week 2 range [4200, 5400] ONLY after Week 2 finishes
    assert np.all(ind_mut["ix36_prev_wk_h"][104:160] == pytest.approx(5400.0))
    assert np.all(ind_mut["ix36_prev_wk_l"][104:160] == pytest.approx(4200.0))


def test_ix37_asian_box_never_leaks_and_freezes_before_eu_us_cash() -> None:
    # 5 days of M60 bars (120 bars) on SPXUSD and HKXHKD
    n = 120
    ts_open = pd.date_range("2025-01-06T00:00:00Z", periods=n, freq="60min", tz="UTC")
    close_dt = ts_open + pd.Timedelta(minutes=60)
    close_ms = close_dt.as_unit("ms").asi8.astype(np.int64)
    o_hr = ts_open.hour.to_numpy(dtype=np.int32)
    o = np.full(n, 4800.0, dtype=np.float64)
    h = np.where((o_hr >= 0) & (o_hr < 7), 4830.0, 4810.0)
    l = np.where((o_hr >= 0) & (o_hr < 7), 4770.0, 4790.0)
    c = np.full(n, 4800.0, dtype=np.float64)

    ctx_spx = {
        "symbol": "SPXUSD",
        "tf": 60,
        "o": o,
        "h": h,
        "l": l,
        "c": c,
        "cm": close_ms,
        "o_hr": o_hr.astype(np.int8),
        "c_hr": close_dt.hour.to_numpy(dtype=np.int8),
        "c_dow": close_dt.dayofweek.to_numpy(dtype=np.int8),
    }
    ind_spx = w7.precompute_wave7_indicators("IX_37", ctx_spx)

    # During [0, 7) UTC Asian build window, ix37_asia_ok must stay False
    asia_mask = o_hr < 7
    assert not bool(np.any(ind_spx["ix37_asia_ok"][asia_mask]))
    # After 07:00 UTC, Asian box freezes at [4770, 4830] with midpoint 4800.0
    post_asia = o_hr >= 7
    assert bool(np.all(ind_spx["ix37_asia_ok"][post_asia]))
    assert np.all(ind_spx["ix37_asia_mid"][post_asia] == pytest.approx(4800.0))

    # Mutate US afternoon hours (o_hr >= 15) violently -> earlier EU/US cash hours (7..14) must be unchanged!
    h_mut = h.copy()
    l_mut = l.copy()
    us_late = o_hr >= 15
    h_mut[us_late] = 5300.0
    l_mut[us_late] = 4300.0
    ind_mut = w7.precompute_wave7_indicators("IX_37", {**ctx_spx, "h": h_mut, "l": l_mut})
    early_mask = o_hr < 15
    for k in ("ix37_asia_h", "ix37_asia_l", "ix37_asia_mid", "ix37_asia_ok"):
        np.testing.assert_array_equal(ind_mut[k][early_mask], ind_spx[k][early_mask])

    # HKXHKD freezes morning [0, 4) Asian box for cash_pm (5..9) & later hours
    ind_hk = w7.precompute_wave7_indicators("IX_37", {**ctx_spx, "symbol": "HKXHKD"})
    assert not bool(np.any(ind_hk["ix37_asia_ok"][o_hr < 4]))
    assert bool(np.all(ind_hk["ix37_asia_ok"][o_hr >= 5]))


def test_ix38_asymmetric_sweep_reclaim_long_vs_breakdown_short() -> None:
    bars_m15 = _make_wave7_m15_bars(n_bars=5760, symbol="SPXUSD", seed=38)
    ctx = _build_htf_ctx(bars_m15, symbol="SPXUSD", tf_min=180)
    ind = w7.precompute_wave7_indicators("IX_38", ctx)
    p_both = {
        "ref_kind": "swing_fractal",
        "sweep_atr": 0.05,
        "htf_flt": "guard",
        "ix_sess": "all",
        "dir_mode": "both",
        "sl_m": 1.8,
        "atr_max": 2.10,
    }
    es_both, _, _, cnt_both = w7.compute_wave7_raw_entries("IX_38", ind, p_both, max_spread=8.0)
    assert cnt_both > 0
    if np.any(es_both == 1):
        assert np.all(ind["c"][es_both == 1] > ind["ix38_sw_l"][es_both == 1])
    if np.any(es_both == -1):
        assert np.all(ind["c"][es_both == -1] < ind["ix38_sw_l"][es_both == -1])
        assert np.all(ind["h4_bear"][es_both == -1])

    p_short = {**p_both, "dir_mode": "short_only"}
    es_s, _, _, _ = w7.compute_wave7_raw_entries("IX_38", ind, p_short, max_spread=8.0)
    assert int(np.count_nonzero(es_s == 1)) == 0
    np.testing.assert_array_equal(es_s == -1, es_both == -1)


# ==============================================================================
# 5. Standalone Render, Gate-0 Verification (IX_33..IX_38), Composite & CLI
# ==============================================================================
def test_wave7_standalone_render_gate0_composite_and_cli(tmp_path: Path) -> None:
    sym_tf_cases = (
        ("SPXUSD", "IX_33", 120),
        ("UKXGBP", "IX_34", 120),
        ("SPXUSD", "IX_35", 120),
        ("FRXEUR", "IX_36", 180),
        ("SPXUSD", "IX_37", 120),
        ("HKXHKD", "IX_38", 120),
    )
    for sym, fam, tf_min in sym_tf_cases:
        grid = ism.build_index_family_grid(fam, symbol=sym)
        assert len(grid) > 0
        picked = next(
            (
                dict(p)
                for p in grid
                if p.get("htf_flt", "guard") == "guard"
                and p.get("ix_sess") in ("cash_pm", "cash_full", "all")
            ),
            dict(grid[0]),
        )
        cand = {
            "candidate_id": f"{sym}_{fam}_M{tf_min}_GATE0",
            "symbol": sym,
            "family": fam,
            "tf": tf_min,
            "params": picked,
        }
        code = ism.render_index_standalone_strategy(cand)
        ast.parse(code)
        out_py = tmp_path / f"{cand['candidate_id']}.py"
        out_py.write_text(code, encoding="utf-8")
        py_compile.compile(str(out_py), doraise=True)

        res = ism.verify_index_strategy(code, sym)
        assert res["ok"] is True, f"Gate-0 failed for {sym} {fam}: {res}"
        assert res["violations"] == 0, f"Gate-0 violations for {sym} {fam}: {res}"
        assert res["emitted_signals"] > 0, f"Gate-0 emitted 0 signals for {sym} {fam}: {res}"

    # Mixed 4X composite incorporating Wave 7 families passes Gate-0
    comps_4x = [
        {
            "candidate_id": f"SPXUSD_{fam}_M120_0000",
            "symbol": "SPXUSD",
            "family": fam,
            "tf": 120,
            "params": dict(ism.build_index_family_grid(fam, symbol="SPXUSD")[0]),
        }
        for fam in ("IX_33", "IX_34", "IX_36", "IX_38")
    ]
    comp_code = ism.render_index_composite_strategy({
        "candidate_id": "SPXUSD_IXSC_TR_4X_W7_MIXED",
        "symbol": "SPXUSD",
        "family": "IX_COMP_TR",
        "tf": 15,
        "components": comps_4x,
        "comp_meta": {"enable_trail": True, "loss_cd": 3, "adv_cut": 0.75, "dir_mode": "both"},
    })
    ast.parse(comp_code)
    comp_py = tmp_path / "SPXUSD_IXSC_TR_4X_W7_MIXED.py"
    comp_py.write_text(comp_code, encoding="utf-8")
    py_compile.compile(str(comp_py), doraise=True)
    comp_res = ism.verify_index_strategy(comp_code, "SPXUSD")
    assert comp_res["ok"] is True, f"Mixed 4X Wave 7 composite Gate-0 failed: {comp_res}"
    assert comp_res["violations"] == 0

    # CLI --help includes ix_wave7_adaptive_33_38
    proc = subprocess.run(
        [sys.executable, "-m", "ta_edge_sop.four_frontiers.index_specialist_miner", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "ix_wave7_adaptive_33_38" in proc.stdout


def test_wave7_miner_mode_dispatch_and_existing_overlap(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bars_a = _make_wave7_m15_bars(n_bars=1920, symbol="SPXUSD", start_utc="2023-01-02T00:00:00Z", seed=201)
    bars_b = _make_wave7_m15_bars(n_bars=1920, symbol="SPXUSD", start_utc="2024-06-03T00:00:00Z", seed=202)
    segs_m120 = [
        _build_multiasset_segment_context(bars_a, "SPXUSD", tf_min=120, seg_id=0, era_id=0, seg_years=0.4, base_tf=15),
        _build_multiasset_segment_context(bars_a, "SPXUSD", tf_min=120, seg_id=1, era_id=0, seg_years=0.4, base_tf=15),
        _build_multiasset_segment_context(bars_b, "SPXUSD", tf_min=120, seg_id=2, era_id=1, seg_years=0.4, base_tf=15),
        _build_multiasset_segment_context(bars_b, "SPXUSD", tf_min=120, seg_id=3, era_id=1, seg_years=0.4, base_tf=15),
    ]
    segs_m15 = [
        _build_multiasset_segment_context(bars_a, "SPXUSD", tf_min=15, seg_id=0, era_id=0, seg_years=0.4, base_tf=15),
        _build_multiasset_segment_context(bars_b, "SPXUSD", tf_min=15, seg_id=2, era_id=1, seg_years=0.4, base_tf=15),
    ]

    # Seed an existing Wave 7 standalone strategy in strat_dir to test load_existing_strat_dir_disc_ts
    strat_dir = tmp_path / "strategies"
    sym_dir = strat_dir / "SPXUSD"
    sym_dir.mkdir(parents=True, exist_ok=True)
    seed_code = ism.render_index_standalone_strategy({
        "candidate_id": "SPXUSD_IX_34_M120_SEED",
        "symbol": "SPXUSD",
        "family": "IX_34",
        "tf": 120,
        "params": dict(ism.build_index_family_grid("IX_34", symbol="SPXUSD")[0]),
    })
    (sym_dir / "SPXUSD_IX_34_M120_SEED.py").write_text(seed_code, encoding="utf-8")

    fake_split = {
        "symbol": "SPXUSD",
        "eras": [{"era_key": "era_2015_2019"}, {"era_key": "era_2021_2026"}],
    }
    monkeypatch.setattr(ism, "load_dual_era_split", lambda sym, root: fake_split)
    monkeypatch.setattr(ism, "build_discovery_m15_cache", lambda sp, pip_size, mode, cache_pq, workers: cache_pq)
    monkeypatch.setattr(
        ism,
        "load_macro_tf_segments",
        lambda sym, pq, sp, tf_min, mode="macro28": segs_m15 if int(tf_min) == 15 else segs_m120,
    )

    out_dir = tmp_path / "out_w7"
    rep = ism.run_index_specialist_miner(
        symbol="SPXUSD",
        mode="ix_wave7_adaptive_33_38",
        input_root=tmp_path,
        out_dir=out_dir,
        strat_dir=strat_dir,
        timeframes=(120,),
        workers=1,
        skip_holdout=True,
    )
    assert rep["symbol"] == "SPXUSD"
    assert rep["mode"] == "ix_wave7_adaptive_33_38"
    assert rep["timeframes"] == [120]
    assert rep["tested_configs"] == sum(
        len(ism.build_index_family_grid(f, symbol="SPXUSD")) for f in ism.INDEX_WAVE7_FAMILIES
    )
    assert (out_dir / "spxusd_ix_wave7_adaptive_33_38_report.json").is_file()
    assert (out_dir / "spxusd_ix_wave7_adaptive_33_38_disc_components.json").is_file()


def test_wave7_source_ast_has_zero_future_shifts_or_bfill() -> None:
    src_path = (
        Path(__file__).resolve().parent.parent
        / "ta_edge_sop"
        / "four_frontiers"
        / "index_wave7_families.py"
    )
    src = src_path.read_text(encoding="utf-8")
    tree = ast.parse(src)
    assert "bfill" not in src
    assert "np.roll" not in src
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn = node.func
            name = fn.attr if isinstance(fn, ast.Attribute) else (fn.id if isinstance(fn, ast.Name) else "")
            if name in ("shift", "shift_past"):
                for arg in node.args[1:]:
                    if isinstance(arg, ast.UnaryOp) and isinstance(arg.op, ast.USub):
                        raise AssertionError("Negative shift detected in index_wave7_families.py")
            for kw in node.keywords:
                if kw.arg == "center" and isinstance(kw.value, ast.Constant) and kw.value.value is True:
                    raise AssertionError("center=True detected in index_wave7_families.py")
