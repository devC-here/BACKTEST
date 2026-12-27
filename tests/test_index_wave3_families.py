from __future__ import annotations

import ast
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import pytest

import ta_edge_sop.four_frontiers.index_specialist_miner as ism
import ta_edge_sop.four_frontiers.index_wave3_families as w3
from ta_edge_sop.four_frontiers.plan3_multiasset_miner import _build_multiasset_segment_context
from ta_edge_sop.intraday_families_10yr import _exit_flags_from_mode
from ta_edge_sop.ta_core import build_dynamic_exit_signals_v3


def _make_wave3_m15_bars(
    n_bars: int = 3840,
    *,
    symbol: str = "SPXUSD",
    start_utc: str = "2024-01-22T00:00:00Z",
    seed: int = 42,
) -> pd.DataFrame:
    """
    Deterministic multi-week M15 bars containing squeezes, trend drives, overnight
    cash gaps, Monday washouts, and month boundaries (`2024-01-22` -> `2024-03-01+`).
    """
    ism.validate_index_symbol(symbol)
    spec = ism.get_index_asset_spec(symbol)
    ps = float(spec["pip_size"])
    base_px = {"SPXUSD": 4800.0, "UKXGBP": 7700.0, "FRXEUR": 7600.0, "HKXHKD": 17500.0}[symbol]

    rng = np.random.default_rng(seed)
    ts_open = pd.date_range(start_utc, periods=n_bars, freq="15min", tz="UTC")
    t = np.arange(n_bars, dtype=np.float64)

    # Combine low-vol compression windows with volatile directional swings
    env = 0.002 + 0.006 * (np.sin(2.0 * np.pi * t / 384.0) ** 2)
    osc = base_px * env * (
        0.60 * np.sin(2.0 * np.pi * t / 56.0)
        + 0.40 * np.cos(2.0 * np.pi * t / 21.0)
    )
    drift = np.cumsum(rng.normal(0.0, base_px * 0.0007, size=n_bars))

    # Inject synthetic Monday washouts & overnight cash-open gaps for deterministic coverage
    dow_open = ts_open.dayofweek.to_numpy()
    hr_open = ts_open.hour.to_numpy()
    mon_wash = np.where((dow_open == 0) & (hr_open >= 8) & (hr_open <= 18), -base_px * 0.008, 0.0)
    close = np.maximum(base_px + osc + drift + mon_wash, base_px * 0.25)

    open_px = np.empty(n_bars, dtype=np.float64)
    open_px[0] = close[0]
    open_px[1:] = close[:-1] + rng.normal(0.0, ps * 2.5, size=n_bars - 1)

    wick = np.abs(rng.normal(0.0, base_px * 0.0014, size=n_bars)) + 4.0 * ps
    high = np.maximum(open_px, close) + wick
    low = np.minimum(open_px, close) - wick

    spread_val = max(float(spec["spread_floor_pips"]), min(float(spec["max_spread"]) * 0.35, 3.0))
    spread_pips = np.full(n_bars, spread_val, dtype=np.float64)
    vol = rng.integers(50, 400, size=n_bars).astype(np.float64)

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


def test_wave3_plugin_exports_and_guardrails() -> None:
    assert w3.WAVE3_SPECIALIST_FAMILIES == ("IX_11", "IX_12", "IX_13", "IX_14", "IX_15")
    assert w3.WAVE3_HTF_PROVEN_FAMILIES == (
        "CX_01", "CX_02", "CX_03", "QX_01", "QX_02",
        "OX_01", "OX_02", "HX_01", "HX_02", "HX_03",
    )
    assert w3.WAVE3_HTF_STRUCT_FAMILIES == (
        "SW_01", "SW_03", "SW_04", "SE_01", "SE_02",
        "MX_01", "MX_02", "AX_01", "RX_01", "VX_02",
    )
    all_expected = (
        w3.WAVE3_SPECIALIST_FAMILIES
        + w3.WAVE3_HTF_PROVEN_FAMILIES
        + w3.WAVE3_HTF_STRUCT_FAMILIES
    )
    for fam in all_expected:
        assert fam in w3.WAVE3_FAMILY_NAMES
        assert isinstance(w3.WAVE3_FAMILY_NAMES[fam], str) and len(w3.WAVE3_FAMILY_NAMES[fam]) > 0

    for bad_sym in ("USDJPY", "USATECHIDXUSD", "NSXUSD", "EURUSD"):
        with pytest.raises(ValueError):
            w3.build_wave3_family_grid("IX_11", symbol=bad_sym)

    with pytest.raises(ValueError):
        w3.build_wave3_family_grid("IX_99", symbol="SPXUSD")
    with pytest.raises(ValueError):
        w3.build_wave3_family_grid("IX_11", symbol="SPXUSD", dir_modes=("bad_mode",))
    with pytest.raises(ValueError):
        w3.precompute_wave3_indicators("IX_99", {"symbol": "SPXUSD", "n": 0, "o": [], "h": [], "l": [], "c": []})


def test_wave3_grids_bounded_and_complete_for_all_25_families() -> None:
    all_fams = (
        w3.WAVE3_SPECIALIST_FAMILIES
        + w3.WAVE3_HTF_PROVEN_FAMILIES
        + w3.WAVE3_HTF_STRUCT_FAMILIES
    )
    for sym in ism.INDEX_4_SYMBOLS:
        valid_windows = set(ism.INDEX_SESSION_ANCHORS[sym]["windows"].keys())
        for fam in all_fams:
            grid = w3.build_wave3_family_grid(fam, symbol=sym)
            assert 120 <= len(grid) <= 260, f"{fam} {sym} grid size {len(grid)} outside [120, 260]"
            assert {p["dir_mode"] for p in grid} == {"both", "long_only", "short_only"}
            assert {p["loss_cd"] for p in grid} >= {0, 3, 5}
            assert {p["adv_cut"] for p in grid} >= {0.0, 0.75}
            assert {p["roll_flat"] for p in grid} <= {-1, 0}
            for p in grid:
                assert p["ix_sess"] in valid_windows
                assert float(p["sl_m"]) > 0.0
                assert float(p["tp_m"]) > 0.0
                assert int(p["max_hold"]) >= 10
                assert str(p["exit_mode"]) in (
                    "ind_exit", "be_ratchet", "chandelier_15", "chandelier_22", "tp_time", "ratchet_stale"
                )

    # dir_modes override filters cleanly
    lo_grid = w3.build_wave3_family_grid("IX_11", symbol="SPXUSD", dir_modes=("long_only",))
    assert len(lo_grid) > 0 and all(p["dir_mode"] == "long_only" for p in lo_grid)
    htf_so = w3.build_wave3_family_grid("CX_01", symbol="UKXGBP", dir_modes=("short_only",))
    assert len(htf_so) > 0 and all(p["dir_mode"] == "short_only" for p in htf_so)


@pytest.mark.parametrize("symbol", ism.INDEX_4_SYMBOLS)
def test_wave3_specialist_and_htf_families_emit_valid_signals_across_4_indices(symbol: str) -> None:
    bars_m15 = _make_wave3_m15_bars(n_bars=3200, symbol=symbol, seed=17)
    ctx_h1 = _build_multiasset_segment_context(
        bars_m15, symbol, tf_min=60, seg_id=0, era_id=0, seg_years=0.15, base_tf=15
    )
    max_sp = float(ism.get_index_asset_spec(symbol)["max_spread"])

    for fam in (
        w3.WAVE3_SPECIALIST_FAMILIES
        + w3.WAVE3_HTF_PROVEN_FAMILIES
        + w3.WAVE3_HTF_STRUCT_FAMILIES
    ):
        grid = w3.build_wave3_family_grid(fam, symbol=symbol)
        ind = w3.precompute_wave3_indicators(fam, ctx_h1)
        assert int(ind["n"]) == int(ctx_h1["n"])

        # Validate representative configs across grid including long_only and short_only
        sample_idxs = sorted({0, len(grid) // 3, (2 * len(grid)) // 3, len(grid) - 1})
        for gi in sample_idxs:
            params = dict(grid[gi])
            es, el, exs, cnt = w3.compute_wave3_raw_entries(fam, ind, params, max_sp)
            assert es.shape == (ctx_h1["n"],) and es.dtype == np.int8
            assert el.shape == (ctx_h1["n"],) and el.dtype == np.uint8
            assert exs.shape == (ctx_h1["n"],) and exs.dtype == np.uint8
            assert set(np.unique(es).tolist()) <= {-1, 0, 1}
            assert set(np.unique(el).tolist()) <= {0, 1}
            assert set(np.unique(exs).tolist()) <= {0, 1}
            assert cnt == int(np.count_nonzero(es))

            dm = params["dir_mode"]
            if dm == "long_only":
                assert int(np.count_nonzero(es == -1)) == 0
            elif dm == "short_only":
                assert int(np.count_nonzero(es == 1)) == 0

        # Verify HKXHKD lunch hour (04:00 UTC) never triggers on cash presets for IX_11..IX_15
        if symbol == "HKXHKD" and fam in w3.WAVE3_SPECIALIST_FAMILIES:
            lunch_mask = ind["o_hr"] == 4
            assert np.any(lunch_mask)
            for p in grid:
                if p["ix_sess"] != "all":
                    es, _, _, _ = w3.compute_wave3_raw_entries(fam, ind, p, max_sp)
                    assert int(np.count_nonzero(es[lunch_mask])) == 0


@pytest.mark.parametrize("symbol", ("SPXUSD", "HKXHKD"))
@pytest.mark.parametrize("fam", w3.WAVE3_SPECIALIST_FAMILIES)
def test_ix11_to_ix15_strict_prefix_invariance_and_future_poison(symbol: str, fam: str) -> None:
    bars_m15 = _make_wave3_m15_bars(n_bars=3200, symbol=symbol, seed=31)
    ctx_full = _build_multiasset_segment_context(
        bars_m15, symbol, tf_min=60, seg_id=0, era_id=0, seg_years=0.15, base_tf=15
    )
    max_sp = float(ism.get_index_asset_spec(symbol)["max_spread"])
    grid = w3.build_wave3_family_grid(fam, symbol=symbol)
    ind_full = w3.precompute_wave3_indicators(fam, ctx_full)

    # Check representative entry variations across the grid
    test_params: List[Dict[str, Any]] = [
        dict(grid[0]),
        dict(grid[len(grid) // 2]),
        dict(grid[-1]),
    ]
    full_outputs = [w3.compute_wave3_raw_entries(fam, ind_full, p, max_sp) for p in test_params]

    n_full = int(ctx_full["n"])
    cuts = [c for c in (96, 211, 417, 643) if c < n_full]
    for n_cut in cuts:
        ctx_cut = _slice_ctx(ctx_full, n_cut)
        ind_cut = w3.precompute_wave3_indicators(fam, ctx_cut)

        for key, val_full in ind_full.items():
            if isinstance(val_full, np.ndarray) and val_full.shape == (n_full,):
                assert key in ind_cut, f"Missing indicator key {key} on cut={n_cut}"
                np.testing.assert_array_equal(
                    ind_cut[key],
                    val_full[:n_cut],
                    err_msg=f"Lookahead leak in {fam} {symbol} indicator {key} at cut={n_cut}",
                )

        for p, (es_f, el_f, exs_f, _) in zip(test_params, full_outputs):
            es_c, el_c, exs_c, cnt_c = w3.compute_wave3_raw_entries(fam, ind_cut, p, max_sp)
            np.testing.assert_array_equal(es_c, es_f[:n_cut])
            np.testing.assert_array_equal(el_c, el_f[:n_cut])
            np.testing.assert_array_equal(exs_c, exs_f[:n_cut])
            assert cnt_c == int(np.count_nonzero(es_c))

    # Future-shock poison test: violently corrupt all data after n_cut and verify [:n_cut] is bit-identical
    cut_poison = 400
    bars_poison = bars_m15.copy()
    cut_m15 = cut_poison * 4
    bars_poison.iloc[cut_m15:, bars_poison.columns.get_loc("open")] *= 3.5
    bars_poison.iloc[cut_m15:, bars_poison.columns.get_loc("high")] *= 4.0
    bars_poison.iloc[cut_m15:, bars_poison.columns.get_loc("low")] *= 0.25
    bars_poison.iloc[cut_m15:, bars_poison.columns.get_loc("close")] *= 3.2
    ctx_poison = _build_multiasset_segment_context(
        bars_poison, symbol, tf_min=60, seg_id=0, era_id=0, seg_years=0.15, base_tf=15
    )
    ind_poison = w3.precompute_wave3_indicators(fam, ctx_poison)
    for p, (es_f, el_f, exs_f, _) in zip(test_params, full_outputs):
        es_p, el_p, exs_p, _ = w3.compute_wave3_raw_entries(fam, ind_poison, p, max_sp)
        np.testing.assert_array_equal(es_p[:cut_poison], es_f[:cut_poison])
        np.testing.assert_array_equal(el_p[:cut_poison], el_f[:cut_poison])
        np.testing.assert_array_equal(exs_p[:cut_poison], exs_f[:cut_poison])


def test_ix11_to_ix15_domain_mechanics_and_edge_cases() -> None:
    # 1. Empty segment safety
    for fam in ("IX_11", "IX_12", "IX_13", "IX_14", "IX_15", "CX_01", "SW_01"):
        empty_ctx = {"symbol": "SPXUSD", "n": 0, "tf": 60, "o": [], "h": [], "l": [], "c": []}
        ind_0 = w3.precompute_wave3_indicators(fam, empty_ctx)
        assert int(ind_0["n"]) == 0
        es0, el0, exs0, cnt0 = w3.compute_wave3_raw_entries(
            fam, ind_0, w3.build_wave3_family_grid(fam, "SPXUSD")[0], 8.0
        )
        assert len(es0) == 0 and len(el0) == 0 and len(exs0) == 0 and cnt0 == 0

    bars_m15 = _make_wave3_m15_bars(n_bars=4000, symbol="SPXUSD", start_utc="2024-01-22T00:00:00Z", seed=99)
    ctx = _build_multiasset_segment_context(
        bars_m15, "SPXUSD", tf_min=60, seg_id=0, era_id=0, seg_years=0.2, base_tf=15
    )
    max_sp = 8.0

    # 2. IX_11: flat zero-range candles do not crash and oversold IBS flush emits signals
    ind11 = w3.precompute_wave3_indicators("IX_11", ctx)
    assert np.all(np.isfinite(ind11["ibs"]))
    es11_any = sum(
        w3.compute_wave3_raw_entries("IX_11", ind11, p, max_sp)[3]
        for p in w3.build_wave3_family_grid("IX_11", "SPXUSD", dir_modes=("long_only",))
    )
    assert es11_any > 0

    # 3. IX_12: TOM signals only appear on UTC day-of-month >= 27 or <= 4
    ind12 = w3.precompute_wave3_indicators("IX_12", ctx)
    dom12 = ind12["dom"]
    tom_valid = (dom12 >= 27) | (dom12 <= 4)
    es12_tot = 0
    for p in w3.build_wave3_family_grid("IX_12", "SPXUSD"):
        es12, _, _, cnt12 = w3.compute_wave3_raw_entries("IX_12", ind12, p, max_sp)
        es12_tot += cnt12
        assert np.all(tom_valid[es12 != 0]), "IX_12 emitted signal outside TOM window (>=27 or <=4)"
    assert es12_tot > 0

    # 4. IX_13: turnaround_tue strictly fires on Tue/Wed (c_dow in {1, 2}) and only after completed Monday
    ind13 = w3.precompute_wave3_indicators("IX_13", ctx)
    c_dow13 = ind13["c_dow"]
    es13_tue_tot = 0
    es13_fri_tot = 0
    for p in w3.build_wave3_family_grid("IX_13", "SPXUSD"):
        es13, _, _, cnt13 = w3.compute_wave3_raw_entries("IX_13", ind13, p, max_sp)
        if p["mode"] == "turnaround_tue":
            es13_tue_tot += cnt13
            if cnt13 > 0:
                assert set(c_dow13[es13 != 0].tolist()) <= {1, 2}
                assert np.all(ind13["ix13_mon_valid"][es13 != 0])
        else:
            es13_fri_tot += cnt13
            if cnt13 > 0:
                assert set(c_dow13[es13 != 0].tolist()) <= {0, 4}
    assert es13_tue_tot > 0 and es13_fri_tot > 0

    # 5. IX_14: zero signals before prev_cash_valid, and both gap_fill & regime_switch emit trades
    ind14 = w3.precompute_wave3_indicators("IX_14", ctx)
    es14_tot = 0
    for p in w3.build_wave3_family_grid("IX_14", "SPXUSD"):
        es14, _, _, cnt14 = w3.compute_wave3_raw_entries("IX_14", ind14, p, max_sp)
        es14_tot += cnt14
        if cnt14 > 0:
            assert np.all(ind14["prev_cash_valid"][es14 != 0])
            assert np.all(np.isfinite(ind14["cash_day_open"][es14 != 0]))
    assert es14_tot > 0

    # 6. IX_15: BB-inside-KC squeeze release emits signals & aligns with build_dynamic_exit_signals_v3
    ind15 = w3.precompute_wave3_indicators("IX_15", ctx)
    es15_tot = 0
    for p in w3.build_wave3_family_grid("IX_15", "SPXUSD"):
        es15, el15, exs15, cnt15 = w3.compute_wave3_raw_entries("IX_15", ind15, p, max_sp)
        es15_tot += cnt15
        if cnt15 > 0:
            tag = f"{float(p['bb_k']):.2f}_{float(p['kc_k']):.2f}"
            assert np.all(ind15[f"ix15_sqz_rel_{tag}"][es15 != 0])
            # End-to-end exit engine compatibility check
            el_u, ex_u, stale, ratch, trail_m, be_t = _exit_flags_from_mode(
                p["exit_mode"], el15, exs15, int(ind15["n"])
            )
            atr_safe = np.nan_to_num(ind15["atr14_pips"], nan=20.0)
            sl_a = np.clip(atr_safe * float(p["sl_m"]), 7.0, 2500.0)
            tp_a = np.clip(atr_safe * float(p["tp_m"]), 10.5, 8000.0)
            sigs = build_dynamic_exit_signals_v3(
                es15, el_u, ex_u, sl_a, tp_a, int(p["max_hold"]),
                ind15["fri_close"], ind15["week_end"], ind15["c_hr"],
                ind15["bo"], ind15["bh"], ind15["bl"], ind15["bc"],
                ind15["ao"], ind15["ah"], ind15["al"], ind15["ac"],
                ind15["atr14"], float(ind15["ps"]), 4.0, 0.8,
                stale, ratch, int(p["roll_flat"]), trail_m, be_t,
                int(p["loss_cd"]), float(p["adv_cut"]), 0,
            )
            assert sigs.shape == (int(ind15["n"]),) and sigs.dtype == np.int8
            break
    assert es15_tot > 0


def test_source_ast_has_zero_future_shifts_or_bfill() -> None:
    src_path = Path(__file__).resolve().parent.parent / "ta_edge_sop" / "four_frontiers" / "index_wave3_families.py"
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
                        raise AssertionError("Negative shift detected in index_wave3_families.py")
            for kw in node.keywords:
                if kw.arg == "center" and isinstance(kw.value, ast.Constant) and kw.value.value is True:
                    raise AssertionError("center=True detected in index_wave3_families.py")
