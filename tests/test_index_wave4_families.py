from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd
import pytest

import ta_edge_sop.four_frontiers.index_specialist_miner as ism
import ta_edge_sop.four_frontiers.index_wave4_families as w4
from ta_edge_sop.four_frontiers.plan3_multiasset_miner import (
    _build_multiasset_segment_context,
)
from ta_edge_sop.intraday_families_10yr import _exit_flags_from_mode
from ta_edge_sop.ta_core import build_dynamic_exit_signals_v3


def _make_wave4_synthetic_m15_bars(
    n_bars: int = 1600,
    *,
    symbol: str = "SPXUSD",
    start_utc: str = "2025-01-06T00:00:00Z",
    seed: int = 42,
    drift_per_bar: float = 0.0,
) -> pd.DataFrame:
    """Builds deterministic multi-week M15 OHLC bars with multi-scale swings."""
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

    # Combine low-freq multi-week trend, intraday wave, and regime amplitude modulation
    amp_env = 0.35 + 1.35 * (0.5 - 0.5 * np.cos(2.0 * np.pi * t / 700.0))
    wave = base_px * 0.010 * amp_env * (
        0.65 * np.sin(2.0 * np.pi * t / 56.0)
        + 0.35 * np.cos(2.0 * np.pi * t / 19.0)
    )
    rw = np.cumsum(rng.normal(0.0, base_px * 0.0005, size=n_bars))
    close = np.maximum(base_px + drift_per_bar * t + wave + rw, base_px * 0.25)

    open_px = np.empty(n_bars, dtype=np.float64)
    open_px[0] = close[0]
    open_px[1:] = close[:-1] + rng.normal(0.0, ps * 1.5, size=n_bars - 1)

    wick = np.abs(rng.normal(0.0, base_px * 0.0014, size=n_bars)) + 4.0 * ps
    high = np.maximum(open_px, close) + wick
    low = np.minimum(open_px, close) - wick

    spread_pips = np.full(
        n_bars,
        max(float(spec["spread_floor_pips"]), min(float(spec["max_spread"]) * 0.30, 3.0)),
        dtype=np.float64,
    )
    vol = rng.integers(80, 450, size=n_bars).astype(np.float64)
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


def _build_ctx_from_bars(
    bars: pd.DataFrame,
    symbol: str = "SPXUSD",
    tf_min: int = 30,
) -> Dict[str, Any]:
    return _build_multiasset_segment_context(
        bars,
        symbol,
        tf_min=tf_min,
        seg_id=0,
        era_id=0,
        seg_years=0.5,
        base_tf=15,
    )


# ==============================================================================
# 1. Exports, Validation & Grid Schema Tests
# ==============================================================================
def test_wave4_exports_and_guardrails() -> None:
    assert w4.WAVE4_SPECIALIST_FAMILIES == ("IX_16", "IX_17", "IX_18", "IX_19", "IX_20")
    assert set(w4.WAVE4_FAMILY_NAMES.keys()) == set(w4.WAVE4_SPECIALIST_FAMILIES)
    for fam in w4.WAVE4_SPECIALIST_FAMILIES:
        assert isinstance(w4.WAVE4_FAMILY_NAMES[fam], str) and len(w4.WAVE4_FAMILY_NAMES[fam]) > 0

    with pytest.raises(ValueError):
        w4.build_wave4_family_grid("IX_99", symbol="SPXUSD")
    with pytest.raises(ValueError):
        w4.precompute_wave4_indicators("IX_01", {"symbol": "SPXUSD", "n": 0})
    with pytest.raises(ValueError):
        w4.compute_wave4_raw_entries("IX_99", {"symbol": "SPXUSD", "n": 0}, {}, 8.0)

    for bad_sym in ("USDJPY", "USATECHIDXUSD", "NSXUSD", "EURUSD"):
        with pytest.raises(ValueError):
            w4.build_wave4_family_grid("IX_16", symbol=bad_sym)
        with pytest.raises(ValueError):
            w4.precompute_wave4_indicators("IX_16", {"symbol": bad_sym, "n": 0})
        with pytest.raises(ValueError):
            w4.compute_wave4_raw_entries("IX_16", {"symbol": bad_sym, "n": 0}, {}, 8.0)

    # Empty n=0 context degrades gracefully
    empty_ind = w4.precompute_wave4_indicators("IX_17", {"symbol": "SPXUSD", "n": 0, "tf": 30})
    es, el, exs, cnt = w4.compute_wave4_raw_entries("IX_17", empty_ind, {"dir_mode": "both"}, 8.0)
    assert len(es) == 0 and len(el) == 0 and len(exs) == 0 and cnt == 0


def test_wave4_all_grids_schema_bounds_and_zero_errors() -> None:
    bars_by_sym = {
        sym: _make_wave4_synthetic_m15_bars(n_bars=2400, symbol=sym, seed=10 + idx)
        for idx, sym in enumerate(ism.INDEX_4_SYMBOLS)
    }
    ctx_by_sym = {
        sym: _build_ctx_from_bars(bars, symbol=sym, tf_min=60)
        for sym, bars in bars_by_sym.items()
    }

    required_keys = {
        "dir_mode",
        "loss_cd",
        "adv_cut",
        "exit_mode",
        "sl_m",
        "tp_m",
        "max_hold",
        "atr_max",
        "roll_flat",
    }

    for sym in ism.INDEX_4_SYMBOLS:
        ctx = ctx_by_sym[sym]
        spec = ism.get_index_asset_spec(sym)
        max_sp = float(spec["max_spread"])
        n = int(ctx["n"])

        for fam in w4.WAVE4_SPECIALIST_FAMILIES:
            grid = w4.build_wave4_family_grid(fam, symbol=sym)
            assert 120 <= len(grid) <= 260, f"{fam} {sym} grid len {len(grid)} outside [120, 260]"

            for p in grid:
                assert required_keys <= set(p.keys()), f"Missing schema keys in {fam} {sym}: {p}"
                assert p["dir_mode"] in ("both", "long_only", "short_only")
                assert p["loss_cd"] >= 0
                assert p["adv_cut"] >= 0.0
                assert p["sl_m"] > 0.0 and p["tp_m"] > p["sl_m"]
                assert p["max_hold"] >= 5

            if fam == "IX_20":
                assert {p["dir_mode"] for p in grid} == {"both", "long_only", "short_only"}
                assert {p["loss_cd"] for p in grid} == {0, 3, 5}
                assert {p["adv_cut"] for p in grid} == {0.0, 0.75}

            ind = w4.precompute_wave4_indicators(fam, ctx)
            assert int(ind["n"]) == n

            # Execute EVERY config in the grid and verify 0 errors + strict dtype/value bounds
            for gi, params in enumerate(grid):
                es, el, exs, cnt = w4.compute_wave4_raw_entries(fam, ind, params, max_sp)
                assert es.shape == (n,) and es.dtype == np.int8, f"{fam} {sym} #{gi} es invalid"
                assert el.shape == (n,) and el.dtype == np.uint8, f"{fam} {sym} #{gi} el invalid"
                assert exs.shape == (n,) and exs.dtype == np.uint8, f"{fam} {sym} #{gi} exs invalid"
                assert set(np.unique(es).tolist()) <= {-1, 0, 1}
                assert set(np.unique(el).tolist()) <= {0, 1}
                assert set(np.unique(exs).tolist()) <= {0, 1}
                assert isinstance(cnt, int) and cnt == int(np.count_nonzero(es))

                dm = params["dir_mode"]
                if dm == "long_only":
                    assert int(np.count_nonzero(es == -1)) == 0
                elif dm == "short_only":
                    assert int(np.count_nonzero(es == 1)) == 0

            # End-to-end exit builder compatibility smoke check
            p0 = dict(grid[0])
            es0, el0, exs0, _ = w4.compute_wave4_raw_entries(fam, ind, p0, max_sp)
            el_u, ex_u, stale, ratch, trail_m, be_tr = _exit_flags_from_mode(
                p0["exit_mode"], el0, exs0, n
            )
            comm_p, slip_p, _ = ism.get_asset_friction(sym)
            atr_safe = np.nan_to_num(ind["atr14_pips"], nan=20.0)
            sl_a = np.clip(atr_safe * float(p0["sl_m"]), 7.0, float(spec["max_sl_pips"]))
            tp_a = np.clip(atr_safe * float(p0["tp_m"]), 10.5, float(spec["max_sl_pips"]) * 3.2)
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

    # Verify dir_modes override works cleanly
    lo_grid = w4.build_wave4_family_grid("IX_16", symbol="SPXUSD", dir_modes=("long_only",))
    assert len(lo_grid) > 0 and all(p["dir_mode"] == "long_only" for p in lo_grid)
    with pytest.raises(ValueError):
        w4.build_wave4_family_grid("IX_20", symbol="SPXUSD", dir_modes=("bad_mode",))


# ==============================================================================
# 2. Strict Prefix-Invariance (Zero Lookahead) Across All 5 Families
# ==============================================================================
@pytest.mark.parametrize("family", w4.WAVE4_SPECIALIST_FAMILIES)
def test_wave4_prefix_invariance_zero_lookahead(family: str) -> None:
    # 3+ weeks of M15 bars -> ~1400 M30 bars, spanning multiple weeks and regimes
    bars_full = _make_wave4_synthetic_m15_bars(
        n_bars=2800,
        symbol="SPXUSD",
        start_utc="2025-01-06T00:00:00Z",
        seed=77,
    )
    tf_min = 30
    ctx_full = _build_ctx_from_bars(bars_full, symbol="SPXUSD", tf_min=tf_min)
    ind_full = w4.precompute_wave4_indicators(family, ctx_full)
    grid = w4.build_wave4_family_grid(family, symbol="SPXUSD")
    max_sp = float(ism.get_index_asset_spec("SPXUSD")["max_spread"])

    # Pick diverse configs across modes/parameters
    sample_params = [grid[0], grid[len(grid) // 3], grid[(2 * len(grid)) // 3], grid[-1]]
    full_outputs = [
        w4.compute_wave4_raw_entries(family, ind_full, p, max_sp) for p in sample_params
    ]

    # Cut across Week 1, Week 2 rollover, Week 2 mid, Week 3
    m15_cuts = (480, 672, 1344, 1850, 2300)
    for m15_cut in m15_cuts:
        bars_cut = bars_full.iloc[:m15_cut].copy()
        ctx_cut = _build_ctx_from_bars(bars_cut, symbol="SPXUSD", tf_min=tf_min)
        n_cut = int(ctx_cut["n"])
        ind_cut = w4.precompute_wave4_indicators(family, ctx_cut)

        # Every array indicator must be bit-identical on [:n_cut]
        for key, arr_full in ind_full.items():
            if isinstance(arr_full, np.ndarray) and arr_full.shape == (ctx_full["n"],):
                assert np.array_equal(ind_cut[key], arr_full[:n_cut], equal_nan=True), (
                    f"Indicator lookahead detected in {family} key={key} at m15_cut={m15_cut} (n_cut={n_cut})"
                )

        # Every sampled parameter config must emit bit-identical (es, el, ex_s) on [:n_cut]
        for p_idx, p in enumerate(sample_params):
            es_c, el_c, exs_c, cnt_c = w4.compute_wave4_raw_entries(family, ind_cut, p, max_sp)
            es_f, el_f, exs_f, _ = full_outputs[p_idx]
            assert np.array_equal(es_c, es_f[:n_cut]), (
                f"Entry lookahead in {family} p_idx={p_idx} at n_cut={n_cut}"
            )
            assert np.array_equal(el_c, el_f[:n_cut]), (
                f"Exit-long lookahead in {family} p_idx={p_idx} at n_cut={n_cut}"
            )
            assert np.array_equal(exs_c, exs_f[:n_cut]), (
                f"Exit-short lookahead in {family} p_idx={p_idx} at n_cut={n_cut}"
            )
            assert cnt_c == int(np.count_nonzero(es_c))


# ==============================================================================
# 3. Critical Adversarial Causality Tests for IX_17 (Fractals) & IX_18 (Prior Week)
# ==============================================================================
def test_ix17_swing_fractal_exact_lag_and_adversarial_future_mutation() -> None:
    """
    Verifies a pivot high at bar `p` with (left=3, right=2) is NOT confirmed at
    `p`, `p+1`, ..., `p+right-1`, confirms ONLY at `p+right`, becomes eligible in
    `last_sw_h` ONLY at `p+right+1`, and mutating future bars `[p+right..]` cannot
    leak backward into earlier bars.
    """
    n = 40
    h = np.full(n, 100.0, dtype=np.float64)
    l = np.full(n, 98.0, dtype=np.float64)
    # Build rising slope into pivot p=15 (h[15] = 115.0) then lower bars 16, 17, 18...
    h[12], h[13], h[14] = 104.0, 107.0, 110.0
    h[15] = 115.0
    h[16], h[17], h[18] = 111.0, 109.0, 108.0

    # Pivot low at p=25 (l[25] = 85.0)
    l[22], l[23], l[24] = 95.0, 92.0, 89.0
    l[25] = 85.0
    l[26], l[27], l[28] = 88.0, 90.0, 91.0

    left, right = 3, 2
    sw_h, sw_l, piv_h, piv_l = w4.compute_causal_swing_fractals(h, l, left, right)

    # Pivot high at p=15 MUST NOT confirm at p=15 or p+1=16; confirms strictly at p+right=17
    assert not bool(np.any(piv_h[:17]))
    assert bool(piv_h[17]) is True
    # Available to trade via shift_past(..., 1) ONLY starting at p+right+1 = 18
    assert np.all(np.isnan(sw_h[:18]))
    assert sw_h[18] == pytest.approx(115.0)

    # Pivot low at p=25 confirms at p+right=27, eligible starting at 28
    assert not bool(np.any(piv_l[:27]))
    assert bool(piv_l[27]) is True
    assert np.all(np.isnan(sw_l[:28]))
    assert sw_l[28] == pytest.approx(85.0)

    # Adversarial future mutation: spike bar 17 above 115 -> invalidates pivot 15 at 17,
    # yet bars [:17] remain strictly identical!
    h_mut = h.copy()
    h_mut[17] = 125.0
    sw_h_m, _, piv_h_m, _ = w4.compute_causal_swing_fractals(h_mut, l, left, right)
    assert np.array_equal(piv_h_m[:17], piv_h[:17])
    assert np.array_equal(sw_h_m[:18], sw_h[:18], equal_nan=True)
    assert bool(piv_h_m[17]) is False

    # Truncating right before confirmation (at len=17, last bar index=16) sees NO pivot
    sw_h_17, _, piv_h_17, _ = w4.compute_causal_swing_fractals(h[:17], l[:17], left, right)
    assert not bool(np.any(piv_h_17))
    assert np.all(np.isnan(sw_h_17))


def test_ix18_prior_week_latching_exact_rollover_and_no_future_week_leakage() -> None:
    """
    Verifies IX_18 prior UTC week High/Low/Mid levels remain NaN during Week 0,
    latch strictly completed Week 0 levels at Week 1's first bar, and are completely
    invariant to mutations in current/future weeks.
    """
    # 3 full Mon-Fri weeks of M60 bars starting Monday 2025-01-06 00:00 UTC (skip Sat/Sun)
    ts_all = pd.date_range("2025-01-06T00:00:00Z", periods=21 * 24, freq="60min", tz="UTC")
    ts_open = ts_all[ts_all.dayofweek < 5][: 3 * 5 * 24]
    n_bars = len(ts_open)  # 360 H1 bars = 3 Mon-Fri weeks (120 bars each)
    close_dt = ts_open + pd.Timedelta(minutes=60)
    cm = close_dt.as_unit("ms").asi8.astype(np.int64)
    c_dow = close_dt.dayofweek.to_numpy(dtype=np.int8)

    o = np.full(n_bars, 5000.0, dtype=np.float64)
    h = np.full(n_bars, 5010.0, dtype=np.float64)
    l = np.full(n_bars, 4990.0, dtype=np.float64)
    c = np.full(n_bars, 5005.0, dtype=np.float64)

    # Week 0 (indices 0..119): H=5120, L=4880 -> Mid=5000, Close=5040
    h[40] = 5120.0
    l[70] = 4880.0
    c[119] = 5040.0

    # Week 1 (indices 120..239): Open=5060, H=5300, L=4950 -> Mid=5125, Close=5200
    o[120] = 5060.0
    h[150] = 5300.0
    l[190] = 4950.0
    c[239] = 5200.0

    # Week 2 (indices 240..359): Open=5210
    o[240] = 5210.0

    wk = w4.compute_causal_prior_week_levels(o, h, l, c, cm, c_dow, tf_min=60)

    # Week 0: NO completed prior week yet
    assert np.all(~wk["prev_wk_valid"][:120])
    assert np.all(np.isnan(wk["prev_wk_h"][:120]))
    assert np.all(np.isnan(wk["prev_wk_l"][:120]))
    assert np.all(np.isnan(wk["prev_wk_mid"][:120]))
    assert np.all(wk["cur_wk_open"][:120] == 5000.0)

    # Week 1: strictly latched Week 0 (H=5120, L=4880, Mid=5000, C=5040)
    assert np.all(wk["prev_wk_valid"][120:240])
    assert np.all(wk["prev_wk_h"][120:240] == 5120.0)
    assert np.all(wk["prev_wk_l"][120:240] == 4880.0)
    assert np.all(wk["prev_wk_mid"][120:240] == 5000.0)
    assert np.all(wk["prev_wk_c"][120:240] == 5040.0)
    assert np.all(wk["cur_wk_open"][120:240] == 5060.0)

    # Week 2: strictly latched Week 1 (H=5300, L=4950, Mid=5125, C=5200)
    assert np.all(wk["prev_wk_valid"][240:])
    assert np.all(wk["prev_wk_h"][240:] == 5300.0)
    assert np.all(wk["prev_wk_l"][240:] == 4950.0)
    assert np.all(wk["prev_wk_mid"][240:] == 5125.0)
    assert np.all(wk["prev_wk_c"][240:] == 5200.0)
    assert np.all(wk["cur_wk_open"][240:] == 5210.0)

    # Sunday 22:00 UTC futures open merges cleanly into Monday's week (does not prematurely latch)
    sun_ts = pd.to_datetime([
        "2025-01-06T00:00:00Z", "2025-01-06T01:00:00Z",
        "2025-01-06T02:00:00Z", "2025-01-06T03:00:00Z",
        "2025-01-12T22:00:00Z", "2025-01-12T23:00:00Z",
        "2025-01-13T00:00:00Z", "2025-01-13T01:00:00Z",
    ])
    sun_close = sun_ts + pd.Timedelta(minutes=60)
    sun_wk = w4.compute_causal_prior_week_levels(
        np.array([100.0, 101.0, 102.0, 103.0, 200.0, 202.0, 204.0, 206.0]),
        np.array([110.0, 112.0, 111.0, 109.0, 210.0, 212.0, 214.0, 216.0]),
        np.array([95.0, 96.0, 97.0, 98.0, 195.0, 196.0, 198.0, 199.0]),
        np.array([105.0, 108.0, 106.0, 107.0, 205.0, 208.0, 210.0, 212.0]),
        sun_close.as_unit("ms").asi8.astype(np.int64),
        sun_close.dayofweek.to_numpy(dtype=np.int8),
        tf_min=60,
    )
    # Sunday 22:00 opens Week 1 (cur_wk_open=200.0), Monday 00:00 stays in the SAME Week 1!
    assert sun_wk["prev_wk_valid"][4] and sun_wk["prev_wk_valid"][6]
    assert sun_wk["cur_wk_open"][4] == 200.0 and sun_wk["cur_wk_open"][6] == 200.0
    assert sun_wk["prev_wk_h"][4] == 112.0 and sun_wk["prev_wk_h"][6] == 112.0

    # Adversarial future mutation inside Week 1 must NOT alter Week 1's latched levels
    h_mut = h.copy()
    l_mut = l.copy()
    h_mut[150] = 5999.0
    l_mut[190] = 4111.0
    wk_mut = w4.compute_causal_prior_week_levels(o, h_mut, l_mut, c, cm, c_dow, tf_min=60)
    for k in ("prev_wk_h", "prev_wk_l", "prev_wk_mid", "prev_wk_c", "prev_wk_valid"):
        assert np.array_equal(wk_mut[k][:240], wk[k][:240], equal_nan=True)
    # And Week 2 reflects the mutated Week 1 once Week 1 completes!
    assert np.all(wk_mut["prev_wk_h"][240:] == 5999.0)
    assert np.all(wk_mut["prev_wk_l"][240:] == 4111.0)
    assert np.all(wk_mut["prev_wk_mid"][240:] == 5055.0)


# ==============================================================================
# 4. IX_19 Power-Hour UTC Windows Across All 4 Symbols
# ==============================================================================
@pytest.mark.parametrize(
    "symbol,expected_hours,forbidden_hours",
    [
        ("SPXUSD", {18, 19}, {13, 14, 15, 16, 17, 20, 21, 0, 8}),
        ("UKXGBP", {14, 15}, {7, 8, 9, 10, 11, 12, 13, 16, 17, 18, 19}),
        ("FRXEUR", {14, 15}, {7, 8, 9, 10, 11, 12, 13, 16, 17, 18, 19}),
        ("HKXHKD", {6, 7}, {1, 2, 3, 4, 5, 8, 9, 14, 15, 18, 19}),
    ],
)
def test_ix19_power_hour_utc_windows_per_symbol(
    symbol: str,
    expected_hours: set[int],
    forbidden_hours: set[int],
) -> None:
    assert set(w4.IX19_POWER_HOUR_SPECS[symbol]["power_hours"]) == expected_hours

    # Smooth monotonic bullish drift across 15 days so cash-session drift_cont triggers cleanly
    bars = _make_wave4_synthetic_m15_bars(
        n_bars=1440,
        symbol=symbol,
        start_utc="2025-01-06T00:00:00Z",
        seed=55,
        drift_per_bar=0.8 * float(ism.get_index_asset_spec(symbol)["pip_size"]),
    )
    # Continuous bullish trend + intra-cash ramp so power-hour bars hold positive drift & H4 alignment
    spec = ism.get_index_asset_spec(symbol)
    ps = float(spec["pip_size"])
    t = np.arange(len(bars), dtype=np.float64)
    base_px = {"SPXUSD": 4800.0, "UKXGBP": 7700.0, "FRXEUR": 7600.0, "HKXHKD": 17500.0}[symbol]
    ramp = base_px + t * (2.5 * ps)
    bars["open"] = np.concatenate([[ramp[0] - 2.0 * ps], ramp[:-1]])
    bars["close"] = ramp
    bars["high"] = np.maximum(bars["open"], bars["close"]) + 0.5 * ps
    bars["low"] = np.minimum(bars["open"], bars["close"]) - 0.5 * ps

    for tf_min in (30, 60):
        ctx = _build_ctx_from_bars(bars, symbol=symbol, tf_min=tf_min)
        ind = w4.precompute_wave4_indicators("IX_19", ctx)
        grid = w4.build_wave4_family_grid("IX_19", symbol=symbol)
        max_sp = float(spec["max_spread"])

        total_hits = 0
        for p in grid:
            es, _, _, _ = w4.compute_wave4_raw_entries("IX_19", ind, p, max_sp)
            nz = np.where(es != 0)[0]
            if len(nz) > 0:
                total_hits += len(nz)
                fired_hours = {int(ind["o_hr"][i]) for i in nz}
                assert fired_hours <= expected_hours, (
                    f"{symbol} M{tf_min} fired outside power hours {expected_hours}: {fired_hours}"
                )
                assert fired_hours.isdisjoint(forbidden_hours)
        assert total_hits > 0, f"Expected >= 1 IX_19 power-hour signal for {symbol} M{tf_min}"


# ==============================================================================
# 5. Family-Specific Behavioral Assertions (IX_16 Dual-Vol & IX_20 MTF Ribbon)
# ==============================================================================
def test_ix16_dual_vol_regime_switch_and_ix20_mtf_alignment() -> None:
    bars = _make_wave4_synthetic_m15_bars(n_bars=2000, symbol="SPXUSD", seed=99)
    ctx = _build_ctx_from_bars(bars, symbol="SPXUSD", tf_min=30)
    n = int(ctx["n"])
    max_sp = float(ism.get_index_asset_spec("SPXUSD")["max_spread"])

    # IX_16: inject explicit low-vol (<0.85) first half and high-vol (>1.35) second half
    ctx16 = dict(ctx)
    atr_rel = np.empty(n, dtype=np.float64)
    atr_rel[: n // 2] = 0.72
    atr_rel[n // 2 :] = 1.65
    ctx16["atr_rel"] = atr_rel
    ind16 = w4.precompute_wave4_indicators("IX_16", ctx16)

    p_brk = {
        "hv_mode": "brk_short",
        "don_p": 12,
        "sess": "all",
        "low_vol_th": 0.85,
        "high_vol_th": 1.35,
        "dir_mode": "both",
        "sl_m": 1.5,
        "atr_max": 2.60,
    }
    es16, _, _, _ = w4.compute_wave4_raw_entries("IX_16", ind16, p_brk, max_sp)
    # In high-vol regime with hv_mode="brk_short", NEVER emit long entries (+1)
    assert int(np.count_nonzero(es16[n // 2 :] == 1)) == 0
    # In mid-zone (if set to 1.05, between 0.85 and 1.35), IX_16 must emit ZERO entries
    ctx16_mid = dict(ctx)
    ctx16_mid["atr_rel"] = np.full(n, 1.05, dtype=np.float64)
    ind16_mid = w4.precompute_wave4_indicators("IX_16", ctx16_mid)
    es16_mid, _, _, cnt_mid = w4.compute_wave4_raw_entries("IX_16", ind16_mid, p_brk, max_sp)
    assert cnt_mid == 0 and int(np.count_nonzero(es16_mid)) == 0

    # IX_20: verify D1+H4 alignment strictly gates long vs short entries
    ctx20 = dict(ctx)
    ctx20["d1_bull"] = np.zeros(n, dtype=bool)
    ctx20["h4_bull"] = np.zeros(n, dtype=bool)
    ctx20["d1_bear"] = np.zeros(n, dtype=bool)
    ctx20["h4_bear"] = np.zeros(n, dtype=bool)
    # Only first half allows longs; second half allows neither -> 0 signals when disabled
    ctx20["d1_bull"][: n // 2] = True
    ctx20["h4_bull"][: n // 2] = True
    ind20 = w4.precompute_wave4_indicators("IX_20", ctx20)
    p20 = {"pb_mode": "e20_zone", "sess": "all", "dir_mode": "both", "sl_m": 1.5, "atr_max": 1.95}
    es20, _, _, _ = w4.compute_wave4_raw_entries("IX_20", ind20, p20, max_sp)
    assert int(np.count_nonzero(es20[n // 2 :])) == 0
    assert int(np.count_nonzero(es20 == -1)) == 0
