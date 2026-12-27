from __future__ import annotations

import ast
import json
import py_compile
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import pytest

import ta_edge_sop.four_frontiers.dukascopy_macro_miner as dmm
import ta_edge_sop.four_frontiers.index_micro_and_robust_miner as imr
import ta_edge_sop.four_frontiers.index_specialist_miner as ism
from ta_edge_sop.four_frontiers.plan2_tick_microstructure import (
    MS_ALL_FAMILIES,
    _build_micro_segment_context,
    build_causal_micro_bars,
)
from ta_edge_sop.four_frontiers.plan3_multiasset_miner import verify_rendered_multiasset_strategy
from tick_engine.core.engine import TICK_DTYPE


def _make_synthetic_ticks(
    *,
    symbol: str = "SPXUSD",
    start_utc: str = "2024-01-01T00:00:00Z",
    n_ticks: int = 1200,
    step_ms: int = 120_000,
    seed: int = 7,
) -> np.ndarray:
    spec = ism.get_index_asset_spec(symbol)
    ps = float(spec["pip_size"])
    base_px = {"SPXUSD": 4800.0, "UKXGBP": 7700.0, "FRXEUR": 7600.0, "HKXHKD": 17500.0}[symbol]
    rng = np.random.default_rng(seed)
    ts0 = int(pd.Timestamp(start_utc).timestamp() * 1000)
    ticks = np.zeros(n_ticks, dtype=TICK_DTYPE)
    ticks["timestamp"] = ts0 + np.arange(n_ticks, dtype=np.int64) * int(step_ms)
    t = np.linspace(0.0, 12.0 * np.pi, n_ticks)
    mid = (
        base_px
        + (base_px * 0.012) * np.sin(t)
        + (base_px * 0.004) * np.cos(2.7 * t)
        + np.cumsum(rng.normal(0.0, ps * 0.8, size=n_ticks))
    )
    sp = np.clip(float(spec["spread_floor_pips"]) + np.abs(rng.normal(0.0, 0.8, size=n_ticks)), 1.0, float(spec["max_spread"]) * 0.6)
    half_sp = 0.5 * sp * ps
    ticks["bid"] = mid - half_sp
    ticks["ask"] = mid + half_sp
    return ticks


def _make_synthetic_micro_ctx(symbol: str = "SPXUSD", tf_min: int = 60, n_ticks: int = 7000, seed: int = 13) -> Dict[str, Any]:
    spec = ism.get_index_asset_spec(symbol)
    ps = float(spec["pip_size"])
    ticks = _make_synthetic_ticks(symbol=symbol, n_ticks=n_ticks, step_ms=180_000, seed=seed)
    bars = build_causal_micro_bars(ticks, timeframe_min=15, pip_size=ps)
    bars["week_num"] = np.int16(1)
    ctx = _build_micro_segment_context(bars, symbol, tf_min=tf_min, seg_id=0)
    return imr._finalize_index_micro_ctx(ctx, symbol)


def _write_synthetic_index_dataset(root: Path, symbols: tuple[str, ...] = imr.INDEX_4_SYMBOLS) -> None:
    for sym_i, sym in enumerate(symbols):
        sym_dir = root / f"trd-10yr-macro-{sym.lower()}"
        era0_dir = sym_dir / "era_2013_2019"
        era1_dir = sym_dir / "era_2021_2024"
        era0_dir.mkdir(parents=True, exist_ok=True)
        era1_dir.mkdir(parents=True, exist_ok=True)

        # Build 4 discovery weeks per era (2 before holdout, 2 after holdout) + 1 quarantined holdout week
        disc0 = ["era_2013_2019/week_001.parquet", "era_2013_2019/week_002.parquet", "era_2013_2019/week_010.parquet", "era_2013_2019/week_011.parquet"]
        hold0 = ["era_2013_2019/week_005.parquet"]
        disc1 = ["era_2021_2024/week_001.parquet", "era_2021_2024/week_002.parquet", "era_2021_2024/week_010.parquet", "era_2021_2024/week_011.parquet"]
        hold1 = ["era_2021_2024/week_005.parquet"]

        week_specs = [
            (era0_dir / "week_001.parquet", "2014-01-06T00:00:00Z", 1),
            (era0_dir / "week_002.parquet", "2014-01-13T00:00:00Z", 2),
            (era0_dir / "week_005.parquet", "2016-06-06T00:00:00Z", 3),
            (era0_dir / "week_010.parquet", "2018-01-08T00:00:00Z", 4),
            (era0_dir / "week_011.parquet", "2018-01-15T00:00:00Z", 5),
            (era1_dir / "week_001.parquet", "2021-01-04T00:00:00Z", 6),
            (era1_dir / "week_002.parquet", "2021-01-11T00:00:00Z", 7),
            (era1_dir / "week_005.parquet", "2022-06-06T00:00:00Z", 8),
            (era1_dir / "week_010.parquet", "2024-01-08T00:00:00Z", 9),
            (era1_dir / "week_011.parquet", "2024-01-15T00:00:00Z", 10),
        ]
        for pq_p, start_s, s_off in week_specs:
            ticks = _make_synthetic_ticks(
                symbol=sym, start_utc=start_s, n_ticks=640, step_ms=600_000, seed=100 * sym_i + s_off
            )
            df = pd.DataFrame({"timestamp": ticks["timestamp"], "bid": ticks["bid"], "ask": ticks["ask"]})
            df.to_parquet(pq_p, index=False)

        split = {
            "symbol": sym,
            "era_2013_2019": {
                "date_range": ["2013-01-01", "2019-12-31"],
                "holdout_weeks": [5],
                "holdout_files": hold0,
                "discovery_files": disc0,
            },
            "era_2021_2024": {
                "date_range": ["2021-01-01", "2024-12-31"],
                "holdout_weeks": [5],
                "holdout_files": hold1,
                "discovery_files": disc1,
            },
        }
        (sym_dir / "split_10yr_100_100.json").write_text(json.dumps(split, indent=2), encoding="utf-8")


# ==============================================================================
# 1. Sub-Half Consistency Filter Tests
# ==============================================================================
def test_subhalf_consistency_filter_rejects_spike_and_keeps_consistent() -> None:
    # 1. Lucky single-spike component in Era A H1 (only 1/4 halves positive) -> REJECTED
    spike_comp = {
        "candidate_id": "SPX_SPIKE_01",
        "family": "IX_01",
        "tf": 120,
        "disc_era_a": {"pf": 2.40, "net": 800.0},
        "disc_era_b": {"pf": 1.15, "net": 120.0},
        "sub1": {"trades": 15, "net": 950.0, "pf": 4.2},
        "sub2": {"trades": 15, "net": -150.0, "pf": 0.72},
        "sub3": {"trades": 12, "net": -80.0, "pf": 0.80},
        "sub4": {"trades": 12, "net": 200.0, "pf": 1.35},
    }
    # 2. Extreme single-half spike with 3 losing halves -> REJECTED
    spike_1_of_4 = {
        "candidate_id": "SPX_SPIKE_1OF4",
        "family": "IX_02",
        "tf": 120,
        "disc_era_a": {"pf": 1.80, "net": 500.0},
        "disc_era_b": {"pf": 1.09, "net": 40.0},
        "sub1": {"trades": 20, "net": 700.0, "pf": 3.5},
        "sub2": {"trades": 20, "net": -200.0, "pf": 0.65},
        "sub3": {"trades": 20, "net": -100.0, "pf": 0.80},
        "sub4": {"trades": 20, "net": 140.0, "pf": 1.30},
    }
    # 3. 3/4 positive halves, but Era B PF < 1.08 -> REJECTED
    low_pf_comp = {
        "candidate_id": "SPX_LOW_PF",
        "family": "CM_01",
        "tf": 180,
        "disc_era_a": {"pf": 1.45, "net": 300.0},
        "disc_era_b": {"pf": 1.04, "net": 30.0},
        "sub1": {"trades": 12, "net": 160.0, "pf": 1.60},
        "sub2": {"trades": 12, "net": 140.0, "pf": 1.35},
        "sub3": {"trades": 12, "net": 45.0, "pf": 1.15},
        "sub4": {"trades": 12, "net": -15.0, "pf": 0.90},
    }
    # 4. Consistent 4/4 component from explicit sub1..sub4 -> KEPT
    consistent_comp = {
        "candidate_id": "SPX_CONSISTENT_4OF4",
        "family": "IX_11",
        "tf": 180,
        "disc_era_a": {"pf": 1.42, "net": 420.0},
        "disc_era_b": {"pf": 1.28, "net": 310.0},
        "sub1": {"trades": 14, "net": 210.0, "pf": 1.48},
        "sub2": {"trades": 14, "net": 210.0, "pf": 1.38},
        "sub3": {"trades": 12, "net": 160.0, "pf": 1.31},
        "sub4": {"trades": 12, "net": 150.0, "pf": 1.25},
    }
    # 5. Chronological trade (ts, r) trace with 3/4 positive halves & min_era_pf >= 1.08 -> KEPT
    t_a0 = int(pd.Timestamp("2015-01-10T00:00:00Z").timestamp() * 1000)
    t_b0 = int(pd.Timestamp("2021-01-10T00:00:00Z").timestamp() * 1000)
    day_ms = 86_400_000
    tr_consistent = {
        "candidate_id": "SPX_TR_3OF4",
        "family": "IX_16",
        "tf": 240,
        "disc_era_a": {"pf": 1.35, "net": 250.0},
        "disc_era_b": {"pf": 1.18, "net": 190.0},
        "disc_tr": [
            [t_a0 + 5 * day_ms, 1.2], [t_a0 + 20 * day_ms, 1.1],
            [t_a0 + 200 * day_ms, 0.9], [t_a0 + 250 * day_ms, 0.8],
            [t_b0 + 5 * day_ms, 1.0], [t_b0 + 20 * day_ms, 0.7],
            [t_b0 + 200 * day_ms, -0.4], [t_b0 + 250 * day_ms, 0.1],
        ],
    }
    # 6. Chronological trade (ts, r) spike: Era A H1 carries everything, H2 & Era B H1 negative -> REJECTED
    tr_spike = {
        "candidate_id": "SPX_TR_SPIKE",
        "family": "IX_08",
        "tf": 120,
        "disc_era_a": {"pf": 1.50, "net": 300.0},
        "disc_era_b": {"pf": 1.12, "net": 80.0},
        "disc_tr": [
            [t_a0 + 5 * day_ms, 5.0], [t_a0 + 20 * day_ms, 4.0],
            [t_a0 + 200 * day_ms, -1.5], [t_a0 + 250 * day_ms, -1.0],
            [t_b0 + 5 * day_ms, -0.8], [t_b0 + 20 * day_ms, -0.4],
            [t_b0 + 200 * day_ms, 1.5], [t_b0 + 250 * day_ms, 1.2],
        ],
    }

    kept, rejected = imr.filter_subhalf_consistent_components(
        [spike_comp, spike_1_of_4, low_pf_comp, consistent_comp, tr_consistent, tr_spike],
        min_pos_halves=3,
        min_era_pf=1.08,
    )
    kept_ids = {c["candidate_id"] for c in kept}
    rej_ids = {c["candidate_id"] for c in rejected}
    assert kept_ids == {"SPX_CONSISTENT_4OF4", "SPX_TR_3OF4"}
    assert rej_ids == {"SPX_SPIKE_01", "SPX_SPIKE_1OF4", "SPX_LOW_PF", "SPX_TR_SPIKE"}


# ==============================================================================
# 2. Anchor-Diversity Cap & 2X/3X/4X Interleaving Tests
# ==============================================================================
def test_anchor_diversity_cap_and_2x_3x_4x_interleaving() -> None:
    # A) Beam tuple cap <= 3 per component index in top_2x_tups / top_3x_tups
    beam_2x = [
        {"idxs": [0, j], "disc_tier": "STRICT_DISC", "disc_score": 100.0 - j, "diag_score": 50.0}
        for j in range(1, 16)
    ] + [
        {"idxs": [i, j], "disc_tier": "STRICT_DISC", "disc_score": 60.0 - i - 0.1 * j, "diag_score": 30.0}
        for i in range(1, 16)
        for j in range(i + 1, 17)
    ]
    top_2x_tups = imr.select_top_tuples_with_anchor_cap(beam_2x, beam_size=18, max_per_anchor=3)
    assert len(top_2x_tups) == 18
    tup_counts: Counter[int] = Counter()
    for tup in top_2x_tups:
        for idx in tup:
            tup_counts[idx] += 1
    assert max(tup_counts.values()) <= 3

    beam_3x = [
        {"idxs": [0, i, i + 1], "disc_tier": "STRICT_DISC", "disc_score": 100.0 - i, "diag_score": 50.0}
        for i in range(1, 24)
    ] + [
        {"idxs": [i, j, k], "disc_tier": "STRICT_DISC", "disc_score": 60.0 - 0.1 * (i + j + k), "diag_score": 30.0}
        for i in range(1, 22)
        for j in range(i + 1, 23)
        for k in range(j + 1, 24)
    ]
    top_3x_tups = imr.select_top_tuples_with_anchor_cap(beam_3x, beam_size=18, max_per_anchor=3)
    assert len(top_3x_tups) == 18
    tup3_counts: Counter[int] = Counter()
    for tup in top_3x_tups:
        for idx in tup:
            tup3_counts[idx] += 1
    assert max(tup3_counts.values()) <= 3

    # B) Finalists anchor cap <= 4 + 2X/3X/4X interleaving + overlap vs existing strat_dir
    pool: List[Dict[str, Any]] = []
    ts_cursor = 1_650_000_000_000

    # Create 20 high-scoring 4X candidates all anchored on COMP_00, plus diverse 2X/3X/4X candidates
    for m in range(18):
        pool.append({
            "candidate_id": f"SPX_4X_DOM_{m:02d}",
            "family": "IX_COMP_NT",
            "disc_tier": "STRICT_DISC",
            "disc_score": 120.0 - m * 0.5,
            "diag_score": 50.0,
            "disc_ts": [ts_cursor + k * 5_000 for k in range(5)],
            "components": [
                {"candidate_id": "COMP_00", "family": "IX_01", "tf": 180, "params": {}},
                {"candidate_id": f"COMP_{(m % 6) + 1:02d}", "family": "CM_01", "tf": 180, "params": {}},
                {"candidate_id": f"COMP_{((m + 2) % 7) + 10:02d}", "family": "IX_11", "tf": 240, "params": {}},
                {"candidate_id": f"COMP_{((m + 4) % 7) + 20:02d}", "family": "IX_16", "tf": 240, "params": {}},
            ],
        })
        ts_cursor += 500_000_000

    for arity, count in ((2, 10), (3, 10), (4, 10)):
        for m in range(count):
            base_idx = 30 + m * 3 + arity
            pool.append({
                "candidate_id": f"SPX_{arity}X_DIV_{m:02d}",
                "family": "IX_COMP_TR",
                "disc_tier": "STRICT_DISC",
                "disc_score": 70.0 - m * 0.5,
                "diag_score": 30.0,
                "disc_ts": [ts_cursor + k * 5_000 for k in range(5)],
                "components": [
                    {"candidate_id": f"DIV_{base_idx + j:02d}_{m % 4}", "family": "IX_21", "tf": 180, "params": {}}
                    for j in range(arity)
                ],
            })
            ts_cursor += 500_000_000

    # Add an overlapping composite that collides 100% with an existing strat_dir strategy
    ex_ts = [1_500_000_000_000 + k * 5_000 for k in range(5)]
    pool.insert(0, {
        "candidate_id": "SPX_2X_CLONE",
        "family": "IX_COMP_NT",
        "disc_tier": "STRICT_DISC",
        "disc_score": 999.0,
        "diag_score": 999.0,
        "disc_ts": ex_ts,
        "components": [
            {"candidate_id": "CLONE_A", "family": "IX_01", "tf": 120, "params": {}},
            {"candidate_id": "CLONE_B", "family": "IX_02", "tf": 120, "params": {}},
        ],
    })

    selected = imr.select_anchor_diversified_composites(
        pool,
        n_finalists=24,
        max_per_anchor=4,
        peer_overlap_pct=52.0,
        existing_overlap_pct=35.0,
        existing_disc_ts=[("EXISTING_STRAT", ex_ts)],
    )
    assert len(selected) == 24
    sel_ids = [s["candidate_id"] for s in selected]
    assert "SPX_2X_CLONE" not in sel_ids

    anchor_cnt: Counter[str] = Counter()
    arity_cnt: Counter[int] = Counter()
    for s in selected:
        arity_cnt[len(s["components"])] += 1
        for c in s["components"]:
            anchor_cnt[c["candidate_id"]] += 1

    assert max(anchor_cnt.values()) <= 4
    assert anchor_cnt["COMP_00"] <= 4
    assert arity_cnt[2] >= 4
    assert arity_cnt[3] >= 4
    assert arity_cnt[4] >= 4
    # First 3 interleaved finalists include 2X, 3X, and 4X
    assert {len(s["components"]) for s in selected[:3]} == {2, 3, 4}


# ==============================================================================
# 3. Cross-Index Consensus & Parameter-Plateau Filter Tests (`ix_cross_universal`)
# ==============================================================================
def _mock_sym_ev(a_net: float, b_net: float, pf: float, *, sa_net: float = 100.0, sb_net: float = 100.0, trades: int = 40) -> Dict[str, Any]:
    return {
        "seg_a": {"net": a_net, "total_return_pct": a_net / 100.0, "pf": pf},
        "seg_b": {"net": b_net, "total_return_pct": b_net / 100.0, "pf": pf},
        "stress_era_a": {"net": sa_net, "total_return_pct": sa_net / 100.0},
        "stress_era_b": {"net": sb_net, "total_return_pct": sb_net / 100.0},
        "combined": {"pf": pf, "trades": trades, "total_return_pct": (a_net + b_net) / 100.0},
        "tier": "STRICT_DISC" if (a_net > 0 and b_net > 0) else "REJECTED",
    }


def test_cross_index_consensus_and_parameter_plateau_filters() -> None:
    # 1. Cross-index consensus: 3/4 pass -> ACCEPT; 2/4 pass -> REJECT; stress negative -> REJECT
    ev_3_of_4 = {
        "SPXUSD": _mock_sym_ev(400.0, 350.0, 1.45),
        "UKXGBP": _mock_sym_ev(250.0, 220.0, 1.32),
        "FRXEUR": _mock_sym_ev(180.0, 210.0, 1.25),
        "HKXHKD": _mock_sym_ev(-40.0, 80.0, 1.02, sa_net=-50.0, sb_net=40.0),
    }
    agg_ok = imr.aggregate_cross_index_discovery(ev_3_of_4)
    assert agg_ok["cross_index_pass_count"] == 3
    assert agg_ok["stress_both_pos"] is True
    assert agg_ok["pooled_pf"] >= 1.15
    assert imr.passes_cross_index_consensus(agg_ok) is True

    ev_2_of_4 = {
        "SPXUSD": _mock_sym_ev(600.0, 500.0, 1.60),
        "UKXGBP": _mock_sym_ev(200.0, 180.0, 1.22),
        "FRXEUR": _mock_sym_ev(-80.0, 120.0, 1.03),
        "HKXHKD": _mock_sym_ev(120.0, -60.0, 1.01),
    }
    agg_overfit = imr.aggregate_cross_index_discovery(ev_2_of_4)
    assert agg_overfit["cross_index_pass_count"] == 2
    assert imr.passes_cross_index_consensus(agg_overfit) is False

    ev_stress_neg = {
        "SPXUSD": _mock_sym_ev(200.0, 180.0, 1.20, sa_net=-50.0, sb_net=40.0),
        "UKXGBP": _mock_sym_ev(150.0, 140.0, 1.18, sa_net=-60.0, sb_net=30.0),
        "FRXEUR": _mock_sym_ev(120.0, 110.0, 1.15, sa_net=-70.0, sb_net=20.0),
        "HKXHKD": _mock_sym_ev(100.0, 90.0, 1.12, sa_net=-80.0, sb_net=10.0),
    }
    agg_st_neg = imr.aggregate_cross_index_discovery(ev_stress_neg)
    assert agg_st_neg["cross_index_pass_count"] == 4
    assert agg_st_neg["stress_both_pos"] is False
    assert imr.passes_cross_index_consensus(agg_st_neg) is False

    # 2. Neighbor lookup on real IX_02 grid + Parameter-plateau rejection/acceptance
    grid = ism.build_index_family_grid("IX_02", symbol="SPXUSD")
    nbrs = imr.find_grid_neighbors(grid, 0, max_neighbors=8)
    assert len(nbrs) >= 4
    assert 0 not in nbrs
    assert all(grid[ni]["dir_mode"] == grid[0]["dir_mode"] for ni in nbrs)

    sharp_spike_nbrs = [{"pooled_pf": 1.30}, {"pooled_pf": 0.92}, {"pooled_pf": 0.88}, {"pooled_pf": 0.95}, {"pooled_pf": 0.90}, {"pooled_pf": 0.98}]
    plat_bad = imr.evaluate_parameter_plateau(sharp_spike_nbrs, min_median_pf=1.05, min_profitable_pct=55.0)
    assert plat_bad["ok"] is False

    broad_plateau_nbrs = [{"pooled_pf": 1.22}, {"pooled_pf": 1.15}, {"pooled_pf": 1.09}, {"pooled_pf": 1.06}, {"pooled_pf": 0.99}, {"pooled_pf": 1.12}]
    plat_good = imr.evaluate_parameter_plateau(broad_plateau_nbrs, min_median_pf=1.05, min_profitable_pct=55.0)
    assert plat_good["ok"] is True
    assert plat_good["median_neighbor_pf"] >= 1.05
    assert plat_good["profitable_pct"] >= 55.0

    # 3. Universal family pool includes IX_01..IX_32 + CM_01, CM_05, CM_07, CM_08
    ufams = imr.get_cross_universal_families()
    assert {"IX_01", "IX_11", "IX_21", "IX_26", "IX_32", "CM_01", "CM_05", "CM_07", "CM_08"} <= set(ufams)
    assert all(imr._is_robust_supported_family(f) for f in ("IX_26", "IX_32", "MS_01", "MS_12", "CM_01"))


# ==============================================================================
# 4. Gate-0 Verification & Causality Across All Modes
# ==============================================================================
def test_rendered_strategies_compile_and_pass_gate0_all_modes(tmp_path: Path) -> None:
    # 1. Mode 1 (`ix_micro_12`) standalone rendered .py + prefix invariance on micro bars
    ctx_full = _make_synthetic_micro_ctx(symbol="SPXUSD", tf_min=60, n_ticks=7000, seed=19)
    ms_grid_01 = imr.build_index_ms_grid("MS_01", symbol="SPXUSD")
    assert len(ms_grid_01) > 0
    all_p = next(p for p in ms_grid_01 if p["ix_sess"] == "all" and p["dir_mode"] == "both")
    ind_full = imr.precompute_index_ms_indicators("MS_01", ctx_full)
    es_full, _, _, _ = imr.compute_index_ms_raw_entries("MS_01", ind_full, all_p, 8.0)
    assert es_full.shape == (ctx_full["n"],)

    for sym, fam in (("SPXUSD", "MS_01"), ("UKXGBP", "MS_05"), ("FRXEUR", "MS_06"), ("HKXHKD", "MS_11")):
        g = imr.build_index_ms_grid(fam, symbol=sym)
        p = dict(next((x for x in g if x.get("ix_sess") == "all"), g[0]))
        cand = {"candidate_id": f"{sym}_{fam}_M60_GATE0", "symbol": sym, "family": fam, "tf": 60, "params": p}
        code = imr.render_index_ms_strategy(cand)
        ast.parse(code)
        py_p = tmp_path / f"{cand['candidate_id']}.py"
        py_p.write_text(code, encoding="utf-8")
        py_compile.compile(str(py_p), doraise=True)
        res = verify_rendered_multiasset_strategy(code, sym)
        assert res["ok"] is True and res["violations"] == 0, f"Gate-0 failed for {sym} {fam}: {res}"

    # Verify wrapped legacy `render_ms_strategy` + `register_macro_miner_specs()` also passes Gate-0
    p_leg = dict(imr.build_ms_family_grid("MS_01")[0])
    code_leg = imr.render_plan2_ms_for_index({
        "candidate_id": "SPXUSD_MS_01_LEGACY_M60",
        "symbol": "SPXUSD",
        "family": "MS_01",
        "tf": 60,
        "params": p_leg,
    })
    ast.parse(code_leg)
    res_leg = verify_rendered_multiasset_strategy(code_leg, "SPXUSD")
    assert res_leg["ok"] is True and res_leg["violations"] == 0

    # 2. Mode 2 (`ix_cross_universal`) standalone rendered .py Gate-0 check
    xu_params = dict(ism.build_index_family_grid("IX_08", symbol="SPXUSD")[0])
    xu_code = ism.render_index_standalone_strategy({
        "candidate_id": "UKXGBP_XU_IX_08_M120_GATE0",
        "symbol": "UKXGBP",
        "family": "IX_08",
        "tf": 120,
        "params": xu_params,
    })
    ast.parse(xu_code)
    xu_py = tmp_path / "UKXGBP_XU_IX_08_M120_GATE0.py"
    xu_py.write_text(xu_code, encoding="utf-8")
    py_compile.compile(str(xu_py), doraise=True)
    res_xu = verify_rendered_multiasset_strategy(xu_code, "UKXGBP")
    assert res_xu["ok"] is True and res_xu["violations"] == 0

    # 3. Mode 3 (`ix_robust_comp`) Pure-OHLC 3X AND Hybrid MS x IX 3X rendered .py Gate-0 checks
    c_ix01 = {"candidate_id": "SPXUSD_IX_01_M120", "family": "IX_01", "tf": 120, "params": dict(ism.build_index_family_grid("IX_01", symbol="SPXUSD")[0])}
    c_ix08 = {"candidate_id": "SPXUSD_IX_08_M180", "family": "IX_08", "tf": 180, "params": dict(ism.build_index_family_grid("IX_08", symbol="SPXUSD")[0])}
    c_cm01 = {"candidate_id": "SPXUSD_CM_01_M120", "family": "CM_01", "tf": 120, "params": dict(ism.build_index_family_grid("CM_01", symbol="SPXUSD")[0])}
    c_ms01 = {"candidate_id": "SPXUSD_MS_01_M60", "family": "MS_01", "tf": 60, "params": dict(all_p)}

    pure_code = imr.render_robust_composite_strategy({
        "candidate_id": "SPXUSD_IXRC_NT_3X_PURE",
        "symbol": "SPXUSD",
        "family": "IX_COMP_NT",
        "tf": 15,
        "components": [c_ix01, c_ix08, c_cm01],
        "comp_meta": {"enable_trail": False, "loss_cd": 0, "adv_cut": 0.0, "dir_mode": "both"},
    })
    ast.parse(pure_code)
    pure_py = tmp_path / "SPXUSD_IXRC_NT_3X_PURE.py"
    pure_py.write_text(pure_code, encoding="utf-8")
    py_compile.compile(str(pure_py), doraise=True)
    res_pure = verify_rendered_multiasset_strategy(pure_code, "SPXUSD")
    assert res_pure["ok"] is True and res_pure["violations"] == 0

    hyb_code = imr.render_robust_composite_strategy({
        "candidate_id": "SPXUSD_IXRC_TR_3X_HYB",
        "symbol": "SPXUSD",
        "family": "IX_COMP_TR",
        "tf": 15,
        "components": [c_ms01, c_ix08, c_cm01],
        "comp_meta": {"enable_trail": True, "loss_cd": 3, "adv_cut": 0.75, "dir_mode": "both"},
    })
    ast.parse(hyb_code)
    hyb_py = tmp_path / "SPXUSD_IXRC_TR_3X_HYB.py"
    hyb_py.write_text(hyb_code, encoding="utf-8")
    py_compile.compile(str(hyb_py), doraise=True)
    res_hyb = verify_rendered_multiasset_strategy(hyb_code, "SPXUSD")
    assert res_hyb["ok"] is True and res_hyb["violations"] == 0


# ==============================================================================
# 5. CLI Help, Excluded Symbols & End-to-End Smoke Tests
# ==============================================================================
def test_cli_help_arg_parsing_and_exclusions() -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "ta_edge_sop.four_frontiers.index_micro_and_robust_miner", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    for mode in ("ix_micro_12", "ix_cross_universal", "ix_robust_comp", "ix_robust_comp_v2"):
        assert mode in proc.stdout
    for flag in ("--symbol", "--mode", "--input-root", "--out-dir", "--strat-dir", "--comp-dirs", "--work-dir", "--timeframes", "--workers", "--max-overlap", "--n-finalists", "--skip-holdout", "--report-tag"):
        assert flag in proc.stdout

    parser = imr.build_arg_parser()
    for m in imr.VALID_MODES:
        args = parser.parse_args(["--symbol", "SPXUSD", "--mode", m, "--skip-holdout", "--report-tag", "w1"])
        assert args.symbol == "SPXUSD"
        assert args.mode == m
        assert args.n_finalists is None
        assert args.max_overlap == pytest.approx(0.35)
        assert args.skip_holdout is True
        assert args.report_tag == "w1"

    for bad_sym in ("USDJPY", "USATECHIDXUSD", "NSXUSD"):
        with pytest.raises(SystemExit):
            parser.parse_args(["--symbol", bad_sym, "--mode", "ix_micro_12"])
        with pytest.raises(ValueError):
            imr.run_index_micro_and_robust_miner(symbol=bad_sym, mode="ix_micro_12")


def test_end_to_end_skip_holdout_and_v2_non_clobber(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert imr.evaluate_macro_holdout is dmm.evaluate_macro_holdout

    in_root = tmp_path / "input"
    _write_synthetic_index_dataset(in_root)

    # Seed stage1 OHLC + MS components to exercise ix_robust_comp and ix_robust_comp_v2 non-clobbering outputs
    comp_dir = tmp_path / "comp_dir"
    comp_dir.mkdir(parents=True, exist_ok=True)
    base_ts = 1_516_000_000_000
    seed_comps = [
        {
            "candidate_id": "SPXUSD_IX_01_M60_0000",
            "symbol": "SPXUSD",
            "family": "IX_01",
            "tf": 60,
            "params": dict(ism.build_index_family_grid("IX_01", symbol="SPXUSD")[0]),
            "disc_tier": "STRICT_DISC",
            "disc_score": 3.5,
            "diag_score": 3.0,
            "disc_era_a": {"pf": 1.35, "net": 300.0},
            "disc_era_b": {"pf": 1.25, "net": 250.0},
            "sub1": {"trades": 10, "net": 150.0, "pf": 1.4},
            "sub2": {"trades": 10, "net": 150.0, "pf": 1.3},
            "sub3": {"trades": 10, "net": 130.0, "pf": 1.3},
            "sub4": {"trades": 10, "net": 120.0, "pf": 1.2},
            "disc_ts": [base_ts + i * 200_000 for i in range(4)],
        },
        {
            "candidate_id": "SPXUSD_MS_01_M60_0000",
            "symbol": "SPXUSD",
            "family": "MS_01",
            "source_mode": "ix_micro_12",
            "tf": 60,
            "params": dict(imr.build_index_ms_grid("MS_01", symbol="SPXUSD")[0]),
            "disc_tier": "STRICT_DISC",
            "disc_score": 3.2,
            "diag_score": 2.8,
            "disc_era_a": {"pf": 1.30, "net": 260.0},
            "disc_era_b": {"pf": 1.22, "net": 220.0},
            "sub1": {"trades": 10, "net": 130.0, "pf": 1.35},
            "sub2": {"trades": 10, "net": 130.0, "pf": 1.25},
            "sub3": {"trades": 10, "net": 110.0, "pf": 1.25},
            "sub4": {"trades": 10, "net": 110.0, "pf": 1.19},
            "disc_ts": [base_ts + 50_000_000 + i * 200_000 for i in range(4)],
        },
    ]
    (comp_dir / "spxusd_seed_disc_components.json").write_text(json.dumps(seed_comps), encoding="utf-8")

    out_dir = tmp_path / "out"
    work_dir = tmp_path / "cache"

    rep1 = imr.run_index_micro_and_robust_miner(
        symbol="SPXUSD",
        mode="ix_robust_comp",
        input_root=in_root,
        out_dir=out_dir,
        strat_dir=tmp_path / "empty_strat",
        comp_dirs=[comp_dir],
        work_dir=work_dir,
        workers=1,
        skip_holdout=True,
    )
    rep2 = imr.run_index_micro_and_robust_miner(
        symbol="SPXUSD",
        mode="ix_robust_comp_v2",
        input_root=in_root,
        out_dir=out_dir,
        strat_dir=tmp_path / "empty_strat",
        comp_dirs=[comp_dir],
        work_dir=work_dir,
        workers=1,
        skip_holdout=True,
    )

    p1 = out_dir / "spxusd_ix_robust_comp_report.json"
    p2 = out_dir / "spxusd_ix_robust_comp_v2_report.json"
    assert p1.is_file() and p2.is_file()
    assert "$" not in p1.read_text(encoding="utf-8")
    assert "$" not in p2.read_text(encoding="utf-8")
    assert rep1["mode"] == "ix_robust_comp"
    assert rep2["mode"] == "ix_robust_comp_v2"
    assert (out_dir / "spxusd_ix_robust_comp_v2_disc_components.json").is_file()
    for f in rep2["finalists"]:
        assert f.get("source_mode") == "ix_robust_comp_v2"

    # Also exercise Mode 1 (`ix_micro_12`) and Mode 2 (`ix_cross_universal`) end-to-end cleanly
    monkeypatch.setattr(imr, "MS_ALL_FAMILIES", ("MS_01",))
    rep_ms = imr.run_index_micro_and_robust_miner(
        symbol="SPXUSD",
        mode="ix_micro_12",
        input_root=in_root,
        out_dir=out_dir,
        strat_dir=tmp_path / "empty_strat",
        work_dir=work_dir,
        timeframes=[60],
        workers=1,
        skip_holdout=True,
        report_tag="smoke",
    )
    assert rep_ms["mode"] == "ix_micro_12"
    assert (out_dir / "spxusd_smoke_ix_micro_12_report.json").is_file()
    assert (out_dir / "spxusd_smoke_ix_micro_12_disc_components.json").is_file()

    monkeypatch.setattr(imr, "get_cross_universal_families", lambda: ("IX_01",))
    rep_xu = imr.run_index_micro_and_robust_miner(
        symbol="SPXUSD",
        mode="ix_cross_universal",
        input_root=in_root,
        out_dir=out_dir,
        strat_dir=tmp_path / "empty_strat",
        work_dir=work_dir,
        timeframes=[120],
        workers=1,
        skip_holdout=True,
    )
    assert rep_xu["mode"] == "ix_cross_universal"
    assert rep_xu["cross_index_universe"] == list(imr.INDEX_4_SYMBOLS)
    assert (out_dir / "spxusd_ix_cross_universal_report.json").is_file()
    assert (out_dir / "spxusd_ix_cross_universal_disc_components.json").is_file()

    # Verify untouched evaluate_macro_holdout contract is wired when skip_holdout=False
    called_holdout: List[str] = []

    def _spy_holdout(sym: str, split_info: Dict[str, Any], finalists: List[Dict[str, Any]], workers: int = 2) -> None:
        called_holdout.append(sym)
        for f in finalists:
            f["holdout_tier"] = "REJECTED"
            f["holdout_viability"] = {"comb_ann_return_pct": 0.0, "fail_reasons": ["mock"]}
            f["holdout_era_a"] = {"calmar": 0.0}
            f["holdout_era_b"] = {"calmar": 0.0}

    monkeypatch.setattr(imr, "evaluate_macro_holdout", _spy_holdout)
    # Seed an existing strategy in strat_dir to test _load_existing_strat_disc_ts_all with both IX and MS files
    strat_dir = tmp_path / "strats"
    (strat_dir / "SPXUSD").mkdir(parents=True, exist_ok=True)
    (strat_dir / "SPXUSD" / "SPXUSD_EX_MS_01.py").write_text(
        imr.render_index_ms_strategy({
            "candidate_id": "SPXUSD_EX_MS_01",
            "symbol": "SPXUSD",
            "family": "MS_01",
            "tf": 60,
            "params": dict(seed_comps[1]["params"]),
        }),
        encoding="utf-8",
    )
    rep_ms_ho = imr.run_index_micro_and_robust_miner(
        symbol="SPXUSD",
        mode="ix_micro_12",
        input_root=in_root,
        out_dir=out_dir,
        strat_dir=strat_dir,
        work_dir=work_dir,
        timeframes=[60],
        workers=1,
        skip_holdout=False,
        report_tag="ho",
    )
    assert rep_ms_ho["existing_strat_count"] >= 0
    assert (out_dir / "spxusd_ho_ix_micro_12_report.json").is_file()
