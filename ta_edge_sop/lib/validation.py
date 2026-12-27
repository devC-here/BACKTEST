"""Validation, causality verification, and evaluation helpers for TA strategies."""
from __future__ import annotations

from typing import Any, Dict

import numpy as np
import pandas as pd

from ta_edge_sop.ta_core import (
    DEFAULT_SPREAD_LIMITS,
    TICK_DTYPE,
    _build_segment_context,
    compute_account_metrics,
    evaluate_ta_candidate,
    grade_dual_era_viability,
    load_symbol_tf_segments,
    smoke_test_rendered_strategy,
)

__all__ = [
    "DEFAULT_SPREAD_LIMITS",
    "TICK_DTYPE",
    "load_symbol_tf_segments",
    "evaluate_ta_candidate",
    "smoke_test_rendered_strategy",
    "grade_dual_era_viability",
    "compute_account_metrics",
    "verify_family_causality",
]


def _make_synthetic_bars(n_bars: int, tf: int, ps: float = 0.0001) -> pd.DataFrame:
    """Builds a deterministic oscillating OHLC bar DataFrame for causality checks."""
    idx = pd.date_range("2025-01-20 00:00:00", periods=n_bars, freq=f"{int(tf)}min")
    t = np.linspace(0.0, 14.0 * np.pi, n_bars)
    close = 1.25 + 0.015 * np.sin(t) + 0.005 * np.cos(2.3 * t)
    open_ = np.roll(close, 1)
    open_[0] = close[0]
    wig = 12.0 * ps
    high = np.maximum(open_, close) + wig * (0.5 + 0.5 * np.abs(np.sin(3.1 * t)))
    low = np.minimum(open_, close) - wig * (0.5 + 0.5 * np.abs(np.cos(2.7 * t)))
    close_ms = (idx.asi8 // 1_000_000).astype(np.int64)
    return pd.DataFrame(
        {
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "spread_pips": np.full(n_bars, 1.0, dtype=np.float64),
            "close_time_ms": close_ms,
            "week_num": np.ones(n_bars, dtype=np.int16),
        },
        index=idx,
    )


def verify_family_causality(
    family_id: str,
    tf: int = 120,
    n_full: int = 260,
    n_prefix: int = 180,
) -> Dict[str, Any]:
    """
    Runs `build_family_grid`, `precompute_family_indicators`, and `compute_family_signals`
    on synthetic bars of length `n_full` vs `n_prefix` and asserts exact prefix equality
    (0 mismatches) on `(sig_l, sig_s, el, ex_s)`.
    """
    if n_prefix <= 0 or n_prefix >= n_full:
        raise ValueError(f"Expected 0 < n_prefix < n_full, got n_prefix={n_prefix}, n_full={n_full}")

    from ta_edge_sop.intraday_families_10yr import (
        build_family_grid,
        compute_family_raw_entries,
        compute_family_signals,
        precompute_family_indicators,
    )

    grid = build_family_grid(family_id)
    if not grid:
        raise ValueError(f"Empty parameter grid for family_id={family_id!r}")
    params = dict(grid[0])

    bars_full = _make_synthetic_bars(n_full, tf=tf)
    bars_pref = bars_full.iloc[:n_prefix].copy()

    ctx_full = _build_segment_context(bars_full, symbol="GBPUSD", tf_min=tf, seg_id=0, base_tf=tf)
    ctx_pref = _build_segment_context(bars_pref, symbol="GBPUSD", tf_min=tf, seg_id=0, base_tf=tf)

    ind_full = precompute_family_indicators(family_id, ctx_full)
    ind_pref = precompute_family_indicators(family_id, ctx_pref)

    max_sp = float(DEFAULT_SPREAD_LIMITS.get("GBPUSD", 2.4))
    es_full, el_full, exs_full, _ = compute_family_raw_entries(family_id, ind_full, params, max_sp)
    es_pref, el_pref, exs_pref, _ = compute_family_raw_entries(family_id, ind_pref, params, max_sp)

    sigs_full, _, _, _ = compute_family_signals(family_id, ind_full, params, max_sp)
    sigs_pref, _, _, _ = compute_family_signals(family_id, ind_pref, params, max_sp)

    sig_l_full = es_full == 1
    sig_s_full = es_full == -1
    sig_l_pref = es_pref == 1
    sig_s_pref = es_pref == -1

    m_sig_l = int(np.count_nonzero(sig_l_full[:n_prefix] != sig_l_pref))
    m_sig_s = int(np.count_nonzero(sig_s_full[:n_prefix] != sig_s_pref))
    m_el = int(np.count_nonzero(el_full[:n_prefix] != el_pref))
    m_exs = int(np.count_nonzero(exs_full[:n_prefix] != exs_pref))
    total_mismatches = m_sig_l + m_sig_s + m_el + m_exs

    if total_mismatches != 0:
        raise AssertionError(
            f"Causality violation in {family_id} (tf={tf}): "
            f"sig_l={m_sig_l}, sig_s={m_sig_s}, el={m_el}, ex_s={m_exs}"
        )

    return {
        "ok": True,
        "family_id": str(family_id),
        "tf": int(tf),
        "n_full": int(n_full),
        "n_prefix": int(n_prefix),
        "mismatches": 0,
        "sig_l_mismatches": 0,
        "sig_s_mismatches": 0,
        "el_mismatches": 0,
        "ex_s_mismatches": 0,
        "signals_full": int(np.count_nonzero(sigs_full)),
        "signals_prefix": int(np.count_nonzero(sigs_pref)),
    }
