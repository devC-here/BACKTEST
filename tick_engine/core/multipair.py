"""
Multi-Pair Strictly-Causal Alignment & Verification Core (`tick_engine/core/multipair.py`).

Enables multi-currency / cross-pair FX strategies to consume strictly causal
closed peer M15 bars (`closed='right', label='right'`) aligned backward onto the
target pair's raw tick/bar stream (`T_peer_close <= T_target`), while preserving
all 7 institutional certification gates (`Gate 0..Gate 6`, `T_fill > T_signal`,
$4/lot ECN friction, 5/5 Broker Stress).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from tick_engine.core.causal_bars import build_causal_time_bars
from tick_engine.core.config import PIP_SIZES, ROOT_DIR, get_friction_pips
from tick_engine.core.dataloader import get_complete_split_weeks, get_week_dataset
from tick_engine.core.engine import run_matching_loop

ACTIVE_14_SYMBOLS: Tuple[str, ...] = (
    "AUDCAD", "AUDJPY", "AUDNZD", "AUDUSD",
    "EURGBP", "EURJPY", "EURNZD", "EURUSD",
    "GBPCHF", "GBPJPY", "GBPUSD", "NZDCAD",
    "USDCAD", "USDCHF",
)


def compute_currency_factors_m15(
    panel_closes: pd.DataFrame,
    lookback_bars: int = 16,
    z_window: int = 480,
) -> pd.DataFrame:
    """
    Computes strictly causal cross-currency strength factors (USD, EUR, GBP, AUD,
    JPY, CAD, NZD, CHF) from aligned M15 close prices using only trailing returns.
    """
    ret = np.log(panel_closes / panel_closes.shift(lookback_bars))
    mu = ret.rolling(z_window, min_periods=max(60, z_window // 3)).mean()
    sd = np.maximum(ret.rolling(z_window, min_periods=max(60, z_window // 3)).std(ddof=0), 1e-9)
    z = (ret - mu) / sd

    def _safe_avg(terms: List[Tuple[str, float]]) -> pd.Series:
        cols = [(z[s] * sign) for s, sign in terms if s in z.columns]
        if not cols:
            return pd.Series(0.0, index=z.index)
        return sum(cols) / float(len(cols))

    out = pd.DataFrame(index=panel_closes.index)
    out["USD"] = _safe_avg([("EURUSD", -1.0), ("GBPUSD", -1.0), ("AUDUSD", -1.0), ("USDCAD", 1.0), ("USDCHF", 1.0)])
    out["EUR"] = _safe_avg([("EURUSD", 1.0), ("EURGBP", 1.0), ("EURJPY", 1.0), ("EURNZD", 1.0)])
    out["GBP"] = _safe_avg([("GBPUSD", 1.0), ("EURGBP", -1.0), ("GBPJPY", 1.0), ("GBPCHF", 1.0)])
    out["AUD"] = _safe_avg([("AUDUSD", 1.0), ("AUDCAD", 1.0), ("AUDNZD", 1.0), ("AUDJPY", 1.0)])
    out["JPY"] = _safe_avg([("AUDJPY", -1.0), ("EURJPY", -1.0), ("GBPJPY", -1.0)])
    out["CAD"] = _safe_avg([("USDCAD", -1.0), ("AUDCAD", -1.0), ("NZDCAD", -1.0)])
    out["NZD"] = _safe_avg([("AUDNZD", -1.0), ("EURNZD", -1.0), ("NZDCAD", 1.0)])
    out["CHF"] = _safe_avg([("USDCHF", -1.0), ("GBPCHF", -1.0)])
    for s in panel_closes.columns:
        out[f"z_{s}"] = z[s]
    return out


def load_peer_m15_closes_panel(
    symbols: Sequence[str] = ACTIVE_14_SYMBOLS,
    cache_dir: Optional[Path] = None,
    week_list: Optional[Sequence[int]] = None,
) -> pd.DataFrame:
    """
    Loads a causal M15 close-price panel across all requested pairs (`USDJPY` excluded).
    Uses precomputed causal parquet cache if provided, otherwise builds strictly
    causal M15 bars directly from raw parquet ticks for `week_list`.
    """
    closes: Dict[str, pd.Series] = {}
    for sym in symbols:
        s = sym.upper()
        if s == "USDJPY":
            continue
        if cache_dir is not None:
            p = cache_dir / f"{s}_full300_m15.parquet"
            if p.exists():
                df = pd.read_parquet(p, columns=["close"])
                idx = pd.to_datetime(df.index)
                if idx.tz is not None:
                    idx = idx.tz_localize(None)
                df.index = idx.as_unit("ms")
                closes[s] = df["close"]
                continue
        if week_list:
            raw_dir = ROOT_DIR / "data" / s
            ps = PIP_SIZES[s]
            parts = []
            for w in week_list:
                try:
                    t, _ = get_week_dataset(w, raw_dir=raw_dir, warmup_prev_weeks=0)
                    b = build_causal_time_bars(t, 15, ps)
                    if not b.empty:
                        parts.append(b[["close"]])
                except Exception:
                    continue
            if parts:
                df_c = pd.concat(parts).sort_index()
                df_c = df_c[~df_c.index.duplicated(keep="last")]
                df_c.index = pd.to_datetime(df_c.index).as_unit("ms")
                closes[s] = df_c["close"]
    if not closes:
        return pd.DataFrame()
    return pd.DataFrame(closes).sort_index().ffill()


def verify_multipair_truncation_causality(
    strat_inst: Any,
    target_symbol: str,
    peer_m15_panel: pd.DataFrame,
    weeks: Sequence[int],
    max_signals: int = 6,
) -> Dict[str, Any]:
    """
    Gate 0 Multi-Pair Truncation Audit: truncates BOTH `ticks` and `peer_m15_panel`
    strictly to `<= ticks['timestamp'][idx]` and verifies zero signal/SL/TP drift.
    """
    raw_dir = ROOT_DIR / "data" / target_symbol
    step = max(1, len(weeks) // 12)
    tested = 0
    violations = 0
    details: List[str] = []

    for w in weeks[::step]:
        try:
            ticks, meta = get_week_dataset(w, raw_dir=raw_dir, warmup_prev_weeks=2)
        except Exception:
            continue
        w_cnt = int(meta.get("warmup_tick_count", 0))
        if len(ticks) <= w_cnt + 200:
            continue
        # Pass peer history up to week end + extra prior 20 days for rolling factor warmup (tz-naive ms)
        t_start_ms = pd.to_datetime(int(ticks["timestamp"][0]) - 25 * 86400_000, unit="ms")
        t_end_ms = pd.to_datetime(int(ticks["timestamp"][-1]), unit="ms")
        peer_win = peer_m15_panel.loc[(peer_m15_panel.index >= t_start_ms) & (peer_m15_panel.index <= t_end_ms)]
        res = strat_inst.generate_signals_multipair(ticks, peer_win, target_symbol)
        sigs, sl_a, tp_a = res[0], res[1], res[2]
        nz = np.where(sigs[w_cnt:] != 0)[0] + w_cnt
        for idx in nz[: max(1, max_signals - tested)]:
            t_cut = pd.to_datetime(int(ticks["timestamp"][idx]), unit="ms")
            t_sub = ticks[: idx + 1]
            p_sub = peer_win.loc[peer_win.index <= t_cut]
            r2 = strat_inst.generate_signals_multipair(t_sub, p_sub, target_symbol)
            tested += 1
            if int(r2[0][idx]) != int(sigs[idx]) or abs(float(r2[1][idx]) - float(sl_a[idx])) > 1e-6 or abs(float(r2[2][idx]) - float(tp_a[idx])) > 1e-6:
                violations += 1
                details.append(f"w={w} idx={idx} full=({sigs[idx]},{sl_a[idx]:.1f},{tp_a[idx]:.1f}) trunc=({r2[0][idx]},{r2[1][idx]:.1f},{r2[2][idx]:.1f})")
            if tested >= max_signals:
                break
        if tested >= max_signals:
            break

    return {
        "tested_signals": tested,
        "violations": violations,
        "pass": bool(tested >= 1 and violations == 0),
        "details": details,
    }


def evaluate_multipair_partition_raw(
    strat_inst: Any,
    target_symbol: str,
    peer_m15_panel: pd.DataFrame,
    mode: str = "holdout",
    run_stress: bool = True,
) -> Dict[str, Any]:
    """
    Runs raw-tick subsequent-tick (`T_fill > T_signal`) simulation + optional
    5-Profile Broker Stress on `discovery_70` or `holdout_test_30` for a multi-pair strategy.
    """
    from scripts.certify_strategy import STRESS_PROFILES, _aggregate_stress_results

    split_name = "holdout_test_30" if mode == "holdout" else "discovery_70"
    weeks = get_complete_split_weeks(target_symbol, split_name)
    ps = PIP_SIZES[target_symbol]
    comm_p, slip_p = get_friction_pips(target_symbol)
    raw_dir = ROOT_DIR / "data" / target_symbol

    all_tr = []
    stress_lists: Dict[str, List[np.ndarray]] = {k: [] for k in STRESS_PROFILES}
    t0 = time.perf_counter()

    for w in weeks:
        try:
            ticks, meta = get_week_dataset(w, raw_dir=raw_dir, warmup_prev_weeks=2)
        except Exception:
            continue
        w_cnt = int(meta.get("warmup_tick_count", 0))
        if len(ticks) <= max(500, w_cnt):
            continue
        t_start = pd.to_datetime(int(ticks["timestamp"][0]) - 25 * 86400_000, unit="ms")
        t_end = pd.to_datetime(int(ticks["timestamp"][-1]), unit="ms")
        peer_win = peer_m15_panel.loc[(peer_m15_panel.index >= t_start) & (peer_m15_panel.index <= t_end)]
        res = strat_inst.generate_signals_multipair(ticks, peer_win, target_symbol)
        sigs, sl_a, tp_a = res[0], res[1], res[2]
        if not np.any(sigs != 0):
            continue
        min_ts = int(ticks["timestamp"][w_cnt]) if 0 < w_cnt < len(ticks) else 0
        tr = run_matching_loop(
            ticks=ticks, signals=sigs, pip_size=ps, sl_pips=sl_a, tp_pips=tp_a,
            use_slippage=True, close_at_end=True, commission_pips=comm_p,
            entry_slippage_pips=slip_p, min_entry_timestamp=min_ts,
            enforce_subsequent_tick=True,
        )
        if len(tr) > 0:
            all_tr.append(tr)
        if run_stress:
            stress_lists["BASELINE"].append(tr)
            ticks_15x = None
            for p_name, prof in STRESS_PROFILES.items():
                if p_name == "BASELINE":
                    continue
                if prof["spread_multiplier"] != 1.0:
                    if ticks_15x is None:
                        ticks_15x = ticks.copy()
                        mid = 0.5 * (ticks["bid"] + ticks["ask"])
                        hsp = 0.5 * (ticks["ask"] - ticks["bid"]) * prof["spread_multiplier"]
                        ticks_15x["bid"], ticks_15x["ask"] = mid - hsp, mid + hsp
                    t_in = ticks_15x
                else:
                    t_in = ticks
                cp, _ = get_friction_pips(target_symbol, dollar_per_lot=prof["commission_dollar_per_lot"])
                tr_p = run_matching_loop(
                    ticks=t_in, signals=sigs, pip_size=ps, sl_pips=sl_a, tp_pips=tp_a,
                    use_slippage=True, close_at_end=True, commission_pips=cp,
                    entry_slippage_pips=float(prof["entry_slippage_pips"]),
                    min_entry_timestamp=min_ts, enforce_subsequent_tick=True,
                )
                if len(tr_p) > 0:
                    stress_lists[p_name].append(tr_p)

    comb = np.concatenate(all_tr) if all_tr else np.empty(0)
    stress_res = _aggregate_stress_results(stress_lists) if (run_stress and len(comb) > 0) else {"survived_all_stress_profiles": False, "profiles": {}}
    return {
        "trades": comb,
        "stress": stress_res,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
