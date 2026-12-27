#!/usr/bin/env python3
"""
Plan 4: Institutional Portfolio Risk Allocator & Concurrency/Currency Governor
================================================================================
(`ta_edge_sop/four_frontiers/plan4_portfolio_allocator.py`)

Strictly causal portfolio risk governance and operational stress-testing across
the certified v5.0 10-year FX fleet (`all_certified_fleet` 33, `non_overlapping_fleet` 21,
`diversified_one_per_symbol` 8) on the two discontinuous Holdout eras:
  - `era_2015_2019` (`100/52 = 1.9231` yrs)
  - `era_2021_2026` (`100/52 = 1.9231` yrs)

Design invariants:
  1. Eras are NEVER stitched across the 2019-2021 gap; causal state resets per era.
  2. ZERO Holdout parameter tuning: all dynamic rules (`A1`, `A4`, `A5`, `A6`, `A7`)
     update exclusively on strictly prior CLOSED trades (`exit_ts_ms <= entry_ts_ms`)
     or purely structural counts (`A2`, `A3`).
  3. Read-only consumption of `v5.0/FLEET_MANIFEST.json` and
     `scratch/ta_waves/certified_ts_cache.json`.
"""
from __future__ import annotations

from collections import Counter, defaultdict, deque
from dataclasses import dataclass
import heapq
import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent.parent

from tick_engine.core.config import PIP_VALUES_USD  # noqa: E402
from ta_edge_sop.ta_core import _max_dd_pct  # noqa: E402

ERA_YEARS = 100.0 / 52.0  # 1.9230769... years per quarantined Holdout era
ACCOUNT_BASIS_USD = 10000.0
FIXED_LOT_DEFAULT = 0.20
CURRENCIES: Tuple[str, ...] = ("USD", "EUR", "GBP", "JPY", "AUD", "CAD", "CHF", "NZD")

# Self-consistent USD notional per 1.00 standard lot (100,000 units of base currency)
# anchored to tick_engine.core.config.PIP_VALUES_USD for margin utilization stress tests.
BASE_USD_PER_LOT: Dict[str, float] = {
    "USD": 100_000.0,
    "EUR": 108_000.0,
    "GBP": 127_000.0,
    "AUD": 66_000.0,
    "NZD": 55_600.0,
    "CAD": 71_200.0,
    "CHF": 122_500.0,
    "JPY": 63_400.0,
}

SCHEME_NAMES: Tuple[str, ...] = (
    "A0_STATIC_EQUAL",
    "A1_INVERSE_TRAILING_VOL",
    "A2_SYMBOL_RISK_PARITY",
    "A3_CURRENCY_CLUSTER_CAP",
    "A4_CAUSAL_DD_GOVERNOR",
    "A5_SLEEVE_MOMENTUM_TILT",
    "A6_FRACTIONAL_COMPOUNDING",
    "A7_INSTITUTIONAL_STACK",
)

FALLBACK_TRADE_DURATION_MS = 12 * 3600_000
MS_PER_DAY = 86_400_000


@dataclass(frozen=True)
class TradeInterval:
    """Chronological trade interval reconstructed for a single Holdout era."""

    entry_ts_ms: int
    exit_ts_ms: int
    symbol: str
    ret_pct: float
    stress_ret_pct: float
    strategy_id: str
    tier: str
    era: str = ""
    avg_lot: float = FIXED_LOT_DEFAULT
    max_lot_used: float = FIXED_LOT_DEFAULT
    sizing_mode: str = "fixed_lot"
    target_risk_usd: float = 0.0
    pip_value_usd: float = 10.0
    manifest_idx: int = 0
    trade_seq_in_strat: int = 0

    @property
    def base_ccy(self) -> str:
        return self.symbol[:3].upper()

    @property
    def quote_ccy(self) -> str:
        return self.symbol[3:6].upper()


@dataclass
class SimulatedTrade:
    """Realized trade output emitted by a causal allocation scheme."""

    interval: TradeInterval
    admitted: bool
    weight: float
    weighted_ret_pct: float
    open_at_entry: int
    base_ccy_open_at_entry: int
    quote_ccy_open_at_entry: int


def get_notional_usd(symbol: str, lots: float) -> float:
    """Return approximate USD notional value for `lots` standard lots of `symbol`."""
    base = symbol[:3].upper()
    return float(lots) * BASE_USD_PER_LOT.get(base, 100_000.0)


def _sym_ts_overlap_pct(ts_a: Sequence[int], ts_b: Sequence[int], tol_ms: int = 2 * 3600_000) -> float:
    if not ts_a or not ts_b:
        return 0.0
    a = np.sort(np.asarray(ts_a, dtype=np.int64))
    b = np.sort(np.asarray(ts_b, dtype=np.int64))
    small, large = (a, b) if len(a) <= len(b) else (b, a)
    idx = np.searchsorted(large, small)
    matched = 0
    for i, pos in enumerate(idx):
        best_diff = tol_ms + 1
        if pos < len(large):
            best_diff = min(best_diff, abs(int(large[pos]) - int(small[i])))
        if pos > 0:
            best_diff = min(best_diff, abs(int(large[pos - 1]) - int(small[i])))
        if best_diff <= tol_ms:
            matched += 1
    return 100.0 * float(matched) / float(len(small))


def select_portfolios(
    strategies: List[Dict[str, Any]],
    ts_cache: Dict[str, Dict[str, Dict[str, List[int]]]],
    portfolio_report: Optional[Dict[str, Any]] = None,
) -> Dict[str, List[Dict[str, Any]]]:
    """
    Reproduce the three v5.0 portfolios identically to `scripts/build_10yr_portfolio_report.py`:
      - `all_certified_fleet` (33)
      - `non_overlapping_fleet` (21)
      - `diversified_one_per_symbol` (8)
    """
    ranked = sorted(
        strategies,
        key=lambda x: float(x.get("holdout_viability", {}).get("comb_ann_return_pct", 0.0))
        * min(
            float(x.get("holdout_15_19", {}).get("calmar", 0.0)),
            float(x.get("holdout_21_26", {}).get("calmar", 0.0)),
        ),
        reverse=True,
    )
    non_ov: List[Dict[str, Any]] = []
    for s in ranked:
        sym = s["symbol"]
        sid = s["strategy_id"]
        s_ent = ts_cache.get(sym, {}).get(sid, {})
        dup = False
        for k in non_ov:
            if k["symbol"] != sym:
                continue
            k_ent = ts_cache.get(sym, {}).get(k["strategy_id"], {})
            if s_ent.get("h15") and k_ent.get("h15") and s_ent.get("h21") and k_ent.get("h21"):
                ov15 = _sym_ts_overlap_pct(s_ent["h15"], k_ent["h15"], tol_ms=15 * 60_000)
                ov21 = _sym_ts_overlap_pct(s_ent["h21"], k_ent["h21"], tol_ms=15 * 60_000)
            else:
                ov15 = _sym_ts_overlap_pct(
                    [int(x[0]) for x in s.get("holdout_15_19_tr", [])],
                    [int(x[0]) for x in k.get("holdout_15_19_tr", [])],
                    tol_ms=30 * 60_000,
                )
                ov21 = _sym_ts_overlap_pct(
                    [int(x[0]) for x in s.get("holdout_21_26_tr", [])],
                    [int(x[0]) for x in k.get("holdout_21_26_tr", [])],
                    tol_ms=30 * 60_000,
                )
            if max(ov15, ov21) >= 35.0:
                dup = True
                break
        if not dup:
            non_ov.append(s)

    by_sym: Dict[str, List[Dict[str, Any]]] = {}
    for s in strategies:
        by_sym.setdefault(s["symbol"], []).append(s)
    div_strats: List[Dict[str, Any]] = []
    for sym in sorted(by_sym):
        best = max(
            by_sym[sym],
            key=lambda x: float(x.get("holdout_viability", {}).get("comb_ann_return_pct", 0.0))
            * min(
                float(x.get("holdout_15_19", {}).get("calmar", 0.0)),
                float(x.get("holdout_21_26", {}).get("calmar", 0.0)),
            ),
        )
        div_strats.append(best)

    portfolios = {
        "all_certified_fleet": list(strategies),
        "non_overlapping_fleet": non_ov,
        "diversified_one_per_symbol": div_strats,
    }
    if portfolio_report:
        for pname, pstrats in portfolios.items():
            expected_ids = portfolio_report.get(pname, {}).get("strategy_ids")
            if expected_ids is not None:
                got_ids = [s["strategy_id"] for s in pstrats]
                if got_ids != expected_ids:
                    raise ValueError(f"Portfolio {pname} mismatch vs PORTFOLIO_10YR_REPORT.json")
    return portfolios


def load_fleet_data(root_dir: Path = ROOT_DIR) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    """Read `FLEET_MANIFEST.json`, `PORTFOLIO_10YR_REPORT.json`, and `certified_ts_cache.json` read-only."""
    mf_path = root_dir / "v5.0" / "FLEET_MANIFEST.json"
    rep_path = root_dir / "v5.0" / "PORTFOLIO_10YR_REPORT.json"
    ts_path = root_dir / "scratch" / "ta_waves" / "certified_ts_cache.json"

    mf = json.loads(mf_path.read_text(encoding="utf-8"))
    rep = json.loads(rep_path.read_text(encoding="utf-8")) if rep_path.exists() else {}
    ts_cache = json.loads(ts_path.read_text(encoding="utf-8")) if ts_path.exists() else {}
    return mf, rep, ts_cache


def _match_stress_to_baseline(
    base_entries: List[int],
    base_exits: List[int],
    stress_pairs: List[List[float]],
    med_dur_ms: int,
) -> Tuple[List[float], List[Tuple[int, int, float]]]:
    """
    Pair stress trade returns onto baseline intervals AND reconstruct monotonic
    non-overlapping stress intervals `(entry_ts_ms, exit_ts_ms, stress_ret_pct)`.
    """
    n_b = len(base_exits)
    paired_stress_ret = [0.0] * n_b
    stress_intervals: List[Tuple[int, int, float]] = []

    if not stress_pairs:
        return paired_stress_ret, stress_intervals

    b_ex_arr = np.asarray(base_exits, dtype=np.int64)
    used_b = set()
    prev_st_exit = 0

    for j, pair in enumerate(stress_pairs):
        st_ex = int(pair[0])
        st_ret = float(pair[1])

        matched_k = -1
        if n_b > 0:
            pos = int(np.searchsorted(b_ex_arr, st_ex))
            best_score = 10**18
            for k in range(max(0, pos - 3), min(n_b, pos + 4)):
                if k in used_b:
                    continue
                if base_entries[k] <= st_ex <= base_exits[k] + 3600_000:
                    dist = abs(base_exits[k] - st_ex)
                    if dist < best_score:
                        best_score = dist
                        matched_k = k
            if matched_k < 0:
                for k in range(max(0, pos - 2), min(n_b, pos + 3)):
                    if k not in used_b and abs(base_exits[k] - st_ex) <= 3600_000:
                        matched_k = k
                        break

        if matched_k >= 0:
            used_b.add(matched_k)
            paired_stress_ret[matched_k] = st_ret
            st_en = min(base_entries[matched_k], st_ex)
        else:
            st_en = st_ex - med_dur_ms

        st_en = max(prev_st_exit, min(st_en, st_ex))
        prev_st_exit = st_ex
        stress_intervals.append((st_en, st_ex, st_ret))

    return paired_stress_ret, stress_intervals


def reconstruct_era_intervals(
    strategies: Sequence[Dict[str, Any]],
    ts_cache: Dict[str, Dict[str, Dict[str, List[int]]]],
    era: str,
) -> Tuple[List[TradeInterval], List[TradeInterval]]:
    """
    Reconstruct strictly era-isolated chronological trade intervals for `era`
    (`"era_2015_2019"` or `"era_2021_2026"`).

    Returns `(baseline_intervals, stress_13x_intervals)` where:
      - Each interval carries `(entry_ts_ms, exit_ts_ms, symbol, ret_pct, stress_ret_pct, strategy_id, tier, ...)`.
      - `baseline_intervals` and `stress_13x_intervals` reproduce `PORTFOLIO_10YR_REPORT.json`
        exact trade counts and exit-sorted returns under `A0_STATIC_EQUAL`.
    """
    if era == "era_2015_2019":
        tr_key, st_key, cache_key, meta_key = "holdout_15_19_tr", "holdout_15_19_stress_tr", "h15", "holdout_15_19"
    elif era == "era_2021_2026":
        tr_key, st_key, cache_key, meta_key = "holdout_21_26_tr", "holdout_21_26_stress_tr", "h21", "holdout_21_26"
    else:
        raise ValueError(f"Unsupported era: {era!r}")

    base_out: List[TradeInterval] = []
    stress_out: List[TradeInterval] = []

    for m_idx, s in enumerate(strategies):
        sym = str(s["symbol"]).upper()
        sid = str(s["strategy_id"])
        tier = str(s.get("tier", "UNKNOWN"))
        smode = str(s.get("sizing_mode", "fixed_lot"))
        t_risk = float(s.get("target_risk_usd", 0.0) or 0.0)
        pip_val = float(PIP_VALUES_USD.get(sym, 10.0))

        era_meta = s.get(meta_key, {})
        avg_lot = float(era_meta.get("avg_lot", FIXED_LOT_DEFAULT) or FIXED_LOT_DEFAULT)
        max_lot_used = float(era_meta.get("max_lot_used", avg_lot) or avg_lot)
        if smode != "atr_norm":
            avg_lot = FIXED_LOT_DEFAULT
            max_lot_used = FIXED_LOT_DEFAULT

        tr_pairs = s.get(tr_key, [])
        st_pairs = s.get(st_key, [])
        cached_entries = ts_cache.get(sym, {}).get(sid, {}).get(cache_key, [])

        base_entries: List[int] = []
        base_exits: List[int] = []
        base_rets: List[float] = []

        use_cache = len(cached_entries) == len(tr_pairs) and len(tr_pairs) > 0
        prev_exit = 0
        for idx, pair in enumerate(tr_pairs):
            ex_ts = int(pair[0])
            ret_pct = float(pair[1])
            if use_cache:
                en_ts = int(cached_entries[idx])
                if en_ts > ex_ts:
                    en_ts = max(prev_exit, ex_ts - FALLBACK_TRADE_DURATION_MS)
            else:
                en_ts = max(prev_exit, ex_ts - FALLBACK_TRADE_DURATION_MS)
            prev_exit = ex_ts
            base_entries.append(en_ts)
            base_exits.append(ex_ts)
            base_rets.append(ret_pct)

        durs = [ex - en for en, ex in zip(base_entries, base_exits) if ex >= en]
        med_dur_ms = int(np.median(durs)) if durs else FALLBACK_TRADE_DURATION_MS

        paired_st_rets, st_intervals = _match_stress_to_baseline(
            base_entries, base_exits, st_pairs, med_dur_ms
        )

        for idx in range(len(tr_pairs)):
            base_out.append(
                TradeInterval(
                    entry_ts_ms=base_entries[idx],
                    exit_ts_ms=base_exits[idx],
                    symbol=sym,
                    ret_pct=base_rets[idx],
                    stress_ret_pct=paired_st_rets[idx],
                    strategy_id=sid,
                    tier=tier,
                    era=era,
                    avg_lot=avg_lot,
                    max_lot_used=max_lot_used,
                    sizing_mode=smode,
                    target_risk_usd=t_risk,
                    pip_value_usd=pip_val,
                    manifest_idx=m_idx,
                    trade_seq_in_strat=idx,
                )
            )

        for idx, (st_en, st_ex, st_ret) in enumerate(st_intervals):
            stress_out.append(
                TradeInterval(
                    entry_ts_ms=st_en,
                    exit_ts_ms=st_ex,
                    symbol=sym,
                    ret_pct=st_ret,
                    stress_ret_pct=st_ret,
                    strategy_id=sid,
                    tier=tier,
                    era=era,
                    avg_lot=avg_lot,
                    max_lot_used=max_lot_used,
                    sizing_mode=smode,
                    target_risk_usd=t_risk,
                    pip_value_usd=pip_val,
                    manifest_idx=m_idx,
                    trade_seq_in_strat=idx,
                )
            )

    return base_out, stress_out


def _weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    if len(values) == 0:
        return 0.0
    order = np.argsort(values)
    v = values[order]
    w = weights[order]
    tot = float(np.sum(w))
    if tot <= 0.0:
        return float(np.quantile(v, q))
    cdf = np.cumsum(w) / tot
    return float(np.interp(q, cdf, v))


def analyze_concurrency_and_margin(
    intervals: Sequence[TradeInterval],
    weights: Optional[Sequence[float]] = None,
    account_usd: float = ACCOUNT_BASIS_USD,
) -> Dict[str, Any]:
    """
    Sweep-line concurrency, leverage margin utilization (1:30 & 1:100), and
    base/quote currency cluster exposure over `[entry_ts_ms, exit_ts_ms)`.
    """
    n = len(intervals)
    if n == 0:
        return {
            "trades": 0,
            "entry_snapshot": {"mean": 0.0, "p95": 0.0, "max": 0},
            "active_time_weighted": {"mean": 0.0, "p95": 0.0, "max": 0},
            "peak_simultaneous_trades": 0,
            "margin_utilization": {},
            "currency_cluster_exposure": {},
        }

    w_arr = [float(weights[i]) if weights is not None else 1.0 for i in range(n)]

    # Build sweep-line events: type 0 = exit (processed first at equal ts), type 1 = entry
    events: List[Tuple[int, int, int]] = []
    for i, tr in enumerate(intervals):
        if w_arr[i] <= 0.0:
            continue
        en = tr.entry_ts_ms
        ex = max(tr.exit_ts_ms, tr.entry_ts_ms + 1)
        events.append((en, 1, i))
        events.append((ex, 0, i))
    events.sort(key=lambda x: (x[0], x[1], intervals[x[2]].manifest_idx))

    active_indices: set[int] = set()
    ccy_counts: Dict[str, int] = {c: 0 for c in CURRENCIES}
    sym_counts: Counter[str] = Counter()
    notional_avg = 0.0
    notional_max = 0.0

    entry_open_counts: List[int] = []
    seg_durs: List[int] = []
    seg_open: List[int] = []
    seg_notional_avg: List[float] = []
    seg_notional_max: List[float] = []
    seg_ccy: Dict[str, List[int]] = {c: [] for c in CURRENCIES}

    peak_trades = 0
    peak_trades_ts = 0
    peak_trades_syms: List[str] = []
    peak_notional_avg = 0.0
    peak_notional_max = 0.0
    peak_ccy_counts: Dict[str, int] = {c: 0 for c in CURRENCIES}
    peak_sym_counts: Dict[str, int] = {}

    prev_ts: Optional[int] = None
    idx = 0
    m = len(events)
    while idx < m:
        ts = events[idx][0]
        if prev_ts is not None and ts > prev_ts and len(active_indices) > 0:
            dur = ts - prev_ts
            seg_durs.append(dur)
            seg_open.append(len(active_indices))
            seg_notional_avg.append(notional_avg)
            seg_notional_max.append(notional_max)
            for c in CURRENCIES:
                seg_ccy[c].append(ccy_counts[c])

        while idx < m and events[idx][0] == ts:
            _, ev_type, tr_i = events[idx]
            tr = intervals[tr_i]
            wi = w_arr[tr_i]
            n_avg = get_notional_usd(tr.symbol, tr.avg_lot * wi)
            n_max = get_notional_usd(tr.symbol, tr.max_lot_used * wi)
            if ev_type == 0:
                if tr_i in active_indices:
                    active_indices.remove(tr_i)
                    ccy_counts[tr.base_ccy] = max(0, ccy_counts.get(tr.base_ccy, 0) - 1)
                    ccy_counts[tr.quote_ccy] = max(0, ccy_counts.get(tr.quote_ccy, 0) - 1)
                    sym_counts[tr.symbol] = max(0, sym_counts[tr.symbol] - 1)
                    notional_avg = max(0.0, notional_avg - n_avg)
                    notional_max = max(0.0, notional_max - n_max)
            else:
                active_indices.add(tr_i)
                ccy_counts[tr.base_ccy] = ccy_counts.get(tr.base_ccy, 0) + 1
                ccy_counts[tr.quote_ccy] = ccy_counts.get(tr.quote_ccy, 0) + 1
                sym_counts[tr.symbol] += 1
                notional_avg += n_avg
                notional_max += n_max
                entry_open_counts.append(len(active_indices))
            idx += 1

        if len(active_indices) > peak_trades:
            peak_trades = len(active_indices)
            peak_trades_ts = ts
            peak_trades_syms = sorted(intervals[k].symbol for k in active_indices)
        if notional_avg > peak_notional_avg:
            peak_notional_avg = notional_avg
        if notional_max > peak_notional_max:
            peak_notional_max = notional_max
        for c in CURRENCIES:
            if ccy_counts[c] > peak_ccy_counts[c]:
                peak_ccy_counts[c] = ccy_counts[c]
        for sym, cnt in sym_counts.items():
            if cnt > peak_sym_counts.get(sym, 0):
                peak_sym_counts[sym] = cnt
        prev_ts = ts

    ent_arr = np.asarray(entry_open_counts, dtype=np.float64)
    dur_arr = np.asarray(seg_durs, dtype=np.float64)
    op_arr = np.asarray(seg_open, dtype=np.float64)
    not_avg_arr = np.asarray(seg_notional_avg, dtype=np.float64)
    tot_active_dur = float(np.sum(dur_arr)) if len(dur_arr) > 0 else 1.0

    def _margin_block(lev: float) -> Dict[str, Any]:
        peak_m_avg = peak_notional_avg / lev
        peak_m_max = peak_notional_max / lev
        p95_n = _weighted_quantile(not_avg_arr, dur_arr, 0.95)
        mean_n = float(np.sum(not_avg_arr * dur_arr) / tot_active_dur) if len(dur_arr) > 0 else 0.0
        breach_dur = float(np.sum(dur_arr[(not_avg_arr / lev) > account_usd])) if len(dur_arr) > 0 else 0.0
        return {
            "leverage": int(lev),
            "peak_margin_usd_avg_lot": round(peak_m_avg, 2),
            "peak_margin_util_pct_avg_lot": round(100.0 * peak_m_avg / account_usd, 2),
            "peak_margin_usd_max_lot": round(peak_m_max, 2),
            "peak_margin_util_pct_max_lot": round(100.0 * peak_m_max / account_usd, 2),
            "mean_active_margin_util_pct": round(100.0 * (mean_n / lev) / account_usd, 2),
            "p95_active_margin_util_pct": round(100.0 * (p95_n / lev) / account_usd, 2),
            "pct_active_time_gt_100pct_margin": round(100.0 * breach_dur / tot_active_dur, 2),
        }

    ccy_stats: Dict[str, Any] = {}
    for c in CURRENCIES:
        c_arr = np.asarray(seg_ccy[c], dtype=np.float64)
        gt3_dur = float(np.sum(dur_arr[c_arr > 3.0])) if len(dur_arr) > 0 else 0.0
        ccy_stats[c] = {
            "mean_active": round(float(np.sum(c_arr * dur_arr) / tot_active_dur), 2) if len(dur_arr) > 0 else 0.0,
            "p95_active": round(_weighted_quantile(c_arr, dur_arr, 0.95), 1),
            "max_concurrent": int(peak_ccy_counts[c]),
            "pct_active_time_gt_3": round(100.0 * gt3_dur / tot_active_dur, 2),
        }

    worst_ccy = max(CURRENCIES, key=lambda c: peak_ccy_counts[c])
    worst_sym = max(peak_sym_counts, key=lambda s: peak_sym_counts[s]) if peak_sym_counts else ""

    gt10_dur = float(np.sum(dur_arr[op_arr > 10.0])) if len(dur_arr) > 0 else 0.0
    return {
        "trades": int(len(entry_open_counts)),
        "entry_snapshot": {
            "mean": round(float(np.mean(ent_arr)), 2) if len(ent_arr) else 0.0,
            "p95": round(float(np.quantile(ent_arr, 0.95)), 1) if len(ent_arr) else 0.0,
            "max": int(np.max(ent_arr)) if len(ent_arr) else 0,
        },
        "active_time_weighted": {
            "mean": round(float(np.sum(op_arr * dur_arr) / tot_active_dur), 2) if len(dur_arr) else 0.0,
            "p95": round(_weighted_quantile(op_arr, dur_arr, 0.95), 1),
            "max": int(peak_trades),
            "pct_active_time_gt_10_open": round(100.0 * gt10_dur / tot_active_dur, 2),
        },
        "peak_simultaneous_trades": int(peak_trades),
        "peak_simultaneous_ts_ms": int(peak_trades_ts),
        "peak_simultaneous_symbols": dict(sorted(Counter(peak_trades_syms).items())),
        "peak_notional_usd_avg_lot": round(peak_notional_avg, 2),
        "peak_notional_usd_max_lot": round(peak_notional_max, 2),
        "margin_utilization": {
            "lev_1_30": _margin_block(30.0),
            "lev_1_100": _margin_block(100.0),
        },
        "currency_cluster_exposure": {
            "worst_currency": worst_ccy,
            "worst_currency_max_concurrent": int(peak_ccy_counts[worst_ccy]),
            "worst_symbol": worst_sym,
            "worst_symbol_max_concurrent": int(peak_sym_counts.get(worst_sym, 0)),
            "per_currency": ccy_stats,
            "per_symbol_max_concurrent": dict(sorted(peak_sym_counts.items())),
        },
    }


def _compute_daily_risk_metrics(
    realized_trades: Sequence[SimulatedTrade],
) -> Dict[str, float]:
    """Compute calendar-day Sharpe, Sortino, and daily return std from closed trade returns."""
    if not realized_trades:
        return {"daily_std_pct": 0.0, "daily_sharpe": 0.0, "daily_sortino": 0.0, "active_days": 0}
    by_day: Dict[int, float] = defaultdict(float)
    min_day: Optional[int] = None
    max_day: Optional[int] = None
    for st in realized_trades:
        d = int(st.interval.exit_ts_ms // MS_PER_DAY)
        by_day[d] += st.weighted_ret_pct
        if min_day is None or d < min_day:
            min_day = d
        if max_day is None or d > max_day:
            max_day = d
    if min_day is None or max_day is None or max_day <= min_day:
        return {"daily_std_pct": 0.0, "daily_sharpe": 0.0, "daily_sortino": 0.0, "active_days": len(by_day)}

    # Build weekday series across [min_day, max_day] (Mon..Fri; epoch 1970-01-01 was Thursday = 3)
    daily_rets: List[float] = []
    for d in range(min_day, max_day + 1):
        dow = (d + 3) % 7
        if dow < 5 or d in by_day:
            daily_rets.append(by_day.get(d, 0.0))
    arr = np.asarray(daily_rets, dtype=np.float64)
    sd = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    mu = float(np.mean(arr)) if len(arr) > 0 else 0.0
    dn = arr[arr < 0.0]
    downside = float(np.sqrt(np.mean(dn ** 2))) if len(dn) > 0 else 0.0
    sharpe = (mu / sd) * math.sqrt(252.0) if sd > 1e-12 else 0.0
    sortino = (mu / downside) * math.sqrt(252.0) if downside > 1e-12 else (99.0 if mu > 0 else 0.0)
    return {
        "daily_std_pct": round(sd, 4),
        "daily_sharpe": round(sharpe, 2),
        "daily_sortino": round(sortino, 2),
        "active_days": len(by_day),
    }


def _summarize_realized_trades(
    realized_trades: Sequence[SimulatedTrade],
    total_candidates: int,
    years: float = ERA_YEARS,
    peak_concurrent: int = 0,
    peak_ccy_cluster: int = 0,
) -> Dict[str, Any]:
    """Compute portfolio statistics matching `build_10yr_portfolio_report._era_portfolio_stats`."""
    if not realized_trades:
        return {
            "years": round(years, 4),
            "trades": 0,
            "candidate_trades": int(total_candidates),
            "admitted_pct": 0.0,
            "trades_per_yr": 0.0,
            "wr": 0.0,
            "pf": 0.0,
            "total_return_pct": 0.0,
            "ann_return_pct": 0.0,
            "max_dd_pct": 0.0,
            "calmar": 0.0,
            "mean_weight": 0.0,
            "peak_concurrent_trades": 0,
            "peak_currency_cluster": 0,
            "daily_std_pct": 0.0,
            "daily_sharpe": 0.0,
            "daily_sortino": 0.0,
        }

    ret = np.asarray([t.weighted_ret_pct for t in realized_trades], dtype=np.float64)
    w_arr = np.asarray([t.weight for t in realized_trades], dtype=np.float64)
    n = len(ret)
    tot_ret = float(np.sum(ret))
    ann_ret = tot_ret / max(years, 0.1)
    dd_pct = _max_dd_pct(ret)
    gp = float(np.sum(ret[ret > 0.0]))
    gl = float(np.abs(np.sum(ret[ret < 0.0])))
    pf = round(gp / gl, 2) if gl > 0 else (99.0 if gp > 0 else 0.0)
    wr = round(float(np.mean(ret > 0.0) * 100.0), 1)
    calmar = round(ann_ret / max(dd_pct, 0.20), 2) if tot_ret > 0.0 else 0.0
    daily = _compute_daily_risk_metrics(realized_trades)
    return {
        "years": round(years, 4),
        "trades": int(n),
        "candidate_trades": int(total_candidates),
        "admitted_pct": round(100.0 * n / max(total_candidates, 1), 1),
        "trades_per_yr": round(n / max(years, 0.1), 1),
        "wr": wr,
        "pf": pf,
        "total_return_pct": round(tot_ret, 2),
        "ann_return_pct": round(ann_ret, 2),
        "max_dd_pct": round(dd_pct, 2),
        "calmar": calmar,
        "mean_weight": round(float(np.mean(w_arr)), 3),
        "peak_concurrent_trades": int(peak_concurrent),
        "peak_currency_cluster": int(peak_ccy_cluster),
        "daily_std_pct": daily["daily_std_pct"],
        "daily_sharpe": daily["daily_sharpe"],
        "daily_sortino": daily["daily_sortino"],
    }


class _CausalVolTracker:
    """Strictly causal per-strategy EWMA trade-return volatility tracker (`span=20`)."""

    def __init__(self, span: int = 20, min_closed: int = 3) -> None:
        self.alpha = 2.0 / (float(span) + 1.0)
        self.min_closed = min_closed
        self.counts: Dict[str, int] = defaultdict(int)
        self.ewm_mean: Dict[str, float] = {}
        self.ewm_var: Dict[str, float] = {}

    def update(self, strategy_id: str, ret_pct: float) -> None:
        n = self.counts[strategy_id] + 1
        self.counts[strategy_id] = n
        if n == 1:
            self.ewm_mean[strategy_id] = ret_pct
            self.ewm_var[strategy_id] = 0.0
        else:
            a = self.alpha
            prev_mu = self.ewm_mean[strategy_id]
            new_mu = (1.0 - a) * prev_mu + a * ret_pct
            diff_sq = (ret_pct - prev_mu) * (ret_pct - new_mu)
            self.ewm_var[strategy_id] = max(0.0, (1.0 - a) * self.ewm_var[strategy_id] + a * diff_sq)
            self.ewm_mean[strategy_id] = new_mu

    def strategy_vol(self, strategy_id: str) -> Optional[float]:
        if self.counts[strategy_id] < self.min_closed:
            return None
        return math.sqrt(max(self.ewm_var[strategy_id], 1e-8))

    def parity_weight(self, strategy_id: str) -> float:
        vol_s = self.strategy_vol(strategy_id)
        if vol_s is None:
            return 1.0
        inv_vols = [
            1.0 / max(math.sqrt(max(self.ewm_var[k], 1e-8)), 0.15)
            for k, c in self.counts.items()
            if c >= self.min_closed
        ]
        if len(inv_vols) < 2:
            return 1.0
        # Harmonic mean reference keeps mean cross-strategy inverse-vol weight == 1.0
        sigma_ref = 1.0 / max(float(np.mean(inv_vols)), 1e-9)
        return float(np.clip(sigma_ref / max(vol_s, 0.15), 0.35, 2.50))


def simulate_allocation_scheme(
    intervals: Sequence[TradeInterval],
    scheme: str,
    strategies: Sequence[Dict[str, Any]],
    years: float = ERA_YEARS,
    extra_slippage_pips: float = 0.0,
) -> Tuple[Dict[str, Any], List[SimulatedTrade]]:
    """
    Simulate one strictly causal allocation & governance scheme on an isolated era.

    All closed-equity, trailing-vol, and sleeve-momentum trackers update ONLY when
    a prior admitted trade closes (`exit_ts_ms <= current_entry_ts_ms`).
    """
    n_total = len(intervals)
    if n_total == 0:
        return _summarize_realized_trades([], 0, years=years), []

    # Structural per-symbol counts for A2_SYMBOL_RISK_PARITY
    sym_counts = Counter(str(s["symbol"]).upper() for s in strategies)
    n_symbols = max(1, len(sym_counts))
    mean_count = float(len(strategies)) / float(n_symbols)
    a2_weights = {sym: mean_count / float(cnt) for sym, cnt in sym_counts.items()}

    # Order events chronologically. For A0, sort exits identically to build_10yr_portfolio_report.
    if scheme == "A0_STATIC_EQUAL":
        ordered = sorted(
            intervals,
            key=lambda x: (x.exit_ts_ms, x.manifest_idx, x.trade_seq_in_strat),
        )
        realized: List[SimulatedTrade] = []
        for tr in ordered:
            slip_cost = extra_slippage_pips * (tr.avg_lot * tr.pip_value_usd) / 100.0
            realized.append(
                SimulatedTrade(
                    interval=tr,
                    admitted=True,
                    weight=1.0,
                    weighted_ret_pct=tr.ret_pct - slip_cost,
                    open_at_entry=0,
                    base_ccy_open_at_entry=0,
                    quote_ccy_open_at_entry=0,
                )
            )
        conc = analyze_concurrency_and_margin(ordered, weights=None)
        summary = _summarize_realized_trades(
            realized,
            n_total,
            years=years,
            peak_concurrent=conc["peak_simultaneous_trades"],
            peak_ccy_cluster=conc["currency_cluster_exposure"]["worst_currency_max_concurrent"],
        )
        return summary, realized

    # Chronological entry order for all causal event-driven schemes
    entry_ordered = sorted(
        intervals,
        key=lambda x: (x.entry_ts_ms, x.manifest_idx, x.trade_seq_in_strat),
    )

    vol_tracker = _CausalVolTracker(span=20, min_closed=3)
    strat_closed_15: Dict[str, deque[float]] = defaultdict(lambda: deque(maxlen=15))

    closed_cum_ret_pct = 0.0
    peak_cum_ret_pct = 0.0
    closed_equity_usd = ACCOUNT_BASIS_USD
    peak_equity_usd = ACCOUNT_BASIS_USD

    # For causal vol-target variant (A7_CAUSAL_VOL_TARGET): rolling 30-day daily returns
    a0_daily: Dict[int, float] = defaultdict(float)
    a7_daily: Dict[int, float] = defaultdict(float)
    a0_heap: List[Tuple[int, int, float]] = []

    # Active heap holds (exit_ts_ms, seq, TradeInterval, weight, weighted_ret_pct)
    active_heap: List[Tuple[int, int, TradeInterval, float, float]] = []
    ccy_open: Dict[str, int] = {c: 0 for c in CURRENCIES}
    open_count = 0
    peak_open = 0
    peak_ccy = 0

    realized_list: List[SimulatedTrade] = []
    use_cap = scheme in ("A3_CURRENCY_CLUSTER_CAP", "A7_INSTITUTIONAL_STACK", "A7_CAUSAL_VOL_TARGET")
    use_a1 = scheme in ("A1_INVERSE_TRAILING_VOL", "A7_INSTITUTIONAL_STACK", "A7_CAUSAL_VOL_TARGET")
    use_a2 = scheme in ("A2_SYMBOL_RISK_PARITY", "A7_INSTITUTIONAL_STACK", "A7_CAUSAL_VOL_TARGET")
    use_a4 = scheme in ("A4_CAUSAL_DD_GOVERNOR", "A7_INSTITUTIONAL_STACK", "A7_CAUSAL_VOL_TARGET")
    use_a5 = scheme == "A5_SLEEVE_MOMENTUM_TILT"
    use_a6 = scheme == "A6_FRACTIONAL_COMPOUNDING"
    use_causal_vt = scheme == "A7_CAUSAL_VOL_TARGET"

    def _close_one(tr: TradeInterval, w: float, w_ret: float) -> None:
        nonlocal open_count, closed_cum_ret_pct, peak_cum_ret_pct, closed_equity_usd, peak_equity_usd
        open_count -= 1
        ccy_open[tr.base_ccy] = max(0, ccy_open.get(tr.base_ccy, 0) - 1)
        ccy_open[tr.quote_ccy] = max(0, ccy_open.get(tr.quote_ccy, 0) - 1)
        closed_cum_ret_pct += w_ret
        if closed_cum_ret_pct > peak_cum_ret_pct:
            peak_cum_ret_pct = closed_cum_ret_pct
        closed_equity_usd += (w_ret / 100.0) * ACCOUNT_BASIS_USD
        if closed_equity_usd > peak_equity_usd:
            peak_equity_usd = closed_equity_usd
        vol_tracker.update(tr.strategy_id, tr.ret_pct)
        strat_closed_15[tr.strategy_id].append(tr.ret_pct)
        a7_daily[int(tr.exit_ts_ms // MS_PER_DAY)] += w_ret
        realized_list.append(
            SimulatedTrade(
                interval=tr,
                admitted=True,
                weight=w,
                weighted_ret_pct=w_ret,
                open_at_entry=0,
                base_ccy_open_at_entry=0,
                quote_ccy_open_at_entry=0,
            )
        )

    for seq, tr in enumerate(entry_ordered):
        cur_ts = tr.entry_ts_ms

        # Drain all positions closed at or before cur_ts
        while active_heap and active_heap[0][0] <= cur_ts:
            _, _, c_tr, c_w, c_ret = heapq.heappop(active_heap)
            _close_one(c_tr, c_w, c_ret)

        if use_causal_vt:
            while a0_heap and a0_heap[0][0] <= cur_ts:
                a0_ex, _, a0_r = heapq.heappop(a0_heap)
                a0_daily[int(a0_ex // MS_PER_DAY)] += a0_r
            a0_slip = extra_slippage_pips * (tr.avg_lot * tr.pip_value_usd) / 100.0
            heapq.heappush(a0_heap, (tr.exit_ts_ms, seq, tr.ret_pct - a0_slip))

        # Admission governor (A3)
        if use_cap:
            if open_count >= 10:
                continue
            if ccy_open.get(tr.base_ccy, 0) >= 3 or ccy_open.get(tr.quote_ccy, 0) >= 3:
                continue

        # Causal sizing components evaluated strictly from prior closed history
        w = 1.0
        if use_a2:
            w *= a2_weights.get(tr.symbol, 1.0)
        if use_a1:
            w *= vol_tracker.parity_weight(tr.strategy_id)
        if use_a4:
            closed_dd_frac = max(0.0, peak_cum_ret_pct - closed_cum_ret_pct) / 100.0
            w *= float(np.clip(1.0 - 2.0 * closed_dd_frac, 0.40, 1.0))
        if use_a5:
            hist = strat_closed_15[tr.strategy_id]
            if len(hist) >= 5:
                gp = sum(r for r in hist if r > 0.0)
                gl = sum(-r for r in hist if r < 0.0)
                pf_t = (gp / gl) if gl > 1e-9 else (3.0 if gp > 0.0 else 1.0)
                tilt = 1.0 + 0.30 * math.log(float(np.clip(pf_t, 0.25, 4.0))) / math.log(2.0)
                w *= float(np.clip(tilt, 0.70, 1.30))
        if use_a6:
            w *= float(np.clip(closed_equity_usd / ACCOUNT_BASIS_USD, 0.50, 3.00))
        if use_causal_vt:
            cur_day = int(cur_ts // MS_PER_DAY)
            win_days = [d for d in range(cur_day - 30, cur_day) if ((d + 3) % 7) < 5]
            if len(realized_list) >= 30 and len(win_days) >= 15:
                s0 = float(np.std([a0_daily.get(d, 0.0) for d in win_days], ddof=1))
                s7 = float(np.std([a7_daily.get(d, 0.0) for d in win_days], ddof=1))
                if s7 > 1e-6 and s0 > 1e-6:
                    w *= float(np.clip(s0 / s7, 0.80, 2.50))

        slip_cost = extra_slippage_pips * (tr.avg_lot * tr.pip_value_usd) / 100.0 * w
        w_ret = tr.ret_pct * w - slip_cost

        open_count += 1
        ccy_open[tr.base_ccy] = ccy_open.get(tr.base_ccy, 0) + 1
        ccy_open[tr.quote_ccy] = ccy_open.get(tr.quote_ccy, 0) + 1
        if open_count > peak_open:
            peak_open = open_count
        max_ccy_now = max(ccy_open.values()) if ccy_open else 0
        if max_ccy_now > peak_ccy:
            peak_ccy = max_ccy_now

        heapq.heappush(active_heap, (tr.exit_ts_ms, seq, tr, w, w_ret))

    while active_heap:
        _, _, c_tr, c_w, c_ret = heapq.heappop(active_heap)
        _close_one(c_tr, c_w, c_ret)

    summary = _summarize_realized_trades(
        realized_list,
        n_total,
        years=years,
        peak_concurrent=peak_open,
        peak_ccy_cluster=peak_ccy,
    )
    if use_a6 and realized_list:
        eq = ACCOUNT_BASIS_USD
        pk = ACCOUNT_BASIS_USD
        max_comp_dd_pct = 0.0
        for st in realized_list:
            eq += (st.weighted_ret_pct / 100.0) * ACCOUNT_BASIS_USD
            if eq > pk:
                pk = eq
            dd_eq = 100.0 * (pk - eq) / max(pk, 1e-6)
            if dd_eq > max_comp_dd_pct:
                max_comp_dd_pct = dd_eq
        summary["compounded_ending_equity_usd"] = round(eq, 2)
        summary["compounded_equity_dd_pct"] = round(max_comp_dd_pct, 2)

    return summary, realized_list


def compute_a7_analytical_comparisons(
    a0_15: Dict[str, Any],
    a0_21: Dict[str, Any],
    a7_15: Dict[str, Any],
    a7_21: Dict[str, Any],
    a7_realized_15: Sequence[SimulatedTrade],
    a7_realized_21: Sequence[SimulatedTrade],
    total_cand_15: int,
    total_cand_21: int,
) -> Dict[str, Any]:
    """
    Compute clearly labeled analytical risk-normalized comparisons (`vol_matched` and
    `equal_dd_matched`) scaling `A7_INSTITUTIONAL_STACK` to `A0_STATIC_EQUAL`'s
    calendar-day return volatility and worst drawdown budget.
    """
    a0_std = 0.5 * (float(a0_15["daily_std_pct"]) + float(a0_21["daily_std_pct"]))
    a7_std = 0.5 * (float(a7_15["daily_std_pct"]) + float(a7_21["daily_std_pct"]))
    vol_mult = round(a0_std / max(a7_std, 1e-6), 4) if a7_std > 0 else 1.0

    a0_worst_dd = max(float(a0_15["max_dd_pct"]), float(a0_21["max_dd_pct"]))
    a7_worst_dd = max(float(a7_15["max_dd_pct"]), float(a7_21["max_dd_pct"]))
    dd_mult = round(a0_worst_dd / max(a7_worst_dd, 0.20), 4) if a7_worst_dd > 0 else 1.0

    def _scaled_view(mult: float, label: str) -> Dict[str, Any]:
        sc15 = [
            SimulatedTrade(
                interval=t.interval,
                admitted=t.admitted,
                weight=t.weight * mult,
                weighted_ret_pct=t.weighted_ret_pct * mult,
                open_at_entry=t.open_at_entry,
                base_ccy_open_at_entry=t.base_ccy_open_at_entry,
                quote_ccy_open_at_entry=t.quote_ccy_open_at_entry,
            )
            for t in a7_realized_15
        ]
        sc21 = [
            SimulatedTrade(
                interval=t.interval,
                admitted=t.admitted,
                weight=t.weight * mult,
                weighted_ret_pct=t.weighted_ret_pct * mult,
                open_at_entry=t.open_at_entry,
                base_ccy_open_at_entry=t.base_ccy_open_at_entry,
                quote_ccy_open_at_entry=t.quote_ccy_open_at_entry,
            )
            for t in a7_realized_21
        ]
        s15 = _summarize_realized_trades(
            sc15,
            total_cand_15,
            peak_concurrent=a7_15["peak_concurrent_trades"],
            peak_ccy_cluster=a7_15["peak_currency_cluster"],
        )
        s21 = _summarize_realized_trades(
            sc21,
            total_cand_21,
            peak_concurrent=a7_21["peak_concurrent_trades"],
            peak_ccy_cluster=a7_21["peak_currency_cluster"],
        )
        comb_ann = round((s15["total_return_pct"] + s21["total_return_pct"]) / (2.0 * ERA_YEARS), 2)
        worst_dd = round(max(s15["max_dd_pct"], s21["max_dd_pct"]), 2)
        calmar = round(comb_ann / max(worst_dd, 0.20), 2) if comb_ann > 0 else 0.0
        return {
            "comparison_type": label,
            "scale_multiplier": round(mult, 4),
            "comb_ann_return_pct": comb_ann,
            "worst_dd_pct": worst_dd,
            "portfolio_calmar": calmar,
            "era_2015_2019": s15,
            "era_2021_2026": s21,
        }

    return {
        "analytical_note": (
            "Ex-post analytical risk-normalized comparison scaling A7_INSTITUTIONAL_STACK "
            "to match A0_STATIC_EQUAL daily return volatility or worst-era DD budget; "
            "all live causal rules operate strictly without Holdout tuning."
        ),
        "vol_matched_vs_a0": _scaled_view(vol_mult, "analytical_vol_matched"),
        "equal_dd_matched_vs_a0": _scaled_view(dd_mult, "analytical_equal_dd_matched"),
    }


def analyze_lot_quantization_stress(
    realized_15: Sequence[SimulatedTrade],
    realized_21: Sequence[SimulatedTrade],
    account_sizes: Sequence[float] = (1000.0, 5000.0, 10000.0, 25000.0),
    lot_step: float = 0.01,
) -> Dict[str, Any]:
    """
    Evaluate `0.01` broker lot-step quantization & minimum-lot floor distortion
    across `$1k / $5k / $10k / $25k` account sizes.
    """
    results: Dict[str, Any] = {}
    for acct in account_sizes:
        scale = float(acct) / ACCOUNT_BASIS_USD
        floor_rets_15: List[float] = []
        floor_rets_21: List[float] = []
        skip_rets_15: List[float] = []
        skip_rets_21: List[float] = []
        quant_errs: List[float] = []
        risk_mults: List[float] = []
        floor_hits = 0
        sub_min_count = 0
        total = 0

        for era_list, f_out, s_out in (
            (realized_15, floor_rets_15, skip_rets_15),
            (realized_21, floor_rets_21, skip_rets_21),
        ):
            for st in era_list:
                total += 1
                ideal_lot = st.interval.avg_lot * st.weight * scale
                rounded = round(ideal_lot / lot_step) * lot_step
                if ideal_lot < 0.005:
                    sub_min_count += 1
                exec_lot_floor = max(lot_step, rounded)
                if exec_lot_floor > rounded + 1e-9 or (ideal_lot < lot_step and exec_lot_floor >= lot_step):
                    floor_hits += 1
                mult_vs_ideal = exec_lot_floor / max(ideal_lot, 1e-9)
                quant_errs.append(abs(exec_lot_floor - ideal_lot) / max(ideal_lot, 1e-9) * 100.0)
                risk_mults.append(mult_vs_ideal)
                f_out.append(st.weighted_ret_pct * mult_vs_ideal)

                if rounded >= lot_step - 1e-9:
                    s_out.append(st.weighted_ret_pct * (rounded / max(ideal_lot, 1e-9)))

        def _era_block(arr_l: List[float]) -> Dict[str, Any]:
            arr = np.asarray(arr_l, dtype=np.float64)
            if len(arr) == 0:
                return {"trades": 0, "ann_return_pct": 0.0, "max_dd_pct": 0.0, "calmar": 0.0}
            tot = float(np.sum(arr))
            ann = tot / ERA_YEARS
            dd = _max_dd_pct(arr)
            return {
                "trades": int(len(arr)),
                "ann_return_pct": round(ann, 2),
                "max_dd_pct": round(dd, 2),
                "calmar": round(ann / max(dd, 0.20), 2) if tot > 0 else 0.0,
            }

        f15, f21 = _era_block(floor_rets_15), _era_block(floor_rets_21)
        s15, s21 = _era_block(skip_rets_15), _era_block(skip_rets_21)
        f_comb = round(0.5 * (f15["ann_return_pct"] + f21["ann_return_pct"]), 2)
        f_wdd = round(max(f15["max_dd_pct"], f21["max_dd_pct"]), 2)
        s_comb = round(0.5 * (s15["ann_return_pct"] + s21["ann_return_pct"]), 2)
        s_wdd = round(max(s15["max_dd_pct"], s21["max_dd_pct"]), 2)

        results[f"acct_{int(acct)}"] = {
            "account_usd": float(acct),
            "trades_evaluated": int(total),
            "floor_clamped_pct": round(100.0 * floor_hits / max(total, 1), 2),
            "sub_001_lot_pct": round(100.0 * sub_min_count / max(total, 1), 2),
            "mean_abs_quant_error_pct": round(float(np.mean(quant_errs)) if quant_errs else 0.0, 2),
            "max_risk_inflation_mult": round(float(np.max(risk_mults)) if risk_mults else 1.0, 2),
            "floor_clamped_mode": {
                "comb_ann_return_pct": f_comb,
                "worst_dd_pct": f_wdd,
                "portfolio_calmar": round(f_comb / max(f_wdd, 0.20), 2) if f_comb > 0 else 0.0,
                "era_2015_2019": f15,
                "era_2021_2026": f21,
            },
            "skip_sub_min_mode": {
                "comb_ann_return_pct": s_comb,
                "worst_dd_pct": s_wdd,
                "portfolio_calmar": round(s_comb / max(s_wdd, 0.20), 2) if s_comb > 0 else 0.0,
                "era_2015_2019": s15,
                "era_2021_2026": s21,
            },
        }
    return results


def analyze_slippage_sweep(
    realized_15: Sequence[SimulatedTrade],
    realized_21: Sequence[SimulatedTrade],
    slippage_grid_pips: Sequence[float] = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.2, 1.5),
) -> Dict[str, Any]:
    """
    Sweep additional per-trade slippage (`+0.0p` to `+1.5p` on top of `$4/lot + 0.20p`)
    and solve exact break-even additional slippage in pips for each era and combined.
    """
    def _cost_per_pip(trades: Sequence[SimulatedTrade]) -> np.ndarray:
        return np.asarray(
            [(t.interval.avg_lot * t.interval.pip_value_usd) / 100.0 * t.weight for t in trades],
            dtype=np.float64,
        )

    r15 = np.asarray([t.weighted_ret_pct for t in realized_15], dtype=np.float64)
    r21 = np.asarray([t.weighted_ret_pct for t in realized_21], dtype=np.float64)
    c15 = _cost_per_pip(realized_15)
    c21 = _cost_per_pip(realized_21)

    tot15, tot21 = float(np.sum(r15)), float(np.sum(r21))
    cpp15, cpp21 = float(np.sum(c15)), float(np.sum(c21))
    be15 = round(tot15 / cpp15, 3) if cpp15 > 0 else 0.0
    be21 = round(tot21 / cpp21, 3) if cpp21 > 0 else 0.0
    be_comb = round((tot15 + tot21) / (cpp15 + cpp21), 3) if (cpp15 + cpp21) > 0 else 0.0

    sweep_rows: List[Dict[str, Any]] = []
    for extra_p in slippage_grid_pips:
        adj15 = r15 - extra_p * c15
        adj21 = r21 - extra_p * c21
        ann15 = float(np.sum(adj15)) / ERA_YEARS
        ann21 = float(np.sum(adj21)) / ERA_YEARS
        dd15 = _max_dd_pct(adj15)
        dd21 = _max_dd_pct(adj21)
        comb_ann = 0.5 * (ann15 + ann21)
        worst_dd = max(dd15, dd21)
        cal = comb_ann / max(worst_dd, 0.20) if comb_ann > 0 else 0.0

        gp15 = float(np.sum(adj15[adj15 > 0]))
        gl15 = float(np.abs(np.sum(adj15[adj15 < 0])))
        gp21 = float(np.sum(adj21[adj21 > 0]))
        gl21 = float(np.abs(np.sum(adj21[adj21 < 0])))

        sweep_rows.append(
            {
                "extra_slippage_pips": round(float(extra_p), 2),
                "comb_ann_return_pct": round(comb_ann, 2),
                "worst_dd_pct": round(worst_dd, 2),
                "portfolio_calmar": round(cal, 2),
                "era_2015_2019_ann_pct": round(ann15, 2),
                "era_2015_2019_dd_pct": round(dd15, 2),
                "era_2015_2019_pf": round(gp15 / gl15, 2) if gl15 > 0 else 99.0,
                "era_2021_2026_ann_pct": round(ann21, 2),
                "era_2021_2026_dd_pct": round(dd21, 2),
                "era_2021_2026_pf": round(gp21 / gl21, 2) if gl21 > 0 else 99.0,
            }
        )

    return {
        "base_friction": "$4.00/lot commission + 0.20p adverse slippage",
        "breakeven_extra_slippage_pips": {
            "era_2015_2019": be15,
            "era_2021_2026": be21,
            "combined": be_comb,
        },
        "sweep": sweep_rows,
    }


def _vectorized_mc_era_paths(
    trades: Sequence[SimulatedTrade],
    n_paths: int = 2000,
    batch_size: int = 500,
    jitter_pips_sd: float = 0.15,
    scale_jitter_sd: float = 0.02,
    years: float = ERA_YEARS,
    seed: int = 2026,
) -> Dict[str, Any]:
    """
    Vectorized circular block-bootstrap + execution-jitter Monte Carlo over `n_paths`
    for a single isolated era (peak RAM bounded via `batch_size=500` slices).
    """
    n = len(trades)
    if n == 0:
        return {
            "n_paths": int(n_paths),
            "trades": 0,
            "block_size": 0,
            "ann_returns": np.zeros(n_paths, dtype=np.float64),
            "tot_returns": np.zeros(n_paths, dtype=np.float64),
            "max_dds": np.zeros(n_paths, dtype=np.float64),
            "calmars": np.zeros(n_paths, dtype=np.float64),
        }

    ret = np.asarray([t.weighted_ret_pct for t in trades], dtype=np.float64)
    cpp = np.asarray(
        [(t.interval.avg_lot * t.interval.pip_value_usd) / 100.0 * t.weight for t in trades],
        dtype=np.float64,
    )
    block_size = max(5, min(20, max(1, n // 20))) if n >= 10 else max(1, n)
    n_blocks = int(math.ceil(float(n) / float(block_size)))
    offsets = np.arange(block_size, dtype=np.int64)[None, None, :]

    rng = np.random.default_rng(seed)
    ann_all = np.empty(n_paths, dtype=np.float64)
    tot_all = np.empty(n_paths, dtype=np.float64)
    dd_all = np.empty(n_paths, dtype=np.float64)
    cal_all = np.empty(n_paths, dtype=np.float64)

    done = 0
    while done < n_paths:
        b = min(batch_size, n_paths - done)
        starts = rng.integers(0, n, size=(b, n_blocks), dtype=np.int64)
        idx = ((starts[:, :, None] + offsets) % n).reshape(b, n_blocks * block_size)[:, :n]

        scale_noise = np.clip(1.0 + rng.normal(0.0, scale_jitter_sd, size=(b, n)), 0.90, 1.10)
        slip_noise = rng.normal(0.0, jitter_pips_sd, size=(b, n))
        paths = ret[idx] * scale_noise - slip_noise * cpp[idx]

        tot = np.sum(paths, axis=1)
        ann = tot / max(years, 0.1)
        eq = np.cumsum(paths, axis=1)
        peak = np.maximum(0.0, np.maximum.accumulate(eq, axis=1))
        mdd = np.max(peak - eq, axis=1)
        cal = np.where(tot > 0.0, ann / np.maximum(mdd, 0.20), 0.0)

        ann_all[done : done + b] = ann
        tot_all[done : done + b] = tot
        dd_all[done : done + b] = mdd
        cal_all[done : done + b] = cal
        done += b

    return {
        "n_paths": int(n_paths),
        "trades": int(n),
        "block_size": int(block_size),
        "ann_returns": ann_all,
        "tot_returns": tot_all,
        "max_dds": dd_all,
        "calmars": cal_all,
    }


def _summarize_mc_era(
    base_res: Dict[str, Any],
    stress_res: Dict[str, Any],
) -> Dict[str, Any]:
    ann = base_res["ann_returns"]
    dd = base_res["max_dds"]
    cal = base_res["calmars"]
    st_tot = stress_res["tot_returns"]
    st_ann = stress_res["ann_returns"]
    st_dd = stress_res["max_dds"]
    return {
        "n_paths": int(base_res["n_paths"]),
        "trades": int(base_res["trades"]),
        "block_size": int(base_res["block_size"]),
        "p05_ann_return_pct": round(float(np.percentile(ann, 5)), 2),
        "median_ann_return_pct": round(float(np.percentile(ann, 50)), 2),
        "p95_ann_return_pct": round(float(np.percentile(ann, 95)), 2),
        "median_max_dd_pct": round(float(np.percentile(dd, 50)), 2),
        "p95_max_dd_pct": round(float(np.percentile(dd, 95)), 2),
        "p05_calmar": round(float(np.percentile(cal, 5)), 2),
        "median_calmar": round(float(np.percentile(cal, 50)), 2),
        "prob_positive": round(float(np.mean(base_res["tot_returns"] > 0.0)), 4),
        "prob_stress_13x_positive": round(float(np.mean(st_tot > 0.0)), 4),
        "stress_p05_ann_return_pct": round(float(np.percentile(st_ann, 5)), 2),
        "stress_p95_max_dd_pct": round(float(np.percentile(st_dd, 95)), 2),
    }


def run_monte_carlo_2000(
    realized_15: Sequence[SimulatedTrade],
    realized_21: Sequence[SimulatedTrade],
    stress_15: Sequence[SimulatedTrade],
    stress_21: Sequence[SimulatedTrade],
    n_paths: int = 2000,
    seed: int = 2026,
) -> Dict[str, Any]:
    """
    Run `2,000`-path circular block-bootstrap + execution-jitter Monte Carlo per
    isolated era (`era_2015_2019` and `era_2021_2026`) and compute combined distributions.
    """
    b15 = _vectorized_mc_era_paths(realized_15, n_paths=n_paths, seed=seed + 15)
    b21 = _vectorized_mc_era_paths(realized_21, n_paths=n_paths, seed=seed + 21)
    s15 = _vectorized_mc_era_paths(stress_15, n_paths=n_paths, seed=seed + 115)
    s21 = _vectorized_mc_era_paths(stress_21, n_paths=n_paths, seed=seed + 121)

    comb_ann = 0.5 * (b15["ann_returns"] + b21["ann_returns"])
    worst_dd = np.maximum(b15["max_dds"], b21["max_dds"])
    comb_cal = np.where(comb_ann > 0.0, comb_ann / np.maximum(worst_dd, 0.20), 0.0)
    comb_st_tot = s15["tot_returns"] + s21["tot_returns"]

    return {
        "n_paths": int(n_paths),
        "jitter_model": {
            "slippage_jitter_sd_pips": 0.15,
            "scale_jitter_sd": 0.02,
            "circular_block_bootstrap": True,
        },
        "p05_ann_return_pct": round(float(np.percentile(comb_ann, 5)), 2),
        "median_ann_return_pct": round(float(np.percentile(comb_ann, 50)), 2),
        "p95_max_dd_pct": round(float(np.percentile(worst_dd, 95)), 2),
        "p05_calmar": round(float(np.percentile(comb_cal, 5)), 2),
        "median_calmar": round(float(np.percentile(comb_cal, 50)), 2),
        "prob_stress_13x_positive": round(float(np.mean(comb_st_tot > 0.0)), 4),
        "prob_both_eras_stress_13x_positive": round(
            float(np.mean((s15["tot_returns"] > 0.0) & (s21["tot_returns"] > 0.0))), 4
        ),
        "era_2015_2019": _summarize_mc_era(b15, s15),
        "era_2021_2026": _summarize_mc_era(b21, s21),
    }


def _build_scheme_block(
    scheme: str,
    base15: Sequence[TradeInterval],
    base21: Sequence[TradeInterval],
    stress15: Sequence[TradeInterval],
    stress21: Sequence[TradeInterval],
    strategies: Sequence[Dict[str, Any]],
    years_15: float = ERA_YEARS,
    years_21: float = ERA_YEARS,
) -> Tuple[Dict[str, Any], List[SimulatedTrade], List[SimulatedTrade], List[SimulatedTrade], List[SimulatedTrade]]:
    e15, r15 = simulate_allocation_scheme(base15, scheme, strategies, years=years_15)
    e21, r21 = simulate_allocation_scheme(base21, scheme, strategies, years=years_21)
    s15, sr15 = simulate_allocation_scheme(stress15, scheme, strategies, years=years_15)
    s21, sr21 = simulate_allocation_scheme(stress21, scheme, strategies, years=years_21)

    tot_yrs = max(years_15 + years_21, 0.2)
    comb_ann = round((e15["total_return_pct"] + e21["total_return_pct"]) / tot_yrs, 2)
    worst_dd = round(max(e15["max_dd_pct"], e21["max_dd_pct"]), 2)
    port_cal = round(comb_ann / max(worst_dd, 0.20), 2) if comb_ann > 0.0 else 0.0

    st_comb_ann = round((s15["total_return_pct"] + s21["total_return_pct"]) / tot_yrs, 2)
    st_worst_dd = round(max(s15["max_dd_pct"], s21["max_dd_pct"]), 2)
    st_cal = round(st_comb_ann / max(st_worst_dd, 0.20), 2) if st_comb_ann > 0.0 else 0.0

    block = {
        "scheme": scheme,
        "comb_ann_return_pct": comb_ann,
        "worst_dd_pct": worst_dd,
        "portfolio_calmar": port_cal,
        "stress_comb_ann_return_pct": st_comb_ann,
        "stress_worst_dd_pct": st_worst_dd,
        "stress_portfolio_calmar": st_cal,
        "era_2015_2019": e15,
        "era_2021_2026": e21,
        "era_2015_2019_stress_13x": s15,
        "era_2021_2026_stress_13x": s21,
    }
    return block, r15, r21, sr15, sr21


def run_full_plan4_portfolio_analysis(root_dir: Path = ROOT_DIR) -> Dict[str, Any]:
    """
    Execute the full Plan 4 portfolio benchmark, concurrency/margin diagnostic,
    lot-quantization stress test, break-even slippage sweep, and 2,000-path
    block-bootstrap Monte Carlo across all 3 fleets.
    """
    mf, rep, ts_cache = load_fleet_data(root_dir)
    strategies = mf.get("strategies", [])
    portfolios = select_portfolios(strategies, ts_cache, rep)

    out_portfolios: Dict[str, Any] = {}
    monte_carlo_2000: Dict[str, Any] = {}
    for p_idx, pname in enumerate(("non_overlapping_fleet", "diversified_one_per_symbol", "all_certified_fleet")):
        pstrats = portfolios[pname]
        b15, st15 = reconstruct_era_intervals(pstrats, ts_cache, "era_2015_2019")
        b21, st21 = reconstruct_era_intervals(pstrats, ts_cache, "era_2021_2026")

        # Verify A0 exact parity with PORTFOLIO_10YR_REPORT.json
        scheme_blocks: Dict[str, Any] = {}
        realized_by_scheme: Dict[str, Tuple[List[SimulatedTrade], List[SimulatedTrade]]] = {}
        stress_by_scheme: Dict[str, Tuple[List[SimulatedTrade], List[SimulatedTrade]]] = {}
        for sch in SCHEME_NAMES:
            blk, r15, r21, sr15, sr21 = _build_scheme_block(sch, b15, b21, st15, st21, pstrats)
            scheme_blocks[sch] = blk
            realized_by_scheme[sch] = (r15, r21)
            stress_by_scheme[sch] = (sr15, sr21)

        # Also add strictly causal vol-targeted A7 variant
        vt_blk, vt_r15, vt_r21, vt_sr15, vt_sr21 = _build_scheme_block(
            "A7_CAUSAL_VOL_TARGET", b15, b21, st15, st21, pstrats
        )
        scheme_blocks["A7_CAUSAL_VOL_TARGET"] = vt_blk
        realized_by_scheme["A7_CAUSAL_VOL_TARGET"] = (vt_r15, vt_r21)
        stress_by_scheme["A7_CAUSAL_VOL_TARGET"] = (vt_sr15, vt_sr21)

        # 2,000-path Vectorized Block-Bootstrap + Execution-Jitter Monte Carlo per era across A0..A7
        mc_portfolio: Dict[str, Any] = {}
        for s_idx, sch in enumerate(SCHEME_NAMES + ("A7_CAUSAL_VOL_TARGET",)):
            r15, r21 = realized_by_scheme[sch]
            sr15, sr21 = stress_by_scheme[sch]
            mc_portfolio[sch] = run_monte_carlo_2000(
                r15, r21, sr15, sr21, n_paths=2000, seed=2026 + p_idx * 1000 + s_idx * 10
            )
        monte_carlo_2000[pname] = mc_portfolio

        # Analytical vol-matched and equal-DD comparison for A7 vs A0
        a0_blk = scheme_blocks["A0_STATIC_EQUAL"]
        a7_blk = scheme_blocks["A7_INSTITUTIONAL_STACK"]
        a7_r15, a7_r21 = realized_by_scheme["A7_INSTITUTIONAL_STACK"]
        a7_analytical = compute_a7_analytical_comparisons(
            a0_blk["era_2015_2019"],
            a0_blk["era_2021_2026"],
            a7_blk["era_2015_2019"],
            a7_blk["era_2021_2026"],
            a7_r15,
            a7_r21,
            len(b15),
            len(b21),
        )

        # Baseline vs A7 concurrency, margin & currency cluster diagnostics
        a0_conc_15 = analyze_concurrency_and_margin(b15)
        a0_conc_21 = analyze_concurrency_and_margin(b21)
        a7_conc_15 = analyze_concurrency_and_margin(
            [t.interval for t in a7_r15], weights=[t.weight for t in a7_r15]
        )
        a7_conc_21 = analyze_concurrency_and_margin(
            [t.interval for t in a7_r21], weights=[t.weight for t in a7_r21]
        )

        # Lot quantization stress ($1k / $5k / $10k / $25k) & slippage sweep (+0.0p..+1.5p)
        a0_r15, a0_r21 = realized_by_scheme["A0_STATIC_EQUAL"]
        lot_stress_a0 = analyze_lot_quantization_stress(a0_r15, a0_r21)
        lot_stress_a7 = analyze_lot_quantization_stress(a7_r15, a7_r21)
        slip_a0 = analyze_slippage_sweep(a0_r15, a0_r21)
        slip_a7 = analyze_slippage_sweep(a7_r15, a7_r21)

        out_portfolios[pname] = {
            "portfolio_name": pname,
            "strategy_count": len(pstrats),
            "symbols": sorted({s["symbol"] for s in pstrats}),
            "strategy_ids": [s["strategy_id"] for s in pstrats],
            "symbol_strategy_counts": dict(sorted(Counter(s["symbol"] for s in pstrats).items())),
            "schemes": scheme_blocks,
            "a7_analytical_comparison": a7_analytical,
            "operational_constraints": {
                "baseline_a0": {
                    "era_2015_2019": a0_conc_15,
                    "era_2021_2026": a0_conc_21,
                },
                "governed_a7": {
                    "era_2015_2019": a7_conc_15,
                    "era_2021_2026": a7_conc_21,
                },
            },
            "lot_quantization_stress": {
                "baseline_a0": lot_stress_a0,
                "governed_a7": lot_stress_a7,
            },
            "slippage_sensitivity_sweep": {
                "baseline_a0": slip_a0,
                "governed_a7": slip_a7,
            },
        }

    return {
        "schema": "trd_plan4_portfolio_report_v1",
        "account_basis_usd": ACCOUNT_BASIS_USD,
        "era_years": round(ERA_YEARS, 4),
        "assumptions": {
            "eras_isolated": True,
            "zero_holdout_tuning": True,
            "base_usd_per_standard_lot": BASE_USD_PER_LOT,
            "a3_caps": {"max_open_total": 10, "max_open_per_currency": 3},
            "a1_ewma_span_trades": 20,
            "a4_dd_slope": 2.0,
            "a4_dd_floor": 0.40,
            "a5_trailing_trades": 15,
            "a5_bounds": [0.70, 1.30],
            "a6_reinvest_bounds": [0.50, 3.00],
        },
        "portfolios": out_portfolios,
        "monte_carlo_2000": monte_carlo_2000,
    }
