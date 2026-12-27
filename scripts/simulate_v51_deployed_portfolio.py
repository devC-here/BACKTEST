#!/usr/bin/env python3
"""
v5.1 Event-Driven Multi-Asset Portfolio Simulator & Prop-Challenge Evaluator
(`scripts/simulate_v51_deployed_portfolio.py`)
=============================================================================
Pure-Python/NumPy deterministic event-driven portfolio simulator (<300MB RAM, <15s
runtime) evaluating all 12 v5.1 deployed configurations across discontinuous eras
(`era_2015_2019`, then `era_2021_2026`, resetting open state & cooldowns at the
2019-2021 gap).

Exports to `v5.1/backtest_results/` and `v5.1/V5_1_BACKTEST_AND_DEPLOYMENT_REPORT.md`
strictly in Pips, R-Multiples, Lots, and Percentage Returns (ZERO `$` characters
and ZERO `usd` / `dollar` keys anywhere in exported CSV, JSON, or Markdown).

Usage (PowerShell 5.1, OPENBLAS_NUM_THREADS=1):
  .venv\\Scripts\\python.exe -u scripts/simulate_v51_deployed_portfolio.py
"""
from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import bisect
from collections import defaultdict
from collections.abc import Mapping
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import heapq
import json
import math
from pathlib import Path
import sys
import threading
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

V51_DIR: Path = ROOT_DIR / "v5.1"
BACKTEST_RESULTS_DIR: Path = V51_DIR / "backtest_results"
DEFAULT_TRADES_1X_PATH: Path = BACKTEST_RESULTS_DIR / "v51_full10yr_raw_trades_1x.csv"
DEFAULT_TRADES_STRESS_PATH: Path = BACKTEST_RESULTS_DIR / "v51_full10yr_raw_trades_stress13x.csv"
DEFAULT_SPANS_JSON_PATH: Path = BACKTEST_RESULTS_DIR / "raw_shards_era_spans.json"
DEFAULT_REPORT_MD_PATH: Path = V51_DIR / "V5_1_BACKTEST_AND_DEPLOYMENT_REPORT.md"

ERAS_ORDER: Tuple[str, str] = ("era_2015_2019", "era_2021_2026")
ALL_ASSET_CLASSES: Tuple[str, ...] = ("forex", "metal", "index", "stock")
NON_FX_ASSET_CLASSES: Tuple[str, ...] = ("metal", "index", "stock")
EXCLUDED_SYMBOLS: Tuple[str, ...] = ("USDJPY", "USATECHIDXUSD")
MS_PER_DAY: int = 86_400_000
MS_PER_YEAR: float = 365.25 * 86_400_000.0
DEFAULT_ASSET_CLASS_CAPS: Dict[str, int] = {
    "forex": 20,
    "stock": 6,
    "index": 4,
    "metal": 3,
}
LOT_DIVISORS: Tuple[float, ...] = (3.0, 2.0, 1.5, 1.0)
HEADLINE_CONFIG_IDS: Tuple[str, ...] = (
    "fx_only_nonov_shield20",
    "v51_nonov_shield20",
    "v51_nonov_shield24_ccy4",
    "v51_all_shield24_ccy4",
)
OUTPUT_TRADE_COLUMNS: Tuple[str, ...] = (
    "exp_id",
    "strategy_id",
    "symbol",
    "asset_class",
    "tier",
    "in_non_overlapping",
    "in_diversified",
    "era",
    "week_num",
    "is_holdout",
    "signal_time_ms",
    "entry_time_ms",
    "exit_time_ms",
    "direction",
    "pips",
    "sl_pips",
    "tp_pips",
    "exit_reason",
    "lot_1x",
    "realized_r",
    "pure_sl_r",
)


@dataclass(frozen=True)
class PortfolioExperimentConfig:
    exp_id: str
    description: str
    pass_type: str = "1x"  # "1x" or "stress13x"
    asset_classes: Tuple[str, ...] = ALL_ASSET_CLASSES
    subset: str = "all"  # "all", "non_overlapping", "diversified"
    tiers: Optional[Tuple[str, ...]] = None
    strategy_uniqueness: bool = True
    concurrency_cap: int = 20
    symbol_max_concurrent: int = 2
    post_sl_symbol_cooldown_minutes: int = 30
    friday_cutoff_hour_utc: Optional[int] = 19
    currency_net_cap: Optional[int] = 3
    currency_gross_cap: Optional[int] = 5
    asset_class_caps: Optional[Dict[str, int]] = None


def _build_experiment_configs() -> Tuple[PortfolioExperimentConfig, ...]:
    caps = dict(DEFAULT_ASSET_CLASS_CAPS)
    return (
        PortfolioExperimentConfig(
            exp_id="fx_only_all_shield20",
            description="FX-only all strategies, Shield20 (cap=20, sym=2, sl_cd=30m, fri=19h, ccy=3/5)",
            asset_classes=("forex",),
            subset="all",
            concurrency_cap=20,
            symbol_max_concurrent=2,
            post_sl_symbol_cooldown_minutes=30,
            friday_cutoff_hour_utc=19,
            currency_net_cap=3,
            currency_gross_cap=5,
            asset_class_caps=None,
        ),
        PortfolioExperimentConfig(
            exp_id="fx_only_nonov_shield20",
            description="FX-only non-overlapping fleet, Shield20 (cap=20, sym=2, sl_cd=30m, fri=19h, ccy=3/5)",
            asset_classes=("forex",),
            subset="non_overlapping",
            concurrency_cap=20,
            symbol_max_concurrent=2,
            post_sl_symbol_cooldown_minutes=30,
            friday_cutoff_hour_utc=19,
            currency_net_cap=3,
            currency_gross_cap=5,
            asset_class_caps=None,
        ),
        PortfolioExperimentConfig(
            exp_id="non_fx_only_shield12",
            description="Non-FX (Metals/Indices/Stocks), Shield12 (cap=12, sym=2, sl_cd=30m, metal fri=19h)",
            asset_classes=NON_FX_ASSET_CLASSES,
            subset="all",
            concurrency_cap=12,
            symbol_max_concurrent=2,
            post_sl_symbol_cooldown_minutes=30,
            friday_cutoff_hour_utc=19,
            currency_net_cap=None,
            currency_gross_cap=None,
            asset_class_caps=dict(caps),
        ),
        PortfolioExperimentConfig(
            exp_id="v51_all_raw",
            description="Full v5.1 all strategies, unconstrained raw baseline (cap=999, sym=999, no guards)",
            asset_classes=ALL_ASSET_CLASSES,
            subset="all",
            concurrency_cap=999,
            symbol_max_concurrent=999,
            post_sl_symbol_cooldown_minutes=0,
            friday_cutoff_hour_utc=None,
            currency_net_cap=None,
            currency_gross_cap=None,
            asset_class_caps=None,
        ),
        PortfolioExperimentConfig(
            exp_id="v51_all_shield20",
            description="Full v5.1 all strategies, Shield20 (cap=20, sym=2, sl_cd=30m, fri=19h, ccy=3/5, ac_caps)",
            asset_classes=ALL_ASSET_CLASSES,
            subset="all",
            concurrency_cap=20,
            symbol_max_concurrent=2,
            post_sl_symbol_cooldown_minutes=30,
            friday_cutoff_hour_utc=19,
            currency_net_cap=3,
            currency_gross_cap=5,
            asset_class_caps=dict(caps),
        ),
        PortfolioExperimentConfig(
            exp_id="v51_all_shield24_ccy4",
            description="Full v5.1 all strategies, Shield24 + CCY 4/6 (cap=24, sym=2, sl_cd=30m, fri=19h, ccy=4/6, ac_caps)",
            asset_classes=ALL_ASSET_CLASSES,
            subset="all",
            concurrency_cap=24,
            symbol_max_concurrent=2,
            post_sl_symbol_cooldown_minutes=30,
            friday_cutoff_hour_utc=19,
            currency_net_cap=4,
            currency_gross_cap=6,
            asset_class_caps=dict(caps),
        ),
        PortfolioExperimentConfig(
            exp_id="v51_nonov_shield20",
            description="Full v5.1 non-overlapping fleet, Shield20 (cap=20, sym=2, sl_cd=30m, fri=19h, ccy=3/5, ac_caps)",
            asset_classes=ALL_ASSET_CLASSES,
            subset="non_overlapping",
            concurrency_cap=20,
            symbol_max_concurrent=2,
            post_sl_symbol_cooldown_minutes=30,
            friday_cutoff_hour_utc=19,
            currency_net_cap=3,
            currency_gross_cap=5,
            asset_class_caps=dict(caps),
        ),
        PortfolioExperimentConfig(
            exp_id="v51_nonov_shield24_ccy4",
            description="Full v5.1 non-overlapping fleet, Shield24 + CCY 4/6 (cap=24, sym=2, sl_cd=30m, fri=19h, ccy=4/6, ac_caps)",
            asset_classes=ALL_ASSET_CLASSES,
            subset="non_overlapping",
            concurrency_cap=24,
            symbol_max_concurrent=2,
            post_sl_symbol_cooldown_minutes=30,
            friday_cutoff_hour_utc=19,
            currency_net_cap=4,
            currency_gross_cap=6,
            asset_class_caps=dict(caps),
        ),
        PortfolioExperimentConfig(
            exp_id="v51_diversified1_shield",
            description="v5.1 Diversified 1-per-symbol fleet, Shield20 (cap=20, sym=2, sl_cd=30m, fri=19h, ccy=3/5, ac_caps)",
            asset_classes=ALL_ASSET_CLASSES,
            subset="diversified",
            concurrency_cap=20,
            symbol_max_concurrent=2,
            post_sl_symbol_cooldown_minutes=30,
            friday_cutoff_hour_utc=19,
            currency_net_cap=3,
            currency_gross_cap=5,
            asset_class_caps=dict(caps),
        ),
        PortfolioExperimentConfig(
            exp_id="v51_strict_only_shield20",
            description="v5.1 STRICT_DEPLOYABLE tier only, Shield20 (cap=20, sym=2, sl_cd=30m, fri=19h, ccy=3/5, ac_caps)",
            asset_classes=ALL_ASSET_CLASSES,
            subset="all",
            tiers=("STRICT_DEPLOYABLE",),
            concurrency_cap=20,
            symbol_max_concurrent=2,
            post_sl_symbol_cooldown_minutes=30,
            friday_cutoff_hour_utc=19,
            currency_net_cap=3,
            currency_gross_cap=5,
            asset_class_caps=dict(caps),
        ),
        PortfolioExperimentConfig(
            exp_id="v51_nonov_shield20_stress13x",
            description="v5.1 non-overlapping fleet, Shield20 under 1.30x spread + stress slip",
            pass_type="stress13x",
            asset_classes=ALL_ASSET_CLASSES,
            subset="non_overlapping",
            concurrency_cap=20,
            symbol_max_concurrent=2,
            post_sl_symbol_cooldown_minutes=30,
            friday_cutoff_hour_utc=19,
            currency_net_cap=3,
            currency_gross_cap=5,
            asset_class_caps=dict(caps),
        ),
        PortfolioExperimentConfig(
            exp_id="v51_nonov_shield24_stress13x",
            description="v5.1 non-overlapping fleet, Shield24 + CCY 4/6 under 1.30x spread + stress slip",
            pass_type="stress13x",
            asset_classes=ALL_ASSET_CLASSES,
            subset="non_overlapping",
            concurrency_cap=24,
            symbol_max_concurrent=2,
            post_sl_symbol_cooldown_minutes=30,
            friday_cutoff_hour_utc=19,
            currency_net_cap=4,
            currency_gross_cap=6,
            asset_class_caps=dict(caps),
        ),
    )


EXPERIMENT_CONFIGS: Tuple[PortfolioExperimentConfig, ...] = _build_experiment_configs()
EXPERIMENT_CONFIGS_BY_ID: Dict[str, PortfolioExperimentConfig] = {c.exp_id: c for c in EXPERIMENT_CONFIGS}


# ---------------------------------------------------------------------------
# Zero-Dollar Sanitization & Safe IO
# ---------------------------------------------------------------------------
def _is_forbidden_key(key: Any) -> bool:
    kl = str(key).strip().lower()
    return ("$" in kl) or ("usd" in kl) or ("dollar" in kl)


def sanitize_zero_dollar_obj(obj: Any) -> Any:
    """Recursively strips `$` and verifies zero `usd`/`dollar` keys in exported JSON/CSV."""
    if isinstance(obj, Mapping):
        out: Dict[str, Any] = {}
        for k, v in obj.items():
            if _is_forbidden_key(k):
                continue
            out[str(k)] = sanitize_zero_dollar_obj(v)
        return out
    if isinstance(obj, (list, tuple)):
        return [sanitize_zero_dollar_obj(v) for v in obj]
    if isinstance(obj, str):
        return obj.replace("$", "") if "$" in obj else obj
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        fv = float(obj)
        if math.isinf(fv):
            return 99.99 if fv > 0 else -99.99
        return round(fv, 6) if math.isfinite(fv) else 0.0
    if isinstance(obj, Path):
        return str(obj).replace("$", "")
    return obj


def assert_zero_dollar_tree(obj: Any, path_ctx: str = "root") -> None:
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            if _is_forbidden_key(k):
                raise AssertionError(f"Forbidden key {k!r} at {path_ctx}")
            assert_zero_dollar_tree(v, f"{path_ctx}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            assert_zero_dollar_tree(v, f"{path_ctx}[{i}]")
    elif isinstance(obj, str) and "$" in obj:
        raise AssertionError(f"Forbidden '$' in string at {path_ctx}: {obj[:80]!r}")


def _atomic_write_text(path: Path, text: str) -> None:
    clean_text = text.replace("$", "") if "$" in text else text
    if "$" in clean_text:
        raise AssertionError(f"Forbidden '$' in {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = path.with_name(f".{path.name}.tmp.{os.getpid()}.{threading.get_ident()}")
    tmp_p.write_text(clean_text, encoding="utf-8")
    os.replace(tmp_p, path)


def _atomic_write_json(path: Path, payload: Any) -> None:
    clean = sanitize_zero_dollar_obj(payload)
    assert_zero_dollar_tree(clean, path.name)
    _atomic_write_text(path, json.dumps(clean, indent=2))


# ---------------------------------------------------------------------------
# Trade Ingestion & Currency / Time Helpers
# ---------------------------------------------------------------------------
def load_raw_trades_csv(csv_path: Path) -> List[Dict[str, Any]]:
    """Loads harvested master trades CSV into compact typed records."""
    if not csv_path.is_file():
        raise FileNotFoundError(f"Missing trades CSV: {csv_path}")
    trades: List[Dict[str, Any]] = []
    with open(csv_path, "r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            sym = str(row["symbol"]).strip().upper()
            if sym in EXCLUDED_SYMBOLS:
                raise AssertionError(f"Excluded symbol {sym!r} found in {csv_path}")
            sid = str(row["strategy_id"]).strip()
            for ex in EXCLUDED_SYMBOLS:
                if ex.lower() in sid.lower():
                    raise AssertionError(f"Excluded symbol {ex!r} in strategy_id {sid!r}")
            trades.append({
                "strategy_id": sid,
                "symbol": sym,
                "asset_class": str(row["asset_class"]).strip().lower(),
                "tier": str(row["tier"]).strip(),
                "in_non_overlapping": int(row["in_non_overlapping"]),
                "in_diversified": int(row["in_diversified"]),
                "era": str(row["era"]).strip(),
                "week_num": int(row["week_num"]),
                "is_holdout": int(row["is_holdout"]),
                "signal_time_ms": int(row["signal_time_ms"]),
                "entry_time_ms": int(row["entry_time_ms"]),
                "exit_time_ms": int(row["exit_time_ms"]),
                "direction": int(row["direction"]),
                "pips": float(row["pips"]),
                "sl_pips": float(row["sl_pips"]),
                "tp_pips": float(row["tp_pips"]),
                "exit_reason": int(row["exit_reason"]),
                "lot_1x": float(row["lot_1x"]),
                "realized_r": float(row["realized_r"]),
                "pure_sl_r": float(row["pure_sl_r"]),
            })
    return trades


def load_era_spans_json(spans_path: Optional[Path]) -> List[Dict[str, Any]]:
    if spans_path is None or not spans_path.is_file():
        return []
    data = json.loads(spans_path.read_text(encoding="utf-8"))
    return list(data.get("symbol_era_spans") or [])


def extract_currency_pair(symbol: str, asset_class: str) -> Optional[Tuple[str, str]]:
    """
    Decomposes 6-character FX symbols plus `XAUUSD` / `XAGUSD` into `(base, quote)`.
    Returns None for equities and non-metal equity/bond indices.
    """
    sym = str(symbol).strip().upper()
    ac = str(asset_class).strip().lower()
    if ac == "forex" and len(sym) == 6 and sym.isalpha():
        return sym[:3], sym[3:6]
    if sym in ("XAUUSD", "XAGUSD"):
        return sym[:3], sym[3:6]
    return None


def _utc_weekday_and_hour(ts_ms: int) -> Tuple[int, int]:
    """Fast integer UTC (weekday [Mon=0..Sun=6], hour [0..23]) from epoch ms."""
    days = ts_ms // MS_PER_DAY
    weekday = (days + 3) % 7  # 1970-01-01 was Thursday (3)
    hour = (ts_ms // 3_600_000) % 24
    return int(weekday), int(hour)


def _utc_year_and_day_index(ts_ms: int) -> Tuple[int, int]:
    day_idx = int(ts_ms // MS_PER_DAY)
    dt = datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc)
    return int(dt.year), day_idx


# ---------------------------------------------------------------------------
# Causal Event-Driven Multi-Asset Portfolio Simulator
# ---------------------------------------------------------------------------
def _filter_candidates_for_config(
    raw_trades: Sequence[Mapping[str, Any]],
    cfg: PortfolioExperimentConfig,
) -> List[Dict[str, Any]]:
    allowed_ac = {a.lower() for a in cfg.asset_classes}
    allowed_tiers = set(cfg.tiers) if cfg.tiers is not None else None
    out: List[Dict[str, Any]] = []
    for t in raw_trades:
        ac = str(t["asset_class"]).lower()
        if ac not in allowed_ac:
            continue
        if cfg.subset == "non_overlapping" and int(t["in_non_overlapping"]) != 1:
            continue
        if cfg.subset == "diversified" and int(t["in_diversified"]) != 1:
            continue
        if allowed_tiers is not None and str(t["tier"]) not in allowed_tiers:
            continue
        out.append(dict(t))
    return out


def compute_span_years_for_symbols(
    symbols: Iterable[str],
    symbol_era_spans: Sequence[Mapping[str, Any]],
    candidate_trades: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    """
    Computes exact discontinuous span years `(era0_span_ms + era1_span_ms) / (365.25 * 86400 * 1000)`
    using harvested target-week spans (falling back to trade timestamps if spans unavailable),
    never counting the 2019-2021 gap.
    """
    sym_set = {str(s).upper() for s in symbols}
    era_bounds: Dict[str, Tuple[int, int]] = {}
    hold_bounds: Dict[str, Tuple[int, int]] = {}

    for era_name in ERAS_ORDER:
        sub_spans = [
            r for r in symbol_era_spans
            if str(r.get("era")) == era_name
            and (not sym_set or str(r.get("symbol", "")).upper() in sym_set)
            and int(r.get("max_ts_ms", 0)) > int(r.get("min_ts_ms", 0))
        ]
        if sub_spans:
            lo = min(int(r["min_ts_ms"]) for r in sub_spans)
            hi = max(int(r["max_ts_ms"]) for r in sub_spans)
            era_bounds[era_name] = (lo, hi)
            h_sub = [r for r in sub_spans if int(r.get("holdout_max_ts_ms", 0)) > int(r.get("holdout_min_ts_ms", 0))]
            if h_sub:
                hold_bounds[era_name] = (
                    min(int(r["holdout_min_ts_ms"]) for r in h_sub),
                    max(int(r["holdout_max_ts_ms"]) for r in h_sub),
                )
        else:
            era_tr = [t for t in candidate_trades if str(t["era"]) == era_name]
            if era_tr:
                lo = min(int(t["entry_time_ms"]) for t in era_tr)
                hi = max(int(t["exit_time_ms"]) for t in era_tr)
                if hi > lo:
                    era_bounds[era_name] = (lo, hi)
            h_tr = [t for t in era_tr if int(t["is_holdout"]) == 1]
            if h_tr:
                h_lo = min(int(t["entry_time_ms"]) for t in h_tr)
                h_hi = max(int(t["exit_time_ms"]) for t in h_tr)
                if h_hi > h_lo:
                    hold_bounds[era_name] = (h_lo, h_hi)

    era0_span_ms = max(0, era_bounds["era_2015_2019"][1] - era_bounds["era_2015_2019"][0]) if "era_2015_2019" in era_bounds else 0
    era1_span_ms = max(0, era_bounds["era_2021_2026"][1] - era_bounds["era_2021_2026"][0]) if "era_2021_2026" in era_bounds else 0
    full_span_ms = era0_span_ms + era1_span_ms
    full_years = full_span_ms / MS_PER_YEAR if full_span_ms > 0 else 0.0

    h0_span_ms = max(0, hold_bounds["era_2015_2019"][1] - hold_bounds["era_2015_2019"][0]) if "era_2015_2019" in hold_bounds else 0
    h1_span_ms = max(0, hold_bounds["era_2021_2026"][1] - hold_bounds["era_2021_2026"][0]) if "era_2021_2026" in hold_bounds else 0
    hold_span_ms = h0_span_ms + h1_span_ms
    holdout_years = hold_span_ms / MS_PER_YEAR if hold_span_ms > 0 else 0.0
    discovery_years = max(full_years - holdout_years, 0.0)

    return {
        "era0_span_ms": int(era0_span_ms),
        "era1_span_ms": int(era1_span_ms),
        "era0_years": era0_span_ms / MS_PER_YEAR if era0_span_ms > 0 else 0.0,
        "era1_years": era1_span_ms / MS_PER_YEAR if era1_span_ms > 0 else 0.0,
        "full_years": full_years,
        "holdout_era0_years": h0_span_ms / MS_PER_YEAR if h0_span_ms > 0 else 0.0,
        "holdout_era1_years": h1_span_ms / MS_PER_YEAR if h1_span_ms > 0 else 0.0,
        "holdout_years": holdout_years,
        "discovery_years": discovery_years,
    }


def simulate_portfolio_sweep(
    candidates: Sequence[Mapping[str, Any]],
    cfg: PortfolioExperimentConfig,
    span_info: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Runs causal sweep-line simulation across `era_2015_2019` then `era_2021_2026`,
    resetting all open positions, currency counts, and post-SL cooldowns at the era seam.
    """
    guard_blocks: Dict[str, int] = {
        "STRATEGY_UNIQUENESS": 0,
        "FRIDAY_CUTOFF": 0,
        "POST_SL_COOLDOWN": 0,
        "CONCURRENCY_CAP": 0,
        "SYMBOL_CAP": 0,
        "ASSET_CLASS_CAP": 0,
        "CURRENCY_NET_CAP": 0,
        "CURRENCY_GROSS_CAP": 0,
    }
    admitted: List[Dict[str, Any]] = []
    peak_open_global = 0
    total_open_ms = 0

    for era_name in ERAS_ORDER:
        era_cands = [dict(t) for t in candidates if str(t["era"]) == era_name]
        if not era_cands:
            continue

        # Sort causally by entry_time_ms (no lookahead into exit_time_ms for tie-breaking)
        era_cands.sort(
            key=lambda t: (
                int(t["entry_time_ms"]),
                str(t["strategy_id"]),
                str(t["symbol"]),
                int(t["direction"]),
            )
        )

        open_heap: List[Tuple[int, int, Dict[str, Any]]] = []
        active_by_strategy: Dict[str, int] = {}
        active_by_symbol: Dict[str, int] = {}
        active_by_ac: Dict[str, int] = {}
        ccy_net: Dict[str, int] = defaultdict(int)
        ccy_gross: Dict[str, int] = defaultdict(int)
        last_sl_ms: Dict[str, int] = {}
        open_seq = 0
        conc_events: List[Tuple[int, int]] = []

        def _retire_one(open_t: Dict[str, Any]) -> None:
            o_sid = open_t["strategy_id"]
            o_sym = open_t["symbol"]
            o_ac = open_t["asset_class"]
            active_by_strategy[o_sid] = max(0, active_by_strategy.get(o_sid, 0) - 1)
            active_by_symbol[o_sym] = max(0, active_by_symbol.get(o_sym, 0) - 1)
            active_by_ac[o_ac] = max(0, active_by_ac.get(o_ac, 0) - 1)

            pair = extract_currency_pair(o_sym, o_ac)
            if pair is not None:
                o_dir = int(open_t["direction"])
                base_c, quote_c = pair
                ccy_net[base_c] -= o_dir
                ccy_net[quote_c] += o_dir
                ccy_gross[base_c] = max(0, ccy_gross[base_c] - 1)
                ccy_gross[quote_c] = max(0, ccy_gross[quote_c] - 1)

            if int(open_t["exit_reason"]) == 1 or float(open_t["realized_r"]) <= -0.85:
                xt = int(open_t["exit_time_ms"])
                prev = last_sl_ms.get(o_sym, -1)
                if xt > prev:
                    last_sl_ms[o_sym] = xt

        for cand in era_cands:
            entry_ms = int(cand["entry_time_ms"])
            exit_ms = max(entry_ms, int(cand["exit_time_ms"]))

            while open_heap and open_heap[0][0] <= entry_ms:
                _, _, closed_t = heapq.heappop(open_heap)
                _retire_one(closed_t)

            sid = str(cand["strategy_id"])
            sym = str(cand["symbol"]).upper()
            ac = str(cand["asset_class"]).lower()
            direction = int(cand["direction"])

            blocked_reason: Optional[str] = None

            # 1. Strategy uniqueness (1 active trade per strategy_id)
            if cfg.strategy_uniqueness and active_by_strategy.get(sid, 0) >= 1:
                blocked_reason = "STRATEGY_UNIQUENESS"

            # 2. Friday cutoff hour UTC for forex and metal
            if blocked_reason is None and cfg.friday_cutoff_hour_utc is not None and ac in ("forex", "metal"):
                wkday, hr = _utc_weekday_and_hour(entry_ms)
                if wkday == 4 and hr >= int(cfg.friday_cutoff_hour_utc):
                    blocked_reason = "FRIDAY_CUTOFF"

            # 3. Post-SL symbol cooldown
            if blocked_reason is None and cfg.post_sl_symbol_cooldown_minutes > 0:
                prev_sl = last_sl_ms.get(sym)
                if prev_sl is not None and (entry_ms - prev_sl) < int(cfg.post_sl_symbol_cooldown_minutes) * 60_000:
                    blocked_reason = "POST_SL_COOLDOWN"

            # 4. Portfolio concurrency cap
            if blocked_reason is None and len(open_heap) >= int(cfg.concurrency_cap):
                blocked_reason = "CONCURRENCY_CAP"

            # 5. Per-symbol max concurrent cap
            if blocked_reason is None and active_by_symbol.get(sym, 0) >= int(cfg.symbol_max_concurrent):
                blocked_reason = "SYMBOL_CAP"

            # 6. Asset-class concurrent cap
            if blocked_reason is None and cfg.asset_class_caps:
                ac_cap = cfg.asset_class_caps.get(ac)
                if ac_cap is not None and active_by_ac.get(ac, 0) >= int(ac_cap):
                    blocked_reason = "ASSET_CLASS_CAP"

            # 7. Currency net & gross caps (with hedge exemption when reducing |net|)
            if blocked_reason is None and (cfg.currency_net_cap is not None or cfg.currency_gross_cap is not None):
                pair = extract_currency_pair(sym, ac)
                if pair is not None:
                    effects = ((pair[0], direction), (pair[1], -direction))
                    if cfg.currency_net_cap is not None:
                        max_net = int(cfg.currency_net_cap)
                        for ccy, delta in effects:
                            cur_n = ccy_net.get(ccy, 0)
                            new_n = cur_n + delta
                            if abs(new_n) > max_net and abs(new_n) > abs(cur_n):
                                blocked_reason = "CURRENCY_NET_CAP"
                                break
                    if blocked_reason is None and cfg.currency_gross_cap is not None:
                        max_gross = int(cfg.currency_gross_cap)
                        for ccy, _ in effects:
                            if ccy_gross.get(ccy, 0) + 1 > max_gross:
                                blocked_reason = "CURRENCY_GROSS_CAP"
                                break

            if blocked_reason is not None:
                guard_blocks[blocked_reason] = guard_blocks.get(blocked_reason, 0) + 1
                continue

            # Admit trade
            open_seq += 1
            active_by_strategy[sid] = active_by_strategy.get(sid, 0) + 1
            active_by_symbol[sym] = active_by_symbol.get(sym, 0) + 1
            active_by_ac[ac] = active_by_ac.get(ac, 0) + 1
            pair = extract_currency_pair(sym, ac)
            if pair is not None:
                ccy_net[pair[0]] += direction
                ccy_net[pair[1]] -= direction
                ccy_gross[pair[0]] += 1
                ccy_gross[pair[1]] += 1

            rec = dict(cand)
            rec["exp_id"] = cfg.exp_id
            admitted.append(rec)
            heapq.heappush(open_heap, (exit_ms, open_seq, rec))

            if len(open_heap) > peak_open_global:
                peak_open_global = len(open_heap)
            if exit_ms > entry_ms:
                conc_events.append((entry_ms, 1))
                conc_events.append((exit_ms, -1))

        # Retire remaining open positions at era seam (never carries across 2019-2021 gap)
        while open_heap:
            _, _, closed_t = heapq.heappop(open_heap)
            _retire_one(closed_t)

        # Exact sweep-line open duration in era
        if conc_events:
            conc_events.sort(key=lambda ev: (ev[0], ev[1]))
            cur_o = 0
            prev_ts: Optional[int] = None
            idx_e = 0
            n_e = len(conc_events)
            while idx_e < n_e:
                ts_c = conc_events[idx_e][0]
                if prev_ts is not None and ts_c > prev_ts and cur_o > 0:
                    total_open_ms += cur_o * (ts_c - prev_ts)
                while idx_e < n_e and conc_events[idx_e][0] == ts_c:
                    cur_o += conc_events[idx_e][1]
                    idx_e += 1
                if cur_o > peak_open_global:
                    peak_open_global = cur_o
                prev_ts = ts_c

    full_ms = float((span_info or {}).get("era0_span_ms", 0) + (span_info or {}).get("era1_span_ms", 0))
    if full_ms <= 0.0 and admitted:
        e0_tr = [t for t in admitted if t["era"] == "era_2015_2019"]
        e1_tr = [t for t in admitted if t["era"] == "era_2021_2026"]
        ms0 = max(0, max(t["exit_time_ms"] for t in e0_tr) - min(t["entry_time_ms"] for t in e0_tr)) if e0_tr else 0
        ms1 = max(0, max(t["exit_time_ms"] for t in e1_tr) - min(t["entry_time_ms"] for t in e1_tr)) if e1_tr else 0
        full_ms = float(ms0 + ms1)

    avg_open = (float(total_open_ms) / full_ms) if full_ms > 0.0 else 0.0
    total_blocks = sum(guard_blocks.values())
    return {
        "admitted": admitted,
        "raw_candidates": len(candidates),
        "blocked_trades": total_blocks,
        "guard_blocks": guard_blocks,
        "peak_concurrent_open": int(peak_open_global),
        "avg_concurrent_open": round(avg_open, 4),
    }


# ---------------------------------------------------------------------------
# R-Curve, Equity, Splits, Breakdowns & Lot-Divisor Metrics
# ---------------------------------------------------------------------------
def _ordered_closed_trades(trades: Sequence[Mapping[str, Any]]) -> List[Mapping[str, Any]]:
    return sorted(
        trades,
        key=lambda t: (
            0 if str(t.get("era")) == "era_2015_2019" else 1,
            int(t["exit_time_ms"]),
            int(t["entry_time_ms"]),
            str(t["strategy_id"]),
            str(t["symbol"]),
        ),
    )


def compute_r_curve_metrics(
    trades: Sequence[Mapping[str, Any]],
    years: float,
    lot_divisor: float = 3.0,
) -> Dict[str, Any]:
    """
    Computes pure R-multiple, Pip, fixed-fractional %, and compounded % equity
    metrics at `lot_divisor` (`risk_pct_per_r = 0.75 / lot_divisor`).
    """
    risk_pct_per_r = 0.75 / float(lot_divisor)
    n = len(trades)
    eff_years = max(float(years), 1.0 / 365.25) if n > 0 else max(0.0, float(years))
    if n == 0:
        return {
            "trades": 0,
            "wins": 0,
            "losses": 0,
            "win_rate_pct": 0.0,
            "years": round(eff_years, 4),
            "lot_divisor": round(float(lot_divisor), 2),
            "risk_pct_per_r": round(risk_pct_per_r, 4),
            "net_pips": 0.0,
            "exp_pips": 0.0,
            "profit_factor_pips": 0.0,
            "max_dd_pips": 0.0,
            "total_r": 0.0,
            "ann_r": 0.0,
            "max_dd_r": 0.0,
            "calmar_r": 0.0,
            "exp_r": 0.0,
            "profit_factor_r": 0.0,
            "pure_sl_total_r": 0.0,
            "pure_sl_max_dd_r": 0.0,
            "sharpe": 0.0,
            "sortino": 0.0,
            "implied_fixed_return_pct": 0.0,
            "implied_fixed_max_dd_pct": 0.0,
            "compounded_return_pct": 0.0,
            "compounded_max_dd_pct": 0.0,
            "compounded_ann_return_pct": 0.0,
            "compounded_calmar": 0.0,
        }

    ordered = _ordered_closed_trades(trades)
    r_arr = np.array([float(t["realized_r"]) for t in ordered], dtype=np.float64)
    pure_arr = np.array([float(t["pure_sl_r"]) for t in ordered], dtype=np.float64)
    pips_arr = np.array([float(t["pips"]) for t in ordered], dtype=np.float64)

    wins = int(np.sum(r_arr > 0.0))
    losses = int(np.sum(r_arr < 0.0))
    win_rate_pct = (wins / float(n)) * 100.0

    net_pips = float(np.sum(pips_arr))
    gp_pips = float(np.sum(pips_arr[pips_arr > 0.0]))
    gl_pips = float(np.sum(np.abs(pips_arr[pips_arr < 0.0])))
    pf_pips = (gp_pips / gl_pips) if gl_pips > 1e-9 else (99.99 if gp_pips > 0.0 else 0.0)
    cum_pips = np.cumsum(pips_arr)
    peaks_pips = np.maximum.accumulate(np.concatenate(([0.0], cum_pips)))[1:]
    max_dd_pips = float(np.max(peaks_pips - cum_pips))

    total_r = float(np.sum(r_arr))
    ann_r = total_r / eff_years
    cum_r = np.cumsum(r_arr)
    peaks_r = np.maximum.accumulate(np.concatenate(([0.0], cum_r)))[1:]
    max_dd_r = float(np.max(peaks_r - cum_r))
    calmar_r = (ann_r / max_dd_r) if max_dd_r > 1e-9 else (min(99.99, ann_r) if ann_r > 0.0 else 0.0)

    exp_r = total_r / float(n)
    gp_r = float(np.sum(r_arr[r_arr > 0.0]))
    gl_r = float(np.sum(np.abs(r_arr[r_arr < 0.0])))
    pf_r = (gp_r / gl_r) if gl_r > 1e-9 else (99.99 if gp_r > 0.0 else 0.0)

    pure_total_r = float(np.sum(pure_arr))
    cum_pure = np.cumsum(pure_arr)
    peaks_pure = np.maximum.accumulate(np.concatenate(([0.0], cum_pure)))[1:]
    pure_max_dd_r = float(np.max(peaks_pure - cum_pure))

    sharpe = 0.0
    sortino = 0.0
    if n >= 2:
        sd = float(np.std(r_arr, ddof=1))
        if sd > 1e-9:
            sharpe = exp_r / sd
        down = np.minimum(0.0, r_arr)
        down_sd = float(np.sqrt(np.mean(down * down)))
        if down_sd > 1e-9:
            sortino = exp_r / down_sd
        elif exp_r > 0.0:
            sortino = min(99.99, exp_r / 0.05)

    rfrac = risk_pct_per_r / 100.0
    fixed_ret = total_r * risk_pct_per_r
    fixed_dd = max_dd_r * risk_pct_per_r

    eq = 1.0
    peak_eq = 1.0
    max_dd_frac = 0.0
    for rv in r_arr:
        eq = max(1e-9, eq * (1.0 + float(rv) * rfrac))
        if eq > peak_eq:
            peak_eq = eq
        dd_f = (peak_eq - eq) / peak_eq
        if dd_f > max_dd_frac:
            max_dd_frac = dd_f

    comp_ret = (eq - 1.0) * 100.0
    comp_dd = max_dd_frac * 100.0
    comp_ann = ((eq ** (1.0 / eff_years)) - 1.0) * 100.0 if eq > 0.0 else -100.0
    comp_calmar = (comp_ann / comp_dd) if comp_dd > 1e-9 else (min(99.99, comp_ann) if comp_ann > 0.0 else 0.0)

    return {
        "trades": int(n),
        "wins": wins,
        "losses": losses,
        "win_rate_pct": round(win_rate_pct, 2),
        "years": round(eff_years, 4),
        "lot_divisor": round(float(lot_divisor), 2),
        "risk_pct_per_r": round(risk_pct_per_r, 4),
        "net_pips": round(net_pips, 2),
        "exp_pips": round(net_pips / float(n), 4),
        "profit_factor_pips": round(pf_pips, 4),
        "max_dd_pips": round(max_dd_pips, 2),
        "total_r": round(total_r, 4),
        "ann_r": round(ann_r, 4),
        "max_dd_r": round(max_dd_r, 4),
        "calmar_r": round(calmar_r, 4),
        "exp_r": round(exp_r, 5),
        "profit_factor_r": round(pf_r, 4),
        "pure_sl_total_r": round(pure_total_r, 4),
        "pure_sl_max_dd_r": round(pure_max_dd_r, 4),
        "sharpe": round(sharpe, 4),
        "sortino": round(sortino, 4),
        "implied_fixed_return_pct": round(fixed_ret, 2),
        "implied_fixed_max_dd_pct": round(fixed_dd, 2),
        "compounded_return_pct": round(comp_ret, 2),
        "compounded_max_dd_pct": round(comp_dd, 2),
        "compounded_ann_return_pct": round(comp_ann, 2),
        "compounded_calmar": round(comp_calmar, 4),
    }


def _compute_yearly_breakdown(
    trades: Sequence[Mapping[str, Any]],
    lot_divisor: float = 3.0,
) -> List[Dict[str, Any]]:
    by_yr: Dict[int, List[Mapping[str, Any]]] = defaultdict(list)
    for t in trades:
        yr, _ = _utc_year_and_day_index(int(t["exit_time_ms"]))
        by_yr[yr].append(t)

    years_present = sorted(set(by_yr.keys()) | set(range(2015, 2020)) | set(range(2021, 2027)))
    out: List[Dict[str, Any]] = []
    for yr in years_present:
        sub = by_yr.get(yr, [])
        m = compute_r_curve_metrics(sub, years=1.0, lot_divisor=lot_divisor)
        out.append({
            "year": int(yr),
            "trades": m["trades"],
            "win_rate_pct": m["win_rate_pct"],
            "net_pips": m["net_pips"],
            "total_r": m["total_r"],
            "max_dd_r": m["max_dd_r"],
            "profit_factor_r": m["profit_factor_r"],
            "fixed_return_pct": m["implied_fixed_return_pct"],
            "fixed_max_dd_pct": m["implied_fixed_max_dd_pct"],
            "compounded_return_pct": m["compounded_return_pct"],
            "compounded_max_dd_pct": m["compounded_max_dd_pct"],
        })
    return out


def _compute_group_breakdowns(
    trades: Sequence[Mapping[str, Any]],
    span_info: Mapping[str, Any],
    lot_divisor: float = 3.0,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    total_r_all = sum(float(t["realized_r"]) for t in trades)
    years = max(float(span_info.get("full_years", 0.0)), 1.0 / 365.25)

    by_ac: Dict[str, List[Mapping[str, Any]]] = defaultdict(list)
    by_sym: Dict[str, List[Mapping[str, Any]]] = defaultdict(list)
    for t in trades:
        by_ac[str(t["asset_class"]).lower()].append(t)
        by_sym[str(t["symbol"]).upper()].append(t)

    ac_rows: List[Dict[str, Any]] = []
    for ac in sorted(by_ac.keys()):
        sub = by_ac[ac]
        m = compute_r_curve_metrics(sub, years=years, lot_divisor=lot_divisor)
        strats = len({str(t["strategy_id"]) for t in sub})
        share = (100.0 * m["total_r"] / total_r_all) if abs(total_r_all) > 1e-9 else 0.0
        ac_rows.append({
            "asset_class": ac,
            "active_strategies": strats,
            "trades": m["trades"],
            "win_rate_pct": m["win_rate_pct"],
            "net_pips": m["net_pips"],
            "total_r": m["total_r"],
            "max_dd_r": m["max_dd_r"],
            "profit_factor_r": m["profit_factor_r"],
            "fixed_return_pct": m["implied_fixed_return_pct"],
            "share_of_total_r_pct": round(share, 2),
        })

    sym_rows: List[Dict[str, Any]] = []
    for sym in sorted(by_sym.keys()):
        sub = by_sym[sym]
        m = compute_r_curve_metrics(sub, years=years, lot_divisor=lot_divisor)
        strats = len({str(t["strategy_id"]) for t in sub})
        ac = str(sub[0]["asset_class"]).lower()
        share = (100.0 * m["total_r"] / total_r_all) if abs(total_r_all) > 1e-9 else 0.0
        sym_rows.append({
            "symbol": sym,
            "asset_class": ac,
            "active_strategies": strats,
            "trades": m["trades"],
            "win_rate_pct": m["win_rate_pct"],
            "net_pips": m["net_pips"],
            "total_r": m["total_r"],
            "max_dd_r": m["max_dd_r"],
            "profit_factor_r": m["profit_factor_r"],
            "fixed_return_pct": m["implied_fixed_return_pct"],
            "share_of_total_r_pct": round(share, 2),
        })
    sym_rows.sort(key=lambda r: (-float(r["total_r"]), str(r["symbol"])))
    return ac_rows, sym_rows


# ---------------------------------------------------------------------------
# Rolling 5-Day-Step Prop-Challenge Simulation
# ---------------------------------------------------------------------------
PROP_PROFILES: Tuple[Dict[str, Any], ...] = (
    {"profile_id": "div_3.0", "label": "0.25%/R (div=3.0)", "base_risk_pct": 0.25, "half_risk_dd_pct": None, "daily_stop_pct": None},
    {"profile_id": "div_2.0", "label": "0.375%/R (div=2.0)", "base_risk_pct": 0.375, "half_risk_dd_pct": None, "daily_stop_pct": None},
    {"profile_id": "div_1.5", "label": "0.50%/R (div=1.5)", "base_risk_pct": 0.50, "half_risk_dd_pct": None, "daily_stop_pct": None},
    {"profile_id": "div_1.0", "label": "0.75%/R (div=1.0)", "base_risk_pct": 0.75, "half_risk_dd_pct": None, "daily_stop_pct": None},
    {"profile_id": "075pct_half_dd3", "label": "0.75%/R + half-risk below -3% DD", "base_risk_pct": 0.75, "half_risk_dd_pct": 3.0, "daily_stop_pct": None},
    {"profile_id": "100pct_half_dd3_dstop3", "label": "1.00%/R + half-risk@-3% + 3% daily stop", "base_risk_pct": 1.00, "half_risk_dd_pct": 3.0, "daily_stop_pct": 3.0},
)


def _run_prop_phase(
    ordered_trades: Sequence[Tuple[int, int, int, float]],
    start_idx: int,
    min_entry_ms: int,
    target_pct: float,
    base_risk_pct: float,
    half_risk_dd_pct: Optional[float],
    daily_stop_pct: Optional[float],
    daily_dd_limit_pct: float = 5.0,
    static_max_dd_pct: float = 10.0,
) -> Tuple[str, int, int, float]:
    """
    Simulates a single prop phase (`+8%` P1 or `+5%` P2) on chronological closed trades
    `(exit_ms, entry_ms, exit_day_idx, realized_r)` starting at `start_idx`.
    Returns `(status, end_idx, end_ts_ms, max_dd_seen_pct)`.
    Statuses: `"PASS"`, `"FAIL_DAILY_DD"`, `"FAIL_MAX_DD"`, `"INCOMPLETE"`.
    """
    eq = 100.0
    target_eq = 100.0 + float(target_pct)
    max_dd_floor = 100.0 - float(static_max_dd_pct)
    cur_day: Optional[int] = None
    day_start_eq = 100.0
    halted_days: Dict[int, int] = {}
    max_dd_seen = 0.0

    n = len(ordered_trades)
    for idx in range(start_idx, n):
        xt_ms, et_ms, xt_day, rv = ordered_trades[idx]
        if et_ms < min_entry_ms:
            continue

        if cur_day is None or xt_day != cur_day:
            cur_day = xt_day
            day_start_eq = eq

        et_day = et_ms // MS_PER_DAY
        halt_ts = halted_days.get(et_day)
        if halt_ts is not None and et_ms >= halt_ts:
            continue

        eff_risk = float(base_risk_pct)
        if half_risk_dd_pct is not None and (100.0 - eq) >= float(half_risk_dd_pct):
            eff_risk *= 0.5

        eq += float(rv) * eff_risk
        dd_from_init = max(0.0, 100.0 - eq)
        if dd_from_init > max_dd_seen:
            max_dd_seen = dd_from_init

        if eq <= max_dd_floor + 1e-12:
            return "FAIL_MAX_DD", idx + 1, xt_ms, max_dd_seen

        daily_loss_pct = ((day_start_eq - eq) / max(day_start_eq, 1e-9)) * 100.0
        if daily_loss_pct >= float(daily_dd_limit_pct) - 1e-12:
            return "FAIL_DAILY_DD", idx + 1, xt_ms, max_dd_seen

        if daily_stop_pct is not None and daily_loss_pct >= float(daily_stop_pct) - 1e-12:
            if xt_day not in halted_days:
                halted_days[xt_day] = xt_ms

        if eq >= target_eq - 1e-12:
            return "PASS", idx + 1, xt_ms, max_dd_seen

    last_ts = ordered_trades[-1][0] if n > 0 else min_entry_ms
    return "INCOMPLETE", n, last_ts, max_dd_seen


def simulate_rolling_prop_challenges(
    admitted_trades: Sequence[Mapping[str, Any]],
    *,
    step_days: int = 5,
    p1_target_pct: float = 8.0,
    p2_target_pct: float = 5.0,
    daily_dd_limit_pct: float = 5.0,
    static_max_dd_pct: float = 10.0,
) -> List[Dict[str, Any]]:
    """
    Runs rolling 5-day-step 2-phase prop-challenge evaluations independently inside
    `era_2015_2019` and `era_2021_2026` across all 6 `PROP_PROFILES`.
    """
    era_records: List[Tuple[str, List[Tuple[int, int, int, float]], List[int], List[int]]] = []
    for era_name in ERAS_ORDER:
        sub = _ordered_closed_trades([t for t in admitted_trades if str(t["era"]) == era_name])
        if not sub:
            continue
        tuples = [
            (
                int(t["exit_time_ms"]),
                int(t["entry_time_ms"]),
                int(t["exit_time_ms"]) // MS_PER_DAY,
                float(t["realized_r"]),
            )
            for t in sub
        ]
        exit_arr = [x[0] for x in tuples]
        first_day_ms = (min(int(t["entry_time_ms"]) for t in sub) // MS_PER_DAY) * MS_PER_DAY
        last_ms = max(int(t["exit_time_ms"]) for t in sub)
        step_ms = int(step_days) * MS_PER_DAY
        starts: List[int] = []
        cur = first_day_ms
        min_runway = 14 * MS_PER_DAY if (last_ms - first_day_ms) > 21 * MS_PER_DAY else 0
        while cur <= last_ms - min_runway:
            starts.append(cur)
            cur += step_ms
        if not starts:
            starts = [first_day_ms]
        era_records.append((era_name, tuples, exit_arr, starts))

    results: List[Dict[str, Any]] = []
    for prof in PROP_PROFILES:
        total_starts = 0
        p1_pass = 0
        both_pass = 0
        fail_daily = 0
        fail_max = 0
        incomplete = 0
        p1_days_list: List[float] = []
        both_days_list: List[float] = []
        worst_dd_seen = 0.0

        for _, tuples, exit_arr, starts in era_records:
            for start_ms in starts:
                total_starts += 1
                idx0 = bisect.bisect_left(exit_arr, start_ms)
                st1, next_idx, p1_end_ms, dd1 = _run_prop_phase(
                    tuples,
                    start_idx=idx0,
                    min_entry_ms=start_ms,
                    target_pct=p1_target_pct,
                    base_risk_pct=prof["base_risk_pct"],
                    half_risk_dd_pct=prof["half_risk_dd_pct"],
                    daily_stop_pct=prof["daily_stop_pct"],
                    daily_dd_limit_pct=daily_dd_limit_pct,
                    static_max_dd_pct=static_max_dd_pct,
                )
                worst_dd_seen = max(worst_dd_seen, dd1)
                if st1 == "FAIL_DAILY_DD":
                    fail_daily += 1
                    continue
                if st1 == "FAIL_MAX_DD":
                    fail_max += 1
                    continue
                if st1 == "INCOMPLETE":
                    incomplete += 1
                    continue

                p1_pass += 1
                p1_days = max(0.0, float(p1_end_ms - start_ms) / float(MS_PER_DAY))
                p1_days_list.append(p1_days)

                st2, _, p2_end_ms, dd2 = _run_prop_phase(
                    tuples,
                    start_idx=next_idx,
                    min_entry_ms=p1_end_ms + 1,
                    target_pct=p2_target_pct,
                    base_risk_pct=prof["base_risk_pct"],
                    half_risk_dd_pct=prof["half_risk_dd_pct"],
                    daily_stop_pct=prof["daily_stop_pct"],
                    daily_dd_limit_pct=daily_dd_limit_pct,
                    static_max_dd_pct=static_max_dd_pct,
                )
                worst_dd_seen = max(worst_dd_seen, dd2)
                if st2 == "FAIL_DAILY_DD":
                    fail_daily += 1
                elif st2 == "FAIL_MAX_DD":
                    fail_max += 1
                elif st2 == "INCOMPLETE":
                    incomplete += 1
                else:
                    both_pass += 1
                    tot_days = max(0.0, float(p2_end_ms - start_ms) / float(MS_PER_DAY))
                    both_days_list.append(tot_days)

        completed = both_pass + fail_daily + fail_max
        results.append({
            "profile_id": prof["profile_id"],
            "label": prof["label"],
            "base_risk_pct": prof["base_risk_pct"],
            "half_risk_dd_pct": prof["half_risk_dd_pct"],
            "daily_stop_pct": prof["daily_stop_pct"],
            "total_starts": total_starts,
            "p1_pass_count": p1_pass,
            "both_pass_count": both_pass,
            "fail_daily_dd_count": fail_daily,
            "fail_max_dd_count": fail_max,
            "incomplete_count": incomplete,
            "p1_pass_rate_pct": round((100.0 * p1_pass / total_starts) if total_starts else 0.0, 2),
            "both_pass_rate_pct": round((100.0 * both_pass / total_starts) if total_starts else 0.0, 2),
            "completed_both_pass_rate_pct": round((100.0 * both_pass / completed) if completed else 0.0, 2),
            "median_days_to_p1": round(float(np.median(p1_days_list)), 1) if p1_days_list else 0.0,
            "median_days_to_both": round(float(np.median(both_days_list)), 1) if both_days_list else 0.0,
            "p90_days_to_both": round(float(np.percentile(both_days_list, 90)), 1) if both_days_list else 0.0,
            "worst_dd_pct_seen": round(worst_dd_seen, 2),
        })
    return results


# ---------------------------------------------------------------------------
# Full Campaign Orchestration & Markdown / CSV / JSON Export
# ---------------------------------------------------------------------------
def _write_trades_csv(path: Path, trades: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    ordered = _ordered_closed_trades(trades)
    with open(tmp_p, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(OUTPUT_TRADE_COLUMNS))
        writer.writeheader()
        for t in ordered:
            row = {k: (str(t[k]).replace("$", "") if isinstance(t[k], str) else t[k]) for k in OUTPUT_TRADE_COLUMNS}
            writer.writerow(row)
    txt = tmp_p.read_text(encoding="utf-8")
    if "$" in txt:
        raise AssertionError(f"Forbidden '$' found in {path}")
    os.replace(tmp_p, path)


def _render_report_markdown(
    master_report: Mapping[str, Any],
    lot_prop_report: Mapping[str, Any],
) -> str:
    rows = list(master_report.get("comparison_rows") or [])
    exps = dict(master_report.get("experiments") or {})
    lines: List[str] = [
        "# v5.1 Full 10.73-Year Multi-Asset Backtest & Portfolio Deployment Report",
        "",
        "> [!NOTE]",
        "> Strictly causal raw-tick simulation (`tick_engine.core.engine.run_matching_loop`, `enforce_subsequent_tick=True`) across two discontinuous eras (`era_2015_2019` and `era_2021_2026`, zero 2020 gap stitching, state & cooldowns reset at the era seam). All figures are reported strictly in **Pips, R-Multiples, Lots, and Percentage Returns** (zero currency symbols).",
        "",
        "## 1. 12-Configuration Portfolio Matrix (`lot_divisor = 3.0`, `0.25%` per 1R)",
        "",
        "| Config (`exp_id`) | Trades | Win % | Net Pips | Total R | Ann R | Max DD R | Calmar R | PF (R) | Fixed Ret % | Fixed DD % | Comp Ret % | Comp DD % | Holdout R | HO Calmar | Peak Open |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in rows:
        lines.append(
            f"| `{r['exp_id']}` | {r['trades']:,} | {r['win_rate_pct']:.2f}% | {r['net_pips']:+,.1f} | "
            f"{r['total_r']:+.2f}R | {r['ann_r']:+.2f}R | {r['max_dd_r']:.2f}R | {r['calmar_r']:.2f} | "
            f"{r['profit_factor_r']:.3f} | {r['implied_fixed_return_pct']:+.2f}% | {r['implied_fixed_max_dd_pct']:.2f}% | "
            f"{r['compounded_return_pct']:+,.2f}% | {r['compounded_max_dd_pct']:.2f}% | "
            f"{r['holdout_total_r']:+.2f}R | {r['holdout_calmar_r']:.2f} | {r['peak_concurrent_open']} |"
        )

    lines.extend([
        "",
        "## 2. Era Stability & Discovery vs Blind Holdout (`4` Headline Configs)",
        "",
        "| Config (`exp_id`) | Era / Split | Years | Trades | Win % | Total R | Ann R | Max DD R | Calmar R | PF (R) | Comp Ret % | Comp DD % |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for cid in HEADLINE_CONFIG_IDS:
        exp_obj = exps.get(cid) or {}
        splits = exp_obj.get("splits") or {}
        for sk in ("era_2015_2019", "era_2021_2026", "discovery_only", "blind_holdout"):
            sm = splits.get(sk) or {}
            lines.append(
                f"| `{cid}` | `{sk}` | {sm.get('years', 0.0):.2f} | {sm.get('trades', 0):,} | "
                f"{sm.get('win_rate_pct', 0.0):.2f}% | {sm.get('total_r', 0.0):+.2f}R | {sm.get('ann_r', 0.0):+.2f}R | "
                f"{sm.get('max_dd_r', 0.0):.2f}R | {sm.get('calmar_r', 0.0):.2f} | {sm.get('profit_factor_r', 0.0):.3f} | "
                f"{sm.get('compounded_return_pct', 0.0):+,.2f}% | {sm.get('compounded_max_dd_pct', 0.0):.2f}% |"
            )

    primary_id = "v51_nonov_shield24_ccy4" if "v51_nonov_shield24_ccy4" in exps else (rows[0]["exp_id"] if rows else "")
    if primary_id and primary_id in exps:
        prim = exps[primary_id]
        lines.extend([
            "",
            f"## 3. Year-by-Year Breakdown (`{primary_id}`, `lot_divisor = 3.0`)",
            "",
            "| Year | Trades | Win % | Net Pips | Total R | Max DD R | PF (R) | Fixed Ret % | Fixed DD % | Comp Ret % | Comp DD % |",
            "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for yr in prim.get("yearly_breakdown") or []:
            lines.append(
                f"| {yr['year']} | {yr['trades']:,} | {yr['win_rate_pct']:.2f}% | {yr['net_pips']:+,.1f} | "
                f"{yr['total_r']:+.2f}R | {yr['max_dd_r']:.2f}R | {yr['profit_factor_r']:.3f} | "
                f"{yr['fixed_return_pct']:+.2f}% | {yr['fixed_max_dd_pct']:.2f}% | "
                f"{yr['compounded_return_pct']:+.2f}% | {yr['compounded_max_dd_pct']:.2f}% |"
            )

        lines.extend([
            "",
            f"## 4. Per-Asset-Class & Per-Symbol Contribution (`{primary_id}`)",
            "",
            "| Asset Class | Active Strats | Trades | Win % | Net Pips | Total R | Max DD R | PF (R) | Share of R |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for ac in prim.get("per_asset_class") or []:
            lines.append(
                f"| `{ac['asset_class']}` | {ac['active_strategies']} | {ac['trades']:,} | {ac['win_rate_pct']:.2f}% | "
                f"{ac['net_pips']:+,.1f} | {ac['total_r']:+.2f}R | {ac['max_dd_r']:.2f}R | {ac['profit_factor_r']:.3f} | "
                f"{ac['share_of_total_r_pct']:.2f}% |"
            )

        lines.extend([
            "",
            "| Symbol | Asset Class | Active Strats | Trades | Win % | Net Pips | Total R | Max DD R | PF (R) | Share of R |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for sy in prim.get("per_symbol") or []:
            lines.append(
                f"| `{sy['symbol']}` | `{sy['asset_class']}` | {sy['active_strategies']} | {sy['trades']:,} | {sy['win_rate_pct']:.2f}% | "
                f"{sy['net_pips']:+,.1f} | {sy['total_r']:+.2f}R | {sy['max_dd_r']:.2f}R | {sy['profit_factor_r']:.3f} | "
                f"{sy['share_of_total_r_pct']:.2f}% |"
            )

    lines.extend([
        "",
        "## 5. Lot-Divisor Scaling (`3.0 / 2.0 / 1.5 / 1.0`) & Rolling 5-Day-Step Prop Challenge",
        "",
        "| Headline Config | Divisor | Risk/1R % | Fixed Ret % | Fixed DD % | Comp Ret % | Comp DD % | Comp Calmar |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    lot_map = dict(lot_prop_report.get("lot_divisor_scaling") or {})
    prop_map = dict(lot_prop_report.get("prop_challenge_rolling_5d") or {})
    for cid in HEADLINE_CONFIG_IDS:
        for lrec in lot_map.get(cid) or []:
            lines.append(
                f"| `{cid}` | {lrec['lot_divisor']:.1f} | {lrec['risk_pct_per_r']:.3f}% | "
                f"{lrec['implied_fixed_return_pct']:+.2f}% | {lrec['implied_fixed_max_dd_pct']:.2f}% | "
                f"{lrec['compounded_return_pct']:+,.2f}% | {lrec['compounded_max_dd_pct']:.2f}% | "
                f"{lrec['compounded_calmar']:.2f} |"
            )

    lines.extend([
        "",
        "### Rolling 5-Day-Step Prop Challenge (`+8%` P1 / `+5%` P2, `5%` Daily DD, `10%` Static Max DD)",
        "",
        "| Headline Config | Risk Profile | Starts | P1 Pass % | Both Pass % | Completed Pass % | Fail Daily | Fail Max DD | Med Days P1 / Both |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for cid in HEADLINE_CONFIG_IDS:
        for pr in prop_map.get(cid) or []:
            lines.append(
                f"| `{cid}` | {pr['label']} | {pr['total_starts']} | {pr['p1_pass_rate_pct']:.2f}% | "
                f"{pr['both_pass_rate_pct']:.2f}% | {pr['completed_both_pass_rate_pct']:.2f}% | "
                f"{pr['fail_daily_dd_count']} | {pr['fail_max_dd_count']} | "
                f"{pr['median_days_to_p1']:.1f}d / {pr['median_days_to_both']:.1f}d |"
            )

    lines.append("")
    return "\n".join(lines).replace("$", "")


def run_v51_portfolio_campaign(
    *,
    trades_1x_path: Path = DEFAULT_TRADES_1X_PATH,
    trades_stress_path: Path = DEFAULT_TRADES_STRESS_PATH,
    spans_json_path: Optional[Path] = DEFAULT_SPANS_JSON_PATH,
    out_dir: Path = BACKTEST_RESULTS_DIR,
    report_md_path: Path = DEFAULT_REPORT_MD_PATH,
    lot_divisor: float = 3.0,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Runs all 12 v5.1 portfolio configurations, computes Discovery/Holdout,
    year-by-year, asset-class, symbol, lot-divisor scaling, and rolling
    5-day-step prop-challenge metrics, and exports sanitized reports.
    """
    raw_1x = load_raw_trades_csv(trades_1x_path)
    raw_stress = load_raw_trades_csv(trades_stress_path) if trades_stress_path.is_file() else []
    symbol_era_spans = load_era_spans_json(spans_json_path)

    out_dir.mkdir(parents=True, exist_ok=True)
    comparison_rows: List[Dict[str, Any]] = []
    experiments_map: Dict[str, Any] = {}
    lot_scaling_map: Dict[str, List[Dict[str, Any]]] = {}
    prop_map: Dict[str, List[Dict[str, Any]]] = {}

    for cfg in EXPERIMENT_CONFIGS:
        src_trades = raw_stress if cfg.pass_type == "stress13x" else raw_1x
        if cfg.pass_type == "stress13x" and not src_trades:
            src_trades = raw_1x

        candidates = _filter_candidates_for_config(src_trades, cfg)
        elig_syms = sorted({str(t["symbol"]).upper() for t in candidates})
        span_info = compute_span_years_for_symbols(elig_syms, symbol_era_spans, candidates)

        sim = simulate_portfolio_sweep(candidates, cfg, span_info=span_info)
        admitted = sim["admitted"]

        _write_trades_csv(out_dir / f"trades_{cfg.exp_id}.csv", admitted)

        era0_trades = [t for t in admitted if t["era"] == "era_2015_2019"]
        era1_trades = [t for t in admitted if t["era"] == "era_2021_2026"]
        hold_trades = [t for t in admitted if int(t["is_holdout"]) == 1]
        disc_trades = [t for t in admitted if int(t["is_holdout"]) == 0]
        hold0_trades = [t for t in hold_trades if t["era"] == "era_2015_2019"]
        hold1_trades = [t for t in hold_trades if t["era"] == "era_2021_2026"]

        full_m = compute_r_curve_metrics(admitted, span_info["full_years"], lot_divisor=lot_divisor)
        splits = {
            "full_period": full_m,
            "era_2015_2019": compute_r_curve_metrics(era0_trades, span_info["era0_years"], lot_divisor=lot_divisor),
            "era_2021_2026": compute_r_curve_metrics(era1_trades, span_info["era1_years"], lot_divisor=lot_divisor),
            "discovery_only": compute_r_curve_metrics(disc_trades, span_info["discovery_years"], lot_divisor=lot_divisor),
            "blind_holdout": compute_r_curve_metrics(hold_trades, span_info["holdout_years"], lot_divisor=lot_divisor),
            "blind_holdout_2015_2019": compute_r_curve_metrics(hold0_trades, span_info["holdout_era0_years"], lot_divisor=lot_divisor),
            "blind_holdout_2021_2026": compute_r_curve_metrics(hold1_trades, span_info["holdout_era1_years"], lot_divisor=lot_divisor),
        }

        yearly = _compute_yearly_breakdown(admitted, lot_divisor=lot_divisor)
        per_ac, per_sym = _compute_group_breakdowns(admitted, span_info, lot_divisor=lot_divisor)

        active_strats = len({str(t["strategy_id"]) for t in admitted})
        active_syms = len({str(t["symbol"]) for t in admitted})

        exp_payload = sanitize_zero_dollar_obj({
            "exp_id": cfg.exp_id,
            "description": cfg.description,
            "pass_type": cfg.pass_type,
            "subset": cfg.subset,
            "asset_classes": list(cfg.asset_classes),
            "tiers": list(cfg.tiers) if cfg.tiers else ["ALL"],
            "span_info": span_info,
            "summary": full_m,
            "splits": splits,
            "yearly_breakdown": yearly,
            "per_asset_class": per_ac,
            "per_symbol": per_sym,
            "concurrency": {
                "active_strategies_count": active_strats,
                "active_symbols_count": active_syms,
                "peak_concurrent_open": sim["peak_concurrent_open"],
                "avg_concurrent_open": sim["avg_concurrent_open"],
            },
            "guard_audit": {
                "raw_candidates": sim["raw_candidates"],
                "admitted_trades": len(admitted),
                "blocked_trades": sim["blocked_trades"],
                "guard_blocks": sim["guard_blocks"],
            },
        })
        experiments_map[cfg.exp_id] = exp_payload

        hold_m = splits["blind_holdout"]
        disc_m = splits["discovery_only"]
        comparison_rows.append(sanitize_zero_dollar_obj({
            "exp_id": cfg.exp_id,
            "pass_type": cfg.pass_type,
            "subset": cfg.subset,
            "trades": full_m["trades"],
            "win_rate_pct": full_m["win_rate_pct"],
            "years": full_m["years"],
            "net_pips": full_m["net_pips"],
            "max_dd_pips": full_m["max_dd_pips"],
            "total_r": full_m["total_r"],
            "ann_r": full_m["ann_r"],
            "max_dd_r": full_m["max_dd_r"],
            "calmar_r": full_m["calmar_r"],
            "exp_r": full_m["exp_r"],
            "profit_factor_r": full_m["profit_factor_r"],
            "sharpe": full_m["sharpe"],
            "sortino": full_m["sortino"],
            "implied_fixed_return_pct": full_m["implied_fixed_return_pct"],
            "implied_fixed_max_dd_pct": full_m["implied_fixed_max_dd_pct"],
            "compounded_return_pct": full_m["compounded_return_pct"],
            "compounded_max_dd_pct": full_m["compounded_max_dd_pct"],
            "holdout_trades": hold_m["trades"],
            "holdout_years": hold_m["years"],
            "holdout_total_r": hold_m["total_r"],
            "holdout_ann_r": hold_m["ann_r"],
            "holdout_max_dd_r": hold_m["max_dd_r"],
            "holdout_calmar_r": hold_m["calmar_r"],
            "holdout_pf_r": hold_m["profit_factor_r"],
            "disc_trades": disc_m["trades"],
            "disc_total_r": disc_m["total_r"],
            "disc_calmar_r": disc_m["calmar_r"],
            "active_strategies_count": active_strats,
            "active_symbols_count": active_syms,
            "peak_concurrent_open": sim["peak_concurrent_open"],
            "avg_concurrent_open": sim["avg_concurrent_open"],
            "blocked_trades": sim["blocked_trades"],
        }))

        if cfg.exp_id in HEADLINE_CONFIG_IDS:
            lot_scaling_map[cfg.exp_id] = [
                compute_r_curve_metrics(admitted, span_info["full_years"], lot_divisor=div)
                for div in LOT_DIVISORS
            ]
            prop_map[cfg.exp_id] = simulate_rolling_prop_challenges(admitted)

    master_report = sanitize_zero_dollar_obj({
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "lot_divisor": float(lot_divisor),
        "risk_pct_per_r": round(0.75 / float(lot_divisor), 4),
        "experiments_count": len(comparison_rows),
        "comparison_rows": comparison_rows,
        "experiments": experiments_map,
    })
    _atomic_write_json(out_dir / "V51_CAMPAIGN_MASTER_REPORT.json", master_report)

    csv_path = out_dir / "V51_CAMPAIGN_MASTER_REPORT.csv"
    tmp_csv = csv_path.with_name(f".{csv_path.name}.tmp.{os.getpid()}")
    if comparison_rows:
        fieldnames = list(comparison_rows[0].keys())
        with open(tmp_csv, "w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            for r in comparison_rows:
                writer.writerow(r)
        assert_zero_dollar_tree(comparison_rows, csv_path.name)
        if "$" in tmp_csv.read_text(encoding="utf-8"):
            raise AssertionError(f"Forbidden '$' in {csv_path}")
        os.replace(tmp_csv, csv_path)

    lot_prop_report = sanitize_zero_dollar_obj({
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "headline_configs": list(HEADLINE_CONFIG_IDS),
        "lot_divisors": list(LOT_DIVISORS),
        "prop_rules": {
            "step_days": 5,
            "phase1_target_pct": 8.0,
            "phase2_target_pct": 5.0,
            "daily_dd_limit_pct": 5.0,
            "static_max_dd_pct": 10.0,
        },
        "lot_divisor_scaling": lot_scaling_map,
        "prop_challenge_rolling_5d": prop_map,
    })
    _atomic_write_json(out_dir / "V51_LOT_AND_PROP_ANALYSIS.json", lot_prop_report)

    md_text = _render_report_markdown(master_report, lot_prop_report)
    _atomic_write_text(report_md_path, md_text)

    return master_report, lot_prop_report


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="v5.1 Event-Driven Multi-Asset Portfolio Simulator & Prop Evaluator.")
    parser.add_argument("--input-1x", type=Path, default=DEFAULT_TRADES_1X_PATH)
    parser.add_argument("--input-stress13x", type=Path, default=DEFAULT_TRADES_STRESS_PATH)
    parser.add_argument("--spans-json", type=Path, default=DEFAULT_SPANS_JSON_PATH)
    parser.add_argument("--out-dir", type=Path, default=BACKTEST_RESULTS_DIR)
    parser.add_argument("--report-md", type=Path, default=DEFAULT_REPORT_MD_PATH)
    parser.add_argument("--lot-divisor", type=float, default=3.0)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    master, _ = run_v51_portfolio_campaign(
        trades_1x_path=args.input_1x,
        trades_stress_path=args.input_stress13x,
        spans_json_path=args.spans_json,
        out_dir=args.out_dir,
        report_md_path=args.report_md,
        lot_divisor=float(args.lot_divisor),
    )
    print(
        f"[V5.1 PORTFOLIO SIM DONE] configs={master['experiments_count']} -> "
        f"{args.out_dir / 'V51_CAMPAIGN_MASTER_REPORT.csv'}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
