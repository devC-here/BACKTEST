#!/usr/bin/env python3
"""
High-Fidelity Deployed v5.0.11 Portfolio Backtest Simulator
===========================================================
Self-contained multi-asset causal portfolio simulator reproducing the deployed
TRD v5.0.11 30-strategy FX fleet across 8 active pairs (USDJPY permanently excluded).

Features:
  - Strict standalone package isolation (zero imports from parent `H1-ONLINE`).
  - Dual evaluation kernels (`"fast"` precomputed causal vs `"exact_window"`
    rolling 3,000-bar `build_symbol_m15_bundle` + `evaluate_v5_strategy_on_bar`)
    with bit-exact signal, exit, and guardrail parity.
  - Complete 4-mode ablation engine:
      * `"deployed"`    (v5.0.11: Guards 1-10, smart ranking/tapering/cluster cut, 20 slots, 1/3x)
      * `"v509-binary"` (v5.0.9:  Guards 1-10, 20 slots, binary blocks, 1/3x)
      * `"v502-shield"` (v5.0.2:  Guards 1-8, 20 slots, no Guard 9/10, 1/3x)
      * `"v500-raw"`    (v5.0.0:  unconstrained 30 slots, 1x risk, no Guards 1-10)
  - Discontinuous era isolation (resets open positions, correlation bar cache,
    controller, queues, and cooldowns between eras).
  - Pure Pip & R-Multiple reporting (`AGENTS.md` Rules 4, 7, 8) with mandatory
    All-30 and Top-15 strategy groups.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
import datetime
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


_PKG_ROOT: Path = Path(__file__).resolve().parent.parent
if str(_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT))

if __package__ and __package__.startswith("deployed_v5_backtest"):
    from deployed_v5_backtest.engine.correlation_guard import (
        CorrelationRiskGuard,
        clean_fx_symbol,
        compute_signal_conviction_score,
    )
    from deployed_v5_backtest.engine.trade_controller import (
        PIP_SIZES as TC_PIP_SIZES,
        PIP_VALUES_PER_LOT_USD,
        TradeController,
    )
    from deployed_v5_backtest.engine.v5_live_engine import (
        V5_BASE_EURUSD_RISK_1X_USD,
        V5_LOT_DIVISOR,
        _check_loss_cooldown_blocked,
        _compute_bid_ask_ohlc,
        _get_family_ind,
        _load_core_modules,
        _weekend_rollover_reason,
        build_symbol_m15_bundle,
        compute_v5_lot,
        evaluate_v5_strategy_on_bar,
        load_v5_fleet_roster,
        resolve_v5_active_family,
    )
    from deployed_v5_backtest.tick_engine.core.config import (
        PIP_SIZES,
        PIP_VALUES_USD,
        get_friction_pips,
    )
else:
    from engine.correlation_guard import (
        CorrelationRiskGuard,
        clean_fx_symbol,
        compute_signal_conviction_score,
    )
    from engine.trade_controller import (
        PIP_SIZES as TC_PIP_SIZES,
        PIP_VALUES_PER_LOT_USD,
        TradeController,
    )
    from engine.v5_live_engine import (
        V5_BASE_EURUSD_RISK_1X_USD,
        V5_LOT_DIVISOR,
        _check_loss_cooldown_blocked,
        _compute_bid_ask_ohlc,
        _get_family_ind,
        _load_core_modules,
        _weekend_rollover_reason,
        build_symbol_m15_bundle,
        compute_v5_lot,
        evaluate_v5_strategy_on_bar,
        load_v5_fleet_roster,
        resolve_v5_active_family,
    )
    from tick_engine.core.config import (
        PIP_SIZES,
        PIP_VALUES_USD,
        get_friction_pips,
    )


VALID_MODES: Tuple[str, ...] = ("deployed", "v509-binary", "v502-shield", "v500-raw")
VALID_KERNELS: Tuple[str, ...] = ("fast", "exact_window")
VALID_PLACEMENT_MODES: Tuple[str, ...] = (
    "single",
    "confirm_stop_25",
    "pullback_limit_25",
    "partial_tp_100",
)

_FADE_KEYWORDS: Tuple[str, ...] = (
    "FADE",
    "REBOUND",
    "BOUNCE",
    "CAMARILLA",
    "EXHAUSTION",
    "PIVOT_WALL",
)

_RISK_MODEL_KEYS: Tuple[str, ...] = (
    "calibration_mode",
    "target_portfolio_risk_pct",
    "concurrency_cap",
    "base_risk_dollars",
    "eurusd_ref_pip_value_usd",
    "base_account_size",
    "lot_divisor",
    "min_lot_size",
    "symbol_max_concurrent",
    "strategy_uniqueness",
    "daily_max_trades_per_strategy",
    "candle_cooldown_bars",
    "symbol_candle_cooldown_bars",
    "symbol_anti_clustering",
    "post_sl_symbol_cooldown_minutes",
    "clone_thesis_guard",
    "room_making_loss_50pct",
    "dynamic_scaling",
    "pip_values_usd",
)

_CORR_GUARD_KEYS: Tuple[str, ...] = (
    "enabled",
    "corr_timeframe_minutes",
    "corr_lookback_bars",
    "min_overlap_bars",
    "max_bar_cache",
    "max_net_currency_slots",
    "max_gross_currency_slots",
    "corr_timing_threshold",
    "corr_timing_cooldown_minutes",
    "corr_adverse_threshold",
    "corr_adverse_loss_pct",
    "corr_cluster_threshold",
    "max_correlated_cluster_slots",
    "conflict_alert_threshold",
    "enable_signal_ranking",
    "enable_lot_tapering",
    "corr_taper_start",
    "corr_taper_full",
    "corr_taper_min_scale",
    "ccy_cap_edge_scale",
    "enable_cluster_room_making",
)

_ALL_GUARD_CODES: Tuple[str, ...] = (
    "FRIDAY_CHOP_CUTOFF",
    "LONDON_FADE_GUARD",
    "POST_SL_SYMBOL_COOLDOWN",
    "SYMBOL_CAP",
    "CLONE_THESIS_GUARD",
    "DAILY_STRATEGY_CAP",
    "STRATEGY_CANDLE_COOLDOWN",
    "SYMBOL_CANDLE_COOLDOWN",
    "CURRENCY_NET_CAP",
    "CURRENCY_GROSS_CAP",
    "CORR_ADVERSE_DRAWDOWN",
    "CORR_TIMING_COOLDOWN",
    "CORR_CLUSTER_CAP",
)


@dataclass
class SimulationConfig:
    """Configuration for a deployed v5.0.11 portfolio backtest run."""

    mode: str = "deployed"
    eval_kernel: str = "fast"
    warmup_bars: int = 300
    compounding: bool = True
    include_ecn_friction: bool = True
    close_open_at_era_end: bool = True
    starting_equity: float = 10000.0
    config_path: Optional[str] = None
    config_overrides: Dict[str, Any] = field(default_factory=dict)
    symbols: Optional[List[str]] = None
    exact_window_bars: int = 3000
    verbose: bool = False
    exclude_strategies: Tuple[str, ...] = ()
    placement_mode: str = "single"


def _normalize_exclude_strategies(
    exclude_strategies: Optional[Iterable[str]],
) -> Tuple[str, ...]:
    """Normalizes excluded strategy IDs into a deduplicated, whitespace-trimmed tuple."""
    if not exclude_strategies:
        return ()
    raw_items = (
        exclude_strategies.split(",")
        if isinstance(exclude_strategies, str)
        else exclude_strategies
    )
    seen: set[str] = set()
    cleaned: List[str] = []
    for item in raw_items:
        sid = str(item).strip()
        if sid and sid not in seen:
            seen.add(sid)
            cleaned.append(sid)
    return tuple(cleaned)


@dataclass
class BacktestResult:
    """Complete pure-Pip & R-Multiple output of a portfolio simulation."""

    mode: str
    eval_kernel: str
    config: SimulationConfig
    symbols: List[str]
    summary: Dict[str, Any]
    groups: Dict[str, Dict[str, Any]]
    per_strategy: List[Dict[str, Any]]
    per_symbol: List[Dict[str, Any]]
    era_summaries: Dict[str, Dict[str, Any]]
    trades: List[Dict[str, Any]]
    guard_audit: Dict[str, Any]
    elapsed_sec: float = 0.0


def _deep_merge_dict(base: Dict[str, Any], patch: Mapping[str, Any]) -> Dict[str, Any]:
    """Recursively merges `patch` into a fresh copy of `base` without mutating inputs."""
    out = copy.deepcopy(base)
    for k, v in patch.items():
        if isinstance(v, Mapping) and isinstance(out.get(k), dict):
            out[k] = _deep_merge_dict(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _apply_flat_or_nested_overrides(
    cfg: Dict[str, Any],
    overrides: Optional[Mapping[str, Any]],
) -> Tuple[Dict[str, Any], set[str]]:
    """Applies flat, dotted, or nested overrides cleanly onto an in-memory config copy."""
    merged = copy.deepcopy(cfg)
    explicit_keys: set[str] = set()
    if not overrides:
        return merged, explicit_keys

    rm = merged.setdefault("risk_model", {})
    cg = rm.setdefault("correlation_guardrails", {})

    for key, val in overrides.items():
        if isinstance(val, Mapping) and key in ("risk_model", "correlation_guardrails"):
            if key == "risk_model":
                merged["risk_model"] = _deep_merge_dict(rm, val)
                rm = merged["risk_model"]
                cg = rm.setdefault("correlation_guardrails", {})
                explicit_keys.update(str(sk) for sk in val.keys())
            else:
                rm["correlation_guardrails"] = _deep_merge_dict(cg, val)
                cg = rm["correlation_guardrails"]
                explicit_keys.update(str(sk) for sk in val.keys())
            continue

        explicit_keys.add(str(key))
        if key == "concurrency_cap":
            merged["concurrency_cap"] = val
            rm["concurrency_cap"] = val
        elif key in _RISK_MODEL_KEYS:
            rm[key] = copy.deepcopy(val)
        elif key in _CORR_GUARD_KEYS:
            cg[key] = copy.deepcopy(val)
        else:
            merged[key] = copy.deepcopy(val)

    return merged, explicit_keys


def _resolve_runtime_settings(sim_cfg: SimulationConfig) -> Dict[str, Any]:
    """Resolves mode-specific guardrails, sizing, and correlation config in memory."""
    mode = str(sim_cfg.mode or "deployed").strip().lower()
    if mode not in VALID_MODES:
        raise ValueError(f"Unsupported simulation mode {sim_cfg.mode!r}; expected one of {VALID_MODES}.")

    eval_kernel = str(sim_cfg.eval_kernel or "fast").strip().lower()
    if eval_kernel not in VALID_KERNELS:
        raise ValueError(
            f"Unsupported eval_kernel {sim_cfg.eval_kernel!r}; expected one of {VALID_KERNELS}."
        )

    placement_mode = str(getattr(sim_cfg, "placement_mode", "single") or "single").strip().lower()
    if placement_mode not in VALID_PLACEMENT_MODES:
        raise ValueError(
            f"Unsupported placement_mode {sim_cfg.placement_mode!r}; expected one of {VALID_PLACEMENT_MODES}."
        )

    cfg_path = Path(sim_cfg.config_path) if sim_cfg.config_path else (_PKG_ROOT / "deployed_config.json")
    if cfg_path.is_file():
        with open(cfg_path, "r", encoding="utf-8") as fh:
            raw_cfg = json.load(fh)
    else:
        raw_cfg = {"risk_model": {"correlation_guardrails": {}}}

    cfg, explicit_keys = _apply_flat_or_nested_overrides(raw_cfg, sim_cfg.config_overrides)
    rm = dict(cfg.get("risk_model") or {})
    corr_cfg = dict(rm.get("correlation_guardrails") or {})

    base_account = float(rm.get("base_account_size", sim_cfg.starting_equity) or sim_cfg.starting_equity)
    if sim_cfg.starting_equity != 10000.0 and "base_account_size" not in explicit_keys:
        base_account = float(sim_cfg.starting_equity)

    lot_divisor = float(rm.get("lot_divisor", V5_LOT_DIVISOR) or V5_LOT_DIVISOR)
    uniform_risk_1x = float(V5_BASE_EURUSD_RISK_1X_USD)
    if "base_risk_dollars" in explicit_keys:
        base_risk_dollars = float(rm.get("base_risk_dollars", 25.0))
        if "lot_divisor" in explicit_keys:
            uniform_risk_1x = base_risk_dollars * max(1.0, lot_divisor)
        else:
            uniform_risk_1x = base_risk_dollars * max(1.0, lot_divisor)

    compounding = bool(sim_cfg.compounding) and bool(rm.get("dynamic_scaling", True))
    concurrency_cap = int(rm.get("concurrency_cap", cfg.get("concurrency_cap", 20)))

    if mode == "deployed":
        enable_guards_1_to_8 = True
        room_making = bool(rm.get("room_making_loss_50pct", True))
    elif mode == "v509-binary":
        enable_guards_1_to_8 = True
        room_making = bool(rm.get("room_making_loss_50pct", True))
        corr_cfg["enabled"] = bool(corr_cfg.get("enabled", True))
        corr_cfg["enable_signal_ranking"] = False
        corr_cfg["enable_lot_tapering"] = False
        corr_cfg["enable_cluster_room_making"] = False
    elif mode == "v502-shield":
        enable_guards_1_to_8 = True
        room_making = bool(rm.get("room_making_loss_50pct", True))
        corr_cfg["enabled"] = False
        corr_cfg["enable_signal_ranking"] = False
        corr_cfg["enable_lot_tapering"] = False
        corr_cfg["enable_cluster_room_making"] = False
    else:  # "v500-raw"
        enable_guards_1_to_8 = False
        lot_divisor = 1.0
        concurrency_cap = 30
        room_making = False
        corr_cfg["enabled"] = False
        corr_cfg["enable_signal_ranking"] = False
        corr_cfg["enable_lot_tapering"] = False
        corr_cfg["enable_cluster_room_making"] = False

    return {
        "mode": mode,
        "eval_kernel": eval_kernel,
        "placement_mode": placement_mode,
        "warmup_bars": max(25, int(sim_cfg.warmup_bars)),
        "compounding": compounding,
        "include_ecn_friction": bool(sim_cfg.include_ecn_friction),
        "close_open_at_era_end": bool(sim_cfg.close_open_at_era_end),
        "starting_equity": max(100.0, float(base_account)),
        "exact_window_bars": max(100, int(sim_cfg.exact_window_bars)),
        "lot_divisor": max(1.0, float(lot_divisor)),
        "uniform_risk_1x_usd": float(uniform_risk_1x),
        "concurrency_cap": max(1, int(concurrency_cap)),
        "room_making_loss_50pct": bool(room_making),
        "enable_guards_1_to_8": bool(enable_guards_1_to_8),
        "strategy_uniqueness": bool(rm.get("strategy_uniqueness", True)),
        "symbol_max_concurrent": max(1, int(rm.get("symbol_max_concurrent", 3))),
        "daily_max_trades_per_strategy": max(0, int(rm.get("daily_max_trades_per_strategy", 1))),
        "candle_cooldown_bars": max(0, int(rm.get("candle_cooldown_bars", 1))),
        "symbol_candle_cooldown_bars": max(0, int(rm.get("symbol_candle_cooldown_bars", 1))),
        "symbol_anti_clustering": bool(rm.get("symbol_anti_clustering", True)),
        "post_sl_symbol_cooldown_minutes": max(0.0, float(rm.get("post_sl_symbol_cooldown_minutes", 60.0))),
        "clone_thesis_guard": bool(rm.get("clone_thesis_guard", True)),
        "eurusd_ref_pip_value_usd": float(rm.get("eurusd_ref_pip_value_usd", 10.0)),
        "pip_values_usd": dict(rm.get("pip_values_usd") or PIP_VALUES_USD),
        "corr_cfg": corr_cfg,
        "config_symbols": [clean_fx_symbol(s) for s in (cfg.get("symbols") or []) if clean_fx_symbol(s)],
    }


def _ms_to_utc_dt(ts_ms: int) -> datetime.datetime:
    return datetime.datetime.fromtimestamp(float(ts_ms) / 1000.0, tz=datetime.timezone.utc)


def _ms_to_iso(ts_ms: int) -> str:
    return _ms_to_utc_dt(ts_ms).strftime("%Y-%m-%dT%H:%M:%SZ")


def _ts_index_to_ms(df: pd.DataFrame) -> np.ndarray:
    if "close_time_ms" in df.columns:
        return df["close_time_ms"].to_numpy(dtype=np.int64)
    idx = df.index
    if isinstance(idx, pd.DatetimeIndex):
        if idx.tz is not None:
            idx = idx.tz_convert("UTC").tz_localize(None)
        return idx.as_unit("ms").asi8.astype(np.int64)
    return pd.to_datetime(idx, utc=True).tz_localize(None).as_unit("ms").asi8.astype(np.int64)


def _is_london_fade_restricted(strat_cfg: Dict[str, Any], utc_hour: int) -> bool:
    """Returns True when a mean-reversion fade model is blocked during 08:00-10:00 UTC."""
    sname = str(strat_cfg.get("name", "")).upper()
    return any(kw in sname for kw in _FADE_KEYWORDS) and (8 <= int(utc_hour) < 10)


def _normalize_datasets(
    datasets: Mapping[str, Any],
    requested_symbols: Optional[Sequence[str]],
    fallback_symbols: Sequence[str],
) -> Tuple[List[str], List[Tuple[str, Dict[str, Any]]]]:
    """Groups per-symbol datasets into isolated chronological eras (`USDJPY` excluded)."""
    raw_syms: List[str] = []
    seen_syms: set[str] = set()
    cand_source = list(requested_symbols) if requested_symbols else (
        list(datasets.keys()) if datasets else list(fallback_symbols)
    )
    for s in cand_source:
        cs = clean_fx_symbol(s)
        if cs and cs != "USDJPY" and cs not in seen_syms:
            seen_syms.add(cs)
            raw_syms.append(cs)

    era_buckets: Dict[str, Dict[str, Any]] = {}
    era_min_ts: Dict[str, int] = {}

    for sym in raw_syms:
        val = datasets.get(sym)
        if val is None:
            continue
        ds_list = list(val) if isinstance(val, (list, tuple)) else [val]
        for ds in ds_list:
            m15 = getattr(ds, "m15_bars", None)
            if m15 is None or m15.empty:
                continue
            df = m15.copy()
            if not isinstance(df.index, pd.DatetimeIndex):
                df.index = pd.to_datetime(df["close_time_ms"], unit="ms")
            if df.index.tz is not None:
                df.index = df.index.tz_convert("UTC").tz_localize(None)
            df.index = df.index.as_unit("ms")
            df = df.sort_index()
            if not df.index.is_unique:
                df = df[~df.index.duplicated(keep="last")]
            if "close_time_ms" not in df.columns:
                df["close_time_ms"] = df.index.asi8.astype(np.int64)

            era_name = str(getattr(ds, "era_name", "custom") or "custom")
            first_ms = int(df["close_time_ms"].iloc[0])
            if era_name not in era_buckets:
                era_buckets[era_name] = {}
                era_min_ts[era_name] = first_ms
            else:
                era_min_ts[era_name] = min(era_min_ts[era_name], first_ms)
            era_buckets[era_name][sym] = df

    ordered_eras = sorted(era_buckets.items(), key=lambda kv: (era_min_ts[kv[0]], kv[0]))
    return raw_syms, ordered_eras


def _compute_sl_tp_atr_arrays(
    params: Dict[str, Any],
    ind: Dict[str, Any],
    symbol: str,
    tf_min: int,
    ps: float,
    core: Dict[str, Any],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized SL, TP, and ATR arrays matching `v5_live_engine._compute_sl_tp_atr_last`."""
    if params.get("sizing_mode") == "atr_norm":
        max_sl_p = 220.0
    else:
        max_sl_p = core["max_sl_pips_for_symbol"](
            symbol, max_risk_usd=float(params.get("risk_usd", 85.0))
        )
    min_sl = 5.0 if int(tf_min) <= 10 else 7.0
    atr_pips_raw = np.asarray(ind["atr14_pips"], dtype=np.float64)
    atr_pips_safe = np.where(np.isfinite(atr_pips_raw), atr_pips_raw, 12.0)
    sl_arr = np.clip(atr_pips_safe * float(params["sl_m"]), min_sl, max_sl_p)
    tp_arr = np.clip(atr_pips_safe * float(params["tp_m"]), min_sl * 1.5, max_sl_p * 3.2)

    atr_px_raw = np.asarray(ind["atr14"], dtype=np.float64)
    atr_px_arr = np.where(np.isfinite(atr_px_raw), atr_px_raw, 12.0 * ps)
    return sl_arr, tp_arr, atr_px_arr


class _SymbolFastPrecomp:
    """Full-era precomputed causal arrays for one symbol matching `v5_live_engine` 100%."""

    def __init__(
        self,
        symbol: str,
        m15_df: pd.DataFrame,
        pip_size: float,
        sym_strats: Sequence[Dict[str, Any]],
        core: Dict[str, Any],
    ) -> None:
        self.symbol = symbol
        self.pip_size = float(pip_size)
        self.bundle = build_symbol_m15_bundle(symbol, m15_df, self.pip_size)
        self.m15_ctx = self.bundle["m15_ctx"]
        self.n = int(self.m15_ctx["n"])
        self.cm15: np.ndarray = self.m15_ctx["cm"]
        self.sp15: np.ndarray = m15_df["spread_pips"].to_numpy(dtype=np.float64)

        self.prev_cm15 = np.empty(self.n, dtype=np.int64)
        if self.n > 0:
            self.prev_cm15[0] = self.cm15[0] - 900_000
            if self.n > 1:
                self.prev_cm15[1:] = self.cm15[:-1]

        self.single_plans: Dict[int, Dict[str, Any]] = {}
        self.comp_plans: Dict[int, List[Dict[str, Any]]] = {}

        for strat_cfg in sym_strats:
            magic = int(strat_cfg["magic"])
            max_sp = float(strat_cfg["max_spread"])
            if bool(strat_cfg.get("is_composite")):
                comp_list: List[Dict[str, Any]] = []
                for comp_spec in list(strat_cfg.get("components") or []):
                    tf_k = int(comp_spec["tf"])
                    fam_k = str(comp_spec["family"]).upper()
                    p_k = dict(comp_spec["params"])
                    ctx_k, ind_k = _get_family_ind(self.bundle, tf_k, fam_k, core)
                    cm_k = ctx_k["cm"]
                    n_k = int(ctx_k["n"])

                    if n_k > 0:
                        es_k, el_k, exs_k, _ = core["compute_family_raw_entries"](
                            fam_k, ind_k, p_k, max_sp
                        )
                        ex_mode = str(p_k.get("exit_mode", "tp_time"))
                        el_use, ex_use, stale, ratchet, _, _ = core["_exit_flags_from_mode"](
                            ex_mode, el_k, exs_k, n_k
                        )
                        sl_k, tp_k, atr_k = _compute_sl_tp_atr_arrays(
                            p_k, ind_k, symbol, tf_k, self.pip_size, core
                        )
                        k_idx = np.searchsorted(cm_k, self.cm15, side="right") - 1
                        valid_k = k_idx >= 0
                        tf_closed = np.zeros(self.n, dtype=bool)
                        tf_closed[valid_k] = cm_k[k_idx[valid_k]] == self.cm15[valid_k]
                    else:
                        es_k = np.empty(0, dtype=np.int8)
                        el_use = np.empty(0, dtype=np.uint8)
                        ex_use = np.empty(0, dtype=np.uint8)
                        sl_k = np.empty(0, dtype=np.float64)
                        tp_k = np.empty(0, dtype=np.float64)
                        atr_k = np.empty(0, dtype=np.float64)
                        stale, ratchet = 0, 0
                        ex_mode = str(p_k.get("exit_mode", "tp_time"))
                        k_idx = np.full(self.n, -1, dtype=np.int64)
                        tf_closed = np.zeros(self.n, dtype=bool)

                    scale = max(1, tf_k // 15)
                    roll_flat = (
                        int(p_k["roll_flat"])
                        if "roll_flat" in p_k
                        else (1 if tf_k <= 30 else 0)
                    )
                    comp_list.append({
                        "tf_min": tf_k,
                        "family": fam_k,
                        "exit_mode": ex_mode,
                        "es": es_k,
                        "el": el_use,
                        "exs": ex_use,
                        "sl": sl_k,
                        "tp": tp_k,
                        "ent_atr": atr_k,
                        "mh": int(max(5, int(p_k["max_hold"])) * scale),
                        "stale": int(stale * scale),
                        "ratchet": int(ratchet),
                        "roll_flat": roll_flat,
                        "k_idx": k_idx,
                        "tf_closed": tf_closed,
                    })
                self.comp_plans[magic] = comp_list
            else:
                tf_min = int(strat_cfg["tf_min"])
                fam = str(strat_cfg["family_code"])
                params = dict(strat_cfg["params"] or {})
                ctx_k, ind_k = _get_family_ind(self.bundle, tf_min, fam, core)
                cm_k = ctx_k["cm"]
                n_k = int(ctx_k["n"])

                if n_k > 0:
                    es_k, el_k, exs_k, _ = core["compute_family_raw_entries"](
                        fam, ind_k, params, max_sp
                    )
                    ex_mode = str(params.get("exit_mode", "tp_time"))
                    el_use, ex_use, stale, ratchet, trail_m, be_trig = core["_exit_flags_from_mode"](
                        ex_mode, el_k, exs_k, n_k
                    )
                    sl_k, tp_k, atr_k = _compute_sl_tp_atr_arrays(
                        params, ind_k, symbol, tf_min, self.pip_size, core
                    )
                    k_idx = np.searchsorted(cm_k, self.cm15, side="right") - 1
                    valid_k = k_idx >= 0
                    htf_closed = np.zeros(self.n, dtype=bool)
                    htf_closed[valid_k] = (
                        (self.prev_cm15[valid_k] < cm_k[k_idx[valid_k]])
                        & (cm_k[k_idx[valid_k]] <= self.cm15[valid_k])
                    )
                else:
                    es_k = np.empty(0, dtype=np.int8)
                    el_use = np.empty(0, dtype=np.uint8)
                    ex_use = np.empty(0, dtype=np.uint8)
                    sl_k = np.empty(0, dtype=np.float64)
                    tp_k = np.empty(0, dtype=np.float64)
                    atr_k = np.empty(0, dtype=np.float64)
                    stale, ratchet, trail_m, be_trig = 0, 0, 0.0, 1.25
                    ex_mode = str(params.get("exit_mode", "tp_time"))
                    k_idx = np.full(self.n, -1, dtype=np.int64)
                    htf_closed = np.zeros(self.n, dtype=bool)

                roll_flat = (
                    int(params["roll_flat"])
                    if "roll_flat" in params
                    else (1 if tf_min <= 30 else 0)
                )
                self.single_plans[magic] = {
                    "tf_min": tf_min,
                    "fam": fam,
                    "ctx": ctx_k,
                    "ind": ind_k,
                    "cm_k": cm_k,
                    "es": es_k,
                    "el": el_use,
                    "exs": ex_use,
                    "sl": sl_k,
                    "tp": tp_k,
                    "ent_atr": atr_k,
                    "exit_mode": ex_mode,
                    "max_hold": int(max(5, int(params["max_hold"]))),
                    "stale": int(stale),
                    "ratchet": int(ratchet),
                    "roll_flat": int(roll_flat),
                    "trail": float(trail_m),
                    "be_trig": float(be_trig),
                    "adv_cut": float(params.get("adv_cut", 0.0)),
                    "prog_lock": int(params.get("prog_lock", 0)),
                    "loss_cd": int(params.get("loss_cd", 0)),
                    "k_idx": k_idx,
                    "htf_closed": htf_closed,
                }

    def eval_single_entry(
        self,
        strat_cfg: Dict[str, Any],
        j: int,
        live_spread_pips: float,
        last_loss_bar_ms: Optional[int],
    ) -> Dict[str, Any]:
        """Fast causal single-family entry matching `_eval_single_entry` bit-for-bit."""
        plan = self.single_plans[int(strat_cfg["magic"])]
        if not plan["htf_closed"][j]:
            return {"action": "WAIT_BOUNDARY", "signal": 0, "sl_pips": 0.0, "tp_pips": 0.0, "exit_state": {}}

        no_signal = {"action": "NONE", "signal": 0, "sl_pips": 0.0, "tp_pips": 0.0, "exit_state": {}}
        k_idx = int(plan["k_idx"][j])
        max_sp = float(strat_cfg["max_spread"])
        if (k_idx + 1) < 25 or float(live_spread_pips) > max_sp:
            return no_signal

        ctx_k = plan["ctx"]
        roll_flat = plan["roll_flat"]
        if (
            (roll_flat >= 0 and (int(ctx_k["fri_close"][k_idx]) == 1 or int(ctx_k["week_end"][k_idx]) == 1))
            or (roll_flat == 1 and int(ctx_k["c_hr"][k_idx]) >= 20)
        ):
            return no_signal

        loss_cd = plan["loss_cd"]
        if loss_cd > 0 and last_loss_bar_ms is not None and int(last_loss_bar_ms) > 0:
            cm_slice = ctx_k["cm"][: k_idx + 1]
            pos = int(np.searchsorted(cm_slice, int(last_loss_bar_ms), side="right"))
            bars_after = (k_idx + 1) - pos
            if bars_after < loss_cd:
                if bars_after == 0 or not bool(np.any(ctx_k["week_end"][pos : k_idx + 1] == 1)):
                    return no_signal

        sig_val = int(plan["es"][k_idx])
        if sig_val not in (1, -1):
            return no_signal

        eval_bar_ms = int(plan["cm_k"][k_idx])
        exit_state = {
            "is_composite": False,
            "active_component_idx": -1,
            "active_family": str(plan["fam"]).upper(),
            "tf_min": int(plan["tf_min"]),
            "entry_bar_ms": eval_bar_ms,
            "last_exit_eval_bar": eval_bar_ms,
            "bars_held": 0,
            "best_fav_px": 0.0,
            "ent_atr": float(plan["ent_atr"][k_idx]),
            "exit_mode": plan["exit_mode"],
            "max_hold": plan["max_hold"],
            "stale": plan["stale"],
            "ratchet": plan["ratchet"],
            "roll_flat": roll_flat,
            "trail": plan["trail"],
            "be_trig": plan["be_trig"],
            "adv_cut": plan["adv_cut"],
            "prog_lock": plan["prog_lock"],
            "loss_cd": loss_cd,
        }
        return {
            "action": "BUY" if sig_val == 1 else "SELL",
            "signal": sig_val,
            "sl_pips": float(plan["sl"][k_idx]),
            "tp_pips": float(plan["tp"][k_idx]),
            "exit_state": exit_state,
        }

    def eval_single_open_trade(
        self,
        strat_cfg: Dict[str, Any],
        j: int,
        open_trade_meta: Dict[str, Any],
        comm_px: float,
    ) -> Dict[str, Any]:
        """Fast causal single-family dynamic exit matching `_eval_single_open_trade` bit-for-bit."""
        plan = self.single_plans[int(strat_cfg["magic"])]
        exit_state = copy.deepcopy(dict(open_trade_meta.get("v5_exit_state") or {}))
        entry_price = float(open_trade_meta.get("entry_price", 0.0) or 0.0)
        dir_raw = open_trade_meta.get("direction", "BUY")
        sim_pos = 1 if (dir_raw == 1 or str(dir_raw).upper() == "BUY") else -1

        if not plan["htf_closed"][j]:
            return {"action": "WAIT_BOUNDARY", "should_exit": False, "exit_reason": "", "exit_state": exit_state}

        k_idx = int(plan["k_idx"][j])
        eval_bar_ms = int(plan["cm_k"][k_idx])
        if eval_bar_ms <= int(exit_state.get("last_exit_eval_bar", 0)):
            return {"action": "NONE", "should_exit": False, "exit_reason": "", "exit_state": exit_state}

        ctx_k = plan["ctx"]
        roll_flat = int(exit_state.get("roll_flat", plan["roll_flat"]))
        exit_state["last_exit_eval_bar"] = eval_bar_ms

        wk_reason = _weekend_rollover_reason(
            roll_flat,
            int(ctx_k["fri_close"][k_idx]),
            int(ctx_k["week_end"][k_idx]),
            int(ctx_k["c_hr"][k_idx]),
        )
        if wk_reason:
            return {"action": "NONE", "should_exit": True, "exit_reason": wk_reason, "exit_state": exit_state}

        bars_held = int(exit_state.get("bars_held", 0)) + 1
        exit_state["bars_held"] = bars_held

        max_hold = int(exit_state.get("max_hold", plan["max_hold"]))
        stale = int(exit_state.get("stale", plan["stale"]))
        ratchet = int(exit_state.get("ratchet", plan["ratchet"]))
        trail_m = float(exit_state.get("trail", plan["trail"]))
        be_trig = float(exit_state.get("be_trig", plan["be_trig"]))
        adv_cut = float(exit_state.get("adv_cut", plan["adv_cut"]))
        prog_lock = int(exit_state.get("prog_lock", plan["prog_lock"]))
        ent_atr = float(exit_state.get("ent_atr", 0.0))
        if ent_atr <= 0.0:
            atr_raw = float(plan["ind"]["atr14"][k_idx])
            if np.isfinite(atr_raw):
                ent_atr = atr_raw
                exit_state["ent_atr"] = ent_atr

        exit_reason = ""
        if entry_price > 0.0:
            fav_now = (
                float(ctx_k["bh"][k_idx] - entry_price)
                if sim_pos == 1
                else float(entry_price - ctx_k["al"][k_idx])
            )
            best_fav = max(float(exit_state.get("best_fav_px", 0.0)), fav_now)
            exit_state["best_fav_px"] = best_fav
            net_now = (
                float(ctx_k["bc"][k_idx] - entry_price - comm_px)
                if sim_pos == 1
                else float(entry_price - ctx_k["ac"][k_idx] - comm_px)
            )

            if sim_pos == 1 and int(plan["el"][k_idx]) == 1:
                exit_reason = "DYNAMIC_EXIT_INDICATOR"
            elif sim_pos == -1 and int(plan["exs"][k_idx]) == 1:
                exit_reason = "DYNAMIC_EXIT_INDICATOR"
            elif trail_m > 0.0 and ent_atr > 0.0 and best_fav >= 1.00 * ent_atr:
                if net_now <= (best_fav - trail_m * ent_atr):
                    exit_reason = "DYNAMIC_EXIT_TRAILING_ATR"

            if not exit_reason and ratchet == 1 and ent_atr > 0.0:
                if best_fav >= 2.00 * ent_atr:
                    if net_now <= 0.55 * best_fav:
                        exit_reason = "DYNAMIC_EXIT_PROFIT_RATCHET"
                elif best_fav >= be_trig * ent_atr:
                    if net_now <= 0.12 * ent_atr:
                        exit_reason = "DYNAMIC_EXIT_BE_RATCHET"

            if not exit_reason and prog_lock == 1 and ent_atr > 0.0:
                if best_fav >= 2.40 * ent_atr and net_now <= 0.68 * best_fav:
                    exit_reason = "DYNAMIC_EXIT_PROG_LOCK"
                elif best_fav >= 1.50 * ent_atr and net_now <= 0.45 * best_fav:
                    exit_reason = "DYNAMIC_EXIT_PROG_LOCK"
                elif best_fav >= 0.85 * ent_atr and net_now <= 0.10 * ent_atr:
                    exit_reason = "DYNAMIC_EXIT_PROG_LOCK"

            if not exit_reason and adv_cut > 0.0 and ent_atr > 0.0 and bars_held >= 1:
                opp_bar = (
                    (ctx_k["bc"][k_idx] < ctx_k["bo"][k_idx])
                    if sim_pos == 1
                    else (ctx_k["ac"][k_idx] > ctx_k["ao"][k_idx])
                )
                if opp_bar and net_now <= -adv_cut * ent_atr:
                    exit_reason = "DYNAMIC_EXIT_ADVERSE_CUT"

            if (
                not exit_reason
                and stale > 0
                and bars_held == stale
                and ent_atr > 0.0
                and best_fav < 0.30 * ent_atr
            ):
                if net_now <= -0.15 * ent_atr:
                    exit_reason = "DYNAMIC_EXIT_STALE_LOSER"

        if not exit_reason and max_hold > 0 and bars_held >= max_hold:
            exit_reason = "DYNAMIC_EXIT_MAX_HOLD"

        return {
            "action": "NONE",
            "should_exit": bool(exit_reason),
            "exit_reason": exit_reason,
            "exit_state": exit_state,
        }

    def eval_composite_entry(
        self,
        strat_cfg: Dict[str, Any],
        j: int,
        live_spread_pips: float,
        window_bars: int = 3000,
    ) -> Dict[str, Any]:
        """Fast causal composite entry matching `_eval_composite_entry` bit-for-bit."""
        no_signal = {"action": "NONE", "signal": 0, "sl_pips": 0.0, "tp_pips": 0.0, "exit_state": {}}
        max_sp = float(strat_cfg["max_spread"])
        eff_n = min(j + 1, int(window_bars))
        if eff_n < 25 or float(live_spread_pips) > max_sp:
            return no_signal
        if int(self.m15_ctx["fri_close"][j]) != 0 or int(self.m15_ctx["week_end"][j]) != 0:
            return no_signal

        c_hr_now = int(self.m15_ctx["c_hr"][j])
        eval_bar_ms = int(self.cm15[j])
        comps = self.comp_plans[int(strat_cfg["magic"])]

        for k, cp in enumerate(comps):
            if not cp["tf_closed"][j]:
                continue
            if cp["roll_flat"] == 1 and c_hr_now >= 20:
                continue
            k_idx = int(cp["k_idx"][j])
            sig_val = int(cp["es"][k_idx])
            if sig_val in (1, -1):
                exit_state = {
                    "is_composite": True,
                    "active_component_idx": int(k),
                    "active_family": str(cp["family"]).upper(),
                    "tf_min": int(cp["tf_min"]),
                    "entry_bar_ms": eval_bar_ms,
                    "last_exit_eval_bar": eval_bar_ms,
                    "bars_held": 0,
                    "best_fav_px": 0.0,
                    "ent_atr": float(cp["ent_atr"][k_idx]),
                    "exit_mode": cp["exit_mode"],
                    "max_hold": int(cp["mh"]),
                    "stale": int(cp["stale"]),
                    "ratchet": int(cp["ratchet"]),
                    "roll_flat": int(cp["roll_flat"]),
                }
                return {
                    "action": "BUY" if sig_val == 1 else "SELL",
                    "signal": sig_val,
                    "sl_pips": float(cp["sl"][k_idx]),
                    "tp_pips": float(cp["tp"][k_idx]),
                    "exit_state": exit_state,
                }
        return no_signal

    def eval_composite_open_trade(
        self,
        strat_cfg: Dict[str, Any],
        j: int,
        open_trade_meta: Dict[str, Any],
        comm_px: float,
    ) -> Dict[str, Any]:
        """Fast causal composite dynamic exit matching `_eval_composite_open_trade` bit-for-bit."""
        exit_state = copy.deepcopy(dict(open_trade_meta.get("v5_exit_state") or {}))
        entry_price = float(open_trade_meta.get("entry_price", 0.0) or 0.0)
        dir_raw = open_trade_meta.get("direction", "BUY")
        sim_pos = 1 if (dir_raw == 1 or str(dir_raw).upper() == "BUY") else -1

        eval_bar_ms = int(self.cm15[j])
        if eval_bar_ms <= int(exit_state.get("last_exit_eval_bar", 0)):
            return {"action": "NONE", "should_exit": False, "exit_reason": "", "exit_state": exit_state}

        comps = self.comp_plans[int(strat_cfg["magic"])]
        act_k = int(exit_state.get("active_component_idx", 0))
        if act_k < 0 or act_k >= len(comps):
            act_k = 0
        cp = comps[act_k]

        roll_k = int(exit_state.get("roll_flat", cp["roll_flat"]))
        exit_state["last_exit_eval_bar"] = eval_bar_ms

        wk_reason = _weekend_rollover_reason(
            roll_k,
            int(self.m15_ctx["fri_close"][j]),
            int(self.m15_ctx["week_end"][j]),
            int(self.m15_ctx["c_hr"][j]),
        )
        if wk_reason:
            return {"action": "NONE", "should_exit": True, "exit_reason": wk_reason, "exit_state": exit_state}

        bars_held = int(exit_state.get("bars_held", 0)) + 1
        exit_state["bars_held"] = bars_held

        mh_k = int(exit_state.get("max_hold", cp["mh"]))
        st_b = int(exit_state.get("stale", cp["stale"]))
        ratch_k = int(exit_state.get("ratchet", cp["ratchet"]))
        ent_atr = float(exit_state.get("ent_atr", 0.0))

        exit_reason = ""
        if entry_price > 0.0:
            fav_now = (
                float(self.m15_ctx["bh"][j] - entry_price)
                if sim_pos == 1
                else float(entry_price - self.m15_ctx["al"][j])
            )
            best_fav = max(float(exit_state.get("best_fav_px", 0.0)), fav_now)
            exit_state["best_fav_px"] = best_fav
            net_now = (
                float(self.m15_ctx["bc"][j] - entry_price - comm_px)
                if sim_pos == 1
                else float(entry_price - self.m15_ctx["ac"][j] - comm_px)
            )

            k_idx = int(cp["k_idx"][j])
            tf_closed = bool(cp["tf_closed"][j])
            el_last = int(cp["el"][k_idx]) if (tf_closed and k_idx >= 0) else 0
            exs_last = int(cp["exs"][k_idx]) if (tf_closed and k_idx >= 0) else 0

            if sim_pos == 1 and el_last == 1:
                exit_reason = "DYNAMIC_EXIT_INDICATOR"
            elif sim_pos == -1 and exs_last == 1:
                exit_reason = "DYNAMIC_EXIT_INDICATOR"
            elif ratch_k == 1 and ent_atr > 0.0:
                if best_fav >= 2.00 * ent_atr:
                    if net_now <= 0.55 * best_fav:
                        exit_reason = "DYNAMIC_EXIT_PROFIT_RATCHET"
                elif best_fav >= 1.25 * ent_atr:
                    if net_now <= 0.15 * ent_atr:
                        exit_reason = "DYNAMIC_EXIT_BE_RATCHET"

            if (
                not exit_reason
                and st_b > 0
                and bars_held == st_b
                and ent_atr > 0.0
                and best_fav < 0.30 * ent_atr
            ):
                if net_now <= -0.15 * ent_atr:
                    exit_reason = "DYNAMIC_EXIT_STALE_LOSER"

        if not exit_reason and mh_k > 0 and bars_held >= mh_k:
            exit_reason = "DYNAMIC_EXIT_MAX_HOLD"

        return {
            "action": "NONE",
            "should_exit": bool(exit_reason),
            "exit_reason": exit_reason,
            "exit_state": exit_state,
        }


def _compute_metrics_summary(
    trades: Sequence[Mapping[str, Any]],
    total_years: float = 1.0,
    strategy_count: int = 0,
) -> Dict[str, Any]:
    """Computes pure Pip & R-Multiple summary metrics across a trade sequence."""
    n = len(trades)
    if n == 0:
        return {
            "strategy_count": int(strategy_count),
            "trades": 0,
            "wins": 0,
            "losses": 0,
            "win_rate_pct": 0.0,
            "net_pips": 0.0,
            "gross_gain_pips": 0.0,
            "gross_loss_pips": 0.0,
            "exp_pips": 0.0,
            "profit_factor": 0.0,
            "max_dd_pips": 0.0,
            "total_r": 0.0,
            "exp_r": 0.0,
            "sharpe": 0.0,
            "sortino": 0.0,
            "calmar": 0.0,
        }

    ordered = sorted(
        trades,
        key=lambda t: (
            int(t.get("exit_time_ms", 0)),
            int(t.get("entry_time_ms", 0)),
            str(t.get("trade_id", "")),
        ),
    )
    pips_arr = np.array([float(t["net_pips"]) for t in ordered], dtype=np.float64)
    r_arr = np.array([float(t["r_multiple"]) for t in ordered], dtype=np.float64)

    wins_mask = pips_arr > 0.0
    losses_mask = pips_arr < 0.0
    n_wins = int(np.sum(wins_mask))
    n_losses = int(np.sum(losses_mask))

    net_pips = float(np.sum(pips_arr))
    gross_gain = float(np.sum(pips_arr[wins_mask])) if n_wins > 0 else 0.0
    gross_loss = float(np.sum(np.abs(pips_arr[losses_mask]))) if n_losses > 0 else 0.0
    exp_pips = net_pips / float(n)
    if gross_loss > 1e-9:
        pf = gross_gain / gross_loss
    elif gross_gain > 0.0:
        pf = 99.99
    else:
        pf = 0.0

    cum_pips = np.cumsum(pips_arr)
    peaks = np.maximum.accumulate(np.concatenate(([0.0], cum_pips)))[1:]
    dd_arr = peaks - cum_pips
    max_dd_pips = float(np.max(dd_arr)) if len(dd_arr) > 0 else 0.0

    total_r = float(np.sum(r_arr))
    exp_r = total_r / float(n)

    sharpe = 0.0
    sortino = 0.0
    if n >= 2:
        std_r = float(np.std(r_arr, ddof=1))
        if std_r > 1e-6:
            sharpe = exp_r / std_r
        down_r = np.minimum(0.0, r_arr)
        down_dev = float(np.sqrt(np.mean(down_r * down_r)))
        if down_dev > 1e-6:
            sortino = exp_r / down_dev
        elif exp_r > 0.0:
            sortino = min(99.99, exp_r / 0.05)

    ann_pips = net_pips / max(float(total_years), 1.0 / 365.25)
    if max_dd_pips > 1e-6:
        calmar = ann_pips / max_dd_pips
    elif ann_pips > 0.0:
        calmar = min(99.99, ann_pips)
    else:
        calmar = 0.0

    return {
        "strategy_count": int(strategy_count),
        "trades": int(n),
        "wins": n_wins,
        "losses": n_losses,
        "win_rate_pct": round((n_wins / float(n)) * 100.0, 2),
        "net_pips": round(net_pips, 4),
        "gross_gain_pips": round(gross_gain, 4),
        "gross_loss_pips": round(gross_loss, 4),
        "exp_pips": round(exp_pips, 4),
        "profit_factor": round(pf, 4),
        "max_dd_pips": round(max_dd_pips, 4),
        "total_r": round(total_r, 4),
        "exp_r": round(exp_r, 5),
        "sharpe": round(sharpe, 4),
        "sortino": round(sortino, 4),
        "calmar": round(calmar, 4),
    }


class DeployedFleetBacktester:
    """
    High-fidelity causal portfolio simulator reproducing the deployed v5.0.11
    30-strategy FX fleet across discontinuous historical or live eras.
    """

    def __init__(self, config: Optional[SimulationConfig] = None) -> None:
        self.config: SimulationConfig = config if config is not None else SimulationConfig()
        self.settings: Dict[str, Any] = _resolve_runtime_settings(self.config)
        self.core: Dict[str, Any] = _load_core_modules(str(_PKG_ROOT))
        self.roster: Dict[str, Dict[str, Any]] = load_v5_fleet_roster(str(_PKG_ROOT))
        self.magic_to_cfg: Dict[int, Dict[str, Any]] = {
            int(cfg["magic"]): cfg for cfg in self.roster.values()
        }
        self.strat_id_to_cfg: Dict[str, Dict[str, Any]] = {
            str(cfg["strategy_id"]): cfg for cfg in self.roster.values()
        }

        cfg_syms = self.settings["config_symbols"] or [
            "AUDJPY", "AUDUSD", "EURJPY", "EURUSD",
            "GBPJPY", "GBPUSD", "USDCAD", "USDCHF",
        ]
        init_syms = [
            clean_fx_symbol(s)
            for s in (self.config.symbols or cfg_syms)
            if clean_fx_symbol(s) and clean_fx_symbol(s) != "USDJPY"
        ]
        self.correlation_guard: CorrelationRiskGuard = CorrelationRiskGuard(
            symbols=init_syms,
            config=dict(self.settings["corr_cfg"]),
        )

    def _build_guard_open_snapshot(
        self,
        active_trades: Mapping[int, Dict[str, Any]],
        controller: TradeController,
    ) -> List[Dict[str, Any]]:
        """Builds an open-trades snapshot enriched with live `TradeController` loss depth."""
        snap: List[Dict[str, Any]] = []
        for pos in active_trades.values():
            tid = str(pos["trade_id"])
            ct = controller.active_trades.get(tid)
            row = {
                "trade_id": tid,
                "symbol": pos["symbol"],
                "direction": pos["action"],
                "strategy_name": pos["strategy_name"],
                "open_time": pos["entry_time_dt"],
                "entry_price": pos["entry_price"],
                "sl_price": pos["sl_price"],
                "sl_pips": pos["sl_pips"],
                "pnl_pips": getattr(ct, "unrealized_pips", 0.0) if ct is not None else 0.0,
                "unrealized_pips": getattr(ct, "unrealized_pips", 0.0) if ct is not None else 0.0,
                "loss_depth_pct": getattr(ct, "loss_depth_pct", 0.0) if ct is not None else 0.0,
                "loss_depth_ratio": round(float(getattr(ct, "loss_depth_ratio", 0.0)), 3)
                if ct is not None
                else 0.0,
                "risk_usd": pos["risk_usd"],
                "pnl_usd": getattr(ct, "unrealized_usd", 0.0) if ct is not None else 0.0,
                "metadata_json": pos["meta_dict"],
            }
            snap.append(row)
        return snap

    def _count_symbol_open(
        self,
        active_trades: Mapping[int, Dict[str, Any]],
        sym: str,
        exclude_trade_id: Optional[str] = None,
    ) -> int:
        return sum(
            1
            for pos in active_trades.values()
            if pos["symbol"] == sym and (not exclude_trade_id or pos["trade_id"] != exclude_trade_id)
        )

    def _find_clone_conflict(
        self,
        active_trades: Mapping[int, Dict[str, Any]],
        sym: str,
        action: str,
        incoming_family: str,
        exclude_trade_id: Optional[str] = None,
    ) -> Optional[str]:
        if not incoming_family:
            return None
        act_u = str(action).upper()
        for pos in active_trades.values():
            if exclude_trade_id and pos["trade_id"] == exclude_trade_id:
                continue
            if pos["symbol"] == sym and pos["action"] == act_u:
                if pos["active_family"] and pos["active_family"] == incoming_family:
                    return pos["active_family"]
        return None

    def _compute_equal_1r_lot(
        self,
        strat_cfg: Dict[str, Any],
        sl_pips: float,
        account_balance: float,
    ) -> Tuple[float, float]:
        """Computes EURUSD-referenced equal-1R lot size under active mode `lot_divisor`."""
        cfg_view = dict(strat_cfg)
        cfg_view["uniform_risk_1x_usd"] = self.settings["uniform_risk_1x_usd"]
        return compute_v5_lot(
            cfg_view,
            sl_pips=float(sl_pips),
            account_balance=float(account_balance),
            lot_divisor=float(self.settings["lot_divisor"]),
        )

    def _process_multi_leg_intrabar(
        self,
        pos: Dict[str, Any],
        bl_j: float,
        bh_j: float,
        al_j: float,
        ah_j: float,
        controller: TradeController,
    ) -> Tuple[str, float]:
        """
        Evaluates conservative M15 intrabar fills and SL/TP exits for multi-leg placement modes.
        Returns `(exit_reason, exit_price)` if the entire position is now closed, else `("", 0.0)`.
        """
        pmode = str(pos.get("placement_mode", "single"))
        legs = pos["legs"]
        leg1 = legs["leg1"]
        leg2 = legs["leg2"]
        direction = int(pos["direction"])
        sl_p = float(pos["sl_price"])
        tp_p = float(pos["tp_price"])
        sym = pos["symbol"]
        ps = float(pos["pip_size"])
        ct = controller.active_trades.get(pos["trade_id"])

        def _sl_hit(price_sl: float) -> bool:
            if price_sl <= 0.0:
                return False
            return (bl_j <= price_sl) if direction == 1 else (ah_j >= price_sl)

        def _tp_hit(price_tp: float) -> bool:
            if price_tp <= 0.0:
                return False
            return (bh_j >= price_tp) if direction == 1 else (al_j <= price_tp)

        if pmode == "confirm_stop_25":
            if leg2["status"] == "PENDING":
                # Conservative: if SL is hit on same bar, assume SL hit before +0.25R confirmation
                if _sl_hit(sl_p):
                    return "STOP_LOSS", sl_p
                trig_p = float(leg2["trigger_price"])
                triggered = (ah_j >= trig_p) if direction == 1 else (bl_j <= trig_p)
                if triggered:
                    leg2["status"] = "OPEN"
                    leg2["entry_price"] = trig_p
                    tight_sl = float(legs["tight_sl_price"])
                    pos["sl_price"] = tight_sl
                    total_lot = float(leg1["lot"]) + float(leg2["lot"])
                    pos["lot_size"] = total_lot
                    if ct is not None:
                        ct.lot_size = total_lot
                        ct.entry_price = (
                            float(leg1["lot"]) * float(leg1["entry_price"])
                            + float(leg2["lot"]) * trig_p
                        ) / max(total_lot, 1e-9)
                        ct.sl_price = tight_sl
                    # After Leg 2 triggers on this bar, check tightened SL before TP
                    if _sl_hit(tight_sl):
                        return "STOP_LOSS", tight_sl
                    if _tp_hit(tp_p):
                        return "TAKE_PROFIT", tp_p
                    return "", 0.0
                if _tp_hit(tp_p):
                    return "TAKE_PROFIT", tp_p
                return "", 0.0

            # Leg 2 already OPEN: conservative SL before TP
            if _sl_hit(sl_p):
                return "STOP_LOSS", sl_p
            if _tp_hit(tp_p):
                return "TAKE_PROFIT", tp_p
            return "", 0.0

        if pmode == "pullback_limit_25":
            if leg2["status"] == "PENDING":
                # Conservative: if SL is hit on same bar, assume Leg 2 DID fill and both hit SL (-0.875R)
                if _sl_hit(sl_p):
                    lim_p = float(leg2["trigger_price"])
                    leg2["status"] = "OPEN"
                    leg2["entry_price"] = lim_p
                    total_lot = float(leg1["lot"]) + float(leg2["lot"])
                    pos["lot_size"] = total_lot
                    if ct is not None:
                        ct.lot_size = total_lot
                        ct.entry_price = (
                            float(leg1["lot"]) * float(leg1["entry_price"])
                            + float(leg2["lot"]) * lim_p
                        ) / max(total_lot, 1e-9)
                    return "STOP_LOSS", sl_p
                # Conservative: if TP is hit while Leg 2 still pending, assume Leg 2 did NOT fill (50% win)
                if _tp_hit(tp_p):
                    return "TAKE_PROFIT", tp_p
                lim_p = float(leg2["trigger_price"])
                filled = (al_j <= lim_p) if direction == 1 else (bh_j >= lim_p)
                if filled:
                    leg2["status"] = "OPEN"
                    leg2["entry_price"] = lim_p
                    total_lot = float(leg1["lot"]) + float(leg2["lot"])
                    pos["lot_size"] = total_lot
                    if ct is not None:
                        ct.lot_size = total_lot
                        ct.entry_price = (
                            float(leg1["lot"]) * float(leg1["entry_price"])
                            + float(leg2["lot"]) * lim_p
                        ) / max(total_lot, 1e-9)
                return "", 0.0

            # Leg 2 already OPEN: conservative SL before TP
            if _sl_hit(sl_p):
                return "STOP_LOSS", sl_p
            if _tp_hit(tp_p):
                return "TAKE_PROFIT", tp_p
            return "", 0.0

        if pmode == "partial_tp_100":
            if leg1["status"] == "OPEN":
                # Conservative: check original SL before Leg 1 +1.0R TP
                if _sl_hit(sl_p):
                    return "STOP_LOSS", sl_p
                tp1_p = float(leg1["tp_price"])
                if _tp_hit(tp1_p):
                    # Close Leg 1 at +1.0R and realize its net USD into controller equity
                    leg1["status"] = "CLOSED"
                    leg1["exit_price"] = tp1_p
                    leg1["exit_reason"] = "PARTIAL_TP_100"
                    leg1_lot = float(leg1["lot"])
                    leg1_entry = float(leg1["entry_price"])
                    leg1_raw_pips = (
                        (tp1_p - leg1_entry) / ps if direction == 1 else (leg1_entry - tp1_p) / ps
                    )
                    comm_p, slip_p = get_friction_pips(sym)
                    fric_p = (
                        (float(comm_p) + float(slip_p))
                        if self.settings["include_ecn_friction"]
                        else 0.0
                    )
                    pip_val_usd = float(
                        self.settings["pip_values_usd"].get(sym, PIP_VALUES_PER_LOT_USD.get(sym, 10.0))
                    )
                    leg1_net_usd = (leg1_raw_pips - fric_p) * pip_val_usd * leg1_lot
                    controller.current_equity += leg1_net_usd
                    if controller.current_equity > controller.peak_equity:
                        controller.peak_equity = controller.current_equity

                    # Move Leg 2 SL to Breakeven (entry_price)
                    be_px = float(pos["entry_price"])
                    pos["sl_price"] = be_px
                    pos["lot_size"] = float(leg2["lot"])
                    if ct is not None:
                        ct.lot_size = float(leg2["lot"])
                        ct.sl_price = be_px

                    # Conservative check for Leg 2 on same bar: BE SL before full TP
                    if _sl_hit(be_px):
                        return "BREAKEVEN_SL", be_px
                    if _tp_hit(tp_p):
                        return "TAKE_PROFIT", tp_p
                    return "", 0.0
                return "", 0.0

            # Leg 1 already CLOSED: Leg 2 rides with BE SL vs full TP
            if _sl_hit(sl_p):
                return "BREAKEVEN_SL", sl_p
            if _tp_hit(tp_p):
                return "TAKE_PROFIT", tp_p
            return "", 0.0

        return "", 0.0

    def _finalize_closed_trade(
        self,
        pos: Dict[str, Any],
        exit_price: float,
        exit_reason: str,
        exit_bar_pos: int,
        exit_ts_ms: int,
        controller: TradeController,
        active_trades: Dict[int, Dict[str, Any]],
        symbol_last_sl_ms: Dict[str, int],
        strategy_last_loss_bar_ms: Dict[int, int],
        closed_trades_out: List[Dict[str, Any]],
        close_in_controller: bool = True,
    ) -> Dict[str, Any]:
        """Closes a trade cleanly, applies ECN friction, updates cooldowns and equity."""
        magic = int(pos["magic"])
        active_trades.pop(magic, None)

        sym = pos["symbol"]
        ps = float(pos["pip_size"])
        direction = int(pos["direction"])
        entry_price = float(pos["entry_price"])
        sl_pips = float(pos["sl_pips"])
        smart_scale = float(pos["smart_lot_scale"])
        pmode = str(pos.get("placement_mode", "single"))

        if pmode == "single" or "legs" not in pos:
            lot = float(pos["lot_size"])

            if close_in_controller and pos["trade_id"] in controller.active_trades:
                controller._close_position(
                    trade_id=pos["trade_id"],
                    exit_price=float(exit_price),
                    reason=str(exit_reason),
                    timestamp_ms=int(exit_ts_ms),
                )

            if direction == 1:
                raw_pips = (float(exit_price) - entry_price) / ps
            else:
                raw_pips = (entry_price - float(exit_price)) / ps

            comm_p, slip_p = get_friction_pips(sym)
            friction_pips = (float(comm_p) + float(slip_p)) if self.settings["include_ecn_friction"] else 0.0
            net_pips = raw_pips - friction_pips

            if friction_pips > 0.0:
                pip_val_usd = float(
                    self.settings["pip_values_usd"].get(sym, PIP_VALUES_PER_LOT_USD.get(sym, 10.0))
                )
                controller.current_equity -= friction_pips * pip_val_usd * lot

            r_mult = (net_pips / max(sl_pips, 1e-6)) * smart_scale
            rec_entry_price = entry_price
            rec_exit_price = float(exit_price)
        else:
            legs = pos["legs"]
            open_lot_closing = 0.0
            open_weighted_entry = 0.0
            for key in ("leg1", "leg2"):
                lg = legs[key]
                if lg["status"] == "OPEN":
                    lg["status"] = "CLOSED"
                    lg["exit_price"] = float(exit_price)
                    lg["exit_reason"] = str(exit_reason)
                    open_lot_closing += float(lg["lot"])
                    open_weighted_entry += float(lg["lot"]) * float(lg["entry_price"])
                elif lg["status"] == "PENDING":
                    lg["status"] = "CANCELLED"

            if close_in_controller and pos["trade_id"] in controller.active_trades:
                ct = controller.active_trades[pos["trade_id"]]
                if open_lot_closing > 0.0:
                    ct.lot_size = open_lot_closing
                    ct.entry_price = open_weighted_entry / open_lot_closing
                controller._close_position(
                    trade_id=pos["trade_id"],
                    exit_price=float(exit_price),
                    reason=str(exit_reason),
                    timestamp_ms=int(exit_ts_ms),
                )

            comm_p, slip_p = get_friction_pips(sym)
            fric_per_lot = (float(comm_p) + float(slip_p)) if self.settings["include_ecn_friction"] else 0.0
            if fric_per_lot > 0.0 and open_lot_closing > 0.0:
                pip_val_usd = float(
                    self.settings["pip_values_usd"].get(sym, PIP_VALUES_PER_LOT_USD.get(sym, 10.0))
                )
                controller.current_equity -= fric_per_lot * pip_val_usd * open_lot_closing

            closed_legs = [legs[k] for k in ("leg1", "leg2") if legs[k]["status"] == "CLOSED"]
            filled_lot = sum(float(lg["lot"]) for lg in closed_legs)
            decided_lot = float(pos.get("decided_lot", filled_lot))

            weighted_raw_num = 0.0
            weighted_entry_num = 0.0
            weighted_exit_num = 0.0
            for lg in closed_legs:
                lg_lot = float(lg["lot"])
                lg_en = float(lg["entry_price"])
                lg_ex = float(lg["exit_price"])
                lg_raw = ((lg_ex - lg_en) / ps) if direction == 1 else ((lg_en - lg_ex) / ps)
                weighted_raw_num += lg_lot * lg_raw
                weighted_entry_num += lg_lot * lg_en
                weighted_exit_num += lg_lot * lg_ex

            raw_pips = weighted_raw_num / max(decided_lot, 1e-9)
            friction_pips = fric_per_lot * (filled_lot / max(decided_lot, 1e-9))
            net_pips = raw_pips - friction_pips
            r_mult = (net_pips / max(sl_pips, 1e-6)) * smart_scale
            lot = filled_lot
            rec_entry_price = weighted_entry_num / max(filled_lot, 1e-9)
            rec_exit_price = weighted_exit_num / max(filled_lot, 1e-9)

        if str(exit_reason) in ("STOP_LOSS", "SL_HIT"):
            symbol_last_sl_ms[sym] = int(exit_ts_ms)
        if net_pips < 0.0:
            prev_loss = strategy_last_loss_bar_ms.get(magic, 0)
            if int(exit_ts_ms) > prev_loss:
                strategy_last_loss_bar_ms[magic] = int(exit_ts_ms)

        rec = {
            "trade_id": pos["trade_id"],
            "era_name": pos["era_name"],
            "strategy_num": int(pos["strategy_num"]),
            "strategy_id": pos["strategy_id"],
            "strategy_name": pos["strategy_name"],
            "symbol": sym,
            "action": pos["action"],
            "direction": direction,
            "tf": pos["tf"],
            "active_family": pos["active_family"],
            "entry_bar": int(pos["entry_bar"]),
            "exit_bar": int(exit_bar_pos),
            "entry_time": pos["entry_time"],
            "entry_time_ms": int(pos["entry_time_ms"]),
            "exit_time": _ms_to_iso(exit_ts_ms),
            "exit_time_ms": int(exit_ts_ms),
            "hold_bars": int(exit_bar_pos - pos["entry_bar"]),
            "hold_minutes": round(max(0.0, (int(exit_ts_ms) - int(pos["entry_time_ms"])) / 60000.0), 2),
            "entry_price": round(rec_entry_price, 6),
            "exit_price": round(rec_exit_price, 6),
            "sl_price": round(float(pos["sl_price"]), 6),
            "tp_price": round(float(pos["tp_price"]), 6),
            "sl_pips": round(sl_pips, 4),
            "tp_pips": round(float(pos["tp_pips"]), 4),
            "spread_pips_entry": round(float(pos["spread_pips_entry"]), 3),
            "raw_pips": round(raw_pips, 4),
            "friction_pips": round(friction_pips, 4),
            "net_pips": round(net_pips, 4),
            "r_multiple": round(r_mult, 5),
            "lot_size": round(lot, 2),
            "base_lot_1r": round(float(pos["base_lot_1r"]), 2),
            "smart_lot_scale": round(smart_scale, 4),
            "conviction_score": round(float(pos["conviction_score"]), 3),
            "exit_reason": str(exit_reason),
            "from_queue": bool(pos.get("from_queue", False)),
            "placement_mode": pmode,
        }
        closed_trades_out.append(rec)
        return rec

    def _run_single_era(
        self,
        era_name: str,
        era_frames: Dict[str, pd.DataFrame],
        active_symbols: List[str],
        strats_by_sym: Dict[str, List[Dict[str, Any]]],
        guard_blocks: Dict[str, int],
        counters: Dict[str, int],
        trade_seq_ref: List[int],
    ) -> Tuple[List[Dict[str, Any]], float]:
        """Simulates one contiguous era cleanly with isolated state."""
        s = self.settings
        eval_kernel = s["eval_kernel"]
        warmup_bars = s["warmup_bars"]
        enable_g1_8 = s["enable_guards_1_to_8"]
        corr_enabled = bool(self.correlation_guard.config.get("enabled", True))
        tapering_enabled = corr_enabled and bool(self.correlation_guard.config.get("enable_lot_tapering", True))
        cluster_cut_enabled = corr_enabled and bool(self.correlation_guard.config.get("enable_cluster_room_making", True))
        ranking_enabled = bool(self.correlation_guard.config.get("enable_signal_ranking", True))

        # Strict era-start state reset (zero cross-era leakage)
        self.correlation_guard.reset_bars()
        controller = TradeController(
            max_concurrent_trades=s["concurrency_cap"],
            default_timeout_hours=0.0,
            max_holding_hours=0.0,
            starting_equity=s["starting_equity"],
            enable_room_making_quash=s["room_making_loss_50pct"],
            verbose=False,
        )

        active_trades: Dict[int, Dict[str, Any]] = {}
        signal_queue: List[Dict[str, Any]] = []
        last_trade_placed_bar_idx: Dict[int, int] = {}
        last_symbol_trade_placed_bar_idx: Dict[str, int] = {}
        symbol_last_sl_ms: Dict[str, int] = {}
        strategy_day_counts: Dict[Tuple[int, datetime.date], int] = {}
        strategy_last_loss_bar_ms: Dict[int, int] = {}

        if cluster_cut_enabled:
            controller.set_room_making_priority_fn(
                lambda cands, inc_sym="", inc_dir=0: self.correlation_guard.select_cluster_room_making_candidate(
                    cands,
                    self._build_guard_open_snapshot(active_trades, controller),
                    incoming_symbol=inc_sym,
                    incoming_action=("BUY" if int(inc_dir or 0) > 0 else "SELL" if int(inc_dir or 0) < 0 else ""),
                    record_event=True,
                )
            )

        # Prepare per-symbol OHLC/Bid/Ask arrays & fast precomputations
        sym_arrays: Dict[str, Dict[str, Any]] = {}
        fast_precomp: Dict[str, _SymbolFastPrecomp] = {}
        ts_chunks: List[np.ndarray] = []

        for sym in active_symbols:
            df = era_frames.get(sym)
            if df is None or df.empty:
                continue
            ps = float(PIP_SIZES.get(sym, TC_PIP_SIZES.get(sym, 0.01 if "JPY" in sym else 0.0001)))
            cm = _ts_index_to_ms(df)
            o = df["open"].to_numpy(dtype=np.float64)
            h = df["high"].to_numpy(dtype=np.float64)
            l = df["low"].to_numpy(dtype=np.float64)
            c = df["close"].to_numpy(dtype=np.float64)
            sp_raw = df["spread_pips"].to_numpy(dtype=np.float64)
            sp = np.maximum(sp_raw, 0.1)
            bo, bh, bl, bc, ao, ah, al, ac = _compute_bid_ask_ohlc(o, h, l, c, sp, ps)
            comm_p, _ = get_friction_pips(sym)
            comm_px = float(comm_p) * ps

            sym_strats = strats_by_sym.get(sym, [])
            strat_tfs = sorted({
                int(comp["tf"]) if st["is_composite"] else int(st["tf_min"])
                for st in sym_strats
                for comp in (st["components"] if st["is_composite"] else [{"tf": st["tf_min"]}])
            })

            sym_arrays[sym] = {
                "df": df,
                "n": len(df),
                "ps": ps,
                "cm": cm,
                "c": c,
                "sp_raw": sp_raw,
                "bo": bo,
                "bh": bh,
                "bl": bl,
                "bc": bc,
                "ao": ao,
                "ah": ah,
                "al": al,
                "ac": ac,
                "comm_px": comm_px,
                "strat_tfs": strat_tfs,
                "ts_to_j": {int(ts): idx for idx, ts in enumerate(cm)},
            }
            ts_chunks.append(cm)
            if eval_kernel == "fast":
                fast_precomp[sym] = _SymbolFastPrecomp(sym, df, ps, sym_strats, self.core)

        if not sym_arrays:
            return [], 0.0

        all_ts_ms = np.unique(np.concatenate(ts_chunks))
        all_ts_ms.sort()
        min_ts = int(all_ts_ms[0])
        max_ts = int(all_ts_ms[-1])
        era_years = max(float(max_ts - min_ts) / (365.25 * 86_400_000.0), 1.0 / 365.25)

        era_trades: List[Dict[str, Any]] = []
        last_bar_pos_by_sym: Dict[str, int] = {}

        def _get_exact_bundle(
            sym: str,
            j: int,
            bundle_cache: Dict[str, Dict[str, Any]],
        ) -> Dict[str, Any]:
            if sym not in bundle_cache:
                sa = sym_arrays[sym]
                start_idx = max(0, j - s["exact_window_bars"] + 1)
                win_df = sa["df"].iloc[start_idx : j + 1]
                bundle_cache[sym] = build_symbol_m15_bundle(sym, win_df, sa["ps"])
            return bundle_cache[sym]

        def _eval_entry(
            sym: str,
            j: int,
            strat_cfg: Dict[str, Any],
            live_sp: float,
            bundle_cache: Dict[str, Dict[str, Any]],
        ) -> Dict[str, Any]:
            magic = int(strat_cfg["magic"])
            last_loss = strategy_last_loss_bar_ms.get(magic)
            if eval_kernel == "fast":
                fp = fast_precomp[sym]
                if bool(strat_cfg["is_composite"]):
                    return fp.eval_composite_entry(
                        strat_cfg, j, live_sp, window_bars=s["exact_window_bars"]
                    )
                return fp.eval_single_entry(strat_cfg, j, live_sp, last_loss)

            bundle = _get_exact_bundle(sym, j, bundle_cache)
            return evaluate_v5_strategy_on_bar(
                strat_cfg=strat_cfg,
                sym_bundle=bundle,
                live_spread_pips=live_sp,
                open_trade_meta=None,
                last_loss_bar_ms=last_loss,
            )

        def _eval_exit(
            sym: str,
            j: int,
            strat_cfg: Dict[str, Any],
            live_sp: float,
            pos: Dict[str, Any],
            bundle_cache: Dict[str, Dict[str, Any]],
        ) -> Dict[str, Any]:
            open_meta = {
                "entry_price": pos["entry_price"],
                "direction": pos["action"],
                "v5_exit_state": pos["v5_exit_state"],
            }
            if eval_kernel == "fast":
                fp = fast_precomp[sym]
                comm_px = sym_arrays[sym]["comm_px"]
                if bool(strat_cfg["is_composite"]):
                    return fp.eval_composite_open_trade(strat_cfg, j, open_meta, comm_px)
                return fp.eval_single_open_trade(strat_cfg, j, open_meta, comm_px)

            bundle = _get_exact_bundle(sym, j, bundle_cache)
            return evaluate_v5_strategy_on_bar(
                strat_cfg=strat_cfg,
                sym_bundle=bundle,
                live_spread_pips=live_sp,
                open_trade_meta=open_meta,
                last_loss_bar_ms=strategy_last_loss_bar_ms.get(int(strat_cfg["magic"])),
            )

        def _check_pre_dispatch_guards(
            sym: str,
            j: int,
            ts_ms: int,
            now_dt: datetime.datetime,
            strat_cfg: Dict[str, Any],
        ) -> Optional[str]:
            if not enable_g1_8:
                return None
            magic = int(strat_cfg["magic"])
            if now_dt.weekday() == 4 and now_dt.hour >= 12:
                return "FRIDAY_CHOP_CUTOFF"
            if _is_london_fade_restricted(strat_cfg, now_dt.hour):
                return "LONDON_FADE_GUARD"
            cd_ms = int(round(s["post_sl_symbol_cooldown_minutes"] * 60_000.0))
            if cd_ms > 0:
                last_sl = symbol_last_sl_ms.get(sym)
                if last_sl is not None and 0 <= (ts_ms - last_sl) < cd_ms:
                    return "POST_SL_SYMBOL_COOLDOWN"
            if self._count_symbol_open(active_trades, sym) >= s["symbol_max_concurrent"]:
                return "SYMBOL_CAP"
            if s["daily_max_trades_per_strategy"] > 0:
                if strategy_day_counts.get((magic, now_dt.date()), 0) >= s["daily_max_trades_per_strategy"]:
                    return "DAILY_STRATEGY_CAP"
            if s["candle_cooldown_bars"] > 0 and magic in last_trade_placed_bar_idx:
                if (j - last_trade_placed_bar_idx[magic]) < s["candle_cooldown_bars"]:
                    return "STRATEGY_CANDLE_COOLDOWN"
            if s["symbol_anti_clustering"] and s["symbol_candle_cooldown_bars"] > 0:
                last_sym_j = last_symbol_trade_placed_bar_idx.get(sym)
                if last_sym_j is not None and (j - last_sym_j) < s["symbol_candle_cooldown_bars"]:
                    return "SYMBOL_CANDLE_COOLDOWN"
            return None

        def _try_execute_signal(
            cand: Dict[str, Any],
            ts_ms: int,
            now_dt: datetime.datetime,
            record_corr_block: bool,
            allow_queue_enqueue: bool,
            from_queue: bool = False,
            exclude_trade_id: Optional[str] = None,
        ) -> str:
            """
            Executes a candidate signal through Guards 1-10, smart tapering, and TradeController.
            Returns `"EXECUTED"`, `"QUEUED"`, or `"BLOCKED"`.
            """
            strat_cfg = cand["strat_cfg"]
            sym = cand["symbol"]
            j = int(cand["bar_pos"])
            action = cand["action"]
            magic = int(strat_cfg["magic"])

            if sym == "USDJPY":
                return "BLOCKED"
            if s["strategy_uniqueness"] and magic in active_trades:
                return "BLOCKED"

            if enable_g1_8:
                if now_dt.weekday() == 4 and now_dt.hour >= 12:
                    if record_corr_block:
                        guard_blocks["FRIDAY_CHOP_CUTOFF"] += 1
                    return "BLOCKED"
                if _is_london_fade_restricted(strat_cfg, now_dt.hour):
                    if record_corr_block:
                        guard_blocks["LONDON_FADE_GUARD"] += 1
                    return "BLOCKED"
                cd_ms = int(round(s["post_sl_symbol_cooldown_minutes"] * 60_000.0))
                if cd_ms > 0:
                    last_sl = symbol_last_sl_ms.get(sym)
                    if last_sl is not None and 0 <= (ts_ms - last_sl) < cd_ms:
                        if record_corr_block:
                            guard_blocks["POST_SL_SYMBOL_COOLDOWN"] += 1
                        return "BLOCKED"
                if self._count_symbol_open(active_trades, sym, exclude_trade_id=exclude_trade_id) >= s["symbol_max_concurrent"]:
                    if record_corr_block:
                        guard_blocks["SYMBOL_CAP"] += 1
                    return "BLOCKED"
                if s["clone_thesis_guard"]:
                    conflict_fam = self._find_clone_conflict(
                        active_trades,
                        sym,
                        action,
                        cand["active_family"],
                        exclude_trade_id=exclude_trade_id,
                    )
                    if conflict_fam:
                        if record_corr_block:
                            guard_blocks["CLONE_THESIS_GUARD"] += 1
                        return "BLOCKED"
                if s["daily_max_trades_per_strategy"] > 0:
                    if strategy_day_counts.get((magic, now_dt.date()), 0) >= s["daily_max_trades_per_strategy"]:
                        if record_corr_block:
                            guard_blocks["DAILY_STRATEGY_CAP"] += 1
                        return "BLOCKED"
                if s["candle_cooldown_bars"] > 0 and magic in last_trade_placed_bar_idx:
                    if (j - last_trade_placed_bar_idx[magic]) < s["candle_cooldown_bars"]:
                        if record_corr_block:
                            guard_blocks["STRATEGY_CANDLE_COOLDOWN"] += 1
                        return "BLOCKED"
                if s["symbol_anti_clustering"] and s["symbol_candle_cooldown_bars"] > 0:
                    last_sym_j = last_symbol_trade_placed_bar_idx.get(sym)
                    if last_sym_j is not None and (j - last_sym_j) < s["symbol_candle_cooldown_bars"]:
                        if record_corr_block:
                            guard_blocks["SYMBOL_CANDLE_COOLDOWN"] += 1
                        return "BLOCKED"

            open_snap = self._build_guard_open_snapshot(active_trades, controller)
            if exclude_trade_id:
                open_snap = [t for t in open_snap if t.get("trade_id") != exclude_trade_id]

            if corr_enabled:
                allowed, rule_code, _, _ = self.correlation_guard.evaluate_entry(
                    sym,
                    action,
                    open_snap,
                    now_utc=now_dt,
                    strategy_name=strat_cfg["name"],
                    record_block=record_corr_block,
                )
                if not allowed:
                    if record_corr_block and rule_code:
                        guard_blocks[rule_code] = guard_blocks.get(rule_code, 0) + 1
                    return "BLOCKED"

            # Equal-1R base lot + optional smart correlation/currency-load tapering
            bal = float(controller.current_equity) if s["compounding"] else float(s["starting_equity"])
            sl_pips = float(cand["sl_pips"])
            tp_pips = float(cand["tp_pips"])
            base_lot_1r, risk_usd = self._compute_equal_1r_lot(strat_cfg, sl_pips, bal)
            lot = float(base_lot_1r)
            smart_scale = 1.0

            if tapering_enabled:
                taper_info = self.correlation_guard.compute_smart_lot_scale(
                    sym,
                    action,
                    open_snap,
                    record_event=True,
                    strategy_name=strat_cfg["name"],
                )
                smart_scale = float(taper_info.get("lot_scale", 1.0))
                if taper_info.get("tapered") and smart_scale < 0.999:
                    lot = max(0.01, round(base_lot_1r * smart_scale, 2))
                    pv_usd = float(
                        self.settings["pip_values_usd"].get(sym, PIP_VALUES_PER_LOT_USD.get(sym, 10.0))
                    )
                    risk_usd = round(lot * sl_pips * pv_usd, 2)

            sa = sym_arrays[sym]
            ps = float(sa["ps"])
            entry_price = float(sa["ac"][j]) if action == "BUY" else float(sa["bc"][j])
            dir_int = 1 if action == "BUY" else -1
            sl_price = (entry_price - sl_pips * ps) if dir_int == 1 else (entry_price + sl_pips * ps)
            tp_price = (entry_price + tp_pips * ps) if dir_int == 1 else (entry_price - tp_pips * ps)

            trade_seq_ref[0] += 1
            trade_id = f"V50_{strat_cfg['id']:02d}_{action}_{now_dt.strftime('%Y%m%d-%H%M%S')}_{trade_seq_ref[0]}"

            # If a queued signal already chose an `exclude_trade_id` loser to cut, close it right now
            if exclude_trade_id and exclude_trade_id in controller.active_trades:
                cut_ct = controller.active_trades[exclude_trade_id]
                cut_magic = int(getattr(cut_ct, "magic", 0))
                cut_pos = active_trades.get(cut_magic)
                if cut_pos is not None:
                    cut_sym = cut_pos["symbol"]
                    cut_sa = sym_arrays[cut_sym]
                    cut_j = cut_sa["ts_to_j"].get(ts_ms, last_bar_pos_by_sym.get(cut_sym, cut_pos["entry_bar"]))
                    cut_px = float(cut_sa["bc"][cut_j]) if cut_pos["action"] == "BUY" else float(cut_sa["ac"][cut_j])
                    self._finalize_closed_trade(
                        pos=cut_pos,
                        exit_price=cut_px,
                        exit_reason="LOSS_50PCT_CUT_ROOM_MADE",
                        exit_bar_pos=cut_j,
                        exit_ts_ms=ts_ms,
                        controller=controller,
                        active_trades=active_trades,
                        symbol_last_sl_ms=symbol_last_sl_ms,
                        strategy_last_loss_bar_ms=strategy_last_loss_bar_ms,
                        closed_trades_out=era_trades,
                        close_in_controller=True,
                    )
                    controller.trades_accepted_via_room_making += 1
                    controller.loss_cuts_for_room_count += 1
                    cut_room_before_signal = True
                else:
                    cut_room_before_signal = False
            else:
                cut_room_before_signal = False

            pmode = str(s.get("placement_mode", "single"))
            decided_lot = float(lot)
            if pmode in ("confirm_stop_25", "pullback_limit_25"):
                initial_lot = decided_lot * 0.5
            else:
                initial_lot = decided_lot

            ctrl_res = controller.on_new_signal(
                symbol=sym,
                strategy_name=strat_cfg["name"],
                direction=dir_int,
                entry_price=entry_price,
                sl_pips=sl_pips,
                tp_pips=tp_pips,
                timestamp_ms=ts_ms,
                lot_size=initial_lot,
                magic=magic,
                trade_id=trade_id,
            )
            status = str(ctrl_res.get("status", ""))
            if cut_room_before_signal and status == "ACCEPTED_DIRECT":
                controller.trades_accepted_direct = max(0, controller.trades_accepted_direct - 1)

            if status == "QUEUED_UNDER_50PCT":
                if allow_queue_enqueue and not any(int(q["magic"]) == magic for q in signal_queue):
                    signal_queue.append({
                        "action": action,
                        "sl_pips": sl_pips,
                        "tp_pips": tp_pips,
                        "magic": magic,
                        "symbol": sym,
                        "strat_cfg": strat_cfg,
                        "strategy_name": strat_cfg["name"],
                        "v5_exit_state": copy.deepcopy(cand["v5_exit_state"]),
                        "active_family": cand["active_family"],
                        "live_spread_pips": float(cand["live_spread_pips"]),
                        "conviction_score": float(cand["conviction_score"]),
                        "bar_pos": j,
                    })
                    counters["queue_enqueued"] += 1
                return "QUEUED"

            if not status.startswith("ACCEPTED"):
                return "BLOCKED"

            if "ROOM_MADE" in status:
                closed_ct = ctrl_res.get("closed_trade")
                if closed_ct is not None:
                    cut_magic = int(getattr(closed_ct, "magic", 0))
                    cut_pos = active_trades.get(cut_magic)
                    if cut_pos is not None:
                        cut_sym = cut_pos["symbol"]
                        cut_sa = sym_arrays[cut_sym]
                        cut_j = cut_sa["ts_to_j"].get(ts_ms, last_bar_pos_by_sym.get(cut_sym, cut_pos["entry_bar"]))
                        self._finalize_closed_trade(
                            pos=cut_pos,
                            exit_price=float(closed_ct.exit_price),
                            exit_reason=str(closed_ct.exit_reason or "LOSS_50PCT_CUT_ROOM_MADE"),
                            exit_bar_pos=cut_j,
                            exit_ts_ms=ts_ms,
                            controller=controller,
                            active_trades=active_trades,
                            symbol_last_sl_ms=symbol_last_sl_ms,
                            strategy_last_loss_bar_ms=strategy_last_loss_bar_ms,
                            closed_trades_out=era_trades,
                            close_in_controller=False,
                        )

            pos_record = {
                "trade_id": trade_id,
                "era_name": era_name,
                "strategy_num": int(strat_cfg["id"]),
                "strategy_id": str(strat_cfg["strategy_id"]),
                "strategy_name": str(strat_cfg["name"]),
                "magic": magic,
                "symbol": sym,
                "pip_size": ps,
                "action": action,
                "direction": dir_int,
                "tf": str(strat_cfg["tf"]),
                "active_family": cand["active_family"],
                "entry_bar": j,
                "entry_time": _ms_to_iso(ts_ms),
                "entry_time_dt": now_dt,
                "entry_time_ms": ts_ms,
                "entry_price": entry_price,
                "sl_price": sl_price,
                "tp_price": tp_price,
                "sl_pips": sl_pips,
                "tp_pips": tp_pips,
                "spread_pips_entry": float(cand["live_spread_pips"]),
                "lot_size": initial_lot,
                "decided_lot": decided_lot,
                "placement_mode": pmode,
                "base_lot_1r": base_lot_1r,
                "smart_lot_scale": smart_scale,
                "risk_usd": risk_usd,
                "conviction_score": float(cand["conviction_score"]),
                "v5_exit_state": copy.deepcopy(cand["v5_exit_state"]),
                "from_queue": bool(from_queue),
                "meta_dict": {
                    "magic": magic,
                    "strategy_id": strat_cfg["strategy_id"],
                    "symbol_base": sym,
                    "active_family": cand["active_family"],
                    "v5_sl_pips": round(sl_pips, 2),
                    "v5_tp_pips": round(tp_pips, 2),
                    "v5_exit_state": cand["v5_exit_state"],
                },
            }
            if pmode == "confirm_stop_25":
                lot_half = decided_lot * 0.5
                stop_px = (
                    (entry_price + 0.25 * sl_pips * ps)
                    if dir_int == 1
                    else (entry_price - 0.25 * sl_pips * ps)
                )
                tight_sl_px = (
                    (entry_price - 0.875 * sl_pips * ps)
                    if dir_int == 1
                    else (entry_price + 0.875 * sl_pips * ps)
                )
                pos_record["legs"] = {
                    "leg1": {
                        "status": "OPEN",
                        "entry_price": entry_price,
                        "lot": lot_half,
                        "exit_price": 0.0,
                        "exit_reason": "",
                    },
                    "leg2": {
                        "status": "PENDING",
                        "trigger_price": stop_px,
                        "entry_price": stop_px,
                        "lot": lot_half,
                        "exit_price": 0.0,
                        "exit_reason": "",
                    },
                    "tight_sl_price": tight_sl_px,
                }
            elif pmode == "pullback_limit_25":
                lot_half = decided_lot * 0.5
                limit_px = (
                    (entry_price - 0.25 * sl_pips * ps)
                    if dir_int == 1
                    else (entry_price + 0.25 * sl_pips * ps)
                )
                pos_record["legs"] = {
                    "leg1": {
                        "status": "OPEN",
                        "entry_price": entry_price,
                        "lot": lot_half,
                        "exit_price": 0.0,
                        "exit_reason": "",
                    },
                    "leg2": {
                        "status": "PENDING",
                        "trigger_price": limit_px,
                        "entry_price": limit_px,
                        "lot": lot_half,
                        "exit_price": 0.0,
                        "exit_reason": "",
                    },
                }
            elif pmode == "partial_tp_100":
                lot_half = decided_lot * 0.5
                tp1_pips = min(sl_pips, tp_pips)
                tp1_px = (
                    (entry_price + tp1_pips * ps)
                    if dir_int == 1
                    else (entry_price - tp1_pips * ps)
                )
                pos_record["legs"] = {
                    "leg1": {
                        "status": "OPEN",
                        "entry_price": entry_price,
                        "lot": lot_half,
                        "tp_price": tp1_px,
                        "exit_price": 0.0,
                        "exit_reason": "",
                    },
                    "leg2": {
                        "status": "OPEN",
                        "entry_price": entry_price,
                        "lot": lot_half,
                        "exit_price": 0.0,
                        "exit_reason": "",
                    },
                }
            active_trades[magic] = pos_record
            last_trade_placed_bar_idx[magic] = j
            last_symbol_trade_placed_bar_idx[sym] = j
            strategy_day_counts[(magic, now_dt.date())] = strategy_day_counts.get((magic, now_dt.date()), 0) + 1
            counters["trades_executed"] += 1
            return "EXECUTED"

        def _revalidate_queued_item(
            item: Dict[str, Any],
            ts_ms: int,
            now_dt: datetime.datetime,
            exited_this_bar: set[int],
            bundle_cache: Dict[str, Dict[str, Any]],
            exclude_trade_id: Optional[str] = None,
        ) -> Optional[Dict[str, Any]]:
            strat_cfg = item["strat_cfg"]
            sym = item["symbol"]
            magic = int(item["magic"])
            if sym not in sym_arrays:
                return None
            sa = sym_arrays[sym]
            j = sa["ts_to_j"].get(ts_ms)
            if j is None or j < warmup_bars:
                return None
            if magic in active_trades or magic in exited_this_bar:
                return None

            if enable_g1_8:
                if now_dt.weekday() == 4 and now_dt.hour >= 12:
                    return None
                if _is_london_fade_restricted(strat_cfg, now_dt.hour):
                    return None
                if s["daily_max_trades_per_strategy"] > 0:
                    if strategy_day_counts.get((magic, now_dt.date()), 0) >= s["daily_max_trades_per_strategy"]:
                        return None
                cd_ms = int(round(s["post_sl_symbol_cooldown_minutes"] * 60_000.0))
                if cd_ms > 0:
                    last_sl = symbol_last_sl_ms.get(sym)
                    if last_sl is not None and 0 <= (ts_ms - last_sl) < cd_ms:
                        return None
                if self._count_symbol_open(active_trades, sym, exclude_trade_id=exclude_trade_id) >= s["symbol_max_concurrent"]:
                    return None
                if s["candle_cooldown_bars"] > 0 and magic in last_trade_placed_bar_idx:
                    if (j - last_trade_placed_bar_idx[magic]) < s["candle_cooldown_bars"]:
                        return None
                if s["symbol_anti_clustering"] and s["symbol_candle_cooldown_bars"] > 0:
                    last_sym_j = last_symbol_trade_placed_bar_idx.get(sym)
                    if last_sym_j is not None and (j - last_sym_j) < s["symbol_candle_cooldown_bars"]:
                        return None
                if s["clone_thesis_guard"] and self._find_clone_conflict(
                    active_trades, sym, item["action"], item["active_family"], exclude_trade_id=exclude_trade_id
                ):
                    return None

            if corr_enabled:
                open_snap = self._build_guard_open_snapshot(active_trades, controller)
                if exclude_trade_id:
                    open_snap = [t for t in open_snap if t.get("trade_id") != exclude_trade_id]
                corr_ok, _, _, _ = self.correlation_guard.evaluate_entry(
                    sym,
                    item["action"],
                    open_snap,
                    now_utc=now_dt,
                    strategy_name=strat_cfg["name"],
                    record_block=False,
                )
                if not corr_ok:
                    return None

            live_sp = float(sa["sp_raw"][j])
            max_sp = float(strat_cfg.get("spread_limit", strat_cfg.get("max_spread", 999.0)))
            if live_sp > max_sp:
                return None

            res = _eval_entry(sym, j, strat_cfg, live_sp, bundle_cache)
            if res.get("action") != item["action"]:
                return None

            new_exit_state = dict(res.get("exit_state") or {})
            sl_p = float(res.get("sl_pips", item["sl_pips"]))
            tp_p = float(res.get("tp_pips", item["tp_pips"]))
            refreshed_fam = resolve_v5_active_family(strat_cfg, new_exit_state, {})
            if enable_g1_8 and s["clone_thesis_guard"] and refreshed_fam:
                if self._find_clone_conflict(
                    active_trades, sym, item["action"], refreshed_fam, exclude_trade_id=exclude_trade_id
                ):
                    return None

            conv_score = float(compute_signal_conviction_score(
                strat_cfg, live_spread_pips=live_sp, sl_pips=sl_p, tp_pips=tp_p
            ))
            return {
                **item,
                "bar_pos": j,
                "sl_pips": sl_p,
                "tp_pips": tp_p,
                "v5_exit_state": new_exit_state,
                "active_family": refreshed_fam,
                "live_spread_pips": live_sp,
                "conviction_score": conv_score,
            }

        # ------------------------------------------------------------------
        # Main Chronological Bar Loop Within Single Era
        # ------------------------------------------------------------------
        for ts_ms_np in all_ts_ms:
            ts_ms = int(ts_ms_np)
            now_dt = _ms_to_utc_dt(ts_ms)
            now_min = ts_ms // 60_000

            bundle_cache: Dict[str, Dict[str, Any]] = {}
            pending_bar_signals: List[Dict[str, Any]] = []
            exited_this_bar: set[int] = set()
            updated_syms: List[str] = []

            for sym in active_symbols:
                sa = sym_arrays.get(sym)
                if sa is None:
                    continue
                j = sa["ts_to_j"].get(ts_ms)
                if j is None:
                    continue
                updated_syms.append(sym)
                last_bar_pos_by_sym[sym] = j

                # Always feed authentic closed bar to causal correlation engine (even during warmup)
                self.correlation_guard.append_closed_bar(sym, now_dt, float(sa["c"][j]))

                if j < warmup_bars:
                    continue

                # 1. Conservative M15 Intrabar SL/TP Check (SL checked before TP on same bar)
                open_for_sym = [pos for pos in active_trades.values() if pos["symbol"] == sym]
                bl_j = float(sa["bl"][j])
                bh_j = float(sa["bh"][j])
                ah_j = float(sa["ah"][j])
                al_j = float(sa["al"][j])
                bc_j = float(sa["bc"][j])
                ac_j = float(sa["ac"][j])

                for pos in open_for_sym:
                    if pos.get("placement_mode", "single") != "single" and "legs" in pos:
                        hit_reason, hit_price = self._process_multi_leg_intrabar(
                            pos=pos,
                            bl_j=bl_j,
                            bh_j=bh_j,
                            al_j=al_j,
                            ah_j=ah_j,
                            controller=controller,
                        )
                    else:
                        sl_p = float(pos["sl_price"])
                        tp_p = float(pos["tp_price"])
                        hit_reason = ""
                        hit_price = 0.0
                        if pos["direction"] == 1:
                            if sl_p > 0.0 and bl_j <= sl_p:
                                hit_reason, hit_price = "STOP_LOSS", sl_p
                            elif tp_p > 0.0 and bh_j >= tp_p:
                                hit_reason, hit_price = "TAKE_PROFIT", tp_p
                        else:
                            if sl_p > 0.0 and ah_j >= sl_p:
                                hit_reason, hit_price = "STOP_LOSS", sl_p
                            elif tp_p > 0.0 and al_j <= tp_p:
                                hit_reason, hit_price = "TAKE_PROFIT", tp_p

                    if hit_reason:
                        exited_this_bar.add(int(pos["magic"]))
                        self._finalize_closed_trade(
                            pos=pos,
                            exit_price=hit_price,
                            exit_reason=hit_reason,
                            exit_bar_pos=j,
                            exit_ts_ms=ts_ms,
                            controller=controller,
                            active_trades=active_trades,
                            symbol_last_sl_ms=symbol_last_sl_ms,
                            strategy_last_loss_bar_ms=strategy_last_loss_bar_ms,
                            closed_trades_out=era_trades,
                            close_in_controller=True,
                        )

                # 2. Mark-to-Market remaining open positions on `sym` in TradeController
                remaining_for_sym = [pos for pos in active_trades.values() if pos["symbol"] == sym]
                for pos in remaining_for_sym:
                    ct = controller.active_trades.get(pos["trade_id"])
                    if ct is not None:
                        ct.update_price(bc_j, ac_j)

                # 3. Pass 1: Dynamic Exits for remaining open positions on `sym`
                live_sp = float(sa["sp_raw"][j])
                has_gap = (j == 0) or ((ts_ms - int(sa["cm"][j - 1])) > 900_000)

                for pos in remaining_for_sym:
                    magic = int(pos["magic"])
                    strat_cfg = self.magic_to_cfg[magic]
                    if eval_kernel == "exact_window" and not bool(strat_cfg["is_composite"]):
                        tf_s = int(strat_cfg["tf_min"])
                        if not has_gap and (now_min % tf_s) != 0:
                            continue

                    res_exit = _eval_exit(sym, j, strat_cfg, live_sp, pos, bundle_cache)
                    if res_exit.get("exit_state") is not None:
                        pos["v5_exit_state"] = res_exit["exit_state"]
                        pos["meta_dict"]["v5_exit_state"] = res_exit["exit_state"]

                    if res_exit.get("should_exit"):
                        exited_this_bar.add(magic)
                        exit_px = bc_j if pos["direction"] == 1 else ac_j
                        self._finalize_closed_trade(
                            pos=pos,
                            exit_price=exit_px,
                            exit_reason=str(res_exit.get("exit_reason") or "DYNAMIC_EXIT"),
                            exit_bar_pos=j,
                            exit_ts_ms=ts_ms,
                            controller=controller,
                            active_trades=active_trades,
                            symbol_last_sl_ms=symbol_last_sl_ms,
                            strategy_last_loss_bar_ms=strategy_last_loss_bar_ms,
                            closed_trades_out=era_trades,
                            close_in_controller=True,
                        )

                # 4. Pass 2: Flat Strategy Entry Evaluation on `sym`
                sym_strats = strats_by_sym.get(sym, [])
                if not sym_strats:
                    continue
                odd_bar = (ts_ms % 900_000) != 0
                any_tf_close = has_gap or odd_bar or any((now_min % tf_k) == 0 for tf_k in sa["strat_tfs"])
                if not any_tf_close:
                    continue

                for strat_cfg in sym_strats:
                    magic = int(strat_cfg["magic"])
                    if magic in active_trades or magic in exited_this_bar:
                        continue

                    if not odd_bar:
                        if bool(strat_cfg["is_composite"]):
                            if not any((now_min % int(c["tf"])) == 0 for c in strat_cfg["components"]):
                                continue
                        else:
                            tf_s = int(strat_cfg["tf_min"])
                            if not has_gap and (now_min % tf_s) != 0:
                                continue

                    max_sp = float(strat_cfg.get("spread_limit", strat_cfg.get("max_spread", 999.0)))
                    if live_sp > max_sp:
                        continue

                    counters["signals_evaluated"] += 1
                    res_entry = _eval_entry(sym, j, strat_cfg, live_sp, bundle_cache)
                    action = str(res_entry.get("action", "NONE"))
                    if action not in ("BUY", "SELL"):
                        continue

                    counters["signals_generated"] += 1
                    pre_block = _check_pre_dispatch_guards(sym, j, ts_ms, now_dt, strat_cfg)
                    if pre_block is not None:
                        guard_blocks[pre_block] = guard_blocks.get(pre_block, 0) + 1
                        continue

                    sl_p = float(res_entry.get("sl_pips", 25.0))
                    tp_p = float(res_entry.get("tp_pips", 50.0))
                    v5_state = dict(res_entry.get("exit_state") or {})
                    active_fam = resolve_v5_active_family(strat_cfg, v5_state, {})
                    conv_score = float(compute_signal_conviction_score(
                        strat_cfg, live_spread_pips=live_sp, sl_pips=sl_p, tp_pips=tp_p
                    ))
                    pending_bar_signals.append({
                        "action": action,
                        "sl_pips": sl_p,
                        "tp_pips": tp_p,
                        "magic": magic,
                        "symbol": sym,
                        "strat_cfg": strat_cfg,
                        "strategy_name": strat_cfg["name"],
                        "v5_exit_state": v5_state,
                        "active_family": active_fam,
                        "live_spread_pips": live_sp,
                        "conviction_score": conv_score,
                        "bar_pos": j,
                    })

            # 5. Rank & Dispatch Simultaneous Same-Bar Signals
            if pending_bar_signals:
                dispatched_list = self.correlation_guard.rank_candidate_signals(
                    pending_bar_signals,
                    record_event=ranking_enabled,
                )
                for cand in dispatched_list:
                    _try_execute_signal(
                        cand,
                        ts_ms=ts_ms,
                        now_dt=now_dt,
                        record_corr_block=True,
                        allow_queue_enqueue=True,
                        from_queue=False,
                    )

            # 6. Process Pending Signal Queue (Free Slots & >=50%-SL Room-Making w/ Revalidation)
            if signal_queue:
                if ranking_enabled and len(signal_queue) > 1:
                    signal_queue = self.correlation_guard.rank_candidate_signals(
                        signal_queue, record_event=False
                    )

                updated_set = set(updated_syms)
                while signal_queue and len(active_trades) < s["concurrency_cap"]:
                    idx_ready = next(
                        (idx for idx, q in enumerate(signal_queue) if q["symbol"] in updated_set),
                        None,
                    )
                    if idx_ready is None:
                        break
                    item = signal_queue.pop(idx_ready)
                    reval = _revalidate_queued_item(item, ts_ms, now_dt, exited_this_bar, bundle_cache)
                    if reval is None:
                        counters["queue_dropped"] += 1
                        continue
                    outcome = _try_execute_signal(
                        reval,
                        ts_ms=ts_ms,
                        now_dt=now_dt,
                        record_corr_block=False,
                        allow_queue_enqueue=False,
                        from_queue=True,
                    )
                    if outcome == "EXECUTED":
                        counters["queue_dispatched"] += 1
                    else:
                        counters["queue_dropped"] += 1

                if signal_queue and len(active_trades) >= s["concurrency_cap"] and s["room_making_loss_50pct"]:
                    loss_cut_thr = controller.min_loss_cut_ratio - 1e-9
                    loss_50_cands = [
                        ct
                        for ct in controller.active_trades.values()
                        if ct.unrealized_pips < 0.0 and ct.loss_depth_ratio >= loss_cut_thr
                    ]
                    if loss_50_cands:
                        idx_ready = next(
                            (idx for idx, q in enumerate(signal_queue) if q["symbol"] in updated_set),
                            None,
                        )
                        if idx_ready is not None:
                            top_q = signal_queue[idx_ready]
                            top_dir = 1 if top_q["action"] == "BUY" else -1
                            if cluster_cut_enabled:
                                worst_loser = self.correlation_guard.select_cluster_room_making_candidate(
                                    loss_50_cands,
                                    self._build_guard_open_snapshot(active_trades, controller),
                                    incoming_symbol=top_q["symbol"],
                                    incoming_action=top_q["action"],
                                    record_event=False,
                                )
                            else:
                                worst_loser = min(
                                    loss_50_cands,
                                    key=lambda ct: (ct.unrealized_pips, -ct.loss_depth_ratio),
                                )

                            if worst_loser is not None:
                                while True:
                                    idx_next = next(
                                        (idx for idx, q in enumerate(signal_queue) if q["symbol"] in updated_set),
                                        None,
                                    )
                                    if idx_next is None:
                                        break
                                    item = signal_queue.pop(idx_next)
                                    reval = _revalidate_queued_item(
                                        item,
                                        ts_ms,
                                        now_dt,
                                        exited_this_bar,
                                        bundle_cache,
                                        exclude_trade_id=worst_loser.trade_id,
                                    )
                                    if reval is None:
                                        counters["queue_dropped"] += 1
                                        continue
                                    if cluster_cut_enabled:
                                        # Record cluster cut event now that replacement is confirmed valid
                                        self.correlation_guard.select_cluster_room_making_candidate(
                                            loss_50_cands,
                                            self._build_guard_open_snapshot(active_trades, controller),
                                            incoming_symbol=reval["symbol"],
                                            incoming_action=reval["action"],
                                            record_event=True,
                                        )
                                    outcome = _try_execute_signal(
                                        reval,
                                        ts_ms=ts_ms,
                                        now_dt=now_dt,
                                        record_corr_block=False,
                                        allow_queue_enqueue=False,
                                        from_queue=True,
                                        exclude_trade_id=worst_loser.trade_id,
                                    )
                                    if outcome == "EXECUTED":
                                        counters["queue_dispatched"] += 1
                                        break
                                    counters["queue_dropped"] += 1

        # Era end: close any open positions cleanly if requested
        if s["close_open_at_era_end"] and active_trades:
            for pos in sorted(list(active_trades.values()), key=lambda p: (p["entry_time_ms"], p["magic"])):
                sym = pos["symbol"]
                sa = sym_arrays[sym]
                last_j = sa["n"] - 1
                last_ts_ms = int(sa["cm"][last_j])
                exit_px = float(sa["bc"][last_j]) if pos["direction"] == 1 else float(sa["ac"][last_j])
                self._finalize_closed_trade(
                    pos=pos,
                    exit_price=exit_px,
                    exit_reason="ERA_END_CLOSE",
                    exit_bar_pos=last_j,
                    exit_ts_ms=last_ts_ms,
                    controller=controller,
                    active_trades=active_trades,
                    symbol_last_sl_ms=symbol_last_sl_ms,
                    strategy_last_loss_bar_ms=strategy_last_loss_bar_ms,
                    closed_trades_out=era_trades,
                    close_in_controller=True,
                )

        # Accumulate TradeController counters across eras
        counters["controller_total_signals_received"] += int(controller.total_signals_received)
        counters["controller_accepted_direct"] += int(controller.trades_accepted_direct)
        counters["controller_accepted_room_made"] += int(controller.trades_accepted_via_room_making)
        counters["controller_loss_cuts_for_room"] += int(controller.loss_cuts_for_room_count)
        counters["controller_winners_protected"] += int(controller.winning_trades_protected_count)
        counters["controller_losers_protected"] += int(controller.losing_trades_protected_count)
        counters["signals_quashed_capacity_full"] += int(controller.signals_quashed_capacity_full)

        # Sync bar cache onto `_bar_cache` for inspection if needed
        with self.correlation_guard._lock:
            self.correlation_guard._sync_bar_cache_unlocked()
        return era_trades, era_years

    def run(
        self,
        datasets: Mapping[str, Any],
        symbols: Optional[Sequence[str]] = None,
    ) -> BacktestResult:
        """Runs the full era-isolated portfolio simulation and builds pure Pip & R analytics."""
        t0 = time.perf_counter()
        s = self.settings
        req_syms = symbols if symbols is not None else self.config.symbols
        active_symbols, ordered_eras = _normalize_datasets(
            datasets,
            requested_symbols=req_syms,
            fallback_symbols=s["config_symbols"],
        )
        if not active_symbols or not ordered_eras:
            raise ValueError("No valid active symbols or non-empty era datasets provided to run().")

        # Re-initialize correlation guard per run so audit counters never leak across runs
        self.correlation_guard = CorrelationRiskGuard(
            symbols=active_symbols,
            config=dict(s["corr_cfg"]),
        )

        excluded_sids = set(_normalize_exclude_strategies(self.config.exclude_strategies))
        strats_by_sym: Dict[str, List[Dict[str, Any]]] = {sym: [] for sym in active_symbols}
        for cfg in sorted(self.roster.values(), key=lambda c: int(c["id"])):
            if str(cfg["strategy_id"]) in excluded_sids:
                continue
            csym = clean_fx_symbol(cfg["symbol"])
            if csym in strats_by_sym and csym != "USDJPY":
                strats_by_sym[csym].append(cfg)

        guard_blocks: Dict[str, int] = {code: 0 for code in _ALL_GUARD_CODES}
        counters: Dict[str, int] = {
            "signals_evaluated": 0,
            "signals_generated": 0,
            "trades_executed": 0,
            "queue_enqueued": 0,
            "queue_dispatched": 0,
            "queue_dropped": 0,
            "controller_total_signals_received": 0,
            "controller_accepted_direct": 0,
            "controller_accepted_room_made": 0,
            "controller_loss_cuts_for_room": 0,
            "controller_winners_protected": 0,
            "controller_losers_protected": 0,
            "signals_quashed_capacity_full": 0,
        }
        trade_seq_ref = [0]

        all_trades: List[Dict[str, Any]] = []
        era_summaries: Dict[str, Dict[str, Any]] = {}
        total_years = 0.0

        for era_name, era_frames in ordered_eras:
            era_trades, era_yrs = self._run_single_era(
                era_name=era_name,
                era_frames=era_frames,
                active_symbols=active_symbols,
                strats_by_sym=strats_by_sym,
                guard_blocks=guard_blocks,
                counters=counters,
                trade_seq_ref=trade_seq_ref,
            )
            total_years += era_yrs
            all_trades.extend(era_trades)
            era_summaries[era_name] = _compute_metrics_summary(
                era_trades, total_years=era_yrs, strategy_count=len(self.roster)
            )

        all_trades.sort(
            key=lambda t: (
                int(t["exit_time_ms"]),
                int(t["entry_time_ms"]),
                str(t["trade_id"]),
            )
        )

        # Build all 30 strategy performance profiles (preserving 0-trade models)
        trades_by_sid: Dict[str, List[Dict[str, Any]]] = {
            str(cfg["strategy_id"]): [] for cfg in self.roster.values()
        }
        for t in all_trades:
            sid = str(t["strategy_id"])
            if sid in trades_by_sid:
                trades_by_sid[sid].append(t)

        # Precompute conviction ranking for all 30 strategies
        conviction_map: Dict[str, float] = {}
        for cfg in self.roster.values():
            sid = str(cfg["strategy_id"])
            conviction_map[sid] = float(
                compute_signal_conviction_score(
                    cfg,
                    live_spread_pips=1.0,
                    sl_pips=25.0,
                    tp_pips=25.0 * float(cfg.get("target_rr", 2.0)),
                )
            )

        top_15_conv_ids = set(
            sorted(
                conviction_map.keys(),
                key=lambda sid: (
                    conviction_map[sid],
                    1 if self.strat_id_to_cfg[sid].get("in_diversified_8") else 0,
                    float(self.strat_id_to_cfg[sid].get("holdout_calmar", 0.0)),
                    -int(self.strat_id_to_cfg[sid]["id"]),
                ),
                reverse=True,
            )[:15]
        )

        raw_strat_rows: List[Dict[str, Any]] = []
        for cfg in sorted(self.roster.values(), key=lambda c: int(c["id"])):
            sid = str(cfg["strategy_id"])
            st_trades = trades_by_sid.get(sid, [])
            m = _compute_metrics_summary(st_trades, total_years=total_years, strategy_count=1)
            raw_strat_rows.append({
                "id": int(cfg["id"]),
                "strategy_id": sid,
                "name": str(cfg["name"]),
                "symbol": clean_fx_symbol(cfg["symbol"]),
                "tf": str(cfg["tf"]),
                "family": str(cfg["family"]),
                "tier": str(cfg.get("tier", "")),
                "in_non_overlapping": bool(cfg.get("in_non_overlapping", False)),
                "in_diversified_8": bool(cfg.get("in_diversified_8", False)),
                "in_top_15_realized": False,
                "in_top_15_conviction": sid in top_15_conv_ids,
                "conviction_score": round(conviction_map[sid], 3),
                "trades": m["trades"],
                "wins": m["wins"],
                "losses": m["losses"],
                "win_rate_pct": m["win_rate_pct"],
                "net_pips": m["net_pips"],
                "gross_gain_pips": m["gross_gain_pips"],
                "gross_loss_pips": m["gross_loss_pips"],
                "exp_pips": m["exp_pips"],
                "profit_factor": m["profit_factor"],
                "max_dd_pips": m["max_dd_pips"],
                "total_r": m["total_r"],
                "exp_r": m["exp_r"],
                "sharpe": m["sharpe"],
                "sortino": m["sortino"],
                "calmar": m["calmar"],
            })

        # Select Top 15 Realized Group by realized Sharpe desc, tie-break Net Pips, Sortino, Total R
        realized_sorted = sorted(
            raw_strat_rows,
            key=lambda r: (
                r["sharpe"],
                r["net_pips"],
                r["sortino"],
                r["total_r"],
                r["trades"],
                -r["id"],
            ),
            reverse=True,
        )
        top_15_realized_ids = {r["strategy_id"] for r in realized_sorted[:15]}

        # Canonical `per_strategy` sorted by Sharpe desc, then Net Pips desc
        per_strategy = sorted(
            raw_strat_rows,
            key=lambda r: (
                1 if r["trades"] > 0 else 0,
                r["sharpe"],
                r["net_pips"],
                r["total_r"],
                r["trades"],
                -r["id"],
            ),
            reverse=True,
        )
        for rank_idx, row in enumerate(per_strategy, 1):
            row["rank"] = rank_idx
            row["in_top_15_realized"] = row["strategy_id"] in top_15_realized_ids

        # Mandatory Portfolio Groups (All 30 + Top 15 Realized + Top 15 Conviction + Non-Overlapping 18 + Diversified 8)
        non_ov_ids = {
            str(cfg["strategy_id"])
            for cfg in self.roster.values()
            if bool(cfg.get("in_non_overlapping"))
        }
        div8_ids = {
            str(cfg["strategy_id"])
            for cfg in self.roster.values()
            if bool(cfg.get("in_diversified_8"))
        }

        groups: Dict[str, Dict[str, Any]] = {
            "all_30": _compute_metrics_summary(
                all_trades, total_years=total_years, strategy_count=len(self.roster)
            ),
            "top_15_realized": _compute_metrics_summary(
                [t for t in all_trades if t["strategy_id"] in top_15_realized_ids],
                total_years=total_years,
                strategy_count=len(top_15_realized_ids),
            ),
            "top_15_conviction": _compute_metrics_summary(
                [t for t in all_trades if t["strategy_id"] in top_15_conv_ids],
                total_years=total_years,
                strategy_count=len(top_15_conv_ids),
            ),
            "non_overlapping_18": _compute_metrics_summary(
                [t for t in all_trades if t["strategy_id"] in non_ov_ids],
                total_years=total_years,
                strategy_count=len(non_ov_ids),
            ),
            "diversified_8": _compute_metrics_summary(
                [t for t in all_trades if t["strategy_id"] in div8_ids],
                total_years=total_years,
                strategy_count=len(div8_ids),
            ),
        }
        summary = dict(groups["all_30"])

        # Per-Symbol Breakdown across all active symbols
        trades_by_sym: Dict[str, List[Dict[str, Any]]] = {sym: [] for sym in active_symbols}
        for t in all_trades:
            if t["symbol"] in trades_by_sym:
                trades_by_sym[t["symbol"]].append(t)
        per_symbol: List[Dict[str, Any]] = []
        for sym in active_symbols:
            sm = _compute_metrics_summary(
                trades_by_sym[sym],
                total_years=total_years,
                strategy_count=len(strats_by_sym.get(sym, [])),
            )
            per_symbol.append({"symbol": sym, **sm})
        per_symbol.sort(key=lambda r: (r["net_pips"], r["total_r"], r["trades"]), reverse=True)

        # Guardrail & Smart Placement Audit
        smart_actions = dict(self.correlation_guard.smart_stats)
        if not s["corr_cfg"].get("enabled", True):
            for gk in (
                "CURRENCY_NET_CAP",
                "CURRENCY_GROSS_CAP",
                "CORR_ADVERSE_DRAWDOWN",
                "CORR_TIMING_COOLDOWN",
                "CORR_CLUSTER_CAP",
            ):
                guard_blocks[gk] = 0
        if not bool(s["corr_cfg"].get("enable_signal_ranking", True)):
            smart_actions["ranked_batches"] = 0
        if not bool(s["corr_cfg"].get("enable_lot_tapering", True)):
            smart_actions["tapered_entries"] = 0
        if not bool(s["corr_cfg"].get("enable_cluster_room_making", True)):
            smart_actions["cluster_room_cuts"] = 0

        total_guard_blocks = int(sum(guard_blocks.values()))
        guard_audit: Dict[str, Any] = {
            "total_guard_blocks": total_guard_blocks,
            "guard_blocks": guard_blocks,
            "smart_actions": smart_actions,
            "signals_evaluated": int(counters["signals_evaluated"]),
            "signals_generated": int(counters["signals_generated"]),
            "trades_executed": int(counters["trades_executed"]),
            "accepted_direct": int(counters["controller_accepted_direct"]),
            "accepted_room_made": int(counters["controller_accepted_room_made"]),
            "loss_cuts_for_room": int(counters["controller_loss_cuts_for_room"]),
            "winners_protected": int(counters["controller_winners_protected"]),
            "losers_protected": int(counters["controller_losers_protected"]),
            "queue_enqueued": int(counters["queue_enqueued"]),
            "queue_dispatched": int(counters["queue_dispatched"]),
            "queue_dropped": int(counters["queue_dropped"]),
            "capacity_deferred_count": int(counters["signals_quashed_capacity_full"]),
        }

        elapsed_sec = round(time.perf_counter() - t0, 4)
        return BacktestResult(
            mode=s["mode"],
            eval_kernel=s["eval_kernel"],
            config=self.config,
            symbols=list(active_symbols),
            summary=summary,
            groups=groups,
            per_strategy=per_strategy,
            per_symbol=per_symbol,
            era_summaries=era_summaries,
            trades=all_trades,
            guard_audit=guard_audit,
            elapsed_sec=elapsed_sec,
        )


def run_ablation(
    datasets: Mapping[str, Any],
    base_config: Optional[SimulationConfig] = None,
    symbols: Optional[Sequence[str]] = None,
    modes: Optional[Sequence[str]] = None,
    eval_kernel: Optional[str] = None,
    warmup_bars: Optional[int] = None,
    compounding: Optional[bool] = None,
    include_ecn_friction: Optional[bool] = None,
    close_open_at_era_end: Optional[bool] = None,
    config_path: Optional[str] = None,
    config_overrides: Optional[Mapping[str, Any]] = None,
    exclude_strategies: Optional[Sequence[str]] = None,
    placement_mode: Optional[str] = None,
) -> Dict[str, BacktestResult]:
    """Runs side-by-side 4-mode ablation (`deployed`, `v509-binary`, `v502-shield`, `v500-raw`)."""
    target_modes = tuple(modes) if modes else VALID_MODES
    base = copy.deepcopy(base_config) if base_config is not None else SimulationConfig()

    if eval_kernel is not None:
        base.eval_kernel = str(eval_kernel)
    if warmup_bars is not None:
        base.warmup_bars = int(warmup_bars)
    if compounding is not None:
        base.compounding = bool(compounding)
    if include_ecn_friction is not None:
        base.include_ecn_friction = bool(include_ecn_friction)
    if close_open_at_era_end is not None:
        base.close_open_at_era_end = bool(close_open_at_era_end)
    if config_path is not None:
        base.config_path = config_path
    if config_overrides is not None:
        merged_ov = dict(base.config_overrides or {})
        merged_ov.update(dict(config_overrides))
        base.config_overrides = merged_ov
    if symbols is not None:
        base.symbols = [clean_fx_symbol(s) for s in symbols if clean_fx_symbol(s)]
    if exclude_strategies is not None:
        base.exclude_strategies = _normalize_exclude_strategies(exclude_strategies)
    if placement_mode is not None:
        base.placement_mode = str(placement_mode)

    results: Dict[str, BacktestResult] = {}
    for mode_name in target_modes:
        mode_cfg = copy.deepcopy(base)
        mode_cfg.mode = str(mode_name)
        backtester = DeployedFleetBacktester(mode_cfg)
        results[str(mode_name)] = backtester.run(datasets, symbols=mode_cfg.symbols)
    return results


__all__ = [
    "BacktestResult",
    "DeployedFleetBacktester",
    "SimulationConfig",
    "VALID_KERNELS",
    "VALID_MODES",
    "VALID_PLACEMENT_MODES",
    "run_ablation",
]
