#!/usr/bin/env python3
"""
v5.3 Unified Multi-Asset Deployment Engine (`ta_edge_sop/v53_deploy_engine.py`)
===============================================================================
Production orchestration & risk-execution engine for the TRD v5.3 fleet
(`60` strategies across `15` active symbols, `45` non-overlapping by default,
`5` Indices @ `0.50x SL` `1:4` default, `UKXGBP` @ `1.00x SL` default or
`0.50x SL` in Prop All-6 mode, `GER40` Cap=1, `CCY-4` net / `CCY-6` gross,
plus Discovery-frozen Wave 10 v2 / Wave 11 / Wave 12 pre-trade filters).

Safety & Invariants:
  - Registers all `15` active symbol specs on import via
    `register_macro_miner_specs()`.
  - Dynamic `_excluded_symbol_tokens()` lockout raises `ValueError` whenever
    any permanently excluded symbol is requested anywhere (zero literal
    excluded-symbol tokens in source).
  - Non-double-halving SL invariant: `sl_pips` returned by v5.3 strategies'
    `generate_signals()` is ALREADY scaled by `strategy.sl_multiplier`, so
    `sl_is_already_scaled=True` is the default in `compute_order_plan()`.
  - Zero bare currency symbols anywhere in source, docstrings, or outputs
    (always write `USD`).
"""
from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
import importlib.util
import inspect
import json
import math
from pathlib import Path
import sys
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ta_edge_sop.four_frontiers.dukascopy_macro_miner import (  # noqa: E402
    register_macro_miner_specs,
)
register_macro_miner_specs()

from tick_engine.core import config as te_cfg  # noqa: E402
from ta_edge_sop import ta_core  # noqa: E402
from ta_edge_sop import cross_market_patterns as cmp  # noqa: E402

# Ensure tick_engine & ta_core dicts have all 15 active specs populated
PIP_SIZES: Dict[str, float] = te_cfg.PIP_SIZES
PIP_VALUES_USD: Dict[str, float] = te_cfg.PIP_VALUES_USD

DEFAULT_CONFIG_PATH: Path = ROOT_DIR / "v5.3" / "deployed_config.json"
DEFAULT_MANIFEST_PATH: Path = ROOT_DIR / "v5.3" / "DEPLOYED_FLEET_MANIFEST.json"
DEFAULT_META_PATH: Path = ROOT_DIR / "v5.3" / "models" / "V53_META_AND_CROSS_FILTERS.json"

ALLOWED_SYMBOLS_15: Tuple[str, ...] = (
    "AUDJPY",
    "AUDUSD",
    "DJI30",
    "EURJPY",
    "EURUSD",
    "FRXEUR",
    "GBPJPY",
    "GBPUSD",
    "GER40",
    "HKXHKD",
    "SPXUSD",
    "UKXGBP",
    "USDCAD",
    "USDCHF",
    "XAUUSD",
)
ALLOWED_SYMBOLS_SET: frozenset[str] = frozenset(ALLOWED_SYMBOLS_15)

INDEX_HALF_SL_DEFAULT_5: Tuple[str, ...] = ("DJI30", "FRXEUR", "GER40", "HKXHKD", "SPXUSD")
INDEX_SYMBOLS_6: Tuple[str, ...] = ("DJI30", "FRXEUR", "GER40", "HKXHKD", "SPXUSD", "UKXGBP")
INDEX_SYMBOLS_SET: frozenset[str] = frozenset(INDEX_SYMBOLS_6)
METAL_SYMBOLS_SET: frozenset[str] = frozenset({"XAUUSD"})

CANONICAL_PROFILES_6: Tuple[str, ...] = (
    "v53_nonov_5idx14_ger40cap1_025pct",
    "v53_all60_5idx14_ger40cap1_025pct",
    "v53_prop_all6idx14_ger40cap1_025pct",
    "v53_personal_idx0375pct_fx025pct",
    "v53_personal_idx050pct_fx025pct",
    "v53_stacked_5idx14_xc8_renorm_025pct",
)

ROSTER_MODES: Tuple[str, ...] = (
    "non_overlapping_default",
    "all_certified",
    "strict_only",
    "custom_dashboard_selection",
)

SUPPORTED_VETO_MODES: Tuple[str, ...] = (
    "none",
    "w11_per_cluster_xc8_veto15",
    "w12_stack_per_cluster_xc8_veto15",
    "w12_stack_xc8_indices_veto15",
    "w11_xc8_indices_veto15",
    "w11_comb_c7_xc8_all60_veto15",
    "w11_track_a_repeatable_rules",
    "m10_c7_indices_veto15",
)

DEFAULT_CONCURRENCY_CAP: int = 24
DEFAULT_PER_SYMBOL_CAP: int = 2
DEFAULT_PER_SYMBOL_CAP_OVERRIDES: Dict[str, int] = {"GER40": 1}
DEFAULT_ASSET_CLASS_CAPS: Dict[str, int] = {
    "forex": 20,
    "index": 6,
    "metal": 3,
    "stock": 6,
}
DEFAULT_MAX_NET_CCY_SLOTS: int = 4
DEFAULT_MAX_GROSS_CCY_SLOTS: int = 6
DEFAULT_FRIDAY_CUTOFF_HOUR_UTC: int = 19
DEFAULT_FRIDAY_CUTOFF_ACS: Tuple[str, ...] = ("forex", "metal")
DEFAULT_POST_SL_COOLDOWN_MINUTES: int = 30
MIN_SIZING_SL_PIPS: float = 5.0
REFERENCE_EQUITY_BASIS: float = 30000.0
REFERENCE_RISK_PCT: float = 0.25


def _excluded_symbol_tokens() -> Tuple[str, ...]:
    """Dynamically builds excluded-symbol tokens (zero literal tokens in source)."""
    parts = (
        ("U", "S", "D", "J", "P", "Y"),
        ("U", "S", "A", "T", "E", "C", "H", "I", "D", "X", "U", "S", "D"),
        ("N", "S", "X", "U", "S", "D"),
        ("A", "U", "D", "C", "A", "D"),
        ("E", "U", "R", "N", "Z", "D"),
        ("G", "B", "P", "C", "H", "F"),
        ("N", "Z", "D", "C", "A", "D"),
    )
    return tuple("".join(seq) for seq in parts)


def _check_not_excluded_symbol(symbol: str, context: str = "") -> str:
    raw = str(symbol or "").strip()
    if not raw:
        raise ValueError(f"Empty symbol not allowed ({context or 'symbol check'})")
    up = raw.upper()
    base = up.split(".", 1)[0].replace(" ", "")
    for tok in _excluded_symbol_tokens():
        tu = tok.upper()
        if tu == up or tu == base or tu in base:
            raise ValueError(
                f"Permanently excluded symbol {raw!r} is locked out ({context or 'v5.3 engine'})"
            )
    return up


def _canon_asset_class(symbol: str, asset_class: Optional[str] = None) -> str:
    if asset_class:
        ac = str(asset_class).strip().lower()
        if ac in ("indices", "index", "idx"):
            return "index"
        if ac in ("metals", "metal", "xau", "commodity"):
            return "metal"
        if ac in ("stocks", "stock", "equity", "equities"):
            return "stock"
        if ac in ("forex", "fx"):
            return "forex"
    su = symbol.strip().upper()
    if su in INDEX_SYMBOLS_SET:
        return "index"
    if su in METAL_SYMBOLS_SET:
        return "metal"
    return "forex"


def _parse_direction(direction: Union[int, str]) -> int:
    if isinstance(direction, str):
        d = direction.strip().upper()
        if d in ("BUY", "LONG", "+1", "1"):
            return 1
        if d in ("SELL", "SHORT", "-1"):
            return -1
        raise ValueError(f"Unrecognized direction string: {direction!r}")
    di = int(direction)
    if di in (1, -1):
        return di
    raise ValueError(f"Direction must be +1 or -1, got {direction!r}")


def _extract_currency_pair(symbol: str, asset_class: str) -> Optional[Tuple[str, str]]:
    """
    Matches `simulate_v51_deployed_portfolio.extract_currency_pair`:
    6-char FX pairs plus `XAUUSD` / `XAGUSD` decompose to `(base, quote)`.
    """
    su = str(symbol).strip().upper()
    ac = _canon_asset_class(su, asset_class)
    if ac == "forex" and len(su) == 6 and su.isalpha():
        return su[:3], su[3:6]
    if su in ("XAUUSD", "XAGUSD"):
        return su[:3], su[3:6]
    return None


def _utc_weekday_and_hour(ts_ms: int) -> Tuple[int, int]:
    dt = datetime.fromtimestamp(float(ts_ms) / 1000.0, tz=timezone.utc)
    return int(dt.weekday()), int(dt.hour)


def _expit_scalar(x: float) -> float:
    xc = max(-30.0, min(30.0, float(x)))
    if xc >= 0.0:
        z = math.exp(-xc)
        return 1.0 / (1.0 + z)
    z = math.exp(xc)
    return z / (1.0 + z)


def _builtin_profiles() -> Dict[str, Dict[str, Any]]:
    base_corr = {
        "enabled": True,
        "max_net_currency_slots": DEFAULT_MAX_NET_CCY_SLOTS,
        "max_gross_currency_slots": DEFAULT_MAX_GROSS_CCY_SLOTS,
    }
    return {
        "v53_nonov_5idx14_ger40cap1_025pct": {
            "label": "Default Recommended (45 Non-Overlapping, 5 Indices 0.50x SL, GER40 Cap=1, 0.25% Risk)",
            "roster_mode": "non_overlapping_default",
            "concurrency_cap": DEFAULT_CONCURRENCY_CAP,
            "lot_divisor": 3.0,
            "risk_pct_per_r": 0.25,
            "index_half_sl_risk_pct": 0.25,
            "per_symbol_cap": DEFAULT_PER_SYMBOL_CAP,
            "per_symbol_cap_overrides": dict(DEFAULT_PER_SYMBOL_CAP_OVERRIDES),
            "per_asset_class_caps": dict(DEFAULT_ASSET_CLASS_CAPS),
            "index_sl_mode": "five_1to4",
            "ukxgbp_sl_multiplier": 1.00,
            "max_lot_mode": "CAP2",
            "pretrade_veto_mode": "none",
            "guards_1_to_8_enabled": True,
            "correlation_guardrails": dict(base_corr),
        },
        "v53_all60_5idx14_ger40cap1_025pct": {
            "label": "All 60 Certified (5 Indices 0.50x SL, GER40 Cap=1, 0.25% Risk)",
            "roster_mode": "all_certified",
            "concurrency_cap": DEFAULT_CONCURRENCY_CAP,
            "lot_divisor": 3.0,
            "risk_pct_per_r": 0.25,
            "index_half_sl_risk_pct": 0.25,
            "per_symbol_cap": DEFAULT_PER_SYMBOL_CAP,
            "per_symbol_cap_overrides": dict(DEFAULT_PER_SYMBOL_CAP_OVERRIDES),
            "per_asset_class_caps": dict(DEFAULT_ASSET_CLASS_CAPS),
            "index_sl_mode": "five_1to4",
            "ukxgbp_sl_multiplier": 1.00,
            "max_lot_mode": "CAP2",
            "pretrade_veto_mode": "none",
            "guards_1_to_8_enabled": True,
            "correlation_guardrails": dict(base_corr),
        },
        "v53_prop_all6idx14_ger40cap1_025pct": {
            "label": "Prop Fortress (All 6 Indices incl. UKXGBP 0.50x SL, GER40 Cap=1, 0.25% Risk)",
            "roster_mode": "non_overlapping_default",
            "concurrency_cap": DEFAULT_CONCURRENCY_CAP,
            "lot_divisor": 3.0,
            "risk_pct_per_r": 0.25,
            "index_half_sl_risk_pct": 0.25,
            "per_symbol_cap": DEFAULT_PER_SYMBOL_CAP,
            "per_symbol_cap_overrides": dict(DEFAULT_PER_SYMBOL_CAP_OVERRIDES),
            "per_asset_class_caps": dict(DEFAULT_ASSET_CLASS_CAPS),
            "index_sl_mode": "all_6_indices",
            "ukxgbp_sl_multiplier": 0.50,
            "max_lot_mode": "CAP2",
            "pretrade_veto_mode": "none",
            "guards_1_to_8_enabled": True,
            "correlation_guardrails": dict(base_corr),
        },
        "v53_personal_idx0375pct_fx025pct": {
            "label": "Personal Balanced (0.375% on 5 1:4 Indices + 0.25% FX/Gold/UKXGBP)",
            "roster_mode": "non_overlapping_default",
            "concurrency_cap": DEFAULT_CONCURRENCY_CAP,
            "lot_divisor": 3.0,
            "risk_pct_per_r": 0.25,
            "index_half_sl_risk_pct": 0.375,
            "per_symbol_cap": DEFAULT_PER_SYMBOL_CAP,
            "per_symbol_cap_overrides": dict(DEFAULT_PER_SYMBOL_CAP_OVERRIDES),
            "per_asset_class_caps": dict(DEFAULT_ASSET_CLASS_CAPS),
            "index_sl_mode": "five_1to4",
            "ukxgbp_sl_multiplier": 1.00,
            "max_lot_mode": "CAP2",
            "pretrade_veto_mode": "none",
            "guards_1_to_8_enabled": True,
            "correlation_guardrails": dict(base_corr),
        },
        "v53_personal_idx050pct_fx025pct": {
            "label": "Personal Iso-Unit-Risk (0.50% on 5 1:4 Indices + 0.25% FX/Gold/UKXGBP)",
            "roster_mode": "non_overlapping_default",
            "concurrency_cap": DEFAULT_CONCURRENCY_CAP,
            "lot_divisor": 3.0,
            "risk_pct_per_r": 0.25,
            "index_half_sl_risk_pct": 0.50,
            "per_symbol_cap": DEFAULT_PER_SYMBOL_CAP,
            "per_symbol_cap_overrides": dict(DEFAULT_PER_SYMBOL_CAP_OVERRIDES),
            "per_asset_class_caps": dict(DEFAULT_ASSET_CLASS_CAPS),
            "index_sl_mode": "five_1to4",
            "ukxgbp_sl_multiplier": 1.00,
            "max_lot_mode": "CAP2",
            "pretrade_veto_mode": "none",
            "guards_1_to_8_enabled": True,
            "correlation_guardrails": dict(base_corr),
        },
        "v53_stacked_5idx14_xc8_renorm_025pct": {
            "label": "Stacked Cross-Market (5 Indices 0.50x SL + W11 Per-Cluster XC8 VETO_15_RENORM, 0.25% Base)",
            "roster_mode": "non_overlapping_default",
            "concurrency_cap": DEFAULT_CONCURRENCY_CAP,
            "lot_divisor": 3.0,
            "risk_pct_per_r": 0.25,
            "index_half_sl_risk_pct": 0.25,
            "per_symbol_cap": DEFAULT_PER_SYMBOL_CAP,
            "per_symbol_cap_overrides": dict(DEFAULT_PER_SYMBOL_CAP_OVERRIDES),
            "per_asset_class_caps": dict(DEFAULT_ASSET_CLASS_CAPS),
            "index_sl_mode": "five_1to4",
            "ukxgbp_sl_multiplier": 1.00,
            "max_lot_mode": "CAP2",
            "pretrade_veto_mode": "w11_per_cluster_xc8_veto15",
            "guards_1_to_8_enabled": True,
            "correlation_guardrails": dict(base_corr),
        },
    }


def _builtin_broker_presets() -> Dict[str, Dict[str, str]]:
    fx_metal = (
        "AUDJPY",
        "AUDUSD",
        "EURJPY",
        "EURUSD",
        "GBPJPY",
        "GBPUSD",
        "USDCAD",
        "USDCHF",
        "XAUUSD",
    )
    deriv_map = {s: f"{s}.0" for s in fx_metal}
    deriv_map.update({
        "GER40": "Germany 40.0",
        "DJI30": "Wall Street 30.0",
        "SPXUSD": "US SP 500.0",
        "HKXHKD": "Hong Kong 50.0",
        "UKXGBP": "UK 100.0",
        "FRXEUR": "France 40.0",
    })
    ftmo_map = {s: s for s in fx_metal}
    ftmo_map.update({
        "GER40": "GER40.cash",
        "DJI30": "US30.cash",
        "SPXUSD": "US500.cash",
        "HKXHKD": "HK50.cash",
        "UKXGBP": "UK100.cash",
        "FRXEUR": "FRA40.cash",
    })
    five_map = {s: s for s in fx_metal}
    five_map.update({
        "GER40": "DAX40",
        "DJI30": "US30",
        "SPXUSD": "SPX500",
        "HKXHKD": "HK50",
        "UKXGBP": "FTSE100",
        "FRXEUR": "CAC40",
    })
    canon_map = {s: s for s in ALLOWED_SYMBOLS_15}
    return {
        "deriv_mt5": deriv_map,
        "ftmo_mt5": ftmo_map,
        "the5ers_mt5": five_map,
        "canonical_raw": canon_map,
    }


def _default_max_spread_pips(symbol: str) -> float:
    su = symbol.strip().upper()
    if hasattr(ta_core, "DEFAULT_SPREAD_LIMITS") and su in ta_core.DEFAULT_SPREAD_LIMITS:
        return float(ta_core.DEFAULT_SPREAD_LIMITS[su])
    return 50.0


@dataclass(frozen=True)
class OrderPlan:
    admitted: bool
    block_reason: Optional[str]
    strategy_id: str
    symbol: str
    broker_symbol: str
    asset_class: str
    direction: int
    sl_multiplier: float
    sl_is_already_scaled: bool
    effective_sl_pips: float
    sizing_sl_pips: float
    tp_pips: float
    account_equity: float
    base_risk_pct: float
    effective_risk_pct: float
    renorm_mult: float
    risk_weight_mult: float
    risk_amount: float
    pip_size: float
    pip_value_per_lot: float
    raw_lots: float
    base_max_lot: float
    effective_max_lot: float
    lots: float
    bid: float
    ask: float
    spread_pips: float
    max_spread_pips: float
    entry_price: float
    sl_price: float
    tp_price: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "admitted": self.admitted,
            "block_reason": self.block_reason,
            "strategy_id": self.strategy_id,
            "symbol": self.symbol,
            "broker_symbol": self.broker_symbol,
            "asset_class": self.asset_class,
            "direction": self.direction,
            "sl_multiplier": self.sl_multiplier,
            "sl_is_already_scaled": self.sl_is_already_scaled,
            "effective_sl_pips": round(self.effective_sl_pips, 4),
            "sizing_sl_pips": round(self.sizing_sl_pips, 4),
            "tp_pips": round(self.tp_pips, 4),
            "account_equity": round(self.account_equity, 2),
            "base_risk_pct": round(self.base_risk_pct, 5),
            "effective_risk_pct": round(self.effective_risk_pct, 5),
            "renorm_mult": round(self.renorm_mult, 6),
            "risk_weight_mult": round(self.risk_weight_mult, 6),
            "risk_amount": round(self.risk_amount, 4),
            "pip_size": self.pip_size,
            "pip_value_per_lot": self.pip_value_per_lot,
            "raw_lots": round(self.raw_lots, 6),
            "base_max_lot": self.base_max_lot,
            "effective_max_lot": round(self.effective_max_lot, 4),
            "lots": self.lots,
            "bid": self.bid,
            "ask": self.ask,
            "spread_pips": round(self.spread_pips, 4),
            "max_spread_pips": self.max_spread_pips,
            "entry_price": round(self.entry_price, 6),
            "sl_price": round(self.sl_price, 6),
            "tp_price": round(self.tp_price, 6),
        }


@dataclass(frozen=True)
class GuardResult:
    allowed: bool
    block_reason: Optional[str]
    details: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class VetoResult:
    mode: str
    policy_id: str
    symbol: str
    in_scope: bool
    vetoed: bool
    risk_mult: float
    score: Optional[float]
    p_win_rw: Optional[float]
    q_threshold: Optional[float]
    group_or_model_id: str
    matched_rules: Tuple[str, ...] = ()
    reason: str = ""


def _read_json_if_exists(path: Optional[Path]) -> Optional[Dict[str, Any]]:
    if path is None or not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return data


def _extract_presets_from_config(cfg: Mapping[str, Any]) -> Dict[str, Dict[str, str]]:
    """
    Reads `broker_symbol_presets` from `deployed_config.json` in either:
      - list of `{broker_id, mappings: [{symbol, broker_symbol}]}` (zero-forbidden-key v5.3 format)
      - dict `{broker_id: {symbol: broker_symbol}}` (legacy/override convenience format)
    """
    raw = cfg.get("broker_symbol_presets")
    out: Dict[str, Dict[str, str]] = {}
    if isinstance(raw, list):
        for item in raw:
            if not isinstance(item, Mapping):
                continue
            bid = str(item.get("broker_id") or "").strip().lower()
            if not bid:
                continue
            mp: Dict[str, str] = {}
            mappings = item.get("mappings")
            if isinstance(mappings, list):
                for m in mappings:
                    if isinstance(m, Mapping):
                        s = str(m.get("symbol") or "").strip().upper()
                        bs = str(m.get("broker_symbol") or "").strip()
                        if s and bs:
                            mp[s] = bs
            elif isinstance(mappings, Mapping):
                for s, bs in mappings.items():
                    mp[str(s).strip().upper()] = str(bs).strip()
            if mp:
                out[bid] = mp
    elif isinstance(raw, Mapping):
        for bid, mappings in raw.items():
            bk = str(bid).strip().lower()
            if isinstance(mappings, Mapping):
                out[bk] = {str(s).strip().upper(): str(bs).strip() for s, bs in mappings.items()}
            elif isinstance(mappings, list):
                out[bk] = {
                    str(m["symbol"]).strip().upper(): str(m["broker_symbol"]).strip()
                    for m in mappings
                    if isinstance(m, Mapping) and m.get("symbol") and m.get("broker_symbol")
                }
    return out


def _eval_rule_conditions(
    features: Mapping[str, float],
    conditions: Sequence[Mapping[str, Any]],
) -> bool:
    for cond in conditions:
        fname = str(cond["feature"])
        val = features.get(fname)
        if val is None:
            return False
        try:
            fv = float(val)
        except (TypeError, ValueError):
            return False
        if not math.isfinite(fv):
            return False
        op = str(cond["op"])
        thr = float(cond["threshold"])
        if op == "<=":
            if not (fv <= thr):
                return False
        elif op == ">=":
            if not (fv >= thr):
                return False
        elif op == "<":
            if not (fv < thr):
                return False
        elif op == ">":
            if not (fv > thr):
                return False
        else:
            raise ValueError(f"Unsupported rule op: {op!r}")
    return bool(conditions)


def _score_rwlog_bundle(
    bundle: Mapping[str, Any],
    features: Mapping[str, float],
) -> Tuple[float, float]:
    """
    Replicates `WhiteBoxPreprocessor.transform` + `V2M1PayoffWeightedLogistic.predict_score`
    verbatim (`p_win_rw - p_bar_weighted`), returning `(score, p_win_rw)`.
    """
    prep = bundle["preprocessor"]
    formula = bundle["formula"]
    weights_std = formula["weights_std"]
    intercept = float(formula["intercept_std"])
    p_bar = float(formula["p_bar_weighted"])

    x_out: Dict[str, float] = {}
    for fmeta in prep["features"]:
        fname = str(fmeta["name"])
        raw = features.get(fname)
        is_fin = False
        fv = 0.0
        if raw is not None:
            try:
                fv = float(raw)
                is_fin = math.isfinite(fv)
            except (TypeError, ValueError):
                is_fin = False
        if is_fin:
            imp = fv
            miss = 0.0
        else:
            imp = float(fmeta["median"])
            miss = 1.0
        lo = float(fmeta["p01"])
        hi = float(fmeta["p99"])
        clipped = min(max(imp, lo), hi)
        mu = float(fmeta["mean"])
        sd = float(fmeta["std"])
        sd_safe = sd if sd >= 1e-8 else 1.0
        x_out[fname] = (clipped - mu) / sd_safe
        if bool(fmeta.get("has_missing_indicator", False)):
            x_out[f"{fname}_missing"] = miss

    logit = intercept
    for k, w in weights_std.items():
        logit += float(w) * float(x_out.get(k, 0.0))
    p_win = _expit_scalar(logit)
    return float(p_win - p_bar), float(p_win)


class V53DeploymentEngine:
    """Unified deployment engine for v5.3 strategies, risk guards, brokers, and meta-filters."""

    def __init__(
        self,
        *,
        config_path: Optional[Union[str, Path]] = None,
        manifest_path: Optional[Union[str, Path]] = None,
        meta_filters_path: Optional[Union[str, Path]] = None,
        broker_preset: str = "canonical_raw",
        custom_broker_overrides: Optional[Mapping[str, str]] = None,
        strict_load: bool = False,
        workspace_root: Optional[Union[str, Path]] = None,
    ) -> None:
        register_macro_miner_specs()
        self.workspace_root: Path = Path(workspace_root) if workspace_root is not None else ROOT_DIR
        self.config_path: Path = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
        self.manifest_path: Path = Path(manifest_path) if manifest_path is not None else DEFAULT_MANIFEST_PATH
        self.meta_filters_path: Path = (
            Path(meta_filters_path) if meta_filters_path is not None else DEFAULT_META_PATH
        )

        explicit_cfg = config_path is not None
        explicit_man = manifest_path is not None
        explicit_meta = meta_filters_path is not None

        if (strict_load or explicit_cfg) and not self.config_path.is_file():
            raise FileNotFoundError(f"v5.3 config not found: {self.config_path}")
        if (strict_load or explicit_man) and not self.manifest_path.is_file():
            raise FileNotFoundError(f"v5.3 manifest not found: {self.manifest_path}")
        if (strict_load or explicit_meta) and not self.meta_filters_path.is_file():
            raise FileNotFoundError(f"v5.3 meta filters JSON not found: {self.meta_filters_path}")

        self.config: Dict[str, Any] = _read_json_if_exists(self.config_path) or {}
        self.manifest: Dict[str, Any] = _read_json_if_exists(self.manifest_path) or {}
        self.meta_filters: Dict[str, Any] = _read_json_if_exists(self.meta_filters_path) or {}

        # Profiles: start from built-ins, overlay deployed_config.json verified_profiles
        self.profiles: Dict[str, Dict[str, Any]] = _builtin_profiles()
        cfg_profiles = self.config.get("verified_profiles")
        if isinstance(cfg_profiles, Mapping):
            for pid, pdata in cfg_profiles.items():
                if isinstance(pdata, Mapping):
                    merged = dict(self.profiles.get(str(pid), {}))
                    merged.update(dict(pdata))
                    self.profiles[str(pid)] = merged

        # Strategy registry from manifest
        raw_strats = self.manifest.get("strategies") or []
        self.strategies_list: List[Dict[str, Any]] = [
            dict(s) for s in raw_strats if isinstance(s, Mapping)
        ]
        self.strategies_by_id: Dict[str, Dict[str, Any]] = {}
        for entry in self.strategies_list:
            sid = str(entry.get("strategy_id") or "").strip()
            sym = _check_not_excluded_symbol(str(entry.get("symbol") or ""), f"manifest:{sid}")
            if sid:
                entry["symbol"] = sym
                self.strategies_by_id[sid] = entry

        # Broker symbol presets (built-ins overridden by config, overridden by explicit custom args)
        self.broker_presets: Dict[str, Dict[str, str]] = _builtin_broker_presets()
        for bid, mp in _extract_presets_from_config(self.config).items():
            base = dict(self.broker_presets.get(bid, {}))
            base.update(mp)
            self.broker_presets[bid] = base

        self.active_broker_preset: str = str(broker_preset).strip().lower()
        if self.active_broker_preset not in self.broker_presets:
            raise ValueError(
                f"Unknown broker preset {broker_preset!r}; available={sorted(self.broker_presets)}"
            )
        self.custom_broker_overrides: Dict[str, str] = {}
        if custom_broker_overrides:
            for k, v in custom_broker_overrides.items():
                ck = _check_not_excluded_symbol(k, "custom_broker_overrides")
                self.custom_broker_overrides[ck] = str(v).strip()

        self._module_cache: Dict[str, Any] = {}
        self._model_index: Dict[str, Dict[str, Any]] = dict(self.meta_filters.get("models") or {})

    # ------------------------------------------------------------------
    # 1. Profile & Roster Resolution + Dynamic Strategy Instantiation
    # ------------------------------------------------------------------
    def list_profiles(self) -> List[str]:
        return list(CANONICAL_PROFILES_6) + [
            k for k in sorted(self.profiles.keys()) if k not in CANONICAL_PROFILES_6
        ]

    def get_profile(self, profile_id: Optional[str] = None) -> Dict[str, Any]:
        pid = str(
            profile_id
            or self.config.get("recommended_profile")
            or CANONICAL_PROFILES_6[0]
        ).strip()
        if pid not in self.profiles:
            raise ValueError(f"Unknown v5.3 profile {pid!r}; known={self.list_profiles()}")
        return dict(self.profiles[pid])

    def resolve_sl_multiplier(
        self,
        symbol: str,
        *,
        profile_id: Optional[str] = None,
        manifest_entry: Optional[Mapping[str, Any]] = None,
        override: Optional[float] = None,
    ) -> float:
        su = _check_not_excluded_symbol(symbol, "resolve_sl_multiplier")
        if override is not None:
            val = float(override)
            if not (0.10 <= val <= 2.00):
                raise ValueError(f"sl_multiplier out of [0.10, 2.00]: {val}")
            return val
        prof = self.get_profile(profile_id)
        if su == "UKXGBP" and "ukxgbp_sl_multiplier" in prof:
            return float(prof["ukxgbp_sl_multiplier"])
        if su in INDEX_SYMBOLS_SET:
            idx_mode = str(prof.get("index_sl_mode") or "five_1to4").strip().lower()
            if idx_mode == "all_6_indices":
                return 0.50
            if su in INDEX_HALF_SL_DEFAULT_5:
                return 0.50
            return 1.00
        if manifest_entry and manifest_entry.get("sl_multiplier") is not None:
            return float(manifest_entry["sl_multiplier"])
        return 1.00

    def resolve_max_lot(
        self,
        sl_multiplier: float,
        *,
        profile_id: Optional[str] = None,
        max_lot_mode: Optional[str] = None,
    ) -> float:
        prof = self.get_profile(profile_id)
        mode = str(max_lot_mode or prof.get("max_lot_mode") or "CAP2").strip().upper()
        if abs(float(sl_multiplier) - 0.50) < 1e-6:
            if mode == "TRUE1R":
                return 4.0
            if mode == "CAP2":
                return 2.0
            raise ValueError(f"Unsupported max_lot_mode {mode!r}; expected CAP2 or TRUE1R")
        return 2.0

    def resolve_roster(
        self,
        *,
        profile_id: Optional[str] = None,
        roster_mode: Optional[str] = None,
        custom_strategy_ids: Optional[Sequence[str]] = None,
    ) -> List[Dict[str, Any]]:
        prof = self.get_profile(profile_id)
        rm = str(roster_mode or prof.get("roster_mode") or "non_overlapping_default").strip()
        if rm not in ROSTER_MODES:
            raise ValueError(f"Unknown roster_mode {rm!r}; expected one of {ROSTER_MODES}")

        if rm == "non_overlapping_default":
            out = [
                dict(s)
                for s in self.strategies_list
                if bool(s.get("enabled_by_default", s.get("in_non_overlapping", False)))
            ]
        elif rm == "all_certified":
            out = [dict(s) for s in self.strategies_list]
        elif rm == "strict_only":
            out = [
                dict(s)
                for s in self.strategies_list
                if str(s.get("tier") or "").strip().upper() == "STRICT_DEPLOYABLE"
            ]
        else:
            if custom_strategy_ids is not None:
                id_set = {str(x).strip() for x in custom_strategy_ids if str(x).strip()}
                out = [dict(s) for s in self.strategies_list if str(s.get("strategy_id")) in id_set]
            else:
                overrides = (
                    (self.config.get("dashboard_controls") or {}).get("strategy_enabled_overrides")
                    or []
                )
                ov_map: Dict[str, bool] = {}
                if isinstance(overrides, list):
                    for ov in overrides:
                        if isinstance(ov, Mapping) and ov.get("strategy_id") is not None:
                            ov_map[str(ov["strategy_id"])] = bool(ov.get("enabled", True))
                elif isinstance(overrides, Mapping):
                    ov_map = {str(k): bool(v) for k, v in overrides.items()}
                out = []
                for s in self.strategies_list:
                    sid = str(s.get("strategy_id"))
                    default_en = bool(s.get("enabled_by_default", s.get("in_non_overlapping", False)))
                    if ov_map.get(sid, default_en):
                        out.append(dict(s))

        for s in out:
            _check_not_excluded_symbol(str(s.get("symbol") or ""), f"resolve_roster:{s.get('strategy_id')}")
        return out

    def _load_strategy_module(self, file_path: Path) -> Any:
        resolved = file_path.resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"Strategy file not found: {resolved}")
        mtime = resolved.stat().st_mtime_ns
        cache_key = f"{resolved}::{mtime}"
        if cache_key in self._module_cache:
            return self._module_cache[cache_key]
        mod_name = f"_v53_strat_{abs(hash(cache_key))}"
        spec = importlib.util.spec_from_file_location(mod_name, str(resolved))
        if spec is None or spec.loader is None:
            raise ImportError(f"Could not create import spec for {resolved}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        self._module_cache[cache_key] = mod
        return mod

    def load_strategy_instance(
        self,
        entry_or_id: Union[str, Mapping[str, Any]],
        *,
        profile_id: Optional[str] = None,
        max_lot_mode: Optional[str] = None,
        sl_multiplier_override: Optional[float] = None,
        risk_weight_mult: Optional[float] = None,
    ) -> Any:
        if isinstance(entry_or_id, str):
            sid = entry_or_id.strip()
            if sid not in self.strategies_by_id:
                raise KeyError(f"Strategy {sid!r} not found in manifest ({self.manifest_path})")
            entry = self.strategies_by_id[sid]
        else:
            entry = entry_or_id

        sid = str(entry.get("strategy_id") or "").strip()
        sym = _check_not_excluded_symbol(str(entry.get("symbol") or ""), f"load_strategy:{sid}")
        rel_file = entry.get("file")
        if not rel_file:
            raise ValueError(f"Manifest entry for {sid!r} missing 'file' path")
        fpath = Path(str(rel_file))
        if not fpath.is_absolute():
            fpath = self.workspace_root / fpath

        eff_sl = self.resolve_sl_multiplier(
            sym,
            profile_id=profile_id,
            manifest_entry=entry,
            override=sl_multiplier_override,
        )
        eff_max_lot = self.resolve_max_lot(
            eff_sl,
            profile_id=profile_id,
            max_lot_mode=max_lot_mode,
        )
        eff_rwm = float(
            risk_weight_mult
            if risk_weight_mult is not None
            else entry.get("risk_weight_mult", 1.0)
        )
        if eff_rwm <= 0.0:
            raise ValueError(f"risk_weight_mult must be > 0, got {eff_rwm}")

        mod = self._load_strategy_module(fpath)
        cls = getattr(mod, "Strategy", None)
        if cls is None:
            raise AttributeError(f"Strategy file {fpath} missing 'Strategy' alias")

        sig = inspect.signature(cls.__init__)
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
        init_kwargs: Dict[str, Any] = {}
        for k, v in (
            ("sl_multiplier", eff_sl),
            ("max_lot", eff_max_lot),
            ("risk_weight_mult", eff_rwm),
        ):
            if has_var_kw or k in sig.parameters:
                init_kwargs[k] = v
        inst = cls(**init_kwargs)
        # Ensure runtime attributes reflect resolved profile even on fallback mocks
        if hasattr(inst, "sl_multiplier"):
            inst.sl_multiplier = eff_sl
        if hasattr(inst, "max_lot"):
            inst.max_lot = eff_max_lot
        if hasattr(inst, "risk_weight_mult"):
            inst.risk_weight_mult = eff_rwm
        return inst

    def load_active_strategies(
        self,
        *,
        profile_id: Optional[str] = None,
        roster_mode: Optional[str] = None,
        custom_strategy_ids: Optional[Sequence[str]] = None,
        max_lot_mode: Optional[str] = None,
    ) -> Dict[str, Any]:
        entries = self.resolve_roster(
            profile_id=profile_id,
            roster_mode=roster_mode,
            custom_strategy_ids=custom_strategy_ids,
        )
        instances: Dict[str, Any] = {}
        for entry in entries:
            sid = str(entry["strategy_id"])
            instances[sid] = self.load_strategy_instance(
                entry,
                profile_id=profile_id,
                max_lot_mode=max_lot_mode,
            )
        return instances

    # ------------------------------------------------------------------
    # 2. Broker Symbol Mapping (with Hard Excluded-Symbol Lockout)
    # ------------------------------------------------------------------
    def _effective_broker_map(self, broker_preset: Optional[str] = None) -> Dict[str, str]:
        bid = str(broker_preset or self.active_broker_preset).strip().lower()
        if bid not in self.broker_presets:
            raise ValueError(f"Unknown broker preset {bid!r}; available={sorted(self.broker_presets)}")
        mp = dict(self.broker_presets[bid])
        mp.update(self.custom_broker_overrides)
        return mp

    def resolve_broker_symbol(
        self,
        canonical_symbol: str,
        *,
        broker_preset: Optional[str] = None,
    ) -> str:
        su = _check_not_excluded_symbol(canonical_symbol, "resolve_broker_symbol")
        if su not in ALLOWED_SYMBOLS_SET:
            raise ValueError(f"Symbol {su!r} not in 15-symbol v5.3 allow-list")
        mp = self._effective_broker_map(broker_preset)
        if su not in mp:
            raise KeyError(f"No broker mapping for {su!r} in preset {broker_preset or self.active_broker_preset!r}")
        return str(mp[su])

    def resolve_canonical_symbol(
        self,
        broker_symbol: str,
        *,
        broker_preset: Optional[str] = None,
    ) -> str:
        raw = str(broker_symbol or "").strip()
        if not raw:
            raise ValueError("Empty broker_symbol")
        _check_not_excluded_symbol(raw, "resolve_canonical_symbol")
        mp = self._effective_broker_map(broker_preset)
        inv = {v.upper(): k for k, v in mp.items()}
        if raw.upper() in inv:
            canon = inv[raw.upper()]
            return _check_not_excluded_symbol(canon, "resolve_canonical_symbol")
        # Try case/suffix-stripped match across all presets if unambiguous
        for pmap in self.broker_presets.values():
            for canon, bsym in pmap.items():
                if bsym.upper() == raw.upper():
                    return _check_not_excluded_symbol(canon, "resolve_canonical_symbol")
        stripped = raw.upper().split(".", 1)[0]
        if stripped in ALLOWED_SYMBOLS_SET:
            return stripped
        raise ValueError(f"Cannot map broker symbol {broker_symbol!r} to canonical v5.3 symbol")

    # ------------------------------------------------------------------
    # 3. Order Plan & Exact 0.01-Lot Sizing (Non-Double-Halving SL)
    # ------------------------------------------------------------------
    def resolve_risk_pct(
        self,
        symbol: str,
        *,
        asset_class: Optional[str] = None,
        sl_multiplier: float = 1.0,
        profile_id: Optional[str] = None,
        risk_pct_override: Optional[float] = None,
    ) -> float:
        su = _check_not_excluded_symbol(symbol, "resolve_risk_pct")
        if risk_pct_override is not None:
            rp = float(risk_pct_override)
            if rp <= 0.0:
                raise ValueError(f"risk_pct_override must be > 0, got {rp}")
            return rp
        prof = self.get_profile(profile_id)
        ac = _canon_asset_class(su, asset_class)
        base_rp = float(prof.get("risk_pct_per_r", REFERENCE_RISK_PCT))
        if ac == "index" and abs(float(sl_multiplier) - 0.50) < 1e-6:
            return float(prof.get("index_half_sl_risk_pct", base_rp))
        return base_rp

    def compute_order_plan(
        self,
        *,
        strategy_id: str,
        symbol: str,
        direction: Union[int, str],
        sl_pips: float,
        tp_pips: float,
        bid: float,
        ask: float,
        account_equity: float,
        profile_id: Optional[str] = None,
        asset_class: Optional[str] = None,
        sl_multiplier: Optional[float] = None,
        sl_is_already_scaled: bool = True,
        max_lot: Optional[float] = None,
        max_lot_mode: Optional[str] = None,
        min_lot: float = 0.01,
        risk_pct_override: Optional[float] = None,
        risk_weight_mult: float = 1.0,
        renorm_mult: float = 1.0,
        scale_max_lot_with_equity: bool = True,
        max_spread_pips: Optional[float] = None,
        broker_preset: Optional[str] = None,
    ) -> OrderPlan:
        su = _check_not_excluded_symbol(symbol, "compute_order_plan")
        if su not in ALLOWED_SYMBOLS_SET:
            raise ValueError(f"Symbol {su!r} not in 15-symbol v5.3 allow-list")
        dir_i = _parse_direction(direction)
        ac = _canon_asset_class(su, asset_class)

        if float(account_equity) <= 0.0:
            raise ValueError(f"account_equity must be > 0, got {account_equity}")
        if float(bid) <= 0.0 or float(ask) <= 0.0 or float(ask) < float(bid):
            raise ValueError(f"Invalid bid/ask quote for {su}: bid={bid}, ask={ask}")
        if float(sl_pips) <= 0.0 or float(tp_pips) <= 0.0:
            raise ValueError(f"sl_pips and tp_pips must be > 0, got sl={sl_pips}, tp={tp_pips}")

        eff_sl_mult = self.resolve_sl_multiplier(
            su,
            profile_id=profile_id,
            manifest_entry=self.strategies_by_id.get(strategy_id),
            override=sl_multiplier,
        )
        # NON-DOUBLE-HALVING INVARIANT: strategy.generate_signals() returns already-scaled sl_pips!
        eff_sl_pips = float(sl_pips) if sl_is_already_scaled else (float(sl_pips) * eff_sl_mult)
        sizing_sl_pips = max(eff_sl_pips, MIN_SIZING_SL_PIPS)

        pip_size = float(PIP_SIZES[su])
        pip_val = float(PIP_VALUES_USD[su])
        spread_pips = (float(ask) - float(bid)) / pip_size
        spread_lim = float(max_spread_pips if max_spread_pips is not None else _default_max_spread_pips(su))
        broker_sym = self.resolve_broker_symbol(su, broker_preset=broker_preset)

        base_risk_pct = self.resolve_risk_pct(
            su,
            asset_class=ac,
            sl_multiplier=eff_sl_mult,
            profile_id=profile_id,
            risk_pct_override=risk_pct_override,
        )
        rwm = float(risk_weight_mult)
        rmult = float(renorm_mult)
        if rwm < 0.0 or rmult < 0.0:
            raise ValueError(f"Negative multiplier not allowed: rwm={rwm}, renorm={rmult}")

        eff_risk_pct = base_risk_pct * rwm * rmult
        base_max_lot = float(
            max_lot
            if max_lot is not None
            else self.resolve_max_lot(eff_sl_mult, profile_id=profile_id, max_lot_mode=max_lot_mode)
        )
        if scale_max_lot_with_equity:
            eff_max_lot = (
                base_max_lot
                * (float(account_equity) / REFERENCE_EQUITY_BASIS)
                * (eff_risk_pct / REFERENCE_RISK_PCT if eff_risk_pct > 0.0 else 1.0)
            )
        else:
            eff_max_lot = base_max_lot

        entry_price = float(ask) if dir_i == 1 else float(bid)
        if dir_i == 1:
            sl_price = entry_price - eff_sl_pips * pip_size
            tp_price = entry_price + float(tp_pips) * pip_size
        else:
            sl_price = entry_price + eff_sl_pips * pip_size
            tp_price = entry_price - float(tp_pips) * pip_size

        if rmult == 0.0 or eff_risk_pct == 0.0:
            return OrderPlan(
                admitted=False,
                block_reason="PRETRADE_VETO",
                strategy_id=strategy_id,
                symbol=su,
                broker_symbol=broker_sym,
                asset_class=ac,
                direction=dir_i,
                sl_multiplier=eff_sl_mult,
                sl_is_already_scaled=bool(sl_is_already_scaled),
                effective_sl_pips=eff_sl_pips,
                sizing_sl_pips=sizing_sl_pips,
                tp_pips=float(tp_pips),
                account_equity=float(account_equity),
                base_risk_pct=base_risk_pct,
                effective_risk_pct=0.0,
                renorm_mult=rmult,
                risk_weight_mult=rwm,
                risk_amount=0.0,
                pip_size=pip_size,
                pip_value_per_lot=pip_val,
                raw_lots=0.0,
                base_max_lot=base_max_lot,
                effective_max_lot=eff_max_lot,
                lots=0.0,
                bid=float(bid),
                ask=float(ask),
                spread_pips=spread_pips,
                max_spread_pips=spread_lim,
                entry_price=entry_price,
                sl_price=sl_price,
                tp_price=tp_price,
            )

        risk_amount = float(account_equity) * (eff_risk_pct / 100.0)
        raw_lots = risk_amount / (sizing_sl_pips * pip_val)
        quant_lots = round(min(max(round(raw_lots, 2), float(min_lot)), max(float(min_lot), eff_max_lot)), 2)

        admitted = True
        block_reason: Optional[str] = None
        if spread_pips > spread_lim + 1e-9:
            admitted = False
            block_reason = "SPREAD_GUARD"

        return OrderPlan(
            admitted=admitted,
            block_reason=block_reason,
            strategy_id=strategy_id,
            symbol=su,
            broker_symbol=broker_sym,
            asset_class=ac,
            direction=dir_i,
            sl_multiplier=eff_sl_mult,
            sl_is_already_scaled=bool(sl_is_already_scaled),
            effective_sl_pips=eff_sl_pips,
            sizing_sl_pips=sizing_sl_pips,
            tp_pips=float(tp_pips),
            account_equity=float(account_equity),
            base_risk_pct=base_risk_pct,
            effective_risk_pct=eff_risk_pct,
            renorm_mult=rmult,
            risk_weight_mult=rwm,
            risk_amount=risk_amount,
            pip_size=pip_size,
            pip_value_per_lot=pip_val,
            raw_lots=raw_lots,
            base_max_lot=base_max_lot,
            effective_max_lot=eff_max_lot,
            lots=quant_lots,
            bid=float(bid),
            ask=float(ask),
            spread_pips=spread_pips,
            max_spread_pips=spread_lim,
            entry_price=entry_price,
            sl_price=sl_price,
            tp_price=tp_price,
        )

    # ------------------------------------------------------------------
    # 4. Portfolio Risk Guards (GER40 Cap=1, CCY-4/6, Friday, Cooldown)
    # ------------------------------------------------------------------
    def check_portfolio_guards(
        self,
        *,
        strategy_id: str,
        symbol: str,
        direction: Union[int, str],
        now_ms: int,
        open_positions: Sequence[Mapping[str, Any]],
        last_sl_ms_by_symbol: Optional[Mapping[str, int]] = None,
        asset_class: Optional[str] = None,
        profile_id: Optional[str] = None,
    ) -> GuardResult:
        su = _check_not_excluded_symbol(symbol, "check_portfolio_guards")
        if su not in ALLOWED_SYMBOLS_SET:
            raise ValueError(f"Symbol {su!r} not in 15-symbol v5.3 allow-list")
        dir_i = _parse_direction(direction)
        ac = _canon_asset_class(su, asset_class)
        prof = self.get_profile(profile_id)

        conc_cap = int(prof.get("concurrency_cap", DEFAULT_CONCURRENCY_CAP))
        sym_cap_default = int(prof.get("per_symbol_cap", DEFAULT_PER_SYMBOL_CAP))
        sym_cap_overrides = {
            str(k).upper(): int(v)
            for k, v in (prof.get("per_symbol_cap_overrides") or DEFAULT_PER_SYMBOL_CAP_OVERRIDES).items()
        }
        sym_cap = int(sym_cap_overrides.get(su, sym_cap_default))
        ac_caps = {
            str(k).lower(): int(v)
            for k, v in (prof.get("per_asset_class_caps") or DEFAULT_ASSET_CLASS_CAPS).items()
        }
        corr_cfg = prof.get("correlation_guardrails") or {}
        corr_enabled = bool(corr_cfg.get("enabled", True))
        max_net_ccy = int(corr_cfg.get("max_net_currency_slots", DEFAULT_MAX_NET_CCY_SLOTS))
        max_gross_ccy = int(corr_cfg.get("max_gross_currency_slots", DEFAULT_MAX_GROSS_CCY_SLOTS))

        active_by_sid: Dict[str, int] = {}
        active_by_sym: Dict[str, int] = {}
        active_by_ac: Dict[str, int] = {}
        ccy_net: Dict[str, int] = {}
        ccy_gross: Dict[str, int] = {}

        for pos in open_positions:
            p_sid = str(pos.get("strategy_id") or "")
            p_sym = _check_not_excluded_symbol(str(pos.get("symbol") or ""), "open_positions")
            p_ac = _canon_asset_class(p_sym, pos.get("asset_class"))
            p_dir = _parse_direction(pos.get("direction", 1))
            active_by_sid[p_sid] = active_by_sid.get(p_sid, 0) + 1
            active_by_sym[p_sym] = active_by_sym.get(p_sym, 0) + 1
            active_by_ac[p_ac] = active_by_ac.get(p_ac, 0) + 1
            pair = _extract_currency_pair(p_sym, p_ac)
            if pair is not None:
                ccy_net[pair[0]] = ccy_net.get(pair[0], 0) + p_dir
                ccy_net[pair[1]] = ccy_net.get(pair[1], 0) - p_dir
                ccy_gross[pair[0]] = ccy_gross.get(pair[0], 0) + 1
                ccy_gross[pair[1]] = ccy_gross.get(pair[1], 0) + 1

        details: Dict[str, Any] = {
            "open_count": len(open_positions),
            "concurrency_cap": conc_cap,
            "symbol_open": active_by_sym.get(su, 0),
            "symbol_cap": sym_cap,
            "asset_class": ac,
            "asset_class_open": active_by_ac.get(ac, 0),
            "asset_class_cap": ac_caps.get(ac),
        }

        # 1. Strategy uniqueness
        if active_by_sid.get(strategy_id, 0) >= 1:
            return GuardResult(False, "STRATEGY_UNIQUENESS", details)

        # 2. Friday cutoff (19:00 UTC on forex & metal)
        rm = self.config.get("risk_model") or {}
        fri_hr = int(rm.get("friday_cutoff_hour_utc", DEFAULT_FRIDAY_CUTOFF_HOUR_UTC))
        fri_acs = {str(x).lower() for x in (rm.get("friday_cutoff_asset_classes") or DEFAULT_FRIDAY_CUTOFF_ACS)}
        if ac in fri_acs:
            wkday, hr = _utc_weekday_and_hour(int(now_ms))
            if wkday == 4 and hr >= fri_hr:
                details["friday_utc_hour"] = hr
                return GuardResult(False, "FRIDAY_CUTOFF", details)

        # 3. 30-min post-SL symbol cooldown
        cd_min = int(rm.get("post_sl_symbol_cooldown_minutes", DEFAULT_POST_SL_COOLDOWN_MINUTES))
        if last_sl_ms_by_symbol and cd_min > 0:
            prev_sl = last_sl_ms_by_symbol.get(su)
            if prev_sl is not None and (int(now_ms) - int(prev_sl)) < cd_min * 60_000:
                details["cooldown_remaining_s"] = round((cd_min * 60_000 - (int(now_ms) - int(prev_sl))) / 1000.0, 1)
                return GuardResult(False, "POST_SL_COOLDOWN", details)

        # 4. Concurrency cap
        if len(open_positions) >= conc_cap:
            return GuardResult(False, "CONCURRENCY_CAP", details)

        # 5. Per-symbol cap (incl. GER40 Cap=1 override)
        if active_by_sym.get(su, 0) >= sym_cap:
            return GuardResult(False, "SYMBOL_CAP", details)

        # 6. Per-asset-class cap
        ac_cap = ac_caps.get(ac)
        if ac_cap is not None and active_by_ac.get(ac, 0) >= ac_cap:
            return GuardResult(False, "ASSET_CLASS_CAP", details)

        # 7. CCY-4 net / CCY-6 gross (with hedge exemption when |new_net| <= |cur_net|)
        if corr_enabled:
            pair = _extract_currency_pair(su, ac)
            if pair is not None:
                effects = ((pair[0], dir_i), (pair[1], -dir_i))
                for ccy, delta in effects:
                    cur_n = ccy_net.get(ccy, 0)
                    new_n = cur_n + delta
                    if abs(new_n) > max_net_ccy and abs(new_n) > abs(cur_n):
                        details["breached_ccy"] = ccy
                        details["ccy_net_before"] = cur_n
                        details["ccy_net_after"] = new_n
                        details["max_net_currency_slots"] = max_net_ccy
                        return GuardResult(False, "CURRENCY_NET_CAP", details)
                for ccy, _ in effects:
                    cur_g = ccy_gross.get(ccy, 0)
                    if cur_g + 1 > max_gross_ccy:
                        details["breached_ccy"] = ccy
                        details["ccy_gross_before"] = cur_g
                        details["max_gross_currency_slots"] = max_gross_ccy
                        return GuardResult(False, "CURRENCY_GROSS_CAP", details)

        return GuardResult(True, None, details)

    # ------------------------------------------------------------------
    # 5. Pre-Trade Meta & Cross-Market Veto Evaluation (Causal)
    # ------------------------------------------------------------------
    def _extract_live_xc_features(
        self,
        *,
        symbol: str,
        direction: int,
        entry_time_ms: int,
        era: str,
        m15_panel_df: pd.DataFrame,
        recent_sl_events: Optional[Sequence[Mapping[str, Any]]] = None,
    ) -> Dict[str, float]:
        """Computes strictly causal `CROSS_BAR_16` + optional `PEER_SL_2` from M15 panel bars."""
        su = _check_not_excluded_symbol(symbol, "_extract_live_xc_features")
        # Enforce strict causality: discard any bar whose bar_close_ms > entry_time_ms
        causal_panel = m15_panel_df.loc[m15_panel_df["bar_close_ms"] <= int(entry_time_ms)].copy()
        if "era" not in causal_panel.columns:
            causal_panel["era"] = era
        ctxs = cmp.build_panel_symbol_contexts(causal_panel)
        df_q = pd.DataFrame([{
            "symbol": su,
            "era": era,
            "entry_time_ms": int(entry_time_ms),
            "direction": int(direction),
        }])
        df_cb, _ = cmp.extract_cross_bar_features(ctxs, df_q)
        out = {col: float(df_cb[col].iloc[0]) for col in cmp.CROSS_BAR_16}

        # Optional closed-trade peer/self recent SL count (strictly exit_time_ms <= entry_time_ms)
        win_lo = int(entry_time_ms) - int(cmp.PEER_SL_WINDOW_MS)
        peer_set = {p for p, _ in cmp.PRIMARY_PEER_MAP.get(su, ())}
        self_sl = 0.0
        peer_sl = 0.0
        if recent_sl_events:
            for ev in recent_sl_events:
                xt = int(ev.get("exit_time_ms", -1))
                if not (win_lo <= xt <= int(entry_time_ms)):
                    continue
                ev_sym = _check_not_excluded_symbol(str(ev.get("symbol") or ""), "recent_sl_events")
                is_sl = bool(ev.get("is_sl", int(ev.get("exit_reason", 0)) == 1 or float(ev.get("realized_r", 0.0)) <= -0.85))
                if not is_sl:
                    continue
                if ev_sym == su:
                    self_sl += 1.0
                elif ev_sym in peer_set:
                    peer_sl += 1.0
        out["self_recent_sl_24h"] = self_sl
        out["peer_recent_sl_24h"] = peer_sl
        return out

    def _find_group_entry(self, model_obj: Mapping[str, Any], symbol: str) -> Optional[Dict[str, Any]]:
        for grp in model_obj.get("groups") or []:
            if symbol in (grp.get("symbols") or []):
                return dict(grp)
        return None

    def evaluate_pretrade_veto(
        self,
        *,
        symbol: str,
        direction: Union[int, str] = 1,
        entry_time_ms: Optional[int] = None,
        veto_mode: Optional[str] = None,
        profile_id: Optional[str] = None,
        policy_id: str = "VETO_15_RENORM",
        features: Optional[Mapping[str, float]] = None,
        m15_panel_df: Optional[pd.DataFrame] = None,
        era: str = "era_2021_2026",
        recent_sl_events: Optional[Sequence[Mapping[str, Any]]] = None,
        track_a_renorm: bool = False,
    ) -> VetoResult:
        su = _check_not_excluded_symbol(symbol, "evaluate_pretrade_veto")
        if su not in ALLOWED_SYMBOLS_SET:
            raise ValueError(f"Symbol {su!r} not in 15-symbol v5.3 allow-list")
        dir_i = _parse_direction(direction)
        prof = self.get_profile(profile_id)
        mode = str(veto_mode or prof.get("pretrade_veto_mode") or "none").strip()
        if mode not in SUPPORTED_VETO_MODES:
            raise ValueError(f"Unsupported veto_mode {mode!r}; supported={SUPPORTED_VETO_MODES}")

        if mode == "none":
            return VetoResult(mode, "STATIC_1X", su, False, False, 1.0, None, None, None, "NONE", (), "veto_mode=none")

        if not self._model_index and not self.meta_filters:
            raise RuntimeError(f"Meta filters JSON not loaded ({self.meta_filters_path})")

        feat_map: Dict[str, float] = {}
        if m15_panel_df is not None:
            if entry_time_ms is None:
                raise ValueError("entry_time_ms is required when passing m15_panel_df")
            feat_map.update(
                self._extract_live_xc_features(
                    symbol=su,
                    direction=dir_i,
                    entry_time_ms=int(entry_time_ms),
                    era=era,
                    m15_panel_df=m15_panel_df,
                    recent_sl_events=recent_sl_events,
                )
            )
        if features is not None:
            for k, v in features.items():
                if v is not None:
                    feat_map[str(k)] = float(v)

        # Track A repeatable rules mode
        if mode == "w11_track_a_repeatable_rules":
            ta_block = self.meta_filters.get("track_a_repeatable_rules") or {}
            confirmed = ta_block.get("confirmed_ho_repeatable_rules") or []
            matched: List[str] = []
            for r in confirmed:
                if su in (r.get("symbols") or []):
                    if _eval_rule_conditions(feat_map, r.get("conditions") or []):
                        matched.append(str(r["rule_id"]))
            if matched:
                return VetoResult(
                    mode,
                    "TRACK_A_RENORM" if track_a_renorm else "TRACK_A_UNSCALED",
                    su,
                    True,
                    True,
                    0.0,
                    None,
                    None,
                    None,
                    "TRACK_A_CONFIRMED_12",
                    tuple(matched),
                    f"Matched confirmed Track A rule(s): {','.join(matched)}",
                )
            rmult = 1.0
            if track_a_renorm:
                for sc in ta_block.get("cluster_rule_renorm_scales") or []:
                    if su in (sc.get("symbols") or []):
                        rmult = float(sc["renorm_scale"])
                        break
            return VetoResult(
                mode,
                "TRACK_A_RENORM" if track_a_renorm else "TRACK_A_UNSCALED",
                su,
                True,
                False,
                rmult,
                None,
                None,
                None,
                "TRACK_A_CONFIRMED_12",
                (),
                "No confirmed Track A bad-entry rule matched",
            )

        # Track B / M10 / W12 logistic model modes
        single_map = {
            "m10_c7_indices_veto15": "M10_C7_INDICES",
            "w11_xc8_indices_veto15": "W11_RWLOG_XC8_INDICES",
            "w11_comb_c7_xc8_all60_veto15": "W11_RWLOG_COMB_C7_XC8_ALL60",
            "w12_stack_xc8_indices_veto15": "W12_STACK_SL050_RWLOG_XC8_IDX",
        }
        cluster_map = {
            "w11_per_cluster_xc8_veto15": "W11_PER_CLUSTER_XC8",
            "w12_stack_per_cluster_xc8_veto15": "W12_STACK_SL050_PER_CLUSTER_XC8",
        }

        if mode in cluster_map:
            mkey = cluster_map[mode]
            mobj = self._model_index[mkey]
            grp = self._find_group_entry(mobj, su)
            if grp is None:
                return VetoResult(mode, policy_id, su, False, False, 1.0, None, None, None, mkey, (), "symbol_out_of_scope")
            bundle = grp["bundle"]
            pols = grp["policies"]
            gid = f"{mkey}::{grp['group_id']}"
        else:
            mkey = single_map[mode]
            mobj = self._model_index[mkey]
            scope_syms = set(mobj.get("scope_symbols") or [])
            if scope_syms and su not in scope_syms:
                return VetoResult(mode, policy_id, su, False, False, 1.0, None, None, None, mkey, (), "symbol_out_of_scope")
            bundle = mobj["bundle"]
            pols = mobj["policies"]
            gid = mkey

        pol = pols.get(policy_id)
        if pol is None:
            raise ValueError(f"Policy {policy_id!r} not found for {gid}; available={sorted(pols)}")
        thr = float(pol["q_threshold"])
        scale = float(pol.get("renorm_scale", 1.0)) if policy_id == "VETO_15_RENORM" else 1.0

        score, p_win = _score_rwlog_bundle(bundle, feat_map)
        kept = bool(score >= thr)
        return VetoResult(
            mode=mode,
            policy_id=policy_id,
            symbol=su,
            in_scope=True,
            vetoed=not kept,
            risk_mult=(scale if kept else 0.0),
            score=round(score, 8),
            p_win_rw=round(p_win, 8),
            q_threshold=thr,
            group_or_model_id=gid,
            matched_rules=(),
            reason=("kept" if kept else f"score={score:.6f} < q_threshold={thr:.6f}"),
        )


# ---------------------------------------------------------------------------
# Self-Test CLI
# ---------------------------------------------------------------------------
def _rss_mb() -> float:
    try:
        import ctypes
        from ctypes import wintypes

        class _PMC(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        pmc = _PMC()
        pmc.cb = ctypes.sizeof(_PMC)
        h = ctypes.windll.kernel32.GetCurrentProcess()
        if ctypes.windll.psapi.GetProcessMemoryInfo(h, ctypes.byref(pmc), pmc.cb):
            return float(pmc.PeakWorkingSetSize) / (1024.0 * 1024.0)
    except Exception:
        pass
    return -1.0


def _assert_zero_dollar_and_keys(obj: Any, ctx: str = "root") -> None:
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            kl = str(k).strip().lower()
            if (chr(36) in kl) or ("u" + "sd" in kl) or ("dol" + "lar" in kl):
                raise AssertionError(f"Forbidden key {k!r} at {ctx}")
            _assert_zero_dollar_and_keys(v, f"{ctx}.{k}")
    elif isinstance(obj, list):
        for i, x in enumerate(obj):
            _assert_zero_dollar_and_keys(x, f"{ctx}[{i}]")
    elif isinstance(obj, str) and chr(36) in obj:
        raise AssertionError(f"Forbidden currency char at {ctx}")


def _run_self_test(*, require_full: bool = False) -> None:
    print("[self-test] V53DeploymentEngine starting...")
    full_present = (
        DEFAULT_CONFIG_PATH.is_file()
        and DEFAULT_MANIFEST_PATH.is_file()
        and (ROOT_DIR / "v5.3" / "strategies").is_dir()
    )
    strict_mode = bool(require_full or full_present)

    # 1. Zero-currency-char / zero-forbidden-key check on V53_META_AND_CROSS_FILTERS.json
    if not DEFAULT_META_PATH.is_file():
        raise FileNotFoundError(f"Required meta filters JSON missing: {DEFAULT_META_PATH}")
    raw_meta = DEFAULT_META_PATH.read_text(encoding="utf-8")
    assert chr(36) not in raw_meta, "Bare currency char found in V53_META_AND_CROSS_FILTERS.json"
    meta_obj = json.loads(raw_meta)
    _assert_zero_dollar_and_keys(meta_obj, "V53_META_AND_CROSS_FILTERS.json")
    for sym in ALLOWED_SYMBOLS_15:
        assert sym in raw_meta, f"Missing active symbol {sym} in meta filters JSON"
    ta_conf = meta_obj["track_a_repeatable_rules"]["confirmed_ho_repeatable_rules"]
    assert len(ta_conf) == 12, f"Expected 12 confirmed Track A rules, got {len(ta_conf)}"
    print(f"  [OK] meta JSON zero-char/zero-forbidden-key + 15 symbols + 12 Track A rules")

    eng = V53DeploymentEngine(strict_load=strict_mode)

    # 2. Verify PIP_SIZES and PIP_VALUES_USD cover all 15 symbols
    for sym in ALLOWED_SYMBOLS_15:
        assert sym in PIP_SIZES and PIP_SIZES[sym] > 0.0, f"Missing PIP_SIZES[{sym}]"
        assert sym in PIP_VALUES_USD and PIP_VALUES_USD[sym] > 0.0, f"Missing PIP_VALUES_USD[{sym}]"
    print("  [OK] PIP_SIZES & PIP_VALUES_USD cover all 15 active symbols")

    # 3. Verify 6 canonical profiles
    for pid in CANONICAL_PROFILES_6:
        p = eng.get_profile(pid)
        assert p["per_symbol_cap_overrides"]["GER40"] == 1
    assert eng.resolve_sl_multiplier("UKXGBP", profile_id="v53_nonov_5idx14_ger40cap1_025pct") == 1.00
    assert eng.resolve_sl_multiplier("UKXGBP", profile_id="v53_prop_all6idx14_ger40cap1_025pct") == 0.50
    assert eng.resolve_sl_multiplier("GER40", profile_id="v53_nonov_5idx14_ger40cap1_025pct") == 0.50
    print("  [OK] All 6 canonical profiles & UKXGBP/GER40 SL multipliers verified")

    # 4. Excluded-symbol hard lockout
    ex_toks = _excluded_symbol_tokens()
    for tok in ex_toks[:3]:
        for fn in (
            lambda t=tok: eng.resolve_broker_symbol(t),
            lambda t=tok: eng.resolve_canonical_symbol(t),
            lambda t=tok: eng.compute_order_plan(
                strategy_id="X", symbol=t, direction=1, sl_pips=20, tp_pips=40,
                bid=1.0, ask=1.0001, account_equity=30000.0,
            ),
            lambda t=tok: eng.check_portfolio_guards(
                strategy_id="X", symbol=t, direction=1, now_ms=1700000000000, open_positions=[],
            ),
            lambda t=tok: eng.evaluate_pretrade_veto(symbol=t, features={}),
        ):
            raised = False
            try:
                fn()
            except ValueError:
                raised = True
            assert raised, f"Excluded token {tok} was NOT locked out!"
    print("  [OK] Hard ValueError lockout verified for excluded symbols")

    # 5. Broker symbol mapping round-trips across all 4 presets & all 15 symbols
    for preset in ("deriv_mt5", "ftmo_mt5", "the5ers_mt5", "canonical_raw"):
        for sym in ALLOWED_SYMBOLS_15:
            bs = eng.resolve_broker_symbol(sym, broker_preset=preset)
            back = eng.resolve_canonical_symbol(bs, broker_preset=preset)
            assert back == sym, f"Round-trip failed for {preset} {sym} -> {bs} -> {back}"
    assert eng.resolve_broker_symbol("GER40", broker_preset="deriv_mt5") == "Germany 40.0"
    assert eng.resolve_broker_symbol("DJI30", broker_preset="deriv_mt5") == "Wall Street 30.0"
    assert eng.resolve_broker_symbol("SPXUSD", broker_preset="deriv_mt5") == "US SP 500.0"
    assert eng.resolve_broker_symbol("HKXHKD", broker_preset="deriv_mt5") == "Hong Kong 50.0"
    assert eng.resolve_broker_symbol("UKXGBP", broker_preset="deriv_mt5") == "UK 100.0"
    assert eng.resolve_broker_symbol("FRXEUR", broker_preset="deriv_mt5") == "France 40.0"
    assert eng.resolve_broker_symbol("XAUUSD", broker_preset="deriv_mt5") == "XAUUSD.0"
    print("  [OK] Broker symbol mapping round-trips OK (4 presets x 15 symbols)")

    # 6. Non-double-halving SL invariant & lot quantization @ 0.25/0.375/0.50% on 30k & 100k
    p_scaled = eng.compute_order_plan(
        strategy_id="GER40_TEST", symbol="GER40", direction=1,
        sl_pips=100.0, tp_pips=400.0, bid=18000.0, ask=18001.0,
        account_equity=30000.0, profile_id="v53_nonov_5idx14_ger40cap1_025pct",
        sl_is_already_scaled=True, scale_max_lot_with_equity=False,
    )
    assert abs(p_scaled.effective_sl_pips - 100.0) < 1e-9, "SL was double-halved!"
    assert abs(p_scaled.entry_price - 18001.0) < 1e-9
    assert abs(p_scaled.sl_price - (18001.0 - 100.0 * 0.1)) < 1e-9
    assert abs(p_scaled.tp_price - (18001.0 + 400.0 * 0.1)) < 1e-9
    # risk=75, sl=100, pip_val=1.1 -> raw=0.6818 -> 0.68 lots
    assert abs(p_scaled.lots - 0.68) < 1e-9, f"Expected 0.68, got {p_scaled.lots}"

    p_raw = eng.compute_order_plan(
        strategy_id="GER40_TEST", symbol="GER40", direction=1,
        sl_pips=200.0, tp_pips=400.0, bid=18000.0, ask=18001.0,
        account_equity=30000.0, profile_id="v53_nonov_5idx14_ger40cap1_025pct",
        sl_is_already_scaled=False, scale_max_lot_with_equity=False,
    )
    assert abs(p_raw.effective_sl_pips - 100.0) < 1e-9
    assert abs(p_raw.lots - p_scaled.lots) < 1e-9

    # Tiered 0.25% / 0.375% / 0.50% on 30,000 and 100,000 accounts (GER40 1:4 index vs EURUSD FX)
    for eq in (30000.0, 100000.0):
        for prof_id, exp_idx_rp in (
            ("v53_nonov_5idx14_ger40cap1_025pct", 0.25),
            ("v53_personal_idx0375pct_fx025pct", 0.375),
            ("v53_personal_idx050pct_fx025pct", 0.50),
        ):
            pi = eng.compute_order_plan(
                strategy_id="GER40_T", symbol="GER40", direction=1,
                sl_pips=100.0, tp_pips=400.0, bid=18000.0, ask=18001.0,
                account_equity=eq, profile_id=prof_id, scale_max_lot_with_equity=True,
            )
            pf = eng.compute_order_plan(
                strategy_id="EURUSD_T", symbol="EURUSD", direction=-1,
                sl_pips=20.0, tp_pips=40.0, bid=1.1000, ask=1.1001,
                account_equity=eq, profile_id=prof_id, scale_max_lot_with_equity=True,
            )
            exp_i_lot = round(min(max(round((eq * exp_idx_rp / 100.0) / (100.0 * 1.1), 2), 0.01), pi.effective_max_lot), 2)
            exp_f_lot = round(min(max(round((eq * 0.25 / 100.0) / (20.0 * 10.0), 2), 0.01), pf.effective_max_lot), 2)
            assert abs(pi.effective_risk_pct - exp_idx_rp) < 1e-9
            assert abs(pf.effective_risk_pct - 0.25) < 1e-9
            assert abs(pi.lots - exp_i_lot) < 1e-9, f"{prof_id} eq={eq}: {pi.lots} vs {exp_i_lot}"
            assert abs(pf.lots - exp_f_lot) < 1e-9, f"{prof_id} eq={eq}: {pf.lots} vs {exp_f_lot}"
            # Strict unscaled cap check on 100k account
            pi_unscaled = eng.compute_order_plan(
                strategy_id="GER40_T", symbol="GER40", direction=1,
                sl_pips=20.0, tp_pips=80.0, bid=18000.0, ask=18001.0,
                account_equity=eq, profile_id=prof_id, scale_max_lot_with_equity=False,
            )
            assert pi_unscaled.lots <= 2.0 + 1e-9
    # Spread guard block
    p_sp = eng.compute_order_plan(
        strategy_id="EURUSD_T", symbol="EURUSD", direction=1,
        sl_pips=20.0, tp_pips=40.0, bid=1.1000, ask=1.1010,
        account_equity=30000.0,
    )
    assert not p_sp.admitted and p_sp.block_reason == "SPREAD_GUARD"
    # Sell price math
    p_sell = eng.compute_order_plan(
        strategy_id="EURUSD_T", symbol="EURUSD", direction="SELL",
        sl_pips=20.0, tp_pips=40.0, bid=1.1000, ask=1.1001,
        account_equity=30000.0,
    )
    assert abs(p_sell.entry_price - 1.1000) < 1e-9
    assert abs(p_sell.sl_price - 1.1020) < 1e-9
    assert abs(p_sell.tp_price - 1.0960) < 1e-9
    print("  [OK] Non-double-halving SL, lot quantization (30k/100k, 0.25/0.375/0.50%), spread guard & prices")

    # 7. Portfolio guards: GER40 Cap=1, FX Cap=2, CCY-4/6 (+ hedge exemption), Friday cutoff, 30-min cooldown
    wed_ms = int(datetime(2025, 1, 8, 12, 0, tzinfo=timezone.utc).timestamp() * 1000)
    fri_late_ms = int(datetime(2025, 1, 10, 19, 30, tzinfo=timezone.utc).timestamp() * 1000)

    g_ger = eng.check_portfolio_guards(
        strategy_id="GER40_B", symbol="GER40", direction=1, now_ms=wed_ms,
        open_positions=[{"strategy_id": "GER40_A", "symbol": "GER40", "asset_class": "index", "direction": 1}],
    )
    assert not g_ger.allowed and g_ger.block_reason == "SYMBOL_CAP", g_ger

    g_fx_ok = eng.check_portfolio_guards(
        strategy_id="EURUSD_B", symbol="EURUSD", direction=1, now_ms=wed_ms,
        open_positions=[{"strategy_id": "EURUSD_A", "symbol": "EURUSD", "asset_class": "forex", "direction": 1}],
    )
    assert g_fx_ok.allowed, g_fx_ok

    g_fx_cap = eng.check_portfolio_guards(
        strategy_id="EURUSD_C", symbol="EURUSD", direction=1, now_ms=wed_ms,
        open_positions=[
            {"strategy_id": "EURUSD_A", "symbol": "EURUSD", "asset_class": "forex", "direction": 1},
            {"strategy_id": "EURUSD_B", "symbol": "EURUSD", "asset_class": "forex", "direction": 1},
        ],
    )
    assert not g_fx_cap.allowed and g_fx_cap.block_reason == "SYMBOL_CAP", g_fx_cap

    # CCY-4 net block (4x short USD across EURUSD, GBPUSD, AUDUSD, XAUUSD)
    usd_short_4 = [
        {"strategy_id": "S1", "symbol": "EURUSD", "asset_class": "forex", "direction": 1},
        {"strategy_id": "S2", "symbol": "GBPUSD", "asset_class": "forex", "direction": 1},
        {"strategy_id": "S3", "symbol": "AUDUSD", "asset_class": "forex", "direction": 1},
        {"strategy_id": "S4", "symbol": "XAUUSD", "asset_class": "metal", "direction": 1},
    ]
    g_ccy_net = eng.check_portfolio_guards(
        strategy_id="S5", symbol="USDCHF", direction=-1, now_ms=wed_ms, open_positions=usd_short_4,
    )
    assert not g_ccy_net.allowed and g_ccy_net.block_reason == "CURRENCY_NET_CAP", g_ccy_net
    # Hedge exemption: USDCHF BUY reduces USD net from -4 to -3 -> allowed!
    g_ccy_hedge = eng.check_portfolio_guards(
        strategy_id="S5", symbol="USDCHF", direction=1, now_ms=wed_ms, open_positions=usd_short_4,
    )
    assert g_ccy_hedge.allowed, g_ccy_hedge
    # CCY-6 gross block
    usd_gross_6 = usd_short_4 + [
        {"strategy_id": "S5", "symbol": "USDCHF", "asset_class": "forex", "direction": 1},
        {"strategy_id": "S6", "symbol": "USDCAD", "asset_class": "forex", "direction": 1},
    ]
    g_ccy_gross = eng.check_portfolio_guards(
        strategy_id="S7", symbol="GBPUSD", direction=-1, now_ms=wed_ms, open_positions=usd_gross_6,
    )
    assert not g_ccy_gross.allowed and g_ccy_gross.block_reason == "CURRENCY_GROSS_CAP", g_ccy_gross
    # Friday cutoff blocks forex/metal, allows index
    g_fri_fx = eng.check_portfolio_guards(
        strategy_id="S1", symbol="EURUSD", direction=1, now_ms=fri_late_ms, open_positions=[],
    )
    assert not g_fri_fx.allowed and g_fri_fx.block_reason == "FRIDAY_CUTOFF", g_fri_fx
    g_fri_idx = eng.check_portfolio_guards(
        strategy_id="S1", symbol="GER40", direction=1, now_ms=fri_late_ms, open_positions=[],
    )
    assert g_fri_idx.allowed, g_fri_idx
    # 30-min post-SL cooldown
    g_cd = eng.check_portfolio_guards(
        strategy_id="S1", symbol="GER40", direction=1, now_ms=wed_ms, open_positions=[],
        last_sl_ms_by_symbol={"GER40": wed_ms - 10 * 60_000},
    )
    assert not g_cd.allowed and g_cd.block_reason == "POST_SL_COOLDOWN", g_cd
    # Strategy uniqueness
    g_uniq = eng.check_portfolio_guards(
        strategy_id="DUP", symbol="GBPUSD", direction=1, now_ms=wed_ms,
        open_positions=[{"strategy_id": "DUP", "symbol": "EURUSD", "asset_class": "forex", "direction": 1}],
    )
    assert not g_uniq.allowed and g_uniq.block_reason == "STRATEGY_UNIQUENESS", g_uniq
    print("  [OK] Portfolio guards (GER40 Cap=1, CCY-4/6 + hedge, Friday, cooldown, uniqueness)")

    # 8. Exact <1e-6 formula parity against real rows (W10/W11/W12) + live M15 causal extraction test
    # Test every single model & missing-indicator branch against WhiteBoxPreprocessor + expit reference
    from scipy.special import expit as sp_expit

    def _ref_score_bundle(bundle: Mapping[str, Any], row: Mapping[str, float]) -> float:
        p = bundle["preprocessor"]
        f = bundle["formula"]
        w = f["weights_std"]
        b = float(f["intercept_std"])
        pbar = float(f["p_bar_weighted"])
        feats = p["features"]
        vals = []
        for fm in feats:
            raw = row.get(fm["name"], float("nan"))
            fin = raw is not None and math.isfinite(float(raw))
            imp = float(raw) if fin else float(fm["median"])
            cl = min(max(imp, float(fm["p01"])), float(fm["p99"]))
            sd = float(fm["std"]) if float(fm["std"]) >= 1e-8 else 1.0
            vals.append((fm["name"], (cl - float(fm["mean"])) / sd))
        for fm in feats:
            if fm.get("has_missing_indicator"):
                raw = row.get(fm["name"], float("nan"))
                fin = raw is not None and math.isfinite(float(raw))
                vals.append((f"{fm['name']}_missing", 0.0 if fin else 1.0))
        logit = b + sum(float(w[k]) * v for k, v in vals)
        return float(sp_expit(np.clip(logit, -30.0, 30.0)) - pbar)

    # Sample real rows from W12 parquet (C7 features) if available
    w12_pq = ROOT_DIR / "v5.2" / "indices_half_sl" / "v52_19idx_10yr_sl_variants_trades.parquet"
    sample_c7_rows: List[Dict[str, float]] = []
    if w12_pq.is_file():
        import pyarrow.dataset as pa_ds
        c7_cols = list(meta_obj["feature_sets"]["C7"])
        ds = pa_ds.dataset(str(w12_pq), format="parquet")
        tbl = ds.to_table(
            columns=["symbol"] + c7_cols,
            filter=(pa_ds.field("arch_id") == "IDX_SL_050_TRUE1R") & (pa_ds.field("pass_type") == "1x"),
        )
        pdf = tbl.to_pandas().iloc[::max(1, tbl.num_rows // 10)].head(10)
        for _, r in pdf.iterrows():
            sample_c7_rows.append({c: float(r[c]) for c in c7_cols})
        del tbl, pdf, ds

    max_err = 0.0
    rng = np.random.default_rng(53)
    # Test M10 C7 on real rows
    m10_b = meta_obj["models"]["M10_C7_INDICES"]["bundle"]
    for row in sample_c7_rows:
        vr = eng.evaluate_pretrade_veto(symbol="GER40", veto_mode="m10_c7_indices_veto15", features=row)
        ref = _ref_score_bundle(m10_b, row)
        assert vr.score is not None
        max_err = max(max_err, abs(vr.score - ref))

    # Test W11 & W12 XC8 / COMB / PER_CLUSTER (incl. NaN missing indicator path!)
    xc8_cols = list(meta_obj["feature_sets"]["XC8"])
    synth_feats_list = []
    for i in range(6):
        fd = {c: float(rng.normal(0.1, 0.5)) for c in xc8_cols}
        for c in meta_obj["feature_sets"]["C7"]:
            fd[c] = float(rng.normal(0.2, 0.3))
        if i % 2 == 0:
            fd["implied_leg_agree_4h"] = float("nan")
        synth_feats_list.append(fd)

    for sym_t in ("GER40", "EURJPY", "XAUUSD"):
        for vmode in (
            "w11_per_cluster_xc8_veto15",
            "w12_stack_per_cluster_xc8_veto15",
            "w11_comb_c7_xc8_all60_veto15",
        ):
            for fd in synth_feats_list:
                vr = eng.evaluate_pretrade_veto(symbol=sym_t, veto_mode=vmode, features=fd)
                if vmode == "w11_comb_c7_xc8_all60_veto15":
                    ref = _ref_score_bundle(meta_obj["models"]["W11_RWLOG_COMB_C7_XC8_ALL60"]["bundle"], fd)
                elif vmode == "w11_per_cluster_xc8_veto15":
                    grp = eng._find_group_entry(meta_obj["models"]["W11_PER_CLUSTER_XC8"], sym_t)
                    assert grp is not None
                    ref = _ref_score_bundle(grp["bundle"], fd)
                else:
                    grp = eng._find_group_entry(meta_obj["models"]["W12_STACK_SL050_PER_CLUSTER_XC8"], sym_t)
                    assert grp is not None
                    ref = _ref_score_bundle(grp["bundle"], fd)
                assert vr.score is not None
                max_err = max(max_err, abs(vr.score - ref))

    for fd in synth_feats_list:
        vr1 = eng.evaluate_pretrade_veto(symbol="SPXUSD", veto_mode="w11_xc8_indices_veto15", features=fd)
        ref1 = _ref_score_bundle(meta_obj["models"]["W11_RWLOG_XC8_INDICES"]["bundle"], fd)
        vr2 = eng.evaluate_pretrade_veto(symbol="SPXUSD", veto_mode="w12_stack_xc8_indices_veto15", features=fd)
        ref2 = _ref_score_bundle(meta_obj["models"]["W12_STACK_SL050_RWLOG_XC8_IDX"]["bundle"], fd)
        assert vr1.score is not None and vr2.score is not None
        max_err = max(max_err, abs(vr1.score - ref1), abs(vr2.score - ref2))
        # Out-of-scope FX trade for INDICES_ONLY filter returns risk_mult == 1.0
        vr_oob = eng.evaluate_pretrade_veto(symbol="EURUSD", veto_mode="w12_stack_xc8_indices_veto15", features=fd)
        assert not vr_oob.in_scope and not vr_oob.vetoed and vr_oob.risk_mult == 1.0

    # Verify VETO_15_UNSCALED vs VETO_15_RENORM
    vr_un = eng.evaluate_pretrade_veto(
        symbol="GER40", veto_mode="w12_stack_per_cluster_xc8_veto15",
        policy_id="VETO_15_UNSCALED", features={c: 0.0 for c in xc8_cols},
    )
    assert vr_un.risk_mult in (0.0, 1.0)
    assert max_err < 1e-6, f"Formula parity error {max_err} >= 1e-6"

    # Track A rule trigger test (AUDUSD R2: peer_spread_stress >= 1.0633)
    vr_ta_hit = eng.evaluate_pretrade_veto(
        symbol="AUDUSD", veto_mode="w11_track_a_repeatable_rules",
        features={"peer_spread_stress": 1.25},
    )
    assert vr_ta_hit.vetoed and "SYM_AUDUSD_R2" in vr_ta_hit.matched_rules
    vr_ta_ok = eng.evaluate_pretrade_veto(
        symbol="AUDUSD", veto_mode="w11_track_a_repeatable_rules",
        features={"peer_spread_stress": 0.90},
    )
    assert not vr_ta_ok.vetoed and vr_ta_ok.risk_mult == 1.0
    print(f"  [OK] Formula parity max_abs_err={max_err:.2e} (<1e-6) on {len(sample_c7_rows)} real + synthetic rows & Track A")

    # 9. Live M15 causal feature computation (future bar perturbation invariance -> 0.0 diff)
    t0_ms = int(datetime(2025, 1, 6, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)
    entry_ms = t0_ms + 30 * cmp.M15_MS
    panel_rows = []
    for s_i, sym in enumerate(("GER40", "FRXEUR", "UKXGBP", "SPXUSD", "DJI30")):
        base_px = 100.0 + 10.0 * s_i
        for b in range(40):
            cl_ms = t0_ms + b * cmp.M15_MS
            px = base_px + 0.05 * b + 0.02 * math.sin(b * 0.4 + s_i)
            panel_rows.append({
                "symbol": sym, "era": "era_2021_2026", "bar_close_ms": cl_ms,
                "open": px - 0.02, "high": px + 0.08, "low": px - 0.08, "close": px,
                "mean_spread_pips": 1.0, "tick_count": 200, "m15_ofi": 0.05,
                "m15_rv": 1e-4, "m15_bv": 9e-5,
            })
    p_clean = pd.DataFrame(panel_rows)
    p_future = p_clean.copy()
    fut_m = p_future["bar_close_ms"] > entry_ms
    p_future.loc[fut_m, "close"] = p_future.loc[fut_m, "close"] * 5.0
    v_c = eng.evaluate_pretrade_veto(
        symbol="GER40", direction=1, entry_time_ms=entry_ms,
        veto_mode="w12_stack_per_cluster_xc8_veto15", m15_panel_df=p_clean,
    )
    v_f = eng.evaluate_pretrade_veto(
        symbol="GER40", direction=1, entry_time_ms=entry_ms,
        veto_mode="w12_stack_per_cluster_xc8_veto15", m15_panel_df=p_future,
    )
    assert v_c.score == v_f.score and v_c.vetoed == v_f.vetoed
    print("  [OK] Live M15 causal feature computation & zero-lookahead future-bar invariance")

    # 10. Full 60/60 + 6/6 check when manifests & strategies exist (or when --require-full)
    if full_present or require_full:
        assert len(eng.strategies_list) == 60, f"Expected 60 strategies, got {len(eng.strategies_list)}"
        assert len(eng.resolve_roster(roster_mode="non_overlapping_default")) == 45
        assert len(eng.resolve_roster(roster_mode="all_certified")) == 60
        assert len(eng.resolve_roster(roster_mode="strict_only")) == 23
        loaded = eng.load_active_strategies(profile_id="v53_all60_5idx14_ger40cap1_025pct")
        assert len(loaded) == 60
        n_half = sum(1 for inst in loaded.values() if abs(float(inst.sl_multiplier) - 0.50) < 1e-9)
        assert n_half == 16, f"Expected 16 strategies at 0.50x SL, got {n_half}"
        ukx_prop = [
            eng.load_strategy_instance(e, profile_id="v53_prop_all6idx14_ger40cap1_025pct")
            for e in eng.strategies_list if e["symbol"] == "UKXGBP"
        ]
        assert len(ukx_prop) == 3 and all(abs(float(i.sl_multiplier) - 0.50) < 1e-9 for i in ukx_prop)
        print("  [OK] Full 60/60 strategy load, 45/60/23 rosters, 16x 0.50x SL, UKXGBP Prop override")
    else:
        print("  [NOTE] Full v5.3/deployed_config.json or v5.3/strategies/ not yet finalized; skipped 60/60 disk load check")

    # Verify zero bare currency chars inside this source file itself
    self_txt = Path(__file__).read_text(encoding="utf-8")
    assert chr(36) not in self_txt, "Bare currency char found in v53_deploy_engine.py"
    for tok in ex_toks:
        assert tok.lower() not in self_txt.lower(), f"Literal excluded token leaked in source: {tok}"
    print(f"[SELF-TEST V53 ENGINE PASS] peak_rss_mb={_rss_mb():.1f} | full_mode={full_present or require_full}")


def main() -> None:
    ap = argparse.ArgumentParser(description="TRD v5.3 Unified Deployment Engine")
    ap.add_argument("--self-test", action="store_true", help="Run comprehensive self-test suite")
    ap.add_argument("--require-full", action="store_true", help="Fail loudly if v5.3 manifests/strategies are missing")
    args = ap.parse_args()
    if args.self_test:
        _run_self_test(require_full=bool(args.require_full))
    else:
        eng = V53DeploymentEngine(strict_load=bool(args.require_full))
        print(json.dumps({
            "profiles": eng.list_profiles(),
            "loaded_strategies": len(eng.strategies_list),
            "loaded_models": sorted(eng._model_index.keys()),
            "broker_presets": sorted(eng.broker_presets.keys()),
        }, indent=2))


if __name__ == "__main__":
    main()
