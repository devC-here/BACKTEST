#!/usr/bin/env python3
"""
================================================================================
  TRD v5.0.11 PORTABLE DEPLOYED FLEET BACKTEST CLI
================================================================================
Self-contained CLI entrypoint reproducing the deployed v5.0.11 30-strategy
causal FX portfolio across 8 active pairs (USDJPY permanently excluded).

Supports:
  - Standalone execution from inside `deployed_v5_backtest/` or from repo root.
  - Multi-source authentic data loading (`files`, `azure-bridge`, `local-mt5`).
  - Single-mode execution (`deployed`, `v509-binary`, `v502-shield`, `v500-raw`)
    and 4-mode Institutional Ablation (`--ablation`).
  - Rapid parameter sensitivity sweeps via repeatable `--override key=value`
    and custom `--config` JSON files.
  - Strict AGENTS.md Rules 4, 7, 8 compliance: all 30 strategies represented,
    mandatory Top 15 Strategy Group reporting, and pure Pips & R-Multiples
    (zero dollar columns or `$` labels in console scorecards, CSVs, and Excel).
================================================================================
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import re
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


PKG_ROOT: Path = Path(__file__).resolve().parent
_pkg_str = str(PKG_ROOT)
if not sys.path or sys.path[0] != _pkg_str:
    if _pkg_str in sys.path:
        sys.path.remove(_pkg_str)
    sys.path.insert(0, _pkg_str)


def _import_engine_components() -> Tuple[Any, Any, Any, Any, Any]:
    """Imports data loader and portfolio simulator strictly from local package root."""
    if __package__ and __package__.startswith("deployed_v5_backtest"):
        from deployed_v5_backtest.engine.data_loader import load_market_data
        from deployed_v5_backtest.engine.portfolio_simulator import (
            BacktestResult,
            DeployedFleetBacktester,
            SimulationConfig,
            run_ablation,
        )
    else:
        from engine.data_loader import load_market_data
        from engine.portfolio_simulator import (
            BacktestResult,
            DeployedFleetBacktester,
            SimulationConfig,
            run_ablation,
        )
    return load_market_data, BacktestResult, DeployedFleetBacktester, SimulationConfig, run_ablation


ABLATION_MODES: Tuple[str, ...] = ("deployed", "v509-binary", "v502-shield", "v500-raw")
PLACEMENT_MODES: Tuple[str, ...] = (
    "single",
    "confirm_stop_25",
    "pullback_limit_25",
    "partial_tp_100",
)
GROUP_ORDER: Tuple[Tuple[str, str], ...] = (
    ("all_30", "All 30 Strategies"),
    ("top_15_realized", "Top 15 Realized Group"),
    ("top_15_conviction", "Top 15 Conviction Group"),
    ("non_overlapping_18", "Non-Overlapping 18"),
    ("diversified_8", "Diversified 8"),
)
DEFAULT_8_SYMBOLS: Tuple[str, ...] = (
    "AUDJPY",
    "AUDUSD",
    "EURJPY",
    "EURUSD",
    "GBPJPY",
    "GBPUSD",
    "USDCAD",
    "USDCHF",
)

_INT_RE = re.compile(r"^[+-]?\d+$")
_FLOAT_RE = re.compile(r"^[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?$")


def _strip_dollar_tokens(text: Any) -> str:
    """Removes any accidental `$` tokens so outputs never violate Rule 7."""
    s = str(text)
    return s.replace("$", "") if "$" in s else s


def _is_forbidden_dollar_key(key: Any) -> bool:
    """Returns True if a column/key name carries dollar or USD labels."""
    kl = str(key).strip().lower()
    return ("$" in kl) or ("usd" in kl) or ("dollar" in kl)


def _sanitize_tabular_record(record: Mapping[str, Any]) -> Dict[str, Any]:
    """Drops USD/dollar fields and strips `$` characters from values."""
    clean: Dict[str, Any] = {}
    for k, v in record.items():
        if _is_forbidden_dollar_key(k):
            continue
        if isinstance(v, (Mapping, list, tuple)):
            clean[k] = _sanitize_json_obj(v)
        elif isinstance(v, str):
            clean[k] = _strip_dollar_tokens(v)
        elif isinstance(v, (np.integer,)):
            clean[k] = int(v)
        elif isinstance(v, (np.floating,)):
            fv = float(v)
            clean[k] = 99.99 if (math.isinf(fv) and fv > 0) else (fv if math.isfinite(fv) else 0.0)
        else:
            clean[k] = v
    return clean


def _sanitize_json_obj(obj: Any) -> Any:
    """Recursively converts numpy/dataclass objects into clean JSON-safe structures without `$`."""
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return _sanitize_json_obj(dataclasses.asdict(obj))
    if isinstance(obj, Mapping):
        out: Dict[str, Any] = {}
        for k, v in obj.items():
            if _is_forbidden_dollar_key(k):
                continue
            out[str(k)] = _sanitize_json_obj(v)
        return out
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json_obj(v) for v in obj]
    if isinstance(obj, str):
        return _strip_dollar_tokens(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        fv = float(obj)
        if math.isinf(fv) and fv > 0:
            return 99.99
        return round(fv, 6) if math.isfinite(fv) else 0.0
    if isinstance(obj, (pd.Timestamp,)):
        return obj.isoformat()
    if isinstance(obj, Path):
        return str(obj)
    return obj


def _get_field(obj: Any, *names: str, default: Any = None) -> Any:
    """Safely extracts the first available attribute or dict key."""
    if obj is None:
        return default
    for name in names:
        if isinstance(obj, Mapping):
            if name in obj and obj[name] is not None:
                return obj[name]
        elif hasattr(obj, name):
            val = getattr(obj, name)
            if val is not None:
                return val
    return default


def _as_float(val: Any, default: float = 0.0, inf_cap: Optional[float] = None) -> float:
    if val is None or isinstance(val, bool):
        return default
    try:
        num = float(val)
        if math.isinf(num) and num > 0 and inf_cap is not None:
            return inf_cap
        return num if math.isfinite(num) else default
    except (TypeError, ValueError):
        return default


def _as_int(val: Any, default: int = 0) -> int:
    if val is None or isinstance(val, bool):
        return default
    try:
        return int(float(val))
    except (TypeError, ValueError):
        return default


def _parse_override_value(raw_val: str) -> Any:
    """Parses typed CLI `--override key=value` scalars cleanly."""
    s = raw_val.strip()
    low = s.lower()
    if low in ("true", "yes", "on"):
        return True
    if low in ("false", "no", "off"):
        return False
    if low in ("none", "null"):
        return None
    if _INT_RE.match(s):
        return int(s)
    if _FLOAT_RE.match(s):
        return float(s)
    if (s.startswith("[") and s.endswith("]")) or (s.startswith("{") and s.endswith("}")):
        try:
            return json.loads(s)
        except Exception:
            pass
    return s


def parse_overrides(raw_overrides: Optional[Sequence[str]]) -> Dict[str, Any]:
    """Parses repeatable `--override key=value` CLI arguments into a flat/nested dict."""
    overrides: Dict[str, Any] = {}
    for item in raw_overrides or []:
        text = str(item or "").strip()
        if "=" not in text:
            raise ValueError(
                f"Invalid --override {item!r}: expected `key=value` format "
                "(e.g. `--override max_net_currency_slots=4`)."
            )
        raw_key, raw_val = text.split("=", 1)
        key = raw_key.strip()
        if not key:
            raise ValueError(f"Empty key in --override {item!r}.")
        val = _parse_override_value(raw_val)
        if "." in key:
            parts = [p.strip() for p in key.split(".") if p.strip()]
            cursor = overrides
            for part in parts[:-1]:
                if part not in cursor or not isinstance(cursor[part], dict):
                    cursor[part] = {}
                cursor = cursor[part]
            cursor[parts[-1]] = val
        else:
            overrides[key] = val
    return overrides


def parse_exclude_strategies(exclude_arg: Optional[str]) -> Tuple[str, ...]:
    """Parses comma-separated `--exclude-strategies` IDs into a deduplicated tuple."""
    if not exclude_arg or not str(exclude_arg).strip():
        return ()
    seen: set[str] = set()
    cleaned: List[str] = []
    for item in str(exclude_arg).split(","):
        sid = _strip_dollar_tokens(item.strip())
        if sid and sid not in seen:
            seen.add(sid)
            cleaned.append(sid)
    return tuple(cleaned)


def resolve_symbols(symbols_arg: Optional[str], config_path: Optional[str]) -> List[str]:
    """Resolves active symbols from CLI flag or config JSON, always excluding USDJPY."""
    if symbols_arg and str(symbols_arg).strip():
        raw_list = [s.strip().upper().split(".", 1)[0] for s in str(symbols_arg).split(",") if s.strip()]
    else:
        cfg_file = Path(config_path) if config_path else (PKG_ROOT / "deployed_config.json")
        raw_list = list(DEFAULT_8_SYMBOLS)
        if cfg_file.is_file():
            with open(cfg_file, "r", encoding="utf-8") as fh:
                cfg_data = json.load(fh)
            cfg_syms = cfg_data.get("symbols")
            if isinstance(cfg_syms, list) and cfg_syms:
                raw_list = [str(s).strip().upper().split(".", 1)[0] for s in cfg_syms if str(s).strip()]

    cleaned: List[str] = []
    seen = set()
    for sym in raw_list:
        if sym == "USDJPY":
            continue
        if sym and sym not in seen:
            cleaned.append(sym)
            seen.add(sym)

    if not cleaned:
        raise ValueError("No valid active FX symbols remain after USDJPY exclusion.")
    return cleaned


def _extract_group_metrics(result: Any) -> List[Tuple[str, str, Dict[str, Any]]]:
    """Collects Portfolio Overview groups with guaranteed All-30 & Top-15 rows."""
    groups_raw = _get_field(result, "groups", default={}) or {}
    summary_raw = _get_field(result, "summary", default={}) or {}

    alias_map = {
        "all_30": ("all_30", "all_certified_fleet", "all"),
        "top_15_realized": ("top_15_realized", "top15_realized"),
        "top_15_conviction": ("top_15_conviction", "top15_conviction"),
        "non_overlapping_18": ("non_overlapping_18", "non_overlapping_fleet"),
        "diversified_8": ("diversified_8", "diversified_one_per_symbol"),
    }

    extracted: List[Tuple[str, str, Dict[str, Any]]] = []
    seen_keys = set()
    for canonical_key, label in GROUP_ORDER:
        payload = None
        for alias in alias_map.get(canonical_key, (canonical_key,)):
            if isinstance(groups_raw, Mapping) and alias in groups_raw and isinstance(groups_raw[alias], Mapping):
                payload = dict(groups_raw[alias])
                break
        if payload is None and canonical_key == "all_30" and isinstance(summary_raw, Mapping):
            payload = dict(summary_raw)
        if payload is not None:
            extracted.append((canonical_key, label, payload))
            seen_keys.add(canonical_key)

    # Preserve any extra groups returned by simulator
    if isinstance(groups_raw, Mapping):
        for k, v in groups_raw.items():
            if k not in seen_keys and not any(k in aliases for aliases in alias_map.values()):
                if isinstance(v, Mapping):
                    extracted.append((str(k), str(k), dict(v)))
    return extracted


def _normalize_strategy_rows(result: Any) -> List[Dict[str, Any]]:
    """Normalizes all 30 strategy metric rows and sorts by Sharpe descending."""
    raw = _get_field(result, "per_strategy", default=[]) or []
    rows: List[Dict[str, Any]] = []
    if isinstance(raw, Mapping):
        for sid, val in raw.items():
            d = dict(val) if isinstance(val, Mapping) else {"strategy_id": sid}
            d.setdefault("strategy_id", sid)
            rows.append(d)
    elif isinstance(raw, Iterable):
        for item in raw:
            if dataclasses.is_dataclass(item) and not isinstance(item, type):
                rows.append(dataclasses.asdict(item))
            elif isinstance(item, Mapping):
                rows.append(dict(item))

    normalized: List[Dict[str, Any]] = []
    for r in rows:
        sym = str(_get_field(r, "symbol", default="")).upper().split(".", 1)[0]
        if sym == "USDJPY":
            continue
        trades_cnt = _as_int(_get_field(r, "trades", "trade_count", default=0))
        net_pips = _as_float(_get_field(r, "net_pips", "pnl_pips", default=0.0))
        gp_pips = _as_float(_get_field(r, "gross_profit_pips", "gross_gain_pips", default=0.0))
        gl_pips = _as_float(_get_field(r, "gross_loss_pips", default=0.0))
        exp_pips = _as_float(
            _get_field(r, "expectancy_pips", "exp_pips", default=(net_pips / trades_cnt if trades_cnt > 0 else 0.0))
        )
        pf = _as_float(_get_field(r, "profit_factor_pips", "profit_factor", "pf", default=0.0), inf_cap=99.99)
        max_dd_pips = _as_float(_get_field(r, "max_dd_pips", "max_drawdown_pips", default=0.0))
        total_r = _as_float(_get_field(r, "total_r", "net_r", default=0.0))
        exp_r = _as_float(
            _get_field(r, "expectancy_r", "exp_r", default=(total_r / trades_cnt if trades_cnt > 0 else 0.0))
        )
        win_rate = _as_float(_get_field(r, "win_rate_pct", "win_rate", "wr", default=0.0))
        sharpe = _as_float(_get_field(r, "sharpe", "sharpe_ratio", default=0.0))
        sortino = _as_float(_get_field(r, "sortino", "sortino_ratio", default=0.0), inf_cap=99.99)
        calmar = _as_float(_get_field(r, "calmar", "calmar_ratio", default=0.0), inf_cap=99.99)
        conv = _as_float(_get_field(r, "conviction_score", default=0.0))
        rec = {
            "id": _as_int(_get_field(r, "id", "strategy_num", default=0)),
            "strategy_id": str(_get_field(r, "strategy_id", "name", default="")),
            "strategy_name": str(_get_field(r, "name", "strategy_name", "strategy_id", default="")),
            "symbol": sym,
            "tf": str(_get_field(r, "tf", "timeframe", default="")),
            "family": str(_get_field(r, "family", default="")),
            "tier": str(_get_field(r, "tier", default="")),
            "in_non_overlapping": bool(_get_field(r, "in_non_overlapping", default=False)),
            "in_diversified_8": bool(_get_field(r, "in_diversified_8", default=False)),
            "in_top_15_realized": bool(_get_field(r, "in_top_15_realized", default=False)),
            "in_top_15_conviction": bool(_get_field(r, "in_top_15_conviction", default=False)),
            "conviction_score": round(conv, 3),
            "trades": trades_cnt,
            "win_rate_pct": round(win_rate, 2),
            "net_pips": round(net_pips, 2),
            "gross_gain_pips": round(gp_pips, 2),
            "gross_loss_pips": round(gl_pips, 2),
            "exp_pips": round(exp_pips, 3),
            "profit_factor": round(pf, 3),
            "max_dd_pips": round(max_dd_pips, 2),
            "total_r": round(total_r, 3),
            "exp_r": round(exp_r, 4),
            "sharpe": round(sharpe, 3),
            "sortino": round(sortino, 3),
            "calmar": round(calmar, 3),
        }
        normalized.append(_sanitize_tabular_record(rec))

    normalized.sort(
        key=lambda row: (
            1 if row["trades"] > 0 else 0,
            row["sharpe"],
            row["net_pips"],
            row["total_r"],
            row["trades"],
        ),
        reverse=True,
    )
    for rank_idx, row in enumerate(normalized, 1):
        row["rank"] = rank_idx
    return normalized


def _normalize_symbol_rows(result: Any) -> List[Dict[str, Any]]:
    """Normalizes per-symbol metrics into sorted Pips & R dictionaries."""
    raw = _get_field(result, "per_symbol", default=[]) or []
    rows: List[Dict[str, Any]] = []
    if isinstance(raw, Mapping):
        for sym, val in raw.items():
            d = dict(val) if isinstance(val, Mapping) else {"symbol": sym}
            d.setdefault("symbol", sym)
            rows.append(d)
    elif isinstance(raw, Iterable):
        for item in raw:
            if isinstance(item, Mapping):
                rows.append(dict(item))

    out: List[Dict[str, Any]] = []
    for r in rows:
        sym = str(_get_field(r, "symbol", default="")).upper().split(".", 1)[0]
        if not sym or sym == "USDJPY":
            continue
        trades_cnt = _as_int(_get_field(r, "trades", "trade_count", default=0))
        net_pips = _as_float(_get_field(r, "net_pips", "pnl_pips", default=0.0))
        gp_pips = _as_float(_get_field(r, "gross_profit_pips", "gross_gain_pips", default=0.0))
        gl_pips = _as_float(_get_field(r, "gross_loss_pips", default=0.0))
        exp_pips = _as_float(
            _get_field(r, "expectancy_pips", "exp_pips", default=(net_pips / trades_cnt if trades_cnt > 0 else 0.0))
        )
        total_r = _as_float(_get_field(r, "total_r", "net_r", default=0.0))
        exp_r = _as_float(
            _get_field(r, "expectancy_r", "exp_r", default=(total_r / trades_cnt if trades_cnt > 0 else 0.0))
        )
        out.append(_sanitize_tabular_record({
            "symbol": sym,
            "trades": trades_cnt,
            "win_rate_pct": round(_as_float(_get_field(r, "win_rate_pct", "win_rate", default=0.0)), 2),
            "net_pips": round(net_pips, 2),
            "gross_gain_pips": round(gp_pips, 2),
            "gross_loss_pips": round(gl_pips, 2),
            "exp_pips": round(exp_pips, 3),
            "profit_factor": round(_as_float(_get_field(r, "profit_factor_pips", "profit_factor", "pf", default=0.0), inf_cap=99.99), 3),
            "max_dd_pips": round(_as_float(_get_field(r, "max_dd_pips", "max_drawdown_pips", default=0.0)), 2),
            "total_r": round(total_r, 3),
            "exp_r": round(exp_r, 4),
            "sharpe": round(_as_float(_get_field(r, "sharpe", "sharpe_ratio", default=0.0)), 3),
            "sortino": round(_as_float(_get_field(r, "sortino", "sortino_ratio", default=0.0), inf_cap=99.99), 3),
        }))

    out.sort(key=lambda x: (x["net_pips"], x["total_r"], x["trades"]), reverse=True)
    return out


def _normalize_trade_rows(result: Any) -> List[Dict[str, Any]]:
    """Converts trade records into clean Pips/R-only dicts (stripping all USD fields)."""
    raw_trades = _get_field(result, "trades", default=[]) or []
    rows: List[Dict[str, Any]] = []
    for t in raw_trades:
        if dataclasses.is_dataclass(t) and not isinstance(t, type):
            d = dataclasses.asdict(t)
        elif isinstance(t, Mapping):
            d = dict(t)
        else:
            d = {
                k: getattr(t, k)
                for k in dir(t)
                if not k.startswith("_") and not callable(getattr(t, k))
            }
        rows.append(_sanitize_tabular_record(d))
    return rows


def _extract_guard_audit_parts(guard_audit: Mapping[str, Any]) -> Tuple[Dict[str, int], Dict[str, int], Dict[str, Any]]:
    """Splits guard_audit into guard_blocks, smart_actions, and execution/controller counts."""
    blocks: Dict[str, int] = {}
    smart: Dict[str, int] = {}
    other: Dict[str, Any] = {}

    if not isinstance(guard_audit, Mapping):
        return blocks, smart, other

    smart_keys = {
        "ranked_batches",
        "tapered_entries",
        "cluster_room_cuts",
        "smart_ranked_batches",
        "smart_tapered_entries",
        "smart_cluster_room_cuts",
    }

    for k, v in guard_audit.items():
        if _is_forbidden_dollar_key(k):
            continue
        kl = str(k).lower()
        if isinstance(v, Mapping):
            for sub_k, sub_v in v.items():
                if _is_forbidden_dollar_key(sub_k):
                    continue
                if isinstance(sub_v, (int, np.integer)):
                    if "smart" in kl:
                        smart[str(sub_k)] = smart.get(str(sub_k), 0) + int(sub_v)
                    else:
                        blocks[str(sub_k)] = blocks.get(str(sub_k), 0) + int(sub_v)
            continue

        if isinstance(v, (int, np.integer)):
            iv = int(v)
            if k in smart_keys or kl.startswith("smart_"):
                smart[str(k)] = iv
            elif any(tok in kl for tok in ("guard", "block", "skip", "cap", "cooldown", "clone", "fade", "friday", "corr_", "currency_", "quash")):
                blocks[str(k)] = iv
            else:
                other[str(k)] = iv
        else:
            other[str(k)] = _sanitize_json_obj(v)

    return blocks, smart, other


def _count_total_guard_blocks(guard_audit: Mapping[str, Any]) -> int:
    """Computes total guardrail rejections/skips across Guards 1–10."""
    if not isinstance(guard_audit, Mapping):
        return 0
    for alias in ("total_guard_blocks", "total_blocks", "total_blocked"):
        if alias in guard_audit and isinstance(guard_audit[alias], (int, np.integer)):
            return int(guard_audit[alias])
    blocks, _, _ = _extract_guard_audit_parts(guard_audit)
    return sum(
        v for k, v in blocks.items()
        if "total" not in k.lower() and "evaluated" not in k.lower() and "signals" not in k.lower()
    )


def _count_total_smart_actions(guard_audit: Mapping[str, Any]) -> int:
    _, smart, _ = _extract_guard_audit_parts(guard_audit)
    return sum(smart.values())


def _format_table(headers: Sequence[str], rows: Sequence[Sequence[str]], alignments: Optional[Sequence[str]] = None) -> str:
    """Formats clean fixed-width ASCII tables with explicit right/left alignment."""
    if alignments is None:
        alignments = ["<"] * len(headers)
    widths = [len(str(h)) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(str(cell)))

    def _fmt_row(vals: Sequence[str]) -> str:
        parts = []
        for i, v in enumerate(vals):
            align = alignments[i] if i < len(alignments) else "<"
            parts.append(f"{str(v):{align}{widths[i]}}")
        return "  ".join(parts)

    sep = "  ".join("-" * w for w in widths)
    lines = [_fmt_row(headers), sep]
    for row in rows:
        lines.append(_fmt_row(row))
    return "\n".join(lines)


def _format_group_row(label: str, g: Mapping[str, Any]) -> List[str]:
    trades = _as_int(_get_field(g, "trades", "trade_count", default=0))
    net_p = _as_float(_get_field(g, "net_pips", "pnl_pips", default=0.0))
    gp_p = _as_float(_get_field(g, "gross_profit_pips", "gross_gain_pips", default=0.0))
    gl_p = _as_float(_get_field(g, "gross_loss_pips", default=0.0))
    exp_p = _as_float(_get_field(g, "expectancy_pips", "exp_pips", default=(net_p / trades if trades > 0 else 0.0)))
    pf = _as_float(_get_field(g, "profit_factor_pips", "profit_factor", "pf", default=0.0), inf_cap=99.99)
    dd_p = _as_float(_get_field(g, "max_dd_pips", "max_drawdown_pips", default=0.0))
    tot_r = _as_float(_get_field(g, "total_r", "net_r", default=0.0))
    exp_r = _as_float(_get_field(g, "expectancy_r", "exp_r", default=(tot_r / trades if trades > 0 else 0.0)))
    wr = _as_float(_get_field(g, "win_rate_pct", "win_rate", default=0.0))
    sharpe = _as_float(_get_field(g, "sharpe", "sharpe_ratio", default=0.0))
    sortino = _as_float(_get_field(g, "sortino", "sortino_ratio", default=0.0), inf_cap=99.99)
    scount = _as_int(_get_field(g, "strategy_count", "strategies", default=0))
    return [
        label,
        str(scount) if scount > 0 else "-",
        str(trades),
        f"{wr:.1f}%",
        f"{net_p:+.1f}",
        f"{gp_p:.1f}",
        f"{gl_p:.1f}",
        f"{exp_p:+.2f}",
        f"{pf:.2f}",
        f"{dd_p:.1f}",
        f"{tot_r:+.2f}R",
        f"{exp_r:+.3f}R",
        f"{sharpe:.2f}",
        f"{sortino:.2f}",
    ]


def render_console_scorecard(
    result: Any,
    meta: Mapping[str, Any],
    show_all_strategies: bool = True,
) -> str:
    """Builds the formatted pure-Pip & R console scorecard (zero `$` characters)."""
    lines: List[str] = []
    mode_name = str(_get_field(result, "mode", default=meta.get("mode", "deployed")))

    lines.append("=" * 116)
    lines.append(f"  TRD v5.0.11 DEPLOYED FLEET BACKTEST SCORECARD  |  MODE: {mode_name.upper()}  |  UNIT: PIPS & R-MULTIPLES")
    lines.append("=" * 116)
    comp_lbl = "Dynamic Equity Scaling" if meta.get("compounding", True) else "Fixed 10k Calibration"
    fric_lbl = "ECN Commission + 0.20p Slippage" if meta.get("include_ecn_friction", True) else "Spread Only (Extra Friction Off)"
    lines.append(
        f"  Source: {meta.get('source')}  |  Era: {meta.get('era')}  |  Kernel: {meta.get('eval_kernel')}  |  "
        f"Warmup: {meta.get('warmup_bars')} bars"
    )
    lines.append(
        f"  Symbols ({len(meta.get('symbols', []))}): {', '.join(meta.get('symbols', []))}  |  "
        f"Compounding: {comp_lbl}  |  Friction: {fric_lbl}"
    )
    if meta.get("overrides"):
        ov_str = ", ".join(f"{k}={v}" for k, v in sorted(meta["overrides"].items()))
        lines.append(f"  Overrides: {ov_str}")
    if meta.get("exclude_strategies"):
        excl_items = [str(x).strip() for x in meta["exclude_strategies"] if str(x).strip()]
        if excl_items:
            lines.append(f"  Exclude Strategies ({len(excl_items)}): {', '.join(excl_items)}")

    # 1. Portfolio Overview Groups (including Top 15 Strategy Groups)
    groups = _extract_group_metrics(result)
    lines.append("")
    lines.append("[1] PORTFOLIO OVERVIEW (ALL 30 STRATEGIES & TOP 15 STRATEGY GROUPS — PIPS & R)")
    ov_headers = [
        "Group", "Strats", "Trades", "Win %", "Net Pips", "Gross Gain (pips)",
        "Gross Loss (pips)", "Exp (Pips)", "PF", "Max DD (pips)",
        "Total R", "Exp (R)", "Sharpe", "Sortino",
    ]
    ov_align = ["<", ">", ">", ">", ">", ">", ">", ">", ">", ">", ">", ">", ">", ">"]
    ov_rows = [_format_group_row(label, g) for _, label, g in groups]
    lines.append(_format_table(ov_headers, ov_rows, ov_align))

    # 2. Discontinuous Era Breakdown (if available)
    era_summaries = _get_field(result, "era_summaries", default={}) or {}
    if isinstance(era_summaries, Mapping) and len(era_summaries) > 0:
        lines.append("")
        lines.append("[2] ERA-ISOLATED BREAKDOWN (STATE RESET BETWEEN DISCONTINUOUS ERAS)")
        era_headers = ["Era", "Trades", "Win %", "Net Pips", "Exp (Pips)", "PF", "Max DD (pips)", "Total R", "Sharpe"]
        era_align = ["<", ">", ">", ">", ">", ">", ">", ">", ">"]
        era_rows = []
        for ename, em in era_summaries.items():
            if not isinstance(em, Mapping):
                continue
            tr = _as_int(_get_field(em, "trades", default=0))
            npips = _as_float(_get_field(em, "net_pips", default=0.0))
            epips = _as_float(_get_field(em, "expectancy_pips", "exp_pips", default=(npips / tr if tr > 0 else 0.0)))
            era_rows.append([
                str(ename),
                str(tr),
                f"{_as_float(_get_field(em, 'win_rate_pct', 'win_rate', default=0.0)):.1f}%",
                f"{npips:+.1f}",
                f"{epips:+.2f}",
                f"{_as_float(_get_field(em, 'profit_factor_pips', 'profit_factor', 'pf', default=0.0)):.2f}",
                f"{_as_float(_get_field(em, 'max_dd_pips', 'max_drawdown_pips', default=0.0)):.1f}",
                f"{_as_float(_get_field(em, 'total_r', 'net_r', default=0.0)):+.2f}R",
                f"{_as_float(_get_field(em, 'sharpe', default=0.0)):.2f}",
            ])
        if era_rows:
            lines.append(_format_table(era_headers, era_rows, era_align))

    # 3. Guardrail & Smart Placement Audit
    guard_audit = _get_field(result, "guard_audit", default={}) or {}
    blocks, smart, other = _extract_guard_audit_parts(guard_audit)
    lines.append("")
    lines.append("[3] GUARDRAIL (GUARD 1-10) & SMART PLACEMENT AUDIT")
    total_blocks = _count_total_guard_blocks(guard_audit)
    lines.append(
        f"  Total Guard Blocks/Skips: {total_blocks}  |  "
        f"[SMART RANKER] Batches: {smart.get('ranked_batches', smart.get('smart_ranked_batches', 0))}  |  "
        f"[SMART TAPER] Entries: {smart.get('tapered_entries', smart.get('smart_tapered_entries', 0))}  |  "
        f"[CLUSTER ROOM CUT] Cuts: {smart.get('cluster_room_cuts', smart.get('smart_cluster_room_cuts', 0))}"
    )
    if blocks:
        g_rows = [[k, str(v)] for k, v in sorted(blocks.items(), key=lambda kv: (-kv[1], kv[0]))]
        lines.append(_format_table(["Guard / Filter Code", "Count"], g_rows, ["<", ">"]))
    if other:
        o_items = [f"{k}={v}" for k, v in sorted(other.items()) if isinstance(v, (int, float, str, bool))]
        if o_items:
            lines.append("  Controller & Queue Stats: " + " | ".join(o_items))

    # 4. Per-Symbol Performance
    sym_rows_data = _normalize_symbol_rows(result)
    lines.append("")
    lines.append(f"[4] PER-SYMBOL PERFORMANCE ({len(sym_rows_data)} ACTIVE PAIRS — PIPS & R)")
    sym_headers = [
        "Symbol", "Trades", "Win %", "Net Pips", "Gross Gain (pips)",
        "Gross Loss (pips)", "Exp (Pips)", "PF", "Max DD (pips)", "Total R", "Exp (R)", "Sharpe",
    ]
    sym_align = ["<", ">", ">", ">", ">", ">", ">", ">", ">", ">", ">", ">"]
    sym_table_rows = [
        [
            r["symbol"],
            str(r["trades"]),
            f"{r['win_rate_pct']:.1f}%",
            f"{r['net_pips']:+.1f}",
            f"{r['gross_gain_pips']:.1f}",
            f"{r['gross_loss_pips']:.1f}",
            f"{r['exp_pips']:+.2f}",
            f"{r['profit_factor']:.2f}",
            f"{r['max_dd_pips']:.1f}",
            f"{r['total_r']:+.2f}R",
            f"{r['exp_r']:+.3f}R",
            f"{r['sharpe']:.2f}",
        ]
        for r in sym_rows_data
    ]
    lines.append(_format_table(sym_headers, sym_table_rows, sym_align))

    # 5. Full 30-Strategy Table
    if show_all_strategies:
        strat_rows_data = _normalize_strategy_rows(result)
        lines.append("")
        lines.append(f"[5] FULL {len(strat_rows_data)}-STRATEGY PERFORMANCE MATRIX (SORTED BY SHARPE DESC — ZERO DOLLAR REPORTING)")
        st_headers = [
            "Rank", "Symbol", "Strategy ID", "TF", "Trades", "Win %", "Net Pips",
            "Gross Gain (pips)", "Gross Loss (pips)", "Exp (Pips)", "PF",
            "Max DD (pips)", "Total R", "Exp (R)", "Sharpe", "Sortino",
        ]
        st_align = [">", "<", "<", "<", ">", ">", ">", ">", ">", ">", ">", ">", ">", ">", ">", ">"]
        st_table_rows = [
            [
                str(r["rank"]),
                r["symbol"],
                r["strategy_id"],
                r["tf"],
                str(r["trades"]),
                f"{r['win_rate_pct']:.1f}%",
                f"{r['net_pips']:+.1f}",
                f"{r['gross_gain_pips']:.1f}",
                f"{r['gross_loss_pips']:.1f}",
                f"{r['exp_pips']:+.2f}",
                f"{r['profit_factor']:.2f}",
                f"{r['max_dd_pips']:.1f}",
                f"{r['total_r']:+.2f}R",
                f"{r['exp_r']:+.3f}R",
                f"{r['sharpe']:.2f}",
                f"{r['sortino']:.2f}",
            ]
            for r in strat_rows_data
        ]
        lines.append(_format_table(st_headers, st_table_rows, st_align))

    lines.append("=" * 116)
    return _strip_dollar_tokens("\n".join(lines))


def build_ablation_comparison_rows(ablation_results: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """Builds the ordered 4-mode ablation comparison table rows in Pips & R."""
    rows: List[Dict[str, Any]] = []
    ordered = [m for m in ABLATION_MODES if m in ablation_results] + [
        m for m in ablation_results if m not in ABLATION_MODES
    ]
    for mode in ordered:
        res = ablation_results[mode]
        summary = _get_field(res, "summary", default={}) or {}
        groups = dict(_get_field(res, "groups", default={}) or {})
        top15_r = groups.get("top_15_realized") or groups.get("top15_realized") or {}
        top15_c = groups.get("top_15_conviction") or groups.get("top15_conviction") or {}
        guard_audit = _get_field(res, "guard_audit", default={}) or {}

        trades = _as_int(_get_field(summary, "trades", default=0))
        net_pips = _as_float(_get_field(summary, "net_pips", default=0.0))
        exp_pips = _as_float(_get_field(summary, "expectancy_pips", "exp_pips", default=(net_pips / trades if trades > 0 else 0.0)))
        total_r = _as_float(_get_field(summary, "total_r", default=0.0))
        exp_r = _as_float(_get_field(summary, "expectancy_r", "exp_r", default=(total_r / trades if trades > 0 else 0.0)))

        rows.append(_sanitize_tabular_record({
            "mode": str(mode),
            "trades": trades,
            "win_rate_pct": round(_as_float(_get_field(summary, "win_rate_pct", "win_rate", default=0.0)), 2),
            "net_pips": round(net_pips, 2),
            "gross_gain_pips": round(_as_float(_get_field(summary, "gross_profit_pips", "gross_gain_pips", default=0.0)), 2),
            "gross_loss_pips": round(_as_float(_get_field(summary, "gross_loss_pips", default=0.0)), 2),
            "exp_pips": round(exp_pips, 3),
            "profit_factor": round(_as_float(_get_field(summary, "profit_factor_pips", "profit_factor", "pf", default=0.0)), 3),
            "max_dd_pips": round(_as_float(_get_field(summary, "max_dd_pips", "max_drawdown_pips", default=0.0)), 2),
            "total_r": round(total_r, 3),
            "exp_r": round(exp_r, 4),
            "sharpe": round(_as_float(_get_field(summary, "sharpe", default=0.0)), 3),
            "sortino": round(_as_float(_get_field(summary, "sortino", default=0.0)), 3),
            "top_15_realized_net_pips": round(_as_float(_get_field(top15_r, "net_pips", default=0.0)), 2),
            "top_15_conviction_net_pips": round(_as_float(_get_field(top15_c, "net_pips", default=0.0)), 2),
            "guard_blocks_total": _count_total_guard_blocks(guard_audit),
            "smart_actions_total": _count_total_smart_actions(guard_audit),
        }))
    return rows


def render_ablation_matrix(ablation_results: Mapping[str, Any], meta: Mapping[str, Any]) -> str:
    """Formats the Institutional 4-Mode Ablation Comparison Matrix (Pips & R)."""
    comp_rows = build_ablation_comparison_rows(ablation_results)
    lines: List[str] = []
    lines.append("")
    lines.append("=" * 116)
    lines.append("  INSTITUTIONAL ABLATION COMPARISON MATRIX (v5.0.11 vs v5.0.9 vs v5.0.2 vs v5.0.0 — PIPS & R)")
    lines.append("=" * 116)
    headers = [
        "Mode", "Trades", "Win %", "Net Pips", "Exp (Pips)", "PF",
        "Max DD (pips)", "Total R", "Sharpe", "Top15 Real Pips", "Top15 Conv Pips",
        "Guard Blocks", "Smart Actions",
    ]
    align = ["<", ">", ">", ">", ">", ">", ">", ">", ">", ">", ">", ">", ">"]
    table_rows = [
        [
            r["mode"],
            str(r["trades"]),
            f"{r['win_rate_pct']:.1f}%",
            f"{r['net_pips']:+.1f}",
            f"{r['exp_pips']:+.2f}",
            f"{r['profit_factor']:.2f}",
            f"{r['max_dd_pips']:.1f}",
            f"{r['total_r']:+.2f}R",
            f"{r['sharpe']:.2f}",
            f"{r['top_15_realized_net_pips']:+.1f}",
            f"{r['top_15_conviction_net_pips']:+.1f}",
            str(r["guard_blocks_total"]),
            str(r["smart_actions_total"]),
        ]
        for r in comp_rows
    ]
    lines.append(_format_table(headers, table_rows, align))

    # Guardrail breakdown comparison across modes
    all_guard_keys = sorted({
        k
        for res in ablation_results.values()
        for k in _extract_guard_audit_parts(_get_field(res, "guard_audit", default={}) or {})[0].keys()
    })
    if all_guard_keys:
        lines.append("")
        lines.append("  GUARDRAIL & SMART PLACEMENT BLOCK SUMMARY ACROSS MODES:")
        g_headers = ["Rule / Counter"] + [r["mode"] for r in comp_rows]
        g_align = ["<"] + [">"] * len(comp_rows)
        g_rows = []
        for gk in all_guard_keys:
            row_vals = [gk]
            for r in comp_rows:
                ga = _get_field(ablation_results[r["mode"]], "guard_audit", default={}) or {}
                blocks, _, _ = _extract_guard_audit_parts(ga)
                row_vals.append(str(blocks.get(gk, 0)))
            g_rows.append(row_vals)
        lines.append(_format_table(g_headers, g_rows, g_align))

    lines.append("=" * 116)
    return _strip_dollar_tokens("\n".join(lines))


def _write_optional_excel(
    xlsx_path: Path,
    sheets: Sequence[Tuple[str, pd.DataFrame]],
) -> Optional[Path]:
    """Writes a clean multi-sheet Excel workbook via openpyxl if available; skips gracefully if missing."""
    try:
        import openpyxl  # type: ignore  # noqa: F401
    except ImportError:
        return None

    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        for sheet_name, df in sheets:
            safe_name = str(sheet_name)[:31]
            df.to_excel(writer, sheet_name=safe_name, index=False)
    return xlsx_path


def _export_single_mode_artifacts(
    result: Any,
    out_dir: Path,
    meta: Mapping[str, Any],
) -> Dict[str, str]:
    """Writes trades CSV, 30-strategy matrix CSV, summary JSON, and optional XLSX for one mode."""
    mode = str(_get_field(result, "mode", default=meta.get("mode", "deployed")))
    safe_mode = re.sub(r"[^a-zA-Z0-9_-]+", "_", mode)

    trades_rows = _normalize_trade_rows(result)
    df_trades = pd.DataFrame(trades_rows)
    if df_trades.empty:
        df_trades = pd.DataFrame(columns=[
            "trade_id", "era_name", "strategy_id", "symbol", "action",
            "entry_time", "exit_time", "exit_reason", "sl_pips", "tp_pips",
            "net_pips", "r_multiple", "lot_size", "smart_lot_scale", "conviction_score",
        ])
    trades_csv = out_dir / f"deployed_backtest_trades_{safe_mode}.csv"
    df_trades.to_csv(trades_csv, index=False)

    strat_rows = _normalize_strategy_rows(result)
    df_strat = pd.DataFrame(strat_rows)
    strat_csv = out_dir / f"deployed_backtest_strategy_matrix_{safe_mode}.csv"
    df_strat.to_csv(strat_csv, index=False)

    groups_list = _extract_group_metrics(result)
    groups_dict = {k: v for k, _, v in groups_list}
    sym_rows = _normalize_symbol_rows(result)

    summary_payload = _sanitize_json_obj({
        "mode": mode,
        "metadata": dict(meta),
        "summary": _get_field(result, "summary", default={}) or {},
        "groups": groups_dict,
        "era_summaries": _get_field(result, "era_summaries", default={}) or {},
        "per_symbol": sym_rows,
        "guard_audit": _get_field(result, "guard_audit", default={}) or {},
        "per_strategy": strat_rows,
        "trades_count": len(trades_rows),
    })
    summary_json = out_dir / f"deployed_backtest_summary_{safe_mode}.json"
    summary_json.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    group_df = pd.DataFrame([
        _sanitize_tabular_record({"group": label, **g})
        for _, label, g in groups_list
    ])
    sym_df = pd.DataFrame(sym_rows)
    xlsx_path = _write_optional_excel(
        out_dir / f"deployed_backtest_report_{safe_mode}.xlsx",
        [
            ("Portfolio Overview", group_df),
            ("Strategy Matrix (All 30)", df_strat),
            ("Per-Symbol Performance", sym_df),
            ("Closed Trades", df_trades),
        ],
    )

    written = {
        "trades_csv": str(trades_csv),
        "strategy_matrix_csv": str(strat_csv),
        "summary_json": str(summary_json),
    }
    if xlsx_path is not None:
        written["report_xlsx"] = str(xlsx_path)
    return written


def export_ablation_artifacts(
    ablation_results: Mapping[str, Any],
    out_dir: Path,
    meta: Mapping[str, Any],
) -> Dict[str, Any]:
    """Exports per-mode artifacts plus side-by-side ablation CSV, JSON, and optional XLSX."""
    per_mode_paths: Dict[str, Dict[str, str]] = {}
    for mode, res in ablation_results.items():
        mode_meta = {**meta, "mode": mode}
        per_mode_paths[mode] = _export_single_mode_artifacts(res, out_dir, mode_meta)

    comp_rows = build_ablation_comparison_rows(ablation_results)
    df_comp = pd.DataFrame(comp_rows)
    comp_csv = out_dir / "deployed_backtest_ablation_comparison.csv"
    df_comp.to_csv(comp_csv, index=False)

    ablation_payload = _sanitize_json_obj({
        "metadata": dict(meta),
        "comparison": comp_rows,
        "modes": {
            mode: {
                "summary": _get_field(res, "summary", default={}) or {},
                "groups": {k: v for k, _, v in _extract_group_metrics(res)},
                "guard_audit": _get_field(res, "guard_audit", default={}) or {},
                "era_summaries": _get_field(res, "era_summaries", default={}) or {},
            }
            for mode, res in ablation_results.items()
        },
    })
    comp_json = out_dir / "deployed_backtest_ablation_comparison.json"
    comp_json.write_text(json.dumps(ablation_payload, indent=2), encoding="utf-8")

    xlsx_path = _write_optional_excel(
        out_dir / "deployed_backtest_ablation_report.xlsx",
        [
            ("Ablation Comparison", df_comp),
            *[
                (f"Strats {m}", pd.DataFrame(_normalize_strategy_rows(res)))
                for m, res in ablation_results.items()
            ],
        ],
    )

    out_info: Dict[str, Any] = {
        "ablation_csv": str(comp_csv),
        "ablation_json": str(comp_json),
        "per_mode": per_mode_paths,
    }
    if xlsx_path is not None:
        out_info["ablation_xlsx"] = str(xlsx_path)
    return out_info


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="TRD v5.0.11 Self-Contained Deployed Portfolio Backtester (Pips & R Reporting)"
    )
    parser.add_argument(
        "--source",
        choices=("files", "azure-bridge", "local-mt5"),
        default="files",
        help="Authentic market data source (default: files).",
    )
    parser.add_argument(
        "--data-dir",
        default=None,
        help="Path to tick/bar files or discontinuous era directories (when --source files).",
    )
    parser.add_argument(
        "--symbols",
        default=None,
        help="Comma-separated FX symbol subset (default: all 8 active pairs from config).",
    )
    parser.add_argument(
        "--era",
        default="all",
        help="Era filter: all | 2015_2019 | 2021_2026 | custom (default: all).",
    )
    parser.add_argument(
        "--weeks",
        default=None,
        help="Optional week range filter, e.g. 81-180 or 1-52.",
    )
    parser.add_argument(
        "--start-date",
        default=None,
        help="Optional UTC ISO start date filter (inclusive).",
    )
    parser.add_argument(
        "--end-date",
        default=None,
        help="Optional UTC ISO end date filter (inclusive).",
    )
    parser.add_argument(
        "--bridge-url",
        default="http://172.198.152.252:5001",
        help="Azure Private Data Bridge base URL (default: http://172.198.152.252:5001).",
    )
    parser.add_argument(
        "--bars",
        type=int,
        default=500,
        help="Number of M15 bars to request from bridge or local MT5 (default: 500).",
    )
    parser.add_argument(
        "--save-cache-dir",
        default=None,
        help="Optional directory to cache loaded causal M15 Parquet files.",
    )
    parser.add_argument(
        "--mode",
        choices=ABLATION_MODES,
        default="deployed",
        help="Portfolio rule mode: deployed | v509-binary | v502-shield | v500-raw (default: deployed).",
    )
    parser.add_argument(
        "--ablation",
        action="store_true",
        help="Run all 4 deployment modes side-by-side and print Institutional Ablation Matrix.",
    )
    parser.add_argument(
        "--eval-kernel",
        choices=("fast", "exact_window"),
        default="fast",
        help="Evaluation kernel: fast (precomputed causal) | exact_window (bar-by-bar slice).",
    )
    parser.add_argument(
        "--placement-mode",
        choices=PLACEMENT_MODES,
        default="single",
        help=(
            "Order placement mode: single | confirm_stop_25 | pullback_limit_25 | "
            "partial_tp_100 (default: single)."
        ),
    )
    parser.add_argument(
        "--warmup-bars",
        type=int,
        default=300,
        help="Minimum closed M15 warmup bars per symbol before entries trigger (default: 300).",
    )
    parser.add_argument(
        "--no-compounding",
        action="store_true",
        help="Disable dynamic equity compounding (use fixed 10k 1R calibration).",
    )
    parser.add_argument(
        "--no-friction",
        action="store_true",
        help="Disable extra ECN commission + slippage deduction (spread still applies).",
    )
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        help="Repeatable key=value parameter override (e.g. --override max_net_currency_slots=4).",
    )
    parser.add_argument(
        "--exclude-strategies",
        default=None,
        help="Optional comma-separated strategy IDs to exclude from entry execution (default: None).",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Path to custom JSON config overriding deployed_config.json.",
    )
    parser.add_argument(
        "--out-dir",
        default=str(PKG_ROOT / "results"),
        help="Directory for exported CSV, JSON, and optional XLSX outputs.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    load_market_data, _, DeployedFleetBacktester, SimulationConfig, run_ablation = _import_engine_components()
    overrides = parse_overrides(args.override)
    exclude_strategies = parse_exclude_strategies(args.exclude_strategies)
    symbols = resolve_symbols(args.symbols, args.config)
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    datasets = load_market_data(
        symbols=symbols,
        source=args.source,
        data_dir=args.data_dir,
        era=args.era,
        weeks=args.weeks,
        start_date=args.start_date,
        end_date=args.end_date,
        bridge_url=args.bridge_url,
        bars=args.bars,
        save_cache_dir=args.save_cache_dir,
    )

    compounding = not bool(args.no_compounding)
    include_friction = not bool(args.no_friction)
    meta: Dict[str, Any] = {
        "source": args.source,
        "data_dir": args.data_dir,
        "symbols": symbols,
        "era": args.era,
        "weeks": args.weeks,
        "start_date": args.start_date,
        "end_date": args.end_date,
        "eval_kernel": args.eval_kernel,
        "placement_mode": args.placement_mode,
        "warmup_bars": int(args.warmup_bars),
        "compounding": compounding,
        "include_ecn_friction": include_friction,
        "overrides": overrides,
        "exclude_strategies": exclude_strategies,
        "config": args.config,
        "mode": args.mode if not args.ablation else "ablation",
    }

    if args.ablation:
        ablation_results = run_ablation(
            datasets,
            symbols=symbols,
            eval_kernel=args.eval_kernel,
            warmup_bars=int(args.warmup_bars),
            compounding=compounding,
            include_ecn_friction=include_friction,
            config_path=args.config,
            config_overrides=overrides,
            exclude_strategies=exclude_strategies,
            placement_mode=args.placement_mode,
        )
        deployed_res = ablation_results.get("deployed") or next(iter(ablation_results.values()))
        print(render_console_scorecard(deployed_res, {**meta, "mode": deployed_res.mode}, show_all_strategies=True))
        print(render_ablation_matrix(ablation_results, meta))
        written = export_ablation_artifacts(ablation_results, out_dir, meta)
        print(_strip_dollar_tokens(f"[+] Ablation artifacts written to: {out_dir}"))
        print(_strip_dollar_tokens(f"    - Comparison CSV:  {written['ablation_csv']}"))
        print(_strip_dollar_tokens(f"    - Comparison JSON: {written['ablation_json']}"))
        if "ablation_xlsx" in written:
            print(_strip_dollar_tokens(f"    - Excel Workbook:  {written['ablation_xlsx']}"))
        return 0

    sim_cfg = SimulationConfig(
        mode=args.mode,
        eval_kernel=args.eval_kernel,
        warmup_bars=int(args.warmup_bars),
        compounding=compounding,
        include_ecn_friction=include_friction,
        config_path=args.config,
        config_overrides=overrides,
        exclude_strategies=exclude_strategies,
        placement_mode=args.placement_mode,
    )
    backtester = DeployedFleetBacktester(sim_cfg)
    result = backtester.run(datasets, symbols=symbols)

    print(render_console_scorecard(result, meta, show_all_strategies=True))
    written = _export_single_mode_artifacts(result, out_dir, meta)
    print(_strip_dollar_tokens(f"[+] Artifacts written to: {out_dir}"))
    print(_strip_dollar_tokens(f"    - Trades CSV:          {written['trades_csv']}"))
    print(_strip_dollar_tokens(f"    - Strategy Matrix CSV: {written['strategy_matrix_csv']}"))
    print(_strip_dollar_tokens(f"    - Summary JSON:        {written['summary_json']}"))
    if "report_xlsx" in written:
        print(_strip_dollar_tokens(f"    - Excel Workbook:      {written['report_xlsx']}"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
