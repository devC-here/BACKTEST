#!/usr/bin/env python3
"""
================================================================================
  TRD V5.0 CERTIFIED LIVE EVALUATION & DYNAMIC EXIT ENGINE
================================================================================
Provides strict-causality MT5 bar conversion, HTF partial-bar trimming,
ATR-normalized / fixed lot sizing, and bar-by-bar live entry + dynamic exit
evaluation for all 30 certified v5.0 strategies (22 M15 composites + 8 M120..M240
single-family models) across 8 FX pairs (USDJPY permanently locked out).

Offline `build_dynamic_exit_signals_v3` and `_merge_composite_m15_kernel`
suppress entry emission on bar `n - 1` (`i < n - 1`) because offline ticks fill
on the next bar open. In live execution, bar `n - 1` IS the just-closed bar
entering immediately at market, so this engine evaluates `precompute_family_indicators`,
`compute_family_raw_entries`, and `_exit_flags_from_mode` directly on `n - 1`
while enforcing bit-exact causal indicator, spread, cooldown, weekend/rollover,
profit-ratchet, chandelier, progressive-lock, adverse-cut, stale-loser, and
max-hold logic.
================================================================================
"""

from __future__ import annotations

import copy
import importlib.util
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


_DEFAULT_REPO_ROOT = Path(__file__).resolve().parent.parent
V5_LOT_DIVISOR: float = 3.0
V5_EURUSD_REF_PIP_VAL_USD: float = 10.0
V5_BASE_EURUSD_RISK_1X_USD: float = 75.0


def _ensure_repo_root_on_path(repo_root: Optional[str] = None) -> Path:
    """Ensures `repo_root` is at the front of `sys.path` so `tick_engine` and `ta_edge_sop` resolve locally."""
    root = Path(repo_root).resolve() if repo_root else _DEFAULT_REPO_ROOT
    root_str = str(root)
    if not sys.path or sys.path[0] != root_str:
        if root_str in sys.path:
            sys.path.remove(root_str)
        sys.path.insert(0, root_str)
    return root


def _load_core_modules(repo_root: Optional[str] = None) -> Dict[str, Any]:
    """Lazily imports vendored `tick_engine` and `ta_edge_sop` symbols at runtime."""
    _ensure_repo_root_on_path(repo_root)
    from tick_engine.core.causal_bars import (
        align_htf_to_ltf,
        get_session_hours,
        resample_causal_bars,
    )
    from tick_engine.core.config import PIP_SIZES, PIP_VALUES_USD, get_friction_pips
    from ta_edge_sop.intraday_families_10yr import (
        _exit_flags_from_mode,
        compute_family_raw_entries,
        precompute_family_indicators,
        resolve_family_code,
    )
    from ta_edge_sop.ta_core import (
        adx,
        atr,
        compute_causal_week_end,
        ema,
        er,
        max_sl_pips_for_symbol,
    )

    return {
        "align_htf_to_ltf": align_htf_to_ltf,
        "get_session_hours": get_session_hours,
        "resample_causal_bars": resample_causal_bars,
        "PIP_SIZES": PIP_SIZES,
        "PIP_VALUES_USD": PIP_VALUES_USD,
        "get_friction_pips": get_friction_pips,
        "_exit_flags_from_mode": _exit_flags_from_mode,
        "compute_family_raw_entries": compute_family_raw_entries,
        "precompute_family_indicators": precompute_family_indicators,
        "resolve_family_code": resolve_family_code,
        "adx": adx,
        "atr": atr,
        "compute_causal_week_end": compute_causal_week_end,
        "ema": ema,
        "er": er,
        "max_sl_pips_for_symbol": max_sl_pips_for_symbol,
    }


def _compute_bid_ask_ohlc(
    o: np.ndarray,
    h: np.ndarray,
    l: np.ndarray,
    c: np.ndarray,
    sp: np.ndarray,
    ps: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Derives conservative Bid/Ask OHLC from Mid OHLC with 0.20x wick pad matching `ta_core.py`."""
    half_sp = 0.5 * sp * ps
    wick_pad = 0.20 * sp * ps
    bo = o - half_sp
    bh = h - half_sp
    bl = l - half_sp - wick_pad
    bc = c - half_sp
    ao = o + half_sp
    ah = h + half_sp + wick_pad
    al = l + half_sp
    ac = c + half_sp
    return bo, bh, bl, bc, ao, ah, al, ac


def _compute_target_rr(
    is_composite: bool,
    params: Optional[Dict[str, Any]],
    components: Optional[List[Dict[str, Any]]],
) -> float:
    """Computes mean target reward-to-risk (`tp_m / sl_m`) across params or composite components."""
    ratios: List[float] = []
    if is_composite and components:
        for comp in components:
            cp = comp.get("params") or {}
            sl_m = float(cp.get("sl_m", 0.0))
            tp_m = float(cp.get("tp_m", 0.0))
            if sl_m > 0.0 and tp_m > 0.0:
                ratios.append(tp_m / sl_m)
    elif params:
        sl_m = float(params.get("sl_m", 0.0))
        tp_m = float(params.get("tp_m", 0.0))
        if sl_m > 0.0 and tp_m > 0.0:
            ratios.append(tp_m / sl_m)
    return round(sum(ratios) / len(ratios), 2) if ratios else 2.0


def compute_v5_lot(
    strat_cfg: Dict[str, Any],
    sl_pips: float,
    account_balance: float = 10000.0,
    lot_divisor: Optional[float] = V5_LOT_DIVISOR,
) -> Tuple[float, float]:
    """
    Computes uniform EURUSD-referenced equal-1R lot size and actual USD risk at SL.

    Normalizes every strategy across all 8 FX pairs against the EURUSD 1x reference
    risk (`V5_BASE_EURUSD_RISK_1X_USD = 75.0` at $10,000 balance, `pip_val_usd = 10.0`)
    divided by `lot_divisor` (`V5_LOT_DIVISOR = 3.0` -> $25.00 1R unit), scaled
    proportionally to `account_balance`, and clipped to `[0.01, 50.0]`.
    """
    symbol = str(strat_cfg.get("symbol", "")).upper().replace(".0", "")
    pip_val_usd = float(strat_cfg.get("pip_val_usd", 0.0))
    if pip_val_usd <= 0.0:
        core = _load_core_modules()
        pip_val_usd = float(core["PIP_VALUES_USD"].get(symbol, V5_EURUSD_REF_PIP_VAL_USD))

    scale = max(0.01, float(account_balance) / 10000.0)
    div = max(1.0, float(lot_divisor if lot_divisor is not None else strat_cfg.get("lot_divisor", V5_LOT_DIVISOR)))
    base_1x_risk = float(strat_cfg.get("uniform_risk_1x_usd", V5_BASE_EURUSD_RISK_1X_USD))
    target_risk = (base_1x_risk / div) * scale
    eff_sl = max(float(sl_pips), 5.0)
    eurusd_ref_lot = target_risk / (eff_sl * V5_EURUSD_REF_PIP_VAL_USD)
    raw_lot = eurusd_ref_lot * (V5_EURUSD_REF_PIP_VAL_USD / pip_val_usd)
    lot = float(np.round(np.clip(raw_lot, 0.01, 50.0), 2))
    actual_risk_usd = round(lot * float(sl_pips) * pip_val_usd, 2)
    return lot, actual_risk_usd


def resolve_v5_active_family(
    strat_cfg: Dict[str, Any],
    v5_exit_state: Optional[Dict[str, Any]] = None,
    meta: Optional[Dict[str, Any]] = None,
) -> str:
    """
    Resolves the concrete active TA family code for a v5.0/v5.0.1 trade.

    For composites (`C01`), inspects explicit non-composite `active_family` overrides,
    then resolves `active_component_idx` into `strat_cfg["components"][idx]["family"]`,
    falling back to `family_code` / `ta_id` / `family`.
    """
    meta_dict = meta or {}
    state_dict = v5_exit_state or {}
    nested_state = meta_dict.get("v5_exit_state")
    if not isinstance(nested_state, dict) and isinstance(meta_dict.get("metadata_json"), str):
        try:
            parsed = json.loads(meta_dict["metadata_json"] or "{}")
            if isinstance(parsed, dict):
                if not meta_dict.get("active_family") and parsed.get("active_family"):
                    meta_dict = {**meta_dict, "active_family": parsed.get("active_family")}
                if isinstance(parsed.get("v5_exit_state"), dict):
                    nested_state = parsed["v5_exit_state"]
                elif "active_component_idx" in parsed and "active_component_idx" not in meta_dict:
                    meta_dict = {**meta_dict, "active_component_idx": parsed.get("active_component_idx")}
        except Exception:
            pass
    if not isinstance(nested_state, dict):
        nested_state = {}

    ignored_composite_labels = ("C01", "SINGLE_POS_MULTI_REGIME_COMPOSITE")
    for fam_candidate in (
        meta_dict.get("active_family"),
        state_dict.get("active_family"),
        nested_state.get("active_family"),
    ):
        fam_clean = str(fam_candidate or "").strip().upper()
        if fam_clean and fam_clean not in ignored_composite_labels:
            return fam_clean

    if bool(strat_cfg.get("is_composite")):
        act_idx = None
        for idx_candidate in (
            state_dict.get("active_component_idx"),
            meta_dict.get("active_component_idx"),
            nested_state.get("active_component_idx"),
        ):
            if idx_candidate is not None and str(idx_candidate).strip() != "":
                act_idx = idx_candidate
                break
        if act_idx is not None:
            try:
                idx_int = int(act_idx)
            except (TypeError, ValueError):
                idx_int = -1
            components = strat_cfg.get("components") or []
            if 0 <= idx_int < len(components):
                comp_fam = str((components[idx_int] or {}).get("family", "") or "").strip().upper()
                if comp_fam:
                    return comp_fam

    return str(strat_cfg.get("family_code") or strat_cfg.get("ta_id") or strat_cfg.get("family") or "").strip().upper()


def _safe_float_or_none(value: Any) -> Optional[float]:
    """Parses a finite float value or returns None when missing or non-numeric."""
    if value is None or isinstance(value, bool):
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    return num if np.isfinite(num) else None


def load_v5_fleet_roster(repo_root: Optional[str] = None) -> Dict[str, Dict[str, Any]]:
    """
    Loads all certified v5.0 strategies from `FLEET_MANIFEST.json`, imports each
    standalone strategy module, enforces permanent `USDJPY` exclusion, and tags portfolio
    memberships from `PORTFOLIO_10YR_REPORT.json`.
    """
    root = _ensure_repo_root_on_path(repo_root)
    core = _load_core_modules(str(root))
    pip_sizes_map: Dict[str, float] = core["PIP_SIZES"]
    pip_values_map: Dict[str, float] = core["PIP_VALUES_USD"]

    manifest_path = root / "FLEET_MANIFEST.json"
    report_path = root / "PORTFOLIO_10YR_REPORT.json"

    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    non_overlapping_ids: set[str] = set()
    diversified_8_ids: set[str] = set()
    if report_path.exists():
        with open(report_path, "r", encoding="utf-8") as f:
            report = json.load(f)
        non_overlapping_ids = set(report.get("non_overlapping_fleet", {}).get("strategy_ids", []))
        diversified_8_ids = set(report.get("diversified_one_per_symbol", {}).get("strategy_ids", []))

    roster: Dict[str, Dict[str, Any]] = {}
    for idx, entry in enumerate(manifest.get("strategies", []), 1):
        strategy_id = str(entry["strategy_id"])
        symbol = str(entry["symbol"]).upper().replace(".0", "")
        if symbol == "USDJPY":
            continue

        rel_file = str(entry["file"]).replace("\\", "/")
        if rel_file.startswith("./"):
            rel_file = rel_file[2:]
        if rel_file.startswith("v5.0/"):
            rel_file = rel_file[5:]
        abs_file = (root / rel_file).resolve()
        mod_name = f"v50_strat_{idx:02d}_{strategy_id}"
        spec = importlib.util.spec_from_file_location(mod_name, str(abs_file))
        if spec is None or spec.loader is None:
            raise ImportError(f"Unable to create module spec for {abs_file}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        inst = mod.Strategy()
        inst_symbol = str(getattr(inst, "symbol", symbol)).upper().replace(".0", "")
        if inst_symbol == "USDJPY":
            continue

        is_composite = hasattr(mod, "COMPONENTS")
        components = copy.deepcopy(list(mod.COMPONENTS)) if is_composite else None
        comp_meta = copy.deepcopy(dict(getattr(mod, "COMP_META", {})))
        family_code = str(getattr(mod, "FAMILY", "C01"))
        params = copy.deepcopy(dict(mod.PARAMS)) if hasattr(mod, "PARAMS") else None

        tf_min = 15 if is_composite else int(getattr(inst, "tf_min", entry.get("tf", 15)))
        tf_label = "M15_COMP" if is_composite else f"M{tf_min}"
        max_spread = float(getattr(inst, "max_spread", 2.5))

        raw_sizing = str(getattr(inst, "sizing_mode", "") or "")
        raw_target_risk = float(getattr(inst, "target_risk_usd", 0.0) or 0.0)
        if raw_sizing == "atr_norm" and raw_target_risk > 0.0:
            sizing_mode = "atr_norm"
            target_risk_usd = raw_target_risk
            min_lot = float(getattr(inst, "min_lot", 0.04))
            max_lot = float(getattr(inst, "max_lot", 0.50))
        else:
            sizing_mode = "fixed_0.20"
            target_risk_usd = 0.0
            min_lot = 0.20
            max_lot = 0.20

        pip_size = float(getattr(inst, "pip_size", pip_sizes_map.get(symbol, 0.01 if "JPY" in symbol else 0.0001)))
        pip_val_usd = float(pip_values_map.get(symbol, 10.0))
        target_rr = _compute_target_rr(is_composite, params, components)

        viab = entry.get("holdout_viability") if isinstance(entry.get("holdout_viability"), dict) else {}
        h15 = entry.get("holdout_15_19") if isinstance(entry.get("holdout_15_19"), dict) else {}
        h21 = entry.get("holdout_21_26") if isinstance(entry.get("holdout_21_26"), dict) else {}
        pf_vals = [v for v in (_safe_float_or_none(d.get("pf")) for d in (h15, h21)) if v is not None]

        calmar_val = _safe_float_or_none(viab.get("worst_calmar"))
        ann_ret_val = _safe_float_or_none(viab.get("comb_ann_return_pct"))
        worst_dd_val = _safe_float_or_none(viab.get("worst_dd_pct"))
        holdout_pf = round(sum(pf_vals) / len(pf_vals), 3) if pf_vals else 1.25

        roster_key = f"v50_{idx:02d}_{symbol.lower()}_{strategy_id.lower()}"
        cfg: Dict[str, Any] = {
            "id": idx,
            "name": str(getattr(inst, "name", strategy_id)),
            "strategy_id": strategy_id,
            "symbol": symbol,
            "family": str(entry.get("family") or family_code),
            "ta_id": str(entry.get("ta_id", "")),
            "tier": str(entry.get("tier", "")),
            "in_non_overlapping": strategy_id in non_overlapping_ids,
            "in_diversified_8": strategy_id in diversified_8_ids,
            "magic": 500000 + idx,
            "roster_key": roster_key,
            "is_composite": is_composite,
            "components": components,
            "comp_meta": comp_meta,
            "family_code": family_code,
            "params": params,
            "tf_min": tf_min,
            "tf": tf_label,
            "max_spread": max_spread,
            "spread_limit": max_spread,
            "sizing_mode": sizing_mode,
            "calibration_mode": "eurusd_equal_risk_1_3x",
            "uniform_risk_1x_usd": V5_BASE_EURUSD_RISK_1X_USD,
            "target_risk_usd": target_risk_usd,
            "lot_divisor": V5_LOT_DIVISOR,
            "effective_target_risk_usd": round(V5_BASE_EURUSD_RISK_1X_USD / V5_LOT_DIVISOR, 2),
            "min_lot": min_lot,
            "max_lot": max_lot,
            "pip_size": pip_size,
            "pip_val_usd": pip_val_usd,
            "sl_pips": 0.0,
            "tp_pips": 0.0,
            "sl_label": "Dynamic ATR",
            "target_rr": target_rr,
            "holdout_calmar": calmar_val if calmar_val is not None else 1.2,
            "holdout_ann_ret_pct": ann_ret_val if ann_ret_val is not None else 10.0,
            "holdout_worst_dd_pct": worst_dd_val if worst_dd_val is not None else 10.0,
            "holdout_pf": holdout_pf,
            "file": rel_file,
            "instance": inst,
        }

        lot_10k, risk_10k = compute_v5_lot(cfg, sl_pips=25.0, account_balance=10000.0)
        lot_5k, _ = compute_v5_lot(cfg, sl_pips=25.0, account_balance=5000.0)
        cfg["lot_5k"] = lot_5k
        cfg["lot_10k"] = lot_10k
        cfg["lot"] = lot_10k
        cfg["risk_10k"] = risk_10k

        roster[roster_key] = cfg

    return roster


def mt5_rates_to_causal_m15(
    completed_rates: Any,
    pip_size: float,
    point: float = 0.0,
) -> pd.DataFrame:
    """
    Converts already-closed MT5 M15 rates (Bid OHLC indexed by bar-open seconds)
    into a strictly causal Mid-OHLC DataFrame indexed by naive UTC bar-CLOSE
    timestamp (`datetime64[ms]`) matching `tick_engine/core/causal_bars.py`.
    """
    if completed_rates is None or len(completed_rates) == 0:
        return pd.DataFrame()

    df = completed_rates.copy() if isinstance(completed_rates, pd.DataFrame) else pd.DataFrame(completed_rates)
    if df.empty:
        return pd.DataFrame()

    if "time" in df.columns:
        t_col = df["time"]
        if pd.api.types.is_numeric_dtype(t_col):
            t_open = pd.to_datetime(t_col.to_numpy(dtype=np.int64), unit="s")
        else:
            t_open = pd.to_datetime(t_col)
    elif isinstance(df.index, pd.DatetimeIndex):
        t_open = df.index
    else:
        raise ValueError("completed_rates must expose a 'time' column or DatetimeIndex")

    idx_open = pd.DatetimeIndex(t_open)
    if idx_open.tz is not None:
        idx_open = idx_open.tz_convert("UTC").tz_localize(None)
    close_idx = (idx_open + pd.Timedelta(minutes=15)).as_unit("ms")

    ps = float(pip_size)
    pt = float(point) if (point is not None and float(point) > 0.0) else (0.1 * ps)

    if "spread" in df.columns:
        spread_pts = np.nan_to_num(df["spread"].to_numpy(dtype=np.float64), nan=0.0)
        sp = np.maximum(spread_pts * pt / ps, 0.1)
    elif "spread_pips" in df.columns:
        sp = np.maximum(np.nan_to_num(df["spread_pips"].to_numpy(dtype=np.float64), nan=0.1), 0.1)
    else:
        sp = np.full(len(df), 0.1, dtype=np.float64)

    half_sp_px = 0.5 * sp * ps
    bid_o = df["open"].to_numpy(dtype=np.float64)
    bid_h = df["high"].to_numpy(dtype=np.float64)
    bid_l = df["low"].to_numpy(dtype=np.float64)
    bid_c = df["close"].to_numpy(dtype=np.float64)

    if "tick_volume" in df.columns:
        vol_raw = df["tick_volume"].to_numpy(dtype=np.float64)
    elif "vol" in df.columns:
        vol_raw = df["vol"].to_numpy(dtype=np.float64)
    elif "volume" in df.columns:
        vol_raw = df["volume"].to_numpy(dtype=np.float64)
    else:
        vol_raw = np.ones(len(df), dtype=np.float64)
    vol = np.where(np.isfinite(vol_raw) & (vol_raw > 0.0), vol_raw, 1.0)

    mid_o = bid_o + half_sp_px
    mid_h = bid_h + half_sp_px
    mid_l = bid_l + half_sp_px
    mid_c = bid_c + half_sp_px

    out = pd.DataFrame(
        {
            "open": mid_o,
            "high": mid_h,
            "low": mid_l,
            "close": mid_c,
            "spread_pips": sp,
            "vol": vol,
            "volume": vol,
            "tick_count": vol,
            "range_pips": (mid_h - mid_l) / ps,
            "body_pips": np.abs(mid_c - mid_o) / ps,
            "close_time_ms": close_idx.asi8.astype(np.int64),
        },
        index=close_idx,
    )
    out = out.sort_index()
    if not out.index.is_unique:
        out = out[~out.index.duplicated(keep="last")]
    return out


def _build_ctx_from_bars(
    symbol: str,
    bars: pd.DataFrame,
    tf_min: int,
    ps: float,
    atr_rel_arr: np.ndarray,
    h4_al: pd.DataFrame,
    core: Dict[str, Any],
) -> Dict[str, Any]:
    """Builds a causal context dict matching `ta_core._build_segment_context` from bars + HTF frames."""
    o = bars["open"].to_numpy(np.float64)
    h = bars["high"].to_numpy(np.float64)
    l = bars["low"].to_numpy(np.float64)
    c = bars["close"].to_numpy(np.float64)
    sp = np.maximum(bars["spread_pips"].to_numpy(np.float64), 0.1)
    cm = bars["close_time_ms"].to_numpy(np.int64)
    bo, bh, bl, bc, ao, ah, al, ac = _compute_bid_ask_ohlc(o, h, l, c, sp, ps)

    o_hr = core["get_session_hours"](bars, tf_min).astype(np.int8)
    c_hr = bars.index.hour.to_numpy(np.int8)
    c_dow = bars.index.dayofweek.to_numpy(np.int8)
    fri_close, week_end = core["compute_causal_week_end"](cm, c_dow, c_hr)

    n = len(bars)
    if h4_al.empty:
        h4_e20 = np.full(n, np.nan, dtype=np.float64)
        h4_e50 = np.full(n, np.nan, dtype=np.float64)
        h4_e90 = np.full(n, np.nan, dtype=np.float64)
        h4_adx = np.full(n, 20.0, dtype=np.float64)
        h4_atr = np.full(n, 10.0, dtype=np.float64)
    else:
        h4_e20 = h4_al["h4_e20"].to_numpy(np.float64)
        h4_e50 = h4_al["h4_e50"].to_numpy(np.float64)
        h4_e90 = h4_al["h4_e90"].to_numpy(np.float64)
        h4_adx = h4_al["h4_adx14"].to_numpy(np.float64)
        h4_atr = h4_al["h4_atr"].to_numpy(np.float64)

    h4_slope = (h4_e20 - h4_e50) / np.maximum(h4_atr * ps, 1e-9)
    d1_slope = (h4_e20 - h4_e90) / np.maximum(h4_atr * ps, 1e-9)

    return {
        "symbol": symbol,
        "n": n,
        "tf": tf_min,
        "ps": ps,
        "bars": bars,
        "o": o,
        "h": h,
        "l": l,
        "c": c,
        "bo": bo,
        "bh": bh,
        "bl": bl,
        "bc": bc,
        "ao": ao,
        "ah": ah,
        "al": al,
        "ac": ac,
        "sp": sp,
        "cm": cm,
        "o_hr": o_hr,
        "c_hr": c_hr,
        "c_dow": c_dow,
        "fri_close": fri_close,
        "week_end": week_end,
        "h4_e20": h4_e20,
        "h4_e50": h4_e50,
        "h4_e90": h4_e90,
        "h4_ema20": h4_e20,
        "h4_ema50": h4_e50,
        "h4_ema90": h4_e90,
        "h4_adx14": h4_adx,
        "h4_atr14": h4_atr,
        "h4_atr": h4_atr,
        "h4_slope": h4_slope,
        "d1_slope": d1_slope,
        "h4_bull": np.isfinite(h4_e50) & (h4_e20 > h4_e50),
        "h4_bear": np.isfinite(h4_e50) & (h4_e20 < h4_e50),
        "h4_not_strong_bear": np.isfinite(h4_slope) & (h4_slope >= -0.7),
        "h4_not_strong_bull": np.isfinite(h4_slope) & (h4_slope <= 0.7),
        "d1_bull": np.isfinite(h4_e90) & (h4_e20 > h4_e90),
        "d1_bear": np.isfinite(h4_e90) & (h4_e20 < h4_e90),
        "d1_not_runaway_bear": np.isfinite(d1_slope) & (d1_slope >= -1.1),
        "d1_not_runaway_bull": np.isfinite(d1_slope) & (d1_slope <= 1.1),
        "atr_rel": atr_rel_arr,
        "er20": core["er"](c, 20),
    }


def build_symbol_m15_bundle(
    symbol: str,
    m15_bars: pd.DataFrame,
    pip_size: float,
) -> Dict[str, Any]:
    """
    Builds a strictly causal multi-TF M15/H1/H4 context bundle for one symbol
    at the latest closed M15 bar (`t_now_close`), trimming all resampled HTF
    bars at `<= t_now_close` so partial forming HTF buckets can never leak.
    """
    if m15_bars is None or m15_bars.empty:
        return {}

    core = _load_core_modules()
    sym = str(symbol).upper().replace(".0", "")
    ps = float(pip_size)

    bars = m15_bars.copy()
    if not isinstance(bars.index, pd.DatetimeIndex):
        bars.index = pd.to_datetime(bars["close_time_ms"], unit="ms")
    if bars.index.tz is not None:
        bars.index = bars.index.tz_convert("UTC").tz_localize(None)
    bars.index = bars.index.as_unit("ms")
    bars = bars.sort_index()
    if "close_time_ms" not in bars.columns:
        bars["close_time_ms"] = bars.index.asi8.astype(np.int64)

    t_now_close = bars.index[-1]
    t_now_close_ms = int(bars["close_time_ms"].iloc[-1])
    t_prev_close_ms = int(bars["close_time_ms"].iloc[-2]) if len(bars) >= 2 else (t_now_close_ms - 900_000)

    # Resample H1 and strictly trim partial forming bucket (> t_now_close)
    h1 = core["resample_causal_bars"](bars, 60, ps)
    if not h1.empty:
        h1 = h1[h1.index <= t_now_close]
    if not h1.empty:
        h1_h = h1["high"].to_numpy(np.float64)
        h1_l = h1["low"].to_numpy(np.float64)
        h1_c = h1["close"].to_numpy(np.float64)
        h1_a14 = core["atr"](h1_h, h1_l, h1_c, 14)
        h1_a50 = core["atr"](h1_h, h1_l, h1_c, 50)
        h1_rel_df = pd.DataFrame(
            {"atr_rel": h1_a14 / np.maximum(h1_a50, 1e-9)},
            index=h1.index,
        )
        atr_rel_m15 = core["align_htf_to_ltf"](bars, h1_rel_df)["atr_rel"].fillna(1.0).to_numpy(np.float64)
    else:
        h1_rel_df = pd.DataFrame()
        atr_rel_m15 = np.ones(len(bars), dtype=np.float64)

    # Resample H4 and strictly trim partial forming bucket (> t_now_close)
    h4 = core["resample_causal_bars"](bars, 240, ps)
    if not h4.empty:
        h4 = h4[h4.index <= t_now_close]
    if not h4.empty:
        h4_h = h4["high"].to_numpy(np.float64)
        h4_l = h4["low"].to_numpy(np.float64)
        h4_c = h4["close"].to_numpy(np.float64)
        h4_df = pd.DataFrame(
            {
                "h4_e20": core["ema"](h4_c, 20),
                "h4_e50": core["ema"](h4_c, 50),
                "h4_e90": core["ema"](h4_c, 90),
                "h4_adx14": core["adx"](h4_h, h4_l, h4_c, 14),
                "h4_atr": np.maximum(core["atr"](h4_h, h4_l, h4_c, 14) / ps, 3.0),
            },
            index=h4.index,
        )
        h4_al_m15 = core["align_htf_to_ltf"](bars, h4_df)
    else:
        h4_df = pd.DataFrame()
        h4_al_m15 = pd.DataFrame()

    m15_ctx = _build_ctx_from_bars(sym, bars, 15, ps, atr_rel_m15, h4_al_m15, core)

    return {
        "symbol": sym,
        "pip_size": ps,
        "m15_bars": bars,
        "t_now_close": t_now_close,
        "t_now_close_ms": t_now_close_ms,
        "t_prev_close_ms": t_prev_close_ms,
        "h1": h1,
        "h4": h4,
        "h1_rel_df": h1_rel_df,
        "h4_df": h4_df,
        "m15_ctx": m15_ctx,
        "tf_ctx_cache": {},
        "ind_cache": {},
        "comp_cache": {},
    }


def _get_tf_ctx(sym_bundle: Dict[str, Any], tf_min: int, core: Dict[str, Any]) -> Dict[str, Any]:
    """Retrieves or builds a causally trimmed context for `tf_min` (`15, 60, 120, 180, 240`)."""
    tf = int(tf_min)
    if tf == 15:
        return sym_bundle["m15_ctx"]

    cache: Dict[int, Dict[str, Any]] = sym_bundle["tf_ctx_cache"]
    if tf in cache:
        return cache[tf]

    m15_bars: pd.DataFrame = sym_bundle["m15_bars"]
    t_now_close = sym_bundle["t_now_close"]
    ps = float(sym_bundle["pip_size"])
    sym = str(sym_bundle["symbol"])

    bars_k = core["resample_causal_bars"](m15_bars, timeframe_min=tf, pip_size=ps)
    if not bars_k.empty:
        bars_k = bars_k[bars_k.index <= t_now_close]

    if bars_k.empty:
        ctx_k = {
            "symbol": sym,
            "n": 0,
            "tf": tf,
            "ps": ps,
            "bars": bars_k,
            "cm": np.empty(0, dtype=np.int64),
        }
        cache[tf] = ctx_k
        return ctx_k

    h1_rel_df: pd.DataFrame = sym_bundle["h1_rel_df"]
    if h1_rel_df.empty:
        atr_rel_k = np.ones(len(bars_k), dtype=np.float64)
    elif tf == 60:
        atr_rel_k = h1_rel_df["atr_rel"].reindex(bars_k.index).fillna(1.0).to_numpy(np.float64)
    else:
        atr_rel_k = core["align_htf_to_ltf"](bars_k, h1_rel_df)["atr_rel"].fillna(1.0).to_numpy(np.float64)

    h4_df: pd.DataFrame = sym_bundle["h4_df"]
    if h4_df.empty:
        h4_al_k = pd.DataFrame()
    elif tf == 240:
        h4_al_k = h4_df.reindex(bars_k.index)
    else:
        h4_al_k = core["align_htf_to_ltf"](bars_k, h4_df)

    ctx_k = _build_ctx_from_bars(sym, bars_k, tf, ps, atr_rel_k, h4_al_k, core)
    cache[tf] = ctx_k
    return ctx_k


def _get_family_ind(
    sym_bundle: Dict[str, Any],
    tf_min: int,
    fam: str,
    core: Dict[str, Any],
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Returns `(ctx_k, ind)` with `ind` cached per `(tf_min, resolved_family_code)`."""
    ctx_k = _get_tf_ctx(sym_bundle, tf_min, core)
    fam_code = core["resolve_family_code"](fam)
    cache_key = (int(tf_min), fam_code)
    ind_cache: Dict[Tuple[int, str], Dict[str, Any]] = sym_bundle["ind_cache"]
    if cache_key not in ind_cache:
        ind_cache[cache_key] = core["precompute_family_indicators"](fam_code, ctx_k)
    return ctx_k, ind_cache[cache_key]


def _compute_sl_tp_atr_last(
    params: Dict[str, Any],
    ind: Dict[str, Any],
    symbol: str,
    tf_min: int,
    ps: float,
    core: Dict[str, Any],
) -> Tuple[float, float, float]:
    """Computes `(sl_pips, tp_pips, ent_atr_px)` at bar `n - 1` matching `intraday_families_10yr.py`."""
    if params.get("sizing_mode") == "atr_norm":
        max_sl_p = 220.0
    else:
        max_sl_p = core["max_sl_pips_for_symbol"](symbol, max_risk_usd=float(params.get("risk_usd", 85.0)))
    min_sl = 5.0 if int(tf_min) <= 10 else 7.0
    atr_pips_last = float(ind["atr14_pips"][-1])
    if not np.isfinite(atr_pips_last):
        atr_pips_last = 12.0
    sl_pips = float(np.clip(atr_pips_last * float(params["sl_m"]), min_sl, max_sl_p))
    tp_pips = float(np.clip(atr_pips_last * float(params["tp_m"]), min_sl * 1.5, max_sl_p * 3.2))

    atr_px_last = float(ind["atr14"][-1])
    ent_atr = atr_px_last if np.isfinite(atr_px_last) else (12.0 * ps)
    return sl_pips, tp_pips, ent_atr


def _weekend_rollover_reason(roll_flat: int, fri_c: int, wk_e: int, c_hr: int) -> str:
    """Checks Friday close, weekend/gap boundary, or rollover flat condition."""
    if roll_flat >= 0:
        if fri_c == 1:
            return "DYNAMIC_EXIT_FRIDAY_FLAT"
        if wk_e == 1:
            return "DYNAMIC_EXIT_WEEKEND_FLAT"
    if roll_flat == 1 and c_hr >= 20:
        return "DYNAMIC_EXIT_ROLLOVER_FLAT"
    return ""


def _parse_open_trade_meta(open_trade_meta: Dict[str, Any]) -> Tuple[Dict[str, Any], float, int]:
    """Extracts `(exit_state, entry_price, sim_pos)` cleanly from `open_trade_meta`."""
    meta = dict(open_trade_meta)
    if "v5_exit_state" not in meta and isinstance(meta.get("metadata_json"), str):
        try:
            parsed = json.loads(meta["metadata_json"] or "{}")
            if isinstance(parsed, dict) and "v5_exit_state" in parsed:
                meta["v5_exit_state"] = parsed["v5_exit_state"]
        except Exception:
            pass
    exit_state = copy.deepcopy(dict(meta.get("v5_exit_state") or {}))
    entry_price = float(meta.get("entry_price", 0.0) or 0.0)
    dir_raw = meta.get("direction", "BUY")
    sim_pos = 1 if (dir_raw == 1 or str(dir_raw).upper() == "BUY") else -1
    return exit_state, entry_price, sim_pos


def _check_loss_cooldown_blocked(
    ctx_k: Dict[str, Any],
    loss_cd: int,
    last_loss_bar_ms: Optional[int],
) -> bool:
    """Checks `loss_cd` bar cooldown with `week_end` reset matching `build_dynamic_exit_signals_v3`."""
    if loss_cd <= 0 or last_loss_bar_ms is None or int(last_loss_bar_ms) <= 0:
        return False
    cm = ctx_k["cm"]
    after_mask = cm > int(last_loss_bar_ms)
    bars_after = int(np.sum(after_mask))
    if bars_after >= loss_cd:
        return False
    if bars_after > 0 and bool(np.any(ctx_k["week_end"][after_mask] == 1)):
        return False
    return True


def _is_htf_bar_closed_now(ctx_k: Dict[str, Any], sym_bundle: Dict[str, Any]) -> bool:
    """
    Returns True if `ctx_k`'s latest completed HTF bar closed within `(t_prev_close_ms, t_now_close_ms]`.
    Handles both exact bar-close boundaries and partial Friday-close buckets entering on Sunday reopen.
    """
    if int(ctx_k.get("n", 0)) <= 0:
        return False
    cm_last = int(ctx_k["cm"][-1])
    t_now_ms = int(sym_bundle["t_now_close_ms"])
    t_prev_ms = int(sym_bundle.get("t_prev_close_ms", t_now_ms - 900_000))
    return t_prev_ms < cm_last <= t_now_ms


def _eval_single_open_trade(
    strat_cfg: Dict[str, Any],
    sym_bundle: Dict[str, Any],
    open_trade_meta: Dict[str, Any],
    core: Dict[str, Any],
) -> Dict[str, Any]:
    """Evaluates dynamic exit conditions for an open single-family position."""
    tf_min = int(strat_cfg["tf_min"])
    fam = str(strat_cfg["family_code"])
    params = dict(strat_cfg["params"] or {})
    max_sp = float(strat_cfg["max_spread"])
    symbol = str(strat_cfg["symbol"])
    ps = float(sym_bundle["pip_size"])

    exit_state, entry_price, sim_pos = _parse_open_trade_meta(open_trade_meta)
    ctx_k = _get_tf_ctx(sym_bundle, tf_min, core)
    if not _is_htf_bar_closed_now(ctx_k, sym_bundle):
        return {
            "action": "WAIT_BOUNDARY",
            "signal": 0,
            "sl_pips": 0.0,
            "tp_pips": 0.0,
            "should_exit": False,
            "exit_reason": "",
            "exit_state": exit_state,
        }

    eval_bar_ms = int(ctx_k["cm"][-1])
    if eval_bar_ms <= int(exit_state.get("last_exit_eval_bar", 0)):
        return {
            "action": "NONE",
            "signal": 0,
            "sl_pips": 0.0,
            "tp_pips": 0.0,
            "should_exit": False,
            "exit_reason": "",
            "exit_state": exit_state,
        }

    _, ind = _get_family_ind(sym_bundle, tf_min, fam, core)
    _, el, ex_s, _ = core["compute_family_raw_entries"](fam, ind, params, max_sp)
    ex_mode = str(exit_state.get("exit_mode", params.get("exit_mode", "tp_time")))
    el_use, ex_use, stale_def, ratch_def, trail_def, be_def = core["_exit_flags_from_mode"](
        ex_mode, el, ex_s, int(ctx_k["n"])
    )

    roll_flat = int(
        exit_state.get(
            "roll_flat",
            int(params["roll_flat"]) if "roll_flat" in params else (1 if tf_min <= 30 else 0),
        )
    )
    exit_state["last_exit_eval_bar"] = eval_bar_ms

    wk_reason = _weekend_rollover_reason(
        roll_flat,
        int(ctx_k["fri_close"][-1]),
        int(ctx_k["week_end"][-1]),
        int(ctx_k["c_hr"][-1]),
    )
    if wk_reason:
        return {
            "action": "NONE",
            "signal": 0,
            "sl_pips": 0.0,
            "tp_pips": 0.0,
            "should_exit": True,
            "exit_reason": wk_reason,
            "exit_state": exit_state,
        }

    bars_held = int(exit_state.get("bars_held", 0)) + 1
    exit_state["bars_held"] = bars_held

    max_hold = int(exit_state.get("max_hold", max(5, int(params["max_hold"]))))
    stale = int(exit_state.get("stale", stale_def))
    ratchet = int(exit_state.get("ratchet", ratch_def))
    trail_m = float(exit_state.get("trail", trail_def))
    be_trig = float(exit_state.get("be_trig", be_def))
    adv_cut = float(exit_state.get("adv_cut", params.get("adv_cut", 0.0)))
    prog_lock = int(exit_state.get("prog_lock", params.get("prog_lock", 0)))
    ent_atr = float(exit_state.get("ent_atr", 0.0))
    if ent_atr <= 0.0 and np.isfinite(ind["atr14"][-1]):
        ent_atr = float(ind["atr14"][-1])
        exit_state["ent_atr"] = ent_atr

    exit_reason = ""
    if entry_price > 0.0:
        comm_p, _ = core["get_friction_pips"](symbol)
        comm_px = float(comm_p) * ps

        fav_now = float(ctx_k["bh"][-1] - entry_price) if sim_pos == 1 else float(entry_price - ctx_k["al"][-1])
        best_fav = max(float(exit_state.get("best_fav_px", 0.0)), fav_now)
        exit_state["best_fav_px"] = best_fav
        net_now = (
            float(ctx_k["bc"][-1] - entry_price - comm_px)
            if sim_pos == 1
            else float(entry_price - ctx_k["ac"][-1] - comm_px)
        )

        if sim_pos == 1 and int(el_use[-1]) == 1:
            exit_reason = "DYNAMIC_EXIT_INDICATOR"
        elif sim_pos == -1 and int(ex_use[-1]) == 1:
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
            opp_bar = (ctx_k["bc"][-1] < ctx_k["bo"][-1]) if sim_pos == 1 else (ctx_k["ac"][-1] > ctx_k["ao"][-1])
            if opp_bar and net_now <= -adv_cut * ent_atr:
                exit_reason = "DYNAMIC_EXIT_ADVERSE_CUT"

        if not exit_reason and stale > 0 and bars_held == stale and ent_atr > 0.0 and best_fav < 0.30 * ent_atr:
            if net_now <= -0.15 * ent_atr:
                exit_reason = "DYNAMIC_EXIT_STALE_LOSER"

    if not exit_reason and max_hold > 0 and bars_held >= max_hold:
        exit_reason = "DYNAMIC_EXIT_MAX_HOLD"

    return {
        "action": "NONE",
        "signal": 0,
        "sl_pips": 0.0,
        "tp_pips": 0.0,
        "should_exit": bool(exit_reason),
        "exit_reason": exit_reason,
        "exit_state": exit_state,
    }


def _eval_single_entry(
    strat_cfg: Dict[str, Any],
    sym_bundle: Dict[str, Any],
    live_spread_pips: float,
    last_loss_bar_ms: Optional[int],
    core: Dict[str, Any],
) -> Dict[str, Any]:
    """Evaluates new entry signal on bar `n - 1` for a flat single-family strategy."""
    tf_min = int(strat_cfg["tf_min"])
    fam = str(strat_cfg["family_code"])
    params = dict(strat_cfg["params"] or {})
    max_sp = float(strat_cfg["max_spread"])
    symbol = str(strat_cfg["symbol"])
    ps = float(sym_bundle["pip_size"])

    ctx_k = _get_tf_ctx(sym_bundle, tf_min, core)
    if not _is_htf_bar_closed_now(ctx_k, sym_bundle):
        return {
            "action": "WAIT_BOUNDARY",
            "signal": 0,
            "sl_pips": 0.0,
            "tp_pips": 0.0,
            "should_exit": False,
            "exit_reason": "",
            "exit_state": {},
        }

    no_signal = {
        "action": "NONE",
        "signal": 0,
        "sl_pips": 0.0,
        "tp_pips": 0.0,
        "should_exit": False,
        "exit_reason": "",
        "exit_state": {},
    }
    if ctx_k["n"] < 25 or float(live_spread_pips) > max_sp:
        return no_signal

    roll_flat = int(params["roll_flat"]) if "roll_flat" in params else (1 if tf_min <= 30 else 0)
    if (roll_flat >= 0 and (int(ctx_k["fri_close"][-1]) == 1 or int(ctx_k["week_end"][-1]) == 1)) or (
        roll_flat == 1 and int(ctx_k["c_hr"][-1]) >= 20
    ):
        return no_signal

    loss_cd = int(params.get("loss_cd", 0))
    if _check_loss_cooldown_blocked(ctx_k, loss_cd, last_loss_bar_ms):
        return no_signal

    _, ind = _get_family_ind(sym_bundle, tf_min, fam, core)
    es, el, ex_s, _ = core["compute_family_raw_entries"](fam, ind, params, max_sp)
    sig_val = int(es[-1])
    if sig_val not in (1, -1):
        return no_signal

    ex_mode = str(params.get("exit_mode", "tp_time"))
    _, _, stale, ratchet, trail_m, be_trig = core["_exit_flags_from_mode"](ex_mode, el, ex_s, int(ctx_k["n"]))
    sl_pips, tp_pips, ent_atr = _compute_sl_tp_atr_last(params, ind, symbol, tf_min, ps, core)
    eval_bar_ms = int(ctx_k["cm"][-1])

    exit_state = {
        "is_composite": False,
        "active_component_idx": -1,
        "active_family": str(fam).upper(),
        "tf_min": tf_min,
        "entry_bar_ms": eval_bar_ms,
        "last_exit_eval_bar": eval_bar_ms,
        "bars_held": 0,
        "best_fav_px": 0.0,
        "ent_atr": ent_atr,
        "exit_mode": ex_mode,
        "max_hold": int(max(5, int(params["max_hold"]))),
        "stale": int(stale),
        "ratchet": int(ratchet),
        "roll_flat": int(roll_flat),
        "trail": float(trail_m),
        "be_trig": float(be_trig),
        "adv_cut": float(params.get("adv_cut", 0.0)),
        "prog_lock": int(params.get("prog_lock", 0)),
        "loss_cd": loss_cd,
    }
    return {
        "action": "BUY" if sig_val == 1 else "SELL",
        "signal": sig_val,
        "sl_pips": sl_pips,
        "tp_pips": tp_pips,
        "should_exit": False,
        "exit_reason": "",
        "exit_state": exit_state,
    }


def _eval_component_on_bar(
    sym_bundle: Dict[str, Any],
    comp_spec: Dict[str, Any],
    max_sp: float,
    symbol: str,
    ps: float,
    core: Dict[str, Any],
) -> Dict[str, Any]:
    """Evaluates a single composite component on its native TF bar, caching on `sym_bundle`."""
    tf_k = int(comp_spec["tf"])
    fam_k = str(comp_spec["family"]).upper()
    p_k = dict(comp_spec["params"])
    cache_key = (tf_k, fam_k, json.dumps(p_k, sort_keys=True), round(float(max_sp), 4))
    comp_cache: Dict[Tuple[int, str, str, float], Dict[str, Any]] = sym_bundle["comp_cache"]
    if cache_key in comp_cache:
        return comp_cache[cache_key]

    t_now_close_ms = int(sym_bundle["t_now_close_ms"])
    ctx_k, ind_k = _get_family_ind(sym_bundle, tf_k, fam_k, core)
    tf_closed_now = bool(ctx_k["n"] > 0 and int(ctx_k["cm"][-1]) == t_now_close_ms)

    es_k, el_k, exs_k, _ = core["compute_family_raw_entries"](fam_k, ind_k, p_k, max_sp)
    ex_mode = str(p_k.get("exit_mode", "tp_time"))
    el_use, ex_use, stale, ratchet, _, _ = core["_exit_flags_from_mode"](ex_mode, el_k, exs_k, int(ctx_k["n"]))

    if tf_closed_now:
        sl_pips, tp_pips, ent_atr = _compute_sl_tp_atr_last(p_k, ind_k, symbol, tf_k, ps, core)
        es_last = int(es_k[-1])
        el_last = int(el_use[-1])
        exs_last = int(ex_use[-1])
    else:
        sl_pips, tp_pips, ent_atr = 15.0, 30.0, 0.0
        es_last, el_last, exs_last = 0, 0, 0

    scale = max(1, tf_k // 15)
    roll_flat = int(p_k["roll_flat"]) if "roll_flat" in p_k else (1 if tf_k <= 30 else 0)
    res = {
        "tf_min": tf_k,
        "tf_closed_now": tf_closed_now,
        "es_last": es_last,
        "el_last": el_last,
        "exs_last": exs_last,
        "sl_pips": sl_pips,
        "tp_pips": tp_pips,
        "ent_atr": ent_atr,
        "exit_mode": ex_mode,
        "mh": int(max(5, int(p_k["max_hold"])) * scale),
        "stale": int(stale * scale),
        "ratchet": int(ratchet),
        "roll_flat": roll_flat,
    }
    comp_cache[cache_key] = res
    return res


def _eval_composite_open_trade(
    strat_cfg: Dict[str, Any],
    sym_bundle: Dict[str, Any],
    open_trade_meta: Dict[str, Any],
    core: Dict[str, Any],
) -> Dict[str, Any]:
    """Evaluates dynamic exit conditions on M15 bar `n - 1` matching `_merge_composite_m15_kernel`."""
    m15_ctx = sym_bundle["m15_ctx"]
    eval_bar_ms = int(sym_bundle["t_now_close_ms"])
    exit_state, entry_price, sim_pos = _parse_open_trade_meta(open_trade_meta)

    if eval_bar_ms <= int(exit_state.get("last_exit_eval_bar", 0)):
        return {
            "action": "NONE",
            "signal": 0,
            "sl_pips": 0.0,
            "tp_pips": 0.0,
            "should_exit": False,
            "exit_reason": "",
            "exit_state": exit_state,
        }

    components: List[Dict[str, Any]] = list(strat_cfg["components"] or [])
    act_k = int(exit_state.get("active_component_idx", 0))
    if act_k < 0 or act_k >= len(components):
        act_k = 0
    comp_spec = components[act_k]
    comp_res = _eval_component_on_bar(
        sym_bundle,
        comp_spec,
        float(strat_cfg["max_spread"]),
        str(strat_cfg["symbol"]),
        float(sym_bundle["pip_size"]),
        core,
    )

    roll_k = int(exit_state.get("roll_flat", comp_res["roll_flat"]))
    exit_state["last_exit_eval_bar"] = eval_bar_ms

    wk_reason = _weekend_rollover_reason(
        roll_k,
        int(m15_ctx["fri_close"][-1]),
        int(m15_ctx["week_end"][-1]),
        int(m15_ctx["c_hr"][-1]),
    )
    if wk_reason:
        return {
            "action": "NONE",
            "signal": 0,
            "sl_pips": 0.0,
            "tp_pips": 0.0,
            "should_exit": True,
            "exit_reason": wk_reason,
            "exit_state": exit_state,
        }

    bars_held = int(exit_state.get("bars_held", 0)) + 1
    exit_state["bars_held"] = bars_held

    mh_k = int(exit_state.get("max_hold", comp_res["mh"]))
    st_b = int(exit_state.get("stale", comp_res["stale"]))
    ratch_k = int(exit_state.get("ratchet", comp_res["ratchet"]))
    ent_atr = float(exit_state.get("ent_atr", 0.0))

    exit_reason = ""
    if entry_price > 0.0:
        ps = float(sym_bundle["pip_size"])
        comm_p, _ = core["get_friction_pips"](str(strat_cfg["symbol"]))
        comm_px = float(comm_p) * ps

        fav_now = float(m15_ctx["bh"][-1] - entry_price) if sim_pos == 1 else float(entry_price - m15_ctx["al"][-1])
        best_fav = max(float(exit_state.get("best_fav_px", 0.0)), fav_now)
        exit_state["best_fav_px"] = best_fav
        net_now = (
            float(m15_ctx["bc"][-1] - entry_price - comm_px)
            if sim_pos == 1
            else float(entry_price - m15_ctx["ac"][-1] - comm_px)
        )

        if sim_pos == 1 and comp_res["el_last"] == 1:
            exit_reason = "DYNAMIC_EXIT_INDICATOR"
        elif sim_pos == -1 and comp_res["exs_last"] == 1:
            exit_reason = "DYNAMIC_EXIT_INDICATOR"
        elif ratch_k == 1 and ent_atr > 0.0:
            if best_fav >= 2.00 * ent_atr:
                if net_now <= 0.55 * best_fav:
                    exit_reason = "DYNAMIC_EXIT_PROFIT_RATCHET"
            elif best_fav >= 1.25 * ent_atr:
                if net_now <= 0.15 * ent_atr:
                    exit_reason = "DYNAMIC_EXIT_BE_RATCHET"

        if not exit_reason and st_b > 0 and bars_held == st_b and ent_atr > 0.0 and best_fav < 0.30 * ent_atr:
            if net_now <= -0.15 * ent_atr:
                exit_reason = "DYNAMIC_EXIT_STALE_LOSER"

    if not exit_reason and mh_k > 0 and bars_held >= mh_k:
        exit_reason = "DYNAMIC_EXIT_MAX_HOLD"

    return {
        "action": "NONE",
        "signal": 0,
        "sl_pips": 0.0,
        "tp_pips": 0.0,
        "should_exit": bool(exit_reason),
        "exit_reason": exit_reason,
        "exit_state": exit_state,
    }


def _eval_composite_entry(
    strat_cfg: Dict[str, Any],
    sym_bundle: Dict[str, Any],
    live_spread_pips: float,
    core: Dict[str, Any],
) -> Dict[str, Any]:
    """Evaluates composite entry signal across `components[0..K-1]` on M15 bar `n - 1`."""
    m15_ctx = sym_bundle["m15_ctx"]
    max_sp = float(strat_cfg["max_spread"])
    symbol = str(strat_cfg["symbol"])
    ps = float(sym_bundle["pip_size"])
    eval_bar_ms = int(sym_bundle["t_now_close_ms"])

    no_signal = {
        "action": "NONE",
        "signal": 0,
        "sl_pips": 0.0,
        "tp_pips": 0.0,
        "should_exit": False,
        "exit_reason": "",
        "exit_state": {},
    }
    if m15_ctx["n"] < 25 or float(live_spread_pips) > max_sp:
        return no_signal
    if int(m15_ctx["fri_close"][-1]) != 0 or int(m15_ctx["week_end"][-1]) != 0:
        return no_signal

    c_hr_now = int(m15_ctx["c_hr"][-1])
    components: List[Dict[str, Any]] = list(strat_cfg["components"] or [])

    for k, comp_spec in enumerate(components):
        comp_res = _eval_component_on_bar(sym_bundle, comp_spec, max_sp, symbol, ps, core)
        if not comp_res["tf_closed_now"]:
            continue
        if comp_res["roll_flat"] == 1 and c_hr_now >= 20:
            continue
        sig_val = int(comp_res["es_last"])
        if sig_val in (1, -1):
            exit_state = {
                "is_composite": True,
                "active_component_idx": int(k),
                "active_family": str(comp_spec.get("family", "")).upper(),
                "tf_min": int(comp_res["tf_min"]),
                "entry_bar_ms": eval_bar_ms,
                "last_exit_eval_bar": eval_bar_ms,
                "bars_held": 0,
                "best_fav_px": 0.0,
                "ent_atr": float(comp_res["ent_atr"]),
                "exit_mode": comp_res["exit_mode"],
                "max_hold": int(comp_res["mh"]),
                "stale": int(comp_res["stale"]),
                "ratchet": int(comp_res["ratchet"]),
                "roll_flat": int(comp_res["roll_flat"]),
            }
            return {
                "action": "BUY" if sig_val == 1 else "SELL",
                "signal": sig_val,
                "sl_pips": float(comp_res["sl_pips"]),
                "tp_pips": float(comp_res["tp_pips"]),
                "should_exit": False,
                "exit_reason": "",
                "exit_state": exit_state,
            }

    return no_signal


def evaluate_v5_strategy_on_bar(
    strat_cfg: Dict[str, Any],
    sym_bundle: Dict[str, Any],
    live_spread_pips: float,
    open_trade_meta: Optional[Dict[str, Any]] = None,
    last_loss_bar_ms: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Evaluates a certified v5.0 strategy (single-family or composite) on the latest
    closed bar inside `sym_bundle`.

    When `open_trade_meta` is provided, manages dynamic exits idempotently per closed
    bar (`should_exit`, `exit_reason`, updated `exit_state`). When `open_trade_meta`
    is `None`, evaluates bar `n - 1` for new entries (`BUY` / `SELL` / `NONE` / `WAIT_BOUNDARY`).
    """
    if not sym_bundle or "m15_ctx" not in sym_bundle or sym_bundle["m15_ctx"].get("n", 0) == 0:
        return {
            "action": "NONE",
            "signal": 0,
            "sl_pips": 0.0,
            "tp_pips": 0.0,
            "should_exit": False,
            "exit_reason": "",
            "exit_state": dict(open_trade_meta.get("v5_exit_state") or {}) if open_trade_meta else {},
        }

    if str(strat_cfg.get("symbol", "")).upper().replace(".0", "") == "USDJPY":
        return {
            "action": "NONE",
            "signal": 0,
            "sl_pips": 0.0,
            "tp_pips": 0.0,
            "should_exit": False,
            "exit_reason": "",
            "exit_state": dict(open_trade_meta.get("v5_exit_state") or {}) if open_trade_meta else {},
        }

    core = _load_core_modules()
    if bool(strat_cfg.get("is_composite")):
        if open_trade_meta is not None:
            return _eval_composite_open_trade(strat_cfg, sym_bundle, open_trade_meta, core)
        return _eval_composite_entry(strat_cfg, sym_bundle, live_spread_pips, core)

    if open_trade_meta is not None:
        return _eval_single_open_trade(strat_cfg, sym_bundle, open_trade_meta, core)
    return _eval_single_entry(strat_cfg, sym_bundle, live_spread_pips, last_loss_bar_ms, core)
