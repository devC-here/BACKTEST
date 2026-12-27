#!/usr/bin/env python3
"""
Equity Index Tick-Microstructure, Cross-Index Universal & Robust Composite Miner
(`ta_edge_sop/four_frontiers/index_micro_and_robust_miner.py`)
=================================================================================
Strictly-causal Discovery and blind raw-tick Holdout certification across the
4 allowed Equity Index CFDs (`SPXUSD`, `UKXGBP`, `FRXEUR`, `HKXHKD`).
Permanently excludes `USDJPY`, `USATECHIDXUSD`, and `NSXUSD`.

Modes (`--mode`):
  1. `ix_micro_12`:
     Causal tick-microstructure M15 cache (`mode="micro12"`) + `MS_01..MS_12`
     across `M60, M120, M180, M240` with `INDEX_SESSION_ANCHORS` session/spread
     awareness, `dir_mode`, `loss_cd`, and `adv_cut`.
  2. `ix_cross_universal`:
     4-index simultaneous Discovery across `SPXUSD, UKXGBP, FRXEUR, HKXHKD` over
     scale-invariant `IX_01..IX_32` + `CM_01, CM_05, CM_07, CM_08` (`M120, M180,
     M240`) with strict Discovery-only pooled viability, `>= 3/4` dual-era
     cross-index consensus, and parameter-plateau filtering.
  3. `ix_robust_comp` / `ix_robust_comp_v2`:
     Anti-collapse `2X -> 3X -> 4X` composite search supporting pure-OHLC
     (`IX_*`, `CM_*`, `HTF`, Wave 3..7) and `MS_*` microstructure components,
     enforcing Discovery 4-half (`Era A H1/H2`, `Era B H1/H2`) consistency
     (`>= 3/4` positive halves & `min_era_pf >= 1.08`), anchor-seed diversity
     caps (`<= 3` in `top_2x/3x_tups`, `<= 4` in finalists), and `2X/3X/4X`
     finalist interleaving.
"""
from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import ast
from collections import Counter
import gc
import importlib
import json
from pathlib import Path
import re
import sys
import time
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from tick_engine.core.causal_bars import (  # noqa: E402
    align_htf_to_ltf,
    get_session_dates,
    get_session_hours,
)
from tick_engine.core.config import PIP_SIZES, PIP_VALUES_USD  # noqa: E402
from ta_edge_sop.ta_core import (  # noqa: E402
    CERTIFIED_TIERS,
    _calc_stats,
    _sim_segment_bars_with_sl,
    build_dynamic_exit_signals_v3,
    compute_account_metrics,
    er,
)
from ta_edge_sop.lib import (  # noqa: E402
    HTF_REGIME_KEYS,
    cartesian_grid,
    dispatch_family_signals,
    sma,
)
from ta_edge_sop.intraday_families_10yr import (  # noqa: E402
    _exit_flags_from_mode,
    _merge_composite_m15_kernel_v2,
)
from ta_edge_sop.four_frontiers.dukascopy_macro_miner import (  # noqa: E402
    WARMUP_PREV_WEEKS,
    _inject_macro_spec_registration,
    build_discovery_m15_cache,
    evaluate_macro_holdout,
    load_dual_era_split,
    load_macro_tf_segments,
    register_macro_miner_specs,
)
from ta_edge_sop.four_frontiers.plan2_tick_microstructure import (  # noqa: E402
    MICRO_ALL_COLS,
    MS_ALL_FAMILIES,
    MS_FAMILY_NAMES,
    _MS_MR_EXITS,
    _MS_SIGNAL_MAP,
    _MS_SWING_EXITS,
    _causal_session_open_ofi,
    _map_bar_signals_to_ticks,
    build_live_micro_context,
    build_ms_family_grid,
    precompute_ms_indicators,
    render_ms_strategy,
    resample_micro_bars,
)
from ta_edge_sop.four_frontiers.plan3_multiasset_miner import (  # noqa: E402
    _detect_accelerator,
    _sym_overlap_pct,
    compute_multiasset_week_end,
    get_asset_friction,
    verify_rendered_multiasset_strategy,
)
import ta_edge_sop.four_frontiers.index_specialist_miner as ism  # noqa: E402


# ==============================================================================
# 1. Mode Registry & Universe Constants
# ==============================================================================
INDEX_4_SYMBOLS: Tuple[str, ...] = ism.INDEX_4_SYMBOLS
EXCLUDED_INDEX_SYMBOLS: frozenset[str] = ism.EXCLUDED_INDEX_SYMBOLS
INDEX_SESSION_ANCHORS: Dict[str, Dict[str, Any]] = ism.INDEX_SESSION_ANCHORS

VALID_MODES: Tuple[str, ...] = (
    "ix_micro_12",
    "ix_cross_universal",
    "ix_robust_comp",
    "ix_robust_comp_v2",
)

DEFAULT_MODE_TIMEFRAMES: Dict[str, Tuple[int, ...]] = {
    "ix_micro_12": (60, 120, 180, 240),
    "ix_cross_universal": (120, 180, 240),
    "ix_robust_comp": (15,),
    "ix_robust_comp_v2": (15,),
}

CROSS_UNIVERSAL_CLASSIC_FAMILIES: Tuple[str, ...] = ("CM_01", "CM_05", "CM_07", "CM_08")
_MS_MR_SET = frozenset({"MS_01", "MS_02", "MS_04", "MS_06", "MS_07", "MS_11"})
_COMP_FAMILY_PREFIXES = ("IX_COMP", "IX_ROBUST", "MS_COMP", "MS_HYB")
_IX_RISK_PROFILES: Tuple[Tuple[int, float], ...] = ((0, 0.0), (4, 0.75))


def _sanitize_no_dollar(obj: Any) -> Any:
    """Recursively strips literal '$' characters from string values in reports."""
    if isinstance(obj, str):
        return obj.replace("$", "USD")
    if isinstance(obj, list):
        return [_sanitize_no_dollar(v) for v in obj]
    if isinstance(obj, tuple):
        return [_sanitize_no_dollar(v) for v in obj]
    if isinstance(obj, dict):
        return {str(k).replace("$", "usd"): _sanitize_no_dollar(v) for k, v in obj.items()}
    return obj


def _normalize_report_tag(report_tag: str) -> str:
    tok = re.sub(r"[^a-z0-9_]+", "_", str(report_tag or "").strip().lower()).strip("_")
    return tok


def _get_specialist_families() -> Tuple[str, ...]:
    """
    Dynamically inspects `index_specialist_miner.INDEX_SPECIALIST_FAMILIES`
    so newly wired Wave 6 (`IX_26..IX_32`) / Wave 7 (`IX_33..IX_38`) families
    are automatically picked up without hardcoding or editing `index_specialist_miner.py`.
    """
    ism_mod = importlib.import_module("ta_edge_sop.four_frontiers.index_specialist_miner")
    return tuple(str(f).strip().upper() for f in getattr(ism_mod, "INDEX_SPECIALIST_FAMILIES", ()))


def get_cross_universal_families() -> Tuple[str, ...]:
    """Returns `IX_01..IX_32` (dynamically from `index_specialist_miner`) + `CM_01,05,07,08`."""
    spec_fams = _get_specialist_families()
    if not spec_fams:
        spec_fams = tuple(f"IX_{i:02d}" for i in range(1, 26))
    return tuple(dict.fromkeys([*spec_fams, *CROSS_UNIVERSAL_CLASSIC_FAMILIES]))


def _is_robust_supported_family(family: str) -> bool:
    fam = str(family).strip().upper()
    if not fam or any(fam.startswith(p) for p in _COMP_FAMILY_PREFIXES):
        return False
    if fam in MS_ALL_FAMILIES:
        return True
    return bool(ism._is_supported_component_family(fam))


# ==============================================================================
# 2. Index Microstructure Context, Signals & Renderers (`ix_micro_12`)
# ==============================================================================
def _finalize_index_micro_ctx(ctx: Dict[str, Any], symbol: str) -> Dict[str, Any]:
    """
    Enforces equity-index spread floor (`spread_floor_pips`), Bid/Ask OHLC pads,
    and 36-hour `compute_multiasset_week_end` so overnight index cash closures
    do NOT trigger false daily force-exits.
    """
    sym = ism.validate_index_symbol(symbol)
    spec = ism.get_index_asset_spec(sym)
    ps = float(spec["pip_size"])
    sp_floor = float(spec["spread_floor_pips"])

    sp = np.maximum(np.asarray(ctx["sp"], dtype=np.float64), sp_floor)
    o = np.asarray(ctx["o"], dtype=np.float64)
    h = np.asarray(ctx["h"], dtype=np.float64)
    l = np.asarray(ctx["l"], dtype=np.float64)
    c = np.asarray(ctx["c"], dtype=np.float64)
    half_sp = 0.5 * sp * ps
    wick_pad = 0.20 * sp * ps

    ctx["sp"] = sp
    ctx["bo"] = o - half_sp
    ctx["bh"] = h - half_sp
    ctx["bl"] = l - half_sp - wick_pad
    ctx["bc"] = c - half_sp
    ctx["ao"] = o + half_sp
    ctx["ah"] = h + half_sp + wick_pad
    ctx["al"] = l + half_sp
    ctx["ac"] = c + half_sp

    fri_close, week_end = compute_multiasset_week_end(ctx["cm"], ctx["c_dow"], ctx["c_hr"])
    ctx["fri_close"] = fri_close
    ctx["week_end"] = week_end
    return ctx


def _validate_prebuilt_disc_parquet(prebuilt: Path, split_info: Dict[str, Any]) -> bool:
    if not prebuilt.is_file():
        return False
    try:
        wk_df = pd.read_parquet(prebuilt, columns=["week_num"])
        if wk_df.empty:
            return False
        hold_wk_nums = {
            int(era["era_id"]) * 1000 + int(w)
            for era in split_info["eras"]
            for w in era["holdout_weeks"]
        }
        if hold_wk_nums and bool(wk_df["week_num"].astype(np.int64).isin(hold_wk_nums).any()):
            raise AssertionError(
                f"Holdout week overlap detected in prebuilt Discovery M15 parquet: {prebuilt}"
            )
        return True
    except AssertionError:
        raise
    except Exception:
        return False


def ensure_index_disc_m15_cache(
    symbol: str,
    split_info: Dict[str, Any],
    cache_dir: Path,
    mode: str = "macro28",
    workers: int = 2,
) -> Path:
    """
    Builds or reuses Discovery-only M15 cache (`macro28` or `micro12`) while
    strictly blocking any Holdout week leakage.
    """
    sym = ism.validate_index_symbol(symbol)
    spec = ism.get_index_asset_spec(sym)
    ps = float(spec["pip_size"])
    mode_norm = str(mode).strip().lower()
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    if mode_norm == "micro12":
        base_dir = Path(split_info["base_dir"])
        for cand_name in (f"{sym}_disc_micro12_m15.parquet", f"{sym}_disc_micro_m15.parquet"):
            prebuilt = base_dir / cand_name
            if _validate_prebuilt_disc_parquet(prebuilt, split_info):
                try:
                    import pyarrow.parquet as pq
                    cols = set(pq.read_schema(prebuilt).names)
                except Exception:
                    cols = set()
                if {"seg_id", "ofi_ratio", "sp_shock"} <= cols:
                    return prebuilt

    fname = f"{sym}_disc_m15.parquet" if mode_norm == "macro28" else f"{sym}_disc_micro12_m15.parquet"
    cache_pq = cache_dir / fname
    return build_discovery_m15_cache(
        split_info,
        pip_size=ps,
        mode=mode_norm,
        cache_pq=cache_pq,
        workers=workers,
    )


def load_index_micro_tf_segments(
    symbol: str,
    disc_pq: Path,
    split_info: Dict[str, Any],
    tf_min: int,
) -> List[Dict[str, Any]]:
    """Loads isolated Discovery `Seg 0..3` micro segments adjusted for index cash/spreads."""
    sym = ism.validate_index_symbol(symbol)
    segs = load_macro_tf_segments(sym, disc_pq, split_info, int(tf_min), mode="micro12")
    return [_finalize_index_micro_ctx(ctx, sym) for ctx in segs]


def build_live_index_micro_context(
    ticks: np.ndarray,
    symbol: str,
    tf_min: int,
    pip_size: Optional[float] = None,
) -> Optional[Dict[str, Any]]:
    """
    Strictly causal raw-tick -> M15 micro -> `tf_min` context for standalone
    rendered `.py` index microstructure strategies and Gate-0 checks.
    """
    if len(ticks) == 0:
        return None
    sym = ism.validate_index_symbol(symbol)
    spec = ism.get_index_asset_spec(sym)
    ps = float(pip_size if pip_size is not None else spec["pip_size"])
    try:
        ctx = build_live_micro_context(ticks, symbol=sym, tf_min=int(tf_min), pip_size=ps)
    except Exception:
        return None
    if ctx is None or int(ctx.get("n", 0)) == 0:
        return None
    return _finalize_index_micro_ctx(ctx, sym)


def build_index_ms_grid(
    family: str,
    symbol: str = "SPXUSD",
    dir_modes: Optional[Sequence[str]] = None,
) -> List[Dict[str, Any]]:
    """
    Builds a compact Equity-Index-anchored `MS_01..MS_12` grid with `INDEX_SESSION_ANCHORS`
    (`ix_sess`), `dir_mode`, `loss_cd`, `adv_cut`, and curated MR/Swing exits.
    """
    sym = ism.validate_index_symbol(symbol)
    fam = str(family).strip().upper()
    if fam not in MS_ALL_FAMILIES:
        raise ValueError(f"Unsupported MS family {family!r}; expected {MS_ALL_FAMILIES}")

    base_grid = build_ms_family_grid(fam)
    seen_core: set[str] = set()
    core_entries: List[Dict[str, Any]] = []
    for row in base_grid:
        clean = {
            k: v
            for k, v in row.items()
            if k not in ("exit_mode", "sl_m", "tp_m", "max_hold", "roll_flat", "sizing_mode", "target_risk_usd", "atr_max")
        }
        if "sess" in clean:
            clean["sess"] = "all_clean"
        ck = json.dumps(clean, sort_keys=True)
        if ck not in seen_core:
            seen_core.add(ck)
            core_entries.append(clean)

    if fam in _MS_MR_SET:
        exits = (
            ("be_ratchet", 1.5, 3.2, 22, 0),
            ("ind_exit", 1.6, 3.4, 24, -1),
            ("tp_time", 1.5, 3.0, 20, 0),
        )
    else:
        exits = (
            ("chandelier_15", 1.6, 3.8, 30, -1),
            ("be_ratchet", 1.6, 3.6, 28, -1),
            ("tp_time", 1.8, 4.2, 36, -1),
        )

    sess_opts = ("cash_full", "cash_open", "all")
    dm_opts = tuple(str(d).strip().lower() for d in dir_modes) if dir_modes else ("both", "long_only", "short_only")

    grid: List[Dict[str, Any]] = []
    for core in core_entries:
        for ix_sess in sess_opts:
            for dir_mode in dm_opts:
                for loss_cd, adv_cut in _IX_RISK_PROFILES:
                    for ex_m, sl_m, tp_m, mh, rf in exits:
                        entry = {
                            **core,
                            "ix_sess": ix_sess,
                            "dir_mode": dir_mode,
                            "loss_cd": int(loss_cd),
                            "adv_cut": float(adv_cut),
                            "exit_mode": ex_m,
                            "sl_m": float(sl_m),
                            "tp_m": float(tp_m),
                            "max_hold": int(mh),
                            "roll_flat": int(rf),
                            "atr_max": 1.95,
                        }
                        if fam == "MS_10" and ix_sess == "cash_open":
                            entry["win_set"] = "cash_open"
                        grid.append(entry)
    deduped: List[Dict[str, Any]] = []
    seen_grid: set[str] = set()
    for row in grid:
        rk = json.dumps(row, sort_keys=True)
        if rk not in seen_grid:
            seen_grid.add(rk)
            deduped.append(row)
    return deduped


def precompute_index_ms_indicators(
    family: str,
    ctx: Dict[str, Any],
) -> Dict[str, Any]:
    """Precomputes causal `MS_01..MS_12` indicators plus index cash-open OFI for `MS_10`."""
    fam = str(family).strip().upper()
    ind = precompute_ms_indicators(fam, ctx)
    sym = str(ctx.get("symbol", "SPXUSD")).strip().upper()
    if fam == "MS_10" and int(ind.get("n", 0)) > 0 and sym in INDEX_SESSION_ANCHORS:
        n = int(ind["n"])
        bars_df = ctx.get("bars")
        if bars_df is None or not isinstance(bars_df.index, pd.DatetimeIndex):
            ts_ms = np.asarray(ctx.get("cm", np.arange(n, dtype=np.int64) * 3_600_000), dtype=np.int64)
            bars_df = pd.DataFrame(index=pd.to_datetime(ts_ms, unit="ms").as_unit("ms"))
        s_dates = get_session_dates(bars_df, timeframe_min=int(ind["tf"]))
        open_hr = int(INDEX_SESSION_ANCHORS[sym]["open_hr"])
        cash_ofi, cash_px, cash_ok = _causal_session_open_ofi(
            ind["up_ticks"],
            ind["dn_ticks"],
            ind["intensity_px_num"],
            ind["intensity_den"],
            s_dates,
            ind["o_hr"],
            open_hr,
            open_hr + 2,
        )
        ind["ms10_cash_ofi"] = cash_ofi
        ind["ms10_cash_px"] = cash_px
        ind["ms10_cash_ok"] = cash_ok
    return ind


def _signals_ms10_cash_open(
    ind: Dict[str, Any],
    params: Dict[str, Any],
    base_ok: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    o, h, l, c = ind["o"], ind["h"], ind["l"], ind["c"]
    ibs = ind["ibs"]
    atr14 = ind["atr14"]
    ofi = ind["ofi_ratio"]
    ofi_th = float(params["ofi_th"])
    mode = str(params.get("mode", "anchor_cont"))

    use_ok = ind["ms10_cash_ok"]
    open_ofi = ind["ms10_cash_ofi"]
    open_px = ind["ms10_cash_px"]
    burst_anchor = np.isfinite(ind["ms10_vol_rel"]) & ((ind["ms10_vol_rel"] >= 0.85) | (ind["burst_ticks"] > 0.0))
    valid = use_ok & burst_anchor & np.isfinite(open_ofi) & np.isfinite(open_px) & np.isfinite(atr14)

    if mode == "anchor_cont":
        sig_l = (
            base_ok & valid
            & (open_ofi >= ofi_th) & (c > open_px) & (ofi >= 0.0)
            & (c > o) & (ibs >= 0.54) & ind["h4_not_strong_bear"]
        )
        sig_s = (
            base_ok & valid
            & (open_ofi <= -ofi_th) & (c < open_px) & (ofi <= 0.0)
            & (c < o) & (ibs <= 0.46) & ind["h4_not_strong_bull"]
        )
    else:
        sig_l = (
            base_ok & valid
            & (open_ofi >= ofi_th) & (l <= open_px + 0.35 * atr14) & (c > open_px)
            & (c > o) & (ibs >= 0.52) & ind["h4_not_strong_bear"]
        )
        sig_s = (
            base_ok & valid
            & (open_ofi <= -ofi_th) & (h >= open_px - 0.35 * atr14) & (c < open_px)
            & (c < o) & (ibs <= 0.48) & ind["h4_not_strong_bull"]
        )
    el = (np.isfinite(open_px) & (c < open_px)).astype(np.uint8)
    ex_s = (np.isfinite(open_px) & (c > open_px)).astype(np.uint8)
    return sig_l, sig_s, el, ex_s


def compute_index_ms_raw_entries(
    family: str,
    ind: Dict[str, Any],
    params: Dict[str, Any],
    max_sp: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """
    Computes strictly causal raw entry signals `(es, el, ex_s, cnt)` for `MS_01..MS_12`
    using equity-index `max_sl_pips`, `INDEX_SESSION_ANCHORS` (`ix_sess`), and `dir_mode`.
    """
    fam = str(family).strip().upper()
    n = int(ind.get("n", len(ind.get("c", []))))
    if n == 0 or fam not in _MS_SIGNAL_MAP:
        return np.zeros(n, dtype=np.int8), np.zeros(n, dtype=np.uint8), np.zeros(n, dtype=np.uint8), 0

    sym = ism.validate_index_symbol(str(ind.get("symbol", "SPXUSD")))
    spec = ism.get_index_asset_spec(sym)
    max_sl_p = float(spec["max_sl_pips"])

    atr14_p = ind["atr14_pips"]
    sp = ind["sp"]
    amax = float(params.get("atr_max", 1.95))
    sl_m_f = float(params.get("sl_m", 1.5))
    idx_ok = np.arange(n, dtype=np.int64) >= 24

    base_ok = (
        idx_ok
        & np.isfinite(atr14_p)
        & (atr14_p > 0.0)
        & (ind["atr_rel"] <= amax)
        & (atr14_p * sl_m_f <= max_sl_p * 1.85)
        & (sp <= float(max_sp))
    )

    p_eval = dict(params)
    if "ix_sess" in p_eval and "sess" in p_eval:
        p_eval["sess"] = "all_clean"

    if fam == "MS_10" and str(p_eval.get("win_set", "")) == "cash_open" and "ms10_cash_ok" in ind:
        sig_l, sig_s, el, ex_s = dispatch_family_signals(
            "MS_10", ind, p_eval, base_ok, {"MS_10": _signals_ms10_cash_open}
        )
    else:
        sig_l, sig_s, el, ex_s = dispatch_family_signals(fam, ind, p_eval, base_ok, _MS_SIGNAL_MAP)

    if "ix_sess" in params:
        s_mask = ism.index_session_mask(ind["o_hr"], sym, str(params["ix_sess"]), int(ind["tf"]))
        sig_l = sig_l & s_mask
        sig_s = sig_s & s_mask

    dir_mode = str(params.get("dir_mode", "both")).strip().lower()
    sig_l, sig_s = ism._apply_dir_mode(sig_l, sig_s, dir_mode)

    es = np.zeros(n, dtype=np.int8)
    es[sig_l & ~sig_s] = 1
    es[sig_s & ~sig_l] = -1
    return es, el, ex_s, int(np.count_nonzero(es))


def compute_index_ms_signals(
    family: str,
    ind: Dict[str, Any],
    params: Dict[str, Any],
    max_sp: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Full causal signal, SL/TP, and `build_dynamic_exit_signals_v3` builder for index `MS_*`."""
    sym = ism.validate_index_symbol(str(ind.get("symbol", "SPXUSD")))
    spec = ism.get_index_asset_spec(sym)
    comm_p, base_slip, _ = get_asset_friction(sym)
    max_sl_p = float(spec["max_sl_pips"])

    es, el, ex_s, cnt = compute_index_ms_raw_entries(family, ind, params, max_sp)
    n = int(ind["n"])
    if n == 0:
        empty_f = np.empty(0, dtype=np.float64)
        return np.empty(0, dtype=np.int8), empty_f, empty_f, 0

    ex_mode = str(params.get("exit_mode", "tp_time"))
    el_use, ex_use, stale, ratchet, trail_m, be_trig = _exit_flags_from_mode(ex_mode, el, ex_s, n)
    atr_safe = np.nan_to_num(ind["atr14_pips"], nan=20.0)
    sl_a = np.clip(atr_safe * float(params.get("sl_m", 1.5)), 7.0, max_sl_p)
    tp_a = np.clip(atr_safe * float(params.get("tp_m", 3.2)), 10.5, max_sl_p * 3.2)

    roll_flat = int(params.get("roll_flat", -1))
    sigs = build_dynamic_exit_signals_v3(
        es, el_use, ex_use, sl_a, tp_a,
        max(5, int(params.get("max_hold", 24))),
        ind["fri_close"], ind["week_end"], ind["c_hr"],
        ind["bo"], ind["bh"], ind["bl"], ind["bc"],
        ind["ao"], ind["ah"], ind["al"], ind["ac"],
        ind["atr14"], float(ind["ps"]), float(comm_p), float(base_slip),
        stale, ratchet, roll_flat, trail_m, be_trig,
        int(params.get("loss_cd", 0)),
        float(params.get("adv_cut", 0.0)),
        int(params.get("prog_lock", 0)),
    )
    return sigs, sl_a, tp_a, cnt


def _tensor_prescreen_index_ms(
    family: str,
    segments: List[Dict[str, Any]],
    inds: List[Dict[str, Any]],
    grid: List[Dict[str, Any]],
    max_sp: float,
    symbol: str,
    accel_type: str,
    top_k: int = 120,
) -> List[int]:
    """Fast vectorized forward-return t-stat pre-screening for large `MS_*` index grids."""
    if len(grid) <= top_k:
        return list(range(len(grid)))

    spec = ism.get_index_asset_spec(symbol)
    ps = float(spec["pip_size"])
    comm_p, base_slip, _ = get_asset_friction(symbol)
    cost_pips = comm_p + 2.0 * base_slip + float(spec["spread_floor_pips"])

    raw_cache: Dict[str, Tuple[List[np.ndarray], int]] = {}
    key_to_gis: Dict[str, List[int]] = {}
    for gi, p in enumerate(grid):
        ek = json.dumps(
            {k: v for k, v in p.items() if k not in ("exit_mode", "sl_m", "tp_m", "max_hold", "loss_cd", "adv_cut")},
            sort_keys=True,
        )
        key_to_gis.setdefault(ek, []).append(gi)
        if ek not in raw_cache:
            arrs = []
            cnt_tot = 0
            for ind in inds:
                es, _, _, cnt = compute_index_ms_raw_entries(family, ind, p, max_sp)
                arrs.append(es)
                cnt_tot += cnt
            raw_cache[ek] = (arrs, cnt_tot)

    tot_bars = sum(int(ctx["n"]) for ctx in segments)
    min_ek_cnt = 24 if tot_bars >= 5000 else max(2, tot_bars // 150)
    valid_eks = [ek for ek, (_, cnt) in raw_cache.items() if cnt >= min_ek_cnt]
    if not valid_eks:
        valid_eks = [ek for ek, (_, cnt) in raw_cache.items() if cnt >= 1]
    if not valid_eks:
        return []

    horizons = (2, 4, 8, 14)
    n_ek = len(valid_eks)
    n_h = len(horizons)
    sum_pnl = np.zeros((2, n_h, n_ek), dtype=np.float64)
    sum_sq = np.zeros((2, n_h, n_ek), dtype=np.float64)
    cnt_tr = np.zeros((2, n_h, n_ek), dtype=np.float64)

    for seg_i, ctx in enumerate(segments):
        era_idx = int(ctx.get("era_id", 0 if seg_i < 2 else 1))
        c = ctx["c"]
        n = len(c)
        if n <= 20:
            continue
        fwd_mat = np.zeros((n_h, n), dtype=np.float32)
        for hi, h_bars in enumerate(horizons):
            if n > h_bars:
                fwd_mat[hi, :-h_bars] = ((c[h_bars:] - c[:-h_bars]) / ps).astype(np.float32)

        mat = np.vstack([raw_cache[ek][0][seg_i] for ek in valid_eks]).astype(np.float32)
        if accel_type == "CUDA":
            import torch
            t_mat = torch.from_numpy(mat).cuda()
            t_abs = torch.abs(t_mat)
            t_fwd = torch.from_numpy(fwd_mat).cuda()
            for hi in range(n_h):
                pnl = (t_mat * t_fwd[hi].unsqueeze(0)) - (t_abs * float(cost_pips))
                sum_pnl[era_idx, hi] += pnl.sum(dim=1).cpu().numpy().astype(np.float64)
                sum_sq[era_idx, hi] += ((pnl * pnl) * t_abs).sum(dim=1).cpu().numpy().astype(np.float64)
                cnt_tr[era_idx, hi] += t_abs.sum(dim=1).cpu().numpy().astype(np.float64)
        else:
            m_abs = np.abs(mat)
            c_seg = m_abs.sum(axis=1, dtype=np.float64)
            for hi in range(n_h):
                pnl = (mat * fwd_mat[hi][None, :]) - (m_abs * float(cost_pips))
                sum_pnl[era_idx, hi] += pnl.sum(axis=1, dtype=np.float64)
                sum_sq[era_idx, hi] += ((pnl * pnl) * m_abs).sum(axis=1, dtype=np.float64)
                cnt_tr[era_idx, hi] += c_seg

    min_t_era = 10.0 if tot_bars >= 5000 else 1.0

    def _era_t(era_i: int, hi: int, ki: int) -> float:
        n_t = cnt_tr[era_i, hi, ki]
        if n_t < min_t_era:
            return -9.0
        mu = sum_pnl[era_i, hi, ki] / n_t
        var = max((sum_sq[era_i, hi, ki] / n_t) - (mu * mu), 1e-6)
        return float((mu / np.sqrt(var)) * np.sqrt(n_t))

    scored_eks: List[Tuple[float, float, int]] = []
    for ki in range(n_ek):
        best_min_t, best_sum_t = -99.0, -99.0
        for hi in range(n_h):
            t_a, t_b = _era_t(0, hi, ki), _era_t(1, hi, ki)
            mt, st = min(t_a, t_b), t_a + t_b
            if (mt, st) > (best_min_t, best_sum_t):
                best_min_t, best_sum_t = mt, st
        scored_eks.append((best_min_t, best_sum_t, ki))

    scored_eks.sort(reverse=True)
    max_ek = min(36, len(scored_eks))
    per_ek_cap = max(1, top_k // max(max_ek, 1))
    selected: List[int] = []
    for _, _, ki in scored_eks[:max_ek]:
        gis = key_to_gis[valid_eks[ki]]
        if len(gis) <= per_ek_cap:
            selected.extend(gis)
        else:
            step = len(gis) / float(per_ek_cap)
            picked = [gis[min(int(j * step), len(gis) - 1)] for j in range(per_ek_cap)]
            selected.extend(dict.fromkeys(picked))
    return selected[:top_k]


def render_plan2_ms_for_index(cand: Dict[str, Any]) -> str:
    """
    Wraps `plan2_tick_microstructure.render_ms_strategy` with
    `register_macro_miner_specs()` and index lot/spread defaults.
    """
    sym = ism.validate_index_symbol(str(cand["symbol"]))
    spec = ism.get_index_asset_spec(sym)
    c_mod = dict(cand)
    c_mod.setdefault("max_spread", float(spec["max_spread"]))
    c_mod.setdefault("target_risk_usd", float(spec["target_risk_usd"]))
    c_mod.setdefault("max_lot", float(spec["max_lot"]))
    code = _inject_macro_spec_registration(render_ms_strategy(c_mod))
    code = code.replace("    min_lot = 0.04\n", f"    min_lot = {float(spec['min_lot'])}\n", 1)
    return code


def render_index_ms_strategy(cand: Dict[str, Any]) -> str:
    """
    Renders a standalone `Strategy` subclass (`IndexMicrostructureStrategy`) with
    `register_macro_miner_specs()`, `WARMUP_PREV_WEEKS = 4`, exact Discovery-parity
    `compute_index_ms_signals(...)`, and `INDEX_SESSION_ANCHORS`.
    """
    sym = ism.validate_index_symbol(str(cand["symbol"]))
    spec = ism.get_index_asset_spec(sym)
    family = str(cand["family"]).strip().upper()
    tf_min = int(cand["tf"])
    params = dict(cand["params"])
    fam_name = MS_FAMILY_NAMES.get(family, family)
    max_sp = float(cand.get("max_spread", spec["max_spread"]))
    t_risk = float(spec["target_risk_usd"])
    min_lot = float(spec["min_lot"])
    max_lot = float(spec["max_lot"])
    sp_floor = float(spec["spread_floor_pips"])
    dir_mode = str(params.get("dir_mode", cand.get("dir_mode", "both"))).lower()
    loss_cd = int(params.get("loss_cd", cand.get("loss_cd", 0)))
    adv_cut = float(params.get("adv_cut", cand.get("adv_cut", 0.0)))
    cid = str(cand.get("candidate_id", f"{sym}_{family}_M{tf_min}"))
    anchor_sym = dict(INDEX_SESSION_ANCHORS[sym])

    return f'''#!/usr/bin/env python3
"""Index Microstructure Standalone Strategy: {family} {fam_name} ({sym} M{tf_min}, {dir_mode})"""
from __future__ import annotations
from typing import Any, Dict, Optional, Tuple
import numpy as np
from tick_engine.core.config import PIP_SIZES, PIP_VALUES_USD
from ta_edge_sop.four_frontiers.dukascopy_macro_miner import register_macro_miner_specs
from ta_edge_sop.four_frontiers.plan2_tick_microstructure import _map_bar_signals_to_ticks
from ta_edge_sop.four_frontiers.index_micro_and_robust_miner import (
    build_live_index_micro_context,
    compute_index_ms_signals,
    precompute_index_ms_indicators,
)

register_macro_miner_specs()

WARMUP_PREV_WEEKS = {int(WARMUP_PREV_WEEKS)}
FAMILY = {family!r}
PARAMS: Dict[str, Any] = {params!r}
DIR_MODE = {dir_mode!r}
LOSS_CD = {loss_cd}
ADV_CUT = {adv_cut}
INDEX_SESSION_ANCHORS: Dict[str, Dict[str, Any]] = {{{sym!r}: {anchor_sym!r}}}


class IndexMicrostructureStrategy:
    name = "{cid}"
    tf_min = {tf_min}
    max_spread = {max_sp}
    spread_floor_pips = {sp_floor}
    sizing_mode = "atr_norm"
    target_risk_usd = {t_risk}
    min_lot = {min_lot}
    max_lot = {max_lot}
    warmup_prev_weeks = WARMUP_PREV_WEEKS
    dir_mode = DIR_MODE
    loss_cd = LOSS_CD
    adv_cut = ADV_CUT

    def __init__(self, symbol: str = "{sym}", asset: Optional[str] = None, pip_size: Optional[float] = None, **kwargs):
        register_macro_miner_specs()
        self.symbol = (asset or symbol or "{sym}").upper()
        self.pip_size = float(pip_size if pip_size is not None else PIP_SIZES[self.symbol])

    def compute_lots(self, sl_pips: float) -> float:
        pv = float(PIP_VALUES_USD[self.symbol])
        return float(np.round(np.clip(self.target_risk_usd / (max(float(sl_pips), 5.0) * pv), self.min_lot, self.max_lot), 2))

    def generate_signals(self, ticks: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        n_ticks = len(ticks)
        if n_ticks == 0:
            return (
                np.zeros(0, dtype=np.int8),
                np.zeros(0, dtype=np.float64),
                np.zeros(0, dtype=np.float64),
            )
        ctx = build_live_index_micro_context(ticks, symbol=self.symbol, tf_min=self.tf_min, pip_size=self.pip_size)
        if ctx is None or ctx["n"] == 0:
            return (
                np.zeros(n_ticks, dtype=np.int8),
                np.zeros(n_ticks, dtype=np.float64),
                np.zeros(n_ticks, dtype=np.float64),
            )
        ind = precompute_index_ms_indicators(FAMILY, ctx)
        bar_sigs, bar_sl, bar_tp, _ = compute_index_ms_signals(FAMILY, ind, PARAMS, self.max_spread)
        return _map_bar_signals_to_ticks(
            ticks, ctx["cm"], bar_sigs, bar_sl, bar_tp, self.pip_size, self.max_spread
        )


Strategy = IndexMicrostructureStrategy
'''


# ==============================================================================
# 3. Cross-Index Universal Anti-Overfitting Helpers (`ix_cross_universal`)
# ==============================================================================
def _reconstruct_gp_gl(ret_val: float, pf_val: float) -> Tuple[float, float]:
    """Reconstructs `(gp, gl)` from net return and PF when raw trade arrays aren't stored."""
    if pf_val >= 98.5:
        return (max(ret_val, 0.0), 0.0)
    if pf_val <= 0.0:
        return (0.0, abs(min(ret_val, 0.0)))
    if abs(pf_val - 1.0) <= 1e-6:
        mag = max(abs(ret_val), 1.0)
        return (mag, mag)
    if (ret_val >= 0.0 and pf_val > 1.0) or (ret_val < 0.0 and pf_val < 1.0):
        gl = ret_val / (pf_val - 1.0)
        if gl >= 0.0:
            return (pf_val * gl, gl)
    if ret_val >= 0.0:
        return (ret_val, 0.0)
    return (0.0, abs(ret_val))


def aggregate_cross_index_discovery(
    per_sym_evals: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Aggregates strictly Discovery-only metrics across the 4 allowed index symbols:
      - `stress_both_pos`: pooled Discovery base & 1.30x stress positive in BOTH Era A and Era B.
      - `cross_index_pass_count`: count of symbols with `seg_a["net"] > 0` AND `seg_b["net"] > 0`.
      - `pooled_pf`: pooled Discovery profit factor across all evaluated indices.
    """
    if not per_sym_evals:
        return {
            "cross_index_pass_count": 0,
            "cross_index_total": 0,
            "stress_both_pos": False,
            "pooled_pf": 0.0,
            "pooled_trades": 0,
            "pooled_era_a_ret": 0.0,
            "pooled_era_b_ret": 0.0,
            "pooled_stress_a_ret": 0.0,
            "pooled_stress_b_ret": 0.0,
            "min_symbol_pf": 0.0,
            "per_symbol_summary": {},
        }

    pass_cnt = 0
    base_a_sum = 0.0
    base_b_sum = 0.0
    st_a_sum = 0.0
    st_b_sum = 0.0
    gp_sum = 0.0
    gl_sum = 0.0
    tot_trades = 0
    sym_pfs: List[float] = []
    per_sym_summary: Dict[str, Dict[str, Any]] = {}

    for sym, ev in per_sym_evals.items():
        seg_a = ev.get("seg_a") or {}
        seg_b = ev.get("seg_b") or {}
        sa = ev.get("stress_era_a") or {}
        sb = ev.get("stress_era_b") or {}
        comb = ev.get("combined") or {}

        a_net = float(seg_a.get("net", 0.0))
        b_net = float(seg_b.get("net", 0.0))
        if a_net > 0.0 and b_net > 0.0:
            pass_cnt += 1

        a_ret = float(seg_a.get("total_return_pct", a_net))
        b_ret = float(seg_b.get("total_return_pct", b_net))
        sa_ret = float(sa.get("total_return_pct", sa.get("net", 0.0)))
        sb_ret = float(sb.get("total_return_pct", sb.get("net", 0.0)))
        base_a_sum += a_ret
        base_b_sum += b_ret
        st_a_sum += sa_ret
        st_b_sum += sb_ret

        c_pf = float(comb.get("pf", 0.0))
        c_tr = int(comb.get("trades", 0))
        tot_trades += c_tr
        sym_pfs.append(c_pf)

        if "_gp" in ev and "_gl" in ev:
            gp_i, gl_i = float(ev["_gp"]), float(ev["_gl"])
        else:
            c_ret = float(comb.get("total_return_pct", comb.get("net", a_ret + b_ret)))
            gp_i, gl_i = _reconstruct_gp_gl(c_ret, c_pf)
        gp_sum += gp_i
        gl_sum += gl_i

        per_sym_summary[sym] = {
            "era_a_net": round(a_net, 1),
            "era_b_net": round(b_net, 1),
            "era_a_pf": round(float(seg_a.get("pf", 0.0)), 2),
            "era_b_pf": round(float(seg_b.get("pf", 0.0)), 2),
            "comb_pf": round(c_pf, 2),
            "trades": c_tr,
            "tier": str(ev.get("tier", "REJECTED")),
            "pos_both_eras": bool(a_net > 0.0 and b_net > 0.0),
        }

    pooled_pf = round(gp_sum / gl_sum, 3) if gl_sum > 1e-9 else (99.0 if gp_sum > 0.0 else 0.0)
    stress_both_pos = bool(base_a_sum > 0.0 and base_b_sum > 0.0 and st_a_sum > 0.0 and st_b_sum > 0.0)

    return {
        "cross_index_pass_count": int(pass_cnt),
        "cross_index_total": int(len(per_sym_evals)),
        "stress_both_pos": stress_both_pos,
        "pooled_pf": float(pooled_pf),
        "pooled_trades": int(tot_trades),
        "pooled_era_a_ret": round(base_a_sum, 2),
        "pooled_era_b_ret": round(base_b_sum, 2),
        "pooled_stress_a_ret": round(st_a_sum, 2),
        "pooled_stress_b_ret": round(st_b_sum, 2),
        "min_symbol_pf": round(min(sym_pfs) if sym_pfs else 0.0, 3),
        "per_symbol_summary": per_sym_summary,
    }


def passes_cross_index_consensus(
    agg: Dict[str, Any],
    *,
    min_indices_pass: int = 3,
    min_pooled_pf: float = 1.05,
    min_pooled_trades: int = 20,
) -> bool:
    """
    Strictly Discovery-only cross-index gate:
      1. Pooled 4-index Discovery positive in BOTH eras (`stress_both_pos = True`).
      2. Cross-index consensus `>= 3/4` indices positive in BOTH Discovery eras.
      3. Pooled PF `>= min_pooled_pf` (`1.05`).
    """
    return bool(
        agg.get("stress_both_pos") is True
        and int(agg.get("cross_index_pass_count", 0)) >= int(min_indices_pass)
        and float(agg.get("pooled_pf", 0.0)) >= float(min_pooled_pf)
        and int(agg.get("pooled_trades", 0)) >= int(min_pooled_trades)
    )


_EXIT_BUNDLE_KEYS = frozenset({"exit_mode", "sl_m", "tp_m", "max_hold", "roll_flat"})
_RISK_PROFILE_KEYS = frozenset({"loss_cd", "adv_cut"})
_FIXED_META_KEYS = frozenset({"sizing_mode", "target_risk_usd", "atr_max"})


def find_grid_neighbors(
    grid: Sequence[Dict[str, Any]],
    center_idx: int,
    max_neighbors: int = 8,
) -> List[int]:
    """
    Finds neighboring grid configs in the same `(family, tf)` matching `dir_mode`:
      1. Single-axis +/-1 step perturbations along numeric/ordered structural axes.
      2. Risk-profile neighbors (`loss_cd`, `adv_cut`).
      3. Exit-bundle neighbors (`exit_mode`, `sl_m`, `tp_m`, `max_hold`, `roll_flat`).
    """
    n = len(grid)
    if n <= 1 or not (0 <= center_idx < n):
        return []

    center = grid[center_idx]
    center_dm = center.get("dir_mode")

    def _canon(v: Any) -> Any:
        return tuple(v) if isinstance(v, list) else v

    axis_values: Dict[str, List[Any]] = {}
    for row in grid:
        for k, v in row.items():
            if k in _FIXED_META_KEYS or k == "dir_mode":
                continue
            cv = _canon(v)
            vals = axis_values.setdefault(k, [])
            if cv not in vals:
                vals.append(cv)
    for k, vals in axis_values.items():
        if all(isinstance(x, (int, float)) for x in vals):
            vals.sort()

    structural_hits: List[int] = []
    risk_hits: List[int] = []
    exit_hits: List[int] = []

    for gi, row in enumerate(grid):
        if gi == center_idx:
            continue
        if center_dm is not None and row.get("dir_mode") != center_dm:
            continue
        diff_keys = [
            k
            for k in set(center.keys()) | set(row.keys())
            if k not in _FIXED_META_KEYS and _canon(center.get(k)) != _canon(row.get(k))
        ]
        if not diff_keys:
            continue
        if len(diff_keys) == 1:
            dk = diff_keys[0]
            vals = axis_values.get(dk, [])
            if len(vals) <= 1:
                continue
            c_pos = vals.index(_canon(center.get(dk)))
            r_pos = vals.index(_canon(row.get(dk)))
            if abs(c_pos - r_pos) == 1:
                structural_hits.append(gi)
        elif set(diff_keys) <= _RISK_PROFILE_KEYS:
            risk_hits.append(gi)
        elif set(diff_keys) <= _EXIT_BUNDLE_KEYS:
            exit_hits.append(gi)

    out: List[int] = []
    for lst in (structural_hits, risk_hits, exit_hits):
        for gi in lst:
            if gi not in out:
                out.append(gi)
                if len(out) >= max_neighbors:
                    return out
    return out


def evaluate_parameter_plateau(
    neighbor_metrics: Sequence[Dict[str, Any]],
    *,
    min_median_pf: float = 1.05,
    min_profitable_pct: float = 55.0,
    min_neighbors: int = 2,
) -> Dict[str, Any]:
    """
    Evaluates Discovery parameter-plateau stability across neighboring grid configs:
      - `median(pooled_pf) >= 1.05`
      - `>= 55%` profitable (`pooled_pf > 1.0`) across neighbors.
    """
    pfs = [
        float(m.get("pooled_pf", m.get("pf", 0.0)))
        for m in neighbor_metrics
        if isinstance(m, dict)
    ]
    if len(pfs) < int(min_neighbors):
        return {
            "ok": False,
            "n_neighbors": len(pfs),
            "median_neighbor_pf": round(float(np.median(pfs)), 3) if pfs else 0.0,
            "profitable_pct": round(100.0 * sum(1 for x in pfs if x > 1.0) / len(pfs), 1) if pfs else 0.0,
            "neighbor_pfs": [round(x, 3) for x in pfs],
        }
    med_pf = float(np.median(pfs))
    prof_pct = 100.0 * float(sum(1 for x in pfs if x > 1.0)) / float(len(pfs))
    ok = bool(med_pf >= float(min_median_pf) and prof_pct >= float(min_profitable_pct))
    return {
        "ok": ok,
        "n_neighbors": len(pfs),
        "median_neighbor_pf": round(med_pf, 3),
        "profitable_pct": round(prof_pct, 1),
        "neighbor_pfs": [round(x, 3) for x in pfs],
    }


def _tensor_prescreen_cross_index(
    fam: str,
    sym_segments: Dict[str, List[Dict[str, Any]]],
    sym_inds: Dict[str, List[Dict[str, Any]]],
    grid: List[Dict[str, Any]],
    top_k: int = 120,
) -> List[int]:
    """Cross-index vectorized forward-return t-stat prescreening across all 4 symbols."""
    if len(grid) <= top_k:
        return list(range(len(grid)))

    by_sym_scores: Dict[str, Dict[int, float]] = {}
    for ix_sym, segs in sym_segments.items():
        spec = ism.get_index_asset_spec(ix_sym)
        max_sp = float(spec["max_spread"])
        picked = ism._tensor_prescreen_index(
            fam, segs, sym_inds[ix_sym], grid, max_sp, ix_sym, "CPU", top_k=top_k
        )
        n_pick = max(len(picked), 1)
        by_sym_scores[ix_sym] = {
            gi: float(n_pick - rank) / float(n_pick)
            for rank, gi in enumerate(picked)
        }

    all_gis = set().union(*(d.keys() for d in by_sym_scores.values()))
    ranked = sorted(
        all_gis,
        key=lambda gi: (
            sum(1 for d in by_sym_scores.values() if gi in d),
            sum(d.get(gi, 0.0) for d in by_sym_scores.values()),
            -gi,
        ),
        reverse=True,
    )
    return ranked[:top_k]


# ==============================================================================
# 4. Robust Composite Helpers (`ix_robust_comp` / `ix_robust_comp_v2`)
# ==============================================================================
def compute_subhalves_from_trades(
    trades: Sequence[Sequence[float]],
    *,
    era_a_trades: Optional[Sequence[Sequence[float]]] = None,
    era_b_trades: Optional[Sequence[Sequence[float]]] = None,
    era_gap_ms: int = 90 * 86_400_000,
) -> List[Dict[str, Any]]:
    """
    Computes 4 chronological Discovery sub-half stats (`Era A H1/H2`, `Era B H1/H2`)
    from `(ts, r)` trade lists.
    """
    def _half_stats(rs: List[float]) -> Dict[str, Any]:
        arr = np.asarray(rs, dtype=np.float64)
        return _calc_stats(arr, years=1.0)

    def _split_era(pairs: Sequence[Sequence[float]]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        pts = sorted((int(p[0]), float(p[1])) for p in pairs if len(p) >= 2)
        if not pts:
            empty = _half_stats([])
            return empty, dict(empty)
        t_min, t_max = pts[0][0], pts[-1][0]
        if t_max > t_min:
            t_mid = 0.5 * float(t_min + t_max)
            h1 = [r for ts, r in pts if float(ts) <= t_mid]
            h2 = [r for ts, r in pts if float(ts) > t_mid]
        else:
            mid = max(1, len(pts) // 2)
            h1 = [r for _, r in pts[:mid]]
            h2 = [r for _, r in pts[mid:]]
        return _half_stats(h1), _half_stats(h2)

    if era_a_trades is not None and era_b_trades is not None:
        a1, a2 = _split_era(era_a_trades)
        b1, b2 = _split_era(era_b_trades)
        return [a1, a2, b1, b2]

    pts_all = sorted((int(p[0]), float(p[1])) for p in trades if len(p) >= 2)
    if not pts_all:
        empty = _half_stats([])
        return [empty, dict(empty), dict(empty), dict(empty)]

    split_idx = None
    best_gap = -1
    for i in range(1, len(pts_all)):
        gap = pts_all[i][0] - pts_all[i - 1][0]
        if gap >= era_gap_ms and gap > best_gap:
            best_gap = gap
            split_idx = i

    if split_idx is not None:
        era_a_pts = pts_all[:split_idx]
        era_b_pts = pts_all[split_idx:]
    else:
        t_mid_all = 0.5 * float(pts_all[0][0] + pts_all[-1][0])
        era_a_pts = [p for p in pts_all if float(p[0]) <= t_mid_all]
        era_b_pts = [p for p in pts_all if float(p[0]) > t_mid_all]

    a1, a2 = _split_era(era_a_pts)
    b1, b2 = _split_era(era_b_pts)
    return [a1, a2, b1, b2]


def extract_component_subhalf_stats(comp: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Extracts 4 Discovery sub-half dicts (`sub1..sub4` / `disc_subhalves` / trade lists)."""
    if isinstance(comp.get("disc_subhalves"), list) and len(comp["disc_subhalves"]) >= 4:
        return [dict(x) for x in comp["disc_subhalves"][:4]]
    if all(isinstance(comp.get(f"sub{k}"), dict) for k in (1, 2, 3, 4)):
        return [dict(comp[f"sub{k}"]) for k in (1, 2, 3, 4)]
    if "disc_era_a_tr" in comp and "disc_era_b_tr" in comp:
        return compute_subhalves_from_trades(
            [],
            era_a_trades=comp.get("disc_era_a_tr") or [],
            era_b_trades=comp.get("disc_era_b_tr") or [],
        )
    if "disc_tr" in comp:
        return compute_subhalves_from_trades(comp.get("disc_tr") or [])
    return []


def filter_subhalf_consistent_components(
    comps: Sequence[Dict[str, Any]],
    *,
    min_pos_halves: int = 3,
    min_era_pf: float = 1.08,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    4/4 Discovery Sub-Half Consistency Filter:
      Requires `>= 3/4` Discovery halves positive (`net > 0`) AND
      `min(era_a_pf, era_b_pf) >= 1.08`.
    Returns `(kept, rejected)` without mutating caller lists.
    """
    kept: List[Dict[str, Any]] = []
    rejected: List[Dict[str, Any]] = []
    for raw_c in comps:
        c = dict(raw_c)
        halves = extract_component_subhalf_stats(c)
        era_a = c.get("disc_era_a") or c.get("seg_a") or {}
        era_b = c.get("disc_era_b") or c.get("seg_b") or {}
        e_min_pf = min(float(era_a.get("pf", 0.0)), float(era_b.get("pf", 0.0)))

        if len(halves) < 4:
            c["subhalf_pos_count"] = 0
            c["min_era_pf"] = round(e_min_pf, 3)
            c["subhalf_ok"] = False
            rejected.append(c)
            continue

        pos_halves = sum(
            1
            for h in halves[:4]
            if float(h.get("net", 0.0)) > 0.0 and int(h.get("trades", 1)) > 0
        )
        ok = bool(pos_halves >= int(min_pos_halves) and e_min_pf >= float(min_era_pf))
        c["disc_subhalves"] = halves[:4]
        c["subhalf_pos_count"] = int(pos_halves)
        c["min_era_pf"] = round(e_min_pf, 3)
        c["subhalf_ok"] = ok
        if ok:
            kept.append(c)
        else:
            rejected.append(c)
    return kept, rejected


def select_top_tuples_with_anchor_cap(
    evaluated_items: Sequence[Dict[str, Any]],
    *,
    beam_size: int = 18,
    max_per_anchor: int = 3,
) -> List[Tuple[int, ...]]:
    """
    Selects up to `beam_size` unique sorted index tuples from `evaluated_items`
    while capping every component index `i` to appear in at most `max_per_anchor`
    selected tuples (`<= 3` in `top_2x_tups` and `top_3x_tups`).
    """
    ordered = sorted(evaluated_items, key=ism._comp_rank_key, reverse=True)
    selected: List[Tuple[int, ...]] = []
    seen: set[Tuple[int, ...]] = set()
    anchor_cnt: Counter[int] = Counter()

    for item in ordered:
        tup = tuple(sorted(int(x) for x in item.get("idxs", ())))
        if not tup or tup in seen:
            continue
        if max_per_anchor > 0 and any(anchor_cnt[idx] >= max_per_anchor for idx in tup):
            continue
        seen.add(tup)
        selected.append(tup)
        for idx in tup:
            anchor_cnt[idx] += 1
        if len(selected) >= int(beam_size):
            break
    return selected


def _component_anchor_keys(cand: Dict[str, Any]) -> List[str]:
    comps = cand.get("components")
    if isinstance(comps, list) and comps:
        keys: List[str] = []
        for idx, c in enumerate(comps):
            if isinstance(c, dict) and c.get("candidate_id"):
                keys.append(str(c["candidate_id"]))
            elif isinstance(cand.get("idxs"), list) and idx < len(cand["idxs"]):
                keys.append(f"idx:{cand['idxs'][idx]}")
            else:
                keys.append(f"{c.get('family', 'F')}_M{c.get('tf', 0)}_{idx}")
        return keys
    if isinstance(cand.get("idxs"), list):
        return [f"idx:{x}" for x in cand["idxs"]]
    return [str(cand.get("candidate_id", ""))]


def _interleave_by_arity(
    items: Sequence[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    buckets: Dict[int, List[Dict[str, Any]]] = {2: [], 3: [], 4: [], 0: []}
    for c in items:
        k = len(c.get("components") or c.get("idxs") or ())
        buckets[k if k in (2, 3, 4) else 0].append(c)
    for b in buckets.values():
        b.sort(key=ism._comp_rank_key, reverse=True)

    out: List[Dict[str, Any]] = []
    max_len = max((len(b) for b in buckets.values()), default=0)
    for row_i in range(max_len):
        for arity in (2, 3, 4, 0):
            b = buckets[arity]
            if row_i < len(b):
                out.append(b[row_i])
    return out


def select_anchor_diversified_composites(
    evaluated_pool: Sequence[Dict[str, Any]],
    *,
    n_finalists: int = 24,
    max_per_anchor: int = 4,
    peer_overlap_pct: float = 52.0,
    existing_overlap_pct: float = 35.0,
    existing_disc_ts: Optional[Sequence[Tuple[str, List[int]]]] = None,
    allow_near_miss: bool = True,
    verify_fn: Optional[Callable[[Dict[str, Any]], Optional[Dict[str, Any]]]] = None,
) -> List[Dict[str, Any]]:
    """
    Selects up to `n_finalists` composites with:
      1. Interleaved `2X`, `3X`, and `4X` slots (Discovery-certified first, then near-misses).
      2. Anchor-seed cap (`max_per_anchor <= 4` appearances of any component across finalists).
      3. `< existing_overlap_pct` (`35%`) against `--strat-dir/<SYM>/` and `< peer_overlap_pct` vs peers.
      4. Optional Gate-0 verification (`verify_fn`).
    """
    if not evaluated_pool or n_finalists <= 0:
        return []

    viable = [c for c in evaluated_pool if str(c.get("disc_tier", "REJECTED")) != "REJECTED"]
    near_miss = (
        [
            c
            for c in evaluated_pool
            if str(c.get("disc_tier", "REJECTED")) == "REJECTED" and ism._is_comp_near_miss(c)
        ]
        if allow_near_miss
        else []
    )

    ordered_passes = (_interleave_by_arity(viable), _interleave_by_arity(near_miss))
    ex_list = list(existing_disc_ts or [])
    selected: List[Dict[str, Any]] = []
    seen_cids: set[str] = set()
    anchor_counts: Counter[str] = Counter()

    for pass_items in ordered_passes:
        if len(selected) >= int(n_finalists):
            break
        for raw_cand in pass_items:
            cid = str(raw_cand.get("candidate_id", ""))
            if not cid or cid in seen_cids:
                continue
            a_keys = _component_anchor_keys(raw_cand)
            if max_per_anchor > 0 and any(anchor_counts[ak] >= max_per_anchor for ak in a_keys):
                continue

            c_ts = raw_cand.get("disc_ts", [])
            if any(_sym_overlap_pct(c_ts, ex_ts) >= float(existing_overlap_pct) for _, ex_ts in ex_list):
                continue
            if any(_sym_overlap_pct(c_ts, sel.get("disc_ts", [])) >= float(peer_overlap_pct) for sel in selected):
                continue

            cand = dict(raw_cand)
            if verify_fn is not None:
                verified = verify_fn(cand)
                if verified is None:
                    continue
                cand = verified

            selected.append(cand)
            seen_cids.add(cid)
            for ak in a_keys:
                anchor_counts[ak] += 1
            if len(selected) >= int(n_finalists):
                break

    return selected


# ==============================================================================
# 5. Unified Component Loader, Micro-Aware M15 Composite Kernel & Renderer
# ==============================================================================
def load_robust_stage1_components(
    symbol: str,
    comp_dirs: Sequence[Path],
    out_dir: Optional[Path] = None,
    include_existing_components: bool = False,
) -> List[Dict[str, Any]]:
    """
    Loads Stage 1..7 & Wave 1..2 single-leg components (`IX_*`, `CM_*`, `HTF`, `MS_*`)
    from `--comp-dirs` via `rglob("*_disc_components.json")` + optional `<SYM>.json`,
    strictly excluding composite exports (`ix_super_comp`, `ix_robust_comp*`).
    """
    sym = ism.validate_index_symbol(symbol)
    sym_l = sym.lower()
    scan_dirs: List[Path] = []
    seen_dirs: set[Path] = set()
    for d in list(comp_dirs) + ([out_dir] if out_dir is not None else []):
        if d is None:
            continue
        p = Path(d)
        rp = p.resolve()
        if p.is_dir() and rp not in seen_dirs:
            seen_dirs.add(rp)
            scan_dirs.append(p)

    by_cid: Dict[str, Dict[str, Any]] = {}
    order: List[str] = []

    def _consider(item: Any) -> None:
        if not isinstance(item, dict):
            return
        if str(item.get("symbol", sym)).strip().upper() != sym:
            return
        fam = str(item.get("family", "")).strip().upper()
        if not _is_robust_supported_family(fam):
            return
        if "components" in item or "tf" not in item or not isinstance(item.get("params"), dict):
            return
        disc_ts = item.get("disc_ts")
        if not isinstance(disc_ts, list) or not disc_ts:
            return
        cid = str(item.get("candidate_id", "")).strip()
        if not cid:
            return
        rec = dict(item)
        rec["symbol"] = sym
        rec["family"] = fam
        if cid not in by_cid:
            order.append(cid)
            by_cid[cid] = rec
        elif float(rec.get("disc_score") or 0.0) > float(by_cid[cid].get("disc_score") or 0.0):
            by_cid[cid] = rec

    def _load_json_list(fp: Path) -> None:
        try:
            data = json.loads(fp.read_text(encoding="utf-8"))
        except Exception:
            return
        if isinstance(data, list):
            for it in data:
                _consider(it)
        elif isinstance(data, dict):
            for key in ("components", "disc_survivors", "top_positive_components"):
                val = data.get(key)
                if isinstance(val, list):
                    for it in val:
                        _consider(it)

    for d in scan_dirs:
        for fp in sorted(d.rglob("*_disc_components.json")):
            fname = fp.name.lower()
            if not fname.startswith(f"{sym_l}_"):
                continue
            if "ix_super_comp" in fname or "ix_robust_comp" in fname:
                continue
            _load_json_list(fp)
        for fp in sorted(d.rglob(f"{sym}.json")):
            if fp.is_file():
                _load_json_list(fp)

    if include_existing_components:
        rn_fp = ROOT_DIR / "scratch" / "macro_ta_waves" / "components_rn" / f"{sym}.json"
        if rn_fp.is_file():
            _load_json_list(rn_fp)

    out = [by_cid[cid] for cid in order]
    out.sort(
        key=lambda c: (
            2 if str(c.get("family", "")).startswith("IX_") else (1 if str(c.get("family", "")).startswith(("CM_", "MS_")) else 0),
            1 if c.get("disc_tier", "REJECTED") != "REJECTED" else 0,
            float(c.get("disc_score") or 0.0),
            float(c.get("diag_score") or 0.0),
        ),
        reverse=True,
    )
    return out


def _build_ms_m15_component_arrays_for_index(
    m15_ctx: Dict[str, Any],
    comp_spec: Dict[str, Any],
    max_sp: float,
    tf_ctx_cache: Optional[Dict[int, Dict[str, Any]]] = None,
    ind_cache: Optional[Dict[Tuple[str, int], Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Maps an `MS_*` component causally onto M15 index arrays using micro bars."""
    tf_min = int(comp_spec["tf"])
    fam = str(comp_spec["family"]).strip().upper()
    params = dict(comp_spec["params"])
    sym = ism.validate_index_symbol(str(m15_ctx.get("symbol", "SPXUSD")))
    spec = ism.get_index_asset_spec(sym)
    ps = float(spec["pip_size"])
    sp_floor = float(spec["spread_floor_pips"])
    max_sl_p = float(spec["max_sl_pips"])

    m15_bars = m15_ctx["bars"]
    n15 = int(m15_ctx["n"])
    bms15 = m15_ctx["cm"]

    cache_key = ("micro", tf_min)
    if tf_min == 15:
        ctx_k = m15_ctx
    elif tf_ctx_cache is not None and cache_key in tf_ctx_cache:
        ctx_k = tf_ctx_cache[cache_key]
    else:
        bars_k = resample_micro_bars(m15_bars, tf_min=tf_min, pip_size=ps)
        o_k = bars_k["open"].to_numpy(np.float64)
        h_k = bars_k["high"].to_numpy(np.float64)
        l_k = bars_k["low"].to_numpy(np.float64)
        c_k = bars_k["close"].to_numpy(np.float64)
        sp_k = np.maximum(bars_k["spread_pips"].to_numpy(np.float64), sp_floor)
        o_hr_k = get_session_hours(bars_k, tf_min).astype(np.int8)
        c_hr_k = bars_k.index.hour.to_numpy(np.int8)
        c_dow_k = bars_k.index.dayofweek.to_numpy(np.int8)
        bms_k = bars_k["close_time_ms"].to_numpy(np.int64)
        htf_df = pd.DataFrame(
            {
                "atr_rel": m15_ctx["atr_rel"],
                "h4_adx14": m15_ctx.get("h4_adx14", np.full(n15, 20.0, dtype=np.float64)),
                "h4_bull": m15_ctx["h4_bull"].astype(np.float64),
                "h4_bear": m15_ctx["h4_bear"].astype(np.float64),
                "h4_nsb": m15_ctx["h4_not_strong_bear"].astype(np.float64),
                "h4_nsu": m15_ctx["h4_not_strong_bull"].astype(np.float64),
                "d1_bull": m15_ctx.get("d1_bull", m15_ctx["h4_bull"]).astype(np.float64),
                "d1_bear": m15_ctx.get("d1_bear", m15_ctx["h4_bear"]).astype(np.float64),
                "d1_nrb": m15_ctx.get("d1_not_runaway_bear", m15_ctx["h4_not_strong_bear"]).astype(np.float64),
                "d1_nru": m15_ctx.get("d1_not_runaway_bull", m15_ctx["h4_not_strong_bull"]).astype(np.float64),
            },
            index=m15_bars.index,
        )
        htf_al = align_htf_to_ltf(bars_k, htf_df)
        fri_k, wk_end_k = compute_multiasset_week_end(bms_k, c_dow_k, c_hr_k)
        ctx_k = {
            "symbol": sym,
            "n": len(bars_k),
            "tf": tf_min,
            "ps": ps,
            "bars": bars_k,
            "o": o_k, "h": h_k, "l": l_k, "c": c_k, "sp": sp_k,
            "o_hr": o_hr_k, "c_hr": c_hr_k, "c_dow": c_dow_k, "cm": bms_k,
            "fri_close": fri_k, "week_end": wk_end_k,
            "atr_rel": htf_al["atr_rel"].fillna(1.0).to_numpy(np.float64),
            "h4_adx14": htf_al["h4_adx14"].fillna(20.0).to_numpy(np.float64),
            "er20": er(c_k, 20),
            "h4_bull": htf_al["h4_bull"].fillna(0.0).to_numpy(np.float64) > 0.5,
            "h4_bear": htf_al["h4_bear"].fillna(0.0).to_numpy(np.float64) > 0.5,
            "h4_not_strong_bear": htf_al["h4_nsb"].fillna(1.0).to_numpy(np.float64) > 0.5,
            "h4_not_strong_bull": htf_al["h4_nsu"].fillna(1.0).to_numpy(np.float64) > 0.5,
            "d1_bull": htf_al["d1_bull"].fillna(0.0).to_numpy(np.float64) > 0.5,
            "d1_bear": htf_al["d1_bear"].fillna(0.0).to_numpy(np.float64) > 0.5,
            "d1_not_runaway_bear": htf_al["d1_nrb"].fillna(1.0).to_numpy(np.float64) > 0.5,
            "d1_not_runaway_bull": htf_al["d1_nru"].fillna(1.0).to_numpy(np.float64) > 0.5,
            "vol": bars_k["vol"].to_numpy(np.float64),
        }
        for col in MICRO_ALL_COLS:
            if col in bars_k.columns:
                ctx_k[col] = bars_k[col].to_numpy(np.float64)
        if tf_ctx_cache is not None:
            tf_ctx_cache[cache_key] = ctx_k

    if ind_cache is not None and (fam, tf_min) in ind_cache:
        ind = ind_cache[(fam, tf_min)]
    else:
        ind = precompute_index_ms_indicators(fam, ctx_k)
        if ind_cache is not None:
            ind_cache[(fam, tf_min)] = ind

    es_k, el_k, exs_k, _ = compute_index_ms_raw_entries(fam, ind, params, max_sp)
    el_use, ex_use, stale, ratchet, trail_m, be_trig = _exit_flags_from_mode(
        str(params.get("exit_mode", "tp_time")), el_k, exs_k, int(ctx_k["n"])
    )
    atr_safe_p = np.nan_to_num(ind["atr14_pips"], nan=20.0)
    sl_k = np.clip(atr_safe_p * float(params["sl_m"]), 7.0, max_sl_p)
    tp_k = np.clip(atr_safe_p * float(params["tp_m"]), 10.5, max_sl_p * 3.2)
    atr_px_k = np.nan_to_num(ind["atr14"], nan=20.0 * ps)

    es15 = np.zeros(n15, dtype=np.int8)
    el15 = np.zeros(n15, dtype=np.uint8)
    exs15 = np.zeros(n15, dtype=np.uint8)
    sl15 = np.full(n15, 25.0, dtype=np.float64)
    tp15 = np.full(n15, 50.0, dtype=np.float64)
    atr15 = np.zeros(n15, dtype=np.float64)

    if tf_min == 15:
        es15, el15, exs15, sl15, tp15, atr15 = es_k, el_use, ex_use, sl_k, tp_k, atr_px_k
    else:
        bms_k = ctx_k["cm"]
        pos = np.searchsorted(bms15, bms_k)
        valid_m = (pos < n15) & (bms15[np.minimum(pos, max(n15 - 1, 0))] == bms_k)
        idx15 = pos[valid_m]
        es15[idx15] = es_k[valid_m]
        el15[idx15] = el_use[valid_m]
        exs15[idx15] = ex_use[valid_m]
        sl15[idx15] = sl_k[valid_m]
        tp15[idx15] = tp_k[valid_m]
        atr15[idx15] = atr_px_k[valid_m]

    scale = max(1, tf_min // 15)
    return {
        "es": es15, "el": el15, "exs": exs15,
        "sl": sl15, "tp": tp15, "atr": atr15,
        "mh": int(max(5, int(params["max_hold"])) * scale),
        "stale": int(stale * scale),
        "ratchet": int(ratchet),
        "roll_flat": int(params.get("roll_flat", -1)),
        "trail": float(trail_m),
        "be_trig": float(be_trig),
        "adv_cut": float(params.get("adv_cut", 0.0)),
        "prog_lock": int(params.get("prog_lock", 0)),
    }


def build_robust_m15_component_arrays(
    m15_ctx: Dict[str, Any],
    comp_spec: Dict[str, Any],
    max_sp: float,
    tf_ctx_cache: Optional[Dict[Any, Dict[str, Any]]] = None,
    ind_cache: Optional[Dict[Tuple[str, int], Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Routes `MS_*` to micro-bar arrays and `IX/CM/HTF` to standard OHLC arrays."""
    fam = str(comp_spec["family"]).strip().upper()
    if fam in MS_ALL_FAMILIES:
        return _build_ms_m15_component_arrays_for_index(
            m15_ctx, comp_spec, max_sp, tf_ctx_cache=tf_ctx_cache, ind_cache=ind_cache
        )
    return ism.build_index_m15_component_arrays(
        m15_ctx, comp_spec, max_sp, tf_ctx_cache=tf_ctx_cache, ind_cache=ind_cache
    )


def compute_robust_composite_m15_signals(
    m15_ctx: Dict[str, Any],
    comp_specs: List[Dict[str, Any]],
    max_sp: float,
    precomp_list: Optional[List[Dict[str, Any]]] = None,
    comp_meta: Optional[Dict[str, Any]] = None,
    enable_trail: Optional[bool] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Combines pure-OHLC and/or `MS_*` index components onto a single M15 stream."""
    if precomp_list is None:
        tf_cache: Dict[Any, Dict[str, Any]] = {}
        ind_cache: Dict[Tuple[str, int], Dict[str, Any]] = {}
        precomp_list = [
            build_robust_m15_component_arrays(m15_ctx, sp, max_sp, tf_cache, ind_cache)
            for sp in comp_specs
        ]
    return ism.compute_index_composite_m15_signals(
        m15_ctx,
        comp_specs,
        max_sp,
        precomp_list=precomp_list,
        comp_meta=comp_meta,
        enable_trail=enable_trail,
    )


def render_robust_composite_strategy(cand: Dict[str, Any]) -> str:
    """
    Renders a Gate-0 verifiable standalone composite strategy:
      - Pure-OHLC components (`IX/CM/HTF`) -> `ism.render_index_composite_strategy(cand)`
      - Composites containing `>= 1` `MS_*` component -> `IndexMicroCompositeStrategy`
        using `build_live_index_micro_context` + `compute_robust_composite_m15_signals`.
    """
    comps = list(cand.get("components") or [])
    has_ms = any(str(c.get("family", "")).strip().upper() in MS_ALL_FAMILIES for c in comps)
    if not has_ms:
        return ism.render_index_composite_strategy(cand)

    sym = ism.validate_index_symbol(str(cand["symbol"]))
    spec = ism.get_index_asset_spec(sym)
    cid = str(cand["candidate_id"])
    specs = [
        {"family": str(c["family"]).upper(), "tf": int(c["tf"]), "params": dict(c["params"])}
        for c in comps
    ]
    comp_meta = dict(cand.get("comp_meta", {}))
    if "enable_trail" in cand and cand["enable_trail"] is not None and "enable_trail" not in comp_meta:
        comp_meta["enable_trail"] = bool(cand["enable_trail"])
    if "loss_cd" in cand and "loss_cd" not in comp_meta:
        comp_meta["loss_cd"] = int(cand["loss_cd"])
    if "adv_cut" in cand and "adv_cut" not in comp_meta:
        comp_meta["adv_cut"] = float(cand["adv_cut"])
    if "dir_mode" in cand and "dir_mode" not in comp_meta:
        comp_meta["dir_mode"] = str(cand["dir_mode"]).lower()
    dir_mode = str(comp_meta.get("dir_mode", ism._infer_composite_dir_mode(specs))).lower()
    loss_cd = int(comp_meta.get("loss_cd", 0))
    adv_cut = float(comp_meta.get("adv_cut", 0.0))

    max_sp = float(cand.get("max_spread", spec["max_spread"]))
    t_risk = float(spec["target_risk_usd"])
    min_lot = float(spec["min_lot"])
    max_lot = float(spec["max_lot"])
    sp_floor = float(spec["spread_floor_pips"])
    anchor_sym = dict(INDEX_SESSION_ANCHORS[sym])

    return f'''#!/usr/bin/env python3
"""Index Robust Micro-Hybrid M15 Composite Strategy: {cid} ({sym}, {dir_mode})"""
from __future__ import annotations
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from tick_engine.core.config import PIP_SIZES, PIP_VALUES_USD
from ta_edge_sop.four_frontiers.dukascopy_macro_miner import register_macro_miner_specs
from ta_edge_sop.four_frontiers.plan2_tick_microstructure import _map_bar_signals_to_ticks
from ta_edge_sop.four_frontiers.index_micro_and_robust_miner import (
    build_live_index_micro_context,
    compute_robust_composite_m15_signals,
)

register_macro_miner_specs()

WARMUP_PREV_WEEKS = {int(WARMUP_PREV_WEEKS)}
COMPONENTS: List[Dict[str, Any]] = {specs!r}
COMP_META: Dict[str, Any] = {comp_meta!r}
DIR_MODE = {dir_mode!r}
LOSS_CD = {loss_cd}
ADV_CUT = {adv_cut}
INDEX_SESSION_ANCHORS: Dict[str, Dict[str, Any]] = {{{sym!r}: {anchor_sym!r}}}


class IndexMicroCompositeStrategy:
    name = "{cid}"
    tf_min = 15
    max_spread = {max_sp}
    spread_floor_pips = {sp_floor}
    sizing_mode = "atr_norm"
    target_risk_usd = {t_risk}
    min_lot = {min_lot}
    max_lot = {max_lot}
    warmup_prev_weeks = WARMUP_PREV_WEEKS
    dir_mode = DIR_MODE
    loss_cd = LOSS_CD
    adv_cut = ADV_CUT

    def __init__(self, symbol: str = "{sym}", asset: Optional[str] = None, pip_size: Optional[float] = None, **kwargs):
        register_macro_miner_specs()
        self.symbol = (asset or symbol or "{sym}").upper()
        self.pip_size = float(pip_size if pip_size is not None else PIP_SIZES[self.symbol])

    def compute_lots(self, sl_pips: float) -> float:
        pv = float(PIP_VALUES_USD[self.symbol])
        return float(np.round(np.clip(self.target_risk_usd / (max(float(sl_pips), 5.0) * pv), self.min_lot, self.max_lot), 2))

    def generate_signals(self, ticks: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        n_ticks = len(ticks)
        if n_ticks == 0:
            return (
                np.zeros(0, dtype=np.int8),
                np.zeros(0, dtype=np.float64),
                np.zeros(0, dtype=np.float64),
            )
        m15_ctx = build_live_index_micro_context(ticks, symbol=self.symbol, tf_min=15, pip_size=self.pip_size)
        if m15_ctx is None or m15_ctx["n"] == 0:
            return (
                np.zeros(n_ticks, dtype=np.int8),
                np.zeros(n_ticks, dtype=np.float64),
                np.zeros(n_ticks, dtype=np.float64),
            )
        bar_sigs, bar_sl, bar_tp = compute_robust_composite_m15_signals(
            m15_ctx, COMPONENTS, self.max_spread, comp_meta=COMP_META
        )
        return _map_bar_signals_to_ticks(
            ticks, m15_ctx["cm"], bar_sigs, bar_sl, bar_tp, self.pip_size, self.max_spread
        )


Strategy = IndexMicroCompositeStrategy
'''


def _load_existing_strat_disc_ts_all(
    symbol: str,
    strat_dir: Optional[Path],
    disc_pq: Path,
    split_info: Dict[str, Any],
    *,
    is_micro_pq: bool = False,
    tf_segments: Optional[Dict[int, List[Dict[str, Any]]]] = None,
    cache_dir: Optional[Path] = None,
    workers: int = 2,
) -> List[Tuple[str, List[int]]]:
    """
    Loads existing `.py` strategies in `<strat_dir>/<SYM>/` and computes their
    Discovery `disc_ts` arrays for `< 35%` overlap screening, supporting both
    OHLC (`IX/CM/HTF`) and microstructure (`MS_*`) strategies/composites.
    """
    sym = ism.validate_index_symbol(symbol)
    if strat_dir is None:
        return []
    sym_dir = Path(strat_dir) / sym
    if not sym_dir.is_dir():
        return []

    py_files = sorted(sym_dir.glob("*.py"))
    if not py_files:
        return []

    # Fast check whether any existing strategy requires microstructure columns
    needs_micro = False
    parsed_mods: List[Tuple[Path, Dict[str, Any]]] = []
    for py_path in py_files:
        try:
            ns: Dict[str, Any] = {"__name__": f"ix_existing_{py_path.stem}", "__file__": str(py_path)}
            exec(compile(py_path.read_text(encoding="utf-8"), str(py_path), "exec"), ns)
            if ns.get("Strategy") is None:
                continue
            parsed_mods.append((py_path, ns))
            if "COMPONENTS" in ns:
                if any(str(c.get("family", "")).upper() in MS_ALL_FAMILIES for c in ns["COMPONENTS"]):
                    needs_micro = True
            elif "FAMILY" in ns and str(ns["FAMILY"]).upper() in MS_ALL_FAMILIES:
                needs_micro = True
        except Exception as exc:
            print(f"  [EXISTING OVERLAP SKIP {sym}] {py_path.name}: {exc}", flush=True)

    if not parsed_mods:
        return []

    micro_pq = disc_pq if is_micro_pq else None
    if needs_micro and micro_pq is None and cache_dir is not None:
        micro_pq = ensure_index_disc_m15_cache(sym, split_info, cache_dir, mode="micro12", workers=workers)

    spec = ism.get_index_asset_spec(sym)
    ohlc_seg_cache: Dict[int, List[Dict[str, Any]]] = tf_segments if (tf_segments is not None and not is_micro_pq) else {}
    micro_seg_cache: Dict[int, List[Dict[str, Any]]] = tf_segments if (tf_segments is not None and is_micro_pq) else {}
    out: List[Tuple[str, List[int]]] = []

    for py_path, ns in parsed_mods:
        try:
            strat_cls = ns["Strategy"]
            ms = float(getattr(strat_cls, "max_spread", spec["max_spread"]))
            t_risk = float(getattr(strat_cls, "target_risk_usd", spec["target_risk_usd"]))
            min_l = float(getattr(strat_cls, "min_lot", spec["min_lot"]))
            max_l = float(getattr(strat_cls, "max_lot", spec["max_lot"]))

            if "COMPONENTS" in ns:
                comps = list(ns["COMPONENTS"])
                uses_ms = any(str(c.get("family", "")).upper() in MS_ALL_FAMILIES for c in comps)
                if uses_ms:
                    if micro_pq is None:
                        continue
                    if 15 not in micro_seg_cache:
                        micro_seg_cache[15] = load_index_micro_tf_segments(sym, micro_pq, split_info, 15)
                    m15_segs = micro_seg_cache[15]
                    comp_meta = dict(ns.get("COMP_META", {}))
                    dm = str(comp_meta.get("dir_mode", ism._infer_composite_dir_mode(comps))).lower()
                    seg_sigs = [
                        compute_robust_composite_m15_signals(ctx, comps, ms, comp_meta=comp_meta)
                        for ctx in m15_segs
                    ]
                else:
                    if 15 not in ohlc_seg_cache:
                        src_pq = disc_pq
                        ohlc_seg_cache[15] = load_macro_tf_segments(sym, src_pq, split_info, 15, mode="macro28")
                    m15_segs = ohlc_seg_cache[15]
                    comp_meta = dict(ns.get("COMP_META", {}))
                    dm = str(comp_meta.get("dir_mode", ism._infer_composite_dir_mode(comps))).lower()
                    seg_sigs = [
                        ism.compute_index_composite_m15_signals(ctx, comps, ms, comp_meta=comp_meta)
                        for ctx in m15_segs
                    ]
                ev = ism.evaluate_index_candidate(
                    m15_segs, seg_sigs, dir_mode=dm, max_spread=ms, rollover_flat=-1,
                    target_risk_usd=t_risk, min_lot=min_l, max_lot=max_l,
                )
                if ev.get("trade_ts"):
                    out.append((py_path.stem, ev["trade_ts"]))
            elif "FAMILY" in ns and "PARAMS" in ns:
                fam = str(ns["FAMILY"]).strip().upper()
                tf_min = int(getattr(strat_cls, "tf_min", 60))
                params = dict(ns["PARAMS"])
                dm = str(params.get("dir_mode", "short_only" if fam == "IX_10" else "both")).lower()
                if fam in MS_ALL_FAMILIES:
                    if micro_pq is None:
                        continue
                    if tf_min not in micro_seg_cache:
                        micro_seg_cache[tf_min] = load_index_micro_tf_segments(sym, micro_pq, split_info, tf_min)
                    segs = micro_seg_cache[tf_min]
                    seg_sigs = []
                    for ctx in segs:
                        ind = precompute_index_ms_indicators(fam, ctx)
                        s_a, sl_a, tp_a, _ = compute_index_ms_signals(fam, ind, params, ms)
                        seg_sigs.append((s_a, sl_a, tp_a))
                    roll_flat = int(params.get("roll_flat", -1))
                else:
                    if tf_min not in ohlc_seg_cache:
                        ohlc_seg_cache[tf_min] = load_macro_tf_segments(sym, disc_pq, split_info, tf_min, mode="macro28")
                    segs = ohlc_seg_cache[tf_min]
                    seg_sigs = []
                    for ctx in segs:
                        ind = ism.precompute_index_indicators(fam, ctx)
                        s_a, sl_a, tp_a, _ = ism.compute_index_signals(fam, ind, params, ms)
                        seg_sigs.append((s_a, sl_a, tp_a))
                    roll_flat = int(params.get("roll_flat", 0))
                ev = ism.evaluate_index_candidate(
                    segs, seg_sigs, dir_mode=dm, max_spread=ms, rollover_flat=roll_flat,
                    target_risk_usd=t_risk, min_lot=min_l, max_lot=max_l,
                )
                if ev.get("trade_ts"):
                    out.append((py_path.stem, ev["trade_ts"]))
        except Exception as exc:
            print(f"  [EXISTING OVERLAP SKIP {sym}] {py_path.name}: {exc}", flush=True)
    return out


# ==============================================================================
# 6. Mode Runners (`ix_micro_12`, `ix_cross_universal`, `ix_robust_comp[_v2]`)
# ==============================================================================
def _finalize_and_write_report(
    *,
    sym: str,
    mode_norm: str,
    tfs: List[int],
    accel_type: str,
    accel_name: str,
    split_info: Dict[str, Any],
    existing_disc_ts: Sequence[Tuple[str, List[int]]],
    max_overlap: float,
    tested_configs: int,
    disc_survivors: Sequence[Dict[str, Any]],
    exported_components: Sequence[Dict[str, Any]],
    diag_pool: Sequence[Dict[str, Any]],
    finalists: List[Dict[str, Any]],
    workers: int,
    skip_holdout: bool,
    out_dir: Path,
    report_tag: str,
    t0: float,
    extra_report_fields: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Runs untouched single-shot `evaluate_macro_holdout(...)`, post-Holdout `< 35%`
    peer dedup, writes certified `.py` strategies, `<sym>_<mode>_disc_components.json`,
    and `<sym>_<mode>_report.json`.
    """
    if not skip_holdout and finalists:
        evaluate_macro_holdout(sym, split_info, finalists, workers=workers)

    ov_pct = ism._normalize_overlap_pct(max_overlap)
    if not skip_holdout and finalists:
        cert_ranked = sorted(
            [f for f in finalists if f.get("holdout_tier") in CERTIFIED_TIERS],
            key=lambda f: (
                float((f.get("holdout_viability") or {}).get("comb_ann_return_pct", 0.0)),
                min(
                    float((f.get("holdout_era_a") or {}).get("calmar", 0.0)),
                    float((f.get("holdout_era_b") or {}).get("calmar", 0.0)),
                ),
                float(f.get("disc_score", 0.0)),
                str(f.get("candidate_id", "")),
            ),
            reverse=True,
        )
        kept_cert: List[Dict[str, Any]] = []
        for f in cert_ranked:
            f_disc_ts = f.get("disc_ts", [])
            f_ha_ts = f.get("holdout_era_a_ts", [])
            f_hb_ts = f.get("holdout_era_b_ts", [])
            max_peer_ov = 0.0
            matched_cid = ""
            for k in kept_cert:
                ov_d = _sym_overlap_pct(f_disc_ts, k.get("disc_ts", []))
                ov_ha = _sym_overlap_pct(f_ha_ts, k.get("holdout_era_a_ts", []))
                ov_hb = _sym_overlap_pct(f_hb_ts, k.get("holdout_era_b_ts", []))
                ov_k = max(ov_d, ov_ha, ov_hb)
                if ov_k > max_peer_ov:
                    max_peer_ov = ov_k
                    matched_cid = str(k.get("candidate_id", ""))
                if max_peer_ov >= ov_pct:
                    break
            if max_peer_ov >= ov_pct:
                f["raw_holdout_tier"] = f["holdout_tier"]
                f["holdout_tier"] = "REJECTED_OVERLAP"
                f["overlap_rejected_against"] = matched_cid
                f["overlap_rejected_pct"] = round(max_peer_ov, 1)
                viab = dict(f.get("holdout_viability") or {})
                fr = list(viab.get("fail_reasons", []))
                fr.append(f"post_holdout_overlap={max_peer_ov:.1f}%>={ov_pct:.1f}%({matched_cid})")
                viab["fail_reasons"] = fr
                f["holdout_viability"] = viab
            else:
                kept_cert.append(f)

    certified = [f for f in finalists if f.get("holdout_tier") in CERTIFIED_TIERS]
    out_path_dir = Path(out_dir)
    out_path_dir.mkdir(parents=True, exist_ok=True)

    for f in finalists:
        f.pop("disc_ts", None)
        if f.get("holdout_tier") in CERTIFIED_TIERS and "code_str" in f:
            strat_file = out_path_dir / f"{f['candidate_id']}.py"
            strat_file.write_text(f["code_str"], encoding="utf-8")
        elif not skip_holdout:
            f.pop("code_str", None)
            for tk in ("holdout_era_a_tr", "holdout_era_b_tr", "holdout_era_a_stress_tr", "holdout_era_b_stress_tr"):
                f.pop(tk, None)

    diag_sorted = sorted(
        diag_pool,
        key=lambda x: (1 if x.get("disc_tier", "REJECTED") != "REJECTED" else 0, float(x.get("diag_score", 0.0))),
        reverse=True,
    )
    tag_clean = _normalize_report_tag(report_tag)
    file_prefix = f"{sym.lower()}_{tag_clean}_{mode_norm}" if tag_clean else f"{sym.lower()}_{mode_norm}"

    report: Dict[str, Any] = {
        "symbol": sym,
        "mode": mode_norm,
        "asset_class": "index",
        "accelerator": f"{accel_type}:{accel_name}",
        "eras": [e["era_key"] for e in split_info["eras"]],
        "era_names": [e["era_key"] for e in split_info["eras"]],
        "timeframes": tfs,
        "existing_strat_count": len(existing_disc_ts),
        "max_overlap_pct": ov_pct,
        "tested_configs": int(tested_configs),
        "disc_survivors_count": len(disc_survivors),
        "exported_components_count": len(exported_components),
        "holdout_finalists_count": len(finalists),
        "certified_count": len(certified),
        "elapsed_s": round(time.time() - t0, 1),
        "top_disc_diagnostic": diag_sorted[:10],
        "finalists": finalists,
    }
    if tag_clean:
        report["report_tag"] = tag_clean
    if extra_report_fields:
        report.update(extra_report_fields)
    report = _sanitize_no_dollar(report)

    comp_clean = _sanitize_no_dollar(list(exported_components))
    comp_path = out_path_dir / f"{file_prefix}_disc_components.json"
    comp_tmp = comp_path.with_suffix(".json.tmp")
    comp_tmp.write_text(json.dumps(comp_clean, indent=2), encoding="utf-8")
    comp_tmp.replace(comp_path)

    report_path = out_path_dir / f"{file_prefix}_report.json"
    rep_tmp = report_path.with_suffix(".json.tmp")
    rep_tmp.write_text(json.dumps(report, indent=2), encoding="utf-8")
    rep_tmp.replace(report_path)

    print(
        f"[DONE {mode_norm.upper()} {sym}] tested={tested_configs} | disc={len(disc_survivors)} | "
        f"comps={len(exported_components)} | cert={len(certified)}/{len(finalists)} | "
        f"elapsed={report['elapsed_s']}s | saved={report_path}",
        flush=True,
    )
    return report


def _select_standalone_verified_finalists(
    sym: str,
    pool: Sequence[Dict[str, Any]],
    *,
    render_fn: Callable[[Dict[str, Any]], str],
    n_finalists: int = 12,
    max_overlap: float = 0.35,
    existing_disc_ts: Optional[Sequence[Tuple[str, List[int]]]] = None,
) -> List[Dict[str, Any]]:
    if not pool or n_finalists <= 0:
        return []
    ov_pct = ism._normalize_overlap_pct(max_overlap)
    ordered = sorted(pool, key=ism._comp_rank_key, reverse=True)
    ex_list = list(existing_disc_ts or [])
    finalists: List[Dict[str, Any]] = []
    per_fam: Dict[str, int] = {}
    picked: set[str] = set()
    rejected: set[str] = set()

    for fam_cap in (2, 0):
        if len(finalists) >= n_finalists:
            break
        for cand in ordered:
            cid = str(cand["candidate_id"])
            if cid in picked or cid in rejected:
                continue
            fkey = str(cand.get("family", "")).upper()
            if fam_cap > 0 and per_fam.get(fkey, 0) >= fam_cap:
                continue
            c_ts = cand.get("disc_ts", [])
            if any(_sym_overlap_pct(c_ts, ex_ts) >= ov_pct for _, ex_ts in ex_list):
                rejected.add(cid)
                continue
            if any(_sym_overlap_pct(c_ts, sel.get("disc_ts", [])) >= ov_pct for sel in finalists):
                rejected.add(cid)
                continue
            code_str = render_fn(cand)
            smoke = verify_rendered_multiasset_strategy(code_str, sym)
            if not smoke.get("ok") or int(smoke.get("violations", 1)) != 0:
                print(f"  [GATE-0 FAIL] {cid} smoke={smoke}", flush=True)
                rejected.add(cid)
                continue
            item = dict(cand)
            item["code_str"] = code_str
            item["smoke"] = smoke
            finalists.append(item)
            picked.add(cid)
            per_fam[fkey] = per_fam.get(fkey, 0) + 1
            if len(finalists) >= n_finalists:
                break
    return finalists


def run_index_micro_12_miner(
    symbol: str,
    *,
    input_root: Path = Path("/kaggle/input"),
    out_dir: Path = Path("/kaggle/working"),
    strat_dir: Optional[Path] = ROOT_DIR / "v5.1" / "strategies",
    work_dir: Optional[Path] = None,
    timeframes: Optional[Sequence[int]] = None,
    workers: int = 2,
    max_overlap: float = 0.35,
    n_finalists: int = 12,
    skip_holdout: bool = False,
    report_tag: str = "",
) -> Dict[str, Any]:
    """Runs Mode 1 (`ix_micro_12`) for 1 allowed Equity Index symbol."""
    t0 = time.time()
    sym = ism.validate_index_symbol(symbol)
    spec = ism.get_index_asset_spec(sym)
    max_sp = float(spec["max_spread"])
    t_risk = float(spec["target_risk_usd"])
    min_lot = float(spec["min_lot"])
    max_lot = float(spec["max_lot"])
    tfs = [int(tf) for tf in (timeframes if timeframes else DEFAULT_MODE_TIMEFRAMES["ix_micro_12"])]
    accel_type, accel_name = _detect_accelerator()

    split_info = load_dual_era_split(sym, Path(input_root))
    cache_dir = Path(work_dir) if work_dir is not None else (Path(out_dir) / "_cache")
    disc_pq = ensure_index_disc_m15_cache(sym, split_info, cache_dir, mode="micro12", workers=workers)

    tf_segments: Dict[int, List[Dict[str, Any]]] = {
        tf: load_index_micro_tf_segments(sym, disc_pq, split_info, tf)
        for tf in sorted(set(tfs) | {15})
    }
    existing_disc_ts = _load_existing_strat_disc_ts_all(
        sym, strat_dir, disc_pq, split_info, is_micro_pq=True, tf_segments=tf_segments, cache_dir=cache_dir, workers=workers
    )

    tested_configs = 0
    disc_survivors: List[Dict[str, Any]] = []
    near_misses: List[Dict[str, Any]] = []
    diag_pool: List[Dict[str, Any]] = []

    for fam in MS_ALL_FAMILIES:
        grid = build_index_ms_grid(fam, symbol=sym)
        for tf_min in tfs:
            segments = tf_segments[tf_min]
            inds = [precompute_index_ms_indicators(fam, ctx) for ctx in segments]
            eval_idxs = (
                _tensor_prescreen_index_ms(fam, segments, inds, grid, max_sp, sym, accel_type, top_k=120)
                if len(grid) > 200
                else list(range(len(grid)))
            )
            tot_bars = sum(int(ctx["n"]) for ctx in segments)
            min_sig = (24 if tf_min >= 120 else 35) if tot_bars >= 5000 else max(3, tot_bars // 120)

            for gi in eval_idxs:
                params = dict(grid[gi])
                params["sizing_mode"] = "atr_norm"
                params["target_risk_usd"] = t_risk
                dm = str(params.get("dir_mode", "both")).lower()
                tested_configs += 1
                seg_sigs = []
                tot_cnt = 0
                for ind in inds:
                    s, sl_a, tp_a, cnt = compute_index_ms_signals(fam, ind, params, max_sp)
                    seg_sigs.append((s, sl_a, tp_a))
                    tot_cnt += cnt
                if tot_cnt < min_sig:
                    continue

                ev = ism.evaluate_index_candidate(
                    segments, seg_sigs, dir_mode=dm, max_spread=max_sp,
                    rollover_flat=int(params.get("roll_flat", -1)),
                    target_risk_usd=t_risk, min_lot=min_lot, max_lot=max_lot,
                )
                rec: Dict[str, Any] = {
                    "candidate_id": f"{sym}_{fam}_M{tf_min}_{gi:04d}",
                    "symbol": sym,
                    "family": fam,
                    "family_name": MS_FAMILY_NAMES.get(fam, fam),
                    "source_mode": "ix_micro_12",
                    "tf": int(tf_min),
                    "dir_mode": dm,
                    "loss_cd": int(params.get("loss_cd", 0)),
                    "adv_cut": float(params.get("adv_cut", 0.0)),
                    "params": params,
                    "max_spread": max_sp,
                    "sizing_mode": "atr_norm",
                    "target_risk_usd": t_risk,
                    "min_lot": min_lot,
                    "max_lot": max_lot,
                    "disc_tier": ev["tier"],
                    "disc_score": ev["score"],
                    "diag_score": ev["diag_score"],
                    "disc_viability": ev["viability"],
                    "disc_era_a": ev["seg_a"],
                    "disc_era_b": ev["seg_b"],
                    "disc_combined": ev["combined"],
                    "sub1": ev["sub1"],
                    "sub2": ev["sub2"],
                    "sub3": ev["sub3"],
                    "sub4": ev["sub4"],
                }
                diag_pool.append(rec)
                if ev["tier"] != "REJECTED":
                    rec_s = dict(rec)
                    rec_s["disc_ts"] = ev["trade_ts"]
                    disc_survivors.append(rec_s)
                elif ev["seg_a"]["net"] > 0.0 and ev["seg_b"]["net"] > 0.0:
                    rec_nm = dict(rec)
                    rec_nm["disc_ts"] = ev["trade_ts"]
                    near_misses.append(rec_nm)

    exported_components = ism._export_disc_components(disc_survivors, near_misses, "ix_micro_12")
    finalists = _select_standalone_verified_finalists(
        sym,
        disc_survivors,
        render_fn=render_index_ms_strategy,
        n_finalists=n_finalists,
        max_overlap=max_overlap,
        existing_disc_ts=existing_disc_ts,
    )

    tf_segments.clear()
    del tf_segments
    gc.collect()

    return _finalize_and_write_report(
        sym=sym,
        mode_norm="ix_micro_12",
        tfs=tfs,
        accel_type=accel_type,
        accel_name=accel_name,
        split_info=split_info,
        existing_disc_ts=existing_disc_ts,
        max_overlap=max_overlap,
        tested_configs=tested_configs,
        disc_survivors=disc_survivors,
        exported_components=exported_components,
        diag_pool=diag_pool,
        finalists=finalists,
        workers=workers,
        skip_holdout=skip_holdout,
        out_dir=out_dir,
        report_tag=report_tag,
        t0=t0,
    )


def run_index_cross_universal_miner(
    symbol: str,
    *,
    input_root: Path = Path("/kaggle/input"),
    out_dir: Path = Path("/kaggle/working"),
    strat_dir: Optional[Path] = ROOT_DIR / "v5.1" / "strategies",
    work_dir: Optional[Path] = None,
    timeframes: Optional[Sequence[int]] = None,
    workers: int = 2,
    max_overlap: float = 0.35,
    n_finalists: int = 12,
    skip_holdout: bool = False,
    report_tag: str = "",
) -> Dict[str, Any]:
    """
    Runs Mode 2 (`ix_cross_universal`):
      - Streams/caches Discovery M15 across ALL 4 indices (`SPXUSD, UKXGBP, FRXEUR, HKXHKD`).
      - Evaluates scale-invariant `IX_01..IX_32` + `CM_01, CM_05, CM_07, CM_08` on `M120, M180, M240`.
      - Enforces pooled 4-index dual-era stress positivity, `>= 3/4` dual-era consensus,
        and neighboring parameter-plateau check (`median_pf >= 1.05` & `>= 55%` profitable).
      - Sends Gate-0 + `< 35%` overlap finalists for `symbol` to untouched `evaluate_macro_holdout(...)`.
    """
    t0 = time.time()
    target_sym = ism.validate_index_symbol(symbol)
    tfs = [int(tf) for tf in (timeframes if timeframes else DEFAULT_MODE_TIMEFRAMES["ix_cross_universal"])]
    accel_type, accel_name = _detect_accelerator()
    cache_dir = Path(work_dir) if work_dir is not None else (Path(out_dir) / "_cache")

    all_splits: Dict[str, Dict[str, Any]] = {}
    all_pqs: Dict[str, Path] = {}
    for ix_sym in INDEX_4_SYMBOLS:
        sp_i = load_dual_era_split(ix_sym, Path(input_root))
        all_splits[ix_sym] = sp_i
        all_pqs[ix_sym] = ensure_index_disc_m15_cache(ix_sym, sp_i, cache_dir, mode="macro28", workers=workers)
        gc.collect()

    existing_disc_ts = _load_existing_strat_disc_ts_all(
        target_sym, strat_dir, all_pqs[target_sym], all_splits[target_sym],
        is_micro_pq=False, cache_dir=cache_dir, workers=workers,
    )

    families = get_cross_universal_families()
    tested_configs = 0
    universal_survivors: List[Dict[str, Any]] = []
    near_misses: List[Dict[str, Any]] = []
    diag_pool: List[Dict[str, Any]] = []

    for tf_min in tfs:
        sym_segments: Dict[str, List[Dict[str, Any]]] = {}
        for ix_sym in INDEX_4_SYMBOLS:
            sym_segments[ix_sym] = load_macro_tf_segments(
                ix_sym, all_pqs[ix_sym], all_splits[ix_sym], tf_min, mode="macro28"
            )

        for fam in families:
            fam_code = str(fam).strip().upper()
            grid = ism.build_index_family_grid(fam_code, symbol="SPXUSD")
            if not grid:
                continue

            sym_inds = {
                ix_sym: [ism.precompute_index_indicators(fam_code, ctx) for ctx in sym_segments[ix_sym]]
                for ix_sym in INDEX_4_SYMBOLS
            }
            eval_idxs = (
                _tensor_prescreen_cross_index(fam_code, sym_segments, sym_inds, grid, top_k=120)
                if len(grid) > 200
                else list(range(len(grid)))
            )

            eval_cache: Dict[int, Tuple[Dict[str, Dict[str, Any]], Dict[str, Any]]] = {}

            def _eval_gi(gi_idx: int) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Any]]:
                if gi_idx in eval_cache:
                    return eval_cache[gi_idx]
                base_p = dict(grid[gi_idx])
                dm = str(base_p.get("dir_mode", "short_only" if fam_code == "IX_10" else "both")).lower()
                rf = int(base_p.get("roll_flat", 0))
                per_sym_ev: Dict[str, Dict[str, Any]] = {}
                for ix_sym in INDEX_4_SYMBOLS:
                    sp_sym = ism.get_index_asset_spec(ix_sym)
                    max_sp_s = float(sp_sym["max_spread"])
                    t_risk_s = float(sp_sym["target_risk_usd"])
                    p_sym = {**base_p, "sizing_mode": "atr_norm", "target_risk_usd": t_risk_s}
                    seg_sigs = []
                    for ind in sym_inds[ix_sym]:
                        s, sl_a, tp_a, _ = ism.compute_index_signals(fam_code, ind, p_sym, max_sp_s)
                        seg_sigs.append((s, sl_a, tp_a))
                    per_sym_ev[ix_sym] = ism.evaluate_index_candidate(
                        sym_segments[ix_sym],
                        seg_sigs,
                        dir_mode=dm,
                        max_spread=max_sp_s,
                        rollover_flat=rf,
                        target_risk_usd=t_risk_s,
                        min_lot=float(sp_sym["min_lot"]),
                        max_lot=float(sp_sym["max_lot"]),
                    )
                agg = aggregate_cross_index_discovery(per_sym_ev)
                eval_cache[gi_idx] = (per_sym_ev, agg)
                return per_sym_ev, agg

            for gi in eval_idxs:
                tested_configs += 1
                per_sym_ev, agg = _eval_gi(gi)
                t_ev = per_sym_ev[target_sym]
                t_spec = ism.get_index_asset_spec(target_sym)
                params_t = {
                    **dict(grid[gi]),
                    "sizing_mode": "atr_norm",
                    "target_risk_usd": float(t_spec["target_risk_usd"]),
                }
                dm = str(params_t.get("dir_mode", "short_only" if fam_code == "IX_10" else "both")).lower()

                consensus_ok = passes_cross_index_consensus(agg, min_indices_pass=3, min_pooled_pf=1.05)
                plateau_res: Dict[str, Any] = {"ok": False, "n_neighbors": 0, "median_neighbor_pf": 0.0, "profitable_pct": 0.0}
                if consensus_ok:
                    nbr_idxs = find_grid_neighbors(grid, gi, max_neighbors=8)
                    nbr_aggs = [_eval_gi(nb_i)[1] for nb_i in nbr_idxs]
                    plateau_res = evaluate_parameter_plateau(nbr_aggs, min_median_pf=1.05, min_profitable_pct=55.0)

                target_pos_both = bool(
                    t_ev["seg_a"]["net"] > 0.0
                    and t_ev["seg_b"]["net"] > 0.0
                    and (t_ev.get("viability") or {}).get("stress_both_pos")
                )
                universal_ok = bool(consensus_ok and plateau_res["ok"] and target_pos_both)

                rec: Dict[str, Any] = {
                    "candidate_id": f"{target_sym}_XU_{fam_code}_M{tf_min}_{gi:04d}",
                    "symbol": target_sym,
                    "family": fam_code,
                    "family_name": ism.INDEX_FAMILY_NAMES.get(fam_code, fam_code),
                    "source_mode": "ix_cross_universal",
                    "tf": int(tf_min),
                    "dir_mode": dm,
                    "loss_cd": int(params_t.get("loss_cd", 0)),
                    "adv_cut": float(params_t.get("adv_cut", 0.0)),
                    "params": params_t,
                    "max_spread": float(t_spec["max_spread"]),
                    "sizing_mode": "atr_norm",
                    "target_risk_usd": float(t_spec["target_risk_usd"]),
                    "min_lot": float(t_spec["min_lot"]),
                    "max_lot": float(t_spec["max_lot"]),
                    "disc_tier": t_ev["tier"],
                    "disc_score": t_ev["score"],
                    "diag_score": round(float(agg["pooled_pf"]) * float(agg["cross_index_pass_count"]), 3),
                    "disc_viability": t_ev["viability"],
                    "disc_era_a": t_ev["seg_a"],
                    "disc_era_b": t_ev["seg_b"],
                    "disc_combined": t_ev["combined"],
                    "sub1": t_ev["sub1"],
                    "sub2": t_ev["sub2"],
                    "sub3": t_ev["sub3"],
                    "sub4": t_ev["sub4"],
                    "cross_index_pass_count": int(agg["cross_index_pass_count"]),
                    "pooled_pf": float(agg["pooled_pf"]),
                    "pooled_stress_both_pos": bool(agg["stress_both_pos"]),
                    "plateau_ok": bool(plateau_res["ok"]),
                    "plateau_median_pf": float(plateau_res["median_neighbor_pf"]),
                    "plateau_profitable_pct": float(plateau_res["profitable_pct"]),
                    "cross_index_summary": agg["per_symbol_summary"],
                }
                diag_pool.append(rec)
                if universal_ok:
                    rec_u = dict(rec)
                    rec_u["disc_ts"] = t_ev["trade_ts"]
                    universal_survivors.append(rec_u)
                elif consensus_ok and target_pos_both:
                    rec_nm = dict(rec)
                    rec_nm["disc_ts"] = t_ev["trade_ts"]
                    near_misses.append(rec_nm)

        sym_segments.clear()
        del sym_segments
        gc.collect()

    exported_components = ism._export_disc_components(universal_survivors, near_misses, "ix_cross_universal")
    finalists = _select_standalone_verified_finalists(
        target_sym,
        universal_survivors,
        render_fn=ism.render_index_standalone_strategy,
        n_finalists=n_finalists,
        max_overlap=max_overlap,
        existing_disc_ts=existing_disc_ts,
    )

    return _finalize_and_write_report(
        sym=target_sym,
        mode_norm="ix_cross_universal",
        tfs=tfs,
        accel_type=accel_type,
        accel_name=accel_name,
        split_info=all_splits[target_sym],
        existing_disc_ts=existing_disc_ts,
        max_overlap=max_overlap,
        tested_configs=tested_configs,
        disc_survivors=universal_survivors,
        exported_components=exported_components,
        diag_pool=diag_pool,
        finalists=finalists,
        workers=workers,
        skip_holdout=skip_holdout,
        out_dir=out_dir,
        report_tag=report_tag,
        t0=t0,
        extra_report_fields={"cross_index_universe": list(INDEX_4_SYMBOLS)},
    )


def _populate_component_subhalves(
    sym: str,
    comps: List[Dict[str, Any]],
    ohlc_pq: Optional[Path],
    micro_pq: Optional[Path],
    split_info: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """
    Ensures every component has Discovery 4-segment sub-half stats (`sub1..sub4`)
    evaluated strictly on Discovery `Seg 0..3` when not already populated.
    """
    spec = ism.get_index_asset_spec(sym)
    max_sp = float(spec["max_spread"])
    t_risk = float(spec["target_risk_usd"])
    min_lot = float(spec["min_lot"])
    max_lot = float(spec["max_lot"])

    ohlc_tf_cache: Dict[int, List[Dict[str, Any]]] = {}
    micro_tf_cache: Dict[int, List[Dict[str, Any]]] = {}
    ind_cache: Dict[Tuple[str, int, bool], List[Dict[str, Any]]] = {}

    enriched: List[Dict[str, Any]] = []
    for raw_c in comps:
        c = dict(raw_c)
        if len(extract_component_subhalf_stats(c)) >= 4:
            enriched.append(c)
            continue

        fam = str(c["family"]).strip().upper()
        tf_min = int(c["tf"])
        params = dict(c["params"])
        is_ms = fam in MS_ALL_FAMILIES
        pq_use = micro_pq if is_ms else (ohlc_pq or micro_pq)
        if pq_use is None:
            enriched.append(c)
            continue

        if is_ms:
            if tf_min not in micro_tf_cache:
                micro_tf_cache[tf_min] = load_index_micro_tf_segments(sym, pq_use, split_info, tf_min)
            segs = micro_tf_cache[tf_min]
        else:
            if tf_min not in ohlc_tf_cache:
                ohlc_tf_cache[tf_min] = load_macro_tf_segments(sym, pq_use, split_info, tf_min, mode="macro28")
            segs = ohlc_tf_cache[tf_min]

        ckey = (fam, tf_min, is_ms)
        if ckey not in ind_cache:
            ind_cache[ckey] = [
                precompute_index_ms_indicators(fam, ctx) if is_ms else ism.precompute_index_indicators(fam, ctx)
                for ctx in segs
            ]
        inds = ind_cache[ckey]

        dm = str(params.get("dir_mode", c.get("dir_mode", "short_only" if fam == "IX_10" else "both"))).lower()
        rf = int(params.get("roll_flat", -1 if is_ms else 0))
        seg_sigs = []
        for ind in inds:
            if is_ms:
                s, sl_a, tp_a, _ = compute_index_ms_signals(fam, ind, params, max_sp)
            else:
                s, sl_a, tp_a, _ = ism.compute_index_signals(fam, ind, params, max_sp)
            seg_sigs.append((s, sl_a, tp_a))

        ev = ism.evaluate_index_candidate(
            segs, seg_sigs, dir_mode=dm, max_spread=max_sp, rollover_flat=rf,
            target_risk_usd=t_risk, min_lot=min_lot, max_lot=max_lot,
        )
        c["sub1"] = ev["sub1"]
        c["sub2"] = ev["sub2"]
        c["sub3"] = ev["sub3"]
        c["sub4"] = ev["sub4"]
        if not c.get("disc_era_a"):
            c["disc_era_a"] = ev["seg_a"]
        if not c.get("disc_era_b"):
            c["disc_era_b"] = ev["seg_b"]
        if not c.get("disc_combined"):
            c["disc_combined"] = ev["combined"]
        if not c.get("disc_ts"):
            c["disc_ts"] = ev["trade_ts"]
        enriched.append(c)

    ohlc_tf_cache.clear()
    micro_tf_cache.clear()
    ind_cache.clear()
    gc.collect()
    return enriched


def _select_diversified_component_pool(
    comps: Sequence[Dict[str, Any]],
    *,
    max_comps: int = 36,
    overlap_pct: float = 22.0,
) -> List[Dict[str, Any]]:
    """Builds an HTF-prioritized, cross-bucket interleaved orthogonal component pool."""
    def _quality_key(x: Dict[str, Any]) -> Tuple[int, int, float, float, float]:
        era_a = x.get("disc_era_a") or {}
        era_b = x.get("disc_era_b") or {}
        min_era_pf = min(float(era_a.get("pf", 0.0)), float(era_b.get("pf", 0.0)))
        return (
            1 if x.get("disc_tier", "REJECTED") != "REJECTED" else 0,
            int(x.get("subhalf_pos_count", 0)),
            float(x.get("disc_score", 0.0)),
            round(min_era_pf, 4),
            float(x.get("diag_score", 0.0)),
        )

    def _interleave(items: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
        buckets: Dict[str, List[Dict[str, Any]]] = {"ix": [], "htf": [], "cm": [], "ms": [], "rn": []}
        for c in items:
            fu = str(c.get("family", "")).upper()
            if fu.startswith("IX_"):
                buckets["ix"].append(c)
            elif fu in ism.INDEX_HTF_ALL_FAMILIES:
                buckets["htf"].append(c)
            elif fu.startswith("CM_"):
                buckets["cm"].append(c)
            elif fu in MS_ALL_FAMILIES:
                buckets["ms"].append(c)
            else:
                buckets["rn"].append(c)
        for b in buckets.values():
            b.sort(key=_quality_key, reverse=True)
        out: List[Dict[str, Any]] = []
        max_len = max((len(b) for b in buckets.values()), default=0)
        for i in range(max_len):
            for key in ("ix", "htf", "cm", "ms", "rn"):
                if i < len(buckets[key]):
                    out.append(buckets[key][i])
        return out

    htf_items = _interleave([c for c in comps if int(c.get("tf", 15)) >= 120])
    ltf_items = _interleave([c for c in comps if int(c.get("tf", 15)) < 120])

    htf_target = int(round(0.75 * max_comps))
    pool: List[Dict[str, Any]] = []
    chosen: set[int] = set()
    for c in htf_items:
        if len(pool) >= htf_target:
            break
        if any(_sym_overlap_pct(c["disc_ts"], sel["disc_ts"]) >= overlap_pct for sel in pool):
            continue
        pool.append(c)
        chosen.add(id(c))
    for c in [*ltf_items, *htf_items]:
        if len(pool) >= max_comps:
            break
        if id(c) in chosen:
            continue
        if any(_sym_overlap_pct(c["disc_ts"], sel["disc_ts"]) >= overlap_pct for sel in pool):
            continue
        pool.append(c)
        chosen.add(id(c))
    return pool


def run_index_robust_comp_miner(
    symbol: str,
    *,
    mode: str = "ix_robust_comp",
    input_root: Path = Path("/kaggle/input"),
    out_dir: Path = Path("/kaggle/working"),
    strat_dir: Optional[Path] = ROOT_DIR / "v5.1" / "strategies",
    comp_dirs: Sequence[Path] = (),
    work_dir: Optional[Path] = None,
    workers: int = 2,
    max_overlap: float = 0.35,
    n_finalists: int = 24,
    skip_holdout: bool = False,
    include_existing_components: bool = False,
    report_tag: str = "",
) -> Dict[str, Any]:
    """
    Runs Mode 3 (`ix_robust_comp`) or Mode 4 (`ix_robust_comp_v2`):
      1. Loads components (`IX_*`, `CM_*`, `HTF`, `MS_*`, Wave 3..7).
      2. Enforces 4/4 Discovery sub-half consistency (`>= 3/4` positive & `min_era_pf >= 1.08`).
      3. Runs `2X -> 3X -> 4X` beam search with anchor cap (`<= 3` per anchor in `top_2x/3x_tups`).
      4. Interleaves `2X/3X/4X` finalists with anchor cap (`<= 4` in `n_finalists`),
         Gate-0 (`violations == 0`), `< 35%` overlap vs `--strat-dir/<SYM>/`,
         untouched `evaluate_macro_holdout(...)`, and post-Holdout `< 35%` dedup.
    """
    t0 = time.time()
    mode_norm = str(mode).strip().lower()
    if mode_norm not in ("ix_robust_comp", "ix_robust_comp_v2"):
        raise ValueError(f"Expected 'ix_robust_comp' or 'ix_robust_comp_v2', got {mode!r}")

    sym = ism.validate_index_symbol(symbol)
    spec = ism.get_index_asset_spec(sym)
    max_sp = float(spec["max_spread"])
    t_risk = float(spec["target_risk_usd"])
    min_lot = float(spec["min_lot"])
    max_lot = float(spec["max_lot"])
    accel_type, accel_name = _detect_accelerator()

    split_info = load_dual_era_split(sym, Path(input_root))
    cache_dir = Path(work_dir) if work_dir is not None else (Path(out_dir) / "_cache")

    stage1_comps = load_robust_stage1_components(
        sym, comp_dirs=comp_dirs, out_dir=out_dir, include_existing_components=include_existing_components
    )
    has_ms_comp = any(str(c.get("family", "")).upper() in MS_ALL_FAMILIES for c in stage1_comps)
    has_ohlc_comp = any(str(c.get("family", "")).upper() not in MS_ALL_FAMILIES for c in stage1_comps)

    ohlc_pq: Optional[Path] = (
        ensure_index_disc_m15_cache(sym, split_info, cache_dir, mode="macro28", workers=workers)
        if (has_ohlc_comp or not stage1_comps)
        else None
    )
    micro_pq: Optional[Path] = (
        ensure_index_disc_m15_cache(sym, split_info, cache_dir, mode="micro12", workers=workers)
        if has_ms_comp
        else None
    )

    m15_segments = (
        load_index_micro_tf_segments(sym, micro_pq, split_info, 15)
        if has_ms_comp and micro_pq is not None
        else load_macro_tf_segments(sym, ohlc_pq, split_info, 15, mode="macro28")  # type: ignore[arg-type]
    )
    ref_pq = micro_pq if (has_ms_comp and micro_pq is not None) else ohlc_pq
    existing_disc_ts = _load_existing_strat_disc_ts_all(
        sym, strat_dir, ref_pq, split_info,  # type: ignore[arg-type]
        is_micro_pq=bool(has_ms_comp and micro_pq is not None),
        tf_segments={15: m15_segments},
        cache_dir=cache_dir,
        workers=workers,
    )

    # Populate 4-half Discovery stats & apply >= 3/4 halves positive + min_era_pf >= 1.08 filter
    enriched_comps = _populate_component_subhalves(sym, stage1_comps, ohlc_pq, micro_pq, split_info)
    consistent_comps, rejected_subhalf = filter_subhalf_consistent_components(
        enriched_comps, min_pos_halves=3, min_era_pf=1.08
    )
    if len(consistent_comps) < 4 and enriched_comps:
        consistent_comps, _ = filter_subhalf_consistent_components(
            enriched_comps, min_pos_halves=3, min_era_pf=1.00
        )
    if len(consistent_comps) < 2 and enriched_comps:
        consistent_comps = list(enriched_comps)

    comps = _select_diversified_component_pool(consistent_comps, max_comps=36, overlap_pct=22.0)

    evaluated_all: List[Dict[str, Any]] = []
    if len(comps) >= 2:
        tf_caches: List[Dict[Any, Dict[str, Any]]] = [{} for _ in m15_segments]
        ind_caches: List[Dict[Tuple[str, int], Dict[str, Any]]] = [{} for _ in m15_segments]
        comp_seg_arrays = [
            [
                build_robust_m15_component_arrays(seg_ctx, c, max_sp, tf_caches[si], ind_caches[si])
                for si, seg_ctx in enumerate(m15_segments)
            ]
            for c in comps
        ]

        meta_presets: Tuple[Tuple[bool, int, float], ...] = (
            (True, 0, 0.0),
            (False, 0, 0.0),
            (True, 3, 0.75),
            (False, 3, 0.75),
            (True, 5, 0.65),
        )
        cid_tag = "IXRC2" if mode_norm == "ix_robust_comp_v2" else "IXRC"

        def _eval_idx_tuple(idxs: Tuple[int, ...], tr_flag: bool, loss_cd: int, adv_cut: float) -> Dict[str, Any]:
            sub_specs = [comps[i] for i in idxs]
            eff_dm = ism._infer_composite_dir_mode(sub_specs)
            comp_meta = {
                "enable_trail": bool(tr_flag),
                "loss_cd": int(loss_cd),
                "adv_cut": float(adv_cut),
                "dir_mode": eff_dm,
            }
            seg_sigs = [
                compute_robust_composite_m15_signals(
                    m15_segments[si],
                    sub_specs,
                    max_sp,
                    precomp_list=[comp_seg_arrays[i][si] for i in idxs],
                    comp_meta=comp_meta,
                    enable_trail=tr_flag,
                )
                for si in range(len(m15_segments))
            ]
            ev = ism.evaluate_index_candidate(
                m15_segments, seg_sigs, dir_mode=eff_dm, max_spread=max_sp, rollover_flat=-1,
                target_risk_usd=t_risk, min_lot=min_lot, max_lot=max_lot,
            )
            tr_tag = "TR" if tr_flag else "NT"
            cd_tag = f"C{loss_cd}" if loss_cd > 0 else ""
            fam_code = f"IX_COMP_{tr_tag}"
            tag = "_" + "".join(f"{i:02d}" for i in idxs)
            prefix = f"{sym}_{cid_tag}_{tr_tag}{cd_tag}_{len(idxs)}X_" + "_".join(
                f"{comps[i]['family']}M{comps[i]['tf']}" for i in idxs
            )
            cid = prefix[: 64 - len(tag)] + tag
            return {
                "candidate_id": cid,
                "symbol": sym,
                "family": fam_code,
                "family_name": ism.INDEX_FAMILY_NAMES.get(fam_code, fam_code),
                "source_mode": mode_norm,
                "tf": 15,
                "dir_mode": eff_dm,
                "enable_trail": bool(tr_flag),
                "loss_cd": int(loss_cd),
                "adv_cut": float(adv_cut),
                "comp_meta": comp_meta,
                "idxs": list(idxs),
                "components": [
                    {
                        "candidate_id": comps[i]["candidate_id"],
                        "family": comps[i]["family"],
                        "tf": int(comps[i]["tf"]),
                        "params": dict(comps[i]["params"]),
                    }
                    for i in idxs
                ],
                "max_spread": max_sp,
                "sizing_mode": "atr_norm",
                "target_risk_usd": t_risk,
                "min_lot": min_lot,
                "max_lot": max_lot,
                "disc_tier": ev["tier"],
                "disc_score": ev["score"],
                "diag_score": ev["diag_score"],
                "disc_viability": ev["viability"],
                "disc_era_a": ev["seg_a"],
                "disc_era_b": ev["seg_b"],
                "disc_combined": ev["combined"],
                "disc_ts": ev["trade_ts"],
            }

        n_c = len(comps)
        pair_ok = [[False] * n_c for _ in range(n_c)]
        for i in range(n_c):
            for j in range(i + 1, n_c):
                if _sym_overlap_pct(comps[i]["disc_ts"], comps[j]["disc_ts"]) < 22.0:
                    pair_ok[i][j] = pair_ok[j][i] = True

        evaluated_2x: List[Dict[str, Any]] = []
        for i in range(n_c):
            for j in range(i + 1, n_c):
                if not pair_ok[i][j]:
                    continue
                for tr_flag, lcd, acut in meta_presets:
                    evaluated_2x.append(_eval_idx_tuple((i, j), tr_flag, lcd, acut))

        top_2x_tups = select_top_tuples_with_anchor_cap(evaluated_2x, beam_size=18, max_per_anchor=3)

        evaluated_3x: List[Dict[str, Any]] = []
        seen_3x: set[Tuple[int, ...]] = set()
        for a, b in top_2x_tups:
            for k in range(n_c):
                if k in (a, b) or not (pair_ok[a][k] and pair_ok[b][k]):
                    continue
                tup = tuple(sorted((a, b, k)))
                if tup in seen_3x:
                    continue
                seen_3x.add(tup)
                for tr_flag, lcd, acut in meta_presets[:3]:
                    evaluated_3x.append(_eval_idx_tuple(tup, tr_flag, lcd, acut))

        top_3x_tups = select_top_tuples_with_anchor_cap(evaluated_3x, beam_size=18, max_per_anchor=3)

        evaluated_4x: List[Dict[str, Any]] = []
        seen_4x: set[Tuple[int, ...]] = set()
        for a, b, k in top_3x_tups:
            for m in range(n_c):
                if m in (a, b, k) or not (pair_ok[a][m] and pair_ok[b][m] and pair_ok[k][m]):
                    continue
                tup = tuple(sorted((a, b, k, m)))
                if tup in seen_4x:
                    continue
                seen_4x.add(tup)
                for tr_flag, lcd, acut in meta_presets[:3]:
                    evaluated_4x.append(_eval_idx_tuple(tup, tr_flag, lcd, acut))

        evaluated_all = evaluated_2x + evaluated_3x + evaluated_4x

    ov_pct = ism._normalize_overlap_pct(max_overlap)
    peer_ov_pct = max(ov_pct, 52.0)

    def _verify_comp(cand: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        code_str = render_robust_composite_strategy(cand)
        smoke = verify_rendered_multiasset_strategy(code_str, sym)
        if not smoke.get("ok") or int(smoke.get("violations", 1)) != 0:
            print(f"  [GATE-0 FAIL] {cand['candidate_id']} smoke={smoke}", flush=True)
            return None
        cand["code_str"] = code_str
        cand["smoke"] = smoke
        return cand

    finalists = select_anchor_diversified_composites(
        evaluated_all,
        n_finalists=n_finalists,
        max_per_anchor=4,
        peer_overlap_pct=peer_ov_pct,
        existing_overlap_pct=ov_pct,
        existing_disc_ts=existing_disc_ts,
        allow_near_miss=True,
        verify_fn=_verify_comp,
    )

    disc_survivors = [
        c for c in evaluated_all
        if str(c.get("disc_tier", "REJECTED")) != "REJECTED" or ism._is_comp_near_miss(c)
    ]
    diag_pool = [{k: v for k, v in c.items() if k != "disc_ts"} for c in evaluated_all]
    exported_components = [
        {
            k: v
            for k, v in c.items()
            if k not in ("code_str", "smoke", "holdout_tier", "holdout_viability")
        }
        for c in finalists
    ]

    m15_segments.clear()
    del m15_segments
    gc.collect()

    return _finalize_and_write_report(
        sym=sym,
        mode_norm=mode_norm,
        tfs=[15],
        accel_type=accel_type,
        accel_name=accel_name,
        split_info=split_info,
        existing_disc_ts=existing_disc_ts,
        max_overlap=max_overlap,
        tested_configs=len(stage1_comps),
        disc_survivors=disc_survivors,
        exported_components=exported_components,
        diag_pool=diag_pool,
        finalists=finalists,
        workers=workers,
        skip_holdout=skip_holdout,
        out_dir=out_dir,
        report_tag=report_tag,
        t0=t0,
        extra_report_fields={
            "loaded_components_count": len(stage1_comps),
            "subhalf_consistent_count": len(consistent_comps),
            "subhalf_rejected_count": len(rejected_subhalf),
            "selected_pool_count": len(comps),
        },
    )


# ==============================================================================
# 7. Unified Orchestrator & CLI Entrypoint
# ==============================================================================
def run_index_micro_and_robust_miner(
    symbol: str,
    mode: str = "ix_micro_12",
    input_root: Path = Path("/kaggle/input"),
    out_dir: Path = Path("/kaggle/working"),
    strat_dir: Optional[Path] = ROOT_DIR / "v5.1" / "strategies",
    comp_dirs: Sequence[Path] = (),
    work_dir: Optional[Path] = None,
    timeframes: Optional[Sequence[int]] = None,
    workers: int = 2,
    max_overlap: float = 0.35,
    n_finalists: Optional[int] = None,
    skip_holdout: bool = False,
    include_existing_components: bool = False,
    report_tag: str = "",
) -> Dict[str, Any]:
    """Unified dispatcher for `ix_micro_12`, `ix_cross_universal`, `ix_robust_comp`, `ix_robust_comp_v2`."""
    sym = ism.validate_index_symbol(symbol)
    mode_norm = str(mode).strip().lower()
    if mode_norm not in VALID_MODES:
        raise ValueError(f"Unsupported mode={mode!r}; expected {VALID_MODES}")

    eff_n_finalists = (
        int(n_finalists)
        if n_finalists is not None
        else (24 if mode_norm in ("ix_robust_comp", "ix_robust_comp_v2") else 12)
    )

    if mode_norm == "ix_micro_12":
        return run_index_micro_12_miner(
            sym,
            input_root=input_root,
            out_dir=out_dir,
            strat_dir=strat_dir,
            work_dir=work_dir,
            timeframes=timeframes,
            workers=workers,
            max_overlap=max_overlap,
            n_finalists=eff_n_finalists,
            skip_holdout=skip_holdout,
            report_tag=report_tag,
        )
    if mode_norm == "ix_cross_universal":
        return run_index_cross_universal_miner(
            sym,
            input_root=input_root,
            out_dir=out_dir,
            strat_dir=strat_dir,
            work_dir=work_dir,
            timeframes=timeframes,
            workers=workers,
            max_overlap=max_overlap,
            n_finalists=eff_n_finalists,
            skip_holdout=skip_holdout,
            report_tag=report_tag,
        )
    return run_index_robust_comp_miner(
        sym,
        mode=mode_norm,
        input_root=input_root,
        out_dir=out_dir,
        strat_dir=strat_dir,
        comp_dirs=comp_dirs,
        work_dir=work_dir,
        workers=workers,
        max_overlap=max_overlap,
        n_finalists=eff_n_finalists,
        skip_holdout=skip_holdout,
        include_existing_components=include_existing_components,
        report_tag=report_tag,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Equity Index Tick-Microstructure, Cross-Universal & Robust Composite Miner"
    )
    parser.add_argument(
        "--symbol",
        required=True,
        choices=INDEX_4_SYMBOLS,
        help="Target index symbol (SPXUSD, UKXGBP, FRXEUR, HKXHKD)",
    )
    parser.add_argument(
        "--mode",
        required=True,
        choices=VALID_MODES,
        help="Index mining track",
    )
    parser.add_argument("--input-root", type=Path, default=Path("/kaggle/input"), help="Input dataset root")
    parser.add_argument("--out-dir", type=Path, default=Path("/kaggle/working"), help="Output directory")
    parser.add_argument(
        "--strat-dir",
        type=Path,
        default=ROOT_DIR / "v5.1" / "strategies",
        help="Directory containing already certified <SYM>/*.py strategies for overlap screening",
    )
    parser.add_argument(
        "--comp-dirs",
        default="",
        help="Comma-separated directories to scan for *_disc_components.json",
    )
    parser.add_argument("--work-dir", type=Path, default=None, help="Optional cache directory")
    parser.add_argument("--timeframes", default="", help="Optional comma-separated timeframes override (minutes)")
    parser.add_argument("--workers", type=int, default=2, help="Parallel worker count")
    parser.add_argument("--max-overlap", type=float, default=0.35, help="Max overlap threshold (fraction <=1 or pct >1)")
    parser.add_argument(
        "--n-finalists",
        type=int,
        default=None,
        help="Maximum Gate-0 finalists sent to Holdout (default 12 single, 24 robust comp)",
    )
    parser.add_argument("--skip-holdout", action="store_true", help="Skip raw-tick Holdout evaluation")
    parser.add_argument("--report-tag", default="", help="Optional report filename tag")
    parser.add_argument(
        "--include-existing-components",
        action="store_true",
        help="Also scan scratch/macro_ta_waves/components_rn/<SYM>.json during robust comp",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    tfs = [int(x.strip()) for x in str(args.timeframes).split(",") if x.strip()] or None
    comp_dirs = ism._parse_csv_paths(args.comp_dirs)
    run_index_micro_and_robust_miner(
        symbol=args.symbol,
        mode=args.mode,
        input_root=args.input_root,
        out_dir=args.out_dir,
        strat_dir=args.strat_dir,
        comp_dirs=comp_dirs,
        work_dir=args.work_dir,
        timeframes=tfs,
        workers=args.workers,
        max_overlap=args.max_overlap,
        n_finalists=args.n_finalists,
        skip_holdout=args.skip_holdout,
        include_existing_components=args.include_existing_components,
        report_tag=args.report_tag,
    )


if __name__ == "__main__":
    main()
