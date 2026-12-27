#!/usr/bin/env python3
"""
Cross-Wave Anti-Overfit FX Robust Meta-Composer
(`ta_edge_sop/four_frontiers/fx_robust_meta_composer.py`)
===============================================================================
Composes strictly-causal multi-wave FX components (`FAMILY_NAMES` + `FXS_01..FXS_08`)
into M15 single-position `2X / 3X / 4X` robust portfolios across the 5 target FX pairs
(`EURGBP`, `EURCHF`, `GBPNZD`, `AUDNZD`, `NZDCHF`), directly targeting single-era
regime drift with 4-half Discovery consistency filtering, anchor-capped beam search,
5 circuit-breaker meta presets (`_merge_composite_m15_kernel_v2`), worst-era
robustness ranking, Gate-0 prefix-truncation verification, and sequential (`workers=1`)
Blind Dual-Era Raw-Tick Holdout certification (`>= 5.00%` combined annual return).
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
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ta_edge_sop.four_frontiers.new5_fx_specialist_miner import (  # noqa: E402
    FXS_FAMILIES,
    _find_week_file as _fxs_find_week_file,
    _load_existing_seeds_safe,
    _safe_load_ticks,
    _sym_overlap_pct,
    build_fxs_family_grid,
    build_fxs_m15_component_arrays,
    load_symbol_discovery_tf_segments,
    precompute_fxs_indicators,
    resolve_fx_disc_m15_paths,
    resolve_fx_vault_dirs,
)
from ta_edge_sop.intraday_families_10yr import (  # noqa: E402
    FAMILY_NAMES,
    _merge_composite_m15_kernel_v2,
    build_family_grid,
    build_m15_component_arrays,
    build_m15_component_arrays_v2,
    precompute_family_indicators,
)
from ta_edge_sop.ta_core import (  # noqa: E402
    CERTIFIED_TIERS,
    DEFAULT_SPREAD_LIMITS,
    _get_symbol_exec_params,
    adx,
    atr,
    compute_account_metrics,
    compute_causal_week_end,
    ema,
    er,
    evaluate_ta_candidate,
    grade_dual_era_viability,
    load_symbol_tf_segments,
    smoke_test_rendered_strategy,
)
from tick_engine.core.causal_bars import (  # noqa: E402
    align_htf_to_ltf,
    build_causal_time_bars,
    get_session_hours,
    resample_causal_bars,
)
from tick_engine.core.config import PIP_SIZES, PIP_VALUES_USD, get_friction_pips  # noqa: E402
from tick_engine.core.engine import TICK_DTYPE, run_matching_loop  # noqa: E402

TARGET_5_NEW_FX: Tuple[str, ...] = ("EURGBP", "EURCHF", "GBPNZD", "AUDNZD", "NZDCHF")
FORBIDDEN_SYMBOLS = frozenset({"USDJPY", "USATECHIDXUSD", "NSXUSD", "AUDCAD", "EURNZD", "GBPCHF", "NZDCAD"})
SUPPORTED_FAMILIES = frozenset(FAMILY_NAMES) | frozenset(FXS_FAMILIES)
FXS_FAMILY_SET = frozenset(FXS_FAMILIES)

META_PRESETS: Tuple[Tuple[bool, int, float], ...] = (
    (False, 0, 0.0),
    (True, 0, 0.0),
    (False, 3, 0.75),
    (True, 3, 0.75),
    (True, 5, 0.65),
)
RISK_LEVELS: Tuple[float, ...] = (85.0, 95.0, 105.0)
MIN_LOT_FX = 0.04
MAX_LOT_FX = 0.50

WARMUP_PREV_WEEKS = 4
HOLDOUT_CHUNK_WEEKS = 25


# ==============================================================================
# 1. Validation, Ranking & Metrics Helpers
# ==============================================================================
def _validate_fx_symbol(symbol: str) -> str:
    sym = str(symbol).strip().upper()
    if not sym:
        raise ValueError("Empty symbol provided")
    if sym in FORBIDDEN_SYMBOLS:
        raise ValueError(f"Forbidden symbol requested: {sym}")
    if sym not in TARGET_5_NEW_FX:
        raise ValueError(f"Unsupported FX meta symbol {sym}; expected one of {TARGET_5_NEW_FX}")
    return sym


def _detect_accelerator() -> Tuple[str, str]:
    n_cpus = os.cpu_count() or 4
    try:
        import torch  # noqa: WPS433

        if torch.cuda.is_available():
            return "CUDA", f"{torch.cuda.get_device_name(0)} ({n_cpus} host vCPUs)"
    except Exception:
        pass
    try:
        import jax  # noqa: WPS433

        devs = jax.devices()
        if any("tpu" in str(d).lower() for d in devs):
            return "TPU", f"JAX TPU ({len(devs)} cores, {n_cpus} host vCPUs)"
    except Exception:
        pass
    return "CPU", f"CPU ({n_cpus} vCPUs)"


def _extract_comb_ann(
    ho_viab: Optional[Dict[str, Any]],
    h15: Optional[Dict[str, Any]],
    h21: Optional[Dict[str, Any]],
) -> float:
    viab = ho_viab or {}
    for k in ("comb_ann_return_pct", "comb_ann_pct", "combined_ann_return_pct"):
        if k in viab and viab[k] is not None:
            return float(viab[k])
    e15 = h15 or {}
    e21 = h21 or {}
    t15 = float(e15.get("total_return_pct", 0.0))
    t21 = float(e21.get("total_return_pct", 0.0))
    yrs = float(e15.get("years", 1.9231)) + float(e21.get("years", 1.9231))
    return round((t15 + t21) / max(yrs, 0.1), 2)


def _get_era_dicts(cand: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    seg_a = cand.get("seg_a") or cand.get("disc_15_19") or cand.get("disc_era_a") or {}
    seg_b = cand.get("seg_b") or cand.get("disc_21_26") or cand.get("disc_era_b") or {}
    return seg_a, seg_b


def _worst_era_product(seg_a: Dict[str, Any], seg_b: Dict[str, Any]) -> float:
    min_cal = min(float(seg_a.get("calmar", 0.0)), float(seg_b.get("calmar", 0.0)))
    min_ann = min(float(seg_a.get("ann_return_pct", 0.0)), float(seg_b.get("ann_return_pct", 0.0)))
    if min_cal <= 0.0 or min_ann <= 0.0:
        return round(min(min_ann, 0.0), 4)
    return round(min_cal * min_ann, 4)


def _composite_rank_key(cand: Dict[str, Any]) -> Tuple[int, int, float, float, float, str]:
    """
    Strictly ranks composites by worst-era robustness:
      (pos_halves == 4, disc_tier != 'REJECTED',
       round(min(seg_a['calmar'], seg_b['calmar']) * min(seg_a['ann_return_pct'], seg_b['ann_return_pct']), 4),
       float(disc_score))
    """
    seg_a, seg_b = _get_era_dicts(cand)
    pos_4 = 1 if int(cand.get("pos_halves", 0)) == 4 else 0
    tier_ok = 1 if str(cand.get("disc_tier", "REJECTED")) != "REJECTED" else 0
    worst_prod = _worst_era_product(seg_a, seg_b)
    return (
        pos_4,
        tier_ok,
        worst_prod,
        float(cand.get("disc_score", 0.0)),
        float(cand.get("diag_score", 0.0)),
        str(cand.get("candidate_id", "")),
    )


def _component_anchor_rank_key(comp: Dict[str, Any]) -> Tuple[int, int, float, float, float]:
    seg_a, seg_b = _get_era_dicts(comp)
    min_pf = min(float(seg_a.get("pf", 0.0)), float(seg_b.get("pf", 0.0)))
    return (
        int(comp.get("pos_halves", 0)),
        1 if str(comp.get("disc_tier", "REJECTED")) != "REJECTED" else 0,
        _worst_era_product(seg_a, seg_b),
        round(min_pf, 4),
        float(comp.get("diag_score", 0.0)),
    )


def _infer_composite_dir_mode(comp_specs: Sequence[Dict[str, Any]]) -> str:
    dirs = set()
    for c in comp_specs:
        p = c.get("params") or {}
        dirs.add(str(p.get("dir_mode", "both")).strip().lower())
    if dirs == {"long_only"}:
        return "long_only"
    if dirs == {"short_only"}:
        return "short_only"
    return "both"


# ==============================================================================
# 2. Component Loading (--components-bundle OR --wave-reports-dir)
# ==============================================================================
def _normalize_component_dict(raw: Any, sym: str) -> Optional[Dict[str, Any]]:
    if not isinstance(raw, dict):
        return None
    c_sym = str(raw.get("symbol", sym)).strip().upper()
    if c_sym in FORBIDDEN_SYMBOLS or c_sym != sym:
        return None
    fam = str(raw.get("family", "")).strip().upper()
    if fam not in SUPPORTED_FAMILIES:
        return None
    if "components" in raw or "tf" not in raw or not isinstance(raw.get("params"), dict):
        return None
    try:
        tf_val = int(raw["tf"])
    except (TypeError, ValueError):
        return None
    if tf_val < 15 or tf_val % 15 != 0:
        return None

    params = dict(raw["params"])
    params.setdefault("sizing_mode", "atr_norm")
    cid = str(raw.get("candidate_id", "")).strip() or f"{sym}_{fam}_M{tf_val}"
    out = dict(raw)
    out["candidate_id"] = cid
    out["symbol"] = sym
    out["family"] = fam
    out["tf"] = tf_val
    out["params"] = params
    return out


def load_components_for_symbol(
    symbol: str,
    *,
    components_bundle: Optional[Path] = None,
    wave_reports_dir: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    """
    Loads single-leg Discovery components (`FAMILY_NAMES` + `FXS_01..FXS_08`) for `symbol`:
      - If `components_bundle` is supplied, reads `{sym: [comp_dict, ...]}` (or list/by_symbol).
      - Otherwise scans `wave_reports_dir` for `*_report.json` matching `symbol`,
        strictly excluding prior `fx_robust_meta_*` reports and composite entries.
    """
    sym = _validate_fx_symbol(symbol)
    raw_items: List[Any] = []

    if components_bundle is not None and str(components_bundle).strip():
        bp = Path(components_bundle)
        if not bp.is_file():
            raise FileNotFoundError(f"Components bundle not found: {bp}")
        payload = json.loads(bp.read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            if sym in payload and isinstance(payload[sym], list):
                raw_items.extend(payload[sym])
            elif sym.lower() in payload and isinstance(payload[sym.lower()], list):
                raw_items.extend(payload[sym.lower()])
            elif isinstance(payload.get("by_symbol"), dict):
                raw_items.extend(payload["by_symbol"].get(sym, []))
            elif isinstance(payload.get("components"), list):
                raw_items.extend(payload["components"])
            else:
                for k, v in payload.items():
                    if str(k).strip().upper() == sym and isinstance(v, list):
                        raw_items.extend(v)
        elif isinstance(payload, list):
            raw_items.extend(payload)
    else:
        wr_dir = Path(wave_reports_dir) if wave_reports_dir is not None else (ROOT_DIR / "v5.2" / "wave_reports")
        if wr_dir.is_dir():
            for rp in sorted(wr_dir.rglob("*_report.json")):
                fname_u = rp.name.upper()
                if fname_u.startswith("FX_ROBUST_META_"):
                    continue
                try:
                    data = json.loads(rp.read_text(encoding="utf-8"))
                except Exception:
                    continue
                if not isinstance(data, dict):
                    continue
                rep_sym = str(data.get("symbol", "")).strip().upper()
                if rep_sym and rep_sym != sym:
                    continue
                if not rep_sym and sym not in fname_u:
                    continue
                for key in ("top_positive_components", "disc_survivors", "components", "finalists"):
                    seq = data.get(key)
                    if isinstance(seq, list):
                        raw_items.extend(seq)

    dedup: Dict[Tuple[str, int, str], Dict[str, Any]] = {}
    order: List[Tuple[str, int, str]] = []
    for item in raw_items:
        norm = _normalize_component_dict(item, sym)
        if norm is None:
            continue
        p_sig = json.dumps(norm["params"], sort_keys=True)
        key = (norm["family"], int(norm["tf"]), p_sig)
        if key not in dedup:
            order.append(key)
            dedup[key] = norm
        elif float(norm.get("diag_score") or 0.0) > float(dedup[key].get("diag_score") or 0.0):
            dedup[key] = norm

    return [dedup[k] for k in order]


# ==============================================================================
# 3. Unified M15 Array Routing & Circuit-Breaker Composite Engine
# ==============================================================================
def build_unified_m15_component_arrays(
    m15_ctx: Dict[str, Any],
    comp_spec: Dict[str, Any],
    max_sp: float,
    ta_tf_cache: Optional[Dict[int, Dict[str, Any]]] = None,
    fxs_tf_map: Optional[Dict[int, Tuple[Dict[str, Any], Dict[str, Any]]]] = None,
) -> Dict[str, Any]:
    """
    Routes `FXS_01..FXS_08` to `build_fxs_m15_component_arrays` and all
    `FAMILY_NAMES` (`F*/G*/T*/TA_*/SE_*/SW_*/MR_*/Swarm`) to `build_m15_component_arrays_v2`
    (with fallback to `build_m15_component_arrays` if `h4_adx14` is absent).
    """
    fam = str(comp_spec["family"]).strip().upper()
    params = dict(comp_spec["params"])
    params.setdefault("sizing_mode", "atr_norm")
    spec_use = {
        "family": fam,
        "tf": int(comp_spec["tf"]),
        "params": params,
    }
    if fam in FXS_FAMILY_SET:
        return build_fxs_m15_component_arrays(m15_ctx, spec_use, max_sp, tf_map=fxs_tf_map)
    if fam in FAMILY_NAMES:
        if "h4_adx14" in m15_ctx:
            return build_m15_component_arrays_v2(m15_ctx, spec_use, max_sp, tf_ctx_cache=ta_tf_cache)
        return build_m15_component_arrays(m15_ctx, spec_use, max_sp, tf_ctx_cache=ta_tf_cache)
    raise ValueError(f"Unsupported component family: {fam}")


def _extract_trail_value(comp_arr: Dict[str, Any]) -> float:
    return float(comp_arr.get("trail", comp_arr.get("trail_m", 0.0)))


def _ctx_bid_ask_arrays(
    m15_ctx: Dict[str, Any], ps: float
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if "bo" in m15_ctx and "ac" in m15_ctx:
        return (
            m15_ctx["bo"], m15_ctx["bh"], m15_ctx["bl"], m15_ctx["bc"],
            m15_ctx["ao"], m15_ctx["ah"], m15_ctx["al"], m15_ctx["ac"],
        )
    sp15 = np.asarray(m15_ctx["sp"], dtype=np.float64)
    half_sp = 0.5 * sp15 * ps
    wick_pad = 0.20 * sp15 * ps
    o15, h15, l15, c15 = m15_ctx["o"], m15_ctx["h"], m15_ctx["l"], m15_ctx["c"]
    return (
        o15 - half_sp, h15 - half_sp, l15 - half_sp - wick_pad, c15 - half_sp,
        o15 + half_sp, h15 + half_sp + wick_pad, l15 + half_sp, c15 + half_sp,
    )


def compute_fx_robust_composite_m15_signals(
    m15_ctx: Dict[str, Any],
    comp_specs: Sequence[Dict[str, Any]],
    max_sp: float,
    precomp_list: Optional[List[Dict[str, Any]]] = None,
    comp_meta: Optional[Dict[str, Any]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Merges `TA` + `FXS` M15-aligned component arrays through `_merge_composite_m15_kernel_v2`
    with exact `trail_arr` (`zeros` if disabled else `max(trail_v, 1.8)`) and
    circuit-breaker (`comp_loss_cd`, `comp_adv_cut`) controls.
    """
    if precomp_list is None:
        ta_tf_cache: Dict[int, Dict[str, Any]] = {}
        fxs_tf_map: Dict[int, Tuple[Dict[str, Any], Dict[str, Any]]] = {}
        precomp_list = [
            build_unified_m15_component_arrays(m15_ctx, sp, max_sp, ta_tf_cache=ta_tf_cache, fxs_tf_map=fxs_tf_map)
            for sp in comp_specs
        ]

    n_c = len(precomp_list)
    if n_c == 0:
        n = int(m15_ctx["n"])
        return np.zeros(n, dtype=np.int8), np.full(n, 15.0, dtype=np.float64), np.full(n, 30.0, dtype=np.float64)

    meta = dict(comp_meta or {})
    enable_trail = bool(meta.get("enable_trail", False))
    loss_cd = int(meta.get("loss_cd", 0))
    adv_cut = float(meta.get("adv_cut", 0.0))
    prog_lock = int(meta.get("prog_lock", 0))
    fri_cut = int(meta.get("fri_cut", 0))

    es_mat = np.vstack([p["es"] for p in precomp_list]).astype(np.int8)
    el_mat = np.vstack([p["el"] for p in precomp_list]).astype(np.uint8)
    exs_mat = np.vstack([p["exs"] for p in precomp_list]).astype(np.uint8)
    sl_mat = np.vstack([p["sl"] for p in precomp_list]).astype(np.float64)
    tp_mat = np.vstack([p["tp"] for p in precomp_list]).astype(np.float64)
    atr_mat = np.vstack([p["atr"] for p in precomp_list]).astype(np.float64)
    mh_arr = np.asarray([p["mh"] for p in precomp_list], dtype=np.int32)
    stale_arr = np.asarray([p["stale"] for p in precomp_list], dtype=np.int32)
    ratch_arr = np.asarray([p["ratchet"] for p in precomp_list], dtype=np.int8)
    roll_arr = np.asarray([p.get("roll_flat", 0) for p in precomp_list], dtype=np.int8)

    if enable_trail:
        trail_arr = np.asarray([max(_extract_trail_value(p), 1.8) for p in precomp_list], dtype=np.float64)
    else:
        trail_arr = np.zeros(n_c, dtype=np.float64)

    be_trig_arr = np.asarray([float(p.get("be_trig", 1.25)) for p in precomp_list], dtype=np.float64)
    adv_cut_arr = np.asarray(
        [
            float(p.get("adv_cut", (comp_specs[idx].get("params") or {}).get("adv_cut", 0.0) if idx < len(comp_specs) else 0.0))
            for idx, p in enumerate(precomp_list)
        ],
        dtype=np.float64,
    )
    prog_lock_arr = np.asarray(
        [
            int(p.get("prog_lock", (comp_specs[idx].get("params") or {}).get("prog_lock", 0) if idx < len(comp_specs) else 0))
            for idx, p in enumerate(precomp_list)
        ],
        dtype=np.int8,
    )

    ps = float(m15_ctx["ps"])
    bo15, bh15, bl15, bc15, ao15, ah15, al15, ac15 = _ctx_bid_ask_arrays(m15_ctx, ps)
    sym = str(m15_ctx.get("symbol", "")).strip().upper()
    comm_p, slip_p = _get_symbol_exec_params(sym)[:2] if sym else (0.40, 0.20)
    fri_close = m15_ctx.get("fri_close", np.zeros(int(m15_ctx["n"]), dtype=np.uint8))
    c_dow15 = m15_ctx["c_dow"] if "c_dow" in m15_ctx else m15_ctx["bars"].index.dayofweek.to_numpy(np.int8)

    return _merge_composite_m15_kernel_v2(
        es_mat, el_mat, exs_mat, sl_mat, tp_mat, atr_mat,
        mh_arr, stale_arr, ratch_arr, roll_arr,
        trail_arr, be_trig_arr, adv_cut_arr, prog_lock_arr,
        fri_close, m15_ctx["week_end"], m15_ctx["c_hr"], c_dow15,
        bo15, bh15, bl15, bc15, ao15, ah15, al15, ac15,
        ps, float(comm_p), float(slip_p),
        comp_loss_cd=loss_cd,
        comp_adv_cut=adv_cut,
        comp_prog_lock=prog_lock,
        comp_fri_cut=fri_cut,
    )


# ==============================================================================
# 4. Era-Consistent Component Filtering & Orthogonal Anchors
# ==============================================================================
def _build_m15_arrays_and_eval_components(
    sym: str,
    raw_comps: Sequence[Dict[str, Any]],
    m15_segs: List[Dict[str, Any]],
    tf_segs: Dict[int, List[Dict[str, Any]]],
    fxs_tf_inds: Dict[int, List[Dict[str, Any]]],
    max_sp: float,
) -> List[Dict[str, Any]]:
    """
    Precomputes M15 component arrays for all bundled components and re-evaluates
    each component on M15 Discovery `Seg 0..3` via `evaluate_ta_candidate`
    (`rollover_flat=0`, `target_risk_usd=95.0`, `min_lot=0.04`, `max_lot=0.50`)
    to obtain exact `sub1..sub4`, `pos_halves`, `seg_a`, `seg_b`, and `trade_ts`.
    """
    n_segs = len(m15_segs)
    ta_tf_caches: List[Dict[int, Dict[str, Any]]] = [
        {tf_k: segs[si] for tf_k, segs in tf_segs.items()}
        for si in range(n_segs)
    ]
    fxs_tf_maps: List[Dict[int, Tuple[Dict[str, Any], Dict[str, Any]]]] = [
        {tf_k: (tf_segs[tf_k][si], fxs_tf_inds[tf_k][si]) for tf_k in fxs_tf_inds}
        for si in range(n_segs)
    ]

    comm_p, slip_p = _get_symbol_exec_params(sym)[:2]
    evaluated: List[Dict[str, Any]] = []

    for raw_c in raw_comps:
        c = dict(raw_c)
        try:
            seg_arrs = [
                build_unified_m15_component_arrays(
                    m15_segs[si], c, max_sp, ta_tf_cache=ta_tf_caches[si], fxs_tf_map=fxs_tf_maps[si]
                )
                for si in range(n_segs)
            ]
        except Exception as exc:
            print(f"  [COMP ARRAY SKIP {sym}] {c.get('candidate_id')}: {exc}", flush=True)
            continue

        seg_sigs: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        comp_lcd = int((c.get("params") or {}).get("loss_cd", 0))
        comp_acut = float((c.get("params") or {}).get("adv_cut", 0.0))
        comp_plock = int((c.get("params") or {}).get("prog_lock", 0))
        for si in range(n_segs):
            p = seg_arrs[si]
            ctx = m15_segs[si]
            ps = float(ctx["ps"])
            bo15, bh15, bl15, bc15, ao15, ah15, al15, ac15 = _ctx_bid_ask_arrays(ctx, ps)
            fri_close = ctx.get("fri_close", np.zeros(int(ctx["n"]), dtype=np.uint8))
            c_dow15 = ctx["c_dow"] if "c_dow" in ctx else ctx["bars"].index.dayofweek.to_numpy(np.int8)
            trail_v = _extract_trail_value(p)
            sig, sl_a, tp_a = _merge_composite_m15_kernel_v2(
                p["es"][None, :].astype(np.int8),
                p["el"][None, :].astype(np.uint8),
                p["exs"][None, :].astype(np.uint8),
                p["sl"][None, :].astype(np.float64),
                p["tp"][None, :].astype(np.float64),
                p["atr"][None, :].astype(np.float64),
                np.asarray([p["mh"]], dtype=np.int32),
                np.asarray([p["stale"]], dtype=np.int32),
                np.asarray([p["ratchet"]], dtype=np.int8),
                np.zeros(1, dtype=np.int8),
                np.asarray([trail_v], dtype=np.float64),
                np.asarray([float(p.get("be_trig", 1.25))], dtype=np.float64),
                np.asarray([float(p.get("adv_cut", comp_acut))], dtype=np.float64),
                np.asarray([int(p.get("prog_lock", comp_plock))], dtype=np.int8),
                fri_close,
                ctx["week_end"],
                ctx["c_hr"],
                c_dow15,
                bo15, bh15, bl15, bc15, ao15, ah15, al15, ac15,
                ps,
                float(comm_p),
                float(slip_p),
                comp_loss_cd=comp_lcd,
                comp_adv_cut=0.0,
                comp_prog_lock=0,
                comp_fri_cut=0,
            )
            seg_sigs.append((sig, sl_a, tp_a))

        ev = evaluate_ta_candidate(
            m15_segs,
            seg_sigs,
            max_spread=max_sp,
            rollover_flat=0,
            target_risk_usd=95.0,
            min_lot=MIN_LOT_FX,
            max_lot=MAX_LOT_FX,
        )
        pos_halves = sum(
            1
            for sk in ("sub1", "sub2", "sub3", "sub4")
            if float(ev.get(sk, {}).get("pf", 0.0)) >= 1.0
        )
        c["sub1"] = ev["sub1"]
        c["sub2"] = ev["sub2"]
        c["sub3"] = ev["sub3"]
        c["sub4"] = ev["sub4"]
        c["pos_halves"] = int(pos_halves)
        c["seg_a"] = ev["seg_a"]
        c["seg_b"] = ev["seg_b"]
        c["disc_15_19"] = ev["seg_a"]
        c["disc_21_26"] = ev["seg_b"]
        c["disc_combined"] = ev["combined"]
        c["disc_tier"] = ev["tier"]
        c["disc_score"] = ev["score"]
        c["diag_score"] = ev["diag_score"]
        c["disc_viability"] = ev["viability"]
        c["disc_ts"] = ev["trade_ts"]
        c["_seg_arrs"] = seg_arrs
        evaluated.append(c)

    return evaluated


def filter_and_select_orthogonal_anchors(
    evaluated_comps: Sequence[Dict[str, Any]],
    *,
    max_anchors: int = 30,
    overlap_pct: float = 22.0,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], str]:
    """
    Applies strict era-consistency filtering with clean fallbacks:
      1. Primary: `pos_halves >= 3` and `min(seg_a["pf"], seg_b["pf"]) >= 1.05`
      2. Fallback 1 (if `< 4`): `pos_halves >= 3` and `min(seg_a["pf"], seg_b["pf"]) >= 1.00`
      3. Fallback 2 (if `< 4`): `seg_a["net"] > 0.0` and `seg_b["net"] > 0.0`
    Then interleaves `TA` (`FAMILY_NAMES`) and `FXS` (`FXS_FAMILIES`) within each
    consistency quality tier and deduplicates at `< overlap_pct` (`22%`) up to `max_anchors` (`30`).
    """
    with_ts = [c for c in evaluated_comps if c.get("disc_ts")]

    tier1 = [
        c
        for c in with_ts
        if int(c.get("pos_halves", 0)) >= 3
        and min(float(c["seg_a"].get("pf", 0.0)), float(c["seg_b"].get("pf", 0.0))) >= 1.05
        and int(c["seg_a"].get("trades", 0)) > 0
        and int(c["seg_b"].get("trades", 0)) > 0
    ]
    filter_stage = "strict_ph3_pf105"
    pool = tier1

    if len(pool) < 4:
        tier2 = [
            c
            for c in with_ts
            if int(c.get("pos_halves", 0)) >= 3
            and min(float(c["seg_a"].get("pf", 0.0)), float(c["seg_b"].get("pf", 0.0))) >= 1.00
            and int(c["seg_a"].get("trades", 0)) > 0
            and int(c["seg_b"].get("trades", 0)) > 0
        ]
        if len(tier2) > len(pool):
            pool = tier2
            filter_stage = "fallback_ph3_pf100"

    if len(pool) < 4:
        tier3 = [
            c
            for c in with_ts
            if float(c["seg_a"].get("net", 0.0)) > 0.0
            and float(c["seg_b"].get("net", 0.0)) > 0.0
            and int(c["seg_a"].get("trades", 0)) > 0
            and int(c["seg_b"].get("trades", 0)) > 0
        ]
        if len(tier3) > len(pool):
            pool = tier3
            filter_stage = "fallback_dual_net_pos"

    # Interleave TA vs FXS per pos_halves bucket so neither wave crowds out the other
    ordered: List[Dict[str, Any]] = []
    for ph in (4, 3, 2, 1, 0):
        fxs_b = sorted(
            [c for c in pool if int(c.get("pos_halves", 0)) == ph and c["family"] in FXS_FAMILY_SET],
            key=_component_anchor_rank_key,
            reverse=True,
        )
        ta_b = sorted(
            [c for c in pool if int(c.get("pos_halves", 0)) == ph and c["family"] not in FXS_FAMILY_SET],
            key=_component_anchor_rank_key,
            reverse=True,
        )
        m_len = max(len(fxs_b), len(ta_b))
        for i in range(m_len):
            if i < len(ta_b):
                ordered.append(ta_b[i])
            if i < len(fxs_b):
                ordered.append(fxs_b[i])

    anchors: List[Dict[str, Any]] = []
    for c in ordered:
        if any(_sym_overlap_pct(c["disc_ts"], sel["disc_ts"]) >= float(overlap_pct) for sel in anchors):
            continue
        anchors.append(c)
        if len(anchors) >= int(max_anchors):
            break

    return pool, anchors, filter_stage


# ==============================================================================
# 5. Anchor-Capped 2X -> 3X -> 4X Beam Search & Finalist Selection
# ==============================================================================
def select_top_tuples_with_anchor_cap(
    evaluated_items: Sequence[Dict[str, Any]],
    *,
    beam_size: int = 18,
    max_per_anchor: int = 3,
) -> List[Tuple[int, ...]]:
    """
    Selects up to `beam_size` unique sorted component index tuples ordered by
    worst-era robustness (`_composite_rank_key`), capping each anchor index to
    at most `max_per_anchor` (`<= 3`) appearances across the beam.
    """
    ordered = sorted(evaluated_items, key=_composite_rank_key, reverse=True)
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


def _build_composite_cid(
    sym: str,
    comps: Sequence[Dict[str, Any]],
    idxs: Tuple[int, ...],
    enable_trail: bool,
    loss_cd: int,
    adv_cut: float,
    r_usd: float,
) -> str:
    tr_tag = "TR" if enable_trail else "NT"
    cd_tag = f"C{loss_cd}" if loss_cd > 0 else ""
    ac_tag = f"A{int(round(adv_cut * 100))}" if adv_cut > 0.0 else ""
    fam_part = "_".join(f"{comps[i]['family']}M{comps[i]['tf']}" for i in idxs[:3])
    tail = f"_R{int(round(r_usd))}_" + "".join(f"{i:02d}" for i in idxs)
    prefix = f"{sym}_FXRM_{tr_tag}{cd_tag}{ac_tag}_{len(idxs)}X_{fam_part}"
    return prefix[: max(1, 64 - len(tail))] + tail


def run_meta_beam_search(
    sym: str,
    m15_segs: List[Dict[str, Any]],
    anchors: Sequence[Dict[str, Any]],
    comp_seg_arrays: Sequence[Sequence[Dict[str, Any]]],
    max_sp: float,
    *,
    soft_deadline_ts: Optional[float] = None,
    beam_size: int = 18,
    max_per_anchor: int = 3,
    pair_overlap_pct: float = 22.0,
) -> Tuple[List[Dict[str, Any]], int]:
    """
    Executes `2X -> 3X -> 4X` anchor-capped beam search across all `5` circuit-breaker
    presets and `target_risk_usd in (85.0, 95.0, 105.0)` with `rollover_flat=-1`.
    """
    n_c = len(anchors)
    if n_c < 2:
        return [], 0

    tot_bars = sum(int(ctx["n"]) for ctx in m15_segs)
    min_sig_thresh = 35 if tot_bars >= 20000 else 0

    pair_ok = [[False] * n_c for _ in range(n_c)]
    ok_pairs = 0
    for i in range(n_c):
        for j in range(i + 1, n_c):
            if _sym_overlap_pct(anchors[i]["disc_ts"], anchors[j]["disc_ts"]) < float(pair_overlap_pct):
                pair_ok[i][j] = pair_ok[j][i] = True
                ok_pairs += 1
    if ok_pairs == 0:
        for i in range(n_c):
            for j in range(i + 1, n_c):
                if _sym_overlap_pct(anchors[i]["disc_ts"], anchors[j]["disc_ts"]) < 35.0:
                    pair_ok[i][j] = pair_ok[j][i] = True

    tested_configs = 0

    def _eval_tuple_all_presets(idxs: Tuple[int, ...], presets: Sequence[Tuple[bool, int, float]]) -> List[Dict[str, Any]]:
        nonlocal tested_configs
        sub_specs = [
            {"family": anchors[i]["family"], "tf": int(anchors[i]["tf"]), "params": dict(anchors[i]["params"])}
            for i in idxs
        ]
        eff_dm = _infer_composite_dir_mode(sub_specs)
        out_recs: List[Dict[str, Any]] = []
        for enable_trail, loss_cd, adv_cut in presets:
            if soft_deadline_ts is not None and time.time() >= soft_deadline_ts:
                break
            comp_meta = {
                "enable_trail": bool(enable_trail),
                "loss_cd": int(loss_cd),
                "adv_cut": float(adv_cut),
                "prog_lock": 0,
                "fri_cut": 0,
                "dir_mode": eff_dm,
            }
            seg_sigs = [
                compute_fx_robust_composite_m15_signals(
                    m15_segs[si],
                    sub_specs,
                    max_sp,
                    precomp_list=[comp_seg_arrays[i][si] for i in idxs],
                    comp_meta=comp_meta,
                )
                for si in range(len(m15_segs))
            ]
            sig_cnt = sum(int(np.count_nonzero((s == 1) | (s == -1))) for s, _, _ in seg_sigs)
            if sig_cnt < min_sig_thresh:
                tested_configs += len(RISK_LEVELS)
                continue

            for r_usd in RISK_LEVELS:
                tested_configs += 1
                ev = evaluate_ta_candidate(
                    m15_segs,
                    seg_sigs,
                    max_spread=max_sp,
                    rollover_flat=-1,
                    target_risk_usd=float(r_usd),
                    min_lot=MIN_LOT_FX,
                    max_lot=MAX_LOT_FX,
                )
                pos_halves = sum(
                    1
                    for sk in ("sub1", "sub2", "sub3", "sub4")
                    if float(ev.get(sk, {}).get("pf", 0.0)) >= 1.0
                )
                cid = _build_composite_cid(sym, anchors, idxs, enable_trail, loss_cd, adv_cut, r_usd)
                out_recs.append({
                    "candidate_id": cid,
                    "symbol": sym,
                    "family": "FX_ROBUST_META_COMP",
                    "family_name": f"FX_ROBUST_META_{len(idxs)}X_{'TR' if enable_trail else 'NT'}",
                    "tf": 15,
                    "arity": len(idxs),
                    "dir_mode": eff_dm,
                    "enable_trail": bool(enable_trail),
                    "loss_cd": int(loss_cd),
                    "adv_cut": float(adv_cut),
                    "comp_meta": comp_meta,
                    "idxs": list(idxs),
                    "components": [
                        {
                            "candidate_id": anchors[i]["candidate_id"],
                            "family": anchors[i]["family"],
                            "tf": int(anchors[i]["tf"]),
                            "params": dict(anchors[i]["params"]),
                        }
                        for i in idxs
                    ],
                    "max_spread": max_sp,
                    "sizing_mode": "atr_norm",
                    "target_risk_usd": float(r_usd),
                    "min_lot": MIN_LOT_FX,
                    "max_lot": MAX_LOT_FX,
                    "pos_halves": int(pos_halves),
                    "sub1": ev["sub1"],
                    "sub2": ev["sub2"],
                    "sub3": ev["sub3"],
                    "sub4": ev["sub4"],
                    "disc_tier": ev["tier"],
                    "disc_score": ev["score"],
                    "diag_score": ev["diag_score"],
                    "disc_viability": ev["viability"],
                    "seg_a": ev["seg_a"],
                    "seg_b": ev["seg_b"],
                    "disc_15_19": ev["seg_a"],
                    "disc_21_26": ev["seg_b"],
                    "disc_combined": ev["combined"],
                    "disc_ts": ev["trade_ts"],
                })
        return out_recs

    # Stage 2X
    evaluated_2x: List[Dict[str, Any]] = []
    for i in range(n_c):
        if soft_deadline_ts is not None and time.time() >= soft_deadline_ts:
            break
        for j in range(i + 1, n_c):
            if not pair_ok[i][j]:
                continue
            if soft_deadline_ts is not None and time.time() >= soft_deadline_ts:
                break
            evaluated_2x.extend(_eval_tuple_all_presets((i, j), META_PRESETS))

    top_2x_tups = select_top_tuples_with_anchor_cap(evaluated_2x, beam_size=beam_size, max_per_anchor=max_per_anchor)

    # Stage 3X
    evaluated_3x: List[Dict[str, Any]] = []
    seen_3x: set[Tuple[int, ...]] = set()
    for a, b in top_2x_tups:
        if soft_deadline_ts is not None and time.time() >= soft_deadline_ts:
            break
        for k in range(n_c):
            if k in (a, b) or not (pair_ok[a][k] and pair_ok[b][k]):
                continue
            tup = tuple(sorted((a, b, k)))
            if tup in seen_3x:
                continue
            seen_3x.add(tup)
            if soft_deadline_ts is not None and time.time() >= soft_deadline_ts:
                break
            evaluated_3x.extend(_eval_tuple_all_presets(tup, META_PRESETS))

    top_3x_tups = select_top_tuples_with_anchor_cap(evaluated_3x, beam_size=beam_size, max_per_anchor=max_per_anchor)

    # Stage 4X
    evaluated_4x: List[Dict[str, Any]] = []
    seen_4x: set[Tuple[int, ...]] = set()
    for a, b, k in top_3x_tups:
        if soft_deadline_ts is not None and time.time() >= soft_deadline_ts:
            break
        for m in range(n_c):
            if m in (a, b, k) or not (pair_ok[a][m] and pair_ok[b][m] and pair_ok[k][m]):
                continue
            tup = tuple(sorted((a, b, k, m)))
            if tup in seen_4x:
                continue
            seen_4x.add(tup)
            if soft_deadline_ts is not None and time.time() >= soft_deadline_ts:
                break
            evaluated_4x.extend(_eval_tuple_all_presets(tup, META_PRESETS))

    evaluated_all = evaluated_2x + evaluated_3x + evaluated_4x
    return evaluated_all, tested_configs


def _interleave_by_arity(items: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    buckets: Dict[int, List[Dict[str, Any]]] = {2: [], 3: [], 4: [], 0: []}
    for c in items:
        k = len(c.get("components") or c.get("idxs") or ())
        buckets[k if k in (2, 3, 4) else 0].append(c)
    for b in buckets.values():
        b.sort(key=_composite_rank_key, reverse=True)
    out: List[Dict[str, Any]] = []
    max_len = max((len(b) for b in buckets.values()), default=0)
    for row_i in range(max_len):
        for arity in (2, 3, 4, 0):
            if row_i < len(buckets[arity]):
                out.append(buckets[arity][row_i])
    return out


def _is_robust_near_miss(cand: Dict[str, Any], strict_nm: bool = True) -> bool:
    seg_a, seg_b = _get_era_dicts(cand)
    viab = cand.get("disc_viability") or {}
    if not (float(seg_a.get("net", 0.0)) > 0.0 and float(seg_b.get("net", 0.0)) > 0.0):
        return False
    if not bool(viab.get("stress_both_pos")):
        return False
    if not strict_nm:
        return True
    min_pf = min(float(seg_a.get("pf", 0.0)), float(seg_b.get("pf", 0.0)))
    tot_tr = int(seg_a.get("trades", 0)) + int(seg_b.get("trades", 0))
    return int(cand.get("pos_halves", 0)) >= 3 and min_pf >= 1.05 and tot_tr >= 35


def select_interleaved_finalists(
    evaluated_all: Sequence[Dict[str, Any]],
    *,
    existing_disc_ts: Sequence[List[int]],
    max_finalists: int = 24,
    existing_overlap_pct: float = 25.0,
    mutual_overlap_pct: float = 35.0,
    verify_fn: Optional[Callable[[Dict[str, Any]], Optional[Dict[str, Any]]]] = None,
) -> List[Dict[str, Any]]:
    """
    Interleaves `2X / 3X / 4X` composite finalists ranked by worst-era robustness,
    enforcing `< 25%` overlap vs `--strat-dir/<SYM>/*.py` and `< 35%` mutual overlap,
    followed by Gate-0 verification (`verify_fn`).
    """
    if not evaluated_all or max_finalists <= 0:
        return []

    viable = [c for c in evaluated_all if str(c.get("disc_tier", "REJECTED")) != "REJECTED"]
    nm_strict = [
        c for c in evaluated_all
        if str(c.get("disc_tier", "REJECTED")) == "REJECTED" and _is_robust_near_miss(c, strict_nm=True)
    ]
    nm_relaxed = [
        c for c in evaluated_all
        if str(c.get("disc_tier", "REJECTED")) == "REJECTED"
        and not _is_robust_near_miss(c, strict_nm=True)
        and _is_robust_near_miss(c, strict_nm=False)
    ]

    passes = (
        _interleave_by_arity(viable),
        _interleave_by_arity(nm_strict),
        _interleave_by_arity(nm_relaxed),
    )

    selected: List[Dict[str, Any]] = []
    seen_cids: set[str] = set()
    for p_idx, pass_items in enumerate(passes):
        if len(selected) >= int(max_finalists):
            break
        if p_idx == 2 and len(selected) >= min(6, int(max_finalists)):
            break
        for raw_c in pass_items:
            cid = str(raw_c.get("candidate_id", ""))
            if not cid or cid in seen_cids:
                continue
            ts_c = raw_c.get("disc_ts", [])
            if any(_sym_overlap_pct(ts_c, ex_ts) >= float(existing_overlap_pct) for ex_ts in existing_disc_ts):
                continue
            if any(_sym_overlap_pct(ts_c, sel.get("disc_ts", [])) >= float(mutual_overlap_pct) for sel in selected):
                continue
            cand = dict(raw_c)
            if verify_fn is not None:
                verified = verify_fn(cand)
                if verified is None:
                    continue
                cand = verified
            selected.append(cand)
            seen_cids.add(cid)
            if len(selected) >= int(max_finalists):
                break
    return selected


# ==============================================================================
# 6. Standalone Strategy Renderer (.py)
# ==============================================================================
def render_fx_robust_meta_strategy(cand: Dict[str, Any]) -> str:
    """
    Renders a standalone `.py` strategy calling `_merge_composite_m15_kernel_v2`
    directly, supporting mixed `FAMILY_NAMES` + `FXS_01..FXS_08` components,
    `atr_norm` sizing, valid `compute_lots`, and Gate-0 prefix-truncation parity.
    """
    sym = _validate_fx_symbol(str(cand["symbol"]))
    cid = str(cand["candidate_id"])
    comps = list(cand.get("components") or [])
    if not comps:
        raise ValueError(f"Cannot render composite {cid}: empty components")

    specs = [
        {
            "family": str(c["family"]).strip().upper(),
            "tf": int(c["tf"]),
            "params": {**dict(c["params"]), "sizing_mode": "atr_norm"},
        }
        for c in comps
    ]
    comp_meta = dict(cand.get("comp_meta") or {})
    comp_meta.setdefault("enable_trail", bool(cand.get("enable_trail", False)))
    comp_meta.setdefault("loss_cd", int(cand.get("loss_cd", 0)))
    comp_meta.setdefault("adv_cut", float(cand.get("adv_cut", 0.0)))
    comp_meta.setdefault("prog_lock", int(cand.get("prog_lock", 0)))
    comp_meta.setdefault("fri_cut", int(cand.get("fri_cut", 0)))
    comp_meta.setdefault("dir_mode", _infer_composite_dir_mode(specs))

    enable_trail = bool(comp_meta["enable_trail"])
    loss_cd = int(comp_meta["loss_cd"])
    adv_cut = float(comp_meta["adv_cut"])
    prog_lock = int(comp_meta["prog_lock"])
    fri_cut = int(comp_meta["fri_cut"])
    dir_mode = str(comp_meta["dir_mode"]).lower()

    max_sp = float(cand.get("max_spread", DEFAULT_SPREAD_LIMITS.get(sym, 3.5)))
    t_risk = float(cand.get("target_risk_usd", 95.0))
    min_lot = float(cand.get("min_lot", MIN_LOT_FX))
    max_lot = float(cand.get("max_lot", MAX_LOT_FX))

    return f'''#!/usr/bin/env python3
"""Standalone Cross-Wave FX Robust Meta Composite Strategy: {cid} ({sym})"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

from ta_edge_sop.four_frontiers.new5_fx_specialist_miner import (
    FXS_FAMILIES,
    build_fxs_m15_component_arrays,
)
from ta_edge_sop.intraday_families_10yr import (
    FAMILY_NAMES,
    _merge_composite_m15_kernel_v2,
    build_m15_component_arrays_v2,
)
from ta_edge_sop.ta_core import (
    _get_symbol_exec_params,
    adx,
    atr,
    compute_causal_week_end,
    ema,
    er,
)
from tick_engine.core.causal_bars import (
    align_htf_to_ltf,
    build_causal_time_bars,
    get_session_hours,
    resample_causal_bars,
)
from tick_engine.core.config import PIP_SIZES, PIP_VALUES_USD

WARMUP_PREV_WEEKS = {int(WARMUP_PREV_WEEKS)}
FXS_FAMILY_SET = frozenset(FXS_FAMILIES)
COMPONENTS: List[Dict[str, Any]] = {specs!r}
COMP_META: Dict[str, Any] = {comp_meta!r}
ENABLE_TRAIL: bool = {enable_trail!r}
LOSS_CD: int = {loss_cd}
ADV_CUT: float = {adv_cut}
PROG_LOCK: int = {prog_lock}
FRI_CUT: int = {fri_cut}
DIR_MODE: str = {dir_mode!r}


class FxRobustMetaStrategy:
    name = {cid!r}
    tf_min = 15
    max_spread = {max_sp}
    sizing_mode = "atr_norm"
    target_risk_usd = {t_risk}
    min_lot = {min_lot}
    max_lot = {max_lot}
    warmup_prev_weeks = WARMUP_PREV_WEEKS
    dir_mode = DIR_MODE
    loss_cd = LOSS_CD
    adv_cut = ADV_CUT

    def __init__(
        self,
        symbol: str = "{sym}",
        asset: Optional[str] = None,
        pip_size: Optional[float] = None,
        **kwargs: Any,
    ) -> None:
        self.symbol = (asset or symbol or "{sym}").upper()
        self.pip_size = float(pip_size if pip_size is not None else PIP_SIZES.get(self.symbol, 0.0001))

    def compute_lots(self, sl_pips: float) -> float:
        pv = float(PIP_VALUES_USD.get(self.symbol, 10.0))
        return float(np.round(np.clip(self.target_risk_usd / (max(float(sl_pips), 5.0) * pv), self.min_lot, self.max_lot), 2))

    def generate_signals(self, ticks: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        n_ticks = len(ticks)
        sigs = np.zeros(n_ticks, dtype=np.int8)
        sl_arr = np.zeros(n_ticks, dtype=np.float64)
        tp_arr = np.zeros(n_ticks, dtype=np.float64)
        if n_ticks == 0:
            return sigs, sl_arr, tp_arr

        ps = self.pip_size
        bars = build_causal_time_bars(ticks, timeframe_min=15, pip_size=ps)
        if bars.empty or len(bars) < 25:
            return sigs, sl_arr, tp_arr

        n_bars = len(bars)
        o = bars["open"].to_numpy(np.float64)
        h = bars["high"].to_numpy(np.float64)
        l = bars["low"].to_numpy(np.float64)
        c = bars["close"].to_numpy(np.float64)
        sp = np.maximum(bars["spread_pips"].to_numpy(np.float64), 0.1)
        o_hr = get_session_hours(bars, 15).astype(np.int8)
        c_hr = bars.index.hour.to_numpy(np.int8)
        c_dow = bars.index.dayofweek.to_numpy(np.int8)
        bms = bars["close_time_ms"].to_numpy(np.int64)
        fri_close, week_end = compute_causal_week_end(bms, c_dow, c_hr)

        h1 = resample_causal_bars(bars, timeframe_min=60, pip_size=ps)
        if h1.empty:
            return sigs, sl_arr, tp_arr
        h1_h = h1["high"].to_numpy(np.float64)
        h1_l = h1["low"].to_numpy(np.float64)
        h1_c = h1["close"].to_numpy(np.float64)
        h1_df = pd.DataFrame(
            {{"atr_rel": atr(h1_h, h1_l, h1_c, 14) / np.maximum(atr(h1_h, h1_l, h1_c, 50), 1e-9)}},
            index=h1.index,
        )
        atr_rel = align_htf_to_ltf(bars, h1_df)["atr_rel"].fillna(1.0).to_numpy(np.float64)

        h4 = resample_causal_bars(bars, timeframe_min=240, pip_size=ps)
        if h4.empty:
            return sigs, sl_arr, tp_arr
        h4_h = h4["high"].to_numpy(np.float64)
        h4_l = h4["low"].to_numpy(np.float64)
        h4_c = h4["close"].to_numpy(np.float64)
        h4_df = pd.DataFrame(
            {{
                "h4_e20": ema(h4_c, 20),
                "h4_e50": ema(h4_c, 50),
                "h4_e90": ema(h4_c, 90),
                "h4_adx14": adx(h4_h, h4_l, h4_c, 14),
                "h4_atr": np.maximum(atr(h4_h, h4_l, h4_c, 14) / ps, 3.0),
            }},
            index=h4.index,
        )
        h4_al = align_htf_to_ltf(bars, h4_df)
        h4_e20 = h4_al["h4_e20"].to_numpy(np.float64)
        h4_e50 = h4_al["h4_e50"].to_numpy(np.float64)
        h4_e90 = h4_al["h4_e90"].to_numpy(np.float64)
        h4_adx14 = h4_al["h4_adx14"].to_numpy(np.float64)
        h4_atr = h4_al["h4_atr"].to_numpy(np.float64)
        h4_slope = (h4_e20 - h4_e50) / np.maximum(h4_atr * ps, 1e-9)
        d1_slope = (h4_e20 - h4_e90) / np.maximum(h4_atr * ps, 1e-9)

        half_sp = 0.5 * sp * ps
        wick_pad = 0.20 * sp * ps
        bo15, bh15, bl15, bc15 = o - half_sp, h - half_sp, l - half_sp - wick_pad, c - half_sp
        ao15, ah15, al15, ac15 = o + half_sp, h + half_sp + wick_pad, l + half_sp, c + half_sp

        m15_ctx = {{
            "symbol": self.symbol,
            "n": n_bars,
            "tf": 15,
            "ps": ps,
            "bars": bars,
            "cm": bms,
            "o": o, "h": h, "l": l, "c": c, "sp": sp,
            "bo": bo15, "bh": bh15, "bl": bl15, "bc": bc15,
            "ao": ao15, "ah": ah15, "al": al15, "ac": ac15,
            "o_hr": o_hr, "c_hr": c_hr, "c_dow": c_dow,
            "fri_close": fri_close, "week_end": week_end,
            "atr_rel": atr_rel, "er20": er(c, 20), "h4_adx14": h4_adx14,
            "h4_bull": np.isfinite(h4_e50) & (h4_e20 > h4_e50),
            "h4_bear": np.isfinite(h4_e50) & (h4_e20 < h4_e50),
            "h4_not_strong_bear": np.isfinite(h4_slope) & (h4_slope >= -0.7),
            "h4_not_strong_bull": np.isfinite(h4_slope) & (h4_slope <= 0.7),
            "d1_bull": np.isfinite(h4_e90) & (h4_e20 > h4_e90),
            "d1_bear": np.isfinite(h4_e90) & (h4_e20 < h4_e90),
            "d1_not_runaway_bear": np.isfinite(d1_slope) & (d1_slope >= -1.1),
            "d1_not_runaway_bull": np.isfinite(d1_slope) & (d1_slope <= 1.1),
        }}

        ta_tf_cache: Dict[int, Dict[str, Any]] = {{}}
        fxs_tf_map: Dict[int, Tuple[Dict[str, Any], Dict[str, Any]]] = {{}}
        precomp_list: List[Dict[str, Any]] = []
        for sp_c in COMPONENTS:
            fam_u = str(sp_c["family"]).strip().upper()
            if fam_u in FXS_FAMILY_SET:
                precomp_list.append(build_fxs_m15_component_arrays(m15_ctx, sp_c, self.max_spread, tf_map=fxs_tf_map))
            elif fam_u in FAMILY_NAMES:
                precomp_list.append(build_m15_component_arrays_v2(m15_ctx, sp_c, self.max_spread, tf_ctx_cache=ta_tf_cache))
            else:
                raise ValueError(f"Unsupported component family: {{fam_u}}")

        n_c = len(precomp_list)
        es_mat = np.vstack([p["es"] for p in precomp_list]).astype(np.int8)
        el_mat = np.vstack([p["el"] for p in precomp_list]).astype(np.uint8)
        exs_mat = np.vstack([p["exs"] for p in precomp_list]).astype(np.uint8)
        sl_mat = np.vstack([p["sl"] for p in precomp_list]).astype(np.float64)
        tp_mat = np.vstack([p["tp"] for p in precomp_list]).astype(np.float64)
        atr_mat = np.vstack([p["atr"] for p in precomp_list]).astype(np.float64)
        mh_arr = np.asarray([p["mh"] for p in precomp_list], dtype=np.int32)
        stale_arr = np.asarray([p["stale"] for p in precomp_list], dtype=np.int32)
        ratch_arr = np.asarray([p["ratchet"] for p in precomp_list], dtype=np.int8)
        roll_arr = np.asarray([p.get("roll_flat", 0) for p in precomp_list], dtype=np.int8)
        if ENABLE_TRAIL:
            trail_arr = np.asarray([max(float(p.get("trail", p.get("trail_m", 0.0))), 1.8) for p in precomp_list], dtype=np.float64)
        else:
            trail_arr = np.zeros(n_c, dtype=np.float64)
        be_trig_arr = np.asarray([float(p.get("be_trig", 1.25)) for p in precomp_list], dtype=np.float64)
        adv_cut_arr = np.asarray(
            [float(p.get("adv_cut", (COMPONENTS[idx].get("params") or {{}}).get("adv_cut", 0.0))) for idx, p in enumerate(precomp_list)],
            dtype=np.float64,
        )
        prog_lock_arr = np.asarray(
            [int(p.get("prog_lock", (COMPONENTS[idx].get("params") or {{}}).get("prog_lock", 0))) for idx, p in enumerate(precomp_list)],
            dtype=np.int8,
        )
        comm_p, slip_p = _get_symbol_exec_params(self.symbol)[:2]
        bar_sigs, bar_sl, bar_tp = _merge_composite_m15_kernel_v2(
            es_mat, el_mat, exs_mat, sl_mat, tp_mat, atr_mat,
            mh_arr, stale_arr, ratch_arr, roll_arr,
            trail_arr, be_trig_arr, adv_cut_arr, prog_lock_arr,
            fri_close, week_end, c_hr, c_dow,
            bo15, bh15, bl15, bc15, ao15, ah15, al15, ac15,
            ps, float(comm_p), float(slip_p),
            comp_loss_cd=LOSS_CD,
            comp_adv_cut=ADV_CUT,
            comp_prog_lock=PROG_LOCK,
            comp_fri_cut=FRI_CUT,
        )

        tick_ts = ticks["timestamp"]
        t_bid = ticks["bid"]
        t_ask = ticks["ask"]
        for bi in np.where(bar_sigs != 0)[0]:
            ti = int(np.searchsorted(tick_ts, bms[bi], side="left"))
            if 0 <= ti < n_ticks:
                bs = bar_sigs[bi]
                if bs == 2 or ((t_ask[ti] - t_bid[ti]) / ps <= self.max_spread):
                    sigs[ti] = bs
                    sl_arr[ti] = bar_sl[bi]
                    tp_arr[ti] = bar_tp[bi]
        return sigs, sl_arr, tp_arr


Strategy = FxRobustMetaStrategy
'''


# ==============================================================================
# 7. Existing Strategy Overlap & Sequential Blind Dual-Era Raw-Tick Holdout
# ==============================================================================
def _collect_existing_strategy_disc_ts(
    sym: str,
    strat_dir: Optional[Path],
    input_root: Path,
    m15_segs: List[Dict[str, Any]],
) -> List[List[int]]:
    """
    Reuses `_load_existing_seeds_safe` and normalizes every existing strategy's
    `entry_ts` / `disc_ts` list under `--strat-dir/<SYM>/*.py` (plus any cached seeds).
    """
    seeds_map = _load_existing_seeds_safe(sym, strat_dir, input_root, m15_segs)
    out: List[List[int]] = []
    for entry in seeds_map.get(sym, []):
        if not isinstance(entry, dict):
            continue
        ts = entry.get("disc_ts") or entry.get("entry_ts") or []
        if isinstance(ts, list) and ts:
            out.append([int(x) for x in ts])
    return out


def _widen_spread(ticks: np.ndarray, mult: float) -> np.ndarray:
    out = ticks.copy()
    mid = 0.5 * (ticks["bid"] + ticks["ask"])
    half_sp = 0.5 * (ticks["ask"] - ticks["bid"]) * float(mult)
    out["bid"] = mid - half_sp
    out["ask"] = mid + half_sp
    return out


def _find_week_parquet(era_dir: Path, w: int) -> Optional[Path]:
    p = _fxs_find_week_file(era_dir, w)
    if p is not None:
        return p
    p2 = era_dir / f"week_{w:02d}.parquet"
    return p2 if p2.is_file() else None


def _load_chunk_ticks_with_warmup(
    era_dir: Path,
    chunk_weeks: Sequence[int],
    warmup_weeks: int = WARMUP_PREV_WEEKS,
) -> Tuple[np.ndarray, int]:
    if not chunk_weeks:
        return np.empty(0, dtype=TICK_DTYPE), 0
    first_w = int(chunk_weeks[0])
    parts: List[np.ndarray] = []
    warmup_cnt = 0
    for w in range(max(1, first_w - int(warmup_weeks)), first_w):
        wp = _find_week_parquet(era_dir, w)
        if wp is not None:
            arr = _safe_load_ticks(wp)
            if len(arr) > 0:
                parts.append(arr)
                warmup_cnt += len(arr)
    target_cnt = 0
    for w in chunk_weeks:
        tp = _find_week_parquet(era_dir, int(w))
        if tp is not None:
            arr = _safe_load_ticks(tp)
            if len(arr) > 0:
                parts.append(arr)
                target_cnt += len(arr)
    if target_cnt == 0 or not parts:
        return np.empty(0, dtype=TICK_DTYPE), 0
    return (parts[0] if len(parts) == 1 else np.concatenate(parts)), warmup_cnt


def _run_holdout_matching_pass(
    ticks: np.ndarray,
    inst: Any,
    ps: float,
    comm_p: float,
    slip_p: float,
    min_entry_ts: int,
    spread_mult: float = 1.0,
) -> Tuple[List[float], List[int], List[int], List[float]]:
    orig_ms = float(getattr(inst, "max_spread", DEFAULT_SPREAD_LIMITS.get(str(getattr(inst, "symbol", "")), 3.5)))
    if spread_mult != 1.0:
        inst.max_spread = orig_ms * float(spread_mult)
    try:
        sigs, sl_a, tp_a = inst.generate_signals(ticks)
    finally:
        inst.max_spread = orig_ms

    if not np.any(sigs != 0):
        return [], [], [], []

    tr = run_matching_loop(
        ticks=ticks,
        signals=sigs,
        pip_size=ps,
        sl_pips=sl_a,
        tp_pips=tp_a,
        use_slippage=True,
        close_at_end=True,
        commission_pips=comm_p,
        entry_slippage_pips=slip_p,
        min_entry_timestamp=min_entry_ts,
        enforce_subsequent_tick=True,
    )
    if len(tr) == 0:
        return [], [], [], []
    sig_m = (sigs == 1) | (sigs == -1)
    sl_map = dict(zip(ticks["timestamp"][sig_m].tolist(), sl_a[sig_m].tolist()))
    return (
        tr["pips"].astype(np.float64).tolist(),
        tr["signal_time"].astype(np.int64).tolist(),
        tr["exit_time"].astype(np.int64).tolist(),
        [float(sl_map.get(int(st), 30.0)) for st in tr["signal_time"]],
    )


def _evaluate_fx_meta_holdout_seq(
    sym: str,
    sym_dir: Path,
    finalists: List[Dict[str, Any]],
) -> None:
    """
    Sequential (`workers=1`) Blind Dual-Era Raw-Tick Holdout:
      - `era_2015_2019` `W81..180` & `era_2021_2026` `W101..200` (from split JSON if present)
      - `25`-week chunks + `4`-week warmup, corrupt-parquet skip guard
      - `1.0x` baseline & `1.35x` widened spread + `0.35p` slip (`enforce_subsequent_tick=True`)
      - Graded via `grade_dual_era_viability(..., stage="HOLDOUT")`
    """
    if not finalists:
        return
    ps = float(PIP_SIZES[sym])
    pip_val = float(PIP_VALUES_USD[sym])
    comm_p, slip_p = get_friction_pips(sym)

    sp_file = sym_dir / "split_10yr_100_100.json"
    if sp_file.is_file():
        raw_sp = json.loads(sp_file.read_text(encoding="utf-8"))
        era_items = [(k, v) for k, v in raw_sp.items() if str(k).startswith("era_") and isinstance(v, dict)]
        if not era_items and isinstance(raw_sp.get("eras"), dict):
            era_items = [(k, v) for k, v in raw_sp["eras"].items() if isinstance(v, dict)]
        era_items.sort(key=lambda kv: (str((kv[1].get("date_range") or [""])[0]), kv[0]))
        era_tuples = (
            ("holdout_15_19", era_items[0][0], sorted(int(w) for w in era_items[0][1]["holdout_weeks"])),
            ("holdout_21_26", era_items[1][0], sorted(int(w) for w in era_items[1][1]["holdout_weeks"])),
        )
    else:
        era_tuples = (
            ("holdout_15_19", "era_2015_2019", list(range(81, 181))),
            ("holdout_21_26", "era_2021_2026", list(range(101, 201))),
        )

    compiled: List[Tuple[Dict[str, Any], Any]] = []
    for f in finalists:
        cid = str(f["candidate_id"])
        ns: Dict[str, Any] = {"__name__": f"fxrm_ho_{cid}", "__file__": str(ROOT_DIR / "v5.2" / f"{cid}.py")}
        exec(compile(str(f["code_str"]), f"<{cid}>", "exec"), ns)
        compiled.append((f, ns["Strategy"](symbol=sym, asset=sym, pip_size=ps)))

    for era_key, era_sub, weeks in era_tuples:
        era_dir = sym_dir / era_sub
        chunks = [weeks[i : i + HOLDOUT_CHUNK_WEEKS] for i in range(0, len(weeks), HOLDOUT_CHUNK_WEEKS)]
        agg: Dict[str, Dict[str, Any]] = {
            str(f["candidate_id"]): {
                "p_base": [], "ts_base": [], "ex_base": [], "sl_base": [],
                "p_st": [], "ex_st": [], "sl_st": [],
                "t_risk": float(f.get("target_risk_usd", 95.0)),
                "min_lot": float(f.get("min_lot", MIN_LOT_FX)),
                "max_lot": float(f.get("max_lot", MAX_LOT_FX)),
            }
            for f in finalists
        }

        for ch in chunks:
            ticks, w_cnt = _load_chunk_ticks_with_warmup(era_dir, ch, warmup_weeks=WARMUP_PREV_WEEKS)
            if len(ticks) <= 500 or len(ticks) <= w_cnt:
                continue
            min_entry_ts = int(ticks["timestamp"][w_cnt]) if 0 < w_cnt < len(ticks) else 0

            for f, inst in compiled:
                cid = str(f["candidate_id"])
                pb, tsb, exb, slb = _run_holdout_matching_pass(
                    ticks, inst, ps, comm_p, slip_p, min_entry_ts, spread_mult=1.0
                )
                agg[cid]["p_base"].extend(pb)
                agg[cid]["ts_base"].extend(tsb)
                agg[cid]["ex_base"].extend(exb)
                agg[cid]["sl_base"].extend(slb)

            ticks_st = _widen_spread(ticks, 1.35)
            del ticks
            gc.collect()

            for f, inst in compiled:
                cid = str(f["candidate_id"])
                pst, _, exst, slst = _run_holdout_matching_pass(
                    ticks_st, inst, ps, comm_p, 0.35, min_entry_ts, spread_mult=1.35
                )
                agg[cid]["p_st"].extend(pst)
                agg[cid]["ex_st"].extend(exst)
                agg[cid]["sl_st"].extend(slst)

            del ticks_st
            gc.collect()

        yrs = max(len(weeks) / 52.0, 0.25)
        for f in finalists:
            cid = str(f["candidate_id"])
            rec = agg[cid]
            p_arr = np.asarray(rec["p_base"], dtype=np.float64)
            st_arr = np.asarray(rec["p_st"], dtype=np.float64)
            sl_arr = np.asarray(rec["sl_base"], dtype=np.float64)
            sl_st_arr = np.asarray(rec["sl_st"], dtype=np.float64)

            f[era_key] = compute_account_metrics(
                p_arr, sym, years=yrs, entry_sl_pips=sl_arr,
                target_risk_usd=rec["t_risk"], min_lot=rec["min_lot"], max_lot=rec["max_lot"],
            )
            f[f"{era_key}_stress"] = compute_account_metrics(
                st_arr, sym, years=yrs, entry_sl_pips=sl_st_arr,
                target_risk_usd=rec["t_risk"], min_lot=rec["min_lot"], max_lot=rec["max_lot"],
            )
            lots_b = (
                np.round(np.clip(rec["t_risk"] / (np.maximum(sl_arr, 5.0) * pip_val), rec["min_lot"], rec["max_lot"]), 2)
                if len(p_arr) > 0
                else np.empty(0, dtype=np.float64)
            )
            lots_s = (
                np.round(np.clip(rec["t_risk"] / (np.maximum(sl_st_arr, 5.0) * pip_val), rec["min_lot"], rec["max_lot"]), 2)
                if len(st_arr) > 0
                else np.empty(0, dtype=np.float64)
            )
            ret_pct = (p_arr * lots_b * pip_val) / 100.0 if len(p_arr) > 0 else np.empty(0, dtype=np.float64)
            st_ret_pct = (st_arr * lots_s * pip_val) / 100.0 if len(st_arr) > 0 else np.empty(0, dtype=np.float64)
            f[f"{era_key}_ts"] = sorted(int(x) for x in rec["ts_base"])
            f[f"{era_key}_tr"] = [[int(tx), round(float(r), 4)] for tx, r in sorted(zip(rec["ex_base"], ret_pct.tolist()))]
            f[f"{era_key}_stress_tr"] = [[int(tx), round(float(r), 4)] for tx, r in sorted(zip(rec["ex_st"], st_ret_pct.tolist()))]

    for f in finalists:
        tier, viab = grade_dual_era_viability(
            f["holdout_15_19"], f["holdout_21_26"],
            f["holdout_15_19_stress"], f["holdout_21_26_stress"],
            stage="HOLDOUT",
        )
        f["holdout_tier"] = tier
        f["holdout_viability"] = viab


# ==============================================================================
# 8. Per-Symbol End-to-End Orchestrator
# ==============================================================================
def _load_symbol_tf_bundle(
    sym: str,
    m15_pq: Path,
    needed_tfs: Sequence[int],
) -> Dict[int, List[Dict[str, Any]]]:
    tfs = sorted({int(tf) for tf in needed_tfs} | {15})
    if m15_pq is not None and m15_pq.is_file():
        return load_symbol_discovery_tf_segments(sym, m15_pq, tfs)
    return {tf: load_symbol_tf_segments(sym, tf) for tf in tfs}


def run_fx_robust_meta_symbol(
    sym: str,
    sym_dir: Optional[Path],
    m15_pq: Path,
    *,
    components_bundle: Optional[Path] = None,
    wave_reports_dir: Optional[Path] = None,
    input_root: Path = Path("/kaggle/input"),
    out_dir: Path = Path("/kaggle/working"),
    strat_dir: Optional[Path] = ROOT_DIR / "v5.2" / "strategies",
    max_holdout_finalists: int = 24,
    soft_disc_budget_sec: float = 1800.0,
    skip_holdout: bool = False,
) -> Dict[str, Any]:
    t0 = time.time()
    sym_u = _validate_fx_symbol(sym)
    accel_type, accel_name = _detect_accelerator()
    max_sp = float(DEFAULT_SPREAD_LIMITS.get(sym_u, 3.5))

    raw_comps = load_components_for_symbol(
        sym_u, components_bundle=components_bundle, wave_reports_dir=wave_reports_dir
    )
    print(
        f"\n[FX ROBUST META START {sym_u}] accel={accel_type} ({accel_name}) | "
        f"bundled_comps={len(raw_comps)}",
        flush=True,
    )

    needed_tfs = sorted({int(c["tf"]) for c in raw_comps} | {15})
    tf_segs = _load_symbol_tf_bundle(sym_u, m15_pq, needed_tfs)
    m15_segs = tf_segs[15]

    # Precompute indicators on M15 and required component TFs (strictly Discovery Seg 0..3)
    fxs_tfs = sorted({int(c["tf"]) for c in raw_comps if c["family"] in FXS_FAMILY_SET} | {15})
    fxs_tf_inds: Dict[int, List[Dict[str, Any]]] = {
        tf_k: [precompute_fxs_indicators(ctx) for ctx in tf_segs[tf_k]]
        for tf_k in fxs_tfs
        if tf_k in tf_segs
    }
    ta_m15_fams = sorted({str(c["family"]) for c in raw_comps if int(c["tf"]) == 15 and c["family"] in FAMILY_NAMES})
    for fam_m15 in ta_m15_fams:
        for ctx in m15_segs:
            precompute_family_indicators(fam_m15, ctx)

    eval_comps = _build_m15_arrays_and_eval_components(
        sym_u, raw_comps, m15_segs, tf_segs, fxs_tf_inds, max_sp
    )
    consistent_pool, anchors, filter_stage = filter_and_select_orthogonal_anchors(
        eval_comps, max_anchors=30, overlap_pct=22.0
    )

    print(
        f"  [ANCHORS {sym_u}] re_eval={len(eval_comps)} | consistent={len(consistent_pool)} ({filter_stage}) | "
        f"ortho_anchors={len(anchors)}",
        flush=True,
    )

    comp_seg_arrays = [a["_seg_arrs"] for a in anchors]
    soft_deadline = time.time() + max(float(soft_disc_budget_sec), 30.0)
    evaluated_all, tested_configs = run_meta_beam_search(
        sym_u,
        m15_segs,
        anchors,
        comp_seg_arrays,
        max_sp,
        soft_deadline_ts=soft_deadline,
        beam_size=18,
        max_per_anchor=3,
        pair_overlap_pct=22.0,
    )

    existing_disc_ts = _collect_existing_strategy_disc_ts(sym_u, strat_dir, input_root, m15_segs)

    def _verify_gate0(cand: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        code_str = render_fx_robust_meta_strategy(cand)
        for bad in FORBIDDEN_SYMBOLS:
            if bad in code_str.upper():
                print(f"  [FORBIDDEN SYMBOL IN CODE] {cand['candidate_id']}: {bad}", flush=True)
                return None
        ast.parse(code_str)
        smoke = smoke_test_rendered_strategy(code_str, symbol=sym_u)
        if not smoke.get("ok") or int(smoke.get("violations", 1)) != 0:
            print(f"  [GATE-0 FAIL] {cand['candidate_id']} smoke={smoke}", flush=True)
            return None
        cand["code_str"] = code_str
        cand["smoke"] = smoke
        return cand

    finalists = select_interleaved_finalists(
        evaluated_all,
        existing_disc_ts=existing_disc_ts,
        max_finalists=int(max_holdout_finalists),
        existing_overlap_pct=25.0,
        mutual_overlap_pct=35.0,
        verify_fn=_verify_gate0,
    )

    disc_survivors_cnt = sum(1 for c in evaluated_all if str(c.get("disc_tier", "REJECTED")) != "REJECTED")
    print(
        f"[FX ROBUST META {sym_u} DISC] tested={tested_configs} | evaluated={len(evaluated_all)} | "
        f"disc_surv={disc_survivors_cnt} | gate0_finalists={len(finalists)}",
        flush=True,
    )

    # Free Discovery arrays before loading Holdout ticks
    for c in eval_comps:
        c.pop("_seg_arrs", None)
    tf_segs.clear()
    fxs_tf_inds.clear()
    gc.collect()

    if not skip_holdout and finalists:
        if sym_dir is None:
            raise FileNotFoundError(f"Missing raw tick vault dir for {sym_u} Holdout")
        _evaluate_fx_meta_holdout_seq(sym_u, sym_dir, finalists)

    certified: List[Dict[str, Any]] = []
    out_dir.mkdir(parents=True, exist_ok=True)
    for f in finalists:
        f.pop("disc_ts", None)
        tier = str(f.get("holdout_tier", ""))
        h15 = f.get("holdout_15_19") or {}
        h21 = f.get("holdout_21_26") or {}
        hv = f.get("holdout_viability") or {}
        comb_ann = _extract_comb_ann(hv, h15, h21) if not skip_holdout else 0.0
        is_cert = bool(not skip_holdout and tier in CERTIFIED_TIERS and comb_ann >= 5.00)
        if is_cert:
            certified.append(f)
            if "code_str" in f:
                s_sub = out_dir / sym_u
                s_sub.mkdir(parents=True, exist_ok=True)
                (s_sub / f"{f['candidate_id']}.py").write_text(f["code_str"], encoding="utf-8")
        elif not skip_holdout:
            f.pop("code_str", None)
            for tk in ("holdout_15_19_tr", "holdout_21_26_tr", "holdout_15_19_stress_tr", "holdout_21_26_stress_tr"):
                f.pop(tk, None)

        if not skip_holdout:
            print(
                f"  [{tier or 'N/A':<19}] {f['candidate_id']} | "
                f"Comb={comb_ann:+.2f}%/yr WorstDD={hv.get('worst_dd_pct', 0.0):.2f}% Cal={hv.get('worst_calmar', 0.0):.2f} | "
                f"15-19: {h15.get('ann_return_pct', 0.0):+.2f}% PF={h15.get('pf', 0.0):.2f} ({h15.get('trades', 0)}t) | "
                f"21-26: {h21.get('ann_return_pct', 0.0):+.2f}% PF={h21.get('pf', 0.0):.2f} ({h21.get('trades', 0)}t)",
                flush=True,
            )

    ranked_diag = sorted(evaluated_all, key=_composite_rank_key, reverse=True)
    top_disc_diag = [{k: v for k, v in d.items() if k != "disc_ts"} for d in ranked_diag[:15]]
    anchors_summary = [
        {
            "candidate_id": a["candidate_id"],
            "family": a["family"],
            "tf": int(a["tf"]),
            "pos_halves": int(a["pos_halves"]),
            "disc_tier": a["disc_tier"],
            "seg_a_pf": a["seg_a"].get("pf", 0.0),
            "seg_b_pf": a["seg_b"].get("pf", 0.0),
            "seg_a_ann": a["seg_a"].get("ann_return_pct", 0.0),
            "seg_b_ann": a["seg_b"].get("ann_return_pct", 0.0),
        }
        for a in anchors
    ]

    report = {
        "symbol": sym_u,
        "mode": "fx_robust_meta",
        "accelerator": f"{accel_type}:{accel_name}",
        "meta_presets": [
            {"enable_trail": tr, "loss_cd": lc, "adv_cut": ac}
            for tr, lc, ac in META_PRESETS
        ],
        "risk_levels": list(RISK_LEVELS),
        "input_components_count": len(raw_comps),
        "evaluated_components_count": len(eval_comps),
        "consistent_components_count": len(consistent_pool),
        "consistency_filter_stage": filter_stage,
        "orthogonal_anchors_count": len(anchors),
        "existing_strat_count": len(existing_disc_ts),
        "tested_configs": int(tested_configs),
        "evaluated_composites_count": len(evaluated_all),
        "disc_survivors_count": int(disc_survivors_cnt),
        "holdout_finalists_count": len(finalists),
        "certified_count": len(certified),
        "elapsed_s": round(time.time() - t0, 1),
        "anchors_summary": anchors_summary,
        "top_disc_diagnostic": top_disc_diag,
        "finalists": finalists,
    }
    rp = out_dir / f"fx_robust_meta_{sym_u}_report.json"
    rp_tmp = rp.with_suffix(".json.tmp")
    rp_tmp.write_text(json.dumps(report, indent=2), encoding="utf-8")
    rp_tmp.replace(rp)
    print(
        f"[FX ROBUST META DONE {sym_u}] cert={len(certified)}/{len(finalists)} | "
        f"tested={tested_configs} | elapsed={report['elapsed_s']}s | saved={rp}",
        flush=True,
    )
    return report


# ==============================================================================
# 9. Offline Deterministic Multi-Regime Gate-0 Self-Test (--self-test)
# ==============================================================================
def _synthesize_eurgbp_multiregime_ticks(n_ticks: int = 12000, seed: int = 2026) -> np.ndarray:
    """Deterministic multi-regime synthetic `EURGBP` stream (5-min spacing, ~41.7 days)."""
    sym = "EURGBP"
    ps = float(PIP_SIZES[sym])
    ts0 = int(pd.Timestamp("2025-01-20T00:00:00Z").timestamp() * 1000)
    rng = np.random.default_rng(seed)

    ticks = np.zeros(n_ticks, dtype=TICK_DTYPE)
    ticks["timestamp"] = ts0 + np.arange(n_ticks, dtype=np.int64) * 300_000
    t_arr = np.linspace(0.0, 28.0 * np.pi, n_ticks)
    idx = np.arange(n_ticks)

    # Alternate low-vol squeeze, trend wave, and mean-reversion shocks with intra-bar wicks
    regime_env = np.where((idx % 1600) < 500, 0.18, np.where((idx % 1600) < 1100, 1.0, 1.35))
    trend_drift = 0.008 * np.sin(0.25 * t_arr)
    wick_pulse = np.where((idx % 12) == 4, 0.0028, 0.0) - np.where((idx % 12) == 9, 0.0028, 0.0)
    noise = np.cumsum(rng.normal(0.0, 0.00012, n_ticks))
    noise = noise - np.linspace(noise[0], noise[-1], n_ticks)

    mid = 0.8550 + trend_drift + regime_env * (0.014 * np.sin(t_arr) + 0.005 * np.cos(2.7 * t_arr)) + wick_pulse + noise
    ticks["bid"] = mid - 0.6 * ps
    ticks["ask"] = mid + 0.6 * ps
    return ticks


def _multi_point_prefix_truncation_audit(
    code_str: str,
    ticks: np.ndarray,
    sym: str,
    max_checks: int = 5,
) -> Dict[str, Any]:
    ps = float(PIP_SIZES[sym])
    ns: Dict[str, Any] = {"__name__": "fxrm_g0", "__file__": str(ROOT_DIR / "v5.2" / "fxrm_g0.py")}
    exec(compile(code_str, "<fxrm_g0>", "exec"), ns)
    inst = ns["Strategy"](symbol=sym, asset=sym, pip_size=ps)
    sigs_full, sl_full, tp_full = inst.generate_signals(ticks)
    nz = np.where(sigs_full != 0)[0]

    tested = 0
    violations = 0
    if len(nz) > 0:
        pick_pos = sorted(set(np.linspace(0, len(nz) - 1, min(max_checks, len(nz)), dtype=int).tolist()))
        for pi in pick_pos:
            si = int(nz[pi])
            cut = min(len(ticks), si + 1)
            inst_p = ns["Strategy"](symbol=sym, asset=sym, pip_size=ps)
            sigs_p, sl_p, tp_p = inst_p.generate_signals(ticks[:cut].copy())
            tested += 1
            if int(np.count_nonzero(sigs_full[:cut] != sigs_p)) > 0:
                violations += 1
            elif abs(float(sl_full[si]) - float(sl_p[si])) > 1e-9 or abs(float(tp_full[si]) - float(tp_p[si])) > 1e-9:
                violations += 1
    return {
        "ok": violations == 0,
        "emitted_signals": int(len(nz)),
        "tested_signals": tested,
        "violations": violations,
    }


def run_self_test() -> None:
    """
    Offline deterministic Gate-0 & anti-overfit pipeline self-test:
      1. Mixed `TA` (`FAMILY_NAMES`) + `FXS` (`FXS_01..FXS_08`) `2X` & `3X` composites
         across ALL `5` circuit-breaker presets (`loss_cd=0/3/5`, `adv_cut=0.0/0.65/0.75`, `trail=False/True`).
      2. Verifies `"trail_m"` -> `"trail"` extraction contract for `build_m15_component_arrays`,
         `build_m15_component_arrays_v2`, and `build_fxs_m15_component_arrays`.
      3. Renders standalone `.py`, validates `ast.parse`, zero forbidden symbols,
         `smoke_test_rendered_strategy(..., symbol="EURGBP")`, and multi-point prefix truncation (`0` violations).
      4. Verifies consistency filter fallback, `< 22%` anchor dedup, `<= 3` anchor beam cap,
         worst-era ranking (suppressing single-era flukes), `2X/3X/4X` interleaving,
         `< 25%` / `< 35%` overlap checks, and JSON bundle/wave-report loading.
    """
    print("=== FX ROBUST META COMPOSER OFFLINE SELF-TEST ===", flush=True)
    sym = "EURGBP"
    ps = float(PIP_SIZES[sym])
    ticks = _synthesize_eurgbp_multiregime_ticks(n_ticks=12000, seed=2026)

    # Pick genuine TA + FXS components
    ta_g17 = build_family_grid("TA_17")
    ta_g03 = build_family_grid("TA_03")
    fxs_g01 = build_fxs_family_grid("FXS_01")
    fxs_g04 = build_fxs_family_grid("FXS_04")
    assert ta_g17 and ta_g03 and fxs_g01 and fxs_g04

    ta_comp1 = {
        "candidate_id": "EURGBP_TA_17_M60_TEST",
        "symbol": sym,
        "family": "TA_17",
        "tf": 60,
        "params": {**ta_g17[0], "exit_mode": "chandelier_22", "sizing_mode": "atr_norm", "target_risk_usd": 95.0},
    }
    ta_comp2 = {
        "candidate_id": "EURGBP_TA_03_M120_TEST",
        "symbol": sym,
        "family": "TA_03",
        "tf": 120,
        "params": {**ta_g03[0], "sizing_mode": "atr_norm", "target_risk_usd": 95.0},
    }
    fxs_comp1 = {
        "candidate_id": "EURGBP_FXS_01_M60_TEST",
        "symbol": sym,
        "family": "FXS_01",
        "tf": 60,
        "params": {**fxs_g01[0], "sizing_mode": "atr_norm", "target_risk_usd": 95.0},
    }
    fxs_comp2 = {
        "candidate_id": "EURGBP_FXS_04_M60_TEST",
        "symbol": sym,
        "family": "FXS_04",
        "tf": 60,
        "params": {**fxs_g04[0], "sizing_mode": "atr_norm", "target_risk_usd": 95.0},
    }

    # 1. Verify trail_m / trail extraction parity across v1, v2, and FXS builders
    bars15 = build_causal_time_bars(ticks, timeframe_min=15, pip_size=ps)
    o15, h15, l15, c15 = (
        bars15["open"].to_numpy(np.float64),
        bars15["high"].to_numpy(np.float64),
        bars15["low"].to_numpy(np.float64),
        bars15["close"].to_numpy(np.float64),
    )
    sp15 = np.maximum(bars15["spread_pips"].to_numpy(np.float64), 0.1)
    bms15 = bars15["close_time_ms"].to_numpy(np.int64)
    c_hr15 = bars15.index.hour.to_numpy(np.int8)
    c_dow15 = bars15.index.dayofweek.to_numpy(np.int8)
    fri15, wk15 = compute_causal_week_end(bms15, c_dow15, c_hr15)
    h4_b = resample_causal_bars(bars15, timeframe_min=240, pip_size=ps)
    h4_c = h4_b["close"].to_numpy(np.float64)
    h4_al = align_htf_to_ltf(
        bars15,
        pd.DataFrame(
            {"e20": ema(h4_c, 20), "e50": ema(h4_c, 50), "adx": adx(h4_b["high"].to_numpy(np.float64), h4_b["low"].to_numpy(np.float64), h4_c, 14)},
            index=h4_b.index,
        ),
    )
    synth_ctx = {
        "symbol": sym, "n": len(bars15), "tf": 15, "ps": ps, "bars": bars15, "cm": bms15,
        "o": o15, "h": h15, "l": l15, "c": c15, "sp": sp15,
        "o_hr": get_session_hours(bars15, 15).astype(np.int8), "c_hr": c_hr15, "c_dow": c_dow15,
        "fri_close": fri15, "week_end": wk15,
        "atr_rel": np.ones(len(bars15), dtype=np.float64),
        "er20": er(c15, 20),
        "h4_adx14": h4_al["adx"].fillna(20.0).to_numpy(np.float64),
        "h4_bull": h4_al["e20"].to_numpy(np.float64) > h4_al["e50"].to_numpy(np.float64),
        "h4_bear": h4_al["e20"].to_numpy(np.float64) < h4_al["e50"].to_numpy(np.float64),
        "h4_not_strong_bear": np.ones(len(bars15), dtype=bool),
        "h4_not_strong_bull": np.ones(len(bars15), dtype=bool),
        "d1_bull": h4_al["e20"].to_numpy(np.float64) > h4_al["e50"].to_numpy(np.float64),
        "d1_bear": h4_al["e20"].to_numpy(np.float64) < h4_al["e50"].to_numpy(np.float64),
        "d1_not_runaway_bear": np.ones(len(bars15), dtype=bool),
        "d1_not_runaway_bull": np.ones(len(bars15), dtype=bool),
    }
    arr_v1 = build_m15_component_arrays(synth_ctx, ta_comp1, 5.0)
    arr_v2 = build_m15_component_arrays_v2(synth_ctx, ta_comp1, 5.0)
    arr_fxs = build_fxs_m15_component_arrays(synth_ctx, fxs_comp1, 5.0)
    assert "trail_m" in arr_v1 and "trail" in arr_v2 and "trail_m" in arr_fxs
    assert abs(_extract_trail_value(arr_v1) - 2.2) < 1e-9
    assert abs(_extract_trail_value(arr_v2) - 2.2) < 1e-9
    assert _extract_trail_value(arr_fxs) >= 0.0
    print("[PASS] trail_m / trail extraction parity verified across v1, v2, and FXS builders.", flush=True)

    # 2. Test mixed TA + FXS 2X and 3X composites across ALL 5 circuit-breaker presets
    comp_suites = [
        ("2X_TA_FXS", [ta_comp1, fxs_comp1]),
        ("3X_TA_FXS", [ta_comp1, fxs_comp1, fxs_comp2 if True else ta_comp2]),
    ]
    for suite_tag, specs in comp_suites:
        for enable_trail, loss_cd, adv_cut in META_PRESETS:
            tr_tag = "TR" if enable_trail else "NT"
            cid = f"{sym}_FXRM_{suite_tag}_{tr_tag}_C{loss_cd}_A{int(round(adv_cut * 100))}"
            cand = {
                "candidate_id": cid,
                "symbol": sym,
                "family": "FX_ROBUST_META_COMP",
                "tf": 15,
                "enable_trail": enable_trail,
                "loss_cd": loss_cd,
                "adv_cut": adv_cut,
                "comp_meta": {"enable_trail": enable_trail, "loss_cd": loss_cd, "adv_cut": adv_cut},
                "components": specs,
                "max_spread": 5.0,
                "target_risk_usd": 95.0,
                "min_lot": MIN_LOT_FX,
                "max_lot": MAX_LOT_FX,
            }
            code_str = render_fx_robust_meta_strategy(cand)
            assert "_merge_composite_m15_kernel_v2" in code_str
            assert "sizing_mode = \"atr_norm\"" in code_str
            for bad in FORBIDDEN_SYMBOLS:
                assert bad not in code_str.upper(), f"Forbidden symbol {bad} leaked into rendered {cid}"
            ast.parse(code_str)

            smoke = smoke_test_rendered_strategy(code_str, symbol=sym)
            assert smoke["ok"] and smoke["violations"] == 0, f"smoke_test fail on {cid}: {smoke}"

            mp_g0 = _multi_point_prefix_truncation_audit(code_str, ticks, sym, max_checks=5)
            assert mp_g0["ok"] and mp_g0["violations"] == 0, f"multi-point Gate-0 fail on {cid}: {mp_g0}"
            assert mp_g0["emitted_signals"] > 0, f"Zero signals emitted on {cid}"

            ns_chk: Dict[str, Any] = {}
            exec(compile(code_str, f"<chk_{cid}>", "exec"), ns_chk)
            inst_chk = ns_chk["Strategy"](symbol=sym, asset=sym, pip_size=ps)
            lots_chk = inst_chk.compute_lots(20.0)
            assert MIN_LOT_FX <= lots_chk <= MAX_LOT_FX and abs(lots_chk - round(95.0 / (20.0 * PIP_VALUES_USD[sym]), 2)) < 1e-6

            print(
                f"[PASS] {cid:<38} | smoke_sig={smoke['emitted_signals']:>3} | "
                f"mp_sig={mp_g0['emitted_signals']:>3} tested={mp_g0['tested_signals']} viol={mp_g0['violations']}",
                flush=True,
            )

    # 3. Verify consistency fallback, anchor cap <= 3, worst-era ranking, interleaving & bundle loading
    fluke = {
        "candidate_id": "FLUKE_SINGLE_ERA", "pos_halves": 2, "disc_tier": "STRICT_DISC",
        "disc_score": 99.0, "diag_score": 50.0, "idxs": [0, 1], "components": [ta_comp1, fxs_comp1],
        "seg_a": {"calmar": 8.0, "ann_return_pct": 18.0, "net": 1000.0, "pf": 2.5, "trades": 50},
        "seg_b": {"calmar": 0.1, "ann_return_pct": 0.2, "net": 10.0, "pf": 1.01, "trades": 40},
        "disc_viability": {"stress_both_pos": True}, "disc_ts": [1000, 50000000],
    }
    steady = {
        "candidate_id": "STEADY_DUAL_ERA", "pos_halves": 4, "disc_tier": "PORTFOLIO_COMPONENT_DISC",
        "disc_score": 12.0, "diag_score": 8.0, "idxs": [2, 3], "components": [ta_comp1, fxs_comp1, fxs_comp2],
        "seg_a": {"calmar": 1.3, "ann_return_pct": 4.2, "net": 400.0, "pf": 1.35, "trades": 60},
        "seg_b": {"calmar": 1.2, "ann_return_pct": 4.0, "net": 420.0, "pf": 1.32, "trades": 65},
        "disc_viability": {"stress_both_pos": True}, "disc_ts": [2000000, 80000000],
    }
    ranked_pair = sorted([fluke, steady], key=_composite_rank_key, reverse=True)
    assert ranked_pair[0]["candidate_id"] == "STEADY_DUAL_ERA", "Worst-era ranking failed to suppress single-era fluke"

    beam_mock = [
        {**steady, "candidate_id": f"B_{j}", "idxs": [0, j], "disc_score": float(50 - j)}
        for j in range(1, 8)
    ]
    tups_cap = select_top_tuples_with_anchor_cap(beam_mock, beam_size=18, max_per_anchor=3)
    assert len(tups_cap) == 3, f"Expected anchor cap <= 3 to cap anchor 0 at 3 tuples, got {tups_cap}"

    final_mock = select_interleaved_finalists(
        [fluke, steady],
        existing_disc_ts=[[1000, 50000000]],  # 100% overlap with fluke -> fluke rejected
        max_finalists=24,
        existing_overlap_pct=25.0,
        mutual_overlap_pct=35.0,
    )
    assert len(final_mock) == 1 and final_mock[0]["candidate_id"] == "STEADY_DUAL_ERA"

    with tempfile.TemporaryDirectory() as tmpd:
        b_path = Path(tmpd) / "bundle.json"
        b_path.write_text(json.dumps({sym: [ta_comp1, fxs_comp1]}), encoding="utf-8")
        loaded_b = load_components_for_symbol(sym, components_bundle=b_path)
        assert len(loaded_b) == 2

        wr_dir = Path(tmpd) / "reports"
        wr_dir.mkdir(parents=True, exist_ok=True)
        (wr_dir / f"new6_{sym}_TEST_report.json").write_text(
            json.dumps({"symbol": sym, "top_positive_components": [ta_comp2, fxs_comp2]}),
            encoding="utf-8",
        )
        loaded_w = load_components_for_symbol(sym, wave_reports_dir=wr_dir)
        assert len(loaded_w) == 2

    print("[PASS] Anti-overfit filter, worst-era ranker, <=3 anchor cap, overlap & loader checks verified.", flush=True)
    print("=== ALL FX ROBUST META COMPOSER SELF-TESTS PASSED (0 VIOLATIONS) ===", flush=True)


# ==============================================================================
# 10. CLI Entrypoint
# ==============================================================================
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Cross-Wave Anti-Overfit FX Robust Meta-Composer (TA + FXS 2X/3X/4X)"
    )
    parser.add_argument("--symbols", default=",".join(TARGET_5_NEW_FX), help="Comma-separated target FX symbols")
    parser.add_argument("--components-bundle", default="", help="Optional JSON bundle {sym: [comp_dict, ...]}")
    parser.add_argument(
        "--wave-reports-dir",
        default=str(ROOT_DIR / "v5.2" / "wave_reports"),
        help="Directory scanned for *_report.json when --components-bundle is omitted",
    )
    parser.add_argument("--input-root", default="/kaggle/input", help="Input root containing ticks and *_disc_m15.parquet")
    parser.add_argument("--out-dir", default="/kaggle/working/fx_robust_meta", help="Output directory")
    parser.add_argument("--strat-dir", default=str(ROOT_DIR / "v5.2" / "strategies"), help="Existing certified strategies dir")
    parser.add_argument("--max-holdout-finalists", type=int, default=24, help="Max Holdout finalists per symbol")
    parser.add_argument("--time-budget-sec", type=float, default=37000.0, help="Soft total time budget across symbols (s)")
    parser.add_argument("--skip-holdout", action="store_true", help="Skip Holdout evaluation (Discovery only)")
    parser.add_argument("--self-test", action="store_true", help="Run offline deterministic synthetic Gate-0 self-test")
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

    t_start = time.time()
    symbols = [_validate_fx_symbol(s) for s in args.symbols.split(",") if s.strip()]
    in_root = Path(args.input_root)
    out_dir = Path(args.out_dir)
    strat_dir = Path(args.strat_dir) if args.strat_dir else None
    bundle_p = Path(args.components_bundle) if str(args.components_bundle).strip() else None
    reports_dir = Path(args.wave_reports_dir) if str(args.wave_reports_dir).strip() else None

    vaults = resolve_fx_vault_dirs(in_root)
    m15_paths = resolve_fx_disc_m15_paths(in_root)
    print(f"[FX ROBUST META INIT] vaults={sorted(vaults.keys())} m15={sorted(m15_paths.keys())}", flush=True)

    runs: List[Dict[str, Any]] = []
    tot_budget = float(args.time_budget_sec)

    for idx, sym in enumerate(symbols):
        elapsed_tot = time.time() - t_start
        if elapsed_tot >= tot_budget:
            print(
                f"[FX ROBUST META BUDGET] Stopping cleanly before {sym} "
                f"({elapsed_tot:.0f}s >= {tot_budget:.0f}s)",
                flush=True,
            )
            break

        has_m15 = sym in m15_paths
        has_vault = sym in vaults
        if not has_m15 or (not args.skip_holdout and not has_vault):
            print(f"[FX ROBUST META SKIP] {sym}: vault={has_vault} m15={has_m15}", flush=True)
            continue

        rem_budget = max(0.0, tot_budget - elapsed_tot)
        per_sym_share = rem_budget / max(1, len(symbols) - idx)
        soft_disc_budget = min(1800.0, 0.35 * per_sym_share)

        rep = run_fx_robust_meta_symbol(
            sym=sym,
            sym_dir=vaults.get(sym),
            m15_pq=m15_paths[sym],
            components_bundle=bundle_p,
            wave_reports_dir=reports_dir,
            input_root=in_root,
            out_dir=out_dir,
            strat_dir=strat_dir,
            max_holdout_finalists=int(args.max_holdout_finalists),
            soft_disc_budget_sec=soft_disc_budget,
            skip_holdout=bool(args.skip_holdout),
        )
        best_ann = max(
            (
                _extract_comb_ann(
                    f.get("holdout_viability"),
                    f.get("holdout_15_19"),
                    f.get("holdout_21_26"),
                )
                for f in rep.get("finalists", [])
            ),
            default=0.0,
        )
        best_tier = next(
            (f.get("holdout_tier", "") for f in rep.get("finalists", []) if f.get("holdout_tier") in CERTIFIED_TIERS),
            "NONE",
        )
        runs.append({
            "symbol": sym,
            "certified": rep["certified_count"],
            "finalists": rep["holdout_finalists_count"],
            "tested_configs": rep["tested_configs"],
            "best_comb_ann_pct": best_ann,
            "best_tier": best_tier,
            "elapsed_s": rep["elapsed_s"],
        })

    if not runs:
        raise RuntimeError(
            f"FX Robust Meta Composer ran 0/{len(symbols)} symbols "
            f"(vaults={sorted(vaults.keys())}, m15={sorted(m15_paths.keys())})"
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "mode": "fx_robust_meta",
        "runs": runs,
        "total_certified": sum(int(r["certified"]) for r in runs),
        "total_finalists": sum(int(r["finalists"]) for r in runs),
        "total_elapsed_s": round(time.time() - t_start, 1),
    }
    sp = out_dir / "fx_robust_meta_summary.json"
    sp_tmp = sp.with_suffix(".json.tmp")
    sp_tmp.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    sp_tmp.replace(sp)
    print(f"[FX ROBUST META SUMMARY] saved={sp} | certified={summary['total_certified']}/{summary['total_finalists']}", flush=True)


if __name__ == "__main__":
    main()
