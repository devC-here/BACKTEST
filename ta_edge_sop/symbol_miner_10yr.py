#!/usr/bin/env python3
"""
Symbol-by-Symbol 10-Year Tri-Accelerator (CPU+GPU+TPU) Miner & Holdout Certifier
(`ta_edge_sop/symbol_miner_10yr.py`)
================================================================================
Stage 1: 4-Segment Discontinuous Discovery (`15-19 W1..80`, `15-19 W181..261`,
         `21-26 W1..100`, `21-26 W201..300`) across M10..H4.
         Uses PyTorch CUDA / JAX TPU batched tensor pre-screening on dense grids
         (>200 configs/TF) before exact Numba Bid/Ask simulation.
Stage 2: Gate-0 Truncation Causality Smoke Test (0 violations required).
Stage 3: Blind Discontinuous Dual-Era Raw-Tick Holdout (`15-19 W81..180` &
         `21-26 W101..200`) at 1.0x baseline and 1.30x spread + 0.35p slip stress.
"""
from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import json
import multiprocessing as mp
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ta_edge_sop.intraday_families_10yr import (  # noqa: E402
    FAMILY_NAMES,
    build_family_grid,
    build_m15_component_arrays,
    build_m15_component_arrays_v2,
    compute_composite_m15_signals,
    compute_composite_m15_signals_v2,
    compute_family_raw_entries,
    compute_family_signals,
    precompute_family_indicators,
    render_composite_strategy,
    render_composite_strategy_v2,
    render_standalone_strategy,
)
from ta_edge_sop.lib.execution import (  # noqa: E402
    MODULAR_SWARM_PREFIXES,
    MR_EXIT_PREFIXES,
    SWING_EXIT_PREFIXES,
)
from ta_edge_sop.ta_core import (  # noqa: E402
    CERTIFIED_TIERS,
    DEFAULT_SPREAD_LIMITS,
    MACRO_13_SYMBOLS,
    _get_symbol_exec_params,
    _parse_split_era_items,
    compute_account_metrics,
    ensure_disc_m5_cache,
    evaluate_ta_candidate,
    grade_dual_era_viability,
    load_symbol_tf_segments,
    resolve_symbol_vault_dir,
    smoke_test_rendered_strategy,
)
from tick_engine.core.config import PIP_SIZES, PIP_VALUES_USD, get_friction_pips  # noqa: E402
from tick_engine.core.dataloader import load_ticks  # noqa: E402
from tick_engine.core.engine import TICK_DTYPE, run_matching_loop  # noqa: E402

WARMUP_PREV_WEEKS = 4
STOCK_SYMBOLS = frozenset({"AAPL", "MSFT", "NVDA", "TSLA"})
STOCK_WARMUP_PREV_WEEKS = 10


def _ensure_symbol_specs(sym: str) -> None:
    if str(sym).strip().upper() in MACRO_13_SYMBOLS:
        from ta_edge_sop.four_frontiers.dukascopy_macro_miner import register_macro_miner_specs
        register_macro_miner_specs()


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


def _tensor_prescreen_indices(
    family: str,
    segments: List[Dict[str, Any]],
    inds: List[Dict[str, Any]],
    grid: List[Dict[str, Any]],
    max_sp: float,
    symbol: str,
    accel_type: str,
    top_k: int = 180,
) -> List[int]:
    """
    Fast batched tensor pre-screener for dense grids (>200 configs/TF).
    Deduplicates by entry_keys first (eliminating exit-duplicate starvation),
    scores unique entry_keys across multi-horizon (2, 4, 8, 14) net-of-cost
    t-statistics in both Discovery eras on GPU (PyTorch CUDA) / TPU (JAX) / CPU,
    then picks top 45 unique entry_keys x up to 4 diverse exit/bracket configs.
    """
    if len(grid) <= top_k:
        return list(range(len(grid)))

    _ensure_symbol_specs(symbol)
    sym_u = str(symbol).strip().upper()
    is_macro = sym_u in MACRO_13_SYMBOLS
    ps = float(PIP_SIZES[sym_u])
    comm_p, slip_p, _, _, _ = _get_symbol_exec_params(sym_u)
    cost_pips = comm_p + 2.0 * slip_p + 0.8

    raw_cache: Dict[str, Tuple[List[np.ndarray], int]] = {}
    key_to_gis: Dict[str, List[int]] = {}
    for gi, p in enumerate(grid):
        ek = json.dumps({k: v for k, v in p.items() if k not in ("exit_mode", "sl_m", "tp_m", "max_hold")}, sort_keys=True)
        key_to_gis.setdefault(ek, []).append(gi)
        if ek not in raw_cache:
            arrs = []
            cnt_tot = 0
            for ind in inds:
                es, _, _, cnt = compute_family_raw_entries(family, ind, p, max_sp)
                arrs.append(es)
                cnt_tot += cnt
            raw_cache[ek] = (arrs, cnt_tot)

    tot_bars = sum(int(ctx["n"]) for ctx in segments)
    if is_macro:
        min_ek_cnt = (40 if str(family).upper().startswith(MODULAR_SWARM_PREFIXES) else 65) if tot_bars >= 5000 else max(2, tot_bars // 150)
        valid_eks = [ek for ek, (_, cnt) in raw_cache.items() if cnt >= min_ek_cnt]
        if not valid_eks:
            valid_eks = [ek for ek, (_, cnt) in raw_cache.items() if cnt >= 1]
        min_t_era = 15.0 if tot_bars >= 5000 else 1.0
    else:
        min_ek_cnt = 40 if str(family).upper().startswith(MODULAR_SWARM_PREFIXES) else 75
        valid_eks = [ek for ek, (_, cnt) in raw_cache.items() if cnt >= min_ek_cnt]
        min_t_era = 15.0
    if not valid_eks:
        return []

    horizons = (2, 4, 8, 14)
    n_ek = len(valid_eks)
    n_h = len(horizons)
    sum_pnl = np.zeros((2, n_h, n_ek), dtype=np.float64)
    sum_sq = np.zeros((2, n_h, n_ek), dtype=np.float64)
    cnt_tr = np.zeros((2, n_h, n_ek), dtype=np.float64)

    for seg_i, ctx in enumerate(segments):
        era_idx = 0 if seg_i < 2 else 1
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
                mask = t_abs
                sum_pnl[era_idx, hi] += pnl.sum(dim=1).cpu().numpy().astype(np.float64)
                sum_sq[era_idx, hi] += ((pnl * pnl) * mask).sum(dim=1).cpu().numpy().astype(np.float64)
                cnt_tr[era_idx, hi] += mask.sum(dim=1).cpu().numpy().astype(np.float64)
        elif accel_type == "TPU":
            import jax.numpy as jnp
            j_mat = jnp.asarray(mat)
            j_abs = jnp.abs(j_mat)
            j_fwd = jnp.asarray(fwd_mat)
            for hi in range(n_h):
                pnl = (j_mat * j_fwd[hi][None, :]) - (j_abs * float(cost_pips))
                sum_pnl[era_idx, hi] += np.asarray(pnl.sum(axis=1), dtype=np.float64)
                sum_sq[era_idx, hi] += np.asarray(((pnl * pnl) * j_abs).sum(axis=1), dtype=np.float64)
                cnt_tr[era_idx, hi] += np.asarray(j_abs.sum(axis=1), dtype=np.float64)
        else:
            m_abs = np.abs(mat)
            c_seg = m_abs.sum(axis=1, dtype=np.float64)
            for hi in range(n_h):
                pnl = (mat * fwd_mat[hi][None, :]) - (m_abs * float(cost_pips))
                sum_pnl[era_idx, hi] += pnl.sum(axis=1, dtype=np.float64)
                sum_sq[era_idx, hi] += ((pnl * pnl) * m_abs).sum(axis=1, dtype=np.float64)
                cnt_tr[era_idx, hi] += c_seg

    def _era_t(era_i: int, hi: int, ki: int) -> float:
        n_t = cnt_tr[era_i, hi, ki]
        if n_t < min_t_era:
            return -9.0
        mu = sum_pnl[era_i, hi, ki] / n_t
        var = max((sum_sq[era_i, hi, ki] / n_t) - (mu * mu), 1e-6)
        return float((mu / np.sqrt(var)) * np.sqrt(n_t))

    scored_eks: List[Tuple[float, float, int]] = []
    for ki in range(n_ek):
        best_min_t = -99.0
        best_sum_t = -99.0
        for hi in range(n_h):
            t15 = _era_t(0, hi, ki)
            t21 = _era_t(1, hi, ki)
            mt = min(t15, t21)
            st = t15 + t21
            if (mt, st) > (best_min_t, best_sum_t):
                best_min_t, best_sum_t = mt, st
        scored_eks.append((best_min_t, best_sum_t, ki))

    scored_eks.sort(reverse=True)
    max_ek = min(45, len(scored_eks))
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


def _sym_overlap_pct(ts_a: List[int], ts_b: List[int], tol_ms: int = 15 * 60_000) -> float:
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
    return round(100.0 * float(matched) / float(len(small)), 1)


def _select_fair_finalists(
    sym: str,
    disc_survivors: List[Dict[str, Any]],
    existing_disc_ts: List[List[int]],
    max_holdout_finalists: int,
    per_fam_cap: int = 3,
) -> List[Dict[str, Any]]:
    """
    Two-pass per-family finalist selector.
    Pass 1 caps each family at `per_fam_cap` candidates (with 42% existing-fleet
    and 35% sibling Discovery overlap checks plus Gate-0 smoke) so slower M180/M240
    families are not starved; Pass 2 fills remaining slots without a family cap.
    """
    if max_holdout_finalists <= 0 or not disc_survivors:
        return []
    finalists: List[Dict[str, Any]] = []
    per_fam_counts: Dict[str, int] = {}
    picked_idxs: set = set()
    rejected_idxs: set = set()

    for enforce_fam_cap in (True, False):
        if len(finalists) >= max_holdout_finalists:
            break
        for idx, cand in enumerate(disc_survivors):
            if idx in picked_idxs or idx in rejected_idxs:
                continue
            fam_key = str(cand.get("family", "")).upper()
            if enforce_fam_cap and per_fam_counts.get(fam_key, 0) >= per_fam_cap:
                continue
            if any(_sym_overlap_pct(cand["disc_ts"], ex_ts) >= 42.0 for ex_ts in existing_disc_ts):
                rejected_idxs.add(idx)
                continue
            if any(_sym_overlap_pct(cand["disc_ts"], sel["disc_ts"]) >= 35.0 for sel in finalists):
                rejected_idxs.add(idx)
                continue
            code_str = render_standalone_strategy(cand)
            smoke = smoke_test_rendered_strategy(code_str, symbol=sym)
            if not smoke["ok"]:
                print(f"  [GATE-0 FAIL] {cand['candidate_id']} smoke={smoke}", flush=True)
                rejected_idxs.add(idx)
                continue
            cand["code_str"] = code_str
            cand["smoke"] = smoke
            finalists.append(cand)
            picked_idxs.add(idx)
            per_fam_counts[fam_key] = per_fam_counts.get(fam_key, 0) + 1
            if len(finalists) >= max_holdout_finalists:
                break
    return finalists


def _load_v5_existing_disc_ts(
    sym: str,
    tf_seg_cache: Optional[Dict[int, List[Dict[str, Any]]]] = None,
) -> List[List[int]]:
    """Evaluates existing v5.0/<SYM>/*.py strategies strictly on Discovery bars to get disc_ts (zero Holdout access)."""
    _ensure_symbol_specs(sym)
    sym_u = sym.upper()
    sdir = (
        ROOT_DIR / "v5.0" / "macro_strategies" / sym_u
        if sym_u in MACRO_13_SYMBOLS
        else ROOT_DIR / "v5.0" / "strategies" / sym_u
    )
    if not sdir.exists():
        return []
    out_ts: List[List[int]] = []
    seg_cache = tf_seg_cache if tf_seg_cache is not None else {}
    max_sp = float(DEFAULT_SPREAD_LIMITS.get(sym_u, 2.5))
    ind_cache: Dict[Tuple[str, int], List[Dict[str, Any]]] = {}
    for sp_file in sorted(sdir.glob("*.py")):
        try:
            ns: Dict[str, Any] = {"__name__": f"v5_disc_{sp_file.stem}", "__file__": str(sp_file)}
            exec(compile(sp_file.read_text(encoding="utf-8"), str(sp_file), "exec"), ns)
            strat_cls = ns.get("Strategy")
            if strat_cls is None:
                continue
            t_risk = float(getattr(strat_cls, "target_risk_usd", 0.0))
            min_l = float(getattr(strat_cls, "min_lot", 0.04))
            max_l = float(getattr(strat_cls, "max_lot", 0.50))
            ms = float(getattr(strat_cls, "max_spread", max_sp))
            if "COMPONENTS" in ns:
                comps = list(ns["COMPONENTS"])
                if 15 not in seg_cache:
                    seg_cache[15] = load_symbol_tf_segments(sym_u, 15)
                m15_segs = seg_cache[15]
                if "COMP_META" in ns:
                    seg_sigs = [
                        compute_composite_m15_signals_v2(ctx, comps, ms, comp_meta=dict(ns["COMP_META"]))
                        for ctx in m15_segs
                    ]
                else:
                    seg_sigs = [
                        compute_composite_m15_signals(ctx, comps, ms)
                        for ctx in m15_segs
                    ]
                ev = evaluate_ta_candidate(m15_segs, seg_sigs, max_spread=ms, target_risk_usd=t_risk, min_lot=min_l, max_lot=max_l)
                if ev.get("trade_ts"):
                    out_ts.append(ev["trade_ts"])
            elif "FAMILY" in ns and "PARAMS" in ns:
                fam = str(ns["FAMILY"]).upper()
                tf_min = int(getattr(strat_cls, "tf_min", 60))
                params = dict(ns["PARAMS"])
                if tf_min < 15:
                    ensure_disc_m5_cache(sym_u, workers=1)
                if tf_min not in seg_cache:
                    seg_cache[tf_min] = load_symbol_tf_segments(sym_u, tf_min)
                segs = seg_cache[tf_min]
                if (fam, tf_min) not in ind_cache:
                    ind_cache[(fam, tf_min)] = [precompute_family_indicators(fam, ctx) for ctx in segs]
                roll_flat = int(params["roll_flat"]) if "roll_flat" in params else (1 if tf_min <= 30 else 0)
                seg_sigs = []
                for ind in ind_cache[(fam, tf_min)]:
                    s_a, sl_a, tp_a, _ = compute_family_signals(fam, ind, params, ms)
                    seg_sigs.append((s_a, sl_a, tp_a))
                ev = evaluate_ta_candidate(segs, seg_sigs, max_spread=ms, rollover_flat=roll_flat, target_risk_usd=t_risk, min_lot=min_l, max_lot=max_l)
                if ev.get("trade_ts"):
                    out_ts.append(ev["trade_ts"])
        except Exception as exc:
            print(f"  [V5 DISC OVERLAP SKIP] {sp_file.name}: {exc}", flush=True)
    return out_ts


def _find_week_file(era_dir: Path, week_num: int) -> Optional[Path]:
    for pat in (f"week_{week_num:03d}.parquet", f"week_{week_num:02d}.parquet", f"week_{week_num}.parquet"):
        p = era_dir / pat
        if p.exists():
            return p
    return None


def _load_chunk_with_warmup(era_dir: Path, chunk_weeks: List[int], warmup_weeks: int = WARMUP_PREV_WEEKS) -> Tuple[np.ndarray, int]:
    if not chunk_weeks:
        return np.empty(0, dtype=TICK_DTYPE), 0
    first_w = int(chunk_weeks[0])
    parts = []
    warmup_cnt = 0
    for w in range(max(1, first_w - int(warmup_weeks)), first_w):
        wp = _find_week_file(era_dir, w)
        if wp is not None:
            arr = load_ticks(wp)
            if len(arr) > 0:
                parts.append(arr)
                warmup_cnt += len(arr)
    target_cnt = 0
    for w in chunk_weeks:
        tp = _find_week_file(era_dir, int(w))
        if tp is not None:
            arr = load_ticks(tp)
            if len(arr) > 0:
                parts.append(arr)
                target_cnt += len(arr)
    if target_cnt == 0 or not parts:
        return np.empty(0, dtype=TICK_DTYPE), 0
    if len(parts) == 1:
        return parts[0], warmup_cnt
    return np.concatenate(parts), warmup_cnt


def _widen_spread(ticks: np.ndarray, mult: float) -> np.ndarray:
    out = ticks.copy()
    mid = 0.5 * (ticks["bid"] + ticks["ask"])
    half_sp = 0.5 * (ticks["ask"] - ticks["bid"]) * float(mult)
    out["bid"] = mid - half_sp
    out["ask"] = mid + half_sp
    return out


def _eval_holdout_chunk_task(args: Tuple[str, List[int], str, float, float, float, List[Tuple[str, str]]]) -> Dict[str, Any]:
    era_dir_str, chunk_weeks, symbol, pip_size, comm_pips, slip_pips, strat_codes = args
    is_macro = symbol.upper() in MACRO_13_SYMBOLS
    if is_macro:
        _ensure_symbol_specs(symbol)
    _, _, stress_slip, def_min_lot, def_max_lot = _get_symbol_exec_params(symbol)
    effective_stress_slip = stress_slip if is_macro else 0.35

    era_dir = Path(era_dir_str)
    warmup_w = STOCK_WARMUP_PREV_WEEKS if symbol.upper() in STOCK_SYMBOLS else WARMUP_PREV_WEEKS
    ticks, w_cnt = _load_chunk_with_warmup(era_dir, chunk_weeks, warmup_weeks=warmup_w)
    if len(ticks) <= 500 or len(ticks) <= w_cnt:
        return {"chunk": chunk_weeks[0], "results": {}}
    ticks_st = _widen_spread(ticks, 1.30)
    min_entry_ts = int(ticks["timestamp"][w_cnt]) if 0 < w_cnt < len(ticks) else 0

    chunk_res: Dict[str, Any] = {}
    for cid, code_str in strat_codes:
        ns: Dict[str, Any] = {"__name__": f"holdout_{cid}", "__file__": str(ROOT_DIR / "v5.0" / f"{cid}.py")}
        exec(compile(code_str, f"<{cid}>", "exec"), ns)
        inst = ns["Strategy"](symbol=symbol, asset=symbol, pip_size=pip_size)
        t_risk = float(getattr(inst, "target_risk_usd", 0.0))
        min_lot = float(getattr(inst, "min_lot", def_min_lot))
        max_lot = float(getattr(inst, "max_lot", def_max_lot))

        sigs, sl_a, tp_a = inst.generate_signals(ticks)
        if np.any(sigs != 0):
            tr = run_matching_loop(
                ticks=ticks, signals=sigs, pip_size=pip_size, sl_pips=sl_a, tp_pips=tp_a,
                use_slippage=True, close_at_end=True, commission_pips=comm_pips,
                entry_slippage_pips=slip_pips, min_entry_timestamp=min_entry_ts,
                enforce_subsequent_tick=True,
            )
            p_base = tr["pips"].astype(np.float64).tolist() if len(tr) > 0 else []
            ts_base = tr["entry_time"].astype(np.int64).tolist() if len(tr) > 0 else []
            ex_base = tr["exit_time"].astype(np.int64).tolist() if len(tr) > 0 else []
            if len(tr) > 0:
                sig_mask = (sigs == 1) | (sigs == -1)
                sl_by_ts = dict(zip(ticks["timestamp"][sig_mask].tolist(), sl_a[sig_mask].tolist()))
                sl_base = [float(sl_by_ts.get(int(st), 30.0)) for st in tr["signal_time"]]
            else:
                sl_base = []
        else:
            p_base, ts_base, ex_base, sl_base = [], [], [], []

        if is_macro:
            orig_ms = float(getattr(inst, "max_spread", DEFAULT_SPREAD_LIMITS.get(symbol.upper(), 10.0)))
            inst.max_spread = orig_ms * 1.35
            try:
                sigs_st, sl_st, tp_st = inst.generate_signals(ticks_st)
            finally:
                inst.max_spread = orig_ms
        else:
            sigs_st, sl_st, tp_st = inst.generate_signals(ticks_st)
        if np.any(sigs_st != 0):
            tr_st = run_matching_loop(
                ticks=ticks_st, signals=sigs_st, pip_size=pip_size, sl_pips=sl_st, tp_pips=tp_st,
                use_slippage=True, close_at_end=True, commission_pips=comm_pips,
                entry_slippage_pips=effective_stress_slip, min_entry_timestamp=min_entry_ts,
                enforce_subsequent_tick=True,
            )
            p_st = tr_st["pips"].astype(np.float64).tolist() if len(tr_st) > 0 else []
            ex_st = tr_st["exit_time"].astype(np.int64).tolist() if len(tr_st) > 0 else []
            if len(tr_st) > 0:
                sig_mask_st = (sigs_st == 1) | (sigs_st == -1)
                sl_by_ts_st = dict(zip(ticks_st["timestamp"][sig_mask_st].tolist(), sl_st[sig_mask_st].tolist()))
                sl_st_list = [float(sl_by_ts_st.get(int(st), 30.0)) for st in tr_st["signal_time"]]
            else:
                sl_st_list = []
        else:
            p_st, ex_st, sl_st_list = [], [], []

        chunk_res[cid] = {
            "p_base": p_base, "ts_base": ts_base, "ex_base": ex_base,
            "p_st": p_st, "ex_st": ex_st,
            "sl_base": sl_base, "sl_st": sl_st_list,
            "t_risk": t_risk, "min_lot": min_lot, "max_lot": max_lot,
        }
    return {"chunk": chunk_weeks[0], "results": chunk_res}


def _evaluate_finalists_raw_holdout(
    symbol: str,
    finalists: List[Dict[str, Any]],
    workers: int = 4,
) -> Dict[str, Dict[str, Any]]:
    eval_items: List[Dict[str, Any]] = list(finalists)
    mf_path = ROOT_DIR / "deployable_10yr_fleet" / "FLEET_MANIFEST.json"
    if mf_path.exists():
        try:
            mf = json.loads(mf_path.read_text(encoding="utf-8"))
            for s in mf.get("strategies", []):
                if s.get("symbol", "").upper() == symbol.upper() and "holdout_15_19_tr" not in s:
                    sp = ROOT_DIR / str(s.get("file", ""))
                    if sp.exists():
                        eval_items.append({
                            "candidate_id": s["strategy_id"],
                            "code_str": sp.read_text(encoding="utf-8"),
                            "_is_backfill": True,
                        })
        except Exception:
            pass
    if not eval_items:
        return {}
    _ensure_symbol_specs(symbol)
    sym_u = symbol.upper()
    is_macro = sym_u in MACRO_13_SYMBOLS
    sym_dir = resolve_symbol_vault_dir(sym_u)
    if sym_dir is None:
        raise FileNotFoundError(f"Cannot locate raw 10yr ticks for {symbol}")
    ps = float(PIP_SIZES[sym_u])
    pip_val = float(PIP_VALUES_USD.get(sym_u, 10.0))
    comm_p, slip_p, _, def_min_lot, def_max_lot = _get_symbol_exec_params(sym_u)
    strat_codes = [(f["candidate_id"], f["code_str"]) for f in eval_items]
    n_workers = min(max(1, int(workers)), os.cpu_count() or 4, 16)

    era_names: Optional[List[str]] = None
    if is_macro:
        split_file = sym_dir / "split_10yr_100_100.json"
        if split_file.is_file():
            era_items = _parse_split_era_items(split_file)
            if len(era_items) != 2:
                raise ValueError(f"Expected 2 eras in {split_file}, got {[k for k, _ in era_items]}")
            (era0_key, era0_d), (era1_key, era1_d) = era_items
            era_tuples = (
                ("holdout_15_19", era0_key, sorted(int(w) for w in era0_d["holdout_weeks"])),
                ("holdout_21_26", era1_key, sorted(int(w) for w in era1_d["holdout_weeks"])),
            )
            era_names = [era0_key, era1_key]
        else:
            from ta_edge_sop.four_frontiers.dukascopy_macro_miner import load_dual_era_split
            sp_info = load_dual_era_split(sym_u, sym_dir)
            e0, e1 = sp_info["eras"][0], sp_info["eras"][1]
            era_tuples = (
                ("holdout_15_19", e0["era_key"], sorted(int(w) for w in e0["holdout_weeks"])),
                ("holdout_21_26", e1["era_key"], sorted(int(w) for w in e1["holdout_weeks"])),
            )
            era_names = [e0["era_key"], e1["era_key"]]
    else:
        era_tuples = (
            ("holdout_15_19", "era_2015_2019", list(range(81, 181))),
            ("holdout_21_26", "era_2021_2026", list(range(101, 201))),
        )

    for era_key, era_sub, weeks in era_tuples:
        era_dir = sym_dir / era_sub
        chunks = [weeks[i : i + 10] for i in range(0, len(weeks), 10)]
        tasks = [(str(era_dir), ch, symbol, ps, comm_p, slip_p, strat_codes) for ch in chunks]
        agg: Dict[str, Dict[str, Any]] = {
            f["candidate_id"]: {"p_base": [], "ts_base": [], "ex_base": [], "p_st": [], "ex_st": [], "sl_base": [], "sl_st": [], "t_risk": 0.0, "min_lot": def_min_lot, "max_lot": def_max_lot}
            for f in eval_items
        }
        if n_workers <= 1:
            outs = [_eval_holdout_chunk_task(t) for t in tasks]
        else:
            with ProcessPoolExecutor(max_workers=n_workers, mp_context=mp.get_context("spawn")) as pool:
                outs = list(pool.map(_eval_holdout_chunk_task, tasks, chunksize=1))
        for out in outs:
            for cid, rec in out["results"].items():
                agg[cid]["p_base"].extend(rec["p_base"])
                agg[cid]["ts_base"].extend(rec["ts_base"])
                agg[cid]["ex_base"].extend(rec.get("ex_base", []))
                agg[cid]["p_st"].extend(rec["p_st"])
                agg[cid]["ex_st"].extend(rec.get("ex_st", []))
                agg[cid]["sl_base"].extend(rec.get("sl_base", []))
                agg[cid]["sl_st"].extend(rec.get("sl_st", []))
                if rec.get("t_risk", 0.0) > 0.0:
                    agg[cid]["t_risk"] = float(rec["t_risk"])
                    agg[cid]["min_lot"] = float(rec.get("min_lot", def_min_lot))
                    agg[cid]["max_lot"] = float(rec.get("max_lot", def_max_lot))

        yrs = len(weeks) / 52.0
        for f in eval_items:
            cid = f["candidate_id"]
            p_arr = np.asarray(agg[cid]["p_base"], dtype=np.float64)
            st_arr = np.asarray(agg[cid]["p_st"], dtype=np.float64)
            t_risk = float(agg[cid]["t_risk"])
            if t_risk > 0.0:
                sl_arr = np.asarray(agg[cid]["sl_base"], dtype=np.float64)
                sl_st_arr = np.asarray(agg[cid]["sl_st"], dtype=np.float64)
                min_l, max_l = float(agg[cid]["min_lot"]), float(agg[cid]["max_lot"])
                f[era_key] = compute_account_metrics(p_arr, symbol, years=yrs, entry_sl_pips=sl_arr, target_risk_usd=t_risk, min_lot=min_l, max_lot=max_l)
                f[f"{era_key}_stress"] = compute_account_metrics(st_arr, symbol, years=yrs, entry_sl_pips=sl_st_arr, target_risk_usd=t_risk, min_lot=min_l, max_lot=max_l)
                lots_b = np.round(np.clip(t_risk / (np.maximum(sl_arr, 5.0) * pip_val), min_l, max_l), 2) if len(p_arr) > 0 else np.empty(0, dtype=np.float64)
                lots_s = np.round(np.clip(t_risk / (np.maximum(sl_st_arr, 5.0) * pip_val), min_l, max_l), 2) if len(st_arr) > 0 else np.empty(0, dtype=np.float64)
                ret_pct = (p_arr * lots_b * pip_val) / 100.0 if len(p_arr) > 0 else np.empty(0, dtype=np.float64)
                st_ret_pct = (st_arr * lots_s * pip_val) / 100.0 if len(st_arr) > 0 else np.empty(0, dtype=np.float64)
            else:
                f[era_key] = compute_account_metrics(p_arr, symbol, years=yrs)
                f[f"{era_key}_stress"] = compute_account_metrics(st_arr, symbol, years=yrs)
                ret_pct = (p_arr * (pip_val * 0.20)) / 100.0 if len(p_arr) > 0 else np.empty(0, dtype=np.float64)
                st_ret_pct = (st_arr * (pip_val * 0.20)) / 100.0 if len(st_arr) > 0 else np.empty(0, dtype=np.float64)
            f[f"{era_key}_ts"] = sorted(int(x) for x in agg[cid]["ts_base"])
            f[f"{era_key}_tr"] = [[int(ts), round(float(r), 4)] for ts, r in sorted(zip(agg[cid]["ex_base"], ret_pct.tolist()))]
            f[f"{era_key}_stress_tr"] = [[int(ts), round(float(r), 4)] for ts, r in sorted(zip(agg[cid]["ex_st"], st_ret_pct.tolist()))]

    backfill_tr: Dict[str, Dict[str, Any]] = {}
    for item in eval_items:
        if item.get("_is_backfill"):
            backfill_tr[item["candidate_id"]] = {
                "holdout_15_19_tr": item.get("holdout_15_19_tr", []),
                "holdout_21_26_tr": item.get("holdout_21_26_tr", []),
                "holdout_15_19_stress_tr": item.get("holdout_15_19_stress_tr", []),
                "holdout_21_26_stress_tr": item.get("holdout_21_26_stress_tr", []),
            }

    for f in finalists:
        if era_names is not None:
            f["era_names"] = list(era_names)
        h_tier, h_viab = grade_dual_era_viability(
            f["holdout_15_19"], f["holdout_21_26"],
            f["holdout_15_19_stress"], f["holdout_21_26_stress"],
            stage="HOLDOUT",
        )
        f["holdout_tier"] = h_tier
        f["holdout_viability"] = h_viab
    return backfill_tr


def _run_compose_mode(
    sym: str,
    components_file: str,
    max_holdout_finalists: int,
    n_workers: int,
    out_dir_str: str,
    t0: float,
    accel_type: str,
    accel_name: str,
    target_risk_usd: float = 0.0,
    report_key: str = "c01",
    exclude_comp_keys_file: str = "",
) -> None:
    _ensure_symbol_specs(sym)
    is_macro = sym.upper() in MACRO_13_SYMBOLS
    _, _, _, def_min_lot, def_max_lot = _get_symbol_exec_params(sym)
    excluded_keys: set = set()
    if exclude_comp_keys_file and Path(exclude_comp_keys_file).exists():
        excluded_keys = set(str(k) for k in json.loads(Path(exclude_comp_keys_file).read_text(encoding="utf-8")))

    raw_comps = json.loads(Path(components_file).read_text(encoding="utf-8"))
    raw_comps = [c for c in raw_comps if c.get("family") in FAMILY_NAMES]
    if target_risk_usd > 0.0:
        for c in raw_comps:
            p_upd = dict(c.get("params", {}))
            p_upd["sizing_mode"] = "atr_norm"
            p_upd["target_risk_usd"] = float(target_risk_usd)
            c["params"] = p_upd
    raw_comps.sort(
        key=lambda x: (
            2 if x.get("disc_tier") in ("STRICT_DISC", "HIGH_FREQ_DISC") else (1 if x.get("disc_tier", "REJECTED") != "REJECTED" else 0),
            float(x.get("diag_score", 0.0)),
        ),
        reverse=True,
    )

    # Deduplicate up to 56 orthogonal components (< 25% Discovery overlap), prioritizing up to 20 new-family survivors, then rotate per pool
    _is_new_fam = lambda c: str(c.get("family", "")).upper().startswith(MODULAR_SWARM_PREFIXES)
    dedup_all: List[Dict[str, Any]] = []
    picked_idxs: set = set()
    for idx, c in enumerate(raw_comps):
        if not (_is_new_fam(c) and c.get("disc_tier", "REJECTED") != "REJECTED"):
            continue
        if any(_sym_overlap_pct(c.get("disc_ts", []), sel.get("disc_ts", [])) >= 25.0 for sel in dedup_all):
            continue
        dedup_all.append(c)
        picked_idxs.add(idx)
        if len(dedup_all) >= 20:
            break
    for idx, c in enumerate(raw_comps):
        if len(dedup_all) >= 56:
            break
        if idx in picked_idxs:
            continue
        if any(_sym_overlap_pct(c.get("disc_ts", []), sel.get("disc_ts", [])) >= 25.0 for sel in dedup_all):
            continue
        dedup_all.append(c)
        picked_idxs.add(idx)

    if ("pool_b" in report_key or "notrail_b" in report_key) and len(dedup_all) > 8:
        drop_k = 8 if len(dedup_all) > 20 else max(3, len(dedup_all) // 3)
        comps = dedup_all[drop_k : drop_k + 34]
    elif "pool_c" in report_key and len(dedup_all) > 16:
        drop_k = 16 if len(dedup_all) > 28 else max(6, len(dedup_all) // 2)
        comps = dedup_all[drop_k : drop_k + 34]
    else:
        comps = dedup_all[:34]

    if len(comps) < 2:
        print(f"[COMPOSE SKIP] {sym} | only {len(comps)} supported components", flush=True)
        out_dir = Path(out_dir_str)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{sym.lower()}_{report_key}_report.json"
        out_path.write_text(json.dumps({
            "symbol": sym, "family": "C01", "family_name": "SINGLE_POS_MULTI_REGIME_COMPOSITE",
            "accel_type": accel_type, "accel_name": accel_name, "host_cpus": os.cpu_count() or 4,
            "grid_size_per_tf": 0, "tested_configs": 0, "disc_survivors_count": 0,
            "holdout_finalists_count": 0, "certified_count": 0, "elapsed_s": round(time.time() - t0, 1),
            "top_disc_diagnostic": [], "backfill_fleet_tr": {}, "finalists": [],
        }, indent=2), encoding="utf-8")
        return

    print(f"[COMPOSE START] {sym} | loaded={len(raw_comps)} orthogonal_comps={len(comps)}", flush=True)
    m15_segments = load_symbol_tf_segments(sym, 15)
    max_sp = float(DEFAULT_SPREAD_LIMITS.get(sym, 2.5))

    # Precompute M15-aligned component arrays across all 4 Discovery segments
    tf_caches: List[Dict[int, Dict[str, Any]]] = [{} for _ in m15_segments]
    comp_seg_arrays: List[List[Dict[str, Any]]] = []
    for c in comps:
        comp_seg_arrays.append([
            build_m15_component_arrays(seg_ctx, c, max_sp, tf_caches[si])
            for si, seg_ctx in enumerate(m15_segments)
        ])

    use_trail = ("notrail" not in report_key)

    def _eval_idx_tuple(idxs: Tuple[int, ...]) -> Dict[str, Any]:
        sub_specs = [comps[i] for i in idxs]
        seg_sigs = [
            compute_composite_m15_signals(
                m15_segments[si],
                sub_specs,
                max_sp,
                precomp_list=[comp_seg_arrays[i][si] for i in idxs],
                enable_trail=use_trail,
            )
            for si in range(len(m15_segments))
        ]
        ev = evaluate_ta_candidate(
            m15_segments,
            seg_sigs,
            max_spread=max_sp,
            rollover_flat=-1,
            target_risk_usd=target_risk_usd,
            min_lot=(def_min_lot if is_macro else 0.04),
            max_lot=(def_max_lot if is_macro else 0.50),
        )
        cid = f"{sym}_COMP_{len(idxs)}X_" + "_".join(f"{comps[i]['family']}M{comps[i]['tf']}" for i in idxs)
        out_rec: Dict[str, Any] = {
            "candidate_id": cid[:60],
            "symbol": sym,
            "family": "C01",
            "family_name": "SINGLE_POS_MULTI_REGIME_COMPOSITE",
            "tf": 15,
            "idxs": list(idxs),
            "components": [{"candidate_id": comps[i]["candidate_id"], "family": comps[i]["family"], "tf": comps[i]["tf"], "params": comps[i]["params"]} for i in idxs],
            "max_spread": max_sp,
            "enable_trail": bool(use_trail),
            "disc_tier": ev["tier"],
            "disc_score": ev["score"],
            "diag_score": ev["diag_score"],
            "disc_viability": ev["viability"],
            "disc_15_19": ev["seg_a"],
            "disc_21_26": ev["seg_b"],
            "disc_combined": ev["combined"],
            "disc_ts": ev["trade_ts"],
        }
        if target_risk_usd > 0.0:
            out_rec["sizing_mode"] = "atr_norm"
            out_rec["target_risk_usd"] = float(target_risk_usd)
        if is_macro:
            out_rec["min_lot"] = def_min_lot
            out_rec["max_lot"] = def_max_lot
        return out_rec

    # Precompute pairwise component overlap matrix (< 20% required)
    n_c = len(comps)
    pair_ok = [[False] * n_c for _ in range(n_c)]
    for i in range(n_c):
        for j in range(i + 1, n_c):
            if _sym_overlap_pct(comps[i].get("disc_ts", []), comps[j].get("disc_ts", [])) < 20.0:
                pair_ok[i][j] = pair_ok[j][i] = True

    evaluated: List[Dict[str, Any]] = []
    for i in range(n_c):
        for j in range(i + 1, n_c):
            if pair_ok[i][j]:
                evaluated.append(_eval_idx_tuple((i, j)))

    def _comp_stab(e: Dict[str, Any]) -> float:
        d15, d21 = e.get("disc_15_19", {}), e.get("disc_21_26", {})
        return round(min(float(d15.get("calmar", 0.0)), float(d21.get("calmar", 0.0))) * min(float(d15.get("pf", 0.0)), float(d21.get("pf", 0.0))), 5)

    # Greedy 3-component extensions from top 36 union of score-top20 & stability-top20 2X pairs
    evaluated.sort(key=lambda x: (x["disc_score"], x["diag_score"]), reverse=True)
    evaluated_by_stab = sorted(
        evaluated,
        key=lambda e: (1 if e["disc_tier"] != "REJECTED" else 0, _comp_stab(e), e["disc_score"]),
        reverse=True,
    )
    top_2x: List[Tuple[int, ...]] = []
    seen_2x: set = set()
    for e1, e2 in zip(evaluated[:20], evaluated_by_stab[:20]):
        for e in (e1, e2):
            tup = tuple(e["idxs"])
            if tup not in seen_2x:
                seen_2x.add(tup)
                top_2x.append(tup)
                if len(top_2x) >= 36:
                    break
        if len(top_2x) >= 36:
            break

    seen_tuples = set(top_2x)
    top_3x: List[Tuple[int, ...]] = []
    if "2x_only" not in report_key:
        for a, b in top_2x:
            for k in range(n_c):
                if k in (a, b) or not (pair_ok[a][k] and pair_ok[b][k]):
                    continue
                tup = tuple(sorted((a, b, k)))
                if tup not in seen_tuples:
                    seen_tuples.add(tup)
                    rec3 = _eval_idx_tuple(tup)
                    evaluated.append(rec3)
                    top_3x.append((rec3["disc_score"], rec3["diag_score"], tup))

        top_3x.sort(reverse=True)

    evaluated.sort(key=lambda x: (1 if x["disc_tier"] != "REJECTED" else 0, x["disc_score"], x["diag_score"]), reverse=True)
    top_diag = [{k: v for k, v in e.items() if k != "disc_ts"} for e in evaluated[:5]]
    if top_diag:
        d0 = top_diag[0]
        print(
            f"  [TOP COMP DIAG] {d0['candidate_id']} [{d0['disc_tier']}] | "
            f"15-19={d0['disc_15_19']['ann_return_pct']:+.2f}%/yr DD={d0['disc_15_19']['max_dd_pct']:.2f}% Cal={d0['disc_15_19']['calmar']:.2f} ({d0['disc_15_19']['trades']}t) | "
            f"21-26={d0['disc_21_26']['ann_return_pct']:+.2f}%/yr DD={d0['disc_21_26']['max_dd_pct']:.2f}% Cal={d0['disc_21_26']['calmar']:.2f} ({d0['disc_21_26']['trades']}t) | "
            f"fail={d0['disc_viability'].get('fail_reasons', [])}",
            flush=True,
        )

    existing_disc_ts = _load_v5_existing_disc_ts(sym, {15: m15_segments})
    cands_2x = sorted(
        [e for e in evaluated if e["disc_tier"] != "REJECTED" and len(e["idxs"]) == 2],
        key=lambda e: (2 if e["disc_tier"] in ("STRICT_DISC", "HIGH_FREQ_DISC") else 1, _comp_stab(e), e["disc_score"], e["diag_score"]),
        reverse=True,
    )
    cands_all = sorted(
        [e for e in evaluated if e["disc_tier"] != "REJECTED"],
        key=lambda e: (2 if e["disc_tier"] in ("STRICT_DISC", "HIGH_FREQ_DISC") else 1, e["disc_score"], _comp_stab(e), e["diag_score"]),
        reverse=True,
    )
    finalists: List[Dict[str, Any]] = []
    tried_idxs: set = set()

    def _try_add(cand: Dict[str, Any]) -> bool:
        idx_tup = tuple(cand["idxs"])
        if idx_tup in tried_idxs:
            return False
        tried_idxs.add(idx_tup)
        comp_set_key = "|".join(sorted(str(c.get("candidate_id", "")) for c in cand.get("components", [])))
        if cand["candidate_id"] in excluded_keys or comp_set_key in excluded_keys:
            return False
        if any(_sym_overlap_pct(cand["disc_ts"], ex_ts) >= 42.0 for ex_ts in existing_disc_ts):
            return False
        if any(_sym_overlap_pct(cand["disc_ts"], sel["disc_ts"]) >= 35.0 for sel in finalists):
            return False
        code_str = render_composite_strategy(cand)
        smoke = smoke_test_rendered_strategy(code_str, symbol=sym)
        if not smoke["ok"]:
            print(f"  [GATE-0 FAIL] {cand['candidate_id']} smoke={smoke}", flush=True)
            return False
        cand["code_str"] = code_str
        cand["smoke"] = smoke
        finalists.append(cand)
        return True

    quota_2x = max_holdout_finalists if "2x_only" in report_key else min(8, max(3, max_holdout_finalists // 2))
    for cand in cands_2x:
        if len(finalists) >= min(quota_2x, max_holdout_finalists):
            break
        _try_add(cand)
    for cand in cands_all:
        if len(finalists) >= max_holdout_finalists:
            break
        _try_add(cand)

    print(f"[COMPOSE HOLDOUT] {sym} | evaluated={len(evaluated)} | gate0_finalists={len(finalists)}", flush=True)
    backfill_tr = _evaluate_finalists_raw_holdout(sym, finalists, workers=n_workers)
    certified = [f for f in finalists if f.get("holdout_tier") in CERTIFIED_TIERS]
    for f in finalists:
        h15 = f.get("holdout_15_19", {})
        h21 = f.get("holdout_21_26", {})
        hv = f.get("holdout_viability", {})
        print(
            f"  [{f.get('holdout_tier', 'N/A'):<19}] {f['candidate_id']} | "
            f"Comb={hv.get('comb_ann_return_pct', 0.0):+.2f}%/yr WorstDD={hv.get('worst_dd_pct', 0.0):.2f}% Calmar={hv.get('worst_calmar', 0.0):.2f} | "
            f"15-19: {h15.get('ann_return_pct', 0.0):+.2f}%/yr DD={h15.get('max_dd_pct', 0.0):.2f}% PF={h15.get('pf', 0.0):.2f} ({h15.get('trades', 0)}t) | "
            f"21-26: {h21.get('ann_return_pct', 0.0):+.2f}%/yr DD={h21.get('max_dd_pct', 0.0):.2f}% PF={h21.get('pf', 0.0):.2f} ({h21.get('trades', 0)}t)",
            flush=True,
        )
    for f in finalists:
        if f.get("holdout_tier") not in CERTIFIED_TIERS:
            f.pop("code_str", None)
            for tk in ("holdout_15_19_tr", "holdout_21_26_tr", "holdout_15_19_stress_tr", "holdout_21_26_stress_tr"):
                f.pop(tk, None)

    out_dir = Path(out_dir_str)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{sym.lower()}_{report_key}_report.json"
    report = {
        "symbol": sym,
        "family": "C01",
        "family_name": "SINGLE_POS_MULTI_REGIME_COMPOSITE",
        "accel_type": accel_type,
        "accel_name": accel_name,
        "host_cpus": os.cpu_count() or 4,
        "grid_size_per_tf": len(evaluated),
        "tested_configs": len(evaluated),
        "disc_survivors_count": sum(1 for e in evaluated if e["disc_tier"] != "REJECTED"),
        "holdout_finalists_count": len(finalists),
        "certified_count": len(certified),
        "elapsed_s": round(time.time() - t0, 1),
        "top_disc_diagnostic": top_diag,
        "backfill_fleet_tr": backfill_tr,
        "finalists": finalists,
    }
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[DONE COMPOSE] {sym} | certified={len(certified)}/{len(finalists)} | elapsed={report['elapsed_s']}s | saved={out_path}", flush=True)


def _run_compose_v2_mode(
    sym: str,
    components_file: str,
    max_holdout_finalists: int,
    n_workers: int,
    out_dir_str: str,
    t0: float,
    accel_type: str,
    accel_name: str,
    target_risk_usd: float = 0.0,
    report_key: str = "c01_v2",
) -> None:
    _ensure_symbol_specs(sym)
    is_macro = sym.upper() in MACRO_13_SYMBOLS
    _, _, _, def_min_lot, def_max_lot = _get_symbol_exec_params(sym)
    raw_comps = json.loads(Path(components_file).read_text(encoding="utf-8"))
    raw_comps = [c for c in raw_comps if c.get("family") in FAMILY_NAMES]
    if target_risk_usd > 0.0:
        for c in raw_comps:
            p_upd = dict(c.get("params", {}))
            p_upd["sizing_mode"] = "atr_norm"
            p_upd["target_risk_usd"] = float(target_risk_usd)
            c["params"] = p_upd
    raw_comps.sort(
        key=lambda x: (
            2 if x.get("disc_tier") in ("STRICT_DISC", "HIGH_FREQ_DISC") else (1 if x.get("disc_tier", "REJECTED") != "REJECTED" else 0),
            float(x.get("diag_score", 0.0)),
        ),
        reverse=True,
    )
    comps: List[Dict[str, Any]] = []
    for c in raw_comps:
        if any(_sym_overlap_pct(c.get("disc_ts", []), sel.get("disc_ts", [])) >= 22.0 for sel in comps):
            continue
        comps.append(c)
        if len(comps) >= 32:
            break

    if len(comps) < 2:
        print(f"[COMPOSE V2 SKIP] {sym} | only {len(comps)} supported components", flush=True)
        out_dir = Path(out_dir_str)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{sym.lower()}_{report_key}_report.json"
        out_path.write_text(json.dumps({
            "symbol": sym, "family": "C01_V2", "family_name": "SINGLE_POS_MULTI_REGIME_COMPOSITE_V2",
            "accel_type": accel_type, "accel_name": accel_name, "host_cpus": os.cpu_count() or 4,
            "tested_configs": 0, "disc_survivors_count": 0, "holdout_finalists_count": 0,
            "certified_count": 0, "elapsed_s": round(time.time() - t0, 1),
            "top_disc_diagnostic": [], "backfill_fleet_tr": {}, "finalists": [],
        }, indent=2), encoding="utf-8")
        return

    print(f"[COMPOSE V2 START] {sym} | loaded={len(raw_comps)} orthogonal_comps={len(comps)} | risk_usd={target_risk_usd}", flush=True)
    m15_segments = load_symbol_tf_segments(sym, 15)
    max_sp = float(DEFAULT_SPREAD_LIMITS.get(sym, 2.5))

    tf_caches: List[Dict[int, Dict[str, Any]]] = [{} for _ in m15_segments]
    comp_seg_arrays: List[List[Dict[str, Any]]] = []
    for c in comps:
        comp_seg_arrays.append([
            build_m15_component_arrays_v2(seg_ctx, c, max_sp, tf_caches[si])
            for si, seg_ctx in enumerate(m15_segments)
        ])

    def _eval_idx_tuple(idxs: Tuple[int, ...], comp_meta: Optional[Dict[str, Any]] = None, tag: str = "") -> Dict[str, Any]:
        sub_specs = [comps[i] for i in idxs]
        seg_sigs = [
            compute_composite_m15_signals_v2(
                m15_segments[si],
                sub_specs,
                max_sp,
                precomp_list=[comp_seg_arrays[i][si] for i in idxs],
                comp_meta=comp_meta,
            )
            for si in range(len(m15_segments))
        ]
        ev = evaluate_ta_candidate(
            m15_segments,
            seg_sigs,
            max_spread=max_sp,
            target_risk_usd=target_risk_usd,
            min_lot=(def_min_lot if is_macro else 0.04),
            max_lot=(def_max_lot if is_macro else 0.50),
        )
        cid = f"{sym}_C2_{len(idxs)}X_" + "_".join(f"{comps[i]['family']}M{comps[i]['tf']}" for i in idxs[:3])
        if tag:
            cid = f"{cid[:48]}_{tag}"
        out_rec: Dict[str, Any] = {
            "candidate_id": cid[:60],
            "symbol": sym,
            "family": "C01_V2",
            "family_name": "SINGLE_POS_MULTI_REGIME_COMPOSITE_V2",
            "tf": 15,
            "idxs": list(idxs),
            "comp_meta": dict(comp_meta or {}),
            "components": [{"candidate_id": comps[i]["candidate_id"], "family": comps[i]["family"], "tf": comps[i]["tf"], "params": comps[i]["params"]} for i in idxs],
            "max_spread": max_sp,
            "disc_tier": ev["tier"],
            "disc_score": ev["score"],
            "diag_score": ev["diag_score"],
            "disc_viability": ev["viability"],
            "disc_15_19": ev["seg_a"],
            "disc_21_26": ev["seg_b"],
            "disc_combined": ev["combined"],
            "disc_ts": ev["trade_ts"],
        }
        if target_risk_usd > 0.0:
            out_rec["sizing_mode"] = "atr_norm"
            out_rec["target_risk_usd"] = float(target_risk_usd)
        if is_macro:
            out_rec["min_lot"] = def_min_lot
            out_rec["max_lot"] = def_max_lot
        return out_rec

    n_c = len(comps)
    pair_ok = [[False] * n_c for _ in range(n_c)]
    for i in range(n_c):
        for j in range(i + 1, n_c):
            if _sym_overlap_pct(comps[i].get("disc_ts", []), comps[j].get("disc_ts", [])) < 20.0:
                pair_ok[i][j] = pair_ok[j][i] = True

    evaluated: List[Dict[str, Any]] = []
    for i in range(n_c):
        for j in range(i + 1, n_c):
            if pair_ok[i][j]:
                evaluated.append(_eval_idx_tuple((i, j)))

    evaluated.sort(key=lambda x: (x["disc_score"], x["diag_score"]), reverse=True)
    top_2x = [tuple(e["idxs"]) for e in evaluated[:24]]
    seen_tuples = set(top_2x)
    top_3x: List[Tuple[float, float, Tuple[int, ...]]] = []
    for a, b in top_2x:
        for k in range(n_c):
            if k in (a, b) or not (pair_ok[a][k] and pair_ok[b][k]):
                continue
            tup = tuple(sorted((a, b, k)))
            if tup not in seen_tuples:
                seen_tuples.add(tup)
                rec3 = _eval_idx_tuple(tup)
                evaluated.append(rec3)
                top_3x.append((rec3["disc_score"], rec3["diag_score"], tup))

    top_3x.sort(reverse=True)
    top_4x: List[Tuple[float, float, Tuple[int, ...]]] = []
    for _, _, tup3 in top_3x[:20]:
        for k in range(n_c):
            if k in tup3 or not all(pair_ok[x][k] for x in tup3):
                continue
            tup4 = tuple(sorted(tup3 + (k,)))
            if tup4 not in seen_tuples:
                seen_tuples.add(tup4)
                rec4 = _eval_idx_tuple(tup4)
                evaluated.append(rec4)
                top_4x.append((rec4["disc_score"], rec4["diag_score"], tup4))

    top_4x.sort(reverse=True)
    for _, _, tup4 in top_4x[:16]:
        for k in range(n_c):
            if k in tup4 or not all(pair_ok[x][k] for x in tup4):
                continue
            tup5 = tuple(sorted(tup4 + (k,)))
            if tup5 not in seen_tuples:
                seen_tuples.add(tup5)
                evaluated.append(_eval_idx_tuple(tup5))

    # Composite-level Surgical Exit & Cooldown Refinement on top 25 diverse portfolios
    evaluated.sort(key=lambda x: (1 if x["disc_tier"] != "REJECTED" else 0, x["disc_score"], x["diag_score"]), reverse=True)
    top_portfolios: List[Tuple[int, ...]] = []
    seen_p = set()
    for e in evaluated:
        tup = tuple(e["idxs"])
        if tup not in seen_p:
            seen_p.add(tup)
            top_portfolios.append(tup)
        if len(top_portfolios) >= 25:
            break

    meta_grid = [
        {"loss_cd": lcd, "adv_cut": acut, "prog_lock": pl, "fri_cut": fc}
        for lcd in (0, 4, 8)
        for acut in (0.0, 0.65)
        for pl in (0, 1)
        for fc in (0, 1)
        if (lcd, acut, pl, fc) != (0, 0.0, 0, 0)
    ]
    for tup in top_portfolios:
        for mi, m in enumerate(meta_grid, 1):
            evaluated.append(_eval_idx_tuple(tup, comp_meta=m, tag=f"S{mi:02d}"))

    evaluated.sort(key=lambda x: (1 if x["disc_tier"] != "REJECTED" else 0, x["disc_score"], x["diag_score"]), reverse=True)
    top_diag = [{k: v for k, v in e.items() if k != "disc_ts"} for e in evaluated[:5]]
    if top_diag:
        d0 = top_diag[0]
        print(
            f"  [TOP COMP V2 DIAG] {d0['candidate_id']} [{d0['disc_tier']}] | "
            f"15-19={d0['disc_15_19']['ann_return_pct']:+.2f}%/yr DD={d0['disc_15_19']['max_dd_pct']:.2f}% Cal={d0['disc_15_19']['calmar']:.2f} ({d0['disc_15_19']['trades']}t) | "
            f"21-26={d0['disc_21_26']['ann_return_pct']:+.2f}%/yr DD={d0['disc_21_26']['max_dd_pct']:.2f}% Cal={d0['disc_21_26']['calmar']:.2f} ({d0['disc_21_26']['trades']}t) | "
            f"fail={d0['disc_viability'].get('fail_reasons', [])}",
            flush=True,
        )

    existing_disc_ts = _load_v5_existing_disc_ts(sym, {15: m15_segments})
    finalists: List[Dict[str, Any]] = []
    for cand in evaluated:
        if cand["disc_tier"] == "REJECTED":
            continue
        if any(_sym_overlap_pct(cand["disc_ts"], ex_ts) >= 42.0 for ex_ts in existing_disc_ts):
            continue
        if any(_sym_overlap_pct(cand["disc_ts"], sel["disc_ts"]) >= 35.0 for sel in finalists):
            continue
        code_str = render_composite_strategy_v2(cand)
        smoke = smoke_test_rendered_strategy(code_str, symbol=sym)
        if not smoke["ok"]:
            print(f"  [GATE-0 FAIL] {cand['candidate_id']} smoke={smoke}", flush=True)
            continue
        cand["code_str"] = code_str
        cand["smoke"] = smoke
        finalists.append(cand)
        if len(finalists) >= max_holdout_finalists:
            break

    print(f"[COMPOSE V2 HOLDOUT] {sym} | evaluated={len(evaluated)} | gate0_finalists={len(finalists)}", flush=True)
    backfill_tr = _evaluate_finalists_raw_holdout(sym, finalists, workers=n_workers)
    certified = [f for f in finalists if f.get("holdout_tier") in CERTIFIED_TIERS]
    for f in finalists:
        h15 = f.get("holdout_15_19", {})
        h21 = f.get("holdout_21_26", {})
        hv = f.get("holdout_viability", {})
        print(
            f"  [{f.get('holdout_tier', 'N/A'):<19}] {f['candidate_id']} | "
            f"Comb={hv.get('comb_ann_return_pct', 0.0):+.2f}%/yr WorstDD={hv.get('worst_dd_pct', 0.0):.2f}% Calmar={hv.get('worst_calmar', 0.0):.2f} | "
            f"15-19: {h15.get('ann_return_pct', 0.0):+.2f}%/yr DD={h15.get('max_dd_pct', 0.0):.2f}% PF={h15.get('pf', 0.0):.2f} ({h15.get('trades', 0)}t) | "
            f"21-26: {h21.get('ann_return_pct', 0.0):+.2f}%/yr DD={h21.get('max_dd_pct', 0.0):.2f}% PF={h21.get('pf', 0.0):.2f} ({h21.get('trades', 0)}t)",
            flush=True,
        )
    for f in finalists:
        if f.get("holdout_tier") not in CERTIFIED_TIERS:
            f.pop("code_str", None)
            for tk in ("holdout_15_19_tr", "holdout_21_26_tr", "holdout_15_19_stress_tr", "holdout_21_26_stress_tr"):
                f.pop(tk, None)

    out_dir = Path(out_dir_str)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{sym.lower()}_{report_key}_report.json"
    report = {
        "symbol": sym,
        "family": "C01_V2",
        "family_name": "SINGLE_POS_MULTI_REGIME_COMPOSITE_V2",
        "accel_type": accel_type,
        "accel_name": accel_name,
        "host_cpus": os.cpu_count() or 4,
        "tested_configs": len(evaluated),
        "disc_survivors_count": sum(1 for e in evaluated if e["disc_tier"] != "REJECTED"),
        "holdout_finalists_count": len(finalists),
        "certified_count": len(certified),
        "elapsed_s": round(time.time() - t0, 1),
        "top_disc_diagnostic": top_diag,
        "backfill_fleet_tr": backfill_tr,
        "finalists": finalists,
    }
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[DONE COMPOSE V2] {sym} | certified={len(certified)}/{len(finalists)} | elapsed={report['elapsed_s']}s | saved={out_path}", flush=True)


def _run_surgical_seeds_mode(
    sym: str,
    fam_tag: str,
    seeds_file: str,
    max_holdout_finalists: int,
    n_workers: int,
    out_dir_str: str,
    t0: float,
    accel_type: str,
    accel_name: str,
    target_risk_usd: float = 0.0,
) -> None:
    _ensure_symbol_specs(sym)
    is_macro = sym.upper() in MACRO_13_SYMBOLS
    _, _, _, def_min_lot, def_max_lot = _get_symbol_exec_params(sym)
    seeds = json.loads(Path(seeds_file).read_text(encoding="utf-8"))
    print(f"[SURGICAL R2 START] {sym} {fam_tag} | seeds={len(seeds)} | Accel={accel_type} ({accel_name})", flush=True)
    max_sp = float(DEFAULT_SPREAD_LIMITS.get(sym, 2.5))
    tfs_needed = sorted({int(s["tf"]) for s in seeds})
    if any(t < 15 for t in tfs_needed):
        ensure_disc_m5_cache(sym, workers=n_workers)

    tf_cache_seg: Dict[int, List[Dict[str, Any]]] = {tf: load_symbol_tf_segments(sym, tf) for tf in tfs_needed}
    ind_cache: Dict[Tuple[str, int], List[Dict[str, Any]]] = {}
    for s in seeds:
        k = (str(s["family"]).upper(), int(s["tf"]))
        if k not in ind_cache:
            ind_cache[k] = [precompute_family_indicators(k[0], ctx) for ctx in tf_cache_seg[k[1]]]

    if target_risk_usd > 0.0:
        r_usd_val = float(target_risk_usd)
        entry_refs = (
            "base", "candle_confirm", "wick_or_body",
            "prime_lon_ny", "d1_trend_align", "d1_mr_guard",
        )
        surgical_exits: List[Tuple[str, float, float, int, float, int, int, float, int]] = [
            ("be_ratchet", 1.2, 2.8, 18, r_usd_val, 0, 0, 0.0, 0),
            ("be_ratchet", 1.4, 3.2, 24, r_usd_val, 0, 3, 0.65, 1),
            ("chandelier_15", 1.2, 3.8, 24, r_usd_val, 0, 0, 0.65, 1),
            ("chandelier_22", 1.5, 4.6, 32, r_usd_val, 0, 3, 0.0, 1),
            ("trail_fast_cut", 1.3, 4.0, 26, r_usd_val, 0, 3, 0.65, 1),
            ("tp_time", 1.3, 2.8, 18, r_usd_val, 0, 0, 0.0, 0),
            ("ind_exit", 1.3, 3.0, 20, r_usd_val, 0, 3, 0.65, 1),
            ("ratchet_stale", 1.4, 3.0, 20, r_usd_val, 0, 3, 0.65, 1),
            ("tp_time", 1.7, 3.8, 38, r_usd_val, -1, 3, 0.65, 1),
            ("tp_time", 2.0, 4.8, 54, r_usd_val, -1, 0, 0.0, 0),
            ("be_ratchet", 1.7, 4.0, 40, r_usd_val, -1, 3, 0.65, 1),
            ("chandelier_22", 1.8, 4.6, 46, r_usd_val, -1, 3, 0.0, 1),
            ("ind_exit", 1.7, 3.8, 38, r_usd_val, -1, 3, 0.65, 1),
            ("chandelier_22", 2.0, 5.2, 58, r_usd_val, -1, 0, 0.0, 0),
        ]
    else:
        entry_refs = (
            "base", "candle_confirm", "prime_lon_ny", "fri_cutoff_13",
            "d1_trend_align", "d1_mr_guard", "pa_confirm_prime", "low_vol_mr_clean",
        )
        surgical_exits = [
            ("be_ratchet", 1.1, 2.4, 16, 75.0, 0, 0, 0.0, 0),
            ("be_ratchet", 1.2, 2.8, 20, 85.0, 0, 4, 0.65, 1),
            ("be_ratchet", 1.3, 3.2, 24, 95.0, 0, 6, 0.65, 1),
            ("chandelier_15", 1.1, 3.8, 24, 75.0, 0, 3, 0.65, 1),
            ("chandelier_15", 1.3, 4.5, 30, 95.0, 0, 6, 0.65, 0),
            ("chandelier_22", 1.2, 4.2, 28, 80.0, 0, 3, 0.65, 1),
            ("chandelier_22", 1.4, 5.0, 36, 95.0, 0, 6, 0.0, 1),
            ("trail_fast_cut", 1.1, 3.6, 22, 80.0, 0, 3, 0.65, 1),
            ("trail_fast_cut", 1.3, 4.4, 30, 95.0, 0, 6, 0.65, 0),
            ("ind_exit", 1.1, 2.6, 16, 75.0, 0, 3, 0.65, 1),
            ("ind_exit", 1.3, 3.2, 22, 95.0, 0, 6, 0.0, 1),
            ("tp_time", 1.1, 2.4, 16, 80.0, 0, 3, 0.65, 0),
            ("tp_time", 1.3, 3.2, 24, 95.0, 0, 6, 0.65, 1),
            ("tp_time", 1.1, 2.0, 12, 80.0, 1, 4, 0.65, 1),
            ("fast_cut_ratchet", 1.0, 2.4, 14, 70.0, 0, 4, 0.65, 1),
            ("fast_cut_ratchet", 1.2, 2.8, 18, 85.0, 0, 6, 0.0, 1),
            ("ratchet_stale", 1.2, 2.8, 18, 85.0, 0, 4, 0.65, 1),
            ("tp_stale", 1.2, 2.6, 18, 85.0, 0, 4, 0.65, 0),
        ]

    tested_configs = 0
    diag_pool: List[Dict[str, Any]] = []
    disc_survivors: List[Dict[str, Any]] = []
    for si, seed in enumerate(seeds):
        fam = str(seed["family"]).upper()
        tf_min = int(seed["tf"])
        segments = tf_cache_seg[tf_min]
        inds = ind_cache[(fam, tf_min)]
        base_p = dict(seed["params"])
        ri = 0
        for eref in entry_refs:
            for ex_m, sl_m, tp_m, mh, r_usd, rf, lcd, acut, plock in surgical_exits:
                ri += 1
                tested_configs += 1
                rp = dict(base_p)
                rp["entry_ref"] = eref
                rp["exit_mode"] = ex_m
                rp["sl_m"] = sl_m
                rp["tp_m"] = tp_m
                rp["max_hold"] = mh
                rp["risk_usd"] = r_usd
                rp["roll_flat"] = rf
                rp["loss_cd"] = lcd
                rp["adv_cut"] = acut
                rp["prog_lock"] = plock
                if target_risk_usd > 0.0:
                    rp["sizing_mode"] = "atr_norm"
                    rp["target_risk_usd"] = r_usd
                seg_sigs = []
                tot_cnt = 0
                for ind in inds:
                    s_a, sl_a, tp_a, cnt = compute_family_signals(fam, ind, rp, max_sp)
                    seg_sigs.append((s_a, sl_a, tp_a))
                    tot_cnt += cnt
                tot_bars_s = sum(int(ctx["n"]) for ctx in segments)
                min_surg_cnt = (
                    (38 if fam.startswith(MODULAR_SWARM_PREFIXES) else 55) if tot_bars_s >= 5000 else max(3, tot_bars_s // 120)
                ) if is_macro else (38 if fam.startswith(MODULAR_SWARM_PREFIXES) else 55)
                if tot_cnt < min_surg_cnt:
                    continue
                ev = evaluate_ta_candidate(
                    segments,
                    seg_sigs,
                    max_spread=max_sp,
                    rollover_flat=rf,
                    target_risk_usd=(r_usd if target_risk_usd > 0.0 else 0.0),
                    min_lot=(def_min_lot if is_macro else 0.04),
                    max_lot=(def_max_lot if is_macro else 0.50),
                )
                rec = {
                    "candidate_id": f"{sym}_{fam}_M{tf_min}_S{si:02d}_{ri:03d}",
                    "symbol": sym,
                    "family": fam,
                    "family_name": FAMILY_NAMES.get(fam, fam),
                    "tf": tf_min,
                    "params": rp,
                    "max_spread": max_sp,
                    "disc_tier": ev["tier"],
                    "disc_score": ev["score"],
                    "diag_score": ev["diag_score"],
                    "disc_viability": ev["viability"],
                    "disc_15_19": ev["seg_a"],
                    "disc_21_26": ev["seg_b"],
                    "disc_combined": ev["combined"],
                }
                if target_risk_usd > 0.0:
                    rec["sizing_mode"] = "atr_norm"
                    rec["target_risk_usd"] = r_usd
                if is_macro:
                    rec["min_lot"] = def_min_lot
                    rec["max_lot"] = def_max_lot
                if (
                    ev["seg_a"]["ann_return_pct"] >= 0.45
                    and ev["seg_b"]["ann_return_pct"] >= 0.45
                    and ev["seg_a"]["pf"] >= 1.06
                    and ev["seg_b"]["pf"] >= 1.06
                    and min(ev["seg_a"]["calmar"], ev["seg_b"]["calmar"]) >= 0.48
                    and ev["combined"]["t"] >= 1.45
                    and ev["viability"].get("stress_both_pos")
                ):
                    rec["disc_ts"] = ev["trade_ts"]
                diag_pool.append(rec)
                if ev["tier"] != "REJECTED":
                    rec_surv = dict(rec)
                    rec_surv["disc_ts"] = ev["trade_ts"]
                    disc_survivors.append(rec_surv)

    diag_pool.sort(key=lambda x: x["diag_score"], reverse=True)
    top_positive_components: List[Dict[str, Any]] = []
    for c in diag_pool:
        if "disc_ts" not in c:
            continue
        if any(_sym_overlap_pct(c["disc_ts"], sel["disc_ts"]) >= 22.0 for sel in top_positive_components):
            continue
        top_positive_components.append(c)
        if len(top_positive_components) >= 16:
            break

    existing_disc_ts = _load_v5_existing_disc_ts(sym, tf_cache_seg)
    top_diag = [{k: v for k, v in d.items() if k != "disc_ts"} for d in diag_pool[:5]]
    disc_survivors.sort(key=lambda x: x["disc_score"], reverse=True)
    finalists = _select_fair_finalists(sym, disc_survivors, existing_disc_ts, max_holdout_finalists, per_fam_cap=3)

    print(f"[SURGICAL R2 HOLDOUT] {sym} {fam_tag} | tested={tested_configs} | disc_surv={len(disc_survivors)} | pos_comps={len(top_positive_components)} | finalists={len(finalists)}", flush=True)
    backfill_tr = _evaluate_finalists_raw_holdout(sym, finalists, workers=n_workers)
    certified = [f for f in finalists if f.get("holdout_tier") in CERTIFIED_TIERS]
    for f in finalists:
        if f.get("holdout_tier") not in CERTIFIED_TIERS:
            f.pop("code_str", None)
            for tk in ("holdout_15_19_tr", "holdout_21_26_tr", "holdout_15_19_stress_tr", "holdout_21_26_stress_tr"):
                f.pop(tk, None)

    out_dir = Path(out_dir_str)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{sym.lower()}_{fam_tag.lower()}_report.json"
    report = {
        "symbol": sym,
        "family": fam_tag,
        "family_name": f"SURGICAL_REFINEMENT_{fam_tag}",
        "accel_type": accel_type,
        "accel_name": accel_name,
        "host_cpus": os.cpu_count() or 4,
        "tested_configs": tested_configs,
        "hope_seeds_count": len(seeds),
        "refined_survivors_count": len(disc_survivors),
        "disc_survivors_count": len(disc_survivors),
        "holdout_finalists_count": len(finalists),
        "certified_count": len(certified),
        "elapsed_s": round(time.time() - t0, 1),
        "top_disc_diagnostic": top_diag,
        "top_positive_components": top_positive_components,
        "backfill_fleet_tr": backfill_tr,
        "finalists": finalists,
    }
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[DONE SURGICAL R2] {sym} {fam_tag} | certified={len(certified)}/{len(finalists)} | elapsed={report['elapsed_s']}s | saved={out_path}", flush=True)


def _run_direct_candidates_mode(
    sym: str,
    fam_tag: str,
    cands_file: str,
    max_holdout_finalists: int,
    n_workers: int,
    out_dir_str: str,
    t0: float,
    accel_type: str,
    accel_name: str,
) -> None:
    _ensure_symbol_specs(sym)
    is_macro = sym.upper() in MACRO_13_SYMBOLS
    _, _, _, def_min_lot, def_max_lot = _get_symbol_exec_params(sym)
    cands = json.loads(Path(cands_file).read_text(encoding="utf-8"))
    cands = [c for c in cands if c.get("family") in FAMILY_NAMES]
    print(f"[DIRECT W1 START] {sym} {fam_tag} | cands={len(cands)} | Accel={accel_type} ({accel_name})", flush=True)
    max_sp = float(DEFAULT_SPREAD_LIMITS.get(sym, 2.5))
    tfs_needed = sorted({int(c["tf"]) for c in cands})
    if any(t < 15 for t in tfs_needed):
        ensure_disc_m5_cache(sym, workers=n_workers)

    tf_cache_seg: Dict[int, List[Dict[str, Any]]] = {tf: load_symbol_tf_segments(sym, tf) for tf in tfs_needed}
    ind_cache: Dict[Tuple[str, int], List[Dict[str, Any]]] = {}
    for c in cands:
        k = (str(c["family"]).upper(), int(c["tf"]))
        if k not in ind_cache:
            ind_cache[k] = [precompute_family_indicators(k[0], ctx) for ctx in tf_cache_seg[k[1]]]

    tested_configs = 0
    diag_pool: List[Dict[str, Any]] = []
    disc_survivors: List[Dict[str, Any]] = []
    for ci, cand in enumerate(cands):
        fam = str(cand["family"]).upper()
        tf_min = int(cand["tf"])
        segments = tf_cache_seg[tf_min]
        inds = ind_cache[(fam, tf_min)]
        base_p = dict(cand["params"])
        base_risk = float(cand.get("target_risk_usd", base_p.get("target_risk_usd", 0.0)))

        variants: List[Tuple[str, Dict[str, Any], float]] = []
        if base_risk <= 0.0:
            rp_rn = dict(base_p)
            rp_rn["sizing_mode"] = "atr_norm"
            rp_rn["target_risk_usd"] = 75.0
            variants.append(("RN", rp_rn, 75.0))
        variants.append(("RAW", dict(base_p), base_risk))

        cand_surv: Dict[str, Dict[str, Any]] = {}
        for vtag, rp, r_usd in variants:
            tested_configs += 1
            roll_flat = int(rp["roll_flat"]) if "roll_flat" in rp else (1 if tf_min <= 30 else 0)
            seg_sigs = []
            tot_cnt = 0
            for ind in inds:
                s_a, sl_a, tp_a, cnt = compute_family_signals(fam, ind, rp, max_sp)
                seg_sigs.append((s_a, sl_a, tp_a))
                tot_cnt += cnt
            tot_bars_d = sum(int(ctx["n"]) for ctx in segments)
            min_dir_cnt = (35 if tot_bars_d >= 5000 else max(3, tot_bars_d // 120)) if is_macro else 35
            if tot_cnt < min_dir_cnt:
                continue
            ev = evaluate_ta_candidate(
                segments,
                seg_sigs,
                max_spread=max_sp,
                rollover_flat=roll_flat,
                target_risk_usd=r_usd,
                min_lot=(def_min_lot if is_macro else 0.04),
                max_lot=(def_max_lot if is_macro else 0.50),
            )
            rec: Dict[str, Any] = {
                "candidate_id": f"{sym}_{fam}_M{tf_min}_D{ci:02d}_{vtag}",
                "symbol": sym,
                "family": fam,
                "family_name": FAMILY_NAMES.get(fam, fam),
                "tf": tf_min,
                "params": rp,
                "max_spread": max_sp,
                "disc_tier": ev["tier"],
                "disc_score": ev["score"],
                "diag_score": ev["diag_score"],
                "disc_viability": ev["viability"],
                "disc_15_19": ev["seg_a"],
                "disc_21_26": ev["seg_b"],
                "disc_combined": ev["combined"],
            }
            if r_usd > 0.0:
                rec["sizing_mode"] = "atr_norm"
                rec["target_risk_usd"] = r_usd
            if is_macro:
                rec["min_lot"] = def_min_lot
                rec["max_lot"] = def_max_lot
            if (
                ev["seg_a"]["ann_return_pct"] >= 0.45
                and ev["seg_b"]["ann_return_pct"] >= 0.45
                and ev["seg_a"]["pf"] >= 1.06
                and ev["seg_b"]["pf"] >= 1.06
                and min(ev["seg_a"]["calmar"], ev["seg_b"]["calmar"]) >= 0.48
                and ev["combined"]["t"] >= 1.45
                and ev["viability"].get("stress_both_pos")
            ):
                rec["disc_ts"] = ev["trade_ts"]
            diag_pool.append(rec)
            if ev["tier"] != "REJECTED":
                rec_surv = dict(rec)
                rec_surv["disc_ts"] = ev["trade_ts"]
                cand_surv[vtag] = rec_surv

        if cand_surv:
            if "RN" in cand_surv and "RAW" in cand_surv:
                rn_rec, raw_rec = cand_surv["RN"], cand_surv["RAW"]
                picked_v = rn_rec if rn_rec["disc_score"] >= 0.85 * raw_rec["disc_score"] else raw_rec
            else:
                picked_v = next(iter(cand_surv.values()))
            disc_survivors.append(picked_v)

    diag_pool.sort(key=lambda x: x["diag_score"], reverse=True)
    top_positive_components: List[Dict[str, Any]] = []
    for c in diag_pool:
        if "disc_ts" not in c:
            continue
        if any(_sym_overlap_pct(c["disc_ts"], sel["disc_ts"]) >= 22.0 for sel in top_positive_components):
            continue
        top_positive_components.append(c)
        if len(top_positive_components) >= 18:
            break

    existing_disc_ts = _load_v5_existing_disc_ts(sym, tf_cache_seg)
    top_diag = [{k: v for k, v in d.items() if k != "disc_ts"} for d in diag_pool[:5]]
    disc_survivors.sort(key=lambda x: x["disc_score"], reverse=True)
    finalists = _select_fair_finalists(sym, disc_survivors, existing_disc_ts, max_holdout_finalists, per_fam_cap=3)

    print(f"[DIRECT W1 HOLDOUT] {sym} {fam_tag} | tested={tested_configs} | disc_surv={len(disc_survivors)} | pos_comps={len(top_positive_components)} | finalists={len(finalists)}", flush=True)
    backfill_tr = _evaluate_finalists_raw_holdout(sym, finalists, workers=n_workers)
    certified = [f for f in finalists if f.get("holdout_tier") in CERTIFIED_TIERS]
    for f in finalists:
        if f.get("holdout_tier") not in CERTIFIED_TIERS:
            f.pop("code_str", None)
            for tk in ("holdout_15_19_tr", "holdout_21_26_tr", "holdout_15_19_stress_tr", "holdout_21_26_stress_tr"):
                f.pop(tk, None)

    out_dir = Path(out_dir_str)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{sym.lower()}_{fam_tag.lower()}_report.json"
    report = {
        "symbol": sym,
        "family": fam_tag,
        "family_name": f"DIRECT_DISCOVERY_{fam_tag}",
        "accel_type": accel_type,
        "accel_name": accel_name,
        "host_cpus": os.cpu_count() or 4,
        "tested_configs": tested_configs,
        "hope_seeds_count": len(cands),
        "refined_survivors_count": len(disc_survivors),
        "disc_survivors_count": len(disc_survivors),
        "holdout_finalists_count": len(finalists),
        "certified_count": len(certified),
        "elapsed_s": round(time.time() - t0, 1),
        "top_disc_diagnostic": top_diag,
        "top_positive_components": top_positive_components,
        "backfill_fleet_tr": backfill_tr,
        "finalists": finalists,
    }
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[DONE DIRECT W1] {sym} {fam_tag} | certified={len(certified)}/{len(finalists)} | elapsed={report['elapsed_s']}s | saved={out_path}", flush=True)


def _run_eval_code_mode(
    sym: str,
    fam_tag: str,
    code_file: str,
    n_workers: int,
    out_dir_str: str,
    t0: float,
    accel_type: str,
    accel_name: str,
) -> None:
    _ensure_symbol_specs(sym)
    cands = json.loads(Path(code_file).read_text(encoding="utf-8"))
    finalists: List[Dict[str, Any]] = []
    for c in cands:
        code_str = str(c["code_str"])
        smoke = smoke_test_rendered_strategy(code_str, symbol=sym)
        assert smoke["ok"] and smoke["violations"] == 0, f"Gate-0 failed for {c['candidate_id']}: {smoke}"
        rec = dict(c)
        rec["smoke"] = smoke
        finalists.append(rec)

    print(f"[EVAL CODE HOLDOUT] {sym} {fam_tag} | cands={len(finalists)} | Accel={accel_type} ({accel_name})", flush=True)
    backfill_tr = _evaluate_finalists_raw_holdout(sym, finalists, workers=n_workers)

    # For legacy strategies discovered on Weeks 1..210, also evaluate true 2021-2026 OOS (Weeks 211..300)
    if any(f.get("require_w211_oos") for f in finalists):
        sym_dir = resolve_symbol_vault_dir(sym)
        if sym_dir is None:
            raise FileNotFoundError(f"Cannot locate raw 10yr ticks for {sym}")
        ps = float(PIP_SIZES[sym])
        pip_val = float(PIP_VALUES_USD.get(sym.upper(), 10.0))
        comm_p, slip_p = get_friction_pips(sym)
        era_dir = sym_dir / "era_2021_2026"
        weeks = list(range(211, 301))
        chunks = [weeks[i : i + 10] for i in range(0, len(weeks), 10)]
        strat_codes = [(f["candidate_id"], f["code_str"]) for f in finalists]
        tasks = [(str(era_dir), ch, sym, ps, comm_p, slip_p, strat_codes) for ch in chunks]
        agg: Dict[str, Dict[str, Any]] = {
            f["candidate_id"]: {"p_base": [], "p_st": [], "sl_base": [], "sl_st": [], "t_risk": 0.0, "min_lot": 0.04, "max_lot": 0.50}
            for f in finalists
        }
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=mp.get_context("spawn")) as pool:
            for out in pool.map(_eval_holdout_chunk_task, tasks, chunksize=1):
                for cid, rec in out["results"].items():
                    agg[cid]["p_base"].extend(rec["p_base"])
                    agg[cid]["p_st"].extend(rec["p_st"])
                    agg[cid]["sl_base"].extend(rec.get("sl_base", []))
                    agg[cid]["sl_st"].extend(rec.get("sl_st", []))
                    if rec.get("t_risk", 0.0) > 0.0:
                        agg[cid]["t_risk"] = float(rec["t_risk"])
                        agg[cid]["min_lot"] = float(rec.get("min_lot", 0.04))
                        agg[cid]["max_lot"] = float(rec.get("max_lot", 0.50))

        yrs_211 = len(weeks) / 52.0
        for f in finalists:
            cid = f["candidate_id"]
            p_arr = np.asarray(agg[cid]["p_base"], dtype=np.float64)
            st_arr = np.asarray(agg[cid]["p_st"], dtype=np.float64)
            t_risk = float(agg[cid]["t_risk"])
            if t_risk > 0.0:
                sl_arr = np.asarray(agg[cid]["sl_base"], dtype=np.float64)
                sl_st_arr = np.asarray(agg[cid]["sl_st"], dtype=np.float64)
                min_l, max_l = float(agg[cid]["min_lot"]), float(agg[cid]["max_lot"])
                f["holdout_21_26_w211"] = compute_account_metrics(p_arr, sym, years=yrs_211, entry_sl_pips=sl_arr, target_risk_usd=t_risk, min_lot=min_l, max_lot=max_l)
                f["holdout_21_26_w211_stress"] = compute_account_metrics(st_arr, sym, years=yrs_211, entry_sl_pips=sl_st_arr, target_risk_usd=t_risk, min_lot=min_l, max_lot=max_l)
            else:
                f["holdout_21_26_w211"] = compute_account_metrics(p_arr, sym, years=yrs_211)
                f["holdout_21_26_w211_stress"] = compute_account_metrics(st_arr, sym, years=yrs_211)

            w211_tier, w211_viab = grade_dual_era_viability(
                f["holdout_15_19"], f["holdout_21_26_w211"],
                f["holdout_15_19_stress"], f["holdout_21_26_w211_stress"],
                stage="HOLDOUT",
            )
            f["std_holdout_tier"] = f["holdout_tier"]
            f["w211_oos_tier"] = w211_tier
            f["w211_oos_viability"] = w211_viab
            if f.get("require_w211_oos"):
                if f["std_holdout_tier"] in CERTIFIED_TIERS and w211_tier in CERTIFIED_TIERS:
                    f["holdout_tier"] = w211_tier
                else:
                    f["holdout_tier"] = "REJECTED"

    certified = [f for f in finalists if f.get("holdout_tier") in CERTIFIED_TIERS]
    for f in finalists:
        if f.get("holdout_tier") not in CERTIFIED_TIERS:
            f.pop("code_str", None)
            for tk in ("holdout_15_19_tr", "holdout_21_26_tr", "holdout_15_19_stress_tr", "holdout_21_26_stress_tr"):
                f.pop(tk, None)

    out_dir = Path(out_dir_str)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{sym.lower()}_{fam_tag.lower()}_report.json"
    report = {
        "symbol": sym,
        "family": fam_tag,
        "family_name": f"LEGACY_VALIDATION_{fam_tag}",
        "accel_type": accel_type,
        "accel_name": accel_name,
        "host_cpus": os.cpu_count() or 4,
        "tested_configs": len(finalists),
        "hope_seeds_count": len(finalists),
        "refined_survivors_count": len(finalists),
        "disc_survivors_count": len(finalists),
        "holdout_finalists_count": len(finalists),
        "certified_count": len(certified),
        "elapsed_s": round(time.time() - t0, 1),
        "top_disc_diagnostic": [],
        "top_positive_components": [],
        "backfill_fleet_tr": backfill_tr,
        "finalists": finalists,
    }
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[DONE EVAL CODE] {sym} {fam_tag} | certified={len(certified)}/{len(finalists)} | elapsed={report['elapsed_s']}s | saved={out_path}", flush=True)


def _run_multi_family_mode(
    sym: str,
    fam_tag: str,
    families_list: List[str],
    tfs: List[int],
    max_sp: float,
    max_holdout_finalists: int,
    n_workers: int,
    out_dir_str: str,
    t0: float,
    accel_type: str,
    accel_name: str,
    target_risk_usd: float,
) -> None:
    _ensure_symbol_specs(sym)
    is_macro = sym.upper() in MACRO_13_SYMBOLS
    _, _, _, def_min_lot, def_max_lot = _get_symbol_exec_params(sym)
    if is_macro:
        max_sp = float(DEFAULT_SPREAD_LIMITS.get(sym.upper(), max_sp))
    print(f"[MULTI-FAMILY START] {sym} {fam_tag} | fams={families_list} | risk={target_risk_usd} | Accel={accel_type} ({accel_name})", flush=True)
    tf_cache_seg: Dict[int, List[Dict[str, Any]]] = {tf_min: load_symbol_tf_segments(sym, tf_min) for tf_min in tfs}

    entry_refs = (
        "base", "candle_confirm", "wick_or_body", "prime_lon_ny",
        "h4_strict", "no_runaway_adx", "tight_spread_er_trend", "tight_spread_er_mr",
    )
    exit_profiles: List[Tuple[str, float, float, int, float, int]] = [
        ("ind_exit", 1.1, 2.6, 16, 75.0, 0),
        ("ind_exit", 1.3, 3.0, 22, 90.0, 0),
        ("fast_cut_ratchet", 1.0, 2.2, 12, 65.0, 1),
        ("fast_cut_ratchet", 1.2, 2.8, 18, 85.0, 0),
        ("ratchet_stale", 1.1, 2.2, 14, 75.0, 0),
        ("ratchet_stale", 1.2, 2.6, 18, 90.0, 0),
        ("be_ratchet", 1.1, 2.4, 16, 75.0, 0),
        ("be_ratchet", 1.3, 3.0, 22, 95.0, 0),
        ("chandelier_15", 1.1, 3.8, 26, 80.0, 0),
        ("chandelier_15", 1.3, 4.5, 32, 95.0, 0),
        ("chandelier_22", 1.2, 4.2, 28, 80.0, 0),
        ("trail_fast_cut", 1.1, 3.6, 24, 80.0, 0),
        ("trail_fast_cut", 1.3, 4.4, 30, 95.0, 0),
        ("tp_time", 1.1, 2.4, 16, 80.0, 0),
        ("tp_time", 1.4, 3.4, 26, 95.0, 0),
        ("tp_stale", 1.2, 2.6, 18, 85.0, 0),
    ]

    tested_configs = 0
    total_hope_seeds = 0
    refined_survivors_count = 0
    diag_pool: List[Dict[str, Any]] = []
    disc_survivors: List[Dict[str, Any]] = []

    for fam in families_list:
        fam = fam.strip().upper()
        if not fam:
            continue
        grid = build_family_grid(fam)
        fam_diag: List[Dict[str, Any]] = []
        tf_cache_ind: Dict[int, List[Dict[str, Any]]] = {}

        for tf_min in tfs:
            segments = tf_cache_seg[tf_min]
            inds = [precompute_family_indicators(fam, ctx) for ctx in segments]
            tf_cache_ind[tf_min] = inds
            eval_idxs = _tensor_prescreen_indices(fam, segments, inds, grid, max_sp, sym, accel_type, top_k=160) if len(grid) > 200 else list(range(len(grid)))

            for gi in eval_idxs:
                params = dict(grid[gi])
                if target_risk_usd > 0.0:
                    params["sizing_mode"] = "atr_norm"
                    params["target_risk_usd"] = float(target_risk_usd)
                tested_configs += 1
                seg_sigs = []
                tot_cnt = 0
                for ind in inds:
                    s, sl_a, tp_a, cnt = compute_family_signals(fam, ind, params, max_sp)
                    seg_sigs.append((s, sl_a, tp_a))
                    tot_cnt += cnt
                tot_bars_mf = sum(int(ctx["n"]) for ctx in segments)
                min_mf_cnt = (
                    (40 if fam.startswith(MODULAR_SWARM_PREFIXES) else 65) if tot_bars_mf >= 5000 else max(3, tot_bars_mf // 120)
                ) if is_macro else (40 if fam.startswith(MODULAR_SWARM_PREFIXES) else 65)
                if tot_cnt < min_mf_cnt:
                    continue
                roll_flat = int(params["roll_flat"]) if "roll_flat" in params else (1 if tf_min <= 30 else 0)
                ev = evaluate_ta_candidate(
                    segments,
                    seg_sigs,
                    max_spread=max_sp,
                    rollover_flat=roll_flat,
                    target_risk_usd=target_risk_usd,
                    min_lot=(def_min_lot if is_macro else 0.04),
                    max_lot=(def_max_lot if is_macro else 0.50),
                )
                rec: Dict[str, Any] = {
                    "candidate_id": f"{sym}_{fam}_M{tf_min}_{gi:04d}",
                    "symbol": sym,
                    "family": fam,
                    "family_name": FAMILY_NAMES.get(fam, fam),
                    "tf": tf_min,
                    "params": params,
                    "max_spread": max_sp,
                    "disc_tier": ev["tier"],
                    "disc_score": ev["score"],
                    "diag_score": ev["diag_score"],
                    "disc_viability": ev["viability"],
                    "disc_15_19": ev["seg_a"],
                    "disc_21_26": ev["seg_b"],
                    "disc_combined": ev["combined"],
                }
                if target_risk_usd > 0.0:
                    rec["sizing_mode"] = "atr_norm"
                    rec["target_risk_usd"] = float(target_risk_usd)
                if is_macro:
                    rec["min_lot"] = def_min_lot
                    rec["max_lot"] = def_max_lot
                if (
                    ev["tier"] != "REJECTED"
                    or (
                        ev["seg_a"]["ann_return_pct"] >= 0.45
                        and ev["seg_b"]["ann_return_pct"] >= 0.45
                        and ev["seg_a"]["pf"] >= 1.06
                        and ev["seg_b"]["pf"] >= 1.06
                        and min(ev["seg_a"]["calmar"], ev["seg_b"]["calmar"]) >= 0.48
                        and ev["combined"]["t"] >= 1.45
                        and ev["viability"].get("stress_both_pos")
                    )
                ):
                    rec["disc_ts"] = ev["trade_ts"]
                fam_diag.append(rec)
                diag_pool.append(rec)
                if ev["tier"] != "REJECTED":
                    rec_surv = dict(rec)
                    rec_surv["disc_ts"] = ev["trade_ts"]
                    disc_survivors.append(rec_surv)

        avg_bars_mf = sum(int(ctx["n"]) for segs in tf_cache_seg.values() for ctx in segs) / max(len(tf_cache_seg), 1)
        min_hope_tr_mf = (40 if avg_bars_mf >= 5000 else max(4, int(avg_bars_mf) // 120)) if is_macro else 40
        hope_candidates = [
            d for d in fam_diag
            if d["disc_15_19"]["net"] > 0.0
            and d["disc_21_26"]["net"] > 0.0
            and min(d["disc_15_19"]["pf"], d["disc_21_26"]["pf"]) >= 1.05
            and d["disc_combined"]["trades"] >= min_hope_tr_mf
        ]
        hope_candidates.sort(
            key=lambda x: (1 if x["disc_tier"] != "REJECTED" else 0, x["diag_score"], x["disc_combined"]["t"]),
            reverse=True,
        )
        hope_seeds: List[Dict[str, Any]] = []
        seen_seed_keys = set()
        for hc in hope_candidates:
            hp = hc["params"]
            sk = (hc["tf"], str(hp.get("mode") or hp.get("pa_mode") or hp.get("osc") or ""), str(hp.get("sess") or ""))
            if sk in seen_seed_keys:
                continue
            seen_seed_keys.add(sk)
            hope_seeds.append(hc)
            if len(hope_seeds) >= 6:
                break
        total_hope_seeds += len(hope_seeds)

        swing_exit_profiles: List[Tuple[str, float, float, int, float, int]] = [
            ("chandelier_22", 1.6, 4.2, 40, 72.0, -1),
            ("chandelier_22", 2.0, 5.4, 60, 72.0, -1),
            ("be_ratchet", 1.6, 3.8, 36, 72.0, -1),
            ("be_ratchet", 2.0, 4.8, 52, 72.0, -1),
            ("ind_exit", 1.6, 3.6, 36, 72.0, -1),
            ("ind_exit", 2.0, 4.6, 52, 72.0, -1),
            ("tp_time", 1.6, 3.8, 38, 72.0, -1),
            ("tp_time", 2.1, 5.2, 64, 72.0, -1),
        ]
        mr_exit_profiles: List[Tuple[str, float, float, int, float, int]] = [
            ("ind_exit", 1.4, 2.8, 22, 72.0, 0),
            ("ind_exit", 1.7, 3.4, 34, 72.0, -1),
            ("be_ratchet", 1.4, 2.8, 22, 72.0, 0),
            ("be_ratchet", 1.7, 3.4, 34, 72.0, -1),
            ("ratchet_stale", 1.4, 2.6, 20, 72.0, 0),
            ("tp_time", 1.5, 2.8, 24, 72.0, 0),
            ("tp_time", 1.8, 3.6, 38, 72.0, -1),
            ("chandelier_15", 1.5, 3.4, 28, 72.0, -1),
        ]
        active_exits = swing_exit_profiles if fam.startswith(SWING_EXIT_PREFIXES) else (mr_exit_profiles if fam.startswith(MR_EXIT_PREFIXES) else exit_profiles)
        min_ref_cnt = 38 if fam.startswith(MODULAR_SWARM_PREFIXES) else 55
        fam_entry_refs = (
            ("base", "candle_confirm", "wick_or_body", "prime_lon_ny", "h4_strict", "no_runaway_adx", "fri_cutoff_13", "d1_mr_guard")
            if fam.startswith(MODULAR_SWARM_PREFIXES)
            else entry_refs
        )
        fam_ref_surv = 0
        for hs in hope_seeds:
            tf_min = int(hs["tf"])
            segments = tf_cache_seg[tf_min]
            inds = tf_cache_ind[tf_min]
            base_p = dict(hs["params"])
            ri = 0
            for eref in fam_entry_refs:
                for ex_m, sl_m, tp_m, mh, r_usd, rf in active_exits:
                    ri += 1
                    tested_configs += 1
                    rp = dict(base_p)
                    rp["entry_ref"] = eref
                    rp["exit_mode"] = ex_m
                    rp["sl_m"] = sl_m
                    rp["tp_m"] = tp_m
                    rp["max_hold"] = mh
                    rp["risk_usd"] = r_usd
                    rp["roll_flat"] = rf
                    if target_risk_usd > 0.0:
                        rp["sizing_mode"] = "atr_norm"
                        rp["target_risk_usd"] = float(target_risk_usd)
                    seg_sigs = []
                    tot_cnt = 0
                    for ind in inds:
                        s, sl_a, tp_a, cnt = compute_family_signals(fam, ind, rp, max_sp)
                        seg_sigs.append((s, sl_a, tp_a))
                        tot_cnt += cnt
                    tot_bars_ref = sum(int(ctx["n"]) for ctx in segments)
                    min_ref_cnt_eff = (
                        min_ref_cnt if tot_bars_ref >= 5000 else max(3, tot_bars_ref // 120)
                    ) if is_macro else min_ref_cnt
                    if tot_cnt < min_ref_cnt_eff:
                        continue
                    ev = evaluate_ta_candidate(
                        segments,
                        seg_sigs,
                        max_spread=max_sp,
                        rollover_flat=rf,
                        target_risk_usd=target_risk_usd,
                        min_lot=(def_min_lot if is_macro else 0.04),
                        max_lot=(def_max_lot if is_macro else 0.50),
                    )
                    rec = {
                        "candidate_id": f"{sym}_{fam}_M{tf_min}_REF{ri:03d}",
                        "symbol": sym,
                        "family": fam,
                        "family_name": FAMILY_NAMES.get(fam, fam),
                        "tf": tf_min,
                        "params": rp,
                        "max_spread": max_sp,
                        "disc_tier": ev["tier"],
                        "disc_score": ev["score"],
                        "diag_score": ev["diag_score"],
                        "disc_viability": ev["viability"],
                        "disc_15_19": ev["seg_a"],
                        "disc_21_26": ev["seg_b"],
                        "disc_combined": ev["combined"],
                    }
                    if target_risk_usd > 0.0:
                        rec["sizing_mode"] = "atr_norm"
                        rec["target_risk_usd"] = float(target_risk_usd)
                    if is_macro:
                        rec["min_lot"] = def_min_lot
                        rec["max_lot"] = def_max_lot
                    if (
                        ev["tier"] != "REJECTED"
                        or (
                            ev["seg_a"]["ann_return_pct"] >= 0.45
                            and ev["seg_b"]["ann_return_pct"] >= 0.45
                            and ev["seg_a"]["pf"] >= 1.06
                            and ev["seg_b"]["pf"] >= 1.06
                            and min(ev["seg_a"]["calmar"], ev["seg_b"]["calmar"]) >= 0.48
                            and ev["combined"]["t"] >= 1.45
                            and ev["viability"].get("stress_both_pos")
                        )
                    ):
                        rec["disc_ts"] = ev["trade_ts"]
                    diag_pool.append(rec)
                    if ev["tier"] != "REJECTED":
                        fam_ref_surv += 1
                        refined_survivors_count += 1
                        rec_surv = dict(rec)
                        rec_surv["disc_ts"] = ev["trade_ts"]
                        disc_survivors.append(rec_surv)
        print(f"  [MF {fam}] hope_seeds={len(hope_seeds)} | ref_surv={fam_ref_surv} | total_disc_surv={len(disc_survivors)}", flush=True)

    diag_pool.sort(key=lambda x: (1 if x.get("disc_tier", "REJECTED") != "REJECTED" else 0, x["diag_score"]), reverse=True)
    top_positive_components: List[Dict[str, Any]] = []
    for c in diag_pool:
        if "disc_ts" not in c:
            continue
        if any(_sym_overlap_pct(c["disc_ts"], sel["disc_ts"]) >= 22.0 for sel in top_positive_components):
            continue
        top_positive_components.append(c)
        if len(top_positive_components) >= 28:
            break

    existing_disc_ts = _load_v5_existing_disc_ts(sym, tf_cache_seg)
    top_diag = [{k: v for k, v in d.items() if k != "disc_ts"} for d in diag_pool[:5]]
    disc_survivors.sort(key=lambda x: x["disc_score"], reverse=True)
    finalists = _select_fair_finalists(sym, disc_survivors, existing_disc_ts, max_holdout_finalists, per_fam_cap=3)

    print(f"[MULTI-FAMILY HOLDOUT] {sym} {fam_tag} | tested={tested_configs} | disc_surv={len(disc_survivors)} | pos_comps={len(top_positive_components)} | finalists={len(finalists)}", flush=True)
    backfill_tr = _evaluate_finalists_raw_holdout(sym, finalists, workers=n_workers)
    certified = [f for f in finalists if f.get("holdout_tier") in CERTIFIED_TIERS]
    for f in finalists:
        if f.get("holdout_tier") not in CERTIFIED_TIERS:
            f.pop("code_str", None)
            for tk in ("holdout_15_19_tr", "holdout_21_26_tr", "holdout_15_19_stress_tr", "holdout_21_26_stress_tr"):
                f.pop(tk, None)

    out_dir = Path(out_dir_str)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{sym.lower()}_{fam_tag.lower()}_report.json"
    report = {
        "symbol": sym,
        "family": fam_tag,
        "family_name": f"MULTI_FAMILY_{fam_tag}",
        "accel_type": accel_type,
        "accel_name": accel_name,
        "host_cpus": os.cpu_count() or 4,
        "tested_configs": tested_configs,
        "hope_seeds_count": total_hope_seeds,
        "refined_survivors_count": refined_survivors_count,
        "disc_survivors_count": len(disc_survivors),
        "holdout_finalists_count": len(finalists),
        "certified_count": len(certified),
        "elapsed_s": round(time.time() - t0, 1),
        "top_disc_diagnostic": top_diag,
        "top_positive_components": top_positive_components,
        "backfill_fleet_tr": backfill_tr,
        "finalists": finalists,
    }
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[DONE MULTI-FAMILY] {sym} {fam_tag} | certified={len(certified)}/{len(finalists)} | elapsed={report['elapsed_s']}s | saved={out_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 10-Year Intraday Discovery + Blind Raw-Tick Holdout for 1 symbol & 1 family.")
    parser.add_argument("--symbol", required=True)
    parser.add_argument("--family", required=True)
    parser.add_argument("--families", default="")
    parser.add_argument("--timeframes", default="15,30,45,60,120,180,240")
    parser.add_argument("--max-holdout-finalists", type=int, default=5)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--out-dir", default="/kaggle/working")
    parser.add_argument("--compose", action="store_true")
    parser.add_argument("--compose-v2", action="store_true")
    parser.add_argument("--compose-triad", action="store_true")
    parser.add_argument("--components-file", default="")
    parser.add_argument("--surgical-seeds-file", default="")
    parser.add_argument("--direct-candidates-file", default="")
    parser.add_argument("--eval-code-file", default="")
    parser.add_argument("--target-risk-usd", type=float, default=0.0)
    parser.add_argument("--report-key", default="")
    parser.add_argument("--exclude-comp-keys-file", default="")
    args = parser.parse_args()

    t0 = time.time()
    sym = args.symbol.upper()
    _ensure_symbol_specs(sym)
    is_macro = sym in MACRO_13_SYMBOLS
    _, _, _, def_min_lot, def_max_lot = _get_symbol_exec_params(sym)
    fam = args.family.upper()
    tfs = [int(x.strip()) for x in args.timeframes.split(",") if x.strip()]
    max_sp = float(DEFAULT_SPREAD_LIMITS.get(sym, 2.5))
    n_workers = min(max(1, int(args.workers)), os.cpu_count() or 4, 16)

    if any(t < 15 for t in tfs):
        ensure_disc_m5_cache(sym, workers=n_workers)
    accel_type, accel_name = _detect_accelerator()

    if args.compose:
        print(f"[MINER START] {sym} C01 (COMPOSITE) | Accel={accel_type} ({accel_name}) | risk_usd={args.target_risk_usd}", flush=True)
        _run_compose_mode(sym, args.components_file, args.max_holdout_finalists, n_workers, args.out_dir, t0, accel_type, accel_name, target_risk_usd=float(args.target_risk_usd), report_key=(args.report_key or "c01"), exclude_comp_keys_file=args.exclude_comp_keys_file)
        return
    if args.compose_v2:
        print(f"[MINER START] {sym} C01_V2 (COMPOSITE V2) | Accel={accel_type} ({accel_name}) | risk_usd={args.target_risk_usd}", flush=True)
        _run_compose_v2_mode(sym, args.components_file, args.max_holdout_finalists, n_workers, args.out_dir, t0, accel_type, accel_name, target_risk_usd=float(args.target_risk_usd), report_key=(args.report_key or "c01_v2"))
        return
    if args.compose_triad:
        print(f"[MINER START] {sym} C01_TRIAD (SE+TA COMPOSITE) | Accel={accel_type} ({accel_name})", flush=True)
        _run_compose_v2_mode(sym, args.components_file, args.max_holdout_finalists, n_workers, args.out_dir, t0, accel_type, accel_name, report_key="c01_triad")
        return
    if args.surgical_seeds_file:
        _run_surgical_seeds_mode(sym, fam, args.surgical_seeds_file, args.max_holdout_finalists, n_workers, args.out_dir, t0, accel_type, accel_name, target_risk_usd=float(args.target_risk_usd))
        return
    if args.direct_candidates_file:
        _run_direct_candidates_mode(sym, fam, args.direct_candidates_file, args.max_holdout_finalists, n_workers, args.out_dir, t0, accel_type, accel_name)
        return
    if args.eval_code_file:
        _run_eval_code_mode(sym, fam, args.eval_code_file, n_workers, args.out_dir, t0, accel_type, accel_name)
        return
    if args.families.strip():
        fams = [x.strip().upper() for x in args.families.split(",") if x.strip()]
        _run_multi_family_mode(sym, fam, fams, tfs, max_sp, args.max_holdout_finalists, n_workers, args.out_dir, t0, accel_type, accel_name, float(args.target_risk_usd))
        return

    print(f"[MINER START] {sym} {fam} ({FAMILY_NAMES.get(fam, fam)}) | Accel={accel_type} ({accel_name}) | TFs={tfs}", flush=True)

    grid = build_family_grid(fam)
    disc_survivors: List[Dict[str, Any]] = []
    diag_pool: List[Dict[str, Any]] = []
    tested_configs = 0
    tf_cache_seg: Dict[int, List[Dict[str, Any]]] = {}
    tf_cache_ind: Dict[int, List[Dict[str, Any]]] = {}

    for tf_min in tfs:
        segments = load_symbol_tf_segments(sym, tf_min)
        inds = [precompute_family_indicators(fam, ctx) for ctx in segments]
        tf_cache_seg[tf_min] = segments
        tf_cache_ind[tf_min] = inds

        if len(grid) > 200:
            eval_idxs = _tensor_prescreen_indices(fam, segments, inds, grid, max_sp, sym, accel_type, top_k=180)
        else:
            eval_idxs = list(range(len(grid)))

        tf_hits = 0
        for gi in eval_idxs:
            params = dict(grid[gi])
            if float(args.target_risk_usd) > 0.0:
                params["sizing_mode"] = "atr_norm"
                params["target_risk_usd"] = float(args.target_risk_usd)
            tested_configs += 1
            seg_sigs = []
            tot_cnt = 0
            for ind in inds:
                s, sl_a, tp_a, cnt = compute_family_signals(fam, ind, params, max_sp)
                seg_sigs.append((s, sl_a, tp_a))
                tot_cnt += cnt
            tot_bars_m = sum(int(ctx["n"]) for ctx in segments)
            min_m_cnt = (
                (40 if fam.startswith(MODULAR_SWARM_PREFIXES) else 70) if tot_bars_m >= 5000 else max(3, tot_bars_m // 120)
            ) if is_macro else (40 if fam.startswith(MODULAR_SWARM_PREFIXES) else 70)
            if tot_cnt < min_m_cnt:
                continue
            roll_flat = int(params["roll_flat"]) if "roll_flat" in params else (1 if tf_min <= 30 else 0)
            ev = evaluate_ta_candidate(
                segments,
                seg_sigs,
                max_spread=max_sp,
                rollover_flat=roll_flat,
                target_risk_usd=float(args.target_risk_usd),
                min_lot=(def_min_lot if is_macro else 0.04),
                max_lot=(def_max_lot if is_macro else 0.50),
            )
            rec = {
                "candidate_id": f"{sym}_{fam}_M{tf_min}_{gi:04d}",
                "symbol": sym,
                "family": fam,
                "family_name": FAMILY_NAMES.get(fam, fam),
                "tf": tf_min,
                "params": params,
                "max_spread": max_sp,
                "disc_tier": ev["tier"],
                "disc_score": ev["score"],
                "diag_score": ev["diag_score"],
                "disc_viability": ev["viability"],
                "disc_15_19": ev["seg_a"],
                "disc_21_26": ev["seg_b"],
                "disc_combined": ev["combined"],
            }
            if float(args.target_risk_usd) > 0.0:
                rec["sizing_mode"] = "atr_norm"
                rec["target_risk_usd"] = float(args.target_risk_usd)
            if is_macro:
                rec["min_lot"] = def_min_lot
                rec["max_lot"] = def_max_lot
            if (
                ev["seg_a"]["ann_return_pct"] >= 0.55
                and ev["seg_b"]["ann_return_pct"] >= 0.55
                and ev["seg_a"]["pf"] >= 1.08
                and ev["seg_b"]["pf"] >= 1.08
                and min(ev["seg_a"]["calmar"], ev["seg_b"]["calmar"]) >= 0.55
                and ev["combined"]["t"] >= 1.65
                and ev["viability"].get("stress_both_pos")
            ):
                rec["disc_ts"] = ev["trade_ts"]
            diag_pool.append(rec)
            if ev["tier"] != "REJECTED":
                tf_hits += 1
                rec_surv = dict(rec)
                rec_surv["disc_ts"] = ev["trade_ts"]
                disc_survivors.append(rec_surv)
        print(f"  [DISC M{tf_min}] grid={len(grid)} prescreened={len(eval_idxs)} | survivors={tf_hits}", flush=True)

    # Stage 2: Automated Causal "Hope -> Entry/Exit Refiner" (Discovery-only)
    avg_bars_m = sum(int(ctx["n"]) for segs in tf_cache_seg.values() for ctx in segs) / max(len(tf_cache_seg), 1)
    min_hope_tr_m = (40 if avg_bars_m >= 5000 else max(4, int(avg_bars_m) // 120)) if is_macro else 40
    hope_candidates = [
        d for d in diag_pool
        if d["disc_15_19"]["net"] > 0.0
        and d["disc_21_26"]["net"] > 0.0
        and min(d["disc_15_19"]["pf"], d["disc_21_26"]["pf"]) >= 1.05
        and d["disc_combined"]["trades"] >= min_hope_tr_m
    ]
    hope_candidates.sort(
        key=lambda x: (1 if x["disc_tier"] != "REJECTED" else 0, x["diag_score"], x["disc_combined"]["t"]),
        reverse=True,
    )
    hope_seeds: List[Dict[str, Any]] = []
    seen_seed_keys = set()
    for hc in hope_candidates:
        hp = hc["params"]
        sk = (hc["tf"], str(hp.get("mode") or hp.get("pa_mode") or hp.get("osc") or ""), str(hp.get("sess") or ""))
        if sk in seen_seed_keys:
            continue
        seen_seed_keys.add(sk)
        hope_seeds.append(hc)
        if len(hope_seeds) >= 8:
            break

    entry_refs = (
        "base", "candle_confirm", "wick_or_body", "prime_lon_ny", "london_focus",
        "h4_strict", "no_runaway_adx", "tight_spread_er_trend", "tight_spread_er_mr",
    )
    exit_profiles: List[Tuple[str, float, float, int, float, int]] = [
        ("ind_exit", 1.1, 2.6, 16, 75.0, 0),
        ("ind_exit", 1.2, 2.8, 18, 85.0, 1),
        ("ind_exit", 1.4, 3.2, 24, 95.0, 0),
        ("fast_cut_ratchet", 1.0, 2.2, 12, 65.0, 1),
        ("fast_cut_ratchet", 1.1, 2.5, 16, 80.0, 0),
        ("fast_cut_ratchet", 1.3, 3.0, 20, 95.0, 0),
        ("ratchet_stale", 1.1, 2.2, 14, 75.0, 0),
        ("ratchet_stale", 1.2, 2.6, 18, 90.0, 0),
        ("ratchet_stale", 1.1, 2.0, 12, 85.0, 1),
        ("be_ratchet", 1.1, 2.4, 16, 75.0, 0),
        ("be_ratchet", 1.3, 3.0, 22, 95.0, 0),
        ("be_ratchet", 1.2, 2.2, 14, 85.0, 1),
        ("chandelier_15", 1.1, 3.8, 26, 80.0, 0),
        ("chandelier_15", 1.3, 4.5, 32, 95.0, 0),
        ("chandelier_22", 1.2, 4.2, 28, 80.0, 0),
        ("chandelier_22", 1.4, 5.0, 36, 95.0, 0),
        ("trail_fast_cut", 1.1, 3.6, 24, 80.0, 0),
        ("trail_fast_cut", 1.3, 4.4, 30, 95.0, 0),
        ("tp_time", 1.1, 2.4, 16, 80.0, 0),
        ("tp_time", 1.3, 3.2, 24, 95.0, 0),
        ("tp_time", 1.5, 3.8, 30, 95.0, 0),
        ("tp_time", 1.1, 1.9, 12, 85.0, 1),
        ("tp_stale", 1.2, 2.6, 18, 85.0, 0),
        ("tp_stale", 1.4, 3.2, 24, 95.0, 0),
    ]

    swing_exit_profiles: List[Tuple[str, float, float, int, float, int]] = [
        ("chandelier_22", 1.6, 4.2, 40, 72.0, -1),
        ("chandelier_22", 2.0, 5.4, 60, 72.0, -1),
        ("be_ratchet", 1.6, 3.8, 36, 72.0, -1),
        ("be_ratchet", 2.0, 4.8, 52, 72.0, -1),
        ("ind_exit", 1.6, 3.6, 36, 72.0, -1),
        ("ind_exit", 2.0, 4.6, 52, 72.0, -1),
        ("tp_time", 1.6, 3.8, 38, 72.0, -1),
        ("tp_time", 2.1, 5.2, 64, 72.0, -1),
    ]
    mr_exit_profiles: List[Tuple[str, float, float, int, float, int]] = [
        ("ind_exit", 1.4, 2.8, 22, 72.0, 0),
        ("ind_exit", 1.7, 3.4, 34, 72.0, -1),
        ("be_ratchet", 1.4, 2.8, 22, 72.0, 0),
        ("be_ratchet", 1.7, 3.4, 34, 72.0, -1),
        ("ratchet_stale", 1.4, 2.6, 20, 72.0, 0),
        ("tp_time", 1.5, 2.8, 24, 72.0, 0),
        ("tp_time", 1.8, 3.6, 38, 72.0, -1),
        ("chandelier_15", 1.5, 3.4, 28, 72.0, -1),
    ]
    active_exits = swing_exit_profiles if fam.startswith(SWING_EXIT_PREFIXES) else (mr_exit_profiles if fam.startswith(MR_EXIT_PREFIXES) else exit_profiles)

    refined_survivors_count = 0
    for hs in hope_seeds:
        tf_min = int(hs["tf"])
        segments = tf_cache_seg[tf_min]
        inds = tf_cache_ind[tf_min]
        base_p = dict(hs["params"])
        ri = 0
        for eref in entry_refs:
            for ex_m, sl_m, tp_m, mh, r_usd, rf in active_exits:
                ri += 1
                tested_configs += 1
                rp = dict(base_p)
                rp["entry_ref"] = eref
                rp["exit_mode"] = ex_m
                rp["sl_m"] = sl_m
                rp["tp_m"] = tp_m
                rp["max_hold"] = mh
                rp["risk_usd"] = r_usd
                rp["roll_flat"] = rf
                if float(args.target_risk_usd) > 0.0:
                    rp["sizing_mode"] = "atr_norm"
                    rp["target_risk_usd"] = float(args.target_risk_usd)
                seg_sigs = []
                tot_cnt = 0
                for ind in inds:
                    s, sl_a, tp_a, cnt = compute_family_signals(fam, ind, rp, max_sp)
                    seg_sigs.append((s, sl_a, tp_a))
                    tot_cnt += cnt
                tot_bars_r = sum(int(ctx["n"]) for ctx in segments)
                min_r_cnt = (
                    (38 if fam.startswith(MODULAR_SWARM_PREFIXES) else 55) if tot_bars_r >= 5000 else max(3, tot_bars_r // 120)
                ) if is_macro else (38 if fam.startswith(MODULAR_SWARM_PREFIXES) else 55)
                if tot_cnt < min_r_cnt:
                    continue
                ev = evaluate_ta_candidate(
                    segments,
                    seg_sigs,
                    max_spread=max_sp,
                    rollover_flat=rf,
                    target_risk_usd=float(args.target_risk_usd),
                    min_lot=(def_min_lot if is_macro else 0.04),
                    max_lot=(def_max_lot if is_macro else 0.50),
                )
                rec = {
                    "candidate_id": f"{sym}_{fam}_M{tf_min}_REF{ri:03d}",
                    "symbol": sym,
                    "family": fam,
                    "family_name": FAMILY_NAMES.get(fam, fam),
                    "tf": tf_min,
                    "params": rp,
                    "max_spread": max_sp,
                    "disc_tier": ev["tier"],
                    "disc_score": ev["score"],
                    "diag_score": ev["diag_score"],
                    "disc_viability": ev["viability"],
                    "disc_15_19": ev["seg_a"],
                    "disc_21_26": ev["seg_b"],
                    "disc_combined": ev["combined"],
                }
                if float(args.target_risk_usd) > 0.0:
                    rec["sizing_mode"] = "atr_norm"
                    rec["target_risk_usd"] = float(args.target_risk_usd)
                if is_macro:
                    rec["min_lot"] = def_min_lot
                    rec["max_lot"] = def_max_lot
                if (
                    ev["seg_a"]["ann_return_pct"] >= 0.45
                    and ev["seg_b"]["ann_return_pct"] >= 0.45
                    and ev["seg_a"]["pf"] >= 1.06
                    and ev["seg_b"]["pf"] >= 1.06
                    and min(ev["seg_a"]["calmar"], ev["seg_b"]["calmar"]) >= 0.48
                    and ev["combined"]["t"] >= 1.45
                    and ev["viability"].get("stress_both_pos")
                ):
                    rec["disc_ts"] = ev["trade_ts"]
                diag_pool.append(rec)
                if ev["tier"] != "REJECTED":
                    refined_survivors_count += 1
                    rec_surv = dict(rec)
                    rec_surv["disc_ts"] = ev["trade_ts"]
                    disc_survivors.append(rec_surv)

    print(f"  [HOPE REFINER] seeds={len(hope_seeds)} | refined_survivors={refined_survivors_count} | total_disc_surv={len(disc_survivors)}", flush=True)

    diag_pool.sort(key=lambda x: x["diag_score"], reverse=True)
    top_positive_components: List[Dict[str, Any]] = []
    for c in diag_pool:
        if "disc_ts" not in c:
            continue
        if any(_sym_overlap_pct(c["disc_ts"], sel["disc_ts"]) >= 25.0 for sel in top_positive_components):
            continue
        top_positive_components.append(c)
        if len(top_positive_components) >= 4:
            break

    existing_disc_ts = _load_v5_existing_disc_ts(sym, tf_cache_seg)
    top_diag = [{k: v for k, v in d.items() if k != "disc_ts"} for d in diag_pool[:5]]
    if top_diag:
        d0 = top_diag[0]
        print(
            f"  [TOP DIAG] {d0['candidate_id']} [{d0['disc_tier']}] | "
            f"15-19={d0['disc_15_19']['ann_return_pct']:+.2f}%/yr DD={d0['disc_15_19']['max_dd_pct']:.2f}% Cal={d0['disc_15_19']['calmar']:.2f} ({d0['disc_15_19']['trades']}t) | "
            f"21-26={d0['disc_21_26']['ann_return_pct']:+.2f}%/yr DD={d0['disc_21_26']['max_dd_pct']:.2f}% Cal={d0['disc_21_26']['calmar']:.2f} ({d0['disc_21_26']['trades']}t) | "
            f"fail={d0['disc_viability'].get('fail_reasons', [])}",
            flush=True,
        )

    disc_survivors.sort(key=lambda x: x["disc_score"], reverse=True)
    finalists: List[Dict[str, Any]] = []
    for cand in disc_survivors:
        if any(_sym_overlap_pct(cand["disc_ts"], ex_ts) >= 42.0 for ex_ts in existing_disc_ts):
            continue
        if any(_sym_overlap_pct(cand["disc_ts"], sel["disc_ts"]) >= 35.0 for sel in finalists):
            continue
        code_str = render_standalone_strategy(cand)
        smoke = smoke_test_rendered_strategy(code_str, symbol=sym)
        if not smoke["ok"]:
            print(f"  [GATE-0 FAIL] {cand['candidate_id']} smoke={smoke}", flush=True)
            continue
        cand["code_str"] = code_str
        cand["smoke"] = smoke
        finalists.append(cand)
        if len(finalists) >= args.max_holdout_finalists:
            break

    print(f"[STAGE 2 HOLDOUT] {sym} {fam} | disc_pool={len(disc_survivors)} | gate0_finalists={len(finalists)}", flush=True)
    backfill_tr = _evaluate_finalists_raw_holdout(sym, finalists, workers=n_workers)

    certified = [f for f in finalists if f.get("holdout_tier") in CERTIFIED_TIERS]
    for f in finalists:
        h15 = f.get("holdout_15_19", {})
        h21 = f.get("holdout_21_26", {})
        hv = f.get("holdout_viability", {})
        print(
            f"  [{f.get('holdout_tier', 'N/A'):<19}] {f['candidate_id']} | "
            f"Comb={hv.get('comb_ann_return_pct', 0.0):+.2f}%/yr WorstDD={hv.get('worst_dd_pct', 0.0):.2f}% Calmar={hv.get('worst_calmar', 0.0):.2f} | "
            f"15-19: {h15.get('ann_return_pct', 0.0):+.2f}%/yr DD={h15.get('max_dd_pct', 0.0):.2f}% PF={h15.get('pf', 0.0):.2f} ({h15.get('trades', 0)}t) | "
            f"21-26: {h21.get('ann_return_pct', 0.0):+.2f}%/yr DD={h21.get('max_dd_pct', 0.0):.2f}% PF={h21.get('pf', 0.0):.2f} ({h21.get('trades', 0)}t)",
            flush=True,
        )

    for f in finalists:
        if f.get("holdout_tier") not in CERTIFIED_TIERS:
            f.pop("code_str", None)
            for tk in ("holdout_15_19_tr", "holdout_21_26_tr", "holdout_15_19_stress_tr", "holdout_21_26_stress_tr"):
                f.pop(tk, None)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{sym.lower()}_{fam.lower()}_report.json"
    report = {
        "symbol": sym,
        "family": fam,
        "family_name": FAMILY_NAMES.get(fam, fam),
        "accel_type": accel_type,
        "accel_name": accel_name,
        "host_cpus": os.cpu_count() or 4,
        "grid_size_per_tf": len(grid),
        "tested_configs": tested_configs,
        "hope_seeds_count": len(hope_seeds),
        "refined_survivors_count": refined_survivors_count,
        "disc_survivors_count": len(disc_survivors),
        "holdout_finalists_count": len(finalists),
        "certified_count": len(certified),
        "elapsed_s": round(time.time() - t0, 1),
        "top_disc_diagnostic": top_diag,
        "top_positive_components": top_positive_components,
        "backfill_fleet_tr": backfill_tr,
        "finalists": finalists,
    }
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[DONE] {sym} {fam} | certified={len(certified)}/{len(finalists)} | elapsed={report['elapsed_s']}s | saved={out_path}", flush=True)


if __name__ == "__main__":
    main()
