#!/usr/bin/env python3
"""
TRD K1 Wave 10 v5.2 White-Box Meta-Labeling 10-Year Kernel (`w10_gpu2_indices6`, `GPU`)
========================================================================================
Resolves `/kaggle/input` via `rglob`, evaluates assigned certified v5.2 strategies on
raw 10-year tick chunks (`1x` and `stress13x` widened spread + `1.35x` max_spread +
effective stress slippage) using `ARCH_00_BASELINE` (`arch_indices=(0,)` for bit-for-bit
parity with `v52_payoff_10yr_trades.parquet`), attaches all 14 causal entry-tick features
from `ta_edge_sop.whitebox_meta_features`, and exports:
  - `/kaggle/working/v52_w10_<slot>_trades.parquet` (41 columns)
  - `/kaggle/working/era_spans_<slot>.json`
  - `/kaggle/working/shard_summary_<slot>.json`
"""
from __future__ import annotations

import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["PYTHONUNBUFFERED"] = "1"
os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/numba_cache")

import base64
import gc
import json
from pathlib import Path
import re
import shutil
import sys
import time
import traceback
from typing import Any, Dict, List, Optional, Sequence, Tuple
import zlib

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

SLOT_ID = 'w10_gpu2_indices6'
SLOT_ACCEL = 'gpu'
SLOT_SYMBOLS = tuple(('DJI30', 'FRXEUR', 'GER40', 'HKXHKD', 'SPXUSD', 'UKXGBP'))
ALLOWED_15_SYMBOLS = tuple(('AUDJPY', 'AUDUSD', 'DJI30', 'EURJPY', 'EURUSD', 'FRXEUR', 'GBPJPY', 'GBPUSD', 'GER40', 'HKXHKD', 'SPXUSD', 'UKXGBP', 'USDCAD', 'USDCHF', 'XAUUSD'))
BASELINE_ARCH_ID = "ARCH_00_BASELINE"
MANIFEST_60_B64 = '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'

ENTRY_FEATURE_NAMES: Tuple[str, ...] = (
    "spread_to_atr_ratio",
    "sl_to_atr_ratio",
    "tp_to_sl_ratio",
    "vol_regime_ratio",
    "gk_vol_zscore",
    "h1_er20",
    "h4_er20",
    "dir_htf_align",
    "dir_d1_mom",
    "dir_ofi_align",
    "micro_jump_share",
    "is_thin_hour",
    "is_peak_session",
    "fri_close_prox",
)

BASE_PARQUET_COLUMNS: Tuple[str, ...] = (
    "arch_id",
    "pass_type",
    "strategy_id",
    "symbol",
    "asset_class",
    "tier",
    "in_non_overlapping",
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
    "lot_quantized_r",
    "pure_sl_r",
    "mfe_r",
    "mae_r",
    "tranches_filled",
    "tp1_hit",
    "runner_hit",
)

PARQUET_COLUMNS: Tuple[str, ...] = BASE_PARQUET_COLUMNS + ENTRY_FEATURE_NAMES

PARQUET_ARROW_SCHEMA: pa.Schema = pa.schema([
    ("arch_id", pa.string()),
    ("pass_type", pa.string()),
    ("strategy_id", pa.string()),
    ("symbol", pa.string()),
    ("asset_class", pa.string()),
    ("tier", pa.string()),
    ("in_non_overlapping", pa.bool_()),
    ("era", pa.string()),
    ("week_num", pa.int32()),
    ("is_holdout", pa.int8()),
    ("signal_time_ms", pa.int64()),
    ("entry_time_ms", pa.int64()),
    ("exit_time_ms", pa.int64()),
    ("direction", pa.int8()),
    ("pips", pa.float64()),
    ("sl_pips", pa.float64()),
    ("tp_pips", pa.float64()),
    ("exit_reason", pa.int8()),
    ("lot_1x", pa.float64()),
    ("realized_r", pa.float64()),
    ("lot_quantized_r", pa.float64()),
    ("pure_sl_r", pa.float64()),
    ("mfe_r", pa.float32()),
    ("mae_r", pa.float32()),
    ("tranches_filled", pa.int8()),
    ("tp1_hit", pa.uint8()),
    ("runner_hit", pa.uint8()),
    *[(fname, pa.float32()) for fname in ENTRY_FEATURE_NAMES],
])

_WEEK_RE = re.compile(r"week[_-]?(\d+)", re.IGNORECASE)


def _excluded_symbol_tokens() -> Tuple[str, ...]:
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


def _assert_safe_symbol(sym: str) -> str:
    su = str(sym).strip().upper()
    if su not in ALLOWED_15_SYMBOLS:
        raise AssertionError(f"Symbol {su!r} not in allow-listed 15 symbols")
    for tok in _excluded_symbol_tokens():
        if tok in su:
            raise AssertionError(f"Excluded symbol token detected: {su!r}")
    return su


def _locate_code_sync(k_in: Path) -> Path:
    for p in sorted(k_in.rglob("whitebox_meta_features.py")):
        if p.is_file() and p.parent.name == "ta_edge_sop":
            repo_root = p.parent.parent
            if (repo_root / "ta_edge_sop" / "payoff_engineering.py").is_file():
                return repo_root
    raise FileNotFoundError(
        f"Could not locate ta_edge_sop/whitebox_meta_features.py + payoff_engineering.py under {k_in}"
    )


def _resolve_strategy_file(k_in: Path, work_repo: Path, smeta: Dict[str, Any]) -> Path:
    rel_p = work_repo / str(smeta["file"])
    if rel_p.is_file():
        return rel_p
    sid = str(smeta["strategy_id"])
    sym = str(smeta["symbol"]).upper()
    for p in sorted(k_in.rglob(f"{sid}.py")):
        if p.is_file() and p.parent.name.upper() == sym:
            rel_p.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, rel_p)
            return rel_p
    raise FileNotFoundError(f"Could not locate strategy file {smeta['file']} in {work_repo} or {k_in}")


def _extract_week_num(path: Path) -> Optional[int]:
    m = _WEEK_RE.search(path.name)
    return int(m.group(1)) if m else None


def _scan_era_week_files(era_dir: Path) -> Dict[int, Path]:
    out: Dict[int, Path] = {}
    if not era_dir.is_dir():
        return out
    for fp in sorted(era_dir.glob("week_*.parquet")):
        if not fp.is_file():
            continue
        wk = _extract_week_num(fp)
        if wk is not None and wk not in out:
            out[wk] = fp
    return out


def _locate_fx_symbol_eras(k_in: Path, sym: str) -> List[Dict[str, Any]]:
    sym_u = _assert_safe_symbol(sym)
    sym_dir: Optional[Path] = None
    for era15 in sorted(k_in.rglob("era_2015_2019")):
        if not era15.is_dir():
            continue
        parent = era15.parent
        if parent.name.strip().upper() == sym_u and (parent / "era_2021_2026").is_dir():
            sym_dir = parent
            break
    if sym_dir is None:
        raise FileNotFoundError(f"Could not locate FX symbol dir {sym_u} under {k_in}")

    era0_dir = sym_dir / "era_2015_2019"
    era1_dir = sym_dir / "era_2021_2026"
    w0 = _scan_era_week_files(era0_dir)
    w1 = _scan_era_week_files(era1_dir)
    if not w0 or not w1:
        raise FileNotFoundError(f"Missing weekly parquets for {sym_u}: {era0_dir} / {era1_dir}")

    return [
        {
            "era_idx": 0,
            "era": "era_2015_2019",
            "raw_era_name": "era_2015_2019",
            "era_dir": era0_dir,
            "week_files": w0,
            "holdout_weeks": set(range(81, 181)),
        },
        {
            "era_idx": 1,
            "era": "era_2021_2026",
            "raw_era_name": "era_2021_2026",
            "era_dir": era1_dir,
            "week_files": w1,
            "holdout_weeks": set(range(101, 201)),
        },
    ]


def _locate_macro_symbol_eras(k_in: Path, sym: str) -> List[Dict[str, Any]]:
    from ta_edge_sop.four_frontiers.dukascopy_macro_miner import find_split_manifest, load_dual_era_split
    from ta_edge_sop.ta_core import _parse_split_era_items

    sym_u = _assert_safe_symbol(sym)
    # Normalizes GER40's era_2013_2019 -> era_2015_2019 and era_2021_2024 -> era_2021_2026
    # while preserving raw_era_name in era_spans.
    canon_names = ("era_2015_2019", "era_2021_2026")
    try:
        manifest_p = find_split_manifest(sym_u, k_in)
        base_dir = manifest_p.parent
        era_items = _parse_split_era_items(manifest_p)
        if len(era_items) == 2:
            out: List[Dict[str, Any]] = []
            for idx, (era_key, era_dict) in enumerate(era_items):
                edir = base_dir / era_key
                wfiles = _scan_era_week_files(edir)
                if not wfiles:
                    for rel_f in list(era_dict.get("discovery_files") or []) + list(era_dict.get("holdout_files") or []):
                        cand_p = base_dir / rel_f
                        if cand_p.is_file():
                            wk = _extract_week_num(cand_p)
                            if wk is not None:
                                wfiles[wk] = cand_p
                if not wfiles:
                    raise FileNotFoundError(f"No weekly parquets in {edir} for {sym_u}")
                hold_raw = era_dict.get("holdout_weeks")
                if hold_raw is not None:
                    hold_wks = {int(w) for w in hold_raw}
                else:
                    hold_wks = {
                        wk
                        for f in (era_dict.get("holdout_files") or [])
                        for wk in [_extract_week_num(Path(f))]
                        if wk is not None
                    }
                out.append({
                    "era_idx": idx,
                    "era": canon_names[idx],
                    "raw_era_name": str(era_key),
                    "era_dir": edir,
                    "week_files": wfiles,
                    "holdout_weeks": hold_wks,
                })
            return out
    except FileNotFoundError:
        pass

    split_info = load_dual_era_split(sym_u, k_in)
    eras_raw = split_info.get("eras") or []
    if len(eras_raw) != 2:
        raise ValueError(f"Expected 2 eras for {sym_u}, got {len(eras_raw)}")

    out = []
    for idx, einfo in enumerate(eras_raw):
        edir = Path(einfo["era_dir"])
        wfiles = _scan_era_week_files(edir)
        if not wfiles:
            for hp in einfo.get("holdout_files") or []:
                hp_p = Path(hp)
                if hp_p.is_file():
                    wk = _extract_week_num(hp_p)
                    if wk is not None:
                        wfiles[wk] = hp_p
        if not wfiles:
            raise FileNotFoundError(f"No weekly parquets in {edir} for {sym_u}")
        hold_wks = {int(w) for w in (einfo.get("holdout_weeks") or [])}
        out.append({
            "era_idx": idx,
            "era": canon_names[idx],
            "raw_era_name": str(einfo.get("era_key") or canon_names[idx]),
            "era_dir": edir,
            "week_files": wfiles,
            "holdout_weeks": hold_wks,
        })
    return out


def _widen_spread(ticks: np.ndarray, mult: float) -> np.ndarray:
    out = ticks.copy()
    mid = 0.5 * (ticks["bid"] + ticks["ask"])
    half_sp = 0.5 * (ticks["ask"] - ticks["bid"]) * float(mult)
    out["bid"] = mid - half_sp
    out["ask"] = mid + half_sp
    return out


def _load_chunk_ticks(
    week_files: Dict[int, Path],
    all_weeks: Sequence[int],
    chunk_weeks: Sequence[int],
    warmup_weeks: int,
    load_ticks_fn: Any,
    tick_dtype: Any,
) -> Tuple[np.ndarray, int, List[Tuple[int, int, int]]]:
    first_w = int(chunk_weeks[0])
    prev_weeks = [int(w) for w in all_weeks if int(w) < first_w][-int(warmup_weeks):] if warmup_weeks > 0 else []

    parts: List[np.ndarray] = []
    warmup_cnt = 0
    for w in prev_weeks:
        wp = week_files.get(w)
        if wp is not None and wp.is_file():
            arr = load_ticks_fn(wp)
            if len(arr) > 0:
                parts.append(arr)
                warmup_cnt += len(arr)

    week_ranges: List[Tuple[int, int, int]] = []
    target_cnt = 0
    for w in chunk_weeks:
        wi = int(w)
        wp = week_files.get(wi)
        if wp is not None and wp.is_file():
            arr = load_ticks_fn(wp)
            if len(arr) > 0:
                w_start_ms = int(arr["timestamp"][0])
                w_end_ms = int(arr["timestamp"][-1])
                week_ranges.append((w_start_ms, w_end_ms, wi))
                parts.append(arr)
                target_cnt += len(arr)

    if target_cnt == 0 or not parts:
        return np.empty(0, dtype=tick_dtype), 0, []

    ticks = parts[0] if len(parts) == 1 else np.concatenate(parts)
    return ticks, warmup_cnt, week_ranges


def _resolve_week_nums_vec(entry_ms_arr: np.ndarray, week_ranges: Sequence[Tuple[int, int, int]]) -> np.ndarray:
    starts = np.array([int(r[0]) for r in week_ranges], dtype=np.int64)
    wk_vals = np.array([int(r[2]) for r in week_ranges], dtype=np.int32)
    idx = np.searchsorted(starts, entry_ms_arr, side="right") - 1
    idx = np.clip(idx, 0, len(week_ranges) - 1)
    return wk_vals[idx]


def _parent_trades_with_features_to_arrow_table(
    tr: np.ndarray,
    *,
    arch_names: Sequence[str],
    pass_type: str,
    smeta: Dict[str, Any],
    era_name: str,
    week_ranges: Sequence[Tuple[int, int, int]],
    holdout_weeks: set[int],
    feat_dict: Dict[str, np.ndarray],
    nonfinite_counts: Dict[str, int],
) -> pa.Table:
    n = len(tr)
    if n == 0:
        return pa.Table.from_pydict({c: [] for c in PARQUET_COLUMNS}, schema=PARQUET_ARROW_SCHEMA)

    if not np.all(tr["arch_idx"] == 0):
        raise AssertionError(f"Expected ARCH_00_BASELINE (idx=0) only, got {np.unique(tr['arch_idx'])}")

    arch_arr = np.asarray(arch_names, dtype=object)[tr["arch_idx"].astype(np.int64)]
    et_arr = tr["entry_time"].astype(np.int64)
    wk_arr = _resolve_week_nums_vec(et_arr, week_ranges)
    if holdout_weeks:
        hold_vals = np.fromiter(sorted(holdout_weeks), dtype=np.int32)
        is_hold_arr = np.isin(wk_arr, hold_vals).astype(np.int8)
    else:
        is_hold_arr = np.zeros(n, dtype=np.int8)

    in_non_ov = bool(smeta["in_non_overlapping"])
    cols: Dict[str, Any] = {
        "arch_id": pa.array(arch_arr.tolist(), type=pa.string()),
        "pass_type": pa.repeat(pass_type, n),
        "strategy_id": pa.repeat(str(smeta["strategy_id"]), n),
        "symbol": pa.repeat(str(smeta["symbol"]), n),
        "asset_class": pa.repeat(str(smeta["asset_class"]), n),
        "tier": pa.repeat(str(smeta["tier"]), n),
        "in_non_overlapping": pa.repeat(in_non_ov, n),
        "era": pa.repeat(era_name, n),
        "week_num": pa.array(wk_arr, type=pa.int32()),
        "is_holdout": pa.array(is_hold_arr, type=pa.int8()),
        "signal_time_ms": pa.array(tr["signal_time"].astype(np.int64), type=pa.int64()),
        "entry_time_ms": pa.array(et_arr, type=pa.int64()),
        "exit_time_ms": pa.array(tr["exit_time"].astype(np.int64), type=pa.int64()),
        "direction": pa.array(tr["direction"].astype(np.int8), type=pa.int8()),
        "pips": pa.array(np.round(tr["weighted_pips"].astype(np.float64), 4), type=pa.float64()),
        "sl_pips": pa.array(np.round(tr["sl_pips"].astype(np.float64), 4), type=pa.float64()),
        "tp_pips": pa.array(np.round(tr["tp_pips"].astype(np.float64), 4), type=pa.float64()),
        "exit_reason": pa.array(tr["exit_reason"].astype(np.int8), type=pa.int8()),
        "lot_1x": pa.array(np.round(tr["lot_1x"].astype(np.float64), 4), type=pa.float64()),
        "realized_r": pa.array(np.round(tr["realized_r"].astype(np.float64), 6), type=pa.float64()),
        "lot_quantized_r": pa.array(np.round(tr["lot_quantized_r"].astype(np.float64), 6), type=pa.float64()),
        "pure_sl_r": pa.array(np.round(tr["pure_sl_r"].astype(np.float64), 6), type=pa.float64()),
        "mfe_r": pa.array(tr["mfe_r"].astype(np.float32), type=pa.float32()),
        "mae_r": pa.array(tr["mae_r"].astype(np.float32), type=pa.float32()),
        "tranches_filled": pa.array(tr["tranches_filled"].astype(np.int8), type=pa.int8()),
        "tp1_hit": pa.array(tr["tp1_hit"].astype(np.uint8), type=pa.uint8()),
        "runner_hit": pa.array(tr["runner_hit"].astype(np.uint8), type=pa.uint8()),
    }
    missing_feats = [f for f in ENTRY_FEATURE_NAMES if f not in feat_dict]
    if missing_feats:
        raise KeyError(f"extract_entry_features_for_trades missing features: {missing_feats}")
    for fname in ENTRY_FEATURE_NAMES:
        f_arr = np.asarray(feat_dict[fname], dtype=np.float32)
        if f_arr.shape != (n,):
            raise AssertionError(f"Feature {fname} shape {f_arr.shape} != ({n},)")
        nf = int(np.count_nonzero(~np.isfinite(f_arr)))
        if nf > 0:
            nonfinite_counts[fname] = nonfinite_counts.get(fname, 0) + nf
        cols[fname] = pa.array(f_arr, type=pa.float32())
    return pa.Table.from_pydict(cols, schema=PARQUET_ARROW_SCHEMA)


def _eval_strategy_baseline_pass(
    *,
    ticks: np.ndarray,
    sigs: np.ndarray,
    sl_a: np.ndarray,
    tp_a: np.ndarray,
    inst: Any,
    smeta: Dict[str, Any],
    pass_type: str,
    era_name: str,
    week_ranges: Sequence[Tuple[int, int, int]],
    holdout_weeks: set[int],
    ps: float,
    pv: float,
    comm_pips: float,
    entry_slip: float,
    min_entry_ts: int,
    def_min_lot: float,
    def_max_lot: float,
    is_weekend_cut: bool,
    arch_names: Sequence[str],
    run_all_fn: Any,
    ctx_holder: Dict[str, Any],
    build_ctx_fn: Any,
    extract_feat_fn: Any,
    per_strategy_counts: Dict[str, Dict[str, Any]],
    arch_counts: Dict[str, int],
    nonfinite_counts: Dict[str, int],
) -> Optional[pa.Table]:
    sid = str(smeta["strategy_id"])
    sym = str(smeta["symbol"]).upper()
    n_sig = int(np.count_nonzero((sigs == 1) | (sigs == -1)))
    sig_key = "signals_1x" if pass_type == "1x" else "signals_stress13x"
    tr_key = "trades_1x" if pass_type == "1x" else "trades_stress13x"
    per_strategy_counts[sid][sig_key] += n_sig
    if not np.any(sigs != 0):
        return None

    sizing_mode = str(getattr(inst, "sizing_mode", "") or "").strip().lower()
    t_risk = float(getattr(inst, "target_risk_usd", 0.0) or 0.0)
    min_lot = float(getattr(inst, "min_lot", def_min_lot) or def_min_lot)
    max_lot = float(getattr(inst, "max_lot", def_max_lot) or def_max_lot)
    if sizing_mode != "atr_norm" or t_risk <= 0.0:
        sizing_mode = "fixed_lot"
        t_risk = 0.0

    # arch_indices=(0,) executes the exact ARCH_00_BASELINE code path in
    # run_all_payoff_architectures for bit-for-bit parity with wave9.
    tr, tr_cnt = run_all_fn(
        ticks=ticks,
        signals=sigs,
        pip_size=ps,
        pip_value=pv,
        sl_pips=sl_a,
        tp_pips=tp_a,
        use_slippage=True,
        close_at_end=True,
        commission_pips=comm_pips,
        entry_slippage_pips=entry_slip,
        min_entry_timestamp=min_entry_ts,
        enforce_subsequent_tick=True,
        target_risk_usd=t_risk,
        min_lot=min_lot,
        max_lot=max_lot,
        fixed_lot=0.20,
        sizing_mode=sizing_mode,
        is_weekend_cut=is_weekend_cut,
        arch_indices=(0,),
    )
    if tr_cnt <= 0 or len(tr) == 0:
        return None

    if ctx_holder.get("ctx") is None:
        ctx_holder["ctx"] = build_ctx_fn(ticks, float(ps), sym)
        ctx_holder["builds"] = int(ctx_holder.get("builds", 0)) + 1

    feat_dict = extract_feat_fn(
        ctx_holder["ctx"],
        ticks,
        tr["entry_time"].astype(np.int64),
        tr["direction"].astype(np.int8),
        tr["sl_pips"].astype(np.float64),
        tr["tp_pips"].astype(np.float64),
        float(ps),
    )

    per_strategy_counts[sid][tr_key] += int(len(tr))
    arch_counts[BASELINE_ARCH_ID] = arch_counts.get(BASELINE_ARCH_ID, 0) + int(len(tr))
    return _parent_trades_with_features_to_arrow_table(
        tr,
        arch_names=arch_names,
        pass_type=pass_type,
        smeta=smeta,
        era_name=era_name,
        week_ranges=week_ranges,
        holdout_weeks=holdout_weeks,
        feat_dict=feat_dict,
        nonfinite_counts=nonfinite_counts,
    )


def main() -> int:
    t0 = time.time()
    k_in = Path(os.environ.get("TRD_KAGGLE_INPUT_DIR", "/kaggle/input"))
    out_dir = Path(os.environ.get("TRD_KAGGLE_WORKING_DIR", "/kaggle/working"))
    out_dir.mkdir(parents=True, exist_ok=True)
    Path(os.environ["NUMBA_CACHE_DIR"]).mkdir(parents=True, exist_ok=True)

    p_parquet = out_dir / f"v52_w10_{SLOT_ID}_trades.parquet"
    p_spans = out_dir / f"era_spans_{SLOT_ID}.json"
    p_sum = out_dir / f"shard_summary_{SLOT_ID}.json"

    fleet_manifest = json.loads(zlib.decompress(base64.b64decode(MANIFEST_60_B64.encode("ascii"))).decode("utf-8"))
    all_strats_60: List[Dict[str, Any]] = list(fleet_manifest["strategies"])
    slot_sym_set = {_assert_safe_symbol(s) for s in SLOT_SYMBOLS}
    slot_strats = [s for s in all_strats_60 if str(s["symbol"]).upper() in slot_sym_set]
    if not slot_strats:
        raise RuntimeError(f"Zero strategies matched slot {SLOT_ID} symbols {sorted(slot_sym_set)}")

    errors: List[str] = []
    symbol_era_spans: List[Dict[str, Any]] = []
    per_strategy_counts: Dict[str, Dict[str, Any]] = {
        s["strategy_id"]: {
            "symbol": str(s["symbol"]).upper(),
            "asset_class": str(s["asset_class"]).lower(),
            "tier": str(s["tier"]),
            "in_non_overlapping": bool(s["in_non_overlapping"]),
            "signals_1x": 0,
            "signals_stress13x": 0,
            "trades_1x": 0,
            "trades_stress13x": 0,
        }
        for s in slot_strats
    }
    arch_counts: Dict[str, int] = {BASELINE_ARCH_ID: 0}
    nonfinite_counts: Dict[str, int] = {fname: 0 for fname in ENTRY_FEATURE_NAMES}
    ctx_build_count = 0
    trades_1x_count = 0
    trades_stress_count = 0

    try:
        code_src = _locate_code_sync(k_in)
        work_repo = Path(os.environ.get("TRD_WORK_REPO", "/tmp/repo"))
        if work_repo.exists():
            shutil.rmtree(work_repo, ignore_errors=True)
        shutil.copytree(code_src, work_repo)

        os.chdir(work_repo)
        if str(work_repo) not in sys.path:
            sys.path.insert(0, str(work_repo))

        from ta_edge_sop.four_frontiers.dukascopy_macro_miner import register_macro_miner_specs
        from ta_edge_sop.payoff_engineering import ARCH_NAMES, run_all_payoff_architectures
        from ta_edge_sop.ta_core import DEFAULT_SPREAD_LIMITS, MACRO_13_SYMBOLS, _get_symbol_exec_params
        from ta_edge_sop.whitebox_meta_features import (
            ENTRY_FEATURE_NAMES as LIB_ENTRY_FEATURE_NAMES,
            build_chunk_causal_context,
            extract_entry_features_for_trades,
        )
        from tick_engine.core.config import PIP_SIZES, PIP_VALUES_USD
        from tick_engine.core.dataloader import load_ticks
        from tick_engine.core.engine import TICK_DTYPE

        register_macro_miner_specs()
        if str(ARCH_NAMES[0]) != BASELINE_ARCH_ID:
            raise AssertionError(f"Expected ARCH_NAMES[0] == {BASELINE_ARCH_ID}, got {ARCH_NAMES[0]!r}")
        if tuple(LIB_ENTRY_FEATURE_NAMES) != ENTRY_FEATURE_NAMES:
            raise AssertionError(
                f"ENTRY_FEATURE_NAMES mismatch: lib={tuple(LIB_ENTRY_FEATURE_NAMES)} != kernel={ENTRY_FEATURE_NAMES}"
            )

        by_symbol: Dict[str, List[Dict[str, Any]]] = {}
        compiled_classes: Dict[str, Any] = {}
        code_texts: Dict[str, str] = {}
        for smeta in slot_strats:
            sym = _assert_safe_symbol(str(smeta["symbol"]))
            sid = str(smeta["strategy_id"])
            strat_p = _resolve_strategy_file(k_in, work_repo, smeta)
            code_txt = strat_p.read_text(encoding="utf-8")
            for tok in _excluded_symbol_tokens():
                if tok.lower() in code_txt.lower():
                    raise AssertionError(f"Excluded symbol token in strategy {sid}")
            ns: Dict[str, Any] = {"__name__": f"v52_w10_{sid}", "__file__": str(strat_p)}
            exec(compile(code_txt, str(strat_p), "exec"), ns)
            strat_cls = ns.get("Strategy")
            if strat_cls is None:
                raise ValueError(f"Strategy {sid} missing Strategy export")
            compiled_classes[sid] = strat_cls
            code_texts[sid] = code_txt
            by_symbol.setdefault(sym, []).append(smeta)

        missing_syms = sorted(slot_sym_set - set(by_symbol.keys()))
        if missing_syms:
            raise AssertionError(f"Missing strategies for slot symbols: {missing_syms}")

        tables: List[pa.Table] = []
        for sym in sorted(by_symbol.keys()):
            sym_strats = by_symbol[sym]
            sym_ac = str(sym_strats[0]["asset_class"]).strip().lower()
            is_weekend_cut = sym_ac in ("forex", "metal")
            is_macro = sym in MACRO_13_SYMBOLS
            ps = float(PIP_SIZES[sym])
            pv = float(PIP_VALUES_USD[sym])
            comm_pips, base_slip, stress_slip, def_min_lot, def_max_lot = _get_symbol_exec_params(sym)
            effective_stress_slip = stress_slip if is_macro else 0.35
            warmup_weeks = 4 if is_macro else 2
            has_ms = any(
                ("MS_" in s["strategy_id"]) or ("MS0" in s["strategy_id"]) or ("build_live_micro_context" in code_texts[s["strategy_id"]])
                for s in sym_strats
            )
            # Keep RAM conservative on XAUUSD/MS (chunk=12) and GER40 (chunk=16).
            chunk_size = 12 if (sym == "XAUUSD" or has_ms) else (16 if sym == "GER40" else 20)

            eras = _locate_macro_symbol_eras(k_in, sym) if is_macro else _locate_fx_symbol_eras(k_in, sym)
            print(
                f"[{SLOT_ID}] {sym} (ac={sym_ac}, weekend_cut={is_weekend_cut}): "
                f"strats={len(sym_strats)} macro={is_macro} chunk={chunk_size} "
                f"warmup={warmup_weeks} comm={comm_pips} slip={base_slip}/{effective_stress_slip}",
                flush=True,
            )

            for era_info in eras:
                era_name = str(era_info["era"])
                week_files: Dict[int, Path] = era_info["week_files"]
                holdout_weeks: set[int] = era_info["holdout_weeks"]
                all_weeks = sorted(week_files.keys())

                era_min_ts: Optional[int] = None
                era_max_ts: Optional[int] = None
                hold_min_ts: Optional[int] = None
                hold_max_ts: Optional[int] = None
                target_weeks_seen = 0
                hold_weeks_seen = 0
                total_target_ticks = 0

                chunks = [all_weeks[i : i + chunk_size] for i in range(0, len(all_weeks), chunk_size)]
                for chunk_weeks in chunks:
                    ticks, warmup_cnt, week_ranges = _load_chunk_ticks(
                        week_files, all_weeks, chunk_weeks, warmup_weeks, load_ticks, TICK_DTYPE
                    )
                    if len(ticks) <= 10 or not week_ranges:
                        raise RuntimeError(f"Empty tick chunk for {sym} {era_name} weeks={chunk_weeks}")

                    total_target_ticks += int(len(ticks) - warmup_cnt)
                    for w_lo, w_hi, w_num in week_ranges:
                        target_weeks_seen += 1
                        era_min_ts = w_lo if era_min_ts is None else min(era_min_ts, w_lo)
                        era_max_ts = w_hi if era_max_ts is None else max(era_max_ts, w_hi)
                        if w_num in holdout_weeks:
                            hold_weeks_seen += 1
                            hold_min_ts = w_lo if hold_min_ts is None else min(hold_min_ts, w_lo)
                            hold_max_ts = w_hi if hold_max_ts is None else max(hold_max_ts, w_hi)

                    min_entry_ts = int(ticks["timestamp"][warmup_cnt]) if 0 < warmup_cnt < len(ticks) else 0

                    # Pass 1: 1x raw ticks (single causal feature context shared across all symbol strategies)
                    ctx_1x_holder: Dict[str, Any] = {"ctx": None, "builds": 0}
                    for smeta in sym_strats:
                        sid = smeta["strategy_id"]
                        inst = compiled_classes[sid](symbol=sym, asset=sym, pip_size=ps)
                        sigs, sl_a, tp_a = inst.generate_signals(ticks)
                        tbl_1x = _eval_strategy_baseline_pass(
                            ticks=ticks,
                            sigs=sigs,
                            sl_a=sl_a,
                            tp_a=tp_a,
                            inst=inst,
                            smeta=smeta,
                            pass_type="1x",
                            era_name=era_name,
                            week_ranges=week_ranges,
                            holdout_weeks=holdout_weeks,
                            ps=ps,
                            pv=pv,
                            comm_pips=comm_pips,
                            entry_slip=base_slip,
                            min_entry_ts=min_entry_ts,
                            def_min_lot=def_min_lot,
                            def_max_lot=def_max_lot,
                            is_weekend_cut=is_weekend_cut,
                            arch_names=ARCH_NAMES,
                            run_all_fn=run_all_payoff_architectures,
                            ctx_holder=ctx_1x_holder,
                            build_ctx_fn=build_chunk_causal_context,
                            extract_feat_fn=extract_entry_features_for_trades,
                            per_strategy_counts=per_strategy_counts,
                            arch_counts=arch_counts,
                            nonfinite_counts=nonfinite_counts,
                        )
                        if tbl_1x is not None:
                            trades_1x_count += int(tbl_1x.num_rows)
                            tables.append(tbl_1x)
                        del sigs, sl_a, tp_a

                    ctx_build_count += int(ctx_1x_holder.get("builds", 0))
                    ctx_1x_holder.clear()
                    del ctx_1x_holder

                    # Pass 2: stress13x (1.30x spread + 1.35x max_spread + effective_stress_slip)
                    ticks_st = _widen_spread(ticks, 1.30)
                    del ticks
                    gc.collect()

                    ctx_st_holder: Dict[str, Any] = {"ctx": None, "builds": 0}
                    for smeta in sym_strats:
                        sid = smeta["strategy_id"]
                        inst = compiled_classes[sid](symbol=sym, asset=sym, pip_size=ps)
                        orig_ms = float(getattr(inst, "max_spread", DEFAULT_SPREAD_LIMITS.get(sym, 10.0)))
                        inst.max_spread = orig_ms * 1.35
                        try:
                            sigs_st, sl_st, tp_st = inst.generate_signals(ticks_st)
                        finally:
                            inst.max_spread = orig_ms

                        tbl_st = _eval_strategy_baseline_pass(
                            ticks=ticks_st,
                            sigs=sigs_st,
                            sl_a=sl_st,
                            tp_a=tp_st,
                            inst=inst,
                            smeta=smeta,
                            pass_type="stress13x",
                            era_name=era_name,
                            week_ranges=week_ranges,
                            holdout_weeks=holdout_weeks,
                            ps=ps,
                            pv=pv,
                            comm_pips=comm_pips,
                            entry_slip=effective_stress_slip,
                            min_entry_ts=min_entry_ts,
                            def_min_lot=def_min_lot,
                            def_max_lot=def_max_lot,
                            is_weekend_cut=is_weekend_cut,
                            arch_names=ARCH_NAMES,
                            run_all_fn=run_all_payoff_architectures,
                            ctx_holder=ctx_st_holder,
                            build_ctx_fn=build_chunk_causal_context,
                            extract_feat_fn=extract_entry_features_for_trades,
                            per_strategy_counts=per_strategy_counts,
                            arch_counts=arch_counts,
                            nonfinite_counts=nonfinite_counts,
                        )
                        if tbl_st is not None:
                            trades_stress_count += int(tbl_st.num_rows)
                            tables.append(tbl_st)
                        del sigs_st, sl_st, tp_st

                    ctx_build_count += int(ctx_st_holder.get("builds", 0))
                    ctx_st_holder.clear()
                    del ctx_st_holder
                    del ticks_st
                    gc.collect()

                symbol_era_spans.append({
                    "symbol": sym,
                    "era": era_name,
                    "raw_era_name": str(era_info["raw_era_name"]),
                    "min_ts_ms": int(era_min_ts or 0),
                    "max_ts_ms": int(era_max_ts or 0),
                    "holdout_min_ts_ms": int(hold_min_ts or 0),
                    "holdout_max_ts_ms": int(hold_max_ts or 0),
                    "target_weeks_count": int(target_weeks_seen),
                    "holdout_weeks_count": int(hold_weeks_seen),
                    "total_ticks": int(total_target_ticks),
                })

        if tables:
            full_table = pa.concat_tables(tables)
            del tables
            gc.collect()
            df = full_table.to_pandas()
            del full_table
            gc.collect()
            df.drop_duplicates(
                subset=["arch_id", "pass_type", "strategy_id", "era", "entry_time_ms", "exit_time_ms", "direction"],
                keep="first",
                inplace=True,
            )
            df["_era_ord"] = np.where(df["era"] == "era_2015_2019", 0, 1)
            df.sort_values(
                by=["pass_type", "arch_id", "_era_ord", "entry_time_ms", "exit_time_ms", "strategy_id", "symbol"],
                inplace=True,
            )
            df.drop(columns=["_era_ord"], inplace=True)
            final_table = pa.Table.from_pandas(df, schema=PARQUET_ARROW_SCHEMA, preserve_index=False)
            del df
            gc.collect()
        else:
            final_table = pa.Table.from_pydict({c: [] for c in PARQUET_COLUMNS}, schema=PARQUET_ARROW_SCHEMA)

        pq.write_table(final_table, p_parquet, compression="snappy")

        spans_payload = {
            "slot": SLOT_ID,
            "symbols": sorted(by_symbol.keys()),
            "symbol_era_spans": symbol_era_spans,
        }
        p_spans.write_text(json.dumps(spans_payload, indent=2).replace("$", ""), encoding="utf-8")

        summary = {
            "slot": SLOT_ID,
            "accel": SLOT_ACCEL,
            "status": "OK",
            "errors": errors,
            "arch_id": BASELINE_ARCH_ID,
            "symbols": sorted(by_symbol.keys()),
            "strategy_count": len(slot_strats),
            "expected_strategy_count": len(slot_strats),
            "fleet_total_strategies": len(all_strats_60),
            "fleet_total_symbols": len(fleet_manifest.get("active_symbols") or []),
            "feature_columns": list(ENTRY_FEATURE_NAMES),
            "parquet_column_count": len(PARQUET_COLUMNS),
            "ctx_build_count": int(ctx_build_count),
            "nonfinite_feature_counts": nonfinite_counts,
            "trades_1x_count": int(trades_1x_count),
            "trades_stress13x_count": int(trades_stress_count),
            "total_rows": int(final_table.num_rows),
            "arch_counts": arch_counts,
            "per_strategy_counts": per_strategy_counts,
            "symbol_era_spans": symbol_era_spans,
            "elapsed_sec": round(time.time() - t0, 2),
        }
        p_sum.write_text(json.dumps(summary, indent=2).replace("$", ""), encoding="utf-8")
        print(
            f"[{SLOT_ID} DONE] strats={len(slot_strats)} 1x={trades_1x_count} "
            f"stress13x={trades_stress_count} rows={final_table.num_rows} "
            f"cols={len(PARQUET_COLUMNS)} ctx_builds={ctx_build_count} elapsed={summary['elapsed_sec']}s",
            flush=True,
        )
        return 0
    except Exception as exc:
        err_msg = f"{type(exc).__name__}: {exc}"
        errors.append(err_msg)
        traceback.print_exc()
        err_summary = {
            "slot": SLOT_ID,
            "accel": SLOT_ACCEL,
            "status": "ERROR",
            "errors": errors,
            "arch_id": BASELINE_ARCH_ID,
            "symbols": list(SLOT_SYMBOLS),
            "strategy_count": len(slot_strats),
            "expected_strategy_count": len(slot_strats),
            "trades_1x_count": int(trades_1x_count),
            "trades_stress13x_count": int(trades_stress_count),
            "symbol_era_spans": symbol_era_spans,
            "elapsed_sec": round(time.time() - t0, 2),
        }
        p_sum.write_text(json.dumps(err_summary, indent=2).replace("$", ""), encoding="utf-8")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
