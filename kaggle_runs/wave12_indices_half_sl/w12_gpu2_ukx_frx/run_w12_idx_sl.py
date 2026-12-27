#!/usr/bin/env python3
"""
TRD K1 Wave 12 Tick-Exact Index Tight-SL Variant Kernel (`w12_gpu2_ukx_frx`, `GPU`)
=====================================================================================
Resolves `/kaggle/input` via `rglob`, decodes exact embedded local strategy sources
(`STRAT_SOURCES_19_B64`) with SHA256 verification (zero dependence on stale copies in
`code-sync`), runs `inst.generate_signals(ticks)` ONCE per `(chunk, strategy, pass_type)`
and `build_chunk_causal_context(ticks, float(ps), sym)` lazily ONCE per `(chunk, pass_type)`,
then fans into all 5 Numba tick-exact `SL_VARIANTS` keeping `tp_a` untouched.

Outputs in `/kaggle/working`:
  - `w12_idx_sl_<slot>_trades.parquet` (41 columns, zstd compression)
  - `era_spans_<slot>.json`
  - `slot_summary.json`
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
import hashlib
import json
import math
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

SLOT_ID = 'w12_gpu2_ukx_frx'
SLOT_ACCEL = 'gpu'
SLOT_SYMBOLS = tuple(('UKXGBP', 'FRXEUR'))
INDICES_6_SYMBOLS = tuple(('DJI30', 'FRXEUR', 'GER40', 'HKXHKD', 'SPXUSD', 'UKXGBP'))
SL_VARIANTS = tuple((('IDX_SL_100_BASE', 1.0, 1.0), ('IDX_SL_050_TRUE1R', 0.5, 2.0), ('IDX_SL_050_CAP2', 0.5, 1.0), ('IDX_SL_060_TRUE1R', 0.6, 1.6666666666666667), ('IDX_SL_070_TRUE1R', 0.7, 1.4285714285714286)))
MANIFEST_19_IDX_B64 = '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'
STRAT_SOURCES_19_B64 = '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'

CANON_ERAS: Tuple[str, str] = ("era_2015_2019", "era_2021_2026")
PARQUET_COMPRESSION: str = "zstd"
EXPECTED_RISK_USD: float = 75.0
_FORBIDDEN_CURRENCY_CHAR: str = chr(36)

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
    if su not in INDICES_6_SYMBOLS:
        raise AssertionError(f"Symbol {su!r} not in allow-listed 6 Index symbols")
    for tok in _excluded_symbol_tokens():
        if tok in su:
            raise AssertionError(f"Excluded symbol token detected: {su!r}")
    return su


def _decode_b64_zlib(blob: str) -> Any:
    return json.loads(zlib.decompress(base64.b64decode(blob.encode("ascii"))).decode("utf-8"))


def _locate_code_sync(k_in: Path) -> Path:
    for p in sorted(k_in.rglob("whitebox_meta_features.py")):
        if p.is_file() and p.parent.name == "ta_edge_sop":
            repo_root = p.parent.parent
            if (repo_root / "ta_edge_sop" / "payoff_engineering.py").is_file():
                return repo_root
    raise FileNotFoundError(
        f"Could not locate ta_edge_sop/whitebox_meta_features.py + payoff_engineering.py under {k_in}"
    )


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


def _locate_macro_symbol_eras(k_in: Path, sym: str) -> List[Dict[str, Any]]:
    from ta_edge_sop.four_frontiers.dukascopy_macro_miner import find_split_manifest, load_dual_era_split
    from ta_edge_sop.ta_core import _parse_split_era_items

    sym_u = _assert_safe_symbol(sym)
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
                    "era": CANON_ERAS[idx],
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
            "era": CANON_ERAS[idx],
            "raw_era_name": str(einfo.get("era_key") or CANON_ERAS[idx]),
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


def _scale_sl_input(sl_a: Any, sl_mult: float) -> Any:
    """Safely scales positive SL values (scalar or 1D ndarray) by sl_mult."""
    m = float(sl_mult)
    if m == 1.0:
        return sl_a
    if np.ndim(sl_a) == 0:
        val = float(sl_a)
        return (val * m) if (math.isfinite(val) and val > 0.0) else val
    arr = np.asarray(sl_a, dtype=np.float64)
    return np.where(arr > 0.0, arr * m, arr)


def _active_scaled_sl_stats(sigs: np.ndarray, sl_scaled: Any) -> Tuple[Optional[float], int]:
    """Returns (min_positive_sl, count_below_5pip_floor) on active entry signals."""
    active_mask = (sigs == 1) | (sigs == -1)
    if not bool(np.any(active_mask)):
        return None, 0
    if np.ndim(sl_scaled) == 0:
        val = float(sl_scaled)
        if math.isfinite(val) and val > 0.0:
            return val, (int(np.count_nonzero(active_mask)) if val < 5.0 else 0)
        return None, 0
    arr = np.asarray(sl_scaled, dtype=np.float64)
    pos = arr[active_mask]
    pos = pos[np.isfinite(pos) & (pos > 0.0)]
    if pos.size == 0:
        return None, 0
    return float(np.min(pos)), int(np.count_nonzero(pos < 5.0))


def _update_min_opt(mapping: Dict[str, Optional[float]], key: str, val: Optional[float]) -> None:
    if val is None:
        return
    prev = mapping.get(key)
    if prev is None or val < prev:
        mapping[key] = float(val)


def _parent_trades_with_features_to_arrow_table(
    tr: np.ndarray,
    *,
    variant_id: str,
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
        raise AssertionError(f"Expected arch_idx==0 only for {variant_id}, got {np.unique(tr['arch_idx'])}")

    et_arr = tr["entry_time"].astype(np.int64)
    wk_arr = _resolve_week_nums_vec(et_arr, week_ranges)
    if holdout_weeks:
        hold_vals = np.fromiter(sorted(holdout_weeks), dtype=np.int32)
        is_hold_arr = np.isin(wk_arr, hold_vals).astype(np.int8)
    else:
        is_hold_arr = np.zeros(n, dtype=np.int8)

    in_non_ov = bool(smeta["in_non_overlapping"])
    cols: Dict[str, Any] = {
        "arch_id": pa.repeat(str(variant_id), n),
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


def _eval_strategy_sl_variants_pass(
    *,
    ticks: np.ndarray,
    sigs: np.ndarray,
    sl_a: Any,
    tp_a: Any,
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
    run_all_fn: Any,
    ctx_holder: Dict[str, Any],
    build_ctx_fn: Any,
    extract_feat_fn: Any,
    per_strategy_counts: Dict[str, Dict[str, Any]],
    per_strategy_variant_counts: Dict[str, Dict[str, Dict[str, int]]],
    variant_counts: Dict[str, int],
    min_scaled_sl_by_variant: Dict[str, Optional[float]],
    min_scaled_sl_by_sym_variant: Dict[str, Optional[float]],
    floor5_hits_by_variant: Dict[str, int],
    nonfinite_counts: Dict[str, int],
    sl_variants: Sequence[Tuple[str, float, float]] = SL_VARIANTS,
) -> List[pa.Table]:
    sid = str(smeta["strategy_id"])
    sym = str(smeta["symbol"]).upper()
    n_sig = int(np.count_nonzero((sigs == 1) | (sigs == -1)))
    sig_key = "signals_1x" if pass_type == "1x" else "signals_stress13x"
    tr_key = "trades_1x" if pass_type == "1x" else "trades_stress13x"
    per_strategy_counts[sid][sig_key] += n_sig
    if not np.any(sigs != 0):
        return []

    sizing_mode = str(getattr(inst, "sizing_mode", "") or "").strip().lower()
    t_risk = float(getattr(inst, "target_risk_usd", 0.0) or 0.0)
    min_lot = float(getattr(inst, "min_lot", def_min_lot) or def_min_lot)
    max_lot = float(getattr(inst, "max_lot", def_max_lot) or def_max_lot)
    if sizing_mode != "atr_norm" or t_risk != EXPECTED_RISK_USD:
        raise AssertionError(
            f"{sid}: expected atr_norm @ {EXPECTED_RISK_USD}, got sizing_mode={sizing_mode!r}, target_risk_usd={t_risk!r}"
        )

    out_tables: List[pa.Table] = []
    for variant_id, sl_mult, max_lot_mult in sl_variants:
        sl_v = _scale_sl_input(sl_a, sl_mult)
        min_sl_v, floor5_v = _active_scaled_sl_stats(sigs, sl_v)
        _update_min_opt(min_scaled_sl_by_variant, variant_id, min_sl_v)
        _update_min_opt(min_scaled_sl_by_sym_variant, f"{sym}__{variant_id}", min_sl_v)
        floor5_hits_by_variant[variant_id] = floor5_hits_by_variant.get(variant_id, 0) + int(floor5_v)

        max_lot_v = float(max_lot) * float(max_lot_mult)
        tr, tr_cnt = run_all_fn(
            ticks=ticks,
            signals=sigs,
            pip_size=ps,
            pip_value=pv,
            sl_pips=sl_v,
            tp_pips=tp_a,
            use_slippage=True,
            close_at_end=True,
            commission_pips=comm_pips,
            entry_slippage_pips=entry_slip,
            min_entry_timestamp=min_entry_ts,
            enforce_subsequent_tick=True,
            target_risk_usd=t_risk,
            min_lot=min_lot,
            max_lot=max_lot_v,
            fixed_lot=0.20,
            sizing_mode=sizing_mode,
            is_weekend_cut=is_weekend_cut,
            arch_indices=(0,),
        )
        if tr_cnt <= 0 or len(tr) == 0:
            continue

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

        nrows = int(len(tr))
        per_strategy_counts[sid][tr_key] += nrows
        per_strategy_variant_counts[sid][variant_id][pass_type] += nrows
        variant_counts[variant_id] = variant_counts.get(variant_id, 0) + nrows
        out_tables.append(
            _parent_trades_with_features_to_arrow_table(
                tr,
                variant_id=variant_id,
                pass_type=pass_type,
                smeta=smeta,
                era_name=era_name,
                week_ranges=week_ranges,
                holdout_weeks=holdout_weeks,
                feat_dict=feat_dict,
                nonfinite_counts=nonfinite_counts,
            )
        )
    return out_tables


def _write_json_clean(path: Path, payload: Any) -> None:
    text = json.dumps(payload, indent=2).replace(_FORBIDDEN_CURRENCY_CHAR, "")
    path.write_text(text, encoding="utf-8")


def main() -> int:
    t0 = time.time()
    k_in = Path(os.environ.get("TRD_KAGGLE_INPUT_DIR", "/kaggle/input"))
    out_dir = Path(os.environ.get("TRD_KAGGLE_WORKING_DIR", "/kaggle/working"))
    out_dir.mkdir(parents=True, exist_ok=True)
    Path(os.environ["NUMBA_CACHE_DIR"]).mkdir(parents=True, exist_ok=True)

    p_parquet = out_dir / f"w12_idx_sl_{SLOT_ID}_trades.parquet"
    p_spans = out_dir / f"era_spans_{SLOT_ID}.json"
    p_sum = out_dir / "slot_summary.json"

    manifest_19 = _decode_b64_zlib(MANIFEST_19_IDX_B64)
    sources_by_sid = _decode_b64_zlib(STRAT_SOURCES_19_B64)
    all_strats_19: List[Dict[str, Any]] = list(manifest_19["strategies"])
    slot_sym_set = {_assert_safe_symbol(s) for s in SLOT_SYMBOLS}
    slot_strats = [s for s in all_strats_19 if str(s["symbol"]).upper() in slot_sym_set]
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
            "sha256": str(s["sha256"]),
            "signals_1x": 0,
            "signals_stress13x": 0,
            "trades_1x": 0,
            "trades_stress13x": 0,
        }
        for s in slot_strats
    }
    per_strategy_variant_counts: Dict[str, Dict[str, Dict[str, int]]] = {
        s["strategy_id"]: {vid: {"1x": 0, "stress13x": 0} for vid, _, _ in SL_VARIANTS}
        for s in slot_strats
    }
    variant_counts: Dict[str, int] = {vid: 0 for vid, _, _ in SL_VARIANTS}
    min_scaled_sl_by_variant: Dict[str, Optional[float]] = {vid: None for vid, _, _ in SL_VARIANTS}
    min_scaled_sl_by_sym_variant: Dict[str, Optional[float]] = {}
    floor5_hits_by_variant: Dict[str, int] = {vid: 0 for vid, _, _ in SL_VARIANTS}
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
        if str(ARCH_NAMES[0]) != "ARCH_00_BASELINE":
            raise AssertionError(f"Expected ARCH_NAMES[0] == ARCH_00_BASELINE, got {ARCH_NAMES[0]!r}")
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
            if sid not in sources_by_sid:
                raise KeyError(f"Embedded strategy source missing for {sid}")
            code_txt = str(sources_by_sid[sid])
            raw_bytes = code_txt.encode("utf-8")
            got_sha = hashlib.sha256(raw_bytes).hexdigest()
            exp_sha = str(smeta["sha256"])
            if got_sha != exp_sha:
                raise AssertionError(f"SHA256 mismatch for embedded strategy {sid}: {got_sha} != {exp_sha}")
            for tok in _excluded_symbol_tokens():
                if tok.lower() in code_txt.lower():
                    raise AssertionError(f"Excluded symbol token in strategy {sid}")
            if _FORBIDDEN_CURRENCY_CHAR in code_txt:
                raise AssertionError(f"Forbidden bare currency symbol in strategy {sid}")

            # Persist exact embedded source into work_repo so no stale code-sync copy is ever touched.
            dst_p = work_repo / str(smeta["file"])
            dst_p.parent.mkdir(parents=True, exist_ok=True)
            dst_p.write_bytes(raw_bytes)

            ns: Dict[str, Any] = {"__name__": f"v52_w12_{sid}", "__file__": str(dst_p)}
            exec(compile(code_txt, str(dst_p), "exec"), ns)
            strat_cls = ns.get("Strategy")
            if strat_cls is None:
                raise ValueError(f"Strategy {sid} missing Strategy export")
            probe_inst = strat_cls(symbol=sym, asset=sym, pip_size=float(PIP_SIZES[sym]))
            if str(getattr(probe_inst, "sizing_mode", "") or "").strip().lower() != "atr_norm":
                raise AssertionError(f"{sid}: embedded strategy sizing_mode != atr_norm")
            if float(getattr(probe_inst, "target_risk_usd", -1.0) or -1.0) != EXPECTED_RISK_USD:
                raise AssertionError(f"{sid}: embedded strategy target_risk_usd != {EXPECTED_RISK_USD}")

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
            if not is_macro:
                raise AssertionError(f"Expected Index symbol {sym} in MACRO_13_SYMBOLS")
            ps = float(PIP_SIZES[sym])
            pv = float(PIP_VALUES_USD[sym])
            comm_pips, base_slip, stress_slip, def_min_lot, def_max_lot = _get_symbol_exec_params(sym)
            effective_stress_slip = stress_slip if is_macro else 0.35
            warmup_weeks = 4 if is_macro else 2
            has_ms = any(
                ("MS_" in s["strategy_id"]) or ("MS0" in s["strategy_id"]) or ("build_live_micro_context" in code_texts[s["strategy_id"]])
                for s in sym_strats
            )
            chunk_size = 12 if (sym == "XAUUSD" or has_ms) else (16 if sym == "GER40" else 20)

            eras = _locate_macro_symbol_eras(k_in, sym)
            print(
                f"[{SLOT_ID}] {sym} (ac={sym_ac}, weekend_cut={is_weekend_cut}): "
                f"strats={len(sym_strats)} variants={len(SL_VARIANTS)} chunk={chunk_size} "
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

                    # Pass 1: 1x raw ticks (single generate_signals per strategy, single ctx per chunk)
                    ctx_1x_holder: Dict[str, Any] = {"ctx": None, "builds": 0}
                    for smeta in sym_strats:
                        sid = smeta["strategy_id"]
                        inst = compiled_classes[sid](symbol=sym, asset=sym, pip_size=ps)
                        sigs, sl_a, tp_a = inst.generate_signals(ticks)
                        tbls_1x = _eval_strategy_sl_variants_pass(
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
                            run_all_fn=run_all_payoff_architectures,
                            ctx_holder=ctx_1x_holder,
                            build_ctx_fn=build_chunk_causal_context,
                            extract_feat_fn=extract_entry_features_for_trades,
                            per_strategy_counts=per_strategy_counts,
                            per_strategy_variant_counts=per_strategy_variant_counts,
                            variant_counts=variant_counts,
                            min_scaled_sl_by_variant=min_scaled_sl_by_variant,
                            min_scaled_sl_by_sym_variant=min_scaled_sl_by_sym_variant,
                            floor5_hits_by_variant=floor5_hits_by_variant,
                            nonfinite_counts=nonfinite_counts,
                        )
                        for tb in tbls_1x:
                            trades_1x_count += int(tb.num_rows)
                            tables.append(tb)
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

                        tbls_st = _eval_strategy_sl_variants_pass(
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
                            run_all_fn=run_all_payoff_architectures,
                            ctx_holder=ctx_st_holder,
                            build_ctx_fn=build_chunk_causal_context,
                            extract_feat_fn=extract_entry_features_for_trades,
                            per_strategy_counts=per_strategy_counts,
                            per_strategy_variant_counts=per_strategy_variant_counts,
                            variant_counts=variant_counts,
                            min_scaled_sl_by_variant=min_scaled_sl_by_variant,
                            min_scaled_sl_by_sym_variant=min_scaled_sl_by_sym_variant,
                            floor5_hits_by_variant=floor5_hits_by_variant,
                            nonfinite_counts=nonfinite_counts,
                        )
                        for tb in tbls_st:
                            trades_stress_count += int(tb.num_rows)
                            tables.append(tb)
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

        pq.write_table(final_table, p_parquet, compression=PARQUET_COMPRESSION)

        spans_payload = {
            "slot": SLOT_ID,
            "symbols": sorted(by_symbol.keys()),
            "symbol_era_spans": symbol_era_spans,
        }
        _write_json_clean(p_spans, spans_payload)

        min_sl_clean = {k: (round(float(v), 4) if v is not None else None) for k, v in sorted(min_scaled_sl_by_variant.items())}
        min_sl_sym_clean = {k: (round(float(v), 4) if v is not None else None) for k, v in sorted(min_scaled_sl_by_sym_variant.items())}

        summary = {
            "slot": SLOT_ID,
            "accel": SLOT_ACCEL,
            "status": "OK",
            "fail": "",
            "errors": errors,
            "parquet_file": p_parquet.name,
            "compression": PARQUET_COMPRESSION,
            "symbols": sorted(by_symbol.keys()),
            "strategy_count": len(slot_strats),
            "expected_strategy_count": len(slot_strats),
            "fleet_total_strategies": len(all_strats_19),
            "variants": [v[0] for v in SL_VARIANTS],
            "feature_columns": list(ENTRY_FEATURE_NAMES),
            "parquet_column_count": len(PARQUET_COLUMNS),
            "ctx_build_count": int(ctx_build_count),
            "nonfinite_feature_counts": nonfinite_counts,
            "min_scaled_sl_by_variant": min_sl_clean,
            "min_scaled_sl_by_symbol_variant": min_sl_sym_clean,
            "floor5_sl_hits_by_variant": floor5_hits_by_variant,
            "trades_1x_count": int(trades_1x_count),
            "trades_stress13x_count": int(trades_stress_count),
            "total_rows": int(final_table.num_rows),
            "variant_counts": variant_counts,
            "per_strategy_counts": per_strategy_counts,
            "per_strategy_variant_counts": per_strategy_variant_counts,
            "symbol_era_spans": symbol_era_spans,
            "elapsed_sec": round(time.time() - t0, 2),
        }
        _write_json_clean(p_sum, summary)
        print(
            f"[{SLOT_ID} DONE] strats={len(slot_strats)} variants={len(SL_VARIANTS)} "
            f"1x={trades_1x_count} stress13x={trades_stress_count} rows={final_table.num_rows} "
            f"min_scaled_sl={min_sl_clean} floor5_hits={floor5_hits_by_variant} "
            f"ctx_builds={ctx_build_count} elapsed={summary['elapsed_sec']}s",
            flush=True,
        )
        return 0
    except Exception as exc:
        err_msg = f"{type(exc).__name__}: {exc}".replace(_FORBIDDEN_CURRENCY_CHAR, "")
        errors.append(err_msg)
        traceback.print_exc()
        err_summary = {
            "slot": SLOT_ID,
            "accel": SLOT_ACCEL,
            "status": "ERROR",
            "fail": err_msg,
            "errors": errors,
            "parquet_file": p_parquet.name,
            "symbols": list(SLOT_SYMBOLS),
            "strategy_count": len(slot_strats),
            "expected_strategy_count": len(slot_strats),
            "trades_1x_count": int(trades_1x_count),
            "trades_stress13x_count": int(trades_stress_count),
            "symbol_era_spans": symbol_era_spans,
            "elapsed_sec": round(time.time() - t0, 2),
        }
        _write_json_clean(p_sum, err_summary)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
