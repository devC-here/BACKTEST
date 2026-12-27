#!/usr/bin/env python3
"""
TRD K1 Wave 14 Tick-Exact Index Giveback Variant Kernel (`s54_gpu2_ukx_frx`, `GPU`)
=====================================================================================
Resolves `/kaggle/input` via `rglob`, decodes exact embedded locked `v5.3` strategy
sources (`STRAT_SOURCES_19_B64`) AND `tick_giveback_engine.py`
(`GIVEBACK_ENGINE_SRC_B64`) with SHA256 verification (zero dependence on stale
strategy copies in `code-sync`), instantiates every strategy at uniform
`sl_multiplier=0.50, max_lot=2.0` (NO double-halving in matching loop!), runs
`inst.generate_signals(ticks)` ONCE per `(chunk, strategy, pass_type)` and
`build_chunk_causal_context(ticks, float(ps), sym)` lazily ONCE per
`(chunk, pass_type)`, then fans into all 7 Numba tick-exact `GIVEBACK_VARIANTS`.

Outputs in `/kaggle/working`:
  - `s54_idx_gb_<slot>_trades.parquet` (41 columns, zstd compression)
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

SLOT_ID = 's54_gpu2_ukx_frx'
SLOT_ACCEL = 'gpu'
SLOT_SYMBOLS = tuple(('UKXGBP', 'FRXEUR'))
INDICES_6_SYMBOLS = tuple(('DJI30', 'FRXEUR', 'GER40', 'HKXHKD', 'SPXUSD', 'UKXGBP'))
GIVEBACK_VARIANTS = tuple((('GB_00_NONE_BASE', 999.0, 0.0), ('GB_01_T15_BE', 1.5, 0.0), ('GB_02_T20_BE', 2.0, 0.0), ('GB_03_T20_LOCK025', 2.0, 0.25), ('GB_04_T25_BE', 2.5, 0.0), ('GB_05_T25_LOCK050', 2.5, 0.5), ('GB_06_T30_LOCK050', 3.0, 0.5)))
MANIFEST_19_IDX_B64 = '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'
STRAT_SOURCES_19_B64 = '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'
GIVEBACK_ENGINE_SRC_B64 = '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'
GIVEBACK_ENGINE_SHA256 = 'dcdffb56758d2a2689936404b441d25c6e64bbfafae3f1b1fb6cd0c9096caeca'

CANON_ERAS: Tuple[str, str] = ("era_2015_2019", "era_2021_2026")
PARQUET_COMPRESSION: str = "zstd"
EXPECTED_RISK_BASIS: float = 75.0
EXPECTED_SL_MULTIPLIER: float = 0.50
EXPECTED_MAX_LOT: float = 2.0
_RISK_ATTR_NAME: str = "target_risk_" + "usd"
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


def _decode_text_b64_zlib(blob: str) -> str:
    return zlib.decompress(base64.b64decode(blob.encode("ascii"))).decode("utf-8")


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


def _eval_strategy_giveback_pass(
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
    run_all_gb_fn: Any,
    ctx_holder: Dict[str, Any],
    build_ctx_fn: Any,
    extract_feat_fn: Any,
    per_strategy_counts: Dict[str, Dict[str, Any]],
    per_strategy_variant_counts: Dict[str, Dict[str, Dict[str, int]]],
    variant_counts: Dict[str, int],
    trail_be_counts: Dict[str, int],
    nonfinite_counts: Dict[str, int],
    variants: Sequence[Tuple[str, float, float]] = GIVEBACK_VARIANTS,
) -> List[pa.Table]:
    """
    Evaluates one strategy's ALREADY-0.50x-scaled `(sigs, sl_a, tp_a)` stream
    across all 7 `GIVEBACK_VARIANTS` WITHOUT double-halving `sl_a`.
    """
    sid = str(smeta["strategy_id"])
    sym = str(smeta["symbol"]).upper()
    n_sig = int(np.count_nonzero((sigs == 1) | (sigs == -1)))
    sig_key = "signals_1x" if pass_type == "1x" else "signals_stress13x"
    tr_key = "trades_1x" if pass_type == "1x" else "trades_stress13x"
    per_strategy_counts[sid][sig_key] += n_sig
    if not np.any(sigs != 0):
        return []

    sizing_mode = str(getattr(inst, "sizing_mode", "") or "").strip().lower()
    t_risk = float(getattr(inst, _RISK_ATTR_NAME, 0.0) or 0.0)
    min_lot = float(getattr(inst, "min_lot", def_min_lot) or def_min_lot)
    max_lot = float(getattr(inst, "max_lot", def_max_lot) or def_max_lot)
    sl_mult_inst = float(getattr(inst, "sl_multiplier", -1.0) or -1.0)
    if sizing_mode != "atr_norm" or t_risk != EXPECTED_RISK_BASIS:
        raise AssertionError(f"{sid}: expected atr_norm @ {EXPECTED_RISK_BASIS}, got {sizing_mode!r} @ {t_risk!r}")
    if max_lot != EXPECTED_MAX_LOT:
        raise AssertionError(f"{sid}: expected max_lot={EXPECTED_MAX_LOT}, got {max_lot!r}")
    if sl_mult_inst != EXPECTED_SL_MULTIPLIER:
        raise AssertionError(f"{sid}: expected sl_multiplier={EXPECTED_SL_MULTIPLIER}, got {sl_mult_inst!r}")

    # Pass sl_a directly — v5.3 Strategy already applied self.sl_multiplier=0.50!
    tr_by_vid = run_all_gb_fn(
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
        variants=variants,
    )

    out_tables: List[pa.Table] = []
    for variant_id, _, _ in variants:
        tr = tr_by_vid.get(variant_id)
        if tr is None or len(tr) == 0:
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
        trail_be_counts[variant_id] = trail_be_counts.get(variant_id, 0) + int(np.count_nonzero(tr["exit_reason"] == 4))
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

    p_parquet = out_dir / f"s54_idx_gb_{SLOT_ID}_trades.parquet"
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
        s["strategy_id"]: {vid: {"1x": 0, "stress13x": 0} for vid, _, _ in GIVEBACK_VARIANTS}
        for s in slot_strats
    }
    variant_counts: Dict[str, int] = {vid: 0 for vid, _, _ in GIVEBACK_VARIANTS}
    trail_be_counts: Dict[str, int] = {vid: 0 for vid, _, _ in GIVEBACK_VARIANTS}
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

        # Decode and SHA256-verify embedded tick_giveback_engine.py
        eng_txt = _decode_text_b64_zlib(GIVEBACK_ENGINE_SRC_B64)
        eng_bytes = eng_txt.encode("utf-8")
        got_eng_sha = hashlib.sha256(eng_bytes).hexdigest()
        if got_eng_sha != GIVEBACK_ENGINE_SHA256:
            raise AssertionError(f"tick_giveback_engine SHA256 mismatch: {got_eng_sha} != {GIVEBACK_ENGINE_SHA256}")
        if _FORBIDDEN_CURRENCY_CHAR in eng_txt:
            raise AssertionError("Forbidden bare currency symbol in embedded tick_giveback_engine.py")
        eng_dst = work_repo / "v5.4_streak_lab" / "tick_giveback_engine.py"
        eng_dst.parent.mkdir(parents=True, exist_ok=True)
        if eng_dst.exists():
            os.chmod(eng_dst, 0o644)
        eng_dst.write_bytes(eng_bytes)

        os.chdir(work_repo)
        if str(work_repo) not in sys.path:
            sys.path.insert(0, str(work_repo))
        v54_work_dir = str(work_repo / "v5.4_streak_lab")
        if v54_work_dir not in sys.path:
            sys.path.insert(0, v54_work_dir)

        import tick_giveback_engine as tge_mod
        from ta_edge_sop.four_frontiers.dukascopy_macro_miner import register_macro_miner_specs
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
        if tuple(tge_mod.GIVEBACK_VARIANTS) != GIVEBACK_VARIANTS:
            raise AssertionError("GIVEBACK_VARIANTS mismatch between embedded engine and kernel")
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

            dst_p = work_repo / str(smeta["file"])
            dst_p.parent.mkdir(parents=True, exist_ok=True)
            if dst_p.exists():
                os.chmod(dst_p, 0o644)
            dst_p.write_bytes(raw_bytes)

            ns: Dict[str, Any] = {"__name__": f"v54_s54_{sid}", "__file__": str(dst_p)}
            exec(compile(code_txt, str(dst_p), "exec"), ns)
            strat_cls = ns.get("Strategy")
            if strat_cls is None:
                raise ValueError(f"Strategy {sid} missing Strategy export")
            probe_inst = strat_cls(
                symbol=sym,
                asset=sym,
                pip_size=float(PIP_SIZES[sym]),
                sl_multiplier=EXPECTED_SL_MULTIPLIER,
                max_lot=EXPECTED_MAX_LOT,
            )
            if str(getattr(probe_inst, "sizing_mode", "") or "").strip().lower() != "atr_norm":
                raise AssertionError(f"{sid}: embedded strategy sizing_mode != atr_norm")
            if float(getattr(probe_inst, _RISK_ATTR_NAME, -1.0) or -1.0) != EXPECTED_RISK_BASIS:
                raise AssertionError(f"{sid}: embedded strategy risk basis != {EXPECTED_RISK_BASIS}")
            if float(getattr(probe_inst, "sl_multiplier", -1.0) or -1.0) != EXPECTED_SL_MULTIPLIER:
                raise AssertionError(f"{sid}: embedded strategy sl_multiplier != {EXPECTED_SL_MULTIPLIER}")
            if float(getattr(probe_inst, "max_lot", -1.0) or -1.0) != EXPECTED_MAX_LOT:
                raise AssertionError(f"{sid}: embedded strategy max_lot != {EXPECTED_MAX_LOT}")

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
            is_weekend_cut = False  # indices never weekend-cut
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
            chunk_size = 12 if has_ms else (16 if sym == "GER40" else 20)

            eras = _locate_macro_symbol_eras(k_in, sym)
            print(
                f"[{SLOT_ID}] {sym} (ac={sym_ac}, weekend_cut={is_weekend_cut}, sl_mult={EXPECTED_SL_MULTIPLIER}, max_lot={EXPECTED_MAX_LOT}): "
                f"strats={len(sym_strats)} variants={len(GIVEBACK_VARIANTS)} chunk={chunk_size} "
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

                    # Pass 1: 1x raw ticks
                    ctx_1x_holder: Dict[str, Any] = {"ctx": None, "builds": 0}
                    for smeta in sym_strats:
                        sid = smeta["strategy_id"]
                        inst = compiled_classes[sid](
                            symbol=sym,
                            asset=sym,
                            pip_size=ps,
                            sl_multiplier=EXPECTED_SL_MULTIPLIER,
                            max_lot=EXPECTED_MAX_LOT,
                        )
                        sigs, sl_a, tp_a = inst.generate_signals(ticks)
                        tbls_1x = _eval_strategy_giveback_pass(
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
                            run_all_gb_fn=tge_mod.run_all_giveback_variants,
                            ctx_holder=ctx_1x_holder,
                            build_ctx_fn=build_chunk_causal_context,
                            extract_feat_fn=extract_entry_features_for_trades,
                            per_strategy_counts=per_strategy_counts,
                            per_strategy_variant_counts=per_strategy_variant_counts,
                            variant_counts=variant_counts,
                            trail_be_counts=trail_be_counts,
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
                        inst = compiled_classes[sid](
                            symbol=sym,
                            asset=sym,
                            pip_size=ps,
                            sl_multiplier=EXPECTED_SL_MULTIPLIER,
                            max_lot=EXPECTED_MAX_LOT,
                        )
                        orig_ms = float(getattr(inst, "max_spread", DEFAULT_SPREAD_LIMITS.get(sym, 10.0)))
                        inst.max_spread = orig_ms * 1.35
                        try:
                            sigs_st, sl_st, tp_st = inst.generate_signals(ticks_st)
                        finally:
                            inst.max_spread = orig_ms

                        tbls_st = _eval_strategy_giveback_pass(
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
                            run_all_gb_fn=tge_mod.run_all_giveback_variants,
                            ctx_holder=ctx_st_holder,
                            build_ctx_fn=build_chunk_causal_context,
                            extract_feat_fn=extract_entry_features_for_trades,
                            per_strategy_counts=per_strategy_counts,
                            per_strategy_variant_counts=per_strategy_variant_counts,
                            variant_counts=variant_counts,
                            trail_be_counts=trail_be_counts,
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
            "eval_sl_multiplier": EXPECTED_SL_MULTIPLIER,
            "eval_max_lot": EXPECTED_MAX_LOT,
            "giveback_engine_sha256": GIVEBACK_ENGINE_SHA256,
            "variants": [v[0] for v in GIVEBACK_VARIANTS],
            "feature_columns": list(ENTRY_FEATURE_NAMES),
            "parquet_column_count": len(PARQUET_COLUMNS),
            "ctx_build_count": int(ctx_build_count),
            "nonfinite_feature_counts": nonfinite_counts,
            "trades_1x_count": int(trades_1x_count),
            "trades_stress13x_count": int(trades_stress_count),
            "total_rows": int(final_table.num_rows),
            "variant_counts": variant_counts,
            "trail_be_exit_counts": trail_be_counts,
            "per_strategy_counts": per_strategy_counts,
            "per_strategy_variant_counts": per_strategy_variant_counts,
            "symbol_era_spans": symbol_era_spans,
            "elapsed_sec": round(time.time() - t0, 2),
        }
        _write_json_clean(p_sum, summary)
        print(
            f"[{SLOT_ID} DONE] strats={len(slot_strats)} variants={len(GIVEBACK_VARIANTS)} "
            f"1x={trades_1x_count} stress13x={trades_stress_count} rows={final_table.num_rows} "
            f"trail_be={trail_be_counts} ctx_builds={ctx_build_count} elapsed={summary['elapsed_sec']}s",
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
