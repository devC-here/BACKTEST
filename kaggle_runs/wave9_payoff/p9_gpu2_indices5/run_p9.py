#!/usr/bin/env python3
"""
TRD K1 Wave 9 v5.2 Payoff Engineering 10-Year Kernel (`p9_gpu2_indices5`, `GPU`)
===================================================================================
Resolves `/kaggle/input` via `rglob`, evaluates all assigned v5.2 strategies on
raw 10-year tick chunks (`1x` and `stress13x` widened spread + `1.35x` max_spread +
effective stress slippage) across all 10 1R-conserved payoff architectures
(`ARCH_00`..`ARCH_09`), and exports `/kaggle/working/v52_payoff_<slot>_trades.parquet`,
`era_spans_<slot>.json`, and `shard_summary_<slot>.json`.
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

SLOT_ID = 'p9_gpu2_indices5'
SLOT_ACCEL = 'gpu'
SLOT_SYMBOLS = tuple(('DJI30', 'FRXEUR', 'HKXHKD', 'SPXUSD', 'UKXGBP'))
ALLOWED_14_SYMBOLS = tuple(('AUDJPY', 'AUDUSD', 'DJI30', 'EURJPY', 'EURUSD', 'FRXEUR', 'GBPJPY', 'GBPUSD', 'HKXHKD', 'SPXUSD', 'UKXGBP', 'USDCAD', 'USDCHF', 'XAUUSD'))
MANIFEST_55_B64 = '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'

PARQUET_COLUMNS: Tuple[str, ...] = (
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
    if su not in ALLOWED_14_SYMBOLS:
        raise AssertionError(f"Symbol {su!r} not in allow-listed 14 symbols")
    for tok in _excluded_symbol_tokens():
        if tok in su:
            raise AssertionError(f"Excluded symbol token detected: {su!r}")
    return su


def _locate_code_sync(k_in: Path) -> Path:
    for p in sorted(k_in.rglob("payoff_engineering.py")):
        if p.is_file() and p.parent.name == "ta_edge_sop":
            return p.parent.parent
    raise FileNotFoundError(f"Could not locate ta_edge_sop/payoff_engineering.py under {k_in}")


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


def _parent_trades_to_arrow_table(
    tr: np.ndarray,
    *,
    arch_names: Sequence[str],
    pass_type: str,
    smeta: Dict[str, Any],
    era_name: str,
    week_ranges: Sequence[Tuple[int, int, int]],
    holdout_weeks: set[int],
) -> pa.Table:
    n = len(tr)
    if n == 0:
        return pa.Table.from_pydict({c: [] for c in PARQUET_COLUMNS}, schema=PARQUET_ARROW_SCHEMA)

    arch_arr = np.asarray(arch_names, dtype=object)[tr["arch_idx"].astype(np.int64)]
    et_arr = tr["entry_time"].astype(np.int64)
    wk_arr = _resolve_week_nums_vec(et_arr, week_ranges)
    if holdout_weeks:
        hold_vals = np.fromiter(sorted(holdout_weeks), dtype=np.int32)
        is_hold_arr = np.isin(wk_arr, hold_vals).astype(np.int8)
    else:
        is_hold_arr = np.zeros(n, dtype=np.int8)

    in_non_ov = bool(smeta["in_non_overlapping"])
    cols = {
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
    return pa.Table.from_pydict(cols, schema=PARQUET_ARROW_SCHEMA)


def _eval_strategy_payoff_pass(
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
    per_strategy_counts: Dict[str, Dict[str, Any]],
    arch_counts: Dict[str, int],
) -> Optional[pa.Table]:
    sid = str(smeta["strategy_id"])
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
    )
    if tr_cnt <= 0 or len(tr) == 0:
        return None

    per_strategy_counts[sid][tr_key] += int(len(tr))
    for a_idx, cnt in zip(*np.unique(tr["arch_idx"], return_counts=True)):
        arch_counts[str(arch_names[int(a_idx)])] += int(cnt)
    return _parent_trades_to_arrow_table(
        tr,
        arch_names=arch_names,
        pass_type=pass_type,
        smeta=smeta,
        era_name=era_name,
        week_ranges=week_ranges,
        holdout_weeks=holdout_weeks,
    )


def main() -> int:
    t0 = time.time()
    k_in = Path(os.environ.get("TRD_KAGGLE_INPUT_DIR", "/kaggle/input"))
    out_dir = Path(os.environ.get("TRD_KAGGLE_WORKING_DIR", "/kaggle/working"))
    out_dir.mkdir(parents=True, exist_ok=True)
    Path(os.environ["NUMBA_CACHE_DIR"]).mkdir(parents=True, exist_ok=True)

    p_parquet = out_dir / f"v52_payoff_{SLOT_ID}_trades.parquet"
    p_spans = out_dir / f"era_spans_{SLOT_ID}.json"
    p_sum = out_dir / f"shard_summary_{SLOT_ID}.json"

    fleet_manifest = json.loads(zlib.decompress(base64.b64decode(MANIFEST_55_B64.encode("ascii"))).decode("utf-8"))
    all_strats_55: List[Dict[str, Any]] = list(fleet_manifest["strategies"])
    slot_sym_set = {_assert_safe_symbol(s) for s in SLOT_SYMBOLS}
    slot_strats = [s for s in all_strats_55 if str(s["symbol"]).upper() in slot_sym_set]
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
    arch_counts: Dict[str, int] = {}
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
        from tick_engine.core.config import PIP_SIZES, PIP_VALUES_USD
        from tick_engine.core.dataloader import load_ticks
        from tick_engine.core.engine import TICK_DTYPE

        register_macro_miner_specs()
        for a_name in ARCH_NAMES:
            arch_counts[str(a_name)] = 0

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
            ns: Dict[str, Any] = {"__name__": f"v52_p9_{sid}", "__file__": str(strat_p)}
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
            chunk_size = 12 if (sym == "XAUUSD" or has_ms) else 20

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

                    # Pass 1: 1x raw ticks (generate_signals called ONCE per strategy/chunk)
                    for smeta in sym_strats:
                        sid = smeta["strategy_id"]
                        inst = compiled_classes[sid](symbol=sym, asset=sym, pip_size=ps)
                        sigs, sl_a, tp_a = inst.generate_signals(ticks)
                        tbl_1x = _eval_strategy_payoff_pass(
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
                            per_strategy_counts=per_strategy_counts,
                            arch_counts=arch_counts,
                        )
                        if tbl_1x is not None:
                            trades_1x_count += int(tbl_1x.num_rows)
                            tables.append(tbl_1x)

                    # Pass 2: stress13x (1.30x spread + 1.35x max_spread + effective_stress_slip)
                    ticks_st = _widen_spread(ticks, 1.30)
                    del ticks
                    gc.collect()

                    for smeta in sym_strats:
                        sid = smeta["strategy_id"]
                        inst = compiled_classes[sid](symbol=sym, asset=sym, pip_size=ps)
                        orig_ms = float(getattr(inst, "max_spread", DEFAULT_SPREAD_LIMITS.get(sym, 10.0)))
                        inst.max_spread = orig_ms * 1.35
                        try:
                            sigs_st, sl_st, tp_st = inst.generate_signals(ticks_st)
                        finally:
                            inst.max_spread = orig_ms

                        tbl_st = _eval_strategy_payoff_pass(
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
                            per_strategy_counts=per_strategy_counts,
                            arch_counts=arch_counts,
                        )
                        if tbl_st is not None:
                            trades_stress_count += int(tbl_st.num_rows)
                            tables.append(tbl_st)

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
            "symbols": sorted(by_symbol.keys()),
            "strategy_count": len(slot_strats),
            "expected_strategy_count": len(slot_strats),
            "fleet_total_strategies": len(all_strats_55),
            "fleet_total_symbols": len(fleet_manifest.get("active_symbols") or []),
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
            f"stress13x={trades_stress_count} rows={final_table.num_rows} elapsed={summary['elapsed_sec']}s",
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
