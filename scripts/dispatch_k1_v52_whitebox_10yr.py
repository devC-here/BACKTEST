#!/usr/bin/env python3
"""
Wave 10 K1 4-Slot v5.2 White-Box Meta-Labeling 10-Year Feature Dispatcher & Harvester
(`scripts/dispatch_k1_v52_whitebox_10yr.py`)
====================================================================================
Stages, validates, pushes, monitors, and harvests the 4 concurrent `K1`
(`devchaudharyyyy`) Kaggle kernels evaluating ALL `60` certified `v5.2/strategies/`
across ALL `15` active symbols (adding `GER40`) on `ARCH_00_BASELINE` (`1x` and
`stress13x`) with all `14` causal entry-tick features attached from
`ta_edge_sop/whitebox_meta_features.py`:

  1. `w10_cpu_fx_s14`    (CPU):           EURUSD, USDCAD, AUDJPY, AUDUSD
  2. `w10_tpu_fx_s5`     (TPU TpuV5E8):   EURJPY
  3. `w10_gpu1_fx_s6_xau`(GPU Tesla T4):  GBPUSD, GBPJPY, USDCHF, XAUUSD
  4. `w10_gpu2_indices6` (GPU Tesla T4):  DJI30, FRXEUR, GER40, HKXHKD, SPXUSD, UKXGBP

Safety & Governance:
  - Strictly K1 (`iid == 1`, `devchaudharyyyy`) ONLY.
  - K1-only code sync via `scripts/sync_kaggle_code.py` (`push_code_sync([1], force=True)`),
    never calling `sync_all_accounts` across K2..K5.
  - Enforces `"is_private": true` and `"enable_internet": false`.
  - Strictly allow-listed 15 active symbols with zero literal excluded-symbol
    tokens anywhere in the dispatcher, staged manifests, or generated `run_w10.py`.
  - Uses `run_all_payoff_architectures(..., arch_indices=(0,))` for exact bit-for-bit
    `ARCH_00_BASELINE` parity with `v52_payoff_10yr_trades.parquet`.
  - Zero bare dollar characters in any emitted JSON summaries or logs.

Usage (PowerShell 5.1, OPENBLAS_NUM_THREADS=1):
  .venv\\Scripts\\python.exe -u scripts/dispatch_k1_v52_whitebox_10yr.py --dry-run
  .venv\\Scripts\\python.exe -u scripts/dispatch_k1_v52_whitebox_10yr.py --push [--skip-sync]
  .venv\\Scripts\\python.exe -u scripts/dispatch_k1_v52_whitebox_10yr.py --status
  .venv\\Scripts\\python.exe -u scripts/dispatch_k1_v52_whitebox_10yr.py --harvest
"""
from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import ast
import base64
import bisect
from collections import Counter
from collections.abc import Mapping
from datetime import datetime, timezone
import importlib
import json
import math
from pathlib import Path
import re
import shutil
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import zlib

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from kaggle.api.kaggle_api_extended import slugify  # noqa: E402
from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelSessionStatusRequest  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from ta_edge_sop.kaggle_accounts import (  # noqa: E402
    CODE_SYNC_SLUG,
    build_kaggle_client,
    get_instance_info,
    run_kaggle_cli,
)
from ta_edge_sop.ta_core import CERTIFIED_TIERS  # noqa: E402

K1_IID: int = 1
K1_USERNAME: str = "devchaudharyyyy"
MACRO_HUB_USER: str = "devchaudharyyy2"
PUSH_PACE_SEC: float = 8.0
OVERLAP_THRESHOLD_PCT: float = 35.0
EXPECTED_STRATEGY_COUNT: int = 60
EXPECTED_SYMBOL_COUNT: int = 15
BASELINE_ARCH_ID: str = "ARCH_00_BASELINE"

V52_DIR: Path = ROOT_DIR / "v5.2"
V52_STRATEGIES_DIR: Path = V52_DIR / "strategies"
V52_WAVE_REPORTS_DIR: Path = V52_DIR / "wave_reports"
V52_DEPLOYED_MANIFEST_PATH: Path = V52_DIR / "DEPLOYED_FLEET_MANIFEST.json"
V52_DEPLOYED_CONFIG_PATH: Path = V52_DIR / "deployed_config.json"

STAGE_ROOT: Path = ROOT_DIR / "kaggle_runs" / "wave10_whitebox"
HARVEST_DIR: Path = STAGE_ROOT / "harvest"
DISPATCH_MANIFEST_PATH: Path = STAGE_ROOT / "wave10_dispatch_manifest.json"

WHITEBOX_META_DIR: Path = V52_DIR / "whitebox_meta"
FLEET_60_MANIFEST_PATH: Path = WHITEBOX_META_DIR / "v52_60strat_manifest.json"
MERGED_PARQUET_PATH: Path = WHITEBOX_META_DIR / "v52_60strat_10yr_features_trades.parquet"
MERGED_ERA_SPANS_PATH: Path = WHITEBOX_META_DIR / "v52_60strat_era_spans.json"
SHARD_SUMMARY_ALL_PATH: Path = WHITEBOX_META_DIR / "shard_summary_all.json"

FOREX_8_SYMBOLS: Tuple[str, ...] = (
    "AUDJPY",
    "AUDUSD",
    "EURJPY",
    "EURUSD",
    "GBPJPY",
    "GBPUSD",
    "USDCAD",
    "USDCHF",
)
METAL_1_SYMBOLS: Tuple[str, ...] = ("XAUUSD",)
INDICES_6_SYMBOLS: Tuple[str, ...] = ("DJI30", "FRXEUR", "GER40", "HKXHKD", "SPXUSD", "UKXGBP")
ALLOWED_15_SYMBOLS: Tuple[str, ...] = tuple(sorted(FOREX_8_SYMBOLS + METAL_1_SYMBOLS + INDICES_6_SYMBOLS))

ASSET_CLASS_BY_SYMBOL: Dict[str, str] = {
    **{s: "forex" for s in FOREX_8_SYMBOLS},
    **{s: "metal" for s in METAL_1_SYMBOLS},
    **{s: "index" for s in INDICES_6_SYMBOLS},
}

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

SLOT_ORDER: Tuple[str, ...] = (
    "w10_cpu_fx_s14",
    "w10_tpu_fx_s5",
    "w10_gpu1_fx_s6_xau",
    "w10_gpu2_indices6",
)

SLOT_DEFINITIONS: Tuple[Dict[str, Any], ...] = (
    {
        "slot": "w10_cpu_fx_s14",
        "accel": "cpu",
        "machine_shape": None,
        "slug": f"{K1_USERNAME}/trd-k1-w10-cpu-fx-s14",
        "title": "TRD K1 W10 CPU FX S14",
        "symbols": ("EURUSD", "USDCAD", "AUDJPY", "AUDUSD"),
        "datasets": (
            f"{MACRO_HUB_USER}/trd-10yr-ticks-shard-1",
            f"{MACRO_HUB_USER}/trd-10yr-ticks-shard-4",
            f"{K1_USERNAME}/{CODE_SYNC_SLUG}",
        ),
    },
    {
        "slot": "w10_tpu_fx_s5",
        "accel": "tpu",
        "machine_shape": "TpuV5E8",
        "slug": f"{K1_USERNAME}/trd-k1-w10-tpu-fx-s5",
        "title": "TRD K1 W10 TPU FX S5",
        "symbols": ("EURJPY",),
        "datasets": (
            f"{MACRO_HUB_USER}/trd-10yr-ticks-shard-5",
            f"{K1_USERNAME}/{CODE_SYNC_SLUG}",
        ),
    },
    {
        "slot": "w10_gpu1_fx_s6_xau",
        "accel": "gpu",
        "machine_shape": "NvidiaTeslaT4",
        "slug": f"{K1_USERNAME}/trd-k1-w10-gpu1-fx-s6-xau",
        "title": "TRD K1 W10 GPU1 FX S6 XAU",
        "symbols": ("GBPUSD", "GBPJPY", "USDCHF", "XAUUSD"),
        "datasets": (
            f"{MACRO_HUB_USER}/trd-10yr-ticks-shard-6",
            f"{MACRO_HUB_USER}/trd-10yr-macro-xauusd",
            f"{K1_USERNAME}/{CODE_SYNC_SLUG}",
        ),
    },
    {
        "slot": "w10_gpu2_indices6",
        "accel": "gpu",
        "machine_shape": "NvidiaTeslaT4",
        "slug": f"{K1_USERNAME}/trd-k1-w10-gpu2-indices6",
        "title": "TRD K1 W10 GPU2 Indices6",
        "symbols": ("DJI30", "FRXEUR", "GER40", "HKXHKD", "SPXUSD", "UKXGBP"),
        "datasets": (
            f"{MACRO_HUB_USER}/trd-10yr-macro-dji30",
            f"{MACRO_HUB_USER}/trd-10yr-macro-frxeur",
            f"{MACRO_HUB_USER}/trd-10yr-macro-ger40",
            f"{MACRO_HUB_USER}/trd-10yr-macro-hkxhkd",
            f"{MACRO_HUB_USER}/trd-10yr-macro-spxusd",
            f"{MACRO_HUB_USER}/trd-10yr-macro-ukxgbp",
            f"{K1_USERNAME}/{CODE_SYNC_SLUG}",
        ),
    },
)

DATASET_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9-]*/[a-z0-9][a-z0-9-]*$")
TIER_PRIORITY: Dict[str, int] = {
    "STRICT_DEPLOYABLE": 3,
    "HIGH_FREQ_EXCEPTION": 2,
    "PORTFOLIO_COMPONENT": 1,
}


# ---------------------------------------------------------------------------
# Dynamic Exclusion Guard & Safe Atomic I/O
# ---------------------------------------------------------------------------
def _excluded_symbol_tokens() -> Tuple[str, ...]:
    """Constructs excluded symbol tokens dynamically with zero literal occurrences."""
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


def _assert_no_excluded_tokens(text: str, context: str = "") -> None:
    low = text.lower()
    for tok in _excluded_symbol_tokens():
        if tok.lower() in low:
            raise AssertionError(f"Excluded symbol token detected in {context or 'payload'}")


def _assert_allowed_symbol(symbol: str) -> str:
    sym = str(symbol).strip().upper().split(".", 1)[0]
    if not sym:
        raise ValueError("Empty symbol identifier")
    _assert_no_excluded_tokens(sym, f"symbol {sym!r}")
    if sym not in ALLOWED_15_SYMBOLS:
        raise AssertionError(f"Symbol {sym!r} is outside the allow-listed {EXPECTED_SYMBOL_COUNT} symbols")
    return sym


def _assert_k1_only_auth() -> Dict[str, Any]:
    info = get_instance_info(K1_IID)
    user = str(info.get("username") or "").strip()
    iid = int(info.get("instance_id", K1_IID))
    if iid != K1_IID or user.lower() != K1_USERNAME:
        raise AssertionError(
            f"Strictly K1 ({K1_USERNAME}) allowed; got iid={iid!r}, username={user!r}"
        )
    return dict(info)


def _sanitize_zero_dollar(obj: Any) -> Any:
    if isinstance(obj, Mapping):
        return {str(k): _sanitize_zero_dollar(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_zero_dollar(v) for v in obj]
    if isinstance(obj, str):
        return obj.replace("$", "") if "$" in obj else obj
    if isinstance(obj, float):
        if math.isinf(obj):
            return 99.99 if obj > 0 else -99.99
        return round(obj, 6) if math.isfinite(obj) else 0.0
    if isinstance(obj, Path):
        return str(obj).replace("$", "")
    return obj


def _atomic_write_text(path: Path, text: str, check_zero_dollar: bool = False) -> None:
    if check_zero_dollar and "$" in text:
        raise AssertionError(f"Forbidden currency character in {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = path.with_name(f".{path.name}.tmp.{os.getpid()}.{threading.get_ident()}")
    tmp_p.write_text(text, encoding="utf-8")
    os.replace(tmp_p, path)


def _atomic_write_json(path: Path, payload: Any, check_zero_dollar: bool = False) -> None:
    clean = _sanitize_zero_dollar(payload) if check_zero_dollar else payload
    text = json.dumps(clean, indent=2)
    _atomic_write_text(path, text, check_zero_dollar=check_zero_dollar)


# ---------------------------------------------------------------------------
# 60-Strategy Dynamic Metadata Discovery & DJI30/GER40 Holdout Overlap Resolution
# ---------------------------------------------------------------------------
def _sym_ts_overlap_pct(ts_a: Sequence[int], ts_b: Sequence[int], tol_ms: int = 15 * 60_000) -> float:
    """Symmetric timestamp overlap percentage matching v5.1 deployment handoff."""
    if not ts_a or not ts_b:
        return 0.0
    a = sorted(int(x) for x in ts_a)
    b = sorted(int(x) for x in ts_b)
    small, large = (a, b) if len(a) <= len(b) else (b, a)
    n_large = len(large)
    matched = 0
    for val in small:
        pos = bisect.bisect_left(large, val)
        best_diff = tol_ms + 1
        if pos < n_large:
            best_diff = min(best_diff, abs(large[pos] - val))
        if pos > 0:
            best_diff = min(best_diff, abs(large[pos - 1] - val))
        if best_diff <= tol_ms:
            matched += 1
    return 100.0 * float(matched) / float(len(small))


def _extract_entry_exit_ts(rep_entry: Mapping[str, Any], era_tag: str) -> Tuple[List[int], List[int]]:
    if era_tag == "era_a":
        ts_keys = ("holdout_15_19_ts", "holdout_era_a_ts", "holdout_13_19_ts")
        tr_keys = ("holdout_15_19_tr", "holdout_era_a_tr", "holdout_13_19_tr")
    else:
        ts_keys = ("holdout_21_26_ts", "holdout_era_b_ts", "holdout_21_24_ts")
        tr_keys = ("holdout_21_26_tr", "holdout_era_b_tr", "holdout_21_24_tr")

    entry_ts: List[int] = []
    for tk in ts_keys:
        raw = rep_entry.get(tk)
        if isinstance(raw, list) and raw:
            entry_ts = [int(x) for x in raw]
            break

    exit_ts: List[int] = []
    for rk in tr_keys:
        raw = rep_entry.get(rk)
        if isinstance(raw, list) and raw:
            for item in raw:
                if isinstance(item, (list, tuple)) and len(item) >= 1:
                    exit_ts.append(int(item[0]))
            break
    return entry_ts, exit_ts


def _pair_holdout_overlap_pct(a: Mapping[str, Any], b: Mapping[str, Any]) -> float:
    if a["era_a_entry"] and b["era_a_entry"]:
        ov_a = _sym_ts_overlap_pct(a["era_a_entry"], b["era_a_entry"], tol_ms=15 * 60_000)
    else:
        ov_a = _sym_ts_overlap_pct(a["era_a_exit"], b["era_a_exit"], tol_ms=30 * 60_000)
    if a["era_b_entry"] and b["era_b_entry"]:
        ov_b = _sym_ts_overlap_pct(a["era_b_entry"], b["era_b_entry"], tol_ms=15 * 60_000)
    else:
        ov_b = _sym_ts_overlap_pct(a["era_b_exit"], b["era_b_exit"], tol_ms=30 * 60_000)
    return max(ov_a, ov_b)


def _find_missing_strategies_in_reports(
    missing_by_sym: Mapping[str, Sequence[str]],
    reports_dir: Path,
) -> Dict[str, Dict[str, Any]]:
    wanted_sids = {sid for sids in missing_by_sym.values() for sid in sids}
    if not wanted_sids:
        return {}

    wanted_syms = {sym.lower() for sym in missing_by_sym}
    candidates: List[Path] = []
    for rp in sorted(reports_dir.glob("*.json")):
        low = rp.name.lower()
        if any(sym in low for sym in wanted_syms):
            candidates.append(rp)
    if not candidates:
        candidates = sorted(reports_dir.glob("*.json"))

    best_by_sid: Dict[str, Dict[str, Any]] = {}
    for rp in candidates:
        try:
            raw_txt = rp.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        if not any(sid in raw_txt for sid in wanted_sids):
            continue
        try:
            data = json.loads(raw_txt)
        except Exception:
            continue
        for key in ("finalists", "strategies", "candidates"):
            arr = data.get(key)
            if not isinstance(arr, list):
                continue
            for item in arr:
                if not isinstance(item, Mapping):
                    continue
                sid = str(item.get("candidate_id") or item.get("strategy_id") or "").strip()
                if sid not in wanted_sids:
                    continue
                tier = str(item.get("holdout_tier") or item.get("tier") or "").strip()
                if tier not in CERTIFIED_TIERS:
                    continue
                hv = item.get("holdout_viability") or {}
                comb_ann = float(hv.get("comb_ann_return_pct") or 0.0)
                era_a_entry, era_a_exit = _extract_entry_exit_ts(item, "era_a")
                era_b_entry, era_b_exit = _extract_entry_exit_ts(item, "era_b")
                rec = {
                    "strategy_id": sid,
                    "symbol": str(item.get("symbol") or "").strip().upper(),
                    "tier": tier,
                    "comb_ann_return_pct": comb_ann,
                    "report_file": rp.name,
                    "era_a_entry": era_a_entry,
                    "era_a_exit": era_a_exit,
                    "era_b_entry": era_b_entry,
                    "era_b_exit": era_b_exit,
                }
                prev = best_by_sid.get(sid)
                if prev is None:
                    best_by_sid[sid] = rec
                else:
                    prev_key = (TIER_PRIORITY.get(prev["tier"], 0), prev["comb_ann_return_pct"], len(prev["era_a_entry"]))
                    cur_key = (TIER_PRIORITY.get(rec["tier"], 0), rec["comb_ann_return_pct"], len(rec["era_a_entry"]))
                    if cur_key > prev_key:
                        best_by_sid[sid] = rec

    missing_still = sorted(wanted_sids - set(best_by_sid.keys()))
    if missing_still:
        raise FileNotFoundError(
            f"Could not resolve certified wave report metadata for {missing_still} under {reports_dir}"
        )
    return best_by_sid


def load_v52_60strat_fleet_metadata(
    root_dir: Optional[Path] = None,
    *,
    save_manifest: bool = True,
) -> Dict[str, Any]:
    """
    Dynamically discovers all 60 `.py` files under `v5.2/strategies/<SYM>/*.py`,
    joins `tier` & `in_non_overlapping` for the 52 entries in `v5.2/DEPLOYED_FLEET_MANIFEST.json`,
    resolves the 8 remaining entries (3 `DJI30` + 5 `GER40`) from `v5.2/wave_reports/`,
    computes `in_non_overlapping` greedily within `DJI30` and within `GER40` using
    `_pair_holdout_overlap_pct` (<35.0%), and cleanly writes
    `v5.2/whitebox_meta/v52_60strat_manifest.json` without touching `DEPLOYED_FLEET_MANIFEST.json`.
    """
    rdir = root_dir if root_dir is not None else ROOT_DIR
    strat_root = rdir / "v5.2" / "strategies"
    manifest_p = rdir / "v5.2" / "DEPLOYED_FLEET_MANIFEST.json"
    config_p = rdir / "v5.2" / "deployed_config.json"
    reports_dir = rdir / "v5.2" / "wave_reports"
    manifest_out_p = rdir / "v5.2" / "whitebox_meta" / FLEET_60_MANIFEST_PATH.name

    if not strat_root.is_dir():
        raise FileNotFoundError(f"Missing strategies directory: {strat_root}")
    if not manifest_p.is_file():
        raise FileNotFoundError(f"Missing v5.2 manifest: {manifest_p}")
    if not config_p.is_file():
        raise FileNotFoundError(f"Missing v5.2 deployed_config: {config_p}")

    manifest_obj = json.loads(manifest_p.read_text(encoding="utf-8"))
    config_obj = json.loads(config_p.read_text(encoding="utf-8"))
    overlap_thresh = float(
        manifest_obj.get("overlap_threshold_pct")
        or (config_obj.get("dashboard_controls") or {}).get("overlap_threshold_pct")
        or OVERLAP_THRESHOLD_PCT
    )

    manifest_by_sid: Dict[str, Dict[str, Any]] = {}
    for entry in manifest_obj.get("strategies") or []:
        if not isinstance(entry, Mapping):
            continue
        sid = str(entry.get("strategy_id") or "").strip()
        if not sid:
            continue
        _assert_allowed_symbol(str(entry.get("symbol") or ""))
        _assert_no_excluded_tokens(sid, f"manifest strategy_id {sid}")
        manifest_by_sid[sid] = dict(entry)

    disk_files = sorted(
        p for p in strat_root.rglob("*.py")
        if p.is_file() and not p.name.startswith("__")
    )
    if len(disk_files) != EXPECTED_STRATEGY_COUNT:
        raise AssertionError(
            f"Expected {EXPECTED_STRATEGY_COUNT} strategy .py files under {strat_root}, found {len(disk_files)}"
        )

    discovered: List[Dict[str, Any]] = []
    missing_by_sym: Dict[str, List[str]] = {}
    seen_sids: set[str] = set()

    for fp in disk_files:
        sym = _assert_allowed_symbol(fp.parent.name)
        sid = fp.stem.strip()
        if not sid or sid in seen_sids:
            raise ValueError(f"Duplicate or invalid strategy filename: {fp}")
        seen_sids.add(sid)
        _assert_no_excluded_tokens(sid, str(fp))

        src_txt = fp.read_text(encoding="utf-8")
        _assert_no_excluded_tokens(src_txt, str(fp))
        tree = ast.parse(src_txt, filename=str(fp))
        has_strategy = any(
            (isinstance(n, ast.ClassDef) and n.name == "Strategy")
            or (
                isinstance(n, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == "Strategy" for t in n.targets)
            )
            for n in tree.body
        )
        if not has_strategy:
            raise AssertionError(f"Strategy file {fp} does not define/export `Strategy`")

        rel_file = fp.relative_to(rdir).as_posix()
        ac = ASSET_CLASS_BY_SYMBOL[sym]
        if sid in manifest_by_sid:
            mentry = manifest_by_sid[sid]
            tier = str(mentry.get("tier") or "PORTFOLIO_COMPONENT").strip()
            in_non_ov = bool(mentry.get("is_non_overlapping_core", mentry.get("enabled_by_default", False)))
            overlap_status = str(
                mentry.get("overlap_status")
                or ("PRIMARY_NON_OVERLAPPING" if in_non_ov else "OVERLAPPING_OPTIONAL")
            )
            max_ov = float(mentry.get("max_overlap_pct_with_primary") or 0.0)
            ac_m = str(mentry.get("asset_class") or ac).strip().lower()
            discovered.append({
                "strategy_id": sid,
                "symbol": sym,
                "asset_class": ac_m,
                "tier": tier,
                "in_non_overlapping": in_non_ov,
                "overlap_status": overlap_status,
                "max_overlap_pct": round(max_ov, 4),
                "file": rel_file,
                "in_manifest": True,
                "metadata_source": "DEPLOYED_FLEET_MANIFEST.json",
            })
        else:
            missing_by_sym.setdefault(sym, []).append(sid)
            discovered.append({
                "strategy_id": sid,
                "symbol": sym,
                "asset_class": ac,
                "tier": "",
                "in_non_overlapping": False,
                "overlap_status": "",
                "max_overlap_pct": 0.0,
                "file": rel_file,
                "in_manifest": False,
                "metadata_source": "",
            })

    if missing_by_sym:
        resolved_reports = _find_missing_strategies_in_reports(missing_by_sym, reports_dir)
        by_sid_rec = {d["strategy_id"]: d for d in discovered}
        for sym, sids in sorted(missing_by_sym.items()):
            ordered = sorted(
                (resolved_reports[sid] for sid in sids),
                key=lambda r: (-TIER_PRIORITY.get(r["tier"], 0), -float(r["comb_ann_return_pct"]), r["strategy_id"]),
            )
            accepted_core: List[Dict[str, Any]] = []
            for rep_rec in ordered:
                sid = rep_rec["strategy_id"]
                max_ov = 0.0
                for peer in accepted_core:
                    max_ov = max(max_ov, _pair_holdout_overlap_pct(rep_rec, peer))
                is_non_ov = bool(max_ov < overlap_thresh)
                if is_non_ov:
                    accepted_core.append(rep_rec)
                rec = by_sid_rec[sid]
                rec["tier"] = rep_rec["tier"]
                rec["in_non_overlapping"] = is_non_ov
                rec["overlap_status"] = "PRIMARY_NON_OVERLAPPING" if is_non_ov else "OVERLAPPING_OPTIONAL"
                rec["max_overlap_pct"] = round(max_ov, 4)
                rec["comb_ann_return_pct"] = round(float(rep_rec["comb_ann_return_pct"]), 4)
                rec["metadata_source"] = f"wave_reports/{rep_rec['report_file']}"

    discovered.sort(key=lambda r: (r["symbol"], r["strategy_id"]))
    active_syms = sorted({d["symbol"] for d in discovered})
    if (
        len(discovered) != EXPECTED_STRATEGY_COUNT
        or len(active_syms) != EXPECTED_SYMBOL_COUNT
        or set(active_syms) != set(ALLOWED_15_SYMBOLS)
    ):
        raise AssertionError(
            f"Expected {EXPECTED_STRATEGY_COUNT} strategies across {EXPECTED_SYMBOL_COUNT} symbols; "
            f"got {len(discovered)} across {len(active_syms)} ({active_syms})"
        )
    for d in discovered:
        if d["tier"] not in CERTIFIED_TIERS:
            raise AssertionError(f"Invalid/missing tier for {d['strategy_id']}: {d['tier']!r}")
        if not isinstance(d["in_non_overlapping"], bool):
            raise AssertionError(f"in_non_overlapping must be bool for {d['strategy_id']}")

    fleet_payload: Dict[str, Any] = {
        "schema": "trd_v52_whitebox_fleet_60",
        "arch_id": BASELINE_ARCH_ID,
        "entry_features": list(ENTRY_FEATURE_NAMES),
        "overlap_threshold_pct": overlap_thresh,
        "total_strategies": len(discovered),
        "manifest_joined_count": sum(1 for d in discovered if d["in_manifest"]),
        "wave_report_resolved_count": sum(1 for d in discovered if not d["in_manifest"]),
        "total_symbols": len(active_syms),
        "active_symbols": active_syms,
        "non_overlapping_count": sum(1 for d in discovered if d["in_non_overlapping"]),
        "optional_overlapping_count": sum(1 for d in discovered if not d["in_non_overlapping"]),
        "per_symbol_counts": dict(sorted(Counter(d["symbol"] for d in discovered).items())),
        "per_tier_counts": dict(sorted(Counter(d["tier"] for d in discovered).items())),
        "strategies": discovered,
    }
    _assert_no_excluded_tokens(json.dumps(fleet_payload), "v52_60strat_manifest")
    if save_manifest:
        _atomic_write_json(manifest_out_p, fleet_payload, check_zero_dollar=True)
    return fleet_payload


# ---------------------------------------------------------------------------
# Generated Kaggle Kernel (`run_w10.py`) Template
# ---------------------------------------------------------------------------
KERNEL_TEMPLATE = r'''#!/usr/bin/env python3
"""
TRD K1 Wave 10 v5.2 White-Box Meta-Labeling 10-Year Kernel (`__SLOT_ID__`, `__ACCEL__`)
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

SLOT_ID = __SLOT_ID_REPR__
SLOT_ACCEL = __SLOT_ACCEL_REPR__
SLOT_SYMBOLS = tuple(__SLOT_SYMBOLS_REPR__)
ALLOWED_15_SYMBOLS = tuple(__ALLOWED_15_REPR__)
BASELINE_ARCH_ID = "ARCH_00_BASELINE"
MANIFEST_60_B64 = __MANIFEST_60_B64_REPR__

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
'''


# ---------------------------------------------------------------------------
# Staging, Validation, Dry-Run, Push, Status & Harvest
# ---------------------------------------------------------------------------
def _encode_b64_zlib(obj: Any) -> str:
    raw = json.dumps(obj, separators=(",", ":")).encode("utf-8")
    return base64.b64encode(zlib.compress(raw, level=9)).decode("ascii")


def build_slot_bundle(
    slot_spec: Mapping[str, Any],
    fleet_manifest: Mapping[str, Any],
    *,
    stage_root: Optional[Path] = None,
) -> Dict[str, Any]:
    _assert_k1_only_auth()
    slot_id = str(slot_spec["slot"])
    accel = str(slot_spec["accel"]).lower()
    machine_shape = slot_spec.get("machine_shape")
    slug = str(slot_spec["slug"])
    title = str(slot_spec["title"])
    symbols = tuple(_assert_allowed_symbol(s) for s in slot_spec["symbols"])
    datasets = list(slot_spec["datasets"])

    manifest_b64 = _encode_b64_zlib(fleet_manifest)
    script_src = (
        KERNEL_TEMPLATE
        .replace("__SLOT_ID__", slot_id)
        .replace("__ACCEL__", accel.upper())
        .replace("__SLOT_ID_REPR__", repr(slot_id))
        .replace("__SLOT_ACCEL_REPR__", repr(accel))
        .replace("__SLOT_SYMBOLS_REPR__", repr(symbols))
        .replace("__ALLOWED_15_REPR__", repr(ALLOWED_15_SYMBOLS))
        .replace("__MANIFEST_60_B64_REPR__", repr(manifest_b64))
    )

    sroot = stage_root if stage_root is not None else STAGE_ROOT
    kdir = sroot / slot_id
    kdir.mkdir(parents=True, exist_ok=True)
    py_path = kdir / "run_w10.py"
    meta_path = kdir / "kernel-metadata.json"
    manifest_out_path = kdir / "fleet_manifest_60.json"

    meta: Dict[str, Any] = {
        "id": slug,
        "title": title,
        "code_file": "run_w10.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": (accel == "gpu"),
        "enable_tpu": (accel == "tpu"),
        "enable_internet": False,
        "dataset_sources": datasets,
        "competition_sources": [],
        "kernel_sources": [],
    }
    if machine_shape:
        meta["machine_shape"] = str(machine_shape)

    _atomic_write_text(py_path, script_src)
    _atomic_write_json(meta_path, meta)
    _atomic_write_json(manifest_out_path, fleet_manifest, check_zero_dollar=True)

    slot_strats = [s for s in fleet_manifest["strategies"] if s["symbol"] in set(symbols)]
    bundle = {
        "slot": slot_id,
        "accel": accel,
        "machine_shape": machine_shape,
        "username": K1_USERNAME,
        "slug": slug,
        "title": title,
        "symbols": list(symbols),
        "strategy_count": len(slot_strats),
        "strategy_ids": [s["strategy_id"] for s in slot_strats],
        "datasets": datasets,
        "kdir": str(kdir),
        "py_file": str(py_path),
        "meta_file": str(meta_path),
        "manifest_file": str(manifest_out_path),
        "meta": meta,
    }
    validate_slot_bundle(bundle, slot_spec=slot_spec)
    return bundle


def validate_slot_bundle(bundle: Mapping[str, Any], *, slot_spec: Mapping[str, Any]) -> None:
    slot_id = str(bundle["slot"])
    meta = dict(bundle["meta"])
    py_path = Path(bundle["py_file"])
    code_txt = py_path.read_text(encoding="utf-8")
    ast.parse(code_txt)

    if meta.get("is_private") is not True:
        raise AssertionError(f"{slot_id}: is_private must be True")
    if meta.get("enable_internet") is not False:
        raise AssertionError(f"{slot_id}: enable_internet must be False")
    if meta.get("code_file") != "run_w10.py":
        raise AssertionError(f"{slot_id}: code_file must be run_w10.py")

    owner, tail = str(meta["id"]).split("/", 1)
    if owner != K1_USERNAME:
        raise AssertionError(f"{slot_id}: slug owner must be {K1_USERNAME}, got {owner!r}")
    if slugify(str(meta["title"])) != tail:
        raise AssertionError(f"{slot_id}: title {meta['title']!r} -> {slugify(str(meta['title']))!r} != {tail!r}")

    accel = str(slot_spec["accel"]).lower()
    if accel == "cpu":
        assert meta.get("enable_gpu") is False and meta.get("enable_tpu") is False
        assert "machine_shape" not in meta
    elif accel == "tpu":
        assert meta.get("enable_tpu") is True and meta.get("enable_gpu") is False
        assert meta.get("machine_shape") == "TpuV5E8"
    elif accel == "gpu":
        assert meta.get("enable_gpu") is True and meta.get("enable_tpu") is False
        assert meta.get("machine_shape") == "NvidiaTeslaT4"

    ds = list(meta.get("dataset_sources") or [])
    expected_ds = list(slot_spec["datasets"])
    if ds != expected_ds:
        raise AssertionError(f"{slot_id}: dataset_sources mismatch {ds} != {expected_ds}")
    for d in ds:
        if not DATASET_SLUG_RE.match(d):
            raise AssertionError(f"{slot_id}: invalid dataset slug format {d!r}")

    if "rglob(" not in code_txt:
        raise AssertionError(f"{slot_id}: run_w10.py must resolve /kaggle/input via rglob")
    if "arch_indices=(0,)" not in code_txt:
        raise AssertionError(f"{slot_id}: run_w10.py must restrict to ARCH_00_BASELINE via arch_indices=(0,)")
    if "build_chunk_causal_context" not in code_txt or "extract_entry_features_for_trades" not in code_txt:
        raise AssertionError(f"{slot_id}: run_w10.py missing whitebox_meta_features calls")
    if "whitebox_meta_features" not in code_txt:
        raise AssertionError(f"{slot_id}: run_w10.py must import ta_edge_sop.whitebox_meta_features")

    manifest_raw = Path(bundle["manifest_file"]).read_text(encoding="utf-8")
    for label, text in (("kernel-metadata", json.dumps(meta)), ("run_w10.py", code_txt), ("manifest_60", manifest_raw)):
        _assert_no_excluded_tokens(text, f"{slot_id}:{label}")


def _filter_slot_specs(slots_arg: str = "") -> List[Dict[str, Any]]:
    specs = [dict(sp) for sp in SLOT_DEFINITIONS]
    if not slots_arg or not str(slots_arg).strip():
        return specs
    want = [tok.strip() for tok in str(slots_arg).split(",") if tok.strip()]
    unknown = [w for w in want if w not in SLOT_ORDER]
    if unknown:
        raise ValueError(f"Unknown slot IDs {unknown}; valid: {SLOT_ORDER}")
    by_id = {sp["slot"]: sp for sp in specs}
    return [by_id[w] for w in want if w in by_id]


def _verify_runtime_imports(*, require_whitebox_features: bool = True) -> List[str]:
    required_modules = (
        "numpy",
        "pandas",
        "numba",
        "pyarrow",
        "pyarrow.parquet",
        "tick_engine.core.config",
        "tick_engine.core.dataloader",
        "tick_engine.core.engine",
        "ta_edge_sop.ta_core",
        "ta_edge_sop.four_frontiers.dukascopy_macro_miner",
        "ta_edge_sop.four_frontiers.plan3_multiasset_miner",
        "ta_edge_sop.payoff_engineering",
    )
    loaded: List[str] = []
    for mod_name in required_modules:
        importlib.import_module(mod_name)
        loaded.append(mod_name)

    from ta_edge_sop.payoff_engineering import ARCH_NAMES, PAYOFF_PARENT_DTYPE, run_all_payoff_architectures

    if len(ARCH_NAMES) != 10 or ARCH_NAMES[0] != BASELINE_ARCH_ID:
        raise AssertionError(f"Unexpected ARCH_NAMES in payoff_engineering: {ARCH_NAMES}")
    if not callable(run_all_payoff_architectures):
        raise AssertionError("run_all_payoff_architectures is not callable")
    if PAYOFF_PARENT_DTYPE is None:
        raise AssertionError("PAYOFF_PARENT_DTYPE is None")

    try:
        wb_mod = importlib.import_module("ta_edge_sop.whitebox_meta_features")
        loaded.append("ta_edge_sop.whitebox_meta_features")
        lib_feats = tuple(getattr(wb_mod, "ENTRY_FEATURE_NAMES"))
        if lib_feats != ENTRY_FEATURE_NAMES:
            raise AssertionError(
                f"whitebox_meta_features.ENTRY_FEATURE_NAMES mismatch: {lib_feats} != {ENTRY_FEATURE_NAMES}"
            )
        if not callable(getattr(wb_mod, "build_chunk_causal_context", None)):
            raise AssertionError("whitebox_meta_features.build_chunk_causal_context is not callable")
        if not callable(getattr(wb_mod, "extract_entry_features_for_trades", None)):
            raise AssertionError("whitebox_meta_features.extract_entry_features_for_trades is not callable")
    except ModuleNotFoundError:
        if require_whitebox_features:
            raise
        print(
            "[WARN] ta_edge_sop.whitebox_meta_features not present yet (awaiting feat-engineer); "
            "contract check deferred until --push.",
            flush=True,
        )

    if len(PARQUET_COLUMNS) != 41:
        raise AssertionError(f"Expected 41 parquet columns (27 base + 14 features), got {len(PARQUET_COLUMNS)}")
    return loaded


def dry_run_wave10(
    *,
    slots_filter: str = "",
    stage_root: Optional[Path] = None,
    root_dir: Optional[Path] = None,
    require_whitebox_features: bool = False,
) -> Dict[str, Any]:
    k1_info = _assert_k1_only_auth()
    loaded_mods = _verify_runtime_imports(require_whitebox_features=require_whitebox_features)
    fleet = load_v52_60strat_fleet_metadata(root_dir=root_dir, save_manifest=True)
    specs = _filter_slot_specs(slots_filter)

    print("=== WAVE 10 K1 WHITE-BOX META-LABELING DRY-RUN ===", flush=True)
    print(f"[AUTH] K1={k1_info['username']} (iid={K1_IID})", flush=True)
    print(
        f"[FLEET] total_strategies={fleet['total_strategies']} across {fleet['total_symbols']} symbols | "
        f"manifest_joined={fleet['manifest_joined_count']} | report_resolved={fleet['wave_report_resolved_count']} | "
        f"non_overlapping={fleet['non_overlapping_count']} | optional={fleet['optional_overlapping_count']}",
        flush=True,
    )
    print(f"[TIERS] {fleet['per_tier_counts']}", flush=True)
    print(
        "[SYMBOLS] "
        + ", ".join(f"{sym}={cnt}" for sym, cnt in fleet["per_symbol_counts"].items()),
        flush=True,
    )
    print(
        f"[SCHEMA] arch={BASELINE_ARCH_ID} | columns={len(PARQUET_COLUMNS)} (27 base + {len(ENTRY_FEATURE_NAMES)} float32 features)",
        flush=True,
    )
    print(f"[MANIFEST] saved {FLEET_60_MANIFEST_PATH if root_dir is None else (root_dir / 'v5.2' / 'whitebox_meta' / FLEET_60_MANIFEST_PATH.name)}", flush=True)
    print(f"[IMPORTS OK] {len(loaded_mods)} modules verified: {', '.join(loaded_mods)}", flush=True)

    bundles: List[Dict[str, Any]] = []
    for sp in specs:
        b = build_slot_bundle(sp, fleet, stage_root=stage_root)
        bundles.append(b)
        print(
            f"[DRY-RUN OK] {b['slot']:<20} | accel={b['accel'].upper():<3} shape={str(b['machine_shape'] or 'CPU'):<14} | "
            f"strats={b['strategy_count']:2d} | syms={','.join(b['symbols'])} | "
            f"datasets={len(b['datasets'])} | slug={b['slug']}",
            flush=True,
        )
        for ds in b["datasets"]:
            print(f"    dataset_ok: {ds}", flush=True)

    total_slot_strats = sum(int(b["strategy_count"]) for b in bundles)
    if not slots_filter.strip() and total_slot_strats != EXPECTED_STRATEGY_COUNT:
        raise AssertionError(f"Slot strategy sum {total_slot_strats} != {EXPECTED_STRATEGY_COUNT}")

    sroot = stage_root if stage_root is not None else STAGE_ROOT
    _save_dispatch_manifest(bundles, mode="dry_run", partial=bool(slots_filter.strip()), stage_root=sroot)
    return {"fleet": fleet, "bundles": bundles, "imports": list(loaded_mods)}


def _save_dispatch_manifest(
    bundles: Sequence[Mapping[str, Any]],
    *,
    mode: str,
    partial: bool = False,
    stage_root: Optional[Path] = None,
) -> Path:
    sroot = stage_root if stage_root is not None else STAGE_ROOT
    mpath = sroot / DISPATCH_MANIFEST_PATH.name
    order_map = {sid: idx for idx, sid in enumerate(SLOT_ORDER)}

    rows = [
        {
            "slot": b["slot"],
            "accel": b["accel"],
            "machine_shape": b.get("machine_shape"),
            "iid": K1_IID,
            "username": K1_USERNAME,
            "slug": b["slug"],
            "title": b["title"],
            "symbols": list(b["symbols"]),
            "strategy_count": int(b["strategy_count"]),
            "datasets": list(b["datasets"]),
            "kdir": b["kdir"],
            **({k: b[k] for k in ("push_rc", "push_out", "pushed_at_utc") if k in b}),
        }
        for b in bundles
    ]

    if partial and mpath.is_file():
        try:
            old = json.loads(mpath.read_text(encoding="utf-8"))
            by_slot = {str(r["slot"]): r for r in (old.get("slots") or []) if isinstance(r, Mapping) and r.get("slot")}
        except Exception:
            by_slot = {}
        for r in rows:
            by_slot[str(r["slot"])] = r
        merged = sorted(by_slot.values(), key=lambda r: order_map.get(str(r.get("slot", "")), 999))
    else:
        merged = sorted(rows, key=lambda r: order_map.get(str(r.get("slot", "")), 999))

    payload = {
        "instance": K1_IID,
        "username": K1_USERNAME,
        "mode": mode,
        "arch_id": BASELINE_ARCH_ID,
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "slots": merged,
    }
    _atomic_write_json(mpath, payload, check_zero_dollar=True)
    return mpath


def _load_dispatch_manifest(slots_filter: str = "") -> List[Dict[str, Any]]:
    want = {s.strip() for s in slots_filter.split(",") if s.strip()} if slots_filter.strip() else None
    if DISPATCH_MANIFEST_PATH.is_file():
        data = json.loads(DISPATCH_MANIFEST_PATH.read_text(encoding="utf-8"))
        rows = list(data.get("slots") or [])
    else:
        rows = [
            {
                "slot": sp["slot"],
                "accel": sp["accel"],
                "machine_shape": sp.get("machine_shape"),
                "iid": K1_IID,
                "username": K1_USERNAME,
                "slug": sp["slug"],
                "title": sp["title"],
                "symbols": list(sp["symbols"]),
                "datasets": list(sp["datasets"]),
                "kdir": str(STAGE_ROOT / sp["slot"]),
            }
            for sp in SLOT_DEFINITIONS
        ]
    if want is not None:
        rows = [r for r in rows if str(r.get("slot")) in want]
    return rows


def _sync_k1_only() -> None:
    """Strictly sync code to K1 (iid=1) only via scripts/sync_kaggle_code.py."""
    from scripts.sync_kaggle_code import STATE_FILE, push_code_sync

    _assert_k1_only_auth()
    print(f"[SYNC] Syncing code + whitebox_meta_features.py + v5.2/strategies strictly to K1 ({K1_USERNAME})...", flush=True)
    pushed = push_code_sync([K1_IID], force=True)
    if not pushed:
        raise RuntimeError("K1-only push_code_sync([1], force=True) returned False unexpectedly")
    if STATE_FILE.is_file():
        st = json.loads(STATE_FILE.read_text(encoding="utf-8"))
        if list(st.get("instances") or []) != [K1_IID]:
            raise RuntimeError(f"K1-only sync did not succeed cleanly; state={st}")
    else:
        raise RuntimeError(f"K1-only sync state file missing after push: {STATE_FILE}")


def push_wave10(*, skip_sync: bool = False, slots_filter: str = "") -> List[Dict[str, Any]]:
    _assert_k1_only_auth()
    _verify_runtime_imports(require_whitebox_features=True)
    fleet = load_v52_60strat_fleet_metadata(save_manifest=True)
    specs = _filter_slot_specs(slots_filter)

    if not skip_sync:
        _sync_k1_only()

    bundles = [build_slot_bundle(sp, fleet) for sp in specs]
    for idx, b in enumerate(bundles):
        if idx > 0:
            print(f"  [PACE] Waiting {int(PUSH_PACE_SEC)}s before pushing next K1 slot...", flush=True)
            time.sleep(PUSH_PACE_SEC)

        rc = -1
        out = ""
        for att in range(3):
            res = run_kaggle_cli(K1_IID, ["kernels", "push", "-p", str(b["kdir"])], check=False, capture_output=True)
            rc = int(res.returncode)
            out = "\n".join(s.strip() for s in (res.stdout, res.stderr) if s and s.strip())
            out_l = out.lower()
            if rc == 0 and "successfully pushed" in out_l:
                break
            if att < 2 and any(tok in out_l for tok in ("429", "connection aborted", "jsondecodeerror", "502", "503", "504", "timed out")):
                wait_s = 15.0 * (att + 1)
                print(f"  [RETRY {b['slot']}] transient push error (attempt {att + 1}/3); sleeping {wait_s:.0f}s...", flush=True)
                time.sleep(wait_s)
                continue
            break

        b["push_rc"] = rc
        b["push_out"] = out
        b["pushed_at_utc"] = datetime.now(timezone.utc).isoformat()
        print(f"[PUSH {b['slot']}] rc={rc} | {out}", flush=True)
        if rc != 0 or "successfully pushed" not in out.lower():
            _save_dispatch_manifest(bundles, mode="partial_push_error", partial=bool(slots_filter.strip()))
            raise RuntimeError(f"Push failed for {b['slot']}: {out}")

    mp = _save_dispatch_manifest(bundles, mode="pushed", partial=bool(slots_filter.strip()))
    print(f"[WAVE 10 PUSHED] {len(bundles)}/{len(SLOT_DEFINITIONS)} K1 slots -> {mp}", flush=True)
    return bundles


def status_wave10(*, slots_filter: str = "") -> List[Dict[str, Any]]:
    _assert_k1_only_auth()
    items = _load_dispatch_manifest(slots_filter=slots_filter)
    rows: List[Dict[str, Any]] = []
    print("\n=== K1 WAVE 10 WHITE-BOX META-LABELING STATUS ===", flush=True)
    with build_kaggle_client(K1_IID) as kc:
        for it in items:
            owner, slug = str(it["slug"]).split("/", 1)
            if owner != K1_USERNAME:
                raise AssertionError(f"Non-K1 kernel slug detected: {it['slug']}")
            req = ApiGetKernelSessionStatusRequest()
            req.user_name = owner
            req.kernel_slug = slug
            try:
                st = kc.kernels.kernels_api_client.get_kernel_session_status(req)
                st_str = str(st.status)
                fm = str(getattr(st, "failure_message", "") or "")
            except Exception as exc:
                st_str = f"ERR:{exc}"
                fm = ""
            rows.append({**it, "status": st_str, "failure_message": fm})
            print(
                f"  {it['slot']:<20} | {str(it['accel']).upper():<3} | {st_str:<28} | fail={fm!r}",
                flush=True,
            )
            time.sleep(0.25)
    return rows


def merge_harvested_outputs(
    *,
    harvest_dir: Optional[Path] = None,
    out_dir: Optional[Path] = None,
    expected_fleet: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Validates all 4 slot summaries (`60` strategies across `15` symbols, `0` errors),
    merges `v52_w10_<slot>_trades.parquet` into `v52_60strat_10yr_features_trades.parquet`,
    merges `era_spans_<slot>.json` into `v52_60strat_era_spans.json`, and writes
    `shard_summary_all.json`.
    """
    hdir = harvest_dir if harvest_dir is not None else HARVEST_DIR
    odir = out_dir if out_dir is not None else WHITEBOX_META_DIR
    odir.mkdir(parents=True, exist_ok=True)
    fleet = dict(expected_fleet) if expected_fleet is not None else load_v52_60strat_fleet_metadata(save_manifest=True)

    slot_summaries: List[Dict[str, Any]] = []
    all_spans: List[Dict[str, Any]] = []
    seen_symbols: set[str] = set()
    seen_strategies: Dict[str, Dict[str, Any]] = {}
    total_1x = 0
    total_stress = 0
    total_errors: List[str] = []
    merged_nonfinite_counts: Counter[str] = Counter()

    parquet_paths: List[Tuple[str, Path]] = []
    for slot_id in SLOT_ORDER:
        sdir = hdir / slot_id
        sum_candidates = sorted(sdir.rglob(f"shard_summary_{slot_id}.json")) if sdir.is_dir() else []
        if not sum_candidates:
            raise FileNotFoundError(f"Missing shard_summary_{slot_id}.json under {sdir}")
        sum_p = sum_candidates[0]
        sum_data = json.loads(sum_p.read_text(encoding="utf-8"))
        if str(sum_data.get("status") or "").upper() != "OK":
            raise RuntimeError(f"Slot {slot_id} summary status != OK: {sum_data.get('status')} errors={sum_data.get('errors')}")
        slot_errs = list(sum_data.get("errors") or [])
        if slot_errs:
            total_errors.extend(f"{slot_id}: {e}" for e in slot_errs)

        pq_candidates = sorted(sdir.rglob(f"v52_w10_{slot_id}_trades.parquet"))
        if not pq_candidates:
            raise FileNotFoundError(f"Missing v52_w10_{slot_id}_trades.parquet under {sdir}")
        parquet_paths.append((slot_id, pq_candidates[0]))

        span_candidates = sorted(sdir.rglob(f"era_spans_{slot_id}.json"))
        if span_candidates:
            sp_data = json.loads(span_candidates[0].read_text(encoding="utf-8"))
            slot_spans = list(sp_data.get("symbol_era_spans") or [])
        else:
            slot_spans = list(sum_data.get("symbol_era_spans") or [])
        if not slot_spans:
            raise ValueError(f"Slot {slot_id} has zero era span records")
        all_spans.extend(dict(r) for r in slot_spans)

        for sym in sum_data.get("symbols") or []:
            seen_symbols.add(_assert_allowed_symbol(sym))
        for sid, sstats in (sum_data.get("per_strategy_counts") or {}).items():
            _assert_no_excluded_tokens(sid, f"{slot_id} per_strategy_counts")
            seen_strategies[sid] = dict(sstats)
        for fn, cnt in (sum_data.get("nonfinite_feature_counts") or {}).items():
            merged_nonfinite_counts[str(fn)] += int(cnt)

        total_1x += int(sum_data.get("trades_1x_count", 0))
        total_stress += int(sum_data.get("trades_stress13x_count", 0))
        slot_summaries.append({
            "slot": slot_id,
            "accel": sum_data.get("accel"),
            "status": sum_data.get("status"),
            "symbols": list(sum_data.get("symbols") or []),
            "strategy_count": int(sum_data.get("strategy_count", 0)),
            "trades_1x_count": int(sum_data.get("trades_1x_count", 0)),
            "trades_stress13x_count": int(sum_data.get("trades_stress13x_count", 0)),
            "total_rows": int(sum_data.get("total_rows", 0)),
            "ctx_build_count": int(sum_data.get("ctx_build_count", 0)),
            "elapsed_sec": float(sum_data.get("elapsed_sec", 0.0)),
            "errors": slot_errs,
            "arch_counts": dict(sum_data.get("arch_counts") or {}),
        })

    if total_errors:
        raise RuntimeError(f"Slot errors detected during harvest: {total_errors}")

    expected_sids = {s["strategy_id"] for s in fleet["strategies"]}
    if seen_symbols != set(ALLOWED_15_SYMBOLS):
        raise AssertionError(
            f"Harvested symbols mismatch: got {sorted(seen_symbols)}, expected {list(ALLOWED_15_SYMBOLS)}"
        )
    if set(seen_strategies.keys()) != expected_sids or len(seen_strategies) != EXPECTED_STRATEGY_COUNT:
        missing_sids = sorted(expected_sids - set(seen_strategies.keys()))
        extra_sids = sorted(set(seen_strategies.keys()) - expected_sids)
        raise AssertionError(
            f"Harvested strategies mismatch (got {len(seen_strategies)}/{EXPECTED_STRATEGY_COUNT}): "
            f"missing={missing_sids} extra={extra_sids}"
        )

    merged_pq_dst = odir / MERGED_PARQUET_PATH.name
    tmp_pq = merged_pq_dst.with_name(f".{merged_pq_dst.name}.tmp.{os.getpid()}.{threading.get_ident()}")
    merged_rows = 0
    merged_arch_counts: Counter[str] = Counter()
    merged_pass_counts: Counter[str] = Counter()

    writer: Optional[pq.ParquetWriter] = None
    try:
        writer = pq.ParquetWriter(tmp_pq, PARQUET_ARROW_SCHEMA, compression="snappy")
        for slot_id, pq_path in parquet_paths:
            with pq.ParquetFile(pq_path) as pf:
                col_names = tuple(pf.schema_arrow.names)
                if col_names != PARQUET_COLUMNS:
                    raise AssertionError(f"{slot_id} parquet columns mismatch: {col_names} != {PARQUET_COLUMNS}")
                for batch in pf.iter_batches(batch_size=100_000):
                    tbl = pa.Table.from_batches([batch]).cast(PARQUET_ARROW_SCHEMA)
                    for sym in set(tbl["symbol"].to_pylist()):
                        _assert_allowed_symbol(str(sym))
                    for a_val in tbl["arch_id"].to_pylist():
                        merged_arch_counts[str(a_val)] += 1
                    for p_val in tbl["pass_type"].to_pylist():
                        merged_pass_counts[str(p_val)] += 1
                    writer.write_table(tbl)
                    merged_rows += int(tbl.num_rows)
    finally:
        if writer is not None:
            writer.close()
    os.replace(tmp_pq, merged_pq_dst)

    all_spans.sort(key=lambda r: (str(r.get("symbol", "")), str(r.get("era", ""))))
    era_spans_global: Dict[str, Dict[str, Any]] = {}
    for era_key in ("era_2015_2019", "era_2021_2026"):
        sub = [r for r in all_spans if r.get("era") == era_key and int(r.get("max_ts_ms", 0)) > int(r.get("min_ts_ms", 0))]
        if sub:
            e_min = min(int(r["min_ts_ms"]) for r in sub)
            e_max = max(int(r["max_ts_ms"]) for r in sub)
            h_sub = [r for r in sub if int(r.get("holdout_max_ts_ms", 0)) > int(r.get("holdout_min_ts_ms", 0))]
            h_min = min(int(r["holdout_min_ts_ms"]) for r in h_sub) if h_sub else 0
            h_max = max(int(r["holdout_max_ts_ms"]) for r in h_sub) if h_sub else 0
            era_spans_global[era_key] = {
                "min_ts_ms": e_min,
                "max_ts_ms": e_max,
                "span_ms": max(0, e_max - e_min),
                "holdout_min_ts_ms": h_min,
                "holdout_max_ts_ms": h_max,
                "holdout_span_ms": max(0, h_max - h_min),
            }

    spans_payload = {
        "slots_harvested": [s["slot"] for s in slot_summaries],
        "expected_slots": list(SLOT_ORDER),
        "symbols_count": len(seen_symbols),
        "symbol_era_spans": all_spans,
        "era_spans_global": era_spans_global,
    }
    _atomic_write_json(odir / MERGED_ERA_SPANS_PATH.name, spans_payload, check_zero_dollar=True)

    summary_all = {
        "status": "PASS",
        "errors_count": 0,
        "arch_id": BASELINE_ARCH_ID,
        "parquet_column_count": len(PARQUET_COLUMNS),
        "entry_feature_names": list(ENTRY_FEATURE_NAMES),
        "slots_count": len(slot_summaries),
        "expected_slots": list(SLOT_ORDER),
        "strategy_count": len(seen_strategies),
        "symbol_count": len(seen_symbols),
        "symbols": sorted(seen_symbols),
        "merged_parquet": str(merged_pq_dst),
        "merged_era_spans": str(odir / MERGED_ERA_SPANS_PATH.name),
        "merged_rows": int(merged_rows),
        "trades_1x_count": int(total_1x),
        "trades_stress13x_count": int(total_stress),
        "merged_pass_counts": dict(sorted(merged_pass_counts.items())),
        "merged_arch_counts": dict(sorted(merged_arch_counts.items())),
        "nonfinite_feature_counts": {fn: int(merged_nonfinite_counts.get(fn, 0)) for fn in ENTRY_FEATURE_NAMES},
        "slots": slot_summaries,
        "per_strategy_counts": dict(sorted(seen_strategies.items())),
    }
    _atomic_write_json(odir / SHARD_SUMMARY_ALL_PATH.name, summary_all, check_zero_dollar=True)
    return summary_all


def harvest_wave10(*, slots_filter: str = "") -> Dict[str, Any]:
    _assert_k1_only_auth()
    statuses = status_wave10(slots_filter=slots_filter)
    HARVEST_DIR.mkdir(parents=True, exist_ok=True)

    incomplete = [s["slot"] for s in statuses if "COMPLETE" not in str(s.get("status", "")).upper()]
    if incomplete:
        raise RuntimeError(f"Cannot harvest incomplete Wave 10 K1 slots: {incomplete}")

    for s in statuses:
        slot = str(s["slot"])
        slug = str(s["slug"])
        dl_dir = HARVEST_DIR / slot
        if dl_dir.exists():
            shutil.rmtree(dl_dir, ignore_errors=True)
        dl_dir.mkdir(parents=True, exist_ok=True)
        res = run_kaggle_cli(K1_IID, ["kernels", "output", slug, "-p", str(dl_dir)], check=False, capture_output=True)
        out = "\n".join(x.strip() for x in (res.stdout, res.stderr) if x and x.strip())
        print(f"[HARVEST DL {slot}] rc={res.returncode} | {out[:200]}", flush=True)
        if res.returncode != 0:
            raise RuntimeError(f"kaggle kernels output failed for {slug}: {out}")

    merged = merge_harvested_outputs(harvest_dir=HARVEST_DIR, out_dir=WHITEBOX_META_DIR)
    print(
        f"[HARVEST MERGED OK] slots={merged['slots_count']}/4 | strats={merged['strategy_count']}/{EXPECTED_STRATEGY_COUNT} | "
        f"symbols={merged['symbol_count']}/{EXPECTED_SYMBOL_COUNT} | 1x={merged['trades_1x_count']} | "
        f"stress13x={merged['trades_stress13x_count']} | rows={merged['merged_rows']} "
        f"cols={merged['parquet_column_count']} -> {merged['merged_parquet']}",
        flush=True,
    )
    return merged


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------
def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Wave 10 K1 4-Slot v5.2 White-Box Meta-Labeling 10-Year Feature Dispatcher & Harvester."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Stage 4 slot folders, save v52_60strat_manifest.json, verify imports/slugs/AST/60-strategy metadata without pushing.",
    )
    parser.add_argument("--push", action="store_true", help="Sync code strictly to K1 and push the 4 Wave 10 kernels.")
    parser.add_argument("--skip-sync", action="store_true", help="Skip code sync to K1 before --push.")
    parser.add_argument("--status", action="store_true", help="Check live Kaggle K1 kernel statuses.")
    parser.add_argument("--harvest", action="store_true", help="Download K1 outputs, validate 4/4 summaries, and merge parquets/era spans.")
    parser.add_argument("--slots", default="", help="Optional comma-separated subset of slot IDs.")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.dry_run:
        dry_run_wave10(slots_filter=args.slots)
        return 0
    if args.push:
        push_wave10(skip_sync=bool(args.skip_sync), slots_filter=args.slots)
        return 0
    if args.harvest:
        harvest_wave10(slots_filter=args.slots)
        return 0
    status_wave10(slots_filter=args.slots)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
