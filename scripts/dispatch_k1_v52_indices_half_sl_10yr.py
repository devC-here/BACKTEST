#!/usr/bin/env python3
"""
Wave 12 K1 4-Slot Tick-Exact 19-Index-Strategy Tight-SL Variant Dispatcher
(`scripts/dispatch_k1_v52_indices_half_sl_10yr.py`)
==========================================================================
Stages, self-tests, validates, pushes, monitors, and harvests 4 concurrent Kaggle
`K1` (`devchaudharyyyy`) kernels evaluating all `19` certified Index strategies
across the `6` Index symbols (`DJI30`, `FRXEUR`, `GER40`, `HKXHKD`, `SPXUSD`,
`UKXGBP`) on 10-year raw ticks (`1x` and `stress13x`) with a SINGLE
`generate_signals` pass per `(chunk, strategy, pass_type)` fanned into `5`
Numba tick-exact `SL_VARIANTS` (keeping `tp_a` untouched):

  1. `IDX_SL_100_BASE`   : 1.00x SL, max_lot = 2.00 (exact Wave 10 parity anchor)
  2. `IDX_SL_050_TRUE1R` : 0.50x SL, max_lot = 4.00 (true USD 75 = 1.0R risk)
  3. `IDX_SL_050_CAP2`   : 0.50x SL, max_lot = 2.00 (strict 2.00-lot cap check)
  4. `IDX_SL_060_TRUE1R` : 0.60x SL, max_lot = 2.00 / 0.60 (true USD 75 = 1.0R)
  5. `IDX_SL_070_TRUE1R` : 0.70x SL, max_lot = 2.00 / 0.70 (true USD 75 = 1.0R)

4 Parallel K1 Slots:
  1. `w12_cpu_ger40`    (CPU):          GER40
  2. `w12_tpu_us_idx`   (TPU TpuV5E8):  DJI30, SPXUSD
  3. `w12_gpu1_hkx`     (GPU Tesla T4): HKXHKD
  4. `w12_gpu2_ukx_frx` (GPU Tesla T4): UKXGBP, FRXEUR

Safety & Governance:
  - Strictly K1 (`iid == 1`, `devchaudharyyyy`) ONLY; never reads `.kaggle_accounts`
    or touches K2..K5.
  - Embeds all 19 exact local patched strategy `.py` files compressed & base64-encoded
    inside `run_w12_idx_sl.py` (`STRAT_SOURCES_19_B64`) with SHA256 verification so
    patched `GER40` `atr_norm` @ `75.0` strategies run verbatim on K1 with zero
    dependence on stale copies in `code-sync`.
  - Enforces `"is_private": true` and `"enable_internet": false`.
  - Dynamic `_excluded_symbol_tokens()` guard: zero literal excluded-symbol tokens
    anywhere in code, staged manifests, or rendered kernel scripts.
  - Zero bare currency symbols anywhere in code comments, JSON, logs, or manifests.

Usage (PowerShell 5.1, OPENBLAS_NUM_THREADS=1):
  .venv\\Scripts\\python.exe -u scripts/dispatch_k1_v52_indices_half_sl_10yr.py --self-test
  .venv\\Scripts\\python.exe -u scripts/dispatch_k1_v52_indices_half_sl_10yr.py --dry-run
  .venv\\Scripts\\python.exe -u scripts/dispatch_k1_v52_indices_half_sl_10yr.py --push [--skip-sync]
  .venv\\Scripts\\python.exe -u scripts/dispatch_k1_v52_indices_half_sl_10yr.py --status
  .venv\\Scripts\\python.exe -u scripts/dispatch_k1_v52_indices_half_sl_10yr.py --harvest
"""
from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import ast
import base64
from collections import Counter
from collections.abc import Mapping
from datetime import datetime, timezone
import hashlib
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
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from ta_edge_sop.kaggle_accounts import (  # noqa: E402
    CODE_SYNC_SLUG,
    build_kaggle_client,
    get_instance_info,
    run_kaggle_cli,
)

K1_IID: int = 1
K1_USERNAME: str = "devchaudharyyyy"
MACRO_HUB_USER: str = "devchaudharyyy2"
PUSH_PACE_SEC: float = 8.0
EXPECTED_STRATEGY_COUNT: int = 19
EXPECTED_SYMBOL_COUNT: int = 6
EXPECTED_RISK_USD: float = 75.0
EXPECTED_MIN_LOT: float = 0.01
EXPECTED_MAX_LOT: float = 2.0
PARQUET_COMPRESSION: str = "zstd"
CANON_ERAS: Tuple[str, str] = ("era_2015_2019", "era_2021_2026")
PASS_TYPES: Tuple[str, str] = ("1x", "stress13x")
_FORBIDDEN_CURRENCY_CHAR: str = chr(36)

INDICES_6_SYMBOLS: Tuple[str, ...] = (
    "DJI30",
    "FRXEUR",
    "GER40",
    "HKXHKD",
    "SPXUSD",
    "UKXGBP",
)

SL_VARIANTS: Tuple[Tuple[str, float, float], ...] = (
    ("IDX_SL_100_BASE", 1.00, 1.0),
    ("IDX_SL_050_TRUE1R", 0.50, 2.0),
    ("IDX_SL_050_CAP2", 0.50, 1.0),
    ("IDX_SL_060_TRUE1R", 0.60, 1.0 / 0.60),
    ("IDX_SL_070_TRUE1R", 0.70, 1.0 / 0.70),
)
SL_VARIANT_IDS: Tuple[str, ...] = tuple(v[0] for v in SL_VARIANTS)
BASE_VARIANT_ID: str = "IDX_SL_100_BASE"

V52_DIR: Path = ROOT_DIR / "v5.2"
V52_STRATEGIES_DIR: Path = V52_DIR / "strategies"
WHITEBOX_META_DIR: Path = V52_DIR / "whitebox_meta"
FLEET_60_MANIFEST_PATH: Path = WHITEBOX_META_DIR / "v52_60strat_manifest.json"
W10_PARQUET_PATH: Path = WHITEBOX_META_DIR / "v52_60strat_10yr_features_trades.parquet"

STAGE_ROOT: Path = ROOT_DIR / "kaggle_runs" / "wave12_indices_half_sl"
HARVEST_DIR: Path = STAGE_ROOT / "harvest"
DISPATCH_MANIFEST_PATH: Path = STAGE_ROOT / "wave12_dispatch_manifest.json"

OUT_DIR: Path = V52_DIR / "indices_half_sl"
MERGED_PARQUET_PATH: Path = OUT_DIR / "v52_19idx_10yr_sl_variants_trades.parquet"
MERGED_MANIFEST_PATH: Path = OUT_DIR / "v52_19idx_sl_variants_manifest.json"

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
    "w12_cpu_ger40",
    "w12_tpu_us_idx",
    "w12_gpu1_hkx",
    "w12_gpu2_ukx_frx",
)

SLOT_DEFINITIONS: Tuple[Dict[str, Any], ...] = (
    {
        "slot": "w12_cpu_ger40",
        "accel": "cpu",
        "machine_shape": None,
        "slug": f"{K1_USERNAME}/trd-k1-w12-cpu-idx-ger40",
        "title": "TRD K1 W12 CPU IDX GER40",
        "symbols": ("GER40",),
        "datasets": (
            f"{MACRO_HUB_USER}/trd-10yr-macro-ger40",
            f"{K1_USERNAME}/{CODE_SYNC_SLUG}",
        ),
    },
    {
        "slot": "w12_tpu_us_idx",
        "accel": "tpu",
        "machine_shape": "TpuV5E8",
        "slug": f"{K1_USERNAME}/trd-k1-w12-tpu-idx-dji-spx",
        "title": "TRD K1 W12 TPU IDX DJI SPX",
        "symbols": ("DJI30", "SPXUSD"),
        "datasets": (
            f"{MACRO_HUB_USER}/trd-10yr-macro-dji30",
            f"{MACRO_HUB_USER}/trd-10yr-macro-spxusd",
            f"{K1_USERNAME}/{CODE_SYNC_SLUG}",
        ),
    },
    {
        "slot": "w12_gpu1_hkx",
        "accel": "gpu",
        "machine_shape": "NvidiaTeslaT4",
        "slug": f"{K1_USERNAME}/trd-k1-w12-gpu1-idx-hkx",
        "title": "TRD K1 W12 GPU1 IDX HKX",
        "symbols": ("HKXHKD",),
        "datasets": (
            f"{MACRO_HUB_USER}/trd-10yr-macro-hkxhkd",
            f"{K1_USERNAME}/{CODE_SYNC_SLUG}",
        ),
    },
    {
        "slot": "w12_gpu2_ukx_frx",
        "accel": "gpu",
        "machine_shape": "NvidiaTeslaT4",
        "slug": f"{K1_USERNAME}/trd-k1-w12-gpu2-idx-ukx-frx",
        "title": "TRD K1 W12 GPU2 IDX UKX FRX",
        "symbols": ("UKXGBP", "FRXEUR"),
        "datasets": (
            f"{MACRO_HUB_USER}/trd-10yr-macro-ukxgbp",
            f"{MACRO_HUB_USER}/trd-10yr-macro-frxeur",
            f"{K1_USERNAME}/{CODE_SYNC_SLUG}",
        ),
    },
)

DATASET_SLUG_RE = re.compile(r"\A[a-z0-9][a-z0-9-]*/[a-z0-9][a-z0-9-]*\Z")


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


def _assert_zero_currency_char(text: str, context: str = "") -> None:
    if _FORBIDDEN_CURRENCY_CHAR in text:
        raise AssertionError(f"Forbidden bare currency symbol detected in {context or 'payload'}")


def _assert_allowed_index_symbol(symbol: str) -> str:
    sym = str(symbol).strip().upper().split(".", 1)[0]
    if not sym:
        raise ValueError("Empty symbol identifier")
    _assert_no_excluded_tokens(sym, f"symbol {sym!r}")
    if sym not in INDICES_6_SYMBOLS:
        raise AssertionError(f"Symbol {sym!r} is outside the 6 allow-listed Index symbols {INDICES_6_SYMBOLS}")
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


def _sanitize_zero_currency(obj: Any) -> Any:
    if isinstance(obj, Mapping):
        return {str(k): _sanitize_zero_currency(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_zero_currency(v) for v in obj]
    if isinstance(obj, str):
        return obj.replace(_FORBIDDEN_CURRENCY_CHAR, "") if _FORBIDDEN_CURRENCY_CHAR in obj else obj
    if isinstance(obj, float):
        if math.isinf(obj):
            return 99.99 if obj > 0 else -99.99
        return round(obj, 6) if math.isfinite(obj) else 0.0
    if isinstance(obj, Path):
        return str(obj).replace(_FORBIDDEN_CURRENCY_CHAR, "")
    return obj


def _atomic_write_text(path: Path, text: str, check_zero_currency: bool = True) -> None:
    if check_zero_currency:
        _assert_zero_currency_char(text, str(path))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = path.with_name(f".{path.name}.tmp.{os.getpid()}.{threading.get_ident()}")
    tmp_p.write_text(text, encoding="utf-8")
    os.replace(tmp_p, path)


def _atomic_write_json(path: Path, payload: Any, check_zero_currency: bool = True) -> None:
    clean = _sanitize_zero_currency(payload) if check_zero_currency else payload
    text = json.dumps(clean, indent=2)
    _atomic_write_text(path, text, check_zero_currency=check_zero_currency)


def _encode_b64_zlib(obj: Any) -> str:
    raw = json.dumps(obj, separators=(",", ":")).encode("utf-8")
    return base64.b64encode(zlib.compress(raw, level=9)).decode("ascii")


def _decode_b64_zlib(blob: str) -> Any:
    return json.loads(zlib.decompress(base64.b64decode(blob.encode("ascii"))).decode("utf-8"))


# ---------------------------------------------------------------------------
# 19-Index Strategy Discovery, Sizing Assertion & Exact Source Embedding
# ---------------------------------------------------------------------------
def _inspect_strategy_sizing_ast(src_txt: str, sid: str) -> Dict[str, Any]:
    tree = ast.parse(src_txt, filename=f"{sid}.py")
    strat_cls_node: Optional[ast.ClassDef] = None
    target_cls_name: Optional[str] = None
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "Strategy":
            strat_cls_node = node
            break
        if isinstance(node, ast.Assign):
            if any(isinstance(t, ast.Name) and t.id == "Strategy" for t in node.targets):
                if isinstance(node.value, ast.Name):
                    target_cls_name = node.value.id
    if strat_cls_node is None and target_cls_name:
        for node in tree.body:
            if isinstance(node, ast.ClassDef) and node.name == target_cls_name:
                strat_cls_node = node
                break
    if strat_cls_node is None:
        raise AssertionError(f"Strategy {sid}: could not locate exported Strategy class in AST")

    attrs: Dict[str, Any] = {}
    for stmt in strat_cls_node.body:
        if isinstance(stmt, ast.Assign):
            for tgt in stmt.targets:
                if isinstance(tgt, ast.Name) and tgt.id in ("sizing_mode", "target_risk_usd", "min_lot", "max_lot"):
                    attrs[tgt.id] = ast.literal_eval(stmt.value)
    return attrs


def load_v52_19idx_manifest_and_sources(
    root_dir: Optional[Path] = None,
) -> Tuple[Dict[str, Any], Dict[str, str]]:
    """
    Loads the exact 19 Index strategies across the 6 allow-listed Index symbols
    from `v5.2/whitebox_meta/v52_60strat_manifest.json`, reads exact local raw
    bytes of all 19 `.py` files (capturing patched GER40 `atr_norm` @ `75.0`),
    asserts `sizing_mode == "atr_norm"`, `target_risk_usd == 75.0`, `min_lot == 0.01`,
    and `max_lot == 2.0` via BOTH AST and live class instantiation, and returns
    `(manifest_19, sources_utf8_by_sid)`.
    """
    rdir = root_dir if root_dir is not None else ROOT_DIR
    m60_path = rdir / "v5.2" / "whitebox_meta" / FLEET_60_MANIFEST_PATH.name
    if not m60_path.is_file():
        raise FileNotFoundError(f"Missing 60-strategy manifest: {m60_path}")

    from ta_edge_sop.four_frontiers.dukascopy_macro_miner import register_macro_miner_specs
    from tick_engine.core.config import PIP_SIZES

    register_macro_miner_specs()

    m60 = json.loads(m60_path.read_text(encoding="utf-8"))
    raw_idx = [
        dict(s) for s in (m60.get("strategies") or [])
        if str(s.get("symbol") or "").strip().upper() in INDICES_6_SYMBOLS
    ]
    if len(raw_idx) != EXPECTED_STRATEGY_COUNT:
        raise AssertionError(
            f"Expected {EXPECTED_STRATEGY_COUNT} Index strategies in {m60_path}, found {len(raw_idx)}"
        )

    raw_idx.sort(key=lambda r: (str(r["symbol"]).upper(), str(r["strategy_id"])))
    strategies_19: List[Dict[str, Any]] = []
    sources_by_sid: Dict[str, str] = {}
    seen_syms: set[str] = set()
    seen_sids: set[str] = set()

    for entry in raw_idx:
        sym = _assert_allowed_index_symbol(str(entry["symbol"]))
        sid = str(entry["strategy_id"]).strip()
        if not sid or sid in seen_sids:
            raise ValueError(f"Invalid or duplicate strategy_id: {sid!r}")
        seen_sids.add(sid)
        seen_syms.add(sym)
        _assert_no_excluded_tokens(sid, f"strategy_id {sid}")

        rel_file = str(entry["file"])
        fp = rdir / rel_file
        if not fp.is_file():
            raise FileNotFoundError(f"Missing local strategy file: {fp}")
        raw_bytes = fp.read_bytes()
        sha256_hex = hashlib.sha256(raw_bytes).hexdigest()
        src_txt = raw_bytes.decode("utf-8")
        if src_txt.encode("utf-8") != raw_bytes:
            raise AssertionError(f"UTF-8 round-trip mismatch for {fp}")
        _assert_no_excluded_tokens(src_txt, str(fp))
        _assert_zero_currency_char(src_txt, str(fp))

        # 1) AST-level attribute verification
        ast_attrs = _inspect_strategy_sizing_ast(src_txt, sid)
        if str(ast_attrs.get("sizing_mode") or "").strip().lower() != "atr_norm":
            raise AssertionError(f"{sid}: AST sizing_mode={ast_attrs.get('sizing_mode')!r} != 'atr_norm'")
        if float(ast_attrs.get("target_risk_usd", -1.0)) != EXPECTED_RISK_USD:
            raise AssertionError(f"{sid}: AST target_risk_usd={ast_attrs.get('target_risk_usd')!r} != {EXPECTED_RISK_USD}")
        if float(ast_attrs.get("min_lot", -1.0)) != EXPECTED_MIN_LOT:
            raise AssertionError(f"{sid}: AST min_lot={ast_attrs.get('min_lot')!r} != {EXPECTED_MIN_LOT}")
        if float(ast_attrs.get("max_lot", -1.0)) != EXPECTED_MAX_LOT:
            raise AssertionError(f"{sid}: AST max_lot={ast_attrs.get('max_lot')!r} != {EXPECTED_MAX_LOT}")

        # 2) Live instantiation verification (matches Kaggle kernel execution)
        ns: Dict[str, Any] = {"__name__": f"w12_stage_{sid}", "__file__": str(fp)}
        exec(compile(src_txt, str(fp), "exec"), ns)
        strat_cls = ns.get("Strategy")
        if strat_cls is None:
            raise ValueError(f"{sid}: missing Strategy export")
        inst = strat_cls(symbol=sym, asset=sym, pip_size=float(PIP_SIZES[sym]))
        s_mode = str(getattr(inst, "sizing_mode", "") or "").strip().lower()
        t_risk = float(getattr(inst, "target_risk_usd", -1.0) or -1.0)
        mn_lot = float(getattr(inst, "min_lot", -1.0) or -1.0)
        mx_lot = float(getattr(inst, "max_lot", -1.0) or -1.0)
        if s_mode != "atr_norm" or t_risk != EXPECTED_RISK_USD:
            raise AssertionError(
                f"{sid}: live instance sizing_mode={s_mode!r}, target_risk_usd={t_risk!r} "
                f"(expected 'atr_norm', {EXPECTED_RISK_USD})"
            )
        if mn_lot != EXPECTED_MIN_LOT or mx_lot != EXPECTED_MAX_LOT:
            raise AssertionError(
                f"{sid}: live instance min_lot={mn_lot!r}, max_lot={mx_lot!r} "
                f"(expected {EXPECTED_MIN_LOT}, {EXPECTED_MAX_LOT})"
            )

        rec = {
            "strategy_id": sid,
            "symbol": sym,
            "asset_class": "index",
            "tier": str(entry["tier"]),
            "in_non_overlapping": bool(entry["in_non_overlapping"]),
            "overlap_status": str(entry.get("overlap_status") or ""),
            "max_overlap_pct": float(entry.get("max_overlap_pct") or 0.0),
            "file": rel_file,
            "sizing_mode": s_mode,
            "target_risk_usd": t_risk,
            "min_lot": mn_lot,
            "max_lot": mx_lot,
            "sha256": sha256_hex,
            "byte_size": len(raw_bytes),
        }
        strategies_19.append(rec)
        sources_by_sid[sid] = src_txt

    if seen_syms != set(INDICES_6_SYMBOLS):
        raise AssertionError(f"Index symbols mismatch: got {sorted(seen_syms)}, expected {list(INDICES_6_SYMBOLS)}")

    manifest_19: Dict[str, Any] = {
        "schema": "trd_v52_w12_indices_19_sl_variants",
        "sl_variants": [
            {"variant_id": vid, "sl_mult": slm, "max_lot_mult": mlm}
            for vid, slm, mlm in SL_VARIANTS
        ],
        "entry_features": list(ENTRY_FEATURE_NAMES),
        "total_strategies": len(strategies_19),
        "total_symbols": len(seen_syms),
        "active_symbols": sorted(seen_syms),
        "per_symbol_counts": dict(sorted(Counter(s["symbol"] for s in strategies_19).items())),
        "per_tier_counts": dict(sorted(Counter(s["tier"] for s in strategies_19).items())),
        "strategies": strategies_19,
    }
    _assert_no_excluded_tokens(json.dumps(manifest_19), "manifest_19_idx")
    _assert_zero_currency_char(json.dumps(manifest_19), "manifest_19_idx")
    return manifest_19, sources_by_sid


# ---------------------------------------------------------------------------
# Generated Kaggle Kernel (`run_w12_idx_sl.py`) Template
# ---------------------------------------------------------------------------
KERNEL_TEMPLATE = r'''#!/usr/bin/env python3
"""
TRD K1 Wave 12 Tick-Exact Index Tight-SL Variant Kernel (`__SLOT_ID__`, `__ACCEL__`)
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

SLOT_ID = __SLOT_ID_REPR__
SLOT_ACCEL = __SLOT_ACCEL_REPR__
SLOT_SYMBOLS = tuple(__SLOT_SYMBOLS_REPR__)
INDICES_6_SYMBOLS = tuple(__INDICES_6_REPR__)
SL_VARIANTS = tuple(__SL_VARIANTS_REPR__)
MANIFEST_19_IDX_B64 = __MANIFEST_19_IDX_B64_REPR__
STRAT_SOURCES_19_B64 = __STRAT_SOURCES_19_B64_REPR__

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
'''


# ---------------------------------------------------------------------------
# Kernel Rendering, Staging, Validation & Dry-Run
# ---------------------------------------------------------------------------
def render_kernel_source(
    slot_spec: Mapping[str, Any],
    manifest_19: Mapping[str, Any],
    sources_by_sid: Mapping[str, str],
) -> str:
    slot_id = str(slot_spec["slot"])
    accel = str(slot_spec["accel"]).lower()
    symbols = tuple(_assert_allowed_index_symbol(s) for s in slot_spec["symbols"])
    manifest_b64 = _encode_b64_zlib(manifest_19)
    sources_b64 = _encode_b64_zlib(dict(sources_by_sid))
    return (
        KERNEL_TEMPLATE
        .replace("__SLOT_ID__", slot_id)
        .replace("__ACCEL__", accel.upper())
        .replace("__SLOT_ID_REPR__", repr(slot_id))
        .replace("__SLOT_ACCEL_REPR__", repr(accel))
        .replace("__SLOT_SYMBOLS_REPR__", repr(symbols))
        .replace("__INDICES_6_REPR__", repr(INDICES_6_SYMBOLS))
        .replace("__SL_VARIANTS_REPR__", repr(SL_VARIANTS))
        .replace("__MANIFEST_19_IDX_B64_REPR__", repr(manifest_b64))
        .replace("__STRAT_SOURCES_19_B64_REPR__", repr(sources_b64))
    )


def _load_kernel_module_from_source(script_src: str) -> Dict[str, Any]:
    ns: Dict[str, Any] = {"__name__": "w12_idx_sl_selftest_mod"}
    exec(compile(script_src, "<run_w12_idx_sl.py>", "exec"), ns)
    return ns


def build_slot_bundle(
    slot_spec: Mapping[str, Any],
    manifest_19: Mapping[str, Any],
    sources_by_sid: Mapping[str, str],
    *,
    stage_root: Optional[Path] = None,
) -> Dict[str, Any]:
    _assert_k1_only_auth()
    slot_id = str(slot_spec["slot"])
    accel = str(slot_spec["accel"]).lower()
    machine_shape = slot_spec.get("machine_shape")
    slug = str(slot_spec["slug"])
    title = str(slot_spec["title"])
    symbols = tuple(_assert_allowed_index_symbol(s) for s in slot_spec["symbols"])
    datasets = list(slot_spec["datasets"])

    script_src = render_kernel_source(slot_spec, manifest_19, sources_by_sid)
    sroot = stage_root if stage_root is not None else STAGE_ROOT
    kdir = sroot / slot_id
    kdir.mkdir(parents=True, exist_ok=True)
    py_path = kdir / "run_w12_idx_sl.py"
    meta_path = kdir / "kernel-metadata.json"
    manifest_out_path = kdir / "fleet_manifest_19_idx.json"

    meta: Dict[str, Any] = {
        "id": slug,
        "title": title,
        "code_file": "run_w12_idx_sl.py",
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

    _atomic_write_text(py_path, script_src, check_zero_currency=True)
    _atomic_write_json(meta_path, meta, check_zero_currency=True)
    _atomic_write_json(manifest_out_path, manifest_19, check_zero_currency=True)

    slot_strats = [s for s in manifest_19["strategies"] if s["symbol"] in set(symbols)]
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
    validate_slot_bundle(bundle, slot_spec=slot_spec, manifest_19=manifest_19)
    return bundle


def validate_slot_bundle(
    bundle: Mapping[str, Any],
    *,
    slot_spec: Mapping[str, Any],
    manifest_19: Mapping[str, Any],
) -> None:
    slot_id = str(bundle["slot"])
    meta = dict(bundle["meta"])
    py_path = Path(bundle["py_file"])
    code_txt = py_path.read_text(encoding="utf-8")
    tree = ast.parse(code_txt, filename=str(py_path))

    if meta.get("is_private") is not True:
        raise AssertionError(f"{slot_id}: is_private must be True")
    if meta.get("enable_internet") is not False:
        raise AssertionError(f"{slot_id}: enable_internet must be False")
    if meta.get("code_file") != "run_w12_idx_sl.py":
        raise AssertionError(f"{slot_id}: code_file must be run_w12_idx_sl.py")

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

    for marker in (
        "rglob(",
        "arch_indices=(0,)",
        "build_chunk_causal_context",
        "extract_entry_features_for_trades",
        "STRAT_SOURCES_19_B64",
        "MANIFEST_19_IDX_B64",
        "slot_summary.json",
        "w12_idx_sl_",
    ):
        if marker not in code_txt:
            raise AssertionError(f"{slot_id}: run_w12_idx_sl.py missing required marker {marker!r}")

    # Verify embedded B64 blobs round-trip all 19 strategy files with exact SHA256.
    assigned: Dict[str, Any] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            nm = node.targets[0].id
            if nm in ("MANIFEST_19_IDX_B64", "STRAT_SOURCES_19_B64"):
                assigned[nm] = ast.literal_eval(node.value)
    dec_manifest = _decode_b64_zlib(assigned["MANIFEST_19_IDX_B64"])
    dec_sources = _decode_b64_zlib(assigned["STRAT_SOURCES_19_B64"])
    exp_strats = list(manifest_19["strategies"])
    if len(dec_manifest["strategies"]) != EXPECTED_STRATEGY_COUNT or len(dec_sources) != EXPECTED_STRATEGY_COUNT:
        raise AssertionError(f"{slot_id}: embedded strategy count mismatch")
    for sm in exp_strats:
        sid = str(sm["strategy_id"])
        if sid not in dec_sources:
            raise AssertionError(f"{slot_id}: missing embedded source for {sid}")
        got_sha = hashlib.sha256(str(dec_sources[sid]).encode("utf-8")).hexdigest()
        if got_sha != str(sm["sha256"]):
            raise AssertionError(f"{slot_id}: embedded SHA256 mismatch for {sid}: {got_sha} != {sm['sha256']}")

    manifest_raw = Path(bundle["manifest_file"]).read_text(encoding="utf-8")
    meta_raw = json.dumps(meta)
    for label, text in (("kernel-metadata", meta_raw), ("run_w12_idx_sl.py", code_txt), ("manifest_19_idx", manifest_raw)):
        _assert_no_excluded_tokens(text, f"{slot_id}:{label}")
        _assert_zero_currency_char(text, f"{slot_id}:{label}")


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


def _verify_runtime_imports() -> List[str]:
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
        "ta_edge_sop.payoff_engineering",
        "ta_edge_sop.whitebox_meta_features",
    )
    loaded: List[str] = []
    for mod_name in required_modules:
        importlib.import_module(mod_name)
        loaded.append(mod_name)

    from ta_edge_sop.four_frontiers.dukascopy_macro_miner import register_macro_miner_specs
    from ta_edge_sop.payoff_engineering import ARCH_NAMES, run_all_payoff_architectures
    from ta_edge_sop.ta_core import MACRO_13_SYMBOLS
    from ta_edge_sop.whitebox_meta_features import (
        ENTRY_FEATURE_NAMES as LIB_ENTRY_FEATURE_NAMES,
        build_chunk_causal_context,
        extract_entry_features_for_trades,
    )

    register_macro_miner_specs()
    for sym in INDICES_6_SYMBOLS:
        if sym not in MACRO_13_SYMBOLS:
            raise AssertionError(f"Index symbol {sym} missing from MACRO_13_SYMBOLS")
    if ARCH_NAMES[0] != "ARCH_00_BASELINE" or not callable(run_all_payoff_architectures):
        raise AssertionError("payoff_engineering contract mismatch")
    if tuple(LIB_ENTRY_FEATURE_NAMES) != ENTRY_FEATURE_NAMES:
        raise AssertionError("ENTRY_FEATURE_NAMES mismatch")
    if not callable(build_chunk_causal_context) or not callable(extract_entry_features_for_trades):
        raise AssertionError("whitebox_meta_features callables missing")
    if len(PARQUET_COLUMNS) != 41:
        raise AssertionError(f"Expected 41 parquet columns, got {len(PARQUET_COLUMNS)}")
    return loaded


def _save_dispatch_manifest(
    bundles: Sequence[Mapping[str, Any]],
    manifest_19: Mapping[str, Any],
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
        "compression": PARQUET_COMPRESSION,
        "expected_symbols": list(INDICES_6_SYMBOLS),
        "expected_strategy_count": EXPECTED_STRATEGY_COUNT,
        "sl_variants": [
            {"variant_id": vid, "sl_mult": slm, "max_lot_mult": mlm}
            for vid, slm, mlm in SL_VARIANTS
        ],
        "strategy_sha256": {
            str(s["strategy_id"]): str(s["sha256"]) for s in manifest_19["strategies"]
        },
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "slots": merged,
    }
    _assert_no_excluded_tokens(json.dumps(payload), "wave12_dispatch_manifest")
    _atomic_write_json(mpath, payload, check_zero_currency=True)
    return mpath


# ---------------------------------------------------------------------------
# Self-Test (Real GER40_week_099 + Synthetic Early-Stop & Lot-Cap Suites)
# ---------------------------------------------------------------------------
def _find_local_ger40_week99() -> Optional[Path]:
    preferred = ROOT_DIR / "scratch" / "new3_samples" / "GER40_week_099.parquet"
    if preferred.is_file():
        return preferred
    for cand in sorted(ROOT_DIR.rglob("*GER40*week*099*.parquet")):
        if cand.is_file():
            return cand
    return None


def _run_synthetic_sl_variant_tests(kmod: Dict[str, Any]) -> None:
    from ta_edge_sop.payoff_engineering import run_all_payoff_architectures
    from ta_edge_sop.whitebox_meta_features import build_chunk_causal_context, extract_entry_features_for_trades
    from tick_engine.core.engine import TICK_DTYPE

    # Test A: Scalar & ndarray _scale_sl_input safety
    scale_fn = kmod["_scale_sl_input"]
    assert scale_fn(50.0, 1.0) == 50.0
    assert abs(scale_fn(50.0, 0.5) - 25.0) < 1e-12
    assert scale_fn(0.0, 0.5) == 0.0
    assert scale_fn(-10.0, 0.5) == -10.0
    arr_in = np.array([0.0, 50.0, 80.0, -5.0], dtype=np.float64)
    arr_out = scale_fn(arr_in, 0.5)
    assert np.allclose(arr_out, np.array([0.0, 25.0, 40.0, -5.0], dtype=np.float64))

    # Build a clean synthetic DJI30-like tick tape (ps=1.0, pv=1.0, comm=1.0, slip=0.0):
    # Trade 1 (sig@10 -> entry@11 ask=35001, sl=50.0 -> 0.5x sl=25.0, tp=100.0):
    #   - At idx 12: bid drops to 34974 -> hits -0.50x SL (34976) immediately!
    #     BASE (sl=34951), 0.60x (sl=34971), and 0.70x (sl=34966) stay open!
    #   - At idx 13: fresh signal LONG (sl=50.0, tp=100.0) -> entry@14 ask=34980!
    #     TRUE1R/CAP2 are FLAT so they ADMIT Trade 2!
    #     BASE/0.60x/0.70x are still in Trade 1 so they skip Trade 2!
    #   - At idx 15: bid rallies to 35101 -> closes Trade 1 TP (+100p) AND Trade 2 TP (+121p)!
    # Trade 3 (sig@20 -> entry@21 ask=35101, sl=50.0, tp=100.0 -> exact TP at idx 22 bid=35201):
    #   - Identical entry & exit for ALL 5 variants -> TRUE1R/BASE realized_r ratio == 2.0000x EXACT!
    # Lot sizing check on sl=50.0, pv=1.0, target_risk=75.0:
    #   - BASE (1.00x, max_lot=2.0): 75 / 50 = 1.50 lots
    #   - TRUE1R (0.50x, max_lot=4.0): 75 / 25 = 3.00 lots (exceeds 2.00 cap!)
    #   - CAP2 (0.50x, max_lot=2.0): clipped to 2.00 lots!
    #   - 060_TRUE1R (0.60x, max_lot=3.3333): 75 / 30 = 2.50 lots
    #   - 070_TRUE1R (0.70x, max_lot=2.8571): 75 / 35 = 2.14 lots
    ps = 1.0
    pv = 1.0
    comm = 1.0
    t0 = 1_704_067_200_000  # 2024-01-01 00:00:00 UTC
    n = 30
    bids = np.full(n, 35000.0, dtype=np.float64)
    bids[12] = 34974.0  # hits 0.5x SL (34976) ONLY
    bids[13] = 34979.0  # signal 2 fires here
    bids[14] = 34979.0  # entry 2 fills at ask=34980
    bids[15:22] = 35101.0  # hits untouched TP (+100p) for Trade 1 & Trade 2; Trade 3 enters@21 ask=35102
    bids[22:] = 35202.0    # exact +100p untouched TP hit for Trade 3 across ALL variants
    ticks = np.empty(n, dtype=TICK_DTYPE)
    ticks["timestamp"] = t0 + np.arange(n, dtype=np.int64) * 60_000
    ticks["bid"] = bids
    ticks["ask"] = bids + 1.0  # 1 pip spread

    sigs = np.zeros(n, dtype=np.int8)
    sl_a = np.zeros(n, dtype=np.float64)
    tp_a = np.zeros(n, dtype=np.float64)
    sigs[10] = 1
    sl_a[10] = 50.0
    tp_a[10] = 100.0
    sigs[13] = 1
    sl_a[13] = 50.0
    tp_a[13] = 100.0
    sigs[20] = 1
    sl_a[20] = 50.0
    tp_a[20] = 100.0

    # Dummy strategy instance satisfying sizing assertions
    class _DummyStrat:
        sizing_mode = "atr_norm"
        target_risk_usd = 75.0
        min_lot = 0.01
        max_lot = 2.0

    smeta = {
        "strategy_id": "SYNTH_DJI30_TEST",
        "symbol": "DJI30",
        "asset_class": "index",
        "tier": "STRICT_DEPLOYABLE",
        "in_non_overlapping": True,
    }
    week_ranges = [(int(ticks["timestamp"][0]), int(ticks["timestamp"][-1]), 1)]
    ctx_holder: Dict[str, Any] = {"ctx": None, "builds": 0}
    psc = {smeta["strategy_id"]: {"signals_1x": 0, "signals_stress13x": 0, "trades_1x": 0, "trades_stress13x": 0}}
    psvc = {smeta["strategy_id"]: {vid: {"1x": 0, "stress13x": 0} for vid, _, _ in SL_VARIANTS}}
    vc: Dict[str, int] = {vid: 0 for vid, _, _ in SL_VARIANTS}
    min_sl_v: Dict[str, Optional[float]] = {vid: None for vid, _, _ in SL_VARIANTS}
    min_sl_sv: Dict[str, Optional[float]] = {}
    f5_v: Dict[str, int] = {vid: 0 for vid, _, _ in SL_VARIANTS}
    nf_c: Dict[str, int] = {fn: 0 for fn in ENTRY_FEATURE_NAMES}

    tbls = kmod["_eval_strategy_sl_variants_pass"](
        ticks=ticks,
        sigs=sigs,
        sl_a=sl_a,
        tp_a=tp_a,
        inst=_DummyStrat(),
        smeta=smeta,
        pass_type="1x",
        era_name="era_2021_2026",
        week_ranges=week_ranges,
        holdout_weeks=set(),
        ps=ps,
        pv=pv,
        comm_pips=comm,
        entry_slip=0.0,
        min_entry_ts=0,
        def_min_lot=0.01,
        def_max_lot=2.0,
        is_weekend_cut=False,
        run_all_fn=run_all_payoff_architectures,
        ctx_holder=ctx_holder,
        build_ctx_fn=build_chunk_causal_context,
        extract_feat_fn=extract_entry_features_for_trades,
        per_strategy_counts=psc,
        per_strategy_variant_counts=psvc,
        variant_counts=vc,
        min_scaled_sl_by_variant=min_sl_v,
        min_scaled_sl_by_sym_variant=min_sl_sv,
        floor5_hits_by_variant=f5_v,
        nonfinite_counts=nf_c,
    )
    assert ctx_holder["builds"] == 1, f"Expected single ctx build, got {ctx_holder['builds']}"
    df = pa.concat_tables(tbls).to_pandas()

    # 1) Direct parity check on IDX_SL_100_BASE
    direct_tr, direct_cnt = run_all_payoff_architectures(
        ticks=ticks,
        signals=sigs,
        pip_size=ps,
        pip_value=pv,
        sl_pips=sl_a,
        tp_pips=tp_a,
        use_slippage=True,
        close_at_end=True,
        commission_pips=comm,
        entry_slippage_pips=0.0,
        min_entry_timestamp=0,
        enforce_subsequent_tick=True,
        target_risk_usd=75.0,
        min_lot=0.01,
        max_lot=2.0,
        fixed_lot=0.20,
        sizing_mode="atr_norm",
        is_weekend_cut=False,
        arch_indices=(0,),
    )
    b_df = df.loc[df["arch_id"] == BASE_VARIANT_ID].sort_values("entry_time_ms").reset_index(drop=True)
    assert len(b_df) == direct_cnt == 2
    for i in range(2):
        assert float(b_df.loc[i, "entry_time_ms"]) == float(direct_tr[i]["entry_time"])
        assert float(b_df.loc[i, "exit_time_ms"]) == float(direct_tr[i]["exit_time"])
        assert abs(float(b_df.loc[i, "lot_1x"]) - round(float(direct_tr[i]["lot_1x"]), 4)) == 0.0
        assert abs(float(b_df.loc[i, "realized_r"]) - round(float(direct_tr[i]["realized_r"]), 6)) == 0.0
        assert abs(float(b_df.loc[i, "lot_1x"]) - 1.50) < 1e-9

    # 2) IDX_SL_050_TRUE1R: early stop on Trade 1 (~-1.08R w/ gap+comm), admits Trade 2, exact 2.0x R on Trade 3 TP!
    t1r = df.loc[df["arch_id"] == "IDX_SL_050_TRUE1R"].sort_values("entry_time_ms").reset_index(drop=True)
    assert len(t1r) == 3, f"Expected 3 trades for TRUE1R after early stop release, got {len(t1r)}"
    assert int(t1r.loc[0, "exit_reason"]) == 1  # SL hit at 34974 (gap -27p - 1p comm = -28p)
    assert abs(float(t1r.loc[0, "sl_pips"]) - 25.0) < 1e-9
    assert abs(float(t1r.loc[0, "tp_pips"]) - 100.0) < 1e-9  # TP untouched!
    assert abs(float(t1r.loc[0, "lot_1x"]) - 3.00) < 1e-9    # Doubled lot > 2.00!
    assert -1.20 < float(t1r.loc[0, "realized_r"]) < -0.95   # ~-1.0R
    assert int(t1r.loc[1, "entry_time_ms"]) == int(ticks["timestamp"][14])  # post-stop signal admitted!
    assert int(t1r.loc[1, "exit_reason"]) == 2  # TP hit
    assert abs(float(t1r.loc[1, "lot_1x"]) - 3.00) < 1e-9
    # Trade 3: identical entry=35102 & exit=35202 (+100p - 1p comm = +99p) -> exact 2.0x realized_r ratio!
    ratio_r = float(t1r.loc[2, "realized_r"]) / float(b_df.loc[1, "realized_r"])
    assert abs(ratio_r - 2.0) < 1e-6, f"Expected 2.0x R ratio for TRUE1R vs BASE, got {ratio_r:.6f}"

    # 3) IDX_SL_050_CAP2: strictly enforces lot_1x <= 2.00 where TRUE1R uses 3.00!
    c2 = df.loc[df["arch_id"] == "IDX_SL_050_CAP2"].sort_values("entry_time_ms").reset_index(drop=True)
    assert len(c2) == 3
    assert bool((c2["lot_1x"] <= 2.00).all()), f"CAP2 breached 2.00 lot cap: {c2['lot_1x'].tolist()}"
    assert abs(float(c2.loc[0, "lot_1x"]) - 2.00) < 1e-9
    assert abs(float(c2.loc[1, "lot_1x"]) - 2.00) < 1e-9
    assert abs(float(c2.loc[2, "lot_1x"]) - 2.00) < 1e-9

    # 4) Verify 0.60x and 0.70x lot scaling (and that they stayed in Trade 1 so len == 2)
    s60 = df.loc[df["arch_id"] == "IDX_SL_060_TRUE1R"].reset_index(drop=True)
    s70 = df.loc[df["arch_id"] == "IDX_SL_070_TRUE1R"].reset_index(drop=True)
    assert len(s60) == 2 and len(s70) == 2
    assert abs(float(s60.loc[0, "lot_1x"]) - 2.50) < 1e-9
    assert abs(float(s70.loc[0, "lot_1x"]) - 2.14) < 1e-9

    print(
        "[SELF-TEST OK] synthetic_dji30_early_stop: "
        f"base_n={len(b_df)} base_lot={b_df.loc[0, 'lot_1x']:.2f} "
        f"true1r_n={len(t1r)} true1r_lot={t1r.loc[0, 'lot_1x']:.2f} "
        f"true1r_sl_r={t1r.loc[0, 'realized_r']:.4f} true1r_tp_ratio={ratio_r:.4f}x "
        f"cap2_max_lot={c2['lot_1x'].max():.2f} "
        f"s60_lot={s60.loc[0, 'lot_1x']:.2f} s70_lot={s70.loc[0, 'lot_1x']:.2f}",
        flush=True,
    )


def _run_real_ger40_week99_test(
    kmod: Dict[str, Any],
    manifest_19: Mapping[str, Any],
    sources_by_sid: Mapping[str, str],
) -> None:
    from scripts.evaluate_v52_whitebox_meta_v2 import reconstruct_ger40_atr_norm
    from ta_edge_sop.payoff_engineering import run_all_payoff_architectures
    from ta_edge_sop.ta_core import _get_symbol_exec_params
    from ta_edge_sop.whitebox_meta_features import build_chunk_causal_context, extract_entry_features_for_trades
    from tick_engine.core.config import PIP_SIZES, PIP_VALUES_USD
    from tick_engine.core.dataloader import load_ticks

    ger_pq = _find_local_ger40_week99()
    if ger_pq is None:
        raise FileNotFoundError("Could not locate local GER40_week_099.parquet for --self-test")

    ticks = load_ticks(ger_pq)
    ps = float(PIP_SIZES["GER40"])
    pv = float(PIP_VALUES_USD["GER40"])
    comm_pips, base_slip, _, def_min_lot, def_max_lot = _get_symbol_exec_params("GER40")
    week_ranges = [(int(ticks["timestamp"][0]), int(ticks["timestamp"][-1]), 99)]

    ger_strats = [s for s in manifest_19["strategies"] if s["symbol"] == "GER40"]
    assert len(ger_strats) == 5

    ctx_holder: Dict[str, Any] = {"ctx": None, "builds": 0}
    psc = {s["strategy_id"]: {"signals_1x": 0, "signals_stress13x": 0, "trades_1x": 0, "trades_stress13x": 0} for s in ger_strats}
    psvc = {s["strategy_id"]: {vid: {"1x": 0, "stress13x": 0} for vid, _, _ in SL_VARIANTS} for s in ger_strats}
    vc: Dict[str, int] = {vid: 0 for vid, _, _ in SL_VARIANTS}
    min_sl_v: Dict[str, Optional[float]] = {vid: None for vid, _, _ in SL_VARIANTS}
    min_sl_sv: Dict[str, Optional[float]] = {}
    f5_v: Dict[str, int] = {vid: 0 for vid, _, _ in SL_VARIANTS}
    nf_c: Dict[str, int] = {fn: 0 for fn in ENTRY_FEATURE_NAMES}

    all_tbls: List[pa.Table] = []
    max_base_rr_diff = 0.0
    max_base_lot_diff = 0.0
    max_rec_rr_diff = 0.0
    strats_with_trades = 0

    for smeta in ger_strats:
        sid = str(smeta["strategy_id"])
        ns: Dict[str, Any] = {"__name__": f"st_ger_{sid}"}
        exec(compile(sources_by_sid[sid], f"{sid}.py", "exec"), ns)
        inst = ns["Strategy"](symbol="GER40", asset="GER40", pip_size=ps)
        sigs, sl_a, tp_a = inst.generate_signals(ticks)

        tbls = kmod["_eval_strategy_sl_variants_pass"](
            ticks=ticks,
            sigs=sigs,
            sl_a=sl_a,
            tp_a=tp_a,
            inst=inst,
            smeta=smeta,
            pass_type="1x",
            era_name="era_2021_2026",
            week_ranges=week_ranges,
            holdout_weeks=set(),
            ps=ps,
            pv=pv,
            comm_pips=comm_pips,
            entry_slip=base_slip,
            min_entry_ts=0,
            def_min_lot=def_min_lot,
            def_max_lot=def_max_lot,
            is_weekend_cut=False,
            run_all_fn=run_all_payoff_architectures,
            ctx_holder=ctx_holder,
            build_ctx_fn=build_chunk_causal_context,
            extract_feat_fn=extract_entry_features_for_trades,
            per_strategy_counts=psc,
            per_strategy_variant_counts=psvc,
            variant_counts=vc,
            min_scaled_sl_by_variant=min_sl_v,
            min_scaled_sl_by_sym_variant=min_sl_sv,
            floor5_hits_by_variant=f5_v,
            nonfinite_counts=nf_c,
        )
        if not tbls:
            continue
        strats_with_trades += 1
        all_tbls.extend(tbls)
        s_df = pa.concat_tables(tbls).to_pandas()
        b_df = s_df.loc[s_df["arch_id"] == BASE_VARIANT_ID].reset_index(drop=True)

        direct_tr, direct_cnt = run_all_payoff_architectures(
            ticks=ticks,
            signals=sigs,
            pip_size=ps,
            pip_value=pv,
            sl_pips=sl_a,
            tp_pips=tp_a,
            use_slippage=True,
            close_at_end=True,
            commission_pips=comm_pips,
            entry_slippage_pips=base_slip,
            min_entry_timestamp=0,
            enforce_subsequent_tick=True,
            target_risk_usd=75.0,
            min_lot=float(inst.min_lot),
            max_lot=float(inst.max_lot),
            fixed_lot=0.20,
            sizing_mode="atr_norm",
            is_weekend_cut=False,
            arch_indices=(0,),
        )
        assert len(b_df) == direct_cnt
        for i in range(direct_cnt):
            ld = abs(float(b_df.loc[i, "lot_1x"]) - round(float(direct_tr[i]["lot_1x"]), 4))
            rd = abs(float(b_df.loc[i, "realized_r"]) - round(float(direct_tr[i]["realized_r"]), 6))
            max_base_lot_diff = max(max_base_lot_diff, ld)
            max_base_rr_diff = max(max_base_rr_diff, rd)
            assert ld == 0.0 and rd == 0.0

        # Verify reconstruct_ger40_atr_norm matches patched GER40 live output!
        lot_rec, rr_rec = reconstruct_ger40_atr_norm(
            b_df["sl_pips"].to_numpy(np.float64),
            b_df["pips"].to_numpy(np.float64),
        )
        rec_rd = float(np.max(np.abs(rr_rec - b_df["realized_r"].to_numpy(np.float64))))
        max_rec_rr_diff = max(max_rec_rr_diff, rec_rd)
        assert rec_rd < 1e-4, f"{sid}: reconstruct_ger40_atr_norm diff={rec_rd:.2e}"

        # Verify tp_pips untouched and sl_pips scaled for every variant
        base_tp = float(b_df.loc[0, "tp_pips"])
        base_sl = float(b_df.loc[0, "sl_pips"])
        for vid, slm, _ in SL_VARIANTS:
            v_df = s_df.loc[s_df["arch_id"] == vid].reset_index(drop=True)
            assert len(v_df) >= 1
            assert abs(float(v_df.loc[0, "tp_pips"]) - base_tp) < 1e-4
            assert abs(float(v_df.loc[0, "sl_pips"]) - round(base_sl * slm, 4)) < 1e-3

    assert strats_with_trades >= 1, "Expected >=1 GER40 strategy to emit trades on GER40_week_099.parquet"
    merged = pa.concat_tables(all_tbls)
    assert merged.schema.equals(PARQUET_ARROW_SCHEMA, check_metadata=False)
    buf = pa.BufferOutputStream()
    pq.write_table(merged, buf, compression=PARQUET_COMPRESSION)
    rt = pq.read_table(pa.BufferReader(buf.getvalue()))
    assert rt.num_rows == merged.num_rows and rt.schema.equals(PARQUET_ARROW_SCHEMA, check_metadata=False)

    print(
        f"[SELF-TEST OK] real_ger40_week_099 ({ger_pq.name}): ticks={len(ticks):,} "
        f"strats_traded={strats_with_trades}/5 rows={merged.num_rows} "
        f"ctx_builds={ctx_holder['builds']} base_lot_diff={max_base_lot_diff:.1f} "
        f"base_rr_diff={max_base_rr_diff:.1f} rec_rr_diff={max_rec_rr_diff:.2e} "
        f"min_scaled_sl={min_sl_v} floor5_hits={f5_v} zstd_bytes={buf.getvalue().size:,}",
        flush=True,
    )


def self_test_wave12() -> None:
    print("=== WAVE 12 K1 INDEX HALF-SL SELF-TEST ===", flush=True)
    self_src = Path(__file__).read_text(encoding="utf-8")
    _assert_no_excluded_tokens(self_src, Path(__file__).name)
    _assert_zero_currency_char(self_src, Path(__file__).name)
    print("[GUARD OK] dispatcher source: 0 excluded tokens, 0 bare currency chars", flush=True)

    _assert_k1_only_auth()
    _verify_runtime_imports()
    manifest_19, sources_by_sid = load_v52_19idx_manifest_and_sources()
    print(
        f"[STRATEGIES OK] {manifest_19['total_strategies']}/19 Index strategies verified "
        f"atr_norm @ {EXPECTED_RISK_USD}, min_lot={EXPECTED_MIN_LOT}, max_lot={EXPECTED_MAX_LOT}",
        flush=True,
    )

    # Validate AST, zero bare currency, zero excluded tokens on ALL 4 rendered slot scripts
    sample_src = ""
    for sp in SLOT_DEFINITIONS:
        rsrc = render_kernel_source(sp, manifest_19, sources_by_sid)
        ast.parse(rsrc, filename=f"{sp['slot']}/run_w12_idx_sl.py")
        _assert_no_excluded_tokens(rsrc, f"rendered:{sp['slot']}")
        _assert_zero_currency_char(rsrc, f"rendered:{sp['slot']}")
        if not sample_src:
            sample_src = rsrc
    print("[GUARD OK] all 4 rendered run_w12_idx_sl.py: valid AST, 0 excluded tokens, 0 bare currency chars", flush=True)

    kmod = _load_kernel_module_from_source(sample_src)
    _run_synthetic_sl_variant_tests(kmod)
    _run_real_ger40_week99_test(kmod, manifest_19, sources_by_sid)
    print("[SELF-TEST PASS] ALL WAVE 12 CHECKS PASSED.", flush=True)


# ---------------------------------------------------------------------------
# Dry-Run, Push, Status & Harvest (+ Automatic IDX_SL_100_BASE Parity Gate)
# ---------------------------------------------------------------------------
def dry_run_wave12(
    *,
    slots_filter: str = "",
    stage_root: Optional[Path] = None,
    root_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    k1_info = _assert_k1_only_auth()
    loaded_mods = _verify_runtime_imports()
    manifest_19, sources_by_sid = load_v52_19idx_manifest_and_sources(root_dir=root_dir)
    specs = _filter_slot_specs(slots_filter)

    print("=== WAVE 12 K1 INDEX HALF-SL DRY-RUN ===", flush=True)
    print(f"[AUTH] K1={k1_info['username']} (iid={K1_IID})", flush=True)
    print(
        f"[FLEET] total_strategies={manifest_19['total_strategies']} across {manifest_19['total_symbols']} Index symbols | "
        f"sizing=atr_norm @ {EXPECTED_RISK_USD} | counts={manifest_19['per_symbol_counts']}",
        flush=True,
    )
    print(
        f"[VARIANTS] {len(SL_VARIANTS)}: "
        + ", ".join(f"{vid}(sl={slm:.2f}x,max_lot={EXPECTED_MAX_LOT*mlm:.2f})" for vid, slm, mlm in SL_VARIANTS),
        flush=True,
    )
    print(f"[SCHEMA] columns={len(PARQUET_COLUMNS)} (27 base + {len(ENTRY_FEATURE_NAMES)} float32 features) | compression={PARQUET_COMPRESSION}", flush=True)
    print(f"[IMPORTS OK] {len(loaded_mods)} modules verified", flush=True)

    bundles: List[Dict[str, Any]] = []
    seen_syms: List[str] = []
    total_slot_strats = 0
    for sp in specs:
        b = build_slot_bundle(sp, manifest_19, sources_by_sid, stage_root=stage_root)
        bundles.append(b)
        seen_syms.extend(b["symbols"])
        total_slot_strats += int(b["strategy_count"])
        py_bytes = Path(b["py_file"]).stat().st_size
        print(
            f"[DRY-RUN OK] {b['slot']:<18} | accel={b['accel'].upper():<3} shape={str(b['machine_shape'] or 'CPU'):<14} | "
            f"strats={b['strategy_count']:2d} | syms={','.join(b['symbols']):<13} | py_bytes={py_bytes:,} | slug={b['slug']}",
            flush=True,
        )
        for ds in b["datasets"]:
            print(f"    dataset_ok: {ds}", flush=True)

    if not slots_filter.strip():
        if total_slot_strats != EXPECTED_STRATEGY_COUNT:
            raise AssertionError(f"Slot strategy sum {total_slot_strats} != {EXPECTED_STRATEGY_COUNT}")
        if set(seen_syms) != set(INDICES_6_SYMBOLS):
            raise AssertionError(f"Slot symbol partition mismatch: {sorted(seen_syms)} vs {list(INDICES_6_SYMBOLS)}")

    sroot = stage_root if stage_root is not None else STAGE_ROOT
    mp = _save_dispatch_manifest(bundles, manifest_19, mode="dry_run", partial=bool(slots_filter.strip()), stage_root=sroot)
    print(f"[SHA256 OK] 19/19 embedded strategy sources verified inside all {len(bundles)} staged kernels", flush=True)
    print(f"[MANIFEST] staged -> {mp}", flush=True)
    return {"manifest_19": manifest_19, "bundles": bundles, "imports": loaded_mods}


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
    print(f"[SYNC] Syncing code strictly to K1 ({K1_USERNAME})...", flush=True)
    pushed = push_code_sync([K1_IID], force=True)
    if not pushed:
        raise RuntimeError("K1-only push_code_sync([1], force=True) returned False unexpectedly")
    if STATE_FILE.is_file():
        st = json.loads(STATE_FILE.read_text(encoding="utf-8"))
        if list(st.get("instances") or []) != [K1_IID]:
            raise RuntimeError(f"K1-only sync did not succeed cleanly; state={st}")
    else:
        raise RuntimeError(f"K1-only sync state file missing after push: {STATE_FILE}")


def push_wave12(*, skip_sync: bool = False, slots_filter: str = "") -> List[Dict[str, Any]]:
    _assert_k1_only_auth()
    _verify_runtime_imports()
    manifest_19, sources_by_sid = load_v52_19idx_manifest_and_sources()
    specs = _filter_slot_specs(slots_filter)

    if not skip_sync:
        _sync_k1_only()

    bundles = [build_slot_bundle(sp, manifest_19, sources_by_sid) for sp in specs]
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
        b["push_out"] = out.replace(_FORBIDDEN_CURRENCY_CHAR, "")
        b["pushed_at_utc"] = datetime.now(timezone.utc).isoformat()
        print(f"[PUSH {b['slot']}] rc={rc} | {b['push_out']}", flush=True)
        if rc != 0 or "successfully pushed" not in out.lower():
            _save_dispatch_manifest(bundles, manifest_19, mode="partial_push_error", partial=bool(slots_filter.strip()))
            raise RuntimeError(f"Push failed for {b['slot']}: {b['push_out']}")

    mp = _save_dispatch_manifest(bundles, manifest_19, mode="pushed", partial=bool(slots_filter.strip()))
    print(f"[WAVE 12 PUSHED] {len(bundles)}/{len(SLOT_DEFINITIONS)} K1 slots -> {mp}", flush=True)
    return bundles


def status_wave12(*, slots_filter: str = "") -> List[Dict[str, Any]]:
    _assert_k1_only_auth()
    items = _load_dispatch_manifest(slots_filter=slots_filter)
    rows: List[Dict[str, Any]] = []
    print("\n=== K1 WAVE 12 INDEX HALF-SL STATUS ===", flush=True)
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
                fm = str(getattr(st, "failure_message", "") or "").replace(_FORBIDDEN_CURRENCY_CHAR, "")
            except Exception as exc:
                st_str = f"ERR:{exc}".replace(_FORBIDDEN_CURRENCY_CHAR, "")
                fm = ""
            rows.append({**it, "status": st_str, "failure_message": fm})
            print(
                f"  {it['slot']:<18} | {str(it['accel']).upper():<3} | {st_str:<28} | fail={fm!r}",
                flush=True,
            )
            time.sleep(0.25)
    return rows


def verify_base_parity_vs_wave10(
    merged_parquet_path: Path,
    *,
    w10_parquet_path: Optional[Path] = None,
    expected_sids: Optional[set[str]] = None,
    max_r_tol: float = 1e-4,
) -> Dict[str, Any]:
    """
    Compares `IDX_SL_100_BASE` rows in `merged_parquet_path` against the 19 Index
    strategies in Wave 10's `v52_60strat_10yr_features_trades.parquet` (after
    applying `reconstruct_ger40_atr_norm` on the 4 patched `GER40` strategies).
    Asserts `dn == 0` and `max_abs_diff(realized_r) < 1e-4` on BOTH `1x` and `stress13x`.
    """
    from scripts.evaluate_v52_whitebox_meta_v2 import GER40_FIXED_LOT_4, reconstruct_ger40_atr_norm

    ref_pq = w10_parquet_path if w10_parquet_path is not None else W10_PARQUET_PATH
    if not ref_pq.is_file():
        raise FileNotFoundError(f"Missing Wave 10 reference parquet: {ref_pq}")

    key_cols = ["strategy_id", "era", "entry_time_ms", "exit_time_ms", "direction"]
    cmp_cols = ["pass_type", "symbol", *key_cols, "pips", "sl_pips", "tp_pips", "lot_1x", "realized_r"]

    cur_df = pq.read_table(
        merged_parquet_path,
        columns=cmp_cols + ["arch_id"],
        filters=[("arch_id", "=", BASE_VARIANT_ID)],
    ).to_pandas()
    ref_df = pq.read_table(
        ref_pq,
        columns=cmp_cols,
        filters=[("symbol", "in", list(INDICES_6_SYMBOLS))],
    ).to_pandas()

    # Apply exact 1R reconstruction on Wave 10's 4 fixed-lot GER40 strategies.
    g4_mask = ref_df["strategy_id"].isin(GER40_FIXED_LOT_4).to_numpy(dtype=bool)
    if bool(np.any(g4_mask)):
        g4_pos = np.flatnonzero(g4_mask)
        lot_new, rr_new = reconstruct_ger40_atr_norm(
            ref_df["sl_pips"].to_numpy(np.float64)[g4_pos],
            ref_df["pips"].to_numpy(np.float64)[g4_pos],
        )
        ref_df.iloc[g4_pos, ref_df.columns.get_loc("lot_1x")] = lot_new
        ref_df.iloc[g4_pos, ref_df.columns.get_loc("realized_r")] = rr_new

    ref_sids = set(ref_df["strategy_id"].astype(str).unique())
    cur_sids = set(cur_df["strategy_id"].astype(str).unique())
    if expected_sids is not None and ref_sids != expected_sids:
        raise AssertionError(f"Wave 10 Index strategy set mismatch: {sorted(ref_sids ^ expected_sids)}")
    if cur_sids != ref_sids:
        raise AssertionError(
            f"IDX_SL_100_BASE strategy set != Wave 10: missing={sorted(ref_sids - cur_sids)} extra={sorted(cur_sids - ref_sids)}"
        )

    report: Dict[str, Any] = {"status": "PASS", "max_r_tol": max_r_tol, "passes": {}}
    for pt in PASS_TYPES:
        c_p = cur_df.loc[cur_df["pass_type"] == pt].sort_values(by=key_cols).reset_index(drop=True)
        r_p = ref_df.loc[ref_df["pass_type"] == pt].sort_values(by=key_cols).reset_index(drop=True)
        dn = int(len(c_p) - len(r_p))
        if dn != 0:
            per_strat_dn: Dict[str, int] = {}
            for sid in sorted(ref_sids):
                cn = int((c_p["strategy_id"] == sid).sum())
                rn = int((r_p["strategy_id"] == sid).sum())
                if cn != rn:
                    per_strat_dn[sid] = cn - rn
            raise AssertionError(f"Parity count mismatch on {pt}: dn={dn}, per_strat_dn={per_strat_dn}")

        for kc in key_cols:
            if not np.array_equal(c_p[kc].to_numpy(), r_p[kc].to_numpy()):
                bad = int(np.count_nonzero(c_p[kc].to_numpy() != r_p[kc].to_numpy()))
                raise AssertionError(f"Parity key mismatch on {pt} col={kc}: {bad} mismatched rows")

        r_diff = np.abs(c_p["realized_r"].to_numpy(np.float64) - r_p["realized_r"].to_numpy(np.float64))
        lot_diff = np.abs(c_p["lot_1x"].to_numpy(np.float64) - r_p["lot_1x"].to_numpy(np.float64))
        pips_diff = np.abs(c_p["pips"].to_numpy(np.float64) - r_p["pips"].to_numpy(np.float64))
        max_rr = float(np.max(r_diff)) if len(r_diff) else 0.0
        max_lot = float(np.max(lot_diff)) if len(lot_diff) else 0.0
        max_pp = float(np.max(pips_diff)) if len(pips_diff) else 0.0
        if max_rr >= max_r_tol:
            worst_i = int(np.argmax(r_diff))
            worst_sid = str(c_p.loc[worst_i, "strategy_id"])
            raise AssertionError(
                f"Parity realized_r diff breach on {pt}: max_abs_diff={max_rr:.6e} >= {max_r_tol} "
                f"(worst strategy={worst_sid}, cur={c_p.loc[worst_i, 'realized_r']}, ref={r_p.loc[worst_i, 'realized_r']})"
            )

        per_strat_stats: Dict[str, Dict[str, Any]] = {}
        for sid in sorted(ref_sids):
            sm = (c_p["strategy_id"] == sid).to_numpy()
            per_strat_stats[sid] = {
                "n": int(np.sum(sm)),
                "dn": 0,
                "max_abs_realized_r_diff": round(float(np.max(r_diff[sm])), 8) if bool(np.any(sm)) else 0.0,
                "max_abs_lot_1x_diff": round(float(np.max(lot_diff[sm])), 6) if bool(np.any(sm)) else 0.0,
            }
        report["passes"][pt] = {
            "n_cur": int(len(c_p)),
            "n_ref": int(len(r_p)),
            "dn": dn,
            "max_abs_realized_r_diff": max_rr,
            "max_abs_lot_1x_diff": max_lot,
            "max_abs_pips_diff": max_pp,
            "per_strategy": per_strat_stats,
        }
    return report


def merge_harvested_outputs(
    *,
    harvest_dir: Optional[Path] = None,
    out_dir: Optional[Path] = None,
    w10_parquet_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Validates all 4 slot summaries (`status == 'OK'`, `fail == ''`, 0 errors),
    checks all 6 Index symbols x 2 eras x 5 variants present and 19 strategies
    match Wave 10, merges into `v52_19idx_10yr_sl_variants_trades.parquet` (`zstd`),
    runs the automatic `IDX_SL_100_BASE` parity check vs Wave 10 (`dn == 0`,
    `max_abs_diff(realized_r) < 1e-4`), and writes `v52_19idx_sl_variants_manifest.json`.
    """
    hdir = harvest_dir if harvest_dir is not None else HARVEST_DIR
    odir = out_dir if out_dir is not None else OUT_DIR
    odir.mkdir(parents=True, exist_ok=True)
    manifest_19, _ = load_v52_19idx_manifest_and_sources()
    expected_sids = {str(s["strategy_id"]) for s in manifest_19["strategies"]}

    slot_summaries: List[Dict[str, Any]] = []
    all_spans: List[Dict[str, Any]] = []
    seen_symbols: set[str] = set()
    seen_strategies: Dict[str, Dict[str, Any]] = {}
    seen_strat_var_counts: Dict[str, Dict[str, Dict[str, int]]] = {}
    merged_nonfinite_counts: Counter[str] = Counter()
    merged_floor5_hits: Counter[str] = Counter()
    merged_min_scaled_sl: Dict[str, Optional[float]] = {vid: None for vid in SL_VARIANT_IDS}
    total_1x = 0
    total_stress = 0
    parquet_paths: List[Tuple[str, Path]] = []

    for slot_id in SLOT_ORDER:
        sdir = hdir / slot_id
        sum_cands = sorted(sdir.rglob("slot_summary.json")) if sdir.is_dir() else []
        if not sum_cands:
            raise FileNotFoundError(f"Missing slot_summary.json under {sdir}")
        sum_data = json.loads(sum_cands[0].read_text(encoding="utf-8"))
        fail_msg = str(sum_data.get("fail") or "")
        if fail_msg != "":
            raise RuntimeError(f"Slot {slot_id} reported non-empty fail: {fail_msg!r}")
        if str(sum_data.get("status") or "").upper() != "OK":
            raise RuntimeError(f"Slot {slot_id} status != OK: {sum_data.get('status')!r}")
        slot_errs = list(sum_data.get("errors") or [])
        if slot_errs:
            raise RuntimeError(f"Slot {slot_id} errors: {slot_errs}")

        pq_cands = sorted(sdir.rglob(f"w12_idx_sl_{slot_id}_trades.parquet"))
        if not pq_cands:
            raise FileNotFoundError(f"Missing w12_idx_sl_{slot_id}_trades.parquet under {sdir}")
        parquet_paths.append((slot_id, pq_cands[0]))

        span_cands = sorted(sdir.rglob(f"era_spans_{slot_id}.json"))
        if span_cands:
            sp_data = json.loads(span_cands[0].read_text(encoding="utf-8"))
            slot_spans = list(sp_data.get("symbol_era_spans") or [])
        else:
            slot_spans = list(sum_data.get("symbol_era_spans") or [])
        if not slot_spans:
            raise ValueError(f"Slot {slot_id} has zero era span records")
        all_spans.extend(dict(r) for r in slot_spans)

        for sym in sum_data.get("symbols") or []:
            seen_symbols.add(_assert_allowed_index_symbol(sym))
        for sid, sstats in (sum_data.get("per_strategy_counts") or {}).items():
            _assert_no_excluded_tokens(sid, f"{slot_id} per_strategy_counts")
            seen_strategies[sid] = dict(sstats)
        for sid, vmap in (sum_data.get("per_strategy_variant_counts") or {}).items():
            seen_strat_var_counts[sid] = dict(vmap)
        for fn, cnt in (sum_data.get("nonfinite_feature_counts") or {}).items():
            merged_nonfinite_counts[str(fn)] += int(cnt)
        for vid, cnt in (sum_data.get("floor5_sl_hits_by_variant") or {}).items():
            merged_floor5_hits[str(vid)] += int(cnt)
        for vid, val in (sum_data.get("min_scaled_sl_by_variant") or {}).items():
            if val is not None:
                prev = merged_min_scaled_sl.get(vid)
                fv = float(val)
                if prev is None or fv < prev:
                    merged_min_scaled_sl[vid] = fv

        total_1x += int(sum_data.get("trades_1x_count", 0))
        total_stress += int(sum_data.get("trades_stress13x_count", 0))
        slot_summaries.append({
            "slot": slot_id,
            "accel": sum_data.get("accel"),
            "status": sum_data.get("status"),
            "fail": fail_msg,
            "symbols": list(sum_data.get("symbols") or []),
            "strategy_count": int(sum_data.get("strategy_count", 0)),
            "trades_1x_count": int(sum_data.get("trades_1x_count", 0)),
            "trades_stress13x_count": int(sum_data.get("trades_stress13x_count", 0)),
            "total_rows": int(sum_data.get("total_rows", 0)),
            "ctx_build_count": int(sum_data.get("ctx_build_count", 0)),
            "min_scaled_sl_by_variant": dict(sum_data.get("min_scaled_sl_by_variant") or {}),
            "floor5_sl_hits_by_variant": dict(sum_data.get("floor5_sl_hits_by_variant") or {}),
            "elapsed_sec": float(sum_data.get("elapsed_sec", 0.0)),
        })

    if seen_symbols != set(INDICES_6_SYMBOLS):
        raise AssertionError(f"Harvested symbols mismatch: got {sorted(seen_symbols)}, expected {list(INDICES_6_SYMBOLS)}")
    if set(seen_strategies.keys()) != expected_sids or len(seen_strategies) != EXPECTED_STRATEGY_COUNT:
        raise AssertionError(
            f"Harvested strategies mismatch ({len(seen_strategies)}/{EXPECTED_STRATEGY_COUNT}): "
            f"missing={sorted(expected_sids - set(seen_strategies.keys()))} "
            f"extra={sorted(set(seen_strategies.keys()) - expected_sids)}"
        )

    merged_pq_dst = odir / MERGED_PARQUET_PATH.name
    tmp_pq = merged_pq_dst.with_name(f".{merged_pq_dst.name}.tmp.{os.getpid()}.{threading.get_ident()}")
    merged_rows = 0
    merged_variant_counts: Counter[str] = Counter()
    merged_pass_counts: Counter[str] = Counter()
    sym_era_var_seen: set[Tuple[str, str, str]] = set()
    strat_var_pass_seen: set[Tuple[str, str, str]] = set()

    writer: Optional[pq.ParquetWriter] = None
    try:
        writer = pq.ParquetWriter(tmp_pq, PARQUET_ARROW_SCHEMA, compression=PARQUET_COMPRESSION)
        for slot_id, pq_path in parquet_paths:
            with pq.ParquetFile(pq_path) as pf:
                col_names = tuple(pf.schema_arrow.names)
                if col_names != PARQUET_COLUMNS:
                    raise AssertionError(f"{slot_id} parquet columns mismatch: {col_names} != {PARQUET_COLUMNS}")
                for batch in pf.iter_batches(batch_size=100_000):
                    tbl = pa.Table.from_batches([batch]).cast(PARQUET_ARROW_SCHEMA)
                    df_b = tbl.to_pandas()
                    for sym in df_b["symbol"].unique():
                        _assert_allowed_index_symbol(str(sym))
                    for vid in df_b["arch_id"].unique():
                        if str(vid) not in SL_VARIANT_IDS:
                            raise AssertionError(f"{slot_id}: unexpected variant_id {vid!r}")
                    for key in df_b[["symbol", "era", "arch_id"]].drop_duplicates().itertuples(index=False, name=None):
                        sym_era_var_seen.add((str(key[0]), str(key[1]), str(key[2])))
                    for key in df_b[["strategy_id", "arch_id", "pass_type"]].drop_duplicates().itertuples(index=False, name=None):
                        strat_var_pass_seen.add((str(key[0]), str(key[1]), str(key[2])))
                    for a_val, cnt in df_b["arch_id"].value_counts().items():
                        merged_variant_counts[str(a_val)] += int(cnt)
                    for p_val, cnt in df_b["pass_type"].value_counts().items():
                        merged_pass_counts[str(p_val)] += int(cnt)
                    writer.write_table(tbl)
                    merged_rows += int(tbl.num_rows)
                    del df_b
    finally:
        if writer is not None:
            writer.close()
    os.replace(tmp_pq, merged_pq_dst)

    expected_sev = {(s, e, v) for s in INDICES_6_SYMBOLS for e in CANON_ERAS for v in SL_VARIANT_IDS}
    if sym_era_var_seen != expected_sev:
        raise AssertionError(
            f"(symbol, era, variant) coverage mismatch: missing={sorted(expected_sev - sym_era_var_seen)}"
        )

    expected_svp = {(sid, v, p) for sid in expected_sids for v in SL_VARIANT_IDS for p in PASS_TYPES}
    missing_svp = sorted(expected_svp - strat_var_pass_seen)
    for sid, v, p in missing_svp:
        reported_cnt = int(((seen_strat_var_counts.get(sid) or {}).get(v) or {}).get(p, 0))
        if reported_cnt != 0:
            raise AssertionError(f"Summary vs parquet mismatch for missing cell {(sid, v, p)}: summary={reported_cnt}")

    # Automatic Wave 10 IDX_SL_100_BASE parity gate
    parity_report = verify_base_parity_vs_wave10(
        merged_pq_dst,
        w10_parquet_path=w10_parquet_path,
        expected_sids=expected_sids,
    )

    all_spans.sort(key=lambda r: (str(r.get("symbol", "")), str(r.get("era", ""))))
    manifest_out = {
        "schema": "trd_v52_19idx_10yr_sl_variants",
        "status": "PASS",
        "fail": "",
        "slots_harvested": [s["slot"] for s in slot_summaries],
        "expected_slots": list(SLOT_ORDER),
        "symbol_count": len(seen_symbols),
        "symbols": sorted(seen_symbols),
        "strategy_count": len(seen_strategies),
        "sl_variants": [
            {"variant_id": vid, "sl_mult": slm, "max_lot_mult": mlm}
            for vid, slm, mlm in SL_VARIANTS
        ],
        "entry_feature_names": list(ENTRY_FEATURE_NAMES),
        "parquet_column_count": len(PARQUET_COLUMNS),
        "compression": PARQUET_COMPRESSION,
        "merged_parquet": str(merged_pq_dst),
        "merged_parquet_bytes": int(merged_pq_dst.stat().st_size),
        "merged_rows": int(merged_rows),
        "trades_1x_count": int(total_1x),
        "trades_stress13x_count": int(total_stress),
        "merged_pass_counts": dict(sorted(merged_pass_counts.items())),
        "merged_variant_counts": dict(sorted(merged_variant_counts.items())),
        "sym_era_variant_cells": len(sym_era_var_seen),
        "strat_variant_pass_cells_present": len(strat_var_pass_seen),
        "strat_variant_pass_cells_expected": len(expected_svp),
        "missing_zero_trade_cells": [list(x) for x in missing_svp],
        "min_scaled_sl_by_variant": {k: (round(float(v), 4) if v is not None else None) for k, v in sorted(merged_min_scaled_sl.items())},
        "floor5_sl_hits_by_variant": {vid: int(merged_floor5_hits.get(vid, 0)) for vid in SL_VARIANT_IDS},
        "nonfinite_feature_counts": {fn: int(merged_nonfinite_counts.get(fn, 0)) for fn in ENTRY_FEATURE_NAMES},
        "wave10_base_parity": parity_report,
        "slots": slot_summaries,
        "symbol_era_spans": all_spans,
        "per_strategy_counts": dict(sorted(seen_strategies.items())),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    _assert_no_excluded_tokens(json.dumps(manifest_out), MERGED_MANIFEST_PATH.name)
    _atomic_write_json(odir / MERGED_MANIFEST_PATH.name, manifest_out, check_zero_currency=True)
    return manifest_out


def harvest_wave12(*, slots_filter: str = "") -> Dict[str, Any]:
    _assert_k1_only_auth()
    statuses = status_wave12(slots_filter=slots_filter)
    HARVEST_DIR.mkdir(parents=True, exist_ok=True)

    incomplete = [s["slot"] for s in statuses if "COMPLETE" not in str(s.get("status", "")).upper()]
    if incomplete:
        raise RuntimeError(f"Cannot harvest incomplete Wave 12 K1 slots: {incomplete}")
    failed = [(s["slot"], s.get("failure_message")) for s in statuses if str(s.get("failure_message") or "") != ""]
    if failed:
        raise RuntimeError(f"Cannot harvest failed Wave 12 K1 slots: {failed}")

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

    manifest = merge_harvested_outputs(harvest_dir=HARVEST_DIR, out_dir=OUT_DIR)
    p1x = manifest["wave10_base_parity"]["passes"]["1x"]
    pst = manifest["wave10_base_parity"]["passes"]["stress13x"]
    print(
        f"[HARVEST MERGED OK] slots=4/4 | strats={manifest['strategy_count']}/19 | "
        f"symbols={manifest['symbol_count']}/6 | cells={manifest['sym_era_variant_cells']}/60 | "
        f"rows={manifest['merged_rows']:,} | bytes={manifest['merged_parquet_bytes']:,} | "
        f"parity_1x=(dn={p1x['dn']}, max_r={p1x['max_abs_realized_r_diff']:.2e}) | "
        f"parity_stress=(dn={pst['dn']}, max_r={pst['max_abs_realized_r_diff']:.2e}) "
        f"-> {manifest['merged_parquet']}",
        flush=True,
    )
    return manifest


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------
def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Wave 12 K1 4-Slot Tick-Exact 19-Index-Strategy Tight-SL Variant Dispatcher."
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run rendered kernel helper tests on real GER40_week_099.parquet + synthetic early-stop/lot-cap tests.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Stage 4 slot folders, verify K1 auth, private/no-internet, 19/19 atr_norm@75.0, and SHA256-matched embedded sources.",
    )
    parser.add_argument("--push", action="store_true", help="Sync code strictly to K1 and push the 4 Wave 12 kernels.")
    parser.add_argument("--skip-sync", action="store_true", help="Skip code sync to K1 before --push.")
    parser.add_argument("--status", action="store_true", help="Check live Kaggle K1 kernel statuses.")
    parser.add_argument(
        "--harvest",
        action="store_true",
        help="Download all 4 K1 outputs, merge into zstd parquet, and run IDX_SL_100_BASE parity check vs Wave 10.",
    )
    parser.add_argument("--slots", default="", help="Optional comma-separated subset of slot IDs.")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.self_test:
        self_test_wave12()
        return 0
    if args.dry_run:
        dry_run_wave12(slots_filter=args.slots)
        return 0
    if args.push:
        push_wave12(skip_sync=bool(args.skip_sync), slots_filter=args.slots)
        return 0
    if args.harvest:
        harvest_wave12(slots_filter=args.slots)
        return 0
    status_wave12(slots_filter=args.slots)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
