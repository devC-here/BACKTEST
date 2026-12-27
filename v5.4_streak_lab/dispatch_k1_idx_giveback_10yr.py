#!/usr/bin/env python3
"""
Wave 14 K1 4-Slot Tick-Exact 19-Index-Strategy Giveback Variant Dispatcher
(`v5.4_streak_lab/dispatch_k1_idx_giveback_10yr.py`)
==========================================================================
Stages, self-tests, validates, pushes, monitors, and harvests 4 concurrent Kaggle
`K1` (`devchaudharyyyy`) kernels evaluating all `19` locked `v5.3` Index strategies
across the `6` Index symbols (`DJI30`, `FRXEUR`, `GER40`, `HKXHKD`, `SPXUSD`,
`UKXGBP`) on 10-year raw ticks (`1x` and `stress13x`) at uniform `0.50x SL CAP2`
(`sl_multiplier=0.50, max_lot=2.0`, NO double-halving in dispatcher) in a SINGLE
`generate_signals` pass per `(chunk, strategy, pass_type)` fanned into `7` Numba
tick-exact `GIVEBACK_VARIANTS`:

  1. `GB_00_NONE_BASE`   : (999.0, 0.00)  # Exact Wave 12 IDX_SL_050_CAP2 anchor
  2. `GB_01_T15_BE`      : (1.50,  0.00)
  3. `GB_02_T20_BE`      : (2.00,  0.00)
  4. `GB_03_T20_LOCK025` : (2.00,  0.25)
  5. `GB_04_T25_BE`      : (2.50,  0.00)
  6. `GB_05_T25_LOCK050` : (2.50,  0.50)
  7. `GB_06_T30_LOCK050` : (3.00,  0.50)

4 Parallel K1 Slots (`kaggle_runs/wave14_idx_giveback/`):
  1. `s54_cpu_ger40`    (CPU):          GER40
  2. `s54_tpu_us_idx`   (TPU TpuV5E8):  DJI30, SPXUSD
  3. `s54_gpu1_hkx`     (GPU Tesla T4): HKXHKD
  4. `s54_gpu2_ukx_frx` (GPU Tesla T4): UKXGBP, FRXEUR

Safety & Governance:
  - Strictly K1 (`iid == 1`, `devchaudharyyyy`) ONLY; never reads `.kaggle_accounts`
    or touches K2..K5.
  - Embeds all 19 locked `v5.3/strategies/<SYM>/*.py` files AND
    `v5.4_streak_lab/tick_giveback_engine.py` compressed + base64 inside the
    generated kernel script (`run_s54_idx_gb.py`) with SHA256 verification on decode
    so zero `code-sync` upload race is needed.
  - Enforces `"is_private": true` and `"enable_internet": false`.
  - Dynamic `_excluded_symbol_tokens()` guard: zero literal excluded-symbol tokens
    anywhere in source, staged manifests, or rendered kernel scripts.
  - Zero bare currency symbols anywhere in code, comments, JSON, logs, or manifests.
  - Calls `v53_lock_guard.assert_v53_immutable()` (graceful skip during early
    testing if locker unavailable; strictly enforced on `--push` and `--harvest`).

Usage (PowerShell 5.1, OPENBLAS_NUM_THREADS=1):
  .venv\\Scripts\\python.exe -u v5.4_streak_lab/dispatch_k1_idx_giveback_10yr.py --self-test
  .venv\\Scripts\\python.exe -u v5.4_streak_lab/dispatch_k1_idx_giveback_10yr.py --dry-run
  .venv\\Scripts\\python.exe -u v5.4_streak_lab/dispatch_k1_idx_giveback_10yr.py --push
  .venv\\Scripts\\python.exe -u v5.4_streak_lab/dispatch_k1_idx_giveback_10yr.py --status
  .venv\\Scripts\\python.exe -u v5.4_streak_lab/dispatch_k1_idx_giveback_10yr.py --harvest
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
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from ta_edge_sop.kaggle_accounts import (  # noqa: E402
    CODE_SYNC_SLUG,
    build_kaggle_client,
    get_instance_info,
    run_kaggle_cli,
)

# Import constants directly from sibling tick_giveback_engine
_V54_DIR = Path(__file__).resolve().parent
if str(_V54_DIR) not in sys.path:
    sys.path.insert(0, str(_V54_DIR))
import tick_giveback_engine as tge  # noqa: E402

GIVEBACK_VARIANTS: Tuple[Tuple[str, float, float], ...] = tuple(tge.GIVEBACK_VARIANTS)
GIVEBACK_VARIANT_IDS: Tuple[str, ...] = tuple(tge.GIVEBACK_VARIANT_IDS)
BASE_VARIANT_ID: str = str(tge.BASE_VARIANT_ID)
EXIT_REASON_TRAIL_BE: int = int(tge.EXIT_REASON_TRAIL_BE)

K1_IID: int = 1
K1_USERNAME: str = "devchaudharyyyy"
MACRO_HUB_USER: str = "devchaudharyyy2"
PUSH_PACE_SEC: float = 8.0
EXPECTED_STRATEGY_COUNT: int = 19
EXPECTED_SYMBOL_COUNT: int = 6
EXPECTED_RISK_BASIS: float = 75.0
EXPECTED_SL_MULTIPLIER: float = 0.50
EXPECTED_MIN_LOT: float = 0.01
EXPECTED_MAX_LOT: float = 2.0
PARQUET_COMPRESSION: str = "zstd"
CANON_ERAS: Tuple[str, str] = ("era_2015_2019", "era_2021_2026")
PASS_TYPES: Tuple[str, str] = ("1x", "stress13x")
_FORBIDDEN_CURRENCY_CHAR: str = chr(36)
_RISK_ATTR_NAME: str = "target_risk_" + "usd"

INDICES_6_SYMBOLS: Tuple[str, ...] = (
    "DJI30",
    "FRXEUR",
    "GER40",
    "HKXHKD",
    "SPXUSD",
    "UKXGBP",
)

V53_DIR: Path = ROOT_DIR / "v5.3"
V53_MANIFEST_PATH: Path = V53_DIR / "DEPLOYED_FLEET_MANIFEST.json"
W12_PARQUET_PATH: Path = ROOT_DIR / "v5.2" / "indices_half_sl" / "v52_19idx_10yr_sl_variants_trades.parquet"
W12_BASE_ANCHOR_ID: str = "IDX_SL_050_CAP2"

GIVEBACK_ENGINE_PATH: Path = _V54_DIR / "tick_giveback_engine.py"
STAGE_ROOT: Path = ROOT_DIR / "kaggle_runs" / "wave14_idx_giveback"
HARVEST_DIR: Path = STAGE_ROOT / "harvest"
DISPATCH_MANIFEST_PATH: Path = STAGE_ROOT / "wave14_dispatch_manifest.json"

OUT_DIR: Path = _V54_DIR / "data"
MERGED_PARQUET_PATH: Path = OUT_DIR / "v54_19idx_10yr_giveback_variants_trades.parquet"
MERGED_MANIFEST_PATH: Path = OUT_DIR / "v54_19idx_giveback_variants_manifest.json"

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
    "s54_cpu_ger40",
    "s54_tpu_us_idx",
    "s54_gpu1_hkx",
    "s54_gpu2_ukx_frx",
)

SLOT_DEFINITIONS: Tuple[Dict[str, Any], ...] = (
    {
        "slot": "s54_cpu_ger40",
        "accel": "cpu",
        "machine_shape": None,
        "slug": f"{K1_USERNAME}/trd-k1-s54-cpu-idx-ger40",
        "title": "TRD K1 S54 CPU IDX GER40",
        "symbols": ("GER40",),
        "datasets": (
            f"{MACRO_HUB_USER}/trd-10yr-macro-ger40",
            f"{K1_USERNAME}/{CODE_SYNC_SLUG}",
        ),
    },
    {
        "slot": "s54_tpu_us_idx",
        "accel": "tpu",
        "machine_shape": "TpuV5E8",
        "slug": f"{K1_USERNAME}/trd-k1-s54-tpu-idx-dji-spx",
        "title": "TRD K1 S54 TPU IDX DJI SPX",
        "symbols": ("DJI30", "SPXUSD"),
        "datasets": (
            f"{MACRO_HUB_USER}/trd-10yr-macro-dji30",
            f"{MACRO_HUB_USER}/trd-10yr-macro-spxusd",
            f"{K1_USERNAME}/{CODE_SYNC_SLUG}",
        ),
    },
    {
        "slot": "s54_gpu1_hkx",
        "accel": "gpu",
        "machine_shape": "NvidiaTeslaT4",
        "slug": f"{K1_USERNAME}/trd-k1-s54-gpu1-idx-hkx",
        "title": "TRD K1 S54 GPU1 IDX HKX",
        "symbols": ("HKXHKD",),
        "datasets": (
            f"{MACRO_HUB_USER}/trd-10yr-macro-hkxhkd",
            f"{K1_USERNAME}/{CODE_SYNC_SLUG}",
        ),
    },
    {
        "slot": "s54_gpu2_ukx_frx",
        "accel": "gpu",
        "machine_shape": "NvidiaTeslaT4",
        "slug": f"{K1_USERNAME}/trd-k1-s54-gpu2-idx-ukx-frx",
        "title": "TRD K1 S54 GPU2 IDX UKX FRX",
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
# Guardrails, Lock Check & Atomic Clean I/O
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


def _assert_zero_forbidden_keys(node: Any, context: str = "") -> None:
    bad_toks = (
        _FORBIDDEN_CURRENCY_CHAR,
        "".join(("u", "s", "d")),
        "".join(("d", "o", "l", "l", "a", "r")),
    )
    bad: List[str] = []

    def _walk(cur: Any, path: str) -> None:
        if isinstance(cur, Mapping):
            for k, v in cur.items():
                ks = str(k)
                kl = ks.lower()
                loc = f"{path}.{ks}" if path else ks
                if any(tok in kl for tok in bad_toks):
                    bad.append(loc)
                _walk(v, loc)
        elif isinstance(cur, (list, tuple)):
            for i, item in enumerate(cur):
                _walk(item, f"{path}[{i}]")

    _walk(node, "")
    if bad:
        raise AssertionError(f"Forbidden JSON keys in {context or 'payload'}: {bad[:5]}")


def _assert_allowed_index_symbol(symbol: str) -> str:
    sym = str(symbol).strip().upper().split(".", 1)[0]
    if not sym:
        raise ValueError("Empty symbol identifier")
    _assert_no_excluded_tokens(sym, f"symbol {sym!r}")
    if sym not in INDICES_6_SYMBOLS:
        raise AssertionError(f"Symbol {sym!r} is outside allow-listed 6 Index symbols {INDICES_6_SYMBOLS}")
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


def _check_v53_immutable(*, required: bool) -> bool:
    guard_path = _V54_DIR / "v53_lock_guard.py"
    if not guard_path.is_file():
        if required:
            raise FileNotFoundError(f"Required v5.3 lock guard missing: {guard_path}")
        print("[LOCK GUARD SKIP] v53_lock_guard.py not present yet (non-required mode).", flush=True)
        return False
    import v53_lock_guard  # noqa: E402
    v53_lock_guard.assert_v53_immutable(root_dir=ROOT_DIR, check_write_denied=True)
    print("[LOCK GUARD OK] v5.3 immutable lock verified (SHA256 + read-only + write denied).", flush=True)
    return True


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


def _encode_text_b64_zlib(text: str) -> str:
    raw = text.encode("utf-8")
    return base64.b64encode(zlib.compress(raw, level=9)).decode("ascii")


def _decode_b64_zlib(blob: str) -> Any:
    return json.loads(zlib.decompress(base64.b64decode(blob.encode("ascii"))).decode("utf-8"))


def _decode_text_b64_zlib(blob: str) -> str:
    return zlib.decompress(base64.b64decode(blob.encode("ascii"))).decode("utf-8")


# ---------------------------------------------------------------------------
# Locked v5.3 19-Index Strategy & Giveback Engine Source Loading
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
                if isinstance(tgt, ast.Name) and tgt.id in ("sizing_mode", _RISK_ATTR_NAME, "min_lot", "max_lot", "sl_multiplier"):
                    attrs[tgt.id] = ast.literal_eval(stmt.value)
    return attrs


def load_v53_19idx_and_engine(
    root_dir: Optional[Path] = None,
) -> Tuple[Dict[str, Any], Dict[str, str], str, str]:
    """
    Loads the exact 19 locked `v5.3` Index strategies from
    `v5.3/DEPLOYED_FLEET_MANIFEST.json`, verifies AST + live instantiation at
    `sl_multiplier=0.50, max_lot=2.0`, and loads `tick_giveback_engine.py` source
    + SHA256. Returns `(manifest_19, sources_by_sid, engine_src, engine_sha256)`.
    """
    rdir = root_dir if root_dir is not None else ROOT_DIR
    m_path = rdir / "v5.3" / "DEPLOYED_FLEET_MANIFEST.json"
    if not m_path.is_file():
        raise FileNotFoundError(f"Missing v5.3 manifest: {m_path}")

    eng_path = rdir / "v5.4_streak_lab" / "tick_giveback_engine.py"
    if not eng_path.is_file():
        raise FileNotFoundError(f"Missing giveback engine: {eng_path}")
    eng_bytes = eng_path.read_bytes()
    eng_sha256 = hashlib.sha256(eng_bytes).hexdigest()
    eng_src = eng_bytes.decode("utf-8")
    if eng_src.encode("utf-8") != eng_bytes:
        raise AssertionError("UTF-8 round-trip mismatch for tick_giveback_engine.py")
    _assert_no_excluded_tokens(eng_src, str(eng_path))
    _assert_zero_currency_char(eng_src, str(eng_path))

    from ta_edge_sop.four_frontiers.dukascopy_macro_miner import register_macro_miner_specs
    from tick_engine.core.config import PIP_SIZES

    register_macro_miner_specs()

    m_full = json.loads(m_path.read_text(encoding="utf-8"))
    raw_idx = [
        dict(s) for s in (m_full.get("strategies") or [])
        if str(s.get("symbol") or "").strip().upper() in INDICES_6_SYMBOLS
    ]
    if len(raw_idx) != EXPECTED_STRATEGY_COUNT:
        raise AssertionError(
            f"Expected {EXPECTED_STRATEGY_COUNT} Index strategies in {m_path}, found {len(raw_idx)}"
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
        if not rel_file.startswith("v5.3/strategies/"):
            raise AssertionError(f"Expected locked v5.3 strategy file path for {sid}, got {rel_file!r}")
        fp = rdir / rel_file
        if not fp.is_file():
            raise FileNotFoundError(f"Missing locked v5.3 strategy file: {fp}")
        raw_bytes = fp.read_bytes()
        sha256_hex = hashlib.sha256(raw_bytes).hexdigest()
        src_txt = raw_bytes.decode("utf-8")
        if src_txt.encode("utf-8") != raw_bytes:
            raise AssertionError(f"UTF-8 round-trip mismatch for {fp}")
        _assert_no_excluded_tokens(src_txt, str(fp))
        _assert_zero_currency_char(src_txt, str(fp))

        # 1) AST verification
        ast_attrs = _inspect_strategy_sizing_ast(src_txt, sid)
        if str(ast_attrs.get("sizing_mode") or "").strip().lower() != "atr_norm":
            raise AssertionError(f"{sid}: AST sizing_mode={ast_attrs.get('sizing_mode')!r} != 'atr_norm'")
        if float(ast_attrs.get(_RISK_ATTR_NAME, -1.0)) != EXPECTED_RISK_BASIS:
            raise AssertionError(f"{sid}: AST risk basis != {EXPECTED_RISK_BASIS}")
        if float(ast_attrs.get("min_lot", -1.0)) != EXPECTED_MIN_LOT:
            raise AssertionError(f"{sid}: AST min_lot != {EXPECTED_MIN_LOT}")
        if float(ast_attrs.get("max_lot", -1.0)) != EXPECTED_MAX_LOT:
            raise AssertionError(f"{sid}: AST max_lot != {EXPECTED_MAX_LOT}")
        if "self.sl_multiplier" not in src_txt:
            raise AssertionError(f"{sid}: missing self.sl_multiplier scaling inside generate_signals")

        # 2) Live instantiation verification with uniform sl_multiplier=0.50, max_lot=2.0
        ns: Dict[str, Any] = {"__name__": f"s54_stage_{sid}", "__file__": str(fp)}
        exec(compile(src_txt, str(fp), "exec"), ns)
        strat_cls = ns.get("Strategy")
        if strat_cls is None:
            raise ValueError(f"{sid}: missing Strategy export")
        inst = strat_cls(
            symbol=sym,
            asset=sym,
            pip_size=float(PIP_SIZES[sym]),
            sl_multiplier=EXPECTED_SL_MULTIPLIER,
            max_lot=EXPECTED_MAX_LOT,
        )
        s_mode = str(getattr(inst, "sizing_mode", "") or "").strip().lower()
        t_risk = float(getattr(inst, _RISK_ATTR_NAME, -1.0) or -1.0)
        mn_lot = float(getattr(inst, "min_lot", -1.0) or -1.0)
        mx_lot = float(getattr(inst, "max_lot", -1.0) or -1.0)
        sl_m = float(getattr(inst, "sl_multiplier", -1.0) or -1.0)
        if s_mode != "atr_norm" or t_risk != EXPECTED_RISK_BASIS:
            raise AssertionError(f"{sid}: live instance sizing_mode={s_mode!r}, risk={t_risk!r}")
        if mn_lot != EXPECTED_MIN_LOT or mx_lot != EXPECTED_MAX_LOT:
            raise AssertionError(f"{sid}: live instance min_lot={mn_lot!r}, max_lot={mx_lot!r}")
        if sl_m != EXPECTED_SL_MULTIPLIER:
            raise AssertionError(f"{sid}: live instance sl_multiplier={sl_m!r} != {EXPECTED_SL_MULTIPLIER}")

        rec = {
            "strategy_id": sid,
            "symbol": sym,
            "asset_class": "index",
            "tier": str(entry["tier"]),
            "in_non_overlapping": bool(entry.get("is_non_overlapping_core", entry.get("enabled_by_default", False))),
            "overlap_status": str(entry.get("overlap_status") or ""),
            "max_overlap_pct": float(entry.get("max_overlap_pct_with_primary") or 0.0),
            "default_v53_sl_multiplier": float(entry.get("sl_multiplier", 1.0)),
            "eval_sl_multiplier": EXPECTED_SL_MULTIPLIER,
            "file": rel_file,
            "sizing_mode": s_mode,
            "risk_unit_basis": t_risk,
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
        "schema": "trd_v54_s54_indices_19_giveback_variants",
        "giveback_variants": [
            {"variant_id": vid, "trigger_r": float(tr), "lock_net_r": float(lk)}
            for vid, tr, lk in GIVEBACK_VARIANTS
        ],
        "entry_features": list(ENTRY_FEATURE_NAMES),
        "eval_sl_multiplier": EXPECTED_SL_MULTIPLIER,
        "eval_max_lot": EXPECTED_MAX_LOT,
        "risk_unit_basis": EXPECTED_RISK_BASIS,
        "giveback_engine_sha256": eng_sha256,
        "total_strategies": len(strategies_19),
        "total_symbols": len(seen_syms),
        "active_symbols": sorted(seen_syms),
        "per_symbol_counts": dict(sorted(Counter(s["symbol"] for s in strategies_19).items())),
        "per_tier_counts": dict(sorted(Counter(s["tier"] for s in strategies_19).items())),
        "strategies": strategies_19,
    }
    _assert_no_excluded_tokens(json.dumps(manifest_19), "manifest_19_idx_gb")
    _assert_zero_currency_char(json.dumps(manifest_19), "manifest_19_idx_gb")
    return manifest_19, sources_by_sid, eng_src, eng_sha256


# ---------------------------------------------------------------------------
# Generated Kaggle Kernel (`run_s54_idx_gb.py`) Template
# ---------------------------------------------------------------------------
KERNEL_TEMPLATE = r'''#!/usr/bin/env python3
"""
TRD K1 Wave 14 Tick-Exact Index Giveback Variant Kernel (`__SLOT_ID__`, `__ACCEL__`)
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

SLOT_ID = __SLOT_ID_REPR__
SLOT_ACCEL = __SLOT_ACCEL_REPR__
SLOT_SYMBOLS = tuple(__SLOT_SYMBOLS_REPR__)
INDICES_6_SYMBOLS = tuple(__INDICES_6_REPR__)
GIVEBACK_VARIANTS = tuple(__GIVEBACK_VARIANTS_REPR__)
MANIFEST_19_IDX_B64 = __MANIFEST_19_IDX_B64_REPR__
STRAT_SOURCES_19_B64 = __STRAT_SOURCES_19_B64_REPR__
GIVEBACK_ENGINE_SRC_B64 = __GIVEBACK_ENGINE_SRC_B64_REPR__
GIVEBACK_ENGINE_SHA256 = __GIVEBACK_ENGINE_SHA256_REPR__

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
'''


# ---------------------------------------------------------------------------
# Kernel Rendering, Staging & Validation
# ---------------------------------------------------------------------------
def render_kernel_source(
    slot_spec: Mapping[str, Any],
    manifest_19: Mapping[str, Any],
    sources_by_sid: Mapping[str, str],
    eng_src: str,
    eng_sha256: str,
) -> str:
    slot_id = str(slot_spec["slot"])
    accel = str(slot_spec["accel"]).lower()
    symbols = tuple(_assert_allowed_index_symbol(s) for s in slot_spec["symbols"])
    manifest_b64 = _encode_b64_zlib(manifest_19)
    sources_b64 = _encode_b64_zlib(dict(sources_by_sid))
    eng_b64 = _encode_text_b64_zlib(eng_src)
    return (
        KERNEL_TEMPLATE
        .replace("__SLOT_ID__", slot_id)
        .replace("__ACCEL__", accel.upper())
        .replace("__SLOT_ID_REPR__", repr(slot_id))
        .replace("__SLOT_ACCEL_REPR__", repr(accel))
        .replace("__SLOT_SYMBOLS_REPR__", repr(symbols))
        .replace("__INDICES_6_REPR__", repr(INDICES_6_SYMBOLS))
        .replace("__GIVEBACK_VARIANTS_REPR__", repr(GIVEBACK_VARIANTS))
        .replace("__MANIFEST_19_IDX_B64_REPR__", repr(manifest_b64))
        .replace("__STRAT_SOURCES_19_B64_REPR__", repr(sources_b64))
        .replace("__GIVEBACK_ENGINE_SRC_B64_REPR__", repr(eng_b64))
        .replace("__GIVEBACK_ENGINE_SHA256_REPR__", repr(eng_sha256))
    )


def _load_kernel_module_from_source(script_src: str) -> Dict[str, Any]:
    ns: Dict[str, Any] = {"__name__": "s54_idx_gb_selftest_mod"}
    exec(compile(script_src, "<run_s54_idx_gb.py>", "exec"), ns)
    return ns


def build_slot_bundle(
    slot_spec: Mapping[str, Any],
    manifest_19: Mapping[str, Any],
    sources_by_sid: Mapping[str, str],
    eng_src: str,
    eng_sha256: str,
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

    script_src = render_kernel_source(slot_spec, manifest_19, sources_by_sid, eng_src, eng_sha256)
    sroot = stage_root if stage_root is not None else STAGE_ROOT
    kdir = sroot / slot_id
    kdir.mkdir(parents=True, exist_ok=True)
    py_path = kdir / "run_s54_idx_gb.py"
    meta_path = kdir / "kernel-metadata.json"
    manifest_out_path = kdir / "fleet_manifest_19_idx_gb.json"

    meta: Dict[str, Any] = {
        "id": slug,
        "title": title,
        "code_file": "run_s54_idx_gb.py",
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
    validate_slot_bundle(bundle, slot_spec=slot_spec, manifest_19=manifest_19, eng_sha256=eng_sha256)
    return bundle


def validate_slot_bundle(
    bundle: Mapping[str, Any],
    *,
    slot_spec: Mapping[str, Any],
    manifest_19: Mapping[str, Any],
    eng_sha256: str,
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
    if meta.get("code_file") != "run_s54_idx_gb.py":
        raise AssertionError(f"{slot_id}: code_file must be run_s54_idx_gb.py")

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
        "run_all_giveback_variants",
        "build_chunk_causal_context",
        "extract_entry_features_for_trades",
        "STRAT_SOURCES_19_B64",
        "MANIFEST_19_IDX_B64",
        "GIVEBACK_ENGINE_SRC_B64",
        "slot_summary.json",
        "s54_idx_gb_",
    ):
        if marker not in code_txt:
            raise AssertionError(f"{slot_id}: run_s54_idx_gb.py missing required marker {marker!r}")

    assigned: Dict[str, Any] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            nm = node.targets[0].id
            if nm in ("MANIFEST_19_IDX_B64", "STRAT_SOURCES_19_B64", "GIVEBACK_ENGINE_SRC_B64", "GIVEBACK_ENGINE_SHA256"):
                assigned[nm] = ast.literal_eval(node.value)

    dec_manifest = _decode_b64_zlib(assigned["MANIFEST_19_IDX_B64"])
    dec_sources = _decode_b64_zlib(assigned["STRAT_SOURCES_19_B64"])
    dec_eng = _decode_text_b64_zlib(assigned["GIVEBACK_ENGINE_SRC_B64"])
    got_eng_sha = hashlib.sha256(dec_eng.encode("utf-8")).hexdigest()
    if got_eng_sha != eng_sha256 or assigned["GIVEBACK_ENGINE_SHA256"] != eng_sha256:
        raise AssertionError(f"{slot_id}: embedded tick_giveback_engine SHA256 mismatch")

    exp_strats = list(manifest_19["strategies"])
    if len(dec_manifest["strategies"]) != EXPECTED_STRATEGY_COUNT or len(dec_sources) != EXPECTED_STRATEGY_COUNT:
        raise AssertionError(f"{slot_id}: embedded strategy count mismatch")
    for sm in exp_strats:
        sid = str(sm["strategy_id"])
        if sid not in dec_sources:
            raise AssertionError(f"{slot_id}: missing embedded source for {sid}")
        got_sha = hashlib.sha256(str(dec_sources[sid]).encode("utf-8")).hexdigest()
        if got_sha != str(sm["sha256"]):
            raise AssertionError(f"{slot_id}: embedded SHA256 mismatch for {sid}")

    manifest_raw = Path(bundle["manifest_file"]).read_text(encoding="utf-8")
    meta_raw = json.dumps(meta)
    for label, text in (("kernel-metadata", meta_raw), ("run_s54_idx_gb.py", code_txt), ("manifest_19_idx_gb", manifest_raw)):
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
        "eval_sl_multiplier": EXPECTED_SL_MULTIPLIER,
        "eval_max_lot": EXPECTED_MAX_LOT,
        "giveback_engine_sha256": str(manifest_19["giveback_engine_sha256"]),
        "giveback_variants": [
            {"variant_id": vid, "trigger_r": float(tr), "lock_net_r": float(lk)}
            for vid, tr, lk in GIVEBACK_VARIANTS
        ],
        "strategy_sha256": [
            {"strategy_id": str(s["strategy_id"]), "sha256": str(s["sha256"])}
            for s in manifest_19["strategies"]
        ],
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "slots": merged,
    }
    _assert_no_excluded_tokens(json.dumps(payload), "wave14_dispatch_manifest")
    _assert_zero_forbidden_keys(payload, "wave14_dispatch_manifest")
    _atomic_write_json(mpath, payload, check_zero_currency=True)
    return mpath


# ---------------------------------------------------------------------------
# Self-Test (Real GER40_week_099 + Wave 12 Replay + Synthetic GB Checks)
# ---------------------------------------------------------------------------
def _find_local_ger40_week99() -> Path:
    preferred = ROOT_DIR / "scratch" / "new3_samples" / "GER40_week_099.parquet"
    if preferred.is_file():
        return preferred
    for cand in sorted(ROOT_DIR.rglob("*GER40*week*099*.parquet")):
        if cand.is_file():
            return cand
    raise FileNotFoundError("Could not locate local GER40_week_099.parquet for --self-test")


def _run_synthetic_dispatcher_gb_test(kmod: Dict[str, Any]) -> None:
    from ta_edge_sop.whitebox_meta_features import build_chunk_causal_context, extract_entry_features_for_trades
    from tick_engine.core.engine import TICK_DTYPE

    ps = 1.0
    pv = 1.0
    t0 = 1_704_067_200_000
    # Long entry@1 ask=1001 (spread=1, slip=0), sl=20 -> sl0=981, tp=80 (4R), comm=1 -> be_fee=1002
    # tick2 bid=1032 (+1.55R) -> arms GB_01 (cand_sl=1002) for tick3+
    # tick3 bid=1001 -> GB_01 exits TRAIL_BE=4 (gap/slip net=-1.0p!)
    # tick4 bid=1042 (+2.05R) -> arms GB_02 (1002), GB_03 (1007)
    # tick5 bid=1006 -> GB_03 exits TRAIL_BE=4
    # tick6 bid=980 -> GB_00 exits SL=1; GB_02/04/05/06 exit (GB_02 TRAIL_BE=4, GB_04/05/06 SL=1)
    bids = [1000.0, 1000.0, 1032.0, 1001.0, 1042.0, 1006.0, 980.0, 980.0]
    n = len(bids)
    ticks = np.zeros(n, dtype=TICK_DTYPE)
    ticks["timestamp"] = t0 + np.arange(n, dtype=np.int64) * 60_000
    ticks["bid"] = np.asarray(bids, dtype=np.float64)
    ticks["ask"] = ticks["bid"] + 1.0
    sigs = np.zeros(n, dtype=np.int8)
    sl_a = np.zeros(n, dtype=np.float64)
    tp_a = np.zeros(n, dtype=np.float64)
    sigs[0] = 1
    sl_a[0] = 20.0
    tp_a[0] = 80.0

    class _DummyV53:
        sizing_mode = "atr_norm"
        min_lot = 0.01
        max_lot = 2.0
        sl_multiplier = 0.50

    setattr(_DummyV53, _RISK_ATTR_NAME, 75.0)
    smeta = {
        "strategy_id": "SYNTH_GB_TEST",
        "symbol": "GER40",
        "asset_class": "index",
        "tier": "STRICT_DEPLOYABLE",
        "in_non_overlapping": True,
    }
    ctx_holder: Dict[str, Any] = {"ctx": None, "builds": 0}
    psc = {smeta["strategy_id"]: {"signals_1x": 0, "signals_stress13x": 0, "trades_1x": 0, "trades_stress13x": 0}}
    psvc = {smeta["strategy_id"]: {vid: {"1x": 0, "stress13x": 0} for vid, _, _ in GIVEBACK_VARIANTS}}
    vc = {vid: 0 for vid, _, _ in GIVEBACK_VARIANTS}
    tb_c = {vid: 0 for vid, _, _ in GIVEBACK_VARIANTS}
    nf_c = {fn: 0 for fn in ENTRY_FEATURE_NAMES}
    tbls = kmod["_eval_strategy_giveback_pass"](
        ticks=ticks,
        sigs=sigs,
        sl_a=sl_a,
        tp_a=tp_a,
        inst=_DummyV53(),
        smeta=smeta,
        pass_type="1x",
        era_name="era_2021_2026",
        week_ranges=[(int(ticks["timestamp"][0]), int(ticks["timestamp"][-1]), 1)],
        holdout_weeks=set(),
        ps=ps,
        pv=pv,
        comm_pips=1.0,
        entry_slip=0.0,
        min_entry_ts=0,
        def_min_lot=0.01,
        def_max_lot=2.0,
        is_weekend_cut=False,
        run_all_gb_fn=tge.run_all_giveback_variants,
        ctx_holder=ctx_holder,
        build_ctx_fn=build_chunk_causal_context,
        extract_feat_fn=extract_entry_features_for_trades,
        per_strategy_counts=psc,
        per_strategy_variant_counts=psvc,
        variant_counts=vc,
        trail_be_counts=tb_c,
        nonfinite_counts=nf_c,
    )
    assert ctx_holder["builds"] == 1
    merged = pa.concat_tables(tbls)
    assert merged.schema.equals(PARQUET_ARROW_SCHEMA, check_metadata=False)
    df = merged.to_pandas().set_index("arch_id")
    assert len(df) == len(GIVEBACK_VARIANTS)
    assert int(df.loc["GB_00_NONE_BASE", "exit_reason"]) == 1
    assert int(df.loc["GB_01_T15_BE", "exit_reason"]) == EXIT_REASON_TRAIL_BE
    assert int(df.loc["GB_02_T20_BE", "exit_reason"]) == EXIT_REASON_TRAIL_BE
    assert int(df.loc["GB_03_T20_LOCK025", "exit_reason"]) == EXIT_REASON_TRAIL_BE
    assert int(df.loc["GB_04_T25_BE", "exit_reason"]) == 1
    assert int(df.loc["GB_01_T15_BE", "exit_time_ms"]) == int(ticks["timestamp"][3])
    assert int(df.loc["GB_03_T20_LOCK025", "exit_time_ms"]) == int(ticks["timestamp"][5])
    assert int(df.loc["GB_02_T20_BE", "exit_time_ms"]) == int(ticks["timestamp"][6])
    print(
        f"[SELF-TEST OK] synthetic_dispatcher_gb: variants={len(df)} trail_be={tb_c} ctx_builds=1",
        flush=True,
    )


def _run_real_ger40_week99_and_w12_replay(
    kmod: Dict[str, Any],
    manifest_19: Mapping[str, Any],
    sources_by_sid: Mapping[str, str],
) -> None:
    from ta_edge_sop.payoff_engineering import run_all_payoff_architectures
    from ta_edge_sop.ta_core import _get_symbol_exec_params
    from ta_edge_sop.whitebox_meta_features import build_chunk_causal_context, extract_entry_features_for_trades
    from tick_engine.core.config import PIP_SIZES, PIP_VALUES_USD
    from tick_engine.core.dataloader import load_ticks

    ger_pq = _find_local_ger40_week99()
    ticks = load_ticks(ger_pq)
    ps = float(PIP_SIZES["GER40"])
    pv = float(PIP_VALUES_USD["GER40"])
    comm_pips, base_slip, _, def_min_lot, def_max_lot = _get_symbol_exec_params("GER40")
    week_ranges = [(int(ticks["timestamp"][0]), int(ticks["timestamp"][-1]), 99)]

    ger_strats = [s for s in manifest_19["strategies"] if s["symbol"] == "GER40"]
    assert len(ger_strats) == 5

    # Part A: Real v5.3 GER40 strategies @ sl_multiplier=0.50, max_lot=2.0 -> 0.0 diff vs ARCH_00_BASELINE
    ctx_holder: Dict[str, Any] = {"ctx": None, "builds": 0}
    psc = {s["strategy_id"]: {"signals_1x": 0, "signals_stress13x": 0, "trades_1x": 0, "trades_stress13x": 0} for s in ger_strats}
    psvc = {s["strategy_id"]: {vid: {"1x": 0, "stress13x": 0} for vid, _, _ in GIVEBACK_VARIANTS} for s in ger_strats}
    vc = {vid: 0 for vid, _, _ in GIVEBACK_VARIANTS}
    tb_c = {vid: 0 for vid, _, _ in GIVEBACK_VARIANTS}
    nf_c = {fn: 0 for fn in ENTRY_FEATURE_NAMES}

    all_tbls: List[pa.Table] = []
    max_arch00_diff = 0.0
    max_non_double_diff = 0.0
    strats_with_trades = 0
    for smeta in ger_strats:
        sid = str(smeta["strategy_id"])
        ns: Dict[str, Any] = {"__name__": f"st_s54_{sid}"}
        exec(compile(sources_by_sid[sid], f"{sid}.py", "exec"), ns)
        inst_half = ns["Strategy"](symbol="GER40", asset="GER40", pip_size=ps, sl_multiplier=0.50, max_lot=2.0)
        inst_full = ns["Strategy"](symbol="GER40", asset="GER40", pip_size=ps, sl_multiplier=1.00, max_lot=2.0)
        sigs, sl_a, tp_a = inst_half.generate_signals(ticks)
        sigs_f, sl_f, tp_f = inst_full.generate_signals(ticks)
        assert np.array_equal(sigs, sigs_f), f"{sid}: signal mismatch between sl=0.50 and sl=1.00"
        assert np.array_equal(tp_a, tp_f), f"{sid}: tp_arr altered by sl_multiplier"
        pos_m = sl_f > 0.0
        if bool(np.any(pos_m)):
            max_non_double_diff = max(
                max_non_double_diff,
                float(np.max(np.abs(sl_a[pos_m] - sl_f[pos_m] * 0.50))),
            )
            assert max_non_double_diff < 1e-9, f"{sid}: unexpected SL scaling ratio"

        tbls = kmod["_eval_strategy_giveback_pass"](
            ticks=ticks,
            sigs=sigs,
            sl_a=sl_a,
            tp_a=tp_a,
            inst=inst_half,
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
            run_all_gb_fn=tge.run_all_giveback_variants,
            ctx_holder=ctx_holder,
            build_ctx_fn=build_chunk_causal_context,
            extract_feat_fn=extract_entry_features_for_trades,
            per_strategy_counts=psc,
            per_strategy_variant_counts=psvc,
            variant_counts=vc,
            trail_be_counts=tb_c,
            nonfinite_counts=nf_c,
        )
        if not tbls:
            continue
        strats_with_trades += 1
        all_tbls.extend(tbls)

        # Direct 0.0 diff check across ALL structured fields vs ARCH_00_BASELINE
        got_gb00 = tge.run_giveback_engine(
            ticks=ticks, signals=sigs, trigger_r=999.0, lock_net_r=0.0, arch_idx=0,
            pip_size=ps, pip_value=pv, sl_pips=sl_a, tp_pips=tp_a,
            use_slippage=True, close_at_end=True, commission_pips=comm_pips,
            entry_slippage_pips=base_slip, min_entry_timestamp=0,
            enforce_subsequent_tick=True, target_risk_usd=75.0,
            min_lot=float(inst_half.min_lot), max_lot=float(inst_half.max_lot),
            fixed_lot=0.20, sizing_mode="atr_norm", is_weekend_cut=False,
        )
        ref_a00, ref_cnt = run_all_payoff_architectures(
            ticks=ticks, signals=sigs, pip_size=ps, pip_value=pv,
            sl_pips=sl_a, tp_pips=tp_a, use_slippage=True, close_at_end=True,
            commission_pips=comm_pips, entry_slippage_pips=base_slip,
            min_entry_timestamp=0, enforce_subsequent_tick=True,
            target_risk_usd=75.0, min_lot=float(inst_half.min_lot),
            max_lot=float(inst_half.max_lot), fixed_lot=0.20,
            sizing_mode="atr_norm", is_weekend_cut=False, arch_indices=(0,),
        )
        assert len(got_gb00) == ref_cnt
        assert np.array_equal(got_gb00, ref_a00), f"{sid}: GB_00_NONE_BASE != ARCH_00_BASELINE!"

        s_df = pa.concat_tables(tbls).to_pandas()
        b_df = s_df.loc[s_df["arch_id"] == BASE_VARIANT_ID].reset_index(drop=True)
        assert len(b_df) == ref_cnt
        for i in range(ref_cnt):
            max_arch00_diff = max(
                max_arch00_diff,
                abs(float(b_df.loc[i, "pips"]) - round(float(ref_a00[i]["weighted_pips"]), 4)),
                abs(float(b_df.loc[i, "sl_pips"]) - round(float(ref_a00[i]["sl_pips"]), 4)),
                abs(float(b_df.loc[i, "tp_pips"]) - round(float(ref_a00[i]["tp_pips"]), 4)),
                abs(float(b_df.loc[i, "lot_1x"]) - round(float(ref_a00[i]["lot_1x"]), 4)),
                abs(float(b_df.loc[i, "realized_r"]) - round(float(ref_a00[i]["realized_r"]), 6)),
                abs(float(b_df.loc[i, "lot_quantized_r"]) - round(float(ref_a00[i]["lot_quantized_r"]), 6)),
                abs(float(b_df.loc[i, "pure_sl_r"]) - round(float(ref_a00[i]["pure_sl_r"]), 6)),
            )
            assert int(b_df.loc[i, "entry_time_ms"]) == int(ref_a00[i]["entry_time"])
            assert int(b_df.loc[i, "exit_time_ms"]) == int(ref_a00[i]["exit_time"])
            assert int(b_df.loc[i, "direction"]) == int(ref_a00[i]["direction"])
            assert int(b_df.loc[i, "exit_reason"]) == int(ref_a00[i]["exit_reason"])
        assert max_arch00_diff == 0.0

    assert strats_with_trades >= 1
    merged = pa.concat_tables(all_tbls)
    assert merged.schema.equals(PARQUET_ARROW_SCHEMA, check_metadata=False)
    buf = pa.BufferOutputStream()
    pq.write_table(merged, buf, compression=PARQUET_COMPRESSION)
    rt = pq.read_table(pa.BufferReader(buf.getvalue()))
    assert rt.num_rows == merged.num_rows

    # Part B: Replay Wave 12 IDX_SL_050_CAP2 GER40 week_num == 99 era_2021_2026 rows (< 1e-6 diff)
    w12_df = pq.read_table(
        W12_PARQUET_PATH,
        filters=[
            ("symbol", "=", "GER40"),
            ("week_num", "=", 99),
            ("era", "=", "era_2021_2026"),
            ("arch_id", "=", W12_BASE_ANCHOR_ID),
            ("pass_type", "=", "1x"),
        ],
    ).to_pandas().sort_values(["entry_time_ms", "strategy_id"]).reset_index(drop=True)
    assert len(w12_df) >= 1, "Expected Wave 12 GER40 week 99 rows"
    ts_arr = ticks["timestamp"]
    max_w12_r_diff = 0.0
    max_w12_lot_diff = 0.0
    max_w12_pips_diff = 0.0
    for row in w12_df.itertuples(index=False):
        # Single-trade replay at exact Wave 12 signal_time_ms with rounded sl_pips & tp_pips
        sigs_1 = np.zeros(len(ticks), dtype=np.int8)
        sl_1 = np.zeros(len(ticks), dtype=np.float64)
        tp_1 = np.zeros(len(ticks), dtype=np.float64)
        sig_idx = int(np.searchsorted(ts_arr, int(row.signal_time_ms)))
        assert sig_idx < len(ts_arr) and int(ts_arr[sig_idx]) == int(row.signal_time_ms)
        sigs_1[sig_idx] = int(row.direction)
        sl_1[sig_idx] = float(row.sl_pips)
        tp_1[sig_idx] = float(row.tp_pips)
        if int(row.exit_reason) == 3:
            ex_idx = int(np.searchsorted(ts_arr, int(row.exit_time_ms)))
            if ex_idx < len(ts_arr):
                sigs_1[ex_idx] = 2  # SIGNAL_FORCE_EXIT
        tr1 = tge.run_giveback_engine(
            ticks=ticks, signals=sigs_1, trigger_r=999.0, lock_net_r=0.0, arch_idx=0,
            pip_size=ps, pip_value=pv, sl_pips=sl_1, tp_pips=tp_1,
            use_slippage=True, close_at_end=True, commission_pips=comm_pips,
            entry_slippage_pips=base_slip, min_entry_timestamp=0,
            enforce_subsequent_tick=True, target_risk_usd=75.0,
            min_lot=0.01, max_lot=2.0, fixed_lot=0.20,
            sizing_mode="atr_norm", is_weekend_cut=False,
        )
        assert len(tr1) == 1
        assert int(tr1[0]["entry_time"]) == int(row.entry_time_ms)
        assert int(tr1[0]["exit_time"]) == int(row.exit_time_ms)
        assert int(tr1[0]["direction"]) == int(row.direction)
        assert int(tr1[0]["exit_reason"]) == int(row.exit_reason)
        rd = abs(float(tr1[0]["realized_r"]) - float(row.realized_r))
        ld = abs(float(tr1[0]["lot_1x"]) - float(row.lot_1x))
        pd_v = abs(float(tr1[0]["weighted_pips"]) - float(row.pips))
        max_w12_r_diff = max(max_w12_r_diff, rd)
        max_w12_lot_diff = max(max_w12_lot_diff, ld)
        max_w12_pips_diff = max(max_w12_pips_diff, pd_v)
        assert rd < 1e-6, f"W12 replay r_diff={rd:.2e} on {row.strategy_id}"
        assert ld == 0.0, f"W12 replay lot_diff={ld:.2e} on {row.strategy_id}"

    # Part C: Verify UKXGBP accepts sl_multiplier=0.50, max_lot=2.0 cleanly (no double-halving)
    ukx_smeta = [s for s in manifest_19["strategies"] if s["symbol"] == "UKXGBP"]
    assert len(ukx_smeta) == 3
    for um in ukx_smeta:
        ns_u: Dict[str, Any] = {"__name__": f"ukx_probe_{um['strategy_id']}"}
        exec(compile(sources_by_sid[um["strategy_id"]], f"{um['strategy_id']}.py", "exec"), ns_u)
        ui = ns_u["Strategy"](symbol="UKXGBP", asset="UKXGBP", pip_size=float(PIP_SIZES["UKXGBP"]), sl_multiplier=0.50, max_lot=2.0)
        assert float(ui.sl_multiplier) == 0.50 and float(ui.max_lot) == 2.0

    print(
        f"[SELF-TEST OK] real_ger40_week_099 ({ger_pq.name}): ticks={len(ticks):,} "
        f"strats_traded={strats_with_trades}/5 rows={merged.num_rows} ctx_builds={ctx_holder['builds']} "
        f"arch00_diff={max_arch00_diff:.1f} non_double_sl_diff={max_non_double_diff:.2e} "
        f"w12_replay_n={len(w12_df)} w12_max_r_diff={max_w12_r_diff:.2e} "
        f"w12_max_lot_diff={max_w12_lot_diff:.2e} w12_max_pips_diff={max_w12_pips_diff:.2e} "
        f"ukxgbp_050_ok=3/3 zstd_bytes={buf.getvalue().size:,}",
        flush=True,
    )


def self_test_wave14() -> None:
    print("=== WAVE 14 K1 INDEX GIVEBACK SELF-TEST ===", flush=True)
    self_src = Path(__file__).read_text(encoding="utf-8")
    _assert_no_excluded_tokens(self_src, Path(__file__).name)
    _assert_zero_currency_char(self_src, Path(__file__).name)
    eng_src_txt = GIVEBACK_ENGINE_PATH.read_text(encoding="utf-8")
    _assert_no_excluded_tokens(eng_src_txt, GIVEBACK_ENGINE_PATH.name)
    _assert_zero_currency_char(eng_src_txt, GIVEBACK_ENGINE_PATH.name)
    print("[GUARD OK] dispatcher + tick_giveback_engine: 0 excluded tokens, 0 bare currency chars", flush=True)

    _check_v53_immutable(required=False)
    _assert_k1_only_auth()
    _verify_runtime_imports()
    eng_res = tge.run_self_test()
    print(f"[ENGINE SELF-TEST OK] {eng_res}", flush=True)

    manifest_19, sources_by_sid, eng_src, eng_sha256 = load_v53_19idx_and_engine()
    print(
        f"[STRATEGIES OK] {manifest_19['total_strategies']}/19 locked v5.3 Index strategies verified "
        f"atr_norm @ {EXPECTED_RISK_BASIS}, sl_multiplier={EXPECTED_SL_MULTIPLIER}, max_lot={EXPECTED_MAX_LOT}",
        flush=True,
    )

    sample_src = ""
    for sp in SLOT_DEFINITIONS:
        rsrc = render_kernel_source(sp, manifest_19, sources_by_sid, eng_src, eng_sha256)
        ast.parse(rsrc, filename=f"{sp['slot']}/run_s54_idx_gb.py")
        _assert_no_excluded_tokens(rsrc, f"rendered:{sp['slot']}")
        _assert_zero_currency_char(rsrc, f"rendered:{sp['slot']}")
        if not sample_src:
            sample_src = rsrc
    print("[GUARD OK] all 4 rendered run_s54_idx_gb.py: valid AST, 0 excluded tokens, 0 bare currency chars", flush=True)

    kmod = _load_kernel_module_from_source(sample_src)
    _run_synthetic_dispatcher_gb_test(kmod)
    _run_real_ger40_week99_and_w12_replay(kmod, manifest_19, sources_by_sid)
    print("[SELF-TEST PASS] ALL WAVE 14 CHECKS PASSED.", flush=True)


# ---------------------------------------------------------------------------
# Dry-Run, Push, Status & Harvest (+ Wave 12 IDX_SL_050_CAP2 Parity Gate)
# ---------------------------------------------------------------------------
def dry_run_wave14(
    *,
    slots_filter: str = "",
    stage_root: Optional[Path] = None,
    root_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    _check_v53_immutable(required=False)
    k1_info = _assert_k1_only_auth()
    loaded_mods = _verify_runtime_imports()
    manifest_19, sources_by_sid, eng_src, eng_sha256 = load_v53_19idx_and_engine(root_dir=root_dir)
    specs = _filter_slot_specs(slots_filter)

    print("=== WAVE 14 K1 INDEX GIVEBACK DRY-RUN ===", flush=True)
    print(f"[AUTH] K1={k1_info['username']} (iid={K1_IID})", flush=True)
    print(
        f"[FLEET] total_strategies={manifest_19['total_strategies']} across {manifest_19['total_symbols']} Index symbols | "
        f"sl_mult={EXPECTED_SL_MULTIPLIER} max_lot={EXPECTED_MAX_LOT} | counts={manifest_19['per_symbol_counts']}",
        flush=True,
    )
    print(
        f"[VARIANTS] {len(GIVEBACK_VARIANTS)}: "
        + ", ".join(f"{vid}(t={tr:.1f},lk={lk:.2f})" for vid, tr, lk in GIVEBACK_VARIANTS),
        flush=True,
    )
    print(f"[ENGINE] tick_giveback_engine.py sha256={eng_sha256[:16]}... bytes={len(eng_src.encode('utf-8')):,}", flush=True)
    print(f"[SCHEMA] columns={len(PARQUET_COLUMNS)} (27 base + {len(ENTRY_FEATURE_NAMES)} float32 features) | compression={PARQUET_COMPRESSION}", flush=True)
    print(f"[IMPORTS OK] {len(loaded_mods)} modules verified", flush=True)

    bundles: List[Dict[str, Any]] = []
    seen_syms: List[str] = []
    total_slot_strats = 0
    for sp in specs:
        b = build_slot_bundle(sp, manifest_19, sources_by_sid, eng_src, eng_sha256, stage_root=stage_root)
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
    print(f"[SHA256 OK] 19/19 strategies + tick_giveback_engine verified inside all {len(bundles)} staged kernels", flush=True)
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


def push_wave14(*, slots_filter: str = "") -> List[Dict[str, Any]]:
    # Strictly enforce immutable v5.3 lock on --push; NO code-sync upload needed!
    _check_v53_immutable(required=True)
    _assert_k1_only_auth()
    _verify_runtime_imports()
    manifest_19, sources_by_sid, eng_src, eng_sha256 = load_v53_19idx_and_engine()
    specs = _filter_slot_specs(slots_filter)

    bundles = [build_slot_bundle(sp, manifest_19, sources_by_sid, eng_src, eng_sha256) for sp in specs]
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
    print(f"[WAVE 14 PUSHED] {len(bundles)}/{len(SLOT_DEFINITIONS)} K1 slots -> {mp}", flush=True)
    return bundles


def status_wave14(*, slots_filter: str = "") -> List[Dict[str, Any]]:
    _assert_k1_only_auth()
    items = _load_dispatch_manifest(slots_filter=slots_filter)
    rows: List[Dict[str, Any]] = []
    print("\n=== K1 WAVE 14 INDEX GIVEBACK STATUS ===", flush=True)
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


def verify_base_parity_vs_wave12(
    merged_parquet_path: Path,
    *,
    w12_parquet_path: Optional[Path] = None,
    expected_sids: Optional[set[str]] = None,
    max_r_tol: float = 1e-4,
) -> Dict[str, Any]:
    """
    Compares `GB_00_NONE_BASE` rows in `merged_parquet_path` against Wave 12
    `IDX_SL_050_CAP2` rows across all 19 Index strategies (`1x` and `stress13x`).
    Asserts `dn == 0` and `max_abs_diff(realized_r) < 1e-4`.
    """
    ref_pq = w12_parquet_path if w12_parquet_path is not None else W12_PARQUET_PATH
    if not ref_pq.is_file():
        raise FileNotFoundError(f"Missing Wave 12 reference parquet: {ref_pq}")

    key_cols = ["strategy_id", "era", "entry_time_ms", "exit_time_ms", "direction"]
    cmp_cols = ["pass_type", "symbol", *key_cols, "pips", "sl_pips", "tp_pips", "lot_1x", "realized_r"]

    cur_df = pq.read_table(
        merged_parquet_path,
        columns=cmp_cols + ["arch_id"],
        filters=[("arch_id", "=", BASE_VARIANT_ID)],
    ).to_pandas()
    ref_df = pq.read_table(
        ref_pq,
        columns=cmp_cols + ["arch_id"],
        filters=[("arch_id", "=", W12_BASE_ANCHOR_ID)],
    ).to_pandas()

    ref_sids = set(ref_df["strategy_id"].astype(str).unique())
    cur_sids = set(cur_df["strategy_id"].astype(str).unique())
    if expected_sids is not None and ref_sids != expected_sids:
        raise AssertionError(f"Wave 12 strategy set mismatch: {sorted(ref_sids ^ expected_sids)}")
    if cur_sids != ref_sids:
        raise AssertionError(
            f"GB_00_NONE_BASE strategy set != Wave 12: missing={sorted(ref_sids - cur_sids)} extra={sorted(cur_sids - ref_sids)}"
        )

    report: Dict[str, Any] = {"status": "PASS", "anchor": W12_BASE_ANCHOR_ID, "max_r_tol": max_r_tol, "passes": {}}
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
                f"(worst={worst_sid}, cur={c_p.loc[worst_i, 'realized_r']}, ref={r_p.loc[worst_i, 'realized_r']})"
            )
        per_strat_stats: List[Dict[str, Any]] = []
        for sid in sorted(ref_sids):
            sm = (c_p["strategy_id"] == sid).to_numpy()
            per_strat_stats.append({
                "strategy_id": sid,
                "n": int(np.sum(sm)),
                "dn": 0,
                "max_abs_realized_r_diff": round(float(np.max(r_diff[sm])), 8) if bool(np.any(sm)) else 0.0,
                "max_abs_lot_1x_diff": round(float(np.max(lot_diff[sm])), 6) if bool(np.any(sm)) else 0.0,
            })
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
    w12_parquet_path: Optional[Path] = None,
) -> Dict[str, Any]:
    hdir = harvest_dir if harvest_dir is not None else HARVEST_DIR
    odir = out_dir if out_dir is not None else OUT_DIR
    odir.mkdir(parents=True, exist_ok=True)
    manifest_19, _, _, eng_sha256 = load_v53_19idx_and_engine()
    expected_sids = {str(s["strategy_id"]) for s in manifest_19["strategies"]}

    slot_summaries: List[Dict[str, Any]] = []
    all_spans: List[Dict[str, Any]] = []
    seen_symbols: set[str] = set()
    seen_strategies: Dict[str, Dict[str, Any]] = {}
    seen_strat_var_counts: Dict[str, Dict[str, Dict[str, int]]] = {}
    merged_nonfinite_counts: Counter[str] = Counter()
    merged_trail_be_counts: Counter[str] = Counter()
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

        pq_cands = sorted(sdir.rglob(f"s54_idx_gb_{slot_id}_trades.parquet"))
        if not pq_cands:
            raise FileNotFoundError(f"Missing s54_idx_gb_{slot_id}_trades.parquet under {sdir}")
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
        for vid, cnt in (sum_data.get("trail_be_exit_counts") or {}).items():
            merged_trail_be_counts[str(vid)] += int(cnt)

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
            "trail_be_exit_counts": dict(sum_data.get("trail_be_exit_counts") or {}),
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
                        if str(vid) not in GIVEBACK_VARIANT_IDS:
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

    expected_sev = {(s, e, v) for s in INDICES_6_SYMBOLS for e in CANON_ERAS for v in GIVEBACK_VARIANT_IDS}
    if sym_era_var_seen != expected_sev:
        raise AssertionError(
            f"(symbol, era, variant) coverage mismatch: missing={sorted(expected_sev - sym_era_var_seen)}"
        )

    expected_svp = {(sid, v, p) for sid in expected_sids for v in GIVEBACK_VARIANT_IDS for p in PASS_TYPES}
    missing_svp = sorted(expected_svp - strat_var_pass_seen)
    for sid, v, p in missing_svp:
        reported_cnt = int(((seen_strat_var_counts.get(sid) or {}).get(v) or {}).get(p, 0))
        if reported_cnt != 0:
            raise AssertionError(f"Summary vs parquet mismatch for missing cell {(sid, v, p)}: summary={reported_cnt}")

    parity_report = verify_base_parity_vs_wave12(
        merged_pq_dst,
        w12_parquet_path=w12_parquet_path,
        expected_sids=expected_sids,
    )

    all_spans.sort(key=lambda r: (str(r.get("symbol", "")), str(r.get("era", ""))))
    manifest_out = {
        "schema": "trd_v54_19idx_10yr_giveback_variants",
        "status": "PASS",
        "fail": "",
        "slots_harvested": [s["slot"] for s in slot_summaries],
        "expected_slots": list(SLOT_ORDER),
        "symbol_count": len(seen_symbols),
        "symbols": sorted(seen_symbols),
        "strategy_count": len(seen_strategies),
        "eval_sl_multiplier": EXPECTED_SL_MULTIPLIER,
        "eval_max_lot": EXPECTED_MAX_LOT,
        "risk_unit_basis": EXPECTED_RISK_BASIS,
        "giveback_engine_sha256": eng_sha256,
        "giveback_variants": [
            {"variant_id": vid, "trigger_r": float(tr), "lock_net_r": float(lk)}
            for vid, tr, lk in GIVEBACK_VARIANTS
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
        "merged_trail_be_exit_counts": {vid: int(merged_trail_be_counts.get(vid, 0)) for vid in GIVEBACK_VARIANT_IDS},
        "sym_era_variant_cells": len(sym_era_var_seen),
        "strat_variant_pass_cells_present": len(strat_var_pass_seen),
        "strat_variant_pass_cells_expected": len(expected_svp),
        "missing_zero_trade_cells": [list(x) for x in missing_svp],
        "nonfinite_feature_counts": {fn: int(merged_nonfinite_counts.get(fn, 0)) for fn in ENTRY_FEATURE_NAMES},
        "wave12_base_parity": parity_report,
        "slots": slot_summaries,
        "symbol_era_spans": all_spans,
        "per_strategy_counts": [
            {"strategy_id": sid, **sstats}
            for sid, sstats in sorted(seen_strategies.items())
        ],
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    _assert_no_excluded_tokens(json.dumps(manifest_out), MERGED_MANIFEST_PATH.name)
    _assert_zero_forbidden_keys(manifest_out, MERGED_MANIFEST_PATH.name)
    _atomic_write_json(odir / MERGED_MANIFEST_PATH.name, manifest_out, check_zero_currency=True)
    return manifest_out


def harvest_wave14(*, slots_filter: str = "") -> Dict[str, Any]:
    _check_v53_immutable(required=True)
    _assert_k1_only_auth()
    statuses = status_wave14(slots_filter=slots_filter)
    HARVEST_DIR.mkdir(parents=True, exist_ok=True)

    incomplete = [s["slot"] for s in statuses if "COMPLETE" not in str(s.get("status", "")).upper()]
    if incomplete:
        raise RuntimeError(f"Cannot harvest incomplete Wave 14 K1 slots: {incomplete}")
    failed = [(s["slot"], s.get("failure_message")) for s in statuses if str(s.get("failure_message") or "") != ""]
    if failed:
        raise RuntimeError(f"Cannot harvest failed Wave 14 K1 slots: {failed}")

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
    p1x = manifest["wave12_base_parity"]["passes"]["1x"]
    pst = manifest["wave12_base_parity"]["passes"]["stress13x"]
    print(
        f"[HARVEST MERGED OK] slots=4/4 | strats={manifest['strategy_count']}/19 | "
        f"symbols={manifest['symbol_count']}/6 | cells={manifest['sym_era_variant_cells']}/84 | "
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
        description="Wave 14 K1 4-Slot Tick-Exact 19-Index-Strategy Giveback Variant Dispatcher."
    )
    parser.add_argument("--self-test", action="store_true", help="Run rendered kernel helper tests + GER40_week_099 + W12 replay.")
    parser.add_argument("--dry-run", action="store_true", help="Stage 4 slot folders, verify K1 auth, SHA256-embedded sources, and metadata.")
    parser.add_argument("--push", action="store_true", help="Enforce v5.3 lock and push all 4 concurrent K1 kernels.")
    parser.add_argument("--status", action="store_true", help="Check live Kaggle K1 kernel statuses.")
    parser.add_argument("--harvest", action="store_true", help="Download all 4 outputs, merge zstd parquet, and verify Wave 12 parity.")
    parser.add_argument("--slots", default="", help="Optional comma-separated subset of slot IDs.")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.self_test:
        self_test_wave14()
        return 0
    if args.dry_run:
        dry_run_wave14(slots_filter=args.slots)
        return 0
    if args.push:
        push_wave14(slots_filter=args.slots)
        return 0
    if args.harvest:
        harvest_wave14(slots_filter=args.slots)
        return 0
    status_wave14(slots_filter=args.slots)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
