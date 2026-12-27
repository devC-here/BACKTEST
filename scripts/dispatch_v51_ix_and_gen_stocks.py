#!/usr/bin/env python3
"""
v5.1 Index Focus (Wave 6/7 + Micro12 + Cross-Universal + Robust Comp) & Generalized Stocks
Unified K1..K6 Wave Dispatcher & Harvester (`scripts/dispatch_v51_ix_and_gen_stocks.py`)
==========================================================================================
Orchestrates two concurrent Kaggle waves across `K2, K3, K4, K5, K6, K1` (`26` CPU slots
with strict `K1 <= 1` total active session enforcement):

Wave 1 (`21` kernels — 1 parallel CPU burst across `2,3,4,5,6,1`):
  - `4` kernels: `SPXUSD, UKXGBP, FRXEUR, HKXHKD` x `ix_wave6_inst_26_32`
      (`ta_edge_sop.four_frontiers.index_specialist_miner`)
  - `4` kernels: `SPXUSD, UKXGBP, FRXEUR, HKXHKD` x `ix_micro_12`
      (`ta_edge_sop.four_frontiers.index_micro_and_robust_miner`)
  - `4` kernels: `SPXUSD, UKXGBP, FRXEUR, HKXHKD` x `ix_cross_universal`
      (`index_micro_and_robust_miner`, attaches ALL 4 macro index datasets)
  - `4` kernels: `SPXUSD, UKXGBP, FRXEUR, HKXHKD` x `ix_robust_comp`
      (`index_micro_and_robust_miner`, packs `stage{1,3,4,6}_components` + existing `.py`)
  - `4` kernels: `sg_universal_1_5`, `sg_universal_6_10`, `sg_universal_classic`,
      `sg_universal_fri_flat` (`ta_edge_sop.four_frontiers.stock_generalized_miner`,
      attaches ALL 4 stock macro datasets + packs existing stock `.py`)
  - `1` kernel : `sg_audit_existing` (`stock_generalized_miner`, attaches ALL 4 stock
      macro datasets + packs existing stock `.py` -> outputs `stock_cross_transfer_audit.json`)

Wave 2 (`12` kernels):
  - `4` kernels: `SPXUSD, UKXGBP, FRXEUR, HKXHKD` x `ix_wave7_adaptive_33_38`
      (`ta_edge_sop.four_frontiers.index_specialist_miner`)
  - `4` kernels: `SPXUSD, UKXGBP, FRXEUR, HKXHKD` x `ix_robust_comp_v2`
      (`index_micro_and_robust_miner`, packs `stage{1,3,4,6}_components` + Wave 1 components)
  - `4` kernels: `sg_universal_2x` sharded `--target-symbols AAPL|MSFT|NVDA|TSLA`
      (`stock_generalized_miner`, attaches ALL 4 stock macro datasets + packs Wave 1
      `*_sg_*_disc_components.json` + existing stock `.py`)

Guardrails:
  - `"is_private": true`, `"enable_internet": false`, `"enable_tpu": false`, exact
    title/slug parity (`<= 50` chars), `rglob` under `/kaggle/input`, no `PROTECTED_TOKENS`
    in filenames, permanent exclusion of `USDJPY`, `USATECHIDXUSD`, `NSXUSD`, strict
    `K1 <= 1` session limit, and clean zlib+base64 `PAYLOAD_FILES_B64` unpacking into
    `/tmp/payload/...`.
  - Enforces ZERO `$` characters and ZERO `usd`/`dollar` dictionary keys across all
    dispatcher manifests, staging metadata, and harvest summaries.
"""
from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import ast
import base64
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import py_compile
import sys
import threading
from typing import Any, Dict, List, Optional, Sequence, Tuple
import zlib

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.build_v51_portfolio_report import (  # noqa: E402
    _load_ts_cache,
    _pair_max_overlap_pct,
    normalize_strategy_record,
)
from scripts.sync_kaggle_code import PROTECTED_TOKENS  # noqa: E402
from ta_edge_sop.kaggle_accounts import (  # noqa: E402
    CODE_SYNC_SLUG,
    get_instance_info,
    run_kaggle_cli,
)
from ta_edge_sop.lib.kaggle_wave import sync_all_accounts  # noqa: E402
from ta_edge_sop.ta_core import CERTIFIED_TIERS, smoke_test_rendered_strategy  # noqa: E402

INDEX_4_SYMBOLS: Tuple[str, ...] = ("SPXUSD", "UKXGBP", "FRXEUR", "HKXHKD")
STOCK_4_SYMBOLS: Tuple[str, ...] = ("AAPL", "MSFT", "NVDA", "TSLA")
ALL_TARGET_SYMBOLS: Tuple[str, ...] = INDEX_4_SYMBOLS + STOCK_4_SYMBOLS
EXCLUDED_SYMBOLS: Tuple[str, ...] = ("USDJPY", "USATECHIDXUSD", "NSXUSD")

VALID_WAVES: Tuple[int, ...] = (1, 2)
DEFAULT_ACCOUNTS: Tuple[int, ...] = (2, 3, 4, 5, 6, 1)
VALID_ACCOUNTS: Tuple[int, ...] = (1, 2, 3, 4, 5, 6)
VALID_ACCELS: Tuple[str, ...] = ("cpu", "gpu")
ACCOUNT_CPU_CAPACITY: Dict[int, int] = {1: 1, 2: 5, 3: 5, 4: 5, 5: 5, 6: 5}
ACCOUNT_GPU_CAPACITY: Dict[int, int] = {1: 1, 2: 1, 3: 1, 4: 1, 5: 1, 6: 1}
MACRO_HUB_USER: str = "devchaudharyyy2"

V51_DIR: Path = ROOT_DIR / "v5.1"
V51_WAVE_REPORTS_DIR: Path = V51_DIR / "wave_reports"
V51_STRATEGIES_DIR: Path = V51_DIR / "strategies"
V51_REJECTED_OVERLAP_DIR: Path = V51_DIR / "rejected_overlap"
V51_MANIFEST_PATH: Path = V51_DIR / "FLEET_MANIFEST.json"

INDEX_FOCUS_ROOT: Path = ROOT_DIR / "scratch" / "v51_index_focus"
INDEX_FOCUS_STAGE_IDS: Tuple[int, ...] = (1, 3, 4, 6)

WORK_ROOT: Path = ROOT_DIR / "scratch" / "v51_ix_gen_stocks"
WAVE_COMPONENTS_DIRS: Dict[int, Path] = {
    1: WORK_ROOT / "wave1_components",
    2: WORK_ROOT / "wave2_components",
}
HARVEST_DL_DIR: Path = WORK_ROOT / "harvest"

INDEX_SPECIALIST_MOD: str = "ta_edge_sop.four_frontiers.index_specialist_miner"
INDEX_ROBUST_MOD: str = "ta_edge_sop.four_frontiers.index_micro_and_robust_miner"
STOCK_GEN_MOD: str = "ta_edge_sop.four_frontiers.stock_generalized_miner"

WAVE1_STOCK_MODES: Tuple[str, ...] = (
    "sg_universal_1_5",
    "sg_universal_6_10",
    "sg_universal_classic",
    "sg_universal_fri_flat",
)

KERNEL_TEMPLATE = '''#!/usr/bin/env python3
"""v5.1 Wave __WAVE__ (__MODE__ | __TARGET_LABEL__) Runner (K__IID__ __ACCEL__)"""
import base64
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import shutil
import subprocess
import sys
import zlib
from pathlib import Path

WAVE = __WAVE__
MODE = "__MODE__"
RUNNER_MODULE = "__RUNNER_MODULE__"
PAYLOAD_FILES_B64 = __PAYLOAD_FILES_B64__


def _locate_code_sync(k_in: Path) -> Path:
    for p in sorted(k_in.rglob("dukascopy_macro_miner.py")):
        if p.is_file() and p.parent.name == "four_frontiers" and p.parent.parent.name == "ta_edge_sop":
            return p.parent.parent.parent
    for p in sorted(k_in.rglob("ta_edge_sop")):
        if p.is_dir() and (p / "four_frontiers" / "dukascopy_macro_miner.py").is_file():
            return p.parent
    raise FileNotFoundError("Could not locate trd-10yr-code-sync under /kaggle/input")


def main() -> None:
    k_in = Path("/kaggle/input")
    code_src = _locate_code_sync(k_in)

    work_repo = Path("/tmp/repo")
    if work_repo.exists():
        shutil.rmtree(work_repo, ignore_errors=True)
    shutil.copytree(code_src, work_repo)

    payload_root = Path("/tmp/payload")
    (payload_root / "existing_strategies").mkdir(parents=True, exist_ok=True)
    (payload_root / "components").mkdir(parents=True, exist_ok=True)

    for target_fp, b64_txt in PAYLOAD_FILES_B64.items():
        if not str(target_fp).startswith("/tmp/payload/"):
            raise ValueError(f"Unsafe payload destination: {target_fp}")
        raw = zlib.decompress(base64.b64decode(b64_txt.encode("ascii")))
        out_fp = Path(target_fp)
        out_fp.parent.mkdir(parents=True, exist_ok=True)
        out_fp.write_bytes(raw)

    os.chdir(work_repo)
    sys.path.insert(0, str(work_repo))
    env = os.environ.copy()
    env["PYTHONPATH"] = str(work_repo)
    env["PYTHONUNBUFFERED"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["OMP_NUM_THREADS"] = "1"

    cmd = [
        sys.executable, "-u", "-m", RUNNER_MODULE,
        __CLI_ARGS__
    ]
    subprocess.run(cmd, check=True, env=env)


if __name__ == "__main__":
    main()
'''


# ---------------------------------------------------------------------------
# Zero-Dollar Sanitization & Safe Atomic File Helpers
# ---------------------------------------------------------------------------
def _is_forbidden_key(key: Any) -> bool:
    kl = str(key).strip().lower()
    return ("$" in kl) or ("usd" in kl) or ("dollar" in kl)


def sanitize_report_obj(obj: Any) -> Any:
    """Recursively strips `$`, normalizes floats, and rejects `usd`/`dollar`/`$` keys."""
    if isinstance(obj, Mapping):
        out: Dict[str, Any] = {}
        for k, v in obj.items():
            if _is_forbidden_key(k):
                raise AssertionError(f"Forbidden key containing dollar/usd in output: {k!r}")
            out[str(k)] = sanitize_report_obj(v)
        return out
    if isinstance(obj, (list, tuple)):
        return [sanitize_report_obj(v) for v in obj]
    if isinstance(obj, str):
        return obj.replace("$", "") if "$" in obj else obj
    if isinstance(obj, float):
        if math.isinf(obj):
            return 99.99 if obj > 0 else -99.99
        return round(obj, 6) if math.isfinite(obj) else 0.0
    if isinstance(obj, Path):
        return str(obj).replace("$", "")
    return obj


def _assert_zero_dollars_text(text: str, label: str = "output") -> None:
    if "$" in text:
        raise AssertionError(f"Forbidden '$' character detected in {label}")


def _atomic_write_text(path: Path, text: str, check_zero_dollar: bool = False) -> None:
    if check_zero_dollar:
        _assert_zero_dollars_text(text, str(path))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}.{threading.get_ident()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _atomic_write_json(path: Path, payload: Any, check_zero_dollar: bool = False) -> None:
    clean = sanitize_report_obj(payload) if check_zero_dollar else payload
    text = json.dumps(clean, indent=2)
    _atomic_write_text(path, text, check_zero_dollar=check_zero_dollar)


def _assert_no_excluded_symbols(text: str, context: str = "") -> None:
    low = text.lower()
    for ex in EXCLUDED_SYMBOLS:
        if ex.lower() in low:
            raise AssertionError(f"Excluded symbol {ex!r} detected in {context or 'payload'}")


def _assert_safe_filename(name: str) -> None:
    low = Path(name).name.lower()
    for tok in PROTECTED_TOKENS:
        if tok in low:
            raise AssertionError(f"Filename {name!r} contains protected token {tok!r}")


def _read_json_safe(path: Path, default: Any = None) -> Any:
    if not path.is_file():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


def _encode_bytes_b64(raw: bytes) -> str:
    return base64.b64encode(zlib.compress(raw, level=9)).decode("ascii")


# ---------------------------------------------------------------------------
# Wave Task Definitions, Filtering & Slot Allocation
# ---------------------------------------------------------------------------
def parse_wave(wave: int) -> int:
    w = int(wave)
    if w not in VALID_WAVES:
        raise ValueError(f"Unsupported wave={wave!r}; expected one of {VALID_WAVES}")
    return w


def parse_accounts(accounts_arg: str = "") -> List[int]:
    if not str(accounts_arg or "").strip():
        return list(DEFAULT_ACCOUNTS)
    out: List[int] = []
    for tok in str(accounts_arg).split(","):
        s = tok.strip().upper().lstrip("K")
        if not s:
            continue
        iid = int(s)
        if iid not in VALID_ACCOUNTS:
            raise ValueError(f"Unsupported account K{iid}; expected subset of K1..K6")
        if iid not in out:
            out.append(iid)
    if not out:
        raise ValueError("No valid accounts provided.")
    return out


def build_wave_task_catalog(wave: int) -> List[Dict[str, Any]]:
    """
    Returns ordered canonical kernel descriptors for Wave 1 (`21` kernels) or Wave 2 (`12` kernels).
    """
    w = parse_wave(wave)
    tasks: List[Dict[str, Any]] = []

    if w == 1:
        for mode, mod, ds_mode, comp_src in (
            ("ix_wave6_inst_26_32", INDEX_SPECIALIST_MOD, "single", None),
            ("ix_micro_12", INDEX_ROBUST_MOD, "single", None),
            ("ix_cross_universal", INDEX_ROBUST_MOD, "all_index_4", None),
            ("ix_robust_comp", INDEX_ROBUST_MOD, "single", "index_wave1"),
        ):
            for sym in INDEX_4_SYMBOLS:
                ds_syms = INDEX_4_SYMBOLS if ds_mode == "all_index_4" else (sym,)
                tasks.append({
                    "wave": 1,
                    "task_id": f"{mode}:{sym}",
                    "asset_scope": "index",
                    "symbol": sym,
                    "target_symbols": (sym,),
                    "mode": mode,
                    "runner_module": mod,
                    "dataset_symbols": ds_syms,
                    "component_source": comp_src,
                    "is_sharded_stock": False,
                    "is_audit": False,
                })
        for mode in WAVE1_STOCK_MODES:
            tasks.append({
                "wave": 1,
                "task_id": f"{mode}:ALL",
                "asset_scope": "stock",
                "symbol": "ALL",
                "target_symbols": STOCK_4_SYMBOLS,
                "mode": mode,
                "runner_module": STOCK_GEN_MOD,
                "dataset_symbols": STOCK_4_SYMBOLS,
                "component_source": None,
                "is_sharded_stock": False,
                "is_audit": False,
            })
        tasks.append({
            "wave": 1,
            "task_id": "sg_audit_existing:ALL",
            "asset_scope": "stock",
            "symbol": "ALL",
            "target_symbols": STOCK_4_SYMBOLS,
            "mode": "sg_audit_existing",
            "runner_module": STOCK_GEN_MOD,
            "dataset_symbols": STOCK_4_SYMBOLS,
            "component_source": None,
            "is_sharded_stock": False,
            "is_audit": True,
        })
        return tasks

    # Wave 2 (12 kernels)
    for mode, mod, comp_src in (
        ("ix_wave7_adaptive_33_38", INDEX_SPECIALIST_MOD, None),
        ("ix_robust_comp_v2", INDEX_ROBUST_MOD, "index_wave2"),
    ):
        for sym in INDEX_4_SYMBOLS:
            tasks.append({
                "wave": 2,
                "task_id": f"{mode}:{sym}",
                "asset_scope": "index",
                "symbol": sym,
                "target_symbols": (sym,),
                "mode": mode,
                "runner_module": mod,
                "dataset_symbols": (sym,),
                "component_source": comp_src,
                "is_sharded_stock": False,
                "is_audit": False,
            })
    for sym in STOCK_4_SYMBOLS:
        tasks.append({
            "wave": 2,
            "task_id": f"sg_universal_2x:{sym}",
            "asset_scope": "stock",
            "symbol": sym,
            "target_symbols": (sym,),
            "mode": "sg_universal_2x",
            "runner_module": STOCK_GEN_MOD,
            "dataset_symbols": STOCK_4_SYMBOLS,
            "component_source": "stock_wave2",
            "is_sharded_stock": True,
            "is_audit": False,
        })
    return tasks


def filter_wave_tasks(tasks: Sequence[Mapping[str, Any]], only_arg: str = "") -> List[Dict[str, Any]]:
    raw = str(only_arg or "").strip()
    if not raw:
        return [dict(t) for t in tasks]
    tokens = [tok.strip().lower() for tok in raw.split(",") if tok.strip()]
    for tok in tokens:
        for ex in EXCLUDED_SYMBOLS:
            if ex.lower() in tok:
                raise ValueError(f"Excluded symbol token {tok!r} is permanently prohibited.")

    selected: List[Dict[str, Any]] = []
    for t in tasks:
        tid = str(t["task_id"]).lower()
        mode = str(t["mode"]).lower()
        sym = str(t["symbol"]).lower()
        scope = str(t["asset_scope"]).lower()
        mod_tail = str(t["runner_module"]).rsplit(".", 1)[-1].lower()
        match = any(
            tok in (tid, mode, sym, scope, mod_tail)
            or (sym != "all" and tok == f"{mode}_{sym}")
            for tok in tokens
        )
        if match:
            selected.append(dict(t))
    if not selected:
        raise ValueError(f"No wave tasks matched --only={only_arg!r}")
    return selected


def build_wave_plan(
    wave: int,
    *,
    only: str = "",
    accounts: Sequence[int] = DEFAULT_ACCOUNTS,
    allow_gpu: bool = True,
) -> List[Dict[str, Any]]:
    """
    Assigns Wave 1 (`21` kernels) or Wave 2 (`12` kernels) across `accounts`
    (default `2,3,4,5,6,1` = `26` CPU slots), strictly keeping `K1 <= 1` total session.
    """
    w = parse_wave(wave)
    tasks = filter_wave_tasks(build_wave_task_catalog(w), only_arg=only)
    acct_list = [int(a) for a in accounts]
    if not acct_list:
        raise ValueError("accounts cannot be empty")
    for a in acct_list:
        if a not in VALID_ACCOUNTS:
            raise ValueError(f"Invalid account K{a}; expected K1..K6")

    cpu_used: Dict[int, int] = {a: 0 for a in acct_list}
    gpu_used: Dict[int, int] = {a: 0 for a in acct_list}
    planned: List[Dict[str, Any]] = []

    for task in tasks:
        # Strict K1 <= 1 enforcement across both CPU and GPU
        cpu_avail = [
            a for a in acct_list
            if cpu_used[a] < ACCOUNT_CPU_CAPACITY[a]
            and not (a == 1 and (cpu_used[1] + gpu_used[1]) >= 1)
        ]
        if cpu_avail:
            best_iid = min(
                cpu_avail,
                key=lambda a: (cpu_used[a] / ACCOUNT_CPU_CAPACITY[a], acct_list.index(a)),
            )
            cpu_used[best_iid] += 1
            chosen_accel = "cpu"
        elif allow_gpu:
            gpu_avail = [
                a for a in acct_list
                if gpu_used[a] < ACCOUNT_GPU_CAPACITY[a]
                and not (a == 1 and (cpu_used[1] + gpu_used[1]) >= 1)
            ]
            if not gpu_avail:
                gpu_avail = [
                    a for a in acct_list
                    if gpu_used[a] < ACCOUNT_GPU_CAPACITY[a] and a != 1
                ]
            if not gpu_avail:
                gpu_avail = [
                    a for a in acct_list
                    if gpu_used[a] < ACCOUNT_GPU_CAPACITY[a]
                    and not (a == 1 and (cpu_used[1] + gpu_used[1]) >= 1)
                ]
            if gpu_avail:
                best_iid = min(
                    gpu_avail,
                    key=lambda a: (
                        cpu_used[a] + gpu_used[a],
                        gpu_used[a] / ACCOUNT_GPU_CAPACITY[a],
                        acct_list.index(a),
                    ),
                )
                gpu_used[best_iid] += 1
                chosen_accel = "gpu"
            else:
                non_k1 = [a for a in acct_list if a != 1] or acct_list
                best_iid = min(
                    non_k1,
                    key=lambda a: (cpu_used[a] / ACCOUNT_CPU_CAPACITY[a], acct_list.index(a)),
                )
                cpu_used[best_iid] += 1
                chosen_accel = "cpu"
        else:
            non_k1 = [a for a in acct_list if a != 1] or acct_list
            best_iid = min(
                non_k1,
                key=lambda a: (cpu_used[a] / ACCOUNT_CPU_CAPACITY[a], acct_list.index(a)),
            )
            cpu_used[best_iid] += 1
            chosen_accel = "cpu"

        planned.append({
            **task,
            "iid": best_iid,
            "accel": chosen_accel,
        })

    return planned


# ---------------------------------------------------------------------------
# Payload Packaging (Existing Strategies & Upstream Discovery Components)
# ---------------------------------------------------------------------------
def collect_existing_strategies_payload(
    target_symbols: Sequence[str],
    strategies_dir: Path = V51_STRATEGIES_DIR,
) -> Tuple[Dict[str, str], List[str]]:
    """Packages certified `.py` strategies for `target_symbols` into `/tmp/payload/existing_strategies/<SYM>/`."""
    payload: Dict[str, str] = {}
    names: List[str] = []
    for sym in target_symbols:
        sym_u = str(sym).strip().upper()
        if sym_u in EXCLUDED_SYMBOLS:
            raise AssertionError(f"Forbidden symbol in strategy payload: {sym_u}")
        sym_dir = strategies_dir / sym_u
        if not sym_dir.is_dir():
            continue
        for py_p in sorted(sym_dir.glob("*.py")):
            if not py_p.is_file() or py_p.name == "__init__.py":
                continue
            _assert_safe_filename(py_p.name)
            raw = py_p.read_bytes()
            _assert_no_excluded_symbols(raw.decode("utf-8", errors="ignore"), str(py_p))
            payload[f"/tmp/payload/existing_strategies/{sym_u}/{py_p.name}"] = _encode_bytes_b64(raw)
            names.append(f"{sym_u}/{py_p.name}")
    return payload, names


def collect_components_payload(
    *,
    component_source: Optional[str],
    symbol: str,
    index_focus_root: Path = INDEX_FOCUS_ROOT,
    wave1_components_dir: Path = WAVE_COMPONENTS_DIRS[1],
) -> Tuple[Dict[str, str], List[str]]:
    """
    Packages upstream `*_disc_components.json` files into `/tmp/payload/components/<tag>/<file>`:
      - `index_wave1`: `scratch/v51_index_focus/stage{1,3,4,6}_components/<sym>_*.json`
      - `index_wave2`: above + `scratch/v51_ix_gen_stocks/wave1_components/<sym>_*.json`
      - `stock_wave2`: `scratch/v51_ix_gen_stocks/wave1_components/*_sg_*_disc_components.json`
    """
    if not component_source:
        return {}, []

    payload: Dict[str, str] = {}
    names: List[str] = []
    seen_real: set[Path] = set()
    used_dsts: set[str] = set()

    def _add_comp(fp: Path, tag: str) -> None:
        rp = fp.resolve()
        if not fp.is_file() or rp in seen_real:
            return
        fname_l = fp.name.lower()
        if "ix_super_comp" in fname_l or "ix_robust_comp" in fname_l:
            return
        _assert_safe_filename(fp.name)
        raw = fp.read_bytes()
        _assert_no_excluded_symbols(raw.decode("utf-8", errors="ignore"), str(fp))
        seen_real.add(rp)
        rel = f"{tag}/{fp.name}"
        while rel in used_dsts:
            rel = f"{tag}_{len(used_dsts)}/{fp.name}"
        used_dsts.add(rel)
        payload[f"/tmp/payload/components/{rel}"] = _encode_bytes_b64(raw)
        names.append(rel)

    if component_source in ("index_wave1", "index_wave2"):
        sym_l = str(symbol).strip().lower()
        for st in INDEX_FOCUS_STAGE_IDS:
            sdir = index_focus_root / f"stage{st}_components"
            if sdir.is_dir():
                for fp in sorted(sdir.glob(f"{sym_l}_*_disc_components.json")):
                    _add_comp(fp, f"s{st}")
        if component_source == "index_wave2" and wave1_components_dir.is_dir():
            for fp in sorted(wave1_components_dir.glob(f"{sym_l}_*_disc_components.json")):
                _add_comp(fp, "w1")
    elif component_source == "stock_wave2":
        if wave1_components_dir.is_dir():
            for fp in sorted(wave1_components_dir.glob("*_sg_*_disc_components.json")):
                _add_comp(fp, "w1_sg")

    return payload, names


# ---------------------------------------------------------------------------
# Kernel Bundle Builder & Validator
# ---------------------------------------------------------------------------
def _kernel_slug_and_title(username: str, task: Mapping[str, Any]) -> Tuple[str, str]:
    mode = str(task["mode"]).strip().lower()
    sym = str(task["symbol"]).strip().upper()
    mode_slug = mode.replace("_", "-")
    mode_title = mode.replace("_", " ").upper()

    if sym == "ALL":
        slug_tail = f"trd-v51-{mode_slug}"
        title = f"TRD V51 {mode_title}"
    else:
        slug_tail = f"trd-v51-{mode_slug}-{sym.lower()}"
        title = f"TRD V51 {mode_title} {sym}"

    slug = f"{username}/{slug_tail}"
    return slug, title


def _manifest_path_for_wave(wave: int, work_root: Path = WORK_ROOT) -> Path:
    return work_root / f"dispatch_wave{parse_wave(wave)}_manifest.json"


def _summary_path_for_wave(wave: int, reports_dir: Path = V51_WAVE_REPORTS_DIR) -> Path:
    return reports_dir / f"v51_ix_gen_stocks_wave{parse_wave(wave)}_summary.json"


def _resolve_n_finalists(task: Mapping[str, Any], n_finalists: Optional[int]) -> int:
    if n_finalists is not None:
        return int(n_finalists)
    mode = str(task["mode"]).lower()
    if mode in ("ix_robust_comp", "ix_robust_comp_v2"):
        return 24
    if task["asset_scope"] == "stock":
        return 8
    return 12


def build_kernel_bundle(
    task: Mapping[str, Any],
    *,
    workers: int = 4,
    max_overlap: float = 0.35,
    n_finalists: Optional[int] = None,
    work_root: Path = WORK_ROOT,
    strategies_dir: Path = V51_STRATEGIES_DIR,
    index_focus_root: Path = INDEX_FOCUS_ROOT,
    wave1_components_dir: Path = WAVE_COMPONENTS_DIRS[1],
) -> Dict[str, Any]:
    w = parse_wave(int(task["wave"]))
    iid_i = int(task["iid"])
    if iid_i not in VALID_ACCOUNTS:
        raise ValueError(f"Invalid account iid={iid_i}; expected K1..K6")

    sym_u = str(task["symbol"]).strip().upper()
    target_syms = tuple(str(s).strip().upper() for s in task["target_symbols"])
    ds_syms = tuple(str(s).strip().upper() for s in task["dataset_symbols"])
    for check_sym in target_syms + ds_syms:
        if check_sym in EXCLUDED_SYMBOLS or check_sym not in ALL_TARGET_SYMBOLS:
            raise ValueError(f"Invalid or excluded symbol: {check_sym!r}")

    mode_l = str(task["mode"]).strip().lower()
    accel_l = str(task["accel"]).strip().lower()
    if accel_l not in VALID_ACCELS:
        raise ValueError(f"Invalid accel {accel_l!r}; expected {VALID_ACCELS}")

    info = get_instance_info(iid_i)
    user = str(info["username"]).strip()
    slug, title = _kernel_slug_and_title(user, task)

    payload_b64, packaged_strats = collect_existing_strategies_payload(
        target_syms if task["asset_scope"] == "index" else STOCK_4_SYMBOLS,
        strategies_dir=strategies_dir,
    )
    comp_payload, packaged_comps = collect_components_payload(
        component_source=task.get("component_source"),
        symbol=sym_u,
        index_focus_root=index_focus_root,
        wave1_components_dir=wave1_components_dir,
    )
    payload_b64.update(comp_payload)

    sym_tag = sym_u.lower() if sym_u != "ALL" else "all"
    kdir = work_root / f"w{w}_{mode_l}_{sym_tag}_k{iid_i}_{accel_l}"
    kdir.mkdir(parents=True, exist_ok=True)
    py_name = f"v51_w{w}_{mode_l}_{sym_tag}.py"
    _assert_safe_filename(py_name)

    eff_n_fin = _resolve_n_finalists(task, n_finalists)
    if task["asset_scope"] == "index":
        cli_args = [
            "--symbol", sym_u,
            "--mode", mode_l,
            "--input-root", "/kaggle/input",
            "--out-dir", "/kaggle/working",
            "--strat-dir", "/tmp/payload/existing_strategies",
            "--workers", str(int(workers)),
            "--max-overlap", f"{float(max_overlap):.4f}",
            "--n-finalists", str(eff_n_fin),
        ]
        if task.get("component_source"):
            cli_args.extend(["--comp-dirs", "/tmp/payload/components"])
    else:
        cli_args = [
            "--mode", mode_l,
            "--input-root", "/kaggle/input",
            "--out-dir", "/kaggle/working",
            "--strat-dir", "/tmp/payload/existing_strategies",
            "--workers", str(int(workers)),
        ]
        if not task.get("is_audit"):
            cli_args.extend([
                "--target-symbols", ",".join(target_syms),
                "--max-overlap", f"{float(max_overlap):.4f}",
                "--n-finalists", str(eff_n_fin),
            ])
            if task.get("component_source"):
                cli_args.extend(["--comp-dirs", "/tmp/payload/components"])

    cli_args_literal = ",\n        ".join(repr(a) for a in cli_args)
    code = (
        KERNEL_TEMPLATE
        .replace("__WAVE__", str(w))
        .replace("__MODE__", mode_l)
        .replace("__TARGET_LABEL__", sym_u)
        .replace("__IID__", str(iid_i))
        .replace("__ACCEL__", accel_l.upper())
        .replace("__RUNNER_MODULE__", str(task["runner_module"]))
        .replace("__PAYLOAD_FILES_B64__", repr(payload_b64))
        .replace("__CLI_ARGS__", cli_args_literal)
    )

    ast.parse(code)
    py_file = kdir / py_name
    _atomic_write_text(py_file, code)
    py_compile.compile(str(py_file), doraise=True)

    dataset_sources = [
        f"{MACRO_HUB_USER}/trd-10yr-macro-{s.lower()}"
        for s in ds_syms
    ] + [f"{user}/{CODE_SYNC_SLUG}"]
    for ds in dataset_sources:
        _assert_no_excluded_symbols(ds, "dataset_sources")

    meta: Dict[str, Any] = {
        "id": slug,
        "title": title,
        "code_file": py_name,
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": accel_l == "gpu",
        "enable_tpu": False,
        "enable_internet": False,
        "dataset_sources": dataset_sources,
        "competition_sources": [],
        "kernel_sources": [],
    }
    if accel_l == "gpu":
        meta["machine_shape"] = "NvidiaTeslaT4"

    _atomic_write_json(kdir / "kernel-metadata.json", meta)
    bundle: Dict[str, Any] = {
        "wave": w,
        "task_id": str(task["task_id"]),
        "iid": iid_i,
        "username": user,
        "asset_scope": str(task["asset_scope"]),
        "symbol": sym_u,
        "target_symbols": list(target_syms),
        "dataset_symbols": list(ds_syms),
        "mode": mode_l,
        "runner_module": str(task["runner_module"]),
        "accel": accel_l,
        "workers": int(workers),
        "max_overlap": float(max_overlap),
        "n_finalists": int(eff_n_fin),
        "is_sharded_stock": bool(task.get("is_sharded_stock", False)),
        "is_audit": bool(task.get("is_audit", False)),
        "slug": slug,
        "title": title,
        "kdir": str(kdir),
        "py_file": str(py_file),
        "packaged_strategies": packaged_strats,
        "packaged_components": packaged_comps,
        "meta": meta,
    }
    validate_kernel_bundle(bundle)
    return bundle


def validate_kernel_bundle(bundle: Mapping[str, Any]) -> None:
    meta = dict(bundle["meta"])
    py_path = Path(bundle["py_file"])
    _assert_safe_filename(py_path.name)
    code = py_path.read_text(encoding="utf-8")
    ast.parse(code)
    py_compile.compile(str(py_path), doraise=True)

    assert meta["is_private"] is True, "is_private must be True"
    assert meta["enable_internet"] is False, "enable_internet must be False"
    assert meta["enable_tpu"] is False, "enable_tpu must be False"
    assert "rglob(" in code, "Kernel script must use rglob on /kaggle/input"
    assert "/tmp/payload/" in code, "Kernel script must unpack payload into /tmp/payload/"
    assert str(bundle["runner_module"]) in code
    assert "v5.0" not in code, "v5.1 kernel must never reference v5.0"

    full_blob = json.dumps(meta) + "\n" + code
    _assert_no_excluded_symbols(full_blob, f"bundle {bundle.get('slug', '')}")

    accel = str(bundle["accel"]).lower()
    if accel == "gpu":
        assert meta["enable_gpu"] is True
        assert meta.get("machine_shape") == "NvidiaTeslaT4"
    else:
        assert meta["enable_gpu"] is False
        assert "machine_shape" not in meta

    expected_slug = str(meta["id"]).split("/", 1)[1]
    expected_from_title = "-".join(str(meta["title"]).lower().split())
    assert expected_slug == expected_from_title, f"Title/slug mismatch: {expected_slug} vs {expected_from_title}"
    assert len(expected_slug) <= 50, f"Kernel slug exceeds 50 chars: {expected_slug}"

    ds_list = list(meta.get("dataset_sources") or [])
    if str(bundle["mode"]) == "ix_cross_universal":
        for sym in INDEX_4_SYMBOLS:
            assert f"{MACRO_HUB_USER}/trd-10yr-macro-{sym.lower()}" in ds_list
    elif str(bundle["asset_scope"]) == "stock":
        for sym in STOCK_4_SYMBOLS:
            assert f"{MACRO_HUB_USER}/trd-10yr-macro-{sym.lower()}" in ds_list


def _write_staging_metadata(
    wave: int,
    bundles: Sequence[Mapping[str, Any]],
    work_root: Path = WORK_ROOT,
) -> Path:
    meta_path = work_root / f"wave{wave}_staging_metadata.json"
    rows = [
        {
            "wave": int(b["wave"]),
            "task_id": str(b["task_id"]),
            "iid": int(b["iid"]),
            "account_label": f"K{int(b['iid'])}",
            "asset_scope": str(b["asset_scope"]),
            "symbol": str(b["symbol"]),
            "target_symbols": list(b["target_symbols"]),
            "mode": str(b["mode"]),
            "runner_module": str(b["runner_module"]),
            "accel": str(b["accel"]),
            "workers": int(b["workers"]),
            "max_overlap": float(b["max_overlap"]),
            "slug": str(b["slug"]),
            "kdir": str(b["kdir"]).replace("\\", "/"),
            "py_file": str(b["py_file"]).replace("\\", "/"),
            "packaged_strategies_count": len(b.get("packaged_strategies") or []),
            "packaged_components_count": len(b.get("packaged_components") or []),
        }
        for b in bundles
    ]
    payload = {
        "pipeline": "V51_IX_AND_GEN_STOCKS",
        "wave": int(wave),
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "kernel_count": len(rows),
        "cpu_slots": sum(1 for r in rows if r["accel"] == "cpu"),
        "gpu_slots": sum(1 for r in rows if r["accel"] == "gpu"),
        "kernels": rows,
    }
    _atomic_write_json(meta_path, payload, check_zero_dollar=True)
    return meta_path


# ---------------------------------------------------------------------------
# Dry-Run, Concurrent Push & Status
# ---------------------------------------------------------------------------
def dry_run_wave(
    wave: int,
    targets: Sequence[Mapping[str, Any]],
    *,
    workers: int = 4,
    max_overlap: float = 0.35,
    n_finalists: Optional[int] = None,
    work_root: Path = WORK_ROOT,
    strategies_dir: Path = V51_STRATEGIES_DIR,
    index_focus_root: Path = INDEX_FOCUS_ROOT,
    wave1_components_dir: Path = WAVE_COMPONENTS_DIRS[1],
) -> List[Dict[str, Any]]:
    bundles: List[Dict[str, Any]] = []
    for t in targets:
        b = build_kernel_bundle(
            t,
            workers=workers,
            max_overlap=max_overlap,
            n_finalists=n_finalists,
            work_root=work_root,
            strategies_dir=strategies_dir,
            index_focus_root=index_focus_root,
            wave1_components_dir=wave1_components_dir,
        )
        bundles.append(b)
        print(
            f"[DRY-RUN W{wave} K{b['iid']} {b['accel'].upper():<3} {b['symbol']:<7} {b['mode']:<23}] "
            f"slug={b['slug']} comps={len(b['packaged_components'])} strats={len(b['packaged_strategies'])}",
            flush=True,
        )
    _write_staging_metadata(wave, bundles, work_root=work_root)
    return bundles


def push_wave(
    wave: int,
    targets: Sequence[Mapping[str, Any]],
    *,
    skip_sync: bool = False,
    workers: int = 4,
    max_overlap: float = 0.35,
    n_finalists: Optional[int] = None,
    work_root: Path = WORK_ROOT,
    manifest_path: Optional[Path] = None,
    strategies_dir: Path = V51_STRATEGIES_DIR,
    index_focus_root: Path = INDEX_FOCUS_ROOT,
    wave1_components_dir: Path = WAVE_COMPONENTS_DIRS[1],
) -> List[Dict[str, Any]]:
    w = parse_wave(wave)
    eff_manifest = manifest_path if manifest_path is not None else _manifest_path_for_wave(w, work_root=work_root)
    if not skip_sync:
        insts = sorted({int(t["iid"]) for t in targets})
        rc = sync_all_accounts(insts)
        if rc != 0:
            raise RuntimeError(f"Code sync failed with exit code {rc}")

    by_iid: Dict[int, List[Mapping[str, Any]]] = {}
    for t in targets:
        by_iid.setdefault(int(t["iid"]), []).append(t)

    built_bundles: List[Dict[str, Any]] = []
    built_lock = threading.Lock()

    def _push_one(t: Mapping[str, Any]) -> Dict[str, Any]:
        iid = int(t["iid"])
        b = build_kernel_bundle(
            t,
            workers=workers,
            max_overlap=max_overlap,
            n_finalists=n_finalists,
            work_root=work_root,
            strategies_dir=strategies_dir,
            index_focus_root=index_focus_root,
            wave1_components_dir=wave1_components_dir,
        )
        res = run_kaggle_cli(iid, ["kernels", "push", "-p", b["kdir"]], check=False, capture_output=True)
        out = ((res.stdout or "") + "\n" + (res.stderr or "")).strip()
        ok = (res.returncode == 0) and ("kernel push error" not in out.lower()) and ("error:" not in out.lower())
        used_accel = str(t["accel"])
        final_bundle = b
        if not ok and used_accel == "gpu":
            t_cpu = {**t, "accel": "cpu"}
            b_cpu = build_kernel_bundle(
                t_cpu,
                workers=workers,
                max_overlap=max_overlap,
                n_finalists=n_finalists,
                work_root=work_root,
                strategies_dir=strategies_dir,
                index_focus_root=index_focus_root,
                wave1_components_dir=wave1_components_dir,
            )
            res2 = run_kaggle_cli(iid, ["kernels", "push", "-p", b_cpu["kdir"]], check=False, capture_output=True)
            out2 = ((res2.stdout or "") + "\n" + (res2.stderr or "")).strip()
            ok = (res2.returncode == 0) and ("kernel push error" not in out2.lower()) and ("error:" not in out2.lower())
            used_accel, out = "cpu", out2
            final_bundle = b_cpu
        with built_lock:
            built_bundles.append(final_bundle)
        print(
            f"[PUSH W{w} K{iid} {used_accel.upper():<3} {t['symbol']:<7} {t['mode']:<23}] "
            f"ok={ok} | {out}",
            flush=True,
        )
        return {
            "wave": w,
            "task_id": str(t["task_id"]),
            "iid": iid,
            "asset_scope": str(t["asset_scope"]),
            "symbol": str(t["symbol"]),
            "target_symbols": list(t["target_symbols"]),
            "mode": str(t["mode"]),
            "runner_module": str(t["runner_module"]),
            "is_sharded_stock": bool(t.get("is_sharded_stock", False)),
            "is_audit": bool(t.get("is_audit", False)),
            "accel": used_accel,
            "slug": final_bundle["slug"],
            "ok": ok,
            "message": out.replace("$", ""),
        }

    def _push_account(acct_targets: List[Mapping[str, Any]]) -> List[Dict[str, Any]]:
        acct_targets_sorted = sorted(acct_targets, key=lambda x: 0 if x["accel"] == "gpu" else 1)
        return [_push_one(t) for t in acct_targets_sorted]

    dispatched: List[Dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, len(by_iid))) as pool:
        futs = [pool.submit(_push_account, by_iid[iid]) for iid in sorted(by_iid)]
        for fut in futs:
            dispatched.extend(fut.result())

    _write_staging_metadata(w, built_bundles, work_root=work_root)
    payload = {
        "pipeline": "V51_IX_AND_GEN_STOCKS",
        "wave": w,
        "updated_utc": datetime.now(timezone.utc).isoformat(),
        "kernel_count": len(dispatched),
        "dispatched": dispatched,
    }
    _atomic_write_json(eff_manifest, payload, check_zero_dollar=True)
    print(f"[WAVE {w} MANIFEST SAVED] {len(dispatched)} kernels -> {eff_manifest}", flush=True)
    return dispatched


def _load_manifest(manifest_path: Path) -> List[Dict[str, Any]]:
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing wave dispatch manifest: {manifest_path}")
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    return list(data.get("dispatched", []))


def status_wave(
    wave: int,
    *,
    only: str = "",
    work_root: Path = WORK_ROOT,
    manifest_path: Optional[Path] = None,
) -> Dict[str, str]:
    w = parse_wave(wave)
    eff_manifest = manifest_path if manifest_path is not None else _manifest_path_for_wave(w, work_root=work_root)
    items = filter_wave_tasks(_load_manifest(eff_manifest), only_arg=only)

    def _one(it: Mapping[str, Any]) -> Tuple[int, str, str, str, str, str]:
        iid = int(it["iid"])
        tid = str(it["task_id"])
        sym = str(it["symbol"]).upper()
        mode = str(it["mode"]).lower()
        accel = str(it.get("accel", "cpu"))
        slug = str(it["slug"])
        res = run_kaggle_cli(iid, ["kernels", "status", slug], check=False, capture_output=True)
        msg = (res.stdout or res.stderr or "").strip()
        return iid, tid, sym, mode, accel, msg

    states: Dict[str, str] = {}
    with ThreadPoolExecutor(max_workers=min(12, max(1, len(items)))) as pool:
        for iid, tid, sym, mode, accel, msg in pool.map(_one, items):
            states[tid] = msg
            print(f"[STATUS W{w} K{iid} {accel.upper():<3} {sym:<7} {mode:<23}] {msg}", flush=True)
    return states


# ---------------------------------------------------------------------------
# Concurrent Harvester, Gate-0 + AST/py_compile + <35% Overlap Promotion
# ---------------------------------------------------------------------------
def _find_harvest_report_path(fdir: Path, sym: str, mode: str, asset_scope: str) -> Optional[Path]:
    sym_l = sym.lower()
    mode_l = mode.lower()
    cands: List[str] = []
    if asset_scope == "index":
        cands.append(f"{sym_l}_{mode_l}_report.json")
    else:
        if sym_l != "all":
            cands.extend([
                f"{sym_l}_{mode_l}_report.json",
                f"stock_{mode_l}_{sym_l}_report.json",
            ])
        cands.append(f"stock_{mode_l}_report.json")
        cands.append(f"{mode_l}_report.json")

    for fname in cands:
        direct = fdir / fname
        if direct.is_file():
            return direct
    for fname in cands:
        match = next(fdir.rglob(fname), None)
        if match is not None and match.is_file():
            return match
    return next(fdir.rglob("*_report.json"), None)


def _find_harvest_component_paths(fdir: Path, mode: str, sym: str) -> List[Path]:
    mode_l = mode.lower()
    sym_l = sym.lower()
    pats = [
        f"*_{mode_l}_disc_components.json",
        f"{sym_l}_*_disc_components.json" if sym_l != "all" else "*_disc_components.json",
        "*_disc_components.json",
    ]
    found: List[Path] = []
    seen: set[Path] = set()
    for pat in pats:
        for p in sorted(fdir.rglob(pat)):
            rp = p.resolve()
            if p.is_file() and rp not in seen:
                seen.add(rp)
                found.append(p)
    return found


def _load_existing_manifest_peers(
    fleet_manifest_path: Path,
    symbols: Sequence[str],
) -> Tuple[Dict[str, List[Dict[str, Any]]], set[str]]:
    peers_by_sym: Dict[str, List[Dict[str, Any]]] = {s.upper(): [] for s in symbols}
    existing_ids: set[str] = set()
    data = _read_json_safe(fleet_manifest_path, default={})
    if not isinstance(data, dict):
        return peers_by_sym, existing_ids
    for raw in data.get("strategies") or []:
        if not isinstance(raw, dict):
            continue
        norm, _ = normalize_strategy_record(raw)
        sym = str(norm.get("symbol") or "").upper()
        sid = str(norm.get("strategy_id") or norm.get("candidate_id") or "").strip()
        if sid:
            existing_ids.add(sid)
        if sym in peers_by_sym:
            peers_by_sym[sym].append(norm)
    return peers_by_sym, existing_ids


def _validate_strategy_code_and_gate0(
    code_str: str,
    sym: str,
    target_path: Path,
    *,
    run_gate0: bool = True,
) -> Tuple[bool, str]:
    if not isinstance(code_str, str) or not code_str.strip():
        return False, "empty code_str"
    try:
        ast.parse(code_str)
    except SyntaxError as exc:
        return False, f"SyntaxError: {exc}"
    tmp_check = target_path.with_name(f".check_{target_path.name}.{os.getpid()}.{threading.get_ident()}.py")
    try:
        tmp_check.parent.mkdir(parents=True, exist_ok=True)
        tmp_check.write_text(code_str, encoding="utf-8")
        py_compile.compile(str(tmp_check), doraise=True)
    except Exception as exc:
        return False, f"PyCompileError: {exc}"
    finally:
        if tmp_check.exists():
            tmp_check.unlink(missing_ok=True)

    if run_gate0:
        try:
            res = smoke_test_rendered_strategy(code_str, symbol=sym)
            if not res.get("ok") or int(res.get("violations", 1)) != 0:
                return False, f"Gate0Failure: violations={res.get('violations')}"
        except Exception as exc:
            return False, f"Gate0Error: {exc}"
    return True, ""


def _resolve_fin_symbol(fin: Mapping[str, Any], task: Mapping[str, Any]) -> str:
    raw = str(fin.get("symbol") or "").strip().upper()
    if raw:
        return raw
    if str(task["symbol"]).upper() != "ALL":
        return str(task["symbol"]).upper()
    cid = str(fin.get("candidate_id") or fin.get("strategy_id") or "").strip().upper()
    prefix = cid.split("_", 1)[0]
    if prefix in ALL_TARGET_SYMBOLS:
        return prefix
    raise ValueError(f"Cannot resolve symbol for finalist {cid!r}")


def harvest_wave(
    wave: int,
    *,
    only: str = "",
    max_overlap: float = 0.35,
    verify_gate0: bool = True,
    work_root: Path = WORK_ROOT,
    manifest_path: Optional[Path] = None,
    dl_dir: Path = HARVEST_DL_DIR,
    reports_dir: Path = V51_WAVE_REPORTS_DIR,
    strategies_dir: Path = V51_STRATEGIES_DIR,
    rejected_dir: Path = V51_REJECTED_OVERLAP_DIR,
    fleet_manifest_path: Path = V51_MANIFEST_PATH,
    wave_components_dirs: Optional[Mapping[int, Path]] = None,
    ts_cache: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Concurrently downloads outputs from Kaggle, archives reports to `v5.1/wave_reports/`,
    stages `*_disc_components.json` into `scratch/v51_ix_gen_stocks/wave{1,2}_components/`,
    screens certified `.py` strategies (`py_compile` + AST + Gate-0 + `< max_overlap` vs
    existing `v5.1/strategies/<SYM>/`), promotes passing `.py` files into
    `v5.1/strategies/<SYM>/` (quarantining overlap-rejected ones in
    `v5.1/rejected_overlap/<SYM>/`), and emits a zero-`$` wave summary JSON.
    """
    w = parse_wave(wave)
    eff_manifest = manifest_path if manifest_path is not None else _manifest_path_for_wave(w, work_root=work_root)
    items = filter_wave_tasks(_load_manifest(eff_manifest), only_arg=only)

    dl_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    strategies_dir.mkdir(parents=True, exist_ok=True)
    comp_dirs = dict(WAVE_COMPONENTS_DIRS) if wave_components_dirs is None else {int(k): Path(v) for k, v in wave_components_dirs.items()}
    comp_out_dir = comp_dirs[w]
    comp_out_dir.mkdir(parents=True, exist_ok=True)

    max_ov_pct = float(max_overlap) * 100.0 if float(max_overlap) <= 1.0 else float(max_overlap)
    eff_ts_cache = ts_cache if ts_cache is not None else _load_ts_cache(ROOT_DIR)
    peers_by_sym, existing_ids = _load_existing_manifest_peers(fleet_manifest_path, ALL_TARGET_SYMBOLS)

    def _fetch(it: Mapping[str, Any]) -> Tuple[Mapping[str, Any], Path, int, str]:
        iid = int(it["iid"])
        sym_tag = str(it["symbol"]).lower()
        mode = str(it["mode"]).lower()
        slug = str(it["slug"])
        fdir = dl_dir / f"w{w}_{mode}_{sym_tag}"
        fdir.mkdir(parents=True, exist_ok=True)
        res = run_kaggle_cli(iid, ["kernels", "output", slug, "-p", str(fdir)], check=False, capture_output=True)
        msg = (res.stdout or res.stderr or "").strip()
        return it, fdir, res.returncode, msg

    with ThreadPoolExecutor(max_workers=min(12, max(1, len(items)))) as pool:
        fetched = list(pool.map(_fetch, items))

    rows: List[Dict[str, Any]] = []
    rejected_overlap_records: List[Dict[str, Any]] = []
    rejected_syntax_records: List[Dict[str, Any]] = []
    harvested_component_files: List[str] = []

    for it, fdir, rc, msg in fetched:
        sym = str(it["symbol"]).upper()
        mode = str(it["mode"]).lower()
        asset_scope = str(it.get("asset_scope") or ("stock" if mode.startswith("sg_") else "index"))

        if it.get("is_audit") or mode == "sg_audit_existing":
            audit_p = fdir / "stock_cross_transfer_audit.json"
            if not audit_p.is_file():
                audit_p = next(fdir.rglob("stock_cross_transfer_audit.json"), audit_p)
            if not audit_p.is_file():
                print(f"[HARVEST MISS W{w} {mode:<23}] rc={rc} | {msg}", flush=True)
                continue
            audit_obj = json.loads(audit_p.read_text(encoding="utf-8"))
            audit_out = reports_dir / "stock_cross_transfer_audit.json"
            _atomic_write_json(audit_out, audit_obj, check_zero_dollar=True)
            rows.append({
                "wave": w,
                "task_id": str(it["task_id"]),
                "symbol": sym,
                "mode": mode,
                "iid": int(it["iid"]),
                "tested_configs": int(
                    audit_obj.get("total_strategies", 0)
                    or audit_obj.get("strategies_audited", 0)
                    or len(audit_obj.get("strategies") or [])
                ),
                "disc_survivors": 0,
                "holdout_finalists": 0,
                "certified_count": 0,
                "strategies_saved": 0,
                "rejected_overlap_count": 0,
                "rejected_syntax_count": 0,
                "components_saved": [],
                "elapsed_s": float(audit_obj.get("elapsed_s", 0.0) or 0.0),
                "report_path": str(audit_out).replace("\\", "/"),
            })
            print(f"[HARVEST OK W{w} {mode:<23}] saved={audit_out}", flush=True)
            continue

        # Save discovery components
        comp_paths = _find_harvest_component_paths(fdir, mode, sym)
        saved_comp_names: List[str] = []
        for cp in comp_paths:
            _assert_safe_filename(cp.name)
            comp_raw = cp.read_text(encoding="utf-8")
            _assert_no_excluded_symbols(comp_raw, str(cp))
            dst_cp = comp_out_dir / cp.name
            _atomic_write_text(dst_cp, comp_raw)
            saved_comp_names.append(cp.name)
            harvested_component_files.append(str(dst_cp).replace("\\", "/"))

        rep_p = _find_harvest_report_path(fdir, sym, mode, asset_scope)
        if rep_p is None or not rep_p.is_file():
            print(f"[HARVEST MISS W{w} {sym:<7} {mode:<23}] rc={rc} | {msg}", flush=True)
            continue

        rep = json.loads(rep_p.read_text(encoding="utf-8"))
        if asset_scope == "index":
            rep_fname = f"{sym.lower()}_{mode}_report.json"
        elif it.get("is_sharded_stock") or sym != "ALL":
            rep_fname = f"stock_{mode}_{sym.lower()}_report.json"
        else:
            rep_fname = f"stock_{mode}_report.json"
        out_rep_p = reports_dir / rep_fname
        _atomic_write_json(out_rep_p, rep)

        certified_fins: List[Dict[str, Any]] = [
            dict(f)
            for f in (rep.get("finalists") or [])
            if isinstance(f, dict) and f.get("holdout_tier") in CERTIFIED_TIERS
        ]
        certified_fins.sort(
            key=lambda x: float((x.get("holdout_viability") or {}).get("comb_ann_return_pct", 0.0) or 0.0),
            reverse=True,
        )

        cert_saved = 0
        cert_rej_ov = 0
        cert_rej_syn = 0
        for fin in certified_fins:
            cid = str(fin.get("candidate_id") or fin.get("strategy_id") or "").strip()
            if not cid:
                continue
            fin_sym = _resolve_fin_symbol(fin, it)
            if fin_sym in EXCLUDED_SYMBOLS or fin_sym not in ALL_TARGET_SYMBOLS:
                raise ValueError(f"Refusing excluded/unsupported symbol in harvest: {fin_sym!r}")
            _assert_safe_filename(f"{cid}.py")
            _assert_no_excluded_symbols(cid, "candidate_id")

            code_str = fin.get("code_str")
            if not code_str:
                dl_py = fdir / f"{cid}.py"
                if not dl_py.is_file():
                    dl_py = next(fdir.rglob(f"{cid}.py"), dl_py)
                if dl_py.is_file():
                    code_str = dl_py.read_text(encoding="utf-8")

            out_sym_dir = strategies_dir / fin_sym
            out_sym_dir.mkdir(parents=True, exist_ok=True)
            target_py = out_sym_dir / f"{cid}.py"
            if not code_str:
                cert_rej_syn += 1
                rejected_syntax_records.append({
                    "symbol": fin_sym,
                    "mode": mode,
                    "candidate_id": cid,
                    "reason": "missing_code",
                })
                continue

            _assert_no_excluded_symbols(code_str, f"strategy {cid}")
            ok_code, err_code = _validate_strategy_code_and_gate0(
                code_str, fin_sym, target_py, run_gate0=verify_gate0
            )
            if not ok_code:
                cert_rej_syn += 1
                rejected_syntax_records.append({
                    "symbol": fin_sym,
                    "mode": mode,
                    "candidate_id": cid,
                    "reason": err_code,
                })
                continue

            norm_fin, _ = normalize_strategy_record({**fin, "symbol": fin_sym})
            if cid not in existing_ids:
                max_ov = 0.0
                matched_peer = ""
                for peer in peers_by_sym.get(fin_sym, []):
                    if str(peer.get("strategy_id") or peer.get("candidate_id") or "") == cid:
                        continue
                    ov = _pair_max_overlap_pct(norm_fin, peer, ts_cache=eff_ts_cache)
                    if ov > max_ov:
                        max_ov = ov
                        matched_peer = str(peer.get("strategy_id") or peer.get("candidate_id") or "")
                    if max_ov >= max_ov_pct:
                        break
                if max_ov >= max_ov_pct:
                    cert_rej_ov += 1
                    q_path = rejected_dir / fin_sym / f"{cid}.py"
                    _atomic_write_text(q_path, code_str)
                    rejected_overlap_records.append({
                        "symbol": fin_sym,
                        "mode": mode,
                        "candidate_id": cid,
                        "max_overlap_pct": round(max_ov, 2),
                        "limit_pct": round(max_ov_pct, 2),
                        "matched_peer_id": matched_peer,
                        "quarantined_to": str(q_path).replace("\\", "/"),
                    })
                    continue

            _atomic_write_text(target_py, code_str)
            py_compile.compile(str(target_py), doraise=True)
            cert_saved += 1
            if cid not in existing_ids:
                existing_ids.add(cid)
                peers_by_sym.setdefault(fin_sym, []).append(norm_fin)

        certified_count = max(int(rep.get("certified_count", 0) or 0), len(certified_fins))
        rows.append({
            "wave": w,
            "task_id": str(it["task_id"]),
            "symbol": sym,
            "mode": mode,
            "iid": int(it["iid"]),
            "tested_configs": int(rep.get("tested_configs", 0) or 0),
            "disc_survivors": int(rep.get("disc_survivors_count", 0) or 0),
            "holdout_finalists": int(rep.get("holdout_finalists_count", 0) or 0),
            "certified_count": certified_count,
            "strategies_saved": cert_saved,
            "rejected_overlap_count": cert_rej_ov,
            "rejected_syntax_count": cert_rej_syn,
            "components_saved": saved_comp_names,
            "elapsed_s": float(rep.get("elapsed_s", 0.0) or 0.0),
            "report_path": str(out_rep_p).replace("\\", "/"),
        })
        print(
            f"[HARVEST OK W{w} {sym:<7} {mode:<23}] certified={certified_count}/{rep.get('holdout_finalists_count', 0)} "
            f"| saved={cert_saved} rej_ov={cert_rej_ov} rej_syn={cert_rej_syn} comps={len(saved_comp_names)}",
            flush=True,
        )

    summary = {
        "pipeline": "V51_IX_AND_GEN_STOCKS",
        "wave": w,
        "harvested_utc": datetime.now(timezone.utc).isoformat(),
        "max_overlap": float(max_overlap),
        "max_overlap_pct": round(max_ov_pct, 2),
        "total_reports": len(rows),
        "total_certified": sum(r["certified_count"] for r in rows),
        "total_saved": sum(r["strategies_saved"] for r in rows),
        "total_rejected_overlap": len(rejected_overlap_records),
        "total_rejected_syntax": len(rejected_syntax_records),
        "harvested_component_files": sorted(set(harvested_component_files)),
        "rejected_overlap": rejected_overlap_records,
        "rejected_syntax": rejected_syntax_records,
        "results": sorted(rows, key=lambda r: (r["mode"], r["symbol"])),
    }
    summary_path = _summary_path_for_wave(w, reports_dir=reports_dir)
    _atomic_write_json(summary_path, summary, check_zero_dollar=True)

    local_meta = {
        "pipeline": "V51_IX_AND_GEN_STOCKS",
        "wave": w,
        "harvested_utc": summary["harvested_utc"],
        "summary_path": str(summary_path).replace("\\", "/"),
        "components_dir": str(comp_out_dir).replace("\\", "/"),
        "harvested_component_files": summary["harvested_component_files"],
        "total_reports": summary["total_reports"],
        "total_saved": summary["total_saved"],
    }
    _atomic_write_json(work_root / f"wave{w}_harvest_metadata.json", local_meta, check_zero_dollar=True)
    print(
        f"[WAVE {w} HARVEST DONE] reports={len(rows)} | certified={summary['total_certified']} "
        f"| saved={summary['total_saved']} -> {summary_path}",
        flush=True,
    )
    return summary


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------
def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="v5.1 Index Focus & Generalized Stocks K1..K6 Multi-Wave Dispatcher & Harvester"
    )
    parser.add_argument("--wave", type=int, choices=VALID_WAVES, default=1, help="Execution wave: 1 (21 kernels) or 2 (12 kernels)")
    parser.add_argument("--only", default="", help="Optional comma-separated filter by mode, symbol, task_id, or scope (index/stock)")
    parser.add_argument("--accounts", default="2,3,4,5,6,1", help="Comma-separated Kaggle account IDs (default: 2,3,4,5,6,1)")
    parser.add_argument(
        "--allow-gpu",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Allow GPU overflow beyond CPU slots on non-K1 accounts (default: True)",
    )
    parser.add_argument("--workers", type=int, default=4, help="Worker count inside Kaggle container (default: 4)")
    parser.add_argument("--max-overlap", type=float, default=0.35, help="Max same-symbol overlap fraction (default: 0.35)")
    parser.add_argument("--n-finalists", type=int, default=None, help="Optional Holdout finalist cap override")
    parser.add_argument("--skip-sync", action="store_true", help="Skip syncing trd-10yr-code-sync before pushing")
    parser.add_argument("--dry-run", action="store_true", help="Build and validate kernel bundles without pushing")
    parser.add_argument("--push", action="store_true", help="Push wave kernels concurrently across Kaggle accounts")
    parser.add_argument("--status", action="store_true", help="Check live Kaggle kernel status for the selected wave")
    parser.add_argument("--harvest", action="store_true", help="Harvest completed reports, components, and certified strategies")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    wave = parse_wave(args.wave)
    accounts = parse_accounts(args.accounts)

    if args.dry_run:
        targets = build_wave_plan(
            wave,
            only=args.only,
            accounts=accounts,
            allow_gpu=bool(args.allow_gpu),
        )
        dry_run_wave(
            wave,
            targets,
            workers=int(args.workers),
            max_overlap=float(args.max_overlap),
            n_finalists=args.n_finalists,
        )
        return 0
    if args.push:
        targets = build_wave_plan(
            wave,
            only=args.only,
            accounts=accounts,
            allow_gpu=bool(args.allow_gpu),
        )
        push_wave(
            wave,
            targets,
            skip_sync=bool(args.skip_sync),
            workers=int(args.workers),
            max_overlap=float(args.max_overlap),
            n_finalists=args.n_finalists,
        )
        return 0
    if args.status:
        status_wave(wave, only=args.only)
        return 0
    if args.harvest:
        harvest_wave(wave, only=args.only, max_overlap=float(args.max_overlap))
        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
