#!/usr/bin/env python3
"""
New-3 Indices (JP225 & STX50) K1 Specialist & Composite Dispatcher & Harvester
(`scripts/dispatch_new3_ix_specialist_k1.py`)
==============================================================================
Orchestrates 2 stages of 4 concurrent Kaggle `K1` (`iid=1`, `devchaudharyyyy`)
kernels covering all 12 equity-index specialist & microstructure modes plus
Stage 2 robust/super composites across `JP225` and `STX50`:

Stage 1 (`--stage 1`, staged under `scratch/new3_ix_specialist/stage1/<slot>/`):
  1. `ix3_cpu_jp225_a`  (CPU):               `JP225` -> `ix_pit_trend`, `ix_mr_vol`,
     `ix_classic_asym`, `ix_htf_proven_asym`, `ix_htf_struct_asym`, `ix_m180_ix01_10`
  2. `ix3_gpu1_jp225_b` (GPU NvidiaTeslaT4): `JP225` -> `ix_swing_cal_11_15`,
     `ix_regime_16_20`, `ix_htf_quant_21_25`, `ix_wave6_inst_26_32`,
     `ix_wave7_adaptive_33_38` + `ix_micro_12`
  3. `ix3_tpu_stx50_a`  (TPU TpuV5E8):       `STX50` -> `ix_pit_trend`, `ix_mr_vol`,
     `ix_classic_asym`, `ix_htf_proven_asym`, `ix_htf_struct_asym`, `ix_m180_ix01_10`
  4. `ix3_gpu2_stx50_b` (GPU NvidiaTeslaT4): `STX50` -> `ix_swing_cal_11_15`,
     `ix_regime_16_20`, `ix_htf_quant_21_25`, `ix_wave6_inst_26_32`,
     `ix_wave7_adaptive_33_38` + `ix_micro_12`

Stage 2 (`--stage 2`, staged under `scratch/new3_ix_specialist/stage2/<slot>/`):
  1. `ix3_s2_cpu_jp225_rc`  (CPU):               `JP225` -> `ix_robust_comp`, `ix_robust_comp_v2` (`--n-finalists 24`)
  2. `ix3_s2_tpu_stx50_rc`  (TPU TpuV5E8):       `STX50` -> `ix_robust_comp`, `ix_robust_comp_v2` (`--n-finalists 24`)
  3. `ix3_s2_gpu1_jp225_sc` (GPU NvidiaTeslaT4): `JP225` -> `ix_super_comp` (`--n-finalists 16`)
  4. `ix3_s2_gpu2_stx50_sc` (GPU NvidiaTeslaT4): `STX50` -> `ix_super_comp` (`--n-finalists 16`)

Guardrails:
  - Strictly K1 (`iid == 1`, `devchaudharyyyy`) ONLY.
  - Enforces `"is_private": true`, `"enable_internet": false`, `8s` push pacing,
    `rglob` dataset/code-sync discovery under `/kaggle/input`, and ZERO excluded
    symbol literals anywhere in dispatcher, metadata, payloads, or generated scripts.

Usage (PowerShell 5.1, OPENBLAS_NUM_THREADS=1):
  .venv\\Scripts\\python.exe -u scripts/dispatch_new3_ix_specialist_k1.py --stage 1 --dry-run
  .venv\\Scripts\\python.exe -u scripts/dispatch_new3_ix_specialist_k1.py --stage 1 --push [--skip-sync]
  .venv\\Scripts\\python.exe -u scripts/dispatch_new3_ix_specialist_k1.py --stage 1 --status
  .venv\\Scripts\\python.exe -u scripts/dispatch_new3_ix_specialist_k1.py --stage 1 --harvest
  .venv\\Scripts\\python.exe -u scripts/dispatch_new3_ix_specialist_k1.py --stage 2 --dry-run
  .venv\\Scripts\\python.exe -u scripts/dispatch_new3_ix_specialist_k1.py --stage 2 --push [--skip-sync]
  .venv\\Scripts\\python.exe -u scripts/dispatch_new3_ix_specialist_k1.py --stage 2 --status
  .venv\\Scripts\\python.exe -u scripts/dispatch_new3_ix_specialist_k1.py --stage 2 --harvest
"""
from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import ast
import base64
from datetime import datetime, timezone
import json
from pathlib import Path
import py_compile
import re
import shutil
import sys
import threading
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
import zlib

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from kaggle.api.kaggle_api_extended import slugify  # noqa: E402
from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelSessionStatusRequest  # noqa: E402

from scripts.sync_kaggle_code import PROTECTED_TOKENS  # noqa: E402
from ta_edge_sop.kaggle_accounts import (  # noqa: E402
    CODE_SYNC_SLUG,
    build_kaggle_client,
    get_instance_info,
    run_kaggle_cli,
)
from ta_edge_sop.lib.kaggle_wave import sync_all_accounts  # noqa: E402
from ta_edge_sop.ta_core import CERTIFIED_TIERS  # noqa: E402

K1_IID: int = 1
K1_USERNAME: str = "devchaudharyyyy"
MACRO_HUB_USER: str = "devchaudharyyy2"
PUSH_PACE_SEC: float = 8.0

VALID_STAGES: Tuple[int, ...] = (1, 2)
ALLOWED_SYMBOLS: Tuple[str, ...] = ("JP225", "STX50")

INDEX_SPECIALIST_MOD: str = "ta_edge_sop.four_frontiers.index_specialist_miner"
INDEX_ROBUST_MOD: str = "ta_edge_sop.four_frontiers.index_micro_and_robust_miner"

CODE_SYNC_DATASET: str = f"{K1_USERNAME}/{CODE_SYNC_SLUG}"
MACRO_DATASETS: Dict[str, str] = {
    sym: f"{MACRO_HUB_USER}/trd-10yr-macro-{sym.lower()}"
    for sym in ALLOWED_SYMBOLS
}

WORK_ROOT: Path = ROOT_DIR / "scratch" / "new3_ix_specialist"
STAGE1_DIR: Path = WORK_ROOT / "stage1"
STAGE2_DIR: Path = WORK_ROOT / "stage2"
STAGE1_COMPONENTS_DIR: Path = WORK_ROOT / "stage1_components"
HARVEST_DIR: Path = WORK_ROOT / "harvest"

V52_DIR: Path = ROOT_DIR / "v5.2"
V52_WAVE_REPORTS_DIR: Path = V52_DIR / "wave_reports"
V52_STRATEGIES_DIR: Path = V52_DIR / "strategies"

STAGE1_GROUP_A_MODES: Tuple[str, ...] = (
    "ix_pit_trend",
    "ix_mr_vol",
    "ix_classic_asym",
    "ix_htf_proven_asym",
    "ix_htf_struct_asym",
    "ix_m180_ix01_10",
)
STAGE1_GROUP_B_SPEC_MODES: Tuple[str, ...] = (
    "ix_swing_cal_11_15",
    "ix_regime_16_20",
    "ix_htf_quant_21_25",
    "ix_wave6_inst_26_32",
    "ix_wave7_adaptive_33_38",
)


def _s1_group_a_tasks() -> Tuple[Dict[str, Any], ...]:
    return tuple(
        {"module": INDEX_SPECIALIST_MOD, "mode": m, "n_finalists": 12, "comp_dir": ""}
        for m in STAGE1_GROUP_A_MODES
    )


def _s1_group_b_tasks() -> Tuple[Dict[str, Any], ...]:
    tasks = [
        {"module": INDEX_SPECIALIST_MOD, "mode": m, "n_finalists": 12, "comp_dir": ""}
        for m in STAGE1_GROUP_B_SPEC_MODES
    ]
    tasks.append({"module": INDEX_ROBUST_MOD, "mode": "ix_micro_12", "n_finalists": 12, "comp_dir": ""})
    return tuple(tasks)


STAGE_SLOT_DEFINITIONS: Dict[int, Tuple[Dict[str, Any], ...]] = {
    1: (
        {
            "stage": 1,
            "slot": "ix3_cpu_jp225_a",
            "accel": "cpu",
            "machine_shape": None,
            "slug": f"{K1_USERNAME}/trd-k1-ix3-cpu-jp225-a",
            "title": "TRD K1 IX3 CPU JP225 A",
            "symbol": "JP225",
            "datasets": (MACRO_DATASETS["JP225"], CODE_SYNC_DATASET),
            "tasks": _s1_group_a_tasks(),
        },
        {
            "stage": 1,
            "slot": "ix3_gpu1_jp225_b",
            "accel": "gpu",
            "machine_shape": "NvidiaTeslaT4",
            "slug": f"{K1_USERNAME}/trd-k1-ix3-gpu1-jp225-b",
            "title": "TRD K1 IX3 GPU1 JP225 B",
            "symbol": "JP225",
            "datasets": (MACRO_DATASETS["JP225"], CODE_SYNC_DATASET),
            "tasks": _s1_group_b_tasks(),
        },
        {
            "stage": 1,
            "slot": "ix3_tpu_stx50_a",
            "accel": "tpu",
            "machine_shape": "TpuV5E8",
            "slug": f"{K1_USERNAME}/trd-k1-ix3-tpu-stx50-a",
            "title": "TRD K1 IX3 TPU STX50 A",
            "symbol": "STX50",
            "datasets": (MACRO_DATASETS["STX50"], CODE_SYNC_DATASET),
            "tasks": _s1_group_a_tasks(),
        },
        {
            "stage": 1,
            "slot": "ix3_gpu2_stx50_b",
            "accel": "gpu",
            "machine_shape": "NvidiaTeslaT4",
            "slug": f"{K1_USERNAME}/trd-k1-ix3-gpu2-stx50-b",
            "title": "TRD K1 IX3 GPU2 STX50 B",
            "symbol": "STX50",
            "datasets": (MACRO_DATASETS["STX50"], CODE_SYNC_DATASET),
            "tasks": _s1_group_b_tasks(),
        },
    ),
    2: (
        {
            "stage": 2,
            "slot": "ix3_s2_cpu_jp225_rc",
            "accel": "cpu",
            "machine_shape": None,
            "slug": f"{K1_USERNAME}/trd-k1-ix3-s2-cpu-jp225-rc",
            "title": "TRD K1 IX3 S2 CPU JP225 RC",
            "symbol": "JP225",
            "datasets": (MACRO_DATASETS["JP225"], CODE_SYNC_DATASET),
            "tasks": (
                {
                    "module": INDEX_ROBUST_MOD,
                    "mode": "ix_robust_comp",
                    "n_finalists": 24,
                    "comp_dir": "/tmp/stage1_components/JP225",
                },
                {
                    "module": INDEX_ROBUST_MOD,
                    "mode": "ix_robust_comp_v2",
                    "n_finalists": 24,
                    "comp_dir": "/tmp/stage1_components/JP225",
                },
            ),
        },
        {
            "stage": 2,
            "slot": "ix3_s2_tpu_stx50_rc",
            "accel": "tpu",
            "machine_shape": "TpuV5E8",
            "slug": f"{K1_USERNAME}/trd-k1-ix3-s2-tpu-stx50-rc",
            "title": "TRD K1 IX3 S2 TPU STX50 RC",
            "symbol": "STX50",
            "datasets": (MACRO_DATASETS["STX50"], CODE_SYNC_DATASET),
            "tasks": (
                {
                    "module": INDEX_ROBUST_MOD,
                    "mode": "ix_robust_comp",
                    "n_finalists": 24,
                    "comp_dir": "/tmp/stage1_components/STX50",
                },
                {
                    "module": INDEX_ROBUST_MOD,
                    "mode": "ix_robust_comp_v2",
                    "n_finalists": 24,
                    "comp_dir": "/tmp/stage1_components/STX50",
                },
            ),
        },
        {
            "stage": 2,
            "slot": "ix3_s2_gpu1_jp225_sc",
            "accel": "gpu",
            "machine_shape": "NvidiaTeslaT4",
            "slug": f"{K1_USERNAME}/trd-k1-ix3-s2-gpu1-jp225-sc",
            "title": "TRD K1 IX3 S2 GPU1 JP225 SC",
            "symbol": "JP225",
            "datasets": (MACRO_DATASETS["JP225"], CODE_SYNC_DATASET),
            "tasks": (
                {
                    "module": INDEX_SPECIALIST_MOD,
                    "mode": "ix_super_comp",
                    "n_finalists": 16,
                    "comp_dir": "/tmp/stage1_components/JP225",
                },
            ),
        },
        {
            "stage": 2,
            "slot": "ix3_s2_gpu2_stx50_sc",
            "accel": "gpu",
            "machine_shape": "NvidiaTeslaT4",
            "slug": f"{K1_USERNAME}/trd-k1-ix3-s2-gpu2-stx50-sc",
            "title": "TRD K1 IX3 S2 GPU2 STX50 SC",
            "symbol": "STX50",
            "datasets": (MACRO_DATASETS["STX50"], CODE_SYNC_DATASET),
            "tasks": (
                {
                    "module": INDEX_SPECIALIST_MOD,
                    "mode": "ix_super_comp",
                    "n_finalists": 16,
                    "comp_dir": "/tmp/stage1_components/STX50",
                },
            ),
        },
    ),
}

DATASET_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9-]*/[a-z0-9][a-z0-9-]*$")


# ---------------------------------------------------------------------------
# Dynamic Exclusion Guard, K1 Auth & Atomic I/O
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
    if sym not in ALLOWED_SYMBOLS:
        raise AssertionError(f"Symbol {sym!r} is outside allow-listed {ALLOWED_SYMBOLS}")
    return sym


def _assert_safe_filename(name: str) -> None:
    low = Path(name).name.lower()
    for tok in PROTECTED_TOKENS:
        if tok in low:
            raise AssertionError(f"Filename {name!r} contains protected token {tok!r}")


def _assert_k1_only_auth() -> Dict[str, Any]:
    info = get_instance_info(K1_IID)
    user = str(info.get("username") or "").strip()
    iid = int(info.get("instance_id", K1_IID))
    if iid != K1_IID or user.lower() != K1_USERNAME:
        raise AssertionError(
            f"Strictly K1 ({K1_USERNAME}) allowed; got iid={iid!r}, username={user!r}"
        )
    return dict(info)


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = path.with_name(f".{path.name}.tmp.{os.getpid()}.{threading.get_ident()}")
    tmp_p.write_text(text, encoding="utf-8")
    os.replace(tmp_p, path)


def _atomic_write_json(path: Path, payload: Any) -> None:
    _atomic_write_text(path, json.dumps(payload, indent=2))


def _encode_bytes_b64(raw: bytes) -> str:
    return base64.b64encode(zlib.compress(raw, level=9)).decode("ascii")


def _parse_stage(stage: int) -> int:
    s = int(stage)
    if s not in VALID_STAGES:
        raise ValueError(f"Unsupported stage={stage!r}; expected one of {VALID_STAGES}")
    return s


def _stage_dir(stage: int, work_root: Optional[Path] = None) -> Path:
    s = _parse_stage(stage)
    base = work_root if work_root is not None else WORK_ROOT
    return base / f"stage{s}"


def _manifest_path(stage: int, work_root: Optional[Path] = None) -> Path:
    s = _parse_stage(stage)
    base = work_root if work_root is not None else WORK_ROOT
    return base / f"dispatch_stage{s}_manifest.json"


def _kernel_filename(stage: int) -> str:
    return f"run_ix3_s{_parse_stage(stage)}.py"


# ---------------------------------------------------------------------------
# Stage 2 Component Bundler (`zlib + base64` -> `/tmp/stage1_components/<SYM>/`)
# ---------------------------------------------------------------------------
def collect_stage1_components_payload(
    sym: str,
    *,
    components_root: Optional[Path] = None,
) -> Tuple[Dict[str, str], List[str], int]:
    """
    Collects harvested Stage 1 `<sym>_*_disc_components.json` files from
    `scratch/new3_ix_specialist/stage1_components/<SYM>/` and encodes them as a
    `zlib + base64` payload targeting `/tmp/stage1_components/<SYM>/`.
    """
    sym_u = _assert_allowed_symbol(sym)
    base_root = components_root if components_root is not None else STAGE1_COMPONENTS_DIR
    sym_dir = base_root / sym_u
    payload: Dict[str, str] = {}
    file_names: List[str] = []
    total_items = 0

    if not sym_dir.is_dir():
        return payload, file_names, total_items

    for fp in sorted(sym_dir.rglob("*_disc_components.json")):
        if not fp.is_file():
            continue
        _assert_safe_filename(fp.name)
        raw = fp.read_bytes()
        text = raw.decode("utf-8", errors="ignore")
        _assert_no_excluded_tokens(text, str(fp))
        data = json.loads(text)
        if not isinstance(data, list):
            raise ValueError(f"Expected JSON list in {fp}, got {type(data).__name__}")
        dest_key = f"/tmp/stage1_components/{sym_u}/{fp.name}"
        if dest_key in payload:
            continue
        payload[dest_key] = _encode_bytes_b64(raw)
        file_names.append(fp.name)
        total_items += len(data)
    return payload, file_names, total_items


# ---------------------------------------------------------------------------
# Shared Kaggle Kernel Template (`run_ix3_s1.py` / `run_ix3_s2.py`)
# ---------------------------------------------------------------------------
KERNEL_TEMPLATE = '''#!/usr/bin/env python3
"""TRD K1 New-3 Index Specialist Stage __STAGE__: __SLOT_ID__ (__ACCEL__)"""
from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("PYTHONUNBUFFERED", "1")

import base64
from collections import deque
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
import zlib

STAGE = __STAGE_REPR__
SLOT_ID = __SLOT_ID_REPR__
ACCEL = __ACCEL_REPR__
SYMBOL = __SYMBOL_REPR__
TASKS = __TASKS_REPR__
PAYLOAD_FILES_B64 = __PAYLOAD_FILES_B64_REPR__
CERTIFIED_TIERS = ("STRICT_DEPLOYABLE", "HIGH_FREQ_EXCEPTION", "PORTFOLIO_COMPONENT")


def _locate_code_sync(k_in: Path) -> Path:
    for p in sorted(k_in.rglob("index_specialist_miner.py")):
        if p.is_file() and p.parent.name == "four_frontiers" and p.parent.parent.name == "ta_edge_sop":
            return p.parent.parent.parent
    for p in sorted(k_in.rglob("ta_edge_sop")):
        if p.is_dir() and (p / "four_frontiers" / "index_specialist_miner.py").is_file():
            return p.parent
    raise FileNotFoundError(
        "Could not locate ta_edge_sop/four_frontiers/index_specialist_miner.py under /kaggle/input"
    )


def _locate_symbol_dataset_dir(k_in: Path, sym: str) -> Path:
    sym_u = sym.strip().upper()
    for sp in sorted(k_in.rglob("split_10yr_100_100.json")):
        if not sp.is_file():
            continue
        try:
            data = json.loads(sp.read_text(encoding="utf-8"))
            if str(data.get("symbol", "")).strip().upper() == sym_u:
                return sp.parent
        except Exception:
            continue

    target_pq = f"{sym_u}_disc_m15.parquet"
    for pq in sorted(k_in.rglob(target_pq)):
        if pq.is_file():
            return pq.parent
    for pq in sorted(k_in.rglob("*_disc_m15.parquet")):
        if pq.is_file() and pq.name.upper() == target_pq.upper():
            return pq.parent

    audit_name = f"audit_{sym_u}.json"
    for ap in sorted(k_in.rglob(audit_name)):
        if ap.is_file():
            return ap.parent

    slug_dir_name = f"trd-10yr-macro-{sym_u.lower()}"
    for dp in sorted(k_in.rglob(slug_dir_name)):
        if dp.is_dir():
            return dp

    raise FileNotFoundError(
        f"Could not locate {sym_u} dataset dir (split_10yr_100_100.json / {target_pq}) under /kaggle/input"
    )


def _unpack_payload_files() -> int:
    count = 0
    for target_fp, b64_txt in PAYLOAD_FILES_B64.items():
        if not str(target_fp).startswith("/tmp/stage1_components/"):
            raise ValueError(f"Unsafe payload destination: {target_fp!r}")
        raw = zlib.decompress(base64.b64decode(b64_txt.encode("ascii")))
        out_fp = Path(target_fp)
        out_fp.parent.mkdir(parents=True, exist_ok=True)
        out_fp.write_bytes(raw)
        count += 1
    return count


def _snapshot_strat_files(work_repo: Path, sym: str) -> set[Path]:
    seen: set[Path] = set()
    for base in (
        work_repo / "v5.1" / "strategies" / sym,
        work_repo / "v5.2" / "strategies" / sym,
    ):
        if base.is_dir():
            for p in base.rglob("*.py"):
                if p.is_file():
                    seen.add(p.resolve())
    return seen


def _sync_exported_py_files(
    work_out: Path,
    work_repo: Path,
    sym: str,
    preexisting_strats: set[Path],
) -> list[str]:
    exported: set[str] = set()
    runner_names = {"run_ix3_s1.py", "run_ix3_s2.py"}

    for p in sorted(work_out.rglob("*.py")):
        if not p.is_file() or p.name in runner_names:
            continue
        dest = work_out / p.name
        if p.parent != work_out and not dest.exists():
            shutil.copy2(p, dest)
        if dest.is_file():
            exported.add(dest.name)

    for base in (
        work_repo / "v5.1" / "strategies" / sym,
        work_repo / "v5.2" / "strategies" / sym,
    ):
        if not base.is_dir():
            continue
        for p in sorted(base.rglob("*.py")):
            if not p.is_file() or p.resolve() in preexisting_strats:
                continue
            dest = work_out / p.name
            if not dest.exists():
                shutil.copy2(p, dest)
            exported.add(dest.name)

    for rpt_p in sorted(work_out.glob("*_report.json")):
        try:
            data = json.loads(rpt_p.read_text(encoding="utf-8"))
        except Exception:
            continue
        for fin in data.get("finalists", []) or []:
            if isinstance(fin, dict) and fin.get("holdout_tier") in CERTIFIED_TIERS:
                cid = str(fin.get("candidate_id") or fin.get("strategy_id") or "").strip()
                code = fin.get("code_str")
                if cid and code:
                    dest = work_out / f"{cid}.py"
                    if not dest.exists():
                        dest.write_text(code, encoding="utf-8")
                    exported.add(dest.name)

    return sorted(exported)


def _write_slot_summary(work_out: Path, payload: dict) -> None:
    out_p = work_out / "slot_summary.json"
    tmp_p = work_out / ".slot_summary.json.tmp"
    tmp_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp_p, out_p)


def main() -> int:
    k_in = Path("/kaggle/input")
    work_out = Path("/kaggle/working")
    work_out.mkdir(parents=True, exist_ok=True)

    code_src = _locate_code_sync(k_in)
    work_repo = Path("/tmp/repo")
    if work_repo.exists():
        shutil.rmtree(work_repo, ignore_errors=True)
    shutil.copytree(code_src, work_repo)

    sym_dataset_dir = _locate_symbol_dataset_dir(k_in, SYMBOL)
    ix_work = Path("/tmp/ix_work")
    ix_work.mkdir(parents=True, exist_ok=True)

    strat_dir = work_repo / "v5.2" / "strategies"
    (strat_dir / SYMBOL).mkdir(parents=True, exist_ok=True)
    preexisting_strats = _snapshot_strat_files(work_repo, SYMBOL)

    unpacked_comp_files = _unpack_payload_files()
    comp_dir_path = Path(f"/tmp/stage1_components/{SYMBOL}")
    comp_dir_path.mkdir(parents=True, exist_ok=True)

    os.chdir(work_repo)
    sys.path.insert(0, str(work_repo))
    env = os.environ.copy()
    env["PYTHONPATH"] = str(work_repo)
    env["PYTHONUNBUFFERED"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["OMP_NUM_THREADS"] = "1"

    print(
        f"[KERNEL S{STAGE} {SLOT_ID}] accel={ACCEL} symbol={SYMBOL} code_src={code_src} "
        f"sym_dir={sym_dataset_dir} unpacked_comps={unpacked_comp_files} tasks={len(TASKS)}",
        flush=True,
    )

    mode_results = []
    for task in TASKS:
        mode = str(task["mode"])
        module = str(task["module"])
        n_fin = int(task["n_finalists"])
        comp_dir = str(task.get("comp_dir") or "")

        cmd = [
            sys.executable,
            "-u",
            "-m",
            module,
            "--symbol",
            SYMBOL,
            "--mode",
            mode,
            "--input-root",
            str(sym_dataset_dir),
            "--out-dir",
            str(work_out),
            "--strat-dir",
            str(strat_dir),
            "--work-dir",
            str(ix_work),
            "--workers",
            "4",
            "--n-finalists",
            str(n_fin),
        ]
        if comp_dir:
            cmd.extend(["--comp-dirs", comp_dir])

        print(f"[RUN] slot={SLOT_ID} sym={SYMBOL} mode={mode} cmd={' '.join(cmd)}", flush=True)
        t_start = time.time()
        rc = -1
        err_msg = ""
        tail_lines: deque[str] = deque(maxlen=60)
        try:
            proc = subprocess.Popen(
                cmd,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            assert proc.stdout is not None
            for line in proc.stdout:
                print(line, end="", flush=True)
                tail_lines.append(line.rstrip())
            rc = int(proc.wait())
            if rc != 0:
                err_msg = "\\n".join(tail_lines)[-2000:]
        except Exception as exc:
            rc = -1
            err_msg = f"{type(exc).__name__}: {exc}"
            print(f"[MODE ERROR] slot={SLOT_ID} mode={mode}: {err_msg}", flush=True)

        elapsed_s = round(time.time() - t_start, 2)
        rep_p = work_out / f"{SYMBOL.lower()}_{mode}_report.json"
        comp_p = work_out / f"{SYMBOL.lower()}_{mode}_disc_components.json"

        rep_stats = {}
        if rep_p.is_file():
            try:
                rdata = json.loads(rep_p.read_text(encoding="utf-8"))
                rep_stats = {
                    "tested_configs": int(rdata.get("tested_configs", 0) or 0),
                    "disc_survivors_count": int(rdata.get("disc_survivors_count", 0) or 0),
                    "exported_components_count": int(rdata.get("exported_components_count", 0) or 0),
                    "holdout_finalists_count": int(rdata.get("holdout_finalists_count", 0) or 0),
                    "certified_count": int(rdata.get("certified_count", 0) or 0),
                }
            except Exception as exc:
                rep_stats = {"report_parse_error": str(exc)}

        comp_count = 0
        if comp_p.is_file():
            try:
                cdata = json.loads(comp_p.read_text(encoding="utf-8"))
                if isinstance(cdata, list):
                    comp_count = len(cdata)
            except Exception:
                pass

        mode_entry = {
            "mode": mode,
            "module": module,
            "n_finalists": n_fin,
            "status": "ok" if rc == 0 else "error",
            "returncode": rc,
            "elapsed_s": elapsed_s,
            "error": err_msg if rc != 0 else "",
            "report_file": rep_p.name if rep_p.is_file() else "",
            "components_file": comp_p.name if comp_p.is_file() else "",
            "components_count": comp_count,
            **rep_stats,
        }
        mode_results.append(mode_entry)
        exported_now = _sync_exported_py_files(work_out, work_repo, SYMBOL, preexisting_strats)
        _write_slot_summary(
            work_out,
            {
                "stage": STAGE,
                "slot": SLOT_ID,
                "accel": ACCEL,
                "symbol": SYMBOL,
                "updated_at_utc": datetime.now(timezone.utc).isoformat(),
                "total_modes": len(TASKS),
                "completed_modes": len(mode_results),
                "succeeded_modes": sum(1 for r in mode_results if r["status"] == "ok"),
                "failed_modes": sum(1 for r in mode_results if r["status"] != "ok"),
                "exported_py_files": exported_now,
                "modes": mode_results,
            },
        )

    exported_final = _sync_exported_py_files(work_out, work_repo, SYMBOL, preexisting_strats)
    succeeded = sum(1 for r in mode_results if r["status"] == "ok")
    failed = len(mode_results) - succeeded
    summary = {
        "stage": STAGE,
        "slot": SLOT_ID,
        "accel": ACCEL,
        "symbol": SYMBOL,
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_modes": len(TASKS),
        "completed_modes": len(mode_results),
        "succeeded_modes": succeeded,
        "failed_modes": failed,
        "exported_py_files": exported_final,
        "modes": mode_results,
    }
    _write_slot_summary(work_out, summary)
    print(
        f"[KERNEL DONE S{STAGE} {SLOT_ID}] ok={succeeded}/{len(TASKS)} failed={failed} "
        f"exported_py={len(exported_final)}",
        flush=True,
    )
    return 0 if succeeded > 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
'''


# ---------------------------------------------------------------------------
# Slot Staging, Validation & Manifest Helpers
# ---------------------------------------------------------------------------
def _filter_slot_specs(stage: int, slots_arg: str = "") -> List[Dict[str, Any]]:
    s = _parse_stage(stage)
    specs = [dict(sp) for sp in STAGE_SLOT_DEFINITIONS[s]]
    if not slots_arg or not str(slots_arg).strip():
        return specs
    valid_ids = [str(sp["slot"]) for sp in specs]
    want = [tok.strip() for tok in str(slots_arg).split(",") if tok.strip()]
    unknown = [w for w in want if w not in valid_ids]
    if unknown:
        raise ValueError(f"Unknown Stage {s} slot IDs {unknown}; valid: {valid_ids}")
    by_id = {str(sp["slot"]): sp for sp in specs}
    return [by_id[w] for w in want if w in by_id]


def build_slot_bundle(
    slot_spec: Mapping[str, Any],
    *,
    work_root: Optional[Path] = None,
    components_root: Optional[Path] = None,
) -> Dict[str, Any]:
    _assert_k1_only_auth()
    stage = _parse_stage(int(slot_spec["stage"]))
    slot_id = str(slot_spec["slot"])
    accel = str(slot_spec["accel"]).lower()
    machine_shape = slot_spec.get("machine_shape")
    slug = str(slot_spec["slug"])
    title = str(slot_spec["title"])
    symbol = _assert_allowed_symbol(str(slot_spec["symbol"]))
    datasets = list(slot_spec["datasets"])
    tasks = [dict(t) for t in slot_spec["tasks"]]

    payload_b64: Dict[str, str] = {}
    packaged_comp_files: List[str] = []
    packaged_comp_items = 0
    if stage == 2:
        payload_b64, packaged_comp_files, packaged_comp_items = collect_stage1_components_payload(
            symbol,
            components_root=components_root,
        )

    script_src = (
        KERNEL_TEMPLATE
        .replace("__STAGE__", str(stage))
        .replace("__SLOT_ID__", slot_id)
        .replace("__ACCEL__", accel.upper())
        .replace("__STAGE_REPR__", repr(stage))
        .replace("__SLOT_ID_REPR__", repr(slot_id))
        .replace("__ACCEL_REPR__", repr(accel))
        .replace("__SYMBOL_REPR__", repr(symbol))
        .replace("__TASKS_REPR__", repr(tasks))
        .replace("__PAYLOAD_FILES_B64_REPR__", repr(payload_b64))
    )

    kdir = _stage_dir(stage, work_root=work_root) / slot_id
    kdir.mkdir(parents=True, exist_ok=True)
    code_file = _kernel_filename(stage)
    py_path = kdir / code_file
    meta_path = kdir / "kernel-metadata.json"

    meta: Dict[str, Any] = {
        "id": slug,
        "title": title,
        "code_file": code_file,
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
    py_compile.compile(str(py_path), doraise=True)
    _atomic_write_json(meta_path, meta)

    bundle = {
        "stage": stage,
        "slot": slot_id,
        "accel": accel,
        "machine_shape": machine_shape,
        "username": K1_USERNAME,
        "slug": slug,
        "title": title,
        "symbol": symbol,
        "modes": [str(t["mode"]) for t in tasks],
        "tasks": tasks,
        "datasets": datasets,
        "packaged_component_files": packaged_comp_files,
        "packaged_component_items": packaged_comp_items,
        "kdir": str(kdir),
        "py_file": str(py_path),
        "meta_file": str(meta_path),
        "meta": meta,
    }
    validate_slot_bundle(bundle, slot_spec=slot_spec)
    return bundle


def validate_slot_bundle(bundle: Mapping[str, Any], *, slot_spec: Mapping[str, Any]) -> None:
    stage = _parse_stage(int(bundle["stage"]))
    slot_id = str(bundle["slot"])
    meta = dict(bundle["meta"])
    py_path = Path(bundle["py_file"])
    code_txt = py_path.read_text(encoding="utf-8")
    ast.parse(code_txt)
    py_compile.compile(str(py_path), doraise=True)

    expected_code_file = _kernel_filename(stage)
    if meta.get("is_private") is not True:
        raise AssertionError(f"{slot_id}: is_private must be True")
    if meta.get("enable_internet") is not False:
        raise AssertionError(f"{slot_id}: enable_internet must be False")
    if meta.get("code_file") != expected_code_file:
        raise AssertionError(f"{slot_id}: code_file must be {expected_code_file}, got {meta.get('code_file')!r}")

    owner, tail = str(meta["id"]).split("/", 1)
    if owner != K1_USERNAME:
        raise AssertionError(f"{slot_id}: slug owner must be {K1_USERNAME}, got {owner!r}")
    if slugify(str(meta["title"])) != tail:
        raise AssertionError(
            f"{slot_id}: title {meta['title']!r} -> {slugify(str(meta['title']))!r} != {tail!r}"
        )
    if len(tail) > 50:
        raise AssertionError(f"{slot_id}: slug tail exceeds 50 chars: {tail!r}")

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
    else:
        raise AssertionError(f"{slot_id}: invalid accel {accel!r}")

    ds = list(meta.get("dataset_sources") or [])
    expected_ds = list(slot_spec["datasets"])
    if ds != expected_ds:
        raise AssertionError(f"{slot_id}: dataset_sources mismatch {ds} != {expected_ds}")
    for d in ds:
        if not DATASET_SLUG_RE.match(d):
            raise AssertionError(f"{slot_id}: invalid dataset slug format {d!r}")

    if "rglob(" not in code_txt:
        raise AssertionError(f"{slot_id}: {expected_code_file} must resolve /kaggle/input via rglob")
    if "index_specialist_miner.py" not in code_txt:
        raise AssertionError(f"{slot_id}: {expected_code_file} must locate index_specialist_miner.py")
    if "slot_summary.json" not in code_txt:
        raise AssertionError(f"{slot_id}: {expected_code_file} must write slot_summary.json")
    if stage == 2 and "--comp-dirs" not in code_txt:
        raise AssertionError(f"{slot_id}: Stage 2 runner must pass --comp-dirs")

    for label, text in (("kernel-metadata", json.dumps(meta)), (expected_code_file, code_txt)):
        _assert_no_excluded_tokens(text, f"{slot_id}:{label}")


def _save_dispatch_manifest(
    stage: int,
    bundles: Sequence[Mapping[str, Any]],
    *,
    mode: str,
    partial: bool = False,
    work_root: Optional[Path] = None,
) -> Path:
    s = _parse_stage(stage)
    mpath = _manifest_path(s, work_root=work_root)
    slot_order = [str(sp["slot"]) for sp in STAGE_SLOT_DEFINITIONS[s]]
    existing_by_slot: Dict[str, Dict[str, Any]] = {}
    if partial and mpath.exists():
        try:
            prev = json.loads(mpath.read_text(encoding="utf-8"))
            for row in prev.get("slots", []):
                if isinstance(row, dict) and row.get("slot"):
                    existing_by_slot[str(row["slot"])] = row
        except Exception:
            pass

    for b in bundles:
        existing_by_slot[str(b["slot"])] = {
            "stage": s,
            "slot": b["slot"],
            "accel": b["accel"],
            "machine_shape": b.get("machine_shape"),
            "username": K1_USERNAME,
            "slug": b["slug"],
            "title": b["title"],
            "symbol": b["symbol"],
            "modes": b["modes"],
            "datasets": b["datasets"],
            "packaged_component_files": b.get("packaged_component_files", []),
            "packaged_component_items": int(b.get("packaged_component_items", 0) or 0),
            "kdir": b["kdir"],
            "push_rc": b.get("push_rc"),
            "push_out": b.get("push_out"),
            "pushed_at_utc": b.get("pushed_at_utc"),
        }

    ordered = [existing_by_slot[sid] for sid in slot_order if sid in existing_by_slot]
    payload = {
        "wave_id": f"new3_ix_specialist_s{s}",
        "stage": s,
        "account_iid": K1_IID,
        "account_username": K1_USERNAME,
        "mode": mode,
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "slots": ordered,
    }
    _atomic_write_json(mpath, payload)
    return mpath


def _load_dispatch_manifest(
    stage: int,
    slots_filter: str = "",
    *,
    work_root: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    s = _parse_stage(stage)
    mpath = _manifest_path(s, work_root=work_root)
    if mpath.exists():
        data = json.loads(mpath.read_text(encoding="utf-8"))
        rows = list(data.get("slots", []))
    else:
        sdir = _stage_dir(s, work_root=work_root)
        rows = [
            {
                "stage": s,
                "slot": sp["slot"],
                "accel": sp["accel"],
                "machine_shape": sp.get("machine_shape"),
                "username": K1_USERNAME,
                "slug": sp["slug"],
                "title": sp["title"],
                "symbol": sp["symbol"],
                "modes": [str(t["mode"]) for t in sp["tasks"]],
                "datasets": list(sp["datasets"]),
                "kdir": str(sdir / str(sp["slot"])),
            }
            for sp in STAGE_SLOT_DEFINITIONS[s]
        ]

    if slots_filter and slots_filter.strip():
        want = {tok.strip() for tok in slots_filter.split(",") if tok.strip()}
        rows = [r for r in rows if str(r.get("slot")) in want]
    return rows


# ---------------------------------------------------------------------------
# Commands: --dry-run, --push, --status, --harvest
# ---------------------------------------------------------------------------
def cmd_dry_run(stage: int, *, slots_filter: str = "") -> List[Dict[str, Any]]:
    s = _parse_stage(stage)
    k1_info = _assert_k1_only_auth()
    specs = _filter_slot_specs(s, slots_filter)

    print(f"=== NEW-3 IX SPECIALIST K1 STAGE {s} DRY-RUN ===", flush=True)
    print(f"[AUTH] K1={k1_info['username']} (iid={K1_IID})", flush=True)

    bundles: List[Dict[str, Any]] = []
    for sp in specs:
        b = build_slot_bundle(sp)
        bundles.append(b)
        extra = ""
        if s == 2:
            extra = (
                f" | comps_files={len(b['packaged_component_files'])}"
                f" comps_items={b['packaged_component_items']}"
            )
            if not b["packaged_component_files"]:
                print(
                    f"  [WARN {b['slot']}] 0 Stage 1 *_disc_components.json found under "
                    f"{STAGE1_COMPONENTS_DIR / b['symbol']}; run --stage 1 --harvest before --stage 2 --push.",
                    flush=True,
                )
        print(
            f"[DRY-RUN OK] {b['slot']:<22} | accel={b['accel'].upper():<3} "
            f"shape={str(b['machine_shape'] or 'CPU'):<13} | sym={b['symbol']:<5} | "
            f"modes={','.join(b['modes'])}{extra} | slug={b['slug']}",
            flush=True,
        )
        for ds in b["datasets"]:
            print(f"    dataset_ok: {ds}", flush=True)

    mp = _save_dispatch_manifest(s, bundles, mode="dry_run", partial=bool(slots_filter.strip()))
    print(f"[MANIFEST] {mp}", flush=True)
    return bundles


def cmd_push(stage: int, *, skip_sync: bool = False, slots_filter: str = "") -> List[Dict[str, Any]]:
    s = _parse_stage(stage)
    _assert_k1_only_auth()
    specs = _filter_slot_specs(s, slots_filter)

    bundles = [build_slot_bundle(sp) for sp in specs]
    if s == 2:
        missing = [
            f"{b['slot']} ({STAGE1_COMPONENTS_DIR / b['symbol']})"
            for b in bundles
            if not b["packaged_component_files"]
        ]
        if missing:
            raise FileNotFoundError(
                "Stage 2 requires harvested Stage 1 *_disc_components.json files; missing for: "
                + ", ".join(missing)
            )

    if not skip_sync:
        print(f"[SYNC] Syncing code to K1 ({K1_USERNAME})...", flush=True)
        rc = sync_all_accounts([K1_IID])
        if rc != 0:
            raise RuntimeError(f"sync_all_accounts([{K1_IID}]) failed with rc={rc}")

    for idx, b in enumerate(bundles):
        if idx > 0:
            print(f"  [PACE] Waiting {int(PUSH_PACE_SEC)}s before pushing next K1 slot...", flush=True)
            time.sleep(PUSH_PACE_SEC)

        rc = -1
        out = ""
        for att in range(3):
            res = run_kaggle_cli(K1_IID, ["kernels", "push", "-p", str(b["kdir"])], check=False, capture_output=True)
            rc = int(res.returncode)
            out = "\n".join(x.strip() for x in (res.stdout, res.stderr) if x and x.strip())
            out_l = out.lower()
            if rc == 0 and "successfully pushed" in out_l:
                break
            if att < 2 and any(
                tok in out_l
                for tok in ("429", "connection aborted", "jsondecodeerror", "502", "503", "504", "timed out")
            ):
                wait_s = 15.0 * (att + 1)
                print(
                    f"  [RETRY {b['slot']}] transient push error (attempt {att + 1}/3); sleeping {wait_s:.0f}s...",
                    flush=True,
                )
                time.sleep(wait_s)
                continue
            break

        b["push_rc"] = rc
        b["push_out"] = out
        b["pushed_at_utc"] = datetime.now(timezone.utc).isoformat()
        print(f"[PUSH {b['slot']}] rc={rc} | {out}", flush=True)
        if rc != 0 or "successfully pushed" not in out.lower():
            _save_dispatch_manifest(s, bundles, mode="partial_push_error", partial=bool(slots_filter.strip()))
            raise RuntimeError(f"Push failed for {b['slot']}: {out}")

    mp = _save_dispatch_manifest(s, bundles, mode="pushed", partial=bool(slots_filter.strip()))
    print(f"[NEW3-IX STAGE {s} PUSHED] {len(bundles)}/{len(STAGE_SLOT_DEFINITIONS[s])} K1 slots -> {mp}", flush=True)
    return bundles


def cmd_status(stage: int, *, slots_filter: str = "") -> List[Dict[str, Any]]:
    s = _parse_stage(stage)
    _assert_k1_only_auth()
    items = _load_dispatch_manifest(s, slots_filter=slots_filter)
    rows: List[Dict[str, Any]] = []
    print(f"\n=== K1 NEW-3 IX SPECIALIST STAGE {s} STATUS ===", flush=True)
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
                f"  {it['slot']:<22} | {str(it['accel']).upper():<3} | {st_str:<28} | fail={fm!r}",
                flush=True,
            )
            time.sleep(0.25)
    return rows


def _verify_and_promote_py(code_str: str, dest_py: Path) -> Tuple[bool, str]:
    if not isinstance(code_str, str) or not code_str.strip():
        return False, "empty code"
    _assert_safe_filename(dest_py.name)
    _assert_no_excluded_tokens(code_str, dest_py.name)
    try:
        ast.parse(code_str)
    except SyntaxError as exc:
        return False, f"SyntaxError: {exc}"

    tmp_py = dest_py.with_name(f".check_{dest_py.name}.{os.getpid()}.{threading.get_ident()}.py")
    tmp_pyc = tmp_py.with_suffix(".pyc")
    try:
        tmp_py.parent.mkdir(parents=True, exist_ok=True)
        tmp_py.write_text(code_str, encoding="utf-8")
        py_compile.compile(str(tmp_py), cfile=str(tmp_pyc), doraise=True)
    except Exception as exc:
        tmp_py.unlink(missing_ok=True)
        return False, f"PyCompileError: {exc}"
    finally:
        tmp_pyc.unlink(missing_ok=True)
    os.replace(tmp_py, dest_py)
    py_compile.compile(str(dest_py), doraise=True)
    return True, ""


def _download_slot_output(slug: str, dl_dir: Path) -> Tuple[int, str]:
    tmp_dl = dl_dir.with_name(f".{dl_dir.name}.tmp.{os.getpid()}")
    if tmp_dl.exists():
        shutil.rmtree(tmp_dl, ignore_errors=True)
    tmp_dl.mkdir(parents=True, exist_ok=True)

    rc = -1
    out = ""
    for att in range(3):
        res = run_kaggle_cli(K1_IID, ["kernels", "output", slug, "-p", str(tmp_dl)], check=False, capture_output=True)
        rc = int(res.returncode)
        out = "\n".join(x.strip() for x in (res.stdout, res.stderr) if x and x.strip())
        if rc == 0:
            break
        if att < 2 and any(tok in out.lower() for tok in ("429", "502", "503", "504", "timed out", "connection")):
            time.sleep(10.0 * (att + 1))
            continue
        break

    if rc == 0:
        if dl_dir.exists():
            shutil.rmtree(dl_dir, ignore_errors=True)
        tmp_dl.replace(dl_dir)
    else:
        shutil.rmtree(tmp_dl, ignore_errors=True)
    return rc, out


def cmd_harvest(stage: int, *, slots_filter: str = "") -> Dict[str, Any]:
    s = _parse_stage(stage)
    _assert_k1_only_auth()
    items = _load_dispatch_manifest(s, slots_filter=slots_filter)

    stage_harvest_dir = HARVEST_DIR / f"stage{s}"
    stage_harvest_dir.mkdir(parents=True, exist_ok=True)
    V52_WAVE_REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    cert_by_symbol: Dict[str, int] = {sym: 0 for sym in ALLOWED_SYMBOLS}
    promoted_by_symbol: Dict[str, int] = {sym: 0 for sym in ALLOWED_SYMBOLS}
    comp_files_by_symbol: Dict[str, int] = {sym: 0 for sym in ALLOWED_SYMBOLS}
    comp_items_by_symbol: Dict[str, int] = {sym: 0 for sym in ALLOWED_SYMBOLS}
    seen_cids: set[str] = set()
    slot_audits: List[Dict[str, Any]] = []
    syntax_failures: List[Dict[str, str]] = []
    report_count = 0

    for it in items:
        slot = str(it["slot"])
        slug = str(it["slug"])
        slot_sym = _assert_allowed_symbol(str(it["symbol"]))
        dl_dir = stage_harvest_dir / slot

        rc, out = _download_slot_output(slug, dl_dir)
        print(f"[HARVEST DL S{s} {slot}] rc={rc} | {out[:160]}", flush=True)
        if rc != 0 and not dl_dir.exists():
            slot_audits.append({"slot": slot, "symbol": slot_sym, "download_rc": rc, "summary_found": False})
            continue

        sum_p = dl_dir / "slot_summary.json"
        if not sum_p.is_file():
            sum_p = next(dl_dir.rglob("slot_summary.json"), sum_p)
        if sum_p.is_file():
            try:
                sdata = json.loads(sum_p.read_text(encoding="utf-8"))
                modes_list = list(sdata.get("modes") or [])
                ok_modes = [m["mode"] for m in modes_list if m.get("status") == "ok"]
                err_modes = [m for m in modes_list if m.get("status") != "ok"]
                slot_audits.append({
                    "slot": slot,
                    "symbol": slot_sym,
                    "download_rc": rc,
                    "summary_found": True,
                    "ok_modes": ok_modes,
                    "failed_modes": [{"mode": m.get("mode"), "rc": m.get("returncode"), "error": m.get("error", "")[-300:]} for m in err_modes],
                })
                print(
                    f"  [AUDIT {slot}] ok={len(ok_modes)}/{len(modes_list)} failed={len(err_modes)}",
                    flush=True,
                )
                for em in err_modes:
                    tail = str(em.get("error") or "").splitlines()[-1:] or [""]
                    print(f"    [MODE FAIL {em.get('mode')}] rc={em.get('returncode')} | {tail[0][:160]}", flush=True)
            except Exception as exc:
                slot_audits.append({"slot": slot, "symbol": slot_sym, "download_rc": rc, "summary_error": str(exc)})
        else:
            slot_audits.append({"slot": slot, "symbol": slot_sym, "download_rc": rc, "summary_found": False})

        if s == 1:
            comp_dst_dir = STAGE1_COMPONENTS_DIR / slot_sym
            comp_dst_dir.mkdir(parents=True, exist_ok=True)
            for comp_p in sorted(dl_dir.rglob("*_disc_components.json")):
                if not comp_p.is_file():
                    continue
                _assert_safe_filename(comp_p.name)
                raw_txt = comp_p.read_text(encoding="utf-8")
                _assert_no_excluded_tokens(raw_txt, str(comp_p))
                comp_list = json.loads(raw_txt)
                _atomic_write_text(comp_dst_dir / comp_p.name, raw_txt)
                comp_files_by_symbol[slot_sym] += 1
                comp_items_by_symbol[slot_sym] += len(comp_list) if isinstance(comp_list, list) else 0

        for rpt in sorted(dl_dir.rglob("*_report.json")):
            raw_rpt = rpt.read_text(encoding="utf-8")
            _assert_no_excluded_tokens(raw_rpt, str(rpt))
            data = json.loads(raw_rpt)
            sym = _assert_allowed_symbol(str(data.get("symbol") or slot_sym))
            dest_rpt = V52_WAVE_REPORTS_DIR / rpt.name
            _atomic_write_json(dest_rpt, data)
            report_count += 1

            for fin in data.get("finalists", []) or []:
                if not isinstance(fin, dict) or fin.get("holdout_tier") not in CERTIFIED_TIERS:
                    continue
                cid = str(fin.get("candidate_id") or fin.get("strategy_id") or "").strip()
                if not cid or cid in seen_cids:
                    continue
                seen_cids.add(cid)
                cert_by_symbol[sym] = cert_by_symbol.get(sym, 0) + 1

                code_str = fin.get("code_str")
                if not code_str:
                    py_matches = sorted(dl_dir.rglob(f"{cid}.py")) or sorted(dl_dir.rglob(f"*{cid}*.py"))
                    if py_matches:
                        code_str = py_matches[0].read_text(encoding="utf-8")

                strat_dir = V52_STRATEGIES_DIR / sym
                strat_dir.mkdir(parents=True, exist_ok=True)
                dest_py = strat_dir / f"{cid}.py"
                ok_py, err_py = _verify_and_promote_py(code_str or "", dest_py)
                if ok_py:
                    promoted_by_symbol[sym] = promoted_by_symbol.get(sym, 0) + 1
                else:
                    syntax_failures.append({"slot": slot, "symbol": sym, "candidate_id": cid, "reason": err_py})

    total_cert = sum(cert_by_symbol.values())
    total_promoted = sum(promoted_by_symbol.values())
    summary = {
        "stage": s,
        "harvested_at_utc": datetime.now(timezone.utc).isoformat(),
        "reports": report_count,
        "certified_by_symbol": cert_by_symbol,
        "promoted_by_symbol": promoted_by_symbol,
        "total_certified": total_cert,
        "total_promoted": total_promoted,
        "component_files_by_symbol": comp_files_by_symbol,
        "component_items_by_symbol": comp_items_by_symbol,
        "syntax_failures": syntax_failures,
        "slot_audits": slot_audits,
    }
    _atomic_write_json(WORK_ROOT / f"harvest_stage{s}_summary.json", summary)

    print(f"\n=== NEW-3 IX SPECIALIST STAGE {s} HARVEST SUMMARY ===", flush=True)
    print(f"  Reports copied to {V52_WAVE_REPORTS_DIR}: {report_count}", flush=True)
    for sym in sorted(ALLOWED_SYMBOLS):
        comp_msg = (
            f" | comp_files={comp_files_by_symbol[sym]} comp_items={comp_items_by_symbol[sym]}"
            if s == 1
            else ""
        )
        print(
            f"  {sym:<8}: certified={cert_by_symbol[sym]:>2} | promoted_py={promoted_by_symbol[sym]:>2}{comp_msg}",
            flush=True,
        )
    print(
        f"  TOTAL   : certified={total_cert} | promoted_py={total_promoted} | py_failures={len(syntax_failures)}",
        flush=True,
    )
    return summary


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------
def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="K1 4-Slot Equity Index Specialist & Composite Wave (JP225, STX50) Dispatcher & Harvester."
    )
    ap.add_argument(
        "--stage",
        type=int,
        choices=VALID_STAGES,
        default=1,
        help="Wave stage: 1 (12 specialist & micro modes) or 2 (ix_robust_comp[_v2] + ix_super_comp).",
    )
    ap.add_argument("--dry-run", action="store_true", help="Stage 4 K1 slot bundles and verify metadata/AST without pushing.")
    ap.add_argument("--push", action="store_true", help="Sync code to K1 (unless --skip-sync) and push the 4 K1 kernels.")
    ap.add_argument("--skip-sync", action="store_true", help="Skip code sync to K1 before --push.")
    ap.add_argument("--status", action="store_true", help="Check live Kaggle K1 kernel statuses for the selected stage.")
    ap.add_argument("--harvest", action="store_true", help="Download K1 outputs, copy reports/components, and promote certified strategies.")
    ap.add_argument("--slots", default="", help="Optional comma-separated subset of slot IDs for the selected stage.")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    stage = _parse_stage(args.stage)

    if args.dry_run:
        cmd_dry_run(stage, slots_filter=args.slots)
        return 0
    if args.push:
        cmd_push(stage, skip_sync=bool(args.skip_sync), slots_filter=args.slots)
        return 0
    if args.status:
        cmd_status(stage, slots_filter=args.slots)
        return 0
    if args.harvest:
        cmd_harvest(stage, slots_filter=args.slots)
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
