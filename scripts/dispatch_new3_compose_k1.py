#!/usr/bin/env python3
"""
New-3 Indices (GER40, STX50, JP225) K1 Compose 4-Slot Dispatcher & Harvester
(`scripts/dispatch_new3_compose_k1.py`)
=============================================================================
Merges `top_positive_components` from the 12 harvested 125-method reports under
`scratch/new3_125_k1/harvest/*/*/*_report.json` and stages, validates, pushes,
monitors, and harvests 4 concurrent `K1` (`devchaudharyyyy`) Kaggle kernels:

  1. `n3_comp_cpu_ger40`   (CPU):               GER40 -> --compose (c01_10) + --compose-v2 (c01_v2_10)
  2. `n3_comp_tpu_stx50`   (TPU TpuV5E8):       STX50 -> --compose (c01_10) + --compose-v2 (c01_v2_10)
  3. `n3_comp_gpu1_jp225`  (GPU NvidiaTeslaT4): JP225 -> --compose (c01_10) + --compose-v2 (c01_v2_10)
  4. `n3_comp_gpu2_triad`  (GPU NvidiaTeslaT4): GER40,STX50,JP225 -> --compose-triad (risk_usd=75.0)

Safety & Governance:
  - Strictly K1 (`iid == 1`, `devchaudharyyyy`) ONLY.
  - Enforces `"is_private": true` and `"enable_internet": false`.
  - Zero forbidden/excluded symbol tokens anywhere in the dispatcher,
    staged `kernel-metadata.json`, or generated `run_n3_comp.py`.

Usage (PowerShell 5.1, OPENBLAS_NUM_THREADS=1):
  .venv\\Scripts\\python.exe -u scripts/dispatch_new3_compose_k1.py --dry-run
  .venv\\Scripts\\python.exe -u scripts/dispatch_new3_compose_k1.py --push [--skip-sync]
  .venv\\Scripts\\python.exe -u scripts/dispatch_new3_compose_k1.py --status
  .venv\\Scripts\\python.exe -u scripts/dispatch_new3_compose_k1.py --harvest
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

SOURCE_HARVEST_DIR: Path = ROOT_DIR / "scratch" / "new3_125_k1" / "harvest"
STAGE_ROOT: Path = ROOT_DIR / "scratch" / "new3_compose_k1"
HARVEST_DIR: Path = STAGE_ROOT / "harvest"
DISPATCH_MANIFEST_PATH: Path = STAGE_ROOT / "dispatch_new3_compose_manifest.json"

V52_DIR: Path = ROOT_DIR / "v5.2"
V52_WAVE_REPORTS_DIR: Path = V52_DIR / "wave_reports"
V52_STRATEGIES_DIR: Path = V52_DIR / "strategies"

ALLOWED_NEW3_SYMBOLS: Tuple[str, ...] = ("GER40", "STX50", "JP225")

MACRO_DATASETS: Dict[str, str] = {
    "GER40": f"{MACRO_HUB_USER}/trd-10yr-macro-ger40",
    "STX50": f"{MACRO_HUB_USER}/trd-10yr-macro-stx50",
    "JP225": f"{MACRO_HUB_USER}/trd-10yr-macro-jp225",
}
CODE_SYNC_DATASET: str = f"{K1_USERNAME}/{CODE_SYNC_SLUG}"

SLOT_ORDER: Tuple[str, ...] = (
    "n3_comp_cpu_ger40",
    "n3_comp_tpu_stx50",
    "n3_comp_gpu1_jp225",
    "n3_comp_gpu2_triad",
)

SLOT_DEFINITIONS: Tuple[Dict[str, Any], ...] = (
    {
        "slot": "n3_comp_cpu_ger40",
        "accel": "cpu",
        "machine_shape": None,
        "slug": f"{K1_USERNAME}/trd-k1-n3-comp-cpu-ger40",
        "title": "TRD K1 N3 Comp CPU GER40",
        "symbols": ("GER40",),
        "modes": ("compose", "compose_v2"),
        "max_holdout_finalists": 10,
        "target_risk_usd": 0.0,
        "datasets": (MACRO_DATASETS["GER40"], CODE_SYNC_DATASET),
    },
    {
        "slot": "n3_comp_tpu_stx50",
        "accel": "tpu",
        "machine_shape": "TpuV5E8",
        "slug": f"{K1_USERNAME}/trd-k1-n3-comp-tpu-stx50",
        "title": "TRD K1 N3 Comp TPU STX50",
        "symbols": ("STX50",),
        "modes": ("compose", "compose_v2"),
        "max_holdout_finalists": 10,
        "target_risk_usd": 0.0,
        "datasets": (MACRO_DATASETS["STX50"], CODE_SYNC_DATASET),
    },
    {
        "slot": "n3_comp_gpu1_jp225",
        "accel": "gpu",
        "machine_shape": "NvidiaTeslaT4",
        "slug": f"{K1_USERNAME}/trd-k1-n3-comp-gpu1-jp225",
        "title": "TRD K1 N3 Comp GPU1 JP225",
        "symbols": ("JP225",),
        "modes": ("compose", "compose_v2"),
        "max_holdout_finalists": 10,
        "target_risk_usd": 0.0,
        "datasets": (MACRO_DATASETS["JP225"], CODE_SYNC_DATASET),
    },
    {
        "slot": "n3_comp_gpu2_triad",
        "accel": "gpu",
        "machine_shape": "NvidiaTeslaT4",
        "slug": f"{K1_USERNAME}/trd-k1-n3-comp-gpu2-triad",
        "title": "TRD K1 N3 Comp GPU2 Triad",
        "symbols": ALLOWED_NEW3_SYMBOLS,
        "modes": ("compose_triad",),
        "max_holdout_finalists": 10,
        "target_risk_usd": 75.0,
        "datasets": (
            MACRO_DATASETS["GER40"],
            MACRO_DATASETS["STX50"],
            MACRO_DATASETS["JP225"],
            CODE_SYNC_DATASET,
        ),
    },
)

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
    if sym not in ALLOWED_NEW3_SYMBOLS:
        raise AssertionError(f"Symbol {sym!r} is outside allow-listed {ALLOWED_NEW3_SYMBOLS}")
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


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = path.with_name(f".{path.name}.tmp.{os.getpid()}.{threading.get_ident()}")
    tmp_p.write_text(text, encoding="utf-8")
    os.replace(tmp_p, path)


def _atomic_write_json(path: Path, payload: Any) -> None:
    _atomic_write_text(path, json.dumps(payload, indent=2))


# ---------------------------------------------------------------------------
# Component Merger (12 Harvested 125-Method Reports -> Per-Symbol Deduplicated)
# ---------------------------------------------------------------------------
def merge_harvested_components(
    source_dir: Optional[Path] = None,
) -> Dict[str, List[Dict[str, Any]]]:
    """
    Scans `scratch/new3_125_k1/harvest/*/*/*_report.json` and collects all
    `top_positive_components` per symbol, deduplicating by `candidate_id`
    (falling back to `(family, tf, str(params))`) while keeping full dicts intact.
    """
    sdir = source_dir if source_dir is not None else SOURCE_HARVEST_DIR
    report_files = sorted(sdir.glob("*/*/*_report.json"))
    if not report_files:
        raise FileNotFoundError(f"No harvested *_report.json files found under {sdir}")

    merged: Dict[str, List[Dict[str, Any]]] = {sym: [] for sym in ALLOWED_NEW3_SYMBOLS}
    seen_keys: Dict[str, set[Tuple[str, ...]]] = {sym: set() for sym in ALLOWED_NEW3_SYMBOLS}

    for rpt_path in report_files:
        data = json.loads(rpt_path.read_text(encoding="utf-8"))
        rpt_sym = str(data.get("symbol", "")).strip().upper()
        for comp in data.get("top_positive_components", []) or []:
            if not isinstance(comp, dict):
                continue
            sym = _assert_allowed_symbol(str(comp.get("symbol") or rpt_sym))
            cid = comp.get("candidate_id")
            if cid is not None and str(cid).strip():
                dedup_key: Tuple[str, ...] = ("cid", str(cid).strip())
            else:
                dedup_key = (
                    "ft",
                    str(comp.get("family", "")),
                    str(comp.get("tf", "")),
                    str(comp.get("params", {})),
                )
            if dedup_key in seen_keys[sym]:
                continue
            seen_keys[sym].add(dedup_key)
            merged[sym].append(dict(comp))

    for sym in ALLOWED_NEW3_SYMBOLS:
        if not merged[sym]:
            raise ValueError(f"Merged 0 top_positive_components for {sym} from {sdir}")
    return merged


def _encode_components_b64(components: Sequence[Mapping[str, Any]]) -> str:
    raw = json.dumps(list(components), separators=(",", ":")).encode("utf-8")
    _assert_no_excluded_tokens(raw.decode("utf-8"), "merged components JSON")
    return base64.b64encode(zlib.compress(raw, level=9)).decode("ascii")


# ---------------------------------------------------------------------------
# Kaggle Kernel Template (`run_n3_comp.py`)
# ---------------------------------------------------------------------------
KERNEL_TEMPLATE = '''#!/usr/bin/env python3
"""TRD K1 New-3 Indices Compose Wave: __SLOT_ID__ (__ACCEL__)"""
from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("PYTHONUNBUFFERED", "1")

import base64
import json
from pathlib import Path
import shutil
import subprocess
import sys
import zlib

SLOT_ID = __SLOT_ID_REPR__
ACCEL = __ACCEL_REPR__
SYMBOLS = __SYMBOLS_REPR__
MODES = __MODES_REPR__
MAX_HOLDOUT_FINALISTS = __MAX_HOLDOUT_FINALISTS_REPR__
TARGET_RISK_USD = __TARGET_RISK_USD_REPR__
COMPONENTS_ZLIB_B64 = __COMPONENTS_ZLIB_B64_REPR__
CERTIFIED_TIERS = ("STRICT_DEPLOYABLE", "HIGH_FREQ_EXCEPTION", "PORTFOLIO_COMPONENT")


def _locate_code_sync(k_in: Path) -> Path:
    for p in sorted(k_in.rglob("symbol_miner_10yr.py")):
        if p.is_file() and p.parent.name == "ta_edge_sop":
            return p.parent.parent
    raise FileNotFoundError("Could not find ta_edge_sop/symbol_miner_10yr.py under /kaggle/input")


def _locate_symbol_dir(k_in: Path, sym: str) -> Path:
    sym_u = sym.strip().upper()
    target_name = f"{sym_u}_disc_m15.parquet"
    for pq in sorted(k_in.rglob(target_name)):
        if pq.is_file():
            return pq.parent
    for pq in sorted(k_in.rglob("*_disc_m15.parquet")):
        if pq.is_file() and pq.name.upper() == target_name:
            return pq.parent
    raise FileNotFoundError(f"Could not find {target_name} under /kaggle/input")


def _materialize_components(sym: str, comp_dir: Path) -> Path:
    b64_payload = COMPONENTS_ZLIB_B64[sym]
    raw_bytes = zlib.decompress(base64.b64decode(b64_payload.encode("ascii")))
    comps = json.loads(raw_bytes.decode("utf-8"))
    comp_dir.mkdir(parents=True, exist_ok=True)
    comp_path = comp_dir / f"components_{sym}.json"
    comp_path.write_bytes(raw_bytes)
    print(f"[COMPONENTS] {sym}: materialized {len(comps)} components -> {comp_path}", flush=True)
    return comp_path


def _export_certified_candidates(out_dir: Path) -> int:
    cert_total = 0
    for rpt_path in sorted(out_dir.glob("*_report.json")):
        try:
            data = json.loads(rpt_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        for fin in data.get("finalists", []):
            if fin.get("holdout_tier") in CERTIFIED_TIERS:
                cert_total += 1
                cid = str(fin.get("candidate_id", "unknown"))
                code = fin.get("code_str")
                dest = out_dir / f"{cid}.py"
                if code and not dest.exists():
                    dest.write_text(code, encoding="utf-8")
    return cert_total


def _build_mode_cmd(sym: str, mode: str, comp_path: Path, out_dir: Path) -> list[str]:
    base = [
        sys.executable,
        "-u",
        "-m",
        "ta_edge_sop.symbol_miner_10yr",
        "--symbol",
        sym,
    ]
    if mode == "compose":
        return base + [
            "--family",
            "C01",
            "--compose",
            "--components-file",
            str(comp_path),
            "--max-holdout-finalists",
            str(MAX_HOLDOUT_FINALISTS),
            "--report-key",
            "c01_10",
            "--workers",
            "4",
            "--out-dir",
            str(out_dir),
        ]
    if mode == "compose_v2":
        return base + [
            "--family",
            "C01_V2",
            "--compose-v2",
            "--components-file",
            str(comp_path),
            "--max-holdout-finalists",
            str(MAX_HOLDOUT_FINALISTS),
            "--report-key",
            "c01_v2_10",
            "--workers",
            "4",
            "--out-dir",
            str(out_dir),
        ]
    if mode == "compose_triad":
        return base + [
            "--family",
            "C01_TRIAD",
            "--compose-triad",
            "--components-file",
            str(comp_path),
            "--max-holdout-finalists",
            str(MAX_HOLDOUT_FINALISTS),
            "--target-risk-usd",
            str(TARGET_RISK_USD),
            "--workers",
            "4",
            "--out-dir",
            str(out_dir),
        ]
    raise ValueError(f"Unsupported compose mode: {mode!r}")


def main() -> int:
    k_in = Path("/kaggle/input")
    work_out = Path("/kaggle/working")
    work_out.mkdir(parents=True, exist_ok=True)

    code_src = _locate_code_sync(k_in)
    work_repo = Path("/tmp/repo")
    if work_repo.exists():
        shutil.rmtree(work_repo, ignore_errors=True)
    shutil.copytree(code_src, work_repo)

    ticks_root = Path("/tmp/ticks_10yr")
    ticks_root.mkdir(parents=True, exist_ok=True)
    for sym in SYMBOLS:
        sym_dir = _locate_symbol_dir(k_in, sym)
        lp = ticks_root / sym
        if lp.is_symlink() or lp.exists():
            if lp.is_symlink() or lp.is_file():
                lp.unlink()
            else:
                shutil.rmtree(lp, ignore_errors=True)
        lp.symlink_to(sym_dir, target_is_directory=True)
        print(f"[SYMLINK] {sym} -> {sym_dir} (via {lp})", flush=True)

    comp_root = Path("/tmp/compose_components")
    comp_files = {sym: _materialize_components(sym, comp_root) for sym in SYMBOLS}

    os.chdir(work_repo)
    sys.path.insert(0, str(work_repo))
    env = os.environ.copy()
    env["PYTHONPATH"] = str(work_repo)
    env["PYTHONUNBUFFERED"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    env["TRD_10YR_VAULT_DIR"] = str(ticks_root)

    print(
        f"[KERNEL {SLOT_ID}] accel={ACCEL} code_src={code_src} symbols={SYMBOLS} modes={MODES}",
        flush=True,
    )

    cert_total = 0
    for sym in SYMBOLS:
        out_dir = work_out / f"{sym}_{SLOT_ID}"
        out_dir.mkdir(parents=True, exist_ok=True)
        for mode in MODES:
            cmd = _build_mode_cmd(sym, mode, comp_files[sym], out_dir)
            print(f"[RUN] sym={sym} slot={SLOT_ID} mode={mode} cmd={' '.join(cmd)}", flush=True)
            subprocess.run(cmd, check=True, env=env)
        cert_total += _export_certified_candidates(out_dir)

    print(f"[KERNEL DONE {SLOT_ID}] certified_exported={cert_total}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''


# ---------------------------------------------------------------------------
# Slot Staging, Validation & Manifest Helpers
# ---------------------------------------------------------------------------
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


def build_slot_bundle(
    slot_spec: Mapping[str, Any],
    merged_components: Mapping[str, Sequence[Mapping[str, Any]]],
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
    modes = tuple(str(m) for m in slot_spec["modes"])
    max_holdout_finalists = int(slot_spec["max_holdout_finalists"])
    target_risk_usd = float(slot_spec["target_risk_usd"])
    datasets = list(slot_spec["datasets"])

    comp_counts = {sym: len(merged_components[sym]) for sym in symbols}
    comp_b64_map = {sym: _encode_components_b64(merged_components[sym]) for sym in symbols}

    script_src = (
        KERNEL_TEMPLATE
        .replace("__SLOT_ID__", slot_id)
        .replace("__ACCEL__", accel.upper())
        .replace("__SLOT_ID_REPR__", repr(slot_id))
        .replace("__ACCEL_REPR__", repr(accel))
        .replace("__SYMBOLS_REPR__", repr(symbols))
        .replace("__MODES_REPR__", repr(modes))
        .replace("__MAX_HOLDOUT_FINALISTS_REPR__", repr(max_holdout_finalists))
        .replace("__TARGET_RISK_USD_REPR__", repr(target_risk_usd))
        .replace("__COMPONENTS_ZLIB_B64_REPR__", repr(comp_b64_map))
    )

    sroot = stage_root if stage_root is not None else STAGE_ROOT
    kdir = sroot / slot_id
    kdir.mkdir(parents=True, exist_ok=True)
    py_path = kdir / "run_n3_comp.py"
    meta_path = kdir / "kernel-metadata.json"

    meta: Dict[str, Any] = {
        "id": slug,
        "title": title,
        "code_file": "run_n3_comp.py",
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

    bundle = {
        "slot": slot_id,
        "accel": accel,
        "machine_shape": machine_shape,
        "username": K1_USERNAME,
        "slug": slug,
        "title": title,
        "symbols": list(symbols),
        "modes": list(modes),
        "component_counts": comp_counts,
        "datasets": datasets,
        "kdir": str(kdir),
        "py_file": str(py_path),
        "meta_file": str(meta_path),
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
    if meta.get("code_file") != "run_n3_comp.py":
        raise AssertionError(f"{slot_id}: code_file must be run_n3_comp.py")

    owner, tail = str(meta["id"]).split("/", 1)
    if owner != K1_USERNAME:
        raise AssertionError(f"{slot_id}: slug owner must be {K1_USERNAME}, got {owner!r}")
    if slugify(str(meta["title"])) != tail:
        raise AssertionError(
            f"{slot_id}: title {meta['title']!r} -> {slugify(str(meta['title']))!r} != {tail!r}"
        )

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
        raise AssertionError(f"{slot_id}: run_n3_comp.py must resolve /kaggle/input via rglob")
    if "TRD_10YR_VAULT_DIR" not in code_txt:
        raise AssertionError(f"{slot_id}: run_n3_comp.py must set TRD_10YR_VAULT_DIR")

    for label, text in (("kernel-metadata", json.dumps(meta)), ("run_n3_comp.py", code_txt)):
        _assert_no_excluded_tokens(text, f"{slot_id}:{label}")


def _save_dispatch_manifest(
    bundles: Sequence[Mapping[str, Any]],
    *,
    mode: str,
    partial: bool = False,
    stage_root: Optional[Path] = None,
) -> Path:
    sroot = stage_root if stage_root is not None else STAGE_ROOT
    mpath = sroot / DISPATCH_MANIFEST_PATH.name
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
            "slot": b["slot"],
            "accel": b["accel"],
            "machine_shape": b.get("machine_shape"),
            "username": K1_USERNAME,
            "slug": b["slug"],
            "title": b["title"],
            "symbols": b["symbols"],
            "modes": b["modes"],
            "component_counts": b["component_counts"],
            "datasets": b["datasets"],
            "kdir": b["kdir"],
            "push_rc": b.get("push_rc"),
            "push_out": b.get("push_out"),
            "pushed_at_utc": b.get("pushed_at_utc"),
        }

    ordered = [existing_by_slot[s] for s in SLOT_ORDER if s in existing_by_slot]
    payload = {
        "wave_id": "new3_compose_k1",
        "account_iid": K1_IID,
        "account_username": K1_USERNAME,
        "mode": mode,
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "slots": ordered,
    }
    _atomic_write_json(mpath, payload)
    return mpath


def _load_dispatch_manifest(slots_filter: str = "") -> List[Dict[str, Any]]:
    if DISPATCH_MANIFEST_PATH.exists():
        data = json.loads(DISPATCH_MANIFEST_PATH.read_text(encoding="utf-8"))
        rows = list(data.get("slots", []))
    else:
        rows = [
            {
                "slot": sp["slot"],
                "accel": sp["accel"],
                "machine_shape": sp.get("machine_shape"),
                "username": K1_USERNAME,
                "slug": sp["slug"],
                "title": sp["title"],
                "symbols": list(sp["symbols"]),
                "modes": list(sp["modes"]),
                "datasets": list(sp["datasets"]),
                "kdir": str(STAGE_ROOT / sp["slot"]),
            }
            for sp in _filter_slot_specs("")
        ]

    if slots_filter and slots_filter.strip():
        want = {tok.strip() for tok in slots_filter.split(",") if tok.strip()}
        rows = [r for r in rows if str(r.get("slot")) in want]
    return rows


# ---------------------------------------------------------------------------
# Commands: --dry-run, --push, --status, --harvest
# ---------------------------------------------------------------------------
def cmd_dry_run(*, slots_filter: str = "") -> List[Dict[str, Any]]:
    k1_info = _assert_k1_only_auth()
    specs = _filter_slot_specs(slots_filter)
    merged = merge_harvested_components()

    print("=== NEW-3 INDICES COMPOSE K1 WAVE DRY-RUN ===", flush=True)
    print(f"[AUTH] K1={k1_info['username']} (iid={K1_IID})", flush=True)
    counts_summary = ", ".join(f"{sym}={len(merged[sym])}" for sym in ALLOWED_NEW3_SYMBOLS)
    print(f"[COMPONENTS MERGED] {counts_summary}", flush=True)

    bundles: List[Dict[str, Any]] = []
    for sp in specs:
        b = build_slot_bundle(sp, merged)
        bundles.append(b)
        print(
            f"[DRY-RUN OK] {b['slot']:<20} | accel={b['accel'].upper():<3} shape={str(b['machine_shape'] or 'CPU'):<13} | "
            f"modes={','.join(b['modes']):<18} | syms={','.join(b['symbols'])} | comps={b['component_counts']} | slug={b['slug']}",
            flush=True,
        )
        for ds in b["datasets"]:
            print(f"    dataset_ok: {ds}", flush=True)

    mp = _save_dispatch_manifest(bundles, mode="dry_run", partial=bool(slots_filter.strip()))
    print(f"[MANIFEST] {mp}", flush=True)
    return bundles


def cmd_push(*, skip_sync: bool = False, slots_filter: str = "") -> List[Dict[str, Any]]:
    _assert_k1_only_auth()
    specs = _filter_slot_specs(slots_filter)
    merged = merge_harvested_components()

    if not skip_sync:
        print(f"[SYNC] Syncing code to K1 ({K1_USERNAME})...", flush=True)
        rc = sync_all_accounts([K1_IID])
        if rc != 0:
            raise RuntimeError(f"sync_all_accounts([{K1_IID}]) failed with rc={rc}")

    bundles = [build_slot_bundle(sp, merged) for sp in specs]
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
            _save_dispatch_manifest(bundles, mode="partial_push_error", partial=bool(slots_filter.strip()))
            raise RuntimeError(f"Push failed for {b['slot']}: {out}")

    mp = _save_dispatch_manifest(bundles, mode="pushed", partial=bool(slots_filter.strip()))
    print(f"[NEW3-COMPOSE PUSHED] {len(bundles)}/{len(SLOT_DEFINITIONS)} K1 slots -> {mp}", flush=True)
    return bundles


def cmd_status(*, slots_filter: str = "") -> List[Dict[str, Any]]:
    _assert_k1_only_auth()
    items = _load_dispatch_manifest(slots_filter=slots_filter)
    rows: List[Dict[str, Any]] = []
    print("\n=== K1 NEW-3 COMPOSE WAVE STATUS ===", flush=True)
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


def cmd_harvest(*, slots_filter: str = "") -> Dict[str, Any]:
    _assert_k1_only_auth()
    items = _load_dispatch_manifest(slots_filter=slots_filter)
    HARVEST_DIR.mkdir(parents=True, exist_ok=True)
    V52_WAVE_REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    cert_by_symbol: Dict[str, int] = {s: 0 for s in ALLOWED_NEW3_SYMBOLS}
    seen_cids: set[str] = set()
    report_count = 0

    for it in items:
        slot = str(it["slot"])
        slug = str(it["slug"])
        dl_dir = HARVEST_DIR / slot
        if dl_dir.exists():
            shutil.rmtree(dl_dir, ignore_errors=True)
        dl_dir.mkdir(parents=True, exist_ok=True)

        res = run_kaggle_cli(K1_IID, ["kernels", "output", slug, "-p", str(dl_dir)], check=False, capture_output=True)
        out = "\n".join(x.strip() for x in (res.stdout, res.stderr) if x and x.strip())
        print(f"[HARVEST DL {slot}] rc={res.returncode} | {out[:160]}", flush=True)
        if res.returncode != 0:
            continue

        for rpt in sorted(dl_dir.rglob("*_report.json")):
            data = json.loads(rpt.read_text(encoding="utf-8"))
            sym = str(data.get("symbol", "")).strip().upper()
            dest_rpt = V52_WAVE_REPORTS_DIR / f"{slot}_{rpt.name}"
            dest_rpt.write_text(json.dumps(data, indent=2), encoding="utf-8")
            report_count += 1

            for fin in data.get("finalists", []):
                if fin.get("holdout_tier") in CERTIFIED_TIERS:
                    cid = str(fin.get("candidate_id", "unknown"))
                    if cid in seen_cids:
                        continue
                    seen_cids.add(cid)
                    if sym in cert_by_symbol:
                        cert_by_symbol[sym] += 1
                    else:
                        cert_by_symbol[sym] = cert_by_symbol.get(sym, 0) + 1
                    code = fin.get("code_str")
                    if sym:
                        strat_dir = V52_STRATEGIES_DIR / sym
                        strat_dir.mkdir(parents=True, exist_ok=True)
                        if code:
                            (strat_dir / f"{cid}.py").write_text(code, encoding="utf-8")
                        else:
                            py_matches = list(dl_dir.rglob(f"*{cid}*.py"))
                            if py_matches:
                                (strat_dir / py_matches[0].name).write_text(
                                    py_matches[0].read_text(encoding="utf-8"), encoding="utf-8"
                                )

    total_cert = sum(cert_by_symbol.values())
    print("\n=== NEW-3 COMPOSE HARVEST SUMMARY ===", flush=True)
    print(f"  Reports copied to {V52_WAVE_REPORTS_DIR}: {report_count}", flush=True)
    for sym in sorted(cert_by_symbol):
        print(f"  {sym:<8}: certified={cert_by_symbol[sym]}", flush=True)
    print(f"  TOTAL   : certified={total_cert}", flush=True)
    return {"reports": report_count, "certified_by_symbol": cert_by_symbol, "total_certified": total_cert}


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="K1 4-Slot Compose Wave (GER40, STX50, JP225) Dispatcher & Harvester."
    )
    ap.add_argument("--dry-run", action="store_true", help="Merge components, stage 4 K1 slot bundles, and verify metadata/AST without pushing.")
    ap.add_argument("--push", action="store_true", help="Sync code to K1 and push the 4 New-3 compose kernels.")
    ap.add_argument("--skip-sync", action="store_true", help="Skip code sync to K1 before --push.")
    ap.add_argument("--status", action="store_true", help="Check live Kaggle K1 kernel statuses.")
    ap.add_argument("--harvest", action="store_true", help="Download K1 outputs, copy reports to v5.2/wave_reports/, and promote certified strategies.")
    ap.add_argument("--slots", default="", help="Optional comma-separated subset of slot IDs.")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)

    if args.dry_run:
        cmd_dry_run(slots_filter=args.slots)
        return 0
    if args.push:
        cmd_push(skip_sync=bool(args.skip_sync), slots_filter=args.slots)
        return 0
    if args.status:
        cmd_status(slots_filter=args.slots)
        return 0
    if args.harvest:
        cmd_harvest(slots_filter=args.slots)
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
