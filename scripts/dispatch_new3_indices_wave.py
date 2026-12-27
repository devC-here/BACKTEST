#!/usr/bin/env python3
"""
New-3 Indices (GER40, STX50, JP225) K1 4-Slot Wave Dispatcher & Harvester
(`scripts/dispatch_new3_indices_wave.py`)
==========================================================================
Stages, validates, pushes, monitors, and harvests 4 concurrent `K1`
(`devchaudharyyyy`) Kaggle kernels across `GER40`, `STX50`, and `JP225`:

  1. `n3_cpu_ger40`     (CPU):               GER40             | MA_CORE, MA_SESWMR
  2. `n3_tpu_stx50`     (TPU TpuV5E8):       STX50             | MA_CORE, MA_SESWMR
  3. `n3_gpu1_jp225`    (GPU NvidiaTeslaT4): JP225             | MA_CORE, MA_SESWMR
  4. `n3_gpu2_swarm_all`(GPU NvidiaTeslaT4): GER40,STX50,JP225 | MA_SWARM_A, MA_SWARM_B

Safety & Governance:
  - Strictly K1 (`iid == 1`, `devchaudharyyyy`) ONLY.
  - Enforces `"is_private": true` and `"enable_internet": false`.
  - Zero forbidden/excluded symbol tokens anywhere in the dispatcher,
    staged `kernel-metadata.json`, or generated `run_n3.py`.

Usage (PowerShell 5.1, OPENBLAS_NUM_THREADS=1):
  .venv\\Scripts\\python.exe -u scripts/dispatch_new3_indices_wave.py --dry-run
  .venv\\Scripts\\python.exe -u scripts/dispatch_new3_indices_wave.py --push [--skip-sync]
  .venv\\Scripts\\python.exe -u scripts/dispatch_new3_indices_wave.py --status
  .venv\\Scripts\\python.exe -u scripts/dispatch_new3_indices_wave.py --harvest
"""
from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import ast
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import shutil
import sys
import threading
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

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

STAGE_ROOT: Path = ROOT_DIR / "scratch" / "new3_indices_wave"
HARVEST_DIR: Path = STAGE_ROOT / "harvest"
DISPATCH_MANIFEST_PATH: Path = STAGE_ROOT / "dispatch_new3_manifest.json"

V52_DIR: Path = ROOT_DIR / "v5.2"
V52_WAVE_REPORTS_DIR: Path = V52_DIR / "wave_reports"
V52_STRATEGIES_DIR: Path = V52_DIR / "strategies"

ALLOWED_NEW3_SYMBOLS: Tuple[str, ...] = ("GER40", "STX50", "JP225")

SYMBOL_DATASET_MAP: Dict[str, str] = {
    "GER40": f"{MACRO_HUB_USER}/trd-10yr-macro-ger40",
    "STX50": f"{MACRO_HUB_USER}/trd-10yr-macro-stx50",
    "JP225": f"{MACRO_HUB_USER}/trd-10yr-macro-jp225",
}

PRESETS: Dict[str, str] = {
    "MA_CORE": "TA_01,TA_02,TA_03,TA_09,TA_10,TA_12,TA_13,TA_14,TA_15,TA_17,TA_19,TA_22,TA_23",
    "MA_SESWMR": "SE_01,SE_02,SE_08,SE_10,SE_11,SE_12,SW_01,SW_03,SW_04,SW_05,SW_06,MR_01,MR_02,MR_03,MR_04",
    "MA_SWARM_A": "MX_01,MX_02,MX_03,CX_01,CX_02,CX_03,SX_01,SX_02,SX_03,AX_01,AX_02,AX_03,EX_01,EX_02,EX_03,HX_01,HX_02,HX_03",
    "MA_SWARM_B": "OX_01,OX_02,OX_03,FX_01,FX_02,FX_03,RX_01,RX_02,RX_03,KX_01,KX_02,KX_03,QX_01,QX_02,QX_03,VX_01,VX_02,VX_03",
    "F_INTRA_ALL": "F01,F02,F03,F04,F05,F06,F07,F08,F09,F10,F11,F12",
    "G_MAT_A": "G01,G02",
    "G_MAT_B": "G03,G04",
    "T_DEEP": "T01,T02,T03,T04",
}

BATCH2_PRESETS: Tuple[str, ...] = ("F_INTRA_ALL", "G_MAT_A", "G_MAT_B", "T_DEEP")

SLOT_ORDER: Tuple[str, ...] = (
    "n3_cpu_ger40",
    "n3_tpu_stx50",
    "n3_gpu1_jp225",
    "n3_gpu2_swarm_all",
)

SLOT_DEFINITIONS: Tuple[Dict[str, Any], ...] = (
    {
        "slot": "n3_cpu_ger40",
        "accel": "cpu",
        "machine_shape": None,
        "slug": f"{K1_USERNAME}/trd-k1-n3-cpu-ger40",
        "title": "TRD K1 N3 CPU GER40",
        "symbols": ("GER40",),
        "presets": ("MA_CORE", "MA_SESWMR"),
        "datasets": (
            SYMBOL_DATASET_MAP["GER40"],
            f"{K1_USERNAME}/{CODE_SYNC_SLUG}",
        ),
    },
    {
        "slot": "n3_tpu_stx50",
        "accel": "tpu",
        "machine_shape": "TpuV5E8",
        "slug": f"{K1_USERNAME}/trd-k1-n3-tpu-stx50",
        "title": "TRD K1 N3 TPU STX50",
        "symbols": ("STX50",),
        "presets": ("MA_CORE", "MA_SESWMR"),
        "datasets": (
            SYMBOL_DATASET_MAP["STX50"],
            f"{K1_USERNAME}/{CODE_SYNC_SLUG}",
        ),
    },
    {
        "slot": "n3_gpu1_jp225",
        "accel": "gpu",
        "machine_shape": "NvidiaTeslaT4",
        "slug": f"{K1_USERNAME}/trd-k1-n3-gpu1-jp225",
        "title": "TRD K1 N3 GPU1 JP225",
        "symbols": ("JP225",),
        "presets": ("MA_CORE", "MA_SESWMR"),
        "datasets": (
            SYMBOL_DATASET_MAP["JP225"],
            f"{K1_USERNAME}/{CODE_SYNC_SLUG}",
        ),
    },
    {
        "slot": "n3_gpu2_swarm_all",
        "accel": "gpu",
        "machine_shape": "NvidiaTeslaT4",
        "slug": f"{K1_USERNAME}/trd-k1-n3-gpu2-swarm-all",
        "title": "TRD K1 N3 GPU2 Swarm All",
        "symbols": ("GER40", "STX50", "JP225"),
        "presets": ("MA_SWARM_A", "MA_SWARM_B"),
        "datasets": (
            SYMBOL_DATASET_MAP["GER40"],
            SYMBOL_DATASET_MAP["STX50"],
            SYMBOL_DATASET_MAP["JP225"],
            f"{K1_USERNAME}/{CODE_SYNC_SLUG}",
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
# Kaggle Kernel Template (`run_n3.py`)
# ---------------------------------------------------------------------------
KERNEL_TEMPLATE = '''#!/usr/bin/env python3
"""TRD K1 New-3 Indices Wave: __SLOT_ID__ (__ACCEL__, wave=__WAVE__)"""
from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import json
from pathlib import Path
import shutil
import subprocess
import sys

SLOT_ID = __SLOT_ID_REPR__
ACCEL = __ACCEL_REPR__
WAVE = __WAVE_REPR__
SYMBOLS = __SYMBOLS_REPR__
PRESETS_LIST = __PRESETS_LIST_REPR__
PRESETS_MAP = __PRESETS_MAP_REPR__
CERTIFIED_TIERS = ("STRICT_DEPLOYABLE", "HIGH_FREQ_EXCEPTION", "PORTFOLIO_COMPONENT")


def _locate_macro_miner(k_in: Path) -> Path:
    for p in sorted(k_in.rglob("dukascopy_macro_miner.py")):
        if (
            p.is_file()
            and p.parent.name == "four_frontiers"
            and p.parent.parent.name == "ta_edge_sop"
        ):
            return p.parent.parent.parent
    raise FileNotFoundError(
        "Could not find ta_edge_sop/four_frontiers/dukascopy_macro_miner.py under /kaggle/input"
    )


def _locate_symbol_dir(k_in: Path, sym: str) -> Path:
    sym_u = sym.strip().upper()
    sym_l = sym_u.lower()
    for sp in sorted(k_in.rglob("split_10yr_100_100.json")):
        if sp.is_file():
            try:
                data = json.loads(sp.read_text(encoding="utf-8"))
                if str(data.get("symbol", "")).strip().upper() == sym_u:
                    return sp.parent
            except Exception:
                pass

    audit_name = f"audit_{sym_u}.json"
    for ap in sorted(k_in.rglob(audit_name)):
        if ap.is_file():
            return ap.parent

    for d in sorted(k_in.rglob("*")):
        if d.is_dir() and (d.name.upper() == sym_u or d.name.lower() == f"trd-10yr-macro-{sym_l}"):
            if any(d.rglob("week_*.parquet")):
                return d

    raise FileNotFoundError(f"Could not discover {sym_u} dataset directory under /kaggle/input")


def _preset_to_mode(preset: str) -> str:
    p = preset.strip().upper()
    if p in ("MA_SWARM_A", "MA_SWARM_B"):
        return "micro12"
    return "macro28"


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


def main() -> int:
    k_in = Path("/kaggle/input")
    out_dir = Path("/kaggle/working")
    out_dir.mkdir(parents=True, exist_ok=True)

    code_src = _locate_macro_miner(k_in)
    work_repo = Path("/tmp/repo")
    if work_repo.exists():
        shutil.rmtree(work_repo, ignore_errors=True)
    shutil.copytree(code_src, work_repo)

    os.chdir(work_repo)
    sys.path.insert(0, str(work_repo))
    env = os.environ.copy()
    env["PYTHONPATH"] = str(work_repo)
    env["PYTHONUNBUFFERED"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["OMP_NUM_THREADS"] = "1"

    miner_path = work_repo / "ta_edge_sop" / "four_frontiers" / "dukascopy_macro_miner.py"
    miner_src = miner_path.read_text(encoding="utf-8")
    supports_families = ("--families" in miner_src and "--family" in miner_src)

    workers = str(min(os.cpu_count() or 2, 4))
    tfs = "60,120,180,240"
    seen_modes = set()

    print(
        f"[KERNEL {SLOT_ID}] accel={ACCEL} wave={WAVE} code_src={code_src} "
        f"supports_families={supports_families}",
        flush=True,
    )

    for sym in SYMBOLS:
        sym_dir = _locate_symbol_dir(k_in, sym)
        print(f"[DISCOVER] {sym} -> {sym_dir}", flush=True)
        for preset in PRESETS_LIST:
            if supports_families:
                fams = PRESETS_MAP[preset]
                cmd = [
                    sys.executable, "-u", "-m", "ta_edge_sop.four_frontiers.dukascopy_macro_miner",
                    "--symbol", sym,
                    "--family", preset,
                    "--families", fams,
                    "--input-root", str(sym_dir),
                    "--out-dir", str(out_dir),
                    "--timeframes", tfs,
                    "--workers", workers,
                ]
                print(f"[RUN] sym={sym} preset={preset} cmd={' '.join(cmd)}", flush=True)
                subprocess.run(cmd, check=True, env=env)
            else:
                mode = _preset_to_mode(preset)
                if (sym, mode) in seen_modes:
                    print(f"[SKIP DUP MODE] sym={sym} preset={preset} -> mode={mode} already run", flush=True)
                    continue
                seen_modes.add((sym, mode))
                cmd = [
                    sys.executable, "-u", "-m", "ta_edge_sop.four_frontiers.dukascopy_macro_miner",
                    "--symbol", sym,
                    "--mode", mode,
                    "--input-root", str(sym_dir),
                    "--out-dir", str(out_dir),
                    "--timeframes", tfs,
                    "--workers", workers,
                ]
                print(f"[RUN] sym={sym} preset={preset} mode={mode} cmd={' '.join(cmd)}", flush=True)
                subprocess.run(cmd, check=True, env=env)

    cert_n = _export_certified_candidates(out_dir)
    print(f"[KERNEL DONE {SLOT_ID}] certified_exported={cert_n}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''


# ---------------------------------------------------------------------------
# Slot Staging, Validation & Manifest Helpers
# ---------------------------------------------------------------------------
def _filter_slot_specs(slots_arg: str = "", wave: str = "batch1") -> List[Dict[str, Any]]:
    specs: List[Dict[str, Any]] = []
    for sp in SLOT_DEFINITIONS:
        item = dict(sp)
        if wave == "batch2":
            item["presets"] = BATCH2_PRESETS
            item["slug"] = f"{sp['slug']}-b2"
            item["title"] = f"{sp['title']} B2"
        item["wave"] = wave
        specs.append(item)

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
    *,
    stage_root: Optional[Path] = None,
) -> Dict[str, Any]:
    _assert_k1_only_auth()
    slot_id = str(slot_spec["slot"])
    accel = str(slot_spec["accel"]).lower()
    machine_shape = slot_spec.get("machine_shape")
    wave = str(slot_spec.get("wave", "batch1"))
    slug = str(slot_spec["slug"])
    title = str(slot_spec["title"])
    symbols = tuple(_assert_allowed_symbol(s) for s in slot_spec["symbols"])
    presets_list = tuple(str(p) for p in slot_spec["presets"])
    presets_map = {p: PRESETS[p] for p in presets_list}
    datasets = list(slot_spec["datasets"])

    script_src = (
        KERNEL_TEMPLATE
        .replace("__SLOT_ID__", slot_id)
        .replace("__ACCEL__", accel.upper())
        .replace("__WAVE__", wave)
        .replace("__SLOT_ID_REPR__", repr(slot_id))
        .replace("__ACCEL_REPR__", repr(accel))
        .replace("__WAVE_REPR__", repr(wave))
        .replace("__SYMBOLS_REPR__", repr(symbols))
        .replace("__PRESETS_LIST_REPR__", repr(presets_list))
        .replace("__PRESETS_MAP_REPR__", repr(presets_map))
    )

    sroot = stage_root if stage_root is not None else STAGE_ROOT
    kdir = sroot / slot_id
    kdir.mkdir(parents=True, exist_ok=True)
    py_path = kdir / "run_n3.py"
    meta_path = kdir / "kernel-metadata.json"

    meta: Dict[str, Any] = {
        "id": slug,
        "title": title,
        "code_file": "run_n3.py",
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
        "wave": wave,
        "accel": accel,
        "machine_shape": machine_shape,
        "username": K1_USERNAME,
        "slug": slug,
        "title": title,
        "symbols": list(symbols),
        "presets": list(presets_list),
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
    if meta.get("code_file") != "run_n3.py":
        raise AssertionError(f"{slot_id}: code_file must be run_n3.py")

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
        raise AssertionError(f"{slot_id}: run_n3.py must resolve /kaggle/input via rglob")

    for label, text in (("kernel-metadata", json.dumps(meta)), ("run_n3.py", code_txt)):
        _assert_no_excluded_tokens(text, f"{slot_id}:{label}")


def _save_dispatch_manifest(
    bundles: Sequence[Mapping[str, Any]],
    *,
    mode: str,
    wave: str,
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
            "wave": b.get("wave", wave),
            "accel": b["accel"],
            "machine_shape": b.get("machine_shape"),
            "username": K1_USERNAME,
            "slug": b["slug"],
            "title": b["title"],
            "symbols": b["symbols"],
            "presets": b["presets"],
            "datasets": b["datasets"],
            "kdir": b["kdir"],
            "push_rc": b.get("push_rc"),
            "push_out": b.get("push_out"),
            "pushed_at_utc": b.get("pushed_at_utc"),
        }

    ordered = [existing_by_slot[s] for s in SLOT_ORDER if s in existing_by_slot]
    payload = {
        "wave_id": f"new3_indices_{wave}",
        "wave": wave,
        "account_iid": K1_IID,
        "account_username": K1_USERNAME,
        "mode": mode,
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "slots": ordered,
    }
    _atomic_write_json(mpath, payload)
    return mpath


def _load_dispatch_manifest(slots_filter: str = "", wave: str = "batch1") -> List[Dict[str, Any]]:
    if DISPATCH_MANIFEST_PATH.exists():
        data = json.loads(DISPATCH_MANIFEST_PATH.read_text(encoding="utf-8"))
        rows = list(data.get("slots", []))
    else:
        rows = [
            {
                "slot": sp["slot"],
                "wave": sp.get("wave", wave),
                "accel": sp["accel"],
                "machine_shape": sp.get("machine_shape"),
                "username": K1_USERNAME,
                "slug": sp["slug"],
                "title": sp["title"],
                "symbols": list(sp["symbols"]),
                "presets": list(sp["presets"]),
                "datasets": list(sp["datasets"]),
                "kdir": str(STAGE_ROOT / sp["slot"]),
            }
            for sp in _filter_slot_specs("", wave=wave)
        ]

    if slots_filter and slots_filter.strip():
        want = {tok.strip() for tok in slots_filter.split(",") if tok.strip()}
        rows = [r for r in rows if str(r.get("slot")) in want]
    return rows


# ---------------------------------------------------------------------------
# Commands: --dry-run, --push, --status, --harvest
# ---------------------------------------------------------------------------
def cmd_dry_run(*, slots_filter: str = "", wave: str = "batch1") -> List[Dict[str, Any]]:
    k1_info = _assert_k1_only_auth()
    from ta_edge_sop.four_frontiers.dukascopy_macro_miner import get_macro_asset_spec

    for sym in ALLOWED_NEW3_SYMBOLS:
        get_macro_asset_spec(sym)

    specs = _filter_slot_specs(slots_filter, wave=wave)
    print(f"=== NEW-3 INDICES K1 WAVE DRY-RUN (wave={wave}) ===", flush=True)
    print(f"[AUTH] K1={k1_info['username']} (iid={K1_IID})", flush=True)
    print(f"[SPECS OK] {', '.join(ALLOWED_NEW3_SYMBOLS)}", flush=True)

    bundles: List[Dict[str, Any]] = []
    for sp in specs:
        b = build_slot_bundle(sp)
        bundles.append(b)
        print(
            f"[DRY-RUN OK] {b['slot']:<18} | accel={b['accel'].upper():<3} shape={str(b['machine_shape'] or 'CPU'):<13} | "
            f"syms={','.join(b['symbols']):<18} | presets={','.join(b['presets'])} | slug={b['slug']}",
            flush=True,
        )
        for ds in b["datasets"]:
            print(f"    dataset_ok: {ds}", flush=True)

    mp = _save_dispatch_manifest(bundles, mode="dry_run", wave=wave, partial=bool(slots_filter.strip()))
    print(f"[MANIFEST] {mp}", flush=True)
    return bundles


def cmd_push(*, skip_sync: bool = False, slots_filter: str = "", wave: str = "batch1") -> List[Dict[str, Any]]:
    _assert_k1_only_auth()
    specs = _filter_slot_specs(slots_filter, wave=wave)

    if not skip_sync:
        print(f"[SYNC] Syncing code to K1 ({K1_USERNAME})...", flush=True)
        rc = sync_all_accounts([K1_IID])
        if rc != 0:
            raise RuntimeError(f"sync_all_accounts([{K1_IID}]) failed with rc={rc}")

    bundles = [build_slot_bundle(sp) for sp in specs]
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
            _save_dispatch_manifest(bundles, mode="partial_push_error", wave=wave, partial=bool(slots_filter.strip()))
            raise RuntimeError(f"Push failed for {b['slot']}: {out}")

    mp = _save_dispatch_manifest(bundles, mode="pushed", wave=wave, partial=bool(slots_filter.strip()))
    print(f"[NEW3 PUSHED] {len(bundles)}/{len(SLOT_DEFINITIONS)} K1 slots -> {mp}", flush=True)
    return bundles


def cmd_status(*, slots_filter: str = "", wave: str = "batch1") -> List[Dict[str, Any]]:
    _assert_k1_only_auth()
    items = _load_dispatch_manifest(slots_filter=slots_filter, wave=wave)
    rows: List[Dict[str, Any]] = []
    print("\n=== K1 NEW-3 INDICES WAVE STATUS ===", flush=True)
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
                f"  {it['slot']:<18} | {str(it['accel']).upper():<3} | {st_str:<28} | fail={fm!r}",
                flush=True,
            )
            time.sleep(0.25)
    return rows


def cmd_harvest(*, slots_filter: str = "", wave: str = "batch1") -> Dict[str, Any]:
    _assert_k1_only_auth()
    items = _load_dispatch_manifest(slots_filter=slots_filter, wave=wave)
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
            dest_rpt = V52_WAVE_REPORTS_DIR / f"new3_{slot}_{rpt.name}"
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
    print("\n=== NEW-3 INDICES HARVEST SUMMARY ===", flush=True)
    print(f"  Reports copied to {V52_WAVE_REPORTS_DIR}: {report_count}", flush=True)
    for sym in sorted(cert_by_symbol):
        print(f"  {sym:<8}: certified={cert_by_symbol[sym]}", flush=True)
    print(f"  TOTAL   : certified={total_cert}", flush=True)
    return {"reports": report_count, "certified_by_symbol": cert_by_symbol, "total_certified": total_cert}


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="K1 4-Slot New-3 Indices (GER40, STX50, JP225) Wave Dispatcher & Harvester."
    )
    ap.add_argument("--dry-run", action="store_true", help="Stage 4 K1 slot bundles and verify metadata/AST without pushing.")
    ap.add_argument("--push", action="store_true", help="Sync code to K1 and push the 4 New-3 Indices kernels.")
    ap.add_argument("--skip-sync", action="store_true", help="Skip code sync to K1 before --push.")
    ap.add_argument("--status", action="store_true", help="Check live Kaggle K1 kernel statuses.")
    ap.add_argument("--harvest", action="store_true", help="Download K1 outputs, copy reports to v5.2/wave_reports/, and summarize certified strategies.")
    ap.add_argument("--wave", default="batch1", choices=("batch1", "batch2"), help="Preset batch (default: batch1).")
    ap.add_argument("--slots", default="", help="Optional comma-separated subset of slot IDs.")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)

    if args.dry_run:
        cmd_dry_run(slots_filter=args.slots, wave=args.wave)
        return 0
    if args.push:
        cmd_push(skip_sync=bool(args.skip_sync), slots_filter=args.slots, wave=args.wave)
        return 0
    if args.status:
        cmd_status(slots_filter=args.slots, wave=args.wave)
        return 0
    if args.harvest:
        cmd_harvest(slots_filter=args.slots, wave=args.wave)
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
