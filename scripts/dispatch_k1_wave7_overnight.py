#!/usr/bin/env python3
"""
Wave 7 K1 4-Slot Overnight Blitz Orchestrator
(`scripts/dispatch_k1_wave7_overnight.py`)
============================================
Builds, dry-tests, pushes, monitors, and harvests all 4 concurrent `K1`
(`devchaudharyyyy`) Wave 7 discovery & holdout slots (`2 GPU + 1 CPU + 1 TPU`)
covering the 24 new strictly-causal TA families (`DX_01..ZX_03`) and Major-Leg
multi-pair TA (`MLTA_01..MLTA_06`):

  1. K1 CPU   (`w7_cpu_fx_new24_euro_gbp`): `devchaudharyyyy/trd-k1-w7-fx-new24-euro-gbp`
     Scans all 3 new-24 TA packs (`NEW_TA_A..C`) over `60,120,180,240` (`H1..H4`) and
     `360,480` (`H6,H8`) for `{EURGBP, EURCHF, GBPNZD}` (cutoff `25200s`, reserving
     `12600s`), merges `top_positive_components` with prior FX components into
     `/tmp/fx_new24_merged.json`, and runs `fx_robust_meta_composer.py`.
  2. K1 TPU   (`w7_tpu_fx_new24_antipodean`): `devchaudharyyyy/trd-k1-w7-fx-new24-antipodean`
     Same structure for `{AUDNZD, NZDCHF}` (cutoff `16200s`, reserving `9000s` within
     `25200s` TPU budget) + `fx_robust_meta_composer.py`.
  3. K1 GPU#1 (`w7_gpu1_dji30_new24`): `devchaudharyyyy/trd-k1-w7-dji30-new24`
     Scans all 3 new-24 TA packs (`H1..H4` & `H6..H8`) on `DJI30` (cutoff `25200s`),
     merges with bundled prior `DJI30` `FAMILY_NAMES` components into flat JSON list
     `/tmp/dji30_new24_comps.json`, and runs `C01_V2` (`--compose-v2`) + `C01` (`--compose`).
  4. K1 GPU#2 (`w7_gpu2_fx_major_leg_ta`): `devchaudharyyyy/trd-k1-w7-fx-major-leg-ta`
     Runs `major_leg_ta_miner.py` across `{EURGBP, EURCHF, GBPNZD, AUDNZD, NZDCHF}` over
     `120,180,240,360,480` with whitelisted major USD legs (`EURUSD`, `GBPUSD`, `USDCHF`,
     `AUDUSD`) + target crosses.

Guardrails:
  - Strictly `K1` only (`devchaudharyyyy`), `"is_private": true`, `"enable_internet": false`.
  - Slugs `devchaudharyyyy/trd-k1-w7-*`, `8s` push pacing.
  - Zero forbidden symbols (`USDJPY`, `USATECHIDXUSD`, `NSXUSD`, `AUDCAD`, `EURNZD`,
    `GBPCHF`, `NZDCAD`) inside pushed scripts & decoded bundles, ZERO timeframes > 480,
    and ZERO non-integer-hour TFs in `--timeframes` or non-bundle tokens (`720`/`1440`/`90`/`150`).
  - Only promotes Dual-Era Holdout `CERTIFIED_TIERS` strategies with `comb_ann >= 5.00%`.

Usage:
  .venv\\Scripts\\python.exe -u scripts/dispatch_k1_wave7_overnight.py --dry-run
  .venv\\Scripts\\python.exe -u scripts/dispatch_k1_wave7_overnight.py --push --skip-sync
  .venv\\Scripts\\python.exe -u scripts/dispatch_k1_wave7_overnight.py --status
  .venv\\Scripts\\python.exe -u scripts/dispatch_k1_wave7_overnight.py --harvest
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
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import zlib

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelSessionStatusRequest  # noqa: E402
from ta_edge_sop.four_frontiers.new5_fx_specialist_miner import FXS_FAMILIES  # noqa: E402
from ta_edge_sop.intraday_families_10yr import FAMILY_NAMES  # noqa: E402
from ta_edge_sop.kaggle_accounts import (  # noqa: E402
    CODE_SYNC_SLUG,
    build_kaggle_client,
    get_instance_info,
    run_kaggle_cli,
)
from ta_edge_sop.lib.kaggle_wave import sync_all_accounts  # noqa: E402
from ta_edge_sop.ta_core import CERTIFIED_TIERS  # noqa: E402

K1_IID = 1
PUSH_PACE_SEC = 8.0
MAX_TIMEFRAME_MIN = 480

WORK_ROOT = ROOT_DIR / "scratch" / "k1_wave7_overnight"
MANIFEST_PATH = WORK_ROOT / "manifest.json"
HARVEST_DIR = WORK_ROOT / "harvest"
V52_WAVE_REPORTS_DIR = ROOT_DIR / "v5.2" / "wave_reports"
V52_STRATEGIES_DIR = ROOT_DIR / "v5.2" / "strategies"

FX_EURO_GBP_SYMBOLS: Tuple[str, ...] = ("EURGBP", "EURCHF", "GBPNZD")
FX_ANTIPODEAN_SYMBOLS: Tuple[str, ...] = ("AUDNZD", "NZDCHF")
FX_5_SYMBOLS: Tuple[str, ...] = FX_EURO_GBP_SYMBOLS + FX_ANTIPODEAN_SYMBOLS
FX_MAJOR_LEGS_WHITELIST: Tuple[str, ...] = (
    "EURUSD", "GBPUSD", "USDCHF", "AUDUSD",
    "EURGBP", "EURCHF", "AUDNZD", "GBPNZD", "NZDCHF",
    "DJI30",
)
FORBIDDEN_SYMBOLS: Tuple[str, ...] = (
    "USDJPY", "USATECHIDXUSD", "NSXUSD", "AUDCAD", "EURNZD", "GBPCHF", "NZDCAD",
)

NEW_TA_PACKS: Tuple[Tuple[str, str], ...] = (
    ("NEW_TA_A", "DX_01,DX_02,DX_03,PX_01,PX_02,PX_03,UX_01,UX_02,UX_03"),
    ("NEW_TA_B", "WX_01,WX_02,WX_03,NX_01,NX_02,NX_03,YX_01,YX_02,YX_03"),
    ("NEW_TA_C", "LX_01,LX_02,LX_03,ZX_01,ZX_02,ZX_03"),
)

SLOT_ORDER: Tuple[str, ...] = (
    "w7_cpu_fx_new24_euro_gbp",
    "w7_tpu_fx_new24_antipodean",
    "w7_gpu1_dji30_new24",
    "w7_gpu2_fx_major_leg_ta",
)


def _verify_new_family_packs(check_family_names: bool = False) -> int:
    """Assert that the 3 new TA packs are disjoint and cover all 24/24 new families (DX_..ZX_)."""
    assert len(NEW_TA_PACKS) == 3, f"Expected 3 packs, got {len(NEW_TA_PACKS)}"
    seen: List[str] = []
    pack_names = set()
    for pack_name, fams_csv in NEW_TA_PACKS:
        assert pack_name and pack_name not in pack_names, f"Duplicate/empty pack name: {pack_name!r}"
        pack_names.add(pack_name)
        items = [x.strip().upper() for x in fams_csv.split(",") if x.strip()]
        assert items, f"Pack {pack_name} is empty"
        assert len(items) == len(set(items)), f"Duplicate family inside pack {pack_name}: {items}"
        seen.extend(items)
    assert len(seen) == len(set(seen)), f"Overlap across NEW_TA_PACKS: {len(seen)} vs {len(set(seen))}"

    expected_new24 = {
        f"{pfx}_{idx:02d}"
        for pfx in ("DX", "PX", "UX", "WX", "NX", "YX", "LX", "ZX")
        for idx in (1, 2, 3)
    }
    covered = set(seen)
    assert covered == expected_new24 and len(covered) == 24, (
        f"New 24 TA pack coverage mismatch: covered={len(covered)} expected=24 "
        f"missing={sorted(expected_new24 - covered)} extra={sorted(covered - expected_new24)}"
    )

    if check_family_names:
        assert len(FAMILY_NAMES) == 125, f"Expected 125 FAMILY_NAMES, got {len(FAMILY_NAMES)}"
        missing_wired = sorted(covered - set(FAMILY_NAMES.keys()))
        assert not missing_wired, f"New 24 families not wired into FAMILY_NAMES: {missing_wired}"
    return len(covered)


_COVERED_NEW_FAMILIES = _verify_new_family_packs(check_family_names=False)

KERNEL_TEMPLATE = r'''#!/usr/bin/env python3
"""TRD K1 Wave 7 Overnight Kernel: __SLOT_ID__ (__ACCEL__)"""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["PYTHONUNBUFFERED"] = "1"

import base64
import json
import shutil
import subprocess
import sys
import time
import zlib
from pathlib import Path

ALLOWED_SYMS = {
    "EURUSD", "GBPUSD", "USDCHF", "AUDUSD",
    "EURGBP", "EURCHF", "AUDNZD", "GBPNZD", "NZDCHF",
    "DJI30",
}
WORK_OUT = Path("/kaggle/working")
SOFT_BUDGET_SEC = __SOFT_BUDGET_SEC__
BUNDLES = __BUNDLES_LITERAL__
STEPS = __STEPS_LITERAL__


def _locate_code_sync(k_in: Path) -> Path:
    markers = (
        ("major_leg_ta_miner.py", "four_frontiers", 3),
        ("fx_robust_meta_composer.py", "four_frontiers", 3),
        ("symbol_miner_10yr.py", "ta_edge_sop", 2),
        ("ta_core.py", "ta_edge_sop", 2),
    )
    for marker, parent_name, levels_up in markers:
        for p in sorted(k_in.rglob(marker)):
            if p.is_file() and p.parent.name == parent_name:
                root = p
                for _ in range(levels_up):
                    root = root.parent
                return root
    raise FileNotFoundError("Could not find trd-10yr-code-sync repo root under /kaggle/input")


def _infer_symbol(sym_dir: Path) -> str:
    name_u = sym_dir.name.upper()
    if name_u in ALLOWED_SYMS:
        return name_u
    tail = name_u.split("-")[-1]
    if tail in ALLOWED_SYMS:
        return tail
    sp_json = sym_dir / "split_10yr_100_100.json"
    if sp_json.is_file():
        try:
            cand = str(json.loads(sp_json.read_text(encoding="utf-8")).get("symbol", "")).strip().upper()
            if cand in ALLOWED_SYMS:
                return cand
        except Exception:
            pass
    for aj in sorted(sym_dir.glob("audit_*.json")):
        cand = aj.stem.replace("audit_", "").upper()
        if cand in ALLOWED_SYMS:
            return cand
    hits = [
        p.name.replace("_disc_m15.parquet", "").upper()
        for p in sorted(sym_dir.glob("*_disc_m15.parquet"))
        if p.name.replace("_disc_m15.parquet", "").upper() in ALLOWED_SYMS
    ]
    if len(hits) == 1:
        return hits[0]
    return ""


def _bootstrap_repo_and_mounts() -> dict:
    k_in = Path("/kaggle/input")
    code_src = _locate_code_sync(k_in)
    work_repo = Path("/tmp/repo")
    if work_repo.exists():
        shutil.rmtree(work_repo, ignore_errors=True)
    shutil.copytree(code_src, work_repo)

    ticks_root = Path("/tmp/ticks_10yr")
    ticks_root.mkdir(parents=True, exist_ok=True)
    linked_vaults = set()

    candidate_dirs = []
    seen_dirs = set()
    for era_dir in sorted(k_in.rglob("era_*")):
        if not era_dir.is_dir():
            continue
        sym_dir = era_dir.parent
        if sym_dir not in seen_dirs:
            seen_dirs.add(sym_dir)
            candidate_dirs.append(sym_dir)
    for sp_file in sorted(k_in.rglob("split_10yr_100_100.json")):
        if not sp_file.is_file():
            continue
        sym_dir = sp_file.parent
        if sym_dir not in seen_dirs:
            seen_dirs.add(sym_dir)
            candidate_dirs.append(sym_dir)

    for sym_dir in candidate_dirs:
        has_split = (sym_dir / "split_10yr_100_100.json").is_file()
        era_count = len([d for d in sym_dir.glob("era_*") if d.is_dir()])
        if not has_split and era_count < 2:
            continue
        sym = _infer_symbol(sym_dir)
        if sym and sym in ALLOWED_SYMS and sym not in linked_vaults:
            lp = ticks_root / sym
            if lp.is_symlink() or lp.exists():
                if lp.is_symlink() or lp.is_file():
                    lp.unlink()
                else:
                    shutil.rmtree(lp, ignore_errors=True)
            lp.symlink_to(sym_dir, target_is_directory=True)
            linked_vaults.add(sym)

    m15_root = Path("/tmp/disc_m15")
    m15_root.mkdir(parents=True, exist_ok=True)
    linked_m15 = set()
    for pq in sorted(k_in.rglob("*_disc_m15.parquet")):
        sym = pq.name.replace("_disc_m15.parquet", "").upper()
        if sym in ALLOWED_SYMS and sym not in linked_m15:
            lp = m15_root / pq.name
            if lp.is_symlink() or lp.exists():
                lp.unlink(missing_ok=True)
            lp.symlink_to(pq)
            linked_m15.add(sym)

    for b in BUNDLES:
        btype = b["kind"]
        raw = zlib.decompress(base64.b64decode(b["b64"])).decode("utf-8")
        if btype == "dir_map":
            out_d = Path(b["dest"])
            out_d.mkdir(parents=True, exist_ok=True)
            payload_map = json.loads(raw)
            for fname, payload in payload_map.items():
                (out_d / fname).write_text(json.dumps(payload), encoding="utf-8")
            print(f"[BUNDLE DIR] {out_d} files={len(payload_map)}", flush=True)
        elif btype == "json_file":
            out_f = Path(b["dest"])
            out_f.parent.mkdir(parents=True, exist_ok=True)
            out_f.write_text(raw, encoding="utf-8")
            print(f"[BUNDLE FILE] {out_f} bytes={len(raw)}", flush=True)

    os.chdir(work_repo)
    sys.path.insert(0, str(work_repo))
    env = os.environ.copy()
    env["PYTHONPATH"] = str(work_repo)
    env["TRD_10YR_VAULT_DIR"] = str(ticks_root)
    env["TA_DISC_M15_DIR"] = str(m15_root)
    print(
        f"[BOOTSTRAP __SLOT_ID__] repo={work_repo} vaults={sorted(linked_vaults)} m15={sorted(linked_m15)}",
        flush=True,
    )
    return env


def _merge_fx_components(step: dict) -> int:
    target_syms = [str(s).strip().upper() for s in step.get("symbols", []) if str(s).strip()]
    prior_path = Path(step["prior_path"])
    raw_dir_list = [Path(d) for d in (step.get("raw_dirs") or ([step["raw_dir"]] if step.get("raw_dir") else []))]
    out_path = Path(step["out_path"])
    for rd in raw_dir_list:
        rd.mkdir(parents=True, exist_ok=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    prior_data = {}
    if prior_path.is_file():
        prior_data = json.loads(prior_path.read_text(encoding="utf-8"))

    merged = {s: [] for s in target_syms}
    key_idx = {s: {} for s in target_syms}
    prior_counts = {s: 0 for s in target_syms}
    raw_counts = {s: 0 for s in target_syms}

    def _try_add(sym: str, comp: dict, bucket_counts: dict) -> None:
        if not isinstance(comp, dict) or "components" in comp:
            return
        c_sym = str(comp.get("symbol", sym)).strip().upper()
        if c_sym != sym or c_sym not in ALLOWED_SYMS:
            return
        fam = str(comp.get("family", "")).strip().upper()
        params = comp.get("params")
        try:
            tf_val = int(comp.get("tf", 0))
        except (TypeError, ValueError):
            return
        if not fam or not isinstance(params, dict) or not (15 <= tf_val <= 480):
            return
        key = (fam, tf_val, json.dumps(params, sort_keys=True))
        if key in key_idx[sym]:
            pos = key_idx[sym][key]
            if float(comp.get("diag_score") or 0.0) > float(merged[sym][pos].get("diag_score") or 0.0):
                merged[sym][pos] = comp
            return
        key_idx[sym][key] = len(merged[sym])
        merged[sym].append(comp)
        bucket_counts[sym] += 1

    for sym in target_syms:
        for c in (prior_data.get(sym) or []):
            _try_add(sym, c, prior_counts)

    for rd in raw_dir_list:
        for rp in sorted(rd.glob("*_report.json")):
            try:
                rep = json.loads(rp.read_text(encoding="utf-8"))
            except Exception as exc:
                print(f"[MERGE WARN] skipping {rp.name}: {exc}", flush=True)
                continue
            rep_sym = str(rep.get("symbol", "")).strip().upper()
            if rep_sym not in merged or rep_sym not in ALLOWED_SYMS:
                continue
            for c in (rep.get("top_positive_components") or []):
                _try_add(rep_sym, c, raw_counts)

    out_path.write_text(json.dumps(merged), encoding="utf-8")
    for sym in target_syms:
        print(
            f"[MERGE FX COMPS] {sym}: prior={prior_counts[sym]} + new24_raw={raw_counts[sym]} "
            f"-> merged={len(merged[sym])}",
            flush=True,
        )
    return 0


def _merge_dji30_components(step: dict) -> int:
    prior_path = Path(step["prior_path"])
    raw_dir_list = [Path(d) for d in (step.get("raw_dirs") or [])]
    out_path = Path(step["out_path"])
    for rd in raw_dir_list:
        rd.mkdir(parents=True, exist_ok=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    prior_items = []
    if prior_path.is_file():
        loaded = json.loads(prior_path.read_text(encoding="utf-8"))
        if isinstance(loaded, list):
            prior_items = loaded
        elif isinstance(loaded, dict):
            prior_items = list(loaded.get("DJI30") or [])

    merged = []
    key_idx = {}
    prior_count = 0
    raw_count = 0

    def _try_add(comp: dict, is_raw: bool) -> None:
        nonlocal prior_count, raw_count
        if not isinstance(comp, dict) or "components" in comp:
            return
        c_sym = str(comp.get("symbol", "DJI30")).strip().upper()
        if c_sym != "DJI30":
            return
        fam = str(comp.get("family", "")).strip().upper()
        params = comp.get("params")
        try:
            tf_val = int(comp.get("tf", 0))
        except (TypeError, ValueError):
            return
        if not fam or not isinstance(params, dict) or not (15 <= tf_val <= 480):
            return
        key = (fam, tf_val, json.dumps(params, sort_keys=True))
        if key in key_idx:
            pos = key_idx[key]
            if float(comp.get("diag_score") or 0.0) > float(merged[pos].get("diag_score") or 0.0):
                merged[pos] = comp
            return
        key_idx[key] = len(merged)
        merged.append(comp)
        if is_raw:
            raw_count += 1
        else:
            prior_count += 1

    for rd in raw_dir_list:
        for rp in sorted(rd.glob("*_report.json")):
            try:
                rep = json.loads(rp.read_text(encoding="utf-8"))
            except Exception as exc:
                print(f"[MERGE WARN] skipping {rp.name}: {exc}", flush=True)
                continue
            rep_sym = str(rep.get("symbol", "")).strip().upper()
            if rep_sym and rep_sym != "DJI30":
                continue
            for c in (rep.get("top_positive_components") or []):
                _try_add(c, is_raw=True)

    for c in prior_items:
        _try_add(c, is_raw=False)

    out_path.write_text(json.dumps(merged), encoding="utf-8")
    print(
        f"[MERGE DJI30 COMPS] new24_raw={raw_count} + prior={prior_count} -> merged={len(merged)}",
        flush=True,
    )
    return 0


def _run_step(st: dict, env: dict, t0: float, progress: list) -> int:
    name = str(st["name"])
    always_run = bool(st.get("always_run", False))
    cutoff = int(st.get("cutoff_sec", SOFT_BUDGET_SEC))
    elapsed = time.time() - t0
    if not always_run and elapsed >= cutoff:
        print(f"[BUDGET SKIP] {name} (elapsed={elapsed:.0f}s >= cutoff={cutoff}s)", flush=True)
        progress.append({"step": name, "status": "SKIPPED_BUDGET", "elapsed_s": round(elapsed, 1)})
        (WORK_OUT / "slot_progress.json").write_text(json.dumps({"steps": progress}, indent=2), encoding="utf-8")
        return -2

    st_t = time.time()
    kind = str(st.get("kind", "cmd"))
    if kind == "merge_fx_comps":
        print(f"\n>>> [W7 STEP START] {name} | t+{elapsed:.0f}s | kind=merge_fx_comps", flush=True)
        rc = -1
        try:
            rc = _merge_fx_components(st)
        except Exception as exc:
            print(f"<<< [W7 STEP EXC] {name}: {exc}", flush=True)
    elif kind == "merge_dji30_comps":
        print(f"\n>>> [W7 STEP START] {name} | t+{elapsed:.0f}s | kind=merge_dji30_comps", flush=True)
        rc = -1
        try:
            rc = _merge_dji30_components(st)
        except Exception as exc:
            print(f"<<< [W7 STEP EXC] {name}: {exc}", flush=True)
    else:
        cmd = st["cmd"]
        print(f"\n>>> [W7 STEP START] {name} | t+{elapsed:.0f}s | cmd={' '.join(str(x) for x in cmd)}", flush=True)
        rc = -1
        try:
            res = subprocess.run([sys.executable, "-u", *cmd], env=env, check=False)
            rc = int(res.returncode)
        except Exception as exc:
            print(f"<<< [W7 STEP EXC] {name}: {exc}", flush=True)

    dur = round(time.time() - st_t, 1)
    status = "OK" if rc == 0 else f"ERR_{rc}"
    print(f"<<< [W7 STEP DONE] {name} status={status} dur={dur}s", flush=True)
    progress.append({"step": name, "status": status, "rc": rc, "dur_s": dur})
    (WORK_OUT / "slot_progress.json").write_text(json.dumps({"steps": progress}, indent=2), encoding="utf-8")
    return rc


def main() -> None:
    t0 = time.time()
    WORK_OUT.mkdir(parents=True, exist_ok=True)
    env = _bootstrap_repo_and_mounts()
    progress = []
    any_ok = False
    for st in STEPS:
        rc = _run_step(st, env, t0, progress)
        if rc == 0 and str(st.get("kind", "cmd")) not in ("merge_fx_comps", "merge_dji30_comps"):
            any_ok = True
    print(f"[W7 SLOT COMPLETE __SLOT_ID__] total_elapsed={time.time() - t0:.1f}s", flush=True)
    if not any_ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
'''


def _b64_zlib_json(obj: Any) -> str:
    raw = json.dumps(obj, separators=(",", ":")).encode("utf-8")
    return base64.b64encode(zlib.compress(raw, level=9)).decode("ascii")


def _collect_fx_prior_components(symbols: Sequence[str]) -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, int]]:
    """Collect prior H1-H8 (<=480m) positive TA/FXS components from v5.2/wave_reports/."""
    supported_fams = set(FAMILY_NAMES) | set(FXS_FAMILIES)
    target_syms = tuple(str(s).strip().upper() for s in symbols)
    out: Dict[str, List[Dict[str, Any]]] = {s: [] for s in target_syms}
    counts: Dict[str, int] = {}
    for sym in target_syms:
        if sym in FORBIDDEN_SYMBOLS:
            raise AssertionError(f"Forbidden symbol requested in prior component bundle: {sym}")
        key_idx: Dict[Tuple[str, int, str], int] = {}
        for rp in sorted(V52_WAVE_REPORTS_DIR.glob("*.json")):
            fname_l = rp.name.lower()
            if fname_l.startswith("w7_") or fname_l.startswith("fx_robust_meta_") or fname_l.startswith("major_leg_ta_"):
                continue
            if sym not in rp.name.upper():
                continue
            try:
                d = json.loads(rp.read_text(encoding="utf-8"))
            except Exception:
                continue
            if not isinstance(d, dict):
                continue
            rep_sym = str(d.get("symbol", "")).strip().upper()
            if rep_sym and rep_sym != sym:
                continue
            for c in (d.get("top_positive_components") or []):
                if not isinstance(c, dict) or "components" in c:
                    continue
                c_sym = str(c.get("symbol", sym)).strip().upper()
                if c_sym != sym or c_sym in FORBIDDEN_SYMBOLS:
                    continue
                fam = str(c.get("family", "")).strip().upper()
                if fam not in supported_fams:
                    continue
                params = c.get("params")
                if not isinstance(params, dict):
                    continue
                try:
                    tf_val = int(c.get("tf", 0))
                except (TypeError, ValueError):
                    continue
                if not (15 <= tf_val <= MAX_TIMEFRAME_MIN):
                    continue
                key = (fam, tf_val, json.dumps(params, sort_keys=True))
                if key in key_idx:
                    pos = key_idx[key]
                    if float(c.get("diag_score") or 0.0) > float(out[sym][pos].get("diag_score") or 0.0):
                        out[sym][pos] = c
                    continue
                key_idx[key] = len(out[sym])
                out[sym].append(c)
        counts[sym] = len(out[sym])
    return out, counts


def _collect_dji30_prior_components() -> List[Dict[str, Any]]:
    """Collect prior DJI30 FAMILY_NAMES `top_positive_components` from v5.2/wave_reports/, deduped cleanly."""
    out: List[Dict[str, Any]] = []
    key_idx: Dict[Tuple[str, int, str], int] = {}
    for rp in sorted(V52_WAVE_REPORTS_DIR.glob("*.json")):
        fname_l = rp.name.lower()
        if fname_l.startswith("w7_"):
            continue
        if "DJI30" not in rp.name.upper():
            continue
        try:
            d = json.loads(rp.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(d, dict):
            continue
        rep_sym = str(d.get("symbol", "")).strip().upper()
        if rep_sym and rep_sym != "DJI30":
            continue
        for c in (d.get("top_positive_components") or []):
            if not isinstance(c, dict) or "components" in c:
                continue
            c_sym = str(c.get("symbol", "DJI30")).strip().upper()
            if c_sym != "DJI30" or c_sym in FORBIDDEN_SYMBOLS:
                continue
            fam = str(c.get("family", "")).strip().upper()
            if fam not in FAMILY_NAMES:
                continue
            params = c.get("params")
            if not isinstance(params, dict):
                continue
            try:
                tf_val = int(c.get("tf", 0))
            except (TypeError, ValueError):
                continue
            if not (15 <= tf_val <= MAX_TIMEFRAME_MIN):
                continue
            key = (fam, tf_val, json.dumps(params, sort_keys=True))
            if key in key_idx:
                pos = key_idx[key]
                if float(c.get("diag_score") or 0.0) > float(out[pos].get("diag_score") or 0.0):
                    out[pos] = c
                continue
            key_idx[key] = len(out)
            out.append(c)
    return out


def _build_fx_new24_steps(
    symbols: Sequence[str],
    *,
    raw_cutoff_sec: int,
    meta_budget_sec: int,
) -> List[Dict[str, Any]]:
    steps: List[Dict[str, Any]] = []
    for sym in symbols:
        for pack_name, families_csv in NEW_TA_PACKS:
            steps.append({
                "name": f"{sym}__{pack_name}_H1H4",
                "cutoff_sec": raw_cutoff_sec,
                "cmd": [
                    "ta_edge_sop/symbol_miner_10yr.py",
                    "--symbol", sym,
                    "--family", pack_name,
                    "--families", families_csv,
                    "--timeframes", "60,120,180,240",
                    "--target-risk-usd", "95.0",
                    "--max-holdout-finalists", "10",
                    "--workers", "4",
                    "--out-dir", "/kaggle/working/new24_h1h4",
                ],
            })
            steps.append({
                "name": f"{sym}__{pack_name}_H6H8",
                "cutoff_sec": raw_cutoff_sec,
                "cmd": [
                    "ta_edge_sop/symbol_miner_10yr.py",
                    "--symbol", sym,
                    "--family", pack_name,
                    "--families", families_csv,
                    "--timeframes", "360,480",
                    "--target-risk-usd", "95.0",
                    "--max-holdout-finalists", "8",
                    "--workers", "4",
                    "--out-dir", "/kaggle/working/new24_h6h8",
                ],
            })
    steps.append({
        "name": "merge_fx_comps",
        "kind": "merge_fx_comps",
        "always_run": True,
        "prior_path": "/tmp/fx_prior_comps.json",
        "raw_dirs": ["/kaggle/working/new24_h1h4", "/kaggle/working/new24_h6h8"],
        "out_path": "/tmp/fx_new24_merged.json",
        "symbols": list(symbols),
    })
    steps.append({
        "name": f"FX_ROBUST_META__{'_'.join(symbols)}",
        "always_run": True,
        "cmd": [
            "ta_edge_sop/four_frontiers/fx_robust_meta_composer.py",
            "--symbols", ",".join(symbols),
            "--components-bundle", "/tmp/fx_new24_merged.json",
            "--input-root", "/tmp/ticks_10yr",
            "--strat-dir", "/tmp/repo/v5.2/strategies",
            "--out-dir", "/kaggle/working/new24_meta",
            "--max-holdout-finalists", "24",
            "--time-budget-sec", str(int(meta_budget_sec)),
        ],
    })
    return steps


def _build_dji30_new24_steps() -> List[Dict[str, Any]]:
    steps: List[Dict[str, Any]] = []
    for pack_name, families_csv in NEW_TA_PACKS:
        steps.append({
            "name": f"DJI30__{pack_name}_H1H4",
            "cutoff_sec": 25200,
            "cmd": [
                "ta_edge_sop/symbol_miner_10yr.py",
                "--symbol", "DJI30",
                "--family", pack_name,
                "--families", families_csv,
                "--timeframes", "60,120,180,240",
                "--target-risk-usd", "95.0",
                "--max-holdout-finalists", "10",
                "--workers", "2",
                "--out-dir", "/kaggle/working/dji30_new24_h1h4",
            ],
        })
        steps.append({
            "name": f"DJI30__{pack_name}_H6H8",
            "cutoff_sec": 25200,
            "cmd": [
                "ta_edge_sop/symbol_miner_10yr.py",
                "--symbol", "DJI30",
                "--family", pack_name,
                "--families", families_csv,
                "--timeframes", "360,480",
                "--target-risk-usd", "95.0",
                "--max-holdout-finalists", "10",
                "--workers", "2",
                "--out-dir", "/kaggle/working/dji30_new24_h6h8",
            ],
        })
    steps.append({
        "name": "merge_dji30_comps",
        "kind": "merge_dji30_comps",
        "always_run": True,
        "prior_path": "/tmp/dji30_prior_comps.json",
        "raw_dirs": ["/kaggle/working/dji30_new24_h1h4", "/kaggle/working/dji30_new24_h6h8"],
        "out_path": "/tmp/dji30_new24_comps.json",
    })
    steps.append({
        "name": "DJI30__W7_NEW24_C01_V2",
        "always_run": True,
        "cmd": [
            "ta_edge_sop/symbol_miner_10yr.py",
            "--symbol", "DJI30",
            "--family", "C01_V2",
            "--compose-v2",
            "--components-file", "/tmp/dji30_new24_comps.json",
            "--target-risk-usd", "95.0",
            "--max-holdout-finalists", "18",
            "--workers", "2",
            "--out-dir", "/kaggle/working/dji30_new24_c01v2",
            "--report-key", "w7_new24_c01_v2",
        ],
    })
    steps.append({
        "name": "DJI30__W7_NEW24_C01",
        "always_run": True,
        "cmd": [
            "ta_edge_sop/symbol_miner_10yr.py",
            "--symbol", "DJI30",
            "--family", "C01",
            "--compose",
            "--components-file", "/tmp/dji30_new24_comps.json",
            "--target-risk-usd", "95.0",
            "--max-holdout-finalists", "14",
            "--workers", "2",
            "--out-dir", "/kaggle/working/dji30_new24_c01",
            "--report-key", "w7_new24_c01",
        ],
    })
    return steps


def _slot_specs() -> List[Dict[str, Any]]:
    _verify_new_family_packs(check_family_names=False)
    user = str(get_instance_info(K1_IID)["username"]).strip()
    if user.lower() != "devchaudharyyyy":
        raise AssertionError(f"Expected K1 username 'devchaudharyyyy', got {user!r}")

    fx_euro_bundle, fx_euro_counts = _collect_fx_prior_components(FX_EURO_GBP_SYMBOLS)
    fx_anti_bundle, fx_anti_counts = _collect_fx_prior_components(FX_ANTIPODEAN_SYMBOLS)
    dji30_prior = _collect_dji30_prior_components()
    print(
        f"[W7 ASSETS] new_packs=3 ({_COVERED_NEW_FAMILIES}/24) | "
        f"euro_gbp_prior={fx_euro_counts} | antipodean_prior={fx_anti_counts} | "
        f"dji30_prior={len(dji30_prior)}",
        flush=True,
    )

    return [
        {
            "slot": "w7_cpu_fx_new24_euro_gbp",
            "accel": "cpu",
            "soft_budget_sec": 37800,
            "slug": f"{user}/trd-k1-w7-fx-new24-euro-gbp",
            "title": "TRD K1 W7 FX New24 Euro GBP",
            "datasets": [
                "devchaudharyyy2/trd-10yr-ticks-shard-2v2",
                "roboloxo/trd-10yr-fx-gbpnzd",
                f"{user}/{CODE_SYNC_SLUG}",
            ],
            "bundles": [
                {"kind": "json_file", "dest": "/tmp/fx_prior_comps.json", "b64": _b64_zlib_json(fx_euro_bundle)},
            ],
            "steps": _build_fx_new24_steps(
                FX_EURO_GBP_SYMBOLS,
                raw_cutoff_sec=37800 - 12600,
                meta_budget_sec=12600,
            ),
        },
        {
            "slot": "w7_tpu_fx_new24_antipodean",
            "accel": "tpu",
            "soft_budget_sec": 25200,
            "slug": f"{user}/trd-k1-w7-fx-new24-antipodean",
            "title": "TRD K1 W7 FX New24 Antipodean",
            "datasets": [
                "devchaudharyyy2/trd-10yr-ticks-shard-2v2",
                "devchaudharyyy2/trd-10yr-fx-nzdchf",
                f"{user}/{CODE_SYNC_SLUG}",
            ],
            "bundles": [
                {"kind": "json_file", "dest": "/tmp/fx_prior_comps.json", "b64": _b64_zlib_json(fx_anti_bundle)},
            ],
            "steps": _build_fx_new24_steps(
                FX_ANTIPODEAN_SYMBOLS,
                raw_cutoff_sec=25200 - 9000,
                meta_budget_sec=9000,
            ),
        },
        {
            "slot": "w7_gpu1_dji30_new24",
            "accel": "gpu",
            "soft_budget_sec": 37800,
            "slug": f"{user}/trd-k1-w7-dji30-new24",
            "title": "TRD K1 W7 DJI30 New24",
            "datasets": [
                "devchaudharyyy2/trd-10yr-macro-dji30",
                f"{user}/{CODE_SYNC_SLUG}",
            ],
            "bundles": [
                {"kind": "json_file", "dest": "/tmp/dji30_prior_comps.json", "b64": _b64_zlib_json(dji30_prior)},
            ],
            "steps": _build_dji30_new24_steps(),
        },
        {
            "slot": "w7_gpu2_fx_major_leg_ta",
            "accel": "gpu",
            "soft_budget_sec": 37800,
            "slug": f"{user}/trd-k1-w7-fx-major-leg-ta",
            "title": "TRD K1 W7 FX Major Leg TA",
            "datasets": [
                "devchaudharyyy2/trd-10yr-ticks-shard-1",
                "devchaudharyyy2/trd-10yr-ticks-shard-2v2",
                "devchaudharyyy2/trd-10yr-ticks-shard-4",
                "devchaudharyyy2/trd-10yr-ticks-shard-6",
                "roboloxo/trd-10yr-fx-gbpnzd",
                "devchaudharyyy2/trd-10yr-fx-nzdchf",
                f"{user}/{CODE_SYNC_SLUG}",
            ],
            "bundles": [],
            "steps": [
                {
                    "name": "FX_MAJOR_LEG_TA_ALL5",
                    "cmd": [
                        "ta_edge_sop/four_frontiers/major_leg_ta_miner.py",
                        "--symbols", ",".join(FX_5_SYMBOLS),
                        "--timeframes", "120,180,240,360,480",
                        "--input-root", "/tmp/ticks_10yr",
                        "--strat-dir", "/tmp/repo/v5.2/strategies",
                        "--out-dir", "/kaggle/working/major_leg_ta",
                        "--workers", "4",
                        "--max-holdout-finalists", "20",
                        "--time-budget-sec", "36000",
                    ],
                },
            ],
        },
    ]


def _validate_slot_code_and_payloads(
    slot_spec: Dict[str, Any],
    code: str,
    meta: Optional[Dict[str, Any]] = None,
) -> None:
    slot_id = slot_spec["slot"]
    ast.parse(code)

    code_u = code.upper()
    for bad in FORBIDDEN_SYMBOLS:
        if bad in code_u:
            raise AssertionError(f"Forbidden symbol {bad} found in {slot_id}!")

    for st in slot_spec["steps"]:
        cmd = [str(x) for x in st.get("cmd", [])]
        if "--timeframes" in cmd:
            tf_idx = cmd.index("--timeframes")
            tf_vals = [int(x.strip()) for x in cmd[tf_idx + 1].split(",") if x.strip()]
            if not tf_vals or any(tf <= 0 or tf > MAX_TIMEFRAME_MIN or tf % 60 != 0 for tf in tf_vals):
                raise AssertionError(f"Forbidden or non-integer-hour timeframe in {slot_id}: {tf_vals}")

    code_no_bundles = re.sub(r"^BUNDLES = .*$", "BUNDLES = []", code, flags=re.MULTILINE)
    bad_tok = re.search(r"\b(720|1440|90|150)\b", code_no_bundles)
    if bad_tok:
        raise AssertionError(f"Forbidden non-bundle timeframe token {bad_tok.group(0)!r} found in {slot_id} script!")

    def _walk_check_bundle(obj: Any) -> None:
        if isinstance(obj, dict):
            if "tf" in obj:
                tf_v = int(obj["tf"])
                if tf_v < 15 or tf_v > MAX_TIMEFRAME_MIN:
                    raise AssertionError(f"Forbidden timeframe {tf_v} outside [15,{MAX_TIMEFRAME_MIN}] in {slot_id} bundle!")
            for v in obj.values():
                _walk_check_bundle(v)
        elif isinstance(obj, list):
            for item in obj:
                _walk_check_bundle(item)

    for b in slot_spec["bundles"]:
        raw = zlib.decompress(base64.b64decode(b["b64"])).decode("utf-8")
        raw_u = raw.upper()
        for bad in FORBIDDEN_SYMBOLS:
            if bad in raw_u:
                raise AssertionError(f"Forbidden symbol {bad} found in decoded bundle of {slot_id}!")
        _walk_check_bundle(json.loads(raw))

    if meta is not None:
        if meta.get("is_private") is not True or meta.get("enable_internet") is not False:
            raise AssertionError(f"Invalid privacy/internet metadata on {slot_id}: {meta}")
        if not str(meta.get("id", "")).startswith("devchaudharyyyy/trd-k1-w7-"):
            raise AssertionError(f"Invalid slug prefix on {slot_id}: {meta.get('id')}")


def build_slot_configs(slot_filter: Optional[List[str]] = None) -> List[Dict[str, Any]]:
    specs = _slot_specs()
    if slot_filter:
        wanted = {s.strip() for s in slot_filter if s.strip()}
        specs = [sp for sp in specs if sp["slot"] in wanted]
        if not specs:
            raise ValueError(f"No Wave 7 slots matched filter {sorted(wanted)}")

    out: List[Dict[str, Any]] = []
    for sp in specs:
        code = (
            KERNEL_TEMPLATE
            .replace("__SLOT_ID__", sp["slot"])
            .replace("__ACCEL__", sp["accel"].upper())
            .replace("__SOFT_BUDGET_SEC__", str(int(sp["soft_budget_sec"])))
            .replace("__BUNDLES_LITERAL__", repr(sp["bundles"]))
            .replace("__STEPS_LITERAL__", repr(sp["steps"]))
        )
        _validate_slot_code_and_payloads(sp, code)
        out.append({**sp, "code": code})
    return out


def stage_slots(slots: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    staged: List[Dict[str, Any]] = []
    for s in slots:
        code = s["code"]
        acc = s["accel"].lower()
        meta = {
            "id": s["slug"],
            "title": s["title"],
            "code_file": "run_w7.py",
            "language": "python",
            "kernel_type": "script",
            "is_private": True,
            "enable_gpu": (acc == "gpu"),
            "enable_tpu": (acc == "tpu"),
            "enable_internet": False,
            "dataset_sources": list(s["datasets"]),
            "competition_sources": [],
            "kernel_sources": [],
        }
        _validate_slot_code_and_payloads(s, code, meta=meta)

        kdir = WORK_ROOT / "kernels" / s["slot"]
        if kdir.exists():
            shutil.rmtree(kdir, ignore_errors=True)
        kdir.mkdir(parents=True, exist_ok=True)
        (kdir / "run_w7.py").write_text(code, encoding="utf-8")
        (kdir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

        size_kb = round(len(code.encode("utf-8")) / 1024.0, 1)
        staged.append({
            "slot": s["slot"],
            "accel": acc,
            "slug": s["slug"],
            "title": s["title"],
            "datasets": s["datasets"],
            "steps_count": len(s["steps"]),
            "kdir": str(kdir),
            "script_kb": size_kb,
            "url": f"https://www.kaggle.com/code/{s['slug']}",
        })
    return staged


def _merge_manifest_rows(existing_by_slot: Dict[str, Dict[str, Any]], updated: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    by_slot = dict(existing_by_slot)
    for row in updated:
        by_slot[row["slot"]] = row
    out = [by_slot[k] for k in SLOT_ORDER if k in by_slot]
    for k, v in by_slot.items():
        if k not in SLOT_ORDER:
            out.append(v)
    return out


def _save_manifest(staged: List[Dict[str, Any]], extra: Optional[Dict[str, Any]] = None) -> None:
    WORK_ROOT.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {
        "instance": K1_IID,
        "username": get_instance_info(K1_IID)["username"],
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "slots": staged,
    }
    if extra:
        payload.update(extra)
    MANIFEST_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _parse_slot_filter(slots_arg: str) -> Optional[List[str]]:
    if not slots_arg.strip():
        return None
    return [x.strip() for x in slots_arg.split(",") if x.strip()]


def cmd_dry_run(slot_filter: Optional[List[str]] = None) -> None:
    print("=== K1 WAVE 7 OVERNIGHT DRY-RUN ===", flush=True)
    _verify_new_family_packs(check_family_names=True)
    slots = build_slot_configs(slot_filter)
    staged = stage_slots(slots)
    _save_manifest(staged, {"mode": "dry_run"})
    for rec in staged:
        print(
            f"[DRY-RUN OK] {rec['slot']:<27} | accel={rec['accel'].upper():<3} | "
            f"steps={rec['steps_count']:>2} | script={rec['script_kb']:>6.1f} KB | "
            f"ds={len(rec['datasets'])} | {rec['slug']}",
            flush=True,
        )
    print(f"Manifest saved -> {MANIFEST_PATH}", flush=True)


def cmd_push(skip_sync: bool = False, slot_filter: Optional[List[str]] = None) -> None:
    _verify_new_family_packs(check_family_names=True)
    if not skip_sync:
        print("Syncing code + v5.2/strategies to K1...", flush=True)
        rc = sync_all_accounts([K1_IID])
        if rc != 0:
            raise RuntimeError(f"sync_all_accounts([1]) failed with rc={rc}")

    slots = build_slot_configs(slot_filter)
    staged = stage_slots(slots)

    existing_by_slot: Dict[str, Dict[str, Any]] = {}
    if slot_filter and MANIFEST_PATH.exists():
        try:
            old = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
            for row in old.get("slots", []):
                existing_by_slot[row["slot"]] = row
        except Exception:
            pass

    for idx, rec in enumerate(staged):
        if idx > 0:
            print(f"  [PACE] Waiting {int(PUSH_PACE_SEC)}s before pushing next Wave 7 K1 slot...", flush=True)
            time.sleep(PUSH_PACE_SEC)
        out = ""
        rc = -1
        for att in range(3):
            r = run_kaggle_cli(K1_IID, ["kernels", "push", "-p", rec["kdir"]], check=False, capture_output=True)
            rc = int(r.returncode)
            out = ((r.stdout or "") + "\n" + (r.stderr or "")).strip()
            if rc == 0 and "successfully pushed" in out.lower():
                break
            out_l = out.lower()
            if att < 2 and any(tok in out_l for tok in ("429", "connection aborted", "jsondecodeerror", "502", "503", "504", "timed out")):
                print(f"  [RETRY {rec['slot']}] transient push error (attempt {att + 1}/3); sleeping {15 * (att + 1)}s...", flush=True)
                time.sleep(15.0 * (att + 1))
                continue
            break
        rec["push_rc"] = rc
        rec["push_out"] = out
        rec["pushed_at_utc"] = datetime.now(timezone.utc).isoformat()
        print(f"[PUSH {rec['slot']}] rc={rc} | {out}", flush=True)
        if rc != 0 or "successfully pushed" not in out.lower():
            merged = _merge_manifest_rows(existing_by_slot, staged)
            _save_manifest(merged, {"mode": "partial_push_error"})
            raise RuntimeError(f"Push failed on {rec['slot']}: {out}")

    merged = _merge_manifest_rows(existing_by_slot, staged)
    _save_manifest(merged, {"mode": "pushed"})
    print(f"Pushed {len(staged)} Wave 7 K1 slot(s) cleanly! Manifest -> {MANIFEST_PATH}", flush=True)


def cmd_status() -> List[Dict[str, Any]]:
    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(f"Missing manifest: {MANIFEST_PATH}")
    m = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    rows = []
    print("\n=== K1 WAVE 7 OVERNIGHT STATUS ===", flush=True)
    with build_kaggle_client(K1_IID) as kc:
        for s in m.get("slots", []):
            owner, slug = str(s["slug"]).split("/", 1)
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
            rows.append({**s, "status": st_str, "failure_message": fm})
            print(
                f"  {s['slot']:<27} | {s['accel'].upper():<3} | {st_str:<28} | fail={fm!r}",
                flush=True,
            )
            time.sleep(0.25)
    return rows


def _extract_comb_ann(ho_viab: Dict[str, Any], h15: Dict[str, Any], h21: Dict[str, Any]) -> float:
    for k in ("comb_ann_return_pct", "comb_ann_pct", "combined_ann_return_pct"):
        if k in ho_viab and ho_viab[k] is not None:
            return float(ho_viab[k])
    t15 = float(h15.get("total_return_pct", 0.0))
    t21 = float(h21.get("total_return_pct", 0.0))
    yrs = float(h15.get("years", 1.9231)) + float(h21.get("years", 1.9231))
    return (t15 + t21) / max(yrs, 0.1)


def _harvest_report_dst_name(slot: str, dl_dir: Path, rp: Path) -> str:
    slot_short = slot.replace("w7_", "", 1).split("_", 1)[0]
    rel = rp.relative_to(dl_dir)
    if len(rel.parts) == 1:
        parent_or_name = rp.name
    else:
        parent_tag = "_".join(rel.parts[:-1])
        parent_or_name = f"{parent_tag}_{rp.name}"
    prefix = f"w7_{slot_short}_"
    return parent_or_name if parent_or_name.startswith(prefix) else f"{prefix}{parent_or_name}"


def cmd_harvest() -> None:
    statuses = cmd_status()
    HARVEST_DIR.mkdir(parents=True, exist_ok=True)
    V52_WAVE_REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    summary_rows = []
    copied_reports = 0
    saved_strategies: List[str] = []

    for s in statuses:
        slot = s["slot"]
        slug = s["slug"]
        if "COMPLETE" not in s["status"].upper() and "ERROR" not in s["status"].upper():
            print(f"[HARVEST SKIP] {slot}: status={s['status']} (still running/queued)", flush=True)
            continue

        dl_dir = HARVEST_DIR / slot
        if dl_dir.exists():
            shutil.rmtree(dl_dir, ignore_errors=True)
        dl_dir.mkdir(parents=True, exist_ok=True)
        r = run_kaggle_cli(K1_IID, ["kernels", "output", slug, "-p", str(dl_dir)], check=False, capture_output=True)
        out = ((r.stdout or "") + "\n" + (r.stderr or "")).strip()
        print(f"[HARVEST DL] {slot} rc={r.returncode} | {out[:180]}", flush=True)

        slot_certs = 0
        slot_reps = 0
        for rp in sorted(dl_dir.rglob("*_report.json")):
            dst_name = _harvest_report_dst_name(slot, dl_dir, rp)
            shutil.copy2(rp, V52_WAVE_REPORTS_DIR / dst_name)
            copied_reports += 1
            slot_reps += 1
            try:
                d = json.loads(rp.read_text(encoding="utf-8"))
                sym = str(d.get("symbol", "")).upper()
                if not sym or sym in FORBIDDEN_SYMBOLS:
                    continue
                for fin in (d.get("finalists") or []):
                    tier = str(fin.get("holdout_tier", ""))
                    if tier not in CERTIFIED_TIERS:
                        continue
                    hv = fin.get("holdout_viability") or {}
                    h15 = fin.get("holdout_15_19") or fin.get("holdout_era_a") or {}
                    h21 = fin.get("holdout_21_26") or fin.get("holdout_era_b") or {}
                    comb_ann = _extract_comb_ann(hv, h15, h21)
                    if comb_ann < 5.00:
                        continue
                    cid = str(fin.get("candidate_id", "")).strip()
                    if not cid:
                        continue
                    code_str = fin.get("code_str")
                    if not code_str:
                        local_py = rp.parent / f"{cid}.py"
                        cand_py = local_py if local_py.is_file() else next((p for p in dl_dir.rglob(f"{cid}.py")), None)
                        if cand_py is not None:
                            code_str = cand_py.read_text(encoding="utf-8")
                    if not code_str:
                        continue
                    for bad in FORBIDDEN_SYMBOLS:
                        if bad in code_str.upper():
                            raise AssertionError(f"Forbidden symbol {bad} in harvested strategy {sym}/{cid}")
                    ast.parse(code_str)
                    out_sym_dir = V52_STRATEGIES_DIR / sym
                    out_sym_dir.mkdir(parents=True, exist_ok=True)
                    dst_py = out_sym_dir / f"{cid}.py"
                    dst_py.write_text(code_str, encoding="utf-8")
                    saved_strategies.append(f"{sym}/{cid}.py ({comb_ann:+.2f}%, {tier})")
                    slot_certs += 1
            except Exception as exc:
                print(f"  [HARVEST PARSE WARN] {rp.name}: {exc}", flush=True)

        summary_rows.append((slot, s["status"], slot_reps, slot_certs))

    print("\n=== WAVE 7 HARVEST SUMMARY ===", flush=True)
    for row in summary_rows:
        print(f"  {row[0]:<27} | {row[1]:<28} | reports={row[2]} | certified={row[3]}", flush=True)
    print(f"Copied reports -> {V52_WAVE_REPORTS_DIR}: {copied_reports}", flush=True)
    print(f"Newly certified strategies saved to v5.2/strategies/: {len(saved_strategies)}", flush=True)
    for item in saved_strategies:
        print("  +", item, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Wave 7 K1 4-Slot Overnight Blitz Orchestrator")
    parser.add_argument("--dry-run", action="store_true", help="Stage & verify all 4 Wave 7 K1 scripts locally")
    parser.add_argument("--push", action="store_true", help="Sync code to K1 and push Wave 7 slots")
    parser.add_argument("--skip-sync", action="store_true", help="Skip code sync before --push")
    parser.add_argument("--slots", default="", help="Optional comma-separated subset of slot IDs")
    parser.add_argument("--status", action="store_true", help="Check live status of Wave 7 K1 slots")
    parser.add_argument("--harvest", action="store_true", help="Download outputs & promote >=5%% certified strategies into v5.2")
    args = parser.parse_args()

    slot_filter = _parse_slot_filter(args.slots)
    if args.dry_run:
        cmd_dry_run(slot_filter)
    elif args.push:
        cmd_push(skip_sync=args.skip_sync, slot_filter=slot_filter)
    elif args.harvest:
        cmd_harvest()
    elif args.status or True:
        cmd_status()


if __name__ == "__main__":
    main()
