#!/usr/bin/env python3
"""
Wave 5 K1 4-Slot Overnight Blitz Orchestrator
(`scripts/dispatch_k1_wave5_overnight.py`)
============================================
Builds, dry-tests, pushes, monitors, and harvests all 4 concurrent `K1`
(`devchaudharyyyy`) Wave 5 discovery & holdout slots (`2 GPU + 1 CPU + 1 TPU`):

  1. K1 GPU#1 (`w5_gpu1_dji30_imr_robust`): `devchaudharyyyy/trd-k1-w5-dji30-imr-robust`
     Runs `index_micro_and_robust_miner` (`ix_micro_12` + `ix_robust_comp` +
     `ix_robust_comp_v2`) on `DJI30` strictly with `--input-root /kaggle/input`
     plus the 11 bundled `dji30_ix_components/*_disc_components.json` files.
  2. K1 GPU#2 (`w5_gpu2_dji30_cross_univ`): `devchaudharyyyy/trd-k1-w5-dji30-cross-univ`
     Runs `index_micro_and_robust_miner` (`ix_cross_universal` + `ix_robust_comp_v2`)
     on `DJI30` across `{DJI30, SPXUSD, UKXGBP, FRXEUR, HKXHKD}` with
     `--input-root /kaggle/input`.
  3. K1 CPU   (`w5_cpu_fx_robust_meta`): `devchaudharyyyy/trd-k1-w5-fx-robust-meta`
     Runs `fx_robust_meta_composer.py` across `{EURGBP, EURCHF, GBPNZD, AUDNZD, NZDCHF}`
     over all bundled positive `TA/F/G/T + FXS` components with circuit-breaker presets.
  4. K1 TPU   (`w5_tpu_fx_regime_inv`): `devchaudharyyyy/trd-k1-w5-fx-regime-inv`
     Runs `fx_regime_invariant_miner.py` (`FRI_01..FRI_08`) across `{EURGBP, EURCHF,
     GBPNZD, AUDNZD, NZDCHF}`.

Guardrails:
  - Strictly `K1` only (`devchaudharyyyy`), `"is_private": true`, `"enable_internet": false`.
  - Zero operational references to forbidden symbols in pushed kernels.
  - Only promotes Dual-Era Holdout `CERTIFIED_TIERS` strategies with `comb_ann >= 5.00%`.

Usage:
  .venv\\Scripts\\python.exe -u scripts/dispatch_k1_wave5_overnight.py --dry-run
  .venv\\Scripts\\python.exe -u scripts/dispatch_k1_wave5_overnight.py --push --skip-sync
  .venv\\Scripts\\python.exe -u scripts/dispatch_k1_wave5_overnight.py --status
  .venv\\Scripts\\python.exe -u scripts/dispatch_k1_wave5_overnight.py --harvest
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
import shutil
import sys
import time
from typing import Any, Dict, List, Optional, Tuple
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
WORK_ROOT = ROOT_DIR / "scratch" / "k1_wave5_overnight"
MANIFEST_PATH = WORK_ROOT / "manifest.json"
HARVEST_DIR = WORK_ROOT / "harvest"
V52_WAVE_REPORTS_DIR = ROOT_DIR / "v5.2" / "wave_reports"
V52_STRATEGIES_DIR = ROOT_DIR / "v5.2" / "strategies"

FX_5_SYMBOLS: Tuple[str, ...] = ("EURGBP", "EURCHF", "GBPNZD", "AUDNZD", "NZDCHF")
FORBIDDEN_SYMBOLS: Tuple[str, ...] = (
    "USDJPY", "USATECHIDXUSD", "NSXUSD", "AUDCAD", "EURNZD", "GBPCHF", "NZDCAD",
)

KERNEL_TEMPLATE = r'''#!/usr/bin/env python3
"""TRD K1 Wave 5 Overnight Kernel: __SLOT_ID__ (__ACCEL__)"""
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
    "EURGBP", "EURCHF", "AUDNZD", "GBPNZD", "NZDCHF",
    "SPXUSD", "DJI30", "UKXGBP", "FRXEUR", "HKXHKD", "XAUUSD",
}
WORK_OUT = Path("/kaggle/working")
SOFT_BUDGET_SEC = __SOFT_BUDGET_SEC__
BUNDLES = __BUNDLES_LITERAL__
STEPS = __STEPS_LITERAL__


def _locate_code_sync(k_in: Path) -> Path:
    for marker in ("fx_robust_meta_composer.py", "fx_regime_invariant_miner.py", "index_micro_and_robust_miner.py"):
        for p in sorted(k_in.rglob(marker)):
            if p.is_file() and p.parent.name == "four_frontiers":
                return p.parent.parent.parent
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

    seen_dirs = set()
    for era_dir in sorted(k_in.rglob("era_*")):
        if not era_dir.is_dir():
            continue
        sym_dir = era_dir.parent
        if sym_dir in seen_dirs:
            continue
        seen_dirs.add(sym_dir)
        era_count = len([d for d in sym_dir.glob("era_*") if d.is_dir()])
        if era_count < 2:
            continue
        sym = _infer_symbol(sym_dir)
        if sym and sym not in linked_vaults:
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
            for fname, payload in json.loads(raw).items():
                (out_d / fname).write_text(json.dumps(payload), encoding="utf-8")
            print(f"[BUNDLE DIR] {out_d} files={len(json.loads(raw))}", flush=True)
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


def _run_step(name: str, cmd: list, env: dict, t0: float, progress: list) -> int:
    elapsed = time.time() - t0
    if elapsed >= SOFT_BUDGET_SEC:
        print(f"[BUDGET SKIP] {name} (elapsed={elapsed:.0f}s >= {SOFT_BUDGET_SEC}s)", flush=True)
        progress.append({"step": name, "status": "SKIPPED_BUDGET", "elapsed_s": round(elapsed, 1)})
        (WORK_OUT / "slot_progress.json").write_text(json.dumps({"steps": progress}, indent=2), encoding="utf-8")
        return -2
    st = time.time()
    print(f"\n>>> [W5 STEP START] {name} | t+{elapsed:.0f}s | cmd={' '.join(str(x) for x in cmd)}", flush=True)
    rc = -1
    try:
        res = subprocess.run([sys.executable, "-u", *cmd], env=env, check=False)
        rc = int(res.returncode)
    except Exception as exc:
        print(f"<<< [W5 STEP EXC] {name}: {exc}", flush=True)
    dur = round(time.time() - st, 1)
    status = "OK" if rc == 0 else f"ERR_{rc}"
    print(f"<<< [W5 STEP DONE] {name} status={status} dur={dur}s", flush=True)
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
        rc = _run_step(st["name"], st["cmd"], env, t0, progress)
        if rc == 0:
            any_ok = True
    print(f"[W5 SLOT COMPLETE __SLOT_ID__] total_elapsed={time.time() - t0:.1f}s", flush=True)
    if not any_ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
'''


def _b64_zlib_json(obj: Any) -> str:
    raw = json.dumps(obj, separators=(",", ":")).encode("utf-8")
    return base64.b64encode(zlib.compress(raw, level=9)).decode("ascii")


def _load_dji30_ix_bundle() -> Tuple[str, int]:
    ix_dir = ROOT_DIR / "scratch" / "new6_ta_waves" / "dji30_ix_components"
    ix_files = sorted(ix_dir.glob("*_disc_components.json"))
    if not ix_files:
        raise FileNotFoundError(f"Missing *_disc_components.json in {ix_dir}")
    bundle = {p.name: json.loads(p.read_text(encoding="utf-8")) for p in ix_files}
    return _b64_zlib_json(bundle), len(bundle)


def _collect_fx_meta_components() -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, int]]:
    supported_fams = set(FAMILY_NAMES) | set(FXS_FAMILIES)
    out: Dict[str, List[Dict[str, Any]]] = {s: [] for s in FX_5_SYMBOLS}
    counts: Dict[str, int] = {}
    for sym in FX_5_SYMBOLS:
        seen = set()
        for rp in sorted(V52_WAVE_REPORTS_DIR.glob("*.json")):
            if sym not in rp.name.upper():
                continue
            try:
                d = json.loads(rp.read_text(encoding="utf-8"))
            except Exception:
                continue
            for c in (d.get("top_positive_components") or []):
                if not isinstance(c, dict):
                    continue
                fam = str(c.get("family", "")).upper()
                if fam not in supported_fams:
                    continue
                key = str(c.get("candidate_id") or "") or f"{fam}_{c.get('tf')}_{json.dumps(c.get('params', {}), sort_keys=True)}"
                if key in seen:
                    continue
                seen.add(key)
                out[sym].append(c)
        counts[sym] = len(out[sym])
    return out, counts


def _slot_specs() -> List[Dict[str, Any]]:
    user = str(get_instance_info(K1_IID)["username"]).strip()
    ix_b64, n_ix = _load_dji30_ix_bundle()
    fx_bundle, fx_counts = _collect_fx_meta_components()
    fx_b64 = _b64_zlib_json(fx_bundle)
    print(f"[W5 ASSETS] dji30_ix_files={n_ix} | fx_meta_components={fx_counts}", flush=True)

    return [
        {
            "slot": "w5_gpu1_dji30_imr_robust",
            "accel": "gpu",
            "soft_budget_sec": 37800,
            "slug": f"{user}/trd-k1-w5-dji30-imr-robust",
            "title": "TRD K1 W5 DJI30 IMR Robust",
            "datasets": [
                "devchaudharyyy2/trd-10yr-macro-dji30",
                f"{user}/{CODE_SYNC_SLUG}",
            ],
            "bundles": [
                {"kind": "dir_map", "dest": "/tmp/dji30_ix_comps", "b64": ix_b64},
            ],
            "steps": [
                {
                    "name": "DJI30__W5_IMR_MICRO12",
                    "cmd": [
                        "-m", "ta_edge_sop.four_frontiers.index_micro_and_robust_miner",
                        "--symbol", "DJI30", "--mode", "ix_micro_12",
                        "--input-root", "/kaggle/input",
                        "--out-dir", "/kaggle/working/imr_m12",
                        "--strat-dir", "/tmp/repo/v5.2/strategies",
                        "--work-dir", "/tmp/dji30_imr_cache",
                        "--n-finalists", "18", "--workers", "2", "--report-tag", "w5_m12",
                    ],
                },
                {
                    "name": "DJI30__W5_IMR_ROBUST_COMP",
                    "cmd": [
                        "-m", "ta_edge_sop.four_frontiers.index_micro_and_robust_miner",
                        "--symbol", "DJI30", "--mode", "ix_robust_comp",
                        "--input-root", "/kaggle/input",
                        "--comp-dirs", "/tmp/dji30_ix_comps,/kaggle/working/imr_m12",
                        "--out-dir", "/kaggle/working/imr_rc1",
                        "--strat-dir", "/tmp/repo/v5.2/strategies",
                        "--work-dir", "/tmp/dji30_imr_cache",
                        "--n-finalists", "28", "--workers", "2", "--report-tag", "w5_rc1",
                    ],
                },
                {
                    "name": "DJI30__W5_IMR_ROBUST_COMP_V2",
                    "cmd": [
                        "-m", "ta_edge_sop.four_frontiers.index_micro_and_robust_miner",
                        "--symbol", "DJI30", "--mode", "ix_robust_comp_v2",
                        "--input-root", "/kaggle/input",
                        "--comp-dirs", "/tmp/dji30_ix_comps,/kaggle/working/imr_m12",
                        "--out-dir", "/kaggle/working/imr_rc2",
                        "--strat-dir", "/tmp/repo/v5.2/strategies",
                        "--work-dir", "/tmp/dji30_imr_cache",
                        "--n-finalists", "28", "--workers", "2", "--report-tag", "w5_rc2",
                    ],
                },
            ],
        },
        {
            "slot": "w5_gpu2_dji30_cross_univ",
            "accel": "gpu",
            "soft_budget_sec": 37800,
            "slug": f"{user}/trd-k1-w5-dji30-cross-univ",
            "title": "TRD K1 W5 DJI30 Cross Univ",
            "datasets": [
                "devchaudharyyy2/trd-10yr-macro-dji30",
                "devchaudharyyy2/trd-10yr-macro-spxusd",
                "devchaudharyyy2/trd-10yr-macro-ukxgbp",
                "devchaudharyyy2/trd-10yr-macro-frxeur",
                "devchaudharyyy2/trd-10yr-macro-hkxhkd",
                f"{user}/{CODE_SYNC_SLUG}",
            ],
            "bundles": [
                {"kind": "dir_map", "dest": "/tmp/dji30_ix_comps", "b64": ix_b64},
            ],
            "steps": [
                {
                    "name": "DJI30__W5_IX_CROSS_UNIV",
                    "cmd": [
                        "-m", "ta_edge_sop.four_frontiers.index_micro_and_robust_miner",
                        "--symbol", "DJI30", "--mode", "ix_cross_universal",
                        "--input-root", "/kaggle/input",
                        "--out-dir", "/kaggle/working/imr_xuniv",
                        "--strat-dir", "/tmp/repo/v5.2/strategies",
                        "--work-dir", "/tmp/dji30_xuniv_cache",
                        "--n-finalists", "20", "--workers", "2", "--report-tag", "w5_xuniv",
                    ],
                },
                {
                    "name": "DJI30__W5_IX_XUNIV_ROBUST_V2",
                    "cmd": [
                        "-m", "ta_edge_sop.four_frontiers.index_micro_and_robust_miner",
                        "--symbol", "DJI30", "--mode", "ix_robust_comp_v2",
                        "--input-root", "/kaggle/input",
                        "--comp-dirs", "/tmp/dji30_ix_comps,/kaggle/working/imr_xuniv",
                        "--out-dir", "/kaggle/working/imr_xuniv_rc2",
                        "--strat-dir", "/tmp/repo/v5.2/strategies",
                        "--work-dir", "/tmp/dji30_xuniv_cache",
                        "--n-finalists", "28", "--workers", "2", "--report-tag", "w5_xuniv_rc2",
                    ],
                },
            ],
        },
        {
            "slot": "w5_cpu_fx_robust_meta",
            "accel": "cpu",
            "soft_budget_sec": 37800,
            "slug": f"{user}/trd-k1-w5-fx-robust-meta",
            "title": "TRD K1 W5 FX Robust Meta",
            "datasets": [
                "devchaudharyyy2/trd-10yr-ticks-shard-2v2",
                "roboloxo/trd-10yr-fx-gbpnzd",
                "devchaudharyyy2/trd-10yr-fx-nzdchf",
                f"{user}/{CODE_SYNC_SLUG}",
            ],
            "bundles": [
                {"kind": "json_file", "dest": "/tmp/fx_meta_components.json", "b64": fx_b64},
            ],
            "steps": [
                {
                    "name": "FX_ROBUST_META_ALL5",
                    "cmd": [
                        "ta_edge_sop/four_frontiers/fx_robust_meta_composer.py",
                        "--symbols", "EURGBP,EURCHF,GBPNZD,AUDNZD,NZDCHF",
                        "--components-bundle", "/tmp/fx_meta_components.json",
                        "--input-root", "/tmp/ticks_10yr",
                        "--strat-dir", "/tmp/repo/v5.2/strategies",
                        "--out-dir", "/kaggle/working",
                        "--max-holdout-finalists", "24",
                        "--time-budget-sec", "37000",
                    ],
                },
            ],
        },
        {
            "slot": "w5_tpu_fx_regime_inv",
            "accel": "tpu",
            "soft_budget_sec": 25200,
            "slug": f"{user}/trd-k1-w5-fx-regime-inv",
            "title": "TRD K1 W5 FX Regime Inv",
            "datasets": [
                "devchaudharyyy2/trd-10yr-ticks-shard-2v2",
                "roboloxo/trd-10yr-fx-gbpnzd",
                "devchaudharyyy2/trd-10yr-fx-nzdchf",
                f"{user}/{CODE_SYNC_SLUG}",
            ],
            "bundles": [],
            "steps": [
                {
                    "name": "FX_REGIME_INV_ALL5",
                    "cmd": [
                        "ta_edge_sop/four_frontiers/fx_regime_invariant_miner.py",
                        "--symbols", "EURGBP,EURCHF,GBPNZD,AUDNZD,NZDCHF",
                        "--input-root", "/tmp/ticks_10yr",
                        "--strat-dir", "/tmp/repo/v5.2/strategies",
                        "--out-dir", "/kaggle/working",
                        "--workers", "4",
                        "--max-holdout-finalists", "20",
                        "--time-budget-sec", "24500",
                    ],
                },
            ],
        },
    ]


def build_slot_configs(slot_filter: Optional[List[str]] = None) -> List[Dict[str, Any]]:
    specs = _slot_specs()
    if slot_filter:
        wanted = {s.strip() for s in slot_filter if s.strip()}
        specs = [sp for sp in specs if sp["slot"] in wanted]
        if not specs:
            raise ValueError(f"No Wave 5 slots matched filter {sorted(wanted)}")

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
        out.append({**sp, "code": code})
    return out


def stage_slots(slots: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    staged: List[Dict[str, Any]] = []
    for s in slots:
        code = s["code"]
        ast.parse(code)
        for bad in FORBIDDEN_SYMBOLS:
            if bad in code.upper():
                raise AssertionError(f"Forbidden symbol {bad} found in {s['slot']}!")

        kdir = WORK_ROOT / "kernels" / s["slot"]
        if kdir.exists():
            shutil.rmtree(kdir, ignore_errors=True)
        kdir.mkdir(parents=True, exist_ok=True)
        (kdir / "run_w5.py").write_text(code, encoding="utf-8")

        acc = s["accel"].lower()
        meta = {
            "id": s["slug"],
            "title": s["title"],
            "code_file": "run_w5.py",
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
        assert meta["is_private"] is True and meta["enable_internet"] is False
        assert meta["id"].startswith("devchaudharyyyy/trd-k1-w5-")
        (kdir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

        size_kb = round(len(code.encode("utf-8")) / 1024.0, 1)
        staged.append({
            "slot": s["slot"],
            "accel": acc,
            "slug": s["slug"],
            "title": s["title"],
            "datasets": s["datasets"],
            "kdir": str(kdir),
            "script_kb": size_kb,
            "url": f"https://www.kaggle.com/code/{s['slug']}",
        })
    return staged


def _merge_manifest_rows(existing_by_slot: Dict[str, Dict[str, Any]], updated: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    by_slot = dict(existing_by_slot)
    for row in updated:
        by_slot[row["slot"]] = row
    order = ["w5_gpu1_dji30_imr_robust", "w5_gpu2_dji30_cross_univ", "w5_cpu_fx_robust_meta", "w5_tpu_fx_regime_inv"]
    out = [by_slot[k] for k in order if k in by_slot]
    for k, v in by_slot.items():
        if k not in order:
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
    print("=== K1 WAVE 5 OVERNIGHT DRY-RUN ===", flush=True)
    slots = build_slot_configs(slot_filter)
    staged = stage_slots(slots)
    _save_manifest(staged, {"mode": "dry_run"})
    for rec in staged:
        print(
            f"[DRY-RUN OK] {rec['slot']:<26} | accel={rec['accel'].upper():<3} | "
            f"script={rec['script_kb']:>6.1f} KB | ds={len(rec['datasets'])} | {rec['slug']}",
            flush=True,
        )
    print(f"Manifest saved -> {MANIFEST_PATH}", flush=True)


def cmd_push(skip_sync: bool = False, slot_filter: Optional[List[str]] = None) -> None:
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
            print("  [PACE] Waiting 8s before pushing next Wave 5 K1 slot...", flush=True)
            time.sleep(8.0)
        r = run_kaggle_cli(K1_IID, ["kernels", "push", "-p", rec["kdir"]], check=False, capture_output=True)
        out = ((r.stdout or "") + "\n" + (r.stderr or "")).strip()
        rec["push_rc"] = int(r.returncode)
        rec["push_out"] = out
        rec["pushed_at_utc"] = datetime.now(timezone.utc).isoformat()
        print(f"[PUSH {rec['slot']}] rc={r.returncode} | {out}", flush=True)
        if r.returncode != 0 or "successfully pushed" not in out.lower():
            merged = _merge_manifest_rows(existing_by_slot, staged)
            _save_manifest(merged, {"mode": "partial_push_error"})
            raise RuntimeError(f"Push failed on {rec['slot']}: {out}")

    merged = _merge_manifest_rows(existing_by_slot, staged)
    _save_manifest(merged, {"mode": "pushed"})
    print(f"Pushed {len(staged)} Wave 5 K1 slot(s) cleanly! Manifest -> {MANIFEST_PATH}", flush=True)


def cmd_status() -> List[Dict[str, Any]]:
    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(f"Missing manifest: {MANIFEST_PATH}")
    m = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    rows = []
    print("\n=== K1 WAVE 5 OVERNIGHT STATUS ===", flush=True)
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
                f"  {s['slot']:<26} | {s['accel'].upper():<3} | {st_str:<28} | fail={fm!r}",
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

        slot_short = slot.replace("w5_", "", 1).split("_", 1)[0]
        slot_certs = 0
        slot_reps = 0
        for rp in sorted(dl_dir.rglob("*_report.json")):
            dst_name = f"w5_{slot_short}_{rp.name}" if not rp.name.startswith("w5_") else rp.name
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
                    code_str = fin.get("code_str")
                    if not code_str:
                        cid = str(fin.get("candidate_id", ""))
                        cand_py = next((p for p in dl_dir.rglob(f"{cid}.py")), None)
                        if cand_py:
                            code_str = cand_py.read_text(encoding="utf-8")
                    if not code_str:
                        continue
                    for bad in FORBIDDEN_SYMBOLS:
                        if bad in code_str.upper():
                            raise AssertionError(f"Forbidden symbol {bad} in harvested strategy {sym}/{fin.get('candidate_id')}")
                    ast.parse(code_str)
                    cid = str(fin["candidate_id"])
                    out_sym_dir = V52_STRATEGIES_DIR / sym
                    out_sym_dir.mkdir(parents=True, exist_ok=True)
                    dst_py = out_sym_dir / f"{cid}.py"
                    dst_py.write_text(code_str, encoding="utf-8")
                    saved_strategies.append(f"{sym}/{cid}.py ({comb_ann:+.2f}%, {tier})")
                    slot_certs += 1
            except Exception as exc:
                print(f"  [HARVEST PARSE WARN] {rp.name}: {exc}", flush=True)

        summary_rows.append((slot, s["status"], slot_reps, slot_certs))

    print("\n=== WAVE 5 HARVEST SUMMARY ===", flush=True)
    for row in summary_rows:
        print(f"  {row[0]:<26} | {row[1]:<28} | reports={row[2]} | certified={row[3]}", flush=True)
    print(f"Copied reports -> {V52_WAVE_REPORTS_DIR}: {copied_reports}", flush=True)
    print(f"Newly certified strategies saved to v5.2/strategies/: {len(saved_strategies)}", flush=True)
    for item in saved_strategies:
        print("  +", item, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Wave 5 K1 4-Slot Overnight Blitz Orchestrator")
    parser.add_argument("--dry-run", action="store_true", help="Stage & verify all 4 Wave 5 K1 scripts locally")
    parser.add_argument("--push", action="store_true", help="Sync code to K1 and push Wave 5 slots")
    parser.add_argument("--skip-sync", action="store_true", help="Skip code sync before --push")
    parser.add_argument("--slots", default="", help="Optional comma-separated subset of slot IDs")
    parser.add_argument("--status", action="store_true", help="Check live status of Wave 5 K1 slots")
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
