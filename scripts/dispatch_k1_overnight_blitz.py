#!/usr/bin/env python3
"""
4-Slot Overnight K1 Edge-Discovery Blitz Orchestrator
(`scripts/dispatch_k1_overnight_blitz.py`)
=====================================================
Builds, dry-tests, pushes, monitors, and harvests 4 parallel overnight `K1`
(`devchaudharyyyy`) Kaggle discovery & holdout kernels (`1 CPU + 2 GPU + 1 TPU`),
strictly enforcing `is_private: true`, `enable_internet: false`, zero forbidden
symbols, and >= 5.00% combined annual return certification:

  1. K1 CPU   : `trd-k1-ov-fx-fgt-euro-aud`  (`EURGBP`, `EURCHF`, `AUDNZD` F/G/T + Surg + C01/C01_V2)
  2. K1 GPU#1 : `trd-k1-ov-fx-fgt-gbp-nzd`   (`GBPNZD`, `NZDCHF` F/G/T + Surg + C01/C01_V2)
  3. K1 GPU#2 : `trd-k1-ov-dji30-deep-alpha` (`DJI30` `ix_micro_12` + `ix_robust_comp/_v2` + FGT Surg/Compose)
  4. K1 TPU   : `trd-k1-ov-fx-specialist-all5` (New `FXS_01..FXS_08` Wave 3 across all 5 new FX pairs)

Usage:
  .venv\\Scripts\\python.exe -u scripts/dispatch_k1_overnight_blitz.py --dry-run
  .venv\\Scripts\\python.exe -u scripts/dispatch_k1_overnight_blitz.py --push
  .venv\\Scripts\\python.exe -u scripts/dispatch_k1_overnight_blitz.py --status
  .venv\\Scripts\\python.exe -u scripts/dispatch_k1_overnight_blitz.py --harvest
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
WORK_ROOT = ROOT_DIR / "scratch" / "k1_overnight_blitz"
MANIFEST_PATH = WORK_ROOT / "manifest.json"
HARVEST_DIR = WORK_ROOT / "harvest"
V52_WAVE_REPORTS_DIR = ROOT_DIR / "v5.2" / "wave_reports"
V52_STRATEGIES_DIR = ROOT_DIR / "v5.2" / "strategies"

ALLOWED_MOUNT_SYMBOLS: Tuple[str, ...] = (
    "EURGBP", "EURCHF", "AUDNZD", "GBPNZD", "NZDCHF", "DJI30",
)
FORBIDDEN_SYMBOLS: Tuple[str, ...] = ("USDJPY", "USATECHIDXUSD", "NSXUSD", "AUDCAD", "EURNZD", "GBPCHF", "NZDCAD")

COMMON_ENV_BOOTSTRAP = r'''#!/usr/bin/env python3
"""TRD K1 Overnight Blitz Slot: __SLOT_ID__ (__ACCEL__)"""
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

ALLOWED_SYMS = {"EURGBP", "EURCHF", "AUDNZD", "GBPNZD", "NZDCHF", "DJI30"}
WORK_OUT = Path("/kaggle/working")
SOFT_BUDGET_SEC = __SOFT_BUDGET_SEC__


def _locate_code_sync(k_in: Path) -> Path:
    for marker in ("new5_fx_specialist_miner.py", "symbol_miner_10yr.py"):
        for p in sorted(k_in.rglob(marker)):
            if p.is_file():
                if p.parent.name == "four_frontiers":
                    return p.parent.parent.parent
                if p.parent.name == "ta_edge_sop":
                    return p.parent.parent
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
    hits = [
        p.name.replace("_disc_m15.parquet", "").upper()
        for p in sorted(sym_dir.glob("*_disc_m15.parquet"))
        if p.name.replace("_disc_m15.parquet", "").upper() in ALLOWED_SYMS
    ]
    if len(hits) == 1:
        return hits[0]
    return ""


def _bootstrap_repo_and_mounts() -> Tuple_Like:
    k_in = Path("/kaggle/input")
    code_src = _locate_code_sync(k_in)
    work_repo = Path("/tmp/repo")
    if work_repo.exists():
        shutil.rmtree(work_repo, ignore_errors=True)
    shutil.copytree(code_src, work_repo)

    ticks_root = Path("/tmp/ticks_10yr")
    ticks_root.mkdir(parents=True, exist_ok=True)
    linked_vaults = set()
    for era15 in sorted(k_in.rglob("era_2015_2019")):
        if not era15.is_dir():
            continue
        sym_dir = era15.parent
        if not (sym_dir / "era_2021_2026").is_dir():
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
    return work_repo, ticks_root, m15_root, env


def _run_step(name: str, cmd: list, env: dict, t0: float, progress: list) -> int:
    elapsed = time.time() - t0
    if elapsed >= SOFT_BUDGET_SEC:
        print(f"[BUDGET SKIP] {name} (elapsed={elapsed:.0f}s >= {SOFT_BUDGET_SEC}s)", flush=True)
        progress.append({"step": name, "status": "SKIPPED_BUDGET", "elapsed_s": round(elapsed, 1)})
        (WORK_OUT / "slot_progress.json").write_text(json.dumps({"steps": progress}, indent=2), encoding="utf-8")
        return -2
    st = time.time()
    print(f"\n>>> [STEP START] {name} | t+{elapsed:.0f}s | cmd={' '.join(str(x) for x in cmd)}", flush=True)
    try:
        r = subprocess.run(cmd, env=env, check=False)
        rc = int(r.returncode)
    except Exception as exc:
        print(f"<<< [STEP EXC] {name}: {exc}", flush=True)
        rc = -1
    dur = round(time.time() - st, 1)
    status = "OK" if rc == 0 else f"ERR_{rc}"
    print(f"<<< [STEP DONE] {name} status={status} dur={dur}s", flush=True)
    progress.append({"step": name, "status": status, "rc": rc, "dur_s": dur})
    (WORK_OUT / "slot_progress.json").write_text(json.dumps({"steps": progress}, indent=2), encoding="utf-8")
    return rc
'''.replace("Tuple_Like", "tuple")

FX_PIPELINE_BODY = r'''
PRIOR_BUNDLE_B64 = "__PRIOR_BUNDLE_B64__"
SYMBOLS = __SYMBOLS_LIST__
WORKERS = __WORKERS__

FGT_STEPS = [
    ("F_INTRA_A", "F01,F02,F03,F04,F05,F06", "30,60,120,180,240"),
    ("F_INTRA_B", "F07,F08,F09,F10,F11,F12", "30,60,120,180,240"),
    ("G_MAT_A", "G01,G02", "60,120,180,240"),
    ("G_MAT_B", "G03,G04", "60,120,180,240"),
    ("T_DEEP", "T01,T02,T03,T04", "60,120,180,240"),
]


def _merge_components_for_symbol(sym: str, prior_map: dict) -> list:
    merged = {}
    def _add(c: dict) -> None:
        if not isinstance(c, dict):
            return
        fam = str(c.get("family", "")).upper()
        if not fam:
            return
        key = str(c.get("candidate_id") or "") or f"{fam}_{c.get('tf')}_{json.dumps(c.get('params', {}), sort_keys=True)}"
        prev = merged.get(key)
        if prev is None or (float(c.get("diag_score", 0.0)) > float(prev.get("diag_score", 0.0))):
            merged[key] = c

    for c in (prior_map.get(sym) or []):
        _add(c)

    for rp in sorted(WORK_OUT.glob(f"{sym.lower()}_*_report.json")):
        if "_ov_" in rp.name:
            continue
        try:
            d = json.loads(rp.read_text(encoding="utf-8"))
            for c in (d.get("top_positive_components") or []):
                _add(c)
        except Exception as exc:
            print(f"[MERGE WARN] {rp.name}: {exc}", flush=True)

    rows = list(merged.values())
    rows.sort(
        key=lambda x: (
            2 if x.get("disc_tier") in ("STRICT_DISC", "HIGH_FREQ_DISC") else (1 if x.get("disc_tier", "REJECTED") != "REJECTED" else 0),
            float(x.get("diag_score", 0.0)),
        ),
        reverse=True,
    )
    return rows


def main() -> None:
    t0 = time.time()
    WORK_OUT.mkdir(parents=True, exist_ok=True)
    _work_repo, _ticks_root, _m15_root, env = _bootstrap_repo_and_mounts()
    prior_map = json.loads(zlib.decompress(base64.b64decode(PRIOR_BUNDLE_B64)).decode("utf-8")) if PRIOR_BUNDLE_B64 else {}
    progress = []

    for sym in SYMBOLS:
        for fam_tag, fams_csv, tfs_csv in FGT_STEPS:
            cmd = [
                sys.executable, "-u", "-m", "ta_edge_sop.symbol_miner_10yr",
                "--symbol", sym,
                "--family", fam_tag,
                "--families", fams_csv,
                "--timeframes", tfs_csv,
                "--max-holdout-finalists", "14",
                "--target-risk-usd", "85.0",
                "--workers", str(WORKERS),
                "--out-dir", str(WORK_OUT),
            ]
            _run_step(f"{sym}__{fam_tag}", cmd, env, t0, progress)

        merged = _merge_components_for_symbol(sym, prior_map)
        merged_path = Path(f"/tmp/merged_{sym}.json")
        merged_path.write_text(json.dumps(merged), encoding="utf-8")
        print(f"[MERGED {sym}] components={len(merged)} saved={merged_path}", flush=True)

        if merged:
            seeds_path = Path(f"/tmp/seeds_{sym}.json")
            seeds_path.write_text(json.dumps(merged[:16]), encoding="utf-8")
            _run_step(
                f"{sym}__OV_SURG",
                [
                    sys.executable, "-u", "-m", "ta_edge_sop.symbol_miner_10yr",
                    "--symbol", sym, "--family", "OV_SURG",
                    "--surgical-seeds-file", str(seeds_path),
                    "--max-holdout-finalists", "16", "--target-risk-usd", "85.0",
                    "--workers", str(WORKERS), "--out-dir", str(WORK_OUT),
                ],
                env, t0, progress,
            )

        if len(merged) >= 2:
            for mflag, rkey, r_usd, mf in (
                ("--compose", "ov_c01", "85.0", "18"),
                ("--compose-v2", "ov_c01_v2", "85.0", "18"),
                ("--compose-v2", "ov_c01_v2_r95", "95.0", "14"),
            ):
                _run_step(
                    f"{sym}__{rkey.upper()}",
                    [
                        sys.executable, "-u", "-m", "ta_edge_sop.symbol_miner_10yr",
                        "--symbol", sym, "--family", "C01",
                        mflag, "--components-file", str(merged_path),
                        "--max-holdout-finalists", mf, "--target-risk-usd", r_usd,
                        "--report-key", rkey,
                        "--workers", str(WORKERS), "--out-dir", str(WORK_OUT),
                    ],
                    env, t0, progress,
                )
        else:
            print(f"[COMPOSE SKIP] {sym}: only {len(merged)} components (< 2)", flush=True)

    print(f"[SLOT COMPLETE __SLOT_ID__] total_elapsed={time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
'''

DJI30_PIPELINE_BODY = r'''
IX_BUNDLE_B64 = "__IX_BUNDLE_B64__"
ALL_COMPS_B64 = "__ALL_COMPS_B64__"
FGT_SEEDS_B64 = "__FGT_SEEDS_B64__"


def main() -> None:
    t0 = time.time()
    WORK_OUT.mkdir(parents=True, exist_ok=True)
    work_repo, _ticks_root, _m15_root, env = _bootstrap_repo_and_mounts()
    progress = []

    ix_dir = Path("/tmp/dji30_ix_comps")
    ix_dir.mkdir(parents=True, exist_ok=True)
    ix_bundle = json.loads(zlib.decompress(base64.b64decode(IX_BUNDLE_B64)).decode("utf-8"))
    for fname, payload in ix_bundle.items():
        (ix_dir / fname).write_text(json.dumps(payload), encoding="utf-8")

    all_comps_p = Path("/tmp/dji30_all_comps.json")
    all_comps_p.write_bytes(zlib.decompress(base64.b64decode(ALL_COMPS_B64)))

    fgt_seeds_p = Path("/tmp/dji30_fgt_seeds.json")
    fgt_seeds_p.write_bytes(zlib.decompress(base64.b64decode(FGT_SEEDS_B64)))

    strat_dir = work_repo / "v5.2" / "strategies"
    imr_cache = "/tmp/dji30_imr_cache"
    print(f"[DJI30 BUNDLES] ix_files={len(ix_bundle)} strat_dir_exists={strat_dir.is_dir()}", flush=True)

    _run_step(
        "DJI30__IMR_MICRO12",
        [
            sys.executable, "-u", "-m", "ta_edge_sop.four_frontiers.index_micro_and_robust_miner",
            "--symbol", "DJI30", "--mode", "ix_micro_12",
            "--input-root", "/tmp/ticks_10yr",
            "--out-dir", str(WORK_OUT / "dji30_imr_micro12"),
            "--strat-dir", str(strat_dir),
            "--work-dir", imr_cache,
            "--n-finalists", "18", "--workers", "2", "--report-tag", "ov_m12",
        ],
        env, t0, progress,
    )

    comp_dirs_arg = f"{ix_dir},{WORK_OUT / 'dji30_imr_micro12'}"
    _run_step(
        "DJI30__IMR_ROBUST_COMP",
        [
            sys.executable, "-u", "-m", "ta_edge_sop.four_frontiers.index_micro_and_robust_miner",
            "--symbol", "DJI30", "--mode", "ix_robust_comp",
            "--input-root", "/tmp/ticks_10yr",
            "--comp-dirs", comp_dirs_arg,
            "--out-dir", str(WORK_OUT / "dji30_imr_rc1"),
            "--strat-dir", str(strat_dir),
            "--work-dir", imr_cache,
            "--n-finalists", "28", "--workers", "2", "--report-tag", "ov_rc1",
        ],
        env, t0, progress,
    )

    _run_step(
        "DJI30__IMR_ROBUST_COMP_V2",
        [
            sys.executable, "-u", "-m", "ta_edge_sop.four_frontiers.index_micro_and_robust_miner",
            "--symbol", "DJI30", "--mode", "ix_robust_comp_v2",
            "--input-root", "/tmp/ticks_10yr",
            "--comp-dirs", comp_dirs_arg,
            "--out-dir", str(WORK_OUT / "dji30_imr_rc2"),
            "--strat-dir", str(strat_dir),
            "--work-dir", imr_cache,
            "--n-finalists", "28", "--workers", "2", "--report-tag", "ov_rc2",
        ],
        env, t0, progress,
    )

    _run_step(
        "DJI30__FGT_SURGICAL",
        [
            sys.executable, "-u", "-m", "ta_edge_sop.symbol_miner_10yr",
            "--symbol", "DJI30", "--family", "OV_FGT_SURG",
            "--surgical-seeds-file", str(fgt_seeds_p),
            "--max-holdout-finalists", "16", "--target-risk-usd", "85.0",
            "--workers", "2", "--out-dir", str(WORK_OUT),
        ],
        env, t0, progress,
    )

    for mflag, rkey, r_usd, mf in (
        ("--compose", "ov_post_fgt_c01", "85.0", "18"),
        ("--compose-v2", "ov_post_fgt_c01_v2", "85.0", "18"),
        ("--compose-v2", "ov_post_fgt_c01_v2_r95", "95.0", "14"),
    ):
        _run_step(
            f"DJI30__{rkey.upper()}",
            [
                sys.executable, "-u", "-m", "ta_edge_sop.symbol_miner_10yr",
                "--symbol", "DJI30", "--family", "C01",
                mflag, "--components-file", str(all_comps_p),
                "--max-holdout-finalists", mf, "--target-risk-usd", r_usd,
                "--report-key", rkey,
                "--workers", "2", "--out-dir", str(WORK_OUT),
            ],
            env, t0, progress,
        )

    print(f"[SLOT COMPLETE __SLOT_ID__] total_elapsed={time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
'''

TPU_FXS_BODY = r'''
def main() -> None:
    t0 = time.time()
    WORK_OUT.mkdir(parents=True, exist_ok=True)
    work_repo, _ticks_root, _m15_root, env = _bootstrap_repo_and_mounts()
    progress = []

    cmd = [
        sys.executable, "-u", "-m", "ta_edge_sop.four_frontiers.new5_fx_specialist_miner",
        "--symbols", "EURGBP,EURCHF,GBPNZD,AUDNZD,NZDCHF",
        "--input-root", "/tmp/ticks_10yr",
        "--out-dir", str(WORK_OUT / "fx_specialist"),
        "--strat-dir", str(work_repo / "v5.2" / "strategies"),
        "--workers", "4",
        "--max-holdout-finalists", "18",
        "--time-budget-sec", "25200",
    ]
    _run_step("FX_SPECIALIST_ALL5", cmd, env, t0, progress)
    print(f"[SLOT COMPLETE __SLOT_ID__] total_elapsed={time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
'''


def _b64_zlib_json(obj: Any) -> str:
    raw = json.dumps(obj, separators=(",", ":")).encode("utf-8")
    return base64.b64encode(zlib.compress(raw, level=9)).decode("ascii")


def _collect_fx_prior_components(symbols: List[str]) -> Dict[str, List[Dict[str, Any]]]:
    out: Dict[str, List[Dict[str, Any]]] = {s: [] for s in symbols}
    for s in symbols:
        seen = set()
        for rp in sorted(V52_WAVE_REPORTS_DIR.glob("*.json")):
            if s not in rp.name.upper():
                continue
            d = json.loads(rp.read_text(encoding="utf-8"))
            for c in (d.get("top_positive_components") or []):
                if not isinstance(c, dict):
                    continue
                if str(c.get("family", "")).upper() not in FAMILY_NAMES:
                    continue
                cid = str(c.get("candidate_id") or "")
                if cid and cid in seen:
                    continue
                if cid:
                    seen.add(cid)
                out[s].append(c)
    return out


def _collect_dji30_bundles() -> Tuple[str, str, str]:
    ix_dir = ROOT_DIR / "scratch" / "new6_ta_waves" / "dji30_ix_components"
    ix_files = sorted(ix_dir.glob("*_disc_components.json"))
    if not ix_files:
        raise FileNotFoundError(f"Missing dji30_ix_components files in {ix_dir}")
    ix_bundle = {p.name: json.loads(p.read_text(encoding="utf-8")) for p in ix_files}

    all_comps: List[Dict[str, Any]] = []
    seen = set()
    for rp in sorted(V52_WAVE_REPORTS_DIR.glob("*DJI30*_report.json")):
        d = json.loads(rp.read_text(encoding="utf-8"))
        for c in (d.get("top_positive_components") or []):
            if not isinstance(c, dict):
                continue
            fam = str(c.get("family", "")).upper()
            if fam not in FAMILY_NAMES:
                continue
            cid = str(c.get("candidate_id") or "")
            if cid and cid in seen:
                continue
            if cid:
                seen.add(cid)
            all_comps.append(c)

    fgt_seeds = [
        c for c in all_comps
        if str(c.get("family", "")).upper().startswith(("F0", "F1", "G0", "T0"))
    ]
    print(
        f"[DJI30 ASSETS] ix_files={len(ix_bundle)} all_comps={len(all_comps)} fgt_seeds={len(fgt_seeds)}",
        flush=True,
    )
    return _b64_zlib_json(ix_bundle), _b64_zlib_json(all_comps), _b64_zlib_json(fgt_seeds)


def build_slot_configs() -> List[Dict[str, Any]]:
    user = str(get_instance_info(K1_IID)["username"]).strip()
    prior_s1 = _collect_fx_prior_components(["EURGBP", "EURCHF", "AUDNZD"])
    prior_s2 = _collect_fx_prior_components(["GBPNZD", "NZDCHF"])
    ix_b64, all_b64, fgt_b64 = _collect_dji30_bundles()

    s1_code = (
        COMMON_ENV_BOOTSTRAP
        .replace("__SLOT_ID__", "K1_CPU_FX_FGT_EURO_AUD")
        .replace("__ACCEL__", "CPU")
        .replace("__SOFT_BUDGET_SEC__", "37800")
        + FX_PIPELINE_BODY
        .replace("__PRIOR_BUNDLE_B64__", _b64_zlib_json(prior_s1))
        .replace("__SYMBOLS_LIST__", repr(["EURGBP", "EURCHF", "AUDNZD"]))
        .replace("__WORKERS__", "4")
        .replace("__SLOT_ID__", "K1_CPU_FX_FGT_EURO_AUD")
    )

    s2_code = (
        COMMON_ENV_BOOTSTRAP
        .replace("__SLOT_ID__", "K1_GPU1_FX_FGT_GBP_NZD")
        .replace("__ACCEL__", "GPU")
        .replace("__SOFT_BUDGET_SEC__", "37800")
        + FX_PIPELINE_BODY
        .replace("__PRIOR_BUNDLE_B64__", _b64_zlib_json(prior_s2))
        .replace("__SYMBOLS_LIST__", repr(["GBPNZD", "NZDCHF"]))
        .replace("__WORKERS__", "4")
        .replace("__SLOT_ID__", "K1_GPU1_FX_FGT_GBP_NZD")
    )

    s3_code = (
        COMMON_ENV_BOOTSTRAP
        .replace("__SLOT_ID__", "K1_GPU2_DJI30_DEEP")
        .replace("__ACCEL__", "GPU")
        .replace("__SOFT_BUDGET_SEC__", "37800")
        + DJI30_PIPELINE_BODY
        .replace("__IX_BUNDLE_B64__", ix_b64)
        .replace("__ALL_COMPS_B64__", all_b64)
        .replace("__FGT_SEEDS_B64__", fgt_b64)
        .replace("__SLOT_ID__", "K1_GPU2_DJI30_DEEP")
    )

    s4_code = (
        COMMON_ENV_BOOTSTRAP
        .replace("__SLOT_ID__", "K1_TPU_FX_SPECIALIST")
        .replace("__ACCEL__", "TPU")
        .replace("__SOFT_BUDGET_SEC__", "25200")
        + TPU_FXS_BODY.replace("__SLOT_ID__", "K1_TPU_FX_SPECIALIST")
    )

    return [
        {
            "slot": "slot1_cpu_fx_fgt_euro_aud",
            "accel": "cpu",
            "slug": f"{user}/trd-k1-ov-fx-fgt-euro-aud",
            "title": "TRD K1 Ov FX FGT Euro Aud",
            "datasets": ["devchaudharyyy2/trd-10yr-ticks-shard-2v2", f"{user}/{CODE_SYNC_SLUG}"],
            "code": s1_code,
        },
        {
            "slot": "slot2_gpu1_fx_fgt_gbp_nzd",
            "accel": "gpu",
            "slug": f"{user}/trd-k1-ov-fx-fgt-gbp-nzd",
            "title": "TRD K1 Ov FX FGT Gbp Nzd",
            "datasets": ["roboloxo/trd-10yr-fx-gbpnzd", "devchaudharyyy2/trd-10yr-fx-nzdchf", f"{user}/{CODE_SYNC_SLUG}"],
            "code": s2_code,
        },
        {
            "slot": "slot3_gpu2_dji30_deep",
            "accel": "gpu",
            "slug": f"{user}/trd-k1-ov-dji30-deep-alpha",
            "title": "TRD K1 Ov DJI30 Deep Alpha",
            "datasets": ["devchaudharyyy2/trd-10yr-macro-dji30", f"{user}/{CODE_SYNC_SLUG}"],
            "code": s3_code,
        },
        {
            "slot": "slot4_tpu_fx_specialist",
            "accel": "tpu",
            "slug": f"{user}/trd-k1-ov-fx-specialist-all5",
            "title": "TRD K1 Ov FX Specialist All5",
            "datasets": [
                "devchaudharyyy2/trd-10yr-ticks-shard-2v2",
                "roboloxo/trd-10yr-fx-gbpnzd",
                "devchaudharyyy2/trd-10yr-fx-nzdchf",
                f"{user}/{CODE_SYNC_SLUG}",
            ],
            "code": s4_code,
        },
    ]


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
        (kdir / "run_blitz.py").write_text(code, encoding="utf-8")

        acc = s["accel"].lower()
        meta = {
            "id": s["slug"],
            "title": s["title"],
            "code_file": "run_blitz.py",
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
        assert meta["id"].startswith("devchaudharyyyy/trd-k1-ov-")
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


def _save_manifest(staged: List[Dict[str, Any]], extra: Optional[Dict[str, Any]] = None) -> None:
    WORK_ROOT.mkdir(parents=True, exist_ok=True)
    payload = {
        "instance": K1_IID,
        "username": get_instance_info(K1_IID)["username"],
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "slots": staged,
    }
    if extra:
        payload.update(extra)
    MANIFEST_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def cmd_dry_run() -> None:
    print("=== K1 OVERNIGHT BLITZ DRY-RUN ===", flush=True)
    slots = build_slot_configs()
    staged = stage_slots(slots)
    _save_manifest(staged, {"mode": "dry_run"})
    for rec in staged:
        print(
            f"[DRY-RUN OK] {rec['slot']:<28} | accel={rec['accel'].upper():<3} | "
            f"script={rec['script_kb']:>6.1f} KB | ds={len(rec['datasets'])} | {rec['slug']}",
            flush=True,
        )
    print(f"Manifest saved -> {MANIFEST_PATH}", flush=True)


def cmd_push(skip_sync: bool = False) -> None:
    if not skip_sync:
        print("Syncing code + v5.2/strategies to K1...", flush=True)
        rc = sync_all_accounts([K1_IID])
        if rc != 0:
            raise RuntimeError(f"sync_all_accounts([1]) failed with rc={rc}")

    slots = build_slot_configs()
    staged = stage_slots(slots)
    for idx, rec in enumerate(staged):
        if idx > 0:
            print("  [PACE] Waiting 8s before pushing next K1 slot...", flush=True)
            time.sleep(8.0)
        r = run_kaggle_cli(K1_IID, ["kernels", "push", "-p", rec["kdir"]], check=False, capture_output=True)
        out = ((r.stdout or "") + "\n" + (r.stderr or "")).strip()
        rec["push_rc"] = int(r.returncode)
        rec["push_out"] = out
        rec["pushed_at_utc"] = datetime.now(timezone.utc).isoformat()
        print(f"[PUSH {rec['slot']}] rc={r.returncode} | {out}", flush=True)
        if r.returncode != 0 or "successfully pushed" not in out.lower():
            _save_manifest(staged, {"mode": "partial_push_error"})
            raise RuntimeError(f"Push failed on {rec['slot']}: {out}")
    _save_manifest(staged, {"mode": "pushed"})
    print(f"All 4 K1 overnight slots pushed cleanly! Manifest -> {MANIFEST_PATH}", flush=True)


def cmd_status() -> List[Dict[str, Any]]:
    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(f"Missing manifest: {MANIFEST_PATH}")
    m = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    rows = []
    print("\n=== K1 OVERNIGHT BLITZ STATUS ===", flush=True)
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
                f"  {s['slot']:<28} | {s['accel'].upper():<3} | {st_str:<28} | fail={fm!r}",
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

        slot_tag = slot.split("_", 1)[0]
        slot_certs = 0
        slot_reps = 0
        for rp in sorted(dl_dir.rglob("*_report.json")):
            dst_name = f"ov_{slot_tag}_{rp.name}" if not rp.name.startswith("ov_") else rp.name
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

    print("\n=== MORNING HARVEST SUMMARY ===", flush=True)
    for row in summary_rows:
        print(f"  {row[0]:<28} | {row[1]:<28} | reports={row[2]} | certified={row[3]}", flush=True)
    print(f"Copied reports -> {V52_WAVE_REPORTS_DIR}: {copied_reports}", flush=True)
    print(f"Newly certified strategies saved to v5.2/strategies/: {len(saved_strategies)}", flush=True)
    for item in saved_strategies:
        print("  +", item, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="4-Slot K1 Overnight Edge-Discovery Blitz Orchestrator")
    parser.add_argument("--dry-run", action="store_true", help="Stage & verify all 4 K1 overnight scripts locally")
    parser.add_argument("--push", action="store_true", help="Sync code to K1 and push all 4 overnight slots")
    parser.add_argument("--skip-sync", action="store_true", help="Skip code sync before --push")
    parser.add_argument("--status", action="store_true", help="Check live status of all 4 K1 overnight slots")
    parser.add_argument("--harvest", action="store_true", help="Download outputs & promote >=5%% certified strategies into v5.2")
    args = parser.parse_args()

    if args.dry_run:
        cmd_dry_run()
    elif args.push:
        cmd_push(skip_sync=args.skip_sync)
    elif args.harvest:
        cmd_harvest()
    elif args.status or True:
        cmd_status()


if __name__ == "__main__":
    main()
