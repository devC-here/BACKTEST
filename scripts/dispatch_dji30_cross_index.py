#!/usr/bin/env python3
"""
DJI30 Cross-Index & Macro Peer Kaggle Dispatcher & Harvester
(`scripts/dispatch_dji30_cross_index.py`)
============================================================
Dispatches 2 sharded `DJI30` cross-index jobs (`DJI30__DJX_A` = `DJX_01..DJX_04`,
`DJI30__DJX_B` = `DJX_05..DJX_08`) onto free GPU/CPU slots (defaulting to `K1` GPU),
mounting ONLY the 5 live macro datasets + `code-sync` (`is_private: true`, `enable_internet: false`).
"""
from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ta_edge_sop.kaggle_accounts import CODE_SYNC_SLUG, get_instance_info, run_kaggle_cli  # noqa: E402
from ta_edge_sop.lib.kaggle_wave import sync_all_accounts, validate_wave_script_ast  # noqa: E402
from ta_edge_sop.ta_core import CERTIFIED_TIERS  # noqa: E402

WORK_ROOT = ROOT_DIR / "scratch" / "dji30_cross_index"
MANIFEST_PATH = WORK_ROOT / "dispatch_djx_manifest.json"
HARVEST_DL_DIR = WORK_ROOT / "harvest"
V52_WAVE_REPORTS_DIR = ROOT_DIR / "v5.2" / "wave_reports"
V52_STRAT_DJI_DIR = ROOT_DIR / "v5.2" / "strategies" / "DJI30"

LIVE_MACRO_DATASETS: Tuple[str, ...] = (
    "devchaudharyyy2/trd-10yr-macro-dji30",
    "devchaudharyyy2/trd-10yr-macro-spxusd",
    "devchaudharyyy2/trd-10yr-macro-xauusd",
    "devchaudharyyy2/trd-10yr-macro-ukxgbp",
    "devchaudharyyy2/trd-10yr-macro-frxeur",
)

DJX_BATCHES: Dict[str, Dict[str, Any]] = {
    "DJX_A": {
        "key": "DJI30__DJX_A",
        "families": "DJX_01,DJX_02,DJX_03,DJX_04",
        "slug_suffix": "trd-new6-dji30-cross-index-a",
        "title": "TRD New6 DJI30 Cross Index A",
        "report_key": "djx_a",
    },
    "DJX_B": {
        "key": "DJI30__DJX_B",
        "families": "DJX_05,DJX_06,DJX_07,DJX_08",
        "slug_suffix": "trd-new6-dji30-cross-index-b",
        "title": "TRD New6 DJI30 Cross Index B",
        "report_key": "djx_b",
    },
}

KERNEL_TEMPLATE = '''#!/usr/bin/env python3
"""TRD New6 DJI30 Cross-Index Kernel: __KEY__ (K__IID__ __ACCEL__)"""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import shutil
import subprocess
import sys
from pathlib import Path


def _locate_code_sync(k_in: Path) -> Path:
    for p in sorted(k_in.rglob("dji30_cross_index_miner.py")):
        if p.is_file() and p.parent.name == "four_frontiers":
            return p.parent.parent.parent
    raise FileNotFoundError("Could not locate dji30_cross_index_miner.py in /kaggle/input")


def main() -> None:
    k_in = Path("/kaggle/input")
    code_src = _locate_code_sync(k_in)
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

    cmd = [
        sys.executable, "-u", "-m", "ta_edge_sop.four_frontiers.dji30_cross_index_miner",
        "--families", "__FAMILIES__",
        "--timeframes", "60,120,180,240",
        "--input-root", "/kaggle/input",
        "--out-dir", "/kaggle/working",
        "--work-dir", "/tmp/djx_cache",
        "--target-risk-usd", "75.0",
        "--report-key", "__REPORT_KEY__",
        "--workers", "1",
    ]
    print("[KERNEL] Running:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, env=env)


if __name__ == "__main__":
    main()
'''


def _load_manifest() -> Dict[str, Any]:
    if MANIFEST_PATH.exists():
        return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    return {"jobs": {}, "updated_at_utc": None}


def _save_manifest(m: Dict[str, Any]) -> None:
    WORK_ROOT.mkdir(parents=True, exist_ok=True)
    m["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
    MANIFEST_PATH.write_text(json.dumps(m, indent=2), encoding="utf-8")


def _build_jobs(accounts: Sequence[int], accel: str) -> List[Dict[str, Any]]:
    jobs: List[Dict[str, Any]] = []
    acct_list = [int(a) for a in accounts]
    for i, bname in enumerate(("DJX_A", "DJX_B")):
        spec = DJX_BATCHES[bname]
        iid = acct_list[i % len(acct_list)]
        user = str(get_instance_info(iid)["username"])
        jobs.append({
            **spec,
            "batch": bname,
            "iid": iid,
            "accel": accel.lower(),
            "slug": f"{user}/{spec['slug_suffix']}",
            "datasets": list(LIVE_MACRO_DATASETS) + [f"{user}/{CODE_SYNC_SLUG}"],
        })
    return jobs


def _materialize_job(job: Dict[str, Any]) -> Tuple[Path, str]:
    kdir = WORK_ROOT / "kernels" / job["key"]
    kdir.mkdir(parents=True, exist_ok=True)
    code = (
        KERNEL_TEMPLATE
        .replace("__KEY__", job["key"])
        .replace("__IID__", str(job["iid"]))
        .replace("__ACCEL__", job["accel"].upper())
        .replace("__FAMILIES__", job["families"])
        .replace("__REPORT_KEY__", job["report_key"])
    )
    kfile = kdir / "run_djx.py"
    kfile.write_text(code, encoding="utf-8")
    validate_wave_script_ast(code)

    meta = {
        "id": job["slug"],
        "title": job["title"],
        "code_file": "run_djx.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": (job["accel"] == "gpu"),
        "enable_tpu": (job["accel"] == "tpu"),
        "enable_internet": False,
        "dataset_sources": job["datasets"],
        "competition_sources": [],
        "kernel_sources": [],
    }
    (kdir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return kdir, code


def cmd_dry_run(args: argparse.Namespace) -> None:
    accounts = [int(x.strip()) for x in args.accounts.split(",") if x.strip()]
    jobs = _build_jobs(accounts, args.accel)
    for j in jobs:
        kdir, _ = _materialize_job(j)
        print(f"[DRY-RUN OK] {j['key']} K{j['iid']} {j['accel'].upper()} slug={j['slug']} datasets={len(j['datasets'])} dir={kdir}", flush=True)


def cmd_push(args: argparse.Namespace) -> None:
    accounts = [int(x.strip()) for x in args.accounts.split(",") if x.strip()]
    jobs = _build_jobs(accounts, args.accel)
    if not args.skip_sync:
        sync_iids = sorted({int(j["iid"]) for j in jobs})
        rc = sync_all_accounts(sync_iids)
        if rc != 0:
            raise RuntimeError(f"sync_all_accounts({sync_iids}) exited with code {rc}")

    manifest = _load_manifest()
    by_acct: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for j in jobs:
        by_acct[int(j["iid"])].append(j)

    def _push_queue(acct_jobs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for idx, j in enumerate(acct_jobs):
            if idx > 0:
                time.sleep(6.0)
            kdir, _ = _materialize_job(j)
            rc = -1
            msg = ""
            for att in range(4):
                r = run_kaggle_cli(j["iid"], ["kernels", "push", "-p", str(kdir)], check=False, capture_output=True)
                rc = r.returncode
                msg = ((r.stdout or "") + "\n" + (r.stderr or "")).strip()
                if "successfully pushed" in msg.lower():
                    break
                if "429" in msg and att < 3:
                    time.sleep(15.0 * (att + 1))
                    continue
                break
            out.append({**j, "rc": rc, "pushed_ok": ("successfully pushed" in msg.lower()), "push_out": msg[-300:]})
        return out

    all_res: List[Dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=min(len(by_acct), 6)) as ex:
        for chunk in ex.map(_push_queue, [by_acct[k] for k in sorted(by_acct)]):
            all_res.extend(chunk)

    ok = 0
    for res in all_res:
        manifest["jobs"][res["key"]] = res
        if res.get("pushed_ok") or "successfully pushed" in res["push_out"].lower():
            ok += 1
        print(f"  [K{res['iid']} {res['accel'].upper()}] {res['key']:16s} rc={res['rc']} | {res['push_out'][:120]}", flush=True)
    _save_manifest(manifest)
    print(f"Pushed {ok}/{len(all_res)} DJX jobs cleanly.", flush=True)


def cmd_status(_args: argparse.Namespace) -> None:
    manifest = _load_manifest()
    jobs = list(manifest.get("jobs", {}).values())
    for j in jobs:
        txt = ""
        for att in range(4):
            r = run_kaggle_cli(j["iid"], ["kernels", "status", j["slug"]], check=False, capture_output=True)
            txt = ((r.stdout or "") + " " + (r.stderr or "")).strip()
            if r.returncode == 0:
                break
            if ("404" in txt or "429" in txt) and att < 3:
                time.sleep(2.0 * (att + 1))
                continue
            break
        print(f"  [K{j['iid']}] {j['key']:16s} | {txt}", flush=True)


def cmd_harvest(_args: argparse.Namespace) -> None:
    manifest = _load_manifest()
    jobs = list(manifest.get("jobs", {}).values())
    HARVEST_DL_DIR.mkdir(parents=True, exist_ok=True)
    V52_WAVE_REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    tot_cert = 0
    for j in jobs:
        out_dir = HARVEST_DL_DIR / j["key"]
        out_dir.mkdir(parents=True, exist_ok=True)
        r = run_kaggle_cli(j["iid"], ["kernels", "output", j["slug"], "-p", str(out_dir)], check=False, capture_output=True)
        rpts = list(out_dir.rglob("DJI30_*_report.json"))
        if r.returncode != 0 or not rpts:
            time.sleep(15.0)
            r = run_kaggle_cli(j["iid"], ["kernels", "output", j["slug"], "-p", str(out_dir)], check=False, capture_output=True)
            rpts = list(out_dir.rglob("DJI30_*_report.json"))
        cert_n = 0
        for rpt in rpts:
            data = json.loads(rpt.read_text(encoding="utf-8"))
            dest_rpt = V52_WAVE_REPORTS_DIR / f"new6_DJI30_{j['batch']}_report.json"
            dest_rpt.write_text(json.dumps(data, indent=2), encoding="utf-8")
            for fin in data.get("finalists", []):
                if fin.get("holdout_tier") in CERTIFIED_TIERS:
                    cert_n += 1
                    cid = fin.get("candidate_id", "unknown")
                    V52_STRAT_DJI_DIR.mkdir(parents=True, exist_ok=True)
                    code = fin.get("code_str")
                    if code:
                        (V52_STRAT_DJI_DIR / f"{cid}.py").write_text(code, encoding="utf-8")
                    else:
                        py_m = list(out_dir.rglob(f"*{cid}*.py"))
                        if py_m:
                            (V52_STRAT_DJI_DIR / py_m[0].name).write_text(py_m[0].read_text(encoding="utf-8"), encoding="utf-8")
        tot_cert += cert_n
        print(f"  [HARVEST K{j['iid']}] {j['key']:16s} rc={r.returncode} reports={len(rpts)} certified={cert_n}", flush=True)
    print(f"Total certified DJI30 Cross-Index strategies harvested: {tot_cert}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="DJI30 Cross-Index Dispatcher & Harvester")
    ap.add_argument("--accounts", default="1,1")
    ap.add_argument("--accel", default="gpu", choices=["cpu", "gpu", "tpu"])
    ap.add_argument("--skip-sync", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--push", action="store_true")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--harvest", action="store_true")
    args = ap.parse_args()

    if args.dry_run:
        cmd_dry_run(args)
    elif args.push:
        cmd_push(args)
    elif args.status:
        cmd_status(args)
    elif args.harvest:
        cmd_harvest(args)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
