#!/usr/bin/env python3
"""
13-Live-Pair Cross-FX Relative-Value Kaggle Dispatcher & Harvester
(`scripts/dispatch_new6_cross_rv.py`)
===================================================================
Dispatches 5 cross-FX RV jobs (`AUDNZD`, `EURGBP`, `EURCHF`, `GBPNZD`, `NZDCHF`)
mounting ONLY the 9 live FX tick/M15/code-sync datasets (`is_private: true`, `enable_internet: false`).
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
from typing import Any, Dict, List, Sequence, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ta_edge_sop.four_frontiers.new6_cross_rv_miner import LIVE_13_FX, TARGET_5_NEW_FX  # noqa: E402
from ta_edge_sop.kaggle_accounts import CODE_SYNC_SLUG, get_instance_info, run_kaggle_cli  # noqa: E402
from ta_edge_sop.lib.kaggle_wave import sync_all_accounts, validate_wave_script_ast  # noqa: E402
from ta_edge_sop.ta_core import CERTIFIED_TIERS  # noqa: E402

WORK_ROOT = ROOT_DIR / "scratch" / "new6_cross_rv"
MANIFEST_PATH = WORK_ROOT / "dispatch_cross_rv_manifest.json"
HARVEST_DL_DIR = WORK_ROOT / "harvest"
V52_WAVE_REPORTS_DIR = ROOT_DIR / "v5.2" / "wave_reports"
V52_STRATEGIES_DIR = ROOT_DIR / "v5.2" / "strategies"

LIVE_FX_SHARED_DATASETS: Tuple[str, ...] = (
    "devchaudharyyy2/trd-10yr-ticks-shard-1",
    "devchaudharyyy2/trd-10yr-ticks-shard-2v2",
    "devchaudharyyy2/trd-10yr-ticks-shard-4",
    "devchaudharyyy2/trd-10yr-ticks-shard-5",
    "devchaudharyyy2/trd-10yr-ticks-shard-6",
    "devchaudharyyy2/trd-10yr-fx-nzdchf",
    "roboloxo/trd-10yr-fx-gbpnzd",
    "devchaudharyyy2/trd-10yr-discovery-m15",
)

KERNEL_TEMPLATE = '''#!/usr/bin/env python3
"""TRD New6 Cross-FX RV Kernel: __SYMBOL__ (K__IID__ __ACCEL__)"""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import json
import shutil
import subprocess
import sys
from pathlib import Path

ALLOWED_FX = set(__LIVE_13_LIST__)


def _locate_code_sync(k_in: Path) -> Path:
    for p in sorted(k_in.rglob("new6_cross_rv_miner.py")):
        if p.is_file() and p.parent.name == "four_frontiers":
            return p.parent.parent.parent
    raise FileNotFoundError("Could not locate new6_cross_rv_miner.py in /kaggle/input")


def _infer_fx_symbol(sym_dir: Path) -> str:
    name_u = sym_dir.name.upper()
    if name_u in ALLOWED_FX:
        return name_u
    tail = name_u.split("-")[-1]
    if tail in ALLOWED_FX:
        return tail
    sp_json = sym_dir / "split_10yr_100_100.json"
    if sp_json.is_file():
        try:
            data = json.loads(sp_json.read_text(encoding="utf-8"))
            cand = str(data.get("symbol", "")).strip().upper()
            if cand in ALLOWED_FX:
                return cand
        except Exception:
            pass
    hits = [
        p.name.replace("_disc_m15.parquet", "").upper()
        for p in sorted(sym_dir.glob("*_disc_m15.parquet"))
        if p.name.replace("_disc_m15.parquet", "").upper() in ALLOWED_FX
    ]
    if len(hits) == 1:
        return hits[0]
    return ""


def main() -> None:
    k_in = Path("/kaggle/input")
    code_src = _locate_code_sync(k_in)
    work_repo = Path("/tmp/repo")
    if work_repo.exists():
        shutil.rmtree(work_repo, ignore_errors=True)
    shutil.copytree(code_src, work_repo)

    ticks_root = Path("/tmp/ticks_10yr")
    ticks_root.mkdir(parents=True, exist_ok=True)
    linked = set()
    for era15 in sorted(k_in.rglob("era_2015_2019")):
        if not era15.is_dir():
            continue
        sym_dir = era15.parent
        if not (sym_dir / "era_2021_2026").is_dir():
            continue
        sym = _infer_fx_symbol(sym_dir)
        if sym and sym not in linked:
            link_p = ticks_root / sym
            if link_p.is_symlink() or link_p.exists():
                if link_p.is_symlink() or link_p.is_file():
                    link_p.unlink()
                else:
                    shutil.rmtree(link_p, ignore_errors=True)
            link_p.symlink_to(sym_dir, target_is_directory=True)
            linked.add(sym)
    print(f"[KERNEL] Symlinked {len(linked)}/{len(ALLOWED_FX)} FX vaults: {sorted(linked)}", flush=True)

    os.chdir(work_repo)
    sys.path.insert(0, str(work_repo))
    env = os.environ.copy()
    env["PYTHONPATH"] = str(work_repo)
    env["TRD_10YR_VAULT_DIR"] = str(ticks_root)
    env["PYTHONUNBUFFERED"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["OMP_NUM_THREADS"] = "1"

    cmd = [
        sys.executable, "-u", "-m", "ta_edge_sop.four_frontiers.new6_cross_rv_miner",
        "--symbol", "__SYMBOL__",
        "--timeframes", "60,120,180,240",
        "--input-root", "/kaggle/input",
        "--out-dir", "/kaggle/working",
        "--target-risk-usd", "80.0",
        "--workers", "4",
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


def _build_jobs(symbols: Sequence[str], slot_plan: str) -> List[Dict[str, Any]]:
    slots: List[Tuple[int, str]] = []
    for tok in slot_plan.split(","):
        tok = tok.strip()
        if ":" in tok:
            i_s, a_s = tok.split(":", 1)
            slots.append((int(i_s), a_s.strip().lower()))
    if not slots:
        slots = [(2, "cpu"), (3, "cpu"), (4, "cpu"), (5, "cpu"), (6, "cpu")]

    jobs: List[Dict[str, Any]] = []
    for idx, sym_raw in enumerate(symbols):
        sym = str(sym_raw).strip().upper()
        iid, accel = slots[idx % len(slots)]
        user = str(get_instance_info(iid)["username"])
        # Title matches slug 1-to-1 (`TRD New6 <SYM> Cross RV` -> `trd-new6-<sym>-cross-rv`)
        title = f"TRD New6 {sym} Cross RV"
        slug_suffix = f"trd-new6-{sym.lower()}-cross-rv"
        jobs.append({
            "key": f"{sym}__CROSS_RV",
            "symbol": sym,
            "iid": iid,
            "accel": accel,
            "title": title,
            "slug_suffix": slug_suffix,
            "slug": f"{user}/{slug_suffix}",
            "datasets": list(LIVE_FX_SHARED_DATASETS) + [f"{user}/{CODE_SYNC_SLUG}"],
        })
    return jobs


def _materialize_job(job: Dict[str, Any]) -> Tuple[Path, str]:
    kdir = WORK_ROOT / "kernels" / job["key"]
    kdir.mkdir(parents=True, exist_ok=True)
    code = (
        KERNEL_TEMPLATE
        .replace("__SYMBOL__", job["symbol"])
        .replace("__IID__", str(job["iid"]))
        .replace("__ACCEL__", job["accel"].upper())
        .replace("__LIVE_13_LIST__", repr(tuple(LIVE_13_FX)))
    )
    kfile = kdir / "run_xrv.py"
    kfile.write_text(code, encoding="utf-8")
    validate_wave_script_ast(code)

    meta = {
        "id": job["slug"],
        "title": job["title"],
        "code_file": "run_xrv.py",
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
    syms = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
    jobs = _build_jobs(syms, args.slot_plan)
    for j in jobs:
        kdir, _ = _materialize_job(j)
        print(f"[DRY-RUN OK] {j['key']:18s} K{j['iid']} {j['accel'].upper()} slug={j['slug']} datasets={len(j['datasets'])} dir={kdir}", flush=True)


def cmd_push(args: argparse.Namespace) -> None:
    syms = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
    jobs = _build_jobs(syms, args.slot_plan)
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
            pushed_ok = "successfully pushed" in msg.lower()
            out.append({**j, "rc": rc, "pushed_ok": pushed_ok, "push_out": msg[-300:]})
        return out

    all_res: List[Dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=min(len(by_acct), 6)) as ex:
        for chunk in ex.map(_push_queue, [by_acct[k] for k in sorted(by_acct)]):
            all_res.extend(chunk)

    ok = 0
    for res in all_res:
        manifest["jobs"][res["key"]] = res
        if res.get("pushed_ok"):
            ok += 1
        print(f"  [K{res['iid']} {res['accel'].upper()}] {res['key']:18s} rc={res['rc']} | {res['push_out'][:120]}", flush=True)
    _save_manifest(manifest)
    print(f"Pushed {ok}/{len(all_res)} Cross-FX RV jobs cleanly.", flush=True)


def cmd_status(args: argparse.Namespace) -> None:
    manifest = _load_manifest()
    jobs = list(manifest.get("jobs", {}).values())
    if args.symbols and args.symbols.upper() != "ALL":
        wanted = {s.strip().upper() for s in args.symbols.split(",") if s.strip()}
        jobs = [j for j in jobs if j["symbol"] in wanted]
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
        print(f"  [K{j['iid']}] {j['key']:18s} | {txt}", flush=True)


def cmd_harvest(args: argparse.Namespace) -> None:
    manifest = _load_manifest()
    jobs = list(manifest.get("jobs", {}).values())
    if args.symbols and args.symbols.upper() != "ALL":
        wanted = {s.strip().upper() for s in args.symbols.split(",") if s.strip()}
        jobs = [j for j in jobs if j["symbol"] in wanted]
    HARVEST_DL_DIR.mkdir(parents=True, exist_ok=True)
    V52_WAVE_REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    tot_cert = 0
    for j in jobs:
        sym = j["symbol"]
        out_dir = HARVEST_DL_DIR / j["key"]
        out_dir.mkdir(parents=True, exist_ok=True)
        r = run_kaggle_cli(j["iid"], ["kernels", "output", j["slug"], "-p", str(out_dir)], check=False, capture_output=True)
        rpts = list(out_dir.rglob(f"{sym}_cross_rv_report.json"))
        if r.returncode != 0 or not rpts:
            time.sleep(15.0)
            r = run_kaggle_cli(j["iid"], ["kernels", "output", j["slug"], "-p", str(out_dir)], check=False, capture_output=True)
            rpts = list(out_dir.rglob(f"{sym}_cross_rv_report.json"))
        cert_n = 0
        for rpt in rpts:
            data = json.loads(rpt.read_text(encoding="utf-8"))
            dest_rpt = V52_WAVE_REPORTS_DIR / f"new6_cross_rv_{sym}_report.json"
            dest_rpt.write_text(json.dumps(data, indent=2), encoding="utf-8")
            sym_dir = V52_STRATEGIES_DIR / sym
            for fin in data.get("finalists", []):
                if fin.get("holdout_tier") in CERTIFIED_TIERS:
                    cert_n += 1
                    cid = fin.get("candidate_id", "unknown")
                    sym_dir.mkdir(parents=True, exist_ok=True)
                    code = fin.get("code_str")
                    if code:
                        (sym_dir / f"{cid}.py").write_text(code, encoding="utf-8")
                    else:
                        py_m = list(out_dir.rglob(f"*{cid}*.py"))
                        if py_m:
                            (sym_dir / py_m[0].name).write_text(py_m[0].read_text(encoding="utf-8"), encoding="utf-8")
        tot_cert += cert_n
        print(f"  [HARVEST K{j['iid']}] {j['key']:18s} rc={r.returncode} reports={len(rpts)} certified={cert_n}", flush=True)
    print(f"Total certified Cross-FX RV strategies harvested: {tot_cert}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="13-Live-Pair Cross-FX RV Dispatcher & Harvester")
    ap.add_argument("--symbols", default=",".join(TARGET_5_NEW_FX))
    ap.add_argument("--slot-plan", default="1:cpu,1:tpu,2:cpu,3:cpu,4:cpu")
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
