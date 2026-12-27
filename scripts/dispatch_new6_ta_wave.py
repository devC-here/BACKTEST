#!/usr/bin/env python3
"""
6-New-Symbol Parallel TA/PA Wave Dispatcher & Harvester
(`scripts/dispatch_new6_ta_wave.py`)
=======================================================
Runs the exact proven `v5.0` / `v5.1` TA/PA/Session/Swing/MR/Swarm strategy
families (`MA_CORE`, `MA_SESWMR`, `MA_SWARM_A`, `MA_SWARM_B`) across the
6 newly added Dukascopy 10yr symbols:
  - FX    : AUDNZD, EURGBP, EURCHF, GBPNZD, NZDCHF
  - Index : DJI30

Distributes jobs concurrently across Kaggle accounts K1..K6 (`is_private: true`,
`enable_internet: false`), attaching only each symbol's dataset + code-sync.
"""
from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import sys
import time
import zlib
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ta_edge_sop.kaggle_accounts import CODE_SYNC_SLUG, get_instance_info, run_kaggle_cli  # noqa: E402
from ta_edge_sop.lib.kaggle_wave import sync_all_accounts  # noqa: E402
from ta_edge_sop.ta_core import CERTIFIED_TIERS  # noqa: E402

WORK_ROOT = ROOT_DIR / "scratch" / "new6_ta_waves"
MANIFEST_PATH = WORK_ROOT / "dispatch_new6_manifest.json"
HARVEST_DL_DIR = WORK_ROOT / "harvest"
V52_DIR = ROOT_DIR / "v5.2"
V52_WAVE_REPORTS_DIR = V52_DIR / "wave_reports"
V52_STRATEGIES_DIR = V52_DIR / "strategies"

NEW6_SYMBOLS: Tuple[str, ...] = (
    "AUDNZD", "EURGBP", "EURCHF", "GBPNZD", "NZDCHF", "DJI30",
)

SYMBOL_DATASET_MAP: Dict[str, str] = {
    "AUDNZD": "devchaudharyyy2/trd-10yr-ticks-shard-2v2",
    "EURGBP": "devchaudharyyy2/trd-10yr-ticks-shard-2v2",
    "EURCHF": "devchaudharyyy2/trd-10yr-ticks-shard-2v2",
    "NZDCHF": "devchaudharyyy2/trd-10yr-fx-nzdchf",
    "GBPNZD": "roboloxo/trd-10yr-fx-gbpnzd",
    "DJI30": "devchaudharyyy2/trd-10yr-macro-dji30",
}

PRESETS: Dict[str, str] = {
    "MA_CORE": "TA_01,TA_02,TA_03,TA_09,TA_10,TA_12,TA_13,TA_14,TA_15,TA_17,TA_19,TA_22,TA_23",
    "MA_SESWMR": "SE_01,SE_02,SE_08,SE_10,SE_11,SE_12,SW_01,SW_03,SW_04,SW_05,SW_06,MR_01,MR_02,MR_03,MR_04",
    "MA_SWARM_A": "MX_01,MX_02,MX_03,CX_01,CX_02,CX_03,SX_01,SX_02,SX_03,AX_01,AX_02,AX_03,EX_01,EX_02,EX_03,HX_01,HX_02,HX_03",
    "MA_SWARM_B": "OX_01,OX_02,OX_03,FX_01,FX_02,FX_03,RX_01,RX_02,RX_03,KX_01,KX_02,KX_03,QX_01,QX_02,QX_03,VX_01,VX_02,VX_03",
    "F_INTRA_ALL": "F01,F02,F03,F04,F05,F06,F07,F08,F09,F10,F11,F12",
    "F_INTRA_A": "F01,F02,F03,F04,F05,F06",
    "F_INTRA_B": "F07,F08,F09,F10,F11,F12",
    "G_MAT_A": "G01,G02",
    "G_MAT_B": "G03,G04",
    "T_DEEP": "T01,T02,T03,T04",
}

STAGE1_FGT_PLAN: Tuple[Tuple[int, str, str, str], ...] = (
    # K1 (DJI30, 4 jobs: 1 CPU + 2 GPU + 1 TPU)
    (1, "DJI30", "F_INTRA_ALL", "cpu"),
    (1, "DJI30", "G_MAT_A", "gpu"),
    (1, "DJI30", "G_MAT_B", "gpu"),
    (1, "DJI30", "T_DEEP", "tpu"),
    # K2 (AUDNZD, 5 jobs: 2 CPU + 2 GPU + 1 TPU)
    (2, "AUDNZD", "F_INTRA_A", "cpu"),
    (2, "AUDNZD", "F_INTRA_B", "cpu"),
    (2, "AUDNZD", "G_MAT_A", "gpu"),
    (2, "AUDNZD", "G_MAT_B", "gpu"),
    (2, "AUDNZD", "T_DEEP", "tpu"),
    # K3 (EURGBP, 5 jobs: 2 CPU + 2 GPU + 1 TPU)
    (3, "EURGBP", "F_INTRA_A", "cpu"),
    (3, "EURGBP", "F_INTRA_B", "cpu"),
    (3, "EURGBP", "G_MAT_A", "gpu"),
    (3, "EURGBP", "G_MAT_B", "gpu"),
    (3, "EURGBP", "T_DEEP", "tpu"),
    # K4 (EURCHF, 5 jobs: 2 CPU + 2 GPU + 1 TPU)
    (4, "EURCHF", "F_INTRA_A", "cpu"),
    (4, "EURCHF", "F_INTRA_B", "cpu"),
    (4, "EURCHF", "G_MAT_A", "gpu"),
    (4, "EURCHF", "G_MAT_B", "gpu"),
    (4, "EURCHF", "T_DEEP", "tpu"),
    # K5 (GBPNZD, 5 jobs: 2 CPU + 2 GPU + 1 TPU)
    (5, "GBPNZD", "F_INTRA_A", "cpu"),
    (5, "GBPNZD", "F_INTRA_B", "cpu"),
    (5, "GBPNZD", "G_MAT_A", "gpu"),
    (5, "GBPNZD", "G_MAT_B", "gpu"),
    (5, "GBPNZD", "T_DEEP", "tpu"),
    # K6 (NZDCHF, 5 jobs: 2 CPU + 2 GPU + 1 TPU)
    (6, "NZDCHF", "F_INTRA_A", "cpu"),
    (6, "NZDCHF", "F_INTRA_B", "cpu"),
    (6, "NZDCHF", "G_MAT_A", "gpu"),
    (6, "NZDCHF", "G_MAT_B", "gpu"),
    (6, "NZDCHF", "T_DEEP", "tpu"),
)

STAGE1_FGT_PRESETS: Tuple[str, ...] = (
    "F_INTRA_ALL", "F_INTRA_A", "F_INTRA_B", "G_MAT_A", "G_MAT_B", "T_DEEP",
)

# Account slot pool: K2..K6 up to 5 CPU each, K1 up to 1 CPU (26 slots total)
ACCOUNT_SLOTS: Tuple[int, ...] = (
    2, 3, 4, 5, 6,
    2, 3, 4, 5, 6,
    2, 3, 4, 5, 6,
    2, 3, 4, 5, 6,
    2, 3, 4, 5, 6,
    1,
)

KERNEL_TEMPLATE = '''#!/usr/bin/env python3
"""TRD New6 TA Wave: __SYMBOL__ __PRESET__ (K__IID__)"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import shutil
import subprocess
import sys
from pathlib import Path

SYMBOL = "__SYMBOL__"


def _locate_code_sync(k_in: Path) -> Path:
    for p in sorted(k_in.rglob("symbol_miner_10yr.py")):
        if p.is_file() and p.parent.name == "ta_edge_sop":
            return p.parent.parent
    raise FileNotFoundError("Could not find ta_edge_sop/symbol_miner_10yr.py in /kaggle/input")


def _locate_symbol_dir(k_in: Path, sym: str) -> Path:
    target = f"{sym}_disc_m15.parquet"
    for pq in sorted(k_in.rglob(target)):
        if pq.is_file():
            return pq.parent
    raise FileNotFoundError(f"Could not find {target} in /kaggle/input")


def main() -> None:
    k_in = Path("/kaggle/input")
    code_src = _locate_code_sync(k_in)
    work_repo = Path("/tmp/repo")
    if work_repo.exists():
        shutil.rmtree(work_repo, ignore_errors=True)
    shutil.copytree(code_src, work_repo)

    ticks_root = Path("/tmp/ticks_10yr")
    ticks_root.mkdir(parents=True, exist_ok=True)
    sym_src = _locate_symbol_dir(k_in, SYMBOL)
    link_p = ticks_root / SYMBOL
    if link_p.is_symlink() or link_p.exists():
        if link_p.is_symlink() or link_p.is_file():
            link_p.unlink()
        else:
            shutil.rmtree(link_p, ignore_errors=True)
    link_p.symlink_to(sym_src, target_is_directory=True)

    os.chdir(work_repo)
    sys.path.insert(0, str(work_repo))
    env = os.environ.copy()
    env["PYTHONPATH"] = str(work_repo)
    env["TRD_10YR_VAULT_DIR"] = str(ticks_root)
    print(f"[KERNEL] code_src={code_src} sym_src={sym_src}", flush=True)
    env["PYTHONUNBUFFERED"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["OMP_NUM_THREADS"] = "1"

    cmd = [
        sys.executable, "-u", "-m", "ta_edge_sop.symbol_miner_10yr",
        __CLI_ARGS__
    ]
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


def _resolve_timeframes(sym: str, preset: str) -> str:
    if sym == "DJI30" or preset in ("G_MAT_A", "G_MAT_B", "T_DEEP"):
        return "60,120,180,240"
    if preset in ("F_INTRA_A", "F_INTRA_B"):
        return "30,60,120,180,240"
    return "15,30,45,60,120,180,240"


def _build_stage1_fgt_jobs() -> List[Dict[str, Any]]:
    jobs: List[Dict[str, Any]] = []
    for iid, sym, preset, accel in STAGE1_FGT_PLAN:
        fams = PRESETS[preset]
        tfs = _resolve_timeframes(sym, preset)
        slug_id = f"trd-new6-{sym.lower()}-{preset.lower().replace('_', '-')}"
        jobs.append({
            "key": f"{sym}__{preset}",
            "symbol": sym,
            "preset": preset,
            "families": fams,
            "timeframes": tfs,
            "iid": iid,
            "accel": accel,
            "slug_suffix": slug_id,
            "dataset": SYMBOL_DATASET_MAP[sym],
        })
    return jobs


def _build_jobs(symbols: List[str], presets: List[str]) -> List[Dict[str, Any]]:
    jobs: List[Dict[str, Any]] = []
    idx = 0
    for preset in presets:
        fams = PRESETS[preset]
        for sym in symbols:
            iid = ACCOUNT_SLOTS[idx % len(ACCOUNT_SLOTS)]
            idx += 1
            tfs = _resolve_timeframes(sym, preset)
            slug_id = f"trd-new6-{sym.lower()}-{preset.lower().replace('_', '-')}"
            jobs.append({
                "key": f"{sym}__{preset}",
                "symbol": sym,
                "preset": preset,
                "families": fams,
                "timeframes": tfs,
                "iid": iid,
                "slug_suffix": slug_id,
                "dataset": SYMBOL_DATASET_MAP[sym],
            })
    return jobs


def _push_one(job: Dict[str, Any]) -> Dict[str, Any]:
    iid = int(job["iid"])
    accel = str(job.get("accel", "cpu")).lower()
    user = str(get_instance_info(iid)["username"])
    slug = f"{user}/{job['slug_suffix']}"
    kdir = WORK_ROOT / "kernels" / job["key"]
    kdir.mkdir(parents=True, exist_ok=True)

    workers = "2" if job["symbol"] == "DJI30" else "4"
    payload_b64 = job.get("payload_b64", "")
    cli_args = job.get("cli_args") or (
        f'"--symbol", SYMBOL, "--family", "{job["preset"]}", '
        f'"--families", "{job["families"]}", "--timeframes", "{job["timeframes"]}", '
        f'"--max-holdout-finalists", "14", "--target-risk-usd", "75.0", '
        f'"--workers", "{workers}", "--out-dir", "/kaggle/working"'
    )
    payload_unpack = ""
    if payload_b64:
        payload_unpack = (
            "import base64, zlib\n"
            f"    Path('/tmp/components.json').write_bytes(zlib.decompress(base64.b64decode('{payload_b64}')))\n"
        )
    code = (
        KERNEL_TEMPLATE
        .replace("__SYMBOL__", job["symbol"])
        .replace("__PRESET__", job["preset"])
        .replace("__IID__", str(iid))
        .replace("__CLI_ARGS__", cli_args)
    )
    if payload_unpack:
        code = code.replace("    os.chdir(work_repo)", f"    {payload_unpack}    os.chdir(work_repo)")
    kfile = kdir / "run_wave.py"
    kfile.write_text(code, encoding="utf-8")

    meta = {
        "id": slug,
        "title": f"TRD New6 {job['symbol']} {job['preset']}",
        "code_file": "run_wave.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": (accel == "gpu"),
        "enable_tpu": (accel == "tpu"),
        "enable_internet": False,
        "dataset_sources": [
            job["dataset"],
            f"{user}/{CODE_SYNC_SLUG}",
        ],
        "competition_sources": [],
        "kernel_sources": [],
    }
    (kdir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    last_rc = -1
    out = ""
    for attempt in range(4):
        r = run_kaggle_cli(iid, ["kernels", "push", "-p", str(kdir)], check=False, capture_output=True)
        last_rc = r.returncode
        out = ((r.stdout or "") + "\n" + (r.stderr or "")).strip()
        if "successfully pushed" in out.lower():
            break
        if "429" in out and attempt < 3:
            time.sleep(15.0 * (attempt + 1))
            continue
        break
    return {**job, "slug": slug, "rc": last_rc, "push_out": out[:300]}


def cmd_push(args: argparse.Namespace) -> None:
    manifest = _load_manifest()
    if args.stage1_fgt:
        jobs = _build_stage1_fgt_jobs()
    else:
        symbols = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
        presets = [p.strip().upper() for p in args.presets.split(",") if p.strip()]
        jobs = _build_jobs(symbols, presets)
        if args.slot_plan:
            slots = []
            for tok in args.slot_plan.split(","):
                tok = tok.strip()
                if ":" in tok:
                    i_s, a_s = tok.split(":", 1)
                    slots.append((int(i_s), a_s.strip().lower()))
            jobs = jobs[:len(slots)]
            for j, (iid, acc) in zip(jobs, slots):
                j["iid"] = iid
                j["accel"] = acc
        else:
            for j in jobs:
                j["accel"] = args.accel

    if args.only_unpushed:
        jobs = [
            j for j in jobs
            if "successfully pushed" not in str(manifest.get("jobs", {}).get(j["key"], {}).get("push_out", "")).lower()
        ]

    if not jobs:
        print("No jobs to push.", flush=True)
        return

    if not args.skip_sync:
        used_iids = sorted({int(j["iid"]) for j in jobs})
        print(f"Syncing code to accounts {used_iids}...", flush=True)
        sync_res = sync_all_accounts(used_iids)
        print("Sync result:", sync_res, flush=True)

    # Group by account (iid) and run 1 thread per account with 6s per-account spacing
    by_acct: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for j in jobs:
        by_acct[int(j["iid"])].append(j)

    def _push_account_queue(acct_jobs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        out_rows: List[Dict[str, Any]] = []
        for idx, j in enumerate(acct_jobs):
            if idx > 0:
                time.sleep(6.0)
            out_rows.append(_push_one(j))
        return out_rows

    print(f"Pushing {len(jobs)} jobs across {len(by_acct)} accounts (1 thread/account, 6s pacing)...", flush=True)
    results: List[Dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=min(len(by_acct), 6)) as ex:
        for acct_rows in ex.map(_push_account_queue, [by_acct[k] for k in sorted(by_acct)]):
            results.extend(acct_rows)

    ok_cnt = 0
    for res in results:
        if "successfully pushed" in res["push_out"].lower() or res["key"] not in manifest["jobs"]:
            manifest["jobs"][res["key"]] = res
        if "successfully pushed" in res["push_out"].lower():
            ok_cnt += 1
        print(f"  [K{res['iid']} {res.get('accel','cpu').upper()}] {res['key']:22s} rc={res['rc']} slug={res['slug']} | {res['push_out'][:120]}", flush=True)
    _save_manifest(manifest)
    print(f"Pushed {ok_cnt}/{len(results)} jobs cleanly.", flush=True)


def _wanted_presets(args: argparse.Namespace) -> Optional[set[str]]:
    if getattr(args, "stage1_fgt", False):
        return set(STAGE1_FGT_PRESETS)
    if args.presets:
        toks = {p.strip().upper() for p in args.presets.split(",") if p.strip()}
        if "ALL" in toks:
            return None
        return toks
    return None


def cmd_status(args: argparse.Namespace) -> None:
    manifest = _load_manifest()
    jobs = list(manifest.get("jobs", {}).values())
    wanted = _wanted_presets(args)
    if wanted is not None:
        jobs = [j for j in jobs if j["preset"] in wanted]

    def _check(j: Dict[str, Any]) -> Tuple[str, int, str, str]:
        txt = ""
        for attempt in range(4):
            r = run_kaggle_cli(j["iid"], ["kernels", "status", j["slug"]], check=False, capture_output=True)
            txt = ((r.stdout or "") + " " + (r.stderr or "")).strip()
            if r.returncode == 0:
                break
            if ("404" in txt or "429" in txt) and attempt < 3:
                time.sleep(2.0 * (attempt + 1))
                continue
            break
        return j["key"], j["iid"], j["slug"], txt

    with ThreadPoolExecutor(max_workers=6) as ex:
        for key, iid, slug, txt in ex.map(_check, jobs):
            print(f"  [K{iid}] {key:22s} | {txt}", flush=True)


def cmd_harvest(args: argparse.Namespace) -> None:
    manifest = _load_manifest()
    jobs = list(manifest.get("jobs", {}).values())
    wanted = _wanted_presets(args)
    if wanted is not None:
        jobs = [j for j in jobs if j["preset"] in wanted]

    HARVEST_DL_DIR.mkdir(parents=True, exist_ok=True)
    V52_WAVE_REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    def _pull(j: Dict[str, Any]) -> Dict[str, Any]:
        out_dir = HARVEST_DL_DIR / j["key"]
        out_dir.mkdir(parents=True, exist_ok=True)
        r = run_kaggle_cli(j["iid"], ["kernels", "output", j["slug"], "-p", str(out_dir)], check=False, capture_output=True)
        rpts = list(out_dir.rglob(f"{j['symbol']}_*_report.json"))
        if (r.returncode != 0 or not rpts):
            time.sleep(15.0)
            r = run_kaggle_cli(j["iid"], ["kernels", "output", j["slug"], "-p", str(out_dir)], check=False, capture_output=True)
        return {"job": j, "rc": r.returncode, "dir": out_dir, "msg": ((r.stdout or "") + (r.stderr or "")).strip()[:160]}

    with ThreadPoolExecutor(max_workers=8) as ex:
        pulled = list(ex.map(_pull, jobs))

    total_cert = 0
    for item in pulled:
        j = item["job"]
        out_dir: Path = item["dir"]
        sym = j["symbol"]
        preset = j["preset"]
        rpts = list(out_dir.rglob(f"{sym}_*_report.json"))
        cert_n = 0
        for rpt in rpts:
            data = json.loads(rpt.read_text(encoding="utf-8"))
            dest_rpt = V52_WAVE_REPORTS_DIR / f"new6_{sym}_{preset}_report.json"
            dest_rpt.write_text(json.dumps(data, indent=2), encoding="utf-8")
            for fin in data.get("finalists", []):
                if fin.get("holdout_tier") in CERTIFIED_TIERS:
                    cert_n += 1
                    cid = fin.get("candidate_id", "unknown")
                    code = fin.get("code_str")
                    if code:
                        sym_strat_dir = V52_STRATEGIES_DIR / sym
                        sym_strat_dir.mkdir(parents=True, exist_ok=True)
                        (sym_strat_dir / f"{cid}.py").write_text(code, encoding="utf-8")
                    else:
                        py_matches = list(out_dir.rglob(f"*{cid}*.py"))
                        if py_matches:
                            sym_strat_dir = V52_STRATEGIES_DIR / sym
                            sym_strat_dir.mkdir(parents=True, exist_ok=True)
                            (sym_strat_dir / py_matches[0].name).write_text(
                                py_matches[0].read_text(encoding="utf-8"), encoding="utf-8"
                            )
        total_cert += cert_n
        print(f"  [HARVEST K{j['iid']}] {j['key']:20s} rc={item['rc']} reports={len(rpts)} certified={cert_n}", flush=True)
    print(f"Total certified strategies harvested: {total_cert}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", default=",".join(NEW6_SYMBOLS))
    ap.add_argument("--presets", default="MA_CORE,MA_SESWMR,MA_SWARM_A,MA_SWARM_B")
    ap.add_argument("--accel", default="cpu", choices=["cpu", "gpu", "tpu"])
    ap.add_argument("--slot-plan", default="")
    ap.add_argument("--stage1-fgt", action="store_true", help="Push/check/harvest the 29-kernel Stage 1 F/G/T tri-accelerator plan")
    ap.add_argument("--only-unpushed", action="store_true")
    ap.add_argument("--skip-sync", action="store_true")
    ap.add_argument("--push", action="store_true")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--harvest", action="store_true")
    args = ap.parse_args()

    if args.push:
        cmd_push(args)
    elif args.status:
        cmd_status(args)
    elif args.harvest:
        cmd_harvest(args)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
