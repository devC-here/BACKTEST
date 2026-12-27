#!/usr/bin/env python3
"""
Plan 2: 6 x 2-Symbol CPU Dispatcher & Harvester (`scripts/dispatch_plan2_microstructure.py`)
=============================================================================================
Dispatches 6 x 2-symbol CPU kernels concurrently across K2..K5:
  - K2: EURGBP,GBPCHF
  - K3: AUDCAD,AUDNZD
  - K4: EURNZD,NZDCAD
  - K4: AUDUSD,GBPUSD
  - K5: USDCHF,USDCAD
  - K5: EURUSD,GBPJPY

Mounts ONLY the tick shards needed for each 2-symbol pair + `<user>/trd-10yr-code-sync`
with `is_private=true`, `enable_gpu=false`, `enable_tpu=false`, `enable_internet=false`.

Usage:
  .venv\\Scripts\\python.exe -u scripts/dispatch_plan2_microstructure.py --dry-run
  .venv\\Scripts\\python.exe -u scripts/dispatch_plan2_microstructure.py --push
  .venv\\Scripts\\python.exe -u scripts/dispatch_plan2_microstructure.py --status
  .venv\\Scripts\\python.exe -u scripts/dispatch_plan2_microstructure.py --harvest
"""
from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ta_edge_sop.kaggle_accounts import (  # noqa: E402
    get_10yr_datasets,
    get_instance_info,
    run_kaggle_cli,
)
from ta_edge_sop.lib.kaggle_wave import sync_all_accounts, validate_wave_script_ast  # noqa: E402
from ta_edge_sop.ta_core import CERTIFIED_TIERS  # noqa: E402


PLAN2_KERNEL_SPECS: List[Tuple[int, Tuple[str, str]]] = [
    (2, ("EURGBP", "GBPCHF")),
    (3, ("AUDCAD", "AUDNZD")),
    (4, ("EURNZD", "NZDCAD")),
    (4, ("AUDUSD", "GBPUSD")),
    (5, ("USDCHF", "USDCAD")),
    (5, ("EURUSD", "GBPJPY")),
]

PLAN2_W2_KERNEL_SPECS: List[Tuple[int, Tuple[str, str]]] = [
    (2, ("EURGBP", "GBPCHF")),
    (2, ("AUDCAD", "AUDNZD")),
    (3, ("EURNZD", "NZDCAD")),
    (3, ("AUDUSD", "GBPUSD")),
    (4, ("USDCHF", "USDCAD")),
    (5, ("EURUSD", "GBPJPY")),
    (5, ("EURJPY", "AUDJPY")),
]

STAGING_ROOT = ROOT_DIR / "scratch" / "plan2_micro"
MANIFEST_PATH = STAGING_ROOT / "dispatch_plan2_manifest.json"
HARVEST_OUT_DIR = ROOT_DIR / "v5.0" / "four_frontiers" / "plan2_microstructure"

_WAVE_CFG: Dict[str, Dict[str, Any]] = {
    "wave1": {
        "specs": PLAN2_KERNEL_SPECS,
        "slug_prefix": "trd-10yr-plan2-ms-",
        "title_prefix": "TRD 10YR Plan2 MS",
        "folder_prefix": "",
        "py_prefix": "plan2_ms_",
        "max_finalists": "12",
        "manifest_path": STAGING_ROOT / "dispatch_plan2_manifest.json",
        "harvest_dir": HARVEST_OUT_DIR,
        "summary_name": "PLAN2_HARVEST_SUMMARY.json",
        "report_suffix": "_plan2_ms_report.json",
    },
    "wave2": {
        "specs": PLAN2_W2_KERNEL_SPECS,
        "slug_prefix": "trd-10yr-plan2-w2-",
        "title_prefix": "TRD 10YR Plan2 W2",
        "folder_prefix": "w2_",
        "py_prefix": "plan2_w2_",
        "max_finalists": "14",
        "manifest_path": STAGING_ROOT / "dispatch_plan2_w2_manifest.json",
        "harvest_dir": HARVEST_OUT_DIR / "wave2",
        "summary_name": "PLAN2_W2_HARVEST_SUMMARY.json",
        "report_suffix": "_plan2_w2_ms_report.json",
    },
}

KERNEL_TEMPLATE = '''#!/usr/bin/env python3
"""TRD 10YR Plan 2 Microstructure Runner: __SYMBOLS__ (K__IID__ CPU)"""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import shutil
import subprocess
import sys
from pathlib import Path


def main() -> None:
    k_in = Path("/kaggle/input")
    code_src = None
    for p in k_in.iterdir():
        if "trd-10yr-code-sync" in p.name or (p / "ta_edge_sop").exists():
            code_src = p
            break
    if code_src is None:
        for p in k_in.rglob("ta_edge_sop"):
            code_src = p.parent
            break
    if code_src is None:
        raise FileNotFoundError("Could not find trd-10yr-code-sync in /kaggle/input")

    work_repo = Path("/tmp/repo")
    if work_repo.exists():
        shutil.rmtree(work_repo, ignore_errors=True)
    shutil.copytree(code_src, work_repo)

    ticks_root = Path("/tmp/ticks_10yr")
    ticks_root.mkdir(parents=True, exist_ok=True)
    search_roots = list(sorted(k_in.iterdir()))
    ds_sub = k_in / "datasets" / "devchaudharyyy2"
    if ds_sub.exists():
        search_roots.extend(sorted(ds_sub.iterdir()))
    for ds_dir in search_roots:
        if "trd-10yr-ticks-shard" not in ds_dir.name or not ds_dir.is_dir():
            continue
        for sym_dir in ds_dir.iterdir():
            if sym_dir.is_dir() and sym_dir.name.isupper() and len(sym_dir.name) == 6:
                link_p = ticks_root / sym_dir.name
                if not link_p.exists():
                    link_p.symlink_to(sym_dir, target_is_directory=True)

    os.chdir(work_repo)
    sys.path.insert(0, str(work_repo))
    env = os.environ.copy()
    env["TRD_10YR_VAULT_DIR"] = str(ticks_root)
    env["PYTHONUNBUFFERED"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["OMP_NUM_THREADS"] = "1"

    cmd = [
        sys.executable, "-u", "-m",
        "ta_edge_sop.four_frontiers.plan2_tick_microstructure",
        "--wave", "__WAVE__",
        "--symbols", "__SYMBOLS__",
        "--timeframes", "60,120,180,240",
        "--max-holdout-finalists", "__MAX_FINALISTS__",
        "--target-risk-usd", "78.0",
        "--workers", "__WORKERS__",
        "--out-dir", "/kaggle/working",
    ]
    subprocess.run(cmd, check=True, env=env)


if __name__ == "__main__":
    main()
'''


def _parse_symbols_filter(symbols_arg: str) -> set[str]:
    if not symbols_arg.strip():
        return set()
    return {s.strip().upper() for s in symbols_arg.split(",") if s.strip()}


def _get_wave_cfg(wave: str) -> Dict[str, Any]:
    w = str(wave).strip().lower()
    if w not in _WAVE_CFG:
        raise ValueError(f"Unknown wave={wave!r}; expected one of {tuple(_WAVE_CFG.keys())}")
    return _WAVE_CFG[w]


def _selected_specs(symbols_arg: str = "", wave: str = "wave1") -> List[Tuple[int, Tuple[str, str]]]:
    specs = list(_get_wave_cfg(wave)["specs"])
    want = _parse_symbols_filter(symbols_arg)
    if not want:
        return specs
    return [
        (iid, pair)
        for iid, pair in specs
        if any(sym in want for sym in pair)
    ]


def stage_kernel_bundle(
    iid: int,
    symbols: Tuple[str, str],
    workers: int = 4,
    wave: str = "wave1",
) -> Dict[str, Any]:
    """Stages runner `.py` and strict CPU-only `kernel-metadata.json` for a 2-symbol kernel."""
    cfg = _get_wave_cfg(wave)
    info = get_instance_info(iid)
    user = str(info["username"])
    sym_list = [s.upper() for s in symbols]
    pair_tag = "-".join(s.lower() for s in sym_list)
    slug = f"{user}/{cfg['slug_prefix']}{pair_tag}"

    kdir = STAGING_ROOT / f"{cfg['folder_prefix']}k{iid}_{pair_tag}"
    kdir.mkdir(parents=True, exist_ok=True)
    py_name = f"{cfg['py_prefix']}{pair_tag.replace('-', '_')}.py"
    code = (
        KERNEL_TEMPLATE
        .replace("__WAVE__", str(wave).lower())
        .replace("__SYMBOLS__", ",".join(sym_list))
        .replace("__IID__", str(iid))
        .replace("__MAX_FINALISTS__", str(cfg["max_finalists"]))
        .replace("__WORKERS__", str(max(1, int(workers))))
    )
    if not validate_wave_script_ast(code):
        raise SyntaxError(f"Generated runner script failed AST validation: {py_name}")
    (kdir / py_name).write_text(code, encoding="utf-8")

    datasets = get_10yr_datasets(
        iid,
        include_code_sync=True,
        include_disc_m15=False,
        symbols=sym_list,
    )
    meta = {
        "id": slug,
        "title": f"{cfg['title_prefix']} {' '.join(sym_list)}",
        "code_file": py_name,
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": False,
        "enable_tpu": False,
        "enable_internet": False,
        "dataset_sources": datasets,
        "competition_sources": [],
        "kernel_sources": [],
    }
    (kdir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return {
        "iid": int(iid),
        "wave": str(wave).lower(),
        "username": user,
        "symbols": sym_list,
        "pair_tag": pair_tag,
        "slug": slug,
        "kdir": str(kdir),
        "code_file": py_name,
        "dataset_sources": datasets,
        "meta": meta,
    }


def dry_run_plan2(symbols_arg: str = "", workers: int = 4, wave: str = "wave1") -> List[Dict[str, Any]]:
    specs = _selected_specs(symbols_arg, wave=wave)
    staged = [stage_kernel_bundle(iid, pair, workers=workers, wave=wave) for iid, pair in specs]
    print(f"[PLAN2 {wave.upper()} DRY-RUN] Staged {len(staged)} x 2-symbol CPU kernels:", flush=True)
    for item in staged:
        m = item["meta"]
        print(
            f"  K{item['iid']} | {','.join(item['symbols']):<14} | slug={item['slug']} | title={m['title']} | "
            f"priv={m['is_private']} gpu={m['enable_gpu']} tpu={m['enable_tpu']} net={m['enable_internet']} | "
            f"datasets={m['dataset_sources']}",
            flush=True,
        )
    return staged


def push_plan2(
    symbols_arg: str = "",
    workers: int = 4,
    sync_code: bool = False,
    wave: str = "wave1",
) -> List[Dict[str, Any]]:
    cfg = _get_wave_cfg(wave)
    specs = _selected_specs(symbols_arg, wave=wave)
    if not specs:
        raise ValueError(f"No Plan 2 ({wave}) kernels matched --symbols={symbols_arg!r}")
    if sync_code:
        iids = sorted({iid for iid, _ in specs})
        rc = sync_all_accounts(iids)
        if rc != 0:
            raise RuntimeError(f"sync_all_accounts({iids}) returned non-zero exit code {rc}")

    staged = [stage_kernel_bundle(iid, pair, workers=workers, wave=wave) for iid, pair in specs]

    def _push_one(item: Dict[str, Any]) -> Dict[str, Any]:
        iid = int(item["iid"])
        kdir = Path(item["kdir"])
        res = run_kaggle_cli(iid, ["kernels", "push", "-p", str(kdir)], check=False, capture_output=True)
        out = "\n".join(s.strip() for s in (res.stdout, res.stderr) if s and s.strip())
        low = out.lower()
        ok = (res.returncode == 0) and ("kernel push error" not in low) and ("error:" not in low)
        print(f"[PUSH {wave.upper()} K{iid} CPU {','.join(item['symbols'])}] ok={ok} | {out}", flush=True)
        if not ok:
            raise RuntimeError(f"Push failed for {item['slug']}: {out}")
        return {
            "iid": iid,
            "wave": str(wave).lower(),
            "symbols": item["symbols"],
            "pair_tag": item["pair_tag"],
            "slug": item["slug"],
        }

    with ThreadPoolExecutor(max_workers=len(staged)) as pool:
        dispatched = list(pool.map(_push_one, staged))

    mpath: Path = cfg["manifest_path"]
    mpath.parent.mkdir(parents=True, exist_ok=True)
    mpath.write_text(json.dumps(dispatched, indent=2), encoding="utf-8")
    print(f"[PLAN2 {wave.upper()} PUSHED] {len(dispatched)} kernels -> {mpath}", flush=True)
    return dispatched


def _load_manifest(symbols_arg: str = "", wave: str = "wave1") -> List[Dict[str, Any]]:
    cfg = _get_wave_cfg(wave)
    mpath: Path = cfg["manifest_path"]
    want = _parse_symbols_filter(symbols_arg)
    if mpath.exists():
        items = json.loads(mpath.read_text(encoding="utf-8"))
    else:
        items = []
        for iid, pair in cfg["specs"]:
            user = str(get_instance_info(iid)["username"])
            pair_tag = "-".join(s.lower() for s in pair)
            items.append({
                "iid": iid,
                "wave": str(wave).lower(),
                "symbols": list(pair),
                "pair_tag": pair_tag,
                "slug": f"{user}/{cfg['slug_prefix']}{pair_tag}",
            })
    if want:
        items = [it for it in items if any(s.upper() in want for s in it.get("symbols", []))]
    return items


def status_plan2(symbols_arg: str = "", wave: str = "wave1") -> Dict[str, str]:
    items = _load_manifest(symbols_arg, wave=wave)
    states: Dict[str, str] = {}

    def _check_one(it: Dict[str, Any]) -> Tuple[str, int, str, str]:
        iid = int(it["iid"])
        slug = str(it["slug"])
        syms = ",".join(it["symbols"])
        res = run_kaggle_cli(iid, ["kernels", "status", slug], check=False, capture_output=True)
        msg = (res.stdout or res.stderr or "").strip()
        return slug, iid, syms, msg

    with ThreadPoolExecutor(max_workers=max(1, len(items))) as pool:
        for slug, iid, syms, msg in pool.map(_check_one, items):
            states[slug] = msg
            print(f"[STATUS {wave.upper()} K{iid} CPU {syms:<14}] {slug} -> {msg}", flush=True)
    return states


def harvest_plan2(symbols_arg: str = "", wave: str = "wave1") -> Dict[str, Any]:
    """
    Pulls kernel outputs from K2..K5 in parallel and saves reports + certified `.py`
    strategies to `v5.0/four_frontiers/plan2_microstructure/` (wave1) or
    `v5.0/four_frontiers/plan2_microstructure/wave2/` (wave2).
    Never modifies `v5.0/FLEET_MANIFEST.json`.
    """
    cfg = _get_wave_cfg(wave)
    items = _load_manifest(symbols_arg, wave=wave)
    dl_root = STAGING_ROOT / f"{cfg['folder_prefix']}harvest"
    dl_root.mkdir(parents=True, exist_ok=True)
    out_dir: Path = cfg["harvest_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    strat_root = out_dir / "strategies"
    strat_root.mkdir(parents=True, exist_ok=True)

    def _fetch_one(it: Dict[str, Any]) -> Tuple[Dict[str, Any], Path, int, str]:
        iid = int(it["iid"])
        slug = str(it["slug"])
        fdir = dl_root / str(it["pair_tag"])
        fdir.mkdir(parents=True, exist_ok=True)
        res = run_kaggle_cli(iid, ["kernels", "output", slug, "-p", str(fdir)], check=False, capture_output=True)
        return it, fdir, int(res.returncode), (res.stdout or res.stderr or "").strip()

    with ThreadPoolExecutor(max_workers=max(1, len(items))) as pool:
        fetched = list(pool.map(_fetch_one, items))

    summary_rows: List[Dict[str, Any]] = []
    certified_all: List[Dict[str, Any]] = []
    rep_suffix = str(cfg["report_suffix"])

    for it, fdir, rc, msg in fetched:
        for sym in it["symbols"]:
            sym_u = sym.upper()
            rep_src = fdir / f"{sym_u.lower()}{rep_suffix}"
            if not rep_src.exists():
                print(f"[HARVEST MISS {wave.upper()} K{it['iid']} {sym_u}] rc={rc} | {msg}", flush=True)
                continue
            rep = json.loads(rep_src.read_text(encoding="utf-8"))
            rep_dst = out_dir / f"{sym_u.lower()}{rep_suffix}"
            rep_dst.write_text(json.dumps(rep, indent=2), encoding="utf-8")

            sym_strat_dir = strat_root / sym_u
            sym_strat_dir.mkdir(parents=True, exist_ok=True)
            cert_cnt = 0
            for fin in rep.get("finalists", []):
                tier = fin.get("holdout_tier")
                code_str = fin.get("code_str", "")
                if tier in CERTIFIED_TIERS and code_str:
                    cid = str(fin["candidate_id"])
                    py_dst = sym_strat_dir / f"{cid}.py"
                    py_dst.write_text(code_str, encoding="utf-8")
                    cert_cnt += 1
                    certified_all.append({
                        "strategy_id": cid,
                        "symbol": sym_u,
                        "wave": str(wave).lower(),
                        "family": fin.get("family"),
                        "tf": fin.get("tf"),
                        "tier": tier,
                        "target_risk_usd": fin.get("target_risk_usd", 78.0),
                        "file": str(py_dst.relative_to(ROOT_DIR)).replace("\\", "/"),
                        "holdout_viability": fin.get("holdout_viability", {}),
                        "holdout_15_19": fin.get("holdout_15_19", {}),
                        "holdout_21_26": fin.get("holdout_21_26", {}),
                    })

            summary_rows.append({
                "symbol": sym_u,
                "wave": str(wave).lower(),
                "tested_configs": rep.get("tested_configs", 0),
                "disc_survivors": rep.get("disc_survivors_count", 0),
                "comp_survivors": rep.get("comp_survivors_count", 0),
                "holdout_finalists": rep.get("holdout_finalists_count", 0),
                "certified": cert_cnt,
                "elapsed_s": rep.get("elapsed_s", 0.0),
                "report_file": str(rep_dst.relative_to(ROOT_DIR)).replace("\\", "/"),
            })
            print(
                f"[HARVEST OK {wave.upper()} {sym_u}] tested={rep.get('tested_configs', 0)} | "
                f"disc={rep.get('disc_survivors_count', 0)} | comp={rep.get('comp_survivors_count', 0)} | "
                f"cert={cert_cnt}/{rep.get('holdout_finalists_count', 0)}",
                flush=True,
            )

    summary = {
        "plan": "PLAN2_TICK_MICROSTRUCTURE" if wave == "wave1" else "PLAN2_TICK_MICROSTRUCTURE_WAVE2",
        "wave": str(wave).lower(),
        "symbols_harvested": len(summary_rows),
        "total_certified": len(certified_all),
        "rows": summary_rows,
        "certified_strategies": certified_all,
    }
    sum_path = out_dir / str(cfg["summary_name"])
    sum_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if wave == "wave2":
        root_sum = HARVEST_OUT_DIR / str(cfg["summary_name"])
        root_sum.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[PLAN2 {wave.upper()} HARVEST DONE] {len(certified_all)} certified strategies -> {sum_path}", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Dispatch & harvest Plan 2 (Wave 1: 6 kernels; Wave 2: 7 kernels / 14 pairs).")
    parser.add_argument("--wave", default="wave1", choices=("wave1", "wave2"), help="wave1 (default 6 kernels) or wave2 (7 kernels / 14 FX pairs).")
    parser.add_argument("--dry-run", action="store_true", help="Stage kernel files locally without pushing.")
    parser.add_argument("--push", action="store_true", help="Push 2-symbol CPU kernels concurrently across K2..K5.")
    parser.add_argument("--sync", action="store_true", help="Sync code dataset before --push.")
    parser.add_argument("--status", action="store_true", help="Check Kaggle kernel status concurrently.")
    parser.add_argument("--harvest", action="store_true", help="Download reports & save certified .py strategies.")
    parser.add_argument("--symbols", default="", help="Optional comma-separated symbol filter.")
    parser.add_argument("--workers", type=int, default=4, help="Workers per symbol inside Kaggle CPU VMs.")
    args = parser.parse_args()

    if args.dry_run:
        dry_run_plan2(symbols_arg=args.symbols, workers=args.workers, wave=args.wave)
    elif args.push:
        push_plan2(symbols_arg=args.symbols, workers=args.workers, sync_code=bool(args.sync), wave=args.wave)
    elif args.status:
        status_plan2(symbols_arg=args.symbols, wave=args.wave)
    elif args.harvest:
        harvest_plan2(symbols_arg=args.symbols, wave=args.wave)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
