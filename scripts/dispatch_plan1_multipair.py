#!/usr/bin/env python3
"""
Plan 1 Multi-Pair Relative Value 5-Kernel Kaggle Dispatcher & Harvester
(`scripts/dispatch_plan1_multipair.py`)
=======================================================================
Dispatches 5 x 2-symbol CPU kernels concurrently across K2..K4:
  - K2: EURGBP,GBPCHF
  - K2: AUDCAD,NZDCAD
  - K3: AUDNZD,EURNZD
  - K3: USDCHF,AUDUSD
  - K4: GBPUSD,USDCAD

Mounts ALL 6 tick shards + `devchaudharyyy2/trd-10yr-discovery-m15` + `<user>/trd-10yr-code-sync`
(`is_private: true`, `enable_gpu: false`, `enable_tpu: false`, `enable_internet: false`).

Usage:
  .venv\\Scripts\\python.exe -u scripts/dispatch_plan1_multipair.py --dry-run
  .venv\\Scripts\\python.exe -u scripts/dispatch_plan1_multipair.py --push --sync
  .venv\\Scripts\\python.exe -u scripts/dispatch_plan1_multipair.py --status
  .venv\\Scripts\\python.exe -u scripts/dispatch_plan1_multipair.py --harvest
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
from typing import Any, Dict, List, Optional, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ta_edge_sop.kaggle_accounts import (  # noqa: E402
    TEN_YR_DISC_M15_SLUG,
    TEN_YR_SHARD_SLUGS,
    get_10yr_datasets,
    get_instance_info,
    run_kaggle_cli,
)
from ta_edge_sop.lib.kaggle_wave import (  # noqa: E402
    CODE_SYNC_SLUG,
    sync_all_accounts,
    validate_wave_script_ast,
)
from ta_edge_sop.ta_core import CERTIFIED_TIERS  # noqa: E402

PLAN1_SHARDS: Tuple[Tuple[int, Tuple[str, str]], ...] = (
    (2, ("EURGBP", "GBPCHF")),
    (2, ("AUDCAD", "NZDCAD")),
    (3, ("AUDNZD", "EURNZD")),
    (3, ("USDCHF", "AUDUSD")),
    (4, ("GBPUSD", "USDCAD")),
)

PLAN1_W2_SHARDS: Tuple[Tuple[int, Tuple[str, str]], ...] = (
    (2, ("EURGBP", "GBPCHF")),
    (2, ("AUDCAD", "NZDCAD")),
    (3, ("AUDNZD", "EURNZD")),
    (3, ("USDCHF", "AUDUSD")),
    (4, ("GBPUSD", "USDCAD")),
    (4, ("EURUSD", "GBPJPY")),
    (5, ("EURJPY", "AUDJPY")),
)

KERNEL_TEMPLATE = '''#!/usr/bin/env python3
"""TRD 10YR Plan 1 Multi-Pair RV Kernel: __SYMBOLS__ (K__IID__ CPU)"""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import shutil
import subprocess
import sys
from pathlib import Path


def _find_code_src(k_in: Path) -> Path:
    for p in k_in.iterdir():
        if "trd-10yr-code-sync" in p.name or (p / "ta_edge_sop").exists():
            return p
    for p in k_in.rglob("ta_edge_sop"):
        if p.is_dir():
            return p.parent
    raise FileNotFoundError("Could not locate trd-10yr-code-sync under /kaggle/input")


def _find_disc_m15_dir(k_in: Path) -> Path:
    for match in k_in.rglob("*_disc_m15.parquet"):
        return match.parent
    raise FileNotFoundError("Could not locate *_disc_m15.parquet under /kaggle/input")


def main() -> None:
    k_in = Path("/kaggle/input")
    code_src = _find_code_src(k_in)
    disc_dir = _find_disc_m15_dir(k_in)

    work_repo = Path("/tmp/repo")
    if work_repo.exists():
        shutil.rmtree(work_repo, ignore_errors=True)
    shutil.copytree(code_src, work_repo)

    ticks_root = Path("/tmp/ticks_10yr")
    ticks_root.mkdir(parents=True, exist_ok=True)
    for era_dir in k_in.rglob("era_2015_2019"):
        if not era_dir.is_dir():
            continue
        sym_dir = era_dir.parent
        sym = sym_dir.name
        if sym.isupper() and len(sym) == 6 and sym != "USDJPY" and (sym_dir / "era_2021_2026").is_dir():
            link_p = ticks_root / sym
            if not link_p.exists():
                link_p.symlink_to(sym_dir, target_is_directory=True)

    os.chdir(work_repo)
    sys.path.insert(0, str(work_repo))
    env = os.environ.copy()
    env["TRD_10YR_VAULT_DIR"] = str(ticks_root)
    env["TA_DISC_M15_DIR"] = str(disc_dir)
    env["PYTHONUNBUFFERED"] = "1"
    cmd = [
        sys.executable, "-u", "-m", "ta_edge_sop.four_frontiers.plan1_multipair_rv",
        "--wave", "__WAVE__",
        "--symbols", "__SYMBOLS__",
        "--timeframes", "__TIMEFRAMES__",
        "--target-risk-usd", "__TARGET_RISK_USD__",
        "--workers", "4",
        "--out-dir", "/kaggle/working",
    ]
    subprocess.run(cmd, check=True, env=env)


if __name__ == "__main__":
    main()
'''


def _shards_for_wave(wave: str) -> Tuple[Tuple[int, Tuple[str, str]], ...]:
    return PLAN1_W2_SHARDS if str(wave).strip().lower() == "wave2" else PLAN1_SHARDS


def _manifest_path(wave: str = "wave1") -> Path:
    fname = "dispatch_manifest_w2.json" if str(wave).strip().lower() == "wave2" else "dispatch_manifest.json"
    return ROOT_DIR / "scratch" / "plan1_multipair" / fname


def _kernel_title_and_slug(user: str, syms: Tuple[str, str], wave: str = "wave1") -> Tuple[str, str]:
    tag = "W2" if str(wave).strip().lower() == "wave2" else "RV"
    title = f"TRD 10YR Plan1 {tag} {syms[0]} {syms[1]}"
    slug_name = title.lower().replace(" ", "-")
    return title, f"{user}/{slug_name}"


def _stage_shard(
    iid: int,
    syms: Tuple[str, str],
    wave: str = "wave1",
    timeframes: str = "",
    target_risk_usd: float = 78.0,
) -> Dict[str, Any]:
    wave_l = str(wave).strip().lower()
    tfs_use = timeframes.strip() or ("60,120,180,240" if wave_l == "wave2" else "60,120,240")
    info = get_instance_info(iid)
    user = str(info["username"])
    title, slug = _kernel_title_and_slug(user, syms, wave=wave_l)
    sym_csv = ",".join(syms)
    tag = "_".join(s.lower() for s in syms)

    dir_prefix = "w2_" if wave_l == "wave2" else ""
    kdir = ROOT_DIR / "scratch" / "plan1_multipair" / f"{dir_prefix}k{iid}_{tag}"
    kdir.mkdir(parents=True, exist_ok=True)
    py_name = f"run_plan1_{dir_prefix}{tag}.py"
    code = (
        KERNEL_TEMPLATE
        .replace("__WAVE__", wave_l)
        .replace("__SYMBOLS__", sym_csv)
        .replace("__IID__", str(iid))
        .replace("__TIMEFRAMES__", tfs_use)
        .replace("__TARGET_RISK_USD__", str(float(target_risk_usd)))
    )
    if not validate_wave_script_ast(code):
        raise SyntaxError(f"Generated kernel script failed AST validation for {sym_csv}")
    (kdir / py_name).write_text(code, encoding="utf-8")

    # Mount ALL 6 tick shards + devchaudharyyy2/trd-10yr-discovery-m15 + <user>/trd-10yr-code-sync
    datasets = get_10yr_datasets(iid, include_code_sync=True, include_disc_m15=True, symbols=None)
    meta = {
        "id": slug,
        "title": title,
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
        "iid": iid,
        "username": user,
        "symbols": list(syms),
        "symbols_csv": sym_csv,
        "slug": slug,
        "title": title,
        "kdir": str(kdir),
        "py_path": str(kdir / py_name),
        "meta_path": str(kdir / "kernel-metadata.json"),
        "meta": meta,
    }


def _validate_staged_kernel(staged: Dict[str, Any]) -> None:
    meta = staged["meta"]
    user = staged["username"]
    title_slug = str(meta["title"]).lower().replace(" ", "-")
    id_user, id_slug = str(meta["id"]).split("/", 1)
    assert id_user == user, f"User mismatch: {id_user} != {user}"
    assert title_slug == id_slug, f"Kernel title slug {title_slug!r} != id slug {id_slug!r}"
    assert meta["is_private"] is True
    assert meta["enable_gpu"] is False
    assert meta["enable_tpu"] is False
    assert meta["enable_internet"] is False

    ds = set(meta["dataset_sources"])
    expected_shards = {f"devchaudharyyy2/{s}" for s in TEN_YR_SHARD_SLUGS}
    assert expected_shards.issubset(ds), f"Missing tick shards: {expected_shards - ds}"
    assert TEN_YR_DISC_M15_SLUG in ds, f"Missing discovery M15 dataset: {TEN_YR_DISC_M15_SLUG}"
    assert f"{user}/{CODE_SYNC_SLUG}" in ds, f"Missing code-sync dataset: {user}/{CODE_SYNC_SLUG}"
    assert validate_wave_script_ast(Path(staged["py_path"]).read_text(encoding="utf-8"))


def _selected_shards(symbols_filter: str = "", wave: str = "wave1") -> List[Tuple[int, Tuple[str, str]]]:
    base_shards = _shards_for_wave(wave)
    if not symbols_filter.strip():
        return list(base_shards)
    want = {s.strip().upper() for s in symbols_filter.split(",") if s.strip()}
    out = []
    for iid, syms in base_shards:
        sub = tuple(s for s in syms if s in want)
        if sub:
            out.append((iid, syms))
    return out


def dry_run_plan1(
    symbols_filter: str = "",
    timeframes: str = "",
    target_risk_usd: float = 78.0,
    wave: str = "wave1",
) -> List[Dict[str, Any]]:
    wave_l = str(wave).strip().lower()
    shards = _selected_shards(symbols_filter, wave=wave_l)
    staged_list: List[Dict[str, Any]] = []
    for iid, syms in shards:
        st = _stage_shard(iid, syms, wave=wave_l, timeframes=timeframes, target_risk_usd=target_risk_usd)
        _validate_staged_kernel(st)
        staged_list.append(st)
        print(
            f"[DRY-RUN OK {wave_l.upper()}] K{iid} ({st['username']}) | {st['symbols_csv']:<13} | "
            f"id={st['slug']} | datasets={len(st['meta']['dataset_sources'])} | AST+META=VALID",
            flush=True,
        )
    return staged_list


def push_plan1(
    symbols_filter: str = "",
    timeframes: str = "",
    target_risk_usd: float = 78.0,
    do_sync: bool = False,
    wave: str = "wave1",
) -> List[Dict[str, Any]]:
    wave_l = str(wave).strip().lower()
    if do_sync:
        accts = (2, 3, 4, 5) if wave_l == "wave2" else (2, 3, 4)
        rc = sync_all_accounts(accts)
        if rc != 0:
            raise RuntimeError(f"sync_all_accounts returned non-zero exit code: {rc}")

    staged_list = dry_run_plan1(symbols_filter=symbols_filter, timeframes=timeframes, target_risk_usd=target_risk_usd, wave=wave_l)

    def _push_one(st: Dict[str, Any]) -> Dict[str, Any]:
        iid = int(st["iid"])
        res = run_kaggle_cli(iid, ["kernels", "push", "-p", st["kdir"]], check=False, capture_output=True)
        out = "\n".join(x.strip() for x in (res.stdout, res.stderr) if x and x.strip())
        ok = (res.returncode == 0) and ("kernel push error" not in out.lower()) and ("error:" not in out.lower())
        return {**st, "ok": ok, "push_output": out}

    dispatched: List[Dict[str, Any]] = []
    errors: List[str] = []
    with ThreadPoolExecutor(max_workers=7) as pool:
        for res in pool.map(_push_one, staged_list):
            print(f"[PUSH {wave_l.upper()} K{res['iid']} CPU {res['symbols_csv']}] ok={res['ok']} | {res['push_output']}", flush=True)
            if not res["ok"]:
                errors.append(f"K{res['iid']} {res['symbols_csv']}: {res['push_output']}")
            else:
                dispatched.append({
                    "iid": res["iid"],
                    "username": res["username"],
                    "symbols": res["symbols"],
                    "slug": res["slug"],
                    "title": res["title"],
                    "wave": wave_l,
                })

    mp = _manifest_path(wave_l)
    mp.parent.mkdir(parents=True, exist_ok=True)
    mp.write_text(json.dumps(dispatched, indent=2), encoding="utf-8")
    print(f"[MANIFEST SAVED] {len(dispatched)}/{len(staged_list)} kernels -> {mp}", flush=True)
    if errors:
        raise RuntimeError("; ".join(errors))
    return dispatched


def _load_manifest(symbols_filter: str = "", wave: str = "wave1") -> List[Dict[str, Any]]:
    wave_l = str(wave).strip().lower()
    mp = _manifest_path(wave_l)
    if mp.exists():
        items = json.loads(mp.read_text(encoding="utf-8"))
    else:
        items = []
        for iid, syms in _shards_for_wave(wave_l):
            user = str(get_instance_info(iid)["username"])
            title, slug = _kernel_title_and_slug(user, syms, wave=wave_l)
            items.append({"iid": iid, "username": user, "symbols": list(syms), "slug": slug, "title": title, "wave": wave_l})
    if symbols_filter.strip():
        want = {s.strip().upper() for s in symbols_filter.split(",") if s.strip()}
        items = [it for it in items if any(s in want for s in it.get("symbols", []))]
    return items


def _print_error_tail(iid: int, slug: str) -> None:
    try:
        kname = slug.split("/", 1)[1]
        out_dir = ROOT_DIR / "scratch" / "plan1_multipair" / "logs" / kname
        out_dir.mkdir(parents=True, exist_ok=True)
        run_kaggle_cli(iid, ["kernels", "output", slug, "-p", str(out_dir)], check=False, capture_output=True)
        log_p = out_dir / f"{kname}.log"
        if log_p.exists():
            tail = log_p.read_text(encoding="utf-8", errors="ignore").splitlines()[-25:]
            print("  --- ERROR LOG TAIL ---\n  " + "\n  ".join(tail), flush=True)
    except Exception as exc:
        print(f"  [LOG FETCH ERR] {exc}", flush=True)


def status_plan1(symbols_filter: str = "", wave: str = "wave1") -> Dict[str, str]:
    wave_l = str(wave).strip().lower()
    items = _load_manifest(symbols_filter, wave=wave_l)
    states: Dict[str, str] = {}

    def _one(it: Dict[str, Any]) -> Tuple[int, List[str], str, str]:
        iid = int(it["iid"])
        slug = str(it["slug"])
        res = run_kaggle_cli(iid, ["kernels", "status", slug], check=False, capture_output=True)
        msg = (res.stdout or res.stderr or "").strip()
        return iid, list(it["symbols"]), slug, msg

    with ThreadPoolExecutor(max_workers=7) as pool:
        for iid, syms, slug, msg in pool.map(_one, items):
            label = ",".join(syms)
            states[label] = msg
            print(f"[STATUS {wave_l.upper()} K{iid} CPU {label:<13}] {msg}", flush=True)
            if "ERROR" in msg.upper():
                _print_error_tail(iid, slug)
    return states


def harvest_plan1(symbols_filter: str = "", wave: str = "wave1") -> Dict[str, Any]:
    """
    Downloads outputs from Plan 1 kernels and saves reports & certified `.py` strategies
    under `v5.0/four_frontiers/plan1_multipair/` (or `.../wave2/` for `--wave wave2`)
    without touching `v5.0/FLEET_MANIFEST.json`.
    """
    wave_l = str(wave).strip().lower()
    items = _load_manifest(symbols_filter, wave=wave_l)
    dl_sub = "harvest_w2" if wave_l == "wave2" else "harvest"
    dl_root = ROOT_DIR / "scratch" / "plan1_multipair" / dl_sub
    dl_root.mkdir(parents=True, exist_ok=True)

    out_base = ROOT_DIR / "v5.0" / "four_frontiers" / "plan1_multipair"
    if wave_l == "wave2":
        out_base = out_base / "wave2"
    rep_dir = out_base / "reports"
    strat_root = out_base / "strategies"
    rep_dir.mkdir(parents=True, exist_ok=True)
    strat_root.mkdir(parents=True, exist_ok=True)

    def _fetch(it: Dict[str, Any]) -> Tuple[Dict[str, Any], Path, int, str]:
        iid = int(it["iid"])
        slug = str(it["slug"])
        tag = "_".join(s.lower() for s in it["symbols"])
        fdir = dl_root / f"k{iid}_{tag}"
        fdir.mkdir(parents=True, exist_ok=True)
        res = run_kaggle_cli(iid, ["kernels", "output", slug, "-p", str(fdir)], check=False, capture_output=True)
        return it, fdir, res.returncode, (res.stdout or res.stderr or "").strip()

    with ThreadPoolExecutor(max_workers=7) as pool:
        fetched = list(pool.map(_fetch, items))

    summary_rows: List[Dict[str, Any]] = []
    certified_strategies: List[Dict[str, Any]] = []
    rep_suffix = "_plan1_w2_rv_report.json" if wave_l == "wave2" else "_plan1_rv_report.json"
    rel_base = "v5.0/four_frontiers/plan1_multipair/wave2/strategies" if wave_l == "wave2" else "v5.0/four_frontiers/plan1_multipair/strategies"

    for it, fdir, rc, msg in fetched:
        for sym in it["symbols"]:
            s_up = sym.upper()
            src_rep = fdir / f"{s_up.lower()}{rep_suffix}"
            if not src_rep.exists():
                print(f"[HARVEST MISS {wave_l.upper()} K{it['iid']} {s_up}] rc={rc} | {msg}", flush=True)
                continue
            rep = json.loads(src_rep.read_text(encoding="utf-8"))
            dst_rep = rep_dir / f"{s_up}{rep_suffix}"
            dst_rep.write_text(json.dumps(rep, indent=2), encoding="utf-8")

            sym_strat_dir = strat_root / s_up
            sym_strat_dir.mkdir(parents=True, exist_ok=True)
            cert_cnt = 0
            for f in rep.get("finalists", []):
                if f.get("holdout_tier") in CERTIFIED_TIERS and f.get("code_str"):
                    cid = str(f["candidate_id"])
                    py_p = sym_strat_dir / f"{cid}.py"
                    py_p.write_text(f["code_str"], encoding="utf-8")
                    cert_cnt += 1
                    certified_strategies.append({
                        "strategy_id": cid,
                        "symbol": s_up,
                        "family": f["family"],
                        "family_name": f["family_name"],
                        "tf": f["tf"],
                        "tier": f["holdout_tier"],
                        "file": f"{rel_base}/{s_up}/{cid}.py",
                        "holdout_viability": f["holdout_viability"],
                        "holdout_15_19": f["holdout_15_19"],
                        "holdout_21_26": f["holdout_21_26"],
                    })

            summary_rows.append({
                "symbol": s_up,
                "tested_configs": rep.get("tested_configs", 0),
                "disc_survivors": rep.get("disc_survivors_count", 0),
                "holdout_finalists": rep.get("holdout_finalists_count", 0),
                "certified": cert_cnt,
                "elapsed_s": rep.get("elapsed_s", 0.0),
            })

    summary = {
        "frontier": "plan1_multipair_rv_w2" if wave_l == "wave2" else "plan1_multipair_rv",
        "wave": wave_l,
        "symbols": summary_rows,
        "total_certified": len(certified_strategies),
        "certified_strategies": certified_strategies,
    }
    sum_name = "PLAN1_W2_SUMMARY.json" if wave_l == "wave2" else "PLAN1_SUMMARY.json"
    (out_base / sum_name).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n=== PLAN 1 {wave_l.upper()} HARVEST SUMMARY: certified={len(certified_strategies)} across {len(summary_rows)} symbols ===", flush=True)
    for r in summary_rows:
        print(
            f"  {r['symbol']}: tested={r['tested_configs']} disc_surv={r['disc_survivors']} "
            f"finalists={r['holdout_finalists']} cert={r['certified']} ({r['elapsed_s']}s)",
            flush=True,
        )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Dispatch & harvest Plan 1 Multi-Pair RV kernels across K2..K5.")
    parser.add_argument("--wave", default="wave1", choices=("wave1", "wave2"), help="wave1=5 kernels (10 pairs), wave2=7 kernels (all 14 pairs)")
    parser.add_argument("--dry-run", action="store_true", help="Stage kernel scripts/metadata and validate AST + metadata without pushing.")
    parser.add_argument("--push", action="store_true", help="Push Plan 1 CPU kernels.")
    parser.add_argument("--sync", action="store_true", help="Sync code before pushing.")
    parser.add_argument("--status", action="store_true", help="Check status of Plan 1 kernels.")
    parser.add_argument("--harvest", action="store_true", help="Harvest Plan 1 reports & certified strategies into v5.0/four_frontiers/plan1_multipair/.")
    parser.add_argument("--symbols", default="", help="Optional comma-separated symbol filter.")
    parser.add_argument("--timeframes", default="", help="Optional TF override (default 60,120,240 for wave1; 60,120,180,240 for wave2).")
    parser.add_argument("--target-risk-usd", type=float, default=78.0)
    args = parser.parse_args()

    if args.dry_run:
        dry_run_plan1(symbols_filter=args.symbols, timeframes=args.timeframes, target_risk_usd=float(args.target_risk_usd), wave=args.wave)
        return
    if args.push:
        push_plan1(symbols_filter=args.symbols, timeframes=args.timeframes, target_risk_usd=float(args.target_risk_usd), do_sync=bool(args.sync), wave=args.wave)
    if args.status:
        status_plan1(symbols_filter=args.symbols, wave=args.wave)
    if args.harvest:
        harvest_plan1(symbols_filter=args.symbols, wave=args.wave)
    if not (args.dry_run or args.push or args.status or args.harvest):
        status_plan1(symbols_filter=args.symbols, wave=args.wave)


if __name__ == "__main__":
    main()
