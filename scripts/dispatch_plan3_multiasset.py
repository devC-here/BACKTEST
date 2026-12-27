#!/usr/bin/env python3
"""
Plan 3 Multi-Asset Kaggle Dispatcher & Harvester (`scripts/dispatch_plan3_multiasset.py`)
==========================================================================================
Dispatches non-FX multi-asset mining + blind raw-tick Holdout kernels across K1..K5:

Wave 1 (`--wave wave1`, default, timeframes `60,120,240`):
  - K1 CPU : XAUUSD (`histdata-forex-xauusd` + `comprehensive-xauusd-historical-price-data`)
  - K2 GPU : XAGUSD (`histdata-forex-xagusd`)
  - K3 GPU : WTIUSD (`histdata-commodities-wtiusd`)
  - K4 GPU : BCOUSD (`histdata-commodities-bcousd`)
  - K5 GPU : SPXUSD (`histdata-indices-spxusd`)
  - K5 CPU : UKXGBP (`histdata-indices-ukxgbp`)

Wave 2 (`--wave wave2`, timeframes `60,120,180,240`):
  - K1 CPU : UDXUSD (`histdata-indices-udxusd`)
  - K2 GPU : GRXEUR (`histdata-indices-grxeur`)
  - K3 GPU : JPXJPY (`histdata-indices-jpxjpy`)
  - K4 GPU : FRXEUR (`histdata-indices-frxeur`)
  - K4 CPU : ETXEUR (`histdata-indices-etxeur`)
  - K5 GPU : HKXHKD (`histdata-indices-hkxhkd`)

STRICT GUARDRAILS:
  - Excludes `USDJPY`, `USATECHIDXUSD`, `NSXUSD`.
  - Attaches ONLY `trd-10yr-code-sync` + the asset's specific Kaggle dataset(s).
  - Always `is_private: true`, `enable_internet: false`, `enable_tpu: false`.
  - Harvests Wave 1 into `v5.0/four_frontiers/plan3_multiasset/` (`PLAN3_SUMMARY.json`)
    and Wave 2 into `v5.0/four_frontiers/plan3_multiasset/wave2/` (`PLAN3_W2_SUMMARY.json`)
    without overwriting Wave 1 reports or touching `v5.0/FLEET_MANIFEST.json`.

Usage:
  .venv\\Scripts\\python.exe -u scripts/dispatch_plan3_multiasset.py --dry-run
  .venv\\Scripts\\python.exe -u scripts/dispatch_plan3_multiasset.py --wave wave2 --dry-run
  .venv\\Scripts\\python.exe -u scripts/dispatch_plan3_multiasset.py --wave wave2 --assets GRXEUR --cpu-only --dry-run
  .venv\\Scripts\\python.exe -u scripts/dispatch_plan3_multiasset.py --wave wave2 --push
  .venv\\Scripts\\python.exe -u scripts/dispatch_plan3_multiasset.py --wave wave2 --status
  .venv\\Scripts\\python.exe -u scripts/dispatch_plan3_multiasset.py --wave wave2 --harvest
"""
from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import ast
from concurrent.futures import ThreadPoolExecutor
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ta_edge_sop.four_frontiers.plan3_multiasset_miner import (  # noqa: E402
    ASSET_SPECS,
    EXCLUDED_ASSETS,
    PLAN3_ASSETS,
    PLAN3_WAVE1_ASSETS,
    PLAN3_WAVE2_ASSETS,
    get_asset_spec,
)
from ta_edge_sop.kaggle_accounts import (  # noqa: E402
    CODE_SYNC_SLUG,
    get_instance_info,
    run_kaggle_cli,
)
from ta_edge_sop.lib.kaggle_wave import sync_all_accounts  # noqa: E402

WAVE1_ACCOUNT_MAP: List[Tuple[int, str, str]] = [
    (1, "XAUUSD", "cpu"),
    (2, "XAGUSD", "gpu"),
    (3, "WTIUSD", "gpu"),
    (4, "BCOUSD", "gpu"),
    (5, "SPXUSD", "gpu"),
    (5, "UKXGBP", "cpu"),
]

WAVE2_ACCOUNT_MAP: List[Tuple[int, str, str]] = [
    (1, "UDXUSD", "cpu"),
    (2, "GRXEUR", "gpu"),
    (3, "JPXJPY", "gpu"),
    (4, "FRXEUR", "gpu"),
    (4, "ETXEUR", "cpu"),
    (5, "HKXHKD", "gpu"),
]

ASSET_ACCOUNT_MAP: List[Tuple[int, str, str]] = WAVE1_ACCOUNT_MAP + WAVE2_ACCOUNT_MAP

HARVEST_ROOT = ROOT_DIR / "v5.0" / "four_frontiers" / "plan3_multiasset"
KERNEL_WORK_ROOT = ROOT_DIR / "scratch" / "plan3_kernels"
KERNEL_W2_WORK_ROOT = ROOT_DIR / "scratch" / "plan3_kernels_w2"
MANIFEST_PATH = KERNEL_WORK_ROOT / "dispatch_plan3.json"
MANIFEST_W2_PATH = KERNEL_W2_WORK_ROOT / "dispatch_plan3_w2.json"

KERNEL_TEMPLATE = '''#!/usr/bin/env python3
"""Plan 3 Multi-Asset Miner Kernel: __SYMBOL__ (K__IID__ __ACCEL__)"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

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
            if p.is_dir():
                code_src = p.parent
                break
    if code_src is None:
        raise FileNotFoundError("Could not locate trd-10yr-code-sync under /kaggle/input")

    work_repo = Path("/tmp/repo")
    if work_repo.exists():
        shutil.rmtree(work_repo, ignore_errors=True)
    shutil.copytree(code_src, work_repo)

    os.chdir(work_repo)
    sys.path.insert(0, str(work_repo))
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["OMP_NUM_THREADS"] = "1"

    cmd = [
        sys.executable, "-u", "-m", "ta_edge_sop.four_frontiers.plan3_multiasset_miner",
        "--wave", "__WAVE__",
        "--assets", "__SYMBOL__",
        "--input-root", "/kaggle/input",
        "--work-dir", "/tmp/multiasset_ticks",
        "--out-dir", "/kaggle/working",
        "--timeframes", "__TIMEFRAMES__",
        "--workers", "2",
    ]
    subprocess.run(cmd, check=True, env=env)


if __name__ == "__main__":
    main()
'''


def _wave_cfg(wave: str) -> Dict[str, Any]:
    w = str(wave).strip().lower()
    if w == "wave2":
        return {
            "wave": "wave2",
            "assets": list(PLAN3_WAVE2_ASSETS),
            "account_map": WAVE2_ACCOUNT_MAP,
            "default_tfs": "60,120,180,240",
            "work_root": KERNEL_W2_WORK_ROOT,
            "manifest_path": MANIFEST_W2_PATH,
            "harvest_dir": HARVEST_ROOT / "wave2",
            "summary_path": HARVEST_ROOT / "PLAN3_W2_SUMMARY.json",
            "report_suffix": "_plan3_w2_multiasset_report.json",
        }
    return {
        "wave": "wave1",
        "assets": list(PLAN3_WAVE1_ASSETS),
        "account_map": WAVE1_ACCOUNT_MAP,
        "default_tfs": "60,120,240",
        "work_root": KERNEL_WORK_ROOT,
        "manifest_path": MANIFEST_PATH,
        "harvest_dir": HARVEST_ROOT,
        "summary_path": HARVEST_ROOT / "PLAN3_SUMMARY.json",
        "report_suffix": "_plan3_multiasset_report.json",
    }


def _parse_assets(assets_arg: str, wave: str = "wave1") -> List[str]:
    cfg = _wave_cfg(wave)
    if not assets_arg.strip():
        return list(cfg["assets"])
    out: List[str] = []
    seen = set()
    valid_wave_syms = {sym for _, sym, _ in cfg["account_map"]}
    for tok in assets_arg.split(","):
        sym = tok.strip().upper()
        if not sym:
            continue
        get_asset_spec(sym)  # validates against EXCLUDED_ASSETS and ASSET_SPECS
        if sym not in valid_wave_syms:
            raise ValueError(f"Asset {sym} is not assigned to wave={cfg['wave']} (allowed: {sorted(valid_wave_syms)}).")
        if sym not in seen:
            seen.add(sym)
            out.append(sym)
    return out


def _filter_account_map(assets: List[str], wave: str = "wave1", cpu_only: bool = False) -> List[Tuple[int, str, str]]:
    cfg = _wave_cfg(wave)
    want = set(assets)
    out: List[Tuple[int, str, str]] = []
    for iid, sym, accel in cfg["account_map"]:
        if sym in want:
            out.append((iid, sym, "cpu" if cpu_only else accel))
    return out


def _kernel_slug(user: str, sym: str, wave: str = "wave1") -> str:
    if str(wave).strip().lower() == "wave2":
        return f"{user}/trd-p3-w2-{sym.lower()}"
    return f"{user}/trd-p3-multiasset-{sym.lower()}"


def _kernel_title(sym: str, wave: str = "wave1") -> str:
    if str(wave).strip().lower() == "wave2":
        return f"TRD P3 W2 {sym.upper()}"
    return f"TRD P3 MultiAsset {sym.upper()}"


def build_kernel_bundle(
    iid: int,
    sym: str,
    accel: str,
    timeframes: str = "60,120,240",
    work_root: Optional[Path] = None,
    wave: str = "wave1",
) -> Dict[str, Any]:
    cfg = _wave_cfg(wave)
    wroot = work_root if work_root is not None else cfg["work_root"]
    spec = get_asset_spec(sym)
    info = get_instance_info(iid)
    user = str(info["username"])
    slug = _kernel_slug(user, sym, wave=cfg["wave"])
    title = _kernel_title(sym, wave=cfg["wave"])
    py_name = f"plan3_w2_{sym.lower()}.py" if cfg["wave"] == "wave2" else f"plan3_{sym.lower()}.py"

    kdir = wroot / f"k_{sym.lower()}_k{iid}_{accel}"
    kdir.mkdir(parents=True, exist_ok=True)

    code = (
        KERNEL_TEMPLATE
        .replace("__WAVE__", cfg["wave"])
        .replace("__SYMBOL__", sym)
        .replace("__IID__", str(iid))
        .replace("__ACCEL__", accel.upper())
        .replace("__TIMEFRAMES__", timeframes)
    )
    ast.parse(code)
    (kdir / py_name).write_text(code, encoding="utf-8")

    dataset_sources = list(spec["datasets"]) + [f"{user}/{CODE_SYNC_SLUG}"]
    for ds in dataset_sources:
        low_ds = ds.lower()
        if any(ex.lower() in low_ds for ex in EXCLUDED_ASSETS):
            raise AssertionError(f"Excluded asset reference in dataset_sources: {ds}")

    meta: Dict[str, Any] = {
        "id": slug,
        "title": title,
        "code_file": py_name,
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": accel == "gpu",
        "enable_tpu": False,
        "enable_internet": False,
        "dataset_sources": dataset_sources,
        "competition_sources": [],
        "kernel_sources": [],
    }
    if accel == "gpu":
        meta["machine_shape"] = "NvidiaTeslaT4"

    (kdir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return {
        "iid": int(iid),
        "username": user,
        "symbol": sym,
        "accel": accel,
        "slug": slug,
        "kdir": str(kdir),
        "py_file": str(kdir / py_name),
        "meta": meta,
    }


def validate_kernel_bundle(bundle: Dict[str, Any]) -> None:
    meta = bundle["meta"]
    code = Path(bundle["py_file"]).read_text(encoding="utf-8")
    ast.parse(code)

    assert meta["is_private"] is True, "is_private must be True"
    assert meta["enable_internet"] is False, "enable_internet must be False"
    assert meta["enable_tpu"] is False, "enable_tpu must be False"
    if bundle["accel"] == "gpu":
        assert meta["enable_gpu"] is True
        assert meta.get("machine_shape") == "NvidiaTeslaT4"
    else:
        assert meta["enable_gpu"] is False

    expected_slug = meta["id"].split("/", 1)[1]
    expected_from_title = "-".join(meta["title"].lower().split())
    assert expected_slug == expected_from_title, f"Title/slug mismatch: {expected_slug} vs {expected_from_title}"

    sym = bundle["symbol"]
    expected_ds = list(ASSET_SPECS[sym]["datasets"]) + [f"{bundle['username']}/{CODE_SYNC_SLUG}"]
    assert meta["dataset_sources"] == expected_ds, f"Unexpected dataset_sources: {meta['dataset_sources']}"
    assert all(ex.lower() not in json.dumps(meta).lower() for ex in EXCLUDED_ASSETS)


def _save_manifest(entries: List[Dict[str, Any]], partial: bool, wave: str = "wave1") -> Path:
    cfg = _wave_cfg(wave)
    wroot: Path = cfg["work_root"]
    mf_path: Path = cfg["manifest_path"]
    wroot.mkdir(parents=True, exist_ok=True)
    order = {sym: idx for idx, (_, sym, _) in enumerate(cfg["account_map"])}
    if partial and mf_path.exists():
        try:
            existing = json.loads(mf_path.read_text(encoding="utf-8"))
        except Exception:
            existing = []
        by_sym = {str(e["symbol"]).upper(): e for e in existing if isinstance(e, dict) and e.get("symbol")}
        for e in entries:
            by_sym[str(e["symbol"]).upper()] = e
        merged = sorted(by_sym.values(), key=lambda r: order.get(str(r.get("symbol", "")).upper(), 999))
    else:
        merged = sorted(entries, key=lambda r: order.get(str(r.get("symbol", "")).upper(), 999))
    mf_path.write_text(json.dumps(merged, indent=2), encoding="utf-8")
    return mf_path


def _load_manifest(assets: List[str], wave: str = "wave1") -> List[Dict[str, Any]]:
    cfg = _wave_cfg(wave)
    mf_path: Path = cfg["manifest_path"]
    want = set(assets)
    if mf_path.exists():
        items = json.loads(mf_path.read_text(encoding="utf-8"))
        return [it for it in items if str(it.get("symbol", "")).upper() in want]
    out: List[Dict[str, Any]] = []
    for iid, sym, accel in cfg["account_map"]:
        if sym in want:
            user = str(get_instance_info(iid)["username"])
            out.append({"iid": iid, "symbol": sym, "accel": accel, "slug": _kernel_slug(user, sym, wave=cfg["wave"])})
    return out


def dry_run_plan3(assets: List[str], cpu_only: bool, timeframes: str, wave: str = "wave1") -> List[Dict[str, Any]]:
    targets = _filter_account_map(assets, wave=wave, cpu_only=cpu_only)
    bundles: List[Dict[str, Any]] = []
    for iid, sym, accel in targets:
        b = build_kernel_bundle(iid, sym, accel, timeframes=timeframes, wave=wave)
        validate_kernel_bundle(b)
        bundles.append(b)
        print(
            f"[DRY-RUN OK] [{wave}] K{iid} {accel.upper():<3} {sym:<6} | slug={b['slug']} | "
            f"tfs={timeframes} | datasets={b['meta']['dataset_sources']}",
            flush=True,
        )
    return bundles


def push_plan3(assets: List[str], cpu_only: bool, timeframes: str, do_sync: bool, wave: str = "wave1") -> None:
    cfg = _wave_cfg(wave)
    targets = _filter_account_map(assets, wave=wave, cpu_only=cpu_only)
    if do_sync:
        insts = sorted({iid for iid, _, _ in targets})
        rc = sync_all_accounts(insts)
        if rc != 0:
            raise RuntimeError(f"Code sync failed with exit code {rc}")

    def _push_one(item: Tuple[int, str, str]) -> Dict[str, Any]:
        iid, sym, accel = item
        b = build_kernel_bundle(iid, sym, accel, timeframes=timeframes, wave=wave)
        validate_kernel_bundle(b)
        res = run_kaggle_cli(iid, ["kernels", "push", "-p", b["kdir"]], check=False, capture_output=True)
        out = ((res.stdout or "") + "\n" + (res.stderr or "")).strip()
        ok = (res.returncode == 0) and ("kernel push error" not in out.lower()) and ("error:" not in out.lower())
        used_iid, used_accel, used_slug = iid, accel, b["slug"]
        print(f"[PUSH {wave} K{iid} {accel.upper():<3} {sym}] ok={ok} | {out}", flush=True)

        if not ok and accel == "gpu":
            print(f"  [FALLBACK CPU] Retrying {sym} on K{iid} CPU...", flush=True)
            b_cpu = build_kernel_bundle(iid, sym, "cpu", timeframes=timeframes, wave=wave)
            validate_kernel_bundle(b_cpu)
            res2 = run_kaggle_cli(iid, ["kernels", "push", "-p", b_cpu["kdir"]], check=False, capture_output=True)
            out2 = ((res2.stdout or "") + "\n" + (res2.stderr or "")).strip()
            ok = (res2.returncode == 0) and ("kernel push error" not in out2.lower()) and ("error:" not in out2.lower())
            used_accel, used_slug, out = "cpu", b_cpu["slug"], out2
            print(f"  [FALLBACK {wave} K{iid} CPU {sym}] ok={ok} | {out}", flush=True)

        if not ok:
            raise RuntimeError(f"Push failed for {sym} (K{iid}): {out}")
        return {"iid": used_iid, "symbol": sym, "accel": used_accel, "slug": used_slug}

    dispatched: List[Dict[str, Any]] = []
    errors: List[Tuple[str, Exception]] = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        futs = [(sym, pool.submit(_push_one, item)) for item in targets for sym in (item[1],)]
        for sym, fut in futs:
            try:
                dispatched.append(fut.result())
            except Exception as exc:
                errors.append((sym, exc))

    if dispatched:
        p = _save_manifest(dispatched, partial=(len(assets) < len(cfg["assets"])), wave=wave)
        print(f"[PLAN3 {wave.upper()} DISPATCH SAVED] {len(dispatched)}/{len(targets)} -> {p}", flush=True)
    if errors:
        raise RuntimeError("; ".join(f"{s}: {e}" for s, e in errors))


def status_plan3(assets: List[str], wave: str = "wave1") -> Dict[str, str]:
    items = _load_manifest(assets, wave=wave)
    states: Dict[str, str] = {}

    def _one(it: Dict[str, Any]) -> Tuple[int, str, str, str]:
        iid, sym, accel, slug = int(it["iid"]), it["symbol"], it["accel"], it["slug"]
        res = run_kaggle_cli(iid, ["kernels", "status", slug], check=False, capture_output=True)
        return iid, sym, accel, (res.stdout or res.stderr or "").strip()

    with ThreadPoolExecutor(max_workers=6) as pool:
        for iid, sym, accel, msg in pool.map(_one, items):
            states[sym] = msg
            print(f"[STATUS {wave} K{iid} {accel.upper():<3} {sym:<6}] {msg}", flush=True)
    return states


def harvest_plan3(assets: List[str], wave: str = "wave1") -> Dict[str, Any]:
    """
    Downloads Kaggle kernel outputs and stores reports + certified `.py` strategies
    under `v5.0/four_frontiers/plan3_multiasset/` (or `wave2/` for Wave 2),
    NEVER overwriting Wave 1 reports or touching `v5.0/FLEET_MANIFEST.json`.
    """
    cfg = _wave_cfg(wave)
    items = _load_manifest(assets, wave=wave)
    dl_root = cfg["work_root"] / "harvest"
    harvest_dir: Path = cfg["harvest_dir"]
    summary_path: Path = cfg["summary_path"]
    rep_suffix: str = cfg["report_suffix"]
    dl_root.mkdir(parents=True, exist_ok=True)
    HARVEST_ROOT.mkdir(parents=True, exist_ok=True)
    harvest_dir.mkdir(parents=True, exist_ok=True)

    def _fetch(it: Dict[str, Any]) -> Tuple[Dict[str, Any], Path, int, str]:
        iid, sym, slug = int(it["iid"]), it["symbol"], it["slug"]
        fdir = dl_root / sym
        fdir.mkdir(parents=True, exist_ok=True)
        res = run_kaggle_cli(iid, ["kernels", "output", slug, "-p", str(fdir)], check=False, capture_output=True)
        return it, fdir, res.returncode, (res.stdout or res.stderr or "").strip()

    with ThreadPoolExecutor(max_workers=6) as pool:
        fetched = list(pool.map(_fetch, items))

    summary_rows: List[Dict[str, Any]] = []
    for it, fdir, rc, msg in fetched:
        sym = str(it["symbol"]).upper()
        rep_p = fdir / f"{sym.lower()}{rep_suffix}"
        if not rep_p.exists():
            print(f"[HARVEST MISS {wave} {sym}] rc={rc} | {msg}", flush=True)
            continue

        rep = json.loads(rep_p.read_text(encoding="utf-8"))
        out_sym_dir = harvest_dir / "strategies" / sym
        out_sym_dir.mkdir(parents=True, exist_ok=True)
        out_rep_p = harvest_dir / f"{sym.lower()}{rep_suffix}"
        out_rep_p.write_text(json.dumps(rep, indent=2), encoding="utf-8")

        cert_saved = 0
        for f in rep.get("finalists", []):
            code_str = f.get("code_str")
            if code_str and f.get("holdout_tier") in ("STRICT_DEPLOYABLE", "HIGH_FREQ_EXCEPTION", "PORTFOLIO_COMPONENT"):
                cid = str(f["candidate_id"])
                (out_sym_dir / f"{cid}.py").write_text(code_str, encoding="utf-8")
                cert_saved += 1

        summary_rows.append({
            "symbol": sym,
            "wave": cfg["wave"],
            "asset_class": rep.get("asset_class"),
            "tested_configs": rep.get("tested_configs", 0),
            "disc_survivors": rep.get("disc_survivors_count", 0),
            "holdout_finalists": rep.get("holdout_finalists_count", 0),
            "certified_count": rep.get("certified_count", 0),
            "strategies_saved": cert_saved,
            "modern_2023_2025_oos": rep.get("modern_2023_2025_oos", {}),
            "elapsed_s": rep.get("elapsed_s", 0.0),
        })
        print(
            f"[HARVEST OK {wave} {sym:<6}] certified={rep.get('certified_count', 0)}/{rep.get('holdout_finalists_count', 0)} | "
            f"saved={cert_saved} -> {out_rep_p}",
            flush=True,
        )

    summary = {
        "plan": "PLAN3_MULTIASSET",
        "wave": cfg["wave"],
        "assets": summary_rows,
        "total_certified": sum(int(r["certified_count"]) for r in summary_rows),
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[PLAN3 {wave.upper()} HARVEST DONE] total_certified={summary['total_certified']} -> {summary_path}", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Dispatch & harvest Plan 3 non-FX multi-asset kernels on K1..K5.")
    parser.add_argument("--wave", choices=["wave1", "wave2"], default="wave1", help="Wave preset: wave1 (original 6) or wave2 (new 6 macro assets).")
    parser.add_argument("--assets", default="", help="Comma-separated assets (defaults to wave preset).")
    parser.add_argument("--timeframes", default="", help="Comma-separated timeframes (defaults to 60,120,240 for wave1; 60,120,180,240 for wave2).")
    parser.add_argument("--cpu-only", action="store_true", help="Force CPU execution instead of GPU.")
    parser.add_argument("--sync", action="store_true", help="Sync local repo to Kaggle code-sync before push.")
    parser.add_argument("--dry-run", action="store_true", help="Build & validate kernel scripts/metadata without pushing.")
    parser.add_argument("--push", action="store_true")
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--harvest", action="store_true")
    args = parser.parse_args()

    cfg = _wave_cfg(args.wave)
    assets = _parse_assets(args.assets, wave=cfg["wave"])
    tfs = args.timeframes.strip() if args.timeframes.strip() else cfg["default_tfs"]

    if args.dry_run:
        dry_run_plan3(assets, cpu_only=bool(args.cpu_only), timeframes=tfs, wave=cfg["wave"])
        return
    if args.push:
        push_plan3(assets, cpu_only=bool(args.cpu_only), timeframes=tfs, do_sync=bool(args.sync), wave=cfg["wave"])
    if args.status:
        status_plan3(assets, wave=cfg["wave"])
    if args.harvest:
        harvest_plan3(assets, wave=cfg["wave"])
    if not (args.dry_run or args.push or args.status or args.harvest):
        status_plan3(assets, wave=cfg["wave"])


if __name__ == "__main__":
    main()
