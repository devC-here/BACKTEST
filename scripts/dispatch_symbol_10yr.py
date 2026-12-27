#!/usr/bin/env python3
"""
Symbol-by-Symbol 20-Kernel Tri-Accelerator Dispatcher & Harvester
(`scripts/dispatch_symbol_10yr.py`)
=================================================================
Dispatches all 20 intraday workloads (12 CPU + 4 GPU + 4 TPU) for 1 symbol across K1-K4:
  - K1 (1 CPU + 1 GPU + 1 TPU): F01, G01, T01
  - K2 (4 CPU + 1 GPU + 1 TPU): F02, F03, F04, F05, G02, T02
  - K3 (4 CPU + 1 GPU + 1 TPU): F06, F07, F08, F09, G03, T03
  - K4 (3 CPU + 1 GPU + 1 TPU): F10, F11, F12, G04, T04

Usage:
  .venv\\Scripts\\python.exe -u scripts/dispatch_symbol_10yr.py --quotas
  .venv\\Scripts\\python.exe -u scripts/dispatch_symbol_10yr.py --symbol EURUSD --push
  .venv\\Scripts\\python.exe -u scripts/dispatch_symbol_10yr.py --symbol EURUSD --status
  .venv\\Scripts\\python.exe -u scripts/dispatch_symbol_10yr.py --symbol EURUSD --harvest
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ta_edge_sop.kaggle_accounts import (  # noqa: E402
    get_10yr_datasets,
    get_instance_info,
    load_instances,
    run_kaggle_cli,
)

BATCH1_FAMILY_MAP: List[Tuple[int, str, str]] = [
    (1, "G01", "cpu"), (1, "F01", "cpu"), (1, "T01", "tpu"),
    (2, "F02", "cpu"), (2, "F03", "cpu"), (2, "T02", "tpu"),
    (3, "F04", "cpu"), (3, "F05", "cpu"), (3, "T03", "tpu"),
    (4, "F06", "cpu"), (4, "F07", "cpu"), (4, "T04", "tpu"),
    (5, "F08", "cpu"), (5, "F09", "cpu"), (5, "F10", "cpu"),
]

BATCH2_FAMILY_MAP: List[Tuple[int, str, str]] = [
    (1, "F11", "cpu"),
    (2, "G02", "cpu"),
    (3, "G03", "cpu"),
    (4, "G04", "cpu"),
    (5, "F12", "cpu"),
]

OPPORTUNISTIC_GPU_MAP: List[Tuple[int, str]] = [
    (2, "G02"), (3, "G03"), (4, "G04"),
]

ACCOUNT_FAMILY_MAP: List[Tuple[int, str, str]] = BATCH1_FAMILY_MAP + BATCH2_FAMILY_MAP

KERNEL_TEMPLATE = '''#!/usr/bin/env python3
"""TRD 10YR Symbol Miner: __SYMBOL__ __FAMILY__ (K__IID__ __ACCEL__)"""
import os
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
    for ds_dir in list(k_in.iterdir()) + list((k_in / "datasets" / "devchaudharyyy2").glob("*") if (k_in / "datasets" / "devchaudharyyy2").exists() else []):
        if "trd-10yr-ticks-shard" not in ds_dir.name:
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
    cmd = [
        sys.executable, "-u", "-m", "ta_edge_sop.symbol_miner_10yr",
        "--symbol", "__SYMBOL__",
        "--family", "__FAMILY__",
        "--timeframes", "15,30,45,60,120,180,240",
        "--max-holdout-finalists", "5",
        "--workers", "16",
        "--out-dir", "/kaggle/working",
    ]
    subprocess.run(cmd, check=True, env=env)

if __name__ == "__main__":
    main()
'''

COMPOSE_KERNEL_TEMPLATE = '''#!/usr/bin/env python3
"""TRD 10YR Composite Miner: __SYMBOL__ C01 (K__IID__)"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

COMPONENTS_JSON = __COMPONENTS_JSON_REPR__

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
    for ds_dir in list(k_in.iterdir()) + list((k_in / "datasets" / "devchaudharyyy2").glob("*") if (k_in / "datasets" / "devchaudharyyy2").exists() else []):
        if "trd-10yr-ticks-shard" not in ds_dir.name:
            continue
        for sym_dir in ds_dir.iterdir():
            if sym_dir.is_dir() and sym_dir.name.isupper() and len(sym_dir.name) == 6:
                link_p = ticks_root / sym_dir.name
                if not link_p.exists():
                    link_p.symlink_to(sym_dir, target_is_directory=True)

    comp_path = Path("/tmp/components.json")
    comp_path.write_text(COMPONENTS_JSON, encoding="utf-8")

    os.chdir(work_repo)
    sys.path.insert(0, str(work_repo))
    env = os.environ.copy()
    env["TRD_10YR_VAULT_DIR"] = str(ticks_root)
    env["PYTHONUNBUFFERED"] = "1"
    cmd = [
        sys.executable, "-u", "-m", "ta_edge_sop.symbol_miner_10yr",
        "--symbol", "__SYMBOL__",
        "--family", "C01",
        "--compose",
        "--components-file", str(comp_path),
        "--max-holdout-finalists", "6",
        "--workers", "4",
        "--out-dir", "/kaggle/working",
    ]
    subprocess.run(cmd, check=True, env=env)

if __name__ == "__main__":
    main()
'''


def _kernel_slug(user: str, sym: str, fam: str) -> str:
    return f"{user}/trd-10yr-{sym.lower()}-{fam.lower()}"


def _dispatch_manifest_path(sym: str) -> Path:
    return ROOT_DIR / "scratch" / f"active_dispatch_{sym.lower()}.json"


def _load_dispatch_list(sym: str) -> List[Dict[str, Any]]:
    p = _dispatch_manifest_path(sym)
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    out = []
    for iid, fam, accel in ACCOUNT_FAMILY_MAP:
        user = str(get_instance_info(iid)["username"])
        out.append({"iid": iid, "family": fam, "accel": accel, "slug": _kernel_slug(user, sym, fam)})
    return out


def _sym_overlap(ts_a: List[int], ts_b: List[int], tol_ms: int = 15 * 60_000) -> float:
    if not ts_a or not ts_b:
        return 0.0
    a = np.sort(np.asarray(ts_a, dtype=np.int64))
    b = np.sort(np.asarray(ts_b, dtype=np.int64))
    small, large = (a, b) if len(a) <= len(b) else (b, a)
    idx = np.searchsorted(large, small)
    matched = 0
    for i, pos in enumerate(idx):
        best_diff = tol_ms + 1
        if pos < len(large):
            best_diff = min(best_diff, abs(int(large[pos]) - int(small[i])))
        if pos > 0:
            best_diff = min(best_diff, abs(int(large[pos - 1]) - int(small[i])))
        if best_diff <= tol_ms:
            matched += 1
    return 100.0 * float(matched) / float(len(small))


def show_quotas() -> None:
    from kaggle.api.kaggle_api_extended import KaggleApi
    reg = load_instances()
    for iid_str in sorted(reg.keys(), key=lambda x: int(x)):
        iid = int(iid_str)
        info = get_instance_info(iid)
        os.environ["KAGGLE_API_TOKEN"] = str(info["token_file"])
        api = KaggleApi()
        api.authenticate()
        q = api.quota_view()
        print(f"[QUOTA K{iid}] {info['username']}: GPU={q.gpu_quota} | TPU={q.tpu_quota} | refresh={q.quota_refresh_time}", flush=True)


def _try_push(iid: int, sym: str, fam: str, accel: str, slug_prefix: str = "") -> Tuple[bool, str, str]:
    info = get_instance_info(iid)
    user = str(info["username"])
    slug = f"{user}/trd-10yr-{sym.lower()}-{slug_prefix}{fam.lower()}"
    kdir = ROOT_DIR / "scratch" / f"k_10yr_{sym.lower()}_{slug_prefix}{fam.lower()}_k{iid}_{accel}"
    kdir.mkdir(parents=True, exist_ok=True)
    py_name = f"mine_{sym.lower()}_{fam.lower()}.py"
    (kdir / py_name).write_text(
        KERNEL_TEMPLATE.replace("__SYMBOL__", sym).replace("__FAMILY__", fam).replace("__IID__", str(iid)).replace("__ACCEL__", accel.upper()),
        encoding="utf-8",
    )
    meta = {
        "id": slug,
        "title": f"TRD 10YR {sym} {slug_prefix}{fam}".strip(),
        "code_file": py_name,
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": accel == "gpu",
        "enable_tpu": accel == "tpu",
        "enable_internet": False,
        "dataset_sources": get_10yr_datasets(iid, include_code_sync=True, include_disc_m15=True, symbols=[sym]),
        "competition_sources": [],
        "kernel_sources": [],
    }
    if accel == "gpu":
        meta["machine_shape"] = "NvidiaTeslaT4"
    elif accel == "tpu":
        meta["machine_shape"] = "TpuV5E8"
    (kdir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    res = run_kaggle_cli(iid, ["kernels", "push", "-p", str(kdir)], check=False, capture_output=True)
    out = (res.stdout or res.stderr or "").strip()
    ok = (res.returncode == 0) and ("kernel push error" not in out.lower()) and ("error:" not in out.lower())
    return ok, slug, out


def push_symbol(sym: str, batch: int = 0) -> None:
    sym = sym.upper()
    if batch == 1:
        targets = BATCH1_FAMILY_MAP
        dispatched: List[Dict[str, Any]] = []
    elif batch == 2:
        targets = BATCH2_FAMILY_MAP
        p_exist = _dispatch_manifest_path(sym)
        dispatched = json.loads(p_exist.read_text(encoding="utf-8")) if p_exist.exists() else []
        dispatched = [d for d in dispatched if d.get("family") not in {f for _, f, _ in targets}]
    else:
        targets = ACCOUNT_FAMILY_MAP
        dispatched = []

    for iid, fam, accel in targets:
        ok, slug, out = _try_push(iid, sym, fam, accel)
        used_iid, used_accel = iid, accel
        print(f"[PUSH K{iid} {accel.upper():<3} {sym} {fam}] ok={ok} | {out}", flush=True)

        if not ok:
            for fb_iid in (5, 4, 3, 2, 1):
                if fb_iid == iid:
                    continue
                print(f"  [FALLBACK] Retrying {sym} {fam} on K{fb_iid} CPU...", flush=True)
                ok, slug, out = _try_push(fb_iid, sym, fam, "cpu")
                used_iid, used_accel = fb_iid, "cpu"
                print(f"  [FALLBACK CPU K{fb_iid} {sym} {fam}] ok={ok} | {out}", flush=True)
                if ok:
                    break

        if not ok:
            raise RuntimeError(f"Push failed for {sym} {fam}: {out}")
        dispatched.append({"iid": used_iid, "family": fam, "accel": used_accel, "slug": slug})

    if batch in (0, 1):
        for g_iid, g_fam in OPPORTUNISTIC_GPU_MAP:
            g_ok, g_slug, g_out = _try_push(g_iid, sym, g_fam, "gpu", slug_prefix="gpu-")
            print(f"[OPP GPU K{g_iid} {sym} {g_fam}] ok={g_ok} | {g_out}", flush=True)

    p = _dispatch_manifest_path(sym)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(dispatched, indent=2), encoding="utf-8")
    print(f"[DISPATCH SAVED] batch={batch} total={len(dispatched)} kernels -> {p}", flush=True)


def _print_error_log(iid: int, slug: str) -> None:
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
        os.environ["KAGGLE_API_TOKEN"] = str(get_instance_info(iid)["token_file"])
        api = KaggleApi()
        api.authenticate()
        kname = slug.split("/", 1)[1]
        out_dir = ROOT_DIR / "scratch" / "logs" / f"err_{kname}"
        api.kernels_output(slug, path=str(out_dir), quiet=True)
        log_p = out_dir / f"{kname}.log"
        if log_p.exists():
            lines = log_p.read_text(encoding="utf-8", errors="ignore").splitlines()[-25:]
            print("  --- ERROR LOG TAIL ---\n  " + "\n  ".join(lines), flush=True)
    except Exception as exc:
        print(f"  [LOG FETCH ERR] {exc}", flush=True)


def status_symbol(sym: str) -> Dict[str, str]:
    sym = sym.upper()
    items = _load_dispatch_list(sym)
    states: Dict[str, str] = {}

    def _one(item: Dict[str, Any]) -> Tuple[int, str, str, str, str]:
        iid, fam, accel, slug = int(item["iid"]), item["family"], item["accel"], item["slug"]
        res = run_kaggle_cli(iid, ["kernels", "status", slug], check=False, capture_output=True)
        msg = (res.stdout or res.stderr or "").strip()
        return iid, fam, accel, slug, msg

    with ThreadPoolExecutor(max_workers=8) as pool:
        for iid, fam, accel, slug, msg in pool.map(_one, items):
            states[fam] = msg
            print(f"[STATUS K{iid} {accel.upper():<3} {sym} {fam}] {msg}", flush=True)
            if "ERROR" in msg.upper():
                _print_error_log(iid, slug)
    return states


def harvest_symbol(sym: str) -> None:
    sym = sym.upper()
    items = _load_dispatch_list(sym)
    dl_root = ROOT_DIR / "scratch" / f"harvest_{sym.lower()}"
    dl_root.mkdir(parents=True, exist_ok=True)

    all_winners: List[Dict[str, Any]] = []
    family_stats: List[Dict[str, Any]] = []
    family_diags: List[Dict[str, Any]] = []

    def _fetch(item: Dict[str, Any]) -> Tuple[Dict[str, Any], Path, int, str]:
        iid, fam, slug = int(item["iid"]), item["family"], item["slug"]
        fdir = dl_root / fam
        fdir.mkdir(parents=True, exist_ok=True)
        res = run_kaggle_cli(iid, ["kernels", "output", slug, "-p", str(fdir)], check=False, capture_output=True)
        return item, fdir, res.returncode, (res.stdout or res.stderr or "").strip()

    with ThreadPoolExecutor(max_workers=8) as pool:
        fetched = list(pool.map(_fetch, items))

    for item, fdir, rc, msg in fetched:
        iid, fam, accel = int(item["iid"]), item["family"], item["accel"]
        rep_p = fdir / f"{sym.lower()}_{fam.lower()}_report.json"
        if not rep_p.exists():
            print(f"[HARVEST MISS K{iid} {accel.upper():<3} {sym} {fam}] rc={rc} | {msg}", flush=True)
            continue
        rep = json.loads(rep_p.read_text(encoding="utf-8"))
        family_stats.append({
            "family": fam,
            "family_name": rep.get("family_name"),
            "accel_type": rep.get("accel_type", accel.upper()),
            "accel_name": rep.get("accel_name", ""),
            "grid_size_per_tf": rep.get("grid_size_per_tf", 0),
            "tested_configs": rep.get("tested_configs", 0),
            "disc_survivors": rep.get("disc_survivors_count", 0),
            "holdout_finalists": rep.get("holdout_finalists_count", 0),
            "certified": rep.get("certified_count", 0),
            "elapsed_s": rep.get("elapsed_s", 0.0),
        })
        top_d = rep.get("top_disc_diagnostic", [])
        if top_d:
            d0 = dict(top_d[0])
            d0["accel_type"] = rep.get("accel_type", accel.upper())
            family_diags.append(d0)
        for f in rep.get("finalists", []):
            if f.get("holdout_tier") in ("STRICT_DEPLOYABLE", "HIGH_FREQ_EXCEPTION") and f.get("code_str"):
                all_winners.append(f)

    all_winners.sort(
        key=lambda x: (
            1 if x["holdout_tier"] == "STRICT_DEPLOYABLE" else 0,
            x["holdout_viability"]["worst_calmar"],
            x["holdout_viability"]["comb_ann_return_pct"],
        ),
        reverse=True,
    )

    kept: List[Dict[str, Any]] = []
    strat_dir = ROOT_DIR / "deployable_10yr_fleet" / "strategies" / sym
    strat_dir.mkdir(parents=True, exist_ok=True)

    for w in all_winners:
        dup = False
        for k in kept:
            ov_h15 = _sym_overlap(w.get("holdout_15_19_ts", []), k.get("holdout_15_19_ts", []))
            ov_h21 = _sym_overlap(w.get("holdout_21_26_ts", []), k.get("holdout_21_26_ts", []))
            if max(ov_h15, ov_h21) >= 35.0:
                dup = True
                break
        if dup:
            continue
        cid = w["candidate_id"]
        py_path = strat_dir / f"{cid}.py"
        py_path.write_text(w["code_str"], encoding="utf-8")
        kept.append({
            "strategy_id": cid,
            "symbol": sym,
            "family": w["family"],
            "family_name": w["family_name"],
            "tf": w["tf"],
            "tier": w["holdout_tier"],
            "file": f"deployable_10yr_fleet/strategies/{sym}/{cid}.py",
            "params": w["params"],
            "holdout_viability": w["holdout_viability"],
            "holdout_15_19": w["holdout_15_19"],
            "holdout_21_26": w["holdout_21_26"],
            "holdout_15_19_stress": w["holdout_15_19_stress"],
            "holdout_21_26_stress": w["holdout_21_26_stress"],
            "holdout_15_19_ts": w.get("holdout_15_19_ts", []),
            "holdout_21_26_ts": w.get("holdout_21_26_ts", []),
        })

    rep_dir = ROOT_DIR / "deployable_10yr_fleet" / "symbol_reports"
    rep_dir.mkdir(parents=True, exist_ok=True)
    sym_summary = {
        "symbol": sym,
        "families": family_stats,
        "family_top_diagnostics": family_diags,
        "raw_winners_count": len(all_winners),
        "dedup_certified_count": len(kept),
        "certified_strategies": [{k2: v2 for k2, v2 in k.items() if not k2.endswith("_ts")} for k in kept],
    }
    (rep_dir / f"{sym}_summary.json").write_text(json.dumps(sym_summary, indent=2), encoding="utf-8")

    mf_path = ROOT_DIR / "deployable_10yr_fleet" / "FLEET_MANIFEST.json"
    mf = json.loads(mf_path.read_text(encoding="utf-8"))
    if sym not in mf["symbols_completed"]:
        mf["symbols_completed"].append(sym)
    mf["strategies"] = [s for s in mf["strategies"] if s.get("symbol") != sym]
    mf["strategies"].extend(sym_summary["certified_strategies"])
    mf_path.write_text(json.dumps(mf, indent=2), encoding="utf-8")

    print(f"\n=== HARVEST SUMMARY: {sym} (20 WORKLOADS: CPU+GPU+TPU) ===", flush=True)
    for fs in family_stats:
        print(f"  {fs['family']} [{fs['accel_type']:<4} | {fs['accel_name']}]: tested={fs['tested_configs']} disc_surv={fs['disc_survivors']} cert={fs['certified']} ({fs['elapsed_s']}s)", flush=True)

    print(f"\nRaw winners across 20 workloads: {len(all_winners)} | Deduplicated certified: {len(kept)}", flush=True)
    for k in kept:
        v = k["holdout_viability"]
        h15 = k["holdout_15_19"]
        h21 = k["holdout_21_26"]
        print(
            f"  [{k['tier']}] {k['strategy_id']} | Comb={v['comb_ann_return_pct']:+.2f}%/yr | "
            f"WorstDD={v['worst_dd_pct']:.2f}% | Calmar={v['worst_calmar']:.2f} | "
            f"15-19={h15['ann_return_pct']:+.2f}%/yr ({h15['trades']}t, DD={h15['max_dd_pct']:.2f}%) | "
            f"21-26={h21['ann_return_pct']:+.2f}%/yr ({h21['trades']}t, DD={h21['max_dd_pct']:.2f}%)",
            flush=True,
        )

    print("\n--- Top Discovery Diagnostics (Sorted by diag_score) ---", flush=True)
    for d in sorted(family_diags, key=lambda x: x.get("diag_score", -999), reverse=True)[:10]:
        d15 = d["disc_15_19"]; d21 = d["disc_21_26"]; dv = d["disc_viability"]
        print(
            f"  {d['candidate_id']} [{d['disc_tier']}] ({d['accel_type']}) | "
            f"15-19={d15['ann_return_pct']:+.2f}%/yr DD={d15['max_dd_pct']:.2f}% Cal={d15['calmar']:.2f} ({d15['trades']}t) | "
            f"21-26={d21['ann_return_pct']:+.2f}%/yr DD={d21['max_dd_pct']:.2f}% Cal={d21['calmar']:.2f} ({d21['trades']}t) | "
            f"fail={dv.get('fail_reasons', [])}",
            flush=True,
        )


def compose_symbol(sym: str, iid: int = 2) -> None:
    sym = sym.upper()
    dl_root = ROOT_DIR / "scratch" / f"harvest_{sym.lower()}"
    all_comps: List[Dict[str, Any]] = []
    for rep_p in sorted(dl_root.glob(f"*/{sym.lower()}_*_report.json")):
        if rep_p.name.endswith("_c01_report.json"):
            continue
        rep = json.loads(rep_p.read_text(encoding="utf-8"))
        all_comps.extend(rep.get("top_positive_components", []))

    if len(all_comps) < 2:
        print(f"[COMPOSE SKIP] {sym}: only {len(all_comps)} positive components available.", flush=True)
        return

    comp_json_str = json.dumps(all_comps)
    (ROOT_DIR / "scratch" / f"compose_{sym.lower()}_components.json").write_text(comp_json_str, encoding="utf-8")

    info = get_instance_info(iid)
    user = str(info["username"])
    slug = _kernel_slug(user, sym, "C01")
    kdir = ROOT_DIR / "scratch" / f"k_10yr_{sym.lower()}_c01_k{iid}"
    kdir.mkdir(parents=True, exist_ok=True)
    py_name = f"compose_{sym.lower()}.py"
    code = (
        COMPOSE_KERNEL_TEMPLATE
        .replace("__SYMBOL__", sym)
        .replace("__IID__", str(iid))
        .replace("__COMPONENTS_JSON_REPR__", repr(comp_json_str))
    )
    (kdir / py_name).write_text(code, encoding="utf-8")
    meta = {
        "id": slug,
        "title": f"TRD 10YR {sym} C01",
        "code_file": py_name,
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": False,
        "enable_tpu": False,
        "enable_internet": False,
        "dataset_sources": get_10yr_datasets(iid, include_code_sync=True, include_disc_m15=True, symbols=[sym]),
        "competition_sources": [],
        "kernel_sources": [],
    }
    (kdir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    res = run_kaggle_cli(iid, ["kernels", "push", "-p", str(kdir)], check=False, capture_output=True)
    out = (res.stdout or res.stderr or "").strip()
    ok = (res.returncode == 0) and ("kernel push error" not in out.lower()) and ("error:" not in out.lower())
    print(f"[COMPOSE PUSH K{iid} {sym} C01] comps={len(all_comps)} ok={ok} | {out}", flush=True)
    if not ok:
        raise RuntimeError(f"Compose push failed: {out}")

    p = _dispatch_manifest_path(sym)
    items = _load_dispatch_list(sym)
    items = [it for it in items if it.get("family") != "C01"]
    items.append({"iid": iid, "family": "C01", "accel": "cpu", "slug": slug})
    p.write_text(json.dumps(items, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Dispatch & harvest 20-kernel CPU+GPU+TPU 10yr mining for 1 symbol.")
    parser.add_argument("--symbol", default="EURUSD")
    parser.add_argument("--quotas", action="store_true")
    parser.add_argument("--push", action="store_true")
    parser.add_argument("--push-batch", type=int, default=0, help="0=all, 1=first 16 instant slots, 2=remaining 4")
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--harvest", action="store_true")
    parser.add_argument("--compose", action="store_true")
    args = parser.parse_args()

    if args.quotas:
        show_quotas()
    if args.push or args.push_batch > 0:
        push_symbol(args.symbol, batch=args.push_batch)
    if args.status:
        status_symbol(args.symbol)
    if args.harvest:
        harvest_symbol(args.symbol)
    if args.compose:
        compose_symbol(args.symbol)
    if not (args.quotas or args.push or args.status or args.harvest or args.compose):
        status_symbol(args.symbol)


if __name__ == "__main__":
    main()
