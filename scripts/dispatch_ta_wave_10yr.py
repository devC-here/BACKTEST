#!/usr/bin/env python3
"""
14-Symbol Parallel TA/PA Wave Dispatcher & Harvester (`scripts/dispatch_ta_wave_10yr.py`)
=========================================================================================
Dispatches 1 TA/PA Strategy Wave (`TA_01`..`TA_23`, or `TA_24` C01 Composite) across all
14 active FX symbols simultaneously using K1-K5 (prioritizing 1 GPU + 1 TPU + <= 1 CPU per account):
  - K1 (2): EURUSD (GPU), USDCAD (TPU)
  - K2 (3): GBPJPY (GPU), AUDUSD (TPU), GBPUSD (CPU)
  - K3 (3): USDCHF (GPU), AUDNZD (TPU), AUDCAD (CPU)
  - K4 (3): EURJPY (GPU), EURNZD (TPU), AUDJPY (CPU)
  - K5 (3): EURGBP (GPU), GBPCHF (TPU), NZDCAD (CPU)

Usage:
  .venv\\Scripts\\python.exe -u scripts/dispatch_ta_wave_10yr.py --ta-id TA_01 --push
  .venv\\Scripts\\python.exe -u scripts/dispatch_ta_wave_10yr.py --ta-id TA_01 --status
  .venv\\Scripts\\python.exe -u scripts/dispatch_ta_wave_10yr.py --ta-id TA_01 --harvest
  .venv\\Scripts\\python.exe -u scripts/dispatch_ta_wave_10yr.py --compose-all
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ta_edge_sop.intraday_families_10yr import FAMILY_NAMES  # noqa: E402
from ta_edge_sop.kaggle_accounts import (  # noqa: E402
    get_10yr_datasets,
    get_instance_info,
    run_kaggle_cli,
)

SYMBOL_ACCOUNT_MAP: List[Tuple[int, str, str]] = [
    (1, "EURUSD", "gpu"),
    (1, "USDCAD", "tpu"),
    (2, "GBPJPY", "gpu"),
    (2, "AUDUSD", "tpu"),
    (2, "GBPUSD", "cpu"),
    (3, "USDCHF", "gpu"),
    (3, "AUDNZD", "tpu"),
    (3, "AUDCAD", "cpu"),
    (4, "EURJPY", "gpu"),
    (4, "EURNZD", "tpu"),
    (4, "AUDJPY", "cpu"),
    (5, "EURGBP", "gpu"),
    (5, "GBPCHF", "tpu"),
    (5, "NZDCAD", "cpu"),
]

OPP_GPU_SYMBOLS: List[Tuple[int, str]] = []

WAVE_KERNEL_TEMPLATE = '''#!/usr/bin/env python3
"""TRD 10YR TA Wave: __SYMBOL__ __TA_ID__ (K__IID__ __ACCEL__)"""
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
        "--family", "__TA_ID__",
        "--families", "__FAMILIES__",
        "--timeframes", "__TIMEFRAMES__",
        "--max-holdout-finalists", "__MAX_FINALISTS__",
        "--target-risk-usd", "__TARGET_RISK_USD__",
        "--workers", "16",
        "--out-dir", "/kaggle/working",
    ]
    subprocess.run(cmd, check=True, env=env)

if __name__ == "__main__":
    main()
'''

COMPOSE_WAVE_TEMPLATE = '''#!/usr/bin/env python3
"""TRD 10YR TA_24 Composite Wave: __SYMBOL__ C01 (K__IID__)"""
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


def _wave_slug(user: str, sym: str, prefix: str = "") -> str:
    return f"{user}/trd-10yr-{prefix}wave-{sym.lower()}"


def _manifest_path(ta_id: str) -> Path:
    return ROOT_DIR / "scratch" / "ta_waves" / f"dispatch_{ta_id.lower()}.json"


def _parse_symbols(symbols: str = "") -> List[str]:
    """Parses a comma-separated symbol string into deduplicated uppercase symbols."""
    if not symbols:
        return []
    seen = set()
    out: List[str] = []
    for tok in str(symbols).split(","):
        sym = tok.strip().upper()
        if sym and sym not in seen:
            seen.add(sym)
            out.append(sym)
    return out


def _filter_account_map(symbols: str = "") -> List[Tuple[int, str, str]]:
    """Filters SYMBOL_ACCOUNT_MAP by optional comma-separated symbol list."""
    want = set(_parse_symbols(symbols))
    if not want:
        return list(SYMBOL_ACCOUNT_MAP)
    unknown = sorted(want - {sym for _, sym, _ in SYMBOL_ACCOUNT_MAP})
    if unknown:
        print(f"[WARN] Ignoring unknown symbols not in SYMBOL_ACCOUNT_MAP: {unknown}", flush=True)
    return [item for item in SYMBOL_ACCOUNT_MAP if item[1] in want]


def _save_dispatch_manifest(ta_id: str, dispatched: List[Dict[str, Any]], symbols: str = "") -> Path:
    """Saves dispatch manifest, merging by symbol on partial --symbols retries."""
    ta_id = ta_id.upper()
    p = _manifest_path(ta_id)
    p.parent.mkdir(parents=True, exist_ok=True)
    want = _parse_symbols(symbols)
    if want and p.exists():
        try:
            existing = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            existing = []
        if isinstance(existing, list):
            by_sym: Dict[str, Dict[str, Any]] = {
                str(r["symbol"]).upper(): r
                for r in existing
                if isinstance(r, dict) and r.get("symbol") and str(r.get("ta_id", "")).upper() == ta_id
            }
            for r in dispatched:
                by_sym[str(r["symbol"]).upper()] = r
            sym_order = {sym: idx for idx, (_, sym, _) in enumerate(SYMBOL_ACCOUNT_MAP)}
            merged = sorted(
                by_sym.values(),
                key=lambda r: (sym_order.get(str(r.get("symbol", "")).upper(), 999), str(r.get("symbol", ""))),
            )
            p.write_text(json.dumps(merged, indent=2), encoding="utf-8")
            return p
    p.write_text(json.dumps(dispatched, indent=2), encoding="utf-8")
    return p


def _run_kaggle_push(iid: int, kdir: Path) -> Tuple[bool, str]:
    """Executes kaggle kernels push and checks both stdout/stderr for errors."""
    res = run_kaggle_cli(iid, ["kernels", "push", "-p", str(kdir)], check=False, capture_output=True)
    combined = "\n".join(s.strip() for s in (res.stdout, res.stderr) if s and s.strip())
    out = (res.stdout or res.stderr or "").strip()
    low = combined.lower()
    ok = (res.returncode == 0) and ("kernel push error" not in low) and ("error:" not in low)
    return ok, (out if ok else (combined or out))


def _run_push_pool(items: List[Tuple[int, str, str]], fn: Any) -> Tuple[List[Dict[str, Any]], List[Tuple[str, Exception]]]:
    """Runs per-symbol push calls concurrently, preserving partial successes."""
    dispatched: List[Dict[str, Any]] = []
    errors: List[Tuple[str, Exception]] = []
    with ThreadPoolExecutor(max_workers=10) as pool:
        futs = [(item[1], pool.submit(fn, item)) for item in items]
        for sym, fut in futs:
            try:
                res = fut.result()
                if res is not None:
                    dispatched.append(res)
            except Exception as exc:
                errors.append((sym, exc))
    return dispatched, errors


def _load_dispatch(ta_id: str, symbols: str = "") -> List[Dict[str, Any]]:
    p = _manifest_path(ta_id)
    if p.exists():
        out = json.loads(p.read_text(encoding="utf-8"))
    else:
        out = []
        for iid, sym, accel in SYMBOL_ACCOUNT_MAP:
            user = str(get_instance_info(iid)["username"])
            out.append({"iid": iid, "symbol": sym, "ta_id": ta_id, "accel": accel, "slug": _wave_slug(user, sym)})
    want = set(_parse_symbols(symbols))
    if want:
        out = [it for it in out if str(it.get("symbol", "")).upper() in want]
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


def _try_push_wave(iid: int, sym: str, ta_id: str, accel: str, prefix: str = "", target_risk_usd: float = 0.0, families: str = "", timeframes: str = "15,30,45,60,120,180,240") -> Tuple[bool, str, str]:
    info = get_instance_info(iid)
    user = str(info["username"])
    slug = _wave_slug(user, sym, prefix=prefix)
    kdir = ROOT_DIR / "scratch" / "ta_waves" / f"k_{prefix}{sym.lower()}_k{iid}"
    kdir.mkdir(parents=True, exist_ok=True)
    py_name = f"wave_{sym.lower()}.py"
    code = (
        WAVE_KERNEL_TEMPLATE
        .replace("__SYMBOL__", sym)
        .replace("__TA_ID__", ta_id)
        .replace("__FAMILIES__", families)
        .replace("__TIMEFRAMES__", timeframes)
        .replace("__MAX_FINALISTS__", "14" if families else "10")
        .replace("__IID__", str(iid))
        .replace("__ACCEL__", accel.upper())
        .replace("__TARGET_RISK_USD__", str(float(target_risk_usd)))
    )
    (kdir / py_name).write_text(code, encoding="utf-8")
    title = f"TRD 10YR {prefix.upper()}Wave {sym}".replace("  ", " ").strip()
    meta = {
        "id": slug,
        "title": title,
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
    ok, out = _run_kaggle_push(iid, kdir)
    return ok, slug, out


def push_wave(
    ta_id: str,
    target_risk_usd: float = 0.0,
    families: str = "",
    timeframes: str = "15,30,45,60,120,180,240",
    cpu_only: bool = False,
    symbols: str = "",
) -> None:
    ta_id = ta_id.upper()
    slug_prefix = f"{ta_id.lower().replace('_', '')}-"
    account_map = _filter_account_map(symbols)
    if not account_map:
        raise ValueError(f"No valid symbols matched --symbols={symbols!r}")

    def _push_one(item: Tuple[int, str, str]) -> Dict[str, Any]:
        iid, sym, accel = item
        if cpu_only:
            accel = "cpu"
        ok, slug, out = _try_push_wave(iid, sym, ta_id, accel, prefix=slug_prefix, target_risk_usd=target_risk_usd, families=families, timeframes=timeframes)
        used_iid, used_accel = iid, accel
        print(f"[PUSH K{iid} {accel.upper():<3} {ta_id} {sym}] risk={target_risk_usd} ok={ok} | {out}", flush=True)
        if not ok:
            fb_accels = ("cpu",) if cpu_only else ("tpu", "gpu", "cpu")
            for fb_accel in fb_accels:
                for fb_iid in (2, 3, 4, 5, 1):
                    if (fb_iid, fb_accel) == (iid, accel):
                        continue
                    ok, slug, out = _try_push_wave(fb_iid, sym, ta_id, fb_accel, prefix=slug_prefix, target_risk_usd=target_risk_usd, families=families, timeframes=timeframes)
                    used_iid, used_accel = fb_iid, fb_accel
                    print(f"  [FALLBACK K{fb_iid} {fb_accel.upper():<3} {ta_id} {sym}] ok={ok} | {out}", flush=True)
                    if ok:
                        break
                if ok:
                    break
        if not ok:
            raise RuntimeError(f"Push failed for {ta_id} {sym}: {out}")
        return {"iid": used_iid, "symbol": sym, "ta_id": ta_id, "accel": used_accel, "slug": slug}

    dispatched, errors = _run_push_pool(account_map, _push_one)
    if dispatched or (not errors and not _parse_symbols(symbols)):
        p = _save_dispatch_manifest(ta_id, dispatched, symbols=symbols)
        print(f"[WAVE DISPATCHED ASYNC] {ta_id} ({FAMILY_NAMES.get(ta_id, ta_id)}) | {len(dispatched)} symbols -> {p}", flush=True)
    if errors:
        raise RuntimeError("; ".join(f"{sym}: {exc}" for sym, exc in errors))


def status_wave(ta_id: str, symbols: str = "") -> Dict[str, str]:
    ta_id = ta_id.upper()
    items = _load_dispatch(ta_id, symbols=symbols)
    states: Dict[str, str] = {}

    def _one(it: Dict[str, Any]) -> Tuple[int, str, str, str]:
        iid, sym, accel, slug = int(it["iid"]), it["symbol"], it["accel"], it["slug"]
        res = run_kaggle_cli(iid, ["kernels", "status", slug], check=False, capture_output=True)
        return iid, sym, accel, (res.stdout or res.stderr or "").strip()

    with ThreadPoolExecutor(max_workers=8) as pool:
        for iid, sym, accel, msg in pool.map(_one, items):
            states[sym] = msg
            print(f"[STATUS K{iid} {accel.upper():<3} {ta_id} {sym}] {msg}", flush=True)
    return states


def harvest_wave(ta_id: str, symbols: str = "") -> None:
    ta_id = ta_id.upper()
    items = _load_dispatch(ta_id, symbols=symbols)
    if not items:
        print(f"[HARVEST SKIP {ta_id}] no matching manifest entries for symbols={symbols!r}", flush=True)
        return
    dl_root = ROOT_DIR / "scratch" / "ta_waves" / f"harvest_{ta_id.lower()}"
    dl_root.mkdir(parents=True, exist_ok=True)
    comp_dir = ROOT_DIR / "scratch" / "ta_waves" / "components"
    comp_dir.mkdir(parents=True, exist_ok=True)
    comp_rn_dir = ROOT_DIR / "scratch" / "ta_waves" / "components_rn"
    comp_rn_dir.mkdir(parents=True, exist_ok=True)

    def _fetch(it: Dict[str, Any]) -> Tuple[Dict[str, Any], Path, int, str]:
        iid, sym, slug = int(it["iid"]), it["symbol"], it["slug"]
        fdir = dl_root / sym
        fdir.mkdir(parents=True, exist_ok=True)
        res = run_kaggle_cli(iid, ["kernels", "output", slug, "-p", str(fdir)], check=False, capture_output=True)
        return it, fdir, res.returncode, (res.stdout or res.stderr or "").strip()

    with ThreadPoolExecutor(max_workers=8) as pool:
        fetched = list(pool.map(_fetch, items))

    mf_path = ROOT_DIR / "deployable_10yr_fleet" / "FLEET_MANIFEST.json"
    mf = json.loads(mf_path.read_text(encoding="utf-8"))
    v5_dir = ROOT_DIR / "v5.0"
    v5_mf_path = v5_dir / "FLEET_MANIFEST.json"
    if v5_mf_path.exists():
        v5_mf = json.loads(v5_mf_path.read_text(encoding="utf-8"))
    else:
        v5_mf = dict(mf)
        v5_mf["schema"] = "trd_v5_0_deployable"
        v5_mf["fleet_version"] = "5.0"
        v5_mf["strategies"] = []
    ts_cache_path = ROOT_DIR / "scratch" / "ta_waves" / "certified_ts_cache.json"
    ts_cache: Dict[str, Dict[str, List[int]]] = json.loads(ts_cache_path.read_text(encoding="utf-8")) if ts_cache_path.exists() else {}

    wave_rows: List[Dict[str, Any]] = []
    new_certified: List[Dict[str, Any]] = []
    hope_diags: List[Dict[str, Any]] = []

    for it, fdir, rc, msg in fetched:
        sym = it["symbol"]
        fam_key = {
            "TA_24": "c01",
            "TA_25": "c01_v2",
            "TA_32": "c01_triad",
            "TA_RN2": "c01_rn",
            "TA_RN3": "c01_rn_real",
            "TA_C_FIX": "c01_fix",
            "TA_CF_PC": "c01_cf_pc",
            "TA_CF_UNC1": "c01_cf_unc1",
            "TA_RN5": "c01_rn5",
            "TA_RN6": "c01_rn6",
            "TA_RN7": "c01_rn7",
            "TA_RN8": "c01_rn8",
            "TA_RN9": "c01_rn9",
            "TA_RN10": "c01_rn10",
            "TA_RN11": "c01_rn11",
            "TA_UNCERT_C1": "c01_unc1",
            "TA_SWMR_C1": "c01_swmr1",
            "TA_SWMR_C2": "c01_swmr2",
            "TA_M180_C1": "c01_m180_1",
            "TA_C2X_ALL": "c01_2x_all",
            "TA_C2X_ONLY": "c01_2x_only",
            "TA_RN12": "c01_rn12",
            "TA_FRESH_C1": "c01_fresh1",
            "TA_FRESH_C2": "c01_2x_only_f2",
            "TA_FRESH_C3": "c01_fresh3",
            "TA_FRESH_C4": "c01_fresh4",
            "TA_FRESH_C5": "c01_pool_b5",
            "TA_OTHER_C1": "c01_other1",
            "TA_OTHER_C2": "c01_pool_b_o2",
            "TA_OTHER_C3": "c01_pool_c_o3",
            "TA_OTHER_FIX": "c01_other_fix",
            "TA_OTHER_NT1": "c01_notrail_a",
            "TA_OTHER_NT2": "c01_notrail_b",
            "TA_U10_C1": "c01_u10_trail",
            "TA_U10_NT1": "c01_notrail_u10",
            "TA_CV2_RN1": "c01_v2_rn1",
            "TA_CV2_FIX": "c01_v2_fix",
        }.get(ta_id, ta_id.lower())
        rep_p = fdir / f"{sym.lower()}_{fam_key}_report.json"
        if not rep_p.exists():
            print(f"[HARVEST MISS {ta_id} {sym}] rc={rc} | {msg}", flush=True)
            continue
        rep = json.loads(rep_p.read_text(encoding="utf-8"))
        wave_rows.append({
            "symbol": sym,
            "tested": rep.get("tested_configs", 0),
            "hope_seeds": rep.get("hope_seeds_count", 0),
            "refined_surv": rep.get("refined_survivors_count", 0),
            "disc_surv": rep.get("disc_survivors_count", 0),
            "finalists": rep.get("holdout_finalists_count", 0),
            "certified": rep.get("certified_count", 0),
            "elapsed_s": rep.get("elapsed_s", 0.0),
        })
        top_d = rep.get("top_disc_diagnostic", [])
        if top_d:
            hope_diags.append(top_d[0])

        # Accumulate orthogonal positive components for TA_24 / TA_25 / TA_RN2 / TA_RN3 / TA_C_FIX / TA_RN5
        pos_comps = rep.get("top_positive_components", [])
        if pos_comps and ta_id not in (
            "TA_24", "TA_25", "TA_32", "TA_RN2", "TA_RN3", "TA_C_FIX", "TA_CF_PC", "TA_CF_UNC1",
            "TA_RN5", "TA_RN6", "TA_RN7", "TA_RN8", "TA_RN9", "TA_RN10", "TA_RN11", "TA_UNCERT_C1",
            "TA_SWMR_C1", "TA_SWMR_C2", "TA_M180_C1", "TA_C2X_ALL", "TA_C2X_ONLY", "TA_RN12",
            "TA_FRESH_C1", "TA_FRESH_C2", "TA_FRESH_C3", "TA_FRESH_C4", "TA_FRESH_C5",
            "TA_OTHER_C1", "TA_OTHER_C2", "TA_OTHER_C3", "TA_OTHER_FIX", "TA_OTHER_NT1", "TA_OTHER_NT2",
            "TA_U10_C1", "TA_U10_NT1",
            "TA_CV2_RN1", "TA_CV2_FIX", "TA_LEG_VAL",
        ):
            is_rn = (ta_id in (
                "SE_10", "SE_11", "SE_12", "TA_RN1", "TA_RN4", "TA_W1_DIR", "TA_W2_DIR", "TA_W3_DIR",
                "TA_W4_PC", "TA_W5_PC", "TA_W6_PC", "TA_W7_PC", "TA_SW1", "TA_SW2", "TA_MR1", "TA_CROSS1", "TA_MF1", "TA_MF2", "TA_MF3",
                "TA_CORE8", "TA_SESW8", "TA_MXCX1", "TA_SX1", "TA_MXSX_C6", "TA_P2_CROSS", "TA_P2_H4", "TA_P2_MAJ",
                "TA_P3_OCEANIA", "TA_P3_MAJORS", "TA_W8_OTHER",
                "TA_P4_KALMAN", "TA_P4_MACRO", "TA_SURG_U10", "TA_W9_U10",
            )) or any(
                pc.get("sizing_mode") == "atr_norm" or pc.get("params", {}).get("sizing_mode") == "atr_norm"
                for pc in pos_comps
            )
            target_comp_dir = comp_rn_dir if is_rn else comp_dir
            cp = target_comp_dir / f"{sym}_components.json"
            existing_c = json.loads(cp.read_text(encoding="utf-8")) if cp.exists() else []
            existing_c = [c for c in existing_c if c.get("source_wave", c.get("family")) != ta_id]
            for pc in pos_comps:
                pc["source_wave"] = ta_id
            existing_c.extend(pos_comps)
            cp.write_text(json.dumps(existing_c, indent=2), encoding="utf-8")

        bf_map = rep.get("backfill_fleet_tr", {})
        if bf_map:
            for ms in mf.get("strategies", []):
                sid = ms.get("strategy_id")
                if sid in bf_map:
                    ms.update(bf_map[sid])
            for ms in v5_mf.get("strategies", []):
                sid = ms.get("strategy_id")
                if sid in bf_map:
                    ms.update(bf_map[sid])

        strat_dir = ROOT_DIR / "deployable_10yr_fleet" / "strategies" / sym
        strat_dir.mkdir(parents=True, exist_ok=True)
        v5_strat_dir = v5_dir / "strategies" / sym
        v5_strat_dir.mkdir(parents=True, exist_ok=True)
        sym_ts_list = ts_cache.setdefault(sym, {})

        for f in rep.get("finalists", []):
            if f.get("holdout_tier") not in ("STRICT_DEPLOYABLE", "HIGH_FREQ_EXCEPTION", "PORTFOLIO_COMPONENT") or not f.get("code_str"):
                continue
            h15_ts = f.get("holdout_15_19_ts", [])
            h21_ts = f.get("holdout_21_26_ts", [])
            ov_lim = 45.0 if f.get("holdout_tier") == "PORTFOLIO_COMPONENT" else 85.0
            dup = False
            for k_id, k_ts in sym_ts_list.items():
                if max(_sym_overlap(h15_ts, k_ts.get("h15", [])), _sym_overlap(h21_ts, k_ts.get("h21", []))) >= ov_lim:
                    dup = True
                    break
            if dup:
                continue
            cid = f["candidate_id"]
            (strat_dir / f"{cid}.py").write_text(f["code_str"], encoding="utf-8")
            (v5_strat_dir / f"{cid}.py").write_text(f["code_str"], encoding="utf-8")
            sym_ts_list[cid] = {"h15": h15_ts, "h21": h21_ts}
            rec = {
                "strategy_id": cid,
                "symbol": sym,
                "ta_id": ta_id,
                "family": f["family"],
                "family_name": f["family_name"],
                "tf": f["tf"],
                "tier": f["holdout_tier"],
                "sizing_mode": f.get("sizing_mode", "fixed_lot"),
                "target_risk_usd": float(f.get("target_risk_usd", 0.0)),
                "file": f"deployable_10yr_fleet/strategies/{sym}/{cid}.py",
                "params": f.get("params", f.get("components", [])),
                "holdout_viability": f["holdout_viability"],
                "holdout_15_19": f["holdout_15_19"],
                "holdout_21_26": f["holdout_21_26"],
                "holdout_15_19_stress": f["holdout_15_19_stress"],
                "holdout_21_26_stress": f["holdout_21_26_stress"],
                "holdout_15_19_tr": f.get("holdout_15_19_tr", []),
                "holdout_21_26_tr": f.get("holdout_21_26_tr", []),
                "holdout_15_19_stress_tr": f.get("holdout_15_19_stress_tr", []),
                "holdout_21_26_stress_tr": f.get("holdout_21_26_stress_tr", []),
            }
            mf["strategies"] = [s for s in mf["strategies"] if s.get("strategy_id") != cid]
            mf["strategies"].append(rec)
            rec_v5 = dict(rec)
            rec_v5["file"] = f"v5.0/strategies/{sym}/{cid}.py"
            v5_mf["strategies"] = [s for s in v5_mf["strategies"] if s.get("strategy_id") != cid]
            v5_mf["strategies"].append(rec_v5)
            new_certified.append(rec_v5)

    mf_path.write_text(json.dumps(mf, indent=2), encoding="utf-8")
    v5_mf_path.parent.mkdir(parents=True, exist_ok=True)
    v5_mf_path.write_text(json.dumps(v5_mf, indent=2), encoding="utf-8")
    ts_cache_path.parent.mkdir(parents=True, exist_ok=True)
    ts_cache_path.write_text(json.dumps(ts_cache, indent=2), encoding="utf-8")

    rep_dir = ROOT_DIR / "deployable_10yr_fleet" / "ta_wave_reports"
    rep_dir.mkdir(parents=True, exist_ok=True)
    v5_rep_dir = v5_dir / "wave_reports"
    v5_rep_dir.mkdir(parents=True, exist_ok=True)
    rep_sum_p = rep_dir / f"{ta_id}_summary.json"
    v5_sum_p = v5_rep_dir / f"{ta_id}_summary.json"
    merged_rows, merged_cert, merged_diags = wave_rows, new_certified, hope_diags
    if _parse_symbols(symbols) and rep_sum_p.exists():
        try:
            prev_s = json.loads(rep_sum_p.read_text(encoding="utf-8"))
        except Exception:
            prev_s = {}
        if isinstance(prev_s, dict) and str(prev_s.get("ta_id", "")).upper() == ta_id:
            sym_order = {sym: idx for idx, (_, sym, _) in enumerate(SYMBOL_ACCOUNT_MAP)}
            row_by_sym = {r["symbol"]: r for r in prev_s.get("symbols", []) if isinstance(r, dict) and r.get("symbol")}
            for r in wave_rows:
                row_by_sym[r["symbol"]] = r
            merged_rows = sorted(row_by_sym.values(), key=lambda r: sym_order.get(r["symbol"], 999))
            cert_by_id = {c["strategy_id"]: c for c in prev_s.get("new_certified", []) if isinstance(c, dict) and c.get("strategy_id")}
            for c in new_certified:
                cert_by_id[c["strategy_id"]] = c
            merged_cert = list(cert_by_id.values())
            fetched_syms = {r["symbol"] for r in wave_rows}
            merged_diags = [
                d for d in prev_s.get("top_diagnostics", [])
                if isinstance(d, dict) and str(d.get("symbol", "")).upper() not in fetched_syms
            ] + hope_diags
    summary = {
        "ta_id": ta_id,
        "family_name": FAMILY_NAMES.get(ta_id, ta_id),
        "symbols": merged_rows,
        "new_certified_count": len(merged_cert),
        "new_certified": merged_cert,
        "top_diagnostics": merged_diags,
    }
    rep_sum_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    v5_sum_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\n=== WAVE HARVEST: {ta_id} ({FAMILY_NAMES.get(ta_id, ta_id)}) ===", flush=True)
    for r in wave_rows:
        print(
            f"  {r['symbol']}: tested={r['tested']} hope={r['hope_seeds']} ref_surv={r['refined_surv']} "
            f"disc={r['disc_surv']} holdout={r['finalists']} cert={r['certified']} ({r['elapsed_s']}s)",
            flush=True,
        )
    print(f"New Certified in {ta_id}: {len(new_certified)} | Total Fleet Certified: {len(mf['strategies'])}", flush=True)
    for k in new_certified:
        v = k["holdout_viability"]; h15 = k["holdout_15_19"]; h21 = k["holdout_21_26"]
        print(
            f"  [{k['tier']}] {k['strategy_id']} | Comb={v['comb_ann_return_pct']:+.2f}%/yr DD={v['worst_dd_pct']:.2f}% Calmar={v['worst_calmar']:.2f} | "
            f"15-19={h15['ann_return_pct']:+.2f}%/yr ({h15['trades']}t, DD={h15['max_dd_pct']:.2f}%) | "
            f"21-26={h21['ann_return_pct']:+.2f}%/yr ({h21['trades']}t, DD={h21['max_dd_pct']:.2f}%)",
            flush=True,
        )
    print("--- Top Discovery Diagnostics (Sorted by diag_score) ---", flush=True)
    for d in sorted(hope_diags, key=lambda x: x.get("diag_score", -999), reverse=True)[:8]:
        d15 = d["disc_15_19"]; d21 = d["disc_21_26"]; dv = d["disc_viability"]
        print(
            f"  {d['candidate_id']} [{d['disc_tier']}] | "
            f"15-19={d15['ann_return_pct']:+.2f}%/yr DD={d15['max_dd_pct']:.2f}% Cal={d15['calmar']:.2f} ({d15['trades']}t) | "
            f"21-26={d21['ann_return_pct']:+.2f}%/yr DD={d21['max_dd_pct']:.2f}% Cal={d21['calmar']:.2f} ({d21['trades']}t) | "
            f"fail={dv.get('fail_reasons', [])}",
            flush=True,
        )


def compose_all_wave() -> None:
    comp_dir = ROOT_DIR / "scratch" / "ta_waves" / "components"
    dispatched: List[Dict[str, Any]] = []
    for iid, sym, _ in SYMBOL_ACCOUNT_MAP:
        cp = comp_dir / f"{sym}_components.json"
        comps = json.loads(cp.read_text(encoding="utf-8")) if cp.exists() else []
        if len(comps) < 2:
            print(f"[TA_24 SKIP {sym}] only {len(comps)} positive components", flush=True)
            continue
        cjson = json.dumps(comps)
        info = get_instance_info(iid)
        user = str(info["username"])
        slug = _wave_slug(user, sym)
        kdir = ROOT_DIR / "scratch" / "ta_waves" / f"k_{sym.lower()}_k{iid}"
        kdir.mkdir(parents=True, exist_ok=True)
        py_name = f"wave_{sym.lower()}.py"
        code = (
            COMPOSE_WAVE_TEMPLATE
            .replace("__SYMBOL__", sym)
            .replace("__IID__", str(iid))
            .replace("__COMPONENTS_JSON_REPR__", repr(cjson))
        )
        (kdir / py_name).write_text(code, encoding="utf-8")
        meta = {
            "id": slug,
            "title": f"TRD 10YR Wave {sym}",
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
        print(f"[COMPOSE PUSH K{iid} TA_24 {sym}] comps={len(comps)} ok={ok} | {out}", flush=True)
        dispatched.append({"iid": iid, "symbol": sym, "ta_id": "TA_24", "accel": "cpu", "slug": slug})
    p = _manifest_path("TA_24")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(dispatched, indent=2), encoding="utf-8")


SURGICAL_WAVE_TEMPLATE = '''#!/usr/bin/env python3
"""TRD 10YR __TA_ID__ Surgical Wave: __SYMBOL__ (K__IID__)"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

SEEDS_JSON = __SEEDS_JSON_REPR__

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

    seeds_path = Path("/tmp/seeds.json")
    seeds_path.write_text(SEEDS_JSON, encoding="utf-8")

    os.chdir(work_repo)
    sys.path.insert(0, str(work_repo))
    env = os.environ.copy()
    env["TRD_10YR_VAULT_DIR"] = str(ticks_root)
    env["PYTHONUNBUFFERED"] = "1"
    cmd = [
        sys.executable, "-u", "-m", "ta_edge_sop.symbol_miner_10yr",
        "--symbol", "__SYMBOL__",
        "--family", "__TA_ID__",
        "--surgical-seeds-file", str(seeds_path),
        "--max-holdout-finalists", "5",
        "--workers", "4",
        "--out-dir", "/kaggle/working",
    ]
    subprocess.run(cmd, check=True, env=env)

if __name__ == "__main__":
    main()
'''


def build_r2_seeds() -> None:
    seed_dir = ROOT_DIR / "scratch" / "ta_waves" / "r2_seeds"
    seed_dir.mkdir(parents=True, exist_ok=True)
    comp_dir = ROOT_DIR / "scratch" / "ta_waves" / "components"
    comp_dir.mkdir(parents=True, exist_ok=True)
    comp_rn_dir = ROOT_DIR / "scratch" / "ta_waves" / "components_rn"
    comp_rn_dir.mkdir(parents=True, exist_ok=True)

    for _, sym, _ in SYMBOL_ACCOUNT_MAP:
        raw_seeds: List[Tuple[float, Dict[str, Any]]] = []
        pos_backfill: List[Dict[str, Any]] = []
        for w in range(1, 24):
            rp = ROOT_DIR / "scratch" / "ta_waves" / f"harvest_ta_{w:02d}" / sym / f"{sym.lower()}_ta_{w:02d}_report.json"
            if not rp.exists():
                continue
            rep = json.loads(rp.read_text(encoding="utf-8"))
            for c in rep.get("top_positive_components", []):
                pos_backfill.append(c)
                raw_seeds.append((float(c.get("diag_score", 0.0)) + 2.0, {"family": c["family"], "tf": int(c["tf"]), "params": dict(c["params"])}))
            for d in rep.get("top_disc_diagnostic", []):
                d15 = d["disc_15_19"]; d21 = d["disc_21_26"]; dv = d["disc_viability"]
                if d15["ann_return_pct"] > 0.35 and d21["ann_return_pct"] > 0.35 and d15["pf"] >= 1.06 and d21["pf"] >= 1.06:
                    raw_seeds.append((float(d.get("diag_score", 0.0)), {"family": d["family"], "tf": int(d["tf"]), "params": dict(d["params"])}))

        # Backfill component pool if any clean TA_01..TA_23 positives were missed
        cp = comp_dir / f"{sym}_components.json"
        existing_c = json.loads(cp.read_text(encoding="utf-8")) if cp.exists() else []
        seen_cids = {c.get("candidate_id") for c in existing_c}
        for pc in pos_backfill:
            if pc.get("candidate_id") not in seen_cids:
                seen_cids.add(pc.get("candidate_id"))
                existing_c.append(pc)
        if existing_c:
            cp.write_text(json.dumps(existing_c, indent=2), encoding="utf-8")

        raw_seeds.sort(key=lambda x: x[0], reverse=True)
        selected: List[Dict[str, Any]] = []
        seen_keys = set()
        top_fams: List[Dict[str, Any]] = []
        for _, s in raw_seeds:
            p = s["params"]
            sk = (s["family"], int(s["tf"]), str(p.get("mode") or p.get("pa_mode") or p.get("osc") or ""))
            if sk in seen_keys:
                continue
            seen_keys.add(sk)
            selected.append(s)
            if len(top_fams) < 4 and s["family"] not in {tf_s["family"] for tf_s in top_fams}:
                top_fams.append(s)
            if len(selected) >= 22:
                break

        # Add M15/M30 scalping variants of top 4 TA families
        for base_s in top_fams:
            for ltf in (15, 30):
                sk = (base_s["family"], ltf, str(base_s["params"].get("mode") or base_s["params"].get("pa_mode") or ""))
                if sk not in seen_keys:
                    seen_keys.add(sk)
                    selected.append({"family": base_s["family"], "tf": ltf, "params": dict(base_s["params"])})

        sp = seed_dir / f"{sym}_seeds.json"
        sp.write_text(json.dumps(selected, indent=2), encoding="utf-8")
        print(f"[R2 SEEDS {sym}] seeds={len(selected)} | comps={len(existing_c)} -> {sp.name}", flush=True)


def push_r2_surgical(ta_id: str = "TA_R2", m10_only: bool = False) -> None:
    seed_dir = ROOT_DIR / "scratch" / "ta_waves" / "r2_seeds"
    dispatched: List[Dict[str, Any]] = []
    hf_syms = {"EURUSD", "EURGBP", "USDCHF", "GBPUSD", "AUDUSD", "USDCAD", "EURJPY", "AUDJPY"}
    for iid, sym, _ in SYMBOL_ACCOUNT_MAP:
        if m10_only and sym not in hf_syms:
            continue
        sp = seed_dir / f"{sym}_seeds.json"
        seeds = json.loads(sp.read_text(encoding="utf-8")) if sp.exists() else []
        if m10_only:
            # Build M10 and M15 variants of top 6 diverse TA families per tight-spread pair
            m10_seeds: List[Dict[str, Any]] = []
            seen_f = set()
            for s in seeds:
                if s["family"] in seen_f:
                    continue
                seen_f.add(s["family"])
                for ltf in (10, 15):
                    m10_seeds.append({"family": s["family"], "tf": ltf, "params": dict(s["params"])})
                if len(seen_f) >= 6:
                    break
            seeds = m10_seeds
        if not seeds:
            continue

        info = get_instance_info(iid)
        user = str(info["username"])
        slug = _wave_slug(user, sym)
        kdir = ROOT_DIR / "scratch" / "ta_waves" / f"k_{sym.lower()}_k{iid}"
        kdir.mkdir(parents=True, exist_ok=True)
        py_name = f"wave_{sym.lower()}.py"
        code = (
            SURGICAL_WAVE_TEMPLATE
            .replace("__SYMBOL__", sym)
            .replace("__TA_ID__", ta_id)
            .replace("__IID__", str(iid))
            .replace("__SEEDS_JSON_REPR__", repr(json.dumps(seeds)))
        )
        (kdir / py_name).write_text(code, encoding="utf-8")
        meta = {
            "id": slug,
            "title": f"TRD 10YR Wave {sym}",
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
        print(f"[{ta_id} PUSH K{iid} {sym}] seeds={len(seeds)} ok={ok} | {out}", flush=True)
        dispatched.append({"iid": iid, "symbol": sym, "ta_id": ta_id, "accel": "cpu", "slug": slug})

    p = _manifest_path(ta_id)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(dispatched, indent=2), encoding="utf-8")


def push_compose_v2() -> None:
    comp_dir = ROOT_DIR / "scratch" / "ta_waves" / "components"
    dispatched: List[Dict[str, Any]] = []
    for iid, sym, _ in SYMBOL_ACCOUNT_MAP:
        cp = comp_dir / f"{sym}_components.json"
        comps = json.loads(cp.read_text(encoding="utf-8")) if cp.exists() else []
        if len(comps) < 2:
            print(f"[TA_25 SKIP {sym}] only {len(comps)} positive components", flush=True)
            continue
        cjson = json.dumps(comps)
        info = get_instance_info(iid)
        user = str(info["username"])
        slug = _wave_slug(user, sym)
        kdir = ROOT_DIR / "scratch" / "ta_waves" / f"k_{sym.lower()}_k{iid}"
        kdir.mkdir(parents=True, exist_ok=True)
        py_name = f"wave_{sym.lower()}.py"
        code = (
            COMPOSE_WAVE_TEMPLATE
            .replace("TA_24 Composite Wave", "TA_25 Composite V2 Wave")
            .replace('"--compose",', '"--compose-v2",')
            .replace("__SYMBOL__", sym)
            .replace("__IID__", str(iid))
            .replace("__COMPONENTS_JSON_REPR__", repr(cjson))
        )
        (kdir / py_name).write_text(code, encoding="utf-8")
        meta = {
            "id": slug,
            "title": f"TRD 10YR Wave {sym}",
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
        print(f"[COMPOSE V2 PUSH K{iid} TA_25 {sym}] comps={len(comps)} ok={ok} | {out}", flush=True)
        dispatched.append({"iid": iid, "symbol": sym, "ta_id": "TA_25", "accel": "cpu", "slug": slug})
    p = _manifest_path("TA_25")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(dispatched, indent=2), encoding="utf-8")


def push_compose_triad() -> None:
    comp_dir = ROOT_DIR / "scratch" / "ta_waves" / "components"
    dispatched: List[Dict[str, Any]] = []
    for iid, sym, _ in SYMBOL_ACCOUNT_MAP:
        cp = comp_dir / f"{sym}_components.json"
        comps = json.loads(cp.read_text(encoding="utf-8")) if cp.exists() else []
        if len(comps) < 4:
            seen_cids = {c.get("candidate_id") for c in comps}
            for w in list(range(1, 24)) + list(range(27, 32)):
                rp = ROOT_DIR / "scratch" / "ta_waves" / f"harvest_ta_{w:02d}" / sym / f"{sym.lower()}_ta_{w:02d}_report.json"
                if not rp.exists():
                    continue
                rep = json.loads(rp.read_text(encoding="utf-8"))
                for d in rep.get("top_disc_diagnostic", []):
                    d15 = d["disc_15_19"]; d21 = d["disc_21_26"]; dv = d["disc_viability"]
                    if d15["ann_return_pct"] >= 0.45 and d21["ann_return_pct"] >= 0.45 and d15["pf"] >= 1.08 and d21["pf"] >= 1.08 and dv.get("stress_both_pos"):
                        if d["candidate_id"] not in seen_cids:
                            seen_cids.add(d["candidate_id"])
                            comps.append({"candidate_id": d["candidate_id"], "family": d["family"], "tf": d["tf"], "params": d["params"], "diag_score": d.get("diag_score", 0.0)})
            if comps:
                cp.write_text(json.dumps(comps, indent=2), encoding="utf-8")

        if len(comps) < 2:
            print(f"[TA_32 SKIP {sym}] only {len(comps)} positive components", flush=True)
            continue
        cjson = json.dumps(comps)
        info = get_instance_info(iid)
        user = str(info["username"])
        slug = _wave_slug(user, sym)
        kdir = ROOT_DIR / "scratch" / "ta_waves" / f"k_{sym.lower()}_k{iid}"
        kdir.mkdir(parents=True, exist_ok=True)
        py_name = f"wave_{sym.lower()}.py"
        code = (
            COMPOSE_WAVE_TEMPLATE
            .replace("TA_24 Composite Wave", "TA_32 Regime-Balanced Triad Wave")
            .replace('"--compose",', '"--compose-triad",')
            .replace("__SYMBOL__", sym)
            .replace("__IID__", str(iid))
            .replace("__COMPONENTS_JSON_REPR__", repr(cjson))
        )
        (kdir / py_name).write_text(code, encoding="utf-8")
        meta = {
            "id": slug,
            "title": f"TRD 10YR Wave {sym}",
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
        print(f"[COMPOSE TRIAD PUSH K{iid} TA_32 {sym}] comps={len(comps)} ok={ok} | {out}", flush=True)
        dispatched.append({"iid": iid, "symbol": sym, "ta_id": "TA_32", "accel": "cpu", "slug": slug})
    p = _manifest_path("TA_32")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(dispatched, indent=2), encoding="utf-8")


_RN_SWARM_PREFIXES = (
    "KX_", "QX_", "VX_", "OX_", "FX_", "RX_", "AX_", "EX_", "HX_", "MX_", "CX_", "SX_", "SW_", "MR_",
)


def _rn_seed_mode_key(seed: Dict[str, Any]) -> Tuple[str, int, str]:
    """Returns canonical (family, tf, mode) deduplication key for surgical RN seeds."""
    params = seed.get("params") or {}
    return (
        str(seed.get("family", "")).upper(),
        int(seed.get("tf", 0) or 0),
        str(params.get("mode") or params.get("pa_mode") or params.get("osc") or ""),
    )


def _collect_rn_symbol_seeds(
    sym: str,
    waves_dir: Path,
    comp_rn_dir: Path,
) -> Tuple[List[Tuple[float, Dict[str, Any]]], List[Tuple[float, Dict[str, Any]]]]:
    """Collects Discovery-only TF >= 45 seed candidates from components_rn and non-composite reports."""
    swarm_seeds: List[Tuple[float, Dict[str, Any]]] = []
    se_ta_seeds: List[Tuple[float, Dict[str, Any]]] = []

    def _append_seed(entry: Dict[str, Any], bonus: float) -> None:
        fam = str(entry.get("family", "")).upper()
        tf_min = int(entry.get("tf", 0) or 0)
        params = entry.get("params")
        if tf_min < 45 or fam not in FAMILY_NAMES or not isinstance(params, dict):
            return
        item = (float(entry.get("diag_score", 0.0)) + bonus, {"family": fam, "tf": tf_min, "params": dict(params)})
        if fam.startswith(_RN_SWARM_PREFIXES):
            swarm_seeds.append(item)
        elif fam.startswith(("SE_", "TA_")):
            se_ta_seeds.append(item)

    # STRICT HOLDOUT QUARANTINE: read ONLY Discovery fields from components_rn and non-composite harvest reports.
    comp_p = comp_rn_dir / f"{sym}_components.json"
    if comp_p.exists():
        try:
            comps = json.loads(comp_p.read_text(encoding="utf-8"))
        except Exception:
            comps = []
        if isinstance(comps, list):
            for c in comps:
                if isinstance(c, dict):
                    _append_seed(c, 2.0)

    for hdir in sorted(waves_dir.glob("harvest_*")):
        if not hdir.is_dir() or "compose" in hdir.name.lower():
            continue
        sym_dir = hdir / sym
        if not sym_dir.is_dir():
            continue
        for rp in sorted(sym_dir.glob("*_report.json")):
            rname = rp.name.lower()
            if "c01" in rname or "compose" in rname or "triad" in rname:
                continue
            try:
                rep = json.loads(rp.read_text(encoding="utf-8"))
            except Exception:
                continue
            if not isinstance(rep, dict):
                continue
            if str(rep.get("family", "")).upper().startswith("C01") or "COMPOSITE" in str(rep.get("family_name", "")).upper():
                continue
            # STRICT HOLDOUT QUARANTINE: read ONLY Discovery fields (top_positive_components & top_disc_diagnostic) — NEVER finalists or holdout_*.
            for c in rep.get("top_positive_components", []) or []:
                if isinstance(c, dict):
                    _append_seed(c, 2.0)
            for d in rep.get("top_disc_diagnostic", []) or []:
                if not isinstance(d, dict):
                    continue
                d15 = d.get("disc_15_19") or {}
                d21 = d.get("disc_21_26") or {}
                if (
                    float(d15.get("ann_return_pct", 0.0)) > 0.35
                    and float(d21.get("ann_return_pct", 0.0)) > 0.35
                    and float(d15.get("pf", 0.0)) >= 1.05
                    and float(d21.get("pf", 0.0)) >= 1.05
                ):
                    _append_seed(d, 0.0)

    swarm_seeds.sort(key=lambda x: x[0], reverse=True)
    se_ta_seeds.sort(key=lambda x: x[0], reverse=True)
    return swarm_seeds, se_ta_seeds


def build_rn_seeds(symbols: str = "", fresh_only: bool = False) -> None:
    """Builds Discovery-only seed lists (TF >= 45) prioritizing modular swarm + SE/TA seeds for ATR-normalized refinement."""
    account_map = _filter_account_map(symbols)
    if not account_map:
        raise ValueError(f"No valid symbols matched --symbols={symbols!r}")

    waves_dir = ROOT_DIR / "scratch" / "ta_waves"
    seed_dir = waves_dir / "rn1_seeds"
    seed_dir.mkdir(parents=True, exist_ok=True)
    comp_rn_dir = waves_dir / "components_rn"
    seen_path = waves_dir / "rn_surgical_seen.json"
    seen_by_sym: Dict[str, List[str]] = json.loads(seen_path.read_text(encoding="utf-8")) if seen_path.exists() else {}

    for _, sym, _ in account_map:
        cur_seen = set(seen_by_sym.get(sym, []))
        if fresh_only:
            prev_sp = seed_dir / f"{sym}_seeds.json"
            if prev_sp.exists():
                try:
                    prev_seeds = json.loads(prev_sp.read_text(encoding="utf-8"))
                except Exception:
                    prev_seeds = []
                if isinstance(prev_seeds, list):
                    for s in prev_seeds:
                        if isinstance(s, dict) and s.get("family") and "tf" in s:
                            sk = _rn_seed_mode_key(s)
                            cur_seen.add(f"{sk[0]}|{sk[1]}|{sk[2]}")
        prev_seen = set(cur_seen) if fresh_only else set()

        swarm_seeds, se_ta_seeds = _collect_rn_symbol_seeds(sym, waves_dir, comp_rn_dir)
        selected: List[Dict[str, Any]] = []
        seen_keys = set()
        for bucket, cap in ((swarm_seeds, 10), (se_ta_seeds, 8)):
            added = 0
            for _, s in bucket:
                sk = _rn_seed_mode_key(s)
                sk_str = f"{sk[0]}|{sk[1]}|{sk[2]}"
                if sk in seen_keys or (fresh_only and sk_str in prev_seen):
                    continue
                seen_keys.add(sk)
                selected.append(s)
                cur_seen.add(sk_str)
                added += 1
                if added >= cap or len(selected) >= 18:
                    break

        seen_by_sym[sym] = sorted(cur_seen)
        out_p = seed_dir / f"{sym}_seeds.json"
        out_p.write_text(json.dumps(selected, indent=2), encoding="utf-8")
        print(f"[RN1 SEEDS {sym}] selected={len(selected)} fresh_only={fresh_only} -> {out_p.name}", flush=True)

    seen_path.write_text(json.dumps(seen_by_sym, indent=2), encoding="utf-8")


def _build_rn_surgical_code(
    sym: str,
    ta_id: str,
    target_risk_usd: float,
    seeds: List[Dict[str, Any]],
) -> str:
    """Renders the Kaggle kernel script for push_rn_surgical waves."""
    sjson = json.dumps(seeds)
    return (
        SURGICAL_WAVE_TEMPLATE
        .replace('"--max-holdout-finalists", "5",', '"--max-holdout-finalists", "14",')
        .replace(
            '"--out-dir", "/kaggle/working",',
            f'"--target-risk-usd", "{float(target_risk_usd)}",\n        "--out-dir", "/kaggle/working",',
        )
        .replace("__TA_ID__", ta_id)
        .replace("__SYMBOL__", sym)
        .replace("__IID__", "__IID_RUNTIME__")
        .replace("__SEEDS_JSON_REPR__", repr(sjson))
    )


def push_rn_surgical(ta_id: str = "TA_RN1", target_risk_usd: float = 78.0, symbols: str = "") -> None:
    """Dispatches ATR-normalized surgical seed refinement kernels across filtered symbols."""
    ta_id = ta_id.upper()
    seed_dir = ROOT_DIR / "scratch" / "ta_waves" / "rn1_seeds"
    slug_prefix = f"{ta_id.lower().replace('_', '')}-"
    account_map = _filter_account_map(symbols)
    if not account_map:
        raise ValueError(f"No valid symbols matched --symbols={symbols!r}")

    def _push_one(item: Tuple[int, str, str]) -> Optional[Dict[str, Any]]:
        iid, sym, _ = item
        sp = seed_dir / f"{sym}_seeds.json"
        seeds = json.loads(sp.read_text(encoding="utf-8")) if sp.exists() else []
        if not seeds:
            print(f"[{ta_id} SKIP {sym}] 0 seeds", flush=True)
            return None
        code = _build_rn_surgical_code(sym, ta_id, float(target_risk_usd), seeds)
        return _push_cpu_kernel_with_fallback(iid, sym, ta_id, slug_prefix, code, f"RN SURG PUSH seeds={len(seeds)}")

    dispatched, errors = _run_push_pool(account_map, _push_one)
    if dispatched or (not errors and not _parse_symbols(symbols)):
        _save_dispatch_manifest(ta_id, dispatched, symbols=symbols)
    if errors:
        raise RuntimeError("; ".join(f"{sym}: {exc}" for sym, exc in errors))


def push_compose_rn(target_risk_usd: float = 68.0) -> None:
    comp_dir = ROOT_DIR / "scratch" / "ta_waves" / "components_rn"
    dispatched: List[Dict[str, Any]] = []
    for iid, sym, _ in SYMBOL_ACCOUNT_MAP:
        cp = comp_dir / f"{sym}_components.json"
        comps = json.loads(cp.read_text(encoding="utf-8")) if cp.exists() else []
        comps = [c for c in comps if c.get("family") in FAMILY_NAMES]
        if len(comps) < 2:
            print(f"[TA_RN2 SKIP {sym}] only {len(comps)} positive atr_norm components", flush=True)
            continue
        cjson = json.dumps(comps)
        info = get_instance_info(iid)
        user = str(info["username"])
        slug = _wave_slug(user, sym)
        kdir = ROOT_DIR / "scratch" / "ta_waves" / f"k_{sym.lower()}_k{iid}"
        kdir.mkdir(parents=True, exist_ok=True)
        py_name = f"wave_{sym.lower()}.py"
        code = (
            COMPOSE_WAVE_TEMPLATE
            .replace("TA_24 Composite Wave", "TA_RN2 ATR-Norm Composite Wave")
            .replace('"--family", "C01",', '"--family", "TA_RN2",')
            .replace('"--out-dir", "/kaggle/working",', f'"--target-risk-usd", "{float(target_risk_usd)}",\n        "--report-key", "c01_rn",\n        "--out-dir", "/kaggle/working",')
            .replace("__SYMBOL__", sym)
            .replace("__IID__", str(iid))
            .replace("__COMPONENTS_JSON_REPR__", repr(cjson))
        )
        (kdir / py_name).write_text(code, encoding="utf-8")
        meta = {
            "id": slug,
            "title": f"TRD 10YR Wave {sym}",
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
        print(f"[RN2 COMPOSE PUSH K{iid} TA_RN2 {sym}] comps={len(comps)} ok={ok} | {out}", flush=True)
        dispatched.append({"iid": iid, "symbol": sym, "ta_id": "TA_RN2", "accel": "cpu", "slug": slug})
    p = _manifest_path("TA_RN2")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(dispatched, indent=2), encoding="utf-8")


def build_w1_direct(fresh_only: bool = False) -> None:
    """Builds Discovery-only direct candidate lists from top standalone Discovery leaders across all 14 pairs."""
    out_dir = ROOT_DIR / "scratch" / "ta_waves" / "w1_direct"
    out_dir.mkdir(parents=True, exist_ok=True)
    seen_file = ROOT_DIR / "scratch" / "ta_waves" / "w1_direct_seen.json"
    seen_by_sym: Dict[str, List[str]] = json.loads(seen_file.read_text(encoding="utf-8")) if seen_file.exists() else {}
    if fresh_only:
        for _, sym, _ in SYMBOL_ACCOUNT_MAP:
            prev_p = out_dir / f"{sym}_cands.json"
            if prev_p.exists():
                prev_c = json.loads(prev_p.read_text(encoding="utf-8"))
                cur = set(seen_by_sym.get(sym, []))
                for c in prev_c:
                    if "family" in c and "tf" in c and "params" in c:
                        cur.add(f"{c['family']}|{int(c['tf'])}|{repr(sorted(dict(c['params']).items()))}")
                seen_by_sym[sym] = sorted(cur)
        seen_file.write_text(json.dumps(seen_by_sym, indent=2), encoding="utf-8")

    harvest_dirs = (
        [ROOT_DIR / "scratch" / "ta_waves" / f"harvest_ta_{w:02d}" for w in range(1, 24)]
        + [ROOT_DIR / "scratch" / "ta_waves" / f"harvest_se_{w:02d}" for w in range(1, 13)]
        + [
            ROOT_DIR / "scratch" / "ta_waves" / "harvest_ta_rn1",
            ROOT_DIR / "scratch" / "ta_waves" / "harvest_ta_r2",
            ROOT_DIR / "scratch" / "ta_waves" / "harvest_ta_rn4",
            ROOT_DIR / "scratch" / "ta_waves" / "harvest_ta_mf1",
            ROOT_DIR / "scratch" / "ta_waves" / "harvest_ta_mf2",
            ROOT_DIR / "scratch" / "ta_waves" / "harvest_ta_mf3",
            ROOT_DIR / "scratch" / "ta_waves" / "harvest_ta_w2_dir",
            ROOT_DIR / "scratch" / "ta_waves" / "harvest_ta_w3_dir",
            ROOT_DIR / "scratch" / "ta_waves" / "harvest_ta_sw1",
            ROOT_DIR / "scratch" / "ta_waves" / "harvest_ta_mr1",
            ROOT_DIR / "scratch" / "ta_waves" / "harvest_ta_sw2",
            ROOT_DIR / "scratch" / "ta_waves" / "harvest_ta_cross1",
            ROOT_DIR / "scratch" / "ta_waves" / "harvest_ta_core8",
            ROOT_DIR / "scratch" / "ta_waves" / "harvest_ta_sesw8",
            ROOT_DIR / "scratch" / "ta_waves" / "harvest_ta_mxcx1",
            ROOT_DIR / "scratch" / "ta_waves" / "harvest_ta_sx1",
            ROOT_DIR / "scratch" / "ta_waves" / "harvest_ta_mxsx_c6",
            ROOT_DIR / "scratch" / "ta_waves" / "harvest_ta_p2_cross",
            ROOT_DIR / "scratch" / "ta_waves" / "harvest_ta_p2_h4",
            ROOT_DIR / "scratch" / "ta_waves" / "harvest_ta_p2_maj",
            ROOT_DIR / "scratch" / "ta_waves" / "harvest_ta_p3_oceania",
            ROOT_DIR / "scratch" / "ta_waves" / "harvest_ta_p3_majors",
            ROOT_DIR / "scratch" / "ta_waves" / "harvest_ta_p4_kalman",
            ROOT_DIR / "scratch" / "ta_waves" / "harvest_ta_p4_macro",
            ROOT_DIR / "scratch" / "ta_waves" / "harvest_ta_surg_u10",
        ]
    )
    for _, sym, _ in SYMBOL_ACCOUNT_MAP:
        se_cands: List[Tuple[float, Dict[str, Any]]] = []
        ta_cands: List[Tuple[float, Dict[str, Any]]] = []
        seen_exact = set()
        prev_seen = set(seen_by_sym.get(sym, []))
        for hdir in harvest_dirs:
            if not hdir.exists():
                continue
            tag = hdir.name.replace("harvest_", "")
            rp = hdir / sym / f"{sym.lower()}_{tag}_report.json"
            if not rp.exists():
                continue
            rep = json.loads(rp.read_text(encoding="utf-8"))
            # STRICT HOLDOUT QUARANTINE: read ONLY Discovery fields (top_positive_components & top_disc_diagnostic)
            for src in list(rep.get("top_positive_components", [])) + list(rep.get("top_disc_diagnostic", [])):
                fam = src.get("family")
                if fam not in FAMILY_NAMES:
                    continue
                d15, d21 = src.get("disc_15_19", {}), src.get("disc_21_26", {})
                if d15.get("net", 0.0) <= 0.0 or d21.get("net", 0.0) <= 0.0:
                    continue
                if min(float(d15.get("pf", 0.0)), float(d21.get("pf", 0.0))) < 1.05:
                    continue
                key = (fam, int(src["tf"]), repr(sorted(dict(src["params"]).items())))
                key_str = f"{key[0]}|{key[1]}|{key[2]}"
                if key in seen_exact or key_str in prev_seen:
                    continue
                seen_exact.add(key)
                item_dict: Dict[str, Any] = {"family": fam, "tf": int(src["tf"]), "params": dict(src["params"])}
                if float(src.get("target_risk_usd", 0.0)) > 0.0:
                    item_dict["target_risk_usd"] = float(src["target_risk_usd"])
                score = float(src.get("diag_score", 0.0))
                (se_cands if str(fam).startswith("SE_") else ta_cands).append((score, item_dict))

        all_cands = sorted(se_cands + ta_cands, key=lambda x: x[0], reverse=True)
        picked = [x[1] for x in all_cands[:55]]
        out_p = out_dir / f"{sym}_cands.json"
        out_p.write_text(json.dumps(picked, indent=2), encoding="utf-8")
        print(f"[W1 DIRECT {sym}] selected={len(picked)} (pool={len(all_cands)})", flush=True)


def _push_cpu_kernel_with_fallback(
    iid: int,
    sym: str,
    ta_id: str,
    slug_prefix: str,
    code: str,
    tag: str,
) -> Dict[str, Any]:
    """Pushes a CPU kernel, falling back across (2, 3, 4, 5, 1) on batch session limits."""
    order = [iid] + [fb for fb in (2, 3, 4, 5, 1) if fb != iid]
    last_out = ""
    for cand_iid in order:
        info = get_instance_info(cand_iid)
        user = str(info["username"])
        slug = _wave_slug(user, sym, prefix=slug_prefix)
        kdir = ROOT_DIR / "scratch" / "ta_waves" / f"k_{slug_prefix}{sym.lower()}_k{cand_iid}"
        kdir.mkdir(parents=True, exist_ok=True)
        py_name = f"wave_{sym.lower()}.py"
        cand_code = code.replace("__IID_RUNTIME__", str(cand_iid))
        (kdir / py_name).write_text(cand_code, encoding="utf-8")
        title = f"TRD 10YR {slug_prefix.rstrip('-').upper()} Wave {sym}".replace("  ", " ").strip()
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
            "dataset_sources": get_10yr_datasets(cand_iid, include_code_sync=True, include_disc_m15=True, symbols=[sym]),
            "competition_sources": [],
            "kernel_sources": [],
        }
        (kdir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        ok, out = _run_kaggle_push(cand_iid, kdir)
        last_out = out
        prefix_lbl = tag if cand_iid == iid else f"{tag} FALLBACK"
        print(f"[{prefix_lbl} K{cand_iid} {ta_id} {sym}] ok={ok} | {out}", flush=True)
        if ok:
            return {"iid": cand_iid, "symbol": sym, "ta_id": ta_id, "accel": "cpu", "slug": slug}
    raise RuntimeError(f"{tag} push failed for {ta_id} {sym}: {last_out}")


def push_w1_direct(ta_id: str = "TA_W1_DIR", symbols: str = "") -> None:
    ta_id = ta_id.upper()
    cand_dir = ROOT_DIR / "scratch" / "ta_waves" / "w1_direct"
    slug_prefix = f"{ta_id.lower().replace('_', '')}-"
    account_map = _filter_account_map(symbols)
    if not account_map:
        raise ValueError(f"No valid symbols matched --symbols={symbols!r}")

    def _push_one(item: Tuple[int, str, str]) -> Optional[Dict[str, Any]]:
        iid, sym, _ = item
        cp = cand_dir / f"{sym}_cands.json"
        cands = json.loads(cp.read_text(encoding="utf-8")) if cp.exists() else []
        if not cands:
            print(f"[{ta_id} SKIP {sym}] 0 fresh candidates", flush=True)
            return None
        sjson = json.dumps(cands)
        code = (
            SURGICAL_WAVE_TEMPLATE
            .replace("--surgical-seeds-file", "--direct-candidates-file")
            .replace('"--max-holdout-finalists", "5",', '"--max-holdout-finalists", "10",')
            .replace("__TA_ID__", ta_id)
            .replace("__SYMBOL__", sym)
            .replace("__IID__", "__IID_RUNTIME__")
            .replace("__SEEDS_JSON_REPR__", repr(sjson))
        )
        return _push_cpu_kernel_with_fallback(iid, sym, ta_id, slug_prefix, code, f"W1 DIR PUSH cands={len(cands)}")

    dispatched, errors = _run_push_pool(account_map, _push_one)
    if dispatched or (not errors and not _parse_symbols(symbols)):
        _save_dispatch_manifest(ta_id, dispatched, symbols=symbols)
    if errors:
        raise RuntimeError("; ".join(f"{sym}: {exc}" for sym, exc in errors))


def _inject_excl_comp_keys(code: str, sym: str) -> str:
    """Injects previously dispatched composite keys into the kernel script."""
    excl_json = json.dumps(_collect_dispatched_comp_keys(sym))
    return (
        code
        .replace(
            "    subprocess.run(cmd, check=True, env=env)",
            f'    Path("/tmp/excl_comp_keys.json").write_text({repr(excl_json)}, encoding="utf-8")\n    subprocess.run(cmd, check=True, env=env)',
        )
        .replace(
            '"--out-dir", "/kaggle/working",',
            '"--exclude-comp-keys-file", "/tmp/excl_comp_keys.json",\n        "--out-dir", "/kaggle/working",',
        )
    )


def _build_compose_fix_code(sym: str, ta_id: str, rkey: str, comps: List[Dict[str, Any]]) -> str:
    """Renders the Kaggle kernel script for push_compose_fix waves."""
    cjson = json.dumps(comps)
    max_finalists = "14" if ta_id == "TA_OTHER_FIX" else "10"
    code = (
        COMPOSE_WAVE_TEMPLATE
        .replace("TA_24 Composite Wave", f"{ta_id} Fixed-Lot Realistic Composite Wave")
        .replace('"--family", "C01",', f'"--family", "{ta_id}",')
        .replace('"--max-holdout-finalists", "6",', f'"--max-holdout-finalists", "{max_finalists}",')
        .replace('"--out-dir", "/kaggle/working",', f'"--report-key", "{rkey}",\n        "--out-dir", "/kaggle/working",')
        .replace("__SYMBOL__", sym)
        .replace("__IID__", "__IID_RUNTIME__")
        .replace("__COMPONENTS_JSON_REPR__", repr(cjson))
    )
    if ta_id == "TA_OTHER_FIX":
        code = _inject_excl_comp_keys(code, sym)
    return code


def push_compose_fix(ta_id: str = "TA_C_FIX", symbols: str = "") -> None:
    """Dispatches fixed 0.20-lot clean 2X/3X/4X composite wave under the realistic/portfolio-component gate."""
    ta_id = ta_id.upper()
    rkey = {
        "TA_CF_PC": "c01_cf_pc",
        "TA_CF_UNC1": "c01_cf_unc1",
        "TA_OTHER_FIX": "c01_other_fix",
    }.get(ta_id.upper(), "c01_fix")
    slug_prefix = f"{ta_id.lower().replace('_', '')}-"
    comp_dir = ROOT_DIR / "scratch" / "ta_waves" / "components"
    se_dirs = [ROOT_DIR / "scratch" / "ta_waves" / f"harvest_se_{w:02d}" for w in range(1, 13)]
    account_map = _filter_account_map(symbols)
    if not account_map:
        raise ValueError(f"No valid symbols matched --symbols={symbols!r}")

    def _push_one(item: Tuple[int, str, str]) -> Optional[Dict[str, Any]]:
        iid, sym, _ = item
        cp = comp_dir / f"{sym}_components.json"
        comps = [
            c for c in (json.loads(cp.read_text(encoding="utf-8")) if cp.exists() else [])
            if c.get("family") in FAMILY_NAMES and "disc_ts" in c and float(c.get("target_risk_usd", 0.0)) <= 0.0
        ]
        seen = {c.get("candidate_id") for c in comps}
        for hdir in se_dirs:
            if not hdir.exists():
                continue
            tag = hdir.name.replace("harvest_", "")
            rp = hdir / sym / f"{sym.lower()}_{tag}_report.json"
            if not rp.exists():
                continue
            rep = json.loads(rp.read_text(encoding="utf-8"))
            for c in rep.get("top_positive_components", []):
                if c.get("family") in FAMILY_NAMES and "disc_ts" in c and float(c.get("target_risk_usd", 0.0)) <= 0.0 and c.get("candidate_id") not in seen:
                    seen.add(c.get("candidate_id"))
                    comps.append(c)
        if len(comps) < 2:
            print(f"[{ta_id} SKIP {sym}] only {len(comps)} fixed-lot components", flush=True)
            return None
        code = _build_compose_fix_code(sym, ta_id, rkey, comps)
        return _push_cpu_kernel_with_fallback(iid, sym, ta_id, slug_prefix, code, f"C_FIX PUSH comps={len(comps)}")

    dispatched, errors = _run_push_pool(account_map, _push_one)
    if dispatched or (not errors and not _parse_symbols(symbols)):
        _save_dispatch_manifest(ta_id, dispatched, symbols=symbols)
    if errors:
        raise RuntimeError("; ".join(f"{sym}: {exc}" for sym, exc in errors))


def _collect_dispatched_comp_keys(sym: str) -> List[str]:
    """Collects already-evaluated composite candidate IDs and component-set keys from harvested reports."""
    keys = set()
    waves_dir = ROOT_DIR / "scratch" / "ta_waves"
    if not waves_dir.exists():
        return []
    sym_u = sym.strip().upper()
    for hdir in sorted(waves_dir.glob("harvest_*")):
        sym_dir = hdir / sym_u
        if not sym_dir.is_dir():
            continue
        for rp in sorted(sym_dir.glob("*_report.json")):
            try:
                rep = json.loads(rp.read_text(encoding="utf-8"))
            except Exception:
                continue
            for f in rep.get("finalists", []) or []:
                if not isinstance(f, dict):
                    continue
                cid = str(f.get("candidate_id") or "").strip()
                if cid:
                    keys.add(cid)
                f_comps = f.get("components") or []
                if isinstance(f_comps, list) and f_comps:
                    comp_key = "|".join(
                        sorted(str(c.get("candidate_id", "")) for c in f_comps if isinstance(c, dict))
                    )
                    if comp_key.strip("|"):
                        keys.add(comp_key)
    return sorted(keys)


def _build_compose_rn3_code(
    sym: str,
    ta_id: str,
    rkey: str,
    target_risk_usd: float,
    comps: List[Dict[str, Any]],
) -> str:
    """Renders the Kaggle kernel script for push_compose_rn3 waves."""
    cjson = json.dumps(comps)
    max_finalists = "16" if ta_id in ("TA_FRESH_C3", "TA_FRESH_C4", "TA_FRESH_C5", "TA_OTHER_C1", "TA_OTHER_C2", "TA_OTHER_C3", "TA_OTHER_NT1", "TA_OTHER_NT2", "TA_U10_C1", "TA_U10_NT1") else "10"
    code = (
        COMPOSE_WAVE_TEMPLATE
        .replace("TA_24 Composite Wave", f"{ta_id} Realistic ATR-Norm Composite Wave")
        .replace('"--family", "C01",', f'"--family", "{ta_id}",')
        .replace('"--max-holdout-finalists", "6",', f'"--max-holdout-finalists", "{max_finalists}",')
        .replace(
            '"--out-dir", "/kaggle/working",',
            f'"--target-risk-usd", "{float(target_risk_usd)}",\n        "--report-key", "{rkey}",\n        "--out-dir", "/kaggle/working",',
        )
        .replace("__SYMBOL__", sym)
        .replace("__IID__", "__IID_RUNTIME__")
        .replace("__COMPONENTS_JSON_REPR__", repr(cjson))
    )
    if ta_id in ("TA_FRESH_C1", "TA_FRESH_C2", "TA_FRESH_C3", "TA_FRESH_C4", "TA_FRESH_C5", "TA_OTHER_C1", "TA_OTHER_C2", "TA_OTHER_C3", "TA_U10_C1", "TA_U10_NT1"):
        code = _inject_excl_comp_keys(code, sym)
    return code


def push_compose_rn3(target_risk_usd: float = 68.0, ta_id: str = "TA_RN3", symbols: str = "") -> None:
    ta_id = ta_id.upper()
    comp_rn_dir = ROOT_DIR / "scratch" / "ta_waves" / "components_rn"
    comp_rn_dir.mkdir(parents=True, exist_ok=True)
    comp_leg_dir = ROOT_DIR / "scratch" / "ta_waves" / "components"
    rkey = {
        "TA_RN5": "c01_rn5",
        "TA_RN6": "c01_rn6",
        "TA_RN7": "c01_rn7",
        "TA_RN8": "c01_rn8",
        "TA_RN9": "c01_rn9",
        "TA_RN10": "c01_rn10",
        "TA_RN11": "c01_rn11",
        "TA_UNCERT_C1": "c01_unc1",
        "TA_CF_UNC1": "c01_cf_unc1",
        "TA_SWMR_C1": "c01_swmr1",
        "TA_SWMR_C2": "c01_swmr2",
        "TA_M180_C1": "c01_m180_1",
        "TA_C2X_ALL": "c01_2x_all",
        "TA_C2X_ONLY": "c01_2x_only",
        "TA_RN12": "c01_rn12",
        "TA_FRESH_C1": "c01_fresh1",
        "TA_FRESH_C2": "c01_2x_only_f2",
        "TA_FRESH_C3": "c01_fresh3",
        "TA_FRESH_C4": "c01_fresh4",
        "TA_FRESH_C5": "c01_pool_b5",
        "TA_OTHER_C1": "c01_other1",
        "TA_OTHER_C2": "c01_pool_b_o2",
        "TA_OTHER_C3": "c01_pool_c_o3",
        "TA_OTHER_NT1": "c01_notrail_a",
        "TA_OTHER_NT2": "c01_notrail_b",
        "TA_U10_C1": "c01_u10_trail",
        "TA_U10_NT1": "c01_notrail_u10",
    }.get(ta_id, "c01_rn_real")
    slug_prefix = f"{ta_id.lower().replace('_', '')}-"
    account_map = _filter_account_map(symbols)
    if not account_map:
        raise ValueError(f"No valid symbols matched --symbols={symbols!r}")

    def _push_one(item: Tuple[int, str, str]) -> Optional[Dict[str, Any]]:
        iid, sym, _ = item
        rp = comp_rn_dir / f"{sym}_components.json"
        lp = comp_leg_dir / f"{sym}_components.json"
        comps = [c for c in (json.loads(rp.read_text(encoding="utf-8")) if rp.exists() else []) if c.get("family") in FAMILY_NAMES and "disc_ts" in c]
        seen = {c.get("candidate_id") for c in comps}
        if lp.exists():
            for c in json.loads(lp.read_text(encoding="utf-8")):
                if c.get("family") in FAMILY_NAMES and "disc_ts" in c and c.get("candidate_id") not in seen:
                    seen.add(c.get("candidate_id"))
                    comps.append(c)
        if comps:
            rp.write_text(json.dumps(comps, indent=2), encoding="utf-8")
        if ta_id == "TA_RN7":
            fresh_waves = {"SE_01", "TA_01", "TA_03", "TA_06", "TA_17", "TA_MF1", "TA_MF2", "TA_MF3", "TA_RN4", "TA_W2_DIR"}
            fresh_comps = [c for c in comps if c.get("source_wave") in fresh_waves]
            if len(fresh_comps) >= 4:
                comps = fresh_comps
        elif ta_id == "TA_SWMR_C1":
            comps = [
                c for c in comps
                if int(c.get("tf", 0)) >= 120 and (
                    str(c.get("family", "")).startswith(("MR_", "SW_", "SE_"))
                    or c.get("family") in ("TA_01", "TA_12", "TA_14", "TA_15", "TA_17", "TA_22")
                )
            ]
        elif ta_id == "TA_SWMR_C2":
            comps = [
                c for c in comps
                if int(c.get("tf", 0)) >= 120 and (
                    str(c.get("family", "")).startswith(("MX_", "CX_", "SX_", "MR_", "SW_", "SE_"))
                    or c.get("family") in ("TA_01", "TA_12", "TA_14", "TA_15", "TA_17", "TA_22")
                )
            ]
        elif ta_id == "TA_M180_C1":
            m180_nr = [c for c in comps if int(c.get("tf", 0)) >= 180 and c.get("disc_tier", "REJECTED") != "REJECTED"]
            if len(m180_nr) >= 4:
                comps = m180_nr
            else:
                m180_all = [c for c in comps if int(c.get("tf", 0)) >= 180]
                comps = m180_all if len(m180_all) >= 3 else [c for c in comps if int(c.get("tf", 0)) >= 120]
        elif ta_id in ("TA_C2X_ALL", "TA_C2X_ONLY", "TA_FRESH_C1", "TA_FRESH_C2"):
            nr_c = [c for c in comps if int(c.get("tf", 0)) >= 120 and c.get("disc_tier", "REJECTED") != "REJECTED"]
            if len(nr_c) >= 4:
                comps = nr_c
            else:
                tf120_c = [c for c in comps if int(c.get("tf", 0)) >= 120]
                if len(tf120_c) >= 3:
                    comps = tf120_c
        elif ta_id in ("TA_FRESH_C3", "TA_FRESH_C4", "TA_FRESH_C5", "TA_OTHER_C1", "TA_OTHER_C2", "TA_OTHER_C3", "TA_U10_C1"):
            min_tf = 30 if ta_id == "TA_FRESH_C5" else 45
            nr_c = [c for c in comps if int(c.get("tf", 0)) >= min_tf and c.get("disc_tier", "REJECTED") != "REJECTED"]
            if len(nr_c) >= 8:
                comps = nr_c
            else:
                tf_c = [c for c in comps if int(c.get("tf", 0)) >= min_tf]
                if len(tf_c) >= 4:
                    comps = tf_c
        elif ta_id in ("TA_OTHER_NT1", "TA_OTHER_NT2", "TA_U10_NT1"):
            nr_c = [c for c in comps if int(c.get("tf", 0)) >= 30 and c.get("disc_tier", "REJECTED") != "REJECTED"]
            if len(nr_c) >= 36:
                comps = nr_c
            else:
                tf_c = [c for c in comps if int(c.get("tf", 0)) >= 30]
                if len(tf_c) >= 4:
                    comps = tf_c
        if len(comps) < 2:
            print(f"[{ta_id} SKIP {sym}] only {len(comps)} supported components", flush=True)
            return None
        code = _build_compose_rn3_code(sym, ta_id, rkey, float(target_risk_usd), comps)
        return _push_cpu_kernel_with_fallback(iid, sym, ta_id, slug_prefix, code, f"COMPOSE PUSH comps={len(comps)}")

    dispatched, errors = _run_push_pool(account_map, _push_one)
    if dispatched or (not errors and not _parse_symbols(symbols)):
        _save_dispatch_manifest(ta_id, dispatched, symbols=symbols)
    if errors:
        raise RuntimeError("; ".join(f"{sym}: {exc}" for sym, exc in errors))


def push_compose_v2_wave(target_risk_usd: float = 0.0, ta_id: str = "TA_CV2_RN1") -> None:
    """Dispatches Composite V2 (2X-5X + surgical meta) across all 14 pairs on fixed-lot or ATR-norm pools."""
    ta_id = ta_id.upper()
    is_rn = float(target_risk_usd) > 0.0
    rkey = "c01_v2_rn1" if is_rn else "c01_v2_fix"
    if ta_id not in ("TA_CV2_RN1", "TA_CV2_FIX"):
        rkey = ta_id.lower()
    slug_prefix = f"{ta_id.lower().replace('_', '')}-"
    comp_rn_dir = ROOT_DIR / "scratch" / "ta_waves" / "components_rn"
    comp_leg_dir = ROOT_DIR / "scratch" / "ta_waves" / "components"
    se_dirs = [ROOT_DIR / "scratch" / "ta_waves" / f"harvest_se_{w:02d}" for w in range(1, 13)]

    def _push_one(item: Tuple[int, str, str]) -> Optional[Dict[str, Any]]:
        iid, sym, _ = item
        if is_rn:
            rp = comp_rn_dir / f"{sym}_components.json"
            lp = comp_leg_dir / f"{sym}_components.json"
            comps = [c for c in (json.loads(rp.read_text(encoding="utf-8")) if rp.exists() else []) if c.get("family") in FAMILY_NAMES and "disc_ts" in c]
            seen = {c.get("candidate_id") for c in comps}
            if lp.exists():
                for c in json.loads(lp.read_text(encoding="utf-8")):
                    if c.get("family") in FAMILY_NAMES and "disc_ts" in c and c.get("candidate_id") not in seen:
                        seen.add(c.get("candidate_id"))
                        comps.append(c)
            if comps:
                comp_rn_dir.mkdir(parents=True, exist_ok=True)
                rp.write_text(json.dumps(comps, indent=2), encoding="utf-8")
        else:
            cp = comp_leg_dir / f"{sym}_components.json"
            comps = [
                c for c in (json.loads(cp.read_text(encoding="utf-8")) if cp.exists() else [])
                if c.get("family") in FAMILY_NAMES and "disc_ts" in c and float(c.get("target_risk_usd", 0.0)) <= 0.0
            ]
            seen = {c.get("candidate_id") for c in comps}
            for hdir in se_dirs:
                if not hdir.exists():
                    continue
                tag = hdir.name.replace("harvest_", "")
                rp = hdir / sym / f"{sym.lower()}_{tag}_report.json"
                if not rp.exists():
                    continue
                rep = json.loads(rp.read_text(encoding="utf-8"))
                for c in rep.get("top_positive_components", []):
                    if c.get("family") in FAMILY_NAMES and "disc_ts" in c and float(c.get("target_risk_usd", 0.0)) <= 0.0 and c.get("candidate_id") not in seen:
                        seen.add(c.get("candidate_id"))
                        comps.append(c)
        if len(comps) < 2:
            print(f"[{ta_id} SKIP {sym}] only {len(comps)} components", flush=True)
            return None
        cjson = json.dumps(comps)
        extra_args = (
            f'"--target-risk-usd", "{float(target_risk_usd)}",\n        "--report-key", "{rkey}",\n        "--out-dir", "/kaggle/working",'
            if is_rn else f'"--report-key", "{rkey}",\n        "--out-dir", "/kaggle/working",'
        )
        code = (
            COMPOSE_WAVE_TEMPLATE
            .replace("TA_24 Composite Wave", f"{ta_id} Composite V2 Wave")
            .replace('"--family", "C01",', f'"--family", "{ta_id}",')
            .replace('"--compose",', '"--compose-v2",')
            .replace('"--max-holdout-finalists", "6",', '"--max-holdout-finalists", "10",')
            .replace('"--out-dir", "/kaggle/working",', extra_args)
            .replace("__SYMBOL__", sym)
            .replace("__IID__", "__IID_RUNTIME__")
            .replace("__COMPONENTS_JSON_REPR__", repr(cjson))
        )
        return _push_cpu_kernel_with_fallback(iid, sym, ta_id, slug_prefix, code, f"CV2 PUSH comps={len(comps)}")

    with ThreadPoolExecutor(max_workers=10) as pool:
        dispatched = [r for r in pool.map(_push_one, SYMBOL_ACCOUNT_MAP) if r is not None]
    p = _manifest_path(ta_id)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(dispatched, indent=2), encoding="utf-8")


def build_legacy_val() -> None:
    """Extracts the 4 older causal strategies from git commit d08694a and builds RAW + ATR-norm variants."""
    import subprocess
    from ta_edge_sop.ta_core import smoke_test_rendered_strategy

    out_dir = ROOT_DIR / "scratch" / "ta_waves" / "leg_val"
    out_dir.mkdir(parents=True, exist_ok=True)
    specs = [
        ("AUDCAD", "v5.0/strategy_01_audcad_h4_bb_ema_mr.py", "AUDCAD_LEG01_H4_BB_MR", "LEG_01", "H4_BB_EMA_MR", 240),
        ("EURUSD", "v5.0/strategy_02_eurusd_daily_pivot_ny.py", "EURUSD_LEG02_DAILY_PIVOT_NY", "LEG_02", "DAILY_PIVOT_NY", 15),
        ("GBPJPY", "v5.0/strategy_03_gbpjpy_h4_sqz_brk.py", "GBPJPY_LEG03_H4_SQZ_BRK", "LEG_03", "H4_SQZ_BRK", 240),
        ("USDCAD", "v5.0/strategy_04_usdcad_pdhl_sweep_ldn.py", "USDCAD_LEG04_PDHL_SWEEP_LDN", "LEG_04", "PDHL_SWEEP_LDN", 15),
    ]
    rn_tail = (
        "\n\n# --- ATR-Normalized Sizing Wrapper ($78 risk, 0.04-0.50 lot) ---\n"
        "from tick_engine.core.config import PIP_VALUES_USD as _LEG_PV\n"
        "Strategy.sizing_mode = 'atr_norm'\n"
        "Strategy.target_risk_usd = 78.0\n"
        "Strategy.min_lot = 0.04\n"
        "Strategy.max_lot = 0.50\n"
        "def _leg_compute_lots(self, sl_pips: float) -> float:\n"
        "    pv = float(_LEG_PV.get(getattr(self, 'symbol', '').upper(), 10.0))\n"
        "    return float(np.round(np.clip(self.target_risk_usd / (max(float(sl_pips), 5.0) * pv), self.min_lot, self.max_lot), 2))\n"
        "Strategy.compute_lots = _leg_compute_lots\n"
    )
    for sym, rel, base_cid, fam, fam_name, tf_min in specs:
        raw_code = subprocess.check_output(["git", "show", f"d08694a:{rel}"], cwd=ROOT_DIR, text=True)
        raw_code = raw_code.replace("Path(__file__).resolve()", 'Path(globals().get("__file__", ".")).resolve()')
        rn_code = raw_code + rn_tail
        cands = [
            {
                "candidate_id": f"{base_cid}_RAW",
                "symbol": sym,
                "family": fam,
                "family_name": fam_name,
                "tf": tf_min,
                "params": {"source": f"d08694a:{rel}", "sizing_mode": "fixed_lot"},
                "sizing_mode": "fixed_lot",
                "target_risk_usd": 0.0,
                "require_w211_oos": True,
                "code_str": raw_code,
            },
            {
                "candidate_id": f"{base_cid}_RN",
                "symbol": sym,
                "family": fam,
                "family_name": fam_name,
                "tf": tf_min,
                "params": {"source": f"d08694a:{rel}", "sizing_mode": "atr_norm", "target_risk_usd": 78.0},
                "sizing_mode": "atr_norm",
                "target_risk_usd": 78.0,
                "require_w211_oos": True,
                "code_str": rn_code,
            },
        ]
        for c in cands:
            sm = smoke_test_rendered_strategy(c["code_str"], symbol=sym)
            assert sm["ok"] and sm["violations"] == 0, f"Gate-0 failed on {c['candidate_id']}: {sm}"
            print(f"[LEG VAL SMOKE OK] {c['candidate_id']} -> {sm}", flush=True)
        (out_dir / f"{sym}_cands.json").write_text(json.dumps(cands, indent=2), encoding="utf-8")


def push_legacy_val(ta_id: str = "TA_LEG_VAL") -> None:
    cand_dir = ROOT_DIR / "scratch" / "ta_waves" / "leg_val"
    sym_map = {sym: iid for iid, sym, _ in SYMBOL_ACCOUNT_MAP}
    dispatched: List[Dict[str, Any]] = []
    for sym in ("AUDCAD", "EURUSD", "GBPJPY", "USDCAD"):
        iid = sym_map[sym]
        cp = cand_dir / f"{sym}_cands.json"
        cands = json.loads(cp.read_text(encoding="utf-8"))
        sjson = json.dumps(cands)
        info = get_instance_info(iid)
        user = str(info["username"])
        slug = _wave_slug(user, sym)
        kdir = ROOT_DIR / "scratch" / "ta_waves" / f"k_{sym.lower()}_k{iid}"
        kdir.mkdir(parents=True, exist_ok=True)
        py_name = f"wave_{sym.lower()}.py"
        code = (
            SURGICAL_WAVE_TEMPLATE
            .replace("--surgical-seeds-file", "--eval-code-file")
            .replace("__TA_ID__", ta_id)
            .replace("__SYMBOL__", sym)
            .replace("__IID__", str(iid))
            .replace("__SEEDS_JSON_REPR__", repr(sjson))
        )
        (kdir / py_name).write_text(code, encoding="utf-8")
        meta = {
            "id": slug,
            "title": f"TRD 10YR Wave {sym}",
            "code_file": py_name,
            "language": "python",
            "kernel_type": "script",
            "is_private": True,
            "enable_gpu": False,
            "enable_tpu": False,
            "enable_internet": False,
            "dataset_sources": get_10yr_datasets(iid, include_code_sync=True, include_disc_m15=False, symbols=[sym]),
            "competition_sources": [],
            "kernel_sources": [],
        }
        (kdir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        res = run_kaggle_cli(iid, ["kernels", "push", "-p", str(kdir)], check=False, capture_output=True)
        out = (res.stdout or res.stderr or "").strip()
        ok = (res.returncode == 0) and ("kernel push error" not in out.lower()) and ("error:" not in out.lower())
        print(f"[LEG VAL PUSH K{iid} {ta_id} {sym}] cands={len(cands)} ok={ok} | {out}", flush=True)
        dispatched.append({"iid": iid, "symbol": sym, "ta_id": ta_id, "accel": "cpu", "slug": slug})
    p = _manifest_path(ta_id)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(dispatched, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="14-Symbol Parallel TA/PA Wave Dispatcher & Harvester.")
    parser.add_argument("--ta-id", default="TA_01")
    parser.add_argument("--families", default="")
    parser.add_argument("--timeframes", default="15,30,45,60,120,180,240")
    parser.add_argument("--symbols", default="", help="Optional comma-separated symbols filter (e.g. GBPUSD,AUDUSD)")
    parser.add_argument("--cpu-only", action="store_true")
    parser.add_argument("--push", action="store_true")
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--harvest", action="store_true")
    parser.add_argument("--compose-all", action="store_true")
    parser.add_argument("--build-r2-seeds", action="store_true")
    parser.add_argument("--push-r2-surgical", action="store_true")
    parser.add_argument("--push-compose-v2", action="store_true")
    parser.add_argument("--push-compose-triad", action="store_true")
    parser.add_argument("--push-m10-hf", action="store_true")
    parser.add_argument("--target-risk-usd", type=float, default=0.0)
    parser.add_argument("--build-rn-seeds", action="store_true")
    parser.add_argument("--push-rn-surgical", action="store_true")
    parser.add_argument("--compose-rn", action="store_true")
    parser.add_argument("--build-w1-direct", action="store_true")
    parser.add_argument("--fresh-only", action="store_true")
    parser.add_argument("--push-w1-direct", action="store_true")
    parser.add_argument("--compose-rn3", action="store_true")
    parser.add_argument("--compose-fix", action="store_true")
    parser.add_argument("--compose-v2-rn", action="store_true")
    parser.add_argument("--compose-v2-fix", action="store_true")
    parser.add_argument("--build-legacy-val", action="store_true")
    parser.add_argument("--push-legacy-val", action="store_true")
    args = parser.parse_args()

    if args.build_legacy_val:
        build_legacy_val()
        return
    if args.push_legacy_val:
        push_legacy_val("TA_LEG_VAL")
        return

    if args.build_r2_seeds:
        build_r2_seeds()
        return
    if args.build_rn_seeds:
        build_rn_seeds(symbols=args.symbols.strip(), fresh_only=bool(args.fresh_only))
        return
    if args.build_w1_direct:
        build_w1_direct(fresh_only=bool(args.fresh_only))
        return
    if args.push_w1_direct:
        tid = args.ta_id.upper() if args.ta_id.upper() != "TA_01" else "TA_W1_DIR"
        push_w1_direct(tid, symbols=args.symbols.strip())
        return
    if args.push_r2_surgical:
        push_r2_surgical("TA_R2", m10_only=False)
        return
    if args.push_rn_surgical:
        tid = args.ta_id.upper() if args.ta_id.upper() != "TA_01" else "TA_RN1"
        push_rn_surgical(tid, target_risk_usd=(float(args.target_risk_usd) or 78.0), symbols=args.symbols.strip())
        return
    if args.compose_rn:
        push_compose_rn(target_risk_usd=(float(args.target_risk_usd) or 68.0))
        return
    if args.compose_fix:
        tid = args.ta_id.upper() if args.ta_id.upper() != "TA_01" else "TA_C_FIX"
        push_compose_fix(tid, symbols=args.symbols.strip())
        return
    if args.compose_rn3:
        tid = args.ta_id.upper() if args.ta_id.upper() != "TA_01" else "TA_RN3"
        push_compose_rn3(target_risk_usd=(float(args.target_risk_usd) or 68.0), ta_id=tid, symbols=args.symbols.strip())
        return
    if args.compose_v2_rn:
        tid = args.ta_id.upper() if args.ta_id.upper() != "TA_01" else "TA_CV2_RN1"
        push_compose_v2_wave(target_risk_usd=(float(args.target_risk_usd) or 72.0), ta_id=tid)
        return
    if args.compose_v2_fix:
        tid = args.ta_id.upper() if args.ta_id.upper() != "TA_01" else "TA_CV2_FIX"
        push_compose_v2_wave(target_risk_usd=0.0, ta_id=tid)
        return
    if args.push_compose_v2:
        push_compose_v2()
        return
    if args.push_compose_triad:
        push_compose_triad()
        return
    if args.push_m10_hf:
        push_r2_surgical("TA_26", m10_only=True)
        return
    if args.compose_all:
        compose_all_wave()
        return
    if args.push:
        push_wave(args.ta_id, target_risk_usd=float(args.target_risk_usd), families=args.families.strip(), timeframes=args.timeframes.strip(), cpu_only=bool(args.cpu_only), symbols=args.symbols.strip())
    if args.status:
        status_wave(args.ta_id, symbols=args.symbols.strip())
    if args.harvest:
        harvest_wave(args.ta_id, symbols=args.symbols.strip())
    if not (args.push or args.status or args.harvest):
        status_wave(args.ta_id, symbols=args.symbols.strip())


if __name__ == "__main__":
    main()
