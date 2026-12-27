#!/usr/bin/env python3
"""
Wave 4 K1 Overnight Expansion Dispatcher & Harvester
(`scripts/dispatch_k1_wave4_overnight.py`)
=====================================================
Builds, dry-tests, pushes, monitors, and harvests 3 parallel Wave 4 Kaggle
jobs on FREE `K1` (`devchaudharyyyy`) slots (`1 GPU + 1 CPU + 1 TPU`), strictly
leaving `slot3_gpu2_dji30_deep` untouched:

  1. K1 GPU#1 (`w4_gpu1_macro_fx_all5`): `devchaudharyyyy/trd-k1-w4-macro-fx-all5`
     Runs `new5_macro_fx_miner.py` (`MFX_01..MFX_08` across `EURGBP,EURCHF,GBPNZD,AUDNZD,NZDCHF`
     driven by `XAUUSD,SPXUSD,DJI30,UKXGBP,FRXEUR`).
  2. K1 CPU   (`w4_cpu_dji30_cash_ltf`): `devchaudharyyyy/trd-k1-w4-dji30-cash-ltf`
     Runs `dji30_cash_session_miner.py` (`DJC_01..DJC_08` on `DJI30` `M15,M30,M45`).
  3. K1 TPU   (`w4_tpu_dji30_tick_micro`): `devchaudharyyyy/trd-k1-w4-dji30-tick-micro`
     Runs `dji30_tick_micro_miner.py` (`MS_01..MS_12` + composites on `DJI30` `M30..M240`).

Guardrails:
  - Strictly `K1` only (`devchaudharyyyy`), `"is_private": true`, `"enable_internet": false`.
  - Zero references to forbidden symbols in pushed kernels.
  - Only promotes Dual-Era Holdout `CERTIFIED_TIERS` strategies with `comb_ann >= 5.00%`.

Usage:
  .venv\\Scripts\\python.exe -u scripts/dispatch_k1_wave4_overnight.py --dry-run
  .venv\\Scripts\\python.exe -u scripts/dispatch_k1_wave4_overnight.py --push --skip-sync
  .venv\\Scripts\\python.exe -u scripts/dispatch_k1_wave4_overnight.py --status
  .venv\\Scripts\\python.exe -u scripts/dispatch_k1_wave4_overnight.py --harvest
"""
from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import ast
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelSessionStatusRequest  # noqa: E402
from ta_edge_sop.kaggle_accounts import (  # noqa: E402
    CODE_SYNC_SLUG,
    build_kaggle_client,
    get_instance_info,
    run_kaggle_cli,
)
from ta_edge_sop.lib.kaggle_wave import sync_all_accounts  # noqa: E402
from ta_edge_sop.ta_core import CERTIFIED_TIERS  # noqa: E402

K1_IID = 1
WORK_ROOT = ROOT_DIR / "scratch" / "k1_wave4_overnight"
MANIFEST_PATH = WORK_ROOT / "manifest.json"
HARVEST_DIR = WORK_ROOT / "harvest"
V52_WAVE_REPORTS_DIR = ROOT_DIR / "v5.2" / "wave_reports"
V52_STRATEGIES_DIR = ROOT_DIR / "v5.2" / "strategies"

ALLOWED_MOUNT_SYMBOLS: Tuple[str, ...] = (
    "EURGBP", "EURCHF", "AUDNZD", "GBPNZD", "NZDCHF",
    "XAUUSD", "SPXUSD", "DJI30", "UKXGBP", "FRXEUR",
)
FORBIDDEN_SYMBOLS: Tuple[str, ...] = (
    "USDJPY", "USATECHIDXUSD", "NSXUSD", "AUDCAD", "EURNZD", "GBPCHF", "NZDCAD",
)

KERNEL_BOOTSTRAP = r'''#!/usr/bin/env python3
"""TRD K1 Wave 4 Overnight Kernel: __SLOT_ID__ (__ACCEL__)"""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["PYTHONUNBUFFERED"] = "1"

import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

ALLOWED_SYMS = {
    "EURGBP", "EURCHF", "AUDNZD", "GBPNZD", "NZDCHF",
    "XAUUSD", "SPXUSD", "DJI30", "UKXGBP", "FRXEUR",
}
WORK_OUT = Path("/kaggle/working")
SOFT_BUDGET_SEC = __SOFT_BUDGET_SEC__


def _locate_code_sync(k_in: Path) -> Path:
    for marker in ("new5_macro_fx_miner.py", "dji30_cash_session_miner.py", "dji30_tick_micro_miner.py"):
        for p in sorted(k_in.rglob(marker)):
            if p.is_file() and p.parent.name == "four_frontiers":
                return p.parent.parent.parent
    raise FileNotFoundError("Could not find Wave 4 miner repo under /kaggle/input code-sync")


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


def _bootstrap_repo_and_mounts() -> tuple:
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


def main() -> None:
    t0 = time.time()
    WORK_OUT.mkdir(parents=True, exist_ok=True)
    work_repo, _ticks_root, _m15_root, env = _bootstrap_repo_and_mounts()
    cmd = [sys.executable, "-u", "__SCRIPT_REL__", *__CLI_ARGS__]
    progress = []
    print(f"\n>>> [W4 START __SLOT_ID__] budget={SOFT_BUDGET_SEC}s | cmd={' '.join(str(x) for x in cmd)}", flush=True)
    rc = -1
    try:
        res = subprocess.run(cmd, env=env, check=False)
        rc = int(res.returncode)
    except Exception as exc:
        print(f"<<< [W4 EXC __SLOT_ID__]: {exc}", flush=True)
    dur = round(time.time() - t0, 1)
    status = "OK" if rc == 0 else f"ERR_{rc}"
    progress.append({"slot": "__SLOT_ID__", "status": status, "rc": rc, "dur_s": dur})
    (WORK_OUT / "slot_progress.json").write_text(json.dumps({"steps": progress}, indent=2), encoding="utf-8")
    print(f"<<< [W4 DONE __SLOT_ID__] status={status} dur={dur}s", flush=True)
    if rc != 0:
        sys.exit(rc)


if __name__ == "__main__":
    main()
'''


def _slot_specs() -> List[Dict[str, Any]]:
    user = str(get_instance_info(K1_IID)["username"]).strip()
    return [
        {
            "slot": "w4_gpu1_macro_fx_all5",
            "accel": "gpu",
            "soft_budget_sec": 37800,
            "slug": f"{user}/trd-k1-w4-macro-fx-all5",
            "title": "TRD K1 W4 Macro FX All5",
            "datasets": [
                "devchaudharyyy2/trd-10yr-ticks-shard-2v2",
                "roboloxo/trd-10yr-fx-gbpnzd",
                "devchaudharyyy2/trd-10yr-fx-nzdchf",
                "devchaudharyyy2/trd-10yr-macro-xauusd",
                "devchaudharyyy2/trd-10yr-macro-spxusd",
                "devchaudharyyy2/trd-10yr-macro-dji30",
                "devchaudharyyy2/trd-10yr-macro-ukxgbp",
                "devchaudharyyy2/trd-10yr-macro-frxeur",
                f"{user}/{CODE_SYNC_SLUG}",
            ],
            "script_rel": "ta_edge_sop/four_frontiers/new5_macro_fx_miner.py",
            "cli_args": [
                "--symbols", "EURGBP,EURCHF,GBPNZD,AUDNZD,NZDCHF",
                "--workers", "4",
                "--max-holdout-finalists", "16",
                "--strat-dir", "/tmp/repo/v5.2/strategies",
                "--out-dir", "/kaggle/working",
            ],
        },
        {
            "slot": "w4_cpu_dji30_cash_ltf",
            "accel": "cpu",
            "soft_budget_sec": 37800,
            "slug": f"{user}/trd-k1-w4-dji30-cash-ltf",
            "title": "TRD K1 W4 DJI30 Cash LTF",
            "datasets": [
                "devchaudharyyy2/trd-10yr-macro-dji30",
                f"{user}/{CODE_SYNC_SLUG}",
            ],
            "script_rel": "ta_edge_sop/four_frontiers/dji30_cash_session_miner.py",
            "cli_args": [
                "--input-root", "/kaggle/input",
                "--timeframes", "15,30,45",
                "--workers", "4",
                "--max-holdout-finalists", "20",
                "--strat-dir", "/tmp/repo/v5.2/strategies",
                "--out-dir", "/kaggle/working",
            ],
        },
        {
            "slot": "w4_tpu_dji30_tick_micro",
            "accel": "tpu",
            "soft_budget_sec": 25200,
            "slug": f"{user}/trd-k1-w4-dji30-tick-micro",
            "title": "TRD K1 W4 DJI30 Tick Micro",
            "datasets": [
                "devchaudharyyy2/trd-10yr-macro-dji30",
                f"{user}/{CODE_SYNC_SLUG}",
            ],
            "script_rel": "ta_edge_sop/four_frontiers/dji30_tick_micro_miner.py",
            "cli_args": [
                "--input-root", "/kaggle/input",
                "--timeframes", "30,60,120,180,240",
                "--workers", "4",
                "--max-holdout-finalists", "20",
                "--strat-dir", "/tmp/repo/v5.2/strategies",
                "--out-dir", "/kaggle/working",
            ],
        },
    ]


def build_slot_configs(slot_filter: Optional[List[str]] = None) -> List[Dict[str, Any]]:
    specs = _slot_specs()
    if slot_filter:
        wanted = {s.strip() for s in slot_filter if s.strip()}
        specs = [sp for sp in specs if sp["slot"] in wanted]
        if not specs:
            raise ValueError(f"No Wave 4 slots matched filter {sorted(wanted)}")

    out: List[Dict[str, Any]] = []
    for sp in specs:
        code = (
            KERNEL_BOOTSTRAP
            .replace("__SLOT_ID__", sp["slot"])
            .replace("__ACCEL__", sp["accel"].upper())
            .replace("__SOFT_BUDGET_SEC__", str(int(sp["soft_budget_sec"])))
            .replace("__SCRIPT_REL__", sp["script_rel"])
            .replace("__CLI_ARGS__", repr(sp["cli_args"]))
        )
        out.append({
            **sp,
            "code": code,
        })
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
        (kdir / "run_w4.py").write_text(code, encoding="utf-8")

        acc = s["accel"].lower()
        meta = {
            "id": s["slug"],
            "title": s["title"],
            "code_file": "run_w4.py",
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
        assert meta["id"].startswith("devchaudharyyyy/trd-k1-w4-")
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
    print("=== K1 WAVE 4 OVERNIGHT DRY-RUN ===", flush=True)
    slots = build_slot_configs(slot_filter)
    staged = stage_slots(slots)
    _save_manifest(staged, {"mode": "dry_run"})
    for rec in staged:
        print(
            f"[DRY-RUN OK] {rec['slot']:<26} | accel={rec['accel'].upper():<3} | "
            f"script={rec['script_kb']:>5.1f} KB | ds={len(rec['datasets'])} | {rec['slug']}",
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

    # Preserve previously pushed slots if filtering to a subset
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
            print("  [PACE] Waiting 8s before pushing next Wave 4 K1 slot...", flush=True)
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
    print(f"Pushed {len(staged)} Wave 4 K1 slot(s) cleanly! Manifest -> {MANIFEST_PATH}", flush=True)


def _merge_manifest_rows(existing_by_slot: Dict[str, Dict[str, Any]], updated: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    by_slot = dict(existing_by_slot)
    for row in updated:
        by_slot[row["slot"]] = row
    order = [sp["slot"] for sp in _slot_specs()]
    out = [by_slot[k] for k in order if k in by_slot]
    for k, v in by_slot.items():
        if k not in order:
            out.append(v)
    return out


def cmd_status() -> List[Dict[str, Any]]:
    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(f"Missing manifest: {MANIFEST_PATH}")
    m = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    rows = []
    print("\n=== K1 WAVE 4 OVERNIGHT STATUS ===", flush=True)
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

        slot_short = slot.replace("w4_", "", 1).split("_", 1)[0]
        slot_certs = 0
        slot_reps = 0
        for rp in sorted(dl_dir.rglob("*_report.json")):
            dst_name = f"w4_{slot_short}_{rp.name}" if not rp.name.startswith("w4_") else rp.name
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

    print("\n=== WAVE 4 HARVEST SUMMARY ===", flush=True)
    for row in summary_rows:
        print(f"  {row[0]:<26} | {row[1]:<28} | reports={row[2]} | certified={row[3]}", flush=True)
    print(f"Copied reports -> {V52_WAVE_REPORTS_DIR}: {copied_reports}", flush=True)
    print(f"Newly certified strategies saved to v5.2/strategies/: {len(saved_strategies)}", flush=True)
    for item in saved_strategies:
        print("  +", item, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Wave 4 K1 Overnight Expansion Orchestrator")
    parser.add_argument("--dry-run", action="store_true", help="Stage & verify Wave 4 K1 scripts locally")
    parser.add_argument("--push", action="store_true", help="Sync code to K1 and push Wave 4 slots")
    parser.add_argument("--skip-sync", action="store_true", help="Skip code sync before --push")
    parser.add_argument("--slots", default="", help="Optional comma-separated subset of slot IDs")
    parser.add_argument("--status", action="store_true", help="Check live status of Wave 4 K1 slots")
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
