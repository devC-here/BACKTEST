#!/usr/bin/env python3
"""
Wave 8 K1 4-Slot Alternative FX Methods Orchestrator
(`scripts/dispatch_k1_wave8_fx_methods.py`)
======================================================
Builds, dry-tests, pushes, monitors, and harvests all 4 concurrent `K1`
(`devchaudharyyyy`) Wave 8 slots (`2 GPU + 1 CPU + 1 TPU`) testing Methods
#1, #2, and #3 across the 5 target FX crosses (`EURGBP`, `EURCHF`, `AUDNZD`,
`GBPNZD`, `NZDCHF`):

  1. K1 CPU   (`w8_cpu_fx_wfo_euro_gbp`): `devchaudharyyyy/trd-k1-w8-fx-wfo-euro-gbp`
     Method #1: Strictly causal rolling WFO & regime-switching (`fx_wfo_regime_miner.py`)
     across `{EURGBP, EURCHF, GBPNZD}`.
  2. K1 TPU   (`w8_tpu_fx_wfo_antipodean`): `devchaudharyyyy/trd-k1-w8-fx-wfo-antipodean`
     Method #1: Strictly causal rolling WFO & regime-switching (`fx_wfo_regime_miner.py`)
     across `{AUDNZD, NZDCHF}`.
  3. K1 GPU#1 (`w8_gpu1_fx_tri_leadlag`): `devchaudharyyyy/trd-k1-w8-fx-tri-leadlag`
     Method #2: Fast `M15-H1` independent triangular USD-leg lead-lag & RV
     (`tri_leadlag_fx_miner.py`, `--timeframes 15,30,60`) across all 5 FX crosses.
  4. K1 GPU#2 (`w8_gpu2_fx_daily_weekly_swing`): `devchaudharyyyy/trd-k1-w8-fx-daily-weekly-swing`
     Method #3: NY-close `D1 / H12` + `W1` structural mean reversion & swing
     (`daily_weekly_swing_fx_miner.py`, `--timeframes 720,1440`) across all 5 FX crosses.

Guardrails:
  - Strictly `K1` only (`devchaudharyyyy`), `"is_private": true`, `"enable_internet": false`.
  - Slugs `devchaudharyyyy/trd-k1-w8-*`, `8s` push pacing, transient retry on 429/5xx.
  - Zero forbidden symbols (`USDJPY`, `USATECHIDXUSD`, `NSXUSD`, `AUDCAD`, `EURNZD`,
    `GBPCHF`, `NZDCAD`) anywhere inside generated kernel scripts or harvested files.
  - Per-slot timeframe allow-list enforcement (`{15,30,60}` for Slot 3, `{720,1440}` for
    Slot 4, zero `720`/`1440` leakage on Slots 1-3).
  - Auto-promotes ONLY single-file `CERTIFIED_TIERS` (`comb_ann >= 5.00%`) strategies with
    `rendered_code`/`code_str` into `v5.2/strategies/<SYM>/`.

Usage:
  .venv\\Scripts\\python.exe -u scripts/dispatch_k1_wave8_fx_methods.py --dry-run
  .venv\\Scripts\\python.exe -u scripts/dispatch_k1_wave8_fx_methods.py --push
  .venv\\Scripts\\python.exe -u scripts/dispatch_k1_wave8_fx_methods.py --status
  .venv\\Scripts\\python.exe -u scripts/dispatch_k1_wave8_fx_methods.py --harvest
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
import re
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
PUSH_PACE_SEC = 8.0

WORK_ROOT = ROOT_DIR / "scratch" / "k1_wave8_fx_methods"
MANIFEST_PATH = WORK_ROOT / "manifest.json"
HARVEST_DIR = WORK_ROOT / "harvest"
V52_WAVE_REPORTS_DIR = ROOT_DIR / "v5.2" / "wave_reports"
V52_STRATEGIES_DIR = ROOT_DIR / "v5.2" / "strategies"

FX_EURO_GBP_SYMBOLS: Tuple[str, ...] = ("EURGBP", "EURCHF", "GBPNZD")
FX_ANTIPODEAN_SYMBOLS: Tuple[str, ...] = ("AUDNZD", "NZDCHF")
FX_5_SYMBOLS: Tuple[str, ...] = FX_EURO_GBP_SYMBOLS + FX_ANTIPODEAN_SYMBOLS
FORBIDDEN_SYMBOLS: Tuple[str, ...] = (
    "USDJPY", "USATECHIDXUSD", "NSXUSD", "AUDCAD", "EURNZD", "GBPCHF", "NZDCAD",
)

SLOT_ORDER: Tuple[str, ...] = (
    "w8_cpu_fx_wfo_euro_gbp",
    "w8_tpu_fx_wfo_antipodean",
    "w8_gpu1_fx_tri_leadlag",
    "w8_gpu2_fx_daily_weekly_swing",
)

KERNEL_TEMPLATE = r'''#!/usr/bin/env python3
"""TRD K1 Wave 8 FX Alt Methods Kernel: __SLOT_ID__ (__ACCEL__)"""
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
    "EURUSD", "GBPUSD", "USDCHF", "AUDUSD",
    "EURGBP", "EURCHF", "AUDNZD", "GBPNZD", "NZDCHF",
}
WORK_OUT = Path("/kaggle/working")
SOFT_BUDGET_SEC = __SOFT_BUDGET_SEC__
STEPS = __STEPS_LITERAL__


def _locate_code_sync(k_in: Path) -> Path:
    markers = (
        ("fx_wfo_regime_miner.py", "four_frontiers", 3),
        ("tri_leadlag_fx_miner.py", "four_frontiers", 3),
        ("daily_weekly_swing_fx_miner.py", "four_frontiers", 3),
        ("ta_core.py", "ta_edge_sop", 2),
    )
    for marker, parent_name, levels_up in markers:
        for p in sorted(k_in.rglob(marker)):
            if p.is_file() and p.parent.name == parent_name:
                root = p
                for _ in range(levels_up):
                    root = root.parent
                return root
    raise FileNotFoundError("Could not find trd-10yr-code-sync repo root with Wave 8 miners under /kaggle/input")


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


def _bootstrap_repo_and_mounts() -> dict:
    k_in = Path("/kaggle/input")
    code_src = _locate_code_sync(k_in)
    work_repo = Path("/tmp/repo")
    if work_repo.exists():
        shutil.rmtree(work_repo, ignore_errors=True)
    shutil.copytree(code_src, work_repo)

    ticks_root = Path("/tmp/ticks_10yr")
    ticks_root.mkdir(parents=True, exist_ok=True)
    linked_vaults = set()

    candidate_dirs = []
    seen_dirs = set()
    for era_dir in sorted(k_in.rglob("era_*")):
        if not era_dir.is_dir():
            continue
        sym_dir = era_dir.parent
        if sym_dir not in seen_dirs:
            seen_dirs.add(sym_dir)
            candidate_dirs.append(sym_dir)
    for sp_file in sorted(k_in.rglob("split_10yr_100_100.json")):
        if not sp_file.is_file():
            continue
        sym_dir = sp_file.parent
        if sym_dir not in seen_dirs:
            seen_dirs.add(sym_dir)
            candidate_dirs.append(sym_dir)

    for sym_dir in candidate_dirs:
        has_split = (sym_dir / "split_10yr_100_100.json").is_file()
        era_count = len([d for d in sym_dir.glob("era_*") if d.is_dir()])
        if not has_split and era_count < 2:
            continue
        sym = _infer_symbol(sym_dir)
        if sym and sym in ALLOWED_SYMS and sym not in linked_vaults:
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
    return env


def _run_step(st: dict, env: dict, t0: float, progress: list) -> int:
    name = st["name"]
    elapsed = time.time() - t0
    cutoff = float(st.get("cutoff_sec", SOFT_BUDGET_SEC))
    if not st.get("always_run", False) and elapsed >= cutoff:
        print(f"[SKIP BUDGET] {name} elapsed={elapsed:.0f}s >= cutoff={cutoff:.0f}s", flush=True)
        progress.append({"step": name, "status": "SKIPPED_BUDGET", "rc": 0, "dur_s": 0.0})
        (WORK_OUT / "slot_progress.json").write_text(json.dumps({"steps": progress}, indent=2), encoding="utf-8")
        return 0

    st_t = time.time()
    cmd = st["cmd"]
    print(f"\n>>> [W8 STEP START] {name} | t+{elapsed:.0f}s | cmd={' '.join(str(x) for x in cmd)}", flush=True)
    rc = -1
    try:
        res = subprocess.run([sys.executable, "-u", *cmd], env=env, check=False)
        rc = int(res.returncode)
    except Exception as exc:
        print(f"<<< [W8 STEP EXC] {name}: {exc}", flush=True)

    dur = round(time.time() - st_t, 1)
    status = "OK" if rc == 0 else f"ERR_{rc}"
    print(f"<<< [W8 STEP DONE] {name} status={status} dur={dur}s", flush=True)
    progress.append({"step": name, "status": status, "rc": rc, "dur_s": dur})
    (WORK_OUT / "slot_progress.json").write_text(json.dumps({"steps": progress}, indent=2), encoding="utf-8")
    return rc


def main() -> None:
    t0 = time.time()
    WORK_OUT.mkdir(parents=True, exist_ok=True)
    env = _bootstrap_repo_and_mounts()
    progress = []
    any_ok = False
    for st in STEPS:
        rc = _run_step(st, env, t0, progress)
        if rc == 0:
            any_ok = True
    print(f"[W8 SLOT COMPLETE __SLOT_ID__] total_elapsed={time.time() - t0:.1f}s", flush=True)
    if not any_ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
'''


def _slot_specs() -> List[Dict[str, Any]]:
    user = str(get_instance_info(K1_IID)["username"]).strip()
    if user.lower() != "devchaudharyyyy":
        raise AssertionError(f"Expected K1 username 'devchaudharyyyy', got {user!r}")

    return [
        {
            "slot": "w8_cpu_fx_wfo_euro_gbp",
            "accel": "cpu",
            "soft_budget_sec": 37800,
            "allowed_tfs": (),
            "forbid_720_1440": True,
            "slug": f"{user}/trd-k1-w8-fx-wfo-euro-gbp",
            "title": "TRD K1 W8 FX WFO Euro GBP",
            "datasets": [
                "devchaudharyyy2/trd-10yr-ticks-shard-2v2",
                "roboloxo/trd-10yr-fx-gbpnzd",
                f"{user}/{CODE_SYNC_SLUG}",
            ],
            "steps": [
                {
                    "name": "FX_WFO_EURO_GBP",
                    "always_run": True,
                    "cmd": [
                        "ta_edge_sop/four_frontiers/fx_wfo_regime_miner.py",
                        "--symbols", ",".join(FX_EURO_GBP_SYMBOLS),
                        "--input-root", "/tmp/ticks_10yr",
                        "--out-dir", "/kaggle/working/fx_wfo",
                        "--target-risk-usd", "95.0",
                        "--workers", "4",
                    ],
                },
            ],
        },
        {
            "slot": "w8_tpu_fx_wfo_antipodean",
            "accel": "tpu",
            "soft_budget_sec": 25200,
            "allowed_tfs": (),
            "forbid_720_1440": True,
            "slug": f"{user}/trd-k1-w8-fx-wfo-antipodean",
            "title": "TRD K1 W8 FX WFO Antipodean",
            "datasets": [
                "devchaudharyyy2/trd-10yr-ticks-shard-2v2",
                "devchaudharyyy2/trd-10yr-fx-nzdchf",
                f"{user}/{CODE_SYNC_SLUG}",
            ],
            "steps": [
                {
                    "name": "FX_WFO_ANTIPODEAN",
                    "always_run": True,
                    "cmd": [
                        "ta_edge_sop/four_frontiers/fx_wfo_regime_miner.py",
                        "--symbols", ",".join(FX_ANTIPODEAN_SYMBOLS),
                        "--input-root", "/tmp/ticks_10yr",
                        "--out-dir", "/kaggle/working/fx_wfo",
                        "--target-risk-usd", "95.0",
                        "--workers", "4",
                    ],
                },
            ],
        },
        {
            "slot": "w8_gpu1_fx_tri_leadlag",
            "accel": "gpu",
            "soft_budget_sec": 37800,
            "allowed_tfs": (15, 30, 60),
            "forbid_720_1440": True,
            "slug": f"{user}/trd-k1-w8-fx-tri-leadlag",
            "title": "TRD K1 W8 FX Tri LeadLag",
            "datasets": [
                "devchaudharyyy2/trd-10yr-ticks-shard-1",
                "devchaudharyyy2/trd-10yr-ticks-shard-2v2",
                "devchaudharyyy2/trd-10yr-ticks-shard-4",
                "devchaudharyyy2/trd-10yr-ticks-shard-6",
                "roboloxo/trd-10yr-fx-gbpnzd",
                "devchaudharyyy2/trd-10yr-fx-nzdchf",
                f"{user}/{CODE_SYNC_SLUG}",
            ],
            "steps": [
                {
                    "name": "FX_TRI_LEADLAG_ALL5",
                    "always_run": True,
                    "cmd": [
                        "ta_edge_sop/four_frontiers/tri_leadlag_fx_miner.py",
                        "--symbols", ",".join(FX_5_SYMBOLS),
                        "--timeframes", "15,30,60",
                        "--input-root", "/tmp/ticks_10yr",
                        "--strat-dir", "/tmp/repo/v5.2/strategies",
                        "--out-dir", "/kaggle/working/tri_leadlag",
                        "--target-risk-usd", "95.0",
                        "--max-holdout-finalists", "12",
                        "--workers", "4",
                        "--time-budget-sec", "34000",
                    ],
                },
            ],
        },
        {
            "slot": "w8_gpu2_fx_daily_weekly_swing",
            "accel": "gpu",
            "soft_budget_sec": 37800,
            "allowed_tfs": (720, 1440),
            "forbid_720_1440": False,
            "slug": f"{user}/trd-k1-w8-fx-daily-weekly-swing",
            "title": "TRD K1 W8 FX Daily Weekly Swing",
            "datasets": [
                "devchaudharyyy2/trd-10yr-ticks-shard-2v2",
                "roboloxo/trd-10yr-fx-gbpnzd",
                "devchaudharyyy2/trd-10yr-fx-nzdchf",
                f"{user}/{CODE_SYNC_SLUG}",
            ],
            "steps": [
                {
                    "name": "FX_DAILY_WEEKLY_SWING_ALL5",
                    "always_run": True,
                    "cmd": [
                        "ta_edge_sop/four_frontiers/daily_weekly_swing_fx_miner.py",
                        "--symbols", ",".join(FX_5_SYMBOLS),
                        "--timeframes", "720,1440",
                        "--input-root", "/tmp/ticks_10yr",
                        "--strat-dir", "/tmp/repo/v5.2/strategies",
                        "--out-dir", "/kaggle/working/daily_weekly_swing",
                        "--target-risk-usd", "95.0",
                        "--max-holdout-finalists", "12",
                        "--workers", "2",
                        "--time-budget-sec", "34000",
                    ],
                },
            ],
        },
    ]


def _validate_slot_code_and_payloads(
    slot_spec: Dict[str, Any],
    code: str,
    meta: Optional[Dict[str, Any]] = None,
) -> None:
    slot_id = slot_spec["slot"]
    ast.parse(code)

    code_u = code.upper()
    for bad in FORBIDDEN_SYMBOLS:
        if bad in code_u:
            raise AssertionError(f"Forbidden symbol {bad} found in {slot_id}!")

    allowed_tfs = set(slot_spec.get("allowed_tfs") or ())
    for st in slot_spec["steps"]:
        cmd = [str(x) for x in st.get("cmd", [])]
        if "--timeframes" in cmd:
            tf_idx = cmd.index("--timeframes")
            tf_vals = [int(x.strip()) for x in cmd[tf_idx + 1].split(",") if x.strip()]
            if not tf_vals or any(tf not in allowed_tfs for tf in tf_vals):
                raise AssertionError(
                    f"Disallowed timeframe in {slot_id}: got {tf_vals}, allowed={sorted(allowed_tfs)}"
                )

    if slot_spec.get("forbid_720_1440", True):
        bad_tok = re.search(r"\b(720|1440|90|150)\b", code)
        if bad_tok:
            raise AssertionError(f"Forbidden timeframe token {bad_tok.group(0)!r} found in {slot_id}!")

    if meta is not None:
        if meta.get("is_private") is not True or meta.get("enable_internet") is not False:
            raise AssertionError(f"Invalid privacy/internet metadata on {slot_id}: {meta}")
        if not str(meta.get("id", "")).startswith("devchaudharyyyy/trd-k1-w8-"):
            raise AssertionError(f"Invalid slug prefix on {slot_id}: {meta.get('id')}")


def _verify_miner_files_exist() -> None:
    req = (
        ROOT_DIR / "ta_edge_sop" / "four_frontiers" / "fx_wfo_regime_miner.py",
        ROOT_DIR / "ta_edge_sop" / "four_frontiers" / "tri_leadlag_fx_miner.py",
        ROOT_DIR / "ta_edge_sop" / "four_frontiers" / "daily_weekly_swing_fx_miner.py",
    )
    for p in req:
        if not p.is_file():
            raise FileNotFoundError(f"Missing Wave 8 miner script: {p}")
        txt_u = p.read_text(encoding="utf-8").upper()
        for bad in FORBIDDEN_SYMBOLS:
            if bad in txt_u:
                raise AssertionError(f"Forbidden symbol {bad} found inside {p}")


def build_slot_configs(slot_filter: Optional[List[str]] = None) -> List[Dict[str, Any]]:
    specs = _slot_specs()
    if slot_filter:
        wanted = {s.strip() for s in slot_filter if s.strip()}
        specs = [sp for sp in specs if sp["slot"] in wanted]
        if not specs:
            raise ValueError(f"No Wave 8 slots matched filter {sorted(wanted)}")

    out: List[Dict[str, Any]] = []
    for sp in specs:
        code = (
            KERNEL_TEMPLATE
            .replace("__SLOT_ID__", sp["slot"])
            .replace("__ACCEL__", sp["accel"].upper())
            .replace("__SOFT_BUDGET_SEC__", str(int(sp["soft_budget_sec"])))
            .replace("__STEPS_LITERAL__", repr(sp["steps"]))
        )
        _validate_slot_code_and_payloads(sp, code)
        out.append({**sp, "code": code})
    return out


def stage_slots(slots: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    staged: List[Dict[str, Any]] = []
    for s in slots:
        code = s["code"]
        acc = s["accel"].lower()
        meta = {
            "id": s["slug"],
            "title": s["title"],
            "code_file": "run_w8.py",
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
        _validate_slot_code_and_payloads(s, code, meta=meta)

        kdir = WORK_ROOT / "kernels" / s["slot"]
        if kdir.exists():
            shutil.rmtree(kdir, ignore_errors=True)
        kdir.mkdir(parents=True, exist_ok=True)
        (kdir / "run_w8.py").write_text(code, encoding="utf-8")
        (kdir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

        size_kb = round(len(code.encode("utf-8")) / 1024.0, 1)
        staged.append({
            "slot": s["slot"],
            "accel": acc,
            "slug": s["slug"],
            "title": s["title"],
            "datasets": s["datasets"],
            "steps_count": len(s["steps"]),
            "kdir": str(kdir),
            "script_kb": size_kb,
            "url": f"https://www.kaggle.com/code/{s['slug']}",
        })
    return staged


def _merge_manifest_rows(existing_by_slot: Dict[str, Dict[str, Any]], updated: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    by_slot = dict(existing_by_slot)
    for row in updated:
        by_slot[row["slot"]] = row
    out = [by_slot[k] for k in SLOT_ORDER if k in by_slot]
    for k, v in by_slot.items():
        if k not in SLOT_ORDER:
            out.append(v)
    return out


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
    print("=== K1 WAVE 8 FX ALT METHODS DRY-RUN ===", flush=True)
    _verify_miner_files_exist()
    slots = build_slot_configs(slot_filter)
    staged = stage_slots(slots)
    _save_manifest(staged, {"mode": "dry_run"})
    for rec in staged:
        print(
            f"[DRY-RUN OK] {rec['slot']:<31} | accel={rec['accel'].upper():<3} | "
            f"steps={rec['steps_count']:>2} | script={rec['script_kb']:>6.1f} KB | "
            f"ds={len(rec['datasets'])} | {rec['slug']}",
            flush=True,
        )
    print(f"Manifest saved -> {MANIFEST_PATH}", flush=True)


def cmd_push(skip_sync: bool = False, slot_filter: Optional[List[str]] = None) -> None:
    _verify_miner_files_exist()
    if not skip_sync:
        print("Syncing code + v5.2/strategies to K1...", flush=True)
        rc = sync_all_accounts([K1_IID])
        if rc != 0:
            raise RuntimeError(f"sync_all_accounts([1]) failed with rc={rc}")

    slots = build_slot_configs(slot_filter)
    staged = stage_slots(slots)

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
            print(f"  [PACE] Waiting {int(PUSH_PACE_SEC)}s before pushing next Wave 8 K1 slot...", flush=True)
            time.sleep(PUSH_PACE_SEC)
        out = ""
        rc = -1
        for att in range(3):
            r = run_kaggle_cli(K1_IID, ["kernels", "push", "-p", rec["kdir"]], check=False, capture_output=True)
            rc = int(r.returncode)
            out = ((r.stdout or "") + "\n" + (r.stderr or "")).strip()
            if rc == 0 and "successfully pushed" in out.lower():
                break
            out_l = out.lower()
            if att < 2 and any(tok in out_l for tok in ("429", "connection aborted", "jsondecodeerror", "502", "503", "504", "timed out")):
                print(f"  [RETRY {rec['slot']}] transient push error (attempt {att + 1}/3); sleeping {15 * (att + 1)}s...", flush=True)
                time.sleep(15.0 * (att + 1))
                continue
            break
        rec["push_rc"] = rc
        rec["push_out"] = out
        rec["pushed_at_utc"] = datetime.now(timezone.utc).isoformat()
        print(f"[PUSH {rec['slot']}] rc={rc} | {out}", flush=True)
        if rc != 0 or "successfully pushed" not in out.lower():
            merged = _merge_manifest_rows(existing_by_slot, staged)
            _save_manifest(merged, {"mode": "partial_push_error"})
            raise RuntimeError(f"Push failed on {rec['slot']}: {out}")

    merged = _merge_manifest_rows(existing_by_slot, staged)
    _save_manifest(merged, {"mode": "pushed"})
    print(f"Pushed {len(staged)} Wave 8 K1 slot(s) cleanly! Manifest -> {MANIFEST_PATH}", flush=True)


def cmd_status() -> List[Dict[str, Any]]:
    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(f"Missing manifest: {MANIFEST_PATH}")
    m = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    rows = []
    print("\n=== K1 WAVE 8 FX ALT METHODS STATUS ===", flush=True)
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
                f"  {s['slot']:<31} | {s['accel'].upper():<3} | {st_str:<28} | fail={fm!r}",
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


def _harvest_report_dst_name(slot: str, dl_dir: Path, rp: Path) -> str:
    slot_short = slot.replace("w8_", "", 1).split("_", 1)[0]
    rel = rp.relative_to(dl_dir)
    if len(rel.parts) == 1:
        parent_or_name = rp.name
    else:
        parent_tag = "_".join(rel.parts[:-1])
        parent_or_name = f"{parent_tag}_{rp.name}"
    prefix = f"w8_{slot_short}_"
    return parent_or_name if parent_or_name.startswith(prefix) else f"{prefix}{parent_or_name}"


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

        slot_certs = 0
        slot_reps = 0
        for rp in sorted(dl_dir.rglob("*_report.json")):
            dst_name = _harvest_report_dst_name(slot, dl_dir, rp)
            shutil.copy2(rp, V52_WAVE_REPORTS_DIR / dst_name)
            copied_reports += 1
            slot_reps += 1
            try:
                d = json.loads(rp.read_text(encoding="utf-8"))
                sym = str(d.get("symbol", "")).upper()
                if not sym or sym in FORBIDDEN_SYMBOLS:
                    continue
                for fin in (d.get("finalists") or []):
                    fam = str(fin.get("family", "")).upper()
                    if fam.startswith("WFO_"):
                        continue
                    tier = str(fin.get("holdout_tier", ""))
                    if tier not in CERTIFIED_TIERS:
                        continue
                    hv = fin.get("holdout_viability") or {}
                    h15 = fin.get("holdout_15_19") or fin.get("holdout_era_a") or {}
                    h21 = fin.get("holdout_21_26") or fin.get("holdout_era_b") or {}
                    comb_ann = _extract_comb_ann(hv, h15, h21)
                    if comb_ann < 5.00:
                        continue
                    cid = str(fin.get("candidate_id", "")).strip()
                    if not cid:
                        continue
                    code_str = fin.get("code_str") or fin.get("rendered_code")
                    if not code_str:
                        local_py = rp.parent / f"{cid}.py"
                        cand_py = local_py if local_py.is_file() else next((p for p in dl_dir.rglob(f"{cid}.py")), None)
                        if cand_py is not None:
                            code_str = cand_py.read_text(encoding="utf-8")
                    if not code_str:
                        continue
                    for bad in FORBIDDEN_SYMBOLS:
                        if bad in code_str.upper():
                            raise AssertionError(f"Forbidden symbol {bad} in harvested strategy {sym}/{cid}")
                    ast.parse(code_str)
                    out_sym_dir = V52_STRATEGIES_DIR / sym
                    out_sym_dir.mkdir(parents=True, exist_ok=True)
                    dst_py = out_sym_dir / f"{cid}.py"
                    dst_py.write_text(code_str, encoding="utf-8")
                    saved_strategies.append(f"{sym}/{cid}.py ({comb_ann:+.2f}%, {tier})")
                    slot_certs += 1
            except Exception as exc:
                print(f"  [HARVEST PARSE WARN] {rp.name}: {exc}", flush=True)

        summary_rows.append((slot, s["status"], slot_reps, slot_certs))

    print("\n=== WAVE 8 HARVEST SUMMARY ===", flush=True)
    for row in summary_rows:
        print(f"  {row[0]:<31} | {row[1]:<28} | reports={row[2]} | certified={row[3]}", flush=True)
    print(f"Copied reports -> {V52_WAVE_REPORTS_DIR}: {copied_reports}", flush=True)
    print(f"Newly certified strategies saved to v5.2/strategies/: {len(saved_strategies)}", flush=True)
    for item in saved_strategies:
        print("  +", item, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Wave 8 K1 4-Slot Alternative FX Methods Orchestrator")
    parser.add_argument("--dry-run", action="store_true", help="Stage & verify all 4 Wave 8 K1 scripts locally")
    parser.add_argument("--push", action="store_true", help="Sync code to K1 and push Wave 8 slots")
    parser.add_argument("--skip-sync", action="store_true", help="Skip code sync before --push")
    parser.add_argument("--slots", default="", help="Optional comma-separated subset of slot IDs")
    parser.add_argument("--status", action="store_true", help="Check live status of Wave 8 K1 slots")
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
