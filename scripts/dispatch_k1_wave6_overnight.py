#!/usr/bin/env python3
"""
Wave 6 K1 4-Slot Overnight Blitz Orchestrator
(`scripts/dispatch_k1_wave6_overnight.py`)
============================================
Builds, dry-tests, pushes, monitors, and harvests all 4 concurrent `K1`
(`devchaudharyyyy`) Wave 6 discovery & holdout slots (`2 GPU + 1 CPU + 1 TPU`):

  1. K1 GPU#1 (`w6_gpu1_fx_and_confluence`): `devchaudharyyyy/trd-k1-w6-fx-and-confluence`
     Runs `ta_and_confluence_miner.py` across `{EURGBP, EURCHF, GBPNZD, AUDNZD, NZDCHF}`
     over `120,180,240,360,480` (`H2..H8`, strictly <= 480m).
  2. K1 GPU#2 (`w6_gpu2_dji30_and_h6h8`): `devchaudharyyyy/trd-k1-w6-dji30-and-h6h8`
     Runs sequentially on `DJI30` strictly with `--input-root /kaggle/input` plus the
     11 bundled `dji30_ix_components/*_disc_components.json` files:
       a) `ta_and_confluence_miner.py` (`120,180,240,360,480`)
       b) 6 `index_specialist_miner` modes at `360,480` (`H6, H8`)
       c) `index_micro_and_robust_miner` (`ix_robust_comp_v2`, `--report-tag w6_h6h8_rc2`)
  3. K1 CPU   (`w6_cpu_fx_h6h8_euro_gbp`): `devchaudharyyyy/trd-k1-w6-fx-h6h8-euro-gbp`
     Scans all 10 base TA packs (`101/101` `FAMILY_NAMES`) on `360,480` (`H6, H8`) for
     `{EURGBP, EURCHF, GBPNZD}` (reserving 14400s at end), merges `top_positive_components`
     with bundled prior `H2-H4` components, and runs `fx_robust_meta_composer.py`.
  4. K1 TPU   (`w6_tpu_fx_h6h8_antipodean`): `devchaudharyyyy/trd-k1-w6-fx-h6h8-antipodean`
     Scans all 10 base TA packs (`101/101` `FAMILY_NAMES`) on `360,480` (`H6, H8`) for
     `{AUDNZD, NZDCHF}` (reserving 10800s at end within 25200s TPU budget), merges
     `top_positive_components` with bundled prior `H2-H4` components, and runs
     `fx_robust_meta_composer.py`.

Guardrails:
  - Strictly `K1` only (`devchaudharyyyy`), `"is_private": true`, `"enable_internet": false`.
  - Slugs `devchaudharyyyy/trd-k1-w6-*`, `8s` push pacing.
  - Zero forbidden symbols (`USDJPY`, `USATECHIDXUSD`, `NSXUSD`, `AUDCAD`, `EURNZD`,
    `GBPCHF`, `NZDCAD`) inside pushed scripts, and ZERO timeframes > 480 (`720`/`1440`).
  - Only promotes Dual-Era Holdout `CERTIFIED_TIERS` strategies with `comb_ann >= 5.00%`.

Usage:
  .venv\\Scripts\\python.exe -u scripts/dispatch_k1_wave6_overnight.py --dry-run
  .venv\\Scripts\\python.exe -u scripts/dispatch_k1_wave6_overnight.py --push --skip-sync
  .venv\\Scripts\\python.exe -u scripts/dispatch_k1_wave6_overnight.py --status
  .venv\\Scripts\\python.exe -u scripts/dispatch_k1_wave6_overnight.py --harvest
"""
from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import ast
import base64
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import shutil
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import zlib

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelSessionStatusRequest  # noqa: E402
from ta_edge_sop.four_frontiers.new5_fx_specialist_miner import FXS_FAMILIES  # noqa: E402
from ta_edge_sop.intraday_families_10yr import FAMILY_NAMES  # noqa: E402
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
MAX_TIMEFRAME_MIN = 480

WORK_ROOT = ROOT_DIR / "scratch" / "k1_wave6_overnight"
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

DJI30_H6H8_IX_MODES: Tuple[str, ...] = (
    "ix_classic_asym",
    "ix_htf_proven_asym",
    "ix_swing_cal_11_15",
    "ix_regime_16_20",
    "ix_wave6_inst_26_32",
    "ix_wave7_adaptive_33_38",
)

FX_H6H8_PACKS: Tuple[Tuple[str, str], ...] = (
    ("MA_CORE", "TA_01,TA_02,TA_03,TA_09,TA_10,TA_12,TA_13,TA_14,TA_15,TA_17,TA_19,TA_22,TA_23"),
    ("MA_EXTRA17", "SE_03,SE_04,SE_05,SE_06,SE_07,SE_09,SW_02,TA_04,TA_05,TA_06,TA_07,TA_08,TA_11,TA_16,TA_18,TA_20,TA_21"),
    ("MA_SESWMR", "SE_01,SE_02,SE_08,SE_10,SE_11,SE_12,SW_01,SW_03,SW_04,SW_05,SW_06,MR_01,MR_02,MR_03,MR_04"),
    ("MA_SWARM_A", "MX_01,MX_02,MX_03,CX_01,CX_02,CX_03,SX_01,SX_02,SX_03,AX_01,AX_02,AX_03,EX_01,EX_02,EX_03,HX_01,HX_02,HX_03"),
    ("MA_SWARM_B", "OX_01,OX_02,OX_03,FX_01,FX_02,FX_03,RX_01,RX_02,RX_03,KX_01,KX_02,KX_03,QX_01,QX_02,QX_03,VX_01,VX_02,VX_03"),
    ("F_INTRA_A", "F01,F02,F03,F04,F05,F06"),
    ("F_INTRA_B", "F07,F08,F09,F10,F11,F12"),
    ("G_MAT_A", "G01,G02"),
    ("G_MAT_B", "G03,G04"),
    ("T_DEEP", "T01,T02,T03,T04"),
)

SLOT_ORDER: Tuple[str, ...] = (
    "w6_gpu1_fx_and_confluence",
    "w6_gpu2_dji30_and_h6h8",
    "w6_cpu_fx_h6h8_euro_gbp",
    "w6_tpu_fx_h6h8_antipodean",
)


def _verify_base_family_packs() -> int:
    """Assert that the 10 FX H6/H8 TA packs cover 101/101 FAMILY_NAMES without gaps or duplicates."""
    assert len(FX_H6H8_PACKS) == 10, f"Expected 10 packs, got {len(FX_H6H8_PACKS)}"
    seen: List[str] = []
    pack_names = set()
    for pack_name, fams_csv in FX_H6H8_PACKS:
        assert pack_name and pack_name not in pack_names, f"Duplicate/empty pack name: {pack_name!r}"
        pack_names.add(pack_name)
        items = [x.strip().upper() for x in fams_csv.split(",") if x.strip()]
        assert items, f"Pack {pack_name} is empty"
        assert len(items) == len(set(items)), f"Duplicate family inside pack {pack_name}: {items}"
        seen.extend(items)
    assert len(seen) == len(set(seen)), f"Overlap across FX_H6H8_PACKS: {len(seen)} vs {len(set(seen))}"
    expected = set(FAMILY_NAMES.keys())
    covered = set(seen)
    assert covered <= expected and len(covered) == 101, (
        f"Base TA pack coverage mismatch: covered={len(covered)} expected={len(expected)} "
        f"missing={sorted(expected - covered)} extra={sorted(covered - expected)}"
    )
    return len(covered)


_COVERED_BASE_FAMILIES = _verify_base_family_packs()

KERNEL_TEMPLATE = r'''#!/usr/bin/env python3
"""TRD K1 Wave 6 Overnight Kernel: __SLOT_ID__ (__ACCEL__)"""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["PYTHONUNBUFFERED"] = "1"

import base64
import json
import shutil
import subprocess
import sys
import time
import zlib
from pathlib import Path

ALLOWED_SYMS = {
    "EURGBP", "EURCHF", "AUDNZD", "GBPNZD", "NZDCHF",
    "SPXUSD", "DJI30", "UKXGBP", "FRXEUR", "HKXHKD", "XAUUSD",
}
WORK_OUT = Path("/kaggle/working")
SOFT_BUDGET_SEC = __SOFT_BUDGET_SEC__
BUNDLES = __BUNDLES_LITERAL__
STEPS = __STEPS_LITERAL__


def _locate_code_sync(k_in: Path) -> Path:
    markers = (
        ("ta_and_confluence_miner.py", "four_frontiers", 3),
        ("fx_robust_meta_composer.py", "four_frontiers", 3),
        ("index_micro_and_robust_miner.py", "four_frontiers", 3),
        ("index_specialist_miner.py", "four_frontiers", 3),
        ("symbol_miner_10yr.py", "ta_edge_sop", 2),
    )
    for marker, parent_name, levels_up in markers:
        for p in sorted(k_in.rglob(marker)):
            if p.is_file() and p.parent.name == parent_name:
                root = p
                for _ in range(levels_up):
                    root = root.parent
                return root
    raise FileNotFoundError("Could not find trd-10yr-code-sync repo root under /kaggle/input")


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

    for b in BUNDLES:
        btype = b["kind"]
        raw = zlib.decompress(base64.b64decode(b["b64"])).decode("utf-8")
        if btype == "dir_map":
            out_d = Path(b["dest"])
            out_d.mkdir(parents=True, exist_ok=True)
            payload_map = json.loads(raw)
            for fname, payload in payload_map.items():
                (out_d / fname).write_text(json.dumps(payload), encoding="utf-8")
            print(f"[BUNDLE DIR] {out_d} files={len(payload_map)}", flush=True)
        elif btype == "json_file":
            out_f = Path(b["dest"])
            out_f.parent.mkdir(parents=True, exist_ok=True)
            out_f.write_text(raw, encoding="utf-8")
            print(f"[BUNDLE FILE] {out_f} bytes={len(raw)}", flush=True)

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


def _merge_fx_components(step: dict) -> int:
    target_syms = [str(s).strip().upper() for s in step.get("symbols", []) if str(s).strip()]
    prior_path = Path(step["prior_path"])
    raw_dir = Path(step["raw_dir"])
    out_path = Path(step["out_path"])
    raw_dir.mkdir(parents=True, exist_ok=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    prior_data = {}
    if prior_path.is_file():
        prior_data = json.loads(prior_path.read_text(encoding="utf-8"))

    merged = {s: [] for s in target_syms}
    seen_keys = {s: set() for s in target_syms}
    prior_counts = {s: 0 for s in target_syms}
    raw_counts = {s: 0 for s in target_syms}

    def _try_add(sym: str, comp: dict, bucket_counts: dict) -> None:
        if not isinstance(comp, dict) or "components" in comp:
            return
        c_sym = str(comp.get("symbol", sym)).strip().upper()
        if c_sym != sym or c_sym not in ALLOWED_SYMS:
            return
        fam = str(comp.get("family", "")).strip().upper()
        params = comp.get("params")
        try:
            tf_val = int(comp.get("tf", 0))
        except (TypeError, ValueError):
            return
        if not fam or not isinstance(params, dict) or not (15 <= tf_val <= 480):
            return
        key = (fam, tf_val, json.dumps(params, sort_keys=True))
        if key in seen_keys[sym]:
            return
        seen_keys[sym].add(key)
        merged[sym].append(comp)
        bucket_counts[sym] += 1

    for sym in target_syms:
        for c in (prior_data.get(sym) or []):
            _try_add(sym, c, prior_counts)

    for rp in sorted(raw_dir.glob("*_report.json")):
        try:
            rep = json.loads(rp.read_text(encoding="utf-8"))
        except Exception as exc:
            print(f"[MERGE WARN] skipping {rp.name}: {exc}", flush=True)
            continue
        rep_sym = str(rep.get("symbol", "")).strip().upper()
        if rep_sym not in merged or rep_sym not in ALLOWED_SYMS:
            continue
        for c in (rep.get("top_positive_components") or []):
            _try_add(rep_sym, c, raw_counts)

    out_path.write_text(json.dumps(merged), encoding="utf-8")
    for sym in target_syms:
        print(
            f"[MERGE FX COMPS] {sym}: prior={prior_counts[sym]} + h6h8_raw={raw_counts[sym]} "
            f"-> merged={len(merged[sym])}",
            flush=True,
        )
    return 0


def _run_step(st: dict, env: dict, t0: float, progress: list) -> int:
    name = str(st["name"])
    always_run = bool(st.get("always_run", False))
    cutoff = int(st.get("cutoff_sec", SOFT_BUDGET_SEC))
    elapsed = time.time() - t0
    if not always_run and elapsed >= cutoff:
        print(f"[BUDGET SKIP] {name} (elapsed={elapsed:.0f}s >= cutoff={cutoff}s)", flush=True)
        progress.append({"step": name, "status": "SKIPPED_BUDGET", "elapsed_s": round(elapsed, 1)})
        (WORK_OUT / "slot_progress.json").write_text(json.dumps({"steps": progress}, indent=2), encoding="utf-8")
        return -2

    st_t = time.time()
    kind = str(st.get("kind", "cmd"))
    if kind == "merge_fx_comps":
        print(f"\n>>> [W6 STEP START] {name} | t+{elapsed:.0f}s | kind=merge_fx_comps", flush=True)
        rc = -1
        try:
            rc = _merge_fx_components(st)
        except Exception as exc:
            print(f"<<< [W6 STEP EXC] {name}: {exc}", flush=True)
    else:
        cmd = st["cmd"]
        print(f"\n>>> [W6 STEP START] {name} | t+{elapsed:.0f}s | cmd={' '.join(str(x) for x in cmd)}", flush=True)
        rc = -1
        try:
            res = subprocess.run([sys.executable, "-u", *cmd], env=env, check=False)
            rc = int(res.returncode)
        except Exception as exc:
            print(f"<<< [W6 STEP EXC] {name}: {exc}", flush=True)

    dur = round(time.time() - st_t, 1)
    status = "OK" if rc == 0 else f"ERR_{rc}"
    print(f"<<< [W6 STEP DONE] {name} status={status} dur={dur}s", flush=True)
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
        if rc == 0 and str(st.get("kind", "cmd")) != "merge_fx_comps":
            any_ok = True
    print(f"[W6 SLOT COMPLETE __SLOT_ID__] total_elapsed={time.time() - t0:.1f}s", flush=True)
    if not any_ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
'''


def _b64_zlib_json(obj: Any) -> str:
    raw = json.dumps(obj, separators=(",", ":")).encode("utf-8")
    return base64.b64encode(zlib.compress(raw, level=9)).decode("ascii")


def _load_dji30_ix_bundle() -> Tuple[str, int]:
    ix_dir = ROOT_DIR / "scratch" / "new6_ta_waves" / "dji30_ix_components"
    ix_files = sorted(ix_dir.glob("*_disc_components.json"))
    if len(ix_files) != 11:
        raise FileNotFoundError(f"Expected 11 *_disc_components.json in {ix_dir}, found {len(ix_files)}")
    bundle = {p.name: json.loads(p.read_text(encoding="utf-8")) for p in ix_files}
    return _b64_zlib_json(bundle), len(bundle)


def _collect_fx_prior_components(symbols: Sequence[str]) -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, int]]:
    """Collect prior H2-H4 (and <=480m) positive TA/FXS components from v5.2/wave_reports/."""
    supported_fams = set(FAMILY_NAMES) | set(FXS_FAMILIES)
    target_syms = tuple(str(s).strip().upper() for s in symbols)
    out: Dict[str, List[Dict[str, Any]]] = {s: [] for s in target_syms}
    counts: Dict[str, int] = {}
    for sym in target_syms:
        if sym in FORBIDDEN_SYMBOLS:
            raise AssertionError(f"Forbidden symbol requested in prior component bundle: {sym}")
        seen = set()
        for rp in sorted(V52_WAVE_REPORTS_DIR.glob("*.json")):
            fname_l = rp.name.lower()
            if fname_l.startswith("w6_") or fname_l.startswith("fx_robust_meta_"):
                continue
            if sym not in rp.name.upper():
                continue
            try:
                d = json.loads(rp.read_text(encoding="utf-8"))
            except Exception:
                continue
            if not isinstance(d, dict):
                continue
            rep_sym = str(d.get("symbol", "")).strip().upper()
            if rep_sym and rep_sym != sym:
                continue
            for c in (d.get("top_positive_components") or []):
                if not isinstance(c, dict) or "components" in c:
                    continue
                c_sym = str(c.get("symbol", sym)).strip().upper()
                if c_sym != sym or c_sym in FORBIDDEN_SYMBOLS:
                    continue
                fam = str(c.get("family", "")).strip().upper()
                if fam not in supported_fams:
                    continue
                params = c.get("params")
                if not isinstance(params, dict):
                    continue
                try:
                    tf_val = int(c.get("tf", 0))
                except (TypeError, ValueError):
                    continue
                if not (15 <= tf_val <= MAX_TIMEFRAME_MIN):
                    continue
                key = (fam, tf_val, json.dumps(params, sort_keys=True))
                if key in seen:
                    continue
                seen.add(key)
                out[sym].append(c)
        counts[sym] = len(out[sym])
    return out, counts


def _build_fx_h6h8_steps(
    symbols: Sequence[str],
    *,
    raw_cutoff_sec: int,
    meta_budget_sec: int,
) -> List[Dict[str, Any]]:
    steps: List[Dict[str, Any]] = []
    for sym in symbols:
        for pack_name, families_csv in FX_H6H8_PACKS:
            steps.append({
                "name": f"{sym}__{pack_name}_H6H8",
                "cutoff_sec": raw_cutoff_sec,
                "cmd": [
                    "ta_edge_sop/symbol_miner_10yr.py",
                    "--symbol", sym,
                    "--family", pack_name,
                    "--families", families_csv,
                    "--timeframes", "360,480",
                    "--target-risk-usd", "95.0",
                    "--max-holdout-finalists", "10",
                    "--workers", "4",
                    "--out-dir", "/kaggle/working/h6h8_raw",
                ],
            })
    steps.append({
        "name": f"MERGE_H6H8__{'_'.join(symbols)}",
        "kind": "merge_fx_comps",
        "always_run": True,
        "prior_path": "/tmp/fx_prior_comps.json",
        "raw_dir": "/kaggle/working/h6h8_raw",
        "out_path": "/tmp/fx_h6h8_merged.json",
        "symbols": list(symbols),
    })
    steps.append({
        "name": f"FX_ROBUST_META__{'_'.join(symbols)}",
        "always_run": True,
        "cmd": [
            "ta_edge_sop/four_frontiers/fx_robust_meta_composer.py",
            "--symbols", ",".join(symbols),
            "--components-bundle", "/tmp/fx_h6h8_merged.json",
            "--input-root", "/tmp/ticks_10yr",
            "--strat-dir", "/tmp/repo/v5.2/strategies",
            "--out-dir", "/kaggle/working/h6h8_meta",
            "--max-holdout-finalists", "24",
            "--time-budget-sec", str(int(meta_budget_sec)),
        ],
    })
    return steps


def _slot_specs() -> List[Dict[str, Any]]:
    _verify_base_family_packs()
    user = str(get_instance_info(K1_IID)["username"]).strip()
    if user.lower() != "devchaudharyyyy":
        raise AssertionError(f"Expected K1 username 'devchaudharyyyy', got {user!r}")

    ix_b64, n_ix = _load_dji30_ix_bundle()
    fx_euro_bundle, fx_euro_counts = _collect_fx_prior_components(FX_EURO_GBP_SYMBOLS)
    fx_anti_bundle, fx_anti_counts = _collect_fx_prior_components(FX_ANTIPODEAN_SYMBOLS)
    print(
        f"[W6 ASSETS] base_packs=10 ({_COVERED_BASE_FAMILIES}/101) | dji30_ix_files={n_ix} | "
        f"euro_gbp_prior={fx_euro_counts} | antipodean_prior={fx_anti_counts}",
        flush=True,
    )

    dji30_steps: List[Dict[str, Any]] = [
        {
            "name": "DJI30__W6_TA_AND_CONFLUENCE",
            "cmd": [
                "ta_edge_sop/four_frontiers/ta_and_confluence_miner.py",
                "--symbols", "DJI30",
                "--timeframes", "120,180,240,360,480",
                "--input-root", "/kaggle/input",
                "--strat-dir", "/tmp/repo/v5.2/strategies",
                "--out-dir", "/kaggle/working/dji30_and_conf",
                "--workers", "2",
                "--max-holdout-finalists", "20",
                "--time-budget-sec", "14400",
            ],
        },
    ]
    for mode in DJI30_H6H8_IX_MODES:
        dji30_steps.append({
            "name": f"DJI30__W6_IX_H6H8__{mode.upper()}",
            "cmd": [
                "-m", "ta_edge_sop.four_frontiers.index_specialist_miner",
                "--symbol", "DJI30",
                "--mode", mode,
                "--input-root", "/kaggle/input",
                "--timeframes", "360,480",
                "--strat-dir", "/tmp/repo/v5.2/strategies",
                "--work-dir", "/tmp/dji30_w6_cache",
                "--workers", "2",
                "--out-dir", "/kaggle/working/dji30_ix_h6h8",
            ],
        })
    dji30_steps.append({
        "name": "DJI30__W6_H6H8_ROBUST_COMP_V2",
        "cmd": [
            "-m", "ta_edge_sop.four_frontiers.index_micro_and_robust_miner",
            "--symbol", "DJI30",
            "--mode", "ix_robust_comp_v2",
            "--input-root", "/kaggle/input",
            "--comp-dirs", "/tmp/dji30_ix_comps,/kaggle/working/dji30_ix_h6h8",
            "--out-dir", "/kaggle/working/dji30_h6h8_rc2",
            "--strat-dir", "/tmp/repo/v5.2/strategies",
            "--work-dir", "/tmp/dji30_w6_cache",
            "--n-finalists", "28",
            "--workers", "2",
            "--report-tag", "w6_h6h8_rc2",
        ],
    })

    return [
        {
            "slot": "w6_gpu1_fx_and_confluence",
            "accel": "gpu",
            "soft_budget_sec": 37800,
            "slug": f"{user}/trd-k1-w6-fx-and-confluence",
            "title": "TRD K1 W6 FX AND Confluence",
            "datasets": [
                "devchaudharyyy2/trd-10yr-ticks-shard-2v2",
                "roboloxo/trd-10yr-fx-gbpnzd",
                "devchaudharyyy2/trd-10yr-fx-nzdchf",
                f"{user}/{CODE_SYNC_SLUG}",
            ],
            "bundles": [],
            "steps": [
                {
                    "name": "FX_AND_CONFLUENCE_ALL5",
                    "cmd": [
                        "ta_edge_sop/four_frontiers/ta_and_confluence_miner.py",
                        "--symbols", ",".join(FX_5_SYMBOLS),
                        "--timeframes", "120,180,240,360,480",
                        "--input-root", "/tmp/ticks_10yr",
                        "--strat-dir", "/tmp/repo/v5.2/strategies",
                        "--out-dir", "/kaggle/working",
                        "--workers", "4",
                        "--max-holdout-finalists", "20",
                        "--time-budget-sec", "37000",
                    ],
                },
            ],
        },
        {
            "slot": "w6_gpu2_dji30_and_h6h8",
            "accel": "gpu",
            "soft_budget_sec": 37800,
            "slug": f"{user}/trd-k1-w6-dji30-and-h6h8",
            "title": "TRD K1 W6 DJI30 AND H6H8",
            "datasets": [
                "devchaudharyyy2/trd-10yr-macro-dji30",
                f"{user}/{CODE_SYNC_SLUG}",
            ],
            "bundles": [
                {"kind": "dir_map", "dest": "/tmp/dji30_ix_comps", "b64": ix_b64},
            ],
            "steps": dji30_steps,
        },
        {
            "slot": "w6_cpu_fx_h6h8_euro_gbp",
            "accel": "cpu",
            "soft_budget_sec": 37800,
            "slug": f"{user}/trd-k1-w6-fx-h6h8-euro-gbp",
            "title": "TRD K1 W6 FX H6H8 Euro GBP",
            "datasets": [
                "devchaudharyyy2/trd-10yr-ticks-shard-2v2",
                "roboloxo/trd-10yr-fx-gbpnzd",
                f"{user}/{CODE_SYNC_SLUG}",
            ],
            "bundles": [
                {"kind": "json_file", "dest": "/tmp/fx_prior_comps.json", "b64": _b64_zlib_json(fx_euro_bundle)},
            ],
            "steps": _build_fx_h6h8_steps(
                FX_EURO_GBP_SYMBOLS,
                raw_cutoff_sec=37800 - 14400,
                meta_budget_sec=14400,
            ),
        },
        {
            "slot": "w6_tpu_fx_h6h8_antipodean",
            "accel": "tpu",
            "soft_budget_sec": 25200,
            "slug": f"{user}/trd-k1-w6-fx-h6h8-antipodean",
            "title": "TRD K1 W6 FX H6H8 Antipodean",
            "datasets": [
                "devchaudharyyy2/trd-10yr-ticks-shard-2v2",
                "devchaudharyyy2/trd-10yr-fx-nzdchf",
                f"{user}/{CODE_SYNC_SLUG}",
            ],
            "bundles": [
                {"kind": "json_file", "dest": "/tmp/fx_prior_comps.json", "b64": _b64_zlib_json(fx_anti_bundle)},
            ],
            "steps": _build_fx_h6h8_steps(
                FX_ANTIPODEAN_SYMBOLS,
                raw_cutoff_sec=25200 - 10800,
                meta_budget_sec=10800,
            ),
        },
    ]


def _validate_slot_code_and_payloads(slot_spec: Dict[str, Any], code: str) -> None:
    slot_id = slot_spec["slot"]
    ast.parse(code)

    code_u = code.upper()
    for bad in FORBIDDEN_SYMBOLS:
        if bad in code_u:
            raise AssertionError(f"Forbidden symbol {bad} found in {slot_id}!")

    # Verify step commands have zero >480 timeframes and zero --report-tag on index_specialist_miner
    for st in slot_spec["steps"]:
        cmd = [str(x) for x in st.get("cmd", [])]
        if "index_specialist_miner" in " ".join(cmd) and "--report-tag" in cmd:
            raise AssertionError(f"index_specialist_miner must NOT receive --report-tag ({slot_id})")
        if "--timeframes" in cmd:
            tf_idx = cmd.index("--timeframes")
            tf_vals = [int(x.strip()) for x in cmd[tf_idx + 1].split(",") if x.strip()]
            if not tf_vals or any(tf > MAX_TIMEFRAME_MIN for tf in tf_vals):
                raise AssertionError(f"Forbidden timeframe > {MAX_TIMEFRAME_MIN} in {slot_id}: {tf_vals}")

    # Verify non-bundle rendered code contains no 720 or 1440 timeframe tokens
    code_no_bundles = re.sub(r"BUNDLES = .*", "BUNDLES = []", code)
    if re.search(r"\b(720|1440)\b", code_no_bundles):
        raise AssertionError(f"Forbidden timeframe token (720/1440) found in {slot_id} script!")

    # Verify decoded bundle payloads also have 0 forbidden symbols and 0 timeframes > 480
    def _walk_check_bundle(obj: Any) -> None:
        if isinstance(obj, dict):
            if "tf" in obj:
                tf_v = int(obj["tf"])
                if tf_v > MAX_TIMEFRAME_MIN:
                    raise AssertionError(f"Forbidden timeframe {tf_v} > {MAX_TIMEFRAME_MIN} in {slot_id} bundle!")
            for v in obj.values():
                _walk_check_bundle(v)
        elif isinstance(obj, list):
            for item in obj:
                _walk_check_bundle(item)

    for b in slot_spec["bundles"]:
        raw = zlib.decompress(base64.b64decode(b["b64"])).decode("utf-8")
        raw_u = raw.upper()
        for bad in FORBIDDEN_SYMBOLS:
            if bad in raw_u:
                raise AssertionError(f"Forbidden symbol {bad} found in decoded bundle of {slot_id}!")
        _walk_check_bundle(json.loads(raw))


def build_slot_configs(slot_filter: Optional[List[str]] = None) -> List[Dict[str, Any]]:
    specs = _slot_specs()
    if slot_filter:
        wanted = {s.strip() for s in slot_filter if s.strip()}
        specs = [sp for sp in specs if sp["slot"] in wanted]
        if not specs:
            raise ValueError(f"No Wave 6 slots matched filter {sorted(wanted)}")

    out: List[Dict[str, Any]] = []
    for sp in specs:
        code = (
            KERNEL_TEMPLATE
            .replace("__SLOT_ID__", sp["slot"])
            .replace("__ACCEL__", sp["accel"].upper())
            .replace("__SOFT_BUDGET_SEC__", str(int(sp["soft_budget_sec"])))
            .replace("__BUNDLES_LITERAL__", repr(sp["bundles"]))
            .replace("__STEPS_LITERAL__", repr(sp["steps"]))
        )
        _validate_slot_code_and_payloads(sp, code)
        out.append({**sp, "code": code})
    return out


def stage_slots(slots: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    staged: List[Dict[str, Any]] = []
    for s in slots:
        code = s["code"]
        _validate_slot_code_and_payloads(s, code)

        kdir = WORK_ROOT / "kernels" / s["slot"]
        if kdir.exists():
            shutil.rmtree(kdir, ignore_errors=True)
        kdir.mkdir(parents=True, exist_ok=True)
        (kdir / "run_w6.py").write_text(code, encoding="utf-8")

        acc = s["accel"].lower()
        meta = {
            "id": s["slug"],
            "title": s["title"],
            "code_file": "run_w6.py",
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
        assert meta["id"].startswith("devchaudharyyyy/trd-k1-w6-")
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
    print("=== K1 WAVE 6 OVERNIGHT DRY-RUN ===", flush=True)
    _verify_base_family_packs()
    slots = build_slot_configs(slot_filter)
    staged = stage_slots(slots)
    _save_manifest(staged, {"mode": "dry_run"})
    for rec in staged:
        print(
            f"[DRY-RUN OK] {rec['slot']:<27} | accel={rec['accel'].upper():<3} | "
            f"steps={rec['steps_count']:>2} | script={rec['script_kb']:>6.1f} KB | "
            f"ds={len(rec['datasets'])} | {rec['slug']}",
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
            print(f"  [PACE] Waiting {int(PUSH_PACE_SEC)}s before pushing next Wave 6 K1 slot...", flush=True)
            time.sleep(PUSH_PACE_SEC)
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
    print(f"Pushed {len(staged)} Wave 6 K1 slot(s) cleanly! Manifest -> {MANIFEST_PATH}", flush=True)


def cmd_status() -> List[Dict[str, Any]]:
    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(f"Missing manifest: {MANIFEST_PATH}")
    m = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    rows = []
    print("\n=== K1 WAVE 6 OVERNIGHT STATUS ===", flush=True)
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
                f"  {s['slot']:<27} | {s['accel'].upper():<3} | {st_str:<28} | fail={fm!r}",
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
    slot_short = slot.replace("w6_", "", 1).split("_", 1)[0]
    rel = rp.relative_to(dl_dir)
    if len(rel.parts) == 1:
        parent_or_name = rp.name
    else:
        parent_tag = "_".join(rel.parts[:-1])
        parent_or_name = f"{parent_tag}_{rp.name}"
    prefix = f"w6_{slot_short}_"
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
                    code_str = fin.get("code_str")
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

    print("\n=== WAVE 6 HARVEST SUMMARY ===", flush=True)
    for row in summary_rows:
        print(f"  {row[0]:<27} | {row[1]:<28} | reports={row[2]} | certified={row[3]}", flush=True)
    print(f"Copied reports -> {V52_WAVE_REPORTS_DIR}: {copied_reports}", flush=True)
    print(f"Newly certified strategies saved to v5.2/strategies/: {len(saved_strategies)}", flush=True)
    for item in saved_strategies:
        print("  +", item, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Wave 6 K1 4-Slot Overnight Blitz Orchestrator")
    parser.add_argument("--dry-run", action="store_true", help="Stage & verify all 4 Wave 6 K1 scripts locally")
    parser.add_argument("--push", action="store_true", help="Sync code to K1 and push Wave 6 slots")
    parser.add_argument("--skip-sync", action="store_true", help="Skip code sync before --push")
    parser.add_argument("--slots", default="", help="Optional comma-separated subset of slot IDs")
    parser.add_argument("--status", action="store_true", help="Check live status of Wave 6 K1 slots")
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
