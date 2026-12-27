#!/usr/bin/env python3
"""
4-Experiment Placement-Mode Cloud Wave Dispatcher & Harvester
(`scripts/dispatch_placement_wave.py`)
=================================================================
Dispatches and harvests the 4-experiment `v512_nonov18_shield` (`non_ov18` + `v502-shield`)
10-year tick-exact placement-mode ablation across Kaggle accounts K1..K6
(primary `TpuV5E8` TPU VMs with automatic `CPU` fallback).

Experiments:
  1. `pm_single`       (`placement_mode="single"`, sanity parity check)
  2. `pm_confirm_25`   (`placement_mode="confirm_stop_25"`)
  3. `pm_pullback_25`  (`placement_mode="pullback_limit_25"`)
  4. `pm_partial_100`  (`placement_mode="partial_tp_100"`)

Usage (PowerShell 5.1, OPENBLAS_NUM_THREADS=1):
  .venv\\Scripts\\python.exe -u scripts/dispatch_placement_wave.py --dry-run
  .venv\\Scripts\\python.exe -u scripts/dispatch_placement_wave.py --push
  .venv\\Scripts\\python.exe -u scripts/dispatch_placement_wave.py --status
  .venv\\Scripts\\python.exe -u scripts/dispatch_placement_wave.py --harvest
"""
from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import ast
import base64
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import threading
from typing import Any, Dict, List, Optional, Sequence, Tuple
import zlib

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.dispatch_deployed_v5_backtest import (  # noqa: E402
    EXCLUDED_SYMBOLS,
    FX8_SYMBOLS,
    INNER_RUNNER_TEMPLATE,
    NON_OV18_EXCLUDE_IDS,
    OUTER_KERNEL_TEMPLATE,
    VALID_ACCELS,
    VALID_ACCOUNT_IIDS,
    _assert_safe_symbols,
    _assert_valid_account_iid,
    _atomic_write_json,
    _atomic_write_text,
    _build_embedded_audit_helpers_source,
    _exp_tokens,
    _normalize_exclude_strategies,
    _parse_accounts,
    _run_kaggle_push,
    _sanitize_audit_obj,
)
from ta_edge_sop.kaggle_accounts import (  # noqa: E402
    CODE_SYNC_SLUG,
    get_10yr_datasets,
    get_instance_info,
    run_kaggle_cli,
)
from ta_edge_sop.lib.kaggle_wave import sync_all_accounts  # noqa: E402

PLACEMENT_SCRATCH_DIR = ROOT_DIR / "scratch" / "placement_wave"
DISPATCH_MANIFEST_PATH = PLACEMENT_SCRATCH_DIR / "dispatch_manifest.json"
PLACEMENT_RESULTS_DIR = ROOT_DIR / "deployed_v5_backtest" / "results" / "placement_wave"

PLACEMENT_EXPERIMENTS: Tuple[Dict[str, Any], ...] = (
    {
        "exp_id": "pm_single",
        "iid": 2,
        "default_accel": "tpu",
        "scope": "full_10yr",
        "modes": ["v502-shield"],
        "placement_mode": "single",
        "warmup_bars": 300,
        "compounding": True,
        "spread_mult": 1.0,
        "overrides": {},
        "exclude_strategies": NON_OV18_EXCLUDE_IDS,
    },
    {
        "exp_id": "pm_confirm_25",
        "iid": 3,
        "default_accel": "tpu",
        "scope": "full_10yr",
        "modes": ["v502-shield"],
        "placement_mode": "confirm_stop_25",
        "warmup_bars": 300,
        "compounding": True,
        "spread_mult": 1.0,
        "overrides": {},
        "exclude_strategies": NON_OV18_EXCLUDE_IDS,
    },
    {
        "exp_id": "pm_pullback_25",
        "iid": 4,
        "default_accel": "tpu",
        "scope": "full_10yr",
        "modes": ["v502-shield"],
        "placement_mode": "pullback_limit_25",
        "warmup_bars": 300,
        "compounding": True,
        "spread_mult": 1.0,
        "overrides": {},
        "exclude_strategies": NON_OV18_EXCLUDE_IDS,
    },
    {
        "exp_id": "pm_partial_100",
        "iid": 5,
        "default_accel": "tpu",
        "scope": "full_10yr",
        "modes": ["v502-shield"],
        "placement_mode": "partial_tp_100",
        "warmup_bars": 300,
        "compounding": True,
        "spread_mult": 1.0,
        "overrides": {},
        "exclude_strategies": NON_OV18_EXCLUDE_IDS,
    },
)


def _pm_slug(user: str, exp_id: str) -> str:
    tokens = _exp_tokens(exp_id)
    return f"{user}/trd-pmwave-{'-'.join(tokens)}"


def _pm_title(exp_id: str) -> str:
    tokens = _exp_tokens(exp_id)
    return "TRD PMWAVE " + " ".join(tok.upper() for tok in tokens)


def _parse_experiments(expr: str = "") -> List[Dict[str, Any]]:
    by_id = {e["exp_id"]: dict(e) for e in PLACEMENT_EXPERIMENTS}
    if not expr or not str(expr).strip():
        return [dict(e) for e in PLACEMENT_EXPERIMENTS]
    out: List[Dict[str, Any]] = []
    seen = set()
    for tok in str(expr).split(","):
        eid = tok.strip()
        if not eid:
            continue
        if eid not in by_id:
            raise ValueError(f"Unknown experiment {eid!r}; expected one of {list(by_id.keys())}")
        if eid not in seen:
            seen.add(eid)
            out.append(by_id[eid])
    if not out:
        raise ValueError("No valid experiments selected.")
    return out


def build_inner_runner_source(exp_cfg: Mapping[str, Any]) -> str:
    """Renders the standalone Kaggle runner source with `placement_mode` wired into SimulationConfig."""
    helpers_src = _build_embedded_audit_helpers_source()
    cfg_clean = dict(exp_cfg)
    cfg_clean["exclude_strategies"] = _normalize_exclude_strategies(cfg_clean.get("exclude_strategies", ()))
    code = (
        INNER_RUNNER_TEMPLATE
        .replace("__EXP_ID__", str(cfg_clean["exp_id"]))
        .replace("__EXP_CONFIG_REPR__", repr(cfg_clean))
        .replace("__FX8_SYMBOLS_REPR__", repr(FX8_SYMBOLS))
        .replace("__AUDIT_HELPERS_SOURCE__", helpers_src)
    )

    replacements = [
        (
            '        "mode": modes[0] if len(modes) == 1 else "ablation",\n',
            '        "mode": modes[0] if len(modes) == 1 else "ablation",\n'
            '        "placement_mode": str(EXP_CONFIG.get("placement_mode", "single")),\n',
        ),
        (
            "            exclude_strategies=exclude_strategies,\n        )",
            "            exclude_strategies=exclude_strategies,\n"
            '            placement_mode=str(EXP_CONFIG.get("placement_mode", "single")),\n        )',
        ),
        (
            '        "exclude_strategies": list(exclude_strategies),\n',
            '        "exclude_strategies": list(exclude_strategies),\n'
            '        "placement_mode": str(EXP_CONFIG.get("placement_mode", "single")),\n',
        ),
    ]
    for old, new in replacements:
        if old not in code:
            raise RuntimeError(f"Failed to patch INNER_RUNNER_TEMPLATE snippet: {old!r}")
        code = code.replace(old, new, 1)

    ast.parse(code)
    return code


def build_kernel_bundle(
    exp_cfg: Mapping[str, Any],
    iid: int,
    accel: str = "tpu",
    *,
    work_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Builds and validates one Kaggle kernel bundle (`script` + `kernel-metadata.json`)."""
    iid_i = int(iid)
    _assert_valid_account_iid(iid_i, f"build_kernel_bundle {exp_cfg['exp_id']}")
    accel_l = str(accel).strip().lower()
    if accel_l not in VALID_ACCELS:
        raise ValueError(f"Unsupported accel={accel!r}; expected one of {VALID_ACCELS}")

    syms = _assert_safe_symbols(FX8_SYMBOLS)
    exp_id = str(exp_cfg["exp_id"])
    info = get_instance_info(iid_i)
    user = str(info["username"]).strip()
    slug = _pm_slug(user, exp_id)
    title = _pm_title(exp_id)

    inner_code = build_inner_runner_source(exp_cfg)
    inner_b64 = base64.b64encode(zlib.compress(inner_code.encode("utf-8"), level=9)).decode("ascii")

    wroot = work_dir if work_dir is not None else PLACEMENT_SCRATCH_DIR
    kdir = wroot / f"k_{exp_id}_k{iid_i}_{accel_l}"
    kdir.mkdir(parents=True, exist_ok=True)
    py_name = f"pmwave_{exp_id}.py"

    outer_code = (
        OUTER_KERNEL_TEMPLATE
        .replace("__EXP_ID__", exp_id)
        .replace("__IID__", str(iid_i))
        .replace("__ACCEL__", accel_l.upper())
        .replace("__INNER_RUNNER_B64__", repr(inner_b64))
    )
    ast.parse(outer_code)
    _atomic_write_text(kdir / py_name, outer_code)

    dataset_sources = get_10yr_datasets(
        iid_i,
        include_code_sync=True,
        include_disc_m15=False,
        symbols=list(syms),
    )
    for ds in dataset_sources:
        low_ds = ds.lower()
        if any(ex.lower() in low_ds for ex in EXCLUDED_SYMBOLS):
            raise AssertionError(f"Excluded asset reference in dataset_sources: {ds}")

    meta: Dict[str, Any] = {
        "id": slug,
        "title": title,
        "code_file": py_name,
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": False,
        "enable_tpu": accel_l == "tpu",
        "enable_internet": False,
        "dataset_sources": dataset_sources,
        "competition_sources": [],
        "kernel_sources": [],
    }
    if accel_l == "tpu":
        meta["machine_shape"] = "TpuV5E8"

    _atomic_write_json(kdir / "kernel-metadata.json", meta)
    exclude_strategies = _normalize_exclude_strategies(exp_cfg.get("exclude_strategies", ()))
    bundle = {
        "exp_id": exp_id,
        "iid": iid_i,
        "username": user,
        "accel": accel_l,
        "scope": exp_cfg["scope"],
        "modes": list(exp_cfg["modes"]),
        "placement_mode": str(exp_cfg["placement_mode"]),
        "warmup_bars": int(exp_cfg["warmup_bars"]),
        "compounding": bool(exp_cfg["compounding"]),
        "spread_mult": float(exp_cfg["spread_mult"]),
        "overrides": dict(exp_cfg["overrides"]),
        "exclude_strategies": exclude_strategies,
        "symbols": syms,
        "slug": slug,
        "title": title,
        "kdir": str(kdir),
        "py_file": str(kdir / py_name),
        "inner_code": inner_code,
        "meta": meta,
    }
    validate_kernel_bundle(bundle)
    return bundle


def validate_kernel_bundle(bundle: Mapping[str, Any]) -> None:
    """Validates AST, privacy, internet-off, title/slug, shards, K1..K6, and excluded symbols."""
    meta = dict(bundle["meta"])
    iid_i = int(bundle["iid"])
    _assert_valid_account_iid(iid_i, "validate_kernel_bundle")

    syms = _assert_safe_symbols(bundle.get("symbols", FX8_SYMBOLS))
    assert tuple(syms) == FX8_SYMBOLS, f"Expected exact 8 FX symbols, got {syms}"

    outer_code = Path(bundle["py_file"]).read_text(encoding="utf-8")
    ast.parse(outer_code)
    inner_code = str(bundle.get("inner_code", ""))
    if inner_code:
        ast.parse(inner_code)

    assert meta.get("is_private") is True, "is_private must be True"
    assert meta.get("enable_internet") is False, "enable_internet must be False"
    assert meta.get("enable_gpu") is False, "enable_gpu must be False"

    accel = str(bundle["accel"]).lower()
    if accel == "tpu":
        assert meta.get("enable_tpu") is True
        assert meta.get("machine_shape") == "TpuV5E8"
    elif accel == "cpu":
        assert meta.get("enable_tpu") is False
        assert "machine_shape" not in meta
    else:
        raise AssertionError(f"Unexpected accel={accel!r}")

    slug_parts = str(meta["id"]).split("/", 1)
    assert len(slug_parts) == 2
    slug_tail = slug_parts[1]
    title_slug = "-".join(str(meta["title"]).lower().split())
    assert title_slug == slug_tail, f"Title/slug mismatch: {title_slug!r} vs {slug_tail!r}"

    user = str(bundle["username"])
    ds = list(meta.get("dataset_sources", []))
    expected_shards = {
        "devchaudharyyy2/trd-10yr-ticks-shard-1",
        "devchaudharyyy2/trd-10yr-ticks-shard-4",
        "devchaudharyyy2/trd-10yr-ticks-shard-5",
        "devchaudharyyy2/trd-10yr-ticks-shard-6",
    }
    expected_sync = f"{user}/{CODE_SYNC_SLUG}"
    assert expected_shards.issubset(set(ds)), f"Missing expected FX8 shards in {ds}"
    assert expected_sync in ds, f"Missing code-sync dataset {expected_sync} in {ds}"
    assert len(ds) == 5, f"Expected exact 4 shards + code-sync (5 datasets), got {ds}"

    excl = _normalize_exclude_strategies(bundle.get("exclude_strategies", ()))
    assert len(excl) == 12, f"Expected 12 excluded strategies for non_ov18, got {len(excl)}"
    for sid in excl:
        for ex in EXCLUDED_SYMBOLS:
            assert ex.lower() not in sid.lower(), f"Excluded symbol {ex} in exclude_strategies: {sid}"

    full_blob = (json.dumps(meta) + "\n" + outer_code + "\n" + inner_code).lower()
    for ex in EXCLUDED_SYMBOLS:
        assert ex.lower() not in full_blob, f"Excluded symbol {ex} leaked into bundle"


def _resolve_plan_items(
    experiments: str = "",
    accounts: str = "",
    cpu_only: bool = False,
) -> List[Tuple[Dict[str, Any], int, str]]:
    exps = _parse_experiments(experiments)
    allowed_iids = _parse_accounts(accounts)
    use_override = bool(accounts and any(t.strip() for t in str(accounts).split(",")))
    plan: List[Tuple[Dict[str, Any], int, str]] = []
    for idx, exp in enumerate(exps):
        iid = allowed_iids[idx % len(allowed_iids)] if use_override else int(exp["iid"])
        _assert_valid_account_iid(iid, f"plan {exp['exp_id']}")
        accel = "cpu" if cpu_only else str(exp.get("default_accel", "tpu")).strip().lower()
        if accel not in VALID_ACCELS:
            raise ValueError(f"Unsupported default_accel={accel!r} for experiment {exp['exp_id']!r}")
        plan.append((exp, iid, accel))
    return plan


def dry_run_wave(
    *,
    experiments: str = "",
    accounts: str = "",
    cpu_only: bool = False,
    work_dir: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    plan = _resolve_plan_items(experiments=experiments, accounts=accounts, cpu_only=cpu_only)
    bundles: List[Dict[str, Any]] = []
    for exp_cfg, iid, accel in plan:
        b = build_kernel_bundle(exp_cfg, iid=iid, accel=accel, work_dir=work_dir)
        bundles.append(b)
        print(
            f"[DRY-RUN OK] K{iid} {accel.upper():<3} {b['exp_id']:<18} | "
            f"pm={b['placement_mode']:<18} | modes={b['modes']} | excl={len(b['exclude_strategies'])} | "
            f"slug={b['slug']} | datasets={len(b['meta']['dataset_sources'])}",
            flush=True,
        )
    return bundles


def _save_dispatch_manifest(dispatched: List[Dict[str, Any]], partial: bool = False) -> Path:
    PLACEMENT_SCRATCH_DIR.mkdir(parents=True, exist_ok=True)
    order_map = {e["exp_id"]: i for i, e in enumerate(PLACEMENT_EXPERIMENTS)}
    if partial and DISPATCH_MANIFEST_PATH.is_file():
        try:
            existing = json.loads(DISPATCH_MANIFEST_PATH.read_text(encoding="utf-8"))
        except Exception:
            existing = []
        if isinstance(existing, list):
            by_id = {
                str(r["exp_id"]): r
                for r in existing
                if isinstance(r, dict) and r.get("exp_id")
            }
            for r in dispatched:
                by_id[str(r["exp_id"])] = r
            merged = sorted(by_id.values(), key=lambda r: order_map.get(str(r.get("exp_id", "")), 999))
            _atomic_write_json(DISPATCH_MANIFEST_PATH, merged)
            return DISPATCH_MANIFEST_PATH

    ordered = sorted(dispatched, key=lambda r: order_map.get(str(r.get("exp_id", "")), 999))
    _atomic_write_json(DISPATCH_MANIFEST_PATH, ordered)
    return DISPATCH_MANIFEST_PATH


def _load_dispatch_manifest(experiments: str = "") -> List[Dict[str, Any]]:
    want = {e["exp_id"] for e in _parse_experiments(experiments)} if experiments.strip() else None
    if DISPATCH_MANIFEST_PATH.is_file():
        items = json.loads(DISPATCH_MANIFEST_PATH.read_text(encoding="utf-8"))
    else:
        items = []
        for exp in PLACEMENT_EXPERIMENTS:
            iid = int(exp["iid"])
            user = str(get_instance_info(iid)["username"]).strip()
            items.append({
                "exp_id": exp["exp_id"],
                "iid": iid,
                "username": user,
                "accel": str(exp.get("default_accel", "tpu")).strip().lower(),
                "slug": _pm_slug(user, exp["exp_id"]),
                "scope": exp["scope"],
                "modes": list(exp["modes"]),
                "placement_mode": str(exp["placement_mode"]),
                "exclude_strategies": list(_normalize_exclude_strategies(exp.get("exclude_strategies", ()))),
            })
    if want is not None:
        items = [it for it in items if str(it.get("exp_id")) in want]
    return items


def push_wave(
    *,
    experiments: str = "",
    accounts: str = "",
    skip_sync: bool = False,
    cpu_only: bool = False,
) -> List[Dict[str, Any]]:
    plan = _resolve_plan_items(experiments=experiments, accounts=accounts, cpu_only=cpu_only)
    fb_iids = _parse_accounts(accounts)

    if not skip_sync:
        sync_iids = sorted(set(fb_iids) | {iid for _, iid, _ in plan})
        for iid in sync_iids:
            _assert_valid_account_iid(iid, "sync_all_accounts")
        rc = sync_all_accounts(sync_iids)
        if rc != 0:
            raise RuntimeError(f"sync_all_accounts({sync_iids}) failed with rc={rc}")

    by_iid: Dict[int, List[Tuple[Dict[str, Any], int, str]]] = {}
    for exp_cfg, iid, accel in plan:
        by_iid.setdefault(iid, []).append((exp_cfg, iid, accel))

    acct_locks = {iid: threading.Lock() for iid in (set(fb_iids) | set(by_iid.keys()))}
    dispatched: List[Dict[str, Any]] = []
    needs_fallback: List[Tuple[Dict[str, Any], int, str, str]] = []

    def _run_acct_primary(acct_items: List[Tuple[Dict[str, Any], int, str]]) -> Tuple[List[Dict[str, Any]], List[Tuple[Dict[str, Any], int, str, str]]]:
        ok_l: List[Dict[str, Any]] = []
        fail_l: List[Tuple[Dict[str, Any], int, str, str]] = []
        for exp_cfg, iid, accel in acct_items:
            bundle = build_kernel_bundle(exp_cfg, iid=iid, accel=accel)
            with acct_locks[iid]:
                ok, out = _run_kaggle_push(iid, Path(bundle["kdir"]))
            print(f"[PUSH K{iid} {accel.upper():<3} {bundle['exp_id']:<18}] ok={ok} | {out}", flush=True)
            if ok:
                ok_l.append({
                    "exp_id": bundle["exp_id"],
                    "iid": iid,
                    "username": bundle["username"],
                    "accel": accel,
                    "slug": bundle["slug"],
                    "scope": bundle["scope"],
                    "modes": bundle["modes"],
                    "placement_mode": bundle["placement_mode"],
                    "warmup_bars": bundle["warmup_bars"],
                    "compounding": bundle["compounding"],
                    "spread_mult": bundle["spread_mult"],
                    "overrides": bundle["overrides"],
                    "exclude_strategies": list(bundle.get("exclude_strategies", ())),
                })
            else:
                fail_l.append((exp_cfg, iid, accel, out))
        return ok_l, fail_l

    with ThreadPoolExecutor(max_workers=max(1, len(by_iid))) as pool:
        futs = [pool.submit(_run_acct_primary, by_iid[k]) for k in sorted(by_iid)]
        for fut in futs:
            ok_l, fail_l = fut.result()
            dispatched.extend(ok_l)
            needs_fallback.extend(fail_l)

    errors: List[Tuple[str, Exception]] = []
    if needs_fallback:
        for exp_cfg, orig_iid, orig_accel, last_out in needs_fallback:
            candidates: List[Tuple[int, str]] = []
            if not cpu_only:
                if orig_accel == "tpu":
                    if orig_iid in fb_iids:
                        candidates.append((orig_iid, "cpu"))
                    for fb_iid in fb_iids:
                        if fb_iid != orig_iid:
                            candidates.append((fb_iid, "tpu"))
                    for fb_iid in fb_iids:
                        if fb_iid != orig_iid:
                            candidates.append((fb_iid, "cpu"))
                else:
                    for fb_iid in fb_iids:
                        if fb_iid != orig_iid:
                            candidates.append((fb_iid, "cpu"))
                    for fb_iid in fb_iids:
                        if fb_iid != orig_iid:
                            candidates.append((fb_iid, "tpu"))
            else:
                for fb_iid in fb_iids:
                    if fb_iid != orig_iid:
                        candidates.append((fb_iid, "cpu"))

            succeeded = False
            for fb_iid, fb_accel in candidates:
                bundle = build_kernel_bundle(exp_cfg, iid=fb_iid, accel=fb_accel)
                with acct_locks[fb_iid]:
                    ok, out = _run_kaggle_push(fb_iid, Path(bundle["kdir"]))
                last_out = out
                print(
                    f"  [FALLBACK K{fb_iid} {fb_accel.upper():<3} {bundle['exp_id']:<18}] ok={ok} | {out}",
                    flush=True,
                )
                if ok:
                    dispatched.append({
                        "exp_id": bundle["exp_id"],
                        "iid": fb_iid,
                        "username": bundle["username"],
                        "accel": fb_accel,
                        "slug": bundle["slug"],
                        "scope": bundle["scope"],
                        "modes": bundle["modes"],
                        "placement_mode": bundle["placement_mode"],
                        "warmup_bars": bundle["warmup_bars"],
                        "compounding": bundle["compounding"],
                        "spread_mult": bundle["spread_mult"],
                        "overrides": bundle["overrides"],
                        "exclude_strategies": list(bundle.get("exclude_strategies", ())),
                    })
                    succeeded = True
                    break
            if not succeeded:
                errors.append((str(exp_cfg["exp_id"]), RuntimeError(f"Push failed: {last_out}")))

    if dispatched:
        mp_path = _save_dispatch_manifest(dispatched, partial=bool(experiments.strip()))
        print(f"[PLACEMENT WAVE DISPATCHED] {len(dispatched)}/{len(plan)} experiments -> {mp_path}", flush=True)
    if errors:
        raise RuntimeError("; ".join(f"{eid}: {exc}" for eid, exc in errors))
    return dispatched


def status_wave(*, experiments: str = "") -> Dict[str, str]:
    items = _load_dispatch_manifest(experiments=experiments)
    states: Dict[str, str] = {}

    def _one(it: Mapping[str, Any]) -> Tuple[int, str, str, str, str]:
        iid = int(it["iid"])
        _assert_valid_account_iid(iid, "status_wave")
        eid = str(it["exp_id"])
        accel = str(it.get("accel", "tpu"))
        slug = str(it["slug"])
        res = run_kaggle_cli(iid, ["kernels", "status", slug], check=False, capture_output=True)
        return iid, eid, accel, slug, (res.stdout or res.stderr or "").strip()

    with ThreadPoolExecutor(max_workers=min(8, max(1, len(items)))) as pool:
        for iid, eid, accel, slug, msg in pool.map(_one, items):
            states[eid] = msg
            print(f"[STATUS K{iid} {accel.upper():<3} {eid:<18}] {slug} -> {msg}", flush=True)
    return states


def build_placement_master_report(results_root: Optional[Path] = None) -> Dict[str, Any]:
    """Aggregates all harvested `deployment_extended_audit.json` files into PLACEMENT_MASTER_REPORT.{json,csv}."""
    root = results_root if results_root is not None else PLACEMENT_RESULTS_DIR
    root.mkdir(parents=True, exist_ok=True)

    comparison_rows: List[Dict[str, Any]] = []
    experiments_map: Dict[str, Any] = {}

    for exp_cfg in PLACEMENT_EXPERIMENTS:
        eid = str(exp_cfg["exp_id"])
        exp_dir = root / eid
        audit_p = exp_dir / "deployment_extended_audit.json"
        if not audit_p.is_file() and exp_dir.is_dir():
            audit_p = next(exp_dir.rglob("deployment_extended_audit.json"), audit_p)
        if not audit_p.is_file():
            continue

        payload = json.loads(audit_p.read_text(encoding="utf-8"))
        experiments_map[eid] = payload
        modes_dict = payload.get("modes") or {}
        for mode_name, maudit in modes_dict.items():
            splits = maudit.get("splits") or {}
            full_m = splits.get("full_period") or maudit.get("r_curve") or {}
            hold_m = splits.get("blind_holdout") or {}
            disc_m = splits.get("discovery_only") or {}
            conc = maudit.get("concurrency") or {}
            groups = maudit.get("groups") or {}
            t15r = groups.get("top_15_realized") or {}
            t15c = groups.get("top_15_conviction") or {}
            ga = maudit.get("guard_audit") or {}
            smart = ga.get("smart_actions") or {}

            excl_raw = payload.get("exclude_strategies")
            if excl_raw is None:
                excl_raw = (maudit.get("settings") or {}).get("exclude_strategies")
            if excl_raw is None:
                excl_raw = exp_cfg.get("exclude_strategies", ())
            exclude_strategies_count = len(_normalize_exclude_strategies(excl_raw))

            row = _sanitize_audit_obj({
                "exp_id": eid,
                "placement_mode": payload.get("placement_mode", exp_cfg["placement_mode"]),
                "scope": payload.get("scope", exp_cfg["scope"]),
                "mode": mode_name,
                "warmup_bars": payload.get("warmup_bars", exp_cfg["warmup_bars"]),
                "compounding": payload.get("compounding", exp_cfg["compounding"]),
                "spread_mult": payload.get("spread_mult", exp_cfg["spread_mult"]),
                "exclude_strategies_count": exclude_strategies_count,
                "trades": full_m.get("trades", 0),
                "win_rate_pct": full_m.get("win_rate_pct", 0.0),
                "net_pips": full_m.get("net_pips", 0.0),
                "max_dd_pips": full_m.get("max_dd_pips", 0.0),
                "total_r": full_m.get("total_r", 0.0),
                "ann_r": full_m.get("ann_r", 0.0),
                "max_dd_r": full_m.get("max_dd_r", 0.0),
                "calmar_r": full_m.get("calmar_r", 0.0),
                "exp_r": full_m.get("exp_r", 0.0),
                "profit_factor_r": full_m.get("profit_factor_r", 0.0),
                "sharpe": full_m.get("sharpe", 0.0),
                "sortino": full_m.get("sortino", 0.0),
                "implied_fixed_return_pct": full_m.get("implied_fixed_return_pct", 0.0),
                "implied_fixed_max_dd_pct": full_m.get("implied_fixed_max_dd_pct", 0.0),
                "compounded_return_pct": full_m.get("compounded_return_pct", 0.0),
                "compounded_max_dd_pct": full_m.get("compounded_max_dd_pct", 0.0),
                "holdout_trades": hold_m.get("trades", 0),
                "holdout_years": hold_m.get("years", 0.0),
                "holdout_total_r": hold_m.get("total_r", 0.0),
                "holdout_ann_r": hold_m.get("ann_r", 0.0),
                "holdout_max_dd_r": hold_m.get("max_dd_r", 0.0),
                "holdout_calmar_r": hold_m.get("calmar_r", 0.0),
                "holdout_exp_r": hold_m.get("exp_r", 0.0),
                "holdout_pf_r": hold_m.get("profit_factor_r", 0.0),
                "holdout_sharpe": hold_m.get("sharpe", 0.0),
                "holdout_compounded_return_pct": hold_m.get("compounded_return_pct", 0.0),
                "holdout_compounded_max_dd_pct": hold_m.get("compounded_max_dd_pct", 0.0),
                "disc_trades": disc_m.get("trades", 0),
                "disc_total_r": disc_m.get("total_r", 0.0),
                "disc_ann_r": disc_m.get("ann_r", 0.0),
                "disc_calmar_r": disc_m.get("calmar_r", 0.0),
                "disc_pf_r": disc_m.get("profit_factor_r", 0.0),
                "active_strategies_count": conc.get("active_strategies_count", 0),
                "avg_smart_lot_scale": conc.get("avg_smart_lot_scale", 1.0),
                "tapered_entries_pct": conc.get("tapered_entries_pct", 0.0),
                "peak_concurrent_open": conc.get("peak_concurrent_open", 0),
                "avg_concurrent_open": conc.get("avg_concurrent_open", 0.0),
                "guard_blocks_total": ga.get("total_guard_blocks", 0),
                "smart_actions_total": sum(int(v) for v in smart.values()) if isinstance(smart, Mapping) else 0,
                "top15_realized_net_pips": t15r.get("net_pips", 0.0),
                "top15_realized_total_r": t15r.get("total_r", 0.0),
                "top15_conviction_net_pips": t15c.get("net_pips", 0.0),
                "top15_conviction_total_r": t15c.get("total_r", 0.0),
            })
            comparison_rows.append(row)

    report = _sanitize_audit_obj({
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "experiments_harvested": list(experiments_map.keys()),
        "comparison_rows": comparison_rows,
        "experiments": experiments_map,
    })

    json_text = json.dumps(report, indent=2).replace("$", "")
    _atomic_write_text(root / "PLACEMENT_MASTER_REPORT.json", json_text)

    csv_path = root / "PLACEMENT_MASTER_REPORT.csv"
    if comparison_rows:
        fieldnames = list(comparison_rows[0].keys())
        with open(csv_path, "w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            for r in comparison_rows:
                clean_r = {k: (str(v).replace("$", "") if isinstance(v, str) else v) for k, v in r.items()}
                writer.writerow(clean_r)
    else:
        _atomic_write_text(csv_path, "exp_id,placement_mode,scope,mode,exclude_strategies_count,trades,total_r\n")

    return report


def harvest_wave(*, experiments: str = "") -> Dict[str, Any]:
    items = _load_dispatch_manifest(experiments=experiments)
    PLACEMENT_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    acct_locks = {int(it["iid"]): threading.Lock() for it in items}

    def _fetch(it: Mapping[str, Any]) -> Tuple[Mapping[str, Any], Path, int, str]:
        iid = int(it["iid"])
        _assert_valid_account_iid(iid, "harvest_wave")
        eid = str(it["exp_id"])
        slug = str(it["slug"])
        out_dir = PLACEMENT_RESULTS_DIR / eid
        out_dir.mkdir(parents=True, exist_ok=True)
        with acct_locks[iid]:
            res = run_kaggle_cli(iid, ["kernels", "output", slug, "-p", str(out_dir)], check=False, capture_output=True)
        return it, out_dir, res.returncode, (res.stdout or res.stderr or "").strip()

    with ThreadPoolExecutor(max_workers=min(8, max(1, len(items)))) as pool:
        fetched = list(pool.map(_fetch, items))

    for it, out_dir, rc, msg in fetched:
        eid = str(it["exp_id"])
        audit_p = out_dir / "deployment_extended_audit.json"
        if not audit_p.is_file():
            audit_p = next(out_dir.rglob("deployment_extended_audit.json"), audit_p)
        if audit_p.is_file():
            print(f"[HARVEST OK]   K{it['iid']} {eid:<18} -> {audit_p}", flush=True)
        else:
            print(f"[HARVEST MISS] K{it['iid']} {eid:<18} rc={rc} | {msg}", flush=True)

    report = build_placement_master_report(PLACEMENT_RESULTS_DIR)
    print(
        f"[PLACEMENT MASTER REPORT] {len(report['experiments_harvested'])}/{len(PLACEMENT_EXPERIMENTS)} experiments -> "
        f"{PLACEMENT_RESULTS_DIR / 'PLACEMENT_MASTER_REPORT.json'}",
        flush=True,
    )
    return report


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="4-Experiment v512_nonov18_shield Placement-Mode Cloud Wave Dispatcher & Harvester",
    )
    parser.add_argument("--experiments", default="", help="Comma-separated experiment IDs (default: all 4).")
    parser.add_argument("--accounts", default="", help="Comma-separated Kaggle account IIDs (default: 2,3,4,5,6,1).")
    parser.add_argument("--cpu-only", action="store_true", help="Force CPU accel instead of primary TpuV5E8.")
    parser.add_argument("--dry-run", action="store_true", help="Build and validate all kernel bundles without pushing.")
    parser.add_argument("--push", action="store_true", help="Sync code and push experiments across K1..K6 (TPU -> CPU fallback).")
    parser.add_argument("--skip-sync", action="store_true", help="Skip sync_all_accounts before --push.")
    parser.add_argument("--status", action="store_true", help="Check live Kaggle kernel status.")
    parser.add_argument("--harvest", action="store_true", help="Harvest completed kernel outputs and build PLACEMENT_MASTER_REPORT.")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if not (args.dry_run or args.push or args.status or args.harvest):
        parser.print_help()
        return 1

    if args.dry_run:
        dry_run_wave(experiments=args.experiments, accounts=args.accounts, cpu_only=args.cpu_only)
    if args.push:
        push_wave(
            experiments=args.experiments,
            accounts=args.accounts,
            skip_sync=args.skip_sync,
            cpu_only=args.cpu_only,
        )
    if args.status:
        status_wave(experiments=args.experiments)
    if args.harvest:
        harvest_wave(experiments=args.experiments)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
