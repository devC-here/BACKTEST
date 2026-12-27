#!/usr/bin/env python3
"""
Kaggle K2..K5 Dukascopy Macro & Equity Dataset Dispatcher (`scripts/dispatch_kaggle_macro_datasets.py`)
====================================================================================================
Launches 4 internet-enabled (`enable_internet: true`, `is_private: true`) Kaggle kernels in parallel
across K2..K5 to download weekly Dukascopy `.bi5` ticks, convert them to delta-compressed parquets
with `split_10yr_100_100.json` and `audit_<SYM>.json`, and publish private dataset shards to all 5
Kaggle accounts (`K1..K5`):

  - K2 (`energy`) : `BCOUSD, WTIUSD, NGASUSD` -> `trd-10yr-macro-energy`
  - K3 (`metals`) : `XAUUSD, XAGUSD`          -> `trd-10yr-macro-metals`
  - K4 (`indices`): `UKXGBP, FRXEUR, HKXHKD, SPXUSD` -> `trd-10yr-macro-indices`
  - K5 (`stocks`) : `AAPL, MSFT, NVDA, TSLA`  -> `trd-10yr-macro-stocks`

Usage (PowerShell 5.1, OPENBLAS_NUM_THREADS=1):
  .venv\\Scripts\\python.exe -u scripts/dispatch_kaggle_macro_datasets.py --dry-run
  .venv\\Scripts\\python.exe -u scripts/dispatch_kaggle_macro_datasets.py --push --sync
  .venv\\Scripts\\python.exe -u scripts/dispatch_kaggle_macro_datasets.py --status
  .venv\\Scripts\\python.exe -u scripts/dispatch_kaggle_macro_datasets.py --harvest-audit
  .venv\\Scripts\\python.exe -u scripts/dispatch_kaggle_macro_datasets.py --shards energy,metals --dry-run
"""
from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import ast
import base64
from concurrent.futures import ThreadPoolExecutor
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ta_edge_sop.four_frontiers.dukascopy_macro_downloader import (  # noqa: E402
    EXCLUDED_SYMBOLS,
    MACRO_SPECS,
    get_macro_spec,
)
from ta_edge_sop.kaggle_accounts import (  # noqa: E402
    CODE_SYNC_SLUG,
    get_instance_info,
    run_kaggle_cli,
)
from ta_edge_sop.lib.kaggle_wave import sync_all_accounts  # noqa: E402


SHARDS: List[Dict[str, Any]] = [
    {
        "shard": "energy",
        "iid": 2,
        "dataset_slug": "trd-10yr-macro-energy",
        "dataset_title": "TRD 10YR Macro Energy",
        "symbols": ["BCOUSD", "WTIUSD", "NGASUSD"],
        "max_workers": 3,
        "min_interval_s": 0.14,
    },
    {
        "shard": "metals",
        "iid": 3,
        "dataset_slug": "trd-10yr-macro-metals",
        "dataset_title": "TRD 10YR Macro Metals",
        "symbols": ["XAUUSD", "XAGUSD"],
        "max_workers": 3,
        "min_interval_s": 0.14,
    },
    {
        "shard": "indices",
        "iid": 4,
        "dataset_slug": "trd-10yr-macro-indices",
        "dataset_title": "TRD 10YR Macro Indices",
        "symbols": ["UKXGBP", "FRXEUR", "HKXHKD", "SPXUSD"],
        "max_workers": 3,
        "min_interval_s": 0.14,
    },
    {
        "shard": "stocks",
        "iid": 5,
        "dataset_slug": "trd-10yr-macro-stocks",
        "dataset_title": "TRD 10YR Macro Stocks",
        "symbols": ["AAPL", "MSFT", "NVDA", "TSLA"],
        "max_workers": 3,
        "min_interval_s": 0.14,
    },
]
SHARD_MAP: Dict[str, Dict[str, Any]] = {str(s["shard"]): s for s in SHARDS}

_PER_SYMBOL_ASSIGNMENTS: List[Tuple[int, Tuple[str, ...]]] = [
    (1, ("AAPL",)),
    (2, ("BCOUSD", "WTIUSD", "NGASUSD", "XAUUSD")),
    (3, ("XAGUSD", "UKXGBP", "FRXEUR", "NVDA")),
    (4, ("HKXHKD", "SPXUSD", "TSLA")),
    (5, ("MSFT",)),
]
PER_SYMBOL_SHARDS: List[Dict[str, Any]] = [
    {
        "shard": sym.lower(),
        "iid": iid,
        "dataset_slug": f"trd-10yr-macro-{sym.lower()}",
        "dataset_title": f"TRD 10YR Macro {sym}",
        "symbols": [sym],
        "max_workers": 2,
        "min_interval_s": 0.25,
    }
    for iid, syms in _PER_SYMBOL_ASSIGNMENTS
    for sym in syms
]
PER_SYMBOL_SHARD_MAP: Dict[str, Dict[str, Any]] = {
    str(s["shard"]): s for s in PER_SYMBOL_SHARDS
}
ALL_SHARDS_ORDER: Dict[str, int] = {
    str(s["shard"]): idx for idx, s in enumerate(PER_SYMBOL_SHARDS + SHARDS)
}

KERNEL_WORK_ROOT = ROOT_DIR / "scratch" / "macro_dl_kernels"
MANIFEST_PATH = KERNEL_WORK_ROOT / "dispatch_macro_dl.json"
AUDIT_HARVEST_DIR = ROOT_DIR / "v5.0" / "four_frontiers" / "macro_datasets_audit"


KERNEL_TEMPLATE = r'''#!/usr/bin/env python3
"""Dukascopy Macro Dataset Downloader Kernel: __SHARD__ (K__IID__)"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import base64
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

SHARD_NAME = "__SHARD__"
DATASET_SLUG = "__DATASET_SLUG__"
DATASET_TITLE = "__DATASET_TITLE__"
SYMBOLS = __SYMBOLS__
MAX_WORKERS = __MAX_WORKERS__
MIN_INTERVAL_S = __MIN_INTERVAL_S__
TOKENS_B64 = "__TOKENS_B64__"


def _locate_code_sync() -> Path:
    k_in = Path("/kaggle/input")
    for p in k_in.iterdir():
        if "trd-10yr-code-sync" in p.name or (p / "ta_edge_sop").exists():
            return p
    for p in k_in.rglob("ta_edge_sop"):
        if p.is_dir():
            return p.parent
    raise FileNotFoundError("Could not locate trd-10yr-code-sync under /kaggle/input")


def _push_dataset_to_account(stage_dir: Path, acct: dict, tok_dir: Path) -> None:
    user = acct["username"]
    meta = {
        "title": DATASET_TITLE,
        "id": f"{user}/{DATASET_SLUG}",
        "licenses": [{"name": "CC0-1.0"}],
    }
    (stage_dir / "dataset-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    tok_file = tok_dir / f"tok_k{acct['id']}.txt"
    tok_file.write_text(acct["token"], encoding="utf-8")
    env = os.environ.copy()
    env["KAGGLE_API_TOKEN"] = str(tok_file)

    t0 = time.time()
    r = subprocess.run(
        ["kaggle", "datasets", "create", "-p", str(stage_dir), "--dir-mode", "zip"],
        env=env, text=True, capture_output=True,
    )
    out = (r.stdout or "") + "\n" + (r.stderr or "")
    if r.returncode != 0 and ("already exists" in out.lower() or "409" in out):
        r = subprocess.run(
            ["kaggle", "datasets", "version", "-p", str(stage_dir), "--dir-mode", "zip", "-m", "Dukascopy macro 10yr dual-era update"],
            env=env, text=True, capture_output=True,
        )
        out = (r.stdout or "") + "\n" + (r.stderr or "")
    dt = time.time() - t0
    if r.returncode != 0:
        raise RuntimeError(f"Failed pushing {user}/{DATASET_SLUG} ({dt:.1f}s): {out.strip()}")
    print(f"[PUSHED] {user}/{DATASET_SLUG} ({','.join(SYMBOLS)}) in {dt:.1f}s", flush=True)


def main() -> None:
    code_src = _locate_code_sync()
    work_repo = Path("/tmp/repo")
    if work_repo.exists():
        shutil.rmtree(work_repo, ignore_errors=True)
    shutil.copytree(code_src, work_repo)
    os.chdir(work_repo)
    sys.path.insert(0, str(work_repo))

    from ta_edge_sop.four_frontiers.dukascopy_macro_downloader import (
        download_symbol_to_dir,
        get_macro_spec,
    )
    from tick_engine.core.dataloader import load_ticks

    stage_dir = Path("/tmp/macro_stage") / SHARD_NAME
    if stage_dir.exists():
        shutil.rmtree(stage_dir, ignore_errors=True)
    stage_dir.mkdir(parents=True, exist_ok=True)

    working_dir = Path("/kaggle/working")
    working_dir.mkdir(parents=True, exist_ok=True)

    for sym in SYMBOLS:
        t0 = time.time()
        sym_dir = stage_dir / sym
        spec = get_macro_spec(sym)
        dl_stats = download_symbol_to_dir(
            symbol=sym,
            out_dir=sym_dir,
            max_workers=MAX_WORKERS,
            overwrite=False,
            manifest_only=False,
            min_interval_s=MIN_INTERVAL_S,
        )
        pqs = sorted(sym_dir.rglob("week_*.parquet"))
        total_bytes = sum(p.stat().st_size for p in pqs)
        sample_ok = False
        sample_ticks = 0
        if pqs:
            sample_p = pqs[len(pqs) // 2]
            ticks = load_ticks(str(sample_p))
            sample_ticks = int(len(ticks))
            sample_ok = bool(sample_ticks > 0 and (ticks["ask"] >= ticks["bid"]).all())

        audit = {
            "shard": SHARD_NAME,
            "symbol": sym,
            "dukascopy_symbol": spec.dukascopy_symbol,
            "asset_class": spec.asset_class,
            "skip_last_2yr": spec.skip_last_2yr,
            "eras": dl_stats.get("eras", {}),
            "summary": dl_stats.get("summary", {}),
            "parquet_count": len(pqs),
            "total_bytes": total_bytes,
            "sample_roundtrip_ok": sample_ok,
            "sample_ticks": sample_ticks,
            "elapsed_s": round(time.time() - t0, 2),
        }
        audit_text = json.dumps(audit, indent=2)
        (sym_dir / f"audit_{sym}.json").write_text(audit_text, encoding="utf-8")
        (working_dir / f"audit_{sym}.json").write_text(audit_text, encoding="utf-8")
        print(
            f"[DOWNLOADED] {sym}: parquets={len(pqs)} bytes={total_bytes} "
            f"sample_ok={sample_ok} elapsed={audit['elapsed_s']}s",
            flush=True,
        )

    if TOKENS_B64 == "DRY_RUN_PLACEHOLDER":
        print("[DRY_RUN_PLACEHOLDER] Skipping dataset upload.", flush=True)
        return

    tok_dir = Path("/tmp/macro_tokens")
    tok_dir.mkdir(parents=True, exist_ok=True)
    acct_tokens = json.loads(base64.b64decode(TOKENS_B64).decode("utf-8"))
    for acct in acct_tokens:
        _push_dataset_to_account(stage_dir, acct, tok_dir)

    shutil.rmtree(stage_dir, ignore_errors=True)
    shutil.rmtree(tok_dir, ignore_errors=True)
    print(f"[SHARD {SHARD_NAME} DONE]", flush=True)


if __name__ == "__main__":
    main()
'''


def _parse_shards(shards_arg: str, mode: str = "per-symbol") -> List[Dict[str, Any]]:
    pool = PER_SYMBOL_SHARDS if mode == "per-symbol" else SHARDS
    smap = PER_SYMBOL_SHARD_MAP if mode == "per-symbol" else SHARD_MAP
    sym_to_shard = {sym.lower(): sh for sh in pool for sym in sh["symbols"]}

    raw = shards_arg.strip().lower()
    if not raw or raw == "all":
        return list(pool)
    selected: List[Dict[str, Any]] = []
    seen = set()
    for tok in raw.split(","):
        name = tok.strip().lower()
        if not name:
            continue
        if name in smap:
            matches = [smap[name]]
        elif name in sym_to_shard:
            matches = [sym_to_shard[name]]
        elif mode == "per-symbol" and name in SHARD_MAP:
            matches = [PER_SYMBOL_SHARD_MAP[s.lower()] for s in SHARD_MAP[name]["symbols"]]
        else:
            valid = sorted(set(smap.keys()) | set(sym_to_shard.keys()))
            raise ValueError(f"Unknown shard/symbol {name!r} for mode={mode}; expected one of {valid} or 'all'.")
        for sh in matches:
            sh_key = str(sh["shard"])
            if sh_key not in seen:
                seen.add(sh_key)
                selected.append(sh)
    return selected


def _encode_all_account_tokens() -> str:
    acct_tokens: List[Dict[str, Any]] = []
    for inst in (1, 2, 3, 4, 5):
        info = get_instance_info(inst)
        tok = Path(str(info["token_file"])).read_text(encoding="utf-8").strip()
        acct_tokens.append({"id": inst, "username": str(info["username"]), "token": tok})
    return base64.b64encode(json.dumps(acct_tokens).encode("utf-8")).decode("ascii")


def _kernel_slug(user: str, shard_name: str) -> str:
    return f"{user}/trd-10yr-macro-dl-{shard_name}"


def _kernel_title(shard_name: str) -> str:
    return f"TRD 10YR Macro DL {shard_name.capitalize()}"


def build_kernel_bundle(
    shard_cfg: Dict[str, Any],
    tokens_b64: str = "DRY_RUN_PLACEHOLDER",
    work_root: Optional[Path] = None,
) -> Dict[str, Any]:
    shard_name = str(shard_cfg["shard"])
    iid = int(shard_cfg["iid"])
    symbols = [str(s).upper() for s in shard_cfg["symbols"]]
    for sym in symbols:
        if sym in EXCLUDED_SYMBOLS:
            raise AssertionError(f"Excluded symbol in shard {shard_name}: {sym}")
        get_macro_spec(sym)

    wroot = work_root if work_root is not None else KERNEL_WORK_ROOT
    info = get_instance_info(iid)
    user = str(info["username"])
    slug = _kernel_slug(user, shard_name)
    title = _kernel_title(shard_name)
    py_name = f"dl_macro_{shard_name}.py"

    kdir = wroot / f"k{iid}_{shard_name}"
    kdir.mkdir(parents=True, exist_ok=True)

    max_workers = int(shard_cfg.get("max_workers", 3))
    min_interval_s = float(shard_cfg.get("min_interval_s", 0.14))

    code = (
        KERNEL_TEMPLATE
        .replace("__SHARD__", shard_name)
        .replace("__IID__", str(iid))
        .replace("__DATASET_SLUG__", str(shard_cfg["dataset_slug"]))
        .replace("__DATASET_TITLE__", str(shard_cfg["dataset_title"]))
        .replace("__SYMBOLS__", json.dumps(symbols))
        .replace("__MAX_WORKERS__", str(max_workers))
        .replace("__MIN_INTERVAL_S__", str(min_interval_s))
        .replace("__TOKENS_B64__", tokens_b64)
    )
    ast.parse(code)
    py_file = kdir / py_name
    py_file.write_text(code, encoding="utf-8")

    dataset_sources = [f"{user}/{CODE_SYNC_SLUG}"]
    meta: Dict[str, Any] = {
        "id": slug,
        "title": title,
        "code_file": py_name,
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": False,
        "enable_tpu": False,
        "enable_internet": True,
        "dataset_sources": dataset_sources,
        "competition_sources": [],
        "kernel_sources": [],
    }
    (kdir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return {
        "shard": shard_name,
        "iid": iid,
        "username": user,
        "symbols": symbols,
        "dataset_slug": str(shard_cfg["dataset_slug"]),
        "slug": slug,
        "kdir": str(kdir),
        "py_file": str(py_file),
        "max_workers": max_workers,
        "min_interval_s": min_interval_s,
        "meta": meta,
    }


def validate_kernel_bundle(bundle: Dict[str, Any]) -> None:
    meta = bundle["meta"]
    code = Path(bundle["py_file"]).read_text(encoding="utf-8")
    ast.parse(code)

    assert meta["is_private"] is True, "is_private must be True"
    assert meta["enable_internet"] is True, "enable_internet must be True"
    assert meta["enable_gpu"] is False, "enable_gpu must be False"
    assert meta["enable_tpu"] is False, "enable_tpu must be False"

    expected_slug = meta["id"].split("/", 1)[1]
    expected_from_title = "-".join(meta["title"].lower().split())
    assert expected_slug == expected_from_title, f"Title/slug mismatch: {expected_slug} vs {expected_from_title}"

    expected_ds = [f"{bundle['username']}/{CODE_SYNC_SLUG}"]
    assert meta["dataset_sources"] == expected_ds, f"Unexpected dataset_sources: {meta['dataset_sources']}"

    raw_meta = json.dumps(meta).lower()
    for ex in EXCLUDED_SYMBOLS:
        assert ex.lower() not in raw_meta, f"Excluded symbol {ex} found in metadata"
    for sym in bundle["symbols"]:
        assert sym in MACRO_SPECS, f"Symbol {sym} not in MACRO_SPECS"


def dry_run_macro_dispatch(shards: List[Dict[str, Any]], work_root: Optional[Path] = None) -> List[Dict[str, Any]]:
    bundles: List[Dict[str, Any]] = []
    for sh in shards:
        b = build_kernel_bundle(sh, tokens_b64="DRY_RUN_PLACEHOLDER", work_root=work_root)
        validate_kernel_bundle(b)
        bundles.append(b)
        print(
            f"[DRY-RUN OK] K{b['iid']} {b['shard']:<7} | slug={b['slug']} | "
            f"dataset={b['dataset_slug']} | symbols={','.join(b['symbols'])} | "
            f"internet={b['meta']['enable_internet']} private={b['meta']['is_private']}",
            flush=True,
        )
    return bundles


def _save_manifest(entries: List[Dict[str, Any]], partial: bool) -> Path:
    KERNEL_WORK_ROOT.mkdir(parents=True, exist_ok=True)
    if partial and MANIFEST_PATH.exists():
        try:
            existing = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        except Exception:
            existing = []
        by_shard = {str(e["shard"]): e for e in existing if isinstance(e, dict) and e.get("shard")}
        for e in entries:
            by_shard[str(e["shard"])] = e
        merged = sorted(by_shard.values(), key=lambda r: ALL_SHARDS_ORDER.get(str(r.get("shard", "")), 999))
    else:
        merged = sorted(entries, key=lambda r: ALL_SHARDS_ORDER.get(str(r.get("shard", "")), 999))
    MANIFEST_PATH.write_text(json.dumps(merged, indent=2), encoding="utf-8")
    return MANIFEST_PATH


def _load_manifest(shards: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    want = {str(s["shard"]) for s in shards}
    if MANIFEST_PATH.exists():
        items = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        filtered = [it for it in items if str(it.get("shard", "")) in want]
        if len(filtered) == len(want):
            return filtered
    out: List[Dict[str, Any]] = []
    for sh in shards:
        iid = int(sh["iid"])
        user = str(get_instance_info(iid)["username"])
        out.append({
            "shard": sh["shard"],
            "iid": iid,
            "symbols": sh["symbols"],
            "dataset_slug": sh["dataset_slug"],
            "slug": _kernel_slug(user, str(sh["shard"])),
        })
    return out


def push_macro_dispatch(shards: List[Dict[str, Any]], do_sync: bool) -> None:
    if do_sync:
        insts = sorted({int(sh["iid"]) for sh in shards})
        rc = sync_all_accounts(insts)
        if rc != 0:
            raise RuntimeError(f"Code sync failed with exit code {rc}")

    tokens_b64 = _encode_all_account_tokens()

    def _push_one(sh: Dict[str, Any]) -> Dict[str, Any]:
        b = build_kernel_bundle(sh, tokens_b64=tokens_b64)
        validate_kernel_bundle(b)
        iid = int(b["iid"])
        res = run_kaggle_cli(iid, ["kernels", "push", "-p", b["kdir"]], check=False, capture_output=True)
        out = ((res.stdout or "") + "\n" + (res.stderr or "")).strip()
        ok = (res.returncode == 0) and ("kernel push error" not in out.lower()) and ("error:" not in out.lower())
        print(f"[PUSH K{iid} {b['shard']:<7}] ok={ok} | {out}", flush=True)
        if not ok:
            raise RuntimeError(f"Push failed for shard={b['shard']} (K{iid}): {out}")
        return {
            "shard": b["shard"],
            "iid": iid,
            "symbols": b["symbols"],
            "dataset_slug": b["dataset_slug"],
            "slug": b["slug"],
        }

    dispatched: List[Dict[str, Any]] = []
    errors: List[Tuple[str, Exception]] = []
    with ThreadPoolExecutor(max_workers=min(8, max(1, len(shards)))) as pool:
        futs = [(str(sh["shard"]), pool.submit(_push_one, sh)) for sh in shards]
        for sh_name, fut in futs:
            try:
                dispatched.append(fut.result())
            except Exception as exc:
                errors.append((sh_name, exc))

    if dispatched:
        p = _save_manifest(dispatched, partial=True)
        print(f"[MACRO DISPATCH SAVED] {len(dispatched)}/{len(shards)} -> {p}", flush=True)
    if errors:
        raise RuntimeError("; ".join(f"{s}: {e}" for s, e in errors))


def status_macro_dispatch(shards: List[Dict[str, Any]]) -> Dict[str, str]:
    items = _load_manifest(shards)
    states: Dict[str, str] = {}

    def _one(it: Dict[str, Any]) -> Tuple[int, str, str]:
        iid, sh_name, slug = int(it["iid"]), str(it["shard"]), str(it["slug"])
        res = run_kaggle_cli(iid, ["kernels", "status", slug], check=False, capture_output=True)
        return iid, sh_name, (res.stdout or res.stderr or "").strip()

    with ThreadPoolExecutor(max_workers=min(8, max(1, len(items)))) as pool:
        for iid, sh_name, msg in pool.map(_one, items):
            states[sh_name] = msg
            print(f"[STATUS K{iid} {sh_name:<7}] {msg}", flush=True)
    return states


def supersede_legacy_kernels(
    dry_run: bool = False,
    work_root: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    """Push a no-op script to the 4 legacy class-level kernel slugs so they stop hitting Dukascopy."""
    wroot = work_root if work_root is not None else KERNEL_WORK_ROOT
    bundles: List[Dict[str, Any]] = []
    for sh in SHARDS:
        shard_name = str(sh["shard"])
        iid = int(sh["iid"])
        user = str(get_instance_info(iid)["username"])
        slug = _kernel_slug(user, shard_name)
        title = _kernel_title(shard_name)
        py_name = f"supersede_{shard_name}.py"
        kdir = wroot / f"supersede_k{iid}_{shard_name}"
        kdir.mkdir(parents=True, exist_ok=True)
        code = "print('superseded by 13-shard per-symbol pipeline')\n"
        ast.parse(code)
        py_file = kdir / py_name
        py_file.write_text(code, encoding="utf-8")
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
            "dataset_sources": [],
            "competition_sources": [],
            "kernel_sources": [],
        }
        (kdir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        bundles.append({"shard": shard_name, "iid": iid, "slug": slug, "kdir": str(kdir), "meta": meta})

    if dry_run:
        for b in bundles:
            print(f"[DRY-RUN SUPERSEDE OK] K{b['iid']} {b['shard']:<7} | slug={b['slug']}", flush=True)
        return bundles

    def _push_one(b: Dict[str, Any]) -> None:
        iid = int(b["iid"])
        res = run_kaggle_cli(iid, ["kernels", "push", "-p", b["kdir"]], check=False, capture_output=True)
        out = ((res.stdout or "") + "\n" + (res.stderr or "")).strip()
        ok = (res.returncode == 0) and ("kernel push error" not in out.lower()) and ("error:" not in out.lower())
        print(f"[SUPERSEDE K{iid} {b['shard']:<7}] ok={ok} | {out}", flush=True)
        if not ok:
            raise RuntimeError(f"Supersede push failed for {b['slug']} (K{iid}): {out}")

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(_push_one, bundles))
    return bundles


def harvest_audit_macro_dispatch(shards: List[Dict[str, Any]]) -> Dict[str, Any]:
    items = _load_manifest(shards)
    dl_root = KERNEL_WORK_ROOT / "harvest_audit"
    dl_root.mkdir(parents=True, exist_ok=True)
    AUDIT_HARVEST_DIR.mkdir(parents=True, exist_ok=True)

    def _fetch(it: Dict[str, Any]) -> Tuple[Dict[str, Any], Path, int, str]:
        iid, sh_name, slug = int(it["iid"]), str(it["shard"]), str(it["slug"])
        fdir = dl_root / sh_name
        fdir.mkdir(parents=True, exist_ok=True)
        res = run_kaggle_cli(iid, ["kernels", "output", slug, "-p", str(fdir)], check=False, capture_output=True)
        return it, fdir, res.returncode, (res.stdout or res.stderr or "").strip()

    with ThreadPoolExecutor(max_workers=min(8, max(1, len(items)))) as pool:
        fetched = list(pool.map(_fetch, items))

    audits: List[Dict[str, Any]] = []
    missing: List[str] = []
    for it, fdir, rc, msg in fetched:
        sh_name = str(it["shard"])
        for sym in it["symbols"]:
            audit_p = fdir / f"audit_{sym}.json"
            if not audit_p.exists():
                missing.append(sym)
                print(f"[AUDIT MISS {sh_name} {sym}] rc={rc} | {msg}", flush=True)
                continue
            data = json.loads(audit_p.read_text(encoding="utf-8"))
            out_p = AUDIT_HARVEST_DIR / f"audit_{sym}.json"
            out_p.write_text(json.dumps(data, indent=2), encoding="utf-8")
            audits.append(data)
            print(
                f"[AUDIT OK {sh_name:<7} {sym:<6}] parquets={data.get('parquet_count', 0)} "
                f"bytes={data.get('total_bytes', 0)} sample_ok={data.get('sample_roundtrip_ok', False)}",
                flush=True,
            )

    summary = {
        "shards": [str(it["shard"]) for it in items],
        "audits": audits,
        "missing_symbols": missing,
        "total_parquets": sum(int(a.get("parquet_count", 0)) for a in audits),
        "total_bytes": sum(int(a.get("total_bytes", 0)) for a in audits),
    }
    summary_path = AUDIT_HARVEST_DIR / "MACRO_AUDIT_SUMMARY.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[MACRO AUDIT HARVESTED] symbols={len(audits)} missing={len(missing)} -> {summary_path}", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Dispatch & audit K2..K5 Dukascopy macro & equity dataset downloaders."
    )
    parser.add_argument(
        "--mode",
        choices=("per-symbol", "class"),
        default="per-symbol",
        help="Shard layout: 13 1-symbol VMs (per-symbol, default) or 4 legacy asset-class VMs (class).",
    )
    parser.add_argument(
        "--shards",
        default="all",
        help="Comma-separated shard or symbol names (or 'all', default: all).",
    )
    parser.add_argument("--dry-run", action="store_true", help="Stage & validate kernel bundles without pushing.")
    parser.add_argument(
        "--supersede-legacy",
        action="store_true",
        help="Push a no-op script to the 4 legacy class-level kernel slugs so they stop hitting Dukascopy.",
    )
    parser.add_argument("--push", action="store_true", help="Push kernel bundles to K2..K5.")
    parser.add_argument("--sync", action="store_true", help="Sync local repo to trd-10yr-code-sync before --push.")
    parser.add_argument("--status", action="store_true", help="Check Kaggle kernel status for selected shards.")
    parser.add_argument("--harvest-audit", action="store_true", help="Download audit_<SYM>.json outputs from K2..K5.")
    args = parser.parse_args()

    shards = _parse_shards(args.shards, mode=args.mode)

    if args.dry_run:
        if args.supersede_legacy:
            supersede_legacy_kernels(dry_run=True)
        dry_run_macro_dispatch(shards)
        return
    if args.supersede_legacy:
        supersede_legacy_kernels(dry_run=False)
    if args.push:
        push_macro_dispatch(shards, do_sync=bool(args.sync))
    if args.status:
        status_macro_dispatch(shards)
    if args.harvest_audit:
        harvest_audit_macro_dispatch(shards)
    if not (args.dry_run or args.supersede_legacy or args.push or args.status or args.harvest_audit):
        status_macro_dispatch(shards)


if __name__ == "__main__":
    main()
