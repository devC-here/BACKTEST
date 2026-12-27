#!/usr/bin/env python3
"""
Pack & Distribute Completed Macro/Equity Symbols Across Kaggle K1..K5
(`scripts/pack_macro_datasets.py`)
=====================================================================
Matches the exact canonical `trd-10yr-ticks-shard-*` + `trd-10yr-discovery-m15` format:
  - Dataset root contains `<SYM>/` subfolder:
      - `<SYM>/<era_key>/week_XXX.parquet`
      - `<SYM>/split_10yr_100_100.json`
      - `<SYM>/audit_<SYM>.json`
      - `<SYM>/<SYM>_disc_m15.parquet` (4-segment strictly-causal Discovery M15 bars,
        zero Holdout weeks opened, exact 14-column schema with `week_num`, `era_id`, `seg_id`)
  - Uploads ONCE to hub account `K2` (`devchaudharyyy2/trd-10yr-macro-<sym>`) and shares
    `reader` collaborator access with `K1, K3, K4, K5` (mirroring `trd-10yr-ticks-shard-1..6`).
"""
from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any, Dict, List

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ta_edge_sop.four_frontiers.dukascopy_macro_downloader import (  # noqa: E402
    build_macro_split_manifest,
    get_macro_spec,
    iter_era_week_starts,
)
from ta_edge_sop.kaggle_accounts import (  # noqa: E402
    get_instance_info,
    run_kaggle_cli,
)
from tick_engine.core.causal_bars import build_causal_time_bars  # noqa: E402
from tick_engine.core.dataloader import load_ticks  # noqa: E402

GDRIVE_VAULT = "gdrive:DUKASCOPY_10YR_VAULT/MACRO"
PACK_ROOT = ROOT_DIR / "scratch" / "macro_pack"

MACRO_PIP_SIZES: Dict[str, float] = {
    "XAUUSD": 0.10,
    "XAGUSD": 0.01,
    "WTIUSD": 0.01,
    "BCOUSD": 0.01,
    "NGASUSD": 0.001,
    "SPXUSD": 0.10,
    "UKXGBP": 0.10,
    "FRXEUR": 0.10,
    "HKXHKD": 1.0,
    "GER40": 0.10,
    "STX50": 0.10,
    "JP225": 1.0,
    "DJI30": 1.0,
    "AAPL": 0.01,
    "MSFT": 0.01,
    "NVDA": 0.01,
    "TSLA": 0.01,
}

DISC_M15_COLS: List[str] = [
    "open", "high", "low", "close", "spread_pips",
    "vol", "volume", "tick_count", "range_pips", "body_pips",
    "close_time_ms", "week_num", "era_id", "seg_id",
]


def _find_rclone() -> str:
    rc = shutil.which("rclone")
    if rc:
        return rc
    winget_root = Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft" / "WinGet" / "Packages"
    if winget_root.exists():
        for hit in winget_root.rglob("rclone.exe"):
            return str(hit)
    raise FileNotFoundError("rclone executable not found")


def _pull_symbol_from_gdrive(rc_bin: str, sym: str, sym_dir: Path) -> None:
    sym_dir.mkdir(parents=True, exist_ok=True)
    spec = get_macro_spec(sym)
    already_complete = all(
        len(list((sym_dir / era.key).glob("week_*.parquet"))) >= len(iter_era_week_starts(era))
        for era in spec.eras
    )
    if already_complete:
        print(f"[PULL SKIP {sym}] all expected parquets already staged in {sym_dir}", flush=True)
        return

    cmd = [
        rc_bin, "copy", f"{GDRIVE_VAULT}/{sym}", str(sym_dir),
        "--no-check-certificate",
        "--transfers", "8",
        "--checkers", "16",
        "--retries", "5",
        "--include", "week_*.parquet",
    ]
    print(f"[PULL {sym}] {GDRIVE_VAULT}/{sym} -> {sym_dir}", flush=True)
    t0 = time.time()
    r = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if r.returncode != 0:
        raise RuntimeError(f"rclone copy failed for {sym} (rc={r.returncode}): {r.stderr or r.stdout}")
    print(f"[PULL OK {sym}] completed in {time.time() - t0:.1f}s", flush=True)


def _build_discovery_m15(sym: str, sym_dir: Path, manifest: Dict[str, Any]) -> Dict[str, Any]:
    """Build 4-segment Discovery M15 parquet matching `trd-10yr-discovery-m15` schema (zero Holdout weeks)."""
    spec = get_macro_spec(sym)
    ps = float(MACRO_PIP_SIZES.get(sym, 0.01))
    frames: List[pd.DataFrame] = []
    t0 = time.time()

    for era_id, era in enumerate(spec.eras):
        era_meta = manifest[era.key]
        hold_set = set(int(w) for w in era_meta["holdout_weeks"])
        disc_weeks = sorted(int(w) for w in era_meta["discovery_weeks"])
        if not hold_set or not disc_weeks:
            continue
        h_min, h_max = min(hold_set), max(hold_set)
        wk_offset = era_id * 1000
        era_dir = sym_dir / era.key

        for w in disc_weeks:
            assert w not in hold_set, f"{sym}/{era.key} week {w} is in Holdout!"
            seg_id = (era_id * 2) + (0 if w < h_min else 1)
            wp = era_dir / f"week_{w:03d}.parquet"
            if not wp.exists():
                wp = era_dir / f"week_{w:02d}.parquet"
            if not wp.exists():
                continue
            ticks = load_ticks(str(wp))
            if len(ticks) == 0:
                continue
            bars = build_causal_time_bars(ticks, timeframe_min=15, pip_size=ps)
            if bars.empty:
                continue
            bars["era_id"] = np.int8(era_id)
            bars["seg_id"] = np.int8(seg_id)
            bars["week_num"] = np.int16(wk_offset + w)
            frames.append(bars)

    if not frames:
        raise RuntimeError(f"No Discovery M15 bars built for {sym}")
    df = pd.concat(frames).sort_index()
    for era_id, era in enumerate(spec.eras):
        hold_set = {era_id * 1000 + int(w) for w in manifest[era.key]["holdout_weeks"]}
        leaked = df["week_num"].isin(hold_set).any()
        assert not leaked, f"{sym}: Holdout week leaked into Discovery M15!"
    assert df["seg_id"].nunique() == 4, f"{sym}: Expected 4 Discovery segments, got {df['seg_id'].nunique()}"

    df = df[DISC_M15_COLS]
    out_p = sym_dir / f"{sym}_disc_m15.parquet"
    df.to_parquet(out_p, compression="zstd")
    info = {
        "file": out_p.name,
        "bars": int(len(df)),
        "segments": int(df["seg_id"].nunique()),
        "weeks": int(df["week_num"].nunique()),
        "pip_size": ps,
        "bytes": int(out_p.stat().st_size),
        "elapsed_s": round(time.time() - t0, 1),
    }
    print(
        f"[DISC M15 {sym}] bars={info['bars']:,} segs={info['segments']} "
        f"weeks={info['weeks']} size={info['bytes'] / (1024**2):.1f} MiB ({info['elapsed_s']}s)",
        flush=True,
    )
    return info


def _verify_and_manifest(sym: str, sym_dir: Path) -> Dict[str, Any]:
    spec = get_macro_spec(sym)
    era_counts: Dict[str, Dict[str, int]] = {}
    for era in spec.eras:
        expected = len(iter_era_week_starts(era))
        era_pqs = sorted((sym_dir / era.key).glob("week_*.parquet"))
        actual = len(era_pqs)
        era_counts[era.key] = {
            "expected": expected,
            "actual": actual,
            "empty_skipped": max(0, expected - actual),
            "extra_weeks": max(0, actual - expected),
        }
        if actual < max(1, expected - 10):
            raise RuntimeError(f"{sym}/{era.key} incomplete: {actual}/{expected} parquets")

    manifest = build_macro_split_manifest(spec, out_dir=sym_dir)
    (sym_dir / "split_10yr_100_100.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    pqs = sorted(sym_dir.rglob("week_*.parquet"))
    total_bytes = sum(p.stat().st_size for p in pqs)
    sample_p = pqs[len(pqs) // 2]
    ticks = load_ticks(str(sample_p))
    sample_ticks = int(len(ticks))
    sample_ok = bool(sample_ticks > 0 and (ticks["ask"] >= ticks["bid"]).all())
    if not sample_ok:
        raise RuntimeError(f"load_ticks() roundtrip check failed on {sample_p}")

    disc_m15_info = _build_discovery_m15(sym, sym_dir, manifest)

    audit = {
        "symbol": sym,
        "dukascopy_symbol": spec.dukascopy_symbol,
        "asset_class": spec.asset_class,
        "skip_last_2yr": spec.skip_last_2yr,
        "format": "trd_10yr_shard_with_disc_m15",
        "era_counts": era_counts,
        "summary": manifest["summary"],
        "disc_m15": disc_m15_info,
        "parquet_count": len(pqs),
        "total_bytes": total_bytes,
        "sample_file": str(sample_p.relative_to(sym_dir)).replace("\\", "/"),
        "sample_ticks": sample_ticks,
        "sample_roundtrip_ok": sample_ok,
    }
    (sym_dir / f"audit_{sym}.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(
        f"[VERIFIED {sym}] parquets={len(pqs)} size={total_bytes / (1024**2):.1f} MiB "
        f"sample_ticks={sample_ticks} holdout={manifest['summary']['holdout_weeks_total']}w "
        f"discovery={manifest['summary']['discovery_weeks_total']}w",
        flush=True,
    )
    return audit


def _push_dataset_one_account(iid: int, sym: str, pkg_dir: Path) -> Dict[str, Any]:
    user = str(get_instance_info(iid)["username"])
    slug = f"trd-10yr-macro-{sym.lower()}"
    meta = {
        "title": f"TRD 10YR Macro {sym.upper()}",
        "id": f"{user}/{slug}",
        "licenses": [{"name": "CC0-1.0"}],
    }
    (pkg_dir / "dataset-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    t0 = time.time()
    r = run_kaggle_cli(iid, ["datasets", "create", "-p", str(pkg_dir), "--dir-mode", "zip"], check=False, capture_output=True)
    out = ((r.stdout or "") + "\n" + (r.stderr or "")).strip()
    low = out.lower()
    if "already exists" in low or "409" in low or (r.returncode != 0 and "dataset creation error" not in low):
        r = run_kaggle_cli(
            iid,
            ["datasets", "version", "-p", str(pkg_dir), "--dir-mode", "zip", "-m", f"Canonical {sym} 10yr dual-era ticks + {sym}_disc_m15.parquet"],
            check=False,
            capture_output=True,
        )
        out = ((r.stdout or "") + "\n" + (r.stderr or "")).strip()
        low = out.lower()
    if "already in use" in low or "dataset creation error" in low:
        meta["title"] = f"TRD 10YR {sym.upper()} Canonical Ticks"
        (pkg_dir / "dataset-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        r = run_kaggle_cli(iid, ["datasets", "create", "-p", str(pkg_dir), "--dir-mode", "zip"], check=False, capture_output=True)
        out = ((r.stdout or "") + "\n" + (r.stderr or "")).strip()
        low = out.lower()
        if "already exists" in low or "409" in low or "403" in low:
            r = run_kaggle_cli(
                iid,
                ["datasets", "version", "-p", str(pkg_dir), "--dir-mode", "zip", "-m", f"Canonical {sym} 10yr dual-era ticks + {sym}_disc_m15.parquet"],
                check=False,
                capture_output=True,
            )
            out = ((r.stdout or "") + "\n" + (r.stderr or "")).strip()
            low = out.lower()
    dt = time.time() - t0
    ok = (r.returncode == 0) and ("error:" not in low) and ("dataset creation error" not in low) and ("403 client error" not in low) and ("upload unsuccessful" not in low)
    print(f"[DATASET K{iid} {sym}] ok={ok} ({dt:.1f}s) | {user}/{slug} | {out}", flush=True)
    return {"iid": iid, "username": user, "slug": f"{user}/{slug}", "ok": ok, "output": out}


def _share_dataset_readers(hub_iid: int, full_slug: str, reader_iids: List[int], skip_verify: bool = False) -> Dict[int, bool]:
    meta_dir = PACK_ROOT / "_meta_share"
    if meta_dir.exists():
        shutil.rmtree(meta_dir, ignore_errors=True)
    meta_dir.mkdir(parents=True, exist_ok=True)
    r_pull = run_kaggle_cli(hub_iid, ["datasets", "metadata", full_slug, "-p", str(meta_dir)], check=False, capture_output=True)
    meta_file = meta_dir / "dataset-metadata.json"
    if r_pull.returncode != 0 or not meta_file.exists():
        print(f"[SHARE WARN] metadata pull failed for {full_slug}: {r_pull.stderr or r_pull.stdout}", flush=True)
        return {iid: False for iid in reader_iids}

    raw_meta = json.loads(meta_file.read_text(encoding="utf-8"))
    meta = raw_meta["info"] if isinstance(raw_meta.get("info"), dict) else raw_meta
    collabs = meta.get("collaborators") or []
    existing = {str(c.get("username", "")).strip().lower(): c for c in collabs if isinstance(c, dict)}
    for iid in reader_iids:
        uname = str(get_instance_info(iid)["username"]).strip()
        if uname.lower() not in existing:
            collabs.append({"username": uname, "role": "reader"})
        else:
            existing[uname.lower()]["role"] = existing[uname.lower()].get("role", "reader").lower()
    meta["collaborators"] = collabs
    meta["isPrivate"] = True
    if "ownerUser" in meta and "datasetSlug" in meta and "id" not in meta:
        meta["id"] = f"{meta['ownerUser']}/{meta['datasetSlug']}"
    meta_file.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    r_upd = run_kaggle_cli(hub_iid, ["datasets", "metadata", "--update", full_slug, "-p", str(meta_dir)], check=False, capture_output=True)
    if r_upd.returncode != 0 and isinstance(raw_meta.get("info"), dict):
        # Retry preserving outer wrapper if CLI expects raw schema
        raw_meta["info"] = meta
        meta_file.write_text(json.dumps(raw_meta, indent=2), encoding="utf-8")
        r_upd = run_kaggle_cli(hub_iid, ["datasets", "metadata", "--update", full_slug, "-p", str(meta_dir)], check=False, capture_output=True)

    if r_upd.returncode != 0:
        print(f"[SHARE WARN] metadata update failed for {full_slug}: {r_upd.stderr or r_upd.stdout}", flush=True)
        if skip_verify:
            shutil.rmtree(meta_dir, ignore_errors=True)
            return {iid: False for iid in reader_iids}

    access: Dict[int, bool] = {}
    if skip_verify:
        shutil.rmtree(meta_dir, ignore_errors=True)
        return {iid: True for iid in reader_iids}
    for iid in reader_iids:
        r_chk = run_kaggle_cli(iid, ["datasets", "files", full_slug], check=False, capture_output=True)
        ok = (r_chk.returncode == 0)
        access[iid] = ok
        print(f"[SHARE VERIFY K{iid}] {full_slug} reader_ok={ok}", flush=True)
    shutil.rmtree(meta_dir, ignore_errors=True)
    return access


def pack_and_distribute(
    symbols: List[str],
    accounts: List[int],
    hub_iid: int = 2,
    keep_local: bool = False,
    skip_verify: bool = False,
) -> Dict[str, Any]:
    rc_bin = _find_rclone()
    results: Dict[str, Any] = {}
    for sym in symbols:
        sym = sym.strip().upper()
        pkg_dir = PACK_ROOT / f"{sym}_pkg"
        sym_dir = pkg_dir / sym
        # Reuse already-pulled flat scratch/macro_pack/<SYM> if present
        legacy_dir = PACK_ROOT / sym
        if legacy_dir.exists() and not sym_dir.exists():
            pkg_dir.mkdir(parents=True, exist_ok=True)
            legacy_dir.rename(sym_dir)

        _pull_symbol_from_gdrive(rc_bin, sym, sym_dir)
        audit = _verify_and_manifest(sym, sym_dir)

        hub_push = _push_dataset_one_account(hub_iid, sym, pkg_dir)
        pushes: List[Dict[str, Any]] = [hub_push]
        others = [a for a in accounts if a != hub_iid]
        if hub_push["ok"] and others:
            shared = _share_dataset_readers(hub_iid, hub_push["slug"], others, skip_verify=skip_verify)
            for iid in others:
                if not shared.get(iid, False):
                    if not skip_verify:
                        pushes.append(_push_dataset_one_account(iid, sym, pkg_dir))
                    else:
                        pushes.append({"iid": iid, "username": str(get_instance_info(iid)["username"]), "slug": hub_push["slug"], "ok": False, "shared_reader": False})
                else:
                    pushes.append({
                        "iid": iid,
                        "username": str(get_instance_info(iid)["username"]),
                        "slug": hub_push["slug"],
                        "ok": True,
                        "shared_reader": True,
                    })
        else:
            if not skip_verify:
                for iid in others:
                    pushes.append(_push_dataset_one_account(iid, sym, pkg_dir))

        all_ok = all(p["ok"] for p in pushes)
        results[sym] = {"audit": audit, "pushes": pushes, "all_ok": all_ok}
        if all_ok and not keep_local:
            shutil.rmtree(pkg_dir, ignore_errors=True)

    out_p = PACK_ROOT / "pack_results.json"
    PACK_ROOT.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[PACK SUMMARY SAVED] -> {out_p}", flush=True)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Pack & distribute completed macro symbols across Kaggle K1..K5.")
    parser.add_argument("--symbols", type=str, required=True, help="Comma-separated completed symbols (e.g. XAUUSD,XAGUSD).")
    parser.add_argument("--accounts", type=str, default="1,2,3,4,5", help="Comma-separated Kaggle account IDs (default: 1,2,3,4,5).")
    parser.add_argument("--hub-instance", type=int, default=2, help="Hub Kaggle account ID to upload once & share (default: 2).")
    parser.add_argument("--keep-local", action="store_true", help="Keep downloaded scratch/macro_pack/<SYM>_pkg after pushing.")
    parser.add_argument("--skip-verify", action="store_true", help="Skip Kaggle reader verification checks after sharing dataset.")
    args = parser.parse_args()

    syms = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
    accts = [int(a.strip()) for a in args.accounts.split(",") if a.strip()]
    pack_and_distribute(
        syms,
        accts,
        hub_iid=int(args.hub_instance),
        keep_local=bool(args.keep_local),
        skip_verify=bool(args.skip_verify),
    )


if __name__ == "__main__":
    main()
