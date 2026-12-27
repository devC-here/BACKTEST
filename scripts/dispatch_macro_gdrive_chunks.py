#!/usr/bin/env python3
"""
Chunked Multi-Account (`K1..K5`) Dukascopy -> `gdrive:TRD_10YR_MACRO_VAULT` Dispatcher
======================================================================================
Splits all 13 macro/equity symbols into smaller week-range chunks across all 17 concurrent
Kaggle CPU slots (`K1=1, K2=5, K3=5, K4=5, K5=1`), streaming every completed `week_XXX.parquet`
immediately to `gdrive:TRD_10YR_MACRO_VAULT/<SYM>/<era_key>/` via `rclone`.
"""
from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import json
import lzma
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ta_edge_sop.four_frontiers.dukascopy_macro_downloader import (  # noqa: E402
    get_macro_spec,
    iter_era_week_starts,
)
from ta_edge_sop.kaggle_accounts import (  # noqa: E402
    CODE_SYNC_SLUG,
    get_instance_info,
    run_kaggle_cli,
)
from ta_edge_sop.lib.kaggle_wave import sync_all_accounts  # noqa: E402

GDRIVE_VAULT = "gdrive:TRD_10YR_MACRO_VAULT"
WORK_ROOT = ROOT_DIR / "scratch" / "macro_gdrive_chunks"
MANIFEST_PATH = WORK_ROOT / "dispatch_chunks.json"

# Prioritized batches of <= 17 concurrent chunks across K1(1), K2(5), K3(5), K4(5), K5(1)
# Batch 1: All 4 Indices + XAUUSD (split into ~120-185 week chunks so every job finishes fast)
BATCH1_JOBS: List[Tuple[int, str, str, str, str]] = [
    # (iid, job_tag, symbol, era_key, weeks_range)
    (1, "ukx-e1a", "UKXGBP", "era_2013_2019", "1-185"),
    (2, "ukx-e1b", "UKXGBP", "era_2013_2019", "186-365"),
    (2, "ukx-e2", "UKXGBP", "era_2021_2024", "1-196"),
    (2, "frx-e1a", "FRXEUR", "era_2013_2019", "1-185"),
    (2, "frx-e1b", "FRXEUR", "era_2013_2019", "186-365"),
    (2, "frx-e2", "FRXEUR", "era_2021_2024", "1-196"),
    (3, "hkx-e1a", "HKXHKD", "era_2013_2019", "1-185"),
    (3, "hkx-e1b", "HKXHKD", "era_2013_2019", "186-365"),
    (3, "hkx-e2", "HKXHKD", "era_2021_2024", "1-196"),
    (3, "spx-e1a", "SPXUSD", "era_2013_2019", "1-185"),
    (3, "spx-e1b", "SPXUSD", "era_2013_2019", "186-365"),
    (4, "spx-e2", "SPXUSD", "era_2021_2024", "1-196"),
    (4, "xau-e1a", "XAUUSD", "era_2015_2019", "1-131"),
    (4, "xau-e1b", "XAUUSD", "era_2015_2019", "132-261"),
    (4, "xau-e2a", "XAUUSD", "era_2021_2026", "1-150"),
    (4, "xau-e2b", "XAUUSD", "era_2021_2026", "151-300"),
    (5, "xag-e1a", "XAGUSD", "era_2015_2019", "1-131"),
]

# Batch 2: Remaining Metals + Energy + Stocks
BATCH2_JOBS: List[Tuple[int, str, str, str, str]] = [
    (1, "xag-e1b", "XAGUSD", "era_2015_2019", "132-261"),
    (2, "xag-e2a", "XAGUSD", "era_2021_2026", "1-150"),
    (2, "xag-e2b", "XAGUSD", "era_2021_2026", "151-300"),
    (2, "bco-e1a", "BCOUSD", "era_2013_2019", "1-185"),
    (2, "bco-e1b", "BCOUSD", "era_2013_2019", "186-365"),
    (2, "bco-e2", "BCOUSD", "era_2021_2024", "1-196"),
    (3, "wti-e1a", "WTIUSD", "era_2013_2019", "1-185"),
    (3, "wti-e1b", "WTIUSD", "era_2013_2019", "186-365"),
    (3, "wti-e2", "WTIUSD", "era_2021_2024", "1-196"),
    (3, "nga-e1a", "NGASUSD", "era_2013_2019", "1-185"),
    (3, "nga-e1b", "NGASUSD", "era_2013_2019", "186-365"),
    (4, "nga-e2", "NGASUSD", "era_2021_2024", "1-196"),
    (4, "aapl-all", "AAPL", "era_2017_2019,era_2021_2026", ""),
    (4, "msft-all", "MSFT", "era_2017_2019,era_2021_2026", ""),
    (4, "nvda-all", "NVDA", "era_2017_2019,era_2021_2026", ""),
    (4, "tsla-all", "TSLA", "era_2017_2019,era_2021_2026", ""),
]

CHUNK_TEMPLATE = r'''#!/usr/bin/env python3
"""Dukascopy Chunked -> gdrive Worker: __TAG__ (__SYMBOL__ __ERAS__ __WEEKS__)"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import base64
import json
import lzma
import shutil
import subprocess
import sys
from pathlib import Path

RCLONE_B64 = "__RCLONE_B64__"
SYMBOL = "__SYMBOL__"
ERAS = "__ERAS__"
WEEKS = "__WEEKS__"
GDRIVE_DIR = "__GDRIVE_DIR__"


def _locate_code_sync() -> Path:
    k_in = Path("/kaggle/input")
    for p in k_in.iterdir():
        if "trd-10yr-code-sync" in p.name or (p / "ta_edge_sop").exists():
            return p
    for p in k_in.rglob("ta_edge_sop"):
        if p.is_dir():
            return p.parent
    raise FileNotFoundError("Could not locate trd-10yr-code-sync under /kaggle/input")


def _ensure_rclone() -> None:
    if not shutil.which("rclone"):
        subprocess.run(["bash", "-c", "curl -fsSL https://rclone.org/install.sh | sudo bash"], check=True)
    rc_dir = Path.home() / ".config" / "rclone"
    rc_dir.mkdir(parents=True, exist_ok=True)
    (rc_dir / "rclone.conf").write_bytes(lzma.decompress(base64.b64decode(RCLONE_B64)))


def main() -> None:
    _ensure_rclone()
    code_src = _locate_code_sync()
    work_repo = Path("/tmp/repo")
    if work_repo.exists():
        shutil.rmtree(work_repo, ignore_errors=True)
    shutil.copytree(code_src, work_repo)
    os.chdir(work_repo)
    sys.path.insert(0, str(work_repo))

    from ta_edge_sop.four_frontiers.dukascopy_macro_downloader import (
        _parse_weeks_arg,
        download_symbol_to_dir,
    )

    era_list = [e.strip() for e in ERAS.split(",") if e.strip()] or None
    wk_set = _parse_weeks_arg(WEEKS)
    res = download_symbol_to_dir(
        symbol=SYMBOL,
        out_dir=Path("/tmp/macro_chunk") / SYMBOL,
        eras=era_list,
        max_workers=2,
        overwrite=False,
        manifest_only=False,
        min_interval_s=0.18,
        weeks=sorted(wk_set) if wk_set else None,
        gdrive_dir=GDRIVE_DIR,
        job_tag="__TAG__",
        log_every=5,
    )
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
'''


def _encode_rclone_conf() -> str:
    rc_p = Path(os.environ.get("APPDATA", "")) / "rclone" / "rclone.conf"
    if not rc_p.exists():
        raise FileNotFoundError(f"Missing rclone.conf at {rc_p}")
    return base64.b64encode(lzma.compress(rc_p.read_bytes())).decode("ascii")


def push_batch(batch_num: int, do_sync: bool = True) -> None:
    jobs = BATCH1_JOBS if batch_num == 1 else BATCH2_JOBS
    if do_sync:
        rc = sync_all_accounts([1, 2, 3, 4, 5])
        if rc != 0:
            raise RuntimeError(f"Code sync failed with exit code {rc}")
    rc_b64 = _encode_rclone_conf()

    def _push_one(job: Tuple[int, str, str, str, str]) -> Dict[str, Any]:
        iid, tag, sym, eras, wks = job
        user = str(get_instance_info(iid)["username"])
        slug = f"{user}/trd-10yr-gd-{tag}"
        title = f"TRD 10YR GD {tag.upper()}"
        kdir = WORK_ROOT / f"k{iid}_{tag}"
        kdir.mkdir(parents=True, exist_ok=True)
        py_name = f"gd_{tag.replace('-', '_')}.py"
        code = (
            CHUNK_TEMPLATE
            .replace("__RCLONE_B64__", rc_b64)
            .replace("__TAG__", tag)
            .replace("__SYMBOL__", sym)
            .replace("__ERAS__", eras)
            .replace("__WEEKS__", wks)
            .replace("__GDRIVE_DIR__", GDRIVE_VAULT)
        )
        (kdir / py_name).write_text(code, encoding="utf-8")
        meta = {
            "id": slug,
            "title": title,
            "code_file": py_name,
            "language": "python",
            "kernel_type": "script",
            "is_private": True,
            "enable_gpu": False,
            "enable_tpu": False,
            "enable_internet": True,
            "dataset_sources": [f"{user}/{CODE_SYNC_SLUG}"],
            "competition_sources": [],
            "kernel_sources": [],
        }
        (kdir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        res = run_kaggle_cli(iid, ["kernels", "push", "-p", str(kdir)], check=False, capture_output=True)
        out = ((res.stdout or "") + "\n" + (res.stderr or "")).strip()
        ok = (res.returncode == 0) and ("kernel push error" not in out.lower()) and ("error:" not in out.lower())
        print(f"[PUSH K{iid} {tag:<9} {sym:<6} {wks or 'ALL':<8}] ok={ok} | {out}", flush=True)
        return {"iid": iid, "tag": tag, "symbol": sym, "eras": eras, "weeks": wks, "slug": slug, "ok": ok}

    with ThreadPoolExecutor(max_workers=8) as pool:
        dispatched = list(pool.map(_push_one, jobs))
    WORK_ROOT.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps(dispatched, indent=2), encoding="utf-8")
    print(f"[BATCH {batch_num} DISPATCHED] {sum(1 for d in dispatched if d['ok'])}/{len(dispatched)} -> {MANIFEST_PATH}", flush=True)


def status_batch() -> None:
    if not MANIFEST_PATH.exists():
        print("No dispatch_chunks.json found.")
        return
    items = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))

    def _one(it: Dict[str, Any]) -> str:
        r = run_kaggle_cli(int(it["iid"]), ["kernels", "status", str(it["slug"])], check=False, capture_output=True)
        return f"[STATUS K{it['iid']} {it['tag']:<9} {it['symbol']:<6}] {(r.stdout or r.stderr or '').strip()}"

    with ThreadPoolExecutor(max_workers=8) as pool:
        for ln in pool.map(_one, items):
            print(ln, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Chunked Dukascopy -> gdrive dispatcher across K1..K5.")
    parser.add_argument("--batch", type=int, choices=(1, 2), default=1)
    parser.add_argument("--push", action="store_true")
    parser.add_argument("--no-sync", action="store_true")
    parser.add_argument("--status", action="store_true")
    args = parser.parse_args()

    if args.push:
        push_batch(args.batch, do_sync=not args.no_sync)
    if args.status or not args.push:
        status_batch()


if __name__ == "__main__":
    main()
