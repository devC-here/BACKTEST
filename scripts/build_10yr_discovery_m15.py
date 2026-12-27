#!/usr/bin/env python3
"""
Builds `trd-10yr-discovery-m15` (`14` `<SYM>_disc_m15.parquet` files) on Kaggle K2
with 4 strictly disjoint Discovery segments across `era_2015_2019` and `era_2021_2026`:
  - Seg 0: era_2015_2019 Weeks   1..80   -> week_num = 1..80
  - Seg 1: era_2015_2019 Weeks 181..261  -> week_num = 181..261
  - Seg 2: era_2021_2026 Weeks   1..100  -> week_num = 1001..1100
  - Seg 3: era_2021_2026 Weeks 201..300  -> week_num = 1201..1300
Holdout weeks (2015-19 W81..180 and 2021-26 W101..200) are NEVER opened.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ta_edge_sop.kaggle_accounts import get_10yr_datasets, get_instance_info, get_kaggle_env  # noqa: E402

KERNEL_SCRIPT = r'''#!/usr/bin/env python3
"""Build 4-segment 10yr Discovery M15 parquets on K2."""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd

SYMBOLS = [
    "AUDCAD", "AUDJPY", "AUDNZD", "AUDUSD", "EURGBP", "EURJPY", "EURNZD",
    "EURUSD", "GBPCHF", "GBPJPY", "GBPUSD", "NZDCAD", "USDCAD", "USDCHF",
]


def _find_week_file(era_dir: Path, w: int) -> Optional[Path]:
    for pat in (f"week_{w:03d}.parquet", f"week_{w:02d}.parquet", f"week_{w}.parquet"):
        p = era_dir / pat
        if p.exists():
            return p
    return None


def _build_one_symbol(args: Tuple[str, str, str]) -> str:
    sym, sym_dir_str, out_dir_str = args
    sys.path.insert(0, "/tmp/repo")
    from tick_engine.core.causal_bars import build_causal_time_bars
    from tick_engine.core.config import PIP_SIZES
    from tick_engine.core.dataloader import load_ticks

    t0 = time.time()
    sym_dir = Path(sym_dir_str)
    ps = float(PIP_SIZES[sym])
    frames = []

    specs = [
        ("era_2015_2019", 0, 0, list(range(1, 81)), 0),
        ("era_2015_2019", 0, 1, list(range(181, 262)), 0),
        ("era_2021_2026", 1, 2, list(range(1, 101)), 1000),
        ("era_2021_2026", 1, 3, list(range(201, 301)), 1000),
    ]
    for era_name, era_id, seg_id, weeks, wk_offset in specs:
        era_dir = sym_dir / era_name
        for w in weeks:
            wp = _find_week_file(era_dir, w)
            if wp is None:
                raise FileNotFoundError(f"Missing {sym}/{era_name}/week_{w}")
            ticks = load_ticks(wp)
            if len(ticks) == 0:
                continue
            bars = build_causal_time_bars(ticks, timeframe_min=15, pip_size=ps)
            if bars.empty:
                continue
            bars["era_id"] = np.int8(era_id)
            bars["seg_id"] = np.int8(seg_id)
            bars["week_num"] = np.int16(wk_offset + w)
            frames.append(bars)

    df = pd.concat(frames).sort_index()
    # Strict Holdout leakage assertions
    assert not df["week_num"].between(81, 180).any(), f"{sym}: Holdout 2015-19 W81..180 leaked!"
    assert not df["week_num"].between(1101, 1200).any(), f"{sym}: Holdout 2021-26 W101..200 leaked!"
    assert df["seg_id"].nunique() == 4, f"{sym}: Expected 4 segments, got {df['seg_id'].nunique()}"

    cols = [
        "open", "high", "low", "close", "spread_pips",
        "vol", "volume", "tick_count", "range_pips", "body_pips",
        "close_time_ms", "week_num", "era_id", "seg_id",
    ]
    df = df[cols]
    out_p = Path(out_dir_str) / f"{sym}_disc_m15.parquet"
    df.to_parquet(out_p, compression="zstd")
    return f"[OK] {sym}: {len(df):,} M15 bars | segs=4 | weeks={df['week_num'].nunique()} | {time.time()-t0:.1f}s"


def main() -> None:
    k_in = Path("/kaggle/input")
    ta_dir = next((p for p in k_in.rglob("ta_edge_sop") if p.is_dir()), None)
    if ta_dir is None:
        raise FileNotFoundError("Missing trd-10yr-code-sync / ta_edge_sop")
    work_repo = Path("/tmp/repo")
    if work_repo.exists():
        shutil.rmtree(work_repo, ignore_errors=True)
    shutil.copytree(ta_dir.parent, work_repo)

    sym_dirs = {}
    for era_dir in k_in.rglob("era_2015_2019"):
        if era_dir.is_dir() and era_dir.parent.name in SYMBOLS:
            sym_dirs[era_dir.parent.name] = str(era_dir.parent)
    assert len(sym_dirs) == 14, f"Expected 14 symbols, got {sorted(sym_dirs.keys())}"

    out_dir = Path("/kaggle/working")
    tasks = [(sym, sym_dirs[sym], str(out_dir)) for sym in SYMBOLS]
    with ProcessPoolExecutor(max_workers=4) as pool:
        futs = [pool.submit(_build_one_symbol, t) for t in tasks]
        for fut in as_completed(futs):
            print(fut.result(), flush=True)
    print("[BUILD 10YR DISC M15 DONE]", flush=True)


if __name__ == "__main__":
    main()
'''


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--push", action="store_true", help="Push K2 builder kernel.")
    parser.add_argument("--publish", action="store_true", help="Download outputs from K2 and publish/share trd-10yr-discovery-m15.")
    args = parser.parse_args()

    env2 = get_kaggle_env(2)
    user2 = str(get_instance_info(2)["username"])
    slug = f"{user2}/trd-build-10yr-disc-m15"

    if args.push:
        sdir = ROOT_DIR / "scratch" / "kaggle_build_10yr_disc_m15"
        sdir.mkdir(parents=True, exist_ok=True)
        (sdir / "build_disc_m15.py").write_text(KERNEL_SCRIPT, encoding="utf-8")
        meta = {
            "id": slug,
            "title": "TRD Build 10YR Disc M15",
            "code_file": "build_disc_m15.py",
            "language": "python",
            "kernel_type": "script",
            "is_private": True,
            "enable_gpu": False,
            "enable_tpu": False,
            "enable_internet": False,
            "dataset_sources": get_10yr_datasets(2, include_code_sync=True),
            "competition_sources": [],
            "kernel_sources": [],
        }
        (sdir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        r = subprocess.run([sys.executable, "-m", "kaggle", "kernels", "push", "-p", str(sdir)], env=env2, text=True, capture_output=True)
        print((r.stdout or r.stderr).strip(), flush=True)
        st = subprocess.run([sys.executable, "-m", "kaggle", "kernels", "status", slug], env=env2, text=True, capture_output=True)
        print((st.stdout or st.stderr).strip(), flush=True)

    if args.publish:
        dl_dir = ROOT_DIR / "scratch" / "disc_10yr_m15"
        dl_dir.mkdir(parents=True, exist_ok=True)
        subprocess.run([sys.executable, "-m", "kaggle", "kernels", "output", slug, "-p", str(dl_dir)], env=env2, check=True)
        pqs = list(dl_dir.glob("*_disc_m15.parquet"))
        assert len(pqs) == 14, f"Expected 14 parquets in {dl_dir}, found {len(pqs)}"

        ds_slug = f"{user2}/trd-10yr-discovery-m15"
        ds_meta = {
            "title": "TRD 10YR Discovery M15",
            "id": ds_slug,
            "licenses": [{"name": "CC0-1.0"}],
            "isPrivate": True,
        }
        (dl_dir / "dataset-metadata.json").write_text(json.dumps(ds_meta, indent=2), encoding="utf-8")
        r = subprocess.run([sys.executable, "-m", "kaggle", "datasets", "create", "-p", str(dl_dir), "--dir-mode", "zip"], env=env2, text=True, capture_output=True)
        out = (r.stdout or "") + "\n" + (r.stderr or "")
        if r.returncode != 0 and ("already exists" in out.lower() or "409" in out):
            r = subprocess.run([sys.executable, "-m", "kaggle", "datasets", "version", "-p", str(dl_dir), "--dir-mode", "zip", "-m", "4-segment 10yr discovery M15 cache"], env=env2, text=True, capture_output=True)
            out = (r.stdout or "") + "\n" + (r.stderr or "")
        print(out.strip(), flush=True)
        if r.returncode != 0:
            raise RuntimeError(out)


if __name__ == "__main__":
    main()
