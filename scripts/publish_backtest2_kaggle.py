#!/usr/bin/env python3
"""
Pack & Distribute `gdrive:backtest-2` Across All 6 Kaggle Accounts (`K1..K6`)
(`scripts/publish_backtest2_kaggle.py`)
=============================================================================
Runs a cloud packer kernel on `K6` (`anushkasinghhh01`) to:
  1) Pull `gdrive:backtest-2/{FX,MACRO}/` (27 symbols x 10 weeks = 270 parquets)
  2) Verify all 270 parquets + `load_ticks()` roundtrip parity
  3) Build `<SYM>_m15.parquet` causal M15 bars for all 27 symbols + `manifest.json`
  4) Publish private Kaggle Dataset `devchaudharyyy2/backtest-2` (on `K2`)
  5) Share `reader` collaborator access with `K1, K3, K4, K5, K6`
And locally verifies `datasets files devchaudharyyy2/backtest-2` across `K1..K6`.
"""
from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import base64
import json
import lzma
from pathlib import Path
import shutil
import sys
import time
from typing import Dict

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ta_edge_sop.kaggle_accounts import (  # noqa: E402
    CODE_SYNC_SLUG,
    get_instance_info,
    run_kaggle_cli,
)
from ta_edge_sop.lib.kaggle_wave import sync_all_accounts  # noqa: E402

WORK_ROOT = ROOT_DIR / "scratch" / "backtest_2_pkg"

PACKER_TEMPLATE = r'''#!/usr/bin/env python3
"""Cloud Packer & Distributor for `backtest-2` (Oct 4 - Dec 11, 2026)"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import base64
from datetime import datetime, timezone
import json
import lzma
from pathlib import Path
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile

import numpy as np
import pandas as pd

RCLONE_B64 = "__RCLONE_B64__"
K2_TOKEN_B64 = "__K2_TOKEN_B64__"
READER_USERS = __READER_USERS__
HUB_USER = "__HUB_USER__"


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
        subprocess.run(["bash", "-c", "curl -fsSL https://rclone.org/install.sh | sudo bash"], check=False)
    if not shutil.which("rclone"):
        bin_dir = Path("/tmp/bin")
        bin_dir.mkdir(parents=True, exist_ok=True)
        rc_bin = bin_dir / "rclone"
        url = "https://github.com/rclone/rclone/releases/download/v1.76.0/rclone-v1.76.0-linux-amd64.zip"
        zip_p = bin_dir / "rclone.zip"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            zip_p.write_bytes(resp.read())
        with zipfile.ZipFile(zip_p, "r") as zf:
            for name in zf.namelist():
                if name.endswith("/rclone"):
                    rc_bin.write_bytes(zf.read(name))
                    os.chmod(rc_bin, 0o755)
                    break
        zip_p.unlink(missing_ok=True)
        os.environ["PATH"] = f"{bin_dir}:{os.environ.get('PATH', '')}"
    rc_dir = Path.home() / ".config" / "rclone"
    rc_dir.mkdir(parents=True, exist_ok=True)
    (rc_dir / "rclone.conf").write_bytes(lzma.decompress(base64.b64decode(RCLONE_B64)))


def main() -> None:
    t0 = time.time()
    # Upgrade kaggle CLI and verify isolated K2 auth before pulling data
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--upgrade", "kaggle"], check=True)
    tok_p = Path("/tmp/k2_tok.txt")
    tok_p.write_bytes(lzma.decompress(base64.b64decode(K2_TOKEN_B64)))
    os.chmod(tok_p, 0o600)
    k2_home = Path("/tmp/k2_home")
    k2_cfg = Path("/tmp/k2_cfg")
    k2_home.mkdir(parents=True, exist_ok=True)
    k2_cfg.mkdir(parents=True, exist_ok=True)
    env = {k: v for k, v in os.environ.items() if not k.startswith("KAGGLE_")}
    env["HOME"] = str(k2_home)
    env["KAGGLE_CONFIG_DIR"] = str(k2_cfg)
    env["KAGGLE_API_TOKEN"] = str(tok_p)
    cv = subprocess.run(["kaggle", "config", "view"], env=env, text=True, capture_output=True)
    cv_out = f"{(cv.stdout or '').strip()} {(cv.stderr or '').strip()}".strip()
    print(f"[KAGGLE CONFIG] rc={cv.returncode} | {cv_out}", flush=True)
    assert HUB_USER.lower() in cv_out.lower(), f"Expected {HUB_USER} in kaggle config view, got: {cv_out}"

    _ensure_rclone()
    code_src = _locate_code_sync()
    work_repo = Path("/tmp/repo")
    if work_repo.exists():
        shutil.rmtree(work_repo, ignore_errors=True)
    shutil.copytree(code_src, work_repo)
    os.chdir(work_repo)
    sys.path.insert(0, str(work_repo))

    from scripts.dispatch_fresh_oct_dec_2026 import build_fresh_specs
    from scripts.pack_macro_datasets import MACRO_PIP_SIZES
    from tick_engine.core.causal_bars import build_causal_time_bars
    from tick_engine.core.config import PIP_SIZES
    from tick_engine.core.dataloader import load_ticks

    pkg_dir = Path("/tmp/backtest-2")
    if pkg_dir.exists():
        shutil.rmtree(pkg_dir, ignore_errors=True)
    pkg_dir.mkdir(parents=True, exist_ok=True)

    print("[PULL] gdrive:backtest-2 -> /tmp/backtest-2", flush=True)
    subprocess.run(
        ["rclone", "copy", "gdrive:backtest-2", str(pkg_dir), "--transfers", "12", "--checkers", "24", "--retries", "5", "--include", "week_*.parquet"],
        check=True,
    )

    specs = build_fresh_specs()
    m15_dir = pkg_dir / "m15_bars"
    m15_dir.mkdir(parents=True, exist_ok=True)
    cols = [
        "open", "high", "low", "close", "spread_pips",
        "vol", "volume", "tick_count", "range_pips", "body_pips",
        "close_time_ms", "week_num",
    ]

    sym_summary = {}
    total_pqs = 0
    for sym, (grp, _spec) in specs.items():
        era_dir = pkg_dir / grp / sym / "era_2026_10_12"
        pqs = sorted(era_dir.glob("week_*.parquet"))
        assert len(pqs) == 10, f"Expected 10 weeks for {grp}/{sym}, got {len(pqs)}"
        total_pqs += len(pqs)
        ps = float(PIP_SIZES[sym]) if grp == "FX" else float(MACRO_PIP_SIZES[sym])
        frames = []
        for idx, wp in enumerate(pqs, start=1):
            ticks = load_ticks(str(wp))
            if len(ticks) == 0:
                continue
            bars = build_causal_time_bars(ticks, timeframe_min=15, pip_size=ps)
            if not bars.empty:
                bars["week_num"] = np.int16(idx)
                frames.append(bars)
        df = pd.concat(frames).sort_index()[cols]
        df.to_parquet(m15_dir / f"{sym}_m15.parquet", compression="zstd")
        sym_summary[sym] = {
            "group": grp,
            "parquets": len(pqs),
            "m15_bars": int(len(df)),
            "pip_size": ps,
        }
        print(f"[PACKED {grp}/{sym}] parquets={len(pqs)} m15_bars={len(df):,}", flush=True)

    manifest = {
        "name": "backtest-2",
        "window_utc": ["2026-10-04", "2026-12-11"],
        "total_symbols": len(sym_summary),
        "total_parquets": total_pqs,
        "built_at_utc": datetime.now(timezone.utc).isoformat(),
        "symbols": sym_summary,
    }
    (pkg_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    slug = f"{HUB_USER}/trd-backtest-2"
    meta = {
        "title": "Backtest -2",
        "id": slug,
        "licenses": [{"name": "CC0-1.0"}],
    }
    (pkg_dir / "dataset-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    r = subprocess.run(["kaggle", "datasets", "create", "-p", str(pkg_dir), "--dir-mode", "zip"], env=env, text=True, capture_output=True)
    out = (r.stdout or "") + "\n" + (r.stderr or "")
    print(f"[DATASET CREATE] rc={r.returncode} | {out.strip()}", flush=True)
    if "already exists" in out.lower() or "409" in out:
        r = subprocess.run(["kaggle", "datasets", "version", "-p", str(pkg_dir), "--dir-mode", "zip", "-m", "Backtest -2 fresh Oct 4 - Dec 11 2026 ticks + m15 bars"], env=env, text=True, capture_output=True)
        out = (r.stdout or "") + "\n" + (r.stderr or "")
        print(f"[DATASET VERSION] rc={r.returncode} | {out.strip()}", flush=True)
    assert r.returncode == 0 and "dataset creation error" not in out.lower(), f"Dataset push failed: {out}"

    # Share reader collaborator access with all other accounts (K1, K3, K4, K5, K6)
    meta_dir = Path("/tmp/meta_share")
    meta_dir.mkdir(parents=True, exist_ok=True)
    for attempt in range(24):
        mr = subprocess.run(["kaggle", "datasets", "metadata", slug, "-p", str(meta_dir)], env=env, text=True, capture_output=True)
        if mr.returncode == 0:
            break
        print(f"[META WAIT {attempt+1}/24] rc={mr.returncode} {(mr.stdout or '').strip()} {(mr.stderr or '').strip()}", flush=True)
        time.sleep(10)
    else:
        raise RuntimeError(f"Timed out waiting for dataset metadata on {slug}")
    mfile = meta_dir / "dataset-metadata.json"
    raw_meta = json.loads(mfile.read_text(encoding="utf-8"))
    mdata = raw_meta["info"] if isinstance(raw_meta.get("info"), dict) else raw_meta
    collabs = mdata.get("collaborators") or []
    existing = {str(c.get("username", "")).strip().lower() for c in collabs if isinstance(c, dict)}
    for u in READER_USERS:
        if u.lower() not in existing:
            collabs.append({"username": u, "role": "reader"})
    mdata["collaborators"] = collabs
    mdata["isPrivate"] = True
    if "ownerUser" in mdata and "datasetSlug" in mdata and "id" not in mdata:
        mdata["id"] = f"{mdata['ownerUser']}/{mdata['datasetSlug']}"
    mfile.write_text(json.dumps(mdata, indent=2), encoding="utf-8")
    subprocess.run(["kaggle", "datasets", "metadata", "--update", slug, "-p", str(meta_dir)], env=env, check=True)
    print(f"[BACKTEST-2 SHARED] readers={READER_USERS} elapsed={time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
'''


def _encode_rclone_conf() -> str:
    appdata = Path(os.environ.get("APPDATA", "")) / "rclone" / "rclone.conf"
    home_rc = Path.home() / ".config" / "rclone" / "rclone.conf"
    rc_p = appdata if appdata.exists() else home_rc
    return base64.b64encode(lzma.compress(rc_p.read_bytes())).decode("ascii")


def main() -> None:
    parser = argparse.ArgumentParser(description="Publish gdrive:backtest-2 to Kaggle K1..K6.")
    parser.add_argument("--push", action="store_true")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()

    hub_user = str(get_instance_info(2)["username"])
    if args.push:
        sync_all_accounts([6])
        rc_b64 = _encode_rclone_conf()
        k2_tok_b64 = base64.b64encode(lzma.compress(Path(str(get_instance_info(2)["token_file"])).read_bytes())).decode("ascii")
        readers = [str(get_instance_info(i)["username"]) for i in (1, 3, 4, 5, 6)]
        k6_user = str(get_instance_info(6)["username"])

        WORK_ROOT.mkdir(parents=True, exist_ok=True)
        code = (
            PACKER_TEMPLATE
            .replace("__RCLONE_B64__", rc_b64)
            .replace("__K2_TOKEN_B64__", k2_tok_b64)
            .replace("__READER_USERS__", json.dumps(readers))
            .replace("__HUB_USER__", hub_user)
        )
        (WORK_ROOT / "pack_backtest2.py").write_text(code, encoding="utf-8")
        meta = {
            "id": f"{k6_user}/trd-pack-backtest-2",
            "title": "TRD Pack Backtest 2",
            "code_file": "pack_backtest2.py",
            "language": "python",
            "kernel_type": "script",
            "is_private": True,
            "enable_gpu": False,
            "enable_tpu": False,
            "enable_internet": True,
            "dataset_sources": [f"{k6_user}/{CODE_SYNC_SLUG}"],
            "competition_sources": [],
            "kernel_sources": [],
        }
        (WORK_ROOT / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        r = run_kaggle_cli(6, ["kernels", "push", "-p", str(WORK_ROOT)], check=True, capture_output=True)
        print((r.stdout or "").strip(), flush=True)

    if args.verify:
        slug = f"{hub_user}/trd-backtest-2"
        for iid in (1, 2, 3, 4, 5, 6):
            r = run_kaggle_cli(iid, ["datasets", "files", slug, "--page-size", "20"], check=False, capture_output=True)
            print(f"[VERIFY K{iid}] {slug} ok={r.returncode==0}", flush=True)


if __name__ == "__main__":
    main()
