#!/usr/bin/env python3
"""
Kaggle K2 Isolated Dual-Era 10-Year Vault & Integrity Auditor (`scripts/dispatch_kaggle_merge_10yr.py`)
=======================================================================================================
Uses Kaggle 2 (`devchaudharyyy2`, which has internet + rclone + all 6 `trd-v5-ticks-shard-1..6`
datasets) to package BOTH eras cleanly into `gdrive:TRD_10YR_VAULT/` WITHOUT bridging the 2020 gap:
  - `era_2015_2019/processed_{sym}/week_01.parquet..week_261.parquet` + `data/{SYM}/manifest_weekly_sets.json`
  - `era_2021_2026/processed_{sym}/week_01.parquet..week_300.parquet` + `data/{SYM}/manifest_weekly_sets.json`

Performs a thorough per-week integrity audit on every file (schema metadata `ts0`/`scale`,
`tick_count`, monotonic timestamps, duration hours, and missing/low-tick flags) and writes
`audit_{SYM}.json` to Drive and `/kaggle/working/`.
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
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ta_edge_sop.kaggle_accounts import get_instance_info, get_kaggle_env  # noqa: E402

MERGE_SHARDS: List[Dict[str, Any]] = [
    {"id": 1, "instance": 2, "symbols": ["EURUSD", "USDCAD", "GBPJPY"], "datasets": ["devchaudharyyy2/trd-v5-ticks-shard-3"]},
    {"id": 2, "instance": 2, "symbols": ["AUDCAD", "AUDNZD", "NZDCAD"], "datasets": ["devchaudharyyy2/trd-v5-ticks-shard-1"]},
    {"id": 3, "instance": 2, "symbols": ["EURGBP", "EURNZD", "GBPCHF"], "datasets": ["devchaudharyyy2/trd-v5-ticks-shard-2"]},
    {"id": 4, "instance": 2, "symbols": ["AUDJPY", "AUDUSD", "EURJPY"], "datasets": ["devchaudharyyy2/trd-v5-ticks-shard-4", "devchaudharyyy2/trd-v5-ticks-shard-5"]},
    {"id": 5, "instance": 2, "symbols": ["GBPUSD", "USDCHF"], "datasets": ["devchaudharyyy2/trd-v5-ticks-shard-6"]},
]

RUNNER_TEMPLATE = r'''#!/usr/bin/env python3
"""Kaggle K2 Isolated Dual-Era 10-Year Vault & Auditor Shard __SHARD_ID__ (__SYMBOLS_CSV__)"""
from __future__ import annotations

import base64
import json
import lzma
import os
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pyarrow.parquet as pq

SHARD_ID = __SHARD_ID__
SYMBOLS = __SYMBOLS_LIST__
RCLONE_XZ_B64 = """__RCLONE_XZ_B64__"""


def _install_rclone(bin_dir: Path) -> Path:
    bin_dir.mkdir(parents=True, exist_ok=True)
    rc_bin = bin_dir / "rclone"
    if rc_bin.exists():
        return rc_bin
    zip_p = bin_dir / "rclone.zip"
    req = urllib.request.Request(
        "https://github.com/rclone/rclone/releases/download/v1.76.0/rclone-v1.76.0-linux-amd64.zip",
        headers={"User-Agent": "Mozilla/5.0"},
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        zip_p.write_bytes(resp.read())
    with zipfile.ZipFile(zip_p, "r") as zf:
        for name in zf.namelist():
            if name.endswith("/rclone"):
                rc_bin.write_bytes(zf.read(name))
                os.chmod(rc_bin, 0o755)
                break
    zip_p.unlink(missing_ok=True)
    return rc_bin


def _find_input_tick_dir(sym: str) -> Path:
    target = "processed" if sym == "EURUSD" else f"processed_{sym.lower()}"
    k_in = Path("/kaggle/input")
    for p in k_in.rglob(target):
        if p.is_dir() and any(p.glob("week_*.parquet")):
            return p
    raise FileNotFoundError(f"Could not find 2021-2026 {target} in /kaggle/input")


def _audit_pq(pq_path: Path, expected_scale: str) -> Optional[Dict[str, Any]]:
    try:
        pf = pq.ParquetFile(str(pq_path))
        n = int(pf.metadata.num_rows)
        if n <= 0:
            return None
        col_names = set(pf.schema_arrow.names)
        if {"dt", "b", "sp"}.issubset(col_names):
            meta = pf.schema_arrow.metadata or {}
            if b"ts0" not in meta or b"scale" not in meta:
                return None
            ts0 = int(meta[b"ts0"].decode("ascii"))
            scale = meta[b"scale"].decode("ascii")
            if scale != expected_scale:
                return None
            tbl = pq.read_table(str(pq_path), columns=["dt", "b", "sp"])
            dt_col = tbl["dt"].to_numpy().astype(np.int64)
            if np.any(dt_col < 0):
                return None
            t1_ms = ts0 + int(np.sum(dt_col))
        elif {"timestamp", "bid", "ask"}.issubset(col_names):
            tbl = pq.read_table(str(pq_path), columns=["timestamp", "bid", "ask"])
            ts_col = tbl["timestamp"].to_numpy().astype(np.int64)
            if len(ts_col) > 1 and np.any(np.diff(ts_col) < 0):
                return None
            bid_col = tbl["bid"].to_numpy().astype(np.float64)
            if not (np.all(np.isfinite(bid_col)) and np.all(bid_col > 0)):
                return None
            ts0 = int(ts_col[0])
            t1_ms = int(ts_col[-1])
        else:
            return None
        dur_hr = round((t1_ms - ts0) / 3_600_000.0, 2)
        return {
            "first_tick_utc": datetime.fromtimestamp(ts0 / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d %H:%M"),
            "last_tick_utc": datetime.fromtimestamp(t1_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d %H:%M"),
            "ts0_ms": ts0,
            "t1_ms": t1_ms,
            "tick_count": n,
            "duration_hours": dur_hr,
            "size_mb": round(pq_path.stat().st_size / (1024.0 * 1024.0), 3),
        }
    except Exception:
        return None


def _process_era(
    sym: str,
    era_name: str,
    src_dir: Path,
    total_weeks: int,
    out_era_root: Path,
    rc_bin: Path,
    rc_conf: Path,
) -> Dict[str, Any]:
    proc_name = "processed" if sym == "EURUSD" else f"processed_{sym.lower()}"
    expected_scale = "1000" if "JPY" in sym else "100000"
    out_proc = out_era_root / proc_name
    out_meta = out_era_root / "data" / sym
    out_proc.mkdir(parents=True, exist_ok=True)
    out_meta.mkdir(parents=True, exist_ok=True)

    manifest: List[Dict[str, Any]] = []
    missing_weeks: List[int] = []
    corrupt_weeks: List[int] = []
    low_coverage_weeks: List[Dict[str, Any]] = []
    total_ticks = 0
    total_mb = 0.0

    for wn in range(1, total_weeks + 1):
        src = src_dir / f"week_{wn:02d}.parquet"
        if not src.exists():
            missing_weeks.append(wn)
            continue
        info = _audit_pq(src, expected_scale)
        if info is None:
            corrupt_weeks.append(wn)
            continue
        dst = out_proc / f"week_{wn:02d}.parquet"
        shutil.copy2(src, dst)
        total_ticks += int(info["tick_count"])
        total_mb += float(info["size_mb"])
        if info["duration_hours"] < 40.0 or info["tick_count"] < 5000:
            low_coverage_weeks.append({"week": wn, "hours": info["duration_hours"], "ticks": info["tick_count"]})
        if era_name == "era_2015_2019":
            split_name = "holdout_test_30"
            split_cat = "vault_pre2020"
        else:
            split_name = "holdout_test_30" if (101 <= wn <= 200) else "discovery_70"
            split_cat = "centered_100_100_100"
        manifest.append({
            "week": wn,
            "era": era_name,
            "split": split_name,
            "split_category": split_cat,
            "filename": dst.name,
            "relative_path": f"{proc_name}/{dst.name}",
            **info,
        })

    (out_meta / "manifest_weekly_sets.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    audit = {
        "symbol": sym,
        "era": era_name,
        "expected_weeks": total_weeks,
        "verified_weeks": len(manifest),
        "missing_weeks": missing_weeks,
        "corrupt_weeks": corrupt_weeks,
        "low_coverage_weeks": low_coverage_weeks,
        "total_ticks": total_ticks,
        "total_mb": round(total_mb, 2),
    }
    (out_meta / f"audit_{sym}.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")

    subprocess.run(
        [
            str(rc_bin), "--config", str(rc_conf),
            "copy", str(out_proc), f"gdrive:TRD_10YR_VAULT/{sym}/{era_name}/",
            "--include", "week_*.parquet", "--ignore-existing", "--transfers", "6", "--retries", "4",
        ],
        check=True,
    )
    subprocess.run(
        [
            str(rc_bin), "--config", str(rc_conf),
            "copy", str(out_meta), f"gdrive:TRD_10YR_VAULT/{sym}/{era_name}/",
            "--retries", "4",
        ],
        check=True,
    )
    shutil.rmtree(out_proc, ignore_errors=True)
    return audit


def main() -> None:
    t0 = time.perf_counter()
    ws = Path("/tmp/vault_10yr_ws")
    ws.mkdir(parents=True, exist_ok=True)
    out_dir = Path("/kaggle/working") if Path("/kaggle/working").exists() else (ws / "kaggle_working")
    out_dir.mkdir(parents=True, exist_ok=True)

    rc_conf = ws / "rclone.conf"
    rc_conf.write_bytes(lzma.decompress(base64.b64decode(RCLONE_XZ_B64)))
    os.chmod(rc_conf, 0o600)
    rc_bin = _install_rclone(ws / "bin")

    shard_audits: List[Dict[str, Any]] = []
    for sym in SYMBOLS:
        sym_t0 = time.perf_counter()
        proc_name = "processed" if sym == "EURUSD" else f"processed_{sym.lower()}"
        pre_dir = ws / "pre2020" / proc_name
        pre_dir.mkdir(parents=True, exist_ok=True)

        subprocess.run(
            [
                str(rc_bin), "--config", str(rc_conf),
                "copy", f"gdrive:TRD_DUKASCOPY_2015_2019/{proc_name}/", str(pre_dir),
                "--include", "week_*.parquet", "--transfers", "6", "--retries", "4",
            ],
            check=True,
        )
        post_dir = _find_input_tick_dir(sym)

        a1 = _process_era(sym, "era_2015_2019", pre_dir, 261, ws / "out" / "era_2015_2019", rc_bin, rc_conf)
        a2 = _process_era(sym, "era_2021_2026", post_dir, 300, ws / "out" / "era_2021_2026", rc_bin, rc_conf)
        shutil.rmtree(pre_dir, ignore_errors=True)

        rec = {"symbol": sym, "era_2015_2019": a1, "era_2021_2026": a2, "elapsed_sec": round(time.perf_counter() - sym_t0, 1)}
        shard_audits.append(rec)
        print(
            f"[VAULT OK] {sym}: 2015-19={a1['verified_weeks']}/261 (miss={len(a1['missing_weeks'])}, corr={len(a1['corrupt_weeks'])}) | "
            f"2021-26={a2['verified_weeks']}/300 (miss={len(a2['missing_weeks'])}, corr={len(a2['corrupt_weeks'])}) | {rec['elapsed_sec']}s",
            flush=True,
        )

    (out_dir / f"vault_audit_shard_{SHARD_ID}.json").write_text(json.dumps(shard_audits, indent=2), encoding="utf-8")
    print(f"[SHARD {SHARD_ID} DONE] elapsed={time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
'''


def _find_rclone_conf() -> Path:
    for cand in (
        Path(os.environ.get("APPDATA", "")) / "rclone" / "rclone.conf",
        Path.home() / ".config" / "rclone" / "rclone.conf",
    ):
        if cand.exists():
            return cand
    raise FileNotFoundError("Could not find rclone.conf")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--push-kernels", action="store_true")
    args = parser.parse_args()

    rc_b64 = base64.b64encode(lzma.compress(_find_rclone_conf().read_bytes())).decode("ascii")
    uname = str(get_instance_info(2)["username"])
    env = get_kaggle_env(2)

    staged = []
    for sh in MERGE_SHARDS:
        slug = f"{uname}/trd-vault-10yr-k2-shard-{sh['id']}"
        sdir = ROOT_DIR / "scratch" / f"kaggle_vault_10yr_{sh['id']}"
        sdir.mkdir(parents=True, exist_ok=True)
        meta = {
            "id": slug,
            "title": f"TRD Vault 10Yr K2 Shard {sh['id']}",
            "code_file": "vault_10yr_run.py",
            "language": "python",
            "kernel_type": "script",
            "is_private": "true",
            "enable_gpu": "false",
            "enable_tpu": "false",
            "enable_internet": "true",
            "dataset_sources": sh["datasets"],
            "competition_sources": [],
            "kernel_sources": [],
            "model_sources": [],
        }
        (sdir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        code = (
            RUNNER_TEMPLATE
            .replace("__SHARD_ID__", str(sh["id"]))
            .replace("__SYMBOLS_CSV__", ",".join(sh["symbols"]))
            .replace("__SYMBOLS_LIST__", json.dumps(sh["symbols"]))
            .replace("__RCLONE_XZ_B64__", rc_b64)
        )
        (sdir / "vault_10yr_run.py").write_text(code, encoding="utf-8")
        staged.append((sh["id"], slug, sdir, sh["symbols"]))
        print(f"[STAGED] K2 {slug} ({sh['symbols']})", flush=True)

    if args.push_kernels:
        for sid, slug, sdir, syms in staged:
            res = subprocess.run([sys.executable, "-m", "kaggle", "kernels", "push", "-p", str(sdir)], env=env, text=True, capture_output=True)
            print(f"[PUSH S{sid}] {syms}: {(res.stdout or res.stderr).strip()}", flush=True)
        time.sleep(6)
        for sid, slug, _, syms in staged:
            st = subprocess.run([sys.executable, "-m", "kaggle", "kernels", "status", slug], env=env, text=True, capture_output=True)
            print(f"[LIVE S{sid}] {syms}: {(st.stdout or st.stderr).strip()}", flush=True)


if __name__ == "__main__":
    main()
